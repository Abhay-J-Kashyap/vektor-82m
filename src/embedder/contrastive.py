"""Contrastive stage: turn an encoder into a sentence/passage embedding model with sentence-transformers.

The same data and settings are used for every encoder (ours and the Ettin-68m / DistilRoBERTa baselines), so the only
difference between the resulting models is the encoder they started from.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer import losses
from sentence_transformers.sentence_transformer import modules as st_modules
from sentence_transformers.sentence_transformer.training_args import BatchSamplers, MultiDatasetBatchSamplers

from transformers import TrainerCallback

from embedder.config import load_config
from embedder.costs import CostTracker

QUERY, PASSAGE = "query: ", "passage: "
# Keys follow MTEB's prompt lookup (task type, then "query"/"document"); training uses query/passage prefixes.
# AskUbuntuDupQuestions (the one Reranking task) ranks candidate questions, so it is symmetric: query on both sides.
PROMPTS = {"query": QUERY, "document": PASSAGE, "STS": QUERY, "Classification": QUERY,
           "Clustering": QUERY, "PairClassification": QUERY, "AskUbuntuDupQuestions": QUERY}


class CostCapCallback(TrainerCallback):
    """Saves and stops training once the run has spent `cap_usd` (the HF Trainer has no notion of money)."""

    def __init__(self, tracker, cap_usd: float):
        self.tracker = tracker
        self.cap_usd = cap_usd

    def on_step_end(self, args, state, control, **kwargs):
        if self.cap_usd and self.tracker.spent_usd() >= self.cap_usd:
            print(f"cost cap reached (${self.tracker.spent_usd():.2f} >= ${self.cap_usd:.2f}): saving and stopping")
            control.should_save = True
            control.should_training_stop = True
        return control


class WatchdogCallback(TrainerCallback):
    """Reports progress to the watchdog after each step and stops the run if the logged loss goes NaN/inf."""

    def __init__(self, patience: int = 2):
        from embedder.watchdog import NonFiniteGuard

        self.guard = NonFiniteGuard(patience)

    def on_step_end(self, args, state, control, **kwargs):
        from embedder import watchdog

        watchdog.beat()
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.guard.observe(float(logs["loss"]))
        return control


def latest_complete_checkpoint(ckpt_root: Path) -> Path | None:
    """Newest Trainer checkpoint that finished writing (trainer_state.json is written last).

    Trainer checkpoints are not atomic; after a preemption the newest directory may be half-written.
    Incomplete directories are deleted so the Trainer never tries to load them."""
    import re
    import shutil

    ckpt_root = Path(ckpt_root)
    if not ckpt_root.exists():
        return None
    dirs = sorted((d for d in ckpt_root.glob("checkpoint-*") if re.fullmatch(r"checkpoint-\d+", d.name)),
                  key=lambda d: int(d.name.split("-")[1]), reverse=True)
    for d in dirs:
        if (d / "trainer_state.json").exists():
            return d
        print(f"removing incomplete checkpoint {d.name}")
        shutil.rmtree(d)
    return None


def build_st_model(model_name_or_path: str, max_seq_length: int = 512) -> SentenceTransformer:
    transformer = st_modules.Transformer(model_name_or_path, max_seq_length=max_seq_length)
    dim = transformer.get_embedding_dimension()
    model = SentenceTransformer(modules=[transformer, st_modules.Pooling(dim, "mean"), st_modules.Normalize()])
    model.prompts = dict(PROMPTS)
    return model


def matryoshka_dims(dim: int) -> list[int]:
    return [dim] + [d for d in (256, 128, 64) if d < dim]


def _load_hub(spec: dict) -> Dataset:
    from datasets import load_dataset

    return load_dataset(spec["hf_path"], spec.get("hf_config"), split=spec.get("split", "train"))


def load_pair_datasets(cfg: dict, loader: Callable[[dict], Dataset] | None = None) -> dict[str, Dataset]:
    """Load each pair/triplet dataset, rename its columns to anchor/positive[/negative], shuffle and cap it."""
    loader = loader or _load_hub
    out = {}
    for spec in cfg["datasets"]:
        ds = loader(spec)
        mapping = spec["columns"]
        ds = ds.select_columns(list(mapping)).rename_columns(mapping)
        ordered = [c for c in ("anchor", "positive", "negative") if c in ds.column_names]
        ds = ds.select_columns(ordered).shuffle(seed=int(cfg.get("seed", 0)))
        if spec.get("max_rows"):
            ds = ds.select(range(min(int(spec["max_rows"]), len(ds))))
        out[spec["name"]] = ds
    return out


def symmetric_names(cfg: dict) -> set[str]:
    return {d["name"] for d in cfg["datasets"] if d.get("symmetric")}


def column_prompts(datasets: dict[str, Dataset], symmetric: set[str]) -> dict[str, dict[str, str]]:
    out = {}
    for name, ds in datasets.items():
        if name in symmetric:
            out[name] = {c: QUERY for c in ds.column_names}
        else:
            out[name] = {c: (QUERY if c == "anchor" else PASSAGE) for c in ds.column_names}
    return out


def train_contrastive(cfg: dict, datasets: dict[str, Dataset] | None = None) -> Path:
    out_dir = Path(cfg["out_dir"])
    symmetric: set[str] = set(cfg.get("symmetric", []))
    if datasets is None:
        data_cfg = load_config(cfg["data_config"])
        datasets = load_pair_datasets(data_cfg)
        symmetric |= symmetric_names(data_cfg)

    run_id = cfg.get("run_id") or f"contrastive-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
    tracker = CostTracker(cfg.get("gpu", "free"), Path(cfg.get("cost_log", out_dir.parent / "costs.csv")), run_id)

    model = build_st_model(cfg["model"], int(cfg.get("max_seq_length", 512)))
    dim = model.get_embedding_dimension()
    base_loss = losses.CachedMultipleNegativesRankingLoss(model, scale=20.0,
                                                           mini_batch_size=int(cfg.get("mini_batch_size", 64)))
    loss = losses.MatryoshkaLoss(model, base_loss, matryoshka_dims=matryoshka_dims(dim))

    use_bf16 = bool(cfg.get("bf16", True)) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    wandb_on = bool(cfg.get("wandb", {}).get("enabled"))
    if wandb_on:
        import os

        os.environ.setdefault("WANDB_PROJECT", cfg["wandb"].get("project", "embedder"))
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=int(cfg.get("batch_size", 512)),
        learning_rate=float(cfg["lr"]),
        warmup_steps=float(cfg.get("warmup_ratio", 0.05)),  # a float < 1 is a ratio in transformers v5
        num_train_epochs=1,
        max_steps=int(cfg.get("max_steps", -1)),
        bf16=use_bf16,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        multi_dataset_batch_sampler=MultiDatasetBatchSamplers.PROPORTIONAL,
        prompts=column_prompts(datasets, symmetric),
        logging_steps=int(cfg.get("logging_steps", 25)),
        save_strategy="steps",
        save_steps=int(cfg.get("save_steps", 500)),
        save_total_limit=2,
        report_to=["wandb"] if wandb_on else "none",
        run_name=run_id,
        seed=int(cfg.get("seed", 0)),
    )
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=datasets, loss=loss,
                                         callbacks=[CostCapCallback(tracker, float(cfg.get("cap_usd", 0.0))),
                                                    WatchdogCallback()])
    resume = latest_complete_checkpoint(out_dir / "checkpoints")
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)

    model.prompts = dict(PROMPTS)
    model.save(str(out_dir))
    tracker.finish("ok")
    print(f"saved embedding model to {out_dir} (${tracker.spent_usd():.2f} on {tracker.gpu})")
    return out_dir
