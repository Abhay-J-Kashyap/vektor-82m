"""Fixed MTEB English subset, run the same way for every model, plus the results table."""

from __future__ import annotations

import json
from pathlib import Path

import mteb
from mteb.models.abs_encoder import get_prompt_name
from mteb.types import PromptType

from embedder.eval_tasks import MTEB_TASKS

TYPE_ORDER = ["Retrieval", "STS", "Classification", "Clustering", "PairClassification", "Reranking"]


def _task_types() -> dict[str, str]:
    return {t.metadata.name: t.metadata.type for t in mteb.get_tasks(tasks=MTEB_TASKS)}


def resolve_prompt(prompts: dict, task_name: str, task_type: str, prompt_type: str | None) -> str | None:
    """The prompt MTEB will prepend for this task, using MTEB's own lookup function."""
    meta = mteb.get_task(task_name).metadata
    if meta.type != task_type:
        raise ValueError(f"{task_name} is a {meta.type} task, not {task_type}")
    name = get_prompt_name(prompts, meta, PromptType(prompt_type) if prompt_type else None)
    return prompts[name] if name else None


def with_oom_backoff(run, batch_size: int):
    """Call run(batch) and, on a CUDA out-of-memory error, retry at half the batch (down to 1). Returns
    (result, batch used). The same rule applies to every model, and the batch size does not change the
    embeddings, only memory use and speed: it is for models with long inputs (e.g. no max_seq_length)."""
    import gc

    import torch

    batch = batch_size
    while True:
        try:
            return run(batch), batch
        except torch.OutOfMemoryError:
            if batch <= 1:
                raise
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            batch //= 2
            print(f"CUDA out of memory: retrying at batch {batch}", flush=True)


def to_fp16(model) -> None:
    """Cast a model's weights to fp16. mteb's wrappers keep the SentenceTransformer in `.model`.
    Raises if it can't, so no model is silently evaluated at a different precision from the others."""
    target = getattr(model, "model", model)
    if not callable(getattr(target, "half", None)):
        raise ValueError(f"cannot cast {type(model).__name__} to fp16")
    target.half()


def run_mteb(model_id_or_path: str, out_dir: Path, reference: bool = False, batch_size: int = 128,
             tasks: list[str] | None = None, fp16: bool = False) -> dict[str, float]:
    """Main score per task (all of MTEB_TASKS, or the given subset). Our models load as SentenceTransformers
    (with their saved prompts); reference models load via mteb.get_model so their official prompts apply."""
    if reference:
        model = mteb.get_model(model_id_or_path)
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_id_or_path, trust_remote_code=False)
    if fp16:
        to_fp16(model)
    # Locally loaded models all share MTEB's placeholder name/revision, so a cached result from an earlier
    # checkpoint would be reused silently: always recompute our own models.
    result = mteb.evaluate(model, mteb.get_tasks(tasks=tasks or MTEB_TASKS), encode_kwargs={"batch_size": batch_size},
                           cache=mteb.ResultCache(cache_path=str(Path(out_dir) / "mteb_cache")),
                           overwrite_strategy="only-missing" if reference else "always")
    scores = {tr.task_name: float(tr.get_score()) for tr in result.task_results}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mteb_scores.json").write_text(json.dumps(scores, indent=2))
    return scores


def results_table(results: dict[str, dict[str, float]]) -> str:
    """Markdown table: one row per model, one column per task type (mean of its tasks), and the overall mean
    of the task-type averages. Scores are shown as fractions with 3 decimals (2 decimals can turn a 0.03 gap
    into 0.02); missing models show n/a."""
    types = _task_types()
    cols = [t for t in TYPE_ORDER if t in set(types.values())]
    # A row's overall is only comparable if it covers every task type that any row covers.
    covered = {types[task] for scores in results.values() for task in scores}
    lines = ["| model | " + " | ".join(cols) + " | overall |", "|---" * (len(cols) + 2) + "|"]
    for model, scores in results.items():
        if not scores:
            lines.append(f"| {model} | " + " | ".join(["n/a"] * (len(cols) + 1)) + " |")
            continue
        by_type: dict[str, list[float]] = {}
        for task, s in scores.items():
            by_type.setdefault(types[task], []).append(s)
        avgs = {t: sum(v) / len(v) for t, v in by_type.items()}
        cells = [f"{avgs[c]:.3f}" if c in avgs else "–" for c in cols]
        overall = f"{sum(avgs.values()) / len(avgs):.3f}" if covered <= set(avgs) else "–"
        lines.append(f"| {model} | " + " | ".join(cells) + f" | {overall} |")
    return "\n".join(lines)


def evaluate_from_config(cfg: dict, only: list[str] | None = None, table_only: bool = False) -> str:
    """Run every configured model (or `only` some), save scores under results/, and write the table."""
    results_dir = Path(cfg.get("results_dir", "results"))
    entries = [{"name": m["name"], "path": m["path"], "reference": False} for m in cfg.get("models", [])]
    entries += [{"name": r.split("/")[-1], "path": r, "reference": True} for r in cfg.get("references", [])]
    for e in entries:
        group = "references" if e["reference"] else e["name"]
        if table_only or (only and e["name"] not in only and group not in only):
            continue
        try:
            run_mteb(e["path"], results_dir / e["name"], reference=e["reference"],
                     batch_size=int(cfg.get("batch_size", 128)), fp16=bool(cfg.get("fp16", False)))
        except Exception as exc:  # e.g. a reference model that will not load: report it, keep going
            print(f"{e['name']}: evaluation failed ({type(exc).__name__}: {exc}); marked n/a")
            (results_dir / e["name"]).mkdir(parents=True, exist_ok=True)
            (results_dir / e["name"] / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
    collected = {}
    for e in entries:
        f = results_dir / e["name"] / "mteb_scores.json"
        collected[e["name"]] = json.loads(f.read_text()) if f.exists() else {}
    table = results_table(collected)
    (results_dir / "README_table.md").write_text(table + "\n")
    print(table)
    return table
