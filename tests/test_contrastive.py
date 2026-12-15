import numpy as np
import pytest
from datasets import Dataset
from sentence_transformers import SentenceTransformer

from embedder.config import load_config
from embedder.contrastive import (
    PROMPTS,
    build_st_model,
    column_prompts,
    load_pair_datasets,
    matryoshka_dims,
    train_contrastive,
)


def test_column_prompts():
    ds = {"nli": Dataset.from_dict({"anchor": ["a"], "positive": ["b"], "negative": ["c"]}),
          "nq": Dataset.from_dict({"anchor": ["q"], "positive": ["p"]})}
    p = column_prompts(ds, symmetric={"nli"})
    assert p["nli"] == {"anchor": "query: ", "positive": "query: ", "negative": "query: "}
    assert p["nq"] == {"anchor": "query: ", "positive": "passage: "}


def test_matryoshka_dims():
    assert matryoshka_dims(576) == [576, 256, 128, 64]
    assert matryoshka_dims(768) == [768, 256, 128, 64]
    assert matryoshka_dims(64) == [64]


def test_load_pair_datasets_renames_and_caps():
    raw = {"src_a": Dataset.from_dict({"query": [f"q{i}" for i in range(10)], "answer": [f"a{i}" for i in range(10)]}),
           "src_b": Dataset.from_dict({"premise": ["p"] * 3, "hypothesis": ["h"] * 3, "contra": ["c"] * 3})}
    cfg = {"seed": 0, "datasets": [
        {"name": "a", "hf_path": "src_a", "columns": {"query": "anchor", "answer": "positive"}, "max_rows": 4},
        {"name": "b", "hf_path": "src_b", "symmetric": True,
         "columns": {"premise": "anchor", "hypothesis": "positive", "contra": "negative"}, "max_rows": 100}]}
    out = load_pair_datasets(cfg, loader=lambda spec: raw[spec["hf_path"]])
    assert out["a"].column_names == ["anchor", "positive"] and len(out["a"]) == 4
    assert out["b"].column_names == ["anchor", "positive", "negative"] and len(out["b"]) == 3


def test_no_stack_exchange_training_data():
    cfg = load_config("configs/contrastive_data.yaml")
    names = " ".join(d["hf_path"].lower() + d["name"].lower() for d in cfg["datasets"])
    assert "stackexchange" not in names and "stack-exchange" not in names


def test_tiny_training_saves_usable_model(tmp_path, tiny_hf_dir):
    rows = {"anchor": [f"question {i}" for i in range(64)], "positive": [f"answer {i}" for i in range(64)]}
    cfg = load_config("configs/contrastive_tiny.yaml") | {"model": str(tiny_hf_dir), "out_dir": str(tmp_path / "st")}
    out = train_contrastive(cfg, datasets={"toy": Dataset.from_dict(rows)})
    m = SentenceTransformer(str(out))
    assert m.prompts["query"] == "query: " and m.prompts["document"] == "passage: "
    v = m.encode(["x"], prompt_name="query")
    assert abs(np.linalg.norm(v) - 1) < 1e-4


def test_long_input_truncates(tiny_hf_dir):
    m = build_st_model(str(tiny_hf_dir))
    long = "word " * 3000
    ids = m.tokenizer(long, truncation=True, max_length=512)["input_ids"]
    short = m.tokenizer.decode(ids[1:-1])
    assert np.allclose(m.encode([long]), m.encode([short]), atol=1e-4)


def test_batch_padding_does_not_change_vector(tiny_hf_dir):
    m = build_st_model(str(tiny_hf_dir))
    alone = m.encode(["short text"])
    batched = m.encode(["short text", "a much longer text " * 20])[0:1]
    assert np.allclose(alone, batched, atol=1e-4)


def test_prompts_keys():
    assert PROMPTS == {"query": "query: ", "document": "passage: ", "STS": "query: ", "Classification": "query: ",
                       "Clustering": "query: ", "PairClassification": "query: ", "AskUbuntuDupQuestions": "query: "}


def test_baseline_and_own_differ_only_in_model_lr_output():
    base = load_config("configs/contrastive_baseline.yaml")
    own = load_config("configs/contrastive_own.yaml")
    diff = {k for k in base.keys() | own.keys() if base.get(k) != own.get(k)}
    assert diff == {"model", "lr", "out_dir", "cap_usd"}  # cap_usd is a spending limit, not a training setting
    assert base["batch_size"] == 512 and base["model"] == "answerdotai/ModernBERT-base"


def test_contrastive_cli_is_wired():
    from embedder.cli import HANDLERS

    assert "contrastive" in HANDLERS


def test_cost_cap_callback_stops_and_saves():
    from types import SimpleNamespace

    from embedder.contrastive import CostCapCallback

    class Tracker:
        def __init__(self, usd):
            self.usd = usd

        def spent_usd(self):
            return self.usd

    control = SimpleNamespace(should_training_stop=False, should_save=False)
    CostCapCallback(Tracker(3.0), cap_usd=5.0).on_step_end(None, None, control)
    assert control.should_training_stop is False
    CostCapCallback(Tracker(5.1), cap_usd=5.0).on_step_end(None, None, control)
    assert control.should_training_stop is True and control.should_save is True


RUN_CONFIGS = ("contrastive_own", "contrastive_ettin68m", "contrastive_distilroberta")


def test_contrastive_configs_have_cost_caps():
    for name in ("contrastive_baseline",) + RUN_CONFIGS:
        cap = load_config(f"configs/{name}.yaml")["cap_usd"]
        assert 0 < cap <= 6.0


def test_baselines_get_the_identical_recipe():
    own = load_config("configs/contrastive_own.yaml")
    expected = {"ettin68m": ("jhu-clsp/ettin-encoder-68m", 4.0), "distilroberta": ("distilbert/distilroberta-base", 3.0)}
    for name, (model, cap) in expected.items():
        cfg = load_config(f"configs/contrastive_{name}.yaml")
        diff = {k for k in cfg.keys() | own.keys() if cfg.get(k) != own.get(k)}
        assert diff <= {"model", "lr", "out_dir", "cap_usd"}, diff
        assert cfg["model"] == model and cfg["cap_usd"] == cap and cfg["lr"] == 1e-4
        assert cfg["max_seq_length"] == 512


def test_every_contrastive_run_has_its_own_out_dir():
    # A shared out_dir would make the trainer "resume" from another model's checkpoints.
    dirs = [load_config(f"configs/{n}.yaml")["out_dir"] for n in ("contrastive_baseline",) + RUN_CONFIGS]
    assert len(set(dirs)) == len(dirs), dirs


def test_resume_picks_newest_complete_trainer_checkpoint(tmp_path):
    from embedder.contrastive import latest_complete_checkpoint

    ck = tmp_path / "checkpoints"
    for n, complete in ((250, True), (500, True), (750, False)):
        d = ck / f"checkpoint-{n}"
        d.mkdir(parents=True)
        if complete:
            (d / "trainer_state.json").write_text("{}")
    assert latest_complete_checkpoint(ck) == ck / "checkpoint-500"
    assert not (ck / "checkpoint-750").exists()  # incomplete directory removed
    assert latest_complete_checkpoint(tmp_path / "none") is None


def test_watchdog_callback_beats_and_stops_on_nonfinite_loss():
    import math

    import pytest

    from embedder import watchdog
    from embedder.contrastive import WatchdogCallback
    from embedder.watchdog import StopRun

    class Counter:
        beats = 0

        def beat(self):
            Counter.beats += 1

    cb = WatchdogCallback(patience=2)
    watchdog.activate(Counter())
    try:
        cb.on_step_end(None, None, None)
        cb.on_log(None, None, None, logs={"loss": 0.5})
        cb.on_log(None, None, None, logs={"loss": math.nan})
        with pytest.raises(StopRun):
            cb.on_log(None, None, None, logs={"loss": math.nan})
    finally:
        watchdog.deactivate()
    assert Counter.beats == 1
