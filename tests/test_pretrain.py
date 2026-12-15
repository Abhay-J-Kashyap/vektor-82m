from transformers import AutoModel

from embedder.config import load_config
from embedder.data import write_shards
from embedder.pretrain import train
from embedder.tokenizer import build_tokenizer


def _data(tmp_path):
    sentences = ["the cat sat on the mat. ", "a dog ran in the park. ", "birds fly over the sea. "]
    docs = [("a", sentences[i % 3] * 20) for i in range(600)]
    write_shards(docs, build_tokenizer(), tmp_path / "data", 50_000, 200_000)
    return {"train_glob": str(tmp_path / "data/shard_*.bin"), "val_glob": str(tmp_path / "data/val_*.bin")}


def test_tiny_run_learns_and_resumes_identically(tmp_path):
    data = _data(tmp_path)
    base = load_config("configs/pretrain_tiny.yaml") | {"ckpt_every_minutes": 0, "ckpt_every_steps": 20, "data": data}
    a = train(base | {"ckpt_dir": str(tmp_path / "a"), "max_steps": 40})
    b_cfg = base | {"ckpt_dir": str(tmp_path / "b")}
    train(b_cfg | {"max_steps": 40, "stop_after_steps": 20})  # simulates a kill after the step-20 checkpoint
    b = train(b_cfg | {"max_steps": 40})  # resumes from step 20
    assert b["final_step"] == a["final_step"] == 40
    assert abs(b["last_train_loss"] - a["last_train_loss"]) < 1e-5
    assert a["last_train_loss"] < 0.8 * a["first_train_loss"]


def test_run_exports_hf_model_and_logs_cost(tmp_path):
    data = _data(tmp_path)
    cfg = load_config("configs/pretrain_tiny.yaml") | {"data": data, "ckpt_dir": str(tmp_path / "c"), "max_steps": 5,
                                                       "cost_log": str(tmp_path / "costs.csv")}
    out = train(cfg)
    assert out["final_step"] == 5 and out["val_loss"] > 0
    assert AutoModel.from_pretrained(tmp_path / "c" / "hf_final").config.model_type == "modernbert"
    assert (tmp_path / "costs.csv").read_text().count("\n") == 2


def test_budget_cap_shortens_run(tmp_path, monkeypatch):
    import embedder.costs as costs

    data = _data(tmp_path)
    monkeypatch.setitem(costs.GPU_RATES, "fake", 3600.0)  # $1 per second
    cfg = load_config("configs/pretrain_tiny.yaml") | {
        "data": data, "ckpt_dir": str(tmp_path / "d"), "max_steps": 400,
        "budget": {"gpu": "fake", "cap_usd": 1.0}, "guard_every_steps": 2, "guard_min_steps": 2}
    out = train(cfg)
    assert out["final_step"] < 400


def test_full_config_matches_spec():
    cfg = load_config("configs/pretrain_80m.yaml")
    assert cfg["seq_len"] * cfg["micro_batch"] * cfg["grad_accum"] == 524_288
    assert cfg["budget"] == {"gpu": "H100", "cap_usd": 20.0} and cfg["total_tokens"] == 8_000_000_000
    assert cfg["mask_rate"] == 0.3 and cfg["decay_frac"] == 0.1 and cfg["warmup_frac"] == 0.02


def test_export_cli_from_checkpoint_dir(tmp_path):
    from embedder.cli import main

    data = _data(tmp_path)
    cfg = load_config("configs/pretrain_tiny.yaml") | {"data": data, "ckpt_dir": str(tmp_path / "e"),
                                                       "max_steps": 4, "ckpt_every_steps": 2}
    train(cfg)
    assert main(["export", "--checkpoint", str(tmp_path / "e"), "--out", str(tmp_path / "hf")]) == 0
    assert AutoModel.from_pretrained(tmp_path / "hf").config.num_hidden_layers == 2


def test_throughput_excludes_eval_time(tmp_path, monkeypatch, capsys):
    import json
    import time

    import embedder.pretrain as pt

    def slow_eval(*a, **k):
        time.sleep(1.0)
        return 1.0, 0.5

    monkeypatch.setattr(pt, "_evaluate", slow_eval)
    data = _data(tmp_path)
    cfg = load_config("configs/pretrain_tiny.yaml") | {"data": data, "ckpt_dir": str(tmp_path / "t"),
                                                       "max_steps": 4, "eval_every_steps": 2}
    train(cfg)
    logs = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith('{"step"')]
    tokens_per_step = 64 * 8
    # two steps per window; if the 1 s eval were counted, throughput would be below 2 * 512 / 1 s
    assert logs[1]["tokens_per_s"] > 2 * tokens_per_step / 1.0


def test_smoke_config_extends_full_size():
    cfg = load_config("configs/pretrain_smoke.yaml")
    assert cfg["model"]["hidden"] == 576 and cfg["budget"]["gpu"] == "free"
    assert cfg["seq_len"] * cfg["micro_batch"] * cfg["grad_accum"] == 524_288
    assert cfg["data"]["train_glob"].startswith("/kaggle/") and cfg["compile"] is False


def test_spend_is_recorded_between_checkpoints_and_used_on_resume(tmp_path, monkeypatch):
    import json

    import embedder.costs as costs

    data = _data(tmp_path)
    monkeypatch.setitem(costs.GPU_RATES, "fake", 36.0)  # 1 cent per second
    cfg = load_config("configs/pretrain_tiny.yaml") | {
        "data": data, "ckpt_dir": str(tmp_path / "s"), "max_steps": 20, "ckpt_every_steps": 10,
        "stop_after_steps": 10, "budget": {"gpu": "fake", "cap_usd": 100.0}, "guard_every_steps": 2}
    train(cfg)
    spend_file = tmp_path / "s" / "spend.json"
    recorded = json.loads(spend_file.read_text())["spent_usd"]
    spend_file.write_text(json.dumps({"spent_usd": recorded + 50.0}))  # time lost after the last checkpoint
    out = train(cfg | {"stop_after_steps": None})
    assert out["spent_usd"] >= recorded + 50.0


def test_crash_still_logs_a_cost_row(tmp_path, monkeypatch):
    import pytest

    import embedder.pretrain as pt

    data = _data(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(pt, "mask_tokens", boom)
    cfg = load_config("configs/pretrain_tiny.yaml") | {"data": data, "ckpt_dir": str(tmp_path / "x"), "max_steps": 3,
                                                       "cost_log": str(tmp_path / "costs.csv")}
    with pytest.raises(RuntimeError):
        train(cfg)
    rows = (tmp_path / "costs.csv").read_text().splitlines()
    assert len(rows) == 2 and ",error," in rows[1]


def test_nonfinite_loss_stops_run_without_checkpoint(tmp_path, monkeypatch):
    import pytest

    from embedder.model import EncoderForMLM
    from embedder.watchdog import StopRun

    orig = EncoderForMLM.forward

    def poisoned(self, *a, **k):
        out = orig(self, *a, **k)
        return out._replace(loss=out.loss * float("nan"))

    monkeypatch.setattr(EncoderForMLM, "forward", poisoned)
    data = _data(tmp_path)
    cfg = load_config("configs/pretrain_tiny.yaml") | {"data": data, "ckpt_dir": str(tmp_path / "n"), "max_steps": 30,
                                                       "ckpt_every_minutes": 0, "ckpt_every_steps": 20}
    with pytest.raises(StopRun, match="non-finite"):
        train(cfg)
    assert not list((tmp_path / "n").glob("ckpt_*"))
