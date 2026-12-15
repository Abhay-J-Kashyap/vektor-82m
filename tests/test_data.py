import numpy as np
import torch
from datasets import IterableDataset

from embedder.data import PackedShards, SourceSpec, mask_tokens, stream_mixture, write_shards
from embedder.tokenizer import EOT_ID, MASK_ID, build_tokenizer


def _all_tokens(d):
    return np.concatenate([np.fromfile(p, dtype=np.uint16) for p in sorted(d.glob("*.bin"))])


def test_write_shards_layout(tmp_path):
    tok = build_tokenizer()
    docs = [("a", "hello world"), ("b", "foo bar baz")] * 50
    rep = write_shards(docs, tok, tmp_path, shard_tokens=64, total_tokens=400)
    arr = np.concatenate([np.fromfile(p, dtype=np.uint16) for p in sorted(tmp_path.glob("shard_*.bin"))]
                         + [np.fromfile(p, dtype=np.uint16) for p in sorted(tmp_path.glob("val_*.bin"))])
    assert rep["total_tokens"] == 400 == len(arr) and arr[2] == EOT_ID  # "hello world" is 2 tokens
    assert set(rep["tokens_by_source"]) == {"a", "b"}
    assert sum(rep["tokens_by_source"].values()) == 400


def test_write_shards_holds_out_last_shard_as_val(tmp_path):
    write_shards([("a", "hello world")] * 100, build_tokenizer(), tmp_path, shard_tokens=64, total_tokens=256)
    assert sorted(p.name for p in tmp_path.glob("*.bin")) == [
        "shard_00000.bin", "shard_00001.bin", "shard_00002.bin", "val_00000.bin"]


def test_write_shards_skips_empty_docs(tmp_path):
    write_shards([("a", "hi"), ("a", "   "), ("a", ""), ("a", "yo")], build_tokenizer(), tmp_path, 64, 4)
    arr = _all_tokens(tmp_path)
    assert len(arr) == 4
    assert not any(arr[i] == arr[i + 1] == EOT_ID for i in range(len(arr) - 1))


def test_packed_shards_resume(tmp_path):
    np.arange(1000, dtype=np.uint16).tofile(tmp_path / "shard_00000.bin")
    it = PackedShards([tmp_path / "shard_00000.bin"], seq_len=10)
    for _ in range(7):
        next(it)
    pos = it.position
    expected = next(it)
    assert torch.equal(next(PackedShards([tmp_path / "shard_00000.bin"], 10, position=pos)), expected)


def test_packed_shards_crosses_shard_boundary(tmp_path):
    np.arange(0, 15, dtype=np.uint16).tofile(tmp_path / "shard_00000.bin")
    np.arange(15, 30, dtype=np.uint16).tofile(tmp_path / "shard_00001.bin")
    windows = list(PackedShards(sorted(tmp_path.glob("shard_*.bin")), seq_len=10))
    assert len(windows) == 3 and windows[1].tolist() == list(range(10, 20))


def test_masking_rates():
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(4, 32000, (200, 512))
    ids[:, 0] = EOT_ID
    inp, lab = mask_tokens(ids, g)
    sel = lab != -100
    assert abs(sel.float().mean() - 0.3) < 0.01 and not sel[:, 0].any()
    assert abs((inp[sel] == MASK_ID).float().mean() - 0.8) < 0.02
    assert abs((inp[sel] == ids[sel]).float().mean() - 0.1) < 0.02
    assert torch.equal(lab[sel], ids[sel]) and torch.equal(inp[~sel], ids[~sel])


def test_stream_mixture_tags_sources():
    def fake(name):
        return IterableDataset.from_generator(lambda: ({"body": f"{name} doc {i}"} for i in range(50)))

    sources = [SourceSpec("x", "fake/x", None, "train", "body", 0.5),
               SourceSpec("y", "fake/y", None, "train", "body", 0.5)]
    out = list(stream_mixture(sources, seed=0, loader=lambda s: fake(s.name)))
    names = {n for n, _ in out}
    assert names == {"x", "y"} and all(t.startswith(n) for n, t in out)


def test_prepare_data_cli_end_to_end(tmp_path, monkeypatch):
    import json

    import embedder.data as data
    from embedder.cli import main

    monkeypatch.setattr(data, "_load_hub", lambda s: IterableDataset.from_generator(
        lambda: ({s.text_field: f"{s.name} says hello {i}"} for i in range(5000))))
    rc = main(["prepare-data", "--config", "configs/data.yaml", "--set", f"out_dir={tmp_path}",
               "--set", "total_tokens=5000", "--set", "shard_tokens=1000"])
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rc == 0 and rep["total_tokens"] == 5000 and len(rep["tokens_by_source"]) == 4


def test_prepare_data_rejects_single_shard_setup(tmp_path):
    import pytest

    from embedder.data import prepare_data

    with pytest.raises(ValueError, match="shard_tokens"):
        prepare_data({"sources": [], "seed": 0, "out_dir": str(tmp_path),
                      "total_tokens": 60_000_000, "shard_tokens": 100_000_000})


def test_write_shards_logs_rate_and_eta(tmp_path, capsys):
    from embedder.data import write_shards
    from embedder.tokenizer import build_tokenizer

    docs = (("x", "hello world " * 50) for _ in range(400))
    write_shards(docs, build_tokenizer(), tmp_path, shard_tokens=5_000, total_tokens=20_000,
                 batch_docs=10, log_every=5_000)
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("tokenized"))
    assert "tok/s" in line and "eta" in line


def test_write_shards_beats_the_watchdog(tmp_path):
    from embedder import watchdog
    from embedder.data import write_shards
    from embedder.tokenizer import build_tokenizer

    class Counter:
        beats = 0

        def beat(self):
            Counter.beats += 1

    watchdog.activate(Counter())
    try:
        docs = (("x", "hello world " * 50) for _ in range(400))
        write_shards(docs, build_tokenizer(), tmp_path, shard_tokens=5_000, total_tokens=20_000, batch_docs=10)
    finally:
        watchdog.deactivate()
    assert Counter.beats >= 3
