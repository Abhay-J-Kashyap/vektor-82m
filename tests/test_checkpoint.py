import torch

from embedder.checkpoint import load_latest_checkpoint, save_checkpoint


def _save(tmp_path, step):
    m = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(m.parameters())
    return save_checkpoint(tmp_path, step, m, opt, data_position=step * 2, rng_state={"x": 1},
                           extra={"model_config": {}})


def test_resume_ignores_partial_checkpoint(tmp_path):
    _save(tmp_path, 10)
    (tmp_path / "ckpt_0000020.pt.tmp").write_bytes(b"partial")
    (tmp_path / "ckpt_0000030.pt").write_bytes(b"corrupt")
    ck = load_latest_checkpoint(tmp_path)
    assert ck["step"] == 10 and ck["data_position"] == 20


def test_keeps_newest_three(tmp_path):
    for s in (1, 2, 3, 4, 5):
        _save(tmp_path, s)
    assert sorted(p.name for p in tmp_path.glob("ckpt_*.pt")) == [
        "ckpt_0000003.pt", "ckpt_0000004.pt", "ckpt_0000005.pt"]


def test_no_checkpoint_returns_none(tmp_path):
    assert load_latest_checkpoint(tmp_path) is None
    assert load_latest_checkpoint(tmp_path / "missing") is None


def test_after_save_hooks_run(tmp_path):
    from embedder import checkpoint

    calls = []
    checkpoint.AFTER_SAVE_HOOKS.append(lambda: calls.append(1))
    try:
        _save(tmp_path, 1)
    finally:
        checkpoint.AFTER_SAVE_HOOKS.clear()
    assert calls == [1]
