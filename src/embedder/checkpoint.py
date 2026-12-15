"""Atomic checkpoints: write to .tmp, fsync, rename. Resume from the newest file that loads."""

from __future__ import annotations

import os
from pathlib import Path

import torch

KEEP = 3
# Called after every successful save (Modal registers volume.commit here so checkpoints survive preemption).
AFTER_SAVE_HOOKS: list = []


def save_checkpoint(ckpt_dir: Path, step: int, model, optimizer, data_position: int, rng_state: dict,
                    extra: dict | None = None) -> Path:
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final = ckpt_dir / f"ckpt_{step:07d}.pt"
    tmp = final.with_suffix(".pt.tmp")
    payload = {"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "data_position": data_position, "rng_state": rng_state, **(extra or {})}
    with open(tmp, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)
    for old in sorted(ckpt_dir.glob("ckpt_*.pt"))[:-KEEP]:
        old.unlink()
    for hook in AFTER_SAVE_HOOKS:
        hook()
    return final


def load_latest_checkpoint(ckpt_dir: Path) -> dict | None:
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.exists():
        return None
    for path in sorted(ckpt_dir.glob("ckpt_*.pt"), reverse=True):
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:  # half-written or corrupt: fall back to the next newest
            print(f"skipping unreadable checkpoint {path.name}: {type(e).__name__}")
            continue
        ck["path"] = str(path)
        return ck
    return None
