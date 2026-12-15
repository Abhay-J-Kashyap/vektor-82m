"""Masked-language-model pretraining loop with resumable checkpoints and a dollar cap."""

from __future__ import annotations

import glob
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from embedder.checkpoint import load_latest_checkpoint, save_checkpoint
from embedder.convert import export_hf
from embedder.costs import CostTracker
from embedder import watchdog
from embedder.data import PackedShards, mask_tokens
from embedder.watchdog import NonFiniteGuard
from embedder.model import EncoderConfig, EncoderForMLM
from embedder.schedule import BudgetGuard, WSDSchedule


def _device(cfg: dict) -> torch.device:
    want = cfg.get("device")
    if want:
        return torch.device(want)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _param_groups(model: EncoderForMLM, weight_decay: float) -> list[dict]:
    decay, no_decay, seen = [], [], set()
    for name, p in model.named_parameters():
        if id(p) in seen:  # tied decoder/embedding weight appears once
            continue
        seen.add(id(p))
        is_matrix = p.ndim >= 2 and "embeddings" not in name
        (decay if is_matrix else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def _next_batch(stream: PackedShards, n: int) -> torch.Tensor | None:
    rows = []
    for _ in range(n):
        try:
            rows.append(next(stream))
        except StopIteration:
            return None
    return torch.stack(rows)


@torch.no_grad()
def _evaluate(model, val_paths: list[Path], cfg: dict, device, autocast) -> tuple[float, float]:
    if not val_paths:
        return float("nan"), float("nan")
    model.eval()
    stream = PackedShards(val_paths, cfg["seq_len"])
    gen = torch.Generator().manual_seed(12345)  # same masks every evaluation
    losses, correct, total = [], 0, 0
    for _ in range(int(cfg.get("val_batches", 8))):
        ids = _next_batch(stream, cfg["micro_batch"])
        if ids is None:
            break
        inp, lab = mask_tokens(ids, gen, cfg.get("mask_rate", 0.3))
        inp, lab = inp.to(device), lab.to(device)
        with autocast():
            out = model(inp, None, lab)
        losses.append(out.loss.float().item())
        correct += (out.logits.argmax(-1) == lab[lab != -100]).sum().item()
        total += int((lab != -100).sum().item())
    model.train()
    if not losses:
        return float("nan"), float("nan")
    return sum(losses) / len(losses), correct / max(total, 1)


SPEND_FILE = "spend.json"


def _read_spend(ckpt_dir: Path) -> float:
    f = ckpt_dir / SPEND_FILE
    try:
        return float(json.loads(f.read_text())["spent_usd"])
    except (FileNotFoundError, KeyError, ValueError):
        return 0.0


def _write_spend(ckpt_dir: Path, usd: float) -> None:
    """Record total spend often (not only at checkpoints) so time lost to a preemption is still counted."""
    from embedder.checkpoint import AFTER_SAVE_HOOKS

    tmp = ckpt_dir / (SPEND_FILE + ".tmp")
    tmp.write_text(json.dumps({"spent_usd": usd}))
    os.replace(tmp, ckpt_dir / SPEND_FILE)
    for hook in AFTER_SAVE_HOOKS:
        hook()


def train(cfg: dict) -> dict:
    """Run (or resume) pretraining. Always writes a cost-log row, also when the run crashes."""
    ckpt_dir = Path(cfg["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    budget = cfg.get("budget", {"gpu": "free", "cap_usd": 0.0})
    run_id = cfg.get("run_id") or f"pretrain-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
    tracker = CostTracker(budget["gpu"], Path(cfg.get("cost_log", ckpt_dir / "costs.csv")), run_id)
    try:
        return _train(cfg, tracker, ckpt_dir, budget, run_id)
    except BaseException:
        if not tracker.finished:
            tracker.finish("error")
        raise


def _train(cfg: dict, tracker: CostTracker, ckpt_dir: Path, budget: dict, run_id: str) -> dict:
    device = _device(cfg)
    torch.manual_seed(int(cfg.get("seed", 0)))

    model_cfg = EncoderConfig.from_dict(cfg.get("model", {}))
    raw_model = EncoderForMLM(model_cfg).to(device)
    optimizer = torch.optim.AdamW(_param_groups(raw_model, float(cfg.get("weight_decay", 1e-5))),
                                  lr=float(cfg["peak_lr"]), betas=tuple(cfg.get("betas", (0.9, 0.98))),
                                  eps=1e-8, fused=device.type == "cuda")
    model = torch.compile(raw_model) if cfg.get("compile") else raw_model

    use_bf16 = bool(cfg.get("bf16")) and device.type == "cuda"

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast("cpu", enabled=False)

    seq_len, micro, accum = int(cfg["seq_len"]), int(cfg["micro_batch"]), int(cfg["grad_accum"])
    tokens_per_step = seq_len * micro * accum
    train_paths = [Path(p) for p in sorted(glob.glob(cfg["data"]["train_glob"]))]
    val_paths = [Path(p) for p in sorted(glob.glob(cfg["data"]["val_glob"]))]
    if not train_paths:
        raise FileNotFoundError(f"no training shards match {cfg['data']['train_glob']}")
    stream = PackedShards(train_paths, seq_len)
    available_steps = stream.num_windows // (micro * accum)
    planned = int(cfg["max_steps"]) if cfg.get("max_steps") else int(cfg["total_tokens"]) // tokens_per_step
    total_steps = min(planned, available_steps)
    if total_steps <= 0:
        raise ValueError("not enough data or tokens for a single step")
    schedule = WSDSchedule(float(cfg["peak_lr"]), round(float(cfg.get("warmup_frac", 0.02)) * total_steps),
                           total_steps, float(cfg.get("decay_frac", 0.1)))
    mask_gen = torch.Generator().manual_seed(int(cfg.get("seed", 0)) + 1)

    start_step, prev_spent = 0, _read_spend(ckpt_dir)
    ck = load_latest_checkpoint(ckpt_dir)
    if ck is not None:
        raw_model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["schedule"])
        start_step, prev_spent = int(ck["step"]), max(prev_spent, float(ck.get("spent_usd", 0.0)))
        stream.position = int(ck["data_position"])
        torch.set_rng_state(ck["rng_state"]["torch"])
        mask_gen.set_state(ck["rng_state"]["mask"])
        if torch.cuda.is_available() and ck["rng_state"].get("cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_state"]["cuda"])
        print(f"resumed from {Path(ck['path']).name} at step {start_step} (${prev_spent:.2f} already spent)")
    guard = BudgetGuard(tracker, float(budget.get("cap_usd", 0.0)), spent_before=prev_spent,
                        min_steps=int(cfg.get("guard_min_steps", 200)))
    guard.start(start_step)

    wandb_run = None
    if cfg.get("wandb", {}).get("enabled"):
        import wandb

        wandb_run = wandb.init(project=cfg["wandb"]["project"], name=run_id, config=cfg, resume="allow")

    def checkpoint(step: int) -> None:
        rng = {"torch": torch.get_rng_state(), "mask": mask_gen.get_state(),
               "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        save_checkpoint(ckpt_dir, step, raw_model, optimizer, stream.position, rng,
                        extra={"schedule": schedule.state_dict(), "model_config": model_cfg.to_dict(),
                               "spent_usd": guard.spent_usd()})

    every_steps = int(cfg.get("ckpt_every_steps", 0) or 0)
    every_minutes = float(cfg.get("ckpt_every_minutes", 0) or 0)
    last_ckpt_time = time.monotonic()
    guard_every = int(cfg.get("guard_every_steps", 100))
    eval_every = int(cfg.get("eval_every_steps", 500))
    stop_after = cfg.get("stop_after_steps")

    first_loss = last_loss = float("nan")
    nan_guard = NonFiniteGuard(int(cfg.get("nonfinite_patience", 3)))
    step = start_step
    window_t0, window_tokens = time.monotonic(), 0
    model.train()
    while step < schedule.total_steps:
        lr = schedule.lr(step)
        for g in optimizer.param_groups:
            g["lr"] = lr
        step_loss = 0.0
        for _ in range(accum):
            ids = _next_batch(stream, micro)
            if ids is None:
                break
            inp, lab = mask_tokens(ids, mask_gen, float(cfg.get("mask_rate", 0.3)))
            inp, lab = inp.to(device, non_blocking=True), lab.to(device, non_blocking=True)
            with autocast():
                out = model(inp, None, lab)
            (out.loss / accum).backward()
            step_loss += out.loss.detach().float().item() / accum
        else:
            nan_guard.observe(step_loss)  # raises after `patience` bad steps in a row
            if not math.isfinite(step_loss):  # skip the update so NaN never reaches the weights or a checkpoint
                optimizer.zero_grad(set_to_none=True)
                print(f"non-finite loss at step {step}; skipped this update", flush=True)
                continue
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            watchdog.beat()
            window_tokens += tokens_per_step
            if math.isnan(first_loss):
                first_loss = step_loss
            last_loss = step_loss

            if guard_every and step % guard_every == 0:
                _write_spend(ckpt_dir, guard.spent_usd())
                affordable = guard.observe(step)
                if affordable is not None and affordable < schedule.total_steps:
                    schedule.shrink_total(affordable, step)
                    print(f"budget guard: total steps -> {schedule.total_steps}, decay from {schedule.decay_start}")

            if eval_every and step % eval_every == 0:
                dt = time.monotonic() - window_t0  # training time only; evaluation is excluded
                val_loss, val_acc = _evaluate(model, val_paths, cfg, device, autocast)
                log = {"step": step, "train_loss": round(step_loss, 4), "val_loss": round(val_loss, 4),
                       "mlm_acc": round(val_acc, 4), "lr": lr, "tokens_per_s": round(window_tokens / max(dt, 1e-9)),
                       "spent_usd": round(guard.spent_usd(), 3), "total_steps": schedule.total_steps}
                print(json.dumps(log), flush=True)
                if wandb_run:
                    wandb_run.log(log, step=step)
                window_t0, window_tokens = time.monotonic(), 0

            due = (every_steps and step % every_steps == 0) or (
                every_minutes and time.monotonic() - last_ckpt_time >= every_minutes * 60)
            if due:
                checkpoint(step)
                last_ckpt_time = time.monotonic()
            if stop_after and step >= int(stop_after):
                tracker.finish("stopped")
                return {"final_step": step, "tokens_seen": step * tokens_per_step, "val_loss": float("nan"),
                        "spent_usd": guard.spent_usd(), "first_train_loss": first_loss,
                        "last_train_loss": last_loss}
            continue
        print("training data exhausted")
        break

    val_loss, val_acc = _evaluate(model, val_paths, cfg, device, autocast)
    if every_steps or every_minutes:
        checkpoint(step)
    export_hf(raw_model, ckpt_dir / "hf_final")
    spent = guard.spent_usd()
    _write_spend(ckpt_dir, spent)
    tracker.finish("ok")
    result = {"final_step": step, "tokens_seen": step * tokens_per_step, "val_loss": val_loss, "mlm_acc": val_acc,
              "spent_usd": spent, "first_train_loss": first_loss, "last_train_loss": last_loss}
    print(json.dumps({"final": result}), flush=True)
    if wandb_run:
        wandb_run.summary.update(result)
        wandb_run.finish()
    return result
