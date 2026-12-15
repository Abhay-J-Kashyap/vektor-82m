"""Modal entry points. Each one runs the same CLI you run locally, on the right hardware.

One-time setup (on your machine):
    pip install modal && modal setup
    modal secret create wandb WANDB_API_KEY=...        # free account at wandb.ai
    modal secret create huggingface HF_TOKEN=...       # read token is enough for data prep; write token for release

Usage:
    modal run modal_app.py::prepare_data --config configs/data.yaml
    modal run modal_app.py::bench_h100 --config configs/pretrain_80m.yaml
    modal run --detach modal_app.py::pretrain --config configs/pretrain_80m.yaml
    modal run --detach modal_app.py::contrastive --config configs/contrastive_own.yaml   # or _ettin68m / _distilroberta
    modal run modal_app.py::export --checkpoint /vol/pretrain --out /vol/pretrain/hf_export
    modal run modal_app.py::eval_prefetch                      # then, never with --detach:
    modal run modal_app.py::eval_run --stage own               # our model's 3 groups (a check)
    modal run modal_app.py::eval_run --stage rest              # the other 18 (model, group) jobs
Download results:  modal volume get embedder-vol <path> <local path>
"""

from __future__ import annotations

import os

import modal

ROOT = "/root"
VOLUME_PATH = "/vol"

app = modal.App("embedder")
volume = modal.Volume.from_name("embedder-vol", create_if_missing=True)

# torch.compile (Triton) builds a small C launcher at runtime, so the image needs a C compiler.
APT_PACKAGES = ["build-essential"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(*APT_PACKAGES)
    .pip_install_from_requirements("requirements.txt")
    .env({"TOKENIZERS_PARALLELISM": "true", "HF_HOME": f"{VOLUME_PATH}/hf_cache"})
    .add_local_dir("configs", f"{ROOT}/configs")
    .add_local_dir("assets", f"{ROOT}/assets")
    .add_local_python_source("embedder")
)

wandb_secret = modal.Secret.from_name("wandb")
# A Hub read token for functions that download datasets/models: anonymous requests from shared cloud IPs
# can be rate-limited partway through a multi-hour download.
HUB_SECRET_NAME = "huggingface"
hub_secret = modal.Secret.from_name(HUB_SECRET_NAME)
HUB_FUNCTIONS = ["prepare_data", "contrastive"]

# Worst-case bills if something hangs: pretraining 6 h x $3.95 = $23.70 (its budget guard stops it at $20 first);
# contrastive 3 h x $1.95 = $5.85 per run (CostCapCallback stops it at the config's cap_usd first).
PRETRAIN_TIMEOUT_S = 6 * 3600
CONTRASTIVE_TIMEOUT_S = 3 * 3600


# Container CPU and memory are billed on top of the GPU; the in-loop cost trackers count only the GPU.
CONTAINER_OVERHEAD = 1.05
# prepare_data's container: 16 cores x $0.0472/h + 32 GiB x $0.008/h.
DATA_PREP_RATE_PER_HOUR = 1.02


def watchdog_settings(stage: str, cfg: dict) -> dict | None:
    """Keyword arguments for `Watchdog` per paid stage, or None for stages that don't need one (export).
    Each hard cap sits a little above the stage's in-loop cap, so the in-loop guard normally stops first
    and saves cleanly; the watchdog only acts if that guard can't run (a hang) or fails."""
    import posixpath

    from embedder.watchdog import MARKER_NAME

    cost_log = cfg.get("cost_log", f"{VOLUME_PATH}/costs.csv")
    if stage == "pretrain":
        from pathlib import Path

        from embedder.costs import GPU_RATES
        from embedder.pretrain import _read_spend

        budget = cfg.get("budget", {"gpu": "H100", "cap_usd": 20.0})
        already = _read_spend(Path(cfg["ckpt_dir"]))  # earlier attempts (preemptions, reruns) count against the cap
        return dict(rate_per_hour=GPU_RATES[budget["gpu"]] * CONTAINER_OVERHEAD,
                    cap_usd=max(float(budget["cap_usd"]) * 1.08 - already, 1.0),
                    stall_s=20 * 60, grace_s=40 * 60,
                    marker_path=posixpath.join(cfg["ckpt_dir"], MARKER_NAME), cost_log=cost_log)
    if stage == "contrastive":
        from embedder.costs import GPU_RATES

        return dict(rate_per_hour=GPU_RATES[cfg["gpu"]] * CONTAINER_OVERHEAD,
                    cap_usd=float(cfg["cap_usd"]) + 0.5,
                    stall_s=20 * 60, grace_s=60 * 60,  # first beat waits for model + dataset downloads
                    marker_path=posixpath.join(cfg["out_dir"], MARKER_NAME), cost_log=cost_log)
    if stage == "prepare-data":
        return dict(rate_per_hour=DATA_PREP_RATE_PER_HOUR, cap_usd=4.5,
                    stall_s=15 * 60, grace_s=30 * 60,
                    marker_path=posixpath.join(cfg["out_dir"], MARKER_NAME), cost_log=cost_log)
    return None


def _run(stage: str, config: str | None = None, sets: list[str] | None = None, extra: list[str] | None = None) -> int:
    os.chdir(ROOT)  # configs/ and assets/ are resolved from the working directory
    from embedder import checkpoint, watchdog
    from embedder.cli import main
    from embedder.config import apply_overrides, load_config

    cfg = apply_overrides(load_config(config) if config else {}, sets or [])
    settings = watchdog_settings(stage, cfg)
    if settings:
        # Before anything else: a tripped or diverged earlier attempt blocks Modal's automatic retries.
        watchdog.refuse_if_tripped(settings["marker_path"])

    if volume.commit not in checkpoint.AFTER_SAVE_HOOKS:
        checkpoint.AFTER_SAVE_HOOKS.append(volume.commit)

    argv = [stage] + (["--config", config] if config else []) + (extra or [])
    for s in sets or []:
        argv += ["--set", s]
    wd = None
    if settings:
        wd = watchdog.Watchdog(stage=stage, **settings, before_kill=volume.commit).start()
        watchdog.activate(wd)
    try:
        return main(argv)
    except watchdog.StopRun as e:
        if settings:
            watchdog.write_marker(settings["marker_path"], stage, str(e))
        raise
    finally:
        if wd is not None:
            wd.stop()  # a warm container that stays alive after a normal finish must never trip
        watchdog.deactivate()
        volume.commit()


def bench_runs(steps: int) -> tuple[list[str], list[str]]:
    """Two invocations: train to the halfway checkpoint and stop, then resume to the end.
    Exercises the GPU-only paths (bf16, torch.compile, fused AdamW, CUDA RNG restore) before the real run."""
    half = steps // 2
    common = [f"max_steps={steps}", "ckpt_every_minutes=0", f"ckpt_every_steps={half}", "ckpt_dir=/tmp/bench",
              "eval_every_steps=10", "val_batches=2", "wandb.enabled=false", "run_id=bench-h100",
              f"cost_log={VOLUME_PATH}/costs.csv"]
    return common + [f"stop_after_steps={half}"], common


@app.function(image=image, volumes={VOLUME_PATH: volume}, cpu=16, memory=32768, timeout=4 * 3600,
              secrets=[hub_secret])
def prepare_data(config: str = "configs/data.yaml", total_tokens: int = 0):
    sets = [f"total_tokens={total_tokens}"] if total_tokens else []
    return _run("prepare-data", config, sets)


@app.function(image=image, volumes={VOLUME_PATH: volume}, gpu="H100", timeout=900)
def bench_h100(config: str = "configs/pretrain_80m.yaml", steps: int = 60):
    """~5 minutes on an H100 (~$0.35). Read tokens_per_s from the last log lines of the second run,
    and check it printed "resumed from ckpt_... at step 30"."""
    import torch

    from torch.nn.attention import SDPBackend, sdpa_kernel

    first, second = bench_runs(steps)
    _run("pretrain", config, first)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):  # fails loudly if FlashAttention can't be used
        rc = _run("pretrain", config, second)
    print(f"GPU: {torch.cuda.get_device_name()}; FlashAttention SDPA backend: OK")
    return rc


@app.function(image=image, volumes={VOLUME_PATH: volume}, gpu="H100", timeout=PRETRAIN_TIMEOUT_S,
              secrets=[wandb_secret], retries=modal.Retries(max_retries=2, initial_delay=10.0))
def pretrain(config: str = "configs/pretrain_80m.yaml"):
    """Resumes automatically from the newest checkpoint in ckpt_dir after a preemption or a rerun."""
    return _run("pretrain", config)


@app.function(image=image, volumes={VOLUME_PATH: volume}, gpu="L40S", timeout=CONTRASTIVE_TIMEOUT_S,
              secrets=[wandb_secret, hub_secret])
def contrastive(config: str = "configs/contrastive_own.yaml"):
    return _run("contrastive", config)


@app.function(image=image, volumes={VOLUME_PATH: volume}, timeout=1800)
def export(checkpoint: str = f"{VOLUME_PATH}/pretrain", out: str = f"{VOLUME_PATH}/pretrain/hf_export"):
    return _run("export", extra=["--checkpoint", checkpoint, "--out", out])


# ------------------------------------------------------------------------------------------------ evaluation
# One L4 container per (model, task group): 7 models x 3 groups = 21. Inputs are pre-downloaded once into the
# volume's HF cache (HF_HOME, set in the image for every container) by eval_prefetch. eval_run, a local
# entrypoint, launches the containers, collects scores into results/ and cancels everything if the projected
# total spend reaches SPEND_STOP_USD. Run it without --detach: if the terminal closes, Modal stops the app.
EVAL_CONFIG = "configs/eval_modal.yaml"
EVAL_RESULTS = f"{VOLUME_PATH}/eval_results"
EVAL_GPU = "L4"
EVAL_TIMEOUT_S = 3600
EVAL_CAP_USD = 0.75            # per container (watchdog); trips at ~54 min, before the 1-hour timeout
EVAL_REAL_RATE = 1.0           # $/h per L4 container for the spend projection: $0.80 GPU + CPU/RAM, rounded up
SPEND_STOP_USD = 29.5          # whole workspace, this month, real billing
EVAL_STAGES = ("own", "rest", "all")
PREFETCH_RATE_PER_HOUR = 0.51  # eval_prefetch's container: 8 cores x $0.0472/h + 16 GiB x $0.008/h


def eval_jobs(cfg: dict, stage: str, groups: str = "", models: str = "") -> list[dict]:
    """(model, group) jobs. "own" = our embedding model's groups (the check run); "rest" = everything else.
    `groups` / `models`: optional comma-separated subsets (e.g. to rerun just what failed)."""
    from embedder.eval_tasks import TASK_GROUPS

    if stage not in EVAL_STAGES:
        raise ValueError(f"stage must be one of {EVAL_STAGES}, got {stage!r}")
    chosen = [g.strip() for g in groups.split(",") if g.strip()] or list(TASK_GROUPS)
    unknown = [g for g in chosen if g not in TASK_GROUPS]
    if unknown:
        raise ValueError(f"unknown group(s) {unknown}; choose from {list(TASK_GROUPS)}")
    entries = [(m["name"], m["path"], False) for m in cfg.get("models", [])]
    entries += [(r.split("/")[-1], r, True) for r in cfg.get("references", [])]
    if stage != "all":
        entries = [e for e in entries if (e[0] == "own") == (stage == "own")]
    wanted = [m.strip() for m in models.split(",") if m.strip()]
    if wanted:
        missing = [m for m in wanted if m not in {e[0] for e in entries}]
        if missing:
            raise ValueError(f"unknown model(s) {missing} for stage {stage!r}; names: {[e[0] for e in entries]}")
        entries = [e for e in entries if e[0] in wanted]
    return [{"name": n, "path": p, "reference": ref, "group": g} for n, p, ref in entries for g in chosen]


def eval_watchdog_settings(name: str, group: str) -> dict:
    from embedder.costs import GPU_RATES

    # Cost cap only: MTEB has no per-batch progress hook, so stall detection is left to the 1-hour timeout.
    return dict(rate_per_hour=GPU_RATES[EVAL_GPU] * CONTAINER_OVERHEAD, cap_usd=EVAL_CAP_USD,
                stall_s=EVAL_TIMEOUT_S, grace_s=EVAL_TIMEOUT_S,
                marker_path=f"{EVAL_RESULTS}/{name}/{group}.WATCHDOG_STOP.json", cost_log=None)


def projected_spend(start_billed: float, container_hours: float, billed_now: float | None, rate: float) -> float:
    """Upper estimate of the workspace's total spend: billing at launch plus eval-container time since, at a
    rounded-up rate, or real billing if that is already higher. Billing alone lags by ~10 minutes."""
    est = start_billed + container_hours * rate
    return round(max(est, billed_now if billed_now is not None else 0.0), 4)


def merge_eval_result(results_dir, result: dict) -> None:
    """Fold one (model, group) result into results/<model>/mteb_scores.json and memory.json (table inputs)."""
    import json
    from pathlib import Path

    d = Path(results_dir) / result["name"]
    d.mkdir(parents=True, exist_ok=True)
    f = d / "mteb_scores.json"
    scores = json.loads(f.read_text()) if f.exists() else {}
    scores.update(result["scores"])
    f.write_text(json.dumps(scores, indent=2))
    if result.get("memory") is not None:
        (d / "memory.json").write_text(json.dumps(result["memory"], indent=2))


@app.function(image=image, volumes={VOLUME_PATH: volume}, cpu=8, memory=16384, timeout=EVAL_TIMEOUT_S,
              secrets=[hub_secret])
def eval_prefetch(config: str = EVAL_CONFIG):
    """Download every evaluation input once (CPU, ~$0.10): the 12 MTEB datasets, LongMemEval and the
    reference models, into the volume's HF cache, so the GPU containers only read."""
    import time

    os.chdir(ROOT)
    import mteb
    from huggingface_hub import hf_hub_download
    from sentence_transformers import SentenceTransformer

    from embedder import watchdog
    from embedder.config import load_config
    from embedder.eval_tasks import MTEB_TASKS

    cfg = load_config(config)
    wd = watchdog.Watchdog(stage="eval-prefetch", rate_per_hour=PREFETCH_RATE_PER_HOUR, cap_usd=0.5,
                           stall_s=20 * 60, grace_s=20 * 60, marker_path=f"{EVAL_RESULTS}/prefetch.WATCHDOG_STOP.json",
                           before_kill=volume.commit).start()
    watchdog.activate(wd)
    problems = []
    try:
        for task in mteb.get_tasks(tasks=MTEB_TASKS):
            t0 = time.time()
            task.load_data()
            wd.beat()
            print(f"dataset {task.metadata.name}: ok ({time.time() - t0:.0f} s)", flush=True)
        for ref in cfg["references"]:
            for how, load in (("mteb", mteb.get_model), ("sentence-transformers", SentenceTransformer)):
                try:  # mteb's pinned revision for MTEB tasks; the Hub default for LongMemEval
                    load(ref)
                    print(f"model {ref} via {how}: ok", flush=True)
                except Exception as exc:  # reported, not fatal: that model is marked n/a later
                    problems.append(f"{ref} via {how}: {type(exc).__name__}: {exc}")
                    print(f"model {ref} via {how}: FAILED {type(exc).__name__}: {exc}", flush=True)
                wd.beat()
        path = hf_hub_download(cfg["longmemeval_repo"], cfg["longmemeval_file"], repo_type="dataset",
                               local_dir=os.path.dirname(cfg["longmemeval_path"]))
        print(f"LongMemEval: {path} ({os.path.getsize(path) / 1e6:.0f} MB)", flush=True)
    finally:
        wd.stop()
        watchdog.deactivate()
        volume.commit()
    print("prefetch done" + (f"; {len(problems)} problem(s): {problems}" if problems else ": all inputs cached"))
    return problems


@app.function(image=image, volumes={VOLUME_PATH: volume}, gpu=EVAL_GPU, timeout=EVAL_TIMEOUT_S,
              secrets=[hub_secret])
def eval_group(name: str, path: str, reference: bool, group: str, config: str = EVAL_CONFIG) -> dict:
    """One model on one task group (fp16, the config's batch size); the memory group also runs LongMemEval."""
    import json
    import time
    from pathlib import Path

    os.chdir(ROOT)
    from embedder import watchdog
    from embedder.config import load_config
    from embedder.eval_tasks import MEMORY_GROUP, TASK_GROUPS

    cfg = load_config(config)
    wd = watchdog.Watchdog(stage=f"eval-{name}-{group}", **eval_watchdog_settings(name, group),
                           before_kill=volume.commit).start()
    watchdog.activate(wd)
    t0 = time.time()
    try:
        from embedder.evaluate import run_mteb, with_oom_backoff

        batch, fp16 = int(cfg["batch_size"]), bool(cfg.get("fp16", False))
        scores, mteb_batch = with_oom_backoff(
            lambda b: run_mteb(path, Path(f"/tmp/eval/{name}/{group}"), reference=reference, batch_size=b,
                               tasks=TASK_GROUPS[group], fp16=fp16), batch)
        memory, memory_batch = None, None
        if group == MEMORY_GROUP:
            from embedder.memory_eval import load_longmemeval, memory_eval_model

            queries = load_longmemeval(Path(cfg["longmemeval_path"]))
            memory, memory_batch = with_oom_backoff(
                lambda b: memory_eval_model(path, queries, batch_size=b, fp16=fp16, reference=reference), batch)
        result = {"name": name, "group": group, "scores": scores, "memory": memory,
                  "batch_size": {"mteb": mteb_batch, "memory": memory_batch},
                  "seconds": round(time.time() - t0), "usd_est": round(wd.spent_usd(), 3)}
        out = Path(EVAL_RESULTS) / name / f"{group}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        return result
    finally:
        wd.stop()
        watchdog.deactivate()
        volume.commit()


def _modal_json(args: list[str]):
    import json
    import subprocess

    try:
        out = subprocess.run(["modal", *args, "--json"], capture_output=True, text=True, timeout=90)
        return json.loads(out.stdout)
    except Exception:
        return None


def _billed_usd() -> float | None:
    b = _modal_json(["billing", "summary"])
    if not isinstance(b, dict):
        return None
    parts = sum(float(v) for v in (b.get("metered_cost_breakdown") or {}).values())
    return max(float(b.get("metered_cost", 0)), parts)


@app.local_entrypoint()
def eval_run(stage: str = "own", config: str = EVAL_CONFIG, stop_at_usd: float = SPEND_STOP_USD,
             results_dir: str = "results", groups: str = "", models: str = ""):
    """modal run modal_app.py::eval_run --stage own   (then --stage rest; --groups a,b / --models x,y to run
    only some). Never --detach."""
    import time

    from embedder.config import load_config

    jobs = eval_jobs(load_config(config), stage, groups, models)
    start = _billed_usd()
    if start is None:
        raise SystemExit("could not read billing (`modal billing summary`); not starting without the spend guard")
    if start + 0.5 >= stop_at_usd:
        raise SystemExit(f"billed ${start:.2f}: too close to the ${stop_at_usd:.2f} stop to start")
    print(f"billed ${start:.2f} at launch; starting {len(jobs)} container(s); stop at ${stop_at_usd:.2f}", flush=True)
    pending = {(j["name"], j["group"]): (j, eval_group.spawn(j["name"], j["path"], j["reference"], j["group"], config))
               for j in jobs}
    failures: dict = {}
    container_h, billed, last, next_bill, next_status = 0.0, start, time.monotonic(), 0.0, 0.0
    t_start = last
    while pending:
        time.sleep(15)
        now = time.monotonic()
        running = _modal_json(["container", "list", "--app-id", app.app_id])
        n = len(running) if isinstance(running, list) else len(pending)  # unknown: assume all are running
        container_h += n * (now - last) / 3600
        last = now
        if now >= next_bill:
            billed, next_bill = (_billed_usd() or billed), now + 60
        for key, (job, call) in list(pending.items()):
            try:
                res = call.get(timeout=0)
            except (TimeoutError, modal.exception.TimeoutError):
                continue
            except Exception as exc:
                failures[key] = f"{type(exc).__name__}: {exc}"
                pending.pop(key)
                print(f"FAILED {key[0]}/{key[1]}: {failures[key]}", flush=True)
                continue
            pending.pop(key)
            merge_eval_result(results_dir, res)
            mem = f" memory r@5={res['memory']['recall@5']:.3f}" if res.get("memory") else ""
            print(f"done {key[0]}/{key[1]} in {res['seconds']} s (~${res['usd_est']:.2f}): "
                  + ", ".join(f"{k}={v:.3f}" for k, v in res["scores"].items()) + mem, flush=True)
        proj = projected_spend(start, container_h, billed, EVAL_REAL_RATE)
        if now >= next_status:
            print(f"[{(now - t_start) / 60:.0f} min] {len(jobs) - len(pending)}/{len(jobs)} done, {n} running, "
                  f"billed ${billed:.2f}, projected ${proj:.2f}", flush=True)
            next_status = now + 60
        if proj >= stop_at_usd and pending:
            print(f"SPEND STOP: projected ${proj:.2f} >= ${stop_at_usd:.2f}; cancelling {len(pending)} job(s)", flush=True)
            for _, call in pending.values():
                call.cancel()
            failures.update({k: "cancelled by the spend stop" for k in pending})
            break
    print(f"finished: {len(jobs) - len(failures)}/{len(jobs)} ok; results in {results_dir}/"
          + (f"; not done: {sorted(failures)}" if failures else ""), flush=True)
