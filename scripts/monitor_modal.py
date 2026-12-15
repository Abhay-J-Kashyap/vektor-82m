"""Local watcher for the Modal runs: streams every log line of every live `embedder` app to disk and prints
only the lines worth acting on (one per line, flushed) so a chat monitor can tail them.

    python scripts/monitor_modal.py --out <dir>      # needs the `modal` CLI on PATH, logged in

Writes <dir>/<app_id>.log (raw logs), <dir>/events.log (what was printed) and polls real billed spend.
Read-only: it never starts, stops or changes anything on Modal.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

BUDGET_USD = 30.0
SPEND_ALERTS = [5, 10, 15, 20, 24, 27, 29]
APP_POLL_S = 60
BILLING_POLL_S = 600
PROGRESS_EVERY_S = 900      # at most one progress line per app per 15 min
QUIET_WARN_S = 600          # no log output for 10 min from a live app (watchdog trips at 15-20 min)

ALERT = re.compile(r"WATCHDOG|refusing to start|Traceback|Error\b|ERROR|Exception|Killed|OOM|out of memory|"
                   r"non-finite|budget guard|cost cap|[Tt]imed? ?out|preempt|Runner (?:terminated|interrupted)|"
                   r"exit code|SIGKILL|CUDA error|No space left")
KEY = re.compile(r"token_shares|resumed from|FlashAttention|\"final\"|exported|training data exhausted|"
                 r"hf_final|saving and stopping|wrote shard|GPU:|prefetch done|dataset \S+: ok|via \S+: ok|"
                 r"LongMemEval:|\"scores\"|FAILED|SPEND STOP")
PROGRESS = re.compile(r"tok/s|tokens_per_s|\"step\"|'loss'|\"loss\"|it/s")

_print_lock = threading.Lock()


def emit(events: Path, msg: str) -> None:
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    with _print_lock:
        print(line, flush=True)
        with events.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def modal_json(args: list[str]):
    out = subprocess.run(["modal", *args, "--json"], capture_output=True, text=True, timeout=120,
                         encoding="utf-8", errors="replace")
    return json.loads(out.stdout)


class AppTail:
    def __init__(self, app_id: str, out: Path, events: Path):
        self.app_id, self.out, self.events = app_id, out, events
        self.last_line_t = time.time()
        self.last_progress_t = 0.0
        self.quiet_warned = False
        self.proc = subprocess.Popen(["modal", "app", "logs", app_id, "-f"], stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        with (self.out / f"{self.app_id}.log").open("a", encoding="utf-8") as raw:
            for line in self.proc.stdout:
                raw.write(line)
                raw.flush()
                self.last_line_t, self.quiet_warned = time.time(), False
                text = line.strip()
                if not text:
                    continue
                short = f"{self.app_id[-6:]}: {text[:400]}"
                if ALERT.search(text):
                    emit(self.events, f"ALERT {short}")
                elif KEY.search(text):
                    emit(self.events, f"KEY {short}")
                elif PROGRESS.search(text) and time.time() - self.last_progress_t >= PROGRESS_EVERY_S:
                    self.last_progress_t = time.time()
                    emit(self.events, f"PROGRESS {short}")

    def alive(self) -> bool:
        return self.proc.poll() is None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--app-name", default="embedder")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    events = out / "events.log"

    tails: dict[str, AppTail] = {}
    states: dict[str, str] = {}
    alerted: set[int] = set()
    last_billing = 0.0
    last_spend = None
    emit(events, f"watcher started; raw logs in {out}")
    while True:
        try:
            apps = [x for x in modal_json(["app", "list"]) if x.get("description") == a.app_name]
            for x in apps:
                aid, state = x["app_id"], x["state"]
                live = state not in ("stopped", "stopping")
                if states.get(aid) != state:
                    if aid in states or live:
                        emit(events, f"APP {aid} {states.get(aid, 'new')} -> {state} (tasks {x.get('tasks')})")
                    states[aid] = state
                if live and (aid not in tails or not tails[aid].alive()):
                    tails[aid] = AppTail(aid, out, events)
            for aid, t in tails.items():
                if states.get(aid) not in ("stopped", "stopping") and t.alive():
                    quiet = time.time() - t.last_line_t
                    if quiet > QUIET_WARN_S and not t.quiet_warned:
                        t.quiet_warned = True
                        emit(events, f"ALERT {aid[-6:]}: no log output for {quiet / 60:.0f} min (possible hang)")
        except Exception as e:  # a transient CLI/network failure must not kill the watcher
            emit(events, f"WARN app poll failed: {e!r}"[:300])

        if time.time() - last_billing >= BILLING_POLL_S:
            last_billing = time.time()
            try:
                b = modal_json(["billing", "summary"])
                parts = {k: float(v) for k, v in b.get("metered_cost_breakdown", {}).items()}
                spend = max(float(b.get("metered_cost", 0)), sum(parts.values()))
                if last_spend is None or spend - last_spend >= 0.25:
                    detail = ", ".join(f"{k} {v:.2f}" for k, v in parts.items() if v >= 0.01)
                    emit(events, f"BILLING ${spend:.2f} of ${BUDGET_USD:.0f} this month ({detail or 'nothing yet'})")
                    last_spend = spend
                for t in SPEND_ALERTS:
                    if spend >= t and t not in alerted:
                        alerted.add(t)
                        emit(events, f"ALERT BILLING crossed ${t} (now ${spend:.2f} of ${BUDGET_USD:.0f})")
            except Exception as e:
                emit(events, f"WARN billing poll failed: {e!r}"[:300])
        time.sleep(APP_POLL_S)


if __name__ == "__main__":
    sys.exit(main())
