"""Out-of-loop safety for paid runs.

The budget guard and cost callbacks only run when a training step completes, so a run that hangs
(a stalled download, a frozen GPU) would keep billing until Modal's timeout, and pretraining's retries
could repeat that. The watchdog runs in its own thread: it kills the process when the run stops making
progress or passes a hard dollar cap, and leaves a marker file that makes any retry refuse to start.
Training loops call `beat()` on progress; `NonFiniteGuard` stops runs whose loss has gone NaN/inf.
"""

from __future__ import annotations

import csv
import json
import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

MARKER_NAME = "WATCHDOG_STOP.json"


class StopRun(RuntimeError):
    """Raised to end a run that must not be resumed or retried as-is (e.g. the loss diverged)."""


class Watchdog:
    def __init__(self, *, stage: str, rate_per_hour: float, cap_usd: float, stall_s: float, grace_s: float,
                 marker_path: Path, cost_log: Path | None = None, clock: Callable[[], float] = time.monotonic,
                 kill: Callable[[], None] | None = None, before_kill: Callable[[], None] | None = None):
        self.stage, self.rate_per_hour, self.cap_usd = stage, rate_per_hour, cap_usd
        self.stall_s, self.grace_s = stall_s, grace_s
        self.marker_path = Path(marker_path)
        self.cost_log = Path(cost_log) if cost_log else None
        self.clock = clock
        self.kill = kill or (lambda: os._exit(75))
        self.before_kill = before_kill
        self._start = clock()
        self._last_beat: float | None = None
        self._tripped = False
        self._stopped = False

    def stop(self) -> None:
        """Call when the run ends normally, so an idle warm container never trips."""
        self._stopped = True

    def beat(self) -> None:
        self._last_beat = self.clock()

    def spent_usd(self) -> float:
        return (self.clock() - self._start) / 3600.0 * self.rate_per_hour

    def check(self) -> str | None:
        now = self.clock()
        if self.cap_usd and self.spent_usd() >= self.cap_usd:
            return f"cost cap: ~${self.spent_usd():.2f} >= ${self.cap_usd:.2f}"
        if self._last_beat is None:
            if now - self._start > self.grace_s:
                return f"no progress in the first {self.grace_s / 60:.0f} min"
        elif now - self._last_beat > self.stall_s:
            return f"stalled: no progress for {(now - self._last_beat) / 60:.0f} min"
        return None

    def trip(self, reason: str) -> None:
        if self._tripped or self._stopped:
            return
        self._tripped = True
        spent = round(self.spent_usd(), 2)
        print(f"WATCHDOG [{self.stage}]: {reason}. Stopping (est. ${spent:.2f} this attempt).", flush=True)
        write_marker(self.marker_path, self.stage, reason, spent)
        if self.cost_log:
            self.cost_log.parent.mkdir(parents=True, exist_ok=True)
            with self.cost_log.open("a", newline="") as f:
                csv.writer(f).writerow([f"{self.stage}-watchdog", self.stage,
                                        f"{self.clock() - self._start:.0f}", f"{spent:.4f}",
                                        f"watchdog: {reason}", _utc()])
        try:
            if self.before_kill:
                self.before_kill()
        finally:
            self.kill()

    def start(self, interval_s: float = 30.0) -> "Watchdog":
        def loop():
            while not (self._tripped or self._stopped):
                time.sleep(interval_s)
                reason = None if self._stopped else self.check()
                if reason:
                    self.trip(reason)

        threading.Thread(target=loop, name=f"watchdog-{self.stage}", daemon=True).start()
        return self


class NonFiniteGuard:
    """Stops a run after `patience` consecutive NaN/inf losses (a diverged model only wastes money)."""

    def __init__(self, patience: int = 3):
        self.patience = patience
        self.bad = 0

    def observe(self, loss: float) -> None:
        if math.isfinite(loss):
            self.bad = 0
            return
        self.bad += 1
        if self.bad >= self.patience:
            raise StopRun(f"loss was non-finite for {self.bad} consecutive checks; stopping without saving")


def write_marker(path: Path, stage: str, reason: str, spent_usd: float | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stage": stage, "reason": reason, "spent_usd_est": spent_usd, "utc": _utc()},
                               indent=2))


def refuse_if_tripped(marker_path: Path) -> None:
    """Called before a run starts: a tripped watchdog (or a diverged run) blocks automatic retries."""
    marker_path = Path(marker_path)
    if marker_path.exists():
        info = json.loads(marker_path.read_text())
        raise SystemExit(f"refusing to start: a previous attempt was stopped ({info.get('reason')}). "
                         f"Look at its logs; to run anyway, delete {marker_path}.")


_ACTIVE = None


def activate(wd) -> None:
    global _ACTIVE
    _ACTIVE = wd


def deactivate() -> None:
    global _ACTIVE
    _ACTIVE = None


def beat() -> None:
    if _ACTIVE is not None:
        _ACTIVE.beat()


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
