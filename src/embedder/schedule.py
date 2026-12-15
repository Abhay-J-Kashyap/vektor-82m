"""Learning-rate schedule and the budget guard that keeps a run inside its dollar cap."""

from __future__ import annotations

import math

from embedder.costs import CostTracker


class WSDSchedule:
    """Warmup-Stable-Decay: linear warmup to `peak_lr`, constant, then linear decay to 0 at `total_steps`.

    WSD lets a run end early without wasting it: shrinking the total simply starts the decay sooner.
    """

    def __init__(self, peak_lr: float, warmup_steps: int, total_steps: int, decay_frac: float = 0.1):
        self.peak_lr = peak_lr
        self.warmup_steps = warmup_steps
        self.decay_frac = decay_frac
        self.total_steps = total_steps
        self.decay_start = total_steps - round(decay_frac * total_steps)
        self._decay_start_lr = self._pre_decay_lr(self.decay_start)

    def _pre_decay_lr(self, step: int) -> float:
        if self.warmup_steps and step < self.warmup_steps:
            return self.peak_lr * step / self.warmup_steps
        return self.peak_lr

    def lr(self, step: int) -> float:
        if step >= self.total_steps:
            return 0.0
        if step < self.decay_start:
            return self._pre_decay_lr(step)
        span = self.total_steps - self.decay_start
        return self._decay_start_lr * (self.total_steps - step) / span

    def shrink_total(self, new_total: int, current_step: int) -> None:
        if new_total >= self.total_steps:
            return
        new_total = max(new_total, current_step + 1)
        new_start = max(current_step, new_total - round(self.decay_frac * new_total))
        start_lr = self.lr(new_start)  # evaluated on the old schedule, so the LR never jumps up
        self.total_steps, self.decay_start, self._decay_start_lr = new_total, new_start, start_lr

    def state_dict(self) -> dict:
        return {"total_steps": self.total_steps, "decay_start": self.decay_start,
                "decay_start_lr": self._decay_start_lr}

    def load_state_dict(self, d: dict) -> None:
        self.total_steps, self.decay_start, self._decay_start_lr = (
            d["total_steps"], d["decay_start"], d["decay_start_lr"])


class BudgetGuard:
    """Decides how many steps the remaining budget buys.

    Spending counts all wall time since the process started (startup, compile, evaluation) plus what earlier
    attempts already spent. The *rate* is measured in steady state only: from a baseline taken `min_steps`
    after this process started training, so compile warmup and resume overhead never look like slow steps.
    Until that baseline exists the guard makes no decision, except to stop a run that is already over the cap.
    """

    def __init__(self, tracker: CostTracker, cap_usd: float, spent_before: float = 0.0, min_steps: int = 200):
        self.tracker = tracker
        self.cap_usd = cap_usd
        self.spent_before = spent_before
        self.min_steps = min_steps
        self._start_step = 0
        self._baseline: tuple[float, int] | None = None

    def start(self, step: int) -> None:
        """Call once with the step training (re)starts from."""
        self._start_step = step
        self._baseline = None

    def spent_usd(self) -> float:
        return self.spent_before + self.tracker.spent_usd()

    def observe(self, step: int) -> int | None:
        """Affordable total steps, or None when there is no cap or not enough steady-state timing yet."""
        if self.tracker.rate <= 0:
            return None
        if self.spent_usd() >= self.cap_usd:
            return step
        now = self.tracker.elapsed_seconds()
        if self._baseline is None:
            if step - self._start_step >= self.min_steps:
                self._baseline = (now, step)
            return None
        t0, s0 = self._baseline
        if step <= s0 or now <= t0:
            return None
        sec_per_step = (now - t0) / (step - s0)
        remaining_s = (self.cap_usd - self.spent_usd()) / self.tracker.rate * 3600.0
        return step + math.floor(remaining_s / sec_per_step)
