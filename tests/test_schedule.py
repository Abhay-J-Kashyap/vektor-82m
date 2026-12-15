import pytest

from embedder.costs import CostTracker
from embedder.schedule import BudgetGuard, WSDSchedule


def test_wsd_shape():
    s = WSDSchedule(1e-3, warmup_steps=10, total_steps=100)
    assert s.lr(0) == 0 and s.lr(10) == pytest.approx(1e-3) and s.lr(89) == pytest.approx(1e-3)
    assert s.lr(100) == 0 and s.decay_start == 90
    assert s.lr(95) == pytest.approx(0.5e-3)


def test_wsd_shrink_mid_stable():
    s = WSDSchedule(1e-3, 10, 100)
    s.shrink_total(60, current_step=30)
    assert s.decay_start == 54 and s.lr(60) == 0 and s.lr(53) == pytest.approx(1e-3)


def test_wsd_shrink_after_decay_start_starts_now():
    s = WSDSchedule(1e-3, 10, 100)
    s.shrink_total(50, current_step=48)
    assert s.decay_start == 48 and s.lr(50) == 0 and s.lr(48) == pytest.approx(1e-3)


def test_wsd_never_grows():
    s = WSDSchedule(1e-3, 10, 100)
    s.shrink_total(150, current_step=5)
    assert s.total_steps == 100 and s.decay_start == 90


def test_wsd_shrink_during_decay_keeps_lr_continuous():
    s = WSDSchedule(1e-3, 10, 100)
    before = s.lr(95)
    s.shrink_total(97, current_step=95)
    assert s.lr(95) <= before + 1e-12 and s.lr(97) == 0


class FakeClock:
    def __init__(self):
        self.t = 0.0


def _guard(tmp_path, monkeypatch, cap, startup, spent_before=0.0, min_steps=200):
    t = CostTracker("H100", tmp_path / "c.csv", "r")
    clock = FakeClock()
    clock.t = startup
    monkeypatch.setattr(t, "elapsed_seconds", lambda: clock.t)
    return BudgetGuard(t, cap_usd=cap, spent_before=spent_before, min_steps=min_steps), clock


def test_startup_time_does_not_shrink_an_affordable_run(tmp_path, monkeypatch):
    # $20 at $3.95/h = 18,228 s. 150 s startup + 15,258 steps x 0.95 s = 14,645 s: affordable.
    g, clock = _guard(tmp_path, monkeypatch, cap=20.0, startup=150.0)
    total = 15_258
    for step in range(100, 2001, 100):
        clock.t = 150.0 + step * 0.95
        affordable = g.observe(step)
        assert affordable is None or affordable >= total


def test_resume_just_before_a_check_does_not_shrink(tmp_path, monkeypatch):
    g, clock = _guard(tmp_path, monkeypatch, cap=20.0, startup=150.0, spent_before=8.0)
    g.start(step=7_299)
    for step in (7_300, 7_400, 7_500):
        clock.t = 150.0 + (step - 7_299) * 0.95
        affordable = g.observe(step)
        assert affordable is None or affordable >= 15_258


def test_real_overspend_shrinks_after_warmup(tmp_path, monkeypatch):
    # 2 s/step steady state: 18,228 s - 100 s startup buys ~9,064 steps, far fewer than 15,258.
    g, clock = _guard(tmp_path, monkeypatch, cap=20.0, startup=100.0)
    results = []
    for step in range(100, 1001, 100):
        clock.t = 100.0 + step * 2.0
        results.append(g.observe(step))
    assert results[0] is None  # no decision before min_steps of steady-state timing
    assert 9_000 <= results[-1] <= 9_100


def test_already_over_cap_stops_now(tmp_path, monkeypatch):
    g, clock = _guard(tmp_path, monkeypatch, cap=20.0, startup=10.0, spent_before=20.5)
    assert g.observe(5) == 5


def test_budget_guard_free_gpu_is_unbounded(tmp_path):
    g = BudgetGuard(CostTracker("free", tmp_path / "c.csv", "r"), cap_usd=0.0)
    assert g.observe(10) is None
