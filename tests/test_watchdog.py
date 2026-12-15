import json
import math

import pytest

from embedder import watchdog
from embedder.watchdog import NonFiniteGuard, StopRun, Watchdog, refuse_if_tripped


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _wd(tmp_path, clock, **kw):
    killed = []
    args = dict(stage="pretrain", rate_per_hour=4.0, cap_usd=100.0, stall_s=600, grace_s=1800,
                marker_path=tmp_path / "WATCHDOG_STOP.json", cost_log=tmp_path / "costs.csv",
                clock=clock, kill=lambda: killed.append(True))
    args.update(kw)
    return Watchdog(**args), killed


def test_no_trip_while_progress_is_steady(tmp_path):
    clock = Clock()
    wd, _ = _wd(tmp_path, clock)
    for _ in range(10):
        clock.t += 300
        wd.beat()
        assert wd.check() is None


def test_trips_when_no_first_beat_within_grace(tmp_path):
    clock = Clock()
    wd, _ = _wd(tmp_path, clock)
    clock.t = 1799
    assert wd.check() is None
    clock.t = 1801
    assert "no progress" in wd.check()


def test_trips_on_stall_after_progress(tmp_path):
    clock = Clock()
    wd, _ = _wd(tmp_path, clock)
    clock.t = 100
    wd.beat()
    clock.t = 100 + 599
    assert wd.check() is None
    clock.t = 100 + 601
    assert "stalled" in wd.check()


def test_trips_on_cost_cap_even_with_progress(tmp_path):
    clock = Clock()
    wd, _ = _wd(tmp_path, clock, cap_usd=2.0)  # $4/h, cap $2 -> 30 min
    clock.t = 1790
    wd.beat()
    assert wd.check() is None
    clock.t = 1801
    wd.beat()
    assert "cost cap" in wd.check()


def test_trip_writes_marker_and_cost_row_and_kills(tmp_path):
    clock = Clock()
    hooks = []
    wd, killed = _wd(tmp_path, clock, before_kill=lambda: hooks.append(True))
    clock.t = 900
    wd.trip("stalled for test")
    marker = json.loads((tmp_path / "WATCHDOG_STOP.json").read_text())
    assert marker["stage"] == "pretrain" and "stalled" in marker["reason"] and marker["spent_usd_est"] == 1.0
    assert "watchdog" in (tmp_path / "costs.csv").read_text()
    assert killed == [True] and hooks == [True]


def test_refuse_if_tripped(tmp_path):
    marker = tmp_path / "WATCHDOG_STOP.json"
    refuse_if_tripped(marker)  # absent: no error
    marker.write_text(json.dumps({"stage": "pretrain", "reason": "stalled"}))
    with pytest.raises(SystemExit, match="stalled"):
        refuse_if_tripped(marker)


def test_module_beat_is_noop_without_active_watchdog():
    watchdog.deactivate()
    watchdog.beat()  # must not raise


def test_module_beat_reaches_active_watchdog(tmp_path):
    clock = Clock()
    wd, _ = _wd(tmp_path, clock)
    watchdog.activate(wd)
    try:
        clock.t = 2000
        watchdog.beat()
        assert wd.check() is None  # the beat counted, so no "no progress" trip
    finally:
        watchdog.deactivate()


def test_nonfinite_guard_stops_after_consecutive_bad_losses():
    g = NonFiniteGuard(patience=3)
    g.observe(1.0)
    g.observe(math.nan)
    g.observe(math.inf)
    g.observe(2.0)  # recovered: counter resets
    g.observe(math.nan)
    g.observe(math.nan)
    with pytest.raises(StopRun, match="non-finite"):
        g.observe(math.nan)


def test_stopped_watchdog_never_trips(tmp_path):
    clock = Clock()
    wd, killed = _wd(tmp_path, clock)
    wd.stop()
    clock.t = 10_000
    wd.trip("late")
    assert killed == [] and not (tmp_path / "WATCHDOG_STOP.json").exists()
