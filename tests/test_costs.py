import pytest

from embedder.costs import GPU_RATES, CostTracker


def test_rates_match_spec():
    assert GPU_RATES["H100"] == 3.95 and GPU_RATES["L40S"] == 1.95 and GPU_RATES["T4"] == 0.59


def test_cost_tracker_logs_row(tmp_path, monkeypatch):
    t = CostTracker("H100", tmp_path / "costs.csv", run_id="r1")
    monkeypatch.setattr(t, "elapsed_seconds", lambda: 3600.0)
    assert t.spent_usd() == pytest.approx(3.95)
    t.finish("ok")
    rows = (tmp_path / "costs.csv").read_text().splitlines()
    assert rows[0].startswith("run_id,gpu,seconds,usd,status") and rows[1].startswith("r1,H100,3600")


def test_cost_tracker_appends_without_second_header(tmp_path):
    for rid in ("r1", "r2"):
        CostTracker("T4", tmp_path / "costs.csv", run_id=rid).finish("ok")
    rows = (tmp_path / "costs.csv").read_text().splitlines()
    assert len(rows) == 3 and rows[2].startswith("r2,T4,")
