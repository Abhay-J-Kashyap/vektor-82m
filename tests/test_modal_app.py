def test_modal_app_defines_functions():
    import modal_app

    for name in ["prepare_data", "bench_h100", "pretrain", "contrastive", "export"]:
        assert hasattr(modal_app, name)
    assert modal_app.app.name == "embedder"


def test_bench_runs_cover_checkpoint_and_resume():
    import modal_app

    first, second = modal_app.bench_runs(steps=60)
    for sets in (first, second):
        assert "max_steps=60" in sets and "wandb.enabled=false" in sets and "ckpt_every_minutes=0" in sets
        assert "ckpt_dir=/tmp/bench" in sets and "ckpt_every_steps=30" in sets
    assert "stop_after_steps=30" in first and not any(s.startswith("stop_after_steps") for s in second)


def test_image_has_a_c_compiler_for_torch_compile():
    import modal_app

    assert "build-essential" in modal_app.APT_PACKAGES


def test_timeouts_bound_the_worst_case_bill():
    import modal_app

    assert modal_app.PRETRAIN_TIMEOUT_S * 3.95 / 3600 <= 25.0      # cap $20 + margin, not 24 h ($95)
    assert modal_app.CONTRASTIVE_TIMEOUT_S * 1.95 / 3600 <= 6.0    # per run, not 6 h ($11.70)


def test_hub_downloading_functions_use_an_hf_token():
    import modal_app

    assert modal_app.HUB_SECRET_NAME == "huggingface"
    assert {"prepare_data", "contrastive"} <= set(modal_app.HUB_FUNCTIONS)


def test_watchdog_settings_per_stage():
    import modal_app

    pre = modal_app.watchdog_settings("pretrain", {"ckpt_dir": "/vol/pretrain", "budget": {"gpu": "H100", "cap_usd": 20.0}})
    assert 20.0 < pre["cap_usd"] <= 22.0 and pre["rate_per_hour"] > 3.95
    assert str(pre["marker_path"]) == "/vol/pretrain/WATCHDOG_STOP.json"
    con = modal_app.watchdog_settings("contrastive", {"out_dir": "/vol/cl_base", "gpu": "L40S", "cap_usd": 6.0})
    assert 6.0 < con["cap_usd"] <= 7.0 and str(con["marker_path"]) == "/vol/cl_base/WATCHDOG_STOP.json"
    dat = modal_app.watchdog_settings("prepare-data", {"out_dir": "/vol/data"})
    assert dat["cap_usd"] <= 5.0 and dat["rate_per_hour"] >= 1.0
    for s in (pre, con, dat):
        assert s["stall_s"] >= 10 * 60 and s["grace_s"] >= s["stall_s"]
    assert modal_app.watchdog_settings("export", {}) is None


def _eval_cfg():
    from embedder.config import load_config

    return load_config("configs/eval_modal.yaml")


def test_eval_modal_config_is_eval_yaml_with_fp16_batch_256_on_the_volume():
    from embedder.config import load_config

    cfg, kaggle = _eval_cfg(), load_config("configs/eval.yaml")
    assert cfg["fp16"] is True and cfg["batch_size"] == 256 and cfg["references"] == kaggle["references"]
    assert [m["name"] for m in cfg["models"]] == [m["name"] for m in kaggle["models"]]
    assert all(m["path"].startswith("/vol/") for m in cfg["models"])
    assert cfg["longmemeval_path"].startswith("/vol/")


def test_eval_jobs_own_first_then_the_rest():
    import modal_app
    from embedder.eval_tasks import TASK_GROUPS

    own, rest, every = (modal_app.eval_jobs(_eval_cfg(), s) for s in ("own", "rest", "all"))
    assert [(j["name"], j["group"]) for j in own] == [("own", g) for g in TASK_GROUPS]
    assert len(rest) == 18 and len(every) == 21 and not any(j["name"] == "own" for j in rest)
    refs = {j["name"]: j for j in every if j["reference"]}
    assert set(refs) == {"all-MiniLM-L6-v2", "bge-small-en-v1.5", "EmbeddingNandi-150M"}
    assert refs["bge-small-en-v1.5"]["path"] == "BAAI/bge-small-en-v1.5"
    import pytest

    with pytest.raises(ValueError):
        modal_app.eval_jobs(_eval_cfg(), "everything")


def test_eval_jobs_can_be_limited_to_some_groups():
    import pytest

    import modal_app

    jobs = modal_app.eval_jobs(_eval_cfg(), "own", groups="sts_pair_mem")
    assert [(j["name"], j["group"]) for j in jobs] == [("own", "sts_pair_mem")]
    assert len(modal_app.eval_jobs(_eval_cfg(), "rest", groups="retrieval,cls_clu")) == 12
    with pytest.raises(ValueError, match="memory"):
        modal_app.eval_jobs(_eval_cfg(), "own", groups="memory")
    nandi = modal_app.eval_jobs(_eval_cfg(), "rest", groups="retrieval,sts_pair_mem", models="EmbeddingNandi-150M")
    assert [(j["name"], j["group"], j["reference"]) for j in nandi] == [
        ("EmbeddingNandi-150M", "retrieval", True), ("EmbeddingNandi-150M", "sts_pair_mem", True)]
    with pytest.raises(ValueError, match="nandi"):
        modal_app.eval_jobs(_eval_cfg(), "rest", models="nandi")


def test_eval_watchdog_caps_each_container_before_its_timeout():
    import modal_app

    s = modal_app.eval_watchdog_settings("own", "retrieval")
    assert s["cap_usd"] == 0.75 and s["rate_per_hour"] >= 0.80
    assert s["cap_usd"] / s["rate_per_hour"] * 3600 < modal_app.EVAL_TIMEOUT_S == 3600
    assert str(s["marker_path"]) == "/vol/eval_results/own/retrieval.WATCHDOG_STOP.json"


def test_projected_spend_takes_the_higher_of_billing_and_container_time():
    import modal_app

    # $24.60 at launch, 2 container-hours at $1/h since: $26.60 even if billing still shows $25.
    assert modal_app.projected_spend(24.6, 2.0, billed_now=25.0, rate=1.0) == 26.6
    assert modal_app.projected_spend(24.6, 0.5, billed_now=27.0, rate=1.0) == 27.0
    assert modal_app.projected_spend(24.6, 0.5, billed_now=None, rate=1.0) == 25.1
    assert modal_app.SPEND_STOP_USD == 29.5


def test_merge_eval_result_combines_groups_into_the_table_files(tmp_path):
    import json

    import modal_app

    modal_app.merge_eval_result(tmp_path, {"name": "own", "group": "retrieval", "scores": {"ArguAna": 0.4}})
    modal_app.merge_eval_result(tmp_path, {"name": "own", "group": "sts_pair_mem", "scores": {"STS15": 0.7},
                                           "memory": {"recall@5": 0.5, "recall@10": 0.6, "ndcg@10": 0.4}})
    assert json.loads((tmp_path / "own" / "mteb_scores.json").read_text()) == {"ArguAna": 0.4, "STS15": 0.7}
    assert json.loads((tmp_path / "own" / "memory.json").read_text())["recall@5"] == 0.5


class _FakeVolume:
    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1


def _offline_run(monkeypatch, tmp_path):
    import modal_app
    from embedder import checkpoint

    vol = _FakeVolume()
    monkeypatch.chdir(tmp_path)  # _run chdirs to ROOT; this restores the working directory afterwards
    monkeypatch.setattr(modal_app, "ROOT", str(tmp_path))
    monkeypatch.setattr(modal_app, "volume", vol)
    monkeypatch.setattr(checkpoint, "AFTER_SAVE_HOOKS", [])
    return modal_app, vol


def test_run_refuses_to_start_after_a_trip(monkeypatch, tmp_path):
    import embedder.cli
    from embedder.watchdog import write_marker

    modal_app, _ = _offline_run(monkeypatch, tmp_path)
    write_marker(tmp_path / "WATCHDOG_STOP.json", "prepare-data", "stalled: no progress for 16 min")

    def must_not_run(argv):
        raise AssertionError("the stage ran despite the marker")

    monkeypatch.setattr(embedder.cli, "main", must_not_run)
    import pytest

    with pytest.raises(SystemExit, match="refusing to start"):
        modal_app._run("prepare-data", None, [f"out_dir={tmp_path}"])


def test_run_marks_a_stopped_run_and_disarms_the_watchdog(monkeypatch, tmp_path):
    import embedder.cli
    from embedder import watchdog

    modal_app, vol = _offline_run(monkeypatch, tmp_path)

    def diverged(argv):
        assert watchdog._ACTIVE is not None  # the stage runs with a live watchdog
        raise watchdog.StopRun("loss was non-finite")

    monkeypatch.setattr(embedder.cli, "main", diverged)
    import pytest

    with pytest.raises(watchdog.StopRun):
        modal_app._run("prepare-data", None, [f"out_dir={tmp_path}"])
    assert (tmp_path / "WATCHDOG_STOP.json").exists()
    assert watchdog._ACTIVE is None and vol.commits >= 1


def test_run_stops_the_watchdog_after_a_normal_finish(monkeypatch, tmp_path):
    import embedder.cli
    from embedder import watchdog

    modal_app, vol = _offline_run(monkeypatch, tmp_path)
    seen = {}

    def ok(argv):
        seen["wd"] = watchdog._ACTIVE
        return 0

    monkeypatch.setattr(embedder.cli, "main", ok)
    assert modal_app._run("prepare-data", None, [f"out_dir={tmp_path}"]) == 0
    assert seen["wd"]._stopped and watchdog._ACTIVE is None and vol.commits >= 1
    assert not (tmp_path / "WATCHDOG_STOP.json").exists()
