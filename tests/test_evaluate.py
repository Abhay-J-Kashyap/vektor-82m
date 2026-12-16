import mteb
import pytest

from embedder.contrastive import PROMPTS
from embedder.evaluate import MTEB_TASKS, resolve_prompt, results_table


def test_task_list_frozen():
    assert MTEB_TASKS == ["ArguAna", "SCIDOCS", "FiQA2018", "STSBenchmark", "SICK-R", "STS15",
                          "Banking77Classification", "TweetSentimentExtractionClassification",
                          "TwentyNewsgroupsClustering.v2", "StackExchangeClustering.v2",
                          "SprintDuplicateQuestions", "AskUbuntuDupQuestions"]
    assert {t.metadata.name for t in mteb.get_tasks(tasks=MTEB_TASKS)} == set(MTEB_TASKS)


def test_task_groups_split_the_frozen_list_exactly_once():
    from embedder import eval_tasks
    from embedder.evaluate import MTEB_TASKS as ev_tasks

    assert ev_tasks is eval_tasks.MTEB_TASKS
    grouped = [t for g in eval_tasks.TASK_GROUPS.values() for t in g]
    assert sorted(grouped) == sorted(MTEB_TASKS) and len(grouped) == len(set(grouped))
    assert list(eval_tasks.TASK_GROUPS) == ["retrieval", "cls_clu", "sts_pair_mem"]
    assert eval_tasks.MEMORY_GROUP in eval_tasks.TASK_GROUPS


def _fake_eval(monkeypatch, st_model):
    from types import SimpleNamespace

    import sentence_transformers

    import embedder.evaluate as ev

    seen = {}

    def fake_evaluate(model, tasks, **kw):
        seen["tasks"] = [t.metadata.name for t in tasks]
        seen.update(kw)
        return SimpleNamespace(task_results=[])

    monkeypatch.setattr(ev.mteb, "evaluate", fake_evaluate)
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", lambda *a, **k: st_model)
    return ev, seen


def test_run_mteb_runs_only_the_group_in_fp16(tmp_path, monkeypatch):
    from embedder.eval_tasks import TASK_GROUPS

    class FakeST:
        halved = False

        def half(self):
            self.halved = True
            return self

    st = FakeST()
    ev, seen = _fake_eval(monkeypatch, st)
    ev.run_mteb("some/model", tmp_path, batch_size=256, tasks=TASK_GROUPS["retrieval"], fp16=True)
    assert seen["tasks"] == TASK_GROUPS["retrieval"] and seen["encode_kwargs"] == {"batch_size": 256}
    assert st.halved


def test_run_mteb_fp16_casts_reference_wrappers_and_refuses_what_it_cannot_cast(tmp_path, monkeypatch):
    from types import SimpleNamespace

    ev, _ = _fake_eval(monkeypatch, object())
    inner = SimpleNamespace(halved=False)
    inner.half = lambda: setattr(inner, "halved", True)
    monkeypatch.setattr(ev.mteb, "get_model", lambda name: SimpleNamespace(model=inner))
    ev.run_mteb("ref/model", tmp_path, reference=True, fp16=True)
    assert inner.halved
    monkeypatch.setattr(ev.mteb, "get_model", lambda name: object())
    with pytest.raises(ValueError, match="fp16"):
        ev.run_mteb("ref/model", tmp_path, reference=True, fp16=True)


def test_oom_backoff_halves_the_batch_until_it_fits():
    import torch

    from embedder.evaluate import with_oom_backoff

    tried = []

    def run(batch):
        tried.append(batch)
        if batch > 32:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return f"ok at {batch}"

    assert with_oom_backoff(run, 256) == ("ok at 32", 32) and tried == [256, 128, 64, 32]


def test_oom_backoff_gives_up_below_batch_1_and_passes_other_errors_through():
    import torch

    from embedder.evaluate import with_oom_backoff

    def always_oom(batch):
        raise torch.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(torch.OutOfMemoryError):
        with_oom_backoff(always_oom, 4)

    def broken(batch):
        raise ValueError("not a memory problem")

    with pytest.raises(ValueError):
        with_oom_backoff(broken, 256)


def test_task_list_covers_six_task_types():
    types = {t.metadata.type for t in mteb.get_tasks(tasks=MTEB_TASKS)}
    assert types == {"Retrieval", "STS", "Classification", "Clustering", "PairClassification", "Reranking"}


def test_prompt_resolution_matches_training():
    assert resolve_prompt(PROMPTS, "ArguAna", "Retrieval", "query") == "query: "
    assert resolve_prompt(PROMPTS, "ArguAna", "Retrieval", "document") == "passage: "
    assert resolve_prompt(PROMPTS, "STSBenchmark", "STS", None) == "query: "
    assert resolve_prompt(PROMPTS, "Banking77Classification", "Classification", None) == "query: "
    assert resolve_prompt(PROMPTS, "AskUbuntuDupQuestions", "Reranking", "query") == "query: "
    # AskUbuntu ranks candidate *questions*: symmetric, so both sides use the query prompt.
    assert resolve_prompt(PROMPTS, "AskUbuntuDupQuestions", "Reranking", "document") == "query: "


def test_resolve_prompt_rejects_wrong_task_type():
    with pytest.raises(ValueError):
        resolve_prompt(PROMPTS, "ArguAna", "STS", "query")


def test_results_table():
    t = results_table({"own": {"ArguAna": 0.4, "STSBenchmark": 0.7}, "base": {"ArguAna": 0.5, "STSBenchmark": 0.8}})
    own = next(line for line in t.splitlines() if line.startswith("| own |"))
    base = next(line for line in t.splitlines() if line.startswith("| base |"))
    assert "0.55" in own and "0.65" in base  # overall = mean of task-type averages
    assert t.splitlines()[0].startswith("| model |") and "Retrieval" in t.splitlines()[0]


def test_results_table_gives_no_overall_for_incomplete_rows():
    t = results_table({"full": {"ArguAna": 0.4, "STSBenchmark": 0.7, "Banking77Classification": 0.6},
                       "part": {"ArguAna": 0.4, "STSBenchmark": 0.7}})
    full = next(line for line in t.splitlines() if line.startswith("| full |"))
    part = next(line for line in t.splitlines() if line.startswith("| part |"))
    assert full.endswith("| 0.567 |")  # 3 decimals: 2 would hide gaps like 0.595 vs 0.625
    assert part.endswith("| – |")  # missing a task type the others have: its overall would not be comparable


def test_results_table_marks_missing_model():
    t = results_table({"own": {"ArguAna": 0.4}, "nandi": {}})
    assert "| nandi | n/a" in t


def test_evaluate_cli_table_only(tmp_path):
    import json

    from embedder.cli import main

    (tmp_path / "own").mkdir()
    (tmp_path / "own" / "mteb_scores.json").write_text(json.dumps({"ArguAna": 0.4, "STSBenchmark": 0.7}))
    rc = main(["evaluate", "--config", "configs/eval.yaml", "--set", f"results_dir={tmp_path}", "--table"])
    table = (tmp_path / "README_table.md").read_text()
    assert rc == 0 and "| own |" in table and "| all-MiniLM-L6-v2 | n/a" in table
    assert "| ettin68m | n/a" in table and "| distilroberta | n/a" in table and "| baseline |" not in table


@pytest.mark.parametrize("reference,expected", [(False, "always"), (True, "only-missing")])
def test_own_models_are_never_served_from_cache(tmp_path, monkeypatch, reference, expected):
    from types import SimpleNamespace

    import sentence_transformers

    import embedder.evaluate as ev

    seen = {}

    def fake_evaluate(model, tasks, **kw):
        seen.update(kw)
        return SimpleNamespace(task_results=[])

    monkeypatch.setattr(ev.mteb, "evaluate", fake_evaluate)
    monkeypatch.setattr(ev.mteb, "get_model", lambda name: object())
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", lambda *a, **k: object())
    ev.run_mteb("some/model", tmp_path, reference=reference)
    assert seen["overwrite_strategy"] == expected
