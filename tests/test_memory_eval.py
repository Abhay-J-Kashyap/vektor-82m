import math
from pathlib import Path

import numpy as np
import pytest

from embedder.memory_eval import load_longmemeval, memory_metrics, metrics_from_rankings, rank_sessions

FIXTURE = Path(__file__).parent / "fixtures" / "longmemeval_tiny.json"


def test_load_longmemeval_fixture():
    qs = load_longmemeval(FIXTURE)
    assert [q.qid for q in qs] == ["q1", "q2"] and qs[0].answer_session_ids == {"s2"}
    assert qs[0].rounds[0][1].startswith("user: ")
    assert [sid for sid, _ in qs[0].rounds] == ["s1", "s2", "s2", "s3"]  # s2 has two user-assistant rounds


def test_rank_sessions_uses_max_over_rounds():
    q = np.array([1.0, 0.0])
    rounds = np.array([[0.5, 0.86], [0.9, 0.43], [0.1, 0.99], [0.95, 0.31]])
    assert rank_sessions(q, rounds, ["s1", "s1", "s2", "s2"]) == ["s2", "s1"]


def test_metrics_from_rankings():
    r = [["s2", "s1", "s3"], [f"s{i}" for i in range(1, 11)]]
    m = metrics_from_rankings(r, [{"s2"}, {"s7"}])
    assert m["recall@5"] == 0.5 and m["recall@10"] == 1.0
    assert m["ndcg@10"] == pytest.approx((1 + 1 / math.log2(8)) / 2)


def test_recall_all_needs_every_answer_session_in_the_top_k():
    r = [["s1", "s2", "s3", "s4", "s5", "s6"]]
    m = metrics_from_rankings(r, [{"s1", "s6"}])  # one answer session at rank 1, the other at rank 6
    assert m["recall@5"] == 1.0 and m["recall_any@5"] == 1.0  # "any": at least one in the top 5
    assert m["recall_all@5"] == 0.0 and m["recall_all@10"] == 1.0  # "all": both must be in the top k


def test_memory_metrics_with_keyword_model():
    class KeywordModel:
        """Embeds text as a bag of a few keywords, so retrieval is predictable."""

        vocab = ["dog", "biscuit", "work", "bakery", "hiking", "book"]

        def encode(self, texts, prompt_name=None, **kw):
            v = np.array([[1.0 if w in t.lower() else 0.0 for w in self.vocab] for t in texts]) + 1e-3
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    m = memory_metrics(KeywordModel(), load_longmemeval(FIXTURE))
    assert m["recall@5"] == 1.0 and m["n_questions"] == 2


def test_memory_metrics_encodes_each_unique_round_once():
    class Counting:
        vocab = ["dog", "biscuit", "work", "bakery", "hiking", "book"]
        doc_texts: list = []

        def encode(self, texts, prompt_name=None, **kw):
            if prompt_name == "document":
                self.doc_texts.extend(texts)
            v = np.array([[1.0 if w in t.lower() else 0.0 for w in self.vocab] for t in texts]) + 1e-3
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    qs = load_longmemeval(FIXTURE)
    qs = qs + [qs[0]]  # a repeated haystack: its rounds must not be encoded again
    model = Counting()
    m = memory_metrics(model, qs)
    unique = {t for q in qs for _, t in q.rounds}
    assert sorted(model.doc_texts) == sorted(unique) and m["recall@5"] == 1.0 and m["n_questions"] == 3


def test_reference_models_reuse_the_model_mteb_loaded(monkeypatch):
    from types import SimpleNamespace

    import mteb
    import sentence_transformers

    import embedder.memory_eval as me

    class FakeST(sentence_transformers.SentenceTransformer):
        def __init__(self):  # no weights needed
            self.halved = False

        def half(self):
            self.halved = True
            return self

    inner = FakeST()
    monkeypatch.setattr(mteb, "get_model", lambda name: SimpleNamespace(model=inner))
    def no_direct_load(self, *a, **k):
        raise AssertionError("loaded directly")

    monkeypatch.setattr(sentence_transformers.SentenceTransformer, "__init__", no_direct_load)
    monkeypatch.setattr(me, "memory_metrics", lambda model, queries, batch_size: {"model": model.model})
    out = me.memory_eval_model("org/custom-code-model", [], batch_size=8, fp16=True, reference=True)
    assert out["model"] is inner and inner.halved
    monkeypatch.setattr(mteb, "get_model", lambda name: SimpleNamespace(model=object()))
    with pytest.raises(ValueError, match="SentenceTransformer"):
        me.memory_eval_model("org/other", [], reference=True)


def test_load_longmemeval_reads_utf8(tmp_path):
    import json

    item = {"question_id": "q1", "question": "Where is the café?", "answer_session_ids": ["s1"],
            "haystack_session_ids": ["s1"],
            "haystack_sessions": [[{"role": "user", "content": "東京の café → ok"}, {"role": "assistant", "content": "ok"}]]}
    p = tmp_path / "lme.json"
    p.write_text(json.dumps([item], ensure_ascii=False), encoding="utf-8")
    assert "東京" in load_longmemeval(p)[0].rounds[0][1]


def test_prompt_safe_drops_unknown_prompt_names():
    from embedder.memory_eval import PromptSafe

    class NoPrompts:
        prompts = {}

        def encode(self, texts, prompt_name=None, **kw):
            assert prompt_name is None
            return np.ones((len(texts), 2))

    assert PromptSafe(NoPrompts()).encode(["a"], prompt_name="query").shape == (1, 2)


def test_memory_eval_cli_writes_json(tmp_path, tiny_hf_dir):
    import json

    from embedder.cli import main

    rc = main(["memory-eval", "--config", "configs/eval.yaml", "--set", f"results_dir={tmp_path}",
               "--set", f"longmemeval_path={FIXTURE}", "--set", "references=[]",
               "--set", f"models=[{{name: tiny, path: {tiny_hf_dir}}}]"])
    out = json.loads((tmp_path / "tiny" / "memory.json").read_text())
    assert rc == 0 and out["n_questions"] == 2 and 0.0 <= out["recall@5"] <= 1.0
