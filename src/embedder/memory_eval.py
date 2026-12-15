"""Agent-memory retrieval: can the model find the past chat session that holds the answer?

Uses LongMemEval's `_s` file: each question comes with a haystack of past chat sessions about the user,
and the ids of the sessions that contain the answer. Each user–assistant round is embedded as a passage;
a session's score is the best score among its rounds. Abstention questions (ids ending `_abs`) are skipped.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class MemoryQuery:
    qid: str
    question: str
    rounds: list[tuple[str, str]]  # (session_id, "user: ...\nassistant: ...")
    answer_session_ids: set[str]


def _rounds(session_id: str, turns: list[dict]) -> list[tuple[str, str]]:
    out, current = [], []
    for t in turns:
        if t["role"] == "user" and current:
            out.append((session_id, "\n".join(current)))
            current = []
        current.append(f"{t['role']}: {t['content']}")
    if current:
        out.append((session_id, "\n".join(current)))
    return out


def load_longmemeval(path: Path) -> list[MemoryQuery]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    queries = []
    for it in items:
        if it["question_id"].endswith("_abs"):
            continue
        rounds = []
        for sid, turns in zip(it["haystack_session_ids"], it["haystack_sessions"]):
            rounds.extend(_rounds(sid, turns))
        queries.append(MemoryQuery(it["question_id"], it["question"], rounds, set(it["answer_session_ids"])))
    return queries


def rank_sessions(q_vec: np.ndarray, round_vecs: np.ndarray, round_session_ids: list[str]) -> list[str]:
    scores = round_vecs @ q_vec
    best: dict[str, float] = {}
    order: list[str] = []
    for sid, s in zip(round_session_ids, scores):
        if sid not in best:
            order.append(sid)
            best[sid] = float(s)
        else:
            best[sid] = max(best[sid], float(s))
    # Stable sort keeps first-appearance order for ties.
    return sorted(order, key=lambda sid: -best[sid])


def metrics_from_rankings(rankings: list[list[str]], answers: list[set[str]], ks=(5, 10)) -> dict:
    """recall_any@k: at least one answer session in the top k (also kept as "recall@k", the original key).
    recall_all@k: every answer session in the top k (stricter; matters for multi-session questions)."""
    out = {}
    for k in ks:
        out[f"recall_any@{k}"] = sum(bool(set(r[:k]) & a) for r, a in zip(rankings, answers)) / len(rankings)
        out[f"recall@{k}"] = out[f"recall_any@{k}"]
        out[f"recall_all@{k}"] = sum(a <= set(r[:k]) for r, a in zip(rankings, answers)) / len(rankings)
    ndcgs = []
    for r, a in zip(rankings, answers):
        dcg = sum(1 / math.log2(i + 2) for i, sid in enumerate(r[:10]) if sid in a)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(a), 10)))
        ndcgs.append(dcg / ideal if ideal else 0.0)
    out["ndcg@10"] = sum(ndcgs) / len(ndcgs)
    return out


def memory_metrics(model, queries: list[MemoryQuery], batch_size: int = 64) -> dict:
    rankings, answers = [], []
    q_vecs = np.asarray(model.encode([q.question for q in queries], prompt_name="query", batch_size=batch_size))
    # Haystacks share many sessions: embed every distinct round once, in one call, then look rounds up.
    texts = list(dict.fromkeys(text for q in queries for _, text in q.rounds))
    index = {text: i for i, text in enumerate(texts)}
    vecs = np.asarray(model.encode(texts, prompt_name="document", batch_size=batch_size))
    for q, q_vec in zip(queries, q_vecs):
        r_vecs = vecs[[index[text] for _, text in q.rounds]]
        rankings.append(rank_sessions(q_vec, r_vecs, [sid for sid, _ in q.rounds]))
        answers.append(q.answer_session_ids)
    out = metrics_from_rankings(rankings, answers)
    out["n_questions"] = len(queries)
    return out


class PromptSafe:
    """Passes prompt_name only if the model defines it (reference models may have no query/document prompts)."""

    def __init__(self, model):
        self.model = model

    def encode(self, texts, prompt_name=None, **kw):
        prompts = getattr(self.model, "prompts", None) or {}
        return self.model.encode(texts, prompt_name=prompt_name if prompt_name in prompts else None, **kw)


def memory_eval_model(path: str, queries: list[MemoryQuery], batch_size: int = 64, fp16: bool = False,
                      reference: bool = False) -> dict:
    """LongMemEval metrics for one model. Ours load as SentenceTransformers; a reference model reuses the
    SentenceTransformer that mteb.get_model loads (its pinned revision and loader, so models with custom
    code work and the memory scores use the same weights as the MTEB scores)."""
    import sentence_transformers

    if reference:
        import mteb

        model = getattr(mteb.get_model(str(path)), "model", None)
        if not isinstance(model, sentence_transformers.SentenceTransformer):
            raise ValueError(f"mteb did not load {path} as a SentenceTransformer; no memory eval for it")
    else:
        model = sentence_transformers.SentenceTransformer(str(path))
    if fp16:
        model.half()
    return memory_metrics(PromptSafe(model), queries, batch_size=batch_size)


def memory_eval_from_config(cfg: dict, only: list[str] | None = None) -> dict:
    queries = load_longmemeval(Path(cfg["longmemeval_path"]))
    results_dir = Path(cfg.get("results_dir", "results"))
    entries = [(m["name"], m["path"], False) for m in cfg.get("models", [])]
    entries += [(r.split("/")[-1], r, True) for r in cfg.get("references", [])]
    summary = {}
    for name, path, reference in entries:
        if only and name not in only:
            continue
        try:
            m = memory_eval_model(path, queries, batch_size=int(cfg.get("batch_size", 64)),
                                  fp16=bool(cfg.get("fp16", False)), reference=reference)
        except Exception as exc:
            print(f"{name}: memory eval failed ({type(exc).__name__}: {exc})")
            continue
        (results_dir / name).mkdir(parents=True, exist_ok=True)
        (results_dir / name / "memory.json").write_text(json.dumps(m, indent=2))
        summary[name] = m
        print(f"{name}: recall@5={m['recall@5']:.3f} recall@10={m['recall@10']:.3f} ndcg@10={m['ndcg@10']:.3f}")
    return summary
