"""Model cards and Hugging Face uploads for the released models: our encoder, our embedding model, and the
two baselines (encoders of similar size put through the identical contrastive stage)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Literal

Kind = Literal["encoder", "embedding", "baseline_ettin68m", "baseline_distilroberta"]

# Third-party encoders put through our contrastive stage. Key = the suffix of their card kind and the
# prefix of their facts (<key>_gpu_hours, <key>_usd).
BASELINES: dict[str, dict] = {
    "ettin68m": {"name": "Ettin-encoder-68m", "hub_id": "jhu-clsp/ettin-encoder-68m",
                 "by": "Johns Hopkins University (CLSP)", "tag": "modernbert", "dim": 512,
                 "architecture": "Ettin-encoder-68m (68M parameters; ModernBERT architecture, 19 layers, hidden size 512)"},
    "distilroberta": {"name": "DistilRoBERTa-base", "hub_id": "distilbert/distilroberta-base",
                      "by": "Hugging Face (distilled from RoBERTa-base)", "tag": "roberta", "dim": 768,
                      "architecture": "DistilRoBERTa-base (82M parameters; RoBERTa architecture, 6 layers, hidden size 768)"},
}
KINDS: tuple[str, ...] = ("encoder", "embedding") + tuple(f"baseline_{b}" for b in BASELINES)


def _template_path() -> Path:
    for candidate in (Path(__file__).resolve().parents[2] / "templates" / "model_card.md",
                      Path.cwd() / "templates" / "model_card.md"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("templates/model_card.md not found")


_ARCH = ("ModernBERT-style bidirectional encoder written from scratch in PyTorch: {params_m}M parameters, "
         "16 layers, hidden size 576, 9 attention heads, GeGLU feed-forward (1536), RoPE positions (theta 160,000), "
         "pre-norm LayerNorm without biases, all layers full attention, max length 512 tokens. Tokenizer: the "
         "author's own 32k byte-level BPE (GPT-4 split pattern) plus a mask token. Weights load into the stock "
         "Hugging Face `ModernBertModel` with no custom code; an equivalence test checks the two give the same "
         "outputs.")
_PRETRAIN_DATA = ("Masked-language-model pretraining (30% masking) on {tokens_seen_b}B tokens: ~85% FineWeb-Edu, "
                  "~7% Python code (codeparrot-clean), ~5% FineMath, ~3% Cosmopedia.")
_CONTRASTIVE_DATA = ("Contrastive training with in-batch negatives plus one hard negative where available "
                     "(cached MNRL, batch 512, temperature 0.05, Matryoshka dims {dims}) on ~1M English pairs: "
                     "MS MARCO (BM25 hard negatives), AllNLI, GooAQ, Natural Questions, SQuAD. No Stack Exchange "
                     "data, because three evaluation tasks come from Stack Exchange.")
_EMBED_USAGE = """```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("{repo}")
queries = model.encode(["how do I reset my password?"], prompt_name="query")
docs = model.encode(["To reset your password, open Settings > Security."], prompt_name="document")
print(model.similarity(queries, docs))
```
Use `prompt_name="query"` for queries and for symmetric tasks (similarity, clustering, classification), and
`prompt_name="document"` for passages being searched. Vectors are L2-normalised; they can be truncated to
256, 128 or 64 dimensions (`truncate_dim=...`) with a small loss in quality."""


def _facts_for(kind: Kind, f: dict) -> dict:
    common = {"license": f["license"], "github_url": f["github_url"], "wandb_url": f["wandb_url"] or "not published",
              "author": f["author"]}
    results = f"{f['results_table']}\n\nAgent-memory retrieval (LongMemEval, session level):\n\n{f['memory_table']}"
    if kind == "encoder":
        return common | {
            "library_name": "transformers", "pipeline_tag": "fill-mask", "tags": "- modernbert\n- fill-mask",
            "title": "Vektor-82M encoder (pretrained from scratch)",
            "summary": ("An English encoder pretrained from scratch with masked-language modelling. It is the base "
                        f"of the embedding model [{f['embedding_repo']}](https://huggingface.co/{f['embedding_repo']}); "
                        "on its own it predicts masked tokens and is meant for fine-tuning."),
            "architecture": _ARCH.format(**f),
            "training_data": _PRETRAIN_DATA.format(**f),
            "cost": (f"Pretraining: {f['pretrain_gpu_hours']} H100-hours, ${f['pretrain_usd']:.2f} on Modal. "
                     f"Whole project: ${f['total_usd']:.2f}."),
            "results": f"Masked-token accuracy on held-out data: {f['mlm_acc']:.2f}. Embedding results: see the embedding model.",
            "limitations": ("English only. Trained on far fewer tokens than production encoders (ModernBERT saw ~2T), "
                            "so expect weaker downstream quality. Max 512 tokens."),
            "usage": ("```python\nfrom transformers import pipeline\n\n"
                      f'fill = pipeline("fill-mask", model="{f["encoder_repo"]}")\n'
                      'print(fill("The capital of France is<|mask|>."))\n```'),
        }
    if kind == "embedding":
        baselines = " and ".join(
            f"{b['name']} ([{f[f'baseline_{key}_repo']}](https://huggingface.co/{f[f'baseline_{key}_repo']}))"
            for key, b in BASELINES.items())
        return common | {
            "library_name": "sentence-transformers", "pipeline_tag": "sentence-similarity",
            "tags": "- sentence-transformers\n- sentence-similarity\n- feature-extraction\n- modernbert",
            "title": "Vektor-82M (English embedding model, built from scratch)",
            "summary": ("An English text embedding model whose tokenizer and encoder were built and pretrained from "
                        "scratch, then trained contrastively. Released with a head-to-head comparison against two "
                        f"encoders of similar size put through the identical contrastive stage: {baselines}."),
            "architecture": _ARCH.format(**f) + f" Mean pooling, then L2 normalisation; {f['embedding_dim']}-dim vectors.",
            "training_data": _PRETRAIN_DATA.format(**f) + "\n\n" + _CONTRASTIVE_DATA.format(dims="576/256/128/64"),
            "cost": (f"Pretraining: {f['pretrain_gpu_hours']} H100-hours (${f['pretrain_usd']:.2f}). Contrastive: "
                     f"{f['contrastive_gpu_hours']} L40S-hours (${f['contrastive_usd']:.2f}). Whole project, "
                     f"including the baselines: ${f['total_usd']:.2f} of Modal credit."),
            "results": results,
            "limitations": ("English only. Small and briefly pretrained, so it trails established small embedding "
                            "models such as bge-small on most tasks; the comparison table shows by how much. "
                            "Max 512 tokens. Training pairs include MS MARCO and NQ train splits, as most "
                            "embedding models do."),
            "usage": _EMBED_USAGE.format(repo=f["embedding_repo"]),
        }
    if kind.startswith("baseline_") and kind.removeprefix("baseline_") in BASELINES:
        key = kind.removeprefix("baseline_")
        b = BASELINES[key]
        return common | {
            "library_name": "sentence-transformers", "pipeline_tag": "sentence-similarity",
            "tags": f"- sentence-transformers\n- sentence-similarity\n- {b['tag']}\n- baseline",
            "title": f"Vektor baseline: {b['name']}",
            "summary": (f"{b['name']} baseline: [{b['hub_id']}](https://huggingface.co/{b['hub_id']}) put through "
                        f"exactly the same contrastive stage as [{f['embedding_repo']}]"
                        f"(https://huggingface.co/{f['embedding_repo']}), as a comparison point of similar size. "
                        f"The encoder is {b['name']} by {b['by']}; only the contrastive stage was done here."),
            "architecture": f"{b['architecture']}, mean pooling, L2 normalisation; {b['dim']}-dim vectors.",
            "training_data": _CONTRASTIVE_DATA.format(dims=f"{b['dim']}/256/128/64"),
            "cost": (f"Contrastive: {f[f'{key}_gpu_hours']} L40S-hours (${f[f'{key}_usd']:.2f}) on Modal."),
            "results": results,
            "limitations": "English only. Max 512 tokens in this setup. A comparison baseline, not a tuned model.",
            "usage": _EMBED_USAGE.format(repo=f[f"{kind}_repo"]),
        }
    raise ValueError(f"unknown card kind {kind!r}")


def render_model_card(kind: Kind, facts: dict) -> str:
    fields = _facts_for(kind, facts)
    card = _template_path().read_text(encoding="utf-8")
    for key, value in fields.items():
        card = card.replace("{{" + key + "}}", str(value))
    leftover = re.findall(r"\{\{(\w+)\}\}", card)
    if leftover:
        raise KeyError(f"unfilled card fields: {leftover}")
    return card


def push(folder: Path, repo_id: str, card: str, private: bool = True, api=None) -> str:
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    folder = Path(folder)
    (folder / "README.md").write_text(card, encoding="utf-8")
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, commit_message="Upload model and model card")
    return f"https://huggingface.co/{repo_id}"


def total_cost(costs_csv: Path) -> float:
    with Path(costs_csv).open() as f:
        return sum(float(r["usd"]) for r in csv.DictReader(f))


def release_from_config(cfg: dict, api=None) -> dict[str, str]:
    """Render every card from results/ and facts in the config, then push each model folder."""
    if not cfg.get("hf_namespace"):
        raise ValueError("set hf_namespace in configs/release.yaml (your Hugging Face username)")
    ns = cfg["hf_namespace"]
    facts = dict(cfg["facts"])
    facts.update({f"{kind}_repo": f"{ns}/{cfg['repos'][kind]}" for kind in KINDS})
    results_dir = Path(cfg.get("results_dir", "results"))
    facts["results_table"] = (results_dir / "README_table.md").read_text().strip()
    facts["memory_table"] = memory_table(results_dir)
    facts.setdefault("total_usd", total_cost(Path(cfg.get("costs_csv", results_dir / "costs.csv"))))
    urls = {}
    for kind in KINDS:
        urls[kind] = push(Path(cfg["dirs"][kind]), facts[f"{kind}_repo"], render_model_card(kind, facts),
                          private=bool(cfg.get("private", True)), api=api)
        print(f"{kind}: {urls[kind]}")
    return urls


def memory_table(results_dir: Path) -> str:
    """recall-any@k: at least one answer session in the top k; recall-all@k: every answer session in the top k."""
    keys = ["recall_any@5", "recall_all@5", "recall_any@10", "recall_all@10", "ndcg@10"]
    rows = ["| model | recall-any@5 | recall-all@5 | recall-any@10 | recall-all@10 | nDCG@10 |",
            "|---|---|---|---|---|---|"]
    for f in sorted(Path(results_dir).glob("*/memory.json")):
        m = json.loads(f.read_text())
        for k in (5, 10):  # results written before the any/all split only have "recall@k" (= recall-any)
            m.setdefault(f"recall_any@{k}", m.get(f"recall@{k}"))
        cells = [f"{m[k]:.2f}" if m.get(k) is not None else "n/a" for k in keys]
        rows.append(f"| {f.parent.name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)
