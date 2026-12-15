"""Free local dry run of a contrastive config before paying for it: the real model, tokenizer, prompts and
loss for 2 tiny CPU steps, then save, reload and encode (including an input longer than max_seq_length).

    python scripts/dryrun_contrastive.py configs/contrastive_ettin68m.yaml
"""

import sys
import tempfile

import numpy as np
from datasets import Dataset
from sentence_transformers import SentenceTransformer

from embedder.config import load_config
from embedder.contrastive import train_contrastive

cfg = load_config(sys.argv[1])
with tempfile.TemporaryDirectory() as tmp:
    run = cfg | {"out_dir": f"{tmp}/st", "batch_size": 8, "mini_batch_size": 4, "max_steps": 2, "save_steps": 1000,
                 "logging_steps": 1, "bf16": False, "wandb": {"enabled": False}, "cap_usd": 0.0, "gpu": "free",
                 "cost_log": f"{tmp}/costs.csv"}
    rows = {"anchor": [f"what is item number {i}?" for i in range(16)],
            "positive": [f"item number {i} is a thing described here." for i in range(16)]}
    out = train_contrastive(run, datasets={"toy": Dataset.from_dict(rows)})
    m = SentenceTransformer(str(out))
    long = "the quick brown fox jumps over the lazy dog. " * 120  # ~1,100 tokens
    v = m.encode(["what is a fox?", long], prompt_name="query")
    print(f"OK {cfg['model']}: dim {v.shape[1]}, max_seq_length {m.max_seq_length}, "
          f"norms {np.linalg.norm(v, axis=1).round(4).tolist()}, prompts {m.prompts}")
