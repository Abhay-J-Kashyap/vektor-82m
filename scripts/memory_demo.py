"""Tiny agent-memory demo: store facts a user mentioned, ask questions, show what the model retrieves.

    python scripts/memory_demo.py --model path/or/hub-id
"""

import argparse

import numpy as np
from sentence_transformers import SentenceTransformer

MEMORIES = [
    "I adopted a beagle named Biscuit last spring.",
    "I'm allergic to peanuts, so please avoid recipes with them.",
    "My sister Priya is getting married in Jaipur in February.",
    "I work night shifts at a hospital pharmacy.",
    "I'm learning to play the violin and practise on weekends.",
    "My laptop is a 2019 ThinkPad that overheats when gaming.",
    "I prefer window seats and always fly with IndiGo.",
    "I'm training for a half marathon in Bengaluru.",
    "I switched to a vegetarian diet three months ago.",
    "My favourite author is Ursula K. Le Guin.",
]
QUESTIONS = [
    "What should I keep in mind when suggesting a snack for me?",
    "Any tips for my upcoming trip for a family wedding?",
    "Why does my computer get so hot?",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--top", type=int, default=3)
    args = p.parse_args()
    model = SentenceTransformer(args.model)
    prompts = model.prompts or {}
    mem = model.encode(MEMORIES, prompt_name="document" if "document" in prompts else None, normalize_embeddings=True)
    for q in QUESTIONS:
        qv = model.encode([q], prompt_name="query" if "query" in prompts else None, normalize_embeddings=True)[0]
        scores = mem @ qv
        print(f"\nQ: {q}")
        for i in np.argsort(-scores)[: args.top]:
            print(f"  {scores[i]:.3f}  {MEMORIES[i]}")


if __name__ == "__main__":
    main()
