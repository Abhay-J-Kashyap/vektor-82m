"""Quick sanity check that saved embedding models retrieve sensibly (not an evaluation).

    python scripts/retrieval_check.py outputs/contrastive/own outputs/contrastive/ettin68m ...
"""

import sys

from sentence_transformers import SentenceTransformer

QUERIES = ["how do I boil an egg?", "what causes rain?", "python sort a list in reverse"]
DOCS = ["Place the egg in boiling water for about nine minutes, then cool it in cold water.",
        "Rain forms when water vapour in clouds condenses into droplets heavy enough to fall.",
        "Use sorted(items, reverse=True) or items.sort(reverse=True) to sort in descending order.",
        "The stock market closed higher on Friday after strong earnings reports.",
        "The Eiffel Tower is a wrought-iron lattice tower in Paris, France."]

for path in sys.argv[1:]:
    m = SentenceTransformer(path)
    q = m.encode(QUERIES, prompt_name="query")
    d = m.encode(DOCS, prompt_name="document")
    sims = q @ d.T
    hits = sum(int(sims[i].argmax() == i) for i in range(len(QUERIES)))
    margin = min(sims[i, i] - max(s for j, s in enumerate(sims[i]) if j != i) for i in range(len(QUERIES)))
    print(f"{path}: dim {q.shape[1]}, top-1 correct {hits}/{len(QUERIES)}, worst margin {margin:+.3f}")
