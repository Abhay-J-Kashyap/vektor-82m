---
license: apache-2.0
language:
  - en
library_name: sentence-transformers
pipeline_tag: sentence-similarity
tags:
  - sentence-transformers
  - sentence-similarity
  - feature-extraction
  - embeddings
  - modernbert
  - contrastive-learning
  - pretrained-from-scratch
---

# Vektor-82M: An English Embedding Model Built from Scratch

**Vektor-82M** is an 82.2M-parameter English text embedding model with a tokenizer and Transformer encoder designed and pretrained from scratch in PyTorch, followed by contrastive training for semantic representation learning.

The project explores how far a relatively small encoder, trained with a modest compute budget, can go on standard embedding benchmarks.

Rather than evaluating the model in isolation, I conducted a controlled comparison against two similarly sized pretrained encoders:

- [Ettin-encoder-68m](https://huggingface.co/jhu-clsp/ettin-encoder-68m)
- [DistilRoBERTa-base](https://huggingface.co/distilbert/distilroberta-base)

All three encoders went through the same contrastive training stage, allowing a comparison of their resulting embedding quality under a shared training setup.

**Important:** Vektor-82M is an experimental, research-oriented model. It does not outperform established embedding models such as BGE-small or EmbeddingNandi on the reported aggregate benchmarks. The goal is to document the complete process, evaluate a from-scratch encoder, and provide a reproducible engineering reference.

**Resources**
- Model: [Abhay2310/vektor-82m](https://huggingface.co/Abhay2310/vektor-82m)
- Source code, configurations and technical write-up: [GitHub – vektor-82m](https://github.com/Abhay-J-Kashyap/vektor-82m)

---

## Model at a glance

| Property | Value |
|---|---|
| Model type | Bidirectional Transformer encoder |
| Architecture | ModernBERT-style |
| Parameters | 82.2M |
| Hidden dimension | 576 |
| Transformer layers | 16 |
| Attention heads | 9 |
| Vocabulary size | 32,000 BPE tokens + 1 mask token (embedding matrix padded to 32,064) |
| Maximum sequence length | 512 tokens |
| Embedding dimension | 576 |
| Pooling | Mean pooling |
| Normalization | L2 normalization |
| Language | English |
| Framework | PyTorch / Hugging Face / Sentence Transformers |
| Training | MLM pretraining + contrastive learning |
| License | Apache 2.0 |

## 1. Architecture

Vektor-82M uses a ModernBERT-style bidirectional Transformer encoder implemented from scratch in PyTorch.

The architecture incorporates several design choices intended to provide an efficient encoder while retaining the flexibility of a standard Transformer.

### Encoder configuration

| Component | Configuration |
|---|---|
| Transformer layers | 16 |
| Hidden size | 576 |
| Attention heads | 9 |
| Head dimension | 64 |
| Feed-forward dimension | 1536 |
| Feed-forward activation | GeGLU |
| Positional encoding | RoPE |
| RoPE theta | 160,000 |
| Normalization | Pre-norm LayerNorm |
| LayerNorm bias | Disabled |
| Attention | Full attention across all layers |
| Maximum sequence length | 512 |

### Tokenizer

The tokenizer is my own, reused from my earlier [LLM-from-scratch](https://github.com/Abhay-J-Kashyap/LLM_from_scratch) project, with one mask token added for this model.

- Vocabulary: 32,000 byte-level BPE tokens, plus the mask token (32,001 in total)
- Tokenization: Byte-level BPE
- Pre-tokenization: GPT-4 split pattern
- Mask token: Included for masked-language-model pretraining

### Embedding generation

The encoder produces token-level hidden representations. These are converted into sentence embeddings using:

1. Mean pooling over token representations.
2. L2 normalization of the resulting embedding.

The final embedding dimension is **576**.

The model weights can be loaded into the standard Hugging Face `ModernBertModel` implementation without custom model code. An equivalence test in the repository verifies that the custom implementation and the Hugging Face implementation produce matching outputs.

---

## 2. Training

Training was divided into two stages:

1. Masked Language Modeling (MLM) pretraining.
2. Contrastive fine-tuning for sentence embedding tasks.

### Stage 1: Masked Language Modeling

The encoder was pretrained on approximately **8 billion tokens** using a masked-language-modeling objective.

The training corpus consisted of:

| Dataset | Approximate proportion |
|---|---:|
| FineWeb-Edu | 85% |
| CodeParrot-Clean | 7% |
| FineMath | 5% |
| Cosmopedia | 3% |

The model used a 30% masking rate during MLM pretraining.

This stage established the encoder's contextual language representations before sentence-level contrastive optimization.

### Stage 2: Contrastive training

The pretrained encoder was subsequently trained to produce useful sentence embeddings through contrastive learning.

**Training configuration**

| Parameter | Configuration |
|---|---|
| Objective | Cached Multiple Negatives Ranking Loss (MNRL) |
| Negative sampling | In-batch negatives + one hard negative where available |
| Batch size | 512 |
| Temperature | 0.05 |
| Matryoshka dimensions | 576, 256, 128, 64 |
| Training pairs | Approximately 1M |

**Training datasets**

- MS MARCO (with BM25 hard negatives)
- AllNLI
- GooAQ
- Natural Questions
- SQuAD

Stack Exchange data was deliberately excluded from contrastive training because three of the evaluation tasks use Stack Exchange-derived data. This was intended to reduce direct training/evaluation overlap.

---

## 3. Compute

Both training stages were conducted on Modal.

| Stage | Hardware | Compute |
|---|---|---:|
| MLM pretraining | H100 | 4.11 GPU-hours |
| Contrastive training | L40S | 0.9 GPU-hours |
| Total | | 5.01 GPU-hours |

The relatively small compute budget was one of the constraints of this experiment.

Training logs have not been published.

---

## 4. Evaluation

Vektor-82M was evaluated against two encoders trained using the same contrastive stage:

- Ettin-encoder-68m
- DistilRoBERTa-base

Established embedding models were also included as reference baselines:

- all-MiniLM-L6-v2
- bge-small-en-v1.5
- EmbeddingNandi-150M

### 4.1 Embedding benchmark results

Scores are on a **12-task English MTEB subset** (two or three tasks per category, chosen and frozen before any model was trained). Overall is the mean of the six category averages. These numbers are not comparable with full MTEB leaderboard averages. All models were evaluated with the same code.

| Model | Retrieval | STS | Classification | Clustering | PairClassification | Reranking | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Vektor-82M** | 0.228 | 0.796 | 0.648 | 0.442 | 0.905 | 0.553 | **0.595** |
| Ettin-68M + contrastive | 0.248 | 0.824 | 0.685 | 0.468 | 0.938 | 0.586 | 0.625 |
| DistilRoBERTa + contrastive | 0.260 | 0.816 | 0.686 | 0.486 | 0.914 | 0.577 | 0.623 |
| all-MiniLM-L6-v2 | 0.362 | 0.817 | 0.670 | 0.488 | 0.946 | 0.635 | 0.653 |
| bge-small-en-v1.5 | 0.404 | 0.842 | 0.721 | 0.526 | 0.967 | 0.618 | 0.680 |
| EmbeddingNandi-150M | 0.413 | 0.845 | 0.774 | 0.580 | 0.931 | 0.622 | 0.694 |

**Before contrastive training**

| Model | Retrieval | STS | Classification | Clustering | PairClassification | Reranking | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vektor-82M (MLM only) | 0.068 | 0.512 | 0.533 | 0.283 | 0.427 | 0.456 | 0.380 |

The aggregate score improves from 0.380 to 0.595 following contrastive training.

This demonstrates the importance of sentence-level contrastive optimization: MLM pretraining alone does not produce competitive general-purpose sentence embeddings.

### 4.2 Agent-memory retrieval

In addition to standard embedding benchmarks, the models were evaluated on session-level retrieval using **LongMemEval_s** (the authors' cleaned release; 470 questions, excluding the abstention questions).

For each question, the model ranks the user's 38–62 past chat sessions, and we check whether the sessions containing the answer are ranked near the top. **Recall-any@k** counts a question as found if at least one answer session is in the top k. **Recall-all@k** requires every answer session to be in the top k. 300 of the 470 questions need more than one session, so recall-all is the stricter and more informative number.

| Model | Recall-any@5 | Recall-all@5 | Recall-any@10 | Recall-all@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| **Vektor-82M** | 0.962 | 0.832 | 0.979 | 0.919 | **0.875** |
| Ettin-68M + contrastive | 0.964 | 0.855 | 0.981 | 0.934 | 0.896 |
| DistilRoBERTa + contrastive | 0.972 | 0.872 | 0.981 | 0.943 | 0.914 |
| all-MiniLM-L6-v2 | 0.977 | 0.849 | 0.985 | 0.951 | 0.910 |
| bge-small-en-v1.5 | 0.970 | 0.864 | 0.979 | 0.945 | 0.905 |
| EmbeddingNandi-150M | 0.970 | 0.885 | 0.989 | 0.964 | 0.925 |
| Vektor-82M (MLM only) | 0.053 | 0.040 | 0.143 | 0.074 | 0.048 |

### 4.3 What the results tell us

A few observations from the experiments:

- **Contrastive training makes a substantial difference.** Vektor's overall benchmark score increases from 0.380 to 0.595.
- **Pretraining initialization matters.** Both pretrained comparison encoders outperform Vektor after receiving the same contrastive training stage, by about 0.03 overall. For scale: Ettin-encoder-68m was pretrained by its authors on about 2T tokens, roughly 250 times Vektor's 8B.
- **Established embedding models remain stronger.** BGE-small and EmbeddingNandi achieve higher aggregate scores.
- **Memory retrieval is a useful additional evaluation.** Vektor achieves 0.979 Recall-any@10 and 0.919 Recall-all@10 on the reported LongMemEval evaluation, although it does not lead the comparison.

The results suggest that the contrastive training pipeline is effective, while the quality of the initial pretrained representations remains an important factor in downstream embedding performance.

Each model was trained once (no repeated seeds), so differences of about 0.01 may not be significant.

---

## 5. Usage

Vektor-82M is compatible with the Sentence Transformers library.

### Installation

```bash
pip install -U sentence-transformers
```

### Generate embeddings

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Abhay2310/vektor-82m")

queries = model.encode(
    ["how do I reset my password?"],
    prompt_name="query"
)

documents = model.encode(
    ["To reset your password, open Settings > Security."],
    prompt_name="document"
)

similarity = model.similarity(queries, documents)

print(similarity)
```

### Query and document prompts

Use the following conventions:

| Use case | Prompt |
|---|---|
| Search queries | `query` |
| Documents/passages being searched | `document` |
| Symmetric similarity | `query` |
| Clustering | `query` |
| Classification | `query` |

For asymmetric retrieval, use `query` for the search input and `document` for the passages being indexed.

`prompt_name="query"` prepends `"query: "` and `prompt_name="document"` prepends `"passage: "`, matching how the model was trained. No prompt is added by default, so always pass `prompt_name`.

### Reduced embedding dimensions

Vektor-82M was trained with Matryoshka representation learning at four dimensions:

- 576
- 256
- 128
- 64

Embeddings can be truncated using Sentence Transformers:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "Abhay2310/vektor-82m",
    truncate_dim=128
)

embeddings = model.encode(
    ["A sample sentence for embedding."],
    prompt_name="query"
)

print(embeddings.shape)
```

This allows experimentation with smaller embedding representations when storage or retrieval efficiency is important. Reduced dimensions involve a potential trade-off in embedding quality.

---

## 6. Limitations

Vektor-82M is an experimental model and has several limitations:

- **English only:** It has not been trained or evaluated for multilingual representation learning.
- **Limited pretraining budget:** Approximately 8B tokens and 4.11 H100-hours of compute were used for pretraining.
- **Below established embedding baselines:** It trails models such as bge-small-en-v1.5 and EmbeddingNandi-150M across the reported aggregate benchmark.
- **Maximum context length:** The model supports sequences up to 512 tokens.
- **Training logs:** Detailed training logs have not been published.
- **Dataset overlap considerations:** MS MARCO and Natural Questions training splits were used, as is common in embedding-model training. Results should be interpreted with the associated dataset-overlap considerations.
- **Single training run:** Each model in the comparison was trained once, without repeated seeds.

This model should be viewed as a research and engineering experiment rather than a replacement for established production embedding models.

---

## 7. Reproducibility and implementation

The complete implementation, model configurations, training pipeline and technical write-up are available in the GitHub repository.

**Repository:** https://github.com/Abhay-J-Kashyap/vektor-82m

The repository documents the architecture, tokenizer, training stages and evaluation setup.

The released weights are compatible with the standard Hugging Face ModernBERT implementation, without requiring custom model code.

---

## 8. Citation

If you use Vektor-82M in your research or projects, please reference the model repository:

```text
Vektor-82M: An English Embedding Model Built from Scratch
Abhay J Kashyap
https://github.com/Abhay-J-Kashyap/vektor-82m
https://huggingface.co/Abhay2310/vektor-82m
```

## Acknowledgements

Built independently by **Abhay J Kashyap**.

The project uses publicly available datasets, open-source libraries and pretrained model references documented in the repository.

Released under the Apache 2.0 License.
