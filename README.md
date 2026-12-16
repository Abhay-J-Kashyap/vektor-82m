# Vektor-82M

An English text embedding model built end to end: my own tokenizer, an 82M-parameter ModernBERT-style encoder pretrained from scratch, a contrastive stage that turns it into an embedding model, and a fixed evaluation. Two public encoders of similar size, Ettin-encoder-68m and DistilRoBERTa-base, went through the identical contrastive stage as baselines: same data, settings and learning rate, so the differences between the three come from the pretrained encoders they started from (which differ in pretraining data, scale and architecture, not just token count).

Everything (data preparation, pretraining, contrastive training of all three encoders, evaluation) ran on [Modal](https://modal.com): one H100 for pretraining, L40S GPUs for contrastive training and L4s for evaluation.

**Model:** [Abhay2310/vektor-82m on Hugging Face](https://huggingface.co/Abhay2310/vektor-82m). The full story, including what went wrong, is in [docs/writeup.md](docs/writeup.md).

## Results

Twelve English MTEB tasks across six task types, chosen and frozen in code before any model was trained (`src/embedder/eval_tasks.py`). Each cell is the mean main score of that type's tasks; "overall" is the mean of the six type averages. Every model ran with the same code and fp16, at encode batch 256 (halved automatically only where a model ran out of GPU memory: EmbeddingNandi-150M, which sets no input-length limit, ran retrieval at 32 and LongMemEval at 16; batch size changes speed, not embeddings).

| model | Retrieval | STS | Classification | Clustering | PairClassification | Reranking | overall |
|---|---|---|---|---|---|---|---|
| **vektor-82m (ours)** | 0.228 | 0.796 | 0.648 | 0.442 | 0.905 | 0.553 | **0.595** |
| Ettin-encoder-68m + same contrastive stage | 0.248 | 0.824 | 0.685 | 0.468 | 0.938 | 0.586 | 0.625 |
| DistilRoBERTa-base + same contrastive stage | 0.260 | 0.816 | 0.686 | 0.486 | 0.914 | 0.577 | 0.623 |
| vektor-82m before contrastive training (floor) | 0.068 | 0.512 | 0.533 | 0.283 | 0.427 | 0.456 | 0.380 |
| all-MiniLM-L6-v2 (reference) | 0.362 | 0.817 | 0.670 | 0.488 | 0.946 | 0.635 | 0.653 |
| bge-small-en-v1.5 (reference) | 0.404 | 0.842 | 0.721 | 0.526 | 0.967 | 0.618 | 0.680 |
| EmbeddingNandi-150M (reference) | 0.413 | 0.845 | 0.774 | 0.580 | 0.931 | 0.622 | 0.694 |

- **vektor-82m is about 0.03 behind both baselines overall** (0.595 vs 0.625 and 0.623), most on retrieval and reranking. Pair classification and reranking are single-task types, so they weigh as much in "overall" as the three-task types; the plain mean over all 12 tasks tells the same story (0.559 vs 0.587 and 0.589).
- Contrastive training lifts the same encoder from 0.380 to 0.595.
- It beats all-MiniLM-L6-v2 on two tasks: TweetSentiment (0.591 vs 0.541) and StackExchange clustering (0.566 vs 0.520).
- The three references are published models evaluated as released (their own prompts and length limits). They were trained with different, much larger contrastive recipes, so they are reference points, not like-for-like baselines.

Agent memory on LongMemEval_s (the authors' cleaned release, 470 questions without the abstention ones): for each question, rank the user's 38-62 past chat sessions and find the ones that hold the answer (300 of the 470 questions need more than one session). recall-any@k counts a question as found if at least one answer session is in the top k; recall-all@k needs every answer session in the top k.

| model | recall-any@5 | recall-all@5 | recall-any@10 | recall-all@10 | nDCG@10 |
|---|---|---|---|---|---|
| **vektor-82m (ours)** | 0.962 | **0.832** | 0.979 | 0.919 | 0.875 |
| Ettin-encoder-68m + same contrastive stage | 0.964 | 0.855 | 0.981 | 0.934 | 0.896 |
| DistilRoBERTa-base + same contrastive stage | 0.972 | 0.872 | 0.981 | 0.943 | 0.914 |
| vektor-82m before contrastive training (floor) | 0.053 | 0.040 | 0.143 | 0.074 | 0.048 |
| all-MiniLM-L6-v2 (reference) | 0.977 | 0.849 | 0.985 | 0.951 | 0.910 |
| bge-small-en-v1.5 (reference) | 0.970 | 0.864 | 0.979 | 0.945 | 0.905 |
| EmbeddingNandi-150M (reference) | 0.970 | 0.885 | 0.989 | 0.964 | 0.925 |

Per-task scores are in `results/<model>/mteb_scores.json` and `results/<model>/memory.json` (there `own` is vektor-82m and `own_raw` its encoder before contrastive training). All numbers come from one training run per model.

## Use the model

The model is on the Hugging Face Hub: [**Abhay2310/vektor-82m**](https://huggingface.co/Abhay2310/vektor-82m).

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Abhay2310/vektor-82m")
queries = model.encode(["how do I reset my password?"], prompt_name="query")  # adds "query: "
docs = model.encode(["Open Settings > Security and choose Reset password."], prompt_name="document")  # adds "passage: "
print(model.similarity(queries, docs))
```

Use `prompt_name="query"` for queries and for symmetric tasks (similarity, clustering, classification), and `prompt_name="document"` for passages being searched. Vectors are 576-dim and L2-normalised; `truncate_dim=256`, `128` or `64` gives smaller vectors (Matryoshka training) at a small cost in quality. Inputs are cut at 512 tokens.

## Training recipe

Two stages: pretraining, then post-training (contrastive). There was no separate mid-training stage: the data mix and context length stay the same for the whole of pretraining, including its final learning-rate decay.

**Stage 1: pretraining** (masked-language modelling, from random initialisation; 1 H100, 4.1 h)

| Setting | Value |
|---|---|
| Model | 82.2M parameters: 16 layers, hidden 576, 9 heads, GeGLU feed-forward 1536, RoPE, max length 512 |
| Objective | Masked-language modelling: 30% of tokens selected (80% replaced by the mask token, 10% by a random token, 10% left unchanged); loss only at selected positions |
| Data | 8.0B tokens (plus 100M held out for validation): FineWeb-Edu 84.6%, Python code (codeparrot-clean) 7.2%, FineMath 5.3%, Cosmopedia 2.9%. Source weights were rescaled by tokens per document so token shares hit their targets |
| Batch | 1,024 sequences × 512 tokens = 524,288 tokens per step; 15,258 steps |
| Optimiser | AdamW, peak learning rate 8e-4, betas 0.9 / 0.98, weight decay 1e-5, gradient clipping at 1.0 |
| Schedule | Warmup-stable-decay: linear warmup over the first 2% of steps, constant, then linear decay to 0 over the last 10% |
| Precision | bf16 autocast, `torch.compile`, FlashAttention (PyTorch SDPA) |
| Result | Validation loss 10.48 → 1.81 and masked-token accuracy 63.8%; the final decay phase alone lowered validation loss from about 1.91 to 1.81 |

**Stage 2: post-training** (contrastive, starting from the stage-1 encoder; 1 L40S, 54 min). The two baselines went through this stage only, from their released checkpoints, with identical settings.

| Setting | Value |
|---|---|
| Model | The encoder plus mean pooling and L2 normalisation (sentence-transformers) |
| Loss | Cached multiple-negatives ranking loss (in-batch negatives plus one hard negative where the data has it), scale 20 (temperature 0.05), wrapped in a Matryoshka loss over 576 / 256 / 128 / 64 dimensions |
| Data | 1.04M English pairs and triplets, one epoch: MS MARCO with BM25 hard negatives (400k), AllNLI triplets (300k), GooAQ (150k), Natural Questions (100k), SQuAD (87.6k). Each batch comes from one dataset (drawn in proportion to size) with no duplicate texts. No Stack Exchange data, because three evaluation tasks come from Stack Exchange |
| Prompts | `query: ` for queries and for symmetric data (NLI), `passage: ` for documents |
| Batch | 512 (gradient caching with mini-batches of 64, so it fits on one GPU); 2,029 steps |
| Optimiser | AdamW, learning rate 1e-4, 5% linear warmup then linear decay, bf16, max length 512 |

## How it works

| Stage | What happens | Where |
|---|---|---|
| Tokenizer | My 32k byte-level BPE from [LLM_from_scratch](https://github.com/Abhay-J-Kashyap/LLM_from_scratch) plus a `<\|mask\|>` token | `src/embedder/tokenizer.py` |
| Encoder | ModernBERT-style encoder written in PyTorch: 16 layers, hidden 576, GeGLU, RoPE, 82.2M params. Weight-compatible with Hugging Face's `ModernBertModel` (checked by an equivalence test), so the release needs no custom code | `model.py`, `convert.py` |
| Pretraining | Masked-language modelling (30%) on 8.0B tokens (FineWeb-Edu, Python code, FineMath, Cosmopedia), warmup-stable-decay schedule, atomic resumable checkpoints, and a budget guard that ends the run before it uses more than $20 of GPU time (about $22 with container CPU/RAM) | `data.py`, `pretrain.py`, `schedule.py`, `checkpoint.py` |
| Contrastive | sentence-transformers: cached in-batch-negatives loss with hard negatives, batch 512, Matryoshka dims, `query: ` / `passage: ` prompts, ~1M public English pairs (no Stack Exchange data, because three evaluation tasks come from Stack Exchange) | `contrastive.py` |
| Evaluation | The frozen 12-task MTEB subset and LongMemEval, one Modal L4 per (model, task group), all in parallel | `evaluate.py`, `memory_eval.py`, `eval_tasks.py` |
| Release | Model cards rendered from results; uploads to the Hugging Face Hub | `release.py` |
| Safety | A watchdog thread in every paid container stops runs that hang, diverge (NaN loss) or pass a hard dollar cap, and blocks automatic retries after a trip | `watchdog.py`, `modal_app.py` |

## Reproduce

Setup: `pip install -r requirements.txt && pip install -e .`, then `pytest` (CPU, about a minute).
For Modal, run once on your machine from the project folder: `pip install modal`, `pip install -e . --no-deps` into the **same** Python environment that runs the `modal` command (Modal ships the `embedder` package by importing it locally), `modal setup`, `modal secret create wandb WANDB_API_KEY=...` and `modal secret create huggingface HF_TOKEN=...` (a read token is enough until release). Both secrets must exist before any `modal run`, since every run loads the whole app. Set a workspace spending limit in Modal's settings. Use `--detach` for long training runs so a closed laptop doesn't cancel them; never for `eval_run` (see step 8).

1. **Check the data sources** (Kaggle, free):
   `python -m embedder prepare-data --config configs/data.yaml --set total_tokens=20000000 --set shard_tokens=5000000 --set out_dir=/kaggle/working/tok_check`
2. **Smoke-test pretraining** (Kaggle T4, free, ~1 h):
   `python -m embedder prepare-data --config configs/data.yaml --set total_tokens=60000000 --set shard_tokens=10000000 --set out_dir=/kaggle/working/data`
   `python -m embedder pretrain --config configs/pretrain_smoke.yaml`
3. **Small data sample** (Modal CPU, ~$0.10, a few minutes): `modal run modal_app.py::prepare_data --total-tokens 300000000`. The `tokenized ...` lines print the speed in tok/s.
4. **Benchmark an H100** (~$0.35): `modal run modal_app.py::bench_h100 --config configs/pretrain_80m.yaml`. It trains on the sample to a halfway checkpoint, stops, resumes (check for `resumed from ckpt_... at step 30`) and confirms FlashAttention is used. Then set `total_tokens` in `configs/pretrain_80m.yaml` to `min(8e9, tokens_per_s × 3600 × 20 / 3.95 × 0.9)`.
5. **Tokenize the full corpus** (Modal CPU, ~$1 per hour, 4 h limit): delete the sample first (`modal volume rm -r embedder-vol data`), then `modal run --detach modal_app.py::prepare_data --total-tokens <pretrain total_tokens + 100000000>` (the extra 100M is the validation shard).
6. **Pretrain** (Modal H100, ≤ $20; rerun the same command to resume): `modal run --detach modal_app.py::pretrain --config configs/pretrain_80m.yaml`. Check with `python scripts/mlm_check.py <downloaded hf_final>` (put the mask right after the previous word, e.g. `is<|mask|>`: the tokenizer attaches a word's leading space to the word).
7. **Contrastive training** (Modal L40S, one at a time): our encoder (cap $4) `modal run --detach modal_app.py::contrastive --config configs/contrastive_own.yaml`, then the baselines Ettin-encoder-68m (cap $4) `... --config configs/contrastive_ettin68m.yaml` and DistilRoBERTa-base (cap $3) `... --config configs/contrastive_distilroberta.yaml`. Dry-run any config locally for free first: `python scripts/dryrun_contrastive.py <config>`. (`contrastive_baseline.yaml` is the shared recipe they all extend; its ModernBERT-base run was dropped from v1 as too costly.)
8. **Evaluate** (Modal L4, ~$2.50 for all 21 jobs, about 30 min): `modal run modal_app.py::eval_prefetch` (caches datasets, LongMemEval and reference models on the volume), then `modal run modal_app.py::eval_run --stage own` (our model, as a check), then `modal run modal_app.py::eval_run --stage rest`. `--groups` and `--models` rerun parts. Run `eval_run` without `--detach`: it is the local process that cancels everything if projected spend reaches $29.50. Then `python -m embedder evaluate --config configs/eval_modal.yaml --table` writes `results/README_table.md`. A free alternative is Kaggle with `configs/eval.yaml` (`python -m embedder evaluate ...` and `python -m embedder memory-eval ...`).
9. **Release**: `python -m embedder release --config configs/release.yaml` uploads the models listed under `publish` (only vektor-82m) from their `dirs` to the `hf_namespace` account, with model cards rendered from `results/`. Needs a write token (`hf auth login`).

## Layout

```
src/embedder/   pipeline code (one CLI: python -m embedder <stage> --config <yaml> [--set key=value])
configs/        one YAML per stage
modal_app.py    Modal wrappers: training, evaluation, spend guard
scripts/        run watcher, dry runs and quick sanity checks
results/        evaluation scores per model, the results table and the run cost log
tests/          CPU tests, including the ModernBERT equivalence test and resume-after-kill test
docs/           write-up
```

## License

Code: Apache-2.0 (see [LICENSE](LICENSE)). The trained models are released under the same licence. Datasets and the reference and baseline models keep their own licences.
