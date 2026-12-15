# Vektor-82M

An English text embedding model built end to end: my own tokenizer, an 82M-parameter ModernBERT-style encoder pretrained from scratch, a contrastive stage that turns it into an embedding model, and a fixed evaluation. Two public encoders of similar size, Ettin-encoder-68m and DistilRoBERTa-base, go through the identical contrastive stage as baselines, so the comparison measures one thing: what a small, briefly pretrained encoder costs.

Everything (data preparation, pretraining, contrastive training of all three encoders, evaluation) ran on **$30 of Modal credit**. The real bill was **$26.58**.

The full story, including what went wrong, is in [docs/writeup.md](docs/writeup.md).

## Results

Twelve English MTEB tasks across six task types, chosen and frozen in code before any model was trained (`src/embedder/eval_tasks.py`). Each cell is the mean main score of that type's tasks; "overall" is the mean of the six type averages. Every model ran with the same code and fp16, at encode batch 256 (halved automatically only where a model ran out of GPU memory: EmbeddingNandi-150M, which sets no input-length limit, ran retrieval at 32 and LongMemEval at 16; batch size changes speed, not embeddings).

| model | Retrieval | STS | Classification | Clustering | PairClassification | Reranking | overall |
|---|---|---|---|---|---|---|---|
| own | 0.23 | 0.80 | 0.65 | 0.44 | 0.91 | 0.55 | 0.60 |
| ettin68m | 0.25 | 0.82 | 0.68 | 0.47 | 0.94 | 0.59 | 0.62 |
| distilroberta | 0.26 | 0.82 | 0.69 | 0.49 | 0.91 | 0.58 | 0.62 |
| own_raw | 0.07 | 0.51 | 0.53 | 0.28 | 0.43 | 0.46 | 0.38 |
| all-MiniLM-L6-v2 | 0.36 | 0.82 | 0.67 | 0.49 | 0.95 | 0.63 | 0.65 |
| bge-small-en-v1.5 | 0.40 | 0.84 | 0.72 | 0.53 | 0.97 | 0.62 | 0.68 |
| EmbeddingNandi-150M | 0.41 | 0.85 | 0.77 | 0.58 | 0.93 | 0.62 | 0.69 |

- **own**: Vektor-82M, this project's model. **own_raw**: the same encoder before contrastive training (mean pooling), as a floor.
- **ettin68m**, **distilroberta**: the baselines, put through exactly the same contrastive stage as ours.
- **all-MiniLM-L6-v2**, **bge-small-en-v1.5**, **EmbeddingNandi-150M**: published embedding models, evaluated as released (their own prompts and length limits). They were trained with different, much larger contrastive recipes, so they are reference points, not like-for-like baselines.

Agent memory on LongMemEval_s (the authors' cleaned release, 470 questions without the abstention ones): for each question, rank the user's 38-62 past chat sessions and find the ones that hold the answer (300 of the 470 questions need more than one session). recall-any@k counts a question as found if at least one answer session is in the top k; recall-all@k needs every answer session in the top k.

| model | recall-any@5 | recall-all@5 | recall-any@10 | recall-all@10 | nDCG@10 |
|---|---|---|---|---|---|
| own | 0.962 | 0.832 | 0.979 | 0.919 | 0.875 |
| ettin68m | 0.964 | 0.855 | 0.981 | 0.934 | 0.896 |
| distilroberta | 0.972 | 0.872 | 0.981 | 0.943 | 0.914 |
| own_raw | 0.053 | 0.040 | 0.143 | 0.074 | 0.048 |
| all-MiniLM-L6-v2 | 0.977 | 0.849 | 0.985 | 0.951 | 0.910 |
| bge-small-en-v1.5 | 0.970 | 0.864 | 0.979 | 0.945 | 0.905 |
| EmbeddingNandi-150M | 0.970 | 0.885 | 0.989 | 0.964 | 0.925 |

Per-task scores are in `results/<model>/mteb_scores.json` and `results/<model>/memory.json`.

## How it works

| Stage | What happens | Where |
|---|---|---|
| Tokenizer | My 32k byte-level BPE from [LLM_from_scratch](https://github.com/Abhay-J-Kashyap/LLM_from_scratch) plus a `<\|mask\|>` token | `src/embedder/tokenizer.py` |
| Encoder | ModernBERT-style encoder written in PyTorch: 16 layers, hidden 576, GeGLU, RoPE, 82.2M params. Weight-compatible with Hugging Face's `ModernBertModel` (checked by an equivalence test), so the release needs no custom code | `model.py`, `convert.py` |
| Pretraining | Masked-language modelling (30%) on 8.0B tokens (FineWeb-Edu, Python code, FineMath, Cosmopedia), warmup-stable-decay schedule, atomic resumable checkpoints, and a budget guard that ends the run before it costs more than $20 | `data.py`, `pretrain.py`, `schedule.py`, `checkpoint.py` |
| Contrastive | sentence-transformers: cached in-batch-negatives loss with hard negatives, batch 512, Matryoshka dims, `query: ` / `passage: ` prompts, ~1M public English pairs (no Stack Exchange data, because three evaluation tasks come from Stack Exchange) | `contrastive.py` |
| Evaluation | The frozen 12-task MTEB subset and LongMemEval, one Modal L4 per (model, task group), all in parallel | `evaluate.py`, `memory_eval.py`, `eval_tasks.py` |
| Release | Model cards rendered from results; uploads to the Hugging Face Hub | `release.py` |
| Safety | A watchdog thread in every paid container stops runs that hang, diverge (NaN loss) or pass a hard dollar cap, and blocks automatic retries after a trip | `watchdog.py`, `modal_app.py` |

## Cost

Real Modal billing (GPU plus container CPU/RAM), read from `modal billing summary` around each step.

| Step | Hardware | Real cost |
|---|---|---|
| Setup, 300M-token data sample, H100 benchmark | CPU, H100 | $0.40 |
| Data preparation (8.1B tokens) | 16 CPUs, 96 min | $1.57 |
| Pretraining (8.0B tokens) | H100, 4.1 h | $18.07 |
| Contrastive training: ours | L40S, 54 min | $1.89 |
| Contrastive training: Ettin-encoder-68m | L40S, 45 min | $1.44 |
| Contrastive training: DistilRoBERTa-base | L40S, 32 min | $1.14 |
| Evaluation (7 models x 3 task groups, plus reruns) | L4s, in parallel | $2.07 |
| **Total** | | **$26.58** of $30 |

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
9. **Release**: fill in `hf_namespace` in `configs/release.yaml`, download the models into its `dirs`, then `python -m embedder release --config configs/release.yaml`.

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
