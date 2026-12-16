# Vektor-82M: building an English embedding model from scratch on $30

## Why

Embedding models power search, retrieval-augmented generation and agent memory. I wanted to understand every stage of making one (tokenizer, encoder pretraining, contrastive training, evaluation), not just fine-tune an existing checkpoint. FrontiersMind's EmbeddingNandi, a small encoder trained into a strong multilingual embedding model, was the inspiration. Version 1 is English only; Hindi comes in version 2.

## The pipeline

**Tokenizer.** My own 32k byte-level BPE (GPT-4 split pattern) from my LLM-from-scratch project, plus one mask token. Every input is wrapped as `<|endoftext|> text <|endoftext|>`, playing the role of BERT's [CLS] and [SEP].

**Encoder.** A ModernBERT-style encoder written in PyTorch: 16 pre-norm layers, hidden size 576, GeGLU feed-forward, RoPE, LayerNorm without biases, 82.2M parameters (63.7M outside the vocabulary table). I kept the parameter names and math identical to Hugging Face's ModernBERT, and a test checks that both produce the same outputs to within 1e-3. That means the released model loads in plain `transformers` without custom code.

**Pretraining.** Masked-language modelling with 30% masking on a FineWeb-Edu-heavy mix. The loss and the 32k-wide output layer run only at masked positions. The run uses a warmup-stable-decay schedule, which matters for a fixed budget: if money runs short, the decay starts early and the run still ends properly instead of being cut off mid-training. A budget guard makes that call: it counts all wall time toward the spend (startup, compilation, evaluation, and what earlier attempts spent), but projects the rest of the run from steady-state step time, so slow first steps never look like a slow run. Its $20 cap counts GPU time only, which is about $22 of real billing once Modal's container CPU and memory are added. Checkpoints are written atomically and the run resumes exactly where it stopped. A test kills a run halfway and checks that the resumed run ends with the same loss as an uninterrupted one.

**Contrastive stage.** sentence-transformers with a cached in-batch-negatives loss (so a batch of 512 fits on one GPU), one hard negative where the data has it, Matryoshka dimensions, and `query: ` / `passage: ` prompts. All three encoders (ours and the two baselines) get exactly the same data and settings, including the learning rate (1e-4); only the model and the spending cap differ. Stack Exchange data is excluded from training because three evaluation tasks come from Stack Exchange.

**Evaluation.** Twelve English MTEB tasks across six task types, chosen and frozen in code before any model was trained, plus an agent-memory test on LongMemEval: given a question about a user, find the past conversation that holds the answer.

**Safety.** Every paid run has two layers of protection. Inside the training loop, a budget guard (pretraining) or cost cap (contrastive) stops and saves cleanly. Outside it, a watchdog thread kills the container if the run stops making progress, its loss goes NaN, or its estimated spend passes a hard cap slightly above the in-loop one, and it leaves a marker that makes Modal's automatic retries refuse to start. For evaluation, the local launcher also tracks the whole workspace's projected spend and cancels everything at $29.50. None of these limits were hit during the real runs.

## What happened

| Step | Hardware | Time | Result |
|---|---|---|---|
| Data sample and H100 benchmark | Modal CPU, H100 | ~15 min | 561k tokens/s; checkpoint resume and FlashAttention verified on the GPU |
| Data preparation | 16 CPUs | 96 min | 8.1B tokens: FineWeb-Edu 84.6%, code 7.2%, FineMath 5.3%, Cosmopedia 2.9%; 100M held out for validation |
| Pretraining | 1 H100 | 4.1 h | 15,258 steps, 8.0B tokens. Validation loss 10.48 → 1.81, masked-token accuracy 63.8% |
| Contrastive: ours | 1 L40S | 54 min | 2,029 steps (1 epoch) |
| Contrastive: Ettin-encoder-68m | 1 L40S | 45 min | same recipe |
| Contrastive: DistilRoBERTa-base | 1 L40S | 32 min | same recipe |
| Evaluation | 21 × L4, in parallel | ~30 min | 7 models × 3 task groups |

## Results

By task type (each cell is the mean main score of that type's tasks; "overall" is the mean of the six type averages):

| model | Retrieval | STS | Classification | Clustering | PairClassification | Reranking | overall |
|---|---|---|---|---|---|---|---|
| **vektor-82m (ours)** | 0.228 | 0.796 | 0.648 | 0.442 | 0.905 | 0.553 | **0.595** |
| Ettin-encoder-68m + same contrastive stage | 0.248 | 0.824 | 0.685 | 0.468 | 0.938 | 0.586 | 0.625 |
| DistilRoBERTa-base + same contrastive stage | 0.260 | 0.816 | 0.686 | 0.486 | 0.914 | 0.577 | 0.623 |
| vektor-82m before contrastive training (floor) | 0.068 | 0.512 | 0.533 | 0.283 | 0.427 | 0.456 | 0.380 |
| all-MiniLM-L6-v2 (reference) | 0.362 | 0.817 | 0.670 | 0.488 | 0.946 | 0.635 | 0.653 |
| bge-small-en-v1.5 (reference) | 0.404 | 0.842 | 0.721 | 0.526 | 0.967 | 0.618 | 0.680 |
| EmbeddingNandi-150M (reference) | 0.413 | 0.845 | 0.774 | 0.580 | 0.931 | 0.622 | 0.694 |

Per task (columns: **ours** = vektor-82m; **Ettin** and **DistilR.** = the baselines after our contrastive stage; **floor** = vektor-82m before contrastive training; then the three references):

| task | ours | Ettin | DistilR. | floor | MiniLM-L6 | bge-small | Nandi-150M |
|---|---|---|---|---|---|---|---|
| ArguAna | 0.388 | 0.379 | 0.437 | 0.190 | 0.502 | 0.604 | 0.595 |
| SCIDOCS | 0.098 | 0.110 | 0.106 | 0.004 | 0.217 | 0.205 | 0.172 |
| FiQA2018 | 0.198 | 0.256 | 0.239 | 0.010 | 0.369 | 0.403 | 0.470 |
| STSBenchmark | 0.793 | 0.839 | 0.815 | 0.405 | 0.820 | 0.859 | 0.869 |
| SICK-R | 0.772 | 0.787 | 0.787 | 0.551 | 0.776 | 0.794 | 0.793 |
| STS15 | 0.823 | 0.845 | 0.848 | 0.581 | 0.854 | 0.873 | 0.874 |
| Banking77Classification | 0.704 | 0.746 | 0.745 | 0.563 | 0.800 | 0.817 | 0.806 |
| TweetSentimentExtractionClassification | 0.591 | 0.624 | 0.627 | 0.502 | 0.541 | 0.625 | 0.743 |
| TwentyNewsgroupsClustering.v2 | 0.318 | 0.363 | 0.403 | 0.133 | 0.456 | 0.481 | 0.471 |
| StackExchangeClustering.v2 | 0.566 | 0.572 | 0.570 | 0.434 | 0.520 | 0.570 | 0.689 |
| SprintDuplicateQuestions | 0.905 | 0.938 | 0.914 | 0.427 | 0.946 | 0.967 | 0.931 |
| AskUbuntuDupQuestions | 0.553 | 0.586 | 0.577 | 0.456 | 0.635 | 0.618 | 0.622 |

Agent memory (LongMemEval_s, cleaned release, 470 questions, 300 of which need more than one session; recall-any@k: at least one answer session in the top k; recall-all@k: every answer session in the top k):

| model | recall-any@5 | recall-all@5 | recall-any@10 | recall-all@10 | nDCG@10 |
|---|---|---|---|---|---|
| **vektor-82m (ours)** | 0.962 | **0.832** | 0.979 | 0.919 | 0.875 |
| Ettin-encoder-68m + same contrastive stage | 0.964 | 0.855 | 0.981 | 0.934 | 0.896 |
| DistilRoBERTa-base + same contrastive stage | 0.972 | 0.872 | 0.981 | 0.943 | 0.914 |
| vektor-82m before contrastive training (floor) | 0.053 | 0.040 | 0.143 | 0.074 | 0.048 |
| all-MiniLM-L6-v2 (reference) | 0.977 | 0.849 | 0.985 | 0.951 | 0.910 |
| bge-small-en-v1.5 (reference) | 0.970 | 0.864 | 0.979 | 0.945 | 0.905 |
| EmbeddingNandi-150M (reference) | 0.970 | 0.885 | 0.989 | 0.964 | 0.925 |

What the numbers say, and no more:

- **The contrastive stage does most of the work.** The same encoder goes from 0.380 overall before contrastive training to 0.595 after it, and on LongMemEval from 0.040 to 0.832 recall-all@5.
- **Against the two baselines, which went through exactly the same contrastive stage, our encoder is about 0.03 behind overall** (0.595 vs 0.625 and 0.623). The gap is largest on retrieval (0.228 vs 0.248 and 0.260) and reranking (0.553 vs 0.586 and 0.577). Pair classification and reranking are single-task types, so they count as much in "overall" as the three-task types; the plain mean over all 12 tasks tells the same story (0.559 vs 0.587 and 0.589).
- **Where it holds its own:** it is ahead of Ettin-encoder-68m on ArguAna (0.388 vs 0.379), within 0.01 of DistilRoBERTa on pair classification (0.905 vs 0.914), and ahead of the reference all-MiniLM-L6-v2 on TweetSentiment (0.591 vs 0.541) and StackExchange clustering (0.566 vs 0.520).
- **Scale of the baselines:** Ettin-encoder-68m was pretrained by its authors on about 2T tokens, roughly 250 times our 8.0B; DistilRoBERTa-base was distilled from RoBERTa-base, a larger model trained for much longer. The baselines also differ from ours in data and architecture, so the gap is not a pure measure of token count.
- **On agent memory the ranking is the same**: recall-all@5 is 0.832 for ours, 0.855 for Ettin-encoder-68m and 0.872 for DistilRoBERTa.
- **The published reference models score 0.653–0.694 overall.** They differ from ours in pretraining *and* in much larger contrastive training, so the gap to them cannot be attributed to either alone.
- **Limits of these numbers:** one training run per model (no repeated seeds) and 12 tasks rather than full MTEB; differences of about 0.01 could plausibly change with a different seed.

Two checks that the evaluation itself is sound: all-MiniLM-L6-v2's retrieval scores reproduce its published MTEB numbers to within 0.001 (ArguAna 0.502, SCIDOCS 0.217, FiQA2018 0.369), and rerunning our model's STS/pair group gave identical scores.

## Cost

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

The in-run trackers count GPU time only; real billing was about 11% higher on the H100 ($18.07 billed against $16.22 tracked) because Modal also bills the container's CPU and memory. Data preparation and evaluation are included in the total.

## What went wrong

In the order it happened:

- **The data mix came out code-heavy.** The source weights were document-sampling probabilities set to the target token shares (85/7/5/3%). A 20M-token check showed code at 16.5% of tokens instead of 7%, and FineWeb-Edu at 75.6% instead of 85%, because code files are much longer than web pages. Rescaling each weight by target share divided by tokens per document (to 0.890/0.028/0.039/0.043) fixed it: the full 8.1B-token run came out at 84.6/7.2/5.3/2.9%.
- **The pretraining smoke test was too short to answer its own question.** The free Kaggle run stopped after 95 steps at a validation loss of 6.89 (13.5% masked-token accuracy), right at the early loss plateau around 7. It proved the pipeline ran end to end and the export loaded, but not that the model would learn past the plateau. That only showed 250 steps into the real H100 run (validation loss 4.95).
- **Two GPUs broke the contrastive loss.** On a Kaggle machine with two T4s, the Hugging Face Trainer wrapped the model in DataParallel, and the cached in-batch-negatives loss crashed in its gather step (`TypeError: 'int' object is not iterable`). The fix was to expose one GPU; Modal runs use a single GPU anyway.
- **The tokenizer's digit rule differs between regex engines.** The GPT-4 split pattern's `\p{N}{1,3}+` cuts numbers into chunks of at most three digits in Python's `regex` module, but Hugging Face tokenizers use the Oniguruma engine, which keeps a whole number as one pre-token. It is harmless for v1 and left as is, but numbers are tokenized differently from what the pattern suggests.
- **The first launch failed before anything ran.** The `modal` command belonged to a different Python installation than the one the package was installed into, so Modal could not find the code to upload. Installing the package into that environment fixed it; nothing was billed.
- **The planned baseline did not fit the budget.** ModernBERT-base (149M parameters) would have cost about $3–4 of the remaining money, so it was replaced by two encoders closer to our size, Ettin-encoder-68m (68M) and DistilRoBERTa-base (82M).
- **Two Windows-only text-encoding bugs.** The model-card template and the LongMemEval file were read with Windows' default encoding, which garbles or rejects non-ASCII characters. Both now read UTF-8 explicitly, with tests.
- **Fill-mask demos need care with spaces.** The tokenizer attaches a word's leading space to the word, so `The capital of France is <mask>.` asks for a token that follows a bare space (the model answers with digits), while `is<mask>.` gives "Paris" among the top five.
- **One reference model ran out of GPU memory.** EmbeddingNandi-150M sets no maximum input length, so long documents went in whole and a batch of 256 did not fit on an L4. Evaluation now retries a group at half the batch size on out-of-memory errors, the same rule for every model; batch size changes speed, not embeddings. For EmbeddingNandi-150M that meant batch 32 for retrieval and 16 for LongMemEval; every other model ran at 256. It also ships custom model code, so the memory test reuses the copy MTEB loads rather than loading it a second way.
- **A misleading "overall" score.** The first results table averaged a model's available task types even when some were missing, which made a partial row look comparable. Rows missing a task type now show no overall score.
- **An ambiguous memory metric.** The first memory metric counted a question as found if any one of its answer sessions was retrieved. It is now reported next to the stricter recall-all, which needs every answer session, so the headline number does not overstate the model.
- **The encoder before contrastive training is useless for retrieval.** On LongMemEval it scores below chance (recall-any@5 0.053, where a random ranking would give 0.189). The likely reason (not measured here) is that mean-pooled vectors from a masked-language model mostly reflect surface features such as length and format rather than meaning, which is what the contrastive stage fixes.

## Next: version 2

A bilingual English–Hindi tokenizer, fresh pretraining with a cleaned Hindi share, Hindi contrastive pairs and evaluation, with NandiBERT as the multilingual baseline.
