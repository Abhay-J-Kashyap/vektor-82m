"""Pretraining data: stream a weighted mixture of Hub datasets, tokenize to uint16 shards, pack, mask."""

from __future__ import annotations

import bisect
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np
import torch

from embedder import watchdog
from embedder.tokenizer import EOT_ID, MASK_ID, SPECIAL_IDS

FIRST_ORDINARY_ID = 4  # ids 0-3 are special tokens
ORDINARY_END = MASK_ID  # random replacements are drawn from [4, 32000)


@dataclass
class SourceSpec:
    name: str
    hf_path: str
    hf_config: str | None
    split: str
    text_field: str
    weight: float


def _load_hub(spec: SourceSpec):
    from datasets import load_dataset

    return load_dataset(spec.hf_path, spec.hf_config, split=spec.split, streaming=True)


def stream_mixture(sources: list[SourceSpec], seed: int,
                   loader: Callable[[SourceSpec], object] | None = None) -> Iterator[tuple[str, str]]:
    """Yield (source_name, text), sampling sources by weight (document-level probabilities)."""
    from datasets import interleave_datasets

    loader = loader or _load_hub
    streams = []
    for s in sources:
        ds = loader(s)
        ds = ds.map(lambda row, s=s: {"source": s.name, "text": row[s.text_field]},
                    remove_columns=list(ds.column_names) if ds.column_names else None)
        streams.append(ds)
    total = sum(s.weight for s in sources)
    mixed = interleave_datasets(streams, probabilities=[s.weight / total for s in sources],
                                seed=seed, stopping_strategy="first_exhausted")
    for row in mixed:
        yield row["source"], row["text"]


def write_shards(docs: Iterable[tuple[str, str]], tok, out_dir: Path, shard_tokens: int,
                 total_tokens: int, batch_docs: int = 1000, log_every: int = 0) -> dict:
    """Tokenize docs into `doc EOT doc EOT ...` uint16 shards; the last shard is held out as val_00000.bin."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_source: dict[str, int] = {}
    buf: list[int] = []
    written = 0
    paths: list[Path] = []

    def flush(tokens: list[int]) -> None:
        p = out_dir / f"shard_{len(paths):05d}.bin"
        np.asarray(tokens, dtype=np.uint16).tofile(p)
        paths.append(p)

    next_log = log_every
    t0 = time.monotonic()

    def consume(batch: list[tuple[str, str]]) -> bool:
        nonlocal buf, written, next_log
        watchdog.beat()
        enc = tok([t for _, t in batch], add_special_tokens=False)["input_ids"]
        for (name, _), ids in zip(batch, enc):
            ids = ids + [EOT_ID]
            room = total_tokens - written
            ids = ids[:room]
            by_source[name] = by_source.get(name, 0) + len(ids)
            buf.extend(ids)
            written += len(ids)
            while len(buf) >= shard_tokens:
                flush(buf[:shard_tokens])
                buf = buf[shard_tokens:]
            if written >= total_tokens:
                return True
        if log_every and written >= next_log:
            secs = max(time.monotonic() - t0, 1e-9)
            rate = written / secs
            eta_h = (total_tokens - written) / max(rate, 1e-9) / 3600
            print(f"tokenized {written:,} / {total_tokens:,} | {secs / 60:.1f} min | {rate:,.0f} tok/s | "
                  f"eta {eta_h:.2f} h", flush=True)
            next_log += log_every
        return False

    batch: list[tuple[str, str]] = []
    done = False
    for name, text in docs:
        if not text or not text.strip():
            continue
        batch.append((name, text))
        if len(batch) >= batch_docs:
            done = consume(batch)
            batch = []
            if done:
                break
    if batch and not done:
        consume(batch)
    if buf:
        flush(buf)

    if paths:
        val = out_dir / "val_00000.bin"
        paths[-1].rename(val)
        paths[-1] = val
    report = {"total_tokens": written, "tokens_by_source": by_source, "shards": [p.name for p in paths]}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


class PackedShards:
    """Contiguous `seq_len` windows over the concatenation of shards; resumable from `position`."""

    def __init__(self, paths: list[Path], seq_len: int, position: int = 0):
        self.seq_len = seq_len
        self.position = position
        self._arrays = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
        self._starts = [0]
        for a in self._arrays:
            self._starts.append(self._starts[-1] + len(a))
        self.total_tokens = self._starts[-1]
        self.num_windows = self.total_tokens // seq_len

    def _slice(self, start: int, end: int) -> np.ndarray:
        parts = []
        while start < end:
            i = bisect.bisect_right(self._starts, start) - 1
            local = start - self._starts[i]
            take = min(end - start, len(self._arrays[i]) - local)
            parts.append(self._arrays[i][local:local + take])
            start += take
        return np.concatenate(parts) if len(parts) > 1 else np.asarray(parts[0])

    def __iter__(self) -> "PackedShards":
        return self

    def __next__(self) -> torch.Tensor:
        if self.position >= self.num_windows:
            raise StopIteration
        start = self.position * self.seq_len
        window = self._slice(start, start + self.seq_len).astype(np.int64)
        self.position += 1
        return torch.from_numpy(window)


_SPECIAL_TENSOR = torch.tensor(sorted(SPECIAL_IDS))


def mask_tokens(ids: torch.Tensor, generator: torch.Generator, rate: float = 0.3) -> tuple[torch.Tensor, torch.Tensor]:
    """BERT-style masking: pick `rate` of non-special positions; 80% -> <|mask|>, 10% -> random, 10% unchanged."""
    special = torch.isin(ids, _SPECIAL_TENSOR.to(ids.device))
    probs = torch.rand(ids.shape, generator=generator, device="cpu").to(ids.device)
    selected = (probs < rate) & ~special
    labels = torch.where(selected, ids, torch.full_like(ids, -100))

    action = torch.rand(ids.shape, generator=generator, device="cpu").to(ids.device)
    to_mask = selected & (action < 0.8)
    to_random = selected & (action >= 0.8) & (action < 0.9)
    random_ids = torch.randint(FIRST_ORDINARY_ID, ORDINARY_END, ids.shape, generator=generator).to(ids.device)

    inputs = ids.clone()
    inputs[to_mask] = MASK_ID
    inputs[to_random] = random_ids[to_random]
    return inputs, labels


def sources_from_config(cfg: dict) -> list[SourceSpec]:
    return [SourceSpec(**s) for s in cfg["sources"]]


def prepare_data(cfg: dict) -> dict:
    from embedder.tokenizer import build_tokenizer

    if int(cfg["total_tokens"]) < 2 * int(cfg["shard_tokens"]):
        raise ValueError(
            f"total_tokens ({int(cfg['total_tokens']):,}) must be at least 2 x shard_tokens "
            f"({int(cfg['shard_tokens']):,}): the last shard is held out for validation. "
            "Lower shard_tokens, e.g. --set shard_tokens=10000000.")
    report = write_shards(
        stream_mixture(sources_from_config(cfg), seed=cfg["seed"]),
        build_tokenizer(),
        Path(cfg["out_dir"]),
        shard_tokens=int(cfg["shard_tokens"]),
        total_tokens=int(cfg["total_tokens"]),
        log_every=int(cfg.get("log_every", 100_000_000)),
    )
    total = report["total_tokens"]
    shares = {k: round(v / max(total, 1), 4) for k, v in report["tokens_by_source"].items()}
    print(json.dumps({"total_tokens": total, "token_shares": shares}, indent=2))
    return report
