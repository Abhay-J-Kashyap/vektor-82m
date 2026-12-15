"""A ModernBERT-style bidirectional encoder, written from scratch in PyTorch.

Parameter names and math deliberately match Hugging Face's `ModernBertForMaskedLM`, so the trained
weights load into stock `transformers` with no custom code (see convert.py and its equivalence test).

Block structure (pre-norm):
    x = x + Attention(attn_norm(x))      # attn_norm is Identity in layer 0 (embeddings are already normed)
    x = x + GeGLU_MLP(mlp_norm(x))
Embeddings: norm(tok_embeddings(ids)). Positions: RoPE on queries and keys. Final LayerNorm at the end.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from embedder.tokenizer import PAD_ID, VOCAB_ROWS


@dataclass
class EncoderConfig:
    vocab_rows: int = VOCAB_ROWS
    hidden: int = 576
    layers: int = 16
    heads: int = 9
    intermediate: int = 1536
    rope_theta: float = 160000.0
    norm_eps: float = 1e-5
    pad_id: int = PAD_ID
    max_len: int = 512
    init_std: float = 0.02

    @classmethod
    def from_dict(cls, d: dict) -> "EncoderConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise KeyError(f"unknown EncoderConfig keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads


def _layer_norm(cfg: EncoderConfig) -> nn.LayerNorm:
    return nn.LayerNorm(cfg.hidden, eps=cfg.norm_eps, bias=False)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=device, dtype=torch.float)
        freqs = pos[:, None] * self.inv_freq.to(device)[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, head_dim]
        return emb.cos(), emb.sin()


def apply_rotary(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q, k: [B, heads, T, head_dim]; rotation computed in fp32 like the reference implementation.
    dtype = q.dtype
    q32, k32 = q.float(), k.float()
    q_out = q32 * cos + rotate_half(q32) * sin
    k_out = k32 * cos + rotate_half(k32) * sin
    return q_out.to(dtype), k_out.to(dtype)


class Embeddings(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.tok_embeddings = nn.Embedding(cfg.vocab_rows, cfg.hidden, padding_idx=cfg.pad_id)
        self.norm = _layer_norm(cfg)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.norm(self.tok_embeddings(input_ids))


class Attention(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        if cfg.hidden % cfg.heads:
            raise ValueError("hidden must be divisible by heads")
        self.heads, self.head_dim = cfg.heads, cfg.head_dim
        self.Wqkv = nn.Linear(cfg.hidden, 3 * cfg.hidden, bias=False)
        self.Wo = nn.Linear(cfg.hidden, cfg.hidden, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                attn_bias: torch.Tensor | None) -> torch.Tensor:
        B, T, _ = x.shape
        qkv = self.Wqkv(x).view(B, T, 3, self.heads, self.head_dim)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))  # each [B, heads, T, head_dim]
        q, k = apply_rotary(q, k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=self.head_dim ** -0.5)
        return self.Wo(out.transpose(1, 2).reshape(B, T, -1))


class GeGLU(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.Wi = nn.Linear(cfg.hidden, 2 * cfg.intermediate, bias=False)
        self.Wo = nn.Linear(cfg.intermediate, cfg.hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp, gate = self.Wi(x).chunk(2, dim=-1)
        return self.Wo(F.gelu(inp) * gate)


class EncoderLayer(nn.Module):
    def __init__(self, cfg: EncoderConfig, idx: int):
        super().__init__()
        self.attn_norm = nn.Identity() if idx == 0 else _layer_norm(cfg)
        self.attn = Attention(cfg)
        self.mlp_norm = _layer_norm(cfg)
        self.mlp = GeGLU(cfg)

    def forward(self, x, cos, sin, attn_bias):
        x = x + self.attn(self.attn_norm(x), cos, sin, attn_bias)
        return x + self.mlp(self.mlp_norm(x))


class Encoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.embeddings = Embeddings(cfg)
        self.layers = nn.ModuleList(EncoderLayer(cfg, i) for i in range(cfg.layers))
        self.final_norm = _layer_norm(cfg)
        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embeddings(input_ids)
        cos, sin = self.rotary(input_ids.shape[1], input_ids.device)
        # With no padding, pass no mask at all: SDPA can then use its FlashAttention kernel.
        # Pretraining passes attention_mask=None (packed sequences have no padding) to skip the check.
        attn_bias = None
        if attention_mask is not None and not bool(attention_mask.all()):
            # Additive key mask: 0 where the key is a real token, -inf where it is padding. [B, 1, 1, T]
            attn_bias = torch.zeros(attention_mask.shape, dtype=x.dtype, device=x.device)
            attn_bias = attn_bias.masked_fill(attention_mask == 0, torch.finfo(x.dtype).min)[:, None, None, :]
        for layer in self.layers:
            x = layer(x, cos, sin, attn_bias)
        return self.final_norm(x)


class MLMHead(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden, cfg.hidden, bias=False)
        self.norm = _layer_norm(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(F.gelu(self.dense(x)))


class MLMOutput(NamedTuple):
    loss: torch.Tensor | None
    logits: torch.Tensor


class EncoderForMLM(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.model = Encoder(cfg)
        self.head = MLMHead(cfg)
        self.decoder = nn.Linear(cfg.hidden, cfg.vocab_rows, bias=True)
        self.decoder.weight = self.model.embeddings.tok_embeddings.weight  # tied
        self._init_weights()

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        out_std = std / math.sqrt(2.0 * self.cfg.layers)

        def trunc(w: torch.Tensor, s: float) -> None:
            nn.init.trunc_normal_(w, mean=0.0, std=s, a=-3 * s, b=3 * s)

        trunc(self.model.embeddings.tok_embeddings.weight, std)
        for layer in self.model.layers:
            trunc(layer.attn.Wqkv.weight, std)
            trunc(layer.attn.Wo.weight, out_std)
            trunc(layer.mlp.Wi.weight, std)
            trunc(layer.mlp.Wo.weight, out_std)
        trunc(self.head.dense.weight, out_std)
        nn.init.zeros_(self.decoder.bias)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
                labels: torch.Tensor | None = None) -> MLMOutput:
        h = self.model(input_ids, attention_mask)
        if labels is None:
            return MLMOutput(None, self.decoder(self.head(h)))
        # Sparse prediction: only run the head and the 32k-wide decoder at masked positions.
        flat_labels = labels.reshape(-1)
        keep = flat_labels != -100
        logits = self.decoder(self.head(h.reshape(-1, h.shape[-1])[keep]))
        loss = F.cross_entropy(logits.float(), flat_labels[keep])
        return MLMOutput(loss, logits)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
