"""Export our encoder as a stock Hugging Face `ModernBertForMaskedLM` (no custom code needed to load it)."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import ModernBertConfig, ModernBertForMaskedLM

from embedder.model import EncoderConfig, EncoderForMLM
from embedder.tokenizer import EOT_ID, PAD_ID, build_tokenizer, save_tokenizer


def to_hf_config(cfg: EncoderConfig) -> ModernBertConfig:
    return ModernBertConfig(
        vocab_size=cfg.vocab_rows,
        hidden_size=cfg.hidden,
        intermediate_size=cfg.intermediate,
        num_hidden_layers=cfg.layers,
        num_attention_heads=cfg.heads,
        layer_types=["full_attention"] * cfg.layers,
        rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": cfg.rope_theta}},
        max_position_embeddings=cfg.max_len,
        hidden_activation="gelu",
        classifier_activation="gelu",
        norm_eps=cfg.norm_eps,
        norm_bias=False,
        attention_bias=False,
        mlp_bias=False,
        decoder_bias=True,
        tie_word_embeddings=True,
        initializer_range=cfg.init_std,
        pad_token_id=PAD_ID,
        bos_token_id=EOT_ID,
        eos_token_id=EOT_ID,
        cls_token_id=EOT_ID,
        sep_token_id=EOT_ID,
        embedding_dropout=0.0,
        attention_dropout=0.0,
        mlp_dropout=0.0,
    )


def export_hf(model: EncoderForMLM, out_dir: Path) -> None:
    """Copy weights into `ModernBertForMaskedLM` (strict: every key must match) and save it with the tokenizer."""
    out_dir = Path(out_dir)
    hf = ModernBertForMaskedLM(to_hf_config(model.cfg))
    state = {k: v.detach().to(torch.float32).cpu() for k, v in model.state_dict().items()}
    hf.load_state_dict(state, strict=True)
    hf.save_pretrained(str(out_dir))
    save_tokenizer(build_tokenizer(), out_dir)


def load_checkpoint_model(path: Path) -> EncoderForMLM:
    """Rebuild an EncoderForMLM from a pretraining checkpoint file written by checkpoint.save_checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = EncoderForMLM(EncoderConfig.from_dict(ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model
