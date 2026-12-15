import os

import pytest

# Tests never need the Hugging Face Hub; fail fast instead of trying the network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch

from embedder.model import EncoderConfig, EncoderForMLM


def tiny_config() -> EncoderConfig:
    return EncoderConfig(hidden=64, layers=3, heads=2, intermediate=96)


@pytest.fixture(scope="session")
def tiny_hf_dir(tmp_path_factory):
    """A tiny randomly initialised encoder exported as a stock Hugging Face ModernBERT model."""
    from embedder.convert import export_hf

    torch.manual_seed(0)
    out = tmp_path_factory.mktemp("tiny_hf")
    export_hf(EncoderForMLM(tiny_config()), out)
    return out
