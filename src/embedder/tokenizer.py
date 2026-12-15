"""The author's 32k byte-level BPE tokenizer (from LLM_from_scratch), extended for an encoder.

Changes from the original: one added special token `<|mask|>` (id 32000) for masked-language
modelling, and a post-processor that wraps every input as `<|endoftext|> text <|endoftext|>`,
which plays the role of BERT's [CLS] ... [SEP].
"""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast


def _asset_path() -> Path:
    for candidate in (Path(__file__).resolve().parents[2] / "assets" / "tokenizer" / "tokenizer.json",
                      Path.cwd() / "assets" / "tokenizer" / "tokenizer.json"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("assets/tokenizer/tokenizer.json not found next to the package or in the working directory")


ASSET_PATH = _asset_path()

EOT, PAD, MASK = "<|endoftext|>", "<|pad|>", "<|mask|>"
EOT_ID = 0
PAD_ID = 1
MASK_ID = 32000
# Embedding / decoder rows: 32,001 tokens padded up to a multiple of 64 for efficient matmuls.
VOCAB_ROWS = 32064
SPECIAL_IDS = frozenset({0, 1, 2, 3, MASK_ID})
MAX_LENGTH = 512


def build_tokenizer(src: Path = ASSET_PATH) -> PreTrainedTokenizerFast:
    raw = Tokenizer.from_file(str(src))
    raw.add_special_tokens([MASK])
    assert raw.token_to_id(MASK) == MASK_ID, "mask token must get id 32000"
    raw.post_processor = TemplateProcessing(
        single=f"{EOT} $A {EOT}",
        pair=f"{EOT} $A {EOT} $B:1 {EOT}:1",
        special_tokens=[(EOT, EOT_ID)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token=PAD,
        mask_token=MASK,
        cls_token=EOT,
        sep_token=EOT,
        bos_token=EOT,
        eos_token=EOT,
        model_max_length=MAX_LENGTH,
    )


def encode_raw(tok: PreTrainedTokenizerFast, text: str) -> list[int]:
    """Token ids with no special tokens added (pretraining data inserts its own separators)."""
    return tok(text, add_special_tokens=False)["input_ids"]


def save_tokenizer(tok: PreTrainedTokenizerFast, out_dir: Path) -> None:
    tok.save_pretrained(str(out_dir))
