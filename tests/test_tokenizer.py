from transformers import AutoTokenizer

from embedder.tokenizer import (
    EOT_ID,
    MASK_ID,
    PAD_ID,
    SPECIAL_IDS,
    VOCAB_ROWS,
    build_tokenizer,
    encode_raw,
    save_tokenizer,
)


def test_special_ids():
    tok = build_tokenizer()
    assert tok.convert_tokens_to_ids("<|mask|>") == MASK_ID == 32000
    assert tok.pad_token_id == PAD_ID == 1 and tok.convert_tokens_to_ids("<|endoftext|>") == EOT_ID == 0
    assert tok.mask_token_id == MASK_ID
    assert SPECIAL_IDS == frozenset({0, 1, 2, 3, 32000})


def test_wraps_with_endoftext():
    ids = build_tokenizer()("hi there")["input_ids"]
    assert ids[0] == EOT_ID and ids[-1] == EOT_ID and len(ids) == 4


def test_encode_raw_has_no_specials():
    assert EOT_ID not in encode_raw(build_tokenizer(), "hi there")


def test_roundtrip_text():
    tok = build_tokenizer()
    s = "def f(x):\n    return x**2  # ok"
    assert tok.decode(encode_raw(tok, s)) == s


def test_save_and_autoload(tmp_path):
    tok = build_tokenizer()
    save_tokenizer(tok, tmp_path)
    auto = AutoTokenizer.from_pretrained(tmp_path)
    assert auto("hello world")["input_ids"] == tok("hello world")["input_ids"]
    assert auto.mask_token_id == 32000 and auto.pad_token_id == 1


def test_vocab_rows_fits():
    assert len(build_tokenizer()) == 32001 and VOCAB_ROWS % 64 == 0 and VOCAB_ROWS >= 32001


def test_truncation_keeps_closing_endoftext():
    ids = build_tokenizer()("word " * 3000, truncation=True, max_length=512)["input_ids"]
    assert len(ids) == 512 and ids[0] == EOT_ID and ids[-1] == EOT_ID
