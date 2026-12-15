import torch
import torch.nn.functional as F

from embedder.model import Encoder, EncoderConfig, EncoderForMLM, count_params


def tiny():
    return EncoderConfig(hidden=64, layers=2, heads=2, intermediate=96)  # full 32,064-row vocab, ~2M params


def test_param_count_full_size():
    assert 79e6 < count_params(Encoder(EncoderConfig())) < 85e6


def test_layer0_has_no_attn_norm():
    keys = EncoderForMLM(tiny()).state_dict().keys()
    assert "model.layers.0.attn_norm.weight" not in keys and "model.layers.1.attn_norm.weight" in keys


def test_padding_invariance():
    m = Encoder(tiny()).eval()
    ids = torch.randint(4, 32000, (1, 10))
    a = m(ids, torch.ones_like(ids))
    ids2 = torch.cat([ids, torch.full((1, 5), 1)], 1)
    mask2 = torch.cat([torch.ones(1, 10), torch.zeros(1, 5)], 1).long()
    assert torch.allclose(a, m(ids2, mask2)[:, :10], atol=1e-5)


def test_sparse_loss_equals_dense():
    m = EncoderForMLM(tiny()).eval()
    ids = torch.randint(4, 32000, (2, 12))
    labels = torch.full_like(ids, -100)
    labels[:, [1, 5, 7]] = ids[:, [1, 5, 7]]
    out = m(ids, torch.ones_like(ids), labels)
    dense = m(ids, torch.ones_like(ids)).logits
    ref = F.cross_entropy(dense.view(-1, 32064), labels.view(-1), ignore_index=-100)
    assert out.logits.shape == (6, 32064) and torch.allclose(out.loss, ref, atol=1e-5)


def test_decoder_tied():
    m = EncoderForMLM(tiny())
    assert m.decoder.weight.data_ptr() == m.model.embeddings.tok_embeddings.weight.data_ptr()


def test_config_from_dict_ignores_nothing_silently():
    cfg = EncoderConfig.from_dict({"hidden": 64, "layers": 2, "heads": 2, "intermediate": 96})
    assert cfg.hidden == 64 and cfg.vocab_rows == 32064


def test_no_attention_mask_passed_when_nothing_is_padded(monkeypatch):
    import embedder.model as model_mod

    seen = []
    real = model_mod.F.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, **kw):
        seen.append(attn_mask)
        return real(q, k, v, attn_mask=attn_mask, **kw)

    monkeypatch.setattr(model_mod.F, "scaled_dot_product_attention", spy)
    m = Encoder(tiny()).eval()
    ids = torch.randint(4, 32000, (2, 8))
    m(ids, torch.ones_like(ids))
    assert seen and all(a is None for a in seen)  # lets SDPA pick the FlashAttention kernel
    seen.clear()
    mask = torch.ones_like(ids)
    mask[1, 5:] = 0
    m(ids, mask)
    assert all(a is not None for a in seen)
