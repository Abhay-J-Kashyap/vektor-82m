import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer import modules as models
from transformers import AutoModel, AutoTokenizer, ModernBertForMaskedLM

from embedder.convert import export_hf, to_hf_config
from embedder.model import EncoderForMLM

from conftest import tiny_config as tiny


def test_strict_load_and_equivalence():
    torch.manual_seed(0)
    ours = EncoderForMLM(tiny()).eval()
    hf = ModernBertForMaskedLM(to_hf_config(tiny()))
    hf.load_state_dict(ours.state_dict(), strict=True)
    hf.eval()
    ids = torch.randint(4, 32000, (2, 16))
    mask = torch.ones_like(ids)
    mask[1, 10:] = 0
    h_ours = ours.model(ids, mask)
    h_hf = hf.model(input_ids=ids, attention_mask=mask).last_hidden_state
    keep = mask.bool()
    assert (h_ours[keep] - h_hf[keep]).abs().max() < 1e-3
    assert (ours(ids, mask).logits[keep] - hf(input_ids=ids, attention_mask=mask).logits[keep]).abs().max() < 1e-3


def test_equivalence_at_full_length():
    torch.manual_seed(1)
    ours = EncoderForMLM(tiny()).eval()
    hf = ModernBertForMaskedLM(to_hf_config(tiny()))
    hf.load_state_dict(ours.state_dict(), strict=True)
    hf.eval()
    ids = torch.randint(4, 32000, (1, 512))
    mask = torch.ones_like(ids)
    diff = ours.model(ids, mask) - hf.model(input_ids=ids, attention_mask=mask).last_hidden_state
    assert diff.abs().max() < 1e-3


def test_export_reloads_with_automodel(tmp_path):
    ours = EncoderForMLM(tiny())
    export_hf(ours, tmp_path)
    m = AutoModel.from_pretrained(tmp_path)
    t = AutoTokenizer.from_pretrained(tmp_path)
    assert m.config.model_type == "modernbert" and t.mask_token_id == 32000


def test_export_loads_in_sentence_transformers(tmp_path):
    export_hf(EncoderForMLM(tiny()), tmp_path)
    st = SentenceTransformer(modules=[models.Transformer(str(tmp_path), max_seq_length=512),
                                      models.Pooling(64, "mean"), models.Normalize()])
    v = st.encode(["hello world"])
    assert v.shape == (1, 64) and abs(np.linalg.norm(v) - 1) < 1e-4
