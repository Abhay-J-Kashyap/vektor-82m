import sys, torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
p = sys.argv[1]
tok = AutoTokenizer.from_pretrained(p); m = AutoModelForMaskedLM.from_pretrained(p).eval()
print("tokens:", tok.convert_ids_to_tokens(tok("The capital of France is Paris.")["input_ids"]))
for s in ["The capital of France is<M>.", "Water boils at 100 degrees<M>.", "She opened the door and walked into the<M>.",
          "The cat sat on the<M>.", "He was born in London and grew up in<M>.", "Machine learning is a branch of artificial<M>."]:
    s = s.replace("<M>", tok.mask_token); enc = tok(s, return_tensors="pt")
    with torch.no_grad(): lg = m(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits
    i = (enc.input_ids[0] == tok.mask_token_id).nonzero()[0, 0]
    print(repr(s), "->", [tok.decode([t]) for t in lg[0, i].topk(5).indices])
