"""Dev tool (not part of the submission): grouped prefill must equal ungrouped prefill."""
import sys, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
from gdnbench.backbone import SlotBackbone
from gdnbench.slots import baseline_slots
import gdnk_backbone as G
W = load_weights(model_path(), "cuda", torch.bfloat16); dims = load_dims()
bb = G.Backbone(W, dims)
torch.manual_seed(0)
for B, T in [(8, 512), (6, 300)]:
    ids = torch.randint(1000, 150000, (B, T + 4), device="cuda")
    res = {}
    for name, lim in [("ungrouped", 10**9), ("grouped", 2 * T)]:
        G.PREFILL_TOKENS = lim
        outs = [bb.prefill(ids[:, :T], T + 4).float()]
        for j in range(3):
            outs.append(bb.decode(ids[:, T + j]).float())
        res[name] = outs
        bb.st = None
    d = max((a - b).abs().max().item() for a, b in zip(res["ungrouped"], res["grouped"]))
    same = all(torch.equal(a.argmax(-1), b.argmax(-1)) for a, b in zip(res["ungrouped"], res["grouped"]))
    print(f"B={B} T={T}: max |logit diff| grouped vs ungrouped = {d:.3e}, same argmax: {same}", flush=True)
G.PREFILL_TOKENS = 16384
# the 64x1024 case: margin of the mismatching positions
import json, os, gdnbench
toks = json.load(open(os.path.join(os.path.dirname(gdnbench.__file__), "..", "data", "eval_tokens.json")))["token_ids"]
B, T = 64, 1024
seq = torch.tensor([[toks[(i * 131 + t) % len(toks)] for t in range(T + 3)] for i in range(B)], device="cuda")
lm = [bb.prefill(seq[:, :T], T + 3).float()] + [bb.decode(seq[:, T + j]).float() for j in range(2)]
lm = [x[[0, 63]] for x in lm]; bb.st = None; torch.cuda.empty_cache()
base = SlotBackbone(W, dims, baseline_slots())
for k, r in enumerate([0, 63]):
    lb = [base.prefill(seq[r:r + 1, :T], T + 3).float()] + [base.decode(seq[r:r + 1, T + j]).float() for j in range(2)]
    for p, (a, m) in enumerate(zip(lb, lm)):
        mine = m[k].argmax().item(); top = a[0].max().item()
        print(f"row {r} pos {p}: base top {top:.3f}, base logit at my argmax {a[0, mine].item():.3f}, gap {top - a[0, mine].item():.3f} -> {'ok' if a[0, mine].item() == top else 'MISMATCH'}", flush=True)
    base.cache = None
