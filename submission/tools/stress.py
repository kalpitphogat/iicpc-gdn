"""Dev tool (not part of the submission): the backbone at the size limits (B 1-64, T 1-4096, 256 decode steps)."""
import sys, json, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
from gdnbench.backbone import SlotBackbone
from gdnbench.slots import baseline_slots
from gdnk_backbone import Backbone
torch.manual_seed(0)
W = load_weights(model_path(), "cuda", torch.bfloat16); dims = load_dims()
base = SlotBackbone(W, dims, baseline_slots()); mine = Backbone(W, dims)
import os, gdnbench; toks = json.load(open(os.path.join(os.path.dirname(gdnbench.__file__), "..", "data", "eval_tokens.json")))
toks = toks["token_ids"]
real = lambda B, T: torch.tensor([[toks[(i * 131 + t) % len(toks)] for t in range(T)] for i in range(B)], device="cuda")

def agree(lb, lm):
    m = lm.argmax(-1)
    return (lb.gather(-1, m[:, None])[:, 0] == lb.max(-1).values).float()

def case(B, T, D, check_rows):
    torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
    seq = real(B, T + D)
    lm = [mine.prefill(seq[:, :T], T + D)]
    for j in range(D - 1):
        lm.append(mine.decode(seq[:, T + j]))
    peak = torch.cuda.max_memory_allocated() / 2**30
    ok = all(bool(torch.isfinite(x.float()).all()) for x in lm)
    ags = []
    for r in check_rows:                                   # base model on single rows (it cannot hold the full batch)
        lb = [base.prefill(seq[r:r + 1, :T], T + D)]
        for j in range(D - 1):
            lb.append(base.decode(seq[r:r + 1, T + j]))
        ags += [agree(a.float(), b[r:r + 1].float()) for a, b in zip(lb, lm)]
        base.cache = None
    a = torch.cat(ags).mean().item() if ags else float("nan")
    print(f"B={B:2d} T={T:4d} decode={D-1:3d}: finite={ok} top1(rows {check_rows})={a:.4f} over {len(ags)} positions, peak {peak:.2f} GiB", flush=True)

import sys as _s
which = _s.argv[1] if len(_s.argv) > 1 else "small"
if which in ("small", "all", "a"):
    case(1, 1, 257, [0]); case(3, 63, 5, [0, 2]); case(3, 64, 5, [1]); case(3, 65, 5, [2]); case(64, 1, 4, [0, 63])
    case(64, 1024, 3, [0, 63]); case(32, 2048, 3, [5])
if which in ("big", "all", "b"):
    case(64, 4096, 3, [0, 37, 63])
