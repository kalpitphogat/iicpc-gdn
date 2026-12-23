"""Dev tool: accuracy along long decodes, batch-1 path vs batched path on the same sequences (graph replay, as in scoring)."""
import sys, json, torch, torch.nn.functional as F
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
from gdnbench.backbone import SlotBackbone
from gdnbench.slots import baseline_slots
import gdnk_backbone as G
torch.cuda.set_per_process_memory_fraction(0.62)
W = load_weights(model_path(), "cuda", torch.bfloat16); dims = load_dims(); toks = json.load(open("tools/wiki_tokens.json"))
base = SlotBackbone(W, dims, baseline_slots()); m1, mb = G.Backbone(W, dims), G.Backbone(W, dims)
def cmp(lb, l):
    ok = lb.gather(-1, l.argmax(-1)[:, None])[:, 0] == lb.max(-1).values; lp = F.log_softmax(lb.float(), -1)
    return ok.float().mean().item(), (lp.exp() * (lp - F.log_softmax(l.float(), -1))).sum(-1).mean().item()
@torch.no_grad()
def run(name, T, D, B, off, fs):
    x = torch.tensor([toks[off + i * 700: off + i * 700 + T + D] for i in range(B)], device="cuda"); r = {k: [] for k in fs}
    for j in range(D):
        lb = base.prefill(x[:, :T], T + D) if j == 0 else base.decode(x[:, T + j - 1])
        for k, f in fs.items(): r[k].append(cmp(lb, f.prefill(x[:, :T], T + D) if j == 0 else f.decode(x[:, T + j - 1])))
    for k, v in r.items():
        q = len(v) // 4; print(f"LONG {name} {k}: top1 {sum(a for a, _ in v) / len(v):.4f}, by quarter " + " ".join(f"{sum(a for a, _ in v[i * q:(i + 1) * q]) / q:.3f}/{sum(b for _, b in v[i * q:(i + 1) * q]) / q:.1e}" for i in range(4)), flush=True)
run("B=16 T=1 D=257", 1, 257, 16, 0, {"batched": mb}); run("B=16 T=64 D=257", 64, 257, 16, 20000, {"batched": mb})
for s in range(5): run(f"B=1 T=1 D=257 seq{s}", 1, 257, 1, s * 700, {"batch-1 path": m1})
