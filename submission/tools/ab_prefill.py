"""Dev tool: A/B prefill time and logits, conv fused into gdn_prefill vs separate conv kernel."""
import sys, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
import gdnk_backbone as G
W = load_weights(model_path(), "cuda", torch.bfloat16); dims = load_dims()
bb = G.Backbone(W, dims)
g = torch.Generator(device="cuda").manual_seed(0)
for B, T in [(1, 4096), (8, 512)]:
    ids = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
    out = {}
    res = {False: [], True: []}
    for r in range(7):
        for fuse in (False, True):
            G.FUSE_CONV = fuse
            torch.cuda.synchronize(); s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); lo = bb.prefill(ids, T); e.record(); e.synchronize()
            if r > 0: res[fuse].append(s.elapsed_time(e))
            out[fuse] = lo.float()
    med = {k: sorted(v)[len(v) // 2] for k, v in res.items()}
    d = (out[True] - out[False]).abs().max().item()
    print(f"prefill B={B} T={T}: separate {med[False]:.2f} ms  fused {med[True]:.2f} ms  -> {med[False] / med[True]:.3f}x;  max |logit diff| {d:.3e}", flush=True)
