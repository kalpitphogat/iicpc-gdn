"""Dev tool: measure the countable claims made in the PDFs and slides."""
import sys, os, json, torch, gdnbench
sys.path.insert(0, ".")
from torch.profiler import profile, ProfilerActivity
from gdnbench import reference as R
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
from gdnbench.backbone import SlotBackbone
from gdnbench.slots import baseline_slots
import gdnk_kernels as K, gdnk_backbone as G
dev = "cuda"; torch.manual_seed(0)
def kernels(fn):
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn(); torch.cuda.synchronize()
    ev = [e for e in p.key_averages() if e.device_time_total > 0 and not e.key.lower().startswith(("memcpy", "memset", "cuda", "gpu_mem"))]
    return sum(e.count for e in ev), {e.key: (e.count, e.device_time_total / 1000) for e in ev}
B, T = 1, 4096
r = lambda *s: torch.randn(*s, device=dev, dtype=torch.bfloat16)
q, a, b, w = r(B, T, K.C), r(B, T, 16), r(B, T, 16), r(K.C, 4); A, dt = torch.rand(16, device=dev), torch.rand(16, device=dev)
st, S = r(B, K.C, 4), torch.zeros(B, 16, 128, 128, device=dev); x, z, nw = r(4096, 128), r(4096, 128), torch.rand(128, device=dev)
for name, args in dict(conv1d_prefill=(q, w), conv1d_decode=(q[:, 0].contiguous(), st, w), gdn_prefill=(q, a, b, A, dt),
                       gdn_decode=(q[:, 0].contiguous(), a[:, 0].contiguous(), b[:, 0].contiguous(), A, dt, S), gated_rmsnorm=(x, z, nw, 1e-6)).items():
    n0, _ = kernels(lambda: getattr(R, name)(*args)); n1, d = kernels(lambda: getattr(K, name)(*args))
    print(f"KERNELS {name}: baseline {n0}, ours {n1}", {k: round(v[1], 3) for k, v in d.items()} if name == "gdn_prefill" else "", flush=True)
W = load_weights(model_path(), dev, torch.bfloat16); dims = load_dims()
toks = json.load(open(os.path.join(os.path.dirname(gdnbench.__file__), "..", "data", "eval_tokens.json")))["token_ids"]
ids = torch.tensor([toks[:1024]], device=dev)
base, mine = SlotBackbone(W, dims, baseline_slots()), G.Backbone(W, dims)
with torch.no_grad():
    base.prefill(ids, 1100); mine.prefill(ids, 1100); nx = ids[:, 0]; mine.decode(nx)
    print("KERNELS decode step: baseline", kernels(lambda: base.decode(nx))[0], " ours", kernels(lambda: mine.st.graphs[False][0].replay())[0], flush=True)
    n, d = kernels(lambda: mine.prefill(ids.repeat(1, 4), 4096)); tot = sum(v[1] for v in d.values())
    print(f"PREFILL 1x4096 {tot:.1f} ms: gemm {100 * sum(v[1] for k, v in d.items() if 'gemm' in k.lower()) / tot:.0f}%  gdn_prefill {100 * sum(v[1] for k, v in d.items() if '_gdn_chunk' in k) / tot:.0f}%", flush=True)
    names = {id(L[k]): k for L in mine.layers for k in ("proj", "gu", "down", "out", "o") if k in L}; names[id(mine.head)] = "head"
    seen, orig, oo = {}, G.mm, K._gdn_out_cublas
    def mm(x, W_):
        y = orig(x, W_); k = names[id(W_)]; o = seen.get(k, (0, 0))
        seen[k] = (max(o[0], x.abs().max().item()), max(o[1], y.abs().max().item())); return y
    def out(qd, at, hst, vn, *rest):
        o = seen.get("gdn stage3", (0, 0)); seen["gdn stage3"] = (max(o[0], hst.abs().max().item()), max(o[1], vn.abs().max().item())); return oo(qd, at, hst, vn, *rest)
    G.mm, K._gdn_out_cublas, K.OUT_MODE = mm, out, "cublas"
    mine.prefill(ids, 1100)
    print("RANGE (max |input|, max |output|; stage3 = state, v'):", {k: (round(v[0], 1), round(v[1], 1)) for k, v in seen.items()}, " fp16 max 65504", flush=True)
