"""Dev tool: A/B decode-step time, cuBLAS vs skinny Triton GEMM, alternating rounds in one process."""
import sys, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
import gdnk_backbone as G
W = load_weights(model_path(), "cuda", torch.bfloat16); dims = load_dims()
g = torch.Generator(device="cuda").manual_seed(0)
for B, T in [(1, 512), (32, 256)]:
    ids = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
    nxt = torch.randint(1000, 150000, (B,), generator=g, device="cuda")
    bbs = {}
    for mode in ["cublas", "skinny"]:
        G.SKINNY = mode == "skinny"
        bb = G.Backbone(W, dims); bb.prefill(ids, T + 400); bb.decode(nxt); bb.decode(nxt)
        bbs[mode] = bb
    res = {m: [] for m in bbs}
    for r in range(6):
        for m, bb in bbs.items():
            torch.cuda.synchronize(); s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(20): bb.st.graph.replay()
            e.record(); e.synchronize(); res[m].append(s.elapsed_time(e) / 20)
    med = {m: sorted(v)[len(v) // 2] for m, v in res.items()}
    print(f"decode B={B}: cuBLAS {med['cublas']:.3f} ms  skinny {med['skinny']:.3f} ms  -> {med['cublas'] / med['skinny']:.3f}x", flush=True)
    del bbs; torch.cuda.empty_cache()
