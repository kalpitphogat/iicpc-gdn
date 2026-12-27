"""Dev tool: MLP gate/up product fused with silu * up, against the two separate kernels, on one real layer."""
import sys, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
import gdnk_backbone as G, gdnk_quant as Q
W = load_weights(model_path(), "cuda", torch.bfloat16); p = "layers.3.mlp."
w = Q.QWeight(torch.cat([W[p + "gate_proj.weight"], W[p + "up_proj.weight"]]).contiguous())
def tm(f):
    torch.cuda.synchronize(); a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2)); a.record()
    for _ in range(4): f()
    b.record(); b.synchronize(); return a.elapsed_time(b) / 4
for M in (4096, 77):
    x = Q.quantize(torch.randn(M, 1024, device="cuda").bfloat16())
    sep = lambda: Q.quantize(G.silu_mul(Q.matmul(x, w, False)))
    r = sep(); c = {"separate": sep}
    for BM in (32, 64, 128, 256):
        for nw in (2, 4, 8):
            for ns in (2, 3, 4):
                def f(cfg=(BM, nw, ns)): Q.CFG["glu"] = cfg; return Q.glu(x, w)
                try: y = f()
                except Exception as e: print(f"GLU {BM}/{nw}/{ns}: {str(e)[:80]}"); continue
                d = (y.q.int() - r.q.int()).abs()
                if d.max() > 1 or not torch.allclose(y.s, r.s, rtol=1e-2): print(f"GLU WRONG {BM}/{nw}/{ns} max {d.max().item()}")
                c[f"{BM}/{nw}/{ns}"] = f
    t = {k: [] for k in c}
    for _ in range(9):
        for k, f in c.items(): t[k].append(tm(f))
    m = {k: sorted(v)[4] for k, v in t.items()}
    print(f"GLU M={M}: separate {m['separate']:.3f} ms; " + ", ".join(f"{k} {m[k]:.3f} ({m['separate'] / m[k]:.2f}x)" for k in sorted(m, key=m.get)[:6]) + f"; int8 values that differ: {(d > 0).float().mean().item():.1e}", flush=True)
