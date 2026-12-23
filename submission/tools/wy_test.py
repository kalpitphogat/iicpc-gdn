"""Dev tool: new two-kernel gdn_prefill vs the current one: error against the reference and interleaved time."""
import sys, itertools, torch, triton.language as tl
sys.path.insert(0, ".")
import gdnk_kernels as K, gdnk_prefill as P
from gdnbench import reference as R
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.6); torch.manual_seed(0)
def tm(f):
    torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); f(); b.record(); b.synchronize(); return a.elapsed_time(b)
def data(B, T):
    r = lambda c: torch.randn(B, T, c, device=dev).bfloat16()
    return r(K.C), r(16), r(16), torch.rand(16, device=dev), torch.rand(16, device=dev)
e = lambda x, y: f"{((x.float() - y.float()).norm() / y.float().norm()).item():.1e}"
for B, T in [(1, 1), (2, 37), (1, 64), (3, 1000)]:
    q, a, b, A, dt = data(B, T); ro, rs = R.gdn_prefill(q, a, b, A, dt); S = torch.empty(B, 16, 128, 128, device=dev)
    for BT in (16, 32):
        o = P.gdn_prefill_wy(q, a, b, 16, A, dt, S, cfg=dict(BT=BT)); print(f"WY err B={B} T={T} BT={BT}: o {e(o, ro)} S {e(S, rs)}", flush=True)
cfgs = [dict(BT=bt, BV=bv, pw=pw, sw=sw, ss=ss) for bt, bv, pw, sw, ss in
        [(32, 32, 2, 4, 3), (32, 32, 1, 4, 3), (32, 32, 2, 2, 3), (32, 32, 2, 8, 3), (32, 32, 2, 4, 4), (32, 64, 2, 4, 3), (32, 64, 2, 8, 3), (32, 64, 2, 4, 2),
         (16, 32, 2, 4, 3), (16, 32, 1, 2, 3), (16, 64, 2, 4, 3), (16, 16, 1, 2, 4), (64, 32, 2, 4, 3), (64, 64, 2, 8, 2)]]
if "t4" in sys.argv: cfgs = [dict(BT=bt, BV=bv, pw=pw, sw=sw, ss=ss) for bt, bv, pw, sw, ss in
    [(32, 32, 2, 4, 1), (32, 32, 4, 4, 1), (32, 32, 4, 8, 1), (32, 16, 4, 4, 1), (32, 16, 8, 8, 1), (32, 16, 4, 8, 1), (32, 64, 4, 8, 1), (16, 16, 4, 4, 1), (16, 32, 4, 8, 1), (64, 16, 8, 8, 1), (32, 32, 4, 4, 2)]]
for B, T in [(1, 4096), (4, 2048), (1, 16384)]:
    q, a, b, A, dt = data(B, T); S = torch.empty(B, 16, 128, 128, device=dev); ro, rs = R.gdn_prefill(q, a, b, A, dt)
    fs = {"current": lambda: K.gdn_prefill(q, a, b, A, dt)}
    for c in cfgs: fs[tuple(c.values())] = lambda c=c: P.gdn_prefill_wy(q, a, b, 16, A, dt, S, cfg=c)
    t = {}
    for k, f in list(fs.items()):
        try: f(); t[k] = []
        except Exception as ex: print("skip", k, type(ex).__name__, str(ex)[:120]); fs.pop(k)
    for _ in range(7):
        for k, f in fs.items(): t[k].append(tm(f))
    m = sorted((min(v), k) for k, v in t.items() if k != "current"); cur = min(t["current"])
    o = P.gdn_prefill_wy(q, a, b, 16, A, dt, S)
    print(f"WY {B}x{T}: current {cur:.3f} ms; new " + "  ".join(f"{v:.3f} {k}" for v, k in m[:4]) + f"  -> {cur / m[0][0]:.2f}x  err o {e(o, ro)} S {e(S, rs)}", flush=True)
