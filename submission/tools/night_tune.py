"""Dev tool: coordinate search over launch settings inside the whole model. Each candidate is timed against the current best
in alternating runs; it is accepted only if it wins by > 1% twice. args: decode1 | decode32 | prefill | slots, [quick]"""
import sys, os, json, copy, time, itertools, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
import gdnk_backbone as G, gdnk_quant as Q, gdnk_prefill as P, gdnk_lazy as Z, gdnk_kernels as K
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GDNK_MEMFRAC", "0.62")))
what, quick = sys.argv[1], "quick" in sys.argv; dev = "cuda"; new_gpu = torch.cuda.get_device_capability() >= (8, 0)
T_END = time.time() + (25 if quick else 1500)
def tm(f):
    torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); f(); b.record(); b.synchronize(); return a.elapsed_time(b)
med = lambda v: sorted(v)[len(v) // 2]
def ab(f, g, n):
    r = ([], [])
    for i in range(n):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)): r[j].append(tm((f, g)[j]))
    return med(r[0]), med(r[1])
def show(tag, o): print(f"TUNE {what} {tag} " + json.dumps(o), flush=True)
if what == "slots":
    r = lambda *s: torch.randn(*s, device=dev).bfloat16()
    w = r(K.C, 4); A, dt = torch.rand(16, device=dev), torch.rand(16, device=dev); nw = torch.rand(128, device=dev); cases = []
    for B in (1, 32, 256):
        x, st, y, a, b, S, o = r(B, K.C), r(B, K.C, 4), r(B, K.C), r(B, 16), r(B, 16), torch.rand(B, 16, 128, 128, device=dev), r(B, 16, 128)
        cases.append((f"conv1d_decode B={B}", (256, 4), [(c, n) for c in (64, 128, 256, 512, 1024) for n in (1, 2, 4)], lambda c, B=B, x=x, st=st, y=y: K._conv_decode_kernel[(K.C // c[0], B)](x, st, w, y, K.C, CC=K.C, KK=4, BC=c[0], num_warps=c[1])))
        cases.append((f"gdn_decode B={B}", (16 if B >= 128 else 32, 4), [(c, n) for c in (8, 16, 32, 64, 128) for n in (1, 2, 4, 8)], lambda c, B=B, x=x, a=a, b=b, S=S, o=o: K._gdn_decode_kernel[(128 // c[0], B * 16)](x, a, b, A, dt, S, o, 16, HH=16, DD=128, BV=c[0], num_warps=c[1])))
    for N in (16, 4096, 65536, 262144):
        x, z, y = r(N, 128), r(N, 128), r(N, 128)
        cases.append((f"gated_rmsnorm N={N}", (16 if N <= 4096 else 32, 4), [(c, n) for c in (1, 2, 4, 8, 16, 32, 64) for n in (1, 2, 4)], lambda c, N=N, x=x, z=z, y=y: K._rmsnorm_kernel[(-(-N // c[0]),)](x, z, nw, y, N, 1e-6, 2048, HH=16, BN=c[0], DD=128, num_warps=c[1])))
    for B, T in ((1, 4096), (4, 2048), (1, 16384)):
        x, y, st = r(B, T, K.C), r(B, T, K.C), r(B, K.C, 4)
        cases.append((f"conv1d_prefill {B}x{T}", (32, 128, 4), [(t, c, n) for t in (16, 32, 64, 128) for c in (64, 128, 256) for n in (2, 4, 8) if t * c <= 16384], lambda c, B=B, T=T, x=x, y=y, st=st: K._conv_prefill_kernel[(-(-T // c[0]), K.C // c[1], B)](x, w, y, st, T, K.C, CC=K.C, KK=4, BT=c[0], BC=c[1], num_warps=c[2])))
    for name, cur, cand, f in cases:
        rep = lambda c: (lambda: [f(c) for _ in range(20)]); res = []; f(cur)
        for c in cand[:3] if quick else cand:
            try: f(c); a, b = ab(rep(cur), rep(c), 5 if quick else 15); res.append((b / a, c, a / 20))
            except Exception as e: pass
        res.sort(); show(name, dict(current=cur, current_us=round(res[0][2] * 1000, 2), best=[(c, round(1 / q, 3)) for q, c, _ in res[:3]]))
    show("DONE", {}); sys.exit()
W = load_weights(model_path(), dev, torch.bfloat16); dims = load_dims(); bb = G.Backbone(W, dims)
B, T = {"decode1": (1, 512), "decode32": (32, 256), "prefill": (1, 4096)}[what]
ids = torch.randint(1000, 150000, (B, T), device=dev); nx = ids[:, 0]
WY = P.CFG[new_gpu]
get = {"PERIOD": (Z, "PERIOD"), "ATTN_CH": (G, "ATTN_CH")}
space = {"decode1": {"gemv": [(n, w, s) for n in (8, 16, 32, 64) for w in (1, 2, 4, 8) for s in (1, 2, 3, 4)], "gemv_head": [(n, w, s) for n in (8, 16, 32, 64) for w in (2, 4, 8) for s in (1, 2, 3, 4)], "PERIOD": [4, 12, 15], "ATTN_CH": [32, 128, 256]},
         "decode32": {"few": [(n, w, s) for n in (16, 32, 64, 128) for w in (2, 4, 8) for s in (2, 3, 4)], "few_head": [(n, w, s) for n in (16, 32, 64, 128) for w in (2, 4, 8) for s in (2, 3, 4)], "PERIOD": [4, 6, 12, 15], "ATTN_CH": [32, 128]},
         "prefill": {"gemm": [(m, n, w, s) for m in (64, 128, 256) for n in (32, 64, 128) for w in (4, 8) for s in (2, 3, 4)], "WY": [(bt, bv, pw, sw, ss) for bt in (16, 32) for bv in (16, 32, 64) for pw in (1, 2, 4) for sw in (2, 4) for ss in (2, 3)]}}[what]
if not new_gpu: space.pop("few", 0); space.pop("few_head", 0); space.pop("gemm", 0)
def read(k): return tuple(WY.values()) if k == "WY" else Q.CFG[k] if k in Q.CFG else getattr(*get[k])
def write(k, v):
    if k == "WY": WY.update(zip(list(WY), v))
    elif k in Q.CFG: Q.CFG[k] = v
    else:
        setattr(*get[k], v)
        if k == "PERIOD": G.PERIOD = v
def runner():
    """captures the current settings"""
    m = copy.copy(bb); m.st = None
    if what == "prefill":
        snap = {k: read(k) for k in space}
        def f():
            old = {k: read(k) for k in space}
            for k, v in snap.items(): write(k, v)
            m.prefill(ids, T)
            for k, v in old.items(): write(k, v)
        f(); return f
    m.prefill(ids, T + 40); m.decode(nx); per = Z.PERIOD
    def f():                                                                     # whole write-back cycles, like the true average cost
        for c in range(max(1, 24 // per)):
            m.st.n.zero_(); m.st.pos.fill_(T)
            for i in range(per): m.st.graphs[i == per - 1][0].replay()
    f.steps = max(1, 24 // per) * per
    return f
per = lambda f: getattr(f, "steps", 1)
best = runner(); start = {k: read(k) for k in space}; first = best
for rnd in range(1 if quick else 2):
    for k, cands in space.items():
        for c in cands[:3] if quick else cands:
            if time.time() > T_END or c == read(k): continue
            old = read(k); write(k, c)
            try:
                f = runner(); a, b = ab(best, f, 3 if quick else 7); q = (b / per(f)) / (a / per(best))
                if q < .99: a, b = ab(best, f, 5 if quick else 21); q = (b / per(f)) / (a / per(best))
                if q < .99: show(k, dict(old=old, new=c, speedup=round(1 / q, 3), ms=round(b / per(f), 3))); best = f; continue
            except Exception as e: show("skip", dict(key=k, cand=c, err=type(e).__name__))
            write(k, old)
a, b = ab(first, best, 5 if quick else 31)
show("RESULT", dict(start=start, best={k: read(k) for k in space}, start_ms=round(a / per(first), 3), best_ms=round(b / per(best), 3), complete=time.time() < T_END))
