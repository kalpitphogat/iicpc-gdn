"""Dev tool for GPUs without bf16 tensor cores: gdn_prefill operand types and tiles, prefill attention backends, and int8 against
fp16 matrix-vector products per weight shape."""
import sys, itertools, torch, triton, torch.nn.functional as F
sys.path.insert(0, ".")
import gdnk_prefill as P, gdnk_quant as Q, gdnk_kernels as K
from gdnbench import reference as R
from gdnbench.timing import L2Flush, Spin, interleaved
tl = P.tl; dev = "cuda"; bf, hf = torch.bfloat16, torch.float16; flush, spin = L2Flush(), Spin(0.3); torch.manual_seed(0)
WHAT = sys.argv[1:] or ["wy", "attn", "gemv", "few"]
def show(tag, c, reps=15, top=8):
    t = interleaved(c, prepare=None, flush=flush, spin=spin, min_reps=reps, max_reps=reps); r = sorted((v["median_ms"], n) for n, v in t.items())
    print(f"T4S {tag}: " + ", ".join(f"{n} {v:.4f}" for v, n in r[:top]) + (f" | first {t[next(iter(c))]['median_ms']:.4f}"), flush=True)
def attempt(f, tag):
    try: return f()
    except Exception as e: print(f"T4S skip {tag}: {str(e)[:120]!r}", flush=True)
with torch.no_grad():
    if "wy" in WHAT:
        A, dt = torch.rand(16, device=dev), torch.rand(16, device=dev)
        for ty in (bf, hf):
            for B, T in ((1, 4096), (4, 2048)):
                q, a, b = torch.randn(B, T, 6144, device=dev).to(ty), torch.randn(B, T, 16, device=dev).to(ty), torch.randn(B, T, 16, device=dev).to(ty)
                S = torch.empty(B, 16, 128, 128, device=dev); c = {}; ref = None
                for name, mat, d in (("bf16", bf, tl.bfloat16), ("fp16", hf, tl.float16)):
                    for BT, BV, sw, ss in ([(16, 16, 4, 1)] if name == "bf16" else itertools.chain([(16, 16, 4, 1)], itertools.product((16, 32), (16, 32, 64), (4, 8), (1, 2, 4)))):
                        n = f"{name}/{BT}/{BV}/{sw}/{ss}"; cfg = dict(BT=BT, BV=BV, sw=sw, ss=ss)
                        f = lambda r=0, mat=mat, d=d, cfg=cfg: P.gdn_prefill_wy(q, a, b, 16, A, dt, S, mat=mat, dt=d, cfg=cfg)
                        o = attempt(f, n)
                        if o is None: continue
                        o = o.float()
                        if ref is None: ref = o.clone()
                        e = ((o - ref).norm() / ref.norm()).item()
                        if not e < 1e-2: print(f"T4S wrong {n} {e:.1e}"); continue
                        c[n] = f
                show(f"wy {ty} {B}x{T}", c, 7, 10)
    if "attn" in WHAT:
        for B, T in ((1, 4096), (8, 512)):
            q, k, v = (torch.randn(B, h, T, 256, device=dev).half() for h in (8, 2, 2)); e = lambda t: t.repeat_interleave(4, dim=1)
            show(f"attention {B}x{T}", {"shared heads": lambda r: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=1 / 16),
                 "expanded": lambda r: F.scaled_dot_product_attention(q, e(k), e(v), is_causal=True, scale=1 / 16)}, 7)
    if "gemv" in WHAT:
        for N, KK, nm in ((8224, 1024, "proj"), (5120, 1024, "qkv"), (7168, 1024, "gu"), (1024, 3584, "down"), (1024, 2048, "out"), (248320, 1024, "head")):
            w = torch.randn(N, KK, device=dev, dtype=bf); W = Q.QWeight(w); h = w.half(); x = torch.randn(1, KK, device=dev).half(); y = torch.empty(1, N, device=dev, dtype=hf)
            c = {"now": lambda r: Q.matmul(x, W, True), "fp16 cuBLAS": lambda r: F.linear(x, h)}
            for BN, nw, ns in itertools.product((4, 8, 16, 32), (1, 2, 4, 8), (1, 2)):
                f = lambda r=0, BN=BN, nw=nw, ns=ns: Q._gemv_w8[(triton.cdiv(N, BN),)](x, W.w, W.s, y, N, 1.0 / W.mul, K=KK, G=Q.GROUP, BN=BN, num_warps=nw, num_stages=ns)
                attempt(f, f"{BN}/{nw}/{ns}"); c[f"{BN}/{nw}/{ns}"] = f
            show(f"gemv {nm}", c, 15)
    if "few" in WHAT:
        for N, KK, nm in ((8224, 1024, "proj"), (7168, 1024, "gu"), (1024, 3584, "down"), (248320, 1024, "head")):
            w = torch.randn(N, KK, device=dev, dtype=bf); W = Q.QWeight(w); h = w.half(); c = {}
            for M in (2, 4, 8, 32):
                x = torch.randn(M, KK, device=dev).half(); y = torch.empty(M, N, device=dev, dtype=hf)
                show(f"batch {M} {nm}", {"fp16 cuBLAS": lambda r: F.linear(x, h), "int8 rows one by one": lambda r: [Q.matmul(x[i:i + 1], W, True) for i in range(M)]}, 9)
