"""Dev tool: small and medium shapes with the organizers' timing (cold L2, spin). Sweeps the launch settings of
conv1d_decode, gated_rmsnorm and gdn_decode against the current ones."""
import sys, torch, triton, triton.language as tl
sys.path.insert(0, ".")
import gdnk_kernels as K
from gdnbench.timing import L2Flush, Spin, interleaved
dev = "cuda"; torch.manual_seed(0); flush, spin = L2Flush(), Spin(0.3)
WHAT = sys.argv[1:] or ["null", "conv", "norm", "gdn"]


@triton.jit
def _null(p):
    pass


def show(tag, cands, prepare=None, reps=60):
    t = interleaved(cands, prepare=prepare, flush=flush, spin=spin, min_reps=reps, max_reps=reps)
    b = t["now"]["median_ms"]
    r = sorted((v["median_ms"], n) for n, v in t.items())
    print(f"SMALL {tag}: now {b * 1e3:.2f} us; " + ", ".join(f"{n} {v * 1e3:.2f} ({b / v:.2f}x)" for v, n in r[:5]), flush=True)


with torch.no_grad():
    if "null" in WHAT:
        z = torch.zeros(1, device=dev)
        show("empty kernel", {"now": lambda r: _null[(1,)](z)})
    if "conv" in WHAT:
        w = torch.randn(K.C, 4, device=dev).bfloat16()
        for B in (1, 32, 256):
            x, s0 = torch.randn(B, K.C, device=dev).bfloat16(), torch.randn(B, K.C, 4, device=dev).bfloat16()
            st = s0.clone()
            def new(BC, nw):
                def f(r=0):
                    y = torch.empty(B, K.C, device=dev, dtype=torch.bfloat16)
                    K._conv_decode_kernel[(K.C // BC, B)](x.view(torch.int16), st.view(torch.int64), w.view(torch.int64), y, K.C, CC=K.C, BC=BC, num_warps=nw)
                    return y
                return f
            y0 = K.conv1d_decode(x, st, w); s1 = st.clone()
            cands = {"now": lambda r: K.conv1d_decode(x, st, w)}
            for BC in (256, 512, 1024, 2048):
                for nw in (1, 2, 4, 8):
                    if not 1 <= BC // (32 * nw) <= 16: continue
                    f = new(BC, nw); st.copy_(s0); y = f()
                    if not torch.equal(st, s1) or (y.float() - y0.float()).norm() > 1e-3 * y0.float().norm(): print(f"SMALL conv WRONG {BC} {nw}"); continue
                    cands[f"{BC}/{nw}"] = f
            show(f"conv1d_decode B={B}", cands, lambda n, r: st.copy_(s0), 40)
    if "norm" in WHAT:
        w = torch.randn(128, device=dev)
        for N in (16, 512, 4096, 65536, 262144):
            x, z = torch.randn(N, 128, device=dev).bfloat16(), torch.randn(N, 128, device=dev).bfloat16(); y = torch.empty_like(x)
            cands = {"now": lambda r: K.gated_rmsnorm(x, z, w, 1e-6)}
            for BN in (1, 2, 4, 8, 16, 32):
                for nw in (1, 2, 4):
                    cands[f"{BN}/{nw}"] = lambda r, BN=BN, nw=nw: K._rmsnorm_kernel[(triton.cdiv(N, BN),)](x, z, w, y, N, 1e-6, 2048, HH=16, BN=BN, DD=128, num_warps=nw)
            show(f"gated_rmsnorm N={N}", cands, None, 40)
    if "gdn" in WHAT:
        A, dt = torch.rand(16, device=dev), torch.rand(16, device=dev)
        for B in (1, 32):
            q, a, b = (torch.randn(B, n, device=dev).bfloat16() for n in (K.C, 16, 16)); s0 = torch.randn(B, 16, 128, 128, device=dev); S = s0.clone(); o = torch.empty(B, 16, 128, device=dev, dtype=torch.bfloat16)
            cands = {"now": lambda r: K.gdn_decode(q, a, b, A, dt, S)}
            for BV in (8, 16, 32, 64, 128):
                for nw in (1, 2, 4, 8):
                    if 128 * BV // (32 * nw) > 128: continue
                    cands[f"{BV}/{nw}"] = lambda r, BV=BV, nw=nw: K._gdn_decode_kernel[(128 // BV, B * 16)](q, a, b, A, dt, S, o, 16, HH=16, DD=128, BV=BV, num_warps=nw)
            show(f"gdn_decode B={B}", cands, lambda n, r: S.copy_(s0), 40)
