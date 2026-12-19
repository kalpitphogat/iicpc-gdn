"""Dev tool (not part of the submission): sweep conv1d_prefill tiles."""
import sys, torch, triton
sys.path.insert(0, ".")
import gdnk_kernels as K
dev = "cuda"
w = torch.randn(K.C, 4, device=dev, dtype=torch.bfloat16)
for B, T in [(1, 4096), (4, 2048), (1, 16384)]:
    x = torch.randn(B, T, K.C, device=dev, dtype=torch.bfloat16)
    y0, s0 = K.conv1d_prefill(x, w)
    res = []
    for BT in [16, 32, 64, 128]:
        for BC in [64, 128, 256, 512]:
            for nw in [2, 4, 8]:
                if BT * BC > 32768: continue
                y = torch.empty_like(x); st = torch.empty(B, K.C, 4, device=dev, dtype=x.dtype)
                f = lambda: K._conv_prefill_kernel[(triton.cdiv(T, BT), triton.cdiv(K.C, BC), B)](x, w, y, st, T, K.C, CC=K.C, KK=4, BT=BT, BC=BC, num_warps=nw)
                f(); ok = torch.equal(y, y0) and torch.equal(st, s0)
                res.append((triton.testing.do_bench(f), BT, BC, nw, ok))
    res.sort()
    print(f"B={B} T={T}: floor {B*T*K.C*4/288e6:.3f} ms; " + ", ".join(f"BT={a} BC={b} w={c} {t:.3f}{'' if ok else ' WRONG'}" for t, a, b, c, ok in res[:4]), flush=True)
