"""Dev tool (not part of the submission): sweep gdn_decode block size and warps."""
import sys, torch, triton
sys.path.insert(0, ".")
import gdnk_kernels as K
from gdnbench import reference as R
dev = "cuda"
for B in [1, 32, 256]:
    qkv = torch.randn(B, K.C, device=dev, dtype=torch.bfloat16)
    a = torch.randn(B, K.H, device=dev, dtype=torch.bfloat16); b = torch.randn(B, K.H, device=dev, dtype=torch.bfloat16)
    A_log = torch.rand(K.H, device=dev); dtb = torch.rand(K.H, device=dev)
    S0 = torch.randn(B, K.H, K.D, K.D, device=dev) * 0.1
    S1 = S0.clone(); ref = R.gdn_decode(qkv, a, b, A_log, dtb, S1)
    tb = triton.testing.do_bench(lambda: R.gdn_decode(qkv, a, b, A_log, dtb, S0.clone()))
    res = []
    for BV in [8, 16, 32, 64, 128]:
        for nw in [1, 2, 4, 8]:
            S = S0.clone()
            o = torch.empty(B, K.H, K.D, device=dev, dtype=torch.bfloat16)
            f = lambda: K._gdn_decode_kernel[(K.D // BV, B * K.H)](qkv, a, b, A_log, dtb, S, o, K.H, HH=K.H, DD=K.D, BV=BV, num_warps=nw)
            try:
                f(); S2 = S0.clone(); S = S2; f()
                ok = (S2 - S1).abs().max().item() < 1e-4
                t = triton.testing.do_bench(f)
                res.append((t, BV, nw, ok))
            except Exception as e:
                pass
    res.sort()
    print(f"B={B}: baseline(+clone) {tb:.4f} ms; best: " + ", ".join(f"BV={bv} w={nw} {t:.4f}ms{'' if ok else ' WRONG'}" for t, bv, nw, ok in res[:4]), flush=True)
