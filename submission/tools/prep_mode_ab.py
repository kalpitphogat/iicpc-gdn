"""Dev tool: gdn_prefill with kk^T/qk^T in Triton vs cuBLAS fp16 (stage 1) (error vs reference, time); B*T odd sizes too."""
import sys, torch, triton
sys.path.insert(0, ".")
import gdnk_kernels as K
from gdnbench import reference as R
torch.manual_seed(0); dev = "cuda"
for B, T in [(1, 4096), (4, 2048), (1, 16384), (3, 37), (2, 1), (1, 64)]:
    qkv = torch.randn(B, T, K.C, device=dev, dtype=torch.bfloat16); a = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16)
    b = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16); A_log = torch.rand(K.H, device=dev); dtb = torch.rand(K.H, device=dev)
    ro, rs = R.gdn_prefill(qkv, a, b, A_log, dtb)
    ts = {"triton": [], "cublas": []}
    for r in range(5):
        for mode in ts:
            K.PREP_MODE = mode
            ts[mode].append(triton.testing.do_bench(lambda: K.gdn_prefill(qkv, a, b, A_log, dtb), rep=100))
    med = {m: sorted(v)[2] for m, v in ts.items()}
    errs = {}
    for m in ts:
        K.PREP_MODE = m
        o, S = K.gdn_prefill(qkv, a, b, A_log, dtb)
        errs[m] = f"o {((o.float() - ro.float()).norm() / ro.float().norm()).item():.1e} S {((S - rs).norm() / rs.norm()).item():.1e}"
    print(f"B={B} T={T}: triton {med['triton']:.2f} ms  cublas {med['cublas']:.2f} ms  -> {med['triton'] / med['cublas']:.2f}x  errs {errs}  (ref {triton.testing.do_bench(lambda: R.gdn_prefill(qkv, a, b, A_log, dtb), rep=100):.2f} ms)", flush=True)
