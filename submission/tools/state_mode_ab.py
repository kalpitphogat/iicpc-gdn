"""Dev tool: gdn_prefill stage 2 as Triton vs cuBLAS loops (fp32 / fp16), interleaved medians + errors."""
import sys, torch, triton
sys.path.insert(0, ".")
import gdnk_kernels as K
from gdnbench import reference as R
torch.manual_seed(0); dev = "cuda"
modes = ["triton", "cublas32", "cublas16"]
for B, T in [(1, 4096), (4, 2048), (1, 16384), (3, 37)]:
    qkv = torch.randn(B, T, K.C, device=dev, dtype=torch.bfloat16); a = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16)
    b = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16); A_log = torch.rand(K.H, device=dev); dtb = torch.rand(K.H, device=dev)
    ro, rs = R.gdn_prefill(qkv, a, b, A_log, dtb)
    ts = {m: [] for m in modes}; errs = {}
    for r in range(5):
        for m in modes:
            K.STATE_MODE = m
            if r == 0:
                o, S = K.gdn_prefill(qkv, a, b, A_log, dtb)
                errs[m] = (((o.float() - ro.float()).norm() / ro.float().norm()).item(), ((S - rs).norm() / rs.norm()).item())
            ts[m].append(triton.testing.do_bench(lambda: K.gdn_prefill(qkv, a, b, A_log, dtb), rep=100))
    print(f"B={B} T={T}: " + "  ".join(f"{m} {sorted(ts[m])[2]:.2f} ms (o {errs[m][0]:.1e}, S {errs[m][1]:.1e})" for m in modes), flush=True)
