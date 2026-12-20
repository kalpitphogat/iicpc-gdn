"""Dev tool: gdn_prefill with the Triton vs cuBLAS state pass (error vs reference, time)."""
import sys, torch, triton
sys.path.insert(0, ".")
import gdnk_kernels as K
from gdnbench import reference as R
torch.manual_seed(0); dev = "cuda"
for B, T in [(1, 4096), (4, 2048), (1, 16384), (3, 37)]:
    qkv = torch.randn(B, T, K.C, device=dev, dtype=torch.bfloat16); a = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16)
    b = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16); A_log = torch.rand(K.H, device=dev); dtb = torch.rand(K.H, device=dev)
    ro, rs = R.gdn_prefill(qkv, a, b, A_log, dtb)
    out = []
    for mode in ("triton", "cublas"):
        K.STATE_MODE = mode
        o, S = K.gdn_prefill(qkv, a, b, A_log, dtb)
        eo = ((o.float() - ro.float()).norm() / ro.float().norm()).item(); es = ((S - rs).norm() / rs.norm()).item()
        out.append(f"{mode} {triton.testing.do_bench(lambda: K.gdn_prefill(qkv, a, b, A_log, dtb)):.2f} ms (o {eo:.1e}, S {es:.1e})")
    print(f"B={B} T={T}: " + "   ".join(out), flush=True)
