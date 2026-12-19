"""Dev tool: gdn_prefill with 2 vs 4 head-dim slices in stage 1 (speed + error vs reference)."""
import sys, torch, triton
sys.path.insert(0, ".")
import gdnk_kernels as K
from gdnbench import reference as R
torch.manual_seed(0); dev = "cuda"
for B, T in [(1, 4096), (4, 2048), (1, 16384)]:
    qkv = torch.randn(B, T, K.C, device=dev, dtype=torch.bfloat16); a = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16)
    b = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16); A_log = torch.rand(K.H, device=dev); dtb = torch.rand(K.H, device=dev)
    ro, rs = R.gdn_prefill(qkv, a, b, A_log, dtb)
    out = []
    for nq in (2, 4):
        K.PREP_NQ = nq
        o, S = K.gdn_prefill(qkv, a, b, A_log, dtb)
        e = ((o.float() - ro.float()).norm() / ro.float().norm()).item()
        out.append(f"NQ={nq}: {triton.testing.do_bench(lambda: K.gdn_prefill(qkv, a, b, A_log, dtb)):.3f} ms (o err {e:.2e})")
    print(f"B={B} T={T}: " + "   ".join(out), flush=True)
