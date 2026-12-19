"""Dev tool (not part of the submission): my gdn_prefill / gdn_decode vs flash-linear-attention on the same inputs."""
import sys, torch, triton, torch.nn.functional as F
sys.path.insert(0, ".")
import gdnk_kernels as K
from gdnbench import reference as R
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
torch.manual_seed(0)
dev = "cuda"
def err(x, y):
    x, y = x.float(), y.float()
    return f"{((x - y).norm() / y.norm()).item():.2e}"
for B, T in [(1, 4096), (4, 2048), (1, 16384)]:
    qkv = torch.randn(B, T, K.C, device=dev, dtype=torch.bfloat16)
    a = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16)
    b = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16)
    A_log = torch.rand(K.H, device=dev); dtb = torch.rand(K.H, device=dev)
    def run_fla():
        q, k, v = qkv.view(B, T, 3, K.H, K.D).unbind(2)
        g = -A_log.exp() * F.softplus(a.float() + dtb)
        beta = torch.sigmoid(b.float())
        return chunk_gated_delta_rule(q, k, v, g, beta, scale=K.D ** -0.5, output_final_state=True, use_qk_l2norm_in_kernel=True)
    mine = lambda: K.gdn_prefill(qkv, a, b, A_log, dtb)
    o1, s1 = mine(); o2, s2 = run_fla(); o3, s3 = R.gdn_prefill(qkv, a, b, A_log, dtb)
    tm = triton.testing.do_bench(mine); tf = triton.testing.do_bench(run_fla)
    print(f"prefill B={B} T={T}: mine {tm:.3f} ms  fla {tf:.3f} ms   err vs ref: mine o {err(o1, o3)} S {err(s1, s3)} | fla o {err(o2, o3)} S {err(s2, s3)}", flush=True)
