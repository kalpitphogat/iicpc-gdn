"""Dev tool (not part of the submission): sweep gdn_prefill launch settings (slot: bf16; backbone: fp32 u/w)."""
import sys, itertools, torch, triton
sys.path.insert(0, ".")
import gdnk_kernels as K
from gdnbench import reference as R
dev = "cuda"; torch.manual_seed(0)
cases = []
for B, T in [(1, 4096), (1, 16384)]:
    qkv = torch.randn(B, T, K.C, device=dev, dtype=torch.bfloat16)
    a = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16); b = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16)
    A_log = torch.rand(K.H, device=dev); dtb = torch.rand(K.H, device=dev)
    ro, rs = R.gdn_prefill(qkv, a, b, A_log, dtb)
    cases.append((B, T, qkv, a, b, A_log, dtb, ro))
def run(mode):
    out = []
    for B, T, qkv, a, b, A_log, dtb, ro in cases:
        S = torch.empty(B, K.H, K.D, K.D, device=dev)
        f = (lambda: K.gdn_prefill_into(qkv, a, b, K.H, A_log, dtb, S)) if mode == "slot" else \
            (lambda: K.gdn_prefill_into(qkv, a, b, K.H, A_log, dtb, S, torch.float32, torch.bfloat16, torch.bfloat16))
        o = f(); e = ((o.float() - ro.float()).norm() / ro.float().norm()).item()
        out.append((triton.testing.do_bench(f), e))
    return out
for mode in ["slot", "backbone"]:
    res = []
    for sb, pw, sw, ow, bvs, bvo in itertools.product([16, 32], [4, 8], [4, 8], [4, 8], [16, 32], [32, 64]):
        K.PREP_SB, K.PREP_WARPS, K.STATE_WARPS, K.OUT_WARPS, K.BV_STATE, K.BV_OUT = sb, pw, sw, ow, bvs, bvo
        try:
            r = run(mode)
        except Exception as ex:
            continue
        res.append((r[0][0] + r[1][0], r, (sb, pw, sw, ow, bvs, bvo)))
    res.sort()
    print(f"{mode}: best (sb, prep_w, state_w, out_w, bv_state, bv_out):", flush=True)
    for tot, r, cfg in res[:5]:
        print(f"   {cfg}: T4096 {r[0][0]:.3f} ms  T16384 {r[1][0]:.3f} ms  err {r[0][1]:.1e}", flush=True)
    base = [x for x in res if x[2] == (16, 4, 4, 4, 16, 64)]
    if base: print(f"   current (16,4,4,4,16,64): T4096 {base[0][1][0][0]:.3f}  T16384 {base[0][1][1][0]:.3f}", flush=True)
