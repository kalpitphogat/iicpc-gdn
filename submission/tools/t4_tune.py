"""Dev tool: per-stage launch sweep of gdn_prefill on the current GPU (T4 target). Times each kernel with the profiler."""
import sys, itertools, torch, triton
sys.path.insert(0, ".")
from torch.profiler import profile, ProfilerActivity
import gdnk_kernels as K
from gdnbench import reference as R
dev = "cuda"; torch.manual_seed(0)
B, T = 1, 4096
qkv = torch.randn(B, T, K.C, device=dev, dtype=torch.bfloat16); a = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16)
b = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16); A_log = torch.rand(K.H, device=dev); dtb = torch.rand(K.H, device=dev)
ro, rs = R.gdn_prefill(qkv, a, b, A_log, dtb)
base = dict(K.PREFILL_CFG["sm75"])
def run(cfg):
    K.CFG_OVERRIDE = {**base, **cfg}
    f = lambda: K.gdn_prefill(qkv, a, b, A_log, dtb)
    o, S = f()
    e = max(((o.float() - ro.float()).norm() / ro.float().norm()).item(), ((S - rs).norm() / rs.norm()).item())
    f(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(3): f()
        torch.cuda.synchronize()
    return {ev.key.replace("_gdn_chunk_", ""): ev.device_time_total / 3000 for ev in p.key_averages() if ev.key.startswith("_gdn")}, e
sweeps = {
    "state": [dict(STATE_WARPS=w, BV_STATE=bv, STATE_STAGES=1) for w, bv in itertools.product([8, 16], [8, 16, 32])],
    "prep": [dict(PREP_WARPS=w, PREP_SB=16) for w in [8, 16]],
    "out": [dict(OUT_WARPS=w, BV_OUT=bv) for w, bv in itertools.product([8, 16], [8, 16, 32])],
}
for stage, cfgs in sweeps.items():
    res = []
    for cfg in cfgs:
        try:
            t, e = run(cfg)
            res.append((t.get(stage, 1e9), cfg, e))
        except Exception as ex:
            pass
    res.sort(key=lambda x: x[0])
    print(f"{stage}: " + " | ".join(f"{t:.2f} ms {c} err {e:.1e}" for t, c, e in res[:4]), flush=True)
