"""Dev tool: why is gdn_prefill slow on a T4? Per-stage kernel times for several precision variants + a dot microbench."""
import sys, torch, triton, triton.language as tl
sys.path.insert(0, ".")
from torch.profiler import profile, ProfilerActivity
import gdnk_kernels as K
from gdnbench import reference as R
dev = "cuda"; torch.manual_seed(0)
B, T = 1, 4096
qkv = torch.randn(B, T, K.C, device=dev, dtype=torch.bfloat16); a = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16)
b = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16); A_log = torch.rand(K.H, device=dev); dtb = torch.rand(K.H, device=dev)
ro, _ = R.gdn_prefill(qkv, a, b, A_log, dtb)
print(f"reference gdn_prefill {triton.testing.do_bench(lambda: R.gdn_prefill(qkv, a, b, A_log, dtb)):.2f} ms", flush=True)
def stages(label):
    f = lambda: K.gdn_prefill(qkv, a, b, A_log, dtb)
    o, _ = f(); e = ((o.float() - ro.float()).norm() / ro.float().norm()).item()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(3): f()
        torch.cuda.synchronize()
    t = {ev.key: ev.device_time_total / 3000 for ev in p.key_averages() if ev.key.startswith("_gdn")}
    print(f"{label:34s} total {sum(t.values()):7.2f} ms  " + "  ".join(f"{k[10:]} {v:6.2f}" for k, v in sorted(t.items())) + f"   err {e:.1e}", flush=True)
for prec in ["tf32", "ieee"]:
    for inter in [torch.bfloat16, torch.float32]:
        K.PREFILL_PREC, K.INTER_DTYPE, K.H_DTYPE = prec, inter, inter
        try:
            stages(f"prec={prec} inter={str(inter)[6:]}")
        except Exception as ex:
            print(f"prec={prec} inter={inter}: {type(ex).__name__}", flush=True)
K.PREFILL_PREC, K.INTER_DTYPE, K.H_DTYPE = "tf32", torch.bfloat16, torch.bfloat16

@triton.jit
def _dot(a_ptr, b_ptr, c_ptr, PREC: tl.constexpr, N: tl.constexpr, REP: tl.constexpr):
    r = tl.arange(0, N)
    x = tl.load(a_ptr + r[:, None] * N + r[None, :]); y = tl.load(b_ptr + r[:, None] * N + r[None, :])
    acc = tl.zeros((N, N), dtype=tl.float32)
    for _ in range(REP):
        acc += tl.dot(x, y, input_precision=PREC)
    tl.store(c_ptr + tl.program_id(0) * N * N + r[:, None] * N + r[None, :], acc)
for dt, prec in [(torch.float32, "ieee"), (torch.float32, "tf32"), (torch.bfloat16, "ieee"), (torch.float16, "ieee")]:
    N, REP, G = 64, 64, 1024
    x = torch.randn(N, N, device=dev, dtype=dt); c = torch.empty(G, N, N, device=dev)
    try:
        t = triton.testing.do_bench(lambda: _dot[(G,)](x, x, c, PREC=prec, N=N, REP=REP, num_warps=4))
    except Exception as ex:
        print(f"tl.dot {dt} {prec}: {type(ex).__name__}", flush=True); continue
    print(f"tl.dot {str(dt)[6:]:9s} {prec}: {2 * N**3 * REP * G / t / 1e9:7.2f} TFLOPS", flush=True)
for dt in [torch.float32, torch.float16, torch.bfloat16]:
    x = torch.randn(4096, 4096, device=dev, dtype=dt)
    t = triton.testing.do_bench(lambda: x @ x)
    print(f"cuBLAS 4096^3 {str(dt)[6:]}: {2 * 4096**3 / t / 1e9:.1f} TFLOPS", flush=True)

# batched small GEMMs as the state recurrence would need them (B*H = 16 heads): [16,64,128] @ [16,128,128]
for dt in [torch.float32, torch.float16]:
    w = torch.randn(16, 64, 128, device=dev, dtype=dt); S = torch.randn(16, 128, 128, device=dev, dtype=dt)
    t = triton.testing.do_bench(lambda: torch.bmm(w, S))
    print(f"bmm 16x[64x128 @ 128x128] {str(dt)[6:]}: {t * 1000:.1f} us", flush=True)
for dt in [torch.float32, torch.float16]:
    w = torch.randn(1024, 64, 128, device=dev, dtype=dt); S = torch.randn(1024, 128, 64, device=dev, dtype=dt)
    t = triton.testing.do_bench(lambda: torch.bmm(w, S))
    print(f"bmm 1024x[64x128 @ 128x64] {str(dt)[6:]}: {t * 1000:.1f} us  ({2 * 1024 * 64 * 128 * 64 / t / 1e9:.1f} TFLOPS)", flush=True)
