"""Dev tool (not part of the submission): Triton skinny GEMM (M <= 64) vs cuBLAS on the decode shapes."""
import itertools, torch, triton, triton.language as tl, torch.nn.functional as F

@triton.jit
def _skinny(x_ptr, w_ptr, y_ptr, M, N, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(x_ptr + rm[:, None] * K + (k + rk)[None, :], mask=rm[:, None] < M, other=0.0)
        b = tl.load(w_ptr + rn[None, :].to(tl.int64) * K + (k + rk)[:, None], mask=rn[None, :] < N, other=0.0)
        acc += tl.dot(a, b)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))

def skinny(x, W, BN, BK, nw, ns):
    M, K = x.shape; N = W.shape[0]
    y = torch.empty(M, N, device=x.device, dtype=x.dtype)
    BM = 16 if M <= 16 else (32 if M <= 32 else 64)
    _skinny[(triton.cdiv(N, BN), triton.cdiv(M, BM))](x, W, y, M, N, K, BM=BM, BN=BN, BK=BK, num_warps=nw, num_stages=ns)
    return y

dev = "cuda"
shapes = [(8224, 1024, 18, "gdn proj"), (7168, 1024, 24, "gate+up"), (1024, 3584, 24, "down"), (1024, 2048, 18, "gdn out"),
          (5120, 1024, 6, "attn proj"), (1024, 4096, 6, "attn o"), (248320, 1024, 1, "lm head")]
for M in [1, 32]:
    tc = ts = 0.0
    for N, K, n, name in shapes:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16); W = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
        ref = F.linear(x, W)
        t_cub = triton.testing.do_bench(lambda: F.linear(x, W), rep=200)
        best = None
        for BN, BK, nw, ns in itertools.product([32, 64, 128], [64, 128, 256], [2, 4, 8], [2, 3, 4]):
            try:
                y = skinny(x, W, BN, BK, nw, ns)
                if (y.float() - ref.float()).abs().max().item() > 0.05: continue
                t = triton.testing.do_bench(lambda: skinny(x, W, BN, BK, nw, ns), rep=50)
            except Exception:
                continue
            if best is None or t < best[0]: best = (t, BN, BK, nw, ns)
        tc += t_cub * n; ts += best[0] * n
        print(f"M={M:2d} {name:9s}: cuBLAS {t_cub*1000:7.1f}us ({N*K*2/t_cub/1e6:.0f} GB/s)  triton {best[0]*1000:7.1f}us ({N*K*2/best[0]/1e6:.0f} GB/s) cfg {best[1:]}", flush=True)
    print(f"M={M} per-step: cuBLAS {tc:.3f} ms  triton {ts:.3f} ms", flush=True)
