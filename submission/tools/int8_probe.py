"""Dev tool: raw throughput of Triton int8 tensor-core GEMMs and an int8-weight GEMV vs cuBLAS bf16 on this GPU (interleaved)."""
import torch, triton, triton.language as tl, torch.nn.functional as F
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(0.62)      # the GPU is shared: never take all of it
@triton.jit
def _w8a8(x_ptr, sx_ptr, w_ptr, sw_ptr, y_ptr, M, N, K: tl.constexpr, G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM); n = tl.program_id(1) * BN + tl.arange(0, BN); k = tl.arange(0, G)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, K // G):
        a = tl.load(x_ptr + m[:, None] * K + g * G + k[None, :], mask=m[:, None] < M, other=0)
        b = tl.load(w_ptr + n[None, :] * K + g * G + k[:, None], mask=n[None, :] < N, other=0)
        sa = tl.load(sx_ptr + m * (K // G) + g, mask=m < M, other=0.0); sb = tl.load(sw_ptr + n * (K // G) + g, mask=n < N, other=0.0)
        acc += tl.dot(a, b, out_dtype=tl.int32).to(tl.float32) * sa[:, None] * sb[None, :]
    tl.store(y_ptr + m[:, None] * N + n[None, :], acc.to(tl.bfloat16), mask=(m[:, None] < M) & (n[None, :] < N))
@triton.jit
def _w8gemv(x_ptr, w_ptr, sw_ptr, y_ptr, N, K: tl.constexpr, G: tl.constexpr, BN: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN); k = tl.arange(0, G)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for g in range(0, K // G):
        x = tl.load(x_ptr + g * G + k).to(tl.float32)
        w = tl.load(w_ptr + n[:, None].to(tl.int64) * K + g * G + k[None, :], mask=n[:, None] < N, other=0).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1) * tl.load(sw_ptr + n.to(tl.int64) * (K // G) + g, mask=n < N, other=0.0)
    tl.store(y_ptr + n, acc.to(tl.bfloat16), mask=n < N)
def med(fs, n=25):
    t = {k: [] for k in fs}
    for f in fs.values(): f(); f()
    for _ in range(n):
        for k, f in fs.items():
            torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); f(); b.record(); b.synchronize(); t[k].append(a.elapsed_time(b))
    return {k: min(v) for k, v in t.items()}
G = 128
for M, N, K in [(4096, 8224, 1024), (4096, 7168, 1024), (4096, 1024, 3584)]:
    x = torch.randn(M, K, device=dev).bfloat16(); w = torch.randn(N, K, device=dev).bfloat16()
    xi = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8); wi = torch.randint(-127, 127, (N, K), device=dev, dtype=torch.int8)
    sx = torch.rand(M, K // G, device=dev); sw = torch.rand(N, K // G, device=dev); y = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
    fs = {"cublas": lambda: F.linear(x, w)}
    for bm, bn, nw, ns in [(128, 128, 8, 3), (128, 64, 4, 3), (64, 128, 4, 4), (128, 128, 4, 3), (256, 64, 8, 3)]:
        fs[f"{bm}x{bn}w{nw}s{ns}"] = lambda bm=bm, bn=bn, nw=nw, ns=ns: _w8a8[(triton.cdiv(M, bm), triton.cdiv(N, bn))](xi, sx, wi, sw, y, M, N, K=K, G=G, BM=bm, BN=bn, num_warps=nw, num_stages=ns)
    t = med(fs, 12); b = min((v, k) for k, v in t.items() if k != "cublas")
    print(f"GEMM {M}x{N}x{K}: cuBLAS bf16 {t['cublas']:.3f} ms, int8 best {b[0]:.3f} ms {b[1]} -> {t['cublas'] / b[0]:.2f}x", flush=True)
for N, K in [(8224, 1024), (7168, 1024), (1024, 3584), (248320, 1024)]:
    x = torch.randn(1, K, device=dev).bfloat16(); w = torch.randn(N, K, device=dev).bfloat16(); wi = torch.randint(-127, 127, (N, K), device=dev, dtype=torch.int8)
    sw = torch.rand(N, K // G, device=dev); y = torch.empty(N, device=dev, dtype=torch.bfloat16); fs = {"cublas": lambda: F.linear(x, w)}
    for bn, nw, ns in [(16, 4, 3), (32, 4, 3), (64, 4, 2), (32, 8, 3), (16, 2, 3)]:
        fs[f"BN{bn}w{nw}s{ns}"] = lambda bn=bn, nw=nw, ns=ns: _w8gemv[(triton.cdiv(N, bn),)](x, wi, sw, y, N, K=K, G=G, BN=bn, num_warps=nw, num_stages=ns)
    t = med(fs, 40); b = min((v, k) for k, v in t.items() if k != "cublas")
    print(f"GEMV {N}x{K}: cuBLAS bf16 {t['cublas'] * 1000:.1f} us, int8 best {b[0] * 1000:.1f} us {b[1]} -> {t['cublas'] / b[0]:.2f}x", flush=True)
