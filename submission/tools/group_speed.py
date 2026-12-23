"""Dev tool: speed of the int8 products for group sizes 32 / 64 / 128, on 12 different copies of each weight (so nothing
stays in L2), interleaved; reports the sum over a model's worth of layers."""
import sys, itertools, torch, triton
sys.path.insert(0, ".")
import gdnk_quant as Q
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.62)
shapes = [(8224, 1024, 18), (7168, 1024, 24), (1024, 3584, 24), (1024, 2048, 18), (5120, 1024, 6), (1024, 4096, 6)]
def tm(f):
    torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); f(); b.record(); b.synchronize(); return a.elapsed_time(b)
def W(N, K, G):
    w = Q.QWeight.__new__(Q.QWeight); w.N, w.K = N, K; w.w = torch.randint(-127, 127, (N, K), device=dev, dtype=torch.int8); w.s = torch.rand(N, K // G, device=dev); return w
which = sys.argv[1]
tot = {}
for N, K, n in shapes + ([(248320, 1024, 1)] if which != "prefill" else []):
    c = min(n, 12)
    for G in (32, 64, 128):
        ws = [W(N, K, G) for _ in range(c)]
        if which == "prefill":
            M = 4096; q = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8); s = torch.rand(M, K // G, device=dev); y = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
            fs = {(bm, bn, nw, ns): (lambda bm=bm, bn=bn, nw=nw, ns=ns: [Q._gemm_w8a8[(triton.cdiv(M, bm), triton.cdiv(N, bn))](q, s, w.w, w.s, y, M, N, K=K, G=G, BM=bm, BN=bn, num_warps=nw, num_stages=ns) for w in ws])
                  for bm, bn, nw, ns in [(128, 64, 4, 3), (128, 64, 4, 4), (128, 128, 8, 3), (64, 64, 4, 4)]}
        elif which == "b32":
            M = 32; x = torch.randn(M, K, device=dev).bfloat16(); y = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
            fs = {(bn, nw, ns): (lambda bn=bn, nw=nw, ns=ns: [Q._gemm_w8[(triton.cdiv(N, bn), 1)](x, w.w, w.s, y, M, N, K=K, G=G, BM=32, BN=bn, num_warps=nw, num_stages=ns) for w in ws])
                  for bn, nw, ns in [(64, 4, 3), (32, 4, 3), (64, 4, 4), (32, 2, 4), (128, 8, 3)]}
        else:
            x = torch.randn(1, K, device=dev).bfloat16(); y = torch.empty(N, device=dev, dtype=torch.bfloat16)
            fs = {(bn, nw, ns): (lambda bn=bn, nw=nw, ns=ns: [Q._gemv_w8[(triton.cdiv(N, bn),)](x, w.w, w.s, y, N, K=K, G=G, BN=bn, num_warps=nw, num_stages=ns) for w in ws])
                  for bn, nw, ns in [(16, 4, 3), (32, 4, 3), (32, 8, 2), (64, 4, 1), (16, 2, 2)]}
        t = {}
        for k, f in fs.items():
            try: f(); f(); t[k] = min(tm(f) for _ in range(5)) / c * n
            except Exception as e: pass
        b = min((v, k) for k, v in t.items()); tot[G] = tot.get(G, 0) + b[0]
        print(f"SPEED {which} {N}x{K} G={G}: {b[0]:.3f} ms per model pass {b[1]}", flush=True)
        del ws
print(f"SPEED {which} TOTAL " + "  ".join(f"G={g}: {v:.2f} ms" for g, v in tot.items()), flush=True)
