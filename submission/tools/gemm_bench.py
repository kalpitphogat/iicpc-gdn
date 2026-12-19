"""Dev tool (not part of the submission): prefill GEMM options on the model's shapes."""
import sys, torch, triton, torch.nn.functional as F
dev = "cuda"
shapes = [(8224, 1024, "gdn proj"), (7168, 1024, "gate+up"), (1024, 3584, "down"), (1024, 2048, "gdn out"), (5120, 1024, "attn proj"), (1024, 4096, "attn o")]
for M in [4096]:
    tot = {}
    for N, K, name in shapes:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        W = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
        Wt = W.t().contiguous()
        r = {}
        r["F.linear(x,W)"] = triton.testing.do_bench(lambda: F.linear(x, W))
        r["x@Wt (K,N)"] = triton.testing.do_bench(lambda: x @ Wt)
        r["mm(W,x.T).T"] = triton.testing.do_bench(lambda: torch.mm(W, x.t()))
        fl = 2 * M * N * K
        print(f"M={M} {name:9s} N={N} K={K}: " + "  ".join(f"{k} {v:.3f}ms ({fl/v/1e9:.0f} TF)" for k, v in r.items()), flush=True)
        for k, v in r.items(): tot[k] = tot.get(k, 0) + v
    print("totals:", {k: round(v, 3) for k, v in tot.items()})
