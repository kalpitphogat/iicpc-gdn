"""Dev tool (not part of the submission): decode GEMM options (small M) on the model's shapes."""
import torch, triton, torch.nn.functional as F
dev = "cuda"
shapes = [(8224, 1024, 18, "gdn proj"), (7168, 1024, 24, "gate+up"), (1024, 3584, 24, "down"), (1024, 2048, 18, "gdn out"),
          (5120, 1024, 6, "attn proj"), (1024, 4096, 6, "attn o"), (248320, 1024, 1, "lm head")]
for M in [1, 32]:
    tot = {}
    for N, K, n, name in shapes:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        W = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
        Wt = W.t().contiguous()
        r = {"F.linear": triton.testing.do_bench(lambda: F.linear(x, W)),
             "x@Wt": triton.testing.do_bench(lambda: x @ Wt),
             "mm(W,xT)": triton.testing.do_bench(lambda: torch.mm(W, x.t()))}
        gbps = {k: N * K * 2 / v / 1e6 for k, v in r.items()}
        print(f"M={M:2d} {name:9s}: " + "  ".join(f"{k} {v*1000:.1f}us ({gbps[k]:.0f} GB/s)" for k, v in r.items()), flush=True)
        for k, v in r.items(): tot[k] = tot.get(k, 0) + v * n
    print(f"M={M} per-step totals (ms):", {k: round(v, 3) for k, v in tot.items()}, flush=True)
