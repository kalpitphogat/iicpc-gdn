"""Dev tool: deferred-write gdn_decode vs the in-place kernel over 40 steps (outputs, final state) and per-step time."""
import sys, torch
sys.path.insert(0, ".")
import gdnk_kernels as K, gdnk_lazy as Z
dev = "cuda"; torch.manual_seed(0)
def tm(f, n=1):
    torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); f(); b.record(); b.synchronize(); return a.elapsed_time(b)
for B in (1, 32, 64):
    A, dt = torch.rand(16, device=dev) - 2, torch.rand(16, device=dev)
    S1 = [torch.randn(B, 16, 128, 128, device=dev) * .1 for _ in range(18)]; S2 = [s.clone() for s in S1]; hs = [Z.History(B, dev) for _ in S1]
    n = torch.zeros(1, device=dev, dtype=torch.int32); worst = 0; t1, t2 = [], []
    for t in range(40):
        q, a, b = (torch.randn(B, c, device=dev).bfloat16() for c in (K.C, 16, 16)); fl = t % Z.PERIOD == Z.PERIOD - 1; r = {}
        t1.append(tm(lambda: r.__setitem__(0, [K.gdn_decode(q, a, b, A, dt, s) for s in S1])))
        t2.append(tm(lambda: r.__setitem__(1, [Z.gdn_decode_lazy(q, a, b, 16, A, dt, s, h, n, fl) for s, h in zip(S2, hs)])))
        n.zero_() if fl else n.add_(1)
        worst = max(worst, max(((x.float() - y.float()).norm() / x.float().norm()).item() for x, y in zip(r[0], r[1])))
    es = max(((x - y).norm() / x.norm()).item() for x, y in zip(S1, S2)); f = lambda t: sum(t[8:]) / len(t[8:])
    print(f"LAZY B={B}: out rel err {worst:.1e}, state rel err {es:.1e}; 18 layers mean per step {f(t1):.3f} -> {f(t2):.3f} ms ({f(t1) / f(t2):.2f}x)", flush=True)
