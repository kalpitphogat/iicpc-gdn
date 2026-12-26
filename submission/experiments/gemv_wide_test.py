"""Test of the wide-load int8 matrix-vector draft.
  on a GPU:     python experiments/gemv_wide_test.py [seconds]   (needs the model; from the submission folder)
  without GPU:  python experiments/gemv_wide_test.py --emu       (Triton interpreter; kernel correctness only)
GPU run: (1) each shape inside a CUDA graph, submission kernel against settings of the draft; (2) the whole batch-1
decode step with the best settings patched in (this process only), with logits compared."""
import itertools, json, os, sys, time
EMU = "--emu" in sys.argv
if EMU:
    os.environ["TRITON_INTERPRET"] = "1"
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.dirname(here), os.path.join(here, "..", "..", "kit")]
import torch
if EMU:
    torch.cuda.get_device_capability = lambda *a: (8, 9)
import gdnk_quant as Q, gemv_wide as V

dev = "cpu" if EMU else "cuda"
torch.manual_seed(0)
rel = lambda x, y: ((x.double() - y.double()).norm() / y.double().norm()).item()

# 1. correctness: against the same int8 weights applied in fp64
for N, K in ([(64, 2048), (40, 3584)] if EMU else [(1024, 2048), (1024, 3584)]):
    W = Q.QWeight(torch.randn(N, K, device=dev).bfloat16())
    x = torch.randn(1, K, device=dev).bfloat16()
    exact = (x.double() @ (W.w.double() * (W.s.double() / W.mul).repeat_interleave(Q.GROUP, 1)).T)
    for NG in (2, 4):
        print(f"GEMVW err {N}x{K} groups={NG}: draft {rel(V.gemv(x, W, (32, NG, 4, 2)), exact):.1e}", flush=True)
    if EMU:
        print(f"GEMVW err {N}x{K}: submission _gemv_w8 {rel(Q.matmul(x, W, True), exact):.1e}", flush=True)
if EMU:
    sys.exit(0)


def tm(f):
    torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); f(); b.record(); b.synchronize(); return a.elapsed_time(b)


def graph_of(f, reps=8):
    f()                                                            # compile outside the capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        keep = [f() for _ in range(reps)]
    return g, keep


def median_us(g, n=15, reps=8):
    return sorted(tm(g.replay) for _ in range(n))[n // 2] / reps * 1000


end = time.time() + float(sys.argv[1]) if len(sys.argv) > 1 else time.time() + 900
for N, K in list(V.CFG):
    W = Q.QWeight(torch.randn(N, K, device=dev).bfloat16())
    x = torch.randn(1, K, device=dev).bfloat16()
    base = graph_of(lambda: Q.matmul(x, W, True))
    floor = N * K * (1 + 2 / 64) / 288e9 * 1e6                     # RTX 4060 Ti bandwidth
    best = (1e9, None)
    for c in itertools.product((8, 16, 32, 64), (1, 2, 4), (4, 8), (2, 3, 4)):
        if time.time() > end: break
        try:
            gr = graph_of(lambda: V.gemv(x, W, c)); t = median_us(gr[0])
        except Exception as e:
            print(f"GEMVW skip {c} {type(e).__name__}", flush=True); continue
        if t < best[0]: best = (t, c)
    print(f"GEMVW {N}x{K}: submission {median_us(base[0]):.2f} us, best draft {best[0]:.2f} us {best[1]}, floor {floor:.2f} us", flush=True)
    V.CFG[(N, K)] = best[1]

from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
import gdnk_backbone as G
bb = G.Backbone(load_weights(model_path(), "cuda", torch.bfloat16), load_dims())
ids = torch.randint(1000, 150000, (1, 512 + 41), device="cuda"); T = 512
runs = {}
for name, fn in (("current", Q.matmul), ("wide", V.matmul)):
    G.matmul = fn                                                   # dev tool only: patched in this process
    bb.st = None; bb.prefill(ids[:, :T], T + 41)
    logits = [bb.decode(ids[:, T + j]).float() for j in range(40)]
    runs[name] = (bb.st, logits)
same = sum(torch.equal(p.argmax(-1), q.argmax(-1)) for p, q in zip(runs["current"][1], runs["wide"][1]))
diff = max((p - q).abs().max().item() for p, q in zip(runs["current"][1], runs["wide"][1]))


def step(st):
    st.n.zero_(); st.pos.fill_(T)
    for f in (False,) * 7 + (True,): st.graphs[f][0].replay()


t = {"current": [], "wide": []}
for i in range(15):
    for name in (("current", "wide") if i % 2 else ("wide", "current")):
        t[name].append(tm(lambda: step(runs[name][0])) / 8)
u, v = (sorted(t[n])[7] for n in ("current", "wide"))
print(f"GEMVW step: current {u:.3f} ms, wide {v:.3f} ms -> {u / v:.3f}x; logits max |diff| {diff:.3f}, same top-1 {same}/40; "
      f"settings {json.dumps({f'{n}x{k}': c for (n, k), c in V.CFG.items()})}", flush=True)
