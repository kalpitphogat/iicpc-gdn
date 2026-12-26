"""Dev tool: merged batch-1 decode vs the current one: logits over 40 steps, kernel count, time, launch-setting search."""
import sys, copy, itertools, json, time, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
import gdnk_backbone as G, gdnk_b1 as M
torch.cuda.set_per_process_memory_fraction(0.6); bb = G.Backbone(load_weights(model_path(), "cuda", torch.bfloat16), load_dims())
toks = json.load(open("tools/wiki_tokens.json")); x = torch.tensor([toks[:620]], device="cuda"); T = 512
def tm(f):
    torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); f(); b.record(); b.synchronize(); return a.elapsed_time(b)
def make(merged):
    G.MERGED_B1 = merged; m = copy.copy(bb); m.st = None; m.prefill(x[:, :T], T + 60); return m, [m.decode(x[:, T + j]) for j in range(40)]
MODE = next((v for v in sys.argv if v in ("all", "norm", "gdn")), "all")
(a, la), (b, lb) = make(False), make(MODE)
print(f"B1 {MODE} logits: max |diff| {max((p.float() - q.float()).abs().max().item() for p, q in zip(la, lb)):.3f}, same top-1 {sum(torch.equal(p.argmax(-1), q.argmax(-1)) for p, q in zip(la, lb))}/40", flush=True)
def step(m):
    m.st.n.zero_(); m.st.pos.fill_(T)
    for f in (False,) * 7 + (True,): m.st.graphs[f][0].replay()
def ab(p, q, n=15):
    r = ([], [])
    for i in range(n):
        for j in ((0, 1) if i % 2 else (1, 0)): r[j].append(tm(lambda: step((p, q)[j])) / 8)
    return sorted(r[0])[n // 2], sorted(r[1])[n // 2]
u, v = ab(a, b); print(f"B1 {MODE} time: current {u:.3f} ms, merged {v:.3f} ms -> {u / v:.3f}x", flush=True)
end = time.time() + float(sys.argv[1]) if len(sys.argv) > 1 else 0; best = b
for kind, cands in ([] if MODE == "norm" else [("gdn_warps", [4, 16])]) + ([] if MODE == "gdn" else [(k, list(itertools.product((8, 16, 32, 64), (2, 4, 8), (1, 2, 3)))) for k in ("gu", "proj", "head")]):
    for c in cands:
        if time.time() > end or c == M.CFG[kind]: continue
        old = M.CFG[kind]; M.CFG[kind] = c
        try:
            m, _ = make(MODE); p, q = ab(best, m, 7)
            if q < .992 * p: p, q = ab(best, m, 25)
            if q < .992 * p: best = m; print(f"B1 {MODE} {kind} {old} -> {c}: {q:.3f} ms ({p / q:.3f}x)", flush=True); continue
        except Exception as e: print(f"B1 {MODE} skip {kind} {c} {type(e).__name__}", flush=True)
        M.CFG[kind] = old
u, v = ab(a, best, 31); print(f"B1 {MODE} RESULT current {u:.3f} ms, merged {v:.3f} ms -> {u / v:.3f}x, settings {json.dumps(M.CFG)}", flush=True)
