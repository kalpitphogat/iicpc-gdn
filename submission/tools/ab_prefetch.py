"""Dev tool: how much of the next weight matrix to prefetch in decode, timed on whole steps (8 graph replays, alternating)."""
import sys, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
import gdnk_backbone as G, gdnk_quant as Q
bb = G.Backbone(load_weights(model_path(), "cuda", torch.bfloat16), load_dims())
for B, T in [(2, 256), (8, 256), (16, 256), (32, 256), (64, 128)]:
    ids = torch.randint(1000, 150000, (B, T), device="cuda"); nxt = ids[:, 0].clone(); st, t, ref = {}, {}, None
    for c in [(0, 0, 0), (32, 4, 0), (32, 16, 0), (32, 4, 1), (32, 16, 1), (16, 32, 0), (16, 32, 1), (64, 16, 1)]:
        Q.CFG["prefetch"] = (c[:2], c[:2]); G.PF_STATE = bool(c[2]); bb.st = None; bb.prefill(ids, T + 400)
        l = [bb.decode(nxt) for _ in range(8)][-1]; ref = l if ref is None else ref
        if not torch.equal(l, ref): print("PF WRONG", c)
        st[c] = bb.st; t[c] = []
    for i in range(10):
        for c in (list(st) if i % 2 else list(st)[::-1]):
            bb.st = st[c]; torch.cuda.synchronize(); a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2)); a.record()
            for _ in range(16): bb.decode(nxt)
            b.record(); b.synchronize(); t[c].append(a.elapsed_time(b) / 16)
    m = {c: sorted(v)[5] for c, v in t.items()}
    print(f"PF B={B}: none {m[(0, 0, 0)]:.3f} ms; " + ", ".join(f"{c[0] * c[1] * 4 / 1024:g} MB ({c[0]}x{c[1]}{'+S' if c[2] else ''}) {m[c]:.3f} ({m[(0, 0, 0)] / m[c]:.3f}x)" for c in m if c[0]), flush=True)
    st.clear(); bb.st = None; torch.cuda.empty_cache()
