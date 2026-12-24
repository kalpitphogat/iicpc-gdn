"""Dev tool: decode step and prefill time with fp32 vs fp16 weight scales, alternating."""
import sys, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
import gdnk_backbone as G, gdnk_quant as Q
torch.cuda.set_per_process_memory_fraction(0.7)
W = load_weights(model_path(), "cuda", torch.bfloat16); d = load_dims(); m = {}
for n, t in (("fp32", torch.float32), ("fp16", torch.float16)): Q.SCALE_DT = t; m[n] = G.Backbone(W, d)
def tm(f):
    torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); f(); b.record(); b.synchronize(); return a.elapsed_time(b)
for B, T in ((1, 512), (32, 256)):
    x = torch.randint(1000, 150000, (B, T), device="cuda"); r = {k: [] for k in m}
    for bb in m.values(): bb.prefill(x, T + 40); [bb.decode(x[:, 0]) for _ in range(3)]
    for i in range(41):
        for k in (m if i % 2 else reversed(list(m))): r[k].append(tm(lambda: [m[k].st.graphs[False][0].replay() for _ in range(4)]) / 4); m[k].st.n.zero_(); m[k].st.pos.fill_(T)
    a, b = (sorted(r[k])[20] for k in ("fp32", "fp16")); print(f"SCALE B={B}: fp32 {a:.3f} ms, fp16 {b:.3f} ms -> {a / b:.3f}x", flush=True)
