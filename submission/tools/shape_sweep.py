"""Dev tool: speedup over the baseline backbone across the allowed batch sizes and lengths, not only the published scenarios.
args: prefill | decode"""
import sys, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
from gdnbench.backbone import SlotBackbone
from gdnbench.slots import baseline_slots
from gdnk_backbone import Backbone
torch.cuda.set_per_process_memory_fraction(0.9); torch.manual_seed(0)
W = load_weights(model_path(), "cuda", torch.bfloat16); dims = load_dims()
base, mine = SlotBackbone(W, dims, baseline_slots()), Backbone(W, dims)
def tm(f):
    torch.cuda.synchronize(); a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2)); a.record(); f(); b.record(); b.synchronize(); return a.elapsed_time(b)
med = lambda v: sorted(v)[len(v) // 2]
r = lambda *s: torch.randint(1000, 150000, s, device="cuda")
def line(kind, B, T, tb, ts): print(f"SHAPE {kind} B={B:2d} T={T:4d}: baseline {med(tb):8.2f}  ours {med(ts):7.3f} ms  {med(tb) / med(ts):5.2f}x", flush=True)
if "prefill" in sys.argv:
    for B, T in [(1, 1), (1, 16), (1, 128), (1, 512), (1, 1024), (1, 2048), (2, 1024), (4, 256), (4, 2048), (8, 64), (16, 128), (16, 512), (32, 64), (32, 256), (64, 16), (64, 128)]:
        x = r(B, T); n = 4 if B * T > 2048 else 8
        t = [[], []]
        for i in range(n):
            for j, m in enumerate((base, mine)): t[j].append(tm(lambda: m.prefill(x, T + 1)))
        line("prefill", B, T, t[0][1:], t[1][1:]); base.cache = None
if "decode" in sys.argv:
    for B, T in [(1, 16), (1, 512), (1, 3000), (2, 512), (3, 256), (4, 512), (8, 256), (16, 256), (16, 1000), (24, 256), (32, 256), (48, 128), (64, 128)]:
        x, y = r(B, T), r(B); t = [[], []]
        for m in (base, mine): m.prefill(x, T + 40)
        for i in range(27):
            for j, m in enumerate((base, mine)): t[j].append(tm(lambda: m.decode(y)))
        line("decode ", B, T, t[0][3:], t[1][3:]); base.cache = None
