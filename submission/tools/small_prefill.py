"""Dev tool: from how many tokens on the int8 x int8 products beat the decode products in prefill."""
import sys, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
import gdnk_backbone as G
bb = G.Backbone(load_weights(model_path(), "cuda", torch.bfloat16), load_dims())
def tm(f):
    torch.cuda.synchronize(); a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2)); a.record(); f(); b.record(); b.synchronize(); return a.elapsed_time(b)
for B, T in [(1, 1), (1, 8), (1, 16), (1, 32), (1, 64), (4, 16), (64, 1), (1, 96), (1, 128), (16, 8), (1, 192), (1, 256), (1, 512)]:
    x = torch.randint(1000, 150000, (B, T), device="cuda"); t = {0: [], 10 ** 9: []}
    for i in range(12):
        for k in t: G.SMALL_ROWS = k; t[k].append(tm(lambda: bb.prefill(x, T + 1)))
    a, b = (sorted(v[2:])[5] for v in t.values())
    print(f"SP B={B} T={T} ({B * T} tokens): int8 products {a:.3f} ms, decode products {b:.3f} ms ({a / b:.2f}x)", flush=True)
