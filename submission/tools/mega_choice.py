"""Dev tool: the load-time choice between the persistent kernel and the Triton decode, with the normal grid and a grid made slow on purpose."""
import sys, time, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
import gdnk_backbone as G, gdnk_mega as M
W, d = load_weights(model_path(), "cuda", torch.bfloat16), load_dims(); real, log, out = M.step_ms, [], {}
def spy(*a, **k):
    log.append(real(*a, **k)); return log[-1]
M.step_ms = spy; init = M.MegaB1.__init__
ids = torch.randint(1000, 150000, (1, 100), device="cuda"); nxt = torch.randint(1000, 150000, (20, 1), device="cuda")
for name, blocks in [("one block per SM", None), ("again", None), ("4 blocks", 4)]:
    M.MegaB1.__init__ = lambda self, bb, b=blocks: init(self, bb, blocks=b)
    log.clear(); torch.cuda.synchronize(); m0 = torch.cuda.memory_allocated(); t = time.time(); bb = G.Backbone(W, d); torch.cuda.synchronize(); t = time.time() - t
    out[name] = torch.stack([bb.prefill(ids, 130).float()] + [bb.decode(n).float() for n in nxt])
    print(f"CHOICE {name}: persistent {log[0]:.3f} ms, Triton {log[1]:.3f} ms -> {'persistent' if bb.mega is not None else 'Triton'}; load {t:.1f} s, {(torch.cuda.memory_allocated() - m0) / 2**30:.2f} GiB, "
          f"finite {torch.isfinite(out[name]).all().item()}, top-1 same as the first {(out[name].argmax(-1) == out['one block per SM'].argmax(-1)).float().mean().item():.3f}", flush=True)
    del bb; torch.cuda.empty_cache()
