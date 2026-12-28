"""Dev tool (T4): decode with OPT["attn"] = "split" against "blas": same logits, time per step for several shapes."""
import sys, json, time, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
import gdnk_backbone as G, gdnk_t4 as T4
if torch.cuda.get_device_capability() >= (8, 0): G._use_fp16 = lambda dev: True
W, d = load_weights(model_path(), "cuda", torch.bfloat16), load_dims(); toks = json.load(open("tools/wiki_tokens.json"))
N = 65
for B, T in [(1, 512), (1, 4000), (4, 256), (8, 512), (32, 256), (32, 2000), (64, 256)]:
    x = torch.tensor([toks[i * 1000 % 40000:i * 1000 % 40000 + T + N] for i in range(B)], device="cuda"); ms, out = {}, {}
    for name in ("split", "blas"):
        T4.OPT["attn"] = name; bb = G.Backbone(W, d); best = []
        for r in range(4):
            bb.prefill(x[:, :T], T + N); L = [bb.decode(x[:, T]).float().clone()]; torch.cuda.synchronize(); t = time.perf_counter()
            for j in range(1, N - 1):
                l = bb.decode(x[:, T + j])
            torch.cuda.synchronize(); best.append((time.perf_counter() - t) / (N - 2) * 1e3); L.append(l.float().clone())
        ms[name] = min(best); out[name] = torch.stack(L); del bb; torch.cuda.empty_cache()
    a, b = out["split"], out["blas"]
    print(f"ATT B={B} T={T}: split {ms['split']:.2f} ms, blas {ms['blas']:.2f} ms ({ms['split'] / ms['blas']:.2f}x), logits differ {((a - b).norm() / a.norm()).item():.1e}, same top-1 {(a.argmax(-1) == b.argmax(-1)).float().mean().item():.3f}, finite {bool(torch.isfinite(b).all())}", flush=True)
