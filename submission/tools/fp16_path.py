"""Dev tool: the path of GPUs without bf16 tensor cores, forced on any GPU, against the base model on the development set."""
import sys, json, os, torch, torch.nn.functional as F
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
from gdnbench.backbone import SlotBackbone
from gdnbench.slots import baseline_slots
import gdnk_backbone as G, gdnk_kernels as K, gdnk_prefill as P
W, d = load_weights(model_path(), "cuda", torch.bfloat16), load_dims(); toks = json.load(open("tools/wiki_tokens.json"))
base = SlotBackbone(W, d, baseline_slots()); G._use_fp16 = lambda dev: True
wy = G.gdn_prefill_wy
G.gdn_prefill_wy = lambda *a, **k: wy(*a, mat=torch.float16, dt=P.tl.float16, cfg=P.CFG[False], **k)
sdpa = F.scaled_dot_product_attention
def efficient(*a, **k):
    if a[0].dtype != torch.float16: return sdpa(*a, **k)              # the base model
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION): return sdpa(*a, **k)
F.scaled_dot_product_attention = efficient
bb = G.Backbone(W, d); assert bb.dt == torch.float16 and bb.mega is None; ok = n = bad = 0; kl = 0.0; o = 0
for B, T, D in [(1, 1, 40), (1, 3, 20), (1, 512, 60), (2, 33, 20), (3, 100, 20), (8, 512, 12), (16, 65, 20), (32, 256, 20), (1, 4096, 10), (5, 1000, 10), (64, 17, 9)]:
    x = torch.tensor([toks[o + i * (T + D):o + (i + 1) * (T + D)] for i in range(B)], device="cuda"); o += 977; k0 = n0 = 0
    for j in range(D):
        a, b = (m.prefill(x[:, :T], T + D) if j == 0 else m.decode(x[:, T + j - 1]) for m in (base, bb))
        assert b.dtype == torch.float16; bad += not torch.isfinite(b).all().item()
        k0 += (a.gather(-1, b.argmax(-1)[:, None])[:, 0] == a.max(-1).values).sum().item(); n0 += B
        lp = F.log_softmax(a.float(), -1); kl += (lp.exp() * (lp - F.log_softmax(b.float(), -1))).sum().item()
    print(f"FP16 B={B} T={T}: {k0}/{n0}", flush=True); ok += k0; n += n0
print(f"FP16 total top-1 {ok / n:.4f} over {n}, KL {kl / n:.2e}, non-finite steps {bad}")
