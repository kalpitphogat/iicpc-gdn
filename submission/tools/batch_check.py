"""Dev tool: do logits of the same rows change with batch size alone (no grouping)? Ours vs the base model."""
import sys, torch
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
from gdnbench.backbone import SlotBackbone
from gdnbench.slots import baseline_slots
import gdnk_backbone as G
W = load_weights(model_path(), "cuda", torch.bfloat16); dims = load_dims()
G.PREFILL_TOKENS = 10**9
torch.manual_seed(0)
ids = torch.randint(1000, 150000, (8, 512), device="cuda")
for name, bb in [("mine", G.Backbone(W, dims)), ("base", SlotBackbone(W, dims, baseline_slots()))]:
    a = bb.prefill(ids, 512).float()[:2]
    b = bb.prefill(ids[:2], 512).float()
    print(f"{name}: rows 0-1 in a batch of 8 vs a batch of 2: max |logit diff| {(a - b).abs().max().item():.3e}", flush=True)
    del bb; torch.cuda.empty_cache()
