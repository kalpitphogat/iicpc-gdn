"""Dev tool (not part of the submission): where does the backbone spend its time?"""
import sys, torch
sys.path.insert(0, ".")
from torch.profiler import profile, ProfilerActivity
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
from gdnk_backbone import Backbone

W = load_weights(model_path(), "cuda", torch.bfloat16)
bb = Backbone(W, load_dims())
g = torch.Generator(device="cuda").manual_seed(0)

def prof(name, fn, reps=3):
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    ev = p.key_averages()
    tot = sum(e.device_time_total for e in ev if e.device_time_total > 0 and e.key and not e.key.startswith("cuda"))
    print(f"==== {name}: kernels {sum(e.count for e in ev if e.device_time_total > 0) // reps} GPU time per rep {tot / reps / 1000:.2f} ms")
    for e in sorted(ev, key=lambda e: -e.device_time_total)[:14]:
        if e.device_time_total > 0:
            print(f"  {e.device_time_total / reps / 1000:8.3f} ms  {100 * e.device_time_total / tot:5.1f}%  x{e.count // reps:<5d} {e.key[:90]}")

for B, T in [(1, 4096), (8, 512)]:
    ids = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
    prof(f"prefill B={B} T={T}", lambda: bb.prefill(ids, T))
ids = torch.randint(1000, 150000, (32, 256), generator=g, device="cuda"); nxt = ids[:, 0].clone()
bb.prefill(ids, 256 + 128); st = bb.st
def steps():
    for i in range(8): bb.triton_step(st, i == 7)
prof("decode B=32, 8 eager steps (one with write-back)", steps)
