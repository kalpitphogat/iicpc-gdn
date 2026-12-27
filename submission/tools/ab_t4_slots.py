"""Dev tool: conv1d_decode and gated_rmsnorm on a T4: the shared settings of newer GPUs against the T4 settings, three rounds."""
import sys, torch
sys.path.insert(0, ".")
import gdnk_kernels as K
from gdnbench.timing import L2Flush, Spin, interleaved
flush, spin = L2Flush(), Spin(0.3); d = "cuda"; bf = torch.bfloat16
def use(k, c, f):
    def g(r=0):
        K.SLOT_CFG[k] = c; y = f(); K.SLOT_CFG[k] = None; return y
    return g
w, wn = torch.randn(K.C, 4, device=d, dtype=bf), torch.randn(128, device=d)
for rnd in range(3):
    for B in (1, 4, 16, 32, 64):
        x, st = torch.randn(B, K.C, device=d, dtype=bf), torch.randn(B, K.C, 4, device=d, dtype=bf); f = lambda: K.conv1d_decode(x, st, w)
        t = interleaved({"old": use("conv_decode", (1024, 4), f), "new": use("conv_decode", None, f)}, prepare=None, flush=flush, spin=spin, min_reps=60, max_reps=60)
        a, b = t["old"]["median_ms"], t["new"]["median_ms"]; print(f"AB conv B={B}: {a * 1e3:.2f} -> {b * 1e3:.2f} us ({a / b:.3f}x)", flush=True)
    for N in (8192, 65536, 262144):
        x, z = torch.randn(N, 128, device=d, dtype=bf), torch.randn(N, 128, device=d, dtype=bf); f = lambda: K.gated_rmsnorm(x, z, wn, 1e-6)
        t = interleaved({"old": use("norm", (16, 2), f), "new": use("norm", None, f)}, prepare=None, flush=flush, spin=spin, min_reps=40, max_reps=40)
        a, b = t["old"]["median_ms"], t["new"]["median_ms"]; print(f"AB norm N={N}: {a * 1e3:.2f} -> {b * 1e3:.2f} us ({a / b:.3f}x)", flush=True)
