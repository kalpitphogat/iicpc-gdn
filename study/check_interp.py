"""Run the SUBMISSION'S OWN Triton kernels on the CPU with Triton's interpreter, against kit/gdnbench/reference.py.
usage: python study/check_interp.py [path/to/submission]      needs torch, triton 3.6, numpy < 2.4; no GPU, no model.
Limits: small shapes only; no threads or shared-memory limits are modelled; the interpreter's tl.dot is wrong for bf16
operands, so gdn_prefill is run with fp32 operands (mat=float32, dt=float32), not with the GPU's bf16 ones.
bf16 outputs differ from the reference by about 4e-3 here (one rounding step); on a GPU the score files show ~1e-5."""
import os, sys
os.environ["TRITON_INTERPRET"] = "1"
import torch
CAP = [(8, 9)]
torch.cuda.get_device_capability = lambda *a: CAP[0]          # this process only
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(here, "..", "submission"))
sys.path.insert(0, os.path.join(here, "..", "kit"))
import triton.language as tl
import gdnk_kernels as K, gdnk_prefill as P, gdnk_lazy as Z
from gdnbench import reference as R
torch.manual_seed(0)
r = lambda *s: torch.randn(*s).bfloat16()
e = lambda x, y: f"{((x.double() - y.double()).norm() / y.double().norm()).item():.1e}"

w = r(6144, 4)
for B, T in [(1, 1), (2, 3)]:
    x = r(B, T, 6144)
    o, s = K.conv1d_prefill(x, w); ro, rs = R.conv1d_prefill(x, w)
    print(f"conv1d_prefill {B}x{T}: y {e(o, ro)}  state exact {torch.equal(s, rs)}", flush=True)
x, s = r(3, 6144), r(3, 6144, 4); s2 = s.clone()
o = K.conv1d_decode(x, s, w); ro = R.conv1d_decode(x, s2, w)
print(f"conv1d_decode B=3: y {e(o, ro)}  state exact {torch.equal(s, s2)}", flush=True)
x, z, nw = r(17, 128), r(17, 128), torch.rand(128)
print("gated_rmsnorm N=17:", e(K.gated_rmsnorm(x, z, nw, 1e-6), R.gated_rmsnorm(x, z, nw, 1e-6)), flush=True)
A, dt = torch.rand(16), torch.rand(16)
q, a, b = r(2, 6144), r(2, 16), r(2, 16); S = torch.randn(2, 16, 128, 128) * .1; S2 = S.clone()
o = K.gdn_decode(q, a, b, A, dt, S); ro = R.gdn_decode(q, a, b, A, dt, S2)
print(f"gdn_decode B=2: o {e(o, ro)}  state {e(S, S2)}", flush=True)

S, S2 = torch.randn(1, 16, 128, 128) * .1, None; S2 = S.clone()
hist, n, pending, worst = Z.History(1, "cpu"), torch.zeros(1, dtype=torch.int32), 0, 0.0
for t in range(10):
    q, a, b = r(1, 6144), r(1, 16), r(1, 16); flush = pending == Z.PERIOD - 1
    o = Z.gdn_decode_lazy(q, a, b, 16, A, dt, S, hist, n, flush); ro = R.gdn_decode(q, a, b, A, dt, S2)
    worst = max(worst, float(e(o, ro)))
    n.zero_() if flush else n.add_(1); pending = 0 if flush else pending + 1
    if flush: print(f"gdn_decode_lazy, state after the write-back at step {t + 1}: {e(S, S2)}", flush=True)
print(f"gdn_decode_lazy, worst o error over 10 steps: {worst:.1e}", flush=True)

for cap, B, T in [((8, 9), 1, 37), ((8, 9), 1, 70), ((7, 5), 2, 37)]:
    CAP[0] = cap
    q, a, b = r(B, T, 6144), r(B, T, 16), r(B, T, 16); S = torch.zeros(B, 16, 128, 128)
    o = P.gdn_prefill_wy(q, a, b, 16, A, dt, S, mat=torch.float32, dt=tl.float32)
    ro, rs = R.gdn_prefill(q, a, b, A, dt)
    print(f"gdn_prefill {B}x{T} (chunk {32 if cap >= (8, 0) else 16}, fp32 operands): o {e(o, ro)}  state {e(S, rs)}", flush=True)
