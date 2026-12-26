"""Test of the WMMA scan draft: errors against the reference, and interleaved time against the submission.
  on a T4:      python experiments/wy_t4_test.py            (from the submission folder, gdnbench importable)
  without GPU:  python experiments/wy_t4_test.py --emu      (Triton interpreter + cpu_emu; needs g++ >= 13; small shapes)
"""
import ctypes, os, subprocess, sys, tempfile
EMU = "--emu" in sys.argv
if EMU:
    os.environ["TRITON_INTERPRET"] = "1"
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.dirname(here), os.path.join(here, "..", "..", "kit")]
import torch
if EMU:
    torch.cuda.get_device_capability = lambda *a: (7, 5)           # this process only
import wy_t4 as W
from gdnbench import reference as R

dev = "cpu" if EMU else "cuda"
torch.manual_seed(0)
r = lambda *s: torch.randn(*s, device=dev).bfloat16()
LIM = [(1.5e-2, 3e-2), (1.5e-2, 2.5e-2)]                             # settings.TOLERANCES["gdn_prefill"]


def errs(x, y):
    x, y = x.double(), y.double()
    return (x - y).norm().item() / y.norm().item(), (x - y).abs().max().item() / y.abs().max().item()


lib = None
if EMU:
    so = os.path.join(tempfile.mkdtemp(), "emu.so")
    subprocess.run(["g++", "-O2", "-std=c++23", "-fPIC", "-shared", "-pthread", "-I", os.path.join(here, "cpu_emu"), "-x", "c++",
                    os.path.join(here, "cpu_emu", "emu.cpp"), "-o", so], check=True)
    lib = ctypes.CDLL(so)

bad = 0
shapes = [(1, 1), (1, 16), (2, 37)] if EMU else [(1, 1), (2, 37), (1, 64), (3, 1000), (1, 4096), (4, 2048), (1, 16384), (64, 4096)]
for B, T in shapes:
    q, a, b = r(B, T, 6144), r(B, T, 16), r(B, T, 16)
    A, dt = torch.rand(16, device=dev), torch.rand(16, device=dev)
    S = torch.empty(B, 16, 128, 128, device=dev)
    if (B, T) == (64, 4096):                                        # the reference needs too much memory: smoke run only
        o = W.gdn_prefill_t4(q, a, b, 16, A, dt, S)
        print(f"WYT4 {B}x{T}: finite {bool(torch.isfinite(o.float()).all() and torch.isfinite(S).all())}", flush=True)
        continue
    ro, rs = R.gdn_prefill(q, a, b, A, dt)
    o = W.gdn_prefill_t4(q, a, b, 16, A, dt, S, lib=lib)
    (eo, mo), (es, ms) = errs(o, ro), errs(S, rs)
    ok = eo <= LIM[0][0] and mo <= LIM[0][1] and es <= LIM[1][0] and ms <= LIM[1][1]
    bad += not ok
    print(f"WYT4 {B}x{T}: o rel_l2 {eo:.1e} max_rel {mo:.1e}  state {es:.1e} {ms:.1e}  {'ok' if ok else 'FAIL'}", flush=True)

# correlated keys (L far from zero, as in real text), almost no decay, large values
for B, T in ([(1, 96)] if EMU else [(1, 96), (2, 4096)]):
    q, v = r(B, T, 2048), r(B, T, 2048) * 8
    k = (torch.randn(B, 1, 2048, device=dev) * 3 + torch.randn(B, T, 2048, device=dev)).bfloat16()
    qkv = torch.cat([q, k, v], -1)
    a, b = r(B, T, 16) - 6, r(B, T, 16) + 3
    A, dt = torch.zeros(16, device=dev), torch.zeros(16, device=dev)
    S = torch.empty(B, 16, 128, 128, device=dev)
    ro, rs = R.gdn_prefill(qkv, a, b, A, dt)
    o = W.gdn_prefill_t4(qkv, a, b, 16, A, dt, S, lib=lib)
    (eo, mo), (es, ms) = errs(o, ro), errs(S, rs)
    ok = eo <= LIM[0][0] and mo <= LIM[0][1] and es <= LIM[1][0] and ms <= LIM[1][1]
    bad += not ok
    print(f"WYT4 correlated {B}x{T}: o rel_l2 {eo:.1e} max_rel {mo:.1e}  state {es:.1e} {ms:.1e}  {'ok' if ok else 'FAIL'}", flush=True)

if not EMU:
    import gdnk_prefill as P
    def tm(f):
        torch.cuda.synchronize(); x, y = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        x.record(); f(); y.record(); y.synchronize(); return x.elapsed_time(y)
    for B, T in [(1, 4096), (4, 2048), (1, 16384), (8, 512)]:
        q, a, b = r(B, T, 6144), r(B, T, 16), r(B, T, 16)
        A, dt = torch.rand(16, device=dev), torch.rand(16, device=dev)
        S = torch.empty(B, 16, 128, 128, device=dev)
        fs = [lambda: P.gdn_prefill_wy(q, a, b, 16, A, dt, S), lambda: W.gdn_prefill_t4(q, a, b, 16, A, dt, S)]
        t = [[], []]
        for f in fs: f()
        for i in range(11):
            for j in ((0, 1) if i % 2 else (1, 0)): t[j].append(tm(fs[j]))
        u, v = (sorted(x)[5] for x in t)
        print(f"WYT4 time {B}x{T}: current {u:.3f} ms, wmma {v:.3f} ms -> {u / v:.2f}x", flush=True)
print(f"WYT4 failures: {bad}")
