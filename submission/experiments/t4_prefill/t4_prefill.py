"""gdn_prefill with the CUDA scan of t4_scan.cu after the current first stage (_wy_prep). UNTESTED ON GPU.

    python t4_prefill.py          on a GPU: errors against the reference and times against the current kernel (about a minute)
    python t4_prefill.py --cpu    the scan on the CPU emulator, with the first stage in plain PyTorch, against the reference
"""
import ctypes
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [SUB, os.path.join(os.path.dirname(SUB), "kit")]
H, D, BT = 16, 128, 16
_lib = None


def lib(cpu):
    global _lib
    if _lib is None and cpu:
        so = os.path.join(HERE, ".build", "t4_emu.so")
        os.makedirs(os.path.dirname(so), exist_ok=True)
        subprocess.run(["g++", "-O2", "-march=native", "-std=c++17", "-shared", "-fPIC", "-fno-strict-aliasing", "-Wno-unknown-pragmas",
                        "-DMEGA_HOST", "-x", "c++", "-o", so, os.path.join(HERE, "t4_scan.cu")], check=True)
        _lib = ctypes.CDLL(so)
    elif _lib is None:
        from gdnbench.cuda import load_cuda
        _lib = load_cuda([os.path.join(HERE, "t4_scan.cu")], name="t4_scan")
    return _lib


def prep_gpu(qkv, a, b, AS, A_log, dt_bias):
    from gdnk_prefill import CFG, _wy_prep
    B, T, _ = qkv.shape
    NC, dev = -(-T // BT), qkv.device
    n = B * H * NC
    e = lambda *s: torch.empty(*s, device=dev, dtype=torch.float32)
    Ti, at, tmp, f, cd = e(n, BT, BT), e(n, BT, BT), e(n, BT, BT), e(n, 4, BT), e(n)
    _wy_prep[(NC, B * H)](qkv, a, b, A_log, dt_bias, Ti, at, f, cd, tmp, T, NC, AS, HH=H, DD=D, BT=BT, NB=1,
                          num_warps=CFG[False]["pw"], num_stages=1)
    return Ti, at, f, cd


def prep_cpu(qkv, a, b, AS, A_log, dt_bias):
    """The outputs of _wy_prep, from the formulas in gdnk_prefill.py."""
    B, T, _ = qkv.shape
    NC = -(-T // BT)
    pad = lambda x: torch.nn.functional.pad(x.float(), (0, 0, 0, NC * BT - T))
    q, k, _ = pad(qkv).view(B, NC, BT, 3, H, D).permute(3, 0, 4, 1, 2, 5)              # [B, H, NC, BT, D]
    nq, nk = torch.rsqrt(q.square().sum(-1) + 1e-6) / D ** 0.5, torch.rsqrt(k.square().sum(-1) + 1e-6)
    m = pad(torch.ones(B, T, H)).view(B, NC, BT, H).permute(0, 3, 1, 2)
    g = -A_log.exp()[:, None, None] * torch.nn.functional.softplus(pad(a).view(B, NC, BT, H).permute(0, 3, 1, 2) + dt_bias[:, None, None]) * m
    beta = torch.sigmoid(pad(b).view(B, NC, BT, H).permute(0, 3, 1, 2)) * m
    gc, gl = g.cumsum(-1), g.sum(-1)
    decay = torch.exp(gc[..., :, None] - gc[..., None, :]).tril()
    kn = k * nk[..., None]
    at = (q * nq[..., None]) @ kn.mT * decay
    Ti = torch.linalg.inv(torch.eye(BT) + (kn @ kn.mT * beta[..., None] * decay).tril(-1)).tril()
    f = torch.stack([nq * gc.exp(), beta, beta * gc.exp() * nk, torch.exp(gl[..., None] - gc) * nk], -2)
    c = lambda x: x.reshape(-1, *x.shape[3:]).contiguous()
    return c(Ti), c(at), c(f), c(gl.exp())


def scan(qkv, Ti, at, f, cd, S):
    B, T, _ = qkv.shape
    o = torch.empty(B, T, H, D, device=qkv.device, dtype=qkv.dtype)
    p = lambda t: ctypes.c_void_p(t.data_ptr())
    cpu = qkv.device.type == "cpu"
    st = None
    if not cpu:
        from gdnbench.cuda import stream
        st = stream()
    e = lib(cpu).t4_scan(p(qkv), p(Ti), p(at), p(f), p(cd), p(o), p(S), B, T, -(-T // BT), st)
    if e:
        raise RuntimeError(f"t4_scan: error {e}")
    return o


def gdn_prefill_t4(qkv, a, b, AS, A_log, dt_bias, S):
    """Same arguments as gdnk_prefill.gdn_prefill_wy."""
    return scan(qkv, *(prep_cpu if qkv.device.type == "cpu" else prep_gpu)(qkv, a, b, AS, A_log, dt_bias), S)


def main():
    from gdnbench import reference as R
    cpu = "--cpu" in sys.argv
    dev = "cpu" if cpu else "cuda"
    torch.manual_seed(0)
    r = lambda *s: torch.randn(*s, device=dev).bfloat16()
    e = lambda x, y: ((x.float() - y.float()).norm() / y.float().norm()).item()
    mx = lambda x, y: ((x.float() - y.float()).abs().max() / y.float().abs().max()).item()

    def tm(f):
        torch.cuda.synchronize()
        x, y = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        x.record(); f(); y.record(); y.synchronize()
        return x.elapsed_time(y)

    bad = 0
    for B, T in [(1, 1), (2, 37), (1, 64), (3, 200)] + ([(1, 700)] if cpu else [(3, 1000), (1, 4096), (4, 2048), (1, 16384)]):
        q, a, b, A, dt = r(B, T, 6144), r(B, T, 16), r(B, T, 16), torch.rand(16, device=dev), torch.rand(16, device=dev)
        S = torch.empty(B, H, D, D, device=dev)
        o = gdn_prefill_t4(q, a, b, 16, A, dt, S)
        ro, rs = R.gdn_prefill(q, a, b, A, dt)
        ok = e(o, ro) < 1.5e-2 and mx(o, ro) < 3e-2 and e(S, rs) < 1.5e-2 and mx(S, rs) < 2.5e-2
        bad += not ok
        line = f"MEGA t4_prefill {B}x{T}: {'ok' if ok else 'FAIL'}  rel. error o {e(o, ro):.1e}, S {e(S, rs):.1e}"
        if not cpu and T > 2000:
            from gdnk_prefill import gdn_prefill_wy
            x = prep_gpu(q, a, b, 16, A, dt)
            fs = [lambda: R.gdn_prefill(q, a, b, A, dt), lambda: gdn_prefill_wy(q, a, b, 16, A, dt, S), lambda: gdn_prefill_t4(q, a, b, 16, A, dt, S),
                  lambda: prep_gpu(q, a, b, 16, A, dt), lambda: scan(q, *x, S)]
            t = [[tm(f) for f in fs] for _ in range(12)][1:]
            m = [sorted(c)[5] for c in zip(*t)]
            line += f"; baseline {m[0]:.2f}, current {m[1]:.2f} ({m[0] / m[1]:.2f}x), new {m[2]:.2f} ms ({m[0] / m[2]:.2f}x) = prep {m[3]:.2f} + scan {m[4]:.2f}"
        print(line, flush=True)
    sys.exit(bool(bad))


if __name__ == "__main__":
    with torch.no_grad():
        main()
