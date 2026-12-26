"""DRAFT, UNTESTED ON GPU. Not imported by the submission.

gdn_prefill for Turing GPUs: stage 1 is the submission's Triton kernel (chunk 16, T and attn stored in fp16), stage 2
is the CUDA C++ WMMA scan in wy_scan_t4.cu. Needs nvcc where it runs (gdnbench.cuda compiles on first use).

Expected gain (arithmetic, not a measurement): the recurrence needs about 3 x 2 x 128 x 128 x 16 = 1.6 MFLOP per token,
6.4 GFLOP for 1 x 4096. The submission takes 7.0 ms for that on a T4 (results/final_t4.json), under 1 TFLOPS, because
tl.dot runs on the fp32 units there. cuBLAS reaches about 24 TFLOPS in fp16 on a T4 (NOTES.md), which would be 0.3 ms.
A kernel with small, latency-bound tiles will get far less; 1-2.5 ms for the whole gdn_prefill is a guess, not a bound.
"""
import ctypes
import os

import torch
import triton

import gdnk_prefill as P

H, D, BT = 16, 128, 16
HERE = os.path.dirname(os.path.abspath(__file__))
_lib = None


def _load():
    global _lib
    if _lib is None:
        from gdnbench.cuda import load_cuda
        _lib = load_cuda([os.path.join(HERE, "wy_scan_t4.cu")], name="wy_t4")
    return _lib


def gdn_prefill_t4(qkv, a, b, ab_stride, A_log, dt_bias, S, lib=None, stream=None):
    """Same arguments as gdnk_prefill.gdn_prefill_wy: writes the final state into S, returns o.
    lib / stream are for the CPU emulation; leave them None on a GPU."""
    B, T, C = qkv.shape
    assert C == 3 * H * D and qkv.is_contiguous()
    if lib is None:
        lib = _load()
        from gdnbench.cuda import stream as current
        stream = current()
    dev = qkv.device
    NC = triton.cdiv(T, BT)
    n = B * H * NC
    Ti = torch.empty(n, BT, BT, device=dev, dtype=torch.float16)
    at = torch.empty_like(Ti)
    tmp = torch.empty(n, BT, BT, device=dev, dtype=torch.float32)
    f = torch.empty(n, 4, BT, device=dev, dtype=torch.float32)
    cd = torch.empty(n, device=dev, dtype=torch.float32)
    P._wy_prep[(NC, B * H)](qkv, a, b, A_log, dt_bias, Ti, at, f, cd, tmp, T, NC, ab_stride,
                            HH=H, DD=D, BT=BT, NB=1, num_warps=4, num_stages=1)
    o = torch.empty(B, T, H, D, device=dev, dtype=qkv.dtype)
    p = lambda t: ctypes.c_void_p(t.data_ptr())
    err = lib.wy_scan_launch(p(qkv), p(Ti), p(at), p(f), p(cd), p(o), p(S), ctypes.c_int(B), ctypes.c_int(T),
                             ctypes.c_int(NC), stream)
    if err:
        raise RuntimeError(f"CUDA error {err}")
    return o
