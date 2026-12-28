"""Kernels for GPUs without bf16 tensor cores (compute capability < 8.0, e.g. a Tesla T4). tools/t4_round2.py checks and times the variants.

    OPT["prep"]     "triton" (_wy_prep of gdnk_prefill.py) or "ptx" (t4_prep of gdnk_t4.cu)
    OPT["scan"]     "triton"  _wy_scan of gdnk_prefill.py
                    "split"   the same scan with the state in two key halves (_wy_scan_split); idea: the public technical report of
                              github.com/AuraFamerCode/gdn-kernel-challenge, own implementation
                    "ptx"     t4_scan of gdnk_t4.cu, on the fp16 tensor cores (tl.dot compiles to plain fp32 FMAs on these GPUs)
    OPT["gemv"]     "bytes"   _gemv_w8 of gdnk_quant.py (one byte per load instruction)
                    "words"   _gemv_words: four weights per 32-bit word, integer dot products (dp2a)
                    "ptx"     t4_gemv of gdnk_t4.cu: 16-byte loads, dp2a, no exchange between lanes until the end
    OPT["b1_fp16"]  weight shapes (rows, columns) that batch-1 decode multiplies in fp16 with cuBLAS instead of int8
    OPT["gate"]     "torch" or "fused": the output gate of prefill attention in one kernel instead of four
    OPT["attn"]     "split" (Triton, gdnk_backbone.py) or "blas": decode attention with batched fp16 products on the tensor cores

gdnk_t4.ptx is gdnk_t4.cu compiled ahead of time for sm_75 (PTX, finished by the driver), so no nvcc is needed. If it cannot be loaded, the
functions here return None and the caller takes the Triton path.
"""
import ctypes
import os

import torch
import triton
import triton.language as tl

H, D = 16, 128
OPT = dict(prep="ptx", scan="ptx", gemv="ptx", b1_fp16=(), gate="fused", attn="blas")     # the fastest of each on a Tesla T4
GEMV = {False: (32, 4, 2), True: (32, 4, 2)}            # "words": (rows per program, warps, stages) for layer weights / the LM head
SPLIT = dict(BV=32, sw=4, ss=1)                          # "split": value columns per program, warps, stages
_mod = None                                              # {kernel name: handle}; {} after a failed load
error = None


# ============================================================================ kernels of gdnk_t4.ptx
def _kernels():
    global _mod, error
    if _mod is None:
        _mod = {}
        try:
            if torch.cuda.get_device_capability() != (7, 5):
                raise RuntimeError("gdnk_t4.ptx is for compute capability 7.5")
            cuda, m, got = ctypes.CDLL("libcuda.so.1"), ctypes.c_void_p(), {}
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gdnk_t4.ptx"), "rb") as f:
                e = cuda.cuModuleLoadData(ctypes.byref(m), ctypes.c_char_p(f.read() + b"\0"))
            for n in ("t4_prep_bf16", "t4_prep_fp16", "t4_scan_bf16", "t4_scan_fp16", "t4_gemv"):
                got[n] = ctypes.c_void_p()
                e = e or cuda.cuModuleGetFunction(ctypes.byref(got[n]), m, n.encode())
            if e:
                raise RuntimeError(f"CUDA error {e} while loading gdnk_t4.ptx")
            _mod = dict(got, lib=cuda)
        except Exception as ex:                          # no driver library, another GPU, a PTX the driver refuses ...
            error = str(ex)
    return _mod


def _launch(name, grid, threads, args):
    """args: tensors (their addresses), ints and floats, in the kernel's order. Runs on PyTorch's current stream."""
    c = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_float(a) if isinstance(a, float) else ctypes.c_int(a) for a in args]
    p = (ctypes.c_void_p * len(c))(*[ctypes.addressof(a) for a in c])
    s = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    u = ctypes.c_uint
    e = _mod["lib"].cuLaunchKernel(_mod[name], u(grid[0]), u(grid[1]), u(1), u(threads), u(1), u(1), u(0), s, p, None)
    if e:
        raise RuntimeError(f"{name}: CUDA error {e}")


def prep(qkv, a, b, A_log, dt_bias, Ti, at, f, cd, T, NC, AS, BT):
    """The first stage, _wy_prep in its NK form. True if it ran."""
    if OPT["prep"] != "ptx" or BT != 16 or Ti.dtype != torch.float16 or not _kernels():
        return False
    _launch("t4_prep_bf16" if qkv.dtype == torch.bfloat16 else "t4_prep_fp16", (NC, cd.numel() // NC), 64,
            (qkv, a, b, A_log, dt_bias, Ti, at, f, cd, T, NC, AS))
    return True


def scan(qkv, Ti, at, f, cd, o, S, T, NC, BT):
    """The chunk scan after _wy_prep (NK form, 16-token chunks, fp16 T and attn). True if a candidate ran."""
    B = o.shape[0]
    if OPT["scan"] == "split":
        BV = SPLIT["BV"]
        _wy_scan_split[(D // BV, B * H)](qkv, Ti, at, f, cd, o, S, T, NC, HH=H, DD=D, BT=BT, BV=BV, num_warps=SPLIT["sw"], num_stages=SPLIT["ss"])
        return True
    if OPT["scan"] != "ptx" or BT != 16 or Ti.dtype != torch.float16 or not _kernels():
        return False
    _launch("t4_scan_bf16" if qkv.dtype == torch.bfloat16 else "t4_scan_fp16", (4, B * H), 128,
            (qkv, Ti, at, f, cd, o, S, T, NC, int(S.dtype == torch.float16)))
    return True


def gemv(x, W, y):
    """y = W x for x [1, K] and y [1, N] fp16, W a QWeight. True if a candidate ran."""
    N, K, G = W.N, W.K, W.K // W.s.shape[1]
    if x.dtype != torch.float16 or G != 64 or x.data_ptr() % 16:
        return False
    if OPT["gemv"] == "words":
        BN, nw, ns = GEMV[N > 65536]
        _gemv_words[(triton.cdiv(N, BN),)](x.view(torch.int64), W.w.view(torch.int32), W.s, y, N, 1.0 / W.mul, K=K, G=G, BN=BN, DP=True, num_warps=nw, num_stages=ns)
        return True
    if OPT["gemv"] != "ptx" or N % 8 or K % 512 or not _kernels():
        return False
    _launch("t4_gemv", (N // 8, 1), 32, (x, W.w, W.s, y, K, 1.0 / W.mul))
    return True


# ============================================================================ Triton candidates
@triton.jit
def _int16_pair(lo, hi, up):
    """Two fp32 tiles times `up` (|result| <= 32767), rounded, as two 16-bit integers in one word: the low bits after adding 1.5 x 2^23."""
    a = (lo * up + 12582912.0).to(tl.int32, bitcast=True)
    b = (hi * up + 12582912.0).to(tl.int32, bitcast=True)
    return (a & 0xFFFF) | (b << 16)


@triton.jit
def _half(w, i: tl.constexpr):
    return (w >> (16 * i)).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _gemv_words(x_ptr, w_ptr, sw_ptr, y_ptr, N, SM, K: tl.constexpr, G: tl.constexpr, BN: tl.constexpr, DP: tl.constexpr):
    """int8 weights read as 32-bit words, x as 64-bit words of four fp16 values. x becomes 16-bit integers with one scale per group; a word of
    weights then takes two dp2a instructions, without a conversion per weight. DP = False: the same in plain integer arithmetic (CPU check)."""
    n = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    WG: tl.constexpr = G // 4
    j = tl.arange(0, WG)
    mn = n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for g in range(0, K // G):
        xw = tl.load(x_ptr + g * WG + j)
        x0, x1, x2, x3 = _half(xw, 0), _half(xw, 1), _half(xw, 2), _half(xw, 3)
        mx = tl.max(tl.maximum(tl.maximum(tl.abs(x0), tl.abs(x1)), tl.maximum(tl.abs(x2), tl.abs(x3))), axis=0)
        up = tl.where(mx > 0.0, 32767.0 / tl.maximum(mx, 1e-9), 0.0)
        w = tl.load(w_ptr + n[:, None] * (K // 4) + g * WG + j[None, :], mask=mn[:, None], other=0)
        lo = tl.broadcast_to(_int16_pair(x0, x1, up)[None, :], (BN, WG))
        hi = tl.broadcast_to(_int16_pair(x2, x3, up)[None, :], (BN, WG))
        if DP:
            p = tl.inline_asm_elementwise("dp2a.lo.s32.s32 $0, $1, $2, 0;", "=r,r,r", [lo, w], dtype=tl.int32, is_pure=True, pack=1)
            p = tl.inline_asm_elementwise("dp2a.hi.s32.s32 $0, $1, $2, $3;", "=r,r,r,r", [hi, w, p], dtype=tl.int32, is_pure=True, pack=1)
        else:
            p = ((lo << 16) >> 16) * ((w << 24) >> 24) + (lo >> 16) * ((w << 16) >> 24) + ((hi << 16) >> 16) * ((w << 8) >> 24) + (hi >> 16) * (w >> 24)
        sw = tl.load(sw_ptr + n * (K // G) + g, mask=mn, other=0.0).to(tl.float32)
        acc += tl.sum(p, axis=1).to(tl.float32) * (mx * (1.0 / 32767.0)) * sw
    tl.store(y_ptr + n, (acc * SM).to(y_ptr.dtype.element_ty), mask=mn)


@triton.jit
def _wy_scan_split(qkv_ptr, t_ptr, at_ptr, f_ptr, cd_ptr, o_ptr, s_ptr, T, NC,
                   HH: tl.constexpr, DD: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr):
    """_wy_scan (NK form) with fp32 operands and the state in two halves of the key dimension: smaller tiles per product, so fewer spills."""
    pv = tl.program_id(0)
    bh = tl.program_id(1)
    bi, h = bh // HH, bh % HH
    CC: tl.constexpr = 3 * HH * DD
    DH: tl.constexpr = DD // 2
    r = tl.arange(0, BT)
    d = tl.arange(0, DH)
    vd = pv * BV + tl.arange(0, BV)
    S0 = tl.zeros((DH, BV), dtype=tl.float32)
    S1 = tl.zeros((DH, BV), dtype=tl.float32)
    for ic in range(NC):
        t = ic * BT + r
        tm = (t < T)[:, None]
        base = qkv_ptr + (bi * T + t[:, None]).to(tl.int64) * CC + h * DD
        c = (bh * NC + ic).to(tl.int64)
        fb = f_ptr + c * 5 * BT + r
        mb = c * BT * BT + r[:, None] * BT + r[None, :]
        nk = tl.load(fb + 4 * BT)[:, None]
        k0 = tl.load(base + HH * DD + d[None, :], mask=tm, other=0.0).to(tl.float32) * nk
        ks = tl.dot(k0, S0)
        k1 = tl.load(base + HH * DD + DH + d[None, :], mask=tm, other=0.0).to(tl.float32) * nk
        ks += tl.dot(k1, S1)
        v = tl.load(base + 2 * HH * DD + vd[None, :], mask=tm, other=0.0).to(tl.float32)
        vn = tl.dot(tl.load(t_ptr + mb).to(tl.float32), v * tl.load(fb + BT)[:, None] - ks * tl.load(fb + 2 * BT)[:, None])
        q0 = tl.load(base + d[None, :], mask=tm, other=0.0).to(tl.float32)
        qs = tl.dot(q0, S0)
        q1 = tl.load(base + DH + d[None, :], mask=tm, other=0.0).to(tl.float32)
        qs += tl.dot(q1, S1)
        o = qs * tl.load(fb)[:, None] + tl.dot(tl.load(at_ptr + mb).to(tl.float32), vn)
        tl.store(o_ptr + ((bi * T + t[:, None]).to(tl.int64) * HH + h) * DD + vd[None, :], o.to(o_ptr.dtype.element_ty), mask=tm)
        vn = vn * tl.load(fb + 3 * BT)[:, None]
        cd = tl.load(cd_ptr + c)
        S0 = S0 * cd + tl.dot(tl.trans(k0), vn)
        S1 = S1 * cd + tl.dot(tl.trans(k1), vn)
    sb = s_ptr + bh.to(tl.int64) * DD * DD + d[:, None] * DD + vd[None, :]
    tl.store(sb, S0.to(s_ptr.dtype.element_ty))
    tl.store(sb + DH * DD, S1.to(s_ptr.dtype.element_ty))


@triton.jit
def _gate_kernel(a_ptr, SB, SH, ST, p_ptr, PS, o_ptr, T, NH: tl.constexpr, HD: tl.constexpr, BH: tl.constexpr):
    """o[m, h] = attention output [b, h, t] * sigmoid(gate of p row m, head h); rounding as in the separate operations."""
    m = tl.program_id(0)
    h = (tl.program_id(1) * BH + tl.arange(0, BH))[:, None]
    d = tl.arange(0, HD)[None, :]
    m64 = m.to(tl.int64)
    a = tl.load(a_ptr + (m // T).to(tl.int64) * SB + h * SH + (m % T) * ST + d).to(tl.float32)
    g = tl.sigmoid(tl.load(p_ptr + m64 * PS + (h * 2 + 1) * HD + d).to(tl.float32)).to(o_ptr.dtype.element_ty).to(tl.float32)
    tl.store(o_ptr + (m64 * NH + h) * HD + d, (a * g).to(o_ptr.dtype.element_ty))


def gate(out, proj, T):
    """out: attention output [B, NH, T, HD] with any strides (the backends differ); proj: rows [q0 | gate0 | q1 | gate1 ...]. -> [B * T, NH * HD]"""
    B, NH, _, HD = out.shape
    if out.stride(3) != 1:
        out = out.contiguous()
    o = torch.empty(B * T, NH * HD, device=out.device, dtype=out.dtype)
    BH = 2
    _gate_kernel[(B * T, NH // BH)](out, out.stride(0), out.stride(1), out.stride(2), proj, proj.shape[1], o, T, NH=NH, HD=HD, BH=BH, num_warps=4)
    return o


def attn_decode(q, K, V, pos, proj, scale):
    """Decode attention of one token per sequence with cuBLAS (fp16 tensor cores; Triton's dots do not use them here).
    q [B, NH, HD]; K, V [B, NKV, ML, HD], valid up to and including position pos (a tensor, so a captured graph stays right)."""
    B, NH, HD = q.shape
    ML = K.shape[2]
    k, v = K.view(-1, ML, HD), V.view(-1, ML, HD)
    s = torch.bmm((q * scale).view(k.shape[0], -1, HD), k.transpose(1, 2)).float()
    s = s.masked_fill_(torch.arange(ML, device=q.device) > pos, float("-inf"))
    o = torch.bmm(torch.softmax(s, -1).to(v.dtype), v)
    return gate(o.view(B, NH, 1, HD), proj, 1)
