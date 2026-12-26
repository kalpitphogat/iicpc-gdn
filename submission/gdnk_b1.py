"""Batch-1 decode with neighbouring kernels merged, so that a step has about half as many launches.

- The residual add and RMSNorm run inside the matrix-vector product that consumes them: every program recomputes the norm
  of the 1024-vector (cheap next to its share of the weights) and program 0 writes the new residual to a second buffer.
- silu(gate) * up is applied where gate and up are produced: a program computes matching rows of both.
- Convolution, recurrence (with deferred state writes, gdnk_lazy.py) and gated RMSNorm of a head are one program.
"""
import torch
import triton
import triton.language as tl

from gdnk_lazy import ROWS
from gdnk_quant import GROUP

H, D = 16, 128
CFG = dict(proj=(32, 8, 2), gu=(16, 4, 2), head=(8, 4, 1), gdn_warps=8)          # (rows per program, warps, stages)


@triton.jit
def _resid(h_ptr, d_ptr, off, HAS_D: tl.constexpr):
    h = tl.load(h_ptr + off)
    if HAS_D:
        h = (h.to(tl.float32) + tl.load(d_ptr + off).to(tl.float32)).to(tl.bfloat16)
    return h


@triton.jit
def _gemv_norm_kernel(h_ptr, d_ptr, wn_ptr, hn_ptr, w_ptr, sw_ptr, y_ptr, N, SM, eps, K: tl.constexpr, G: tl.constexpr,
                      BN: tl.constexpr, HAS_D: tl.constexpr, SILU: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, K)
    h = _resid(h_ptr, d_ptr, c, HAS_D)
    if HAS_D:
        if pid == 0:
            tl.store(hn_ptr + c, h)
    hf = h.to(tl.float32)
    r = tl.rsqrt(tl.sum(hf * hf, axis=0) / K + eps)
    n = (pid * BN + tl.arange(0, BN)).to(tl.int64)
    mn = n < N
    k = tl.arange(0, G)
    acc = tl.zeros((BN,), dtype=tl.float32)
    up = tl.zeros((BN,), dtype=tl.float32)
    for g in range(0, K // G):
        o = g * G + k
        x = (_resid(h_ptr, d_ptr, o, HAS_D).to(tl.float32) * r * tl.load(wn_ptr + o)).to(tl.bfloat16).to(tl.float32)
        w = tl.load(w_ptr + n[:, None] * K + o[None, :], mask=mn[:, None], other=0).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1) * tl.load(sw_ptr + n * (K // G) + g, mask=mn, other=0.0).to(tl.float32)
        if SILU:
            w = tl.load(w_ptr + (n[:, None] + N) * K + o[None, :], mask=mn[:, None], other=0).to(tl.float32)
            up += tl.sum(w * x[None, :], axis=1) * tl.load(sw_ptr + (n + N) * (K // G) + g, mask=mn, other=0.0).to(tl.float32)
    y = (acc * SM).to(tl.bfloat16)
    if SILU:
        a = y.to(tl.float32)
        s = (a * tl.sigmoid(a)).to(tl.bfloat16).to(tl.float32)
        y = (s * (up * SM).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(y_ptr + n, y, mask=mn)


def gemv_norm(h, d, wn, W, eps, kind):
    """h: residual [1, K]; d: update to add first (or None). Returns (W norm(h + d), or silu(gate) * up of it; new h)."""
    silu = kind == "gu"
    N = W.N // 2 if silu else W.N
    y = torch.empty(1, N, device=h.device, dtype=h.dtype)
    hn = h if d is None else torch.empty_like(h)
    BN, nw, ns = CFG[kind]
    _gemv_norm_kernel[(triton.cdiv(N, BN),)](h, h if d is None else d, wn, hn, W.w, W.s, y, N, 1.0 / W.mul, eps, K=W.K, G=GROUP,
                                             BN=BN, HAS_D=d is not None, SILU=silu, num_warps=nw, num_stages=ns)
    return y, hn


@triton.jit
def _conv(x_ptr, st_ptr, w_ptr, ch):
    j = tl.arange(0, 4)
    sp = st_ptr + ch[:, None] * 4 + j[None, :]
    nxt = tl.load(sp + 1, mask=j[None, :] < 3, other=0.0)
    new = tl.where(j[None, :] == 3, tl.load(x_ptr + ch)[:, None], nxt)
    tl.store(sp, new)
    a = tl.sum(new.to(tl.float32) * tl.load(w_ptr + ch[:, None] * 4 + j[None, :]).to(tl.float32), axis=1)
    return (a * tl.sigmoid(a)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gdn1_kernel(p_ptr, st_ptr, cw_ptr, alog_ptr, dtb_ptr, s_ptr, kh_ptr, dh_ptr, gh_ptr, n_ptr, nw_ptr, y_ptr, eps,
                 ZO, BO, AO, HH: tl.constexpr, DD: tl.constexpr, R: tl.constexpr, FLUSH: tl.constexpr):
    h = tl.program_id(0)
    n = tl.load(n_ptr)
    kd = tl.arange(0, DD)
    q = _conv(p_ptr, st_ptr, cw_ptr, h * DD + kd)
    k = _conv(p_ptr, st_ptr, cw_ptr, HH * DD + h * DD + kd)
    v = _conv(p_ptr, st_ptr, cw_ptr, 2 * HH * DD + h * DD + kd)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * (1.0 / tl.sqrt(DD * 1.0))
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
    a = tl.load(p_ptr + AO + h).to(tl.float32) + tl.load(dtb_ptr + h)
    g = -tl.exp(tl.load(alog_ptr + h)) * tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(a)))
    beta = tl.sigmoid(tl.load(p_ptr + BO + h).to(tl.float32))
    i = tl.arange(0, R)
    mi = i < n
    hb = (h * R + i)[:, None] * DD + kd[None, :]
    G = tl.load(gh_ptr + h * R + i, mask=mi, other=0.0)
    Gt = tl.sum(tl.where(i == n - 1, G, 0.0), axis=0) + g
    w = tl.where(mi, tl.exp(Gt - G), 0.0)
    Kh = tl.load(kh_ptr + hb, mask=mi[:, None], other=0.0) * w[:, None]
    Dh = tl.load(dh_ptr + hb, mask=mi[:, None], other=0.0)
    sp = s_ptr + h * DD * DD + kd[:, None] * DD + kd[None, :]
    S = tl.load(sp) * tl.exp(Gt)
    Sk = tl.sum(S * k[:, None], axis=0) + tl.sum(tl.sum(Kh * k[None, :], axis=1)[:, None] * Dh, axis=0)
    dl = (v - Sk) * beta
    o = tl.sum(S * q[:, None], axis=0) + tl.sum(tl.sum(Kh * q[None, :], axis=1)[:, None] * Dh, axis=0) + tl.sum(k * q, axis=0) * dl
    if FLUSH:
        tl.store(sp, S + tl.dot(tl.trans(Kh), Dh, input_precision="ieee") + k[:, None] * dl[None, :])
    else:
        tl.store(kh_ptr + (h * R + n) * DD + kd, k)
        tl.store(dh_ptr + (h * R + n) * DD + kd, dl)
        tl.store(gh_ptr + h * R + n, Gt)
    o = o.to(tl.bfloat16).to(tl.float32)
    z = tl.load(p_ptr + ZO + h * DD + kd).to(tl.float32)
    y = o * tl.rsqrt(tl.sum(o * o, axis=0) / DD + eps) * tl.load(nw_ptr + kd) * (z * tl.sigmoid(z))
    tl.store(y_ptr + h * DD + kd, y.to(tl.bfloat16))


def gdn1(proj, L, conv, ssm, hist, n, flush, eps, off):
    y = torch.empty(1, H * D, device=proj.device, dtype=proj.dtype)
    _gdn1_kernel[(H,)](proj, conv, L["conv_w"], L["A_log"], L["dt_bias"], ssm, hist.k, hist.d, hist.g, n, L["norm_w"], y, eps,
                       *off, HH=H, DD=D, R=ROWS, FLUSH=flush, num_warps=CFG["gdn_warps"])
    return y
