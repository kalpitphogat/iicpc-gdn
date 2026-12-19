"""Gated DeltaNet kernels for Qwen3.5-0.8B, written in Triton.

Fixed model sizes: H = 16 heads, D = 128, C = 6144 channels, K = 4 conv taps. Batch and length are free.
"""
import torch
import triton
import triton.language as tl

H, D, C, K = 16, 128, 6144, 4
CHUNK = 64
L2_EPS = 1e-6


# ============================================================================ gated_rmsnorm
@triton.jit
def _rmsnorm_kernel(x_ptr, z_ptr, w_ptr, y_ptr, N, eps, BN: tl.constexpr, DD: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    cols = tl.arange(0, DD)
    m = rows[:, None] < N
    off = rows[:, None] * DD + cols[None, :]
    x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + off, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols)
    r = tl.rsqrt(tl.sum(x * x, axis=1) / DD + eps)
    y = x * r[:, None] * w[None, :] * (z * tl.sigmoid(z))
    tl.store(y_ptr + off, y.to(tl.bfloat16), mask=m)


def gated_rmsnorm(x, z, weight, eps):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16."""
    N, DD = x.shape
    y = torch.empty_like(x)
    BN = 16 if N <= 4096 else 32
    _rmsnorm_kernel[(triton.cdiv(N, BN),)](x, z, weight, y, N, eps, BN=BN, DD=DD, num_warps=4)
    return y


# ============================================================================ short causal convolution
@triton.jit
def _conv_prefill_kernel(x_ptr, w_ptr, y_ptr, st_ptr, T, CC: tl.constexpr, KK: tl.constexpr,
                         BT: tl.constexpr, BC: tl.constexpr):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = tl.program_id(2)
    t = pid_t * BT + tl.arange(0, BT)
    c = pid_c * BC + tl.arange(0, BC)
    xb = x_ptr + b * T * CC
    acc = tl.zeros((BT, BC), dtype=tl.float32)
    for j in tl.static_range(KK):
        tt = t - (KK - 1) + j
        m = (tt[:, None] >= 0) & (tt[:, None] < T)
        xv = tl.load(xb + tt[:, None] * CC + c[None, :], mask=m, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + c * KK + j).to(tl.float32)
        acc += xv * wv[None, :]
    y = acc * tl.sigmoid(acc)
    tl.store(y_ptr + b * T * CC + t[:, None] * CC + c[None, :], y.to(tl.bfloat16), mask=t[:, None] < T)
    if pid_t == 0:  # the conv state: the last K inputs (zero where T-K+j < 0), an exact copy
        jj = tl.arange(0, KK)
        ts = T - KK + jj
        sv = tl.load(xb + ts[None, :] * CC + c[:, None], mask=ts[None, :] >= 0, other=0.0)
        tl.store(st_ptr + (b * CC + c[:, None]) * KK + jj[None, :], sv)


def conv1d_prefill(x, weight):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16)."""
    B, T, CC = x.shape
    KK = weight.shape[1]
    y = torch.empty_like(x)
    st = torch.empty(B, CC, KK, device=x.device, dtype=x.dtype)
    BT, BC = 32, 128
    grid = (triton.cdiv(T, BT), triton.cdiv(CC, BC), B)
    _conv_prefill_kernel[grid](x, weight, y, st, T, CC=CC, KK=KK, BT=BT, BC=BC, num_warps=4)
    return y, st


@triton.jit
def _conv_decode_kernel(x_ptr, st_ptr, w_ptr, y_ptr, CC: tl.constexpr, KK: tl.constexpr, BC: tl.constexpr):
    pid_c = tl.program_id(0)
    b = tl.program_id(1)
    c = pid_c * BC + tl.arange(0, BC)
    j = tl.arange(0, KK)
    sp = st_ptr + (b * CC + c[:, None]) * KK + j[None, :]
    nxt = tl.load(sp + 1, mask=j[None, :] < KK - 1, other=0.0)          # state[..., j+1]
    xv = tl.load(x_ptr + b * CC + c)
    new = tl.where(j[None, :] == KK - 1, xv[:, None], nxt)
    tl.store(sp, new)
    w = tl.load(w_ptr + c[:, None] * KK + j[None, :]).to(tl.float32)
    acc = tl.sum(new.to(tl.float32) * w, axis=1)
    tl.store(y_ptr + b * CC + c, (acc * tl.sigmoid(acc)).to(tl.bfloat16))


def conv1d_decode(x, conv_state, weight):
    """x [B,C] bf16, conv_state [B,C,K] bf16 (update in place), weight [C,K] bf16 -> y [B,C] bf16."""
    B, CC = x.shape
    KK = weight.shape[1]
    y = torch.empty_like(x)
    BC = 256
    _conv_decode_kernel[(triton.cdiv(CC, BC), B)](x, conv_state, weight, y, CC=CC, KK=KK, BC=BC, num_warps=4)
    return y


# ============================================================================ Gated DeltaNet decode (one token)
@triton.jit
def _gdn_decode_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, s_ptr, o_ptr,
                       HH: tl.constexpr, DD: tl.constexpr, BV: tl.constexpr):
    pid_v = tl.program_id(0)
    bh = tl.program_id(1)
    bi = bh // HH
    h = bh % HH
    CC: tl.constexpr = 3 * HH * DD
    kd = tl.arange(0, DD)
    vd = pid_v * BV + tl.arange(0, BV)
    base = qkv_ptr + bi * CC + h * DD
    q = tl.load(base + kd).to(tl.float32)
    k = tl.load(base + HH * DD + kd).to(tl.float32)
    v = tl.load(base + 2 * HH * DD + vd).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * (1.0 / tl.sqrt(DD * 1.0))
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
    a = tl.load(a_ptr + bh).to(tl.float32) + tl.load(dtb_ptr + h)
    sp = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(a)))
    g = -tl.exp(tl.load(alog_ptr + h)) * sp
    beta = tl.sigmoid(tl.load(b_ptr + bh).to(tl.float32))
    sptr = s_ptr + bh * DD * DD + kd[:, None] * DD + vd[None, :]
    S = tl.load(sptr) * tl.exp(g)
    kv = tl.sum(S * k[:, None], axis=0)
    delta = (v - kv) * beta
    S = S + k[:, None] * delta[None, :]
    tl.store(sptr, S)
    o = tl.sum(S * q[:, None], axis=0)
    tl.store(o_ptr + bh * DD + vd, o.to(tl.bfloat16))


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (in place) -> o [B,H,D] bf16."""
    B = qkv.shape[0]
    o = torch.empty(B, H, D, device=qkv.device, dtype=qkv.dtype)
    BV = 16 if B < 32 else 32
    _gdn_decode_kernel[(D // BV, B * H)](qkv, a, b, A_log, dt_bias, state, o, HH=H, DD=D, BV=BV, num_warps=4)
    return o


# ============================================================================ Gated DeltaNet prefill (chunked)
# Stage 1, one program per (chunk, b*h), all chunks in parallel. For a chunk of 64 tokens it normalizes q, k, computes
# the cumulative log-decay gc, the intra-chunk matrices, and the inverse of the unit-lower-triangular I + L by
# It writes w, u (the WY form), qd = q e^gc, kd = k e^(gc_last - gc), the masked attn matrix, and e^gc_last.
# Stage 2, one program per (value block, b*h), walks the chunks in order and carries the 128 x BV state.
@triton.jit
def _gdn_chunk_prep(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr,
                    w_ptr, u_ptr, qd_ptr, kd_ptr, at_ptr, cd_ptr, T, NC,
                    HH: tl.constexpr, DD: tl.constexpr, BT: tl.constexpr, PREC: tl.constexpr):
    # The 128-wide head dimension is handled as two 64-wide halves so every dot operand is at most 64 x 64.
    ic = tl.program_id(0)
    bh = tl.program_id(1)
    bi = bh // HH
    h = bh % HH
    CC: tl.constexpr = 3 * HH * DD
    DH: tl.constexpr = DD // 2
    r = tl.arange(0, BT)
    t = ic * BT + r
    tm = t < T
    d = tl.arange(0, DH)
    base = qkv_ptr + bi * T * CC + t[:, None] * CC + h * DD + d[None, :]
    mk = tm[:, None]
    q0 = tl.load(base, mask=mk, other=0.0).to(tl.float32)
    q1 = tl.load(base + DH, mask=mk, other=0.0).to(tl.float32)
    k0 = tl.load(base + HH * DD, mask=mk, other=0.0).to(tl.float32)
    k1 = tl.load(base + HH * DD + DH, mask=mk, other=0.0).to(tl.float32)
    nq = tl.rsqrt(tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + 1e-6) * (1.0 / tl.sqrt(DD * 1.0))
    nk = tl.rsqrt(tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + 1e-6)
    q0 = q0 * nq[:, None]
    q1 = q1 * nq[:, None]
    k0 = k0 * nk[:, None]
    k1 = k1 * nk[:, None]
    av = tl.load(a_ptr + (bi * T + t) * HH + h, mask=tm, other=0.0).to(tl.float32) + tl.load(dtb_ptr + h)
    sp = tl.where(av > 20.0, av, tl.log(1.0 + tl.exp(av)))
    g = tl.where(tm, -tl.exp(tl.load(alog_ptr + h)) * sp, 0.0)
    beta = tl.where(tm, tl.sigmoid(tl.load(b_ptr + (bi * T + t) * HH + h, mask=tm, other=0.0).to(tl.float32)), 0.0)
    gc = tl.cumsum(g, axis=0)
    gl = tl.sum(tl.where(r == BT - 1, gc, 0.0), axis=0)
    diff = gc[:, None] - gc[None, :]
    lower = r[:, None] >= r[None, :]
    decay = tl.where(lower, tl.exp(tl.where(lower, diff, 0.0)), 0.0)
    kk = tl.dot(k0, tl.trans(k0), input_precision="ieee") + tl.dot(k1, tl.trans(k1), input_precision="ieee")
    L = tl.where(r[:, None] > r[None, :], kk * beta[:, None] * decay, 0.0)
    qk = tl.dot(q0, tl.trans(k0), input_precision="ieee") + tl.dot(q1, tl.trans(k1), input_precision="ieee")
    tl.store(at_ptr + (bh * NC + ic) * BT * BT + r[:, None] * BT + r[None, :], qk * decay)
    # (I + L)^-1 by forward substitution, one row at a time (stable, like solve_triangular):
    # row i of X = e_i - sum_{j<i} L[i, j] X[j, :]; rows j < i are already final and L[i, j] = 0 for j >= i.
    Tinv = tl.where(r[:, None] == r[None, :], 1.0, 0.0)
    for i in range(1, BT):
        li = tl.sum(tl.where(r[:, None] == i, L, 0.0), axis=0)                 # L[i, :]
        row = tl.sum(li[:, None] * Tinv, axis=0)                                # sum_j L[i, j] X[j, :]
        Tinv = tl.where(r[:, None] == i, Tinv - row[None, :], Tinv)
    eg = tl.exp(gc)
    ekd = tl.exp(gl - gc)
    bg = beta * eg
    ob = (bh * NC + ic) * BT * DD + r[:, None] * DD + d[None, :]
    tl.store(cd_ptr + bh * NC + ic, tl.exp(gl))
    tl.store(qd_ptr + ob, q0 * eg[:, None])
    tl.store(qd_ptr + ob + DH, q1 * eg[:, None])
    tl.store(kd_ptr + ob, k0 * ekd[:, None])
    tl.store(kd_ptr + ob + DH, k1 * ekd[:, None])
    tl.store(w_ptr + ob, tl.dot(Tinv, k0 * bg[:, None], input_precision=PREC))
    tl.store(w_ptr + ob + DH, tl.dot(Tinv, k1 * bg[:, None], input_precision=PREC))
    v0 = tl.load(base + 2 * HH * DD, mask=mk, other=0.0).to(tl.float32)
    tl.store(u_ptr + ob, tl.dot(Tinv, v0 * beta[:, None], input_precision=PREC))
    v1 = tl.load(base + 2 * HH * DD + DH, mask=mk, other=0.0).to(tl.float32)
    tl.store(u_ptr + ob + DH, tl.dot(Tinv, v1 * beta[:, None], input_precision=PREC))


@triton.jit
def _gdn_chunk_scan(w_ptr, u_ptr, qd_ptr, kd_ptr, at_ptr, cd_ptr, o_ptr, s_ptr, T, NC,
                    HH: tl.constexpr, DD: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, PREC: tl.constexpr):
    pid_v = tl.program_id(0)
    bh = tl.program_id(1)
    bi = bh // HH
    h = bh % HH
    r = tl.arange(0, BT)
    d = tl.arange(0, DD)
    vd = pid_v * BV + tl.arange(0, BV)
    S = tl.zeros((DD, BV), dtype=tl.float32)
    for ic in range(NC):
        cb = (bh * NC + ic) * BT * DD
        w = tl.load(w_ptr + cb + r[:, None] * DD + d[None, :])
        qd = tl.load(qd_ptr + cb + r[:, None] * DD + d[None, :])
        kd = tl.load(kd_ptr + cb + r[:, None] * DD + d[None, :])
        u = tl.load(u_ptr + cb + r[:, None] * DD + vd[None, :])
        at = tl.load(at_ptr + (bh * NC + ic) * BT * BT + r[:, None] * BT + r[None, :])
        cd = tl.load(cd_ptr + bh * NC + ic)
        vn = u - tl.dot(w, S, input_precision=PREC)
        o = tl.dot(qd, S, input_precision=PREC) + tl.dot(at, vn, input_precision=PREC)
        S = S * cd + tl.dot(tl.trans(kd), vn, input_precision=PREC)
        t = ic * BT + r
        tl.store(o_ptr + ((bi * T + t[:, None]) * HH + h) * DD + vd[None, :], o.to(tl.bfloat16), mask=t[:, None] < T)
    tl.store(s_ptr + bh * DD * DD + d[:, None] * DD + vd[None, :], S)


PREFILL_PREC = "tf32"


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    B, T, _ = qkv.shape
    NC = triton.cdiv(T, CHUNK)
    dev = qkv.device
    f32 = dict(device=dev, dtype=torch.float32)
    w = torch.empty(B * H, NC, CHUNK, D, **f32)
    u = torch.empty_like(w)
    qd = torch.empty_like(w)
    kd = torch.empty_like(w)
    at = torch.empty(B * H, NC, CHUNK, CHUNK, **f32)
    cd = torch.empty(B * H, NC, **f32)
    _gdn_chunk_prep[(NC, B * H)](qkv, a, b, A_log, dt_bias, w, u, qd, kd, at, cd, T, NC,
                                 HH=H, DD=D, BT=CHUNK, PREC=PREFILL_PREC, num_warps=8, num_stages=1)
    o = torch.empty(B, T, H, D, device=dev, dtype=qkv.dtype)
    S = torch.empty(B, H, D, D, **f32)
    BV = 32
    _gdn_chunk_scan[(D // BV, B * H)](w, u, qd, kd, at, cd, o, S, T, NC,
                                      HH=H, DD=D, BT=CHUNK, BV=BV, PREC=PREFILL_PREC, num_warps=4, num_stages=1)
    return o, S


# ---------------------------------------------------------------------------------------------------------------
# Part 2: the backbone. For now, the organizers' pipeline with the kernels above.
from gdnbench.backbone import SlotBackbone                                     # noqa: E402
from gdnbench.slots import Slots                                               # noqa: E402


class Backbone(SlotBackbone):
    def __init__(self, weights, dims):
        super().__init__(weights, dims, Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm))
