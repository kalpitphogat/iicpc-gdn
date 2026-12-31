"""Triton kernels for Qwen3.5-0.8B: the five Gated DeltaNet slots (with strided variants used by the backbone).

Fixed model sizes: H = 16 heads, D = 128, C = 6144 channels, K = 4 conv taps. Batch and length are free.
"""
import torch
import triton
import triton.language as tl

from gdnk_prefill import gdn_prefill_wy

H, D, C, K = 16, 128, 6144, 4
SLOT_CFG = dict(conv_decode=None, norm=None)     # tuning tools only: fixed (block size, warps) instead of the defaults


# ============================================================================ gated_rmsnorm
@triton.jit
def _rmsnorm_kernel(x_ptr, z_ptr, w_ptr, y_ptr, N, eps, ZS, HH: tl.constexpr, BN: tl.constexpr, DD: tl.constexpr):
    # x, y: [N, DD] contiguous. z row r is at (r // HH) * ZS + (r % HH) * DD, so z can be a column slice of a wider
    # projection output (ZS = its row stride); ZS = HH * DD is the plain contiguous case.
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    cols = tl.arange(0, DD)
    m = rows[:, None] < N
    off = rows[:, None] * DD + cols[None, :]
    x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
    zoff = (rows // HH)[:, None] * ZS + (rows % HH)[:, None] * DD + cols[None, :]
    z = tl.load(z_ptr + zoff, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols)
    r = tl.rsqrt(tl.sum(x * x, axis=1) / DD + eps)
    y = x * r[:, None] * w[None, :] * (z * tl.sigmoid(z))
    tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty), mask=m)


def gated_rmsnorm_strided(x, z, zs, weight, eps):
    """x [N,D] contiguous; z addressed by token stride zs (see the kernel)."""
    N, DD = x.shape
    y = torch.empty_like(x)
    large = (16, 2) if torch.cuda.get_device_capability(x.device) >= (8, 0) else (4, 4)
    BN, nw = SLOT_CFG["norm"] or ((1, 1) if N <= 64 else (8, 1) if N <= 4096 else large)
    _rmsnorm_kernel[(triton.cdiv(N, BN),)](x, z, weight, y, N, eps, zs, HH=H, BN=BN, DD=DD, num_warps=nw)
    return y


def gated_rmsnorm(x, z, weight, eps):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16."""
    return gated_rmsnorm_strided(x, z, H * x.shape[1], weight, eps)


# ============================================================================ short causal convolution
# CANDIDATE (UNVERIFIED, not for submission): autotune the tile size / warps instead of
# the fixed BT=32, BC=128, num_warps=4, so the best config is picked per shape and GPU
# (e.g. on the L4). A channel mask (mc) is added so any BC stays correct even when CC is
# not a multiple of BC. Benchmark vs submit-v5's conv1d_prefill before considering a ship.
_CONV_PREFILL_CFGS = [triton.Config({'BT': bt, 'BC': bc}, num_warps=nw, num_stages=ns)
                      for bt in (16, 32, 64) for bc in (64, 128, 256)
                      for nw in (4, 8) for ns in (2, 3)]


@triton.autotune(configs=_CONV_PREFILL_CFGS, key=['T', 'CC'])
@triton.jit
def _conv_prefill_kernel(x_ptr, w_ptr, y_ptr, st_ptr, T, XS, CC: tl.constexpr, KK: tl.constexpr,
                         BT: tl.constexpr, BC: tl.constexpr):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = tl.program_id(2)
    t = pid_t * BT + tl.arange(0, BT)
    c = pid_c * BC + tl.arange(0, BC)
    mc = c < CC                                                         # channel-boundary mask: any BC is safe
    xb = x_ptr + b.to(tl.int64) * T * XS                                # 64-bit: B * T * XS can pass 2^31
    acc = tl.zeros((BT, BC), dtype=tl.float32)
    for j in tl.static_range(KK):
        tt = t - (KK - 1) + j
        m = (tt[:, None] >= 0) & (tt[:, None] < T) & mc[None, :]
        xv = tl.load(xb + tt[:, None] * XS + c[None, :], mask=m, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + c * KK + j, mask=mc, other=0.0).to(tl.float32)
        acc += xv * wv[None, :]
    y = acc * tl.sigmoid(acc)
    tl.store(y_ptr + b.to(tl.int64) * T * CC + t[:, None] * CC + c[None, :], y.to(y_ptr.dtype.element_ty),
             mask=(t[:, None] < T) & mc[None, :])
    if pid_t == 0:  # the conv state: the last K inputs (zero where T-K+j < 0), an exact copy
        jj = tl.arange(0, KK)
        ts = T - KK + jj
        sv = tl.load(xb + ts[None, :] * XS + c[:, None], mask=(ts[None, :] >= 0) & mc[:, None], other=0.0)
        tl.store(st_ptr + (b * CC + c[:, None]) * KK + jj[None, :], sv, mask=mc[:, None])


def conv1d_prefill_into(x, xs, B, T, weight, st):
    """x: B*T rows of stride xs (first C columns used); writes the conv state into st [B,C,K]; returns y [B,T,C]."""
    CC, KK = weight.shape
    y = torch.empty(B, T, CC, device=x.device, dtype=x.dtype)
    grid = lambda META: (triton.cdiv(T, META['BT']), triton.cdiv(CC, META['BC']), B)   # autotuner sets BT, BC
    _conv_prefill_kernel[grid](x, weight, y, st, T, xs, CC=CC, KK=KK)
    return y


def conv1d_prefill(x, weight):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16)."""
    B, T, CC = x.shape
    st = torch.empty(B, CC, weight.shape[1], device=x.device, dtype=x.dtype)
    return conv1d_prefill_into(x, CC, B, T, weight, st), st


# CANDIDATE (UNVERIFIED, not for submission): autotune BC / warps per batch size and dtype instead of
# the fixed heuristic. BC in (256, 512, 1024) all divide CC (CC % 1024 == 0), so no channel mask is needed.
# B is passed only so the autotuner can key on batch size. Benchmark vs submit-v6 before any ship.
_CONV_DECODE_CFGS = [triton.Config({'BC': bc}, num_warps=nw)
                     for bc in (256, 512, 1024) for nw in (2, 4, 8)]


@triton.autotune(configs=_CONV_DECODE_CFGS, key=['B', 'FP16'])
@triton.jit
def _conv_decode_kernel(x_ptr, st_ptr, w_ptr, y_ptr, XS, B, CC: tl.constexpr, BC: tl.constexpr, FP16: tl.constexpr = False):
    # A channel's four bf16 values are handled as one 64-bit word (oldest value in the low bits): the shift by one position
    # is a 16-bit right shift with x in the top bits, and state and weights take one load per channel instead of four.
    b = tl.program_id(1).to(tl.int64)
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    s = tl.load(st_ptr + b * CC + c)
    x = tl.load(x_ptr + b * XS + c).to(tl.int64)
    w = tl.load(w_ptr + c)
    s = ((s >> 16) & 0xFFFFFFFFFFFF) | (x << 48)
    tl.store(st_ptr + b * CC + c, s)
    acc = tl.zeros((BC,), dtype=tl.float32)
    for j in tl.static_range(4):
        if FP16:
            sj = (s >> (16 * j)).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
            wj = (w >> (16 * j)).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
        else:                                                                                  # bf16 bits -> fp32
            sj = (((s >> (16 * j)) & 0xFFFF).to(tl.int32) << 16).to(tl.float32, bitcast=True)
            wj = (((w >> (16 * j)) & 0xFFFF).to(tl.int32) << 16).to(tl.float32, bitcast=True)
        acc += sj * wj
    tl.store(y_ptr + b * CC + c, (acc * tl.sigmoid(acc)).to(y_ptr.dtype.element_ty))


def conv1d_decode_strided(x, xs, B, conv_state, weight):
    CC, KK = weight.shape
    assert KK == K and CC % 1024 == 0
    y = torch.empty(B, CC, device=x.device, dtype=x.dtype)
    grid = lambda META: (triton.cdiv(CC, META['BC']), B)                       # autotuner sets BC and num_warps
    _conv_decode_kernel[grid](x.view(torch.int16), conv_state.view(torch.int64), weight.view(torch.int64), y, xs, B,
                              CC=CC, FP16=x.dtype == torch.float16)
    return y


def conv1d_decode(x, conv_state, weight):
    """x [B,C] bf16, conv_state [B,C,K] bf16 (update in place), weight [C,K] bf16 -> y [B,C] bf16."""
    return conv1d_decode_strided(x, x.shape[1], x.shape[0], conv_state, weight)


# ============================================================================ Gated DeltaNet decode (one token)
@triton.jit
def _gdn_decode_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, s_ptr, o_ptr, AS,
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
    a = tl.load(a_ptr + bi * AS + h).to(tl.float32) + tl.load(dtb_ptr + h)
    sp = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(a)))
    g = -tl.exp(tl.load(alog_ptr + h)) * sp
    beta = tl.sigmoid(tl.load(b_ptr + bi * AS + h).to(tl.float32))
    sptr = s_ptr + bh * DD * DD + kd[:, None] * DD + vd[None, :]
    S = tl.load(sptr) * tl.exp(g)
    kv = tl.sum(S * k[:, None], axis=0)
    delta = (v - kv) * beta
    S = S + k[:, None] * delta[None, :]
    tl.store(sptr, S)
    o = tl.sum(S * q[:, None], axis=0)
    tl.store(o_ptr + bh * DD + vd, o.to(o_ptr.dtype.element_ty))


def gdn_decode_strided(qkv, a, b, ab_stride, A_log, dt_bias, state):
    B = qkv.shape[0]
    o = torch.empty(B, H, D, device=qkv.device, dtype=qkv.dtype)
    if torch.cuda.get_device_capability(qkv.device) >= (8, 0):
        BV = 16 if B >= 128 else 32                  # swept on an RTX 4060 Ti
    else:
        BV = 128 if B >= 32 else 32                  # swept on a Tesla T4
    _gdn_decode_kernel[(D // BV, B * H)](qkv, a, b, A_log, dt_bias, state, o, ab_stride, HH=H, DD=D, BV=BV, num_warps=4)
    return o


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (in place) -> o [B,H,D] bf16."""
    return gdn_decode_strided(qkv, a, b, H, A_log, dt_bias, state)


# ============================================================================ Gated DeltaNet prefill (gdnk_prefill.py)
def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    B = qkv.shape[0]
    S = torch.empty(B, H, D, D, device=qkv.device, dtype=torch.float32)
    return gdn_prefill_wy(qkv, a, b, H, A_log, dt_bias, S), S
