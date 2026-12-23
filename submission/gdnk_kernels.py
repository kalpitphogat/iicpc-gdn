"""Triton kernels for Qwen3.5-0.8B: the five Gated DeltaNet slots (with strided variants used by the backbone).

Fixed model sizes: H = 16 heads, D = 128, C = 6144 channels, K = 4 conv taps. Batch and length are free.
"""
import torch
import triton
import triton.language as tl

from gdnk_prefill import gdn_prefill_wy

H, D, C, K = 16, 128, 6144, 4
CHUNK = 64
L2_EPS = 1e-6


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
    tl.store(y_ptr + off, y.to(tl.bfloat16), mask=m)


def gated_rmsnorm_strided(x, z, zs, weight, eps):
    """x [N,D] contiguous; z addressed by token stride zs (see the kernel)."""
    N, DD = x.shape
    y = torch.empty_like(x)
    BN = 16 if N <= 4096 else 32
    _rmsnorm_kernel[(triton.cdiv(N, BN),)](x, z, weight, y, N, eps, zs, HH=H, BN=BN, DD=DD, num_warps=4)
    return y


def gated_rmsnorm(x, z, weight, eps):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16."""
    return gated_rmsnorm_strided(x, z, H * x.shape[1], weight, eps)


# ============================================================================ short causal convolution
@triton.jit
def _conv_prefill_kernel(x_ptr, w_ptr, y_ptr, st_ptr, T, XS, CC: tl.constexpr, KK: tl.constexpr,
                         BT: tl.constexpr, BC: tl.constexpr):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = tl.program_id(2)
    t = pid_t * BT + tl.arange(0, BT)
    c = pid_c * BC + tl.arange(0, BC)
    xb = x_ptr + b * T * XS
    acc = tl.zeros((BT, BC), dtype=tl.float32)
    for j in tl.static_range(KK):
        tt = t - (KK - 1) + j
        m = (tt[:, None] >= 0) & (tt[:, None] < T)
        xv = tl.load(xb + tt[:, None] * XS + c[None, :], mask=m, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + c * KK + j).to(tl.float32)
        acc += xv * wv[None, :]
    y = acc * tl.sigmoid(acc)
    tl.store(y_ptr + b * T * CC + t[:, None] * CC + c[None, :], y.to(tl.bfloat16), mask=t[:, None] < T)
    if pid_t == 0:  # the conv state: the last K inputs (zero where T-K+j < 0), an exact copy
        jj = tl.arange(0, KK)
        ts = T - KK + jj
        sv = tl.load(xb + ts[None, :] * XS + c[:, None], mask=ts[None, :] >= 0, other=0.0)
        tl.store(st_ptr + (b * CC + c[:, None]) * KK + jj[None, :], sv)


def conv1d_prefill_into(x, xs, B, T, weight, st):
    """x: B*T rows of stride xs (first C columns used); writes the conv state into st [B,C,K]; returns y [B,T,C]."""
    CC, KK = weight.shape
    y = torch.empty(B, T, CC, device=x.device, dtype=x.dtype)
    BT, BC = 32, 128
    grid = (triton.cdiv(T, BT), triton.cdiv(CC, BC), B)
    _conv_prefill_kernel[grid](x, weight, y, st, T, xs, CC=CC, KK=KK, BT=BT, BC=BC, num_warps=4)
    return y


def conv1d_prefill(x, weight):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16)."""
    B, T, CC = x.shape
    st = torch.empty(B, CC, weight.shape[1], device=x.device, dtype=x.dtype)
    return conv1d_prefill_into(x, CC, B, T, weight, st), st


@triton.jit
def _conv_decode_kernel(x_ptr, st_ptr, w_ptr, y_ptr, XS, CC: tl.constexpr, KK: tl.constexpr, BC: tl.constexpr):
    pid_c = tl.program_id(0)
    b = tl.program_id(1)
    c = pid_c * BC + tl.arange(0, BC)
    j = tl.arange(0, KK)
    sp = st_ptr + (b * CC + c[:, None]) * KK + j[None, :]
    nxt = tl.load(sp + 1, mask=j[None, :] < KK - 1, other=0.0)          # state[..., j+1]
    xv = tl.load(x_ptr + b * XS + c)
    new = tl.where(j[None, :] == KK - 1, xv[:, None], nxt)
    tl.store(sp, new)
    w = tl.load(w_ptr + c[:, None] * KK + j[None, :]).to(tl.float32)
    acc = tl.sum(new.to(tl.float32) * w, axis=1)
    tl.store(y_ptr + b * CC + c, (acc * tl.sigmoid(acc)).to(tl.bfloat16))


def conv1d_decode_strided(x, xs, B, conv_state, weight):
    CC, KK = weight.shape
    y = torch.empty(B, CC, device=x.device, dtype=x.dtype)
    BC = 256
    _conv_decode_kernel[(triton.cdiv(CC, BC), B)](x, conv_state, weight, y, xs, CC=CC, KK=KK, BC=BC, num_warps=4)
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
    tl.store(o_ptr + bh * DD + vd, o.to(tl.bfloat16))


def gdn_decode_strided(qkv, a, b, ab_stride, A_log, dt_bias, state):
    B = qkv.shape[0]
    o = torch.empty(B, H, D, device=qkv.device, dtype=qkv.dtype)
    BV = 16 if B >= 128 else 32                  # swept on a 4060 Ti: near the memory-bandwidth floor
    _gdn_decode_kernel[(D // BV, B * H)](qkv, a, b, A_log, dt_bias, state, o, ab_stride, HH=H, DD=D, BV=BV, num_warps=4)
    return o


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (in place) -> o [B,H,D] bf16."""
    return gdn_decode_strided(qkv, a, b, H, A_log, dt_bias, state)


# ============================================================================ Gated DeltaNet prefill (chunked)
# Stage 1, one program per (chunk, b*h), all chunks in parallel. For a chunk of 64 tokens it normalizes q, k, computes
# the cumulative log-decay gc, the intra-chunk matrices, and solves the unit-lower-triangular system I + L by
# block forward substitution.
# It writes w, u (the WY form), qd = q e^gc, kd = k e^(gc_last - gc), the masked attn matrix, and e^gc_last.
# Stage 2 (sequential over chunks) carries only the 128 x BV state and saves it at every chunk start; stage 3 then
# computes all chunk outputs in parallel. (Same split as flash-linear-attention's chunk_fwd_h / chunk_fwd_o.)
@triton.jit
def _gdn_chunk_qk16(qkv_ptr, qn_ptr, kn_ptr, T, NC, HH: tl.constexpr, DD: tl.constexpr, BT: tl.constexpr,
                    NQ: tl.constexpr):
    """l2-normalized q (scaled) and k of one (chunk, head) in fp16, [BH, NC, BT, DD] (rows past T are 0)."""
    ic = tl.program_id(0)
    bh = tl.program_id(1)
    bi = bh // HH
    h = bh % HH
    CC: tl.constexpr = 3 * HH * DD
    DQ: tl.constexpr = DD // NQ
    r = tl.arange(0, BT)
    t = ic * BT + r
    mk = (t < T)[:, None]
    d = tl.arange(0, DQ)
    base = qkv_ptr + bi * T * CC + t[:, None] * CC + h * DD + d[None, :]
    sq = tl.zeros([BT], dtype=tl.float32)
    sk = tl.zeros([BT], dtype=tl.float32)
    for qi in tl.static_range(NQ):
        qv = tl.load(base + qi * DQ, mask=mk, other=0.0).to(tl.float32)
        kv = tl.load(base + HH * DD + qi * DQ, mask=mk, other=0.0).to(tl.float32)
        sq += tl.sum(qv * qv, axis=1)
        sk += tl.sum(kv * kv, axis=1)
    nq = tl.rsqrt(sq + 1e-6) * (1.0 / tl.sqrt(DD * 1.0))
    nk = tl.rsqrt(sk + 1e-6)
    ob = (bh * NC + ic).to(tl.int64) * BT * DD + r[:, None] * DD + d[None, :]
    for qi in tl.static_range(NQ):
        qv = tl.load(base + qi * DQ, mask=mk, other=0.0).to(tl.float32) * nq[:, None]
        kv = tl.load(base + HH * DD + qi * DQ, mask=mk, other=0.0).to(tl.float32) * nk[:, None]
        tl.store(qn_ptr + ob + qi * DQ, qv.to(tl.float16))
        tl.store(kn_ptr + ob + qi * DQ, kv.to(tl.float16))


@triton.jit
def _gdn_chunk_prep(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr,
                    w_ptr, u_ptr, qd_ptr, kd_ptr, at_ptr, cd_ptr, l_ptr, f_ptr, uw_ptr, T, NC, AS,
                    HH: tl.constexpr, DD: tl.constexpr, BT: tl.constexpr, SB: tl.constexpr, PREC: tl.constexpr,
                    SCR: tl.constexpr, NQ: tl.constexpr, kk_ptr, qk_ptr, PRE: tl.constexpr):
    # The 128-wide head dimension is processed in NQ slices of DD/NQ columns, so every dot operand is at most
    # 64 x DD/NQ (NQ = 4: 32-wide slices, 18 KB of shared memory, so it also fits 64 KB GPUs such as the T4).
    ic = tl.program_id(0)
    bh = tl.program_id(1)
    bi = bh // HH
    h = bh % HH
    CC: tl.constexpr = 3 * HH * DD
    DQ: tl.constexpr = DD // NQ
    r = tl.arange(0, BT)
    t = ic * BT + r
    tm = t < T
    d = tl.arange(0, DQ)
    base = qkv_ptr + bi * T * CC + t[:, None] * CC + h * DD + d[None, :]
    mk = tm[:, None]
    sq = tl.zeros([BT], dtype=tl.float32)
    sk = tl.zeros([BT], dtype=tl.float32)
    for qi in tl.static_range(NQ):                                   # pass 1: row norms of q and k
        qv = tl.load(base + qi * DQ, mask=mk, other=0.0).to(tl.float32)
        kv = tl.load(base + HH * DD + qi * DQ, mask=mk, other=0.0).to(tl.float32)
        sq += tl.sum(qv * qv, axis=1)
        sk += tl.sum(kv * kv, axis=1)
    nq = tl.rsqrt(sq + 1e-6) * (1.0 / tl.sqrt(DD * 1.0))
    nk = tl.rsqrt(sk + 1e-6)
    av = tl.load(a_ptr + (bi * T + t) * AS + h, mask=tm, other=0.0).to(tl.float32) + tl.load(dtb_ptr + h)
    sp = tl.where(av > 20.0, av, tl.log(1.0 + tl.exp(av)))
    g = tl.where(tm, -tl.exp(tl.load(alog_ptr + h)) * sp, 0.0)
    beta = tl.where(tm, tl.sigmoid(tl.load(b_ptr + (bi * T + t) * AS + h, mask=tm, other=0.0).to(tl.float32)), 0.0)
    gc = tl.cumsum(g, axis=0)
    gl = tl.sum(tl.where(r == BT - 1, gc, 0.0), axis=0)
    diff = gc[:, None] - gc[None, :]
    lower = r[:, None] >= r[None, :]
    decay = tl.where(lower, tl.exp(tl.where(lower, diff, 0.0)), 0.0)
    eg = tl.exp(gc)
    ekd = tl.exp(gl - gc)
    ob = (bh * NC + ic) * BT * DD + r[:, None] * DD + d[None, :]
    kk = tl.zeros([BT, BT], dtype=tl.float32)
    qk = tl.zeros([BT, BT], dtype=tl.float32)
    for qi in tl.static_range(NQ):                                   # pass 2: kk^T, qk^T and the decayed q, k
        qv = tl.load(base + qi * DQ, mask=mk, other=0.0).to(tl.float32) * nq[:, None]
        kv = tl.load(base + HH * DD + qi * DQ, mask=mk, other=0.0).to(tl.float32) * nk[:, None]
        if not PRE:
            kk += tl.dot(kv, tl.trans(kv), input_precision=PREC)
            qk += tl.dot(qv, tl.trans(kv), input_precision=PREC)
        tl.store(qd_ptr + ob + qi * DQ, (qv * eg[:, None]).to(qd_ptr.dtype.element_ty))
        tl.store(kd_ptr + ob + qi * DQ, (kv * ekd[:, None]).to(kd_ptr.dtype.element_ty))
    if PRE:                                                          # k k^T and q k^T from cuBLAS (fp16 tensor cores)
        pb = (bh * NC + ic).to(tl.int64) * BT * BT + r[:, None] * BT + r[None, :]
        kk = tl.load(kk_ptr + pb).to(tl.float32)
        qk = tl.load(qk_ptr + pb).to(tl.float32)
    L = tl.where(r[:, None] > r[None, :], kk * beta[:, None] * decay, 0.0)
    tl.store(at_ptr + (bh * NC + ic) * BT * BT + r[:, None] * BT + r[None, :], (qk * decay).to(at_ptr.dtype.element_ty))
    tl.store(cd_ptr + bh * NC + ic, tl.exp(gl))
    # Solve (I + L) [u | w] = [beta v | beta e^gc k] by block forward substitution over SB-row blocks:
    #   X_i = inv(I + L_ii) (RHS_i - sum_{j<i} L_ij X_j).
    # inv(I + L_ii) is a small SB x SB forward substitution; the rest are tensor-core dots. L and the per-row
    # factors go through a per-chunk scratch area so blocks of them can be read back.
    sb = (bh * NC + ic) * BT
    lb = sb * BT
    tl.store(l_ptr + lb + r[:, None] * BT + r[None, :], L)
    tl.store(f_ptr + 2 * sb + r, beta)
    tl.store(f_ptr + 2 * sb + BT + r, beta * eg)
    tl.debug_barrier()
    s = tl.arange(0, SB)
    df = tl.arange(0, DD)
    cb = (bh * NC + ic) * BT * DD
    cb2 = 2 * cb
    for i in tl.static_range(BT // SB):
        rows = i * SB + s
        Lii = tl.load(l_ptr + lb + rows[:, None] * BT + rows[None, :])
        X = tl.where(s[:, None] == s[None, :], 1.0, 0.0)
        for ii in tl.static_range(1, SB):
            li = tl.sum(tl.where(s[:, None] == ii, Lii, 0.0), axis=0)
            X = tl.where(s[:, None] == ii, X - tl.sum(li[:, None] * X, axis=0)[None, :], X)
        tr = ic * BT + rows
        mr = (tr < T)[:, None]
        src = qkv_ptr + bi * T * CC + tr[:, None] * CC + h * DD + df[None, :]
        kr = tl.load(src + HH * DD, mask=mr, other=0.0).to(tl.float32)
        kr = kr * tl.rsqrt(tl.sum(kr * kr, axis=1) + 1e-6)[:, None]
        vr = tl.load(src + 2 * HH * DD, mask=mr, other=0.0).to(tl.float32)
        rv = vr * tl.load(f_ptr + 2 * sb + rows)[:, None]
        rk = kr * tl.load(f_ptr + 2 * sb + BT + rows)[:, None]
        for j in tl.static_range(i):
            cols = j * SB + s
            Lij = tl.load(l_ptr + lb + rows[:, None] * BT + cols[None, :])
            if SCR:
                uj = tl.load(uw_ptr + cb2 + cols[:, None] * DD + df[None, :])
                wj = tl.load(uw_ptr + cb2 + BT * DD + cols[:, None] * DD + df[None, :])
            else:
                uj = tl.load(u_ptr + cb + cols[:, None] * DD + df[None, :]).to(tl.float32)
                wj = tl.load(w_ptr + cb + cols[:, None] * DD + df[None, :]).to(tl.float32)
            rv -= tl.dot(Lij, uj, input_precision=PREC)
            rk -= tl.dot(Lij, wj, input_precision=PREC)
        xu = tl.dot(X, rv, input_precision=PREC)
        xw = tl.dot(X, rk, input_precision=PREC)
        if SCR:                                         # fp32 copies for later blocks when u, w are stored in bf16
            tl.store(uw_ptr + cb2 + rows[:, None] * DD + df[None, :], xu)
            tl.store(uw_ptr + cb2 + BT * DD + rows[:, None] * DD + df[None, :], xw)
        tl.store(u_ptr + cb + rows[:, None] * DD + df[None, :], xu.to(u_ptr.dtype.element_ty))
        tl.store(w_ptr + cb + rows[:, None] * DD + df[None, :], xw.to(w_ptr.dtype.element_ty))
        tl.debug_barrier()


@triton.jit
def _gdn_chunk_state(w_ptr, u_ptr, kd_ptr, cd_ptr, h_ptr, s_ptr, NC,
                     DD: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, PREC: tl.constexpr):
    """Sequential over chunks, one program per (value block, b*h): only the state recurrence.
    Saves the state at the start of every chunk (h) and overwrites u with vn = u - w S."""
    pid_v = tl.program_id(0)
    bh = tl.program_id(1)
    r = tl.arange(0, BT)
    d = tl.arange(0, DD)
    vd = pid_v * BV + tl.arange(0, BV)
    S = tl.zeros((DD, BV), dtype=tl.float32)
    for ic in range(NC):
        cb = (bh * NC + ic) * BT * DD
        tl.store(h_ptr + (bh * NC + ic).to(tl.int64) * DD * DD + d[:, None] * DD + vd[None, :], S.to(h_ptr.dtype.element_ty))
        w = tl.load(w_ptr + cb + r[:, None] * DD + d[None, :])
        up = u_ptr + cb + r[:, None] * DD + vd[None, :]
        vn = tl.load(up).to(tl.float32) - tl.dot(w, S.to(w.dtype), input_precision=PREC)
        tl.store(up, vn.to(u_ptr.dtype.element_ty))
        kd = tl.load(kd_ptr + cb + r[:, None] * DD + d[None, :])
        S = S * tl.load(cd_ptr + bh * NC + ic) + tl.dot(tl.trans(kd), vn.to(kd.dtype), input_precision=PREC)
    tl.store(s_ptr + bh * DD * DD + d[:, None] * DD + vd[None, :], S)


@triton.jit
def _gdn_chunk_out(qd_ptr, at_ptr, h_ptr, vn_ptr, o_ptr, T, NC,
                   HH: tl.constexpr, DD: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, PREC: tl.constexpr):
    """Parallel over (chunk, value block, b*h): o = (q e^gc) h + attn vn."""
    ic = tl.program_id(0)
    pid_v = tl.program_id(1)
    bh = tl.program_id(2)
    bi = bh // HH
    h = bh % HH
    r = tl.arange(0, BT)
    d = tl.arange(0, DD)
    vd = pid_v * BV + tl.arange(0, BV)
    cb = (bh * NC + ic) * BT * DD
    qd = tl.load(qd_ptr + cb + r[:, None] * DD + d[None, :])
    hs = tl.load(h_ptr + (bh * NC + ic).to(tl.int64) * DD * DD + d[:, None] * DD + vd[None, :])
    at = tl.load(at_ptr + (bh * NC + ic) * BT * BT + r[:, None] * BT + r[None, :])
    vn = tl.load(vn_ptr + cb + r[:, None] * DD + vd[None, :])
    o = tl.dot(qd, hs.to(qd.dtype), input_precision=PREC) + tl.dot(at, vn.to(at.dtype), input_precision=PREC)
    t = ic * BT + r
    tl.store(o_ptr + ((bi * T + t[:, None]) * HH + h) * DD + vd[None, :], o.to(tl.bfloat16), mask=t[:, None] < T)


PREFILL_PREC = "tf32"
H_DTYPE = torch.bfloat16    # per-chunk start states
INTER_DTYPE = torch.bfloat16  # w, u/vn, qd, kd, attn
# Launch settings of the three prefill stages, swept per GPU class (each within ~1% of its sweep's best):
#   Ampere and newer (swept on an RTX 4060 Ti) and pre-Ampere (swept on a Tesla T4, where 8 warps matter most).
PREFILL_CFG = {
    "sm80+": dict(PREP_SB=16, PREP_WARPS=4, STATE_WARPS=4, STATE_STAGES=2, BV_STATE=16, OUT_WARPS=8, BV_OUT=64),
    "sm75": dict(PREP_SB=16, PREP_WARPS=8, STATE_WARPS=8, STATE_STAGES=1, BV_STATE=16, OUT_WARPS=8, BV_OUT=16),
}
CFG_OVERRIDE = {}                # dev tools only


def _cfg(dev):
    base = PREFILL_CFG["sm80+" if torch.cuda.get_device_capability(dev) >= (8, 0) else "sm75"]
    return {**base, **CFG_OVERRIDE}
PREP_NQ = 4                     # head-dim slices in stage 1: 18 KB of shared memory, fits 64 KB GPUs such as the T4


PREP_MODE = "auto"               # k k^T and q k^T of stage 1 on cuBLAS fp16 tensor cores on GPUs with compute capability < 8.0


def _prep_on_cublas(dev):
    if PREP_MODE != "auto":
        return PREP_MODE == "cublas"
    return torch.cuda.get_device_capability(dev) < (8, 0)


OUT_MODE = "auto"                # stage 3 on cuBLAS fp16 tensor cores where Triton dots have none (compute capability < 8.0)


def _out_on_cublas(dev):
    if OUT_MODE != "auto":
        return OUT_MODE == "cublas"
    return torch.cuda.get_device_capability(dev) < (8, 0)


def _gdn_out_cublas(qd, at, hst, vn, o, B, T, NC):
    """Stage 3 as two batched fp16 GEMMs over all (head, chunk) pairs: o = (q e^gc) h_c + attn v'. Inputs are bounded
    (normalized q times decays <= 1, attn <= 1, states and v' far inside the fp16 range); fp32 accumulation in cuBLAS."""
    n = qd.shape[0] * NC
    out = torch.bmm(qd.view(n, CHUNK, D).half(), hst.view(n, D, D).half())
    out = torch.baddbmm(out, at.view(n, CHUNK, CHUNK).half(), vn.view(n, CHUNK, D).half())
    o.copy_(out.view(B, H, NC * CHUNK, D)[:, :, :T].transpose(1, 2))


def _prep_nq(dev):
    return PREP_NQ


def gdn_prefill_into(qkv, a, b, ab_stride, A_log, dt_bias, S, wu_dtype=None, h_dtype=None, qk_dtype=None):
    """qkv [B,T,C] contiguous; a, b: B*T rows of stride ab_stride; writes the final state into S. Returns o."""
    B, T, _ = qkv.shape
    NC = triton.cdiv(T, CHUNK)
    dev = qkv.device
    f32 = dict(device=dev, dtype=torch.float32)
    wu_dtype = wu_dtype or INTER_DTYPE
    qk = dict(device=dev, dtype=qk_dtype or INTER_DTYPE)
    w = torch.empty(B * H, NC, CHUNK, D, device=dev, dtype=wu_dtype)
    u = torch.empty_like(w)
    qd = torch.empty(B * H, NC, CHUNK, D, **qk)
    kd = torch.empty_like(qd)
    at = torch.empty(B * H, NC, CHUNK, CHUNK, **qk)
    scr = wu_dtype != torch.float32
    uw = torch.empty(B * H, NC, 2, CHUNK, D, **f32) if scr else w   # scratch: fp32 u, w for the block solve
    cd = torch.empty(B * H, NC, **f32)
    lsc = torch.empty(B * H, NC, CHUNK, CHUNK, **f32)          # scratch: L per chunk
    fsc = torch.empty(B * H, NC, 2, CHUNK, **f32)              # scratch: beta and beta e^gc per chunk
    pre = _prep_on_cublas(dev)
    if pre:
        n = B * H * NC
        qn = torch.empty(B * H, NC, CHUNK, D, device=dev, dtype=torch.float16)
        kn = torch.empty_like(qn)
        _gdn_chunk_qk16[(NC, B * H)](qkv, qn, kn, T, NC, HH=H, DD=D, BT=CHUNK, NQ=_prep_nq(dev), num_warps=4)
        kkb = torch.bmm(kn.view(n, CHUNK, D), kn.view(n, CHUNK, D).transpose(1, 2))
        qkb = torch.bmm(qn.view(n, CHUNK, D), kn.view(n, CHUNK, D).transpose(1, 2))
    else:
        kkb = qkb = cd
    _gdn_chunk_prep[(NC, B * H)](qkv, a, b, A_log, dt_bias, w, u, qd, kd, at, cd, lsc, fsc, uw, T, NC, ab_stride,
                                 HH=H, DD=D, BT=CHUNK, SB=_cfg(dev)["PREP_SB"], PREC=PREFILL_PREC, SCR=scr, NQ=_prep_nq(dev),
                                 kk_ptr=kkb, qk_ptr=qkb, PRE=pre, num_warps=_cfg(dev)["PREP_WARPS"], num_stages=1)
    o = torch.empty(B, T, H, D, device=dev, dtype=qkv.dtype)
    hst = torch.empty(B * H, NC, D, D, device=dev, dtype=h_dtype or H_DTYPE)
    cf = _cfg(dev)
    _gdn_chunk_state[(D // cf["BV_STATE"], B * H)](w, u, kd, cd, hst, S, NC, DD=D, BT=CHUNK, BV=cf["BV_STATE"],
                                                   PREC=PREFILL_PREC, num_warps=cf["STATE_WARPS"],
                                                   num_stages=cf["STATE_STAGES"])
    if _out_on_cublas(dev):
        _gdn_out_cublas(qd, at, hst, u, o, B, T, NC)
    else:
        _gdn_chunk_out[(NC, D // cf["BV_OUT"], B * H)](qd, at, hst, u, o, T, NC, HH=H, DD=D, BT=CHUNK, BV=cf["BV_OUT"],
                                                       PREC=PREFILL_PREC, num_warps=cf["OUT_WARPS"], num_stages=1)
    return o


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    B = qkv.shape[0]
    S = torch.empty(B, H, D, D, device=qkv.device, dtype=torch.float32)
    if torch.cuda.get_device_capability(qkv.device) >= (8, 0):
        return gdn_prefill_wy(qkv, a, b, H, A_log, dt_bias, S), S
    return gdn_prefill_into(qkv, a, b, H, A_log, dt_bias, S), S


