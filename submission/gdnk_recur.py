"""gdn_prefill for GPUs whose tensor cores Triton cannot use (compute capability < 8.0, e.g. the T4).

One kernel, no matrix products: each program keeps a 128 x BV slice of one head's state in registers and walks the prompt
four tokens at a time. One pass over the slice gives S^T k and S^T q for all four tokens; their interactions need only the
scalars k_i.k_j and k_i.q_j; one more pass applies the decay and the four rank-one updates. Same recurrence, in fp32.
"""
import torch
import triton
import triton.language as tl

H, D = 16, 128


@triton.jit
def _token(base, a_ptr, b_ptr, al, db, i, T, CC, AS, HH: tl.constexpr, DD: tl.constexpr, kd, vd):
    """Token i of this head: normalized q and k, v, e^g and beta (a token past the end changes nothing)."""
    m = i < T
    p = base + i * CC
    q = tl.load(p + kd, mask=m, other=0.0).to(tl.float32)
    k = tl.load(p + HH * DD + kd, mask=m, other=0.0).to(tl.float32)
    v = tl.load(p + 2 * HH * DD + vd, mask=m, other=0.0).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * (1.0 / tl.sqrt(DD * 1.0))
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
    x = tl.load(a_ptr + i * AS, mask=m, other=0.0).to(tl.float32) + db
    e = tl.where(m, tl.exp(-al * tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))), 1.0)
    b = tl.where(m, tl.sigmoid(tl.load(b_ptr + i * AS, mask=m, other=0.0).to(tl.float32)), 0.0)
    return q, k, v, e, b


@triton.jit
def _recur_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, o_ptr, s_ptr, T, AS,
                  HH: tl.constexpr, DD: tl.constexpr, BV: tl.constexpr):
    pv = tl.program_id(0)
    bh = tl.program_id(1)
    bi, h = bh // HH, bh % HH
    CC: tl.constexpr = 3 * HH * DD
    kd = tl.arange(0, DD)
    vd = pv * BV + tl.arange(0, BV)
    base = qkv_ptr + bi.to(tl.int64) * T * CC + h * DD
    ap, bp = a_ptr + bi * T * AS + h, b_ptr + bi * T * AS + h
    op = o_ptr + (bi.to(tl.int64) * T * HH + h) * DD + vd
    al, db = tl.exp(tl.load(alog_ptr + h)), tl.load(dtb_ptr + h)
    S = tl.zeros((DD, BV), dtype=tl.float32)
    for t in range(0, T, 4):
        q1, k1, v1, e1, b1 = _token(base, ap, bp, al, db, t, T, CC, AS, HH, DD, kd, vd)
        q2, k2, v2, e2, b2 = _token(base, ap, bp, al, db, t + 1, T, CC, AS, HH, DD, kd, vd)
        q3, k3, v3, e3, b3 = _token(base, ap, bp, al, db, t + 2, T, CC, AS, HH, DD, kd, vd)
        q4, k4, v4, e4, b4 = _token(base, ap, bp, al, db, t + 3, T, CC, AS, HH, DD, kd, vd)
        E2 = e1 * e2
        E3 = E2 * e3
        E4 = E3 * e4
        d1 = b1 * (v1 - e1 * tl.sum(S * k1[:, None], axis=0))
        o1 = e1 * tl.sum(S * q1[:, None], axis=0) + tl.sum(k1 * q1, axis=0) * d1
        d2 = b2 * (v2 - E2 * tl.sum(S * k2[:, None], axis=0) - e2 * tl.sum(k1 * k2, axis=0) * d1)
        o2 = E2 * tl.sum(S * q2[:, None], axis=0) + e2 * tl.sum(k1 * q2, axis=0) * d1 + tl.sum(k2 * q2, axis=0) * d2
        d3 = b3 * (v3 - E3 * tl.sum(S * k3[:, None], axis=0) - e2 * e3 * tl.sum(k1 * k3, axis=0) * d1 - e3 * tl.sum(k2 * k3, axis=0) * d2)
        o3 = (E3 * tl.sum(S * q3[:, None], axis=0) + e2 * e3 * tl.sum(k1 * q3, axis=0) * d1 + e3 * tl.sum(k2 * q3, axis=0) * d2
              + tl.sum(k3 * q3, axis=0) * d3)
        w1, w2 = e2 * e3 * e4, e3 * e4
        d4 = b4 * (v4 - E4 * tl.sum(S * k4[:, None], axis=0) - w1 * tl.sum(k1 * k4, axis=0) * d1 - w2 * tl.sum(k2 * k4, axis=0) * d2
                   - e4 * tl.sum(k3 * k4, axis=0) * d3)
        o4 = (E4 * tl.sum(S * q4[:, None], axis=0) + w1 * tl.sum(k1 * q4, axis=0) * d1 + w2 * tl.sum(k2 * q4, axis=0) * d2
              + e4 * tl.sum(k3 * q4, axis=0) * d3 + tl.sum(k4 * q4, axis=0) * d4)
        S = (S * E4 + (w1 * k1)[:, None] * d1[None, :] + (w2 * k2)[:, None] * d2[None, :] + (e4 * k3)[:, None] * d3[None, :]
             + k4[:, None] * d4[None, :])
        tl.store(op + t * HH * DD, o1.to(tl.bfloat16))
        tl.store(op + (t + 1) * HH * DD, o2.to(tl.bfloat16), mask=t + 1 < T)
        tl.store(op + (t + 2) * HH * DD, o3.to(tl.bfloat16), mask=t + 2 < T)
        tl.store(op + (t + 3) * HH * DD, o4.to(tl.bfloat16), mask=t + 3 < T)
    tl.store(s_ptr + bh.to(tl.int64) * DD * DD + kd[:, None] * DD + vd[None, :], S)


def gdn_prefill_recur(qkv, a, b, ab_stride, A_log, dt_bias, S, BV=32, num_warps=4):
    """Same arguments as gdnk_prefill.gdn_prefill_wy: writes the final state into S, returns o."""
    B, T, _ = qkv.shape
    o = torch.empty(B, T, H, D, device=qkv.device, dtype=qkv.dtype)
    _recur_kernel[(D // BV, B * H)](qkv, a, b, A_log, dt_bias, o, S, T, ab_stride, HH=H, DD=D, BV=BV, num_warps=num_warps)
    return o
