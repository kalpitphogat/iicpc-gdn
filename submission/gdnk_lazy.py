"""gdn_decode for the backbone with deferred state writes (same recurrence, fp32).

After n deferred steps the state is S_n = e^(G_n) S_0 + sum_i e^(G_n - G_i) k_i d_i^T, where k_i, d_i are the rank-one
updates and G_i the cumulative log-decay. A step needs only S^T k and S^T q, so it reads S_0 once, adds the small sum,
and appends (k, d, G) to a history. Every PERIOD-th step writes the state back: about half the state traffic overall.
"""
import torch
import triton
import triton.language as tl

H, D = 16, 128
ROWS = 16                        # history rows (the minimum tensor size of a Triton dot)
PERIOD = 8


@triton.jit
def _gdn_decode_lazy(y_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, s_ptr, kh_ptr, dh_ptr, gh_ptr, n_ptr, o_ptr, AS,
                     HH: tl.constexpr, DD: tl.constexpr, BV: tl.constexpr, R: tl.constexpr, FLUSH: tl.constexpr):
    pv = tl.program_id(0)
    bh = tl.program_id(1)
    bi, h = bh // HH, bh % HH
    n = tl.load(n_ptr)
    kd = tl.arange(0, DD)
    vd = pv * BV + tl.arange(0, BV)
    base = y_ptr + bi * 3 * HH * DD + h * DD
    q = tl.load(base + kd).to(tl.float32)
    k = tl.load(base + HH * DD + kd).to(tl.float32)
    v = tl.load(base + 2 * HH * DD + vd).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * (1.0 / tl.sqrt(DD * 1.0))
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
    a = tl.load(a_ptr + bi * AS + h).to(tl.float32) + tl.load(dtb_ptr + h)
    g = -tl.exp(tl.load(alog_ptr + h)) * tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(a)))
    beta = tl.sigmoid(tl.load(b_ptr + bi * AS + h).to(tl.float32))
    i = tl.arange(0, R)
    mi = i < n
    hb = (bh * R + i)[:, None] * DD
    G = tl.load(gh_ptr + bh * R + i, mask=mi, other=0.0)
    Gt = tl.sum(tl.where(i == n - 1, G, 0.0), axis=0) + g
    w = tl.where(mi, tl.exp(Gt - G), 0.0)
    Kh = tl.load(kh_ptr + hb + kd[None, :], mask=mi[:, None], other=0.0) * w[:, None]
    Dh = tl.load(dh_ptr + hb + vd[None, :], mask=mi[:, None], other=0.0)
    sp = s_ptr + bh * DD * DD + kd[:, None] * DD + vd[None, :]
    S = tl.load(sp).to(tl.float32) * tl.exp(Gt)
    Sk = tl.sum(S * k[:, None], axis=0) + tl.sum(tl.sum(Kh * k[None, :], axis=1)[:, None] * Dh, axis=0)
    dl = (v - Sk) * beta
    o = tl.sum(S * q[:, None], axis=0) + tl.sum(tl.sum(Kh * q[None, :], axis=1)[:, None] * Dh, axis=0) + tl.sum(k * q, axis=0) * dl
    tl.store(o_ptr + bh * DD + vd, o.to(o_ptr.dtype.element_ty))
    if FLUSH:
        S = S + tl.dot(tl.trans(Kh), Dh, input_precision="ieee") + k[:, None] * dl[None, :]
        tl.store(sp, S.to(s_ptr.dtype.element_ty))
    else:
        tl.store(dh_ptr + (bh * R + n) * DD + vd, dl)
        if pv == 0:
            tl.store(kh_ptr + (bh * R + n) * DD + kd, k)
            tl.store(gh_ptr + bh * R + n, Gt)


class History:
    def __init__(self, B, device):
        self.k = torch.zeros(B * H, ROWS, D, device=device, dtype=torch.float32)
        self.d = torch.zeros_like(self.k)
        self.g = torch.zeros(B * H, ROWS, device=device, dtype=torch.float32)


def gdn_decode_lazy(y, a, b, ab_stride, A_log, dt_bias, state, hist, n, flush):
    B = y.shape[0]
    o = torch.empty(B, H, D, device=y.device, dtype=y.dtype)
    BV = 32
    nw = 1 if torch.cuda.get_device_capability(y.device) >= (8, 0) else 4     # compared inside the decode step
    _gdn_decode_lazy[(D // BV, B * H)](y, a, b, A_log, dt_bias, state, hist.k, hist.d, hist.g, n, o, ab_stride,
                                       HH=H, DD=D, BV=BV, R=ROWS, FLUSH=flush, num_warps=nw)
    return o
