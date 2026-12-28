"""gdn_prefill in two kernels: no stored u, w, scaled q / k or chunk states.

With T = (I + tril(A, -1))^-1 the chunkwise (WY) form can be written on the raw inputs, S being the chunk's start state:
    X  = beta (v - e^gc k S),   v' = T X,   o = e^gc q S + attn v',   S <- e^gc_last S + (e^(gc_last - gc) k)^T v'
so stage 1 only has to produce T, attn (both BT x BT per chunk and head) and a few numbers per token. Stage 2 walks the
chunks in order, reads q, k, v from the input and writes o directly.
"""
import torch
import triton
import triton.language as tl

import gdnk_t4

H, D = 16, 128


@triton.jit
def _wy_prep(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, t_ptr, at_ptr, f_ptr, cd_ptr, tmp_ptr, T, NC, AS,
             HH: tl.constexpr, DD: tl.constexpr, BT: tl.constexpr, NB: tl.constexpr, NK: tl.constexpr = False):
    """Per (chunk, head): row factors f = [q scale e^gc | beta | beta e^gc k scale | e^(gc_last-gc) k scale], attn, T.
    NK: the k scale is a fifth row instead of a factor of rows 3 and 4 (the scan then works on unit k)."""
    ic = tl.program_id(0)
    bh = tl.program_id(1)
    bi, h = bh // HH, bh % HH
    CC: tl.constexpr = 3 * HH * DD
    DH: tl.constexpr = DD // 2
    r = tl.arange(0, BT)
    t = ic * BT + r
    tm = t < T
    d = tl.arange(0, DH)
    base = qkv_ptr + (bi * T + t[:, None]).to(tl.int64) * CC + h * DD + d[None, :]
    q0 = tl.load(base, mask=tm[:, None], other=0.0).to(tl.float32)
    q1 = tl.load(base + DH, mask=tm[:, None], other=0.0).to(tl.float32)
    k0 = tl.load(base + HH * DD, mask=tm[:, None], other=0.0).to(tl.float32)
    k1 = tl.load(base + HH * DD + DH, mask=tm[:, None], other=0.0).to(tl.float32)
    nq = tl.rsqrt(tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + 1e-6) * (1.0 / tl.sqrt(DD * 1.0))
    nk = tl.rsqrt(tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + 1e-6)
    av = tl.load(a_ptr + (bi * T + t) * AS + h, mask=tm, other=0.0).to(tl.float32) + tl.load(dtb_ptr + h)
    sp = tl.where(av > 20.0, av, tl.log(1.0 + tl.exp(av)))
    g = tl.where(tm, -tl.exp(tl.load(alog_ptr + h)) * sp, 0.0)
    beta = tl.where(tm, tl.sigmoid(tl.load(b_ptr + (bi * T + t) * AS + h, mask=tm, other=0.0).to(tl.float32)), 0.0)
    gc = tl.cumsum(g, axis=0)
    gl = tl.sum(g, axis=0)
    lower = r[:, None] >= r[None, :]
    decay = tl.where(lower, tl.exp(tl.where(lower, gc[:, None] - gc[None, :], 0.0)), 0.0)
    k0 = k0 * nk[:, None]
    k1 = k1 * nk[:, None]
    kk = tl.dot(k0, tl.trans(k0)) + tl.dot(k1, tl.trans(k1))
    qk = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * nq[:, None]
    c = (bh * NC + ic).to(tl.int64)
    mb = c * BT * BT + r[:, None] * BT + r[None, :]
    tl.store(at_ptr + mb, (qk * decay).to(at_ptr.dtype.element_ty))
    fb = f_ptr + c * (5 if NK else 4) * BT + r
    eg = tl.exp(gc)
    tl.store(fb, nq * eg)
    tl.store(fb + BT, beta)
    if NK:
        tl.store(fb + 2 * BT, beta * eg)
        tl.store(fb + 3 * BT, tl.exp(gl - gc))
        tl.store(fb + 4 * BT, nk)
    else:
        tl.store(fb + 2 * BT, beta * eg * nk)
        tl.store(fb + 3 * BT, tl.exp(gl - gc) * nk)
    tl.store(cd_ptr + c, tl.exp(gl))
    L = tl.where(r[:, None] > r[None, :], kk * beta[:, None] * decay, 0.0)
    # Inverse of I + L. The NB diagonal 16 x 16 blocks are inverted together by row substitution (fp32); with
    # P = blockdiag^-1 (off-diagonal part), which is nilpotent, (I + L)^-1 = (I - P + P^2 - ... ) blockdiag^-1.
    tl.store(tmp_ptr + mb, L)
    tl.debug_barrier()
    s = tl.arange(0, 16)
    nb = tl.arange(0, NB)
    db = c * BT * BT + (nb[:, None, None] * 16 + s[None, :, None]) * BT + nb[:, None, None] * 16 + s[None, None, :]
    Ld = tl.load(tmp_ptr + db)
    row = s[None, :, None]
    X = tl.where(row == s[None, None, :], 1.0, 0.0) + Ld * 0.0
    for i in tl.static_range(1, 16):
        li = tl.sum(tl.where(row == i, Ld, 0.0), axis=1)                                        # [NB, 16]: row i of each block
        X = tl.where(row == i, X - tl.sum(li[:, :, None] * X, axis=1)[:, None, :], X)
    tl.store(tmp_ptr + db, X)
    tl.debug_barrier()
    same = (r[:, None] // 16) == (r[None, :] // 16)
    Di = tl.where(same, tl.load(tmp_ptr + mb), 0.0)
    P = tl.dot(Di, tl.where(same, 0.0, L))
    Ti = Di
    for _ in tl.static_range(NB - 1):                                                            # Horner: T <- D^-1 - P T
        Ti = Di - tl.dot(P, Ti)
    tl.store(t_ptr + mb, Ti.to(t_ptr.dtype.element_ty))


@triton.jit
def _wy_scan(qkv_ptr, t_ptr, at_ptr, f_ptr, cd_ptr, o_ptr, s_ptr, T, NC,
             HH: tl.constexpr, DD: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, DT: tl.constexpr, NK: tl.constexpr = False):
    """Per (head, block of value columns), sequential over chunks. DT: operand type of the products with the state.
    NK: scale k to unit length first. fp16 needs it: k scale is up to 1000 for a tiny k, and v' times that can pass 65504."""
    pv = tl.program_id(0)
    bh = tl.program_id(1)
    bi, h = bh // HH, bh % HH
    CC: tl.constexpr = 3 * HH * DD
    r = tl.arange(0, BT)
    d = tl.arange(0, DD)
    vd = pv * BV + tl.arange(0, BV)
    S = tl.zeros((DD, BV), dtype=tl.float32)
    for ic in range(NC):
        t = ic * BT + r
        tm = (t < T)[:, None]
        base = qkv_ptr + (bi * T + t[:, None]).to(tl.int64) * CC + h * DD
        q = tl.load(base + d[None, :], mask=tm, other=0.0).to(DT)
        c = (bh * NC + ic).to(tl.int64)
        fb = f_ptr + c * (5 if NK else 4) * BT + r
        k = tl.load(base + HH * DD + d[None, :], mask=tm, other=0.0)
        if NK:
            k = k.to(tl.float32) * tl.load(fb + 4 * BT)[:, None]
        k = k.to(DT)
        v = tl.load(base + 2 * HH * DD + vd[None, :], mask=tm, other=0.0).to(tl.float32)
        mb = c * BT * BT + r[:, None] * BT + r[None, :]
        Ti = tl.load(t_ptr + mb)
        at = tl.load(at_ptr + mb)
        Sd = S.to(DT)
        x = v * tl.load(fb + BT)[:, None] - tl.dot(k, Sd) * tl.load(fb + 2 * BT)[:, None]
        vn = tl.dot(Ti, x.to(Ti.dtype))
        o = tl.dot(q, Sd) * tl.load(fb)[:, None] + tl.dot(at, vn.to(at.dtype))
        S = S * tl.load(cd_ptr + c) + tl.dot(tl.trans(k), (vn * tl.load(fb + 3 * BT)[:, None]).to(DT))
        tl.store(o_ptr + ((bi * T + t[:, None]).to(tl.int64) * HH + h) * DD + vd[None, :], o.to(o_ptr.dtype.element_ty), mask=tm)
    tl.store(s_ptr + bh.to(tl.int64) * DD * DD + d[:, None] * DD + vd[None, :], S.to(s_ptr.dtype.element_ty))


CFG = {True: dict(BT=32, BV=32, pw=2, sw=4, ss=3),       # Ampere and newer (swept on an RTX 4060 Ti)
       False: dict(BT=16, BV=16, pw=4, sw=4, ss=1)}      # older GPUs (swept on a Tesla T4)


def gdn_prefill_wy(qkv, a, b, ab_stride, A_log, dt_bias, S, mat=None, dt=None, cfg=None):
    """qkv [B, T, C] bf16 contiguous; a, b: B*T rows of stride ab_stride. Writes the final state into S, returns o.
    mat: storage type of T and attn; dt: operand type of the products with the state. Both are bf16, or fp16 on GPUs without bf16 tensor cores."""
    new = torch.cuda.get_device_capability(qkv.device) >= (8, 0)
    c = {**CFG[new], **(cfg or {})}
    mat, dt = mat or (torch.bfloat16 if new else torch.float16), dt or (tl.bfloat16 if new else tl.float16)
    norm_k = dt == tl.float16                                           # see _wy_scan
    B, T, _ = qkv.shape
    BT, dev = c["BT"], qkv.device
    NC = triton.cdiv(T, BT)
    n = B * H * NC
    Ti = torch.empty(n, BT, BT, device=dev, dtype=mat)
    at = torch.empty_like(Ti)
    f = torch.empty(n, 5 if norm_k else 4, BT, device=dev, dtype=torch.float32)
    cd = torch.empty(n, device=dev, dtype=torch.float32)
    if not (norm_k and gdnk_t4.prep(qkv, a, b, A_log, dt_bias, Ti, at, f, cd, T, NC, ab_stride, BT)):
        tmp = torch.empty(n, BT, BT, device=dev, dtype=torch.float32)
        _wy_prep[(NC, B * H)](qkv, a, b, A_log, dt_bias, Ti, at, f, cd, tmp, T, NC, ab_stride,
                              HH=H, DD=D, BT=BT, NB=BT // 16, NK=norm_k, num_warps=c["pw"], num_stages=1)
    o = torch.empty(B, T, H, D, device=dev, dtype=qkv.dtype)
    if norm_k and gdnk_t4.OPT["scan"] != "triton" and gdnk_t4.scan(qkv, Ti, at, f, cd, o, S, T, NC, BT):
        return o
    _wy_scan[(D // c["BV"], B * H)](qkv, Ti, at, f, cd, o, S, T, NC, HH=H, DD=D, BT=BT, BV=c["BV"], DT=dt, NK=norm_k,
                                    num_warps=c["sw"], num_stages=c["ss"])
    return o
