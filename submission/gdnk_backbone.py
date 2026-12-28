"""Qwen3.5-0.8B backbone: merged projections, fused Triton kernels and a CUDA-graph decode step.

Prefill runs eagerly. Decode for one (batch, max_len) shape is recorded once as a CUDA graph over fixed buffers
(token ids, conv/ssm states, KV cache, a device-side position counter) and replayed for every later step, so the
245 kernel launches of a decode step cost one graph launch (at batch 1: gdnk_mega.py, a single kernel). Attention reads the current length from the device
counter, so the same graph serves every step. Rounding to bf16 (fp16 on GPUs without
bf16 tensor cores) happens at the same points as in the base model.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import gdnk_mega
import gdnk_t4
from gdnk_kernels import (D, H, conv1d_decode_strided, conv1d_prefill_into, gated_rmsnorm_strided)
from gdnk_lazy import PERIOD, History, gdn_decode_lazy
from gdnk_prefill import gdn_prefill_wy
from gdnk_quant import GROUP, Q8, QWeight, glu, matmul, store_q8


# ============================================================================ fused elementwise kernels
@triton.jit
def _add_rmsnorm_kernel(h_ptr, d_ptr, w_ptr, x_ptr, eps, HD: tl.constexpr, HAS_D: tl.constexpr):
    """h <- bf16(h + d) (if HAS_D); x = bf16(h / rms(h) * w), w = 1 + norm weight (zero-centred RMSNorm)."""
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, HD)
    h = tl.load(h_ptr + row * HD + c)
    if HAS_D:
        h = (h.to(tl.float32) + tl.load(d_ptr + row * HD + c).to(tl.float32)).to(x_ptr.dtype.element_ty)
        tl.store(h_ptr + row * HD + c, h)
    hf = h.to(tl.float32)
    r = tl.rsqrt(tl.sum(hf * hf, axis=0) / HD + eps)
    tl.store(x_ptr + row * HD + c, (hf * r * tl.load(w_ptr + c)).to(x_ptr.dtype.element_ty))


@triton.jit
def _add_rmsnorm_q8(h_ptr, d_ptr, w_ptr, q_ptr, s_ptr, eps, HD: tl.constexpr, G: tl.constexpr, HAS_D: tl.constexpr):
    """_add_rmsnorm_kernel with the normalized output (rounded to bf16 first) stored as int8 groups."""
    row = tl.program_id(0).to(tl.int64)
    g = tl.arange(0, HD // G)
    k = tl.arange(0, G)
    c = g[:, None] * G + k[None, :]
    h = tl.load(h_ptr + row * HD + c)
    if HAS_D:
        h = (h.to(tl.float32) + tl.load(d_ptr + row * HD + c).to(tl.float32)).to(tl.bfloat16)
        tl.store(h_ptr + row * HD + c, h)
    hf = h.to(tl.float32)
    r = tl.rsqrt(tl.sum(tl.sum(hf * hf, axis=1), axis=0) / HD + eps)
    store_q8((hf * r * tl.load(w_ptr + c)).to(tl.bfloat16).to(tl.float32), q_ptr, s_ptr, HD, G, row, g, k)


def add_rmsnorm(h, d, w, eps, q8=False):
    if q8:
        x = Q8(h.shape[0], h.shape[1], h.device)
        _add_rmsnorm_q8[(h.shape[0],)](h, h if d is None else d, w, x.q, x.s, eps, HD=h.shape[1], G=GROUP,
                                       HAS_D=d is not None, num_warps=4)
        return x
    x = torch.empty_like(h)
    _add_rmsnorm_kernel[(h.shape[0],)](h, h if d is None else d, w, x, eps, HD=h.shape[1], HAS_D=d is not None,
                                      num_warps=4)
    return x


@triton.jit
def _silu_mul_kernel(gu_ptr, y_ptr, I: tl.constexpr, BI: tl.constexpr):
    """gu = [gate | up] per row; y = bf16(bf16(silu(gate)) * up)."""
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BI + tl.arange(0, BI)
    g = tl.load(gu_ptr + row * 2 * I + c).to(tl.float32)
    u = tl.load(gu_ptr + row * 2 * I + I + c).to(tl.float32)
    s = (g * tl.sigmoid(g)).to(y_ptr.dtype.element_ty).to(tl.float32)
    tl.store(y_ptr + row * I + c, (s * u).to(y_ptr.dtype.element_ty))


@triton.jit
def _rmsnorm_q8_kernel(x_ptr, z_ptr, w_ptr, q_ptr, s_ptr, N, eps, ZS, HH: tl.constexpr, BN: tl.constexpr, DD: tl.constexpr,
                       G: tl.constexpr):
    """gated_rmsnorm (gdnk_kernels.py) that writes its output as int8 with one scale per G columns."""
    rows = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    cols = tl.arange(0, DD)
    m = rows[:, None] < N
    x = tl.load(x_ptr + rows[:, None] * DD + cols[None, :], mask=m, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + (rows // HH)[:, None] * ZS + (rows % HH)[:, None] * DD + cols[None, :], mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=1) / DD + eps)
    y = (x * r[:, None] * tl.load(w_ptr + cols)[None, :] * (z * tl.sigmoid(z))).to(tl.bfloat16).to(tl.float32)
    y = y.reshape(BN * (DD // G), G)
    g = tl.program_id(0).to(tl.int64) * BN * (DD // G) + tl.arange(0, BN * (DD // G))
    mg = g < N * (DD // G)
    s = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-9) / 127.0
    y = y / s[:, None]
    tl.store(q_ptr + g[:, None] * G + tl.arange(0, G)[None, :], tl.where(y >= 0, y + 0.5, y - 0.5).to(tl.int32).to(tl.int8), mask=mg[:, None])
    tl.store(s_ptr + g, s, mask=mg)


def gated_rmsnorm_q8(x, z, zs, weight, eps, M):
    y = Q8(M, H * D, x.device)
    BN = 8
    _rmsnorm_q8_kernel[(triton.cdiv(M * H, BN),)](x, z, weight, y.q, y.s, M * H, eps, zs, HH=H, BN=BN, DD=D, G=GROUP, num_warps=2)
    return y


def silu_mul(gu):
    M, I2 = gu.shape
    I = I2 // 2
    y = torch.empty(M, I, device=gu.device, dtype=gu.dtype)
    BI = 512
    _silu_mul_kernel[(M, I // BI)](gu, y, I=I, BI=BI, num_warps=4)
    return y


# ============================================================================ full-attention layer kernels
@triton.jit
def _attn_prep_kernel(p_ptr, PS, qw_ptr, kw_ptr, invf_ptr, pos_ptr, q_ptr, kc_ptr, vc_ptr, ML, T, eps,
                      NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, RD: tl.constexpr):
    """For token m (= b*T + t) and head j: zero-centred RMSNorm + partial RoPE of q (j < NH) or k (j >= NH); q goes
    to q_ptr [M, NH, HD]; k and v go into the KV cache at position pos0 + t. p_ptr: rows [q+gate | k | v]."""
    m = tl.program_id(0)
    j = tl.program_id(1)
    b = m // T
    pos = tl.load(pos_ptr) + m % T
    d = tl.arange(0, HD)
    HALF: tl.constexpr = RD // 2
    pd = tl.where(d < HALF, d + HALF, tl.where(d < RD, d - HALF, d))          # rotate_half partner
    ang = pos.to(tl.float32) * tl.load(invf_ptr + d % HALF)
    cs = tl.cos(ang).to(q_ptr.dtype.element_ty).to(tl.float32)
    sn = tl.sin(ang).to(q_ptr.dtype.element_ty).to(tl.float32)
    is_q = j < NH
    kv = j - NH
    row = p_ptr + m.to(tl.int64) * PS
    off = tl.where(is_q, j * 2 * HD, NH * 2 * HD + kv * HD)
    x = tl.load(row + off + d).to(tl.float32)
    xp = tl.load(row + off + pd).to(tl.float32)
    w = tl.where(is_q, tl.load(qw_ptr + d), tl.load(kw_ptr + d))
    wp = tl.where(is_q, tl.load(qw_ptr + pd), tl.load(kw_ptr + pd))
    r = tl.rsqrt(tl.sum(x * x, axis=0) / HD + eps)
    xn = (x * r * w).to(q_ptr.dtype.element_ty).to(tl.float32)
    xpn = (xp * r * wp).to(q_ptr.dtype.element_ty).to(tl.float32)
    rot = tl.where(d < HALF, -xpn, xpn)
    t1 = (xn * cs).to(q_ptr.dtype.element_ty).to(tl.float32)
    t2 = (rot * sn).to(q_ptr.dtype.element_ty).to(tl.float32)
    y = tl.where(d < RD, (t1 + t2).to(q_ptr.dtype.element_ty), xn.to(q_ptr.dtype.element_ty))
    if is_q:
        tl.store(q_ptr + (m.to(tl.int64) * NH + j) * HD + d, y)
    else:
        cb = ((b.to(tl.int64) * NKV + kv) * ML + pos) * HD
        tl.store(kc_ptr + cb + d, y)
        tl.store(vc_ptr + cb + d, tl.load(row + NH * 2 * HD + NKV * HD + kv * HD + d))


@triton.jit
def _attn_decode_split(q_ptr, kc_ptr, vc_ptr, pos_ptr, pm_ptr, pl_ptr, pa_ptr, ML, NS, scale,
                       NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, CH: tl.constexpr, BN: tl.constexpr):
    """Split-K decode attention. Program (b, kv head, split): the G = NH / NKV query heads of this kv head against
    keys [split * CH, split * CH + CH) of the cache (one tensor-core dot for all G heads), online softmax; writes the
    partial max, sum and weighted values. Splits past the current length write an empty partial."""
    b = tl.program_id(0)
    kv = tl.program_id(1)
    sp = tl.program_id(2)
    G: tl.constexpr = NH // NKV
    GP: tl.constexpr = 16                                               # G padded to the minimum dot size
    L = tl.load(pos_ptr) + 1
    d = tl.arange(0, HD)
    g = tl.arange(0, GP)
    gm = g < G
    q = tl.load(q_ptr + (b * NH + kv * G + g[:, None]) * HD + d[None, :], mask=gm[:, None], other=0.0)
    base = (b.to(tl.int64) * NKV + kv) * ML * HD
    m_i = tl.full([GP], float("-inf"), tl.float32)
    l_i = tl.zeros([GP], dtype=tl.float32)
    acc = tl.zeros([GP, HD], dtype=tl.float32)
    start = sp * CH
    end = tl.minimum(start + CH, L)
    for s in range(start, end, BN):
        n = s + tl.arange(0, BN)
        mk = n < end
        k = tl.load(kc_ptr + base + n[:, None] * HD + d[None, :], mask=mk[:, None], other=0.0)
        sc = tl.dot(q, tl.trans(k)) * scale
        sc = tl.where(mk[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        p = tl.exp(sc - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        v = tl.load(vc_ptr + base + n[:, None] * HD + d[None, :], mask=mk[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
    pb = ((b * NKV + kv) * NS + sp) * G + g
    tl.store(pm_ptr + pb, m_i, mask=gm)
    tl.store(pl_ptr + pb, l_i, mask=gm)
    tl.store(pa_ptr + pb[:, None].to(tl.int64) * HD + d[None, :], acc, mask=gm[:, None])


@triton.jit
def _attn_decode_merge(pm_ptr, pl_ptr, pa_ptr, p_ptr, PS, o_ptr, NS,
                       NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr):
    """Merge the splits of one (b, query head), then multiply by sigmoid(gate)."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    G: tl.constexpr = NH // NKV
    kv = h // G
    gi = h % G
    d = tl.arange(0, HD)
    M = tl.full([], float("-inf"), tl.float32)
    for sp in range(NS):
        M = tl.maximum(M, tl.load(pm_ptr + ((b * NKV + kv) * NS + sp) * G + gi))
    l = tl.full([], 0.0, tl.float32)
    acc = tl.zeros([HD], dtype=tl.float32)
    for sp in range(NS):
        pb = ((b * NKV + kv) * NS + sp) * G + gi
        wgt = tl.exp(tl.load(pm_ptr + pb) - M)                          # 0 for empty splits (max = -inf)
        l += wgt * tl.load(pl_ptr + pb)
        acc += wgt * tl.load(pa_ptr + pb.to(tl.int64) * HD + d)
    out = (acc / l).to(o_ptr.dtype.element_ty).to(tl.float32)
    gate = tl.load(p_ptr + b.to(tl.int64) * PS + h * 2 * HD + HD + d).to(tl.float32)
    sg = tl.sigmoid(gate).to(o_ptr.dtype.element_ty).to(tl.float32)
    tl.store(o_ptr + (b * NH + h) * HD + d, (out * sg).to(o_ptr.dtype.element_ty))


ATTN_CH = 64          # keys per split in decode attention


# ============================================================================ the backbone

# GEMMs and prefill attention run in fp16 on GPUs without bf16 tensor cores (compute capability < 8.0, e.g. the T4):
# there cuBLAS bf16 GEMMs and SDPA fall back to slow paths, while fp16 has tensor cores. All activations, the conv states and
# the KV cache are then fp16 as well (Backbone.dt), so nothing is converted between two kernels.
def _use_fp16(dev):
    return torch.cuda.get_device_capability(dev) < (8, 0)


# The logits are fp16: around 16, bf16 has steps of 1/8, so close candidates would tie and the argmax would be arbitrary among them.
LOGIT_DT = torch.float16


class DualWeight:
    """GPUs without bf16 tensor cores: fp16 for cuBLAS GEMMs, int8 for batch-1 decode, which is bound by weight reads."""

    def __init__(self, w):
        self.h, self.q, self.shape = w.half(), QWeight(w), w.shape


def mm(x, W, small=False, nx=None, dt=None):
    """x W^T, result in x's dtype. W: int8 QWeight, or a bf16 / fp16 tensor (cuBLAS). small: decode-size products."""
    if isinstance(W, DualWeight):
        W = W.q if small and x.shape[0] == 1 and tuple(W.shape) not in gdnk_t4.OPT["b1_fp16"] else W.h
    if isinstance(W, QWeight):
        return matmul(x, W, small, nx, dt)
    if W.dtype == x.dtype:
        return F.linear(x, W)
    return F.linear(x.to(W.dtype), W).to(x.dtype)


class _State:
    """Everything one batch shape needs, at fixed addresses (so a captured decode graph stays valid)."""

    def __init__(self, bb, B, ML):
        d, dev = bb.d, bb.device
        self.B, self.ML = B, ML
        self.conv = {i: torch.zeros(B, d.conv_dim, d.conv_k, device=dev, dtype=bb.dt) for i in d.gdn_layers}
        # Recurrent states: a third of what a large batch reads per step, so they are kept in fp16 there (fp32 at batch 1).
        sdt = torch.float32 if B == 1 else STATE_DT
        self.ssm = {i: torch.zeros(B, H, D, D, device=dev, dtype=sdt) for i in d.gdn_layers}
        self.kc = {i: torch.zeros(B, d.n_kv_heads, ML, d.head_dim, device=dev, dtype=bb.dt) for i in d.attn_layers}
        self.vc = {i: torch.zeros_like(self.kc[i]) for i in d.attn_layers}
        self.pos = torch.zeros(1, device=dev, dtype=torch.int32)       # position of the next token
        G = d.n_heads // d.n_kv_heads
        self.ns = triton.cdiv(ML, ATTN_CH)                              # decode-attention splits (fixed per shape)
        self.pm = torch.empty(B, d.n_kv_heads, self.ns, G, device=dev, dtype=torch.float32)
        self.pl = torch.empty_like(self.pm)
        self.pa = torch.empty(B, d.n_kv_heads, self.ns, G, d.head_dim, device=dev, dtype=torch.float32)
        self.ids = torch.zeros(B, device=dev, dtype=torch.int64)
        self.hist = {i: History(B, dev) for i in d.gdn_layers}          # deferred state updates (gdnk_lazy.py)
        self.n = torch.zeros(1, device=dev, dtype=torch.int32)          # how many are pending, on the GPU ...
        self.pending = 0                                                # ... and on the host
        self.graphs = None                                              # {flush: (graph, logits)}


class _StateView:
    """Batch rows [b0, b1) of a _State (views into the same buffers), for prefill in groups."""

    def __init__(self, st, b0, b1):
        self.B, self.ML, self.pos = b1 - b0, st.ML, st.pos
        self.conv = {i: t[b0:b1] for i, t in st.conv.items()}
        self.ssm = {i: t[b0:b1] for i, t in st.ssm.items()}
        self.kc = {i: t[b0:b1] for i, t in st.kc.items()}
        self.vc = {i: t[b0:b1] for i, t in st.vc.items()}


PREFILL_TOKENS = 16384
SMALL_ROWS = 32           # prefills of at most this many tokens use the decode products (bf16 activations, W streamed once)
STATE_DT = torch.float16   # recurrent states for batches above 1; all arithmetic on them is fp32


class Backbone:
    def __init__(self, weights, dims):
        W, d = weights, dims
        self.d = d
        self.device = W["embed_tokens.weight"].device
        f1 = lambda t: (1.0 + t.float()).contiguous()                  # zero-centred norm weight
        self.embed = W["embed_tokens.weight"]
        self.final_w = f1(W["norm.weight"])
        self.layers = []
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            L = dict(gdn=t == "linear_attention", in_w=f1(W[p + "input_layernorm.weight"]),
                     post_w=f1(W[p + "post_attention_layernorm.weight"]),
                     gu=torch.cat([W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"]]).contiguous(),
                     down=W[p + "mlp.down_proj.weight"])
            if L["gdn"]:
                q = p + "linear_attn."
                L.update(proj=torch.cat([W[q + "in_proj_qkv.weight"], W[q + "in_proj_z.weight"],
                                         W[q + "in_proj_b.weight"], W[q + "in_proj_a.weight"]]).contiguous(),
                         out=W[q + "out_proj.weight"], conv_w=W[q + "conv1d.weight"].squeeze(1).contiguous(),
                         A_log=W[q + "A_log"].float().contiguous(), dt_bias=W[q + "dt_bias"].float().contiguous(),
                         norm_w=W[q + "norm.weight"].float().contiguous())
            else:
                q = p + "self_attn."
                L.update(proj=torch.cat([W[q + "q_proj.weight"], W[q + "k_proj.weight"], W[q + "v_proj.weight"]]).contiguous(),
                         o=W[q + "o_proj.weight"], qn=f1(W[q + "q_norm.weight"]), kn=f1(W[q + "k_norm.weight"]))
            self.layers.append(L)
        rd = d.rotary_dim
        self.inv_freq = 1.0 / (d.rope_theta ** (torch.arange(0, rd, 2, dtype=torch.float, device=self.device) / rd))
        C = d.conv_dim
        self.z_off, self.b_off, self.a_off = C, C + H * D, C + H * D + H
        self.head = self.embed                                          # tied LM head
        self.fp16 = _use_fp16(self.device)
        self.dt = torch.float16 if self.fp16 else torch.bfloat16        # type of the activations
        if self.fp16:
            for L in self.layers:
                for k in ("proj", "gu", "down", "out", "o"):
                    if k in L:
                        L[k] = DualWeight(L[k])
                if L["gdn"]:
                    L["conv_w"] = L["conv_w"].half()
            self.head = DualWeight(self.embed)
            self.embed = self.head.h
        else:
            for L in self.layers:
                for k in ("proj", "gu", "down", "out", "o"):
                    if k in L:
                        L[k] = QWeight(L[k])
            self.head = QWeight(self.embed)
            order = [L[k] for L in self.layers for k in ("proj", "out" if L["gdn"] else "o", "gu", "down")] + [self.head]
            for W0, W1 in zip(order, order[1:] + order[:1]):
                W0.next = W1.w
        self.st = None
        self.mega, self.mega_used = None, False
        if not self.fp16:
            self.mega = gdnk_mega.create(self)                          # batch-1 decode in one kernel, or None

    def new_state(self, B, ML):
        return _State(self, B, ML)

    # ------------------------------------------------------------------ mixers
    def _gdn(self, i, L, x, st, B, T):
        PS = L["proj"].shape[0]
        proj = mm(x, L["proj"], st.small, st.ssm[i] if T == 0 else None)  # [B*T, C + 2048 + 16 + 16]
        a, b = proj[:, self.a_off:], proj[:, self.b_off:]
        if T == 0:                                                      # decode
            y = conv1d_decode_strided(proj, PS, B, st.conv[i], L["conv_w"])
            o = gdn_decode_lazy(y, a, b, PS, L["A_log"], L["dt_bias"], st.ssm[i], st.hist[i], st.n, st.flush)
            M = B
        else:
            y = conv1d_prefill_into(proj, PS, B, T, L["conv_w"], st.conv[i])
            o = gdn_prefill_wy(y, a, b, PS, L["A_log"], L["dt_bias"], st.ssm[i])
            M = B * T
        if not st.small and not self.fp16:
            return mm(gated_rmsnorm_q8(o, proj[:, self.z_off:], PS, L["norm_w"], self.d.eps, M), L["out"])
        yn = gated_rmsnorm_strided(o.view(-1, D), proj[:, self.z_off:], PS, L["norm_w"], self.d.eps)
        return mm(yn.view(M, H * D), L["out"], st.small)

    def _attn(self, i, L, x, st, B, T):
        d = self.d
        NH, NKV, HD = d.n_heads, d.n_kv_heads, d.head_dim
        PS = L["proj"].shape[0]
        proj = mm(x, L["proj"], st.small)  # [M, NH*2*HD + 2*NKV*HD]
        M = proj.shape[0]
        q = torch.empty(M, NH, HD, device=proj.device, dtype=proj.dtype)
        _attn_prep_kernel[(M, NH + NKV)](proj, PS, L["qn"], L["kn"], self.inv_freq, st.pos, q, st.kc[i], st.vc[i],
                                         st.ML, max(T, 1), d.eps, NH=NH, NKV=NKV, HD=HD, RD=d.rotary_dim, num_warps=4)
        if T == 0 and self.fp16 and gdnk_t4.OPT["attn"] == "blas":
            o = gdnk_t4.attn_decode(q, st.kc[i], st.vc[i], st.pos, proj, HD ** -0.5)
        elif T == 0:
            o = torch.empty(B, NH * HD, device=proj.device, dtype=proj.dtype)
            _attn_decode_split[(B, NKV, st.ns)](q, st.kc[i], st.vc[i], st.pos, st.pm, st.pl, st.pa, st.ML, st.ns,
                                                HD ** -0.5, NH=NH, NKV=NKV, HD=HD, CH=ATTN_CH, BN=32, num_warps=4)
            _attn_decode_merge[(B, NH)](st.pm, st.pl, st.pa, proj, PS, o, st.ns, NH=NH, NKV=NKV, HD=HD, num_warps=4)
        else:
            qh = q.view(B, T, NH, HD).transpose(1, 2)
            K, V = st.kc[i][:, :, :T], st.vc[i][:, :, :T]
            if self.fp16:                                               # no flash attention there, and the memory-efficient
                K, V = (t.repeat_interleave(NH // NKV, dim=1) for t in (K, V))      # kernel needs as many K, V heads as q heads
            out = F.scaled_dot_product_attention(qh, K, V, is_causal=True, enable_gqa=not self.fp16, scale=HD ** -0.5)
            if self.fp16 and gdnk_t4.OPT["gate"] == "fused":
                return mm(gdnk_t4.gate(out, proj, T), L["o"], st.small)
            gate = proj[:, :NH * 2 * HD].unflatten(1, (NH, 2 * HD))[:, :, HD:]
            o = (out.transpose(1, 2).reshape(M, NH, HD) * torch.sigmoid(gate)).reshape(M, NH * HD)
        return mm(o, L["o"], st.small)

    def _layers(self, h, st, B, T):
        eps = self.d.eps
        n = len(self.layers)
        st.small = T == 0 or B * T <= SMALL_ROWS
        q8 = not st.small and not self.fp16                             # prefill activations as int8
        x = add_rmsnorm(h, None, self.layers[0]["in_w"], eps, q8)
        for i, L in enumerate(self.layers):
            y = self._gdn(i, L, x, st, B, T) if L["gdn"] else self._attn(i, L, x, st, B, T)
            x = add_rmsnorm(h, y, L["post_w"], eps, q8)
            y = glu(x, L["gu"]) if q8 else silu_mul(mm(x, L["gu"], st.small))
            y = mm(y, L["down"], st.small)
            last = i + 1 == n
            x = add_rmsnorm(h, y, self.final_w if last else self.layers[i + 1]["in_w"], eps, q8 and not last)
        return x

    def _decode_step(self, st, flush):
        if st.B == 1 and self.mega is not None:
            self.mega_used = True
            return self.mega.step(st, flush)
        return self.triton_step(st, flush)

    def triton_step(self, st, flush):
        st.flush = flush
        h = F.embedding(st.ids, self.embed)
        logits = mm(self._layers(h, st, st.B, 0), self.head, True, dt=LOGIT_DT)
        st.pos.add_(1)
        if flush:
            st.n.zero_()
        else:
            st.n.add_(1)
        return logits

    # ------------------------------------------------------------------ interface
    @torch.no_grad()
    def prefill(self, input_ids, max_len):
        B, T = input_ids.shape
        if self.mega_used:                                              # did a wait inside the decode kernel time out?
            self.mega_used = False
            if self.mega.error():
                self.mega, self.st = None, None                         # from now on, the Triton decode
        if self.st is None or (self.st.B, self.st.ML) != (B, max_len):
            self.st = None                                              # free the previous shape first
            if self.mega is not None:
                self.mega.cache.clear()
            self.st = _State(self, B, max_len)
        st = self.st
        st.pos.zero_()
        st.n.zero_()
        st.pending = 0
        # Sequences are independent, so a large batch is processed in groups of at most PREFILL_TOKENS tokens:
        # this bounds the activation and scratch memory (64 x 4096 tokens at once would need ~15 GB more).
        G = max(1, min(B, PREFILL_TOKENS // T))
        out = []
        for b0 in range(0, B, G):
            b1 = min(B, b0 + G)
            sv = st if (b0, b1) == (0, B) else _StateView(st, b0, b1)
            h = F.embedding(input_ids[b0:b1].reshape(-1), self.embed)
            x = self._layers(h, sv, b1 - b0, T)
            out.append(mm(x.view(b1 - b0, T, -1)[:, -1].contiguous(), self.head, True, dt=LOGIT_DT))
        st.pos.fill_(T)
        return out[0] if len(out) == 1 else torch.cat(out)

    @torch.no_grad()
    def decode(self, input_ids):
        st = self.st
        st.ids.copy_(input_ids)
        flush = st.pending == PERIOD - 1                                # this step writes the recurrent states back
        st.pending = 0 if flush else st.pending + 1
        if st.graphs is None:
            out = self._decode_step(st, flush)                          # eager (also compiles the kernels)
            graphs, pool = {}, None
            for f in (False, True):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):                    # records only; nothing runs here
                    logits = self._decode_step(st, f)
                graphs[f], pool = (g, logits), g.pool()
            st.graphs = graphs
            return out
        g, logits = st.graphs[flush]
        g.replay()
        return logits.clone()
