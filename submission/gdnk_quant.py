"""int8 weight quantization for the backbone's matrix products (on GPUs before 8.0, only for batch-1 decode).

Weights: symmetric int8 with one fp16 scale per output row and group of 64 input columns. Prefill also quantizes the
activations to int8 (one scale per token and group of 64) and runs int8 tensor-core dots with int32 accumulation per
group. Decode keeps bf16 activations: an int8 value is exact in bf16, so only the weights are approximated there.
"""
import torch
import triton
import triton.language as tl

import gdnk_t4

GROUP = 64
# Launch settings, swept on an RTX 4060 Ti. gemm: (BM, BN, warps, stages); gemv / few-row gemm: (BN, warps, stages),
# with separate ones for the LM head (many more rows than the layer weights).
CFG = dict(gemm=(128, 128, 4, 3), glu=(64, 4, 3), gemv=(32, 8, 2), gemv_head=(8, 4, 1), few=(16, 2, 4), few_head=(16, 2, 3), prefetch=((64, 16), (32, 4)))
SCALE_DT = torch.float16         # storage of the weight scales (as 4096 x scale, which keeps them in fp16's normal range)


LEVELS = tuple(127.5 - 0.25 * i for i in range(31))     # candidates: the largest weight of a group maps to 120 ... 127.5


def best_scale(g):
    """Per group (last dimension), the scale with the least squared rounding error among max|w| / LEVELS."""
    m = g.abs().amax(-1).clamp_min(1e-9)
    best, err = m / 127, torch.full_like(m, float("inf"))
    for v in LEVELS:
        s = m / v
        q = (g / s[..., None]).round_().clamp_(-127, 127).mul_(s[..., None]).sub_(g).square_().sum(-1)
        best, err = torch.where(q < err, s, best), torch.minimum(q, err)
    return best


class QWeight:
    """[N, K] weight as int8 plus scales [N, K / GROUP]."""

    def __init__(self, w):
        self.N, self.K = self.shape = tuple(w.shape)
        self.next = None                                                # int8 data of the matrix a decode step uses next
        self.w = torch.empty(self.N, self.K, device=w.device, dtype=torch.int8)
        self.mul = 4096.0 if SCALE_DT == torch.float16 else 1.0
        self.s = torch.empty(self.N, self.K // GROUP, device=w.device, dtype=SCALE_DT)
        for i in range(0, self.N, 16384):                               # in slices, to keep the peak memory low
            g = w[i:i + 16384].float().view(-1, self.K // GROUP, GROUP)
            self.s[i:i + 16384] = best_scale(g) * self.mul
            s = self.s[i:i + 16384].float() / self.mul                  # quantize with the scale as stored
            self.w[i:i + 16384] = (g / s[..., None]).round().clamp(-127, 127).view(-1, self.K).to(torch.int8)


@triton.jit
def store_q8(v, q_ptr, s_ptr, K: tl.constexpr, G: tl.constexpr, row, g, k):
    """Quantize a tile v [groups, G] of token `row` and store it; g: group indices, k = arange(G)."""
    s = tl.maximum(tl.max(tl.abs(v), axis=1), 1e-9) / 127.0
    v = v / s[:, None]
    tl.store(q_ptr + row * K + g[:, None] * G + k[None, :], tl.where(v >= 0, v + 0.5, v - 0.5).to(tl.int32).to(tl.int8))
    tl.store(s_ptr + row * (K // G) + g, s)


class Q8:
    """int8 activations [M, K] with scales [M, K / GROUP]."""

    def __init__(self, M, K, device):
        self.shape = (M, K)
        self.device = device
        self.q = torch.empty(M, K, device=device, dtype=torch.int8)
        self.s = torch.empty(M, K // GROUP, device=device, dtype=torch.float32)


@triton.jit
def _quant_kernel(x_ptr, q_ptr, s_ptr, K: tl.constexpr, G: tl.constexpr, BG: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1) * BG + tl.arange(0, BG)
    k = tl.arange(0, G)
    x = tl.load(x_ptr + row * K + g[:, None] * G + k[None, :]).to(tl.float32)
    store_q8(x, q_ptr, s_ptr, K, G, row, g, k)


@triton.jit
def _gemm_w8a8(x_ptr, sx_ptr, w_ptr, sw_ptr, y_ptr, M, N, SM, K: tl.constexpr, G: tl.constexpr, BM: tl.constexpr,
               BN: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, G)
    mm, mn = m < M, n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, K // G):
        a = tl.load(x_ptr + m[:, None] * K + g * G + k[None, :], mask=mm[:, None], other=0)
        b = tl.load(w_ptr + n[None, :] * K + g * G + k[:, None], mask=mn[None, :], other=0)
        sa = tl.load(sx_ptr + m * (K // G) + g, mask=mm, other=0.0)
        sb = tl.load(sw_ptr + n * (K // G) + g, mask=mn, other=0.0).to(tl.float32)
        acc += tl.dot(a, b, out_dtype=tl.int32).to(tl.float32) * sa[:, None] * sb[None, :]
    tl.store(y_ptr + m[:, None] * N + n[None, :], (acc * SM).to(tl.bfloat16), mask=mm[:, None] & mn[None, :])


@triton.jit
def _gemm_glu_w8a8(x_ptr, sx_ptr, w_ptr, sw_ptr, q_ptr, s_ptr, M, SM, I: tl.constexpr, K: tl.constexpr, G: tl.constexpr,
                   BM: tl.constexpr):
    """MLP in one pass: rows n (gate) and I + n (up) of the merged weight for one output group of G units; writes
    silu(gate) * up as int8 with its scale. The bf16 roundings are those of separate kernels, but the two products
    (8 bytes per unit with the read-back) never go to memory."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    pg = tl.program_id(1)
    k = tl.arange(0, G)
    n = pg * G + k
    mm = m < M
    gate = tl.zeros((BM, G), dtype=tl.float32)
    up = tl.zeros((BM, G), dtype=tl.float32)
    for g in range(0, K // G):
        a = tl.load(x_ptr + m[:, None] * K + g * G + k[None, :], mask=mm[:, None], other=0)
        b = tl.load(w_ptr + n[None, :] * K + g * G + k[:, None])
        c = tl.load(w_ptr + (I + n[None, :]) * K + g * G + k[:, None])
        sa = tl.load(sx_ptr + m * (K // G) + g, mask=mm, other=0.0)[:, None]
        sb = tl.load(sw_ptr + n * (K // G) + g).to(tl.float32)[None, :]
        sc = tl.load(sw_ptr + (I + n) * (K // G) + g).to(tl.float32)[None, :]
        gate += tl.dot(a, b, out_dtype=tl.int32).to(tl.float32) * sa * sb
        up += tl.dot(a, c, out_dtype=tl.int32).to(tl.float32) * sa * sc
    gate = (gate * SM).to(tl.bfloat16).to(tl.float32)
    up = (up * SM).to(tl.bfloat16).to(tl.float32)
    v = ((gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32) * up).to(tl.bfloat16).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(v), axis=1), 1e-9) / 127.0
    v = v / s[:, None]
    tl.store(q_ptr + m[:, None] * I + n[None, :], tl.where(v >= 0, v + 0.5, v - 0.5).to(tl.int32).to(tl.int8), mask=mm[:, None])
    tl.store(s_ptr + m * (I // G) + pg, s, mask=mm)


def glu(x, W):
    """x: Q8 [M, K]; W: QWeight [2 I, K], gate rows then up rows -> silu(x gate^T) * (x up^T) as Q8 [M, I]."""
    M, I = x.shape[0], W.N // 2
    y = Q8(M, I, x.device)
    BM, nw, ns = CFG["glu"]
    _gemm_glu_w8a8[(triton.cdiv(M, BM), I // GROUP)](x.q, x.s, W.w, W.s, y.q, y.s, M, 1.0 / W.mul, I=I, K=W.K, G=GROUP,
                                                     BM=BM, num_warps=nw, num_stages=ns)
    return y


@triton.jit
def _gemm_w8(x_ptr, w_ptr, sw_ptr, y_ptr, M, N, SM, nx_ptr, K: tl.constexpr, G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
             PF: tl.constexpr, PL: tl.constexpr):
    """Few rows, bf16 activations: each program streams BN rows of W once and multiplies them with all rows of x.
    The last PF programs also ask for the first PF * PL * 4 KB of the next weight matrix (nx_ptr), so that DRAM keeps
    working while the small kernels in between run. It is only a hint (prefetch into L2): it cannot change a result."""
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    k = tl.arange(0, G)
    mm, mn = m < M, n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, K // G):
        a = tl.load(x_ptr + m[:, None] * K + g * G + k[None, :], mask=mm[:, None], other=0.0)
        b = tl.load(w_ptr + n[None, :].to(tl.int64) * K + g * G + k[:, None], mask=mn[None, :], other=0).to(tl.bfloat16)
        acc += tl.dot(a, b) * tl.load(sw_ptr + n.to(tl.int64) * (K // G) + g, mask=mn, other=0.0).to(tl.float32)[None, :]
    if PF > 0:
        i = tl.program_id(0) - (tl.num_programs(0) - PF)
        if (i >= 0) & (tl.program_id(1) == 0):
            for j in tl.static_range(PL):
                at = nx_ptr.to(tl.int64) + (i * PL + j).to(tl.int64) * 4096 + tl.arange(0, 128) * 32
                tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.b32 $0, 0;", "=r,l", [at], dtype=tl.int32, is_pure=False, pack=1)
    tl.store(y_ptr + m[:, None] * N + n[None, :], (acc * SM).to(y_ptr.dtype.element_ty), mask=mm[:, None] & mn[None, :])


@triton.jit
def _gemv_w8(x_ptr, w_ptr, sw_ptr, y_ptr, N, SM, K: tl.constexpr, G: tl.constexpr, BN: tl.constexpr):
    n = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    k = tl.arange(0, G)
    mn = n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for g in range(0, K // G):
        x = tl.load(x_ptr + g * G + k).to(tl.float32)
        w = tl.load(w_ptr + n[:, None] * K + g * G + k[None, :], mask=mn[:, None], other=0).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1) * tl.load(sw_ptr + n * (K // G) + g, mask=mn, other=0.0).to(tl.float32)
    tl.store(y_ptr + n, (acc * SM).to(y_ptr.dtype.element_ty), mask=mn)


def quantize(x):
    M, K = x.shape
    y = Q8(M, K, x.device)
    _quant_kernel[(M, K // GROUP // 4)](x, y.q, y.s, K=K, G=GROUP, BG=4, num_warps=4)
    return y


def matmul(x, W, small, nx=None, dt=None):
    """x [M, K] (bf16, or Q8 when not small) times a QWeight -> [M, N] bf16. small: decode or last-token products.
    dt: another output type (small products only)."""
    M, N, K = x.shape[0], W.N, W.K
    y = torch.empty(M, N, device=x.device, dtype=dt or (torch.bfloat16 if isinstance(x, Q8) else x.dtype))
    if not small:
        if not isinstance(x, Q8):
            x = quantize(x)
        BM, BN, nw, ns = CFG["gemm"]
        _gemm_w8a8[(triton.cdiv(M, BM), triton.cdiv(N, BN))](x.q, x.s, W.w, W.s, y, M, N, 1.0 / W.mul, K=K, G=GROUP,
                                                             BM=BM, BN=BN, num_warps=nw, num_stages=ns)
        return y
    head = N > 65536
    if M == 1:
        if x.dtype == torch.float16 and gdnk_t4.OPT["gemv"] != "bytes" and gdnk_t4.gemv(x, W, y):
            return y
        BN, nw, ns = CFG["gemv_head" if head else "gemv"]
        _gemv_w8[(triton.cdiv(N, BN),)](x, W.w, W.s, y, N, 1.0 / W.mul, K=K, G=GROUP, BN=BN, num_warps=nw, num_stages=ns)
    else:
        BM = 16 if M <= 16 else 32
        BN, nw, ns = CFG["few_head" if head else "few"]
        nx = W.next if nx is None else nx                               # what the step reads next: weights, or a state
        PF, PL = CFG["prefetch"][M > 16]                                # PF programs x PL x 4 KB
        if nx is None or triton.cdiv(N, BN) < PF or nx.numel() * nx.element_size() < PF * PL * 4096:
            nx, PF, PL = W.w, 0, 0
        _gemm_w8[(triton.cdiv(N, BN), triton.cdiv(M, BM))](x, W.w, W.s, y, M, N, 1.0 / W.mul, nx, K=K, G=GROUP, BM=BM,
                                                           BN=BN, PF=PF, PL=PL, num_warps=nw, num_stages=ns)
    return y
