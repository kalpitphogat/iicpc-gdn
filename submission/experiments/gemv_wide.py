"""DRAFT, UNTESTED ON GPU. Not imported by the submission.

Batch-1 decode: the int8 matrix-vector product with 2 or 4 groups of 64 columns loaded per step, for the matrices that
have only 1024 output rows (out_proj, down_proj, the attention o_proj): 48 of the 97 products of a step.

Why it might help (a hypothesis to test, not a finding): _gemv_w8 loads BN rows x 64 columns per step with 2 pipeline
stages. Over all programs that is at most N x 64 x 2 = 128 KB of int8 in flight for N = 1024, about 4 KB per SM on 34
SMs, whatever BN is. To sustain 288 GB/s / 34 = 8.5 GB/s per SM at a load latency of 1 to 2 us, an SM needs about 8 to
17 KB in flight. Loading 128 or 256 columns per step (or more stages) raises it 2 to 4 times. The latency is assumed.

Upper bound of the gain (arithmetic): those 48 products read 24 x 1024 x 2048 + 24 x 1024 x 3584 int8 weights plus
scales, about 143 MB, 0.50 ms at 288 GB/s. If they now run at half of peak they take about 1.0 ms, so at most about
0.5 ms of the 3.83 ms step. If the hypothesis is wrong, the gain is zero. Check by timing per shape (gemv_wide_test.py).
"""
import torch
import triton
import triton.language as tl

import gdnk_quant as Q

# (N, K) -> (BN, groups per step, warps, stages). Starting guesses; gemv_wide_test.py sweeps them.
CFG = {(1024, 2048): (32, 2, 8, 2), (1024, 3584): (32, 2, 8, 2)}


@triton.jit
def _gemv_w8_wide(x_ptr, w_ptr, sw_ptr, y_ptr, N, SM, K: tl.constexpr, G: tl.constexpr, BN: tl.constexpr, NG: tl.constexpr):
    n = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    W: tl.constexpr = G * NG
    k = tl.arange(0, W)
    mn = n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for i in range(0, K // W):
        x = tl.load(x_ptr + i * W + k).to(tl.float32)
        w = tl.load(w_ptr + n[:, None] * K + i * W + k[None, :], mask=mn[:, None], other=0).to(tl.float32)
        scale = tl.zeros((BN, W), dtype=tl.float32)
        for j in tl.static_range(NG):                       # one scale per group of G columns, as in _gemv_w8
            s = tl.load(sw_ptr + n * (K // G) + i * NG + j, mask=mn, other=0.0).to(tl.float32)
            scale = tl.where((k // G)[None, :] == j, s[:, None], scale)
        acc += tl.sum(w * x[None, :] * scale, axis=1)
    tl.store(y_ptr + n, (acc * SM).to(tl.bfloat16), mask=mn)


def gemv(x, W, cfg):
    """x [1, K] bf16, W a gdnk_quant.QWeight [N, K] -> [1, N] bf16."""
    BN, NG, nw, ns = cfg
    assert x.shape[0] == 1 and W.K % (Q.GROUP * NG) == 0
    y = torch.empty(1, W.N, device=x.device, dtype=torch.bfloat16)
    _gemv_w8_wide[(triton.cdiv(W.N, BN),)](x, W.w, W.s, y, W.N, 1.0 / W.mul, K=W.K, G=Q.GROUP, BN=BN, NG=NG,
                                          num_warps=nw, num_stages=ns)
    return y


def matmul(x, W, small):
    """Drop-in for gdnk_quant.matmul: the wide kernel for batch-1 products with a shape in CFG, else the original."""
    if small and x.shape[0] == 1 and W.shape in CFG:
        return gemv(x, W, CFG[W.shape])
    return Q.matmul(x, W, small)
