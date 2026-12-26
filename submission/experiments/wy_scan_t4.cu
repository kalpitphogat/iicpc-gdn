// DRAFT, UNTESTED ON GPU. Not imported by the submission.
//
// Stage 2 (the sequential state scan) of gdn_prefill for Turing GPUs (sm_75, e.g. Tesla T4) with fp16 tensor cores,
// which tl.dot does not use there. Same formulas and same inputs as _wy_scan in ../gdnk_prefill.py, with chunk 16:
//     x = v beta - (k S) beta e^gc kscale;   v' = T x;   o = (q S) qscale e^gc + attn v';
//     S = S e^gc_last + k^T (v' e^(gc_last - gc) kscale)
// The state is accumulated in fp32 by the WMMA accumulator; its operands are fp16.
// One block of 4 warps per (32 value columns, head). Static shared memory: about 43 KB.
// WMMA usage follows NVIDIA's CUDA C++ Programming Guide, "Warp Matrix Functions".
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#ifndef GDN_EMU
#include <cuda_runtime.h>
#endif

namespace wy {
namespace wmma = nvcuda::wmma;
constexpr int H = 16, D = 128, BT = 16, BV = 32, CT = BV / 16, KT = D / 16, CC = 3 * H * D, THREADS = 128;

typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> FragA;
typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> FragAt;   // reads a row-major tile transposed
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> FragB;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> FragC;

struct alignas(32) Smem {
    __half q[BT][D], k[BT][D];       // raw q, k of the chunk
    __half Sh[D][BV];                // fp16 copy of the state: operand of k S and q S
    __half Ti[BT][BT], at[BT][BT];
    __half x[BT][BV], vn[BT][BV];
    float S[D][BV];
    float v[BT][BV];
    float A[BT][BV], B[BT][BV];      // fp32 products
    float f[4][BT];
};

__device__ __forceinline__ __half bf2h(__nv_bfloat16 x) { return __float2half(__bfloat162float(x)); }

__global__ void scan_kernel(const __nv_bfloat16* __restrict__ qkv, const __half* __restrict__ Tinv,
                            const __half* __restrict__ attn, const float* __restrict__ f, const float* __restrict__ cd,
                            __nv_bfloat16* __restrict__ o, float* __restrict__ s_out, int T, int NC) {
    __shared__ Smem m;
    const int tid = threadIdx.x, warp = tid / 32;
    const int pv = blockIdx.x, bh = blockIdx.y, bi = bh / H, h = bh % H, vd = pv * BV;
    const __nv_bfloat16* base = qkv + (long long)bi * T * CC + h * D;

    for (int e = tid; e < D * BV; e += THREADS) {
        m.S[e / BV][e % BV] = 0.f;
        m.Sh[e / BV][e % BV] = __float2half(0.f);
    }
    __syncthreads();

    for (int ic = 0; ic < NC; ++ic) {
        const int t0 = ic * BT;
        const long long c = (long long)bh * NC + ic;
        for (int e = tid; e < BT * D; e += THREADS) {
            const int r = e / D, d = e % D, t = t0 + r;
            m.q[r][d] = t < T ? bf2h(base[(long long)t * CC + d]) : __float2half(0.f);
            m.k[r][d] = t < T ? bf2h(base[(long long)t * CC + H * D + d]) : __float2half(0.f);
        }
        for (int e = tid; e < BT * BV; e += THREADS) {
            const int r = e / BV, j = e % BV, t = t0 + r;
            m.v[r][j] = t < T ? __bfloat162float(base[(long long)t * CC + 2 * H * D + vd + j]) : 0.f;
        }
        for (int e = tid; e < BT * BT; e += THREADS) {
            m.Ti[e / BT][e % BT] = Tinv[c * BT * BT + e];
            m.at[e / BT][e % BT] = attn[c * BT * BT + e];
        }
        for (int e = tid; e < 4 * BT; e += THREADS) m.f[e / BT][e % BT] = f[c * 4 * BT + e];
        const float decay = cd[c];
        __syncthreads();

        // A = k S (warps 0, 1), B = q S (warps 2, 3); one 16-column tile each, summed over the 8 key tiles
        {
            const int col = warp % CT;
            const __half* lhs = warp < CT ? &m.k[0][0] : &m.q[0][0];
            float* out = warp < CT ? &m.A[0][col * 16] : &m.B[0][col * 16];
            FragA a;
            FragB b;
            FragC acc;
            wmma::fill_fragment(acc, 0.f);
            for (int kt = 0; kt < KT; ++kt) {
                wmma::load_matrix_sync(a, lhs + kt * 16, D);
                wmma::load_matrix_sync(b, &m.Sh[kt * 16][col * 16], BV);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(out, acc, BV, wmma::mem_row_major);
        }
        __syncthreads();
        for (int e = tid; e < BT * BV; e += THREADS) {
            const int r = e / BV, j = e % BV;
            m.x[r][j] = __float2half(m.v[r][j] * m.f[1][r] - m.A[r][j] * m.f[2][r]);
        }
        __syncthreads();

        // v' = T x  (warps 0, 1)
        if (warp < CT) {
            FragA a;
            FragB b;
            FragC acc;
            wmma::fill_fragment(acc, 0.f);
            wmma::load_matrix_sync(a, &m.Ti[0][0], BT);
            wmma::load_matrix_sync(b, &m.x[0][warp * 16], BV);
            wmma::mma_sync(acc, a, b, acc);
            wmma::store_matrix_sync(&m.A[0][warp * 16], acc, BV, wmma::mem_row_major);
        }
        __syncthreads();
        for (int e = tid; e < BT * BV; e += THREADS) {
            const int r = e / BV, j = e % BV;
            m.vn[r][j] = __float2half(m.A[r][j]);
            m.x[r][j] = __float2half(m.A[r][j] * m.f[3][r]);     // x now holds the state-update operand
        }
        __syncthreads();

        // A = attn v'  (warps 0, 1), then o = B qscale + A
        if (warp < CT) {
            FragA a;
            FragB b;
            FragC acc;
            wmma::fill_fragment(acc, 0.f);
            wmma::load_matrix_sync(a, &m.at[0][0], BT);
            wmma::load_matrix_sync(b, &m.vn[0][warp * 16], BV);
            wmma::mma_sync(acc, a, b, acc);
            wmma::store_matrix_sync(&m.A[0][warp * 16], acc, BV, wmma::mem_row_major);
        }
        __syncthreads();
        for (int e = tid; e < BT * BV; e += THREADS) {
            const int r = e / BV, j = e % BV, t = t0 + r;
            if (t < T)
                o[(((long long)bi * T + t) * H + h) * D + vd + j] = __float2bfloat16(m.B[r][j] * m.f[0][r] + m.A[r][j]);
        }

        // S = S cd + k^T x : 8 x 2 tiles of 16 x 16, four per warp, accumulated in fp32
        for (int tile = warp; tile < KT * CT; tile += 4) {
            const int row = tile / CT, col = tile % CT;
            FragAt a;
            FragB b;
            FragC acc;
            wmma::load_matrix_sync(acc, &m.S[row * 16][col * 16], BV, wmma::mem_row_major);
            for (int i = 0; i < acc.num_elements; ++i) acc.x[i] *= decay;
            wmma::load_matrix_sync(a, &m.k[0][row * 16], D);
            wmma::load_matrix_sync(b, &m.x[0][col * 16], BV);
            wmma::mma_sync(acc, a, b, acc);
            wmma::store_matrix_sync(&m.S[row * 16][col * 16], acc, BV, wmma::mem_row_major);
        }
        __syncthreads();
        for (int e = tid; e < D * BV; e += THREADS) m.Sh[e / BV][e % BV] = __float2half(m.S[e / BV][e % BV]);
        __syncthreads();
    }
    for (int e = tid; e < D * BV; e += THREADS) s_out[(long long)bh * D * D + (e / BV) * D + vd + e % BV] = m.S[e / BV][e % BV];
}
}  // namespace wy

#ifndef GDN_EMU
extern "C" int wy_scan_launch(const void* qkv, const void* Tinv, const void* attn, const void* f, const void* cd, void* o,
                              void* state, int B, int T, int NC, void* stream) {
    wy::scan_kernel<<<dim3(wy::D / wy::BV, B * wy::H), wy::THREADS, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)qkv, (const __half*)Tinv, (const __half*)attn, (const float*)f, (const float*)cd,
        (__nv_bfloat16*)o, (float*)state, T, NC);
    return (int)cudaGetLastError();
}
#endif
