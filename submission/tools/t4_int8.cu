// Candidate: int8 x int8 matrix product for Turing GPUs (sm_75), same arithmetic as _gemm_w8a8 in gdnk_quant.py.
//   y[m, n] = SM * sum over groups g of 64 columns: (int32 dot of xq and wq in g) * xs[m, g] * ws[n, g]
// One block: 32 WM rows of x times 64 rows of w; one warp per 32 rows. The int32 accumulators start at the bit pattern of 1.5 * 2^23, so that
// reading them as fp32 and subtracting 1.5 * 2^23 converts them (|dot| <= 64 * 127^2 < 2^22): conversion instructions are slow on these GPUs.
#include <stdint.h>
typedef uint32_t u32; typedef uint16_t u16;
#define FN __device__ __forceinline__
#define UNROLL _Pragma("unroll")
FN float h2f(u32 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((u16)h)); return f; }
FN u32 f2h(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
FN void ldm(u32* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((u32)__cvta_generic_to_shared(p)) : "memory");
}
FN void mma8(int* c, u32 a, u32 b) {
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b));
}
constexpr int G = 64, BN = 64;
template <int WM> struct alignas(16) Buf { u32 a[32 * WM][G / 4], b[BN][G / 4]; float sa[32 * WM], sb[BN]; };

template <int WM>
FN void body(const uint4* X, const float* XS, const uint4* W, const u16* WS, u16* Y, int M, int N, int K, float SM, Buf<WM>* m) {
  constexpr int NT = 32 * WM, NB = 8 / WM;
  const int t = threadIdx.x, w = t >> 5, l = t & 31, NG = K / G, m0 = blockIdx.x * NT, n0 = blockIdx.y * BN;
  const int row = m0 + t;
  uint4 na[4], nb[NB];
  float nsa = 0.f, nsb[2 / WM + 1];
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  constexpr int NS = WM >= 2 ? 1 : 2;
  auto fetch = [&](int g) {
    UNROLL for (int i = 0; i < 4; i++) na[i] = row < M ? X[(size_t)row * (K / 16) + 4 * g + i] : z;
    nsa = row < M ? XS[(size_t)row * NG + g] : 0.f;
    UNROLL for (int i = 0; i < NB; i++) { const int j = i * NT + t, n = n0 + (j >> 2); nb[i] = n < N ? W[(size_t)n * (K / 16) + 4 * g + (j & 3)] : z; }
    UNROLL for (int i = 0; i < NS; i++) { const int n = n0 + i * NT + t; nsb[i] = i * NT + t < BN && n < N ? h2f(WS[(size_t)n * NG + g]) * SM : 0.f; }
  };
  auto put = [&](int g) {
    Buf<WM>& b = m[g & 1];
    UNROLL for (int i = 0; i < 4; i++) ((uint4*)b.a[t])[i] = na[i];
    b.sa[t] = nsa;
    UNROLL for (int i = 0; i < NB; i++) { const int j = i * NT + t; ((uint4*)b.b)[j] = nb[i]; }
    UNROLL for (int i = 0; i < NS; i++) if (i * NT + t < BN) b.sb[i * NT + t] = nsb[i];
  };
  float acc[4][8][2];
  UNROLL for (int i = 0; i < 4; i++) UNROLL for (int j = 0; j < 8; j++) acc[i][j][0] = acc[i][j][1] = 0.f;
  fetch(0); put(0);
  if (NG > 1) fetch(1);
  for (int g = 0; g < NG; g++) {
    __syncthreads();
#ifndef NOPUT
    if (g + 1 < NG) put(g + 1);
#endif
#ifndef NOFETCH
    if (g + 2 < NG) fetch(g + 2);
#endif
    const Buf<WM>& b = m[g & 1];
    int s[4][8][2];
    UNROLL for (int i = 0; i < 4; i++) UNROLL for (int j = 0; j < 8; j++) s[i][j][0] = s[i][j][1] = 0x4b400000;
    UNROLL for (int k = 0; k < 4; k++) {
      u32 a[4], c[8];
      ldm(a, b.a[32 * w + l] + 4 * k); ldm(c, b.b[l] + 4 * k); ldm(c + 4, b.b[32 + l] + 4 * k);
      UNROLL for (int i = 0; i < 4; i++) UNROLL for (int j = 0; j < 8; j++) 
#ifndef NOMMA
      mma8(s[i][j], a[i], c[j]);
#else
      s[i][j][0] ^= a[i] & c[j];
#endif
    }
#ifdef NOACC
    UNROLL for (int i = 0; i < 4; i++) UNROLL for (int j = 0; j < 8; j++) acc[i][j][0] = __int_as_float(__float_as_int(acc[i][j][0]) ^ s[i][j][0] ^ s[i][j][1]);
  }
  {
    const Buf<WM>& b = m[0]; int s[4][8][2] = {};
#endif
    float sa[4], sb[8][2];
    UNROLL for (int i = 0; i < 4; i++) sa[i] = b.sa[32 * w + 8 * i + (l >> 2)];
    UNROLL for (int j = 0; j < 8; j++) { const float2 q = *(const float2*)(b.sb + 8 * j + 2 * (l & 3)); sb[j][0] = q.x; sb[j][1] = q.y; }
    UNROLL for (int i = 0; i < 4; i++) UNROLL for (int j = 0; j < 8; j++) UNROLL for (int e = 0; e < 2; e++)
      acc[i][j][e] += (__int_as_float(s[i][j][e]) - 12582912.f) * sa[i] * sb[j][e];
  }
  UNROLL for (int i = 0; i < 4; i++) UNROLL for (int j = 0; j < 8; j++) {
    const int r = m0 + 32 * w + 8 * i + (l >> 2), n = n0 + 8 * j + 2 * (l & 3);
    if (r < M && n < N) *(u32*)(Y + (size_t)r * N + n) = f2h(acc[i][j][0]) | (f2h(acc[i][j][1]) << 16);
  }
}
#define GEMM(WM, OCC) extern "C" __global__ void __launch_bounds__(32 * WM, OCC) t4_gemm##WM(const uint4* X, const float* XS, const uint4* W, const u16* WS, \
    u16* Y, int M, int N, int K, float SM) { __shared__ Buf<WM> m[2]; body<WM>(X, XS, W, WS, Y, M, N, K, SM, m); }
GEMM(4, 2)
GEMM(2, 3)
GEMM(1, 4)
