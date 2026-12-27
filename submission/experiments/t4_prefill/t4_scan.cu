// Second stage of gdn_prefill for GPUs without usable tensor cores (T4, compute capability 7.5), in plain fp32 FMAs.
// UNTESTED ON GPU. Same inputs, arithmetic and outputs as _wy_scan in gdnk_prefill.py with chunks of 16 tokens:
//   X = beta v - f2 (k S),  V = T X,  o = f0 (q S) + attn V,  S <- cd S + k^T (f3 V)
// A block owns 32 value columns of one head: thread = (half of the 128 rows, column), with its 64 state values in registers.
// A column needs one exchange between the two warps per chunk. The next chunk's data is loaded into registers during the
// products, so global memory latency is hidden without a second shared-memory buffer.
#include <cstdint>
#include <cstddef>
typedef uint32_t u32;
typedef uint64_t u64;
typedef uint16_t u16;
constexpr int H = 16, D = 128, C = 3 * H * D, BT = 16, BV = 32, HALF = D / 2;
constexpr int NT = 64;                                                     // threads per block: two warps
struct Smem {
  alignas(16) u16 qk[2 * D][BT];                                           // bf16 bits, [q rows | k rows][token]
  float part[2][2 * BT][BV], t[BT][BT], at[BT][BT], f[4][BT];
};
#ifdef MEGA_HOST
constexpr int NC = NT;
#include "../mega/host_emu.h"
#else
#include <cuda_runtime.h>
#define FN __device__ __forceinline__
#define UNROLL _Pragma("unroll")
FN int tid() { return threadIdx.x; }
FN int bid() { return blockIdx.x; }
FN void csync() { __syncthreads(); }
FN float asf(u32 v) { return __uint_as_float(v); }
FN u32 asu(float v) { return __float_as_uint(v); }
FN u32 f2b(float f) {                                                      // to bf16, nearest even (no bf16 instructions on sm_75)
  const u32 u = asu(f);
  return (u & 0x7fffffffu) > 0x7f800000u ? 0x7fffu : (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
#endif

FN void scan_body(const u16* qkv, const float* Tm, const float* At, const float* F, const float* Cd, u16* o, float* Sout, int T, int NCH, Smem& s) {
  const int t = tid(), warp = t >> 5, col = t & 31, bh = bid() / (D / BV), bi = bh / H, h = bh % H, vd = (bid() % (D / BV)) * BV + col;
  const int row0 = warp * HALF;
  const u16* base = qkv + (size_t)bi * T * C + h * D;
  float S[HALF];
  UNROLL for (int i = 0; i < HALF; i++) S[i] = 0.0f;
  uint4 nx[8];                                                             // the chunk being loaded: this thread's share
  float nv[BT], nf = 0.0f, ncd = 0.0f;
  float4 nt = make_float4(0.f, 0.f, 0.f, 0.f), na = nt;
  auto fetch = [&](int ic) {
    UNROLL for (int m = 0; m < 8; m++) {
      const int e = t + NT * m, tok = ic * BT + (e >> 5), x = e & 31;
      nx[m] = tok < T ? *(const uint4*)(base + (size_t)tok * C + (x < 16 ? 0 : H * D - D) + 8 * x) : make_uint4(0u, 0u, 0u, 0u);
    }
    UNROLL for (int j = 0; j < BT; j++) nv[j] = ic * BT + j < T ? asf((u32)base[(size_t)(ic * BT + j) * C + 2 * H * D + vd] << 16) : 0.0f;
    const size_t c = (size_t)bh * NCH + ic;
    nt = *(const float4*)(Tm + c * BT * BT + 4 * t);
    na = *(const float4*)(At + c * BT * BT + 4 * t);
    nf = F[c * 4 * BT + t];
    ncd = Cd[c];
  };
  fetch(0);
  for (int ic = 0; ic < NCH; ic++) {
    csync();                                                               // the previous chunk's shared memory is free
    UNROLL for (int m = 0; m < 8; m++) {
      const int e = t + NT * m, tok = e >> 5, x = 8 * (e & 31);
      UNROLL for (int b = 0; b < 4; b++) {
        const u32 w = (&nx[m].x)[b];
        s.qk[x + 2 * b][tok] = (u16)w;
        s.qk[x + 2 * b + 1][tok] = (u16)(w >> 16);
      }
    }
    ((float4*)s.t)[t] = nt;
    ((float4*)s.at)[t] = na;
    ((float*)s.f)[t] = nf;
    float v[BT];
    UNROLL for (int j = 0; j < BT; j++) v[j] = nv[j];
    const float cd = ncd;
    if (ic + 1 < NCH) fetch(ic + 1);
    csync();
    // k S and q S over this warp's 64 rows
    float a[2 * BT];
    UNROLL for (int j = 0; j < 2 * BT; j++) a[j] = 0.0f;
    UNROLL for (int i = 0; i < HALF; i++)
      UNROLL for (int g = 0; g < 2; g++)                                   // g = 0: k, 1: q
        UNROLL for (int p = 0; p < 2; p++) {
          const uint4 w = *(const uint4*)(s.qk[(g ? 0 : D) + row0 + i] + 8 * p);
          UNROLL for (int b = 0; b < 4; b++) {
            const u32 x = (&w.x)[b];
            a[g * BT + 8 * p + 2 * b] += asf(x << 16) * S[i];
            a[g * BT + 8 * p + 2 * b + 1] += asf(x & 0xffff0000u) * S[i];
          }
        }
    UNROLL for (int j = 0; j < 2 * BT; j++) s.part[warp][j][col] = a[j];
    csync();
    UNROLL for (int j = 0; j < 2 * BT; j++) a[j] += s.part[1 - warp][j][col];
    UNROLL for (int j = 0; j < BT; j++) v[j] = v[j] * s.f[1][j] - a[j] * s.f[2][j];
    UNROLL for (int j = BT - 1; j >= 0; j--) {                             // V = T X in place: T is lower triangular
      float x = 0.0f;
      UNROLL for (int l = 0; l <= j; l++) x += s.t[j][l] * v[l];
      v[j] = x;
    }
    UNROLL for (int j0 = 0; j0 < BT / 2; j0++) {                           // each warp writes the outputs of 8 tokens
      const int j = warp * (BT / 2) + j0;
      float x = (warp ? a[BT + BT / 2 + j0] : a[BT + j0]) * s.f[0][j];
      UNROLL for (int l = 0; l < BT; l++) x += s.at[j][l] * v[l];          // attn is zero above the diagonal
      const int tok = ic * BT + j;
      if (tok < T) o[(((size_t)bi * T + tok) * H + h) * D + vd] = (u16)f2b(x);
    }
    UNROLL for (int j = 0; j < BT; j++) v[j] *= s.f[3][j];
    UNROLL for (int i = 0; i < HALF; i++) {
      float x = S[i] * cd;
      UNROLL for (int p = 0; p < 2; p++) {
        const uint4 w = *(const uint4*)(s.qk[D + row0 + i] + 8 * p);
        UNROLL for (int b = 0; b < 4; b++) {
          const u32 y = (&w.x)[b];
          x += asf(y << 16) * v[8 * p + 2 * b];
          x += asf(y & 0xffff0000u) * v[8 * p + 2 * b + 1];
        }
      }
      S[i] = x;
    }
  }
  UNROLL for (int i = 0; i < HALF; i++) Sout[((size_t)bh * D + row0 + i) * D + vd] = S[i];
}

#ifdef MEGA_HOST
extern "C" int t4_scan(const u16* qkv, const float* Tm, const float* At, const float* F, const float* Cd, u16* o, float* S, int B, int T, int NCH, void*) {
  return emu::run(B * H * (D / BV), 7, [=]() { scan_body(qkv, Tm, At, F, Cd, o, S, T, NCH, *emu::blocks[emu::cur->block].smem); });
}
#else
__global__ void __launch_bounds__(NT, 3) scan_kernel(const u16* qkv, const float* Tm, const float* At, const float* F, const float* Cd, u16* o,
                                                     float* S, int T, int NCH) {
  __shared__ Smem s;
  scan_body(qkv, Tm, At, F, Cd, o, S, T, NCH, s);
}
extern "C" int t4_scan(const u16* qkv, const float* Tm, const float* At, const float* F, const float* Cd, u16* o, float* S, int B, int T, int NCH, void* stream) {
  scan_kernel<<<B * H * (D / BV), NT, 0, (cudaStream_t)stream>>>(qkv, Tm, At, F, Cd, o, S, T, NCH);
  return (int)cudaGetLastError();
}
#endif
