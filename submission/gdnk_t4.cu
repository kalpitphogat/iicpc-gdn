// Kernels for Turing GPUs (compute capability 7.5, e.g. a Tesla T4), see gdnk_t4.py.
//   t4_prep : first stage of gdn_prefill (_wy_prep in gdnk_prefill.py) for chunks of 16 tokens.
//   t4_scan : second stage of gdn_prefill (_wy_scan in gdnk_prefill.py) on the fp16 tensor cores. Triton's tl.dot does not use them there.
//   t4_gemv : batch-1 int8 matrix-vector product with 16-byte loads and two-way integer dot products (dp2a) instead of byte loads.
// gdnk_t4.ptx is this file compiled for sm_75 (study/build_t4_ptx.sh); the driver compiles it further, so no nvcc is needed at run time.
// Tensor-core operand layouts follow the PTX ISA manual (mma.sync m16n8k8, ldmatrix m8n8). With T4_EMU defined, the same source
// runs on a CPU (experiments/t4_cand/emu.h).
#include <stdint.h>
typedef uint32_t u32;
typedef uint16_t u16;
#ifdef T4_EMU
#include "emu.h"
#else
#define FN __device__ __forceinline__
#define UNROLL _Pragma("unroll")
FN int tid() { return threadIdx.x; }
FN int bx() { return blockIdx.x; }
FN int by() { return blockIdx.y; }
FN void bsync() { __syncthreads(); }
FN void wsync() { __syncwarp(); }
FN float asf(u32 v) { return __uint_as_float(v); }
FN u32 asu(float v) { return __float_as_uint(v); }
FN float h2f(u32 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((u16)h)); return f; }
FN u32 f2h(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
FN int dp_lo(u32 x, u32 w, int c) { int d; asm("dp2a.lo.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(x), "r"(w), "r"(c)); return d; }
FN int dp_hi(u32 x, u32 w, int c) { int d; asm("dp2a.hi.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(x), "r"(w), "r"(c)); return d; }
FN float shfl(float v, int mask) { return __shfl_xor_sync(0xffffffffu, v, mask); }
// four 8 x 8 fp16 matrices; lane l gives the address of row l & 7 of matrix l >> 3
FN void ldm(u32* r, const u16* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((u32)__cvta_generic_to_shared(p)) : "memory");
}
FN void ldmt(u32* r, const u16* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((u32)__cvta_generic_to_shared(p)) : "memory");
}
// c [16 x 8] += a [16 x 8] b [8 x 8], fp16 operands, fp32 accumulation
FN void mma(float* c, const u32* a, u32 b) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b));
}
#endif

FN u32 f2b(float f) {                                                      // to bf16, nearest even (no bf16 instructions on sm_75)
  const u32 u = asu(f);
  return (u & 0x7fffffffu) > 0x7f800000u ? 0x7fffu : (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
template <bool BF> FN float val(u32 x) { return BF ? asf(x << 16) : h2f(x & 0xffffu); }
template <bool BF> FN u32 bits(float f) { return BF ? f2b(f) : f2h(f); }
FN u32 pack(u32 lo, u32 hi) { return lo | (hi << 16); }

// ------------------------------------------------------------------------------------------------ gdn_prefill, stage 2
// Per chunk of 16 tokens, S being the state before it (formulas in gdnk_prefill.py; f rows: q scale e^gc, beta, beta e^gc, e^(gc_last - gc), k scale):
//   X = beta v - f2 (k' S),   V = T X,   o = q' S + attn V,   S <- cd S + k'^T (f3 V)        q' = f0 q, k' = f4 k (unit rows)
// One block of 4 warps owns 32 value columns of one head. S stays in registers as tensor-core accumulators (fp32, 32 per thread);
// shared memory holds an fp16 copy as operand. Two block barriers per chunk. The inputs of the next chunk wait in the other half of a
// double buffer and those of the one after it are being loaded into registers, so global-memory latency is not on the critical path.
constexpr int H = 16, D = 128, C = 3 * H * D, BT = 16, BV = 32, FR = 5;
struct alignas(16) Chunk { u32 q[BT][D / 2], k[BT][D / 2], v[BT][BV / 2], t[BT][BT / 2], at[BT][BT / 2]; float f[3][BT]; float pad[16]; };
struct alignas(16) Scan { Chunk c[2]; u32 s[D][BV / 2], x[BT][BV / 2], vn[BT][BV / 2]; };
#define HP(a) ((const u16*)(a))

template <bool BF>
FN void scan_body(const u16* qkv, const u16* Tm, const u16* At, const float* F, const float* Cd, u16* o, void* Sout, int T, int NCH, int shalf, Scan& m) {
  const int t = tid(), w = t >> 5, l = t & 31, g = l >> 2, e2 = (l & 3) * 2, r8 = l & 7, mt = l >> 3;
  const int vd = bx() * BV, bh = by(), bi = bh / H, h = bh % H;
  const u16* base = qkv + (size_t)bi * T * C + h * D;
  float S[2][4][4];                                                        // [key tile: 16 w' rows][8 columns][accumulator of this lane]
  UNROLL for (int a = 0; a < 2; a++) UNROLL for (int b = 0; b < 4; b++) UNROLL for (int c = 0; c < 4; c++) S[a][b][c] = 0.f;
  uint4 nx[4];                                                             // one chunk's inputs, this thread's share
  float nq[4], nf = 0.f, ncd = 0.f, cd[2] = {0.f, 0.f};
  uint2 nv = make_uint2(0u, 0u);
  u32 nt = 0, na = 0;
  auto fetch = [&](int ic) {
    const size_t c = (size_t)bh * NCH + ic;
    const float* f = F + c * FR * BT;
    UNROLL for (int i = 0; i < 4; i++) {                                   // token 4 i + w: lanes 0-15 its q, lanes 16-31 its k
      const int j = 4 * i + w, tok = ic * BT + j;
      nx[i] = tok < T ? *(const uint4*)(base + (size_t)tok * C + (l < 16 ? 0 : H * D) + 8 * (l & 15)) : make_uint4(0u, 0u, 0u, 0u);
      nq[i] = f[(l < 16 ? 0 : 4 * BT) + j];
    }
    const int tv = ic * BT + (t >> 3);
    nv = tv < T ? *(const uint2*)(base + (size_t)tv * C + 2 * H * D + vd + 4 * (t & 7)) : make_uint2(0u, 0u);
    nt = ((const u32*)(Tm + c * BT * BT))[t];
    na = ((const u32*)(At + c * BT * BT))[t];
    nf = t < 3 * BT ? f[BT + t] : 0.f;
    ncd = Cd[c];
  };
  auto put = [&](int ic) {
    Chunk& b = m.c[ic & 1];
    UNROLL for (int i = 0; i < 4; i++) {
      u32* p = (l < 16 ? b.q : b.k)[4 * i + w] + 4 * (l & 15);
      uint4 y;
      UNROLL for (int j = 0; j < 4; j++) {
        const u32 x = (&nx[i].x)[j];
        (&y.x)[j] = pack(f2h(val<BF>(x) * nq[i]), f2h(val<BF>(x >> 16) * nq[i]));
      }
      *(uint4*)p = y;
    }
    *(uint2*)(b.v[t >> 3] + 2 * (t & 7)) = nv;
    ((u32*)b.t)[t] = nt;
    ((u32*)b.at)[t] = na;
    if (t < 3 * BT) ((float*)b.f)[t] = nf;
    cd[ic & 1] = ncd;
  };
  UNROLL for (int i = 0; i < D * BV / 2 / 128; i++) ((u32*)m.s)[t + 128 * i] = 0u;
  fetch(0);
  put(0);
  if (NCH > 1) fetch(1);
  const int cw = w & 1;                                                    // phase 1: warps 0, 1: k' S; warps 2, 3: q' S; 16 columns each
  for (int ic = 0; ic < NCH; ic++) {
    bsync();
    const Chunk& b = m.c[ic & 1];
    float A[2][4];
    UNROLL for (int n = 0; n < 2; n++) UNROLL for (int c = 0; c < 4; c++) A[n][c] = 0.f;
    const u16* lhs = HP(w < 2 ? b.k : b.q) + ((mt & 1) * 8 + r8) * D + (mt >> 1) * 8;
    const u16* rhs = HP(m.s) + ((mt >> 1) * 8 + r8) * BV + 16 * cw + (mt & 1) * 8;
    UNROLL for (int kk = 0; kk < D / 16; kk++) {
      u32 a[4], y[4];
      ldm(a, lhs + 16 * kk);
      ldmt(y, rhs + 16 * kk * BV);
      mma(A[0], a, y[0]); mma(A[1], a, y[1]);
      mma(A[0], a + 2, y[2]); mma(A[1], a + 2, y[3]);
    }
    const u16* rt = HP(w < 2 ? b.t : b.at) + ((mt & 1) * 8 + r8) * BT + (mt >> 1) * 8;      // T or attn, as left operand
    const u16* xt = HP(w < 2 ? m.x : m.vn) + ((mt >> 1) * 8 + r8) * BV + 16 * cw + (mt & 1) * 8;
    auto cell = [&](int n, int i) { return 16 * cw + 8 * n + e2 + (i & 1); };                // column and row of accumulator element i
    auto row = [&](int i) { return g + (i >> 1) * 8; };
    auto product = [&](float (*V)[4]) {
      u32 a[4], y[4];
      ldm(a, rt);
      ldmt(y, xt);
      UNROLL for (int n = 0; n < 2; n++) UNROLL for (int c = 0; c < 4; c++) V[n][c] = 0.f;
      mma(V[0], a, y[0]); mma(V[1], a, y[1]);
      mma(V[0], a + 2, y[2]); mma(V[1], a + 2, y[3]);
    };
    if (w < 2) {
      UNROLL for (int n = 0; n < 2; n++) UNROLL for (int i = 0; i < 4; i += 2) {
        const int j = row(i), c2 = cell(n, i) / 2;
        const u32 v = b.v[j][c2];
        const float be = b.f[0][j], f2 = b.f[1][j];
        m.x[j][c2] = pack(f2h(val<BF>(v) * be - A[n][i] * f2), f2h(val<BF>(v >> 16) * be - A[n][i + 1] * f2));
      }
      wsync();
      float V[2][4];
      product(V);
      wsync();
      UNROLL for (int n = 0; n < 2; n++) UNROLL for (int i = 0; i < 4; i += 2) {
        const int j = row(i), c2 = cell(n, i) / 2;
        const float f3 = b.f[2][j];
        m.vn[j][c2] = pack(f2h(V[n][i]), f2h(V[n][i + 1]));
        m.x[j][c2] = pack(f2h(V[n][i] * f3), f2h(V[n][i + 1] * f3));
      }
    }
    bsync();
    if (ic + 1 < NCH) put(ic + 1);                                         // the other buffer: its last readers passed the barrier above
    if (ic + 2 < NCH) fetch(ic + 2);
    if (w >= 2) {
      float V[2][4];
      product(V);
      UNROLL for (int n = 0; n < 2; n++) UNROLL for (int i = 0; i < 4; i += 2) {
        const int tok = ic * BT + row(i);
        if (tok < T) *(u32*)(o + (((size_t)bi * T + tok) * H + h) * D + vd + cell(n, i)) = pack(bits<BF>(A[n][i] + V[n][i]), bits<BF>(A[n][i + 1] + V[n][i + 1]));
      }
    }
    const float dc = cd[ic & 1];
    UNROLL for (int a = 0; a < 2; a++) UNROLL for (int n = 0; n < 4; n++) UNROLL for (int c = 0; c < 4; c++) S[a][n][c] *= dc;
    UNROLL for (int t8 = 0; t8 < BT; t8 += 8) {
      u32 a[4], y[4];
      ldmt(a, HP(b.k) + (t8 + r8) * D + 32 * w + 8 * mt);
      ldmt(y, HP(m.x) + (t8 + r8) * BV + 8 * mt);
      UNROLL for (int r = 0; r < 2; r++) UNROLL for (int n = 0; n < 4; n++) mma(S[r][n], a + 2 * r, y[n]);
    }
    UNROLL for (int r = 0; r < 2; r++) UNROLL for (int n = 0; n < 4; n++) UNROLL for (int i = 0; i < 4; i += 2)
      m.s[32 * w + 16 * r + g + (i >> 1) * 8][(8 * n + e2) / 2] = pack(f2h(S[r][n][i]), f2h(S[r][n][i + 1]));
  }
  UNROLL for (int r = 0; r < 2; r++) UNROLL for (int n = 0; n < 4; n++) UNROLL for (int i = 0; i < 4; i += 2) {
    const size_t at = ((size_t)bh * D + 32 * w + 16 * r + g + (i >> 1) * 8) * D + vd + 8 * n + e2;
    if (shalf) *(u32*)((u16*)Sout + at) = pack(f2h(S[r][n][i]), f2h(S[r][n][i + 1]));
    else { ((float*)Sout)[at] = S[r][n][i]; ((float*)Sout)[at + 1] = S[r][n][i + 1]; }
  }
}

// ------------------------------------------------------------------------------------------------ gdn_prefill, stage 1
// One block of 2 warps per (chunk of 16 tokens, head): unit q and k (fp16) go to shared memory, warp 0 forms k k', warp 1 q k' on the tensor
// cores (fp32 accumulation); then attn, the row factors F, and T = (I + L)^-1 by forward substitution, one thread per column.
struct alignas(16) Prep { u32 q[BT][D / 2], k[BT][D / 2]; float nq[BT], nk[BT], g[BT], gc[BT], beta[BT], L[BT][BT], X[BT][BT]; };

template <bool BF>
FN void prep_body(const u16* qkv, const u16* a, const u16* b, const float* Alog, const float* dtb, u16* Tm, u16* At, float* F, float* Cd,
                  int T, int NCH, int AS, Prep& m) {
  const int t = tid(), w = t >> 5, l = t & 31, g4 = l >> 2, e2 = (l & 3) * 2, r8 = l & 7, mt = l >> 3, pc = t & 15, hw = t >> 4;
  const int ic = bx(), bh = by(), bi = bh / H, h = bh % H;
  const size_t c = (size_t)bh * NCH + ic;
  uint4 x[8];
  UNROLL for (int i = 0; i < 8; i++) {                                     // rows 4 i + hw: tokens of q for i < 4, of k after that
    const int tok = ic * BT + 4 * (i & 3) + hw;
    x[i] = tok < T ? *(const uint4*)(qkv + ((size_t)bi * T + tok) * C + (i < 4 ? 0 : H * D) + h * D + 8 * pc) : make_uint4(0u, 0u, 0u, 0u);
  }
  if (t < BT) {
    const int tok = ic * BT + t;
    float g = 0.f, be = 0.f;
    if (tok < T) {
      const float av = val<BF>(a[((size_t)bi * T + tok) * AS + h]) + dtb[h], bv = val<BF>(b[((size_t)bi * T + tok) * AS + h]);
      g = -expf(Alog[h]) * (av > 20.f ? av : logf(1.f + expf(av)));
      be = 1.f / (1.f + expf(-bv));
    }
    m.g[t] = g;
    m.beta[t] = be;
  }
  UNROLL for (int i = 0; i < 8; i++) {
    float v[8], s = 0.f;
    UNROLL for (int j = 0; j < 8; j++) {
      const u32 y = (&x[i].x)[j >> 1];
      v[j] = val<BF>((j & 1) ? y >> 16 : y & 0xffffu);
      s += v[j] * v[j];
    }
    s += shfl(s, 8); s += shfl(s, 4); s += shfl(s, 2); s += shfl(s, 1);
    const float n = 1.f / sqrtf(s + 1e-6f);
    const int j = 4 * (i & 3) + hw;
    uint4 y;
    UNROLL for (int p = 0; p < 4; p++) (&y.x)[p] = pack(f2h(v[2 * p] * n), f2h(v[2 * p + 1] * n));
    *(uint4*)((i < 4 ? m.q : m.k)[j] + 4 * pc) = y;
    if (pc == 0) (i < 4 ? m.nq : m.nk)[j] = n;
  }
  bsync();
  if (t < BT) {
    float s = 0.f;
    UNROLL for (int j = 0; j < BT; j++) s += j <= t ? m.g[j] : 0.f;
    m.gc[t] = s;
  }
  float A[2][4];
  UNROLL for (int n = 0; n < 2; n++) UNROLL for (int i = 0; i < 4; i++) A[n][i] = 0.f;
  const int at = ((mt & 1) * 8 + r8) * D + (mt >> 1) * 8;
  UNROLL for (int kk = 0; kk < D / 16; kk++) {
    u32 p[4], y[4];
    ldm(y, HP(m.k) + at + 16 * kk);                                        // k by rows is also k' by columns, the right operand
    if (w) ldm(p, HP(m.q) + at + 16 * kk);
    else { UNROLL for (int i = 0; i < 4; i++) p[i] = y[i]; }
    mma(A[0], p, y[0]); mma(A[1], p, y[1]);
    mma(A[0], p + 2, y[2]); mma(A[1], p + 2, y[3]);
  }
  bsync();
  UNROLL for (int n = 0; n < 2; n++) UNROLL for (int i = 0; i < 4; i += 2) {
    const int r = g4 + (i >> 1) * 8, cl = 8 * n + e2;
    const float g0 = m.gc[r];
    const float d0 = r >= cl ? expf(g0 - m.gc[cl]) : 0.f, d1 = r >= cl + 1 ? expf(g0 - m.gc[cl + 1]) : 0.f;
    if (w) *(u32*)(At + c * BT * BT + r * BT + cl) = pack(f2h(A[n][i] * d0 * 0.08838834764831845f), f2h(A[n][i + 1] * d1 * 0.08838834764831845f));
    else {
      const float be = m.beta[r];
      m.L[r][cl] = r > cl ? A[n][i] * be * d0 : 0.f;
      m.L[r][cl + 1] = r > cl + 1 ? A[n][i + 1] * be * d1 : 0.f;
    }
  }
  if (t < BT) {
    const float gc = m.gc[t], gl = m.gc[BT - 1], eg = expf(gc), be = m.beta[t];
    float* f = F + c * FR * BT + t;
    f[0] = m.nq[t] * 0.08838834764831845f * eg;
    f[BT] = be;
    f[2 * BT] = be * eg;
    f[3 * BT] = expf(gl - gc);
    f[4 * BT] = m.nk[t];
    if (t == 0) Cd[c] = expf(gl);
  }
  bsync();
  if (t < BT) {
    u16* To = Tm + c * BT * BT + t;
    for (int r = 0; r < BT; r++) {
      float s = r == t ? 1.f : 0.f;
      for (int j = t; j < r; j++) s -= m.L[r][j] * m.X[t][j];
      m.X[t][r] = s;
      To[r * BT] = (u16)f2h(s);
    }
  }
}

// ------------------------------------------------------------------------------------------------ int8 matrix-vector product
// y = SM (W * scales) x for x of fp16, W int8 [N, K], one fp16 scale per row and 64 columns; N % 8 == 0, K % 512 == 0. One warp per block and
// 8 rows; a lane owns 16 neighbouring columns per step of 512, so a row is read in whole 512-byte pieces. The lane's 16 values of x become 16-bit
// integers with a common scale (error at most 1/65534 of the largest, against 1/2048 for fp16 itself), the products are exact 32-bit integer sums.
FN void gemv_body(const u16* x, const uint4* W, const u16* sw, u16* y, int K, float SM) {
  const int l = tid(), n0 = bx() * 8;
  float acc[8];
  UNROLL for (int r = 0; r < 8; r++) acc[r] = 0.f;
  for (int c = 0; c < K / 512; c++) {
    uint4 wv[8];
    u32 sv[8];
    uint4 xv[2];
    UNROLL for (int r = 0; r < 8; r++) {
      wv[r] = W[(size_t)(n0 + r) * (K / 16) + 32 * c + l];
      sv[r] = sw[(size_t)(n0 + r) * (K / 64) + 8 * c + (l >> 2)];
    }
    UNROLL for (int i = 0; i < 2; i++) xv[i] = ((const uint4*)x)[64 * c + 2 * l + i];
    float xf[16], mx = 0.f;
    UNROLL for (int i = 0; i < 16; i++) {
      const u32 b = (&xv[i >> 3].x)[(i >> 1) & 3];
      xf[i] = h2f((i & 1) ? b >> 16 : b & 0xffffu);
      mx = fmaxf(mx, fabsf(xf[i]));
    }
    const float up = mx > 0.f ? 32767.f / mx : 0.f, dn = mx * (1.f / 32767.f);
    u32 q[8];
    UNROLL for (int i = 0; i < 8; i++)                                     // x * up rounded: the low 16 bits after adding 1.5 * 2^23
      q[i] = (asu(xf[2 * i] * up + 12582912.f) & 0xffffu) | (asu(xf[2 * i + 1] * up + 12582912.f) << 16);
    UNROLL for (int r = 0; r < 8; r++) {
      int s = 0;
      UNROLL for (int i = 0; i < 4; i++) s = dp_hi(q[2 * i + 1], (&wv[r].x)[i], dp_lo(q[2 * i], (&wv[r].x)[i], s));
      acc[r] += (float)s * (dn * h2f(sv[r]));
    }
  }
  // sum over the lanes: each step halves the rows a lane still carries
  UNROLL for (int i = 0; i < 4; i++) acc[i] = ((l & 16) ? acc[i + 4] : acc[i]) + shfl((l & 16) ? acc[i] : acc[i + 4], 16);
  UNROLL for (int i = 0; i < 2; i++) acc[i] = ((l & 8) ? acc[i + 2] : acc[i]) + shfl((l & 8) ? acc[i] : acc[i + 2], 8);
  acc[0] = ((l & 4) ? acc[1] : acc[0]) + shfl((l & 4) ? acc[0] : acc[1], 4);
  acc[0] += shfl(acc[0], 2);
  acc[0] += shfl(acc[0], 1);
  if ((l & 3) == 0) y[n0 + ((l >> 4) & 1) * 4 + ((l >> 3) & 1) * 2 + ((l >> 2) & 1)] = (u16)f2h(acc[0] * SM);
}

#ifndef T4_EMU
#define SCAN(name, BF)                                                                                                             \
  extern "C" __global__ void __launch_bounds__(128, 2) name(const u16* qkv, const u16* Tm, const u16* At, const float* F,          \
                                                            const float* Cd, u16* o, void* S, int T, int NCH, int shalf) {         \
    __shared__ Scan m;                                                                                                             \
    scan_body<BF>(qkv, Tm, At, F, Cd, o, S, T, NCH, shalf, m);                                                                     \
  }
SCAN(t4_scan_bf16, true)
SCAN(t4_scan_fp16, false)
#define PREP(name, BF)                                                                                                             \
  extern "C" __global__ void __launch_bounds__(64, 6) name(const u16* qkv, const u16* a, const u16* b, const float* Alog,           \
      const float* dtb, u16* Tm, u16* At, float* F, float* Cd, int T, int NCH, int AS) {                                           \
    __shared__ Prep m;                                                                                                             \
    prep_body<BF>(qkv, a, b, Alog, dtb, Tm, At, F, Cd, T, NCH, AS, m);                                                             \
  }
PREP(t4_prep_bf16, true)
PREP(t4_prep_fp16, false)
extern "C" __global__ void __launch_bounds__(32, 16) t4_gemv(const u16* x, const uint4* W, const u16* sw, u16* y, int K, float SM) {
  gemv_body(x, W, sw, y, K, SM);
}
#endif
