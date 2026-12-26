// One batch-1 decode step of Qwen3.5-0.8B (24 layers + LM head) in a single persistent kernel, compute capability >= 8.0.
//
// STATUS: UNTESTED ON GPU. Compiled for sm_80 / sm_89 and run through the CPU emulator (host_emu.h) only; see STATUS.md.
//
// One block per SM: 8 compute warps and 1 prefetch warp. The prefetch warp walks this block's share of every weight matrix
// in execution order and pulls it into L2 a fixed distance ahead of the compute warps, so DRAM keeps streaming while they
// wait for activations. Activations cross blocks as 32-bit words (epoch << 16 | bf16 bits): a reader spins until the word
// carries the epoch it expects, so there is no grid barrier in the step. Every wait has a timeout (see Wait).
// The arithmetic and the bf16 roundings are those of the batch-1 path of gdnk_backbone.py. Design notes: DESIGN.md.
//
// Adapted from github.com/SamuelReeder/megakernels (qwen3.5-0.8b/csrc/megakernel.cu, MIT licence below):
//   - the overall scheme: one block per SM, a warp that only streams weights, no grid barriers;
//   - "flag in data" activation words (there 64-bit epoch|fp32, here 32-bit epoch|bf16; 64-bit words for attention partials);
//   - swz(): swizzled GEMV input vectors in shared memory; deq4(): bytes to floats with PRMT and one subtraction;
//   - block_slice() and keeping the residual rows a block owns in shared memory.
// Written for this project: the prefetch warp without TMA (cp.async / prefetch.L2 instead of a shared-memory ring), the GEMV
// loop, the convolution inside the projection, the recurrence with deferred state writes, attention with its two-level
// merge, the timeout and error path, and the emulator.
//
// MIT License. Copyright (c) 2026 Samuel Reeder
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
// files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
// modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice
// shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY
// OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
// PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR
// THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#include <cstdint>
#include <cstddef>

typedef uint32_t u32;
typedef uint64_t u64;
typedef uint16_t u16;

// ------------------------------------------------------------------ sizes
constexpr int HID = 1024, INTER = 3584, NLMAX = 24;
constexpr int H = 16, D = 128, C = 3 * H * D;                              // Gated DeltaNet
constexpr int GDN_ROWS = C + H * D + 2 * H, Z_OFF = C, B_OFF = C + H * D, A_OFF = B_OFF + H;
constexpr int HROWS = 16, NHIST = 7;                                       // history rows allocated / used before a flush
constexpr int NQ = 8, NKV = 2, HD = 256, RHALF = 32, QPK = NQ / NKV;       // attention
constexpr int ATT_ROWS = NQ * 2 * HD + 2 * NKV * HD, K_OFF = NQ * 2 * HD, V_OFF = K_OFF + NKV * HD;
constexpr int KSPLIT = 64, PSTRIDE = HD + 2, MAXSPLIT = 256;               // keys per split (as ATTN_CH), words per partial
constexpr int NW = 8, NC = NW * 32, NT = NC + 32;                          // compute warps, compute threads, all threads
constexpr int OPS = 5, EPOCHS = 128;                                       // ops per layer; epochs reserved per step
constexpr float EPS = 1e-6f, SM_INV = 1.0f / 4096.0f;
static_assert(NHIST < NW, "one warp per history row");

// ------------------------------------------------------------------ parameters (mirrored in mega_b1.py)
struct Layer {
  const unsigned char *pw, *ow, *gw, *dw;                                  // int8 weights: in-projection, out, gate|up, down
  const u16 *ps, *os, *gs, *ds;                                            // fp16 scales x 4096, one per 64 columns
  const float *in_w, *post_w;                                              // 1 + norm weight
  void* m[9];                                                              // GDN: conv state, conv w, A_log, dt_bias, norm w,
};                                                                         //   S, hist k, d, g. attention: q norm, k norm, K, V
struct Params {
  Layer L[NLMAX];
  const u16* embed; const unsigned char* head_w; const u16* head_s; const float* final_w; const float* invf;
  u32 *hl, *projl, *corel, *attnl, *actl; u64* part;                       // activation words
  const long long* ids; int* pos; int* n; u32* step; u32* err; u16* logits; u64* prof;
  int l0, nl, attn_mask, vocab, ml, ns, flush, advance, pf_mode, window, timeout_us, fault;
};
static_assert(sizeof(Params) <= 4096, "kernel parameter limit");

// ------------------------------------------------------------------ shared memory
struct Smem {
  float red[2 * NW];
  u16 own[HID];                                                            // residual rows this block owns (all, if one block)
  volatile int prog;                                                       // weight bytes consumed (paces the prefetch warp)
  volatile int stop, quit;                                                 // stop: a wait failed; quit: the agreed copy of it
  union alignas(16) {                                                      // reused from op to op, always behind a barrier
    float vec[INTER];                                                      // GEMV input, swizzled
    struct { float qk[2 * D], v[D], part[NW][2][D], khw[NW][D], dh[NHIST][D], dl[D], ak[NW], aq[NW], kq[NW], gh[NW], beta, g; } r;
    struct { float q[QPK][HD], kn[HD], vn[HD], sc[KSPLIT][QPK], wt[KSPLIT][QPK], mm[QPK][2], ll[QPK][2], acc[NW][QPK][HD]; } a;
    struct { float m[MAXSPLIT], l[MAXSPLIT], w[MAXSPLIT], sum[4][64]; } g;
  } u;
};

// ------------------------------------------------------------------ primitives: device, or the CPU emulator
#ifdef MEGA_HOST
#include "host_emu.h"
#else
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#define FN __device__ __forceinline__
#define UNROLL _Pragma("unroll")
#ifndef MEGA_EVICT_FIRST
#define MEGA_EVICT_FIRST 0                                                 // 1: weights leave L2 first, so the states may stay
#endif
FN int tid() { return threadIdx.x; }
FN int bid() { return blockIdx.x; }
FN int nblk() { return gridDim.x; }
FN void csync() { asm volatile("bar.sync 1, %0;" ::"n"(NC) : "memory"); }  // compute warps only
FN void sync_all() { __syncthreads(); }
FN void nap(int ns) { __nanosleep(ns); }
FN u64 now_ns() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
FN u64 now_clk() { return clock64(); }
FN u32 ldr(const u32* p) { u32 v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
FN u64 ldr(const u64* p) { u64 v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
FN uint4 ldr4(const u32* p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
FN void str(u32* p, u32 v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
FN void str(u64* p, u64 v) { asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }
FN u64 evict_first() { u64 p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
FN uint4 ldw(const uint4* p) {                                             // weights
#if MEGA_EVICT_FIRST
  uint4 v;
  asm("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(evict_first()));
  return v;
#else
  return *p;
#endif
}
FN void prefetch_line(const void* p, int mode, void* sink, bool weights) {
  if (mode == 1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
#if MEGA_EVICT_FIRST
  else if (weights) asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                                 ::"r"((u32)__cvta_generic_to_shared(sink)), "l"(p), "l"(evict_first()) : "memory");
#endif
  else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((u32)__cvta_generic_to_shared(sink)), "l"(p) : "memory");
}
FN void set_err(u32* p, u32 code) { atomicCAS(p, 0u, code); }
FN u32 grid_add(u32* p) { return atomicAdd(p, 1u); }
FN void add_prog(volatile int* p, int v) { atomicAdd((int*)p, v); }
FN float warp_sum(float v) { UNROLL for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
FN float warp_max(float v) { UNROLL for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); return v; }
FN u32 f2b(float f) { return __bfloat16_as_ushort(__float2bfloat16(f)); }
FN float h2f(u16 h) { return __half2float(__ushort_as_half(h)); }
FN float asf(u32 v) { return __uint_as_float(v); }
FN u32 asu(float v) { return __float_as_uint(v); }
FN u32 perm(u32 a, u32 b, u32 s) { return __byte_perm(a, b, s); }
FN float expx(float x) { return __expf(x); }
#endif

// ------------------------------------------------------------------ small helpers
FN float b2f(u32 b) { return asf(b << 16); }                               // low 16 bits: a bf16 value
FN float rb(float f) { return b2f(f2b(f)); }                               // round to bf16
FN float sigm(float x) { return 1.0f / (1.0f + expx(-x)); }
FN int swz(int i) { return i ^ ((i >> 3) & 12); }
FN int imin(int a, int b) { return a < b ? a : b; }
FN int imax(int a, int b) { return a > b ? a : b; }
FN void block_slice(int units, int& u0, int& u1) {
  u0 = (int)((long long)units * bid() / nblk());
  u1 = (int)((long long)units * (bid() + 1) / nblk());
}
FN void deq4(u32 w, float* f) {                                            // four int8 -> float
  w ^= 0x80808080u;
  const float bias = 8388608.0f + 128.0f;
  f[0] = asf(perm(w, 0x4B000000u, 0x7440)) - bias; f[1] = asf(perm(w, 0x4B000000u, 0x7441)) - bias;
  f[2] = asf(perm(w, 0x4B000000u, 0x7442)) - bias; f[3] = asf(perm(w, 0x4B000000u, 0x7443)) - bias;
}
FN float dot4(u32 w, float4 x) {
  float f[4];
  deq4(w, f);
  return f[0] * x.x + f[1] * x.y + f[2] * x.z + f[3] * x.w;
}

// ------------------------------------------------------------------ waiting, with a timeout
// A wait gives up when this block or another one has failed, or after timeout_us. Giving up sets the global error word and
// s.stop, and every later wait of the block then returns at once with whatever is in memory. All compute warps leave
// together at the next check_quit(): a single warp must never return early, because the others would wait for it at a barrier.
struct Wait {
  u64 t0, c0;
  int it;
  FN Wait() : t0(0), c0(0), it(0) {}
  FN bool give_up(const Params& P, Smem& s) {
    if (s.stop) return true;
    const u64 t = now_ns(), c = now_clk();
    if (it++ == 0) { t0 = t; c0 = c; }
    const u64 lim = (u64)P.timeout_us;
    if (t - t0 > lim * 1000 || c - c0 > lim * 8000) { set_err(P.err, 1u); s.stop = 1; return true; }  // two clocks, in case one stops
    if ((it & 31) == 0 && ldr(P.err)) { s.stop = 1; return true; }
    nap(32);
    return false;
  }
};
FN u32 get1(const Params& P, Smem& s, const u32* p, u32 e) {
  u32 v = ldr(p);
  Wait w;
  while ((v >> 16) != e) { if (w.give_up(P, s)) break; v = ldr(p); }
  return v & 0xffffu;
}
FN bool stale4(uint4 v, u32 e) { return ((v.x >> 16) ^ e) | ((v.y >> 16) ^ e) | ((v.z >> 16) ^ e) | ((v.w >> 16) ^ e); }
FN float4 get4(const Params& P, Smem& s, const u32* p, u32 e) {            // p: 16-byte aligned
  uint4 v = ldr4(p);
  Wait w;
  while (stale4(v, e)) { if (w.give_up(P, s)) break; v = ldr4(p); }
  return make_float4(b2f(v.x), b2f(v.y), b2f(v.z), b2f(v.w));
}
FN float get64(const Params& P, Smem& s, u64 v, const u64* p, u32 e) {     // v: the first load, already issued
  Wait w;
  while ((u32)(v >> 32) != e) { if (w.give_up(P, s)) break; v = ldr(p); }
  return asf((u32)v);
}
FN void put(u32* p, u32 bf, u32 e) { str(p, (e << 16) | bf); }
FN void put64(u64* p, float f, u32 e) { str(p, ((u64)e << 32) | asu(f)); }
FN bool check_quit(Smem& s) {                                              // the same answer in every compute thread
  csync();
  if (tid() == 0) s.quit = s.stop;
  csync();
  return s.quit != 0;
}

// ------------------------------------------------------------------ matrix-vector product
// Rows [u0, u1) of a [N, K] int8 matrix (or, with PAIR = N > 0, rows u and N + u together) times s.u.vec. A warp takes batches
// of R rows; all loads of a batch (about 4 KB) are issued before the first use. pre(u) runs before them on every lane,
// epi(u, m, a) afterwards: a[i] is the product of row u + i (i < m valid units; with pairs a[i] and a[R/2 + i]).
template <int K, int R, bool PAIR, class Pre, class Epi>
FN void gemv(Smem& s, const unsigned char* W, const u16* S, int N, int u0, int u1, Pre pre, Epi epi) {
  constexpr int CH = K / 512, U = PAIR ? R / 2 : R;
  static_assert(K % 512 == 0, "a warp reads 512 bytes at a time");
  const int warp = tid() >> 5, lane = tid() & 31;
  int o[4];
  UNROLL for (int c = 0; c < 4; c++) o[c] = swz(16 * lane + 4 * c);
  for (int u = u0 + warp * U; u < u1; u += NW * U) {
    pre(u);
    uint4 q[R][CH];
    float sc[R][CH], a[R];
    UNROLL for (int i = 0; i < R; i++) {
      const int r = imin(u + i % U, u1 - 1) + (PAIR && i >= U ? N : 0);    // past the end: repeat the last row, ignored later
      const uint4* wp = (const uint4*)(W + (size_t)r * K) + lane;
      const u16* sp = S + (size_t)r * (K / 64) + (lane >> 2);
      UNROLL for (int c = 0; c < CH; c++) { q[i][c] = ldw(wp + 32 * c); sc[i][c] = h2f(sp[8 * c]); }
      a[i] = 0.0f;
    }
    UNROLL for (int c = 0; c < CH; c++) {
      const float* x = s.u.vec + 512 * c;
      const float4 x0 = *(const float4*)(x + o[0]), x1 = *(const float4*)(x + o[1]);
      const float4 x2 = *(const float4*)(x + o[2]), x3 = *(const float4*)(x + o[3]);
      UNROLL for (int i = 0; i < R; i++)
        a[i] += (dot4(q[i][c].x, x0) + dot4(q[i][c].y, x1) + dot4(q[i][c].z, x2) + dot4(q[i][c].w, x3)) * sc[i][c];
    }
    UNROLL for (int i = 0; i < R; i++) a[i] = warp_sum(a[i]) * SM_INV;
    const int m = imin(U, u1 - u);
    epi(u, m, a);
    if (lane == 0) add_prog(&s.prog, m * (PAIR ? 2 : 1) * K);
  }
}

// ------------------------------------------------------------------ GEMV inputs
// x = bf16(h / rms(h) * w); h from the activation words, or (emb) from an embedding row.
FN void norm_in(const Params& P, Smem& s, const u16* emb, u32 e, const float* w) {
  const int t = tid(), i = 4 * t;
  const float4 g = *(const float4*)(w + i);
  float4 h;
  if (emb) h = make_float4(b2f(emb[i]), b2f(emb[i + 1]), b2f(emb[i + 2]), b2f(emb[i + 3]));
  else h = get4(P, s, P.hl + i, e);
  const float ss = warp_sum(h.x * h.x + h.y * h.y + h.z * h.z + h.w * h.w);
  if ((t & 31) == 0) s.red[t >> 5] = ss;
  csync();                                                                 // also: every warp is done with the old s.u.vec
  float tot = 0.0f;
  UNROLL for (int j = 0; j < NW; j++) tot += s.red[j];
  const float r = rsqrtf(tot / HID + EPS);
  *(float4*)(s.u.vec + swz(i)) = make_float4(rb(h.x * r * g.x), rb(h.y * r * g.y), rb(h.z * r * g.z), rb(h.w * r * g.w));
  csync();
}
// GDN output: per-head RMSNorm of the recurrence output (epoch e - 1) times silu(z) (epoch e - 2)
FN void gated_norm_in(const Params& P, Smem& s, u32 e, const float* nw) {
  const int warp = tid() >> 5, lane = tid() & 31;
  float4 y[2];
  UNROLL for (int j = 0; j < 2; j++) {
    const int i = (2 * warp + j) * D + 4 * lane;
    const float4 o = get4(P, s, P.corel + i, e - 1), z = get4(P, s, P.projl + Z_OFF + i, e - 2), g = *(const float4*)(nw + 4 * lane);
    const float r = rsqrtf(warp_sum(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w) / D + EPS);
    y[j] = make_float4(rb(o.x * r * g.x * (z.x * sigm(z.x))), rb(o.y * r * g.y * (z.y * sigm(z.y))),
                       rb(o.z * r * g.z * (z.z * sigm(z.z))), rb(o.w * r * g.w * (z.w * sigm(z.w))));
  }
  csync();
  UNROLL for (int j = 0; j < 2; j++) *(float4*)(s.u.vec + swz((2 * warp + j) * D + 4 * lane)) = y[j];
  csync();
}
template <int N>
FN void copy_in(const Params& P, Smem& s, const u32* src, u32 e) {         // a bf16 vector as it is
  csync();
  for (int i = 4 * tid(); i < N; i += 4 * NC) *(float4*)(s.u.vec + swz(i)) = get4(P, s, src + i, e);
  csync();
}

// ------------------------------------------------------------------ the recurrence, with deferred state writes (gdnk_lazy.py)
// Work unit: 16 value columns of one head, 128 units in all. Warp w holds rows 16 w .. 16 w + 15 of S, lane l four columns.
FN void gdn_op(const Params& P, const Layer& L, Smem& s, u32 e, int n) {
  const int t = tid(), warp = t >> 5, lane = t & 31, row0 = 16 * warp;
  const float *Al = (const float*)L.m[2], *Db = (const float*)L.m[3];
  float *Sg = (float*)L.m[5], *Hk = (float*)L.m[6], *Hd = (float*)L.m[7], *Hg = (float*)L.m[8];
  auto& r = s.u.r;
  int u0, u1;
  block_slice(H * 8, u0, u1);
  csync();
  for (int h = u0 / 8; h * 8 < u1; h++) {
    const int c0 = imax(u0 - 8 * h, 0) * 16, nc = imin(u1 - 8 * h, 8) * 16 - c0;
    // everything that does not depend on this step's activations is loaded before waiting for them
    const bool on = 4 * lane < nc;
    float4* Sp = (float4*)(Sg + ((size_t)h * D + row0) * D + c0 + 4 * lane);
    float4 S[16], kh = make_float4(0.f, 0.f, 0.f, 0.f);
    UNROLL for (int i = 0; i < 16; i++) S[i] = on ? Sp[i * (D / 4)] : make_float4(0.f, 0.f, 0.f, 0.f);
    if (warp < n) kh = *(const float4*)(Hk + (h * HROWS + warp) * D + 4 * lane);
    float dh[NHIST];
    UNROLL for (int i = 0; i < NHIST; i++) dh[i] = (i < n && t < nc) ? Hd[(h * HROWS + i) * D + c0 + t] : 0.0f;
    const float gh = t < n ? Hg[h * HROWS + t] : 0.0f, al = Al[h], db = Db[h];
    // q, k (whole head), v (this block's columns), beta, g
    float f = b2f(get1(P, s, P.projl + (t < D ? h * D + t : H * D + h * D + t - D), e - 1));
    if (t < nc) r.v[t] = b2f(get1(P, s, P.projl + 2 * H * D + h * D + c0 + t, e - 1));
    if (t == D) r.beta = sigm(b2f(get1(P, s, P.projl + B_OFF + h, e - 1)));
    if (t == D + 1) {
      const float a = b2f(get1(P, s, P.projl + A_OFF + h, e - 1)) + db;
      r.g = -expx(al) * (a > 20.0f ? a : logf(1.0f + expx(a)));
    }
    if (t < NW) r.gh[t] = gh;
    const float ss = warp_sum(f * f);
    if (lane == 0) s.red[warp] = ss;
    csync();
    const int b = t < D ? 0 : 4;
    f *= rsqrtf(s.red[b] + s.red[b + 1] + s.red[b + 2] + s.red[b + 3] + 1e-6f);
    if (t < D) f *= 0.08838834764831845f;                                  // 1 / sqrt(128)
    r.qk[t] = f;
    const float beta = r.beta, Gt = (n > 0 ? r.gh[n - 1] : 0.0f) + r.g, decay = expx(Gt);
    csync();
    // S^T k and S^T q over this warp's rows; the history's inner products; k . q
    float4 pk = make_float4(0.f, 0.f, 0.f, 0.f), pq = pk;
    UNROLL for (int i = 0; i < 16; i++) {
      const float kv = r.qk[D + row0 + i], qv = r.qk[row0 + i];
      S[i].x *= decay; S[i].y *= decay; S[i].z *= decay; S[i].w *= decay;
      pk.x += S[i].x * kv; pk.y += S[i].y * kv; pk.z += S[i].z * kv; pk.w += S[i].w * kv;
      pq.x += S[i].x * qv; pq.y += S[i].y * qv; pq.z += S[i].z * qv; pq.w += S[i].w * qv;
    }
    *(float4*)(r.part[warp][0] + 4 * lane) = pk;
    *(float4*)(r.part[warp][1] + 4 * lane) = pq;
    const float wi = warp < n ? expx(Gt - r.gh[warp]) : 0.0f;
    kh.x *= wi; kh.y *= wi; kh.z *= wi; kh.w *= wi;
    *(float4*)(r.khw[warp] + 4 * lane) = kh;
    const float4 k4 = *(const float4*)(r.qk + D + 4 * lane), q4 = *(const float4*)(r.qk + 4 * lane);
    const float ak = warp_sum(kh.x * k4.x + kh.y * k4.y + kh.z * k4.z + kh.w * k4.w);
    const float aq = warp_sum(kh.x * q4.x + kh.y * q4.y + kh.z * q4.z + kh.w * q4.w);
    const float kq = warp_sum(k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w);
    if (lane == 0) { r.ak[warp] = ak; r.aq[warp] = aq; r.kq[warp] = kq; }
    csync();
    if (t < nc) {
      float sk = 0.0f, o = 0.0f, hk = 0.0f, hq = 0.0f;
      UNROLL for (int w = 0; w < NW; w++) { sk += r.part[w][0][t]; o += r.part[w][1][t]; }
      UNROLL for (int i = 0; i < NHIST; i++) { hk += r.ak[i] * dh[i]; hq += r.aq[i] * dh[i]; }
      const float dl = (r.v[t] - (sk + hk)) * beta;
      o = o + hq + r.kq[0] * dl;
      put(P.corel + h * D + c0 + t, f2b(o), e);
      if (P.flush) { r.dl[t] = dl; UNROLL for (int i = 0; i < NHIST; i++) r.dh[i][t] = dh[i]; }
      else Hd[(h * HROWS + n) * D + c0 + t] = dl;
    }
    if (P.flush) {
      csync();
      if (on) {
        UNROLL for (int i = 0; i < 16; i++) {
          float x[4] = {0.f, 0.f, 0.f, 0.f};
          UNROLL for (int j = 0; j < NHIST; j++) {
            const float kj = r.khw[j][row0 + i];
            const float4 d4 = *(const float4*)(r.dh[j] + 4 * lane);
            x[0] += kj * d4.x; x[1] += kj * d4.y; x[2] += kj * d4.z; x[3] += kj * d4.w;
          }
          const float kv = r.qk[D + row0 + i];
          const float4 d4 = *(const float4*)(r.dl + 4 * lane);
          Sp[i * (D / 4)] = make_float4(S[i].x + x[0] + kv * d4.x, S[i].y + x[1] + kv * d4.y,
                                        S[i].z + x[2] + kv * d4.z, S[i].w + x[3] + kv * d4.w);
        }
      }
    } else if (c0 == 0) {                                                  // k and G are stored once per head
      if (t >= D) Hk[(h * HROWS + n) * D + t - D] = f;
      if (t == 0) Hg[h * HROWS + n] = Gt;
    }
    csync();
  }
}

// ------------------------------------------------------------------ attention
// Tasks: (kv head, split of 64 keys). Every block prepares the queries it needs; the block whose split holds the new position
// also prepares the new key and value and writes them to the cache. Then 32 merge units (query head, 64 output dims).
// Online softmax in two halves of 32 keys, so p is rounded to bf16 against the same running maximum as in _attn_decode_split.
FN void attn_op(const Params& P, const Layer& L, Smem& s, u32 e, u32 e32, int pos) {
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const float *qn = (const float*)L.m[0], *kn = (const float*)L.m[1];
  u16 *Kc = (u16*)L.m[2], *Vc = (u16*)L.m[3];
  auto& a = s.u.a;
  const int len = pos + 1, NS = (len + KSPLIT - 1) / KSPLIT;
  int u0, u1;
  block_slice(NKV * NS, u0, u1);
  csync();
  for (int g = 0; g < NKV; g++) {
    const int s0 = imax(u0 - g * NS, 0), s1 = imin(u1 - g * NS, NS);
    if (s0 >= s1) continue;
    const bool own = pos / KSPLIT >= s0 && pos / KSPLIT < s1;
    const size_t base = (size_t)g * P.ml;
    uint4 kq[8], vq[8];
    auto load = [&](int sp) {
      UNROLL for (int j = 0; j < 8; j++) {
        const int key = sp * KSPLIT + warp * 8 + j;
        kq[j] = vq[j] = make_uint4(0u, 0u, 0u, 0u);
        if (key < pos) {
          kq[j] = *(const uint4*)(Kc + (base + key) * HD + 8 * lane);
          vq[j] = *(const uint4*)(Vc + (base + key) * HD + 8 * lane);
        }
      }
    };
    load(s0);                                                              // before waiting for the queries
    // queries: two warps per head; the new key and value: one element per thread
    const int hh = warp >> 1, d0 = (warp & 1) * 128 + 4 * lane;
    const float4 q = get4(P, s, P.projl + (g * QPK + hh) * 2 * HD + d0, e - 1), qw = *(const float4*)(qn + d0);
    const float ss = warp_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (lane == 0) s.red[warp] = ss;
    float kx = 0.0f;
    u32 vb = 0;
    if (own) {
      kx = b2f(get1(P, s, P.projl + K_OFF + g * HD + t, e - 1));
      vb = get1(P, s, P.projl + V_OFF + g * HD + t, e - 1);
      const float sk = warp_sum(kx * kx);
      if (lane == 0) s.red[NW + warp] = sk;
    }
    csync();
    const float rq = rsqrtf((s.red[2 * hh] + s.red[2 * hh + 1]) / HD + EPS);
    *(float4*)(a.q[hh] + d0) = make_float4(rb(q.x * rq * qw.x), rb(q.y * rq * qw.y), rb(q.z * rq * qw.z), rb(q.w * rq * qw.w));
    if (own) {
      float tot = 0.0f;
      UNROLL for (int j = 0; j < NW; j++) tot += s.red[NW + j];
      a.kn[t] = rb(kx * rsqrtf(tot / HD + EPS) * kn[t]);
      a.vn[t] = b2f(vb);
    }
    csync();
    if (warp < QPK + (own ? 1 : 0)) {                                      // rotary embedding of the first 64 dims
      float* x = warp < QPK ? a.q[warp] : a.kn;
      const float ang = (float)pos * P.invf[lane], cs = rb(cosf(ang)), sn = rb(sinf(ang)), x1 = x[lane], x2 = x[lane + RHALF];
      x[lane] = rb(rb(x1 * cs) + rb(-x2 * sn));
      x[lane + RHALF] = rb(rb(x2 * cs) + rb(x1 * sn));
    }
    csync();
    if (own) {
      Kc[(base + pos) * HD + t] = (u16)f2b(a.kn[t]);
      Vc[(base + pos) * HD + t] = (u16)vb;
    }
    for (int sp = s0; sp < s1; sp++) {
      if (sp > s0) load(sp);
      const int key0 = sp * KSPLIT + warp * 8;
      UNROLL for (int j = 0; j < 8; j++) {
        const int key = key0 + j;
        float k[8];
        UNROLL for (int c = 0; c < 4; c++) { const u32 w = (&kq[j].x)[c]; k[2 * c] = asf(w << 16); k[2 * c + 1] = asf(w & 0xffff0000u); }
        if (key == pos) { UNROLL for (int c = 0; c < 8; c++) k[c] = a.kn[8 * lane + c]; }
        UNROLL for (int i = 0; i < QPK; i++) {
          const float4 qa = *(const float4*)(a.q[i] + 8 * lane), qb = *(const float4*)(a.q[i] + 8 * lane + 4);
          const float dot = warp_sum(qa.x * k[0] + qa.y * k[1] + qa.z * k[2] + qa.w * k[3] + qb.x * k[4] + qb.y * k[5] + qb.z * k[6] + qb.w * k[7]);
          if (lane == 0) a.sc[warp * 8 + j][i] = key < len ? dot * 0.0625f : -INFINITY;
        }
      }
      csync();
      const int i2 = warp >> 1, half = warp & 1;                           // warp: 32 keys of one query head
      const float sc = a.sc[half * 32 + lane][i2], mh = warp_max(sc);
      if (lane == 0) a.mm[i2][half] = mh;
      csync();
      const float m1 = a.mm[i2][0], m2 = fmaxf(m1, a.mm[i2][1]);
      const float p = expx(sc - (half ? m2 : m1)), al = half ? 1.0f : expx(m1 - m2), lsum = warp_sum(p) * al;
      a.wt[half * 32 + lane][i2] = rb(p) * al;
      if (lane == 0) a.ll[i2][half] = lsum;
      csync();
      float acc[QPK][8];
      UNROLL for (int i = 0; i < QPK; i++) UNROLL for (int c = 0; c < 8; c++) acc[i][c] = 0.0f;
      UNROLL for (int j = 0; j < 8; j++) {
        float v[8];
        UNROLL for (int c = 0; c < 4; c++) { const u32 w = (&vq[j].x)[c]; v[2 * c] = asf(w << 16); v[2 * c + 1] = asf(w & 0xffff0000u); }
        if (key0 + j == pos) { UNROLL for (int c = 0; c < 8; c++) v[c] = a.vn[8 * lane + c]; }
        UNROLL for (int i = 0; i < QPK; i++) {
          const float w = a.wt[warp * 8 + j][i];
          UNROLL for (int c = 0; c < 8; c++) acc[i][c] += w * v[c];
        }
      }
      UNROLL for (int i = 0; i < QPK; i++) {
        *(float4*)(a.acc[warp][i] + 8 * lane) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        *(float4*)(a.acc[warp][i] + 8 * lane + 4) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
      }
      csync();
      u64* pt = P.part + ((size_t)g * P.ns + sp) * QPK * PSTRIDE;
      UNROLL for (int i = 0; i < QPK; i++) {
        float x = 0.0f;
        UNROLL for (int w = 0; w < NW; w++) x += a.acc[w][i][t];
        put64(pt + i * PSTRIDE + t, x, e32);
      }
      if (t < QPK) {
        put64(pt + t * PSTRIDE + HD, fmaxf(a.mm[t][0], a.mm[t][1]), e32);
        put64(pt + t * PSTRIDE + HD + 1, a.ll[t][0] + a.ll[t][1], e32);
      }
      csync();
    }
  }
  // merge
  auto& m = s.u.g;
  block_slice(NQ * 4, u0, u1);
  for (int u = u0; u < u1; u++) {
    const int hq = u >> 2, seg = u & 3, g = hq / QPK, i = hq % QPK, d = t & 63, grp = t >> 6;
    const u64* pt = P.part + ((size_t)g * P.ns * QPK + i) * PSTRIDE;       // split sp: + sp * QPK * PSTRIDE
    const size_t st = QPK * PSTRIDE;
    u64 v[8];
    auto fetch = [&](int sp) { UNROLL for (int j = 0; j < 8; j++) v[j] = sp + 4 * j < NS ? ldr(pt + (sp + 4 * j) * st + seg * 64 + d) : 0ull; };
    float mv = -INFINITY, lv = 0.0f, gate = 0.0f;
    fetch(grp);
    if (t < NS) {
      const u64 *pm = pt + t * st + HD, *pl = pm + 1;
      const u64 rm = ldr(pm), rl = ldr(pl);
      mv = get64(P, s, rm, pm, e32);
      lv = get64(P, s, rl, pl, e32);
    }
    if (t < 64) gate = b2f(get1(P, s, P.projl + hq * 2 * HD + HD + seg * 64 + d, e - 1));
    const float mx = warp_max(mv);
    if (lane == 0) s.red[warp] = mx;
    csync();
    float M = s.red[0];
    UNROLL for (int j = 1; j < NW; j++) M = fmaxf(M, s.red[j]);
    const float wg = t < NS ? expx(mv - M) : 0.0f, ls = warp_sum(wg * lv);
    m.w[t] = wg;
    if (lane == 0) s.red[NW + warp] = ls;
    csync();
    float x = 0.0f;
    for (int sp = grp; sp < NS; sp += 32) {
      if (sp > grp) fetch(sp);
      UNROLL for (int j = 0; j < 8; j++) {
        const int q = sp + 4 * j;
        if (q < NS) x += m.w[q] * get64(P, s, v[j], pt + q * st + seg * 64 + d, e32);
      }
    }
    m.sum[grp][d] = x;
    csync();
    if (t < 64) {
      float l = 0.0f;
      UNROLL for (int j = 0; j < NW; j++) l += s.red[NW + j];
      const float o = rb((m.sum[0][d] + m.sum[1][d] + m.sum[2][d] + m.sum[3][d]) / l);
      put(P.attnl + hq * HD + seg * 64 + d, f2b(o * rb(sigm(gate))), e);
    }
    csync();
  }
}

// ------------------------------------------------------------------ the prefetch warp
// Issues one 32-byte sector per lane, in the order in which the compute warps will read them, at most P.window bytes of
// weights ahead of them. Only a hint: results never depend on it.
struct Prefetcher {
  const Params& P;
  Smem& s;
  int issued;
  bool dead;
  char* sink;
  FN void range(const void* p, long long bytes, int count) {               // count: weight bytes, or 0 (not paced)
    const char* q = (const char*)((size_t)p & ~(size_t)31);
    const char* end = (const char*)p + bytes;
    const int lane = tid() & 31;
    for (; q < end && !dead; q += 1024) {
      if (count) {
        Wait w;
        while (issued - s.prog > P.window) if (w.give_up(P, s)) { dead = true; break; }
        const bool late = issued + 1024 < s.prog;                          // already read by the compute warps
        issued += 1024;
        if (late) continue;
      }
      if (q + 32 * lane < end) prefetch_line(q + 32 * lane, P.pf_mode, sink, count != 0);
    }
  }
  template <int K> FN void rows(const unsigned char* W, const u16* S, int r0, int r1) {
    const int at = issued;
    range(S + (size_t)r0 * (K / 64), (long long)(r1 - r0) * (K / 32), 0);
    range(W + (size_t)r0 * K, (long long)(r1 - r0) * K, 1);
    issued = at + (r1 - r0) * K;                                           // exact, in step with s.prog
  }
};

FN void prefetch_warp(const Params& P, Smem& s, char* sink, int pos, int n) {
  if (P.pf_mode == 0) return;
  Prefetcher f{P, s, 0, false, sink + 16 * (tid() & 31)};
  int a0, a1, r0, r1, g0, g1;
  block_slice(HID, r0, r1);
  block_slice(INTER, g0, g1);
  for (int l = P.l0; l < P.l0 + P.nl && !f.dead; l++) {
    const Layer& L = P.L[l];
    const bool attn = (P.attn_mask >> l) & 1;
    block_slice(attn ? ATT_ROWS : GDN_ROWS, a0, a1);
    if (!attn) {
      const int c1 = imin(a1, C);
      if (a0 < c1) { f.range((const u16*)L.m[0] + a0 * 4, (c1 - a0) * 8, 0); f.range((const u16*)L.m[1] + a0 * 4, (c1 - a0) * 8, 0); }
    }
    f.rows<HID>(L.pw, L.ps, a0, a1);
    int u0, u1;
    if (attn) {
      const int NS = (pos + KSPLIT) / KSPLIT;
      block_slice(NKV * NS, u0, u1);
      for (int g = 0; g < NKV; g++) {
        const int k0 = imax(u0 - g * NS, 0) * KSPLIT, k1 = imin(imin(u1 - g * NS, NS) * KSPLIT, pos);
        if (k0 >= k1) continue;
        const size_t o = ((size_t)g * P.ml + k0) * HD;
        f.range((const u16*)L.m[2] + o, (long long)(k1 - k0) * HD * 2, 0);
        f.range((const u16*)L.m[3] + o, (long long)(k1 - k0) * HD * 2, 0);
      }
    } else {
      block_slice(H * 8, u0, u1);
      for (int h = u0 / 8; h * 8 < u1; h++) {
        const int c0 = imax(u0 - 8 * h, 0) * 16, nc = imin(u1 - 8 * h, 8) * 16 - c0;
        for (int k = 0; k < D; k++) f.range((const float*)L.m[5] + ((size_t)h * D + k) * D + c0, nc * 4, 0);
        f.range((const float*)L.m[6] + h * HROWS * D, (long long)n * D * 4, 0);
        for (int i = 0; i < n; i++) f.range((const float*)L.m[7] + (h * HROWS + i) * D + c0, nc * 4, 0);
      }
    }
    f.rows<2048>(L.ow, L.os, r0, r1);
    for (int g = g0; g < g1; g += 16) {                                    // gate and up rows are read in pairs
      const int e = imin(g + 16, g1);
      f.rows<HID>(L.gw, L.gs, g, e);
      f.rows<HID>(L.gw, L.gs, INTER + g, INTER + e);
    }
    f.rows<INTER>(L.dw, L.ds, r0, r1);
  }
  if (P.vocab && !f.dead) { block_slice(P.vocab, a0, a1); f.rows<HID>(P.head_w, P.head_s, a0, a1); }
}

// ------------------------------------------------------------------ the step
FN void prof(const Params& P, int op, int k) {                             // k = 0: inputs ready, 1: done
  if (P.prof && tid() == 0) P.prof[((size_t)bid() * EPOCHS + op) * 2 + k] = now_ns();
}
FN void fail_logits(const Params& P) {                                     // NaN: a failed step must not look like an answer
  int r0, r1;
  block_slice(P.vocab, r0, r1);
  for (int r = r0 + tid(); r < r1; r += NC) P.logits[r] = 0x7FC0;
}

FN void step_body(const Params& P, Smem& s, char* sink) {
  const int t = tid(), warp = t >> 5, lane = t & 31;
  const int pos = *P.pos, n = *P.n;
  const u32 e32 = *P.step * EPOCHS + 1;                                    // epoch of the first op; never 0 modulo EPOCHS
  const long long id = P.ids[0];
  if (t == 0) { s.prog = 0; s.stop = 0; s.quit = ldr(P.err) != 0; }        // one thread reads it: all must take the same branch
  sync_all();
  const bool bad = pos < 0 || pos >= P.ml || (pos + KSPLIT) / KSPLIT > MAXSPLIT || n < 0 || n > NHIST || id < 0 || nblk() > HID / 2;
  if (bad || s.quit) {                                                     // also: an earlier launch, or the other blocks, have failed
    if (bad && t == 0) set_err(P.err, 2u);
    if (warp < NW) fail_logits(P);
    return;
  }
  sync_all();
  if (warp >= NW) { prefetch_warp(P, s, sink, pos, n); return; }

  int r0, r1, g0, g1;
  block_slice(HID, r0, r1);                                                // residual rows of this block
  block_slice(INTER, g0, g1);
  const u16* emb = P.embed + (size_t)id * HID;
  for (int r = r0 + t; r < r1; r += NC) s.own[r - r0] = emb[r];
  auto none = [](int) {};
  auto resid = [&](u32 e) {                                                // h = bf16(h + bf16(W x)), published
    return [&, e](int u, int m, const float* a) {
      if (lane < m) {
        const u32 h = f2b(b2f(s.own[u + lane - r0]) + rb(a[lane]));
        s.own[u + lane - r0] = (u16)h;
        put(P.hl + u + lane, h, e & 0xffffu);
      }
    };
  };
  int op = 0;                                                              // op o publishes with epoch e32 + o
#define EP(o) ((e32 + (o)) & 0xffffu)
  for (int l = P.l0; l < P.l0 + P.nl; l++, op += OPS) {
    const Layer& L = P.L[l];
    const bool attn = (P.attn_mask >> l) & 1;
    if (check_quit(s)) { fail_logits(P); return; }
    // 0: input projection; for q, k, v rows with the convolution
    norm_in(P, s, l == P.l0 ? emb : nullptr, EP(op - 1), L.in_w);
    prof(P, op, 0);
    int a0, a1;
    block_slice(attn ? ATT_ROWS : GDN_ROWS, a0, a1);
    const u32 e0 = EP(op);
    if (attn) {
      gemv<HID, 4, false>(s, L.pw, L.ps, 0, a0, a1, none, [&](int u, int m, const float* a) { if (lane < m) put(P.projl + u + lane, f2b(a[lane]), e0); });
    } else {
      uint2 cs = make_uint2(0u, 0u), cw = cs;
      u16* st = (u16*)L.m[0];
      const u16* wt = (const u16*)L.m[1];
      gemv<HID, 4, false>(s, L.pw, L.ps, 0, a0, a1,
        [&](int u) { if (lane < 4 && u + lane < imin(a1, C)) { cs = *(const uint2*)(st + (u + lane) * 4); cw = *(const uint2*)(wt + (u + lane) * 4); } },
        [&](int u, int m, const float* a) {
          if (lane >= m) return;
          const int r = u + lane;
          u32 y = f2b(a[lane]);
          if (r < C) {                                                     // state <- [s1, s2, s3, x]; y = silu(w . state)
            const uint2 ns = make_uint2((cs.x >> 16) | (cs.y << 16), (cs.y >> 16) | (y << 16));
            *(uint2*)(st + r * 4) = ns;
            const float c = asf(ns.x << 16) * asf(cw.x << 16) + asf(ns.x & 0xffff0000u) * asf(cw.x & 0xffff0000u)
                          + asf(ns.y << 16) * asf(cw.y << 16) + asf(ns.y & 0xffff0000u) * asf(cw.y & 0xffff0000u);
            y = f2b(c * sigm(c));
          }
          if (P.fault && bid() == nblk() - 1 && r == a0 && l == P.l0) return;  // test of the timeout: one word never arrives
          put(P.projl + r, y, e0);
        });
    }
    prof(P, op, 1);
    // 1: recurrence or attention
    if (attn) attn_op(P, L, s, EP(op + 1), e32 + op + 1, pos);
    else gdn_op(P, L, s, EP(op + 1), n);
    prof(P, op + 1, 1);
    // 2: output projection, residual
    if (attn) copy_in<NQ * HD>(P, s, P.attnl, EP(op + 1));
    else gated_norm_in(P, s, EP(op + 2), (const float*)L.m[4]);
    prof(P, op + 2, 0);
    gemv<2048, 2, false>(s, L.ow, L.os, 0, r0, r1, none, resid(e32 + op + 2));
    prof(P, op + 2, 1);
    // 3: MLP gate and up, silu(gate) * up
    norm_in(P, s, nullptr, EP(op + 2), L.post_w);
    prof(P, op + 3, 0);
    const u32 e3 = EP(op + 3);
    gemv<HID, 4, true>(s, L.gw, L.gs, INTER, g0, g1, none, [&](int u, int m, const float* a) {
      if (lane < m) { const float x = rb(a[lane]), v = rb(a[2 + lane]); put(P.actl + u + lane, f2b(rb(x * sigm(x)) * v), e3); }
    });
    prof(P, op + 3, 1);
    // 4: MLP down, residual
    copy_in<INTER>(P, s, P.actl, e3);
    prof(P, op + 4, 0);
    gemv<INTER, 1, false>(s, L.dw, L.ds, 0, r0, r1, none, resid(e32 + op + 4));
    prof(P, op + 4, 1);
  }
  // LM head. Its input needs a row from every block, so by now all of them have read pos, n and step.
  norm_in(P, s, nullptr, EP(op - 1), P.final_w);
  if (check_quit(s)) { fail_logits(P); return; }
  prof(P, op, 0);
  if (bid() == 0 && t == 0) {
    *P.step = *P.step + 1;
    if (P.advance) { *P.pos = pos + 1; *P.n = P.flush ? 0 : n + 1; }
  }
  if (P.vocab) {
    int v0, v1;
    block_slice(P.vocab, v0, v1);
    gemv<HID, 4, false>(s, P.head_w, P.head_s, 0, v0, v1, none, [&](int u, int m, const float* a) { if (lane < m) P.logits[u + lane] = (u16)f2b(a[lane]); });
  }
  prof(P, op, 1);
#undef EP
}

// ------------------------------------------------------------------ stage 1 of the tests: weight streaming only
// The same products, prefetch and order as a step, with a constant input vector. sync: 0 none, 1 a grid barrier after every
// product (counter with timeout), 2 the same barrier made of one epoch word per block.
FN void stream_body(const Params& P, Smem& s, char* sink, int sync) {
  const int t = tid(), warp = t >> 5, lane = t & 31;
  if (t == 0) { s.prog = 0; s.stop = 0; s.quit = ldr(P.err) != 0; }
  sync_all();
  if (s.quit) return;
  sync_all();
  if (warp >= NW) { prefetch_warp(P, s, sink, 0, 0); return; }
  for (int i = t; i < INTER; i += NC) s.u.vec[i] = 1.0f + i;
  csync();
  const u32 e32 = *P.step * EPOCHS + 1;
  u32 phase = 0;
  float acc = 0.0f;
  auto none = [](int) {};
  auto sum = [&](int, int m, const float* a) { if (lane < m) acc += a[lane]; };
  auto barrier = [&]() {                                                   // false: a wait failed
    if (check_quit(s)) return false;
    if (sync == 1 && t == 0) {
      const u32 goal = (phase + 1) * nblk();
      grid_add(P.projl);
      Wait w;
      while ((int)(ldr(P.projl) - goal) < 0) if (w.give_up(P, s)) break;
    }
    if (sync == 2) {
      const u32 e = (e32 + phase) & 0xffffu;
      if (t == 0) put(P.hl + bid(), 0u, e);
      for (int b = t; b < nblk(); b += NC) get1(P, s, P.hl + b, e);
    }
    phase++;
    csync();
    return true;
  };
  int a0, a1, r0, r1, g0, g1;
  block_slice(HID, r0, r1);
  block_slice(INTER, g0, g1);
  for (int l = P.l0; l < P.l0 + P.nl; l++) {
    const Layer& L = P.L[l];
    block_slice((P.attn_mask >> l) & 1 ? ATT_ROWS : GDN_ROWS, a0, a1);
    gemv<HID, 4, false>(s, L.pw, L.ps, 0, a0, a1, none, sum);
    if (!barrier()) return;
    gemv<2048, 2, false>(s, L.ow, L.os, 0, r0, r1, none, sum);
    if (!barrier()) return;
    gemv<HID, 4, true>(s, L.gw, L.gs, INTER, g0, g1, none, sum);
    if (!barrier()) return;
    gemv<INTER, 1, false>(s, L.dw, L.ds, 0, r0, r1, none, sum);
    if (!barrier()) return;
  }
  block_slice(P.vocab, a0, a1);
  gemv<HID, 4, false>(s, P.head_w, P.head_s, 0, a0, a1, none, sum);
  if (acc == 1.2345f) set_err(P.err, 3u);                                  // keeps the products alive
}

// ------------------------------------------------------------------ launch
#ifndef MEGA_HOST
__global__ void __launch_bounds__(NT, 1) mega_step(const __grid_constant__ Params P) {
  __shared__ __align__(16) Smem s;
  __shared__ __align__(16) char sink[512];
  step_body(P, s, sink);
}
__global__ void __launch_bounds__(NT, 1) mega_stream(const __grid_constant__ Params P, int sync) {
  __shared__ __align__(16) Smem s;
  __shared__ __align__(16) char sink[512];
  stream_body(P, s, sink, sync);
}

// How many blocks of the step kernel can be resident at once, SM count and L2 bytes of the current device.
extern "C" int mega_info(int* max_blocks, int* sms, int* l2_bytes) {
  int dev = 0, per = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(sms, cudaDevAttrMultiProcessorCount, dev);
  cudaDeviceProp prop;
  if (e == cudaSuccess) e = cudaGetDeviceProperties(&prop, dev);
  if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, mega_step, NT, 0);
  if (e != cudaSuccess) return (int)e;
  *l2_bytes = prop.l2CacheSize;
  *max_blocks = per * *sms;
  return 0;
}
extern "C" int mega_sizeof_params() { return (int)sizeof(Params); }

// sync < 0: the step; otherwise the streaming test. coop: cooperative launch, where the driver itself refuses a grid that
// cannot be resident as a whole. Returns a cudaError_t, or -1 if the grid would not fit.
extern "C" int mega_launch(const Params* P, int grid, int coop, int sync, void* stream) {
  static int fits[64] = {};                                                // per device, asked once
  int dev = 0, sms = 0, l2 = 0;
  int e = (int)cudaGetDevice(&dev);
  if (e || dev >= 64) return e ? e : -1;
  if (!fits[dev]) e = mega_info(&fits[dev], &sms, &l2);
  if (e) return e;
  const int fit = fits[dev];
  if (grid < 1 || grid > fit || grid > HID / 2) return -1;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeCooperative;
  at[0].val.cooperative = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cfg.attrs = at;
  cfg.numAttrs = coop ? 1 : 0;
  return (int)(sync < 0 ? cudaLaunchKernelEx(&cfg, mega_step, *P) : cudaLaunchKernelEx(&cfg, mega_stream, *P, sync));
}
#endif
