// CPU emulator for gdnk_t4.cu: every GPU thread is a fiber (ucontext) on one CPU thread; a random warp runs until it blocks, shared memory starts
// as garbage. A missing barrier shows up as a wrong or seed-dependent result, a barrier not reached by all threads as an error. It checks logic and
// the operand layouts of the PTX ISA manual as written down below; it cannot check timing, registers, or that the layouts below match the hardware.
#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>
#include <functional>
#include <vector>
#define FN inline
#define UNROLL
struct uint2 { u32 x, y; };
struct alignas(16) uint4 { u32 x, y, z, w; };
inline uint2 make_uint2(u32 a, u32 b) { return {a, b}; }
inline uint4 make_uint4(u32 a, u32 b, u32 c, u32 d) { return {a, b, c, d}; }
namespace emu {
enum { READY, BLOCK, WARP, DONE };
struct Fiber { ucontext_t c; int state; };
struct Op { const void* p[32]; float f[32]; int n = 0, tag = 0; };
inline std::vector<Fiber> fb;
inline std::vector<char> stacks;
inline Op ops[32];
inline ucontext_t sched;
inline int cur, NT, px, py, waiting;
inline const char* error;
inline std::function<void()> body;
inline uint64_t rng = 1;
inline u32 rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (u32)(rng >> 20); }
inline void entry() { body(); fb[cur].state = DONE; swapcontext(&fb[cur].c, &sched); }
inline void block(int s) { fb[cur].state = s; const int me = cur; swapcontext(&fb[me].c, &sched); }
// a warp operation: the last lane to arrive releases the others; all lanes must be in the same kind of operation
template <class F> inline void warp(int tag, F deposit) {
  const int w = cur >> 5;
  Op& o = ops[w];
  if (o.n && o.tag != tag) error = "lanes of a warp are in different operations";
  o.tag = tag;
  deposit(o, cur & 31);
  if (++o.n < 32) { block(WARP); return; }
  o.n = 0;
  for (int i = w * 32; i < w * 32 + 32; i++) fb[i].state = READY;
}
inline const char* run(int nt, int x, int y, std::function<void()> f) {
  NT = nt; px = x; py = y; body = f; waiting = 0; error = nullptr;
  constexpr size_t ST = 64 * 1024;
  if (fb.size() < (size_t)nt) { fb.resize(nt); stacks.resize(nt * ST); }
  for (int i = 0; i < 32; i++) ops[i].n = 0;
  for (int i = 0; i < nt; i++) {
    getcontext(&fb[i].c);
    fb[i].c.uc_stack.ss_sp = &stacks[i * ST]; fb[i].c.uc_stack.ss_size = ST; fb[i].c.uc_link = nullptr; fb[i].state = READY;
    makecontext(&fb[i].c, (void (*)())entry, 0);
  }
  int w = 0;
  for (;;) {
    int cand[64], n = 0;
    for (int v = 0; v < nt / 32; v++) for (int i = 0; i < 32; i++) if (fb[v * 32 + i].state == READY) { cand[n++] = v; break; }
    if (!n) return error ? error : [&] { for (int i = 0; i < nt; i++) if (fb[i].state != DONE) return "deadlock"; return (const char*)nullptr; }();
    bool same = false;
    for (int i = 0; i < n; i++) same |= cand[i] == w;
    if (!same || rnd() % 16 == 0) w = cand[rnd() % n];
    const int o = rnd() % 32;
    for (int i = 0; i < 32; i++) {
      const int l = w * 32 + (i + o) % 32;
      if (fb[l].state == READY) { cur = l; swapcontext(&sched, &fb[l].c); if (error) return error; }
    }
  }
}
}  // namespace emu
inline int tid() { return emu::cur; }
inline int bx() { return emu::px; }
inline int by() { return emu::py; }
inline void bsync() {
  if (++emu::waiting < emu::NT) { emu::block(emu::BLOCK); return; }
  emu::waiting = 0;
  for (int i = 0; i < emu::NT; i++) { if (i != emu::cur && emu::fb[i].state != emu::BLOCK) emu::error = "block barrier while a lane waits elsewhere"; emu::fb[i].state = emu::READY; }
}
inline void wsync() { emu::warp(1, [](emu::Op&, int) {}); }
inline float asf(u32 v) { float f; memcpy(&f, &v, 4); return f; }
inline u32 asu(float v) { u32 u; memcpy(&u, &v, 4); return u; }
inline float h2f(u32 h) { u16 a = (u16)h; _Float16 v; memcpy(&v, &a, 2); return (float)v; }
inline u32 f2h(float f) { _Float16 v = (_Float16)f; u16 a; memcpy(&a, &v, 2); return a; }
inline int dp_lo(u32 x, u32 w, int c) { return c + (int16_t)x * (int8_t)w + (int16_t)(x >> 16) * (int8_t)(w >> 8); }
inline int dp_hi(u32 x, u32 w, int c) { return dp_lo(x, w >> 16, c); }
inline float shfl(float v, int mask) {
  static float s[32][32];
  const int w = emu::cur >> 5, l = emu::cur & 31;
  emu::warp(2 + mask, [&](emu::Op&, int k) { s[w][k] = v; });
  const float r = s[w][l ^ mask];
  wsync();                                                                 // keep s until every lane has read
  return r;
}
// ldmatrix m8n8.x4.b16: lane l supplies the address of row l % 8 of matrix l / 8; every lane receives, of each matrix, row lane / 4, columns
// 2 (lane % 4) and + 1; .trans: the same of the transposed matrix.
inline void ldm_any(u32* r, const u16* p, bool tr) {
  static u16 v[32][4][8][8];
  const int w = emu::cur >> 5, l = emu::cur & 31;
  if ((uintptr_t)p % 16) emu::error = "ldmatrix address is not 16-byte aligned";
  emu::warp(tr ? 65 : 64, [&](emu::Op&, int k) {
    memcpy(v[w][k / 8][k % 8], p, 16);                                     // read on arrival: a missing warp barrier before it shows
  });
  for (int k = 0; k < 4; k++) {
    const int i = l / 4, j = l % 4 * 2;
    r[k] = tr ? v[w][k][j][i] | (u32)v[w][k][j + 1][i] << 16 : v[w][k][i][j] | (u32)v[w][k][i][j + 1] << 16;
  }
  wsync();
}
inline void ldm(u32* r, const u16* p) { ldm_any(r, p, false); }
inline void ldmt(u32* r, const u16* p) { ldm_any(r, p, true); }
// mma m16n8k8, fp16 x fp16 -> fp32. Lane fragments (q = lane / 4, e = lane % 4 * 2): a[0] = A[q][e, e + 1], a[1] = A[q + 8][e, e + 1];
// b = B[e, e + 1][q]; c[0, 1] = C[q][e, e + 1], c[2, 3] = C[q + 8][e, e + 1].
inline void mma(float* c, const u32* a, u32 b) {
  static float A[32][16][8], B[32][8][8];
  const int w = emu::cur >> 5, l = emu::cur & 31, q = l / 4, e = l % 4 * 2;
  emu::warp(66, [&](emu::Op&, int) {
    for (int i = 0; i < 2; i++) { A[w][q + 8 * i][e] = h2f(a[i]); A[w][q + 8 * i][e + 1] = h2f(a[i] >> 16); }
    B[w][e][q] = h2f(b); B[w][e + 1][q] = h2f(b >> 16);
  });
  for (int i = 0; i < 4; i++) for (int k = 0; k < 8; k++) c[i] += A[w][q + (i >> 1) * 8][k] * B[w][k][e + (i & 1)];
  wsync();
}
