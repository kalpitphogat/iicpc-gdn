// CPU emulator for mega_b1.cu: every GPU thread is a fiber on one CPU thread. Included by mega_b1.cu when MEGA_HOST is defined.
// Runnable warps are picked at random (seeded), so a missing barrier shows up as a wrong or seed-dependent result, and a
// barrier that some thread never reaches shows up as a deadlock. It checks logic, not timing, registers or memory ordering.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#if !defined(__x86_64__)
#error "the fiber switch is written for x86-64"
#endif
#define FN inline __attribute__((always_inline))
#define UNROLL
struct uint2 { u32 x, y; };
struct uint4 { u32 x, y, z, w; };
struct float4 { float x, y, z, w; };
inline uint2 make_uint2(u32 a, u32 b) { return {a, b}; }
inline uint4 make_uint4(u32 a, u32 b, u32 c, u32 d) { return {a, b, c, d}; }
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }

extern "C" void emu_switch(void** save, void* load);
asm(R"(
.text
.globl emu_switch
.type emu_switch,@function
emu_switch:
  pushq %rbp; pushq %rbx; pushq %r12; pushq %r13; pushq %r14; pushq %r15
  movq %rsp, (%rdi)
  movq %rsi, %rsp
  popq %r15; popq %r14; popq %r13; popq %r12; popq %rbx; popq %rbp
  ret
.size emu_switch,.-emu_switch
)");

namespace emu {
enum { READY, BLOCKED, DONE };
struct Fiber { void* sp; int block, tid, state; };
struct Warp { int waiting = 0, tag = 0; float val[32]; float out; };
struct Block { int nc = 0, na = 0; Smem* smem; alignas(16) char sink[512]; std::vector<Warp> warps; };
inline std::vector<Fiber> fibers;
inline std::vector<Block> blocks;
inline Fiber* cur;
inline void* sched_sp;
inline int grid;
inline u64 clock_ns = 1000, rng = 1, naps = 0;
inline bool broken = false, late = false;                                   // late: the last block starts after all others have ended
inline std::function<void()> body;
constexpr size_t STACK = 64 * 1024;

inline u32 rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (u32)(rng >> 11); }
inline void yield() { emu_switch(&cur->sp, sched_sp); }
inline void entry() { body(); cur->state = DONE; yield(); abort(); }
inline void wake(int block, int t0, int t1) { for (int t = t0; t < t1; t++) fibers[block * NT + t].state = READY; }
inline void barrier(int& count, int need) {
  if (++count == need) { count = 0; wake(cur->block, 0, need); return; }
  cur->state = BLOCKED;
  yield();
}
template <class F> inline float collective(float v, int tag, F f) {        // the butterfly reduction of warp_sum / warp_max
  Warp& w = blocks[cur->block].warps[cur->tid >> 5];
  const int lane = cur->tid & 31;
  if (w.waiting && w.tag != tag) { fprintf(stderr, "emulator: lanes of a warp are in different reductions\n"); broken = true; }
  w.tag = tag;
  w.val[lane] = v;
  if (++w.waiting == 32) {
    w.waiting = 0;
    for (int o = 16; o; o >>= 1) { float n[32]; for (int i = 0; i < 32; i++) n[i] = f(w.val[i], w.val[i ^ o]); memcpy(w.val, n, sizeof n); }
    wake(cur->block, cur->tid & ~31, (cur->tid & ~31) + 32);
    return w.val[lane];
  }
  cur->state = BLOCKED;
  yield();
  return w.val[lane];                                                      // valid until this lane enters the next reduction
}
// 0: all threads finished; 1: deadlock (or mixed reductions)
inline int run(int nblocks, u64 seed, std::function<void()> f) {
  grid = nblocks; rng = seed * 2654435761u + 88172645463325252ull; body = f; broken = false; naps = 0;
  fibers.assign((size_t)nblocks * NT, Fiber());
  blocks.assign(nblocks, Block());
  char* stacks = (char*)aligned_alloc(64, fibers.size() * STACK);
  for (int b = 0; b < nblocks; b++) {
    blocks[b].smem = (Smem*)aligned_alloc(64, (sizeof(Smem) + 63) & ~63);
    memset((void*)blocks[b].smem, 0x7f, sizeof(Smem));                     // shared memory starts undefined
    blocks[b].warps.resize(NT / 32);
  }
  for (size_t i = 0; i < fibers.size(); i++) {
    void** top = (void**)(stacks + (i + 1) * STACK) - 1;                   // alignment: rsp = 8 mod 16 at function entry
    *--top = (void*)entry;
    top -= 6;
    fibers[i] = {top, (int)(i / NT), (int)(i % NT), READY};
  }
  const int nw = (int)fibers.size() / 32;
  int left = (int)fibers.size();
  while (left) {
    const int start = (int)(rnd() % nw);
    bool any = false;
    for (int k = 0; k < nw && !any; k++) {
      const int w = (start + k) % nw;
      if (late && w >= nw - NT / 32 && left > NT) continue;
      for (int i = w * 32; i < w * 32 + 32; i++)
        if (fibers[i].state == READY) {
          any = true;
          cur = &fibers[i];
          emu_switch(&sched_sp, cur->sp);
          if (cur->state == DONE) left--;
        }
    }
    if (!any || broken) break;
  }
  for (auto& b : blocks) free(b.smem);
  free(stacks);
  if (left) fprintf(stderr, "emulator: deadlock, %d threads never finished\n", left);
  return left || broken;
}
}  // namespace emu

inline int tid() { return emu::cur->tid; }
inline int bid() { return emu::cur->block; }
inline int nblk() { return emu::grid; }
inline void csync() { if (tid() >= NC) { fprintf(stderr, "emulator: prefetch warp in csync\n"); emu::broken = true; } emu::barrier(emu::blocks[bid()].nc, NC); }
inline void sync_all() { emu::barrier(emu::blocks[bid()].na, NT); }
inline void nap(int) { emu::clock_ns += 10; emu::naps++; emu::yield(); }
inline u64 now_ns() { return emu::clock_ns; }
inline u64 now_clk() { return emu::clock_ns; }
inline u32 ldr(const u32* p) { return *(const volatile u32*)p; }
inline u64 ldr(const u64* p) { return *(const volatile u64*)p; }
inline uint4 ldr4(const u32* p) { if ((size_t)p & 15) { fprintf(stderr, "emulator: misaligned vector load\n"); emu::broken = true; } return {ldr(p), ldr(p + 1), ldr(p + 2), ldr(p + 3)}; }
inline void str(u32* p, u32 v) { *(volatile u32*)p = v; }
inline void str(u64* p, u64 v) { *(volatile u64*)p = v; }
inline uint4 ldw(const uint4* p) { return *p; }
inline volatile char prefetch_sink;
inline void prefetch_line(const void* p, int, void*, bool) { prefetch_sink = *(const char*)p; }   // faults if out of bounds
inline void set_err(u32* p, u32 code) { if (!*p) *p = code; }
inline u32 grid_add(u32* p) { return (*p)++; }
inline void add_prog(volatile int* p, int v) { *p = *p + v; }
inline float warp_sum(float v) { return emu::collective(v, 1, [](float a, float b) { return a + b; }); }
inline float warp_max(float v) { return emu::collective(v, 2, [](float a, float b) { return fmaxf(a, b); }); }
inline u32 asu(float v) { u32 u; memcpy(&u, &v, 4); return u; }
inline float asf(u32 u) { float v; memcpy(&v, &u, 4); return v; }
inline u32 f2b(float f) {                                                   // nearest, ties to even
  const u32 u = asu(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
inline float h2f(u16 h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const float v = e == 0 ? ldexpf((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexpf((float)(m + 1024), e - 25);
  return h & 0x8000 ? -v : v;
}
inline u32 perm(u32 a, u32 b, u32 s) {
  const u64 ab = ((u64)b << 32) | a;
  u32 r = 0;
  for (int i = 0; i < 4; i++) r |= (u32)((ab >> (8 * ((s >> (4 * i)) & 7))) & 255) << (8 * i);
  return r;
}
inline float expx(float x) { return expf(x); }
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
