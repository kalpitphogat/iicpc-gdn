// Probe: how fast are the tensor-core instructions themselves on this GPU (no memory traffic)? 32 independent accumulators per warp.
#include <stdint.h>
typedef uint32_t u32;
#define UNROLL _Pragma("unroll")
#define K(name, NACC, DECL, OP, SUM) extern "C" __global__ void name(float* out, int n, u32 a, u32 b) { \
  DECL; UNROLL for (int i = 0; i < 32; i++) UNROLL for (int j = 0; j < NACC; j++) c[i][j] = 0; u32 x[4] = {a, b, a ^ 1u, b ^ 1u}; \
  for (int it = 0; it < n; it++) { UNROLL for (int i = 0; i < 32; i++) { OP; } } \
  float s = 0; UNROLL for (int i = 0; i < 32; i++) UNROLL for (int j = 0; j < NACC; j++) s += (float)c[i][j]; if (s == 12345.678f) out[0] = s; }
K(m_i8, 2, int c[32][2], asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(c[i][0]), "+r"(c[i][1]) : "r"(x[i & 3]), "r"(x[(i >> 2) & 3])), s)
K(m_f16, 4, float c[32][4], asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};" : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(x[i & 3]), "r"(x[(i + 1) & 3]), "r"(x[(i >> 2) & 3])), s)
K(m_h16, 2, u32 c[32][2], asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%0, %1};" : "+r"(c[i][0]), "+r"(c[i][1]) : "r"(x[i & 3]), "r"(x[(i + 1) & 3]), "r"(x[(i >> 2) & 3])), s)
