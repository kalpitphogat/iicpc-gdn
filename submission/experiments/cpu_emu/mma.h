// Emulated nvcuda::wmma: every lane of a warp holds the whole 16x16 tile and repeats the arithmetic. Stores go through
// a warp barrier so that all lanes have loaded before memory changes. Checks the 32-byte alignment WMMA requires.
#pragma once
#include "cuda_fp16.h"
namespace nvcuda { namespace wmma {
struct matrix_a {}; struct matrix_b {}; struct accumulator {};
struct row_major {}; struct col_major {};
enum layout_t { mem_row_major, mem_col_major };
template <class U, int M, int N, int K, class T, class L = void> struct fragment { float x[256]; static constexpr int num_elements = 256; };
inline void aligned(const void* p) { assert(((uintptr_t)p & 31) == 0); }
template <class F> inline void fill_fragment(F& f, float v) { for (float& e : f.x) e = v; }
template <class U, class L>
inline void load_matrix_sync(fragment<U, 16, 16, 16, __half, L>& f, const __half* p, unsigned ldm) {
    aligned(p);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j)
            f.x[i * 16 + j] = __half2float(std::is_same_v<L, col_major> ? p[j * ldm + i] : p[i * ldm + j]);
}
inline void load_matrix_sync(fragment<accumulator, 16, 16, 16, float>& f, const float* p, unsigned ldm, layout_t) {
    aligned(p);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j) f.x[i * 16 + j] = p[i * ldm + j];
}
inline void store_matrix_sync(float* p, const fragment<accumulator, 16, 16, 16, float>& f, unsigned ldm, layout_t) {
    aligned(p);
    warp_barrier[threadIdx.x / 32].arrive_and_wait();
    if (threadIdx.x % 32 == 0)
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j) p[i * ldm + j] = f.x[i * 16 + j];
    warp_barrier[threadIdx.x / 32].arrive_and_wait();
}
template <class A, class B, class C> inline void mma_sync(C& d, const A& a, const B& b, const C& c) {
    float r[256];
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j) {
            float s = c.x[i * 16 + j];
            for (int k = 0; k < 16; ++k) s += a.x[i * 16 + k] * b.x[k * 16 + j];
            r[i * 16 + j] = s;
        }
    std::memcpy(d.x, r, sizeof r);
}
}}  // namespace nvcuda::wmma
