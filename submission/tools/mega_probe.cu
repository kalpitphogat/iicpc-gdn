// Dev probe: how fast can one persistent kernel stream all int8 weights of a decode step, with a grid barrier between products?
#include <cuda_runtime.h>
#include <cstdint>
struct Op { const uint8_t* w; const float* x; float* y; int rows, k; };
static __device__ __forceinline__ bool gbar(volatile unsigned* c, unsigned n, unsigned& phase, volatile unsigned* err) {
  __syncthreads(); phase++; bool ok = true;
  if (threadIdx.x == 0) {
    unsigned t = atomicAdd((unsigned*)c, 1u) + 1u; (void)t; unsigned goal = phase * n; long long t0 = clock64();
    while ((int)(*c - goal) < 0) { if (*err || clock64() - t0 > 600000000ll) { *err = 1; ok = false; break; } }
  }
  __syncthreads(); return !*err;
}
__global__ void __launch_bounds__(256, 2) stream(const Op* ops, int nops, volatile unsigned* bar, volatile unsigned* err, int barrier) {
  __shared__ float xs[4096]; unsigned phase = 0; const int n = gridDim.x, me = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int o = 0; o < nops; o++) {
    Op p = ops[o];
    for (int i = threadIdx.x; i < p.k; i += blockDim.x) xs[i] = p.x[i];
    __syncthreads();
    int per = (p.rows + n * 8 - 1) / (n * 8), r0 = (me * 8 + w) * per, r1 = min(r0 + per, p.rows);      // rows of this warp
    for (int r = r0; r < r1; r++) {
      float a = 0; const uint4* q = (const uint4*)(p.w + (size_t)r * p.k);
      for (int c = lane; c < p.k / 16; c += 64) {
        uint4 v0 = __ldg(q + c), v1 = __ldg(q + c + 32); const float* x0 = xs + c * 16; const float* x1 = xs + (c + 32) * 16;
        #pragma unroll
        for (int j = 0; j < 4; j++) { unsigned u = (&v0.x)[j], z = (&v1.x)[j];
          #pragma unroll
          for (int b = 0; b < 4; b++) { a += (float)(int8_t)(u >> (8 * b)) * x0[j * 4 + b]; a += (float)(int8_t)(z >> (8 * b)) * x1[j * 4 + b]; } }
      }
      #pragma unroll
      for (int s = 16; s; s >>= 1) a += __shfl_xor_sync(~0u, a, s);
      if (!lane) p.y[r] = a;
    }
    if (barrier && !gbar(bar, n, phase, err)) return;
  }
}
extern "C" int run_stream(const Op* ops, int nops, unsigned* bar, unsigned* err, int grid, int barrier, void* s) {
  stream<<<grid, 256, 0, (cudaStream_t)s>>>(ops, nops, bar, err, barrier); return (int)cudaGetLastError();
}
