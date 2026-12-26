// CPU stand-ins for the few CUDA things wy_scan_t4.cu uses, so its logic can be run without a GPU (cpu_emu/emu.cpp).
#pragma once
#include <barrier>
#include <cassert>
#include <cstdint>
#include <cstring>
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
struct Idx3 { int x, y, z; };
inline thread_local Idx3 threadIdx, blockIdx;
inline std::barrier<> block_barrier(128);
inline std::barrier<> warp_barrier[4]{std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)};
inline void __syncthreads() { block_barrier.arrive_and_wait(); }
struct __half { _Float16 v; };
inline __half __float2half(float x) { return {(_Float16)x}; }
inline float __half2float(__half x) { return (float)x.v; }
