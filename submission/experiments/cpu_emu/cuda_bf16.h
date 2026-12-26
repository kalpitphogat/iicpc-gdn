#pragma once
#include "cuda_fp16.h"
struct __nv_bfloat16 { uint16_t v; };
inline float __bfloat162float(__nv_bfloat16 x) { uint32_t u = (uint32_t)x.v << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline __nv_bfloat16 __float2bfloat16(float f) {           // round to nearest even
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return {(uint16_t)(u >> 16)};
}
