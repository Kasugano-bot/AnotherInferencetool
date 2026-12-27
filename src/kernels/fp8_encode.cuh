#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace ait::kernels::detail {

// sm_86 lacks a native FP8 converter. After saturation, normals lose
// 20 mantissa bits and use exponent bias 7 instead of 127. Adding half
// an ulp minus one plus the retained low bit implements ties-to-even.
// Subnormals lie on a 2^-9 grid and can round up to the first normal.
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_u8(float x) {
  x = fminf(fmaxf(x, -448.0f), 448.0f);
  const uint32_t t = __float_as_uint(fabsf(x));
  const uint32_t sign = (__float_as_uint(x) >> 24) & 0x80u;
  const uint32_t rounded = (t + 0x7ffffu + ((t >> 20) & 1u) - (120u << 23)) >> 20;
  const uint32_t tiny = __float2uint_rn(fabsf(x) * 512.f);
  return static_cast<uint8_t>(sign | (t < (121u << 23) ? tiny : rounded));
}

}  // namespace ait::kernels::detail
