#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ait::kernels::qsa {

// ===========================================================================
// Register-Only Orthogonal Randomized FWHT-256 & Gaussian Lloyd-Max Codecs
//
// Orthogonal transform for head_dim = 256 = 2^8:
//   R   = (1/16) * H_256 * diag(s)
//   R^T = diag(s) * (1/16) * H_256
// where s in {-1, +1}^256 is a fixed deterministic Rademacher sign vector
// generated via SplitMix64(0x517cc1b727220a95ULL + w) for w = 0..7.
//
// Exact orthogonal invariants (ZERO inverse rotation inside attention loops):
//   1. Keys:   (R q)^T (R k) = q^T k
//   2. Values: sum_j p_j (R v_j) = R (sum_j p_j v_j) -> apply R^T ONCE in epilogue
//
// Post-FWHT coordinates are isotropic N(0, sigma^2), quantized via exact FP16
// Gaussian Lloyd-Max symmetric centroids (4-bit: 16 levels, 3-bit: 8 levels)
// and dequantized into FP16 with zero-SMEM prmt.b32 (__byte_perm) instructions.
// ===========================================================================

__host__ __device__ __forceinline__ uint32_t fwht256_sign_word(int word_idx) {
  switch (word_idx & 7) {
    case 0: return 0xe31cf92bu;
    case 1: return 0x1acad2f4u;
    case 2: return 0x690321deu;
    case 3: return 0xc940611eu;
    case 4: return 0x122b9c1bu;
    case 5: return 0x8162fa61u;
    case 6: return 0xfa92ab47u;
    default: return 0xadc9b354u;
  }
}

__host__ __device__ __forceinline__ float fwht256_sign_f32(int d) {
  return ((fwht256_sign_word(d >> 5) >> (d & 31)) & 1u) ? -1.0f : 1.0f;
}

// ---------------------------------------------------------------------------
// 1. Warp-Level Register-Only FWHT-256 (ZERO SMEM, ZERO __syncthreads!)
//    Layout A (contiguous-8): lane in [0..31] holds dims [lane*8 .. lane*8+7].
//    Layout B (strided-32):   lane in [0..31] holds dims [lane + 32*r], r=0..7.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fwht256_apply_signs_warp_8f(float v[8], int lane) {
  const uint32_t s_byte = (fwht256_sign_word(lane >> 2) >> ((lane & 3) * 8)) & 0xFFu;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t flip = ((s_byte >> j) & 1u) << 31;
    v[j] = __uint_as_float(__float_as_uint(v[j]) ^ flip);
  }
}

__device__ __forceinline__ void fwht256_apply_signs_strided32_8f(float v[8], int lane) {
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    const uint32_t flip = ((fwht256_sign_word(r) >> lane) & 1u) << 31;
    v[r] = __uint_as_float(__float_as_uint(v[r]) ^ flip);
  }
}

__device__ __forceinline__ void fwht256_butterfly_warp_8f(float v[8], int lane) {
  // Stages 0..2: intra-lane strides 1, 2, 4 (100% local registers)
  #pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const float a = v[i], b = v[i + 1];
    v[i] = a + b;
    v[i + 1] = a - b;
  }
  #pragma unroll
  for (int i = 0; i < 8; i += 4) {
    const float a0 = v[i], b0 = v[i + 2];
    const float a1 = v[i + 1], b1 = v[i + 3];
    v[i] = a0 + b0;
    v[i + 2] = a0 - b0;
    v[i + 1] = a1 + b1;
    v[i + 3] = a1 - b1;
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float a = v[i], b = v[i + 4];
    v[i] = a + b;
    v[i + 4] = a - b;
  }
  // Stages 3..7: inter-lane strides 8, 16, 32, 64, 128 (warp XOR offsets 1, 2, 4, 8, 16)
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const bool hi = (lane & off) != 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float other = __shfl_xor_sync(0xffffffffu, v[j], off);
      v[j] = hi ? (other - v[j]) : (v[j] + other);
    }
  }
}

// Forward R x = (extra_scale / 16) * H_256 * (s * x), contiguous-8 warp layout
__device__ __forceinline__ void fwht256_forward_warp_8f(float v[8], int lane,
                                                        float extra_scale = 1.0f) {
  fwht256_apply_signs_warp_8f(v, lane);
  fwht256_butterfly_warp_8f(v, lane);
  const float sc = 0.0625f * extra_scale;
  #pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= sc;
}

// Inverse R^T y = s * (1/16) * H_256 * y, contiguous-8 warp layout
__device__ __forceinline__ void fwht256_inverse_warp_8f(float v[8], int lane) {
  fwht256_butterfly_warp_8f(v, lane);
  #pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= 0.0625f;
  fwht256_apply_signs_warp_8f(v, lane);
}

// Because H_256 = H_8 (x) H_32, the exact same 8-stage butterfly handles
// strided-32 layout (d = lane + 32*r): local H_8 on r + warp H_32 on lane!
__device__ __forceinline__ void fwht256_forward_warp_strided32_8f(float v[8], int lane,
                                                                  float extra_scale = 1.0f) {
  fwht256_apply_signs_strided32_8f(v, lane);
  fwht256_butterfly_warp_8f(v, lane);
  const float sc = 0.0625f * extra_scale;
  #pragma unroll
  for (int r = 0; r < 8; ++r) v[r] *= sc;
}

__device__ __forceinline__ void fwht256_inverse_warp_strided32_8f(float v[8], int lane) {
  fwht256_butterfly_warp_8f(v, lane);
  #pragma unroll
  for (int r = 0; r < 8; ++r) v[r] *= 0.0625f;
  fwht256_apply_signs_strided32_8f(v, lane);
}

// ---------------------------------------------------------------------------
// 2. Block-256 FWHT-256 (0 SMEM Bank Conflicts, ONLY 2 __syncthreads()!)
//    Thread tid in [0..255] owns dim d = tid.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fwht256_butterfly_block256(float x, int tid,
                                                            float (&s_tmp)[8][36]) {
  const int wid = tid >> 5;
  const int lane = tid & 31;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, x, off);
    x = (lane & off) ? (other - x) : (x + other);
  }
  s_tmp[wid][lane] = x;
  __syncthreads();

  const int g = (wid << 2) + (lane >> 3);
  const int k = lane & 7;
  float y = s_tmp[k][g];
  #pragma unroll
  for (int off = 1; off <= 4; off <<= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, y, off);
    y = (k & off) ? (other - y) : (y + other);
  }
  s_tmp[k][g] = y;
  __syncthreads();
  return s_tmp[wid][lane];
}

// Paired float2 Block-256 FWHT-256 (rotates K & V simultaneously, 0 bank conflicts!)
// Stride 34 float2 = 68 banks = 4 mod 32 -> 0 conflicts for both 16-lane phases.
__device__ __forceinline__ float2 fwht256_butterfly_block256_f2(float2 x, int tid,
                                                                float2 (&s_tmp)[8][34]) {
  const int wid = tid >> 5;
  const int lane = tid & 31;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const float ox = __shfl_xor_sync(0xffffffffu, x.x, off);
    const float oy = __shfl_xor_sync(0xffffffffu, x.y, off);
    if (lane & off) {
      x.x = ox - x.x;
      x.y = oy - x.y;
    } else {
      x.x = x.x + ox;
      x.y = x.y + oy;
    }
  }
  s_tmp[wid][lane] = x;
  __syncthreads();

  const int g = (wid << 2) + (lane >> 3);
  const int k = lane & 7;
  float2 y = s_tmp[k][g];
  #pragma unroll
  for (int off = 1; off <= 4; off <<= 1) {
    const float ox = __shfl_xor_sync(0xffffffffu, y.x, off);
    const float oy = __shfl_xor_sync(0xffffffffu, y.y, off);
    if (k & off) {
      y.x = ox - y.x;
      y.y = oy - y.y;
    } else {
      y.x = y.x + ox;
      y.y = y.y + oy;
    }
  }
  s_tmp[k][g] = y;
  __syncthreads();
  return s_tmp[wid][lane];
}

// ---------------------------------------------------------------------------
// 3. Exact FP16 Gaussian Lloyd-Max 4-bit (16 levels) & 3-bit (8 levels) Codecs
//    Zero-SMEM prmt.b32 (__byte_perm) FP16 dequantization!
// ---------------------------------------------------------------------------

// 4-bit Lloyd-Max N(0, 1) exact FP16 centroids:
//   mag 0..7: 0.128418 (0x301c), 0.388184 (0x3636), 0.656738 (0x3941), 0.942383 (0x3b8a),
//             1.256836 (0x3d07), 1.618164 (0x3e79), 2.068359 (0x4023), 2.732422 (0x4177)
__host__ __device__ __forceinline__ float lm4_to_f32(uint8_t nibble) {
  static constexpr float kLut[8] = {
      0.12841797f, 0.38818359f, 0.65673828f, 0.94238281f,
      1.25683594f, 1.61816406f, 2.06835938f, 2.73242188f,
  };
  const float v = kLut[nibble & 7u];
  return (nibble & 8u) ? -v : v;
}

__device__ __forceinline__ uint8_t f32_to_lm4(float x, float& centroid_out) {
  const uint8_t sign = (x < 0.0f) ? 8u : 0u;
  const float ax = fabsf(x);
  uint8_t mag;
  float c;
  if (ax < 1.09960938f) {
    if (ax < 0.52246094f) {
      if (ax < 0.25830078f) { mag = 0u; c = 0.12841797f; }
      else                  { mag = 1u; c = 0.38818359f; }
    } else {
      if (ax < 0.79956055f) { mag = 2u; c = 0.65673828f; }
      else                  { mag = 3u; c = 0.94238281f; }
    }
  } else {
    if (ax < 1.84326172f) {
      if (ax < 1.43750000f) { mag = 4u; c = 1.25683594f; }
      else                  { mag = 5u; c = 1.61816406f; }
    } else {
      if (ax < 2.40039062f) { mag = 6u; c = 2.06835938f; }
      else                  { mag = 7u; c = 2.73242188f; }
    }
  }
  centroid_out = sign ? -c : c;
  return sign | mag;
}

__device__ __forceinline__ void qsa_dequant_lm4_u32_to_f16_swizzled(
    uint32_t packed,
    __half scale_h,
    int32_t lane,
    int32_t row_id,
    __half* __restrict__ dst_row) {
  constexpr uint32_t kHi03 = 0x3b393630u;
  constexpr uint32_t kHi47 = 0x41403e3du;
  constexpr uint32_t kLo03 = 0x8a41361cu;
  constexpr uint32_t kLo47 = 0x77237907u;

  uint4 out_v;
  __half2* h2 = reinterpret_cast<__half2*>(&out_v);
  const __half2 sc2 = __half2half2(scale_h);

  const uint32_t idx03 = packed & 0x7777u;
  const uint32_t hi03 = __byte_perm(kHi03, kHi47, idx03);
  const uint32_t lo03 = __byte_perm(kLo03, kLo47, idx03);
  const uint32_t p1 = packed >> 16;
  const uint32_t idx47 = p1 & 0x7777u;
  const uint32_t hi47 = __byte_perm(kHi03, kHi47, idx47);
  const uint32_t lo47 = __byte_perm(kLo03, kLo47, idx47);

  const uint32_t u01 =
      __byte_perm(lo03, hi03, 0x5140u) | (((packed & 0x0088u) * 0x01001000u) & 0x80008000u);
  const uint32_t u23 =
      __byte_perm(lo03, hi03, 0x7362u) | (((packed & 0x8800u) * 0x00010010u) & 0x80008000u);
  const uint32_t u45 =
      __byte_perm(lo47, hi47, 0x5140u) | (((p1 & 0x0088u) * 0x01001000u) & 0x80008000u);
  const uint32_t u67 =
      __byte_perm(lo47, hi47, 0x7362u) | (((p1 & 0x8800u) * 0x00010010u) & 0x80008000u);

  h2[0] = __hmul2(*reinterpret_cast<const __half2*>(&u01), sc2);
  h2[1] = __hmul2(*reinterpret_cast<const __half2*>(&u23), sc2);
  h2[2] = __hmul2(*reinterpret_cast<const __half2*>(&u45), sc2);
  h2[3] = __hmul2(*reinterpret_cast<const __half2*>(&u67), sc2);
  *reinterpret_cast<uint4*>(dst_row + (lane ^ (row_id & 7)) * 8) = out_v;
}

// 3-bit Lloyd-Max N(0, 1) exact FP16 centroids:
//   mag 0..3: 0.245117 (0x33d8), 0.755859 (0x3a0c), 1.343750 (0x3d60), 2.152344 (0x404e)
__host__ __device__ __forceinline__ float lm3_to_f32(uint8_t mag, uint8_t sgn) {
  static constexpr float kLut[4] = {
      0.24511719f, 0.75585938f, 1.34375000f, 2.15234375f,
  };
  const float v = kLut[mag & 3u];
  return (sgn & 1u) ? -v : v;
}

__device__ __forceinline__ void f32_to_lm3(float x, uint8_t& mag_out, uint8_t& sgn_out,
                                           float& centroid_out) {
  sgn_out = (x < 0.0f) ? 1u : 0u;
  const float ax = fabsf(x);
  float c;
  if (ax < 1.04980469f) {
    if (ax < 0.50048828f) { mag_out = 0u; c = 0.24511719f; }
    else                  { mag_out = 1u; c = 0.75585938f; }
  } else {
    if (ax < 1.74804688f) { mag_out = 2u; c = 1.34375000f; }
    else                  { mag_out = 3u; c = 2.15234375f; }
  }
  centroid_out = sgn_out ? -c : c;
}

// 3-bit bit-plane layout per token (96 bytes):
//   [0..63]  32 x uint16_t: lane's 8 x 2-bit magnitude indices (bits [2*j+1 : 2*j])
//   [64..95] 32 x uint8_t:  lane's 8 x 1-bit sign bits (bit j)
// Single prmt.b32 per __half2 pair (4 prmt + 4 hmul2 for 8 dims)!
__device__ __forceinline__ void qsa_dequant_lm3_to_f16_swizzled(
    uint32_t mag16,
    uint32_t sgn8,
    __half scale_h,
    int32_t lane,
    int32_t row_id,
    __half* __restrict__ dst_row) {
  constexpr uint32_t kHi = 0x403d3a33u;
  constexpr uint32_t kLo = 0x4e600cd8u;

  uint4 out_v;
  __half2* h2 = reinterpret_cast<__half2*>(&out_v);
  const __half2 sc2 = __half2half2(scale_h);

  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t mp = (mag16 >> (4 * p)) & 0xFu;
    const uint32_t sp = (sgn8 >> (2 * p)) & 0x3u;
    const uint32_t sel = ((mp & 0x3u) * 0x11u) | ((mp & 0xCu) * 0x440u) | 0x4040u;
    const uint32_t u = __byte_perm(kLo, kHi, sel) | ((sp * 0x40008000u) & 0x80008000u);
    h2[p] = __hmul2(*reinterpret_cast<const __half2*>(&u), sc2);
  }
  *reinterpret_cast<uint4*>(dst_row + (lane ^ (row_id & 7)) * 8) = out_v;
}

}  // namespace ait::kernels::qsa
