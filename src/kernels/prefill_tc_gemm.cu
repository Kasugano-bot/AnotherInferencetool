#include "prefill_tc_gemm.cuh"

#include "ait/kernels.h"
#include "cuda_helpers.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ait::kernels::internal {

using namespace ait::kernels::detail;

namespace {

// ===========================================================================
// 1. Ampere sm_86 PTX Helpers (lop3 W4 dequant + mma.m16n8k16 + cp.async)
// ===========================================================================
__device__ __forceinline__ uint32_t pf_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t res;
  asm volatile("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
  return res;
}

__device__ __forceinline__ __half2 pf_dequant_u4x2_to_f16x2(uint32_t q_shifted, __half2 scale2) {
  constexpr uint32_t kMask = 0x000f000fu;
  constexpr uint32_t kFp16Exp1024 = 0x64006400u;
  constexpr uint32_t kFp16Bias1032 = 0x64086408u;
  uint32_t h_raw = pf_lop3_and_or(q_shifted, kMask, kFp16Exp1024);
  __half2 h2 = *reinterpret_cast<const __half2*>(&h_raw);
  __half2 bias2 = *reinterpret_cast<const __half2*>(&kFp16Bias1032);
  return __hmul2(__hsub2(h2, bias2), scale2);
}

__device__ __forceinline__ uint32_t pf_f16x2_to_bf16x2_u32(__half2 h2) {
  float2 f2 = __half22float2(h2);
  __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void pf_load_marlin_scales_8(
    const void* __restrict__ scales_row,
    DType scale_dtype,
    int32_t tn,
    int32_t col,
    __half (&s_out)[8]) {
  const int32_t base = tn * 64 + col * 8;
  if (scale_dtype == DType::FP16) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(scales_row) + base));
    *reinterpret_cast<uint4*>(s_out) = v;
  } else if (scale_dtype == DType::BF16) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(
        reinterpret_cast<const __nv_bfloat16*>(scales_row) + base));
    const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_out[i] = __float2half(__bfloat162float(bv[i]));
  } else {
    const float* fv = reinterpret_cast<const float*>(scales_row) + base;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_out[i] = __float2half(__ldg(&fv[i]));
  }
}

__device__ __forceinline__ void pf_mma_m16n8k16_bf16_f32(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void pf_mma_m16n8k16_f16_f16(
    uint32_t (&d)[2],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, "
      "{%2, %3, %4, %5}, "
      "{%6, %7}, "
      "{%0, %1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void pf_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int32_t src_bytes) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void pf_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int kWaitN>
__device__ __forceinline__ void pf_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kWaitN));
}

// ===========================================================================
// 2. Vectorized uint4 W8 (INT8 / FP8-E4M3) -> FP16 / BF16 Dequantization
//    Zero integer division/mod, 128-bit coalesced reads & 256-bit stores!
//    kThreadsPerRow = 32 (8 rows/CTA) when K >= 512, or 16 (16 rows/CTA) when K < 512.
// ===========================================================================
template <bool kIsFp8, bool kOutFp16, int kThreadsPerRow>
__global__ void dequant_w8_vec16_kernel(
    const uint8_t* __restrict__ W,
    const void* __restrict__ scales,
    DType scale_dtype,
    void* __restrict__ out,
    int32_t n_start,
    int32_t n_count,
    int32_t K,
    int32_t group_size) {
  __shared__ float s_fp8_lut[kIsFp8 ? 256 : 1];
  if constexpr (kIsFp8) {
    s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();
  }

  constexpr int kRowsPerCta = 256 / kThreadsPerRow;
  const int32_t row_in_cta = threadIdx.x / kThreadsPerRow;
  const int32_t lane = threadIdx.x % kThreadsPerRow;
  const int32_t ln = blockIdx.x * kRowsPerCta + row_in_cta;
  if (ln >= n_count) return;

  const int32_t gn = n_start + ln;
  const int32_t vec16_k = K >> 4;
  const bool per_ch = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_ch ? 1 : (K / group_size);
  const float ch_scale = per_ch ? load_scale_f32(scales, gn, scale_dtype) : 1.0f;

  const uint4* w_vec = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(gn) * K);
  uint4* out_vec = reinterpret_cast<uint4*>(
      reinterpret_cast<uint16_t*>(out) + static_cast<int64_t>(ln) * K);

  for (int32_t vk = lane; vk < vec16_k; vk += kThreadsPerRow) {
    const float s = per_ch
                        ? ch_scale
                        : load_scale_f32(
                              scales,
                              static_cast<int64_t>(gn) * num_groups + ((vk << 4) / group_size),
                              scale_dtype);
    const uint4 wv = __ldg(&w_vec[vk]);
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);

    uint4 o0, o1;
    if constexpr (kOutFp16) {
      __half2* h0 = reinterpret_cast<__half2*>(&o0);
      __half2* h1 = reinterpret_cast<__half2*>(&o1);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float a0 = (kIsFp8 ? s_fp8_lut[wb[2 * p]] : static_cast<float>(static_cast<int8_t>(wb[2 * p]))) * s;
        float a1 = (kIsFp8 ? s_fp8_lut[wb[2 * p + 1]] : static_cast<float>(static_cast<int8_t>(wb[2 * p + 1]))) * s;
        float b0 = (kIsFp8 ? s_fp8_lut[wb[8 + 2 * p]] : static_cast<float>(static_cast<int8_t>(wb[8 + 2 * p]))) * s;
        float b1 = (kIsFp8 ? s_fp8_lut[wb[8 + 2 * p + 1]] : static_cast<float>(static_cast<int8_t>(wb[8 + 2 * p + 1]))) * s;
        h0[p] = __floats2half2_rn(a0, a1);
        h1[p] = __floats2half2_rn(b0, b1);
      }
    } else {
      __nv_bfloat162* b0p = reinterpret_cast<__nv_bfloat162*>(&o0);
      __nv_bfloat162* b1p = reinterpret_cast<__nv_bfloat162*>(&o1);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float a0 = (kIsFp8 ? s_fp8_lut[wb[2 * p]] : static_cast<float>(static_cast<int8_t>(wb[2 * p]))) * s;
        float a1 = (kIsFp8 ? s_fp8_lut[wb[2 * p + 1]] : static_cast<float>(static_cast<int8_t>(wb[2 * p + 1]))) * s;
        float b0 = (kIsFp8 ? s_fp8_lut[wb[8 + 2 * p]] : static_cast<float>(static_cast<int8_t>(wb[8 + 2 * p]))) * s;
        float b1 = (kIsFp8 ? s_fp8_lut[wb[8 + 2 * p + 1]] : static_cast<float>(static_cast<int8_t>(wb[8 + 2 * p + 1]))) * s;
        b0p[p] = __floats2bfloat162_rn(a0, a1);
        b1p[p] = __floats2bfloat162_rn(b0, b1);
      }
    }
    out_vec[2 * vk] = o0;
    out_vec[2 * vk + 1] = o1;
  }
}

template <bool kIsFp8, bool kOutFp16>
__global__ void dequant_w8_scalar_fallback_kernel(
    const uint8_t* __restrict__ W,
    const void* __restrict__ scales,
    DType scale_dtype,
    void* __restrict__ out,
    int32_t n_start,
    int32_t n_count,
    int32_t K,
    int32_t group_size) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(n_count) * K;
  if (idx >= total) return;
  const int32_t ln = static_cast<int32_t>(idx / K);
  const int32_t k = static_cast<int32_t>(idx % K);
  const int32_t gn = n_start + ln;
  const bool per_ch = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_ch ? 1 : (K / group_size);
  const float s = per_ch
                      ? load_scale_f32(scales, gn, scale_dtype)
                      : load_scale_f32(scales, static_cast<int64_t>(gn) * num_groups + (k / group_size),
                                       scale_dtype);
  const uint8_t raw = W[static_cast<int64_t>(gn) * K + k];
  const float wv = kIsFp8 ? fp8_e4m3_u8_to_f32(raw) : static_cast<float>(static_cast<int8_t>(raw));
  const float val = wv * s;
  if constexpr (kOutFp16) {
    reinterpret_cast<__half*>(out)[idx] = f32_to_f16(val);
  } else {
    reinterpret_cast<__nv_bfloat16*>(out)[idx] = f32_to_bf16(val);
  }
}

// ===========================================================================
// 3. Vectorized Marlin W4A16 -> Row-Major [n_count, K] FP16 / BF16 Dequant
//    1 CTA (128 threads = 4 warps) processes 64 N-cols x 64 K-cols via 9 KiB SMEM:
//    100% coalesced 128-bit reads from Marlin qweight + 128-byte coalesced stores!
// ===========================================================================
template <bool kOutFp16>
__global__ void dequant_marlin_w4_64x64_kernel(
    const uint32_t* __restrict__ B_qweight,  // [K/16, N*2]
    const void* __restrict__ B_scales,       // [K/g, N] (Marlin-permuted)
    DType scale_dtype,
    void* __restrict__ out,                  // [n_count, K] row-major
    int32_t n_start,                         // multiple of 64
    int32_t N,                               // full N (multiple of 64)
    int32_t K,                               // multiple of 16
    int32_t group_size) {
  const int32_t tn_local = blockIdx.x;
  const int32_t tn = (n_start >> 6) + tn_local;
  const int32_t tk0 = blockIdx.y * 4;
  const int32_t num_k_tiles = K >> 4;
  const int32_t kt_cnt = min(4, num_k_tiles - tk0);

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = lane >> 2;  // 0..7
  const int32_t t = lane & 3;     // 0..3

  // 64 rows (N) x 64 cols (K) padded by +8 to guarantee 16B alignment & zero bank conflicts
  __shared__ __align__(16) uint16_t sW[64][72];

  if (wid < kt_cnt) {
    const int32_t tk = tk0 + wid;
    const int32_t g = tk / (group_size >> 4);
    const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;
    const uint8_t* s_row = reinterpret_cast<const uint8_t*>(B_scales) +
                           static_cast<int64_t>(g) * N * s_elem_bytes;
    __half s_reg[8];
    pf_load_marlin_scales_8(s_row, scale_dtype, tn, col, s_reg);

    const uint4 qw = __ldg(reinterpret_cast<const uint4*>(
        B_qweight + static_cast<int64_t>(tk) * (N * 2) + tn * 128 + lane * 4));
    const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
    const int32_t k_base = wid * 16;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = words[j];
      const int32_t c0 = 16 * j + col;
      const int32_t c1 = c0 + 8;
      const __half2 sc0 = __half2half2(s_reg[2 * j]);
      const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);

      const __half2 h00 = pf_dequant_u4x2_to_f16x2(w, sc0);
      const __half2 h01 = pf_dequant_u4x2_to_f16x2(w >> 4, sc0);
      const __half2 h10 = pf_dequant_u4x2_to_f16x2(w >> 8, sc1);
      const __half2 h11 = pf_dequant_u4x2_to_f16x2(w >> 12, sc1);

      if constexpr (kOutFp16) {
        *reinterpret_cast<uint32_t*>(&sW[c0][k_base + 2 * t])     = *reinterpret_cast<const uint32_t*>(&h00);
        *reinterpret_cast<uint32_t*>(&sW[c0][k_base + 2 * t + 8]) = *reinterpret_cast<const uint32_t*>(&h01);
        *reinterpret_cast<uint32_t*>(&sW[c1][k_base + 2 * t])     = *reinterpret_cast<const uint32_t*>(&h10);
        *reinterpret_cast<uint32_t*>(&sW[c1][k_base + 2 * t + 8]) = *reinterpret_cast<const uint32_t*>(&h11);
      } else {
        *reinterpret_cast<uint32_t*>(&sW[c0][k_base + 2 * t])     = pf_f16x2_to_bf16x2_u32(h00);
        *reinterpret_cast<uint32_t*>(&sW[c0][k_base + 2 * t + 8]) = pf_f16x2_to_bf16x2_u32(h01);
        *reinterpret_cast<uint32_t*>(&sW[c1][k_base + 2 * t])     = pf_f16x2_to_bf16x2_u32(h10);
        *reinterpret_cast<uint32_t*>(&sW[c1][k_base + 2 * t + 8]) = pf_f16x2_to_bf16x2_u32(h11);
      }
    }
  }
  __syncthreads();

  uint16_t* dst = reinterpret_cast<uint16_t*>(out);
  const int32_t k_global0 = tk0 * 16;
  const int32_t n_local0 = tn_local * 64;
  const int32_t vec8_cols = kt_cnt * 2;  // 8 uint4s/row when kt_cnt == 4 (128B full cache line!)
  const int32_t total_vec8 = 64 * vec8_cols;

  for (int32_t idx = threadIdx.x; idx < total_vec8; idx += blockDim.x) {
    const int32_t r = idx / vec8_cols;
    const int32_t c8 = (idx % vec8_cols) << 3;
    *reinterpret_cast<uint4*>(dst + static_cast<int64_t>(n_local0 + r) * K + k_global0 + c8) =
        *reinterpret_cast<const uint4*>(&sW[r][c8]);
  }
}

// ===========================================================================
// 4. Vectorized Power-of-2 Row-Scaled BF16 -> FP16 Activation Prep & Epilogue
//    Guarantees max|A_fp16[m, :]| in [2.0, 4.0) with ZERO mantissa scaling error
//    so CUBLAS_COMPUTE_16F (102 TFLOPS Dual 3060!) NEVER overflows or underflows!
// ===========================================================================
__global__ void convert_bf16_to_fp16_rowscaled_kernel(
    const __nv_bfloat16* __restrict__ A,
    __half* __restrict__ A_fp16,
    float* __restrict__ row_scales,
    int32_t M,
    int32_t K) {
  const int32_t m = blockIdx.x;
  if (m >= M) return;

  const __nv_bfloat16* a_row = A + static_cast<int64_t>(m) * K;
  __half* out_row = A_fp16 + static_cast<int64_t>(m) * K;

  float lmax = 0.0f;
  if ((K & 7) == 0) {
    const int32_t vec8 = K >> 3;
    const uint4* av = reinterpret_cast<const uint4*>(a_row);
    for (int32_t i = threadIdx.x; i < vec8; i += blockDim.x) {
      uint4 v = av[i];
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f = __bfloat1622float2(b2[p]);
        lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    }
  } else {
    for (int32_t k = threadIdx.x; k < K; k += blockDim.x) {
      lmax = fmaxf(lmax, fabsf(bf16_to_f32(a_row[k])));
    }
  }
  const float rmax = block_reduce_max<256>(lmax);

  // Exact power-of-2 scale: keeps max(|A_scaled|) in [2.0, 4.0) with 0 mantissa rounding!
  float scale = 1.0f;
  float inv_scale = 1.0f;
  if (rmax > 1e-12f && isfinite(rmax)) {
    const int exp2 = ilogbf(rmax) - 1;
    scale = ldexpf(1.0f, exp2);
    inv_scale = ldexpf(1.0f, -exp2);
  }
  if (threadIdx.x == 0) row_scales[m] = scale;

  if ((K & 7) == 0) {
    const int32_t vec8 = K >> 3;
    const uint4* av = reinterpret_cast<const uint4*>(a_row);
    uint4* ov = reinterpret_cast<uint4*>(out_row);
    for (int32_t i = threadIdx.x; i < vec8; i += blockDim.x) {
      uint4 v = av[i];
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
      uint4 o;
      __half2* h2 = reinterpret_cast<__half2*>(&o);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f = __bfloat1622float2(b2[p]);
        h2[p] = __floats2half2_rn(f.x * inv_scale, f.y * inv_scale);
      }
      ov[i] = o;
    }
  } else {
    for (int32_t k = threadIdx.x; k < K; k += blockDim.x) {
      out_row[k] = __float2half(bf16_to_f32(a_row[k]) * inv_scale);
    }
  }
}

__global__ void epilogue_fp16_to_bf16_rowscale_bias_kernel(
    const __half* __restrict__ C_fp16,
    const float* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C_bf16,
    int32_t M,
    int32_t N,
    int32_t n_start,
    int32_t n_strip) {
  if ((n_strip & 7) == 0 && (N & 7) == 0 && (n_start & 7) == 0) {
    const int32_t vec8_s = n_strip >> 3;
    const int32_t vec8_n = N >> 3;
    const int32_t vec8_off = n_start >> 3;
    const int64_t total_vec = static_cast<int64_t>(M) * vec8_s;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    const int32_t m = static_cast<int32_t>(idx / vec8_s);
    const int32_t vln = static_cast<int32_t>(idx % vec8_s);
    const float sc = __ldg(&row_scales[m]);

    const uint4 iv = reinterpret_cast<const uint4*>(C_fp16)[idx];
    const __half2* h2 = reinterpret_cast<const __half2*>(&iv);
    uint4 ov;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    if (bias != nullptr) {
      const uint4 bv = reinterpret_cast<const uint4*>(bias)[vec8_off + vln];
      const __nv_bfloat162* bias2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f = __half22float2(h2[p]);
        float2 fb = __bfloat1622float2(bias2[p]);
        b2[p] = __floats2bfloat162_rn(f.x * sc + fb.x, f.y * sc + fb.y);
      }
    } else {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f = __half22float2(h2[p]);
        b2[p] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
      }
    }
    reinterpret_cast<uint4*>(C_bf16)[static_cast<int64_t>(m) * vec8_n + vec8_off + vln] = ov;
    return;
  }

  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(M) * n_strip;
  if (idx >= total) return;
  const int32_t m = static_cast<int32_t>(idx / n_strip);
  const int32_t ln = static_cast<int32_t>(idx % n_strip);
  const int32_t gn = n_start + ln;
  float v = __half2float(C_fp16[idx]) * __ldg(&row_scales[m]);
  if (bias != nullptr) v += bf16_to_f32(bias[gn]);
  C_bf16[static_cast<int64_t>(m) * N + gn] = f32_to_bf16(v);
}

__global__ void pf_add_bias_vec8_kernel(
    __nv_bfloat16* __restrict__ C,
    const __nv_bfloat16* __restrict__ bias,
    int32_t M,
    int32_t N) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(M) * N;
  if (idx >= total) return;
  const int32_t n = static_cast<int32_t>(idx % N);
  C[idx] = f32_to_bf16(bf16_to_f32(C[idx]) + bf16_to_f32(bias[n]));
}

// Helper to dispatch W8 / MarlinW4 weight strip dequantization into [n_count, K]
template <bool kOutFp16>
Status launch_dequant_weight_strip(const QuantLinearDesc& weight,
                                   void* w_strip,
                                   int32_t n_start,
                                   int32_t n_count,
                                   cudaStream_t stream) {
  const int32_t K = weight.in_features;
  const int32_t N = weight.out_features;
  if (weight.scheme == QuantScheme::MarlinW4A16_G64 ||
      weight.scheme == QuantScheme::MarlinW4A16_G128) {
    const int32_t gsize = (weight.group_size > 0)
                              ? weight.group_size
                              : ((weight.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
    dim3 grid(n_count / 64, ((K / 16) + 3) / 4);
    dequant_marlin_w4_64x64_kernel<kOutFp16><<<grid, 128, 0, stream>>>(
        weight.qweight.as<uint32_t>(), weight.scales.data, weight.scales.dtype,
        w_strip, n_start, N, K, gsize);
    return cuda_status(cudaGetLastError(), "dequant_marlin_w4_64x64_kernel");
  }

  const bool is_fp8 = (weight.qweight.dtype == DType::FP8_E4M3);
  const int32_t gsize = (weight.scheme == QuantScheme::W8A16_PerChannel) ? -1 : weight.group_size;
  const bool per_ch = (gsize <= 0 || gsize >= K);
  const bool aligned16 = ((K & 15) == 0) && (per_ch || (gsize & 15) == 0);

  if (aligned16) {
    if (K >= 512) {
      const int blocks = (n_count + 7) / 8;
      if (is_fp8) {
        dequant_w8_vec16_kernel<true, kOutFp16, 32><<<blocks, 256, 0, stream>>>(
            weight.qweight.as<uint8_t>(), weight.scales.data, weight.scales.dtype,
            w_strip, n_start, n_count, K, gsize);
      } else {
        dequant_w8_vec16_kernel<false, kOutFp16, 32><<<blocks, 256, 0, stream>>>(
            weight.qweight.as<uint8_t>(), weight.scales.data, weight.scales.dtype,
            w_strip, n_start, n_count, K, gsize);
      }
    } else {
      const int blocks = (n_count + 15) / 16;
      if (is_fp8) {
        dequant_w8_vec16_kernel<true, kOutFp16, 16><<<blocks, 256, 0, stream>>>(
            weight.qweight.as<uint8_t>(), weight.scales.data, weight.scales.dtype,
            w_strip, n_start, n_count, K, gsize);
      } else {
        dequant_w8_vec16_kernel<false, kOutFp16, 16><<<blocks, 256, 0, stream>>>(
            weight.qweight.as<uint8_t>(), weight.scales.data, weight.scales.dtype,
            w_strip, n_start, n_count, K, gsize);
      }
    }
    return cuda_status(cudaGetLastError(), "dequant_w8_vec16_kernel");
  }

  const int64_t total = static_cast<int64_t>(n_count) * K;
  if (is_fp8) {
    dequant_w8_scalar_fallback_kernel<true, kOutFp16><<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        weight.qweight.as<uint8_t>(), weight.scales.data, weight.scales.dtype,
        w_strip, n_start, n_count, K, gsize);
  } else {
    dequant_w8_scalar_fallback_kernel<false, kOutFp16><<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        weight.qweight.as<uint8_t>(), weight.scales.data, weight.scales.dtype,
        w_strip, n_start, n_count, K, gsize);
  }
  return cuda_status(cudaGetLastError(), "dequant_w8_scalar_fallback_kernel");
}

// ===========================================================================
// 5. Fused Prefill HC-4 Kernels (Eliminates 15+ GB/chunk of redundant HBM traffic!)
//    5A. Fused GroupedRMSNorm_1p(8192, g=2048) + block_inject_weight[4, 8192] dot
//    5B. Vectorized scale * SiLU epilogue
//    5C. Fused Tensor Core W_up + sigmoid(up)*h_norm + stream-mean (ZERO HBM up[T, 8192]!)
// ===========================================================================
template <bool kOutFp32, bool kWeightFp32, bool kHNormFp16 = false>
__global__ void hc_prefill_norm_and_inject_fused_kernel(
    const __nv_bfloat16* __restrict__ hc_in,       // [T, 8192]
    const void* __restrict__ hc_norm_w,            // [8192]
    const __nv_bfloat16* __restrict__ inj_weight,  // optional [4, 8192]
    void* __restrict__ h_norm_out,                 // [T, 8192] (__half if kHNormFp16 else __nv_bfloat16)
    void* __restrict__ inj_out,                    // optional [T, 4]
    float eps,
    int32_t hc_count,
    int32_t H) {
  const int32_t t = blockIdx.x;
  const int32_t hc_dim = hc_count * H;  // 8192
  const int32_t wid = threadIdx.x >> 5; // 0..15
  const int32_t lane = threadIdx.x & 31;
  const int32_t s = wid >> 2;           // 0..3
  const int32_t sw = wid & 3;           // 0..3
  const int32_t stid = sw * 32 + lane;  // 0..127

  __shared__ __nv_bfloat16 s_hn[8192];
  __shared__ float s_wsum[4][4];

  const __nv_bfloat16* x_row = hc_in + static_cast<int64_t>(t) * hc_dim;
  uint16_t* out_row = reinterpret_cast<uint16_t*>(h_norm_out) + static_cast<int64_t>(t) * hc_dim;

  const int32_t vec_h = H >> 3;  // 256
  const uint4* xv = reinterpret_cast<const uint4*>(x_row + s * H);
  float sum_sq = 0.0f;
  for (int32_t i = stid; i < vec_h; i += 128) {
    uint4 v = xv[i];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 f = __bfloat1622float2(b2[p]);
      sum_sq += f.x * f.x + f.y * f.y;
    }
  }
  sum_sq = warp_reduce_sum(sum_sq);
  if (lane == 0) s_wsum[s][sw] = sum_sq;
  __syncthreads();

  const float total_sq = s_wsum[s][0] + s_wsum[s][1] + s_wsum[s][2] + s_wsum[s][3];
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(H) + eps);

  uint4* ov = reinterpret_cast<uint4*>(out_row + s * H);
  uint4* sv = reinterpret_cast<uint4*>(s_hn + s * H);
  const int32_t w_base = s * H;
  for (int32_t i = stid; i < vec_h; i += 128) {
    uint4 v = xv[i];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 res_bf, res_out;
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res_bf);
    __half2* h2 = reinterpret_cast<__half2*>(&res_out);
    const int32_t d0 = w_base + (i << 3);
    if constexpr (!kWeightFp32) {
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(
          reinterpret_cast<const __nv_bfloat16*>(hc_norm_w) + d0));
      const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(b2[p]);
        const float2 fw = __bfloat1622float2(wb2[p]);
        const float y0 = f.x * inv_rms * (1.0f + fw.x);
        const float y1 = f.y * inv_rms * (1.0f + fw.y);
        r2[p] = __floats2bfloat162_rn(y0, y1);
        if constexpr (kHNormFp16) h2[p] = __floats2half2_rn(y0, y1);
      }
    } else {
      const float4 wf0 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(hc_norm_w) + d0));
      const float4 wf1 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(hc_norm_w) + d0 + 4));
      const float ws[8] = {wf0.x, wf0.y, wf0.z, wf0.w, wf1.x, wf1.y, wf1.z, wf1.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(b2[p]);
        const float y0 = f.x * inv_rms * (1.0f + ws[2 * p]);
        const float y1 = f.y * inv_rms * (1.0f + ws[2 * p + 1]);
        r2[p] = __floats2bfloat162_rn(y0, y1);
        if constexpr (kHNormFp16) h2[p] = __floats2half2_rn(y0, y1);
      }
    }
    ov[i] = kHNormFp16 ? res_out : res_bf;
    sv[i] = res_bf;
  }
  __syncthreads();

  if (inj_weight != nullptr && inj_out != nullptr) {
    const int32_t vec_all = hc_dim >> 3;  // 1024
    const uint4* h_sv = reinterpret_cast<const uint4*>(s_hn);
    const uint4* w_sv = reinterpret_cast<const uint4*>(inj_weight + static_cast<int64_t>(s) * hc_dim);
    float dot = 0.0f;
    for (int32_t i = stid; i < vec_all; i += 128) {
      uint4 a = h_sv[i];
      uint4 b = __ldg(&w_sv[i]);
      const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 fa = __bfloat1622float2(a2[p]);
        float2 fb = __bfloat1622float2(b2[p]);
        dot += fa.x * fb.x + fa.y * fb.y;
      }
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) s_wsum[s][sw] = dot;
    __syncthreads();
    if (sw == 0 && lane == 0) {
      const float tot = s_wsum[s][0] + s_wsum[s][1] + s_wsum[s][2] + s_wsum[s][3];
      const float val = 2.0f * sigmoid_f32(tot / static_cast<float>(hc_count));
      const int64_t idx = static_cast<int64_t>(t) * hc_count + s;
      if constexpr (kOutFp32) {
        reinterpret_cast<float*>(inj_out)[idx] = val;
      } else {
        reinterpret_cast<__nv_bfloat16*>(inj_out)[idx] = f32_to_bf16(val);
      }
    }
  }
}

__global__ void hc_scale_silu_f16_vec8_kernel(
    __half* __restrict__ data,
    const __nv_bfloat16* __restrict__ bias,
    int32_t T,
    int32_t lowrank,
    float inv_hc_count) {
  const int64_t numel = static_cast<int64_t>(T) * lowrank;
  if (bias == nullptr && (numel & 7) == 0) {
    const int64_t total_vec = numel >> 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    uint4 v = reinterpret_cast<uint4*>(data)[idx];
    __half2* h2 = reinterpret_cast<__half2*>(&v);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 f = __half22float2(h2[p]);
      h2[p] = __floats2half2_rn(silu_f32(f.x * inv_hc_count), silu_f32(f.y * inv_hc_count));
    }
    reinterpret_cast<uint4*>(data)[idx] = v;
    return;
  }
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  float v = __half2float(data[idx]);
  if (bias != nullptr) v += bf16_to_f32(bias[idx % lowrank]);
  data[idx] = __float2half(silu_f32(v * inv_hc_count));
}

// 102-TFLOPS FP16 Tensor Core Fused HC-4 Up + Sigmoid(up)*h_norm + FP32 Stream Mean!
//   - mma.m16n8k16.f16.f16 cuts acc regs in HALF (16 vs 32 -> ~75 regs, 2x Tensor Core throughput!)
//   - Accumulates stream mean in FULL FP32!
__global__ void __launch_bounds__(128, 4) hc_up_mix_reduce_tc_f16_kernel(
    const __half* __restrict__ down_f16,          // [T, K] (K=256)
    const __half* __restrict__ W_up_f16,          // [hc_count*H, K] row-major FP16
    const __half* __restrict__ h_norm_f16,        // [T, hc_count*H] FP16
    __nv_bfloat16* __restrict__ blk_out,          // [T, H] BF16
    int32_t T,
    int32_t hc_count,
    int32_t H,
    int32_t K) {
  constexpr int kBM = 64;
  constexpr int kBN = 64;
  constexpr int kBK = 32;

  const int32_t bn = blockIdx.x;
  const int32_t bm = blockIdx.y;
  const int32_t m_base = bm * kBM;
  const int32_t n_base = bn * kBN;

  const int32_t wid = threadIdx.x >> 5;
  const int32_t wm = wid >> 1;
  const int32_t wn = wid & 1;
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  __shared__ __align__(16) uint16_t sA[2][kBM][kBK + 8];
  __shared__ __align__(16) uint16_t sB[2][kBN][kBK + 8];

  const int32_t num_stages = K / kBK;
  const int32_t hc_dim = hc_count * H;

  float mix_acc[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; ++mr) {
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      mix_acc[mr][nb][0] = 0.0f; mix_acc[mr][nb][1] = 0.0f;
      mix_acc[mr][nb][2] = 0.0f; mix_acc[mr][nb][3] = 0.0f;
    }
  }

  for (int32_t s = 0; s < hc_count; ++s) {
    const __half* w_stream = W_up_f16 + static_cast<int64_t>(s * H + n_base) * K;

    auto issue_stage = [&](int32_t stage, int32_t buf) {
      const int32_t k0 = stage * kBK;
      #pragma unroll
      for (int iter = 0; iter < 2; ++iter) {
        const int32_t idx = threadIdx.x + iter * 128;
        const int32_t r = idx >> 2;
        const int32_t c8 = (idx & 3) << 3;
        const int32_t gm = m_base + r;
        const bool valid_a = (gm < T);
        const void* a_ptr = valid_a ? static_cast<const void*>(down_f16 + static_cast<int64_t>(gm) * K + k0 + c8)
                                    : static_cast<const void*>(down_f16);
        pf_cp_async_cg_16(&sA[buf][r][c8], a_ptr, valid_a ? 16 : 0);
        pf_cp_async_cg_16(&sB[buf][r][c8], w_stream + static_cast<int64_t>(r) * K + k0 + c8, 16);
      }
      pf_cp_async_commit();
    };

    uint32_t up_acc[2][4][2];
    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        up_acc[mr][nb][0] = 0u;
        up_acc[mr][nb][1] = 0u;
      }
    }

    if (num_stages > 0) issue_stage(0, 0);

    for (int32_t stage = 0; stage < num_stages; ++stage) {
      const int32_t cur = stage & 1;
      const int32_t nxt = cur ^ 1;
      if (stage + 1 < num_stages) {
        issue_stage(stage + 1, nxt);
        pf_cp_async_wait<1>();
      } else {
        pf_cp_async_wait<0>();
      }
      __syncthreads();

      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int32_t k_off = kt * 16;
        uint32_t frag_a[2][4];
        #pragma unroll
        for (int mr = 0; mr < 2; ++mr) {
          const int32_t r0 = wm * 32 + mr * 16 + group_id;
          const int32_t r1 = r0 + 8;
          frag_a[mr][0] = *reinterpret_cast<const uint32_t*>(&sA[cur][r0][k_off + 2 * t]);
          frag_a[mr][1] = *reinterpret_cast<const uint32_t*>(&sA[cur][r1][k_off + 2 * t]);
          frag_a[mr][2] = *reinterpret_cast<const uint32_t*>(&sA[cur][r0][k_off + 2 * t + 8]);
          frag_a[mr][3] = *reinterpret_cast<const uint32_t*>(&sA[cur][r1][k_off + 2 * t + 8]);
        }
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const int32_t b_row = wn * 32 + nb * 8 + group_id;
          uint32_t frag_b[2];
          frag_b[0] = *reinterpret_cast<const uint32_t*>(&sB[cur][b_row][k_off + 2 * t]);
          frag_b[1] = *reinterpret_cast<const uint32_t*>(&sB[cur][b_row][k_off + 2 * t + 8]);
          pf_mma_m16n8k16_f16_f16(up_acc[0][nb], frag_a[0], frag_b);
          pf_mma_m16n8k16_f16_f16(up_acc[1][nb], frag_a[1], frag_b);
        }
      }
      __syncthreads();
    }

    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
      const int32_t gm0 = m_base + wm * 32 + mr * 16 + group_id;
      const int32_t gm1 = gm0 + 8;
      const __half* hn0 = (gm0 < T) ? (h_norm_f16 + static_cast<int64_t>(gm0) * hc_dim + s * H) : nullptr;
      const __half* hn1 = (gm1 < T) ? (h_norm_f16 + static_cast<int64_t>(gm1) * hc_dim + s * H) : nullptr;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int32_t gd0 = n_base + wn * 32 + nb * 8 + 2 * t;
        if (hn0 != nullptr) {
          const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(hn0 + gd0));
          const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&up_acc[mr][nb][0]));
          mix_acc[mr][nb][0] += sigmoid_f32(u0.x) * h0.x;
          mix_acc[mr][nb][1] += sigmoid_f32(u0.y) * h0.y;
        }
        if (hn1 != nullptr) {
          const float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(hn1 + gd0));
          const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&up_acc[mr][nb][1]));
          mix_acc[mr][nb][2] += sigmoid_f32(u1.x) * h1.x;
          mix_acc[mr][nb][3] += sigmoid_f32(u1.y) * h1.y;
        }
      }
    }
  }

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  #pragma unroll
  for (int mr = 0; mr < 2; ++mr) {
    const int32_t gm0 = m_base + wm * 32 + mr * 16 + group_id;
    const int32_t gm1 = gm0 + 8;
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int32_t gd0 = n_base + wn * 32 + nb * 8 + 2 * t;
      if (gm0 < T) {
        *reinterpret_cast<__nv_bfloat162*>(blk_out + static_cast<int64_t>(gm0) * H + gd0) =
            __floats2bfloat162_rn(mix_acc[mr][nb][0] * inv_hc, mix_acc[mr][nb][1] * inv_hc);
      }
      if (gm1 < T) {
        *reinterpret_cast<__nv_bfloat162*>(blk_out + static_cast<int64_t>(gm1) * H + gd0) =
            __floats2bfloat162_rn(mix_acc[mr][nb][2] * inv_hc, mix_acc[mr][nb][3] * inv_hc);
      }
    }
  }
}

__global__ void hc_scale_silu_vec8_kernel(
    __nv_bfloat16* __restrict__ data,
    int64_t numel,
    float inv_hc_count) {
  if ((numel & 7) == 0) {
    const int64_t total_vec = numel >> 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    uint4 v = reinterpret_cast<uint4*>(data)[idx];
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 f = __bfloat1622float2(b2[p]);
      b2[p] = __floats2bfloat162_rn(silu_f32(f.x * inv_hc_count), silu_f32(f.y * inv_hc_count));
    }
    reinterpret_cast<uint4*>(data)[idx] = v;
    return;
  }
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  data[idx] = f32_to_bf16(silu_f32(bf16_to_f32(data[idx]) * inv_hc_count));
}

// Fused Tensor Core HC-4 Up Projection + Sigmoid(up)*h_norm + Stream Mean!
//   - Computes: out[t, d] = (1/hc_count) * sum_{s=0..3} sigmoid(bf16(down[t, :] @ W_up[s*H+d, :]^T)) * h_norm[t, s*H+d]
//   - ZERO HBM up[T, 8192] buffer allocated or written/read (saves 32 MiB workspace & 64 MB/call HBM!)
//   - BM=64, BN=64, BK=32 (2x2 warps = 128 threads), 2-stage cp.async pipeline, exact FP32 mma.m16n8k16!
__global__ void __launch_bounds__(128, 3) hc_up_mix_reduce_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ down_bf16,  // [T, K] (K=256, K%32==0)
    const __nv_bfloat16* __restrict__ W_up_bf16,  // [hc_count*H, K] row-major BF16
    const __nv_bfloat16* __restrict__ h_norm,     // [T, hc_count*H]
    __nv_bfloat16* __restrict__ blk_out,          // [T, H]
    int32_t T,
    int32_t hc_count,
    int32_t H,
    int32_t K) {
  constexpr int kBM = 64;
  constexpr int kBN = 64;
  constexpr int kBK = 32;

  const int32_t bn = blockIdx.x;
  const int32_t bm = blockIdx.y;
  const int32_t m_base = bm * kBM;
  const int32_t n_base = bn * kBN;

  const int32_t wid = threadIdx.x >> 5;
  const int32_t wm = wid >> 1;   // 0..1 -> rows [wm*32 .. wm*32+31]
  const int32_t wn = wid & 1;    // 0..1 -> cols [wn*32 .. wn*32+31]
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  // Double-buffered SMEM: sA[2][64][40] (10 KiB) + sB[2][64][40] (10 KiB) = 20.5 KiB/CTA!
  __shared__ __align__(16) uint16_t sA[2][kBM][kBK + 8];
  __shared__ __align__(16) uint16_t sB[2][kBN][kBK + 8];

  const int32_t num_stages = K / kBK;
  const int32_t hc_dim = hc_count * H;

  float mix_acc[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; ++mr) {
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      mix_acc[mr][nb][0] = 0.0f;
      mix_acc[mr][nb][1] = 0.0f;
      mix_acc[mr][nb][2] = 0.0f;
      mix_acc[mr][nb][3] = 0.0f;
    }
  }

  for (int32_t s = 0; s < hc_count; ++s) {
    const __nv_bfloat16* w_stream = W_up_bf16 + static_cast<int64_t>(s * H + n_base) * K;

    auto issue_stage = [&](int32_t stage, int32_t buf) {
      const int32_t k0 = stage * kBK;
      #pragma unroll
      for (int iter = 0; iter < 2; ++iter) {
        const int32_t idx = threadIdx.x + iter * 128;
        const int32_t r = idx >> 2;         // 0..63
        const int32_t c8 = (idx & 3) << 3;  // 0, 8, 16, 24
        const int32_t gm = m_base + r;
        const bool valid_a = (gm < T);
        const void* a_ptr = valid_a ? static_cast<const void*>(down_bf16 + static_cast<int64_t>(gm) * K + k0 + c8)
                                    : static_cast<const void*>(down_bf16);
        pf_cp_async_cg_16(&sA[buf][r][c8], a_ptr, valid_a ? 16 : 0);

        const void* b_ptr = static_cast<const void*>(w_stream + static_cast<int64_t>(r) * K + k0 + c8);
        pf_cp_async_cg_16(&sB[buf][r][c8], b_ptr, 16);
      }
      pf_cp_async_commit();
    };

    float up_acc[2][4][4];
    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        up_acc[mr][nb][0] = 0.0f;
        up_acc[mr][nb][1] = 0.0f;
        up_acc[mr][nb][2] = 0.0f;
        up_acc[mr][nb][3] = 0.0f;
      }
    }

    if (num_stages > 0) issue_stage(0, 0);

    for (int32_t stage = 0; stage < num_stages; ++stage) {
      const int32_t cur = stage & 1;
      const int32_t nxt = cur ^ 1;
      if (stage + 1 < num_stages) {
        issue_stage(stage + 1, nxt);
        pf_cp_async_wait<1>();
      } else {
        pf_cp_async_wait<0>();
      }
      __syncthreads();

      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int32_t k_off = kt * 16;
        uint32_t frag_a[2][4];
        #pragma unroll
        for (int mr = 0; mr < 2; ++mr) {
          const int32_t r0 = wm * 32 + mr * 16 + group_id;
          const int32_t r1 = r0 + 8;
          frag_a[mr][0] = *reinterpret_cast<const uint32_t*>(&sA[cur][r0][k_off + 2 * t]);
          frag_a[mr][1] = *reinterpret_cast<const uint32_t*>(&sA[cur][r1][k_off + 2 * t]);
          frag_a[mr][2] = *reinterpret_cast<const uint32_t*>(&sA[cur][r0][k_off + 2 * t + 8]);
          frag_a[mr][3] = *reinterpret_cast<const uint32_t*>(&sA[cur][r1][k_off + 2 * t + 8]);
        }

        // B fragment for mma.sync.aligned.m16n8k16.row.col:
        // lane holds 2 elements along K (2*t, 2*t+1) and (2*t+8, 2*t+9) for column n = group_id!
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const int32_t b_row = wn * 32 + nb * 8 + group_id;
          uint32_t frag_b[2];
          frag_b[0] = *reinterpret_cast<const uint32_t*>(&sB[cur][b_row][k_off + 2 * t]);
          frag_b[1] = *reinterpret_cast<const uint32_t*>(&sB[cur][b_row][k_off + 2 * t + 8]);
          pf_mma_m16n8k16_bf16_f32(up_acc[0][nb], frag_a[0], frag_b);
          pf_mma_m16n8k16_bf16_f32(up_acc[1][nb], frag_a[1], frag_b);
        }
      }
      __syncthreads();
    }

    // Fuse sigmoid(bf16(up)) * h_norm[t, s, d] directly in registers!
    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
      const int32_t gm0 = m_base + wm * 32 + mr * 16 + group_id;
      const int32_t gm1 = gm0 + 8;
      const __nv_bfloat16* hn0 = (gm0 < T) ? (h_norm + static_cast<int64_t>(gm0) * hc_dim + s * H) : nullptr;
      const __nv_bfloat16* hn1 = (gm1 < T) ? (h_norm + static_cast<int64_t>(gm1) * hc_dim + s * H) : nullptr;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int32_t gd0 = n_base + wn * 32 + nb * 8 + 2 * t;
        if (hn0 != nullptr) {
          const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hn0 + gd0));
          const float g0 = sigmoid_f32(bf16_to_f32(f32_to_bf16(up_acc[mr][nb][0])));
          const float g1 = sigmoid_f32(bf16_to_f32(f32_to_bf16(up_acc[mr][nb][1])));
          mix_acc[mr][nb][0] += g0 * h0.x;
          mix_acc[mr][nb][1] += g1 * h0.y;
        }
        if (hn1 != nullptr) {
          const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hn1 + gd0));
          const float g2 = sigmoid_f32(bf16_to_f32(f32_to_bf16(up_acc[mr][nb][2])));
          const float g3 = sigmoid_f32(bf16_to_f32(f32_to_bf16(up_acc[mr][nb][3])));
          mix_acc[mr][nb][2] += g2 * h1.x;
          mix_acc[mr][nb][3] += g3 * h1.y;
        }
      }
    }
  }

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  #pragma unroll
  for (int mr = 0; mr < 2; ++mr) {
    const int32_t gm0 = m_base + wm * 32 + mr * 16 + group_id;
    const int32_t gm1 = gm0 + 8;
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int32_t gd0 = n_base + wn * 32 + nb * 8 + 2 * t;
      if (gm0 < T) {
        *reinterpret_cast<__nv_bfloat162*>(blk_out + static_cast<int64_t>(gm0) * H + gd0) =
            __floats2bfloat162_rn(mix_acc[mr][nb][0] * inv_hc, mix_acc[mr][nb][1] * inv_hc);
      }
      if (gm1 < T) {
        *reinterpret_cast<__nv_bfloat162*>(blk_out + static_cast<int64_t>(gm1) * H + gd0) =
            __floats2bfloat162_rn(mix_acc[mr][nb][2] * inv_hc, mix_acc[mr][nb][3] * inv_hc);
      }
    }
  }
}

}  // namespace

// ===========================================================================
// Public Internal Entrypoints
// ===========================================================================

Status prefill_tc_linear_bf16(const TensorView& input,
                              const QuantLinearDesc& weight,
                              TensorView& output,
                              bool use_fp16_acc,
                              void* workspace,
                              size_t workspace_bytes,
                              void* cuda_stream) {
  const int32_t M = static_cast<int32_t>(tensor_rows(input));
  const int32_t K = weight.in_features;
  const int32_t N = weight.out_features;
  if (M <= 0 || N <= 0 || K <= 0) return Status::ok();

  const bool is_w4 = (weight.scheme == QuantScheme::MarlinW4A16_G64 ||
                      weight.scheme == QuantScheme::MarlinW4A16_G128);
  if (is_w4 && ((K % 16) != 0 || (N % 64) != 0)) {
    return moe::marlin_gemm_w4a16(input, weight, output, use_fp16_acc,
                                  workspace, workspace_bytes, cuda_stream);
  }

  cublasHandle_t handle = get_cublas_handle(input.device_id);
  if (handle == nullptr || workspace == nullptr) {
    if (is_w4) {
      return moe::marlin_gemm_w4a16(input, weight, output, use_fp16_acc,
                                    workspace, workspace_bytes, cuda_stream);
    }
    return Status::error("prefill_tc_linear_bf16: missing cuBLAS handle or workspace");
  }

  cudaStream_t stream = as_stream(cuda_stream);
  AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));

  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const __nv_bfloat16* A = input.as<__nv_bfloat16>();
  const __nv_bfloat16* bias = weight.bias.empty() ? nullptr : weight.bias.as<__nv_bfloat16>();
  __nv_bfloat16* C = output.as<__nv_bfloat16>();

  // Cap workspace usage strictly <= workspace_bytes (<= 64 MiB arena scratch, ZERO extra VRAM!)
  const size_t cap_ws = std::min<size_t>(workspace_bytes, 64ULL * 1024 * 1024);
  const int32_t min_n_strip = is_w4 ? 64 : 1;

  // Fast 102 TFLOPS FP16 Tensor Core path (CUDA_R_16F + CUBLAS_COMPUTE_16F + power-of-2 row scaling!)
  if (use_fp16_acc) {
    // Sub-tile M if A_fp16 would exceed half of workspace (e.g. M=2048, K=8192 -> 32 MiB)
    const size_t row_a_bytes = static_cast<size_t>(K) * 2ULL + sizeof(float);
    const size_t min_wc_bytes = align256(static_cast<size_t>(min_n_strip) * K * 2ULL) +
                                align256(static_cast<size_t>(min_n_strip) * 16ULL * 2ULL) + 512ULL;
    if (cap_ws > min_wc_bytes + row_a_bytes * 16ULL) {
      const size_t a_budget = cap_ws / 2ULL;
      int32_t max_m_tile = static_cast<int32_t>(a_budget / std::max<size_t>(1, row_a_bytes));
      max_m_tile = std::min<int32_t>(M, std::max<int32_t>(16, max_m_tile & ~15));
      // If entire M fits comfortably while leaving >= 16 MiB for W+C strips, do 1 M-tile!
      if (align256(static_cast<size_t>(M) * K * 2ULL) + align256(static_cast<size_t>(M) * sizeof(float)) +
              16ULL * 1024 * 1024 <= cap_ws) {
        max_m_tile = M;
      }

      const __half alpha_h = __float2half(1.0f);
      const __half beta_h = __float2half(0.0f);
      bool fp16_ready = true;
      for (int32_t m0 = 0; m0 < M; m0 += max_m_tile) {
        const int32_t mt = std::min(max_m_tile, M - m0);
        const size_t a_bytes = align256(static_cast<size_t>(mt) * K * sizeof(__half));
        const size_t sc_bytes = align256(static_cast<size_t>(mt) * sizeof(float));
        if (a_bytes + sc_bytes + 512ULL >= cap_ws) { fp16_ready = false; break; }
        const size_t rem_bytes = cap_ws - a_bytes - sc_bytes - 512ULL;
        const size_t per_n_bytes = static_cast<size_t>(K + mt) * sizeof(__half);
        int32_t max_strip = static_cast<int32_t>(rem_bytes / std::max<size_t>(1, per_n_bytes));
        max_strip = std::min<int32_t>(N, std::min<int32_t>(4096, is_w4 ? (max_strip & ~63) : (max_strip >= 64 ? (max_strip & ~63) : max_strip)));
        if (max_strip < min_n_strip) { fp16_ready = false; break; }
      }

      if (fp16_ready) {
        for (int32_t m0 = 0; m0 < M; m0 += max_m_tile) {
          const int32_t mt = std::min(max_m_tile, M - m0);
          const size_t a_bytes = align256(static_cast<size_t>(mt) * K * sizeof(__half));
          const size_t sc_bytes = align256(static_cast<size_t>(mt) * sizeof(float));
          const size_t rem_bytes = cap_ws - a_bytes - sc_bytes;

          uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
          __half* a_fp16 = reinterpret_cast<__half*>(ws);
          float* row_scales = reinterpret_cast<float*>(ws + a_bytes);
          uint8_t* wc_ws = ws + a_bytes + sc_bytes;

          const size_t per_n_bytes = static_cast<size_t>(K + mt) * sizeof(__half);
          int32_t max_strip = static_cast<int32_t>((rem_bytes - 512ULL) / std::max<size_t>(1, per_n_bytes));
          max_strip = std::min<int32_t>(N, std::min<int32_t>(4096, is_w4 ? (max_strip & ~63) : (max_strip >= 64 ? (max_strip & ~63) : max_strip)));

          convert_bf16_to_fp16_rowscaled_kernel<<<mt, 256, 0, stream>>>(
              A + static_cast<int64_t>(m0) * K, a_fp16, row_scales, mt, K);
          auto st = cuda_status(cudaGetLastError(), "convert_bf16_to_fp16_rowscaled_kernel");
          if (!st) return st;

          __half* w_strip = reinterpret_cast<__half*>(wc_ws);
          const size_t w_strip_bytes = align256(static_cast<size_t>(max_strip) * K * sizeof(__half));
          __half* c_strip = reinterpret_cast<__half*>(wc_ws + w_strip_bytes);

          for (int32_t n0 = 0; n0 < N; n0 += max_strip) {
            const int32_t ns = std::min(max_strip, N - n0);
            st = launch_dequant_weight_strip<true>(weight, w_strip, n0, ns, stream);
            if (!st) return st;

            AIT_CUBLAS_CHECK(cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N,
                ns, mt, K,
                &alpha_h,
                w_strip, CUDA_R_16F, K,
                a_fp16, CUDA_R_16F, K,
                &beta_h,
                c_strip, CUDA_R_16F, ns,
                CUBLAS_COMPUTE_16F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            const int64_t ep_work = ((ns & 7) == 0 && (N & 7) == 0 && (n0 & 7) == 0)
                                        ? (static_cast<int64_t>(mt) * (ns >> 3))
                                        : (static_cast<int64_t>(mt) * ns);
            epilogue_fp16_to_bf16_rowscale_bias_kernel<<<static_cast<int>((ep_work + 255) / 256), 256, 0, stream>>>(
                c_strip, row_scales, bias, C + static_cast<int64_t>(m0) * N, mt, N, n0, ns);
            st = cuda_status(cudaGetLastError(), "epilogue_fp16_to_bf16_rowscale_bias_kernel");
            if (!st) return st;
          }
        }
        return Status::ok();
      }
    }
  }

  // Exact BF16 Tensor Core path (CUDA_R_16BF + CUBLAS_COMPUTE_32F = 51 TFLOPS Dual 3060, ZERO A/C conversion!)
  int32_t max_strip = static_cast<int32_t>(cap_ws / (static_cast<size_t>(K) * sizeof(__nv_bfloat16)));
  max_strip = std::min<int32_t>(N, std::min<int32_t>(4096, is_w4 ? (max_strip & ~63) : (max_strip >= 64 ? (max_strip & ~63) : max_strip)));
  if (max_strip < min_n_strip) {
    if (is_w4) {
      return moe::marlin_gemm_w4a16(input, weight, output, false,
                                    workspace, workspace_bytes, cuda_stream);
    }
    return Status::error("prefill_tc_linear_bf16: insufficient workspace for BF16 strip");
  }

  __nv_bfloat16* w_strip = reinterpret_cast<__nv_bfloat16*>(workspace);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += max_strip) {
    const int32_t ns = std::min(max_strip, N - n0);
    auto st = launch_dequant_weight_strip<false>(weight, w_strip, n0, ns, stream);
    if (!st) return st;

    AIT_CUBLAS_CHECK(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        ns, M, K,
        &alpha,
        w_strip, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C + n0, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  if (bias != nullptr) {
    const int64_t total = static_cast<int64_t>(M) * N;
    pf_add_bias_vec8_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        C, bias, M, N);
    return cuda_status(cudaGetLastError(), "pf_add_bias_vec8_kernel");
  }
  return Status::ok();
}

Status hc_pre_mix_prefill_fast(const TensorView& hc_stream_in,
                               const HyperConnectionDesc& hc,
                               TensorView& block_input_out,
                               TensorView& inj_weights_out,
                               float eps,
                               void* workspace,
                               size_t workspace_bytes,
                               void* cuda_stream) {
  const int32_t total_T = static_cast<int32_t>(tensor_rows(hc_stream_in));
  if (total_T <= 0) return Status::ok();
  const int32_t hc_count = hc.hc_count;
  const int32_t H = hc.hidden_size;
  const int32_t hc_dim = hc_count * H;
  const int32_t lowrank = hc.hc_lowrank;

  if (hc_count != 4 || H != 2048 || hc_dim != 8192 || (lowrank % 32) != 0 ||
      !hc.input_mix_up.bias.empty() || workspace == nullptr) {
    return Status::error("hc_pre_mix_prefill_fast: unsupported shape");
  }

  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const bool up_is_bf16 = (hc.input_mix_up.scheme == QuantScheme::None);
  const bool dn_is_bf16 = (hc.input_mix_down.scheme == QuantScheme::None);
  const size_t w_up_bytes = up_is_bf16 ? 0ULL : align256(static_cast<size_t>(hc_dim) * lowrank * 2ULL);
  const size_t w_dn_bytes = dn_is_bf16 ? 0ULL : align256(static_cast<size_t>(lowrank) * hc_dim * 2ULL);
  const size_t fixed_w_bytes = w_up_bytes + w_dn_bytes;

  // Per token: h_norm [8192] (16 KiB) + down [256] (512 B) = 16.5 KiB/tok (ZERO up[8192] buffer!)
  // For T=2048: 2048 * 16.5 KiB = 33 MiB + 8 MiB weights = 41 MiB <= 64 MiB -> ONE SINGLE PASS!
  const size_t per_tok_bytes = static_cast<size_t>(hc_dim + lowrank) * 2ULL + 256ULL;
  if (workspace_bytes <= fixed_w_bytes + per_tok_bytes * 16ULL) {
    return Status::error("hc_pre_mix_prefill_fast: insufficient workspace");
  }
  int32_t max_chunk_T = static_cast<int32_t>((workspace_bytes - fixed_w_bytes) / per_tok_bytes);
  max_chunk_T = std::min<int32_t>(total_T, std::max<int32_t>(16, max_chunk_T));

  cudaStream_t stream = as_stream(cuda_stream);
  cublasHandle_t handle = get_cublas_handle(hc_stream_in.device_id);
  if (!handle) return Status::error("hc_pre_mix_prefill_fast: failed to get cuBLAS handle");
  AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));

  uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
  // Use 102-TFLOPS FP16 Tensor Core path whenever both weights are quantized (W8/W4) — h_norm is RMSNormed O(1)!
  const bool use_f16_hc = (!dn_is_bf16 && !up_is_bf16);

  const __nv_bfloat16* w_dn_bf16 = nullptr;
  const __nv_bfloat16* w_up_bf16 = nullptr;
  const __half* w_dn_f16 = nullptr;
  const __half* w_up_f16 = nullptr;

  if (use_f16_hc) {
    __half* dn_dst = reinterpret_cast<__half*>(ws);
    auto st = launch_dequant_weight_strip<true>(hc.input_mix_down, dn_dst, 0, lowrank, stream);
    if (!st) return st;
    w_dn_f16 = dn_dst;
    ws += w_dn_bytes;

    __half* up_dst = reinterpret_cast<__half*>(ws);
    st = launch_dequant_weight_strip<true>(hc.input_mix_up, up_dst, 0, hc_dim, stream);
    if (!st) return st;
    w_up_f16 = up_dst;
    ws += w_up_bytes;
  } else {
    if (dn_is_bf16) {
      w_dn_bf16 = hc.input_mix_down.qweight.as<__nv_bfloat16>();
    } else {
      __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(ws);
      auto st = launch_dequant_weight_strip<false>(hc.input_mix_down, dst, 0, lowrank, stream);
      if (!st) return st;
      w_dn_bf16 = dst;
      ws += w_dn_bytes;
    }

    if (up_is_bf16) {
      w_up_bf16 = hc.input_mix_up.qweight.as<__nv_bfloat16>();
    } else {
      __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(ws);
      auto st = launch_dequant_weight_strip<false>(hc.input_mix_up, dst, 0, hc_dim, stream);
      if (!st) return st;
      w_up_bf16 = dst;
      ws += w_up_bytes;
    }
  }

  const bool w_norm_fp32 = (hc.hc_norm.dtype == DType::FP32);
  const __nv_bfloat16* inj_w =
      hc.block_inject_weight.empty() ? nullptr : hc.block_inject_weight.as<__nv_bfloat16>();
  const bool inj_fp32 = inj_weights_out.empty() || (inj_weights_out.dtype == DType::FP32);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const __half alpha_h = __float2half(1.0f);
  const __half beta_h = __float2half(0.0f);
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  for (int32_t t0 = 0; t0 < total_T; t0 += max_chunk_T) {
    const int32_t T = std::min(max_chunk_T, total_T - t0);
    const size_t hn_bytes = align256(static_cast<size_t>(T) * hc_dim * 2ULL);
    void* h_norm_ptr = static_cast<void*>(ws);
    void* down_ptr = static_cast<void*>(ws + hn_bytes);

    const __nv_bfloat16* hc_in_ptr =
        hc_stream_in.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * hc_dim;
    __nv_bfloat16* blk_out_ptr =
        block_input_out.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * H;
    void* inj_dst = nullptr;
    if (!inj_weights_out.empty()) {
      inj_dst = inj_fp32
                    ? static_cast<void*>(inj_weights_out.as<float>() + static_cast<int64_t>(t0) * hc_count)
                    : static_cast<void*>(inj_weights_out.as<__nv_bfloat16>() +
                                         static_cast<int64_t>(t0) * hc_count);
    }

    if (use_f16_hc) {
      // 1. Fused GroupedRMSNorm_1p (-> FP16 h_norm) + block_inject_weight[4, 8192] dot
      if (inj_fp32) {
        if (w_norm_fp32) {
          hc_prefill_norm_and_inject_fused_kernel<true, true, true><<<T, 512, 0, stream>>>(
              hc_in_ptr, hc.hc_norm.data, inj_w, h_norm_ptr, inj_dst, eps, hc_count, H);
        } else {
          hc_prefill_norm_and_inject_fused_kernel<true, false, true><<<T, 512, 0, stream>>>(
              hc_in_ptr, hc.hc_norm.data, inj_w, h_norm_ptr, inj_dst, eps, hc_count, H);
        }
      } else {
        if (w_norm_fp32) {
          hc_prefill_norm_and_inject_fused_kernel<false, true, true><<<T, 512, 0, stream>>>(
              hc_in_ptr, hc.hc_norm.data, inj_w, h_norm_ptr, inj_dst, eps, hc_count, H);
        } else {
          hc_prefill_norm_and_inject_fused_kernel<false, false, true><<<T, 512, 0, stream>>>(
              hc_in_ptr, hc.hc_norm.data, inj_w, h_norm_ptr, inj_dst, eps, hc_count, H);
        }
      }
      auto st = cuda_status(cudaGetLastError(), "hc_prefill_norm_and_inject_fused_f16");
      if (!st) return st;

      // 2. 102-TFLOPS FP16 cuBLAS Down GEMM
      AIT_CUBLAS_CHECK(cublasGemmEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N,
          lowrank, T, hc_dim,
          &alpha_h,
          w_dn_f16, CUDA_R_16F, hc_dim,
          h_norm_ptr, CUDA_R_16F, hc_dim,
          &beta_h,
          down_ptr, CUDA_R_16F, lowrank,
          CUBLAS_COMPUTE_16F,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP));

      // 3. Vectorized FP16 (1/4)*SiLU (+ optional bias)
      {
        const __nv_bfloat16* dn_bias =
            hc.input_mix_down.bias.empty() ? nullptr : hc.input_mix_down.bias.as<__nv_bfloat16>();
        const int64_t n = static_cast<int64_t>(T) * lowrank;
        const int64_t work = (dn_bias == nullptr && (n & 7) == 0) ? (n >> 3) : n;
        hc_scale_silu_f16_vec8_kernel<<<static_cast<int>((work + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<__half*>(down_ptr), dn_bias, T, lowrank, inv_hc);
        st = cuda_status(cudaGetLastError(), "hc_scale_silu_f16_vec8_kernel");
        if (!st) return st;
      }

      // 4. 102-TFLOPS FP16 Tensor Core Fused W_up + sigmoid(up)*h_norm + FP32 stream-mean!
      {
        dim3 grid(H / 64, (T + 63) / 64);
        hc_up_mix_reduce_tc_f16_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(down_ptr), w_up_f16,
            reinterpret_cast<const __half*>(h_norm_ptr), blk_out_ptr, T, hc_count, H, lowrank);
        st = cuda_status(cudaGetLastError(), "hc_up_mix_reduce_tc_f16_kernel");
        if (!st) return st;
      }
      continue;
    }

    // BF16 / FP32-acc fallback (when W_down or W_up is raw BF16)
    if (inj_fp32) {
      if (w_norm_fp32) {
        hc_prefill_norm_and_inject_fused_kernel<true, true, false><<<T, 512, 0, stream>>>(
            hc_in_ptr, hc.hc_norm.data, inj_w, h_norm_ptr, inj_dst, eps, hc_count, H);
      } else {
        hc_prefill_norm_and_inject_fused_kernel<true, false, false><<<T, 512, 0, stream>>>(
            hc_in_ptr, hc.hc_norm.data, inj_w, h_norm_ptr, inj_dst, eps, hc_count, H);
      }
    } else {
      if (w_norm_fp32) {
        hc_prefill_norm_and_inject_fused_kernel<false, true, false><<<T, 512, 0, stream>>>(
            hc_in_ptr, hc.hc_norm.data, inj_w, h_norm_ptr, inj_dst, eps, hc_count, H);
      } else {
        hc_prefill_norm_and_inject_fused_kernel<false, false, false><<<T, 512, 0, stream>>>(
            hc_in_ptr, hc.hc_norm.data, inj_w, h_norm_ptr, inj_dst, eps, hc_count, H);
      }
    }
    auto st = cuda_status(cudaGetLastError(), "hc_prefill_norm_and_inject_fused_kernel");
    if (!st) return st;

    // 2. cuBLAS Tensor Core Down GEMM: down[T, lowrank] = h_norm[T, 8192] @ W_down[lowrank, 8192]^T
    AIT_CUBLAS_CHECK(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        lowrank, T, hc_dim,
        &alpha,
        w_dn_bf16, CUDA_R_16BF, hc_dim,
        h_norm_ptr, CUDA_R_16BF, hc_dim,
        &beta,
        down_ptr, CUDA_R_16BF, lowrank,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (!hc.input_mix_down.bias.empty()) {
      const int64_t total = static_cast<int64_t>(T) * lowrank;
      pf_add_bias_vec8_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(down_ptr), hc.input_mix_down.bias.as<__nv_bfloat16>(), T, lowrank);
    }

    // 3. Vectorized (1/4) * SiLU in-place on down[T, lowrank]
    {
      const int64_t n = static_cast<int64_t>(T) * lowrank;
      const int64_t work = ((n & 7) == 0) ? (n >> 3) : n;
      hc_scale_silu_vec8_kernel<<<static_cast<int>((work + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(down_ptr), n, inv_hc);
      st = cuda_status(cudaGetLastError(), "hc_scale_silu_vec8_kernel");
      if (!st) return st;
    }

    // 4. Fused Tensor Core W_up + sigmoid(up)*h_norm + stream-mean (ZERO HBM up[T, 8192]!)
    {
      dim3 grid(H / 64, (T + 63) / 64);
      hc_up_mix_reduce_tc_bf16_kernel<<<grid, 128, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(down_ptr), w_up_bf16,
          reinterpret_cast<const __nv_bfloat16*>(h_norm_ptr), blk_out_ptr, T, hc_count, H, lowrank);
      st = cuda_status(cudaGetLastError(), "hc_up_mix_reduce_tc_bf16_kernel");
      if (!st) return st;
    }
  }
  return Status::ok();
}

}  // namespace ait::kernels::internal
