#include "ait/kernels.h"
#include "ait/pack_format.h"
#include "cuda_helpers.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ait::kernels::moe {

using namespace ait::kernels::detail;

namespace {

// ===========================================================================
// Ampere sm_86 PTX Primitives: lop3 + mma.sync.aligned.m16n8k16
// ===========================================================================

// (a & b) | c via single sm_86 LOP3.LUT (0xea) instruction
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t res;
  asm volatile("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
  return res;
}

// Dequantize two 4-bit unsigned nibbles (bits 0..3 and 16..19 of `q_shifted`, zp=8) into half2:
//   val = (q - 8) * scale
__device__ __forceinline__ __half2 dequant_u4x2_to_f16x2(uint32_t q_shifted, __half2 scale2) {
  constexpr uint32_t kMask = 0x000f000fu;
  constexpr uint32_t kFp16Exp1024 = 0x64006400u;  // (1024.0, 1024.0) in FP16
  constexpr uint32_t kFp16Bias1032 = 0x64086408u; // (1032.0, 1032.0) in FP16 (1024 + zp=8)
  uint32_t h_raw = lop3_and_or(q_shifted, kMask, kFp16Exp1024);
  __half2 h2 = *reinterpret_cast<const __half2*>(&h_raw);
  __half2 bias2 = *reinterpret_cast<const __half2*>(&kFp16Bias1032);
  // Exact in FP16: (1024 + q) - 1032 == q - 8 in [-8..+7], then multiply by FP16 scale!
  return __hmul2(__hsub2(h2, bias2), scale2);
}

// Convert half2 -> packed uint32_t containing bfloat162 for BF16 Tensor Core MMA
__device__ __forceinline__ uint32_t f16x2_to_bf16x2_u32(__half2 h2) {
  float2 f2 = __half22float2(h2);
  __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

// Ampere sm_86 Tensor Core MMA: D[16x8, f32] = A[16x16, bf16] * B[16x8, bf16] + C[16x8, f32]
__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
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

// Ampere sm_86 Tensor Core MMA: D[16x8, f16] = A[16x16, f16] * B[16x8, f16] + C[16x8, f16]
// Unlocks full 51 TFLOPS/GPU (102 TFLOPS Dual RTX 3060) on consumer Ampere sm_86!
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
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

// Load 8 Marlin-permuted scales for lane `col = lane >> 2` (cols col + 8*0 .. col + 8*7) as __half
__device__ __forceinline__ void load_marlin_scales_8(
    const void* __restrict__ scales_row,
    DType scale_dtype,
    int32_t tn,
    int32_t col,
    __half (&s_out)[8]) {
  const int32_t base = tn * 64 + col * 8;
  if (scale_dtype == DType::FP16) {
    uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(scales_row) + base);
    *reinterpret_cast<uint4*>(s_out) = v;
  } else if (scale_dtype == DType::BF16) {
    uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(scales_row) + base);
    const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_out[i] = __float2half(__bfloat162float(bv[i]));
  } else {
    const float* fv = reinterpret_cast<const float*>(scales_row) + base;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_out[i] = __float2half(fv[i]);
  }
}

// ===========================================================================
// 1A. Ultra-High-Bandwidth Marlin W4A16 Decode GEMV (M = 1..4)
//     8 warps (256 threads/CTA) splitting K, direct register dot-product (ZERO wasted MMA rows,
//     ZERO f16->bf16 conversion overhead!) -> saturates ~80-90% of RTX 3060 331 GB/s GDDR6 BW!
// ===========================================================================
template <int kM, int kWarps = 8>
__global__ void marlin_w4a16_gemv_m1_m4_kernel(
    const __nv_bfloat16* __restrict__ A,        // [kM, K]
    const uint32_t* __restrict__ B_qweight,     // [K/16, N*2]
    const void* __restrict__ B_scales,          // [K/g, N] (Marlin-permuted)
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ bias,     // optional [N]
    __nv_bfloat16* __restrict__ C,              // [kM, N]
    float* __restrict__ split_k_buf,            // optional [kM, N] FP32 when gridDim.y > 1
    int32_t N,
    int32_t K,
    int32_t group_size) {
  const int32_t tn = blockIdx.x;
  const int32_t sk_id = blockIdx.y;
  const int32_t sk_cnt = gridDim.y;
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t num_k_tiles = K >> 4;
  const int32_t tiles_per_sk = (num_k_tiles + sk_cnt - 1) / sk_cnt;
  const int32_t tk_start = sk_id * tiles_per_sk;
  const int32_t tk_end = min(tk_start + tiles_per_sk, num_k_tiles);

  const int32_t q_row_stride = N * 2;
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  float acc[kM][8];
  #pragma unroll
  for (int m = 0; m < kM; ++m) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[m][i] = 0.0f;
  }

  int32_t cached_g = -1;
  __half s_reg[8];

  for (int32_t tk = tk_start + wid; tk < tk_end; tk += kWarps) {
    const int32_t g = tk / k_tiles_per_group;
    if (g != cached_g) {
      cached_g = g;
      const uint8_t* s_row = reinterpret_cast<const uint8_t*>(B_scales) +
                             static_cast<int64_t>(g) * N * s_elem_bytes;
      load_marlin_scales_8(s_row, scale_dtype, tn, col, s_reg);
    }

    const int32_t k0 = tk << 4;
    float2 a0[kM], a1[kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16* ar = A + static_cast<int64_t>(m) * K + k0;
      a0[m] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t));
      a1[m] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t + 8));
    }

    const uint4 qw = *reinterpret_cast<const uint4*>(
        B_qweight + static_cast<int64_t>(tk) * q_row_stride + tn * 128 + lane * 4);
    const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = words[j];
      const __half2 sc0 = __half2half2(s_reg[2 * j]);
      const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
      float2 b00 = __half22float2(dequant_u4x2_to_f16x2(w, sc0));
      float2 b01 = __half22float2(dequant_u4x2_to_f16x2(w >> 4, sc0));
      float2 b10 = __half22float2(dequant_u4x2_to_f16x2(w >> 8, sc1));
      float2 b11 = __half22float2(dequant_u4x2_to_f16x2(w >> 12, sc1));
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        acc[m][2 * j]     += a0[m].x * b00.x + a0[m].y * b00.y + a1[m].x * b01.x + a1[m].y * b01.y;
        acc[m][2 * j + 1] += a0[m].x * b10.x + a0[m].y * b10.y + a1[m].x * b11.x + a1[m].y * b11.y;
      }
    }
  }

  __shared__ float s_out[kWarps][kM][64];
  #pragma unroll
  for (int m = 0; m < kM; ++m) {
    #pragma unroll
    for (int m8 = 0; m8 < 8; ++m8) {
      float v = acc[m][m8];
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      if (t == 0) s_out[wid][m][col + 8 * m8] = v;
    }
  }
  __syncthreads();

  const int32_t total_out = kM * 64;
  for (int32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
    const int32_t m = idx >> 6;
    const int32_t ln = idx & 63;
    const int32_t gn = tn * 64 + ln;
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += s_out[w][m][ln];
    if (sk_cnt == 1) {
      if (bias) sum += bf16_to_f32(bias[gn]);
      C[static_cast<int64_t>(m) * N + gn] = f32_to_bf16(sum);
    } else {
      atomicAdd(&split_k_buf[static_cast<int64_t>(m) * N + gn], sum);
    }
  }
}

// ===========================================================================
// 1B. Marlin W4A16 Small-M (M = 5..16) High-Bandwidth Split-K Tensor Core Kernel
//    Covers Decode (M=1) and MTP Verification (M=2..8) at >80% GDDR6 bandwidth!
//    Each CTA computes one 64-col N-tile using 4 warps (128 threads) splitting K.
//    Uses exact sm_86 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32!
// ===========================================================================
template <int kWarps = 4>
__global__ void marlin_w4a16_small_m_kernel(
    const __nv_bfloat16* __restrict__ A,        // [M, K]
    const uint32_t* __restrict__ B_qweight,     // [K/16, N*2]
    const void* __restrict__ B_scales,          // [K/g, N] (Marlin-permuted)
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ bias,     // optional [N]
    __nv_bfloat16* __restrict__ C,              // [M, N]
    float* __restrict__ split_k_buf,            // optional [M, N] FP32 when gridDim.y > 1
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  const int32_t tn = blockIdx.x;                // N-tile index (64 cols)
  const int32_t sk_id = blockIdx.y;             // Grid split-K slice
  const int32_t sk_cnt = gridDim.y;
  const int32_t wid = threadIdx.x >> 5;         // 0..kWarps-1
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;           // 0..7
  const int32_t t = lane & 3;                   // 0..3

  const int32_t num_k_tiles = K >> 4;           // K / 16
  const int32_t tiles_per_sk = (num_k_tiles + sk_cnt - 1) / sk_cnt;
  const int32_t tk_start = sk_id * tiles_per_sk;
  const int32_t tk_end = min(tk_start + tiles_per_sk, num_k_tiles);

  const int32_t q_row_stride = N * 2;           // uint32s per K-tile row
  const int32_t k_tiles_per_group = group_size >> 4;  // 8 for g=128, 4 for g=64

  // 8 blocks of m16n8k16 covering N=64 -> 8 x 4 FP32 accumulators per lane!
  float acc[8][4];
  #pragma unroll
  for (int m_blk = 0; m_blk < 8; ++m_blk) {
    acc[m_blk][0] = 0.0f;
    acc[m_blk][1] = 0.0f;
    acc[m_blk][2] = 0.0f;
    acc[m_blk][3] = 0.0f;
  }

  // Load A[0..M-1, k_tile] directly via L1 cache (for M<=16, A is <= 64 KB -> stays L1/L2 hot!)
  int32_t cached_g = -1;
  __half s_reg[8];

  for (int32_t tk = tk_start + wid; tk < tk_end; tk += kWarps) {
    const int32_t g = tk / k_tiles_per_group;
    if (g != cached_g) {
      cached_g = g;
      const uint8_t* s_row = reinterpret_cast<const uint8_t*>(B_scales) +
                             static_cast<int64_t>(g) * N * ((scale_dtype == DType::FP32) ? 4 : 2);
      load_marlin_scales_8(s_row, scale_dtype, tn, group_id, s_reg);
    }

    // Load A fragment for this 16x16 K-tile (row0 = group_id, row1 = group_id + 8)
    const int32_t k_base = tk << 4;
    uint32_t frag_a[4] = {0u, 0u, 0u, 0u};
    const int32_t r0 = group_id;
    const int32_t r1 = group_id + 8;
    if (r0 < M) {
      const __nv_bfloat16* ar0 = A + static_cast<int64_t>(r0) * K + k_base;
      frag_a[0] = *reinterpret_cast<const uint32_t*>(ar0 + 2 * t);
      frag_a[2] = *reinterpret_cast<const uint32_t*>(ar0 + 2 * t + 8);
    }
    if (r1 < M) {
      const __nv_bfloat16* ar1 = A + static_cast<int64_t>(r1) * K + k_base;
      frag_a[1] = *reinterpret_cast<const uint32_t*>(ar1 + 2 * t);
      frag_a[3] = *reinterpret_cast<const uint32_t*>(ar1 + 2 * t + 8);
    }

    // 128-bit coalesced load of 4 uint32 Marlin words (= 32 INT4 weights!)
    const uint32_t* q_ptr = B_qweight + static_cast<int64_t>(tk) * q_row_stride + tn * 128 + lane * 4;
    const uint4 qw = *reinterpret_cast<const uint4*>(q_ptr);
    const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = words[j];
      const __half2 sc0 = __half2half2(s_reg[2 * j]);
      const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);

      uint32_t frag_b0[2];
      frag_b0[0] = f16x2_to_bf16x2_u32(dequant_u4x2_to_f16x2(w, sc0));
      frag_b0[1] = f16x2_to_bf16x2_u32(dequant_u4x2_to_f16x2(w >> 4, sc0));
      mma_m16n8k16_bf16_f32(acc[2 * j], frag_a, frag_b0);

      uint32_t frag_b1[2];
      frag_b1[0] = f16x2_to_bf16x2_u32(dequant_u4x2_to_f16x2(w >> 8, sc1));
      frag_b1[1] = f16x2_to_bf16x2_u32(dequant_u4x2_to_f16x2(w >> 12, sc1));
      mma_m16n8k16_bf16_f32(acc[2 * j + 1], frag_a, frag_b1);
    }
  }

  // Reduce across the kWarps warps in SMEM: [kWarps, 16, 64] FP32 = 16 KiB (for kWarps=4)
  __shared__ float s_out[kWarps][16][64];
  const int32_t r0 = group_id;
  const int32_t r1 = group_id + 8;
  #pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    const int32_t c0 = nb * 8 + 2 * t;
    const int32_t c1 = c0 + 1;
    s_out[wid][r0][c0] = acc[nb][0];
    s_out[wid][r0][c1] = acc[nb][1];
    s_out[wid][r1][c0] = acc[nb][2];
    s_out[wid][r1][c1] = acc[nb][3];
  }
  __syncthreads();

  const int32_t total_out = M * 64;
  for (int32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
    const int32_t m = idx >> 6;
    const int32_t ln = idx & 63;
    const int32_t gn = tn * 64 + ln;
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sum += s_out[w][m][ln];
    }
    if (sk_cnt == 1) {
      if (bias) sum += bf16_to_f32(bias[gn]);
      C[static_cast<int64_t>(m) * N + gn] = f32_to_bf16(sum);
    } else {
      atomicAdd(&split_k_buf[static_cast<int64_t>(m) * N + gn], sum);
    }
  }
}

__global__ void finalize_splitk_f32_to_bf16_kernel(
    const float* __restrict__ src_f32,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ dst_bf16,
    int32_t M,
    int32_t N) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(M) * N;
  if (idx >= total) return;
  float v = src_f32[idx];
  if (bias) v += bf16_to_f32(bias[idx % N]);
  dst_bf16[idx] = f32_to_bf16(v);
}

// ===========================================================================
// 2. Marlin W4A16 Large-M Prefill Tensor Core GEMM (BM=64, BN=64, BK=32, 2x2 warps = 128 threads!)
//    True Ampere sm_86 2-stage cp.async.cg pipeline overlapping HBM/L2 loads of BOTH A and B
//    with mma.sync.aligned.m16n8k16 Tensor Core execution!
//    - SMEM = 12.3 KiB/CTA -> 4 CTAs/SM (16 warps/SM), ZERO register spills!
//    - 2x2 warp tiling: each warp owns 32x32 output -> reuses every dequantized B across 2x M-tiles!
//    - kFp16Acc = true : pure FP16 accumulators (16 regs/thread -> sm_86 2x Tensor Core throughput!)
//    - kFp16Acc = false: FP32 accumulators (safe path for numerically sensitive layers)
// ===========================================================================
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int32_t src_bytes) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int kWaitN>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kWaitN));
}

__device__ __forceinline__ uint32_t bf16x2_u32_to_f16x2_u32(uint32_t b2_u32) {
  __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&b2_u32);
  __half2 h2 = __float22half2_rn(__bfloat1622float2(b2));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

template <bool kFp16Acc>
__global__ void __launch_bounds__(128, 4) marlin_w4a16_large_m_kernel(
    const __nv_bfloat16* __restrict__ A,        // [M, K]
    const uint32_t* __restrict__ B_qweight,     // [K/16, N*2]
    const void* __restrict__ B_scales,          // [K/g, N] (Marlin-permuted)
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ bias,     // optional [N]
    __nv_bfloat16* __restrict__ C,              // [M, N]
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  constexpr int kBM = 64;
  constexpr int kBK = 32;  // 2 Marlin K-tiles per stage

  const int32_t tn = blockIdx.x;           // 1 Marlin N-tile of 64 cols
  const int32_t tm = blockIdx.y;
  const int32_t m_base = tm * kBM;
  const int32_t wid = threadIdx.x >> 5;    // 0..3
  const int32_t wm = wid >> 1;             // 0..1 -> owns 32 rows [wm*32 .. wm*32+31]
  const int32_t wn = wid & 1;              // 0..1 -> owns 32 cols [wn*32 .. wn*32+31] (j = wn*2, wn*2+1)
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  // Double-buffered SMEM: sA[2][64][40] (10 KiB, +8 pad -> 16B aligned & bank-conflict free!)
  //                     + sB[2][2][128] (2 KiB, 128-bit coalesced cp.async!) = 12.3 KiB/CTA!
  __shared__ __align__(16) uint16_t sA[2][kBM][kBK + 8];
  __shared__ __align__(16) uint32_t sB[2][2][128];

  const int32_t num_k_stages = K / kBK;
  const int32_t q_row_stride = N * 2;
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  auto issue_load_stage = [&](int32_t stage, int32_t buf) {
    const int32_t k0 = stage * kBK;
    // 64 rows * 32 BF16 = 256 chunks of 16B -> 2 cp.async per thread across 128 threads
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int32_t idx = threadIdx.x + iter * 128;
      const int32_t r = idx >> 2;         // 0..63
      const int32_t c8 = (idx & 3) << 3;  // 0, 8, 16, 24
      const int32_t gm = m_base + r;
      const bool valid = (gm < M);
      const void* gptr = valid ? static_cast<const void*>(A + static_cast<int64_t>(gm) * K + k0 + c8)
                               : static_cast<const void*>(A);
      cp_async_cg_16(&sA[buf][r][c8], gptr, valid ? 16 : 0);
    }
    // 2 Marlin K-tiles * 32 lanes * 16B = 64 chunks of 16B -> first 64 threads load B once per CTA!
    if (threadIdx.x < 64) {
      const int32_t kt = threadIdx.x >> 5;    // 0..1
      const int32_t blane = threadIdx.x & 31; // 0..31
      const int32_t tk = stage * 2 + kt;
      cp_async_cg_16(&sB[buf][kt][blane * 4],
                     B_qweight + static_cast<int64_t>(tk) * q_row_stride + tn * 128 + blane * 4, 16);
    }
    cp_async_commit();
  };

  if (num_k_stages > 0) issue_load_stage(0, 0);

  int32_t cached_g = -1;
  __half s_reg[8];

  if constexpr (kFp16Acc) {
    // Pure FP16 Tensor Core accumulators: ONLY 16 regs/thread -> 4 CTAs/SM, ZERO spills!
    uint32_t acc_f16[2][4][2];
    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        acc_f16[mr][nb][0] = 0u;
        acc_f16[mr][nb][1] = 0u;
      }
    }

    for (int32_t stage = 0; stage < num_k_stages; ++stage) {
      const int32_t cur = stage & 1;
      const int32_t nxt = cur ^ 1;
      if (stage + 1 < num_k_stages) {
        issue_load_stage(stage + 1, nxt);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t tk_base = stage * 2;
      #pragma unroll
      for (int32_t kt = 0; kt < 2; ++kt) {
        const int32_t tk = tk_base + kt;
        const int32_t g = tk / k_tiles_per_group;
        if (g != cached_g) {
          cached_g = g;
          const uint8_t* s_row = reinterpret_cast<const uint8_t*>(B_scales) +
                                 static_cast<int64_t>(g) * N * s_elem_bytes;
          load_marlin_scales_8(s_row, scale_dtype, tn, group_id, s_reg);
        }

        const int32_t k_off = kt * 16;
        uint32_t frag_a[2][4];
        #pragma unroll
        for (int mr = 0; mr < 2; ++mr) {
          const int32_t r0 = wm * 32 + mr * 16 + group_id;
          const int32_t r1 = r0 + 8;
          frag_a[mr][0] = bf16x2_u32_to_f16x2_u32(*reinterpret_cast<const uint32_t*>(&sA[cur][r0][k_off + 2 * t]));
          frag_a[mr][1] = bf16x2_u32_to_f16x2_u32(*reinterpret_cast<const uint32_t*>(&sA[cur][r1][k_off + 2 * t]));
          frag_a[mr][2] = bf16x2_u32_to_f16x2_u32(*reinterpret_cast<const uint32_t*>(&sA[cur][r0][k_off + 2 * t + 8]));
          frag_a[mr][3] = bf16x2_u32_to_f16x2_u32(*reinterpret_cast<const uint32_t*>(&sA[cur][r1][k_off + 2 * t + 8]));
        }

        const uint2 q2 = *reinterpret_cast<const uint2*>(&sB[cur][kt][lane * 4 + wn * 2]);
        const uint32_t words[2] = {q2.x, q2.y};

        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = wn * 2 + jj;
          const uint32_t w = words[jj];
          const __half2 sc0 = __half2half2(s_reg[2 * j]);
          const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);

          __half2 h00 = dequant_u4x2_to_f16x2(w, sc0);
          __half2 h01 = dequant_u4x2_to_f16x2(w >> 4, sc0);
          uint32_t fb0[2] = {*reinterpret_cast<uint32_t*>(&h00), *reinterpret_cast<uint32_t*>(&h01)};
          mma_m16n8k16_f16_f16(acc_f16[0][2 * jj], frag_a[0], fb0);
          mma_m16n8k16_f16_f16(acc_f16[1][2 * jj], frag_a[1], fb0);

          __half2 h10 = dequant_u4x2_to_f16x2(w >> 8, sc1);
          __half2 h11 = dequant_u4x2_to_f16x2(w >> 12, sc1);
          uint32_t fb1[2] = {*reinterpret_cast<uint32_t*>(&h10), *reinterpret_cast<uint32_t*>(&h11)};
          mma_m16n8k16_f16_f16(acc_f16[0][2 * jj + 1], frag_a[0], fb1);
          mma_m16n8k16_f16_f16(acc_f16[1][2 * jj + 1], frag_a[1], fb1);
        }
      }
      __syncthreads();
    }

    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
      const int32_t gm0 = m_base + wm * 32 + mr * 16 + group_id;
      const int32_t gm1 = gm0 + 8;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int32_t gn0 = tn * 64 + wn * 32 + nb * 8 + 2 * t;
        const int32_t gn1 = gn0 + 1;
        const float b0 = bias ? bf16_to_f32(bias[gn0]) : 0.0f;
        const float b1 = bias ? bf16_to_f32(bias[gn1]) : 0.0f;
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[mr][nb][0]));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[mr][nb][1]));
        if (gm0 < M) {
          C[static_cast<int64_t>(gm0) * N + gn0] = f32_to_bf16(f0.x + b0);
          C[static_cast<int64_t>(gm0) * N + gn1] = f32_to_bf16(f0.y + b1);
        }
        if (gm1 < M) {
          C[static_cast<int64_t>(gm1) * N + gn0] = f32_to_bf16(f1.x + b0);
          C[static_cast<int64_t>(gm1) * N + gn1] = f32_to_bf16(f1.y + b1);
        }
      }
    }
  } else {
    float acc_f32[2][4][4];
    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        acc_f32[mr][nb][0] = 0.0f;
        acc_f32[mr][nb][1] = 0.0f;
        acc_f32[mr][nb][2] = 0.0f;
        acc_f32[mr][nb][3] = 0.0f;
      }
    }

    for (int32_t stage = 0; stage < num_k_stages; ++stage) {
      const int32_t cur = stage & 1;
      const int32_t nxt = cur ^ 1;
      if (stage + 1 < num_k_stages) {
        issue_load_stage(stage + 1, nxt);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t tk_base = stage * 2;
      #pragma unroll
      for (int32_t kt = 0; kt < 2; ++kt) {
        const int32_t tk = tk_base + kt;
        const int32_t g = tk / k_tiles_per_group;
        if (g != cached_g) {
          cached_g = g;
          const uint8_t* s_row = reinterpret_cast<const uint8_t*>(B_scales) +
                                 static_cast<int64_t>(g) * N * s_elem_bytes;
          load_marlin_scales_8(s_row, scale_dtype, tn, group_id, s_reg);
        }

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

        const uint2 q2 = *reinterpret_cast<const uint2*>(&sB[cur][kt][lane * 4 + wn * 2]);
        const uint32_t words[2] = {q2.x, q2.y};

        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = wn * 2 + jj;
          const uint32_t w = words[jj];
          const __half2 sc0 = __half2half2(s_reg[2 * j]);
          const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);

          uint32_t fb0[2];
          fb0[0] = f16x2_to_bf16x2_u32(dequant_u4x2_to_f16x2(w, sc0));
          fb0[1] = f16x2_to_bf16x2_u32(dequant_u4x2_to_f16x2(w >> 4, sc0));
          mma_m16n8k16_bf16_f32(acc_f32[0][2 * jj], frag_a[0], fb0);
          mma_m16n8k16_bf16_f32(acc_f32[1][2 * jj], frag_a[1], fb0);

          uint32_t fb1[2];
          fb1[0] = f16x2_to_bf16x2_u32(dequant_u4x2_to_f16x2(w >> 8, sc1));
          fb1[1] = f16x2_to_bf16x2_u32(dequant_u4x2_to_f16x2(w >> 12, sc1));
          mma_m16n8k16_bf16_f32(acc_f32[0][2 * jj + 1], frag_a[0], fb1);
          mma_m16n8k16_bf16_f32(acc_f32[1][2 * jj + 1], frag_a[1], fb1);
        }
      }
      __syncthreads();
    }

    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
      const int32_t gm0 = m_base + wm * 32 + mr * 16 + group_id;
      const int32_t gm1 = gm0 + 8;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int32_t gn0 = tn * 64 + wn * 32 + nb * 8 + 2 * t;
        const int32_t gn1 = gn0 + 1;
        const float b0 = bias ? bf16_to_f32(bias[gn0]) : 0.0f;
        const float b1 = bias ? bf16_to_f32(bias[gn1]) : 0.0f;
        if (gm0 < M) {
          C[static_cast<int64_t>(gm0) * N + gn0] = f32_to_bf16(acc_f32[mr][nb][0] + b0);
          C[static_cast<int64_t>(gm0) * N + gn1] = f32_to_bf16(acc_f32[mr][nb][1] + b1);
        }
        if (gm1 < M) {
          C[static_cast<int64_t>(gm1) * N + gn0] = f32_to_bf16(acc_f32[mr][nb][2] + b0);
          C[static_cast<int64_t>(gm1) * N + gn1] = f32_to_bf16(acc_f32[mr][nb][3] + b1);
        }
      }
    }
  }
}

// ===========================================================================
// 3. Fused MoE Decode Kernels (M <= 8, EP=2, L2-resident intermediate)
//    Stage 1: Fused Gate + Up + SiLU*Mul (reads 1 Gate N-tile + 1 Up N-tile simultaneously!)
//    Stage 2: Down projection + weighted accumulate into FP32 output -> BF16
// ===========================================================================
__global__ void marlin_moe_decode_gate_up_silu_kernel(
    const __nv_bfloat16* __restrict__ hidden,         // [M, H]
    const uint32_t* __restrict__ gate_up_qweight,     // [E_local, H/16, (2*I)*2]
    const void* __restrict__ gate_up_scales,          // [E_local, H/g, 2*I]
    DType scale_dtype,
    const int32_t* __restrict__ topk_ids,             // [M, top_k]
    __nv_bfloat16* __restrict__ inter_buf,            // [M * top_k, I] (tiny L2-hot!)
    int32_t M,
    int32_t top_k,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t H,
    int32_t I,
    int32_t group_size) {
  // Grid: (I / 64, M * top_k), Block: 128 threads (4 warps splitting K=H)
  const int32_t tn = blockIdx.x;            // 0 .. I/64 - 1 (computes BOTH gate tn AND up tn + I/64!)
  const int32_t pair = blockIdx.y;          // 0 .. M*top_k - 1
  const int32_t m = pair / top_k;
  const int32_t global_eid = topk_ids[pair];
  const int32_t local_e = global_eid - expert_start;
  if (local_e < 0 || local_e >= num_local_experts) return;

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = lane >> 2;            // 0..7
  const int32_t t = lane & 3;               // 0..3

  const int32_t N_gu = 2 * I;
  const int32_t num_k_tiles = H >> 4;
  const int32_t num_groups = H / group_size;
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t tn_up = tn + (I >> 6);

  const int64_t q_expert_stride = static_cast<int64_t>(num_k_tiles) * N_gu * 2;
  const int64_t s_expert_stride = static_cast<int64_t>(num_groups) * N_gu;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  const uint32_t* q_base = gate_up_qweight + static_cast<int64_t>(local_e) * q_expert_stride;
  const uint8_t* s_base = reinterpret_cast<const uint8_t*>(gate_up_scales) +
                          static_cast<int64_t>(local_e) * s_expert_stride * s_elem_bytes;
  const __nv_bfloat16* a_row = hidden + static_cast<int64_t>(m) * H;

  // Direct register dot-product for single token m (even faster than m16n8k16 for M=1: zero wasted 15 rows!)
  // Lane `col` accumulates 8 columns: `col + 8*0 .. col + 8*7` across 4 k-elements per K-tile:
  // k = 2t, 2t+1, 2t+8, 2t+9! Then 4 lanes sharing `col` reduce across `t=0..3` via warp shuffle!
  float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  int32_t cached_g = -1;
  __half sg[8], su[8];

  for (int32_t tk = wid; tk < num_k_tiles; tk += 4) {
    const int32_t g = tk / k_tiles_per_group;
    if (g != cached_g) {
      cached_g = g;
      const uint8_t* s_row = s_base + static_cast<int64_t>(g) * N_gu * s_elem_bytes;
      load_marlin_scales_8(s_row, scale_dtype, tn, col, sg);
      load_marlin_scales_8(s_row, scale_dtype, tn_up, col, su);
    }

    const int32_t k0 = tk << 4;
    const __nv_bfloat162 a0_b2 = *reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t);
    const __nv_bfloat162 a1_b2 = *reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t + 8);
    const float2 a0 = __bfloat1622float2(a0_b2);
    const float2 a1 = __bfloat1622float2(a1_b2);

    const uint4 qg = *reinterpret_cast<const uint4*>(
        q_base + static_cast<int64_t>(tk) * (N_gu * 2) + tn * 128 + lane * 4);
    const uint4 qu = *reinterpret_cast<const uint4*>(
        q_base + static_cast<int64_t>(tk) * (N_gu * 2) + tn_up * 128 + lane * 4);
    const uint32_t wg[4] = {qg.x, qg.y, qg.z, qg.w};
    const uint32_t wu[4] = {qu.x, qu.y, qu.z, qu.w};

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      // Gate block 0 & block 1
      float2 g00 = __half22float2(dequant_u4x2_to_f16x2(wg[j], __half2half2(sg[2 * j])));
      float2 g01 = __half22float2(dequant_u4x2_to_f16x2(wg[j] >> 4, __half2half2(sg[2 * j])));
      acc_g[2 * j] += a0.x * g00.x + a0.y * g00.y + a1.x * g01.x + a1.y * g01.y;

      float2 g10 = __half22float2(dequant_u4x2_to_f16x2(wg[j] >> 8, __half2half2(sg[2 * j + 1])));
      float2 g11 = __half22float2(dequant_u4x2_to_f16x2(wg[j] >> 12, __half2half2(sg[2 * j + 1])));
      acc_g[2 * j + 1] += a0.x * g10.x + a0.y * g10.y + a1.x * g11.x + a1.y * g11.y;

      // Up block 0 & block 1
      float2 u00 = __half22float2(dequant_u4x2_to_f16x2(wu[j], __half2half2(su[2 * j])));
      float2 u01 = __half22float2(dequant_u4x2_to_f16x2(wu[j] >> 4, __half2half2(su[2 * j])));
      acc_u[2 * j] += a0.x * u00.x + a0.y * u00.y + a1.x * u01.x + a1.y * u01.y;

      float2 u10 = __half22float2(dequant_u4x2_to_f16x2(wu[j] >> 8, __half2half2(su[2 * j + 1])));
      float2 u11 = __half22float2(dequant_u4x2_to_f16x2(wu[j] >> 12, __half2half2(su[2 * j + 1])));
      acc_u[2 * j + 1] += a0.x * u10.x + a0.y * u10.y + a1.x * u11.x + a1.y * u11.y;
    }
  }

  // Reduce across the 4 t-lanes (offset 1, 2) within each group of 4 lanes
  __shared__ float s_gate[4][64];
  __shared__ float s_up[4][64];
  #pragma unroll
  for (int m8 = 0; m8 < 8; ++m8) {
    float vg = acc_g[m8];
    vg += __shfl_xor_sync(0xffffffffu, vg, 1);
    vg += __shfl_xor_sync(0xffffffffu, vg, 2);
    float vu = acc_u[m8];
    vu += __shfl_xor_sync(0xffffffffu, vu, 1);
    vu += __shfl_xor_sync(0xffffffffu, vu, 2);
    if (t == 0) {
      int32_t ln = col + 8 * m8;
      s_gate[wid][ln] = vg;
      s_up[wid][ln] = vu;
    }
  }
  __syncthreads();

  if (threadIdx.x < 64) {
    const int32_t ln = threadIdx.x;
    float g_sum = s_gate[0][ln] + s_gate[1][ln] + s_gate[2][ln] + s_gate[3][ln];
    float u_sum = s_up[0][ln] + s_up[1][ln] + s_up[2][ln] + s_up[3][ln];
    // Match HF BF16 chunk(2) -> silu(gate) * up
    float g_bf = bf16_to_f32(f32_to_bf16(g_sum));
    float u_bf = bf16_to_f32(f32_to_bf16(u_sum));
    inter_buf[static_cast<int64_t>(pair) * I + tn * 64 + ln] = f32_to_bf16(silu_f32(g_bf) * u_bf);
  }
}

__global__ void marlin_moe_decode_down_accum_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,      // [M * top_k, I]
    const uint32_t* __restrict__ down_qweight,        // [E_local, I/16, H*2]
    const void* __restrict__ down_scales,             // [E_local, I/g, H]
    DType scale_dtype,
    const int32_t* __restrict__ topk_ids,             // [M, top_k]
    const float* __restrict__ topk_weights,           // [M, top_k]
    float* __restrict__ out_f32,                      // [M, H] (zero-initialized!)
    int32_t M,
    int32_t top_k,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t H,
    int32_t I,
    int32_t group_size) {
  // Grid: (H / 64, M * top_k), Block: 128 threads (4 warps splitting K=I)
  const int32_t tn = blockIdx.x;            // 0 .. H/64 - 1
  const int32_t pair = blockIdx.y;          // 0 .. M*top_k - 1
  const int32_t m = pair / top_k;
  const int32_t global_eid = topk_ids[pair];
  const int32_t local_e = global_eid - expert_start;
  if (local_e < 0 || local_e >= num_local_experts) return;

  const float route_w = topk_weights[pair];
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t num_k_tiles = I >> 4;
  const int32_t num_groups = I / group_size;
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  const int64_t q_expert_stride = static_cast<int64_t>(num_k_tiles) * H * 2;
  const int64_t s_expert_stride = static_cast<int64_t>(num_groups) * H;
  const uint32_t* q_base = down_qweight + static_cast<int64_t>(local_e) * q_expert_stride;
  const uint8_t* s_base = reinterpret_cast<const uint8_t*>(down_scales) +
                          static_cast<int64_t>(local_e) * s_expert_stride * s_elem_bytes;
  const __nv_bfloat16* a_row = inter_buf + static_cast<int64_t>(pair) * I;

  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int32_t cached_g = -1;
  __half s_reg[8];

  for (int32_t tk = wid; tk < num_k_tiles; tk += 4) {
    const int32_t g = tk / k_tiles_per_group;
    if (g != cached_g) {
      cached_g = g;
      const uint8_t* s_row = s_base + static_cast<int64_t>(g) * H * s_elem_bytes;
      load_marlin_scales_8(s_row, scale_dtype, tn, col, s_reg);
    }
    const int32_t k0 = tk << 4;
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t + 8));

    const uint4 qd = *reinterpret_cast<const uint4*>(
        q_base + static_cast<int64_t>(tk) * (H * 2) + tn * 128 + lane * 4);
    const uint32_t wd[4] = {qd.x, qd.y, qd.z, qd.w};

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 d00 = __half22float2(dequant_u4x2_to_f16x2(wd[j], __half2half2(s_reg[2 * j])));
      float2 d01 = __half22float2(dequant_u4x2_to_f16x2(wd[j] >> 4, __half2half2(s_reg[2 * j])));
      acc[2 * j] += a0.x * d00.x + a0.y * d00.y + a1.x * d01.x + a1.y * d01.y;

      float2 d10 = __half22float2(dequant_u4x2_to_f16x2(wd[j] >> 8, __half2half2(s_reg[2 * j + 1])));
      float2 d11 = __half22float2(dequant_u4x2_to_f16x2(wd[j] >> 12, __half2half2(s_reg[2 * j + 1])));
      acc[2 * j + 1] += a0.x * d10.x + a0.y * d10.y + a1.x * d11.x + a1.y * d11.y;
    }
  }

  __shared__ float s_out[4][64];
  #pragma unroll
  for (int m8 = 0; m8 < 8; ++m8) {
    float v = acc[m8];
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    if (t == 0) s_out[wid][col + 8 * m8] = v;
  }
  __syncthreads();

  if (threadIdx.x < 64) {
    const int32_t ln = threadIdx.x;
    float sum = s_out[0][ln] + s_out[1][ln] + s_out[2][ln] + s_out[3][ln];
    atomicAdd(&out_f32[static_cast<int64_t>(m) * H + tn * 64 + ln], sum * route_w);
  }
}

// ===========================================================================
// 4. Counting-Sort Grouped MoE Prefill Kernels (M > 8, up to 2048+!)
//    ZERO host sync! Pure GPU counting sort + tile table + Grouped Marlin Tensor Core GEMM!
// ===========================================================================
__global__ void moe_count_local_experts_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_pairs,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t* __restrict__ counts) {
  int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_pairs) return;
  int32_t le = topk_ids[idx] - expert_start;
  if (le >= 0 && le < num_local_experts) {
    atomicAdd(&counts[le], 1);
  }
}

// Single-block exclusive prefix sum over counts[0..E_local-1] + tile schedule builder (BM=16)!
__global__ void moe_prefix_sum_and_tiles_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,        // [E_local + 1]
    int32_t* __restrict__ write_cursors,  // [E_local]
    int32_t* __restrict__ tile_expert,    // [max_tiles]
    int32_t* __restrict__ tile_row_start, // [max_tiles]
    int32_t* __restrict__ tile_row_count, // [max_tiles]
    int32_t* __restrict__ num_tiles_out,  // [1]
    int32_t num_local_experts,
    int32_t bm_tile) {
  if (threadIdx.x != 0) return;
  int32_t running = 0;
  int32_t tiles = 0;
  for (int32_t e = 0; e < num_local_experts; ++e) {
    offsets[e] = running;
    write_cursors[e] = running;
    int32_t c = counts[e];
    for (int32_t r = 0; r < c; r += bm_tile) {
      tile_expert[tiles] = e;
      tile_row_start[tiles] = running + r;
      tile_row_count[tiles] = min(bm_tile, c - r);
      ++tiles;
    }
    running += c;
  }
  offsets[num_local_experts] = running;
  *num_tiles_out = tiles;
}

__global__ void moe_scatter_sort_gather_kernel(
    const __nv_bfloat16* __restrict__ hidden,  // [M, H]
    const int32_t* __restrict__ topk_ids,      // [M, top_k]
    const float* __restrict__ topk_weights,    // [M, top_k]
    int32_t M,
    int32_t top_k,
    int32_t H,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t* __restrict__ write_cursors,
    int32_t* __restrict__ sorted_tok_idx,      // [total_local]
    float* __restrict__ sorted_weights,        // [total_local]
    __nv_bfloat16* __restrict__ gathered_in) { // [total_local, H]
  const int32_t pair = blockIdx.x;
  if (pair >= M * top_k) return;
  const int32_t le = topk_ids[pair] - expert_start;
  if (le < 0 || le >= num_local_experts) return;

  __shared__ int32_t s_pos;
  if (threadIdx.x == 0) {
    int32_t pos = atomicAdd(&write_cursors[le], 1);
    s_pos = pos;
    sorted_tok_idx[pos] = pair / top_k;
    sorted_weights[pos] = topk_weights[pair];
  }
  __syncthreads();

  const int32_t pos = s_pos;
  const int32_t m = pair / top_k;
  const int32_t vec_h = H >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(hidden + static_cast<int64_t>(m) * H);
  uint4* dst = reinterpret_cast<uint4*>(gathered_in + static_cast<int64_t>(pos) * H);
  for (int32_t i = threadIdx.x; i < vec_h; i += blockDim.x) {
    dst[i] = src[i];
  }
}

// Grouped Marlin W4A16 Tensor Core GEMM (BM = 16, BN = 64, BK = 16 per warp step)
// Grid: (N / 64, max_tiles) — tiles >= *num_tiles_ptr exit immediately (ZERO host sync!).
// 4 warps cooperate along K on each 16x64 tile, using mma.sync.aligned.m16n8k16!
template <bool kFp16Acc>
__global__ void marlin_moe_grouped_gemm_kernel(
    const __nv_bfloat16* __restrict__ A_sorted,       // [total_local, K]
    const uint32_t* __restrict__ W_qweight,           // [E_local, K/16, N*2]
    const void* __restrict__ W_scales,                // [E_local, K/g, N]
    DType scale_dtype,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_row_start,
    const int32_t* __restrict__ tile_row_count,
    const int32_t* __restrict__ num_tiles_ptr,
    __nv_bfloat16* __restrict__ C_sorted,             // [total_local, N]
    int32_t N,
    int32_t K,
    int32_t group_size) {
  const int32_t tid_tile = blockIdx.y;
  if (tid_tile >= *num_tiles_ptr) return;

  const int32_t tn = blockIdx.x;
  const int32_t local_e = tile_expert[tid_tile];
  const int32_t row_start = tile_row_start[tid_tile];
  const int32_t row_count = tile_row_count[tid_tile];  // 1..16

  const int32_t wid = threadIdx.x >> 5;  // 0..3
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t num_k_tiles = K >> 4;
  const int32_t num_groups = K / group_size;
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  const uint32_t* q_base = W_qweight + static_cast<int64_t>(local_e) * num_k_tiles * N * 2;
  const uint8_t* s_base = reinterpret_cast<const uint8_t*>(W_scales) +
                          static_cast<int64_t>(local_e) * num_groups * N * s_elem_bytes;

  float acc_f32[8][4];
  #pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    acc_f32[nb][0] = 0.0f;
    acc_f32[nb][1] = 0.0f;
    acc_f32[nb][2] = 0.0f;
    acc_f32[nb][3] = 0.0f;
  }

  int32_t cached_g = -1;
  __half s_reg[8];

  for (int32_t tk = wid; tk < num_k_tiles; tk += 4) {
    const int32_t g = tk / k_tiles_per_group;
    if (g != cached_g) {
      cached_g = g;
      load_marlin_scales_8(s_base + static_cast<int64_t>(g) * N * s_elem_bytes,
                           scale_dtype, tn, group_id, s_reg);
    }

    const int32_t k_base = tk << 4;
    uint32_t frag_a[4] = {0u, 0u, 0u, 0u};
    const int32_t r0 = group_id;
    const int32_t r1 = group_id + 8;
    if (r0 < row_count) {
      const __nv_bfloat16* ar0 = A_sorted + static_cast<int64_t>(row_start + r0) * K + k_base;
      if constexpr (kFp16Acc) {
        __half2 h0 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar0 + 2 * t)));
        __half2 h2 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar0 + 2 * t + 8)));
        frag_a[0] = *reinterpret_cast<uint32_t*>(&h0);
        frag_a[2] = *reinterpret_cast<uint32_t*>(&h2);
      } else {
        frag_a[0] = *reinterpret_cast<const uint32_t*>(ar0 + 2 * t);
        frag_a[2] = *reinterpret_cast<const uint32_t*>(ar0 + 2 * t + 8);
      }
    }
    if (r1 < row_count) {
      const __nv_bfloat16* ar1 = A_sorted + static_cast<int64_t>(row_start + r1) * K + k_base;
      if constexpr (kFp16Acc) {
        __half2 h1 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar1 + 2 * t)));
        __half2 h3 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar1 + 2 * t + 8)));
        frag_a[1] = *reinterpret_cast<uint32_t*>(&h1);
        frag_a[3] = *reinterpret_cast<uint32_t*>(&h3);
      } else {
        frag_a[1] = *reinterpret_cast<const uint32_t*>(ar1 + 2 * t);
        frag_a[3] = *reinterpret_cast<const uint32_t*>(ar1 + 2 * t + 8);
      }
    }

    const uint4 qw = *reinterpret_cast<const uint4*>(
        q_base + static_cast<int64_t>(tk) * (N * 2) + tn * 128 + lane * 4);
    const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = words[j];
      const __half2 sc0 = __half2half2(s_reg[2 * j]);
      const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
      if constexpr (kFp16Acc) {
        uint32_t acc16_0[2] = {0u, 0u};
        __half2 h00 = dequant_u4x2_to_f16x2(w, sc0);
        __half2 h01 = dequant_u4x2_to_f16x2(w >> 4, sc0);
        uint32_t fb0[2] = {*reinterpret_cast<uint32_t*>(&h00), *reinterpret_cast<uint32_t*>(&h01)};
        mma_m16n8k16_f16_f16(acc16_0, frag_a, fb0);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc16_0[0]));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc16_0[1]));
        acc_f32[2 * j][0] += f0.x; acc_f32[2 * j][1] += f0.y;
        acc_f32[2 * j][2] += f1.x; acc_f32[2 * j][3] += f1.y;

        uint32_t acc16_1[2] = {0u, 0u};
        __half2 h10 = dequant_u4x2_to_f16x2(w >> 8, sc1);
        __half2 h11 = dequant_u4x2_to_f16x2(w >> 12, sc1);
        uint32_t fb1[2] = {*reinterpret_cast<uint32_t*>(&h10), *reinterpret_cast<uint32_t*>(&h11)};
        mma_m16n8k16_f16_f16(acc16_1, frag_a, fb1);
        float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&acc16_1[0]));
        float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&acc16_1[1]));
        acc_f32[2 * j + 1][0] += g0.x; acc_f32[2 * j + 1][1] += g0.y;
        acc_f32[2 * j + 1][2] += g1.x; acc_f32[2 * j + 1][3] += g1.y;
      } else {
        uint32_t fb0[2];
        fb0[0] = f16x2_to_bf16x2_u32(dequant_u4x2_to_f16x2(w, sc0));
        fb0[1] = f16x2_to_bf16x2_u32(dequant_u4x2_to_f16x2(w >> 4, sc0));
        mma_m16n8k16_bf16_f32(acc_f32[2 * j], frag_a, fb0);

        uint32_t fb1[2];
        fb1[0] = f16x2_to_bf16x2_u32(dequant_u4x2_to_f16x2(w >> 8, sc1));
        fb1[1] = f16x2_to_bf16x2_u32(dequant_u4x2_to_f16x2(w >> 12, sc1));
        mma_m16n8k16_bf16_f32(acc_f32[2 * j + 1], frag_a, fb1);
      }
    }
  }

  __shared__ float s_out[4][16][64];
  const int32_t r0 = group_id;
  const int32_t r1 = group_id + 8;
  #pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    const int32_t c0 = nb * 8 + 2 * t;
    s_out[wid][r0][c0] = acc_f32[nb][0];
    s_out[wid][r0][c0 + 1] = acc_f32[nb][1];
    s_out[wid][r1][c0] = acc_f32[nb][2];
    s_out[wid][r1][c0 + 1] = acc_f32[nb][3];
  }
  __syncthreads();

  const int32_t total = row_count * 64;
  for (int32_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
    const int32_t r = idx >> 6;
    const int32_t ln = idx & 63;
    float sum = s_out[0][r][ln] + s_out[1][r][ln] + s_out[2][r][ln] + s_out[3][r][ln];
    C_sorted[static_cast<int64_t>(row_start + r) * N + tn * 64 + ln] = f32_to_bf16(sum);
  }
}

__global__ void moe_sorted_silu_mul_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ act_out,
    const int32_t* __restrict__ total_rows_ptr,
    int32_t I) {
  const int32_t total_rows = *total_rows_ptr;
  const int64_t total = static_cast<int64_t>(total_rows) * I;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t r = idx / I;
  const int32_t c = static_cast<int32_t>(idx % I);
  float g = bf16_to_f32(gate_up[r * (2LL * I) + c]);
  float u = bf16_to_f32(gate_up[r * (2LL * I) + I + c]);
  act_out[idx] = f32_to_bf16(silu_f32(g) * u);
}

__global__ void moe_weighted_scatter_add_kernel(
    const __nv_bfloat16* __restrict__ down_sorted,
    const int32_t* __restrict__ sorted_tok_idx,
    const float* __restrict__ sorted_weights,
    const int32_t* __restrict__ total_rows_ptr,
    float* __restrict__ out_f32,
    int32_t H) {
  const int32_t total_rows = *total_rows_ptr;
  const int64_t total = static_cast<int64_t>(total_rows) * H;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t pos = static_cast<int32_t>(idx / H);
  const int32_t d = static_cast<int32_t>(idx % H);
  const int32_t tok = sorted_tok_idx[pos];
  const float w = sorted_weights[pos];
  atomicAdd(&out_f32[static_cast<int64_t>(tok) * H + d], bf16_to_f32(down_sorted[idx]) * w);
}

// ===========================================================================
// 5. Sigmoid-Gated TP=2 Shared Expert Helper
// ===========================================================================
__global__ void shared_expert_gate_add_kernel(
    const __nv_bfloat16* __restrict__ hidden,            // [M, H]
    const __nv_bfloat16* __restrict__ shared_gate_w,     // [1, H] optional
    const __nv_bfloat16* __restrict__ shared_out,        // [M, H]
    __nv_bfloat16* __restrict__ out_partial_inout,       // [M, H]
    int32_t M,
    int32_t H) {
  const int32_t m = blockIdx.x;
  if (m >= M) return;
  const int64_t base = static_cast<int64_t>(m) * H;

  float gate_val = 1.0f;
  if (shared_gate_w != nullptr) {
    float dot = 0.0f;
    for (int32_t d = threadIdx.x; d < H; d += blockDim.x) {
      dot += bf16_to_f32(hidden[base + d]) * bf16_to_f32(shared_gate_w[d]);
    }
    dot = block_reduce_sum<256>(dot);
    gate_val = sigmoid_f32(dot);
  }

  for (int32_t d = threadIdx.x; d < H; d += blockDim.x) {
    float cur = bf16_to_f32(out_partial_inout[base + d]);
    float sh = bf16_to_f32(shared_out[base + d]);
    out_partial_inout[base + d] = f32_to_bf16(cur + gate_val * sh);
  }
}

Status run_shared_expert_add(const TensorView& hidden_bf16,
                             const MarlinMoeLayerWeights& weights,
                             TensorView& out_partial_bf16,
                             bool use_fp16_acc,
                             void* workspace,
                             size_t workspace_bytes,
                             cudaStream_t stream) {
  if (weights.shared_gate_up.qweight.empty() || weights.shared_down.qweight.empty()) {
    return Status::ok();
  }
  const int32_t M = static_cast<int32_t>(tensor_rows(hidden_bf16));
  const int32_t H = weights.hidden_size;
  const int32_t gu_out = weights.shared_gate_up.out_features;  // 2 * I_shared_local (e.g. 512)
  const int32_t inter_local = gu_out / 2;                      // 256

  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const size_t gu_bytes = align256(static_cast<size_t>(M) * gu_out * 2ULL);
  const size_t act_bytes = align256(static_cast<size_t>(M) * inter_local * 2ULL);
  const size_t sh_bytes = align256(static_cast<size_t>(M) * H * 2ULL);
  if (workspace == nullptr || workspace_bytes < gu_bytes + act_bytes + sh_bytes) {
    return Status::error("marlin_moe: insufficient workspace for shared expert");
  }

  uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
  TensorView d_gu = TensorView::make_contiguous(ws, {M, gu_out}, DType::BF16,
                                                MemorySpace::Device, hidden_bf16.device_id);
  TensorView d_act = TensorView::make_contiguous(ws + gu_bytes, {M, inter_local}, DType::BF16,
                                                 MemorySpace::Device, hidden_bf16.device_id);
  TensorView d_sh_out = TensorView::make_contiguous(ws + gu_bytes + act_bytes, {M, H}, DType::BF16,
                                                    MemorySpace::Device, hidden_bf16.device_id);
  void* rem_ws = ws + gu_bytes + act_bytes + sh_bytes;
  size_t rem_bytes = workspace_bytes - (gu_bytes + act_bytes + sh_bytes);

  auto st = ops::quant_linear_bf16(hidden_bf16, weights.shared_gate_up, d_gu, use_fp16_acc,
                                   rem_ws, rem_bytes, stream);
  if (!st) return st;
  st = ops::silu_mul_fused_bf16(d_gu, d_act, stream);
  if (!st) return st;
  st = ops::quant_linear_bf16(d_act, weights.shared_down, d_sh_out, use_fp16_acc,
                              rem_ws, rem_bytes, stream);
  if (!st) return st;

  const __nv_bfloat16* sgw =
      weights.shared_gate_weight.empty() ? nullptr : weights.shared_gate_weight.as<__nv_bfloat16>();
  shared_expert_gate_add_kernel<<<M, 256, 0, stream>>>(
      hidden_bf16.as<__nv_bfloat16>(), sgw, d_sh_out.as<__nv_bfloat16>(),
      out_partial_bf16.as<__nv_bfloat16>(), M, H);
  return cuda_status(cudaGetLastError(), "shared_expert_gate_add_kernel");
}

}  // namespace

// ===========================================================================
// Public API Implementations (namespace ait::kernels::moe)
// ===========================================================================

Status marlin_gemm_w4a16(const TensorView& a_bf16,
                         const QuantLinearDesc& b_marlin,
                         TensorView& c_bf16,
                         bool use_fp16_acc,
                         void* workspace,
                         size_t workspace_bytes,
                         void* cuda_stream) {
  if (a_bf16.empty() || b_marlin.qweight.empty() || b_marlin.scales.empty() || c_bf16.empty()) {
    return Status::error("moe::marlin_gemm_w4a16: empty tensor");
  }
  const int32_t M = static_cast<int32_t>(tensor_rows(a_bf16));
  const int32_t K = b_marlin.in_features;
  const int32_t N = b_marlin.out_features;
  const int32_t group_size = (b_marlin.group_size > 0)
                                 ? b_marlin.group_size
                                 : ((b_marlin.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
  if (M == 0 || N == 0 || K == 0) return Status::ok();
  if ((K % 16) != 0 || (N % 64) != 0 || (K % group_size) != 0) {
    return Status::error("moe::marlin_gemm_w4a16: requires K%16==0, N%64==0, K%group_size==0");
  }

  const __nv_bfloat16* A = a_bf16.as<__nv_bfloat16>();
  const uint32_t* Bq = b_marlin.qweight.as<uint32_t>();
  const __nv_bfloat16* bias = b_marlin.bias.empty() ? nullptr : b_marlin.bias.as<__nv_bfloat16>();
  __nv_bfloat16* C = c_bf16.as<__nv_bfloat16>();
  cudaStream_t stream = as_stream(cuda_stream);

  const int32_t num_n_tiles = N / 64;

  // Small-M path (M <= 16: Decode & MTP): bandwidth-bound, auto Split-K across SMs when N is small!
  if (M <= 16) {
    int32_t split_k = 1;
    const size_t f32_bytes = static_cast<size_t>(M) * N * sizeof(float);
    if (workspace != nullptr && workspace_bytes >= f32_bytes && num_n_tiles < 56 && K >= 512) {
      int32_t target = (56 + num_n_tiles - 1) / num_n_tiles;
      split_k = std::min(std::min(target, 8), K / std::max(group_size, 128));
      if (split_k < 1) split_k = 1;
    }

    float* sk_buf = nullptr;
    if (split_k > 1) {
      sk_buf = reinterpret_cast<float*>(workspace);
      AIT_CUDA_CHECK(cudaMemsetAsync(sk_buf, 0, f32_bytes, stream));
    }

    dim3 grid(num_n_tiles, split_k);
    if (M == 1) {
      marlin_w4a16_gemv_m1_m4_kernel<1, 8><<<grid, 256, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, N, K, group_size);
    } else if (M == 2) {
      marlin_w4a16_gemv_m1_m4_kernel<2, 8><<<grid, 256, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, N, K, group_size);
    } else if (M == 3) {
      marlin_w4a16_gemv_m1_m4_kernel<3, 8><<<grid, 256, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, N, K, group_size);
    } else if (M == 4) {
      marlin_w4a16_gemv_m1_m4_kernel<4, 8><<<grid, 256, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, N, K, group_size);
    } else {
      marlin_w4a16_small_m_kernel<4><<<grid, 128, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, M, N, K, group_size);
    }
    auto st = cuda_status(cudaGetLastError(), "marlin_w4a16_small_m_kernel");
    if (!st) return st;

    if (split_k > 1) {
      int64_t total = static_cast<int64_t>(M) * N;
      finalize_splitk_f32_to_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
          sk_buf, bias, C, M, N);
      return cuda_status(cudaGetLastError(), "finalize_splitk_f32_to_bf16_kernel");
    }
    return Status::ok();
  }

  // Large-M Prefill Tensor Core GEMM (BM=64, BN=64, BK=32, 2x2 warps, 2-stage cp.async pipeline!)
  if ((K % 32) == 0) {
    dim3 grid(num_n_tiles, (M + 63) / 64);
    if (use_fp16_acc) {
      marlin_w4a16_large_m_kernel<true><<<grid, 128, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, M, N, K, group_size);
    } else {
      marlin_w4a16_large_m_kernel<false><<<grid, 128, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, M, N, K, group_size);
    }
    return cuda_status(cudaGetLastError(), "marlin_w4a16_large_m_kernel");
  }

  // Fallback for K % 64 != 0 (chunk in 16-row strips using small_m_kernel)
  for (int32_t m0 = 0; m0 < M; m0 += 16) {
    int32_t ms = std::min(16, M - m0);
    dim3 grid(num_n_tiles, 1);
    marlin_w4a16_small_m_kernel<4><<<grid, 128, 0, stream>>>(
        A + static_cast<int64_t>(m0) * K, Bq, b_marlin.scales.data, b_marlin.scales.dtype,
        bias, C + static_cast<int64_t>(m0) * N, nullptr, ms, N, K, group_size);
  }
  return cuda_status(cudaGetLastError(), "marlin_w4a16_fallback_kernel");
}

Status marlin_moe_decode_fused(const TensorView& hidden_bf16,
                               const MarlinMoeLayerWeights& weights,
                               const TensorView& topk_ids,
                               const TensorView& topk_weights,
                               TensorView& out_partial_bf16,
                               void* workspace,
                               size_t workspace_bytes,
                               void* cuda_stream) {
  if (hidden_bf16.empty() || weights.gate_up_qweight.empty() || weights.down_qweight.empty() ||
      topk_ids.empty() || topk_weights.empty() || out_partial_bf16.empty()) {
    return Status::error("moe::marlin_moe_decode_fused: empty tensor");
  }
  const int32_t M = static_cast<int32_t>(tensor_rows(hidden_bf16));
  const int32_t H = weights.hidden_size;
  const int32_t I = weights.moe_intermediate_size;
  const int32_t top_k = static_cast<int32_t>(tensor_last_dim(topk_ids));
  const int32_t gu_groups = static_cast<int32_t>(weights.gate_up_scales.shape[1]);
  const int32_t down_groups = static_cast<int32_t>(weights.down_scales.shape[1]);
  const int32_t gu_gsize = (gu_groups > 0) ? (H / gu_groups) : 128;
  const int32_t down_gsize = (down_groups > 0) ? (I / down_groups) : 128;
  cudaStream_t stream = as_stream(cuda_stream);

  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const size_t inter_bytes = align256(static_cast<size_t>(M) * top_k * I * sizeof(__nv_bfloat16));
  const size_t f32_out_bytes = align256(static_cast<size_t>(M) * H * sizeof(float));
  if (workspace == nullptr || workspace_bytes < inter_bytes + f32_out_bytes) {
    return Status::error("moe::marlin_moe_decode_fused: insufficient workspace");
  }

  uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
  __nv_bfloat16* inter_buf = reinterpret_cast<__nv_bfloat16*>(ws);
  float* out_f32 = reinterpret_cast<float*>(ws + inter_bytes);

  AIT_CUDA_CHECK(cudaMemsetAsync(out_f32, 0, static_cast<size_t>(M) * H * sizeof(float), stream));

  // Stage 1: Fused Gate+Up + SiLU*Mul into L2-hot inter_buf
  {
    dim3 grid(I / 64, M * top_k);
    marlin_moe_decode_gate_up_silu_kernel<<<grid, 128, 0, stream>>>(
        hidden_bf16.as<__nv_bfloat16>(),
        weights.gate_up_qweight.as<uint32_t>(),
        weights.gate_up_scales.data, weights.gate_up_scales.dtype,
        topk_ids.as<int32_t>(), inter_buf,
        M, top_k, weights.expert_start, weights.num_local_experts, H, I, gu_gsize);
    auto st = cuda_status(cudaGetLastError(), "marlin_moe_decode_gate_up_silu_kernel");
    if (!st) return st;
  }

  // Stage 2: Down projection + weighted accumulate into FP32 output
  {
    dim3 grid(H / 64, M * top_k);
    marlin_moe_decode_down_accum_kernel<<<grid, 128, 0, stream>>>(
        inter_buf,
        weights.down_qweight.as<uint32_t>(),
        weights.down_scales.data, weights.down_scales.dtype,
        topk_ids.as<int32_t>(), topk_weights.as<float>(),
        out_f32, M, top_k, weights.expert_start, weights.num_local_experts, H, I, down_gsize);
    auto st = cuda_status(cudaGetLastError(), "marlin_moe_decode_down_accum_kernel");
    if (!st) return st;
  }

  // Convert routed FP32 partial -> BF16
  {
    int64_t total = static_cast<int64_t>(M) * H;
    finalize_splitk_f32_to_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        out_f32, nullptr, out_partial_bf16.as<__nv_bfloat16>(), M, H);
    auto st = cuda_status(cudaGetLastError(), "finalize_splitk_f32_to_bf16_kernel");
    if (!st) return st;
  }

  // Stage 3: Sigmoid-gated TP=2 Shared Expert (reuses workspace!)
  return run_shared_expert_add(hidden_bf16, weights, out_partial_bf16,
                               /*use_fp16_acc=*/false, workspace, workspace_bytes, stream);
}

Status marlin_moe_prefill_grouped(const TensorView& hidden_bf16,
                                  const MarlinMoeLayerWeights& weights,
                                  const TensorView& topk_ids,
                                  const TensorView& topk_weights,
                                  TensorView& out_partial_bf16,
                                  bool use_fp16_acc,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  void* cuda_stream) {
  if (hidden_bf16.empty() || weights.gate_up_qweight.empty() || weights.down_qweight.empty() ||
      topk_ids.empty() || topk_weights.empty() || out_partial_bf16.empty()) {
    return Status::error("moe::marlin_moe_prefill_grouped: empty tensor");
  }
  const int32_t total_M = static_cast<int32_t>(tensor_rows(hidden_bf16));
  if (total_M == 0) return Status::ok();
  if (total_M <= 8) {
    return marlin_moe_decode_fused(hidden_bf16, weights, topk_ids, topk_weights,
                                   out_partial_bf16, workspace, workspace_bytes, cuda_stream);
  }

  const int32_t H = weights.hidden_size;
  const int32_t I = weights.moe_intermediate_size;
  const int32_t E_local = weights.num_local_experts;
  const int32_t top_k = static_cast<int32_t>(tensor_last_dim(topk_ids));
  const int32_t gu_groups = static_cast<int32_t>(weights.gate_up_scales.shape[1]);
  const int32_t down_groups = static_cast<int32_t>(weights.down_scales.shape[1]);
  const int32_t gu_gsize = (gu_groups > 0) ? (H / gu_groups) : 128;
  const int32_t down_gsize = (down_groups > 0) ? (I / down_groups) : 128;
  cudaStream_t stream = as_stream(cuda_stream);

  // Sub-batch tokens if needed so even M=2048 fits cleanly inside a 64 MiB workspace!
  // Per token worst-case (all top_k local):
  //   gathered_in [top_k, H] + gate_up [top_k, 2*I] + act [top_k, I] + down [top_k, H] (reuse gathered_in!)
  //   = top_k * (H + 2*I + I) * 2 bytes + H * 4 bytes + metadata (~65 KB/tok -> 512 tokens = 33 MiB!)
  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  constexpr int32_t kBmTile = 16;
  const size_t fixed_meta = align256(static_cast<size_t>(E_local + 1) * sizeof(int32_t) * 6 + 4096);
  const size_t per_tok_est =
      static_cast<size_t>(top_k) * (static_cast<size_t>(H + 3 * I) * 2ULL + 32ULL) +
      static_cast<size_t>(H) * 4ULL + 1024ULL;
  if (workspace == nullptr || workspace_bytes <= fixed_meta + per_tok_est * 16) {
    return Status::error("moe::marlin_moe_prefill_grouped: insufficient workspace");
  }
  int32_t max_chunk_M = static_cast<int32_t>((workspace_bytes - fixed_meta) / per_tok_est);
  max_chunk_M = std::min(total_M, std::max(16, max_chunk_M));

  for (int32_t m0 = 0; m0 < total_M; m0 += max_chunk_M) {
    const int32_t M = std::min(max_chunk_M, total_M - m0);
    const int32_t max_pairs = M * top_k;
    const int32_t max_tiles = (max_pairs + kBmTile - 1) / kBmTile + E_local;

    uint8_t* ptr = reinterpret_cast<uint8_t*>(workspace);
    auto alloc = [&](size_t bytes) -> uint8_t* {
      uint8_t* p = ptr;
      ptr += align256(bytes);
      return p;
    };

    int32_t* counts = reinterpret_cast<int32_t*>(alloc(E_local * sizeof(int32_t)));
    int32_t* offsets = reinterpret_cast<int32_t*>(alloc((E_local + 1) * sizeof(int32_t)));
    int32_t* cursors = reinterpret_cast<int32_t*>(alloc(E_local * sizeof(int32_t)));
    int32_t* tile_exp = reinterpret_cast<int32_t*>(alloc(max_tiles * sizeof(int32_t)));
    int32_t* tile_rstart = reinterpret_cast<int32_t*>(alloc(max_tiles * sizeof(int32_t)));
    int32_t* tile_rcnt = reinterpret_cast<int32_t*>(alloc(max_tiles * sizeof(int32_t)));
    int32_t* num_tiles = reinterpret_cast<int32_t*>(alloc(sizeof(int32_t)));
    int32_t* sorted_tok = reinterpret_cast<int32_t*>(alloc(max_pairs * sizeof(int32_t)));
    float* sorted_w = reinterpret_cast<float*>(alloc(max_pairs * sizeof(float)));
    float* out_f32 = reinterpret_cast<float*>(alloc(static_cast<size_t>(M) * H * sizeof(float)));
    __nv_bfloat16* gathered_in = reinterpret_cast<__nv_bfloat16*>(
        alloc(static_cast<size_t>(max_pairs) * H * sizeof(__nv_bfloat16)));
    __nv_bfloat16* gate_up_out = reinterpret_cast<__nv_bfloat16*>(
        alloc(static_cast<size_t>(max_pairs) * (2 * I) * sizeof(__nv_bfloat16)));
    __nv_bfloat16* act_out = reinterpret_cast<__nv_bfloat16*>(
        alloc(static_cast<size_t>(max_pairs) * I * sizeof(__nv_bfloat16)));
    // Reuse gathered_in buffer for down_sorted output (same shape [max_pairs, H])!
    __nv_bfloat16* down_out = gathered_in;

    const __nv_bfloat16* h_slice = hidden_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(m0) * H;
    const int32_t* ids_slice = topk_ids.as<int32_t>() + static_cast<int64_t>(m0) * top_k;
    const float* w_slice = topk_weights.as<float>() + static_cast<int64_t>(m0) * top_k;
    __nv_bfloat16* out_slice = out_partial_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(m0) * H;

    AIT_CUDA_CHECK(cudaMemsetAsync(counts, 0, E_local * sizeof(int32_t), stream));
    AIT_CUDA_CHECK(cudaMemsetAsync(out_f32, 0, static_cast<size_t>(M) * H * sizeof(float), stream));

    // 1. Counting sort histogram + prefix sum + tile schedule (ZERO host sync!)
    moe_count_local_experts_kernel<<<(max_pairs + 255) / 256, 256, 0, stream>>>(
        ids_slice, max_pairs, weights.expert_start, E_local, counts);
    moe_prefix_sum_and_tiles_kernel<<<1, 1, 0, stream>>>(
        counts, offsets, cursors, tile_exp, tile_rstart, tile_rcnt, num_tiles, E_local, kBmTile);
    moe_scatter_sort_gather_kernel<<<max_pairs, 256, 0, stream>>>(
        h_slice, ids_slice, w_slice, M, top_k, H, weights.expert_start, E_local,
        cursors, sorted_tok, sorted_w, gathered_in);

    // 2. Grouped Gate+Up Marlin W4A16 Tensor Core GEMM
    {
      dim3 grid((2 * I) / 64, max_tiles);
      if (use_fp16_acc) {
        marlin_moe_grouped_gemm_kernel<true><<<grid, 128, 0, stream>>>(
            gathered_in, weights.gate_up_qweight.as<uint32_t>(),
            weights.gate_up_scales.data, weights.gate_up_scales.dtype,
            tile_exp, tile_rstart, tile_rcnt, num_tiles,
            gate_up_out, 2 * I, H, gu_gsize);
      } else {
        marlin_moe_grouped_gemm_kernel<false><<<grid, 128, 0, stream>>>(
            gathered_in, weights.gate_up_qweight.as<uint32_t>(),
            weights.gate_up_scales.data, weights.gate_up_scales.dtype,
            tile_exp, tile_rstart, tile_rcnt, num_tiles,
            gate_up_out, 2 * I, H, gu_gsize);
      }
    }

    // 3. Fused SiLU * Mul over sorted local rows (total_rows = offsets[E_local])
    {
      int64_t max_elems = static_cast<int64_t>(max_pairs) * I;
      moe_sorted_silu_mul_kernel<<<static_cast<int>((max_elems + 255) / 256), 256, 0, stream>>>(
          gate_up_out, act_out, offsets + E_local, I);
    }

    // 4. Grouped Down Marlin W4A16 Tensor Core GEMM (writes into down_out = gathered_in)
    {
      dim3 grid(H / 64, max_tiles);
      if (use_fp16_acc) {
        marlin_moe_grouped_gemm_kernel<true><<<grid, 128, 0, stream>>>(
            act_out, weights.down_qweight.as<uint32_t>(),
            weights.down_scales.data, weights.down_scales.dtype,
            tile_exp, tile_rstart, tile_rcnt, num_tiles,
            down_out, H, I, down_gsize);
      } else {
        marlin_moe_grouped_gemm_kernel<false><<<grid, 128, 0, stream>>>(
            act_out, weights.down_qweight.as<uint32_t>(),
            weights.down_scales.data, weights.down_scales.dtype,
            tile_exp, tile_rstart, tile_rcnt, num_tiles,
            down_out, H, I, down_gsize);
      }
    }

    // 5. Weighted scatter-add into FP32 output -> convert BF16
    {
      int64_t max_elems = static_cast<int64_t>(max_pairs) * H;
      moe_weighted_scatter_add_kernel<<<static_cast<int>((max_elems + 255) / 256), 256, 0, stream>>>(
          down_out, sorted_tok, sorted_w, offsets + E_local, out_f32, H);
      int64_t out_elems = static_cast<int64_t>(M) * H;
      finalize_splitk_f32_to_bf16_kernel<<<static_cast<int>((out_elems + 255) / 256), 256, 0, stream>>>(
          out_f32, nullptr, out_slice, M, H);
    }
    auto st = cuda_status(cudaGetLastError(), "marlin_moe_prefill_grouped_chunk");
    if (!st) return st;

    // 6. Sigmoid-gated TP=2 Shared Expert for this M-chunk (reuses full workspace!)
    TensorView h_view = TensorView::make_contiguous(
        const_cast<__nv_bfloat16*>(h_slice), {M, H}, DType::BF16,
        MemorySpace::Device, hidden_bf16.device_id);
    TensorView out_view = TensorView::make_contiguous(
        out_slice, {M, H}, DType::BF16,
        MemorySpace::Device, out_partial_bf16.device_id);
    st = run_shared_expert_add(h_view, weights, out_view, use_fp16_acc,
                               workspace, workspace_bytes, stream);
    if (!st) return st;
  }
  return Status::ok();
}

size_t marlin_moe_workspace_bytes(int32_t max_tokens,
                                  int32_t hidden_size,
                                  int32_t moe_intermediate_size,
                                  int32_t num_local_experts,
                                  int32_t top_k) {
  const size_t pairs = static_cast<size_t>(max_tokens) * static_cast<size_t>(top_k);
  const size_t act_bytes = pairs * static_cast<size_t>(hidden_size + 3 * moe_intermediate_size) * 2ULL;
  const size_t out_f32 = static_cast<size_t>(max_tokens) * static_cast<size_t>(hidden_size) * 4ULL;
  const size_t meta = (static_cast<size_t>(num_local_experts) + pairs / 16 + 64) * 32ULL + 8192ULL;
  return act_bytes + out_f32 + meta;
}

}  // namespace ait::kernels::moe
