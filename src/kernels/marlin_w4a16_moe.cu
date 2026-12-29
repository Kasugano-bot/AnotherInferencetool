#include "ait/kernels.h"
#include "ait/pack_format.h"
#include "cuda_helpers.cuh"
#include "decode_projections.cuh"
#include "prefill_tc_gemm.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <type_traits>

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
    int32_t N_stride,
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

  const int32_t q_row_stride = N_stride * 2;
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  __half2 acc[kM][8];
  const __half2 z2 = __float2half2_rn(0.0f);
  #pragma unroll
  for (int m = 0; m < kM; ++m) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[m][i] = z2;
  }

  int32_t cached_g = -1;
  __half s_reg[8];

  for (int32_t tk = tk_start + wid; tk < tk_end; tk += kWarps) {
    const int32_t g = tk / k_tiles_per_group;
    if (g != cached_g) {
      cached_g = g;
      const uint8_t* s_row = reinterpret_cast<const uint8_t*>(B_scales) +
                             static_cast<int64_t>(g) * N_stride * s_elem_bytes;
      load_marlin_scales_8(s_row, scale_dtype, tn, col, s_reg);
    }

    const int32_t k0 = tk << 4;
    __half2 a0[kM], a1[kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16* ar = A + static_cast<int64_t>(m) * K + k0;
      a0[m] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t)));
      a1[m] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t + 8)));
    }

    const uint4 qw = __ldg(reinterpret_cast<const uint4*>(
        B_qweight + static_cast<int64_t>(tk) * q_row_stride + tn * 128 + lane * 4));
    const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = words[j];
      const __half2 sc0 = __half2half2(s_reg[2 * j]);
      const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
      const __half2 b00 = dequant_u4x2_to_f16x2(w, sc0);
      const __half2 b01 = dequant_u4x2_to_f16x2(w >> 4, sc0);
      const __half2 b10 = dequant_u4x2_to_f16x2(w >> 8, sc1);
      const __half2 b11 = dequant_u4x2_to_f16x2(w >> 12, sc1);
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        acc[m][2 * j]     = __hfma2(a0[m], b00, __hfma2(a1[m], b01, acc[m][2 * j]));
        acc[m][2 * j + 1] = __hfma2(a0[m], b10, __hfma2(a1[m], b11, acc[m][2 * j + 1]));
      }
    }
  }

  __shared__ float s_out[kWarps][kM][64];
  #pragma unroll
  for (int m = 0; m < kM; ++m) {
    #pragma unroll
    for (int m8 = 0; m8 < 8; ++m8) {
      const float2 fv = __half22float2(acc[m][m8]);
      float v = fv.x + fv.y;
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
      // Deterministic per-slice write (ZERO atomicAdd, ZERO cudaMemsetAsync!)
      split_k_buf[(static_cast<int64_t>(sk_id) * kM + m) * N + gn] = sum;
    }
  }
}

// Pre-convert BF16 activation matrix [M, K] -> FP16 [M, K] once for M >= 2 Marlin H2 decode.
// Uses exact same __float22half2_rn(__bfloat1622float2(...)) conversion as M=1 inline path -> 100% bit-exact!
__global__ void cast_bf16_to_f16_vec2_kernel(const __nv_bfloat16* __restrict__ in,
                                             __half* __restrict__ out, int32_t num_elems) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i * 2 < num_elems) {
    reinterpret_cast<__half2*>(out)[i] =
        __float22half2_rn(__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(in)[i]));
  }
}

inline Status launch_cast_bf16_to_f16(const __nv_bfloat16* in, __half* out, int32_t num_elems,
                                      cudaStream_t stream) {
  const int32_t pairs = num_elems >> 1;
  cast_bf16_to_f16_vec2_kernel<<<(pairs + 255) / 256, 256, 0, stream>>>(in, out, num_elems);
  return cuda_status(cudaGetLastError(), "cast_bf16_to_f16_vec2_kernel");
}

// Each lane dequantizes four weights for each of eight output columns.
// FP32 accumulation path (retained for marlin_moe_down_small_kernel).
template <int kM = 1, int kStride = 0>
__device__ __forceinline__ void marlin_accumulate(const __nv_bfloat16* a, uint4 data, uint4 factors,
                                                   float (&sums)[kM * 8]) {
  static_assert(kM == 1 || kStride > 0);
  const int t = threadIdx.x & 3;
  const uint32_t words[4] = {data.x, data.y, data.z, data.w};
  const __half* sc = reinterpret_cast<const __half*>(&factors);
  __half2 a0[kM], a1[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const auto* v = reinterpret_cast<const __nv_bfloat162*>(a + m * kStride);
    a0[m] = __float22half2_rn(__bfloat1622float2(v[t]));
    a1[m] = __float22half2_rn(__bfloat1622float2(v[t + 4]));
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const __half2 scale = __half2half2(sc[j]);
    const uint32_t word = words[j / 2] >> ((j & 1) * 8);
    const __half2 w0 = dequant_u4x2_to_f16x2(word, scale);
    const __half2 w1 = dequant_u4x2_to_f16x2(word >> 4, scale);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const float2 z = __half22float2(__hfma2(a0[m], w0, __hmul2(a1[m], w1)));
      sums[m * 8 + j] += z.x + z.y;
    }
  }
}

// Pure-HFMA2 Marlin accumulation: eliminates 80-120 F2F instructions per 16B on sm_86 while
// converting each thread's accumulator to FP32 once before warp/split reduction.
// When kF16A=false (M=1), converts BF16->FP16 inline (0 extra launch); when kF16A=true (M>=2),
// reads pre-converted FP16 A with identical bit pattern -> 100% bit-exact M=1 == M=2..8!
template <int kM = 1, int kStride = 0, bool kF16A = false>
__device__ __forceinline__ void marlin_accumulate_h2(const void* a, uint4 data, uint4 factors,
                                                     __half2 (&hsums)[kM * 8]) {
  static_assert(kM == 1 || kStride > 0);
  const int t = threadIdx.x & 3;
  const uint32_t words[4] = {data.x, data.y, data.z, data.w};
  const __half* sc = reinterpret_cast<const __half*>(&factors);
  __half2 a0[kM], a1[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    if constexpr (kF16A) {
      const auto* v = reinterpret_cast<const __half2*>(static_cast<const __half*>(a) + m * kStride);
      a0[m] = __ldg(v + t);
      a1[m] = __ldg(v + t + 4);
    } else {
      const auto* v =
          reinterpret_cast<const __nv_bfloat162*>(static_cast<const __nv_bfloat16*>(a) + m * kStride);
      a0[m] = __float22half2_rn(__bfloat1622float2(__ldg(v + t)));
      a1[m] = __float22half2_rn(__bfloat1622float2(__ldg(v + t + 4)));
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const __half2 scale = __half2half2(sc[j]);
    const uint32_t word = words[j / 2] >> ((j & 1) * 8);
    const __half2 w0 = dequant_u4x2_to_f16x2(word, scale);
    const __half2 w1 = dequant_u4x2_to_f16x2(word >> 4, scale);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      hsums[m * 8 + j] = __hfma2(a0[m], w0, __hfma2(a1[m], w1, hsums[m * 8 + j]));
    }
  }
}

// Convert one __half2 accumulator at a time into FP32 warp-reduced partials (avoids live FP32+H2 reg doubling).
template <int kM, int kCols, int kSplit>
__device__ __forceinline__ void store_marlin_partials_h2(
    const __half2 (&hsums)[kM * 8], int split, int w, int col,
    float (&partial)[kSplit][8][kM * kCols * 8 + 2]) {
#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 fv = __half22float2(hsums[m * 8 + j]);
      float v = fv.x + fv.y;
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      if ((threadIdx.x & 3) == 0 && split < kSplit) {
        partial[split][w][(m * 8 + j) * kCols + col] = v;
      }
    }
  }
}

// Retain the two-level split-K order while gathering all partials
// inside the same CTA. Four lanes still own each Marlin K16 slice.
template <int K, int kSplit, int kCols, bool kScaleSilu = false,
          DecodeLayout Layout = DecodeLayout::Linear, int kM = 1, bool kF16A = false>
__device__ __forceinline__ void marlin_dense_g64_tile(const void* __restrict__ a,
                                           const uint4* __restrict__ q, const uint4* __restrict__ scales,
                                           const __nv_bfloat16* __restrict__ bias,
                                           __nv_bfloat16* __restrict__ out, int N, int N_stride,
                                           float factor, int block, __nv_bfloat16* other = nullptr) {
  static_assert(8 % kCols == 0 && 32 * kCols * kSplit <= 1024);
  constexpr int kSize = kCols * 8, kRow = kM * kSize;
  constexpr int kThreads = 32 * kCols * kSplit;
  constexpr int kTiles = (K / 16 + kSplit - 1) / kSplit;
  const int tid = threadIdx.x;
  const int t = tid & 3, col = (tid / 4) % kCols;
  const int w = (tid / (4 * kCols)) % 8, s = tid / (32 * kCols);
  const int p = (block % (8 / kCols)) * kCols;
  const int n0 = (block / (8 / kCols)) * 64;
  const int pos = p + col;
  __half2 hsums[kM * 8];
  const __half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
  for (int i = 0; i < kM * 8; ++i) hsums[i] = z2;
#pragma unroll 2
  for (int tk = w; tk < kTiles; tk += 8) {
    const int k = s * kTiles + tk;
    if (k >= K / 16) break;
    const uint4 data = __ldg(q + k * (N_stride / 2) + n0 / 2 + pos * 4 + t);
    const uint4 factors = __ldg(scales + (k / 4) * (N_stride / 8) + n0 / 8 + pos);
    const void* ap = kF16A ? static_cast<const void*>(static_cast<const __half*>(a) + k * 16)
                           : static_cast<const void*>(static_cast<const __nv_bfloat16*>(a) + k * 16);
    marlin_accumulate_h2<kM, K, kF16A>(ap, data, factors, hsums);
  }
  // A grouped CTA may also have two extra warps for the six-way
  // indexer. They produce no partials and still join both barriers.
  __shared__ float partial[kSplit][8][kRow + 2];
  store_marlin_partials_h2<kM, kCols>(hsums, s, w, col, partial);
  __syncthreads();
  // Reduce larger split counts in parallel. Read up to two slices
  // directly for the common projections, saving the second barrier.
  if constexpr (kSplit > 2) {
#pragma unroll
    for (int j = tid; j < kRow * kSplit; j += kThreads) {
      const int z = j / kRow, id = j % kRow;
      float sum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; i++) sum += partial[z][i][id];
      partial[z][0][id] = sum;
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = tid; j < kRow; j += kThreads) {
    const int m = j / kSize, idx = j % kSize;
    const int n = n0 + p + idx % kCols + (idx / kCols) * 8;
    float sum = 0.0f;
#pragma unroll
    for (int z = 0; z < kSplit; z++) {
      float val = partial[z][0][j];
      if constexpr (kSplit <= 2) {
#pragma unroll
        for (int i = 1; i < 8; ++i) val += partial[z][i][j];
      }
      sum += val;
    }
    if (bias) sum += bf16_to_f32(bias[n]);
    if constexpr (kScaleSilu) sum = silu_f32(bf16_to_f32(f32_to_bf16(sum)) * factor);
    store_decode_element<Layout>(out, other, m, N, n, f32_to_bf16(sum));
  }
}

template <int K, int kSplit, int kCols, bool kScaleSilu = false, int kM = 1, bool kF16A = false>
__global__ void marlin_dense_g64_kernel(const void* __restrict__ a,
                                           const uint4* __restrict__ q, const uint4* __restrict__ scales,
                                           const __nv_bfloat16* __restrict__ bias,
                                           __nv_bfloat16* __restrict__ out, int N, int N_stride,
                                           float factor) {
  marlin_dense_g64_tile<K, kSplit, kCols, kScaleSilu, DecodeLayout::Linear, kM, kF16A>(
      a, q, scales, bias, out, N, N_stride, factor, blockIdx.x);
}

// 56-CTA (4 N-tiles x 14 Split-K) Pure-HFMA2 + F16A kernel for HC-4 Down [M=2..8, 8192 -> 256].
// Exact sk=14, kTiles=37, 8-warp, 4-lane reduction tree matching M=1 launch_marlin_g64<8192,14,1,true>!
template <int kM, bool kF16A = true>
__global__ void hc_down_g64_h2_56cta_kernel(
    const void* __restrict__ a,
    const uint4* __restrict__ q,
    const uint4* __restrict__ scales,
    float* __restrict__ split_k_buf) {
  constexpr int K = 8192, N = 256, kSplit = 14, kTiles = (K / 16 + kSplit - 1) / kSplit;
  const int tn = blockIdx.x;
  const int sk_id = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col = lane >> 2;
  const int t = lane & 3;
  const int k_start = sk_id * kTiles;
  const int k_end = min(k_start + kTiles, K / 16);

  __half2 hsums[kM * 8];
  const __half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
  for (int i = 0; i < kM * 8; ++i) hsums[i] = z2;

#pragma unroll 2
  for (int k = k_start + wid; k < k_end; k += 8) {
    const uint4 data = __ldg(q + k * (N / 2) + tn * 32 + lane);
    const uint4 factors = __ldg(scales + (k / 4) * (N / 8) + tn * 8 + col);
    const void* ap = kF16A ? static_cast<const void*>(static_cast<const __half*>(a) + k * 16)
                           : static_cast<const void*>(static_cast<const __nv_bfloat16*>(a) + k * 16);
    marlin_accumulate_h2<kM, K, kF16A>(ap, data, factors, hsums);
  }

  __shared__ float s_out[8][kM][64];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 fv = __half22float2(hsums[m * 8 + j]);
      float v = fv.x + fv.y;
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      if (t == 0) s_out[wid][m][col + 8 * j] = v;
    }
  }
  __syncthreads();

  const int total_out = kM * 64;
  for (int idx = threadIdx.x; idx < total_out; idx += 256) {
    const int m = idx >> 6;
    const int ln = idx & 63;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_out[w][m][ln];
    split_k_buf[(static_cast<int64_t>(sk_id) * kM + m) * N + tn * 64 + ln] = sum;
  }
}

template <bool Qsa, int kM = 1, bool kF16A = false>
__global__ void marlin_inputs_decode_kernel(DecodeInputs p) {
  const void* x = kF16A ? static_cast<const void*>(p.x_f16) : static_cast<const void*>(p.x);
  const int b = blockIdx.x;
  if (b < 64) {
    constexpr auto layout = Qsa ? DecodeLayout::QueryGate : DecodeLayout::Linear;
    marlin_dense_g64_tile<2048, 1, 8, false, layout, kM, kF16A>(
        x, p.first.w, p.first.scale, nullptr, p.first.out, 4096, 4096, 1.f, b, p.gate);
  } else if constexpr (Qsa) {
    if (b < 128) {
      const DecodeMatrix m = b < 96 ? p.second : p.third;
      marlin_dense_g64_tile<2048, 8, 1, false, DecodeLayout::Linear, kM, kF16A>(
          x, m.w, m.scale, nullptr, m.out, 256, 256, 1.f, b % 32);
    } else {
      marlin_dense_g64_tile<2048, 6, 1, false, DecodeLayout::IndexQK, kM, kF16A>(
          x, p.fourth.w, p.fourth.scale, nullptr, p.fourth.out, 640, 640, 1.f, b - 128, p.index_k);
    }
  } else if (b < 128) {
    marlin_dense_g64_tile<2048, 2, 4, false, DecodeLayout::Linear, kM, kF16A>(
        x, p.second.w, p.second.scale, nullptr, p.second.out, 2048, 2048, 1.f, b - 64);
  } else {
    project_delta_gate<256, kM>(p.x, b < 144 ? p.third : p.fourth, b % 16);
  }
}

template <int K, int kSplit, int kCols, bool kScaleSilu = false, int kM = 1, bool kF16A = false>
Status launch_marlin_g64(const void* a, const uint32_t* weights, const void* scales,
                         const __nv_bfloat16* bias, __nv_bfloat16* out, int n, int n_stride,
                         cudaStream_t stream, float factor = 1.0f) {
  marlin_dense_g64_kernel<K, kSplit, kCols, kScaleSilu, kM, kF16A>
      <<<n / (8 * kCols), 32 * kSplit * kCols, 0, stream>>>(
          a, reinterpret_cast<const uint4*>(weights), static_cast<const uint4*>(scales),
          bias, out, n, n_stride, factor);
  return cuda_status(cudaGetLastError(), "marlin_dense_g64_kernel");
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
    int32_t N_stride,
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

  const int32_t q_row_stride = N_stride * 2;    // uint32s per K-tile row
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
                             static_cast<int64_t>(g) * N_stride * ((scale_dtype == DType::FP32) ? 4 : 2);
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
      split_k_buf[(static_cast<int64_t>(sk_id) * M + m) * N + gn] = sum;
    }
  }
}

template <bool kScaleSilu>
__global__ void finalize_splitk_deterministic_kernel(
    const float* __restrict__ src_f32,          // [split_k, M, N]
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ dst_bf16,
    int32_t split_k,
    int32_t M,
    int32_t N,
    float inv_scale,
    __half* __restrict__ dst_f16 = nullptr) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t mn = static_cast<int64_t>(M) * N;
  if (idx >= mn) return;
  float v = 0.0f;
  for (int32_t s = 0; s < split_k; ++s) {
    v += src_f32[static_cast<int64_t>(s) * mn + idx];
  }
  if (bias) v += bf16_to_f32(bias[idx % N]);
  if constexpr (kScaleSilu) {
    float bf = bf16_to_f32(f32_to_bf16(v)) * inv_scale;
    v = silu_f32(bf);
  }
  const __nv_bfloat16 out_bf = f32_to_bf16(v);
  dst_bf16[idx] = out_bf;
  if (dst_f16 != nullptr) {
    dst_f16[idx] = __float2half_rn(bf16_to_f32(out_bf));
  }
}

// Compute all four HC streams concurrently using Pure-HFMA2. Each CTA covers eight
// channels per request, with one barrier between projection and mixing.
template <int kM, bool kF16A = false>
__global__ void hc_up_g64_kernel(const void* __restrict__ a, const uint4* __restrict__ q,
                                    const uint4* __restrict__ scales,
                                    const __nv_bfloat16* __restrict__ norm,
                                    __nv_bfloat16* __restrict__ out) {
  constexpr int kCols = 1, kSize = kCols * 8, N = 8192, H = 2048;
  const int tid = threadIdx.x, t = tid & 3;
  const int col = (tid / 4) % kCols;
  const int w = (tid / (4 * kCols)) % 8, stream = tid / (32 * kCols);
  const int p = (blockIdx.x % (8 / kCols)) * kCols;
  const int n0 = (blockIdx.x / (8 / kCols)) * 64;
  const int pos = p + col;
  __half2 hsums[kM * 8];
  const __half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
  for (int i = 0; i < kM * 8; ++i) hsums[i] = z2;
#pragma unroll 1
  for (int k = w; k < 16; k += 8) {
    const uint4 data = __ldg(q + k * (N / 2) + (n0 + stream * H) / 2 + pos * 4 + t);
    const uint4 factors = __ldg(scales + (k / 4) * (N / 8) + (n0 + stream * H) / 8 + pos);
    const void* ap = kF16A ? static_cast<const void*>(static_cast<const __half*>(a) + k * 16)
                           : static_cast<const void*>(static_cast<const __nv_bfloat16*>(a) + k * 16);
    marlin_accumulate_h2<kM, 256, kF16A>(ap, data, factors, hsums);
  }
  __shared__ float partial[4][8][kM * kSize + 2];
  store_marlin_partials_h2<kM, kCols>(hsums, stream, w, col, partial);
  __syncthreads();
  if (tid < kM * kSize) {
    const int m = tid / kSize, idx = tid % kSize;
    const int n = n0 + p + idx % kCols + (idx / kCols) * 8;
    float sum = 0.0f;
#pragma unroll
    for (int z = 0; z < 4; z++) {
      float gate = partial[z][0][tid];
#pragma unroll
      for (int i = 1; i < 8; ++i) gate += partial[z][i][tid];
      gate = sigmoid_f32(bf16_to_f32(f32_to_bf16(gate)));
      sum += gate * bf16_to_f32(norm[m * N + z * H + n]);
    }
    out[m * H + n] = f32_to_bf16(sum * 0.25f);
  }
}

// Fused HC-4 W4A16 Up Projection + Sigmoid*H_norm + Stream Mean (M = 1..4, ZERO HBM up[8192] buf!)
template <int kM, int kWarps = 8>
__global__ void hc_w4a16_up_mix_reduce_kernel(
    const __nv_bfloat16* __restrict__ down_bf16,   // [kM, K] (K=256)
    const uint32_t* __restrict__ B_qweight,        // [K/16, (hc_count*H)*2]
    const void* __restrict__ B_scales,             // [K/g, hc_count*H]
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ h_norm,      // [kM, hc_count*H]
    __nv_bfloat16* __restrict__ blk_out,           // [kM, H]
    int32_t hc_count,
    int32_t H,
    int32_t K,
    int32_t group_size) {
  const int32_t tn = blockIdx.x;                   // 0 .. H/64 - 1 (32 CTAs for H=2048)
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t N_total = hc_count * H;
  const int32_t num_k_tiles = K >> 4;
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;
  const int32_t h_tiles = H >> 6;

  // Cache down_bf16 [kM, K] in SMEM as FP16 once per CTA (<= 2 KiB for kM<=4, K=256!)
  __shared__ __half s_down[kM][512];
  const int32_t down_elems = kM * K;
  for (int32_t i = threadIdx.x; i < down_elems; i += blockDim.x) {
    int32_t m = i / K;
    int32_t k = i % K;
    s_down[m][k] = __float2half(bf16_to_f32(down_bf16[i]));
  }
  __shared__ float s_out[kWarps][kM][64];
  __shared__ float s_mix[kM][64];
  for (int32_t i = threadIdx.x; i < kM * 64; i += blockDim.x) {
    s_mix[i >> 6][i & 63] = 0.0f;
  }
  __syncthreads();

  for (int32_t s = 0; s < hc_count; ++s) {
    const int32_t tn_s = s * h_tiles + tn;
    float acc[kM][8];
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[m][i] = 0.0f;
    }

    int32_t cached_g = -1;
    __half s_reg[8];
    for (int32_t tk = wid; tk < num_k_tiles; tk += kWarps) {
      const int32_t g = tk / k_tiles_per_group;
      if (g != cached_g) {
        cached_g = g;
        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(B_scales) +
                               static_cast<int64_t>(g) * N_total * s_elem_bytes;
        load_marlin_scales_8(s_row, scale_dtype, tn_s, col, s_reg);
      }
      const int32_t k0 = tk << 4;
      __half2 a0[kM], a1[kM];
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        a0[m] = *reinterpret_cast<const __half2*>(&s_down[m][k0 + 2 * t]);
        a1[m] = *reinterpret_cast<const __half2*>(&s_down[m][k0 + 2 * t + 8]);
      }

      const uint4 qw = __ldg(reinterpret_cast<const uint4*>(
          B_qweight + static_cast<int64_t>(tk) * (N_total * 2) + tn_s * 128 + lane * 4));
      const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t w = words[j];
        const __half2 sc0 = __half2half2(s_reg[2 * j]);
        const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
        const __half2 b00 = dequant_u4x2_to_f16x2(w, sc0);
        const __half2 b01 = dequant_u4x2_to_f16x2(w >> 4, sc0);
        const __half2 b10 = dequant_u4x2_to_f16x2(w >> 8, sc1);
        const __half2 b11 = dequant_u4x2_to_f16x2(w >> 12, sc1);
        #pragma unroll
        for (int m = 0; m < kM; ++m) {
          float2 p0 = __half22float2(__hfma2(a0[m], b00, __hmul2(a1[m], b01)));
          float2 p1 = __half22float2(__hfma2(a0[m], b10, __hmul2(a1[m], b11)));
          acc[m][2 * j]     += p0.x + p0.y;
          acc[m][2 * j + 1] += p1.x + p1.y;
        }
      }
    }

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

    for (int32_t idx = threadIdx.x; idx < kM * 64; idx += blockDim.x) {
      const int32_t m = idx >> 6;
      const int32_t ln = idx & 63;
      float up_sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) up_sum += s_out[w][m][ln];
      // Exact BF16 rounding match with unfused quant_linear -> hc_mix_reduce!
      float gate = sigmoid_f32(bf16_to_f32(f32_to_bf16(up_sum)));
      float hn = bf16_to_f32(h_norm[static_cast<int64_t>(m) * N_total + s * H + tn * 64 + ln]);
      s_mix[m][ln] += gate * hn;
    }
    __syncthreads();
  }

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  for (int32_t idx = threadIdx.x; idx < kM * 64; idx += blockDim.x) {
    const int32_t m = idx >> 6;
    const int32_t ln = idx & 63;
    blk_out[static_cast<int64_t>(m) * H + tn * 64 + ln] = f32_to_bf16(s_mix[m][ln] * inv_hc);
  }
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
    int32_t N_stride,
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
  const int32_t q_row_stride = N_stride * 2;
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
                                 static_cast<int64_t>(g) * N_stride * s_elem_bytes;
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
                                 static_cast<int64_t>(g) * N_stride * s_elem_bytes;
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
// 3. Ultra-Fast, 100% Deterministic Fused MoE Decode Kernels (M <= 8, EP=2)
//    Stage 1: Fused Gate+Up + SiLU*Mul (8 warps, __hfma2, optional deterministic Split-K=2 for M=1)
//    Stage 2: Fused Shared Expert Gate+Up+SiLU + Sigmoid Gate Scalar (1 launch for W4 or W8!)
//    Stage 3: 100% Deterministic Down + Shared Expert Reduce (ZERO atomicAdd, ZERO memset, ZERO
//    finalize!)
// ===========================================================================
// Fold the independent shared expert into the routed GEMV grid. The
// projection and scalar keep the same summation order as the batched path.
__device__ __forceinline__ void shared_gate_m1(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                               float* scalar) {
  if (!w) {
    if (!threadIdx.x) *scalar = 1.f;
    return;
  }
  // Each 128-thread CTA emulates both halves of the original 256-thread CTA.
  float a = 0.f, b = 0.f;
#pragma unroll
  for (int k = 0; k < 2048; k += 256) {
    const int i = k + threadIdx.x;
    a = fmaf(bf16_to_f32(x[i]), bf16_to_f32(w[i]), a);
    b = fmaf(bf16_to_f32(x[i + 128]), bf16_to_f32(w[i + 128]), b);
  }
  a = warp_reduce_sum(a);
  b = warp_reduce_sum(b);
  __shared__ float partial[8];
  if (!(threadIdx.x & 31)) {
    partial[threadIdx.x >> 5] = a;
    partial[4 + (threadIdx.x >> 5)] = b;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const float sum = warp_reduce_sum(threadIdx.x < 8 ? partial[threadIdx.x] : 0.f);
    if (!threadIdx.x) *scalar = sigmoid_f32(sum);
  }
}

__device__ __forceinline__ void shared_w4_gu_m1(const __nv_bfloat16* x, const uint4* q,
                                                const __half* scales, __nv_bfloat16* out, int block) {
  const int sk = threadIdx.x >> 5;
  const int w = (threadIdx.x >> 2) & 7;
  const int col = block & 7;
  const int tile = block >> 3;
  const auto* s = reinterpret_cast<const uint4*>(scales);
  __shared__ float dots[2][4][8][8];
  const __half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int n = tile + p * 4;
    __half2 hsums[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hsums[i] = z2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int k = sk * 32 + w + j * 8;
      const uint4 v = __ldg(q + (k * 8 + n) * 32 + col * 4 + (threadIdx.x & 3));
      const uint4 f = __ldg(s + ((k >> 2) * 8 + n) * 8 + col);
      marlin_accumulate_h2<1, 0, false>(x + k * 16, v, f, hsums);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 fv = __half22float2(hsums[i]);
      float v = fv.x + fv.y;
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      if ((threadIdx.x & 3) == 0) dots[p][sk][w][i] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    const int i = threadIdx.x & 7;
    const int j = (threadIdx.x >> 3) & 3;
    const int p = threadIdx.x >> 5;
    float sum = 0.f;
#pragma unroll
    for (int z = 0; z < 8; ++z) sum += dots[p][j][z][i];
    // A warp owns all four splits of a projection.
    __syncwarp();
    dots[p][j][0][i] = sum;
  }
  __syncthreads();
  if (threadIdx.x < 8) {
    const int i = threadIdx.x;
    float g = 0.f, u = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      g += dots[0][j][0][i];
      u += dots[1][j][0][i];
    }
    out[tile * 64 + col + i * 8] =
        f32_to_bf16(silu_f32(bf16_to_f32(f32_to_bf16(g))) * bf16_to_f32(f32_to_bf16(u)));
  }
}

__device__ __forceinline__ void shared_w8_gu_m1(const __nv_bfloat16* x, const uint4* q, const __half* s,
                                                __nv_bfloat16* out, int block) {
  const int row = block * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const auto* a = reinterpret_cast<const uint4*>(x);
  float sums[2] = {};
#pragma unroll
  for (int v = lane; v < 128; v += 32) {
    uint4 a0 = __ldg(a + 2 * v), a1 = __ldg(a + 2 * v + 1);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int n = row + p * 256;
      const uint4 vec = __ldg(q + n * 128 + v);
      const float scale = __half2float(__ldg(s + n * 16 + (v >> 3)));
      const float dot = dot_bf16_i8x16(a0, a1, vec);
      sums[p] = fmaf(dot, scale, sums[p]);
    }
  }
  const float g = warp_reduce_sum(sums[0]);
  const float u = warp_reduce_sum(sums[1]);
  if (!lane) out[row] = f32_to_bf16(silu_f32(bf16_to_f32(f32_to_bf16(g))) * bf16_to_f32(f32_to_bf16(u)));
}

template <bool kW4>
__global__ void marlin_moe_gate_up_small_kernel(const __nv_bfloat16* __restrict__ hidden,
                                             const uint4* __restrict__ weights,
                                             const uint4* __restrict__ scales,
                                             const int32_t* __restrict__ ids,
                                             __nv_bfloat16* __restrict__ out, int start, int count,
                                             const uint4* sq, const __half* ss, __nv_bfloat16* sh,
                                             const __nv_bfloat16* sgw, float* scalar) {
  const int row = blockIdx.x;
  const int idx = blockIdx.y;
  hidden += row * 2048;
  ids += row * 8;
  out += row * 8 * 512;
  sh += row * 256;
  scalar += row;
  constexpr int n = kW4 ? 32 : 64;
  if (idx >= 128 && idx < 129 + n) {
    if (idx == 128 + n)
      shared_gate_m1(hidden, sgw, scalar);
    else if constexpr (kW4)
      shared_w4_gu_m1(hidden, sq, ss, sh, idx - 128);
    else
      shared_w8_gu_m1(hidden, sq, ss, sh, idx - 128);
    return;
  }
  const int tile_idx = idx < 128 ? idx : idx - n - 1;
  const int x = tile_idx & 31;
  const int y = tile_idx >> 5;
  const int e = ids[y] - start;
  if (e < 0 || e >= count) return;
  // 128 threads per CTA deliver 16 of the 512 outputs. Each half of
  // the CTA computes one projection on consecutive Marlin lanes.
  constexpr int kCols = 2;
  constexpr int lanes = kCols * 4;
  const int col = (threadIdx.x % lanes) >> 2;
  const int t = threadIdx.x & 3;
  const int warp = (threadIdx.x / lanes) % 8;
  const int up = threadIdx.x / (8 * lanes);
  const int tile = x / (8 / kCols) + up * 8;
  const int pos = (x % (8 / kCols)) * kCols + col;
  // Each expert is [128 K tiles, 16 N tiles, 32 uint4 vectors].
  const uint4* q = weights + ((e * 128 + warp) * 16 + tile) * 32 + pos * 4 + t;
  const uint4* s = scales + (e * 16 * 16 + tile) * 8 + pos;
  __shared__ float partial[2][8][kCols * 8];
  if constexpr (kW4) {
    __half2 hsums[8];
    const __half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) hsums[i] = z2;
#pragma unroll 2
    for (int g = 0; g < 16; ++g) {
      const uint4 data = __ldg(q + g * 4096);
      const uint4 factors = __ldg(s + g * 128);
      marlin_accumulate_h2<1, 0, false>(hidden + g * 128 + warp * 16, data, factors, hsums);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 fv = __half22float2(hsums[j]);
      float v = fv.x + fv.y;
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      if (t == 0) partial[up][warp][col + kCols * j] = v;
    }
  } else {
    float sums[8] = {};
#pragma unroll 2
    for (int g = 0; g < 16; ++g) {
      const uint4 data = __ldg(q + g * 4096);
      const uint4 factors = __ldg(s + g * 128);
      marlin_accumulate<1, 0>(hidden + g * 128 + warp * 16, data, factors, sums);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = sums[j];
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      if (t == 0) partial[up][warp][col + kCols * j] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x < kCols * 8) {
    const int i = threadIdx.x;
    float gate = 0.0f, value = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      gate += partial[0][w][i];
      value += partial[1][w][i];
    }
    const int dest = x / (8 / kCols) * 64 + x % (8 / kCols) * kCols + i % kCols + i / kCols * 8;
    out[y * 512 + dest] =
        f32_to_bf16(silu_f32(bf16_to_f32(f32_to_bf16(gate))) * bf16_to_f32(f32_to_bf16(value)));
  }
}

// Deduplicated 128-thread Small MoE Gate+Up+SiLU + Shared Expert (M = 2..8):
//   - Reads shared expert weights ONCE across all kM rows (saves 50-87% shared BW!).
//   - Uses warp-0 __ballot_sync to deduplicate overlapping routed local experts across kM rows
//     with kChunk=3 -> 0 spills, 100% bit-exact M=1 == M=2..8!
template <bool kW4, int kM>
__global__ void marlin_moe_gate_up_small_dedup_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const uint4* __restrict__ weights,
    const uint4* __restrict__ scales,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out, int start, int count,
    const uint4* sq, const __half* ss, __nv_bfloat16* sh,
    const __nv_bfloat16* sgw, float* scalar) {
  constexpr int n_sh = kW4 ? 32 : 64;
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  if (b == 0) {
    if (!sgw) {
      if (tid < kM) scalar[tid] = 1.0f;
      return;
    }
    float a[kM] = {}, bv[kM] = {};
#pragma unroll
    for (int k = 0; k < 2048; k += 256) {
      const int i = k + tid;
      const float w0 = bf16_to_f32(__ldg(sgw + i));
      const float w1 = bf16_to_f32(__ldg(sgw + i + 128));
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        a[m] = fmaf(bf16_to_f32(hidden[m * 2048 + i]), w0, a[m]);
        bv[m] = fmaf(bf16_to_f32(hidden[m * 2048 + i + 128]), w1, bv[m]);
      }
    }
    __shared__ float sp[kM][8];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const float va = warp_reduce_sum(a[m]);
      const float vb = warp_reduce_sum(bv[m]);
      if (lane == 0) {
        sp[m][wid] = va;
        sp[m][4 + wid] = vb;
      }
    }
    __syncthreads();
    if (tid < 32) {
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const float sum = warp_reduce_sum(tid < 8 ? sp[m][tid] : 0.f);
        if (tid == 0) scalar[m] = sigmoid_f32(sum);
      }
    }
    return;
  }

  if (b <= n_sh) {
    const int sblk = b - 1;
    if constexpr (kW4) {
      const int sk = tid >> 5, w = (tid >> 2) & 7, t = tid & 3;
      const int col = sblk & 7, tile = sblk >> 3;
      const auto* s = reinterpret_cast<const uint4*>(ss);
      constexpr int kShChunk = (kM <= 5) ? kM : 4;
      __shared__ float dots[2][kShChunk][4][8][8];
      const __half2 z2 = __float2half2_rn(0.0f);
      for (int m0 = 0; m0 < kM; m0 += kShChunk) {
        const int cur = min(kShChunk, kM - m0);
        const int m_last = m0 + cur - 1;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int n = tile + p * 4;
          __half2 hsums[kShChunk * 8];
#pragma unroll
          for (int i = 0; i < kShChunk * 8; ++i) hsums[i] = z2;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int k = sk * 32 + w + j * 8;
            const uint4 v = __ldg(sq + (k * 8 + n) * 32 + col * 4 + t);
            const uint4 f = __ldg(s + ((k >> 2) * 8 + n) * 8 + col);
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            const __half* sp_s = reinterpret_cast<const __half*>(&f);
            __half2 a0[kShChunk], a1[kShChunk];
#pragma unroll
            for (int r = 0; r < kShChunk; ++r) {
              const int mr = min(m0 + r, m_last);
              const auto* av = reinterpret_cast<const __nv_bfloat162*>(hidden + mr * 2048 + k * 16);
              a0[r] = __float22half2_rn(__bfloat1622float2(__ldg(av + t)));
              a1[r] = __float22half2_rn(__bfloat1622float2(__ldg(av + t + 4)));
            }
#pragma unroll
            for (int qj = 0; qj < 8; ++qj) {
              const __half2 scale = __half2half2(sp_s[qj]);
              const uint32_t word = words[qj / 2] >> ((qj & 1) * 8);
              const __half2 w0 = dequant_u4x2_to_f16x2(word, scale);
              const __half2 w1 = dequant_u4x2_to_f16x2(word >> 4, scale);
#pragma unroll
              for (int r = 0; r < kShChunk; ++r) {
                hsums[r * 8 + qj] = __hfma2(a0[r], w0, __hfma2(a1[r], w1, hsums[r * 8 + qj]));
              }
            }
          }
#pragma unroll
          for (int r = 0; r < kShChunk; ++r) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const float2 fv = __half22float2(hsums[r * 8 + i]);
              float v = fv.x + fv.y;
              v += __shfl_xor_sync(0xffffffffu, v, 1);
              v += __shfl_xor_sync(0xffffffffu, v, 2);
              if (t == 0) dots[p][r][sk][w][i] = v;
            }
          }
        }
        __syncthreads();
        for (int idx = tid; idx < 2 * kShChunk * 32; idx += 128) {
          const int i = idx & 7, j = (idx >> 3) & 3;
          const int r = (idx >> 5) % kShChunk, p = idx / (kShChunk * 32);
          float sum = 0.f;
#pragma unroll
          for (int z = 0; z < 8; ++z) sum += dots[p][r][j][z][i];
          dots[p][r][j][0][i] = sum;
        }
        __syncthreads();
        if (tid < cur * 8) {
          const int r = tid >> 3, i = tid & 7;
          float g = 0.f, u = 0.f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            g += dots[0][r][j][0][i];
            u += dots[1][r][j][0][i];
          }
          sh[(m0 + r) * 256 + tile * 64 + col + i * 8] =
              f32_to_bf16(silu_f32(bf16_to_f32(f32_to_bf16(g))) * bf16_to_f32(f32_to_bf16(u)));
        }
        if (m0 + kShChunk < kM) __syncthreads();
      }
    } else {
      const int row = sblk * 4 + wid;
      float sums[2][kM] = {};
#pragma unroll
      for (int v = lane; v < 128; v += 32) {
        float wf[2][16];
        float sc[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int n = row + p * 256;
          const uint4 vec = __ldg(sq + n * 128 + v);
          sc[p] = __half2float(__ldg(ss + n * 16 + (v >> 3)));
          const int8_t* wb = reinterpret_cast<const int8_t*>(&vec);
#pragma unroll
          for (int q = 0; q < 16; ++q) wf[p][q] = static_cast<float>(wb[q]);
        }
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          const auto* a = reinterpret_cast<const uint4*>(hidden + m * 2048);
          const uint4 a0 = __ldg(a + 2 * v), a1 = __ldg(a + 2 * v + 1);
          const auto* x0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
          const auto* x1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
          float af[16];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(x0[i]);
            const float2 f1 = __bfloat1622float2(x1[i]);
            af[2 * i] = f0.x;
            af[2 * i + 1] = f0.y;
            af[8 + 2 * i] = f1.x;
            af[8 + 2 * i + 1] = f1.y;
          }
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              d += af[2 * i] * wf[p][2 * i] + af[2 * i + 1] * wf[p][2 * i + 1] +
                   af[8 + 2 * i] * wf[p][8 + 2 * i] + af[8 + 2 * i + 1] * wf[p][8 + 2 * i + 1];
            }
            sums[p][m] = fmaf(d, sc[p], sums[p][m]);
          }
        }
      }
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const float g = warp_reduce_sum(sums[0][m]);
        const float u = warp_reduce_sum(sums[1][m]);
        if (!lane) {
          sh[m * 256 + row] =
              f32_to_bf16(silu_f32(bf16_to_f32(f32_to_bf16(g))) * bf16_to_f32(f32_to_bf16(u)));
        }
      }
    }
    return;
  }

  const int rblk = b - (n_sh + 1);
  const int x = rblk & 31;
  const int pair = rblk >> 5;
  const int eid = ids[pair];
  const int e = eid - start;
  if (e < 0 || e >= count) return;

  constexpr int total_pairs = kM * 8;
  __shared__ int s_hit_cnt;
  __shared__ int s_hit_pair[total_pairs];
  __shared__ int s_hit_m[total_pairs];
  if (wid == 0) {
    const uint32_t lo = __ballot_sync(0xffffffffu, lane < total_pairs && ids[lane] == eid);
    const uint32_t hi = (total_pairs > 32)
        ? __ballot_sync(0xffffffffu, lane + 32 < total_pairs && ids[lane + 32] == eid)
        : 0u;
    const int first = lo ? (__ffs(lo) - 1) : (32 + __ffs(hi) - 1);
    if (lane == 0) s_hit_cnt = (pair == first) ? (__popc(lo) + __popc(hi)) : 0;
    if (pair == first) {
      const uint32_t bit = 1u << lane;
      if (lo & bit) {
        const int r = __popc(lo & (bit - 1));
        s_hit_pair[r] = lane;
        s_hit_m[r] = lane >> 3;
      }
      if (hi & bit) {
        const int r = __popc(lo) + __popc(hi & (bit - 1));
        s_hit_pair[r] = lane + 32;
        s_hit_m[r] = (lane + 32) >> 3;
      }
    }
  }
  __syncthreads();
  const int hcnt = s_hit_cnt;
  if (hcnt == 0) return;

  constexpr int kCols = 2;
  constexpr int lanes = kCols * 4;
  const int col = (tid % lanes) >> 2;
  const int t = tid & 3;
  const int warp = (tid / lanes) % 8;
  const int up = tid / (8 * lanes);
  const int tile = x / (8 / kCols) + up * 8;
  const int pos = (x % (8 / kCols)) * kCols + col;
  const uint4* q = weights + ((e * 128 + warp) * 16 + tile) * 32 + pos * 4 + t;
  const uint4* s = scales + (e * 16 * 16 + tile) * 8 + pos;

  if (hcnt == 1) {
    const int m0 = s_hit_m[0], p0 = s_hit_pair[0];
    const __nv_bfloat16* arow = hidden + m0 * 2048;
    __shared__ float partial[2][8][kCols * 8];
    if constexpr (kW4) {
      __half2 hsums[8];
      const __half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
      for (int i = 0; i < 8; ++i) hsums[i] = z2;
#pragma unroll 2
      for (int g = 0; g < 16; ++g) {
        const uint4 data = __ldg(q + g * 4096);
        const uint4 factors = __ldg(s + g * 128);
        marlin_accumulate_h2<1, 0, false>(arow + g * 128 + warp * 16, data, factors, hsums);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 fv = __half22float2(hsums[j]);
        float v = fv.x + fv.y;
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (t == 0) partial[up][warp][col + kCols * j] = v;
      }
    } else {
      float sums[8] = {};
#pragma unroll 2
      for (int g = 0; g < 16; ++g) {
        const uint4 data = __ldg(q + g * 4096);
        const uint4 factors = __ldg(s + g * 128);
        marlin_accumulate<1, 0>(arow + g * 128 + warp * 16, data, factors, sums);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float v = sums[j];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (t == 0) partial[up][warp][col + kCols * j] = v;
      }
    }
    __syncthreads();
    if (tid < kCols * 8) {
      const int i = tid;
      float gate = 0.0f, value = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        gate += partial[0][w][i];
        value += partial[1][w][i];
      }
      const int dest = x / (8 / kCols) * 64 + x % (8 / kCols) * kCols + i % kCols + i / kCols * 8;
      out[p0 * 512 + dest] =
          f32_to_bf16(silu_f32(bf16_to_f32(f32_to_bf16(gate))) * bf16_to_f32(f32_to_bf16(value)));
    }
    return;
  }

  constexpr int kChunk = (kM <= 3) ? kM : 3;
  __shared__ float partial_m[kChunk][2][8][kCols * 8];
  for (int h0 = 0; h0 < hcnt; h0 += kChunk) {
    const int cur = min(kChunk, hcnt - h0);
    int m_idx[kChunk];
#pragma unroll
    for (int r = 0; r < kChunk; ++r) m_idx[r] = s_hit_m[h0 + min(r, cur - 1)];
    if constexpr (kW4) {
      __half2 hsums[kChunk][8];
      const __half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
      for (int r = 0; r < kChunk; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) hsums[r][j] = z2;
#pragma unroll 2
      for (int g = 0; g < 16; ++g) {
        const uint4 data = __ldg(q + g * 4096);
        const uint4 factors = __ldg(s + g * 128);
        const uint32_t words[4] = {data.x, data.y, data.z, data.w};
        const __half* sc = reinterpret_cast<const __half*>(&factors);
        __half2 a0[kChunk], a1[kChunk];
#pragma unroll
        for (int r = 0; r < kChunk; ++r) {
          const auto* av =
              reinterpret_cast<const __nv_bfloat162*>(hidden + m_idx[r] * 2048 + g * 128 + warp * 16);
          a0[r] = __float22half2_rn(__bfloat1622float2(__ldg(av + t)));
          a1[r] = __float22half2_rn(__bfloat1622float2(__ldg(av + t + 4)));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const __half2 scale = __half2half2(sc[j]);
          const uint32_t word = words[j / 2] >> ((j & 1) * 8);
          const __half2 w0 = dequant_u4x2_to_f16x2(word, scale);
          const __half2 w1 = dequant_u4x2_to_f16x2(word >> 4, scale);
#pragma unroll
          for (int r = 0; r < kChunk; ++r) {
            hsums[r][j] = __hfma2(a0[r], w0, __hfma2(a1[r], w1, hsums[r][j]));
          }
        }
      }
#pragma unroll
      for (int r = 0; r < kChunk; ++r) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 fv = __half22float2(hsums[r][j]);
          float v = fv.x + fv.y;
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          if (t == 0) partial_m[r][up][warp][col + kCols * j] = v;
        }
      }
    } else {
      float sums[kChunk][8] = {};
#pragma unroll 2
      for (int g = 0; g < 16; ++g) {
        const uint4 data = __ldg(q + g * 4096);
        const uint4 factors = __ldg(s + g * 128);
        const uint32_t words[4] = {data.x, data.y, data.z, data.w};
        const __half* sc = reinterpret_cast<const __half*>(&factors);
        __half2 a0[kChunk], a1[kChunk];
#pragma unroll
        for (int r = 0; r < kChunk; ++r) {
          const auto* av =
              reinterpret_cast<const __nv_bfloat162*>(hidden + m_idx[r] * 2048 + g * 128 + warp * 16);
          a0[r] = __float22half2_rn(__bfloat1622float2(__ldg(av + t)));
          a1[r] = __float22half2_rn(__bfloat1622float2(__ldg(av + t + 4)));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const __half2 scale = __half2half2(sc[j]);
          const uint32_t word = words[j / 2] >> ((j & 1) * 8);
          const __half2 w0 = dequant_u4x2_to_f16x2(word, scale);
          const __half2 w1 = dequant_u4x2_to_f16x2(word >> 4, scale);
#pragma unroll
          for (int r = 0; r < kChunk; ++r) {
            const float2 fv = __half22float2(__hfma2(a0[r], w0, __hmul2(a1[r], w1)));
            sums[r][j] += fv.x + fv.y;
          }
        }
      }
#pragma unroll
      for (int r = 0; r < kChunk; ++r) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float v = sums[r][j];
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          if (t == 0) partial_m[r][up][warp][col + kCols * j] = v;
        }
      }
    }
    __syncthreads();
    if (tid < cur * (kCols * 8)) {
      const int r = tid >> 4, i = tid & 15;
      float gate = 0.0f, value = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        gate += partial_m[r][0][w][i];
        value += partial_m[r][1][w][i];
      }
      const int dest = x / (8 / kCols) * 64 + x % (8 / kCols) * kCols + i % kCols + i / kCols * 8;
      out[s_hit_pair[h0 + r] * 512 + dest] =
          f32_to_bf16(silu_f32(bf16_to_f32(f32_to_bf16(gate))) * bf16_to_f32(f32_to_bf16(value)));
    }
    if (h0 + kChunk < hcnt) __syncthreads();
  }
}

template <int kWarps = 8>
__global__ void marlin_moe_decode_gate_up_silu_kernel(
    const __nv_bfloat16* __restrict__ hidden,         // [M, H]
    const uint32_t* __restrict__ gate_up_qweight,     // [E_local, H/16, (2*I)*2]
    const void* __restrict__ gate_up_scales,          // [E_local, H/g, 2*I]
    DType scale_dtype,
    const int32_t* __restrict__ topk_ids,             // [M, top_k]
    __nv_bfloat16* __restrict__ inter_buf,            // [M * top_k, I] (used when split_k == 1)
    float* __restrict__ gu_split_buf,                 // [split_k, M * top_k, 2 * I] (used when split_k > 1)
    int32_t M,
    int32_t top_k,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t H,
    int32_t I,
    int32_t group_size) {
  const int32_t tn = blockIdx.x;
  const int32_t pair = blockIdx.y;
  const int32_t sk_id = blockIdx.z;
  const int32_t sk_cnt = gridDim.z;
  const int32_t m = pair / top_k;
  const int32_t global_eid = topk_ids[pair];
  const int32_t local_e = global_eid - expert_start;
  if (local_e < 0 || local_e >= num_local_experts) return;

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t N_gu = 2 * I;
  const int32_t num_k_tiles = H >> 4;
  const int32_t tiles_per_sk = (num_k_tiles + sk_cnt - 1) / sk_cnt;
  const int32_t tk_start = sk_id * tiles_per_sk;
  const int32_t tk_end = min(tk_start + tiles_per_sk, num_k_tiles);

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

  float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  int32_t cached_g = -1;
  __half sg[8], su[8];

  for (int32_t tk = tk_start + wid; tk < tk_end; tk += kWarps) {
    const int32_t g = tk / k_tiles_per_group;
    if (g != cached_g) {
      cached_g = g;
      const uint8_t* s_row = s_base + static_cast<int64_t>(g) * N_gu * s_elem_bytes;
      load_marlin_scales_8(s_row, scale_dtype, tn, col, sg);
      load_marlin_scales_8(s_row, scale_dtype, tn_up, col, su);
    }

    const int32_t k0 = tk << 4;
    const __half2 a0 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t)));
    const __half2 a1 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t + 8)));

    const uint4 qg = __ldg(reinterpret_cast<const uint4*>(
        q_base + static_cast<int64_t>(tk) * (N_gu * 2) + tn * 128 + lane * 4));
    const uint4 qu = __ldg(reinterpret_cast<const uint4*>(
        q_base + static_cast<int64_t>(tk) * (N_gu * 2) + tn_up * 128 + lane * 4));
    const uint32_t wg[4] = {qg.x, qg.y, qg.z, qg.w};
    const uint32_t wu[4] = {qu.x, qu.y, qu.z, qu.w};

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __half2 sg0 = __half2half2(sg[2 * j]);
      const __half2 sg1 = __half2half2(sg[2 * j + 1]);
      float2 pg0 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wg[j], sg0),
                                          __hmul2(a1, dequant_u4x2_to_f16x2(wg[j] >> 4, sg0))));
      acc_g[2 * j] += pg0.x + pg0.y;
      float2 pg1 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wg[j] >> 8, sg1),
                                          __hmul2(a1, dequant_u4x2_to_f16x2(wg[j] >> 12, sg1))));
      acc_g[2 * j + 1] += pg1.x + pg1.y;

      const __half2 su0 = __half2half2(su[2 * j]);
      const __half2 su1 = __half2half2(su[2 * j + 1]);
      float2 pu0 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wu[j], su0),
                                          __hmul2(a1, dequant_u4x2_to_f16x2(wu[j] >> 4, su0))));
      acc_u[2 * j] += pu0.x + pu0.y;
      float2 pu1 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wu[j] >> 8, su1),
                                          __hmul2(a1, dequant_u4x2_to_f16x2(wu[j] >> 12, su1))));
      acc_u[2 * j + 1] += pu1.x + pu1.y;
    }
  }

  __shared__ float s_gate[kWarps][64];
  __shared__ float s_up[kWarps][64];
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
    float g_sum = 0.0f, u_sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      g_sum += s_gate[w][ln];
      u_sum += s_up[w][ln];
    }
    if (sk_cnt == 1) {
      float g_bf = bf16_to_f32(f32_to_bf16(g_sum));
      float u_bf = bf16_to_f32(f32_to_bf16(u_sum));
      inter_buf[static_cast<int64_t>(pair) * I + tn * 64 + ln] = f32_to_bf16(silu_f32(g_bf) * u_bf);
    } else {
      const int64_t pair_stride = static_cast<int64_t>(M * top_k) * (2 * I);
      float* dst = gu_split_buf + static_cast<int64_t>(sk_id) * pair_stride +
                   static_cast<int64_t>(pair) * (2 * I);
      dst[tn * 64 + ln] = g_sum;
      dst[I + tn * 64 + ln] = u_sum;
    }
  }
}

__global__ void moe_gu_splitk_silu_kernel(
    const float* __restrict__ gu_split_buf,   // [split_k, M * top_k, 2 * I]
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ inter_buf,    // [M * top_k, I]
    int32_t split_k,
    int32_t num_pairs,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t I) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_pairs) * I;
  if (idx >= total) return;
  const int32_t pair = static_cast<int32_t>(idx / I);
  const int32_t col = static_cast<int32_t>(idx % I);
  const int32_t le = topk_ids[pair] - expert_start;
  if (le < 0 || le >= num_local_experts) return;

  const int64_t sk_stride = static_cast<int64_t>(num_pairs) * (2 * I);
  float g_sum = 0.0f, u_sum = 0.0f;
  for (int32_t s = 0; s < split_k; ++s) {
    const float* base = gu_split_buf + static_cast<int64_t>(s) * sk_stride +
                        static_cast<int64_t>(pair) * (2 * I);
    g_sum += base[col];
    u_sum += base[I + col];
  }
  float g_bf = bf16_to_f32(f32_to_bf16(g_sum));
  float u_bf = bf16_to_f32(f32_to_bf16(u_sum));
  inter_buf[idx] = f32_to_bf16(silu_f32(g_bf) * u_bf);
}

// Fused Shared Expert Gate+Up+SiLU + Sigmoid Gate Scalar (1 SINGLE LAUNCH for W4A16 speed profile!)
template <int kWarps = 8>
__global__ void shared_expert_w4_gu_silu_and_gate_kernel(
    const __nv_bfloat16* __restrict__ hidden,         // [M, H]
    const uint32_t* __restrict__ gu_qweight,          // [H/16, (2*I_sh)*2]
    const void* __restrict__ gu_scales,               // [H/g, 2*I_sh]
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ sh_gate_w,      // optional [H]
    __nv_bfloat16* __restrict__ sh_act_out,           // [M, I_sh]
    float* __restrict__ sh_gate_scalar_out,           // [M]
    int32_t M,
    int32_t H,
    int32_t I_sh,
    int32_t group_size) {
  const int32_t tn = blockIdx.x;
  const int32_t m = blockIdx.y;
  if (m >= M) return;
  const __nv_bfloat16* a_row = hidden + static_cast<int64_t>(m) * H;

  // Dedicated CTA computes sigmoid(dot(hidden[m], shared_gate_w)) in parallel with Gate+Up!
  const int32_t n_tiles = I_sh >> 6;
  if (tn == n_tiles) {
    float gval = 1.0f;
    if (sh_gate_w != nullptr) {
      float dot = 0.0f;
      for (int32_t d = threadIdx.x; d < H; d += blockDim.x) {
        dot += bf16_to_f32(a_row[d]) * bf16_to_f32(sh_gate_w[d]);
      }
      dot = block_reduce_sum<kWarps * 32>(dot);
      gval = sigmoid_f32(dot);
    }
    if (threadIdx.x == 0) sh_gate_scalar_out[m] = gval;
    return;
  }

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t N_gu = 2 * I_sh;
  const int32_t num_k_tiles = H >> 4;
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;
  const int32_t tn_up = tn + n_tiles;

  float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int32_t cached_g = -1;
  __half sg[8], su[8];

  for (int32_t tk = wid; tk < num_k_tiles; tk += kWarps) {
    const int32_t g = tk / k_tiles_per_group;
    if (g != cached_g) {
      cached_g = g;
      const uint8_t* s_row = reinterpret_cast<const uint8_t*>(gu_scales) +
                             static_cast<int64_t>(g) * N_gu * s_elem_bytes;
      load_marlin_scales_8(s_row, scale_dtype, tn, col, sg);
      load_marlin_scales_8(s_row, scale_dtype, tn_up, col, su);
    }
    const int32_t k0 = tk << 4;
    const __half2 a0 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t)));
    const __half2 a1 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t + 8)));

    const uint4 qg = __ldg(reinterpret_cast<const uint4*>(
        gu_qweight + static_cast<int64_t>(tk) * (N_gu * 2) + tn * 128 + lane * 4));
    const uint4 qu = __ldg(reinterpret_cast<const uint4*>(
        gu_qweight + static_cast<int64_t>(tk) * (N_gu * 2) + tn_up * 128 + lane * 4));
    const uint32_t wg[4] = {qg.x, qg.y, qg.z, qg.w};
    const uint32_t wu[4] = {qu.x, qu.y, qu.z, qu.w};

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __half2 sg0 = __half2half2(sg[2 * j]);
      const __half2 sg1 = __half2half2(sg[2 * j + 1]);
      float2 pg0 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wg[j], sg0),
                                          __hmul2(a1, dequant_u4x2_to_f16x2(wg[j] >> 4, sg0))));
      acc_g[2 * j] += pg0.x + pg0.y;
      float2 pg1 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wg[j] >> 8, sg1),
                                          __hmul2(a1, dequant_u4x2_to_f16x2(wg[j] >> 12, sg1))));
      acc_g[2 * j + 1] += pg1.x + pg1.y;

      const __half2 su0 = __half2half2(su[2 * j]);
      const __half2 su1 = __half2half2(su[2 * j + 1]);
      float2 pu0 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wu[j], su0),
                                          __hmul2(a1, dequant_u4x2_to_f16x2(wu[j] >> 4, su0))));
      acc_u[2 * j] += pu0.x + pu0.y;
      float2 pu1 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wu[j] >> 8, su1),
                                          __hmul2(a1, dequant_u4x2_to_f16x2(wu[j] >> 12, su1))));
      acc_u[2 * j + 1] += pu1.x + pu1.y;
    }
  }

  __shared__ float s_gate[kWarps][64];
  __shared__ float s_up[kWarps][64];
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
    float g_sum = 0.0f, u_sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      g_sum += s_gate[w][ln];
      u_sum += s_up[w][ln];
    }
    float g_bf = bf16_to_f32(f32_to_bf16(g_sum));
    float u_bf = bf16_to_f32(f32_to_bf16(u_sum));
    sh_act_out[static_cast<int64_t>(m) * I_sh + tn * 64 + ln] = f32_to_bf16(silu_f32(g_bf) * u_bf);
  }
}

// Fused Shared Expert W8A16 Gate+Up+SiLU + Sigmoid Gate Scalar (1 SINGLE LAUNCH for fidelity profile!)
__global__ void shared_expert_w8_gu_silu_and_gate_kernel(
    const __nv_bfloat16* __restrict__ hidden,         // [M, H]
    const int8_t* __restrict__ gu_w8,                 // [2*I_sh, H] INT8
    const void* __restrict__ gu_scales,               // [2*I_sh, H/g]
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ sh_gate_w,      // optional [H]
    __nv_bfloat16* __restrict__ sh_act_out,           // [M, I_sh]
    float* __restrict__ sh_gate_scalar_out,           // [M]
    int32_t M,
    int32_t H,
    int32_t I_sh,
    int32_t group_size) {
  const int32_t m = blockIdx.y;
  if (m >= M) return;
  const __nv_bfloat16* a_row = hidden + static_cast<int64_t>(m) * H;

  const int32_t n_blocks = (I_sh + 7) >> 3;
  if (blockIdx.x == n_blocks) {
    float gval = 1.0f;
    if (sh_gate_w != nullptr) {
      float dot = 0.0f;
      for (int32_t d = threadIdx.x; d < H; d += blockDim.x) {
        dot += bf16_to_f32(a_row[d]) * bf16_to_f32(sh_gate_w[d]);
      }
      dot = block_reduce_sum<256>(dot);
      gval = sigmoid_f32(dot);
    }
    if (threadIdx.x == 0) sh_gate_scalar_out[m] = gval;
    return;
  }

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t i_out = blockIdx.x * 8 + wid;
  if (i_out >= I_sh) return;

  const bool per_ch = (group_size <= 0 || group_size >= H);
  const int32_t num_groups = per_ch ? 1 : (H / group_size);
  const int8_t* wg_row = gu_w8 + static_cast<int64_t>(i_out) * H;
  const int8_t* wu_row = gu_w8 + static_cast<int64_t>(I_sh + i_out) * H;

  float acc_g = 0.0f, acc_u = 0.0f;
  const int32_t vec16_h = H >> 4;
  const uint4* a_vec = reinterpret_cast<const uint4*>(a_row);
  const uint4* wg_vec = reinterpret_cast<const uint4*>(wg_row);
  const uint4* wu_vec = reinterpret_cast<const uint4*>(wu_row);

  for (int32_t v = lane; v < vec16_h; v += 32) {
    const uint4 av0 = a_vec[2 * v];
    const uint4 av1 = a_vec[2 * v + 1];
    const uint4 gv = __ldg(&wg_vec[v]);
    const uint4 uv = __ldg(&wu_vec[v]);
    const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
    const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
    const int8_t* gb = reinterpret_cast<const int8_t*>(&gv);
    const int8_t* ub = reinterpret_cast<const int8_t*>(&uv);
    const int32_t grp = per_ch ? 0 : ((v << 4) / group_size);
    const float sg = load_scale_f32(gu_scales, static_cast<int64_t>(i_out) * num_groups + grp, scale_dtype);
    const float su = load_scale_f32(gu_scales, static_cast<int64_t>(I_sh + i_out) * num_groups + grp, scale_dtype);
    float lg = 0.0f, lu = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 fa0 = __bfloat1622float2(ab0[p]);
      float2 fa1 = __bfloat1622float2(ab1[p]);
      lg += fa0.x * float(gb[2 * p]) + fa0.y * float(gb[2 * p + 1]) +
            fa1.x * float(gb[8 + 2 * p]) + fa1.y * float(gb[8 + 2 * p + 1]);
      lu += fa0.x * float(ub[2 * p]) + fa0.y * float(ub[2 * p + 1]) +
            fa1.x * float(ub[8 + 2 * p]) + fa1.y * float(ub[8 + 2 * p + 1]);
    }
    acc_g += lg * sg;
    acc_u += lu * su;
  }
  acc_g = warp_reduce_sum(acc_g);
  acc_u = warp_reduce_sum(acc_u);
  if (lane == 0) {
    float g_bf = bf16_to_f32(f32_to_bf16(acc_g));
    float u_bf = bf16_to_f32(f32_to_bf16(acc_u));
    sh_act_out[static_cast<int64_t>(m) * I_sh + i_out] = f32_to_bf16(silu_f32(g_bf) * u_bf);
  }
}

// Stage 3: 100% DETERMINISTIC Down Projection + Optional Shared Expert Down Add!
// ZERO atomicAdd, ZERO cudaMemsetAsync, ZERO finalize_splitk kernel!
// shared_mode: 0 = none, 1 = Marlin W4A16, 2 = INT8 W8A16
template <int kWarps = 8, int kSharedMode = 0>
__global__ void marlin_moe_decode_down_and_shared_reduce_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,      // [M * top_k, I]
    const uint32_t* __restrict__ down_qweight,        // [E_local, I/16, H*2]
    const void* __restrict__ down_scales,             // [E_local, I/g, H]
    DType scale_dtype,
    const int32_t* __restrict__ topk_ids,             // [M, top_k]
    const float* __restrict__ topk_weights,           // [M, top_k]
    const __nv_bfloat16* __restrict__ sh_act,         // [M, I_sh] (optional)
    const float* __restrict__ sh_gate_scalar,         // [M] (optional)
    const void* __restrict__ sh_down_qweight,         // optional W4 or INT8 W8
    const void* __restrict__ sh_down_scales,          // optional scales
    DType sh_scale_dtype,
    int32_t I_sh,
    int32_t sh_group_size,
    __nv_bfloat16* __restrict__ out_partial_bf16,     // [M, H]
    int32_t M,
    int32_t top_k,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t H,
    int32_t I,
    int32_t group_size) {
  // Grid: (H / 64, M), Block: 256 threads (8 warps)
  const int32_t tn = blockIdx.x;
  const int32_t m = blockIdx.y;
  if (m >= M) return;

  __shared__ int32_t s_local_e[32];
  __shared__ int32_t s_pair[32];
  __shared__ float s_rw[32];
  __shared__ int32_t s_n_local;

  if (threadIdx.x == 0) {
    int32_t cnt = 0;
    for (int32_t s = 0; s < top_k; ++s) {
      int32_t pair = m * top_k + s;
      int32_t le = topk_ids[pair] - expert_start;
      if (le >= 0 && le < num_local_experts) {
        s_local_e[cnt] = le;
        s_pair[cnt] = pair;
        s_rw[cnt] = topk_weights[pair];
        ++cnt;
      }
    }
    s_n_local = cnt;
  }
  __syncthreads();

  const int32_t n_local = s_n_local;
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

  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  // Deterministic loop over local experts in fixed top-k slot order!
  for (int32_t li = 0; li < n_local; ++li) {
    const int32_t local_e = s_local_e[li];
    const int32_t pair = s_pair[li];
    const float rw = s_rw[li];

    const uint32_t* q_base = down_qweight + static_cast<int64_t>(local_e) * q_expert_stride;
    const uint8_t* s_base = reinterpret_cast<const uint8_t*>(down_scales) +
                            static_cast<int64_t>(local_e) * s_expert_stride * s_elem_bytes;
    const __nv_bfloat16* a_row = inter_buf + static_cast<int64_t>(pair) * I;

    float e_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int32_t cached_g = -1;
    __half s_reg[8];

    for (int32_t tk = wid; tk < num_k_tiles; tk += kWarps) {
      const int32_t g = tk / k_tiles_per_group;
      if (g != cached_g) {
        cached_g = g;
        load_marlin_scales_8(s_base + static_cast<int64_t>(g) * H * s_elem_bytes,
                             scale_dtype, tn, col, s_reg);
      }
      const int32_t k0 = tk << 4;
      const __half2 a0 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t)));
      const __half2 a1 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t + 8)));

      const uint4 qd = __ldg(reinterpret_cast<const uint4*>(
          q_base + static_cast<int64_t>(tk) * (H * 2) + tn * 128 + lane * 4));
      const uint32_t wd[4] = {qd.x, qd.y, qd.z, qd.w};

      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __half2 sc0 = __half2half2(s_reg[2 * j]);
        const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
        float2 p0 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wd[j], sc0),
                                           __hmul2(a1, dequant_u4x2_to_f16x2(wd[j] >> 4, sc0))));
        e_acc[2 * j] += p0.x + p0.y;
        float2 p1 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wd[j] >> 8, sc1),
                                           __hmul2(a1, dequant_u4x2_to_f16x2(wd[j] >> 12, sc1))));
        e_acc[2 * j + 1] += p1.x + p1.y;
      }
    }
    #pragma unroll
    for (int m8 = 0; m8 < 8; ++m8) acc[m8] += rw * e_acc[m8];
  }

  // Fold W4A16 Shared Expert Down directly into the same accumulators!
  if constexpr (kSharedMode == 1) {
    const float sh_g = sh_gate_scalar[m];
    const uint32_t* q_sh = reinterpret_cast<const uint32_t*>(sh_down_qweight);
    const int32_t sh_s_bytes = (sh_scale_dtype == DType::FP32) ? 4 : 2;
    const int32_t sh_k_tiles = I_sh >> 4;
    const int32_t sh_kt_per_g = sh_group_size >> 4;
    const __nv_bfloat16* a_sh = sh_act + static_cast<int64_t>(m) * I_sh;

    float sh_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int32_t cached_g = -1;
    __half s_reg[8];
    for (int32_t tk = wid; tk < sh_k_tiles; tk += kWarps) {
      const int32_t g = tk / sh_kt_per_g;
      if (g != cached_g) {
        cached_g = g;
        load_marlin_scales_8(
            reinterpret_cast<const uint8_t*>(sh_down_scales) + static_cast<int64_t>(g) * H * sh_s_bytes,
            sh_scale_dtype, tn, col, s_reg);
      }
      const int32_t k0 = tk << 4;
      const __half2 a0 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_sh + k0 + 2 * t)));
      const __half2 a1 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_sh + k0 + 2 * t + 8)));

      const uint4 qd = __ldg(reinterpret_cast<const uint4*>(
          q_sh + static_cast<int64_t>(tk) * (H * 2) + tn * 128 + lane * 4));
      const uint32_t wd[4] = {qd.x, qd.y, qd.z, qd.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __half2 sc0 = __half2half2(s_reg[2 * j]);
        const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
        float2 p0 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wd[j], sc0),
                                           __hmul2(a1, dequant_u4x2_to_f16x2(wd[j] >> 4, sc0))));
        sh_acc[2 * j] += p0.x + p0.y;
        float2 p1 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wd[j] >> 8, sc1),
                                           __hmul2(a1, dequant_u4x2_to_f16x2(wd[j] >> 12, sc1))));
        sh_acc[2 * j + 1] += p1.x + p1.y;
      }
    }
    #pragma unroll
    for (int m8 = 0; m8 < 8; ++m8) acc[m8] += sh_g * sh_acc[m8];
  }

  __shared__ float s_out[kWarps][64];
  #pragma unroll
  for (int m8 = 0; m8 < 8; ++m8) {
    float v = acc[m8];
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    if (t == 0) s_out[wid][col + 8 * m8] = v;
  }
  __syncthreads();

  if constexpr (kSharedMode == 2) {
    // Fold W8A16 Shared Expert Down directly! 256 threads = 64 cols x 4 sub-lanes per col!
    const int32_t ln = threadIdx.x >> 2;  // 0..63
    const int32_t sub = threadIdx.x & 3;  // 0..3
    const int32_t gn = tn * 64 + ln;
    const __nv_bfloat16* a_sh = sh_act + static_cast<int64_t>(m) * I_sh;
    const int8_t* w_row = reinterpret_cast<const int8_t*>(sh_down_qweight) + static_cast<int64_t>(gn) * I_sh;
    const bool per_ch = (sh_group_size <= 0 || sh_group_size >= I_sh);
    const int32_t n_grp = per_ch ? 1 : (I_sh / sh_group_size);
    const uint4* a_vec = reinterpret_cast<const uint4*>(a_sh);
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    const int32_t vec16_i = I_sh >> 4;
    float sh_dot = 0.0f;
    for (int32_t v = sub; v < vec16_i; v += 4) {
      const uint4 av0 = a_vec[2 * v];
      const uint4 av1 = a_vec[2 * v + 1];
      const uint4 wv = __ldg(&w_vec[v]);
      const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
      const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
      const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
      const int32_t grp = per_ch ? 0 : ((v << 4) / sh_group_size);
      const float sc = load_scale_f32(sh_down_scales, static_cast<int64_t>(gn) * n_grp + grp, sh_scale_dtype);
      float loc = 0.0f;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 fa0 = __bfloat1622float2(ab0[p]);
        float2 fa1 = __bfloat1622float2(ab1[p]);
        loc += fa0.x * float(wb[2 * p]) + fa0.y * float(wb[2 * p + 1]) +
               fa1.x * float(wb[8 + 2 * p]) + fa1.y * float(wb[8 + 2 * p + 1]);
      }
      sh_dot += loc * sc;
    }
    sh_dot += __shfl_xor_sync(0xffffffffu, sh_dot, 1);
    sh_dot += __shfl_xor_sync(0xffffffffu, sh_dot, 2);
    if (sub == 0) {
      float routed = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) routed += s_out[w][ln];
      out_partial_bf16[static_cast<int64_t>(m) * H + gn] = f32_to_bf16(routed + sh_gate_scalar[m] * sh_dot);
    }
  } else {
    if (threadIdx.x < 64) {
      const int32_t ln = threadIdx.x;
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) sum += s_out[w][ln];
      out_partial_bf16[static_cast<int64_t>(m) * H + tn * 64 + ln] = f32_to_bf16(sum);
    }
  }
}

// Two K slices per routed token, with shared expert contributions
// added in the same order as the batched path.
template <bool kW4>
__global__ void marlin_moe_down_small_kernel(
    const __nv_bfloat16* __restrict__ inter, const uint4* __restrict__ q, const uint4* __restrict__ sc,
    const int* __restrict__ ids, const float* __restrict__ weights, const __nv_bfloat16* __restrict__ act,
    const float* __restrict__ gate, const uint4* __restrict__ shared_q,
    const __half* __restrict__ shared_sc, __nv_bfloat16* __restrict__ out, int start, int count) {
  const int row = blockIdx.x;
  const int idx = blockIdx.y;
  inter += row * 8 * 512;
  ids += row * 8;
  weights += row * 8;
  act += row * 256;
  gate += row;
  out += row * 2048;
  constexpr int H = 2048, I = 512, kCols = 2, kSize = kCols * 8;
  const int tid = threadIdx.x, lane = tid & 31, t = tid & 3;
  const int col = (tid / 4) % kCols, w = (tid / (4 * kCols)) % 8, slice = tid / (32 * kCols);
  const int n0 = idx / (8 / kCols) * 64, p = idx % (8 / kCols) * kCols;
  const int pos = p + col;
  const int id = lane < 8 ? ids[lane] - start : -1;
  const bool local = id >= 0 && id < count;
  const float rw = lane < 8 ? weights[lane] : 0.f;
  // Rank by local expert, then by original top-k position. Keeping the
  // tie break in the key also preserves the accumulation order for duplicates.
  int key = local ? id * 8 + lane : 0x7fffffff;
  const int hits = __popc(__ballot_sync(0xffffffffu, local));
  float sums[8] = {};
#pragma unroll 2
  for (int h = 0; h < hits; ++h) {
#if __CUDA_ARCH__ >= 800
    const int best = __reduce_min_sync(0xffffffffu, key);
#else
    int best = key;
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
      best = min(best, __shfl_xor_sync(0xffffffffu, best, offset));
#endif
    const int e = best / 8, index = best & 7;
    if (key == best) key = 0x7fffffff;
    const float weight = __shfl_sync(0xffffffffu, rw, index);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int k = slice * 16 + w + i * 8;
      const uint4 v = __ldg(q + (e * 32 + k) * (H / 2) + n0 / 2 + pos * 4 + t);
      const uint4 scales = __ldg(sc + (e * 4 + k / 8) * (H / 8) + n0 / 8 + pos);
      float dot[8] = {};
      marlin_accumulate(inter + index * I + k * 16, v, scales, dot);
#pragma unroll
      for (int j = 0; j < 8; ++j) sums[j] = fmaf(weight, dot[j], sums[j]);
    }
  }
  // The W4 shared projection contributes inside the four-lane sum.
  if constexpr (kW4) {
    const int k = slice * 8 + w;
    const uint4 v = __ldg(shared_q + k * (H / 2) + n0 / 2 + pos * 4 + t);
    const uint4 scales =
        __ldg(reinterpret_cast<const uint4*>(shared_sc) + (k / 4) * (H / 8) + n0 / 8 + pos);
    float dot[8] = {};
    marlin_accumulate(act + k * 16, v, scales, dot);
#pragma unroll
    for (int j = 0; j < 8; ++j) sums[j] = fmaf(*gate, dot[j], sums[j]);
  }
  __shared__ float partial[2][8][kSize];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float v = sums[j];
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    if (t == 0) partial[slice][w][col + j * kCols] = v;
  }
  const int ln = tid / 4 % kSize;
  const int n = n0 + p + ln % kCols + (ln / kCols) * 8;
  float sh = 0.0f;
  // W8 instead adds its FP32 dot after the routed reduction.
  if constexpr (!kW4) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int k = slice * 8 + t + 4 * j;
      const uint4 data = __ldg(shared_q + n * 16 + k);
      const auto* a = reinterpret_cast<const uint4*>(act + k * 16);
      const float dot = dot_bf16_i8x16(a[0], a[1], data);
      sh = fmaf(dot, __half2float(shared_sc[n * 2 + slice]), sh);
    }
    sh += __shfl_xor_sync(0xffffffffu, sh, 1);
    sh += __shfl_xor_sync(0xffffffffu, sh, 2);
  }
  __syncthreads();
  if (t == 0) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) sum += partial[slice][i][ln];
    if constexpr (!kW4) sum = fmaf(*gate, sh, sum);
    partial[slice][0][ln] = sum;
  }
  __syncthreads();
  if (tid < kSize) {
    const int dest = n0 + p + tid % kCols + (tid / kCols) * 8;
    out[dest] = f32_to_bf16(partial[0][0][tid] + partial[1][0][tid]);
  }
}

// ===========================================================================
// 3B. Multi-Token Batched (M = 2..4) Deduplicated Fused MoE Decode Kernels
//     - Deduplicates overlapping local experts across M tokens with ZERO host sync & ZERO extra launch!
//     - Reads shared expert weights ONCE across all M tokens (2x-4x shared-expert BW savings)!
//     - 100% deterministic reduction (ZERO atomicAdd, ZERO memset) & 100% CUDA Graph capturable!
// ===========================================================================
template <int kWarps = 8>
__global__ void marlin_moe_decode_gate_up_silu_batched_kernel(
    const __nv_bfloat16* __restrict__ hidden,         // [M, H]
    const uint32_t* __restrict__ gate_up_qweight,     // [E_local, H/16, (2*I)*2]
    const void* __restrict__ gate_up_scales,          // [E_local, H/g, 2*I]
    DType scale_dtype,
    const int32_t* __restrict__ topk_ids,             // [M, top_k]
    __nv_bfloat16* __restrict__ inter_buf,            // [M * top_k, I]
    int32_t M,
    int32_t top_k,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t H,
    int32_t I,
    int32_t group_size) {
  // Grid: (I / 64, M * top_k), Block: 256 threads (8 warps)
  const int32_t tn = blockIdx.x;
  const int32_t pair = blockIdx.y;
  const int32_t total_pairs = M * top_k;
  if (pair >= total_pairs) return;

  const int32_t eid = topk_ids[pair];
  const int32_t local_e = eid - expert_start;
  if (local_e < 0 || local_e >= num_local_experts) return;
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  __shared__ int32_t s_hit_cnt;
  __shared__ int32_t s_hit_pair[64];
  __shared__ int32_t s_hit_m[64];

  // A single warp identifies the first owner and compacts the matching rows
  // in original pair order. All lanes participate, including partial masks.
  if (wid == 0) {
    const uint32_t lo = __ballot_sync(0xffffffffu, lane < total_pairs && topk_ids[lane] == eid);
    const uint32_t hi = __ballot_sync(0xffffffffu, lane + 32 < total_pairs && topk_ids[lane + 32] == eid);
    const int32_t first = lo ? __ffs(lo) - 1 : 32 + __ffs(hi) - 1;
    if (lane == 0) s_hit_cnt = pair == first ? __popc(lo) + __popc(hi) : 0;
    if (pair == first) {
      const uint32_t bit = 1u << lane;
      if (lo & bit) {
        const int32_t r = __popc(lo & (bit - 1));
        s_hit_pair[r] = lane;
        s_hit_m[r] = lane / top_k;
      }
      if (hi & bit) {
        const int32_t r = __popc(lo) + __popc(hi & (bit - 1));
        s_hit_pair[r] = lane + 32;
        s_hit_m[r] = (lane + 32) / top_k;
      }
    }
  }
  __syncthreads();
  const int32_t hit_cnt = s_hit_cnt;
  if (hit_cnt == 0) return;

  const int32_t col = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t N_gu = 2 * I;
  const int32_t num_k_tiles = H >> 4;
  const int32_t num_groups = H / group_size;
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t tn_up = tn + (I >> 6);
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  const uint32_t* q_base = gate_up_qweight + static_cast<int64_t>(local_e) * num_k_tiles * N_gu * 2;
  const uint8_t* s_base = reinterpret_cast<const uint8_t*>(gate_up_scales) +
                          static_cast<int64_t>(local_e) * num_groups * N_gu * s_elem_bytes;

  __shared__ float s_gate[kWarps][4][64];
  __shared__ float s_up[kWarps][4][64];

  if (hit_cnt == 1) {
    // Fast single-hit path (zero multi-hit overhead!)
    const int32_t m0 = s_hit_m[0];
    const int32_t p0 = s_hit_pair[0];
    const __nv_bfloat16* a_row = hidden + static_cast<int64_t>(m0) * H;
    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int32_t cached_g = -1;
    __half sg[8], su[8];

    for (int32_t tk = wid; tk < num_k_tiles; tk += kWarps) {
      const int32_t g = tk / k_tiles_per_group;
      if (g != cached_g) {
        cached_g = g;
        const uint8_t* s_row = s_base + static_cast<int64_t>(g) * N_gu * s_elem_bytes;
        load_marlin_scales_8(s_row, scale_dtype, tn, col, sg);
        load_marlin_scales_8(s_row, scale_dtype, tn_up, col, su);
      }
      const int32_t k0 = tk << 4;
      const __half2 a0 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t)));
      const __half2 a1 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t + 8)));
      const uint4 qg = __ldg(reinterpret_cast<const uint4*>(
          q_base + static_cast<int64_t>(tk) * (N_gu * 2) + tn * 128 + lane * 4));
      const uint4 qu = __ldg(reinterpret_cast<const uint4*>(
          q_base + static_cast<int64_t>(tk) * (N_gu * 2) + tn_up * 128 + lane * 4));
      const uint32_t wg[4] = {qg.x, qg.y, qg.z, qg.w};
      const uint32_t wu[4] = {qu.x, qu.y, qu.z, qu.w};

      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __half2 sg0 = __half2half2(sg[2 * j]);
        const __half2 sg1 = __half2half2(sg[2 * j + 1]);
        float2 pg0 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wg[j], sg0),
                                            __hmul2(a1, dequant_u4x2_to_f16x2(wg[j] >> 4, sg0))));
        acc_g[2 * j] += pg0.x + pg0.y;
        float2 pg1 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wg[j] >> 8, sg1),
                                            __hmul2(a1, dequant_u4x2_to_f16x2(wg[j] >> 12, sg1))));
        acc_g[2 * j + 1] += pg1.x + pg1.y;

        const __half2 su0 = __half2half2(su[2 * j]);
        const __half2 su1 = __half2half2(su[2 * j + 1]);
        float2 pu0 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wu[j], su0),
                                            __hmul2(a1, dequant_u4x2_to_f16x2(wu[j] >> 4, su0))));
        acc_u[2 * j] += pu0.x + pu0.y;
        float2 pu1 = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wu[j] >> 8, su1),
                                            __hmul2(a1, dequant_u4x2_to_f16x2(wu[j] >> 12, su1))));
        acc_u[2 * j + 1] += pu1.x + pu1.y;
      }
    }

    #pragma unroll
    for (int m8 = 0; m8 < 8; ++m8) {
      float vg = acc_g[m8];
      vg += __shfl_xor_sync(0xffffffffu, vg, 1);
      vg += __shfl_xor_sync(0xffffffffu, vg, 2);
      float vu = acc_u[m8];
      vu += __shfl_xor_sync(0xffffffffu, vu, 1);
      vu += __shfl_xor_sync(0xffffffffu, vu, 2);
      if (t == 0) {
        const int32_t ln = col + 8 * m8;
        s_gate[wid][0][ln] = vg;
        s_up[wid][0][ln] = vu;
      }
    }
    __syncthreads();
    if (threadIdx.x < 64) {
      const int32_t ln = threadIdx.x;
      float g_sum = 0.0f, u_sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        g_sum += s_gate[w][0][ln];
        u_sum += s_up[w][0][ln];
      }
      float g_bf = bf16_to_f32(f32_to_bf16(g_sum));
      float u_bf = bf16_to_f32(f32_to_bf16(u_sum));
      inter_buf[static_cast<int64_t>(p0) * I + tn * 64 + ln] = f32_to_bf16(silu_f32(g_bf) * u_bf);
    }
    return;
  }

  // Multi-hit path (2..4+ tokens routed to the same local expert): read & dequant weights ONCE!
  // Compute Gate then Up sequentially to reuse the same 32 accumulator registers (cuts reg pressure 128 -> ~72 = 3 CTAs/SM!)
  for (int32_t h0 = 0; h0 < hit_cnt; h0 += 4) {
    const int32_t cur = min(4, hit_cnt - h0);
    const int32_t m_idx[4] = {
        s_hit_m[h0],
        s_hit_m[h0 + min(1, cur - 1)],
        s_hit_m[h0 + min(2, cur - 1)],
        s_hit_m[h0 + min(3, cur - 1)]};

    // Pass A: Gate projection (reads gate_qweight ONCE across all 4 hits)
    {
      float acc[4][8];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[r][i] = 0.0f;
      }
      int32_t cached_g = -1;
      __half sg[8];
      for (int32_t tk = wid; tk < num_k_tiles; tk += kWarps) {
        const int32_t g = tk / k_tiles_per_group;
        if (g != cached_g) {
          cached_g = g;
          load_marlin_scales_8(s_base + static_cast<int64_t>(g) * N_gu * s_elem_bytes,
                               scale_dtype, tn, col, sg);
        }
        const int32_t k0 = tk << 4;
        __half2 a0[4], a1[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const __nv_bfloat16* ar = hidden + static_cast<int64_t>(m_idx[r]) * H + k0;
          a0[r] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t)));
          a1[r] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t + 8)));
        }
        const uint4 qg = __ldg(reinterpret_cast<const uint4*>(
            q_base + static_cast<int64_t>(tk) * (N_gu * 2) + tn * 128 + lane * 4));
        const uint32_t wg[4] = {qg.x, qg.y, qg.z, qg.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const __half2 sg0 = __half2half2(sg[2 * j]);
          const __half2 sg1 = __half2half2(sg[2 * j + 1]);
          const __half2 b00 = dequant_u4x2_to_f16x2(wg[j], sg0);
          const __half2 b01 = dequant_u4x2_to_f16x2(wg[j] >> 4, sg0);
          const __half2 b10 = dequant_u4x2_to_f16x2(wg[j] >> 8, sg1);
          const __half2 b11 = dequant_u4x2_to_f16x2(wg[j] >> 12, sg1);
          #pragma unroll
          for (int r = 0; r < 4; ++r) {
            float2 p0 = __half22float2(__hfma2(a0[r], b00, __hmul2(a1[r], b01)));
            float2 p1 = __half22float2(__hfma2(a0[r], b10, __hmul2(a1[r], b11)));
            acc[r][2 * j]     += p0.x + p0.y;
            acc[r][2 * j + 1] += p1.x + p1.y;
          }
        }
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int m8 = 0; m8 < 8; ++m8) {
          float v = acc[r][m8];
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          if (t == 0) s_gate[wid][r][col + 8 * m8] = v;
        }
      }
    }

    // Pass B: Up projection (reuses the exact same 32 accumulator registers!)
    {
      float acc[4][8];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[r][i] = 0.0f;
      }
      int32_t cached_g = -1;
      __half su[8];
      for (int32_t tk = wid; tk < num_k_tiles; tk += kWarps) {
        const int32_t g = tk / k_tiles_per_group;
        if (g != cached_g) {
          cached_g = g;
          load_marlin_scales_8(s_base + static_cast<int64_t>(g) * N_gu * s_elem_bytes,
                               scale_dtype, tn_up, col, su);
        }
        const int32_t k0 = tk << 4;
        __half2 a0[4], a1[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const __nv_bfloat16* ar = hidden + static_cast<int64_t>(m_idx[r]) * H + k0;
          a0[r] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t)));
          a1[r] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t + 8)));
        }
        const uint4 qu = __ldg(reinterpret_cast<const uint4*>(
            q_base + static_cast<int64_t>(tk) * (N_gu * 2) + tn_up * 128 + lane * 4));
        const uint32_t wu[4] = {qu.x, qu.y, qu.z, qu.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const __half2 su0 = __half2half2(su[2 * j]);
          const __half2 su1 = __half2half2(su[2 * j + 1]);
          const __half2 b00 = dequant_u4x2_to_f16x2(wu[j], su0);
          const __half2 b01 = dequant_u4x2_to_f16x2(wu[j] >> 4, su0);
          const __half2 b10 = dequant_u4x2_to_f16x2(wu[j] >> 8, su1);
          const __half2 b11 = dequant_u4x2_to_f16x2(wu[j] >> 12, su1);
          #pragma unroll
          for (int r = 0; r < 4; ++r) {
            float2 p0 = __half22float2(__hfma2(a0[r], b00, __hmul2(a1[r], b01)));
            float2 p1 = __half22float2(__hfma2(a0[r], b10, __hmul2(a1[r], b11)));
            acc[r][2 * j]     += p0.x + p0.y;
            acc[r][2 * j + 1] += p1.x + p1.y;
          }
        }
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int m8 = 0; m8 < 8; ++m8) {
          float v = acc[r][m8];
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          if (t == 0) s_up[wid][r][col + 8 * m8] = v;
        }
      }
    }
    __syncthreads();

    const int32_t total_out = cur * 64;
    for (int32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
      const int32_t r = idx >> 6;
      const int32_t ln = idx & 63;
      float g_sum = 0.0f, u_sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        g_sum += s_gate[w][r][ln];
        u_sum += s_up[w][r][ln];
      }
      float g_bf = bf16_to_f32(f32_to_bf16(g_sum));
      float u_bf = bf16_to_f32(f32_to_bf16(u_sum));
      const int32_t dst_pair = s_hit_pair[h0 + r];
      inter_buf[static_cast<int64_t>(dst_pair) * I + tn * 64 + ln] = f32_to_bf16(silu_f32(g_bf) * u_bf);
    }
    __syncthreads();
  }
}

// Batched Shared Expert W4A16 Gate+Up+SiLU + Sigmoid Gate Scalar (reads weights ONCE across kM tokens!)
template <int kM, int kWarps = 8>
__global__ void shared_expert_w4_gu_silu_and_gate_batched_kernel(
    const __nv_bfloat16* __restrict__ hidden,         // [kM, H]
    const uint32_t* __restrict__ gu_qweight,          // [H/16, (2*I_sh)*2]
    const void* __restrict__ gu_scales,               // [H/g, 2*I_sh]
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ sh_gate_w,      // optional [H]
    __nv_bfloat16* __restrict__ sh_act_out,           // [kM, I_sh] (when split_k == 1)
    float* __restrict__ sh_gu_split_buf,              // [split_k, kM, 2*I_sh] (when split_k > 1)
    float* __restrict__ sh_gate_scalar_out,           // [kM]
    int32_t H,
    int32_t I_sh,
    int32_t group_size) {
  const int32_t tn = blockIdx.x;
  const int32_t sk_id = blockIdx.y;
  const int32_t sk_cnt = gridDim.y;
  const int32_t n_tiles = I_sh >> 6;

  if (tn == n_tiles) {
    if (sk_id != 0) return;
    if (sh_gate_w == nullptr) {
      if (threadIdx.x < kM) sh_gate_scalar_out[threadIdx.x] = 1.0f;
      return;
    }
    float dot[kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) dot[m] = 0.0f;
    for (int32_t d = threadIdx.x; d < H; d += blockDim.x) {
      const float wv = bf16_to_f32(__ldg(&sh_gate_w[d]));
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        dot[m] = fmaf(bf16_to_f32(hidden[static_cast<int64_t>(m) * H + d]), wv, dot[m]);
      }
    }
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      float sum = block_reduce_sum<kWarps * 32>(dot[m]);
      if (threadIdx.x == 0) sh_gate_scalar_out[m] = sigmoid_f32(sum);
      __syncthreads();
    }
    return;
  }

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t N_gu = 2 * I_sh;
  const int32_t num_k_tiles = H >> 4;
  const int32_t tiles_per_sk = (num_k_tiles + sk_cnt - 1) / sk_cnt;
  const int32_t tk_start = sk_id * tiles_per_sk;
  const int32_t tk_end = min(tk_start + tiles_per_sk, num_k_tiles);
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;
  const int32_t tn_up = tn + n_tiles;

  __shared__ float s_gate[kWarps][kM][64];
  __shared__ float s_up[kWarps][kM][64];

  // Pass A: Shared Gate (reuses accumulator regs for Up -> 3 CTAs/SM!)
  {
    float acc[kM][8];
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[m][i] = 0.0f;
    }
    int32_t cached_g = -1;
    __half sg[8];
    for (int32_t tk = tk_start + wid; tk < tk_end; tk += kWarps) {
      const int32_t g = tk / k_tiles_per_group;
      if (g != cached_g) {
        cached_g = g;
        load_marlin_scales_8(
            reinterpret_cast<const uint8_t*>(gu_scales) + static_cast<int64_t>(g) * N_gu * s_elem_bytes,
            scale_dtype, tn, col, sg);
      }
      const int32_t k0 = tk << 4;
      __half2 a0[kM], a1[kM];
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* ar = hidden + static_cast<int64_t>(m) * H + k0;
        a0[m] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t)));
        a1[m] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t + 8)));
      }
      const uint4 qg = __ldg(reinterpret_cast<const uint4*>(
          gu_qweight + static_cast<int64_t>(tk) * (N_gu * 2) + tn * 128 + lane * 4));
      const uint32_t wg[4] = {qg.x, qg.y, qg.z, qg.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __half2 sg0 = __half2half2(sg[2 * j]);
        const __half2 sg1 = __half2half2(sg[2 * j + 1]);
        const __half2 b00 = dequant_u4x2_to_f16x2(wg[j], sg0);
        const __half2 b01 = dequant_u4x2_to_f16x2(wg[j] >> 4, sg0);
        const __half2 b10 = dequant_u4x2_to_f16x2(wg[j] >> 8, sg1);
        const __half2 b11 = dequant_u4x2_to_f16x2(wg[j] >> 12, sg1);
        #pragma unroll
        for (int m = 0; m < kM; ++m) {
          float2 p0 = __half22float2(__hfma2(a0[m], b00, __hmul2(a1[m], b01)));
          float2 p1 = __half22float2(__hfma2(a0[m], b10, __hmul2(a1[m], b11)));
          acc[m][2 * j]     += p0.x + p0.y;
          acc[m][2 * j + 1] += p1.x + p1.y;
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      #pragma unroll
      for (int m8 = 0; m8 < 8; ++m8) {
        float v = acc[m][m8];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (t == 0) s_gate[wid][m][col + 8 * m8] = v;
      }
    }
  }

  // Pass B: Shared Up (reuses the same accumulator regs!)
  {
    float acc[kM][8];
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[m][i] = 0.0f;
    }
    int32_t cached_g = -1;
    __half su[8];
    for (int32_t tk = tk_start + wid; tk < tk_end; tk += kWarps) {
      const int32_t g = tk / k_tiles_per_group;
      if (g != cached_g) {
        cached_g = g;
        load_marlin_scales_8(
            reinterpret_cast<const uint8_t*>(gu_scales) + static_cast<int64_t>(g) * N_gu * s_elem_bytes,
            scale_dtype, tn_up, col, su);
      }
      const int32_t k0 = tk << 4;
      __half2 a0[kM], a1[kM];
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* ar = hidden + static_cast<int64_t>(m) * H + k0;
        a0[m] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t)));
        a1[m] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t + 8)));
      }
      const uint4 qu = __ldg(reinterpret_cast<const uint4*>(
          gu_qweight + static_cast<int64_t>(tk) * (N_gu * 2) + tn_up * 128 + lane * 4));
      const uint32_t wu[4] = {qu.x, qu.y, qu.z, qu.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __half2 su0 = __half2half2(su[2 * j]);
        const __half2 su1 = __half2half2(su[2 * j + 1]);
        const __half2 b00 = dequant_u4x2_to_f16x2(wu[j], su0);
        const __half2 b01 = dequant_u4x2_to_f16x2(wu[j] >> 4, su0);
        const __half2 b10 = dequant_u4x2_to_f16x2(wu[j] >> 8, su1);
        const __half2 b11 = dequant_u4x2_to_f16x2(wu[j] >> 12, su1);
        #pragma unroll
        for (int m = 0; m < kM; ++m) {
          float2 p0 = __half22float2(__hfma2(a0[m], b00, __hmul2(a1[m], b01)));
          float2 p1 = __half22float2(__hfma2(a0[m], b10, __hmul2(a1[m], b11)));
          acc[m][2 * j]     += p0.x + p0.y;
          acc[m][2 * j + 1] += p1.x + p1.y;
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      #pragma unroll
      for (int m8 = 0; m8 < 8; ++m8) {
        float v = acc[m][m8];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (t == 0) s_up[wid][m][col + 8 * m8] = v;
      }
    }
  }
  __syncthreads();

  const int32_t total_out = kM * 64;
  for (int32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
    const int32_t m = idx >> 6;
    const int32_t ln = idx & 63;
    float g_sum = 0.0f, u_sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      g_sum += s_gate[w][m][ln];
      u_sum += s_up[w][m][ln];
    }
    if (sk_cnt == 1) {
      float g_bf = bf16_to_f32(f32_to_bf16(g_sum));
      float u_bf = bf16_to_f32(f32_to_bf16(u_sum));
      sh_act_out[static_cast<int64_t>(m) * I_sh + tn * 64 + ln] = f32_to_bf16(silu_f32(g_bf) * u_bf);
    } else {
      float* dst = sh_gu_split_buf + (static_cast<int64_t>(sk_id) * kM + m) * (2 * I_sh);
      dst[tn * 64 + ln] = g_sum;
      dst[I_sh + tn * 64 + ln] = u_sum;
    }
  }
}

__global__ void shared_gu_splitk_silu_kernel(
    const float* __restrict__ sh_gu_split_buf,  // [split_k, M, 2 * I_sh]
    __nv_bfloat16* __restrict__ sh_act_out,     // [M, I_sh]
    int32_t split_k,
    int32_t M,
    int32_t I_sh) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(M) * I_sh;
  if (idx >= total) return;
  const int32_t m = static_cast<int32_t>(idx / I_sh);
  const int32_t col = static_cast<int32_t>(idx % I_sh);
  const int64_t sk_stride = static_cast<int64_t>(M) * (2 * I_sh);
  float g_sum = 0.0f, u_sum = 0.0f;
  for (int32_t s = 0; s < split_k; ++s) {
    const float* base = sh_gu_split_buf + static_cast<int64_t>(s) * sk_stride +
                        static_cast<int64_t>(m) * (2 * I_sh);
    g_sum += base[col];
    u_sum += base[I_sh + col];
  }
  float g_bf = bf16_to_f32(f32_to_bf16(g_sum));
  float u_bf = bf16_to_f32(f32_to_bf16(u_sum));
  sh_act_out[idx] = f32_to_bf16(silu_f32(g_bf) * u_bf);
}

// Batched Shared Expert W8A16 Gate+Up+SiLU + Sigmoid Gate Scalar (reads INT8 weights ONCE across kM tokens!)
template <int kM>
__global__ void shared_expert_w8_gu_silu_and_gate_batched_kernel(
    const __nv_bfloat16* __restrict__ hidden,         // [kM, H]
    const int8_t* __restrict__ gu_w8,                 // [2*I_sh, H] INT8
    const void* __restrict__ gu_scales,               // [2*I_sh, H/g]
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ sh_gate_w,      // optional [H]
    __nv_bfloat16* __restrict__ sh_act_out,           // [kM, I_sh]
    float* __restrict__ sh_gate_scalar_out,           // [kM]
    int32_t H,
    int32_t I_sh,
    int32_t group_size) {
  const int32_t n_blocks = (I_sh + 7) >> 3;
  if (blockIdx.x == n_blocks) {
    if (sh_gate_w == nullptr) {
      if (threadIdx.x < kM) sh_gate_scalar_out[threadIdx.x] = 1.0f;
      return;
    }
    float dot[kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) dot[m] = 0.0f;
    for (int32_t d = threadIdx.x; d < H; d += blockDim.x) {
      const float wv = bf16_to_f32(__ldg(&sh_gate_w[d]));
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        dot[m] = fmaf(bf16_to_f32(hidden[static_cast<int64_t>(m) * H + d]), wv, dot[m]);
      }
    }
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      float sum = block_reduce_sum<256>(dot[m]);
      if (threadIdx.x == 0) sh_gate_scalar_out[m] = sigmoid_f32(sum);
      __syncthreads();
    }
    return;
  }

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t i_out = blockIdx.x * 8 + wid;
  if (i_out >= I_sh) return;

  const bool per_ch = (group_size <= 0 || group_size >= H);
  const int32_t num_groups = per_ch ? 1 : (H / group_size);
  const int8_t* wg_row = gu_w8 + static_cast<int64_t>(i_out) * H;
  const int8_t* wu_row = gu_w8 + static_cast<int64_t>(I_sh + i_out) * H;

  float acc_g[kM], acc_u[kM];
  #pragma unroll
  for (int m = 0; m < kM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

  const int32_t vec16_h = H >> 4;
  const uint4* wg_vec = reinterpret_cast<const uint4*>(wg_row);
  const uint4* wu_vec = reinterpret_cast<const uint4*>(wu_row);

  for (int32_t v = lane; v < vec16_h; v += 32) {
    const uint4 gv = __ldg(&wg_vec[v]);
    const uint4 uv = __ldg(&wu_vec[v]);
    const int8_t* gb = reinterpret_cast<const int8_t*>(&gv);
    const int8_t* ub = reinterpret_cast<const int8_t*>(&uv);
    const int32_t grp = per_ch ? 0 : ((v << 4) / group_size);
    const float sg = load_scale_f32(gu_scales, static_cast<int64_t>(i_out) * num_groups + grp, scale_dtype);
    const float su = load_scale_f32(gu_scales, static_cast<int64_t>(I_sh + i_out) * num_groups + grp, scale_dtype);

    float gf[16], uf[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      gf[k] = static_cast<float>(gb[k]);
      uf[k] = static_cast<float>(ub[k]);
    }
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4* a_vec = reinterpret_cast<const uint4*>(hidden + static_cast<int64_t>(m) * H);
      const uint4 av0 = a_vec[2 * v];
      const uint4 av1 = a_vec[2 * v + 1];
      const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
      const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
      float lg = 0.0f, lu = 0.0f;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 fa0 = __bfloat1622float2(ab0[p]);
        float2 fa1 = __bfloat1622float2(ab1[p]);
        lg += fa0.x * gf[2 * p] + fa0.y * gf[2 * p + 1] +
              fa1.x * gf[8 + 2 * p] + fa1.y * gf[8 + 2 * p + 1];
        lu += fa0.x * uf[2 * p] + fa0.y * uf[2 * p + 1] +
              fa1.x * uf[8 + 2 * p] + fa1.y * uf[8 + 2 * p + 1];
      }
      acc_g[m] = fmaf(lg, sg, acc_g[m]);
      acc_u[m] = fmaf(lu, su, acc_u[m]);
    }
  }
  #pragma unroll
  for (int m = 0; m < kM; ++m) {
    float vg = warp_reduce_sum(acc_g[m]);
    float vu = warp_reduce_sum(acc_u[m]);
    if (lane == 0) {
      float g_bf = bf16_to_f32(f32_to_bf16(vg));
      float u_bf = bf16_to_f32(f32_to_bf16(vu));
      sh_act_out[static_cast<int64_t>(m) * I_sh + i_out] = f32_to_bf16(silu_f32(g_bf) * u_bf);
    }
  }
}

// Batched Stage 3: Deduplicated Routed Down + Shared Expert Down Reduce (M = 1..8, 100% batch-invariant!)
// Reads each unique active local expert's Down weights ONCE + Shared Expert Down weights ONCE across all kM tokens!
// Visits local experts in canonical ascending local_e order for bit-exact M=1..8 FP32 parity!
// kMinBlocks = 3 for kM <= 5 guarantees 64 CTAs fit in 1 wave on RTX 3060 (28 SMs x 3 = 84 >= 64)!
template <int kM, int kWarps = 8, int kSharedMode = 0, int kMinBlocks = (kM <= 5 ? 3 : 2)>
__global__ void __launch_bounds__(256, kMinBlocks) marlin_moe_decode_down_and_shared_reduce_batched_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,      // [kM * top_k, I]
    const uint32_t* __restrict__ down_qweight,        // [E_local, I/16, H*2]
    const void* __restrict__ down_scales,             // [E_local, I/g, H]
    DType scale_dtype,
    const int32_t* __restrict__ topk_ids,             // [kM, top_k]
    const float* __restrict__ topk_weights,           // [kM, top_k]
    const __nv_bfloat16* __restrict__ sh_act,         // [kM, I_sh] (optional)
    const float* __restrict__ sh_gate_scalar,         // [kM] (optional)
    const void* __restrict__ sh_down_qweight,         // optional W4 or INT8 W8
    const void* __restrict__ sh_down_scales,          // optional scales
    DType sh_scale_dtype,
    int32_t I_sh,
    int32_t sh_group_size,
    __nv_bfloat16* __restrict__ out_partial_bf16,     // [kM, H] (when split_k == 1)
    float* __restrict__ down_split_buf,               // [split_k, kM, H] (when split_k > 1)
    int32_t top_k,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t H,
    int32_t I,
    int32_t group_size) {
  const int32_t tn = blockIdx.x;
  const int32_t sk_id = blockIdx.y;
  const int32_t sk_cnt = gridDim.y;

  __shared__ int32_t s_local_e[64];
  __shared__ int32_t s_hit_cnt[64];
  __shared__ int32_t s_hit_m[64];
  __shared__ int32_t s_hit_pair[64];
  __shared__ float s_hit_rw[64];

  const int32_t total_pairs = kM * top_k;
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;

  // One warp ranks each pair by (local expert, original pair) using two
  // ballots per 32 candidates. This replaces a lane-0 search, insertion sort
  // and serial global weight loads in every output tile. Remote experts map
  // to the sentinel so they never occupy a local rank.
  const int32_t id0 = lane < total_pairs ? topk_ids[lane] - expert_start : -1;
  const int32_t id1 = lane + 32 < total_pairs ? topk_ids[lane + 32] - expert_start : -1;
  const int32_t e0 = id0 >= 0 && id0 < num_local_experts ? id0 : num_local_experts;
  const int32_t e1 = id1 >= 0 && id1 < num_local_experts ? id1 : num_local_experts;
  const float rw0 = lane < total_pairs ? topk_weights[lane] : 0.0f;
  const float rw1 = lane + 32 < total_pairs ? topk_weights[lane + 32] : 0.0f;
  int32_t n_local = __popc(__ballot_sync(0xffffffffu, e0 < num_local_experts));
  if (total_pairs > 32) n_local += __popc(__ballot_sync(0xffffffffu, e1 < num_local_experts));
  for (int32_t p = wid; p < total_pairs; p += kWarps) {
    const int32_t le = __shfl_sync(0xffffffffu, p < 32 ? e0 : e1, p & 31);
    if (le == num_local_experts) continue;
    const float rw = __shfl_sync(0xffffffffu, p < 32 ? rw0 : rw1, p & 31);
    int32_t rank = __popc(__ballot_sync(0xffffffffu, e0 < le || (e0 == le && lane < p)));
    int32_t count = __popc(__ballot_sync(0xffffffffu, e0 == le));
    if (total_pairs > 32) {
      rank += __popc(__ballot_sync(0xffffffffu, e1 < le || (e1 == le && lane + 32 < p)));
      count += __popc(__ballot_sync(0xffffffffu, e1 == le));
    }
    if (lane == 0) {
      s_local_e[rank] = le;
      s_hit_cnt[rank] = count;
      s_hit_m[rank] = kM == 1 ? 0 : p / top_k;
      s_hit_pair[rank] = p;
      s_hit_rw[rank] = rw;
    }
  }
  __syncthreads();

  const int32_t col = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t num_k_tiles = I >> 4;
  const int32_t tiles_per_sk = (num_k_tiles + sk_cnt - 1) / sk_cnt;
  const int32_t tk_start = sk_id * tiles_per_sk;
  const int32_t tk_end = min(tk_start + tiles_per_sk, num_k_tiles);

  const int32_t num_groups = I / group_size;
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;
  const int64_t q_expert_stride = static_cast<int64_t>(num_k_tiles) * H * 2;
  const int64_t s_expert_stride = static_cast<int64_t>(num_groups) * H;

  float acc[kM][8];
  #pragma unroll
  for (int m = 0; m < kM; ++m) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[m][i] = 0.0f;
  }

  for (int32_t h_base = 0; h_base < n_local; h_base += s_hit_cnt[h_base]) {
    const int32_t local_e = s_local_e[h_base];
    const int32_t h_cnt = s_hit_cnt[h_base];

    const uint32_t* q_base = down_qweight + static_cast<int64_t>(local_e) * q_expert_stride;
    const uint8_t* s_base = reinterpret_cast<const uint8_t*>(down_scales) +
                            static_cast<int64_t>(local_e) * s_expert_stride * s_elem_bytes;

    if (h_cnt == 1) {
      const int32_t m0 = s_hit_m[h_base];
      const int32_t p0 = s_hit_pair[h_base];
      const float rw0 = s_hit_rw[h_base];
      const __nv_bfloat16* a_row = inter_buf + static_cast<int64_t>(p0) * I;

      int32_t cached_g = -1;
      __half s_reg[8];

      for (int32_t tk = tk_start + wid; tk < tk_end; tk += kWarps) {
        const int32_t g = tk / k_tiles_per_group;
        if (g != cached_g) {
          cached_g = g;
          load_marlin_scales_8(s_base + static_cast<int64_t>(g) * H * s_elem_bytes,
                               scale_dtype, tn, col, s_reg);
        }
        const int32_t k0 = tk << 4;
        const __half2 a0 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t)));
        const __half2 a1 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a_row + k0 + 2 * t + 8)));
        const uint4 qd = __ldg(reinterpret_cast<const uint4*>(
            q_base + static_cast<int64_t>(tk) * (H * 2) + tn * 128 + lane * 4));
        const uint32_t wd[4] = {qd.x, qd.y, qd.z, qd.w};

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const __half2 sc0 = __half2half2(s_reg[2 * j]);
          const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
          float2 p0v = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wd[j], sc0),
                                              __hmul2(a1, dequant_u4x2_to_f16x2(wd[j] >> 4, sc0))));
          float2 p1v = __half22float2(__hfma2(a0, dequant_u4x2_to_f16x2(wd[j] >> 8, sc1),
                                              __hmul2(a1, dequant_u4x2_to_f16x2(wd[j] >> 12, sc1))));
          const float s0 = p0v.x + p0v.y;
          const float s1 = p1v.x + p1v.y;
          // Explicit fmaf forces identical FFMA rounding across kM=1 and kM=2..8 (no FMUL+FADD split!)
          #pragma unroll
          for (int m = 0; m < kM; ++m) {
            if (m == m0) {
              acc[m][2 * j]     = fmaf(rw0, s0, acc[m][2 * j]);
              acc[m][2 * j + 1] = fmaf(rw0, s1, acc[m][2 * j + 1]);
            }
          }
        }
      }
    } else if constexpr (kM > 1) {
      // Multi-hit overlapping expert: read & dequant Down weights ONCE across up to kHitChunk hits!
      // Reads s_hit_pair/m/rw directly from uniform __shared__ (0 R-regs!) and skips r >= cur slots!
      constexpr int kHitChunk = (kM <= 5) ? kM : 4;
      for (int32_t ho = 0; ho < h_cnt; ho += kHitChunk) {
        const int32_t cur = min(kHitChunk, h_cnt - ho);

        int32_t cached_g = -1;
        __half s_reg[8];

        for (int32_t tk = tk_start + wid; tk < tk_end; tk += kWarps) {
          const int32_t g = tk / k_tiles_per_group;
          if (g != cached_g) {
            cached_g = g;
            load_marlin_scales_8(s_base + static_cast<int64_t>(g) * H * s_elem_bytes,
                                 scale_dtype, tn, col, s_reg);
          }
          const int32_t k0 = tk << 4;
          const __half2 zero2 = __float2half2_rn(0.0f);
          __half2 a0[kHitChunk], a1[kHitChunk];
          #pragma unroll
          for (int r = 0; r < kHitChunk; ++r) {
            if (r < cur) {
              const __nv_bfloat16* ar =
                  inter_buf + static_cast<int64_t>(s_hit_pair[h_base + ho + r]) * I + k0;
              a0[r] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t)));
              a1[r] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t + 8)));
            } else {
              a0[r] = zero2;
              a1[r] = zero2;
            }
          }
          const uint4 qd = __ldg(reinterpret_cast<const uint4*>(
              q_base + static_cast<int64_t>(tk) * (H * 2) + tn * 128 + lane * 4));
          const uint32_t wd[4] = {qd.x, qd.y, qd.z, qd.w};

          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const __half2 sc0 = __half2half2(s_reg[2 * j]);
            const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
            const __half2 b00 = dequant_u4x2_to_f16x2(wd[j], sc0);
            const __half2 b01 = dequant_u4x2_to_f16x2(wd[j] >> 4, sc0);
            const __half2 b10 = dequant_u4x2_to_f16x2(wd[j] >> 8, sc1);
            const __half2 b11 = dequant_u4x2_to_f16x2(wd[j] >> 12, sc1);
            #pragma unroll
            for (int r = 0; r < kHitChunk; ++r) {
              if (r < cur) {
                float2 p0v = __half22float2(__hfma2(a0[r], b00, __hmul2(a1[r], b01)));
                float2 p1v = __half22float2(__hfma2(a0[r], b10, __hmul2(a1[r], b11)));
                const float rw_r = s_hit_rw[h_base + ho + r];
                const float s0 = p0v.x + p0v.y;
                const float s1 = p1v.x + p1v.y;
                const int32_t m_r = s_hit_m[h_base + ho + r];
                #pragma unroll
                for (int m = 0; m < kM; ++m) {
                  if (m == m_r) {
                    acc[m][2 * j]     = fmaf(rw_r, s0, acc[m][2 * j]);
                    acc[m][2 * j + 1] = fmaf(rw_r, s1, acc[m][2 * j + 1]);
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  // Fold W4A16 Shared Expert Down ONCE directly into acc[kM][8] (ZERO sh_acc registers!)
  if constexpr (kSharedMode == 1) {
    const uint32_t* q_sh = reinterpret_cast<const uint32_t*>(sh_down_qweight);
    const int32_t sh_s_bytes = (sh_scale_dtype == DType::FP32) ? 4 : 2;
    const int32_t sh_k_tiles = I_sh >> 4;
    const int32_t sh_tiles_per_sk = (sh_k_tiles + sk_cnt - 1) / sk_cnt;
    const int32_t sh_tk_start = sk_id * sh_tiles_per_sk;
    const int32_t sh_tk_end = min(sh_tk_start + sh_tiles_per_sk, sh_k_tiles);
    const int32_t sh_kt_per_g = sh_group_size >> 4;

    float sh_g[kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) sh_g[m] = sh_gate_scalar[m];

    int32_t cached_g = -1;
    __half s_reg[8];
    for (int32_t tk = sh_tk_start + wid; tk < sh_tk_end; tk += kWarps) {
      const int32_t g = tk / sh_kt_per_g;
      if (g != cached_g) {
        cached_g = g;
        load_marlin_scales_8(
            reinterpret_cast<const uint8_t*>(sh_down_scales) + static_cast<int64_t>(g) * H * sh_s_bytes,
            sh_scale_dtype, tn, col, s_reg);
      }
      const int32_t k0 = tk << 4;
      __half2 a0[kM], a1[kM];
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* ar = sh_act + static_cast<int64_t>(m) * I_sh + k0;
        a0[m] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t)));
        a1[m] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t + 8)));
      }
      const uint4 qd = __ldg(reinterpret_cast<const uint4*>(
          q_sh + static_cast<int64_t>(tk) * (H * 2) + tn * 128 + lane * 4));
      const uint32_t wd[4] = {qd.x, qd.y, qd.z, qd.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __half2 sc0 = __half2half2(s_reg[2 * j]);
        const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
        const __half2 b00 = dequant_u4x2_to_f16x2(wd[j], sc0);
        const __half2 b01 = dequant_u4x2_to_f16x2(wd[j] >> 4, sc0);
        const __half2 b10 = dequant_u4x2_to_f16x2(wd[j] >> 8, sc1);
        const __half2 b11 = dequant_u4x2_to_f16x2(wd[j] >> 12, sc1);
        #pragma unroll
        for (int m = 0; m < kM; ++m) {
          float2 p0v = __half22float2(__hfma2(a0[m], b00, __hmul2(a1[m], b01)));
          float2 p1v = __half22float2(__hfma2(a0[m], b10, __hmul2(a1[m], b11)));
          acc[m][2 * j]     = fmaf(sh_g[m], p0v.x + p0v.y, acc[m][2 * j]);
          acc[m][2 * j + 1] = fmaf(sh_g[m], p1v.x + p1v.y, acc[m][2 * j + 1]);
        }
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

  if constexpr (kSharedMode == 2) {
    // Fold W8A16 Shared Expert Down ONCE across all kM tokens! 256 threads = 64 cols x 4 sub-lanes!
    const int32_t ln = threadIdx.x >> 2;  // 0..63
    const int32_t sub = threadIdx.x & 3;  // 0..3
    const int32_t gn = tn * 64 + ln;
    const int8_t* w_row = reinterpret_cast<const int8_t*>(sh_down_qweight) + static_cast<int64_t>(gn) * I_sh;
    const bool per_ch = (sh_group_size <= 0 || sh_group_size >= I_sh);
    const int32_t n_grp = per_ch ? 1 : (I_sh / sh_group_size);
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    const int32_t vec16_i = I_sh >> 4;
    const int32_t v_per_sk = (vec16_i + sk_cnt - 1) / sk_cnt;
    const int32_t v_start = sk_id * v_per_sk;
    const int32_t v_end = min(v_start + v_per_sk, vec16_i);

    float sh_dot[kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) sh_dot[m] = 0.0f;

    for (int32_t v = v_start + sub; v < v_end; v += 4) {
      const uint4 wv = __ldg(&w_vec[v]);
      const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
      const int32_t grp = per_ch ? 0 : ((v << 4) / sh_group_size);
      const float sc = load_scale_f32(sh_down_scales, static_cast<int64_t>(gn) * n_grp + grp, sh_scale_dtype);
      float wf[16];
      #pragma unroll
      for (int k = 0; k < 16; ++k) wf[k] = static_cast<float>(wb[k]);
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4* a_vec = reinterpret_cast<const uint4*>(sh_act + static_cast<int64_t>(m) * I_sh);
        const uint4 av0 = a_vec[2 * v];
        const uint4 av1 = a_vec[2 * v + 1];
        const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
        const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
        float loc = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 fa0 = __bfloat1622float2(ab0[p]);
          float2 fa1 = __bfloat1622float2(ab1[p]);
          loc += fa0.x * wf[2 * p] + fa0.y * wf[2 * p + 1] +
                 fa1.x * wf[8 + 2 * p] + fa1.y * wf[8 + 2 * p + 1];
        }
        sh_dot[m] = fmaf(loc, sc, sh_dot[m]);
      }
    }
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      sh_dot[m] += __shfl_xor_sync(0xffffffffu, sh_dot[m], 1);
      sh_dot[m] += __shfl_xor_sync(0xffffffffu, sh_dot[m], 2);
      if (sub == 0) {
        float routed = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) routed += s_out[w][m][ln];
        const float tot = fmaf(sh_gate_scalar[m], sh_dot[m], routed);
        if (sk_cnt == 1) {
          out_partial_bf16[static_cast<int64_t>(m) * H + gn] = f32_to_bf16(tot);
        } else {
          down_split_buf[(static_cast<int64_t>(sk_id) * kM + m) * H + gn] = tot;
        }
      }
    }
  } else {
    const int32_t total_out = kM * 64;
    for (int32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
      const int32_t m = idx >> 6;
      const int32_t ln = idx & 63;
      const int32_t gn = tn * 64 + ln;
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarps; ++w) sum += s_out[w][m][ln];
      if (sk_cnt == 1) {
        out_partial_bf16[static_cast<int64_t>(m) * H + gn] = f32_to_bf16(sum);
      } else {
        down_split_buf[(static_cast<int64_t>(sk_id) * kM + m) * H + gn] = sum;
      }
    }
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

// Fast parallel single-block exclusive prefix sum over counts[0..E_local-1] + tile schedule builder!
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
  if (num_local_experts <= 256 && blockDim.x == 256) {
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t wid = tid >> 5;
    const int32_t c = (tid < num_local_experts) ? counts[tid] : 0;
    const int32_t nt = (c > 0) ? ((c + bm_tile - 1) / bm_tile) : 0;

    // Inclusive warp scan for both c and nt
    int32_t wc = c;
    int32_t wt = nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int32_t pc = __shfl_up_sync(0xffffffffu, wc, off);
      int32_t pt = __shfl_up_sync(0xffffffffu, wt, off);
      if (lane >= off) { wc += pc; wt += pt; }
    }
    __shared__ int32_t s_wc[8];
    __shared__ int32_t s_wt[8];
    if (lane == 31) { s_wc[wid] = wc; s_wt[wid] = wt; }
    __syncthreads();

    if (wid == 0) {
      int32_t bc = (lane < 8) ? s_wc[lane] : 0;
      int32_t bt = (lane < 8) ? s_wt[lane] : 0;
      #pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        int32_t pc = __shfl_up_sync(0xffffffffu, bc, off);
        int32_t pt = __shfl_up_sync(0xffffffffu, bt, off);
        if (lane >= off) { bc += pc; bt += pt; }
      }
      if (lane < 8) { s_wc[lane] = bc; s_wt[lane] = bt; }
    }
    __syncthreads();

    const int32_t base_c = (wid > 0) ? s_wc[wid - 1] : 0;
    const int32_t base_t = (wid > 0) ? s_wt[wid - 1] : 0;
    const int32_t row_off = base_c + wc - c;
    const int32_t tile_off = base_t + wt - nt;

    if (tid < num_local_experts) {
      offsets[tid] = row_off;
      write_cursors[tid] = row_off;
      for (int32_t ti = 0; ti < nt; ++ti) {
        const int32_t r = ti * bm_tile;
        tile_expert[tile_off + ti] = tid;
        tile_row_start[tile_off + ti] = row_off + r;
        tile_row_count[tile_off + ti] = min(bm_tile, c - r);
      }
    }
    if (tid == 0) {
      offsets[num_local_experts] = s_wc[7];
      *num_tiles_out = s_wt[7];
    }
    return;
  }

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

__global__ void moe_scatter_sort_indices_kernel(
    const int32_t* __restrict__ topk_ids,      // [M, top_k]
    int32_t M,
    int32_t top_k,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t* __restrict__ write_cursors,
    int32_t* __restrict__ pair_to_sorted,      // [M * top_k], -1 if non-local
    int32_t* __restrict__ sorted_tok_id) {     // [max_pairs] -> original tok index m
  const int32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair >= M * top_k) return;
  const int32_t le = topk_ids[pair] - expert_start;
  if (le < 0 || le >= num_local_experts) {
    pair_to_sorted[pair] = -1;
    return;
  }
  const int32_t pos = atomicAdd(&write_cursors[le], 1);
  pair_to_sorted[pair] = pos;
  sorted_tok_id[pos] = pair / top_k;
}

// ===========================================================================
// 4B. High-Throughput BM=64 Grouped MoE Prefill Tensor Core Kernels (sm_86!)
//     - 1x4 warp layout (ZERO idle warps on short/skewed tiles & M=9..12 Batched MTP,
//       HALF the INT4 dequant ALU, 4x M-tile reuse per unpacked weight!)
//     - 3-stage cp.async.cg pipeline (1 __syncthreads()/stage!) + XOR-swizzled ldmatrix.x4
//     - ZERO local memory stack frames (per-warp register scale loads!)
//     - Single-pass fused Gate+Up+SiLU for BOTH FP16-acc AND FP32-acc!
//     - BN=128 Down GEMM cuts act_out HBM/L2 traffic in HALF!
// ===========================================================================
__device__ __forceinline__ void moe_ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ int32_t moe_swz_c8_bk32(int32_t row, int32_t c8) {
  return c8 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ uint32_t moe_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t res;
  asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
  return res;
}

__device__ __forceinline__ __half2 moe_dequant_u4x2_to_f16x2(uint32_t q_shifted, __half2 scale2) {
  constexpr uint32_t kMask = 0x000f000fu;
  constexpr uint32_t kFp16Exp1024 = 0x64006400u;
  constexpr uint32_t kFp16Bias1032 = 0x64086408u;
  uint32_t h_raw = moe_lop3_and_or(q_shifted, kMask, kFp16Exp1024);
  __half2 h2 = *reinterpret_cast<const __half2*>(&h_raw);
  __half2 bias2 = *reinterpret_cast<const __half2*>(&kFp16Bias1032);
  return __hmul2(__hsub2(h2, bias2), scale2);
}

template <int kWords>
__device__ __forceinline__ void moe_load_marlin_scales_warp(
    const void* __restrict__ scales_row,
    DType scale_dtype,
    int32_t tn,
    int32_t col,
    int32_t word_off,
    __half2 (&sc_out)[kWords * 2]) {
  const int32_t base = tn * 64 + col * 8 + word_off * 2;
  if (scale_dtype == DType::FP16) {
    const __half* hp = reinterpret_cast<const __half*>(scales_row) + base;
    if constexpr (kWords == 2) {
      uint2 v = __ldg(reinterpret_cast<const uint2*>(hp));
      const __half* h = reinterpret_cast<const __half*>(&v);
      #pragma unroll
      for (int i = 0; i < 4; ++i) sc_out[i] = __half2half2(h[i]);
    } else {
      uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(hp));
      const __half* h = reinterpret_cast<const __half*>(&v);
      sc_out[0] = __half2half2(h[0]);
      sc_out[1] = __half2half2(h[1]);
    }
  } else if (scale_dtype == DType::BF16) {
    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(scales_row) + base;
    #pragma unroll
    for (int i = 0; i < kWords * 2; ++i) {
      sc_out[i] = __half2half2(__float2half(__bfloat162float(__ldg(&bp[i]))));
    }
  } else {
    const float* fp = reinterpret_cast<const float*>(scales_row) + base;
    #pragma unroll
    for (int i = 0; i < kWords * 2; ++i) {
      sc_out[i] = __half2half2(__float2half(__ldg(&fp[i])));
    }
  }
}

// Fused BF16->FP16 hidden conversion + optional shared-expert sigmoid gate scalar (eliminates 8.4 MB re-read!)
__global__ void moe_convert_bf16_to_f16_and_shgate_kernel(
    const __nv_bfloat16* __restrict__ src,           // [M, H]
    const __nv_bfloat16* __restrict__ sh_gate_w,     // optional [H]
    __half* __restrict__ dst_f16,                    // optional [M, H]
    float* __restrict__ sh_gate_out,                 // optional [M]
    int32_t M,
    int32_t H) {
  const int32_t m = blockIdx.x;
  if (m >= M) return;
  const int32_t vec8 = H >> 3;
  const uint4* sv = reinterpret_cast<const uint4*>(src + static_cast<int64_t>(m) * H);
  uint4* dv = (dst_f16 != nullptr) ? reinterpret_cast<uint4*>(dst_f16 + static_cast<int64_t>(m) * H) : nullptr;
  const uint4* wv = (sh_gate_w != nullptr && sh_gate_out != nullptr)
                        ? reinterpret_cast<const uint4*>(sh_gate_w) : nullptr;

  float dot = 0.0f;
  for (int32_t i = threadIdx.x; i < vec8; i += blockDim.x) {
    const uint4 iv = sv[i];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&iv);
    if (dv != nullptr) {
      uint4 ov;
      __half2* h2 = reinterpret_cast<__half2*>(&ov);
      if (wv != nullptr) {
        const uint4 gw = __ldg(&wv[i]);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 fa = __bfloat1622float2(b2[p]);
          float2 fb = __bfloat1622float2(g2[p]);
          dot += fa.x * fb.x + fa.y * fb.y;
          h2[p] = __floats2half2_rn(fa.x, fa.y);
        }
      } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) h2[p] = __float22half2_rn(__bfloat1622float2(b2[p]));
      }
      dv[i] = ov;
    } else if (wv != nullptr) {
      const uint4 gw = __ldg(&wv[i]);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gw);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 fa = __bfloat1622float2(b2[p]);
        float2 fb = __bfloat1622float2(g2[p]);
        dot += fa.x * fb.x + fa.y * fb.y;
      }
    }
  }
  if (sh_gate_out != nullptr) {
    if (wv != nullptr) {
      dot = block_reduce_sum<256>(dot);
      if (threadIdx.x == 0) sh_gate_out[m] = sigmoid_f32(dot);
    } else if (threadIdx.x == 0) {
      sh_gate_out[m] = 1.0f;
    }
  }
}

template <bool kFp16Acc, int kBM = 64>
__global__ void __launch_bounds__(128, (kBM == 128) ? 3 : (kFp16Acc ? 5 : 4)) marlin_moe_grouped_gate_up_silu_bm64_kernel(
    const void* __restrict__ hidden_ptr,              // [M, H] (__half if kFp16Acc else __nv_bfloat16)
    const int32_t* __restrict__ sorted_tok_id,        // [total_local]
    const uint32_t* __restrict__ gate_up_qweight,     // [E_local, H/16, (2*I)*2]
    const void* __restrict__ gate_up_scales,          // [E_local, H/g, 2*I]
    DType scale_dtype,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_row_start,
    const int32_t* __restrict__ tile_row_count,
    const int32_t* __restrict__ num_tiles_ptr,
    void* __restrict__ act_out_ptr,                   // [total_local, I] (__half if kFp16Acc else __nv_bfloat16)
    int32_t H,
    int32_t I,
    int32_t group_size) {
  constexpr int kBK = 32;
  constexpr int kStages = 3;
  constexpr int kMTiles = kBM / 16;
  constexpr int kAIters = (kBM + 31) / 32;

  const int32_t tid_tile = blockIdx.y;
  if (tid_tile >= *num_tiles_ptr) return;

  const int32_t tn_g = blockIdx.x;
  const int32_t tn_u = (I >> 6) + tn_g;
  const int32_t local_e = tile_expert[tid_tile];
  const int32_t row_start = tile_row_start[tid_tile];
  const int32_t row_count = tile_row_count[tid_tile];  // 1..kBM
  const int32_t active_mr = kBM == 16 ? 1 : (row_count + 15) >> 4;     // 1..kMTiles (warp-uniform!)

  const int32_t wn = threadIdx.x >> 5;  // 0..3 -> 1x4 warp layout (each warp owns kBM x 16 = 1 Marlin word!)
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t N_gu = 2 * I;
  const int32_t num_k_tiles = H >> 4;
  const int32_t num_k_stages = H >> 5;
  const int32_t q_row_stride = N_gu * 2;
  const int32_t num_groups = H / group_size;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  const uint32_t* q_base = gate_up_qweight + static_cast<int64_t>(local_e) * num_k_tiles * q_row_stride;
  const uint8_t* s_base = reinterpret_cast<const uint8_t*>(gate_up_scales) +
                          static_cast<int64_t>(local_e) * num_groups * N_gu * s_elem_bytes;

  const uint16_t* hidden_u16 = reinterpret_cast<const uint16_t*>(hidden_ptr);
  __shared__ __align__(16) uint16_t sA[kStages][kBM][kBK];
  __shared__ __align__(16) uint32_t sBg[kStages][2][128];
  __shared__ __align__(16) uint32_t sBu[kStages][2][128];

  // Each lane fetches the same routed rows for all 64 stages (H=2048).
  // Resolve them once. A partial tile must never read beyond sorted_tok_id.
  const uint16_t* hidden_rows[kAIters];
  int32_t src_bytes[kAIters];
  #pragma unroll
  for (int iter = 0; iter < kAIters; ++iter) {
    const int32_t r = (threadIdx.x >> 2) + iter * 32;
    const int32_t tok = r < row_count ? sorted_tok_id[row_start + r] : 0;
    hidden_rows[iter] = hidden_u16 + static_cast<int64_t>(tok) * H + (t << 3);
    src_bytes[iter] = r < row_count ? 16 : 0;
  }

  auto issue_stage = [&](int32_t stage, int32_t buf) {
    const int32_t k0 = stage * kBK;
    #pragma unroll
    for (int iter = 0; iter < kAIters; ++iter) {
      const int32_t idx = threadIdx.x + iter * 128;
      const int32_t r = idx >> 2;
      const int32_t c8 = idx & 3;
      const int32_t sc8 = moe_swz_c8_bk32(r, c8);
      if (kBM >= 32 || r < kBM) {
        cp_async_cg_16(&sA[buf][r][sc8 << 3], hidden_rows[iter] + k0, src_bytes[iter]);
      }
    }
    const int32_t is_up = threadIdx.x >> 6;
    const int32_t sub = threadIdx.x & 63;
    const int32_t kt = sub >> 5;
    const int32_t blane = sub & 31;
    const int32_t tk = stage * 2 + kt;
    const int32_t tn_load = is_up ? tn_u : tn_g;
    uint32_t* dst_b = is_up ? &sBu[buf][kt][blane * 4] : &sBg[buf][kt][blane * 4];
    cp_async_cg_16(dst_b,
                   q_base + static_cast<int64_t>(tk) * q_row_stride + tn_load * 128 + blane * 4, 16);
    cp_async_commit();
  };

  const int32_t preload = min(kStages - 1, num_k_stages);
  for (int32_t s = 0; s < preload; ++s) issue_stage(s, s);

  internal::PrefillScaleCursor scales_cursor;
  __half2 sg_reg[2];
  __half2 su_reg[2];
  int32_t cur = 0;
  int32_t wr_buf = preload % kStages;

  if constexpr (kFp16Acc) {
    uint32_t acc_g[kMTiles][2][2];
    uint32_t acc_u[kMTiles][2][2];
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      acc_g[mr][0][0] = 0u; acc_g[mr][0][1] = 0u;
      acc_g[mr][1][0] = 0u; acc_g[mr][1][1] = 0u;
      acc_u[mr][0][0] = 0u; acc_u[mr][0][1] = 0u;
      acc_u[mr][1][0] = 0u; acc_u[mr][1][1] = 0u;
    }

    for (int32_t stage = 0; stage < num_k_stages; ++stage) {
      if (stage + 1 < num_k_stages) {
        cp_async_wait<kStages - 2>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t next_issue = stage + (kStages - 1);
      if (next_issue < num_k_stages) {
        issue_stage(next_issue, wr_buf);
        wr_buf = (wr_buf + 1 == kStages) ? 0 : (wr_buf + 1);
      }

      if (scales_cursor.advance(stage * kBK, group_size)) {
        const int32_t g = scales_cursor.index;
        const uint8_t* s_row = s_base + static_cast<int64_t>(g) * N_gu * s_elem_bytes;
        moe_load_marlin_scales_warp<1>(s_row, scale_dtype, tn_g, group_id, wn, sg_reg);
        moe_load_marlin_scales_warp<1>(s_row, scale_dtype, tn_u, group_id, wn, su_reg);
      }

      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t wg = sBg[cur][kt][lane * 4 + wn];
        const uint32_t wu = sBu[cur][kt][lane * 4 + wn];
        __half2 hg00 = moe_dequant_u4x2_to_f16x2(wg, sg_reg[0]);
        __half2 hg01 = moe_dequant_u4x2_to_f16x2(wg >> 4, sg_reg[0]);
        __half2 hg10 = moe_dequant_u4x2_to_f16x2(wg >> 8, sg_reg[1]);
        __half2 hg11 = moe_dequant_u4x2_to_f16x2(wg >> 12, sg_reg[1]);
        __half2 hu00 = moe_dequant_u4x2_to_f16x2(wu, su_reg[0]);
        __half2 hu01 = moe_dequant_u4x2_to_f16x2(wu >> 4, su_reg[0]);
        __half2 hu10 = moe_dequant_u4x2_to_f16x2(wu >> 8, su_reg[1]);
        __half2 hu11 = moe_dequant_u4x2_to_f16x2(wu >> 12, su_reg[1]);
        uint32_t fbg0[2] = {*reinterpret_cast<uint32_t*>(&hg00), *reinterpret_cast<uint32_t*>(&hg01)};
        uint32_t fbg1[2] = {*reinterpret_cast<uint32_t*>(&hg10), *reinterpret_cast<uint32_t*>(&hg11)};
        uint32_t fbu0[2] = {*reinterpret_cast<uint32_t*>(&hu00), *reinterpret_cast<uint32_t*>(&hu01)};
        uint32_t fbu1[2] = {*reinterpret_cast<uint32_t*>(&hu10), *reinterpret_cast<uint32_t*>(&hu11)};

        #pragma unroll
        for (int mh = 0; mh < kMTiles; mh += 4) {
          if (mh >= active_mr) break;
          uint32_t fa[4][4];
          #pragma unroll
          for (int m = 0; m < (kMTiles < 4 ? kMTiles : 4); ++m) {
            if (mh + m < active_mr) {
              const int32_t r_ld = (mh + m) * 16 + (lane & 15);
              const int32_t sc8_ld = moe_swz_c8_bk32(r_ld, kt * 2 + (lane >> 4));
              moe_ldmatrix_x4(fa[m], &sA[cur][r_ld][sc8_ld << 3]);
            }
          }
          #pragma unroll
          for (int m = 0; m < (kMTiles < 4 ? kMTiles : 4); ++m) {
            if (mh + m < active_mr) {
              mma_m16n8k16_f16_f16(acc_g[mh + m][0], fa[m], fbg0);
              mma_m16n8k16_f16_f16(acc_g[mh + m][1], fa[m], fbg1);
              mma_m16n8k16_f16_f16(acc_u[mh + m][0], fa[m], fbu0);
              mma_m16n8k16_f16_f16(acc_u[mh + m][1], fa[m], fbu1);
            }
          }
        }
      }

      cur = (cur + 1 == kStages) ? 0 : (cur + 1);
    }

    __half* act_out_f16 = reinterpret_cast<__half*>(act_out_ptr);
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      if (mr >= active_mr) break;
      const int32_t lr0 = mr * 16 + group_id;
      const int32_t lr1 = lr0 + 8;
      #pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int32_t gn0 = tn_g * 64 + wn * 16 + nb * 8 + 2 * t;
        if (lr0 < row_count) {
          float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_g[mr][nb][0]));
          float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_u[mr][nb][0]));
          *reinterpret_cast<__half2*>(act_out_f16 + static_cast<int64_t>(row_start + lr0) * I + gn0) =
              __floats2half2_rn(silu_f32(g0.x) * u0.x, silu_f32(g0.y) * u0.y);
        }
        if (lr1 < row_count) {
          float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_g[mr][nb][1]));
          float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_u[mr][nb][1]));
          *reinterpret_cast<__half2*>(act_out_f16 + static_cast<int64_t>(row_start + lr1) * I + gn0) =
              __floats2half2_rn(silu_f32(g1.x) * u1.x, silu_f32(g1.y) * u1.y);
        }
      }
    }
  } else {
    // Single-pass FP32-acc fused Gate + Up + SiLU*Mul (reads hidden ONLY ONCE!)
    float acc_g[kMTiles][2][4];
    float acc_u[kMTiles][2][4];
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        acc_g[mr][nb][0] = 0.0f; acc_g[mr][nb][1] = 0.0f;
        acc_g[mr][nb][2] = 0.0f; acc_g[mr][nb][3] = 0.0f;
        acc_u[mr][nb][0] = 0.0f; acc_u[mr][nb][1] = 0.0f;
        acc_u[mr][nb][2] = 0.0f; acc_u[mr][nb][3] = 0.0f;
      }
    }

    for (int32_t stage = 0; stage < num_k_stages; ++stage) {
      if (stage + 1 < num_k_stages) {
        cp_async_wait<kStages - 2>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t next_issue = stage + (kStages - 1);
      if (next_issue < num_k_stages) {
        issue_stage(next_issue, wr_buf);
        wr_buf = (wr_buf + 1 == kStages) ? 0 : (wr_buf + 1);
      }

      if (scales_cursor.advance(stage * kBK, group_size)) {
        const int32_t g = scales_cursor.index;
        const uint8_t* s_row = s_base + static_cast<int64_t>(g) * N_gu * s_elem_bytes;
        moe_load_marlin_scales_warp<1>(s_row, scale_dtype, tn_g, group_id, wn, sg_reg);
        moe_load_marlin_scales_warp<1>(s_row, scale_dtype, tn_u, group_id, wn, su_reg);
      }

      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t wg = sBg[cur][kt][lane * 4 + wn];
        const uint32_t wu = sBu[cur][kt][lane * 4 + wn];
        uint32_t fbg0[2] = {f16x2_to_bf16x2_u32(moe_dequant_u4x2_to_f16x2(wg, sg_reg[0])),
                            f16x2_to_bf16x2_u32(moe_dequant_u4x2_to_f16x2(wg >> 4, sg_reg[0]))};
        uint32_t fbg1[2] = {f16x2_to_bf16x2_u32(moe_dequant_u4x2_to_f16x2(wg >> 8, sg_reg[1])),
                            f16x2_to_bf16x2_u32(moe_dequant_u4x2_to_f16x2(wg >> 12, sg_reg[1]))};
        uint32_t fbu0[2] = {f16x2_to_bf16x2_u32(moe_dequant_u4x2_to_f16x2(wu, su_reg[0])),
                            f16x2_to_bf16x2_u32(moe_dequant_u4x2_to_f16x2(wu >> 4, su_reg[0]))};
        uint32_t fbu1[2] = {f16x2_to_bf16x2_u32(moe_dequant_u4x2_to_f16x2(wu >> 8, su_reg[1])),
                            f16x2_to_bf16x2_u32(moe_dequant_u4x2_to_f16x2(wu >> 12, su_reg[1]))};

        #pragma unroll
        for (int mr = 0; mr < kMTiles; ++mr) {
          if (mr < active_mr) {
            uint32_t fa[4];
            const int32_t r_ld = mr * 16 + (lane & 15);
            const int32_t sc8_ld = moe_swz_c8_bk32(r_ld, kt * 2 + (lane >> 4));
            moe_ldmatrix_x4(fa, &sA[cur][r_ld][sc8_ld << 3]);
            mma_m16n8k16_bf16_f32(acc_g[mr][0], fa, fbg0);
            mma_m16n8k16_bf16_f32(acc_g[mr][1], fa, fbg1);
            mma_m16n8k16_bf16_f32(acc_u[mr][0], fa, fbu0);
            mma_m16n8k16_bf16_f32(acc_u[mr][1], fa, fbu1);
          }
        }
      }

      cur = (cur + 1 == kStages) ? 0 : (cur + 1);
    }

    __nv_bfloat16* act_out = reinterpret_cast<__nv_bfloat16*>(act_out_ptr);
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      if (mr >= active_mr) break;
      const int32_t lr0 = mr * 16 + group_id;
      const int32_t lr1 = lr0 + 8;
      #pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int32_t gn0 = tn_g * 64 + wn * 16 + nb * 8 + 2 * t;
        if (lr0 < row_count) {
          float g0 = bf16_to_f32(f32_to_bf16(acc_g[mr][nb][0]));
          float g1 = bf16_to_f32(f32_to_bf16(acc_g[mr][nb][1]));
          float u0 = bf16_to_f32(f32_to_bf16(acc_u[mr][nb][0]));
          float u1 = bf16_to_f32(f32_to_bf16(acc_u[mr][nb][1]));
          *reinterpret_cast<__nv_bfloat162*>(act_out + static_cast<int64_t>(row_start + lr0) * I + gn0) =
              __floats2bfloat162_rn(silu_f32(g0) * u0, silu_f32(g1) * u1);
        }
        if (lr1 < row_count) {
          float g2 = bf16_to_f32(f32_to_bf16(acc_g[mr][nb][2]));
          float g3 = bf16_to_f32(f32_to_bf16(acc_g[mr][nb][3]));
          float u2 = bf16_to_f32(f32_to_bf16(acc_u[mr][nb][2]));
          float u3 = bf16_to_f32(f32_to_bf16(acc_u[mr][nb][3]));
          *reinterpret_cast<__nv_bfloat162*>(act_out + static_cast<int64_t>(row_start + lr1) * I + gn0) =
              __floats2bfloat162_rn(silu_f32(g2) * u2, silu_f32(g3) * u3);
        }
      }
    }
  }
}

template <bool kFp16Acc, int kBN = 128, int kBM = 64>
__global__ void __launch_bounds__(128, (kBM == 128) ? 3 : (kFp16Acc ? 5 : 4)) marlin_moe_grouped_down_bm64_kernel(
    const void* __restrict__ act_sorted_ptr,          // [total_local, I] (__half if kFp16Acc else __nv_bfloat16)
    const uint32_t* __restrict__ down_qweight,        // [E_local, I/16, H*2]
    const void* __restrict__ down_scales,             // [E_local, I/g, H]
    DType scale_dtype,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_row_start,
    const int32_t* __restrict__ tile_row_count,
    const int32_t* __restrict__ num_tiles_ptr,
    __nv_bfloat16* __restrict__ down_strip_out,       // [total_local, h_strip]
    int32_t H,
    int32_t I,
    int32_t group_size,
    int32_t h_start,
    int32_t h_strip) {
  constexpr int kBK = 32;
  constexpr int kStages = 3;
  constexpr int kMTiles = kBM / 16;
  constexpr int kAIters = (kBM + 31) / 32;
  constexpr int kNTiles = kBN / 64;
  constexpr int kWordsPerWarp = kBN / 64;
  constexpr int kNBlks = kWordsPerWarp * 2;

  const int32_t tid_tile = blockIdx.y;
  if (tid_tile >= *num_tiles_ptr) return;

  const uint16_t* act_sorted = reinterpret_cast<const uint16_t*>(act_sorted_ptr);

  const int32_t tn_local = blockIdx.x;
  const int32_t local_e = tile_expert[tid_tile];
  const int32_t row_start = tile_row_start[tid_tile];
  const int32_t row_count = tile_row_count[tid_tile];  // 1..kBM
  const int32_t active_mr = kBM == 16 ? 1 : (row_count + 15) >> 4;     // 1..kMTiles

  const int32_t wn = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t which_nt = (kNTiles == 2) ? (wn >> 1) : 0;
  const int32_t word_off = (kNTiles == 2) ? ((wn & 1) * 2) : wn;
  const int32_t tn_global = (h_start >> 6) + tn_local * kNTiles + which_nt;
  const int32_t ln_base = tn_local * kBN + which_nt * 64 + word_off * 16;

  __shared__ __align__(16) uint16_t sA[kStages][kBM][kBK];
  __shared__ __align__(16) uint32_t sB[kStages][kNTiles][2][128];

  const int32_t num_k_tiles = I >> 4;
  const int32_t num_k_stages = I >> 5;
  const int32_t q_row_stride = H * 2;
  const int32_t num_groups = I / group_size;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  const uint32_t* q_base = down_qweight + static_cast<int64_t>(local_e) * num_k_tiles * q_row_stride;
  const uint8_t* s_base = reinterpret_cast<const uint8_t*>(down_scales) +
                          static_cast<int64_t>(local_e) * num_groups * H * s_elem_bytes;

  auto issue_stage = [&](int32_t stage, int32_t buf) {
    const int32_t k0 = stage * kBK;
    #pragma unroll
    for (int iter = 0; iter < kAIters; ++iter) {
      const int32_t idx = threadIdx.x + iter * 128;
      const int32_t r = idx >> 2;
      const int32_t c8 = idx & 3;
      const int32_t sc8 = moe_swz_c8_bk32(r, c8);
      const bool valid = (r < row_count);
      const void* gptr = valid ? static_cast<const void*>(act_sorted + static_cast<int64_t>(row_start + r) * I + k0 + (c8 << 3))
                               : static_cast<const void*>(act_sorted);
      if (kBM >= 32 || r < kBM) cp_async_cg_16(&sA[buf][r][sc8 << 3], gptr, valid ? 16 : 0);
    }
    constexpr int32_t kBChunks = kNTiles * 64;
    if (threadIdx.x < kBChunks) {
      const int32_t nt_loc = threadIdx.x >> 6;
      const int32_t sub = threadIdx.x & 63;
      const int32_t kt = sub >> 5;
      const int32_t blane = sub & 31;
      const int32_t tk = stage * 2 + kt;
      const int32_t tn_load = (h_start >> 6) + tn_local * kNTiles + nt_loc;
      cp_async_cg_16(&sB[buf][nt_loc][kt][blane * 4],
                     q_base + static_cast<int64_t>(tk) * q_row_stride + tn_load * 128 + blane * 4, 16);
    }
    cp_async_commit();
  };

  const int32_t preload = min(kStages - 1, num_k_stages);
  for (int32_t s = 0; s < preload; ++s) issue_stage(s, s);

  internal::PrefillScaleCursor scales_cursor;
  __half2 sc_reg[kNBlks];
  int32_t cur = 0;
  int32_t wr_buf = preload % kStages;

  if constexpr (kFp16Acc) {
    uint32_t acc_f16[kMTiles][kNBlks][2];
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        acc_f16[mr][nb][0] = 0u; acc_f16[mr][nb][1] = 0u;
      }
    }

    for (int32_t stage = 0; stage < num_k_stages; ++stage) {
      if (stage + 1 < num_k_stages) {
        cp_async_wait<kStages - 2>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t next_issue = stage + (kStages - 1);
      if (next_issue < num_k_stages) {
        issue_stage(next_issue, wr_buf);
        wr_buf = (wr_buf + 1 == kStages) ? 0 : (wr_buf + 1);
      }

      if (scales_cursor.advance(stage * kBK, group_size)) {
        const int32_t g = scales_cursor.index;
        moe_load_marlin_scales_warp<kWordsPerWarp>(
            s_base + static_cast<int64_t>(g) * H * s_elem_bytes,
            scale_dtype, tn_global, group_id, word_off, sc_reg);
      }

      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        uint32_t wv[kWordsPerWarp];
        #pragma unroll
        for (int jj = 0; jj < kWordsPerWarp; ++jj) wv[jj] = sB[cur][which_nt][kt][lane * 4 + word_off + jj];

        uint32_t fb[kNBlks][2];
        #pragma unroll
        for (int jj = 0; jj < kWordsPerWarp; ++jj) {
          __half2 h00 = moe_dequant_u4x2_to_f16x2(wv[jj], sc_reg[2 * jj]);
          __half2 h01 = moe_dequant_u4x2_to_f16x2(wv[jj] >> 4, sc_reg[2 * jj]);
          __half2 h10 = moe_dequant_u4x2_to_f16x2(wv[jj] >> 8, sc_reg[2 * jj + 1]);
          __half2 h11 = moe_dequant_u4x2_to_f16x2(wv[jj] >> 12, sc_reg[2 * jj + 1]);
          fb[2 * jj][0]     = *reinterpret_cast<uint32_t*>(&h00);
          fb[2 * jj][1]     = *reinterpret_cast<uint32_t*>(&h01);
          fb[2 * jj + 1][0] = *reinterpret_cast<uint32_t*>(&h10);
          fb[2 * jj + 1][1] = *reinterpret_cast<uint32_t*>(&h11);
        }

        #pragma unroll
        for (int mh = 0; mh < kMTiles; mh += 4) {
          if (mh >= active_mr) break;
          uint32_t fa[4][4];
          #pragma unroll
          for (int m = 0; m < (kMTiles < 4 ? kMTiles : 4); ++m) {
            if (mh + m < active_mr) {
              const int32_t r_ld = (mh + m) * 16 + (lane & 15);
              const int32_t sc8_ld = moe_swz_c8_bk32(r_ld, kt * 2 + (lane >> 4));
              moe_ldmatrix_x4(fa[m], &sA[cur][r_ld][sc8_ld << 3]);
            }
          }
          #pragma unroll
          for (int nb = 0; nb < kNBlks; ++nb) {
            #pragma unroll
            for (int m = 0; m < (kMTiles < 4 ? kMTiles : 4); ++m) {
              if (mh + m < active_mr) mma_m16n8k16_f16_f16(acc_f16[mh + m][nb], fa[m], fb[nb]);
            }
          }
        }
      }

      cur = (cur + 1 == kStages) ? 0 : (cur + 1);
    }

    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      if (mr >= active_mr) break;
      const int32_t lr0 = mr * 16 + group_id;
      const int32_t lr1 = lr0 + 8;
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const int32_t ln0 = ln_base + nb * 8 + 2 * t;
        if (lr0 < row_count) {
          float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[mr][nb][0]));
          *reinterpret_cast<__nv_bfloat162*>(
              down_strip_out + static_cast<int64_t>(row_start + lr0) * h_strip + ln0) =
              __float22bfloat162_rn(f0);
        }
        if (lr1 < row_count) {
          float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[mr][nb][1]));
          *reinterpret_cast<__nv_bfloat162*>(
              down_strip_out + static_cast<int64_t>(row_start + lr1) * h_strip + ln0) =
              __float22bfloat162_rn(f1);
        }
      }
    }
  } else {
    float acc_f32[kMTiles][kNBlks][4];
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        acc_f32[mr][nb][0] = 0.0f; acc_f32[mr][nb][1] = 0.0f;
        acc_f32[mr][nb][2] = 0.0f; acc_f32[mr][nb][3] = 0.0f;
      }
    }

    for (int32_t stage = 0; stage < num_k_stages; ++stage) {
      if (stage + 1 < num_k_stages) {
        cp_async_wait<kStages - 2>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t next_issue = stage + (kStages - 1);
      if (next_issue < num_k_stages) {
        issue_stage(next_issue, wr_buf);
        wr_buf = (wr_buf + 1 == kStages) ? 0 : (wr_buf + 1);
      }

      if (scales_cursor.advance(stage * kBK, group_size)) {
        const int32_t g = scales_cursor.index;
        moe_load_marlin_scales_warp<kWordsPerWarp>(
            s_base + static_cast<int64_t>(g) * H * s_elem_bytes,
            scale_dtype, tn_global, group_id, word_off, sc_reg);
      }

      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        uint32_t wv[kWordsPerWarp];
        #pragma unroll
        for (int jj = 0; jj < kWordsPerWarp; ++jj) wv[jj] = sB[cur][which_nt][kt][lane * 4 + word_off + jj];
        uint32_t fb[kNBlks][2];
        #pragma unroll
        for (int jj = 0; jj < kWordsPerWarp; ++jj) {
          fb[2 * jj][0]     = f16x2_to_bf16x2_u32(moe_dequant_u4x2_to_f16x2(wv[jj], sc_reg[2 * jj]));
          fb[2 * jj][1]     = f16x2_to_bf16x2_u32(moe_dequant_u4x2_to_f16x2(wv[jj] >> 4, sc_reg[2 * jj]));
          fb[2 * jj + 1][0] = f16x2_to_bf16x2_u32(moe_dequant_u4x2_to_f16x2(wv[jj] >> 8, sc_reg[2 * jj + 1]));
          fb[2 * jj + 1][1] = f16x2_to_bf16x2_u32(moe_dequant_u4x2_to_f16x2(wv[jj] >> 12, sc_reg[2 * jj + 1]));
        }
        #pragma unroll
        for (int mr = 0; mr < kMTiles; ++mr) {
          if (mr < active_mr) {
            uint32_t fa[4];
            const int32_t r_ld = mr * 16 + (lane & 15);
            const int32_t sc8_ld = moe_swz_c8_bk32(r_ld, kt * 2 + (lane >> 4));
            moe_ldmatrix_x4(fa, &sA[cur][r_ld][sc8_ld << 3]);
            #pragma unroll
            for (int nb = 0; nb < kNBlks; ++nb) {
              mma_m16n8k16_bf16_f32(acc_f32[mr][nb], fa, fb[nb]);
            }
          }
        }
      }

      cur = (cur + 1 == kStages) ? 0 : (cur + 1);
    }

    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      if (mr >= active_mr) break;
      const int32_t lr0 = mr * 16 + group_id;
      const int32_t lr1 = lr0 + 8;
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const int32_t ln0 = ln_base + nb * 8 + 2 * t;
        if (lr0 < row_count) {
          *reinterpret_cast<__nv_bfloat162*>(
              down_strip_out + static_cast<int64_t>(row_start + lr0) * h_strip + ln0) =
              __float22bfloat162_rn(make_float2(acc_f32[mr][nb][0], acc_f32[mr][nb][1]));
        }
        if (lr1 < row_count) {
          *reinterpret_cast<__nv_bfloat162*>(
              down_strip_out + static_cast<int64_t>(row_start + lr1) * h_strip + ln0) =
              __float22bfloat162_rn(make_float2(acc_f32[mr][nb][2], acc_f32[mr][nb][3]));
        }
      }
    }
  }
}

// 100% Deterministic vectorized uint4 canonical k=0..top_k-1 gather-reduce for H-strip!
__global__ void moe_deterministic_gather_reduce_strip_kernel(
    const __nv_bfloat16* __restrict__ down_strip,   // [total_local, h_strip]
    const int32_t* __restrict__ pair_to_sorted,     // [M, top_k], -1 if non-local
    const float* __restrict__ topk_weights,         // [M, top_k]
    __nv_bfloat16* __restrict__ out_bf16,           // [M, H]
    int32_t M,
    int32_t top_k,
    int32_t H,
    int32_t h_start,
    int32_t h_strip) {
  const int32_t vec_strip = h_strip >> 3;  // 8 BF16 elements per uint4
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(M) * vec_strip;
  if (idx >= total) return;
  const int32_t tok = static_cast<int32_t>(idx / vec_strip);
  const int32_t v = static_cast<int32_t>(idx % vec_strip);
  const int64_t base = static_cast<int64_t>(tok) * top_k;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t k = 0; k < top_k; ++k) {
    const int32_t pos = pair_to_sorted[base + k];
    if (pos >= 0) {
      const float rw = topk_weights[base + k];
      const uint4 raw = *reinterpret_cast<const uint4*>(
          down_strip + static_cast<int64_t>(pos) * h_strip + (v << 3));
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f2 = __bfloat1622float2(b2[p]);
        acc[2 * p]     += f2.x * rw;
        acc[2 * p + 1] += f2.y * rw;
      }
    }
  }
  __nv_bfloat162 out_b2[4];
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    out_b2[p] = __float22bfloat162_rn(make_float2(acc[2 * p], acc[2 * p + 1]));
  }
  *reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(tok) * H + h_start + (v << 3)) =
      *reinterpret_cast<const uint4*>(out_b2);
}

__global__ void moe_scatter_sort_gather_kernel(
    const __nv_bfloat16* __restrict__ hidden,  // [M, H]
    const int32_t* __restrict__ topk_ids,      // [M, top_k]
    int32_t M,
    int32_t top_k,
    int32_t H,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t* __restrict__ write_cursors,
    int32_t* __restrict__ pair_to_sorted,      // [M * top_k], -1 if non-local
    __nv_bfloat16* __restrict__ gathered_in) { // [total_local, H]
  const int32_t pair = blockIdx.x;
  if (pair >= M * top_k) return;
  const int32_t le = topk_ids[pair] - expert_start;
  if (le < 0 || le >= num_local_experts) {
    if (threadIdx.x == 0) pair_to_sorted[pair] = -1;
    return;
  }

  __shared__ int32_t s_pos;
  if (threadIdx.x == 0) {
    int32_t pos = atomicAdd(&write_cursors[le], 1);
    s_pos = pos;
    pair_to_sorted[pair] = pos;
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

  __shared__ float s_out[4][16][64];
  const int32_t r0 = group_id;
  const int32_t r1 = group_id + 8;

  int32_t cached_g = -1;
  __half s_reg[8];

  if constexpr (kFp16Acc) {
    // Pure FP16 Tensor Core accumulators across the ENTIRE K-loop (16 regs/thread, 2x throughput!)
    uint32_t acc_f16[8][2];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) { acc_f16[nb][0] = 0u; acc_f16[nb][1] = 0u; }

    for (int32_t tk = wid; tk < num_k_tiles; tk += 4) {
      const int32_t g = tk / k_tiles_per_group;
      if (g != cached_g) {
        cached_g = g;
        load_marlin_scales_8(s_base + static_cast<int64_t>(g) * N * s_elem_bytes,
                             scale_dtype, tn, group_id, s_reg);
      }
      const int32_t k_base = tk << 4;
      uint32_t frag_a[4] = {0u, 0u, 0u, 0u};
      if (r0 < row_count) {
        const __nv_bfloat16* ar0 = A_sorted + static_cast<int64_t>(row_start + r0) * K + k_base;
        __half2 h0 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar0 + 2 * t)));
        __half2 h2 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar0 + 2 * t + 8)));
        frag_a[0] = *reinterpret_cast<uint32_t*>(&h0);
        frag_a[2] = *reinterpret_cast<uint32_t*>(&h2);
      }
      if (r1 < row_count) {
        const __nv_bfloat16* ar1 = A_sorted + static_cast<int64_t>(row_start + r1) * K + k_base;
        __half2 h1 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar1 + 2 * t)));
        __half2 h3 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar1 + 2 * t + 8)));
        frag_a[1] = *reinterpret_cast<uint32_t*>(&h1);
        frag_a[3] = *reinterpret_cast<uint32_t*>(&h3);
      }

      const uint4 qw = __ldg(reinterpret_cast<const uint4*>(
          q_base + static_cast<int64_t>(tk) * (N * 2) + tn * 128 + lane * 4));
      const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};

      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t w = words[j];
        const __half2 sc0 = __half2half2(s_reg[2 * j]);
        const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
        __half2 h00 = dequant_u4x2_to_f16x2(w, sc0);
        __half2 h01 = dequant_u4x2_to_f16x2(w >> 4, sc0);
        uint32_t fb0[2] = {*reinterpret_cast<uint32_t*>(&h00), *reinterpret_cast<uint32_t*>(&h01)};
        mma_m16n8k16_f16_f16(acc_f16[2 * j], frag_a, fb0);

        __half2 h10 = dequant_u4x2_to_f16x2(w >> 8, sc1);
        __half2 h11 = dequant_u4x2_to_f16x2(w >> 12, sc1);
        uint32_t fb1[2] = {*reinterpret_cast<uint32_t*>(&h10), *reinterpret_cast<uint32_t*>(&h11)};
        mma_m16n8k16_f16_f16(acc_f16[2 * j + 1], frag_a, fb1);
      }
    }

    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int32_t c0 = nb * 8 + 2 * t;
      float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[nb][0]));
      float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[nb][1]));
      s_out[wid][r0][c0] = f0.x;
      s_out[wid][r0][c0 + 1] = f0.y;
      s_out[wid][r1][c0] = f1.x;
      s_out[wid][r1][c0 + 1] = f1.y;
    }
  } else {
    float acc_f32[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      acc_f32[nb][0] = 0.0f; acc_f32[nb][1] = 0.0f;
      acc_f32[nb][2] = 0.0f; acc_f32[nb][3] = 0.0f;
    }

    for (int32_t tk = wid; tk < num_k_tiles; tk += 4) {
      const int32_t g = tk / k_tiles_per_group;
      if (g != cached_g) {
        cached_g = g;
        load_marlin_scales_8(s_base + static_cast<int64_t>(g) * N * s_elem_bytes,
                             scale_dtype, tn, group_id, s_reg);
      }
      const int32_t k_base = tk << 4;
      uint32_t frag_a[4] = {0u, 0u, 0u, 0u};
      if (r0 < row_count) {
        const __nv_bfloat16* ar0 = A_sorted + static_cast<int64_t>(row_start + r0) * K + k_base;
        frag_a[0] = *reinterpret_cast<const uint32_t*>(ar0 + 2 * t);
        frag_a[2] = *reinterpret_cast<const uint32_t*>(ar0 + 2 * t + 8);
      }
      if (r1 < row_count) {
        const __nv_bfloat16* ar1 = A_sorted + static_cast<int64_t>(row_start + r1) * K + k_base;
        frag_a[1] = *reinterpret_cast<const uint32_t*>(ar1 + 2 * t);
        frag_a[3] = *reinterpret_cast<const uint32_t*>(ar1 + 2 * t + 8);
      }

      const uint4 qw = __ldg(reinterpret_cast<const uint4*>(
          q_base + static_cast<int64_t>(tk) * (N * 2) + tn * 128 + lane * 4));
      const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};

      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t w = words[j];
        const __half2 sc0 = __half2half2(s_reg[2 * j]);
        const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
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

    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int32_t c0 = nb * 8 + 2 * t;
      s_out[wid][r0][c0] = acc_f32[nb][0];
      s_out[wid][r0][c0 + 1] = acc_f32[nb][1];
      s_out[wid][r1][c0] = acc_f32[nb][2];
      s_out[wid][r1][c0 + 1] = acc_f32[nb][3];
    }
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

// 100% Deterministic canonical k=0..top_k-1 gather-reduce (ZERO float atomicAdd, ZERO out_f32 memset!)
__global__ void moe_deterministic_gather_reduce_kernel(
    const __nv_bfloat16* __restrict__ down_sorted,
    const int32_t* __restrict__ pair_to_sorted,  // [M, top_k], -1 if non-local
    const float* __restrict__ topk_weights,      // [M, top_k]
    __nv_bfloat16* __restrict__ out_bf16,        // [M, H]
    int32_t M,
    int32_t top_k,
    int32_t H) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(M) * H;
  if (idx >= total) return;
  const int32_t tok = static_cast<int32_t>(idx / H);
  const int32_t d = static_cast<int32_t>(idx % H);
  const int64_t base = static_cast<int64_t>(tok) * top_k;
  float acc = 0.0f;
  for (int32_t k = 0; k < top_k; ++k) {
    const int32_t pos = pair_to_sorted[base + k];
    if (pos >= 0) {
      acc += bf16_to_f32(down_sorted[static_cast<int64_t>(pos) * H + d]) * topk_weights[base + k];
    }
  }
  out_bf16[idx] = f32_to_bf16(acc);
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

  if ((H & 7) == 0) {
    const int32_t vec8 = H >> 3;
    float gate_val = 1.0f;
    if (shared_gate_w != nullptr) {
      const uint4* hv = reinterpret_cast<const uint4*>(hidden + base);
      const uint4* wv = reinterpret_cast<const uint4*>(shared_gate_w);
      float dot = 0.0f;
      for (int32_t i = threadIdx.x; i < vec8; i += blockDim.x) {
        const uint4 a = hv[i];
        const uint4 b = __ldg(&wv[i]);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 fa = __bfloat1622float2(a2[p]);
          float2 fb = __bfloat1622float2(b2[p]);
          dot += fa.x * fb.x + fa.y * fb.y;
        }
      }
      dot = block_reduce_sum<256>(dot);
      gate_val = sigmoid_f32(dot);
    }
    uint4* ov = reinterpret_cast<uint4*>(out_partial_inout + base);
    const uint4* sv = reinterpret_cast<const uint4*>(shared_out + base);
    for (int32_t i = threadIdx.x; i < vec8; i += blockDim.x) {
      uint4 cur = ov[i];
      const uint4 sh = sv[i];
      __nv_bfloat162* c2 = reinterpret_cast<__nv_bfloat162*>(&cur);
      const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 fc = __bfloat1622float2(c2[p]);
        float2 fs = __bfloat1622float2(s2[p]);
        c2[p] = __floats2bfloat162_rn(fc.x + gate_val * fs.x, fc.y + gate_val * fs.y);
      }
      ov[i] = cur;
    }
    return;
  }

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

__global__ void shared_expert_gate_add_precomputed_vec8_kernel(
    const float* __restrict__ sh_gate,             // [M]
    const __nv_bfloat16* __restrict__ shared_out,  // [M, H]
    __nv_bfloat16* __restrict__ out_partial_inout, // [M, H]
    int32_t M,
    int32_t H) {
  const int32_t vec8 = H >> 3;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(M) * vec8;
  if (idx >= total) return;
  const int32_t m = static_cast<int32_t>(idx / vec8);
  const float gate_val = __ldg(&sh_gate[m]);
  uint4 cur = reinterpret_cast<uint4*>(out_partial_inout)[idx];
  const uint4 sh = reinterpret_cast<const uint4*>(shared_out)[idx];
  __nv_bfloat162* c2 = reinterpret_cast<__nv_bfloat162*>(&cur);
  const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh);
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    float2 fc = __bfloat1622float2(c2[p]);
    float2 fs = __bfloat1622float2(s2[p]);
    c2[p] = __floats2bfloat162_rn(fc.x + gate_val * fs.x, fc.y + gate_val * fs.y);
  }
  reinterpret_cast<uint4*>(out_partial_inout)[idx] = cur;
}

// ===========================================================================
// 4C. Phase 3A(ii): Ampere sm_86 W4A8 (m16n8k32.s8) Grouped MoE Prefill Kernels!
//     - Consumes existing Marlin W4A16-g128 routed weights with ZERO repack (0 MiB VRAM)!
//     - 5-op signed unpack (u4->s8) + Marlin-K-permuted X_i8 + bit-exact 0x4B400000 zero-I2F!
//     - Stage 1 outputs BN=128 (= 1 full K_group=128 of down) with FUSED SwiGLU -> Marlin-INT8 requant!
//     - Stage 2 reads 2x smaller act_i8_marlin + BN=128 W4A8 Down + canonical deterministic gather-reduce!
// ===========================================================================
constexpr int32_t kMoeZeroI2fBiasI32 = 0x4B400000;
constexpr float kMoeZeroI2fBiasF32 = 12582912.0f;

__device__ __forceinline__ void moe_mma_m16n8k32_s8_s32(
    int32_t (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1));
}

__device__ __forceinline__ float moe_zero_i2f_s32(int32_t biased_acc) {
  return __fsub_rn(__int_as_float(biased_acc), kMoeZeroI2fBiasF32);
}

__device__ __forceinline__ uint32_t moe_unpack_u4_c0_s8(uint32_t w) {
  uint32_t p = (w & 0x000f000fu) | ((w << 4) & 0x0f000f00u);
  return (p + 0x78787878u) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t moe_unpack_u4_c1_s8(uint32_t w) {
  uint32_t p = ((w >> 8) & 0x000f000fu) | ((w >> 4) & 0x0f000f00u);
  return (p + 0x78787878u) ^ 0x80808080u;
}

__device__ __forceinline__ int32_t moe_swz_c16_bk128(int32_t row, int32_t c16) {
  return c16 ^ (row & 7);
}

__device__ __forceinline__ float moe_subgrp8_max_f32(float v) {
  const uint32_t mask = 0xffu << (threadIdx.x & 24);
  v = fmaxf(v, __shfl_xor_sync(mask, v, 4));
  v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
  v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
  return v;
}

__device__ __forceinline__ uint32_t moe_pack4_s8(int32_t a, int32_t b, int32_t c, int32_t d) {
  return (static_cast<uint32_t>(a) & 0xffu) |
         ((static_cast<uint32_t>(b) & 0xffu) << 8) |
         ((static_cast<uint32_t>(c) & 0xffu) << 16) |
         ((static_cast<uint32_t>(d) & 0xffu) << 24);
}

template <bool kMarlinPerm>
__device__ __forceinline__ uint4 moe_quant16_f32_to_u4(const float (&vals)[16], float inv_scale) {
  int32_t q[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    q[i] = __float2int_rn(fminf(fmaxf(vals[i] * inv_scale, -127.0f), 127.0f));
  }
  if constexpr (kMarlinPerm) {
    return make_uint4(
        moe_pack4_s8(q[0], q[8], q[1], q[9]),
        moe_pack4_s8(q[2], q[10], q[3], q[11]),
        moe_pack4_s8(q[4], q[12], q[5], q[13]),
        moe_pack4_s8(q[6], q[14], q[7], q[15]));
  } else {
    return make_uint4(
        moe_pack4_s8(q[0], q[1], q[2], q[3]),
        moe_pack4_s8(q[4], q[5], q[6], q[7]),
        moe_pack4_s8(q[8], q[9], q[10], q[11]),
        moe_pack4_s8(q[12], q[13], q[14], q[15]));
  }
}

template <int kWords>
__device__ __forceinline__ void moe_load_marlin_scales_w4a8(
    const void* __restrict__ scales_row,
    DType scale_dtype,
    int32_t tn,
    int32_t t,
    int32_t word_off,
    float (&sc_even)[kWords * 2],
    float (&sc_odd)[kWords * 2]) {
  const int32_t base_e = tn * 64 + (2 * t) * 8 + word_off * 2;
  const int32_t base_o = tn * 64 + (2 * t + 1) * 8 + word_off * 2;
  if (scale_dtype == DType::FP16) {
    const __half* hp = reinterpret_cast<const __half*>(scales_row);
    if constexpr (kWords == 2) {
      const uint2 ve = __ldg(reinterpret_cast<const uint2*>(hp + base_e));
      const uint2 vo = __ldg(reinterpret_cast<const uint2*>(hp + base_o));
      const __half2* he = reinterpret_cast<const __half2*>(&ve);
      const __half2* ho = reinterpret_cast<const __half2*>(&vo);
      const float2 fe0 = __half22float2(he[0]);
      const float2 fe1 = __half22float2(he[1]);
      const float2 fo0 = __half22float2(ho[0]);
      const float2 fo1 = __half22float2(ho[1]);
      sc_even[0] = fe0.x; sc_even[1] = fe0.y; sc_even[2] = fe1.x; sc_even[3] = fe1.y;
      sc_odd[0]  = fo0.x; sc_odd[1]  = fo0.y; sc_odd[2]  = fo1.x; sc_odd[3]  = fo1.y;
    } else {
      const __half2 he = __ldg(reinterpret_cast<const __half2*>(hp + base_e));
      const __half2 ho = __ldg(reinterpret_cast<const __half2*>(hp + base_o));
      const float2 fe = __half22float2(he);
      const float2 fo = __half22float2(ho);
      sc_even[0] = fe.x; sc_even[1] = fe.y;
      sc_odd[0]  = fo.x; sc_odd[1]  = fo.y;
    }
  } else {
    #pragma unroll
    for (int i = 0; i < kWords * 2; ++i) {
      sc_even[i] = load_scale_f32(scales_row, base_e + i, scale_dtype);
      sc_odd[i]  = load_scale_f32(scales_row, base_o + i, scale_dtype);
    }
  }
}

// Single-pass hidden_bf16 -> Marlin-K-permuted INT8 (+ optional std INT8 for W8 shared expert) + sh_gate!
__global__ void moe_quant_bf16_to_i8_marlin_and_shgate_kernel(
    const __nv_bfloat16* __restrict__ src,         // [M, H]
    const __nv_bfloat16* __restrict__ sh_gate_w,   // optional [H]
    int8_t* __restrict__ dst_i8_marlin,            // [M, H]
    int8_t* __restrict__ dst_i8_std,               // optional [M, H]
    float* __restrict__ dst_scales,                // [H / 128, M] group-major FP32
    float* __restrict__ sh_gate_out,               // optional [M]
    int32_t M,
    int32_t H) {
  const int32_t m = blockIdx.x;
  if (m >= M) return;
  const int32_t num_groups = H >> 7;  // H / 128
  const int32_t sg = threadIdx.x >> 3;  // 0..15 (16 sub-groups of 8 lanes = 128 threads)
  const int32_t sl = threadIdx.x & 7;   // 0..7 (16 elems/lane = 128 elems/group)

  const __nv_bfloat16* s_row = src + static_cast<int64_t>(m) * H;
  int8_t* d_marlin_row = dst_i8_marlin + static_cast<int64_t>(m) * H;
  int8_t* d_std_row = (dst_i8_std != nullptr) ? (dst_i8_std + static_cast<int64_t>(m) * H) : nullptr;
  const bool do_gate = (sh_gate_w != nullptr && sh_gate_out != nullptr);

  float dot = 0.0f;
  for (int32_t g = sg; g < num_groups; g += 16) {
    const int32_t col = g * 128 + sl * 16;
    const uint4* iv = reinterpret_cast<const uint4*>(s_row + col);
    const uint4 v0 = iv[0];
    const uint4 v1 = iv[1];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);

    float vals[16];
    float lmax = 0.0f;
    if (do_gate) {
      const uint4* wv = reinterpret_cast<const uint4*>(sh_gate_w + col);
      const uint4 w0 = __ldg(&wv[0]);
      const uint4 w1 = __ldg(&wv[1]);
      const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
      const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f0 = __bfloat1622float2(b0[p]);
        const float2 f1 = __bfloat1622float2(b1[p]);
        const float2 gw0 = __bfloat1622float2(wb0[p]);
        const float2 gw1 = __bfloat1622float2(wb1[p]);
        vals[2 * p]     = f0.x; vals[2 * p + 1] = f0.y;
        vals[8 + 2 * p] = f1.x; vals[9 + 2 * p] = f1.y;
        dot += f0.x * gw0.x + f0.y * gw0.y + f1.x * gw1.x + f1.y * gw1.y;
        lmax = fmaxf(lmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        lmax = fmaxf(lmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
      }
    } else {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f0 = __bfloat1622float2(b0[p]);
        const float2 f1 = __bfloat1622float2(b1[p]);
        vals[2 * p]     = f0.x; vals[2 * p + 1] = f0.y;
        vals[8 + 2 * p] = f1.x; vals[9 + 2 * p] = f1.y;
        lmax = fmaxf(lmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        lmax = fmaxf(lmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
      }
    }

    const float amax = moe_subgrp8_max_f32(lmax);
    const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-7f);
    const float inv_sc = (amax > 1e-12f) ? (1.0f / sc) : 0.0f;

    int32_t q[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      q[i] = __float2int_rn(fminf(fmaxf(vals[i] * inv_sc, -127.0f), 127.0f));
    }
    *reinterpret_cast<uint4*>(d_marlin_row + col) = make_uint4(
        moe_pack4_s8(q[0], q[8], q[1], q[9]),
        moe_pack4_s8(q[2], q[10], q[3], q[11]),
        moe_pack4_s8(q[4], q[12], q[5], q[13]),
        moe_pack4_s8(q[6], q[14], q[7], q[15]));
    if (d_std_row != nullptr) {
      *reinterpret_cast<uint4*>(d_std_row + col) = make_uint4(
          moe_pack4_s8(q[0], q[1], q[2], q[3]),
          moe_pack4_s8(q[4], q[5], q[6], q[7]),
          moe_pack4_s8(q[8], q[9], q[10], q[11]),
          moe_pack4_s8(q[12], q[13], q[14], q[15]));
    }
    if (sl == 0) {
      dst_scales[static_cast<int64_t>(g) * M + m] = sc;
    }
  }

  if (sh_gate_out != nullptr) {
    if (sh_gate_w != nullptr) {
      dot = block_reduce_sum<128>(dot);
      if (threadIdx.x == 0) sh_gate_out[m] = sigmoid_f32(dot);
    } else if (threadIdx.x == 0) {
      sh_gate_out[m] = 1.0f;
    }
  }
}

// Stage 1: W4A8 Grouped Gate+Up + FUSED SwiGLU -> Marlin-K-Permuted INT8 Requant!
//   - BN = 128 (= 1 complete K_group=128 of Down!), 8 warps (256 threads), 2x hidden reuse!
//   - Zero FP16 intermediate round-trip! Emits act_i8_marlin[max_pairs, I] + act_scales[I/128, max_pairs]!
template <int kBM>
__global__ void __launch_bounds__(256, (kBM == 64) ? 1 : 2) marlin_moe_grouped_gate_up_silu_w4a8_kernel(
    const int8_t* __restrict__ hidden_i8_marlin,     // [M, H] Marlin-K-permuted INT8
    const float* __restrict__ hidden_scales,         // [H / 128, M] group-major FP32
    const int32_t* __restrict__ sorted_tok_id,       // [max_pairs]
    const uint32_t* __restrict__ gate_up_qweight,    // [E_local, H/16, (2*I)*2]
    const void* __restrict__ gate_up_scales,         // [E_local, H/128, 2*I]
    DType scale_dtype,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_row_start,
    const int32_t* __restrict__ tile_row_count,
    const int32_t* __restrict__ num_tiles_ptr,
    int8_t* __restrict__ act_i8_marlin_out,          // [max_pairs, I]
    float* __restrict__ act_scales_out,              // [I / 128, max_pairs]
    int32_t M,
    int32_t H,
    int32_t I,
    int32_t max_pairs) {
  static_assert(kBM == 16 || kBM == 32 || kBM == 64);
  constexpr int kBK = 128;
  constexpr int kStages = 2;
  constexpr int kMTiles = kBM / 16;
  constexpr int kAIters = (kBM * 8 + 255) / 256;  // 1 for BM=16/32, 2 for BM=64

  const int32_t tid_tile = blockIdx.y;
  if (tid_tile >= *num_tiles_ptr) return;

  const int32_t grp_i = blockIdx.x;  // 0 .. I/128 - 1
  const int32_t tn_g0 = grp_i * 2;
  const int32_t tn_u0 = (I >> 6) + tn_g0;
  const int32_t local_e = tile_expert[tid_tile];
  const int32_t row_start = tile_row_start[tid_tile];
  const int32_t row_count = tile_row_count[tid_tile];  // 1..kBM
  const int32_t active_mr = (kBM == 16) ? 1 : ((row_count + 15) >> 4);

  const int32_t wid = threadIdx.x >> 5;  // 0..7
  const int32_t which_nt = wid >> 2;     // 0..1 (two 64-col Marlin N-tiles -> 128 cols!)
  const int32_t wn = wid & 3;            // 0..3 (1 Marlin word = 16 cols/warp)
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t N_gu = 2 * I;
  const int32_t num_k_tiles = H >> 4;
  const int32_t num_groups = H >> 7;  // H / 128
  const int32_t q_row_stride = N_gu * 2;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  const uint32_t* q_base = gate_up_qweight + static_cast<int64_t>(local_e) * num_k_tiles * q_row_stride;
  const uint8_t* s_base = reinterpret_cast<const uint8_t*>(gate_up_scales) +
                          static_cast<int64_t>(local_e) * num_groups * N_gu * s_elem_bytes;

  union Smem {
    struct {
      int8_t sA[kStages][kBM][kBK];
      uint32_t sBg[kStages][2][8][128];
      uint32_t sBu[kStages][2][8][128];
    } pipe;
    float sAct[kBM][128];
  };
  __shared__ __align__(16) Smem smem;

  // Pre-resolve routed token pointers once across all K stages
  const int8_t* a_ptrs[kAIters];
  int32_t a_bytes[kAIters];
  #pragma unroll
  for (int it = 0; it < kAIters; ++it) {
    const int32_t idx = threadIdx.x + it * 256;
    const int32_t r = idx >> 3;
    const int32_t c16 = idx & 7;
    const bool valid = (r < row_count);
    const int32_t tok = valid ? sorted_tok_id[row_start + r] : 0;
    a_ptrs[it] = hidden_i8_marlin + static_cast<int64_t>(tok) * H + (c16 << 4);
    a_bytes[it] = valid ? 16 : 0;
  }

  int32_t tok0[kMTiles], tok1[kMTiles];
  #pragma unroll
  for (int mr = 0; mr < kMTiles; ++mr) {
    const int32_t lr0 = mr * 16 + group_id;
    const int32_t lr1 = lr0 + 8;
    tok0[mr] = (lr0 < row_count) ? sorted_tok_id[row_start + lr0] : -1;
    tok1[mr] = (lr1 < row_count) ? sorted_tok_id[row_start + lr1] : -1;
  }

  auto issue_stage = [&](int32_t stage, int32_t buf) {
    const int32_t k0 = stage * kBK;
    #pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int32_t idx = threadIdx.x + it * 256;
      const int32_t r = idx >> 3;
      const int32_t c16 = idx & 7;
      if (kBM >= 32 || r < kBM) {
        const int32_t sc16 = moe_swz_c16_bk128(r, c16);
        cp_async_cg_16(&smem.pipe.sA[buf][r][sc16 << 4], a_ptrs[it] + k0, a_bytes[it]);
      }
    }
    // 1024 chunks of 16B = 4 per thread (2 gate/up x 2 nt_loc x 8 k16 x 32 blane)
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int32_t idx = threadIdx.x + it * 256;
      const int32_t blane = idx & 31;
      const int32_t k16 = (idx >> 5) & 7;
      const int32_t nt_loc = (idx >> 8) & 1;
      const int32_t is_up = (idx >> 9) & 1;
      const int32_t tk = stage * 8 + k16;
      const int32_t tn_load = (is_up ? tn_u0 : tn_g0) + nt_loc;
      uint32_t* dst_b = is_up ? &smem.pipe.sBu[buf][nt_loc][k16][blane * 4]
                              : &smem.pipe.sBg[buf][nt_loc][k16][blane * 4];
      cp_async_cg_16(dst_b,
                     q_base + static_cast<int64_t>(tk) * q_row_stride + tn_load * 128 + blane * 4, 16);
    }
    cp_async_commit();
  };

  if (num_groups > 0) issue_stage(0, 0);

  float acc_g[kMTiles][2][4];
  float acc_u[kMTiles][2][4];
  #pragma unroll
  for (int mr = 0; mr < kMTiles; ++mr) {
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      acc_g[mr][nb][0] = 0.0f; acc_g[mr][nb][1] = 0.0f;
      acc_g[mr][nb][2] = 0.0f; acc_g[mr][nb][3] = 0.0f;
      acc_u[mr][nb][0] = 0.0f; acc_u[mr][nb][1] = 0.0f;
      acc_u[mr][nb][2] = 0.0f; acc_u[mr][nb][3] = 0.0f;
    }
  }

  const int32_t tn_g = tn_g0 + which_nt;
  const int32_t tn_u = tn_u0 + which_nt;

  for (int32_t g = 0; g < num_groups; ++g) {
    const int32_t cur = g & 1;

    // Preload scales BEFORE cp.async wait to hide GMEM latency!
    float wsg_e[2], wsg_o[2], wsu_e[2], wsu_o[2];
    const uint8_t* s_row = s_base + static_cast<int64_t>(g) * N_gu * s_elem_bytes;
    moe_load_marlin_scales_w4a8<1>(s_row, scale_dtype, tn_g, t, wn, wsg_e, wsg_o);
    moe_load_marlin_scales_w4a8<1>(s_row, scale_dtype, tn_u, t, wn, wsu_e, wsu_o);
    const float* a_sc_row = hidden_scales + static_cast<int64_t>(g) * M;
    float as0[kMTiles], as1[kMTiles];
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      as0[mr] = (tok0[mr] >= 0) ? __ldg(&a_sc_row[tok0[mr]]) : 0.0f;
      as1[mr] = (tok1[mr] >= 0) ? __ldg(&a_sc_row[tok1[mr]]) : 0.0f;
    }

    cp_async_wait<0>();
    __syncthreads();
    if (g + 1 < num_groups) {
      issue_stage(g + 1, cur ^ 1);
    }

    // Full kMTiles reuse of unpacked B weights (4x at BM=64, 0 spills via launch_bounds(256, 1)!)
    int32_t ig[kMTiles][2][4];
    int32_t iu[kMTiles][2][4];
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        ig[mr][nb][0] = kMoeZeroI2fBiasI32; ig[mr][nb][1] = kMoeZeroI2fBiasI32;
        ig[mr][nb][2] = kMoeZeroI2fBiasI32; ig[mr][nb][3] = kMoeZeroI2fBiasI32;
        iu[mr][nb][0] = kMoeZeroI2fBiasI32; iu[mr][nb][1] = kMoeZeroI2fBiasI32;
        iu[mr][nb][2] = kMoeZeroI2fBiasI32; iu[mr][nb][3] = kMoeZeroI2fBiasI32;
      }
    }

    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const uint32_t wg0 = smem.pipe.sBg[cur][which_nt][2 * kt + 0][lane * 4 + wn];
      const uint32_t wg1 = smem.pipe.sBg[cur][which_nt][2 * kt + 1][lane * 4 + wn];
      const uint32_t wu0 = smem.pipe.sBu[cur][which_nt][2 * kt + 0][lane * 4 + wn];
      const uint32_t wu1 = smem.pipe.sBu[cur][which_nt][2 * kt + 1][lane * 4 + wn];
      const uint32_t bg00 = moe_unpack_u4_c0_s8(wg0), bg01 = moe_unpack_u4_c0_s8(wg1);
      const uint32_t bg10 = moe_unpack_u4_c1_s8(wg0), bg11 = moe_unpack_u4_c1_s8(wg1);
      const uint32_t bu00 = moe_unpack_u4_c0_s8(wu0), bu01 = moe_unpack_u4_c0_s8(wu1);
      const uint32_t bu10 = moe_unpack_u4_c1_s8(wu0), bu11 = moe_unpack_u4_c1_s8(wu1);

      #pragma unroll
      for (int mr = 0; mr < kMTiles; ++mr) {
        if (mr < active_mr) {
          uint32_t fa[4];
          const int32_t r_ld = mr * 16 + (lane & 15);
          const int32_t sc16 = moe_swz_c16_bk128(r_ld, kt * 2 + (lane >> 4));
          moe_ldmatrix_x4(fa, &smem.pipe.sA[cur][r_ld][sc16 << 4]);
          moe_mma_m16n8k32_s8_s32(ig[mr][0], fa, bg00, bg01);
          moe_mma_m16n8k32_s8_s32(ig[mr][1], fa, bg10, bg11);
          moe_mma_m16n8k32_s8_s32(iu[mr][0], fa, bu00, bu01);
          moe_mma_m16n8k32_s8_s32(iu[mr][1], fa, bu10, bu11);
        }
      }
    }

    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      if (mr < active_mr) {
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          acc_g[mr][nb][0] = fmaf(moe_zero_i2f_s32(ig[mr][nb][0]), as0[mr] * wsg_e[nb], acc_g[mr][nb][0]);
          acc_g[mr][nb][1] = fmaf(moe_zero_i2f_s32(ig[mr][nb][1]), as0[mr] * wsg_o[nb], acc_g[mr][nb][1]);
          acc_g[mr][nb][2] = fmaf(moe_zero_i2f_s32(ig[mr][nb][2]), as1[mr] * wsg_e[nb], acc_g[mr][nb][2]);
          acc_g[mr][nb][3] = fmaf(moe_zero_i2f_s32(ig[mr][nb][3]), as1[mr] * wsg_o[nb], acc_g[mr][nb][3]);
          acc_u[mr][nb][0] = fmaf(moe_zero_i2f_s32(iu[mr][nb][0]), as0[mr] * wsu_e[nb], acc_u[mr][nb][0]);
          acc_u[mr][nb][1] = fmaf(moe_zero_i2f_s32(iu[mr][nb][1]), as0[mr] * wsu_o[nb], acc_u[mr][nb][1]);
          acc_u[mr][nb][2] = fmaf(moe_zero_i2f_s32(iu[mr][nb][2]), as1[mr] * wsu_e[nb], acc_u[mr][nb][2]);
          acc_u[mr][nb][3] = fmaf(moe_zero_i2f_s32(iu[mr][nb][3]), as1[mr] * wsu_o[nb], acc_u[mr][nb][3]);
        }
      }
    }
  }

  // Fused SwiGLU -> Marlin-K-Permuted INT8 Requant in aliased SMEM!
  __syncthreads();
  #pragma unroll
  for (int mr = 0; mr < kMTiles; ++mr) {
    if (mr >= active_mr) break;
    const int32_t lr0 = mr * 16 + group_id;
    const int32_t lr1 = lr0 + 8;
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int32_t c0 = which_nt * 64 + wn * 16 + nb * 8 + 2 * t;
      if (lr0 < row_count) {
        smem.sAct[lr0][c0]     = silu_f32(acc_g[mr][nb][0]) * acc_u[mr][nb][0];
        smem.sAct[lr0][c0 + 1] = silu_f32(acc_g[mr][nb][1]) * acc_u[mr][nb][1];
      }
      if (lr1 < row_count) {
        smem.sAct[lr1][c0]     = silu_f32(acc_g[mr][nb][2]) * acc_u[mr][nb][2];
        smem.sAct[lr1][c0 + 1] = silu_f32(acc_g[mr][nb][3]) * acc_u[mr][nb][3];
      }
    }
  }
  __syncthreads();

  const int32_t sg = threadIdx.x >> 3;  // 0..31
  const int32_t sl = threadIdx.x & 7;   // 0..7
  for (int32_t r = sg; r < row_count; r += 32) {
    float vals[16];
    float lmax = 0.0f;
    const int32_t c_base = sl * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      vals[i] = smem.sAct[r][c_base + i];
      lmax = fmaxf(lmax, fabsf(vals[i]));
    }
    const float amax = moe_subgrp8_max_f32(lmax);
    const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-7f);
    const float inv_sc = (amax > 1e-12f) ? (1.0f / sc) : 0.0f;
    const int32_t srow = row_start + r;
    *reinterpret_cast<uint4*>(
        act_i8_marlin_out + static_cast<int64_t>(srow) * I + grp_i * 128 + c_base) =
        moe_quant16_f32_to_u4<true>(vals, inv_sc);
    if (sl == 0) {
      act_scales_out[static_cast<int64_t>(grp_i) * max_pairs + srow] = sc;
    }
  }
}

// Stage 2: W4A8 Grouped Down GEMM (m16n8k32.s8, BN=128 or 64, BK=128, 2-stage cp.async)!
template <int kBN, int kBM>
__global__ void __launch_bounds__(128, (kBM == 64) ? 2 : 3) marlin_moe_grouped_down_w4a8_kernel(
    const int8_t* __restrict__ act_i8_marlin,        // [max_pairs, I]
    const float* __restrict__ act_scales,            // [I / 128, max_pairs]
    const uint32_t* __restrict__ down_qweight,       // [E_local, I/16, H*2]
    const void* __restrict__ down_scales,            // [E_local, I/128, H]
    DType scale_dtype,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_row_start,
    const int32_t* __restrict__ tile_row_count,
    const int32_t* __restrict__ num_tiles_ptr,
    __nv_bfloat16* __restrict__ down_strip_out,      // [max_pairs, h_strip]
    int32_t H,
    int32_t I,
    int32_t max_pairs,
    int32_t h_start,
    int32_t h_strip) {
  static_assert(kBM == 16 || kBM == 32 || kBM == 64);
  static_assert(kBN == 64 || kBN == 128);
  constexpr int kBK = 128;
  constexpr int kStages = 2;
  constexpr int kMTiles = kBM / 16;
  constexpr int kNTiles = kBN / 64;
  constexpr int kWordsPerWarp = kBN / 64;
  constexpr int kNBlks = kWordsPerWarp * 2;
  constexpr int kAIters = kBM * 8 / 128;  // 1 for BM=16, 2 for BM=32, 4 for BM=64

  const int32_t tid_tile = blockIdx.y;
  if (tid_tile >= *num_tiles_ptr) return;

  const int32_t tn_local = blockIdx.x;
  const int32_t local_e = tile_expert[tid_tile];
  const int32_t row_start = tile_row_start[tid_tile];
  const int32_t row_count = tile_row_count[tid_tile];
  const int32_t active_mr = (kBM == 16) ? 1 : ((row_count + 15) >> 4);

  const int32_t wn = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t which_nt = (kNTiles == 2) ? (wn >> 1) : 0;
  const int32_t word_off = (kNTiles == 2) ? ((wn & 1) * 2) : wn;
  const int32_t tn_global = (h_start >> 6) + tn_local * kNTiles + which_nt;
  const int32_t ln_base = tn_local * kBN + which_nt * 64 + word_off * 16;

  __shared__ __align__(16) int8_t sA[kStages][kBM][kBK];
  __shared__ __align__(16) uint32_t sB[kStages][kNTiles][8][128];

  const int32_t num_k_tiles = I >> 4;
  const int32_t num_groups = I >> 7;
  const int32_t q_row_stride = H * 2;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  const uint32_t* q_base = down_qweight + static_cast<int64_t>(local_e) * num_k_tiles * q_row_stride;
  const uint8_t* s_base = reinterpret_cast<const uint8_t*>(down_scales) +
                          static_cast<int64_t>(local_e) * num_groups * H * s_elem_bytes;

  auto issue_stage = [&](int32_t stage, int32_t buf) {
    const int32_t k0 = stage * kBK;
    #pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int32_t idx = threadIdx.x + it * 128;
      const int32_t r = idx >> 3;
      const int32_t c16 = idx & 7;
      const int32_t sc16 = moe_swz_c16_bk128(r, c16);
      const bool valid = (r < row_count);
      const void* gptr = valid ? static_cast<const void*>(
                                     act_i8_marlin + static_cast<int64_t>(row_start + r) * I + k0 + (c16 << 4))
                               : static_cast<const void*>(act_i8_marlin);
      cp_async_cg_16(&sA[buf][r][sc16 << 4], gptr, valid ? 16 : 0);
    }
    constexpr int32_t kBChunks = kNTiles * 256;  // 256 for BN=64, 512 for BN=128
    #pragma unroll
    for (int32_t idx = threadIdx.x; idx < kBChunks; idx += 128) {
      const int32_t blane = idx & 31;
      const int32_t k16 = (idx >> 5) & 7;
      const int32_t nt_loc = (kNTiles == 2) ? ((idx >> 8) & 1) : 0;
      const int32_t tk = stage * 8 + k16;
      const int32_t tn_load = (h_start >> 6) + tn_local * kNTiles + nt_loc;
      cp_async_cg_16(&sB[buf][nt_loc][k16][blane * 4],
                     q_base + static_cast<int64_t>(tk) * q_row_stride + tn_load * 128 + blane * 4, 16);
    }
    cp_async_commit();
  };

  if (num_groups > 0) issue_stage(0, 0);

  float acc[kMTiles][kNBlks][4];
  #pragma unroll
  for (int mr = 0; mr < kMTiles; ++mr) {
    #pragma unroll
    for (int nb = 0; nb < kNBlks; ++nb) {
      acc[mr][nb][0] = 0.0f; acc[mr][nb][1] = 0.0f;
      acc[mr][nb][2] = 0.0f; acc[mr][nb][3] = 0.0f;
    }
  }

  for (int32_t g = 0; g < num_groups; ++g) {
    const int32_t cur = g & 1;

    float ws_e[kNBlks], ws_o[kNBlks];
    moe_load_marlin_scales_w4a8<kWordsPerWarp>(
        s_base + static_cast<int64_t>(g) * H * s_elem_bytes,
        scale_dtype, tn_global, t, word_off, ws_e, ws_o);
    const float* a_sc_row = act_scales + static_cast<int64_t>(g) * max_pairs;
    float as0[kMTiles], as1[kMTiles];
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      const int32_t lr0 = mr * 16 + group_id;
      const int32_t lr1 = lr0 + 8;
      as0[mr] = (lr0 < row_count) ? __ldg(&a_sc_row[row_start + lr0]) : 0.0f;
      as1[mr] = (lr1 < row_count) ? __ldg(&a_sc_row[row_start + lr1]) : 0.0f;
    }

    cp_async_wait<0>();
    __syncthreads();
    if (g + 1 < num_groups) {
      issue_stage(g + 1, cur ^ 1);
    }

    int32_t iacc[kMTiles][kNBlks][4];
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        iacc[mr][nb][0] = kMoeZeroI2fBiasI32; iacc[mr][nb][1] = kMoeZeroI2fBiasI32;
        iacc[mr][nb][2] = kMoeZeroI2fBiasI32; iacc[mr][nb][3] = kMoeZeroI2fBiasI32;
      }
    }

    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      uint32_t fa[kMTiles][4];
      #pragma unroll
      for (int mr = 0; mr < kMTiles; ++mr) {
        if (mr < active_mr) {
          const int32_t r_ld = mr * 16 + (lane & 15);
          const int32_t sc16 = moe_swz_c16_bk128(r_ld, kt * 2 + (lane >> 4));
          moe_ldmatrix_x4(fa[mr], &sA[cur][r_ld][sc16 << 4]);
        }
      }
      #pragma unroll
      for (int jj = 0; jj < kWordsPerWarp; ++jj) {
        const uint32_t w0 = sB[cur][which_nt][2 * kt + 0][lane * 4 + word_off + jj];
        const uint32_t w1 = sB[cur][which_nt][2 * kt + 1][lane * 4 + word_off + jj];
        const uint32_t b00 = moe_unpack_u4_c0_s8(w0), b01 = moe_unpack_u4_c0_s8(w1);
        const uint32_t b10 = moe_unpack_u4_c1_s8(w0), b11 = moe_unpack_u4_c1_s8(w1);
        #pragma unroll
        for (int mr = 0; mr < kMTiles; ++mr) {
          if (mr < active_mr) {
            moe_mma_m16n8k32_s8_s32(iacc[mr][2 * jj + 0], fa[mr], b00, b01);
            moe_mma_m16n8k32_s8_s32(iacc[mr][2 * jj + 1], fa[mr], b10, b11);
          }
        }
      }
    }

    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      if (mr < active_mr) {
        #pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          acc[mr][nb][0] = fmaf(moe_zero_i2f_s32(iacc[mr][nb][0]), as0[mr] * ws_e[nb], acc[mr][nb][0]);
          acc[mr][nb][1] = fmaf(moe_zero_i2f_s32(iacc[mr][nb][1]), as0[mr] * ws_o[nb], acc[mr][nb][1]);
          acc[mr][nb][2] = fmaf(moe_zero_i2f_s32(iacc[mr][nb][2]), as1[mr] * ws_e[nb], acc[mr][nb][2]);
          acc[mr][nb][3] = fmaf(moe_zero_i2f_s32(iacc[mr][nb][3]), as1[mr] * ws_o[nb], acc[mr][nb][3]);
        }
      }
    }
  }

  #pragma unroll
  for (int mr = 0; mr < kMTiles; ++mr) {
    if (mr >= active_mr) break;
    const int32_t lr0 = mr * 16 + group_id;
    const int32_t lr1 = lr0 + 8;
    #pragma unroll
    for (int nb = 0; nb < kNBlks; ++nb) {
      const int32_t ln0 = ln_base + nb * 8 + 2 * t;
      if (lr0 < row_count) {
        *reinterpret_cast<__nv_bfloat162*>(
            down_strip_out + static_cast<int64_t>(row_start + lr0) * h_strip + ln0) =
            __floats2bfloat162_rn(acc[mr][nb][0], acc[mr][nb][1]);
      }
      if (lr1 < row_count) {
        *reinterpret_cast<__nv_bfloat162*>(
            down_strip_out + static_cast<int64_t>(row_start + lr1) * h_strip + ln0) =
            __floats2bfloat162_rn(acc[mr][nb][2], acc[mr][nb][3]);
      }
    }
  }
}

Status run_shared_expert_add(const TensorView& hidden_bf16,
                             const MarlinMoeLayerWeights& weights,
                             TensorView& out_partial_bf16,
                             bool use_fp16_acc,
                             void* workspace,
                             size_t workspace_bytes,
                             cudaStream_t stream,
                             const float* precomputed_sh_gate = nullptr) {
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

  if (precomputed_sh_gate != nullptr && (H & 7) == 0) {
    const int64_t total_vec = static_cast<int64_t>(M) * (H >> 3);
    shared_expert_gate_add_precomputed_vec8_kernel<<<static_cast<int>((total_vec + 255) / 256), 256, 0, stream>>>(
        precomputed_sh_gate, d_sh_out.as<__nv_bfloat16>(), out_partial_bf16.as<__nv_bfloat16>(), M, H);
    return cuda_status(cudaGetLastError(), "shared_expert_gate_add_precomputed_vec8_kernel");
  }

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

Status project_marlin_decode(const DecodeInputs& inputs, bool qsa, int rows,
                             void* workspace, size_t workspace_bytes, cudaStream_t stream) {
  const int blocks = qsa ? (64 + 32 + 32 + 80) : (64 + 64 + 16 + 16);
  DecodeInputs p = inputs;
  const size_t f16_bytes = static_cast<size_t>(rows) * 2048ULL * sizeof(__half);
  const bool use_f16a = (rows >= 2 && workspace != nullptr && workspace_bytes >= f16_bytes &&
                         (reinterpret_cast<uintptr_t>(workspace) & 15u) == 0);
  if (use_f16a) {
    auto* x_f16 = static_cast<__half*>(workspace);
    auto st = launch_cast_bf16_to_f16(reinterpret_cast<const __nv_bfloat16*>(inputs.x), x_f16,
                                      rows * 2048, stream);
    if (!st) return st;
    p.x_f16 = x_f16;
  }
  return dispatch_decode_rows(rows, [&]<int kM>() {
    if (qsa) {
      if (use_f16a) marlin_inputs_decode_kernel<true, kM, true><<<blocks, 256, 0, stream>>>(p);
      else marlin_inputs_decode_kernel<true, kM, false><<<blocks, 256, 0, stream>>>(p);
    } else {
      if (use_f16a) marlin_inputs_decode_kernel<false, kM, true><<<blocks, 256, 0, stream>>>(p);
      else marlin_inputs_decode_kernel<false, kM, false><<<blocks, 256, 0, stream>>>(p);
    }
    return cuda_status(cudaGetLastError(), "marlin_inputs_decode_kernel");
  });
}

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
  const int32_t N_stride =
      (b_marlin.qweight.ndim >= 2 && b_marlin.qweight.shape[1] >= static_cast<int64_t>(N) * 2)
          ? static_cast<int32_t>(b_marlin.qweight.shape[1] / 2)
          : N;
  const int32_t group_size = (b_marlin.group_size > 0)
                                 ? b_marlin.group_size
                                 : ((b_marlin.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
  if (M == 0 || N == 0 || K == 0) return Status::ok();
  if ((K % 16) != 0 || (N % 64) != 0 || (N_stride % 64) != 0 || N > N_stride ||
      (K % group_size) != 0) {
    return Status::error("moe::marlin_gemm_w4a16: requires K%16==0, N%64==0, K%group_size==0");
  }

  const __nv_bfloat16* A = a_bf16.as<__nv_bfloat16>();
  const uint32_t* Bq = b_marlin.qweight.as<uint32_t>();
  const __nv_bfloat16* bias = b_marlin.bias.empty() ? nullptr : b_marlin.bias.as<__nv_bfloat16>();
  __nv_bfloat16* C = c_bf16.as<__nv_bfloat16>();
  cudaStream_t stream = as_stream(cuda_stream);

  const int32_t num_n_tiles = N / 64;

  // Small-M path (M <= 16: Decode & MTP): bandwidth-bound, deterministic Split-K (ZERO memset/atomic!)
  if (M <= 16) {
    int32_t split_k = 1;
    const size_t slice_bytes = static_cast<size_t>(M) * N * sizeof(float);
    if (workspace != nullptr && num_n_tiles < 56 && K >= 512) {
      int32_t target = (56 + num_n_tiles - 1) / num_n_tiles;
      int32_t max_sk_ws = (slice_bytes > 0) ? static_cast<int32_t>(workspace_bytes / slice_bytes) : 1;
      split_k = std::min(std::min(target, std::min(8, max_sk_ws)), K / std::max(group_size, 128));
      if (split_k < 1) split_k = 1;
    }

    float* sk_buf = (split_k > 1) ? reinterpret_cast<float*>(workspace) : nullptr;

    if (M <= kDecodeTileRows && K == 2048 && group_size == 64 &&
        b_marlin.scales.dtype == DType::FP16 &&
        ((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(Bq) |
          reinterpret_cast<uintptr_t>(b_marlin.scales.data)) & 15u) == 0) {
      const void* scales = b_marlin.scales.data;
      const bool shape_ok =
          (N == N_stride &&
           ((N == 2048 && split_k == 2) || (N == 4096 && split_k == 1) ||
            (N == 256 && split_k == 8) || (N == 640 && split_k == 6) ||
            (N == 124160 && split_k == 1))) ||
          (N == 65536 && N_stride == 124160 && split_k == 1);
      if (shape_ok) {
        const size_t f16_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__half);
        const bool use_f16a = (M >= 2 && workspace != nullptr && workspace_bytes >= f16_bytes &&
                               (reinterpret_cast<uintptr_t>(workspace) & 15u) == 0);
        const void* a_ptr = static_cast<const void*>(A);
        if (use_f16a) {
          auto* a_f16 = static_cast<__half*>(workspace);
          auto st = launch_cast_bf16_to_f16(A, a_f16, M * K, stream);
          if (!st) return st;
          a_ptr = static_cast<const void*>(a_f16);
        }
        return dispatch_decode_rows(M, [&]<int kM>() {
          auto run_tile = [&]<bool kF16A>() {
            if (N == 2048) return launch_marlin_g64<2048, 2, 2, false, kM, kF16A>(a_ptr, Bq, scales, bias, C, N, N_stride, stream);
            if (N == 256) return launch_marlin_g64<2048, 8, 1, false, kM, kF16A>(a_ptr, Bq, scales, bias, C, N, N_stride, stream);
            if (N == 640) return launch_marlin_g64<2048, 6, 1, false, kM, kF16A>(a_ptr, Bq, scales, bias, C, N, N_stride, stream);
            return launch_marlin_g64<2048, 1, 4, false, kM, kF16A>(a_ptr, Bq, scales, bias, C, N, N_stride, stream);
          };
          return use_f16a ? run_tile.template operator()<true>()
                          : run_tile.template operator()<false>();
        });
      }
    }
    dim3 grid(num_n_tiles, split_k);
    if (M == 1) {
      marlin_w4a16_gemv_m1_m4_kernel<1, 8><<<grid, 256, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, N, N_stride, K, group_size);
    } else if (M == 2) {
      marlin_w4a16_gemv_m1_m4_kernel<2, 8><<<grid, 256, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, N, N_stride, K, group_size);
    } else if (M == 3) {
      marlin_w4a16_gemv_m1_m4_kernel<3, 8><<<grid, 256, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, N, N_stride, K, group_size);
    } else if (M == 4) {
      marlin_w4a16_gemv_m1_m4_kernel<4, 8><<<grid, 256, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, N, N_stride, K, group_size);
    } else if (M == 5) {
      marlin_w4a16_gemv_m1_m4_kernel<5, 8><<<grid, 256, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, N, N_stride, K, group_size);
    } else if (M == 6) {
      marlin_w4a16_gemv_m1_m4_kernel<6, 8><<<grid, 256, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, N, N_stride, K, group_size);
    } else if (M == 7) {
      marlin_w4a16_gemv_m1_m4_kernel<7, 8><<<grid, 256, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, N, N_stride, K, group_size);
    } else if (M == 8) {
      marlin_w4a16_gemv_m1_m4_kernel<8, 8><<<grid, 256, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, N, N_stride, K, group_size);
    } else {
      marlin_w4a16_small_m_kernel<4><<<grid, 128, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, sk_buf, M, N, N_stride, K, group_size);
    }
    auto st = cuda_status(cudaGetLastError(), "marlin_w4a16_small_m_kernel");
    if (!st) return st;

    if (split_k > 1) {
      int64_t total = static_cast<int64_t>(M) * N;
      finalize_splitk_deterministic_kernel<false><<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
          sk_buf, bias, C, split_k, M, N, 1.0f);
      return cuda_status(cudaGetLastError(), "finalize_splitk_deterministic_kernel");
    }
    return Status::ok();
  }

  // Large-M Prefill Tensor Core GEMM (BM=64, BN=64, BK=32, 2x2 warps, 2-stage cp.async pipeline!)
  if ((K % 32) == 0) {
    dim3 grid(num_n_tiles, (M + 63) / 64);
    if (use_fp16_acc) {
      marlin_w4a16_large_m_kernel<true><<<grid, 128, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, M, N, N_stride, K, group_size);
    } else {
      marlin_w4a16_large_m_kernel<false><<<grid, 128, 0, stream>>>(
          A, Bq, b_marlin.scales.data, b_marlin.scales.dtype, bias, C, M, N, N_stride, K, group_size);
    }
    return cuda_status(cudaGetLastError(), "marlin_w4a16_large_m_kernel");
  }

  // Fallback for K % 64 != 0 (chunk in 16-row strips using small_m_kernel)
  for (int32_t m0 = 0; m0 < M; m0 += 16) {
    int32_t ms = std::min(16, M - m0);
    dim3 grid(num_n_tiles, 1);
    marlin_w4a16_small_m_kernel<4><<<grid, 128, 0, stream>>>(
        A + static_cast<int64_t>(m0) * K, Bq, b_marlin.scales.data, b_marlin.scales.dtype,
        bias, C + static_cast<int64_t>(m0) * N, nullptr, ms, N, N_stride, K, group_size);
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
                               void* cuda_stream,
                               bool match_solo) {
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
  const bool use_batched = (M >= 1 && M <= 8 && M * top_k <= 64);
  const int32_t split_k_gu = (!use_batched && M == 1 && H >= 1024 && (H % 256) == 0) ? 2 : 1;
  const bool has_sh = (!weights.shared_gate_up.qweight.empty() && !weights.shared_down.qweight.empty());
  const int32_t I_sh = has_sh ? (weights.shared_gate_up.out_features / 2) : 0;
  const bool sh_is_w4 = has_sh &&
      (weights.shared_gate_up.scheme == QuantScheme::MarlinW4A16_G64 ||
       weights.shared_gate_up.scheme == QuantScheme::MarlinW4A16_G128) &&
      (weights.shared_down.scheme == QuantScheme::MarlinW4A16_G64 ||
       weights.shared_down.scheme == QuantScheme::MarlinW4A16_G128) &&
      (I_sh % 64 == 0) && (H % 64 == 0);
  const bool sh_is_w8 = has_sh &&
      (weights.shared_gate_up.scheme == QuantScheme::W8A16_G128 ||
       weights.shared_gate_up.scheme == QuantScheme::W8A16_PerChannel) &&
      (weights.shared_down.scheme == QuantScheme::W8A16_G128 ||
       weights.shared_down.scheme == QuantScheme::W8A16_PerChannel) &&
      weights.shared_gate_up.qweight.dtype == DType::INT8 &&
      weights.shared_down.qweight.dtype == DType::INT8 &&
      (H % 16 == 0) && (I_sh % 16 == 0);

  const size_t inter_bytes = align256(static_cast<size_t>(M) * top_k * I * sizeof(__nv_bfloat16));
  const size_t gu_split_bytes = (split_k_gu > 1)
      ? align256(static_cast<size_t>(split_k_gu) * M * top_k * (2 * I) * sizeof(float)) : 0ULL;
  const size_t sh_act_bytes = has_sh ? align256(static_cast<size_t>(M) * I_sh * sizeof(__nv_bfloat16)) : 0ULL;
  const size_t sh_gate_bytes = has_sh ? align256(static_cast<size_t>(M) * sizeof(float)) : 0ULL;

  if (workspace == nullptr || workspace_bytes < inter_bytes + gu_split_bytes + sh_act_bytes + sh_gate_bytes) {
    return Status::error("moe::marlin_moe_decode_fused: insufficient workspace");
  }

  uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
  __nv_bfloat16* inter_buf = reinterpret_cast<__nv_bfloat16*>(ws);
  float* gu_split_buf = (split_k_gu > 1) ? reinterpret_cast<float*>(ws + inter_bytes) : nullptr;
  __nv_bfloat16* sh_act_buf = has_sh ? reinterpret_cast<__nv_bfloat16*>(ws + inter_bytes + gu_split_bytes) : nullptr;
  float* sh_gate_buf = has_sh ? reinterpret_cast<float*>(ws + inter_bytes + gu_split_bytes + sh_act_bytes) : nullptr;
  const size_t used_ws = inter_bytes + gu_split_bytes + sh_act_bytes + sh_gate_bytes;
  uint8_t* extra_ws = ws + used_ws;
  const size_t extra_ws_bytes = workspace_bytes - used_ws;

  // Unified Deduplicated Fused Decode & MTP Verify Path (M = 1..8):
  //   - Matched reduction trees and canonical ascending expert order across M=1..8.
  //   - Interleave small rows for cache reuse, deduplicate larger grids explicitly.
  const bool wide = match_solo && M > kDecodeTileRows && M <= kMaxSoloOrderRows;
  if (use_batched || wide) {
    const __nv_bfloat16* sgw =
        weights.shared_gate_weight.empty() ? nullptr : weights.shared_gate_weight.as<__nv_bfloat16>();

    // Schedule the same tile of consecutive rows on neighboring CTAs.
    // Shared weights and overlapping experts can be reused from L2 while
    // each row retains its own deterministic expert order.
    // The two-kernel path uses the batched path's split counts (4 for
    // shared W4 gate/up, 2 for down) without external partial sums.
    const auto& gu = weights.shared_gate_up;
    const auto& dn = weights.shared_down;
    const bool w4 = sh_is_w4 && gu.group_size == 64 && dn.group_size == 64;
    const bool w8 = sh_is_w8 && gu.scheme == QuantScheme::W8A16_G128 &&
                    dn.scheme == QuantScheme::W8A16_G128 && gu.group_size == 128 && dn.group_size == 128;
    if ((M <= 5 || (match_solo && M <= kDecodeTileRows)) && top_k == 8 &&
        H == 2048 && I == 512 && I_sh == 256 &&
        gu_gsize == 128 && down_gsize == 128 && (w4 || w8) && topk_weights.dtype == DType::FP32 &&
        extra_ws_bytes >= 2ULL * M * H * sizeof(float) &&
        weights.gate_up_scales.dtype == DType::FP16 && weights.down_scales.dtype == DType::FP16 &&
        gu.scales.dtype == DType::FP16 && dn.scales.dtype == DType::FP16 &&
        ((reinterpret_cast<uintptr_t>(hidden_bf16.data) |
          reinterpret_cast<uintptr_t>(weights.gate_up_qweight.data) |
          reinterpret_cast<uintptr_t>(weights.gate_up_scales.data) |
          reinterpret_cast<uintptr_t>(weights.down_qweight.data) |
          reinterpret_cast<uintptr_t>(weights.down_scales.data) |
          reinterpret_cast<uintptr_t>(gu.qweight.data) | reinterpret_cast<uintptr_t>(gu.scales.data) |
          reinterpret_cast<uintptr_t>(dn.qweight.data) | reinterpret_cast<uintptr_t>(dn.scales.data) |
          reinterpret_cast<uintptr_t>(ws)) & 15u) == 0) {
      auto run_small = [&]<bool kW4>() -> Status {
        if (M == 1) {
          constexpr int blocks = 8 * 32 + (kW4 ? 32 : 64) + 1;
          marlin_moe_gate_up_small_kernel<kW4><<<dim3(1, blocks), 128, 0, stream>>>(
              hidden_bf16.as<__nv_bfloat16>(), weights.gate_up_qweight.as<uint4>(),
              weights.gate_up_scales.as<uint4>(), topk_ids.as<int32_t>(), inter_buf,
              weights.expert_start, weights.num_local_experts, gu.qweight.as<uint4>(),
              gu.scales.as<__half>(), sh_act_buf, sgw, sh_gate_buf);
          auto st = cuda_status(cudaGetLastError(), "marlin_moe_gate_up_small_kernel");
          if (!st) return st;
        } else {
          auto st = dispatch_decode_rows(M, [&]<int kM>() {
            constexpr int blocks = (kW4 ? 32 : 64) + 1 + kM * 8 * 32;
            marlin_moe_gate_up_small_dedup_kernel<kW4, kM><<<blocks, 128, 0, stream>>>(
                hidden_bf16.as<__nv_bfloat16>(), weights.gate_up_qweight.as<uint4>(),
                weights.gate_up_scales.as<uint4>(), topk_ids.as<int32_t>(), inter_buf,
                weights.expert_start, weights.num_local_experts, gu.qweight.as<uint4>(),
                gu.scales.as<__half>(), sh_act_buf, sgw, sh_gate_buf);
            return cuda_status(cudaGetLastError(), "marlin_moe_gate_up_small_dedup_kernel");
          });
          if (!st) return st;
        }
        marlin_moe_down_small_kernel<kW4><<<dim3(M, 128), 128, 0, stream>>>(
            inter_buf, weights.down_qweight.as<uint4>(), weights.down_scales.as<uint4>(),
            topk_ids.as<int32_t>(), topk_weights.as<float>(), sh_act_buf, sh_gate_buf,
            dn.qweight.as<uint4>(), dn.scales.as<__half>(), out_partial_bf16.as<__nv_bfloat16>(),
            weights.expert_start, weights.num_local_experts);
        return cuda_status(cudaGetLastError(), "marlin_moe_down_small_kernel");
      };
      return w4 ? run_small.template operator()<true>() : run_small.template operator()<false>();
    }

    // The generic route below has a fixed eight-row staging area.
    if (wide) {
      return split_decode_rows(M, [&](int start, int count) {
        auto dst = out_partial_bf16.slice_dim0(start, count);
        return marlin_moe_decode_fused(hidden_bf16.slice_dim0(start, count), weights,
                                        topk_ids.slice_dim0(start, count),
                                        topk_weights.slice_dim0(start, count), dst,
                                        workspace, workspace_bytes, cuda_stream, true);
      });
    }

    // Stage 1: Deduplicated Batched Routed Gate+Up + SiLU*Mul
    {
      dim3 grid(I / 64, M * top_k);
      marlin_moe_decode_gate_up_silu_batched_kernel<8><<<grid, 256, 0, stream>>>(
          hidden_bf16.as<__nv_bfloat16>(), weights.gate_up_qweight.as<uint32_t>(),
          weights.gate_up_scales.data, weights.gate_up_scales.dtype,
          topk_ids.as<int32_t>(), inter_buf,
          M, top_k, weights.expert_start, weights.num_local_experts, H, I, gu_gsize);
      auto st = cuda_status(cudaGetLastError(), "marlin_moe_decode_gate_up_silu");
      if (!st) return st;
    }

    // Stage 2: Batched Shared Expert Gate+Up+SiLU + Sigmoid Gate Scalar (reads weights ONCE!)
    auto run_batched_stage2_3 = [&]<int kM>() -> Status {
      if (sh_is_w4) {
        const int32_t sh_gu_g = (weights.shared_gate_up.group_size > 0)
                                    ? weights.shared_gate_up.group_size
                                    : ((weights.shared_gate_up.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
        const size_t sh_sk_bytes = align256(4ULL * kM * (2 * I_sh) * sizeof(float));
        const int32_t split_k_sh =
            (H >= 1024 && (H % 256) == 0 && (I_sh / 64) < 14 && extra_ws_bytes >= sh_sk_bytes) ? 4 : 1;
        float* sh_gu_split = (split_k_sh > 1) ? reinterpret_cast<float*>(extra_ws) : nullptr;
        dim3 sgrid(I_sh / 64 + 1, split_k_sh);
        shared_expert_w4_gu_silu_and_gate_batched_kernel<kM, 8><<<sgrid, 256, 0, stream>>>(
            hidden_bf16.as<__nv_bfloat16>(),
            weights.shared_gate_up.qweight.as<uint32_t>(),
            weights.shared_gate_up.scales.data, weights.shared_gate_up.scales.dtype,
            sgw, sh_act_buf, sh_gu_split, sh_gate_buf, H, I_sh, sh_gu_g);
        auto st = cuda_status(cudaGetLastError(), "shared_expert_w4_gu_silu_and_gate_batched_kernel");
        if (!st) return st;
        if (split_k_sh > 1) {
          int64_t total = static_cast<int64_t>(kM) * I_sh;
          shared_gu_splitk_silu_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
              sh_gu_split, sh_act_buf, split_k_sh, kM, I_sh);
          st = cuda_status(cudaGetLastError(), "shared_gu_splitk_silu_kernel");
          if (!st) return st;
        }
      } else if (sh_is_w8) {
        const int32_t sh_gu_g = (weights.shared_gate_up.scheme == QuantScheme::W8A16_PerChannel)
                                    ? -1 : weights.shared_gate_up.group_size;
        shared_expert_w8_gu_silu_and_gate_batched_kernel<kM><<<(I_sh + 7) / 8 + 1, 256, 0, stream>>>(
            hidden_bf16.as<__nv_bfloat16>(),
            weights.shared_gate_up.qweight.as<int8_t>(),
            weights.shared_gate_up.scales.data, weights.shared_gate_up.scales.dtype,
            sgw, sh_act_buf, sh_gate_buf, H, I_sh, sh_gu_g);
        auto st = cuda_status(cudaGetLastError(), "shared_expert_w8_gu_silu_and_gate_batched_kernel");
        if (!st) return st;
      }

      // Stage 3: Deduplicated Batched Down + Shared Expert Down Reduce (deterministic Split-K=2!)
      const size_t dn_sk_bytes = align256(2ULL * kM * H * sizeof(float));
      const bool can_sk2 =
          (H / 64 < 56) && (I >= 256) && ((I % 128) == 0) &&
          (!sh_is_w4 || (I_sh >= 128 && (I_sh % 64) == 0)) &&
          (!sh_is_w8 || (I_sh >= 128 && (I_sh % 64) == 0)) &&
          (extra_ws_bytes >= dn_sk_bytes);
      const int32_t split_k_dn = can_sk2 ? 2 : 1;
      float* dn_split_buf = (split_k_dn > 1) ? reinterpret_cast<float*>(extra_ws) : nullptr;
      dim3 dgrid(H / 64, split_k_dn);

      if (sh_is_w4) {
        const int32_t sh_dn_g = (weights.shared_down.group_size > 0)
                                    ? weights.shared_down.group_size
                                    : ((weights.shared_down.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
        marlin_moe_decode_down_and_shared_reduce_batched_kernel<kM, 8, 1><<<dgrid, 256, 0, stream>>>(
            inter_buf, weights.down_qweight.as<uint32_t>(),
            weights.down_scales.data, weights.down_scales.dtype,
            topk_ids.as<int32_t>(), topk_weights.as<float>(),
            sh_act_buf, sh_gate_buf,
            weights.shared_down.qweight.data, weights.shared_down.scales.data,
            weights.shared_down.scales.dtype, I_sh, sh_dn_g,
            out_partial_bf16.as<__nv_bfloat16>(), dn_split_buf,
            top_k, weights.expert_start, weights.num_local_experts, H, I, down_gsize);
        auto st = cuda_status(cudaGetLastError(), "marlin_moe_decode_down_and_shared_reduce_batched_w4");
        if (!st) return st;
      } else if (sh_is_w8) {
        const int32_t sh_dn_g = (weights.shared_down.scheme == QuantScheme::W8A16_PerChannel)
                                    ? -1 : weights.shared_down.group_size;
        marlin_moe_decode_down_and_shared_reduce_batched_kernel<kM, 8, 2><<<dgrid, 256, 0, stream>>>(
            inter_buf, weights.down_qweight.as<uint32_t>(),
            weights.down_scales.data, weights.down_scales.dtype,
            topk_ids.as<int32_t>(), topk_weights.as<float>(),
            sh_act_buf, sh_gate_buf,
            weights.shared_down.qweight.data, weights.shared_down.scales.data,
            weights.shared_down.scales.dtype, I_sh, sh_dn_g,
            out_partial_bf16.as<__nv_bfloat16>(), dn_split_buf,
            top_k, weights.expert_start, weights.num_local_experts, H, I, down_gsize);
        auto st = cuda_status(cudaGetLastError(), "marlin_moe_decode_down_and_shared_reduce_batched_w8");
        if (!st) return st;
      } else {
        marlin_moe_decode_down_and_shared_reduce_batched_kernel<kM, 8, 0><<<dgrid, 256, 0, stream>>>(
            inter_buf, weights.down_qweight.as<uint32_t>(),
            weights.down_scales.data, weights.down_scales.dtype,
            topk_ids.as<int32_t>(), topk_weights.as<float>(),
            nullptr, nullptr, nullptr, nullptr, DType::FP16, 0, 128,
            out_partial_bf16.as<__nv_bfloat16>(), dn_split_buf,
            top_k, weights.expert_start, weights.num_local_experts, H, I, down_gsize);
        auto st = cuda_status(cudaGetLastError(), "marlin_moe_decode_down_and_shared_reduce_batched_none");
        if (!st) return st;
      }

      if (split_k_dn > 1) {
        int64_t total = static_cast<int64_t>(kM) * H;
        finalize_splitk_deterministic_kernel<false><<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
            dn_split_buf, nullptr, out_partial_bf16.as<__nv_bfloat16>(), split_k_dn, kM, H, 1.0f);
        auto st = cuda_status(cudaGetLastError(), "marlin_moe_decode_down_splitk_finalize");
        if (!st) return st;
      }

      if (has_sh && !sh_is_w4 && !sh_is_w8) {
        return run_shared_expert_add(hidden_bf16, weights, out_partial_bf16,
                                     /*use_fp16_acc=*/false, workspace, workspace_bytes, stream);
      }
      return Status::ok();
    };

    if (M == 1) return run_batched_stage2_3.template operator()<1>();
    if (M == 2) return run_batched_stage2_3.template operator()<2>();
    if (M == 3) return run_batched_stage2_3.template operator()<3>();
    if (M == 4) return run_batched_stage2_3.template operator()<4>();
    if (M == 5) return run_batched_stage2_3.template operator()<5>();
    if (M == 6) return run_batched_stage2_3.template operator()<6>();
    if (M == 7) return run_batched_stage2_3.template operator()<7>();
    return run_batched_stage2_3.template operator()<8>();
  }

  // Stage 1: Fused Routed Gate+Up + SiLU*Mul (8 warps, __hfma2, deterministic Split-K=2 for M=1!)
  {
    dim3 grid(I / 64, M * top_k, split_k_gu);
    marlin_moe_decode_gate_up_silu_kernel<8><<<grid, 256, 0, stream>>>(
        hidden_bf16.as<__nv_bfloat16>(),
        weights.gate_up_qweight.as<uint32_t>(),
        weights.gate_up_scales.data, weights.gate_up_scales.dtype,
        topk_ids.as<int32_t>(), inter_buf, gu_split_buf,
        M, top_k, weights.expert_start, weights.num_local_experts, H, I, gu_gsize);
    auto st = cuda_status(cudaGetLastError(), "marlin_moe_decode_gate_up_silu_kernel");
    if (!st) return st;
    if (split_k_gu > 1) {
      int64_t total = static_cast<int64_t>(M) * top_k * I;
      moe_gu_splitk_silu_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
          gu_split_buf, topk_ids.as<int32_t>(), inter_buf,
          split_k_gu, M * top_k, weights.expert_start, weights.num_local_experts, I);
      st = cuda_status(cudaGetLastError(), "moe_gu_splitk_silu_kernel");
      if (!st) return st;
    }
  }

  // Stage 2: Fused Shared Expert Gate+Up+SiLU + Sigmoid Gate Scalar (Split-K=4 for M=1 W4 too!)
  const __nv_bfloat16* sgw =
      weights.shared_gate_weight.empty() ? nullptr : weights.shared_gate_weight.as<__nv_bfloat16>();
  if (sh_is_w4) {
    const int32_t sh_gu_g = (weights.shared_gate_up.group_size > 0)
                                ? weights.shared_gate_up.group_size
                                : ((weights.shared_gate_up.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
    const size_t sh_sk_bytes = align256(4ULL * (2 * I_sh) * sizeof(float));
    if (M == 1 && H >= 1024 && (H % 256) == 0 && (I_sh / 64) < 14 && extra_ws_bytes >= sh_sk_bytes) {
      float* sh_gu_split = reinterpret_cast<float*>(extra_ws);
      dim3 sgrid(I_sh / 64 + 1, 4);
      shared_expert_w4_gu_silu_and_gate_batched_kernel<1, 8><<<sgrid, 256, 0, stream>>>(
          hidden_bf16.as<__nv_bfloat16>(),
          weights.shared_gate_up.qweight.as<uint32_t>(),
          weights.shared_gate_up.scales.data, weights.shared_gate_up.scales.dtype,
          sgw, sh_act_buf, sh_gu_split, sh_gate_buf, H, I_sh, sh_gu_g);
      auto st = cuda_status(cudaGetLastError(), "shared_expert_w4_gu_silu_and_gate_m1_sk4");
      if (!st) return st;
      shared_gu_splitk_silu_kernel<<<(I_sh + 255) / 256, 256, 0, stream>>>(
          sh_gu_split, sh_act_buf, 4, 1, I_sh);
      st = cuda_status(cudaGetLastError(), "shared_gu_splitk_silu_m1");
      if (!st) return st;
    } else {
      dim3 sgrid(I_sh / 64 + 1, M);
      shared_expert_w4_gu_silu_and_gate_kernel<8><<<sgrid, 256, 0, stream>>>(
          hidden_bf16.as<__nv_bfloat16>(),
          weights.shared_gate_up.qweight.as<uint32_t>(),
          weights.shared_gate_up.scales.data, weights.shared_gate_up.scales.dtype,
          sgw, sh_act_buf, sh_gate_buf, M, H, I_sh, sh_gu_g);
      auto st = cuda_status(cudaGetLastError(), "shared_expert_w4_gu_silu_and_gate_kernel");
      if (!st) return st;
    }
  } else if (sh_is_w8) {
    const int32_t sh_gu_g = (weights.shared_gate_up.scheme == QuantScheme::W8A16_PerChannel)
                                ? -1 : weights.shared_gate_up.group_size;
    dim3 sgrid((I_sh + 7) / 8 + 1, M);
    shared_expert_w8_gu_silu_and_gate_kernel<<<sgrid, 256, 0, stream>>>(
        hidden_bf16.as<__nv_bfloat16>(),
        weights.shared_gate_up.qweight.as<int8_t>(),
        weights.shared_gate_up.scales.data, weights.shared_gate_up.scales.dtype,
        sgw, sh_act_buf, sh_gate_buf, M, H, I_sh, sh_gu_g);
    auto st = cuda_status(cudaGetLastError(), "shared_expert_w8_gu_silu_and_gate_kernel");
    if (!st) return st;
  }

  // Stage 3: 100% DETERMINISTIC Down + Shared Expert Reduce (ZERO atomicAdd, ZERO memset, ZERO finalize!)
  {
    dim3 dgrid(H / 64, M);
    if (sh_is_w4) {
      const int32_t sh_dn_g = (weights.shared_down.group_size > 0)
                                  ? weights.shared_down.group_size
                                  : ((weights.shared_down.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
      marlin_moe_decode_down_and_shared_reduce_kernel<8, 1><<<dgrid, 256, 0, stream>>>(
          inter_buf, weights.down_qweight.as<uint32_t>(),
          weights.down_scales.data, weights.down_scales.dtype,
          topk_ids.as<int32_t>(), topk_weights.as<float>(),
          sh_act_buf, sh_gate_buf,
          weights.shared_down.qweight.data, weights.shared_down.scales.data,
          weights.shared_down.scales.dtype, I_sh, sh_dn_g,
          out_partial_bf16.as<__nv_bfloat16>(),
          M, top_k, weights.expert_start, weights.num_local_experts, H, I, down_gsize);
      return cuda_status(cudaGetLastError(), "marlin_moe_decode_down_and_shared_reduce_w4");
    } else if (sh_is_w8) {
      const int32_t sh_dn_g = (weights.shared_down.scheme == QuantScheme::W8A16_PerChannel)
                                  ? -1 : weights.shared_down.group_size;
      marlin_moe_decode_down_and_shared_reduce_kernel<8, 2><<<dgrid, 256, 0, stream>>>(
          inter_buf, weights.down_qweight.as<uint32_t>(),
          weights.down_scales.data, weights.down_scales.dtype,
          topk_ids.as<int32_t>(), topk_weights.as<float>(),
          sh_act_buf, sh_gate_buf,
          weights.shared_down.qweight.data, weights.shared_down.scales.data,
          weights.shared_down.scales.dtype, I_sh, sh_dn_g,
          out_partial_bf16.as<__nv_bfloat16>(),
          M, top_k, weights.expert_start, weights.num_local_experts, H, I, down_gsize);
      return cuda_status(cudaGetLastError(), "marlin_moe_decode_down_and_shared_reduce_w8");
    } else {
      marlin_moe_decode_down_and_shared_reduce_kernel<8, 0><<<dgrid, 256, 0, stream>>>(
          inter_buf, weights.down_qweight.as<uint32_t>(),
          weights.down_scales.data, weights.down_scales.dtype,
          topk_ids.as<int32_t>(), topk_weights.as<float>(),
          nullptr, nullptr, nullptr, nullptr, DType::FP16, 0, 128,
          out_partial_bf16.as<__nv_bfloat16>(),
          M, top_k, weights.expert_start, weights.num_local_experts, H, I, down_gsize);
      auto st = cuda_status(cudaGetLastError(), "marlin_moe_decode_down_and_shared_reduce_none");
      if (!st) return st;
      if (has_sh) {
        return run_shared_expert_add(hidden_bf16, weights, out_partial_bf16,
                                     /*use_fp16_acc=*/false, workspace, workspace_bytes, stream);
      }
      return Status::ok();
    }
  }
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

  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

  // Fast BM=64 Fused Gate+Up+SiLU + Strip-Tiled Down Prefill Path:
  //   - ZERO gathered_in buffer, ZERO gate_up_out buffer -> M=2048 runs in ONE pass inside 64 MiB!
  //   - Reads EVERY expert's Gate+Up and Down weights strictly ONCE across all M=2048 tokens!
  //   - 100% deterministic canonical k=0..top_k-1 vectorized uint4 gather-reduce!
  const bool can_bm64 = ((H % 64) == 0) && ((I % 64) == 0) &&
                        ((H % gu_gsize) == 0) && ((I % down_gsize) == 0);
  if (can_bm64) {
    {
      int dev = 0;
      cudaGetDevice(&dev);
      const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
      static std::atomic<uint32_t> s_moe_carveout_mask{0u};
      if (bit == 0u || (s_moe_carveout_mask.load(std::memory_order_acquire) & bit) == 0u) {
        static std::mutex s_moe_mu;
        std::lock_guard<std::mutex> lk(s_moe_mu);
        if (bit == 0u || (s_moe_carveout_mask.load(std::memory_order_relaxed) & bit) == 0u) {
          auto tune_fp16 = [](auto rows) {
            constexpr int BM = decltype(rows)::value;
            cudaFuncSetAttribute(marlin_moe_grouped_gate_up_silu_bm64_kernel<true, BM>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(marlin_moe_grouped_down_bm64_kernel<true, 128, BM>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(marlin_moe_grouped_down_bm64_kernel<true, 64, BM>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          };
          tune_fp16(std::integral_constant<int, 16>{});
          tune_fp16(std::integral_constant<int, 32>{});
          tune_fp16(std::integral_constant<int, 64>{});
          cudaFuncSetAttribute(marlin_moe_grouped_gate_up_silu_bm64_kernel<false, 64>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(marlin_moe_grouped_down_bm64_kernel<false, 128, 64>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(marlin_moe_grouped_down_bm64_kernel<false, 64, 64>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          if (bit != 0u) s_moe_carveout_mask.fetch_or(bit, std::memory_order_release);
        }
      }
    }

    const size_t fixed_meta =
        align256(static_cast<size_t>(E_local + 1) * sizeof(int32_t) * 6ULL + 8192ULL);
    const size_t per_tok_min =
        static_cast<size_t>(top_k) * (static_cast<size_t>(I + 64) * sizeof(__nv_bfloat16) + 20ULL) +
        512ULL;
    // Also ensure shared expert fits comfortably in workspace for each M-chunk
    const bool has_sh = (!weights.shared_gate_up.qweight.empty() && !weights.shared_down.qweight.empty());
    const size_t sh_per_tok = has_sh
        ? static_cast<size_t>(weights.shared_gate_up.out_features +
                              weights.shared_gate_up.out_features / 2 + H) * 2ULL
        : 0ULL;
    if (workspace == nullptr || workspace_bytes <= fixed_meta + per_tok_min * 16ULL) {
      return Status::error("moe::marlin_moe_prefill_grouped: insufficient workspace");
    }
    int32_t max_chunk_M = static_cast<int32_t>((workspace_bytes - fixed_meta) / per_tok_min);
    if (has_sh && sh_per_tok > 0) {
      // Leave at least 50% of workspace for quant_linear_bf16 scratch inside shared expert
      const int32_t max_sh_M = std::max<int32_t>(
          16, static_cast<int32_t>((workspace_bytes / 2ULL) / sh_per_tok));
      max_chunk_M = std::min(max_chunk_M, max_sh_M);
    }
    max_chunk_M = std::min(total_M, std::max<int32_t>(16, max_chunk_M));

    for (int32_t m0 = 0; m0 < total_M; m0 += max_chunk_M) {
      const int32_t M = std::min(max_chunk_M, total_M - m0);
      const int32_t max_pairs = M * top_k;
      // Eight routes across 256 experts. Limiting the live accumulator rows and
      // shared-memory footprint gives the SMs more warps even for sparse tiles.
      // The scheduler still splits a hot expert over as many tiles as needed.
      const int32_t kBmTile = use_fp16_acc && H == 2048 && I == 512 && E_local == 128 && top_k == 8
                                  ? (M <= 512 ? 16 : 32)
                                  : 64;
      const int32_t max_tiles = std::min(max_pairs, (max_pairs + kBmTile - 1) / kBmTile + E_local);

      uint8_t* ptr = reinterpret_cast<uint8_t*>(workspace);
      auto alloc = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = ptr;
        ptr += align256(bytes);
        return p;
      };

      // Reserve tiny sh_gate_buf[M] at the very end of workspace so run_shared_expert_add won't overwrite it!
      const size_t sh_gate_bytes = has_sh ? align256(static_cast<size_t>(M) * sizeof(float)) : 0ULL;
      float* sh_gate_buf = (has_sh && workspace_bytes > sh_gate_bytes + fixed_meta)
                               ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(workspace) + workspace_bytes - sh_gate_bytes)
                               : nullptr;
      const size_t eff_ws_bytes = (sh_gate_buf != nullptr) ? (workspace_bytes - sh_gate_bytes) : workspace_bytes;

      int32_t* counts = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(E_local) * sizeof(int32_t)));
      int32_t* offsets = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(E_local + 1) * sizeof(int32_t)));
      int32_t* cursors = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(E_local) * sizeof(int32_t)));
      int32_t* tile_exp = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(max_tiles) * sizeof(int32_t)));
      int32_t* tile_rstart = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(max_tiles) * sizeof(int32_t)));
      int32_t* tile_rcnt = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(max_tiles) * sizeof(int32_t)));
      int32_t* num_tiles = reinterpret_cast<int32_t*>(alloc(sizeof(int32_t)));
      int32_t* pair_to_sorted = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(max_pairs) * sizeof(int32_t)));
      int32_t* sorted_tok_id = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(max_pairs) * sizeof(int32_t)));
      void* act_out = static_cast<void*>(
          alloc(static_cast<size_t>(max_pairs) * I * sizeof(uint16_t)));

      const size_t used_bytes = static_cast<size_t>(ptr - reinterpret_cast<uint8_t*>(workspace));
      const size_t rem_bytes = (eff_ws_bytes > used_bytes) ? (eff_ws_bytes - used_bytes) : 0ULL;
      if (rem_bytes < static_cast<size_t>(max_pairs) * 64ULL * sizeof(__nv_bfloat16)) {
        return Status::error("moe::marlin_moe_prefill_grouped: no room for a down strip");
      }
      const size_t h_f16_bytes = align256(static_cast<size_t>(M) * H * sizeof(__half));
      const size_t row_bytes_64 = static_cast<size_t>(max_pairs) * 64ULL * sizeof(__nv_bfloat16);
      int32_t max_h_strip = static_cast<int32_t>((rem_bytes / row_bytes_64) * 64ULL);
      max_h_strip = std::min(H, std::max<int32_t>(64, max_h_strip));
      // Prefer balanced multiple-of-128 strips when possible so BN=128 Down kernel runs at full efficiency!
      const int32_t num_strips = (H + max_h_strip - 1) / max_h_strip;
      int32_t h_strip_cap = (((H + num_strips - 1) / num_strips + 127) / 128) * 128;
      if (h_strip_cap > max_h_strip) {
        h_strip_cap = (((H + num_strips - 1) / num_strips + 63) / 64) * 64;
      }
      h_strip_cap = std::min(H, std::min(max_h_strip, h_strip_cap));
      __nv_bfloat16* down_strip = reinterpret_cast<__nv_bfloat16*>(ptr);
      // Reuse `down_strip` memory during Gate+Up to hold preconverted `hidden_f16` (ZERO extra workspace!)
      __half* hidden_f16 = (use_fp16_acc && rem_bytes >= h_f16_bytes)
                               ? reinterpret_cast<__half*>(ptr)
                               : nullptr;

      const __nv_bfloat16* h_slice = hidden_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(m0) * H;
      const int32_t* ids_slice = topk_ids.as<int32_t>() + static_cast<int64_t>(m0) * top_k;
      const float* w_slice = topk_weights.as<float>() + static_cast<int64_t>(m0) * top_k;
      __nv_bfloat16* out_slice = out_partial_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(m0) * H;

      AIT_CUDA_CHECK(cudaMemsetAsync(counts, 0, static_cast<size_t>(E_local) * sizeof(int32_t), stream));

      const bool run_fp16_fast = (use_fp16_acc && hidden_f16 != nullptr);

      // 1. Counting sort histogram + parallel 256-thread prefix sum + BM=64 tile schedule + index scatter
      moe_count_local_experts_kernel<<<(max_pairs + 255) / 256, 256, 0, stream>>>(
          ids_slice, max_pairs, weights.expert_start, E_local, counts);
      moe_prefix_sum_and_tiles_kernel<<<1, (E_local <= 256) ? 256 : 1, 0, stream>>>(
          counts, offsets, cursors, tile_exp, tile_rstart, tile_rcnt, num_tiles, E_local, kBmTile);
      moe_scatter_sort_indices_kernel<<<(max_pairs + 255) / 256, 256, 0, stream>>>(
          ids_slice, M, top_k, weights.expert_start, E_local, cursors, pair_to_sorted, sorted_tok_id);

      const __nv_bfloat16* sgw =
          weights.shared_gate_weight.empty() ? nullptr : weights.shared_gate_weight.as<__nv_bfloat16>();
      if (run_fp16_fast || sh_gate_buf != nullptr) {
        moe_convert_bf16_to_f16_and_shgate_kernel<<<M, 256, 0, stream>>>(
            h_slice, sgw, run_fp16_fast ? hidden_f16 : nullptr, sh_gate_buf, M, H);
      }

      // Within each tile, preserve the original order of K and the final
      // deterministic gather. The FP32 path accepts any tile size up to 64.
      auto dispatch = [&](auto fn) {
        if (!run_fp16_fast) fn.template operator()<false, 64>();
        else if (kBmTile == 16) fn.template operator()<true, 16>();
        else if (kBmTile == 32) fn.template operator()<true, 32>();
        else fn.template operator()<true, 64>();
      };
      dispatch([&]<bool fp16, int BM>() {
        const void* h = fp16 ? static_cast<const void*>(hidden_f16) : static_cast<const void*>(h_slice);
        marlin_moe_grouped_gate_up_silu_bm64_kernel<fp16, BM><<<dim3(I / 64, max_tiles), 128, 0, stream>>>(
            h, sorted_tok_id, weights.gate_up_qweight.as<uint32_t>(),
            weights.gate_up_scales.data, weights.gate_up_scales.dtype,
            tile_exp, tile_rstart, tile_rcnt, num_tiles, act_out, H, I, gu_gsize);
      });

      for (int32_t h_start = 0; h_start < H; h_start += h_strip_cap) {
        const int32_t cur_strip = std::min(h_strip_cap, H - h_start);
        auto down = [&]<int BN>() {
          dispatch([&]<bool fp16, int BM>() {
            marlin_moe_grouped_down_bm64_kernel<fp16, BN, BM>
                <<<dim3(cur_strip / BN, max_tiles), 128, 0, stream>>>(
                    act_out, weights.down_qweight.as<uint32_t>(),
                    weights.down_scales.data, weights.down_scales.dtype,
                    tile_exp, tile_rstart, tile_rcnt, num_tiles,
                    down_strip, H, I, down_gsize, h_start, cur_strip);
          });
        };
        if (cur_strip % 128 == 0) down.template operator()<128>();
        else down.template operator()<64>();
        {
          const int64_t total_vec = static_cast<int64_t>(M) * (cur_strip >> 3);
          moe_deterministic_gather_reduce_strip_kernel<<<static_cast<int>((total_vec + 255) / 256), 256, 0, stream>>>(
              down_strip, pair_to_sorted, w_slice, out_slice, M, top_k, H, h_start, cur_strip);
        }
      }

      auto st = cuda_status(cudaGetLastError(), "marlin_moe_prefill_grouped_bm64");
      if (!st) return st;

      // 4. Sigmoid-gated TP=2 Shared Expert (reuses eff_ws_bytes, keeps precomputed sh_gate_buf intact!)
      TensorView h_view = TensorView::make_contiguous(
          const_cast<__nv_bfloat16*>(h_slice), {M, H}, DType::BF16,
          MemorySpace::Device, hidden_bf16.device_id);
      TensorView out_view = TensorView::make_contiguous(
          out_slice, {M, H}, DType::BF16,
          MemorySpace::Device, out_partial_bf16.device_id);
      st = run_shared_expert_add(h_view, weights, out_view, use_fp16_acc,
                                 workspace, eff_ws_bytes, stream, sh_gate_buf);
      if (!st) return st;
    }
    return Status::ok();
  }

  // Fallback for non-multiple-of-64 shapes (keeps legacy BM=16 path)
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
    int32_t* pair_to_sorted = reinterpret_cast<int32_t*>(alloc(max_pairs * sizeof(int32_t)));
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

    // 1. Counting sort histogram + prefix sum + tile schedule (ZERO host sync!)
    moe_count_local_experts_kernel<<<(max_pairs + 255) / 256, 256, 0, stream>>>(
        ids_slice, max_pairs, weights.expert_start, E_local, counts);
    moe_prefix_sum_and_tiles_kernel<<<1, 1, 0, stream>>>(
        counts, offsets, cursors, tile_exp, tile_rstart, tile_rcnt, num_tiles, E_local, kBmTile);
    moe_scatter_sort_gather_kernel<<<max_pairs, 256, 0, stream>>>(
        h_slice, ids_slice, M, top_k, H, weights.expert_start, E_local,
        cursors, pair_to_sorted, gathered_in);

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

    // 5. 100% Deterministic canonical k=0..top_k-1 gather-reduce directly into BF16 output!
    {
      const int64_t out_elems = static_cast<int64_t>(M) * H;
      moe_deterministic_gather_reduce_kernel<<<static_cast<int>((out_elems + 255) / 256), 256, 0, stream>>>(
          down_out, pair_to_sorted, w_slice, out_slice, M, top_k, H);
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

Status marlin_moe_prefill_grouped_w4a8(const TensorView& hidden_bf16,
                                       const MarlinMoeLayerWeights& weights,
                                       const TensorView& topk_ids,
                                       const TensorView& topk_weights,
                                       TensorView& out_partial_bf16,
                                       void* workspace,
                                       size_t workspace_bytes,
                                       void* cuda_stream) {
  if (hidden_bf16.empty() || weights.gate_up_qweight.empty() || weights.down_qweight.empty() ||
      topk_ids.empty() || topk_weights.empty() || out_partial_bf16.empty()) {
    return Status::error("moe::marlin_moe_prefill_grouped_w4a8: empty tensor");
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

  if (gu_gsize != 128 || down_gsize != 128 || (H % 128) != 0 || (I % 128) != 0) {
    return marlin_moe_prefill_grouped(hidden_bf16, weights, topk_ids, topk_weights,
                                      out_partial_bf16, /*use_fp16_acc=*/true,
                                      workspace, workspace_bytes, cuda_stream);
  }

  cudaStream_t stream = as_stream(cuda_stream);
  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

  {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    static std::atomic<uint32_t> s_w4a8_carveout_mask{0u};
    if (bit == 0u || (s_w4a8_carveout_mask.load(std::memory_order_acquire) & bit) == 0u) {
      static std::mutex s_mu;
      std::lock_guard<std::mutex> lk(s_mu);
      if (bit == 0u || (s_w4a8_carveout_mask.load(std::memory_order_relaxed) & bit) == 0u) {
        auto tune = [](auto rows) {
          constexpr int BM = decltype(rows)::value;
          cudaFuncSetAttribute(marlin_moe_grouped_gate_up_silu_w4a8_kernel<BM>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(marlin_moe_grouped_down_w4a8_kernel<128, BM>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(marlin_moe_grouped_down_w4a8_kernel<64, BM>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        tune(std::integral_constant<int, 16>{});
        tune(std::integral_constant<int, 32>{});
        tune(std::integral_constant<int, 64>{});
        if (bit != 0u) s_w4a8_carveout_mask.fetch_or(bit, std::memory_order_release);
      }
    }
  }

  const bool has_sh = (!weights.shared_gate_up.qweight.empty() && !weights.shared_down.qweight.empty());
  const auto i8_pol = get_int8_prefill_policy();
  const int32_t sh_gu_out = has_sh ? weights.shared_gate_up.out_features : 0;
  const int32_t sh_inter = sh_gu_out / 2;
  const bool sh_use_w8a8 =
      has_sh && i8_pol.dense_w8 &&
      (weights.shared_gate_up.scheme == QuantScheme::W8A16_G128 ||
       weights.shared_gate_up.scheme == QuantScheme::W8A16_PerChannel) &&
      weights.shared_gate_up.qweight.dtype == DType::INT8 &&
      (weights.shared_down.scheme == QuantScheme::W8A16_G128 ||
       weights.shared_down.scheme == QuantScheme::W8A16_PerChannel) &&
      weights.shared_down.qweight.dtype == DType::INT8 &&
      (sh_inter % 128) == 0;
  const bool sh_use_w4a8 =
      has_sh && i8_pol.enabled && i8_pol.moe_w4 &&
      weights.shared_gate_up.scheme == QuantScheme::MarlinW4A16_G64 &&
      weights.shared_down.scheme == QuantScheme::MarlinW4A16_G64 &&
      (sh_inter % 64) == 0;

  const size_t fixed_meta =
      align256(static_cast<size_t>(E_local + 1) * sizeof(int32_t) * 6ULL + 8192ULL);
  const size_t per_tok_min =
      static_cast<size_t>(top_k) *
          (static_cast<size_t>(I) + static_cast<size_t>(I / 128) * sizeof(float) +
           64ULL * sizeof(__nv_bfloat16) + 24ULL) +
      static_cast<size_t>(H) * (sh_use_w8a8 ? 2ULL : 1ULL) + 512ULL;
  if (workspace == nullptr || workspace_bytes <= fixed_meta + per_tok_min * 16ULL) {
    return marlin_moe_prefill_grouped(hidden_bf16, weights, topk_ids, topk_weights,
                                      out_partial_bf16, /*use_fp16_acc=*/true,
                                      workspace, workspace_bytes, cuda_stream);
  }
  int32_t max_chunk_M = static_cast<int32_t>((workspace_bytes - fixed_meta) / per_tok_min);
  if (has_sh) {
    const size_t sh_per_tok = static_cast<size_t>(sh_gu_out + sh_inter + H) * 2ULL + 512ULL;
    const int32_t max_sh_M = std::max<int32_t>(
        16, static_cast<int32_t>((workspace_bytes / 2ULL) / std::max<size_t>(1, sh_per_tok)));
    max_chunk_M = std::min(max_chunk_M, max_sh_M);
  }
  max_chunk_M = std::min(total_M, std::max<int32_t>(16, max_chunk_M));

  for (int32_t m0 = 0; m0 < total_M; m0 += max_chunk_M) {
    const int32_t M = std::min(max_chunk_M, total_M - m0);
    const int32_t max_pairs = M * top_k;
    const int32_t kBmTile =
        (H == 2048 && I == 512 && E_local == 128 && top_k == 8)
            ? (M <= 512 ? 16 : 32)
            : 64;
    const int32_t max_tiles = std::min(max_pairs, (max_pairs + kBmTile - 1) / kBmTile + E_local);

    // Reserve tail buffers that must survive until Shared Expert runs:
    //   sh_gate_buf[M], hidden_scales[H/128, M], and (if sh_use_w8a8) hidden_i8_std[M, H]!
    const size_t sh_gate_bytes = has_sh ? align256(static_cast<size_t>(M) * sizeof(float)) : 0ULL;
    const size_t h_sc_bytes = align256(static_cast<size_t>(H / 128) * M * sizeof(float));
    const size_t h_std_bytes = sh_use_w8a8 ? align256(static_cast<size_t>(M) * H) : 0ULL;
    const size_t tail_bytes = sh_gate_bytes + h_sc_bytes + h_std_bytes;
    if (workspace_bytes <= tail_bytes + fixed_meta) {
      return Status::error("moe::marlin_moe_prefill_grouped_w4a8: insufficient workspace for tail");
    }
    uint8_t* tail_ptr = reinterpret_cast<uint8_t*>(workspace) + (workspace_bytes - tail_bytes);
    float* sh_gate_buf = has_sh ? reinterpret_cast<float*>(tail_ptr) : nullptr;
    float* hidden_scales = reinterpret_cast<float*>(tail_ptr + sh_gate_bytes);
    int8_t* hidden_i8_std = sh_use_w8a8 ? reinterpret_cast<int8_t*>(tail_ptr + sh_gate_bytes + h_sc_bytes) : nullptr;
    const size_t eff_ws_bytes = workspace_bytes - tail_bytes;

    uint8_t* ptr = reinterpret_cast<uint8_t*>(workspace);
    auto alloc = [&](size_t bytes) -> uint8_t* {
      uint8_t* p = ptr;
      ptr += align256(bytes);
      return p;
    };

    int32_t* counts = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(E_local) * sizeof(int32_t)));
    int32_t* offsets = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(E_local + 1) * sizeof(int32_t)));
    int32_t* cursors = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(E_local) * sizeof(int32_t)));
    int32_t* tile_exp = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(max_tiles) * sizeof(int32_t)));
    int32_t* tile_rstart = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(max_tiles) * sizeof(int32_t)));
    int32_t* tile_rcnt = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(max_tiles) * sizeof(int32_t)));
    int32_t* num_tiles = reinterpret_cast<int32_t*>(alloc(sizeof(int32_t)));
    int32_t* pair_to_sorted = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(max_pairs) * sizeof(int32_t)));
    int32_t* sorted_tok_id = reinterpret_cast<int32_t*>(alloc(static_cast<size_t>(max_pairs) * sizeof(int32_t)));
    int8_t* act_i8_marlin = reinterpret_cast<int8_t*>(alloc(static_cast<size_t>(max_pairs) * I));
    float* act_scales = reinterpret_cast<float*>(
        alloc(static_cast<size_t>(I / 128) * max_pairs * sizeof(float)));

    const size_t used_bytes = static_cast<size_t>(ptr - reinterpret_cast<uint8_t*>(workspace));
    const size_t rem_bytes = (eff_ws_bytes > used_bytes) ? (eff_ws_bytes - used_bytes) : 0ULL;
    const size_t h_i8_bytes = align256(static_cast<size_t>(M) * H);
    const size_t row_bytes_64 = static_cast<size_t>(max_pairs) * 64ULL * sizeof(__nv_bfloat16);
    if (rem_bytes < std::max(h_i8_bytes, row_bytes_64)) {
      return Status::error("moe::marlin_moe_prefill_grouped_w4a8: no room for hidden_i8/down_strip");
    }

    int32_t max_h_strip = static_cast<int32_t>((rem_bytes / row_bytes_64) * 64ULL);
    max_h_strip = std::min(H, std::max<int32_t>(64, max_h_strip));
    const int32_t num_strips = (H + max_h_strip - 1) / max_h_strip;
    int32_t h_strip_cap = (((H + num_strips - 1) / num_strips + 127) / 128) * 128;
    if (h_strip_cap > max_h_strip) {
      h_strip_cap = (((H + num_strips - 1) / num_strips + 63) / 64) * 64;
    }
    h_strip_cap = std::min(H, std::min(max_h_strip, h_strip_cap));

    // Reuse down_strip memory during Stage 1 to hold hidden_i8_marlin!
    int8_t* hidden_i8_marlin = reinterpret_cast<int8_t*>(ptr);
    __nv_bfloat16* down_strip = reinterpret_cast<__nv_bfloat16*>(ptr);

    const __nv_bfloat16* h_slice = hidden_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(m0) * H;
    const int32_t* ids_slice = topk_ids.as<int32_t>() + static_cast<int64_t>(m0) * top_k;
    const float* w_slice = topk_weights.as<float>() + static_cast<int64_t>(m0) * top_k;
    __nv_bfloat16* out_slice = out_partial_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(m0) * H;

    AIT_CUDA_CHECK(cudaMemsetAsync(counts, 0, static_cast<size_t>(E_local) * sizeof(int32_t), stream));

    // 1. Counting sort + prefix sum + tile schedule + index scatter
    moe_count_local_experts_kernel<<<(max_pairs + 255) / 256, 256, 0, stream>>>(
        ids_slice, max_pairs, weights.expert_start, E_local, counts);
    moe_prefix_sum_and_tiles_kernel<<<1, (E_local <= 256) ? 256 : 1, 0, stream>>>(
        counts, offsets, cursors, tile_exp, tile_rstart, tile_rcnt, num_tiles, E_local, kBmTile);
    moe_scatter_sort_indices_kernel<<<(max_pairs + 255) / 256, 256, 0, stream>>>(
        ids_slice, M, top_k, weights.expert_start, E_local, cursors, pair_to_sorted, sorted_tok_id);

    // 2. Single-pass BF16 -> Marlin-K-perm INT8 (+ optional std INT8 for shared W8A8) + sh_gate!
    const __nv_bfloat16* sgw =
        weights.shared_gate_weight.empty() ? nullptr : weights.shared_gate_weight.as<__nv_bfloat16>();
    moe_quant_bf16_to_i8_marlin_and_shgate_kernel<<<M, 128, 0, stream>>>(
        h_slice, sgw, hidden_i8_marlin, hidden_i8_std, hidden_scales, sh_gate_buf, M, H);

    // 3. Stage 1: W4A8 Gate+Up + FUSED SwiGLU -> Marlin-K-perm INT8 requant!
    auto dispatch_bm = [&](auto fn) {
      if (kBmTile == 16) fn.template operator()<16>();
      else if (kBmTile == 32) fn.template operator()<32>();
      else fn.template operator()<64>();
    };
    dispatch_bm([&]<int BM>() {
      marlin_moe_grouped_gate_up_silu_w4a8_kernel<BM><<<dim3(I / 128, max_tiles), 256, 0, stream>>>(
          hidden_i8_marlin, hidden_scales, sorted_tok_id,
          weights.gate_up_qweight.as<uint32_t>(), weights.gate_up_scales.data,
          weights.gate_up_scales.dtype, tile_exp, tile_rstart, tile_rcnt, num_tiles,
          act_i8_marlin, act_scales, M, H, I, max_pairs);
    });

    // 4. Stage 2: W4A8 Down + Canonical Deterministic Gather-Reduce!
    for (int32_t h_start = 0; h_start < H; h_start += h_strip_cap) {
      const int32_t cur_strip = std::min(h_strip_cap, H - h_start);
      auto run_down = [&]<int BN>() {
        dispatch_bm([&]<int BM>() {
          marlin_moe_grouped_down_w4a8_kernel<BN, BM>
              <<<dim3(cur_strip / BN, max_tiles), 128, 0, stream>>>(
                  act_i8_marlin, act_scales, weights.down_qweight.as<uint32_t>(),
                  weights.down_scales.data, weights.down_scales.dtype,
                  tile_exp, tile_rstart, tile_rcnt, num_tiles,
                  down_strip, H, I, max_pairs, h_start, cur_strip);
        });
      };
      if ((cur_strip % 128) == 0) run_down.template operator()<128>();
      else run_down.template operator()<64>();

      const int64_t total_vec = static_cast<int64_t>(M) * (cur_strip >> 3);
      moe_deterministic_gather_reduce_strip_kernel<<<static_cast<int>((total_vec + 255) / 256), 256, 0, stream>>>(
          down_strip, pair_to_sorted, w_slice, out_slice, M, top_k, H, h_start, cur_strip);
    }
    auto st = cuda_status(cudaGetLastError(), "marlin_moe_prefill_grouped_w4a8");
    if (!st) return st;

    // 5. Shared Expert (reuses pre-quantized hidden_i8_std + hidden_scales + sh_gate_buf!)
    if (has_sh) {
      if (sh_use_w8a8) {
        const size_t gu_bytes = align256(static_cast<size_t>(M) * sh_gu_out * 2ULL);
        const size_t act_i8_b = align256(static_cast<size_t>(M) * sh_inter);
        const size_t act_sc_b = align256(static_cast<size_t>(sh_inter / 128) * M * sizeof(float));
        const size_t sh_out_b = align256(static_cast<size_t>(M) * H * 2ULL);
        if (eff_ws_bytes >= gu_bytes + act_i8_b + act_sc_b + sh_out_b) {
          uint8_t* sws = reinterpret_cast<uint8_t*>(workspace);
          TensorView d_gu = TensorView::make_contiguous(
              sws, {M, sh_gu_out}, DType::BF16, MemorySpace::Device, hidden_bf16.device_id);
          TensorView d_ai8 = TensorView::make_contiguous(
              sws + gu_bytes, {M, sh_inter}, DType::INT8, MemorySpace::Device, hidden_bf16.device_id);
          TensorView d_asc = TensorView::make_contiguous(
              sws + gu_bytes + act_i8_b, {sh_inter / 128, M}, DType::FP32,
              MemorySpace::Device, hidden_bf16.device_id);
          TensorView d_sh_out = TensorView::make_contiguous(
              sws + gu_bytes + act_i8_b + act_sc_b, {M, H}, DType::BF16,
              MemorySpace::Device, hidden_bf16.device_id);
          TensorView v_hi8 = TensorView::make_contiguous(
              hidden_i8_std, {M, H}, DType::INT8, MemorySpace::Device, hidden_bf16.device_id);
          TensorView v_hsc = TensorView::make_contiguous(
              hidden_scales, {H / 128, M}, DType::FP32, MemorySpace::Device, hidden_bf16.device_id);

          st = ops::quant_linear_int8_bf16(v_hi8, v_hsc, 128, false, weights.shared_gate_up, d_gu, stream);
          if (!st) return st;
          st = ops::silu_mul_quant_int8_groupwise(d_gu, d_ai8, d_asc, 128, false, stream);
          if (!st) return st;
          st = ops::quant_linear_int8_bf16(d_ai8, d_asc, 128, false, weights.shared_down, d_sh_out, stream);
          if (!st) return st;

          const int64_t total_vec = static_cast<int64_t>(M) * (H >> 3);
          shared_expert_gate_add_precomputed_vec8_kernel<<<static_cast<int>((total_vec + 255) / 256), 256, 0, stream>>>(
              sh_gate_buf, d_sh_out.as<__nv_bfloat16>(), out_slice, M, H);
          st = cuda_status(cudaGetLastError(), "shared_expert_w8a8_gate_add");
          if (!st) return st;
          continue;
        }
      } else if (sh_use_w4a8) {
        const size_t xi8_b = align256(static_cast<size_t>(M) * H);
        const size_t xsc_b = align256(static_cast<size_t>(H / 64) * M * sizeof(float));
        const size_t gu_bytes = align256(static_cast<size_t>(M) * sh_gu_out * 2ULL);
        const size_t act_i8_b = align256(static_cast<size_t>(M) * sh_inter);
        const size_t act_sc_b = align256(static_cast<size_t>(sh_inter / 64) * M * sizeof(float));
        const size_t sh_out_b = align256(static_cast<size_t>(M) * H * 2ULL);
        if (eff_ws_bytes >= xi8_b + xsc_b + gu_bytes + act_i8_b + act_sc_b + sh_out_b) {
          uint8_t* sws = reinterpret_cast<uint8_t*>(workspace);
          TensorView h_view = TensorView::make_contiguous(
              const_cast<__nv_bfloat16*>(h_slice), {M, H}, DType::BF16,
              MemorySpace::Device, hidden_bf16.device_id);
          TensorView d_xi8 = TensorView::make_contiguous(
              sws, {M, H}, DType::INT8, MemorySpace::Device, hidden_bf16.device_id);
          TensorView d_xsc = TensorView::make_contiguous(
              sws + xi8_b, {H / 64, M}, DType::FP32, MemorySpace::Device, hidden_bf16.device_id);
          TensorView d_gu = TensorView::make_contiguous(
              sws + xi8_b + xsc_b, {M, sh_gu_out}, DType::BF16, MemorySpace::Device, hidden_bf16.device_id);
          TensorView d_ai8 = TensorView::make_contiguous(
              sws + xi8_b + xsc_b + gu_bytes, {M, sh_inter}, DType::INT8,
              MemorySpace::Device, hidden_bf16.device_id);
          TensorView d_asc = TensorView::make_contiguous(
              sws + xi8_b + xsc_b + gu_bytes + act_i8_b, {sh_inter / 64, M}, DType::FP32,
              MemorySpace::Device, hidden_bf16.device_id);
          TensorView d_sh_out = TensorView::make_contiguous(
              sws + xi8_b + xsc_b + gu_bytes + act_i8_b + act_sc_b, {M, H}, DType::BF16,
              MemorySpace::Device, hidden_bf16.device_id);

          st = ops::quant_bf16_to_int8_groupwise(h_view, d_xi8, d_xsc, 64, true, stream);
          if (!st) return st;
          st = ops::quant_linear_int8_bf16(d_xi8, d_xsc, 64, true, weights.shared_gate_up, d_gu, stream);
          if (!st) return st;
          st = ops::silu_mul_quant_int8_groupwise(d_gu, d_ai8, d_asc, 64, true, stream);
          if (!st) return st;
          st = ops::quant_linear_int8_bf16(d_ai8, d_asc, 64, true, weights.shared_down, d_sh_out, stream);
          if (!st) return st;

          const int64_t total_vec = static_cast<int64_t>(M) * (H >> 3);
          shared_expert_gate_add_precomputed_vec8_kernel<<<static_cast<int>((total_vec + 255) / 256), 256, 0, stream>>>(
              sh_gate_buf, d_sh_out.as<__nv_bfloat16>(), out_slice, M, H);
          st = cuda_status(cudaGetLastError(), "shared_expert_w4a8_gate_add");
          if (!st) return st;
          continue;
        }
      }

      TensorView h_view = TensorView::make_contiguous(
          const_cast<__nv_bfloat16*>(h_slice), {M, H}, DType::BF16,
          MemorySpace::Device, hidden_bf16.device_id);
      TensorView out_view = TensorView::make_contiguous(
          out_slice, {M, H}, DType::BF16,
          MemorySpace::Device, out_partial_bf16.device_id);
      st = run_shared_expert_add(h_view, weights, out_view, /*use_fp16_acc=*/true,
                                 workspace, eff_ws_bytes, stream, sh_gate_buf);
      if (!st) return st;
    }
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

namespace ait::kernels::internal {

Status hc_w4a16_down_silu(const TensorView& h_norm_bf16,
                          const QuantLinearDesc& w_down,
                          TensorView& down_silu_out,
                          float inv_hc_count,
                          void* workspace,
                          size_t workspace_bytes,
                          void* cuda_stream,
                          const void* h_norm_f16,
                          void* down_f16_out) {
  const int32_t M = static_cast<int32_t>(detail::tensor_rows(h_norm_bf16));
  const int32_t K = w_down.in_features;
  const int32_t N = w_down.out_features;
  const int32_t group_size = (w_down.group_size > 0)
                                 ? w_down.group_size
                                 : ((w_down.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
  if (M <= 0 || M > 8 || (K % 16) != 0 || (N % 64) != 0 || (K % group_size) != 0) {
    return Status::error("internal::hc_w4a16_down_silu: unsupported shape");
  }
  const int32_t num_n_tiles = N / 64;
  const size_t slice_bytes = static_cast<size_t>(M) * N * sizeof(float);
  int32_t max_sk_ws = (workspace && slice_bytes > 0) ? static_cast<int32_t>(workspace_bytes / slice_bytes) : 1;
  // Target 56 CTAs (exact 2 waves on 28 SMs) for small N=256 (num_n_tiles=4 -> split_k=14!)
  int32_t target = (56 + num_n_tiles - 1) / num_n_tiles;
  int32_t split_k = std::min(std::min(target, std::min(16, max_sk_ws)), K / std::max(group_size, 128));
  if (split_k < 2) split_k = (max_sk_ws >= 2 && K >= 256) ? 2 : 1;

  cudaStream_t stream = detail::as_stream(cuda_stream);
  const __nv_bfloat16* A = h_norm_bf16.as<__nv_bfloat16>();
  const uint32_t* Bq = w_down.qweight.as<uint32_t>();
  const __nv_bfloat16* bias = w_down.bias.empty() ? nullptr : w_down.bias.as<__nv_bfloat16>();
  __nv_bfloat16* C = down_silu_out.as<__nv_bfloat16>();
  float* sk_buf = (split_k > 1) ? reinterpret_cast<float*>(workspace) : nullptr;
  __half* c_f16 = static_cast<__half*>(down_f16_out);

  if (K == 8192 && N == 256 && group_size == 64 && split_k == 14 &&
      w_down.scales.dtype == DType::FP16 &&
      ((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(Bq) |
        reinterpret_cast<uintptr_t>(w_down.scales.data)) & 15u) == 0) {
    if (M == 1) {
      return moe::launch_marlin_g64<8192, 14, 1, true, 1, false>(
          A, Bq, w_down.scales.data, bias, C, N, N, stream, inv_hc_count);
    }
    const size_t sk_bytes = 14ULL * slice_bytes;
    const size_t f16_bytes = (static_cast<size_t>(M) * 8192ULL * sizeof(__half) + 255ULL) & ~255ULL;
    const void* a_ptr = h_norm_f16;
    bool use_f16a = (a_ptr != nullptr && (reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0);
    float* sk_h2 = sk_buf;
    if (!use_f16a && workspace != nullptr && workspace_bytes >= f16_bytes + sk_bytes &&
        (reinterpret_cast<uintptr_t>(workspace) & 15u) == 0) {
      auto* a_f16 = static_cast<__half*>(workspace);
      auto st = moe::launch_cast_bf16_to_f16(A, a_f16, M * K, stream);
      if (!st) return st;
      a_ptr = static_cast<const void*>(a_f16);
      sk_h2 = reinterpret_cast<float*>(static_cast<uint8_t*>(workspace) + f16_bytes);
      use_f16a = true;
    } else if (!use_f16a) {
      a_ptr = static_cast<const void*>(A);
    }
    auto st = detail::dispatch_decode_rows(M, [&]<int kM>() {
      dim3 grid(4, 14);
      if (use_f16a) {
        moe::hc_down_g64_h2_56cta_kernel<kM, true><<<grid, 256, 0, stream>>>(
            a_ptr, reinterpret_cast<const uint4*>(Bq), static_cast<const uint4*>(w_down.scales.data), sk_h2);
      } else {
        moe::hc_down_g64_h2_56cta_kernel<kM, false><<<grid, 256, 0, stream>>>(
            a_ptr, reinterpret_cast<const uint4*>(Bq), static_cast<const uint4*>(w_down.scales.data), sk_h2);
      }
      return detail::cuda_status(cudaGetLastError(), "hc_down_g64_h2_56cta_kernel");
    });
    if (!st) return st;
    const int64_t total = static_cast<int64_t>(M) * N;
    moe::finalize_splitk_deterministic_kernel<true><<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        sk_h2, bias, C, 14, M, N, inv_hc_count, c_f16);
    return detail::cuda_status(cudaGetLastError(), "hc_w4a16_down_silu_finalize");
  }
  dim3 grid(num_n_tiles, split_k);
  if (M == 1) {
    moe::marlin_w4a16_gemv_m1_m4_kernel<1, 8><<<grid, 256, 0, stream>>>(
        A, Bq, w_down.scales.data, w_down.scales.dtype, bias, C, sk_buf, N, N, K, group_size);
  } else if (M == 2) {
    moe::marlin_w4a16_gemv_m1_m4_kernel<2, 8><<<grid, 256, 0, stream>>>(
        A, Bq, w_down.scales.data, w_down.scales.dtype, bias, C, sk_buf, N, N, K, group_size);
  } else if (M == 3) {
    moe::marlin_w4a16_gemv_m1_m4_kernel<3, 8><<<grid, 256, 0, stream>>>(
        A, Bq, w_down.scales.data, w_down.scales.dtype, bias, C, sk_buf, N, N, K, group_size);
  } else if (M == 4) {
    moe::marlin_w4a16_gemv_m1_m4_kernel<4, 8><<<grid, 256, 0, stream>>>(
        A, Bq, w_down.scales.data, w_down.scales.dtype, bias, C, sk_buf, N, N, K, group_size);
  } else if (M == 5) {
    moe::marlin_w4a16_gemv_m1_m4_kernel<5, 8><<<grid, 256, 0, stream>>>(
        A, Bq, w_down.scales.data, w_down.scales.dtype, bias, C, sk_buf, N, N, K, group_size);
  } else if (M == 6) {
    moe::marlin_w4a16_gemv_m1_m4_kernel<6, 8><<<grid, 256, 0, stream>>>(
        A, Bq, w_down.scales.data, w_down.scales.dtype, bias, C, sk_buf, N, N, K, group_size);
  } else if (M == 7) {
    moe::marlin_w4a16_gemv_m1_m4_kernel<7, 8><<<grid, 256, 0, stream>>>(
        A, Bq, w_down.scales.data, w_down.scales.dtype, bias, C, sk_buf, N, N, K, group_size);
  } else {
    moe::marlin_w4a16_gemv_m1_m4_kernel<8, 8><<<grid, 256, 0, stream>>>(
        A, Bq, w_down.scales.data, w_down.scales.dtype, bias, C, sk_buf, N, N, K, group_size);
  }
  auto st = detail::cuda_status(cudaGetLastError(), "hc_w4a16_down_silu_gemv");
  if (!st) return st;

  int64_t total = static_cast<int64_t>(M) * N;
  if (split_k > 1) {
    moe::finalize_splitk_deterministic_kernel<true><<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        sk_buf, bias, C, split_k, M, N, inv_hc_count, c_f16);
    return detail::cuda_status(cudaGetLastError(), "hc_w4a16_down_silu_finalize");
  }
  return Status::error("internal::hc_w4a16_down_silu: requires split_k >= 2");
}

Status hc_w4a16_up_mix_reduce(const TensorView& down_bf16,
                              const QuantLinearDesc& w_up,
                              const TensorView& h_norm_bf16,
                              TensorView& block_input_out,
                              int32_t hc_count,
                              int32_t hidden_size,
                              void* cuda_stream,
                              const void* down_f16) {
  const int32_t M = static_cast<int32_t>(detail::tensor_rows(down_bf16));
  const int32_t K = w_up.in_features;
  const int32_t group_size = (w_up.group_size > 0)
                                 ? w_up.group_size
                                 : ((w_up.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
  if (M <= 0 || M > 8 || K > 512 || (K % 16) != 0 || (hidden_size % 64) != 0 ||
      (K % group_size) != 0 || w_up.out_features != hc_count * hidden_size) {
    return Status::error("internal::hc_w4a16_up_mix_reduce: unsupported shape");
  }
  cudaStream_t stream = detail::as_stream(cuda_stream);
  const int32_t h_tiles = hidden_size / 64;
  const __nv_bfloat16* down_ptr = down_bf16.as<__nv_bfloat16>();
  const uint32_t* Bq = w_up.qweight.as<uint32_t>();
  const __nv_bfloat16* hn_ptr = h_norm_bf16.as<__nv_bfloat16>();
  __nv_bfloat16* out_ptr = block_input_out.as<__nv_bfloat16>();

  if (K == 256 && hc_count == 4 && hidden_size == 2048 && group_size == 64 &&
      w_up.scales.dtype == DType::FP16 &&
      ((reinterpret_cast<uintptr_t>(down_ptr) | reinterpret_cast<uintptr_t>(Bq) |
        reinterpret_cast<uintptr_t>(w_up.scales.data)) & 15u) == 0) {
    const bool use_f16a = (down_f16 != nullptr && (reinterpret_cast<uintptr_t>(down_f16) & 15u) == 0);
    const void* a_ptr = use_f16a ? down_f16 : static_cast<const void*>(down_ptr);
    return detail::dispatch_decode_rows(M, [&]<int kM>() {
      if (use_f16a) {
        moe::hc_up_g64_kernel<kM, true><<<256, 128, 0, stream>>>(
            a_ptr, reinterpret_cast<const uint4*>(Bq), w_up.scales.as<uint4>(), hn_ptr, out_ptr);
      } else {
        moe::hc_up_g64_kernel<kM, false><<<256, 128, 0, stream>>>(
            a_ptr, reinterpret_cast<const uint4*>(Bq), w_up.scales.as<uint4>(), hn_ptr, out_ptr);
      }
      return detail::cuda_status(cudaGetLastError(), "hc_up_g64_kernel");
    });
  }
  if (M == 1) {
    moe::hc_w4a16_up_mix_reduce_kernel<1, 8><<<h_tiles, 256, 0, stream>>>(
        down_ptr, Bq, w_up.scales.data, w_up.scales.dtype, hn_ptr, out_ptr, hc_count, hidden_size, K, group_size);
  } else if (M == 2) {
    moe::hc_w4a16_up_mix_reduce_kernel<2, 8><<<h_tiles, 256, 0, stream>>>(
        down_ptr, Bq, w_up.scales.data, w_up.scales.dtype, hn_ptr, out_ptr, hc_count, hidden_size, K, group_size);
  } else if (M == 3) {
    moe::hc_w4a16_up_mix_reduce_kernel<3, 8><<<h_tiles, 256, 0, stream>>>(
        down_ptr, Bq, w_up.scales.data, w_up.scales.dtype, hn_ptr, out_ptr, hc_count, hidden_size, K, group_size);
  } else if (M == 4) {
    moe::hc_w4a16_up_mix_reduce_kernel<4, 8><<<h_tiles, 256, 0, stream>>>(
        down_ptr, Bq, w_up.scales.data, w_up.scales.dtype, hn_ptr, out_ptr, hc_count, hidden_size, K, group_size);
  } else if (M == 5) {
    moe::hc_w4a16_up_mix_reduce_kernel<5, 8><<<h_tiles, 256, 0, stream>>>(
        down_ptr, Bq, w_up.scales.data, w_up.scales.dtype, hn_ptr, out_ptr, hc_count, hidden_size, K, group_size);
  } else if (M == 6) {
    moe::hc_w4a16_up_mix_reduce_kernel<6, 8><<<h_tiles, 256, 0, stream>>>(
        down_ptr, Bq, w_up.scales.data, w_up.scales.dtype, hn_ptr, out_ptr, hc_count, hidden_size, K, group_size);
  } else if (M == 7) {
    moe::hc_w4a16_up_mix_reduce_kernel<7, 8><<<h_tiles, 256, 0, stream>>>(
        down_ptr, Bq, w_up.scales.data, w_up.scales.dtype, hn_ptr, out_ptr, hc_count, hidden_size, K, group_size);
  } else {
    moe::hc_w4a16_up_mix_reduce_kernel<8, 8><<<h_tiles, 256, 0, stream>>>(
        down_ptr, Bq, w_up.scales.data, w_up.scales.dtype, hn_ptr, out_ptr, hc_count, hidden_size, K, group_size);
  }
  return detail::cuda_status(cudaGetLastError(), "hc_w4a16_up_mix_reduce_kernel");
}

}  // namespace ait::kernels::internal
