#include "prefill_tc_gemm.cuh"

#include "ait/kernels.h"
#include "cuda_helpers.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

namespace ait::kernels::internal {

using namespace ait::kernels::detail;

namespace {

// ===========================================================================
// 1. Ampere sm_86 PTX Helpers (lop3 W4 / prmt W8 dequant + ldmatrix + mma + cp.async)
// ===========================================================================
__device__ __forceinline__ uint32_t pf_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t res;
  asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
  return res;
}

__device__ __forceinline__ uint32_t pf_prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t res;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(sel));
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

// Exact bit-level INT8x4 -> 2 x FP16x2 scaled MMA B-fragments (ZERO I2F/F2H!):
//   b_lo low 16b = [int8 k0, int8 k1], b_hi low 16b = [int8 k8, int8 k9]
//   Exact for all int8 in [-128..127]: (1024 + (q ^ 0x80)) - 1152 == float16(q)
__device__ __forceinline__ void pf_dequant_i8x4_to_f16x2_pair(
    uint32_t b_lo, uint32_t b_hi, __half2 scale2, uint32_t& fb0, uint32_t& fb1) {
  constexpr uint32_t kFp16Exp1024 = 0x64006400u;
  constexpr uint32_t kFp16Bias1152 = 0x64806480u;  // 1024 + 128
  const uint32_t w4 = pf_prmt(b_lo, b_hi, 0x5410u);
  const uint32_t u4 = w4 ^ 0x80808080u;
  const uint32_t h0_raw = pf_prmt(u4, kFp16Exp1024, 0x5150u);
  const uint32_t h1_raw = pf_prmt(u4, kFp16Exp1024, 0x5352u);
  const __half2 bias2 = *reinterpret_cast<const __half2*>(&kFp16Bias1152);
  const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h0_raw), bias2), scale2);
  const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&h1_raw), bias2), scale2);
  fb0 = *reinterpret_cast<const uint32_t*>(&h0);
  fb1 = *reinterpret_cast<const uint32_t*>(&h1);
}

__device__ __forceinline__ uint32_t pf_f16x2_to_bf16x2_u32(__half2 h2) {
  float2 f2 = __half22float2(h2);
  __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint32_t pf_f16x2_u32_to_bf16x2_u32(uint32_t h_u32) {
  return pf_f16x2_to_bf16x2_u32(*reinterpret_cast<const __half2*>(&h_u32));
}

__device__ __forceinline__ void pf_ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

// Bank-conflict-free XOR swizzle for BK=32 16-bit tiles (4 x 16B chunks per row)
__device__ __forceinline__ int32_t pf_swz_c8_bk32(int32_t row, int32_t c8) {
  return c8 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ __half pf_load_scale_f16(const void* scales, int64_t idx, DType scale_dtype) {
  if (scale_dtype == DType::FP16) {
    return __ldg(reinterpret_cast<const __half*>(scales) + idx);
  } else if (scale_dtype == DType::BF16) {
    return __float2half(__bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(scales) + idx)));
  } else {
    return __float2half(__ldg(reinterpret_cast<const float*>(scales) + idx));
  }
}

// Load ONLY the 2*kWords scales owned by this warp (word_off .. word_off+kWords-1) directly into registers (0 stack frame!)
template <int kWords>
__device__ __forceinline__ void pf_load_marlin_scales_warp(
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
// 2. True Register-Fused sm_86 Tensor Core W8A16 (INT8) Prefill GEMM!
//    - ZERO HBM weight dequantization, ZERO C_fp16 round-trip, ZERO workspace for FP32-acc!
//    - 3-stage cp.async.cg pipeline + XOR-swizzled sA + ldmatrix.x4 + 48B conflict-free sB
//    - Exact prmt+xor INT8->FP16 register unpack reused across 4 M-tiles per warp!
//    - L2 CTA grid swizzling (kGroupN=8) keeps active tiles hot in 3 MB L2 cache!
// ===========================================================================
template <int kBM, int kBN, int kWarpsM, int kWarpsN, int kStages, bool kFp16Acc, bool kOutScaleSilu = false,
          int kMinBlocks = 2, int kFixedK = 0, int kBurst = 1>
__global__ void __launch_bounds__(kWarpsM * kWarpsN * 32, kMinBlocks) prefill_w8a16_tc_gemm_kernel(
    const void* __restrict__ A_ptr,          // [M, K] (__half if kFp16Acc else __nv_bfloat16)
    const int8_t* __restrict__ W_i8,         // [N, K] row-major INT8
    const void* __restrict__ scales,         // [N] or [N, K/group_size]
    DType scale_dtype,
    const float* __restrict__ row_scales,    // optional [M] (for kFp16Acc outlier scaling)
    const __nv_bfloat16* __restrict__ bias,  // optional [N]
    void* __restrict__ C_ptr,                // [M, N] (__half if kOutScaleSilu else __nv_bfloat16)
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    float out_scale) {
  // Qwen G128 projections span four K stages per scale. Expose that
  // period to the compiler without changing the order of the MMA chain.
  static_assert(kFixedK == 0 || (kFp16Acc && kFixedK % 128 == 0));
  if constexpr (kFixedK) {
    K = kFixedK;
    group_size = 128;
    scale_dtype = DType::FP16;
    bias = nullptr;
  }
  constexpr int kBK = 32;
  constexpr int kThreads = kWarpsM * kWarpsN * 32;
  constexpr int kWM = kBM / kWarpsM;
  constexpr int kWN = kBN / kWarpsN;
  constexpr int kMTiles = kWM / 16;
  constexpr int kNBlks = kWN / 8;

  // L2-friendly 8-wide N-group swizzled CTA rasterization
  const int32_t num_m_tiles = (M + kBM - 1) / kBM;
  const int32_t num_n_tiles = (N + kBN - 1) / kBN;
  int32_t tm, tn;
  if (num_n_tiles >= 4) {
    constexpr int32_t kGroupN = 8;
    const int32_t linear_id = blockIdx.x;
    const int32_t tiles_per_group = num_m_tiles * kGroupN;
    const int32_t grp_id = linear_id / tiles_per_group;
    const int32_t first_n = grp_id * kGroupN;
    const int32_t cur_gn = min(kGroupN, num_n_tiles - first_n);
    const int32_t in_grp = linear_id - grp_id * tiles_per_group;
    tm = in_grp / cur_gn;
    tn = first_n + (in_grp % cur_gn);
  } else {
    tn = blockIdx.x % num_n_tiles;
    tm = blockIdx.x / num_n_tiles;
  }

  const int32_t m_base = tm * kBM;
  const int32_t n_base = tn * kBN;

  const int32_t wid = threadIdx.x >> 5;
  const int32_t wm = wid / kWarpsN;
  const int32_t wn = wid % kWarpsN;
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  // XOR-swizzled sA (ZERO bank conflicts on cp.async & ldmatrix.x4!)
  // Compact 32B-strided sB (saves 33% SMEM -> unlocks 3-4 CTAs/SM occupancy!)
  __shared__ __align__(16) uint16_t sA[kStages][kBM][kBK];
  // For short G128 prompts the 32-byte strips are too far apart in
  // DRAM. Read 2 or 4 adjacent K stages per row in one warp transaction.
  // Two banks keep a new burst away from the rows still used by the MMA.
  static_assert(kBurst == 1 || ((kBurst == 2 || kBurst == 4) && kFixedK == 2048 && kStages == 3));
  constexpr int kBStages = kBurst == 1 ? kStages : kBurst * 2;
  __shared__ __align__(16) int8_t sB[kBStages][kBN][kBK];

  const uint16_t* A_u16 = reinterpret_cast<const uint16_t*>(A_ptr);
  const int32_t num_stages = K / kBK;
  const bool per_ch = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_ch ? 1 : (K / group_size);

  auto issue_stage = [&](int32_t stage, int32_t buf) {
    const int32_t k0 = stage * kBK;
    constexpr int32_t kAChunks = kBM * 4;
    #pragma unroll
    for (int32_t idx = threadIdx.x; idx < kAChunks; idx += kThreads) {
      const int32_t r = idx >> 2;
      const int32_t c8 = idx & 3;
      const int32_t sc8 = pf_swz_c8_bk32(r, c8);
      const int32_t gm = m_base + r;
      const bool valid = (gm < M);
      const void* gptr = valid ? static_cast<const void*>(A_u16 + static_cast<int64_t>(gm) * K + k0 + (c8 << 3))
                               : static_cast<const void*>(A_u16);
      pf_cp_async_cg_16(&sA[buf][r][sc8 << 3], gptr, valid ? 16 : 0);
    }
    if (stage % kBurst == 0) {
      constexpr int32_t kBChunks = kBN * 2 * kBurst;
      #pragma unroll
      for (int32_t idx = threadIdx.x; idx < kBChunks; idx += kThreads) {
        const int32_t r = idx / (2 * kBurst);
        const int32_t sub = (idx >> 1) % kBurst;
        const int32_t c16 = (idx & 1) << 4;
        const int32_t gn = n_base + r;
        const bool valid = (gn < N);
        const void* gptr = valid ? static_cast<const void*>(
            W_i8 + static_cast<int64_t>(gn) * K + k0 + sub * kBK + c16) : static_cast<const void*>(W_i8);
        const int32_t slot = kBurst == 1 ? buf : (stage % kBStages) + sub;
        pf_cp_async_cg_16(&sB[slot][r][c16], gptr, valid ? 16 : 0);
      }
    }
    pf_cp_async_commit();
  };

  const int32_t preload = min(kStages - 1, num_stages);
  for (int32_t s = 0; s < preload; ++s) {
    issue_stage(s, s);
  }

  __half2 s_reg[kNBlks];
  PrefillScaleCursor scales_cursor;
  if (per_ch) {
    #pragma unroll
    for (int nb = 0; nb < kNBlks; ++nb) {
      const int32_t gn = n_base + wn * kWN + nb * 8 + group_id;
      __half sv = (gn < N) ? pf_load_scale_f16(scales, gn, scale_dtype) : __float2half(0.0f);
      s_reg[nb] = __half2half2(sv);
    }
  }

  int32_t cur = 0;
  int32_t wr_buf = preload % kStages;

  if constexpr (kFp16Acc) {
    uint32_t acc[kMTiles][kNBlks][2];
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        acc[mr][nb][0] = 0u;
        acc[mr][nb][1] = 0u;
      }
    }

    constexpr int unroll_stages = kFixedK ? 4 : 1;
    #pragma unroll unroll_stages
    for (int32_t stage = 0; stage < num_stages; ++stage) {
      if (stage + 1 < num_stages) {
        pf_cp_async_wait<kStages - 2>();
      } else {
        pf_cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t next_issue = stage + (kStages - 1);
      if (next_issue < num_stages) {
        issue_stage(next_issue, wr_buf);
        wr_buf = (wr_buf + 1 == kStages) ? 0 : (wr_buf + 1);
      }

      if (!per_ch) {
        if (kFixedK ? (stage % 4 == 0) : scales_cursor.advance(stage * kBK, group_size)) {
          const int32_t g = kFixedK ? stage / 4 : scales_cursor.index;
          #pragma unroll
          for (int nb = 0; nb < kNBlks; ++nb) {
            const int32_t gn = n_base + wn * kWN + nb * 8 + group_id;
            __half sv = (gn < N)
                            ? pf_load_scale_f16(scales, static_cast<int64_t>(gn) * num_groups + g, scale_dtype)
                            : __float2half(0.0f);
            s_reg[nb] = __half2half2(sv);
          }
        }
      }

      const int b_stage = kBurst == 1 ? cur : stage % kBStages;
      // Software-pipelined kt=0 -> kt=1: batch SMEM loads + unpack before MMA!
      // When kMTiles > 4 (e.g. WM=128 -> 8 M-tiles), stream frag_a in 4-tile halves to keep regs lean!
      uint32_t b_lo0[kNBlks], b_hi0[kNBlks];
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const int32_t b_row = wn * kWN + nb * 8 + group_id;
        b_lo0[nb] = *reinterpret_cast<const uint16_t*>(&sB[b_stage][b_row][2 * t]);
        b_hi0[nb] = *reinterpret_cast<const uint16_t*>(&sB[b_stage][b_row][2 * t + 8]);
      }
      uint32_t fb0[kNBlks][2];
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        pf_dequant_i8x4_to_f16x2_pair(b_lo0[nb], b_hi0[nb], s_reg[nb], fb0[nb][0], fb0[nb][1]);
      }
      if constexpr (kMTiles <= 4) {
        uint32_t frag_a0[kMTiles][4];
        #pragma unroll
        for (int mr = 0; mr < kMTiles; ++mr) {
          const int32_t r_ld = wm * kWM + mr * 16 + (lane & 15);
          const int32_t c8_ld = (lane >> 4);
          const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
          pf_ldmatrix_x4(frag_a0[mr], &sA[cur][r_ld][sc8_ld << 3]);
        }
        uint32_t frag_a1[kMTiles][4];
        uint32_t b_lo1[kNBlks], b_hi1[kNBlks];
        #pragma unroll
        for (int mr = 0; mr < kMTiles; ++mr) {
          const int32_t r_ld = wm * kWM + mr * 16 + (lane & 15);
          const int32_t c8_ld = 2 + (lane >> 4);
          const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
          pf_ldmatrix_x4(frag_a1[mr], &sA[cur][r_ld][sc8_ld << 3]);
        }
        #pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          const int32_t b_row = wn * kWN + nb * 8 + group_id;
          b_lo1[nb] = *reinterpret_cast<const uint16_t*>(&sB[b_stage][b_row][16 + 2 * t]);
          b_hi1[nb] = *reinterpret_cast<const uint16_t*>(&sB[b_stage][b_row][16 + 2 * t + 8]);
        }
        #pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          #pragma unroll
          for (int mr = 0; mr < kMTiles; ++mr) {
            pf_mma_m16n8k16_f16_f16(acc[mr][nb], frag_a0[mr], fb0[nb]);
          }
        }
        uint32_t fb1[kNBlks][2];
        #pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          pf_dequant_i8x4_to_f16x2_pair(b_lo1[nb], b_hi1[nb], s_reg[nb], fb1[nb][0], fb1[nb][1]);
        }
        #pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          #pragma unroll
          for (int mr = 0; mr < kMTiles; ++mr) {
            pf_mma_m16n8k16_f16_f16(acc[mr][nb], frag_a1[mr], fb1[nb]);
          }
        }
      } else {
        // 8 M-tiles reuse (WM=128): stream frag_a in 4-tile halves -> HALF dequant ALU & lean regs!
        #pragma unroll
        for (int mh = 0; mh < kMTiles; mh += 4) {
          uint32_t fa[4][4];
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int32_t r_ld = wm * kWM + (mh + m) * 16 + (lane & 15);
            const int32_t c8_ld = (lane >> 4);
            const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
            pf_ldmatrix_x4(fa[m], &sA[cur][r_ld][sc8_ld << 3]);
          }
          #pragma unroll
          for (int nb = 0; nb < kNBlks; ++nb) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
              pf_mma_m16n8k16_f16_f16(acc[mh + m][nb], fa[m], fb0[nb]);
            }
          }
        }
        uint32_t b_lo1[kNBlks], b_hi1[kNBlks];
        #pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          const int32_t b_row = wn * kWN + nb * 8 + group_id;
          b_lo1[nb] = *reinterpret_cast<const uint16_t*>(&sB[b_stage][b_row][16 + 2 * t]);
          b_hi1[nb] = *reinterpret_cast<const uint16_t*>(&sB[b_stage][b_row][16 + 2 * t + 8]);
        }
        uint32_t fb1[kNBlks][2];
        #pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          pf_dequant_i8x4_to_f16x2_pair(b_lo1[nb], b_hi1[nb], s_reg[nb], fb1[nb][0], fb1[nb][1]);
        }
        #pragma unroll
        for (int mh = 0; mh < kMTiles; mh += 4) {
          uint32_t fa[4][4];
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int32_t r_ld = wm * kWM + (mh + m) * 16 + (lane & 15);
            const int32_t c8_ld = 2 + (lane >> 4);
            const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
            pf_ldmatrix_x4(fa[m], &sA[cur][r_ld][sc8_ld << 3]);
          }
          #pragma unroll
          for (int nb = 0; nb < kNBlks; ++nb) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
              pf_mma_m16n8k16_f16_f16(acc[mh + m][nb], fa[m], fb1[nb]);
            }
          }
        }
      }

      cur = (cur + 1 == kStages) ? 0 : (cur + 1);
    }

    // Fused epilogue: row_scales + bias + BF16 (or scale*SiLU -> FP16 for HC-4 down!)
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      const int32_t gm0 = m_base + wm * kWM + mr * 16 + group_id;
      const int32_t gm1 = gm0 + 8;
      const float rsc0 = (row_scales != nullptr && gm0 < M) ? __ldg(&row_scales[gm0]) : 1.0f;
      const float rsc1 = (row_scales != nullptr && gm1 < M) ? __ldg(&row_scales[gm1]) : 1.0f;
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const int32_t gn0 = n_base + wn * kWN + nb * 8 + 2 * t;
        if (gn0 >= N) continue;
        float b0 = 0.0f, b1 = 0.0f;
        if (bias != nullptr) {
          float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + gn0));
          b0 = bf.x; b1 = bf.y;
        }
        if (gm0 < M) {
          float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc[mr][nb][0]));
          float v0 = f0.x * rsc0 + b0;
          float v1 = f0.y * rsc0 + b1;
          if constexpr (kOutScaleSilu) {
            *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(C_ptr) + static_cast<int64_t>(gm0) * N + gn0) =
                __floats2half2_rn(silu_f32(v0 * out_scale), silu_f32(v1 * out_scale));
          } else {
            *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(C_ptr) + static_cast<int64_t>(gm0) * N + gn0) =
                __floats2bfloat162_rn(v0, v1);
          }
        }
        if (gm1 < M) {
          float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc[mr][nb][1]));
          float v2 = f1.x * rsc1 + b0;
          float v3 = f1.y * rsc1 + b1;
          if constexpr (kOutScaleSilu) {
            *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(C_ptr) + static_cast<int64_t>(gm1) * N + gn0) =
                __floats2half2_rn(silu_f32(v2 * out_scale), silu_f32(v3 * out_scale));
          } else {
            *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(C_ptr) + static_cast<int64_t>(gm1) * N + gn0) =
                __floats2bfloat162_rn(v2, v3);
          }
        }
      }
    }
  } else {
    float acc[kMTiles][kNBlks][4];
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        acc[mr][nb][0] = 0.0f; acc[mr][nb][1] = 0.0f;
        acc[mr][nb][2] = 0.0f; acc[mr][nb][3] = 0.0f;
      }
    }

    for (int32_t stage = 0; stage < num_stages; ++stage) {
      if (stage + 1 < num_stages) {
        pf_cp_async_wait<kStages - 2>();
      } else {
        pf_cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t next_issue = stage + (kStages - 1);
      if (next_issue < num_stages) {
        issue_stage(next_issue, wr_buf);
        wr_buf = (wr_buf + 1 == kStages) ? 0 : (wr_buf + 1);
      }

      if (!per_ch) {
        if (scales_cursor.advance(stage * kBK, group_size)) {
          const int32_t g = scales_cursor.index;
          #pragma unroll
          for (int nb = 0; nb < kNBlks; ++nb) {
            const int32_t gn = n_base + wn * kWN + nb * 8 + group_id;
            __half sv = (gn < N)
                            ? pf_load_scale_f16(scales, static_cast<int64_t>(gn) * num_groups + g, scale_dtype)
                            : __float2half(0.0f);
            s_reg[nb] = __half2half2(sv);
          }
        }
      }

      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int32_t k_off = kt * 16;
        uint32_t b_lo[kNBlks], b_hi[kNBlks];
        #pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          const int32_t b_row = wn * kWN + nb * 8 + group_id;
          b_lo[nb] = *reinterpret_cast<const uint16_t*>(&sB[cur][b_row][k_off + 2 * t]);
          b_hi[nb] = *reinterpret_cast<const uint16_t*>(&sB[cur][b_row][k_off + 2 * t + 8]);
        }
        uint32_t fb[kNBlks][2];
        #pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          uint32_t fb_f16[2];
          pf_dequant_i8x4_to_f16x2_pair(b_lo[nb], b_hi[nb], s_reg[nb], fb_f16[0], fb_f16[1]);
          fb[nb][0] = pf_f16x2_u32_to_bf16x2_u32(fb_f16[0]);
          fb[nb][1] = pf_f16x2_u32_to_bf16x2_u32(fb_f16[1]);
        }
        if constexpr (kMTiles <= 4) {
          uint32_t frag_a[kMTiles][4];
          #pragma unroll
          for (int mr = 0; mr < kMTiles; ++mr) {
            const int32_t r_ld = wm * kWM + mr * 16 + (lane & 15);
            const int32_t c8_ld = kt * 2 + (lane >> 4);
            const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
            pf_ldmatrix_x4(frag_a[mr], &sA[cur][r_ld][sc8_ld << 3]);
          }
          #pragma unroll
          for (int nb = 0; nb < kNBlks; ++nb) {
            #pragma unroll
            for (int mr = 0; mr < kMTiles; ++mr) {
              pf_mma_m16n8k16_bf16_f32(acc[mr][nb], frag_a[mr], fb[nb]);
            }
          }
        } else {
          #pragma unroll
          for (int mh = 0; mh < kMTiles; mh += 4) {
            uint32_t fa[4][4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
              const int32_t r_ld = wm * kWM + (mh + m) * 16 + (lane & 15);
              const int32_t c8_ld = kt * 2 + (lane >> 4);
              const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
              pf_ldmatrix_x4(fa[m], &sA[cur][r_ld][sc8_ld << 3]);
            }
            #pragma unroll
            for (int nb = 0; nb < kNBlks; ++nb) {
              #pragma unroll
              for (int m = 0; m < 4; ++m) {
                pf_mma_m16n8k16_bf16_f32(acc[mh + m][nb], fa[m], fb[nb]);
              }
            }
          }
        }
      }

      cur = (cur + 1 == kStages) ? 0 : (cur + 1);
    }

    __nv_bfloat16* C_bf16 = reinterpret_cast<__nv_bfloat16*>(C_ptr);
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      const int32_t gm0 = m_base + wm * kWM + mr * 16 + group_id;
      const int32_t gm1 = gm0 + 8;
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const int32_t gn0 = n_base + wn * kWN + nb * 8 + 2 * t;
        if (gn0 >= N) continue;
        float b0 = 0.0f, b1 = 0.0f;
        if (bias != nullptr) {
          float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + gn0));
          b0 = bf.x; b1 = bf.y;
        }
        if (gm0 < M) {
          *reinterpret_cast<__nv_bfloat162*>(C_bf16 + static_cast<int64_t>(gm0) * N + gn0) =
              __floats2bfloat162_rn(acc[mr][nb][0] + b0, acc[mr][nb][1] + b1);
        }
        if (gm1 < M) {
          *reinterpret_cast<__nv_bfloat162*>(C_bf16 + static_cast<int64_t>(gm1) * N + gn0) =
              __floats2bfloat162_rn(acc[mr][nb][2] + b0, acc[mr][nb][3] + b1);
        }
      }
    }
  }
}

// ===========================================================================
// 2B. True Register-Fused sm_86 Tensor Core Marlin W4A16 Prefill GEMM!
//     - ZERO HBM weight dequantization (saves 4x weight traffic!), ZERO C_fp16 round-trip!
//     - 3-stage cp.async.cg pipeline + XOR-swizzled sA + ldmatrix.x4 + L2 grid swizzling!
//     - 4 M-tiles reuse per unpacked INT4 Marlin word!
// ===========================================================================
template <int kBM, int kBN, int kWarpsM, int kWarpsN, int kStages, bool kFp16Acc, bool kOutScaleSilu = false,
          int kMinBlocks = 2, bool kDirectBf16 = false, int kFixedK = 0>
__global__ void __launch_bounds__(kWarpsM * kWarpsN * 32, kMinBlocks) prefill_marlin_w4a16_tc_gemm_kernel(
    const void* __restrict__ A_ptr,          // [M, K] (__half if kFp16Acc else __nv_bfloat16)
    const uint32_t* __restrict__ B_qweight,  // [K/16, N*2]
    const void* __restrict__ B_scales,       // [K/g, N] (Marlin-permuted)
    DType scale_dtype,
    const float* __restrict__ row_scales,    // optional [M]
    const __nv_bfloat16* __restrict__ bias,  // optional [N]
    void* __restrict__ C_ptr,                // [M, N] (__half if kOutScaleSilu else __nv_bfloat16)
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    float out_scale) {
  // The G64 Marlin matrices on this model reuse each scale for two
  // K stages. Fold the group cursor and preserve the MMA order.
  static_assert(kFixedK == 0 || (kFp16Acc && kFixedK % 64 == 0));
  if constexpr (kFixedK) {
    K = kFixedK;
    group_size = 64;
    scale_dtype = DType::FP16;
    bias = nullptr;
  }
  // The 17..63 row Marlin path converts the raw activation without
  // row scaling. Keep that conversion in registers, before the MMA.
  static_assert(!kDirectBf16 || (kFp16Acc && kBM <= 64));
  auto load_a = [](uint32_t (&frag)[4], const uint16_t* ptr) {
    pf_ldmatrix_x4(frag, ptr);
    if constexpr (kDirectBf16) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const auto v = *reinterpret_cast<const __nv_bfloat162*>(&frag[j]);
        const auto h = __float22half2_rn(__bfloat1622float2(v));
        frag[j] = *reinterpret_cast<const uint32_t*>(&h);
      }
    }
  };
  constexpr int kBK = 32;
  constexpr int kThreads = kWarpsM * kWarpsN * 32;
  constexpr int kWM = kBM / kWarpsM;
  constexpr int kWN = kBN / kWarpsN;
  constexpr int kMTiles = kWM / 16;
  constexpr int kNBlks = kWN / 8;        // 4 for WN=32, 2 for WN=16
  constexpr int kWordsPerWarp = kWN / 16; // 2 for WN=32, 1 for WN=16
  constexpr int kNTilesPerCta = kBN / 64; // 2 for BN=128, 1 for BN=64

  const int32_t num_m_tiles = (M + kBM - 1) / kBM;
  const int32_t num_n_tiles = N / kBN;
  int32_t tm, tn;
  if (num_n_tiles >= 4) {
    constexpr int32_t kGroupN = 8;
    const int32_t linear_id = blockIdx.x;
    const int32_t tiles_per_group = num_m_tiles * kGroupN;
    const int32_t grp_id = linear_id / tiles_per_group;
    const int32_t first_n = grp_id * kGroupN;
    const int32_t cur_gn = min(kGroupN, num_n_tiles - first_n);
    const int32_t in_grp = linear_id - grp_id * tiles_per_group;
    tm = in_grp / cur_gn;
    tn = first_n + (in_grp % cur_gn);
  } else {
    tn = blockIdx.x % num_n_tiles;
    tm = blockIdx.x / num_n_tiles;
  }

  const int32_t m_base = tm * kBM;
  const int32_t wid = threadIdx.x >> 5;
  const int32_t wm = wid / kWarpsN;
  const int32_t wn = wid % kWarpsN;
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  // Which 64-col Marlin N-tile & word offset within that N-tile this warp owns:
  const int32_t which_nt = (kNTilesPerCta == 2) ? (wn >> 1) : 0;
  const int32_t word_off = (kNTilesPerCta == 2) ? ((wn & 1) * 2) : wn;
  const int32_t tn_marlin = tn * kNTilesPerCta + which_nt;

  __shared__ __align__(16) uint16_t sA[kStages][kBM][kBK];
  __shared__ __align__(16) uint32_t sB[kStages][kNTilesPerCta][2][128];

  const uint16_t* A_u16 = reinterpret_cast<const uint16_t*>(A_ptr);
  const int32_t num_stages = K / kBK;
  const int32_t q_row_stride = N * 2;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  auto issue_stage = [&](int32_t stage, int32_t buf) {
    const int32_t k0 = stage * kBK;
    constexpr int32_t kAChunks = kBM * 4;
    #pragma unroll
    for (int32_t idx = threadIdx.x; idx < kAChunks; idx += kThreads) {
      const int32_t r = idx >> 2;
      const int32_t c8 = idx & 3;
      const int32_t sc8 = pf_swz_c8_bk32(r, c8);
      const int32_t gm = m_base + r;
      const bool valid = (gm < M);
      const void* gptr = valid ? static_cast<const void*>(A_u16 + static_cast<int64_t>(gm) * K + k0 + (c8 << 3))
                               : static_cast<const void*>(A_u16);
      pf_cp_async_cg_16(&sA[buf][r][sc8 << 3], gptr, valid ? 16 : 0);
    }
    constexpr int32_t kBChunks = kNTilesPerCta * 64;
    if (threadIdx.x < kBChunks) {
      const int32_t nt_loc = threadIdx.x >> 6;
      const int32_t sub = threadIdx.x & 63;
      const int32_t kt = sub >> 5;
      const int32_t blane = sub & 31;
      const int32_t tk = stage * 2 + kt;
      const int32_t tn_load = tn * kNTilesPerCta + nt_loc;
      pf_cp_async_cg_16(&sB[buf][nt_loc][kt][blane * 4],
                        B_qweight + static_cast<int64_t>(tk) * q_row_stride + tn_load * 128 + blane * 4, 16);
    }
    pf_cp_async_commit();
  };

  const int32_t preload = min(kStages - 1, num_stages);
  for (int32_t s = 0; s < preload; ++s) {
    issue_stage(s, s);
  }

  PrefillScaleCursor scales_cursor;
  __half2 sc_reg[kWordsPerWarp * 2];  // Strictly register-resident (0 stack frame!)
  int32_t cur = 0;
  int32_t wr_buf = preload % kStages;

  if constexpr (kFp16Acc) {
    uint32_t acc[kMTiles][kNBlks][2];
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        acc[mr][nb][0] = 0u;
        acc[mr][nb][1] = 0u;
      }
    }

    constexpr int unroll_stages = kFixedK ? (kBM <= 64 ? 8 : 2) : 1;
    #pragma unroll unroll_stages
    for (int32_t stage = 0; stage < num_stages; ++stage) {
      if (stage + 1 < num_stages) {
        pf_cp_async_wait<kStages - 2>();
      } else {
        pf_cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t next_issue = stage + (kStages - 1);
      if (next_issue < num_stages) {
        issue_stage(next_issue, wr_buf);
        wr_buf = (wr_buf + 1 == kStages) ? 0 : (wr_buf + 1);
      }

      if (kFixedK ? (stage % 2 == 0) : scales_cursor.advance(stage * kBK, group_size)) {
        const int32_t g = kFixedK ? stage / 2 : scales_cursor.index;
        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(B_scales) +
                               static_cast<int64_t>(g) * N * s_elem_bytes;
        pf_load_marlin_scales_warp<kWordsPerWarp>(s_row, scale_dtype, tn_marlin, group_id, word_off, sc_reg);
      }

      // Software-pipelined kt=0 -> kt=1 (supports WM=128 8-M-tile reuse cleanly!)
      uint32_t w0[kWordsPerWarp];
      #pragma unroll
      for (int jj = 0; jj < kWordsPerWarp; ++jj) {
        w0[jj] = sB[cur][which_nt][0][lane * 4 + word_off + jj];
      }
      uint32_t fb0[kNBlks][2];
      #pragma unroll
      for (int jj = 0; jj < kWordsPerWarp; ++jj) {
        __half2 h00 = pf_dequant_u4x2_to_f16x2(w0[jj], sc_reg[2 * jj]);
        __half2 h01 = pf_dequant_u4x2_to_f16x2(w0[jj] >> 4, sc_reg[2 * jj]);
        __half2 h10 = pf_dequant_u4x2_to_f16x2(w0[jj] >> 8, sc_reg[2 * jj + 1]);
        __half2 h11 = pf_dequant_u4x2_to_f16x2(w0[jj] >> 12, sc_reg[2 * jj + 1]);
        fb0[2 * jj][0]     = *reinterpret_cast<uint32_t*>(&h00);
        fb0[2 * jj][1]     = *reinterpret_cast<uint32_t*>(&h01);
        fb0[2 * jj + 1][0] = *reinterpret_cast<uint32_t*>(&h10);
        fb0[2 * jj + 1][1] = *reinterpret_cast<uint32_t*>(&h11);
      }
      if constexpr (kMTiles <= 4) {
        uint32_t frag_a0[kMTiles][4];
        #pragma unroll
        for (int mr = 0; mr < kMTiles; ++mr) {
          const int32_t r_ld = wm * kWM + mr * 16 + (lane & 15);
          const int32_t c8_ld = (lane >> 4);
          const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
          load_a(frag_a0[mr], &sA[cur][r_ld][sc8_ld << 3]);
        }
        uint32_t frag_a1[kMTiles][4];
        uint32_t w1[kWordsPerWarp];
        #pragma unroll
        for (int mr = 0; mr < kMTiles; ++mr) {
          const int32_t r_ld = wm * kWM + mr * 16 + (lane & 15);
          const int32_t c8_ld = 2 + (lane >> 4);
          const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
          load_a(frag_a1[mr], &sA[cur][r_ld][sc8_ld << 3]);
        }
        #pragma unroll
        for (int jj = 0; jj < kWordsPerWarp; ++jj) {
          w1[jj] = sB[cur][which_nt][1][lane * 4 + word_off + jj];
        }
        #pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          #pragma unroll
          for (int mr = 0; mr < kMTiles; ++mr) {
            pf_mma_m16n8k16_f16_f16(acc[mr][nb], frag_a0[mr], fb0[nb]);
          }
        }
        uint32_t fb1[kNBlks][2];
        #pragma unroll
        for (int jj = 0; jj < kWordsPerWarp; ++jj) {
          __half2 h00 = pf_dequant_u4x2_to_f16x2(w1[jj], sc_reg[2 * jj]);
          __half2 h01 = pf_dequant_u4x2_to_f16x2(w1[jj] >> 4, sc_reg[2 * jj]);
          __half2 h10 = pf_dequant_u4x2_to_f16x2(w1[jj] >> 8, sc_reg[2 * jj + 1]);
          __half2 h11 = pf_dequant_u4x2_to_f16x2(w1[jj] >> 12, sc_reg[2 * jj + 1]);
          fb1[2 * jj][0]     = *reinterpret_cast<uint32_t*>(&h00);
          fb1[2 * jj][1]     = *reinterpret_cast<uint32_t*>(&h01);
          fb1[2 * jj + 1][0] = *reinterpret_cast<uint32_t*>(&h10);
          fb1[2 * jj + 1][1] = *reinterpret_cast<uint32_t*>(&h11);
        }
        #pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          #pragma unroll
          for (int mr = 0; mr < kMTiles; ++mr) {
            pf_mma_m16n8k16_f16_f16(acc[mr][nb], frag_a1[mr], fb1[nb]);
          }
        }
      } else {
        #pragma unroll
        for (int mh = 0; mh < kMTiles; mh += 4) {
          uint32_t fa[4][4];
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int32_t r_ld = wm * kWM + (mh + m) * 16 + (lane & 15);
            const int32_t c8_ld = (lane >> 4);
            const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
            pf_ldmatrix_x4(fa[m], &sA[cur][r_ld][sc8_ld << 3]);
          }
          #pragma unroll
          for (int nb = 0; nb < kNBlks; ++nb) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
              pf_mma_m16n8k16_f16_f16(acc[mh + m][nb], fa[m], fb0[nb]);
            }
          }
        }
        uint32_t w1[kWordsPerWarp];
        #pragma unroll
        for (int jj = 0; jj < kWordsPerWarp; ++jj) {
          w1[jj] = sB[cur][which_nt][1][lane * 4 + word_off + jj];
        }
        uint32_t fb1[kNBlks][2];
        #pragma unroll
        for (int jj = 0; jj < kWordsPerWarp; ++jj) {
          __half2 h00 = pf_dequant_u4x2_to_f16x2(w1[jj], sc_reg[2 * jj]);
          __half2 h01 = pf_dequant_u4x2_to_f16x2(w1[jj] >> 4, sc_reg[2 * jj]);
          __half2 h10 = pf_dequant_u4x2_to_f16x2(w1[jj] >> 8, sc_reg[2 * jj + 1]);
          __half2 h11 = pf_dequant_u4x2_to_f16x2(w1[jj] >> 12, sc_reg[2 * jj + 1]);
          fb1[2 * jj][0]     = *reinterpret_cast<uint32_t*>(&h00);
          fb1[2 * jj][1]     = *reinterpret_cast<uint32_t*>(&h01);
          fb1[2 * jj + 1][0] = *reinterpret_cast<uint32_t*>(&h10);
          fb1[2 * jj + 1][1] = *reinterpret_cast<uint32_t*>(&h11);
        }
        #pragma unroll
        for (int mh = 0; mh < kMTiles; mh += 4) {
          uint32_t fa[4][4];
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int32_t r_ld = wm * kWM + (mh + m) * 16 + (lane & 15);
            const int32_t c8_ld = 2 + (lane >> 4);
            const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
            pf_ldmatrix_x4(fa[m], &sA[cur][r_ld][sc8_ld << 3]);
          }
          #pragma unroll
          for (int nb = 0; nb < kNBlks; ++nb) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
              pf_mma_m16n8k16_f16_f16(acc[mh + m][nb], fa[m], fb1[nb]);
            }
          }
        }
      }

      cur = (cur + 1 == kStages) ? 0 : (cur + 1);
    }

    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      const int32_t gm0 = m_base + wm * kWM + mr * 16 + group_id;
      const int32_t gm1 = gm0 + 8;
      const float rsc0 = (row_scales != nullptr && gm0 < M) ? __ldg(&row_scales[gm0]) : 1.0f;
      const float rsc1 = (row_scales != nullptr && gm1 < M) ? __ldg(&row_scales[gm1]) : 1.0f;
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const int32_t gn0 = tn_marlin * 64 + word_off * 16 + nb * 8 + 2 * t;
        float b0 = 0.0f, b1 = 0.0f;
        if (bias != nullptr) {
          float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + gn0));
          b0 = bf.x; b1 = bf.y;
        }
        if (gm0 < M) {
          float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc[mr][nb][0]));
          float v0 = f0.x * rsc0 + b0;
          float v1 = f0.y * rsc0 + b1;
          if constexpr (kOutScaleSilu) {
            *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(C_ptr) + static_cast<int64_t>(gm0) * N + gn0) =
                __floats2half2_rn(silu_f32(v0 * out_scale), silu_f32(v1 * out_scale));
          } else {
            *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(C_ptr) + static_cast<int64_t>(gm0) * N + gn0) =
                __floats2bfloat162_rn(v0, v1);
          }
        }
        if (gm1 < M) {
          float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc[mr][nb][1]));
          float v2 = f1.x * rsc1 + b0;
          float v3 = f1.y * rsc1 + b1;
          if constexpr (kOutScaleSilu) {
            *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(C_ptr) + static_cast<int64_t>(gm1) * N + gn0) =
                __floats2half2_rn(silu_f32(v2 * out_scale), silu_f32(v3 * out_scale));
          } else {
            *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(C_ptr) + static_cast<int64_t>(gm1) * N + gn0) =
                __floats2bfloat162_rn(v2, v3);
          }
        }
      }
    }
  } else {
    float acc[kMTiles][kNBlks][4];
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        acc[mr][nb][0] = 0.0f; acc[mr][nb][1] = 0.0f;
        acc[mr][nb][2] = 0.0f; acc[mr][nb][3] = 0.0f;
      }
    }

    for (int32_t stage = 0; stage < num_stages; ++stage) {
      if (stage + 1 < num_stages) {
        pf_cp_async_wait<kStages - 2>();
      } else {
        pf_cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t next_issue = stage + (kStages - 1);
      if (next_issue < num_stages) {
        issue_stage(next_issue, wr_buf);
        wr_buf = (wr_buf + 1 == kStages) ? 0 : (wr_buf + 1);
      }

      if (scales_cursor.advance(stage * kBK, group_size)) {
        const int32_t g = scales_cursor.index;
        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(B_scales) +
                               static_cast<int64_t>(g) * N * s_elem_bytes;
        pf_load_marlin_scales_warp<kWordsPerWarp>(s_row, scale_dtype, tn_marlin, group_id, word_off, sc_reg);
      }

      #pragma unroll
      for (int32_t kt = 0; kt < 2; ++kt) {
        uint32_t wv[kWordsPerWarp];
        #pragma unroll
        for (int jj = 0; jj < kWordsPerWarp; ++jj) {
          wv[jj] = sB[cur][which_nt][kt][lane * 4 + word_off + jj];
        }
        uint32_t fb[kNBlks][2];
        #pragma unroll
        for (int jj = 0; jj < kWordsPerWarp; ++jj) {
          fb[2 * jj][0]     = pf_f16x2_to_bf16x2_u32(pf_dequant_u4x2_to_f16x2(wv[jj], sc_reg[2 * jj]));
          fb[2 * jj][1]     = pf_f16x2_to_bf16x2_u32(pf_dequant_u4x2_to_f16x2(wv[jj] >> 4, sc_reg[2 * jj]));
          fb[2 * jj + 1][0] = pf_f16x2_to_bf16x2_u32(pf_dequant_u4x2_to_f16x2(wv[jj] >> 8, sc_reg[2 * jj + 1]));
          fb[2 * jj + 1][1] = pf_f16x2_to_bf16x2_u32(pf_dequant_u4x2_to_f16x2(wv[jj] >> 12, sc_reg[2 * jj + 1]));
        }
        if constexpr (kMTiles <= 4) {
          uint32_t frag_a[kMTiles][4];
          #pragma unroll
          for (int mr = 0; mr < kMTiles; ++mr) {
            const int32_t r_ld = wm * kWM + mr * 16 + (lane & 15);
            const int32_t c8_ld = kt * 2 + (lane >> 4);
            const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
            pf_ldmatrix_x4(frag_a[mr], &sA[cur][r_ld][sc8_ld << 3]);
          }
          #pragma unroll
          for (int nb = 0; nb < kNBlks; ++nb) {
            #pragma unroll
            for (int mr = 0; mr < kMTiles; ++mr) {
              pf_mma_m16n8k16_bf16_f32(acc[mr][nb], frag_a[mr], fb[nb]);
            }
          }
        } else {
          #pragma unroll
          for (int mh = 0; mh < kMTiles; mh += 4) {
            uint32_t fa[4][4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
              const int32_t r_ld = wm * kWM + (mh + m) * 16 + (lane & 15);
              const int32_t c8_ld = kt * 2 + (lane >> 4);
              const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
              pf_ldmatrix_x4(fa[m], &sA[cur][r_ld][sc8_ld << 3]);
            }
            #pragma unroll
            for (int nb = 0; nb < kNBlks; ++nb) {
              #pragma unroll
              for (int m = 0; m < 4; ++m) {
                pf_mma_m16n8k16_bf16_f32(acc[mh + m][nb], fa[m], fb[nb]);
              }
            }
          }
        }
      }

      cur = (cur + 1 == kStages) ? 0 : (cur + 1);
    }

    __nv_bfloat16* C_bf16 = reinterpret_cast<__nv_bfloat16*>(C_ptr);
    #pragma unroll
    for (int mr = 0; mr < kMTiles; ++mr) {
      const int32_t gm0 = m_base + wm * kWM + mr * 16 + group_id;
      const int32_t gm1 = gm0 + 8;
      #pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const int32_t gn0 = tn_marlin * 64 + word_off * 16 + nb * 8 + 2 * t;
        float b0 = 0.0f, b1 = 0.0f;
        if (bias != nullptr) {
          float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + gn0));
          b0 = bf.x; b1 = bf.y;
        }
        if (gm0 < M) {
          *reinterpret_cast<__nv_bfloat162*>(C_bf16 + static_cast<int64_t>(gm0) * N + gn0) =
              __floats2bfloat162_rn(acc[mr][nb][0] + b0, acc[mr][nb][1] + b1);
        }
        if (gm1 < M) {
          *reinterpret_cast<__nv_bfloat162*>(C_bf16 + static_cast<int64_t>(gm1) * N + gn0) =
              __floats2bfloat162_rn(acc[mr][nb][2] + b0, acc[mr][nb][3] + b1);
        }
      }
    }
  }
}

// Fixed geometry HC-4 projection. Stage a full quantization group at
// once to amortize synchronization along the long, serial MMA chain.
template <bool kW4, int kBM, int kPipe, int kThreads = 128>
__global__ void hc_down_grouped_kernel(const uint16_t* __restrict__ a, const void* __restrict__ weights,
                                       const __half* __restrict__ scales,
                                       const __nv_bfloat16* __restrict__ bias, __half* __restrict__ out,
                                       int M, float factor) {
  constexpr int K = 8192, N = 256, kBK = 128;
  // Narrow CTAs keep all SMs busy for a few dozen rows. With more
  // tokens, widen N on W8 to reduce reads of the normalized stream.
  static_assert(!kW4 || kThreads == 128);
  constexpr int BN = kW4 ? 64 : kThreads / 4;
  constexpr int kUnroll = kBM == 16 ? 8 : (kPipe == 3 ? 4 : 2);
  constexpr int kRows = kBM / 16, kBlks = kW4 ? 2 : 1, kSteps = K / kBK;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r = lane >> 2, c = lane & 3;
  const int m0 = blockIdx.x / (N / BN) * kBM;
  const int n0 = blockIdx.x % (N / BN) * BN;
  __shared__ __align__(16) uint16_t sa[kPipe][kBK / 32][kBM][32];
  __shared__ __align__(16) uint32_t sb[kPipe][kBK / 16][kW4 ? 128 : BN * 4];
  // G128 scales are contiguous along K. Load the whole column slab
  // with the first async group. G64 scales run along N and can ride
  // with their two corresponding Marlin half-tiles at each stage.
  __shared__ __align__(16) __half table[kW4 ? kPipe * 2 * BN : kSteps * BN];
  if constexpr (!kW4) {
    for (int i = tid; i < kSteps * BN / 8; i += kThreads)
      pf_cp_async_cg_16(table + i * 8, scales + n0 * kSteps + i * 8, 16);
  }
  // Each stage covers eight MMA operations in the same order as the
  // general GEMM. Duplicate the final valid row into unused lanes.
  auto issue = [&](int tile, int buf) {
#pragma unroll
    for (int i = tid; i < kBM * kBK / 8; i += kThreads) {
      const int row = i / (kBK / 8), s = (i / 4) % (kBK / 32);
      const int sc = pf_swz_c8_bk32(row, i % 4);
      const int gm = m0 + row;
      pf_cp_async_cg_16(&sa[buf][s][row][sc * 8],
                        a + min(gm, M - 1) * K + tile * kBK + (i % (kBK / 8)) * 8, 16);
    }
#pragma unroll
    for (int i = tid; i < kBK * BN / (kW4 ? 32 : 16); i += kThreads) {
      if constexpr (kW4) {
        const int row = tile * (kBK / 16) + i / 32;
        pf_cp_async_cg_16(&sb[buf][i / 32][(i % 32) * 4],
                          static_cast<const uint32_t*>(weights) + row * N * 2 + n0 * 2 + (i % 32) * 4,
                          16);
      } else {
        const int row = i / (kBK / 16), col = i % (kBK / 16);
        pf_cp_async_cg_16(&sb[buf][col][row * 4],
                          static_cast<const int8_t*>(weights) + (n0 + row) * K + tile * kBK + col * 16,
                          16);
      }
    }
    if constexpr (kW4) {
      if (tid < 16) {
        const int src = (tile * 2 + tid / 8) * N + n0 + (tid % 8) * 8;
        pf_cp_async_cg_16(table + buf * 2 * BN + tid * 8, scales + src, 16);
      }
    }
    pf_cp_async_commit();
  };
  // Two G64 Marlin scale rows, or one row of G128 INT8 scales.
  constexpr int kScaleRows = kW4 ? 2 : 1;
  auto load_scales = [&](int tile, __half2(&sc)[kScaleRows][kBlks]) {
#pragma unroll
    for (int g = 0; g < kScaleRows; ++g) {
      if constexpr (kW4) {
        const auto packed = *reinterpret_cast<const __half2*>(
            table + ((tile % kPipe) * 2 + g) * BN + r * 8 + 2 * warp);
        sc[g][0] = __half2half2(packed.x);
        sc[g][1] = __half2half2(packed.y);
      } else {
        sc[g][0] = __half2half2(table[(warp * 8 + r) * kSteps + tile]);
      }
    }
  };
#pragma unroll
  for (int i = 0; i < kPipe - 1; i++) issue(i, i);
  uint32_t acc[kRows][kBlks][2] = {};
  // The block barrier also protects the previous tile before its
  // buffer is reused. Drain outstanding async groups at the tail.
#pragma unroll kUnroll
  for (int tile = 0; tile < kSteps; ++tile) {
    const int buf = tile % kPipe;
    if (tile + kPipe - 2 < kSteps)
      pf_cp_async_wait<kPipe - 2>();
    else
      pf_cp_async_wait<0>();
    __syncthreads();
    if (tile + kPipe - 1 < kSteps) issue(tile + kPipe - 1, (tile + kPipe - 1) % kPipe);
    __half2 sc[kScaleRows][kBlks];
    load_scales(tile, sc);
#pragma unroll
    for (int kt = 0; kt < kBK / 16; ++kt) {
      uint32_t fb[kBlks][2];
      if constexpr (kW4) {
        uint32_t w = sb[buf][kt][lane * 4 + warp];
#pragma unroll
        for (int j = 0; j < kBlks; ++j) {
          const __half2 b0 = pf_dequant_u4x2_to_f16x2(w >> (8 * j), sc[kt / 4][j]);
          const __half2 b1 = pf_dequant_u4x2_to_f16x2(w >> (8 * j + 4), sc[kt / 4][j]);
          fb[j][0] = *reinterpret_cast<const uint32_t*>(&b0);
          fb[j][1] = *reinterpret_cast<const uint32_t*>(&b1);
        }
      } else {
        const uint16_t* b = reinterpret_cast<const uint16_t*>(&sb[buf][kt][(warp * 8 + r) * 4]) + c;
        pf_dequant_i8x4_to_f16x2_pair(b[0], b[4], sc[0][0], fb[0][0], fb[0][1]);
      }
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        const int row = i * 16 + (lane & 15);
        const int sc8 = pf_swz_c8_bk32(row, 2 * (kt % 2) + (lane >> 4));
        uint32_t fa[4];
        pf_ldmatrix_x4(fa, &sa[buf][kt / 2][row][sc8 * 8]);
#pragma unroll
        for (int j = 0; j < kBlks; ++j) pf_mma_m16n8k16_f16_f16(acc[i][j], fa, fb[j]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < kBlks; ++j) {
    const int n = n0 + (warp * kBlks + j) * 8 + 2 * c;
    const float2 b =
        bias ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + n)) : make_float2(0, 0);
#pragma unroll
    for (int i = 0; i < kRows * 2; ++i) {
      const int m = m0 + r + i * 8;
      if (m < M) {
        const auto v = __half22float2(*reinterpret_cast<const __half2*>(&acc[i / 2][j][i % 2]));
        *reinterpret_cast<__half2*>(out + m * N + n) =
            __floats2half2_rn(silu_f32((v.x + b.x) * factor), silu_f32((v.y + b.y) * factor));
      }
    }
  }
}

// ===========================================================================
// 3. Fallback Dequantization Kernels (for FP8-E4M3 / odd non-multiple-of-32 shapes)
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

template <bool kOutFp16>
__global__ void dequant_marlin_w4_64x64_kernel(
    const uint32_t* __restrict__ B_qweight,
    const void* __restrict__ B_scales,
    DType scale_dtype,
    void* __restrict__ out,
    int32_t n_start,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  const int32_t tn_local = blockIdx.x;
  const int32_t tn = (n_start >> 6) + tn_local;
  const int32_t tk0 = blockIdx.y * 4;
  const int32_t num_k_tiles = K >> 4;
  const int32_t kt_cnt = min(4, num_k_tiles - tk0);

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = lane >> 2;
  const int32_t t = lane & 3;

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
  const int32_t vec8_cols = kt_cnt * 2;
  const int32_t total_vec8 = 64 * vec8_cols;

  for (int32_t idx = threadIdx.x; idx < total_vec8; idx += blockDim.x) {
    const int32_t r = idx / vec8_cols;
    const int32_t c8 = (idx % vec8_cols) << 3;
    *reinterpret_cast<uint4*>(dst + static_cast<int64_t>(n_local0 + r) * K + k_global0 + c8) =
        *reinterpret_cast<const uint4*>(&sW[r][c8]);
  }
}

// ===========================================================================
// 4. 1-Pass Register-Cached Power-of-2 Row-Scaled BF16 -> FP16 Activation Prep
//    Reads A_bf16 ONCE from HBM (2x fewer reads vs 2-pass!) for K <= 8192!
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

  if ((K & 7) == 0 && K <= 8192) {
    const int32_t vec8 = K >> 3;
    const uint4* av = reinterpret_cast<const uint4*>(a_row);
    uint4* ov = reinterpret_cast<uint4*>(out_row);
    uint4 cached[4];
    float lmax = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int32_t i = threadIdx.x + it * 256;
      if (i < vec8) {
        uint4 v = av[i];
        cached[it] = v;
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 f = __bfloat1622float2(b2[p]);
          lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
      }
    }
    const float rmax = block_reduce_max<256>(lmax);
    float scale = 1.0f;
    float inv_scale = 1.0f;
    if (rmax > 1e-12f && isfinite(rmax)) {
      const int exp2 = ilogbf(rmax) - 1;
      scale = ldexpf(1.0f, exp2);
      inv_scale = ldexpf(1.0f, -exp2);
    }
    if (threadIdx.x == 0) row_scales[m] = scale;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int32_t i = threadIdx.x + it * 256;
      if (i < vec8) {
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&cached[it]);
        uint4 o;
        __half2* h2 = reinterpret_cast<__half2*>(&o);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 f = __bfloat1622float2(b2[p]);
          h2[p] = __floats2half2_rn(f.x * inv_scale, f.y * inv_scale);
        }
        ov[i] = o;
      }
    }
    return;
  }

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
// 5. Fused Prefill HC-4 Kernels (ZERO W_down/W_up HBM dequant, ZERO SiLU launch,
//    100% 128B cache-line coalesced h_norm_f16 reads & blk_out writes!)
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

  // hc_pre_mix_prefill_fast checks H=2048 and four streams at entry.
  // Keep each lane's two BF16 vectors across the RMS reduction so that the
  // fused normalization/inject pass reads the residual stream just once.
  constexpr int kVectorsPerLane = 2048 / (128 * 8);
  uint4 residual[kVectorsPerLane];
  const uint4* xv = reinterpret_cast<const uint4*>(x_row + s * H);
  float sum_sq = 0.0f;
  #pragma unroll
  for (int j = 0; j < kVectorsPerLane; ++j) {
    residual[j] = xv[stid + j * 128];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&residual[j]);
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
  #pragma unroll
  for (int j = 0; j < kVectorsPerLane; ++j) {
    const int32_t i = stid + j * 128;
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&residual[j]);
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
    constexpr int32_t vec_all = (4 * 2048) >> 3;
    const uint4* h_sv = reinterpret_cast<const uint4*>(s_hn);
    const uint4* w_sv = reinterpret_cast<const uint4*>(inj_weight + static_cast<int64_t>(s) * hc_dim);
    float dot = 0.0f;
    #pragma unroll 2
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

// Register-Fused W8A16 (INT8) HC-4 Up + Sigmoid(up)*h_norm + FP32 Stream Mean!
//   - ZERO HBM W_up dequantization, 3-stage cp.async + ldmatrix.x4 + 1x4 warps (4x M-reuse!)
//   - Stages up[kBM][64] in aliased SMEM so h_norm_f16 (33.5 MB) is read via 100% coalesced 128B uint4!
template <int kRows>
__global__ void __launch_bounds__(128, 4) hc_up_mix_reduce_w8_tc_f16_kernel(
    const __half* __restrict__ down_f16,          // [T, K] (K=256)
    const int8_t* __restrict__ W_up_i8,           // [hc_count*H, K] row-major INT8
    const void* __restrict__ W_up_scales,         // [hc_count*H, K/g] or [hc_count*H]
    DType scale_dtype,
    const __half* __restrict__ h_norm_f16,        // [T, hc_count*H] FP16
    __nv_bfloat16* __restrict__ blk_out,          // [T, H] BF16
    int32_t T,
    int32_t hc_count,
    int32_t H,
    int32_t K,
    int32_t group_size) {
  static_assert(kRows == 0 || kRows == 32 || kRows == 64);
  if constexpr (kRows != 0) {
    hc_count = 4;
    H = 2048;
    K = 256;
    group_size = 128;
    scale_dtype = DType::FP16;
  }
  constexpr int kBM = kRows ? kRows : 64;
  constexpr int kFragments = kBM / 16;
  constexpr int kUnroll = kRows ? 8 : 1;
  constexpr int kBN = 64;
  constexpr int kBK = 32;
  constexpr int kStages = 3;

  const int32_t bn = blockIdx.x;
  const int32_t bm = blockIdx.y;
  const int32_t m_base = bm * kBM;
  const int32_t n_base = bn * kBN;

  const int32_t wn = threadIdx.x >> 5;  // 0..3 -> 1x4 warp layout (each warp owns 64x16!)
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  union SmemBuf {
    struct {
      uint16_t sA[kStages][kBM][kBK];
      int8_t sB[kStages][kBN][48];
    } pipe;
    __half sUp[kBM][kBN + 8];
  };
  __shared__ __align__(16) SmemBuf smem;

  const int32_t num_stages = K / kBK;
  const int32_t hc_dim = hc_count * H;
  const bool per_ch = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_ch ? 1 : (K / group_size);

  // 128 threads x 4 uint4s = 512 uint4s = 64 rows x 64 cols!
  float mix_acc[kFragments][8];
  #pragma unroll
  for (int it = 0; it < kFragments; ++it) {
    #pragma unroll
    for (int p = 0; p < 8; ++p) mix_acc[it][p] = 0.0f;
  }

  #pragma unroll 1
  for (int32_t s = 0; s < hc_count; ++s) {
    const int32_t n_stream = s * H + n_base;
    const int8_t* w_stream = W_up_i8 + static_cast<int64_t>(n_stream) * K;

    auto issue_stage = [&](int32_t stage, int32_t buf) {
      const int32_t k0 = stage * kBK;
      #pragma unroll
      for (int iter = 0; iter < kBM / 32; ++iter) {
        const int32_t idx = threadIdx.x + iter * 128;
        const int32_t r = idx >> 2;
        const int32_t c8 = idx & 3;
        const int32_t sc8 = pf_swz_c8_bk32(r, c8);
        const int32_t gm = m_base + r;
        const bool valid_a = (gm < T);
        const void* a_ptr = valid_a ? static_cast<const void*>(down_f16 + static_cast<int64_t>(gm) * K + k0 + (c8 << 3))
                                    : static_cast<const void*>(down_f16);
        pf_cp_async_cg_16(&smem.pipe.sA[buf][r][sc8 << 3], a_ptr, valid_a ? 16 : 0);
      }
      {
        const int32_t r = threadIdx.x >> 1;
        const int32_t c16 = (threadIdx.x & 1) << 4;
        pf_cp_async_cg_16(&smem.pipe.sB[buf][r][c16], w_stream + static_cast<int64_t>(r) * K + k0 + c16, 16);
      }
      pf_cp_async_commit();
    };

    uint32_t up_acc[kFragments][2][2];
    #pragma unroll
    for (int mr = 0; mr < kFragments; ++mr) {
      up_acc[mr][0][0] = 0u; up_acc[mr][0][1] = 0u;
      up_acc[mr][1][0] = 0u; up_acc[mr][1][1] = 0u;
    }

    __half2 s_reg[2];
    PrefillScaleCursor scales_cursor;
    if (per_ch) {
      s_reg[0] = __half2half2(pf_load_scale_f16(W_up_scales, n_stream + wn * 16 + group_id, scale_dtype));
      s_reg[1] = __half2half2(pf_load_scale_f16(W_up_scales, n_stream + wn * 16 + 8 + group_id, scale_dtype));
    }

    const int32_t preload = min(kStages - 1, num_stages);
    for (int32_t st = 0; st < preload; ++st) issue_stage(st, st);
    int32_t cur = 0;
    int32_t wr_buf = preload % kStages;

    #pragma unroll kUnroll
    for (int32_t stage = 0; stage < num_stages; ++stage) {
      if (stage + 1 < num_stages) {
        pf_cp_async_wait<kStages - 2>();
      } else {
        pf_cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t next_issue = stage + (kStages - 1);
      if (next_issue < num_stages) {
        issue_stage(next_issue, wr_buf);
        wr_buf = (wr_buf + 1 == kStages) ? 0 : (wr_buf + 1);
      }

      if (!per_ch) {
        if (scales_cursor.advance(stage * kBK, group_size)) {
          const int32_t g = scales_cursor.index;
          s_reg[0] = __half2half2(pf_load_scale_f16(
              W_up_scales, static_cast<int64_t>(n_stream + wn * 16 + group_id) * num_groups + g, scale_dtype));
          s_reg[1] = __half2half2(pf_load_scale_f16(
              W_up_scales, static_cast<int64_t>(n_stream + wn * 16 + 8 + group_id) * num_groups + g, scale_dtype));
        }
      }

      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int32_t k_off = kt * 16;
        const int32_t b_row0 = wn * 16 + group_id;
        const int32_t b_row1 = b_row0 + 8;
        const uint32_t b_lo0 = *reinterpret_cast<const uint16_t*>(&smem.pipe.sB[cur][b_row0][k_off + 2 * t]);
        const uint32_t b_hi0 = *reinterpret_cast<const uint16_t*>(&smem.pipe.sB[cur][b_row0][k_off + 2 * t + 8]);
        const uint32_t b_lo1 = *reinterpret_cast<const uint16_t*>(&smem.pipe.sB[cur][b_row1][k_off + 2 * t]);
        const uint32_t b_hi1 = *reinterpret_cast<const uint16_t*>(&smem.pipe.sB[cur][b_row1][k_off + 2 * t + 8]);
        uint32_t fb0[2], fb1[2];
        pf_dequant_i8x4_to_f16x2_pair(b_lo0, b_hi0, s_reg[0], fb0[0], fb0[1]);
        pf_dequant_i8x4_to_f16x2_pair(b_lo1, b_hi1, s_reg[1], fb1[0], fb1[1]);
        #pragma unroll
        for (int mh = 0; mh < kFragments; mh += 2) {
          uint32_t fa[2][4];
          #pragma unroll
          for (int m = 0; m < 2; ++m) {
            const int32_t r_ld = (mh + m) * 16 + (lane & 15);
            const int32_t c8_ld = kt * 2 + (lane >> 4);
            const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
            pf_ldmatrix_x4(fa[m], &smem.pipe.sA[cur][r_ld][sc8_ld << 3]);
          }
          pf_mma_m16n8k16_f16_f16(up_acc[mh + 0][0], fa[0], fb0);
          pf_mma_m16n8k16_f16_f16(up_acc[mh + 1][0], fa[1], fb0);
          pf_mma_m16n8k16_f16_f16(up_acc[mh + 0][1], fa[0], fb1);
          pf_mma_m16n8k16_f16_f16(up_acc[mh + 1][1], fa[1], fb1);
        }
      }
      cur = (cur + 1 == kStages) ? 0 : (cur + 1);
    }
    __syncthreads();

    // Stage up_acc[64][64] into aliased SMEM, then read h_norm_f16 via 100% coalesced 128B uint4!
    #pragma unroll
    for (int mr = 0; mr < kFragments; ++mr) {
      const int32_t r0 = mr * 16 + group_id;
      const int32_t r1 = r0 + 8;
      #pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int32_t c0 = wn * 16 + nb * 8 + 2 * t;
        *reinterpret_cast<uint32_t*>(&smem.sUp[r0][c0]) = up_acc[mr][nb][0];
        *reinterpret_cast<uint32_t*>(&smem.sUp[r1][c0]) = up_acc[mr][nb][1];
      }
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < kFragments; ++it) {
      const int32_t idx8 = threadIdx.x + it * 128;
      const int32_t r = idx8 >> 3;
      const int32_t c8 = (idx8 & 7) << 3;
      const int32_t gm = m_base + r;
      if (gm < T) {
        const uint4 hv = __ldg(reinterpret_cast<const uint4*>(
            h_norm_f16 + static_cast<int64_t>(gm) * hc_dim + n_stream + c8));
        const uint4 uv = *reinterpret_cast<const uint4*>(&smem.sUp[r][c8]);
        const __half2* h2 = reinterpret_cast<const __half2*>(&hv);
        const __half2* u2 = reinterpret_cast<const __half2*>(&uv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 hf = __half22float2(h2[p]);
          const float2 uf = __half22float2(u2[p]);
          mix_acc[it][2 * p]     += sigmoid_f32(uf.x) * hf.x;
          mix_acc[it][2 * p + 1] += sigmoid_f32(uf.y) * hf.y;
        }
      }
    }
    __syncthreads();
  }

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  #pragma unroll
  for (int it = 0; it < kFragments; ++it) {
    const int32_t idx8 = threadIdx.x + it * 128;
    const int32_t r = idx8 >> 3;
    const int32_t c8 = (idx8 & 7) << 3;
    const int32_t gm = m_base + r;
    if (gm < T) {
      uint4 ov;
      __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&ov);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        b2[p] = __floats2bfloat162_rn(mix_acc[it][2 * p] * inv_hc, mix_acc[it][2 * p + 1] * inv_hc);
      }
      *reinterpret_cast<uint4*>(blk_out + static_cast<int64_t>(gm) * H + n_base + c8) = ov;
    }
  }
}

// Register-Fused Marlin W4A16 HC-4 Up + Sigmoid(up)*h_norm + FP32 Stream Mean!
template <int kRows>
__global__ void __launch_bounds__(128, 4) hc_up_mix_reduce_w4_tc_f16_kernel(
    const __half* __restrict__ down_f16,          // [T, K] (K=256)
    const uint32_t* __restrict__ W_up_qw,         // [K/16, (hc_count*H)*2]
    const void* __restrict__ W_up_scales,         // [K/g, hc_count*H]
    DType scale_dtype,
    const __half* __restrict__ h_norm_f16,        // [T, hc_count*H] FP16
    __nv_bfloat16* __restrict__ blk_out,          // [T, H] BF16
    int32_t T,
    int32_t hc_count,
    int32_t H,
    int32_t K,
    int32_t group_size) {
  static_assert(kRows == 0 || kRows == 32 || kRows == 64);
  if constexpr (kRows != 0) {
    hc_count = 4;
    H = 2048;
    K = 256;
    group_size = 64;
    scale_dtype = DType::FP16;
  }
  constexpr int kBM = kRows ? kRows : 64;
  constexpr int kFragments = kBM / 16;
  constexpr int kUnroll = kRows ? 8 : 1;
  constexpr int kBN = 64;
  constexpr int kBK = 32;
  constexpr int kStages = 3;

  const int32_t bn = blockIdx.x;
  const int32_t bm = blockIdx.y;
  const int32_t m_base = bm * kBM;
  const int32_t n_base = bn * kBN;

  const int32_t wn = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  union SmemBuf {
    struct {
      uint16_t sA[kStages][kBM][kBK];
      uint32_t sB[kStages][2][128];
    } pipe;
    __half sUp[kBM][kBN + 8];
  };
  __shared__ __align__(16) SmemBuf smem;

  const int32_t num_stages = K / kBK;
  const int32_t hc_dim = hc_count * H;
  const int32_t h_tiles = H >> 6;
  const int32_t q_row_stride = hc_dim * 2;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  float mix_acc[kFragments][8];
  #pragma unroll
  for (int it = 0; it < kFragments; ++it) {
    #pragma unroll
    for (int p = 0; p < 8; ++p) mix_acc[it][p] = 0.0f;
  }

  #pragma unroll 1
  for (int32_t s = 0; s < hc_count; ++s) {
    const int32_t tn_s = s * h_tiles + bn;
    const int32_t n_stream = s * H + n_base;

    auto issue_stage = [&](int32_t stage, int32_t buf) {
      const int32_t k0 = stage * kBK;
      #pragma unroll
      for (int iter = 0; iter < kBM / 32; ++iter) {
        const int32_t idx = threadIdx.x + iter * 128;
        const int32_t r = idx >> 2;
        const int32_t c8 = idx & 3;
        const int32_t sc8 = pf_swz_c8_bk32(r, c8);
        const int32_t gm = m_base + r;
        const bool valid_a = (gm < T);
        const void* a_ptr = valid_a ? static_cast<const void*>(down_f16 + static_cast<int64_t>(gm) * K + k0 + (c8 << 3))
                                    : static_cast<const void*>(down_f16);
        pf_cp_async_cg_16(&smem.pipe.sA[buf][r][sc8 << 3], a_ptr, valid_a ? 16 : 0);
      }
      if (threadIdx.x < 64) {
        const int32_t kt = threadIdx.x >> 5;
        const int32_t blane = threadIdx.x & 31;
        const int32_t tk = stage * 2 + kt;
        pf_cp_async_cg_16(&smem.pipe.sB[buf][kt][blane * 4],
                          W_up_qw + static_cast<int64_t>(tk) * q_row_stride + tn_s * 128 + blane * 4, 16);
      }
      pf_cp_async_commit();
    };

    uint32_t up_acc[kFragments][2][2];
    #pragma unroll
    for (int mr = 0; mr < kFragments; ++mr) {
      up_acc[mr][0][0] = 0u; up_acc[mr][0][1] = 0u;
      up_acc[mr][1][0] = 0u; up_acc[mr][1][1] = 0u;
    }

    PrefillScaleCursor scales_cursor;
    __half2 sc_reg[2];

    const int32_t preload = min(kStages - 1, num_stages);
    for (int32_t st = 0; st < preload; ++st) issue_stage(st, st);
    int32_t cur = 0;
    int32_t wr_buf = preload % kStages;

    #pragma unroll kUnroll
    for (int32_t stage = 0; stage < num_stages; ++stage) {
      if (stage + 1 < num_stages) {
        pf_cp_async_wait<kStages - 2>();
      } else {
        pf_cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t next_issue = stage + (kStages - 1);
      if (next_issue < num_stages) {
        issue_stage(next_issue, wr_buf);
        wr_buf = (wr_buf + 1 == kStages) ? 0 : (wr_buf + 1);
      }

      if (scales_cursor.advance(stage * kBK, group_size)) {
        const int32_t g = scales_cursor.index;
        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(W_up_scales) +
                               static_cast<int64_t>(g) * hc_dim * s_elem_bytes;
        pf_load_marlin_scales_warp<1>(s_row, scale_dtype, tn_s, group_id, wn, sc_reg);
      }

      #pragma unroll
      for (int32_t kt = 0; kt < 2; ++kt) {
        uint32_t frag_a[kFragments][4];
        #pragma unroll
        for (int mr = 0; mr < kFragments; ++mr) {
          const int32_t r_ld = mr * 16 + (lane & 15);
          const int32_t c8_ld = kt * 2 + (lane >> 4);
          const int32_t sc8_ld = pf_swz_c8_bk32(r_ld, c8_ld);
          pf_ldmatrix_x4(frag_a[mr], &smem.pipe.sA[cur][r_ld][sc8_ld << 3]);
        }

        const uint32_t w = smem.pipe.sB[cur][kt][lane * 4 + wn];
        __half2 h00 = pf_dequant_u4x2_to_f16x2(w, sc_reg[0]);
        __half2 h01 = pf_dequant_u4x2_to_f16x2(w >> 4, sc_reg[0]);
        __half2 h10 = pf_dequant_u4x2_to_f16x2(w >> 8, sc_reg[1]);
        __half2 h11 = pf_dequant_u4x2_to_f16x2(w >> 12, sc_reg[1]);
        uint32_t fb0[2] = {*reinterpret_cast<uint32_t*>(&h00), *reinterpret_cast<uint32_t*>(&h01)};
        uint32_t fb1[2] = {*reinterpret_cast<uint32_t*>(&h10), *reinterpret_cast<uint32_t*>(&h11)};
        #pragma unroll
        for (int mr = 0; mr < kFragments; ++mr) {
          pf_mma_m16n8k16_f16_f16(up_acc[mr][0], frag_a[mr], fb0);
          pf_mma_m16n8k16_f16_f16(up_acc[mr][1], frag_a[mr], fb1);
        }
      }
      cur = (cur + 1 == kStages) ? 0 : (cur + 1);
    }
    __syncthreads();

    #pragma unroll
    for (int mr = 0; mr < kFragments; ++mr) {
      const int32_t r0 = mr * 16 + group_id;
      const int32_t r1 = r0 + 8;
      #pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int32_t c0 = wn * 16 + nb * 8 + 2 * t;
        *reinterpret_cast<uint32_t*>(&smem.sUp[r0][c0]) = up_acc[mr][nb][0];
        *reinterpret_cast<uint32_t*>(&smem.sUp[r1][c0]) = up_acc[mr][nb][1];
      }
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < kFragments; ++it) {
      const int32_t idx8 = threadIdx.x + it * 128;
      const int32_t r = idx8 >> 3;
      const int32_t c8 = (idx8 & 7) << 3;
      const int32_t gm = m_base + r;
      if (gm < T) {
        const uint4 hv = __ldg(reinterpret_cast<const uint4*>(
            h_norm_f16 + static_cast<int64_t>(gm) * hc_dim + n_stream + c8));
        const uint4 uv = *reinterpret_cast<const uint4*>(&smem.sUp[r][c8]);
        const __half2* h2 = reinterpret_cast<const __half2*>(&hv);
        const __half2* u2 = reinterpret_cast<const __half2*>(&uv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 hf = __half22float2(h2[p]);
          const float2 uf = __half22float2(u2[p]);
          mix_acc[it][2 * p]     += sigmoid_f32(uf.x) * hf.x;
          mix_acc[it][2 * p + 1] += sigmoid_f32(uf.y) * hf.y;
        }
      }
    }
    __syncthreads();
  }

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  #pragma unroll
  for (int it = 0; it < kFragments; ++it) {
    const int32_t idx8 = threadIdx.x + it * 128;
    const int32_t r = idx8 >> 3;
    const int32_t c8 = (idx8 & 7) << 3;
    const int32_t gm = m_base + r;
    if (gm < T) {
      uint4 ov;
      __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&ov);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        b2[p] = __floats2bfloat162_rn(mix_acc[it][2 * p] * inv_hc, mix_acc[it][2 * p + 1] * inv_hc);
      }
      *reinterpret_cast<uint4*>(blk_out + static_cast<int64_t>(gm) * H + n_base + c8) = ov;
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

__global__ void __launch_bounds__(128, 4) hc_up_mix_reduce_tc_f16_kernel(
    const __half* __restrict__ down_f16,
    const __half* __restrict__ W_up_f16,
    const __half* __restrict__ h_norm_f16,
    __nv_bfloat16* __restrict__ blk_out,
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

__global__ void __launch_bounds__(128, 3) hc_up_mix_reduce_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ down_bf16,
    const __nv_bfloat16* __restrict__ W_up_bf16,
    const __nv_bfloat16* __restrict__ h_norm,
    __nv_bfloat16* __restrict__ blk_out,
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
    const __nv_bfloat16* w_stream = W_up_bf16 + static_cast<int64_t>(s * H + n_base) * K;

    auto issue_stage = [&](int32_t stage, int32_t buf) {
      const int32_t k0 = stage * kBK;
      #pragma unroll
      for (int iter = 0; iter < 2; ++iter) {
        const int32_t idx = threadIdx.x + iter * 128;
        const int32_t r = idx >> 2;
        const int32_t c8 = (idx & 3) << 3;
        const int32_t gm = m_base + r;
        const bool valid_a = (gm < T);
        const void* a_ptr = valid_a ? static_cast<const void*>(down_bf16 + static_cast<int64_t>(gm) * K + k0 + c8)
                                    : static_cast<const void*>(down_bf16);
        pf_cp_async_cg_16(&sA[buf][r][c8], a_ptr, valid_a ? 16 : 0);
        pf_cp_async_cg_16(&sB[buf][r][c8], w_stream + static_cast<int64_t>(r) * K + k0 + c8, 16);
      }
      pf_cp_async_commit();
    };

    float up_acc[2][4][4];
    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        up_acc[mr][nb][0] = 0.0f; up_acc[mr][nb][1] = 0.0f;
        up_acc[mr][nb][2] = 0.0f; up_acc[mr][nb][3] = 0.0f;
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
          pf_mma_m16n8k16_bf16_f32(up_acc[0][nb], frag_a[0], frag_b);
          pf_mma_m16n8k16_bf16_f32(up_acc[1][nb], frag_a[1], frag_b);
        }
      }
      __syncthreads();
    }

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

void ensure_prefill_tc_carveout() {
  int dev = 0;
  cudaGetDevice(&dev);
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  static std::atomic<uint32_t> s_done_mask{0u};
  if (bit != 0u && (s_done_mask.load(std::memory_order_acquire) & bit) != 0u) return;
  static std::mutex s_mu;
  std::lock_guard<std::mutex> lk(s_mu);
  if (bit != 0u && (s_done_mask.load(std::memory_order_relaxed) & bit) != 0u) return;
  cudaFuncSetAttribute(prefill_w8a16_tc_gemm_kernel<128, 128, 1, 4, 2, true, false, 4, 2048>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_w8a16_tc_gemm_kernel<64, 128, 1, 4, 2, true, true, 4, 8192>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_w8a16_tc_gemm_kernel<128, 128, 1, 4, 2, true, false, 4>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_w8a16_tc_gemm_kernel<128, 64, 1, 4, 3, false, false, 3>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_w8a16_tc_gemm_kernel<64, 128, 1, 4, 2, true, false, 4>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_w8a16_tc_gemm_kernel<64, 128, 1, 4, 2, false, false, 4>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_w8a16_tc_gemm_kernel<64, 128, 1, 4, 2, true, true, 4>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_w8a16_tc_gemm_kernel<64, 64, 1, 4, 3, true, false, 4>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_w8a16_tc_gemm_kernel<64, 64, 1, 4, 3, false, false, 4>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_marlin_w4a16_tc_gemm_kernel<128, 128, 1, 4, 2, true, false, 4, false, 2048>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_marlin_w4a16_tc_gemm_kernel<64, 64, 1, 4, 2, true, true, 4, false, 8192>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_marlin_w4a16_tc_gemm_kernel<128, 128, 1, 4, 3, true, false, 3>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_marlin_w4a16_tc_gemm_kernel<128, 64, 1, 4, 3, false, false, 3>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_marlin_w4a16_tc_gemm_kernel<64, 64, 1, 4, 3, true, false, 4>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_marlin_w4a16_tc_gemm_kernel<64, 64, 1, 4, 3, false, false, 4>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(prefill_marlin_w4a16_tc_gemm_kernel<64, 64, 1, 4, 3, true, true, 4>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(hc_up_mix_reduce_w8_tc_f16_kernel<0>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(hc_up_mix_reduce_w8_tc_f16_kernel<32>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(hc_up_mix_reduce_w8_tc_f16_kernel<64>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(hc_up_mix_reduce_w4_tc_f16_kernel<0>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(hc_up_mix_reduce_w4_tc_f16_kernel<32>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(hc_up_mix_reduce_w4_tc_f16_kernel<64>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  if (bit != 0u) s_done_mask.fetch_or(bit, std::memory_order_release);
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

  cudaStream_t stream = as_stream(cuda_stream);
  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const __nv_bfloat16* A = input.as<__nv_bfloat16>();
  const __nv_bfloat16* bias = weight.bias.empty() ? nullptr : weight.bias.as<__nv_bfloat16>();
  __nv_bfloat16* C = output.as<__nv_bfloat16>();

  const bool is_w4 = (weight.scheme == QuantScheme::MarlinW4A16_G64 ||
                      weight.scheme == QuantScheme::MarlinW4A16_G128);
  const bool is_w8_i8 = (weight.scheme == QuantScheme::W8A16_PerChannel ||
                         weight.scheme == QuantScheme::W8A16_G128) &&
                        (weight.qweight.dtype != DType::FP8_E4M3);

  ensure_prefill_tc_carveout();

  // -------------------------------------------------------------------------
  // Fast Path 1: Register-Fused sm_86 W8A16 (INT8) Tensor Core Prefill GEMM!
  // ZERO HBM weight dequantization, ZERO C_fp16 round-trip!
  // -------------------------------------------------------------------------
  if (is_w8_i8) {
    const int32_t gsize = (weight.scheme == QuantScheme::W8A16_PerChannel) ? -1 : weight.group_size;
    const bool per_ch = (gsize <= 0 || gsize >= K);
    const bool k_aligned = ((K % 32) == 0) && (per_ch || ((gsize % 32) == 0 && (K % gsize) == 0));
    const bool n_even = ((N & 1) == 0);
    if (k_aligned && n_even) {
      // Skinny-N (e.g. dn_in_a / dn_in_b N=16): direct A_bf16 FP32-acc, 1 launch, ZERO workspace!
      if (N <= 32) {
        const int32_t grid_sz = ((M + 31) / 32) * ((N + 15) / 16);
        prefill_w8a16_tc_gemm_kernel<32, 16, 2, 2, 3, false, false, 4><<<grid_sz, 128, 0, stream>>>(
            A, weight.qweight.as<int8_t>(), weight.scales.data, weight.scales.dtype,
            nullptr, bias, C, M, N, K, gsize, 1.0f);
        return cuda_status(cudaGetLastError(), "prefill_w8a16_tc_gemm_skinny_f32");
      }

      // For tiny-N bandwidth-bound shapes (N<=256 with large K>=1024), skip A_bf16->A_fp16 round-trip
      const bool prefer_direct_f32 = (!use_fp16_acc) || (N <= 256 && K >= 1024);
      if (prefer_direct_f32) {
        if (M <= 96 && N == 256 && K == 2048) {
          const int grid = ((M + 15) / 16) * (N / 32);
          prefill_w8a16_tc_gemm_kernel<16, 32, 1, 4, 3, false, false, 4><<<grid, 128, 0, stream>>>(
              A, weight.qweight.as<int8_t>(), weight.scales.data, weight.scales.dtype,
              nullptr, bias, C, M, N, K, gsize, 1.0f);
          return cuda_status(cudaGetLastError(), "prefill_w8a16_tc_gemm_16x32_f32");
        }
        if (M >= 128 && N >= 512 && (N % 64) == 0) {
          const int32_t grid_sz = ((M + 127) / 128) * (N / 64);
          prefill_w8a16_tc_gemm_kernel<128, 64, 1, 4, 3, false, false, 3><<<grid_sz, 128, 0, stream>>>(
              A, weight.qweight.as<int8_t>(), weight.scales.data, weight.scales.dtype,
              nullptr, bias, C, M, N, K, gsize, 1.0f);
          return cuda_status(cudaGetLastError(), "prefill_w8a16_tc_gemm_128x64_f32");
        } else if (M >= 64 && N >= 128 && (N % 128) == 0) {
          const int32_t grid_sz = ((M + 63) / 64) * (N / 128);
          prefill_w8a16_tc_gemm_kernel<64, 128, 1, 4, 2, false, false, 4><<<grid_sz, 128, 0, stream>>>(
              A, weight.qweight.as<int8_t>(), weight.scales.data, weight.scales.dtype,
              nullptr, bias, C, M, N, K, gsize, 1.0f);
          return cuda_status(cudaGetLastError(), "prefill_w8a16_tc_gemm_64x128_f32");
        } else {
          const int32_t grid_sz = ((M + 63) / 64) * ((N + 63) / 64);
          prefill_w8a16_tc_gemm_kernel<64, 64, 1, 4, 3, false, false, 4><<<grid_sz, 128, 0, stream>>>(
              A, weight.qweight.as<int8_t>(), weight.scales.data, weight.scales.dtype,
              nullptr, bias, C, M, N, K, gsize, 1.0f);
          return cuda_status(cudaGetLastError(), "prefill_w8a16_tc_gemm_64x64_f32");
        }
      }

      // 102-TFLOPS FP16-acc path: 1-pass register-cached A_fp16 + row_scales, then 1 fused W8A16 TC GEMM!
      const size_t cap_ws = std::min<size_t>(workspace_bytes, 64ULL * 1024 * 1024);
      const size_t row_bytes = static_cast<size_t>(K) * sizeof(__half) + sizeof(float);
      if (workspace != nullptr && cap_ws >= align256(static_cast<size_t>(std::min(M, 64)) * K * sizeof(__half)) + 512ULL) {
        int32_t max_mt = M;
        if (align256(static_cast<size_t>(M) * K * sizeof(__half)) +
                align256(static_cast<size_t>(M) * sizeof(float)) > cap_ws) {
          max_mt = static_cast<int32_t>((cap_ws - 512ULL) / std::max<size_t>(1, row_bytes));
          max_mt = std::max<int32_t>(64, max_mt & ~63);
        }
        uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
        for (int32_t m0 = 0; m0 < M; m0 += max_mt) {
          const int32_t mt = std::min(max_mt, M - m0);
          const size_t a_bytes = align256(static_cast<size_t>(mt) * K * sizeof(__half));
          __half* a_fp16 = reinterpret_cast<__half*>(ws);
          float* row_scales = reinterpret_cast<float*>(ws + a_bytes);

          convert_bf16_to_fp16_rowscaled_kernel<<<mt, 256, 0, stream>>>(
              A + static_cast<int64_t>(m0) * K, a_fp16, row_scales, mt, K);
          auto st = cuda_status(cudaGetLastError(), "convert_bf16_to_fp16_rowscaled_kernel");
          if (!st) return st;

          const bool fixed = K == 2048 && gsize == 128 && !bias && weight.scales.dtype == DType::FP16;
          if (fixed && mt <= 256 && (N == 256 || N == 512 || N == 640 || N == 2048 || N == 4096)) {
            auto launch = [&]<int BM, int BN, int burst>() {
              const int grid = ((mt + BM - 1) / BM) * (N / BN);
              prefill_w8a16_tc_gemm_kernel<BM, BN, 1, 4, 3, true, false, 4, 2048, burst>
                  <<<grid, 128, 0, stream>>>(
                      a_fp16, weight.qweight.as<int8_t>(), weight.scales.data, weight.scales.dtype,
                      row_scales, bias, C + static_cast<int64_t>(m0) * N, mt, N, K, gsize, 1.0f);
            };
            if (N <= 640) {
              if (mt <= 96) launch.template operator()<16, 32, 2>();
              else launch.template operator()<32, 32, 2>();
            } else if (mt <= 32) {
              launch.template operator()<32, 32, 4>();
            } else if (mt <= 48) {
              launch.template operator()<48, 32, 4>();
            } else {
              launch.template operator()<64, 64, 2>();
            }
            st = cuda_status(cudaGetLastError(), "prefill_w8a16_g128_k2048_short");
          } else if (fixed && mt >= 128 && (N == 2048 || N == 4096)) {
            const int grid = ((mt + 127) / 128) * (N / 128);
            prefill_w8a16_tc_gemm_kernel<128, 128, 1, 4, 2, true, false, 4, 2048>
                <<<grid, 128, 0, stream>>>(
                    a_fp16, weight.qweight.as<int8_t>(), weight.scales.data, weight.scales.dtype,
                    row_scales, bias, C + static_cast<int64_t>(m0) * N, mt, N, K, gsize, 1.0f);
            st = cuda_status(cudaGetLastError(), "prefill_w8a16_g128_k2048");
          } else if (mt <= 96 && K == 2048 && (N == 512 || N == 640)) {
            const int grid = ((mt + 15) / 16) * (N / 32);
            prefill_w8a16_tc_gemm_kernel<16, 32, 1, 4, 3, true, false, 4><<<grid, 128, 0, stream>>>(
                a_fp16, weight.qweight.as<int8_t>(), weight.scales.data, weight.scales.dtype,
                row_scales, bias, C + static_cast<int64_t>(m0) * N, mt, N, K, gsize, 1.0f);
            st = cuda_status(cudaGetLastError(), "prefill_w8a16_tc_gemm_16x32_f16");
          } else if (mt <= 64 && K == 2048 && N == 2048) {
            const int grid = ((mt + 31) / 32) * (N / 64);
            prefill_w8a16_tc_gemm_kernel<32, 64, 1, 4, 3, true, false, 4><<<grid, 128, 0, stream>>>(
                a_fp16, weight.qweight.as<int8_t>(), weight.scales.data, weight.scales.dtype,
                row_scales, bias, C + static_cast<int64_t>(m0) * N, mt, N, K, gsize, 1.0f);
            st = cuda_status(cudaGetLastError(), "prefill_w8a16_tc_gemm_32x64_f16");
          } else if (mt >= 128 && N >= 1024 && (N % 128) == 0) {
            const int32_t grid_sz = ((mt + 127) / 128) * (N / 128);
            prefill_w8a16_tc_gemm_kernel<128, 128, 1, 4, 2, true, false, 4><<<grid_sz, 128, 0, stream>>>(
                a_fp16, weight.qweight.as<int8_t>(), weight.scales.data, weight.scales.dtype,
                row_scales, bias, C + static_cast<int64_t>(m0) * N, mt, N, K, gsize, 1.0f);
            st = cuda_status(cudaGetLastError(), "prefill_w8a16_tc_gemm_128x128_1x4_s2_f16");
          } else if (mt >= 64 && N >= 128 && (N % 128) == 0) {
            const int32_t grid_sz = ((mt + 63) / 64) * (N / 128);
            prefill_w8a16_tc_gemm_kernel<64, 128, 1, 4, 2, true, false, 4><<<grid_sz, 128, 0, stream>>>(
                a_fp16, weight.qweight.as<int8_t>(), weight.scales.data, weight.scales.dtype,
                row_scales, bias, C + static_cast<int64_t>(m0) * N, mt, N, K, gsize, 1.0f);
            st = cuda_status(cudaGetLastError(), "prefill_w8a16_tc_gemm_64x128_f16");
          } else {
            const int32_t grid_sz = ((mt + 63) / 64) * ((N + 63) / 64);
            prefill_w8a16_tc_gemm_kernel<64, 64, 1, 4, 3, true, false, 4><<<grid_sz, 128, 0, stream>>>(
                a_fp16, weight.qweight.as<int8_t>(), weight.scales.data, weight.scales.dtype,
                row_scales, bias, C + static_cast<int64_t>(m0) * N, mt, N, K, gsize, 1.0f);
            st = cuda_status(cudaGetLastError(), "prefill_w8a16_tc_gemm_64x64_f16");
          }
          if (!st) return st;
        }
        return Status::ok();
      }
    }
  }

  // -------------------------------------------------------------------------
  // Fast Path 2: Register-Fused sm_86 Marlin W4A16 Tensor Core Prefill GEMM!
  // ZERO HBM weight dequantization (saves 4x weight traffic!), ZERO C_fp16!
  // -------------------------------------------------------------------------
  if (is_w4) {
    const int32_t gsize = (weight.group_size > 0)
                              ? weight.group_size
                              : ((weight.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
    if ((K % 32) == 0 && (N % 64) == 0 && (K % gsize) == 0) {
      if (!use_fp16_acc) {
        if (M >= 128 && N >= 512 && (N % 64) == 0) {
          const int32_t grid_sz = ((M + 127) / 128) * (N / 64);
          prefill_marlin_w4a16_tc_gemm_kernel<128, 64, 1, 4, 3, false, false, 3><<<grid_sz, 128, 0, stream>>>(
              A, weight.qweight.as<uint32_t>(), weight.scales.data, weight.scales.dtype,
              nullptr, bias, C, M, N, K, gsize, 1.0f);
          return cuda_status(cudaGetLastError(), "prefill_marlin_w4a16_tc_gemm_128x64_f32");
        } else {
          const int32_t grid_sz = ((M + 63) / 64) * (N / 64);
          prefill_marlin_w4a16_tc_gemm_kernel<64, 64, 1, 4, 3, false, false, 4><<<grid_sz, 128, 0, stream>>>(
              A, weight.qweight.as<uint32_t>(), weight.scales.data, weight.scales.dtype,
              nullptr, bias, C, M, N, K, gsize, 1.0f);
          return cuda_status(cudaGetLastError(), "prefill_marlin_w4a16_tc_gemm_64x64_f32");
        }
      }

      if (M > 16 && M < 64 && K == 2048 && gsize == 64 && weight.scales.dtype == DType::FP16) {
        auto launch = [&]<int BM, int fixed_k>() {
          const int grid = ((M + BM - 1) / BM) * (N / 64);
          prefill_marlin_w4a16_tc_gemm_kernel<BM, 64, 1, 4, 3, true, false, 4, true, fixed_k>
              <<<grid, 128, 0, stream>>>(A, weight.qweight.as<uint32_t>(), weight.scales.data,
                                         weight.scales.dtype, nullptr, bias, C, M, N, K, gsize, 1.0f);
        };
        if (bias) launch.template operator()<16, 0>();
        else if (M > 48 && N >= 2048) launch.template operator()<32, 2048>();
        else launch.template operator()<16, 2048>();
        return cuda_status(cudaGetLastError(), "prefill_marlin_w4a16_tc_gemm_direct");
      }

      const size_t cap_ws = std::min<size_t>(workspace_bytes, 64ULL * 1024 * 1024);
      const size_t row_bytes = static_cast<size_t>(K) * sizeof(__half) + sizeof(float);
      if (workspace != nullptr && cap_ws >= align256(static_cast<size_t>(std::min(M, 64)) * K * sizeof(__half)) + 512ULL) {
        int32_t max_mt = M;
        if (align256(static_cast<size_t>(M) * K * sizeof(__half)) +
                align256(static_cast<size_t>(M) * sizeof(float)) > cap_ws) {
          max_mt = static_cast<int32_t>((cap_ws - 512ULL) / std::max<size_t>(1, row_bytes));
          max_mt = std::max<int32_t>(64, max_mt & ~63);
        }
        uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
        for (int32_t m0 = 0; m0 < M; m0 += max_mt) {
          const int32_t mt = std::min(max_mt, M - m0);
          const size_t a_bytes = align256(static_cast<size_t>(mt) * K * sizeof(__half));
          __half* a_fp16 = reinterpret_cast<__half*>(ws);
          float* row_scales = reinterpret_cast<float*>(ws + a_bytes);

          convert_bf16_to_fp16_rowscaled_kernel<<<mt, 256, 0, stream>>>(
              A + static_cast<int64_t>(m0) * K, a_fp16, row_scales, mt, K);
          auto st = cuda_status(cudaGetLastError(), "convert_bf16_to_fp16_rowscaled_kernel");
          if (!st) return st;

          if (mt <= 256 && K == 2048 && gsize == 64 && !bias && weight.scales.dtype == DType::FP16 &&
              (N == 256 || N == 512 || N == 640 || N == 2048 || N == 4096)) {
            auto launch = [&]<int BM>() {
              const int grid = ((mt + BM - 1) / BM) * (N / 64);
              prefill_marlin_w4a16_tc_gemm_kernel<BM, 64, 1, 4, 3, true, false, 4, false, 2048>
                  <<<grid, 128, 0, stream>>>(
                      a_fp16, weight.qweight.as<uint32_t>(), weight.scales.data, weight.scales.dtype,
                      row_scales, bias, C + static_cast<int64_t>(m0) * N, mt, N, K, gsize, 1.0f);
            };
            if (N <= 640) launch.template operator()<16>();
            else if (mt <= 96 || (N == 2048 && mt <= 192)) launch.template operator()<32>();
            else launch.template operator()<64>();
            st = cuda_status(cudaGetLastError(), "prefill_marlin_w4a16_g64_k2048_short");
          } else if (mt >= 128 && K == 2048 && gsize == 64 && (N == 2048 || N == 4096) &&
              !bias && weight.scales.dtype == DType::FP16) {
            const int grid = ((mt + 127) / 128) * (N / 128);
            prefill_marlin_w4a16_tc_gemm_kernel<128, 128, 1, 4, 2, true, false, 4, false, 2048>
                <<<grid, 128, 0, stream>>>(
                    a_fp16, weight.qweight.as<uint32_t>(), weight.scales.data, weight.scales.dtype,
                    row_scales, bias, C + static_cast<int64_t>(m0) * N, mt, N, K, gsize, 1.0f);
            st = cuda_status(cudaGetLastError(), "prefill_marlin_g64_k2048");
          } else if (mt >= 128 && N >= 1024 && (N % 128) == 0) {
            const int32_t grid_sz = ((mt + 127) / 128) * (N / 128);
            prefill_marlin_w4a16_tc_gemm_kernel<128, 128, 1, 4, 3, true, false, 3><<<grid_sz, 128, 0, stream>>>(
                a_fp16, weight.qweight.as<uint32_t>(), weight.scales.data, weight.scales.dtype,
                row_scales, bias, C + static_cast<int64_t>(m0) * N, mt, N, K, gsize, 1.0f);
            st = cuda_status(cudaGetLastError(), "prefill_marlin_w4a16_tc_gemm_128x128_1x4_f16");
          } else {
            const int32_t grid_sz = ((mt + 63) / 64) * (N / 64);
            prefill_marlin_w4a16_tc_gemm_kernel<64, 64, 1, 4, 3, true, false, 4><<<grid_sz, 128, 0, stream>>>(
                a_fp16, weight.qweight.as<uint32_t>(), weight.scales.data, weight.scales.dtype,
                row_scales, bias, C + static_cast<int64_t>(m0) * N, mt, N, K, gsize, 1.0f);
            st = cuda_status(cudaGetLastError(), "prefill_marlin_w4a16_tc_gemm_64x64_f16");
          }
          if (!st) return st;
        }
        return Status::ok();
      }
    }
  }

  // -------------------------------------------------------------------------
  // Fallback Path: Exact cuBLAS Strip Dequant (FP8-E4M3 / odd shapes)
  // -------------------------------------------------------------------------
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

  AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));
  const size_t cap_ws = std::min<size_t>(workspace_bytes, 64ULL * 1024 * 1024);
  const int32_t min_n_strip = is_w4 ? 64 : 1;

  if (use_fp16_acc) {
    const size_t row_a_bytes = static_cast<size_t>(K) * 2ULL + sizeof(float);
    const size_t min_wc_bytes = align256(static_cast<size_t>(min_n_strip) * K * 2ULL) +
                                align256(static_cast<size_t>(min_n_strip) * 16ULL * 2ULL) + 512ULL;
    if (cap_ws > min_wc_bytes + row_a_bytes * 16ULL) {
      const size_t a_budget = cap_ws / 2ULL;
      int32_t max_m_tile = static_cast<int32_t>(a_budget / std::max<size_t>(1, row_a_bytes));
      max_m_tile = std::min<int32_t>(M, std::max<int32_t>(16, max_m_tile & ~15));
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

  ensure_prefill_tc_carveout();

  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const bool up_is_bf16 = (hc.input_mix_up.scheme == QuantScheme::None);
  const bool dn_is_bf16 = (hc.input_mix_down.scheme == QuantScheme::None);
  const bool dn_is_w8_i8 = (hc.input_mix_down.scheme == QuantScheme::W8A16_PerChannel ||
                            hc.input_mix_down.scheme == QuantScheme::W8A16_G128) &&
                           (hc.input_mix_down.qweight.dtype != DType::FP8_E4M3);
  const bool dn_is_w4 = (hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G64 ||
                         hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G128);
  const bool up_is_w8_i8 = (hc.input_mix_up.scheme == QuantScheme::W8A16_PerChannel ||
                            hc.input_mix_up.scheme == QuantScheme::W8A16_G128) &&
                           (hc.input_mix_up.qweight.dtype != DType::FP8_E4M3);
  const bool up_is_w4 = (hc.input_mix_up.scheme == QuantScheme::MarlinW4A16_G64 ||
                         hc.input_mix_up.scheme == QuantScheme::MarlinW4A16_G128);

  // Fully register-fused zero-dequant HC-4 fast path (ONLY 3 launches total, ZERO weight dequant!)
  const bool fully_fused_f16 = (dn_is_w8_i8 || dn_is_w4) && (up_is_w8_i8 || up_is_w4) && ((lowrank % 64) == 0);
  const bool use_f16_hc = (!dn_is_bf16 && !up_is_bf16);

  const size_t w_up_bytes = (up_is_bf16 || fully_fused_f16) ? 0ULL : align256(static_cast<size_t>(hc_dim) * lowrank * 2ULL);
  const size_t w_dn_bytes = (dn_is_bf16 || fully_fused_f16) ? 0ULL : align256(static_cast<size_t>(lowrank) * hc_dim * 2ULL);
  const size_t fixed_w_bytes = w_up_bytes + w_dn_bytes;

  const size_t per_tok_bytes = static_cast<size_t>(hc_dim + lowrank) * 2ULL + 256ULL;
  if (workspace_bytes <= fixed_w_bytes + per_tok_bytes * 16ULL) {
    return Status::error("hc_pre_mix_prefill_fast: insufficient workspace");
  }
  int32_t max_chunk_T = static_cast<int32_t>((workspace_bytes - fixed_w_bytes) / per_tok_bytes);
  max_chunk_T = std::min<int32_t>(total_T, std::max<int32_t>(16, max_chunk_T));

  cudaStream_t stream = as_stream(cuda_stream);
  uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
  const bool w_norm_fp32 = (hc.hc_norm.dtype == DType::FP32);
  const __nv_bfloat16* inj_w =
      hc.block_inject_weight.empty() ? nullptr : hc.block_inject_weight.as<__nv_bfloat16>();
  const bool inj_fp32 = inj_weights_out.empty() || (inj_weights_out.dtype == DType::FP32);
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  if (fully_fused_f16) {
    const __nv_bfloat16* dn_bias =
        hc.input_mix_down.bias.empty() ? nullptr : hc.input_mix_down.bias.as<__nv_bfloat16>();
    const int32_t dn_gsize = dn_is_w4
        ? ((hc.input_mix_down.group_size > 0) ? hc.input_mix_down.group_size
                                              : ((hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128))
        : ((hc.input_mix_down.scheme == QuantScheme::W8A16_PerChannel) ? -1 : hc.input_mix_down.group_size);
    const int32_t up_gsize = up_is_w4
        ? ((hc.input_mix_up.group_size > 0) ? hc.input_mix_up.group_size
                                            : ((hc.input_mix_up.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128))
        : ((hc.input_mix_up.scheme == QuantScheme::W8A16_PerChannel) ? -1 : hc.input_mix_up.group_size);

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

      // Launch 1: Fused GroupedRMSNorm_1p (-> FP16 h_norm) + block_inject_weight[4, 8192] dot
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

      // Keep the wide GEMM on long chunks to minimize reads of h_norm.
      {
        const auto& down = hc.input_mix_down;
        const bool grouped = T <= 768 && hc_dim == 8192 && lowrank == 256 &&
                             (reinterpret_cast<uintptr_t>(down.scales.data) & 15u) == 0 &&
                             down.scales.dtype == DType::FP16 &&
                             ((dn_is_w8_i8 && dn_gsize == 128) || (dn_is_w4 && dn_gsize == 64));
        if (grouped) {
          const auto* a = static_cast<const uint16_t*>(h_norm_ptr);
          const auto* scales = down.scales.as<__half>();
          auto* out = static_cast<__half*>(down_ptr);
          // Short, serial K chains prefer deep staging. Reduce the
          // per-CTA footprint once the grid can fill a second wave.
          auto launch = [&]<bool W4, int BM, int Pipe, int Threads = 128>() {
            constexpr int BN = W4 ? 64 : Threads / 4;
            const int grid = ((T + BM - 1) / BM) * (256 / BN);
            hc_down_grouped_kernel<W4, BM, Pipe, Threads><<<grid, Threads, 0, stream>>>(
                a, down.qweight.data, scales, dn_bias, out, T, inv_hc);
          };
          if (dn_is_w4) {
            if (T <= 224) launch.template operator()<true, 16, 4>();
            else if (T <= 512) launch.template operator()<true, 16, 2>();
            else launch.template operator()<true, 32, 2>();
          } else {
            if (T <= 48) launch.template operator()<false, 16, 4>();
            else if (T <= 128) launch.template operator()<false, 32, 3>();
            else launch.template operator()<false, 32, 2, 256>();
          }
        } else if (dn_is_w4 && T > 768 && hc_dim == 8192 && lowrank == 256 && dn_gsize == 64 &&
                   !dn_bias && down.scales.dtype == DType::FP16) {
          const int grid = ((T + 63) / 64) * 4;
          prefill_marlin_w4a16_tc_gemm_kernel<64, 64, 1, 4, 2, true, true, 4, false, 8192>
              <<<grid, 128, 0, stream>>>(
                  h_norm_ptr, down.qweight.as<uint32_t>(), down.scales.data, down.scales.dtype,
                  nullptr, dn_bias, down_ptr, T, lowrank, hc_dim, dn_gsize, inv_hc);
        } else if (dn_is_w8_i8 && hc_dim == 8192 && lowrank == 256 && dn_gsize == 128 &&
                   !dn_bias && down.scales.dtype == DType::FP16) {
          const int grid = ((T + 63) / 64) * 2;
          prefill_w8a16_tc_gemm_kernel<64, 128, 1, 4, 2, true, true, 4, 8192>
              <<<grid, 128, 0, stream>>>(
                  h_norm_ptr, down.qweight.as<int8_t>(), down.scales.data, down.scales.dtype,
                  nullptr, dn_bias, down_ptr, T, lowrank, hc_dim, dn_gsize, inv_hc);
        } else if (dn_is_w8_i8 && (lowrank % 128) == 0) {
          const int32_t grid_sz = ((T + 63) / 64) * (lowrank / 128);
          prefill_w8a16_tc_gemm_kernel<64, 128, 1, 4, 2, true, true, 4><<<grid_sz, 128, 0, stream>>>(
              h_norm_ptr, hc.input_mix_down.qweight.as<int8_t>(),
              hc.input_mix_down.scales.data, hc.input_mix_down.scales.dtype,
              nullptr, dn_bias, down_ptr, T, lowrank, hc_dim, dn_gsize, inv_hc);
        } else if (dn_is_w8_i8) {
          const int32_t grid_sz = ((T + 63) / 64) * (lowrank / 64);
          prefill_w8a16_tc_gemm_kernel<64, 64, 1, 4, 3, true, true, 4><<<grid_sz, 128, 0, stream>>>(
              h_norm_ptr, hc.input_mix_down.qweight.as<int8_t>(),
              hc.input_mix_down.scales.data, hc.input_mix_down.scales.dtype,
              nullptr, dn_bias, down_ptr, T, lowrank, hc_dim, dn_gsize, inv_hc);
        } else {
          const int32_t grid_sz = ((T + 63) / 64) * (lowrank / 64);
          prefill_marlin_w4a16_tc_gemm_kernel<64, 64, 1, 4, 3, true, true, 4><<<grid_sz, 128, 0, stream>>>(
              h_norm_ptr, hc.input_mix_down.qweight.as<uint32_t>(),
              hc.input_mix_down.scales.data, hc.input_mix_down.scales.dtype,
              nullptr, dn_bias, down_ptr, T, lowrank, hc_dim, dn_gsize, inv_hc);
        }
        st = cuda_status(cudaGetLastError(), "hc_down_silu_fused_tc_f16");
        if (!st) return st;
      }

      // Launch 3: Register-Fused W8/W4 Up + Sigmoid(up)*h_norm (128B coalesced uint4!) + Stream Mean!
      {
        // Keep the 4-stream, 256-wide projection in eight fixed MMA stages.
        // At 97 rows a fourth 32-row tile costs an extra wave on the 3060.
        auto launch_up = [&]<int kRows>() {
          constexpr int rows = kRows ? kRows : 64;
          dim3 grid(H / 64, (T + rows - 1) / rows);
          if (up_is_w8_i8) {
            hc_up_mix_reduce_w8_tc_f16_kernel<kRows><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __half*>(down_ptr),
                hc.input_mix_up.qweight.as<int8_t>(),
                hc.input_mix_up.scales.data, hc.input_mix_up.scales.dtype,
                reinterpret_cast<const __half*>(h_norm_ptr), blk_out_ptr,
                T, hc_count, H, lowrank, up_gsize);
          } else {
            hc_up_mix_reduce_w4_tc_f16_kernel<kRows><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __half*>(down_ptr),
                hc.input_mix_up.qweight.as<uint32_t>(),
                hc.input_mix_up.scales.data, hc.input_mix_up.scales.dtype,
                reinterpret_cast<const __half*>(h_norm_ptr), blk_out_ptr,
                T, hc_count, H, lowrank, up_gsize);
          }
        };
        if (hc_count == 4 && H == 2048 && lowrank == 256 &&
            hc.input_mix_up.scales.dtype == DType::FP16 && up_gsize == (up_is_w8_i8 ? 128 : 64)) {
          if (T <= 96) launch_up.template operator()<32>();
          else launch_up.template operator()<64>();
        } else {
          launch_up.template operator()<0>();
        }
        st = cuda_status(cudaGetLastError(), "hc_up_mix_reduce_quant_tc_f16");
        if (!st) return st;
      }
    }
    return Status::ok();
  }

  // Fallback for FP8-E4M3 / raw BF16 HC weights
  cublasHandle_t handle = get_cublas_handle(hc_stream_in.device_id);
  if (!handle) return Status::error("hc_pre_mix_prefill_fast: failed to get cuBLAS handle");
  AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));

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

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const __half alpha_h = __float2half(1.0f);
  const __half beta_h = __float2half(0.0f);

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

    {
      const int64_t n = static_cast<int64_t>(T) * lowrank;
      const int64_t work = ((n & 7) == 0) ? (n >> 3) : n;
      hc_scale_silu_vec8_kernel<<<static_cast<int>((work + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(down_ptr), n, inv_hc);
      st = cuda_status(cudaGetLastError(), "hc_scale_silu_vec8_kernel");
      if (!st) return st;
    }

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
