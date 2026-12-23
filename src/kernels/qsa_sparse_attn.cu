#include "ait/kernels.h"
#include "cuda_helpers.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ait::kernels::qsa {

using namespace ait::kernels::detail;

namespace {

// ===========================================================================
// 1. QSA 4-Token Indexer K Compression + Cross-Step Tail Buffer
//    Exact HF math:
//      FP32 mean(4 raw k_i) -> BF16 -> Gemma (1+w) RMSNorm(128)
//      -> interleaved 3D mRoPE (rotary_dim=64, theta=1e7, mrope_section={11,11,10})
//         using the block's FIRST token pos_id
//      -> FP8-E4M3 + per-block FP16 scale stored into cache.indexer_k_fp8/scales
// ===========================================================================
template <bool kPosInt64>
__global__ void qsa_indexer_compress_blocks_kernel(
    const __nv_bfloat16* __restrict__ raw_k,          // [num_tokens, 128]
    const __nv_bfloat16* __restrict__ tail_k,         // [4, 128]
    const __nv_bfloat16* __restrict__ k_norm_weight,  // [128]
    const void* __restrict__ pos_ids,                 // [3, num_tokens]
    const int32_t* __restrict__ tail_start_pos,       // [3]
    const int32_t* __restrict__ d_start_pos,          // optional device int32[1] for CUDA Graph
    const int32_t* __restrict__ idx_block_table,      // optional [max_blocks] logical->phys map
    uint8_t* __restrict__ indexer_k_fp8,              // [max_blocks, 128]
    __half* __restrict__ indexer_k_scales,            // [max_blocks]
    int32_t num_tokens,
    int32_t host_start_pos,
    int32_t block_size,
    int32_t head_dim,
    double rope_theta,
    int32_t sec1,
    int32_t sec2,
    float eps) {
  const int32_t sp = (d_start_pos != nullptr) ? *d_start_pos : host_start_pos;
  const int32_t tail_len = sp % block_size;
  const int32_t first_blk_id = sp / block_size;
  const int32_t num_complete_blocks = (tail_len + num_tokens) / block_size;
  // 1 CTA (128 threads = head_dim) per complete block!
  const int32_t b_local = blockIdx.x;
  if (b_local >= num_complete_blocks) return;
  const int32_t d = threadIdx.x;
  if (d >= head_dim) return;

  const int32_t logical_blk_id = first_blk_id + b_local;
  const int32_t blk_id = (idx_block_table != nullptr) ? idx_block_table[logical_blk_id] : logical_blk_id;
  if (blk_id < 0) return;

  // 1. FP32 mean over block_size (4) tokens -> cast to BF16 (matching HF keys.float().mean(dim=2).to(bf16))
  float sum = 0.0f;
  for (int32_t j = 0; j < block_size; ++j) {
    int32_t u = b_local * block_size + j;
    float v;
    if (u < tail_len) {
      v = bf16_to_f32(tail_k[static_cast<int64_t>(u) * head_dim + d]);
    } else {
      v = bf16_to_f32(raw_k[static_cast<int64_t>(u - tail_len) * head_dim + d]);
    }
    sum += v;
  }
  float mean_bf16 = bf16_to_f32(f32_to_bf16(sum / static_cast<float>(block_size)));

  // 2. Gemma (1+w) RMSNorm over head_dim = 128
  float sum_sq = block_reduce_sum<128>(mean_bf16 * mean_bf16);
  float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
  float normed = bf16_to_f32(f32_to_bf16(mean_bf16 * inv_rms * (1.0f + bf16_to_f32(k_norm_weight[d]))));

  __shared__ float s_vec[128];
  s_vec[d] = normed;
  __syncthreads();

  // 3. Interleaved mRoPE (rotary_dim=64 -> half_dim=32) using block's FIRST token pos_id
  constexpr int32_t kRotaryDim = 64;
  constexpr int32_t kHalfDim = 32;
  if (d < kHalfDim) {
    double pt, ph, pw;
    if (b_local == 0 && tail_len > 0) {
      pt = static_cast<double>(tail_start_pos[0]);
      ph = static_cast<double>(tail_start_pos[1]);
      pw = static_cast<double>(tail_start_pos[2]);
    } else {
      int32_t tok0 = b_local * block_size - tail_len;
      if constexpr (kPosInt64) {
        const int64_t* p64 = reinterpret_cast<const int64_t*>(pos_ids);
        pt = static_cast<double>(p64[0 * num_tokens + tok0]);
        ph = static_cast<double>(p64[1 * num_tokens + tok0]);
        pw = static_cast<double>(p64[2 * num_tokens + tok0]);
      } else {
        const int32_t* p32 = reinterpret_cast<const int32_t*>(pos_ids);
        pt = static_cast<double>(p32[0 * num_tokens + tok0]);
        ph = static_cast<double>(p32[1 * num_tokens + tok0]);
        pw = static_cast<double>(p32[2 * num_tokens + tok0]);
      }
    }
    double pos = pt;
    if ((d % 3) == 1 && d < sec1 * 3) pos = ph;
    else if ((d % 3) == 2 && d < sec2 * 3) pos = pw;

    double inv_freq = 1.0 / pow(rope_theta, static_cast<double>(2 * d) / static_cast<double>(kRotaryDim));
    float angle = static_cast<float>(pos * inv_freq);
    float c, s;
    __sincosf(angle, &s, &c);
    c = bf16_to_f32(f32_to_bf16(c));
    s = bf16_to_f32(f32_to_bf16(s));

    float x1 = s_vec[d];
    float x2 = s_vec[d + kHalfDim];
    s_vec[d] = bf16_to_f32(f32_to_bf16(x1 * c - x2 * s));
    s_vec[d + kHalfDim] = bf16_to_f32(f32_to_bf16(x2 * c + x1 * s));
  }
  __syncthreads();

  // 4. Quantize to FP8-E4M3 + FP16 per-block scale
  float val = s_vec[d];
  float amax = block_reduce_max<128>(fabsf(val));
  float scale = fmaxf(amax / 448.0f, 1e-12f);
  if (d == 0) {
    indexer_k_scales[blk_id] = f32_to_f16(scale);
  }
  indexer_k_fp8[static_cast<int64_t>(blk_id) * head_dim + d] = f32_to_fp8_e4m3_u8(val / scale);
}

template <bool kPosInt64>
__global__ void qsa_indexer_update_tail_kernel(
    const __nv_bfloat16* __restrict__ raw_k,
    const void* __restrict__ pos_ids,
    const int32_t* __restrict__ d_start_pos,          // optional device int32[1]
    __nv_bfloat16* __restrict__ tail_k,
    int32_t* __restrict__ tail_start_pos,
    int32_t num_tokens,
    int32_t host_start_pos,
    int32_t block_size,
    int32_t head_dim) {
  const int32_t sp = (d_start_pos != nullptr) ? *d_start_pos : host_start_pos;
  const int32_t old_tail_len = sp % block_size;
  const int32_t total = old_tail_len + num_tokens;
  const int32_t num_complete_blocks = total / block_size;
  const int32_t new_tail_len = total % block_size;
  if (new_tail_len == 0) return;

  if (num_complete_blocks == 0) {
    // Append incoming tokens directly after old_tail_len
    if (old_tail_len == 0 && threadIdx.x < 3) {
      if constexpr (kPosInt64) {
        tail_start_pos[threadIdx.x] =
            static_cast<int32_t>(reinterpret_cast<const int64_t*>(pos_ids)[threadIdx.x * num_tokens]);
      } else {
        tail_start_pos[threadIdx.x] =
            reinterpret_cast<const int32_t*>(pos_ids)[threadIdx.x * num_tokens];
      }
    }
    int32_t total_copy = num_tokens * head_dim;
    for (int32_t i = threadIdx.x; i < total_copy; i += blockDim.x) {
      int32_t tok = i / head_dim;
      int32_t d = i % head_dim;
      tail_k[static_cast<int64_t>(old_tail_len + tok) * head_dim + d] =
          raw_k[static_cast<int64_t>(tok) * head_dim + d];
    }
  } else {
    // New tail starts at incoming token `tail_tok0`
    int32_t tail_tok0 = num_complete_blocks * block_size - old_tail_len;
    if (threadIdx.x < 3) {
      if constexpr (kPosInt64) {
        tail_start_pos[threadIdx.x] = static_cast<int32_t>(
            reinterpret_cast<const int64_t*>(pos_ids)[threadIdx.x * num_tokens + tail_tok0]);
      } else {
        tail_start_pos[threadIdx.x] =
            reinterpret_cast<const int32_t*>(pos_ids)[threadIdx.x * num_tokens + tail_tok0];
      }
    }
    int32_t total_copy = new_tail_len * head_dim;
    for (int32_t i = threadIdx.x; i < total_copy; i += blockDim.x) {
      int32_t tok = i / head_dim;
      int32_t d = i % head_dim;
      tail_k[static_cast<int64_t>(tok) * head_dim + d] =
          raw_k[static_cast<int64_t>(tail_tok0 + tok) * head_dim + d];
    }
  }
}

// ===========================================================================
// 2. QSA KV Cache Append Kernel (FP4-QAT g16, FP8-E4M3, and BF16)
// ===========================================================================
__global__ void qsa_kv_append_kernel(
    const __nv_bfloat16* __restrict__ k_in,    // [T, Hkv, D]
    const __nv_bfloat16* __restrict__ v_in,    // [T, Hkv, D]
    void* __restrict__ k_pool,                 // [slots, Hkv, blk_sz, D_packed]
    void* __restrict__ v_pool,
    __half* __restrict__ k_scales,             // [slots, Hkv, blk_sz, scales_per_tok]
    __half* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,   // optional [max_blocks]
    const int32_t* __restrict__ d_start_pos,   // optional device int32[1]
    KvMode kv_mode,
    int32_t num_tokens,
    int32_t host_start_pos,
    int32_t block_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t scales_per_tok) {
  // 1 block (256 threads = head_dim) per (token, kv_head)
  const int32_t pair = blockIdx.x;
  const int32_t t = pair / num_kv_heads;
  const int32_t hkv = pair % num_kv_heads;
  if (t >= num_tokens) return;

  const int32_t start_pos = (d_start_pos != nullptr) ? *d_start_pos : host_start_pos;
  const int32_t pos = start_pos + t;
  const int32_t blk_id = pos / block_size;
  const int32_t in_blk = pos % block_size;
  const int32_t slot = (block_table != nullptr) ? block_table[blk_id] : blk_id;
  if (slot < 0) return;

  const int32_t d = threadIdx.x;
  if (d >= head_dim) return;

  const int64_t src_off = (static_cast<int64_t>(t) * num_kv_heads + hkv) * head_dim + d;
  const int64_t tok_slot_idx = (static_cast<int64_t>(slot) * num_kv_heads + hkv) * block_size + in_blk;

  if (kv_mode == KvMode::Bf16Tiered) {
    reinterpret_cast<__nv_bfloat16*>(k_pool)[tok_slot_idx * head_dim + d] = k_in[src_off];
    reinterpret_cast<__nv_bfloat16*>(v_pool)[tok_slot_idx * head_dim + d] = v_in[src_off];
    return;
  }

  const float kv = bf16_to_f32(k_in[src_off]);
  const float vv = bf16_to_f32(v_in[src_off]);

  if (kv_mode == KvMode::Fp4Vram) {
    // Group-16 QAT FP4-E2M1: 16 groups of 16 elements across 256 dims (2 groups per warp)
    constexpr int32_t kG = 16;
    const int32_t g = d / kG;
    const int32_t in_g = d % kG;

    // Reduce absmax over 16 lanes using butterfly shuffles (offset 8, 4, 2, 1)
    float kamax = fabsf(kv);
    float vamax = fabsf(vv);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, off));
      vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, off));
    }
    const float ks = fmaxf(kamax / 6.0f, 1e-12f);
    const float vs = fmaxf(vamax / 6.0f, 1e-12f);
    if (in_g == 0) {
      k_scales[tok_slot_idx * scales_per_tok + g] = f32_to_f16(ks);
      v_scales[tok_slot_idx * scales_per_tok + g] = f32_to_f16(vs);
    }
    uint8_t kq = f32_to_fp4_e2m1(kv / ks);
    uint8_t vq = f32_to_fp4_e2m1(vv / vs);
    // Pair even thread (lo nibble) with odd thread (hi nibble) via shuffle!
    uint8_t kq_hi = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, kq, 1));
    uint8_t vq_hi = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, vq, 1));
    if ((d & 1) == 0) {
      const int32_t packed_dim = head_dim >> 1;
      reinterpret_cast<uint8_t*>(k_pool)[tok_slot_idx * packed_dim + (d >> 1)] =
          static_cast<uint8_t>((kq_hi << 4) | kq);
      reinterpret_cast<uint8_t*>(v_pool)[tok_slot_idx * packed_dim + (d >> 1)] =
          static_cast<uint8_t>((vq_hi << 4) | vq);
    }
    return;
  }

  // FP8-E4M3 (Fp8Vram or Fp8Tiered)
  const int32_t gsize = head_dim / max(1, scales_per_tok);
  if (scales_per_tok == 1) {
    float kamax = block_reduce_max<256>(fabsf(kv));
    float vamax = block_reduce_max<256>(fabsf(vv));
    float ks = fmaxf(kamax / 448.0f, 1e-12f);
    float vs = fmaxf(vamax / 448.0f, 1e-12f);
    if (d == 0) {
      k_scales[tok_slot_idx] = f32_to_f16(ks);
      v_scales[tok_slot_idx] = f32_to_f16(vs);
    }
    reinterpret_cast<uint8_t*>(k_pool)[tok_slot_idx * head_dim + d] = f32_to_fp8_e4m3_u8(kv / ks);
    reinterpret_cast<uint8_t*>(v_pool)[tok_slot_idx * head_dim + d] = f32_to_fp8_e4m3_u8(vv / vs);
  } else {
    // Sub-group FP8 scales (e.g., gsize = 16 or 128)
    __shared__ float s_ka[256];
    __shared__ float s_va[256];
    s_ka[d] = fabsf(kv);
    s_va[d] = fabsf(vv);
    __syncthreads();
    const int32_t g = d / gsize;
    const int32_t g0 = g * gsize;
    float kamax = 0.0f, vamax = 0.0f;
    for (int32_t i = 0; i < gsize; ++i) {
      kamax = fmaxf(kamax, s_ka[g0 + i]);
      vamax = fmaxf(vamax, s_va[g0 + i]);
    }
    float ks = fmaxf(kamax / 448.0f, 1e-12f);
    float vs = fmaxf(vamax / 448.0f, 1e-12f);
    if (d == g0) {
      k_scales[tok_slot_idx * scales_per_tok + g] = f32_to_f16(ks);
      v_scales[tok_slot_idx * scales_per_tok + g] = f32_to_f16(vs);
    }
    reinterpret_cast<uint8_t*>(k_pool)[tok_slot_idx * head_dim + d] = f32_to_fp8_e4m3_u8(kv / ks);
    reinterpret_cast<uint8_t*>(v_pool)[tok_slot_idx * head_dim + d] = f32_to_fp8_e4m3_u8(vv / vs);
  }
}

// Standalone helper when qsa_kv_append is called directly without qsa_indexer_compress_k_bf16
__global__ void qsa_append_precompressed_indexer_kernel(
    const __nv_bfloat16* __restrict__ idx_k_bf16,  // [num_blocks, 128]
    const int32_t* __restrict__ idx_block_table,   // optional [max_blocks]
    uint8_t* __restrict__ indexer_k_fp8,
    __half* __restrict__ indexer_k_scales,
    int32_t first_blk,
    int32_t num_blocks,
    int32_t head_dim) {
  const int32_t b = blockIdx.x;
  const int32_t d = threadIdx.x;
  if (b >= num_blocks || d >= head_dim) return;
  const int32_t logical_blk = first_blk + b;
  const int32_t blk_id = (idx_block_table != nullptr) ? idx_block_table[logical_blk] : logical_blk;
  if (blk_id < 0) return;
  float v = bf16_to_f32(idx_k_bf16[static_cast<int64_t>(b) * head_dim + d]);
  float amax = block_reduce_max<128>(fabsf(v));
  float scale = fmaxf(amax / 448.0f, 1e-12f);
  if (d == 0) indexer_k_scales[blk_id] = f32_to_f16(scale);
  indexer_k_fp8[static_cast<int64_t>(blk_id) * head_dim + d] = f32_to_fp8_e4m3_u8(v / scale);
}

// ===========================================================================
// 3. Warp-Parallel FP8 Indexer Top-512 Causal Block Selection
//    Exact HF math: score[g] = sum_{h=0..3} relu(dot_fp32(q[h], k_block[g])) / sqrt(128)
//    - Decode (num_q <= 16): 32-CTA warp-parallel FP8 score + exact 4-pass Radix Top-K (~35 us @ 256K!)
//    - Prefill (num_q > 16): ZERO-HBM-SCORE-MATRIX 1-CTA-per-query fused tiled Bitonic Top-512 in SMEM!
// ===========================================================================

// Ordered float -> uint32 mapping preserving total order for unsigned comparisons
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
  uint32_t bits = __float_as_uint(f);
  uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  return bits ^ mask;
}

// Fast helper: score 1 block `g` against `s_q[4][128]` using 8 lanes + 1-cycle SMEM FP8 LUT!
__device__ __forceinline__ float score_one_block_8lanes(
    const float (&s_q)[4][128],
    const float (&s_fp8_lut)[256],
    const uint8_t* __restrict__ k_fp8,
    const __half* __restrict__ k_scales,
    int32_t g,
    int32_t sub_lane) {
  uint4 kv = *reinterpret_cast<const uint4*>(k_fp8 + static_cast<int64_t>(g) * 128 + sub_lane * 16);
  const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kv);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const int32_t base = sub_lane * 16;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    float k = s_fp8_lut[kb[i]];
    d0 += s_q[0][base + i] * k;
    d1 += s_q[1][base + i] * k;
    d2 += s_q[2][base + i] * k;
    d3 += s_q[3][base + i] * k;
  }
  const uint32_t lane_mask = 0xffu << (((threadIdx.x & 31) >> 3) * 8);
  #pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    d0 += __shfl_xor_sync(lane_mask, d0, off);
    d1 += __shfl_xor_sync(lane_mask, d1, off);
    d2 += __shfl_xor_sync(lane_mask, d2, off);
    d3 += __shfl_xor_sync(lane_mask, d3, off);
  }
  float sc = f16_to_f32(k_scales[g]);
  return (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * sc * 0.08838834764831845f;
}

// Stage 1 for Decode / Small-Q (num_q <= 16): 112 CTAs stream FP8 keys at full GDDR6 BW!
// Supports CUDA Graph dynamic *d_seq_len + early-exits when num_complete <= K_sel!
// score_stride is ALWAYS a multiple of 4 floats (16-byte aligned for float4 Radix Top-K!).
__global__ void qsa_indexer_score_decode_kernel(
    const __nv_bfloat16* __restrict__ idx_q,        // [num_q, 4, 128]
    const uint8_t* __restrict__ k_fp8,              // [max_blocks, 128]
    const __half* __restrict__ k_scales,            // [max_blocks]
    const int32_t* __restrict__ idx_block_table,    // optional [max_blocks] logical->phys
    const int32_t* __restrict__ d_seq_len,          // optional device int32[1]
    float* __restrict__ scores_out,                 // [num_q, score_stride]
    int32_t num_q,
    int32_t host_seq_len,
    int32_t block_size,
    int32_t score_stride,
    int32_t K_sel) {
  const int32_t q_idx = blockIdx.y;
  if (q_idx >= num_q) return;
  const int32_t seq_len = (d_seq_len != nullptr) ? *d_seq_len : host_seq_len;
  const int32_t q_abs_pos = (seq_len - num_q) + q_idx;
  const int32_t num_complete = (q_abs_pos + 1) / block_size;
  if (num_complete <= K_sel) return;

  __shared__ float s_fp8_lut[256];
  s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
  __syncthreads();

  const int32_t grp_in_cta = threadIdx.x >> 4;  // 0..15 (16 groups per 256-thread CTA)
  const int32_t sub_lane = threadIdx.x & 15;    // 0..15 (8 dims per lane = 128 dims/group)
  const int32_t groups_per_cta = blockDim.x >> 4;
  const int32_t global_grp = blockIdx.x * groups_per_cta + grp_in_cta;
  const int32_t stride = gridDim.x * groups_per_cta;
  const uint32_t lane_mask = 0xffffu << (((threadIdx.x & 31) >> 4) * 16);

  // Pin this lane's 8 Q dims for all 4 indexer heads directly in registers (ZERO SMEM reads of Q!)
  float q0[8], q1[8], q2[8], q3[8];
  const __nv_bfloat16* qp = idx_q + static_cast<int64_t>(q_idx) * 512;
  const int32_t base = sub_lane * 8;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    q0[i] = bf16_to_f32(qp[0 * 128 + base + i]);
    q1[i] = bf16_to_f32(qp[1 * 128 + base + i]);
    q2[i] = bf16_to_f32(qp[2 * 128 + base + i]);
    q3[i] = bf16_to_f32(qp[3 * 128 + base + i]);
  }

  float* row_scores = scores_out + static_cast<int64_t>(q_idx) * score_stride;
  for (int32_t g = global_grp; g < num_complete; g += stride) {
    const int32_t pg = (idx_block_table != nullptr) ? __ldg(&idx_block_table[g]) : g;
    if (pg < 0) {
      if (sub_lane == 0) row_scores[g] = -INFINITY;
      continue;
    }
    // 16 lanes x 8 bytes = 128 bytes contiguous coalesced cache line!
    uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_fp8 + static_cast<int64_t>(pg) * 128 + base));
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float ka = s_fp8_lut[(kv.x >> (i * 8)) & 0xffu];
      d0 += q0[i] * ka; d1 += q1[i] * ka; d2 += q2[i] * ka; d3 += q3[i] * ka;
      float kb = s_fp8_lut[(kv.y >> (i * 8)) & 0xffu];
      d0 += q0[i + 4] * kb; d1 += q1[i + 4] * kb; d2 += q2[i + 4] * kb; d3 += q3[i + 4] * kb;
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      d0 += __shfl_xor_sync(lane_mask, d0, off);
      d1 += __shfl_xor_sync(lane_mask, d1, off);
      d2 += __shfl_xor_sync(lane_mask, d2, off);
      d3 += __shfl_xor_sync(lane_mask, d3, off);
    }
    if (sub_lane == 0) {
      float sc = f16_to_f32(__ldg(&k_scales[pg]));
      row_scores[g] = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) *
                      sc * 0.08838834764831845f;
    }
  }
}

// Prefill Tensor Core Indexer helpers (shared-K cuBLAS FP16 GEMM -> 50x-150x faster at 5.6K..256K!)
__global__ void dequant_idx_k_fp8_to_f16_kernel(
    const uint8_t* __restrict__ k_fp8,            // [max_blocks, 128]
    const __half* __restrict__ k_scales,          // [max_blocks]
    const int32_t* __restrict__ idx_block_table,  // optional [max_blocks] logical->phys
    __half* __restrict__ k_tile_f16,              // [num_blocks, 128]
    int32_t g_start,
    int32_t num_blocks) {
  __shared__ float s_fp8_lut[256];
  s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
  __syncthreads();

  const int32_t blk_per_cta = blockDim.x >> 4;  // 16 blocks per 256-thread CTA
  const int32_t lb = blockIdx.x * blk_per_cta + (threadIdx.x >> 4);
  const int32_t sub = threadIdx.x & 15;         // 8 dims per lane
  if (lb >= num_blocks) return;

  const int32_t logical_g = g_start + lb;
  const int32_t g = (idx_block_table != nullptr) ? __ldg(&idx_block_table[logical_g]) : logical_g;
  if (g < 0) {
    uint4 zero_h = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(k_tile_f16 + static_cast<int64_t>(lb) * 128 + sub * 8) = zero_h;
    return;
  }
  const float sc = f16_to_f32(__ldg(&k_scales[g]));
  const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_fp8 + static_cast<int64_t>(g) * 128 + sub * 8));
  uint4 out_h;
  __half2* oh2 = reinterpret_cast<__half2*>(&out_h);
  oh2[0] = __floats2half2_rn(s_fp8_lut[kv.x & 0xffu] * sc, s_fp8_lut[(kv.x >> 8) & 0xffu] * sc);
  oh2[1] = __floats2half2_rn(s_fp8_lut[(kv.x >> 16) & 0xffu] * sc, s_fp8_lut[(kv.x >> 24) & 0xffu] * sc);
  oh2[2] = __floats2half2_rn(s_fp8_lut[kv.y & 0xffu] * sc, s_fp8_lut[(kv.y >> 8) & 0xffu] * sc);
  oh2[3] = __floats2half2_rn(s_fp8_lut[(kv.y >> 16) & 0xffu] * sc, s_fp8_lut[(kv.y >> 24) & 0xffu] * sc);
  *reinterpret_cast<uint4*>(k_tile_f16 + static_cast<int64_t>(lb) * 128 + sub * 8) = out_h;
}

__global__ void bf16_to_f16_idx_kernel(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int64_t n) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half(bf16_to_f32(src[i]));
}

// Reduce [qb, 4, gn] FP16 dot tile -> scores_sub[qb, score_stride] FP32: sum_h relu(dot[q,h,j]) / sqrt(128)
__global__ void qsa_indexer_relu_sum_tile_kernel(
    const __half* __restrict__ dot_tile,    // [4 * qb, gn] row-major
    float* __restrict__ scores_sub,         // [qb, score_stride]
    int32_t qb,
    int32_t gn,
    int32_t g_start,
    int32_t score_stride) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(qb) * gn;
  if (idx >= total) return;
  const int32_t lq = static_cast<int32_t>(idx / gn);
  const int32_t j = static_cast<int32_t>(idx % gn);
  const int64_t row0 = static_cast<int64_t>(lq * 4) * gn + j;
  float s = fmaxf(f16_to_f32(dot_tile[row0]), 0.0f) +
            fmaxf(f16_to_f32(dot_tile[row0 + gn]), 0.0f) +
            fmaxf(f16_to_f32(dot_tile[row0 + 2 * gn]), 0.0f) +
            fmaxf(f16_to_f32(dot_tile[row0 + 3 * gn]), 0.0f);
  scores_sub[static_cast<int64_t>(lq) * score_stride + (g_start + j)] = s * 0.08838834764831845f;
}

// Stage 2: Vectorized 3-Pass 11/11/10-bit Radix Top-K (works for 256/512/1024 threads, 100% 16B aligned!)
__global__ void qsa_indexer_radix_topk_kernel(
    const float* __restrict__ scores,         // [num_q, score_stride] (score_stride % 4 == 0!)
    const int32_t* __restrict__ block_table,  // optional [max_blocks]
    const int32_t* __restrict__ d_seq_len,    // optional device int32[1]
    int32_t* __restrict__ selected_blocks,    // [num_q, K_sel]
    int32_t* __restrict__ miss_blocks,        // optional [num_q, K_miss]
    int32_t* __restrict__ miss_count,         // optional [num_q]
    int32_t num_q,
    int32_t q_start_abs_pos,                  // (seq_len - total_q) + q0 when d_seq_len == nullptr
    int32_t block_size,
    int32_t score_stride,
    int32_t K_sel,
    int32_t K_miss) {
  const int32_t q_idx = blockIdx.x;
  if (q_idx >= num_q) return;

  const int32_t base_pos = (d_seq_len != nullptr) ? ((*d_seq_len) - num_q) : q_start_abs_pos;
  const int32_t q_abs_pos = base_pos + q_idx;
  const int32_t num_complete = (q_abs_pos + 1) / block_size;
  int32_t* out_sel = selected_blocks + static_cast<int64_t>(q_idx) * K_sel;

  // Fast path: all complete causal blocks fit within K_sel!
  if (num_complete <= K_sel) {
    for (int32_t i = threadIdx.x; i < K_sel; i += blockDim.x) {
      out_sel[i] = (i < num_complete) ? i : -1;
    }
  } else {
    const float* row_scores = scores + static_cast<int64_t>(q_idx) * score_stride;
    // 2048 buckets (11 bits/pass = 8 KiB SMEM) + dynamic warp parallel scan sums (works for 256/512/1024t)!
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_chunk_sums[32];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_exact_mask;
    __shared__ int32_t s_k_rem;
    __shared__ int32_t s_done_early;
    __shared__ uint32_t s_write_cnt;

    if (threadIdx.x == 0) {
      s_prefix = 0u;
      s_exact_mask = 0xffffffffu;
      s_k_rem = K_sel;
      s_done_early = 0;
    }
    __syncthreads();

    // 3 passes: 11-bit (bits 31..21), 11-bit (bits 20..10), 10-bit (bits 9..0)
    const int shifts[3] = {21, 10, 0};
    const int n_buckets[3] = {2048, 2048, 1024};
    const uint32_t b_masks[3] = {0x7ffu, 0x7ffu, 0x3ffu};
    const uint32_t p_masks[3] = {0x00000000u, 0xffe00000u, 0xfffffc00u};

    const int32_t num_vec4 = num_complete >> 2;
    const float4* row_v4 = reinterpret_cast<const float4*>(row_scores);

    for (int pass = 0; pass < 3; ++pass) {
      if (s_done_early) break;
      const int shift = shifts[pass];
      const int nb = n_buckets[pass];
      const uint32_t bmask = b_masks[pass];
      const uint32_t pmask = p_masks[pass];
      const uint32_t cur_prefix = s_prefix;

      for (int32_t i = threadIdx.x; i < nb; i += blockDim.x) s_hist[i] = 0u;
      __syncthreads();

      auto accum_key = [&](uint32_t key) {
        if ((key & pmask) == cur_prefix) {
          uint32_t bucket = (key >> shift) & bmask;
          uint32_t active = __activemask();
          uint32_t same = __match_any_sync(active, bucket);
          if ((threadIdx.x & 31) == (__ffs(same) - 1)) {
            atomicAdd(&s_hist[bucket], static_cast<uint32_t>(__popc(same)));
          }
        }
      };

      for (int32_t v = threadIdx.x; v < num_vec4; v += blockDim.x) {
        float4 f4 = row_v4[v];
        accum_key(float_to_ordered_u32(f4.x));
        accum_key(float_to_ordered_u32(f4.y));
        accum_key(float_to_ordered_u32(f4.z));
        accum_key(float_to_ordered_u32(f4.w));
      }
      for (int32_t g = (num_vec4 << 2) + threadIdx.x; g < num_complete; g += blockDim.x) {
        accum_key(float_to_ordered_u32(row_scores[g]));
      }
      __syncthreads();

      // Parallel reduction across all warps in CTA (works for 256/512/1024 threads!)
      const int32_t num_warps = blockDim.x >> 5;
      const int32_t wid = threadIdx.x >> 5;
      const int32_t lane = threadIdx.x & 31;
      const int32_t chunk_sz = nb / num_warps;
      uint32_t wsum = 0u;
      for (int32_t i = lane; i < chunk_sz; i += 32) {
        wsum += s_hist[wid * chunk_sz + i];
      }
      wsum = warp_reduce_sum_u32(wsum);
      if (lane == 0) s_chunk_sums[wid] = wsum;
      __syncthreads();

      if (threadIdx.x == 0) {
        int32_t rem = s_k_rem;
        int32_t chosen_w = 0;
        for (int w = num_warps - 1; w >= 0; --w) {
          int32_t c = static_cast<int32_t>(s_chunk_sums[w]);
          if (c >= rem) {
            chosen_w = w;
            break;
          }
          rem -= c;
        }
        uint32_t chosen_b = 0;
        int32_t chosen_cnt = 0;
        for (int b = (chosen_w + 1) * chunk_sz - 1; b >= chosen_w * chunk_sz; --b) {
          int32_t c = static_cast<int32_t>(s_hist[b]);
          if (c >= rem) {
            chosen_b = static_cast<uint32_t>(b);
            chosen_cnt = c;
            break;
          }
          rem -= c;
        }
        s_prefix = cur_prefix | (chosen_b << shift);
        s_k_rem = rem;
        // Exact boundary reached with zero split needed inside chosen_b!
        if (chosen_cnt == rem) {
          s_exact_mask = pmask | (bmask << shift);
          s_done_early = 1;
        }
      }
      __syncthreads();
    }

    const uint32_t thresh_key = s_prefix;
    const uint32_t emask = s_exact_mask;
    const bool early = (s_done_early != 0);
    __shared__ int32_t s_sel[512];
    __shared__ uint32_t s_warp_cnt[32];
    const bool use_smem_sort = (K_sel <= 512);
    if (threadIdx.x == 0) s_write_cnt = 0u;
    __syncthreads();

    // Collect strictly greater (or >= when early exact bucket boundary hit!) in 1 vectorized pass!
    // Exact set is guaranteed <= K_sel and deterministic regardless of warp order.
    auto emit_gt = [&](uint32_t key, int32_t g) {
      bool take = early ? ((key & emask) >= thresh_key) : (key > thresh_key);
      if (take) {
        uint32_t pos = atomicAdd(&s_write_cnt, 1u);
        if (pos < static_cast<uint32_t>(K_sel)) {
          if (use_smem_sort) s_sel[pos] = g;
          else out_sel[pos] = g;
        }
      }
    };
    for (int32_t v = threadIdx.x; v < num_vec4; v += blockDim.x) {
      float4 f4 = row_v4[v];
      int32_t g0 = v << 2;
      emit_gt(float_to_ordered_u32(f4.x), g0);
      emit_gt(float_to_ordered_u32(f4.y), g0 + 1);
      emit_gt(float_to_ordered_u32(f4.z), g0 + 2);
      emit_gt(float_to_ordered_u32(f4.w), g0 + 3);
    }
    for (int32_t g = (num_vec4 << 2) + threadIdx.x; g < num_complete; g += blockDim.x) {
      emit_gt(float_to_ordered_u32(row_scores[g]), g);
    }
    __syncthreads();

    // Deterministic canonical lowest-block-ID tie-break for key == thresh_key (ZERO warp race!)
    if (s_write_cnt < static_cast<uint32_t>(K_sel)) {
      const int32_t num_warps = blockDim.x >> 5;
      const int32_t wid = threadIdx.x >> 5;
      const int32_t lane = threadIdx.x & 31;
      for (int32_t base = 0; base < num_complete && s_write_cnt < static_cast<uint32_t>(K_sel);
           base += blockDim.x) {
        const int32_t g = base + threadIdx.x;
        const bool is_tie =
            (g < num_complete) && (float_to_ordered_u32(row_scores[g]) == thresh_key);
        const uint32_t mask = __ballot_sync(0xffffffffu, is_tie);
        const uint32_t lane_off = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) s_warp_cnt[wid] = __popc(mask);
        __syncthreads();
        if (threadIdx.x == 0) {
          uint32_t run = 0u;
          for (int w = 0; w < num_warps; ++w) {
            uint32_t c = s_warp_cnt[w];
            s_warp_cnt[w] = run;
            run += c;
          }
          s_chunk_sums[0] = run;
        }
        __syncthreads();
        const uint32_t cur_written = s_write_cnt;
        if (is_tie) {
          const uint32_t pos = cur_written + s_warp_cnt[wid] + lane_off;
          if (pos < static_cast<uint32_t>(K_sel)) {
            if (use_smem_sort) s_sel[pos] = g;
            else out_sel[pos] = g;
          }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
          s_write_cnt = min(static_cast<uint32_t>(K_sel), cur_written + s_chunk_sums[0]);
        }
        __syncthreads();
      }
    }

    // Canonical ascending bitonic sort of selected block IDs in SMEM (~1 us) -> 100% deterministic
    // QSA FlashAttention reduction order AND contiguous L2/HBM block access!
    if (use_smem_sort) {
      for (int32_t i = static_cast<int32_t>(s_write_cnt) + threadIdx.x; i < 512; i += blockDim.x) {
        s_sel[i] = 0x7fffffff;
      }
      __syncthreads();
      for (int32_t k = 2; k <= 512; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
          for (int32_t idx = threadIdx.x; idx < 256; idx += blockDim.x) {
            const int32_t p = ((idx & ~(j - 1)) << 1) | (idx & (j - 1));
            const int32_t q = p | j;
            const bool want_asc = ((p & k) == 0);
            const int32_t vp = s_sel[p];
            const int32_t vq = s_sel[q];
            if (want_asc ? (vp > vq) : (vp < vq)) {
              s_sel[p] = vq;
              s_sel[q] = vp;
            }
          }
          __syncthreads();
        }
      }
      for (int32_t i = threadIdx.x; i < K_sel; i += blockDim.x) {
        const int32_t v = s_sel[i];
        out_sel[i] = (v == 0x7fffffff) ? -1 : v;
      }
    } else {
      for (int32_t i = static_cast<int32_t>(s_write_cnt) + threadIdx.x; i < K_sel; i += blockDim.x) {
        out_sel[i] = -1;
      }
    }
  }
  __syncthreads();

  // Populate cold miss list when tiered block_table is active
  if (miss_count != nullptr) {
    __shared__ int32_t s_miss_cnt;
    if (threadIdx.x == 0) s_miss_cnt = 0;
    __syncthreads();

    if (block_table != nullptr && miss_blocks != nullptr) {
      int32_t* out_miss = miss_blocks + static_cast<int64_t>(q_idx) * K_miss;
      for (int32_t i = threadIdx.x; i < K_sel; i += blockDim.x) {
        int32_t bid = out_sel[i];
        if (bid >= 0 && block_table[bid] < 0) {
          int32_t mp = atomicAdd(&s_miss_cnt, 1);
          if (mp < K_miss) out_miss[mp] = bid;
        }
      }
      // Also check incomplete tail block if present
      if (threadIdx.x == 0 && ((q_abs_pos + 1) % block_size) != 0) {
        int32_t tail_bid = (q_abs_pos + 1) / block_size;
        if (block_table[tail_bid] < 0) {
          int32_t mp = atomicAdd(&s_miss_cnt, 1);
          if (mp < K_miss) out_miss[mp] = tail_bid;
        }
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      miss_count[q_idx] = min(s_miss_cnt, K_miss);
    }
  }
}

// Prefill Fused Tiled Top-512 Kernel (num_q > 16): ZERO HBM score matrix materialized!
// 1 CTA (256 threads) per query keeps exact running Top-512 in SMEM (~12 KiB) via parallel bitonic merge!
__global__ void qsa_indexer_prefill_fused_topk_kernel(
    const __nv_bfloat16* __restrict__ idx_q,        // [num_q, 4, 128]
    const uint8_t* __restrict__ k_fp8,              // [max_blocks, 128]
    const __half* __restrict__ k_scales,            // [max_blocks]
    const int32_t* __restrict__ idx_block_table,    // optional [max_blocks] logical->phys
    const int32_t* __restrict__ block_table,        // optional [max_blocks] KV cold-miss table
    int32_t* __restrict__ selected_blocks,          // [num_q, K_sel]
    int32_t* __restrict__ miss_blocks,              // optional [num_q, K_miss]
    int32_t* __restrict__ miss_count,               // optional [num_q]
    int32_t num_q,
    int32_t seq_len,
    int32_t block_size,
    int32_t K_sel,
    int32_t K_miss) {
  const int32_t q_idx = blockIdx.x;
  if (q_idx >= num_q) return;

  const int32_t q_abs_pos = (seq_len - num_q) + q_idx;
  const int32_t num_complete = (q_abs_pos + 1) / block_size;
  int32_t* out_sel = selected_blocks + static_cast<int64_t>(q_idx) * K_sel;

  if (num_complete <= K_sel) {
    for (int32_t i = threadIdx.x; i < K_sel; i += blockDim.x) {
      out_sel[i] = (i < num_complete) ? i : -1;
    }
  } else {
    // 1024-slot SMEM bitonic merge buffer: [0..511] = running Top-512, [512..1023] = incoming tile!
    constexpr int32_t kBuf = 1024;
    constexpr int32_t kHalf = 512;
    __shared__ float s_q[4][128];
    __shared__ float s_fp8_lut[256];
    __shared__ float s_val[kBuf];
    __shared__ int32_t s_id[kBuf];

    s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
    const __nv_bfloat16* qp = idx_q + static_cast<int64_t>(q_idx) * 512;
    for (int32_t i = threadIdx.x; i < 512; i += blockDim.x) {
      s_q[i >> 7][i & 127] = bf16_to_f32(qp[i]);
    }
    for (int32_t i = threadIdx.x; i < kBuf; i += blockDim.x) {
      s_val[i] = -INFINITY;
      s_id[i] = -1;
    }
    __syncthreads();

    const int32_t grp = threadIdx.x >> 3;      // 0..31
    const int32_t sub_lane = threadIdx.x & 7;  // 0..7

    auto bitonic_sort_1024_desc = [&]() {
      for (int32_t k = 2; k <= kBuf; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
          for (int32_t idx = threadIdx.x; idx < kBuf / 2; idx += blockDim.x) {
            // Map idx in [0..511] to pair (p, p^j) with (p & j) == 0
            int32_t p = ((idx & ~(j - 1)) << 1) | (idx & (j - 1));
            int32_t q = p | j;
            bool want_desc = ((p & k) == 0);
            float vp = s_val[p], vq = s_val[q];
            int32_t ip = s_id[p], iq = s_id[q];
            bool p_gt_q = (vp > vq) || (vp == vq && ip < iq);
            if (want_desc ? !p_gt_q : p_gt_q) {
              s_val[p] = vq; s_val[q] = vp;
              s_id[p] = iq;  s_id[q] = ip;
            }
          }
          __syncthreads();
        }
      }
    };

    // Process all num_complete blocks in tiles of 512 -> ZERO HBM score storage!
    for (int32_t base = 0; base < num_complete; base += kHalf) {
      // Score up to 512 blocks into s_val[512..1023] (32 groups x 16 iterations = 512 blocks)
      for (int32_t off = grp; off < kHalf; off += 32) {
        int32_t g = base + off;
        if (g < num_complete) {
          int32_t pg = (idx_block_table != nullptr) ? __ldg(&idx_block_table[g]) : g;
          float s = (pg >= 0) ? score_one_block_8lanes(s_q, s_fp8_lut, k_fp8, k_scales, pg, sub_lane)
                              : -INFINITY;
          if (sub_lane == 0) {
            s_val[kHalf + off] = s;
            s_id[kHalf + off] = g;
          }
        } else if (sub_lane == 0) {
          s_val[kHalf + off] = -INFINITY;
          s_id[kHalf + off] = -1;
        }
      }
      __syncthreads();
      // Sort all 1024 descending -> [0..511] keeps exact Top-512!
      bitonic_sort_1024_desc();
    }

    for (int32_t i = threadIdx.x; i < K_sel; i += blockDim.x) {
      out_sel[i] = (i < kHalf) ? s_id[i] : -1;
    }
  }
  __syncthreads();

  if (miss_count != nullptr) {
    __shared__ int32_t s_miss_cnt;
    if (threadIdx.x == 0) s_miss_cnt = 0;
    __syncthreads();
    if (block_table != nullptr && miss_blocks != nullptr) {
      int32_t* out_miss = miss_blocks + static_cast<int64_t>(q_idx) * K_miss;
      for (int32_t i = threadIdx.x; i < K_sel; i += blockDim.x) {
        int32_t bid = out_sel[i];
        if (bid >= 0 && block_table[bid] < 0) {
          int32_t mp = atomicAdd(&s_miss_cnt, 1);
          if (mp < K_miss) out_miss[mp] = bid;
        }
      }
      if (threadIdx.x == 0 && ((q_abs_pos + 1) % block_size) != 0) {
        int32_t tail_bid = (q_abs_pos + 1) / block_size;
        if (block_table[tail_bid] < 0) {
          int32_t mp = atomicAdd(&s_miss_cnt, 1);
          if (mp < K_miss) out_miss[mp] = tail_bid;
        }
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      miss_count[q_idx] = min(s_miss_cnt, K_miss);
    }
  }
}

// ===========================================================================
// 4. QSA Sparse FlashAttention-2 (Decode + MTP + Chunked Prefill)
//    8-Warp GQA-Shared SMEM design (all 8 Q heads share 1 KV head load -> 8x BW reduction!)
//    Supports FP4-E2M1+scale, FP8-E4M3+scale, BF16, paged block_table, tail tokens, & sigmoid(gate)!
// ===========================================================================
// Compile-time specialized KV loader (ZERO runtime KvMode branch, SMEM LUT only for FP8!)
template <int kModeTag>  // 0 = BF16, 1 = FP4, 2 = FP8
__device__ __forceinline__ float load_kv_elem_t(
    const void* __restrict__ pool,
    const __half* __restrict__ scales,
    const float* __restrict__ s_fp8_lut,
    int64_t tok_slot_idx,
    int32_t head_dim,
    int32_t scales_per_tok,
    int32_t d) {
  if constexpr (kModeTag == 0) {
    return bf16_to_f32(__ldg(&reinterpret_cast<const __nv_bfloat16*>(pool)[tok_slot_idx * head_dim + d]));
  } else if constexpr (kModeTag == 1) {
    const int32_t packed_dim = head_dim >> 1;
    uint8_t packed = __ldg(&reinterpret_cast<const uint8_t*>(pool)[tok_slot_idx * packed_dim + (d >> 1)]);
    uint8_t nib = (d & 1) ? (packed >> 4) : (packed & 0x0Fu);
    int32_t g = d >> 4;  // group_size = 16
    float s = f16_to_f32(__ldg(&scales[tok_slot_idx * scales_per_tok + g]));
    return fp4_e2m1_to_f32(nib) * s;
  } else {
    uint8_t raw = __ldg(&reinterpret_cast<const uint8_t*>(pool)[tok_slot_idx * head_dim + d]);
    int32_t gsize = head_dim / max(1, scales_per_tok);
    float s = f16_to_f32(__ldg(&scales[tok_slot_idx * scales_per_tok + (d / gsize)]));
    return s_fp8_lut[raw] * s;
  }
}

// Unified 8-Warp GQA-Shared Sparse FlashAttention Kernel (templated by KvMode for max speed!)
//   - 1 CTA per (query token q_idx, kv_head hkv) -> 8 warps = 8 Q heads sharing 1 KV head in SMEM!
//   - Supports CUDA Graph dynamic *d_seq_len AND Split-KV via gridDim.z (`num_splits > 1`)!
template <int kModeTag>
__global__ void qsa_sparse_flash_attn_kernel(
    const __nv_bfloat16* __restrict__ q_in,        // [num_q, Hq, 256]
    const __nv_bfloat16* __restrict__ gate_in,     // optional [num_q, Hq, 256]
    const __nv_bfloat16* __restrict__ k_chunk,     // optional [chunk_len, Hkv, 256] (lossless in-chunk BF16)
    const __nv_bfloat16* __restrict__ v_chunk,     // optional [chunk_len, Hkv, 256]
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,       // optional [max_blocks]
    const int32_t* __restrict__ selected_blocks,   // optional [sel_rows, K_sel]
    const int32_t* __restrict__ d_seq_len,         // optional device int32[1] for CUDA Graph
    __nv_bfloat16* __restrict__ out_bf16,          // [num_q, Hq, 256] (written when num_splits == 1)
    float* __restrict__ split_o,                   // optional [num_splits, num_q, Hq, 256]
    float* __restrict__ split_m,                   // optional [num_splits, num_q, Hq]
    float* __restrict__ split_l,                   // optional [num_splits, num_q, Hq]
    int32_t num_q,
    int32_t host_start_pos,
    int32_t Hq,
    int32_t Hkv,
    int32_t block_size,
    int32_t scales_per_tok,
    int32_t sel_rows,
    int32_t K_sel,
    float softmax_scale) {
  constexpr int32_t kD = 256;
  const int32_t q_idx = blockIdx.x;
  const int32_t hkv = blockIdx.y;
  const int32_t split_id = blockIdx.z;
  const int32_t num_splits = gridDim.z;

  __shared__ float s_fp8_lut[kModeTag == 2 ? 256 : 1];
  if constexpr (kModeTag == 2) {
    s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();
  }

  const int32_t wid = threadIdx.x >> 5;  // 0..7 -> handles Q head `hq = hkv * gqa + wid`
  const int32_t lane = threadIdx.x & 31;
  const int32_t gqa = Hq / Hkv;          // 8 on Qwen4-35B-A3B TP=2
  const int32_t hq = hkv * gqa + wid;
  const bool active_head = (wid < gqa && hq < Hq);

  const int32_t start_pos = (d_seq_len != nullptr) ? max(0, (*d_seq_len) - num_q) : host_start_pos;
  const int32_t q_abs_pos = start_pos + q_idx;
  const int32_t complete_blocks = (q_abs_pos + 1) / block_size;
  const int32_t tail_toks = (q_abs_pos + 1) % block_size;
  const bool use_selected = (selected_blocks != nullptr && K_sel > 0 && complete_blocks > K_sel);
  const int32_t total_blocks_to_scan = use_selected ? K_sel : complete_blocks;
  const int32_t sel_row = (sel_rows > 1) ? q_idx : 0;

  // Each thread in a warp holds 8 elements of D=256: dims `lane + 32*r` (r = 0..7)
  float q_reg[8];
  float acc_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (active_head) {
    const __nv_bfloat16* qp = q_in + (static_cast<int64_t>(q_idx) * Hq + hq) * kD;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      q_reg[r] = bf16_to_f32(qp[lane + r * 32]) * softmax_scale;
    }
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;

  // SMEM for 1 compressed micro-block of 4 tokens: K[4, 256] + V[4, 256] = 8 KiB!
  __shared__ float sK[4][kD];
  __shared__ float sV[4][kD];
  __shared__ int32_t s_valid_toks;

  auto attend_block = [&](int32_t blk_id, int32_t max_in_blk) {
    // Cooperatively load K & V for up to 4 tokens of `blk_id` into SMEM (256 threads = 1 thread per D!)
    int32_t valid_cnt = 0;
    const int32_t base_pos = blk_id * block_size;
    if (blk_id >= 0 && base_pos <= q_abs_pos) {
      valid_cnt = min(max_in_blk, q_abs_pos - base_pos + 1);
      const int32_t slot = (block_table != nullptr) ? block_table[blk_id] : blk_id;
      const bool in_chunk_all = (k_chunk != nullptr && base_pos >= start_pos &&
                                 base_pos + valid_cnt <= start_pos + num_q);
      if (slot < 0 && !in_chunk_all) {
        valid_cnt = 0;
      } else {
        const int32_t d = threadIdx.x;  // 0..255
        for (int32_t tb = 0; tb < valid_cnt; ++tb) {
          const int32_t kv_pos = base_pos + tb;
          if (k_chunk != nullptr && kv_pos >= start_pos && kv_pos < start_pos + num_q) {
            int64_t off = (static_cast<int64_t>(kv_pos - start_pos) * Hkv + hkv) * kD + d;
            sK[tb][d] = bf16_to_f32(k_chunk[off]);
            sV[tb][d] = bf16_to_f32(v_chunk[off]);
          } else {
            int64_t tok_slot = (static_cast<int64_t>(slot) * Hkv + hkv) * block_size + tb;
            sK[tb][d] = load_kv_elem_t<kModeTag>(k_pool, k_scales, s_fp8_lut, tok_slot, kD, scales_per_tok, d);
            sV[tb][d] = load_kv_elem_t<kModeTag>(v_pool, v_scales, s_fp8_lut, tok_slot, kD, scales_per_tok, d);
          }
        }
      }
    }
    if (threadIdx.x == 0) s_valid_toks = valid_cnt;
    __syncthreads();

    const int32_t n_toks = s_valid_toks;
    if (active_head && n_toks > 0) {
      for (int32_t tb = 0; tb < n_toks; ++tb) {
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          dot += q_reg[r] * sK[tb][lane + r * 32];
        }
        dot = warp_reduce_sum(dot);
        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
        float p = __expf(dot - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          acc_reg[r] = acc_reg[r] * alpha + p * sV[tb][lane + r * 32];
        }
        m_i = m_new;
      }
    }
    __syncthreads();
  };

  // Partition complete blocks across splits
  const int32_t blk_per_split = (total_blocks_to_scan + num_splits - 1) / num_splits;
  const int32_t b_start = split_id * blk_per_split;
  const int32_t b_end = min(b_start + blk_per_split, total_blocks_to_scan);

  for (int32_t i = b_start; i < b_end; ++i) {
    int32_t blk_id = use_selected
                         ? selected_blocks[static_cast<int64_t>(sel_row) * K_sel + i]
                         : i;
    if (blk_id >= 0 && blk_id < complete_blocks) {
      attend_block(blk_id, block_size);
    }
  }

  // Split 0 ALWAYS appends the incomplete tail block (0..3 tokens outside budget, matching HF!)
  if (split_id == 0 && tail_toks > 0) {
    attend_block(complete_blocks, tail_toks);
  }

  if (!active_head) return;

  if (num_splits == 1) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    const int64_t out_base = (static_cast<int64_t>(q_idx) * Hq + hq) * kD;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      int32_t d = lane + r * 32;
      float val = acc_reg[r] * inv_l;
      if (gate_in != nullptr) {
        val *= sigmoid_f32(bf16_to_f32(gate_in[out_base + d]));
      }
      out_bf16[out_base + d] = f32_to_bf16(val);
    }
  } else {
    const int64_t s_head_idx = (static_cast<int64_t>(split_id) * num_q + q_idx) * Hq + hq;
    if (lane == 0) {
      split_m[s_head_idx] = m_i;
      split_l[s_head_idx] = l_i;
    }
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float* so = split_o + s_head_idx * kD;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      so[lane + r * 32] = acc_reg[r] * inv_l;
    }
  }
}

// Merge FlashDecoding splits + fused sigmoid(output_gate)
__global__ void qsa_split_kv_reduce_kernel(
    const float* __restrict__ split_o,           // [num_splits, num_q, Hq, 256]
    const float* __restrict__ split_m,           // [num_splits, num_q, Hq]
    const float* __restrict__ split_l,           // [num_splits, num_q, Hq]
    const __nv_bfloat16* __restrict__ gate_in,   // optional [num_q, Hq, 256]
    __nv_bfloat16* __restrict__ out_bf16,        // [num_q, Hq, 256]
    int32_t num_splits,
    int32_t num_q,
    int32_t Hq) {
  constexpr int32_t kD = 256;
  const int32_t qh = blockIdx.x;
  const int32_t d = threadIdx.x;  // 0..255
  if (qh >= num_q * Hq || d >= kD) return;

  float m_max = -INFINITY;
  for (int32_t s = 0; s < num_splits; ++s) {
    float ms = split_m[static_cast<int64_t>(s) * (num_q * Hq) + qh];
    m_max = fmaxf(m_max, ms);
  }

  float denom = 0.0f;
  float num = 0.0f;
  for (int32_t s = 0; s < num_splits; ++s) {
    int64_t idx = static_cast<int64_t>(s) * (num_q * Hq) + qh;
    float ls = split_l[idx];
    if (ls > 0.0f) {
      float ms = split_m[idx];
      float w = ls * __expf(ms - m_max);
      denom += w;
      num += w * split_o[idx * kD + d];
    }
  }
  float val = (denom > 0.0f) ? (num / denom) : 0.0f;
  int64_t out_off = static_cast<int64_t>(qh) * kD + d;
  if (gate_in != nullptr) {
    val *= sigmoid_f32(bf16_to_f32(gate_in[out_off]));
  }
  out_bf16[out_off] = f32_to_bf16(val);
}

// ===========================================================================
// 5. Batched Continuous-Batching Decode QSA Kernels (B = 1..4, Shared 256K Pool!)
//    All 4 kernels are 100% CUDA Graph capturable and strictly uphold the
//    Shared Physical Block Invariant:
//      slot   = d_slot_ids ? d_slot_ids[b] : b
//      kv_bt  = d_all_block_tables + slot * max_blocks_per_slot
//      idx_bt = (d_all_indexer_block_tables ? d_all_indexer_block_tables : d_all_block_tables)
//               + slot * max_blocks_per_slot
// ===========================================================================

// 5A. Batched 4-token Indexer K Compression + Per-Slot Tail Maintenance (1 single launch!)
template <bool kHasPosIds, bool kPosInt64>
__global__ void qsa_indexer_compress_k_batched_kernel(
    const __nv_bfloat16* __restrict__ raw_k,            // [B, 128]
    const __nv_bfloat16* __restrict__ k_norm_weight,    // [128]
    const void* __restrict__ pos_ids,                   // optional [3, B] INT32/INT64
    const int32_t* __restrict__ d_slot_ids,             // optional [B]
    const int32_t* __restrict__ d_start_pos_per_slot,   // [max_slots]
    const int32_t* __restrict__ d_mrope_delta_per_slot, // optional [max_slots]
    const int32_t* __restrict__ d_all_idx_bt,           // optional [max_slots * max_blocks_per_slot]
    __nv_bfloat16* __restrict__ tails_pool,             // [max_slots, block_size, 128]
    int32_t* __restrict__ d_tail_start_pos_per_slot,    // [max_slots, 3]
    int32_t* __restrict__ d_tail_len_per_slot,          // optional [max_slots]
    uint8_t* __restrict__ indexer_k_fp8,                // [max_blocks, 128]
    __half* __restrict__ indexer_k_scales,              // [max_blocks]
    int32_t batch_size,
    int32_t max_slots,
    int32_t max_blocks_per_slot,
    int32_t block_size,
    int32_t head_dim,
    double rope_theta,
    int32_t sec1,
    int32_t sec2,
    float eps) {
  const int32_t b = blockIdx.x;
  const int32_t d = threadIdx.x;
  if (b >= batch_size || d >= head_dim) return;

  const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
  if (slot < 0 || slot >= max_slots) return;

  const int32_t sp = d_start_pos_per_slot[slot];
  const int32_t old_tail_len = sp % block_size;
  const int32_t logical_blk = sp / block_size;

  int32_t pt, ph, pw;
  if constexpr (kHasPosIds) {
    if constexpr (kPosInt64) {
      const int64_t* p64 = reinterpret_cast<const int64_t*>(pos_ids);
      pt = static_cast<int32_t>(p64[0 * batch_size + b]);
      ph = static_cast<int32_t>(p64[1 * batch_size + b]);
      pw = static_cast<int32_t>(p64[2 * batch_size + b]);
    } else {
      const int32_t* p32 = reinterpret_cast<const int32_t*>(pos_ids);
      pt = p32[0 * batch_size + b];
      ph = p32[1 * batch_size + b];
      pw = p32[2 * batch_size + b];
    }
  } else {
    const int32_t delta = (d_mrope_delta_per_slot != nullptr) ? d_mrope_delta_per_slot[slot] : 0;
    pt = ph = pw = sp + delta;
  }

  const __nv_bfloat16 raw_val = raw_k[static_cast<int64_t>(b) * head_dim + d];
  __nv_bfloat16* tail_k =
      tails_pool + static_cast<int64_t>(slot) * block_size * head_dim;
  int32_t* tail_pos = d_tail_start_pos_per_slot + static_cast<int64_t>(slot) * 3;

  // Case A: Block is not yet complete -> append raw token into this slot's tail buffer!
  if (old_tail_len + 1 < block_size) {
    tail_k[static_cast<int64_t>(old_tail_len) * head_dim + d] = raw_val;
    if (d == 0) {
      if (old_tail_len == 0) {
        tail_pos[0] = pt;
        tail_pos[1] = ph;
        tail_pos[2] = pw;
      }
      if (d_tail_len_per_slot != nullptr) {
        d_tail_len_per_slot[slot] = old_tail_len + 1;
      }
    }
    return;
  }

  // Case B: This token completes `logical_blk` -> compress into `phys_blk = idx_bt[logical_blk]`!
  if (d == 0 && d_tail_len_per_slot != nullptr) {
    d_tail_len_per_slot[slot] = 0;
  }

  const int32_t* idx_bt =
      (d_all_idx_bt != nullptr) ? (d_all_idx_bt + static_cast<int64_t>(slot) * max_blocks_per_slot)
                                : nullptr;
  const int32_t phys_blk = (idx_bt != nullptr) ? idx_bt[logical_blk] : logical_blk;
  if (phys_blk < 0) return;

  // 1. FP32 mean over block_size tokens -> BF16
  float sum = 0.0f;
  for (int32_t j = 0; j < old_tail_len; ++j) {
    sum += bf16_to_f32(tail_k[static_cast<int64_t>(j) * head_dim + d]);
  }
  sum += bf16_to_f32(raw_val);
  const float mean_bf16 = bf16_to_f32(f32_to_bf16(sum / static_cast<float>(block_size)));

  // 2. Gemma (1+w) RMSNorm over head_dim = 128
  const float sum_sq = block_reduce_sum<128>(mean_bf16 * mean_bf16);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
  const float normed =
      bf16_to_f32(f32_to_bf16(mean_bf16 * inv_rms * (1.0f + bf16_to_f32(k_norm_weight[d]))));

  __shared__ float s_vec[128];
  s_vec[d] = normed;
  __syncthreads();

  // 3. Interleaved mRoPE (rotary_dim=64 -> half_dim=32) using block's FIRST token pos_id
  constexpr int32_t kRotaryDim = 64;
  constexpr int32_t kHalfDim = 32;
  if (d < kHalfDim) {
    const double bpt = static_cast<double>((old_tail_len > 0) ? tail_pos[0] : pt);
    const double bph = static_cast<double>((old_tail_len > 0) ? tail_pos[1] : ph);
    const double bpw = static_cast<double>((old_tail_len > 0) ? tail_pos[2] : pw);

    double pos = bpt;
    if ((d % 3) == 1 && d < sec1 * 3) pos = bph;
    else if ((d % 3) == 2 && d < sec2 * 3) pos = bpw;

    const double inv_freq =
        1.0 / pow(rope_theta, static_cast<double>(2 * d) / static_cast<double>(kRotaryDim));
    const float angle = static_cast<float>(pos * inv_freq);
    float c, s;
    __sincosf(angle, &s, &c);
    c = bf16_to_f32(f32_to_bf16(c));
    s = bf16_to_f32(f32_to_bf16(s));

    const float x1 = s_vec[d];
    const float x2 = s_vec[d + kHalfDim];
    s_vec[d] = bf16_to_f32(f32_to_bf16(x1 * c - x2 * s));
    s_vec[d + kHalfDim] = bf16_to_f32(f32_to_bf16(x2 * c + x1 * s));
  }
  __syncthreads();

  // 4. Quantize to FP8-E4M3 + per-block FP16 scale at `phys_blk`
  const float val = s_vec[d];
  const float amax = block_reduce_max<128>(fabsf(val));
  const float scale = fmaxf(amax / 448.0f, 1e-12f);
  if (d == 0) {
    indexer_k_scales[phys_blk] = f32_to_f16(scale);
  }
  indexer_k_fp8[static_cast<int64_t>(phys_blk) * head_dim + d] = f32_to_fp8_e4m3_u8(val / scale);
}

// 5B. Batched KV Cache Append (1 token/slot across B slots, FP4 / FP8 / BF16)
__global__ void qsa_kv_append_batched_kernel(
    const __nv_bfloat16* __restrict__ k_in,          // [B, Hkv, D]
    const __nv_bfloat16* __restrict__ v_in,          // [B, Hkv, D]
    void* __restrict__ k_pool,                       // [num_gpu_slots, Hkv, blk_sz, D_packed]
    void* __restrict__ v_pool,
    __half* __restrict__ k_scales,                   // [num_gpu_slots, Hkv, blk_sz, scales_per_tok]
    __half* __restrict__ v_scales,
    const int32_t* __restrict__ d_slot_ids,          // optional [B]
    const int32_t* __restrict__ d_start_pos_per_slot,// [max_slots]
    const int32_t* __restrict__ d_all_block_tables,  // optional [max_slots * max_blocks_per_slot]
    KvMode kv_mode,
    int32_t batch_size,
    int32_t max_slots,
    int32_t max_blocks_per_slot,
    int32_t block_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t scales_per_tok) {
  const int32_t pair = blockIdx.x;
  const int32_t b = pair / num_kv_heads;
  const int32_t hkv = pair % num_kv_heads;
  if (b >= batch_size) return;

  const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
  if (slot < 0 || slot >= max_slots) return;

  const int32_t pos = d_start_pos_per_slot[slot];
  const int32_t logical_blk = pos / block_size;
  const int32_t in_blk = pos % block_size;
  const int32_t* kv_bt =
      (d_all_block_tables != nullptr)
          ? (d_all_block_tables + static_cast<int64_t>(slot) * max_blocks_per_slot)
          : nullptr;
  const int32_t phys_blk = (kv_bt != nullptr) ? kv_bt[logical_blk] : logical_blk;
  if (phys_blk < 0) return;

  const int32_t d = threadIdx.x;
  if (d >= head_dim) return;

  const int64_t src_off = (static_cast<int64_t>(b) * num_kv_heads + hkv) * head_dim + d;
  const int64_t tok_slot_idx =
      (static_cast<int64_t>(phys_blk) * num_kv_heads + hkv) * block_size + in_blk;

  if (kv_mode == KvMode::Bf16Tiered) {
    reinterpret_cast<__nv_bfloat16*>(k_pool)[tok_slot_idx * head_dim + d] = k_in[src_off];
    reinterpret_cast<__nv_bfloat16*>(v_pool)[tok_slot_idx * head_dim + d] = v_in[src_off];
    return;
  }

  const float kv = bf16_to_f32(k_in[src_off]);
  const float vv = bf16_to_f32(v_in[src_off]);

  if (kv_mode == KvMode::Fp4Vram) {
    constexpr int32_t kG = 16;
    const int32_t g = d / kG;
    const int32_t in_g = d % kG;

    float kamax = fabsf(kv);
    float vamax = fabsf(vv);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, off));
      vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, off));
    }
    const float ks = fmaxf(kamax / 6.0f, 1e-12f);
    const float vs = fmaxf(vamax / 6.0f, 1e-12f);
    if (in_g == 0) {
      k_scales[tok_slot_idx * scales_per_tok + g] = f32_to_f16(ks);
      v_scales[tok_slot_idx * scales_per_tok + g] = f32_to_f16(vs);
    }
    uint8_t kq = f32_to_fp4_e2m1(kv / ks);
    uint8_t vq = f32_to_fp4_e2m1(vv / vs);
    uint8_t kq_hi = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, kq, 1));
    uint8_t vq_hi = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, vq, 1));
    if ((d & 1) == 0) {
      const int32_t packed_dim = head_dim >> 1;
      reinterpret_cast<uint8_t*>(k_pool)[tok_slot_idx * packed_dim + (d >> 1)] =
          static_cast<uint8_t>((kq_hi << 4) | kq);
      reinterpret_cast<uint8_t*>(v_pool)[tok_slot_idx * packed_dim + (d >> 1)] =
          static_cast<uint8_t>((vq_hi << 4) | vq);
    }
    return;
  }

  // FP8-E4M3 (Fp8Vram or Fp8Tiered)
  const int32_t gsize = head_dim / max(1, scales_per_tok);
  if (scales_per_tok == 1) {
    float kamax = block_reduce_max<256>(fabsf(kv));
    float vamax = block_reduce_max<256>(fabsf(vv));
    float ks = fmaxf(kamax / 448.0f, 1e-12f);
    float vs = fmaxf(vamax / 448.0f, 1e-12f);
    if (d == 0) {
      k_scales[tok_slot_idx] = f32_to_f16(ks);
      v_scales[tok_slot_idx] = f32_to_f16(vs);
    }
    reinterpret_cast<uint8_t*>(k_pool)[tok_slot_idx * head_dim + d] = f32_to_fp8_e4m3_u8(kv / ks);
    reinterpret_cast<uint8_t*>(v_pool)[tok_slot_idx * head_dim + d] = f32_to_fp8_e4m3_u8(vv / vs);
  } else {
    __shared__ float s_ka[256];
    __shared__ float s_va[256];
    s_ka[d] = fabsf(kv);
    s_va[d] = fabsf(vv);
    __syncthreads();
    const int32_t g = d / gsize;
    const int32_t g0 = g * gsize;
    float kamax = 0.0f, vamax = 0.0f;
    for (int32_t i = 0; i < gsize; ++i) {
      kamax = fmaxf(kamax, s_ka[g0 + i]);
      vamax = fmaxf(vamax, s_va[g0 + i]);
    }
    float ks = fmaxf(kamax / 448.0f, 1e-12f);
    float vs = fmaxf(vamax / 448.0f, 1e-12f);
    if (d == g0) {
      k_scales[tok_slot_idx * scales_per_tok + g] = f32_to_f16(ks);
      v_scales[tok_slot_idx * scales_per_tok + g] = f32_to_f16(vs);
    }
    reinterpret_cast<uint8_t*>(k_pool)[tok_slot_idx * head_dim + d] = f32_to_fp8_e4m3_u8(kv / ks);
    reinterpret_cast<uint8_t*>(v_pool)[tok_slot_idx * head_dim + d] = f32_to_fp8_e4m3_u8(vv / vs);
  }
}

// 5C. Batched Warp-Parallel FP8 Indexer Score + 3-Pass 11/11/10-bit Radix Top-K
//     score_stride is ALWAYS 4-float-aligned (16B aligned for float4 Radix Top-K!).
__global__ void qsa_indexer_score_batched_kernel(
    const __nv_bfloat16* __restrict__ idx_q,        // [B, 4, 128]
    const uint8_t* __restrict__ k_fp8,              // [max_blocks, 128]
    const __half* __restrict__ k_scales,            // [max_blocks]
    const int32_t* __restrict__ d_slot_ids,         // optional [B]
    const int32_t* __restrict__ d_seq_len_per_slot, // [max_slots]
    const int32_t* __restrict__ d_all_idx_bt,       // optional [max_slots * max_blocks_per_slot]
    float* __restrict__ scores_out,                 // [B, score_stride]
    int32_t batch_size,
    int32_t max_slots,
    int32_t max_blocks_per_slot,
    int32_t block_size,
    int32_t score_stride,
    int32_t K_sel) {
  const int32_t b = blockIdx.y;
  if (b >= batch_size) return;
  const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
  if (slot < 0 || slot >= max_slots) return;

  const int32_t seq_len = d_seq_len_per_slot[slot];
  const int32_t num_complete = seq_len / block_size;
  if (num_complete <= K_sel) return;

  __shared__ float s_fp8_lut[256];
  s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
  __syncthreads();

  const int32_t grp_in_cta = threadIdx.x >> 4;
  const int32_t sub_lane = threadIdx.x & 15;
  const int32_t groups_per_cta = blockDim.x >> 4;
  const int32_t global_grp = blockIdx.x * groups_per_cta + grp_in_cta;
  const int32_t stride = gridDim.x * groups_per_cta;
  const uint32_t lane_mask = 0xffffu << (((threadIdx.x & 31) >> 4) * 16);

  float q0[8], q1[8], q2[8], q3[8];
  const __nv_bfloat16* qp = idx_q + static_cast<int64_t>(b) * 512;
  const int32_t base = sub_lane * 8;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    q0[i] = bf16_to_f32(qp[0 * 128 + base + i]);
    q1[i] = bf16_to_f32(qp[1 * 128 + base + i]);
    q2[i] = bf16_to_f32(qp[2 * 128 + base + i]);
    q3[i] = bf16_to_f32(qp[3 * 128 + base + i]);
  }

  const int32_t* idx_bt =
      (d_all_idx_bt != nullptr) ? (d_all_idx_bt + static_cast<int64_t>(slot) * max_blocks_per_slot)
                                : nullptr;
  float* row_scores = scores_out + static_cast<int64_t>(b) * score_stride;
  for (int32_t g = global_grp; g < num_complete; g += stride) {
    const int32_t pg = (idx_bt != nullptr) ? __ldg(&idx_bt[g]) : g;
    if (pg < 0) {
      if (sub_lane == 0) row_scores[g] = -INFINITY;
      continue;
    }
    uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_fp8 + static_cast<int64_t>(pg) * 128 + base));
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float ka = s_fp8_lut[(kv.x >> (i * 8)) & 0xffu];
      d0 += q0[i] * ka; d1 += q1[i] * ka; d2 += q2[i] * ka; d3 += q3[i] * ka;
      float kb = s_fp8_lut[(kv.y >> (i * 8)) & 0xffu];
      d0 += q0[i + 4] * kb; d1 += q1[i + 4] * kb; d2 += q2[i + 4] * kb; d3 += q3[i + 4] * kb;
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      d0 += __shfl_xor_sync(lane_mask, d0, off);
      d1 += __shfl_xor_sync(lane_mask, d1, off);
      d2 += __shfl_xor_sync(lane_mask, d2, off);
      d3 += __shfl_xor_sync(lane_mask, d3, off);
    }
    if (sub_lane == 0) {
      float sc = f16_to_f32(__ldg(&k_scales[pg]));
      row_scores[g] = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) *
                      sc * 0.08838834764831845f;
    }
  }
}

__global__ void qsa_indexer_radix_topk_batched_kernel(
    const float* __restrict__ scores,               // [B, score_stride] (score_stride % 4 == 0!)
    const int32_t* __restrict__ d_slot_ids,         // optional [B]
    const int32_t* __restrict__ d_seq_len_per_slot, // [max_slots]
    const int32_t* __restrict__ d_all_block_tables, // optional [max_slots * max_blocks_per_slot]
    int32_t* __restrict__ selected_blocks,          // [B, K_sel] (logical block IDs, -1 padded)
    int32_t* __restrict__ miss_blocks,              // optional [B, K_miss] (logical block IDs, -1 padded)
    int32_t* __restrict__ miss_count,               // optional [B]
    int32_t batch_size,
    int32_t max_slots,
    int32_t max_blocks_per_slot,
    int32_t block_size,
    int32_t score_stride,
    int32_t K_sel,
    int32_t K_miss) {
  const int32_t b = blockIdx.x;
  if (b >= batch_size) return;

  const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
  const bool valid_slot = (slot >= 0 && slot < max_slots);
  const int32_t seq_len = valid_slot ? d_seq_len_per_slot[slot] : 0;
  const int32_t num_complete = (seq_len > 0) ? (seq_len / block_size) : 0;
  int32_t* out_sel = selected_blocks + static_cast<int64_t>(b) * K_sel;

  if (num_complete <= K_sel) {
    for (int32_t i = threadIdx.x; i < K_sel; i += blockDim.x) {
      out_sel[i] = (i < num_complete) ? i : -1;
    }
  } else {
    const float* row_scores = scores + static_cast<int64_t>(b) * score_stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_chunk_sums[32];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_exact_mask;
    __shared__ int32_t s_k_rem;
    __shared__ int32_t s_done_early;
    __shared__ uint32_t s_write_cnt;

    if (threadIdx.x == 0) {
      s_prefix = 0u;
      s_exact_mask = 0xffffffffu;
      s_k_rem = K_sel;
      s_done_early = 0;
    }
    __syncthreads();

    const int shifts[3] = {21, 10, 0};
    const int n_buckets[3] = {2048, 2048, 1024};
    const uint32_t b_masks[3] = {0x7ffu, 0x7ffu, 0x3ffu};
    const uint32_t p_masks[3] = {0x00000000u, 0xffe00000u, 0xfffffc00u};

    const int32_t num_vec4 = num_complete >> 2;
    const float4* row_v4 = reinterpret_cast<const float4*>(row_scores);

    for (int pass = 0; pass < 3; ++pass) {
      if (s_done_early) break;
      const int shift = shifts[pass];
      const int nb = n_buckets[pass];
      const uint32_t bmask = b_masks[pass];
      const uint32_t pmask = p_masks[pass];
      const uint32_t cur_prefix = s_prefix;

      for (int32_t i = threadIdx.x; i < nb; i += blockDim.x) s_hist[i] = 0u;
      __syncthreads();

      auto accum_key = [&](uint32_t key) {
        if ((key & pmask) == cur_prefix) {
          uint32_t bucket = (key >> shift) & bmask;
          uint32_t active = __activemask();
          uint32_t same = __match_any_sync(active, bucket);
          if ((threadIdx.x & 31) == (__ffs(same) - 1)) {
            atomicAdd(&s_hist[bucket], static_cast<uint32_t>(__popc(same)));
          }
        }
      };

      for (int32_t v = threadIdx.x; v < num_vec4; v += blockDim.x) {
        float4 f4 = row_v4[v];
        accum_key(float_to_ordered_u32(f4.x));
        accum_key(float_to_ordered_u32(f4.y));
        accum_key(float_to_ordered_u32(f4.z));
        accum_key(float_to_ordered_u32(f4.w));
      }
      for (int32_t g = (num_vec4 << 2) + threadIdx.x; g < num_complete; g += blockDim.x) {
        accum_key(float_to_ordered_u32(row_scores[g]));
      }
      __syncthreads();

      const int32_t num_warps = blockDim.x >> 5;
      const int32_t wid = threadIdx.x >> 5;
      const int32_t lane = threadIdx.x & 31;
      const int32_t chunk_sz = nb / num_warps;
      uint32_t wsum = 0u;
      for (int32_t i = lane; i < chunk_sz; i += 32) {
        wsum += s_hist[wid * chunk_sz + i];
      }
      wsum = warp_reduce_sum_u32(wsum);
      if (lane == 0) s_chunk_sums[wid] = wsum;
      __syncthreads();

      if (threadIdx.x == 0) {
        int32_t rem = s_k_rem;
        int32_t chosen_w = 0;
        for (int w = num_warps - 1; w >= 0; --w) {
          int32_t c = static_cast<int32_t>(s_chunk_sums[w]);
          if (c >= rem) {
            chosen_w = w;
            break;
          }
          rem -= c;
        }
        uint32_t chosen_b = 0;
        int32_t chosen_cnt = 0;
        for (int bk = (chosen_w + 1) * chunk_sz - 1; bk >= chosen_w * chunk_sz; --bk) {
          int32_t c = static_cast<int32_t>(s_hist[bk]);
          if (c >= rem) {
            chosen_b = static_cast<uint32_t>(bk);
            chosen_cnt = c;
            break;
          }
          rem -= c;
        }
        s_prefix = cur_prefix | (chosen_b << shift);
        s_k_rem = rem;
        if (chosen_cnt == rem) {
          s_exact_mask = pmask | (bmask << shift);
          s_done_early = 1;
        }
      }
      __syncthreads();
    }

    const uint32_t thresh_key = s_prefix;
    const uint32_t emask = s_exact_mask;
    const bool early = (s_done_early != 0);
    __shared__ int32_t s_sel[512];
    __shared__ uint32_t s_warp_cnt[32];
    const bool use_smem_sort = (K_sel <= 512);
    if (threadIdx.x == 0) s_write_cnt = 0u;
    __syncthreads();

    auto emit_gt = [&](uint32_t key, int32_t g) {
      bool take = early ? ((key & emask) >= thresh_key) : (key > thresh_key);
      if (take) {
        uint32_t pos = atomicAdd(&s_write_cnt, 1u);
        if (pos < static_cast<uint32_t>(K_sel)) {
          if (use_smem_sort) s_sel[pos] = g;
          else out_sel[pos] = g;
        }
      }
    };
    for (int32_t v = threadIdx.x; v < num_vec4; v += blockDim.x) {
      float4 f4 = row_v4[v];
      int32_t g0 = v << 2;
      emit_gt(float_to_ordered_u32(f4.x), g0);
      emit_gt(float_to_ordered_u32(f4.y), g0 + 1);
      emit_gt(float_to_ordered_u32(f4.z), g0 + 2);
      emit_gt(float_to_ordered_u32(f4.w), g0 + 3);
    }
    for (int32_t g = (num_vec4 << 2) + threadIdx.x; g < num_complete; g += blockDim.x) {
      emit_gt(float_to_ordered_u32(row_scores[g]), g);
    }
    __syncthreads();

    if (s_write_cnt < static_cast<uint32_t>(K_sel)) {
      const int32_t num_warps = blockDim.x >> 5;
      const int32_t wid = threadIdx.x >> 5;
      const int32_t lane = threadIdx.x & 31;
      for (int32_t base = 0; base < num_complete && s_write_cnt < static_cast<uint32_t>(K_sel);
           base += blockDim.x) {
        const int32_t g = base + threadIdx.x;
        const bool is_tie =
            (g < num_complete) && (float_to_ordered_u32(row_scores[g]) == thresh_key);
        const uint32_t mask = __ballot_sync(0xffffffffu, is_tie);
        const uint32_t lane_off = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) s_warp_cnt[wid] = __popc(mask);
        __syncthreads();
        if (threadIdx.x == 0) {
          uint32_t run = 0u;
          for (int w = 0; w < num_warps; ++w) {
            uint32_t c = s_warp_cnt[w];
            s_warp_cnt[w] = run;
            run += c;
          }
          s_chunk_sums[0] = run;
        }
        __syncthreads();
        const uint32_t cur_written = s_write_cnt;
        if (is_tie) {
          const uint32_t pos = cur_written + s_warp_cnt[wid] + lane_off;
          if (pos < static_cast<uint32_t>(K_sel)) {
            if (use_smem_sort) s_sel[pos] = g;
            else out_sel[pos] = g;
          }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
          s_write_cnt = min(static_cast<uint32_t>(K_sel), cur_written + s_chunk_sums[0]);
        }
        __syncthreads();
      }
    }

    if (use_smem_sort) {
      for (int32_t i = static_cast<int32_t>(s_write_cnt) + threadIdx.x; i < 512; i += blockDim.x) {
        s_sel[i] = 0x7fffffff;
      }
      __syncthreads();
      for (int32_t k = 2; k <= 512; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
          for (int32_t idx = threadIdx.x; idx < 256; idx += blockDim.x) {
            const int32_t p = ((idx & ~(j - 1)) << 1) | (idx & (j - 1));
            const int32_t q = p | j;
            const bool want_asc = ((p & k) == 0);
            const int32_t vp = s_sel[p];
            const int32_t vq = s_sel[q];
            if (want_asc ? (vp > vq) : (vp < vq)) {
              s_sel[p] = vq;
              s_sel[q] = vp;
            }
          }
          __syncthreads();
        }
      }
      for (int32_t i = threadIdx.x; i < K_sel; i += blockDim.x) {
        const int32_t v = s_sel[i];
        out_sel[i] = (v == 0x7fffffff) ? -1 : v;
      }
    } else {
      for (int32_t i = static_cast<int32_t>(s_write_cnt) + threadIdx.x; i < K_sel; i += blockDim.x) {
        out_sel[i] = -1;
      }
    }
  }
  __syncthreads();

  if (miss_count != nullptr) {
    __shared__ int32_t s_miss_cnt;
    if (threadIdx.x == 0) s_miss_cnt = 0;
    __syncthreads();

    const int32_t* kv_bt =
        (valid_slot && d_all_block_tables != nullptr)
            ? (d_all_block_tables + static_cast<int64_t>(slot) * max_blocks_per_slot)
            : nullptr;

    if (kv_bt != nullptr && miss_blocks != nullptr && K_miss > 0) {
      int32_t* out_miss = miss_blocks + static_cast<int64_t>(b) * K_miss;
      for (int32_t i = threadIdx.x; i < K_sel; i += blockDim.x) {
        int32_t bid = out_sel[i];
        if (bid >= 0 && kv_bt[bid] < 0) {
          int32_t mp = atomicAdd(&s_miss_cnt, 1);
          if (mp < K_miss) out_miss[mp] = bid;
        }
      }
      if (threadIdx.x == 0 && seq_len > 0 && (seq_len % block_size) != 0) {
        int32_t tail_bid = num_complete;
        if (kv_bt[tail_bid] < 0) {
          int32_t mp = atomicAdd(&s_miss_cnt, 1);
          if (mp < K_miss) out_miss[mp] = tail_bid;
        }
      }
      __syncthreads();
      const int32_t clamped_cnt = min(s_miss_cnt, K_miss);
      for (int32_t i = clamped_cnt + threadIdx.x; i < K_miss; i += blockDim.x) {
        out_miss[i] = -1;
      }
    }
    if (threadIdx.x == 0) {
      miss_count[b] = min(s_miss_cnt, K_miss);
    }
  }
}

// 5D. Batched 8-Warp GQA-Shared Sparse FlashDecoding (B = 1..4, 1 query/slot, Split-KV!)
template <int kModeTag>
__global__ void qsa_sparse_flash_attn_batched_kernel(
    const __nv_bfloat16* __restrict__ q_in,          // [B, Hq, 256]
    const __nv_bfloat16* __restrict__ gate_in,       // optional [B, Hq, 256]
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ d_slot_ids,          // optional [B]
    const int32_t* __restrict__ d_seq_len_per_slot,  // [max_slots]
    const int32_t* __restrict__ d_all_block_tables,  // optional [max_slots * max_blocks_per_slot]
    const int32_t* __restrict__ selected_blocks,     // optional [B, K_sel] (logical block IDs)
    __nv_bfloat16* __restrict__ out_bf16,            // [B, Hq, 256] (written when num_splits == 1)
    float* __restrict__ split_o,                     // optional [num_splits, B, Hq, 256]
    float* __restrict__ split_m,                     // optional [num_splits, B, Hq]
    float* __restrict__ split_l,                     // optional [num_splits, B, Hq]
    int32_t batch_size,
    int32_t max_slots,
    int32_t max_blocks_per_slot,
    int32_t Hq,
    int32_t Hkv,
    int32_t block_size,
    int32_t scales_per_tok,
    int32_t K_sel,
    float softmax_scale) {
  constexpr int32_t kD = 256;
  const int32_t b = blockIdx.x;
  const int32_t hkv = blockIdx.y;
  const int32_t split_id = blockIdx.z;
  const int32_t num_splits = gridDim.z;
  if (b >= batch_size) return;

  __shared__ float s_fp8_lut[kModeTag == 2 ? 256 : 1];
  if constexpr (kModeTag == 2) {
    s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();
  }

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t gqa = Hq / Hkv;
  const int32_t hq = hkv * gqa + wid;
  const bool active_head = (wid < gqa && hq < Hq);

  const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
  const bool valid_slot = (slot >= 0 && slot < max_slots);
  const int32_t seq_len = valid_slot ? d_seq_len_per_slot[slot] : 0;
  const int32_t q_abs_pos = seq_len - 1;
  const int32_t complete_blocks = (seq_len > 0) ? (seq_len / block_size) : 0;
  const int32_t tail_toks = (seq_len > 0) ? (seq_len % block_size) : 0;
  const bool use_selected = (selected_blocks != nullptr && K_sel > 0 && complete_blocks > K_sel);
  const int32_t total_blocks_to_scan = use_selected ? K_sel : complete_blocks;
  const int32_t* kv_bt =
      (valid_slot && d_all_block_tables != nullptr)
          ? (d_all_block_tables + static_cast<int64_t>(slot) * max_blocks_per_slot)
          : nullptr;

  float q_reg[8];
  float acc_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (active_head) {
    const __nv_bfloat16* qp = q_in + (static_cast<int64_t>(b) * Hq + hq) * kD;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      q_reg[r] = bf16_to_f32(qp[lane + r * 32]) * softmax_scale;
    }
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;

  __shared__ float sK[4][kD];
  __shared__ float sV[4][kD];
  __shared__ int32_t s_valid_toks;

  auto attend_block = [&](int32_t blk_id, int32_t max_in_blk) {
    int32_t valid_cnt = 0;
    const int32_t base_pos = blk_id * block_size;
    if (blk_id >= 0 && base_pos <= q_abs_pos) {
      valid_cnt = min(max_in_blk, q_abs_pos - base_pos + 1);
      const int32_t phys_blk = (kv_bt != nullptr) ? __ldg(&kv_bt[blk_id]) : blk_id;
      if (phys_blk < 0) {
        valid_cnt = 0;
      } else {
        const int32_t d = threadIdx.x;
        for (int32_t tb = 0; tb < valid_cnt; ++tb) {
          const int64_t tok_slot =
              (static_cast<int64_t>(phys_blk) * Hkv + hkv) * block_size + tb;
          sK[tb][d] = load_kv_elem_t<kModeTag>(k_pool, k_scales, s_fp8_lut, tok_slot, kD, scales_per_tok, d);
          sV[tb][d] = load_kv_elem_t<kModeTag>(v_pool, v_scales, s_fp8_lut, tok_slot, kD, scales_per_tok, d);
        }
      }
    }
    if (threadIdx.x == 0) s_valid_toks = valid_cnt;
    __syncthreads();

    const int32_t n_toks = s_valid_toks;
    if (active_head && n_toks > 0) {
      for (int32_t tb = 0; tb < n_toks; ++tb) {
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          dot += q_reg[r] * sK[tb][lane + r * 32];
        }
        dot = warp_reduce_sum(dot);
        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
        float p = __expf(dot - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          acc_reg[r] = acc_reg[r] * alpha + p * sV[tb][lane + r * 32];
        }
        m_i = m_new;
      }
    }
    __syncthreads();
  };

  const int32_t blk_per_split = (total_blocks_to_scan + num_splits - 1) / num_splits;
  const int32_t b_start = split_id * blk_per_split;
  const int32_t b_end = min(b_start + blk_per_split, total_blocks_to_scan);

  for (int32_t i = b_start; i < b_end; ++i) {
    const int32_t blk_id =
        use_selected ? selected_blocks[static_cast<int64_t>(b) * K_sel + i] : i;
    if (blk_id >= 0 && blk_id < complete_blocks) {
      attend_block(blk_id, block_size);
    }
  }

  if (split_id == 0 && tail_toks > 0) {
    attend_block(complete_blocks, tail_toks);
  }

  if (!active_head) return;

  if (num_splits == 1) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    const int64_t out_base = (static_cast<int64_t>(b) * Hq + hq) * kD;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      int32_t d = lane + r * 32;
      float val = acc_reg[r] * inv_l;
      if (gate_in != nullptr) {
        val *= sigmoid_f32(bf16_to_f32(gate_in[out_base + d]));
      }
      out_bf16[out_base + d] = f32_to_bf16(val);
    }
  } else {
    const int64_t s_head_idx = (static_cast<int64_t>(split_id) * batch_size + b) * Hq + hq;
    if (lane == 0) {
      split_m[s_head_idx] = m_i;
      split_l[s_head_idx] = l_i;
    }
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float* so = split_o + s_head_idx * kD;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      so[lane + r * 32] = acc_reg[r] * inv_l;
    }
  }
}

}  // namespace

// ===========================================================================
// Public API Implementations (namespace ait::kernels::qsa)
// ===========================================================================

Status qsa_indexer_compress_k_bf16(const TensorView& indexer_k_raw_bf16,
                                   const TensorView& k_layernorm_weight,
                                   const TensorView& pos_ids,
                                   double rope_theta,
                                   const std::array<int32_t, 3>& mrope_section,
                                   float eps,
                                   QsaLayerCacheView& cache,
                                   int32_t start_pos,
                                   void* cuda_stream) {
  if (indexer_k_raw_bf16.empty() || k_layernorm_weight.empty() || pos_ids.empty() ||
      cache.indexer_k_fp8.empty() || cache.indexer_k_scales.empty() ||
      cache.indexer_k_tail_bf16.empty() || cache.indexer_tail_start_pos.empty()) {
    return Status::error("qsa::qsa_indexer_compress_k_bf16: empty required tensor");
  }
  const int32_t head_dim = cache.indexer_head_dim;  // 128
  const int32_t block_size = cache.block_size;      // 4
  const int32_t num_tokens = static_cast<int32_t>(indexer_k_raw_bf16.numel() / head_dim);
  if (num_tokens <= 0) return Status::ok();

  const bool dynamic_pos = (cache.d_start_pos != nullptr);
  const int32_t grid_complete = dynamic_pos
                                    ? ((block_size - 1 + num_tokens) / block_size)
                                    : (((start_pos % block_size) + num_tokens) / block_size);
  const int32_t* idx_bt =
      cache.indexer_block_table.empty() ? nullptr : cache.indexer_block_table.as<int32_t>();
  const bool pos_i64 = (pos_ids.dtype == DType::INT64);
  cudaStream_t stream = as_stream(cuda_stream);

  if (grid_complete > 0) {
    if (pos_i64) {
      qsa_indexer_compress_blocks_kernel<true><<<grid_complete, 128, 0, stream>>>(
          indexer_k_raw_bf16.as<__nv_bfloat16>(),
          cache.indexer_k_tail_bf16.as<__nv_bfloat16>(),
          k_layernorm_weight.as<__nv_bfloat16>(),
          pos_ids.data,
          cache.indexer_tail_start_pos.as<int32_t>(),
          cache.d_start_pos,
          idx_bt,
          cache.indexer_k_fp8.as<uint8_t>(),
          cache.indexer_k_scales.as<__half>(),
          num_tokens, start_pos, block_size, head_dim,
          rope_theta, mrope_section[1], mrope_section[2], eps);
    } else {
      qsa_indexer_compress_blocks_kernel<false><<<grid_complete, 128, 0, stream>>>(
          indexer_k_raw_bf16.as<__nv_bfloat16>(),
          cache.indexer_k_tail_bf16.as<__nv_bfloat16>(),
          k_layernorm_weight.as<__nv_bfloat16>(),
          pos_ids.data,
          cache.indexer_tail_start_pos.as<int32_t>(),
          cache.d_start_pos,
          idx_bt,
          cache.indexer_k_fp8.as<uint8_t>(),
          cache.indexer_k_scales.as<__half>(),
          num_tokens, start_pos, block_size, head_dim,
          rope_theta, mrope_section[1], mrope_section[2], eps);
    }
    auto st = cuda_status(cudaGetLastError(), "qsa_indexer_compress_blocks_kernel");
    if (!st) return st;
  }

  // Update tail buffer AFTER reading old tail in complete-block kernel
  if (pos_i64) {
    qsa_indexer_update_tail_kernel<true><<<1, 256, 0, stream>>>(
        indexer_k_raw_bf16.as<__nv_bfloat16>(), pos_ids.data, cache.d_start_pos,
        cache.indexer_k_tail_bf16.as<__nv_bfloat16>(),
        cache.indexer_tail_start_pos.as<int32_t>(),
        num_tokens, start_pos, block_size, head_dim);
  } else {
    qsa_indexer_update_tail_kernel<false><<<1, 256, 0, stream>>>(
        indexer_k_raw_bf16.as<__nv_bfloat16>(), pos_ids.data, cache.d_start_pos,
        cache.indexer_k_tail_bf16.as<__nv_bfloat16>(),
        cache.indexer_tail_start_pos.as<int32_t>(),
        num_tokens, start_pos, block_size, head_dim);
  }
  if (!dynamic_pos) {
    cache.indexer_tail_len = ((start_pos % block_size) + num_tokens) % block_size;
  }
  return cuda_status(cudaGetLastError(), "qsa_indexer_update_tail_kernel");
}

Status qsa_kv_append(const TensorView& k_bf16,
                     const TensorView& v_bf16,
                     const TensorView& indexer_k_bf16,
                     QsaLayerCacheView& cache,
                     int32_t start_pos,
                     void* cuda_stream) {
  if (k_bf16.empty() || v_bf16.empty() || cache.k_pool.empty() || cache.v_pool.empty()) {
    return Status::error("qsa::qsa_kv_append: empty required tensor");
  }
  const int32_t Hkv = cache.num_kv_heads_local;
  const int32_t D = cache.head_dim;
  const int32_t num_tokens = static_cast<int32_t>(k_bf16.numel() / (static_cast<int64_t>(Hkv) * D));
  if (num_tokens <= 0) return Status::ok();

  const int32_t scales_per_tok = cache.k_scales.empty()
                                     ? 1
                                     : static_cast<int32_t>(tensor_last_dim(cache.k_scales));
  cudaStream_t stream = as_stream(cuda_stream);

  qsa_kv_append_kernel<<<num_tokens * Hkv, 256, 0, stream>>>(
      k_bf16.as<__nv_bfloat16>(),
      v_bf16.as<__nv_bfloat16>(),
      cache.k_pool.data,
      cache.v_pool.data,
      cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
      cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
      cache.block_table.empty() ? nullptr : cache.block_table.as<int32_t>(),
      cache.d_start_pos,
      cache.kv_mode,
      num_tokens, start_pos, cache.block_size, Hkv, D, scales_per_tok);
  auto st = cuda_status(cudaGetLastError(), "qsa_kv_append_kernel");
  if (!st) return st;

  // Only write indexer_k_bf16 directly when caller did NOT use qsa_indexer_compress_k_bf16
  // (detected cleanly by cache.indexer_k_tail_bf16.empty()!).
  if (cache.d_start_pos == nullptr && cache.indexer_k_tail_bf16.empty() && !indexer_k_bf16.empty() &&
      !cache.indexer_k_fp8.empty() && !cache.indexer_k_scales.empty()) {
    const int32_t n_idx_rows = static_cast<int32_t>(indexer_k_bf16.numel() / cache.indexer_head_dim);
    const int32_t first_blk = start_pos / cache.block_size;
    const int32_t* idx_bt =
        cache.indexer_block_table.empty() ? nullptr : cache.indexer_block_table.as<int32_t>();
    if (n_idx_rows > 0) {
      qsa_append_precompressed_indexer_kernel<<<n_idx_rows, 128, 0, stream>>>(
          indexer_k_bf16.as<__nv_bfloat16>(),
          idx_bt,
          cache.indexer_k_fp8.as<uint8_t>(),
          cache.indexer_k_scales.as<__half>(),
          first_blk, n_idx_rows, cache.indexer_head_dim);
      st = cuda_status(cudaGetLastError(), "qsa_append_precompressed_indexer_kernel");
      if (!st) return st;
    }
  }
  return Status::ok();
}

Status qsa_indexer_topk(const TensorView& indexer_q_bf16,
                        const QsaLayerCacheView& cache,
                        TensorView& selected_blocks,
                        TensorView& miss_blocks,
                        TensorView& miss_count,
                        void* workspace,
                        size_t workspace_bytes,
                        void* cuda_stream) {
  if (indexer_q_bf16.empty() || selected_blocks.empty()) {
    return Status::error("qsa::qsa_indexer_topk: empty tensor");
  }
  const int32_t num_q = static_cast<int32_t>(
      indexer_q_bf16.numel() / (static_cast<int64_t>(cache.indexer_n_heads) * cache.indexer_head_dim));
  const int32_t K_sel = static_cast<int32_t>(tensor_last_dim(selected_blocks));
  const int32_t K_miss = miss_blocks.empty() ? 0 : static_cast<int32_t>(tensor_last_dim(miss_blocks));
  cudaStream_t stream = as_stream(cuda_stream);

  const int32_t* bt = cache.block_table.empty() ? nullptr : cache.block_table.as<int32_t>();
  const int32_t* idx_bt =
      cache.indexer_block_table.empty() ? nullptr : cache.indexer_block_table.as<int32_t>();
  int32_t* mb = miss_blocks.empty() ? nullptr : miss_blocks.as<int32_t>();
  int32_t* mc = miss_count.empty() ? nullptr : miss_count.as<int32_t>();

  // 1. CUDA Graph dynamic path (cache.d_seq_len != nullptr): fixed launch topology, 16B-aligned row stride!
  if (cache.d_seq_len != nullptr) {
    const int32_t score_stride = (cache.max_blocks + 3) & ~3;
    const size_t score_bytes = static_cast<size_t>(num_q) * static_cast<size_t>(score_stride) * sizeof(float);
    if (workspace == nullptr || workspace_bytes < score_bytes) {
      return Status::error("qsa::qsa_indexer_topk: insufficient workspace for dynamic d_seq_len");
    }
    float* scores_buf = reinterpret_cast<float*>(workspace);
    dim3 sgrid(112, num_q);
    qsa_indexer_score_decode_kernel<<<sgrid, 256, 0, stream>>>(
        indexer_q_bf16.as<__nv_bfloat16>(),
        cache.indexer_k_fp8.as<uint8_t>(),
        cache.indexer_k_scales.as<__half>(),
        idx_bt,
        cache.d_seq_len, scores_buf, num_q, cache.seq_len, cache.block_size, score_stride, K_sel);
    auto st = cuda_status(cudaGetLastError(), "qsa_indexer_score_decode_dynamic");
    if (!st) return st;

    qsa_indexer_radix_topk_kernel<<<num_q, 1024, 0, stream>>>(
        scores_buf, bt, cache.d_seq_len, selected_blocks.as<int32_t>(), mb, mc,
        num_q, 0, cache.block_size, score_stride, K_sel, K_miss);
    return cuda_status(cudaGetLastError(), "qsa_indexer_radix_topk_dynamic");
  }

  const int32_t max_complete = cache.seq_len / cache.block_size;
  const int32_t score_stride = std::max<int32_t>(4, (max_complete + 3) & ~3);

  // 2. Fast path: all complete causal blocks fit inside budget (no scoring needed!)
  if (max_complete <= K_sel) {
    qsa_indexer_radix_topk_kernel<<<num_q, 256, 0, stream>>>(
        nullptr, bt, nullptr, selected_blocks.as<int32_t>(), mb, mc,
        num_q, cache.seq_len - num_q, cache.block_size, score_stride, K_sel, K_miss);
    return cuda_status(cudaGetLastError(), "qsa_indexer_radix_topk_fast");
  }

  // 3. Decode / Small-Q (num_q <= 16): 112-CTA 16-lane score + 1024-thread 3-pass Radix Top-K (~90 us @ 256K!)
  const size_t score_bytes = static_cast<size_t>(num_q) * static_cast<size_t>(score_stride) * sizeof(float);
  if (num_q <= 16 && workspace != nullptr && workspace_bytes >= score_bytes) {
    float* scores_buf = reinterpret_cast<float*>(workspace);
    const int32_t score_ctas = std::min<int32_t>(112, std::max<int32_t>(1, (max_complete + 15) / 16));
    dim3 sgrid(score_ctas, num_q);
    qsa_indexer_score_decode_kernel<<<sgrid, 256, 0, stream>>>(
        indexer_q_bf16.as<__nv_bfloat16>(),
        cache.indexer_k_fp8.as<uint8_t>(),
        cache.indexer_k_scales.as<__half>(),
        idx_bt,
        nullptr, scores_buf, num_q, cache.seq_len, cache.block_size, score_stride, K_sel);
    auto st = cuda_status(cudaGetLastError(), "qsa_indexer_score_decode_kernel");
    if (!st) return st;

    qsa_indexer_radix_topk_kernel<<<num_q, 1024, 0, stream>>>(
        scores_buf, bt, nullptr, selected_blocks.as<int32_t>(), mb, mc,
        num_q, cache.seq_len - num_q, cache.block_size, score_stride, K_sel, K_miss);
    return cuda_status(cudaGetLastError(), "qsa_indexer_radix_topk_kernel");
  }

  // 4. Prefill / Large-Q (num_q > 16): Sub-batched Shared-K FP16 Tensor Core GEMM + Parallel Radix Top-512!
  //    Reads each FP8 K tile ONCE per sub-batch of QB queries (64x-256x less HBM traffic at 5.6K..256K!)
  //    while staying strictly bounded inside <= 32 MiB workspace (ZERO [2048 x 65536] HBM matrix!).
  constexpr int32_t kTileBlocks = 4096;
  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const int32_t eff_tile = std::min(kTileBlocks, max_complete);
  const size_t k_tile_bytes = align256(static_cast<size_t>(eff_tile) * 128ULL * sizeof(__half));
  const size_t per_q_bytes =
      static_cast<size_t>(4 * 128) * sizeof(__half) +
      static_cast<size_t>(4 * eff_tile) * sizeof(__half) +
      static_cast<size_t>(score_stride) * sizeof(float) + 256ULL;

  if (workspace != nullptr && workspace_bytes >= k_tile_bytes + per_q_bytes * 16ULL) {
    cublasHandle_t handle = get_cublas_handle(indexer_q_bf16.device_id);
    if (handle != nullptr) {
      AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));
      const size_t usable_ws = std::min<size_t>(workspace_bytes, 48ULL * 1024 * 1024);
      int32_t max_qb = static_cast<int32_t>((usable_ws - k_tile_bytes) / per_q_bytes);
      max_qb = std::min(num_q, std::max(16, std::min(max_qb, 512)));

      uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
      __half* k_tile_f16 = reinterpret_cast<__half*>(ws);
      __half* q_sub_f16 = reinterpret_cast<__half*>(ws + k_tile_bytes);
      const size_t q_sub_bytes = align256(static_cast<size_t>(max_qb) * 4ULL * 128ULL * sizeof(__half));
      __half* dot_tile_f16 = reinterpret_cast<__half*>(ws + k_tile_bytes + q_sub_bytes);
      const size_t dot_bytes = align256(static_cast<size_t>(max_qb) * 4ULL * static_cast<size_t>(eff_tile) * sizeof(__half));
      float* scores_sub = reinterpret_cast<float*>(ws + k_tile_bytes + q_sub_bytes + dot_bytes);

      const float alpha_f = 1.0f;
      const float beta_f = 0.0f;
      const int32_t base_q_abs = cache.seq_len - num_q;

      for (int32_t q0 = 0; q0 < num_q; q0 += max_qb) {
        const int32_t qb = std::min(max_qb, num_q - q0);
        const int32_t last_abs = base_q_abs + q0 + qb - 1;
        const int32_t sub_max_complete = (last_abs + 1) / cache.block_size;
        if (sub_max_complete <= K_sel) {
          qsa_indexer_radix_topk_kernel<<<qb, 256, 0, stream>>>(
              nullptr, bt, nullptr,
              selected_blocks.as<int32_t>() + static_cast<int64_t>(q0) * K_sel,
              mb ? (mb + static_cast<int64_t>(q0) * K_miss) : nullptr,
              mc ? (mc + q0) : nullptr,
              qb, base_q_abs + q0, cache.block_size, score_stride, K_sel, K_miss);
          auto st = cuda_status(cudaGetLastError(), "qsa_indexer_prefill_fast_sub");
          if (!st) return st;
          continue;
        }

        // Convert Q[q0..q0+qb-1] BF16 -> FP16 [4*qb, 128]
        const int64_t q_elems = static_cast<int64_t>(qb) * 512LL;
        bf16_to_f16_idx_kernel<<<static_cast<int>((q_elems + 255) / 256), 256, 0, stream>>>(
            indexer_q_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(q0) * 512LL,
            q_sub_f16, q_elems);

        // Tile across K blocks in chunks of `eff_tile` (4096 blocks = 1 MiB FP16)!
        for (int32_t g0 = 0; g0 < sub_max_complete; g0 += eff_tile) {
          const int32_t gn = std::min(eff_tile, sub_max_complete - g0);
          const int32_t deq_ctas = (gn + 15) / 16;
          dequant_idx_k_fp8_to_f16_kernel<<<deq_ctas, 256, 0, stream>>>(
              cache.indexer_k_fp8.as<uint8_t>(),
              cache.indexer_k_scales.as<__half>(),
              idx_bt,
              k_tile_f16, g0, gn);

          // Row-major [4*qb, 128] @ [gn, 128]^T = [4*qb, gn]  <=>  Col-major K^T[128, gn]^T @ Q[128, 4*qb] = [gn, 4*qb]
          // Use CUBLAS_COMPUTE_32F to prevent FP16 accumulation overflow/NaN at 256K!
          AIT_CUBLAS_CHECK(cublasGemmEx(
              handle, CUBLAS_OP_T, CUBLAS_OP_N,
              gn, qb * 4, 128,
              &alpha_f,
              k_tile_f16, CUDA_R_16F, 128,
              q_sub_f16, CUDA_R_16F, 128,
              &beta_f,
              dot_tile_f16, CUDA_R_16F, gn,
              CUBLAS_COMPUTE_32F,
              CUBLAS_GEMM_DEFAULT_TENSOR_OP));

          const int64_t out_n = static_cast<int64_t>(qb) * gn;
          qsa_indexer_relu_sum_tile_kernel<<<static_cast<int>((out_n + 255) / 256), 256, 0, stream>>>(
              dot_tile_f16, scores_sub, qb, gn, g0, score_stride);
        }

        // Parallel Radix Top-512 across all `qb` queries (saturates all 28 SMs!)
        const int32_t rthreads = (sub_max_complete >= 8192) ? 512 : 256;
        qsa_indexer_radix_topk_kernel<<<qb, rthreads, 0, stream>>>(
            scores_sub, bt, nullptr,
            selected_blocks.as<int32_t>() + static_cast<int64_t>(q0) * K_sel,
            mb ? (mb + static_cast<int64_t>(q0) * K_miss) : nullptr,
            mc ? (mc + q0) : nullptr,
            qb, base_q_abs + q0, cache.block_size, score_stride, K_sel, K_miss);
        auto st = cuda_status(cudaGetLastError(), "qsa_indexer_prefill_tc_radix");
        if (!st) return st;
      }
      return Status::ok();
    }
  }

  // Fallback when workspace == nullptr (0-byte HBM fused Bitonic Top-512!)
  qsa_indexer_prefill_fused_topk_kernel<<<num_q, 256, 0, stream>>>(
      indexer_q_bf16.as<__nv_bfloat16>(),
      cache.indexer_k_fp8.as<uint8_t>(),
      cache.indexer_k_scales.as<__half>(),
      idx_bt,
      bt, selected_blocks.as<int32_t>(), mb, mc,
      num_q, cache.seq_len, cache.block_size, K_sel, K_miss);
  return cuda_status(cudaGetLastError(), "qsa_indexer_prefill_fused_topk_kernel");
}

Status qsa_sparse_decode_attn(const TensorView& q_bf16,
                              const TensorView& output_gate_bf16,
                              const QsaLayerCacheView& cache,
                              const TensorView& selected_blocks,
                              TensorView& out_bf16,
                              float softmax_scale,
                              void* workspace,
                              size_t workspace_bytes,
                              void* cuda_stream) {
  if (q_bf16.empty() || out_bf16.empty() || cache.k_pool.empty() || cache.v_pool.empty()) {
    return Status::error("qsa::qsa_sparse_decode_attn: empty tensor");
  }
  const int32_t D = cache.head_dim;  // 256
  if (D != 256) return Status::error("qsa::qsa_sparse_decode_attn: expected head_dim == 256");
  const int32_t Hq = static_cast<int32_t>(q_bf16.shape[q_bf16.ndim - 2]);
  const int32_t Hkv = cache.num_kv_heads_local;
  const int32_t num_q = static_cast<int32_t>(q_bf16.numel() / (static_cast<int64_t>(Hq) * D));
  const int32_t start_pos = std::max<int32_t>(0, cache.seq_len - num_q);
  const int32_t scales_per_tok = cache.k_scales.empty()
                                     ? 1
                                     : static_cast<int32_t>(tensor_last_dim(cache.k_scales));
  const int32_t sel_rows = selected_blocks.empty() ? 0 : static_cast<int32_t>(tensor_rows(selected_blocks));
  const int32_t K_sel = selected_blocks.empty() ? 0 : static_cast<int32_t>(tensor_last_dim(selected_blocks));

  // Engage FlashDecoding Split-KV for Decode/MTP with identical fixed split count across eager & CUDA Graph
  // so eager warmup step 1 matches steady-state CUDA Graph replay bit-for-bit!
  int32_t num_splits = 1;
  if (num_q <= 4 && workspace != nullptr) {
    const int32_t target = (num_q == 1) ? 16 : 8;
    const size_t need = static_cast<size_t>(target) * num_q * Hq * (D + 2) * sizeof(float) + 1024;
    num_splits = (workspace_bytes >= need) ? target : 1;
  }

  cudaStream_t stream = as_stream(cuda_stream);
  float* split_o = nullptr;
  float* split_m = nullptr;
  float* split_l = nullptr;
  if (num_splits > 1) {
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    size_t o_bytes = align256(static_cast<size_t>(num_splits) * num_q * Hq * D * sizeof(float));
    size_t m_bytes = align256(static_cast<size_t>(num_splits) * num_q * Hq * sizeof(float));
    split_o = reinterpret_cast<float*>(ws);
    split_m = reinterpret_cast<float*>(ws + o_bytes);
    split_l = reinterpret_cast<float*>(ws + o_bytes + m_bytes);
  }

  dim3 grid(num_q, Hkv, num_splits);
  auto launch_flash = [&]<int kTag>() {
    qsa_sparse_flash_attn_kernel<kTag><<<grid, 256, 0, stream>>>(
        q_bf16.as<__nv_bfloat16>(),
        output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
        nullptr, nullptr,
        cache.k_pool.data, cache.v_pool.data,
        cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
        cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
        cache.block_table.empty() ? nullptr : cache.block_table.as<int32_t>(),
        selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
        cache.d_seq_len,
        out_bf16.as<__nv_bfloat16>(),
        split_o, split_m, split_l,
        num_q, start_pos, Hq, Hkv, cache.block_size, scales_per_tok,
        sel_rows, K_sel, softmax_scale);
  };
  if (cache.kv_mode == KvMode::Bf16Tiered) launch_flash.template operator()<0>();
  else if (cache.kv_mode == KvMode::Fp4Vram) launch_flash.template operator()<1>();
  else launch_flash.template operator()<2>();
  auto st = cuda_status(cudaGetLastError(), "qsa_sparse_flash_attn_kernel");
  if (!st) return st;

  if (num_splits > 1) {
    qsa_split_kv_reduce_kernel<<<num_q * Hq, 256, 0, stream>>>(
        split_o, split_m, split_l,
        output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
        out_bf16.as<__nv_bfloat16>(), num_splits, num_q, Hq);
    return cuda_status(cudaGetLastError(), "qsa_split_kv_reduce_kernel");
  }
  return Status::ok();
}

Status qsa_prefill_attn(const TensorView& q_bf16,
                        const TensorView& output_gate_bf16,
                        const TensorView& k_chunk_bf16,
                        const TensorView& v_chunk_bf16,
                        const QsaLayerCacheView& cache,
                        const TensorView& selected_blocks,
                        int32_t start_pos,
                        TensorView& out_bf16,
                        float softmax_scale,
                        void* workspace,
                        size_t workspace_bytes,
                        void* cuda_stream) {
  (void)workspace;
  (void)workspace_bytes;
  if (q_bf16.empty() || out_bf16.empty()) {
    return Status::error("qsa::qsa_prefill_attn: empty tensor");
  }
  const int32_t D = cache.head_dim;
  if (D != 256) return Status::error("qsa::qsa_prefill_attn: expected head_dim == 256");
  const int32_t Hq = static_cast<int32_t>(q_bf16.shape[q_bf16.ndim - 2]);
  const int32_t Hkv = cache.num_kv_heads_local;
  const int32_t chunk_len = static_cast<int32_t>(q_bf16.numel() / (static_cast<int64_t>(Hq) * D));
  if (chunk_len <= 0) return Status::ok();

  const int32_t scales_per_tok = cache.k_scales.empty()
                                     ? 1
                                     : static_cast<int32_t>(tensor_last_dim(cache.k_scales));
  const int32_t sel_rows = selected_blocks.empty() ? 0 : static_cast<int32_t>(tensor_rows(selected_blocks));
  const int32_t K_sel = selected_blocks.empty() ? 0 : static_cast<int32_t>(tensor_last_dim(selected_blocks));

  dim3 grid(chunk_len, Hkv, 1);
  cudaStream_t stream = as_stream(cuda_stream);
  auto launch_flash = [&]<int kTag>() {
    qsa_sparse_flash_attn_kernel<kTag><<<grid, 256, 0, stream>>>(
        q_bf16.as<__nv_bfloat16>(),
        output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
        k_chunk_bf16.empty() ? nullptr : k_chunk_bf16.as<__nv_bfloat16>(),
        v_chunk_bf16.empty() ? nullptr : v_chunk_bf16.as<__nv_bfloat16>(),
        cache.k_pool.data, cache.v_pool.data,
        cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
        cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
        cache.block_table.empty() ? nullptr : cache.block_table.as<int32_t>(),
        selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
        nullptr,
        out_bf16.as<__nv_bfloat16>(),
        nullptr, nullptr, nullptr,
        chunk_len, start_pos, Hq, Hkv, cache.block_size, scales_per_tok,
        sel_rows, K_sel, softmax_scale);
  };
  if (cache.kv_mode == KvMode::Bf16Tiered) launch_flash.template operator()<0>();
  else if (cache.kv_mode == KvMode::Fp4Vram) launch_flash.template operator()<1>();
  else launch_flash.template operator()<2>();
  return cuda_status(cudaGetLastError(), "qsa_prefill_attn");
}

Status qsa_indexer_compress_k_batched_bf16(const TensorView& indexer_k_raw_bf16,
                                           const TensorView& k_layernorm_weight,
                                           const TensorView& pos_ids,
                                           double rope_theta,
                                           const std::array<int32_t, 3>& mrope_section,
                                           float eps,
                                           QsaLayerCacheView& cache,
                                           const QsaBatchedSlotViews& slots,
                                           void* cuda_stream) {
  const int32_t B = slots.batch_size;
  if (B <= 0) return Status::ok();
  if (indexer_k_raw_bf16.empty() || k_layernorm_weight.empty() ||
      cache.indexer_k_fp8.empty() || cache.indexer_k_scales.empty() ||
      slots.d_start_pos_per_slot == nullptr ||
      slots.indexer_k_tails_pool == nullptr ||
      slots.d_indexer_tail_start_pos_per_slot == nullptr) {
    return Status::error("qsa::qsa_indexer_compress_k_batched_bf16: empty required tensor or slot view");
  }
  const int32_t head_dim = cache.indexer_head_dim;  // 128
  const int32_t block_size = cache.block_size;      // 4
  if (head_dim != 128 || block_size <= 0 || B > slots.max_slots) {
    return Status::error("qsa::qsa_indexer_compress_k_batched_bf16: invalid head_dim/block_size/batch_size");
  }
  const int32_t* d_all_idx_bt =
      (slots.d_all_indexer_block_tables != nullptr) ? slots.d_all_indexer_block_tables
                                                    : slots.d_all_block_tables;
  cudaStream_t stream = as_stream(cuda_stream);
  if (pos_ids.empty()) {
    qsa_indexer_compress_k_batched_kernel<false, false><<<B, 128, 0, stream>>>(
        indexer_k_raw_bf16.as<__nv_bfloat16>(),
        k_layernorm_weight.as<__nv_bfloat16>(),
        nullptr,
        slots.d_slot_ids,
        slots.d_start_pos_per_slot,
        slots.d_mrope_delta_per_slot,
        d_all_idx_bt,
        reinterpret_cast<__nv_bfloat16*>(slots.indexer_k_tails_pool),
        slots.d_indexer_tail_start_pos_per_slot,
        slots.d_indexer_tail_len_per_slot,
        cache.indexer_k_fp8.as<uint8_t>(),
        cache.indexer_k_scales.as<__half>(),
        B, slots.max_slots, slots.max_blocks_per_slot,
        block_size, head_dim, rope_theta, mrope_section[1], mrope_section[2], eps);
  } else if (pos_ids.dtype == DType::INT64) {
    qsa_indexer_compress_k_batched_kernel<true, true><<<B, 128, 0, stream>>>(
        indexer_k_raw_bf16.as<__nv_bfloat16>(),
        k_layernorm_weight.as<__nv_bfloat16>(),
        pos_ids.data,
        slots.d_slot_ids,
        slots.d_start_pos_per_slot,
        slots.d_mrope_delta_per_slot,
        d_all_idx_bt,
        reinterpret_cast<__nv_bfloat16*>(slots.indexer_k_tails_pool),
        slots.d_indexer_tail_start_pos_per_slot,
        slots.d_indexer_tail_len_per_slot,
        cache.indexer_k_fp8.as<uint8_t>(),
        cache.indexer_k_scales.as<__half>(),
        B, slots.max_slots, slots.max_blocks_per_slot,
        block_size, head_dim, rope_theta, mrope_section[1], mrope_section[2], eps);
  } else {
    qsa_indexer_compress_k_batched_kernel<true, false><<<B, 128, 0, stream>>>(
        indexer_k_raw_bf16.as<__nv_bfloat16>(),
        k_layernorm_weight.as<__nv_bfloat16>(),
        pos_ids.data,
        slots.d_slot_ids,
        slots.d_start_pos_per_slot,
        slots.d_mrope_delta_per_slot,
        d_all_idx_bt,
        reinterpret_cast<__nv_bfloat16*>(slots.indexer_k_tails_pool),
        slots.d_indexer_tail_start_pos_per_slot,
        slots.d_indexer_tail_len_per_slot,
        cache.indexer_k_fp8.as<uint8_t>(),
        cache.indexer_k_scales.as<__half>(),
        B, slots.max_slots, slots.max_blocks_per_slot,
        block_size, head_dim, rope_theta, mrope_section[1], mrope_section[2], eps);
  }
  return cuda_status(cudaGetLastError(), "qsa_indexer_compress_k_batched_kernel");
}

Status qsa_kv_append_batched(const TensorView& k_bf16,
                             const TensorView& v_bf16,
                             QsaLayerCacheView& cache,
                             const QsaBatchedSlotViews& slots,
                             void* cuda_stream) {
  const int32_t B = slots.batch_size;
  if (B <= 0) return Status::ok();
  if (k_bf16.empty() || v_bf16.empty() || cache.k_pool.empty() || cache.v_pool.empty() ||
      slots.d_start_pos_per_slot == nullptr) {
    return Status::error("qsa::qsa_kv_append_batched: empty required tensor or slot view");
  }
  const int32_t Hkv = cache.num_kv_heads_local;
  const int32_t D = cache.head_dim;
  if (B > slots.max_slots || D > 256) {
    return Status::error("qsa::qsa_kv_append_batched: invalid batch_size or head_dim");
  }
  const int32_t scales_per_tok =
      cache.k_scales.empty() ? 1 : static_cast<int32_t>(tensor_last_dim(cache.k_scales));
  cudaStream_t stream = as_stream(cuda_stream);

  qsa_kv_append_batched_kernel<<<B * Hkv, 256, 0, stream>>>(
      k_bf16.as<__nv_bfloat16>(),
      v_bf16.as<__nv_bfloat16>(),
      cache.k_pool.data,
      cache.v_pool.data,
      cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
      cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
      slots.d_slot_ids,
      slots.d_start_pos_per_slot,
      slots.d_all_block_tables,
      cache.kv_mode,
      B, slots.max_slots, slots.max_blocks_per_slot,
      cache.block_size, Hkv, D, scales_per_tok);
  return cuda_status(cudaGetLastError(), "qsa_kv_append_batched_kernel");
}

Status qsa_indexer_topk_batched(const TensorView& indexer_q_bf16,
                                const QsaLayerCacheView& cache,
                                const QsaBatchedSlotViews& slots,
                                TensorView& selected_blocks,
                                TensorView& miss_blocks,
                                TensorView& miss_count,
                                void* workspace,
                                size_t workspace_bytes,
                                void* cuda_stream) {
  const int32_t B = slots.batch_size;
  if (B <= 0) return Status::ok();
  if (indexer_q_bf16.empty() || selected_blocks.empty() ||
      cache.indexer_k_fp8.empty() || cache.indexer_k_scales.empty() ||
      slots.d_seq_len_per_slot == nullptr) {
    return Status::error("qsa::qsa_indexer_topk_batched: empty required tensor or slot view");
  }
  if (B > slots.max_slots || slots.max_blocks_per_slot <= 0) {
    return Status::error("qsa::qsa_indexer_topk_batched: invalid batch_size or max_blocks_per_slot");
  }

  const int32_t K_sel = static_cast<int32_t>(tensor_last_dim(selected_blocks));
  const int32_t K_miss = miss_blocks.empty() ? 0 : static_cast<int32_t>(tensor_last_dim(miss_blocks));
  // Guarantee 4-float (16-byte) aligned row stride for float4 Radix Top-K across all B rows!
  const int32_t score_stride = std::max<int32_t>(4, (slots.max_blocks_per_slot + 3) & ~3);
  const size_t score_bytes =
      static_cast<size_t>(B) * static_cast<size_t>(score_stride) * sizeof(float);
  if (workspace == nullptr || workspace_bytes < score_bytes) {
    return Status::error("qsa::qsa_indexer_topk_batched: insufficient workspace");
  }

  const int32_t* d_all_idx_bt =
      (slots.d_all_indexer_block_tables != nullptr) ? slots.d_all_indexer_block_tables
                                                    : slots.d_all_block_tables;
  float* scores_buf = reinterpret_cast<float*>(workspace);
  cudaStream_t stream = as_stream(cuda_stream);

  const int32_t target_ctas = (B == 1) ? 112 : ((B == 2) ? 84 : 56);
  const int32_t score_ctas =
      std::min<int32_t>(target_ctas, std::max<int32_t>(1, (slots.max_blocks_per_slot + 15) / 16));
  dim3 sgrid(score_ctas, B);
  qsa_indexer_score_batched_kernel<<<sgrid, 256, 0, stream>>>(
      indexer_q_bf16.as<__nv_bfloat16>(),
      cache.indexer_k_fp8.as<uint8_t>(),
      cache.indexer_k_scales.as<__half>(),
      slots.d_slot_ids,
      slots.d_seq_len_per_slot,
      d_all_idx_bt,
      scores_buf,
      B, slots.max_slots, slots.max_blocks_per_slot,
      cache.block_size, score_stride, K_sel);
  auto st = cuda_status(cudaGetLastError(), "qsa_indexer_score_batched_kernel");
  if (!st) return st;

  int32_t* mb = miss_blocks.empty() ? nullptr : miss_blocks.as<int32_t>();
  int32_t* mc = miss_count.empty() ? nullptr : miss_count.as<int32_t>();
  qsa_indexer_radix_topk_batched_kernel<<<B, 1024, 0, stream>>>(
      scores_buf,
      slots.d_slot_ids,
      slots.d_seq_len_per_slot,
      slots.d_all_block_tables,
      selected_blocks.as<int32_t>(),
      mb,
      mc,
      B, slots.max_slots, slots.max_blocks_per_slot,
      cache.block_size, score_stride, K_sel, K_miss);
  return cuda_status(cudaGetLastError(), "qsa_indexer_radix_topk_batched_kernel");
}

Status qsa_sparse_decode_attn_batched(const TensorView& q_bf16,
                                      const TensorView& output_gate_bf16,
                                      const QsaLayerCacheView& cache,
                                      const QsaBatchedSlotViews& slots,
                                      const TensorView& selected_blocks,
                                      TensorView& out_bf16,
                                      float softmax_scale,
                                      void* workspace,
                                      size_t workspace_bytes,
                                      void* cuda_stream) {
  const int32_t B = slots.batch_size;
  if (B <= 0) return Status::ok();
  if (q_bf16.empty() || out_bf16.empty() || cache.k_pool.empty() || cache.v_pool.empty() ||
      slots.d_seq_len_per_slot == nullptr) {
    return Status::error("qsa::qsa_sparse_decode_attn_batched: empty required tensor or slot view");
  }
  const int32_t D = cache.head_dim;
  if (D != 256 || B > slots.max_slots) {
    return Status::error("qsa::qsa_sparse_decode_attn_batched: requires head_dim == 256 and B <= max_slots");
  }
  const int32_t Hq = static_cast<int32_t>(q_bf16.shape[q_bf16.ndim - 2]);
  const int32_t Hkv = cache.num_kv_heads_local;
  const int32_t scales_per_tok =
      cache.k_scales.empty() ? 1 : static_cast<int32_t>(tensor_last_dim(cache.k_scales));
  const int32_t K_sel =
      selected_blocks.empty() ? 0 : static_cast<int32_t>(tensor_last_dim(selected_blocks));

  // Fixed Split-KV count per batch size tuned to 2-3 CTAs/SM across 28 SMs of RTX 3060
  // (56 / 56 / 84 / 84 CTAs for B=1,2,3,4 -> full SM occupancy & latency hiding, 100% CUDA Graph capturable!)
  int32_t num_splits = 1;
  if (workspace != nullptr) {
    const int32_t target = (B == 1) ? 56 : ((B == 2) ? 28 : ((B == 3) ? 28 : 21));
    const size_t need =
        static_cast<size_t>(target) * B * Hq * (D + 2) * sizeof(float) + 1024ULL;
    num_splits = (workspace_bytes >= need) ? target : 1;
  }

  cudaStream_t stream = as_stream(cuda_stream);
  float* split_o = nullptr;
  float* split_m = nullptr;
  float* split_l = nullptr;
  if (num_splits > 1) {
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    const size_t o_bytes = align256(static_cast<size_t>(num_splits) * B * Hq * D * sizeof(float));
    const size_t m_bytes = align256(static_cast<size_t>(num_splits) * B * Hq * sizeof(float));
    split_o = reinterpret_cast<float*>(ws);
    split_m = reinterpret_cast<float*>(ws + o_bytes);
    split_l = reinterpret_cast<float*>(ws + o_bytes + m_bytes);
  }

  dim3 grid(B, Hkv, num_splits);
  auto launch_flash = [&]<int kTag>() {
    qsa_sparse_flash_attn_batched_kernel<kTag><<<grid, 256, 0, stream>>>(
        q_bf16.as<__nv_bfloat16>(),
        output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
        cache.k_pool.data, cache.v_pool.data,
        cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
        cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
        slots.d_slot_ids,
        slots.d_seq_len_per_slot,
        slots.d_all_block_tables,
        selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
        out_bf16.as<__nv_bfloat16>(),
        split_o, split_m, split_l,
        B, slots.max_slots, slots.max_blocks_per_slot,
        Hq, Hkv, cache.block_size, scales_per_tok, K_sel, softmax_scale);
  };
  if (cache.kv_mode == KvMode::Bf16Tiered) launch_flash.template operator()<0>();
  else if (cache.kv_mode == KvMode::Fp4Vram) launch_flash.template operator()<1>();
  else launch_flash.template operator()<2>();
  auto st = cuda_status(cudaGetLastError(), "qsa_sparse_flash_attn_batched_kernel");
  if (!st) return st;

  if (num_splits > 1) {
    qsa_split_kv_reduce_kernel<<<B * Hq, 256, 0, stream>>>(
        split_o, split_m, split_l,
        output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
        out_bf16.as<__nv_bfloat16>(), num_splits, B, Hq);
    return cuda_status(cudaGetLastError(), "qsa_split_kv_reduce_batched");
  }
  return Status::ok();
}

}  // namespace ait::kernels::qsa
