#include "ait/kernels.h"
#include "cuda_helpers.cuh"
#include "qsa_fwht.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace ait::kernels::qsa {

using namespace ait::kernels::detail;

namespace {

inline bool qsa_fast_prefill_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("AIT_QSA_FAST_PREFILL");
    if (env != nullptr && env[0] == '0' && env[1] == '\0') return false;
    return true;
  }();
  return enabled;
}

inline bool qsa_int8_indexer_enabled() {
  static const bool enabled = []() {
    if (!qsa_fast_prefill_enabled()) return false;
    const char* env = std::getenv("AIT_QSA_INT8_INDEXER");
    if (env != nullptr && env[0] == '0' && env[1] == '\0') return false;
    return true;
  }();
  return enabled;
}

inline int qsa_fast_attn_mode() {
  static const int mode = []() {
    if (!qsa_fast_prefill_enabled()) return 0;
    const char* env = std::getenv("AIT_QSA_FAST_ATTN");
    if (env == nullptr || env[0] == '\0') return 2;
    if (env[0] == '0' && env[1] == '\0') return 0;
    if (env[0] == '1' && (env[1] == 'q' || env[1] == 'Q') && env[2] == '\0') return 1;
    return 2;
  }();
  return mode;
}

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
// A single paired reduction avoids reusing scratch for V before every warp
// has read K. All 256 threads participate, even for a narrower head.
__device__ __forceinline__ float2 kv_absmax_256(float k, float v) {
  __shared__ float2 partial[8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float mk = warp_reduce_max(fabsf(k));
  const float mv = warp_reduce_max(fabsf(v));
  if (lane == 0) partial[warp] = make_float2(mk, mv);
  __syncthreads();
  // Each warp reads the same eight entries. No subsequent shared writes.
  float2 pair = lane < 8 ? partial[lane] : make_float2(0.f, 0.f);
  const float k_max = warp_reduce_max(pair.x);
  const float v_max = warp_reduce_max(pair.y);
  return make_float2(__shfl_sync(0xffffffffu, k_max, 0),
                     __shfl_sync(0xffffffffu, v_max, 0));
}

__device__ __forceinline__ float2 kv_sum2_256(float a, float b) {
  __shared__ float2 partial[8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float sa = warp_reduce_sum(a);
  const float sb = warp_reduce_sum(b);
  if (lane == 0) partial[warp] = make_float2(sa, sb);
  __syncthreads();
  const float2 p = (lane < 8) ? partial[lane] : make_float2(0.0f, 0.0f);
  const float ta = warp_reduce_sum(p.x);
  const float tb = warp_reduce_sum(p.y);
  return make_float2(__shfl_sync(0xffffffffu, ta, 0),
                     __shfl_sync(0xffffffffu, tb, 0));
}

__device__ __forceinline__ float3 kv_sum3_256(float a, float b, float c) {
  __shared__ float3 partial[8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float sa = warp_reduce_sum(a);
  const float sb = warp_reduce_sum(b);
  const float sc = warp_reduce_sum(c);
  if (lane == 0) partial[warp] = make_float3(sa, sb, sc);
  __syncthreads();
  const float3 p = (lane < 8) ? partial[lane] : make_float3(0.0f, 0.0f, 0.0f);
  const float ta = warp_reduce_sum(p.x);
  const float tb = warp_reduce_sum(p.y);
  const float tc = warp_reduce_sum(p.z);
  return make_float3(__shfl_sync(0xffffffffu, ta, 0),
                     __shfl_sync(0xffffffffu, tb, 0),
                     __shfl_sync(0xffffffffu, tc, 0));
}

// Shared CTA-256 FWHT-256 rotation + Gaussian Lloyd-Max KV quantize/pack body
// used by both qsa_kv_append_kernel and qsa_kv_append_batched_kernel.
//   - Fwht4Vram:    K = 4-bit LM (128 B/tok), V = 4-bit LM (128 B/tok), dot-unbiased K scale, L2-opt V scale
//   - FwhtK4V3Vram: K = 4-bit LM (128 B/tok), V = 3-bit LM bit-plane (96 B/tok), dot-unbiased K / L2-opt V
__device__ __forceinline__ void qsa_kv_append_fwht_store(
    float kv,
    float vv,
    void* __restrict__ k_pool,
    void* __restrict__ v_pool,
    __half* __restrict__ k_scales,
    __half* __restrict__ v_scales,
    int64_t tok_slot_idx,
    KvMode kv_mode,
    int32_t d,
    int32_t head_dim,
    int32_t scales_per_tok) {
  __shared__ float2 s_fwht[8][34];
  const float sgn = fwht256_sign_f32(d);
  const float2 rot = fwht256_butterfly_block256_f2(make_float2(kv * sgn, vv * sgn), d, s_fwht);
  const float rk = rot.x * 0.0625f;
  const float rv = rot.y * 0.0625f;

  const bool is_k4v3 = (kv_mode == KvMode::FwhtK4V3Vram);
  float ks = 0.0f;
  float vs = 0.0f;
  uint8_t kq = 0u;
  uint8_t vq = 0u;
  uint8_t vmag = 0u;
  uint8_t vsgn = 0u;

  if (scales_per_tok == 1) {
    const float2 ssq = kv_sum2_256(rk * rk, rv * rv);
    const float rms_k = sqrtf(ssq.x * (1.0f / 256.0f));
    const float rms_v = sqrtf(ssq.y * (1.0f / 256.0f));
    const float inv_k = (rms_k > 1e-12f) ? (1.0f / rms_k) : 0.0f;
    const float inv_v = (rms_v > 1e-12f) ? (1.0f / rms_v) : 0.0f;

    float ck = 0.0f;
    float cv = 0.0f;
    kq = f32_to_lm4(rk * inv_k, ck);
    if (is_k4v3) {
      f32_to_lm3(rv * inv_v, vmag, vsgn, cv);
    } else {
      vq = f32_to_lm4(rv * inv_v, cv);
    }
    const float3 dots = kv_sum3_256(rk * ck, rv * cv, cv * cv);
    if (ssq.x > 0.0f) {
      ks = (dots.x > 1e-12f) ? fminf(fmaxf(ssq.x / dots.x, 0.5f * rms_k), 2.0f * rms_k) : rms_k;
    }
    if (ssq.y > 0.0f) {
      vs = (dots.z > 1e-12f) ? fminf(fmaxf(dots.y / dots.z, 0.5f * rms_v), 2.0f * rms_v) : rms_v;
    }
    if (d == 0) {
      k_scales[tok_slot_idx] = f32_to_f16(ks);
      v_scales[tok_slot_idx] = f32_to_f16(vs);
    }
  } else {
    // Sub-group scales (e.g. scales_per_tok == 4 -> g64 = 2 warps per group)
    __shared__ float2 s_gssq[8];
    __shared__ float3 s_gdots[8];
    const int wid = d >> 5;
    const int lane = d & 31;
    const int32_t gsize = head_dim / max(1, scales_per_tok);
    const int32_t warps_per_g = max(1, gsize >> 5);
    const int32_t g = d / gsize;
    const int32_t w0 = g * warps_per_g;

    const float wk = warp_reduce_sum(rk * rk);
    const float wv = warp_reduce_sum(rv * rv);
    if (lane == 0) s_gssq[wid] = make_float2(wk, wv);
    __syncthreads();
    float ssq_k = 0.0f, ssq_v = 0.0f;
    for (int w = 0; w < warps_per_g; ++w) {
      ssq_k += s_gssq[w0 + w].x;
      ssq_v += s_gssq[w0 + w].y;
    }
    const float rms_k = sqrtf(ssq_k / static_cast<float>(gsize));
    const float rms_v = sqrtf(ssq_v / static_cast<float>(gsize));
    const float inv_k = (rms_k > 1e-12f) ? (1.0f / rms_k) : 0.0f;
    const float inv_v = (rms_v > 1e-12f) ? (1.0f / rms_v) : 0.0f;

    float ck = 0.0f, cv = 0.0f;
    kq = f32_to_lm4(rk * inv_k, ck);
    if (is_k4v3) {
      f32_to_lm3(rv * inv_v, vmag, vsgn, cv);
    } else {
      vq = f32_to_lm4(rv * inv_v, cv);
    }
    const float dyk = warp_reduce_sum(rk * ck);
    const float dyv = warp_reduce_sum(rv * cv);
    const float dqq = warp_reduce_sum(cv * cv);
    if (lane == 0) s_gdots[wid] = make_float3(dyk, dyv, dqq);
    __syncthreads();
    float yk = 0.0f, yv = 0.0f, qqv = 0.0f;
    for (int w = 0; w < warps_per_g; ++w) {
      yk += s_gdots[w0 + w].x;
      yv += s_gdots[w0 + w].y;
      qqv += s_gdots[w0 + w].z;
    }
    if (ssq_k > 0.0f) {
      ks = (yk > 1e-12f) ? fminf(fmaxf(ssq_k / yk, 0.5f * rms_k), 2.0f * rms_k) : rms_k;
    }
    if (ssq_v > 0.0f) {
      vs = (qqv > 1e-12f) ? fminf(fmaxf(yv / qqv, 0.5f * rms_v), 2.0f * rms_v) : rms_v;
    }
    if (d == g * gsize) {
      k_scales[tok_slot_idx * scales_per_tok + g] = f32_to_f16(ks);
      v_scales[tok_slot_idx * scales_per_tok + g] = f32_to_f16(vs);
    }
  }

  // Pack K as 4-bit nibbles (128 B/tok, identical packing to FP4)
  const uint8_t kq_hi = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, kq, 1));
  if ((d & 1) == 0) {
    const int32_t packed_dim = head_dim >> 1;
    reinterpret_cast<uint8_t*>(k_pool)[tok_slot_idx * packed_dim + (d >> 1)] =
        static_cast<uint8_t>((kq_hi << 4) | kq);
  }

  // Pack V: either 4-bit nibbles (128 B/tok) or 3-bit bit-planes (64 B mag16 + 32 B sgn8 = 96 B/tok)
  if (!is_k4v3) {
    const uint8_t vq_hi = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, vq, 1));
    if ((d & 1) == 0) {
      const int32_t packed_dim = head_dim >> 1;
      reinterpret_cast<uint8_t*>(v_pool)[tok_slot_idx * packed_dim + (d >> 1)] =
          static_cast<uint8_t>((vq_hi << 4) | vq);
    }
  } else {
    const int32_t in_q = d & 7;
    uint32_t m_bits = static_cast<uint32_t>(vmag) << (2 * in_q);
    uint32_t s_bits = static_cast<uint32_t>(vsgn) << in_q;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      m_bits |= __shfl_down_sync(0xffffffffu, m_bits, off);
      s_bits |= __shfl_down_sync(0xffffffffu, s_bits, off);
    }
    if (in_q == 0) {
      const int32_t grp8 = d >> 3;  // 0..31
      uint8_t* v_tok = reinterpret_cast<uint8_t*>(v_pool) + tok_slot_idx * 96LL;
      reinterpret_cast<uint16_t*>(v_tok)[grp8] = static_cast<uint16_t>(m_bits);
      v_tok[64 + grp8] = static_cast<uint8_t>(s_bits);
    }
  }
}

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
  const bool is_fwht = (kv_mode == KvMode::Fwht4Vram || kv_mode == KvMode::FwhtK4V3Vram);
  const bool single_fp8 = kv_mode != KvMode::Bf16Tiered && kv_mode != KvMode::Fp4Vram &&
                          !is_fwht && scales_per_tok == 1;
  if (d >= head_dim && !single_fp8 && !is_fwht) return;

  const int64_t src_off = (static_cast<int64_t>(t) * num_kv_heads + hkv) * head_dim + d;
  const int64_t tok_slot_idx = (static_cast<int64_t>(slot) * num_kv_heads + hkv) * block_size + in_blk;

  if (kv_mode == KvMode::Bf16Tiered) {
    reinterpret_cast<__nv_bfloat16*>(k_pool)[tok_slot_idx * head_dim + d] = k_in[src_off];
    reinterpret_cast<__nv_bfloat16*>(v_pool)[tok_slot_idx * head_dim + d] = v_in[src_off];
    return;
  }

  const float kv = d < head_dim ? bf16_to_f32(k_in[src_off]) : 0.f;
  const float vv = d < head_dim ? bf16_to_f32(v_in[src_off]) : 0.f;

  if (is_fwht) {
    qsa_kv_append_fwht_store(kv, vv, k_pool, v_pool, k_scales, v_scales, tok_slot_idx, kv_mode, d,
                             head_dim, scales_per_tok);
    return;
  }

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
    const float2 maximum = kv_absmax_256(kv, vv);
    if (d >= head_dim) return;
    float ks = fmaxf(maximum.x / 448.0f, 1e-12f);
    float vs = fmaxf(maximum.y / 448.0f, 1e-12f);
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
//    - Decode (num_q <= 16): 16-lane FP8 score and exact three-pass FP32 radix selection.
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

// E4M3 and FP16 use the same leading-one convention. Place both
// magnitudes in half lanes. The exponent biases differ by eight, so
// one exact FMA rescales both lanes and maps negative zero to positive
// zero as in the original path. Keep FP16 subnormals for E4M3 values
// below 2^-6. The quantizer only emits finite codes.
__device__ __forceinline__ __half2 qsa_fp8_u01_to_h2(uint32_t u01) {
  const uint32_t bits = (u01 & 0x80008000u) | ((u01 >> 1) & 0x3f803f80u);
  return __hfma2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(256.0f),
                 __float2half2_rn(0.0f));
}

__device__ __forceinline__ void score_decode_row(
    const __nv_bfloat16* qp, const uint8_t* k_fp8, const __half* k_scales,
    const int32_t* idx_block_table, float* row_scores, int num_complete) {
  const int32_t grp_in_cta = threadIdx.x >> 4;  // 0..15 (16 groups per 256-thread CTA)
  const int32_t sub_lane = threadIdx.x & 15;    // 0..15 (8 dims per lane = 128 dims/group)
  const int32_t groups_per_cta = blockDim.x >> 4;
  const int32_t global_grp = blockIdx.x * groups_per_cta + grp_in_cta;
  const int32_t stride = gridDim.x * groups_per_cta;
  const uint32_t lane_mask = 0xffffu << (((threadIdx.x & 31) >> 4) * 16);

  // Pin this lane's 8 Q dims for all 4 indexer heads directly in registers (ZERO SMEM reads of Q!)
  float q0[8], q1[8], q2[8], q3[8];
  const int32_t base = sub_lane * 8;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    q0[i] = bf16_to_f32(qp[0 * 128 + base + i]);
    q1[i] = bf16_to_f32(qp[1 * 128 + base + i]);
    q2[i] = bf16_to_f32(qp[2 * 128 + base + i]);
    q3[i] = bf16_to_f32(qp[3 * 128 + base + i]);
  }

  #pragma unroll 1
  for (int32_t g = global_grp; g < num_complete; g += stride) {
    const int32_t pg = (idx_block_table != nullptr) ? __ldg(&idx_block_table[g]) : g;
    if (pg < 0) {
      if (sub_lane == 0) row_scores[g] = -INFINITY;
      continue;
    }
    // 16 lanes x 8 bytes = 128 bytes contiguous coalesced cache line!
    uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_fp8 + static_cast<int64_t>(pg) * 128 + base));
    const float sc = f16_to_f32(__ldg(&k_scales[pg]));
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      // Put bytes i and i+4 into the high bytes of two half lanes.
      // Keep the original interleaved accumulation and XOR tree.
      const uint32_t packed = __byte_perm(kv.x, kv.y, ((i + 4) << 12) | (i << 4));
      const float2 pair = __half22float2(qsa_fp8_u01_to_h2(packed));
      const float ka = pair.x;
      d0 += q0[i] * ka; d1 += q1[i] * ka; d2 += q2[i] * ka; d3 += q3[i] * ka;
      const float kb = pair.y;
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
      row_scores[g] = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) *
                      sc * 0.08838834764831845f;
    }
  }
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

  score_decode_row(idx_q + static_cast<int64_t>(q_idx) * 512, k_fp8, k_scales, idx_block_table,
                   scores_out + static_cast<int64_t>(q_idx) * score_stride, num_complete);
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

// Convert FP8-E4M3 indexer K blocks [g_start .. g_start + num_blocks - 1] -> INT8 [-127, 127]
// plus per-block FP32 effective scale `k_scale[g] * (raw_amax / 127.0f)`.
// Halves K staging HBM (8 MiB vs 16 MiB at 256K) and feeds 102-TOPS sm_86 mma.m16n8k32.s8!
__global__ void dequant_idx_k_fp8_to_i8_kernel(
    const uint8_t* __restrict__ k_fp8,            // [max_blocks, 128]
    const __half* __restrict__ k_scales,          // [max_blocks]
    const int32_t* __restrict__ idx_block_table,  // optional [max_blocks] logical->phys
    int8_t* __restrict__ k_tile_i8,               // [num_blocks, 128]
    float* __restrict__ k_eff_scales,             // [num_blocks]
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
    *reinterpret_cast<uint2*>(k_tile_i8 + static_cast<int64_t>(lb) * 128 + sub * 8) = make_uint2(0u, 0u);
    if (sub == 0) k_eff_scales[lb] = 0.0f;
    return;
  }
  const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_fp8 + static_cast<int64_t>(g) * 128 + sub * 8));
  float v[8];
  v[0] = s_fp8_lut[kv.x & 0xffu];
  v[1] = s_fp8_lut[(kv.x >> 8) & 0xffu];
  v[2] = s_fp8_lut[(kv.x >> 16) & 0xffu];
  v[3] = s_fp8_lut[(kv.x >> 24) & 0xffu];
  v[4] = s_fp8_lut[kv.y & 0xffu];
  v[5] = s_fp8_lut[(kv.y >> 8) & 0xffu];
  v[6] = s_fp8_lut[(kv.y >> 16) & 0xffu];
  v[7] = s_fp8_lut[(kv.y >> 24) & 0xffu];

  float lmax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                     fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
  const uint32_t hmask = 0xffffu << (((threadIdx.x & 31) >> 4) * 16);
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    lmax = fmaxf(lmax, __shfl_xor_sync(hmask, lmax, off));
  }

  const float inv_s = (lmax > 0.0f) ? (127.0f / lmax) : 0.0f;
  uint32_t p0 = 0u, p1 = 0u;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int q0 = max(-127, min(127, __float2int_rn(v[i] * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(v[i + 4] * inv_s)));
    p0 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) << (i * 8);
    p1 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << (i * 8);
  }
  *reinterpret_cast<uint2*>(k_tile_i8 + static_cast<int64_t>(lb) * 128 + sub * 8) = make_uint2(p0, p1);
  if (sub == 0) {
    const float sc = f16_to_f32(__ldg(&k_scales[g]));
    k_eff_scales[lb] = sc * (lmax * (1.0f / 127.0f));
  }
}

// Quantize BF16 indexer Q [qb, 4, 128] -> INT8 [-127, 127] per-(query, head) with query-normalized
// relative FP32 scales so 15-bit FP16 scores NEVER overflow/underflow across Q in [2^-24, 2^20]!
__global__ void bf16_to_i8_idx_quant_kernel(
    const __nv_bfloat16* __restrict__ src,  // [qb, 4, 128]
    int8_t* __restrict__ dst_i8,            // [qb * 4, 128]
    float* __restrict__ q_rel_scales,       // [qb * 4]
    int32_t qb) {
  const int32_t q = blockIdx.x;
  if (q >= qb) return;
  const int32_t h = threadIdx.x >> 5;   // 0..3 (4 warps = 4 heads)
  const int32_t lane = threadIdx.x & 31;

  const int64_t row_idx = static_cast<int64_t>(q) * 4LL + h;
  const uint2 raw = *reinterpret_cast<const uint2*>(src + row_idx * 128LL + lane * 4);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(b2[0]);
  const float2 f1 = __bfloat1622float2(b2[1]);

  float amax_h = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
  amax_h = warp_reduce_max(amax_h);

  __shared__ float s_hmax[4];
  if (lane == 0) s_hmax[h] = amax_h;
  __syncthreads();

  const float qmax_all = fmaxf(fmaxf(s_hmax[0], s_hmax[1]), fmaxf(s_hmax[2], s_hmax[3]));
  uint32_t packed = 0u;
  float rel_sc = 0.0f;
  if (qmax_all > 1e-35f && isfinite(qmax_all) && amax_h > 0.0f) {
    const float inv_s = 127.0f / amax_h;
    const int q0 = max(-127, min(127, __float2int_rn(f0.x * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(f0.y * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(f1.x * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(f1.y * inv_s)));
    packed = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
             (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
             (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
             (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    rel_sc = (amax_h / qmax_all) * (0.0625f / 127.0f);
  }
  reinterpret_cast<uint32_t*>(dst_i8)[row_idx * 32LL + lane] = packed;
  if (lane == 0) q_rel_scales[row_idx] = rel_sc;
}

__global__ void bf16_to_f16_idx_unit_scaled_kernel(
    const __nv_bfloat16* __restrict__ src,  // [qb, 512] (4 heads * 128)
    __half* __restrict__ dst,               // [qb, 512]
    int32_t qb) {
  // 1 block (256 threads) per query q: scales all 4 heads of query q by ONE shared factor
  // so max(|Q_scaled[q]|) <= 0.25f -> CUBLAS_COMPUTE_16F NEVER overflows while preserving
  // exact relative ranking of sum_h relu(dot(Q[q,h], K[g])) across all blocks g!
  const int32_t q = blockIdx.x;
  if (q >= qb) return;
  const __nv_bfloat16* row = src + static_cast<int64_t>(q) * 512LL;
  __half* out = dst + static_cast<int64_t>(q) * 512LL;

  float v0 = bf16_to_f32(row[threadIdx.x]);
  float v1 = bf16_to_f32(row[threadIdx.x + 256]);
  float lmax = fmaxf(fabsf(v0), fabsf(v1));
  const float qmax = block_reduce_max<256>(lmax);
  const float inv_s = (qmax > 1e-12f && isfinite(qmax)) ? (0.25f / qmax) : 1.0f;

  out[threadIdx.x] = __float2half(v0 * inv_s);
  out[threadIdx.x + 256] = __float2half(v1 * inv_s);
}

// Vectorized 8-col-per-thread reduction: [qb, 4, gn] FP16 dot tile -> scores_sub[qb, score_stride] UINT16 (non-negative ordered FP16!)
//   - Sum of 4 non-negative FP16 values scaled by 0.25f is guaranteed in [0.0f, 65504.0f] -> NEVER overflows FP16!
//   - Cuts Prefill Indexer scores_sub HBM traffic in HALF (2B vs 4B) and enables 2-pass 11/4-bit uint4 Radix Top-K!
__global__ void qsa_indexer_relu_sum_tile_f16_kernel(
    const __half* __restrict__ dot_tile,    // [4 * qb, gn] row-major
    uint16_t* __restrict__ scores_sub,      // [qb, score_stride] (score_stride % 8 == 0!)
    int32_t qb,
    int32_t gn,
    int32_t g_start,
    int32_t score_stride) {
  auto pack_nonneg_f16 = [](float s) -> uint16_t {
    const float c = (s >= 0.0f) ? fminf(s, 65504.0f) : 0.0f;
    return static_cast<uint16_t>(__half_as_ushort(__float2half_rn(c)) & 0x7fffu);
  };

  if ((gn & 7) == 0 && (g_start & 7) == 0) {
    const int32_t gn8 = gn >> 3;
    const int64_t total8 = static_cast<int64_t>(qb) * gn8;
    const int64_t idx8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx8 >= total8) return;
    const int32_t lq = static_cast<int32_t>(idx8 / gn8);
    const int32_t j8 = static_cast<int32_t>(idx8 % gn8);
    const uint4* d_u4 = reinterpret_cast<const uint4*>(dot_tile);
    const int64_t r0 = static_cast<int64_t>(lq * 4) * gn8 + j8;

    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint4 v = d_u4[r0 + static_cast<int64_t>(h) * gn8];
      const __half2* h2 = reinterpret_cast<const __half2*>(&v);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __half22float2(h2[p]);
        sum[p * 2] += fmaxf(f.x, 0.0f);
        sum[p * 2 + 1] += fmaxf(f.y, 0.0f);
      }
    }
    uint4 out_v;
    uint16_t* o16 = reinterpret_cast<uint16_t*>(&out_v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      o16[i] = pack_nonneg_f16(sum[i] * 0.25f);
    }
    *reinterpret_cast<uint4*>(scores_sub + static_cast<int64_t>(lq) * score_stride + g_start + (j8 << 3)) = out_v;
    return;
  }

  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(qb) * gn;
  if (idx >= total) return;
  const int32_t lq = static_cast<int32_t>(idx / gn);
  const int32_t j = static_cast<int32_t>(idx % gn);
  const int64_t row0 = static_cast<int64_t>(lq * 4) * gn + j;
  const float s = (fmaxf(f16_to_f32(dot_tile[row0]), 0.0f) +
                   fmaxf(f16_to_f32(dot_tile[row0 + gn]), 0.0f) +
                   fmaxf(f16_to_f32(dot_tile[row0 + 2 * gn]), 0.0f) +
                   fmaxf(f16_to_f32(dot_tile[row0 + 3 * gn]), 0.0f)) * 0.25f;
  scores_sub[static_cast<int64_t>(lq) * score_stride + (g_start + j)] = pack_nonneg_f16(s);
}

__device__ __forceinline__ uint32_t warp_inclusive_sum(uint32_t v) {
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t prev = __shfl_up_sync(0xffffffffu, v, d);
    if (lane >= d) v += prev;
  }
  return v;
}

// Warp 0 scans counts in descending score order, first across chunks,
// then within the selected chunk. The winning lane publishes the new rank.
__device__ __forceinline__ void select_radix_bucket(
    const uint32_t* hist, const uint32_t* totals, int chunk_sz,
    uint32_t prefix, int shift, uint32_t mask,
    uint32_t& next, int& rank, uint32_t& exact_mask, int& done) {
  const int lane = threadIdx.x;
  if (lane >= 32) return;
  const int warps = static_cast<int>(blockDim.x) >> 5;
  const int w = warps - 1 - lane;
  const uint32_t cnt = w >= 0 ? totals[w] : 0;
  const uint32_t sum = warp_inclusive_sum(cnt);
  uint32_t rem = rank;
  const int first = __ffs(__ballot_sync(0xffffffffu, sum >= rem)) - 1;
  rem -= __shfl_sync(0xffffffffu, sum - cnt, first);
  const int end = (warps - first) * chunk_sz;
  for (int offset = 0; offset < chunk_sz; offset += 32) {
    const int bucket = end - 1 - offset - lane;
    const uint32_t n = hist[bucket];
    const uint32_t running = warp_inclusive_sum(n);
    const uint32_t win = __ballot_sync(0xffffffffu, running >= rem);
    if (win) {
      if (lane == __ffs(win) - 1) {
        next = prefix | (static_cast<uint32_t>(bucket) << shift);
        rank = rem - (running - n);
        if (running == rem) {
          exact_mask = mask;
          done = 1;
        }
      }
      break;
    }
    rem -= __shfl_sync(0xffffffffu, running, 31);
  }
}

// Each lane loads eight nonnegative FP16 scores. Compare two packed
// 15-bit keys at once by adding a bias that sets bit 15 exactly at the
// threshold. Neither half can carry into its neighbor. The score row is
// padded to eight keys, so the final load needs only a validity mask.
__device__ __forceinline__ void compact_f16_masks(
    const uint16_t* row, int base, int count, int words, uint32_t threshold,
    uint32_t exact_mask, bool exact, uint32_t* masks) {
  const uint32_t mask = (exact ? exact_mask : 0x7fffu) * 0x10001u;
  const uint32_t bias = (0x8000u - threshold) * 0x10001u;
  const int tid = threadIdx.x;
  const int threads = blockDim.x;
  for (int offset = 0; offset < 4 * words; offset += threads) {
    const int id = base + (offset + tid) * 8;
    const uint4 packed = id < count ? reinterpret_cast<const uint4*>(row)[id / 8]
                                    : make_uint4(0, 0, 0, 0);
    const uint32_t pairs[4] = {packed.x, packed.y, packed.z, packed.w};
    uint32_t keep = 0, ties = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t keys = pairs[j] & mask;
      const uint32_t ge = (keys + bias) & 0x80008000u;
      const uint32_t take = exact ? ge : ((keys + bias - 0x10001u) & 0x80008000u);
      const uint32_t tie = ge ^ take;
      keep |= (((take >> 15) & 1u) | (take >> 30)) << (2 * j);
      ties |= (((tie >> 15) & 1u) | (tie >> 30)) << (2 * j);
    }
    const uint32_t valid = (1u << min(8, max(0, count - id))) - 1u;
    const int shift = (tid & 3) * 8;
    keep = (keep & valid) << shift;
    ties = (ties & valid) << shift;
    #pragma unroll
    for (int delta = 1; delta <= 2; delta *= 2) {
      keep |= __shfl_xor_sync(0xffffffffu, keep, delta);
      ties |= __shfl_xor_sync(0xffffffffu, ties, delta);
    }
    if ((tid & 3) == 0) {
      const int word = (offset + tid) / 4;
      masks[word] = keep;
      masks[threads + word] = ties;
    }
  }
}

// The FP32 decode row has a float4-aligned stride. Eight lanes build
// one mask of 32 logical IDs, in sequence order even on an incomplete
// final word. Keep the full ordered key for exact cutoff ties.
__device__ __forceinline__ void compact_f32_masks(
    const float* row, int base, int count, int words, uint32_t threshold,
    uint32_t exact_mask, bool exact, uint32_t* masks) {
  const int tid = threadIdx.x;
  const int threads = blockDim.x;
  #pragma unroll 2
  for (int offset = 0; offset < 8 * words; offset += threads) {
    const int id = base + (offset + tid) * 4;
    float4 v = make_float4(0, 0, 0, 0);
    if (id + 3 < count) {
      v = reinterpret_cast<const float4*>(row)[id / 4];
    } else if (id < count) {
      v.x = row[id];
      if (id + 1 < count) v.y = row[id + 1];
      if (id + 2 < count) v.z = row[id + 2];
    }
    const float vals[4] = {v.x, v.y, v.z, v.w};
    uint32_t keep = 0, ties = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t key = float_to_ordered_u32(vals[j]);
      if (exact ? ((key & exact_mask) >= threshold) : (key > threshold)) keep |= 1u << j;
      if (!exact && key == threshold) ties |= 1u << j;
    }
    const uint32_t valid = (1u << min(4, max(0, count - id))) - 1u;
    const int shift = (tid & 7) * 4;
    keep = (keep & valid) << shift;
    ties = (ties & valid) << shift;
    #pragma unroll
    for (int delta = 1; delta <= 4; delta *= 2) {
      keep |= __shfl_xor_sync(0xffffffffu, keep, delta);
      ties |= __shfl_xor_sync(0xffffffffu, ties, delta);
    }
    if ((tid & 7) == 0) {
      const int word = (offset + tid) / 8;
      masks[word] = keep;
      masks[threads + word] = ties;
    }
  }
}

// Scan logical block IDs in order, keeping the lowest IDs among score ties.
// An exact bucket boundary selects the entire bucket (tie_budget == 0).
// Otherwise the final radix remainder gives the exact number of ties to take.
// Reuse the histogram for two 32-bit masks per thread and the histogram's
// warp totals for the CTA scan. This avoids atomic output reservation, a
// second traversal for ties and sorting 512 IDs after every sparse query.
template <typename Score>
__device__ __forceinline__ void compact_radix_topk(
    const Score* row, int count, int k, uint32_t threshold, uint32_t exact_mask,
    int tie_budget, uint32_t* masks, uint32_t* warp_totals, int32_t* selected) {
  const int tid = threadIdx.x;
  const int threads = blockDim.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int warps = threads >> 5;
  const bool exact = (tie_budget == 0);
  int written = 0;
  for (int base = 0; base < count && written < k; base += threads * 32) {
    const int words = min(threads, (count - base + 31) >> 5);
    if constexpr (sizeof(Score) == sizeof(uint16_t)) {
      compact_f16_masks(row, base, count, words, threshold, exact_mask, exact, masks);
    } else {
      compact_f32_masks(row, base, count, words, threshold, exact_mask, exact, masks);
    }
    __syncthreads();

    uint32_t keep = tid < words ? masks[tid] : 0u;
    uint32_t ties = tid < words ? masks[threads + tid] : 0u;
    // Each pass covers at most 1024 * 32 scores. The two counts fit in
    // independent 16-bit fields at every step of both inclusive scans.
    const uint32_t counts = (__popc(ties) << 16) | __popc(keep);
    const uint32_t local_sum = warp_inclusive_sum(counts);
    if (lane == 31) warp_totals[wid] = local_sum;
    __syncthreads();
    const uint32_t warp_count = lane < warps ? warp_totals[lane] : 0u;
    const uint32_t sums = warp_inclusive_sum(warp_count);
    const uint32_t total = __shfl_sync(0xffffffffu, sums, 31);
    const uint32_t before = __shfl_sync(0xffffffffu, sums - warp_count, wid) +
                            (local_sum - counts);
    const int earlier_ties = min(tie_budget, static_cast<int>(before >> 16));
    int pos = written + static_cast<int>(before & 0xffffu) + earlier_ties;
    int available = tie_budget - earlier_ties;
    if (available >= __popc(ties)) {
      keep |= ties;
    } else {
      // At most one mask per row needs a partial tie prefix.
      while (available-- > 0) {
        keep |= ties & (0u - ties);
        ties &= ties - 1u;
      }
    }
    while (keep) {
      selected[pos++] = base + tid * 32 + __ffs(keep) - 1;
      keep &= keep - 1u;
    }
    const int taken = min(tie_budget, static_cast<int>(total >> 16));
    written += static_cast<int>(total & 0xffffu) + taken;
    tie_budget -= taken;
  }
}

// Vectorized 2-Pass 11/4-bit Radix Top-K over 15-bit non-negative FP16 bit keys (8 keys/uint4!)
// Cuts 256K Prefill Indexer HBM traffic by 2.5x vs 3-pass FP32 Radix Top-K!
__global__ void qsa_indexer_radix_topk_f16_kernel(
    const uint16_t* __restrict__ scores,      // [num_q, score_stride] (score_stride % 8 == 0!)
    const int32_t* __restrict__ block_table,  // optional [max_blocks]
    int32_t* __restrict__ selected_blocks,    // [num_q, K_sel]
    int32_t* __restrict__ miss_blocks,        // optional [num_q, K_miss]
    int32_t* __restrict__ miss_count,         // optional [num_q]
    int32_t num_q,
    int32_t q_start_abs_pos,
    int32_t block_size,
    int32_t score_stride,
    int32_t K_sel,
    int32_t K_miss) {
  const int32_t q_idx = blockIdx.x;
  if (q_idx >= num_q) return;

  const int32_t q_abs_pos = q_start_abs_pos + q_idx;
  const int32_t num_complete = (q_abs_pos + 1) / block_size;
  int32_t* out_sel = selected_blocks + static_cast<int64_t>(q_idx) * K_sel;

  if (num_complete <= K_sel) {
    for (int32_t i = threadIdx.x; i < K_sel; i += blockDim.x) {
      out_sel[i] = (i < num_complete) ? i : -1;
    }
  } else {
    const uint16_t* row_scores = scores + static_cast<int64_t>(q_idx) * score_stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_chunk_sums[32];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_exact_mask;
    __shared__ int32_t s_k_rem;
    __shared__ int32_t s_done_early;

    if (threadIdx.x == 0) {
      s_prefix = 0u;
      s_exact_mask = 0x7fffu;
      s_k_rem = K_sel;
      s_done_early = 0;
    }
    __syncthreads();

    const int32_t num_vec8 = num_complete >> 3;
    const uint4* row_v8 = reinterpret_cast<const uint4*>(row_scores);
    const int32_t num_warps = blockDim.x >> 5;
    const int32_t wid = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;

    // Pass 0: Top 11 bits (bits 14..4 -> 2048 buckets), aggregating bucket-0 keys in registers!
    {
      for (int32_t i = threadIdx.x; i < 2048; i += blockDim.x) s_hist[i] = 0u;
      __syncthreads();

      uint32_t b0_cnt = 0u;
      auto accum_p0 = [&](uint32_t key) {
        if (key < 16u) {
          ++b0_cnt;
        } else {
          atomicAdd(&s_hist[(key >> 4) & 0x7ffu], 1u);
        }
      };

      for (int32_t v = threadIdx.x; v < num_vec8; v += blockDim.x) {
        const uint4 u = row_v8[v];
        accum_p0(u.x & 0x7fffu);
        accum_p0((u.x >> 16) & 0x7fffu);
        accum_p0(u.y & 0x7fffu);
        accum_p0((u.y >> 16) & 0x7fffu);
        accum_p0(u.z & 0x7fffu);
        accum_p0((u.z >> 16) & 0x7fffu);
        accum_p0(u.w & 0x7fffu);
        accum_p0((u.w >> 16) & 0x7fffu);
      }
      for (int32_t g = (num_vec8 << 3) + threadIdx.x; g < num_complete; g += blockDim.x) {
        accum_p0(static_cast<uint32_t>(row_scores[g]) & 0x7fffu);
      }
      b0_cnt = warp_reduce_sum_u32(b0_cnt);
      if (lane == 0 && b0_cnt > 0u) atomicAdd(&s_hist[0], b0_cnt);
      __syncthreads();

      const int32_t chunk_sz = 2048 / num_warps;
      uint32_t wsum = 0u;
      for (int32_t i = lane; i < chunk_sz; i += 32) {
        wsum += s_hist[wid * chunk_sz + i];
      }
      wsum = warp_reduce_sum_u32(wsum);
      if (lane == 0) s_chunk_sums[wid] = wsum;
      __syncthreads();

      select_radix_bucket(s_hist, s_chunk_sums, chunk_sz, 0u, 4, 0x7ff0u,
                          s_prefix, s_k_rem, s_exact_mask, s_done_early);
      __syncthreads();
    }

    // Pass 1: Bottom 4 bits (bits 3..0 -> 16 buckets), skipped if Pass 0 hit exact boundary!
    // Uses SWAR fast-skip over 8-key uint4 chunks (0 atomic collisions for non-matching chunks!).
    if (!s_done_early) {
      const uint32_t cur_prefix = s_prefix;
      if (threadIdx.x < 16) s_hist[threadIdx.x] = 0u;
      __syncthreads();

      const uint32_t bias_lo = (0x8000u - cur_prefix) * 0x10001u;
      const uint32_t cur_hi = cur_prefix + 16u;
      auto accum_p1 = [&](uint32_t key) {
        if ((key & 0x7ff0u) == cur_prefix) {
          atomicAdd(&s_hist[key & 0x0fu], 1u);
        }
      };

      for (int32_t v = threadIdx.x; v < num_vec8; v += blockDim.x) {
        const uint4 u = row_v8[v];
        const uint32_t p0 = u.x & 0x7fff7fffu;
        const uint32_t p1 = u.y & 0x7fff7fffu;
        const uint32_t p2 = u.z & 0x7fff7fffu;
        const uint32_t p3 = u.w & 0x7fff7fffu;
        if ((((p0 + bias_lo) | (p1 + bias_lo) | (p2 + bias_lo) | (p3 + bias_lo)) & 0x80008000u) != 0u) {
          if ((p0 & 0x7ff0u) == cur_prefix) atomicAdd(&s_hist[p0 & 0x0fu], 1u);
          if (((p0 >> 16) & 0x7ff0u) == cur_prefix) atomicAdd(&s_hist[(p0 >> 16) & 0x0fu], 1u);
          if ((p1 & 0x7ff0u) == cur_prefix) atomicAdd(&s_hist[p1 & 0x0fu], 1u);
          if (((p1 >> 16) & 0x7ff0u) == cur_prefix) atomicAdd(&s_hist[(p1 >> 16) & 0x0fu], 1u);
          if ((p2 & 0x7ff0u) == cur_prefix) atomicAdd(&s_hist[p2 & 0x0fu], 1u);
          if (((p2 >> 16) & 0x7ff0u) == cur_prefix) atomicAdd(&s_hist[(p2 >> 16) & 0x0fu], 1u);
          if ((p3 & 0x7ff0u) == cur_prefix) atomicAdd(&s_hist[p3 & 0x0fu], 1u);
          if (((p3 >> 16) & 0x7ff0u) == cur_prefix) atomicAdd(&s_hist[(p3 >> 16) & 0x0fu], 1u);
        }
      }
      (void)cur_hi;
      for (int32_t g = (num_vec8 << 3) + threadIdx.x; g < num_complete; g += blockDim.x) {
        accum_p1(static_cast<uint32_t>(row_scores[g]) & 0x7fffu);
      }
      __syncthreads();

      if (threadIdx.x == 0) {
        int32_t rem = s_k_rem;
        uint32_t chosen_b = 0;
        int32_t chosen_cnt = 0;
        for (int b = 15; b >= 0; --b) {
          int32_t c = static_cast<int32_t>(s_hist[b]);
          if (c >= rem) {
            chosen_b = static_cast<uint32_t>(b);
            chosen_cnt = c;
            break;
          }
          rem -= c;
        }
        s_prefix = cur_prefix | chosen_b;
        s_k_rem = rem;
        if (chosen_cnt == rem) {
          s_exact_mask = 0x7fffu;
          s_done_early = 1;
        }
      }
      __syncthreads();
    }

    compact_radix_topk(row_scores, num_complete, K_sel, s_prefix, s_exact_mask,
                       s_done_early ? 0 : s_k_rem, s_hist, s_chunk_sums, out_sel);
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

// Both the single-request and slotted paths use the same 11/11/10-bit
// selection and tie ordering. Launch one CTA for each score row.
__device__ __forceinline__ void select_decode_row(
    const float* row_scores, int32_t num_complete, int32_t K_sel, int32_t* out_sel) {
  // 2048 buckets (11 bits/pass = 8 KiB SMEM) + dynamic warp parallel scan sums (works for 256/512/1024t)!
  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_chunk_sums[32];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_exact_mask;
  __shared__ int32_t s_k_rem;
  __shared__ int32_t s_done_early;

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

  #pragma unroll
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
        atomicAdd(&s_hist[bucket], 1u);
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

    select_radix_bucket(s_hist, s_chunk_sums, chunk_sz, cur_prefix, shift,
                        pmask | (bmask << shift), s_prefix, s_k_rem, s_exact_mask, s_done_early);
    __syncthreads();
  }

  compact_radix_topk(row_scores, num_complete, K_sel, s_prefix, s_exact_mask,
                     s_done_early ? 0 : s_k_rem, s_hist, s_chunk_sums, out_sel);
}

// Stage 2: Vectorized 3-Pass 11/11/10-bit Radix Top-K (works for 256/512/1024 threads, 100% 16B aligned!)
__global__ void __launch_bounds__(1024) qsa_indexer_radix_topk_kernel(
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
    select_decode_row(row_scores, num_complete, K_sel, out_sel);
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
template <int kModeTag, bool kIsV = false>  // 0 = BF16, 1 = FP4, 2 = FP8, 3 = FWHT4, 4 = FWHT-K4V3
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
  } else if constexpr (kModeTag == 3 || (kModeTag == 4 && !kIsV)) {
    const int32_t packed_dim = head_dim >> 1;
    uint8_t packed = __ldg(&reinterpret_cast<const uint8_t*>(pool)[tok_slot_idx * packed_dim + (d >> 1)]);
    uint8_t nib = (d & 1) ? (packed >> 4) : (packed & 0x0Fu);
    float s;
    if (scales_per_tok == 1) {
      s = f16_to_f32(__ldg(&scales[tok_slot_idx]));
    } else {
      int32_t gsize = head_dim / max(1, scales_per_tok);
      s = f16_to_f32(__ldg(&scales[tok_slot_idx * scales_per_tok + (d / gsize)]));
    }
    return lm4_to_f32(nib) * s;
  } else if constexpr (kModeTag == 4 && kIsV) {
    const uint8_t* tok_base = reinterpret_cast<const uint8_t*>(pool) + tok_slot_idx * 96LL;
    const int32_t grp8 = d >> 3;
    const int32_t in_q = d & 7;
    const uint16_t mag16 = __ldg(&reinterpret_cast<const uint16_t*>(tok_base)[grp8]);
    const uint8_t sgn8 = __ldg(&tok_base[64 + grp8]);
    const uint8_t mag = static_cast<uint8_t>((mag16 >> (2 * in_q)) & 3u);
    const uint8_t sgn = static_cast<uint8_t>((sgn8 >> in_q) & 1u);
    const float s = f16_to_f32(__ldg(&scales[tok_slot_idx]));
    return lm3_to_f32(mag, sgn) * s;
  } else {
    uint8_t raw = __ldg(&reinterpret_cast<const uint8_t*>(pool)[tok_slot_idx * head_dim + d]);
    int32_t gsize = head_dim / max(1, scales_per_tok);
    float s = f16_to_f32(__ldg(&scales[tok_slot_idx * scales_per_tok + (d / gsize)]));
    return s_fp8_lut[raw] * s;
  }
}

// Hot VRAM / Direct-UVA Tier-1 Cold RAM block resolver (ZERO overhead on hot blocks!).
// When block_table[logical_blk] >= 0: reads from VRAM hot pool.
// When block_table[logical_blk] < 0 and cold_k_uva != nullptr: reads directly from
// cold_*_uva[phys_blk] over PCIe 4.0 UVA (identical per-block byte stride -> 100% bit-exact!).
template <int kModeTag>  // 0 = BF16, 1 = FP4, 2 = FP8
struct ResolvedKvBlock {
  const void* k_ptr;
  const void* v_ptr;
  const __half* ks_ptr;
  const __half* vs_ptr;
  int32_t blk_idx;
};

template <int kModeTag>
__device__ __forceinline__ ResolvedKvBlock<kModeTag> resolve_kv_block_hot_or_cold(
    int32_t logical_blk,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ idx_block_table,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const void* __restrict__ cold_k_uva,
    const void* __restrict__ cold_v_uva,
    const __half* __restrict__ cold_k_scales_uva,
    const __half* __restrict__ cold_v_scales_uva,
    int32_t cold_max_phys_blocks,
    const int32_t* __restrict__ stage_map = nullptr,
    const void* __restrict__ stage_k = nullptr,
    const void* __restrict__ stage_v = nullptr,
    const __half* __restrict__ stage_ks = nullptr,
    const __half* __restrict__ stage_vs = nullptr) {
  ResolvedKvBlock<kModeTag> res{k_pool, v_pool, k_scales, v_scales, -1};
  if (logical_blk < 0) return res;
  const int32_t slot = (block_table != nullptr) ? __ldg(&block_table[logical_blk]) : logical_blk;
  if (slot >= 0) {
    res.blk_idx = slot;
    return res;
  }
  if (cold_k_uva != nullptr && cold_v_uva != nullptr &&
      (kModeTag == 0 || (cold_k_scales_uva != nullptr && cold_v_scales_uva != nullptr))) {
    const int32_t phys =
        (idx_block_table != nullptr) ? __ldg(&idx_block_table[logical_blk]) : logical_blk;
    if (phys >= 0 && phys < cold_max_phys_blocks) {
      if (stage_map != nullptr) {
        const int32_t stg = __ldg(&stage_map[phys]);
        if (stg >= 0) {
          res.k_ptr = stage_k;
          res.v_ptr = stage_v;
          res.ks_ptr = stage_ks;
          res.vs_ptr = stage_vs;
          res.blk_idx = stg;
          return res;
        }
      }
      res.k_ptr = cold_k_uva;
      res.v_ptr = cold_v_uva;
      res.ks_ptr = cold_k_scales_uva;
      res.vs_ptr = cold_v_scales_uva;
      res.blk_idx = phys;
    }
  }
  return res;
}

// GPU-Only Zero-Host-Sync Cold-UVA Unique Block Discovery + Coalesced VRAM Staging!
// Eliminates redundant PCIe reads when multiple queries (Prefill T=2048 or MTP M=2..8) share
// the same cold blocks (since mapped host memory bypasses GPU L2 cache across CTAs!).
//   - 100% GPU-only (ZERO host sync, 100% CUDA Graph capturable!)
//   - Byte-for-byte identical copy -> 100% bit-exact (`==`) vs Hot VRAM & un-staged Direct UVA!
//   - Overflow-safe: if unique cold blocks > max_stage_slots, excess blocks stay -3 in stage_map
//     and seamlessly fall back to Direct UVA!
__global__ void qsa_discover_cold_blocks_kernel(
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ idx_block_table,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ d_seq_len,
    int32_t num_q,
    int32_t host_start_pos,
    int32_t block_size,
    int32_t sel_rows,
    int32_t K_sel,
    int32_t cold_max_phys_blocks,
    int32_t max_stage_slots,
    int32_t skip_in_chunk,
    int32_t* __restrict__ d_cold_cnt,
    int32_t* __restrict__ d_stage_map,
    int32_t* __restrict__ d_phys_list) {
  const int32_t start_pos = (d_seq_len != nullptr) ? max(0, (*d_seq_len) - num_q) : host_start_pos;
  const int32_t last_complete = (start_pos + num_q) / block_size;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  auto claim_logical = [&](int32_t bid) {
    if (bid < 0) return;
    if (skip_in_chunk && bid * block_size >= start_pos) return;
    if (__ldg(&block_table[bid]) >= 0) return;
    const int32_t phys = (idx_block_table != nullptr) ? __ldg(&idx_block_table[bid]) : bid;
    if (phys < 0 || phys >= cold_max_phys_blocks) return;
    if (d_stage_map[phys] != -1) return;
    if (atomicCAS(&d_stage_map[phys], -1, -2) == -1) {
      const int32_t s = atomicAdd(d_cold_cnt, 1);
      if (s < max_stage_slots) {
        d_phys_list[s] = phys;
        d_stage_map[phys] = s;
      } else {
        d_stage_map[phys] = -3;
      }
    }
  };

  if (selected_blocks != nullptr && K_sel > 0 && last_complete > K_sel) {
    const int32_t actual_rows = (sel_rows > 1) ? num_q : 1;
    const int64_t total_sel = static_cast<int64_t>(actual_rows) * K_sel;
    for (int64_t i = tid; i < total_sel; i += stride) {
      claim_logical(__ldg(&selected_blocks[i]));
    }
  } else {
    for (int64_t bid = tid; bid < last_complete; bid += stride) {
      claim_logical(static_cast<int32_t>(bid));
    }
  }

  for (int64_t q = tid; q < num_q; q += stride) {
    const int32_t q_abs = start_pos + static_cast<int32_t>(q);
    if (((q_abs + 1) % block_size) != 0) {
      claim_logical((q_abs + 1) / block_size);
    }
  }
}

__global__ void qsa_stage_cold_uva_blocks_kernel(
    const int32_t* __restrict__ d_cold_cnt,
    const int32_t* __restrict__ d_phys_list,
    const void* __restrict__ cold_k_uva,
    const void* __restrict__ cold_v_uva,
    const __half* __restrict__ cold_ks_uva,
    const __half* __restrict__ cold_vs_uva,
    void* __restrict__ stage_k,
    void* __restrict__ stage_v,
    __half* __restrict__ stage_ks,
    __half* __restrict__ stage_vs,
    int32_t max_stage_slots,
    int32_t blk_vec16,   // block_bytes / 16 (always exact multiple of 32: 32 FP4, 64 FP8, 128 BF16)
    int32_t sc_u16) {    // scale_bytes / 2 (0 BF16, 4 FP8, 64 FP4)
  const int32_t total = min(*d_cold_cnt, max_stage_slots);
  if (total <= 0) return;

  const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t total_warps = (gridDim.x * blockDim.x) >> 5;

  const uint4* src_k = reinterpret_cast<const uint4*>(cold_k_uva);
  const uint4* src_v = reinterpret_cast<const uint4*>(cold_v_uva);
  uint4* dst_k = reinterpret_cast<uint4*>(stage_k);
  uint4* dst_v = reinterpret_cast<uint4*>(stage_v);

  for (int32_t s = warp_id; s < total; s += total_warps) {
    const int32_t phys = d_phys_list[s];
    const int64_t src_off = static_cast<int64_t>(phys) * blk_vec16;
    const int64_t dst_off = static_cast<int64_t>(s) * blk_vec16;
    for (int32_t i = lane; i < blk_vec16; i += 32) {
      dst_k[dst_off + i] = src_k[src_off + i];
      dst_v[dst_off + i] = src_v[src_off + i];
    }
    if (sc_u16 > 0 && cold_ks_uva != nullptr && cold_vs_uva != nullptr) {
      const int64_t sc_src_off = static_cast<int64_t>(phys) * sc_u16;
      const int64_t sc_dst_off = static_cast<int64_t>(s) * sc_u16;
      for (int32_t i = lane; i < sc_u16; i += 32) {
        stage_ks[sc_dst_off + i] = cold_ks_uva[sc_src_off + i];
        stage_vs[sc_dst_off + i] = cold_vs_uva[sc_src_off + i];
      }
    }
  }
}

struct ColdStageBuffers {
  const int32_t* stage_map = nullptr;
  const void* stage_k = nullptr;
  const void* stage_v = nullptr;
  const __half* stage_ks = nullptr;
  const __half* stage_vs = nullptr;
};

static Status try_stage_cold_blocks_in_workspace(
    const QsaLayerCacheView& cache,
    const TensorView& selected_blocks,
    const int32_t* d_seq_len,
    int32_t num_q,
    int32_t host_start_pos,
    int32_t scales_per_tok,
    int32_t sel_rows,
    int32_t K_sel,
    bool skip_in_chunk,
    void* ws_ptr,
    size_t ws_bytes,
    cudaStream_t stream,
    ColdStageBuffers& out) {
  out = {};
  if (cache.cold_prefetched || num_q < 2 || ws_ptr == nullptr || cache.block_table.empty() ||
      cache.cold_k_uva_ptr == nullptr || cache.cold_v_uva_ptr == nullptr ||
      cache.cold_max_phys_blocks <= 0) {
    return Status::ok();
  }
  const bool need_scales = (cache.kv_mode != KvMode::Bf16Tiered);
  if (need_scales && (cache.cold_k_scales_uva_ptr == nullptr || cache.cold_v_scales_uva_ptr == nullptr)) {
    return Status::ok();
  }
  const size_t elem_bytes_per_tok =
      (cache.kv_mode == KvMode::Bf16Tiered)
          ? (static_cast<size_t>(cache.head_dim) * 2ULL)
          : ((cache.kv_mode == KvMode::Fp4Vram) ? (static_cast<size_t>(cache.head_dim) / 2ULL)
                                                : static_cast<size_t>(cache.head_dim));
  const size_t blk_bytes = static_cast<size_t>(cache.num_kv_heads_local) *
                           static_cast<size_t>(cache.block_size) * elem_bytes_per_tok;
  if ((blk_bytes & 15ULL) != 0ULL) return Status::ok();
  const size_t sc_bytes =
      need_scales ? (static_cast<size_t>(cache.num_kv_heads_local) *
                     static_cast<size_t>(cache.block_size) *
                     static_cast<size_t>(std::max<int32_t>(1, scales_per_tok)) * sizeof(__half))
                  : 0ULL;
  const size_t per_slot_bytes = 2ULL * blk_bytes + 2ULL * sc_bytes;

  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const size_t usable = std::min<size_t>(ws_bytes, 60ULL * 1024 * 1024);
  const size_t cnt_bytes = 256ULL;
  const size_t map_bytes = align256(static_cast<size_t>(cache.cold_max_phys_blocks) * sizeof(int32_t));
  const size_t overhead = cnt_bytes + map_bytes + 2048ULL;
  if (usable <= overhead + 64ULL * (per_slot_bytes + sizeof(int32_t))) {
    return Status::ok();
  }
  const int32_t max_stage_slots = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(cache.cold_max_phys_blocks),
      (usable - overhead) / (per_slot_bytes + sizeof(int32_t))));
  if (max_stage_slots < 64) return Status::ok();

  uint8_t* cur = reinterpret_cast<uint8_t*>(ws_ptr);
  auto bump = [&](size_t nb) -> void* {
    void* p = cur;
    cur += align256(nb);
    return p;
  };
  int32_t* d_cold_cnt = reinterpret_cast<int32_t*>(bump(sizeof(int32_t)));
  int32_t* d_stage_map = reinterpret_cast<int32_t*>(
      bump(static_cast<size_t>(cache.cold_max_phys_blocks) * sizeof(int32_t)));
  int32_t* d_phys_list = reinterpret_cast<int32_t*>(
      bump(static_cast<size_t>(max_stage_slots) * sizeof(int32_t)));
  void* d_stage_k = bump(static_cast<size_t>(max_stage_slots) * blk_bytes);
  void* d_stage_v = bump(static_cast<size_t>(max_stage_slots) * blk_bytes);
  __half* d_stage_ks =
      (sc_bytes > 0) ? reinterpret_cast<__half*>(bump(static_cast<size_t>(max_stage_slots) * sc_bytes))
                     : nullptr;
  __half* d_stage_vs =
      (sc_bytes > 0) ? reinterpret_cast<__half*>(bump(static_cast<size_t>(max_stage_slots) * sc_bytes))
                     : nullptr;

  AIT_CUDA_CHECK(cudaMemsetAsync(d_cold_cnt, 0, sizeof(int32_t), stream));
  AIT_CUDA_CHECK(cudaMemsetAsync(
      d_stage_map, 0xFF, static_cast<size_t>(cache.cold_max_phys_blocks) * sizeof(int32_t), stream));

  const int32_t disc_ctas = (num_q >= 64) ? 56 : 16;
  qsa_discover_cold_blocks_kernel<<<disc_ctas, 256, 0, stream>>>(
      cache.block_table.as<int32_t>(),
      cache.indexer_block_table.empty() ? nullptr : cache.indexer_block_table.as<int32_t>(),
      selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
      d_seq_len,
      num_q, host_start_pos, cache.block_size, sel_rows, K_sel,
      cache.cold_max_phys_blocks, max_stage_slots, skip_in_chunk ? 1 : 0,
      d_cold_cnt, d_stage_map, d_phys_list);
  auto st = cuda_status(cudaGetLastError(), "qsa_discover_cold_blocks_kernel");
  if (!st) return st;

  qsa_stage_cold_uva_blocks_kernel<<<112, 256, 0, stream>>>(
      d_cold_cnt, d_phys_list,
      cache.cold_k_uva_ptr, cache.cold_v_uva_ptr,
      reinterpret_cast<const __half*>(cache.cold_k_scales_uva_ptr),
      reinterpret_cast<const __half*>(cache.cold_v_scales_uva_ptr),
      d_stage_k, d_stage_v, d_stage_ks, d_stage_vs,
      max_stage_slots, static_cast<int32_t>(blk_bytes >> 4), static_cast<int32_t>(sc_bytes >> 1));
  st = cuda_status(cudaGetLastError(), "qsa_stage_cold_uva_blocks_kernel");
  if (!st) return st;

  out.stage_map = d_stage_map;
  out.stage_k = d_stage_k;
  out.stage_v = d_stage_v;
  out.stage_ks = d_stage_ks;
  out.stage_vs = d_stage_vs;
  return Status::ok();
}

// Unified 8-Warp GQA-Shared Sparse FlashAttention Kernel (templated by KvMode for max speed!)
//   - 1 CTA per (query token q_idx, kv_head hkv) -> 8 warps = 8 Q heads sharing 1 KV head in SMEM!
//   - Supports CUDA Graph dynamic *d_seq_len, Split-KV via gridDim.z, AND Direct-UVA Cold-KV!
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
    const int32_t* __restrict__ idx_block_table,   // optional [max_blocks] logical->phys for Cold UVA
    const void* __restrict__ cold_k_uva,           // optional Tier-1 Cold RAM UVA K archive
    const void* __restrict__ cold_v_uva,           // optional Tier-1 Cold RAM UVA V archive
    const __half* __restrict__ cold_k_scales_uva,  // optional Tier-1 Cold RAM UVA K scales
    const __half* __restrict__ cold_v_scales_uva,  // optional Tier-1 Cold RAM UVA V scales
    int32_t cold_max_phys_blocks,
    const int32_t* __restrict__ stage_map,         // optional GPU-staged cold block map [max_phys]
    const void* __restrict__ stage_k,
    const void* __restrict__ stage_v,
    const __half* __restrict__ stage_ks,
    const __half* __restrict__ stage_vs,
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
  constexpr bool kIsFwht = (kModeTag == 3 || kModeTag == 4);
  float q_reg[8];
  float acc_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (active_head) {
    const __nv_bfloat16* qp = q_in + (static_cast<int64_t>(q_idx) * Hq + hq) * kD;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      q_reg[r] = bf16_to_f32(qp[lane + r * 32]) * softmax_scale;
    }
    if constexpr (kIsFwht) {
      fwht256_forward_warp_strided32_8f(q_reg, lane);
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
      const auto res = resolve_kv_block_hot_or_cold<kModeTag>(
          blk_id, block_table, idx_block_table, k_pool, v_pool, k_scales, v_scales,
          cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva, cold_max_phys_blocks,
          stage_map, stage_k, stage_v, stage_ks, stage_vs);
      const bool in_chunk_all = (k_chunk != nullptr && base_pos >= start_pos &&
                                 base_pos + valid_cnt <= start_pos + num_q);
      if (res.blk_idx < 0 && !in_chunk_all) {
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
            int64_t tok_slot = (static_cast<int64_t>(res.blk_idx) * Hkv + hkv) * block_size + tb;
            sK[tb][d] = load_kv_elem_t<kModeTag, false>(res.k_ptr, res.ks_ptr, s_fp8_lut, tok_slot, kD, scales_per_tok, d);
            sV[tb][d] = load_kv_elem_t<kModeTag, true>(res.v_ptr, res.vs_ptr, s_fp8_lut, tok_slot, kD, scales_per_tok, d);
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
      acc_reg[r] *= inv_l;
    }
    if constexpr (kIsFwht) {
      fwht256_inverse_warp_strided32_8f(acc_reg, lane);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      int32_t d = lane + r * 32;
      float val = acc_reg[r];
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

// Merge FlashDecoding splits + optional FWHT-256 inverse epilogue + fused sigmoid(output_gate)
template <bool kApplyFwhtInv = false>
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
  if constexpr (kApplyFwhtInv) {
    __shared__ float s_fwht[8][36];
    val = fwht256_butterfly_block256(val, d, s_fwht) * (0.0625f * fwht256_sign_f32(d));
  }
  int64_t out_off = static_cast<int64_t>(qh) * kD + d;
  if (gate_in != nullptr) {
    val *= sigmoid_f32(bf16_to_f32(gate_in[out_off]));
  }
  out_bf16[out_off] = f32_to_bf16(val);
}

// ===========================================================================
// 4B. Tensor-Core Accelerated QSA FlashAttention-2 (Dense cuBLAS + Sparse mma.m16n8k16)
//     1) Dense causal prefill (<=2K, Hkv==1): ZERO-transpose cuBLAS TC FlashAttention-2
//        with causal triangle skip + exact FP32 SMEM softmax + vectorized output gate!
//     2) Sparse long-context prefill (>2K..256K) & Decode Split-KV (Hq/Hkv == 8, D == 256):
//        Native sm_86 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 with coalesced
//        uint32/uint2/uint4 FP4/FP8/BF16 block dequantization (100% MMA lane utilization!).
// ===========================================================================
__device__ __forceinline__ void qsa_mma_m16n8k16_bf16_f32(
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

__device__ __forceinline__ void qsa_mma_m16n8k16_f16_f16(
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

__device__ __forceinline__ uint32_t qsa_pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

__device__ __forceinline__ uint32_t qsa_smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void qsa_ldmatrix_x4(uint32_t (&r)[4], uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(smem_addr));
}

__device__ __forceinline__ void qsa_ldmatrix_x2(uint32_t (&r)[2], uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(r[0]), "=r"(r[1])
      : "r"(smem_addr));
}

__device__ __forceinline__ void qsa_ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(smem_addr));
}

__device__ __forceinline__ void qsa_mma_m16n8k32_s8_s32(
    int32_t (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]));
}

// 102-TOPS sm_86 INT8 Tensor Core QSA Indexer Scorer (mma.m16n8k32.s8 + Zero-I2F 0x4B400000!)
//   - Each 256-thread (8-warp) CTA pins 64 queries (256 Q rows = 32 KiB) in registers (bq[4][4][2] = 32 regs!),
//     then reuses the EXACT same 32 KiB SMEM as 3x 8 KiB K stages + 768 B K-scale staging -> 32,768 B total
//     (guarantees 2 CTAs/SM = 16 warps/SM on sm_86 with 0 spills!).
//   - Handles arbitrary `qb` and arbitrary `key_count` (ZERO cuBLAS fallback, ZERO dot_tile HBM!).
template <int kTilesPerCta>
__global__ void __launch_bounds__(256, 2) qsa_indexer_score_tile_i8_kernel(
    const int8_t* __restrict__ k,          // [key_count, 128]
    const float* __restrict__ k_scales,    // [key_count]
    const int8_t* __restrict__ q,          // [qb * 4, 128]
    const float* __restrict__ q_scales,    // [qb * 4]
    uint16_t* __restrict__ scores,         // [qb, stride]
    int32_t stride,
    int32_t qb,
    int32_t g_start,
    int32_t key_count) {
  constexpr int kRows = 64, qRows = 256;
  constexpr int kFragments = 4, qFragments = 4;
  // Exactly 32,768 bytes SMEM (fits 2 CTAs/SM in default 64 KiB SMEM carveout!):
  //   Phase 1: sm[0..255] stages 256 Q rows (32 KiB)
  //   Phase 2: sm[0..191] holds 3x 8 KiB K stages; sm[192..197] holds 3x 64 FP32 k_scales (768 B)!
  __shared__ __align__(16) int8_t sm[qRows][128];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..7
  const int lane = tid & 31;  // 0..31
  const int qw = wid * 32;    // warp owns 32 Q rows = 8 queries x 4 heads
  const int q_base = blockIdx.x * qRows;
  const int q_total_rows = qb * 4;

  // 1. Stage 64 queries (256 rows x 128 B = 32 KiB) into XOR-swizzled SMEM
  #pragma unroll
  for (int i = 0; i < qRows * 8; i += 256) {
    const int idx16 = i + tid;
    const int r = idx16 >> 3;
    const int col = idx16 & 7;
    const int qr = q_base + r;
    const bool valid = (qr < q_total_rows);
    const uint32_t dst = qsa_smem_u32(&sm[r][(col ^ (r & 7)) * 16]);
    const int8_t* src = valid ? (q + static_cast<int64_t>(qr) * 128 + col * 16) : q;
    const int nbytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();

  // Pin Q fragments in registers: 4 k32-steps x 4 qFragments x 2 regs = ONLY 32 regs/thread!
  uint32_t bq[4][qFragments][2];
  #pragma unroll
  for (int d = 0; d < 4; ++d) {
    #pragma unroll
    for (int j = 0; j < qFragments; ++j) {
      const int r = qw + j * 8 + (lane & 7);
      const int c16 = (2 * d + ((lane >> 3) & 1)) ^ (r & 7);
      qsa_ldmatrix_x2(bq[d][j], qsa_smem_u32(&sm[r][c16 * 16]));
    }
  }
  const int t = lane & 3;
  float qs_a[qFragments], qs_b[qFragments];
  #pragma unroll
  for (int j = 0; j < qFragments; ++j) {
    const int r0 = q_base + qw + j * 8 + 2 * t;
    qs_a[j] = (r0 < q_total_rows) ? __ldg(&q_scales[r0]) : 0.0f;
    qs_b[j] = (r0 + 1 < q_total_rows) ? __ldg(&q_scales[r0 + 1]) : 0.0f;
  }
  __syncthreads();

  float* s_ksc = reinterpret_cast<float*>(&sm[192][0]);  // [3 * 64] = 768 B inside unused sm[192..255]!

  // 2. 3-stage cp.async K pipeline (stages 0, 1, 2 occupy sm[0..63], sm[64..127], sm[128..191])
  const int first = blockIdx.y * kRows * kTilesPerCta;
  if (first >= key_count) return;
  const int available = min(kTilesPerCta, (key_count - first + kRows - 1) / kRows);

  auto stage_k = [&](int tile_it, int slot) {
    const int k_tile_base = first + tile_it * kRows;
    const int row_off = slot * kRows;
    #pragma unroll
    for (int i = 0; i < kRows * 8; i += 256) {
      const int idx16 = i + tid;
      const int r = idx16 >> 3;
      const int col = idx16 & 7;
      const int gk = k_tile_base + r;
      const bool valid = (gk < key_count);
      const uint32_t dst = qsa_smem_u32(&sm[row_off + r][(col ^ (r & 7)) * 16]);
      const int8_t* src = valid ? (k + static_cast<int64_t>(gk) * 128 + col * 16) : k;
      const int nbytes = valid ? 16 : 0;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
    }
    if (tid < kRows) {
      const int gk = k_tile_base + tid;
      s_ksc[slot * kRows + tid] = (gk < key_count) ? __ldg(&k_scales[gk]) : 0.0f;
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  stage_k(0, 0);
  if (available > 1) stage_k(1, 1);

  const int odd = lane & 1;
  const int g_in_16 = (lane >> 2) + 8 * odd;
  const int q_warp_base = (q_base + qw) >> 2;
  const int q_in_frag = (lane >> 1) & 1;

  #pragma unroll 1
  for (int it = 0; it < available; ++it) {
    const int slot = it % 3;
    const int row_off = slot * kRows;
    const int k_base = first + it * kRows;

    if (it + 1 < available) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    if (it + 2 < available) {
      stage_k(it + 2, (it + 2) % 3);
    }

    // Zero-I2F 0x4B400000 bias (|dot| <= 128*127*127 = 2,064,512 < 2^22 -> 100% bit-exact FP32!)
    int32_t dots[kFragments][qFragments][4];
    #pragma unroll
    for (int i = 0; i < kFragments; ++i) {
      #pragma unroll
      for (int j = 0; j < qFragments; ++j) {
        dots[i][j][0] = 0x4B400000;
        dots[i][j][1] = 0x4B400000;
        dots[i][j][2] = 0x4B400000;
        dots[i][j][3] = 0x4B400000;
      }
    }

    #pragma unroll
    for (int d = 0; d < 4; ++d) {
      uint32_t ak[kFragments][4];
      #pragma unroll
      for (int i = 0; i < kFragments; ++i) {
        const int r = i * 16 + (lane & 15);
        const int c16 = (2 * d + (lane >> 4)) ^ (r & 7);
        qsa_ldmatrix_x4(ak[i], qsa_smem_u32(&sm[row_off + r][c16 * 16]));
      }
      #pragma unroll
      for (int i = 0; i < kFragments; ++i) {
        #pragma unroll
        for (int j = 0; j < qFragments; ++j) {
          qsa_mma_m16n8k32_s8_s32(dots[i][j], ak[i], bq[d][j]);
        }
      }
    }

    #pragma unroll
    for (int i = 0; i < kFragments; ++i) {
      const int local_k = i * 16 + g_in_16;
      const int key = k_base + local_k;
      const float ksc = s_ksc[slot * kRows + local_k];
      const bool valid_k = (key < key_count);
      const int out_col = g_start + key;
      #pragma unroll
      for (int j = 0; j < qFragments; ++j) {
        const float d0 = fmaxf(__int_as_float(dots[i][j][0]) - 12582912.0f, 0.0f);
        const float d1 = fmaxf(__int_as_float(dots[i][j][1]) - 12582912.0f, 0.0f);
        const float d2 = fmaxf(__int_as_float(dots[i][j][2]) - 12582912.0f, 0.0f);
        const float d3 = fmaxf(__int_as_float(dots[i][j][3]) - 12582912.0f, 0.0f);
        const float s_lo = d0 * qs_a[j] + d1 * qs_b[j];
        const float s_hi = d2 * qs_a[j] + d3 * qs_b[j];
        const float other = __shfl_xor_sync(0xffffffffu, odd ? s_lo : s_hi, 1);
        const int query = q_warp_base + j * 2 + q_in_frag;
        if (valid_k && query < qb) {
          const float score = fminf(65504.0f, ((odd ? s_hi : s_lo) + other) * ksc);
          scores[query * stride + out_col] =
              __half_as_ushort(__float2half_rn(score)) & 0x7fffu;
        }
      }
    }
  }
}

// Each CTA reuses 32 queries (4 heads each) across up to four tiles of
// 64 complete key blocks. Keep the same FP16 MMA order as the original
// single-tile path. Unaligned suffixes stay on the cuBLAS path.
constexpr int kIndexerTiles = 4;
__global__ void __launch_bounds__(128) qsa_indexer_score_tile_f16_kernel(
    const __half* __restrict__ k, const __half* __restrict__ q,
    uint16_t* __restrict__ scores, int32_t stride, int32_t key_count) {
  constexpr int kRows = 64, qRows = 128;
  constexpr int kFragments = 4, qFragments = 4;
  __shared__ __align__(16) __half sm[2 * kRows][128];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int qw = (tid >> 5) * 32;
  const int q_base = blockIdx.x * qRows;

  auto stage = [&](const __half* src, int dest, int rows) {
    #pragma unroll
    for (int i = 0; i < rows * 16; i += 128) {
      const int r = (i + tid) >> 4, col = tid & 15;
      const uint32_t dst = qsa_smem_u32(&sm[r + dest][(col ^ (r & 7)) * 8]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :: "r"(dst), "l"(src + (i + tid) * 8) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  auto wait_tile = []() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
  };

  // Each warp owns eight queries. Once Q is in registers all 32 KiB
  // of shared memory can be reused for two alternating key buffers.
  stage(q + q_base * 128, 0, qRows);
  wait_tile();
  uint32_t bq[8][qFragments][2];
  #pragma unroll
  for (int d = 0; d < 16; d += 2) {
    #pragma unroll
    for (int j = 0; j < qFragments; ++j) {
      const int r = qw + j * 8 + (lane & 7);
      const int col = (d + ((lane >> 3) & 1)) ^ (r & 7);
      qsa_ldmatrix_x2(bq[d / 2][j], qsa_smem_u32(&sm[r][col * 8]));
    }
  }
  __syncthreads();

  const int first = blockIdx.y * kRows * kIndexerTiles;
  const int available = min(kIndexerTiles, (key_count - first) / kRows);
  stage(k + first * 128, 0, kRows);
  #pragma unroll 2
  for (int it = 0; it < available; ++it) {
    const int k_base = first + it * kRows;
    const int buf = (it & 1) * kRows;
    wait_tile();
    if (it + 1 < available) stage(k + (k_base + kRows) * 128, kRows - buf, kRows);
    uint32_t dots[kFragments][qFragments][2] = {};
    #pragma unroll
    for (int d = 0; d < 16; d += 2) {
      uint32_t ak[kFragments][4];
      #pragma unroll
      for (int i = 0; i < kFragments; ++i) {
        const int r = i * 16 + (lane & 15);
        const int col = (d + (lane >> 4)) ^ (r & 7);
        qsa_ldmatrix_x4(ak[i], qsa_smem_u32(&sm[r + buf][col * 8]));
      }
      #pragma unroll
      for (int i = 0; i < kFragments; ++i) {
        #pragma unroll
        for (int j = 0; j < qFragments; ++j)
          qsa_mma_m16n8k16_f16_f16(dots[i][j], ak[i], bq[d / 2][j]);
      }
    }

    // A lane pair contains heads 0..3 for two keys eight rows apart.
    // Exchange the other half of each pair before reducing in head order.
    const int odd = lane & 1;
    #pragma unroll
    for (int i = 0; i < kFragments; ++i) {
      const int key = k_base + i * 16 + (lane >> 2) + 8 * odd;
      #pragma unroll
      for (int j = 0; j < qFragments; ++j) {
        const uint32_t a = dots[i][j][0], b = dots[i][j][1];
        const uint32_t other = __shfl_xor_sync(0xffffffffu, odd ? a : b, 1);
        const uint32_t lo = odd ? other : a;
        const uint32_t hi = odd ? b : other;
        const float2 h01 = __half22float2(*reinterpret_cast<const __half2*>(&lo));
        const float2 h23 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
        const float sum = fmaxf(h01.x, 0.f) + fmaxf(h01.y, 0.f) +
                          fmaxf(h23.x, 0.f) + fmaxf(h23.y, 0.f);
        const int query = (q_base + qw) / 4 + j * 2 + ((lane >> 1) & 1);
        const float score = fminf(65504.f, sum * 0.25f);
        scores[query * stride + key] = __half_as_ushort(__float2half_rn(score)) & 0x7fffu;
      }
    }
  }
}

// ZERO-SMEM pure-register FP16 SIMD dequantization (prmt.b32 FP4/LM4/LM3 / SWAR FP8 + __hmul2)
// Writes 128-bit uint4 to XOR-swizzled SMEM row (`chunk = lane ^ (row & 7)` -> ZERO bank conflicts!).
template <int kModeTag, bool kIsV = false>  // 1 = FP4-g16, 2 = FP8-E4M3, 3 = FWHT4, 4 = FWHT-K4V3
__device__ __forceinline__ void qsa_dequant_tok_8dims_warp_f16_swizzled(
    const void* __restrict__ pool,
    const __half* __restrict__ scales,
    int64_t tok_slot,
    int32_t scales_per_tok,
    int32_t lane,
    int32_t row_id,
    __half* __restrict__ dst_row) {
  if constexpr (kModeTag == 3 || (kModeTag == 4 && !kIsV)) {
    const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(pool)[tok_slot * 32LL + lane]);
    __half s_h;
    if (scales_per_tok == 1) {
      s_h = __ldg(scales + tok_slot);
    } else {
      const int32_t g = (lane * 8) / (256 / scales_per_tok);
      s_h = __ldg(&scales[tok_slot * scales_per_tok + g]);
    }
    qsa_dequant_lm4_u32_to_f16_swizzled(packed, s_h, lane, row_id, dst_row);
    return;
  } else if constexpr (kModeTag == 4 && kIsV) {
    const uint8_t* tok_base = reinterpret_cast<const uint8_t*>(pool) + tok_slot * 96LL;
    const uint32_t mag16 = __ldg(reinterpret_cast<const uint16_t*>(tok_base) + lane);
    const uint32_t sgn8 = __ldg(tok_base + 64 + lane);
    const __half s_h = __ldg(scales + tok_slot);
    qsa_dequant_lm3_to_f16_swizzled(mag16, sgn8, s_h, lane, row_id, dst_row);
    return;
  }
  uint4 out_v;
  __half2* h2 = reinterpret_cast<__half2*>(&out_v);
  if constexpr (kModeTag == 1) {
    const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(pool)[tok_slot * 32LL + lane]);
    const int32_t g = lane >> 1;  // group_size = 16 -> 2 lanes per group
    const __half2 sc2 = __half2half2(__ldg(&scales[tok_slot * scales_per_tok + g]));
    const uint32_t m03 = __byte_perm(0x3E3C3800u, 0x46444240u, packed & 0x7777u);
    const uint32_t p1 = packed >> 16;
    const uint32_t m47 = __byte_perm(0x3E3C3800u, 0x46444240u, p1 & 0x7777u);
    const uint32_t u01 = __byte_perm(0u, m03, 0x5040u) | ((packed & 0x0008u) << 12) | ((packed & 0x0080u) << 24);
    const uint32_t u23 = __byte_perm(0u, m03, 0x7060u) | ((packed & 0x0800u) << 4)  | ((packed & 0x8000u) << 16);
    const uint32_t u45 = __byte_perm(0u, m47, 0x5040u) | ((p1 & 0x0008u) << 12)     | ((p1 & 0x0080u) << 24);
    const uint32_t u67 = __byte_perm(0u, m47, 0x7060u) | ((p1 & 0x0800u) << 4)      | ((p1 & 0x8000u) << 16);
    h2[0] = __hmul2(*reinterpret_cast<const __half2*>(&u01), sc2);
    h2[1] = __hmul2(*reinterpret_cast<const __half2*>(&u23), sc2);
    h2[2] = __hmul2(*reinterpret_cast<const __half2*>(&u45), sc2);
    h2[3] = __hmul2(*reinterpret_cast<const __half2*>(&u67), sc2);
  } else {
    const uint2 packed = __ldg(&reinterpret_cast<const uint2*>(pool)[tok_slot * 32LL + lane]);
    __half s_h;
    if (scales_per_tok == 1) {
      s_h = __ldg(scales + tok_slot);
    } else {
      const int32_t gsize = 256 / scales_per_tok;
      const int32_t g = (lane * 8) / gsize;
      s_h = __ldg(&scales[tok_slot * scales_per_tok + g]);
    }
    const __half2 sc2 = __half2half2(s_h);
    h2[0] = __hmul2(qsa_fp8_u01_to_h2(__byte_perm(0u, packed.x, 0x5040u)), sc2);
    h2[1] = __hmul2(qsa_fp8_u01_to_h2(__byte_perm(0u, packed.x, 0x7060u)), sc2);
    h2[2] = __hmul2(qsa_fp8_u01_to_h2(__byte_perm(0u, packed.y, 0x5040u)), sc2);
    h2[3] = __hmul2(qsa_fp8_u01_to_h2(__byte_perm(0u, packed.y, 0x7060u)), sc2);
  }
  const int32_t sc = lane ^ (row_id & 7);
  *reinterpret_cast<uint4*>(dst_row + sc * 8) = out_v;
}

// Prefill-only ultra-fast FP16 SIMD dequantization from register-loaded raw words
// (leaves decode helper `qsa_dequant_tok_8dims_warp_f16_swizzled` 100% bit-exact untouched!).
__device__ __forceinline__ void qsa_dequant_fp4_u32_to_f16_swizzled(
    uint32_t packed,
    __half scale_h,
    int32_t lane,
    int32_t row_id,
    __half* __restrict__ dst_row) {
  uint4 out_v;
  __half2* h2 = reinterpret_cast<__half2*>(&out_v);
  const __half2 sc2 = __half2half2(scale_h);
  const uint32_t m03 = __byte_perm(0x3E3C3800u, 0x46444240u, packed & 0x7777u);
  const uint32_t p1 = packed >> 16;
  const uint32_t m47 = __byte_perm(0x3E3C3800u, 0x46444240u, p1 & 0x7777u);
  const uint32_t u01 = __byte_perm(0u, m03, 0x5040u) | (((packed & 0x0088u) * 0x01001000u) & 0x80008000u);
  const uint32_t u23 = __byte_perm(0u, m03, 0x7060u) | (((packed & 0x8800u) * 0x00010010u) & 0x80008000u);
  const uint32_t u45 = __byte_perm(0u, m47, 0x5040u) | (((p1 & 0x0088u) * 0x01001000u) & 0x80008000u);
  const uint32_t u67 = __byte_perm(0u, m47, 0x7060u) | (((p1 & 0x8800u) * 0x00010010u) & 0x80008000u);
  h2[0] = __hmul2(*reinterpret_cast<const __half2*>(&u01), sc2);
  h2[1] = __hmul2(*reinterpret_cast<const __half2*>(&u23), sc2);
  h2[2] = __hmul2(*reinterpret_cast<const __half2*>(&u45), sc2);
  h2[3] = __hmul2(*reinterpret_cast<const __half2*>(&u67), sc2);
  *reinterpret_cast<uint4*>(dst_row + (lane ^ (row_id & 7)) * 8) = out_v;
}

__device__ __forceinline__ void qsa_dequant_fp8_u2_to_f16_swizzled(
    uint2 packed,
    __half scale_h,
    int32_t lane,
    int32_t row_id,
    __half* __restrict__ dst_row) {
  uint4 out_v;
  __half2* h2 = reinterpret_cast<__half2*>(&out_v);
  auto unpack_fp8x2 = [](uint32_t u01) -> __half2 {
    const uint32_t bits = (u01 & 0x80008000u) | ((u01 >> 1) & 0x3f803f80u);
    return *reinterpret_cast<const __half2*>(&bits);
  };
  const __half2 v0 = unpack_fp8x2(__byte_perm(0u, packed.x, 0x5040u));
  const __half2 v1 = unpack_fp8x2(__byte_perm(0u, packed.x, 0x7060u));
  const __half2 v2 = unpack_fp8x2(__byte_perm(0u, packed.y, 0x5040u));
  const __half2 v3 = unpack_fp8x2(__byte_perm(0u, packed.y, 0x7060u));
  const float sc_f = __half2float(scale_h);
  if (__builtin_expect(fabsf(sc_f) <= 255.0f, 1)) {
    const __half2 sc2 = __float2half2_rn(sc_f * 256.0f);
    h2[0] = __hmul2(v0, sc2);
    h2[1] = __hmul2(v1, sc2);
    h2[2] = __hmul2(v2, sc2);
    h2[3] = __hmul2(v3, sc2);
  } else {
    const __half2 bias2 = __float2half2_rn(256.0f);
    const __half2 sc2 = __half2half2(scale_h);
    h2[0] = __hmul2(__hmul2(v0, bias2), sc2);
    h2[1] = __hmul2(__hmul2(v1, bias2), sc2);
    h2[2] = __hmul2(__hmul2(v2, bias2), sc2);
    h2[3] = __hmul2(__hmul2(v3, bias2), sc2);
  }
  *reinterpret_cast<uint4*>(dst_row + (lane ^ (row_id & 7)) * 8) = out_v;
}

// Coalesced warp-vectorized dequantization of 1 token (256 dims across 32 lanes = 8 dims/lane)
// into a 256-BF16 destination row (e.g. SMEM or contiguous K_all/V_all).
// For FWHT modes (3, 4), applies register-only inverse R^T so K_all/V_all are in unrotated BF16!
template <int kModeTag, bool kIsV = false>  // 0 = BF16, 1 = FP4-g16, 2 = FP8-E4M3, 3 = FWHT4, 4 = FWHT-K4V3
__device__ __forceinline__ void qsa_dequant_tok_8dims_warp(
    const void* __restrict__ pool,
    const __half* __restrict__ scales,
    const float* __restrict__ s_fp8_lut,
    int64_t tok_slot,
    int32_t scales_per_tok,
    int32_t lane,
    __nv_bfloat16* __restrict__ dst_row) {
  uint4 out_v;
  if constexpr (kModeTag == 0) {
    out_v = __ldg(&reinterpret_cast<const uint4*>(
        reinterpret_cast<const __nv_bfloat16*>(pool) + tok_slot * 256LL)[lane]);
  } else if constexpr (kModeTag == 1) {
    const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(pool)[tok_slot * 32LL + lane]);
    const int32_t g = lane >> 1;  // group_size = 16 -> 2 lanes per group
    const float s = f16_to_f32(__ldg(&scales[tok_slot * scales_per_tok + g]));
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
    b2[0] = __floats2bfloat162_rn(fp4_e2m1_to_f32(packed & 0xFu) * s,
                                  fp4_e2m1_to_f32((packed >> 4) & 0xFu) * s);
    b2[1] = __floats2bfloat162_rn(fp4_e2m1_to_f32((packed >> 8) & 0xFu) * s,
                                  fp4_e2m1_to_f32((packed >> 12) & 0xFu) * s);
    b2[2] = __floats2bfloat162_rn(fp4_e2m1_to_f32((packed >> 16) & 0xFu) * s,
                                  fp4_e2m1_to_f32((packed >> 20) & 0xFu) * s);
    b2[3] = __floats2bfloat162_rn(fp4_e2m1_to_f32((packed >> 24) & 0xFu) * s,
                                  fp4_e2m1_to_f32((packed >> 28) & 0xFu) * s);
  } else if constexpr (kModeTag == 3 || (kModeTag == 4 && !kIsV)) {
    const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(pool)[tok_slot * 32LL + lane]);
    float s;
    if (scales_per_tok == 1) {
      float s0 = (lane == 0) ? f16_to_f32(__ldg(&scales[tok_slot])) : 0.0f;
      s = __shfl_sync(0xffffffffu, s0, 0);
    } else {
      const int32_t g = (lane * 8) / (256 / scales_per_tok);
      s = f16_to_f32(__ldg(&scales[tok_slot * scales_per_tok + g]));
    }
    float f[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      f[j] = lm4_to_f32(static_cast<uint8_t>((packed >> (4 * j)) & 0xFu)) * s;
    }
    fwht256_inverse_warp_8f(f, lane);
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      b2[p] = __floats2bfloat162_rn(f[p * 2], f[p * 2 + 1]);
    }
  } else if constexpr (kModeTag == 4 && kIsV) {
    const uint8_t* tok_base = reinterpret_cast<const uint8_t*>(pool) + tok_slot * 96LL;
    const uint32_t mag16 = __ldg(reinterpret_cast<const uint16_t*>(tok_base) + lane);
    const uint32_t sgn8 = __ldg(tok_base + 64 + lane);
    float s0 = (lane == 0) ? f16_to_f32(__ldg(&scales[tok_slot])) : 0.0f;
    const float s = __shfl_sync(0xffffffffu, s0, 0);
    float f[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      f[j] = lm3_to_f32(static_cast<uint8_t>((mag16 >> (2 * j)) & 3u),
                        static_cast<uint8_t>((sgn8 >> j) & 1u)) * s;
    }
    fwht256_inverse_warp_8f(f, lane);
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      b2[p] = __floats2bfloat162_rn(f[p * 2], f[p * 2 + 1]);
    }
  } else {
    const uint2 packed = __ldg(&reinterpret_cast<const uint2*>(pool)[tok_slot * 32LL + lane]);
    float s;
    if (scales_per_tok == 1) {
      float s0 = (lane == 0) ? f16_to_f32(__ldg(&scales[tok_slot])) : 0.0f;
      s = __shfl_sync(0xffffffffu, s0, 0);
    } else {
      const int32_t gsize = 256 / scales_per_tok;
      const int32_t g = (lane * 8) / gsize;
      s = f16_to_f32(__ldg(&scales[tok_slot * scales_per_tok + g]));
    }
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
    b2[0] = __floats2bfloat162_rn(s_fp8_lut[packed.x & 0xffu] * s,
                                  s_fp8_lut[(packed.x >> 8) & 0xffu] * s);
    b2[1] = __floats2bfloat162_rn(s_fp8_lut[(packed.x >> 16) & 0xffu] * s,
                                  s_fp8_lut[(packed.x >> 24) & 0xffu] * s);
    b2[2] = __floats2bfloat162_rn(s_fp8_lut[packed.y & 0xffu] * s,
                                  s_fp8_lut[(packed.y >> 8) & 0xffu] * s);
    b2[3] = __floats2bfloat162_rn(s_fp8_lut[(packed.y >> 16) & 0xffu] * s,
                                  s_fp8_lut[(packed.y >> 24) & 0xffu] * s);
  }
  *reinterpret_cast<uint4*>(dst_row + lane * 8) = out_v;
}

// Dequantize prefix KV [0 .. prefix_len - 1] from paged hot/cold-UVA pool into contiguous K_all/V_all [prefix_len, 256] BF16
template <int kModeTag>
__global__ void qsa_dequant_prefix_kv_kernel(
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ idx_block_table,
    const void* __restrict__ cold_k_uva,
    const void* __restrict__ cold_v_uva,
    const __half* __restrict__ cold_k_scales_uva,
    const __half* __restrict__ cold_v_scales_uva,
    int32_t cold_max_phys_blocks,
    __nv_bfloat16* __restrict__ K_all,
    __nv_bfloat16* __restrict__ V_all,
    int32_t prefix_len,
    int32_t block_size,
    int32_t scales_per_tok) {
  __shared__ float s_fp8_lut[kModeTag == 2 ? 256 : 1];
  if constexpr (kModeTag == 2) {
    s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();
  }
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t pos = blockIdx.x * 8 + wid;
  if (pos >= prefix_len) return;

  const int32_t blk_id = pos / block_size;
  const int32_t in_blk = pos % block_size;
  const auto res = resolve_kv_block_hot_or_cold<kModeTag>(
      blk_id, block_table, idx_block_table, k_pool, v_pool, k_scales, v_scales,
      cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva, cold_max_phys_blocks);
  if (res.blk_idx < 0) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(K_all + static_cast<int64_t>(pos) * 256LL + lane * 8) = zero4;
    *reinterpret_cast<uint4*>(V_all + static_cast<int64_t>(pos) * 256LL + lane * 8) = zero4;
    return;
  }
  const int64_t tok_slot = static_cast<int64_t>(res.blk_idx) * block_size + in_blk;
  qsa_dequant_tok_8dims_warp<kModeTag, false>(
      res.k_ptr, res.ks_ptr, s_fp8_lut, tok_slot, scales_per_tok, lane,
      K_all + static_cast<int64_t>(pos) * 256LL);
  qsa_dequant_tok_8dims_warp<kModeTag, true>(
      res.v_ptr, res.vs_ptr, s_fp8_lut, tok_slot, scales_per_tok, lane,
      V_all + static_cast<int64_t>(pos) * 256LL);
}

// Pre-rotate an entire prefill chunk's K & V [num_vecs, 256] BF16 -> R*K, R*V ONCE per chunk
// (~12 us for 2048 tokens) so inner attention loops perform ZERO FWHT transforms on in-chunk KV!
__global__ void qsa_fwht_rotate_chunk_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int32_t num_vecs) {
  const int32_t wid = static_cast<int32_t>(blockIdx.x) * 8 + static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  if (wid >= num_vecs * 2) return;
  const bool is_v = (wid >= num_vecs);
  const int32_t vec_idx = is_v ? (wid - num_vecs) : wid;
  const __nv_bfloat16* src = (is_v ? v_in : k_in) + static_cast<int64_t>(vec_idx) * 256LL + lane * 8;
  __nv_bfloat16* dst = (is_v ? v_out : k_out) + static_cast<int64_t>(vec_idx) * 256LL + lane * 8;
  const uint4 in_v = *reinterpret_cast<const uint4*>(src);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&in_v);
  float xf[8];
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float2 f = __bfloat1622float2(b2[p]);
    xf[p * 2] = f.x;
    xf[p * 2 + 1] = f.y;
  }
  fwht256_forward_warp_8f(xf, lane);
  uint4 out_v;
  __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
  #pragma unroll
  for (int p = 0; p < 4; ++p) ob2[p] = __floats2bfloat162_rn(xf[p * 2], xf[p * 2 + 1]);
  *reinterpret_cast<uint4*>(dst) = out_v;
}

// Shared epilogue helper for FWHT-256 modes (kModeTag == 3 or 4) in 256-thread FP16 TC kernels
// when num_splits == 1: reuses free sKV[32][256] (16 KiB) as sO[8][256] (8 KiB), applies
// register-only inverse R^T per warp/head, multiplies optional sigmoid(gate), writes coalesced uint4!
__device__ __forceinline__ void qsa_fwht_write_out_epilogue(
    void* sKV_raw,
    const float o_acc[2][4],
    float inv_l0,
    float inv_l1,
    int32_t wid,
    int32_t lane,
    int32_t group_id,
    int32_t t,
    int32_t row_id,
    int32_t Hq,
    int32_t hkv,
    const __nv_bfloat16* __restrict__ gate_in,
    __nv_bfloat16* __restrict__ out_bf16) {
  float (*sO)[256] = reinterpret_cast<float (*)[256]>(sKV_raw);
  const int32_t lh0 = 2 * t;
  const int32_t lh1 = lh0 + 1;
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    const int32_t d0 = wid * 32 + dt * 16 + group_id;
    const int32_t d1 = d0 + 8;
    sO[lh0][d0] = o_acc[dt][0] * inv_l0;
    sO[lh1][d0] = o_acc[dt][1] * inv_l1;
    sO[lh0][d1] = o_acc[dt][2] * inv_l0;
    sO[lh1][d1] = o_acc[dt][3] * inv_l1;
  }
  __syncthreads();

  float f[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    f[j] = sO[wid][lane * 8 + j];
  }
  fwht256_inverse_warp_8f(f, lane);

  const int32_t hq = hkv * 8 + wid;
  const int64_t out_base = (static_cast<int64_t>(row_id) * Hq + hq) * 256LL + lane * 8;
  if (gate_in != nullptr) {
    const uint4 gv = *reinterpret_cast<const uint4*>(gate_in + out_base);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 gf = __bfloat1622float2(g2[p]);
      f[p * 2] *= sigmoid_f32(gf.x);
      f[p * 2 + 1] *= sigmoid_f32(gf.y);
    }
  }
  uint4 ov;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    o2[p] = __floats2bfloat162_rn(f[p * 2], f[p * 2 + 1]);
  }
  *reinterpret_cast<uint4*>(out_bf16 + out_base) = ov;
}

// Causal Masked FP32 SMEM Softmax: S_f32[bq * Hq, kv_len] -> P_bf16[bq * Hq, kv_len] (1 CTA/row!)
__global__ void qsa_causal_row_softmax_f32_to_bf16_kernel(
    const float* __restrict__ S_f32,
    __nv_bfloat16* __restrict__ P_bf16,
    int32_t Hq,
    int32_t q_start_abs,
    int32_t kv_len) {
  extern __shared__ float smem_s[];
  const int32_t row = blockIdx.x;
  const int32_t q_local = row / Hq;
  const int32_t max_k = min(kv_len - 1, q_start_abs + q_local);
  const float* s_row = S_f32 + static_cast<int64_t>(row) * kv_len;
  __nv_bfloat16* p_row = P_bf16 + static_cast<int64_t>(row) * kv_len;

  float lmax = -INFINITY;
  for (int32_t c = threadIdx.x; c < kv_len; c += blockDim.x) {
    const float v = (c <= max_k) ? s_row[c] : -INFINITY;
    smem_s[c] = v;
    lmax = fmaxf(lmax, v);
  }
  const float rmax = block_reduce_max<256>(lmax);

  float lsum = 0.0f;
  for (int32_t c = threadIdx.x; c < kv_len; c += blockDim.x) {
    const float e = (c <= max_k) ? __expf(smem_s[c] - rmax) : 0.0f;
    smem_s[c] = e;
    lsum += e;
  }
  const float rsum = block_reduce_sum<256>(lsum);
  const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;

  for (int32_t c = threadIdx.x; c < kv_len; c += blockDim.x) {
    p_row[c] = f32_to_bf16(smem_s[c] * inv_sum);
  }
}

// Vectorized uint4 in-place output gate: out[i] *= sigmoid(gate[i])
__global__ void qsa_apply_output_gate_vec8_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int64_t numel) {
  if ((numel & 7) == 0) {
    const int64_t total_vec = numel >> 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    uint4 ov = reinterpret_cast<uint4*>(out)[idx];
    const uint4 gv = reinterpret_cast<const uint4*>(gate)[idx];
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 fo = __bfloat1622float2(o2[p]);
      float2 fg = __bfloat1622float2(g2[p]);
      o2[p] = __floats2bfloat162_rn(fo.x * sigmoid_f32(fg.x), fo.y * sigmoid_f32(fg.y));
    }
    reinterpret_cast<uint4*>(out)[idx] = ov;
    return;
  }
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  out[idx] = f32_to_bf16(bf16_to_f32(out[idx]) * sigmoid_f32(bf16_to_f32(gate[idx])));
}

// Native sm_86 Tensor Core Sparse FlashAttention-2 Kernel (Hq/Hkv == 8, D == 256, block_size == 4)
//   - 128 threads (4 warps) per (query q_idx, kv_head hkv, split_id):
//     * Each iteration loads 4 compressed KV micro-blocks (= 16 KV tokens) via coalesced warp-vectorized
//       FP4 (uint32) / FP8 (uint2) / BF16 (uint4) dequantization into SMEM sK[16][256] & sV[16][264].
//     * Q @ K^T: 4 warps split D=256 (64 dims/warp) using mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32
//       (16 KV tokens x 8 Q heads = 100% Tensor Core utilization, ZERO wasted lanes!).
//     * Softmax: 128 threads = 8 heads x 16 tokens exact online FP32 softmax via 16-lane half-warp shuffles.
//     * P @ V: 4 warps split D_out=256 (64 dims/warp) using mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32
//       accumulating directly into register-resident O_acc[4][4] (16 regs/thread, ZERO spills!).
//   - Works for BOTH Sparse Prefill (num_splits=1) AND Split-KV Decode/MTP (num_splits>1, CUDA-Graph safe)!
template <int kModeTag>
__global__ void __launch_bounds__(128, 3) qsa_sparse_flash_attn_tc_kernel(
    const __nv_bfloat16* __restrict__ q_in,        // [num_q, Hq, 256]
    const __nv_bfloat16* __restrict__ gate_in,     // optional [num_q, Hq, 256]
    const __nv_bfloat16* __restrict__ k_chunk,     // optional [chunk_len, Hkv, 256]
    const __nv_bfloat16* __restrict__ v_chunk,     // optional [chunk_len, Hkv, 256]
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,       // optional [max_blocks]
    const int32_t* __restrict__ idx_block_table,   // optional [max_blocks] logical->phys for Cold UVA
    const void* __restrict__ cold_k_uva,           // optional Tier-1 Cold RAM UVA K archive
    const void* __restrict__ cold_v_uva,           // optional Tier-1 Cold RAM UVA V archive
    const __half* __restrict__ cold_k_scales_uva,  // optional Tier-1 Cold RAM UVA K scales
    const __half* __restrict__ cold_v_scales_uva,  // optional Tier-1 Cold RAM UVA V scales
    int32_t cold_max_phys_blocks,
    const int32_t* __restrict__ stage_map,         // optional GPU-staged cold block map [max_phys]
    const void* __restrict__ stage_k,
    const void* __restrict__ stage_v,
    const __half* __restrict__ stage_ks,
    const __half* __restrict__ stage_vs,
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

  __shared__ __align__(16) __nv_bfloat16 sQ[8][kD];
  __shared__ __align__(16) __nv_bfloat16 sK[16][kD];
  __shared__ __align__(16) __nv_bfloat16 sV[16][kD + 8];
  __shared__ float s_partial_S[4][16][8];
  __shared__ __align__(16) __nv_bfloat16 sP[8][16];
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_alpha[8];
  __shared__ uint8_t s_tok_valid[16];
  __shared__ float s_fp8_lut[kModeTag == 2 ? 256 : 1];

  if constexpr (kModeTag == 2) {
    s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
    s_fp8_lut[threadIdx.x + 128] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x + 128));
  }
  if (threadIdx.x < 8) {
    s_m[threadIdx.x] = -1e30f;
    s_l[threadIdx.x] = 0.0f;
    s_alpha[threadIdx.x] = 0.0f;
  }

  // Load Q[q_idx, hkv*8 .. hkv*8+7, 0..255] pre-scaled by softmax_scale into sQ[8][256] (2 uint4/thread)
  const __nv_bfloat16* q_base = q_in + (static_cast<int64_t>(q_idx) * Hq + hkv * 8) * kD;
  const uint4* q_u4 = reinterpret_cast<const uint4*>(q_base);
  #pragma unroll
  for (int iter = 0; iter < 2; ++iter) {
    const int32_t v_idx = threadIdx.x + iter * 128;
    const int32_t h = v_idx >> 5;
    const int32_t v8 = v_idx & 31;
    uint4 qv = q_u4[v_idx];
    __nv_bfloat162* q2 = reinterpret_cast<__nv_bfloat162*>(&qv);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 f = __bfloat1622float2(q2[p]);
      q2[p] = __floats2bfloat162_rn(f.x * softmax_scale, f.y * softmax_scale);
    }
    *reinterpret_cast<uint4*>(&sQ[h][v8 * 8]) = qv;
  }
  __syncthreads();

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t start_pos = (d_seq_len != nullptr) ? max(0, (*d_seq_len) - num_q) : host_start_pos;
  const int32_t q_abs_pos = start_pos + q_idx;
  const int32_t complete_blocks = (q_abs_pos + 1) / block_size;
  const int32_t tail_toks = (q_abs_pos + 1) % block_size;
  const bool use_selected = (selected_blocks != nullptr && K_sel > 0 && complete_blocks > K_sel);
  const int32_t total_blocks_to_scan = use_selected ? K_sel : complete_blocks;
  const int32_t sel_row = (sel_rows > 1) ? q_idx : 0;

  // Register-resident output accumulator: warp `wid` owns dims [wid*64 .. wid*64+63] across all 8 heads!
  float o_acc[4][4];
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    o_acc[dt][0] = 0.0f;
    o_acc[dt][1] = 0.0f;
    o_acc[dt][2] = 0.0f;
    o_acc[dt][3] = 0.0f;
  }

  auto process_4blocks = [&](int32_t my_blk_id, int32_t my_max_toks) {
    const int32_t base_pos = my_blk_id * block_size;
    const auto res = resolve_kv_block_hot_or_cold<kModeTag>(
        my_blk_id, block_table, idx_block_table, k_pool, v_pool, k_scales, v_scales,
        cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva, cold_max_phys_blocks,
        stage_map, stage_k, stage_v, stage_ks, stage_vs);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    #pragma unroll
    for (int32_t tb = 0; tb < 4; ++tb) {
      const int32_t tok_id = wid * 4 + tb;
      const int32_t kv_pos = base_pos + tb;
      const bool in_chunk = (k_chunk != nullptr && my_blk_id >= 0 &&
                             kv_pos >= start_pos && kv_pos < start_pos + num_q);
      const bool valid = (my_blk_id >= 0 && tb < my_max_toks && kv_pos <= q_abs_pos &&
                          (res.blk_idx >= 0 || in_chunk));
      if (lane == 0) s_tok_valid[tok_id] = valid ? 1u : 0u;
      if (!valid) {
        *reinterpret_cast<uint4*>(&sK[tok_id][lane * 8]) = zero4;
        *reinterpret_cast<uint4*>(&sV[tok_id][lane * 8]) = zero4;
      } else if (in_chunk) {
        const int64_t off = (static_cast<int64_t>(kv_pos - start_pos) * Hkv + hkv) * kD + lane * 8;
        *reinterpret_cast<uint4*>(&sK[tok_id][lane * 8]) =
            *reinterpret_cast<const uint4*>(k_chunk + off);
        *reinterpret_cast<uint4*>(&sV[tok_id][lane * 8]) =
            *reinterpret_cast<const uint4*>(v_chunk + off);
      } else {
        const int64_t tok_slot = (static_cast<int64_t>(res.blk_idx) * Hkv + hkv) * block_size + tb;
        qsa_dequant_tok_8dims_warp<kModeTag>(
            res.k_ptr, res.ks_ptr, s_fp8_lut, tok_slot, scales_per_tok, lane, &sK[tok_id][0]);
        qsa_dequant_tok_8dims_warp<kModeTag>(
            res.v_ptr, res.vs_ptr, s_fp8_lut, tok_slot, scales_per_tok, lane, &sV[tok_id][0]);
      }
    }
    __syncthreads();

    // 1. Q @ K^T via Tensor Cores: 4 warps split D=256 (64 dims/warp) -> D[16 kv_toks, 8 q_heads]
    float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int32_t d_start = wid * 64;
    #pragma unroll
    for (int32_t dk = 0; dk < 64; dk += 16) {
      const int32_t kd = d_start + dk;
      uint32_t fa[4];
      fa[0] = *reinterpret_cast<const uint32_t*>(&sK[group_id][kd + 2 * t]);
      fa[1] = *reinterpret_cast<const uint32_t*>(&sK[group_id + 8][kd + 2 * t]);
      fa[2] = *reinterpret_cast<const uint32_t*>(&sK[group_id][kd + 2 * t + 8]);
      fa[3] = *reinterpret_cast<const uint32_t*>(&sK[group_id + 8][kd + 2 * t + 8]);
      uint32_t fb[2];
      fb[0] = *reinterpret_cast<const uint32_t*>(&sQ[group_id][kd + 2 * t]);
      fb[1] = *reinterpret_cast<const uint32_t*>(&sQ[group_id][kd + 2 * t + 8]);
      qsa_mma_m16n8k16_bf16_f32(s_acc, fa, fb);
    }
    s_partial_S[wid][group_id][2 * t]         = s_acc[0];
    s_partial_S[wid][group_id][2 * t + 1]     = s_acc[1];
    s_partial_S[wid][group_id + 8][2 * t]     = s_acc[2];
    s_partial_S[wid][group_id + 8][2 * t + 1] = s_acc[3];
    __syncthreads();

    // 2. Online FP32 Softmax across 8 heads x 16 tokens (128 threads = exact 1 thread per (head, tok)!)
    const int32_t sh = threadIdx.x >> 4;   // 0..7
    const int32_t stk = threadIdx.x & 15;  // 0..15
    const uint32_t hmask = 0xffffu << (((threadIdx.x & 31) >> 4) * 16);
    const bool v_tok = (s_tok_valid[stk] != 0u);
    const float sc = v_tok
                         ? (s_partial_S[0][stk][sh] + s_partial_S[1][stk][sh] +
                            s_partial_S[2][stk][sh] + s_partial_S[3][stk][sh])
                         : -1e30f;
    float tmax = sc;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      tmax = fmaxf(tmax, __shfl_xor_sync(hmask, tmax, off));
    }
    const float m_old = s_m[sh];
    const bool had_old = (m_old > -1e29f);
    const bool has_cur = (tmax > -1e29f);
    const float m_new = has_cur ? (had_old ? fmaxf(m_old, tmax) : tmax) : m_old;
    const float alpha = !had_old ? 0.0f : (has_cur ? __expf(m_old - m_new) : 1.0f);
    const float p = (v_tok && has_cur) ? __expf(sc - m_new) : 0.0f;
    float l_tile = p;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      l_tile += __shfl_xor_sync(hmask, l_tile, off);
    }
    sP[sh][stk] = f32_to_bf16(p);
    if (stk == 0) {
      s_m[sh] = m_new;
      s_l[sh] = s_l[sh] * alpha + l_tile;
      s_alpha[sh] = alpha;
    }
    __syncthreads();

    // 3. Rescale O_acc + Tensor Core P @ V: 4 warps compute all 256 dims of O in parallel!
    const float a0 = s_alpha[2 * t];
    const float a1 = s_alpha[2 * t + 1];
    uint32_t fp[2];
    fp[0] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t]);
    fp[1] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 8]);

    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      o_acc[dt][0] *= a0;
      o_acc[dt][1] *= a1;
      o_acc[dt][2] *= a0;
      o_acc[dt][3] *= a1;

      const int32_t d0 = wid * 64 + dt * 16 + group_id;
      const int32_t d1 = d0 + 8;
      uint32_t fv[4];
      fv[0] = qsa_pack_bf16x2(sV[2 * t][d0],     sV[2 * t + 1][d0]);
      fv[1] = qsa_pack_bf16x2(sV[2 * t][d1],     sV[2 * t + 1][d1]);
      fv[2] = qsa_pack_bf16x2(sV[2 * t + 8][d0], sV[2 * t + 9][d0]);
      fv[3] = qsa_pack_bf16x2(sV[2 * t + 8][d1], sV[2 * t + 9][d1]);
      qsa_mma_m16n8k16_bf16_f32(o_acc[dt], fv, fp);
    }
    __syncthreads();
  };

  // Partition complete blocks across splits in batches of 4 blocks (= 16 KV tokens)!
  const int32_t blk_per_split = (total_blocks_to_scan + num_splits - 1) / num_splits;
  const int32_t b_start = split_id * blk_per_split;
  const int32_t b_end = min(b_start + blk_per_split, total_blocks_to_scan);

  for (int32_t i = b_start; i < b_end; i += 4) {
    const int32_t idx = i + wid;
    int32_t blk_id = -1;
    if (idx < b_end) {
      const int32_t cand = use_selected
                               ? __ldg(&selected_blocks[static_cast<int64_t>(sel_row) * K_sel + idx])
                               : idx;
      if (cand >= 0 && cand < complete_blocks) blk_id = cand;
    }
    process_4blocks(blk_id, block_size);
  }

  // Split 0 ALWAYS appends the incomplete tail block (0..3 tokens outside budget, matching HF!)
  if (split_id == 0 && tail_toks > 0) {
    const int32_t blk_id = (wid == 0) ? complete_blocks : -1;
    const int32_t max_t = (wid == 0) ? tail_toks : 0;
    process_4blocks(blk_id, max_t);
  }

  // 4. Write normalized output (+ fused sigmoid gate when num_splits == 1) or split buffers!
  const int32_t h0 = hkv * 8 + 2 * t;
  const int32_t h1 = h0 + 1;
  const float l0 = s_l[2 * t];
  const float l1 = s_l[2 * t + 1];
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  if (num_splits == 1) {
    const int64_t out_base0 = (static_cast<int64_t>(q_idx) * Hq + h0) * kD;
    const int64_t out_base1 = (static_cast<int64_t>(q_idx) * Hq + h1) * kD;
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const int32_t d0 = wid * 64 + dt * 16 + group_id;
      const int32_t d1 = d0 + 8;
      float v00 = o_acc[dt][0] * inv_l0;
      float v10 = o_acc[dt][1] * inv_l1;
      float v01 = o_acc[dt][2] * inv_l0;
      float v11 = o_acc[dt][3] * inv_l1;
      if (gate_in != nullptr) {
        v00 *= sigmoid_f32(bf16_to_f32(gate_in[out_base0 + d0]));
        v10 *= sigmoid_f32(bf16_to_f32(gate_in[out_base1 + d0]));
        v01 *= sigmoid_f32(bf16_to_f32(gate_in[out_base0 + d1]));
        v11 *= sigmoid_f32(bf16_to_f32(gate_in[out_base1 + d1]));
      }
      out_bf16[out_base0 + d0] = f32_to_bf16(v00);
      out_bf16[out_base1 + d0] = f32_to_bf16(v10);
      out_bf16[out_base0 + d1] = f32_to_bf16(v01);
      out_bf16[out_base1 + d1] = f32_to_bf16(v11);
    }
  } else {
    const int64_t sh0 = (static_cast<int64_t>(split_id) * num_q + q_idx) * Hq + h0;
    const int64_t sh1 = sh0 + 1;
    if (wid == 0 && group_id == 0) {
      split_m[sh0] = (l0 > 0.0f) ? s_m[2 * t] : -INFINITY;
      split_l[sh0] = l0;
      split_m[sh1] = (l1 > 0.0f) ? s_m[2 * t + 1] : -INFINITY;
      split_l[sh1] = l1;
    }
    float* so0 = split_o + sh0 * kD;
    float* so1 = split_o + sh1 * kD;
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const int32_t d0 = wid * 64 + dt * 16 + group_id;
      const int32_t d1 = d0 + 8;
      so0[d0] = o_acc[dt][0] * inv_l0;
      so1[d0] = o_acc[dt][1] * inv_l1;
      so0[d1] = o_acc[dt][2] * inv_l0;
      so1[d1] = o_acc[dt][3] * inv_l1;
    }
  }
}

// 102-TFLOPS FP16 Tensor Core Sparse FlashAttention-2 Kernel v2 (FP4 & FP8 KV modes!)
//   - 256 threads (8 warps) processing 8 compressed blocks = 32 KV tokens per iteration (2.5x fewer barriers!)
//   - ZERO-SMEM pure-register dequant (prmt.b32 FP4 / SWAR FP8 + __hmul2, ZERO LUT bank conflicts!)
//   - XOR-swizzled sKV[32][256] reused for K then V (16 KiB total!) + ldmatrix.x4 / ldmatrix.x4.trans (ZERO scalar SMEM loads!)
//   - 1 full 32-lane warp per Q head for online FP32 softmax fused with V load (ZERO extra barrier!)
//   - FULL FP32 online softmax + FULL FP32 O_acc accumulation (only 8 FP32 o_acc regs/thread -> 0 spills!)
template <int kModeTag, bool kPlan = false, bool kDecode = false>  // 1 = FP4-g16, 2 = FP8-E4M3
__global__ void __launch_bounds__(256, 3) qsa_sparse_flash_attn_tc_f16_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ k_chunk,
    const __nv_bfloat16* __restrict__ v_chunk,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ idx_block_table,
    const void* __restrict__ cold_k_uva,
    const void* __restrict__ cold_v_uva,
    const __half* __restrict__ cold_k_scales_uva,
    const __half* __restrict__ cold_v_scales_uva,
    int32_t cold_max_phys_blocks,
    const int32_t* __restrict__ stage_map,
    const void* __restrict__ stage_k,
    const void* __restrict__ stage_v,
    const __half* __restrict__ stage_ks,
    const __half* __restrict__ stage_vs,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ d_seq_len,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ split_o,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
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
  if constexpr (kPlan || kDecode) {
    Hkv = 1;
    Hq = 8;
    block_size = 4;
    scales_per_tok = kModeTag == 1 ? 16 : 1;
    if constexpr (kDecode) {
      k_chunk = nullptr;
      v_chunk = nullptr;
    } else {
      d_seq_len = nullptr;
    }
    K_sel = 512;
    if constexpr (kPlan) sel_rows = num_q;
  }
  const int32_t q_idx = blockIdx.x;
  const int32_t hkv = blockIdx.y;
  const int32_t split_id = blockIdx.z;
  const int32_t num_splits = kDecode ? 16 : gridDim.z;

  __shared__ __align__(16) __half sQ[8][kD];
  __shared__ __align__(16) __half sKV[32][kD];
  __shared__ __align__(16) __half s_partial_S[4][32][10];  // stride 20B (5 banks, coprime to 32!) -> 0 conflicts
  __shared__ __align__(16) __half sP[8][34];               // stride 68B (17 banks, coprime to 32!) -> 0 conflicts
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_alpha[8];
  __shared__ uint8_t s_tok_valid[32];

  if (threadIdx.x < 8) {
    s_m[threadIdx.x] = -1e30f;
    s_l[threadIdx.x] = 0.0f;
    s_alpha[threadIdx.x] = 0.0f;
  }

  // Load Q pre-scaled by softmax_scale into XOR-swizzled sQ[8][256] as FP16 (1 uint4/thread!)
  constexpr bool kIsFwht = (kModeTag == 3 || kModeTag == 4);
  const __nv_bfloat16* q_base = q_in + (static_cast<int64_t>(q_idx) * Hq + hkv * 8) * kD;
  const uint4* q_u4 = reinterpret_cast<const uint4*>(q_base);
  {
    const int32_t v_idx = threadIdx.x;  // 0..255
    const int32_t h = v_idx >> 5;       // 0..7
    const int32_t v8 = v_idx & 31;      // 0..31
    uint4 qv = q_u4[v_idx];
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    uint4 qo;
    __half2* h2 = reinterpret_cast<__half2*>(&qo);
    if constexpr (kIsFwht) {
      float qf[8];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(q2[p]);
        qf[p * 2] = f.x;
        qf[p * 2 + 1] = f.y;
      }
      fwht256_forward_warp_8f(qf, v8, softmax_scale);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        h2[p] = __floats2half2_rn(qf[p * 2], qf[p * 2 + 1]);
      }
    } else {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f = __bfloat1622float2(q2[p]);
        h2[p] = __floats2half2_rn(f.x * softmax_scale, f.y * softmax_scale);
      }
    }
    const int32_t sc = v8 ^ (h & 7);
    *reinterpret_cast<uint4*>(&sQ[h][sc * 8]) = qo;
  }
  __syncthreads();

  const int32_t wid = threadIdx.x >> 5;   // 0..7
  const int32_t lane = threadIdx.x & 31;  // 0..31
  const int32_t group_id = lane >> 2;     // 0..7
  const int32_t t = lane & 3;             // 0..3
  const int32_t qk_th = wid >> 2;         // 0 (toks 0..15) or 1 (toks 16..31)
  const int32_t qk_dw = wid & 3;          // 0..3 (64 dims/warp)
  const int32_t d_start = qk_dw * 64;

  const int32_t start_pos = (d_seq_len != nullptr) ? max(0, (*d_seq_len) - num_q) : host_start_pos;
  const int32_t q_abs_pos = start_pos + q_idx;
  const int32_t complete_blocks = (q_abs_pos + 1) / block_size;
  const int32_t tail_toks = (q_abs_pos + 1) % block_size;
  const bool use_selected = (selected_blocks != nullptr && K_sel > 0 && complete_blocks > K_sel);
  const int32_t total_blocks_to_scan = use_selected ? K_sel : complete_blocks;
  const int32_t sel_row = (sel_rows > 1) ? q_idx : 0;

  // Resolve a full sparse row in two coalesced passes. Retain the
  // logical index as well as the hot slot, since a block can straddle
  // the chunk boundary or still need its staged / cold address.
  const int32_t blk_per_split = (total_blocks_to_scan + num_splits - 1) / num_splits;
  const int32_t b_start = split_id * blk_per_split;
  const int32_t b_end = min(b_start + blk_per_split, total_blocks_to_scan);

  // With 16 decode splits each CTA handles at most 32 block IDs. Resolve
  // those IDs together while preserving the original per-split MMA order.
  // Negative slots still go through the staged or cold UVA lookup below.
  __shared__ int2 plan[kPlan ? 512 : (kDecode ? 32 : 1)];
  if constexpr (kPlan || kDecode) {
    for (int i = b_start + threadIdx.x; i < b_end; i += 256) {
      const int logical = use_selected ? __ldg(selected_blocks + sel_row * K_sel + i) : i;
      const int block = logical >= 0 && logical < complete_blocks ? logical : -1;
      const int slot = block < 0 ? -1 : (block_table ? __ldg(block_table + block) : block);
      plan[i - b_start] = make_int2(block, slot);
    }
    __syncthreads();
  }

  // FULL FP32 output accumulator: 8 warps split D_out=256 (32 dims/warp -> only 8 FP32 regs/thread!)
  float o_acc[2][4];
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
  }

  auto process_8blocks = [&](int32_t my_blk_id, int32_t my_max_toks, int32_t slot) {
    const int32_t base_pos = my_blk_id * block_size;
    const auto res = ((kPlan || kDecode) && slot >= 0)
                         ? ResolvedKvBlock<kModeTag>{k_pool, v_pool, k_scales, v_scales, slot}
                         : resolve_kv_block_hot_or_cold<kModeTag>(
                               my_blk_id, block_table, idx_block_table, k_pool, v_pool, k_scales,
                               v_scales, cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva,
                               cold_max_phys_blocks, stage_map, stage_k, stage_v, stage_ks, stage_vs);
    if constexpr (kPlan) {
      // A warp consumes a whole four-token block. Fetch V while loading
      // K for the score, without duplicating mapped host (UVA) traffic.
      constexpr int bytes = (kModeTag == 4) ? 384 : ((kModeTag == 1 || kModeTag == 3) ? 512 : 1024);
      if (res.blk_idx >= 0 && base_pos < start_pos && res.v_ptr != cold_v_uva && lane < bytes / 128) {
        const auto* ptr = static_cast<const uint8_t*>(res.v_ptr) + res.blk_idx * bytes + lane * 128;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
      }
    }
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    // 1. Load & dequantize K ONLY (1 block = 4 tokens per warp) into XOR-swizzled sKV[32][256]
    int warp_had_valid = 0;
    uint32_t valid_mask = 0u;
    uint32_t in_chunk_mask = 0u;
    #pragma unroll
    for (int32_t tb = 0; tb < 4; ++tb) {
      const int32_t tok_id = wid * 4 + tb;
      const int32_t kv_pos = base_pos + tb;
      const bool in_chunk = (k_chunk != nullptr && my_blk_id >= 0 &&
                             kv_pos >= start_pos && kv_pos < start_pos + num_q);
      const bool valid = (my_blk_id >= 0 && tb < my_max_toks && kv_pos <= q_abs_pos &&
                          (res.blk_idx >= 0 || in_chunk));
      if (lane == 0) s_tok_valid[tok_id] = valid ? 1u : 0u;
      if (valid) {
        warp_had_valid = 1;
        valid_mask |= (1u << tb);
        if (in_chunk) in_chunk_mask |= (1u << tb);
      }
      if (!valid) {
        const int32_t sc = lane ^ (tok_id & 7);
        *reinterpret_cast<uint4*>(&sKV[tok_id][sc * 8]) = zero4;
      } else if (in_chunk) {
        const int64_t off = (static_cast<int64_t>(kv_pos - start_pos) * Hkv + hkv) * kD + lane * 8;
        uint4 kv = *reinterpret_cast<const uint4*>(k_chunk + off);
        uint4 ko;
        const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
        __half2* kh2 = reinterpret_cast<__half2*>(&ko);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          kh2[p] = __float22half2_rn(__bfloat1622float2(kb2[p]));
        }
        const int32_t sc = lane ^ (tok_id & 7);
        *reinterpret_cast<uint4*>(&sKV[tok_id][sc * 8]) = ko;
      } else {
        const int64_t tok_slot = (static_cast<int64_t>(res.blk_idx) * Hkv + hkv) * block_size + tb;
        qsa_dequant_tok_8dims_warp_f16_swizzled<kModeTag, false>(
            res.k_ptr, res.ks_ptr, tok_slot, scales_per_tok, lane, tok_id, &sKV[tok_id][0]);
      }
    }
    // Single barrier + instant empty-tile skip (ZERO extra s_any_valid barrier!)
    if (!__syncthreads_or(warp_had_valid)) return;

    // 2. 102-TFLOPS FP16 MMA Q @ K^T with ZERO-conflict ldmatrix.x4 + ldmatrix.x2!
    //    8 warps = 2 token-halves (0..15, 16..31) x 4 D-slices (64 dims/warp)
    uint32_t s_acc[2] = {0u, 0u};
    const int32_t k_r = (qk_th << 4) | (lane & 15);
    const int32_t k_c_off = lane >> 4;
    const int32_t q_h = lane & 7;
    const int32_t q_c_off = (lane >> 3) & 1;
    #pragma unroll
    for (int32_t dk = 0; dk < 64; dk += 16) {
      const int32_t c_base = (d_start + dk) >> 3;
      const int32_t k_sc = (c_base + k_c_off) ^ (k_r & 7);
      const int32_t q_sc = (c_base + q_c_off) ^ (q_h & 7);
      uint32_t fa[4], fb[2];
      qsa_ldmatrix_x4(fa, qsa_smem_u32(&sKV[k_r][k_sc * 8]));
      qsa_ldmatrix_x2(fb, qsa_smem_u32(&sQ[q_h][q_sc * 8]));
      qsa_mma_m16n8k16_f16_f16(s_acc, fa, fb);
    }
    const int32_t tok_base = qk_th << 4;
    *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id][2 * t])     = s_acc[0];
    *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id + 8][2 * t]) = s_acc[1];
    __syncthreads();

    // 3. FUSED Online FULL FP32 Softmax (1 full 32-lane warp per head!) + V Dequant into sKV (ZERO extra barrier!)
    {
      const int32_t sh = wid;    // 0..7
      const int32_t stk = lane;  // 0..31
      const bool v_tok = (s_tok_valid[stk] != 0u);
      const float sc = v_tok
                           ? (__half2float(s_partial_S[0][stk][sh]) + __half2float(s_partial_S[1][stk][sh]) +
                              __half2float(s_partial_S[2][stk][sh]) + __half2float(s_partial_S[3][stk][sh]))
                           : -1e30f;
      float tmax = sc;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
      }
      const float m_old = s_m[sh];
      const bool had_old = (m_old > -1e29f);
      const bool has_cur = (tmax > -1e29f);
      const float m_new = has_cur ? (had_old ? fmaxf(m_old, tmax) : tmax) : m_old;
      const float alpha = !had_old ? 0.0f : (has_cur ? __expf(m_old - m_new) : 1.0f);
      const float p = (v_tok && has_cur) ? __expf(sc - m_new) : 0.0f;
      float l_tile = p;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
      }
      sP[sh][stk] = __float2half(p);
      if (stk == 0) {
        s_m[sh] = m_new;
        s_l[sh] = s_l[sh] * alpha + l_tile;
        s_alpha[sh] = alpha;
      }
    }

    // sK was completely consumed before Barrier 2 -> immediately overwrite sKV[32][256] with V!
    #pragma unroll
    for (int32_t tb = 0; tb < 4; ++tb) {
      const int32_t tok_id = wid * 4 + tb;
      const bool valid = ((valid_mask >> tb) & 1u) != 0u;
      if (!valid) {
        const int32_t sc = lane ^ (tok_id & 7);
        *reinterpret_cast<uint4*>(&sKV[tok_id][sc * 8]) = zero4;
      } else if (((in_chunk_mask >> tb) & 1u) != 0u) {
        const int32_t kv_pos = base_pos + tb;
        const int64_t off = (static_cast<int64_t>(kv_pos - start_pos) * Hkv + hkv) * kD + lane * 8;
        uint4 vv = *reinterpret_cast<const uint4*>(v_chunk + off);
        uint4 vo;
        const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        __half2* vh2 = reinterpret_cast<__half2*>(&vo);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          vh2[p] = __float22half2_rn(__bfloat1622float2(vb2[p]));
        }
        const int32_t sc = lane ^ (tok_id & 7);
        *reinterpret_cast<uint4*>(&sKV[tok_id][sc * 8]) = vo;
      } else {
        const int64_t tok_slot = (static_cast<int64_t>(res.blk_idx) * Hkv + hkv) * block_size + tb;
        qsa_dequant_tok_8dims_warp_f16_swizzled<kModeTag, true>(
            res.v_ptr, res.vs_ptr, tok_slot, scales_per_tok, lane, tok_id, &sKV[tok_id][0]);
      }
    }
    __syncthreads();

    // 4. 102-TFLOPS FP16 MMA P @ V using ZERO-conflict ldmatrix.x4.trans!
    //    8 warps split D_out=256 (32 dims/warp -> dt = 0..1), accumulating BOTH 16-tok halves!
    const float a0 = s_alpha[2 * t];
    const float a1 = s_alpha[2 * t + 1];
    uint32_t fp0[2], fp1[2];
    fp0[0] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t]);
    fp0[1] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 8]);
    fp1[0] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 16]);
    fp1[1] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 24]);

    const int32_t v_r0 = (lane & 7) | ((lane >> 1) & 8);
    const int32_t v_r1 = v_r0 | 16;
    const int32_t v_c_off = (lane >> 3) & 1;

    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const int32_t c_base = (wid * 32 + dt * 16) >> 3;
      const int32_t v_sc0 = (c_base + v_c_off) ^ (v_r0 & 7);
      const int32_t v_sc1 = (c_base + v_c_off) ^ (v_r1 & 7);
      uint32_t fv0[4], fv1[4];
      uint32_t tile_o[2] = {0u, 0u};
      qsa_ldmatrix_x4_trans(fv0, qsa_smem_u32(&sKV[v_r0][v_sc0 * 8]));
      qsa_mma_m16n8k16_f16_f16(tile_o, fv0, fp0);
      qsa_ldmatrix_x4_trans(fv1, qsa_smem_u32(&sKV[v_r1][v_sc1 * 8]));
      qsa_mma_m16n8k16_f16_f16(tile_o, fv1, fp1);

      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[0]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[1]));
      o_acc[dt][0] = o_acc[dt][0] * a0 + f0.x;
      o_acc[dt][1] = o_acc[dt][1] * a1 + f0.y;
      o_acc[dt][2] = o_acc[dt][2] * a0 + f1.x;
      o_acc[dt][3] = o_acc[dt][3] * a1 + f1.y;
    }
    __syncthreads();
  };

  for (int32_t i = b_start; i < b_end; i += 8) {
    const int32_t idx = i + wid;
    int2 entry = make_int2(-1, -1);
    if (idx < b_end) {
      if constexpr (kPlan || kDecode) {
        entry = plan[idx - b_start];
      } else {
        const int32_t cand = use_selected
                                 ? __ldg(&selected_blocks[static_cast<int64_t>(sel_row) * K_sel + idx])
                                 : idx;
        if (cand >= 0 && cand < complete_blocks) entry.x = cand;
      }
    }
    process_8blocks(entry.x, block_size, entry.y);
  }

  if (split_id == 0 && tail_toks > 0) {
    const int32_t blk_id = (wid == 0) ? complete_blocks : -1;
    const int32_t max_t = (wid == 0) ? tail_toks : 0;
    process_8blocks(blk_id, max_t, -1);
  }

  const int32_t h0 = hkv * 8 + 2 * t;
  const int32_t h1 = h0 + 1;
  const float l0 = s_l[2 * t];
  const float l1 = s_l[2 * t + 1];
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  if (num_splits == 1) {
    if constexpr (kIsFwht) {
      qsa_fwht_write_out_epilogue(&sKV[0][0], o_acc, inv_l0, inv_l1, wid, lane, group_id, t,
                                  q_idx, Hq, hkv, gate_in, out_bf16);
    } else {
      const int64_t out_base0 = (static_cast<int64_t>(q_idx) * Hq + h0) * kD;
      const int64_t out_base1 = (static_cast<int64_t>(q_idx) * Hq + h1) * kD;
      #pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        const int32_t d0 = wid * 32 + dt * 16 + group_id;
        const int32_t d1 = d0 + 8;
        float v00 = o_acc[dt][0] * inv_l0;
        float v10 = o_acc[dt][1] * inv_l1;
        float v01 = o_acc[dt][2] * inv_l0;
        float v11 = o_acc[dt][3] * inv_l1;
        if (gate_in != nullptr) {
          v00 *= sigmoid_f32(bf16_to_f32(gate_in[out_base0 + d0]));
          v10 *= sigmoid_f32(bf16_to_f32(gate_in[out_base1 + d0]));
          v01 *= sigmoid_f32(bf16_to_f32(gate_in[out_base0 + d1]));
          v11 *= sigmoid_f32(bf16_to_f32(gate_in[out_base1 + d1]));
        }
        out_bf16[out_base0 + d0] = f32_to_bf16(v00);
        out_bf16[out_base1 + d0] = f32_to_bf16(v10);
        out_bf16[out_base0 + d1] = f32_to_bf16(v01);
        out_bf16[out_base1 + d1] = f32_to_bf16(v11);
      }
    }
  } else {
    const int64_t sh0 = (static_cast<int64_t>(split_id) * num_q + q_idx) * Hq + h0;
    const int64_t sh1 = sh0 + 1;
    if (wid == 0 && group_id == 0) {
      split_m[sh0] = (l0 > 0.0f) ? s_m[2 * t] : -INFINITY;
      split_l[sh0] = l0;
      split_m[sh1] = (l1 > 0.0f) ? s_m[2 * t + 1] : -INFINITY;
      split_l[sh1] = l1;
    }
    float* so0 = split_o + sh0 * kD;
    float* so1 = split_o + sh1 * kD;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const int32_t d0 = wid * 32 + dt * 16 + group_id;
      const int32_t d1 = d0 + 8;
      so0[d0] = o_acc[dt][0] * inv_l0;
      so1[d0] = o_acc[dt][1] * inv_l1;
      so0[d1] = o_acc[dt][2] * inv_l0;
      so1[d1] = o_acc[dt][3] * inv_l1;
    }
  }
}

// High-Occupancy sm_86 Prefill Sparse FlashAttention-2 Kernel (FP4 & FP8 KV modes!)
//   - Pins Q[8, 256] directly in registers `q_reg[4][2]` (8 regs/thread -> ZERO sQ SMEM, ZERO Q ldmatrix in loop!)
//   - Drops plan[512] (-4 KiB SMEM) + sets 100 KiB SMEM carveout -> 3-4 CTAs/SM (24-32 warps/SM vs 16 baseline!)
//   - kUseCpAsync=true: warp-private 16B `cp.async.ca.shared.global` raw KV staging (`sRaw[8][1024B/512B]`):
//       * Overlaps V_it global/L2 loads with K-dequant + Q@K^T + Softmax!
//       * Overlaps K_{it+1} global/L2 loads with V-dequant + P@V!
//       * ZERO extra __syncthreads() (warp-private `cp.async.wait_group 0` + `__syncwarp()`)!
//   - Prefill-only fast FP8 (folded 2^8 scale + uniform uint2 4-scale load) & fast FP4 (IMAD sign extract)!
//   - 100% exact FP16 TC MMA + full FP32 online softmax + full FP32 o_acc[2][4]; decode kernel untouched!
template <int kModeTag, bool kUseCpAsync>  // kModeTag: 1 = FP4-g16, 2 = FP8-E4M3, 3 = FWHT4, 4 = FWHT-K4V3
__global__ void __launch_bounds__(256, (kModeTag >= 3) ? 2 : 3)
qsa_sparse_flash_attn_prefill_fast_f16_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ k_chunk,
    const __nv_bfloat16* __restrict__ v_chunk,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ idx_block_table,
    const void* __restrict__ cold_k_uva,
    const void* __restrict__ cold_v_uva,
    const __half* __restrict__ cold_k_scales_uva,
    const __half* __restrict__ cold_v_scales_uva,
    int32_t cold_max_phys_blocks,
    const int32_t* __restrict__ stage_map,
    const void* __restrict__ stage_k,
    const void* __restrict__ stage_v,
    const __half* __restrict__ stage_ks,
    const __half* __restrict__ stage_vs,
    const int32_t* __restrict__ selected_blocks,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t num_q,
    int32_t start_pos,
    int32_t Hq,
    int32_t Hkv,
    int32_t scales_per_tok,
    int32_t sel_rows,
    int32_t K_sel,
    float softmax_scale) {
  constexpr int32_t kD = 256;
  constexpr int32_t kBlkSz = 4;
  constexpr bool kIsFwht = (kModeTag == 3 || kModeTag == 4);
  constexpr int32_t kBlkRawBytes = (kModeTag == 2) ? 1024 : 512;
  constexpr int32_t kBlkRawBytesV = (kModeTag == 4) ? 384 : kBlkRawBytes;
  constexpr int32_t kRawSmemBytes = kUseCpAsync ? (8 * kBlkRawBytes) : 16;

  const int32_t q_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t hkv = static_cast<int32_t>(blockIdx.y);
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t qk_th = wid >> 2;
  const int32_t qk_dw = wid & 3;
  const int32_t d_start = qk_dw * 64;

  __shared__ __align__(16) __half sKV[32][kD];
  __shared__ __align__(16) __half s_partial_S[4][32][10];
  __shared__ __align__(16) __half sP[8][34];
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_alpha[8];
  __shared__ uint8_t s_tok_valid[32];
  __shared__ __align__(16) uint8_t sRaw[kRawSmemBytes];

  if (threadIdx.x < 8) {
    s_m[threadIdx.x] = -1e30f;
    s_l[threadIdx.x] = 0.0f;
    s_alpha[threadIdx.x] = 0.0f;
  }

  // Stage pre-scaled Q[q_idx, hkv*8..+7, 0..255] through sKV[0..7] -> pin in registers q_reg[4][2]!
  {
    const __nv_bfloat16* q_base = q_in + (static_cast<int64_t>(q_idx) * Hq + hkv * 8) * kD;
    const uint4 qv = reinterpret_cast<const uint4*>(q_base)[threadIdx.x];
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    uint4 qo;
    __half2* h2 = reinterpret_cast<__half2*>(&qo);
    const int32_t h = threadIdx.x >> 5;
    const int32_t v8 = threadIdx.x & 31;
    if constexpr (kIsFwht) {
      float qf[8];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(q2[p]);
        qf[p * 2] = f.x;
        qf[p * 2 + 1] = f.y;
      }
      fwht256_forward_warp_8f(qf, v8, softmax_scale);
      #pragma unroll
      for (int p = 0; p < 4; ++p) h2[p] = __floats2half2_rn(qf[p * 2], qf[p * 2 + 1]);
    } else {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(q2[p]);
        h2[p] = __floats2half2_rn(f.x * softmax_scale, f.y * softmax_scale);
      }
    }
    *reinterpret_cast<uint4*>(&sKV[h][(v8 ^ (h & 7)) * 8]) = qo;
  }
  __syncthreads();

  uint32_t q_reg[4][2];
  {
    const int32_t q_h = lane & 7;
    const int32_t q_c_off = (lane >> 3) & 1;
    #pragma unroll
    for (int dk = 0; dk < 4; ++dk) {
      const int32_t c_base = (d_start + dk * 16) >> 3;
      const int32_t q_sc = (c_base + q_c_off) ^ (q_h & 7);
      qsa_ldmatrix_x2(q_reg[dk], qsa_smem_u32(&sKV[q_h][q_sc * 8]));
    }
  }
  __syncthreads();

  const int32_t q_abs_pos = start_pos + q_idx;
  const int32_t complete_blocks = (q_abs_pos + 1) >> 2;
  const int32_t tail_toks = (q_abs_pos + 1) & 3;
  const bool use_selected = (selected_blocks != nullptr && K_sel > 0 && complete_blocks > K_sel);
  const int32_t total_blocks_to_scan = use_selected ? K_sel : complete_blocks;
  const int32_t* sel_row_ptr =
      use_selected ? (selected_blocks + static_cast<int64_t>((sel_rows > 1) ? q_idx : 0) * K_sel)
                   : nullptr;

  float o_acc[2][4];
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
  }

  struct BlkDesc {
    int32_t blk_id;
    ResolvedKvBlock<kModeTag> res;
    bool fast_async;
  };

  auto resolve_desc = [&](int32_t idx) -> BlkDesc {
    BlkDesc d;
    d.blk_id = -1;
    d.res = {k_pool, v_pool, k_scales, v_scales, -1};
    d.fast_async = false;
    if (idx < total_blocks_to_scan) {
      const int32_t cand = use_selected ? __ldg(&sel_row_ptr[idx]) : idx;
      if (cand >= 0 && cand < complete_blocks) {
        d.blk_id = cand;
        d.res = resolve_kv_block_hot_or_cold<kModeTag>(
            cand, block_table, idx_block_table, k_pool, v_pool, k_scales, v_scales,
            cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva, cold_max_phys_blocks,
            stage_map, stage_k, stage_v, stage_ks, stage_vs);
        const int32_t base_pos = cand * kBlkSz;
        if constexpr (kUseCpAsync) {
          const bool overlaps_chunk =
              (k_chunk != nullptr && (base_pos + 3) >= start_pos && base_pos < start_pos + num_q);
          d.fast_async = (d.res.blk_idx >= 0 && d.res.k_ptr != cold_k_uva &&
                          (base_pos + 3) <= q_abs_pos && !overlaps_chunk);
        }
      }
    }
    return d;
  };

  auto issue_cp_async_blk_k = [&](const void* pool_ptr, int32_t phys_blk) {
    if constexpr (kUseCpAsync) {
      const uint8_t* src = static_cast<const uint8_t*>(pool_ptr) +
                           (static_cast<int64_t>(phys_blk) * Hkv + hkv) * kBlkRawBytes;
      uint8_t* dst = sRaw + wid * kBlkRawBytes;
      if constexpr (kModeTag != 2) {
        const uint32_t s_addr = qsa_smem_u32(dst + lane * 16);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                     :: "r"(s_addr), "l"(src + lane * 16) : "memory");
      } else {
        const uint32_t s_addr0 = qsa_smem_u32(dst + lane * 16);
        const uint32_t s_addr1 = qsa_smem_u32(dst + 512 + lane * 16);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                     :: "r"(s_addr0), "l"(src + lane * 16) : "memory");
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                     :: "r"(s_addr1), "l"(src + 512 + lane * 16) : "memory");
      }
    }
  };

  auto issue_cp_async_blk_v = [&](const void* pool_ptr, int32_t phys_blk) {
    if constexpr (kUseCpAsync) {
      const uint8_t* src = static_cast<const uint8_t*>(pool_ptr) +
                           (static_cast<int64_t>(phys_blk) * Hkv + hkv) * kBlkRawBytesV;
      uint8_t* dst = sRaw + wid * kBlkRawBytes;
      if constexpr (kModeTag == 4) {
        if (lane < 24) {
          const uint32_t s_addr = qsa_smem_u32(dst + lane * 16);
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                       :: "r"(s_addr), "l"(src + lane * 16) : "memory");
        }
      } else if constexpr (kModeTag != 2) {
        const uint32_t s_addr = qsa_smem_u32(dst + lane * 16);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                     :: "r"(s_addr), "l"(src + lane * 16) : "memory");
      } else {
        const uint32_t s_addr0 = qsa_smem_u32(dst + lane * 16);
        const uint32_t s_addr1 = qsa_smem_u32(dst + 512 + lane * 16);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                     :: "r"(s_addr0), "l"(src + lane * 16) : "memory");
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                     :: "r"(s_addr1), "l"(src + 512 + lane * 16) : "memory");
      }
    }
  };

  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  const int32_t k_r = (qk_th << 4) | (lane & 15);
  const int32_t k_c_off = lane >> 4;
  const int32_t v_r0 = (lane & 7) | ((lane >> 1) & 8);
  const int32_t v_r1 = v_r0 | 16;
  const int32_t v_c_off = (lane >> 3) & 1;

  auto run_qk_softmax = [&]() {
    // Q @ K^T using pinned q_reg[4][2] (ZERO sQ SMEM loads!)
    uint32_t s_acc[2] = {0u, 0u};
    #pragma unroll
    for (int dk = 0; dk < 4; ++dk) {
      const int32_t c_base = (d_start + dk * 16) >> 3;
      const int32_t k_sc = (c_base + k_c_off) ^ (k_r & 7);
      uint32_t fa[4];
      qsa_ldmatrix_x4(fa, qsa_smem_u32(&sKV[k_r][k_sc * 8]));
      qsa_mma_m16n8k16_f16_f16(s_acc, fa, q_reg[dk]);
    }
    const int32_t tok_base = qk_th << 4;
    *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id][2 * t]) = s_acc[0];
    *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id + 8][2 * t]) = s_acc[1];
    __syncthreads();

    // Online FULL FP32 Softmax (1 full 32-lane warp per head)
    const int32_t sh = wid;
    const int32_t stk = lane;
    const bool v_tok = (s_tok_valid[stk] != 0u);
    const float sc = v_tok
                         ? (__half2float(s_partial_S[0][stk][sh]) + __half2float(s_partial_S[1][stk][sh]) +
                            __half2float(s_partial_S[2][stk][sh]) + __half2float(s_partial_S[3][stk][sh]))
                         : -1e30f;
    float tmax = sc;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
    }
    const float m_old = s_m[sh];
    const bool had_old = (m_old > -1e29f);
    const bool has_cur = (tmax > -1e29f);
    const float m_new = has_cur ? (had_old ? fmaxf(m_old, tmax) : tmax) : m_old;
    const float alpha = !had_old ? 0.0f : (has_cur ? __expf(m_old - m_new) : 1.0f);
    const float p = (v_tok && has_cur) ? __expf(sc - m_new) : 0.0f;
    float l_tile = p;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
    }
    sP[sh][stk] = __float2half(p);
    if (stk == 0) {
      s_m[sh] = m_new;
      s_l[sh] = s_l[sh] * alpha + l_tile;
      s_alpha[sh] = alpha;
    }
  };

  auto run_pv = [&]() {
    const float a0 = s_alpha[2 * t];
    const float a1 = s_alpha[2 * t + 1];
    uint32_t fp0[2], fp1[2];
    fp0[0] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t]);
    fp0[1] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 8]);
    fp1[0] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 16]);
    fp1[1] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 24]);

    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const int32_t c_base = (wid * 32 + dt * 16) >> 3;
      const int32_t v_sc0 = (c_base + v_c_off) ^ (v_r0 & 7);
      const int32_t v_sc1 = (c_base + v_c_off) ^ (v_r1 & 7);
      uint32_t fv0[4], fv1[4];
      uint32_t tile_o[2] = {0u, 0u};
      qsa_ldmatrix_x4_trans(fv0, qsa_smem_u32(&sKV[v_r0][v_sc0 * 8]));
      qsa_mma_m16n8k16_f16_f16(tile_o, fv0, fp0);
      qsa_ldmatrix_x4_trans(fv1, qsa_smem_u32(&sKV[v_r1][v_sc1 * 8]));
      qsa_mma_m16n8k16_f16_f16(tile_o, fv1, fp1);

      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[0]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[1]));
      o_acc[dt][0] = o_acc[dt][0] * a0 + f0.x;
      o_acc[dt][1] = o_acc[dt][1] * a1 + f0.y;
      o_acc[dt][2] = o_acc[dt][2] * a0 + f1.x;
      o_acc[dt][3] = o_acc[dt][3] * a1 + f1.y;
    }
    __syncthreads();
  };

  auto load_sync_k = [&](const BlkDesc& cur, int32_t my_max_toks,
                         int& warp_had_valid, uint32_t& valid_mask, uint32_t& in_chunk_mask) {
    const int32_t base_pos = cur.blk_id * kBlkSz;
    if constexpr (!kUseCpAsync) {
      if (cur.res.blk_idx >= 0 && cur.blk_id >= 0 && base_pos < start_pos &&
          cur.res.v_ptr != cold_v_uva && lane < (kBlkRawBytesV / 128)) {
        const uint8_t* ptr = static_cast<const uint8_t*>(cur.res.v_ptr) +
                             (static_cast<int64_t>(cur.res.blk_idx) * Hkv + hkv) * kBlkRawBytesV +
                             lane * 128;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
      }
    }
    #pragma unroll
    for (int32_t tb = 0; tb < 4; ++tb) {
      const int32_t tok_id = wid * 4 + tb;
      const int32_t kv_pos = base_pos + tb;
      const bool in_chunk = (k_chunk != nullptr && cur.blk_id >= 0 &&
                             kv_pos >= start_pos && kv_pos < start_pos + num_q);
      const bool valid = (cur.blk_id >= 0 && tb < my_max_toks && kv_pos <= q_abs_pos &&
                          (cur.res.blk_idx >= 0 || in_chunk));
      if (lane == 0) s_tok_valid[tok_id] = valid ? 1u : 0u;
      if (valid) {
        warp_had_valid = 1;
        valid_mask |= (1u << tb);
        if (in_chunk) in_chunk_mask |= (1u << tb);
      }
      if (!valid) {
        *reinterpret_cast<uint4*>(&sKV[tok_id][(lane ^ (tok_id & 7)) * 8]) = zero4;
      } else if (in_chunk) {
        const int64_t off = (static_cast<int64_t>(kv_pos - start_pos) * Hkv + hkv) * kD + lane * 8;
        const uint4 kv = *reinterpret_cast<const uint4*>(k_chunk + off);
        uint4 ko;
        const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
        __half2* kh2 = reinterpret_cast<__half2*>(&ko);
        #pragma unroll
        for (int p = 0; p < 4; ++p) kh2[p] = __float22half2_rn(__bfloat1622float2(kb2[p]));
        *reinterpret_cast<uint4*>(&sKV[tok_id][(lane ^ (tok_id & 7)) * 8]) = ko;
      } else {
        const int64_t tok_slot = (static_cast<int64_t>(cur.res.blk_idx) * Hkv + hkv) * kBlkSz + tb;
        if constexpr (kModeTag == 1) {
          const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(cur.res.k_ptr)[tok_slot * 32LL + lane]);
          const __half sh = __ldg(&cur.res.ks_ptr[tok_slot * scales_per_tok + (lane >> 1)]);
          qsa_dequant_fp4_u32_to_f16_swizzled(packed, sh, lane, tok_id, &sKV[tok_id][0]);
        } else if constexpr (kIsFwht) {
          const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(cur.res.k_ptr)[tok_slot * 32LL + lane]);
          __half sh;
          if (scales_per_tok == 1) {
            sh = __ldg(cur.res.ks_ptr + tok_slot);
          } else {
            const int32_t g = (lane * 8) / (256 / scales_per_tok);
            sh = __ldg(&cur.res.ks_ptr[tok_slot * scales_per_tok + g]);
          }
          qsa_dequant_lm4_u32_to_f16_swizzled(packed, sh, lane, tok_id, &sKV[tok_id][0]);
        } else {
          const uint2 packed = __ldg(&reinterpret_cast<const uint2*>(cur.res.k_ptr)[tok_slot * 32LL + lane]);
          __half sh;
          if (scales_per_tok == 1) {
            sh = __ldg(cur.res.ks_ptr + tok_slot);
          } else {
            const int32_t g = (lane * 8) / (256 / scales_per_tok);
            sh = __ldg(&cur.res.ks_ptr[tok_slot * scales_per_tok + g]);
          }
          qsa_dequant_fp8_u2_to_f16_swizzled(packed, sh, lane, tok_id, &sKV[tok_id][0]);
        }
      }
    }
  };

  auto load_sync_v = [&](const BlkDesc& cur, uint32_t valid_mask, uint32_t in_chunk_mask) {
    const int32_t base_pos = cur.blk_id * kBlkSz;
    #pragma unroll
    for (int32_t tb = 0; tb < 4; ++tb) {
      const int32_t tok_id = wid * 4 + tb;
      const bool valid = ((valid_mask >> tb) & 1u) != 0u;
      if (!valid) {
        *reinterpret_cast<uint4*>(&sKV[tok_id][(lane ^ (tok_id & 7)) * 8]) = zero4;
      } else if (((in_chunk_mask >> tb) & 1u) != 0u) {
        const int32_t kv_pos = base_pos + tb;
        const int64_t off = (static_cast<int64_t>(kv_pos - start_pos) * Hkv + hkv) * kD + lane * 8;
        const uint4 vv = *reinterpret_cast<const uint4*>(v_chunk + off);
        uint4 vo;
        const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        __half2* vh2 = reinterpret_cast<__half2*>(&vo);
        #pragma unroll
        for (int p = 0; p < 4; ++p) vh2[p] = __float22half2_rn(__bfloat1622float2(vb2[p]));
        *reinterpret_cast<uint4*>(&sKV[tok_id][(lane ^ (tok_id & 7)) * 8]) = vo;
      } else {
        const int64_t tok_slot = (static_cast<int64_t>(cur.res.blk_idx) * Hkv + hkv) * kBlkSz + tb;
        if constexpr (kModeTag == 1) {
          const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(cur.res.v_ptr)[tok_slot * 32LL + lane]);
          const __half sh = __ldg(&cur.res.vs_ptr[tok_slot * scales_per_tok + (lane >> 1)]);
          qsa_dequant_fp4_u32_to_f16_swizzled(packed, sh, lane, tok_id, &sKV[tok_id][0]);
        } else if constexpr (kModeTag == 3) {
          const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(cur.res.v_ptr)[tok_slot * 32LL + lane]);
          __half sh;
          if (scales_per_tok == 1) {
            sh = __ldg(cur.res.vs_ptr + tok_slot);
          } else {
            const int32_t g = (lane * 8) / (256 / scales_per_tok);
            sh = __ldg(&cur.res.vs_ptr[tok_slot * scales_per_tok + g]);
          }
          qsa_dequant_lm4_u32_to_f16_swizzled(packed, sh, lane, tok_id, &sKV[tok_id][0]);
        } else if constexpr (kModeTag == 4) {
          const uint8_t* tok_base = reinterpret_cast<const uint8_t*>(cur.res.v_ptr) + tok_slot * 96LL;
          const uint32_t mag16 = __ldg(reinterpret_cast<const uint16_t*>(tok_base) + lane);
          const uint32_t sgn8 = __ldg(tok_base + 64 + lane);
          const __half sh = __ldg(cur.res.vs_ptr + tok_slot);
          qsa_dequant_lm3_to_f16_swizzled(mag16, sgn8, sh, lane, tok_id, &sKV[tok_id][0]);
        } else {
          const uint2 packed = __ldg(&reinterpret_cast<const uint2*>(cur.res.v_ptr)[tok_slot * 32LL + lane]);
          __half sh;
          if (scales_per_tok == 1) {
            sh = __ldg(cur.res.vs_ptr + tok_slot);
          } else {
            const int32_t g = (lane * 8) / (256 / scales_per_tok);
            sh = __ldg(&cur.res.vs_ptr[tok_slot * scales_per_tok + g]);
          }
          qsa_dequant_fp8_u2_to_f16_swizzled(packed, sh, lane, tok_id, &sKV[tok_id][0]);
        }
      }
    }
  };

  if (total_blocks_to_scan > 0) {
    BlkDesc cur = resolve_desc(wid);
    if constexpr (kUseCpAsync) {
      if (cur.fast_async) issue_cp_async_blk_k(cur.res.k_ptr, cur.res.blk_idx);
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    for (int32_t i = 0; i < total_blocks_to_scan; i += 8) {
      int warp_had_valid = 0;
      uint32_t valid_mask = 0u;
      uint32_t in_chunk_mask = 0u;

      if constexpr (kUseCpAsync) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncwarp();
        if (cur.fast_async) {
          const int64_t blk_tok_base = (static_cast<int64_t>(cur.res.blk_idx) * Hkv + hkv) * kBlkSz;
          const uint8_t* raw_base = sRaw + wid * kBlkRawBytes;
          if constexpr (kModeTag == 1) {
            uint32_t raw4[4];
            __half sc4[4];
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              raw4[tb] = *reinterpret_cast<const uint32_t*>(raw_base + tb * 128 + lane * 4);
              sc4[tb] = __ldg(&cur.res.ks_ptr[(blk_tok_base + tb) * scales_per_tok + (lane >> 1)]);
            }
            __syncwarp();
            issue_cp_async_blk_v(cur.res.v_ptr, cur.res.blk_idx);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              const int32_t tok_id = wid * 4 + tb;
              if (lane == 0) s_tok_valid[tok_id] = 1u;
              qsa_dequant_fp4_u32_to_f16_swizzled(raw4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
            }
          } else if constexpr (kIsFwht) {
            uint32_t raw4[4];
            __half sc4[4];
            if (scales_per_tok == 1) {
              const uint2 sc_pack = __ldg(reinterpret_cast<const uint2*>(cur.res.ks_ptr + blk_tok_base));
              const __half* scp = reinterpret_cast<const __half*>(&sc_pack);
              sc4[0] = scp[0]; sc4[1] = scp[1]; sc4[2] = scp[2]; sc4[3] = scp[3];
            } else {
              const int32_t g = (lane * 8) / (256 / scales_per_tok);
              #pragma unroll
              for (int tb = 0; tb < 4; ++tb) {
                sc4[tb] = __ldg(&cur.res.ks_ptr[(blk_tok_base + tb) * scales_per_tok + g]);
              }
            }
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              raw4[tb] = *reinterpret_cast<const uint32_t*>(raw_base + tb * 128 + lane * 4);
            }
            __syncwarp();
            issue_cp_async_blk_v(cur.res.v_ptr, cur.res.blk_idx);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              const int32_t tok_id = wid * 4 + tb;
              if (lane == 0) s_tok_valid[tok_id] = 1u;
              qsa_dequant_lm4_u32_to_f16_swizzled(raw4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
            }
          } else {
            uint2 raw4[4];
            __half sc4[4];
            if (scales_per_tok == 1) {
              const uint2 sc_pack = __ldg(reinterpret_cast<const uint2*>(cur.res.ks_ptr + blk_tok_base));
              const __half* scp = reinterpret_cast<const __half*>(&sc_pack);
              sc4[0] = scp[0]; sc4[1] = scp[1]; sc4[2] = scp[2]; sc4[3] = scp[3];
            } else {
              const int32_t g = (lane * 8) / (256 / scales_per_tok);
              #pragma unroll
              for (int tb = 0; tb < 4; ++tb) {
                sc4[tb] = __ldg(&cur.res.ks_ptr[(blk_tok_base + tb) * scales_per_tok + g]);
              }
            }
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              raw4[tb] = *reinterpret_cast<const uint2*>(raw_base + tb * 256 + lane * 8);
            }
            __syncwarp();
            issue_cp_async_blk_v(cur.res.v_ptr, cur.res.blk_idx);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              const int32_t tok_id = wid * 4 + tb;
              if (lane == 0) s_tok_valid[tok_id] = 1u;
              qsa_dequant_fp8_u2_to_f16_swizzled(raw4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
            }
          }
          warp_had_valid = 1;
          valid_mask = 0xFu;
        } else {
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          load_sync_k(cur, kBlkSz, warp_had_valid, valid_mask, in_chunk_mask);
        }
      } else {
        load_sync_k(cur, kBlkSz, warp_had_valid, valid_mask, in_chunk_mask);
      }

      const bool has_next = (i + 8 < total_blocks_to_scan);
      if (!__syncthreads_or(warp_had_valid)) {
        if constexpr (kUseCpAsync) {
          asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        if (has_next) {
          cur = resolve_desc(i + 8 + wid);
          if constexpr (kUseCpAsync) {
            if (cur.fast_async) issue_cp_async_blk_k(cur.res.k_ptr, cur.res.blk_idx);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
          }
        }
        continue;
      }

      run_qk_softmax();

      BlkDesc next;
      if (has_next) next = resolve_desc(i + 8 + wid);

      if constexpr (kUseCpAsync) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncwarp();
        if (cur.fast_async) {
          const int64_t blk_tok_base = (static_cast<int64_t>(cur.res.blk_idx) * Hkv + hkv) * kBlkSz;
          const uint8_t* raw_base = sRaw + wid * kBlkRawBytes;
          if constexpr (kModeTag == 1) {
            uint32_t raw4[4];
            __half sc4[4];
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              raw4[tb] = *reinterpret_cast<const uint32_t*>(raw_base + tb * 128 + lane * 4);
              sc4[tb] = __ldg(&cur.res.vs_ptr[(blk_tok_base + tb) * scales_per_tok + (lane >> 1)]);
            }
            __syncwarp();
            if (has_next && next.fast_async) issue_cp_async_blk_k(next.res.k_ptr, next.res.blk_idx);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              const int32_t tok_id = wid * 4 + tb;
              qsa_dequant_fp4_u32_to_f16_swizzled(raw4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
            }
          } else if constexpr (kModeTag == 3) {
            uint32_t raw4[4];
            __half sc4[4];
            if (scales_per_tok == 1) {
              const uint2 sc_pack = __ldg(reinterpret_cast<const uint2*>(cur.res.vs_ptr + blk_tok_base));
              const __half* scp = reinterpret_cast<const __half*>(&sc_pack);
              sc4[0] = scp[0]; sc4[1] = scp[1]; sc4[2] = scp[2]; sc4[3] = scp[3];
            } else {
              const int32_t g = (lane * 8) / (256 / scales_per_tok);
              #pragma unroll
              for (int tb = 0; tb < 4; ++tb) {
                sc4[tb] = __ldg(&cur.res.vs_ptr[(blk_tok_base + tb) * scales_per_tok + g]);
              }
            }
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              raw4[tb] = *reinterpret_cast<const uint32_t*>(raw_base + tb * 128 + lane * 4);
            }
            __syncwarp();
            if (has_next && next.fast_async) issue_cp_async_blk_k(next.res.k_ptr, next.res.blk_idx);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              const int32_t tok_id = wid * 4 + tb;
              qsa_dequant_lm4_u32_to_f16_swizzled(raw4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
            }
          } else if constexpr (kModeTag == 4) {
            uint32_t mag4[4];
            uint32_t sgn4[4];
            const uint2 sc_pack = __ldg(reinterpret_cast<const uint2*>(cur.res.vs_ptr + blk_tok_base));
            const __half* scp = reinterpret_cast<const __half*>(&sc_pack);
            __half sc4[4] = {scp[0], scp[1], scp[2], scp[3]};
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              mag4[tb] = *reinterpret_cast<const uint16_t*>(raw_base + tb * 96 + lane * 2);
              sgn4[tb] = raw_base[tb * 96 + 64 + lane];
            }
            __syncwarp();
            if (has_next && next.fast_async) issue_cp_async_blk_k(next.res.k_ptr, next.res.blk_idx);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              const int32_t tok_id = wid * 4 + tb;
              qsa_dequant_lm3_to_f16_swizzled(mag4[tb], sgn4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
            }
          } else {
            uint2 raw4[4];
            __half sc4[4];
            if (scales_per_tok == 1) {
              const uint2 sc_pack = __ldg(reinterpret_cast<const uint2*>(cur.res.vs_ptr + blk_tok_base));
              const __half* scp = reinterpret_cast<const __half*>(&sc_pack);
              sc4[0] = scp[0]; sc4[1] = scp[1]; sc4[2] = scp[2]; sc4[3] = scp[3];
            } else {
              const int32_t g = (lane * 8) / (256 / scales_per_tok);
              #pragma unroll
              for (int tb = 0; tb < 4; ++tb) {
                sc4[tb] = __ldg(&cur.res.vs_ptr[(blk_tok_base + tb) * scales_per_tok + g]);
              }
            }
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              raw4[tb] = *reinterpret_cast<const uint2*>(raw_base + tb * 256 + lane * 8);
            }
            __syncwarp();
            if (has_next && next.fast_async) issue_cp_async_blk_k(next.res.k_ptr, next.res.blk_idx);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              const int32_t tok_id = wid * 4 + tb;
              qsa_dequant_fp8_u2_to_f16_swizzled(raw4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
            }
          }
        } else {
          if (has_next && next.fast_async) issue_cp_async_blk_k(next.res.k_ptr, next.res.blk_idx);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          load_sync_v(cur, valid_mask, in_chunk_mask);
        }
      } else {
        if (has_next && next.res.blk_idx >= 0 && next.blk_id >= 0 &&
            next.blk_id * kBlkSz < start_pos && next.res.k_ptr != cold_k_uva &&
            lane < (kBlkRawBytes / 128)) {
          const uint8_t* ptr = static_cast<const uint8_t*>(next.res.k_ptr) +
                               (static_cast<int64_t>(next.res.blk_idx) * Hkv + hkv) * kBlkRawBytes +
                               lane * 128;
          asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
        }
        load_sync_v(cur, valid_mask, in_chunk_mask);
      }

      __syncthreads();
      run_pv();
      if (has_next) cur = next;
    }

    if constexpr (kUseCpAsync) {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
  }

  // Incomplete tail block (0..3 tokens outside budget, matching HF!)
  if (tail_toks > 0) {
    BlkDesc tail;
    tail.blk_id = (wid == 0) ? complete_blocks : -1;
    tail.res = (wid == 0)
                   ? resolve_kv_block_hot_or_cold<kModeTag>(
                         complete_blocks, block_table, idx_block_table, k_pool, v_pool, k_scales,
                         v_scales, cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva,
                         cold_max_phys_blocks, stage_map, stage_k, stage_v, stage_ks, stage_vs)
                   : ResolvedKvBlock<kModeTag>{k_pool, v_pool, k_scales, v_scales, -1};
    tail.fast_async = false;
    int warp_had_valid = 0;
    uint32_t valid_mask = 0u;
    uint32_t in_chunk_mask = 0u;
    load_sync_k(tail, (wid == 0) ? tail_toks : 0, warp_had_valid, valid_mask, in_chunk_mask);
    if (__syncthreads_or(warp_had_valid)) {
      run_qk_softmax();
      load_sync_v(tail, valid_mask, in_chunk_mask);
      __syncthreads();
      run_pv();
    }
  }

  // Write normalized BF16 output (+ optional FWHT inverse + fused sigmoid output gate)
  const float l0 = s_l[2 * t];
  const float l1 = s_l[2 * t + 1];
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  if constexpr (kIsFwht) {
    qsa_fwht_write_out_epilogue(&sKV[0][0], o_acc, inv_l0, inv_l1, wid, lane, group_id, t,
                                q_idx, Hq, hkv, gate_in, out_bf16);
  } else {
    const int32_t h0 = hkv * 8 + 2 * t;
    const int32_t h1 = h0 + 1;
    const int64_t out_base0 = (static_cast<int64_t>(q_idx) * Hq + h0) * kD;
    const int64_t out_base1 = (static_cast<int64_t>(q_idx) * Hq + h1) * kD;

    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const int32_t d0 = wid * 32 + dt * 16 + group_id;
      const int32_t d1 = d0 + 8;
      float v00 = o_acc[dt][0] * inv_l0;
      float v10 = o_acc[dt][1] * inv_l1;
      float v01 = o_acc[dt][2] * inv_l0;
      float v11 = o_acc[dt][3] * inv_l1;
      if (gate_in != nullptr) {
        v00 *= sigmoid_f32(bf16_to_f32(gate_in[out_base0 + d0]));
        v10 *= sigmoid_f32(bf16_to_f32(gate_in[out_base1 + d0]));
        v01 *= sigmoid_f32(bf16_to_f32(gate_in[out_base0 + d1]));
        v11 *= sigmoid_f32(bf16_to_f32(gate_in[out_base1 + d1]));
      }
      out_bf16[out_base0 + d0] = f32_to_bf16(v00);
      out_bf16[out_base1 + d0] = f32_to_bf16(v10);
      out_bf16[out_base0 + d1] = f32_to_bf16(v01);
      out_bf16[out_base1 + d1] = f32_to_bf16(v11);
    }
  }
}

template <int kModeTag, bool kUseCpAsync>
inline Status launch_qsa_sparse_prefill_fast_f16(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* gate_in,
    const __nv_bfloat16* k_chunk,
    const __nv_bfloat16* v_chunk,
    const void* k_pool,
    const void* v_pool,
    const __half* k_scales,
    const __half* v_scales,
    const int32_t* block_table,
    const int32_t* idx_block_table,
    const void* cold_k_uva,
    const void* cold_v_uva,
    const __half* cold_k_scales_uva,
    const __half* cold_v_scales_uva,
    int32_t cold_max_phys_blocks,
    const int32_t* stage_map,
    const void* stage_k,
    const void* stage_v,
    const __half* stage_ks,
    const __half* stage_vs,
    const int32_t* selected_blocks,
    __nv_bfloat16* out_bf16,
    int32_t num_q,
    int32_t start_pos,
    int32_t Hq,
    int32_t Hkv,
    int32_t scales_per_tok,
    int32_t sel_rows,
    int32_t K_sel,
    float softmax_scale,
    int device_id,
    cudaStream_t stream) {
  static std::mutex mu;
  static bool configured[16] = {};
  const int dev = (device_id >= 0 && device_id < 16) ? device_id : 0;
  if (!configured[dev]) {
    std::lock_guard<std::mutex> lock(mu);
    if (!configured[dev]) {
      cudaFuncSetAttribute(qsa_sparse_flash_attn_prefill_fast_f16_kernel<kModeTag, kUseCpAsync>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      configured[dev] = true;
    }
  }
  dim3 grid(num_q, Hkv, 1);
  qsa_sparse_flash_attn_prefill_fast_f16_kernel<kModeTag, kUseCpAsync><<<grid, 256, 0, stream>>>(
      q_in, gate_in, k_chunk, v_chunk, k_pool, v_pool, k_scales, v_scales,
      block_table, idx_block_table, cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva,
      cold_max_phys_blocks, stage_map, stage_k, stage_v, stage_ks, stage_vs,
      selected_blocks, out_bf16, num_q, start_pos, Hq, Hkv, scales_per_tok,
      sel_rows, K_sel, softmax_scale);
  return cuda_status(cudaGetLastError(), "qsa_sparse_flash_attn_prefill_fast_f16_kernel");
}

// Mask-Grouped 2-Query Cooperative Sparse FlashAttention-2 Kernel (sm_86 FP16 TC + cp.async.ca!)
//   - Pairs adjacent queries (q0, q1) in 1 CTA (256 threads = 8 warps) and deterministically partitions
//     their <=512 selected blocks into 3 contiguous lists (BOTH, Q0_ONLY, Q1_ONLY) via an in-sKV 2048-slot
//     SMEM hash table + ballot prefix-sum (~135 ns, ZERO extra SMEM, bit-exact on sel_rows==1 vs chunk_len!).
//   - Shared BOTH blocks load K/V via 16B `cp.async.ca` ONCE, dequant ONCE, ldmatrix ONCE, and sync ONCE
//     for BOTH q0 and q1 (~35-45% less KV memory, dequant ALU, and barriers on real Qwen4; 2x on 100% overlap!).
//   - Q0_ONLY / Q1_ONLY blocks run ONLY their active query (ZERO wasted MMAs unlike large multi-query unions!).
//   - Pins q0_reg[4][2] + q1_reg[4][2] and FP32 o0_acc[2][4] + o1_acc[2][4] in registers (0 spills, 2-3 CTAs/SM = 4-6 queries/SM!).
template <int kModeTag>  // 1 = FP4-g16, 2 = FP8-E4M3, 3 = FWHT4, 4 = FWHT-K4V3
__global__ void __launch_bounds__(256, 2)
qsa_sparse_flash_attn_prefill_2q_f16_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ k_chunk,
    const __nv_bfloat16* __restrict__ v_chunk,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ idx_block_table,
    const void* __restrict__ cold_k_uva,
    const void* __restrict__ cold_v_uva,
    const __half* __restrict__ cold_k_scales_uva,
    const __half* __restrict__ cold_v_scales_uva,
    int32_t cold_max_phys_blocks,
    const int32_t* __restrict__ stage_map,
    const void* __restrict__ stage_k,
    const void* __restrict__ stage_v,
    const __half* __restrict__ stage_ks,
    const __half* __restrict__ stage_vs,
    const int32_t* __restrict__ selected_blocks,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t num_q,
    int32_t start_pos,
    int32_t Hq,
    int32_t Hkv,
    int32_t scales_per_tok,
    int32_t sel_rows,
    int32_t K_sel,
    float softmax_scale) {
  constexpr int32_t kD = 256;
  constexpr int32_t kBlkSz = 4;
  constexpr bool kIsFwht = (kModeTag == 3 || kModeTag == 4);
  constexpr int32_t kBlkRawBytes = (kModeTag == 2) ? 1024 : 512;
  constexpr int32_t kBlkRawBytesV = (kModeTag == 4) ? 384 : kBlkRawBytes;

  const int32_t q0 = static_cast<int32_t>(blockIdx.x) * 2;
  const int32_t q1 = q0 + 1;
  const bool has_q1 = (q1 < num_q);
  const int32_t hkv = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t qk_th = wid >> 2;
  const int32_t qk_dw = wid & 3;
  const int32_t d_start = qk_dw * 64;

  __shared__ __align__(16) __half sKV[32][kD];             // 16,384 B (also prologue hash scratch!)
  __shared__ __align__(16) uint8_t sRaw[8 * kBlkRawBytes]; // 8,192 B (FP8) / 4,096 B (FP4)
  __shared__ __align__(16) __half s_partial_S[4][32][18];  // 4,608 B (stride 36B = 9 banks -> 0 conflicts!)
  __shared__ __align__(16) __half sP[16][34];              // 1,088 B (stride 68B = 17 banks -> 0 conflicts!)
  __shared__ int32_t s_blks[1024];                         // 4,096 B (BOTH | Q0_ONLY | Q1_ONLY)
  __shared__ float s_m[2][8];
  __shared__ float s_l[2][8];
  __shared__ float s_alpha[2][8];
  __shared__ uint8_t s_tok_valid[32];
  __shared__ int32_t s_warp_cnt[8];

  if (tid < 16) {
    s_m[tid >> 3][tid & 7] = -1e30f;
    s_l[tid >> 3][tid & 7] = 0.0f;
    s_alpha[tid >> 3][tid & 7] = 0.0f;
  }

  const int32_t q0_abs = start_pos + q0;
  const int32_t comp0 = (q0_abs + 1) >> 2;
  const int32_t tail0 = (q0_abs + 1) & 3;
  const int32_t q1_abs = has_q1 ? (start_pos + q1) : q0_abs;
  const int32_t comp1 = has_q1 ? ((q1_abs + 1) >> 2) : 0;
  const int32_t tail1 = has_q1 ? ((q1_abs + 1) & 3) : 0;

  const bool use_sel0 = (selected_blocks != nullptr && K_sel > 0 && comp0 > K_sel);
  const bool use_sel1 = (has_q1 && selected_blocks != nullptr && K_sel > 0 && comp1 > K_sel);
  const int32_t scan0 = use_sel0 ? K_sel : comp0;
  const int32_t scan1 = has_q1 ? (use_sel1 ? K_sel : comp1) : 0;
  const int32_t* sel0_ptr =
      use_sel0 ? (selected_blocks + static_cast<int64_t>((sel_rows > 1) ? q0 : 0) * K_sel) : nullptr;
  const int32_t* sel1_ptr =
      use_sel1 ? (selected_blocks + static_cast<int64_t>((sel_rows > 1) ? q1 : 0) * K_sel) : nullptr;

  // -------------------------------------------------------------------------
  // 0. Prologue: Deterministic partition of (q0, q1) blocks inside sKV scratch!
  //    sKV layout (15,872 B <= 16,384 B):
  //      [0 .. 8191]     int32_t  ht_q1[2048]
  //      [8192 .. 10239] uint8_t  ht_seen[2048]
  //      [10240 .. 12287] int32_t q0_val[512]
  //      [12288 .. 14335] int32_t q1_val[512]
  //      [14336 .. 15359] uint16_t q1_slot[512]
  //      [15360 .. 15871] uint8_t  q0_flag[512]
  // -------------------------------------------------------------------------
  uint8_t* scratch = reinterpret_cast<uint8_t*>(&sKV[0][0]);
  int32_t* ht_q1 = reinterpret_cast<int32_t*>(scratch);
  uint8_t* ht_seen = scratch + 8192;
  int32_t* q0_val = reinterpret_cast<int32_t*>(scratch + 10240);
  int32_t* q1_val = reinterpret_cast<int32_t*>(scratch + 12288);
  uint16_t* q1_slot = reinterpret_cast<uint16_t*>(scratch + 14336);
  uint8_t* q0_flag = scratch + 15360;

  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    ht_q1[tid + k * 256] = -1;
    ht_seen[tid + k * 256] = 0u;
  }
  __syncthreads();

  if (has_q1 && scan1 > 0) {
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int32_t i = tid + pass * 256;
      if (i < scan1) {
        const int32_t b1 = use_sel1 ? __ldg(&sel1_ptr[i]) : i;
        q1_val[i] = b1;
        uint16_t sl = 0xFFFFu;
        if (b1 >= 0 && b1 < comp1) {
          uint32_t h = (static_cast<uint32_t>(b1) * 2654435761u) & 2047u;
          while (true) {
            const int32_t old = atomicCAS(&ht_q1[h], -1, b1);
            if (old == -1) {
              sl = static_cast<uint16_t>(h);
              break;
            }
            if (old == b1) break;
            h = (h + 1u) & 2047u;
          }
        }
        q1_slot[i] = sl;
      }
    }
  }
  __syncthreads();

  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int32_t i = tid + pass * 256;
    if (i < scan0) {
      const int32_t b0 = use_sel0 ? __ldg(&sel0_ptr[i]) : i;
      uint8_t fl = 0u;
      if (b0 >= 0 && b0 < comp0) {
        fl = 1u;
        if (has_q1 && scan1 > 0) {
          uint32_t h = (static_cast<uint32_t>(b0) * 2654435761u) & 2047u;
          while (true) {
            const int32_t k = ht_q1[h];
            if (k == b0) {
              ht_seen[h] = 1u;
              fl = 2u;
              break;
            }
            if (k == -1) break;
            h = (h + 1u) & 2047u;
          }
        }
      }
      q0_val[i] = b0;
      q0_flag[i] = fl;
    }
  }
  __syncthreads();

  auto compact_256 = [&](bool pred, int32_t val, int32_t base_off) -> int32_t {
    const uint32_t bmask = __ballot_sync(0xffffffffu, pred);
    const int32_t in_warp = __popc(bmask & ((1u << lane) - 1u));
    if (lane == 0) s_warp_cnt[wid] = __popc(bmask);
    __syncthreads();
    int32_t warp_off = 0;
    int32_t total = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int32_t c = s_warp_cnt[w];
      if (w < wid) warp_off += c;
      total += c;
    }
    if (pred) s_blks[base_off + warp_off + in_warp] = val;
    __syncthreads();
    return base_off + total;
  };

  int32_t pos = 0;
  // 1. BOTH
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int32_t i = tid + pass * 256;
    const bool pred = (i < scan0) && (q0_flag[i] == 2u);
    pos = compact_256(pred, pred ? q0_val[i] : -1, pos);
  }
  const int32_t end_both = pos;
  // 2. Q0_ONLY
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int32_t i = tid + pass * 256;
    const bool pred = (i < scan0) && (q0_flag[i] == 1u);
    pos = compact_256(pred, pred ? q0_val[i] : -1, pos);
  }
  const int32_t end_q0 = pos;
  // 3. Q1_ONLY
  if (has_q1 && scan1 > 0) {
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int32_t i = tid + pass * 256;
      const uint16_t sl = (i < scan1) ? q1_slot[i] : 0xFFFFu;
      const bool pred = (sl != 0xFFFFu) && (ht_seen[sl] == 0u);
      pos = compact_256(pred, pred ? q1_val[i] : -1, pos);
    }
  }
  const int32_t end_q1 = pos;

  // -------------------------------------------------------------------------
  // 1. Stage Q0 and Q1 through sKV[0..7] -> pin in q0_reg[4][2], q1_reg[4][2]
  // -------------------------------------------------------------------------
  auto load_q_to_regs = [&](int32_t q_id, uint32_t q_reg[4][2]) {
    const __nv_bfloat16* q_base = q_in + (static_cast<int64_t>(q_id) * Hq + hkv * 8) * kD;
    const uint4 qv = reinterpret_cast<const uint4*>(q_base)[tid];
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    uint4 qo;
    __half2* h2 = reinterpret_cast<__half2*>(&qo);
    const int32_t h = tid >> 5;
    const int32_t v8 = tid & 31;
    if constexpr (kIsFwht) {
      float qf[8];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(q2[p]);
        qf[p * 2] = f.x;
        qf[p * 2 + 1] = f.y;
      }
      fwht256_forward_warp_8f(qf, v8, softmax_scale);
      #pragma unroll
      for (int p = 0; p < 4; ++p) h2[p] = __floats2half2_rn(qf[p * 2], qf[p * 2 + 1]);
    } else {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(q2[p]);
        h2[p] = __floats2half2_rn(f.x * softmax_scale, f.y * softmax_scale);
      }
    }
    *reinterpret_cast<uint4*>(&sKV[h][(v8 ^ (h & 7)) * 8]) = qo;
    __syncthreads();
    const int32_t q_h = lane & 7;
    const int32_t q_c_off = (lane >> 3) & 1;
    #pragma unroll
    for (int dk = 0; dk < 4; ++dk) {
      const int32_t c_base = (d_start + dk * 16) >> 3;
      const int32_t q_sc = (c_base + q_c_off) ^ (q_h & 7);
      qsa_ldmatrix_x2(q_reg[dk], qsa_smem_u32(&sKV[q_h][q_sc * 8]));
    }
    __syncthreads();
  };

  uint32_t q0_reg[4][2];
  uint32_t q1_reg[4][2];
  load_q_to_regs(q0, q0_reg);
  if (has_q1) load_q_to_regs(q1, q1_reg);

  float o0_acc[2][4];
  float o1_acc[2][4];
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    o0_acc[dt][0] = 0.0f; o0_acc[dt][1] = 0.0f; o0_acc[dt][2] = 0.0f; o0_acc[dt][3] = 0.0f;
    o1_acc[dt][0] = 0.0f; o1_acc[dt][1] = 0.0f; o1_acc[dt][2] = 0.0f; o1_acc[dt][3] = 0.0f;
  }

  struct BlkDesc {
    int32_t blk_id;
    ResolvedKvBlock<kModeTag> res;
    bool fast_async;
  };

  auto resolve_list_blk = [&](int32_t list_idx, int32_t list_end, int32_t phase_q_abs) -> BlkDesc {
    BlkDesc d;
    d.blk_id = -1;
    d.res = {k_pool, v_pool, k_scales, v_scales, -1};
    d.fast_async = false;
    if (list_idx < list_end) {
      const int32_t cand = s_blks[list_idx];
      if (cand >= 0) {
        d.blk_id = cand;
        d.res = resolve_kv_block_hot_or_cold<kModeTag>(
            cand, block_table, idx_block_table, k_pool, v_pool, k_scales, v_scales,
            cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva, cold_max_phys_blocks,
            stage_map, stage_k, stage_v, stage_ks, stage_vs);
        const int32_t base_pos = cand * kBlkSz;
        const bool overlaps_chunk =
            (k_chunk != nullptr && (base_pos + 3) >= start_pos && base_pos < start_pos + num_q);
        d.fast_async = (d.res.blk_idx >= 0 && d.res.k_ptr != cold_k_uva &&
                        (base_pos + 3) <= phase_q_abs && !overlaps_chunk);
      }
    }
    return d;
  };

  auto issue_cp_async_blk_k = [&](const void* pool_ptr, int32_t phys_blk) {
    const uint8_t* src = static_cast<const uint8_t*>(pool_ptr) +
                         (static_cast<int64_t>(phys_blk) * Hkv + hkv) * kBlkRawBytes;
    uint8_t* dst = sRaw + wid * kBlkRawBytes;
    if constexpr (kModeTag != 2) {
      const uint32_t s_addr = qsa_smem_u32(dst + lane * 16);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                   :: "r"(s_addr), "l"(src + lane * 16) : "memory");
    } else {
      const uint32_t s_addr0 = qsa_smem_u32(dst + lane * 16);
      const uint32_t s_addr1 = qsa_smem_u32(dst + 512 + lane * 16);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                   :: "r"(s_addr0), "l"(src + lane * 16) : "memory");
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                   :: "r"(s_addr1), "l"(src + 512 + lane * 16) : "memory");
    }
  };

  auto issue_cp_async_blk_v = [&](const void* pool_ptr, int32_t phys_blk) {
    const uint8_t* src = static_cast<const uint8_t*>(pool_ptr) +
                         (static_cast<int64_t>(phys_blk) * Hkv + hkv) * kBlkRawBytesV;
    uint8_t* dst = sRaw + wid * kBlkRawBytes;
    if constexpr (kModeTag == 4) {
      if (lane < 24) {
        const uint32_t s_addr = qsa_smem_u32(dst + lane * 16);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                     :: "r"(s_addr), "l"(src + lane * 16) : "memory");
      }
    } else if constexpr (kModeTag != 2) {
      const uint32_t s_addr = qsa_smem_u32(dst + lane * 16);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                   :: "r"(s_addr), "l"(src + lane * 16) : "memory");
    } else {
      const uint32_t s_addr0 = qsa_smem_u32(dst + lane * 16);
      const uint32_t s_addr1 = qsa_smem_u32(dst + 512 + lane * 16);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                   :: "r"(s_addr0), "l"(src + lane * 16) : "memory");
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                   :: "r"(s_addr1), "l"(src + 512 + lane * 16) : "memory");
    }
  };

  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  const int32_t k_r = (qk_th << 4) | (lane & 15);
  const int32_t k_c_off = lane >> 4;
  const int32_t v_r0 = (lane & 7) | ((lane >> 1) & 8);
  const int32_t v_r1 = v_r0 | 16;
  const int32_t v_c_off = (lane >> 3) & 1;

  auto softmax_one_q = [&](int32_t qi) {
    const int32_t sh = wid;
    const int32_t stk = lane;
    const int32_t col = qi * 8 + sh;
    const bool v_tok = (s_tok_valid[stk] != 0u);
    const float sc = v_tok
                         ? (__half2float(s_partial_S[0][stk][col]) + __half2float(s_partial_S[1][stk][col]) +
                            __half2float(s_partial_S[2][stk][col]) + __half2float(s_partial_S[3][stk][col]))
                         : -1e30f;
    float tmax = sc;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
    }
    const float m_old = s_m[qi][sh];
    const bool had_old = (m_old > -1e29f);
    const bool has_cur = (tmax > -1e29f);
    const float m_new = has_cur ? (had_old ? fmaxf(m_old, tmax) : tmax) : m_old;
    const float alpha = !had_old ? 0.0f : (has_cur ? __expf(m_old - m_new) : 1.0f);
    const float p = (v_tok && has_cur) ? __expf(sc - m_new) : 0.0f;
    float l_tile = p;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
    }
    sP[qi * 8 + sh][stk] = __float2half(p);
    if (stk == 0) {
      s_m[qi][sh] = m_new;
      s_l[qi][sh] = s_l[qi][sh] * alpha + l_tile;
      s_alpha[qi][sh] = alpha;
    }
  };

  auto run_qk_softmax = [&](int32_t which_mask) {
    const int32_t tok_base = qk_th << 4;
    if (which_mask == 3) {
      uint32_t s0[2] = {0u, 0u};
      uint32_t s1[2] = {0u, 0u};
      #pragma unroll
      for (int dk = 0; dk < 4; ++dk) {
        const int32_t c_base = (d_start + dk * 16) >> 3;
        const int32_t k_sc = (c_base + k_c_off) ^ (k_r & 7);
        uint32_t fa[4];
        qsa_ldmatrix_x4(fa, qsa_smem_u32(&sKV[k_r][k_sc * 8]));
        qsa_mma_m16n8k16_f16_f16(s0, fa, q0_reg[dk]);
        qsa_mma_m16n8k16_f16_f16(s1, fa, q1_reg[dk]);
      }
      *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id][2 * t]) = s0[0];
      *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id + 8][2 * t]) = s0[1];
      *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id][8 + 2 * t]) = s1[0];
      *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id + 8][8 + 2 * t]) = s1[1];
      __syncthreads();
      softmax_one_q(0);
      softmax_one_q(1);
    } else if (which_mask == 1) {
      uint32_t s0[2] = {0u, 0u};
      #pragma unroll
      for (int dk = 0; dk < 4; ++dk) {
        const int32_t c_base = (d_start + dk * 16) >> 3;
        const int32_t k_sc = (c_base + k_c_off) ^ (k_r & 7);
        uint32_t fa[4];
        qsa_ldmatrix_x4(fa, qsa_smem_u32(&sKV[k_r][k_sc * 8]));
        qsa_mma_m16n8k16_f16_f16(s0, fa, q0_reg[dk]);
      }
      *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id][2 * t]) = s0[0];
      *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id + 8][2 * t]) = s0[1];
      __syncthreads();
      softmax_one_q(0);
    } else {
      uint32_t s1[2] = {0u, 0u};
      #pragma unroll
      for (int dk = 0; dk < 4; ++dk) {
        const int32_t c_base = (d_start + dk * 16) >> 3;
        const int32_t k_sc = (c_base + k_c_off) ^ (k_r & 7);
        uint32_t fa[4];
        qsa_ldmatrix_x4(fa, qsa_smem_u32(&sKV[k_r][k_sc * 8]));
        qsa_mma_m16n8k16_f16_f16(s1, fa, q1_reg[dk]);
      }
      *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id][8 + 2 * t]) = s1[0];
      *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id + 8][8 + 2 * t]) = s1[1];
      __syncthreads();
      softmax_one_q(1);
    }
  };

  auto run_pv = [&](int32_t which_mask) {
    if (which_mask == 3) {
      const float a00 = s_alpha[0][2 * t], a01 = s_alpha[0][2 * t + 1];
      const float a10 = s_alpha[1][2 * t], a11 = s_alpha[1][2 * t + 1];
      uint32_t fp0_a[2], fp1_a[2], fp0_b[2], fp1_b[2];
      fp0_a[0] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t]);
      fp0_a[1] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 8]);
      fp1_a[0] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 16]);
      fp1_a[1] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 24]);
      fp0_b[0] = *reinterpret_cast<const uint32_t*>(&sP[8 + group_id][2 * t]);
      fp0_b[1] = *reinterpret_cast<const uint32_t*>(&sP[8 + group_id][2 * t + 8]);
      fp1_b[0] = *reinterpret_cast<const uint32_t*>(&sP[8 + group_id][2 * t + 16]);
      fp1_b[1] = *reinterpret_cast<const uint32_t*>(&sP[8 + group_id][2 * t + 24]);

      #pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        const int32_t c_base = (wid * 32 + dt * 16) >> 3;
        const int32_t v_sc0 = (c_base + v_c_off) ^ (v_r0 & 7);
        const int32_t v_sc1 = (c_base + v_c_off) ^ (v_r1 & 7);
        uint32_t fv0[4], fv1[4];
        uint32_t to0[2] = {0u, 0u}, to1[2] = {0u, 0u};
        qsa_ldmatrix_x4_trans(fv0, qsa_smem_u32(&sKV[v_r0][v_sc0 * 8]));
        qsa_mma_m16n8k16_f16_f16(to0, fv0, fp0_a);
        qsa_mma_m16n8k16_f16_f16(to1, fv0, fp0_b);
        qsa_ldmatrix_x4_trans(fv1, qsa_smem_u32(&sKV[v_r1][v_sc1 * 8]));
        qsa_mma_m16n8k16_f16_f16(to0, fv1, fp1_a);
        qsa_mma_m16n8k16_f16_f16(to1, fv1, fp1_b);

        const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&to0[0]));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&to0[1]));
        o0_acc[dt][0] = o0_acc[dt][0] * a00 + f00.x;
        o0_acc[dt][1] = o0_acc[dt][1] * a01 + f00.y;
        o0_acc[dt][2] = o0_acc[dt][2] * a00 + f01.x;
        o0_acc[dt][3] = o0_acc[dt][3] * a01 + f01.y;

        const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&to1[0]));
        const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&to1[1]));
        o1_acc[dt][0] = o1_acc[dt][0] * a10 + f10.x;
        o1_acc[dt][1] = o1_acc[dt][1] * a11 + f10.y;
        o1_acc[dt][2] = o1_acc[dt][2] * a10 + f11.x;
        o1_acc[dt][3] = o1_acc[dt][3] * a11 + f11.y;
      }
    } else if (which_mask == 1) {
      const float a0 = s_alpha[0][2 * t], a1 = s_alpha[0][2 * t + 1];
      uint32_t fp0[2], fp1[2];
      fp0[0] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t]);
      fp0[1] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 8]);
      fp1[0] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 16]);
      fp1[1] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 24]);
      #pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        const int32_t c_base = (wid * 32 + dt * 16) >> 3;
        const int32_t v_sc0 = (c_base + v_c_off) ^ (v_r0 & 7);
        const int32_t v_sc1 = (c_base + v_c_off) ^ (v_r1 & 7);
        uint32_t fv0[4], fv1[4];
        uint32_t tile_o[2] = {0u, 0u};
        qsa_ldmatrix_x4_trans(fv0, qsa_smem_u32(&sKV[v_r0][v_sc0 * 8]));
        qsa_mma_m16n8k16_f16_f16(tile_o, fv0, fp0);
        qsa_ldmatrix_x4_trans(fv1, qsa_smem_u32(&sKV[v_r1][v_sc1 * 8]));
        qsa_mma_m16n8k16_f16_f16(tile_o, fv1, fp1);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[0]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[1]));
        o0_acc[dt][0] = o0_acc[dt][0] * a0 + f0.x;
        o0_acc[dt][1] = o0_acc[dt][1] * a1 + f0.y;
        o0_acc[dt][2] = o0_acc[dt][2] * a0 + f1.x;
        o0_acc[dt][3] = o0_acc[dt][3] * a1 + f1.y;
      }
    } else {
      const float a0 = s_alpha[1][2 * t], a1 = s_alpha[1][2 * t + 1];
      uint32_t fp0[2], fp1[2];
      fp0[0] = *reinterpret_cast<const uint32_t*>(&sP[8 + group_id][2 * t]);
      fp0[1] = *reinterpret_cast<const uint32_t*>(&sP[8 + group_id][2 * t + 8]);
      fp1[0] = *reinterpret_cast<const uint32_t*>(&sP[8 + group_id][2 * t + 16]);
      fp1[1] = *reinterpret_cast<const uint32_t*>(&sP[8 + group_id][2 * t + 24]);
      #pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        const int32_t c_base = (wid * 32 + dt * 16) >> 3;
        const int32_t v_sc0 = (c_base + v_c_off) ^ (v_r0 & 7);
        const int32_t v_sc1 = (c_base + v_c_off) ^ (v_r1 & 7);
        uint32_t fv0[4], fv1[4];
        uint32_t tile_o[2] = {0u, 0u};
        qsa_ldmatrix_x4_trans(fv0, qsa_smem_u32(&sKV[v_r0][v_sc0 * 8]));
        qsa_mma_m16n8k16_f16_f16(tile_o, fv0, fp0);
        qsa_ldmatrix_x4_trans(fv1, qsa_smem_u32(&sKV[v_r1][v_sc1 * 8]));
        qsa_mma_m16n8k16_f16_f16(tile_o, fv1, fp1);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[0]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[1]));
        o1_acc[dt][0] = o1_acc[dt][0] * a0 + f0.x;
        o1_acc[dt][1] = o1_acc[dt][1] * a1 + f0.y;
        o1_acc[dt][2] = o1_acc[dt][2] * a0 + f1.x;
        o1_acc[dt][3] = o1_acc[dt][3] * a1 + f1.y;
      }
    }
    __syncthreads();
  };

  auto load_sync_k = [&](const BlkDesc& cur, int32_t my_max_toks, int32_t phase_q_abs,
                         int& warp_had_valid, uint32_t& valid_mask, uint32_t& in_chunk_mask) {
    const int32_t base_pos = cur.blk_id * kBlkSz;
    #pragma unroll
    for (int32_t tb = 0; tb < 4; ++tb) {
      const int32_t tok_id = wid * 4 + tb;
      const int32_t kv_pos = base_pos + tb;
      const bool in_chunk = (k_chunk != nullptr && cur.blk_id >= 0 &&
                             kv_pos >= start_pos && kv_pos < start_pos + num_q);
      const bool valid = (cur.blk_id >= 0 && tb < my_max_toks && kv_pos <= phase_q_abs &&
                          (cur.res.blk_idx >= 0 || in_chunk));
      if (lane == 0) s_tok_valid[tok_id] = valid ? 1u : 0u;
      if (valid) {
        warp_had_valid = 1;
        valid_mask |= (1u << tb);
        if (in_chunk) in_chunk_mask |= (1u << tb);
      }
      if (!valid) {
        *reinterpret_cast<uint4*>(&sKV[tok_id][(lane ^ (tok_id & 7)) * 8]) = zero4;
      } else if (in_chunk) {
        const int64_t off = (static_cast<int64_t>(kv_pos - start_pos) * Hkv + hkv) * kD + lane * 8;
        const uint4 kv = *reinterpret_cast<const uint4*>(k_chunk + off);
        uint4 ko;
        const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
        __half2* kh2 = reinterpret_cast<__half2*>(&ko);
        #pragma unroll
        for (int p = 0; p < 4; ++p) kh2[p] = __float22half2_rn(__bfloat1622float2(kb2[p]));
        *reinterpret_cast<uint4*>(&sKV[tok_id][(lane ^ (tok_id & 7)) * 8]) = ko;
      } else {
        const int64_t tok_slot = (static_cast<int64_t>(cur.res.blk_idx) * Hkv + hkv) * kBlkSz + tb;
        if constexpr (kModeTag == 1) {
          const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(cur.res.k_ptr)[tok_slot * 32LL + lane]);
          const __half sh = __ldg(&cur.res.ks_ptr[tok_slot * scales_per_tok + (lane >> 1)]);
          qsa_dequant_fp4_u32_to_f16_swizzled(packed, sh, lane, tok_id, &sKV[tok_id][0]);
        } else if constexpr (kIsFwht) {
          const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(cur.res.k_ptr)[tok_slot * 32LL + lane]);
          __half sh;
          if (scales_per_tok == 1) {
            sh = __ldg(cur.res.ks_ptr + tok_slot);
          } else {
            const int32_t g = (lane * 8) / (256 / scales_per_tok);
            sh = __ldg(&cur.res.ks_ptr[tok_slot * scales_per_tok + g]);
          }
          qsa_dequant_lm4_u32_to_f16_swizzled(packed, sh, lane, tok_id, &sKV[tok_id][0]);
        } else {
          const uint2 packed = __ldg(&reinterpret_cast<const uint2*>(cur.res.k_ptr)[tok_slot * 32LL + lane]);
          __half sh;
          if (scales_per_tok == 1) {
            sh = __ldg(cur.res.ks_ptr + tok_slot);
          } else {
            const int32_t g = (lane * 8) / (256 / scales_per_tok);
            sh = __ldg(&cur.res.ks_ptr[tok_slot * scales_per_tok + g]);
          }
          qsa_dequant_fp8_u2_to_f16_swizzled(packed, sh, lane, tok_id, &sKV[tok_id][0]);
        }
      }
    }
  };

  auto load_sync_v = [&](const BlkDesc& cur, uint32_t valid_mask, uint32_t in_chunk_mask) {
    const int32_t base_pos = cur.blk_id * kBlkSz;
    #pragma unroll
    for (int32_t tb = 0; tb < 4; ++tb) {
      const int32_t tok_id = wid * 4 + tb;
      const bool valid = ((valid_mask >> tb) & 1u) != 0u;
      if (!valid) {
        *reinterpret_cast<uint4*>(&sKV[tok_id][(lane ^ (tok_id & 7)) * 8]) = zero4;
      } else if (((in_chunk_mask >> tb) & 1u) != 0u) {
        const int32_t kv_pos = base_pos + tb;
        const int64_t off = (static_cast<int64_t>(kv_pos - start_pos) * Hkv + hkv) * kD + lane * 8;
        const uint4 vv = *reinterpret_cast<const uint4*>(v_chunk + off);
        uint4 vo;
        const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        __half2* vh2 = reinterpret_cast<__half2*>(&vo);
        #pragma unroll
        for (int p = 0; p < 4; ++p) vh2[p] = __float22half2_rn(__bfloat1622float2(vb2[p]));
        *reinterpret_cast<uint4*>(&sKV[tok_id][(lane ^ (tok_id & 7)) * 8]) = vo;
      } else {
        const int64_t tok_slot = (static_cast<int64_t>(cur.res.blk_idx) * Hkv + hkv) * kBlkSz + tb;
        if constexpr (kModeTag == 1) {
          const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(cur.res.v_ptr)[tok_slot * 32LL + lane]);
          const __half sh = __ldg(&cur.res.vs_ptr[tok_slot * scales_per_tok + (lane >> 1)]);
          qsa_dequant_fp4_u32_to_f16_swizzled(packed, sh, lane, tok_id, &sKV[tok_id][0]);
        } else if constexpr (kModeTag == 3) {
          const uint32_t packed = __ldg(&reinterpret_cast<const uint32_t*>(cur.res.v_ptr)[tok_slot * 32LL + lane]);
          __half sh;
          if (scales_per_tok == 1) {
            sh = __ldg(cur.res.vs_ptr + tok_slot);
          } else {
            const int32_t g = (lane * 8) / (256 / scales_per_tok);
            sh = __ldg(&cur.res.vs_ptr[tok_slot * scales_per_tok + g]);
          }
          qsa_dequant_lm4_u32_to_f16_swizzled(packed, sh, lane, tok_id, &sKV[tok_id][0]);
        } else if constexpr (kModeTag == 4) {
          const uint8_t* tok_base = reinterpret_cast<const uint8_t*>(cur.res.v_ptr) + tok_slot * 96LL;
          const uint32_t mag16 = __ldg(reinterpret_cast<const uint16_t*>(tok_base) + lane);
          const uint32_t sgn8 = __ldg(tok_base + 64 + lane);
          const __half sh = __ldg(cur.res.vs_ptr + tok_slot);
          qsa_dequant_lm3_to_f16_swizzled(mag16, sgn8, sh, lane, tok_id, &sKV[tok_id][0]);
        } else {
          const uint2 packed = __ldg(&reinterpret_cast<const uint2*>(cur.res.v_ptr)[tok_slot * 32LL + lane]);
          __half sh;
          if (scales_per_tok == 1) {
            sh = __ldg(cur.res.vs_ptr + tok_slot);
          } else {
            const int32_t g = (lane * 8) / (256 / scales_per_tok);
            sh = __ldg(&cur.res.vs_ptr[tok_slot * scales_per_tok + g]);
          }
          qsa_dequant_fp8_u2_to_f16_swizzled(packed, sh, lane, tok_id, &sKV[tok_id][0]);
        }
      }
    }
  };

  auto run_phase = [&](int32_t list_start, int32_t list_end, int32_t which_mask) {
    if (list_start >= list_end) return;
    const int32_t phase_q_abs = (which_mask == 2) ? q1_abs : q0_abs;
    BlkDesc cur = resolve_list_blk(list_start + wid, list_end, phase_q_abs);
    if (cur.fast_async) issue_cp_async_blk_k(cur.res.k_ptr, cur.res.blk_idx);
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    for (int32_t i = list_start; i < list_end; i += 8) {
      int warp_had_valid = 0;
      uint32_t valid_mask = 0u;
      uint32_t in_chunk_mask = 0u;

      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      __syncwarp();
      if (cur.fast_async) {
        const int64_t blk_tok_base = (static_cast<int64_t>(cur.res.blk_idx) * Hkv + hkv) * kBlkSz;
        const uint8_t* raw_base = sRaw + wid * kBlkRawBytes;
        if constexpr (kModeTag == 1) {
          uint32_t raw4[4];
          __half sc4[4];
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            raw4[tb] = *reinterpret_cast<const uint32_t*>(raw_base + tb * 128 + lane * 4);
            sc4[tb] = __ldg(&cur.res.ks_ptr[(blk_tok_base + tb) * scales_per_tok + (lane >> 1)]);
          }
          __syncwarp();
          issue_cp_async_blk_v(cur.res.v_ptr, cur.res.blk_idx);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            const int32_t tok_id = wid * 4 + tb;
            if (lane == 0) s_tok_valid[tok_id] = 1u;
            qsa_dequant_fp4_u32_to_f16_swizzled(raw4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
          }
        } else if constexpr (kIsFwht) {
          uint32_t raw4[4];
          __half sc4[4];
          if (scales_per_tok == 1) {
            const uint2 sc_pack = __ldg(reinterpret_cast<const uint2*>(cur.res.ks_ptr + blk_tok_base));
            const __half* scp = reinterpret_cast<const __half*>(&sc_pack);
            sc4[0] = scp[0]; sc4[1] = scp[1]; sc4[2] = scp[2]; sc4[3] = scp[3];
          } else {
            const int32_t g = (lane * 8) / (256 / scales_per_tok);
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              sc4[tb] = __ldg(&cur.res.ks_ptr[(blk_tok_base + tb) * scales_per_tok + g]);
            }
          }
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            raw4[tb] = *reinterpret_cast<const uint32_t*>(raw_base + tb * 128 + lane * 4);
          }
          __syncwarp();
          issue_cp_async_blk_v(cur.res.v_ptr, cur.res.blk_idx);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            const int32_t tok_id = wid * 4 + tb;
            if (lane == 0) s_tok_valid[tok_id] = 1u;
            qsa_dequant_lm4_u32_to_f16_swizzled(raw4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
          }
        } else {
          uint2 raw4[4];
          __half sc4[4];
          if (scales_per_tok == 1) {
            const uint2 sc_pack = __ldg(reinterpret_cast<const uint2*>(cur.res.ks_ptr + blk_tok_base));
            const __half* scp = reinterpret_cast<const __half*>(&sc_pack);
            sc4[0] = scp[0]; sc4[1] = scp[1]; sc4[2] = scp[2]; sc4[3] = scp[3];
          } else {
            const int32_t g = (lane * 8) / (256 / scales_per_tok);
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              sc4[tb] = __ldg(&cur.res.ks_ptr[(blk_tok_base + tb) * scales_per_tok + g]);
            }
          }
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            raw4[tb] = *reinterpret_cast<const uint2*>(raw_base + tb * 256 + lane * 8);
          }
          __syncwarp();
          issue_cp_async_blk_v(cur.res.v_ptr, cur.res.blk_idx);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            const int32_t tok_id = wid * 4 + tb;
            if (lane == 0) s_tok_valid[tok_id] = 1u;
            qsa_dequant_fp8_u2_to_f16_swizzled(raw4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
          }
        }
        warp_had_valid = 1;
        valid_mask = 0xFu;
      } else {
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        load_sync_k(cur, kBlkSz, phase_q_abs, warp_had_valid, valid_mask, in_chunk_mask);
      }

      const bool has_next = (i + 8 < list_end);
      if (!__syncthreads_or(warp_had_valid)) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        if (has_next) {
          cur = resolve_list_blk(i + 8 + wid, list_end, phase_q_abs);
          if (cur.fast_async) issue_cp_async_blk_k(cur.res.k_ptr, cur.res.blk_idx);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        continue;
      }

      run_qk_softmax(which_mask);

      BlkDesc next;
      if (has_next) next = resolve_list_blk(i + 8 + wid, list_end, phase_q_abs);

      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      __syncwarp();
      if (cur.fast_async) {
        const int64_t blk_tok_base = (static_cast<int64_t>(cur.res.blk_idx) * Hkv + hkv) * kBlkSz;
        const uint8_t* raw_base = sRaw + wid * kBlkRawBytes;
        if constexpr (kModeTag == 1) {
          uint32_t raw4[4];
          __half sc4[4];
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            raw4[tb] = *reinterpret_cast<const uint32_t*>(raw_base + tb * 128 + lane * 4);
            sc4[tb] = __ldg(&cur.res.vs_ptr[(blk_tok_base + tb) * scales_per_tok + (lane >> 1)]);
          }
          __syncwarp();
          if (has_next && next.fast_async) issue_cp_async_blk_k(next.res.k_ptr, next.res.blk_idx);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            const int32_t tok_id = wid * 4 + tb;
            qsa_dequant_fp4_u32_to_f16_swizzled(raw4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
          }
        } else if constexpr (kModeTag == 3) {
          uint32_t raw4[4];
          __half sc4[4];
          if (scales_per_tok == 1) {
            const uint2 sc_pack = __ldg(reinterpret_cast<const uint2*>(cur.res.vs_ptr + blk_tok_base));
            const __half* scp = reinterpret_cast<const __half*>(&sc_pack);
            sc4[0] = scp[0]; sc4[1] = scp[1]; sc4[2] = scp[2]; sc4[3] = scp[3];
          } else {
            const int32_t g = (lane * 8) / (256 / scales_per_tok);
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              sc4[tb] = __ldg(&cur.res.vs_ptr[(blk_tok_base + tb) * scales_per_tok + g]);
            }
          }
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            raw4[tb] = *reinterpret_cast<const uint32_t*>(raw_base + tb * 128 + lane * 4);
          }
          __syncwarp();
          if (has_next && next.fast_async) issue_cp_async_blk_k(next.res.k_ptr, next.res.blk_idx);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            const int32_t tok_id = wid * 4 + tb;
            qsa_dequant_lm4_u32_to_f16_swizzled(raw4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
          }
        } else if constexpr (kModeTag == 4) {
          uint32_t mag4[4];
          uint32_t sgn4[4];
          const uint2 sc_pack = __ldg(reinterpret_cast<const uint2*>(cur.res.vs_ptr + blk_tok_base));
          const __half* scp = reinterpret_cast<const __half*>(&sc_pack);
          __half sc4[4] = {scp[0], scp[1], scp[2], scp[3]};
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            mag4[tb] = *reinterpret_cast<const uint16_t*>(raw_base + tb * 96 + lane * 2);
            sgn4[tb] = raw_base[tb * 96 + 64 + lane];
          }
          __syncwarp();
          if (has_next && next.fast_async) issue_cp_async_blk_k(next.res.k_ptr, next.res.blk_idx);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            const int32_t tok_id = wid * 4 + tb;
            qsa_dequant_lm3_to_f16_swizzled(mag4[tb], sgn4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
          }
        } else {
          uint2 raw4[4];
          __half sc4[4];
          if (scales_per_tok == 1) {
            const uint2 sc_pack = __ldg(reinterpret_cast<const uint2*>(cur.res.vs_ptr + blk_tok_base));
            const __half* scp = reinterpret_cast<const __half*>(&sc_pack);
            sc4[0] = scp[0]; sc4[1] = scp[1]; sc4[2] = scp[2]; sc4[3] = scp[3];
          } else {
            const int32_t g = (lane * 8) / (256 / scales_per_tok);
            #pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
              sc4[tb] = __ldg(&cur.res.vs_ptr[(blk_tok_base + tb) * scales_per_tok + g]);
            }
          }
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            raw4[tb] = *reinterpret_cast<const uint2*>(raw_base + tb * 256 + lane * 8);
          }
          __syncwarp();
          if (has_next && next.fast_async) issue_cp_async_blk_k(next.res.k_ptr, next.res.blk_idx);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          #pragma unroll
          for (int tb = 0; tb < 4; ++tb) {
            const int32_t tok_id = wid * 4 + tb;
            qsa_dequant_fp8_u2_to_f16_swizzled(raw4[tb], sc4[tb], lane, tok_id, &sKV[tok_id][0]);
          }
        }
      } else {
        if (has_next && next.fast_async) issue_cp_async_blk_k(next.res.k_ptr, next.res.blk_idx);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        load_sync_v(cur, valid_mask, in_chunk_mask);
      }

      __syncthreads();
      run_pv(which_mask);
      if (has_next) cur = next;
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  };

  // Run the 3 partitioned phases!
  run_phase(0, end_both, 3);
  run_phase(end_both, end_q0, 1);
  run_phase(end_q0, end_q1, 2);

  // Incomplete tail blocks (at most 1 per query, outside budget, matching HF!)
  auto run_tail = [&](int32_t comp_b, int32_t n_tail, int32_t q_abs, int32_t which_mask) {
    if (n_tail <= 0) return;
    BlkDesc tail;
    tail.blk_id = (wid == 0) ? comp_b : -1;
    tail.res = (wid == 0)
                   ? resolve_kv_block_hot_or_cold<kModeTag>(
                         comp_b, block_table, idx_block_table, k_pool, v_pool, k_scales, v_scales,
                         cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva,
                         cold_max_phys_blocks, stage_map, stage_k, stage_v, stage_ks, stage_vs)
                   : ResolvedKvBlock<kModeTag>{k_pool, v_pool, k_scales, v_scales, -1};
    tail.fast_async = false;
    int warp_had_valid = 0;
    uint32_t valid_mask = 0u;
    uint32_t in_chunk_mask = 0u;
    load_sync_k(tail, (wid == 0) ? n_tail : 0, q_abs, warp_had_valid, valid_mask, in_chunk_mask);
    if (__syncthreads_or(warp_had_valid)) {
      run_qk_softmax(which_mask);
      load_sync_v(tail, valid_mask, in_chunk_mask);
      __syncthreads();
      run_pv(which_mask);
    }
  };
  run_tail(comp0, tail0, q0_abs, 1);
  if (has_q1) run_tail(comp1, tail1, q1_abs, 2);

  // Write normalized BF16 outputs (+ optional FWHT inverse + fused sigmoid output gate)
  auto write_out = [&](int32_t q_id, int32_t qi, const float o_acc[2][4]) {
    const float l0 = s_l[qi][2 * t];
    const float l1 = s_l[qi][2 * t + 1];
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if constexpr (kIsFwht) {
      qsa_fwht_write_out_epilogue(&sKV[0][0], o_acc, inv_l0, inv_l1, wid, lane, group_id, t,
                                  q_id, Hq, hkv, gate_in, out_bf16);
      __syncthreads();
    } else {
      const int32_t h0 = hkv * 8 + 2 * t;
      const int32_t h1 = h0 + 1;
      const int64_t out_base0 = (static_cast<int64_t>(q_id) * Hq + h0) * kD;
      const int64_t out_base1 = (static_cast<int64_t>(q_id) * Hq + h1) * kD;
      #pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        const int32_t d0 = wid * 32 + dt * 16 + group_id;
        const int32_t d1 = d0 + 8;
        float v00 = o_acc[dt][0] * inv_l0;
        float v10 = o_acc[dt][1] * inv_l1;
        float v01 = o_acc[dt][2] * inv_l0;
        float v11 = o_acc[dt][3] * inv_l1;
        if (gate_in != nullptr) {
          v00 *= sigmoid_f32(bf16_to_f32(gate_in[out_base0 + d0]));
          v10 *= sigmoid_f32(bf16_to_f32(gate_in[out_base1 + d0]));
          v01 *= sigmoid_f32(bf16_to_f32(gate_in[out_base0 + d1]));
          v11 *= sigmoid_f32(bf16_to_f32(gate_in[out_base1 + d1]));
        }
        out_bf16[out_base0 + d0] = f32_to_bf16(v00);
        out_bf16[out_base1 + d0] = f32_to_bf16(v10);
        out_bf16[out_base0 + d1] = f32_to_bf16(v01);
        out_bf16[out_base1 + d1] = f32_to_bf16(v11);
      }
    }
  };
  write_out(q0, 0, o0_acc);
  if (has_q1) write_out(q1, 1, o1_acc);
}

template <int kModeTag>
inline Status launch_qsa_sparse_prefill_2q_f16(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* gate_in,
    const __nv_bfloat16* k_chunk,
    const __nv_bfloat16* v_chunk,
    const void* k_pool,
    const void* v_pool,
    const __half* k_scales,
    const __half* v_scales,
    const int32_t* block_table,
    const int32_t* idx_block_table,
    const void* cold_k_uva,
    const void* cold_v_uva,
    const __half* cold_k_scales_uva,
    const __half* cold_v_scales_uva,
    int32_t cold_max_phys_blocks,
    const int32_t* stage_map,
    const void* stage_k,
    const void* stage_v,
    const __half* stage_ks,
    const __half* stage_vs,
    const int32_t* selected_blocks,
    __nv_bfloat16* out_bf16,
    int32_t num_q,
    int32_t start_pos,
    int32_t Hq,
    int32_t Hkv,
    int32_t scales_per_tok,
    int32_t sel_rows,
    int32_t K_sel,
    float softmax_scale,
    int device_id,
    cudaStream_t stream) {
  static std::mutex mu;
  static bool configured[16] = {};
  const int dev = (device_id >= 0 && device_id < 16) ? device_id : 0;
  if (!configured[dev]) {
    std::lock_guard<std::mutex> lock(mu);
    if (!configured[dev]) {
      cudaFuncSetAttribute(qsa_sparse_flash_attn_prefill_2q_f16_kernel<kModeTag>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      configured[dev] = true;
    }
  }
  dim3 grid((num_q + 1) / 2, Hkv, 1);
  qsa_sparse_flash_attn_prefill_2q_f16_kernel<kModeTag><<<grid, 256, 0, stream>>>(
      q_in, gate_in, k_chunk, v_chunk, k_pool, v_pool, k_scales, v_scales,
      block_table, idx_block_table, cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva,
      cold_max_phys_blocks, stage_map, stage_k, stage_v, stage_ks, stage_vs,
      selected_blocks, out_bf16, num_q, start_pos, Hq, Hkv, scales_per_tok,
      sel_rows, K_sel, softmax_scale);
  return cuda_status(cudaGetLastError(), "qsa_sparse_flash_attn_prefill_2q_f16_kernel");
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
  const bool is_fwht = (kv_mode == KvMode::Fwht4Vram || kv_mode == KvMode::FwhtK4V3Vram);
  const bool single_fp8 = kv_mode != KvMode::Bf16Tiered && kv_mode != KvMode::Fp4Vram &&
                          !is_fwht && scales_per_tok == 1;
  if (d >= head_dim && !single_fp8 && !is_fwht) return;

  const int64_t src_off = (static_cast<int64_t>(b) * num_kv_heads + hkv) * head_dim + d;
  const int64_t tok_slot_idx =
      (static_cast<int64_t>(phys_blk) * num_kv_heads + hkv) * block_size + in_blk;

  if (kv_mode == KvMode::Bf16Tiered) {
    reinterpret_cast<__nv_bfloat16*>(k_pool)[tok_slot_idx * head_dim + d] = k_in[src_off];
    reinterpret_cast<__nv_bfloat16*>(v_pool)[tok_slot_idx * head_dim + d] = v_in[src_off];
    return;
  }

  const float kv = d < head_dim ? bf16_to_f32(k_in[src_off]) : 0.f;
  const float vv = d < head_dim ? bf16_to_f32(v_in[src_off]) : 0.f;

  if (is_fwht) {
    qsa_kv_append_fwht_store(kv, vv, k_pool, v_pool, k_scales, v_scales, tok_slot_idx, kv_mode, d,
                             head_dim, scales_per_tok);
    return;
  }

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
    const float2 maximum = kv_absmax_256(kv, vv);
    if (d >= head_dim) return;
    float ks = fmaxf(maximum.x / 448.0f, 1e-12f);
    float vs = fmaxf(maximum.y / 448.0f, 1e-12f);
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

  const int32_t* idx_bt =
      (d_all_idx_bt != nullptr) ? (d_all_idx_bt + static_cast<int64_t>(slot) * max_blocks_per_slot)
                                : nullptr;
  score_decode_row(idx_q + static_cast<int64_t>(b) * 512, k_fp8, k_scales, idx_bt,
                   scores_out + static_cast<int64_t>(b) * score_stride, num_complete);
}

__global__ void __launch_bounds__(1024) qsa_indexer_radix_topk_batched_kernel(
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
    select_decode_row(row_scores, num_complete, K_sel, out_sel);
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

// 5D. Batched 8-Warp GQA-Shared Sparse FlashDecoding (B = 1..16, 1 query/slot, Split-KV + Cold UVA!)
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
    const int32_t* __restrict__ d_all_idx_block_tables,  // optional [max_slots * max_blocks_per_slot]
    const void* __restrict__ cold_k_uva,
    const void* __restrict__ cold_v_uva,
    const __half* __restrict__ cold_k_scales_uva,
    const __half* __restrict__ cold_v_scales_uva,
    int32_t cold_max_phys_blocks,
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
  const int32_t* idx_bt =
      (valid_slot && d_all_idx_block_tables != nullptr)
          ? (d_all_idx_block_tables + static_cast<int64_t>(slot) * max_blocks_per_slot)
          : nullptr;

  constexpr bool kIsFwht = (kModeTag == 3 || kModeTag == 4);
  float q_reg[8];
  float acc_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (active_head) {
    const __nv_bfloat16* qp = q_in + (static_cast<int64_t>(b) * Hq + hq) * kD;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      q_reg[r] = bf16_to_f32(qp[lane + r * 32]) * softmax_scale;
    }
    if constexpr (kIsFwht) {
      fwht256_forward_warp_strided32_8f(q_reg, lane);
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
      const auto res = resolve_kv_block_hot_or_cold<kModeTag>(
          blk_id, kv_bt, idx_bt, k_pool, v_pool, k_scales, v_scales,
          cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva, cold_max_phys_blocks);
      if (res.blk_idx < 0) {
        valid_cnt = 0;
      } else {
        const int32_t d = threadIdx.x;
        for (int32_t tb = 0; tb < valid_cnt; ++tb) {
          const int64_t tok_slot =
              (static_cast<int64_t>(res.blk_idx) * Hkv + hkv) * block_size + tb;
          sK[tb][d] = load_kv_elem_t<kModeTag, false>(res.k_ptr, res.ks_ptr, s_fp8_lut, tok_slot, kD, scales_per_tok, d);
          sV[tb][d] = load_kv_elem_t<kModeTag, true>(res.v_ptr, res.vs_ptr, s_fp8_lut, tok_slot, kD, scales_per_tok, d);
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
      acc_reg[r] *= inv_l;
    }
    if constexpr (kIsFwht) {
      fwht256_inverse_warp_strided32_8f(acc_reg, lane);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      int32_t d = lane + r * 32;
      float val = acc_reg[r];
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

// 5E. Batched Tensor Core Sparse FlashDecoding (BF16 Tiered: 4 blocks = 16 tokens/iter, uint4 512B coalesced bursts + Cold UVA!)
template <int kModeTag>
__global__ void __launch_bounds__(128, 3) qsa_sparse_flash_attn_batched_tc_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ gate_in,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_seq_len_per_slot,
    const int32_t* __restrict__ d_all_block_tables,
    const int32_t* __restrict__ d_all_idx_block_tables,
    const void* __restrict__ cold_k_uva,
    const void* __restrict__ cold_v_uva,
    const __half* __restrict__ cold_k_scales_uva,
    const __half* __restrict__ cold_v_scales_uva,
    int32_t cold_max_phys_blocks,
    const int32_t* __restrict__ selected_blocks,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ split_o,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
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

  __shared__ __align__(16) __nv_bfloat16 sQ[8][kD];
  __shared__ __align__(16) __nv_bfloat16 sK[16][kD];
  __shared__ __align__(16) __nv_bfloat16 sV[16][kD + 8];
  __shared__ float s_partial_S[4][16][8];
  __shared__ __align__(16) __nv_bfloat16 sP[8][16];
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_alpha[8];
  __shared__ uint8_t s_tok_valid[16];
  __shared__ float s_fp8_lut[kModeTag == 2 ? 256 : 1];

  if constexpr (kModeTag == 2) {
    s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
    s_fp8_lut[threadIdx.x + 128] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x + 128));
  }
  if (threadIdx.x < 8) {
    s_m[threadIdx.x] = -1e30f;
    s_l[threadIdx.x] = 0.0f;
    s_alpha[threadIdx.x] = 0.0f;
  }

  const __nv_bfloat16* q_base = q_in + (static_cast<int64_t>(b) * Hq + hkv * 8) * kD;
  const uint4* q_u4 = reinterpret_cast<const uint4*>(q_base);
  #pragma unroll
  for (int iter = 0; iter < 2; ++iter) {
    const int32_t v_idx = threadIdx.x + iter * 128;
    const int32_t h = v_idx >> 5;
    const int32_t v8 = v_idx & 31;
    uint4 qv = q_u4[v_idx];
    __nv_bfloat162* q2 = reinterpret_cast<__nv_bfloat162*>(&qv);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 f = __bfloat1622float2(q2[p]);
      q2[p] = __floats2bfloat162_rn(f.x * softmax_scale, f.y * softmax_scale);
    }
    *reinterpret_cast<uint4*>(&sQ[h][v8 * 8]) = qv;
  }
  __syncthreads();

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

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
  const int32_t* idx_bt =
      (valid_slot && d_all_idx_block_tables != nullptr)
          ? (d_all_idx_block_tables + static_cast<int64_t>(slot) * max_blocks_per_slot)
          : nullptr;

  float o_acc[4][4];
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
  }

  auto process_4blocks = [&](int32_t my_blk_id, int32_t my_max_toks) {
    const int32_t base_pos = my_blk_id * block_size;
    const auto res = resolve_kv_block_hot_or_cold<kModeTag>(
        my_blk_id, kv_bt, idx_bt, k_pool, v_pool, k_scales, v_scales,
        cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva, cold_max_phys_blocks);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    #pragma unroll
    for (int32_t tb = 0; tb < 4; ++tb) {
      const int32_t tok_id = wid * 4 + tb;
      const int32_t kv_pos = base_pos + tb;
      const bool valid = (my_blk_id >= 0 && tb < my_max_toks && kv_pos <= q_abs_pos && res.blk_idx >= 0);
      if (lane == 0) s_tok_valid[tok_id] = valid ? 1u : 0u;
      if (!valid) {
        *reinterpret_cast<uint4*>(&sK[tok_id][lane * 8]) = zero4;
        *reinterpret_cast<uint4*>(&sV[tok_id][lane * 8]) = zero4;
      } else {
        const int64_t tok_slot = (static_cast<int64_t>(res.blk_idx) * Hkv + hkv) * block_size + tb;
        qsa_dequant_tok_8dims_warp<kModeTag>(
            res.k_ptr, res.ks_ptr, s_fp8_lut, tok_slot, scales_per_tok, lane, &sK[tok_id][0]);
        qsa_dequant_tok_8dims_warp<kModeTag>(
            res.v_ptr, res.vs_ptr, s_fp8_lut, tok_slot, scales_per_tok, lane, &sV[tok_id][0]);
      }
    }
    __syncthreads();

    float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int32_t d_start = wid * 64;
    #pragma unroll
    for (int32_t dk = 0; dk < 64; dk += 16) {
      const int32_t kd = d_start + dk;
      uint32_t fa[4];
      fa[0] = *reinterpret_cast<const uint32_t*>(&sK[group_id][kd + 2 * t]);
      fa[1] = *reinterpret_cast<const uint32_t*>(&sK[group_id + 8][kd + 2 * t]);
      fa[2] = *reinterpret_cast<const uint32_t*>(&sK[group_id][kd + 2 * t + 8]);
      fa[3] = *reinterpret_cast<const uint32_t*>(&sK[group_id + 8][kd + 2 * t + 8]);
      uint32_t fb[2];
      fb[0] = *reinterpret_cast<const uint32_t*>(&sQ[group_id][kd + 2 * t]);
      fb[1] = *reinterpret_cast<const uint32_t*>(&sQ[group_id][kd + 2 * t + 8]);
      qsa_mma_m16n8k16_bf16_f32(s_acc, fa, fb);
    }
    s_partial_S[wid][group_id][2 * t]         = s_acc[0];
    s_partial_S[wid][group_id][2 * t + 1]     = s_acc[1];
    s_partial_S[wid][group_id + 8][2 * t]     = s_acc[2];
    s_partial_S[wid][group_id + 8][2 * t + 1] = s_acc[3];
    __syncthreads();

    const int32_t sh = threadIdx.x >> 4;
    const int32_t stk = threadIdx.x & 15;
    const uint32_t hmask = 0xffffu << (((threadIdx.x & 31) >> 4) * 16);
    const bool v_tok = (s_tok_valid[stk] != 0u);
    const float sc = v_tok
                         ? (s_partial_S[0][stk][sh] + s_partial_S[1][stk][sh] +
                            s_partial_S[2][stk][sh] + s_partial_S[3][stk][sh])
                         : -1e30f;
    float tmax = sc;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      tmax = fmaxf(tmax, __shfl_xor_sync(hmask, tmax, off));
    }
    const float m_old = s_m[sh];
    const bool had_old = (m_old > -1e29f);
    const bool has_cur = (tmax > -1e29f);
    const float m_new = has_cur ? (had_old ? fmaxf(m_old, tmax) : tmax) : m_old;
    const float alpha = !had_old ? 0.0f : (has_cur ? __expf(m_old - m_new) : 1.0f);
    const float p = (v_tok && has_cur) ? __expf(sc - m_new) : 0.0f;
    float l_tile = p;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      l_tile += __shfl_xor_sync(hmask, l_tile, off);
    }
    sP[sh][stk] = f32_to_bf16(p);
    if (stk == 0) {
      s_m[sh] = m_new;
      s_l[sh] = s_l[sh] * alpha + l_tile;
      s_alpha[sh] = alpha;
    }
    __syncthreads();

    const float a0 = s_alpha[2 * t];
    const float a1 = s_alpha[2 * t + 1];
    uint32_t fp[2];
    fp[0] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t]);
    fp[1] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 8]);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      o_acc[dt][0] *= a0; o_acc[dt][1] *= a1; o_acc[dt][2] *= a0; o_acc[dt][3] *= a1;
      const int32_t d0 = wid * 64 + dt * 16 + group_id;
      const int32_t d1 = d0 + 8;
      uint32_t fv[4];
      fv[0] = qsa_pack_bf16x2(sV[2 * t][d0],     sV[2 * t + 1][d0]);
      fv[1] = qsa_pack_bf16x2(sV[2 * t][d1],     sV[2 * t + 1][d1]);
      fv[2] = qsa_pack_bf16x2(sV[2 * t + 8][d0], sV[2 * t + 9][d0]);
      fv[3] = qsa_pack_bf16x2(sV[2 * t + 8][d1], sV[2 * t + 9][d1]);
      qsa_mma_m16n8k16_bf16_f32(o_acc[dt], fv, fp);
    }
    __syncthreads();
  };

  const int32_t blk_per_split = (total_blocks_to_scan + num_splits - 1) / num_splits;
  const int32_t b_start = split_id * blk_per_split;
  const int32_t b_end = min(b_start + blk_per_split, total_blocks_to_scan);

  for (int32_t i = b_start; i < b_end; i += 4) {
    const int32_t idx = i + wid;
    int32_t blk_id = -1;
    if (idx < b_end) {
      const int32_t cand = use_selected
                               ? __ldg(&selected_blocks[static_cast<int64_t>(b) * K_sel + idx])
                               : idx;
      if (cand >= 0 && cand < complete_blocks) blk_id = cand;
    }
    process_4blocks(blk_id, block_size);
  }

  if (split_id == 0 && tail_toks > 0) {
    const int32_t blk_id = (wid == 0) ? complete_blocks : -1;
    const int32_t max_t = (wid == 0) ? tail_toks : 0;
    process_4blocks(blk_id, max_t);
  }

  const int32_t h0 = hkv * 8 + 2 * t;
  const int32_t h1 = h0 + 1;
  const float l0 = s_l[2 * t];
  const float l1 = s_l[2 * t + 1];
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  if (num_splits == 1) {
    const int64_t out_base0 = (static_cast<int64_t>(b) * Hq + h0) * kD;
    const int64_t out_base1 = (static_cast<int64_t>(b) * Hq + h1) * kD;
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const int32_t d0 = wid * 64 + dt * 16 + group_id;
      const int32_t d1 = d0 + 8;
      float v00 = o_acc[dt][0] * inv_l0;
      float v10 = o_acc[dt][1] * inv_l1;
      float v01 = o_acc[dt][2] * inv_l0;
      float v11 = o_acc[dt][3] * inv_l1;
      if (gate_in != nullptr) {
        v00 *= sigmoid_f32(bf16_to_f32(gate_in[out_base0 + d0]));
        v10 *= sigmoid_f32(bf16_to_f32(gate_in[out_base1 + d0]));
        v01 *= sigmoid_f32(bf16_to_f32(gate_in[out_base0 + d1]));
        v11 *= sigmoid_f32(bf16_to_f32(gate_in[out_base1 + d1]));
      }
      out_bf16[out_base0 + d0] = f32_to_bf16(v00);
      out_bf16[out_base1 + d0] = f32_to_bf16(v10);
      out_bf16[out_base0 + d1] = f32_to_bf16(v01);
      out_bf16[out_base1 + d1] = f32_to_bf16(v11);
    }
  } else {
    const int64_t sh0 = (static_cast<int64_t>(split_id) * batch_size + b) * Hq + h0;
    const int64_t sh1 = sh0 + 1;
    if (wid == 0 && group_id == 0) {
      split_m[sh0] = (l0 > 0.0f) ? s_m[2 * t] : -INFINITY;
      split_l[sh0] = l0;
      split_m[sh1] = (l1 > 0.0f) ? s_m[2 * t + 1] : -INFINITY;
      split_l[sh1] = l1;
    }
    float* so0 = split_o + sh0 * kD;
    float* so1 = split_o + sh1 * kD;
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const int32_t d0 = wid * 64 + dt * 16 + group_id;
      const int32_t d1 = d0 + 8;
      so0[d0] = o_acc[dt][0] * inv_l0;
      so1[d0] = o_acc[dt][1] * inv_l1;
      so0[d1] = o_acc[dt][2] * inv_l0;
      so1[d1] = o_acc[dt][3] * inv_l1;
    }
  }
}

// 5F. Batched 102-TFLOPS FP16 Tensor Core Sparse FlashDecoding (FP4 / FP8 / FWHT KV modes, B = 1..16 + Cold UVA!)
//     - 8 warps concurrently load 8 DIFFERENT blocks (= 32 KV tokens/iter) via coalesced 256B uint2/uint32 bursts
//       and single-lane scale broadcast -> saturates PCIe 4.0 x16 UVA read BW (~22+ GB/s/GPU) on 5x46K decode!
template <int kModeTag>  // 1 = FP4-g16, 2 = FP8-E4M3, 3 = FWHT4, 4 = FWHT-K4V3
__global__ void __launch_bounds__(256, 3) qsa_sparse_flash_attn_batched_tc_f16_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ gate_in,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_seq_len_per_slot,
    const int32_t* __restrict__ d_all_block_tables,
    const int32_t* __restrict__ d_all_idx_block_tables,
    const void* __restrict__ cold_k_uva,
    const void* __restrict__ cold_v_uva,
    const __half* __restrict__ cold_k_scales_uva,
    const __half* __restrict__ cold_v_scales_uva,
    int32_t cold_max_phys_blocks,
    const int32_t* __restrict__ selected_blocks,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ split_o,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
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

  __shared__ __align__(16) __half sQ[8][kD];
  __shared__ __align__(16) __half sKV[32][kD];
  __shared__ __align__(16) __half s_partial_S[4][32][10];
  __shared__ __align__(16) __half sP[8][34];
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_alpha[8];
  __shared__ uint8_t s_tok_valid[32];

  if (threadIdx.x < 8) {
    s_m[threadIdx.x] = -1e30f;
    s_l[threadIdx.x] = 0.0f;
    s_alpha[threadIdx.x] = 0.0f;
  }

  constexpr bool kIsFwht = (kModeTag == 3 || kModeTag == 4);
  const __nv_bfloat16* q_base = q_in + (static_cast<int64_t>(b) * Hq + hkv * 8) * kD;
  const uint4* q_u4 = reinterpret_cast<const uint4*>(q_base);
  {
    const int32_t v_idx = threadIdx.x;
    const int32_t h = v_idx >> 5;
    const int32_t v8 = v_idx & 31;
    uint4 qv = q_u4[v_idx];
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    uint4 qo;
    __half2* h2 = reinterpret_cast<__half2*>(&qo);
    if constexpr (kIsFwht) {
      float qf[8];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(q2[p]);
        qf[p * 2] = f.x;
        qf[p * 2 + 1] = f.y;
      }
      fwht256_forward_warp_8f(qf, v8, softmax_scale);
      #pragma unroll
      for (int p = 0; p < 4; ++p) h2[p] = __floats2half2_rn(qf[p * 2], qf[p * 2 + 1]);
    } else {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f = __bfloat1622float2(q2[p]);
        h2[p] = __floats2half2_rn(f.x * softmax_scale, f.y * softmax_scale);
      }
    }
    const int32_t sc = v8 ^ (h & 7);
    *reinterpret_cast<uint4*>(&sQ[h][sc * 8]) = qo;
  }
  __syncthreads();

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t qk_th = wid >> 2;
  const int32_t qk_dw = wid & 3;
  const int32_t d_start = qk_dw * 64;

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
  const int32_t* idx_bt =
      (valid_slot && d_all_idx_block_tables != nullptr)
          ? (d_all_idx_block_tables + static_cast<int64_t>(slot) * max_blocks_per_slot)
          : nullptr;

  float o_acc[2][4];
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
  }

  auto process_8blocks = [&](int32_t my_blk_id, int32_t my_max_toks) {
    const int32_t base_pos = my_blk_id * block_size;
    const auto res = resolve_kv_block_hot_or_cold<kModeTag>(
        my_blk_id, kv_bt, idx_bt, k_pool, v_pool, k_scales, v_scales,
        cold_k_uva, cold_v_uva, cold_k_scales_uva, cold_v_scales_uva, cold_max_phys_blocks);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    int warp_had_valid = 0;
    uint32_t valid_mask = 0u;
    #pragma unroll
    for (int32_t tb = 0; tb < 4; ++tb) {
      const int32_t tok_id = wid * 4 + tb;
      const int32_t kv_pos = base_pos + tb;
      const bool valid = (my_blk_id >= 0 && tb < my_max_toks && kv_pos <= q_abs_pos && res.blk_idx >= 0);
      if (lane == 0) s_tok_valid[tok_id] = valid ? 1u : 0u;
      if (valid) {
        warp_had_valid = 1;
        valid_mask |= (1u << tb);
      }
      if (!valid) {
        const int32_t sc = lane ^ (tok_id & 7);
        *reinterpret_cast<uint4*>(&sKV[tok_id][sc * 8]) = zero4;
      } else {
        const int64_t tok_slot = (static_cast<int64_t>(res.blk_idx) * Hkv + hkv) * block_size + tb;
        qsa_dequant_tok_8dims_warp_f16_swizzled<kModeTag, false>(
            res.k_ptr, res.ks_ptr, tok_slot, scales_per_tok, lane, tok_id, &sKV[tok_id][0]);
      }
    }
    if (!__syncthreads_or(warp_had_valid)) return;

    uint32_t s_acc[2] = {0u, 0u};
    const int32_t k_r = (qk_th << 4) | (lane & 15);
    const int32_t k_c_off = lane >> 4;
    const int32_t q_h = lane & 7;
    const int32_t q_c_off = (lane >> 3) & 1;
    #pragma unroll
    for (int32_t dk = 0; dk < 64; dk += 16) {
      const int32_t c_base = (d_start + dk) >> 3;
      const int32_t k_sc = (c_base + k_c_off) ^ (k_r & 7);
      const int32_t q_sc = (c_base + q_c_off) ^ (q_h & 7);
      uint32_t fa[4], fb[2];
      qsa_ldmatrix_x4(fa, qsa_smem_u32(&sKV[k_r][k_sc * 8]));
      qsa_ldmatrix_x2(fb, qsa_smem_u32(&sQ[q_h][q_sc * 8]));
      qsa_mma_m16n8k16_f16_f16(s_acc, fa, fb);
    }
    const int32_t tok_base = qk_th << 4;
    *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id][2 * t])     = s_acc[0];
    *reinterpret_cast<uint32_t*>(&s_partial_S[qk_dw][tok_base + group_id + 8][2 * t]) = s_acc[1];
    __syncthreads();

    {
      const int32_t sh = wid;
      const int32_t stk = lane;
      const bool v_tok = (s_tok_valid[stk] != 0u);
      const float sc = v_tok
                           ? (__half2float(s_partial_S[0][stk][sh]) + __half2float(s_partial_S[1][stk][sh]) +
                              __half2float(s_partial_S[2][stk][sh]) + __half2float(s_partial_S[3][stk][sh]))
                           : -1e30f;
      float tmax = sc;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
      }
      const float m_old = s_m[sh];
      const bool had_old = (m_old > -1e29f);
      const bool has_cur = (tmax > -1e29f);
      const float m_new = has_cur ? (had_old ? fmaxf(m_old, tmax) : tmax) : m_old;
      const float alpha = !had_old ? 0.0f : (has_cur ? __expf(m_old - m_new) : 1.0f);
      const float p = (v_tok && has_cur) ? __expf(sc - m_new) : 0.0f;
      float l_tile = p;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
      }
      sP[sh][stk] = __float2half(p);
      if (stk == 0) {
        s_m[sh] = m_new;
        s_l[sh] = s_l[sh] * alpha + l_tile;
        s_alpha[sh] = alpha;
      }
    }

    #pragma unroll
    for (int32_t tb = 0; tb < 4; ++tb) {
      const int32_t tok_id = wid * 4 + tb;
      const bool valid = ((valid_mask >> tb) & 1u) != 0u;
      if (!valid) {
        const int32_t sc = lane ^ (tok_id & 7);
        *reinterpret_cast<uint4*>(&sKV[tok_id][sc * 8]) = zero4;
      } else {
        const int64_t tok_slot = (static_cast<int64_t>(res.blk_idx) * Hkv + hkv) * block_size + tb;
        qsa_dequant_tok_8dims_warp_f16_swizzled<kModeTag, true>(
            res.v_ptr, res.vs_ptr, tok_slot, scales_per_tok, lane, tok_id, &sKV[tok_id][0]);
      }
    }
    __syncthreads();

    const float a0 = s_alpha[2 * t];
    const float a1 = s_alpha[2 * t + 1];
    uint32_t fp0[2], fp1[2];
    fp0[0] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t]);
    fp0[1] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 8]);
    fp1[0] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 16]);
    fp1[1] = *reinterpret_cast<const uint32_t*>(&sP[group_id][2 * t + 24]);

    const int32_t v_r0 = (lane & 7) | ((lane >> 1) & 8);
    const int32_t v_r1 = v_r0 | 16;
    const int32_t v_c_off = (lane >> 3) & 1;

    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const int32_t c_base = (wid * 32 + dt * 16) >> 3;
      const int32_t v_sc0 = (c_base + v_c_off) ^ (v_r0 & 7);
      const int32_t v_sc1 = (c_base + v_c_off) ^ (v_r1 & 7);
      uint32_t fv0[4], fv1[4];
      uint32_t tile_o[2] = {0u, 0u};
      qsa_ldmatrix_x4_trans(fv0, qsa_smem_u32(&sKV[v_r0][v_sc0 * 8]));
      qsa_mma_m16n8k16_f16_f16(tile_o, fv0, fp0);
      qsa_ldmatrix_x4_trans(fv1, qsa_smem_u32(&sKV[v_r1][v_sc1 * 8]));
      qsa_mma_m16n8k16_f16_f16(tile_o, fv1, fp1);

      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[0]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[1]));
      o_acc[dt][0] = o_acc[dt][0] * a0 + f0.x;
      o_acc[dt][1] = o_acc[dt][1] * a1 + f0.y;
      o_acc[dt][2] = o_acc[dt][2] * a0 + f1.x;
      o_acc[dt][3] = o_acc[dt][3] * a1 + f1.y;
    }
    __syncthreads();
  };

  const int32_t blk_per_split = (total_blocks_to_scan + num_splits - 1) / num_splits;
  const int32_t b_start = split_id * blk_per_split;
  const int32_t b_end = min(b_start + blk_per_split, total_blocks_to_scan);

  for (int32_t i = b_start; i < b_end; i += 8) {
    const int32_t idx = i + wid;
    int32_t blk_id = -1;
    if (idx < b_end) {
      const int32_t cand = use_selected
                               ? __ldg(&selected_blocks[static_cast<int64_t>(b) * K_sel + idx])
                               : idx;
      if (cand >= 0 && cand < complete_blocks) blk_id = cand;
    }
    process_8blocks(blk_id, block_size);
  }

  if (split_id == 0 && tail_toks > 0) {
    const int32_t blk_id = (wid == 0) ? complete_blocks : -1;
    const int32_t max_t = (wid == 0) ? tail_toks : 0;
    process_8blocks(blk_id, max_t);
  }

  const int32_t h0 = hkv * 8 + 2 * t;
  const int32_t h1 = h0 + 1;
  const float l0 = s_l[2 * t];
  const float l1 = s_l[2 * t + 1];
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  if (num_splits == 1) {
    if constexpr (kIsFwht) {
      qsa_fwht_write_out_epilogue(&sKV[0][0], o_acc, inv_l0, inv_l1, wid, lane, group_id, t,
                                  b, Hq, hkv, gate_in, out_bf16);
    } else {
      const int64_t out_base0 = (static_cast<int64_t>(b) * Hq + h0) * kD;
      const int64_t out_base1 = (static_cast<int64_t>(b) * Hq + h1) * kD;
      #pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        const int32_t d0 = wid * 32 + dt * 16 + group_id;
        const int32_t d1 = d0 + 8;
        float v00 = o_acc[dt][0] * inv_l0;
        float v10 = o_acc[dt][1] * inv_l1;
        float v01 = o_acc[dt][2] * inv_l0;
        float v11 = o_acc[dt][3] * inv_l1;
        if (gate_in != nullptr) {
          v00 *= sigmoid_f32(bf16_to_f32(gate_in[out_base0 + d0]));
          v10 *= sigmoid_f32(bf16_to_f32(gate_in[out_base1 + d0]));
          v01 *= sigmoid_f32(bf16_to_f32(gate_in[out_base0 + d1]));
          v11 *= sigmoid_f32(bf16_to_f32(gate_in[out_base1 + d1]));
        }
        out_bf16[out_base0 + d0] = f32_to_bf16(v00);
        out_bf16[out_base1 + d0] = f32_to_bf16(v10);
        out_bf16[out_base0 + d1] = f32_to_bf16(v01);
        out_bf16[out_base1 + d1] = f32_to_bf16(v11);
      }
    }
  } else {
    const int64_t sh0 = (static_cast<int64_t>(split_id) * batch_size + b) * Hq + h0;
    const int64_t sh1 = sh0 + 1;
    if (wid == 0 && group_id == 0) {
      split_m[sh0] = (l0 > 0.0f) ? s_m[2 * t] : -INFINITY;
      split_l[sh0] = l0;
      split_m[sh1] = (l1 > 0.0f) ? s_m[2 * t + 1] : -INFINITY;
      split_l[sh1] = l1;
    }
    float* so0 = split_o + sh0 * kD;
    float* so1 = split_o + sh1 * kD;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const int32_t d0 = wid * 32 + dt * 16 + group_id;
      const int32_t d1 = d0 + 8;
      so0[d0] = o_acc[dt][0] * inv_l0;
      so1[d0] = o_acc[dt][1] * inv_l1;
      so0[d1] = o_acc[dt][2] * inv_l0;
      so1[d1] = o_acc[dt][3] * inv_l1;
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

  // 4. Prefill / Large-Q (num_q > 16):
  //    4A. Default Fast Path (AIT_QSA_FAST_PREFILL=1, AIT_QSA_INT8_INDEXER=1):
  //        sm_86 102-TOPS INT8 Tensor Core (mma.m16n8k32.s8 + Zero-I2F 0x4B400000),
  //        halving K staging HBM (8 vs 16 MiB @ 256K), ZERO dot_tile HBM, ZERO cuBLAS fallback!
  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const int32_t score_stride_f16 = std::max<int32_t>(8, (max_complete + 7) & ~7);
  const size_t usable_ws = std::min<size_t>(workspace_bytes, 60ULL * 1024 * 1024);

  if (qsa_int8_indexer_enabled() && workspace != nullptr) {
    const size_t full_k_i8_bytes = align256(static_cast<size_t>(max_complete) * 128ULL);
    const size_t full_k_sc_bytes = align256(static_cast<size_t>(max_complete) * sizeof(float));
    const size_t full_k_total = full_k_i8_bytes + full_k_sc_bytes;
    const bool cache_all_k_i8 = (full_k_total + 6ULL * 1024 * 1024 <= usable_ws);
    const int32_t eff_tile = std::min<int32_t>(4096, max_complete);
    const size_t k_i8_bytes = cache_all_k_i8 ? full_k_i8_bytes
                                             : align256(static_cast<size_t>(eff_tile) * 128ULL);
    const size_t k_sc_bytes = cache_all_k_i8 ? full_k_sc_bytes
                                             : align256(static_cast<size_t>(eff_tile) * sizeof(float));
    const size_t k_buf_total = k_i8_bytes + k_sc_bytes;
    const size_t per_q_bytes =
        static_cast<size_t>(4 * 128) + static_cast<size_t>(4) * sizeof(float) +
        static_cast<size_t>(score_stride_f16) * sizeof(uint16_t) + 256ULL;

    if (usable_ws >= k_buf_total + per_q_bytes * 16ULL) {
      int32_t max_qb = static_cast<int32_t>((usable_ws - k_buf_total) / per_q_bytes);
      // Prefer multiples of 64 (full CTAs of 64 queries) up to 384!
      if (max_qb >= 64) max_qb = (max_qb / 64) * 64;
      max_qb = std::min(num_q, std::max(16, std::min(max_qb, 384)));

      uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
      int8_t* k_i8_buf = reinterpret_cast<int8_t*>(ws);
      float* k_sc_buf = reinterpret_cast<float*>(ws + k_i8_bytes);
      const size_t q_i8_bytes = align256(static_cast<size_t>(max_qb) * 4ULL * 128ULL);
      const size_t q_sc_bytes = align256(static_cast<size_t>(max_qb) * 4ULL * sizeof(float));
      int8_t* q_i8_buf = reinterpret_cast<int8_t*>(ws + k_buf_total);
      float* q_sc_buf = reinterpret_cast<float*>(ws + k_buf_total + q_i8_bytes);
      uint16_t* scores_sub = reinterpret_cast<uint16_t*>(ws + k_buf_total + q_i8_bytes + q_sc_bytes);

      if (cache_all_k_i8) {
        const int32_t deq_ctas = (max_complete + 15) / 16;
        dequant_idx_k_fp8_to_i8_kernel<<<deq_ctas, 256, 0, stream>>>(
            cache.indexer_k_fp8.as<uint8_t>(),
            cache.indexer_k_scales.as<__half>(),
            idx_bt,
            k_i8_buf, k_sc_buf, 0, max_complete);
        auto st = cuda_status(cudaGetLastError(), "dequant_idx_k_fp8_to_i8_kernel");
        if (!st) return st;
      }

      const int32_t base_q_abs = cache.seq_len - num_q;
      for (int32_t q0 = 0; q0 < num_q; q0 += max_qb) {
        const int32_t qb = std::min(max_qb, num_q - q0);
        const int32_t last_abs = base_q_abs + q0 + qb - 1;
        const int32_t sub_max_complete = (last_abs + 1) / cache.block_size;
        if (sub_max_complete <= K_sel) {
          qsa_indexer_radix_topk_f16_kernel<<<qb, 256, 0, stream>>>(
              nullptr, bt,
              selected_blocks.as<int32_t>() + static_cast<int64_t>(q0) * K_sel,
              mb ? (mb + static_cast<int64_t>(q0) * K_miss) : nullptr,
              mc ? (mc + q0) : nullptr,
              qb, base_q_abs + q0, cache.block_size, score_stride_f16, K_sel, K_miss);
          auto st = cuda_status(cudaGetLastError(), "qsa_indexer_prefill_fast_sub");
          if (!st) return st;
          continue;
        }

        bf16_to_i8_idx_quant_kernel<<<qb, 128, 0, stream>>>(
            indexer_q_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(q0) * 512LL,
            q_i8_buf, q_sc_buf, qb);
        auto st = cuda_status(cudaGetLastError(), "bf16_to_i8_idx_quant_kernel");
        if (!st) return st;

        auto launch_i8_scorer = [&](const int8_t* k_p, const float* k_s, int32_t g0, int32_t gn) {
          const int32_t k_tiles = (gn + 63) / 64;
          if (k_tiles <= 256) {
            const dim3 grid((qb + 63) / 64, (k_tiles + 3) / 4);
            qsa_indexer_score_tile_i8_kernel<4><<<grid, 256, 0, stream>>>(
                k_p, k_s, q_i8_buf, q_sc_buf, scores_sub, score_stride_f16, qb, g0, gn);
          } else {
            const dim3 grid((qb + 63) / 64, (k_tiles + 7) / 8);
            qsa_indexer_score_tile_i8_kernel<8><<<grid, 256, 0, stream>>>(
                k_p, k_s, q_i8_buf, q_sc_buf, scores_sub, score_stride_f16, qb, g0, gn);
          }
        };

        if (cache_all_k_i8) {
          launch_i8_scorer(k_i8_buf, k_sc_buf, 0, sub_max_complete);
          st = cuda_status(cudaGetLastError(), "qsa_indexer_score_tile_i8_kernel");
          if (!st) return st;
        } else {
          for (int32_t g0 = 0; g0 < sub_max_complete; g0 += eff_tile) {
            const int32_t gn = std::min(eff_tile, sub_max_complete - g0);
            const int32_t deq_ctas = (gn + 15) / 16;
            dequant_idx_k_fp8_to_i8_kernel<<<deq_ctas, 256, 0, stream>>>(
                cache.indexer_k_fp8.as<uint8_t>(),
                cache.indexer_k_scales.as<__half>(),
                idx_bt,
                k_i8_buf, k_sc_buf, g0, gn);
            launch_i8_scorer(k_i8_buf, k_sc_buf, g0, gn);
            st = cuda_status(cudaGetLastError(), "qsa_indexer_score_tile_i8_tiled");
            if (!st) return st;
          }
        }

        const int32_t rthreads = (sub_max_complete >= 16384) ? 512 : 256;
        qsa_indexer_radix_topk_f16_kernel<<<qb, rthreads, 0, stream>>>(
            scores_sub, bt,
            selected_blocks.as<int32_t>() + static_cast<int64_t>(q0) * K_sel,
            mb ? (mb + static_cast<int64_t>(q0) * K_miss) : nullptr,
            mc ? (mc + q0) : nullptr,
            qb, base_q_abs + q0, cache.block_size, score_stride_f16, K_sel, K_miss);
        st = cuda_status(cudaGetLastError(), "qsa_indexer_prefill_i8_radix");
        if (!st) return st;
      }
      return Status::ok();
    }
  }

  //    4B. Legacy FP16 Fallback Path (when AIT_QSA_FAST_PREFILL=0 or AIT_QSA_INT8_INDEXER=0):
  const size_t full_k_bytes = align256(static_cast<size_t>(max_complete) * 128ULL * sizeof(__half));
  const bool cache_all_k = (workspace != nullptr && full_k_bytes + 8ULL * 1024 * 1024 <= usable_ws);
  const int32_t eff_tile = std::min<int32_t>(2048, max_complete);
  const size_t k_buf_bytes = cache_all_k ? full_k_bytes
                                         : align256(static_cast<size_t>(eff_tile) * 128ULL * sizeof(__half));
  const size_t per_q_bytes =
      static_cast<size_t>(4 * 128) * sizeof(__half) +
      static_cast<size_t>(4 * eff_tile) * sizeof(__half) +
      static_cast<size_t>(score_stride_f16) * sizeof(uint16_t) + 256ULL;

  if (workspace != nullptr && usable_ws >= k_buf_bytes + per_q_bytes * 16ULL) {
    cublasHandle_t handle = get_cublas_handle(indexer_q_bf16.device_id);
    if (handle != nullptr) {
      AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));
      int32_t max_qb = static_cast<int32_t>((usable_ws - k_buf_bytes) / per_q_bytes);
      max_qb = std::min(num_q, std::max(16, std::min(max_qb, 256)));

      uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
      __half* k_f16_buf = reinterpret_cast<__half*>(ws);
      __half* q_sub_f16 = reinterpret_cast<__half*>(ws + k_buf_bytes);
      const size_t q_sub_bytes = align256(static_cast<size_t>(max_qb) * 4ULL * 128ULL * sizeof(__half));
      __half* dot_tile_f16 = reinterpret_cast<__half*>(ws + k_buf_bytes + q_sub_bytes);
      const size_t dot_bytes = align256(static_cast<size_t>(max_qb) * 4ULL * static_cast<size_t>(eff_tile) * sizeof(__half));
      uint16_t* scores_sub = reinterpret_cast<uint16_t*>(ws + k_buf_bytes + q_sub_bytes + dot_bytes);

      if (cache_all_k) {
        const int32_t deq_ctas = (max_complete + 15) / 16;
        dequant_idx_k_fp8_to_f16_kernel<<<deq_ctas, 256, 0, stream>>>(
            cache.indexer_k_fp8.as<uint8_t>(),
            cache.indexer_k_scales.as<__half>(),
            idx_bt,
            k_f16_buf, 0, max_complete);
      }

      const __half alpha_h = __float2half(1.0f);
      const __half beta_h = __float2half(0.0f);
      const int32_t base_q_abs = cache.seq_len - num_q;

      for (int32_t q0 = 0; q0 < num_q; q0 += max_qb) {
        const int32_t qb = std::min(max_qb, num_q - q0);
        const int32_t last_abs = base_q_abs + q0 + qb - 1;
        const int32_t sub_max_complete = (last_abs + 1) / cache.block_size;
        if (sub_max_complete <= K_sel) {
          qsa_indexer_radix_topk_f16_kernel<<<qb, 256, 0, stream>>>(
              nullptr, bt,
              selected_blocks.as<int32_t>() + static_cast<int64_t>(q0) * K_sel,
              mb ? (mb + static_cast<int64_t>(q0) * K_miss) : nullptr,
              mc ? (mc + q0) : nullptr,
              qb, base_q_abs + q0, cache.block_size, score_stride_f16, K_sel, K_miss);
          auto st = cuda_status(cudaGetLastError(), "qsa_indexer_prefill_fast_sub");
          if (!st) return st;
          continue;
        }

        // Convert & unit-scale Q[q0..q0+qb-1] BF16 -> FP16 [4*qb, 128] (safe for 102 TFLOPS FP16-acc!)
        bf16_to_f16_idx_unit_scaled_kernel<<<qb, 256, 0, stream>>>(
            indexer_q_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(q0) * 512LL,
            q_sub_f16, qb);

        // Fuse aligned long-context rows without materializing [qb,4,K].
        // Preserve the original query batching and the exact final 2048-wide
        // cuBLAS tile boundary: rounding a suffix can change FP16 ranking.
        int32_t fused_end = 0;
        if (cache_all_k && max_complete >= 8192 && qb >= 128 && (qb & 31) == 0) {
          fused_end = (sub_max_complete & 63) == 0
                          ? sub_max_complete
                          : (sub_max_complete / eff_tile) * eff_tile;
          if (fused_end > 0) {
            const dim3 grid(qb / 32, (fused_end / 64 + kIndexerTiles - 1) / kIndexerTiles);
            qsa_indexer_score_tile_f16_kernel<<<grid, 128, 0, stream>>>(
                k_f16_buf, q_sub_f16, scores_sub, score_stride_f16, fused_end);
            auto st = cuda_status(cudaGetLastError(), "qsa_indexer_score_tile_f16_kernel");
            if (!st) return st;
          }
        }

        for (int32_t g0 = fused_end; g0 < sub_max_complete; g0 += eff_tile) {
          const int32_t gn = std::min(eff_tile, sub_max_complete - g0);
          const __half* k_ptr = nullptr;
          if (cache_all_k) {
            k_ptr = k_f16_buf + static_cast<int64_t>(g0) * 128LL;
          } else {
            const int32_t deq_ctas = (gn + 15) / 16;
            dequant_idx_k_fp8_to_f16_kernel<<<deq_ctas, 256, 0, stream>>>(
                cache.indexer_k_fp8.as<uint8_t>(),
                cache.indexer_k_scales.as<__half>(),
                idx_bt,
                k_f16_buf, g0, gn);
            k_ptr = k_f16_buf;
          }

          AIT_CUBLAS_CHECK(cublasGemmEx(
              handle, CUBLAS_OP_T, CUBLAS_OP_N,
              gn, qb * 4, 128,
              &alpha_h,
              k_ptr, CUDA_R_16F, 128,
              q_sub_f16, CUDA_R_16F, 128,
              &beta_h,
              dot_tile_f16, CUDA_R_16F, gn,
              CUBLAS_COMPUTE_16F,
              CUBLAS_GEMM_DEFAULT_TENSOR_OP));

          const int64_t work = ((gn & 7) == 0 && (g0 & 7) == 0)
                                   ? (static_cast<int64_t>(qb) * (gn >> 3))
                                   : (static_cast<int64_t>(qb) * gn);
          qsa_indexer_relu_sum_tile_f16_kernel<<<static_cast<int>((work + 255) / 256), 256, 0, stream>>>(
              dot_tile_f16, scores_sub, qb, gn, g0, score_stride_f16);
        }

        // Parallel 2-Pass 11/4-bit FP16 Radix Top-512 across all `qb` queries (saturates all 28 SMs!)
        const int32_t rthreads = (sub_max_complete >= 16384) ? 512 : 256;
        qsa_indexer_radix_topk_f16_kernel<<<qb, rthreads, 0, stream>>>(
            scores_sub, bt,
            selected_blocks.as<int32_t>() + static_cast<int64_t>(q0) * K_sel,
            mb ? (mb + static_cast<int64_t>(q0) * K_miss) : nullptr,
            mc ? (mc + q0) : nullptr,
            qb, base_q_abs + q0, cache.block_size, score_stride_f16, K_sel, K_miss);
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

  // Engage FlashDecoding Split-KV for Decode/MTP/Suffix (num_q <= kMaxSoloOrderRows = 16).
  // Keep identical num_splits=16 across num_q=1..16 so K=0 == M=5 == M=8..16 bit-for-bit
  // AND the specialized kDecode=true kernel stays active (~2 MiB << 64 MiB workspace at M=16)!
  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  int32_t num_splits = 1;
  if (num_q <= kMaxSoloOrderRows && workspace != nullptr) {
    constexpr int32_t target = 16;
    const size_t o_need = align256(static_cast<size_t>(target) * num_q * Hq * D * sizeof(float));
    const size_t m_need = align256(static_cast<size_t>(target) * num_q * Hq * sizeof(float));
    const size_t need = o_need + 2ULL * m_need;
    num_splits = (workspace_bytes >= need) ? target : 1;
  }

  cudaStream_t stream = as_stream(cuda_stream);
  float* split_o = nullptr;
  float* split_m = nullptr;
  float* split_l = nullptr;
  size_t split_ws_used = 0;
  if (num_splits > 1) {
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    size_t o_bytes = align256(static_cast<size_t>(num_splits) * num_q * Hq * D * sizeof(float));
    size_t m_bytes = align256(static_cast<size_t>(num_splits) * num_q * Hq * sizeof(float));
    split_o = reinterpret_cast<float*>(ws);
    split_m = reinterpret_cast<float*>(ws + o_bytes);
    split_l = reinterpret_cast<float*>(ws + o_bytes + m_bytes);
    split_ws_used = o_bytes + 2ULL * m_bytes;
  }

  // For multi-query MTP decode (num_q >= 2) with Cold UVA active, stage unique cold blocks ONCE
  // into remaining workspace VRAM (~63 MiB free!) to eliminate 5x redundant PCIe reads (100% CUDA Graph safe!).
  ColdStageBuffers cold_stage{};
  if (num_q >= 2 && workspace != nullptr && workspace_bytes > split_ws_used) {
    auto st_stage = try_stage_cold_blocks_in_workspace(
        cache, selected_blocks, cache.d_seq_len, num_q, start_pos, scales_per_tok, sel_rows, K_sel,
        /*skip_in_chunk=*/false, reinterpret_cast<uint8_t*>(workspace) + split_ws_used,
        workspace_bytes - split_ws_used, stream, cold_stage);
    if (!st_stage) return st_stage;
  }

  dim3 grid(num_q, Hkv, num_splits);
  const bool use_tc = (Hkv > 0 && (Hq / Hkv) == 8 && (Hq % Hkv) == 0 && cache.block_size == 4);
  const int32_t* bt_ptr = cache.block_table.empty() ? nullptr : cache.block_table.as<int32_t>();
  const int32_t* idx_bt_ptr =
      cache.indexer_block_table.empty() ? nullptr : cache.indexer_block_table.as<int32_t>();
  const __half* cold_ks_ptr = reinterpret_cast<const __half*>(cache.cold_k_scales_uva_ptr);
  const __half* cold_vs_ptr = reinterpret_cast<const __half*>(cache.cold_v_scales_uva_ptr);
  auto launch_flash = [&]<int kTag>() {
    if (use_tc) {
      if constexpr (kTag == 0) {
        qsa_sparse_flash_attn_tc_kernel<0><<<grid, 128, 0, stream>>>(
            q_bf16.as<__nv_bfloat16>(),
            output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
            nullptr, nullptr,
            cache.k_pool.data, cache.v_pool.data,
            cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
            cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
            bt_ptr, idx_bt_ptr,
            cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
            cache.cold_max_phys_blocks,
            cold_stage.stage_map, cold_stage.stage_k, cold_stage.stage_v,
            cold_stage.stage_ks, cold_stage.stage_vs,
            selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
            cache.d_seq_len,
            out_bf16.as<__nv_bfloat16>(),
            split_o, split_m, split_l,
            num_q, start_pos, Hq, Hkv, cache.block_size, scales_per_tok,
            sel_rows, K_sel, softmax_scale);
      } else {
        auto emit = [&]<bool kDecode>() {
          qsa_sparse_flash_attn_tc_f16_kernel<kTag, false, kDecode><<<grid, 256, 0, stream>>>(
              q_bf16.as<__nv_bfloat16>(),
              output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
              nullptr, nullptr,
              cache.k_pool.data, cache.v_pool.data,
              cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
              cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
              bt_ptr, idx_bt_ptr,
              cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
              cache.cold_max_phys_blocks,
              cold_stage.stage_map, cold_stage.stage_k, cold_stage.stage_v,
              cold_stage.stage_ks, cold_stage.stage_vs,
              selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
              cache.d_seq_len,
              out_bf16.as<__nv_bfloat16>(),
              split_o, split_m, split_l,
              num_q, start_pos, Hq, Hkv, cache.block_size, scales_per_tok,
              sel_rows, K_sel, softmax_scale);
        };
        if (num_splits == 16 && Hkv == 1 && !selected_blocks.empty() && K_sel == 512 &&
            scales_per_tok == (kTag == 1 ? 16 : 1)) {
          emit.template operator()<true>();
        } else {
          emit.template operator()<false>();
        }
      }
    } else {
      qsa_sparse_flash_attn_kernel<kTag><<<grid, 256, 0, stream>>>(
          q_bf16.as<__nv_bfloat16>(),
          output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
          nullptr, nullptr,
          cache.k_pool.data, cache.v_pool.data,
          cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
          cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
          bt_ptr, idx_bt_ptr,
          cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
          cache.cold_max_phys_blocks,
          cold_stage.stage_map, cold_stage.stage_k, cold_stage.stage_v,
          cold_stage.stage_ks, cold_stage.stage_vs,
          selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
          cache.d_seq_len,
          out_bf16.as<__nv_bfloat16>(),
          split_o, split_m, split_l,
          num_q, start_pos, Hq, Hkv, cache.block_size, scales_per_tok,
          sel_rows, K_sel, softmax_scale);
    }
  };
  if (cache.kv_mode == KvMode::Bf16Tiered) launch_flash.template operator()<0>();
  else if (cache.kv_mode == KvMode::Fp4Vram) launch_flash.template operator()<1>();
  else if (cache.kv_mode == KvMode::Fwht4Vram) launch_flash.template operator()<3>();
  else if (cache.kv_mode == KvMode::FwhtK4V3Vram) launch_flash.template operator()<4>();
  else launch_flash.template operator()<2>();
  auto st = cuda_status(cudaGetLastError(), "qsa_sparse_flash_attn_kernel");
  if (!st) return st;

  if (num_splits > 1) {
    const bool is_fwht =
        (cache.kv_mode == KvMode::Fwht4Vram || cache.kv_mode == KvMode::FwhtK4V3Vram);
    if (is_fwht) {
      qsa_split_kv_reduce_kernel<true><<<num_q * Hq, 256, 0, stream>>>(
          split_o, split_m, split_l,
          output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
          out_bf16.as<__nv_bfloat16>(), num_splits, num_q, Hq);
    } else {
      qsa_split_kv_reduce_kernel<false><<<num_q * Hq, 256, 0, stream>>>(
          split_o, split_m, split_l,
          output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
          out_bf16.as<__nv_bfloat16>(), num_splits, num_q, Hq);
    }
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
  cudaStream_t stream = as_stream(cuda_stream);

  const int32_t* bt_ptr = cache.block_table.empty() ? nullptr : cache.block_table.as<int32_t>();
  const int32_t* idx_bt_ptr =
      cache.indexer_block_table.empty() ? nullptr : cache.indexer_block_table.as<int32_t>();
  const __half* cold_ks_ptr = reinterpret_cast<const __half*>(cache.cold_k_scales_uva_ptr);
  const __half* cold_vs_ptr = reinterpret_cast<const __half*>(cache.cold_v_scales_uva_ptr);

  const int32_t total_kv = start_pos + chunk_len;
  const int32_t max_complete = total_kv / cache.block_size;
  const bool is_dense_causal =
      (selected_blocks.empty() || K_sel <= 0 || max_complete <= K_sel);

  // Fast Path 1: Dense Causal Tiled cuBLAS Tensor Core FlashAttention-2 (<= 2K or no sparsity, Hkv == 1)!
  // Zero transpose (Q[bq, Hq, 256] IS [bq*Hq, 256] row-major!), causal triangle skip cuts FLOPs in HALF!
  if (is_dense_causal && Hkv == 1 && chunk_len >= 16 && total_kv <= 8192 &&
      !k_chunk_bf16.empty() && !v_chunk_bf16.empty() && workspace != nullptr) {
    cublasHandle_t handle = get_cublas_handle(q_bf16.device_id);
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t kv_buf_bytes =
        (start_pos > 0) ? align256(static_cast<size_t>(total_kv) * D * sizeof(__nv_bfloat16)) : 0ULL;
    const size_t per_q_tile_bytes =
        static_cast<size_t>(Hq) * static_cast<size_t>(total_kv) * (sizeof(float) + sizeof(__nv_bfloat16)) + 512ULL;
    const size_t usable_ws = std::min<size_t>(workspace_bytes, 60ULL * 1024 * 1024);

    if (handle != nullptr && usable_ws >= 2ULL * kv_buf_bytes + per_q_tile_bytes * 16ULL) {
      AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));
      uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
      const __nv_bfloat16* K_all = nullptr;
      const __nv_bfloat16* V_all = nullptr;
      uint8_t* sp_ws = ws;

      if (start_pos == 0) {
        K_all = k_chunk_bf16.as<__nv_bfloat16>();
        V_all = v_chunk_bf16.as<__nv_bfloat16>();
      } else {
        __nv_bfloat16* K_buf = reinterpret_cast<__nv_bfloat16*>(ws);
        __nv_bfloat16* V_buf = reinterpret_cast<__nv_bfloat16*>(ws + kv_buf_bytes);
        sp_ws = ws + 2ULL * kv_buf_bytes;
        const int32_t deq_blocks = (start_pos + 7) / 8;
        if (cache.kv_mode == KvMode::Bf16Tiered) {
          qsa_dequant_prefix_kv_kernel<0><<<deq_blocks, 256, 0, stream>>>(
              cache.k_pool.data, cache.v_pool.data, nullptr, nullptr,
              bt_ptr, idx_bt_ptr,
              cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
              cache.cold_max_phys_blocks,
              K_buf, V_buf, start_pos, cache.block_size, scales_per_tok);
        } else if (cache.kv_mode == KvMode::Fp4Vram) {
          qsa_dequant_prefix_kv_kernel<1><<<deq_blocks, 256, 0, stream>>>(
              cache.k_pool.data, cache.v_pool.data,
              cache.k_scales.as<__half>(), cache.v_scales.as<__half>(),
              bt_ptr, idx_bt_ptr,
              cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
              cache.cold_max_phys_blocks,
              K_buf, V_buf, start_pos, cache.block_size, scales_per_tok);
        } else if (cache.kv_mode == KvMode::Fwht4Vram) {
          qsa_dequant_prefix_kv_kernel<3><<<deq_blocks, 256, 0, stream>>>(
              cache.k_pool.data, cache.v_pool.data,
              cache.k_scales.as<__half>(), cache.v_scales.as<__half>(),
              bt_ptr, idx_bt_ptr,
              cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
              cache.cold_max_phys_blocks,
              K_buf, V_buf, start_pos, cache.block_size, scales_per_tok);
        } else if (cache.kv_mode == KvMode::FwhtK4V3Vram) {
          qsa_dequant_prefix_kv_kernel<4><<<deq_blocks, 256, 0, stream>>>(
              cache.k_pool.data, cache.v_pool.data,
              cache.k_scales.as<__half>(), cache.v_scales.as<__half>(),
              bt_ptr, idx_bt_ptr,
              cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
              cache.cold_max_phys_blocks,
              K_buf, V_buf, start_pos, cache.block_size, scales_per_tok);
        } else {
          qsa_dequant_prefix_kv_kernel<2><<<deq_blocks, 256, 0, stream>>>(
              cache.k_pool.data, cache.v_pool.data,
              cache.k_scales.as<__half>(), cache.v_scales.as<__half>(),
              bt_ptr, idx_bt_ptr,
              cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
              cache.cold_max_phys_blocks,
              K_buf, V_buf, start_pos, cache.block_size, scales_per_tok);
        }
        auto st = cuda_status(cudaGetLastError(), "qsa_dequant_prefix_kv_kernel");
        if (!st) return st;
        const size_t chunk_kv_bytes = static_cast<size_t>(chunk_len) * D * sizeof(__nv_bfloat16);
        AIT_CUDA_CHECK(cudaMemcpyAsync(K_buf + static_cast<int64_t>(start_pos) * D,
                                       k_chunk_bf16.data, chunk_kv_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        AIT_CUDA_CHECK(cudaMemcpyAsync(V_buf + static_cast<int64_t>(start_pos) * D,
                                       v_chunk_bf16.data, chunk_kv_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        K_all = K_buf;
        V_all = V_buf;
      }

      const size_t sp_avail = usable_ws - 2ULL * kv_buf_bytes;
      int32_t max_bq = static_cast<int32_t>(sp_avail / std::max<size_t>(1, per_q_tile_bytes));
      max_bq = std::min<int32_t>(chunk_len, std::clamp<int32_t>(max_bq, 16, 256));

      const __nv_bfloat16* Q_base = q_bf16.as<__nv_bfloat16>();
      __nv_bfloat16* O_base = out_bf16.as<__nv_bfloat16>();
      const float alpha_scale = softmax_scale;
      const float alpha_one = 1.0f;
      const float beta_zero = 0.0f;

      for (int32_t q0 = 0; q0 < chunk_len; q0 += max_bq) {
        const int32_t bq = std::min(max_bq, chunk_len - q0);
        const int32_t kv_len = start_pos + q0 + bq;  // Causal triangle skip!
        const int32_t q_rows = bq * Hq;
        const size_t s_bytes = align256(static_cast<size_t>(q_rows) * static_cast<size_t>(kv_len) * sizeof(float));
        float* S_tile = reinterpret_cast<float*>(sp_ws);
        __nv_bfloat16* P_tile = reinterpret_cast<__nv_bfloat16*>(sp_ws + s_bytes);

        // GEMM 1: S_tile[bq*Hq, kv_len] = softmax_scale * Q[bq*Hq, 256] @ K_all[kv_len, 256]^T (EXACT FP32!)
        AIT_CUBLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            kv_len, q_rows, D,
            &alpha_scale,
            K_all, CUDA_R_16BF, D,
            Q_base + static_cast<int64_t>(q0) * Hq * D, CUDA_R_16BF, D,
            &beta_zero,
            S_tile, CUDA_R_32F, kv_len,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        // Exact SMEM-cached FP32 causal softmax -> P_tile[bq*Hq, kv_len] BF16
        const size_t smem_bytes = static_cast<size_t>(kv_len) * sizeof(float);
        qsa_causal_row_softmax_f32_to_bf16_kernel<<<q_rows, 256, smem_bytes, stream>>>(
            S_tile, P_tile, Hq, start_pos + q0, kv_len);
        auto st = cuda_status(cudaGetLastError(), "qsa_causal_row_softmax_f32_to_bf16_kernel");
        if (!st) return st;

        // GEMM 2: O[bq*Hq, 256] = P_tile[bq*Hq, kv_len] @ V_all[kv_len, 256] (writes directly to out_bf16!)
        AIT_CUBLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N,
            D, q_rows, kv_len,
            &alpha_one,
            V_all, CUDA_R_16BF, D,
            P_tile, CUDA_R_16BF, kv_len,
            &beta_zero,
            O_base + static_cast<int64_t>(q0) * Hq * D, CUDA_R_16BF, D,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      }

      if (!output_gate_bf16.empty()) {
        const int64_t numel = static_cast<int64_t>(chunk_len) * Hq * D;
        const int64_t work = ((numel & 7) == 0) ? (numel >> 3) : numel;
        qsa_apply_output_gate_vec8_kernel<<<static_cast<int>((work + 255) / 256), 256, 0, stream>>>(
            O_base, output_gate_bf16.as<__nv_bfloat16>(), numel);
        return cuda_status(cudaGetLastError(), "qsa_apply_output_gate_vec8_kernel");
      }
      return Status::ok();
    }
  }

  // Fast Path 2: Native sm_86 Tensor Core Sparse FlashAttention-2 (>2K..256K or Hkv > 1, + GPU-Staged Cold UVA)!
  // Stage unique cold blocks ONCE into idle workspace VRAM (up to ~29K FP8 / ~14.5K BF16 unique blocks!)
  // with ZERO host sync -> eliminates 100x-500x redundant PCIe reads across T=2048 queries (9x-29x faster!).
  ColdStageBuffers cold_stage{};
  if (chunk_len >= 2 && workspace != nullptr && workspace_bytes > 0) {
    auto st_stage = try_stage_cold_blocks_in_workspace(
        cache, selected_blocks, nullptr, chunk_len, start_pos, scales_per_tok, sel_rows, K_sel,
        /*skip_in_chunk=*/!k_chunk_bf16.empty(), workspace, workspace_bytes, stream, cold_stage);
    if (!st_stage) return st_stage;
  }

  // For FWHT modes, pre-rotate in-chunk K & V ONCE into workspace (~12 us for 2K toks)
  // so inner sparse attention loops execute ZERO FWHT transforms on in-chunk KV!
  const __nv_bfloat16* k_chunk_ptr = k_chunk_bf16.empty() ? nullptr : k_chunk_bf16.as<__nv_bfloat16>();
  const __nv_bfloat16* v_chunk_ptr = v_chunk_bf16.empty() ? nullptr : v_chunk_bf16.as<__nv_bfloat16>();
  if ((cache.kv_mode == KvMode::Fwht4Vram || cache.kv_mode == KvMode::FwhtK4V3Vram) &&
      k_chunk_ptr != nullptr && v_chunk_ptr != nullptr) {
    const int32_t num_vecs = chunk_len * Hkv;
    const size_t vec_bytes = ((static_cast<size_t>(num_vecs) * D * sizeof(__nv_bfloat16)) + 255ULL) & ~255ULL;
    if (workspace != nullptr && workspace_bytes >= 2ULL * vec_bytes) {
      __nv_bfloat16* k_rot = reinterpret_cast<__nv_bfloat16*>(workspace);
      __nv_bfloat16* v_rot = reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(workspace) + vec_bytes);
      const int grid_rot = (num_vecs * 2 + 7) / 8;
      qsa_fwht_rotate_chunk_bf16_kernel<<<grid_rot, 256, 0, stream>>>(
          k_chunk_ptr, v_chunk_ptr, k_rot, v_rot, num_vecs);
      auto st_rot = cuda_status(cudaGetLastError(), "qsa_fwht_rotate_chunk_bf16_kernel");
      if (!st_rot) return st_rot;
      k_chunk_ptr = k_rot;
      v_chunk_ptr = v_rot;
    } else {
      k_chunk_ptr = nullptr;
      v_chunk_ptr = nullptr;
    }
  }

  dim3 grid(chunk_len, Hkv, 1);
  const bool use_tc = (Hkv > 0 && (Hq / Hkv) == 8 && (Hq % Hkv) == 0 && cache.block_size == 4);
  auto launch_flash = [&]<int kTag>() {
    if (use_tc) {
      if constexpr (kTag == 0) {
        qsa_sparse_flash_attn_tc_kernel<0><<<grid, 128, 0, stream>>>(
            q_bf16.as<__nv_bfloat16>(),
            output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
            k_chunk_ptr,
            v_chunk_ptr,
            cache.k_pool.data, cache.v_pool.data,
            cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
            cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
            bt_ptr, idx_bt_ptr,
            cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
            cache.cold_max_phys_blocks,
            cold_stage.stage_map, cold_stage.stage_k, cold_stage.stage_v,
            cold_stage.stage_ks, cold_stage.stage_vs,
            selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
            nullptr,
            out_bf16.as<__nv_bfloat16>(),
            nullptr, nullptr, nullptr,
            chunk_len, start_pos, Hq, Hkv, cache.block_size, scales_per_tok,
            sel_rows, K_sel, softmax_scale);
      } else {
        const int fast_mode = qsa_fast_attn_mode();
        const bool can_2q = (!selected_blocks.empty() && K_sel > 0 && K_sel <= 512);
        if (fast_mode == 2 && can_2q && chunk_len >= 16) {
          (void)launch_qsa_sparse_prefill_2q_f16<kTag>(
              q_bf16.as<__nv_bfloat16>(),
              output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
              k_chunk_ptr,
              v_chunk_ptr,
              cache.k_pool.data, cache.v_pool.data,
              cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
              cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
              bt_ptr, idx_bt_ptr,
              cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
              cache.cold_max_phys_blocks,
              cold_stage.stage_map, cold_stage.stage_k, cold_stage.stage_v,
              cold_stage.stage_ks, cold_stage.stage_vs,
              selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
              out_bf16.as<__nv_bfloat16>(),
              chunk_len, start_pos, Hq, Hkv, scales_per_tok, sel_rows, K_sel, softmax_scale,
              q_bf16.device_id, stream);
        } else if (fast_mode > 0 && chunk_len >= 16) {
          (void)launch_qsa_sparse_prefill_fast_f16<kTag, true>(
              q_bf16.as<__nv_bfloat16>(),
              output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
              k_chunk_ptr,
              v_chunk_ptr,
              cache.k_pool.data, cache.v_pool.data,
              cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
              cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
              bt_ptr, idx_bt_ptr,
              cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
              cache.cold_max_phys_blocks,
              cold_stage.stage_map, cold_stage.stage_k, cold_stage.stage_v,
              cold_stage.stage_ks, cold_stage.stage_vs,
              selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
              out_bf16.as<__nv_bfloat16>(),
              chunk_len, start_pos, Hq, Hkv, scales_per_tok, sel_rows, K_sel, softmax_scale,
              q_bf16.device_id, stream);
        } else {
          auto emit = [&]<bool kPlan>() {
            qsa_sparse_flash_attn_tc_f16_kernel<kTag, kPlan><<<grid, 256, 0, stream>>>(
                q_bf16.as<__nv_bfloat16>(),
                output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
                k_chunk_ptr,
                v_chunk_ptr,
                cache.k_pool.data, cache.v_pool.data,
                cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
                cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
                bt_ptr, idx_bt_ptr,
                cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
                cache.cold_max_phys_blocks,
                cold_stage.stage_map, cold_stage.stage_k, cold_stage.stage_v,
                cold_stage.stage_ks, cold_stage.stage_vs,
                selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
                nullptr,
                out_bf16.as<__nv_bfloat16>(),
                nullptr, nullptr, nullptr,
                chunk_len, start_pos, Hq, Hkv, cache.block_size, scales_per_tok,
                sel_rows, K_sel, softmax_scale);
          };
          if (Hkv == 1 && K_sel == 512 && sel_rows == chunk_len && chunk_len >= 32 &&
              scales_per_tok == (kTag == 1 ? 16 : 1)) {
            emit.template operator()<true>();
          } else {
            emit.template operator()<false>();
          }
        }
      }
    } else {
      qsa_sparse_flash_attn_kernel<kTag><<<grid, 256, 0, stream>>>(
          q_bf16.as<__nv_bfloat16>(),
          output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
          k_chunk_ptr,
          v_chunk_ptr,
          cache.k_pool.data, cache.v_pool.data,
          cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
          cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
          bt_ptr, idx_bt_ptr,
          cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
          cache.cold_max_phys_blocks,
          cold_stage.stage_map, cold_stage.stage_k, cold_stage.stage_v,
          cold_stage.stage_ks, cold_stage.stage_vs,
          selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
          nullptr,
          out_bf16.as<__nv_bfloat16>(),
          nullptr, nullptr, nullptr,
          chunk_len, start_pos, Hq, Hkv, cache.block_size, scales_per_tok,
          sel_rows, K_sel, softmax_scale);
    }
  };
  if (cache.kv_mode == KvMode::Bf16Tiered) launch_flash.template operator()<0>();
  else if (cache.kv_mode == KvMode::Fp4Vram) launch_flash.template operator()<1>();
  else if (cache.kv_mode == KvMode::Fwht4Vram) launch_flash.template operator()<3>();
  else if (cache.kv_mode == KvMode::FwhtK4V3Vram) launch_flash.template operator()<4>();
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

  // Fixed Split-KV count per batch size tuned to 2-4 CTAs/SM across 28 SMs of RTX 3060
  // (100% CUDA Graph capturable across B=1..16 while keeping workspace < 1.5 MiB!)
  int32_t num_splits = 1;
  if (workspace != nullptr) {
    // Preserve the attention reduction tree when other slots enter or leave.
    constexpr int32_t target = 16;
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
  const bool use_tc = (Hkv > 0 && (Hq / Hkv) == 8 && (Hq % Hkv) == 0 && cache.block_size == 4);
  const __half* cold_ks_ptr = reinterpret_cast<const __half*>(cache.cold_k_scales_uva_ptr);
  const __half* cold_vs_ptr = reinterpret_cast<const __half*>(cache.cold_v_scales_uva_ptr);
  auto launch_flash = [&]<int kTag>() {
    if (use_tc) {
      if constexpr (kTag == 0) {
        qsa_sparse_flash_attn_batched_tc_kernel<0><<<grid, 128, 0, stream>>>(
            q_bf16.as<__nv_bfloat16>(),
            output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
            cache.k_pool.data, cache.v_pool.data,
            cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
            cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
            slots.d_slot_ids,
            slots.d_seq_len_per_slot,
            slots.d_all_block_tables,
            slots.d_all_indexer_block_tables,
            cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
            cache.cold_max_phys_blocks,
            selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
            out_bf16.as<__nv_bfloat16>(),
            split_o, split_m, split_l,
            B, slots.max_slots, slots.max_blocks_per_slot,
            Hq, Hkv, cache.block_size, scales_per_tok, K_sel, softmax_scale);
      } else {
        qsa_sparse_flash_attn_batched_tc_f16_kernel<kTag><<<grid, 256, 0, stream>>>(
            q_bf16.as<__nv_bfloat16>(),
            output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
            cache.k_pool.data, cache.v_pool.data,
            cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
            cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
            slots.d_slot_ids,
            slots.d_seq_len_per_slot,
            slots.d_all_block_tables,
            slots.d_all_indexer_block_tables,
            cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
            cache.cold_max_phys_blocks,
            selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
            out_bf16.as<__nv_bfloat16>(),
            split_o, split_m, split_l,
            B, slots.max_slots, slots.max_blocks_per_slot,
            Hq, Hkv, cache.block_size, scales_per_tok, K_sel, softmax_scale);
      }
    } else {
      qsa_sparse_flash_attn_batched_kernel<kTag><<<grid, 256, 0, stream>>>(
          q_bf16.as<__nv_bfloat16>(),
          output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
          cache.k_pool.data, cache.v_pool.data,
          cache.k_scales.empty() ? nullptr : cache.k_scales.as<__half>(),
          cache.v_scales.empty() ? nullptr : cache.v_scales.as<__half>(),
          slots.d_slot_ids,
          slots.d_seq_len_per_slot,
          slots.d_all_block_tables,
          slots.d_all_indexer_block_tables,
          cache.cold_k_uva_ptr, cache.cold_v_uva_ptr, cold_ks_ptr, cold_vs_ptr,
          cache.cold_max_phys_blocks,
          selected_blocks.empty() ? nullptr : selected_blocks.as<int32_t>(),
          out_bf16.as<__nv_bfloat16>(),
          split_o, split_m, split_l,
          B, slots.max_slots, slots.max_blocks_per_slot,
          Hq, Hkv, cache.block_size, scales_per_tok, K_sel, softmax_scale);
    }
  };
  if (cache.kv_mode == KvMode::Bf16Tiered) launch_flash.template operator()<0>();
  else if (cache.kv_mode == KvMode::Fp4Vram) launch_flash.template operator()<1>();
  else if (cache.kv_mode == KvMode::Fwht4Vram) launch_flash.template operator()<3>();
  else if (cache.kv_mode == KvMode::FwhtK4V3Vram) launch_flash.template operator()<4>();
  else launch_flash.template operator()<2>();
  auto st = cuda_status(cudaGetLastError(), "qsa_sparse_flash_attn_batched_kernel");
  if (!st) return st;

  if (num_splits > 1) {
    const bool is_fwht =
        (cache.kv_mode == KvMode::Fwht4Vram || cache.kv_mode == KvMode::FwhtK4V3Vram);
    if (is_fwht) {
      qsa_split_kv_reduce_kernel<true><<<B * Hq, 256, 0, stream>>>(
          split_o, split_m, split_l,
          output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
          out_bf16.as<__nv_bfloat16>(), num_splits, B, Hq);
    } else {
      qsa_split_kv_reduce_kernel<false><<<B * Hq, 256, 0, stream>>>(
          split_o, split_m, split_l,
          output_gate_bf16.empty() ? nullptr : output_gate_bf16.as<__nv_bfloat16>(),
          out_bf16.as<__nv_bfloat16>(), num_splits, B, Hq);
    }
    return cuda_status(cudaGetLastError(), "qsa_split_kv_reduce_batched");
  }
  return Status::ok();
}

}  // namespace ait::kernels::qsa
