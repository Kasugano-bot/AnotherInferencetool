#include "ait/kernels.h"
#include "cuda_helpers.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace ait::kernels::deltanet {

using namespace ait::kernels::detail;

static std::atomic<int> g_dn_fast_scan_override{-1};

namespace {

inline int deltanet_fast_scan_mode() {
  const int ov = g_dn_fast_scan_override.load(std::memory_order_relaxed);
  if (ov >= 0) return ov;
  static const int mode = []() {
    const char* env = std::getenv("AIT_DN_FAST_SCAN");
    if (env == nullptr || env[0] == '\0') return 1;
    if (env[0] == '0' && env[1] == '\0') return 0;
    if (env[0] == '2' && env[1] == '\0') return 2;
    return 1;
  }();
  return mode;
}

// ===========================================================================
// 1. Causal Depthwise Conv1D (k=4) + SiLU + In-Place conv_state Update
//    Works for both Decode (num_steps = 1..5) and Prefill (seq_len up to 2048+).
// ===========================================================================
template <int kKernelSize>
__global__ void deltanet_causal_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,       // [B, T, C]
    const __nv_bfloat16* __restrict__ conv_weight,  // [C, K]
    __nv_bfloat16* __restrict__ conv_state,         // [B, C, K-1]
    __nv_bfloat16* __restrict__ qkv_out,            // [B, T, C]
    int32_t batch_size,
    int32_t seq_len,
    int32_t channels,
    int32_t runtime_kernel_size) {
  const int32_t kernel_size = kKernelSize ? kKernelSize : runtime_kernel_size;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_bc = static_cast<int64_t>(batch_size) * channels;
  if (idx >= total_bc) return;

  const int32_t b = static_cast<int32_t>(idx / channels);
  const int32_t c = static_cast<int32_t>(idx % channels);
  const int32_t state_len = kernel_size - 1;  // 3

  float w[8];
  for (int k = 0; k < kernel_size; ++k) {
    w[k] = bf16_to_f32(conv_weight[static_cast<int64_t>(c) * kernel_size + k]);
  }

  __nv_bfloat16* st_ptr = conv_state + (static_cast<int64_t>(b) * channels + c) * state_len;
  float s_old[8];
  for (int i = 0; i < state_len; ++i) {
    s_old[i] = bf16_to_f32(st_ptr[i]);
  }

  const int64_t b_base = static_cast<int64_t>(b) * seq_len * channels;
  // The K=4 instantiation keeps the three previous samples in registers.
  // In MTP each projected token is loaded once, including the final tail.
  for (int32_t t = 0; t < seq_len; ++t) {
    const int64_t offset = b_base + static_cast<int64_t>(t) * channels + c;
    const float x = bf16_to_f32(qkv_in[offset]);
    float acc = 0.0f;
    for (int k = 0; k < state_len; ++k) acc += s_old[k] * w[k];
    acc += x * w[state_len];
    // Match HF causal_conv1d_fn: conv output in BF16, then SiLU -> BF16
    float conv_bf16 = bf16_to_f32(f32_to_bf16(acc));
    qkv_out[offset] = f32_to_bf16(silu_f32(conv_bf16));
    for (int k = 1; k < state_len; ++k) s_old[k - 1] = s_old[k];
    if (state_len > 0) s_old[state_len - 1] = x;
  }

  for (int i = 0; i < state_len; ++i) {
    st_ptr[i] = f32_to_bf16(s_old[i]);
  }
}

// 2D Tiled Causal Conv1D (k<=8) + SiLU for long Prefill (saturates all 28 SMs instead of 16 CTAs!)
__global__ void deltanet_causal_conv1d_silu_tiled_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,       // [B, T, C]
    const __nv_bfloat16* __restrict__ conv_weight,  // [C, K]
    const __nv_bfloat16* __restrict__ conv_state,   // [B, C, K-1] (read-only during tiled pass)
    __nv_bfloat16* __restrict__ qkv_out,            // [B, T, C]
    int32_t batch_size,
    int32_t seq_len,
    int32_t channels,
    int32_t kernel_size,
    int32_t t_tile) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_bc = static_cast<int64_t>(batch_size) * channels;
  if (idx >= total_bc) return;

  const int32_t t0 = static_cast<int32_t>(blockIdx.y) * t_tile;
  if (t0 >= seq_len) return;
  const int32_t t1 = min(t0 + t_tile, seq_len);

  const int32_t b = static_cast<int32_t>(idx / channels);
  const int32_t c = static_cast<int32_t>(idx % channels);
  const int32_t state_len = kernel_size - 1;

  float w[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    w[k] = (k < kernel_size) ? bf16_to_f32(conv_weight[static_cast<int64_t>(c) * kernel_size + k]) : 0.0f;
  }

  const __nv_bfloat16* st_ptr = conv_state + (static_cast<int64_t>(b) * channels + c) * state_len;
  const int64_t b_base = static_cast<int64_t>(b) * seq_len * channels;
  auto read_u = [&](int32_t t_rel) -> float {
    if (t_rel < 0) {
      const int32_t si = state_len + t_rel;
      return (si >= 0 && si < state_len) ? bf16_to_f32(st_ptr[si]) : 0.0f;
    }
    return bf16_to_f32(qkv_in[b_base + static_cast<int64_t>(t_rel) * channels + c]);
  };

  // Maintain sliding window in registers (reads each input element ONLY ONCE instead of 4x!)
  float win[8];
  for (int i = 0; i < state_len; ++i) {
    win[i] = read_u(t0 - state_len + i);
  }
  for (int32_t t = t0; t < t1; ++t) {
    const float cur = bf16_to_f32(qkv_in[b_base + static_cast<int64_t>(t) * channels + c]);
    float acc = 0.0f;
    for (int i = 0; i < state_len; ++i) acc += win[i] * w[i];
    acc += cur * w[state_len];
    float conv_bf16 = bf16_to_f32(f32_to_bf16(acc));
    qkv_out[b_base + static_cast<int64_t>(t) * channels + c] = f32_to_bf16(silu_f32(conv_bf16));
    for (int i = 0; i + 1 < state_len; ++i) win[i] = win[i + 1];
    if (state_len > 0) win[state_len - 1] = cur;
  }
}

__global__ void deltanet_update_conv_state_tail_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,       // [B, T, C]
    __nv_bfloat16* __restrict__ conv_state,         // [B, C, K-1]
    int32_t batch_size,
    int32_t seq_len,
    int32_t channels,
    int32_t state_len) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_bc = static_cast<int64_t>(batch_size) * channels;
  if (idx >= total_bc) return;
  const int32_t b = static_cast<int32_t>(idx / channels);
  const int32_t c = static_cast<int32_t>(idx % channels);
  __nv_bfloat16* st_ptr = conv_state + (static_cast<int64_t>(b) * channels + c) * state_len;
  const int64_t b_base = static_cast<int64_t>(b) * seq_len * channels;
  for (int i = 0; i < state_len; ++i) {
    const int32_t src_t = seq_len - state_len + i;
    // A short final pass may still need history from the previous pass.
    // The source is always ahead of i when shifting in place.
    st_ptr[i] = src_t < 0 ? st_ptr[state_len + src_t]
                          : qkv_in[b_base + static_cast<int64_t>(src_t) * channels + c];
  }
}

// ===========================================================================
// 2. Fused Multi-Step Decode Kernel (num_steps = 1..5, supports MTP!)
//    Each CTA owns one 32-column slice of S[b, hv, 128, 128] -> 4 CTAs/head
//    = 64 CTAs on 28 SMs of RTX 3060!
//    State tile S[128, 32] stays 100% in registers across all MTP steps:
//    128 threads x 32 floats = 4096 floats -> ZERO HBM re-reads across steps!
// ===========================================================================
template <int kKeyDim = 128, int kValTile = 32>
__global__ void deltanet_decode_recurrent_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,  // [B, T, conv_dim]
    const __nv_bfloat16* __restrict__ a_proj,    // [B, T, Hv]
    const __nv_bfloat16* __restrict__ b_proj,    // [B, T, Hv]
    const void* __restrict__ a_log,              // [Hv] FP32 or BF16
    DType a_log_dtype,
    const void* __restrict__ dt_bias,            // [Hv] FP32 or BF16
    DType dt_bias_dtype,
    float* __restrict__ ssm_state,               // [B, Hv, Dk, Dv] FP32
    __nv_bfloat16* __restrict__ core_out,        // [B, T, Hv, Dv] BF16
    int32_t batch_size,
    int32_t num_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t val_dim) {
  // Grid: (val_dim / kValTile, num_v_heads, batch_size)
  // Block: 128 threads (4 warps x 32 lanes)
  //   lane = vd offset within kValTile (0..31)
  //   warp = kd block (0..3), each thread owns 32 kd rows: kd = warp * 32 + r
  const int32_t vd_tile = blockIdx.x;
  const int32_t hv = blockIdx.y;
  const int32_t b = blockIdx.z;
  const int32_t vd = vd_tile * kValTile + (threadIdx.x & 31);
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;

  const int32_t gva_ratio = num_v_heads / num_k_heads;
  const int32_t hk = hv / gva_ratio;
  const int32_t key_total = num_k_heads * kKeyDim;
  const int32_t conv_dim = 2 * key_total + num_v_heads * val_dim;

  // Load state S[b, hv, kd, vd] into registers ONCE
  float* s_head = ssm_state + (static_cast<int64_t>(b) * num_v_heads + hv) * kKeyDim * val_dim;
  constexpr int kRowsPerWarp = kKeyDim / 4;  // 32
  float s_reg[kRowsPerWarp];
  const int32_t kd_base = wid * kRowsPerWarp;
  if (vd < val_dim) {
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      s_reg[r] = s_head[(kd_base + r) * val_dim + vd];
    }
  }

  const float a_log_val = load_scale_f32(a_log, hv, a_log_dtype);
  const float neg_exp_a = -expf(a_log_val);
  const float dt_bias_val = load_scale_f32(dt_bias, hv, dt_bias_dtype);
  const float q_scale = rsqrtf(static_cast<float>(kKeyDim));

  __shared__ float s_q[kKeyDim];
  __shared__ float s_k[kKeyDim];
  __shared__ float2 s_norm[4];
  // All four warps read the KV partials. Keep output partials separate so
  // a faster warp cannot overwrite a value before a sibling has read it.
  __shared__ float s_kv[4][kValTile];
  __shared__ float s_out[4][kValTile];

  for (int32_t t = 0; t < num_steps; ++t) {
    const int64_t tok_off = (static_cast<int64_t>(b) * num_steps + t) * conv_dim;
    const __nv_bfloat16* q_ptr = qkv_conv + tok_off + hk * kKeyDim;
    const __nv_bfloat16* k_ptr = qkv_conv + tok_off + key_total + hk * kKeyDim;
    const __nv_bfloat16* v_ptr = qkv_conv + tok_off + 2 * key_total + hv * val_dim;

    // 1. Load Q & K into SMEM + exact FP32 L2-norm + Q /= sqrt(128)
    float qv = bf16_to_f32(q_ptr[threadIdx.x]);
    float kv = bf16_to_f32(k_ptr[threadIdx.x]);
    // Publish both sets of warp sums together. Match the original XOR
    // reduction tree for lanes 0..3 of warp 0, including its FP32 order.
    const float q_warp = warp_reduce_sum(qv * qv);
    const float k_warp = warp_reduce_sum(kv * kv);
    if (lane == 0) s_norm[wid] = make_float2(q_warp, k_warp);
    __syncthreads();
    const float q_sq = (s_norm[0].x + s_norm[2].x) + (s_norm[1].x + s_norm[3].x);
    const float k_sq = (s_norm[0].y + s_norm[2].y) + (s_norm[1].y + s_norm[3].y);
    s_q[threadIdx.x] = qv * rsqrtf(q_sq + 1e-6f) * q_scale;
    s_k[threadIdx.x] = kv * rsqrtf(k_sq + 1e-6f);
    __syncthreads();

    // 2. Compute decay = exp(g) and beta = sigmoid(b)
    const int64_t ab_off = (static_cast<int64_t>(b) * num_steps + t) * num_v_heads + hv;
    const float beta = sigmoid_f32(bf16_to_f32(b_proj[ab_off]));
    const float a_val = bf16_to_f32(a_proj[ab_off]);
    const float g = neg_exp_a * softplus_f32(a_val + dt_bias_val);
    const float decay = expf(g);

    // 3. Decay state & compute partial kv_mem = sum_kd (S[kd, vd] * k[kd])
    float p_kv = 0.0f;
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      s_reg[r] *= decay;
      p_kv += s_reg[r] * s_k[kd_base + r];
    }
    s_kv[wid][lane] = p_kv;
    __syncthreads();

    float kv_mem = s_kv[0][lane] + s_kv[1][lane] + s_kv[2][lane] + s_kv[3][lane];
    float v_val = (vd < val_dim) ? bf16_to_f32(v_ptr[vd]) : 0.0f;
    float delta = (v_val - kv_mem) * beta;

    // 4. Delta update S += k * delta & compute partial output o = sum_kd (S[kd, vd] * q[kd])
    float p_o = 0.0f;
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      s_reg[r] += s_k[kd_base + r] * delta;
      p_o += s_reg[r] * s_q[kd_base + r];
    }
    s_out[wid][lane] = p_o;
    __syncthreads();

    if (wid == 0 && vd < val_dim) {
      float o_val = s_out[0][lane] + s_out[1][lane] + s_out[2][lane] + s_out[3][lane];
      int64_t out_off = ((static_cast<int64_t>(b) * num_steps + t) * num_v_heads + hv) * val_dim + vd;
      core_out[out_off] = f32_to_bf16(o_val);
    }
    // The next iteration synchronizes on s_norm before reusing s_out.
  }

  // Write updated state S back to HBM ONCE
  if (vd < val_dim) {
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      s_head[(kd_base + r) * val_dim + vd] = s_reg[r];
    }
  }
}

// ===========================================================================
// 3. Chunkwise-64 Parallel Prefill Kernels (Exact UT-Transform Algorithm!)
//    Matches `torch_chunk_gated_delta_rule` in modeling_qwen4_moe.py:242-357.
// ===========================================================================

// Stage A: Prepare L2-normalized Q, K, raw V, beta, and cumulative chunk decay
// Layout of chunked tensors: [BH, NC, C, D] where BH = B * Hv, C = chunk_size (64)
__global__ void deltanet_chunk_prepare_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,  // [B, L, conv_dim]
    const __nv_bfloat16* __restrict__ a_proj,    // [B, L, Hv]
    const __nv_bfloat16* __restrict__ b_proj,    // [B, L, Hv]
    const void* __restrict__ a_log,
    DType a_log_dtype,
    const void* __restrict__ dt_bias,
    DType dt_bias_dtype,
    __nv_bfloat16* __restrict__ Q_norm,          // [BH, NC, C, D] BF16
    __nv_bfloat16* __restrict__ K_norm,          // [BH, NC, C, D] BF16
    __nv_bfloat16* __restrict__ V_beta,          // [BH, NC, C, D] BF16
    float* __restrict__ beta_out,                // [BH, NC, C]
    float* __restrict__ cum_decay_out,           // [BH, NC, C]
    float* __restrict__ chunk_decay_out,         // [BH, NC]
    int32_t batch_size,
    int32_t seq_len,
    int32_t num_chunks,
    int32_t chunk_size,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t key_dim,
    int32_t val_dim) {
  // Grid: (num_chunks, batch_size * num_v_heads)
  // Block: 128 threads (each thread handles 1 dim d in 0..127 across the chunk!)
  const int32_t c = blockIdx.x;
  const int32_t bh = blockIdx.y;
  const int32_t b = bh / num_v_heads;
  const int32_t hv = bh % num_v_heads;
  const int32_t hk = hv / (num_v_heads / num_k_heads);
  const int32_t d = threadIdx.x;

  const int32_t key_total = num_k_heads * key_dim;
  const int32_t conv_dim = 2 * key_total + num_v_heads * val_dim;
  const float neg_exp_a = -expf(load_scale_f32(a_log, hv, a_log_dtype));
  const float dt_b = load_scale_f32(dt_bias, hv, dt_bias_dtype);
  const float q_scale = rsqrtf(static_cast<float>(key_dim));

  __shared__ float s_g[128];
  __shared__ float s_cum[128];
  __shared__ float s_beta[128];

  // Compute g and beta for all t_in_chunk in parallel
  if (d < chunk_size) {
    int32_t t = c * chunk_size + d;
    if (t < seq_len) {
      int64_t ab_off = (static_cast<int64_t>(b) * seq_len + t) * num_v_heads + hv;
      float av = bf16_to_f32(a_proj[ab_off]);
      float bv = bf16_to_f32(b_proj[ab_off]);
      s_g[d] = neg_exp_a * softplus_f32(av + dt_b);
      s_beta[d] = sigmoid_f32(bv);
    } else {
      s_g[d] = 0.0f;
      s_beta[d] = 0.0f;
    }
  }
  __syncthreads();

  if (d == 0) {
    float acc = 0.0f;
    for (int32_t i = 0; i < chunk_size; ++i) {
      acc += s_g[i];
      s_cum[i] = acc;
    }
    chunk_decay_out[static_cast<int64_t>(bh) * num_chunks + c] = expf(acc);
  }
  __syncthreads();

  if (d < chunk_size) {
    int64_t meta_off = (static_cast<int64_t>(bh) * num_chunks + c) * chunk_size + d;
    beta_out[meta_off] = s_beta[d];
    cum_decay_out[meta_off] = s_cum[d];
  }

  const int64_t chunk_vec_base = (static_cast<int64_t>(bh) * num_chunks + c) * chunk_size * key_dim;
  // 4 warps handle 4 tokens in parallel, 32 lanes x 4 dims = 128 dims -> ZERO __syncthreads() per token!
  const int32_t wid = threadIdx.x >> 5;   // 0..3
  const int32_t lane = threadIdx.x & 31;  // 0..31
  const int32_t d4 = lane << 2;           // 0, 4, ..., 124
  for (int32_t i = wid; i < chunk_size; i += 4) {
    const int32_t t = c * chunk_size + i;
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q_sq = 0.0f, k_sq = 0.0f;
    if (t < seq_len) {
      const int64_t tok_off = (static_cast<int64_t>(b) * seq_len + t) * conv_dim;
      const uint2 rq = *reinterpret_cast<const uint2*>(qkv_conv + tok_off + hk * key_dim + d4);
      const uint2 rk = *reinterpret_cast<const uint2*>(qkv_conv + tok_off + key_total + hk * key_dim + d4);
      const uint2 rv = *reinterpret_cast<const uint2*>(qkv_conv + tok_off + 2 * key_total + hv * val_dim + d4);
      const __nv_bfloat162* qb2 = reinterpret_cast<const __nv_bfloat162*>(&rq);
      const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&rk);
      const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
      float2 q0 = __bfloat1622float2(qb2[0]); float2 q1 = __bfloat1622float2(qb2[1]);
      float2 k0 = __bfloat1622float2(kb2[0]); float2 k1 = __bfloat1622float2(kb2[1]);
      float2 v0 = __bfloat1622float2(vb2[0]); float2 v1 = __bfloat1622float2(vb2[1]);
      qv[0] = q0.x; qv[1] = q0.y; qv[2] = q1.x; qv[3] = q1.y;
      kv[0] = k0.x; kv[1] = k0.y; kv[2] = k1.x; kv[3] = k1.y;
      vv[0] = v0.x; vv[1] = v0.y; vv[2] = v1.x; vv[3] = v1.y;
      q_sq = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
      k_sq = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
    }
    q_sq = warp_reduce_sum(q_sq);
    k_sq = warp_reduce_sum(k_sq);
    const float q_inv = (t < seq_len) ? (rsqrtf(q_sq + 1e-6f) * q_scale) : 0.0f;
    const float k_inv = (t < seq_len) ? rsqrtf(k_sq + 1e-6f) : 0.0f;
    const float bi = (t < seq_len) ? s_beta[i] : 0.0f;

    const int64_t out_off = chunk_vec_base + static_cast<int64_t>(i) * key_dim + d4;
    uint2 q_out, k_out, v_out;
    __nv_bfloat162* qo2 = reinterpret_cast<__nv_bfloat162*>(&q_out);
    __nv_bfloat162* ko2 = reinterpret_cast<__nv_bfloat162*>(&k_out);
    __nv_bfloat162* vo2 = reinterpret_cast<__nv_bfloat162*>(&v_out);
    qo2[0] = __floats2bfloat162_rn(qv[0] * q_inv, qv[1] * q_inv);
    qo2[1] = __floats2bfloat162_rn(qv[2] * q_inv, qv[3] * q_inv);
    ko2[0] = __floats2bfloat162_rn(kv[0] * k_inv, kv[1] * k_inv);
    ko2[1] = __floats2bfloat162_rn(kv[2] * k_inv, kv[3] * k_inv);
    vo2[0] = __floats2bfloat162_rn(vv[0] * bi, vv[1] * bi);
    vo2[1] = __floats2bfloat162_rn(vv[2] * bi, vv[3] * bi);
    *reinterpret_cast<uint2*>(Q_norm + out_off) = q_out;
    *reinterpret_cast<uint2*>(K_norm + out_off) = k_out;
    *reinterpret_cast<uint2*>(V_beta + out_off) = v_out;
  }
}

// Stage B2: Fast Causal Mask + Exact FP32 Unit-Lower-Triangular Inversion (L^{-1} -> W_inv) + K/Q Decay!
// Uses BF16 HBM I/O (2x less bandwidth, 2x cuBLAS TFLOPS) with FULL FP32 triangular inversion in SMEM!
template <int kChunk = 64, int kDim = 128>
__global__ void deltanet_chunk_ut_invert_kernel(
    __nv_bfloat16* __restrict__ Q_inout,            // [BH, NC, C, D] -> Q_dec
    __nv_bfloat16* __restrict__ K_inout,            // [BH, NC, C, D] -> K_dec
    __nv_bfloat16* __restrict__ K_scaled_out,       // [BH, NC, C, D] -> K * beta * exp(cum)
    const float* __restrict__ beta_buf,             // [BH, NC, C]
    const float* __restrict__ cum_decay,            // [BH, NC, C]
    __nv_bfloat16* __restrict__ intra_attn_inout,   // [BH, NC, C, C] (in: Q@K^T, out: causal decayed intra_attn)
    __nv_bfloat16* __restrict__ W_inv_inout,        // [BH, NC, C, C] (in: K@K^T, out: L^{-1})
    int32_t num_chunks) {
  const int32_t c = blockIdx.x;
  const int32_t bh = blockIdx.y;
  const int32_t tid = threadIdx.x;

  const int64_t meta_base = (static_cast<int64_t>(bh) * num_chunks + c) * kChunk;
  const int64_t vec_base = meta_base * kDim;
  const int64_t mat_base = meta_base * kChunk;

  __nv_bfloat16* Q = Q_inout + vec_base;
  __nv_bfloat16* K = K_inout + vec_base;
  __nv_bfloat16* K_sc = K_scaled_out + vec_base;
  __nv_bfloat16* intra = intra_attn_inout + mat_base;
  __nv_bfloat16* W_inv = W_inv_inout + mat_base;

  // Packed single-matrix SMEM (16.6 KiB -> 3x occupancy, ZERO bank conflicts!):
  //   - Strictly lower triangle s_M[i][j] (i > j) stores L[i][j] (read-only during invert)
  //   - Strictly upper triangle s_M[j][i] (j < i) stores B[i][j] = (L^{-1})[i][j] transposed!
  __shared__ float s_M[kChunk][kChunk + 1];
  __shared__ float s_cum[kChunk];
  __shared__ float s_beta[kChunk];

  if (tid < kChunk) {
    s_cum[tid] = cum_decay[meta_base + tid];
    s_beta[tid] = beta_buf[meta_base + tid];
  }
  __syncthreads();

  // 1. Apply causal pairwise decay to Q@K^T -> intra_attn, and K@K^T -> strict lower tri s_M
  for (int32_t idx = tid; idx < kChunk * kChunk; idx += blockDim.x) {
    const int32_t i = idx >> 6;
    const int32_t j = idx & 63;
    if (i < j) {
      s_M[i][j] = 0.0f;
      intra[idx] = f32_to_bf16(0.0f);
    } else if (i == j) {
      s_M[i][i] = 1.0f;
    } else {
      float pw_decay = expf(s_cum[i] - s_cum[j]);
      intra[idx] = f32_to_bf16(bf16_to_f32(intra[idx]) * pw_decay);
      s_M[i][j] = bf16_to_f32(W_inv[idx]) * s_beta[i] * pw_decay;
    }
  }
  __syncthreads();

  // 2. Invert unit-lower-triangular L -> B = L^{-1} into strictly upper triangle s_M[j][i]
  for (int32_t i = 1; i < kChunk; ++i) {
    if (tid < i) {
      const int32_t j = tid;
      float acc = s_M[i][j];
      for (int32_t m = j + 1; m < i; ++m) {
        acc += s_M[i][m] * s_M[j][m];
      }
      s_M[j][i] = -acc;
    }
    __syncthreads();
  }

  // 3. Write W_inv = B back to global memory as BF16 for cuBLAS BF16 Tensor Core GEMM
  for (int32_t idx = tid; idx < kChunk * kChunk; idx += blockDim.x) {
    const int32_t i = idx >> 6;
    const int32_t j = idx & 63;
    float v = (i < j) ? 0.0f : ((i == j) ? 1.0f : s_M[j][i]);
    W_inv[idx] = f32_to_bf16(v);
  }

  // 4. Prepare K_scaled = K * beta * exp(cum), Q_dec = Q * exp(cum), K_dec = K * exp(cum_last - cum)
  const float cum_last = s_cum[kChunk - 1];
  const int32_t total_vec8 = (kChunk * kDim) >> 3;
  uint4* q8 = reinterpret_cast<uint4*>(Q);
  uint4* k8 = reinterpret_cast<uint4*>(K);
  uint4* ks8 = reinterpret_cast<uint4*>(K_sc);
  for (int32_t idx8 = tid; idx8 < total_vec8; idx8 += blockDim.x) {
    const int32_t r = idx8 >> 4;  // 0..63 (16 uint4s per 128-dim BF16 row)
    const float ec = expf(s_cum[r]);
    const float bk = s_beta[r] * ec;
    const float kd = expf(cum_last - s_cum[r]);
    uint4 qv = q8[idx8];
    uint4 kv = k8[idx8];
    uint4 qout, kout, ksout;
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
    __nv_bfloat162* qo = reinterpret_cast<__nv_bfloat162*>(&qout);
    __nv_bfloat162* ko = reinterpret_cast<__nv_bfloat162*>(&kout);
    __nv_bfloat162* kso = reinterpret_cast<__nv_bfloat162*>(&ksout);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 fq = __bfloat1622float2(qb[p]);
      float2 fk = __bfloat1622float2(kb[p]);
      kso[p] = __floats2bfloat162_rn(fk.x * bk, fk.y * bk);
      qo[p] = __floats2bfloat162_rn(fq.x * ec, fq.y * ec);
      ko[p] = __floats2bfloat162_rn(fk.x * kd, fk.y * kd);
    }
    ks8[idx8] = ksout;
    q8[idx8] = qout;
    k8[idx8] = kout;
  }
}

// Ampere sm_86 BF16 & FP16 Tensor Core MMA + cp.async + ldmatrix primitives for Chunkwise Prefill!
__device__ __forceinline__ void dn_mma_m16n8k16_bf16_f32(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void dn_mma_m16n8k16_f16_f16(
    uint32_t (&d)[2], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void dn_mma_m16n8k16_f16_f32(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void dn_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void dn_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n");
}

template <int N>
__device__ __forceinline__ void dn_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void dn_ldmatrix_x4(uint32_t (&dst)[4], const void* smem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
               : "r"(smem_addr));
}

__device__ __forceinline__ void dn_ldmatrix_x4_trans(uint32_t (&dst)[4], const void* smem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
               : "r"(smem_addr));
}

__device__ __forceinline__ void dn_ldmatrix_x2_trans(uint32_t (&dst)[2], const void* smem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(dst[0]), "=r"(dst[1])
               : "r"(smem_addr));
}

// Conflict-free XOR swizzles for 16-byte (8 BF16) chunks and 4-byte (FP32) 64x64 matrix:
// - 128-BF16 / 64-BF16 rows (16 or 8 uint4/row): c8 ^ (r & 7)
// - 32-BF16 rows (4 uint4/row, 2 rows per 32-bank cycle): c8 ^ ((r >> 1) & 3)
// - 64x64 FP32 matrix (both row & column conflict-free with ZERO padding!): c ^ (r & 31)
__device__ __forceinline__ int32_t dn_swz_c8_128(int32_t r, int32_t c8) { return c8 ^ (r & 7); }
__device__ __forceinline__ int32_t dn_swz_c8_64(int32_t r, int32_t c8) { return c8 ^ (r & 7); }
__device__ __forceinline__ int32_t dn_swz_c8_32(int32_t r, int32_t c8) { return c8 ^ ((r >> 1) & 3); }
__device__ __forceinline__ int32_t dn_swz_f32_64(int32_t r, int32_t c) { return c ^ (r & 31); }

// ===========================================================================
// MEGA-FUSED Stage 1+2+3 Tensor-Core Kernel (k=4, C=64, D=Dv=128):
//   Replaces Conv1D + ChunkPrepare + 4 cuBLAS StridedBatched GEMMs + UT-Invert
//   with ONE single sm_86 BF16 Tensor-Core kernel (ZERO cuBLAS launches, 3.85x less HBM!).
//   - Bulk cp.async.cg 128-bit loads for Q/K/V (1 DRAM latency instead of 64 serial!)
//   - 256-thread Block-Recursive FP32 UT Inversion (4x16x16 -> 2x32x32 -> 64x64: 4 syncs vs 63!)
//   - Overlaps V cp.async behind UT inversion!
//   Grid: (NC, BH), Block: 256 threads (8 warps), SMEM: 49,664 B -> 2 CTAs/SM!
// ===========================================================================
__global__ void __launch_bounds__(256, 2) deltanet_fused_prep_ut_tc_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,       // [B, cur_len, conv_dim]
    const __nv_bfloat16* __restrict__ conv_weight,  // [conv_dim, 4]
    const __nv_bfloat16* __restrict__ conv_state,   // [B, conv_dim, 3] (read-only!)
    const __nv_bfloat16* __restrict__ a_proj,       // [B, cur_len, Hv]
    const __nv_bfloat16* __restrict__ b_proj,       // [B, cur_len, Hv]
    const void* __restrict__ a_log,
    DType a_log_dtype,
    const void* __restrict__ dt_bias,
    DType dt_bias_dtype,
    __nv_bfloat16* __restrict__ Q_dec_out,          // [BH, NC, 64, 128] BF16
    __nv_bfloat16* __restrict__ K_dec_out,          // [BH, NC, 64, 128] BF16
    __nv_bfloat16* __restrict__ k_cumd_out,         // [BH, NC, 64, 128] BF16
    __nv_bfloat16* __restrict__ new_values_out,     // [BH, NC, 64, 128] BF16
    __nv_bfloat16* __restrict__ intra_attn_out,     // [BH, NC, 64, 64]  BF16
    float* __restrict__ chunk_decay_out,            // [BH, NC]          FP32
    int32_t seq_len,
    int32_t num_chunks,
    int32_t num_k_heads,
    int32_t num_v_heads) {
  constexpr int32_t kChunk = 64;
  constexpr int32_t kDim = 128;
  constexpr int32_t kStateLen = 3;

  const int32_t c = blockIdx.x;
  const int32_t bh = blockIdx.y;
  const int32_t b = bh / num_v_heads;
  const int32_t hv = bh % num_v_heads;
  const int32_t hk = hv / (num_v_heads / num_k_heads);

  const int32_t tid = threadIdx.x;     // 0..255
  const int32_t wid = tid >> 5;        // 0..7
  const int32_t lane = tid & 31;       // 0..31
  const int32_t group_id = lane >> 2;  // 0..7
  const int32_t t_lane = lane & 3;     // 0..3

  const int32_t key_total = num_k_heads * kDim;
  const int32_t conv_dim = 2 * key_total + num_v_heads * kDim;
  const int64_t b_qkv_base = static_cast<int64_t>(b) * seq_len * conv_dim;
  const int64_t b_st_base = static_cast<int64_t>(b) * conv_dim;
  const int32_t t0_chunk = c * kChunk;

  // Total SMEM = 16,384 + 16,384 + 16,384 + 512 = 49,664 B -> 2 CTAs/SM (99,328 <= 101,376 B)!
  struct SharedLayout {
    __nv_bfloat16 sQ[kChunk][kDim];
    __nv_bfloat16 sK[kChunk][kDim];
    union {
      float sM[kChunk][kChunk];  // XOR-swizzled dn_swz_f32_64(r, c) -> 0 bank conflicts, 0 padding!
      __nv_bfloat16 sW[kChunk][kChunk];
    } sm_u;
    float s_cum[kChunk];
    float s_beta[kChunk];
  };
  extern __shared__ __align__(16) uint8_t smem_raw[];
  SharedLayout& sm = *reinterpret_cast<SharedLayout*>(smem_raw);
  auto& sQ = sm.sQ;
  auto& sK = sm.sK;
  auto& sm_u = sm.sm_u;
  auto& s_cum = sm.s_cum;
  auto& s_beta = sm.s_beta;

  // --- Phase 1a: Bulk cp.async.cg load ALL 64 rows of raw Q & K into sQ/sK (1 DRAM latency!) ---
  {
    const int32_t q_ch0 = hk * kDim;
    const int32_t k_ch0 = key_total + hk * kDim;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx8 = tid + iter * 256;
      const int32_t r = idx8 >> 4;
      const int32_t c8 = idx8 & 15;
      const int32_t sc8 = dn_swz_c8_128(r, c8);
      const int32_t t = t0_chunk + r;
      const int32_t nbytes = (t < seq_len) ? 16 : 0;
      const int64_t row_off = b_qkv_base + static_cast<int64_t>(min(t, seq_len - 1)) * conv_dim;
      dn_cp_async_cg_16(&sQ[r][sc8 << 3], qkv_in + row_off + q_ch0 + (c8 << 3), nbytes);
      dn_cp_async_cg_16(&sK[r][sc8 << 3], qkv_in + row_off + k_ch0 + (c8 << 3), nbytes);
    }
    dn_cp_async_commit();
  }

  // Overlapped with cp.async: load a/b metadata, conv weights, and 3-tap pre-chunk history!
  if (tid < kChunk) {
    const int32_t t = t0_chunk + tid;
    if (t < seq_len) {
      const float neg_exp_a = -expf(load_scale_f32(a_log, hv, a_log_dtype));
      const float dt_b = load_scale_f32(dt_bias, hv, dt_bias_dtype);
      const int64_t ab_off = (static_cast<int64_t>(b) * seq_len + t) * num_v_heads + hv;
      const float av = bf16_to_f32(a_proj[ab_off]);
      const float bv = bf16_to_f32(b_proj[ab_off]);
      s_cum[tid] = neg_exp_a * softplus_f32(av + dt_b);  // temp storage for g[i]
      s_beta[tid] = sigmoid_f32(bv);
    } else {
      s_cum[tid] = 0.0f;
      s_beta[tid] = 0.0f;
    }
  }

  const int32_t is_k = tid >> 7;  // 0=Q, 1=K
  const int32_t d_qk = tid & 127;
  const int32_t ch_qk = is_k * key_total + hk * kDim + d_qk;
  const __nv_bfloat16* cw_qk = conv_weight + static_cast<int64_t>(ch_qk) * 4;
  const float w0 = bf16_to_f32(cw_qk[0]);
  const float w1 = bf16_to_f32(cw_qk[1]);
  const float w2 = bf16_to_f32(cw_qk[2]);
  const float w3 = bf16_to_f32(cw_qk[3]);
  const __nv_bfloat16* st_qk = conv_state + (b_st_base + ch_qk) * kStateLen;
  auto read_prev_qk = [&](int32_t t_rel) -> float {
    if (t_rel < 0) return bf16_to_f32(st_qk[kStateLen + t_rel]);
    if (t_rel >= seq_len) return 0.0f;
    return bf16_to_f32(qkv_in[b_qkv_base + static_cast<int64_t>(t_rel) * conv_dim + ch_qk]);
  };
  float win0 = read_prev_qk(t0_chunk - 3);
  float win1 = read_prev_qk(t0_chunk - 2);
  float win2 = read_prev_qk(t0_chunk - 1);

  dn_cp_async_wait<0>();
  __syncthreads();

  // --- Phase 1b: In-SMEM Conv1D (k=4) + SiLU for Q & K (ZERO HBM stalls!) ---
  {
    const int32_t c8 = d_qk >> 3;
    const int32_t in8 = d_qk & 7;
    #pragma unroll 4
    for (int32_t i = 0; i < kChunk; ++i) {
      const int32_t sc8 = dn_swz_c8_128(i, c8);
      const int32_t col_s = (sc8 << 3) + in8;
      const int32_t t = t0_chunk + i;
      float val = 0.0f;
      __nv_bfloat16 val_b = f32_to_bf16(0.0f);
      if (t < seq_len) {
        const float cur = bf16_to_f32(is_k == 0 ? sQ[i][col_s] : sK[i][col_s]);
        const float acc = win0 * w0 + win1 * w1 + win2 * w2 + cur * w3;
        win0 = win1; win1 = win2; win2 = cur;
        const float conv_bf16 = bf16_to_f32(f32_to_bf16(acc));
        val_b = f32_to_bf16(silu_f32(conv_bf16));
        val = bf16_to_f32(val_b);
      }
      if (is_k == 0) {
        sQ[i][col_s] = val_b;
      } else {
        sK[i][col_s] = val_b;
      }
      const float wsq = warp_reduce_sum(val * val);
      if (lane == 0) sm_u.sM[i][dn_swz_f32_64(i, wid)] = wsq;  // wid 0..3 = Q, wid 4..7 = K
    }
  }
  __syncthreads();

  // Compute cumulative chunk decay & finish Q/K L2-norm in-place inside SMEM
  if (tid == 0) {
    float acc = 0.0f;
    for (int32_t i = 0; i < kChunk; ++i) {
      acc += s_cum[i];
      s_cum[i] = acc;
    }
    chunk_decay_out[static_cast<int64_t>(bh) * num_chunks + c] = expf(acc);
  }
  {
    const float q_scale = rsqrtf(static_cast<float>(kDim));
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx8 = tid + iter * 256;
      const int32_t r = idx8 >> 4;
      const int32_t sc8 = idx8 & 15;
      const bool valid = (t0_chunk + r < seq_len);
      const float q_sq = sm_u.sM[r][dn_swz_f32_64(r, 0)] + sm_u.sM[r][dn_swz_f32_64(r, 1)] +
                         sm_u.sM[r][dn_swz_f32_64(r, 2)] + sm_u.sM[r][dn_swz_f32_64(r, 3)];
      const float k_sq = sm_u.sM[r][dn_swz_f32_64(r, 4)] + sm_u.sM[r][dn_swz_f32_64(r, 5)] +
                         sm_u.sM[r][dn_swz_f32_64(r, 6)] + sm_u.sM[r][dn_swz_f32_64(r, 7)];
      const float q_inv = valid ? (rsqrtf(q_sq + 1e-6f) * q_scale) : 0.0f;
      const float k_inv = valid ? rsqrtf(k_sq + 1e-6f) : 0.0f;

      uint4 qv = *reinterpret_cast<uint4*>(&sQ[r][sc8 << 3]);
      uint4 kv = *reinterpret_cast<uint4*>(&sK[r][sc8 << 3]);
      __nv_bfloat162* qb = reinterpret_cast<__nv_bfloat162*>(&qv);
      __nv_bfloat162* kb = reinterpret_cast<__nv_bfloat162*>(&kv);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 fq = __bfloat1622float2(qb[p]);
        float2 fk = __bfloat1622float2(kb[p]);
        qb[p] = __floats2bfloat162_rn(fq.x * q_inv, fq.y * q_inv);
        kb[p] = __floats2bfloat162_rn(fk.x * k_inv, fk.y * k_inv);
      }
      *reinterpret_cast<uint4*>(&sQ[r][sc8 << 3]) = qv;
      *reinterpret_cast<uint4*>(&sK[r][sc8 << 3]) = kv;
    }
  }
  __syncthreads();

  // --- Phase 2: Tensor Core Lower-Tri Q@K^T (-> intra_attn) & K@K^T (-> sm_u.sM) ---
  const int64_t chunk_idx = static_cast<int64_t>(bh) * num_chunks + c;
  __nv_bfloat16* intra_ptr = intra_attn_out + chunk_idx * (kChunk * kChunk);
  {
    const int32_t wm = wid >> 1;  // 0..3 -> 16 rows
    const int32_t wn = wid & 1;   // 0..1 -> 32 cols
    const int32_t r0 = wm * 16 + group_id;
    const int32_t r1 = r0 + 8;

    if (wn == 1 && wm < 2) {
      const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int32_t c0 = wn * 32 + nb * 8 + 2 * t_lane;
        *reinterpret_cast<__nv_bfloat162*>(intra_ptr + r0 * kChunk + c0) = z2;
        *reinterpret_cast<__nv_bfloat162*>(intra_ptr + r1 * kChunk + c0) = z2;
      }
    } else {
      float acc_qk[4][4];
      float acc_kk[4][4];
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        acc_qk[nb][0] = 0.0f; acc_qk[nb][1] = 0.0f; acc_qk[nb][2] = 0.0f; acc_qk[nb][3] = 0.0f;
        acc_kk[nb][0] = 0.0f; acc_kk[nb][1] = 0.0f; acc_kk[nb][2] = 0.0f; acc_kk[nb][3] = 0.0f;
      }

      const int32_t r_a = wm * 16 + (lane & 15);
      const int32_t mat = lane >> 3;
      const int32_t b_row_off = ((mat >> 1) << 3) + (lane & 7);
      const int32_t b_c8_off = mat & 1;

      #pragma unroll
      for (int32_t k0 = 0; k0 < kDim; k0 += 16) {
        const int32_t sc8_a = dn_swz_c8_128(r_a, (k0 >> 3) + (lane >> 4));
        uint32_t fq[4], fka[4];
        dn_ldmatrix_x4(fq,  &sQ[r_a][sc8_a << 3]);
        dn_ldmatrix_x4(fka, &sK[r_a][sc8_a << 3]);

        #pragma unroll
        for (int ng = 0; ng < 2; ++ng) {
          const int32_t r_b = wn * 32 + ng * 16 + b_row_off;
          const int32_t sc8_b = dn_swz_c8_128(r_b, (k0 >> 3) + b_c8_off);
          uint32_t fb_all[4];
          dn_ldmatrix_x4(fb_all, &sK[r_b][sc8_b << 3]);
          uint32_t fb0[2] = {fb_all[0], fb_all[1]};
          uint32_t fb1[2] = {fb_all[2], fb_all[3]};
          dn_mma_m16n8k16_bf16_f32(acc_qk[ng * 2 + 0], fq,  fb0);
          dn_mma_m16n8k16_bf16_f32(acc_kk[ng * 2 + 0], fka, fb0);
          dn_mma_m16n8k16_bf16_f32(acc_qk[ng * 2 + 1], fq,  fb1);
          dn_mma_m16n8k16_bf16_f32(acc_kk[ng * 2 + 1], fka, fb1);
        }
      }

      const float cum_r0 = s_cum[r0];
      const float cum_r1 = s_cum[r1];
      const float beta_r0 = s_beta[r0];
      const float beta_r1 = s_beta[r1];

      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int32_t c0 = wn * 32 + nb * 8 + 2 * t_lane;
        const int32_t c1 = c0 + 1;
        const float cum_c0 = s_cum[c0];
        const float cum_c1 = s_cum[c1];

        auto eval_entry = [](int32_t r, int32_t col, float qk, float kk,
                             float cr, float cc, float br, float& out_intra, float& out_m) {
          if (r < col) {
            out_intra = 0.0f;
            out_m = 0.0f;
          } else if (r == col) {
            out_intra = qk;
            out_m = 1.0f;
          } else {
            const float pw = expf(cr - cc);
            out_intra = qk * pw;
            out_m = kk * br * pw;
          }
        };

        float ia00, ia01, ia10, ia11;
        float m00, m01, m10, m11;
        eval_entry(r0, c0, acc_qk[nb][0], acc_kk[nb][0], cum_r0, cum_c0, beta_r0, ia00, m00);
        eval_entry(r0, c1, acc_qk[nb][1], acc_kk[nb][1], cum_r0, cum_c1, beta_r0, ia01, m01);
        eval_entry(r1, c0, acc_qk[nb][2], acc_kk[nb][2], cum_r1, cum_c0, beta_r1, ia10, m10);
        eval_entry(r1, c1, acc_qk[nb][3], acc_kk[nb][3], cum_r1, cum_c1, beta_r1, ia11, m11);

        *reinterpret_cast<__nv_bfloat162*>(intra_ptr + r0 * kChunk + c0) = __floats2bfloat162_rn(ia00, ia01);
        *reinterpret_cast<__nv_bfloat162*>(intra_ptr + r1 * kChunk + c0) = __floats2bfloat162_rn(ia10, ia11);
        if (r0 > c0) sm_u.sM[r0][dn_swz_f32_64(r0, c0)] = m00;
        if (r0 > c1) sm_u.sM[r0][dn_swz_f32_64(r0, c1)] = m01;
        if (r1 > c0) sm_u.sM[r1][dn_swz_f32_64(r1, c0)] = m10;
        if (r1 > c1) sm_u.sM[r1][dn_swz_f32_64(r1, c1)] = m11;
      }
    }
  }
  __syncthreads();

  // --- Phase 3a: Write Q_dec & K_dec to HBM, scale sK -> K_scaled in-place ---
  const int64_t vec_base = chunk_idx * (kChunk * kDim);
  const float cum_last = s_cum[kChunk - 1];
  uint4* q_dec8 = reinterpret_cast<uint4*>(Q_dec_out + vec_base);
  uint4* k_dec8 = reinterpret_cast<uint4*>(K_dec_out + vec_base);
  #pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    const int32_t idx8 = tid + iter * 256;
    const int32_t r = idx8 >> 4;
    const int32_t c8 = idx8 & 15;
    const int32_t sc8 = dn_swz_c8_128(r, c8);
    const float cr = s_cum[r];
    const float ec = expf(cr);
    const float bk = s_beta[r] * ec;
    const float kd = expf(cum_last - cr);

    const uint4 qv = *reinterpret_cast<const uint4*>(&sQ[r][sc8 << 3]);
    const uint4 kv = *reinterpret_cast<const uint4*>(&sK[r][sc8 << 3]);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
    uint4 qout, kout, ksout;
    __nv_bfloat162* qo = reinterpret_cast<__nv_bfloat162*>(&qout);
    __nv_bfloat162* ko = reinterpret_cast<__nv_bfloat162*>(&kout);
    __nv_bfloat162* kso = reinterpret_cast<__nv_bfloat162*>(&ksout);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 fq = __bfloat1622float2(qb[p]);
      float2 fk = __bfloat1622float2(kb[p]);
      qo[p]  = __floats2bfloat162_rn(fq.x * ec, fq.y * ec);
      ko[p]  = __floats2bfloat162_rn(fk.x * kd, fk.y * kd);
      kso[p] = __floats2bfloat162_rn(fk.x * bk, fk.y * bk);
    }
    q_dec8[idx8] = qout;
    k_dec8[idx8] = kout;
    *reinterpret_cast<uint4*>(&sK[r][sc8 << 3]) = ksout;  // sK now holds K_scaled!
  }
  __syncthreads();  // sQ is now FREE to receive bulk cp.async V!

  // --- Phase 3b: Bulk cp.async V into sQ, OVERLAPPED with 256-thread Block-Recursive FP32 UT Inversion! ---
  {
    const int32_t v_ch0 = 2 * key_total + hv * kDim;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx8 = tid + iter * 256;
      const int32_t r = idx8 >> 4;
      const int32_t c8 = idx8 & 15;
      const int32_t sc8 = dn_swz_c8_128(r, c8);
      const int32_t t = t0_chunk + r;
      const int32_t nbytes = (t < seq_len) ? 16 : 0;
      const int64_t row_off = b_qkv_base + static_cast<int64_t>(min(t, seq_len - 1)) * conv_dim;
      dn_cp_async_cg_16(&sQ[r][sc8 << 3], qkv_in + row_off + v_ch0 + (c8 << 3), nbytes);
    }
    dn_cp_async_commit();
  }

  // Block-Recursive Exact FP32 Unit-Lower-Triangular Inversion (4x16x16 -> 2x32x32 -> 64x64, ONLY 4 CTA syncs!)
  // Step 1: 4 warps (wid 0..3) invert the 4 diagonal 16x16 blocks IN-PLACE in parallel (15 __syncwarp()!)
  if (wid < 4) {
    const int32_t base = wid * 16;
    const int32_t j = lane;  // active lanes 0..15
    for (int32_t i = 1; i < 16; ++i) {
      float neg_acc = 0.0f;
      if (j < i) {
        float acc = sm_u.sM[base + i][dn_swz_f32_64(base + i, base + j)];
        for (int32_t m = j + 1; m < i; ++m) {
          acc += sm_u.sM[base + i][dn_swz_f32_64(base + i, base + m)] *
                 sm_u.sM[base + m][dn_swz_f32_64(base + m, base + j)];
        }
        neg_acc = -acc;
      }
      __syncwarp();
      if (j < i) sm_u.sM[base + i][dn_swz_f32_64(base + i, base + j)] = neg_acc;
      __syncwarp();
    }
  }
  __syncthreads();

  // Step 2: Merge into two 32x32 blocks in parallel across ALL 256 threads (2 elems/thread!)
  //   Substep 2a: T = -D^{-1} @ C,  Substep 2b: B21 = T @ A^{-1}
  {
    float t_val[2];
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int32_t idx = tid + iter * 256;  // 0..511
      const int32_t h = idx >> 8;            // 0..1
      const int32_t r = (idx >> 4) & 15;     // 0..15
      const int32_t col = idx & 15;          // 0..15
      const int32_t bA = h * 32;
      const int32_t bD = bA + 16;
      float acc = sm_u.sM[bD + r][dn_swz_f32_64(bD + r, bA + col)];
      for (int32_t k = 0; k < r; ++k) {
        acc += sm_u.sM[bD + r][dn_swz_f32_64(bD + r, bD + k)] *
               sm_u.sM[bD + k][dn_swz_f32_64(bD + k, bA + col)];
      }
      t_val[iter] = -acc;
    }
    __syncthreads();
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int32_t idx = tid + iter * 256;
      const int32_t h = idx >> 8;
      const int32_t r = (idx >> 4) & 15;
      const int32_t col = idx & 15;
      const int32_t bA = h * 32;
      const int32_t bD = bA + 16;
      sm_u.sM[bD + r][dn_swz_f32_64(bD + r, bA + col)] = t_val[iter];
    }
    __syncthreads();

    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int32_t idx = tid + iter * 256;
      const int32_t h = idx >> 8;
      const int32_t r = (idx >> 4) & 15;
      const int32_t col = idx & 15;
      const int32_t bA = h * 32;
      const int32_t bD = bA + 16;
      float acc = sm_u.sM[bD + r][dn_swz_f32_64(bD + r, bA + col)];
      for (int32_t k = col + 1; k < 16; ++k) {
        acc += sm_u.sM[bD + r][dn_swz_f32_64(bD + r, bA + k)] *
               sm_u.sM[bA + k][dn_swz_f32_64(bA + k, bA + col)];
      }
      t_val[iter] = acc;
    }
    __syncthreads();
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int32_t idx = tid + iter * 256;
      const int32_t h = idx >> 8;
      const int32_t r = (idx >> 4) & 15;
      const int32_t col = idx & 15;
      const int32_t bA = h * 32;
      const int32_t bD = bA + 16;
      sm_u.sM[bD + r][dn_swz_f32_64(bD + r, bA + col)] = t_val[iter];
    }
    __syncthreads();
  }

  // Step 3: Merge the two 32x32 blocks into the full 64x64 inverse across ALL 256 threads (4 elems/thread!)
  {
    float t_val[4];
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx = tid + iter * 256;  // 0..1023
      const int32_t r = idx >> 5;            // 0..31
      const int32_t col = idx & 31;          // 0..31
      float acc = sm_u.sM[32 + r][dn_swz_f32_64(32 + r, col)];
      for (int32_t k = 0; k < r; ++k) {
        acc += sm_u.sM[32 + r][dn_swz_f32_64(32 + r, 32 + k)] *
               sm_u.sM[32 + k][dn_swz_f32_64(32 + k, col)];
      }
      t_val[iter] = -acc;
    }
    __syncthreads();
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx = tid + iter * 256;
      const int32_t r = idx >> 5;
      const int32_t col = idx & 31;
      sm_u.sM[32 + r][dn_swz_f32_64(32 + r, col)] = t_val[iter];
    }
    __syncthreads();

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx = tid + iter * 256;
      const int32_t r = idx >> 5;
      const int32_t col = idx & 31;
      float acc = sm_u.sM[32 + r][dn_swz_f32_64(32 + r, col)];
      for (int32_t k = col + 1; k < 32; ++k) {
        acc += sm_u.sM[32 + r][dn_swz_f32_64(32 + r, k)] *
               sm_u.sM[k][dn_swz_f32_64(k, col)];
      }
      t_val[iter] = acc;
    }
    __syncthreads();
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx = tid + iter * 256;
      const int32_t r = idx >> 5;
      const int32_t col = idx & 31;
      sm_u.sM[32 + r][dn_swz_f32_64(32 + r, col)] = t_val[iter];
    }
  }

  // Wait for V cp.async (already completed behind UT inversion!) + finalize V Conv1D in-SMEM + pack W_inv!
  dn_cp_async_wait<0>();
  __syncthreads();

  // Pack W_inv (non-transposed in sm_u.sM[r][j]!) into registers BEFORE overwriting sm_u.sW
  uint4 w_pack[2];
  #pragma unroll
  for (int iter = 0; iter < 2; ++iter) {
    const int32_t idx8 = tid + iter * 256;
    const int32_t r = idx8 >> 3;
    const int32_t c8 = idx8 & 7;
    const int32_t j0 = c8 << 3;
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&w_pack[iter]);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int32_t ja = j0 + 2 * p;
      const int32_t jb = ja + 1;
      const float va = (r < ja) ? 0.0f : ((r == ja) ? 1.0f : sm_u.sM[r][dn_swz_f32_64(r, ja)]);
      const float vb = (r < jb) ? 0.0f : ((r == jb) ? 1.0f : sm_u.sM[r][dn_swz_f32_64(r, jb)]);
      dst2[p] = __floats2bfloat162_rn(va, vb);
    }
  }

  // In-SMEM V Conv1D (k=4) + SiLU * beta on sQ (threads 0..127, ZERO HBM stalls for 64 tokens!)
  if (tid < 128) {
    const int32_t d = tid;
    const int32_t ch = 2 * key_total + hv * kDim + d;
    const int32_t c8 = d >> 3;
    const int32_t in8 = d & 7;
    const __nv_bfloat16* cw = conv_weight + static_cast<int64_t>(ch) * 4;
    const float vw0 = bf16_to_f32(cw[0]);
    const float vw1 = bf16_to_f32(cw[1]);
    const float vw2 = bf16_to_f32(cw[2]);
    const float vw3 = bf16_to_f32(cw[3]);
    const __nv_bfloat16* st_v = conv_state + (b_st_base + ch) * kStateLen;
    auto read_prev_v = [&](int32_t t_rel) -> float {
      if (t_rel < 0) return bf16_to_f32(st_v[kStateLen + t_rel]);
      if (t_rel >= seq_len) return 0.0f;
      return bf16_to_f32(qkv_in[b_qkv_base + static_cast<int64_t>(t_rel) * conv_dim + ch]);
    };
    float vwin0 = read_prev_v(t0_chunk - 3);
    float vwin1 = read_prev_v(t0_chunk - 2);
    float vwin2 = read_prev_v(t0_chunk - 1);
    #pragma unroll 4
    for (int32_t i = 0; i < kChunk; ++i) {
      const int32_t sc8 = dn_swz_c8_128(i, c8);
      const int32_t col_s = (sc8 << 3) + in8;
      const int32_t t = t0_chunk + i;
      __nv_bfloat16 vb = f32_to_bf16(0.0f);
      if (t < seq_len) {
        const float cur = bf16_to_f32(sQ[i][col_s]);
        const float acc = vwin0 * vw0 + vwin1 * vw1 + vwin2 * vw2 + cur * vw3;
        vwin0 = vwin1; vwin1 = vwin2; vwin2 = cur;
        const float conv_bf16 = bf16_to_f32(f32_to_bf16(acc));
        const float v_silu = bf16_to_f32(f32_to_bf16(silu_f32(conv_bf16)));
        vb = f32_to_bf16(v_silu * s_beta[i]);
      }
      sQ[i][col_s] = vb;
    }
  }
  __syncthreads();

  #pragma unroll
  for (int iter = 0; iter < 2; ++iter) {
    const int32_t idx8 = tid + iter * 256;
    const int32_t r = idx8 >> 3;
    const int32_t c8 = idx8 & 7;
    const int32_t sc8 = dn_swz_c8_64(r, c8);
    *reinterpret_cast<uint4*>(&sm_u.sW[r][sc8 << 3]) = w_pack[iter];
  }
  __syncthreads();

  // --- Phase 4b: Tensor Core k_cumd = W_inv @ sK (K_scaled) & new_values = W_inv @ sQ (V_beta) ---
  __nv_bfloat16* kc_ptr = k_cumd_out + vec_base;
  __nv_bfloat16* nv_ptr = new_values_out + vec_base;
  {
    const int32_t wm = wid >> 2;  // 0..1 -> 2 M-tiles (32 rows)
    const int32_t wn = wid & 3;   // 0..3 -> 32 cols
    const int32_t mat = lane >> 3;
    const int32_t b_row_off = ((mat & 1) << 3) + (lane & 7);
    const int32_t b_c8_off = mat >> 1;

    #pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
      const int32_t mr_g = wm * 2 + mr;
      const int32_t r_a = mr_g * 16 + (lane & 15);
      float acc_kc[4][4];
      float acc_nv[4][4];
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        acc_kc[nb][0] = 0.0f; acc_kc[nb][1] = 0.0f; acc_kc[nb][2] = 0.0f; acc_kc[nb][3] = 0.0f;
        acc_nv[nb][0] = 0.0f; acc_nv[nb][1] = 0.0f; acc_nv[nb][2] = 0.0f; acc_nv[nb][3] = 0.0f;
      }

      // W_inv is lower triangular: skip k0 > mr_g * 16!
      for (int32_t k0 = 0; k0 <= mr_g * 16; k0 += 16) {
        const int32_t sc8_a = dn_swz_c8_64(r_a, (k0 >> 3) + (lane >> 4));
        uint32_t fw[4];
        dn_ldmatrix_x4(fw, &sm_u.sW[r_a][sc8_a << 3]);

        #pragma unroll
        for (int ng = 0; ng < 2; ++ng) {
          const int32_t r_b = k0 + b_row_off;
          const int32_t c8_b = ((wn * 32 + ng * 16) >> 3) + b_c8_off;
          const int32_t sc8_b = dn_swz_c8_128(r_b, c8_b);
          uint32_t fk_b[4], fv_b[4];
          dn_ldmatrix_x4_trans(fk_b, &sK[r_b][sc8_b << 3]);
          dn_ldmatrix_x4_trans(fv_b, &sQ[r_b][sc8_b << 3]);
          uint32_t fk0[2] = {fk_b[0], fk_b[1]};
          uint32_t fk1[2] = {fk_b[2], fk_b[3]};
          uint32_t fv0[2] = {fv_b[0], fv_b[1]};
          uint32_t fv1[2] = {fv_b[2], fv_b[3]};
          dn_mma_m16n8k16_bf16_f32(acc_kc[ng * 2 + 0], fw, fk0);
          dn_mma_m16n8k16_bf16_f32(acc_kc[ng * 2 + 1], fw, fk1);
          dn_mma_m16n8k16_bf16_f32(acc_nv[ng * 2 + 0], fw, fv0);
          dn_mma_m16n8k16_bf16_f32(acc_nv[ng * 2 + 1], fw, fv1);
        }
      }

      const int32_t r0 = mr_g * 16 + group_id;
      const int32_t r1 = r0 + 8;
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int32_t col = wn * 32 + nb * 8 + 2 * t_lane;
        *reinterpret_cast<__nv_bfloat162*>(kc_ptr + r0 * kDim + col) = __floats2bfloat162_rn(acc_kc[nb][0], acc_kc[nb][1]);
        *reinterpret_cast<__nv_bfloat162*>(kc_ptr + r1 * kDim + col) = __floats2bfloat162_rn(acc_kc[nb][2], acc_kc[nb][3]);
        *reinterpret_cast<__nv_bfloat162*>(nv_ptr + r0 * kDim + col) = __floats2bfloat162_rn(acc_nv[nb][0], acc_nv[nb][1]);
        *reinterpret_cast<__nv_bfloat162*>(nv_ptr + r1 * kDim + col) = __floats2bfloat162_rn(acc_nv[nb][2], acc_nv[nb][3]);
      }
    }
  }
}

// ===========================================================================
// Pipelined cp.async + ldmatrix Inter-Chunk Scan with FUSED Stage 4b (intra_attn @ v_new)!
//   Grid: (Dv / 32 = 4, BH = 16) = 64 CTAs; Block: 128 threads (4 warps);
//   Keep the FP32 recurrent state in MMA accumulator order across chunks.
//   - Fuses Op 1 (k_cumd @ S) + Op 2 (Q @ S) with 1x FP32->BF16 state conversion hidden behind cp.async!
//   - Fuses Stage 4b (Vb += intra_attn @ v_new) IN FULL FP32 -> eliminates Stage 4b cuBLAS & v_new HBM round-trip!
//   - Double-buffered cp.async + ldmatrix.x4.trans Op 3 (S = cdec*S + K^T @ sV) with 1 sync/stage!
// ===========================================================================
__global__ void __launch_bounds__(128, 3) deltanet_inter_chunk_scan_bf16_dv32_kernel(
    float* __restrict__ ssm_state,                 // [BH, 128, 128] FP32
    const __nv_bfloat16* __restrict__ Q_buf,       // [BH, NC, 64, 128] BF16
    const __nv_bfloat16* __restrict__ K_buf,       // [BH, NC, 64, 128] BF16
    const __nv_bfloat16* __restrict__ k_cumd_buf,  // [BH, NC, 64, 128] BF16
    const __nv_bfloat16* __restrict__ new_val_in,  // [BH, NC, 64, 128] BF16 (read-only!)
    const __nv_bfloat16* __restrict__ intra_attn,  // [BH, NC, 64, 64]  BF16 (fused Stage 4b!)
    __nv_bfloat16* __restrict__ Vb_out,            // [BH, NC, 64, 128] BF16 (out: Q@S + intra@v_new!)
    const float* __restrict__ chunk_decay,         // [BH, NC] FP32
    int32_t NC) {
  constexpr int32_t kChunk = 64;
  constexpr int32_t kDim = 128;
  const int32_t vd0 = blockIdx.x * 32;
  const int32_t bh = blockIdx.y;
  const int32_t tid = threadIdx.x;
  const int32_t wid = tid >> 5;       // 0..3
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2; // 0..7
  const int32_t t = lane & 3;         // 0..3

  // Shared memory holds only the transient BF16 operands (14 KiB).
  __shared__ __align__(16) __nv_bfloat16 sV[kChunk][32];
  __shared__ __align__(16) union {
    __nv_bfloat16 sM[2][kChunk][32];
    __nv_bfloat16 sIntra[kChunk][kChunk];
  } sm_m;
  __shared__ __align__(16) __nv_bfloat16 sS_bf16[32][32];

  float* s_head = ssm_state + static_cast<int64_t>(bh) * kDim * kDim;

  auto issue_sM_64x32 = [&](int32_t buf, const __nv_bfloat16* mat_base, int32_t kd0) {
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int32_t idx8 = tid + iter * 128;
      const int32_t r = idx8 >> 2;
      const int32_t c8 = idx8 & 3;
      const int32_t sc8 = dn_swz_c8_32(r, c8);
      dn_cp_async_cg_16(&sm_m.sM[buf][r][sc8 << 3], mat_base + r * kDim + kd0 + (c8 << 3), 16);
    }
  };

  const int32_t r0 = wid * 16 + group_id;
  const int32_t r1 = r0 + 8;
  const int32_t r_a = wid * 16 + (lane & 15);
  const int32_t mat = lane >> 3;
  const int32_t b_row_off = ((mat & 1) << 3) + (lane & 7);
  const int32_t b_c8_off = mat >> 1;
  const int32_t wm = wid >> 1;  // 0..1 for Op 3
  const int32_t wn = wid & 1;   // 0..1 for Op 3
  const int32_t kr0 = wm * 16 + group_id;
  const int32_t kr1 = kr0 + 8;
  const int32_t ka_row_off = ((mat >> 1) << 3) + (lane & 7);
  const int32_t ka_c8_off = (wm * 2) + (mat & 1);
  const int32_t vb_c8_off = (wn * 2) + (mat >> 1);

  // Each lane owns two adjacent columns in each of two 8-column
  // subtiles and two rows per m16n8 fragment. Load the state once in
  // that order so the recurrence doesn't round-trip through FP32 SMEM.
  float state[4][2][4];
  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int col = vd0 + wn * 16 + nb * 8 + 2 * t;
      const float2 lo = *reinterpret_cast<const float2*>(s_head + (ks * 32 + kr0) * kDim + col);
      const float2 hi = *reinterpret_cast<const float2*>(s_head + (ks * 32 + kr1) * kDim + col);
      state[ks][nb][0] = lo.x;
      state[ks][nb][1] = lo.y;
      state[ks][nb][2] = hi.x;
      state[ks][nb][3] = hi.y;
    }
  }

  for (int32_t c = 0; c < NC; ++c) {
    const int64_t chunk_idx = static_cast<int64_t>(bh) * NC + c;
    const int64_t chunk_vec_off = chunk_idx * (kChunk * kDim);
    const __nv_bfloat16* kc_ptr = k_cumd_buf + chunk_vec_off;
    const __nv_bfloat16* q_ptr = Q_buf + chunk_vec_off;
    const __nv_bfloat16* k_ptr = K_buf + chunk_vec_off;
    const __nv_bfloat16* nv_ptr = new_val_in + chunk_vec_off;
    const __nv_bfloat16* ia_ptr = intra_attn + chunk_idx * (kChunk * kChunk);
    __nv_bfloat16* vb_ptr = Vb_out + chunk_vec_off;

    // --- Fused Op 1 (k_cumd @ sS) + Op 2 (Q @ sS) ---
    float acc_kc[4][4];
    float acc_q[4][4];
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      acc_kc[nb][0] = 0.0f; acc_kc[nb][1] = 0.0f; acc_kc[nb][2] = 0.0f; acc_kc[nb][3] = 0.0f;
      acc_q[nb][0]  = 0.0f; acc_q[nb][1]  = 0.0f; acc_q[nb][2]  = 0.0f; acc_q[nb][3]  = 0.0f;
    }

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int32_t kd0 = ks * 32;
      issue_sM_64x32(0, kc_ptr, kd0);
      issue_sM_64x32(1, q_ptr, kd0);
      dn_cp_async_commit();

      // Stage the current 32-row BF16 slice while Q and K arrive.
      #pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int col = (dn_swz_c8_32(kr0, wn * 2 + nb) << 3) + 2 * t;
        // kr1 == kr0 + 8 has the same column swizzle.
        *reinterpret_cast<__nv_bfloat162*>(&sS_bf16[kr0][col]) =
            __floats2bfloat162_rn(state[ks][nb][0], state[ks][nb][1]);
        *reinterpret_cast<__nv_bfloat162*>(&sS_bf16[kr1][col]) =
            __floats2bfloat162_rn(state[ks][nb][2], state[ks][nb][3]);
      }

      dn_cp_async_wait<0>();
      __syncthreads();

      #pragma unroll
      for (int32_t kk = 0; kk < 32; kk += 16) {
        const int32_t sc8_a = dn_swz_c8_32(r_a, (kk >> 3) + (lane >> 4));
        uint32_t fa_kc[4], fa_q[4];
        dn_ldmatrix_x4(fa_kc, &sm_m.sM[0][r_a][sc8_a << 3]);
        dn_ldmatrix_x4(fa_q,  &sm_m.sM[1][r_a][sc8_a << 3]);

        #pragma unroll
        for (int ng = 0; ng < 2; ++ng) {
          const int32_t r_b = kk + b_row_off;
          const int32_t sc8_b = dn_swz_c8_32(r_b, ng * 2 + b_c8_off);
          uint32_t fb[4];
          dn_ldmatrix_x4_trans(fb, &sS_bf16[r_b][sc8_b << 3]);
          uint32_t fb0[2] = {fb[0], fb[1]};
          uint32_t fb1[2] = {fb[2], fb[3]};
          dn_mma_m16n8k16_bf16_f32(acc_kc[ng * 2 + 0], fa_kc, fb0);
          dn_mma_m16n8k16_bf16_f32(acc_q[ng * 2 + 0],  fa_q,  fb0);
          dn_mma_m16n8k16_bf16_f32(acc_kc[ng * 2 + 1], fa_kc, fb1);
          dn_mma_m16n8k16_bf16_f32(acc_q[ng * 2 + 1],  fa_q,  fb1);
        }
      }
      __syncthreads();
    }

    // --- Form sV = new_values - acc_kc (100% SMEM-only, ZERO HBM write!) + Load intra_attn[64, 64] ---
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx8 = tid + iter * 128;
      const int32_t r = idx8 >> 3;
      const int32_t c8 = idx8 & 7;
      const int32_t sc8 = dn_swz_c8_64(r, c8);
      dn_cp_async_cg_16(&sm_m.sIntra[r][sc8 << 3], ia_ptr + r * kChunk + (c8 << 3), 16);
    }
    dn_cp_async_commit();

    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int32_t c0 = nb * 8 + 2 * t;
      const float2 prev0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nv_ptr + r0 * kDim + vd0 + c0));
      const float2 prev1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nv_ptr + r1 * kDim + vd0 + c0));
      const __nv_bfloat162 nv0 = __floats2bfloat162_rn(prev0.x - acc_kc[nb][0], prev0.y - acc_kc[nb][1]);
      const __nv_bfloat162 nv1 = __floats2bfloat162_rn(prev1.x - acc_kc[nb][2], prev1.y - acc_kc[nb][3]);
      *reinterpret_cast<__nv_bfloat162*>(&sV[r0][(dn_swz_c8_32(r0, nb) << 3) + 2 * t]) = nv0;
      *reinterpret_cast<__nv_bfloat162*>(&sV[r1][(dn_swz_c8_32(r1, nb) << 3) + 2 * t]) = nv1;
    }

    dn_cp_async_wait<0>();
    __syncthreads();

    // --- Fused Stage 4b: acc_q += intra_attn[64, 64] @ sV[64, 32] (IN FULL FP32!) ---
    for (int32_t tk = 0; tk <= wid * 16; tk += 16) {
      const int32_t sc8_a = dn_swz_c8_64(r_a, (tk >> 3) + (lane >> 4));
      uint32_t fa[4];
      dn_ldmatrix_x4(fa, &sm_m.sIntra[r_a][sc8_a << 3]);

      #pragma unroll
      for (int ng = 0; ng < 2; ++ng) {
        const int32_t r_b = tk + b_row_off;
        const int32_t sc8_b = dn_swz_c8_32(r_b, ng * 2 + b_c8_off);
        uint32_t fb[4];
        dn_ldmatrix_x4_trans(fb, &sV[r_b][sc8_b << 3]);
        uint32_t fb0[2] = {fb[0], fb[1]};
        uint32_t fb1[2] = {fb[2], fb[3]};
        dn_mma_m16n8k16_bf16_f32(acc_q[ng * 2 + 0], fa, fb0);
        dn_mma_m16n8k16_bf16_f32(acc_q[ng * 2 + 1], fa, fb1);
      }
    }

    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int32_t c0 = nb * 8 + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(vb_ptr + r0 * kDim + vd0 + c0) = __floats2bfloat162_rn(acc_q[nb][0], acc_q[nb][1]);
      *reinterpret_cast<__nv_bfloat162*>(vb_ptr + r1 * kDim + vd0 + c0) = __floats2bfloat162_rn(acc_q[nb][2], acc_q[nb][3]);
    }
    __syncthreads();  // sm_m.sIntra now free to serve as double-buffered sm_m.sM[0..1] for Op 3!

    // --- Pipelined Double-Buffered Op 3: sS = cdec * sS + K^T[128, 64] @ sV[64, 32] ---
    const float cdec = chunk_decay[chunk_idx];
    issue_sM_64x32(0, k_ptr, 0);
    dn_cp_async_commit();

    #pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t cur = ks & 1;
      const int32_t nxt = cur ^ 1;

      dn_cp_async_wait<0>();
      __syncthreads();

      if (ks + 1 < 4) {
        issue_sM_64x32(nxt, k_ptr, (ks + 1) * 32);
        dn_cp_async_commit();
      }

      auto& s_acc = state[ks];
      #pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_acc[nb][j] *= cdec;
      }

      #pragma unroll
      for (int32_t tk = 0; tk < kChunk; tk += 16) {
        const int32_t r_ka = tk + ka_row_off;
        const int32_t sc8_ka = dn_swz_c8_32(r_ka, ka_c8_off);
        const int32_t r_vb = tk + b_row_off;
        const int32_t sc8_vb = dn_swz_c8_32(r_vb, vb_c8_off);
        uint32_t fa[4], fb[4];
        dn_ldmatrix_x4_trans(fa, &sm_m.sM[cur][r_ka][sc8_ka << 3]);
        dn_ldmatrix_x4_trans(fb, &sV[r_vb][sc8_vb << 3]);
        uint32_t fb0[2] = {fb[0], fb[1]};
        uint32_t fb1[2] = {fb[2], fb[3]};
        dn_mma_m16n8k16_bf16_f32(s_acc[0], fa, fb0);
        dn_mma_m16n8k16_bf16_f32(s_acc[1], fa, fb1);
      }
    }
    __syncthreads();  // All warps have finished reading the previous operands.
  }

  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int col = vd0 + wn * 16 + nb * 8 + 2 * t;
      *reinterpret_cast<float2*>(s_head + (ks * 32 + kr0) * kDim + col) =
          make_float2(state[ks][nb][0], state[ks][nb][1]);
      *reinterpret_cast<float2*>(s_head + (ks * 32 + kr1) * kDim + col) =
          make_float2(state[ks][nb][2], state[ks][nb][3]);
    }
  }
}

// ===========================================================================
// Sub-Opt 4C: 51-TFLOPS FP16-TC Mega-Fused Prep + 2-Hv GQA Sharing + TC-Schur UT Invert
//   - When kPairHv=true (Qwen4 GQA 2:1, Hk=8/Hv=16): 1 CTA handles BOTH sibling V-heads (hv0, hv1)
//     sharing the same K-head hk -> cuts Q/K global reads, Q/K Conv1D+SiLU+L2Norm, and Q@K^T + K@K^T
//     MMAs strictly in HALF (2x less work!), while keeping unit-norm FP16 sK untouched across both!
//   - Upgrades 64x64 Block-Recursive UT Inversion: exact FP32 4x16x16 diagonal inversions followed by
//     FP16->FP32 Tensor Core (mma.m16n8k16.f32.f16.f16.f32) 2x32x32 + 64x64 Schur complements (only
//     6 TC MMAs total, directly producing swizzled FP16 sW — zero scalar 32x32 loops, zero repack!).
//   - Keeps 2x-parallel 256-thread V Conv1D + uint2 conv_weight loads + dynamic overflow-proof v_scale!
//   - Stores private workspace tensors in FP16 (0 extra VRAM / workspace bytes!).
//   Grid: (NC, kPairHv ? BH/2 : BH), Block: 256 threads (8 warps), SMEM: 50,464 B -> 2 CTAs/SM!
// ===========================================================================
template <bool kPairHv>
__global__ void __launch_bounds__(256, 2) deltanet_fused_prep_ut_tc_f16_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,       // [B, cur_len, conv_dim]
    const __nv_bfloat16* __restrict__ conv_weight,  // [conv_dim, 4]
    const __nv_bfloat16* __restrict__ conv_state,   // [B, conv_dim, 3] (read-only!)
    const __nv_bfloat16* __restrict__ a_proj,       // [B, cur_len, Hv]
    const __nv_bfloat16* __restrict__ b_proj,       // [B, cur_len, Hv]
    const void* __restrict__ a_log,
    DType a_log_dtype,
    const void* __restrict__ dt_bias,
    DType dt_bias_dtype,
    __half* __restrict__ Q_dec_out,                 // [BH, NC, 64, 128] FP16
    __half* __restrict__ K_dec_out,                 // [BH, NC, 64, 128] FP16
    __half* __restrict__ k_cumd_out,                // [BH, NC, 64, 128] FP16
    __half* __restrict__ new_values_out,            // [BH, NC, 64, 128] FP16
    __half* __restrict__ intra_attn_out,            // [BH, NC, 64, 64]  FP16
    float* __restrict__ chunk_decay_out,            // [BH, NC]          FP32
    int32_t seq_len,
    int32_t num_chunks,
    int32_t num_k_heads,
    int32_t num_v_heads) {
  constexpr int32_t kChunk = 64;
  constexpr int32_t kDim = 128;
  constexpr int32_t kStateLen = 3;
  constexpr int32_t kNumSub = kPairHv ? 2 : 1;

  const int32_t c = blockIdx.x;
  const int32_t bh0 = kPairHv ? (blockIdx.y * 2) : blockIdx.y;
  const int32_t b = bh0 / num_v_heads;
  const int32_t hv0 = bh0 % num_v_heads;
  const int32_t hk = hv0 / (num_v_heads / num_k_heads);

  const int32_t tid = threadIdx.x;     // 0..255
  const int32_t wid = tid >> 5;        // 0..7
  const int32_t lane = tid & 31;       // 0..31
  const int32_t group_id = lane >> 2;  // 0..7
  const int32_t t_lane = lane & 3;     // 0..3

  const int32_t key_total = num_k_heads * kDim;
  const int32_t conv_dim = 2 * key_total + num_v_heads * kDim;
  const int64_t b_qkv_base = static_cast<int64_t>(b) * seq_len * conv_dim;
  const int64_t b_st_base = static_cast<int64_t>(b) * conv_dim;
  const int32_t t0_chunk = c * kChunk;
  const float q_scale = rsqrtf(static_cast<float>(kDim));

  struct SharedLayout {
    __half sQ[kChunk][kDim];
    __half sK[kChunk][kDim];
    union {
      float sM[kChunk][kChunk];
      struct {
        __half sW[kChunk][kChunk];
        __half sTmp[kChunk][kChunk];
      } w2;
    } sm_u;
    float s_cum[kChunk];
    float s_beta[kChunk];
  };
  extern __shared__ __align__(16) uint8_t smem_raw[];
  SharedLayout& sm = *reinterpret_cast<SharedLayout*>(smem_raw);
  auto& sQ = sm.sQ;
  auto& sK = sm.sK;
  auto& sm_u = sm.sm_u;
  auto& s_cum = sm.s_cum;
  auto& s_beta = sm.s_beta;

  __nv_bfloat16 (*sQ_bf)[kDim] = reinterpret_cast<__nv_bfloat16 (*)[kDim]>(sQ);
  __nv_bfloat16 (*sK_bf)[kDim] = reinterpret_cast<__nv_bfloat16 (*)[kDim]>(sK);

  // --- Phase 1a: Bulk cp.async.cg load ALL 64 rows of raw BF16 Q & K (ONCE for hv0 & hv1!) ---
  {
    const int32_t q_ch0 = hk * kDim;
    const int32_t k_ch0 = key_total + hk * kDim;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx8 = tid + iter * 256;
      const int32_t r = idx8 >> 4;
      const int32_t c8 = idx8 & 15;
      const int32_t sc8 = dn_swz_c8_128(r, c8);
      const int32_t t = t0_chunk + r;
      const int32_t nbytes = (t < seq_len) ? 16 : 0;
      const int64_t row_off = b_qkv_base + static_cast<int64_t>(min(t, seq_len - 1)) * conv_dim;
      dn_cp_async_cg_16(&sQ_bf[r][sc8 << 3], qkv_in + row_off + q_ch0 + (c8 << 3), nbytes);
      dn_cp_async_cg_16(&sK_bf[r][sc8 << 3], qkv_in + row_off + k_ch0 + (c8 << 3), nbytes);
    }
    dn_cp_async_commit();
  }

  // Load decay for hv0 into s_cum, and (if kPairHv) decay for hv1 into s_beta temporarily (49,664 B SMEM!)
  if (tid < kNumSub * kChunk) {
    const int32_t sub = tid >> 6;
    const int32_t row = tid & 63;
    const int32_t hv = hv0 + sub;
    const int32_t t = t0_chunk + row;
    float g_val = 0.0f;
    if (t < seq_len) {
      const float neg_exp_a = -expf(load_scale_f32(a_log, hv, a_log_dtype));
      const float dt_b = load_scale_f32(dt_bias, hv, dt_bias_dtype);
      const int64_t ab_off = (static_cast<int64_t>(b) * seq_len + t) * num_v_heads + hv;
      const float av = bf16_to_f32(a_proj[ab_off]);
      g_val = neg_exp_a * softplus_f32(av + dt_b);
    }
    if (sub == 0) s_cum[row] = g_val;
    else s_beta[row] = g_val;
  }

  const int32_t is_k = tid >> 7;
  const int32_t d_qk = tid & 127;
  const int32_t ch_qk = is_k * key_total + hk * kDim + d_qk;
  const uint2 cw_qk_u2 = *reinterpret_cast<const uint2*>(conv_weight + static_cast<int64_t>(ch_qk) * 4);
  const __nv_bfloat162* cw_qk2 = reinterpret_cast<const __nv_bfloat162*>(&cw_qk_u2);
  const float2 w01 = __bfloat1622float2(cw_qk2[0]);
  const float2 w23 = __bfloat1622float2(cw_qk2[1]);
  const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;

  const __nv_bfloat16* st_qk = conv_state + (b_st_base + ch_qk) * kStateLen;
  auto read_prev_qk = [&](int32_t t_rel) -> float {
    if (t_rel < 0) return bf16_to_f32(st_qk[kStateLen + t_rel]);
    if (t_rel >= seq_len) return 0.0f;
    return bf16_to_f32(qkv_in[b_qkv_base + static_cast<int64_t>(t_rel) * conv_dim + ch_qk]);
  };
  float win0 = read_prev_qk(t0_chunk - 3);
  float win1 = read_prev_qk(t0_chunk - 2);
  float win2 = read_prev_qk(t0_chunk - 1);

  dn_cp_async_wait<0>();
  __syncthreads();

  // --- Phase 1b: In-SMEM Conv1D (k=4) + SiLU for Q & K (ONCE for hv0 & hv1!) ---
  {
    const int32_t c8 = d_qk >> 3;
    const int32_t in8 = d_qk & 7;
    #pragma unroll 4
    for (int32_t i = 0; i < kChunk; ++i) {
      const int32_t sc8 = dn_swz_c8_128(i, c8);
      const int32_t col_s = (sc8 << 3) + in8;
      const int32_t t = t0_chunk + i;
      float val = 0.0f;
      __nv_bfloat16 val_b = f32_to_bf16(0.0f);
      if (t < seq_len) {
        const float cur = bf16_to_f32(is_k == 0 ? sQ_bf[i][col_s] : sK_bf[i][col_s]);
        const float acc = win0 * w0 + win1 * w1 + win2 * w2 + cur * w3;
        win0 = win1; win1 = win2; win2 = cur;
        const float conv_bf16 = bf16_to_f32(f32_to_bf16(acc));
        val_b = f32_to_bf16(silu_f32(conv_bf16));
        val = bf16_to_f32(val_b);
      }
      if (is_k == 0) sQ_bf[i][col_s] = val_b;
      else sK_bf[i][col_s] = val_b;
      const float wsq = warp_reduce_sum(val * val);
      if (lane == 0) sm_u.sM[i][dn_swz_f32_64(i, wid)] = wsq;
    }
  }
  __syncthreads();

  // Cumulative chunk decay for sub=0 (in s_cum) & sub=1 (in s_beta temporarily) + L2-norm Q/K!
  if (tid < kNumSub) {
    float* dst_c = (tid == 0) ? s_cum : s_beta;
    float acc = 0.0f;
    for (int32_t i = 0; i < kChunk; ++i) {
      acc += dst_c[i];
      dst_c[i] = acc;
    }
    chunk_decay_out[static_cast<int64_t>(bh0 + tid) * num_chunks + c] = expf(acc);
  }
  {
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx8 = tid + iter * 256;
      const int32_t r = idx8 >> 4;
      const int32_t sc8 = idx8 & 15;
      const bool valid = (t0_chunk + r < seq_len);
      const float q_sq = sm_u.sM[r][dn_swz_f32_64(r, 0)] + sm_u.sM[r][dn_swz_f32_64(r, 1)] +
                         sm_u.sM[r][dn_swz_f32_64(r, 2)] + sm_u.sM[r][dn_swz_f32_64(r, 3)];
      const float k_sq = sm_u.sM[r][dn_swz_f32_64(r, 4)] + sm_u.sM[r][dn_swz_f32_64(r, 5)] +
                         sm_u.sM[r][dn_swz_f32_64(r, 6)] + sm_u.sM[r][dn_swz_f32_64(r, 7)];
      const float q_inv = valid ? rsqrtf(q_sq + 1e-6f) : 0.0f;
      const float k_inv = valid ? rsqrtf(k_sq + 1e-6f) : 0.0f;

      const uint4 qv = *reinterpret_cast<const uint4*>(&sQ_bf[r][sc8 << 3]);
      const uint4 kv = *reinterpret_cast<const uint4*>(&sK_bf[r][sc8 << 3]);
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
      const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
      uint4 qh_out, kh_out;
      __half2* qh2 = reinterpret_cast<__half2*>(&qh_out);
      __half2* kh2 = reinterpret_cast<__half2*>(&kh_out);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 fq = __bfloat1622float2(qb[p]);
        const float2 fk = __bfloat1622float2(kb[p]);
        qh2[p] = __floats2half2_rn(fq.x * q_inv, fq.y * q_inv);
        kh2[p] = __floats2half2_rn(fk.x * k_inv, fk.y * k_inv);
      }
      *reinterpret_cast<uint4*>(&sQ[r][sc8 << 3]) = qh_out;
      *reinterpret_cast<uint4*>(&sK[r][sc8 << 3]) = kh_out;
    }
  }
  __syncthreads();

  // --- Phase 2: 51-TFLOPS FP16-TC Lower-Tri Q@K^T & K@K^T (ONCE for BOTH hv0 & hv1!) ---
  const int32_t wm2 = wid >> 1;
  const int32_t wn2 = wid & 1;
  const int32_t r0_p2 = wm2 * 16 + group_id;
  const int32_t r1_p2 = r0_p2 + 8;
  uint32_t acc_qk[4][2];
  uint32_t acc_kk[4][2];
  if (!(wn2 == 1 && wm2 < 2)) {
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      acc_qk[nb][0] = 0u; acc_qk[nb][1] = 0u;
      acc_kk[nb][0] = 0u; acc_kk[nb][1] = 0u;
    }
    const int32_t r_a = wm2 * 16 + (lane & 15);
    const int32_t mat = lane >> 3;
    const int32_t b_row_off = ((mat >> 1) << 3) + (lane & 7);
    const int32_t b_c8_off = mat & 1;

    #pragma unroll
    for (int32_t k0 = 0; k0 < kDim; k0 += 16) {
      const int32_t sc8_a = dn_swz_c8_128(r_a, (k0 >> 3) + (lane >> 4));
      uint32_t fq[4], fka[4];
      dn_ldmatrix_x4(fq,  &sQ[r_a][sc8_a << 3]);
      dn_ldmatrix_x4(fka, &sK[r_a][sc8_a << 3]);

      #pragma unroll
      for (int ng = 0; ng < 2; ++ng) {
        const int32_t r_b = wn2 * 32 + ng * 16 + b_row_off;
        const int32_t sc8_b = dn_swz_c8_128(r_b, (k0 >> 3) + b_c8_off);
        uint32_t fb_all[4];
        dn_ldmatrix_x4(fb_all, &sK[r_b][sc8_b << 3]);
        uint32_t fb0[2] = {fb_all[0], fb_all[1]};
        uint32_t fb1[2] = {fb_all[2], fb_all[3]};
        dn_mma_m16n8k16_f16_f16(acc_qk[ng * 2 + 0], fq,  fb0);
        dn_mma_m16n8k16_f16_f16(acc_kk[ng * 2 + 0], fka, fb0);
        dn_mma_m16n8k16_f16_f16(acc_qk[ng * 2 + 1], fq,  fb1);
        dn_mma_m16n8k16_f16_f16(acc_kk[ng * 2 + 1], fka, fb1);
      }
    }
  }

  // --- Phase 2b: Write Q_dec & K_dec (FP16, 16B coalesced!) for ALL sub-heads BEFORE overwriting sQ! ---
  // sK stays UNTOUCHED unit-norm FP16 across all sub-heads!
  {
    const float cum_last0 = s_cum[kChunk - 1];
    const float cum_last1 = kPairHv ? s_beta[kChunk - 1] : 0.0f;
    const int64_t vec_base0 = (static_cast<int64_t>(bh0) * num_chunks + c) * (kChunk * kDim);
    const int64_t vec_base1 = (static_cast<int64_t>(bh0 + 1) * num_chunks + c) * (kChunk * kDim);
    uint4* q_dec8_0 = reinterpret_cast<uint4*>(Q_dec_out + vec_base0);
    uint4* k_dec8_0 = reinterpret_cast<uint4*>(K_dec_out + vec_base0);
    uint4* q_dec8_1 = kPairHv ? reinterpret_cast<uint4*>(Q_dec_out + vec_base1) : nullptr;
    uint4* k_dec8_1 = kPairHv ? reinterpret_cast<uint4*>(K_dec_out + vec_base1) : nullptr;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx8 = tid + iter * 256;
      const int32_t r = idx8 >> 4;
      const int32_t c8 = idx8 & 15;
      const int32_t sc8 = dn_swz_c8_128(r, c8);
      const uint4 qv = *reinterpret_cast<const uint4*>(&sQ[r][sc8 << 3]);
      const uint4 kv = *reinterpret_cast<const uint4*>(&sK[r][sc8 << 3]);
      const __half2* qh = reinterpret_cast<const __half2*>(&qv);
      const __half2* kh = reinterpret_cast<const __half2*>(&kv);

      const float cr0 = s_cum[r];
      const float q_ec0 = expf(cr0) * q_scale;
      const float kd0 = expf(cum_last0 - cr0);
      uint4 qout0, kout0;
      __half2* qo0 = reinterpret_cast<__half2*>(&qout0);
      __half2* ko0 = reinterpret_cast<__half2*>(&kout0);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 fq = __half22float2(qh[p]);
        const float2 fk = __half22float2(kh[p]);
        qo0[p] = __floats2half2_rn(fq.x * q_ec0, fq.y * q_ec0);
        ko0[p] = __floats2half2_rn(fk.x * kd0, fk.y * kd0);
      }
      q_dec8_0[idx8] = qout0;
      k_dec8_0[idx8] = kout0;

      if constexpr (kPairHv) {
        const float cr1 = s_beta[r];
        const float q_ec1 = expf(cr1) * q_scale;
        const float kd1 = expf(cum_last1 - cr1);
        uint4 qout1, kout1;
        __half2* qo1 = reinterpret_cast<__half2*>(&qout1);
        __half2* ko1 = reinterpret_cast<__half2*>(&kout1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 fq = __half22float2(qh[p]);
          const float2 fk = __half22float2(kh[p]);
          qo1[p] = __floats2half2_rn(fq.x * q_ec1, fq.y * q_ec1);
          ko1[p] = __floats2half2_rn(fk.x * kd1, fk.y * kd1);
        }
        q_dec8_1[idx8] = qout1;
        k_dec8_1[idx8] = kout1;
      }
    }
  }
  // Save hv1 cumulative decay in lane registers across sub=0 (0 SMEM bytes!)
  float saved_cum1 = 0.0f;
  if constexpr (kPairHv) {
    if (tid < kChunk) saved_cum1 = s_beta[tid];
  }
  __syncthreads();  // sQ is now FREE for raw BF16 V; sm_u.sM is FREE for sub=0!

  // --- Phase 3+4: Per-V-head UT Invert (TC-Schur!) + 2x-Parallel V Conv1D + W@K_sc + W@V_beta ---
  #pragma unroll 1
  for (int sub = 0; sub < kNumSub; ++sub) {
    const int32_t hv = hv0 + sub;
    const int32_t bh = bh0 + sub;
    const int64_t chunk_idx = static_cast<int64_t>(bh) * num_chunks + c;
    const int64_t vec_base = chunk_idx * (kChunk * kDim);
    __half* intra_ptr = intra_attn_out + chunk_idx * (kChunk * kChunk);

    // Load s_beta for this sub (and restore s_cum for sub==1 from saved_cum1 register!)
    if (tid < kChunk) {
      if (kPairHv && sub == 1) s_cum[tid] = saved_cum1;
      const int32_t t = t0_chunk + tid;
      if (t < seq_len) {
        const int64_t ab_off = (static_cast<int64_t>(b) * seq_len + t) * num_v_heads + hv;
        s_beta[tid] = sigmoid_f32(bf16_to_f32(b_proj[ab_off]));
      } else {
        s_beta[tid] = 0.0f;
      }
    }

    // 3a. Issue bulk cp.async of raw BF16 V[hv] into sQ_bf!
    {
      const int32_t v_ch0 = 2 * key_total + hv * kDim;
      #pragma unroll
      for (int iter = 0; iter < 4; ++iter) {
        const int32_t idx8 = tid + iter * 256;
        const int32_t r = idx8 >> 4;
        const int32_t c8 = idx8 & 15;
        const int32_t sc8 = dn_swz_c8_128(r, c8);
        const int32_t t = t0_chunk + r;
        const int32_t nbytes = (t < seq_len) ? 16 : 0;
        const int64_t row_off = b_qkv_base + static_cast<int64_t>(min(t, seq_len - 1)) * conv_dim;
        dn_cp_async_cg_16(&sQ_bf[r][sc8 << 3], qkv_in + row_off + v_ch0 + (c8 << 3), nbytes);
      }
      dn_cp_async_commit();
    }
    __syncthreads();  // s_cum & s_beta ready for this sub!

    // Materialize intra_attn (HBM) & strictly-lower M (sm_u.sM FP32) from register acc_qk/acc_kk!
    if (wn2 == 1 && wm2 < 2) {
      const __half2 z2 = __floats2half2_rn(0.0f, 0.0f);
      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int32_t c0 = wn2 * 32 + nb * 8 + 2 * t_lane;
        *reinterpret_cast<__half2*>(intra_ptr + r0_p2 * kChunk + c0) = z2;
        *reinterpret_cast<__half2*>(intra_ptr + r1_p2 * kChunk + c0) = z2;
      }
    } else {
      const float cum_r0 = s_cum[r0_p2];
      const float cum_r1 = s_cum[r1_p2];
      const float beta_r0 = s_beta[r0_p2];
      const float beta_r1 = s_beta[r1_p2];

      #pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int32_t c0 = wn2 * 32 + nb * 8 + 2 * t_lane;
        const int32_t c1 = c0 + 1;
        const float cum_c0 = s_cum[c0];
        const float cum_c1 = s_cum[c1];

        const float2 qk_r0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_qk[nb][0]));
        const float2 qk_r1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_qk[nb][1]));
        const float2 kk_r0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_kk[nb][0]));
        const float2 kk_r1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_kk[nb][1]));

        auto eval_entry = [&](int32_t r, int32_t col, float qk, float kk,
                              float cr, float cc, float br, float& out_intra, float& out_m) {
          if (r < col) {
            out_intra = 0.0f;
            out_m = 0.0f;
          } else if (r == col) {
            out_intra = qk * q_scale;
            out_m = 1.0f;
          } else {
            const float pw = expf(cr - cc);
            out_intra = qk * q_scale * pw;
            out_m = kk * br * pw;
          }
        };

        float ia00, ia01, ia10, ia11;
        float m00, m01, m10, m11;
        eval_entry(r0_p2, c0, qk_r0.x, kk_r0.x, cum_r0, cum_c0, beta_r0, ia00, m00);
        eval_entry(r0_p2, c1, qk_r0.y, kk_r0.y, cum_r0, cum_c1, beta_r0, ia01, m01);
        eval_entry(r1_p2, c0, qk_r1.x, kk_r1.x, cum_r1, cum_c0, beta_r1, ia10, m10);
        eval_entry(r1_p2, c1, qk_r1.y, kk_r1.y, cum_r1, cum_c1, beta_r1, ia11, m11);

        *reinterpret_cast<__half2*>(intra_ptr + r0_p2 * kChunk + c0) = __floats2half2_rn(ia00, ia01);
        *reinterpret_cast<__half2*>(intra_ptr + r1_p2 * kChunk + c0) = __floats2half2_rn(ia10, ia11);
        if (r0_p2 > c0) sm_u.sM[r0_p2][dn_swz_f32_64(r0_p2, c0)] = m00;
        if (r0_p2 > c1) sm_u.sM[r0_p2][dn_swz_f32_64(r0_p2, c1)] = m01;
        if (r1_p2 > c0) sm_u.sM[r1_p2][dn_swz_f32_64(r1_p2, c0)] = m10;
        if (r1_p2 > c1) sm_u.sM[r1_p2][dn_swz_f32_64(r1_p2, c1)] = m11;
      }
    }
    __syncthreads();

    // 3b. Hybrid Exact-FP32 (4x16x16) + FP16->FP32 Tensor Core Schur (2x32x32 & 64x64) UT Inversion!
    //     Step 1: 4x16x16 diagonal inversions in exact FP32; overwrite s_cum[tid] with bk = beta * exp(cum)!
    if (wid < 4) {
      const int32_t base = wid * 16;
      const int32_t j = lane;
      for (int32_t i = 1; i < 16; ++i) {
        float neg_acc = 0.0f;
        if (j < i) {
          float acc = sm_u.sM[base + i][dn_swz_f32_64(base + i, base + j)];
          for (int32_t m = j + 1; m < i; ++m) {
            acc += sm_u.sM[base + i][dn_swz_f32_64(base + i, base + m)] *
                   sm_u.sM[base + m][dn_swz_f32_64(base + m, base + j)];
          }
          neg_acc = -acc;
        }
        __syncwarp();
        if (j < i) sm_u.sM[base + i][dn_swz_f32_64(base + i, base + j)] = neg_acc;
        __syncwarp();
      }
    }
    if (tid < kChunk) {
      s_cum[tid] = s_beta[tid] * expf(s_cum[tid]);
    }
    __syncthreads();

    //     Step 2: Pack sm_u.sM (FP32) -> sm_u.w2.sW (swizzled FP16, explicit 1.0 diag & 0.0 upper!)
    {
      uint4 w_pack[2];
      #pragma unroll
      for (int iter = 0; iter < 2; ++iter) {
        const int32_t idx8 = tid + iter * 256;
        const int32_t r = idx8 >> 3;
        const int32_t c8 = idx8 & 7;
        const int32_t j0 = c8 << 3;
        __half2* dst2 = reinterpret_cast<__half2*>(&w_pack[iter]);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int32_t ja = j0 + 2 * p;
          const int32_t jb = ja + 1;
          const float va = (r < ja) ? 0.0f : ((r == ja) ? 1.0f : sm_u.sM[r][dn_swz_f32_64(r, ja)]);
          const float vb = (r < jb) ? 0.0f : ((r == jb) ? 1.0f : sm_u.sM[r][dn_swz_f32_64(r, jb)]);
          dst2[p] = __floats2half2_rn(va, vb);
        }
      }
      __syncthreads();
      #pragma unroll
      for (int iter = 0; iter < 2; ++iter) {
        const int32_t idx8 = tid + iter * 256;
        const int32_t r = idx8 >> 3;
        const int32_t c8 = idx8 & 7;
        *reinterpret_cast<uint4*>(&sm_u.w2.sW[r][dn_swz_c8_64(r, c8) << 3]) = w_pack[iter];
      }
    }
    __syncthreads();

    //     Step 3: 2x 32x32 Schur Complement on FP16->FP32 Tensor Cores (4 warps x 1 MMA per pass!)
    if (wid < 4) {
      const int32_t h = wid >> 1;      // 0 or 1
      const int32_t nb = wid & 1;      // 0 or 1 (8 cols each)
      const int32_t bA = h * 32;
      const int32_t bD = bA + 16;
      const int32_t r_a = bD + (lane & 15);
      const int32_t c8_a = (bD >> 3) + (lane >> 4);
      const int32_t r_b = bD + (lane & 15);
      const int32_t c8_b = (bA >> 3) + nb;
      uint32_t fa[4], fb[2];
      dn_ldmatrix_x4(fa, &sm_u.w2.sW[r_a][dn_swz_c8_64(r_a, c8_a) << 3]);
      dn_ldmatrix_x2_trans(fb, &sm_u.w2.sW[r_b][dn_swz_c8_64(r_b, c8_b) << 3]);
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      dn_mma_m16n8k16_f16_f32(acc, fa, fb);
      const int32_t r0 = bD + group_id;
      const int32_t r1 = r0 + 8;
      *reinterpret_cast<__half2*>(&sm_u.w2.sTmp[r0][(dn_swz_c8_64(r0, c8_b) << 3) + 2 * t_lane]) =
          __floats2half2_rn(-acc[0], -acc[1]);
      *reinterpret_cast<__half2*>(&sm_u.w2.sTmp[r1][(dn_swz_c8_64(r1, c8_b) << 3) + 2 * t_lane]) =
          __floats2half2_rn(-acc[2], -acc[3]);
    }
    __syncthreads();

    if (wid < 4) {
      const int32_t h = wid >> 1;
      const int32_t nb = wid & 1;
      const int32_t bA = h * 32;
      const int32_t bD = bA + 16;
      const int32_t r_a = bD + (lane & 15);
      const int32_t c8_a = (bA >> 3) + (lane >> 4);
      const int32_t r_b = bA + (lane & 15);
      const int32_t c8_b = (bA >> 3) + nb;
      uint32_t fa[4], fb[2];
      dn_ldmatrix_x4(fa, &sm_u.w2.sTmp[r_a][dn_swz_c8_64(r_a, c8_a) << 3]);
      dn_ldmatrix_x2_trans(fb, &sm_u.w2.sW[r_b][dn_swz_c8_64(r_b, c8_b) << 3]);
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      dn_mma_m16n8k16_f16_f32(acc, fa, fb);
      const int32_t r0 = bD + group_id;
      const int32_t r1 = r0 + 8;
      *reinterpret_cast<__half2*>(&sm_u.w2.sW[r0][(dn_swz_c8_64(r0, c8_b) << 3) + 2 * t_lane]) =
          __floats2half2_rn(acc[0], acc[1]);
      *reinterpret_cast<__half2*>(&sm_u.w2.sW[r1][(dn_swz_c8_64(r1, c8_b) << 3) + 2 * t_lane]) =
          __floats2half2_rn(acc[2], acc[3]);
    }
    __syncthreads();

    //     Step 4: 64x64 Schur Complement on FP16->FP32 Tensor Cores (ALL 8 warps x 2 MMAs per pass!)
    {
      const int32_t swm = wid >> 2;  // 0 or 1 -> rows 32 + swm*16
      const int32_t swn = wid & 3;   // 0..3   -> cols swn*8
      const int32_t r_a = 32 + swm * 16 + (lane & 15);
      const int32_t r0 = 32 + swm * 16 + group_id;
      const int32_t r1 = r0 + 8;

      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll
      for (int32_t k0 = 0; k0 < 32; k0 += 16) {
        const int32_t c8_a = ((32 + k0) >> 3) + (lane >> 4);
        const int32_t r_b = 32 + k0 + (lane & 15);
        uint32_t fa[4], fb[2];
        dn_ldmatrix_x4(fa, &sm_u.w2.sW[r_a][dn_swz_c8_64(r_a, c8_a) << 3]);
        dn_ldmatrix_x2_trans(fb, &sm_u.w2.sW[r_b][dn_swz_c8_64(r_b, swn) << 3]);
        dn_mma_m16n8k16_f16_f32(acc, fa, fb);
      }
      *reinterpret_cast<__half2*>(&sm_u.w2.sTmp[r0][(dn_swz_c8_64(r0, swn) << 3) + 2 * t_lane]) =
          __floats2half2_rn(-acc[0], -acc[1]);
      *reinterpret_cast<__half2*>(&sm_u.w2.sTmp[r1][(dn_swz_c8_64(r1, swn) << 3) + 2 * t_lane]) =
          __floats2half2_rn(-acc[2], -acc[3]);
      __syncthreads();

      acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
      #pragma unroll
      for (int32_t k0 = 0; k0 < 32; k0 += 16) {
        const int32_t c8_a = (k0 >> 3) + (lane >> 4);
        const int32_t r_b = k0 + (lane & 15);
        uint32_t fa[4], fb[2];
        dn_ldmatrix_x4(fa, &sm_u.w2.sTmp[r_a][dn_swz_c8_64(r_a, c8_a) << 3]);
        dn_ldmatrix_x2_trans(fb, &sm_u.w2.sW[r_b][dn_swz_c8_64(r_b, swn) << 3]);
        dn_mma_m16n8k16_f16_f32(acc, fa, fb);
      }
      *reinterpret_cast<__half2*>(&sm_u.w2.sW[r0][(dn_swz_c8_64(r0, swn) << 3) + 2 * t_lane]) =
          __floats2half2_rn(acc[0], acc[1]);
      *reinterpret_cast<__half2*>(&sm_u.w2.sW[r1][(dn_swz_c8_64(r1, swn) << 3) + 2 * t_lane]) =
          __floats2half2_rn(acc[2], acc[3]);
    }

    // 4a. Wait for V cp.async + preload 3-tap overlap for v_half==1 + build W_bk in sTmp + 2x-parallel V Conv1D!
    dn_cp_async_wait<0>();
    __syncthreads();

    const int32_t v_half = tid >> 7;  // 0 or 1
    const int32_t d_v = tid & 127;
    const int32_t ch_v = 2 * key_total + hv * kDim + d_v;
    const int32_t c8_v = d_v >> 3;
    const int32_t in8_v = d_v & 7;
    const uint2 cw_v_u2 = *reinterpret_cast<const uint2*>(conv_weight + static_cast<int64_t>(ch_v) * 4);
    const __nv_bfloat162* cw_v2 = reinterpret_cast<const __nv_bfloat162*>(&cw_v_u2);
    const float2 vw01 = __bfloat1622float2(cw_v2[0]);
    const float2 vw23 = __bfloat1622float2(cw_v2[1]);
    const float vw0 = vw01.x, vw1 = vw01.y, vw2 = vw23.x, vw3 = vw23.y;

    float vwin0, vwin1, vwin2;
    if (v_half == 0) {
      const __nv_bfloat16* st_v = conv_state + (b_st_base + ch_v) * kStateLen;
      auto read_prev_v = [&](int32_t t_rel) -> float {
        if (t_rel < 0) return bf16_to_f32(st_v[kStateLen + t_rel]);
        if (t_rel >= seq_len) return 0.0f;
        return bf16_to_f32(qkv_in[b_qkv_base + static_cast<int64_t>(t_rel) * conv_dim + ch_v]);
      };
      vwin0 = read_prev_v(t0_chunk - 3);
      vwin1 = read_prev_v(t0_chunk - 2);
      vwin2 = read_prev_v(t0_chunk - 1);
    } else {
      vwin0 = bf16_to_f32(sQ_bf[29][(dn_swz_c8_128(29, c8_v) << 3) + in8_v]);
      vwin1 = bf16_to_f32(sQ_bf[30][(dn_swz_c8_128(30, c8_v) << 3) + in8_v]);
      vwin2 = bf16_to_f32(sQ_bf[31][(dn_swz_c8_128(31, c8_v) << 3) + in8_v]);
    }
    __syncthreads();  // sQ_bf[29..31] preloaded AND sW reads safe!

    // Form W_bk[r][c] = sW[r][c] * s_cum[c] directly into sTmp (s_cum holds bk = beta*exp(cum)!)
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int32_t idx8 = tid + iter * 256;
      const int32_t r = idx8 >> 3;
      const int32_t c8 = idx8 & 7;
      const int32_t sc8 = dn_swz_c8_64(r, c8);
      const int32_t j0 = c8 << 3;
      uint4 wv = *reinterpret_cast<const uint4*>(&sm_u.w2.sW[r][sc8 << 3]);
      __half2* wh2 = reinterpret_cast<__half2*>(&wv);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 fw = __half22float2(wh2[p]);
        wh2[p] = __floats2half2_rn(fw.x * s_cum[j0 + 2 * p], fw.y * s_cum[j0 + 2 * p + 1]);
      }
      *reinterpret_cast<uint4*>(&sm_u.w2.sTmp[r][sc8 << 3]) = wv;
    }

    float local_vmax = 0.0f;
    const int32_t i_start = v_half * 32;
    #pragma unroll 4
    for (int32_t di = 0; di < 32; ++di) {
      const int32_t i = i_start + di;
      const int32_t sc8 = dn_swz_c8_128(i, c8_v);
      const int32_t col_s = (sc8 << 3) + in8_v;
      const int32_t t = t0_chunk + i;
      float vb_f = 0.0f;
      if (t < seq_len) {
        const float cur = bf16_to_f32(sQ_bf[i][col_s]);
        const float acc = vwin0 * vw0 + vwin1 * vw1 + vwin2 * vw2 + cur * vw3;
        vwin0 = vwin1; vwin1 = vwin2; vwin2 = cur;
        const float conv_bf16 = bf16_to_f32(f32_to_bf16(acc));
        const float v_silu = bf16_to_f32(f32_to_bf16(silu_f32(conv_bf16)));
        vb_f = v_silu * s_beta[i];
        local_vmax = fmaxf(local_vmax, fabsf(vb_f));
      }
      sQ[i][col_s] = __float2half_rn(fminf(fmaxf(vb_f, -65504.0f), 65504.0f));
    }
    const float w_vmax = warp_reduce_max(local_vmax);
    __syncthreads();  // All s_cum & s_beta reads complete; s_cum[0..7] now free for warp vmax!
    if (lane == 0) s_cum[wid] = w_vmax;
    __syncthreads();

    // Dynamic overflow-proof v_scale (0 extra work on normal chunks where chunk_vmax <= 128!)
    const float chunk_vmax = fmaxf(fmaxf(fmaxf(s_cum[0], s_cum[1]), fmaxf(s_cum[2], s_cum[3])),
                                   fmaxf(fmaxf(s_cum[4], s_cum[5]), fmaxf(s_cum[6], s_cum[7])));
    float v_sc = 1.0f;
    if (__builtin_expect(chunk_vmax > 128.0f, 0)) {
      v_sc = chunk_vmax * (1.0f / 128.0f);
      const __half2 inv_v2 = __float2half2_rn(128.0f / chunk_vmax);
      #pragma unroll
      for (int iter = 0; iter < 4; ++iter) {
        const int32_t idx8 = tid + iter * 256;
        const int32_t r = idx8 >> 4;
        const int32_t sc8 = idx8 & 15;
        uint4 vv = *reinterpret_cast<uint4*>(&sQ[r][sc8 << 3]);
        __half2* vh2 = reinterpret_cast<__half2*>(&vv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) vh2[p] = __hmul2(vh2[p], inv_v2);
        *reinterpret_cast<uint4*>(&sQ[r][sc8 << 3]) = vv;
      }
      __syncthreads();
    }

    // --- Phase 4b: 51-TFLOPS FP16-TC k_cumd = W_bk @ sK & new_values = v_sc * (W_inv @ sQ) ---
    __half* kc_ptr = k_cumd_out + vec_base;
    __half* nv_ptr = new_values_out + vec_base;
    {
      const int32_t wm = wid >> 2;
      const int32_t wn = wid & 3;
      const int32_t mat = lane >> 3;
      const int32_t b_row_off = ((mat & 1) << 3) + (lane & 7);
      const int32_t b_c8_off = mat >> 1;

      #pragma unroll 1
      for (int mr = 0; mr < 2; ++mr) {
        const int32_t mr_g = wm * 2 + mr;
        const int32_t r_a = mr_g * 16 + (lane & 15);
        uint32_t acc_kc[4][2];
        uint32_t acc_nv[4][2];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          acc_kc[nb][0] = 0u; acc_kc[nb][1] = 0u;
          acc_nv[nb][0] = 0u; acc_nv[nb][1] = 0u;
        }

        for (int32_t k0 = 0; k0 <= mr_g * 16; k0 += 16) {
          const int32_t sc8_a = dn_swz_c8_64(r_a, (k0 >> 3) + (lane >> 4));
          uint32_t fw[4], fw_bk[4];
          dn_ldmatrix_x4(fw,    &sm_u.w2.sW[r_a][sc8_a << 3]);
          dn_ldmatrix_x4(fw_bk, &sm_u.w2.sTmp[r_a][sc8_a << 3]);

          #pragma unroll
          for (int ng = 0; ng < 2; ++ng) {
            const int32_t r_b = k0 + b_row_off;
            const int32_t c8_b = ((wn * 32 + ng * 16) >> 3) + b_c8_off;
            const int32_t sc8_b = dn_swz_c8_128(r_b, c8_b);
            uint32_t fk_b[4], fv_b[4];
            dn_ldmatrix_x4_trans(fk_b, &sK[r_b][sc8_b << 3]);
            dn_ldmatrix_x4_trans(fv_b, &sQ[r_b][sc8_b << 3]);
            uint32_t fk0[2] = {fk_b[0], fk_b[1]};
            uint32_t fk1[2] = {fk_b[2], fk_b[3]};
            uint32_t fv0[2] = {fv_b[0], fv_b[1]};
            uint32_t fv1[2] = {fv_b[2], fv_b[3]};
            dn_mma_m16n8k16_f16_f16(acc_kc[ng * 2 + 0], fw_bk, fk0);
            dn_mma_m16n8k16_f16_f16(acc_kc[ng * 2 + 1], fw_bk, fk1);
            dn_mma_m16n8k16_f16_f16(acc_nv[ng * 2 + 0], fw,    fv0);
            dn_mma_m16n8k16_f16_f16(acc_nv[ng * 2 + 1], fw,    fv1);
          }
        }

        const int32_t r0 = mr_g * 16 + group_id;
        const int32_t r1 = r0 + 8;
        if (__builtin_expect(v_sc == 1.0f, 1)) {
          #pragma unroll
          for (int nb = 0; nb < 4; ++nb) {
            const int32_t col = wn * 32 + nb * 8 + 2 * t_lane;
            *reinterpret_cast<uint32_t*>(kc_ptr + r0 * kDim + col) = acc_kc[nb][0];
            *reinterpret_cast<uint32_t*>(kc_ptr + r1 * kDim + col) = acc_kc[nb][1];
            *reinterpret_cast<uint32_t*>(nv_ptr + r0 * kDim + col) = acc_nv[nb][0];
            *reinterpret_cast<uint32_t*>(nv_ptr + r1 * kDim + col) = acc_nv[nb][1];
          }
        } else {
          #pragma unroll
          for (int nb = 0; nb < 4; ++nb) {
            const int32_t col = wn * 32 + nb * 8 + 2 * t_lane;
            *reinterpret_cast<uint32_t*>(kc_ptr + r0 * kDim + col) = acc_kc[nb][0];
            *reinterpret_cast<uint32_t*>(kc_ptr + r1 * kDim + col) = acc_kc[nb][1];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_nv[nb][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_nv[nb][1]));
            *reinterpret_cast<__half2*>(nv_ptr + r0 * kDim + col) = __floats2half2_rn(
                fminf(fmaxf(f0.x * v_sc, -65504.0f), 65504.0f),
                fminf(fmaxf(f0.y * v_sc, -65504.0f), 65504.0f));
            *reinterpret_cast<__half2*>(nv_ptr + r1 * kDim + col) = __floats2half2_rn(
                fminf(fmaxf(f1.x * v_sc, -65504.0f), 65504.0f),
                fminf(fmaxf(f1.y * v_sc, -65504.0f), 65504.0f));
          }
        }
      }
    }
    if (sub + 1 < kNumSub) __syncthreads();
  }
}

// ===========================================================================
// Sub-Opt 4C: Zero-Bubble Double-Buffered 51-TFLOPS FP16-TC Inter-Chunk Scan
//   - Recurrent state `float state[4][2][4]` stays in 100% FULL FP32 registers across all chunks
//     (ZERO 256K recurrence drift!).
//   - 24 KiB SMEM (4 CTAs/SM in 100 KiB carveout) double-buffers Op 1+2 (sM[0..3] + sS_f16[0..1]),
//     overlaps intra_attn behind ks=3, overlaps K_0 behind Stage 4b, and overlaps chunk c+1 behind Op 3 ks=3!
//   - Cuts Op 1+2 CTA barriers in HALF (4 vs 8) and cuts MMA accumulator regs in HALF (-16 regs/thread)!
//   - kOp3Fp16Acc=true  (AIT_DN_FAST_SCAN=1): 51-TFLOPS FP16 delta dS -> FP32 state = cdec*state + dS.
//   - kOp3Fp16Acc=false (AIT_DN_FAST_SCAN=2): FP16->FP32 MMA directly into FP32 state.
// ===========================================================================
template <bool kOp3Fp16Acc>
__global__ void __launch_bounds__(128, 3) deltanet_inter_chunk_scan_f16_dv32_kernel(
    float* __restrict__ ssm_state,                 // [BH, 128, 128] FP32
    const __half* __restrict__ Q_buf,              // [BH, NC, 64, 128] FP16
    const __half* __restrict__ K_buf,              // [BH, NC, 64, 128] FP16
    const __half* __restrict__ k_cumd_buf,         // [BH, NC, 64, 128] FP16
    const __half* __restrict__ new_val_in,         // [BH, NC, 64, 128] FP16
    const __half* __restrict__ intra_attn,         // [BH, NC, 64, 64]  FP16
    __half* __restrict__ Vb_out,                   // [BH, NC, 64, 128] FP16
    const float* __restrict__ chunk_decay,         // [BH, NC] FP32
    int32_t NC) {
  if (NC <= 0) return;
  constexpr int32_t kChunk = 64;
  constexpr int32_t kDim = 128;
  const int32_t vd0 = blockIdx.x * 32;
  const int32_t bh = blockIdx.y;
  const int32_t tid = threadIdx.x;
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  // 24 KiB SMEM -> fits 4 CTAs/SM in 100 KiB SMEM carveout!
  __shared__ __align__(16) __half sV[kChunk][32];
  __shared__ __align__(16) union {
    __half sM[4][kChunk][32];
    __half sIntra[2][kChunk][kChunk];
  } sm_m;
  __shared__ __align__(16) __half sS_f16[2][32][32];

  float* s_head = ssm_state + static_cast<int64_t>(bh) * kDim * kDim;

  auto issue_sM_64x32 = [&](int32_t slot, const __half* mat_base, int32_t kd0) {
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int32_t idx8 = tid + iter * 128;
      const int32_t r = idx8 >> 2;
      const int32_t c8 = idx8 & 3;
      const int32_t sc8 = dn_swz_c8_32(r, c8);
      dn_cp_async_cg_16(&sm_m.sM[slot][r][sc8 << 3], mat_base + r * kDim + kd0 + (c8 << 3), 16);
    }
  };

  auto issue_sIntra = [&](int32_t half_slot, const __half* ia_ptr) {
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t idx8 = tid + iter * 128;
      const int32_t r = idx8 >> 3;
      const int32_t c8 = idx8 & 7;
      const int32_t sc8 = dn_swz_c8_64(r, c8);
      dn_cp_async_cg_16(&sm_m.sIntra[half_slot][r][sc8 << 3], ia_ptr + r * kChunk + (c8 << 3), 16);
    }
  };

  const int32_t r0 = wid * 16 + group_id;
  const int32_t r1 = r0 + 8;
  const int32_t r_a = wid * 16 + (lane & 15);
  const int32_t mat = lane >> 3;
  const int32_t b_row_off = ((mat & 1) << 3) + (lane & 7);
  const int32_t b_c8_off = mat >> 1;
  const int32_t wm = wid >> 1;
  const int32_t wn = wid & 1;
  const int32_t kr0 = wm * 16 + group_id;
  const int32_t kr1 = kr0 + 8;
  const int32_t ka_row_off = ((mat >> 1) << 3) + (lane & 7);
  const int32_t ka_c8_off = (wm * 2) + (mat & 1);
  const int32_t vb_c8_off = (wn * 2) + (mat >> 1);

  float state[4][2][4];
  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int col = vd0 + wn * 16 + nb * 8 + 2 * t;
      const float2 lo = *reinterpret_cast<const float2*>(s_head + (ks * 32 + kr0) * kDim + col);
      const float2 hi = *reinterpret_cast<const float2*>(s_head + (ks * 32 + kr1) * kDim + col);
      state[ks][nb][0] = lo.x;
      state[ks][nb][1] = lo.y;
      state[ks][nb][2] = hi.x;
      state[ks][nb][3] = hi.y;
    }
  }

  auto stage_sS = [&](int32_t sbuf, int32_t ks) {
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int col = (dn_swz_c8_32(kr0, wn * 2 + nb) << 3) + 2 * t;
      *reinterpret_cast<__half2*>(&sS_f16[sbuf][kr0][col]) =
          __floats2half2_rn(state[ks][nb][0], state[ks][nb][1]);
      *reinterpret_cast<__half2*>(&sS_f16[sbuf][kr1][col]) =
          __floats2half2_rn(state[ks][nb][2], state[ks][nb][3]);
    }
  };

  // Prefetch chunk 0 (ks=0) kc + Q and stage state[0] before loop!
  {
    const int64_t chunk0_off = (static_cast<int64_t>(bh) * NC) * (kChunk * kDim);
    issue_sM_64x32(0, k_cumd_buf + chunk0_off, 0);
    issue_sM_64x32(1, Q_buf + chunk0_off, 0);
    dn_cp_async_commit();
    stage_sS(0, 0);
  }

  for (int32_t c = 0; c < NC; ++c) {
    const int64_t chunk_idx = static_cast<int64_t>(bh) * NC + c;
    const int64_t chunk_vec_off = chunk_idx * (kChunk * kDim);
    const __half* kc_ptr = k_cumd_buf + chunk_vec_off;
    const __half* q_ptr = Q_buf + chunk_vec_off;
    const __half* k_ptr = K_buf + chunk_vec_off;
    const __half* nv_ptr = new_val_in + chunk_vec_off;
    const __half* ia_ptr = intra_attn + chunk_idx * (kChunk * kChunk);
    __half* vb_ptr = Vb_out + chunk_vec_off;

    // --- Double-Buffered 51-TFLOPS Fused Op 1 (k_cumd @ sS) + Op 2 (Q @ sS) ---
    uint32_t acc_kc[4][2];
    uint32_t acc_q[4][2];
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      acc_kc[nb][0] = 0u; acc_kc[nb][1] = 0u;
      acc_q[nb][0]  = 0u; acc_q[nb][1]  = 0u;
    }

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int32_t cur_b = ks & 1;
      const int32_t nxt_b = cur_b ^ 1;

      dn_cp_async_wait<0>();
      __syncthreads();

      if (ks + 1 < 4) {
        issue_sM_64x32(nxt_b * 2 + 0, kc_ptr, (ks + 1) * 32);
        issue_sM_64x32(nxt_b * 2 + 1, q_ptr,  (ks + 1) * 32);
        dn_cp_async_commit();
        stage_sS(nxt_b, ks + 1);
      } else {
        // Overlap intra_attn fetch into sIntra[0] (= sM[0..1], free after ks=2!) behind ks=3 MMAs!
        issue_sIntra(0, ia_ptr);
        dn_cp_async_commit();
      }

      #pragma unroll
      for (int32_t kk = 0; kk < 32; kk += 16) {
        const int32_t sc8_a = dn_swz_c8_32(r_a, (kk >> 3) + (lane >> 4));
        uint32_t fa_kc[4], fa_q[4];
        dn_ldmatrix_x4(fa_kc, &sm_m.sM[cur_b * 2 + 0][r_a][sc8_a << 3]);
        dn_ldmatrix_x4(fa_q,  &sm_m.sM[cur_b * 2 + 1][r_a][sc8_a << 3]);

        #pragma unroll
        for (int ng = 0; ng < 2; ++ng) {
          const int32_t r_b = kk + b_row_off;
          const int32_t sc8_b = dn_swz_c8_32(r_b, ng * 2 + b_c8_off);
          uint32_t fb[4];
          dn_ldmatrix_x4_trans(fb, &sS_f16[cur_b][r_b][sc8_b << 3]);
          uint32_t fb0[2] = {fb[0], fb[1]};
          uint32_t fb1[2] = {fb[2], fb[3]};
          dn_mma_m16n8k16_f16_f16(acc_kc[ng * 2 + 0], fa_kc, fb0);
          dn_mma_m16n8k16_f16_f16(acc_q[ng * 2 + 0],  fa_q,  fb0);
          dn_mma_m16n8k16_f16_f16(acc_kc[ng * 2 + 1], fa_kc, fb1);
          dn_mma_m16n8k16_f16_f16(acc_q[ng * 2 + 1],  fa_q,  fb1);
        }
      }
    }

    // --- Form sV = new_values - acc_kc (overlaps behind intra_attn cp.async!) ---
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int32_t c0 = nb * 8 + 2 * t;
      const float2 prev0 = __half22float2(*reinterpret_cast<const __half2*>(nv_ptr + r0 * kDim + vd0 + c0));
      const float2 prev1 = __half22float2(*reinterpret_cast<const __half2*>(nv_ptr + r1 * kDim + vd0 + c0));
      const float2 sub0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_kc[nb][0]));
      const float2 sub1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_kc[nb][1]));
      *reinterpret_cast<__half2*>(&sV[r0][(dn_swz_c8_32(r0, nb) << 3) + 2 * t]) =
          __floats2half2_rn(prev0.x - sub0.x, prev0.y - sub0.y);
      *reinterpret_cast<__half2*>(&sV[r1][(dn_swz_c8_32(r1, nb) << 3) + 2 * t]) =
          __floats2half2_rn(prev1.x - sub1.x, prev1.y - sub1.y);
    }

    dn_cp_async_wait<0>();
    __syncthreads();

    // Prefetch Op 3 K (ks=0) into sM[2] overlapped behind Stage 4b MMAs!
    issue_sM_64x32(2, k_ptr, 0);
    dn_cp_async_commit();

    // --- 51-TFLOPS Fused Stage 4b: acc_q += intra_attn[64, 64] @ sV[64, 32] ---
    for (int32_t tk = 0; tk <= wid * 16; tk += 16) {
      const int32_t sc8_a = dn_swz_c8_64(r_a, (tk >> 3) + (lane >> 4));
      uint32_t fa[4];
      dn_ldmatrix_x4(fa, &sm_m.sIntra[0][r_a][sc8_a << 3]);

      #pragma unroll
      for (int ng = 0; ng < 2; ++ng) {
        const int32_t r_b = tk + b_row_off;
        const int32_t sc8_b = dn_swz_c8_32(r_b, ng * 2 + b_c8_off);
        uint32_t fb[4];
        dn_ldmatrix_x4_trans(fb, &sV[r_b][sc8_b << 3]);
        uint32_t fb0[2] = {fb[0], fb[1]};
        uint32_t fb1[2] = {fb[2], fb[3]};
        dn_mma_m16n8k16_f16_f16(acc_q[ng * 2 + 0], fa, fb0);
        dn_mma_m16n8k16_f16_f16(acc_q[ng * 2 + 1], fa, fb1);
      }
    }

    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int32_t c0 = nb * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(vb_ptr + r0 * kDim + vd0 + c0) = acc_q[nb][0];
      *reinterpret_cast<uint32_t*>(vb_ptr + r1 * kDim + vd0 + c0) = acc_q[nb][1];
    }

    // --- Pipelined Double-Buffered Op 3: state = cdec * state + K^T[128, 64] @ sV[64, 32] ---
    const float cdec = chunk_decay[chunk_idx];
    #pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t cur_slot = 2 + (ks & 1);
      const int32_t nxt_slot = 2 + ((ks & 1) ^ 1);

      dn_cp_async_wait<0>();
      __syncthreads();

      if (ks + 1 < 4) {
        issue_sM_64x32(nxt_slot, k_ptr, (ks + 1) * 32);
        dn_cp_async_commit();
      } else if (c + 1 < NC) {
        // Overlap next chunk's kc_0 & q_0 into sM[0..1] (free after Op 3 ks=0 barrier!) behind ks=3!
        const int64_t nxt_off = (chunk_idx + 1) * (kChunk * kDim);
        issue_sM_64x32(0, k_cumd_buf + nxt_off, 0);
        issue_sM_64x32(1, Q_buf + nxt_off, 0);
        dn_cp_async_commit();
      }

      auto& s_acc = state[ks];
      if constexpr (kOp3Fp16Acc) {
        uint32_t ds[2][2] = {{0u, 0u}, {0u, 0u}};
        #pragma unroll
        for (int32_t tk = 0; tk < kChunk; tk += 16) {
          const int32_t r_ka = tk + ka_row_off;
          const int32_t sc8_ka = dn_swz_c8_32(r_ka, ka_c8_off);
          const int32_t r_vb = tk + b_row_off;
          const int32_t sc8_vb = dn_swz_c8_32(r_vb, vb_c8_off);
          uint32_t fa[4], fb[4];
          dn_ldmatrix_x4_trans(fa, &sm_m.sM[cur_slot][r_ka][sc8_ka << 3]);
          dn_ldmatrix_x4_trans(fb, &sV[r_vb][sc8_vb << 3]);
          uint32_t fb0[2] = {fb[0], fb[1]};
          uint32_t fb1[2] = {fb[2], fb[3]};
          dn_mma_m16n8k16_f16_f16(ds[0], fa, fb0);
          dn_mma_m16n8k16_f16_f16(ds[1], fa, fb1);
        }
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          const float2 dlo = __half22float2(*reinterpret_cast<const __half2*>(&ds[nb][0]));
          const float2 dhi = __half22float2(*reinterpret_cast<const __half2*>(&ds[nb][1]));
          s_acc[nb][0] = s_acc[nb][0] * cdec + dlo.x;
          s_acc[nb][1] = s_acc[nb][1] * cdec + dlo.y;
          s_acc[nb][2] = s_acc[nb][2] * cdec + dhi.x;
          s_acc[nb][3] = s_acc[nb][3] * cdec + dhi.y;
        }
      } else {
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) s_acc[nb][j] *= cdec;
        }
        #pragma unroll
        for (int32_t tk = 0; tk < kChunk; tk += 16) {
          const int32_t r_ka = tk + ka_row_off;
          const int32_t sc8_ka = dn_swz_c8_32(r_ka, ka_c8_off);
          const int32_t r_vb = tk + b_row_off;
          const int32_t sc8_vb = dn_swz_c8_32(r_vb, vb_c8_off);
          uint32_t fa[4], fb[4];
          dn_ldmatrix_x4_trans(fa, &sm_m.sM[cur_slot][r_ka][sc8_ka << 3]);
          dn_ldmatrix_x4_trans(fb, &sV[r_vb][sc8_vb << 3]);
          uint32_t fb0[2] = {fb[0], fb[1]};
          uint32_t fb1[2] = {fb[2], fb[3]};
          dn_mma_m16n8k16_f16_f32(s_acc[0], fa, fb0);
          dn_mma_m16n8k16_f16_f32(s_acc[1], fa, fb1);
        }
      }
    }

    if (c + 1 < NC) {
      stage_sS(0, 0);
    }
  }

  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int col = vd0 + wn * 16 + nb * 8 + 2 * t;
      *reinterpret_cast<float2*>(s_head + (ks * 32 + kr0) * kDim + col) =
          make_float2(state[ks][nb][0], state[ks][nb][1]);
      *reinterpret_cast<float2*>(s_head + (ks * 32 + kr1) * kDim + col) =
          make_float2(state[ks][nb][2], state[ks][nb][3]);
    }
  }
}

// Stage C: Transpose core_out [B, Hv, NC, C, Dv] BF16/FP16 -> [B, L, Hv, Dv] BF16
//          Fused with DeltaNet Standard-w Sigmoid-Gated RMSNorm!
template <bool kWeightFp32, bool kCoreFp16 = false>
__global__ void deltanet_chunk_out_rmsnorm_gated_kernel(
    const void* __restrict__ core_out_ptr,           // [B * Hv, NC * C, Dv] BF16 or FP16
    const __nv_bfloat16* __restrict__ z_proj,        // [B, L, Hv * Dv]
    const void* __restrict__ norm_weight,            // [Dv]
    __nv_bfloat16* __restrict__ out_bf16,            // [B, L, Hv, Dv]
    float eps,
    int32_t batch_size,
    int32_t seq_len,
    int32_t padded_len,
    int32_t num_v_heads,
    int32_t val_dim) {
  // 1 warp per (b, t, hv) row
  const int64_t row = (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  const int64_t total_rows = static_cast<int64_t>(batch_size) * seq_len * num_v_heads;
  if (row >= total_rows) return;
  const int lane = threadIdx.x & 31;

  const int32_t hv = static_cast<int32_t>(row % num_v_heads);
  const int64_t bt = row / num_v_heads;
  const int32_t t = static_cast<int32_t>(bt % seq_len);
  const int32_t b = static_cast<int32_t>(bt / seq_len);

  const int64_t bh = static_cast<int64_t>(b) * num_v_heads + hv;
  const uint16_t* src = reinterpret_cast<const uint16_t*>(core_out_ptr) + (bh * padded_len + t) * val_dim;
  const __nv_bfloat16* zr = z_proj + row * val_dim;
  __nv_bfloat16* dst = out_bf16 + row * val_dim;

  // Coalesced uint2 load (4 elems per lane x 32 lanes = 128 dims) -> 1 read!
  const int32_t d4 = lane << 2;
  const uint2 sv = *reinterpret_cast<const uint2*>(src + d4);
  float2 f0, f1;
  if constexpr (kCoreFp16) {
    const __half2* sh2 = reinterpret_cast<const __half2*>(&sv);
    f0 = __half22float2(sh2[0]);
    f1 = __half22float2(sh2[1]);
  } else {
    const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    f0 = __bfloat1622float2(sb2[0]);
    f1 = __bfloat1622float2(sb2[1]);
  }
  float sum_sq = warp_reduce_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(val_dim) + eps);

  const uint2 zv = *reinterpret_cast<const uint2*>(zr + d4);
  const __nv_bfloat162* zb2 = reinterpret_cast<const __nv_bfloat162*>(&zv);
  const float2 gz0 = __bfloat1622float2(zb2[0]);
  const float2 gz1 = __bfloat1622float2(zb2[1]);

  float w[4];
  if constexpr (kWeightFp32) {
    const float4 wf = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(norm_weight) + d4);
    w[0] = wf.x; w[1] = wf.y; w[2] = wf.z; w[3] = wf.w;
  } else {
    const uint2 wu = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(norm_weight) + d4);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
    const float2 w0 = __bfloat1622float2(wb[0]);
    const float2 w1 = __bfloat1622float2(wb[1]);
    w[0] = w0.x; w[1] = w0.y; w[2] = w1.x; w[3] = w1.y;
  }

  auto norm_gate = [&](float v, float wi, float zi) -> float {
    float vn = bf16_to_f32(f32_to_bf16(v * inv_rms));
    return vn * wi * sigmoid_f32(zi);
  };
  uint2 ov;
  __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ov);
  ob2[0] = __floats2bfloat162_rn(norm_gate(f0.x, w[0], gz0.x), norm_gate(f0.y, w[1], gz0.y));
  ob2[1] = __floats2bfloat162_rn(norm_gate(f1.x, w[2], gz1.x), norm_gate(f1.y, w[3], gz1.y));
  *reinterpret_cast<uint2*>(dst + d4) = ov;
}

// ===========================================================================
// 4. Single-Launch Fused Batched Continuous-Batching Decode Kernel (B = 1..4)
//    Grid: (Hv_local, B), Block: 512 threads (4 groups x 128 coalesced cols)
//    - Fuses Causal Conv1D (k=4) + SiLU + L2-Norm + SSM S[slot, hv, 128, 128] update
//      + Standard-w Sigmoid-Gated RMSNorm (NO +1.0!) in ONE launch with ZERO HBM scratch!
//    - Lock-free last-reader GVA handoff via zero-initialized `.bss` counter `g_deltanet_qk_sync`
//      guarantees 100% race-free Q/K conv_state updates across sibling V-heads and 100% CUDA Graph replay!
// ===========================================================================
__device__ int32_t g_deltanet_qk_sync[4096];

template <bool kWeightFp32, bool kFixed>
__global__ void deltanet_decode_batched_fused_kernel(
    const __nv_bfloat16* __restrict__ qkv_proj,       // [B, conv_dim]
    const __nv_bfloat16* __restrict__ z_proj,         // [B, Hv * 128]
    const __nv_bfloat16* __restrict__ conv_weight,    // [conv_dim, K]
    const __nv_bfloat16* __restrict__ a_proj,         // [B, Hv]
    const __nv_bfloat16* __restrict__ b_proj,         // [B, Hv]
    const void* __restrict__ a_log,                   // [Hv] FP32/BF16
    DType a_log_dtype,
    const void* __restrict__ dt_bias,                 // [Hv] FP32/BF16
    DType dt_bias_dtype,
    const void* __restrict__ norm_weight,             // [128] FP32/BF16 (NO +1.0!)
    float* __restrict__ ssm_states_pool,              // [max_slots, Hv, 128, 128] FP32
    __nv_bfloat16* __restrict__ conv_states_pool,     // [max_slots, conv_dim, K-1] BF16
    const int32_t* __restrict__ d_slot_ids,           // optional [B]
    __nv_bfloat16* __restrict__ out_bf16,             // [B, Hv, 128] BF16
    int32_t batch_size,
    int32_t max_slots,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t conv_kernel_size,
    float eps) {
  if constexpr (kFixed) {
    num_k_heads = 8;
    num_v_heads = 16;
    conv_kernel_size = 4;
  }
  constexpr int32_t kDim = 128;
  const int32_t hv = blockIdx.x;
  const int32_t b = blockIdx.y;
  if (hv >= num_v_heads || b >= batch_size) return;

  const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
  if (slot < 0 || slot >= max_slots) return;

  const int32_t gva_ratio = num_v_heads / num_k_heads;
  const int32_t hk = hv / gva_ratio;
  const int32_t key_total = num_k_heads * kDim;
  const int32_t conv_dim = 2 * key_total + num_v_heads * kDim;
  const int32_t state_len = conv_kernel_size - 1;

  const int32_t tid = threadIdx.x;   // 0..511
  const int32_t wid = tid >> 5;      // 0..15
  const int32_t lane = tid & 31;     // 0..31
  const int32_t grp = tid >> 7;      // 0..3 (0=Q, 1=K, 2=V, 3=extra for SSM)
  const int32_t d = tid & 127;       // 0..127 (coalesced dim / vd!)

  __shared__ float s_q[kDim];
  __shared__ float s_k[kDim];
  __shared__ float s_v[kDim];
  __shared__ float s_kv[4][kDim];
  __shared__ float s_out[4][kDim];
  __shared__ float s_q_wsum[4];
  __shared__ float s_k_wsum[4];
  __shared__ int32_t s_is_last;

  // These reads are independent of the convolution. Start fetching the
  // FP32 state while the warps compute and synchronize the Q/K/V values.
  const int64_t ab_off = static_cast<int64_t>(b) * num_v_heads + hv;
  const float beta = sigmoid_f32(bf16_to_f32(b_proj[ab_off]));
  const float a_val = bf16_to_f32(a_proj[ab_off]);
  const float neg_exp_a = -expf(load_scale_f32(a_log, hv, a_log_dtype));
  const float dt_bias_val = load_scale_f32(dt_bias, hv, dt_bias_dtype);
  const float decay = expf(neg_exp_a * softplus_f32(a_val + dt_bias_val));

  float* s_head =
      ssm_states_pool + (static_cast<int64_t>(slot) * num_v_heads + hv) * (static_cast<int64_t>(kDim) * kDim);
  const int32_t kd_base = grp * 32;

  float state[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) state[r] = s_head[(kd_base + r) * kDim + d];

  // Step 1: Concurrent Causal Conv1D (k=4) + SiLU for Q (grp 0), K (grp 1), V (grp 2)
  __nv_bfloat16* qk_st_ptr = nullptr;
  __nv_bfloat16 qk_old[7];
  __nv_bfloat16 qk_x_raw = f32_to_bf16(0.0f);

  if (grp < 3) {
    const int32_t ch = (grp == 0)
                           ? (hk * kDim + d)
                           : ((grp == 1) ? (key_total + hk * kDim + d)
                                         : (2 * key_total + hv * kDim + d));
    __nv_bfloat16* st_ptr =
        conv_states_pool + (static_cast<int64_t>(slot) * conv_dim + ch) * state_len;
    const __nv_bfloat16 x_raw = qkv_proj[static_cast<int64_t>(b) * conv_dim + ch];

    float acc = 0.0f;
    for (int32_t i = 0; i < state_len; ++i) {
      __nv_bfloat16 ov = st_ptr[i];
      qk_old[i] = ov;
      acc += bf16_to_f32(ov) *
             bf16_to_f32(conv_weight[static_cast<int64_t>(ch) * conv_kernel_size + i]);
    }
    acc += bf16_to_f32(x_raw) *
           bf16_to_f32(conv_weight[static_cast<int64_t>(ch) * conv_kernel_size + state_len]);
    const float conv_bf16 = bf16_to_f32(f32_to_bf16(acc));
    const float val = bf16_to_f32(f32_to_bf16(silu_f32(conv_bf16)));

    if (grp == 0) {
      s_q[d] = val;
      qk_st_ptr = st_ptr;
      qk_x_raw = x_raw;
      float wsq = warp_reduce_sum(val * val);
      if (lane == 0) s_q_wsum[wid] = wsq;
    } else if (grp == 1) {
      s_k[d] = val;
      qk_st_ptr = st_ptr;
      qk_x_raw = x_raw;
      float wsq = warp_reduce_sum(val * val);
      if (lane == 0) s_k_wsum[wid - 4] = wsq;
    } else {
      // V conv_state is exclusive to this hv block -> update immediately with zero race!
      s_v[d] = val;
      for (int32_t i = 0; i + 1 < state_len; ++i) st_ptr[i] = qk_old[i + 1];
      if (state_len > 0) st_ptr[state_len - 1] = x_raw;
    }
  }
  __syncthreads();

  // Step 2: Finish Q/K L2-Norm + Elect last sibling V-head to commit Q/K conv_state update!
  if (tid == 0) {
    if (gva_ratio == 1) {
      s_is_last = 1;
    } else {
      __threadfence();
      const int32_t sync_idx = slot * num_k_heads + hk;
      const int32_t prev = atomicAdd(&g_deltanet_qk_sync[sync_idx], 1);
      if (prev == gva_ratio - 1) {
        atomicExch(&g_deltanet_qk_sync[sync_idx], 0);
        s_is_last = 1;
      } else {
        s_is_last = 0;
      }
    }
  }
  if (grp == 0) {
    const float q_sq = (s_q_wsum[0] + s_q_wsum[2]) + (s_q_wsum[1] + s_q_wsum[3]);
    s_q[d] = s_q[d] * rsqrtf(q_sq + 1e-6f) * rsqrtf(static_cast<float>(kDim));
  } else if (grp == 1) {
    const float k_sq = (s_k_wsum[0] + s_k_wsum[2]) + (s_k_wsum[1] + s_k_wsum[3]);
    s_k[d] = s_k[d] * rsqrtf(k_sq + 1e-6f);
  }
  __syncthreads();

  if (s_is_last && grp < 2) {
    for (int32_t i = 0; i + 1 < state_len; ++i) qk_st_ptr[i] = qk_old[i + 1];
    if (state_len > 0) qk_st_ptr[state_len - 1] = qk_x_raw;
  }

  // Step 3: Decay + Delta Update on S[slot, hv, 128, 128] FP32 (512 threads = 4 groups x 128 coalesced cols)
  float s_reg[32];
  float p_kv = 0.0f;
  #pragma unroll
  for (int r = 0; r < 32; ++r) {
    float sv = state[r] * decay;
    s_reg[r] = sv;
    p_kv += sv * s_k[kd_base + r];
  }
  s_kv[grp][d] = p_kv;
  __syncthreads();

  const float kv_mem = s_kv[0][d] + s_kv[1][d] + s_kv[2][d] + s_kv[3][d];
  const float delta = (s_v[d] - kv_mem) * beta;

  float p_o = 0.0f;
  #pragma unroll
  for (int r = 0; r < 32; ++r) {
    float sv = s_reg[r] + s_k[kd_base + r] * delta;
    s_head[(kd_base + r) * kDim + d] = sv;
    p_o += sv * s_q[kd_base + r];
  }
  s_out[grp][d] = p_o;
  __syncthreads();

  // Use the exact lane grouping and BF16 boundaries of the one-slot
  // rmsnorm_gated_sigmoid_warp_kernel. Even a single rounded gate can
  // eventually change a greedy token after the recurrent state is reused.
  if (wid == 0) {
    float values[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = lane + 32 * i;
      const float y = s_out[0][c] + s_out[1][c] + s_out[2][c] + s_out[3][c];
      values[i] = bf16_to_f32(f32_to_bf16(y));
      sum_sq += values[i] * values[i];
    }
    const float inv_rms = rsqrtf(warp_reduce_sum(sum_sq) / static_cast<float>(kDim) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = lane + 32 * i;
      const int64_t off = (static_cast<int64_t>(b) * num_v_heads + hv) * kDim + c;
      const float w = kWeightFp32
                          ? reinterpret_cast<const float*>(norm_weight)[c]
                          : bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(norm_weight)[c]);
      const float norm = bf16_to_f32(f32_to_bf16(values[i] * inv_rms));
      out_bf16[off] = f32_to_bf16(norm * w * sigmoid_f32(bf16_to_f32(z_proj[off])));
    }
  }
}

}  // namespace

// ===========================================================================
// Public API Implementations (namespace ait::kernels::deltanet)
// ===========================================================================

Status deltanet_decode_step(const TensorView& qkv_proj,
                            const TensorView& z_proj,
                            const TensorView& conv_weight,
                            const TensorView& a_proj,
                            const TensorView& b_proj,
                            const TensorView& a_log,
                            const TensorView& dt_bias,
                            const TensorView& norm_weight,
                            DeltaNetLayerState& state,
                            TensorView& out_bf16,
                            const DeltaNetParams& params,
                            void* cuda_stream) {
  if (qkv_proj.empty() || z_proj.empty() || conv_weight.empty() ||
      a_proj.empty() || b_proj.empty() || a_log.empty() || dt_bias.empty() ||
      norm_weight.empty() || state.ssm_state.empty() || state.conv_state.empty() ||
      out_bf16.empty()) {
    return Status::error("deltanet::deltanet_decode_step: empty tensor");
  }
  if (params.key_head_dim != 128) {
    return Status::error("deltanet::deltanet_decode_step: expected key_head_dim == 128");
  }
  if (params.conv_kernel_size < 1 || params.conv_kernel_size > 8) {
    return Status::error("deltanet::deltanet_decode_step: unsupported conv_kernel_size");
  }
  const int32_t batch = static_cast<int32_t>(state.ssm_state.shape[0]);
  const int32_t conv_dim = (2 * params.num_k_heads_local + params.num_v_heads_local) * params.key_head_dim;
  const int32_t num_steps = static_cast<int32_t>(qkv_proj.numel() / (static_cast<int64_t>(batch) * conv_dim));
  cudaStream_t stream = as_stream(cuda_stream);

  // Small transient scratch for conv1d output ([B, T, conv_dim]) and pre-norm core_out ([B, T, Hv, Dv]).
  // Note: decode_step signature has no workspace arg; allocate a small per-device static scratch
  // lazily on first call (never freed/reallocated inside CUDA Graph capture!).
  static std::mutex s_mu[16];
  static __nv_bfloat16* s_conv_buf[16] = {};
  static size_t s_conv_cap[16] = {};
  int dev = qkv_proj.device_id;
  if (dev < 0 || dev >= 16) cudaGetDevice(&dev);
  const size_t conv_elems = static_cast<size_t>(batch) * num_steps * conv_dim;
  const size_t out_elems = static_cast<size_t>(batch) * num_steps * params.num_v_heads_local * params.val_head_dim;
  const size_t need_bytes = (conv_elems + out_elems + 256) * sizeof(__nv_bfloat16);
  if (s_conv_cap[dev] < need_bytes) {
    std::lock_guard<std::mutex> lk(s_mu[dev]);
    if (s_conv_cap[dev] < need_bytes) {
      int prev = 0;
      cudaGetDevice(&prev);
      cudaSetDevice(dev);
      if (s_conv_buf[dev]) cudaFree(s_conv_buf[dev]);
      size_t alloc_bytes = std::max(need_bytes, size_t(1024 * 1024));  // >= 1 MiB covers B<=8, T<=16
      auto st = cuda_status(cudaMalloc(&s_conv_buf[dev], alloc_bytes), "cudaMalloc(deltanet_decode_scratch)");
      cudaSetDevice(prev);
      if (!st) return st;
      s_conv_cap[dev] = alloc_bytes;
    }
  }
  __nv_bfloat16* qkv_conv_ptr = s_conv_buf[dev];
  __nv_bfloat16* core_out_ptr = s_conv_buf[dev] + ((conv_elems + 127) & ~127ULL);

  // 1. Causal Conv1D (k=4) + SiLU + update conv_state in-place
  {
    int64_t total_bc = static_cast<int64_t>(batch) * conv_dim;
    auto launch = [&]<int K>() {
      deltanet_causal_conv1d_silu_kernel<K><<<static_cast<int>((total_bc + 255) / 256), 256, 0, stream>>>(
          qkv_proj.as<__nv_bfloat16>(), conv_weight.as<__nv_bfloat16>(),
          state.conv_state.as<__nv_bfloat16>(), qkv_conv_ptr,
          batch, num_steps, conv_dim, params.conv_kernel_size);
    };
    if (params.conv_kernel_size == 4) launch.template operator()<4>();
    else launch.template operator()<0>();
    auto st = cuda_status(cudaGetLastError(), "deltanet_causal_conv1d_silu_kernel");
    if (!st) return st;
  }

  // 2. Fused Multi-Step Recurrent State Update (register-resident S tile across all steps!)
  {
    dim3 grid((params.val_head_dim + 31) / 32, params.num_v_heads_local, batch);
    deltanet_decode_recurrent_kernel<128, 32><<<grid, 128, 0, stream>>>(
        qkv_conv_ptr,
        a_proj.as<__nv_bfloat16>(), b_proj.as<__nv_bfloat16>(),
        a_log.data, a_log.dtype, dt_bias.data, dt_bias.dtype,
        state.ssm_state.as<float>(), core_out_ptr,
        batch, num_steps, params.num_k_heads_local, params.num_v_heads_local, params.val_head_dim);
    auto st = cuda_status(cudaGetLastError(), "deltanet_decode_recurrent_kernel");
    if (!st) return st;
  }

  // 3. Standard-w Sigmoid-Gated RMSNorm
  TensorView core_view = TensorView::make_contiguous(
      core_out_ptr, {batch, num_steps, params.num_v_heads_local, params.val_head_dim},
      DType::BF16, MemorySpace::Device, dev);
  return ops::rmsnorm_gated_sigmoid_bf16(core_view, z_proj, norm_weight, out_bf16, params.eps, cuda_stream);
}

Status deltanet_prefill_chunkwise(const TensorView& qkv_proj,
                                  const TensorView& z_proj,
                                  const TensorView& conv_weight,
                                  const TensorView& a_proj,
                                  const TensorView& b_proj,
                                  const TensorView& a_log,
                                  const TensorView& dt_bias,
                                  const TensorView& norm_weight,
                                  DeltaNetLayerState& state,
                                  TensorView& out_bf16,
                                  const DeltaNetParams& params,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  void* cuda_stream) {
  if (qkv_proj.empty() || z_proj.empty() || conv_weight.empty() ||
      a_proj.empty() || b_proj.empty() || a_log.empty() || dt_bias.empty() ||
      norm_weight.empty() || state.ssm_state.empty() || state.conv_state.empty() ||
      out_bf16.empty()) {
    return Status::error("deltanet::deltanet_prefill_chunkwise: empty tensor");
  }
  if (params.conv_kernel_size < 1 || params.conv_kernel_size > 8) {
    return Status::error("deltanet::deltanet_prefill_chunkwise: unsupported conv_kernel_size");
  }
  const int32_t batch = static_cast<int32_t>(state.ssm_state.shape[0]);
  const int32_t Hk = params.num_k_heads_local;
  const int32_t Hv = params.num_v_heads_local;
  const int32_t D = params.key_head_dim;
  const int32_t Dv = params.val_head_dim;
  const int32_t conv_dim = (2 * Hk + Hv) * D;
  const int32_t seq_len = static_cast<int32_t>(qkv_proj.numel() / (static_cast<int64_t>(batch) * conv_dim));
  if (seq_len == 0) return Status::ok();

  // For very short sequences (<= 8 tokens), fused decode kernel is faster & uses zero extra workspace!
  if (seq_len <= 8) {
    return deltanet_decode_step(qkv_proj, z_proj, conv_weight, a_proj, b_proj,
                                a_log, dt_bias, norm_weight, state, out_bf16, params, cuda_stream);
  }
  if (D != 128 || Dv != 128) {
    return Status::error("deltanet::deltanet_prefill_chunkwise: requires key_head_dim == val_head_dim == 128");
  }

  constexpr int32_t kChunk = 64;
  const int32_t BH = batch * Hv;
  cudaStream_t stream = as_stream(cuda_stream);

  const bool can_mega_fuse = (params.conv_kernel_size == 4);
  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  // Compute max number of 64-token chunks per macro-batch that fit cleanly in `workspace_bytes`!
  // Mega-fused path eliminates qkv_conv_buf, W_inv_buf, beta_buf, cum_decay_buf (~1.38 MiB/chunk ->
  // entire L=2048 (32 chunks = 44 MiB) runs in ONE SINGLE PASS inside 64 MiB workspace!).
  const size_t per_chunk_bytes = can_mega_fuse
      ? (align256(static_cast<size_t>(BH) * kChunk * D * sizeof(__nv_bfloat16)) * 5ULL +
         align256(static_cast<size_t>(BH) * kChunk * kChunk * sizeof(__nv_bfloat16)) + 1024ULL)
      : (align256(static_cast<size_t>(BH) * kChunk * D * sizeof(__nv_bfloat16)) * 5ULL +
         align256(static_cast<size_t>(BH) * kChunk * kChunk * sizeof(__nv_bfloat16)) * 2ULL +
         align256(static_cast<size_t>(BH) * kChunk * sizeof(float)) * 2ULL +
         align256(static_cast<size_t>(batch) * kChunk * conv_dim * sizeof(__nv_bfloat16)) + 1024ULL);
  if (workspace == nullptr || workspace_bytes < per_chunk_bytes) {
    return Status::error("deltanet::deltanet_prefill_chunkwise: insufficient workspace");
  }
  const int32_t max_chunks_per_pass =
      std::max<int32_t>(1, static_cast<int32_t>(workspace_bytes / per_chunk_bytes));
  const int32_t max_seq_per_pass = max_chunks_per_pass * kChunk;
  if (batch > 1 && max_seq_per_pass < seq_len) {
    return Status::error("deltanet::deltanet_prefill_chunkwise: multi-batch exceeds workspace");
  }

  constexpr size_t kFusedPrepUtSmemBytes =
      (64ULL * 128ULL * 2ULL) * 2ULL + (64ULL * 64ULL * 4ULL) + (64ULL * 2ULL * 4ULL);  // 49,664 B -> 2 CTAs/SM!
  constexpr size_t kFusedPrepUtF16SmemBytes = kFusedPrepUtSmemBytes;  // Exact 49,664 B -> guaranteed 2 CTAs/SM!
  {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    static std::atomic<uint32_t> s_deltanet_carveout_mask{0u};
    if (bit == 0u || (s_deltanet_carveout_mask.load(std::memory_order_acquire) & bit) == 0u) {
      static std::mutex s_dn_mu;
      std::lock_guard<std::mutex> lk(s_dn_mu);
      if (bit == 0u || (s_deltanet_carveout_mask.load(std::memory_order_relaxed) & bit) == 0u) {
        cudaFuncSetAttribute(deltanet_fused_prep_ut_tc_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kFusedPrepUtSmemBytes));
        cudaFuncSetAttribute(deltanet_fused_prep_ut_tc_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(deltanet_inter_chunk_scan_bf16_dv32_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(deltanet_fused_prep_ut_tc_f16_kernel<true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kFusedPrepUtF16SmemBytes));
        cudaFuncSetAttribute(deltanet_fused_prep_ut_tc_f16_kernel<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(deltanet_fused_prep_ut_tc_f16_kernel<false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kFusedPrepUtF16SmemBytes));
        cudaFuncSetAttribute(deltanet_fused_prep_ut_tc_f16_kernel<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(deltanet_inter_chunk_scan_f16_dv32_kernel<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(deltanet_inter_chunk_scan_f16_dv32_kernel<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (bit != 0u) s_deltanet_carveout_mask.fetch_or(bit, std::memory_order_release);
      }
    }
  }

  cublasHandle_t handle = nullptr;
  const float one = 1.0f;
  const float zero = 0.0f;
  constexpr cublasComputeType_t kCompute = CUBLAS_COMPUTE_32F;

  float* S = state.ssm_state.as<float>();

  for (int32_t t0 = 0; t0 < seq_len; t0 += max_seq_per_pass) {
    const int32_t cur_len = std::min(max_seq_per_pass, seq_len - t0);
    const int32_t NC = (cur_len + kChunk - 1) / kChunk;
    const int32_t L_pad = NC * kChunk;
    const int32_t total_chunks = BH * NC;

    // Keep the layout used to size the workspace, including 1..3 token
    // tails. Switching to cuBLAS here would need a second 64x64 matrix
    // per head plus two metadata buffers beyond the fused allocation.
    const size_t vec_bytes = align256(static_cast<size_t>(BH) * L_pad * D * sizeof(__nv_bfloat16));
    const size_t conv_bytes = align256(static_cast<size_t>(batch) * cur_len * conv_dim * sizeof(__nv_bfloat16));
    const size_t scratch_bytes = can_mega_fuse ? vec_bytes : std::max(vec_bytes, conv_bytes);
    const size_t mat_bytes = align256(static_cast<size_t>(total_chunks) * kChunk * kChunk * sizeof(__nv_bfloat16));
    const size_t meta_bytes = align256(static_cast<size_t>(BH) * L_pad * sizeof(float));

    uint8_t* ptr = reinterpret_cast<uint8_t*>(workspace);
    __nv_bfloat16* Q_buf = reinterpret_cast<__nv_bfloat16*>(ptr); ptr += vec_bytes;
    __nv_bfloat16* K_buf = reinterpret_cast<__nv_bfloat16*>(ptr); ptr += vec_bytes;
    __nv_bfloat16* Vb_buf = reinterpret_cast<__nv_bfloat16*>(ptr); ptr += vec_bytes;
    __nv_bfloat16* k_cumd_buf = reinterpret_cast<__nv_bfloat16*>(ptr); ptr += vec_bytes;
    __nv_bfloat16* scratch_vec = reinterpret_cast<__nv_bfloat16*>(ptr); ptr += scratch_bytes;
    __nv_bfloat16* intra_attn = reinterpret_cast<__nv_bfloat16*>(ptr); ptr += mat_bytes;
    __nv_bfloat16* W_inv_buf = nullptr;
    float* beta_buf = nullptr;
    float* cum_decay_buf = nullptr;
    if (!can_mega_fuse) {
      W_inv_buf = reinterpret_cast<__nv_bfloat16*>(ptr); ptr += mat_bytes;
      beta_buf = reinterpret_cast<float*>(ptr); ptr += meta_bytes;
      cum_decay_buf = reinterpret_cast<float*>(ptr); ptr += meta_bytes;
    }
    float* chunk_decay_buf = reinterpret_cast<float*>(ptr);

    const __nv_bfloat16* qkv_slice = qkv_proj.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * conv_dim;
    const __nv_bfloat16* z_slice = z_proj.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * Hv * Dv;
    const __nv_bfloat16* a_slice = a_proj.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * Hv;
    const __nv_bfloat16* b_slice = b_proj.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * Hv;
    __nv_bfloat16* out_slice = out_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * Hv * Dv;

    const int fast_scan_mode = can_mega_fuse ? deltanet_fast_scan_mode() : 0;
    if (can_mega_fuse) {
      // MEGA-FUSED Stages 1+2+3 (ZERO cuBLAS launches, ZERO qkv_conv_buf / W_inv HBM round-trips!)
      if (fast_scan_mode > 0) {
        const bool pair_hv = (Hk > 0 && (Hv % Hk) == 0 && ((Hv / Hk) % 2) == 0 && (Hv % 2) == 0);
        if (pair_hv) {
          dim3 grid(NC, BH / 2);
          deltanet_fused_prep_ut_tc_f16_kernel<true><<<grid, 256, kFusedPrepUtF16SmemBytes, stream>>>(
              qkv_slice, conv_weight.as<__nv_bfloat16>(), state.conv_state.as<__nv_bfloat16>(),
              a_slice, b_slice, a_log.data, a_log.dtype, dt_bias.data, dt_bias.dtype,
              reinterpret_cast<__half*>(Q_buf), reinterpret_cast<__half*>(K_buf),
              reinterpret_cast<__half*>(k_cumd_buf), reinterpret_cast<__half*>(scratch_vec),
              reinterpret_cast<__half*>(intra_attn), chunk_decay_buf,
              cur_len, NC, Hk, Hv);
          auto st = cuda_status(cudaGetLastError(), "deltanet_fused_prep_ut_tc_f16_kernel<true>");
          if (!st) return st;
        } else {
          dim3 grid(NC, BH);
          deltanet_fused_prep_ut_tc_f16_kernel<false><<<grid, 256, kFusedPrepUtF16SmemBytes, stream>>>(
              qkv_slice, conv_weight.as<__nv_bfloat16>(), state.conv_state.as<__nv_bfloat16>(),
              a_slice, b_slice, a_log.data, a_log.dtype, dt_bias.data, dt_bias.dtype,
              reinterpret_cast<__half*>(Q_buf), reinterpret_cast<__half*>(K_buf),
              reinterpret_cast<__half*>(k_cumd_buf), reinterpret_cast<__half*>(scratch_vec),
              reinterpret_cast<__half*>(intra_attn), chunk_decay_buf,
              cur_len, NC, Hk, Hv);
          auto st = cuda_status(cudaGetLastError(), "deltanet_fused_prep_ut_tc_f16_kernel<false>");
          if (!st) return st;
        }
      } else {
        dim3 grid(NC, BH);
        deltanet_fused_prep_ut_tc_kernel<<<grid, 256, kFusedPrepUtSmemBytes, stream>>>(
            qkv_slice, conv_weight.as<__nv_bfloat16>(), state.conv_state.as<__nv_bfloat16>(),
            a_slice, b_slice, a_log.data, a_log.dtype, dt_bias.data, dt_bias.dtype,
            Q_buf, K_buf, k_cumd_buf, scratch_vec, intra_attn, chunk_decay_buf,
            cur_len, NC, Hk, Hv);
        auto st = cuda_status(cudaGetLastError(), "deltanet_fused_prep_ut_tc_kernel");
        if (!st) return st;
      }

      const int64_t total_bc = static_cast<int64_t>(batch) * conv_dim;
      const int bc_blocks = static_cast<int>((total_bc + 255) / 256);
      deltanet_update_conv_state_tail_kernel<<<bc_blocks, 256, 0, stream>>>(
          qkv_slice, state.conv_state.as<__nv_bfloat16>(),
          batch, cur_len, conv_dim, 3);
      auto st = cuda_status(cudaGetLastError(), "deltanet_update_conv_state_tail_kernel");
      if (!st) return st;
    } else {
      // Fallback for non-k=4
      if (!handle) {
        handle = get_cublas_handle(qkv_proj.device_id);
        if (!handle) return Status::error("deltanet_prefill_chunkwise: failed to get cuBLAS handle");
        AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));
      }
      __nv_bfloat16* qkv_conv_buf = scratch_vec;
      const int64_t total_bc = static_cast<int64_t>(batch) * conv_dim;
      const int bc_blocks = static_cast<int>((total_bc + 255) / 256);
      if (cur_len >= 128 && params.conv_kernel_size <= 8 &&
          cur_len >= params.conv_kernel_size) {
        constexpr int32_t kTTile = 64;
        dim3 cgrid(bc_blocks, (cur_len + kTTile - 1) / kTTile);
        deltanet_causal_conv1d_silu_tiled_kernel<<<cgrid, 256, 0, stream>>>(
            qkv_slice, conv_weight.as<__nv_bfloat16>(),
            state.conv_state.as<__nv_bfloat16>(), qkv_conv_buf,
            batch, cur_len, conv_dim, params.conv_kernel_size, kTTile);
        auto st = cuda_status(cudaGetLastError(), "deltanet_causal_conv1d_silu_tiled_kernel");
        if (!st) return st;
        if (params.conv_kernel_size > 1) {
          deltanet_update_conv_state_tail_kernel<<<bc_blocks, 256, 0, stream>>>(
              qkv_slice, state.conv_state.as<__nv_bfloat16>(),
              batch, cur_len, conv_dim, params.conv_kernel_size - 1);
          st = cuda_status(cudaGetLastError(), "deltanet_update_conv_state_tail_kernel");
          if (!st) return st;
        }
      } else {
        deltanet_causal_conv1d_silu_kernel<0><<<bc_blocks, 256, 0, stream>>>(
            qkv_slice, conv_weight.as<__nv_bfloat16>(),
            state.conv_state.as<__nv_bfloat16>(), qkv_conv_buf,
            batch, cur_len, conv_dim, params.conv_kernel_size);
        auto st = cuda_status(cudaGetLastError(), "deltanet_causal_conv1d_silu_kernel");
        if (!st) return st;
      }

      dim3 grid(NC, BH);
      deltanet_chunk_prepare_kernel<<<grid, 128, 0, stream>>>(
          qkv_conv_buf, a_slice, b_slice,
          a_log.data, a_log.dtype, dt_bias.data, dt_bias.dtype,
          Q_buf, K_buf, Vb_buf, beta_buf, cum_decay_buf, chunk_decay_buf,
          batch, cur_len, NC, kChunk, Hk, Hv, D, Dv);
      auto st = cuda_status(cudaGetLastError(), "deltanet_chunk_prepare_kernel");
      if (!st) return st;

      const int64_t stride_vec_c = static_cast<int64_t>(kChunk) * D;
      const int64_t stride_mat_c = static_cast<int64_t>(kChunk) * kChunk;
      AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N,
          kChunk, kChunk, D,
          &one,
          K_buf, CUDA_R_16BF, D, stride_vec_c,
          Q_buf, CUDA_R_16BF, D, stride_vec_c,
          &zero,
          intra_attn, CUDA_R_16BF, kChunk, stride_mat_c,
          total_chunks, kCompute, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N,
          kChunk, kChunk, D,
          &one,
          K_buf, CUDA_R_16BF, D, stride_vec_c,
          K_buf, CUDA_R_16BF, D, stride_vec_c,
          &zero,
          W_inv_buf, CUDA_R_16BF, kChunk, stride_mat_c,
          total_chunks, kCompute, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

      deltanet_chunk_ut_invert_kernel<kChunk, 128><<<grid, 256, 0, stream>>>(
          Q_buf, K_buf, scratch_vec, beta_buf, cum_decay_buf, intra_attn, W_inv_buf, NC);
      st = cuda_status(cudaGetLastError(), "deltanet_chunk_ut_invert_kernel");
      if (!st) return st;

      AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N,
          D, kChunk, kChunk,
          &one,
          scratch_vec, CUDA_R_16BF, D, stride_vec_c,
          W_inv_buf, CUDA_R_16BF, kChunk, stride_mat_c,
          &zero,
          k_cumd_buf, CUDA_R_16BF, D, stride_vec_c,
          total_chunks, kCompute, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N,
          D, kChunk, kChunk,
          &one,
          Vb_buf, CUDA_R_16BF, D, stride_vec_c,
          W_inv_buf, CUDA_R_16BF, kChunk, stride_mat_c,
          &zero,
          scratch_vec, CUDA_R_16BF, D, stride_vec_c,
          total_chunks, kCompute, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // 4. Pipelined cp.async + ldmatrix Inter-Chunk Scan with FUSED Stage 4b (Vb = Q@S + intra_attn@v_new)!
    {
      dim3 scan_grid(Dv / 32, BH);
      if (fast_scan_mode == 1) {
        deltanet_inter_chunk_scan_f16_dv32_kernel<true><<<scan_grid, 128, 0, stream>>>(
            S, reinterpret_cast<const __half*>(Q_buf), reinterpret_cast<const __half*>(K_buf),
            reinterpret_cast<const __half*>(k_cumd_buf), reinterpret_cast<const __half*>(scratch_vec),
            reinterpret_cast<const __half*>(intra_attn), reinterpret_cast<__half*>(Vb_buf),
            chunk_decay_buf, NC);
        auto st = cuda_status(cudaGetLastError(), "deltanet_inter_chunk_scan_f16_dv32_kernel<true>");
        if (!st) return st;
      } else if (fast_scan_mode == 2) {
        deltanet_inter_chunk_scan_f16_dv32_kernel<false><<<scan_grid, 128, 0, stream>>>(
            S, reinterpret_cast<const __half*>(Q_buf), reinterpret_cast<const __half*>(K_buf),
            reinterpret_cast<const __half*>(k_cumd_buf), reinterpret_cast<const __half*>(scratch_vec),
            reinterpret_cast<const __half*>(intra_attn), reinterpret_cast<__half*>(Vb_buf),
            chunk_decay_buf, NC);
        auto st = cuda_status(cudaGetLastError(), "deltanet_inter_chunk_scan_f16_dv32_kernel<false>");
        if (!st) return st;
      } else {
        deltanet_inter_chunk_scan_bf16_dv32_kernel<<<scan_grid, 128, 0, stream>>>(
            S, Q_buf, K_buf, k_cumd_buf, scratch_vec, intra_attn, Vb_buf, chunk_decay_buf, NC);
        auto st = cuda_status(cudaGetLastError(), "deltanet_inter_chunk_scan_bf16_dv32_kernel");
        if (!st) return st;
      }
    }

    // 5. Transpose [B, Hv, cur_len, Dv] (in Vb_buf!) -> [B, cur_len, Hv, Dv] + Standard-w Sigmoid-Gated RMSNorm
    const int64_t total_rows = static_cast<int64_t>(batch) * cur_len * Hv;
    constexpr int kThreads = 256;
    constexpr int kWarpsPerBlk = kThreads / 32;
    int blocks = static_cast<int>((total_rows + kWarpsPerBlk - 1) / kWarpsPerBlk);
    auto launch_norm = [&]<bool kCoreFp16>() {
      if (norm_weight.dtype == DType::FP32) {
        deltanet_chunk_out_rmsnorm_gated_kernel<true, kCoreFp16><<<blocks, kThreads, 0, stream>>>(
            Vb_buf, z_slice, norm_weight.data,
            out_slice, params.eps, batch, cur_len, L_pad, Hv, Dv);
      } else {
        deltanet_chunk_out_rmsnorm_gated_kernel<false, kCoreFp16><<<blocks, kThreads, 0, stream>>>(
            Vb_buf, z_slice, norm_weight.data,
            out_slice, params.eps, batch, cur_len, L_pad, Hv, Dv);
      }
    };
    if (fast_scan_mode > 0) launch_norm.template operator()<true>();
    else launch_norm.template operator()<false>();
    auto st = cuda_status(cudaGetLastError(), "deltanet_chunk_out_rmsnorm_gated_kernel");
    if (!st) return st;
  }
  return Status::ok();
}

Status deltanet_decode_batched(const TensorView& qkv_proj,
                               const TensorView& z_proj,
                               const TensorView& conv_weight,
                               const TensorView& a_proj,
                               const TensorView& b_proj,
                               const TensorView& a_log,
                               const TensorView& dt_bias,
                               const TensorView& norm_weight,
                               TensorView& ssm_states_pool,
                               TensorView& conv_states_pool,
                               const int32_t* d_slot_ids,
                               int32_t batch_size,
                               TensorView& out_bf16,
                               const DeltaNetParams& params,
                               void* cuda_stream) {
  if (batch_size <= 0) return Status::ok();
  if (qkv_proj.empty() || z_proj.empty() || conv_weight.empty() ||
      a_proj.empty() || b_proj.empty() || a_log.empty() || dt_bias.empty() ||
      norm_weight.empty() || ssm_states_pool.empty() || conv_states_pool.empty() ||
      out_bf16.empty()) {
    return Status::error("deltanet::deltanet_decode_batched: empty tensor");
  }
  if (params.key_head_dim != 128 || params.val_head_dim != 128) {
    return Status::error("deltanet::deltanet_decode_batched: requires key_head_dim == val_head_dim == 128");
  }
  if (params.num_k_heads_local <= 0 || params.num_v_heads_local <= 0 ||
      (params.num_v_heads_local % params.num_k_heads_local) != 0) {
    return Status::error("deltanet::deltanet_decode_batched: num_v_heads must be multiple of num_k_heads");
  }
  if (params.conv_kernel_size < 1 || params.conv_kernel_size > 8) {
    return Status::error("deltanet::deltanet_decode_batched: unsupported conv_kernel_size");
  }
  const int32_t max_slots = static_cast<int32_t>(ssm_states_pool.shape[0]);
  if (batch_size > max_slots || max_slots * params.num_k_heads_local > 4096) {
    return Status::error("deltanet::deltanet_decode_batched: batch_size/max_slots out of range");
  }

  dim3 grid(params.num_v_heads_local, batch_size);
  cudaStream_t stream = as_stream(cuda_stream);
  const bool fixed = params.num_k_heads_local == 8 && params.num_v_heads_local == 16 &&
                     params.conv_kernel_size == 4;
  auto launch = [&]<bool kWeightFp32, bool kFixed>() {
    deltanet_decode_batched_fused_kernel<kWeightFp32, kFixed><<<grid, 512, 0, stream>>>(
        qkv_proj.as<__nv_bfloat16>(), z_proj.as<__nv_bfloat16>(),
        conv_weight.as<__nv_bfloat16>(), a_proj.as<__nv_bfloat16>(), b_proj.as<__nv_bfloat16>(),
        a_log.data, a_log.dtype, dt_bias.data, dt_bias.dtype, norm_weight.data,
        ssm_states_pool.as<float>(), conv_states_pool.as<__nv_bfloat16>(),
        d_slot_ids, out_bf16.as<__nv_bfloat16>(),
        batch_size, max_slots, params.num_k_heads_local, params.num_v_heads_local,
        params.conv_kernel_size, params.eps);
  };
  if (norm_weight.dtype == DType::FP32) {
    if (fixed) launch.template operator()<true, true>();
    else launch.template operator()<true, false>();
  } else {
    if (fixed) launch.template operator()<false, true>();
    else launch.template operator()<false, false>();
  }
  return cuda_status(cudaGetLastError(), "deltanet_decode_batched_fused_kernel");
}

}  // namespace ait::kernels::deltanet

namespace ait::kernels::internal {

void set_deltanet_fast_scan_override(int mode) {
  ait::kernels::deltanet::g_dn_fast_scan_override.store(mode, std::memory_order_relaxed);
}

}  // namespace ait::kernels::internal
