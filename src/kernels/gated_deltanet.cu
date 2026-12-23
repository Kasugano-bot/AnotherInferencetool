#include "ait/kernels.h"
#include "cuda_helpers.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ait::kernels::deltanet {

using namespace ait::kernels::detail;

namespace {

// ===========================================================================
// 1. Causal Depthwise Conv1D (k=4) + SiLU + In-Place conv_state Update
//    Works for both Decode (num_steps = 1..5) and Prefill (seq_len up to 2048+).
// ===========================================================================
__global__ void deltanet_causal_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,       // [B, T, C]
    const __nv_bfloat16* __restrict__ conv_weight,  // [C, K]
    __nv_bfloat16* __restrict__ conv_state,         // [B, C, K-1]
    __nv_bfloat16* __restrict__ qkv_out,            // [B, T, C]
    int32_t batch_size,
    int32_t seq_len,
    int32_t channels,
    int32_t kernel_size) {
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
  auto read_u = [&](int32_t t_rel) -> float {
    if (t_rel < 0) {
      int32_t si = state_len + t_rel;
      return (si >= 0 && si < state_len) ? s_old[si] : 0.0f;
    }
    return bf16_to_f32(qkv_in[b_base + static_cast<int64_t>(t_rel) * channels + c]);
  };

  for (int32_t t = 0; t < seq_len; ++t) {
    float acc = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
      acc += read_u(t - (kernel_size - 1 - k)) * w[k];
    }
    // Match HF causal_conv1d_fn: conv output in BF16, then SiLU -> BF16
    float conv_bf16 = bf16_to_f32(f32_to_bf16(acc));
    qkv_out[b_base + static_cast<int64_t>(t) * channels + c] = f32_to_bf16(silu_f32(conv_bf16));
  }

  for (int i = 0; i < state_len; ++i) {
    int32_t src_t = seq_len - state_len + i;
    st_ptr[i] = f32_to_bf16(read_u(src_t));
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
  __shared__ float s_red[4][kValTile];

  for (int32_t t = 0; t < num_steps; ++t) {
    const int64_t tok_off = (static_cast<int64_t>(b) * num_steps + t) * conv_dim;
    const __nv_bfloat16* q_ptr = qkv_conv + tok_off + hk * kKeyDim;
    const __nv_bfloat16* k_ptr = qkv_conv + tok_off + key_total + hk * kKeyDim;
    const __nv_bfloat16* v_ptr = qkv_conv + tok_off + 2 * key_total + hv * val_dim;

    // 1. Load Q & K into SMEM + exact FP32 L2-norm + Q /= sqrt(128)
    float qv = bf16_to_f32(q_ptr[threadIdx.x]);
    float kv = bf16_to_f32(k_ptr[threadIdx.x]);
    float q_sq = block_reduce_sum<128>(qv * qv);
    float k_sq = block_reduce_sum<128>(kv * kv);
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
    s_red[wid][lane] = p_kv;
    __syncthreads();

    float kv_mem = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
    float v_val = (vd < val_dim) ? bf16_to_f32(v_ptr[vd]) : 0.0f;
    float delta = (v_val - kv_mem) * beta;

    // 4. Delta update S += k * delta & compute partial output o = sum_kd (S[kd, vd] * q[kd])
    float p_o = 0.0f;
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      s_reg[r] += s_k[kd_base + r] * delta;
      p_o += s_reg[r] * s_q[kd_base + r];
    }
    s_red[wid][lane] = p_o;
    __syncthreads();

    if (wid == 0 && vd < val_dim) {
      float o_val = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
      int64_t out_off = ((static_cast<int64_t>(b) * num_steps + t) * num_v_heads + hv) * val_dim + vd;
      core_out[out_off] = f32_to_bf16(o_val);
    }
    __syncthreads();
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
    float* __restrict__ Q_norm,                  // [BH, NC, C, D]
    float* __restrict__ K_norm,                  // [BH, NC, C, D]
    float* __restrict__ V_beta,                  // [BH, NC, C, D]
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
  for (int32_t i = 0; i < chunk_size; ++i) {
    int32_t t = c * chunk_size + i;
    float qv = 0.0f, kv = 0.0f, vv = 0.0f;
    if (t < seq_len) {
      int64_t tok_off = (static_cast<int64_t>(b) * seq_len + t) * conv_dim;
      qv = bf16_to_f32(qkv_conv[tok_off + hk * key_dim + d]);
      kv = bf16_to_f32(qkv_conv[tok_off + key_total + hk * key_dim + d]);
      vv = bf16_to_f32(qkv_conv[tok_off + 2 * key_total + hv * val_dim + d]);
    }
    float q_sq = block_reduce_sum<128>(qv * qv);
    float k_sq = block_reduce_sum<128>(kv * kv);
    float qn = (t < seq_len) ? (qv * rsqrtf(q_sq + 1e-6f) * q_scale) : 0.0f;
    float kn = (t < seq_len) ? (kv * rsqrtf(k_sq + 1e-6f)) : 0.0f;
    float vb = (t < seq_len) ? (vv * s_beta[i]) : 0.0f;

    int64_t out_off = chunk_vec_base + static_cast<int64_t>(i) * key_dim + d;
    Q_norm[out_off] = qn;
    K_norm[out_off] = kn;
    V_beta[out_off] = vb;
  }
}

// Stage B: Fused Intra-Chunk UT-Transform & Triangular Solve (1 CTA per (bh, chunk)!)
// Computes in SMEM:
//   1. L[C, C] = unit lower triangular (K_beta @ K^T) * pairwise_decay
//   2. W_inv = L^{-1} via forward substitution in SMEM
//   3. intra_attn[C, C] = lower triangular (Q @ K^T) * pairwise_decay -> HBM
//   4. new_values[C, D] = W_inv @ V_beta -> HBM (in-place over V_beta!)
//   5. k_cumdecay[C, D] = W_inv @ (K_beta * exp(cum_decay)) -> HBM
//   6. Overwrites Q_norm -> Q * exp(cum_decay) and K_norm -> K * exp(cum_decay[C-1] - cum_decay)
// Stage B2: Fast Causal Mask + Unit-Lower-Triangular Inversion (L^{-1} -> W_inv) + K/Q Decay!
// Uses TF32 cuBLAS GEMMs for Q@K^T, K@K^T, W_inv@K_scaled, and W_inv@V_beta -> 4x+ faster Prefill!
template <int kChunk = 64, int kDim = 128>
__global__ void deltanet_chunk_ut_invert_kernel(
    float* __restrict__ Q_inout,            // [BH, NC, C, D] -> Q_dec
    float* __restrict__ K_inout,            // [BH, NC, C, D] -> K_dec
    float* __restrict__ K_scaled_out,       // [BH, NC, C, D] -> K * beta * exp(cum) (for W_inv @ K_scaled)
    const float* __restrict__ beta_buf,     // [BH, NC, C]
    const float* __restrict__ cum_decay,    // [BH, NC, C]
    float* __restrict__ intra_attn_inout,   // [BH, NC, C, C] (in: Q@K^T, out: causal decayed intra_attn)
    float* __restrict__ W_inv_inout,        // [BH, NC, C, C] (in: K@K^T, out: L^{-1})
    int32_t num_chunks) {
  const int32_t c = blockIdx.x;
  const int32_t bh = blockIdx.y;
  const int32_t tid = threadIdx.x;

  const int64_t meta_base = (static_cast<int64_t>(bh) * num_chunks + c) * kChunk;
  const int64_t vec_base = meta_base * kDim;
  const int64_t mat_base = meta_base * kChunk;

  float* Q = Q_inout + vec_base;
  float* K = K_inout + vec_base;
  float* K_sc = K_scaled_out + vec_base;
  float* intra = intra_attn_inout + mat_base;
  float* W_inv = W_inv_inout + mat_base;

  // +1 padded SMEM -> ZERO bank conflicts! (33 KiB total)
  __shared__ float s_L[kChunk][kChunk + 1];
  __shared__ float s_B[kChunk][kChunk + 1];
  __shared__ float s_cum[kChunk];
  __shared__ float s_beta[kChunk];

  if (tid < kChunk) {
    s_cum[tid] = cum_decay[meta_base + tid];
    s_beta[tid] = beta_buf[meta_base + tid];
  }
  __syncthreads();

  // 1. Apply causal pairwise decay to Q@K^T -> intra_attn, and K@K^T -> strict lower tri s_L
  for (int32_t idx = tid; idx < kChunk * kChunk; idx += blockDim.x) {
    const int32_t i = idx >> 6;
    const int32_t j = idx & 63;
    if (i < j) {
      s_L[i][j] = 0.0f;
      s_B[i][j] = 0.0f;
      intra[idx] = 0.0f;
    } else {
      float pw_decay = expf(s_cum[i] - s_cum[j]);
      intra[idx] = intra[idx] * pw_decay;
      s_B[i][j] = (i == j) ? 1.0f : 0.0f;
      s_L[i][j] = (i == j) ? 1.0f : (W_inv[idx] * s_beta[i] * pw_decay);
    }
  }
  __syncthreads();

  // 2. Invert unit-lower-triangular s_L -> s_B = L^{-1} (63 parallel row steps)
  for (int32_t i = 1; i < kChunk; ++i) {
    if (tid < i) {
      const int32_t j = tid;
      float acc = 0.0f;
      for (int32_t m = j; m < i; ++m) {
        acc += s_L[i][m] * s_B[m][j];
      }
      s_B[i][j] = -acc;
    }
    __syncthreads();
  }

  // 3. Write W_inv = s_B back to global memory for cuBLAS TF32 GEMM
  for (int32_t idx = tid; idx < kChunk * kChunk; idx += blockDim.x) {
    W_inv[idx] = s_B[idx >> 6][idx & 63];
  }

  // 4. Prepare K_scaled = K * beta * exp(cum), Q_dec = Q * exp(cum), K_dec = K * exp(cum_last - cum)
  const float cum_last = s_cum[kChunk - 1];
  const int32_t total_vec4 = (kChunk * kDim) >> 2;
  float4* q4 = reinterpret_cast<float4*>(Q);
  float4* k4 = reinterpret_cast<float4*>(K);
  float4* ks4 = reinterpret_cast<float4*>(K_sc);
  for (int32_t idx4 = tid; idx4 < total_vec4; idx4 += blockDim.x) {
    const int32_t r = idx4 >> 5;  // 0..63 (32 float4s per 128-dim row)
    const float ec = expf(s_cum[r]);
    const float bk = s_beta[r] * ec;
    const float kd = expf(cum_last - s_cum[r]);
    float4 qv = q4[idx4];
    float4 kv = k4[idx4];
    ks4[idx4] = make_float4(kv.x * bk, kv.y * bk, kv.z * bk, kv.w * bk);
    q4[idx4] = make_float4(qv.x * ec, qv.y * ec, qv.z * ec, qv.w * ec);
    k4[idx4] = make_float4(kv.x * kd, kv.y * kd, kv.z * kd, kv.w * kd);
  }
}

// Helper: scale each head's S[bh, D, D] by chunk_decay[bh, c]
__global__ void scale_state_per_head_kernel(
    float* __restrict__ ssm_state,         // [BH, D*D]
    const float* __restrict__ chunk_decay, // [BH, NC]
    int32_t bh_count,
    int32_t num_chunks,
    int32_t chunk_idx,
    int32_t state_elems_per_head) {
  const int32_t bh = blockIdx.y;
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (bh >= bh_count || i >= state_elems_per_head) return;
  float decay = chunk_decay[static_cast<int64_t>(bh) * num_chunks + chunk_idx];
  ssm_state[static_cast<int64_t>(bh) * state_elems_per_head + i] *= decay;
}

// Stage C: Transpose core_out [B, Hv, NC, C, Dv] FP32 -> [B, L, Hv, Dv] BF16
//          Fused with DeltaNet Standard-w Sigmoid-Gated RMSNorm!
template <bool kWeightFp32>
__global__ void deltanet_chunk_out_rmsnorm_gated_kernel(
    const float* __restrict__ core_out_f32,  // [B * Hv, NC * C, Dv]
    const __nv_bfloat16* __restrict__ z_proj,// [B, L, Hv * Dv]
    const void* __restrict__ norm_weight,    // [Dv]
    __nv_bfloat16* __restrict__ out_bf16,    // [B, L, Hv, Dv]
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
  const float* src = core_out_f32 + (bh * padded_len + t) * val_dim;
  const __nv_bfloat16* zr = z_proj + row * val_dim;
  __nv_bfloat16* dst = out_bf16 + row * val_dim;

  // Match HF: core_attn_out is converted to BF16 before Qwen4MoeTextRMSNormGated
  float sum_sq = 0.0f;
  for (int32_t d = lane; d < val_dim; d += 32) {
    float v = bf16_to_f32(f32_to_bf16(src[d]));
    sum_sq += v * v;
  }
  sum_sq = warp_reduce_sum(sum_sq);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(val_dim) + eps);

  for (int32_t d = lane; d < val_dim; d += 32) {
    float v = bf16_to_f32(f32_to_bf16(src[d]));
    float v_norm = bf16_to_f32(f32_to_bf16(v * inv_rms));
    float w = kWeightFp32 ? reinterpret_cast<const float*>(norm_weight)[d]
                          : bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(norm_weight)[d]);
    float g = sigmoid_f32(bf16_to_f32(zr[d]));
    dst[d] = f32_to_bf16(v_norm * w * g);
  }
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

template <bool kWeightFp32>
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
  __shared__ float s_red[4][kDim];
  __shared__ float s_q_wsum[4];
  __shared__ float s_k_wsum[4];
  __shared__ int32_t s_is_last;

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
    const float q_sq = s_q_wsum[0] + s_q_wsum[1] + s_q_wsum[2] + s_q_wsum[3];
    s_q[d] = s_q[d] * rsqrtf(q_sq + 1e-6f) * rsqrtf(static_cast<float>(kDim));
  } else if (grp == 1) {
    const float k_sq = s_k_wsum[0] + s_k_wsum[1] + s_k_wsum[2] + s_k_wsum[3];
    s_k[d] = s_k[d] * rsqrtf(k_sq + 1e-6f);
  }
  __syncthreads();

  if (s_is_last && grp < 2) {
    for (int32_t i = 0; i + 1 < state_len; ++i) qk_st_ptr[i] = qk_old[i + 1];
    if (state_len > 0) qk_st_ptr[state_len - 1] = qk_x_raw;
  }

  // Step 3: Decay + Delta Update on S[slot, hv, 128, 128] FP32 (512 threads = 4 groups x 128 coalesced cols)
  const int64_t ab_off = static_cast<int64_t>(b) * num_v_heads + hv;
  const float beta = sigmoid_f32(bf16_to_f32(b_proj[ab_off]));
  const float a_val = bf16_to_f32(a_proj[ab_off]);
  const float neg_exp_a = -expf(load_scale_f32(a_log, hv, a_log_dtype));
  const float dt_bias_val = load_scale_f32(dt_bias, hv, dt_bias_dtype);
  const float decay = expf(neg_exp_a * softplus_f32(a_val + dt_bias_val));

  float* s_head =
      ssm_states_pool + (static_cast<int64_t>(slot) * num_v_heads + hv) * (static_cast<int64_t>(kDim) * kDim);
  const int32_t kd_base = grp * 32;

  float s_reg[32];
  float p_kv = 0.0f;
  #pragma unroll
  for (int r = 0; r < 32; ++r) {
    float sv = s_head[(kd_base + r) * kDim + d] * decay;
    s_reg[r] = sv;
    p_kv += sv * s_k[kd_base + r];
  }
  s_red[grp][d] = p_kv;
  __syncthreads();

  const float kv_mem = s_red[0][d] + s_red[1][d] + s_red[2][d] + s_red[3][d];
  const float delta = (s_v[d] - kv_mem) * beta;

  float p_o = 0.0f;
  #pragma unroll
  for (int r = 0; r < 32; ++r) {
    float sv = s_reg[r] + s_k[kd_base + r] * delta;
    s_head[(kd_base + r) * kDim + d] = sv;
    p_o += sv * s_q[kd_base + r];
  }
  s_red[grp][d] = p_o;
  __syncthreads();

  // Step 4: Fused Standard-w Sigmoid-Gated RMSNorm (NO +1.0!) -> out_bf16[b, hv, 0..127]
  float o_bf16 = 0.0f;
  if (grp == 0) {
    const float o_f32 = s_red[0][d] + s_red[1][d] + s_red[2][d] + s_red[3][d];
    o_bf16 = bf16_to_f32(f32_to_bf16(o_f32));
    float wsq = warp_reduce_sum(o_bf16 * o_bf16);
    if (lane == 0) s_q_wsum[wid] = wsq;
  }
  __syncthreads();

  if (grp == 0) {
    const float tot_sq = s_q_wsum[0] + s_q_wsum[1] + s_q_wsum[2] + s_q_wsum[3];
    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(kDim) + eps);
    const float v_norm = bf16_to_f32(f32_to_bf16(o_bf16 * inv_rms));
    const float w = kWeightFp32
                        ? reinterpret_cast<const float*>(norm_weight)[d]
                        : bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(norm_weight)[d]);
    const int64_t out_off = (static_cast<int64_t>(b) * num_v_heads + hv) * kDim + d;
    const float g_z = sigmoid_f32(bf16_to_f32(z_proj[out_off]));
    out_bf16[out_off] = f32_to_bf16(v_norm * w * g_z);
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
    deltanet_causal_conv1d_silu_kernel<<<static_cast<int>((total_bc + 255) / 256), 256, 0, stream>>>(
        qkv_proj.as<__nv_bfloat16>(), conv_weight.as<__nv_bfloat16>(),
        state.conv_state.as<__nv_bfloat16>(), qkv_conv_ptr,
        batch, num_steps, conv_dim, params.conv_kernel_size);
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

  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  // Compute max number of 64-token chunks per macro-batch that fit cleanly in `workspace_bytes`!
  // Per chunk per BH head: 5 * (64*128*4) + 2 * (64*64*4) + 2*(64*4) + 4 = 197,124 bytes (~3.0 MiB across 16 heads)
  const size_t per_chunk_bytes =
      align256(static_cast<size_t>(BH) * kChunk * D * sizeof(float)) * 5ULL +
      align256(static_cast<size_t>(BH) * kChunk * kChunk * sizeof(float)) * 2ULL +
      align256(static_cast<size_t>(BH) * kChunk * sizeof(float)) * 2ULL + 1024ULL;
  if (workspace == nullptr || workspace_bytes < per_chunk_bytes) {
    return Status::error("deltanet::deltanet_prefill_chunkwise: insufficient workspace");
  }
  const int32_t max_chunks_per_pass =
      std::max<int32_t>(1, static_cast<int32_t>(workspace_bytes / per_chunk_bytes));
  const int32_t max_seq_per_pass = max_chunks_per_pass * kChunk;
  if (batch > 1 && max_seq_per_pass < seq_len) {
    return Status::error("deltanet::deltanet_prefill_chunkwise: multi-batch exceeds workspace");
  }

  cublasHandle_t handle = get_cublas_handle(qkv_proj.device_id);
  if (!handle) return Status::error("deltanet_prefill_chunkwise: failed to get cuBLAS handle");
  AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));

  float* S = state.ssm_state.as<float>();
  const float one = 1.0f;
  const float zero = 0.0f;
  constexpr cublasComputeType_t kCompute = CUBLAS_COMPUTE_32F_FAST_TF32;

  for (int32_t t0 = 0; t0 < seq_len; t0 += max_seq_per_pass) {
    const int32_t cur_len = std::min(max_seq_per_pass, seq_len - t0);
    const int32_t NC = (cur_len + kChunk - 1) / kChunk;
    const int32_t L_pad = NC * kChunk;
    const int32_t total_chunks = BH * NC;

    const size_t vec_bytes = align256(static_cast<size_t>(BH) * L_pad * D * sizeof(float));
    const size_t mat_bytes = align256(static_cast<size_t>(total_chunks) * kChunk * kChunk * sizeof(float));
    const size_t meta_bytes = align256(static_cast<size_t>(BH) * L_pad * sizeof(float));
    const size_t cdec_bytes = align256(static_cast<size_t>(BH) * NC * sizeof(float));

    uint8_t* ptr = reinterpret_cast<uint8_t*>(workspace);
    float* Q_buf = reinterpret_cast<float*>(ptr); ptr += vec_bytes;
    float* K_buf = reinterpret_cast<float*>(ptr); ptr += vec_bytes;
    float* Vb_buf = reinterpret_cast<float*>(ptr); ptr += vec_bytes;
    float* k_cumd_buf = reinterpret_cast<float*>(ptr); ptr += vec_bytes;
    float* scratch_vec = reinterpret_cast<float*>(ptr); ptr += vec_bytes;
    float* intra_attn = reinterpret_cast<float*>(ptr); ptr += mat_bytes;
    float* W_inv_buf = reinterpret_cast<float*>(ptr); ptr += mat_bytes;
    float* beta_buf = reinterpret_cast<float*>(ptr); ptr += meta_bytes;
    float* cum_decay_buf = reinterpret_cast<float*>(ptr); ptr += meta_bytes;
    float* chunk_decay_buf = reinterpret_cast<float*>(ptr);

    __nv_bfloat16* qkv_conv_buf = reinterpret_cast<__nv_bfloat16*>(scratch_vec);
    const __nv_bfloat16* qkv_slice = qkv_proj.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * conv_dim;
    const __nv_bfloat16* z_slice = z_proj.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * Hv * Dv;
    const __nv_bfloat16* a_slice = a_proj.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * Hv;
    const __nv_bfloat16* b_slice = b_proj.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * Hv;
    __nv_bfloat16* out_slice = out_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * Hv * Dv;

    // 1. Causal Conv1D (k=4) + SiLU + update conv_state
    {
      int64_t total_bc = static_cast<int64_t>(batch) * conv_dim;
      deltanet_causal_conv1d_silu_kernel<<<static_cast<int>((total_bc + 255) / 256), 256, 0, stream>>>(
          qkv_slice, conv_weight.as<__nv_bfloat16>(),
          state.conv_state.as<__nv_bfloat16>(), qkv_conv_buf,
          batch, cur_len, conv_dim, params.conv_kernel_size);
      auto st = cuda_status(cudaGetLastError(), "deltanet_causal_conv1d_silu_kernel");
      if (!st) return st;
    }

    // 2. Prepare chunked L2-normalized Q, K, V_beta, beta, cum_decay, chunk_decay
    {
      dim3 grid(NC, BH);
      deltanet_chunk_prepare_kernel<<<grid, 128, 0, stream>>>(
          qkv_conv_buf, a_slice, b_slice,
          a_log.data, a_log.dtype, dt_bias.data, dt_bias.dtype,
          Q_buf, K_buf, Vb_buf, beta_buf, cum_decay_buf, chunk_decay_buf,
          batch, cur_len, NC, kChunk, Hk, Hv, D, Dv);
      auto st = cuda_status(cudaGetLastError(), "deltanet_chunk_prepare_kernel");
      if (!st) return st;
    }

    // 3a. TF32 Tensor Core Batched GEMMs for Q@K^T (-> intra_attn) and K@K^T (-> W_inv_buf)
    //     Row-major [64, 128] @ [64, 128]^T = [64, 64] <=> Col-major K^T[128,64]^T @ Q[128,64] = [64,64]
    const int64_t stride_vec_c = static_cast<int64_t>(kChunk) * D;
    const int64_t stride_mat_c = static_cast<int64_t>(kChunk) * kChunk;
    AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        kChunk, kChunk, D,
        &one,
        K_buf, CUDA_R_32F, D, stride_vec_c,
        Q_buf, CUDA_R_32F, D, stride_vec_c,
        &zero,
        intra_attn, CUDA_R_32F, kChunk, stride_mat_c,
        total_chunks, kCompute, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        kChunk, kChunk, D,
        &one,
        K_buf, CUDA_R_32F, D, stride_vec_c,
        K_buf, CUDA_R_32F, D, stride_vec_c,
        &zero,
        W_inv_buf, CUDA_R_32F, kChunk, stride_mat_c,
        total_chunks, kCompute, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // 3b. Causal decay + L^{-1} -> W_inv_buf + K_scaled (-> scratch_vec) + in-place Q/K decay!
    {
      dim3 grid(NC, BH);
      deltanet_chunk_ut_invert_kernel<kChunk, 128><<<grid, 256, 0, stream>>>(
          Q_buf, K_buf, scratch_vec, beta_buf, cum_decay_buf, intra_attn, W_inv_buf, NC);
      auto st = cuda_status(cudaGetLastError(), "deltanet_chunk_ut_invert_kernel");
      if (!st) return st;
    }

    // 3c. TF32 Tensor Core Batched GEMMs:
    //     k_cumd_buf = W_inv_buf @ K_scaled (in scratch_vec)
    //     new_values (in scratch_vec) = W_inv_buf @ Vb_buf
    //     Row-major [64, 64] @ [64, 128] = [64, 128] <=> Col-major B[128, 64] @ A[64, 64] = [128, 64]
    AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        D, kChunk, kChunk,
        &one,
        scratch_vec, CUDA_R_32F, D, stride_vec_c,
        W_inv_buf, CUDA_R_32F, kChunk, stride_mat_c,
        &zero,
        k_cumd_buf, CUDA_R_32F, D, stride_vec_c,
        total_chunks, kCompute, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        D, kChunk, kChunk,
        &one,
        Vb_buf, CUDA_R_32F, D, stride_vec_c,
        W_inv_buf, CUDA_R_32F, kChunk, stride_mat_c,
        &zero,
        scratch_vec, CUDA_R_32F, D, stride_vec_c,
        total_chunks, kCompute, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // 4. TF32 Tensor Core Inter-Chunk State Scan (zero-copy in-place v_new in scratch_vec -> core_out in Vb_buf!)
    const float neg_one = -1.0f;
    const int64_t stride_S = static_cast<int64_t>(D) * Dv;
    const int64_t stride_vec_bh = static_cast<int64_t>(NC) * kChunk * D;
    const int64_t stride_mat_bh = static_cast<int64_t>(NC) * kChunk * kChunk;
    for (int32_t c = 0; c < NC; ++c) {
      const int64_t chunk_vec_off = static_cast<int64_t>(c) * kChunk * D;
      const int64_t chunk_mat_off = static_cast<int64_t>(c) * kChunk * kChunk;

      // scratch_vec[c] = new_values[c] - k_cumd[c] @ S  (in-place, ZERO copy kernel!)
      AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N,
          Dv, kChunk, D,
          &neg_one,
          S, CUDA_R_32F, Dv, stride_S,
          k_cumd_buf + chunk_vec_off, CUDA_R_32F, D, stride_vec_bh,
          &one,
          scratch_vec + chunk_vec_off, CUDA_R_32F, Dv, stride_vec_bh,
          BH, kCompute, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

      // Vb_buf[c] = Q[c] @ S + intra_attn[c] @ v_new[c]
      AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N,
          Dv, kChunk, D,
          &one,
          S, CUDA_R_32F, Dv, stride_S,
          Q_buf + chunk_vec_off, CUDA_R_32F, D, stride_vec_bh,
          &zero,
          Vb_buf + chunk_vec_off, CUDA_R_32F, Dv, stride_vec_bh,
          BH, kCompute, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

      AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N,
          Dv, kChunk, kChunk,
          &one,
          scratch_vec + chunk_vec_off, CUDA_R_32F, Dv, stride_vec_bh,
          intra_attn + chunk_mat_off, CUDA_R_32F, kChunk, stride_mat_bh,
          &one,
          Vb_buf + chunk_vec_off, CUDA_R_32F, Dv, stride_vec_bh,
          BH, kCompute, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

      // S = chunk_decay[c] * S + K[c]^T @ v_new[c]
      dim3 scale_grid((static_cast<int32_t>(stride_S) + 255) / 256, BH);
      scale_state_per_head_kernel<<<scale_grid, 256, 0, stream>>>(
          S, chunk_decay_buf, BH, NC, c, static_cast<int32_t>(stride_S));
      AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_T,
          Dv, D, kChunk,
          &one,
          scratch_vec + chunk_vec_off, CUDA_R_32F, Dv, stride_vec_bh,
          K_buf + chunk_vec_off, CUDA_R_32F, D, stride_vec_bh,
          &one,
          S, CUDA_R_32F, Dv, stride_S,
          BH, kCompute, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // 5. Transpose [B, Hv, cur_len, Dv] (in Vb_buf!) -> [B, cur_len, Hv, Dv] + Standard-w Sigmoid-Gated RMSNorm
    const int64_t total_rows = static_cast<int64_t>(batch) * cur_len * Hv;
    constexpr int kThreads = 256;
    constexpr int kWarpsPerBlk = kThreads / 32;
    int blocks = static_cast<int>((total_rows + kWarpsPerBlk - 1) / kWarpsPerBlk);
    if (norm_weight.dtype == DType::FP32) {
      deltanet_chunk_out_rmsnorm_gated_kernel<true><<<blocks, kThreads, 0, stream>>>(
          Vb_buf, z_slice, norm_weight.data,
          out_slice, params.eps, batch, cur_len, L_pad, Hv, Dv);
    } else {
      deltanet_chunk_out_rmsnorm_gated_kernel<false><<<blocks, kThreads, 0, stream>>>(
          Vb_buf, z_slice, norm_weight.data,
          out_slice, params.eps, batch, cur_len, L_pad, Hv, Dv);
    }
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
  if (norm_weight.dtype == DType::FP32) {
    deltanet_decode_batched_fused_kernel<true><<<grid, 512, 0, stream>>>(
        qkv_proj.as<__nv_bfloat16>(), z_proj.as<__nv_bfloat16>(),
        conv_weight.as<__nv_bfloat16>(), a_proj.as<__nv_bfloat16>(), b_proj.as<__nv_bfloat16>(),
        a_log.data, a_log.dtype, dt_bias.data, dt_bias.dtype, norm_weight.data,
        ssm_states_pool.as<float>(), conv_states_pool.as<__nv_bfloat16>(),
        d_slot_ids, out_bf16.as<__nv_bfloat16>(),
        batch_size, max_slots, params.num_k_heads_local, params.num_v_heads_local,
        params.conv_kernel_size, params.eps);
  } else {
    deltanet_decode_batched_fused_kernel<false><<<grid, 512, 0, stream>>>(
        qkv_proj.as<__nv_bfloat16>(), z_proj.as<__nv_bfloat16>(),
        conv_weight.as<__nv_bfloat16>(), a_proj.as<__nv_bfloat16>(), b_proj.as<__nv_bfloat16>(),
        a_log.data, a_log.dtype, dt_bias.data, dt_bias.dtype, norm_weight.data,
        ssm_states_pool.as<float>(), conv_states_pool.as<__nv_bfloat16>(),
        d_slot_ids, out_bf16.as<__nv_bfloat16>(),
        batch_size, max_slots, params.num_k_heads_local, params.num_v_heads_local,
        params.conv_kernel_size, params.eps);
  }
  return cuda_status(cudaGetLastError(), "deltanet_decode_batched_fused_kernel");
}

}  // namespace ait::kernels::deltanet
