#include "ait/kernels.h"
#include "cuda_helpers.cuh"
#include "prefill_tc_gemm.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ait::kernels::ops {

using namespace ait::kernels::detail;

namespace {

// ===========================================================================
// 1. RMSNorm (Gemma 1+w & Standard w, Grouped & Ungrouped)
// ===========================================================================
template <bool kGemmaPlusOne, bool kWeightFp32>
__global__ void rmsnorm_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    float eps,
    int32_t dim,
    int32_t group_size,
    int32_t num_groups) {
  const int64_t row_group = blockIdx.x;
  const int64_t row = row_group / num_groups;
  const int32_t g = static_cast<int32_t>(row_group % num_groups);

  const int64_t row_off = row * dim + static_cast<int64_t>(g) * group_size;
  const int32_t w_off = g * group_size;
  const int32_t vec_n = group_size >> 3;

  const uint4* x_vec = reinterpret_cast<const uint4*>(x + row_off);
  uint4* out_vec = reinterpret_cast<uint4*>(out + row_off);

  float sum_sq = 0.0f;
  for (int32_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
    uint4 v = x_vec[i];
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = __bfloat1622float2(v2[k]);
      sum_sq += f.x * f.x + f.y * f.y;
    }
  }
  sum_sq = block_reduce_sum<256>(sum_sq);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(group_size) + eps);

  for (int32_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
    uint4 v = x_vec[i];
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 o;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o);
    const int32_t wi = w_off + (i << 3);

    if constexpr (kWeightFp32) {
      const float* wf = reinterpret_cast<const float*>(weight) + wi;
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(v2[k]);
        float w0 = kGemmaPlusOne ? (1.0f + wf[2 * k]) : wf[2 * k];
        float w1 = kGemmaPlusOne ? (1.0f + wf[2 * k + 1]) : wf[2 * k + 1];
        o2[k] = __floats2bfloat162_rn(f.x * inv_rms * w0, f.y * inv_rms * w1);
      }
    } else {
      const uint4 wv = reinterpret_cast<const uint4*>(
          reinterpret_cast<const __nv_bfloat16*>(weight) + w_off)[i];
      const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(v2[k]);
        float2 fw = __bfloat1622float2(w2[k]);
        float w0 = kGemmaPlusOne ? (1.0f + fw.x) : fw.x;
        float w1 = kGemmaPlusOne ? (1.0f + fw.y) : fw.y;
        o2[k] = __floats2bfloat162_rn(f.x * inv_rms * w0, f.y * inv_rms * w1);
      }
    }
    out_vec[i] = o;
  }
}

template <bool kGemmaPlusOne, bool kWeightFp32>
__global__ void rmsnorm_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    float eps,
    int32_t dim,
    int32_t group_size,
    int32_t num_groups) {
  const int64_t row_group = blockIdx.x;
  const int64_t row = row_group / num_groups;
  const int32_t g = static_cast<int32_t>(row_group % num_groups);

  const int64_t row_off = row * dim + static_cast<int64_t>(g) * group_size;
  const int32_t w_off = g * group_size;

  float sum_sq = 0.0f;
  for (int32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
    float v = bf16_to_f32(x[row_off + i]);
    sum_sq += v * v;
  }
  sum_sq = block_reduce_sum<256>(sum_sq);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(group_size) + eps);

  for (int32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
    float v = bf16_to_f32(x[row_off + i]);
    float w = kWeightFp32 ? reinterpret_cast<const float*>(weight)[w_off + i]
                          : bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(weight)[w_off + i]);
    float scale = kGemmaPlusOne ? (1.0f + w) : w;
    out[row_off + i] = f32_to_bf16(v * inv_rms * scale);
  }
}

template <bool kGemmaPlusOne, bool kWeightFp32>
__global__ void rmsnorm_bf16_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    float eps,
    int64_t num_rows,
    int32_t dim) {
  const int64_t row = (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  if (row >= num_rows) return;
  const int lane = threadIdx.x & 31;
  const __nv_bfloat16* xr = x + row * dim;
  __nv_bfloat16* orow = out + row * dim;

  float sum_sq = 0.0f;
  for (int32_t i = lane; i < dim; i += 32) {
    float v = bf16_to_f32(xr[i]);
    sum_sq += v * v;
  }
  sum_sq = warp_reduce_sum(sum_sq);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

  for (int32_t i = lane; i < dim; i += 32) {
    float v = bf16_to_f32(xr[i]);
    float w = kWeightFp32 ? reinterpret_cast<const float*>(weight)[i]
                          : bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(weight)[i]);
    float scale = kGemmaPlusOne ? (1.0f + w) : w;
    orow[i] = f32_to_bf16(v * inv_rms * scale);
  }
}

template <bool kGemmaPlusOne>
__global__ void fused_add_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    float eps,
    int32_t dim) {
  const int64_t row = blockIdx.x;
  const int64_t base = row * dim;

  float sum_sq = 0.0f;
  for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    float r = bf16_to_f32(residual[base + i]) + bf16_to_f32(x[base + i]);
    __nv_bfloat16 rb = f32_to_bf16(r);
    residual[base + i] = rb;
    float rf = bf16_to_f32(rb);
    sum_sq += rf * rf;
  }
  sum_sq = block_reduce_sum<256>(sum_sq);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

  for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    float rf = bf16_to_f32(residual[base + i]);
    float w = bf16_to_f32(weight[i]);
    float scale = kGemmaPlusOne ? (1.0f + w) : w;
    out[base + i] = f32_to_bf16(rf * inv_rms * scale);
  }
}

// ===========================================================================
// 2. DeltaNet Standard-w Sigmoid-Gated RMSNorm (NO +1.0!)
// ===========================================================================
template <bool kWeightFp32>
__global__ void rmsnorm_gated_sigmoid_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_z,
    const void* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    float eps,
    int64_t num_rows,
    int32_t dim) {
  const int64_t row = (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  if (row >= num_rows) return;
  const int lane = threadIdx.x & 31;
  const __nv_bfloat16* xr = x + row * dim;
  const __nv_bfloat16* zr = gate_z + row * dim;
  __nv_bfloat16* orow = out + row * dim;

  float sum_sq = 0.0f;
  for (int32_t i = lane; i < dim; i += 32) {
    float v = bf16_to_f32(xr[i]);
    sum_sq += v * v;
  }
  sum_sq = warp_reduce_sum(sum_sq);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

  for (int32_t i = lane; i < dim; i += 32) {
    float v = bf16_to_f32(xr[i]);
    float v_norm = bf16_to_f32(f32_to_bf16(v * inv_rms));
    float w = kWeightFp32 ? reinterpret_cast<const float*>(weight)[i]
                          : bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(weight)[i]);
    float g = sigmoid_f32(bf16_to_f32(zr[i]));
    orow[i] = f32_to_bf16(v_norm * w * g);
  }
}

// ===========================================================================
// 3. Fused SiLU * Mul & QSA Per-Head Interleaved Split
// ===========================================================================
__global__ void silu_mul_fused_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int64_t num_rows,
    int32_t inter_dim) {
  const int64_t total = num_rows * inter_dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t row = idx / inter_dim;
  const int32_t col = static_cast<int32_t>(idx % inter_dim);
  const int64_t base = row * (2LL * inter_dim);
  float g = bf16_to_f32(gate_up[base + col]);
  float u = bf16_to_f32(gate_up[base + inter_dim + col]);
  out[idx] = f32_to_bf16(silu_f32(g) * u);
}

// Input: [num_heads_total, 2 * head_dim] -> Q[num_heads_total, head_dim], gate[num_heads_total, head_dim]
__global__ void qsa_split_q_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_and_gate,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    int64_t total_heads,
    int32_t head_dim) {
  const int64_t total = total_heads * head_dim;
  if ((head_dim & 7) == 0) {
    const int32_t vec_d = head_dim >> 3;
    const int64_t total_vec = total_heads * vec_d;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    const int64_t h = idx / vec_d;
    const int32_t vd = static_cast<int32_t>(idx % vec_d);
    const uint4* src = reinterpret_cast<const uint4*>(q_and_gate);
    uint4* qv = reinterpret_cast<uint4*>(q_out);
    uint4* gv = reinterpret_cast<uint4*>(gate_out);
    qv[idx] = src[h * (2LL * vec_d) + vd];
    gv[idx] = src[h * (2LL * vec_d) + vec_d + vd];
  } else {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t h = idx / head_dim;
    const int32_t d = static_cast<int32_t>(idx % head_dim);
    q_out[idx] = q_and_gate[h * (2LL * head_dim) + d];
    gate_out[idx] = q_and_gate[h * (2LL * head_dim) + head_dim + d];
  }
}

// ===========================================================================
// 4. Interleaved 3D Multimodal RoPE (mRoPE)
//    Supports both Q+K (head_dim=256, factor=0.25 -> rotary_dim=64) AND
//    Indexer Q-only (k_inout empty, head_dim=128, factor=0.5 -> rotary_dim=64)!
// ===========================================================================
template <bool kPosInt64>
__global__ void apply_mrope_bf16_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const void* __restrict__ pos_ids,
    int64_t total_tokens,
    int32_t num_q_heads,
    int32_t num_k_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    double rope_theta,
    bool interleaved,
    int32_t sec0,
    int32_t sec1,
    int32_t sec2) {
  const int64_t tok = blockIdx.x;
  if (tok >= total_tokens) return;
  const int32_t half_dim = rotary_dim >> 1;
  const int32_t total_heads = num_q_heads + (k != nullptr ? num_k_heads : 0);

  auto load_pos = [&](int dim_idx) -> double {
    const int64_t off = static_cast<int64_t>(dim_idx) * total_tokens + tok;
    if constexpr (kPosInt64) {
      return static_cast<double>(reinterpret_cast<const int64_t*>(pos_ids)[off]);
    } else {
      return static_cast<double>(reinterpret_cast<const int32_t*>(pos_ids)[off]);
    }
  };

  __shared__ float s_cos[128];
  __shared__ float s_sin[128];

  const double pos_t = load_pos(0);
  const double pos_h = load_pos(1);
  const double pos_w = load_pos(2);

  for (int32_t j = threadIdx.x; j < half_dim; j += blockDim.x) {
    double pos = pos_t;
    if (interleaved) {
      if ((j % 3) == 1 && j < sec1 * 3) {
        pos = pos_h;
      } else if ((j % 3) == 2 && j < sec2 * 3) {
        pos = pos_w;
      }
    } else {
      if (j < sec0) pos = pos_t;
      else if (j < sec0 + sec1) pos = pos_h;
      else pos = pos_w;
    }
    double inv_freq = 1.0 / pow(rope_theta, static_cast<double>(2 * j) / static_cast<double>(rotary_dim));
    float angle = static_cast<float>(pos * inv_freq);
    float c, s;
    __sincosf(angle, &s, &c);
    s_cos[j] = bf16_to_f32(f32_to_bf16(c));
    s_sin[j] = bf16_to_f32(f32_to_bf16(s));
  }
  __syncthreads();

  const int32_t work = total_heads * half_dim;
  for (int32_t idx = threadIdx.x; idx < work; idx += blockDim.x) {
    const int32_t h = idx / half_dim;
    const int32_t j = idx % half_dim;
    __nv_bfloat16* ptr = nullptr;
    if (h < num_q_heads) {
      ptr = q + (tok * num_q_heads + h) * head_dim;
    } else {
      int32_t kh = h - num_q_heads;
      ptr = k + (tok * num_k_heads + kh) * head_dim;
    }
    float x1 = bf16_to_f32(ptr[j]);
    float x2 = bf16_to_f32(ptr[j + half_dim]);
    float c = s_cos[j];
    float s = s_sin[j];
    ptr[j] = f32_to_bf16(x1 * c - x2 * s);
    ptr[j + half_dim] = f32_to_bf16(x2 * c + x1 * s);
  }
}

__global__ void apply_mrope_batched_bf16_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const int32_t* __restrict__ d_pos_ids_3d,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_start_pos_per_slot,
    const int32_t* __restrict__ d_mrope_delta_per_slot,
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_k_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    double rope_theta,
    bool interleaved,
    int32_t sec0,
    int32_t sec1,
    int32_t sec2) {
  const int32_t b = blockIdx.x;
  if (b >= batch_size) return;
  const int32_t half_dim = rotary_dim >> 1;
  const int32_t total_heads = num_q_heads + (k != nullptr ? num_k_heads : 0);

  double pos_t, pos_h, pos_w;
  if (d_pos_ids_3d != nullptr) {
    pos_t = static_cast<double>(d_pos_ids_3d[0 * batch_size + b]);
    pos_h = static_cast<double>(d_pos_ids_3d[1 * batch_size + b]);
    pos_w = static_cast<double>(d_pos_ids_3d[2 * batch_size + b]);
  } else {
    const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
    const int32_t delta = (d_mrope_delta_per_slot != nullptr) ? d_mrope_delta_per_slot[slot] : 0;
    const double p = static_cast<double>(d_start_pos_per_slot[slot] + delta);
    pos_t = p;
    pos_h = p;
    pos_w = p;
  }

  __shared__ float s_cos[128];
  __shared__ float s_sin[128];

  for (int32_t j = threadIdx.x; j < half_dim; j += blockDim.x) {
    double pos = pos_t;
    if (interleaved) {
      if ((j % 3) == 1 && j < sec1 * 3) {
        pos = pos_h;
      } else if ((j % 3) == 2 && j < sec2 * 3) {
        pos = pos_w;
      }
    } else {
      if (j < sec0) pos = pos_t;
      else if (j < sec0 + sec1) pos = pos_h;
      else pos = pos_w;
    }
    double inv_freq = 1.0 / pow(rope_theta, static_cast<double>(2 * j) / static_cast<double>(rotary_dim));
    float angle = static_cast<float>(pos * inv_freq);
    float c, s;
    __sincosf(angle, &s, &c);
    s_cos[j] = bf16_to_f32(f32_to_bf16(c));
    s_sin[j] = bf16_to_f32(f32_to_bf16(s));
  }
  __syncthreads();

  const int32_t work = total_heads * half_dim;
  for (int32_t idx = threadIdx.x; idx < work; idx += blockDim.x) {
    const int32_t h = idx / half_dim;
    const int32_t j = idx % half_dim;
    __nv_bfloat16* ptr = nullptr;
    if (h < num_q_heads) {
      ptr = q + (static_cast<int64_t>(b) * num_q_heads + h) * head_dim;
    } else {
      const int32_t kh = h - num_q_heads;
      ptr = k + (static_cast<int64_t>(b) * num_k_heads + kh) * head_dim;
    }
    float x1 = bf16_to_f32(ptr[j]);
    float x2 = bf16_to_f32(ptr[j + half_dim]);
    float c = s_cos[j];
    float s = s_sin[j];
    ptr[j] = f32_to_bf16(x1 * c - x2 * s);
    ptr[j + half_dim] = f32_to_bf16(x2 * c + x1 * s);
  }
}

// ===========================================================================
// 5. High-Bandwidth Batched (M=1..4) BF16 & W8A16 Dense Linear Kernels (sm_86)
//    Reads each weight row ONCE across all M=1..4 tokens (eliminates 4x MTP verify BW waste!)
//    and splits K across kWarpsPerRow warps in SMEM for small-N matrices (ZERO atomics!).
// ===========================================================================
template <int kM, int kWarpsPerRow>
__global__ void bf16_gemv_batched_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int32_t N,
    int32_t K) {
  constexpr int kWarpsPerBlk = 8;
  constexpr int kRowsPerBlk = kWarpsPerBlk / kWarpsPerRow;
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_in_blk = wid / kWarpsPerRow;
  const int32_t w_in_row = wid % kWarpsPerRow;
  const int32_t n = blockIdx.x * kRowsPerBlk + row_in_blk;
  if (n >= N) return;

  const __nv_bfloat16* b_row = B + static_cast<int64_t>(n) * K;
  float acc[kM];
  #pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  const int32_t vec_k = K >> 3;
  const uint4* b_vec = reinterpret_cast<const uint4*>(b_row);
  const int32_t stride = 32 * kWarpsPerRow;
  const int32_t start = w_in_row * 32 + lane;
  for (int32_t i = start; i < vec_k; i += stride) {
    uint4 bv = __ldg(&b_vec[i]);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    float2 fb0 = __bfloat1622float2(b2[0]);
    float2 fb1 = __bfloat1622float2(b2[1]);
    float2 fb2 = __bfloat1622float2(b2[2]);
    float2 fb3 = __bfloat1622float2(b2[3]);
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      uint4 av = reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m) * K)[i];
      const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
      float2 fa0 = __bfloat1622float2(a2[0]);
      float2 fa1 = __bfloat1622float2(a2[1]);
      float2 fa2 = __bfloat1622float2(a2[2]);
      float2 fa3 = __bfloat1622float2(a2[3]);
      acc[m] += fa0.x * fb0.x + fa0.y * fb0.y + fa1.x * fb1.x + fa1.y * fb1.y +
                fa2.x * fb2.x + fa2.y * fb2.y + fa3.x * fb3.x + fa3.y * fb3.y;
    }
  }
  for (int32_t i = (vec_k << 3) + start; i < K; i += stride) {
    float bv = bf16_to_f32(b_row[i]);
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      acc[m] += bf16_to_f32(A[static_cast<int64_t>(m) * K + i]) * bv;
    }
  }

  if constexpr (kWarpsPerRow == 1) {
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      float v = warp_reduce_sum(acc[m]);
      if (lane == 0) {
        if (bias) v += bf16_to_f32(bias[n]);
        C[static_cast<int64_t>(m) * N + n] = f32_to_bf16(v);
      }
    }
  } else {
    __shared__ float s_red[kRowsPerBlk][kWarpsPerRow][kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      float v = warp_reduce_sum(acc[m]);
      if (lane == 0) s_red[row_in_blk][w_in_row][m] = v;
    }
    __syncthreads();
    if (w_in_row == 0 && lane < kM) {
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarpsPerRow; ++w) sum += s_red[row_in_blk][w][lane];
      if (bias) sum += bf16_to_f32(bias[n]);
      C[static_cast<int64_t>(lane) * N + n] = f32_to_bf16(sum);
    }
  }
}

__global__ void bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int32_t M,
    int32_t N,
    int32_t K) {
  const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int32_t lane = threadIdx.x & 31;
  if (warp_id >= M * N) return;
  const int32_t m = warp_id / N;
  const int32_t n = warp_id % N;

  const __nv_bfloat16* a_row = A + static_cast<int64_t>(m) * K;
  const __nv_bfloat16* b_row = B + static_cast<int64_t>(n) * K;

  float acc = 0.0f;
  const int32_t vec_k = K >> 3;
  const uint4* a_vec = reinterpret_cast<const uint4*>(a_row);
  const uint4* b_vec = reinterpret_cast<const uint4*>(b_row);
  for (int32_t i = lane; i < vec_k; i += 32) {
    uint4 av = a_vec[i];
    uint4 bv = __ldg(&b_vec[i]);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 fa = __bfloat1622float2(a2[k]);
      float2 fb = __bfloat1622float2(b2[k]);
      acc += fa.x * fb.x + fa.y * fb.y;
    }
  }
  for (int32_t i = (vec_k << 3) + lane; i < K; i += 32) {
    acc += bf16_to_f32(a_row[i]) * bf16_to_f32(b_row[i]);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    if (bias) acc += bf16_to_f32(bias[n]);
    C[static_cast<int64_t>(m) * N + n] = f32_to_bf16(acc);
  }
}

__global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ C,
    const __nv_bfloat16* __restrict__ bias,
    int32_t M,
    int32_t N) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(M) * N;
  if (idx >= total) return;
  int32_t n = static_cast<int32_t>(idx % N);
  C[idx] = f32_to_bf16(bf16_to_f32(C[idx]) + bf16_to_f32(bias[n]));
}

template <int kM>
inline Status launch_bf16_gemv_batched(const __nv_bfloat16* A,
                                       const __nv_bfloat16* B,
                                       const __nv_bfloat16* bias,
                                       __nv_bfloat16* C,
                                       int32_t N,
                                       int32_t K,
                                       cudaStream_t stream) {
  if (N <= 64 && K >= 512) {
    // 8 warps/row = 1 CTA per output row (e.g. DeltaNet in_proj_a/b [16, 2048] -> 16 CTAs!)
    bf16_gemv_batched_kernel<kM, 8><<<N, 256, 0, stream>>>(A, B, bias, C, N, K);
  } else if (N <= 512 && K >= 1024) {
    // 2 warps/row = 4 rows/CTA (e.g. MoE router [256, 2048] -> 64 CTAs!)
    bf16_gemv_batched_kernel<kM, 2><<<(N + 3) / 4, 256, 0, stream>>>(A, B, bias, C, N, K);
  } else {
    bf16_gemv_batched_kernel<kM, 1><<<(N + 7) / 8, 256, 0, stream>>>(A, B, bias, C, N, K);
  }
  return cuda_status(cudaGetLastError(), "bf16_gemv_batched_kernel");
}

Status dense_bf16_linear(const __nv_bfloat16* A,
                         const __nv_bfloat16* B,
                         const __nv_bfloat16* bias,
                         __nv_bfloat16* C,
                         int32_t M,
                         int32_t N,
                         int32_t K,
                         bool use_fp16_acc,
                         int device_id,
                         cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return Status::ok();
  if (M == 1) return launch_bf16_gemv_batched<1>(A, B, bias, C, N, K, stream);
  if (M == 2) return launch_bf16_gemv_batched<2>(A, B, bias, C, N, K, stream);
  if (M == 3) return launch_bf16_gemv_batched<3>(A, B, bias, C, N, K, stream);
  if (M == 4) return launch_bf16_gemv_batched<4>(A, B, bias, C, N, K, stream);
  if (M <= 8 && N <= 256) {
    const int threads = 256;
    const int warps_per_blk = threads / 32;
    const int blocks = (M * N + warps_per_blk - 1) / warps_per_blk;
    bf16_gemv_kernel<<<blocks, threads, 0, stream>>>(A, B, bias, C, M, N, K);
    return cuda_status(cudaGetLastError(), "bf16_gemv_kernel");
  }
  cublasHandle_t handle = get_cublas_handle(device_id);
  if (!handle) return Status::error("Failed to obtain cuBLAS handle");
  AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  (void)use_fp16_acc;
  AIT_CUBLAS_CHECK(cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N,
      N, M, K,
      &alpha,
      B, CUDA_R_16BF, K,
      A, CUDA_R_16BF, K,
      &beta,
      C, CUDA_R_16BF, N,
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  if (bias != nullptr) {
    const int64_t total = static_cast<int64_t>(M) * N;
    add_bias_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(C, bias, M, N);
    return cuda_status(cudaGetLastError(), "add_bias_bf16_kernel");
  }
  return Status::ok();
}

// High-Bandwidth Batched W8A16 GEMV (M=1..4): reads W ONCE across all kM tokens, hoisted group scales,
// 1 KiB SMEM FP8 LUT, and kWarpsPerRow SMEM Split-K for small-N saturation (ZERO atomics!).
template <bool kIsFp8, int kM, int kWarpsPerRow, bool kScaleSilu>
__global__ void w8a16_gemv_batched_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scales,
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int32_t N,
    int32_t K,
    int32_t group_size,
    float inv_scale) {
  constexpr int kWarpsPerBlk = 8;
  constexpr int kRowsPerBlk = kWarpsPerBlk / kWarpsPerRow;

  __shared__ float s_fp8_lut[kIsFp8 ? 256 : 1];
  if constexpr (kIsFp8) {
    s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();
  }

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_in_blk = wid / kWarpsPerRow;
  const int32_t w_in_row = wid % kWarpsPerRow;
  const int32_t n = blockIdx.x * kRowsPerBlk + row_in_blk;
  if (n >= N) return;

  const uint8_t* w_row = W + static_cast<int64_t>(n) * K;
  const bool per_channel = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_channel ? 1 : (K / group_size);
  const float ch_scale = per_channel ? load_scale_f32(scales, n, scale_dtype) : 1.0f;

  float acc[kM];
  #pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  const int32_t stride = 32 * kWarpsPerRow;
  const int32_t start = w_in_row * 32 + lane;

  if ((K & 15) == 0 && (per_channel || (group_size & 15) == 0)) {
    const int32_t vec16_k = K >> 4;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    int32_t cached_grp = -1;
    float s = ch_scale;

    for (int32_t i = start; i < vec16_k; i += stride) {
      if (!per_channel) {
        int32_t grp = (i << 4) / group_size;
        if (grp != cached_grp) {
          cached_grp = grp;
          s = load_scale_f32(scales, static_cast<int64_t>(n) * num_groups + grp, scale_dtype);
        }
      }
      uint4 wv = __ldg(&w_vec[i]);
      const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
      float wf[16];
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        wf[k] = kIsFp8 ? s_fp8_lut[wb[k]] : static_cast<float>(static_cast<int8_t>(wb[k]));
      }
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4* a_vec = reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m) * K);
        uint4 av0 = a_vec[2 * i];
        uint4 av1 = a_vec[2 * i + 1];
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
        acc[m] += loc * s;
      }
    }
  } else {
    for (int32_t k = start; k < K; k += stride) {
      float s = per_channel
                    ? ch_scale
                    : load_scale_f32(scales, static_cast<int64_t>(n) * num_groups + (k / group_size),
                                     scale_dtype);
      float wv = (kIsFp8 ? s_fp8_lut[w_row[k]] : static_cast<float>(static_cast<int8_t>(w_row[k]))) * s;
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        acc[m] += bf16_to_f32(A[static_cast<int64_t>(m) * K + k]) * wv;
      }
    }
  }

  auto finalize_val = [&](float v) -> __nv_bfloat16 {
    if (bias) v += bf16_to_f32(bias[n]);
    if constexpr (kScaleSilu) {
      v = silu_f32(bf16_to_f32(f32_to_bf16(v)) * inv_scale);
    }
    return f32_to_bf16(v);
  };

  if constexpr (kWarpsPerRow == 1) {
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      float v = warp_reduce_sum(acc[m]);
      if (lane == 0) C[static_cast<int64_t>(m) * N + n] = finalize_val(v);
    }
  } else {
    __shared__ float s_red[kRowsPerBlk][kWarpsPerRow][kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      float v = warp_reduce_sum(acc[m]);
      if (lane == 0) s_red[row_in_blk][w_in_row][m] = v;
    }
    __syncthreads();
    if (w_in_row == 0 && lane < kM) {
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarpsPerRow; ++w) sum += s_red[row_in_blk][w][lane];
      C[static_cast<int64_t>(lane) * N + n] = finalize_val(sum);
    }
  }
}

template <bool kIsFp8>
__global__ void w8a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scales,
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int32_t lane = threadIdx.x & 31;
  if (warp_id >= M * N) return;
  const int32_t m = warp_id / N;
  const int32_t n = warp_id % N;

  const __nv_bfloat16* a_row = A + static_cast<int64_t>(m) * K;
  const uint8_t* w_row = W + static_cast<int64_t>(n) * K;
  const bool per_channel = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_channel ? 1 : (K / group_size);
  const float ch_scale = per_channel ? load_scale_f32(scales, n, scale_dtype) : 1.0f;

  float acc = 0.0f;
  if ((K & 15) == 0 && (per_channel || (group_size & 15) == 0)) {
    const int32_t vec16_k = K >> 4;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    const uint4* a_vec = reinterpret_cast<const uint4*>(a_row);
    for (int32_t i = lane; i < vec16_k; i += 32) {
      uint4 wv = w_vec[i];
      uint4 av0 = a_vec[2 * i];
      uint4 av1 = a_vec[2 * i + 1];
      const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
      const __nv_bfloat16* ab0 = reinterpret_cast<const __nv_bfloat16*>(&av0);
      const __nv_bfloat16* ab1 = reinterpret_cast<const __nv_bfloat16*>(&av1);
      float s = per_channel
                    ? ch_scale
                    : load_scale_f32(scales, static_cast<int64_t>(n) * num_groups + ((i << 4) / group_size),
                                     scale_dtype);
      float local = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        float w0 = kIsFp8 ? fp8_e4m3_u8_to_f32(wb[k])
                          : static_cast<float>(static_cast<int8_t>(wb[k]));
        float w1 = kIsFp8 ? fp8_e4m3_u8_to_f32(wb[k + 8])
                          : static_cast<float>(static_cast<int8_t>(wb[k + 8]));
        local += bf16_to_f32(ab0[k]) * w0 + bf16_to_f32(ab1[k]) * w1;
      }
      acc += local * s;
    }
  } else {
    for (int32_t k = lane; k < K; k += 32) {
      float s = per_channel
                    ? ch_scale
                    : load_scale_f32(scales, static_cast<int64_t>(n) * num_groups + (k / group_size),
                                     scale_dtype);
      float wv = kIsFp8 ? fp8_e4m3_u8_to_f32(w_row[k])
                        : static_cast<float>(static_cast<int8_t>(w_row[k]));
      acc += bf16_to_f32(a_row[k]) * (wv * s);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    if (bias) acc += bf16_to_f32(bias[n]);
    C[static_cast<int64_t>(m) * N + n] = f32_to_bf16(acc);
  }
}

template <bool kIsFp8, bool kOutFp16>
__global__ void dequant_w8_strip_kernel(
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
  const bool per_channel = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_channel ? 1 : (K / group_size);
  const float s = per_channel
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

__global__ void convert_bf16_to_fp16_kernel(const __nv_bfloat16* __restrict__ in,
                                            __half* __restrict__ out,
                                            int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = __float2half(__bfloat162float(in[idx]));
}

__global__ void convert_fp16_to_bf16_bias_kernel(const __half* __restrict__ in,
                                                 const __nv_bfloat16* __restrict__ bias,
                                                 __nv_bfloat16* __restrict__ out,
                                                 int32_t M,
                                                 int32_t N,
                                                 int32_t n_start,
                                                 int32_t n_strip) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = static_cast<int64_t>(M) * n_strip;
  if (idx >= total) return;
  int32_t m = static_cast<int32_t>(idx / n_strip);
  int32_t ln = static_cast<int32_t>(idx % n_strip);
  int32_t gn = n_start + ln;
  float v = __half2float(in[idx]);
  if (bias) v += bf16_to_f32(bias[gn]);
  out[static_cast<int64_t>(m) * N + gn] = f32_to_bf16(v);
}

template <bool kIsFp8>
__global__ void w8a16_tiled_gemm_fallback_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scales,
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  constexpr int kTile = 16;
  __shared__ float sA[kTile][kTile];
  __shared__ float sB[kTile][kTile];
  const int row = blockIdx.y * kTile + threadIdx.y;
  const int col = blockIdx.x * kTile + threadIdx.x;
  const bool per_channel = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_channel ? 1 : (K / group_size);

  float acc = 0.0f;
  for (int k0 = 0; k0 < K; k0 += kTile) {
    int ak = k0 + threadIdx.x;
    sA[threadIdx.y][threadIdx.x] =
        (row < M && ak < K) ? bf16_to_f32(A[static_cast<int64_t>(row) * K + ak]) : 0.0f;
    int bk = k0 + threadIdx.y;
    float bv = 0.0f;
    if (col < N && bk < K) {
      uint8_t raw = W[static_cast<int64_t>(col) * K + bk];
      float s = per_channel
                    ? load_scale_f32(scales, col, scale_dtype)
                    : load_scale_f32(scales, static_cast<int64_t>(col) * num_groups + (bk / group_size),
                                     scale_dtype);
      bv = (kIsFp8 ? fp8_e4m3_u8_to_f32(raw) : static_cast<float>(static_cast<int8_t>(raw))) * s;
    }
    sB[threadIdx.y][threadIdx.x] = bv;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < kTile; ++i) {
      acc += sA[threadIdx.y][i] * sB[i][threadIdx.x];
    }
    __syncthreads();
  }
  if (row < M && col < N) {
    if (bias) acc += bf16_to_f32(bias[col]);
    C[static_cast<int64_t>(row) * N + col] = f32_to_bf16(acc);
  }
}

Status w8a16_linear(const TensorView& input,
                    const QuantLinearDesc& weight,
                    TensorView& output,
                    bool use_fp16_acc,
                    void* workspace,
                    size_t workspace_bytes,
                    cudaStream_t stream) {
  const int32_t M = static_cast<int32_t>(tensor_rows(input));
  const int32_t K = weight.in_features;
  const int32_t N = weight.out_features;
  if (M == 0 || N == 0 || K == 0) return Status::ok();

  const bool is_fp8 = (weight.qweight.dtype == DType::FP8_E4M3);
  const int32_t gsize = (weight.scheme == QuantScheme::W8A16_PerChannel) ? -1 : weight.group_size;
  const __nv_bfloat16* A = input.as<__nv_bfloat16>();
  const uint8_t* W = weight.qweight.as<uint8_t>();
  const __nv_bfloat16* bias = weight.bias.empty() ? nullptr : weight.bias.as<__nv_bfloat16>();
  __nv_bfloat16* C = output.as<__nv_bfloat16>();

  if (M >= 1 && M <= 4) {
    auto dispatch_m = [&]<int kM>() -> Status {
      if (N <= 512 && K >= 1024) {
        // 4 warps/row = 2 rows/CTA -> 128 CTAs for N=256 (saturates all 28 SMs!)
        int blocks = (N + 1) / 2;
        if (is_fp8) {
          w8a16_gemv_batched_kernel<true, kM, 4, false><<<blocks, 256, 0, stream>>>(
              A, W, weight.scales.data, weight.scales.dtype, bias, C, N, K, gsize, 1.0f);
        } else {
          w8a16_gemv_batched_kernel<false, kM, 4, false><<<blocks, 256, 0, stream>>>(
              A, W, weight.scales.data, weight.scales.dtype, bias, C, N, K, gsize, 1.0f);
        }
      } else {
        int blocks = (N + 7) / 8;
        if (is_fp8) {
          w8a16_gemv_batched_kernel<true, kM, 1, false><<<blocks, 256, 0, stream>>>(
              A, W, weight.scales.data, weight.scales.dtype, bias, C, N, K, gsize, 1.0f);
        } else {
          w8a16_gemv_batched_kernel<false, kM, 1, false><<<blocks, 256, 0, stream>>>(
              A, W, weight.scales.data, weight.scales.dtype, bias, C, N, K, gsize, 1.0f);
        }
      }
      return cuda_status(cudaGetLastError(), "w8a16_gemv_batched_kernel");
    };
    if (M == 1) return dispatch_m.template operator()<1>();
    if (M == 2) return dispatch_m.template operator()<2>();
    if (M == 3) return dispatch_m.template operator()<3>();
    return dispatch_m.template operator()<4>();
  }

  if (M <= 8) {
    const int threads = 256;
    const int warps_per_blk = threads / 32;
    const int blocks = (M * N + warps_per_blk - 1) / warps_per_blk;
    if (is_fp8) {
      w8a16_gemv_kernel<true><<<blocks, threads, 0, stream>>>(
          A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
    } else {
      w8a16_gemv_kernel<false><<<blocks, threads, 0, stream>>>(
          A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
    }
    return cuda_status(cudaGetLastError(), "w8a16_gemv_kernel");
  }

  const size_t min_strip_bytes = static_cast<size_t>(256) * K * 2;
  if (workspace != nullptr && workspace_bytes >= min_strip_bytes) {
    cublasHandle_t handle = get_cublas_handle(input.device_id);
    AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));

    if (use_fp16_acc) {
      size_t a_fp16_bytes = (static_cast<size_t>(M) * K * 2 + 255ULL) & ~255ULL;
      if (workspace_bytes > a_fp16_bytes + static_cast<size_t>(256) * (K + M) * 2) {
        __half* a_fp16 = reinterpret_cast<__half*>(workspace);
        uint8_t* rem = reinterpret_cast<uint8_t*>(workspace) + a_fp16_bytes;
        size_t rem_bytes = workspace_bytes - a_fp16_bytes;
        int32_t max_strip = static_cast<int32_t>(rem_bytes / (static_cast<size_t>(K + M) * 2 + 256));
        max_strip = std::min(N, std::max(64, max_strip & ~63));

        int64_t a_numel = static_cast<int64_t>(M) * K;
        convert_bf16_to_fp16_kernel<<<static_cast<int>((a_numel + 255) / 256), 256, 0, stream>>>(A, a_fp16, a_numel);

        __half* w_strip = reinterpret_cast<__half*>(rem);
        size_t w_strip_bytes = (static_cast<size_t>(max_strip) * K * 2 + 255ULL) & ~255ULL;
        __half* c_strip = reinterpret_cast<__half*>(rem + w_strip_bytes);

        const __half alpha_h = __float2half(1.0f);
        const __half beta_h = __float2half(0.0f);
        for (int32_t n0 = 0; n0 < N; n0 += max_strip) {
          int32_t ns = std::min(max_strip, N - n0);
          int64_t w_numel = static_cast<int64_t>(ns) * K;
          if (is_fp8) {
            dequant_w8_strip_kernel<true, true><<<static_cast<int>((w_numel + 255) / 256), 256, 0, stream>>>(
                W, weight.scales.data, weight.scales.dtype, w_strip, n0, ns, K, gsize);
          } else {
            dequant_w8_strip_kernel<false, true><<<static_cast<int>((w_numel + 255) / 256), 256, 0, stream>>>(
                W, weight.scales.data, weight.scales.dtype, w_strip, n0, ns, K, gsize);
          }
          AIT_CUBLAS_CHECK(cublasGemmEx(
              handle, CUBLAS_OP_T, CUBLAS_OP_N,
              ns, M, K,
              &alpha_h,
              w_strip, CUDA_R_16F, K,
              a_fp16, CUDA_R_16F, K,
              &beta_h,
              c_strip, CUDA_R_16F, ns,
              CUBLAS_COMPUTE_16F,
              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
          int64_t c_numel = static_cast<int64_t>(M) * ns;
          convert_fp16_to_bf16_bias_kernel<<<static_cast<int>((c_numel + 255) / 256), 256, 0, stream>>>(
              c_strip, bias, C, M, N, n0, ns);
        }
        return cuda_status(cudaGetLastError(), "w8a16_fp16acc_gemm");
      }
    }

    int32_t max_strip = static_cast<int32_t>(workspace_bytes / (static_cast<size_t>(K) * 2));
    max_strip = std::min(N, std::max(64, max_strip & ~63));
    __nv_bfloat16* w_strip = reinterpret_cast<__nv_bfloat16*>(workspace);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (int32_t n0 = 0; n0 < N; n0 += max_strip) {
      int32_t ns = std::min(max_strip, N - n0);
      int64_t w_numel = static_cast<int64_t>(ns) * K;
      if (is_fp8) {
        dequant_w8_strip_kernel<true, false><<<static_cast<int>((w_numel + 255) / 256), 256, 0, stream>>>(
            W, weight.scales.data, weight.scales.dtype, w_strip, n0, ns, K, gsize);
      } else {
        dequant_w8_strip_kernel<false, false><<<static_cast<int>((w_numel + 255) / 256), 256, 0, stream>>>(
            W, weight.scales.data, weight.scales.dtype, w_strip, n0, ns, K, gsize);
      }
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
      int64_t total = static_cast<int64_t>(M) * N;
      add_bias_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(C, bias, M, N);
    }
    return cuda_status(cudaGetLastError(), "w8a16_bf16_gemm");
  }

  dim3 block(16, 16);
  dim3 grid((N + 15) / 16, (M + 15) / 16);
  if (is_fp8) {
    w8a16_tiled_gemm_fallback_kernel<true><<<grid, block, 0, stream>>>(
        A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
  } else {
    w8a16_tiled_gemm_fallback_kernel<false><<<grid, block, 0, stream>>>(
        A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
  }
  return cuda_status(cudaGetLastError(), "w8a16_tiled_gemm_fallback_kernel");
}

// ===========================================================================
// 6. 4-Stream Hyper-Connections (HC-4) & MTP Input Fusion Kernels
// ===========================================================================
// Fused GroupedRMSNorm_1p(hc_in, group=2048) + block_inject_weight[4, 8192] dot product!
// 1 CTA of 512 threads per token: keeps h_norm[8192] in 16 KiB SMEM -> ZERO HBM re-read for inject!
template <bool kOutFp32, bool kWeightFp32>
__global__ void hc_norm_and_inject_fused_kernel(
    const __nv_bfloat16* __restrict__ hc_in,       // [T, 8192]
    const void* __restrict__ hc_norm_w,            // [8192]
    const __nv_bfloat16* __restrict__ inj_weight,  // optional [4, 8192]
    __nv_bfloat16* __restrict__ h_norm_out,        // [T, 8192]
    void* __restrict__ inj_out,                    // optional [T, 4]
    float eps,
    int32_t hc_count,
    int32_t H) {
  const int32_t t = blockIdx.x;
  const int32_t hc_dim = hc_count * H;  // 8192
  const int32_t wid = threadIdx.x >> 5; // 0..15
  const int32_t lane = threadIdx.x & 31;
  // 4 warps (128 threads) per stream group s = 0..3
  const int32_t s = wid >> 2;           // 0..3
  const int32_t sw = wid & 3;           // 0..3
  const int32_t stid = sw * 32 + lane;  // 0..127

  __shared__ __nv_bfloat16 s_hn[8192];
  __shared__ float s_wsum[4][4];

  const __nv_bfloat16* x_row = hc_in + static_cast<int64_t>(t) * hc_dim;
  __nv_bfloat16* out_row = h_norm_out + static_cast<int64_t>(t) * hc_dim;

  // Step 1: 4 streams compute GroupedRMSNorm_1p concurrently in 128 threads/stream (vec8 = 256 chunks!)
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

  float total_sq = s_wsum[s][0] + s_wsum[s][1] + s_wsum[s][2] + s_wsum[s][3];
  float inv_rms = rsqrtf(total_sq / static_cast<float>(H) + eps);

  uint4* ov = reinterpret_cast<uint4*>(out_row + s * H);
  uint4* sv = reinterpret_cast<uint4*>(s_hn + s * H);
  const int32_t w_base = s * H;
  for (int32_t i = stid; i < vec_h; i += 128) {
    uint4 v = xv[i];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 res;
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
    const int32_t d0 = w_base + (i << 3);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 f = __bfloat1622float2(b2[p]);
      float w0 = 1.0f + (kWeightFp32 ? reinterpret_cast<const float*>(hc_norm_w)[d0 + 2 * p]
                                     : bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(hc_norm_w)[d0 + 2 * p]));
      float w1 = 1.0f + (kWeightFp32 ? reinterpret_cast<const float*>(hc_norm_w)[d0 + 2 * p + 1]
                                     : bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(hc_norm_w)[d0 + 2 * p + 1]));
      r2[p] = __floats2bfloat162_rn(f.x * inv_rms * w0, f.y * inv_rms * w1);
    }
    ov[i] = res;
    sv[i] = res;
  }
  __syncthreads();

  // Step 2: Compute all 4 block_inject_weight dot products directly from SMEM s_hn[8192]!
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
      float tot = s_wsum[s][0] + s_wsum[s][1] + s_wsum[s][2] + s_wsum[s][3];
      float val = 2.0f * sigmoid_f32(tot / static_cast<float>(hc_count));
      int64_t idx = static_cast<int64_t>(t) * hc_count + s;
      if constexpr (kOutFp32) {
        reinterpret_cast<float*>(inj_out)[idx] = val;
      } else {
        reinterpret_cast<__nv_bfloat16*>(inj_out)[idx] = f32_to_bf16(val);
      }
    }
  }
}

// Fused W8A16 HC-4 Up Projection + Sigmoid*H_norm + Stream Mean (M = 1..4, ZERO HBM up[8192] buf!)
template <int kM>
__global__ void w8a16_hc_up_mix_reduce_kernel(
    const __nv_bfloat16* __restrict__ down_bf16,   // [kM, K] (K=256)
    const int8_t* __restrict__ W_up,               // [hc_count*H, K] INT8
    const void* __restrict__ scales,               // [hc_count*H, K/g]
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ h_norm,      // [kM, hc_count*H]
    __nv_bfloat16* __restrict__ blk_out,           // [kM, H]
    int32_t hc_count,
    int32_t H,
    int32_t K,
    int32_t group_size) {
  // 256 threads/CTA: 16 rows of d per CTA (16 threads per row d, each thread does 16 elements of K=256!)
  __shared__ __nv_bfloat16 s_down[kM][512];
  for (int32_t i = threadIdx.x; i < kM * K; i += blockDim.x) {
    s_down[i / K][i % K] = down_bf16[i];
  }
  __syncthreads();

  const int32_t sub_lane = threadIdx.x & 15;       // 0..15 (16 lanes cooperate on K=256 -> 1 uint4/lane!)
  const int32_t row_in_blk = threadIdx.x >> 4;     // 0..15
  const int32_t d = blockIdx.x * 16 + row_in_blk;
  if (d >= H) return;

  const uint32_t lane_mask = 0xffffu << (((threadIdx.x & 31) >> 4) * 16);
  const bool per_ch = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_ch ? 1 : (K / group_size);
  const int32_t vec16_k = K >> 4;                  // 16 for K=256
  const int32_t hc_dim = hc_count * H;

  float mix_acc[kM];
  #pragma unroll
  for (int m = 0; m < kM; ++m) mix_acc[m] = 0.0f;

  for (int32_t s = 0; s < hc_count; ++s) {
    const int32_t gn = s * H + d;
    const uint4* w_vec = reinterpret_cast<const uint4*>(W_up + static_cast<int64_t>(gn) * K);
    float up_acc[kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) up_acc[m] = 0.0f;

    for (int32_t i = sub_lane; i < vec16_k; i += 16) {
      uint4 wv = __ldg(&w_vec[i]);
      const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
      const int32_t grp = per_ch ? 0 : ((i << 4) / group_size);
      const float sc = load_scale_f32(scales, static_cast<int64_t>(gn) * num_groups + grp, scale_dtype);
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4* a_vec = reinterpret_cast<const uint4*>(&s_down[m][0]);
        uint4 av0 = a_vec[2 * i];
        uint4 av1 = a_vec[2 * i + 1];
        const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
        const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
        float loc = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 fa0 = __bfloat1622float2(ab0[p]);
          float2 fa1 = __bfloat1622float2(ab1[p]);
          loc += fa0.x * float(wb[2 * p]) + fa0.y * float(wb[2 * p + 1]) +
                 fa1.x * float(wb[8 + 2 * p]) + fa1.y * float(wb[8 + 2 * p + 1]);
        }
        up_acc[m] += loc * sc;
      }
    }
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      float v = up_acc[m];
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(lane_mask, v, off);
      if (sub_lane == 0) {
        float gate = sigmoid_f32(bf16_to_f32(f32_to_bf16(v)));
        float hn = bf16_to_f32(h_norm[static_cast<int64_t>(m) * hc_dim + gn]);
        mix_acc[m] += gate * hn;
      }
    }
  }

  if (sub_lane == 0) {
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      blk_out[static_cast<int64_t>(m) * H + d] = f32_to_bf16(mix_acc[m] * inv_hc);
    }
  }
}

__global__ void scale_silu_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ data,
    int64_t n,
    float inv_hc_count) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float v = bf16_to_f32(data[idx]) * inv_hc_count;
  data[idx] = f32_to_bf16(silu_f32(v));
}

__global__ void hc_mix_reduce_bf16_kernel(
    const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ h_norm,
    __nv_bfloat16* __restrict__ out,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_size) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_tokens) * hidden_size;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / hidden_size);
  const int32_t d = static_cast<int32_t>(idx % hidden_size);
  const int64_t tok_base = static_cast<int64_t>(t) * hc_count * hidden_size;

  float acc = 0.0f;
  for (int32_t s = 0; s < hc_count; ++s) {
    int64_t off = tok_base + static_cast<int64_t>(s) * hidden_size + d;
    float m = sigmoid_f32(bf16_to_f32(up[off]));
    float hn = bf16_to_f32(h_norm[off]);
    acc += m * hn;
  }
  out[idx] = f32_to_bf16(acc / static_cast<float>(hc_count));
}

template <bool kOutFp32>
__global__ void hc_compute_inject_kernel(
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ inject_weight,
    void* __restrict__ inj_out,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hc_dim) {
  const int32_t pair = blockIdx.x;
  const int32_t t = pair / hc_count;
  const int32_t s = pair % hc_count;
  if (t >= num_tokens) return;

  const __nv_bfloat16* h_row = h_norm + static_cast<int64_t>(t) * hc_dim;
  const __nv_bfloat16* w_row = inject_weight + static_cast<int64_t>(s) * hc_dim;

  float dot = 0.0f;
  const int32_t vec_n = hc_dim >> 3;
  const uint4* hv = reinterpret_cast<const uint4*>(h_row);
  const uint4* wv = reinterpret_cast<const uint4*>(w_row);
  for (int32_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
    uint4 a = hv[i];
    uint4 b = wv[i];
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 fa = __bfloat1622float2(a2[k]);
      float2 fb = __bfloat1622float2(b2[k]);
      dot += fa.x * fb.x + fa.y * fb.y;
    }
  }
  dot = block_reduce_sum<256>(dot);
  if (threadIdx.x == 0) {
    float val = 2.0f * sigmoid_f32(dot / static_cast<float>(hc_count));
    int64_t out_idx = static_cast<int64_t>(t) * hc_count + s;
    if constexpr (kOutFp32) {
      reinterpret_cast<float*>(inj_out)[out_idx] = val;
    } else {
      reinterpret_cast<__nv_bfloat16*>(inj_out)[out_idx] = f32_to_bf16(val);
    }
  }
}

template <bool kInjFp32>
__global__ void hc_post_inject_bf16_kernel(
    const __nv_bfloat16* __restrict__ block_out,
    const void* __restrict__ inj_weights,
    __nv_bfloat16* __restrict__ hc_stream,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_size) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_tokens) * hc_count * hidden_size;
  if (idx >= total) return;
  const int32_t d = static_cast<int32_t>(idx % hidden_size);
  const int64_t ts = idx / hidden_size;
  const int32_t s = static_cast<int32_t>(ts % hc_count);
  const int32_t t = static_cast<int32_t>(ts / hc_count);

  float y = bf16_to_f32(block_out[static_cast<int64_t>(t) * hidden_size + d]);
  float w = kInjFp32 ? reinterpret_cast<const float*>(inj_weights)[static_cast<int64_t>(t) * hc_count + s]
                     : bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(inj_weights)[static_cast<int64_t>(t) * hc_count + s]);
  float cur = bf16_to_f32(hc_stream[idx]);
  hc_stream[idx] = f32_to_bf16(cur + y * w);
}

// out[t, s, d] = e[t, d] + h[t, s, d]
__global__ void mtp_add_embed_streams_kernel(
    const __nv_bfloat16* __restrict__ e_proj,   // [T, H]
    const __nv_bfloat16* __restrict__ h_proj,   // [T, hc_count, H]
    __nv_bfloat16* __restrict__ out_hc,         // [T, hc_count, H]
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_size) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_tokens) * hc_count * hidden_size;
  if (idx >= total) return;
  const int32_t d = static_cast<int32_t>(idx % hidden_size);
  const int32_t t = static_cast<int32_t>((idx / hidden_size) / hc_count);
  float ev = bf16_to_f32(e_proj[static_cast<int64_t>(t) * hidden_size + d]);
  float hv = bf16_to_f32(h_proj[idx]);
  out_hc[idx] = f32_to_bf16(ev + hv);
}

// ===========================================================================
// 7. Layer-1 PLE / Engram Gating + Dilated Causal Conv1D (k=4, dilation=3)
// ===========================================================================
__global__ void ple_signed_sqrt_gate_kernel(
    const __nv_bfloat16* __restrict__ K_norm,
    const __nv_bfloat16* __restrict__ Q_norm,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ gv_out,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_size) {
  const int32_t pair = blockIdx.x;
  const int32_t t = pair / hc_count;
  const int32_t s = pair % hc_count;
  if (t >= num_tokens) return;

  const int64_t ks_off = (static_cast<int64_t>(t) * hc_count + s) * hidden_size;
  const int64_t v_off = static_cast<int64_t>(t) * hidden_size;

  float dot = 0.0f;
  for (int32_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    dot += bf16_to_f32(K_norm[ks_off + d]) * bf16_to_f32(Q_norm[ks_off + d]);
  }
  dot = block_reduce_sum<256>(dot);

  float g = dot * rsqrtf(static_cast<float>(hidden_size));
  float sign_g = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
  float g_signed = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sign_g;
  float sig_g = sigmoid_f32(g_signed);

  for (int32_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    gv_out[ks_off + d] = f32_to_bf16(sig_g * bf16_to_f32(V[v_off + d]));
  }
}

__global__ void ple_dilated_conv1d_combine_kernel(
    const __nv_bfloat16* __restrict__ H_in,
    const __nv_bfloat16* __restrict__ gv,
    const __nv_bfloat16* __restrict__ gv_norm,
    const __nv_bfloat16* __restrict__ conv_weight,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ H_out,
    int32_t batch_size,
    int32_t seq_len,
    int32_t channels,
    int32_t kernel_size,
    int32_t dilation) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_bc = static_cast<int64_t>(batch_size) * channels;
  if (idx >= total_bc) return;

  const int32_t b = static_cast<int32_t>(idx / channels);
  const int32_t c = static_cast<int32_t>(idx % channels);
  const int32_t state_len = (kernel_size - 1) * dilation;  // 9

  float w[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    w[k] = (k < kernel_size) ? bf16_to_f32(conv_weight[static_cast<int64_t>(c) * kernel_size + k]) : 0.0f;
  }

  __nv_bfloat16* st_ptr = conv_state + (static_cast<int64_t>(b) * channels + c) * state_len;
  float old_state[16];
  for (int i = 0; i < state_len && i < 16; ++i) {
    old_state[i] = bf16_to_f32(st_ptr[i]);
  }

  const int64_t b_base = static_cast<int64_t>(b) * seq_len * channels;
  auto read_u = [&](int32_t t_rel) -> float {
    if (t_rel < 0) {
      int32_t si = state_len + t_rel;
      return (si >= 0 && si < state_len) ? old_state[si] : 0.0f;
    }
    return bf16_to_f32(gv_norm[b_base + static_cast<int64_t>(t_rel) * channels + c]);
  };

  for (int32_t t = 0; t < seq_len; ++t) {
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (k < kernel_size) {
        int32_t src_t = t - (kernel_size - 1 - k) * dilation;
        acc += read_u(src_t) * w[k];
      }
    }
    float conv_bf16 = bf16_to_f32(f32_to_bf16(acc));
    float conv_act = silu_f32(conv_bf16);
    int64_t off = b_base + static_cast<int64_t>(t) * channels + c;
    float res = bf16_to_f32(H_in[off]) + bf16_to_f32(gv[off]) + conv_act;
    H_out[off] = f32_to_bf16(res);
  }

  for (int i = 0; i < state_len; ++i) {
    int32_t src_t = seq_len - state_len + i;
    st_ptr[i] = f32_to_bf16(read_u(src_t));
  }
}

// Batched 1-step-per-slot Layer-1 PLE dilated causal conv1d + residual combine (CUDA Graph capturable).
// Updates ONLY conv_states_pool[slot] for active slots in d_slot_ids[0..batch_size-1].
__global__ void ple_dilated_conv1d_combine_batched_kernel(
    const __nv_bfloat16* __restrict__ H_in,         // [B, channels]
    const __nv_bfloat16* __restrict__ gv,           // [B, channels]
    const __nv_bfloat16* __restrict__ gv_norm,      // [B, channels]
    const __nv_bfloat16* __restrict__ conv_weight,  // [channels, kernel_size]
    __nv_bfloat16* __restrict__ conv_states_pool,   // [max_slots, channels, state_len]
    const int32_t* __restrict__ d_slot_ids,         // optional [B]
    __nv_bfloat16* __restrict__ H_out,              // [B, channels]
    int32_t batch_size,
    int32_t max_slots,
    int32_t channels,
    int32_t kernel_size,
    int32_t dilation) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_bc = static_cast<int64_t>(batch_size) * channels;
  if (idx >= total_bc) return;

  const int32_t b = static_cast<int32_t>(idx / channels);
  const int32_t c = static_cast<int32_t>(idx % channels);
  const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
  if (slot < 0 || slot >= max_slots) return;

  const int32_t state_len = (kernel_size - 1) * dilation;  // 9 for k=4, d=3
  __nv_bfloat16* st_ptr =
      conv_states_pool + (static_cast<int64_t>(slot) * channels + c) * state_len;

  __nv_bfloat16 old_bf16[16];
  for (int32_t i = 0; i < state_len && i < 16; ++i) {
    old_bf16[i] = st_ptr[i];
  }

  const __nv_bfloat16 u_cur_bf16 = gv_norm[idx];
  const float u_cur = bf16_to_f32(u_cur_bf16);

  float acc = 0.0f;
  #pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    if (k < kernel_size) {
      const float wk = bf16_to_f32(conv_weight[static_cast<int64_t>(c) * kernel_size + k]);
      const int32_t src_t = -(kernel_size - 1 - k) * dilation;
      float uv = u_cur;
      if (src_t < 0) {
        const int32_t si = state_len + src_t;
        uv = (si >= 0 && si < state_len && si < 16) ? bf16_to_f32(old_bf16[si]) : 0.0f;
      }
      acc += uv * wk;
    }
  }

  const float conv_bf16 = bf16_to_f32(f32_to_bf16(acc));
  const float conv_act = silu_f32(conv_bf16);
  const float res = bf16_to_f32(H_in[idx]) + bf16_to_f32(gv[idx]) + conv_act;
  H_out[idx] = f32_to_bf16(res);

  if (state_len > 0) {
    for (int32_t i = 0; i + 1 < state_len && i + 1 < 16; ++i) {
      st_ptr[i] = old_bf16[i + 1];
    }
    st_ptr[state_len - 1] = u_cur_bf16;
  }
}

// Per-device static scratch for high-bandwidth M=1..4 batched MoE router logits (zero cudaMalloc!).
__device__ float g_router_logits_buf[4 * 512];

template <int kM, int kWarpsPerRow>
__global__ void moe_router_gemv_f32_batched_kernel(
    const __nv_bfloat16* __restrict__ hidden,         // [kM, H]
    const __nv_bfloat16* __restrict__ router_weight,  // [E, H]
    float* __restrict__ logits_out,                   // [kM, E]
    int32_t E,
    int32_t H) {
  constexpr int kWarpsPerBlk = 8;
  constexpr int kRowsPerBlk = kWarpsPerBlk / kWarpsPerRow;
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_in_blk = wid / kWarpsPerRow;
  const int32_t w_in_row = wid % kWarpsPerRow;
  const int32_t e = blockIdx.x * kRowsPerBlk + row_in_blk;
  if (e >= E) return;

  const __nv_bfloat16* w_row = router_weight + static_cast<int64_t>(e) * H;
  float acc[kM];
  #pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  const int32_t vec_h = H >> 3;
  const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
  const int32_t stride = 32 * kWarpsPerRow;
  const int32_t start = w_in_row * 32 + lane;
  for (int32_t i = start; i < vec_h; i += stride) {
    uint4 wv = __ldg(&w_vec[i]);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 fw0 = __bfloat1622float2(w2[0]);
    float2 fw1 = __bfloat1622float2(w2[1]);
    float2 fw2 = __bfloat1622float2(w2[2]);
    float2 fw3 = __bfloat1622float2(w2[3]);
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      uint4 av = reinterpret_cast<const uint4*>(hidden + static_cast<int64_t>(m) * H)[i];
      const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
      float2 fa0 = __bfloat1622float2(a2[0]);
      float2 fa1 = __bfloat1622float2(a2[1]);
      float2 fa2 = __bfloat1622float2(a2[2]);
      float2 fa3 = __bfloat1622float2(a2[3]);
      acc[m] += fa0.x * fw0.x + fa0.y * fw0.y + fa1.x * fw1.x + fa1.y * fw1.y +
                fa2.x * fw2.x + fa2.y * fw2.y + fa3.x * fw3.x + fa3.y * fw3.y;
    }
  }

  __shared__ float s_red[kRowsPerBlk][kWarpsPerRow][kM];
  #pragma unroll
  for (int m = 0; m < kM; ++m) {
    float v = warp_reduce_sum(acc[m]);
    if (lane == 0) s_red[row_in_blk][w_in_row][m] = v;
  }
  __syncthreads();
  if (w_in_row == 0 && lane < kM) {
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarpsPerRow; ++w) sum += s_red[row_in_blk][w][lane];
    logits_out[static_cast<int64_t>(lane) * E + e] = sum;
  }
}

__global__ void moe_router_softmax_topk_from_logits_kernel(
    const float* __restrict__ logits_in,  // [T, E]
    int32_t* __restrict__ topk_ids,
    void* __restrict__ topk_weights,
    bool weights_bf16,
    int32_t num_experts,
    int32_t top_k,
    bool norm_topk_prob) {
  extern __shared__ float s_logits[];
  const int32_t t = blockIdx.x;
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t num_warps = blockDim.x >> 5;

  const float* row = logits_in + static_cast<int64_t>(t) * num_experts;
  float local_max = -INFINITY;
  for (int32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
    float v = row[e];
    s_logits[e] = v;
    local_max = fmaxf(local_max, v);
  }
  float max_val = block_reduce_max<256>(local_max);

  float local_sum = 0.0f;
  for (int32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
    float p = __expf(s_logits[e] - max_val);
    s_logits[e] = p;
    local_sum += p;
  }
  float sum_exp = block_reduce_sum<256>(local_sum);
  float inv_sum = 1.0f / sum_exp;
  for (int32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
    s_logits[e] *= inv_sum;
  }
  __syncthreads();

  __shared__ float s_best_val[32];
  __shared__ int32_t s_best_idx[32];
  __shared__ float s_topk_vals[32];
  __shared__ int32_t s_topk_ids[32];

  for (int32_t k = 0; k < top_k; ++k) {
    float bv = -1.0f;
    int32_t bi = -1;
    for (int32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
      float v = s_logits[e];
      if (v > bv || (v == bv && (bi < 0 || e < bi))) {
        bv = v;
        bi = e;
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) { s_best_val[wid] = bv; s_best_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
      float wv = (lane < num_warps) ? s_best_val[lane] : -1.0f;
      int32_t wi = (lane < num_warps) ? s_best_idx[lane] : -1;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, wv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
        if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
          wv = ov;
          wi = oi;
        }
      }
      if (lane == 0) {
        s_topk_vals[k] = wv;
        s_topk_ids[k] = wi;
        if (wi >= 0) s_logits[wi] = -2.0f;
      }
    }
    __syncthreads();
  }

  if (threadIdx.x < top_k) {
    float norm_denom = 1.0f;
    if (norm_topk_prob) {
      float s = 0.0f;
      for (int32_t k = 0; k < top_k; ++k) s += s_topk_vals[k];
      norm_denom = (s > 0.0f) ? (1.0f / s) : 1.0f;
    }
    int64_t out_off = static_cast<int64_t>(t) * top_k + threadIdx.x;
    topk_ids[out_off] = s_topk_ids[threadIdx.x];
    float w = s_topk_vals[threadIdx.x] * norm_denom;
    if (weights_bf16) {
      reinterpret_cast<__nv_bfloat16*>(topk_weights)[out_off] = f32_to_bf16(w);
    } else {
      reinterpret_cast<float*>(topk_weights)[out_off] = w;
    }
  }
}

// ===========================================================================
// 8. MoE Router GEMV/GEMM + FP32 Softmax + Top-K + Renormalization
// ===========================================================================
__global__ void moe_router_topk_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ router_weight,
    int32_t* __restrict__ topk_ids,
    void* __restrict__ topk_weights,
    bool weights_bf16,
    int32_t num_experts,
    int32_t hidden_size,
    int32_t top_k,
    bool norm_topk_prob) {
  extern __shared__ float smem[];
  __nv_bfloat16* s_hidden = reinterpret_cast<__nv_bfloat16*>(smem);
  float* s_logits = reinterpret_cast<float*>(s_hidden + ((hidden_size + 7) & ~7));

  const int32_t t = blockIdx.x;
  const __nv_bfloat16* h_row = hidden + static_cast<int64_t>(t) * hidden_size;

  const int32_t vec_h = hidden_size >> 3;
  const uint4* hv = reinterpret_cast<const uint4*>(h_row);
  uint4* shv = reinterpret_cast<uint4*>(s_hidden);
  for (int32_t i = threadIdx.x; i < vec_h; i += blockDim.x) {
    shv[i] = hv[i];
  }
  for (int32_t i = (vec_h << 3) + threadIdx.x; i < hidden_size; i += blockDim.x) {
    s_hidden[i] = h_row[i];
  }
  __syncthreads();

  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t num_warps = blockDim.x >> 5;

  for (int32_t e = wid; e < num_experts; e += num_warps) {
    const __nv_bfloat16* w_row = router_weight + static_cast<int64_t>(e) * hidden_size;
    float acc = 0.0f;
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    for (int32_t i = lane; i < vec_h; i += 32) {
      uint4 a = shv[i];
      uint4 b = wv[i];
      const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 fa = __bfloat1622float2(a2[k]);
        float2 fb = __bfloat1622float2(b2[k]);
        acc += fa.x * fb.x + fa.y * fb.y;
      }
    }
    for (int32_t i = (vec_h << 3) + lane; i < hidden_size; i += 32) {
      acc += bf16_to_f32(s_hidden[i]) * bf16_to_f32(w_row[i]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_logits[e] = acc;
  }
  __syncthreads();

  float local_max = -INFINITY;
  for (int32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
    local_max = fmaxf(local_max, s_logits[e]);
  }
  float max_val = block_reduce_max<256>(local_max);

  float local_sum = 0.0f;
  for (int32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
    float p = __expf(s_logits[e] - max_val);
    s_logits[e] = p;
    local_sum += p;
  }
  float sum_exp = block_reduce_sum<256>(local_sum);
  float inv_sum = 1.0f / sum_exp;
  for (int32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
    s_logits[e] *= inv_sum;
  }
  __syncthreads();

  __shared__ float s_best_val[32];
  __shared__ int32_t s_best_idx[32];
  __shared__ float s_topk_vals[32];
  __shared__ int32_t s_topk_ids[32];

  for (int32_t k = 0; k < top_k; ++k) {
    float bv = -1.0f;
    int32_t bi = -1;
    for (int32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
      float v = s_logits[e];
      if (v > bv || (v == bv && (bi < 0 || e < bi))) {
        bv = v;
        bi = e;
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) { s_best_val[wid] = bv; s_best_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
      float wv = (lane < num_warps) ? s_best_val[lane] : -1.0f;
      int32_t wi = (lane < num_warps) ? s_best_idx[lane] : -1;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, wv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
        if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
          wv = ov;
          wi = oi;
        }
      }
      if (lane == 0) {
        s_topk_vals[k] = wv;
        s_topk_ids[k] = wi;
        if (wi >= 0) s_logits[wi] = -2.0f;
      }
    }
    __syncthreads();
  }

  if (threadIdx.x < top_k) {
    float norm_denom = 1.0f;
    if (norm_topk_prob) {
      float s = 0.0f;
      for (int32_t k = 0; k < top_k; ++k) s += s_topk_vals[k];
      norm_denom = (s > 0.0f) ? (1.0f / s) : 1.0f;
    }
    int64_t out_off = static_cast<int64_t>(t) * top_k + threadIdx.x;
    topk_ids[out_off] = s_topk_ids[threadIdx.x];
    float w = s_topk_vals[threadIdx.x] * norm_denom;
    if (weights_bf16) {
      reinterpret_cast<__nv_bfloat16*>(topk_weights)[out_off] = f32_to_bf16(w);
    } else {
      reinterpret_cast<float*>(topk_weights)[out_off] = w;
    }
  }
}

// ===========================================================================
// 9. FP8-E4M3 & FP4-E2M1 Quantize / Dequantize Kernels
// ===========================================================================
__global__ void dequant_fp8_e4m3_to_bf16_kernel(
    const uint8_t* __restrict__ src_fp8,
    const void* __restrict__ scales,
    DType scale_dtype,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t numel,
    int32_t group_size) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  float s = load_scale_f32(scales, idx / group_size, scale_dtype);
  dst_bf16[idx] = f32_to_bf16(fp8_e4m3_u8_to_f32(src_fp8[idx]) * s);
}

__global__ void quant_bf16_to_fp8_e4m3_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_fp8,
    void* __restrict__ dst_scales,
    DType scale_dtype,
    int64_t num_groups,
    int32_t group_size) {
  const int64_t g = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (g >= num_groups) return;
  const int lane = threadIdx.x & 31;
  const int64_t base = g * group_size;

  float amax = 0.0f;
  for (int32_t i = lane; i < group_size; i += 32) {
    amax = fmaxf(amax, fabsf(bf16_to_f32(src_bf16[base + i])));
  }
  amax = warp_reduce_max(amax);
  float scale = fmaxf(amax / 448.0f, 1e-12f);
  float inv_scale = 1.0f / scale;

  if (lane == 0) {
    if (scale_dtype == DType::FP16) {
      reinterpret_cast<__half*>(dst_scales)[g] = f32_to_f16(scale);
    } else if (scale_dtype == DType::BF16) {
      reinterpret_cast<__nv_bfloat16*>(dst_scales)[g] = f32_to_bf16(scale);
    } else {
      reinterpret_cast<float*>(dst_scales)[g] = scale;
    }
  }
  for (int32_t i = lane; i < group_size; i += 32) {
    dst_fp8[base + i] = f32_to_fp8_e4m3_u8(bf16_to_f32(src_bf16[base + i]) * inv_scale);
  }
}

__global__ void quant_bf16_to_fp4_qat_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_fp4_packed,
    void* __restrict__ dst_scales,
    DType scale_dtype,
    int64_t num_groups,
    int32_t group_size) {
  const int64_t g = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (g >= num_groups) return;
  const int lane = threadIdx.x & 31;
  const int64_t base = g * group_size;

  float amax = 0.0f;
  for (int32_t i = lane; i < group_size; i += 32) {
    amax = fmaxf(amax, fabsf(bf16_to_f32(src_bf16[base + i])));
  }
  amax = warp_reduce_max(amax);
  float scale = fmaxf(amax / 6.0f, 1e-12f);
  float inv_scale = 1.0f / scale;

  if (lane == 0) {
    if (scale_dtype == DType::FP16) {
      reinterpret_cast<__half*>(dst_scales)[g] = f32_to_f16(scale);
    } else if (scale_dtype == DType::BF16) {
      reinterpret_cast<__nv_bfloat16*>(dst_scales)[g] = f32_to_bf16(scale);
    } else {
      reinterpret_cast<float*>(dst_scales)[g] = scale;
    }
  }

  const int32_t half_g = group_size >> 1;
  const int64_t dst_base = g * half_g;
  for (int32_t p = lane; p < half_g; p += 32) {
    float v0 = bf16_to_f32(src_bf16[base + 2 * p]) * inv_scale;
    float v1 = bf16_to_f32(src_bf16[base + 2 * p + 1]) * inv_scale;
    uint8_t lo = f32_to_fp4_e2m1(v0);
    uint8_t hi = f32_to_fp4_e2m1(v1);
    dst_fp4_packed[dst_base + p] = static_cast<uint8_t>((hi << 4) | lo);
  }
}

// ===========================================================================
// 10. Sampling (Greedy + Temp / Top-K / Top-P) & MTP Verification
// ===========================================================================
__device__ __forceinline__ float load_logit_f32(const void* logits, int64_t idx, DType dt) {
  if (dt == DType::BF16) return bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(logits)[idx]);
  if (dt == DType::FP16) return f16_to_f32(reinterpret_cast<const __half*>(logits)[idx]);
  return reinterpret_cast<const float*>(logits)[idx];
}

__device__ __forceinline__ float splitmix64_uniform01(uint64_t seed) {
  uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

__global__ void sample_tokens_kernel(
    const void* __restrict__ logits,
    DType logit_dtype,
    int32_t vocab_size,
    float temperature,
    float top_p,
    int32_t top_k,
    uint64_t seed,
    int32_t* __restrict__ out_token_ids) {
  const int32_t b = blockIdx.x;
  const int64_t row_off = static_cast<int64_t>(b) * vocab_size;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  constexpr int kWarps = 8;

  __shared__ float s_wval[kWarps];
  __shared__ int32_t s_widx[kWarps];

  if (temperature <= 1e-6f || top_k == 1) {
    float bv = -INFINITY;
    int32_t bi = 0;
    for (int32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
      float x = load_logit_f32(logits, row_off + v, logit_dtype);
      if (x > bv) { bv = x; bi = v; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wval[wid] = bv; s_widx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
      float wv = (lane < kWarps) ? s_wval[lane] : -INFINITY;
      int32_t wi = (lane < kWarps) ? s_widx[lane] : vocab_size;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, wv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
        if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
      }
      if (lane == 0) out_token_ids[b] = wi;
    }
    return;
  }

  const float inv_temp = 1.0f / temperature;
  const int32_t eff_k = (top_k > 0 && top_k <= 128) ? min(top_k, vocab_size) : min(128, vocab_size);

  if (top_k <= 0 && top_p >= 0.9999f) {
    float lmax = -INFINITY;
    for (int32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
      lmax = fmaxf(lmax, load_logit_f32(logits, row_off + v, logit_dtype) * inv_temp);
    }
    float gmax = block_reduce_max<256>(lmax);
    float lsum = 0.0f;
    for (int32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
      lsum += __expf(load_logit_f32(logits, row_off + v, logit_dtype) * inv_temp - gmax);
    }
    float gsum = block_reduce_sum<256>(lsum);
    if (threadIdx.x == 0) {
      float u = splitmix64_uniform01(seed + static_cast<uint64_t>(b) * 0x9e3779b97f4a7c15ULL) * gsum;
      float cdf = 0.0f;
      int32_t chosen = vocab_size - 1;
      for (int32_t v = 0; v < vocab_size; ++v) {
        cdf += __expf(load_logit_f32(logits, row_off + v, logit_dtype) * inv_temp - gmax);
        if (cdf >= u) { chosen = v; break; }
      }
      out_token_ids[b] = chosen;
    }
    return;
  }

  __shared__ float s_tk_val[128];
  __shared__ int32_t s_tk_idx[128];

  for (int32_t k = 0; k < eff_k; ++k) {
    float bv = -INFINITY;
    int32_t bi = -1;
    for (int32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
      bool picked = false;
      for (int32_t j = 0; j < k; ++j) {
        if (s_tk_idx[j] == v) { picked = true; break; }
      }
      if (picked) continue;
      float x = load_logit_f32(logits, row_off + v, logit_dtype);
      if (x > bv) { bv = x; bi = v; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wval[wid] = bv; s_widx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
      float wv = (lane < kWarps) ? s_wval[lane] : -INFINITY;
      int32_t wi = (lane < kWarps) ? s_widx[lane] : -1;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, wv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
        if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) { wv = ov; wi = oi; }
      }
      if (lane == 0) {
        s_tk_val[k] = wv * inv_temp;
        s_tk_idx[k] = wi;
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    float maxv = s_tk_val[0];
    float sum = 0.0f;
    for (int32_t k = 0; k < eff_k; ++k) {
      s_tk_val[k] = expf(s_tk_val[k] - maxv);
      sum += s_tk_val[k];
    }
    float inv_sum = 1.0f / fmaxf(sum, 1e-12f);
    float cdf = 0.0f;
    int32_t keep = eff_k;
    for (int32_t k = 0; k < eff_k; ++k) {
      s_tk_val[k] *= inv_sum;
      cdf += s_tk_val[k];
      if (cdf >= top_p) {
        keep = k + 1;
        break;
      }
    }
    float keep_sum = 0.0f;
    for (int32_t k = 0; k < keep; ++k) keep_sum += s_tk_val[k];
    float u = splitmix64_uniform01(seed + static_cast<uint64_t>(b) * 0x9e3779b97f4a7c15ULL) * keep_sum;
    float run = 0.0f;
    int32_t chosen = s_tk_idx[0];
    for (int32_t k = 0; k < keep; ++k) {
      run += s_tk_val[k];
      if (run >= u) {
        chosen = s_tk_idx[k];
        break;
      }
    }
    out_token_ids[b] = chosen;
  }
}

__global__ void apply_sampling_penalties_kernel(
    void* __restrict__ logits,
    DType logit_dtype,
    int32_t vocab_size,
    const int32_t* __restrict__ seen_ids,
    const int32_t* __restrict__ seen_counts,
    int32_t num_unique,
    float rep_pen,
    float freq_pen,
    float pres_pen) {
  const int32_t b = blockIdx.y;
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_unique) return;
  const int32_t tid = seen_ids[idx];
  if (tid < 0 || tid >= vocab_size) return;
  const int32_t cnt = seen_counts[idx];
  if (cnt <= 0) return;
  const int64_t pos = static_cast<int64_t>(b) * vocab_size + tid;
  float val = load_logit_f32(logits, pos, logit_dtype);
  if (rep_pen != 1.0f && rep_pen > 0.0f) {
    val = (val > 0.0f) ? (val / rep_pen) : (val * rep_pen);
  }
  if (freq_pen != 0.0f) val -= freq_pen * static_cast<float>(cnt);
  if (pres_pen != 0.0f) val -= pres_pen;
  if (logit_dtype == DType::BF16) {
    static_cast<__nv_bfloat16*>(logits)[pos] = __float2bfloat16(val);
  } else {
    static_cast<float*>(logits)[pos] = val;
  }
}

__global__ void mtp_accept_compare_kernel(
    const int32_t* __restrict__ target_sampled,
    const int32_t* __restrict__ draft_tokens,
    int32_t K,
    int32_t* __restrict__ accepted_tokens,
    int32_t* __restrict__ num_accepted_out) {
  int32_t accepted = 0;
  for (int32_t i = 0; i < K; ++i) {
    int32_t tgt = target_sampled[i];
    accepted_tokens[i] = tgt;
    accepted = i + 1;
    if (tgt != draft_tokens[i]) {
      *num_accepted_out = accepted;
      return;
    }
  }
  accepted_tokens[K] = target_sampled[K];
  *num_accepted_out = K + 1;
}

}  // namespace

// ===========================================================================
// Public API Implementations (namespace ait::kernels::ops)
// ===========================================================================

Status rmsnorm_bf16(const TensorView& x,
                    const TensorView& weight,
                    TensorView& out,
                    float eps,
                    bool gemma_plus_one,
                    int32_t group_size,
                    void* cuda_stream) {
  if (x.empty() || weight.empty() || out.empty()) {
    return Status::error("ops::rmsnorm_bf16: empty tensor");
  }
  const int64_t num_rows = tensor_rows(x);
  const int32_t dim = static_cast<int32_t>(tensor_last_dim(x));
  const int32_t eff_group = (group_size <= 0 || group_size >= dim) ? dim : group_size;
  if (dim % eff_group != 0) {
    return Status::error("ops::rmsnorm_bf16: dim not divisible by group_size");
  }
  const int32_t num_groups = dim / eff_group;
  const bool w_fp32 = (weight.dtype == DType::FP32);
  cudaStream_t stream = as_stream(cuda_stream);

  if (num_groups == 1 && eff_group <= 256) {
    constexpr int kThreads = 256;
    constexpr int kWarpsPerBlk = kThreads / 32;
    int blocks = static_cast<int>((num_rows + kWarpsPerBlk - 1) / kWarpsPerBlk);
    if (gemma_plus_one) {
      if (w_fp32) rmsnorm_bf16_warp_kernel<true, true><<<blocks, kThreads, 0, stream>>>(
          x.as<__nv_bfloat16>(), weight.data, out.as<__nv_bfloat16>(), eps, num_rows, dim);
      else rmsnorm_bf16_warp_kernel<true, false><<<blocks, kThreads, 0, stream>>>(
          x.as<__nv_bfloat16>(), weight.data, out.as<__nv_bfloat16>(), eps, num_rows, dim);
    } else {
      if (w_fp32) rmsnorm_bf16_warp_kernel<false, true><<<blocks, kThreads, 0, stream>>>(
          x.as<__nv_bfloat16>(), weight.data, out.as<__nv_bfloat16>(), eps, num_rows, dim);
      else rmsnorm_bf16_warp_kernel<false, false><<<blocks, kThreads, 0, stream>>>(
          x.as<__nv_bfloat16>(), weight.data, out.as<__nv_bfloat16>(), eps, num_rows, dim);
    }
    return cuda_status(cudaGetLastError(), "rmsnorm_bf16_warp_kernel");
  }

  const int64_t total_blocks = num_rows * num_groups;
  const bool aligned8 = ((eff_group & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(x.data) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(out.data) & 15u) == 0) &&
                        (w_fp32 || ((reinterpret_cast<uintptr_t>(weight.data) & 15u) == 0));

  if (aligned8) {
    if (gemma_plus_one) {
      if (w_fp32) rmsnorm_bf16_vec8_kernel<true, true><<<static_cast<int>(total_blocks), 256, 0, stream>>>(
          x.as<__nv_bfloat16>(), weight.data, out.as<__nv_bfloat16>(), eps, dim, eff_group, num_groups);
      else rmsnorm_bf16_vec8_kernel<true, false><<<static_cast<int>(total_blocks), 256, 0, stream>>>(
          x.as<__nv_bfloat16>(), weight.data, out.as<__nv_bfloat16>(), eps, dim, eff_group, num_groups);
    } else {
      if (w_fp32) rmsnorm_bf16_vec8_kernel<false, true><<<static_cast<int>(total_blocks), 256, 0, stream>>>(
          x.as<__nv_bfloat16>(), weight.data, out.as<__nv_bfloat16>(), eps, dim, eff_group, num_groups);
      else rmsnorm_bf16_vec8_kernel<false, false><<<static_cast<int>(total_blocks), 256, 0, stream>>>(
          x.as<__nv_bfloat16>(), weight.data, out.as<__nv_bfloat16>(), eps, dim, eff_group, num_groups);
    }
  } else {
    if (gemma_plus_one) {
      if (w_fp32) rmsnorm_bf16_scalar_kernel<true, true><<<static_cast<int>(total_blocks), 256, 0, stream>>>(
          x.as<__nv_bfloat16>(), weight.data, out.as<__nv_bfloat16>(), eps, dim, eff_group, num_groups);
      else rmsnorm_bf16_scalar_kernel<true, false><<<static_cast<int>(total_blocks), 256, 0, stream>>>(
          x.as<__nv_bfloat16>(), weight.data, out.as<__nv_bfloat16>(), eps, dim, eff_group, num_groups);
    } else {
      if (w_fp32) rmsnorm_bf16_scalar_kernel<false, true><<<static_cast<int>(total_blocks), 256, 0, stream>>>(
          x.as<__nv_bfloat16>(), weight.data, out.as<__nv_bfloat16>(), eps, dim, eff_group, num_groups);
      else rmsnorm_bf16_scalar_kernel<false, false><<<static_cast<int>(total_blocks), 256, 0, stream>>>(
          x.as<__nv_bfloat16>(), weight.data, out.as<__nv_bfloat16>(), eps, dim, eff_group, num_groups);
    }
  }
  return cuda_status(cudaGetLastError(), "rmsnorm_bf16");
}

Status fused_add_rmsnorm_bf16(const TensorView& x,
                              TensorView& residual_inout,
                              const TensorView& weight,
                              TensorView& out,
                              float eps,
                              bool gemma_plus_one,
                              void* cuda_stream) {
  if (x.empty() || residual_inout.empty() || weight.empty() || out.empty()) {
    return Status::error("ops::fused_add_rmsnorm_bf16: empty tensor");
  }
  const int64_t num_rows = tensor_rows(x);
  const int32_t dim = static_cast<int32_t>(tensor_last_dim(x));
  cudaStream_t stream = as_stream(cuda_stream);
  if (gemma_plus_one) {
    fused_add_rmsnorm_bf16_kernel<true><<<static_cast<int>(num_rows), 256, 0, stream>>>(
        x.as<__nv_bfloat16>(), residual_inout.as<__nv_bfloat16>(),
        weight.as<__nv_bfloat16>(), out.as<__nv_bfloat16>(), eps, dim);
  } else {
    fused_add_rmsnorm_bf16_kernel<false><<<static_cast<int>(num_rows), 256, 0, stream>>>(
        x.as<__nv_bfloat16>(), residual_inout.as<__nv_bfloat16>(),
        weight.as<__nv_bfloat16>(), out.as<__nv_bfloat16>(), eps, dim);
  }
  return cuda_status(cudaGetLastError(), "fused_add_rmsnorm_bf16");
}

Status rmsnorm_gated_sigmoid_bf16(const TensorView& x,
                                  const TensorView& gate_z,
                                  const TensorView& weight,
                                  TensorView& out,
                                  float eps,
                                  void* cuda_stream) {
  if (x.empty() || gate_z.empty() || weight.empty() || out.empty()) {
    return Status::error("ops::rmsnorm_gated_sigmoid_bf16: empty tensor");
  }
  const int32_t dim = static_cast<int32_t>(tensor_last_dim(weight));
  const int64_t num_rows = x.numel() / dim;
  const bool w_fp32 = (weight.dtype == DType::FP32);
  constexpr int kThreads = 256;
  constexpr int kWarpsPerBlk = kThreads / 32;
  int blocks = static_cast<int>((num_rows + kWarpsPerBlk - 1) / kWarpsPerBlk);
  cudaStream_t stream = as_stream(cuda_stream);
  if (w_fp32) {
    rmsnorm_gated_sigmoid_warp_kernel<true><<<blocks, kThreads, 0, stream>>>(
        x.as<__nv_bfloat16>(), gate_z.as<__nv_bfloat16>(), weight.data,
        out.as<__nv_bfloat16>(), eps, num_rows, dim);
  } else {
    rmsnorm_gated_sigmoid_warp_kernel<false><<<blocks, kThreads, 0, stream>>>(
        x.as<__nv_bfloat16>(), gate_z.as<__nv_bfloat16>(), weight.data,
        out.as<__nv_bfloat16>(), eps, num_rows, dim);
  }
  return cuda_status(cudaGetLastError(), "rmsnorm_gated_sigmoid_bf16");
}

Status silu_mul_fused_bf16(const TensorView& gate_up,
                           TensorView& out,
                           void* cuda_stream) {
  if (gate_up.empty() || out.empty()) {
    return Status::error("ops::silu_mul_fused_bf16: empty tensor");
  }
  const int64_t num_rows = tensor_rows(gate_up);
  const int32_t inter_dim = static_cast<int32_t>(tensor_last_dim(gate_up) / 2);
  const int64_t total = num_rows * inter_dim;
  silu_mul_fused_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, as_stream(cuda_stream)>>>(
      gate_up.as<__nv_bfloat16>(), out.as<__nv_bfloat16>(), num_rows, inter_dim);
  return cuda_status(cudaGetLastError(), "silu_mul_fused_bf16");
}

Status qsa_split_q_gate_bf16(const TensorView& q_and_gate_interleaved,
                             TensorView& q_out,
                             TensorView& gate_out,
                             void* cuda_stream) {
  if (q_and_gate_interleaved.empty() || q_out.empty() || gate_out.empty()) {
    return Status::error("ops::qsa_split_q_gate_bf16: empty tensor");
  }
  const int32_t head_dim = static_cast<int32_t>(tensor_last_dim(q_out));
  const int64_t total_heads = q_out.numel() / head_dim;
  if ((head_dim & 7) == 0) {
    int64_t total_vec = total_heads * (head_dim >> 3);
    qsa_split_q_gate_bf16_kernel<<<static_cast<int>((total_vec + 255) / 256), 256, 0, as_stream(cuda_stream)>>>(
        q_and_gate_interleaved.as<__nv_bfloat16>(), q_out.as<__nv_bfloat16>(),
        gate_out.as<__nv_bfloat16>(), total_heads, head_dim);
  } else {
    int64_t total = total_heads * head_dim;
    qsa_split_q_gate_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, as_stream(cuda_stream)>>>(
        q_and_gate_interleaved.as<__nv_bfloat16>(), q_out.as<__nv_bfloat16>(),
        gate_out.as<__nv_bfloat16>(), total_heads, head_dim);
  }
  return cuda_status(cudaGetLastError(), "qsa_split_q_gate_bf16");
}

Status apply_mrope_bf16(TensorView& q_inout,
                        TensorView& k_inout,
                        const TensorView& pos_ids,
                        double rope_theta,
                        float partial_rotary_factor,
                        bool mrope_interleaved,
                        const std::array<int32_t, 3>& mrope_section,
                        void* cuda_stream) {
  if (q_inout.empty() || pos_ids.empty()) {
    return Status::error("ops::apply_mrope_bf16: empty Q or pos_ids");
  }
  if (q_inout.ndim < 3 || q_inout.ndim > 4) {
    return Status::error("ops::apply_mrope_bf16: Q must be 3D [T,H,D] or 4D [B,T,H,D]");
  }
  const int64_t total_tokens = (q_inout.ndim == 3) ? q_inout.shape[0]
                                                   : (q_inout.shape[0] * q_inout.shape[1]);
  const int32_t num_q_heads = static_cast<int32_t>(q_inout.shape[q_inout.ndim - 2]);
  const int32_t head_dim = static_cast<int32_t>(q_inout.shape[q_inout.ndim - 1]);
  const int32_t num_k_heads = k_inout.empty() ? 0 : static_cast<int32_t>(k_inout.shape[k_inout.ndim - 2]);
  const int32_t rotary_dim = static_cast<int32_t>(std::lround(head_dim * partial_rotary_factor));
  if (rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0) {
    return Status::error("ops::apply_mrope_bf16: invalid rotary_dim");
  }

  const bool pos_i64 = (pos_ids.dtype == DType::INT64);
  cudaStream_t stream = as_stream(cuda_stream);
  if (pos_i64) {
    apply_mrope_bf16_kernel<true><<<static_cast<int>(total_tokens), 256, 0, stream>>>(
        q_inout.as<__nv_bfloat16>(),
        k_inout.empty() ? nullptr : k_inout.as<__nv_bfloat16>(),
        pos_ids.data, total_tokens, num_q_heads, num_k_heads, head_dim, rotary_dim,
        rope_theta, mrope_interleaved, mrope_section[0], mrope_section[1], mrope_section[2]);
  } else {
    apply_mrope_bf16_kernel<false><<<static_cast<int>(total_tokens), 256, 0, stream>>>(
        q_inout.as<__nv_bfloat16>(),
        k_inout.empty() ? nullptr : k_inout.as<__nv_bfloat16>(),
        pos_ids.data, total_tokens, num_q_heads, num_k_heads, head_dim, rotary_dim,
        rope_theta, mrope_interleaved, mrope_section[0], mrope_section[1], mrope_section[2]);
  }
  return cuda_status(cudaGetLastError(), "apply_mrope_bf16");
}

Status hc_pre_mix_bf16(const TensorView& hc_stream_in,
                       const HyperConnectionDesc& hc,
                       TensorView& block_input_out,
                       TensorView& inj_weights_out,
                       float eps,
                       void* workspace,
                       size_t workspace_bytes,
                       void* cuda_stream) {
  if (hc_stream_in.empty() || hc.hc_norm.empty() || block_input_out.empty()) {
    return Status::error("ops::hc_pre_mix_bf16: empty required tensor");
  }
  const int32_t total_T = static_cast<int32_t>(tensor_rows(hc_stream_in));
  if (total_T == 0) return Status::ok();
  const int32_t hc_count = hc.hc_count;
  const int32_t H = hc.hidden_size;
  const int32_t hc_dim = hc_count * H;
  const int32_t lowrank = hc.hc_lowrank;
  cudaStream_t stream = as_stream(cuda_stream);

  // Fast fused Decode/MTP path (total_T <= 4, hc_count == 4, H == 2048):
  // Slashes 9 GPU ops/call -> 3-4 zero-memset fused launches with ZERO HBM up[8192] round-trip!
  if (total_T <= 4 && hc_count == 4 && H == 2048 && hc_dim == 8192 && lowrank <= 512) {
    const size_t hn_bytes = (static_cast<size_t>(total_T) * hc_dim * 2 + 255ULL) & ~255ULL;
    const size_t down_bytes = (static_cast<size_t>(total_T) * lowrank * 2 + 255ULL) & ~255ULL;
    if (workspace != nullptr && workspace_bytes >= hn_bytes + down_bytes + 65536ULL) {
      uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
      TensorView h_norm = TensorView::make_contiguous(ws, {total_T, hc_dim}, DType::BF16,
                                                      MemorySpace::Device, hc_stream_in.device_id);
      TensorView down = TensorView::make_contiguous(ws + hn_bytes, {total_T, lowrank}, DType::BF16,
                                                    MemorySpace::Device, hc_stream_in.device_id);
      void* rem_ws = ws + hn_bytes + down_bytes;
      size_t rem_bytes = workspace_bytes - (hn_bytes + down_bytes);

      // 1. Fused GroupedRMSNorm_1p(8192, g=2048) + block_inject_weight[4, 8192] (1 launch!)
      const bool w_fp32 = (hc.hc_norm.dtype == DType::FP32);
      const __nv_bfloat16* inj_w =
          hc.block_inject_weight.empty() ? nullptr : hc.block_inject_weight.as<__nv_bfloat16>();
      void* inj_dst = inj_weights_out.empty() ? nullptr : inj_weights_out.data;
      const bool inj_fp32 = inj_weights_out.empty() || (inj_weights_out.dtype == DType::FP32);
      if (inj_fp32) {
        if (w_fp32) {
          hc_norm_and_inject_fused_kernel<true, true><<<total_T, 512, 0, stream>>>(
              hc_stream_in.as<__nv_bfloat16>(), hc.hc_norm.data, inj_w,
              h_norm.as<__nv_bfloat16>(), inj_dst, eps, hc_count, H);
        } else {
          hc_norm_and_inject_fused_kernel<true, false><<<total_T, 512, 0, stream>>>(
              hc_stream_in.as<__nv_bfloat16>(), hc.hc_norm.data, inj_w,
              h_norm.as<__nv_bfloat16>(), inj_dst, eps, hc_count, H);
        }
      } else {
        if (w_fp32) {
          hc_norm_and_inject_fused_kernel<false, true><<<total_T, 512, 0, stream>>>(
              hc_stream_in.as<__nv_bfloat16>(), hc.hc_norm.data, inj_w,
              h_norm.as<__nv_bfloat16>(), inj_dst, eps, hc_count, H);
        } else {
          hc_norm_and_inject_fused_kernel<false, false><<<total_T, 512, 0, stream>>>(
              hc_stream_in.as<__nv_bfloat16>(), hc.hc_norm.data, inj_w,
              h_norm.as<__nv_bfloat16>(), inj_dst, eps, hc_count, H);
        }
      }
      auto st = cuda_status(cudaGetLastError(), "hc_norm_and_inject_fused_kernel");
      if (!st) return st;

      const float inv_hc = 1.0f / static_cast<float>(hc_count);
      const bool down_w4 = (hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G64 ||
                            hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G128);
      const bool up_w4 = (hc.input_mix_up.scheme == QuantScheme::MarlinW4A16_G64 ||
                          hc.input_mix_up.scheme == QuantScheme::MarlinW4A16_G128);
      const bool down_w8 = (hc.input_mix_down.scheme == QuantScheme::W8A16_G128 ||
                            hc.input_mix_down.scheme == QuantScheme::W8A16_PerChannel) &&
                           hc.input_mix_down.qweight.dtype == DType::INT8;
      const bool up_w8 = (hc.input_mix_up.scheme == QuantScheme::W8A16_G128 ||
                          hc.input_mix_up.scheme == QuantScheme::W8A16_PerChannel) &&
                         hc.input_mix_up.qweight.dtype == DType::INT8 && ((lowrank & 15) == 0);

      // 2. Fused Down + (1/4)*SiLU
      if (down_w4) {
        st = internal::hc_w4a16_down_silu(h_norm, hc.input_mix_down, down, inv_hc, rem_ws, rem_bytes, cuda_stream);
        if (!st) return st;
      } else if (down_w8) {
        const int32_t gsize = (hc.input_mix_down.scheme == QuantScheme::W8A16_PerChannel)
                                  ? -1 : hc.input_mix_down.group_size;
        const int blocks = (lowrank + 1) / 2;  // 4 warps/row = 2 rows/CTA -> 128 CTAs!
        auto run_dn_w8 = [&]<int kM>() -> Status {
          w8a16_gemv_batched_kernel<false, kM, 4, true><<<blocks, 256, 0, stream>>>(
              h_norm.as<__nv_bfloat16>(), hc.input_mix_down.qweight.as<uint8_t>(),
              hc.input_mix_down.scales.data, hc.input_mix_down.scales.dtype,
              hc.input_mix_down.bias.empty() ? nullptr : hc.input_mix_down.bias.as<__nv_bfloat16>(),
              down.as<__nv_bfloat16>(), lowrank, hc_dim, gsize, inv_hc);
          return cuda_status(cudaGetLastError(), "hc_w8a16_down_silu");
        };
        if (total_T == 1) st = run_dn_w8.template operator()<1>();
        else if (total_T == 2) st = run_dn_w8.template operator()<2>();
        else if (total_T == 3) st = run_dn_w8.template operator()<3>();
        else st = run_dn_w8.template operator()<4>();
        if (!st) return st;
      } else {
        st = quant_linear_bf16(h_norm, hc.input_mix_down, down, false, rem_ws, rem_bytes, cuda_stream);
        if (!st) return st;
        int64_t n = static_cast<int64_t>(total_T) * lowrank;
        scale_silu_inplace_bf16_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
            down.as<__nv_bfloat16>(), n, inv_hc);
        st = cuda_status(cudaGetLastError(), "scale_silu_inplace_bf16_kernel");
        if (!st) return st;
      }

      // 3. Fused Up + Sigmoid*H_norm + Stream Mean (ZERO HBM up[8192] buffer!)
      if (up_w4) {
        return internal::hc_w4a16_up_mix_reduce(down, hc.input_mix_up, h_norm, block_input_out,
                                                hc_count, H, cuda_stream);
      } else if (up_w8) {
        const int32_t gsize = (hc.input_mix_up.scheme == QuantScheme::W8A16_PerChannel)
                                  ? -1 : hc.input_mix_up.group_size;
        const int blocks = (H + 15) / 16;  // 128 CTAs for H=2048!
        auto run_up_w8 = [&]<int kM>() -> Status {
          w8a16_hc_up_mix_reduce_kernel<kM><<<blocks, 256, 0, stream>>>(
              down.as<__nv_bfloat16>(), hc.input_mix_up.qweight.as<int8_t>(),
              hc.input_mix_up.scales.data, hc.input_mix_up.scales.dtype,
              h_norm.as<__nv_bfloat16>(), block_input_out.as<__nv_bfloat16>(),
              hc_count, H, lowrank, gsize);
          return cuda_status(cudaGetLastError(), "w8a16_hc_up_mix_reduce_kernel");
        };
        if (total_T == 1) return run_up_w8.template operator()<1>();
        if (total_T == 2) return run_up_w8.template operator()<2>();
        if (total_T == 3) return run_up_w8.template operator()<3>();
        return run_up_w8.template operator()<4>();
      } else {
        TensorView up = TensorView::make_contiguous(rem_ws, {total_T, hc_dim}, DType::BF16,
                                                    MemorySpace::Device, hc_stream_in.device_id);
        st = quant_linear_bf16(down, hc.input_mix_up, up, false,
                               static_cast<uint8_t*>(rem_ws) + hn_bytes,
                               rem_bytes > hn_bytes ? (rem_bytes - hn_bytes) : 0, cuda_stream);
        if (!st) return st;
        int64_t total = static_cast<int64_t>(total_T) * H;
        hc_mix_reduce_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
            up.as<__nv_bfloat16>(), h_norm.as<__nv_bfloat16>(),
            block_input_out.as<__nv_bfloat16>(), total_T, hc_count, H);
        return cuda_status(cudaGetLastError(), "hc_mix_reduce_bf16_kernel");
      }
    }
  }

  // Fast Prefill HC-4 path (total_T > 4): fused norm+inject + vectorized TC down + fused TC up-mix-reduce!
  if (total_T > 4 && hc_count == 4 && H == 2048 && hc_dim == 8192 && (lowrank % 32) == 0 &&
      hc.input_mix_up.bias.empty() && workspace != nullptr) {
    Status fst = internal::hc_pre_mix_prefill_fast(
        hc_stream_in, hc, block_input_out, inj_weights_out, eps, workspace, workspace_bytes, cuda_stream);
    if (fst) return fst;
  }

  // Reserve at least 16 MiB for inner quant_linear_bf16 (e.g. W8A16 strip dequant) when workspace is large,
  // and sub-batch tokens cleanly so T=2048 fits effortlessly inside a 64 MiB workspace!
  const size_t per_tok_bytes = static_cast<size_t>(2 * hc_dim + lowrank) * 2ULL + 1024ULL;
  const size_t reserve_linear = (workspace_bytes >= 32ULL * 1024 * 1024) ? (16ULL * 1024 * 1024) : 0ULL;
  const size_t avail_for_acts = (workspace_bytes > reserve_linear) ? (workspace_bytes - reserve_linear) : workspace_bytes;
  int32_t max_chunk_T = static_cast<int32_t>(avail_for_acts / per_tok_bytes);
  if (max_chunk_T <= 0) {
    return Status::error("ops::hc_pre_mix_bf16: insufficient workspace");
  }
  max_chunk_T = std::min(total_T, max_chunk_T);
  // Keep HC-4 low-rank mixing in FP32 accumulation to prevent prefill logit overflow/drift
  // (honors fidelity precision and --no-fp16-prefill-acc with negligible latency impact).
  const bool prefill_fp16 = false;

  for (int32_t t0 = 0; t0 < total_T; t0 += max_chunk_T) {
    const int32_t T = std::min(max_chunk_T, total_T - t0);
    const size_t hn_bytes = (static_cast<size_t>(T) * hc_dim * 2 + 255ULL) & ~255ULL;
    const size_t down_bytes = (static_cast<size_t>(T) * lowrank * 2 + 255ULL) & ~255ULL;
    const size_t up_bytes = hn_bytes;
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    TensorView h_norm = TensorView::make_contiguous(ws, {T, hc_dim}, DType::BF16,
                                                    MemorySpace::Device, hc_stream_in.device_id);
    TensorView down = TensorView::make_contiguous(ws + hn_bytes, {T, lowrank}, DType::BF16,
                                                  MemorySpace::Device, hc_stream_in.device_id);
    TensorView up = TensorView::make_contiguous(ws + hn_bytes + down_bytes, {T, hc_dim}, DType::BF16,
                                                MemorySpace::Device, hc_stream_in.device_id);
    void* rem_ws = ws + hn_bytes + down_bytes + up_bytes;
    size_t rem_bytes = workspace_bytes - (hn_bytes + down_bytes + up_bytes);

    TensorView hc_in_slice = TensorView::make_contiguous(
        hc_stream_in.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * hc_dim,
        {T, hc_dim}, DType::BF16, MemorySpace::Device, hc_stream_in.device_id);
    TensorView blk_out_slice = TensorView::make_contiguous(
        block_input_out.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * H,
        {T, H}, DType::BF16, MemorySpace::Device, block_input_out.device_id);

    auto st = rmsnorm_bf16(hc_in_slice, hc.hc_norm, h_norm, eps, /*gemma_plus_one=*/true, H, cuda_stream);
    if (!st) return st;

    st = quant_linear_bf16(h_norm, hc.input_mix_down, down, prefill_fp16, rem_ws, rem_bytes, cuda_stream);
    if (!st) return st;
    {
      int64_t n = static_cast<int64_t>(T) * lowrank;
      scale_silu_inplace_bf16_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
          down.as<__nv_bfloat16>(), n, 1.0f / static_cast<float>(hc_count));
      st = cuda_status(cudaGetLastError(), "scale_silu_inplace_bf16_kernel");
      if (!st) return st;
    }

    st = quant_linear_bf16(down, hc.input_mix_up, up, prefill_fp16, rem_ws, rem_bytes, cuda_stream);
    if (!st) return st;
    {
      int64_t total = static_cast<int64_t>(T) * H;
      hc_mix_reduce_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
          up.as<__nv_bfloat16>(), h_norm.as<__nv_bfloat16>(),
          blk_out_slice.as<__nv_bfloat16>(), T, hc_count, H);
      st = cuda_status(cudaGetLastError(), "hc_mix_reduce_bf16_kernel");
      if (!st) return st;
    }

    if (!hc.block_inject_weight.empty() && !inj_weights_out.empty()) {
      int blocks = T * hc_count;
      if (inj_weights_out.dtype == DType::FP32) {
        hc_compute_inject_kernel<true><<<blocks, 256, 0, stream>>>(
            h_norm.as<__nv_bfloat16>(), hc.block_inject_weight.as<__nv_bfloat16>(),
            inj_weights_out.as<float>() + static_cast<int64_t>(t0) * hc_count,
            T, hc_count, hc_dim);
      } else {
        hc_compute_inject_kernel<false><<<blocks, 256, 0, stream>>>(
            h_norm.as<__nv_bfloat16>(), hc.block_inject_weight.as<__nv_bfloat16>(),
            inj_weights_out.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * hc_count,
            T, hc_count, hc_dim);
      }
      st = cuda_status(cudaGetLastError(), "hc_compute_inject_kernel");
      if (!st) return st;
    }
  }
  return Status::ok();
}

Status hc_post_inject_bf16(const TensorView& block_output_in,
                           const TensorView& inj_weights_in,
                           TensorView& hc_stream_inout,
                           void* cuda_stream) {
  if (block_output_in.empty() || inj_weights_in.empty() || hc_stream_inout.empty()) {
    return Status::error("ops::hc_post_inject_bf16: empty tensor");
  }
  const int32_t T = static_cast<int32_t>(tensor_rows(block_output_in));
  const int32_t H = static_cast<int32_t>(tensor_last_dim(block_output_in));
  const int32_t hc_count = static_cast<int32_t>(tensor_last_dim(inj_weights_in));
  const int64_t total = static_cast<int64_t>(T) * hc_count * H;
  const int blocks = static_cast<int>((total + 255) / 256);
  cudaStream_t stream = as_stream(cuda_stream);
  if (inj_weights_in.dtype == DType::FP32) {
    hc_post_inject_bf16_kernel<true><<<blocks, 256, 0, stream>>>(
        block_output_in.as<__nv_bfloat16>(), inj_weights_in.data,
        hc_stream_inout.as<__nv_bfloat16>(), T, hc_count, H);
  } else {
    hc_post_inject_bf16_kernel<false><<<blocks, 256, 0, stream>>>(
        block_output_in.as<__nv_bfloat16>(), inj_weights_in.data,
        hc_stream_inout.as<__nv_bfloat16>(), T, hc_count, H);
  }
  return cuda_status(cudaGetLastError(), "hc_post_inject_bf16");
}

Status hc_final_mix_bf16(const TensorView& hc_stream_in,
                         const HyperConnectionDesc& final_mixer,
                         TensorView& hidden_out,
                         float eps,
                         void* workspace,
                         size_t workspace_bytes,
                         void* cuda_stream) {
  TensorView empty_inj;
  return hc_pre_mix_bf16(hc_stream_in, final_mixer, hidden_out, empty_inj,
                         eps, workspace, workspace_bytes, cuda_stream);
}

Status mtp_input_fuse_bf16(const TensorView& token_embed_bf16,
                           const TensorView& prev_hc_stream_bf16,
                           const TensorView& pre_fc_norm_embed,
                           const TensorView& pre_fc_norm_hidden,
                           const QuantLinearDesc& fc_embedding,
                           const QuantLinearDesc& fc_hidden,
                           TensorView& out_mtp_hc_stream_bf16,
                           float eps,
                           void* workspace,
                           size_t workspace_bytes,
                           void* cuda_stream) {
  if (token_embed_bf16.empty() || prev_hc_stream_bf16.empty() ||
      pre_fc_norm_embed.empty() || pre_fc_norm_hidden.empty() ||
      fc_embedding.qweight.empty() || fc_hidden.qweight.empty() ||
      out_mtp_hc_stream_bf16.empty()) {
    return Status::error("ops::mtp_input_fuse_bf16: empty tensor");
  }
  const int32_t total_T = static_cast<int32_t>(tensor_rows(token_embed_bf16));
  const int32_t H = static_cast<int32_t>(tensor_last_dim(token_embed_bf16));       // 2048
  const int32_t hc_dim = static_cast<int32_t>(tensor_last_dim(prev_hc_stream_bf16));  // 8192
  const int32_t hc_count = hc_dim / H;                                             // 4
  if (total_T == 0) return Status::ok();

  // Workspace per token: e_norm [H], e_proj [H], h_norm [hc_dim], h_proj [hc_dim]
  const size_t per_tok = static_cast<size_t>(2 * H + 2 * hc_dim) * 2ULL + 1024ULL;
  const size_t reserve_lin = (workspace_bytes >= 24ULL * 1024 * 1024) ? (12ULL * 1024 * 1024) : 0ULL;
  const size_t avail = (workspace_bytes > reserve_lin) ? (workspace_bytes - reserve_lin) : workspace_bytes;
  int32_t max_T = static_cast<int32_t>(avail / per_tok);
  if (max_T <= 0) return Status::error("ops::mtp_input_fuse_bf16: insufficient workspace");
  max_T = std::min(total_T, max_T);

  cudaStream_t stream = as_stream(cuda_stream);
  for (int32_t t0 = 0; t0 < total_T; t0 += max_T) {
    const int32_t T = std::min(max_T, total_T - t0);
    const size_t e_bytes = (static_cast<size_t>(T) * H * 2 + 255ULL) & ~255ULL;
    const size_t h_bytes = (static_cast<size_t>(T) * hc_dim * 2 + 255ULL) & ~255ULL;
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    TensorView e_norm = TensorView::make_contiguous(ws, {T, H}, DType::BF16, MemorySpace::Device, token_embed_bf16.device_id);
    TensorView e_proj = TensorView::make_contiguous(ws + e_bytes, {T, H}, DType::BF16, MemorySpace::Device, token_embed_bf16.device_id);
    TensorView h_norm = TensorView::make_contiguous(ws + 2 * e_bytes, {T, hc_dim}, DType::BF16, MemorySpace::Device, prev_hc_stream_bf16.device_id);
    TensorView h_proj = TensorView::make_contiguous(ws + 2 * e_bytes + h_bytes, {T * hc_count, H}, DType::BF16, MemorySpace::Device, prev_hc_stream_bf16.device_id);
    void* rem_ws = ws + 2 * e_bytes + 2 * h_bytes;
    size_t rem_bytes = workspace_bytes - (2 * e_bytes + 2 * h_bytes);

    TensorView e_in = TensorView::make_contiguous(
        token_embed_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * H,
        {T, H}, DType::BF16, MemorySpace::Device, token_embed_bf16.device_id);
    TensorView h_in = TensorView::make_contiguous(
        prev_hc_stream_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * hc_dim,
        {T, hc_dim}, DType::BF16, MemorySpace::Device, prev_hc_stream_bf16.device_id);
    TensorView out_slice = TensorView::make_contiguous(
        out_mtp_hc_stream_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(t0) * hc_dim,
        {T, hc_dim}, DType::BF16, MemorySpace::Device, out_mtp_hc_stream_bf16.device_id);

    // 1. e = fc_embedding(GemmaRMSNorm_1p(embed, 2048))
    auto st = rmsnorm_bf16(e_in, pre_fc_norm_embed, e_norm, eps, /*gemma_plus_one=*/true, 0, cuda_stream);
    if (!st) return st;
    st = quant_linear_bf16(e_norm, fc_embedding, e_proj, false, rem_ws, rem_bytes, cuda_stream);
    if (!st) return st;

    // 2. h = fc_hidden(GemmaRMSNorm_1p_ungrouped(H_prev_8192, 8192).view(T*4, 2048))
    // CRITICAL: pre_fc_norm_hidden is UNGROUPED full-8192 GemmaRMSNorm (group_size = 0)!
    st = rmsnorm_bf16(h_in, pre_fc_norm_hidden, h_norm, eps, /*gemma_plus_one=*/true, 0, cuda_stream);
    if (!st) return st;
    TensorView h_norm_4x = TensorView::make_contiguous(
        h_norm.data, {T * hc_count, H}, DType::BF16, MemorySpace::Device, prev_hc_stream_bf16.device_id);
    st = quant_linear_bf16(h_norm_4x, fc_hidden, h_proj, false, rem_ws, rem_bytes, cuda_stream);
    if (!st) return st;

    // 3. H_mtp_in = (e.unsqueeze(-2) + h).view(T, 8192)
    int64_t total = static_cast<int64_t>(T) * hc_count * H;
    mtp_add_embed_streams_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        e_proj.as<__nv_bfloat16>(), h_proj.as<__nv_bfloat16>(),
        out_slice.as<__nv_bfloat16>(), T, hc_count, H);
    st = cuda_status(cudaGetLastError(), "mtp_add_embed_streams_kernel");
    if (!st) return st;
  }
  return Status::ok();
}

Status ple_conv_gate_bf16(const TensorView& engram_emb_bf16,
                          const TensorView& hc_stream_in,
                          const QuantLinearDesc& key_proj,
                          const QuantLinearDesc& val_proj,
                          const TensorView& conv1d_weight,
                          const TensorView& norm_query,
                          const TensorView& norm_key,
                          const TensorView& norm_conv,
                          TensorView& conv_state_inout,
                          TensorView& hc_stream_out,
                          float eps,
                          void* workspace,
                          size_t workspace_bytes,
                          void* cuda_stream) {
  if (engram_emb_bf16.empty() || hc_stream_in.empty() || key_proj.qweight.empty() ||
      val_proj.qweight.empty() || conv1d_weight.empty() || norm_query.empty() ||
      norm_key.empty() || norm_conv.empty() || conv_state_inout.empty() || hc_stream_out.empty()) {
    return Status::error("ops::ple_conv_gate_bf16: empty tensor");
  }
  const int32_t total_T = static_cast<int32_t>(tensor_rows(hc_stream_in));
  if (total_T == 0) return Status::ok();
  const int32_t hc_dim = static_cast<int32_t>(tensor_last_dim(hc_stream_in));       // 8192
  const int32_t embed_dim = static_cast<int32_t>(tensor_last_dim(engram_emb_bf16)); // 2048
  const int32_t H = val_proj.out_features > 0 ? val_proj.out_features : 2048;       // 2048
  const int32_t hc_count = hc_dim / H;                                              // 4
  const int32_t batch_size = static_cast<int32_t>(conv_state_inout.shape[0]);
  const int32_t state_len = static_cast<int32_t>(conv_state_inout.shape[conv_state_inout.ndim - 1]);  // 9
  const int32_t kernel_size = static_cast<int32_t>(conv1d_weight.shape[conv1d_weight.ndim - 1]);      // 4
  const int32_t dilation = (kernel_size > 1) ? (state_len / (kernel_size - 1)) : 1;                   // 3
  const int32_t total_seq = total_T / batch_size;
  cudaStream_t stream = as_stream(cuda_stream);

  // Sub-chunk along seq_len so even T=2048 fits cleanly inside a 64 MiB workspace (with room for W8 strip dequant!)
  const size_t per_step_bytes = static_cast<size_t>(batch_size) * (4ULL * hc_dim + H) * 2ULL + 2048ULL;
  const size_t reserve_lin = (workspace_bytes >= 32ULL * 1024 * 1024) ? (16ULL * 1024 * 1024) : 0ULL;
  const size_t avail = (workspace_bytes > reserve_lin) ? (workspace_bytes - reserve_lin) : workspace_bytes;
  int32_t max_seq_chunk = static_cast<int32_t>(avail / per_step_bytes);
  if (max_seq_chunk <= 0) {
    return Status::error("ops::ple_conv_gate_bf16: insufficient workspace");
  }
  max_seq_chunk = std::min(total_seq, max_seq_chunk);
  // Note: for batch_size > 1 with chunking we'd need strided batch views; in inference batch_size == 1 during prefill.
  if (batch_size > 1 && max_seq_chunk < total_seq) {
    return Status::error("ops::ple_conv_gate_bf16: insufficient workspace for multi-batch prefill");
  }

  for (int32_t s0 = 0; s0 < total_seq; s0 += max_seq_chunk) {
    const int32_t S = std::min(max_seq_chunk, total_seq - s0);
    const int32_t T = batch_size * S;
    const size_t hc_bytes = (static_cast<size_t>(T) * hc_dim * 2 + 255ULL) & ~255ULL;
    const size_t v_bytes = (static_cast<size_t>(T) * H * 2 + 255ULL) & ~255ULL;

    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    TensorView k_buf = TensorView::make_contiguous(ws, {T, hc_dim}, DType::BF16, MemorySpace::Device, hc_stream_in.device_id);
    TensorView q_buf = TensorView::make_contiguous(ws + hc_bytes, {T, hc_dim}, DType::BF16, MemorySpace::Device, hc_stream_in.device_id);
    TensorView gv_buf = TensorView::make_contiguous(ws + 2 * hc_bytes, {T, hc_dim}, DType::BF16, MemorySpace::Device, hc_stream_in.device_id);
    TensorView gv_norm_buf = TensorView::make_contiguous(ws + 3 * hc_bytes, {T, hc_dim}, DType::BF16, MemorySpace::Device, hc_stream_in.device_id);
    TensorView v_buf = TensorView::make_contiguous(ws + 4 * hc_bytes, {T, H}, DType::BF16, MemorySpace::Device, hc_stream_in.device_id);
    void* rem_ws = ws + 4 * hc_bytes + v_bytes;
    size_t rem_bytes = workspace_bytes - (4 * hc_bytes + v_bytes);

    TensorView eng_slice = TensorView::make_contiguous(
        engram_emb_bf16.as<__nv_bfloat16>() + static_cast<int64_t>(s0) * embed_dim,
        {T, embed_dim}, DType::BF16, MemorySpace::Device, engram_emb_bf16.device_id);
    TensorView hc_in_slice = TensorView::make_contiguous(
        hc_stream_in.as<__nv_bfloat16>() + static_cast<int64_t>(s0) * hc_dim,
        {T, hc_dim}, DType::BF16, MemorySpace::Device, hc_stream_in.device_id);
    TensorView hc_out_slice = TensorView::make_contiguous(
        hc_stream_out.as<__nv_bfloat16>() + static_cast<int64_t>(s0) * hc_dim,
        {T, hc_dim}, DType::BF16, MemorySpace::Device, hc_stream_out.device_id);

    auto st = quant_linear_bf16(eng_slice, key_proj, k_buf, false, rem_ws, rem_bytes, cuda_stream);
    if (!st) return st;
    st = quant_linear_bf16(eng_slice, val_proj, v_buf, false, rem_ws, rem_bytes, cuda_stream);
    if (!st) return st;

    st = rmsnorm_bf16(k_buf, norm_key, k_buf, eps, /*gemma_plus_one=*/true, H, cuda_stream);
    if (!st) return st;
    st = rmsnorm_bf16(hc_in_slice, norm_query, q_buf, eps, /*gemma_plus_one=*/true, H, cuda_stream);
    if (!st) return st;

    ple_signed_sqrt_gate_kernel<<<T * hc_count, 256, 0, stream>>>(
        k_buf.as<__nv_bfloat16>(), q_buf.as<__nv_bfloat16>(),
        v_buf.as<__nv_bfloat16>(), gv_buf.as<__nv_bfloat16>(),
        T, hc_count, H);
    st = cuda_status(cudaGetLastError(), "ple_signed_sqrt_gate_kernel");
    if (!st) return st;

    st = rmsnorm_bf16(gv_buf, norm_conv, gv_norm_buf, eps, /*gemma_plus_one=*/true, H, cuda_stream);
    if (!st) return st;

    int64_t total_bc = static_cast<int64_t>(batch_size) * hc_dim;
    ple_dilated_conv1d_combine_kernel<<<static_cast<int>((total_bc + 255) / 256), 256, 0, stream>>>(
        hc_in_slice.as<__nv_bfloat16>(), gv_buf.as<__nv_bfloat16>(), gv_norm_buf.as<__nv_bfloat16>(),
        conv1d_weight.as<__nv_bfloat16>(), conv_state_inout.as<__nv_bfloat16>(),
        hc_out_slice.as<__nv_bfloat16>(), batch_size, S, hc_dim, kernel_size, dilation);
    st = cuda_status(cudaGetLastError(), "ple_dilated_conv1d_combine_kernel");
    if (!st) return st;
  }
  return Status::ok();
}

Status moe_router_topk_bf16(const TensorView& hidden,
                            const TensorView& router_weight,
                            TensorView& topk_ids,
                            TensorView& topk_weights,
                            int32_t top_k,
                            bool norm_topk_prob,
                            void* cuda_stream) {
  if (hidden.empty() || router_weight.empty() || topk_ids.empty() || topk_weights.empty()) {
    return Status::error("ops::moe_router_topk_bf16: empty tensor");
  }
  const int32_t T = static_cast<int32_t>(tensor_rows(hidden));
  const int32_t H = static_cast<int32_t>(tensor_last_dim(hidden));
  const int32_t E = static_cast<int32_t>(router_weight.shape[0]);
  if (top_k <= 0 || top_k > 32 || top_k > E) {
    return Status::error("ops::moe_router_topk_bf16: invalid top_k");
  }
  const bool weights_bf16 = (topk_weights.dtype == DType::BF16);
  cudaStream_t stream = as_stream(cuda_stream);
  const bool aligned16 = ((H & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(hidden.data) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(router_weight.data) & 15u) == 0);
  if (T >= 1 && T <= 4 && E <= 512 && H >= 512 && aligned16) {
    float* d_logits = nullptr;
    auto st_sym = cuda_status(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_logits), g_router_logits_buf),
                              "cudaGetSymbolAddress(g_router_logits_buf)");
    if (st_sym) {
      const int blocks = (E + 3) / 4;  // 2 warps/row = 4 rows/CTA -> 64 CTAs for E=256!
      if (T == 1) {
        moe_router_gemv_f32_batched_kernel<1, 2><<<blocks, 256, 0, stream>>>(
            hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(), d_logits, E, H);
      } else if (T == 2) {
        moe_router_gemv_f32_batched_kernel<2, 2><<<blocks, 256, 0, stream>>>(
            hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(), d_logits, E, H);
      } else if (T == 3) {
        moe_router_gemv_f32_batched_kernel<3, 2><<<blocks, 256, 0, stream>>>(
            hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(), d_logits, E, H);
      } else {
        moe_router_gemv_f32_batched_kernel<4, 2><<<blocks, 256, 0, stream>>>(
            hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(), d_logits, E, H);
      }
      auto st = cuda_status(cudaGetLastError(), "moe_router_gemv_f32_batched_kernel");
      if (!st) return st;
      moe_router_softmax_topk_from_logits_kernel<<<T, 256, static_cast<size_t>(E) * sizeof(float), stream>>>(
          d_logits, topk_ids.as<int32_t>(), topk_weights.data, weights_bf16, E, top_k, norm_topk_prob);
      return cuda_status(cudaGetLastError(), "moe_router_softmax_topk_from_logits_kernel");
    }
  }
  const size_t smem_bytes = ((H + 7) & ~7) * sizeof(__nv_bfloat16) + E * sizeof(float);
  moe_router_topk_bf16_kernel<<<T, 256, smem_bytes, stream>>>(
      hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(),
      topk_ids.as<int32_t>(), topk_weights.data, weights_bf16,
      E, H, top_k, norm_topk_prob);
  return cuda_status(cudaGetLastError(), "moe_router_topk_bf16_kernel");
}

Status quant_linear_bf16(const TensorView& input,
                         const QuantLinearDesc& weight,
                         TensorView& output,
                         bool use_fp16_acc,
                         void* workspace,
                         size_t workspace_bytes,
                         void* cuda_stream) {
  if (input.empty() || weight.qweight.empty() || output.empty()) {
    return Status::error("ops::quant_linear_bf16: empty tensor");
  }
  const int32_t M_rows = static_cast<int32_t>(tensor_rows(input));
  switch (weight.scheme) {
    case QuantScheme::MarlinW4A16_G128:
    case QuantScheme::MarlinW4A16_G64:
      if (M_rows >= 64 && workspace != nullptr && workspace_bytes >= 16ULL * 1024 * 1024) {
        return internal::prefill_tc_linear_bf16(input, weight, output, use_fp16_acc,
                                                workspace, workspace_bytes, cuda_stream);
      }
      return moe::marlin_gemm_w4a16(input, weight, output, use_fp16_acc,
                                    workspace, workspace_bytes, cuda_stream);
    case QuantScheme::W8A16_PerChannel:
    case QuantScheme::W8A16_G128:
      if (M_rows > 16 && workspace != nullptr && workspace_bytes >= 2ULL * 1024 * 1024) {
        return internal::prefill_tc_linear_bf16(input, weight, output, use_fp16_acc,
                                                workspace, workspace_bytes, cuda_stream);
      }
      return w8a16_linear(input, weight, output, use_fp16_acc,
                          workspace, workspace_bytes, as_stream(cuda_stream));
    case QuantScheme::None: {
      const int32_t M = static_cast<int32_t>(tensor_rows(input));
      const int32_t K = weight.in_features > 0 ? weight.in_features
                                               : static_cast<int32_t>(tensor_last_dim(input));
      const int32_t N = weight.out_features > 0 ? weight.out_features
                                                : static_cast<int32_t>(weight.qweight.shape[0]);
      const __nv_bfloat16* bias = weight.bias.empty() ? nullptr : weight.bias.as<__nv_bfloat16>();
      return dense_bf16_linear(input.as<__nv_bfloat16>(), weight.qweight.as<__nv_bfloat16>(),
                               bias, output.as<__nv_bfloat16>(), M, N, K, use_fp16_acc,
                               input.device_id, as_stream(cuda_stream));
    }
    default:
      return Status::error("ops::quant_linear_bf16: unsupported QuantScheme");
  }
}

Status dequant_fp8_e4m3_to_bf16(const TensorView& src_fp8,
                                const TensorView& scales_fp16,
                                TensorView& dst_bf16,
                                int32_t group_size,
                                void* cuda_stream) {
  if (src_fp8.empty() || scales_fp16.empty() || dst_bf16.empty()) {
    return Status::error("ops::dequant_fp8_e4m3_to_bf16: empty tensor");
  }
  const int64_t numel = src_fp8.numel();
  const int32_t g = (group_size > 0) ? group_size : static_cast<int32_t>(tensor_last_dim(src_fp8));
  dequant_fp8_e4m3_to_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, as_stream(cuda_stream)>>>(
      src_fp8.as<uint8_t>(), scales_fp16.data, scales_fp16.dtype,
      dst_bf16.as<__nv_bfloat16>(), numel, g);
  return cuda_status(cudaGetLastError(), "dequant_fp8_e4m3_to_bf16");
}

Status quant_bf16_to_fp8_e4m3(const TensorView& src_bf16,
                              TensorView& dst_fp8,
                              TensorView& dst_scales_fp16,
                              int32_t group_size,
                              void* cuda_stream) {
  if (src_bf16.empty() || dst_fp8.empty() || dst_scales_fp16.empty()) {
    return Status::error("ops::quant_bf16_to_fp8_e4m3: empty tensor");
  }
  const int32_t g = (group_size > 0) ? group_size : static_cast<int32_t>(tensor_last_dim(src_bf16));
  const int64_t num_groups = src_bf16.numel() / g;
  constexpr int kThreads = 256;
  constexpr int kWarpsPerBlk = kThreads / 32;
  int blocks = static_cast<int>((num_groups + kWarpsPerBlk - 1) / kWarpsPerBlk);
  quant_bf16_to_fp8_e4m3_kernel<<<blocks, kThreads, 0, as_stream(cuda_stream)>>>(
      src_bf16.as<__nv_bfloat16>(), dst_fp8.as<uint8_t>(),
      dst_scales_fp16.data, dst_scales_fp16.dtype, num_groups, g);
  return cuda_status(cudaGetLastError(), "quant_bf16_to_fp8_e4m3");
}

Status quant_bf16_to_fp4_qat(const TensorView& src_bf16,
                             TensorView& dst_fp4_packed,
                             TensorView& dst_scales_fp16,
                             int32_t group_size,
                             void* cuda_stream) {
  if (src_bf16.empty() || dst_fp4_packed.empty() || dst_scales_fp16.empty()) {
    return Status::error("ops::quant_bf16_to_fp4_qat: empty tensor");
  }
  const int32_t g = (group_size > 0) ? group_size : 16;
  if ((g & 1) != 0) {
    return Status::error("ops::quant_bf16_to_fp4_qat: group_size must be even");
  }
  const int64_t num_groups = src_bf16.numel() / g;
  constexpr int kThreads = 256;
  constexpr int kWarpsPerBlk = kThreads / 32;
  int blocks = static_cast<int>((num_groups + kWarpsPerBlk - 1) / kWarpsPerBlk);
  quant_bf16_to_fp4_qat_kernel<<<blocks, kThreads, 0, as_stream(cuda_stream)>>>(
      src_bf16.as<__nv_bfloat16>(), dst_fp4_packed.as<uint8_t>(),
      dst_scales_fp16.data, dst_scales_fp16.dtype, num_groups, g);
  return cuda_status(cudaGetLastError(), "quant_bf16_to_fp4_qat");
}

Status sample_tokens(const TensorView& logits,
                     const SamplingParams& params,
                     TensorView& out_token_ids,
                     void* cuda_stream) {
  if (logits.empty() || out_token_ids.empty()) {
    return Status::error("ops::sample_tokens: empty tensor");
  }
  const int32_t batch = static_cast<int32_t>(tensor_rows(logits));
  const int32_t vocab = static_cast<int32_t>(tensor_last_dim(logits));
  sample_tokens_kernel<<<batch, 256, 0, as_stream(cuda_stream)>>>(
      logits.data, logits.dtype, vocab,
      params.temperature, params.top_p, params.top_k, params.seed,
      out_token_ids.as<int32_t>());
  return cuda_status(cudaGetLastError(), "sample_tokens_kernel");
}

Status apply_sampling_penalties(TensorView& logits,
                                const int32_t* d_seen_ids,
                                const int32_t* d_seen_counts,
                                int32_t num_unique,
                                float repetition_penalty,
                                float frequency_penalty,
                                float presence_penalty,
                                void* cuda_stream) {
  if (logits.empty() || !d_seen_ids || !d_seen_counts || num_unique <= 0) {
    return Status::ok();
  }
  if (repetition_penalty == 1.0f && frequency_penalty == 0.0f && presence_penalty == 0.0f) {
    return Status::ok();
  }
  const int32_t batch = static_cast<int32_t>(tensor_rows(logits));
  const int32_t vocab = static_cast<int32_t>(tensor_last_dim(logits));
  const int32_t blocks_x = (num_unique + 255) / 256;
  dim3 grid(blocks_x, batch);
  apply_sampling_penalties_kernel<<<grid, 256, 0, as_stream(cuda_stream)>>>(
      logits.data, logits.dtype, vocab, d_seen_ids, d_seen_counts, num_unique,
      repetition_penalty, frequency_penalty, presence_penalty);
  return cuda_status(cudaGetLastError(), "apply_sampling_penalties_kernel");
}

Status mtp_verify_tokens(const TensorView& target_logits,
                         const TensorView& draft_tokens,
                         const SamplingParams& params,
                         TensorView& accepted_tokens,
                         TensorView& num_accepted_out,
                         void* cuda_stream) {
  if (target_logits.empty() || draft_tokens.empty() ||
      accepted_tokens.empty() || num_accepted_out.empty()) {
    return Status::error("ops::mtp_verify_tokens: empty tensor");
  }
  const int32_t K = static_cast<int32_t>(draft_tokens.numel());
  const int32_t rows = static_cast<int32_t>(tensor_rows(target_logits));
  if (rows < K + 1) {
    return Status::error("ops::mtp_verify_tokens: target_logits must have at least K+1 rows");
  }
  auto st = sample_tokens(target_logits, params, accepted_tokens, cuda_stream);
  if (!st) return st;
  mtp_accept_compare_kernel<<<1, 1, 0, as_stream(cuda_stream)>>>(
      accepted_tokens.as<int32_t>(),
      draft_tokens.as<int32_t>(),
      K,
      accepted_tokens.as<int32_t>(),
      num_accepted_out.as<int32_t>());
  return cuda_status(cudaGetLastError(), "mtp_accept_compare_kernel");
}

Status apply_mrope_batched_bf16(TensorView& q_inout,
                                TensorView& k_inout,
                                const int32_t* d_pos_ids_3d,
                                const int32_t* d_slot_ids,
                                const int32_t* d_start_pos_per_slot,
                                const int32_t* d_mrope_delta_per_slot,
                                int32_t batch_size,
                                double rope_theta,
                                float partial_rotary_factor,
                                bool mrope_interleaved,
                                const std::array<int32_t, 3>& mrope_section,
                                void* cuda_stream) {
  if (batch_size <= 0) return Status::ok();
  if (q_inout.empty()) {
    return Status::error("ops::apply_mrope_batched_bf16: empty Q");
  }
  if (d_pos_ids_3d == nullptr && d_start_pos_per_slot == nullptr) {
    return Status::error("ops::apply_mrope_batched_bf16: require d_pos_ids_3d or d_start_pos_per_slot");
  }
  if (q_inout.ndim < 3 || q_inout.ndim > 4) {
    return Status::error("ops::apply_mrope_batched_bf16: Q must be 3D [B,H,D] or 4D [B,1,H,D]");
  }
  const int32_t num_q_heads = static_cast<int32_t>(q_inout.shape[q_inout.ndim - 2]);
  const int32_t head_dim = static_cast<int32_t>(q_inout.shape[q_inout.ndim - 1]);
  const int32_t num_k_heads = k_inout.empty()
                                  ? 0
                                  : static_cast<int32_t>(k_inout.shape[k_inout.ndim - 2]);
  const int32_t rotary_dim = static_cast<int32_t>(std::lround(head_dim * partial_rotary_factor));
  if (rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 || (rotary_dim >> 1) > 128) {
    return Status::error("ops::apply_mrope_batched_bf16: invalid rotary_dim");
  }

  cudaStream_t stream = as_stream(cuda_stream);
  apply_mrope_batched_bf16_kernel<<<batch_size, 256, 0, stream>>>(
      q_inout.as<__nv_bfloat16>(),
      k_inout.empty() ? nullptr : k_inout.as<__nv_bfloat16>(),
      d_pos_ids_3d,
      d_slot_ids,
      d_start_pos_per_slot,
      d_mrope_delta_per_slot,
      batch_size,
      num_q_heads,
      num_k_heads,
      head_dim,
      rotary_dim,
      rope_theta,
      mrope_interleaved,
      mrope_section[0],
      mrope_section[1],
      mrope_section[2]);
  return cuda_status(cudaGetLastError(), "apply_mrope_batched_bf16");
}

Status ple_conv_gate_batched_bf16(const TensorView& engram_emb_bf16,
                                  const TensorView& hc_stream_in,
                                  const QuantLinearDesc& key_proj,
                                  const QuantLinearDesc& val_proj,
                                  const TensorView& conv1d_weight,
                                  const TensorView& norm_query,
                                  const TensorView& norm_key,
                                  const TensorView& norm_conv,
                                  TensorView& conv_states_pool,
                                  const int32_t* d_slot_ids,
                                  int32_t batch_size,
                                  TensorView& hc_stream_out,
                                  float eps,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  void* cuda_stream) {
  if (batch_size <= 0) return Status::ok();
  if (engram_emb_bf16.empty() || hc_stream_in.empty() || key_proj.qweight.empty() ||
      val_proj.qweight.empty() || conv1d_weight.empty() || norm_query.empty() ||
      norm_key.empty() || norm_conv.empty() || conv_states_pool.empty() || hc_stream_out.empty()) {
    return Status::error("ops::ple_conv_gate_batched_bf16: empty tensor");
  }
  const int32_t hc_dim = static_cast<int32_t>(tensor_last_dim(hc_stream_in));        // 8192
  const int32_t embed_dim = static_cast<int32_t>(tensor_last_dim(engram_emb_bf16));  // 2048
  const int32_t H = val_proj.out_features > 0 ? val_proj.out_features : 2048;        // 2048
  const int32_t hc_count = hc_dim / H;                                               // 4
  const int32_t max_slots = static_cast<int32_t>(conv_states_pool.shape[0]);
  const int32_t state_len =
      static_cast<int32_t>(conv_states_pool.shape[conv_states_pool.ndim - 1]);       // 9
  const int32_t kernel_size =
      static_cast<int32_t>(conv1d_weight.shape[conv1d_weight.ndim - 1]);             // 4
  const int32_t dilation = (kernel_size > 1) ? (state_len / (kernel_size - 1)) : 1;  // 3
  if (batch_size > max_slots || state_len > 16 || kernel_size > 4) {
    return Status::error("ops::ple_conv_gate_batched_bf16: invalid batch_size or conv state/kernel shape");
  }

  const size_t hc_bytes = (static_cast<size_t>(batch_size) * hc_dim * 2ULL + 255ULL) & ~255ULL;
  const size_t v_bytes = (static_cast<size_t>(batch_size) * H * 2ULL + 255ULL) & ~255ULL;
  const size_t act_bytes = 4ULL * hc_bytes + v_bytes;
  if (workspace == nullptr || workspace_bytes < act_bytes) {
    return Status::error("ops::ple_conv_gate_batched_bf16: insufficient workspace");
  }

  uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
  const int8_t dev = hc_stream_in.device_id;
  TensorView k_buf = TensorView::make_contiguous(ws, {batch_size, hc_dim}, DType::BF16,
                                                 MemorySpace::Device, dev);
  TensorView q_buf = TensorView::make_contiguous(ws + hc_bytes, {batch_size, hc_dim}, DType::BF16,
                                                 MemorySpace::Device, dev);
  TensorView gv_buf = TensorView::make_contiguous(ws + 2 * hc_bytes, {batch_size, hc_dim}, DType::BF16,
                                                  MemorySpace::Device, dev);
  TensorView gv_norm_buf = TensorView::make_contiguous(ws + 3 * hc_bytes, {batch_size, hc_dim}, DType::BF16,
                                                       MemorySpace::Device, dev);
  TensorView v_buf = TensorView::make_contiguous(ws + 4 * hc_bytes, {batch_size, H}, DType::BF16,
                                                 MemorySpace::Device, dev);
  void* rem_ws = ws + act_bytes;
  size_t rem_bytes = workspace_bytes - act_bytes;

  TensorView eng_view = TensorView::make_contiguous(
      engram_emb_bf16.data, {batch_size, embed_dim}, DType::BF16, MemorySpace::Device, engram_emb_bf16.device_id);
  TensorView hc_in_view = TensorView::make_contiguous(
      hc_stream_in.data, {batch_size, hc_dim}, DType::BF16, MemorySpace::Device, hc_stream_in.device_id);
  TensorView hc_out_view = TensorView::make_contiguous(
      hc_stream_out.data, {batch_size, hc_dim}, DType::BF16, MemorySpace::Device, hc_stream_out.device_id);

  // Share 100% of key_proj & val_proj weight reads across all B tokens via batched W4/W8/BF16 GEMV!
  auto st = quant_linear_bf16(eng_view, key_proj, k_buf, false, rem_ws, rem_bytes, cuda_stream);
  if (!st) return st;
  st = quant_linear_bf16(eng_view, val_proj, v_buf, false, rem_ws, rem_bytes, cuda_stream);
  if (!st) return st;

  st = rmsnorm_bf16(k_buf, norm_key, k_buf, eps, /*gemma_plus_one=*/true, H, cuda_stream);
  if (!st) return st;
  st = rmsnorm_bf16(hc_in_view, norm_query, q_buf, eps, /*gemma_plus_one=*/true, H, cuda_stream);
  if (!st) return st;

  cudaStream_t stream = as_stream(cuda_stream);
  ple_signed_sqrt_gate_kernel<<<batch_size * hc_count, 256, 0, stream>>>(
      k_buf.as<__nv_bfloat16>(), q_buf.as<__nv_bfloat16>(),
      v_buf.as<__nv_bfloat16>(), gv_buf.as<__nv_bfloat16>(),
      batch_size, hc_count, H);
  st = cuda_status(cudaGetLastError(), "ple_signed_sqrt_gate_kernel");
  if (!st) return st;

  st = rmsnorm_bf16(gv_buf, norm_conv, gv_norm_buf, eps, /*gemma_plus_one=*/true, H, cuda_stream);
  if (!st) return st;

  const int64_t total_bc = static_cast<int64_t>(batch_size) * hc_dim;
  ple_dilated_conv1d_combine_batched_kernel<<<static_cast<int>((total_bc + 255) / 256), 256, 0, stream>>>(
      hc_in_view.as<__nv_bfloat16>(), gv_buf.as<__nv_bfloat16>(), gv_norm_buf.as<__nv_bfloat16>(),
      conv1d_weight.as<__nv_bfloat16>(), conv_states_pool.as<__nv_bfloat16>(),
      d_slot_ids, hc_out_view.as<__nv_bfloat16>(),
      batch_size, max_slots, hc_dim, kernel_size, dilation);
  return cuda_status(cudaGetLastError(), "ple_dilated_conv1d_combine_batched_kernel");
}

}  // namespace ait::kernels::ops
