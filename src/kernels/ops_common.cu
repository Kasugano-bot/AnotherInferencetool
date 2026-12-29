#include "ait/kernels.h"
#include "cuda_helpers.cuh"
#include "decode_projections.cuh"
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

// Exact binary64 values of the single-row CUDA expression
// 1.0 / pow(10000000.0, (2.0 * j) / 64.0), j=0..31. Positions are
// multiplied in double before converting the angle to float.
__device__ __constant__ double qwen4_inv_freq[32] = {
    0x1p+0, 0x1.3566562253c7dp-1, 0x1.75f034d79e964p-2, 0x1.c3f06b4e265cep-3,
    0x1.111aedafb9a9dp-3, 0x1.4a12ad8379eb7p-4, 0x1.8eec7def5d56bp-5, 0x1.e222ec75094e2p-6,
    0x1.235a71c5ee5ccp-6, 0x1.6020a364b1284p-7, 0x1.a99428b3d26b2p-8, 0x1.012cfaad0da13p-8,
    0x1.36d219065ac0bp-9, 0x1.77a7d87ee61bp-10, 0x1.c603c39630445p-11, 0x1.125c04ab2d71fp-11,
    0x1.4b96be9c2da2cp-12, 0x1.90c181b38fe22p-13, 0x1.e459c57e28a47p-14, 0x1.24b0fd0e890d4p-14,
    0x1.61bea2721385fp-15, 0x1.ab88830de4ad6p-16, 0x1.025b57369650cp-16, 0x1.383f8796f72a9p-17,
    0x1.7961810874a9dp-18, 0x1.c8198c91f9fccp-19, 0x1.139e9527f964ep-19, 0x1.4d1c97f4e952fp-20,
    0x1.9298ace36f12ep-21, 0x1.e69338f8adcd3p-22, 0x1.26091b11c8665p-22, 0x1.635e883bbc817p-23,
};

template <int Dim>
__device__ __forceinline__ void normalize_rotary_head(
    __nv_bfloat16* data, const void* weight, bool fp32, float eps, float cosine, float sine) {
  const int lane = threadIdx.x & 31;
  float x[Dim / 32], sum = 0.0f;
  #pragma unroll
  for (int i = 0; i < Dim / 32; ++i) {
    x[i] = bf16_to_f32(data[i * 32 + lane]);
    sum += x[i] * x[i];
  }
  const float inv = rsqrtf(warp_reduce_sum(sum) / static_cast<float>(Dim) + eps);
  // Preserve the BF16 rounding boundary between RMSNorm and rotation.
  #pragma unroll
  for (int i = 0; i < Dim / 32; ++i) {
    const int j = i * 32 + lane;
    const float w = fp32 ? static_cast<const float*>(weight)[j]
                         : bf16_to_f32(static_cast<const __nv_bfloat16*>(weight)[j]);
    const auto y = f32_to_bf16(x[i] * inv * (1.f + w));
    if (i < 2) x[i] = bf16_to_f32(y);
    else data[j] = y;
  }
  data[lane] = f32_to_bf16(x[0] * cosine - x[1] * sine);
  data[lane + 32] = f32_to_bf16(x[1] * cosine + x[0] * sine);
}

// One warp per head, including the four indexer heads. Each lane owns
// exactly one rotary pair. No intermediate normalized Q/K tensors.
__global__ void qsa_norm_mrope_kernel(
    __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* index_q,
    const void* q_norm, const void* k_norm, const void* index_norm, int fp32,
    QsaPositions pos, int rows, float eps) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int row = warp / 13;
  if (row >= rows) return;
  const int head = warp % 13;
  const int lane = threadIdx.x & 31;
  int position;
  if (pos.packed) {
    // Interleaved sections (11, 11, 10), with a temporal fallback.
    const int dim = lane % 3;
    const int first = row / pos.steps * pos.steps;
    position = pos.packed[first * 2 + row + dim * pos.steps];
  } else {
    const int slot = pos.slot_ids ? pos.slot_ids[row] : row;
    position = pos.starts[slot] + (pos.deltas ? pos.deltas[slot] : 0);
  }
  const float angle = static_cast<float>(static_cast<double>(position) * qwen4_inv_freq[lane]);
  float sn, cs;
  __sincosf(angle, &sn, &cs);
  const float c = bf16_to_f32(f32_to_bf16(cs)), s = bf16_to_f32(f32_to_bf16(sn));
  if (head < 8) {
    normalize_rotary_head<256>(q + (row * 8 + head) * 256, q_norm, fp32 & 1, eps, c, s);
  } else if (head == 8) {
    normalize_rotary_head<256>(k + row * 256, k_norm, fp32 & 2, eps, c, s);
  } else {
    normalize_rotary_head<128>(index_q + (row * 4 + head - 9) * 128, index_norm, fp32 & 4, eps, c, s);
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
// 5. High-Bandwidth Batched (M=1..16) BF16 & W8A16 Dense Linear Kernels (sm_86)
//    Reads each weight row ONCE across all M=1..16 tokens, uses conflict-free
//    SMEM-cached A + coalesced 16B uint4 weight loads + streaming 4B unpack!
// ===========================================================================
template <int kCapM, int kWarpsPerRow>
__global__ void bf16_gemv_batched_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int32_t actual_M,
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
  float acc[kCapM];
  #pragma unroll
  for (int m = 0; m < kCapM; ++m) acc[m] = 0.0f;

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
    for (int m = 0; m < kCapM; ++m) {
      if (m < actual_M) {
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
  }
  for (int32_t i = (vec_k << 3) + start; i < K; i += stride) {
    float bv = bf16_to_f32(b_row[i]);
    #pragma unroll
    for (int m = 0; m < kCapM; ++m) {
      if (m < actual_M) {
        acc[m] += bf16_to_f32(A[static_cast<int64_t>(m) * K + i]) * bv;
      }
    }
  }

  if constexpr (kWarpsPerRow == 1) {
    #pragma unroll
    for (int m = 0; m < kCapM; ++m) {
      if (m < actual_M) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
          if (bias) v += bf16_to_f32(bias[n]);
          C[static_cast<int64_t>(m) * N + n] = f32_to_bf16(v);
        }
      }
    }
  } else {
    __shared__ float s_red[kRowsPerBlk][kWarpsPerRow][kCapM];
    #pragma unroll
    for (int m = 0; m < kCapM; ++m) {
      if (m < actual_M) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) s_red[row_in_blk][w_in_row][m] = v;
      }
    }
    __syncthreads();
    if (w_in_row == 0 && lane < actual_M) {
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarpsPerRow; ++w) sum += s_red[row_in_blk][w][lane];
      if (bias) sum += bf16_to_f32(bias[n]);
      C[static_cast<int64_t>(lane) * N + n] = f32_to_bf16(sum);
    }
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

template <int kCapM>
inline Status launch_bf16_gemv_batched(const __nv_bfloat16* A,
                                       const __nv_bfloat16* B,
                                       const __nv_bfloat16* bias,
                                       __nv_bfloat16* C,
                                       int32_t actual_M,
                                       int32_t N,
                                       int32_t K,
                                       cudaStream_t stream) {
  if (N <= 64 && K >= 512) {
    // 8 warps/row = 1 CTA per output row (e.g. DeltaNet in_proj_a/b [16, 2048] -> 16 CTAs!)
    bf16_gemv_batched_kernel<kCapM, 8><<<N, 256, 0, stream>>>(A, B, bias, C, actual_M, N, K);
  } else if (N <= 512 && K >= 1024) {
    // 2 warps/row = 4 rows/CTA (e.g. MoE router [256, 2048] -> 64 CTAs!)
    bf16_gemv_batched_kernel<kCapM, 2><<<(N + 3) / 4, 256, 0, stream>>>(A, B, bias, C, actual_M, N, K);
  } else {
    bf16_gemv_batched_kernel<kCapM, 1><<<(N + 7) / 8, 256, 0, stream>>>(A, B, bias, C, actual_M, N, K);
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
  if (M == 1) return launch_bf16_gemv_batched<1>(A, B, bias, C, M, N, K, stream);
  if (M == 2) return launch_bf16_gemv_batched<2>(A, B, bias, C, M, N, K, stream);
  if (M == 3) return launch_bf16_gemv_batched<3>(A, B, bias, C, M, N, K, stream);
  if (M == 4) return launch_bf16_gemv_batched<4>(A, B, bias, C, M, N, K, stream);
  if (M == 5) return launch_bf16_gemv_batched<5>(A, B, bias, C, M, N, K, stream);
  if (M <= 8) return launch_bf16_gemv_batched<8>(A, B, bias, C, M, N, K, stream);
  if (M <= 12 && N <= 512) return launch_bf16_gemv_batched<12>(A, B, bias, C, M, N, K, stream);
  if (M <= 16 && N <= 512) return launch_bf16_gemv_batched<16>(A, B, bias, C, M, N, K, stream);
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

template <bool kIsFp8>
__device__ __forceinline__ void unpack_w8x4_scaled(uint32_t u,
                                                   const float* __restrict__ s_fp8_lut,
                                                   float scale,
                                                   float& f0,
                                                   float& f1,
                                                   float& f2,
                                                   float& f3) {
  if constexpr (kIsFp8) {
    f0 = s_fp8_lut[u & 0xffu] * scale;
    f1 = s_fp8_lut[(u >> 8) & 0xffu] * scale;
    f2 = s_fp8_lut[(u >> 16) & 0xffu] * scale;
    f3 = s_fp8_lut[u >> 24] * scale;
  } else {
    f0 = static_cast<float>(static_cast<int8_t>(u)) * scale;
    f1 = static_cast<float>(static_cast<int8_t>(u >> 8)) * scale;
    f2 = static_cast<float>(static_cast<int8_t>(u >> 16)) * scale;
    f3 = static_cast<float>(static_cast<int8_t>(u >> 24)) * scale;
  }
}

__device__ __forceinline__ float dot_bf16x4_f32(uint2 aq, float w0, float w1, float w2, float w3) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&aq);
  float2 f0 = __bfloat1622float2(b2[0]);
  float2 f1 = __bfloat1622float2(b2[1]);
  return fmaf(f0.x, w0, fmaf(f0.y, w1, fmaf(f1.x, w2, f1.y * w3)));
}

// Four warps per CTA. Reuse each G128 weight vector across the active
// rows, keeping each lane's four FP32 dots and the solo warp reduction.
// At larger batch sizes reuse each BF16 activation across kCols output
// columns too. This reduces the number of loads and FP32 conversions
// without changing the order of any output's dot product.
template <int kWidth, int kWarpsPerRow, bool kSilu = false,
          DecodeLayout Layout = DecodeLayout::Linear, int kM = 1, int kCols = 1>
__device__ __forceinline__ void w8a16_g128_tile(
    const uint4* __restrict__ activations, const uint4* __restrict__ weights,
    const __half* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    float inv_hc, int block, __nv_bfloat16* other = nullptr, int stride = 0) {
  static_assert(kWidth % (512 * kWarpsPerRow) == 0);
  constexpr int kVectors = kWidth / 16;
  constexpr int kRows = 4 / kWarpsPerRow;
  const int lane = threadIdx.x & 31;
  const int local_row = (threadIdx.x >> 5) / kWarpsPerRow;
  const int warp = (threadIdx.x >> 5) % kWarpsPerRow;
  static_assert(kCols * kM <= 32);
  const int first = (block * kRows + local_row) * kCols;
  float sum[kCols][kM] = {};
  constexpr int unroll_k = kCols > 1 ? (kM <= 4 ? 2 : 1) : (kM <= 4 ? 4 : 2);
  #pragma unroll unroll_k
  for (int i = 0; i < kVectors; i += 32 * kWarpsPerRow) {
    const int v = i + warp * 32 + lane;
    if constexpr (kM == 1) {
      uint4 w[kCols];
      float scale[kCols];
      #pragma unroll
      for (int c = 0; c < kCols; ++c) {
        w[c] = __ldg(weights + (first + c) * kVectors + v);
        scale[c] = __half2float(__ldg(scales + (first + c) * (kWidth / 128) + (v >> 3)));
      }
      const uint4* x = activations + v * 2;
      const uint4 lo = __ldg(x), hi = __ldg(x + 1);
      const uint2 a[4] = {make_uint2(lo.x, lo.y), make_uint2(lo.z, lo.w),
                          make_uint2(hi.x, hi.y), make_uint2(hi.z, hi.w)};
      #pragma unroll
      for (int c = 0; c < kCols; ++c) {
        const uint32_t qw[4] = {w[c].x, w[c].y, w[c].z, w[c].w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          float w0, w1, w2, w3;
          unpack_w8x4_scaled<false>(qw[q], nullptr, scale[c], w0, w1, w2, w3);
          sum[c][0] += dot_bf16x4_f32(a[q], w0, w1, w2, w3);
        }
      }
    } else {
      // Hoist INT8->FP32 weight dequant outside the kM loop and BF16->FP32 activation
      // unpack outside the kCols loop (100% bit-exact FP32 reduction order!).
      float wf[kCols][16];
      #pragma unroll
      for (int c = 0; c < kCols; ++c) {
        const uint4 wv = __ldg(weights + (first + c) * kVectors + v);
        const float sc = __half2float(__ldg(scales + (first + c) * (kWidth / 128) + (v >> 3)));
        const uint32_t qw[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          unpack_w8x4_scaled<false>(qw[q], nullptr, sc,
                                    wf[c][q * 4 + 0], wf[c][q * 4 + 1],
                                    wf[c][q * 4 + 2], wf[c][q * 4 + 3]);
        }
      }
      #pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4* x = activations + m * (kWidth / 8) + v * 2;
        const uint4 lo = __ldg(x), hi = __ldg(x + 1);
        const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&lo);
        const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&hi);
        float af[16];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 f0 = __bfloat1622float2(b0[p]);
          const float2 f1 = __bfloat1622float2(b1[p]);
          af[2 * p + 0] = f0.x;
          af[2 * p + 1] = f0.y;
          af[8 + 2 * p + 0] = f1.x;
          af[8 + 2 * p + 1] = f1.y;
        }
        #pragma unroll
        for (int c = 0; c < kCols; ++c) {
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            sum[c][m] += fmaf(af[q * 4 + 0], wf[c][q * 4 + 0],
                              fmaf(af[q * 4 + 1], wf[c][q * 4 + 1],
                                   fmaf(af[q * 4 + 2], wf[c][q * 4 + 2],
                                        af[q * 4 + 3] * wf[c][q * 4 + 3])));
          }
        }
      }
    }
  }
  __shared__ float partial[kCols][kRows][kWarpsPerRow][kM];
  #pragma unroll
  for (int c = 0; c < kCols; ++c) {
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
      const float result = warp_reduce_sum(sum[c][m]);
      if constexpr (kWarpsPerRow == 1) {
        static_assert(!kSilu);
        if (lane == 0) store_decode_element<Layout>(out, other, m, stride, first + c, f32_to_bf16(result));
      } else if (lane == 0) {
        partial[c][local_row][warp][m] = result;
      }
    }
  }
  if constexpr (kWarpsPerRow > 1) {
    __syncthreads();
    if (warp == 0 && lane < kM * kCols) {
      const int c = lane / kM, m = lane % kM;
      float result = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarpsPerRow; ++w) result += partial[c][local_row][w][m];
      if constexpr (kSilu) result = silu_f32(bf16_to_f32(f32_to_bf16(result)) * inv_hc);
      store_decode_element<Layout>(out, other, m, stride, first + c, f32_to_bf16(result));
    }
  }
}

template <int kWidth, int kWarpsPerRow, int kM, bool kSilu = false, int kCols = 1>
__global__ void w8a16_g128_kernel(
    const uint4* __restrict__ activations, const uint4* __restrict__ weights,
    const __half* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    int stride, float inv_hc = 1.0f) {
  w8a16_g128_tile<kWidth, kWarpsPerRow, kSilu, DecodeLayout::Linear, kM, kCols>(
      activations, weights, scales, out, inv_hc, blockIdx.x, nullptr, stride);
}

template <bool Qsa, int kM = 1>
__global__ void w8_inputs_decode_kernel(DecodeInputs p) {
  constexpr int kBigCols = (kM >= 4) ? 4 : 1;
  constexpr int kFirstBlocks = 1024 / kBigCols;
  const int b = blockIdx.x;
  if (b < kFirstBlocks) {
    constexpr auto layout = Qsa ? DecodeLayout::QueryGate : DecodeLayout::Linear;
    w8a16_g128_tile<2048, 1, false, layout, kM, kBigCols>(
        p.x, p.first.w, reinterpret_cast<const __half*>(p.first.scale), p.first.out, 1.f, b, p.gate, 4096);
  } else if constexpr (Qsa) {
    const int rb = b - kFirstBlocks;
    if (rb < 512) {
      const DecodeMatrix m = rb < 256 ? p.second : p.third;
      w8a16_g128_tile<2048, 4, false, DecodeLayout::Linear, kM, 1>(
          p.x, m.w, reinterpret_cast<const __half*>(m.scale), m.out, 1.f, rb % 256, nullptr, 256);
    } else {
      w8a16_g128_tile<2048, 2, false, DecodeLayout::IndexQK, kM, 1>(
          p.x, p.fourth.w, reinterpret_cast<const __half*>(p.fourth.scale), p.fourth.out,
          1.f, rb - 512, p.index_k, 640);
    }
  } else {
    constexpr int kSecondBlocks = 512 / kBigCols;
    const int rb = b - kFirstBlocks;
    if (rb < kSecondBlocks) {
      w8a16_g128_tile<2048, 1, false, DecodeLayout::Linear, kM, kBigCols>(
          p.x, p.second.w, reinterpret_cast<const __half*>(p.second.scale),
          p.second.out, 1.f, rb, nullptr, 2048);
    } else {
      const int gb = rb - kSecondBlocks;
      project_delta_gate<128, kM>(p.x, gb < 16 ? p.third : p.fourth, gb & 15);
    }
  }
}

// High-Bandwidth Batched W8A16 GEMV with Conflict-Free SMEM-Cached A (M = 1..16):
//   - Reads weight matrix W ONCE across all actual_M <= kCapM tokens via coalesced uint4 __ldg!
//   - Caches A tile [kCapM, 512 * kWarpsPerRow] in conflict-free uint2 SMEM (0 bank conflicts on LDS.64!),
//     shared across all kRowsPerBlk output rows (8x–16x less L2/HBM traffic for A!).
//   - kRowsPerWarp = 2 (when kWarpsPerRow == 1) gives 2x Memory-Level Parallelism on large-N matrices
//     such as lm_head [124160, 2048] and dn_in_qkv [4096, 2048].
template <bool kIsFp8, int kCapM, int kWarpsPerRow, int kRowsPerWarp>
__global__ void w8a16_gemv_smem_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scales,
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int32_t actual_M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  static_assert(kRowsPerWarp == 1 || (kRowsPerWarp == 2 && kWarpsPerRow == 1));
  constexpr int kWarpsPerBlk = 8;
  constexpr int kRowGroupsPerBlk = kWarpsPerBlk / kWarpsPerRow;
  constexpr int kRowsPerBlk = kRowGroupsPerBlk * kRowsPerWarp;
  constexpr int kTileVec16 = 32 * kWarpsPerRow;  // 32 (512 elems), 64 (1024), or 128 (2048)

  __shared__ float s_fp8_lut[kIsFp8 ? 256 : 1];
  __shared__ uint2 s_A_q[kCapM][4][kTileVec16];
  if constexpr (kIsFp8) {
    s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();
  }

  const int32_t tid = threadIdx.x;
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_grp = wid / kWarpsPerRow;
  const int32_t w_in_row = wid % kWarpsPerRow;
  const int32_t lane_pos = w_in_row * 32 + lane;

  const int32_t n0 = blockIdx.x * kRowsPerBlk + row_grp * kRowsPerWarp;
  const bool valid0 = (n0 < N);
  const int32_t n1 = n0 + 1;
  const bool valid1 = (kRowsPerWarp == 2) && (n1 < N);

  const bool per_channel = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_channel ? 1 : (K / group_size);
  const float ch_s0 = (valid0 && per_channel) ? load_scale_f32(scales, n0, scale_dtype) : 1.0f;
  const float ch_s1 = (valid1 && per_channel) ? load_scale_f32(scales, n1, scale_dtype) : 1.0f;

  const uint4* w_vec0 = valid0 ? reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n0) * K) : nullptr;
  const uint4* w_vec1 = valid1 ? reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n1) * K) : nullptr;

  float acc0[kCapM];
  float acc1[kRowsPerWarp == 2 ? kCapM : 1];
  #pragma unroll
  for (int m = 0; m < kCapM; ++m) {
    acc0[m] = 0.0f;
    if constexpr (kRowsPerWarp == 2) acc1[m] = 0.0f;
  }

  const int32_t vec16_k = K >> 4;
  const int32_t total_load_slots = kCapM * kTileVec16;

  for (int32_t base_v16 = 0; base_v16 < vec16_k; base_v16 += kTileVec16) {
    const int32_t tile_v16 = min(kTileVec16, vec16_k - base_v16);
    for (int32_t idx = tid; idx < total_load_slots; idx += 256) {
      const int32_t m = idx / kTileVec16;
      const int32_t l = idx % kTileVec16;
      if (m < actual_M && l < tile_v16) {
        const uint4* a_u4 = reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m) * K) +
                            2 * (base_v16 + l);
        uint4 av0 = __ldg(&a_u4[0]);
        uint4 av1 = __ldg(&a_u4[1]);
        s_A_q[m][0][l] = make_uint2(av0.x, av0.y);
        s_A_q[m][1][l] = make_uint2(av0.z, av0.w);
        s_A_q[m][2][l] = make_uint2(av1.x, av1.y);
        s_A_q[m][3][l] = make_uint2(av1.z, av1.w);
      } else {
        const uint2 z = make_uint2(0u, 0u);
        s_A_q[m][0][l] = z;
        s_A_q[m][1][l] = z;
        s_A_q[m][2][l] = z;
        s_A_q[m][3][l] = z;
      }
    }
    __syncthreads();

    const int32_t i = base_v16 + lane_pos;
    if (i < vec16_k) {
      const int32_t grp = per_channel ? 0 : ((i << 4) / group_size);
      if constexpr (kRowsPerWarp == 2) {
        if (valid0 && valid1) {
          uint4 wv0 = __ldg(&w_vec0[i]);
          uint4 wv1 = __ldg(&w_vec1[i]);
          const float s0 = per_channel
                               ? ch_s0
                               : load_scale_f32(scales, static_cast<int64_t>(n0) * num_groups + grp, scale_dtype);
          const float s1 = per_channel
                               ? ch_s1
                               : load_scale_f32(scales, static_cast<int64_t>(n1) * num_groups + grp, scale_dtype);
          const uint32_t w0_arr[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
          const uint32_t w1_arr[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            float a0, a1, a2, a3, b0, b1, b2, b3;
            unpack_w8x4_scaled<kIsFp8>(w0_arr[q], s_fp8_lut, s0, a0, a1, a2, a3);
            unpack_w8x4_scaled<kIsFp8>(w1_arr[q], s_fp8_lut, s1, b0, b1, b2, b3);
            #pragma unroll
            for (int m = 0; m < kCapM; ++m) {
              uint2 aq = s_A_q[m][q][lane_pos];
              acc0[m] += dot_bf16x4_f32(aq, a0, a1, a2, a3);
              acc1[m] += dot_bf16x4_f32(aq, b0, b1, b2, b3);
            }
          }
        } else if (valid0) {
          uint4 wv0 = __ldg(&w_vec0[i]);
          const float s0 = per_channel
                               ? ch_s0
                               : load_scale_f32(scales, static_cast<int64_t>(n0) * num_groups + grp, scale_dtype);
          const uint32_t w0_arr[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            float a0, a1, a2, a3;
            unpack_w8x4_scaled<kIsFp8>(w0_arr[q], s_fp8_lut, s0, a0, a1, a2, a3);
            #pragma unroll
            for (int m = 0; m < kCapM; ++m) {
              acc0[m] += dot_bf16x4_f32(s_A_q[m][q][lane_pos], a0, a1, a2, a3);
            }
          }
        }
      } else {
        if (valid0) {
          uint4 wv0 = __ldg(&w_vec0[i]);
          const float s0 = per_channel
                               ? ch_s0
                               : load_scale_f32(scales, static_cast<int64_t>(n0) * num_groups + grp, scale_dtype);
          const uint32_t w0_arr[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            float a0, a1, a2, a3;
            unpack_w8x4_scaled<kIsFp8>(w0_arr[q], s_fp8_lut, s0, a0, a1, a2, a3);
            #pragma unroll
            for (int m = 0; m < kCapM; ++m) {
              acc0[m] += dot_bf16x4_f32(s_A_q[m][q][lane_pos], a0, a1, a2, a3);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if constexpr (kWarpsPerRow == 1) {
    if (valid0) {
      const float b0 = bias ? bf16_to_f32(bias[n0]) : 0.0f;
      #pragma unroll
      for (int m = 0; m < kCapM; ++m) {
        if (m < actual_M) {
          float v = warp_reduce_sum(acc0[m]);
          if (lane == 0) C[static_cast<int64_t>(m) * N + n0] = f32_to_bf16(v + b0);
        }
      }
    }
    if constexpr (kRowsPerWarp == 2) {
      if (valid1) {
        const float b1 = bias ? bf16_to_f32(bias[n1]) : 0.0f;
        #pragma unroll
        for (int m = 0; m < kCapM; ++m) {
          if (m < actual_M) {
            float v = warp_reduce_sum(acc1[m]);
            if (lane == 0) C[static_cast<int64_t>(m) * N + n1] = f32_to_bf16(v + b1);
          }
        }
      }
    }
  } else {
    __shared__ float s_red[kRowGroupsPerBlk][kWarpsPerRow][kCapM];
    #pragma unroll
    for (int m = 0; m < kCapM; ++m) {
      if (m < actual_M) {
        float v = warp_reduce_sum(acc0[m]);
        if (lane == 0) s_red[row_grp][w_in_row][m] = v;
      }
    }
    __syncthreads();
    if (valid0 && w_in_row == 0 && lane < actual_M) {
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < kWarpsPerRow; ++w) sum += s_red[row_grp][w][lane];
      if (bias) sum += bf16_to_f32(bias[n0]);
      C[static_cast<int64_t>(lane) * N + n0] = f32_to_bf16(sum);
    }
  }
}

// Half-Warp (16 threads/row, 16 rows/CTA) W8A16 GEMV for small-K shapes (e.g. shared_down [2048, 256]):
// Keeps 100% of threads active instead of idling lanes 16..31!
template <bool kIsFp8, int kCapM>
__global__ void w8a16_gemv_halfwarp_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scales,
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int32_t actual_M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  __shared__ float s_fp8_lut[kIsFp8 ? 256 : 1];
  __shared__ uint2 s_A_q[kCapM][4][16];
  if constexpr (kIsFp8) {
    s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();
  }

  const int32_t tid = threadIdx.x;
  const int32_t vec16_k = K >> 4;  // <= 16 (K <= 256)
  for (int32_t idx = tid; idx < kCapM * 16; idx += 256) {
    const int32_t m = idx >> 4;
    const int32_t l = idx & 15;
    if (m < actual_M && l < vec16_k) {
      const uint4* a_u4 = reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m) * K) + 2 * l;
      uint4 av0 = __ldg(&a_u4[0]);
      uint4 av1 = __ldg(&a_u4[1]);
      s_A_q[m][0][l] = make_uint2(av0.x, av0.y);
      s_A_q[m][1][l] = make_uint2(av0.z, av0.w);
      s_A_q[m][2][l] = make_uint2(av1.x, av1.y);
      s_A_q[m][3][l] = make_uint2(av1.z, av1.w);
    } else {
      const uint2 z = make_uint2(0u, 0u);
      s_A_q[m][0][l] = z;
      s_A_q[m][1][l] = z;
      s_A_q[m][2][l] = z;
      s_A_q[m][3][l] = z;
    }
  }
  __syncthreads();

  const int32_t sub_lane = tid & 15;
  const int32_t row_in_blk = tid >> 4;
  const int32_t n = blockIdx.x * 16 + row_in_blk;
  if (n >= N) return;

  const bool per_channel = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_channel ? 1 : (K / group_size);
  float acc[kCapM];
  #pragma unroll
  for (int m = 0; m < kCapM; ++m) acc[m] = 0.0f;

  if (sub_lane < vec16_k) {
    const uint4* w_vec = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K);
    uint4 wv = __ldg(&w_vec[sub_lane]);
    const int32_t grp = per_channel ? 0 : ((sub_lane << 4) / group_size);
    const float sc = per_channel
                         ? load_scale_f32(scales, n, scale_dtype)
                         : load_scale_f32(scales, static_cast<int64_t>(n) * num_groups + grp, scale_dtype);
    const uint32_t w_arr[4] = {wv.x, wv.y, wv.z, wv.w};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      float w0, w1, w2, w3;
      unpack_w8x4_scaled<kIsFp8>(w_arr[q], s_fp8_lut, sc, w0, w1, w2, w3);
      #pragma unroll
      for (int m = 0; m < kCapM; ++m) {
        acc[m] += dot_bf16x4_f32(s_A_q[m][q][sub_lane], w0, w1, w2, w3);
      }
    }
  }

  const uint32_t lane_mask = 0xffffu << (((tid & 31) >> 4) * 16);
  const float bval = bias ? bf16_to_f32(bias[n]) : 0.0f;
  #pragma unroll
  for (int m = 0; m < kCapM; ++m) {
    if (m < actual_M) {
      float v = acc[m];
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(lane_mask, v, off);
      if (sub_lane == 0) C[static_cast<int64_t>(m) * N + n] = f32_to_bf16(v + bval);
    }
  }
}

// High-Bandwidth Batched W8A16 GEMV (M=1..4, also used by hc_pre_mix_bf16 fused down+silu):
// Reads W ONCE across all kM tokens with hoisted group scales, 4B streaming unpack, and SMEM Split-K.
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
      const uint32_t w_arr[4] = {wv.x, wv.y, wv.z, wv.w};
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        float w0, w1, w2, w3;
        unpack_w8x4_scaled<kIsFp8>(w_arr[q], s_fp8_lut, s, w0, w1, w2, w3);
        #pragma unroll
        for (int m = 0; m < kM; ++m) {
          const uint2* a_u2 = reinterpret_cast<const uint2*>(A + static_cast<int64_t>(m) * K);
          acc[m] += dot_bf16x4_f32(__ldg(&a_u2[4 * i + q]), w0, w1, w2, w3);
        }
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

// Ampere sm_86 BF16 Tensor Core MMA helper (D[16x8, f32] += A[16x16, bf16] * B[16x8, bf16]).
__device__ __forceinline__ void w8a16_mma_m16n8k16_bf16_f32(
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

// Bit-exact int8x2 -> packed bf16x2 (every int8 in [-128, 127] has 0 bits in FP32[15:0]).
__device__ __forceinline__ uint32_t w8a16_i8x2_to_bf16x2(uint32_t two_bytes) {
  float f0 = static_cast<float>(static_cast<int8_t>(two_bytes & 0xFFu));
  float f1 = static_cast<float>(static_cast<int8_t>((two_bytes >> 8) & 0xFFu));
  return (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
}

// Ampere sm_86 cp.async.cg.shared.global helpers for 2-stage pipelined W8A16 TC decode
__device__ __forceinline__ void w8_cp_async_cg_16(void* smem_ptr,
                                                  const void* gmem_ptr,
                                                  int32_t src_bytes) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void w8_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int kWaitN>
__device__ __forceinline__ void w8_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kWaitN));
}

// Finalize Grid Split-K FP32 partials for small-N W8A16 TC Decode (M = 6..16)
template <bool kScaleSilu>
__global__ void w8a16_tc_splitk_finalize_kernel(
    const float* __restrict__ sk_buf,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int32_t sk_cnt,
    int32_t M,
    int32_t N,
    float inv_scale) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t total = M * N;
  if (idx >= total) return;
  float sum = 0.0f;
  for (int32_t s = 0; s < sk_cnt; ++s) {
    sum += sk_buf[static_cast<int64_t>(s) * total + idx];
  }
  if (bias) sum += bf16_to_f32(bias[idx % N]);
  if constexpr (kScaleSilu) {
    sum = silu_f32(bf16_to_f32(f32_to_bf16(sum)) * inv_scale);
  }
  C[idx] = f32_to_bf16(sum);
}

// High-Bandwidth 2-Stage cp.async Pipelined Ampere sm_86 Tensor Core W8A16 Decode Kernel (M = 6..16):
// - Every int8 and FP8_E4M3 value maps BIT-EXACTLY to BF16 (<= 7 mantissa bits), so factoring the group
//   scale outside each 64/128-elem K-tile (mma.sync.aligned.m16n8k16, FP32 acc) achieves >=0.99999 cosine!
// - True 2-stage `cp.async.cg.shared.global` double-buffering overlaps next-tile GDDR6 loads of BOTH A & W
//   with Tensor Core MMA execution of the current tile (ZERO register staging of W, 16B-aligned bank-free SMEM!).
// - Supports 2/4/8-warp CTAs, 128B full cache-line loads (kWarpK=128 for kWarpsK<=2), optional Grid Split-K
//   (gridDim.y > 1) for small-N wave balance, and optional fused `(1/4)*SiLU` epilogue for HC-4 W_down!
template <bool kIsFp8, int kWarpsN, int kWarpsK, int kSubN, bool kScaleSilu = false>
__global__ __launch_bounds__(kWarpsN * kWarpsK * 32, 4) void w8a16_tc_decode_m16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scales,
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int32_t actual_M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    float inv_scale = 1.0f,
    float* __restrict__ split_k_buf = nullptr) {
  constexpr int kNumWarps = kWarpsN * kWarpsK;
  static_assert(kNumWarps == 2 || kNumWarps == 4 || kNumWarps == 8, "CTA uses 2, 4, or 8 warps");
  constexpr int kNumThreads = kNumWarps * 32;
  constexpr int kRowsPerBlk = kWarpsN * kSubN * 8;
  constexpr int kWarpK = (kWarpsK == 1) ? 128 : 64;   // 128B full cache line per warp (wk=1) or across wk=2!
  constexpr int kTileK = kWarpsK * kWarpK;            // 128 elems/CTA (kWarpsK=1,2) or 256 (kWarpsK=4)
  constexpr int kTileVec8 = kTileK >> 3;              // 16B chunks per A row
  constexpr int kAStride = (kTileK / 2) + 4;          // 68 or 132 (16B aligned & 0 bank conflicts!)
  constexpr int kWStride = (kWarpK / 4) + 4;          // 36 or 20 (16B aligned & 0 bank conflicts!)
  constexpr int kNumKs = kWarpK / 16;                 // 8 or 4 mma steps per warp K-chunk

  __shared__ uint16_t s_fp8_bf16[kIsFp8 ? 256 : 1];
  __shared__ alignas(16) union {
    struct {
      uint32_t a[2][16][kAStride];
      uint32_t w[2][kNumWarps][kSubN * 8][kWStride];
    } pipe;
    float red[kWarpsK > 1 ? kWarpsN : 1][kWarpsK > 1 ? kWarpsK : 1][kWarpsK > 1 ? 16 : 1]
             [kWarpsK > 1 ? 8 : 1];
  } smem;

  const int32_t tid_cta = threadIdx.x;
  const int32_t wid = tid_cta >> 5;
  const int32_t lane = tid_cta & 31;
  const int32_t group_id = lane >> 2;  // 0..7
  const int32_t tid = lane & 3;        // 0..3

  if constexpr (kIsFp8) {
    for (int32_t i = tid_cta; i < 256; i += kNumThreads) {
      s_fp8_bf16[i] =
          static_cast<uint16_t>(__float_as_uint(fp8_e4m3_u8_to_f32(static_cast<uint8_t>(i))) >> 16);
    }
    __syncthreads();
  }

  const int32_t wn = wid % kWarpsN;
  const int32_t wk = wid / kWarpsN;
  const int32_t n_warp_base = blockIdx.x * kRowsPerBlk + wn * (kSubN * 8);
  const int32_t sk_id = blockIdx.y;
  const int32_t sk_cnt = gridDim.y;

  const bool per_channel = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_channel ? 1 : ((K + group_size - 1) / group_size);

  float acc[kSubN][4];
  #pragma unroll
  for (int sub = 0; sub < kSubN; ++sub) {
    acc[sub][0] = 0.0f;
    acc[sub][1] = 0.0f;
    acc[sub][2] = 0.0f;
    acc[sub][3] = 0.0f;
  }

  auto issue_tile = [&](int stage, int32_t k_cta) {
    constexpr int kTotalAChunks = 16 * kTileVec8;
    #pragma unroll
    for (int32_t idx = tid_cta; idx < kTotalAChunks; idx += kNumThreads) {
      const int32_t row = idx / kTileVec8;
      const int32_t v8 = idx % kTileVec8;
      const int32_t k_off = k_cta + (v8 << 3);
      const bool ok = (row < actual_M) && (k_off < K);
      const void* src = ok ? static_cast<const void*>(A + static_cast<int64_t>(row) * K + k_off)
                           : static_cast<const void*>(A);
      w8_cp_async_cg_16(&smem.pipe.a[stage][row][v8 * 4], src, ok ? 16 : 0);
    }

    const int32_t k_tile = k_cta + wk * kWarpK;
    const bool k_ok = (k_tile < K);
    #pragma unroll
    for (int sub = 0; sub < kSubN; ++sub) {
      const int32_t n_sub_base = n_warp_base + sub * 8;
      if constexpr (kWarpK == 128) {
        const int32_t r0 = lane >> 3;  // 0..3
        const int32_t c16 = lane & 7;  // 0..7
        const int32_t n_r0 = n_sub_base + r0;
        const int32_t n_r1 = n_r0 + 4;
        const bool ok0 = k_ok && (n_r0 < N);
        const bool ok1 = k_ok && (n_r1 < N);
        const void* p0 = ok0 ? static_cast<const void*>(W + static_cast<int64_t>(n_r0) * K + k_tile + c16 * 16)
                             : static_cast<const void*>(W);
        const void* p1 = ok1 ? static_cast<const void*>(W + static_cast<int64_t>(n_r1) * K + k_tile + c16 * 16)
                             : static_cast<const void*>(W);
        w8_cp_async_cg_16(&smem.pipe.w[stage][wid][sub * 8 + r0][c16 * 4], p0, ok0 ? 16 : 0);
        w8_cp_async_cg_16(&smem.pipe.w[stage][wid][sub * 8 + r0 + 4][c16 * 4], p1, ok1 ? 16 : 0);
      } else {
        const int32_t n_r = n_sub_base + group_id;
        const bool ok = k_ok && (n_r < N);
        const void* p = ok ? static_cast<const void*>(W + static_cast<int64_t>(n_r) * K + k_tile + tid * 16)
                           : static_cast<const void*>(W);
        w8_cp_async_cg_16(&smem.pipe.w[stage][wid][sub * 8 + group_id][tid * 4], p, ok ? 16 : 0);
      }
    }
  };

  const int32_t a_k_base = wk * (kWarpK >> 1);

  auto run_4_mma = [&](int stage, int sub, int ks_base, float (&dst)[4]) {
    const int32_t w_row = sub * 8 + group_id;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int ks = ks_base + j;
      const int32_t col0 = a_k_base + ks * 8 + tid;
      uint32_t a_reg[4];
      a_reg[0] = smem.pipe.a[stage][group_id][col0];
      a_reg[1] = smem.pipe.a[stage][group_id + 8][col0];
      a_reg[2] = smem.pipe.a[stage][group_id][col0 + 4];
      a_reg[3] = smem.pipe.a[stage][group_id + 8][col0 + 4];

      const uint32_t p0 = smem.pipe.w[stage][wid][w_row][ks * 4 + (tid >> 1)];
      const uint32_t p1 = smem.pipe.w[stage][wid][w_row][ks * 4 + 2 + (tid >> 1)];
      const uint32_t two0 = (tid & 1) ? (p0 >> 16) : (p0 & 0xFFFFu);
      const uint32_t two1 = (tid & 1) ? (p1 >> 16) : (p1 & 0xFFFFu);
      uint32_t b_reg[2];
      if constexpr (kIsFp8) {
        b_reg[0] = static_cast<uint32_t>(s_fp8_bf16[two0 & 0xFFu]) |
                   (static_cast<uint32_t>(s_fp8_bf16[two0 >> 8]) << 16);
        b_reg[1] = static_cast<uint32_t>(s_fp8_bf16[two1 & 0xFFu]) |
                   (static_cast<uint32_t>(s_fp8_bf16[two1 >> 8]) << 16);
      } else {
        b_reg[0] = w8a16_i8x2_to_bf16x2(two0);
        b_reg[1] = w8a16_i8x2_to_bf16x2(two1);
      }
      w8a16_mma_m16n8k16_bf16_f32(dst, a_reg, b_reg);
    }
  };

  const int32_t total_k_iters = (K + kTileK - 1) / kTileK;
  const int32_t iters_per_sk = (total_k_iters + sk_cnt - 1) / sk_cnt;
  const int32_t ki_start = sk_id * iters_per_sk;
  const int32_t ki_end = min(ki_start + iters_per_sk, total_k_iters);

  if (ki_start < ki_end) {
    issue_tile(0, ki_start * kTileK);
    w8_cp_async_commit();

    for (int32_t ki = ki_start; ki < ki_end; ++ki) {
      const int32_t local_i = ki - ki_start;
      const int cur = local_i & 1;
      const int nxt = cur ^ 1;
      if (ki + 1 < ki_end) {
        issue_tile(nxt, (ki + 1) * kTileK);
        w8_cp_async_commit();
        w8_cp_async_wait<1>();
      } else {
        w8_cp_async_wait<0>();
      }
      __syncthreads();

      const int32_t k_tile = ki * kTileK + wk * kWarpK;
      if (k_tile < K) {
        #pragma unroll
        for (int sub = 0; sub < kSubN; ++sub) {
          const int32_t n_sub_base = n_warp_base + sub * 8;
          const int32_t n_even = n_sub_base + tid * 2;
          const int32_t n_odd = n_even + 1;

          if (per_channel) {
            run_4_mma(cur, sub, 0, acc[sub]);
            if constexpr (kNumKs == 8) {
              run_4_mma(cur, sub, 4, acc[sub]);
            }
          } else if (kNumKs == 8 && group_size >= 128) {
            float grp_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            run_4_mma(cur, sub, 0, grp_d);
            run_4_mma(cur, sub, 4, grp_d);
            const int32_t grp = k_tile / group_size;
            const float s_even = (n_even < N)
                                     ? load_scale_f32(scales, static_cast<int64_t>(n_even) * num_groups + grp,
                                                      scale_dtype)
                                     : 0.0f;
            const float s_odd = (n_odd < N)
                                    ? load_scale_f32(scales, static_cast<int64_t>(n_odd) * num_groups + grp,
                                                     scale_dtype)
                                    : 0.0f;
            acc[sub][0] = fmaf(grp_d[0], s_even, acc[sub][0]);
            acc[sub][1] = fmaf(grp_d[1], s_odd, acc[sub][1]);
            acc[sub][2] = fmaf(grp_d[2], s_even, acc[sub][2]);
            acc[sub][3] = fmaf(grp_d[3], s_odd, acc[sub][3]);
          } else {
            #pragma unroll
            for (int half = 0; half < (kNumKs / 4); ++half) {
              float grp_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              run_4_mma(cur, sub, half * 4, grp_d);
              const int32_t grp = (k_tile + half * 64) / group_size;
              const float s_even = (n_even < N)
                                       ? load_scale_f32(scales, static_cast<int64_t>(n_even) * num_groups + grp,
                                                        scale_dtype)
                                       : 0.0f;
              const float s_odd = (n_odd < N)
                                      ? load_scale_f32(scales, static_cast<int64_t>(n_odd) * num_groups + grp,
                                                       scale_dtype)
                                      : 0.0f;
              acc[sub][0] = fmaf(grp_d[0], s_even, acc[sub][0]);
              acc[sub][1] = fmaf(grp_d[1], s_odd, acc[sub][1]);
              acc[sub][2] = fmaf(grp_d[2], s_even, acc[sub][2]);
              acc[sub][3] = fmaf(grp_d[3], s_odd, acc[sub][3]);
            }
          }
        }
      }
      if (ki + 2 < ki_end || kWarpsK > 1) {
        __syncthreads();
      }
    }
  }

  auto finalize_out = [&](float v) -> __nv_bfloat16 {
    if constexpr (kScaleSilu) {
      v = silu_f32(bf16_to_f32(f32_to_bf16(v)) * inv_scale);
    }
    return f32_to_bf16(v);
  };

  auto emit_pair = [&](int32_t n_even, int32_t n_odd, float v0, float v1, float v2, float v3) {
    float s_even = 1.0f;
    float s_odd = 1.0f;
    if (per_channel) {
      s_even = (n_even < N) ? load_scale_f32(scales, n_even, scale_dtype) : 0.0f;
      s_odd = (n_odd < N) ? load_scale_f32(scales, n_odd, scale_dtype) : 0.0f;
    }
    if (sk_cnt > 1 && split_k_buf != nullptr) {
      const int64_t sk_off = static_cast<int64_t>(sk_id) * actual_M * N;
      if (group_id < actual_M) {
        if (n_even < N) split_k_buf[sk_off + static_cast<int64_t>(group_id) * N + n_even] = v0 * s_even;
        if (n_odd < N) split_k_buf[sk_off + static_cast<int64_t>(group_id) * N + n_odd] = v1 * s_odd;
      }
      if (group_id + 8 < actual_M) {
        if (n_even < N) split_k_buf[sk_off + static_cast<int64_t>(group_id + 8) * N + n_even] = v2 * s_even;
        if (n_odd < N) split_k_buf[sk_off + static_cast<int64_t>(group_id + 8) * N + n_odd] = v3 * s_odd;
      }
    } else {
      const float b_even = (bias && n_even < N) ? bf16_to_f32(bias[n_even]) : 0.0f;
      const float b_odd = (bias && n_odd < N) ? bf16_to_f32(bias[n_odd]) : 0.0f;
      if (group_id < actual_M) {
        if (n_even < N) C[static_cast<int64_t>(group_id) * N + n_even] = finalize_out(v0 * s_even + b_even);
        if (n_odd < N) C[static_cast<int64_t>(group_id) * N + n_odd] = finalize_out(v1 * s_odd + b_odd);
      }
      if (group_id + 8 < actual_M) {
        if (n_even < N) C[static_cast<int64_t>(group_id + 8) * N + n_even] = finalize_out(v2 * s_even + b_even);
        if (n_odd < N) C[static_cast<int64_t>(group_id + 8) * N + n_odd] = finalize_out(v3 * s_odd + b_odd);
      }
    }
  };

  if constexpr (kWarpsK == 1) {
    #pragma unroll
    for (int sub = 0; sub < kSubN; ++sub) {
      const int32_t n_sub_base = n_warp_base + sub * 8;
      emit_pair(n_sub_base + tid * 2, n_sub_base + tid * 2 + 1,
                acc[sub][0], acc[sub][1], acc[sub][2], acc[sub][3]);
    }
  } else {
    smem.red[wn][wk][group_id][tid * 2] = acc[0][0];
    smem.red[wn][wk][group_id][tid * 2 + 1] = acc[0][1];
    smem.red[wn][wk][group_id + 8][tid * 2] = acc[0][2];
    smem.red[wn][wk][group_id + 8][tid * 2 + 1] = acc[0][3];
    __syncthreads();
    if (wk == 0) {
      float sum0 = smem.red[wn][0][group_id][tid * 2];
      float sum1 = smem.red[wn][0][group_id][tid * 2 + 1];
      float sum2 = smem.red[wn][0][group_id + 8][tid * 2];
      float sum3 = smem.red[wn][0][group_id + 8][tid * 2 + 1];
      #pragma unroll
      for (int w = 1; w < kWarpsK; ++w) {
        sum0 += smem.red[wn][w][group_id][tid * 2];
        sum1 += smem.red[wn][w][group_id][tid * 2 + 1];
        sum2 += smem.red[wn][w][group_id + 8][tid * 2];
        sum3 += smem.red[wn][w][group_id + 8][tid * 2 + 1];
      }
      emit_pair(n_warp_base + tid * 2, n_warp_base + tid * 2 + 1, sum0, sum1, sum2, sum3);
    }
  }
}

Status w8a16_linear(const TensorView& input,
                    const QuantLinearDesc& weight,
                    TensorView& output,
                    bool use_fp16_acc,
                    void* workspace,
                    size_t workspace_bytes,
                    cudaStream_t stream,
                    bool match_solo) {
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

  if (M >= 1 && M <= 16) {
    const bool per_channel = (gsize <= 0 || gsize >= K);
    const bool vec16_ok = ((K & 15) == 0) && (per_channel || (gsize & 15) == 0) &&
                          ((reinterpret_cast<uintptr_t>(A) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W) & 15u) == 0);
    if ((M <= 5 || (match_solo && M <= kDecodeTileRows)) &&
        vec16_ok && K == 2048 && (N & 3) == 0 && gsize == 128 &&
        weight.qweight.dtype == DType::INT8 && weight.scales.dtype == DType::FP16 && !bias) {
      auto project = [&]<int kM, int kWarps, int kCols = 1>() {
        w8a16_g128_kernel<2048, kWarps, kM, false, kCols><<<N / (kCols * 4 / kWarps), 128, 0, stream>>>(
            reinterpret_cast<const uint4*>(A), reinterpret_cast<const uint4*>(W),
            weight.scales.as<__half>(), C, N);
      };
      return dispatch_decode_rows(M, [&]<int kM>() {
        if (N <= 512) project.template operator()<kM, 4>();
        else if (N <= 1024) project.template operator()<kM, 2>();
        else if (kM >= 4 && (N & 15) == 0) project.template operator()<kM, 1, 4>();
        else project.template operator()<kM, 1>();
        return cuda_status(cudaGetLastError(), "w8a16_g128_kernel");
      });
    }
    // For M = 6..16 (Batched MTP M=8..12 & Batched Decode B=6..16), use 2-stage cp.async pipelined
    // sm_86 BF16 Tensor Core MMA (m16n8k16 with FP32 acc) to saturate GDDR6 bandwidth.
    // Keep M = 1..5 (Decode K=0 & MTP K=1..4 verify M=2..5) on lossless FP32 w8a16_gemv_smem_kernel
    // for 100% bit-exact K=0..K=4 parity!
    const bool tc_ok = (M >= 6) && !(match_solo && M <= kDecodeTileRows) &&
                       vec16_ok && ((K & 127) == 0) &&
                       (per_channel || (gsize >= 64 && (gsize & 63) == 0));
    if (tc_ok) {
      if (N < 1024 && K >= 1024) {
        // Small-N shapes (qsa_kv, hc_down, sh_gateup, idx_qk): 4-warp (2,2,1) 13.8 KiB SMEM + Grid Split-K!
        const int n_blocks = (N + 15) / 16;
        const int32_t total_k_tiles = (K + 127) / 128;
        int32_t sk_cnt = 1;
        if (workspace != nullptr && total_k_tiles >= 2) {
          const int32_t target_sk = (112 + n_blocks - 1) / n_blocks;
          const size_t slice_bytes = static_cast<size_t>(M) * N * sizeof(float);
          const int32_t max_sk_ws = (slice_bytes > 0) ? static_cast<int32_t>(workspace_bytes / slice_bytes) : 1;
          sk_cnt = std::min<int32_t>(std::min<int32_t>(target_sk, std::min<int32_t>(8, max_sk_ws)),
                                     total_k_tiles);
          if (sk_cnt < 1) sk_cnt = 1;
        }
        float* sk_buf = (sk_cnt > 1) ? reinterpret_cast<float*>(workspace) : nullptr;
        dim3 grid(n_blocks, sk_cnt);
        if (is_fp8) {
          w8a16_tc_decode_m16_kernel<true, 2, 2, 1><<<grid, 128, 0, stream>>>(
              A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize, 1.0f, sk_buf);
        } else {
          w8a16_tc_decode_m16_kernel<false, 2, 2, 1><<<grid, 128, 0, stream>>>(
              A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize, 1.0f, sk_buf);
        }
        auto st = cuda_status(cudaGetLastError(), "w8a16_tc_decode_m16_kernel");
        if (!st || sk_cnt == 1) return st;
        const int32_t total = M * N;
        w8a16_tc_splitk_finalize_kernel<false><<<(total + 255) / 256, 256, 0, stream>>>(
            sk_buf, bias, C, sk_cnt, M, N, 1.0f);
        return cuda_status(cudaGetLastError(), "w8a16_tc_splitk_finalize_kernel");
      } else if (N >= 16384) {
        // Huge-N (lm_head [124160x2048]): 4-warp 64 rows/CTA -> 328+ GB/s (99% of peak GDDR6!)
        const int blocks = (N + 63) / 64;
        if (is_fp8) {
          w8a16_tc_decode_m16_kernel<true, 4, 1, 2><<<blocks, 128, 0, stream>>>(
              A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
        } else {
          w8a16_tc_decode_m16_kernel<false, 4, 1, 2><<<blocks, 128, 0, stream>>>(
              A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
        }
      } else if (N >= 4096) {
        // dn_in_qkv [4096x2048] / qsa_q_proj [8192x2048] / hc_up [8192x256]:
        // 4-warp (4,1,1) 32 rows/CTA -> 128..256 CTAs, 128B full-line cp.async, high occupancy!
        const int blocks = (N + 31) / 32;
        if (is_fp8) {
          w8a16_tc_decode_m16_kernel<true, 4, 1, 1><<<blocks, 128, 0, stream>>>(
              A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
        } else {
          w8a16_tc_decode_m16_kernel<false, 4, 1, 1><<<blocks, 128, 0, stream>>>(
              A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
        }
      } else {
        // Medium-N (dn_out [2048x2048], shared_dn [2048x256]):
        // 4-warp (2,2,1) 16 rows/CTA -> 128 CTAs (512 warps), 13.8 KiB SMEM, 128B full line, ZERO Split-K!
        const int blocks = (N + 15) / 16;
        if (is_fp8) {
          w8a16_tc_decode_m16_kernel<true, 2, 2, 1><<<blocks, 128, 0, stream>>>(
              A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
        } else {
          w8a16_tc_decode_m16_kernel<false, 2, 2, 1><<<blocks, 128, 0, stream>>>(
              A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
        }
      }
      return cuda_status(cudaGetLastError(), "w8a16_tc_decode_m16_kernel");
    }

    if (vec16_ok) {
      auto dispatch_smem = [&]<int kCapM>() -> Status {
        if (K <= 256 && N >= 256) {
          // Half-warp (16 thr/row, 16 rows/CTA) keeps 100% lanes active on K=256 (shared_down / hc_up)!
          const int blocks = (N + 15) / 16;
          if (is_fp8) {
            w8a16_gemv_halfwarp_kernel<true, kCapM><<<blocks, 256, 0, stream>>>(
                A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
          } else {
            w8a16_gemv_halfwarp_kernel<false, kCapM><<<blocks, 256, 0, stream>>>(
                A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
          }
          return cuda_status(cudaGetLastError(), "w8a16_gemv_halfwarp_kernel");
        }
        if constexpr (kCapM <= kDecodeTileRows) {
          if (N <= 512 && K >= 1024) {
            // 4 warps/row = 2 rows/CTA (e.g. hc_down [256, 8192], qsa_k/v [256, 2048], shared_gate_up [512, 2048])
            const int blocks = (N + 1) / 2;
            if (is_fp8) {
              w8a16_gemv_smem_kernel<true, kCapM, 4, 1><<<blocks, 256, 0, stream>>>(
                  A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
            } else {
              w8a16_gemv_smem_kernel<false, kCapM, 4, 1><<<blocks, 256, 0, stream>>>(
                  A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
            }
            return cuda_status(cudaGetLastError(), "w8a16_gemv_smem_kernel");
          }
        }
        if (N <= 1024 && K >= 1024) {
          // 2 warps/row = 4 rows/CTA (e.g. qsa_index_qk [640, 2048] -> 160 CTAs, or N<=512 for M=6..16)
          const int blocks = (N + 3) / 4;
          if (is_fp8) {
            w8a16_gemv_smem_kernel<true, kCapM, 2, 1><<<blocks, 256, 0, stream>>>(
                A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
          } else {
            w8a16_gemv_smem_kernel<false, kCapM, 2, 1><<<blocks, 256, 0, stream>>>(
                A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
          }
        } else if constexpr (kCapM <= kDecodeTileRows) {
          if (N >= 2048) {
            // 1 warp / 2 rows = 16 rows/CTA: 2x MLP + 16x SMEM reuse of A (optimal for lm_head/qkv/q_proj!)
            const int blocks = (N + 15) / 16;
            if (is_fp8) {
              w8a16_gemv_smem_kernel<true, kCapM, 1, 2><<<blocks, 256, 0, stream>>>(
                  A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
            } else {
              w8a16_gemv_smem_kernel<false, kCapM, 1, 2><<<blocks, 256, 0, stream>>>(
                  A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
            }
          } else {
            const int blocks = (N + 7) / 8;
            if (is_fp8) {
              w8a16_gemv_smem_kernel<true, kCapM, 1, 1><<<blocks, 256, 0, stream>>>(
                  A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
            } else {
              w8a16_gemv_smem_kernel<false, kCapM, 1, 1><<<blocks, 256, 0, stream>>>(
                  A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
            }
          }
        } else {
          // M = 6..16, large N: 1 warp/row = 8 rows/CTA reading W ONCE across all M tokens!
          const int blocks = (N + 7) / 8;
          if (is_fp8) {
            w8a16_gemv_smem_kernel<true, kCapM, 1, 1><<<blocks, 256, 0, stream>>>(
                A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
          } else {
            w8a16_gemv_smem_kernel<false, kCapM, 1, 1><<<blocks, 256, 0, stream>>>(
                A, W, weight.scales.data, weight.scales.dtype, bias, C, M, N, K, gsize);
          }
        }
        return cuda_status(cudaGetLastError(), "w8a16_gemv_smem_kernel");
      };
      if (M == 1) return dispatch_smem.template operator()<1>();
      if (M == 2) return dispatch_smem.template operator()<2>();
      if (M == 3) return dispatch_smem.template operator()<3>();
      if (M == 4) return dispatch_smem.template operator()<4>();
      if (M == 5) return dispatch_smem.template operator()<5>();
      if (M <= 8) return dispatch_smem.template operator()<8>();
      if (M <= 12) return dispatch_smem.template operator()<12>();
      return dispatch_smem.template operator()<16>();
    }

    // Fallback for unaligned / non-multiple-of-16 K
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

// A warp covers one HC stream. Each 16-lane half reuses the down
// projection across kPairs output channels, preserving the solo reduction,
// BF16 gate rounding and serial FP32 sum over the four streams.
template <int kM, int kPairs>
__global__ void hc_up_g128_kernel(const uint4* __restrict__ down, const uint4* __restrict__ q,
                                  const __half* __restrict__ scales,
                                  const __nv_bfloat16* __restrict__ norm,
                                  __nv_bfloat16* __restrict__ out) {
  constexpr int kChannels = 2 * kPairs;
  const int i = threadIdx.x & 15, channel = (threadIdx.x >> 4) & 1;
  const int stream = threadIdx.x >> 5;
  const int base = blockIdx.x * kChannels;
  __shared__ float gate[kM][4][kChannels];
  if constexpr (kM == 1) {
    uint4 v[kPairs];
    float scale[kPairs];
    #pragma unroll
    for (int f = 0; f < kPairs; ++f) {
      const int n = stream * 2048 + base + 2 * f + channel;
      v[f] = __ldg(q + 16 * n + i);
      scale[f] = __half2float(__ldg(scales + 2 * n + i / 8));
    }
    const uint4 a = __ldg(down + 2 * i);
    const uint4 b = __ldg(down + 2 * i + 1);
    #pragma unroll
    for (int f = 0; f < kPairs; ++f) {
      float k = dot_bf16_i8x16(a, b, v[f]) * scale[f];
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) k += __shfl_xor_sync(0xffffffffu, k, off);
      if (i == 0) gate[0][stream][2 * f + channel] = k;
    }
  } else {
    // Hoist INT8->FP32 weight unpack outside kM loop and BF16->FP32 down unpack outside kPairs loop
    // (preserves exact dot_bf16_i8x16 * scale FP32 order: 100% bit-exact!).
    float wf[kPairs][16];
    float scale[kPairs];
    #pragma unroll
    for (int f = 0; f < kPairs; ++f) {
      const int n = stream * 2048 + base + 2 * f + channel;
      const uint4 wv = __ldg(q + 16 * n + i);
      scale[f] = __half2float(__ldg(scales + 2 * n + i / 8));
      const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
      #pragma unroll
      for (int p = 0; p < 16; ++p) wf[f][p] = static_cast<float>(wb[p]);
    }
    #pragma unroll 2
    for (int m = 0; m < kM; ++m) {
      const uint4 a = __ldg(down + m * 32 + 2 * i);
      const uint4 b = __ldg(down + m * 32 + 2 * i + 1);
      const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
      const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
      float af[16];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 fa = __bfloat1622float2(a2[p]);
        const float2 fb = __bfloat1622float2(b2[p]);
        af[2 * p + 0] = fa.x;
        af[2 * p + 1] = fa.y;
        af[8 + 2 * p + 0] = fb.x;
        af[8 + 2 * p + 1] = fb.y;
      }
      #pragma unroll
      for (int f = 0; f < kPairs; ++f) {
        float dot = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          dot += af[2 * p] * wf[f][2 * p] + af[2 * p + 1] * wf[f][2 * p + 1] +
                 af[8 + 2 * p] * wf[f][8 + 2 * p] + af[8 + 2 * p + 1] * wf[f][8 + 2 * p + 1];
        }
        float k = dot * scale[f];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) k += __shfl_xor_sync(0xffffffffu, k, off);
        if (i == 0) gate[m][stream][2 * f + channel] = k;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < kM * kChannels) {
    const int m = threadIdx.x / kChannels, col = threadIdx.x % kChannels;
    const int d = base + col;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float k = sigmoid_f32(bf16_to_f32(f32_to_bf16(gate[m][s][col])));
      acc += k * bf16_to_f32(norm[m * 8192 + s * 2048 + d]);
    }
    out[m * 2048 + d] = f32_to_bf16(acc * 0.25f);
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

// Fused W8A16 Tensor Core HC-4 Up Projection + Sigmoid*H_norm + Stream Mean (M = 6..16, K <= 512, 0 HBM up!)
// Eliminates 4 MB/layer HBM weight dequantization & cuBLAS overhead on Batched MTP (M=8..12) & Decode (M=6..16)!
template <bool kIsFp8>
__global__ void w8a16_hc_up_mix_reduce_tc_m16_kernel(
    const __nv_bfloat16* __restrict__ down_bf16,  // [actual_M, K] (K = 256, multiple of 128)
    const uint8_t* __restrict__ W_up,             // [hc_count * H, K]
    const void* __restrict__ scales,
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ h_norm,     // [actual_M, hc_count * H]
    __nv_bfloat16* __restrict__ blk_out,          // [actual_M, H]
    int32_t actual_M,
    int32_t hc_count,
    int32_t H,
    int32_t K,
    int32_t group_size) {
  // 4 warps (128 threads/CTA): each warp owns 8 output columns of H -> 32 cols/CTA (64 CTAs for H=2048!)
  constexpr int kMaxK = 512;
  constexpr int kAStride = (kMaxK / 2) + 4;  // 260 (16B aligned & 0 bank conflict)
  constexpr int kWStride = 36;               // 128 bytes = 32 uint32s + 4 pad (16B aligned & 0 bank conflict)

  __shared__ uint16_t s_fp8_bf16[kIsFp8 ? 256 : 1];
  __shared__ alignas(16) uint32_t s_A[16][kAStride];
  __shared__ alignas(16) uint32_t s_W[4][8][kWStride];

  const int32_t tid_cta = threadIdx.x;
  const int32_t wid = tid_cta >> 5;
  const int32_t lane = tid_cta & 31;
  const int32_t group_id = lane >> 2;
  const int32_t tid = lane & 3;

  if constexpr (kIsFp8) {
    for (int32_t i = tid_cta; i < 256; i += 128) {
      s_fp8_bf16[i] =
          static_cast<uint16_t>(__float_as_uint(fp8_e4m3_u8_to_f32(static_cast<uint8_t>(i))) >> 16);
    }
  }

  // Load entire down_bf16[0..actual_M-1, 0..K-1] into SMEM ONCE (only 8 KB for M=16, K=256!)
  const int32_t k_vec8 = K >> 3;
  const int32_t total_a = 16 * k_vec8;
  for (int32_t idx = tid_cta; idx < total_a; idx += 128) {
    const int32_t r = idx / k_vec8;
    const int32_t v8 = idx % k_vec8;
    const bool ok = (r < actual_M);
    const void* src = ok ? static_cast<const void*>(down_bf16 + static_cast<int64_t>(r) * K + (v8 << 3))
                         : static_cast<const void*>(down_bf16);
    w8_cp_async_cg_16(&s_A[r][v8 * 4], src, ok ? 16 : 0);
  }
  w8_cp_async_commit();
  w8_cp_async_wait<0>();
  __syncthreads();

  const int32_t d_base = blockIdx.x * 32 + wid * 8;
  if (d_base >= H) return;
  const int32_t d_even = d_base + tid * 2;
  const int32_t d_odd = d_even + 1;
  const int32_t hc_dim = hc_count * H;
  const bool per_ch = (group_size <= 0 || group_size >= K);
  const int32_t num_groups = per_ch ? 1 : ((K + group_size - 1) / group_size);

  float mix_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int32_t r0 = lane >> 3;  // 0..3
  const int32_t c16 = lane & 7;  // 0..7

  for (int32_t s = 0; s < hc_count; ++s) {
    const int32_t gn_base = s * H + d_base;
    const int32_t gn_even = s * H + d_even;
    const int32_t gn_odd = s * H + d_odd;
    float up_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int32_t k0 = 0; k0 < K; k0 += 128) {
      // Coalesced 128B load of 8 weight rows × 128 bytes into s_W[wid]
      const int32_t n0 = gn_base + r0;
      const int32_t n1 = n0 + 4;
      const uint4 w0 = (d_base + r0 < H)
                           ? __ldg(reinterpret_cast<const uint4*>(
                                 W_up + static_cast<int64_t>(n0) * K + k0 + c16 * 16))
                           : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w1 = (d_base + r0 + 4 < H)
                           ? __ldg(reinterpret_cast<const uint4*>(
                                 W_up + static_cast<int64_t>(n1) * K + k0 + c16 * 16))
                           : make_uint4(0u, 0u, 0u, 0u);
      s_W[wid][r0][c16 * 4 + 0] = w0.x;
      s_W[wid][r0][c16 * 4 + 1] = w0.y;
      s_W[wid][r0][c16 * 4 + 2] = w0.z;
      s_W[wid][r0][c16 * 4 + 3] = w0.w;
      s_W[wid][r0 + 4][c16 * 4 + 0] = w1.x;
      s_W[wid][r0 + 4][c16 * 4 + 1] = w1.y;
      s_W[wid][r0 + 4][c16 * 4 + 2] = w1.z;
      s_W[wid][r0 + 4][c16 * 4 + 3] = w1.w;
      __syncwarp();

      auto run4 = [&](int ks_base, float (&dst)[4]) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int ks = ks_base + j;
          const int32_t a_col = (k0 >> 1) + ks * 8 + tid;
          uint32_t a_reg[4];
          a_reg[0] = s_A[group_id][a_col];
          a_reg[1] = s_A[group_id + 8][a_col];
          a_reg[2] = s_A[group_id][a_col + 4];
          a_reg[3] = s_A[group_id + 8][a_col + 4];
          const uint32_t p0 = s_W[wid][group_id][ks * 4 + (tid >> 1)];
          const uint32_t p1 = s_W[wid][group_id][ks * 4 + 2 + (tid >> 1)];
          const uint32_t two0 = (tid & 1) ? (p0 >> 16) : (p0 & 0xFFFFu);
          const uint32_t two1 = (tid & 1) ? (p1 >> 16) : (p1 & 0xFFFFu);
          uint32_t b_reg[2];
          if constexpr (kIsFp8) {
            b_reg[0] = static_cast<uint32_t>(s_fp8_bf16[two0 & 0xFFu]) |
                       (static_cast<uint32_t>(s_fp8_bf16[two0 >> 8]) << 16);
            b_reg[1] = static_cast<uint32_t>(s_fp8_bf16[two1 & 0xFFu]) |
                       (static_cast<uint32_t>(s_fp8_bf16[two1 >> 8]) << 16);
          } else {
            b_reg[0] = w8a16_i8x2_to_bf16x2(two0);
            b_reg[1] = w8a16_i8x2_to_bf16x2(two1);
          }
          w8a16_mma_m16n8k16_bf16_f32(dst, a_reg, b_reg);
        }
      };

      if (per_ch) {
        run4(0, up_acc);
        run4(4, up_acc);
      } else if (group_size >= 128) {
        float grp_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        run4(0, grp_d);
        run4(4, grp_d);
        const int32_t grp = k0 / group_size;
        const float se = (d_even < H)
                             ? load_scale_f32(scales, static_cast<int64_t>(gn_even) * num_groups + grp, scale_dtype)
                             : 0.0f;
        const float so = (d_odd < H)
                             ? load_scale_f32(scales, static_cast<int64_t>(gn_odd) * num_groups + grp, scale_dtype)
                             : 0.0f;
        up_acc[0] = fmaf(grp_d[0], se, up_acc[0]);
        up_acc[1] = fmaf(grp_d[1], so, up_acc[1]);
        up_acc[2] = fmaf(grp_d[2], se, up_acc[2]);
        up_acc[3] = fmaf(grp_d[3], so, up_acc[3]);
      } else {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          float grp_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          run4(half * 4, grp_d);
          const int32_t grp = (k0 + half * 64) / group_size;
          const float se = (d_even < H)
                               ? load_scale_f32(scales, static_cast<int64_t>(gn_even) * num_groups + grp, scale_dtype)
                               : 0.0f;
          const float so = (d_odd < H)
                               ? load_scale_f32(scales, static_cast<int64_t>(gn_odd) * num_groups + grp, scale_dtype)
                               : 0.0f;
          up_acc[0] = fmaf(grp_d[0], se, up_acc[0]);
          up_acc[1] = fmaf(grp_d[1], so, up_acc[1]);
          up_acc[2] = fmaf(grp_d[2], se, up_acc[2]);
          up_acc[3] = fmaf(grp_d[3], so, up_acc[3]);
        }
      }
      __syncwarp();
    }

    float se = 1.0f, so = 1.0f;
    if (per_ch) {
      se = (d_even < H) ? load_scale_f32(scales, gn_even, scale_dtype) : 0.0f;
      so = (d_odd < H) ? load_scale_f32(scales, gn_odd, scale_dtype) : 0.0f;
    }
    if (group_id < actual_M) {
      if (d_even < H) {
        float g = sigmoid_f32(bf16_to_f32(f32_to_bf16(up_acc[0] * se)));
        mix_acc[0] += g * bf16_to_f32(h_norm[static_cast<int64_t>(group_id) * hc_dim + gn_even]);
      }
      if (d_odd < H) {
        float g = sigmoid_f32(bf16_to_f32(f32_to_bf16(up_acc[1] * so)));
        mix_acc[1] += g * bf16_to_f32(h_norm[static_cast<int64_t>(group_id) * hc_dim + gn_odd]);
      }
    }
    if (group_id + 8 < actual_M) {
      if (d_even < H) {
        float g = sigmoid_f32(bf16_to_f32(f32_to_bf16(up_acc[2] * se)));
        mix_acc[2] += g * bf16_to_f32(h_norm[static_cast<int64_t>(group_id + 8) * hc_dim + gn_even]);
      }
      if (d_odd < H) {
        float g = sigmoid_f32(bf16_to_f32(f32_to_bf16(up_acc[3] * so)));
        mix_acc[3] += g * bf16_to_f32(h_norm[static_cast<int64_t>(group_id + 8) * hc_dim + gn_odd]);
      }
    }
  }

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  if (group_id < actual_M) {
    if (d_even < H) blk_out[static_cast<int64_t>(group_id) * H + d_even] = f32_to_bf16(mix_acc[0] * inv_hc);
    if (d_odd < H) blk_out[static_cast<int64_t>(group_id) * H + d_odd] = f32_to_bf16(mix_acc[1] * inv_hc);
  }
  if (group_id + 8 < actual_M) {
    if (d_even < H) blk_out[static_cast<int64_t>(group_id + 8) * H + d_even] = f32_to_bf16(mix_acc[2] * inv_hc);
    if (d_odd < H) blk_out[static_cast<int64_t>(group_id + 8) * H + d_odd] = f32_to_bf16(mix_acc[3] * inv_hc);
  }
}

// Inline Marlin W4A16 helpers for M = 6..16 fused HC-4 TC kernels (zero HBM dequant!)
__device__ __forceinline__ uint32_t hc_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t res;
  asm volatile("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
  return res;
}

__device__ __forceinline__ __half2 hc_dequant_u4x2_f16x2(uint32_t q_shifted, __half2 scale2) {
  constexpr uint32_t kMask = 0x000f000fu;
  constexpr uint32_t kFp16Exp1024 = 0x64006400u;
  constexpr uint32_t kFp16Bias1032 = 0x64086408u;
  uint32_t h_raw = hc_lop3_and_or(q_shifted, kMask, kFp16Exp1024);
  __half2 h2 = *reinterpret_cast<const __half2*>(&h_raw);
  __half2 bias2 = *reinterpret_cast<const __half2*>(&kFp16Bias1032);
  return __hmul2(__hsub2(h2, bias2), scale2);
}

__device__ __forceinline__ uint32_t hc_f16x2_to_bf16x2_u32(__half2 h2) {
  float2 f2 = __half22float2(h2);
  __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void hc_load_marlin_scales_8(const void* __restrict__ scales_row,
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

// Marlin W4A16 Tensor Core Split-K HC-4 Down kernel for M = 6..16 (zero 4 MB HBM weight dequant!)
__global__ void w4a16_hc_down_tc_m16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint32_t* __restrict__ B_qweight,
    const void* __restrict__ B_scales,
    DType scale_dtype,
    float* __restrict__ split_k_buf,  // [sk_cnt, M, N]
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  constexpr int kWarps = 4;
  const int32_t tn = blockIdx.x;
  const int32_t sk_id = blockIdx.y;
  const int32_t sk_cnt = gridDim.y;
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t num_k_tiles = K >> 4;
  const int32_t tiles_per_sk = (num_k_tiles + sk_cnt - 1) / sk_cnt;
  const int32_t tk_start = sk_id * tiles_per_sk;
  const int32_t tk_end = min(tk_start + tiles_per_sk, num_k_tiles);
  const int32_t q_row_stride = N * 2;
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  float acc[8][4];
  #pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
  }

  int32_t cached_g = -1;
  __half s_reg[8];
  for (int32_t tk = tk_start + wid; tk < tk_end; tk += kWarps) {
    const int32_t g = tk / k_tiles_per_group;
    if (g != cached_g) {
      cached_g = g;
      const uint8_t* s_row = reinterpret_cast<const uint8_t*>(B_scales) +
                             static_cast<int64_t>(g) * N * s_elem_bytes;
      hc_load_marlin_scales_8(s_row, scale_dtype, tn, group_id, s_reg);
    }
    const int32_t k_base = tk << 4;
    uint32_t frag_a[4] = {0u, 0u, 0u, 0u};
    const int32_t r0 = group_id, r1 = group_id + 8;
    if (r0 < M) {
      const __nv_bfloat16* ar0 = A + static_cast<int64_t>(r0) * K + k_base;
      frag_a[0] = __ldg(reinterpret_cast<const uint32_t*>(ar0 + 2 * t));
      frag_a[2] = __ldg(reinterpret_cast<const uint32_t*>(ar0 + 2 * t + 8));
    }
    if (r1 < M) {
      const __nv_bfloat16* ar1 = A + static_cast<int64_t>(r1) * K + k_base;
      frag_a[1] = __ldg(reinterpret_cast<const uint32_t*>(ar1 + 2 * t));
      frag_a[3] = __ldg(reinterpret_cast<const uint32_t*>(ar1 + 2 * t + 8));
    }
    const uint4 qw = __ldg(reinterpret_cast<const uint4*>(
        B_qweight + static_cast<int64_t>(tk) * q_row_stride + tn * 128 + lane * 4));
    const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = words[j];
      const __half2 sc0 = __half2half2(s_reg[2 * j]);
      const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
      uint32_t fb0[2] = {hc_f16x2_to_bf16x2_u32(hc_dequant_u4x2_f16x2(w, sc0)),
                         hc_f16x2_to_bf16x2_u32(hc_dequant_u4x2_f16x2(w >> 4, sc0))};
      w8a16_mma_m16n8k16_bf16_f32(acc[2 * j], frag_a, fb0);
      uint32_t fb1[2] = {hc_f16x2_to_bf16x2_u32(hc_dequant_u4x2_f16x2(w >> 8, sc1)),
                         hc_f16x2_to_bf16x2_u32(hc_dequant_u4x2_f16x2(w >> 12, sc1))};
      w8a16_mma_m16n8k16_bf16_f32(acc[2 * j + 1], frag_a, fb1);
    }
  }

  __shared__ float s_out[kWarps][16][64];
  const int32_t r0 = group_id, r1 = group_id + 8;
  #pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    const int32_t c0 = nb * 8 + 2 * t;
    s_out[wid][r0][c0] = acc[nb][0];
    s_out[wid][r0][c0 + 1] = acc[nb][1];
    s_out[wid][r1][c0] = acc[nb][2];
    s_out[wid][r1][c0 + 1] = acc[nb][3];
  }
  __syncthreads();

  for (int32_t idx = threadIdx.x; idx < M * 64; idx += blockDim.x) {
    const int32_t m = idx >> 6;
    const int32_t ln = idx & 63;
    float sum = s_out[0][m][ln] + s_out[1][m][ln] + s_out[2][m][ln] + s_out[3][m][ln];
    split_k_buf[(static_cast<int64_t>(sk_id) * M + m) * N + tn * 64 + ln] = sum;
  }
}

__global__ void hc_splitk_scale_silu_finalize_kernel(
    const float* __restrict__ sk_buf,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int32_t sk_cnt,
    int32_t M,
    int32_t N,
    float inv_scale) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t total = M * N;
  if (idx >= total) return;
  float sum = 0.0f;
  for (int32_t s = 0; s < sk_cnt; ++s) sum += sk_buf[static_cast<int64_t>(s) * total + idx];
  if (bias) sum += bf16_to_f32(bias[idx % N]);
  out[idx] = f32_to_bf16(silu_f32(bf16_to_f32(f32_to_bf16(sum)) * inv_scale));
}

// Marlin W4A16 Tensor Core Fused HC-4 Up + Sigmoid*H_norm + Stream Mean for M = 6..16 (1 launch, 0 HBM up!)
__global__ void w4a16_hc_up_mix_reduce_tc_m16_kernel(
    const __nv_bfloat16* __restrict__ down_bf16,  // [M, K] (K <= 512)
    const uint32_t* __restrict__ B_qweight,       // [K/16, (hc_count*H)*2]
    const void* __restrict__ B_scales,            // [K/g, hc_count*H]
    DType scale_dtype,
    const __nv_bfloat16* __restrict__ h_norm,     // [M, hc_count*H]
    __nv_bfloat16* __restrict__ blk_out,          // [M, H]
    int32_t M,
    int32_t hc_count,
    int32_t H,
    int32_t K,
    int32_t group_size) {
  constexpr int kWarps = 4;
  const int32_t tn = blockIdx.x;  // 0 .. H/64 - 1 (32 CTAs for H=2048)
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t N_total = hc_count * H;
  const int32_t h_tiles = H >> 6;
  const int32_t num_k_tiles = K >> 4;
  const int32_t k_tiles_per_group = group_size >> 4;
  const int32_t s_elem_bytes = (scale_dtype == DType::FP32) ? 4 : 2;

  __shared__ alignas(16) __nv_bfloat16 s_down[16][512];
  __shared__ float s_out[kWarps][16][64];
  __shared__ float s_mix[16][64];

  for (int32_t i = threadIdx.x; i < M * K; i += blockDim.x) {
    s_down[i / K][i % K] = down_bf16[i];
  }
  for (int32_t i = threadIdx.x; i < M * 64; i += blockDim.x) {
    s_mix[i >> 6][i & 63] = 0.0f;
  }
  __syncthreads();

  const int32_t r0 = group_id, r1 = group_id + 8;
  for (int32_t s = 0; s < hc_count; ++s) {
    const int32_t tn_s = s * h_tiles + tn;
    float acc[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
    }
    int32_t cached_g = -1;
    __half s_reg[8];
    for (int32_t tk = wid; tk < num_k_tiles; tk += kWarps) {
      const int32_t g = tk / k_tiles_per_group;
      if (g != cached_g) {
        cached_g = g;
        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(B_scales) +
                               static_cast<int64_t>(g) * N_total * s_elem_bytes;
        hc_load_marlin_scales_8(s_row, scale_dtype, tn_s, group_id, s_reg);
      }
      const int32_t k_base = tk << 4;
      uint32_t frag_a[4] = {0u, 0u, 0u, 0u};
      if (r0 < M) {
        frag_a[0] = *reinterpret_cast<const uint32_t*>(&s_down[r0][k_base + 2 * t]);
        frag_a[2] = *reinterpret_cast<const uint32_t*>(&s_down[r0][k_base + 2 * t + 8]);
      }
      if (r1 < M) {
        frag_a[1] = *reinterpret_cast<const uint32_t*>(&s_down[r1][k_base + 2 * t]);
        frag_a[3] = *reinterpret_cast<const uint32_t*>(&s_down[r1][k_base + 2 * t + 8]);
      }
      const uint4 qw = __ldg(reinterpret_cast<const uint4*>(
          B_qweight + static_cast<int64_t>(tk) * (N_total * 2) + tn_s * 128 + lane * 4));
      const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t w = words[j];
        const __half2 sc0 = __half2half2(s_reg[2 * j]);
        const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
        uint32_t fb0[2] = {hc_f16x2_to_bf16x2_u32(hc_dequant_u4x2_f16x2(w, sc0)),
                           hc_f16x2_to_bf16x2_u32(hc_dequant_u4x2_f16x2(w >> 4, sc0))};
        w8a16_mma_m16n8k16_bf16_f32(acc[2 * j], frag_a, fb0);
        uint32_t fb1[2] = {hc_f16x2_to_bf16x2_u32(hc_dequant_u4x2_f16x2(w >> 8, sc1)),
                           hc_f16x2_to_bf16x2_u32(hc_dequant_u4x2_f16x2(w >> 12, sc1))};
        w8a16_mma_m16n8k16_bf16_f32(acc[2 * j + 1], frag_a, fb1);
      }
    }
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int32_t c0 = nb * 8 + 2 * t;
      s_out[wid][r0][c0] = acc[nb][0];
      s_out[wid][r0][c0 + 1] = acc[nb][1];
      s_out[wid][r1][c0] = acc[nb][2];
      s_out[wid][r1][c0 + 1] = acc[nb][3];
    }
    __syncthreads();
    for (int32_t idx = threadIdx.x; idx < M * 64; idx += blockDim.x) {
      const int32_t m = idx >> 6;
      const int32_t ln = idx & 63;
      float up_sum = s_out[0][m][ln] + s_out[1][m][ln] + s_out[2][m][ln] + s_out[3][m][ln];
      float gate = sigmoid_f32(bf16_to_f32(f32_to_bf16(up_sum)));
      float hn = bf16_to_f32(h_norm[static_cast<int64_t>(m) * N_total + s * H + tn * 64 + ln]);
      s_mix[m][ln] += gate * hn;
    }
    __syncthreads();
  }

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  for (int32_t idx = threadIdx.x; idx < M * 64; idx += blockDim.x) {
    const int32_t m = idx >> 6;
    const int32_t ln = idx & 63;
    blk_out[static_cast<int64_t>(m) * H + tn * 64 + ln] = f32_to_bf16(s_mix[m][ln] * inv_hc);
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

template <int kCapM, int kWarpsPerRow>
__global__ void moe_router_gemv_f32_batched_kernel(
    const __nv_bfloat16* __restrict__ hidden,         // [actual_M, H]
    const __nv_bfloat16* __restrict__ router_weight,  // [E, H]
    float* __restrict__ logits_out,                   // [actual_M, E]
    int32_t actual_M,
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
  float acc[kCapM];
  #pragma unroll
  for (int m = 0; m < kCapM; ++m) acc[m] = 0.0f;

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
    for (int m = 0; m < kCapM; ++m) {
      if (m < actual_M) {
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
  }

  __shared__ float s_red[kRowsPerBlk][kWarpsPerRow][kCapM];
  #pragma unroll
  for (int m = 0; m < kCapM; ++m) {
    if (m < actual_M) {
      float v = warp_reduce_sum(acc[m]);
      if (lane == 0) s_red[row_in_blk][w_in_row][m] = v;
    }
  }
  __syncthreads();
  if (w_in_row == 0 && lane < actual_M) {
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarpsPerRow; ++w) sum += s_red[row_in_blk][w][lane];
    logits_out[static_cast<int64_t>(lane) * E + e] = sum;
  }
}

// ===========================================================================
// 8. MoE Router GEMV/GEMM + FP32 Softmax + Top-K + Renormalization
// ===========================================================================
__device__ __forceinline__ void router_topk_from_shared(
    float* s_logits, int32_t t, int32_t num_experts, int32_t top_k,
    bool norm_topk_prob, int32_t* topk_ids, void* topk_weights, bool weights_bf16) {
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t num_warps = blockDim.x >> 5;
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

#if __CUDA_ARCH__ >= 800
  if (num_experts == 256 && top_k == 8) {
    // Non-negative FP32 probabilities sort in unsigned bit order. Reserve
    // zero for removed candidates so underflowed probabilities still tie
    // by the lowest expert id. Keep the original FP32 normalization order.
    if (wid == 0) {
      unsigned keys[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) keys[i] = __float_as_uint(s_logits[i * 32 + lane]) + 1u;
      int selected = 0;
      float weight = 0.0f;
      float sum = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        unsigned best = keys[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) best = max(best, keys[i]);
        best = __reduce_max_sync(0xffffffffu, best);
        int id = 256;
        #pragma unroll
        for (int i = 7; i >= 0; --i) {
          if (keys[i] == best) id = i * 32 + lane;
        }
        id = __reduce_min_sync(0xffffffffu, id);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (id == i * 32 + lane) keys[i] = 0;
        }
        const float value = __uint_as_float(best - 1u);
        sum += value;
        if (k == lane) {
          selected = id;
          weight = value;
        }
      }
      if (lane < 8) {
        const int64_t off = static_cast<int64_t>(t) * 8 + lane;
        topk_ids[off] = selected;
        if (norm_topk_prob && sum > 0.0f) weight *= 1.0f / sum;
        if (weights_bf16) reinterpret_cast<__nv_bfloat16*>(topk_weights)[off] = f32_to_bf16(weight);
        else reinterpret_cast<float*>(topk_weights)[off] = weight;
      }
    }
    return;
  }
#endif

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

__global__ void moe_router_softmax_topk_from_logits_kernel(
    const float* __restrict__ logits_in,  // [T, E]
    int32_t* __restrict__ topk_ids,
    void* __restrict__ topk_weights,
    bool weights_bf16,
    int32_t num_experts,
    int32_t top_k,
    bool norm_topk_prob,
    const uint8_t* shared_q = nullptr,
    int shared_bytes = 0) {
  extern __shared__ float s_logits[];
  const int32_t t = blockIdx.x;
  // The T=1 selector uses one CTA. The other CTAs can fetch the shared
  // expert without knowing any of the top-k ids. This is only an L2 hint,
  // with no new ordering dependency or change to the FP32 reduction.
  if (shared_q && t != 0) {
    for (int i = (t - 1) * 256 + threadIdx.x; i < shared_bytes / 128;
         i += (gridDim.x - 1) * 256) {
      asm volatile("prefetch.global.L2 [%0];" :: "l"(shared_q + 128 * i));
    }
    return;
  }
  const float* row = logits_in + static_cast<int64_t>(t) * num_experts;
  for (int e = threadIdx.x; e < num_experts; e += blockDim.x) s_logits[e] = row[e];
  __syncthreads();
  router_topk_from_shared(s_logits, t, num_experts, top_k, norm_topk_prob,
                          topk_ids, topk_weights, weights_bf16);
}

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

  router_topk_from_shared(s_logits, t, num_experts, top_k, norm_topk_prob,
                          topk_ids, topk_weights, weights_bf16);
}

// The prefill FP32 dot product keeps the one-row kernel's exact lane order.
// Reuse each vector for R tokens and E experts before the next iteration.
__global__ void router_prefill_logits_kernel(const uint4* __restrict__ x, const uint4* __restrict__ w,
                                             float* __restrict__ logits, int T) {
  constexpr int R = 8, E = 8, kWarps = 2;
  const int t0 = blockIdx.y * R;
  const int expert0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * E;
  const int lane = threadIdx.x & 31;
  float acc[R][E] = {};
#pragma unroll 2
  for (int i = lane; i < 256; i += 32) {
    uint4 row[R];
#pragma unroll
    for (int r = 0; r < R; ++r) row[r] = __ldg(x + min(t0 + r, T - 1) * 256 + i);
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const uint4 b = __ldg(w + (expert0 + e) * 256 + i);
      const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&row[r]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fa = __bfloat1622float2(a2[j]);
          const float2 fb = __bfloat1622float2(b2[j]);
          acc[r][e] += fa.x * fb.x + fa.y * fb.y;
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const float sum = warp_reduce_sum(acc[r][e]);
      if (!lane && t0 + r < T) logits[(t0 + r) * 256 + expert0 + e] = sum;
    }
  }
}

// Qwen4 prefill. Share each 16-byte weight load across four tokens while
// keeping the same FP32 dot product order and top-k tie breaks as one row.
template <int kRows>
__global__ void moe_router_prefill_kernel(
    const uint4* __restrict__ hidden,
    const uint4* __restrict__ router_weight,
    int32_t* __restrict__ topk_ids,
    void* __restrict__ topk_weights,
    bool weights_bf16,
    int32_t T,
    int32_t top_k,
    bool norm_topk_prob) {
  constexpr int kVectors = 2048 / 8;
  constexpr int kExperts = 256;
  const int32_t first = blockIdx.x * kRows;
  const int32_t rows = min(kRows, T - first);
  const int32_t wid = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  __shared__ uint4 s_hidden[kRows][kVectors];
  __shared__ float s_logits[kRows][kExperts];
  #pragma unroll
  for (int r = 0; r < kRows; ++r) {
    s_hidden[r][threadIdx.x] = r < rows ? hidden[(first + r) * kVectors + threadIdx.x]
                                         : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  for (int e = wid; e < kExperts; e += 8) {
    float acc[kRows] = {};
    #pragma unroll 2
    for (int i = lane; i < kVectors; i += 32) {
      const uint4 b = __ldg(router_weight + e * kVectors + i);
      const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
      #pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const uint4 a = s_hidden[r][i];
        const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 fa = __bfloat1622float2(a2[k]);
          const float2 fb = __bfloat1622float2(b2[k]);
          acc[r] += fa.x * fb.x + fa.y * fb.y;
        }
      }
    }
    #pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const float sum = warp_reduce_sum(acc[r]);
      if (lane == 0) s_logits[r][e] = sum;
    }
  }
  __syncthreads();

  for (int r = 0; r < rows; ++r) {
    router_topk_from_shared(s_logits[r], first + r, kExperts, top_k, norm_topk_prob,
                            topk_ids, topk_weights, weights_bf16);
    __syncthreads();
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
// 10. 28-SM 2-Stage Parallel Top-K/Top-P/Argmax Sampling,
//     Lossless Leviathan et al. MTP Speculative Rejection Verification,
//     Device-Controlled Penalties & UVA Embedding Gather
// ===========================================================================
constexpr int32_t kTopkMaxTotalBlocks = 128;
constexpr int32_t kTopkMaxK = kMaxSamplingDistK;  // 128
constexpr int32_t kMaxMtpVerifyRows = 64;         // Covers MTP (<=6), Graph Suffix (<=16), TC Burst Suffix (<=64)
constexpr uint64_t kSamplingGoldenRatio = 0x9e3779b97f4a7c15ULL;

// Per-device static scratch (~137 KiB/GPU: zero cudaMalloc, 100% CUDA Graph capturable!)
__device__ float g_sample_s1_val[kTopkMaxTotalBlocks * kTopkMaxK];
__device__ int32_t g_sample_s1_idx[kTopkMaxTotalBlocks * kTopkMaxK];
__device__ int32_t g_verify_tgt_ids[kMaxMtpVerifyRows * kTopkMaxK];
__device__ float g_verify_tgt_probs[kMaxMtpVerifyRows * kTopkMaxK];
__device__ int32_t g_verify_tgt_lens[kMaxMtpVerifyRows];
__device__ float g_sample_full_max[kTopkMaxTotalBlocks];
__device__ float g_sample_full_sum[kTopkMaxTotalBlocks];

__device__ __forceinline__ float load_logit_f32(const void* logits, int64_t idx, DType dt) {
  if (dt == DType::BF16) return bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(logits)[idx]);
  if (dt == DType::FP16) return f16_to_f32(reinterpret_cast<const __half*>(logits)[idx]);
  return reinterpret_cast<const float*>(logits)[idx];
}

__device__ __forceinline__ float sanitize_logit(float x) {
  return isnan(x) ? -INFINITY : x;
}

__device__ __forceinline__ bool is_better_pair(float va, int32_t ia, float vb, int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ float splitmix64_uniform01(uint64_t seed) {
  uint64_t z = seed + kSamplingGoldenRatio;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

// 256-thread parallel Bitonic Sort on 512 elements (descending by val, ascending by idx).
// Keeps exact canonical Top-K in s_val[0..eff_k-1] / s_idx[0..eff_k-1] and resets s_cand_cnt = 0.
__device__ __forceinline__ void compact_top_k_512(
    float* __restrict__ s_val,
    int32_t* __restrict__ s_idx,
    int32_t eff_k,
    int32_t& s_cand_cnt) {
  const int tid = threadIdx.x;  // 0..255
  const int32_t valid_end = 128 + s_cand_cnt;
  for (int i = tid; i < 512; i += 256) {
    if ((i >= eff_k && i < 128) || i >= valid_end) {
      s_val[i] = -INFINITY;
      s_idx[i] = 0x7fffffff;
    }
  }
  __syncthreads();

  #pragma unroll
  for (int k = 2; k <= 512; k <<= 1) {
    #pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int low_mask = j - 1;
      const int ix = ((tid & ~low_mask) << 1) | (tid & low_mask);
      const int iy = ix | j;
      const bool dir_desc = ((ix & k) == 0);
      float va = s_val[ix];
      float vb = s_val[iy];
      int32_t ia = s_idx[ix];
      int32_t ib = s_idx[iy];
      bool a_better = is_better_pair(va, ia, vb, ib);
      if (dir_desc ? !a_better : a_better) {
        s_val[ix] = vb;
        s_idx[ix] = ib;
        s_val[iy] = va;
        s_idx[iy] = ia;
      }
      __syncthreads();
    }
  }

  if (tid == 0) s_cand_cnt = 0;
  __syncthreads();
}

__device__ __forceinline__ void push_cand_and_compact(
    bool pass,
    float val,
    int32_t idx,
    int32_t eff_k,
    float* __restrict__ s_val,
    int32_t* __restrict__ s_idx,
    int32_t& s_cand_cnt,
    float& thresh_val,
    int32_t& thresh_idx) {
  const int lane = threadIdx.x & 31;
  uint32_t wmask = __ballot_sync(0xffffffffu, pass);
  if (wmask != 0u) {
    int32_t wcnt = __popc(wmask);
    int32_t woff = __popc(wmask & ((1u << lane) - 1u));
    int32_t base = 0;
    if (lane == 0) base = atomicAdd(&s_cand_cnt, wcnt);
    base = __shfl_sync(0xffffffffu, base, 0);
    if (pass) {
      s_val[128 + base + woff] = val;
      s_idx[128 + base + woff] = idx;
    }
  }
  __syncthreads();
  if (s_cand_cnt > 128) {
    compact_top_k_512(s_val, s_idx, eff_k, s_cand_cnt);
    thresh_val = s_val[eff_k - 1];
    thresh_idx = s_idx[eff_k - 1];
  }
  // Consecutive vector lanes call this helper without an intervening barrier.
  // Finish reading the count before any warp appends the next candidates.
  __syncthreads();
}

__device__ __forceinline__ int32_t map_logit_tok(const int32_t* idx_to_tok, int32_t idx) {
  return (idx_to_tok != nullptr) ? __ldg(&idx_to_tok[idx]) : idx;
}

__device__ __forceinline__ void update_best_greedy_mapped(
    float x, int32_t raw_idx, const int32_t* idx_to_tok, float& bv, int32_t& bi) {
  if (x > bv) {
    bv = x;
    bi = map_logit_tok(idx_to_tok, raw_idx);
  } else if (x == bv) {
    const int32_t tok = map_logit_tok(idx_to_tok, raw_idx);
    if (tok < bi) bi = tok;
  }
}

// Stage 1: Multi-CTA (G CTAs per row across all 28 SMs) 1-Pass Vectorized Slice Argmax / Top-K!
// Supports host params OR device-resident DeviceSamplingCtrl (100% CUDA Graph capturable).
template<bool kShard = false>
__global__ void sample_stage1_kernel(
    const void* __restrict__ logits,
    DType logit_dtype,
    int32_t vocab_size,
    int32_t G,
    float host_temperature,
    int32_t host_top_k,
    const DeviceSamplingCtrl* __restrict__ d_ctrl,
    float* __restrict__ stage1_val,
    int32_t* __restrict__ stage1_idx,
    GreedyShard* __restrict__ shards = nullptr,
    const int32_t* __restrict__ idx_to_tok = nullptr) {
  const int32_t g = blockIdx.x;
  const int32_t b = blockIdx.y;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  constexpr int kWarps = 8;

  const float temperature = (d_ctrl != nullptr) ? d_ctrl->temperature : host_temperature;
  const int32_t top_k = (d_ctrl != nullptr) ? d_ctrl->top_k : host_top_k;
  const bool is_greedy = (temperature <= 1e-6f || top_k == 1);
  const int32_t eff_k = (top_k > 0 && top_k <= kTopkMaxK) ? min(top_k, vocab_size)
                                                          : min(kTopkMaxK, vocab_size);

  const int64_t row_off = static_cast<int64_t>(b) * vocab_size;
  const bool is_bf16 = (logit_dtype == DType::BF16);
  const bool is_fp16 = (logit_dtype == DType::FP16);
  const bool is_fp32 = (logit_dtype == DType::FP32);

  const uint8_t* row_bytes_ptr =
      reinterpret_cast<const uint8_t*>(logits) + row_off * (is_fp32 ? 4LL : 2LL);
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_bytes_ptr) & 15u) == 0);

  if (kShard || is_greedy) {
    __shared__ float s_wval[kWarps];
    __shared__ int32_t s_widx[kWarps];
    float bv = -INFINITY;
    int32_t bi = 0x7fffffff;

    if ((is_bf16 || is_fp16) && aligned16 && vocab_size >= 8) {
      const int32_t total_v8 = vocab_size >> 3;
      const int32_t v_per = (total_v8 + G - 1) / G;
      const int32_t s8 = min(g * v_per, total_v8);
      const int32_t e8 = min(s8 + v_per, total_v8);
      const uint4* rvec = reinterpret_cast<const uint4*>(row_bytes_ptr);
      for (int32_t vi = s8 + tid; vi < e8; vi += 256) {
        uint4 raw = __ldg(&rvec[vi]);
        const int32_t base_v = vi << 3;
        if (is_bf16) {
          const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            float2 f = __bfloat1622float2(b2[p]);
            update_best_greedy_mapped(sanitize_logit(f.x), base_v + 2 * p, idx_to_tok, bv, bi);
            update_best_greedy_mapped(sanitize_logit(f.y), base_v + 2 * p + 1, idx_to_tok, bv, bi);
          }
        } else {
          const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            float2 f = __half22float2(h2[p]);
            update_best_greedy_mapped(sanitize_logit(f.x), base_v + 2 * p, idx_to_tok, bv, bi);
            update_best_greedy_mapped(sanitize_logit(f.y), base_v + 2 * p + 1, idx_to_tok, bv, bi);
          }
        }
      }
      if (g == G - 1) {
        for (int32_t v = (total_v8 << 3) + tid; v < vocab_size; v += 256) {
          float x = sanitize_logit(load_logit_f32(logits, row_off + v, logit_dtype));
          update_best_greedy_mapped(x, v, idx_to_tok, bv, bi);
        }
      }
    } else if (is_fp32 && aligned16 && vocab_size >= 4) {
      const int32_t total_v4 = vocab_size >> 2;
      const int32_t v_per = (total_v4 + G - 1) / G;
      const int32_t s4 = min(g * v_per, total_v4);
      const int32_t e4 = min(s4 + v_per, total_v4);
      const float4* rvec = reinterpret_cast<const float4*>(row_bytes_ptr);
      for (int32_t vi = s4 + tid; vi < e4; vi += 256) {
        float4 f = __ldg(&rvec[vi]);
        const int32_t base_v = vi << 2;
        float vals[4] = {sanitize_logit(f.x), sanitize_logit(f.y), sanitize_logit(f.z), sanitize_logit(f.w)};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          update_best_greedy_mapped(vals[r], base_v + r, idx_to_tok, bv, bi);
        }
      }
      if (g == G - 1) {
        for (int32_t v = (total_v4 << 2) + tid; v < vocab_size; v += 256) {
          float x = sanitize_logit(load_logit_f32(logits, row_off + v, logit_dtype));
          update_best_greedy_mapped(x, v, idx_to_tok, bv, bi);
        }
      }
    } else {
      const int32_t per = (vocab_size + G - 1) / G;
      const int32_t vs = min(g * per, vocab_size);
      const int32_t ve = min(vs + per, vocab_size);
      for (int32_t v = vs + tid; v < ve; v += 256) {
        float x = sanitize_logit(load_logit_f32(logits, row_off + v, logit_dtype));
        update_best_greedy_mapped(x, v, idx_to_tok, bv, bi);
      }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (is_better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wval[wid] = bv; s_widx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
      float wv = (lane < kWarps) ? s_wval[lane] : -INFINITY;
      int32_t wi = (lane < kWarps) ? s_widx[lane] : 0x7fffffff;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, wv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
        if (is_better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; }
      }
      if (lane == 0) {
        if constexpr (kShard) {
          shards[b].scores[g] = wv;
          shards[b].ids[g] = wi;
        } else {
          stage1_val[b * G + g] = wv;
          stage1_idx[b * G + g] = wi;
        }
      }
    }
    return;
  }

  // Stochastic Top-K path: 1-pass streaming-threshold + 256-thread Bitonic Sort (exact!)
  __shared__ float s_val[512];
  __shared__ int32_t s_idx[512];
  __shared__ int32_t s_cand_cnt;

  if (tid < 128) {
    s_val[tid] = -INFINITY;
    s_idx[tid] = 0x7fffffff;
  }
  if (tid == 0) s_cand_cnt = 0;
  __syncthreads();

  float thresh_val = -INFINITY;
  int32_t thresh_idx = 0x7fffffff;

  if ((is_bf16 || is_fp16) && aligned16 && vocab_size >= 8) {
    const int32_t total_v8 = vocab_size >> 3;
    const int32_t v_per = (total_v8 + G - 1) / G;
    const int32_t s8 = min(g * v_per, total_v8);
    const int32_t e8 = min(s8 + v_per, total_v8);
    const uint4* rvec = reinterpret_cast<const uint4*>(row_bytes_ptr);

    for (int32_t tile = s8; tile < e8; tile += 256) {
      const int32_t vi = tile + tid;
      float vals[8];
      int32_t base_v = vi << 3;
      uint32_t pass_bits = 0u;
      if (vi < e8) {
        uint4 raw = __ldg(&rvec[vi]);
        if (is_bf16) {
          const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            float2 f = __bfloat1622float2(b2[p]);
            vals[2 * p] = sanitize_logit(f.x);
            vals[2 * p + 1] = sanitize_logit(f.y);
          }
        } else {
          const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            float2 f = __half22float2(h2[p]);
            vals[2 * p] = sanitize_logit(f.x);
            vals[2 * p + 1] = sanitize_logit(f.y);
          }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (vals[r] > thresh_val ||
              (vals[r] == thresh_val && map_logit_tok(idx_to_tok, base_v + r) < thresh_idx)) {
            pass_bits |= (1u << r);
          }
        }
      }
      if (__syncthreads_or(pass_bits != 0u)) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          bool p = (((pass_bits >> r) & 1u) != 0u);
          int32_t tok = p ? map_logit_tok(idx_to_tok, base_v + r) : 0x7fffffff;
          p = p && is_better_pair(vals[r], tok, thresh_val, thresh_idx);
          push_cand_and_compact(p, vals[r], tok, eff_k, s_val, s_idx,
                                s_cand_cnt, thresh_val, thresh_idx);
        }
      }
    }
    if (g == G - 1 && (vocab_size & 7) != 0) {
      const int32_t tv = (total_v8 << 3) + tid;
      float tx = (tv < vocab_size) ? sanitize_logit(load_logit_f32(logits, row_off + tv, logit_dtype))
                                   : -INFINITY;
      int32_t tok = (tv < vocab_size) ? map_logit_tok(idx_to_tok, tv) : 0x7fffffff;
      bool tp = (tv < vocab_size) && is_better_pair(tx, tok, thresh_val, thresh_idx);
      push_cand_and_compact(tp, tx, tok, eff_k, s_val, s_idx, s_cand_cnt, thresh_val, thresh_idx);
    }
  } else if (is_fp32 && aligned16 && vocab_size >= 4) {
    const int32_t total_v4 = vocab_size >> 2;
    const int32_t v_per = (total_v4 + G - 1) / G;
    const int32_t s4 = min(g * v_per, total_v4);
    const int32_t e4 = min(s4 + v_per, total_v4);
    const float4* rvec = reinterpret_cast<const float4*>(row_bytes_ptr);

    for (int32_t tile = s4; tile < e4; tile += 256) {
      const int32_t vi = tile + tid;
      float vals[4];
      int32_t base_v = vi << 2;
      uint32_t pass_bits = 0u;
      if (vi < e4) {
        float4 f = __ldg(&rvec[vi]);
        vals[0] = sanitize_logit(f.x);
        vals[1] = sanitize_logit(f.y);
        vals[2] = sanitize_logit(f.z);
        vals[3] = sanitize_logit(f.w);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          if (vals[r] > thresh_val ||
              (vals[r] == thresh_val && map_logit_tok(idx_to_tok, base_v + r) < thresh_idx)) {
            pass_bits |= (1u << r);
          }
        }
      }
      if (__syncthreads_or(pass_bits != 0u)) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          bool p = (((pass_bits >> r) & 1u) != 0u);
          int32_t tok = p ? map_logit_tok(idx_to_tok, base_v + r) : 0x7fffffff;
          p = p && is_better_pair(vals[r], tok, thresh_val, thresh_idx);
          push_cand_and_compact(p, vals[r], tok, eff_k, s_val, s_idx,
                                s_cand_cnt, thresh_val, thresh_idx);
        }
      }
    }
    if (g == G - 1 && (vocab_size & 3) != 0) {
      const int32_t tv = (total_v4 << 2) + tid;
      float tx = (tv < vocab_size) ? sanitize_logit(load_logit_f32(logits, row_off + tv, logit_dtype))
                                   : -INFINITY;
      int32_t tok = (tv < vocab_size) ? map_logit_tok(idx_to_tok, tv) : 0x7fffffff;
      bool tp = (tv < vocab_size) && is_better_pair(tx, tok, thresh_val, thresh_idx);
      push_cand_and_compact(tp, tx, tok, eff_k, s_val, s_idx, s_cand_cnt, thresh_val, thresh_idx);
    }
  } else {
    const int32_t per = (vocab_size + G - 1) / G;
    const int32_t vs = min(g * per, vocab_size);
    const int32_t ve = min(vs + per, vocab_size);
    for (int32_t tile = vs; tile < ve; tile += 256) {
      const int32_t v = tile + tid;
      float x = (v < ve) ? sanitize_logit(load_logit_f32(logits, row_off + v, logit_dtype))
                         : -INFINITY;
      int32_t tok = (v < ve) ? map_logit_tok(idx_to_tok, v) : 0x7fffffff;
      bool p = (v < ve) && is_better_pair(x, tok, thresh_val, thresh_idx);
      if (__syncthreads_or(p)) {
        push_cand_and_compact(p, x, tok, eff_k, s_val, s_idx, s_cand_cnt, thresh_val, thresh_idx);
      }
    }
  }

  if (s_cand_cnt > 0) {
    compact_top_k_512(s_val, s_idx, eff_k, s_cand_cnt);
  }

  const int32_t out_base = (b * G + g) * eff_k;
  if (tid < eff_k) {
    stage1_val[out_base + tid] = s_val[tid];
    stage1_idx[out_base + tid] = s_idx[tid];
  }
}

// Stage 2: 1 CTA/row merge of G*eff_k candidates -> exact Top-K/Top-P softmax, optional dist store & sample!
__global__ void sample_stage2_kernel(
    const float* __restrict__ stage1_val,
    const int32_t* __restrict__ stage1_idx,
    int32_t vocab_size,
    int32_t G,
    float host_temperature,
    float host_top_p,
    int32_t host_top_k,
    uint64_t host_seed,
    int32_t seed_row_offset,
    const DeviceSamplingCtrl* __restrict__ d_ctrl,
    int32_t* __restrict__ out_token_ids,    // optional [batch]
    int32_t* __restrict__ out_dist_ids,     // optional [batch, kTopkMaxK]
    float* __restrict__ out_dist_probs,     // optional [batch, kTopkMaxK]
    int32_t* __restrict__ out_dist_lens,    // optional [batch]
    int32_t id_limit = 0) {
  const int32_t b = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  constexpr int kWarps = 8;
  const int32_t eff_id_limit = (id_limit > 0) ? id_limit : vocab_size;

  const float temperature = (d_ctrl != nullptr) ? d_ctrl->temperature : host_temperature;
  const float top_p = (d_ctrl != nullptr) ? d_ctrl->top_p : host_top_p;
  const int32_t top_k = (d_ctrl != nullptr) ? d_ctrl->top_k : host_top_k;
  const uint64_t row_seed =
      (d_ctrl != nullptr)
          ? (d_ctrl->seed + static_cast<uint64_t>(b) * kSamplingGoldenRatio)
          : (host_seed + static_cast<uint64_t>(seed_row_offset + b) * kSamplingGoldenRatio);

  const bool is_greedy = (temperature <= 1e-6f || top_k == 1);
  if (is_greedy) {
    __shared__ float s_wval[kWarps];
    __shared__ int32_t s_widx[kWarps];
    float bv = -INFINITY;
    int32_t bi = 0x7fffffff;
    for (int32_t i = tid; i < G; i += 256) {
      float v = stage1_val[b * G + i];
      int32_t idx = stage1_idx[b * G + i];
      if (idx >= 0 && idx < eff_id_limit && is_better_pair(v, idx, bv, bi)) {
        bv = v;
        bi = idx;
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (is_better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wval[wid] = bv; s_widx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
      float wv = (lane < kWarps) ? s_wval[lane] : -INFINITY;
      int32_t wi = (lane < kWarps) ? s_widx[lane] : 0x7fffffff;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, wv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
        if (is_better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; }
      }
      if (lane == 0) {
        if (out_token_ids != nullptr) out_token_ids[b] = (wi < eff_id_limit) ? wi : 0;
        if (out_dist_lens != nullptr) out_dist_lens[b] = 0;
      }
    }
    return;
  }

  const int32_t eff_k = (top_k > 0 && top_k <= kTopkMaxK) ? min(top_k, vocab_size)
                                                          : min(kTopkMaxK, vocab_size);
  __shared__ float s_val[512];
  __shared__ int32_t s_idx[512];
  __shared__ int32_t s_cand_cnt;
  __shared__ int32_t s_keep;

  if (tid < 128) {
    s_val[tid] = -INFINITY;
    s_idx[tid] = 0x7fffffff;
  }
  if (tid == 0) s_cand_cnt = 0;
  __syncthreads();

  float thresh_val = -INFINITY;
  int32_t thresh_idx = 0x7fffffff;

  const int32_t total_cands = G * eff_k;
  const int32_t in_base = b * total_cands;
  for (int32_t tile = 0; tile < total_cands; tile += 256) {
    const int32_t pos = tile + tid;
    float v = -INFINITY;
    int32_t idx = 0x7fffffff;
    bool p = false;
    if (pos < total_cands) {
      v = stage1_val[in_base + pos];
      idx = stage1_idx[in_base + pos];
      p = (idx >= 0 && idx < eff_id_limit) && is_better_pair(v, idx, thresh_val, thresh_idx);
    }
    if (__syncthreads_or(p)) {
      push_cand_and_compact(p, v, idx, eff_k, s_val, s_idx, s_cand_cnt, thresh_val, thresh_idx);
    }
  }
  if (s_cand_cnt > 0) {
    compact_top_k_512(s_val, s_idx, eff_k, s_cand_cnt);
  }

  if (tid == 0) {
    const float inv_temp = 1.0f / temperature;
    int32_t valid_k = 0;
    for (int32_t k = 0; k < eff_k; ++k) {
      if (s_idx[k] >= 0 && s_idx[k] < eff_id_limit) valid_k = k + 1;
      else break;
    }
    if (valid_k <= 0) {
      s_idx[0] = 0;
      s_val[0] = 1.0f;
      valid_k = 1;
    }
    const float maxv = s_val[0] * inv_temp;
    float sum = 0.0f;
    for (int32_t k = 0; k < valid_k; ++k) {
      float ex = expf(s_val[k] * inv_temp - maxv);
      s_val[k] = ex;
      sum += ex;
    }
    const float inv_sum = 1.0f / fmaxf(sum, 1e-12f);
    float cdf = 0.0f;
    int32_t keep = valid_k;
    for (int32_t k = 0; k < valid_k; ++k) {
      s_val[k] *= inv_sum;
      cdf += s_val[k];
      if (cdf >= top_p) {
        keep = k + 1;
        break;
      }
    }
    float keep_sum = 0.0f;
    for (int32_t k = 0; k < keep; ++k) keep_sum += s_val[k];
    const float inv_keep = 1.0f / fmaxf(keep_sum, 1e-12f);
    for (int32_t k = 0; k < keep; ++k) {
      s_val[k] *= inv_keep;
    }
    s_keep = keep;

    if (out_token_ids != nullptr) {
      float u = splitmix64_uniform01(row_seed);
      float run = 0.0f;
      int32_t chosen = s_idx[0];
      for (int32_t k = 0; k < keep; ++k) {
        if (s_val[k] > 0.0f) chosen = s_idx[k];
      }
      for (int32_t k = 0; k < keep; ++k) {
        run += s_val[k];
        if (run >= u && s_val[k] > 0.0f) {
          chosen = s_idx[k];
          break;
        }
      }
      out_token_ids[b] = chosen;
    }
    if (out_dist_lens != nullptr) {
      out_dist_lens[b] = keep;
    }
  }
  __syncthreads();

  if (out_dist_ids != nullptr && out_dist_probs != nullptr) {
    const int32_t keep = s_keep;
    const int32_t dst_base = b * kTopkMaxK;
    if (tid < keep) {
      out_dist_ids[dst_base + tid] = s_idx[tid];
      out_dist_probs[dst_base + tid] = s_val[tid];
    }
  }
}

// Fast 28-SM 2-Stage Full-Vocab Softmax Sampling (when top_k <= 0 && top_p >= 0.9999f):
__device__ __forceinline__ float full_vocab_weight(float x, float peak) {
  // A fully masked tile contributes no mass. Positive infinities share
  // the mass equally, avoiding both forms of infinity minus infinity.
  if (peak == -INFINITY) return 0.0f;
  if (peak == INFINITY) return x == INFINITY ? 1.0f : 0.0f;
  return expf(x - peak);
}

__global__ void sample_fullvocab_stage1_kernel(
    const void* __restrict__ logits,
    DType logit_dtype,
    int32_t vocab_size,
    int32_t G,
    float inv_temp,
    float* __restrict__ blk_max,
    float* __restrict__ blk_sum) {
  const int32_t g = blockIdx.x;
  const int32_t b = blockIdx.y;
  const int32_t tid = threadIdx.x;
  const int64_t row_off = static_cast<int64_t>(b) * vocab_size;
  const int32_t per = (vocab_size + G - 1) / G;
  const int32_t vs = min(g * per, vocab_size);
  const int32_t ve = min(vs + per, vocab_size);

  float lmax = -INFINITY;
  for (int32_t v = vs + tid; v < ve; v += 256) {
    float x = sanitize_logit(load_logit_f32(logits, row_off + v, logit_dtype)) * inv_temp;
    lmax = fmaxf(lmax, x);
  }
  float gmax = block_reduce_max<256>(lmax);

  float lsum = 0.0f;
  for (int32_t v = vs + tid; v < ve; v += 256) {
    float x = sanitize_logit(load_logit_f32(logits, row_off + v, logit_dtype)) * inv_temp;
    lsum += full_vocab_weight(x, gmax);
  }
  float gsum = block_reduce_sum<256>(lsum);
  if (tid == 0) {
    blk_max[b * G + g] = gmax;
    blk_sum[b * G + g] = gsum;
  }
}

__global__ void sample_fullvocab_stage2_kernel(
    const void* __restrict__ logits,
    DType logit_dtype,
    int32_t vocab_size,
    int32_t G,
    float inv_temp,
    uint64_t host_seed,
    int32_t seed_row_offset,
    const float* __restrict__ blk_max,
    const float* __restrict__ blk_sum,
    int32_t* __restrict__ out_token_ids,
    const int32_t* __restrict__ idx_to_tok = nullptr) {
  const int32_t b = blockIdx.x;
  if (threadIdx.x != 0) return;

  float gmax = -INFINITY;
  for (int32_t g = 0; g < G; ++g) gmax = fmaxf(gmax, blk_max[b * G + g]);
  if (gmax == -INFINITY) {
    out_token_ids[b] = 0;  // No valid token. Match the greedy fallback.
    return;
  }
  float gsum = 0.0f;
  for (int32_t g = 0; g < G; ++g) {
    gsum += blk_sum[b * G + g] * full_vocab_weight(blk_max[b * G + g], gmax);
  }
  const uint64_t row_seed = host_seed + static_cast<uint64_t>(seed_row_offset + b) * kSamplingGoldenRatio;
  float u = splitmix64_uniform01(row_seed) * gsum;

  float pref = 0.0f;
  int32_t target_g = G - 1;
  for (int32_t g = 0; g < G; ++g) {
    float bs = blk_sum[b * G + g] * full_vocab_weight(blk_max[b * G + g], gmax);
    if (bs > 0.0f && pref + bs >= u) {
      target_g = g;
      break;
    }
    pref += bs;
  }

  const int32_t per = (vocab_size + G - 1) / G;
  const int32_t vs = min(target_g * per, vocab_size);
  const int32_t ve = min(vs + per, vocab_size);
  const int64_t row_off = static_cast<int64_t>(b) * vocab_size;
  float rem = u - pref;
  float cdf = 0.0f;
  int32_t chosen = 0;
  for (int32_t v = vs; v < ve; ++v) {
    float p = full_vocab_weight(sanitize_logit(load_logit_f32(logits, row_off + v, logit_dtype)) * inv_temp,
                                gmax);
    if (p <= 0.0f) continue;
    chosen = v;  // If the two reductions round differently, keep the last positive weight.
    cdf += p;
    if (cdf >= rem) break;
  }
  out_token_ids[b] = map_logit_tok(idx_to_tok, chosen);
}

// Both the host-staged verifier and the GPU draft path round each changed
// logit once, after applying penalties in the same order.
__device__ __forceinline__ void apply_one_logit_penalty(
    void* logits, DType logit_dtype, int64_t pos, int32_t cnt,
    float rep_pen, float freq_pen, float pres_pen) {
  float val = load_logit_f32(logits, pos, logit_dtype);
  if (rep_pen != 1.0f && rep_pen > 0.0f) {
    val = (val > 0.0f) ? (val / rep_pen) : (val * rep_pen);
  }
  if (freq_pen != 0.0f) val -= freq_pen * static_cast<float>(cnt);
  if (pres_pen != 0.0f) val -= pres_pen;
  if (logit_dtype == DType::BF16) {
    static_cast<__nv_bfloat16*>(logits)[pos] = __float2bfloat16(val);
  } else if (logit_dtype == DType::FP16) {
    static_cast<__half*>(logits)[pos] = __float2half(val);
  } else {
    static_cast<float*>(logits)[pos] = val;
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
    float pres_pen,
    const int32_t* __restrict__ tok_to_idx,
    int32_t tok_map_size) {
  const int32_t b = blockIdx.y;
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_unique) return;
  const int32_t raw_tid = seen_ids[idx];
  const int32_t col = (tok_to_idx != nullptr)
                          ? ((raw_tid >= 0 && raw_tid < tok_map_size) ? tok_to_idx[raw_tid] : -1)
                          : raw_tid;
  if (col < 0 || col >= vocab_size) return;
  const int32_t cnt = seen_counts[idx];
  if (cnt <= 0) return;
  const int64_t pos = static_cast<int64_t>(b) * vocab_size + col;
  apply_one_logit_penalty(logits, logit_dtype, pos, cnt, rep_pen, freq_pen, pres_pen);
}

// Fixed-grid CUDA-Graph-capturable penalty kernel reading count/coefficients from device `d_ctrl`.
__global__ void apply_sampling_penalties_device_ctrl_kernel(
    void* __restrict__ logits,
    DType logit_dtype,
    int32_t vocab_size,
    const int32_t* __restrict__ seen_ids,
    const int32_t* __restrict__ seen_counts,
    const DevicePenaltyCtrl* __restrict__ d_ctrl,
    const int32_t* __restrict__ prior_drafts,
    int32_t num_prior_drafts,
    const int32_t* __restrict__ tok_to_idx,
    int32_t tok_map_size) {
  const int32_t num_unique = d_ctrl->num_unique;
  if (num_unique <= 0 && num_prior_drafts == 0) return;
  const float rep_pen = d_ctrl->repetition_penalty;
  const float freq_pen = d_ctrl->frequency_penalty;
  const float pres_pen = d_ctrl->presence_penalty;
  if (rep_pen == 1.0f && freq_pen == 0.0f && pres_pen == 0.0f) return;

  const int64_t row = static_cast<int64_t>(blockIdx.y) * vocab_size;
  const int32_t base_blocks = static_cast<int32_t>(gridDim.x) - num_prior_drafts;
  const int32_t draft = static_cast<int32_t>(blockIdx.x) - base_blocks;
  if (draft >= 0) {
    // One CTA per prior draft. Only the first occurrence of a new token owns
    // its logit. The immutable base list owns all previously seen tokens.
    const int32_t raw_tid = prior_drafts[draft];
    const int32_t col = (tok_to_idx != nullptr)
                            ? ((raw_tid >= 0 && raw_tid < tok_map_size) ? tok_to_idx[raw_tid] : -1)
                            : raw_tid;
    if (col < 0 || col >= vocab_size) return;
    for (int32_t i = 0; i < draft; ++i) {
      if (prior_drafts[i] == raw_tid) return;
    }
    int found = 0;
    for (int32_t i = threadIdx.x; i < num_unique; i += blockDim.x) {
      found |= (seen_ids[i] == raw_tid);
    }
    if (__syncthreads_or(found) || threadIdx.x != 0) return;
    int32_t cnt = 1;
    for (int32_t i = draft + 1; i < num_prior_drafts; ++i) cnt += (prior_drafts[i] == raw_tid);
    apply_one_logit_penalty(logits, logit_dtype, row + col, cnt, rep_pen, freq_pen, pres_pen);
    return;
  }

  const int32_t stride = base_blocks * blockDim.x;
  const int32_t num_generated = num_unique - d_ctrl->num_prompt_only;
  for (int32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_unique; idx += stride) {
    const int32_t raw_tid = seen_ids[idx];
    const int32_t col = (tok_to_idx != nullptr)
                            ? ((raw_tid >= 0 && raw_tid < tok_map_size) ? tok_to_idx[raw_tid] : -1)
                            : raw_tid;
    if (col < 0 || col >= vocab_size) continue;
    int32_t cnt = idx < num_generated ? seen_counts[idx] : 0;
    for (int32_t i = 0; i < num_prior_drafts; ++i) cnt += (prior_drafts[i] == raw_tid);
    if (idx < num_generated && cnt <= 0) continue;
    apply_one_logit_penalty(logits, logit_dtype, row + col, cnt, rep_pen,
                            cnt > 0 ? freq_pen : 0.0f, cnt > 0 ? pres_pen : 0.0f);
  }
}

__global__ void mtp_accept_compare_kernel(
    const int32_t* __restrict__ target_sampled,
    const int32_t* __restrict__ draft_tokens,
    int32_t K,
    int32_t* __restrict__ num_accepted_out) {
  // The target samples already occupy the output buffer.
  for (int32_t i = 0; i < K; ++i) {
    if (target_sampled[i] != draft_tokens[i]) {
      *num_accepted_out = i + 1;
      return;
    }
  }
  *num_accepted_out = K + 1;
}

// Exact Lossless Leviathan et al. (2023) Speculative Rejection Verification Kernel:
//   - Accepts draft[i] iff u_i * p_draft(draft[i]) <= q_target(draft[i]) (exact prob min(1, q/p))
//   - On FIRST rejection at i: computes exact parallel residual r(v) = max(0, q_target(v) - p_draft(v))
//     over all <= 128 target support tokens, samples 1 replacement token via u_res, stops (num_acc = i+1)
//   - If all K drafts accepted: samples bonus (K+1)-th token directly from q_target[K] (num_acc = K+1)
__global__ void mtp_leviathan_reject_kernel(
    const int32_t* __restrict__ target_ids,    // [(K+1) * kTopkMaxK]
    const float* __restrict__ target_probs,    // [(K+1) * kTopkMaxK]
    const int32_t* __restrict__ target_lens,   // [K+1]
    const int32_t* __restrict__ draft_tokens,  // [K]
    const int32_t* __restrict__ draft_ids,     // [K * kTopkMaxK]
    const float* __restrict__ draft_probs,     // [K * kTopkMaxK]
    const int32_t* __restrict__ draft_lens,    // [K]
    int32_t K,
    uint64_t seed,
    int32_t* __restrict__ accepted_tokens,     // [K+1]
    int32_t* __restrict__ num_accepted_out) {  // [1]
  const int32_t tid = threadIdx.x;  // 0..127
  __shared__ float s_res[kTopkMaxK];
  __shared__ int32_t s_rejected;

  for (int32_t i = 0; i < K; ++i) {
    const int32_t t_len = min(target_lens[i], kTopkMaxK);
    const int32_t d_len = (draft_ids && draft_probs && draft_lens) ? min(draft_lens[i], kTopkMaxK) : 0;
    const int32_t d_tok = draft_tokens[i];
    const uint64_t row_seed = seed + static_cast<uint64_t>(i) * kSamplingGoldenRatio;
    const int32_t t_base = i * kTopkMaxK;
    const int32_t d_base = i * kTopkMaxK;

    if (tid == 0) {
      s_rejected = 0;
      if (d_len <= 0) {
        // Fallback if draft dist absent: sample from target distribution and check equality
        float u = splitmix64_uniform01(row_seed);
        float run = 0.0f;
        int32_t chosen = target_ids[t_base];
        for (int32_t t = 0; t < t_len; ++t) {
          if (target_probs[t_base + t] > 0.0f) chosen = target_ids[t_base + t];
        }
        for (int32_t t = 0; t < t_len; ++t) {
          run += target_probs[t_base + t];
          if (run >= u && target_probs[t_base + t] > 0.0f) {
            chosen = target_ids[t_base + t];
            break;
          }
        }
        accepted_tokens[i] = chosen;
        if (chosen != d_tok) {
          *num_accepted_out = i + 1;
          s_rejected = 2;  // already wrote replacement, exit immediately
        }
      } else {
        float q_i = 0.0f;
        for (int32_t t = 0; t < t_len; ++t) {
          if (target_ids[t_base + t] == d_tok) {
            q_i = target_probs[t_base + t];
            break;
          }
        }
        float p_i = 0.0f;
        for (int32_t j = 0; j < d_len; ++j) {
          if (draft_ids[d_base + j] == d_tok) {
            p_i = draft_probs[d_base + j];
            break;
          }
        }
        float u_i = splitmix64_uniform01(row_seed);
        if (p_i > 0.0f && q_i > 0.0f && (u_i * p_i <= q_i)) {
          accepted_tokens[i] = d_tok;
          s_rejected = 0;
        } else {
          s_rejected = 1;  // compute exact residual in parallel across 128 threads
        }
      }
    }
    __syncthreads();

    if (s_rejected == 2) return;
    if (s_rejected == 1) {
      float rv = 0.0f;
      if (tid < t_len) {
        const int32_t vid = target_ids[t_base + tid];
        const float qv = target_probs[t_base + tid];
        float pv = 0.0f;
        for (int32_t j = 0; j < d_len; ++j) {
          if (draft_ids[d_base + j] == vid) {
            pv = draft_probs[d_base + j];
            break;
          }
        }
        rv = fmaxf(0.0f, qv - pv);
      }
      s_res[tid] = rv;
      __syncthreads();

      if (tid == 0) {
        float res_sum = 0.0f;
        for (int32_t t = 0; t < t_len; ++t) res_sum += s_res[t];
        float u_res = splitmix64_uniform01(row_seed ^ 0xA5A5A5A5ULL);
        int32_t chosen = target_ids[t_base];
        if (res_sum > 1e-12f) {
          float thr = u_res * res_sum;
          float run = 0.0f;
          for (int32_t t = 0; t < t_len; ++t) {
            if (s_res[t] > 0.0f) chosen = target_ids[t_base + t];
          }
          for (int32_t t = 0; t < t_len; ++t) {
            run += s_res[t];
            if (run >= thr && s_res[t] > 0.0f) {
              chosen = target_ids[t_base + t];
              break;
            }
          }
        } else {
          // Degenerate FP rounding edge case when p_draft == q_target to machine precision
          float run = 0.0f;
          for (int32_t t = 0; t < t_len; ++t) {
            if (target_probs[t_base + t] > 0.0f) chosen = target_ids[t_base + t];
          }
          for (int32_t t = 0; t < t_len; ++t) {
            run += target_probs[t_base + t];
            if (run >= u_res && target_probs[t_base + t] > 0.0f) {
              chosen = target_ids[t_base + t];
              break;
            }
          }
        }
        accepted_tokens[i] = chosen;
        *num_accepted_out = i + 1;
      }
      return;
    }
    // All warps must consume the accept decision before lane 0 overwrites it.
    __syncthreads();
  }

  // All K drafts accepted -> sample bonus (K+1)-th token directly from q_target[K]!
  if (tid == 0) {
    const int32_t t_base = K * kTopkMaxK;
    const int32_t t_len = min(target_lens[K], kTopkMaxK);
    const uint64_t bonus_seed = seed + static_cast<uint64_t>(K) * kSamplingGoldenRatio;
    float u_bonus = splitmix64_uniform01(bonus_seed);
    float run = 0.0f;
    int32_t chosen = target_ids[t_base];
    for (int32_t t = 0; t < t_len; ++t) {
      if (target_probs[t_base + t] > 0.0f) chosen = target_ids[t_base + t];
    }
    for (int32_t t = 0; t < t_len; ++t) {
      run += target_probs[t_base + t];
      if (run >= u_bonus && target_probs[t_base + t] > 0.0f) {
        chosen = target_ids[t_base + t];
        break;
      }
    }
    accepted_tokens[K] = chosen;
    *num_accepted_out = K + 1;
  }
}

__global__ void expand_hc4_embeddings_kernel(const uint4* __restrict__ src,
                                             uint4* __restrict__ dst) {
  const size_t row = blockIdx.x;
  const uint4 value = src[row * 256 + threadIdx.x];
#pragma unroll
  for (int s = 0; s < 4; ++s) dst[(row * 4 + s) * 256 + threadIdx.x] = value;
}

// Coalesced 128-bit UVA Embedding Gather (1 CTA of 256 threads = 256 uint4 = 4096 B for H=2048!)
__global__ void gather_embed_from_uva_bf16_kernel(
    const int32_t* __restrict__ d_token_id,
    const __nv_bfloat16* __restrict__ uva_embed_table,
    int32_t vocab_size,
    int32_t hidden_size,
    __nv_bfloat16* __restrict__ out_embed) {
  const int32_t tid = *d_token_id;
  const bool valid = (tid >= 0 && tid < vocab_size && uva_embed_table != nullptr);
  const int32_t vec8 = hidden_size >> 3;
  const int32_t idx0 = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t stride = gridDim.x * blockDim.x;

  if ((hidden_size & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(out_embed) & 15u) == 0) &&
      (!valid || ((reinterpret_cast<uintptr_t>(uva_embed_table) & 15u) == 0))) {
    uint4* dst = reinterpret_cast<uint4*>(out_embed);
    if (valid) {
      const uint4* src = reinterpret_cast<const uint4*>(
          uva_embed_table + static_cast<int64_t>(tid) * hidden_size);
      for (int32_t i = idx0; i < vec8; i += stride) {
        dst[i] = src[i];
      }
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      for (int32_t i = idx0; i < vec8; i += stride) {
        dst[i] = z;
      }
    }
  } else {
    if (valid) {
      const __nv_bfloat16* src = uva_embed_table + static_cast<int64_t>(tid) * hidden_size;
      for (int32_t i = idx0; i < hidden_size; i += stride) {
        out_embed[i] = src[i];
      }
    } else {
      const __nv_bfloat16 z = f32_to_bf16(0.0f);
      for (int32_t i = idx0; i < hidden_size; i += stride) {
        out_embed[i] = z;
      }
    }
  }
}

inline bool uses_full_vocab(const SamplingParams& params) {
  return params.temperature > 1e-6f && params.top_k <= 0 && params.top_p >= 0.9999f;
}

inline int32_t choose_sample_grid_g(int32_t batch, int32_t vocab_size) {
  if (vocab_size <= 2048) return 1;
  const int32_t max_g_scratch = std::max<int32_t>(1, kTopkMaxTotalBlocks / std::max<int32_t>(1, batch));
  const int32_t max_g_vocab = std::max<int32_t>(1, vocab_size / 2048);
  const int32_t target_g = (batch == 1) ? 56 : std::max<int32_t>(1, (64 + batch - 1) / batch);
  return std::max<int32_t>(1, std::min<int32_t>(max_g_scratch, std::min<int32_t>(target_g, max_g_vocab)));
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

Status qsa_norm_mrope_bf16(TensorView& q, TensorView& k, TensorView& index_q,
                           const TensorView& q_norm, const TensorView& k_norm,
                           const TensorView& index_norm, const QsaPositions& pos,
                           const ModelConfig& config, void* cuda_stream) {
  if (q.empty() || k.empty() || index_q.empty() || q_norm.empty() ||
      k_norm.empty() || index_norm.empty() || q.ndim != 3 || k.ndim != 3 ||
      index_q.ndim != 3 || k.shape[0] != q.shape[0] || index_q.shape[0] != q.shape[0] ||
      k.shape[2] != q.shape[2] || pos.steps <= 0 || (q.shape[0] % pos.steps) != 0 ||
      (!pos.packed && (!pos.starts || pos.steps != 1)))
    return Status::error("Invalid QSA normalization shape or position layout");

  const int rows = static_cast<int>(q.shape[0]);
  const float eps = config.rms_norm_eps;
  if (q.shape[1] == 8 && q.shape[2] == 256 && k.shape[1] == 1 &&
      index_q.shape[1] == 4 && index_q.shape[2] == 128 &&
      config.rope_theta == 10000000.0 && config.partial_rotary_factor == 0.25f &&
      config.mrope_interleaved && config.mrope_section == std::array<int32_t, 3>{11, 11, 10}) {
    const int fp32 = (q_norm.dtype == DType::FP32 ? 1 : 0) |
                     (k_norm.dtype == DType::FP32 ? 2 : 0) |
                     (index_norm.dtype == DType::FP32 ? 4 : 0);
    const int warps = rows <= 4 ? 1 : 4;
    qsa_norm_mrope_kernel<<<(rows * 13 + warps - 1) / warps, warps * 32, 0, as_stream(cuda_stream)>>>(
        q.as<__nv_bfloat16>(), k.as<__nv_bfloat16>(), index_q.as<__nv_bfloat16>(),
        q_norm.data, k_norm.data, index_norm.data, fp32, pos, rows, eps);
    return cuda_status(cudaGetLastError(), "qsa_norm_mrope_kernel");
  }

  auto st = rmsnorm_bf16(q, q_norm, q, eps, true, 0, cuda_stream);
  if (!st) return st;
  st = rmsnorm_bf16(k, k_norm, k, eps, true, 0, cuda_stream);
  if (!st) return st;
  st = rmsnorm_bf16(index_q, index_norm, index_q, eps, true, 0, cuda_stream);
  if (!st) return st;
  TensorView empty;
  const float factor = config.partial_rotary_factor;
  const float index_factor = (factor * q.shape[2]) / index_q.shape[2];
  if (!pos.packed) {
    auto apply = [&](TensorView& a, TensorView& b, float f) {
      return apply_mrope_batched_bf16(a, b, nullptr, pos.slot_ids, pos.starts, pos.deltas,
                                      rows, config.rope_theta, f, config.mrope_interleaved,
                                      config.mrope_section, cuda_stream);
    };
    st = apply(q, k, factor);
    if (!st) return st;
    return apply(index_q, empty, index_factor);
  }
  for (int first = 0; first < rows; first += pos.steps) {
    auto p = TensorView::make_contiguous(const_cast<int32_t*>(pos.packed + 3 * first),
                                          {3, pos.steps}, DType::INT32, MemorySpace::Device);
    auto apply = [&](TensorView a, TensorView b, float f) {
      return apply_mrope_bf16(a, b, p, config.rope_theta, f, config.mrope_interleaved,
                              config.mrope_section, cuda_stream);
    };
    st = apply(q.slice_dim0(first, pos.steps), k.slice_dim0(first, pos.steps), factor);
    if (!st) return st;
    st = apply(index_q.slice_dim0(first, pos.steps), empty, index_factor);
    if (!st) return st;
  }
  return Status::ok();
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

// Shared helper (also invoked by DualGpuComm::all_reduce_hc_inject_pre_mix_bf16 fallback path)
// executing HC-4 Down+SiLU + Up+MixReduce directly from precomputed h_norm [T, 8192] for T <= 16.
Status hc_pre_mix_from_hnorm_bf16(const TensorView& h_norm,
                                  const HyperConnectionDesc& hc,
                                  TensorView& block_input_out,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  void* cuda_stream,
                                  bool match_solo,
                                  const void* h_norm_f16 = nullptr) {
  const int32_t total_T = static_cast<int32_t>(tensor_rows(h_norm));
  if (match_solo && total_T > kDecodeTileRows && total_T <= kMaxSoloOrderRows) {
    return split_decode_rows(total_T, [&](int start, int n) {
      auto out = block_input_out.slice_dim0(start, n);
      return hc_pre_mix_from_hnorm_bf16(h_norm.slice_dim0(start, n), hc, out,
                                         workspace, workspace_bytes, cuda_stream, true, nullptr);
    });
  }
  const bool small = total_T <= 5 || (match_solo && total_T <= kDecodeTileRows);
  if (total_T == 0) return Status::ok();
  const int32_t hc_count = hc.hc_count;
  const int32_t H = hc.hidden_size;
  const int32_t hc_dim = hc_count * H;
  const int32_t lowrank = hc.hc_lowrank;
  cudaStream_t stream = as_stream(cuda_stream);

  const size_t down_bytes = (static_cast<size_t>(total_T) * lowrank * 2 + 255ULL) & ~255ULL;
  if (workspace == nullptr || workspace_bytes < down_bytes + 65536ULL) {
    return Status::error("ops::hc_pre_mix_from_hnorm_bf16: insufficient workspace");
  }
  uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
  TensorView down = TensorView::make_contiguous(ws, {total_T, lowrank}, DType::BF16,
                                                MemorySpace::Device, h_norm.device_id);
  void* rem_ws = ws + down_bytes;
  size_t rem_bytes = workspace_bytes - down_bytes;

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const bool down_w4 = (hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G64 ||
                        hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G128);
  const bool up_w4 = (hc.input_mix_up.scheme == QuantScheme::MarlinW4A16_G64 ||
                      hc.input_mix_up.scheme == QuantScheme::MarlinW4A16_G128);
  void* down_f16 = nullptr;
  if (down_w4 && up_w4 && small && total_T >= 2 && rem_bytes >= down_bytes + 65536ULL) {
    down_f16 = rem_ws;
    rem_ws = static_cast<uint8_t*>(rem_ws) + down_bytes;
    rem_bytes -= down_bytes;
  }
  const bool down_w8 = (hc.input_mix_down.scheme == QuantScheme::W8A16_G128 ||
                        hc.input_mix_down.scheme == QuantScheme::W8A16_PerChannel) &&
                       (hc.input_mix_down.qweight.dtype == DType::INT8 ||
                        hc.input_mix_down.qweight.dtype == DType::FP8_E4M3);
  const bool up_w8 = (hc.input_mix_up.scheme == QuantScheme::W8A16_G128 ||
                      hc.input_mix_up.scheme == QuantScheme::W8A16_PerChannel) &&
                     (hc.input_mix_up.qweight.dtype == DType::INT8 ||
                      hc.input_mix_up.qweight.dtype == DType::FP8_E4M3) &&
                     ((lowrank & 15) == 0);

  Status st = Status::ok();
  // 1. Fused Down + (1/4)*SiLU
  if (down_w4) {
    if (small) {
      st = internal::hc_w4a16_down_silu(h_norm, hc.input_mix_down, down, inv_hc, rem_ws, rem_bytes,
                                        cuda_stream, h_norm_f16, down_f16);
      if (!st) return st;
    } else if (total_T <= 16 && (hc_dim % 16) == 0 && (lowrank % 64) == 0) {
      const int32_t gsize = (hc.input_mix_down.group_size > 0)
                                ? hc.input_mix_down.group_size
                                : ((hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
      const int32_t num_n_tiles = lowrank / 64;
      const size_t slice_bytes = static_cast<size_t>(total_T) * lowrank * sizeof(float);
      int32_t max_sk_ws = static_cast<int32_t>(rem_bytes / std::max<size_t>(1, slice_bytes));
      int32_t target = (56 + num_n_tiles - 1) / num_n_tiles;
      int32_t sk_cnt = std::min(std::min(target, std::min(16, max_sk_ws)), hc_dim / std::max(gsize, 128));
      if (sk_cnt < 1) sk_cnt = 1;
      float* sk_buf = reinterpret_cast<float*>(rem_ws);
      dim3 grid(num_n_tiles, sk_cnt);
      w4a16_hc_down_tc_m16_kernel<<<grid, 128, 0, stream>>>(
          h_norm.as<__nv_bfloat16>(), hc.input_mix_down.qweight.as<uint32_t>(),
          hc.input_mix_down.scales.data, hc.input_mix_down.scales.dtype,
          sk_buf, total_T, lowrank, hc_dim, gsize);
      st = cuda_status(cudaGetLastError(), "w4a16_hc_down_tc_m16_kernel");
      if (!st) return st;
      const int32_t total = total_T * lowrank;
      hc_splitk_scale_silu_finalize_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
          sk_buf, hc.input_mix_down.bias.empty() ? nullptr : hc.input_mix_down.bias.as<__nv_bfloat16>(),
          down.as<__nv_bfloat16>(), sk_cnt, total_T, lowrank, inv_hc);
      st = cuda_status(cudaGetLastError(), "hc_splitk_scale_silu_finalize_kernel");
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
  } else if (down_w8) {
    const bool is_fp8 = (hc.input_mix_down.qweight.dtype == DType::FP8_E4M3);
    const int32_t gsize = (hc.input_mix_down.scheme == QuantScheme::W8A16_PerChannel)
                              ? -1
                              : hc.input_mix_down.group_size;
    const bool per_ch = (gsize <= 0 || gsize >= hc_dim);
    const bool tc_dn_ok = (!small && total_T <= 16) && ((hc_dim & 127) == 0) &&
                          (per_ch || (gsize >= 64 && (gsize & 63) == 0)) &&
                          ((reinterpret_cast<uintptr_t>(h_norm.data) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(hc.input_mix_down.qweight.data) & 15u) == 0);
    if (tc_dn_ok) {
      // High-occupancy 4-warp (2,2,1) Grid Split-K Tensor Core + fused (1/4)*SiLU finalize!
      const int n_blocks = (lowrank + 15) / 16;  // 16 for lowrank=256
      const int32_t total_k_tiles = (hc_dim + 127) / 128;
      const size_t slice_bytes = static_cast<size_t>(total_T) * lowrank * sizeof(float);
      const int32_t max_sk_ws = (slice_bytes > 0) ? static_cast<int32_t>(rem_bytes / slice_bytes) : 1;
      int32_t sk_cnt = std::min<int32_t>(std::min<int32_t>(7, max_sk_ws), total_k_tiles);
      if (sk_cnt < 1) sk_cnt = 1;
      float* sk_buf = (sk_cnt > 1) ? reinterpret_cast<float*>(rem_ws) : nullptr;
      dim3 grid(n_blocks, sk_cnt);
      const __nv_bfloat16* dn_bias =
          hc.input_mix_down.bias.empty() ? nullptr : hc.input_mix_down.bias.as<__nv_bfloat16>();
      if (is_fp8) {
        w8a16_tc_decode_m16_kernel<true, 2, 2, 1, true><<<grid, 128, 0, stream>>>(
            h_norm.as<__nv_bfloat16>(), hc.input_mix_down.qweight.as<uint8_t>(),
            hc.input_mix_down.scales.data, hc.input_mix_down.scales.dtype,
            dn_bias, down.as<__nv_bfloat16>(), total_T, lowrank, hc_dim, gsize, inv_hc, sk_buf);
      } else {
        w8a16_tc_decode_m16_kernel<false, 2, 2, 1, true><<<grid, 128, 0, stream>>>(
            h_norm.as<__nv_bfloat16>(), hc.input_mix_down.qweight.as<uint8_t>(),
            hc.input_mix_down.scales.data, hc.input_mix_down.scales.dtype,
            dn_bias, down.as<__nv_bfloat16>(), total_T, lowrank, hc_dim, gsize, inv_hc, sk_buf);
      }
      st = cuda_status(cudaGetLastError(), "hc_w8a16_down_silu_tc");
      if (!st) return st;
      if (sk_cnt > 1) {
        const int32_t total = total_T * lowrank;
        w8a16_tc_splitk_finalize_kernel<true><<<(total + 255) / 256, 256, 0, stream>>>(
            sk_buf, dn_bias, down.as<__nv_bfloat16>(), sk_cnt, total_T, lowrank, inv_hc);
        st = cuda_status(cudaGetLastError(), "hc_w8a16_down_silu_tc_finalize");
        if (!st) return st;
      }
    } else if (!is_fp8 && total_T <= 8) {
      const int blocks = (lowrank + 1) / 2;  // 4 warps/row = 2 rows/CTA -> 128 CTAs (bit-exact M=1..5!)
      auto run_dn_w8 = [&]<int kM>() -> Status {
        if (hc_dim == 8192 && (lowrank & 1) == 0 && gsize == 128 && hc.input_mix_down.scales.dtype == DType::FP16 &&
            hc.input_mix_down.bias.empty() &&
            ((reinterpret_cast<uintptr_t>(h_norm.data) |
              reinterpret_cast<uintptr_t>(hc.input_mix_down.qweight.data)) & 15u) == 0) {
          constexpr int kCols = kM >= 3 ? 2 : 1;
          w8a16_g128_kernel<8192, 4, kM, true, kCols><<<lowrank / kCols, 128, 0, stream>>>(
              h_norm.as<uint4>(), hc.input_mix_down.qweight.as<uint4>(),
              hc.input_mix_down.scales.as<__half>(), down.as<__nv_bfloat16>(), lowrank, inv_hc);
          return cuda_status(cudaGetLastError(), "w8a16_g128_kernel HC down");
        }
        w8a16_gemv_batched_kernel<false, kM, 4, true><<<blocks, 256, 0, stream>>>(
            h_norm.as<__nv_bfloat16>(), hc.input_mix_down.qweight.as<uint8_t>(),
            hc.input_mix_down.scales.data, hc.input_mix_down.scales.dtype,
            hc.input_mix_down.bias.empty() ? nullptr : hc.input_mix_down.bias.as<__nv_bfloat16>(),
            down.as<__nv_bfloat16>(), lowrank, hc_dim, gsize, inv_hc);
        return cuda_status(cudaGetLastError(), "hc_w8a16_down_silu");
      };
      st = dispatch_decode_rows(total_T, run_dn_w8);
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
  } else {
    st = quant_linear_bf16(h_norm, hc.input_mix_down, down, false, rem_ws, rem_bytes, cuda_stream);
    if (!st) return st;
    int64_t n = static_cast<int64_t>(total_T) * lowrank;
    scale_silu_inplace_bf16_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
        down.as<__nv_bfloat16>(), n, inv_hc);
    st = cuda_status(cudaGetLastError(), "scale_silu_inplace_bf16_kernel");
    if (!st) return st;
  }

  // 2. Fused Up + Sigmoid*H_norm + Stream Mean (ZERO HBM up[8192] buffer!)
  if (up_w4) {
    if (small) {
      return internal::hc_w4a16_up_mix_reduce(down, hc.input_mix_up, h_norm, block_input_out,
                                              hc_count, H, cuda_stream, down_f16);
    }
    if (total_T <= 16 && lowrank <= 512 && (lowrank % 16) == 0 && (H % 64) == 0 &&
        hc.input_mix_up.bias.empty()) {
      const int32_t gsize = (hc.input_mix_up.group_size > 0)
                                ? hc.input_mix_up.group_size
                                : ((hc.input_mix_up.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
      w4a16_hc_up_mix_reduce_tc_m16_kernel<<<H / 64, 128, 0, stream>>>(
          down.as<__nv_bfloat16>(), hc.input_mix_up.qweight.as<uint32_t>(),
          hc.input_mix_up.scales.data, hc.input_mix_up.scales.dtype,
          h_norm.as<__nv_bfloat16>(), block_input_out.as<__nv_bfloat16>(),
          total_T, hc_count, H, lowrank, gsize);
      return cuda_status(cudaGetLastError(), "w4a16_hc_up_mix_reduce_tc_m16_kernel");
    }
  } else if (up_w8 && hc.input_mix_up.bias.empty()) {
    const bool is_fp8 = (hc.input_mix_up.qweight.dtype == DType::FP8_E4M3);
    const int32_t gsize = (hc.input_mix_up.scheme == QuantScheme::W8A16_PerChannel)
                              ? -1
                              : hc.input_mix_up.group_size;
    const bool per_ch = (gsize <= 0 || gsize >= lowrank);
    const bool tc_up_ok = (!small && total_T <= 16) && lowrank <= 512 && ((lowrank & 127) == 0) &&
                          (per_ch || (gsize >= 64 && (gsize & 63) == 0)) &&
                          ((reinterpret_cast<uintptr_t>(hc.input_mix_up.qweight.data) & 15u) == 0);
    if (tc_up_ok) {
      const int blocks = (H + 31) / 32;
      if (is_fp8) {
        w8a16_hc_up_mix_reduce_tc_m16_kernel<true><<<blocks, 128, 0, stream>>>(
            down.as<__nv_bfloat16>(), hc.input_mix_up.qweight.as<uint8_t>(),
            hc.input_mix_up.scales.data, hc.input_mix_up.scales.dtype,
            h_norm.as<__nv_bfloat16>(), block_input_out.as<__nv_bfloat16>(),
            total_T, hc_count, H, lowrank, gsize);
      } else {
        w8a16_hc_up_mix_reduce_tc_m16_kernel<false><<<blocks, 128, 0, stream>>>(
            down.as<__nv_bfloat16>(), hc.input_mix_up.qweight.as<uint8_t>(),
            hc.input_mix_up.scales.data, hc.input_mix_up.scales.dtype,
            h_norm.as<__nv_bfloat16>(), block_input_out.as<__nv_bfloat16>(),
            total_T, hc_count, H, lowrank, gsize);
      }
      return cuda_status(cudaGetLastError(), "w8a16_hc_up_mix_reduce_tc_m16_kernel");
    }
    if (!is_fp8 && total_T <= 8) {
      const bool fixed = hc_count == 4 && H == 2048 && lowrank == 256 && gsize == 128 &&
                         hc.input_mix_up.scales.dtype == DType::FP16 &&
                         ((reinterpret_cast<uintptr_t>(hc.input_mix_up.qweight.data) |
                           reinterpret_cast<uintptr_t>(down.data)) & 15u) == 0;
      const int blocks = (H + 15) / 16;
      auto run_up_w8 = [&]<int kM>() -> Status {
        if (fixed) {
          constexpr int kPairs = kM >= 4 ? 4 : 2;
          hc_up_g128_kernel<kM, kPairs><<<1024 / kPairs, 128, 0, stream>>>(
              down.as<uint4>(), hc.input_mix_up.qweight.as<uint4>(), hc.input_mix_up.scales.as<__half>(),
              h_norm.as<__nv_bfloat16>(), block_input_out.as<__nv_bfloat16>());
          return cuda_status(cudaGetLastError(), "hc_up_g128_kernel");
        }
        w8a16_hc_up_mix_reduce_kernel<kM><<<blocks, 256, 0, stream>>>(
            down.as<__nv_bfloat16>(), hc.input_mix_up.qweight.as<int8_t>(),
            hc.input_mix_up.scales.data, hc.input_mix_up.scales.dtype,
            h_norm.as<__nv_bfloat16>(), block_input_out.as<__nv_bfloat16>(),
            hc_count, H, lowrank, gsize);
        return cuda_status(cudaGetLastError(), "w8a16_hc_up_mix_reduce_kernel");
      };
      return dispatch_decode_rows(total_T, run_up_w8);
    }
  }

  const size_t hn_bytes = (static_cast<size_t>(total_T) * hc_dim * 2 + 255ULL) & ~255ULL;
  if (rem_bytes < hn_bytes) {
    return Status::error("ops::hc_pre_mix_from_hnorm_bf16: insufficient workspace for up fallback");
  }
  TensorView up = TensorView::make_contiguous(rem_ws, {total_T, hc_dim}, DType::BF16,
                                              MemorySpace::Device, h_norm.device_id);
  st = quant_linear_bf16(down, hc.input_mix_up, up, false,
                         static_cast<uint8_t*>(rem_ws) + hn_bytes,
                         rem_bytes - hn_bytes, cuda_stream);
  if (!st) return st;
  int64_t total = static_cast<int64_t>(total_T) * H;
  hc_mix_reduce_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      up.as<__nv_bfloat16>(), h_norm.as<__nv_bfloat16>(),
      block_input_out.as<__nv_bfloat16>(), total_T, hc_count, H);
  return cuda_status(cudaGetLastError(), "hc_mix_reduce_bf16_kernel");
}

Status hc_pre_mix_bf16(const TensorView& hc_stream_in,
                       const HyperConnectionDesc& hc,
                       TensorView& block_input_out,
                       TensorView& inj_weights_out,
                       float eps,
                       void* workspace,
                       size_t workspace_bytes,
                       void* cuda_stream,
                       bool match_solo) {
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

  // Fast fused Decode/MTP/Batched-MTP path (total_T <= 16, hc_count == 4, H == 2048):
  // - Keeps M = 1..5 bit-exact with K=0 (M=1).
  // - Uses sm_86 Tensor Cores for M = 6..16 (eliminating 8 MB/layer weight dequantization on Batched MTP!).
  if (total_T <= 16 && hc_count == 4 && H == 2048 && hc_dim == 8192 && lowrank <= 512) {
    const size_t hn_bytes = (static_cast<size_t>(total_T) * hc_dim * 2 + 255ULL) & ~255ULL;
    const size_t down_bytes = (static_cast<size_t>(total_T) * lowrank * 2 + 255ULL) & ~255ULL;
    if (workspace != nullptr && workspace_bytes >= hn_bytes + down_bytes + 65536ULL) {
      uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
      TensorView h_norm = TensorView::make_contiguous(ws, {total_T, hc_dim}, DType::BF16,
                                                      MemorySpace::Device, hc_stream_in.device_id);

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

      return hc_pre_mix_from_hnorm_bf16(h_norm, hc, block_input_out, ws + hn_bytes,
                                        workspace_bytes - hn_bytes, cuda_stream, match_solo);
    }
  }

  // Fast Prefill HC-4 path (total_T > 16): fused norm+inject + vectorized TC down + fused TC up-mix-reduce!
  if (total_T > 16 && hc_count == 4 && H == 2048 && hc_dim == 8192 && (lowrank % 32) == 0 &&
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
                         void* cuda_stream,
                         bool match_solo) {
  TensorView empty_inj;
  return hc_pre_mix_bf16(hc_stream_in, final_mixer, hidden_out, empty_inj,
                         eps, workspace, workspace_bytes, cuda_stream, match_solo);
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

    const bool match_solo = (T <= kMaxSoloOrderRows);
    Status st;
    bool ple_i8_done = false;
    if (T >= 64 && !match_solo && rem_ws != nullptr) {
      const auto pol = get_int8_prefill_policy();
      const bool both_w8 =
          pol.enabled && pol.dense_w8 &&
          (key_proj.scheme == QuantScheme::W8A16_G128 || key_proj.scheme == QuantScheme::W8A16_PerChannel) &&
          (val_proj.scheme == QuantScheme::W8A16_G128 || val_proj.scheme == QuantScheme::W8A16_PerChannel) &&
          key_proj.qweight.dtype == DType::INT8 && val_proj.qweight.dtype == DType::INT8 &&
          (embed_dim % 128) == 0;
      const bool both_w4 =
          pol.enabled &&
          key_proj.scheme == QuantScheme::MarlinW4A16_G64 &&
          val_proj.scheme == QuantScheme::MarlinW4A16_G64 &&
          (embed_dim % 64) == 0 && (hc_dim % 64) == 0 && (H % 64) == 0;
      if (both_w8 || both_w4) {
        const int32_t gsz = both_w8 ? 128 : 64;
        const bool mperm = !both_w8;
        const size_t xi8_b = (static_cast<size_t>(T) * embed_dim + 255ULL) & ~255ULL;
        const size_t xsc_b =
            (static_cast<size_t>(embed_dim / gsz) * T * sizeof(float) + 255ULL) & ~255ULL;
        if (rem_bytes >= xi8_b + xsc_b) {
          uint8_t* pws = reinterpret_cast<uint8_t*>(rem_ws);
          TensorView d_ei8 = TensorView::make_contiguous(
              pws, {T, embed_dim}, DType::INT8, MemorySpace::Device, engram_emb_bf16.device_id);
          TensorView d_esc = TensorView::make_contiguous(
              pws + xi8_b, {embed_dim / gsz, T}, DType::FP32,
              MemorySpace::Device, engram_emb_bf16.device_id);
          st = quant_bf16_to_int8_groupwise(eng_slice, d_ei8, d_esc, gsz, mperm, cuda_stream);
          if (!st) return st;
          st = quant_linear_int8_bf16(d_ei8, d_esc, gsz, mperm, key_proj, k_buf, cuda_stream);
          if (!st) return st;
          st = quant_linear_int8_bf16(d_ei8, d_esc, gsz, mperm, val_proj, v_buf, cuda_stream);
          if (!st) return st;
          ple_i8_done = true;
        }
      }
    }
    if (!ple_i8_done) {
      st = quant_linear_bf16(eng_slice, key_proj, k_buf, false, rem_ws, rem_bytes, cuda_stream,
                             match_solo);
      if (!st) return st;
      st = quant_linear_bf16(eng_slice, val_proj, v_buf, false, rem_ws, rem_bytes, cuda_stream,
                             match_solo);
      if (!st) return st;
    }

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
                            void* cuda_stream,
                            void* workspace,
                            size_t workspace_bytes,
                            const TensorView& shared_gate_up_qweight) {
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
  const size_t logits_bytes = static_cast<size_t>(T) * E * sizeof(float);
  float* d_logits = workspace_bytes >= logits_bytes &&
                            (reinterpret_cast<uintptr_t>(workspace) % alignof(float)) == 0
                        ? static_cast<float*>(workspace)
                        : nullptr;
  // Device-global logits can be overwritten by another inference stream
  // between GEMV and selection. Keep them local to the caller's stream.
  if (T >= 1 && T <= 16 && E <= 512 && H >= 512 && aligned16) {
    const bool temporary = !d_logits;
    if (temporary) {
      auto st = cuda_status(cudaMallocAsync(&d_logits, logits_bytes, stream), "router scratch");
      if (!st) return st;
    }
    const int blocks = (E + 3) / 4;  // 2 warps/row = 4 rows/CTA -> 64 CTAs for E=256!
    if (T == 1) {
      moe_router_gemv_f32_batched_kernel<1, 2><<<blocks, 256, 0, stream>>>(
          hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(), d_logits, T, E, H);
    } else if (T == 2) {
      moe_router_gemv_f32_batched_kernel<2, 2><<<blocks, 256, 0, stream>>>(
          hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(), d_logits, T, E, H);
    } else if (T == 3) {
      moe_router_gemv_f32_batched_kernel<3, 2><<<blocks, 256, 0, stream>>>(
          hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(), d_logits, T, E, H);
    } else if (T == 4) {
      moe_router_gemv_f32_batched_kernel<4, 2><<<blocks, 256, 0, stream>>>(
          hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(), d_logits, T, E, H);
    } else if (T == 5) {
      moe_router_gemv_f32_batched_kernel<5, 2><<<blocks, 256, 0, stream>>>(
          hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(), d_logits, T, E, H);
    } else if (T <= 8) {
      moe_router_gemv_f32_batched_kernel<8, 2><<<blocks, 256, 0, stream>>>(
          hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(), d_logits, T, E, H);
    } else {
      moe_router_gemv_f32_batched_kernel<16, 2><<<blocks, 256, 0, stream>>>(
          hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(), d_logits, T, E, H);
    }
    auto st = cuda_status(cudaGetLastError(), "moe_router_gemv_f32_batched_kernel");
    if (st) {
      const auto& q = shared_gate_up_qweight;
      const size_t bytes = T == 1 && E == 256 && H == 2048 && top_k == 8 &&
                                   q.mem_space == MemorySpace::Device && q.is_contiguous() && !q.empty()
                               ? q.nbytes() : 0;
      const bool prefetch = bytes == 512 * 1024 || bytes == 1024 * 1024;
      const int grid = prefetch ? 1 + 28 : T;
      moe_router_softmax_topk_from_logits_kernel<<<grid, 256, E * sizeof(float), stream>>>(
          d_logits, topk_ids.as<int32_t>(), topk_weights.data, weights_bf16, E, top_k, norm_topk_prob,
          prefetch ? q.as<uint8_t>() : nullptr, prefetch ? static_cast<int>(bytes) : 0);
      st = cuda_status(cudaGetLastError(), "moe_router_softmax_topk_from_logits_kernel");
    }
    if (temporary) {
      auto freed = cuda_status(cudaFreeAsync(d_logits, stream), "release router scratch");
      if (st && !freed) return freed;
    }
    return st;
  }
  if (T > 16 && T <= 65535 * 8 && E == 256 && H == 2048 && aligned16 && d_logits) {
    router_prefill_logits_kernel<<<dim3(16, (T + 7) / 8), 64, 0, stream>>>(
        hidden.as<uint4>(), router_weight.as<uint4>(), d_logits, T);
    auto st = cuda_status(cudaGetLastError(), "router_prefill_logits_kernel");
    if (!st) return st;
    moe_router_softmax_topk_from_logits_kernel<<<T, 256, E * sizeof(float), stream>>>(
        d_logits, topk_ids.as<int32_t>(), topk_weights.data, weights_bf16, E, top_k, norm_topk_prob);
    return cuda_status(cudaGetLastError(), "moe_router_softmax_topk_from_logits_kernel");
  }
  // Keep the single-row kernel on small chunks where a four-row grid
  // cannot fill both resident waves on SM86.
  if (T >= 512 && E == 256 && H == 2048 && aligned16) {
    constexpr int kRows = 4;
    moe_router_prefill_kernel<kRows><<<(T + kRows - 1) / kRows, 256, 0, stream>>>(
        hidden.as<uint4>(), router_weight.as<uint4>(), topk_ids.as<int32_t>(),
        topk_weights.data, weights_bf16, T, top_k, norm_topk_prob);
    return cuda_status(cudaGetLastError(), "moe_router_prefill_kernel");
  }
  const size_t smem_bytes = ((H + 7) & ~7) * sizeof(__nv_bfloat16) + E * sizeof(float);
  moe_router_topk_bf16_kernel<<<T, 256, smem_bytes, stream>>>(
      hidden.as<__nv_bfloat16>(), router_weight.as<__nv_bfloat16>(),
      topk_ids.as<int32_t>(), topk_weights.data, weights_bf16,
      E, H, top_k, norm_topk_prob);
  return cuda_status(cudaGetLastError(), "moe_router_topk_bf16_kernel");
}

namespace {
bool decode_rows_match(const TensorView& v, int64_t n) {
  return !v.empty() && v.dtype == DType::BF16 && v.is_contiguous() && v.numel() == n;
}

bool decode_matrix(const QuantLinearDesc& m, QuantScheme scheme, int rows) {
  if (m.scheme != scheme || m.in_features != 2048 || m.out_features != rows ||
      !m.bias.empty() || m.qweight.empty() || !m.qweight.is_contiguous() ||
      (reinterpret_cast<uintptr_t>(m.qweight.data) & 15u)) return false;
  if (scheme == QuantScheme::None) return decode_rows_match(m.qweight, static_cast<int64_t>(rows) * 2048);
  const bool w4 = scheme == QuantScheme::MarlinW4A16_G64;
  const int group = w4 ? 64 : 128;
  return (w4 || scheme == QuantScheme::W8A16_G128) &&
         m.qweight.dtype == (w4 ? DType::UINT32 : DType::INT8) &&
         m.qweight.nbytes() == static_cast<size_t>(rows) * (w4 ? 1024 : 2048) &&
         m.group_size == group && !m.scales.empty() && m.scales.is_contiguous() &&
         m.scales.dtype == DType::FP16 && m.scales.numel() == rows * (2048 / group) &&
         !(reinterpret_cast<uintptr_t>(m.scales.data) & 15u);
}

DecodeMatrix decode_view(const QuantLinearDesc& w, TensorView& out) {
  return {w.qweight.as<uint4>(), w.scales.as<uint4>(), out.as<__nv_bfloat16>()};
}

template <bool Qsa>
Status launch_inputs_decode(const DecodeInputs& p, QuantScheme scheme, int rows,
                            void* workspace, size_t workspace_bytes, void* stream) {
  if (scheme == QuantScheme::MarlinW4A16_G64) {
    return moe::project_marlin_decode(p, Qsa, rows, workspace, workspace_bytes, as_stream(stream));
  }
  return dispatch_decode_rows(rows, [&]<int kM>() {
    constexpr int kBigCols = (kM >= 4) ? 4 : 1;
    constexpr int kFirst = 1024 / kBigCols;
    constexpr int blocks = Qsa ? (kFirst + 256 + 256 + 320) : (kFirst + 512 / kBigCols + 16 + 16);
    w8_inputs_decode_kernel<Qsa, kM><<<blocks, 128, 0, as_stream(stream)>>>(p);
    return cuda_status(cudaGetLastError(), "w8_inputs_decode_kernel");
  });
}
}  // namespace

Status try_deltanet_projections_m1(
    const TensorView& x, const QuantLinearDesc& qkv, const QuantLinearDesc& z,
    const QuantLinearDesc& a, const QuantLinearDesc& b, TensorView& out_qkv,
    TensorView& out_z, TensorView& out_a, TensorView& out_b, bool& launched, void* stream,
    void* workspace, size_t workspace_bytes) {
  const auto scheme = qkv.scheme;
  const int64_t rows = (x.ndim > 0 && x.numel() % 2048 == 0) ? (x.numel() / 2048) : 0;
  launched = scheme != QuantScheme::None && rows >= 1 && rows <= kDecodeTileRows &&
             decode_rows_match(x, rows * 2048) &&
             !(reinterpret_cast<uintptr_t>(x.data) & 15u) &&
             decode_matrix(qkv, scheme, 4096) && decode_matrix(z, scheme, 2048) &&
             decode_matrix(a, QuantScheme::None, 16) && decode_matrix(b, QuantScheme::None, 16) &&
             decode_rows_match(out_qkv, rows * 4096) && decode_rows_match(out_z, rows * 2048) &&
             decode_rows_match(out_a, rows * 16) && decode_rows_match(out_b, rows * 16);
  if (!launched) return Status::ok();
  return launch_inputs_decode<false>({x.as<uint4>(), nullptr, decode_view(qkv, out_qkv),
                                      decode_view(z, out_z), decode_view(a, out_a),
                                      decode_view(b, out_b), nullptr, nullptr},
                                     scheme, static_cast<int>(rows), workspace, workspace_bytes, stream);
}

Status try_qsa_projections_m1(
    const TensorView& x, const QuantLinearDesc& q_gate, const QuantLinearDesc& k,
    const QuantLinearDesc& v, const QuantLinearDesc& index_qk, TensorView& out_q,
    TensorView& out_gate, TensorView& out_k, TensorView& out_v,
    TensorView& out_index_q, TensorView& out_index_k, bool& launched, void* stream,
    void* workspace, size_t workspace_bytes) {
  const auto scheme = q_gate.scheme;
  const int64_t rows = (x.ndim > 0 && x.numel() % 2048 == 0) ? (x.numel() / 2048) : 0;
  launched = scheme != QuantScheme::None && rows >= 1 && rows <= kDecodeTileRows &&
             decode_rows_match(x, rows * 2048) &&
             !(reinterpret_cast<uintptr_t>(x.data) & 15u) &&
             decode_matrix(q_gate, scheme, 4096) && decode_matrix(k, scheme, 256) &&
             decode_matrix(v, scheme, 256) && decode_matrix(index_qk, scheme, 640) &&
             decode_rows_match(out_q, rows * 2048) && decode_rows_match(out_gate, rows * 2048) &&
             decode_rows_match(out_k, rows * 256) && decode_rows_match(out_v, rows * 256) &&
             decode_rows_match(out_index_q, rows * 512) && decode_rows_match(out_index_k, rows * 128);
  if (!launched) return Status::ok();
  return launch_inputs_decode<true>({x.as<uint4>(), nullptr, decode_view(q_gate, out_q),
                                     decode_view(k, out_k), decode_view(v, out_v),
                                     decode_view(index_qk, out_index_q),
                                     out_gate.as<__nv_bfloat16>(), out_index_k.as<__nv_bfloat16>()},
                                    scheme, static_cast<int>(rows), workspace, workspace_bytes, stream);
}

Status quant_linear_bf16(const TensorView& input,
                         const QuantLinearDesc& weight,
                         TensorView& output,
                         bool use_fp16_acc,
                         void* workspace,
                         size_t workspace_bytes,
                         void* cuda_stream,
                         bool match_solo) {
  if (input.empty() || weight.qweight.empty() || output.empty()) {
    return Status::error("ops::quant_linear_bf16: empty tensor");
  }
  const int32_t M_rows = static_cast<int32_t>(tensor_rows(input));
  // QSA writes [B, heads, head_dim] (or twice head_dim for Q + gate).
  // Slice by the batch dimension regardless of how each row is factored.
  if (match_solo && M_rows > kDecodeTileRows && M_rows <= kMaxSoloOrderRows &&
      input.shape[0] == M_rows && output.shape[0] == M_rows) {
    // The large W8 projections can reuse each weight across all rows at the
    // graph sizes 12 and 16. Each warp keeps the same per-row reduction.
    const int n = weight.out_features;
    if ((M_rows == 12 || M_rows == 16) && weight.scheme == QuantScheme::W8A16_G128 &&
        weight.group_size == 128 && weight.in_features == 2048 && n >= 2048 && (n & 7) == 0 &&
        weight.qweight.dtype == DType::INT8 && weight.scales.dtype == DType::FP16 &&
        !weight.scales.empty() && weight.bias.empty() &&
        ((reinterpret_cast<uintptr_t>(input.data) |
          reinterpret_cast<uintptr_t>(weight.qweight.data)) & 15u) == 0) {
      auto project = [&]<int M>() {
        w8a16_g128_kernel<2048, 1, M, false, 2><<<n / 8, 128, 0, as_stream(cuda_stream)>>>(
            input.as<uint4>(), weight.qweight.as<uint4>(), weight.scales.as<__half>(),
            output.as<__nv_bfloat16>(), n);
      };
      if (M_rows == 12) project.template operator()<12>();
      else project.template operator()<16>();
      return cuda_status(cudaGetLastError(), "w8a16_g128_kernel wide batch");
    }
    return split_decode_rows(M_rows, [&](int start, int count) {
      auto out = output.slice_dim0(start, count);
      return quant_linear_bf16(input.slice_dim0(start, count), weight, out, use_fp16_acc,
                               workspace, workspace_bytes, cuda_stream, true);
    });
  }
  switch (weight.scheme) {
    case QuantScheme::MarlinW4A16_G128:
    case QuantScheme::MarlinW4A16_G64:
      if ((M_rows >= 64 || (M_rows > 16 && use_fp16_acc && weight.in_features == 2048 &&
                            weight.out_features % 64 == 0 && weight.scales.dtype == DType::FP16 &&
                            weight.group_size == 64)) &&
          workspace != nullptr && workspace_bytes >= 16ULL * 1024 * 1024) {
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
                          workspace, workspace_bytes, as_stream(cuda_stream), match_solo);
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

bool resolve_uva_device_ptr(int device_id, const void* host_ptr, const void** out_dev_ptr) {
  if (out_dev_ptr) *out_dev_ptr = nullptr;
  if (!host_ptr || !out_dev_ptr) return false;
  int prev_dev = 0;
  cudaGetDevice(&prev_dev);
  if (cudaSetDevice(device_id) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  int can_map = 0;
  int unified_addr = 0;
  cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device_id);
  cudaDeviceGetAttribute(&unified_addr, cudaDevAttrUnifiedAddressing, device_id);
  bool ok = false;
  if (can_map && unified_addr) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, host_ptr) == cudaSuccess &&
        attr.type == cudaMemoryTypeHost && attr.devicePointer != nullptr) {
      *out_dev_ptr = attr.devicePointer;
      ok = true;
    } else {
      cudaGetLastError();
      void* dp = nullptr;
      if (cudaHostGetDevicePointer(&dp, const_cast<void*>(host_ptr), 0) == cudaSuccess &&
          dp != nullptr) {
        *out_dev_ptr = dp;
        ok = true;
      } else {
        cudaGetLastError();
      }
    }
  }
  cudaSetDevice(prev_dev);
  return ok;
}

Status expand_hc4_embeddings_bf16(const void* embeddings, void* streams, int32_t rows,
                                  void* cuda_stream) {
  if (!embeddings || !streams || rows <= 0 || embeddings == streams ||
      ((reinterpret_cast<uintptr_t>(embeddings) | reinterpret_cast<uintptr_t>(streams)) & 15U))
    return Status::error("ops::expand_hc4_embeddings_bf16: invalid buffer or shape");
  expand_hc4_embeddings_kernel<<<rows, 256, 0, as_stream(cuda_stream)>>>(
      static_cast<const uint4*>(embeddings), static_cast<uint4*>(streams));
  return cuda_status(cudaGetLastError(), "expand_hc4_embeddings_kernel");
}

Status gather_embed_from_uva_bf16(const int32_t* d_token_id,
                                  const void* uva_embed_table_bf16,
                                  int32_t vocab_size,
                                  int32_t hidden_size,
                                  TensorView& out_embed_bf16,
                                  void* cuda_stream) {
  if (!d_token_id || out_embed_bf16.empty() || hidden_size <= 0) {
    return Status::error("ops::gather_embed_from_uva_bf16: invalid argument");
  }
  cudaStream_t stream = as_stream(cuda_stream);
  const int32_t work = ((hidden_size & 7) == 0) ? (hidden_size >> 3) : hidden_size;
  const int32_t blocks = std::max<int32_t>(1, (work + 255) / 256);
  gather_embed_from_uva_bf16_kernel<<<blocks, 256, 0, stream>>>(
      d_token_id,
      reinterpret_cast<const __nv_bfloat16*>(uva_embed_table_bf16),
      vocab_size,
      hidden_size,
      out_embed_bf16.as<__nv_bfloat16>());
  return cuda_status(cudaGetLastError(), "gather_embed_from_uva_bf16_kernel");
}

static __global__ void scatter_h39_kernel(const uint4* __restrict__ rows,
                                            const int32_t* __restrict__ slots,
                                            uint4* __restrict__ pool, int capacity) {
  const int b = blockIdx.y, slot = slots[b];
  if (slot < 0 || slot >= capacity) return;
  const int i = blockIdx.x * 256 + threadIdx.x;
  pool[slot * 1024 + i] = rows[b * 1024 + i];
}

Status scatter_h39_bf16(const TensorView& rows, const int32_t* slot_ids,
                         TensorView& pool, void* cuda_stream) {
  if (rows.empty() || rows.dtype != DType::BF16 || !rows.is_contiguous() || !slot_ids ||
      pool.empty() || pool.dtype != DType::BF16 || !pool.is_contiguous() ||
      tensor_last_dim(pool) != 8192 || tensor_last_dim(rows) != 8192 ||
      tensor_rows(rows) > tensor_rows(pool) || tensor_rows(pool) > 65535 ||
      ((reinterpret_cast<uintptr_t>(rows.data) | reinterpret_cast<uintptr_t>(pool.data)) & 15u)) {
    return Status::error("ops::scatter_h39_bf16: invalid slot pool or input rows");
  }
  scatter_h39_kernel<<<dim3(4, tensor_rows(rows)), 256, 0, as_stream(cuda_stream)>>>(
      rows.as<uint4>(), slot_ids, pool.as<uint4>(), static_cast<int>(tensor_rows(pool)));
  return cuda_status(cudaGetLastError(), "scatter_h39_kernel");
}

Status greedy_shard_bf16(const TensorView& logits, const TensorView& scratch,
                         GreedyShard* pinned_result, void* cuda_stream,
                         const int32_t* d_idx_to_tok) {
  if (logits.empty() || logits.dtype != DType::BF16 || tensor_rows(logits) < 1 ||
      tensor_rows(logits) > 65535 || !logits.is_contiguous() || scratch.empty() ||
      !scratch.is_contiguous() || scratch.nbytes() < tensor_rows(logits) * sizeof(GreedyShard) ||
      reinterpret_cast<uintptr_t>(scratch.data) % alignof(GreedyShard) || !pinned_result) {
    return Status::error("ops::greedy_shard_bf16: invalid input");
  }
  auto stream = as_stream(cuda_stream);
  auto* d = scratch.as<GreedyShard>();
  constexpr int G = GreedyShard::kBlocks;
  const int rows = static_cast<int>(tensor_rows(logits));
  sample_stage1_kernel<true><<<dim3(G, rows), 256, 0, stream>>>(
      logits.data, DType::BF16, static_cast<int>(tensor_last_dim(logits)), G, 0.f, 1, nullptr,
      nullptr, nullptr, d, d_idx_to_tok);
  auto st = cuda_status(cudaGetLastError(), "greedy shard reduction");
  if (!st) return st;
  return cuda_status(cudaMemcpyAsync(pinned_result, d, rows * sizeof(GreedyShard),
                                     cudaMemcpyDeviceToHost, stream), "greedy shard download");
}

Status sample_tokens(const TensorView& logits,
                     const SamplingParams& params,
                     TensorView& out_token_ids,
                     void* cuda_stream,
                     const int32_t* d_idx_to_tok) {
  if (logits.empty() || out_token_ids.empty()) {
    return Status::error("ops::sample_tokens: empty tensor");
  }
  const int32_t total_batch = static_cast<int32_t>(tensor_rows(logits));
  const int32_t vocab = static_cast<int32_t>(tensor_last_dim(logits));
  if (total_batch <= 0 || vocab <= 0) return Status::ok();

  cudaStream_t stream = as_stream(cuda_stream);
  const size_t elem_bytes = (logits.dtype == DType::FP32) ? 4ULL : 2ULL;
  const bool full_vocab = uses_full_vocab(params);
  const int32_t id_limit = (d_idx_to_tok != nullptr) ? 0x7fffffff : vocab;

  float* d_s1_val = nullptr;
  int32_t* d_s1_idx = nullptr;
  float* d_fmax = nullptr;
  float* d_fsum = nullptr;
  if (full_vocab) {
    AIT_CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_fmax), g_sample_full_max));
    AIT_CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_fsum), g_sample_full_sum));
  } else {
    AIT_CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_s1_val), g_sample_s1_val));
    AIT_CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_s1_idx), g_sample_s1_idx));
  }

  for (int32_t b0 = 0; b0 < total_batch; b0 += kTopkMaxTotalBlocks) {
    const int32_t cur_b = std::min<int32_t>(kTopkMaxTotalBlocks, total_batch - b0);
    const int32_t G = choose_sample_grid_g(cur_b, vocab);
    const void* row_ptr = static_cast<const uint8_t*>(logits.data) +
                          static_cast<size_t>(b0) * static_cast<size_t>(vocab) * elem_bytes;
    int32_t* out_ptr = out_token_ids.as<int32_t>() + b0;

    if (full_vocab) {
      const float inv_temp = 1.0f / params.temperature;
      sample_fullvocab_stage1_kernel<<<dim3(G, cur_b), 256, 0, stream>>>(
          row_ptr, logits.dtype, vocab, G, inv_temp, d_fmax, d_fsum);
      auto st = cuda_status(cudaGetLastError(), "sample_fullvocab_stage1_kernel");
      if (!st) return st;
      sample_fullvocab_stage2_kernel<<<cur_b, 256, 0, stream>>>(
          row_ptr, logits.dtype, vocab, G, inv_temp, params.seed, b0, d_fmax, d_fsum, out_ptr,
          d_idx_to_tok);
      st = cuda_status(cudaGetLastError(), "sample_fullvocab_stage2_kernel");
      if (!st) return st;
    } else {
      sample_stage1_kernel<<<dim3(G, cur_b), 256, 0, stream>>>(
          row_ptr, logits.dtype, vocab, G, params.temperature, params.top_k, nullptr,
          d_s1_val, d_s1_idx, nullptr, d_idx_to_tok);
      auto st = cuda_status(cudaGetLastError(), "sample_stage1_kernel");
      if (!st) return st;
      sample_stage2_kernel<<<cur_b, 256, 0, stream>>>(
          d_s1_val, d_s1_idx, vocab, G, params.temperature, params.top_p, params.top_k,
          params.seed, b0, nullptr, out_ptr, nullptr, nullptr, nullptr, id_limit);
      st = cuda_status(cudaGetLastError(), "sample_stage2_kernel");
      if (!st) return st;
    }
  }
  return Status::ok();
}

Status sample_token_device_ctrl(const TensorView& logits_1row,
                                const DeviceSamplingCtrl* d_ctrl,
                                int32_t* d_out_token_id,
                                int32_t* d_out_dist_ids,
                                float* d_out_dist_probs,
                                int32_t* d_out_dist_len,
                                void* cuda_stream,
                                const int32_t* d_idx_to_tok) {
  if (logits_1row.empty() || !d_ctrl || !d_out_token_id) {
    return Status::error("ops::sample_token_device_ctrl: empty argument");
  }
  const int32_t vocab = static_cast<int32_t>(tensor_last_dim(logits_1row));
  if (vocab <= 0) return Status::error("ops::sample_token_device_ctrl: empty vocab");
  const int32_t G = choose_sample_grid_g(1, vocab);
  const int32_t id_limit = (d_idx_to_tok != nullptr) ? 0x7fffffff : vocab;
  cudaStream_t stream = as_stream(cuda_stream);

  float* d_s1_val = nullptr;
  int32_t* d_s1_idx = nullptr;
  AIT_CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_s1_val), g_sample_s1_val));
  AIT_CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_s1_idx), g_sample_s1_idx));

  sample_stage1_kernel<<<dim3(G, 1), 256, 0, stream>>>(
      logits_1row.data, logits_1row.dtype, vocab, G, 0.0f, 0, d_ctrl, d_s1_val, d_s1_idx,
      nullptr, d_idx_to_tok);
  auto st = cuda_status(cudaGetLastError(), "sample_stage1_kernel(ctrl)");
  if (!st) return st;
  sample_stage2_kernel<<<1, 256, 0, stream>>>(
      d_s1_val, d_s1_idx, vocab, G, 0.0f, 1.0f, 0, 0ULL, 0, d_ctrl,
      d_out_token_id, d_out_dist_ids, d_out_dist_probs, d_out_dist_len, id_limit);
  return cuda_status(cudaGetLastError(), "sample_stage2_kernel(ctrl)");
}

Status apply_sampling_penalties(TensorView& logits,
                                const int32_t* d_seen_ids,
                                const int32_t* d_seen_counts,
                                int32_t num_unique,
                                float repetition_penalty,
                                float frequency_penalty,
                                float presence_penalty,
                                void* cuda_stream,
                                const int32_t* d_tok_to_idx,
                                int32_t tok_map_size) {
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
      repetition_penalty, frequency_penalty, presence_penalty, d_tok_to_idx, tok_map_size);
  return cuda_status(cudaGetLastError(), "apply_sampling_penalties_kernel");
}

Status apply_sampling_penalties_device_ctrl(TensorView& logits,
                                            const int32_t* d_seen_ids,
                                            const int32_t* d_seen_counts,
                                            const DevicePenaltyCtrl* d_ctrl,
                                            int32_t max_unique,
                                            void* cuda_stream,
                                            const int32_t* d_prior_drafts,
                                            int32_t num_prior_drafts,
                                            const int32_t* d_tok_to_idx,
                                            int32_t tok_map_size) {
  if (num_prior_drafts < 0 || num_prior_drafts >= kMaxMtpVerifyRows ||
      (num_prior_drafts > 0 && !d_prior_drafts)) {
    return Status::error("ops::apply_sampling_penalties_device_ctrl: invalid draft prefix");
  }
  if (logits.empty() || !d_seen_ids || !d_seen_counts || !d_ctrl || max_unique <= 0) {
    return Status::ok();
  }
  const int32_t batch = static_cast<int32_t>(tensor_rows(logits));
  const int32_t vocab = static_cast<int32_t>(tensor_last_dim(logits));
  const int32_t blocks_x = std::min<int32_t>(16, std::max<int32_t>(1, (max_unique + 255) / 256));
  dim3 grid(blocks_x + num_prior_drafts, batch);
  apply_sampling_penalties_device_ctrl_kernel<<<grid, 256, 0, as_stream(cuda_stream)>>>(
      logits.data, logits.dtype, vocab, d_seen_ids, d_seen_counts, d_ctrl,
      d_prior_drafts, num_prior_drafts, d_tok_to_idx, tok_map_size);
  return cuda_status(cudaGetLastError(), "apply_sampling_penalties_device_ctrl_kernel");
}

Status mtp_verify_tokens(const TensorView& target_logits,
                         const TensorView& draft_tokens,
                         const SamplingParams& params,
                         TensorView& accepted_tokens,
                         TensorView& num_accepted_out,
                         void* cuda_stream,
                         const int32_t* d_idx_to_tok) {
  if (target_logits.empty() || draft_tokens.empty() ||
      accepted_tokens.empty() || num_accepted_out.empty()) {
    return Status::error("ops::mtp_verify_tokens: empty tensor");
  }
  const int32_t K = static_cast<int32_t>(draft_tokens.numel());
  const int32_t rows = static_cast<int32_t>(tensor_rows(target_logits));
  if (rows < K + 1 || accepted_tokens.numel() < K + 1) {
    return Status::error("ops::mtp_verify_tokens: need K+1 target rows and output tokens");
  }
  // A caller may pass a larger workspace. Only K+1 rows belong to this slot.
  auto st = sample_tokens(target_logits.slice_dim0(0, K + 1), params, accepted_tokens, cuda_stream,
                          d_idx_to_tok);
  if (!st) return st;
  mtp_accept_compare_kernel<<<1, 1, 0, as_stream(cuda_stream)>>>(
      accepted_tokens.as<int32_t>(),
      draft_tokens.as<int32_t>(),
      K,
      num_accepted_out.as<int32_t>());
  return cuda_status(cudaGetLastError(), "mtp_accept_compare_kernel");
}

Status mtp_verify_tokens_rejection(const TensorView& target_logits,
                                   const TensorView& draft_tokens,
                                   const int32_t* d_draft_dist_ids,
                                   const float* d_draft_dist_probs,
                                   const int32_t* d_draft_dist_lens,
                                   const SamplingParams& params,
                                   TensorView& accepted_tokens,
                                   TensorView& num_accepted_out,
                                   void* cuda_stream,
                                   const int32_t* d_idx_to_tok) {
  if (target_logits.empty() || draft_tokens.empty() ||
      accepted_tokens.empty() || num_accepted_out.empty()) {
    return Status::error("ops::mtp_verify_tokens_rejection: empty tensor");
  }
  const int32_t K = static_cast<int32_t>(draft_tokens.numel());
  const int32_t rows = static_cast<int32_t>(tensor_rows(target_logits));
  const int32_t vocab = static_cast<int32_t>(tensor_last_dim(target_logits));
  if (rows < K + 1 || K <= 0 || K + 1 > kMaxMtpVerifyRows || accepted_tokens.numel() < K + 1) {
    return Status::error("ops::mtp_verify_tokens_rejection: invalid K or target_logits rows");
  }

  // Sparse rejection can represent at most 128 target tokens. For full-vocabulary
  // requests, sample the target directly and keep rows up to the first mismatch.
  // This preserves the target distribution even with a truncated proposal.
  if (params.temperature <= 1e-6f || params.top_k == 1 || uses_full_vocab(params) ||
      !d_draft_dist_ids || !d_draft_dist_probs || !d_draft_dist_lens) {
    return mtp_verify_tokens(target_logits, draft_tokens, params, accepted_tokens,
                             num_accepted_out, cuda_stream, d_idx_to_tok);
  }

  cudaStream_t stream = as_stream(cuda_stream);
  float* d_s1_val = nullptr;
  int32_t* d_s1_idx = nullptr;
  int32_t* d_tgt_ids = nullptr;
  float* d_tgt_probs = nullptr;
  int32_t* d_tgt_lens = nullptr;
  AIT_CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_s1_val), g_sample_s1_val));
  AIT_CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_s1_idx), g_sample_s1_idx));
  AIT_CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_tgt_ids), g_verify_tgt_ids));
  AIT_CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_tgt_probs), g_verify_tgt_probs));
  AIT_CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_tgt_lens), g_verify_tgt_lens));

  const int32_t n_rows = K + 1;
  const int32_t G = choose_sample_grid_g(n_rows, vocab);
  const int32_t id_limit = (d_idx_to_tok != nullptr) ? 0x7fffffff : vocab;
  sample_stage1_kernel<<<dim3(G, n_rows), 256, 0, stream>>>(
      target_logits.data, target_logits.dtype, vocab, G,
      params.temperature, params.top_k, nullptr, d_s1_val, d_s1_idx, nullptr, d_idx_to_tok);
  auto st = cuda_status(cudaGetLastError(), "sample_stage1_kernel(mtp_verify)");
  if (!st) return st;

  sample_stage2_kernel<<<n_rows, 256, 0, stream>>>(
      d_s1_val, d_s1_idx, vocab, G, params.temperature, params.top_p, params.top_k,
      params.seed, 0, nullptr, nullptr, d_tgt_ids, d_tgt_probs, d_tgt_lens, id_limit);
  st = cuda_status(cudaGetLastError(), "sample_stage2_kernel(mtp_verify)");
  if (!st) return st;

  mtp_leviathan_reject_kernel<<<1, 128, 0, stream>>>(
      d_tgt_ids, d_tgt_probs, d_tgt_lens,
      draft_tokens.as<int32_t>(),
      d_draft_dist_ids, d_draft_dist_probs, d_draft_dist_lens,
      K, params.seed,
      accepted_tokens.as<int32_t>(),
      num_accepted_out.as<int32_t>());
  return cuda_status(cudaGetLastError(), "mtp_leviathan_reject_kernel");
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

  // PLE contributes to the recurrent state. Its two projections must
  // follow the same reduction order as the rest of batched decode.
  auto st = quant_linear_bf16(eng_view, key_proj, k_buf, false, rem_ws, rem_bytes,
                                cuda_stream, /*match_solo=*/true);
  if (!st) return st;
  st = quant_linear_bf16(eng_view, val_proj, v_buf, false, rem_ws, rem_bytes,
                                cuda_stream, /*match_solo=*/true);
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
