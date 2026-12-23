#include "ait/kernels.h"
#include "cuda_helpers.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ait::kernels::vit {

using namespace ait::kernels::detail;

namespace {

// ===========================================================================
// 1. Helper: Decode spatial-merge-block patch index `p` -> (item_H, item_W, row, col)
//    Matches HF `get_vision_position_ids` & `get_vision_interpolation_indices_and_weights`!
// ===========================================================================
__device__ __forceinline__ void decode_patch_hw(
    int32_t patch_idx,
    const int32_t* __restrict__ grid_thw,  // [num_items, 3]
    int32_t num_items,
    int32_t merge,
    int32_t& out_H,
    int32_t& out_W,
    int32_t& out_row,
    int32_t& out_col) {
  int32_t acc = 0;
  int32_t H = 1, W = 1, within = 0;
  for (int32_t it = 0; it < num_items; ++it) {
    int32_t t = grid_thw[it * 3 + 0];
    int32_t h = grid_thw[it * 3 + 1];
    int32_t w = grid_thw[it * 3 + 2];
    int32_t cnt = t * h * w;
    if (patch_idx < acc + cnt) {
      H = h;
      W = w;
      within = (patch_idx - acc) % (h * w);
      break;
    }
    acc += cnt;
  }
  const int32_t blocks_w = W / merge;
  const int32_t in_col = within % merge;
  const int32_t in_row = (within / merge) % merge;
  const int32_t block_col = (within / (merge * merge)) % blocks_w;
  const int32_t block_row = within / (merge * merge * blocks_w);
  out_H = H;
  out_W = W;
  out_row = block_row * merge + in_row;
  out_col = block_col * merge + in_col;
}

// ===========================================================================
// 2. Bilinear align_corners=True pos_embed [48x48, 1152] Interpolation + Add
// ===========================================================================
__global__ void vit_add_pos_embed_bf16_kernel(
    __nv_bfloat16* __restrict__ patches,          // [P, D]
    const __nv_bfloat16* __restrict__ pos_embed,  // [side*side, D]
    const int32_t* __restrict__ grid_thw,         // [num_items, 3]
    int32_t num_items,
    int32_t side,
    int32_t merge,
    int32_t dim) {
  const int32_t p = blockIdx.x;
  int32_t H, W, row, col;
  decode_patch_hw(p, grid_thw, num_items, merge, H, W, row, col);

  const float yf = (H > 1) ? (static_cast<float>(row) * static_cast<float>(side - 1) / static_cast<float>(H - 1)) : 0.0f;
  const float xf = (W > 1) ? (static_cast<float>(col) * static_cast<float>(side - 1) / static_cast<float>(W - 1)) : 0.0f;
  const int32_t y0 = min(static_cast<int32_t>(floorf(yf)), side - 1);
  const int32_t x0 = min(static_cast<int32_t>(floorf(xf)), side - 1);
  const int32_t y1 = min(y0 + 1, side - 1);
  const int32_t x1 = min(x0 + 1, side - 1);
  const float wy1 = yf - static_cast<float>(y0);
  const float wx1 = xf - static_cast<float>(x0);
  const float wy0 = 1.0f - wy1;
  const float wx0 = 1.0f - wx1;

  const float w00 = wy0 * wx0;
  const float w01 = wy0 * wx1;
  const float w10 = wy1 * wx0;
  const float w11 = wy1 * wx1;

  const __nv_bfloat16* e00 = pos_embed + static_cast<int64_t>(y0 * side + x0) * dim;
  const __nv_bfloat16* e01 = pos_embed + static_cast<int64_t>(y0 * side + x1) * dim;
  const __nv_bfloat16* e10 = pos_embed + static_cast<int64_t>(y1 * side + x0) * dim;
  const __nv_bfloat16* e11 = pos_embed + static_cast<int64_t>(y1 * side + x1) * dim;
  __nv_bfloat16* dst = patches + static_cast<int64_t>(p) * dim;

  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    float pe = w00 * bf16_to_f32(e00[d]) + w01 * bf16_to_f32(e01[d]) +
               w10 * bf16_to_f32(e10[d]) + w11 * bf16_to_f32(e11[d]);
    float pe_bf16 = bf16_to_f32(f32_to_bf16(pe));
    dst[d] = f32_to_bf16(bf16_to_f32(dst[d]) + pe_bf16);
  }
}

// ===========================================================================
// 3. Standard LayerNorm (mean + variance, eps=1e-6, weight + bias)
// ===========================================================================
__global__ void vit_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    float eps,
    int32_t dim) {
  const int64_t row = blockIdx.x;
  const __nv_bfloat16* xr = x + row * dim;
  __nv_bfloat16* orow = out + row * dim;

  float sum = 0.0f;
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    sum += bf16_to_f32(xr[d]);
  }
  const float mean = block_reduce_sum<256>(sum) / static_cast<float>(dim);

  float var_sum = 0.0f;
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    float diff = bf16_to_f32(xr[d]) - mean;
    var_sum += diff * diff;
  }
  const float inv_std = rsqrtf(block_reduce_sum<256>(var_sum) / static_cast<float>(dim) + eps);

  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    float xn = (bf16_to_f32(xr[d]) - mean) * inv_std;
    float y = xn * bf16_to_f32(weight[d]) + (bias ? bf16_to_f32(bias[d]) : 0.0f);
    orow[d] = f32_to_bf16(y);
  }
}

// ===========================================================================
// 4. Activations: gelu_pytorch_tanh (ViT MLP) & exact nn.GELU (ViT PatchMerger)
// ===========================================================================
template <bool kUseTanh>
__global__ void vit_gelu_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  float v = bf16_to_f32(x[idx]);
  out[idx] = f32_to_bf16(kUseTanh ? gelu_tanh_f32(v) : gelu_exact_f32(v));
}

// ===========================================================================
// 5. Axial 2D Vision RoPE (head_dim=72, spatial_dim=36, theta=10000)
//    Exact match with `Qwen4MoeVisionRotaryEmbedding` + `apply_rotary_pos_emb_vision`!
// ===========================================================================
__global__ void vit_rotary_2d_onthefly_kernel(
    __nv_bfloat16* __restrict__ q,          // [P, H, D]
    __nv_bfloat16* __restrict__ k,          // [P, H, D]
    const int32_t* __restrict__ grid_thw,   // [num_items, 3]
    int32_t num_items,
    int32_t num_heads,
    int32_t head_dim,
    int32_t merge,
    double theta) {
  const int32_t p = blockIdx.x;
  const int32_t half_dim = head_dim >> 1;      // 36
  const int32_t quarter_dim = head_dim >> 2;   // 18

  __shared__ float s_cos[64];
  __shared__ float s_sin[64];

  int32_t H, W, row, col;
  decode_patch_hw(p, grid_thw, num_items, merge, H, W, row, col);

  if (threadIdx.x < half_dim) {
    const int32_t j = threadIdx.x;
    const bool is_w = (j >= quarter_dim);
    const int32_t freq_idx = is_w ? (j - quarter_dim) : j;
    const double coord = is_w ? static_cast<double>(col) : static_cast<double>(row);
    const double inv_freq = 1.0 / pow(theta, static_cast<double>(2 * freq_idx) / static_cast<double>(half_dim));
    float angle = static_cast<float>(coord * inv_freq);
    float c, s;
    __sincosf(angle, &s, &c);
    s_cos[j] = c;
    s_sin[j] = s;
  }
  __syncthreads();

  const int32_t work = num_heads * half_dim;
  for (int32_t idx = threadIdx.x; idx < work; idx += blockDim.x) {
    const int32_t h = idx / half_dim;
    const int32_t j = idx % half_dim;
    const int64_t off = (static_cast<int64_t>(p) * num_heads + h) * head_dim;
    const float c = s_cos[j];
    const float s = s_sin[j];

    float q1 = bf16_to_f32(q[off + j]);
    float q2 = bf16_to_f32(q[off + j + half_dim]);
    q[off + j] = f32_to_bf16(q1 * c - q2 * s);
    q[off + j + half_dim] = f32_to_bf16(q2 * c + q1 * s);

    if (k != nullptr) {
      float k1 = bf16_to_f32(k[off + j]);
      float k2 = bf16_to_f32(k[off + j + half_dim]);
      k[off + j] = f32_to_bf16(k1 * c - k2 * s);
      k[off + j + half_dim] = f32_to_bf16(k2 * c + k1 * s);
    }
  }
}

__global__ void vit_rotary_2d_table_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const void* __restrict__ cos_sin_table,  // [P, 2, D] BF16 or FP32
    DType table_dtype,
    int32_t num_heads,
    int32_t head_dim) {
  const int32_t p = blockIdx.x;
  const int32_t half_dim = head_dim >> 1;
  const int32_t work = num_heads * half_dim;

  for (int32_t idx = threadIdx.x; idx < work; idx += blockDim.x) {
    const int32_t h = idx / half_dim;
    const int32_t j = idx % half_dim;
    const int64_t t_base = static_cast<int64_t>(p) * 2 * head_dim;
    const float c = load_scale_f32(cos_sin_table, t_base + j, table_dtype);
    const float s = load_scale_f32(cos_sin_table, t_base + head_dim + j, table_dtype);

    const int64_t off = (static_cast<int64_t>(p) * num_heads + h) * head_dim;
    float q1 = bf16_to_f32(q[off + j]);
    float q2 = bf16_to_f32(q[off + j + half_dim]);
    q[off + j] = f32_to_bf16(q1 * c - q2 * s);
    q[off + j + half_dim] = f32_to_bf16(q2 * c + q1 * s);

    if (k != nullptr) {
      float k1 = bf16_to_f32(k[off + j]);
      float k2 = bf16_to_f32(k[off + j + half_dim]);
      k[off + j] = f32_to_bf16(k1 * c - k2 * s);
      k[off + j + half_dim] = f32_to_bf16(k2 * c + k1 * s);
    }
  }
}

// ===========================================================================
// 6. Variable-Length Non-Causal FlashAttention (cu_seqlens) for ViT (head_dim=72)
//    4 warps/CTA (4 query tokens sharing 32-token K/V tiles in SMEM!)
//    Zero O(N^2) HBM allocation, supports arbitrary packed multi-image/video lengths!
// ===========================================================================
__global__ void vit_varlen_flash_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [P, H, D]
    const __nv_bfloat16* __restrict__ K,       // [P, H, D]
    const __nv_bfloat16* __restrict__ V,       // [P, H, D]
    const int32_t* __restrict__ cu_seqlens,    // [num_seqs + 1]
    __nv_bfloat16* __restrict__ out,           // [P, H, D]
    int32_t num_seqs,
    int32_t num_heads,
    int32_t head_dim,
    float softmax_scale) {
  // Grid: (num_seqs, ceil(max_seqlen / 4), num_heads) — Wait: better, launch (ceil(P / 4), num_heads)
  // and map each block's sequence cleanly! Even better: launch (num_q_tiles_per_seq, num_heads, num_seqs)
  // using max_seqlen -> every block belongs to ONE exact sequence so all 4 warps share identical KV tiles!
  constexpr int32_t kWarps = 4;
  constexpr int32_t kTileKV = 32;
  constexpr int32_t kMaxD = 96;  // Covers head_dim = 72 cleanly (3 regs per thread across 32 lanes)

  const int32_t seq_id = blockIdx.z;
  const int32_t h = blockIdx.y;
  const int32_t q_tile = blockIdx.x;
  if (seq_id >= num_seqs || h >= num_heads) return;

  const int32_t seq_start = cu_seqlens[seq_id];
  const int32_t seq_end = cu_seqlens[seq_id + 1];
  const int32_t seq_len = seq_end - seq_start;
  const int32_t q_local_base = q_tile * kWarps;
  if (q_local_base >= seq_len) return;

  const int32_t wid = threadIdx.x >> 5;  // 0..3 -> 1 query per warp
  const int32_t lane = threadIdx.x & 31;
  const int32_t q_local = q_local_base + wid;
  const bool valid_q = (q_local < seq_len);
  const int32_t q_global = seq_start + q_local;

  // Each lane holds up to 3 elements of head_dim (72 <= 96): dims `lane, lane+32, lane+64`
  float q_reg[3] = {0.0f, 0.0f, 0.0f};
  float acc_reg[3] = {0.0f, 0.0f, 0.0f};
  if (valid_q) {
    const __nv_bfloat16* qp = Q + (static_cast<int64_t>(q_global) * num_heads + h) * head_dim;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
      int32_t d = lane + r * 32;
      if (d < head_dim) q_reg[r] = bf16_to_f32(qp[d]) * softmax_scale;
    }
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;

  // Shared K & V tiles: 2 * [32][72] floats = 18.4 KiB (fits cleanly in sm_86 SMEM!)
  __shared__ float sK[kTileKV][kMaxD];
  __shared__ float sV[kTileKV][kMaxD];

  for (int32_t kv0 = 0; kv0 < seq_len; kv0 += kTileKV) {
    const int32_t kv_cnt = min(kTileKV, seq_len - kv0);
    // 128 threads cooperatively load kv_cnt x head_dim elements into sK & sV
    const int32_t load_elems = kv_cnt * head_dim;
    for (int32_t idx = threadIdx.x; idx < load_elems; idx += blockDim.x) {
      const int32_t tk = idx / head_dim;
      const int32_t d = idx % head_dim;
      const int64_t off = (static_cast<int64_t>(seq_start + kv0 + tk) * num_heads + h) * head_dim + d;
      sK[tk][d] = bf16_to_f32(K[off]);
      sV[tk][d] = bf16_to_f32(V[off]);
    }
    __syncthreads();

    if (valid_q) {
      for (int32_t tk = 0; tk < kv_cnt; ++tk) {
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
          int32_t d = lane + r * 32;
          if (d < head_dim) dot += q_reg[r] * sK[tk][d];
        }
        dot = warp_reduce_sum(dot);
        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
        float p = __expf(dot - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
          int32_t d = lane + r * 32;
          if (d < head_dim) acc_reg[r] = acc_reg[r] * alpha + p * sV[tk][d];
        }
        m_i = m_new;
      }
    }
    __syncthreads();
  }

  if (valid_q) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __nv_bfloat16* op = out + (static_cast<int64_t>(q_global) * num_heads + h) * head_dim;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
      int32_t d = lane + r * 32;
      if (d < head_dim) op[d] = f32_to_bf16(acc_reg[r] * inv_l);
    }
  }
}

__global__ void vit_add_bias_kernel(
    __nv_bfloat16* __restrict__ C,
    const __nv_bfloat16* __restrict__ bias,
    int32_t M,
    int32_t N) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(M) * N;
  if (idx >= total) return;
  C[idx] = f32_to_bf16(bf16_to_f32(C[idx]) + bf16_to_f32(bias[idx % N]));
}

// Transpose [L, H, D] BF16 -> [H, L, D] BF16 for strided-batched Tensor Core ViT attention.
__global__ void vit_transpose_phd_to_hpd_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t L,
    int32_t H,
    int32_t D) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(L) * H * D;
  if (idx >= total) return;
  const int32_t d = static_cast<int32_t>(idx % D);
  const int64_t t = idx / D;
  const int32_t l = static_cast<int32_t>(t % L);
  const int32_t h = static_cast<int32_t>(t / L);
  dst[idx] = src[(static_cast<int64_t>(l) * H + h) * D + d];
}

// Transpose [H, bq, D] BF16 -> [bq, H, D] BF16 directly into output buffer.
__global__ void vit_transpose_hpd_to_phd_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t bq,
    int32_t H,
    int32_t D) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(bq) * H * D;
  if (idx >= total) return;
  const int32_t d = static_cast<int32_t>(idx % D);
  const int64_t t = idx / D;
  const int32_t h = static_cast<int32_t>(t % H);
  const int32_t q = static_cast<int32_t>(t / H);
  dst[idx] = src[(static_cast<int64_t>(h) * bq + q) * D + d];
}

// Exact FP32 row-wise softmax over S_f32 [num_rows, L] -> P_bf16 [num_rows, L] (1 CTA/row).
// Caches S_f32 in SMEM when L <= 11264 (<=45 KiB, covers 1080p L=8160!) -> 1 HBM read + 1 BF16 write!
__global__ void vit_row_softmax_f32_to_bf16_kernel(
    const float* __restrict__ S_f32,
    __nv_bfloat16* __restrict__ P_bf16,
    int32_t L) {
  const int32_t row = blockIdx.x;
  const float* s_row = S_f32 + static_cast<int64_t>(row) * L;
  __nv_bfloat16* p_row = P_bf16 + static_cast<int64_t>(row) * L;

  if (L <= 11264) {
    extern __shared__ float smem_s[];
    float lmax = -INFINITY;
    for (int32_t c = threadIdx.x; c < L; c += blockDim.x) {
      const float v = s_row[c];
      smem_s[c] = v;
      lmax = fmaxf(lmax, v);
    }
    const float rmax = block_reduce_max<256>(lmax);

    float lsum = 0.0f;
    for (int32_t c = threadIdx.x; c < L; c += blockDim.x) {
      const float e = __expf(smem_s[c] - rmax);
      smem_s[c] = e;
      lsum += e;
    }
    const float rsum = block_reduce_sum<256>(lsum);
    const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;

    for (int32_t c = threadIdx.x; c < L; c += blockDim.x) {
      p_row[c] = f32_to_bf16(smem_s[c] * inv_sum);
    }
    return;
  }

  float lmax = -INFINITY;
  for (int32_t c = threadIdx.x; c < L; c += blockDim.x) {
    lmax = fmaxf(lmax, s_row[c]);
  }
  const float rmax = block_reduce_max<256>(lmax);

  float lsum = 0.0f;
  for (int32_t c = threadIdx.x; c < L; c += blockDim.x) {
    lsum += __expf(s_row[c] - rmax);
  }
  const float rsum = block_reduce_sum<256>(lsum);
  const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;

  for (int32_t c = threadIdx.x; c < L; c += blockDim.x) {
    p_row[c] = f32_to_bf16(__expf(s_row[c] - rmax) * inv_sum);
  }
}

}  // namespace

// ===========================================================================
// Public API Implementations (namespace ait::kernels::vit)
// ===========================================================================

Status vit_linear_bf16(const TensorView& input,
                       const TensorView& weight,
                       const TensorView& bias,
                       TensorView& output,
                       bool use_fp16_acc,
                       void* cuda_stream) {
  if (input.empty() || weight.empty() || output.empty()) {
    return Status::error("vit::vit_linear_bf16: empty tensor");
  }
  const int32_t M = static_cast<int32_t>(tensor_rows(input));
  const int32_t K = static_cast<int32_t>(tensor_last_dim(input));
  const int32_t N = static_cast<int32_t>(weight.shape[0]);
  if (M == 0 || N == 0 || K == 0) return Status::ok();

  cublasHandle_t handle = get_cublas_handle(input.device_id);
  if (!handle) return Status::error("vit::vit_linear_bf16: failed to obtain cuBLAS handle");
  cudaStream_t stream = as_stream(cuda_stream);
  AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));

  const float alpha = 1.0f;
  const float beta = 0.0f;
  (void)use_fp16_acc;
  AIT_CUBLAS_CHECK(cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N,
      N, M, K,
      &alpha,
      weight.data, CUDA_R_16BF, K,
      input.data, CUDA_R_16BF, K,
      &beta,
      output.data, CUDA_R_16BF, N,
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP));

  if (!bias.empty()) {
    int64_t total = static_cast<int64_t>(M) * N;
    vit_add_bias_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        output.as<__nv_bfloat16>(), bias.as<__nv_bfloat16>(), M, N);
    return cuda_status(cudaGetLastError(), "vit_add_bias_kernel");
  }
  return Status::ok();
}

Status vit_patch_embed_bf16(const TensorView& patches_bf16,
                            const TensorView& weight_bf16,
                            const TensorView& bias_bf16,
                            TensorView& out_bf16,
                            void* cuda_stream) {
  if (patches_bf16.empty() || weight_bf16.empty() || out_bf16.empty()) {
    return Status::error("vit::vit_patch_embed_bf16: empty tensor");
  }
  // Conv3d(3 -> 1152, kernel=[2,16,16], stride=[2,16,16]) is equivalent to
  // [num_patches, 1536] @ [1152, 1536]^T + bias[1152]!
  const int64_t num_patches = tensor_rows(patches_bf16);
  const int64_t patch_dim = tensor_last_dim(patches_bf16);
  const int64_t embed_dim = weight_bf16.shape[0];
  TensorView p2d = TensorView::make_contiguous(
      patches_bf16.data, {num_patches, patch_dim}, DType::BF16,
      MemorySpace::Device, patches_bf16.device_id);
  TensorView w2d = TensorView::make_contiguous(
      weight_bf16.data, {embed_dim, patch_dim}, DType::BF16,
      MemorySpace::Device, weight_bf16.device_id);
  return vit_linear_bf16(p2d, w2d, bias_bf16, out_bf16, /*use_fp16_acc=*/false, cuda_stream);
}

Status vit_add_pos_embed_bf16(TensorView& patches_inout,
                              const TensorView& pos_embed_bf16,
                              const TensorView& grid_thw,
                              int32_t spatial_merge_size,
                              void* cuda_stream) {
  if (patches_inout.empty() || pos_embed_bf16.empty() || grid_thw.empty()) {
    return Status::error("vit::vit_add_pos_embed_bf16: empty tensor");
  }
  const int32_t num_patches = static_cast<int32_t>(tensor_rows(patches_inout));
  const int32_t dim = static_cast<int32_t>(tensor_last_dim(patches_inout));
  const int32_t num_pos = static_cast<int32_t>(pos_embed_bf16.shape[0]);
  const int32_t side = static_cast<int32_t>(std::lround(std::sqrt(static_cast<double>(num_pos))));
  const int32_t num_items = static_cast<int32_t>(grid_thw.numel() / 3);
  if (num_patches <= 0 || side * side != num_pos) {
    return Status::error("vit::vit_add_pos_embed_bf16: invalid pos_embed shape");
  }
  vit_add_pos_embed_bf16_kernel<<<num_patches, 256, 0, as_stream(cuda_stream)>>>(
      patches_inout.as<__nv_bfloat16>(),
      pos_embed_bf16.as<__nv_bfloat16>(),
      grid_thw.as<int32_t>(),
      num_items, side, std::max(1, spatial_merge_size), dim);
  return cuda_status(cudaGetLastError(), "vit_add_pos_embed_bf16");
}

Status vit_layernorm_bf16(const TensorView& x,
                          const TensorView& weight,
                          const TensorView& bias,
                          TensorView& out,
                          float eps,
                          void* cuda_stream) {
  if (x.empty() || weight.empty() || out.empty()) {
    return Status::error("vit::vit_layernorm_bf16: empty tensor");
  }
  const int64_t num_rows = tensor_rows(x);
  const int32_t dim = static_cast<int32_t>(tensor_last_dim(x));
  vit_layernorm_bf16_kernel<<<static_cast<int>(num_rows), 256, 0, as_stream(cuda_stream)>>>(
      x.as<__nv_bfloat16>(),
      weight.as<__nv_bfloat16>(),
      bias.empty() ? nullptr : bias.as<__nv_bfloat16>(),
      out.as<__nv_bfloat16>(),
      eps, dim);
  return cuda_status(cudaGetLastError(), "vit_layernorm_bf16");
}

Status vit_gelu_tanh_bf16(const TensorView& x, TensorView& out, void* cuda_stream) {
  if (x.empty() || out.empty()) {
    return Status::error("vit::vit_gelu_tanh_bf16: empty tensor");
  }
  const int64_t numel = x.numel();
  vit_gelu_bf16_kernel<true><<<static_cast<int>((numel + 255) / 256), 256, 0, as_stream(cuda_stream)>>>(
      x.as<__nv_bfloat16>(), out.as<__nv_bfloat16>(), numel);
  return cuda_status(cudaGetLastError(), "vit_gelu_tanh_bf16");
}

Status vit_rotary_2d_bf16(TensorView& q_inout,
                          TensorView& k_inout,
                          const TensorView& grid_thw,
                          const TensorView& cos_sin_table,
                          void* cuda_stream) {
  if (q_inout.empty()) return Status::error("vit::vit_rotary_2d_bf16: empty Q");
  const int32_t num_patches = static_cast<int32_t>(q_inout.shape[0]);
  const int32_t num_heads = static_cast<int32_t>(q_inout.shape[q_inout.ndim - 2]);
  const int32_t head_dim = static_cast<int32_t>(q_inout.shape[q_inout.ndim - 1]);
  cudaStream_t stream = as_stream(cuda_stream);

  if (!cos_sin_table.empty()) {
    vit_rotary_2d_table_kernel<<<num_patches, 256, 0, stream>>>(
        q_inout.as<__nv_bfloat16>(),
        k_inout.empty() ? nullptr : k_inout.as<__nv_bfloat16>(),
        cos_sin_table.data, cos_sin_table.dtype, num_heads, head_dim);
    return cuda_status(cudaGetLastError(), "vit_rotary_2d_table_kernel");
  }

  if (grid_thw.empty()) {
    return Status::error("vit::vit_rotary_2d_bf16: grid_thw required when cos_sin_table is empty");
  }
  const int32_t num_items = static_cast<int32_t>(grid_thw.numel() / 3);
  vit_rotary_2d_onthefly_kernel<<<num_patches, 256, 0, stream>>>(
      q_inout.as<__nv_bfloat16>(),
      k_inout.empty() ? nullptr : k_inout.as<__nv_bfloat16>(),
      grid_thw.as<int32_t>(), num_items, num_heads, head_dim,
      /*merge=*/2, /*theta=*/10000.0);
  return cuda_status(cudaGetLastError(), "vit_rotary_2d_onthefly_kernel");
}

Status vit_varlen_flash_attn_bf16(const TensorView& q_bf16,
                                  const TensorView& k_bf16,
                                  const TensorView& v_bf16,
                                  const TensorView& cu_seqlens,
                                  int32_t max_seqlen,
                                  TensorView& out_bf16,
                                  float softmax_scale,
                                  bool use_fp16_acc,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  void* cuda_stream) {
  (void)use_fp16_acc;
  if (q_bf16.empty() || k_bf16.empty() || v_bf16.empty() || cu_seqlens.empty() || out_bf16.empty()) {
    return Status::error("vit::vit_varlen_flash_attn_bf16: empty tensor");
  }
  const int32_t num_seqs = static_cast<int32_t>(cu_seqlens.numel()) - 1;
  if (num_seqs <= 0) return Status::ok();
  const int32_t total_patches = static_cast<int32_t>(q_bf16.shape[0]);
  const int32_t num_heads = static_cast<int32_t>(q_bf16.shape[q_bf16.ndim - 2]);
  const int32_t head_dim = static_cast<int32_t>(q_bf16.shape[q_bf16.ndim - 1]);
  const int32_t eff_max_seq = (max_seqlen > 0) ? max_seqlen : total_patches;
  cudaStream_t stream = as_stream(cuda_stream);

  // Fast Path: Tiled cuBLAS BF16 Tensor Core Strided-Batched Attention (CUBLAS_COMPUTE_32F)
  // with LOSSLESS FP32 pre-softmax scores (S_f32 -> SMEM FP32 softmax -> P_bf16 -> GEMM 2)!
  // Keeps exact FlashAttention-2 pre-softmax logit precision (critical for sharp OCR ViT heads!).
  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  if (eff_max_seq > 64 && workspace != nullptr && workspace_bytes >= 2ULL * 1024 * 1024) {
    cublasHandle_t handle = get_cublas_handle(q_bf16.device_id);
    const size_t max_kv_bytes = align256(static_cast<size_t>(num_heads) *
                                         static_cast<size_t>(eff_max_seq) *
                                         static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
    const size_t per_q_row_bytes =
        static_cast<size_t>(num_heads) *
            (static_cast<size_t>(eff_max_seq) * (sizeof(float) + sizeof(__nv_bfloat16)) +
             2ULL * static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16)) +
        1024ULL;
    if (handle != nullptr && workspace_bytes > 2ULL * max_kv_bytes + per_q_row_bytes * 16ULL) {
      AIT_CUBLAS_CHECK(cublasSetStream(handle, stream));

      std::vector<int32_t> h_cu(static_cast<size_t>(num_seqs) + 1, 0);
      if (num_seqs == 1) {
        h_cu[0] = 0;
        h_cu[1] = total_patches;
      } else if (cu_seqlens.mem_space == MemorySpace::Host ||
                 cu_seqlens.mem_space == MemorySpace::PinnedHost) {
        std::memcpy(h_cu.data(), cu_seqlens.data, h_cu.size() * sizeof(int32_t));
      } else {
        cudaError_t cerr = cudaMemcpyAsync(h_cu.data(), cu_seqlens.data,
                                           h_cu.size() * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream);
        if (cerr != cudaSuccess) return cuda_status(cerr, "vit_attn cu_seqlens D2H");
        cerr = cudaStreamSynchronize(stream);
        if (cerr != cudaSuccess) return cuda_status(cerr, "vit_attn cu_seqlens sync");
      }

      int32_t actual_max_L = 0;
      for (int32_t s = 0; s < num_seqs; ++s) {
        actual_max_L = std::max<int32_t>(actual_max_L, h_cu[static_cast<size_t>(s + 1)] -
                                                           h_cu[static_cast<size_t>(s)]);
      }
      const size_t act_kv_bytes = align256(static_cast<size_t>(num_heads) *
                                           static_cast<size_t>(actual_max_L) *
                                           static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
      const size_t act_row_bytes =
          static_cast<size_t>(num_heads) *
              (static_cast<size_t>(actual_max_L) * (sizeof(float) + sizeof(__nv_bfloat16)) +
               2ULL * static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16)) +
          1024ULL;
      if (actual_max_L > 64 && workspace_bytes > 2ULL * act_kv_bytes + act_row_bytes * 16ULL) {
      const __nv_bfloat16* Q_base = q_bf16.as<__nv_bfloat16>();
      const __nv_bfloat16* K_base = k_bf16.as<__nv_bfloat16>();
      const __nv_bfloat16* V_base = v_bf16.as<__nv_bfloat16>();
      __nv_bfloat16* O_base = out_bf16.as<__nv_bfloat16>();
      uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
      const float alpha_scale = softmax_scale;
      const float alpha_one = 1.0f;
      const float beta_zero = 0.0f;

      for (int32_t s = 0; s < num_seqs; ++s) {
        const int32_t s_start = h_cu[static_cast<size_t>(s)];
        const int32_t s_end = h_cu[static_cast<size_t>(s + 1)];
        const int32_t L = s_end - s_start;
        if (L <= 0) continue;

        const size_t kv_bytes = align256(static_cast<size_t>(num_heads) * static_cast<size_t>(L) *
                                         static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
        const size_t rem_ws = (workspace_bytes > 2ULL * kv_bytes) ? (workspace_bytes - 2ULL * kv_bytes) : 0ULL;
        const size_t row_bytes =
            static_cast<size_t>(num_heads) *
                (static_cast<size_t>(L) * (sizeof(float) + sizeof(__nv_bfloat16)) +
                 2ULL * static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16)) +
            1024ULL;
        int32_t max_bq = static_cast<int32_t>(rem_ws / std::max<size_t>(1, row_bytes));
        max_bq = std::min<int32_t>(L, std::clamp<int32_t>(max_bq, 1, 256));

        __nv_bfloat16* K_t = reinterpret_cast<__nv_bfloat16*>(ws);
        __nv_bfloat16* V_t = reinterpret_cast<__nv_bfloat16*>(ws + kv_bytes);
        uint8_t* tile_ws = ws + 2ULL * kv_bytes;

        const int64_t kv_elems = static_cast<int64_t>(L) * num_heads * head_dim;
        const int kv_blocks = static_cast<int>((kv_elems + 255) / 256);
        const int64_t seq_off = static_cast<int64_t>(s_start) * num_heads * head_dim;
        vit_transpose_phd_to_hpd_kernel<<<kv_blocks, 256, 0, stream>>>(
            K_base + seq_off, K_t, L, num_heads, head_dim);
        vit_transpose_phd_to_hpd_kernel<<<kv_blocks, 256, 0, stream>>>(
            V_base + seq_off, V_t, L, num_heads, head_dim);

        const int64_t stride_kv = static_cast<int64_t>(L) * head_dim;
        const size_t smem_bytes = (L <= 11264) ? (static_cast<size_t>(L) * sizeof(float)) : 0ULL;

        for (int32_t q0 = 0; q0 < L; q0 += max_bq) {
          const int32_t bq = std::min<int32_t>(max_bq, L - q0);
          const size_t qo_bytes = align256(static_cast<size_t>(num_heads) * static_cast<size_t>(bq) *
                                           static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
          const size_t s_bytes = align256(static_cast<size_t>(num_heads) * static_cast<size_t>(bq) *
                                          static_cast<size_t>(L) * sizeof(float));
          __nv_bfloat16* Q_tile = reinterpret_cast<__nv_bfloat16*>(tile_ws);
          __nv_bfloat16* O_tile = reinterpret_cast<__nv_bfloat16*>(tile_ws + qo_bytes);
          float* S_tile = reinterpret_cast<float*>(tile_ws + 2ULL * qo_bytes);
          __nv_bfloat16* P_tile = reinterpret_cast<__nv_bfloat16*>(tile_ws + 2ULL * qo_bytes + s_bytes);

          const int64_t q_elems = static_cast<int64_t>(bq) * num_heads * head_dim;
          const int q_blocks = static_cast<int>((q_elems + 255) / 256);
          const int64_t q_off = static_cast<int64_t>(s_start + q0) * num_heads * head_dim;
          vit_transpose_phd_to_hpd_kernel<<<q_blocks, 256, 0, stream>>>(
              Q_base + q_off, Q_tile, bq, num_heads, head_dim);

          const int64_t stride_qo = static_cast<int64_t>(bq) * head_dim;
          const int64_t stride_sp = static_cast<int64_t>(bq) * L;

          // GEMM 1: S_tile[h, bq, L] = softmax_scale * Q_tile[h, bq, D] @ K_t[h, L, D]^T (EXACT FP32!)
          AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
              handle, CUBLAS_OP_T, CUBLAS_OP_N,
              L, bq, head_dim,
              &alpha_scale,
              K_t, CUDA_R_16BF, head_dim, stride_kv,
              Q_tile, CUDA_R_16BF, head_dim, stride_qo,
              &beta_zero,
              S_tile, CUDA_R_32F, L, stride_sp,
              num_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

          // Lossless SMEM-cached FP32 row softmax -> BF16 P_tile[H * bq, L] (ZERO S_tile write-back!)
          vit_row_softmax_f32_to_bf16_kernel<<<num_heads * bq, 256, smem_bytes, stream>>>(S_tile, P_tile, L);

          // GEMM 2: O_tile[h, bq, D] = P_tile[h, bq, L] @ V_t[h, L, D] (BF16 out, FP32 acc!)
          AIT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
              handle, CUBLAS_OP_N, CUBLAS_OP_N,
              head_dim, bq, L,
              &alpha_one,
              V_t, CUDA_R_16BF, head_dim, stride_kv,
              P_tile, CUDA_R_16BF, L, stride_sp,
              &beta_zero,
              O_tile, CUDA_R_16BF, head_dim, stride_qo,
              num_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

          vit_transpose_hpd_to_phd_kernel<<<q_blocks, 256, 0, stream>>>(
              O_tile, O_base + q_off, bq, num_heads, head_dim);
        }
      }
      return cuda_status(cudaGetLastError(), "vit_varlen_flash_attn_bf16_cublas");
      }
    }
  }

  // Fallback / Small-L (<= 64 or no workspace): zero-workspace scalar FlashAttention
  if (head_dim > 96) {
    return Status::error("vit::vit_varlen_flash_attn_bf16: head_dim > 96 unsupported");
  }
  dim3 grid((eff_max_seq + 3) / 4, num_heads, num_seqs);
  vit_varlen_flash_attn_bf16_kernel<<<grid, 128, 0, stream>>>(
      q_bf16.as<__nv_bfloat16>(),
      k_bf16.as<__nv_bfloat16>(),
      v_bf16.as<__nv_bfloat16>(),
      cu_seqlens.as<int32_t>(),
      out_bf16.as<__nv_bfloat16>(),
      num_seqs, num_heads, head_dim, softmax_scale);
  return cuda_status(cudaGetLastError(), "vit_varlen_flash_attn_bf16");
}

Status vit_spatial_merger_bf16(const TensorView& patches_bf16,
                               const TensorView& norm_weight,
                               const TensorView& norm_bias,
                               const TensorView& fc1_weight,
                               const TensorView& fc1_bias,
                               const TensorView& fc2_weight,
                               const TensorView& fc2_bias,
                               int32_t spatial_merge_size,
                               TensorView& out_llm_tokens_bf16,
                               void* workspace,
                               size_t workspace_bytes,
                               void* cuda_stream) {
  if (patches_bf16.empty() || norm_weight.empty() || fc1_weight.empty() ||
      fc2_weight.empty() || out_llm_tokens_bf16.empty()) {
    return Status::error("vit::vit_spatial_merger_bf16: empty tensor");
  }
  const int32_t num_patches = static_cast<int32_t>(tensor_rows(patches_bf16));
  const int32_t vit_dim = static_cast<int32_t>(tensor_last_dim(patches_bf16));  // 1152
  const int32_t merge_unit = spatial_merge_size * spatial_merge_size;           // 4
  if (num_patches % merge_unit != 0) {
    return Status::error("vit::vit_spatial_merger_bf16: num_patches not divisible by merge^2");
  }
  const int32_t num_merged = num_patches / merge_unit;
  const int32_t merged_dim = vit_dim * merge_unit;  // 4608

  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const size_t buf_bytes = align256(static_cast<size_t>(num_patches) * vit_dim * sizeof(__nv_bfloat16));
  if (workspace == nullptr || workspace_bytes < 2 * buf_bytes) {
    return Status::error("vit::vit_spatial_merger_bf16: insufficient workspace");
  }

  uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
  TensorView normed = TensorView::make_contiguous(
      ws, {num_patches, vit_dim}, DType::BF16, MemorySpace::Device, patches_bf16.device_id);
  TensorView fc1_out = TensorView::make_contiguous(
      ws + buf_bytes, {num_merged, merged_dim}, DType::BF16, MemorySpace::Device, patches_bf16.device_id);

  // 1. Pre-shuffle LayerNorm(1152, eps=1e-6) + bias (matching use_postshuffle_norm=False!)
  auto st = vit_layernorm_bf16(patches_bf16, norm_weight, norm_bias, normed, 1e-6f, cuda_stream);
  if (!st) return st;

  // 2. Reshape to [N/4, 4608] -> fc1[4608, 4608] + bias
  TensorView merged_in = TensorView::make_contiguous(
      normed.data, {num_merged, merged_dim}, DType::BF16, MemorySpace::Device, patches_bf16.device_id);
  st = vit_linear_bf16(merged_in, fc1_weight, fc1_bias, fc1_out, false, cuda_stream);
  if (!st) return st;

  // 3. Exact nn.GELU() (erff, matching Qwen4MoeVisionPatchMerger line 1797!)
  const int64_t numel = fc1_out.numel();
  vit_gelu_bf16_kernel<false><<<static_cast<int>((numel + 255) / 256), 256, 0, as_stream(cuda_stream)>>>(
      fc1_out.as<__nv_bfloat16>(), fc1_out.as<__nv_bfloat16>(), numel);
  st = cuda_status(cudaGetLastError(), "vit_gelu_exact_kernel");
  if (!st) return st;

  // 4. fc2[2048, 4608] + bias -> [N/4, 2048]
  return vit_linear_bf16(fc1_out, fc2_weight, fc2_bias, out_llm_tokens_bf16, false, cuda_stream);
}

}  // namespace ait::kernels::vit
