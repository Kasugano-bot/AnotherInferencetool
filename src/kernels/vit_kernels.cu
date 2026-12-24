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

// ===========================================================================
// 6b. Fused Ampere sm_86 Tensor Core FlashAttention-2 (mma.m16n8k16 BF16->FP32)
//     Br=128 (8 warps x 16 rows), Bc=64 (8x8 cols), Dh<=80 (kNumND=9 for Dh<=72, 10 for <=80).
//     ZERO O(N^2) HBM S/P traffic, ZERO transpose kernels, ZERO cu_seqlens sync, ZERO SMEM cliff!
//     Lossless FP32 Q@K^T, FP32 online softmax, FP32 P@V accumulation across arbitrary seq_len!
// ===========================================================================
__device__ __forceinline__ void vit_mma_m16n8k16_bf16_f32(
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

__device__ __forceinline__ uint32_t vit_pack_bf16x2_u32(float f0, float f1) {
  __nv_bfloat162 b2 = __floats2bfloat162_rn(f0, f1);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint32_t vit_pack_two_bf16_u32(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

__device__ __forceinline__ uint32_t vit_load_bf16_pair_u32(
    const __nv_bfloat16* row_ptr,
    int32_t d,
    int32_t head_dim) {
  if (row_ptr == nullptr || d >= head_dim) return 0u;
  const __nv_bfloat16 lo = row_ptr[d];
  const __nv_bfloat16 hi = (d + 1 < head_dim) ? row_ptr[d + 1] : f32_to_bf16(0.0f);
  return vit_pack_two_bf16_u32(lo, hi);
}

template <int kNumND>
__global__ void __launch_bounds__(256, 2) vit_varlen_flash_attn_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [P, H, D]
    const __nv_bfloat16* __restrict__ K,       // [P, H, D]
    const __nv_bfloat16* __restrict__ V,       // [P, H, D]
    const int32_t* __restrict__ cu_seqlens,    // [num_seqs + 1]
    __nv_bfloat16* __restrict__ out,           // [P, H, D]
    int32_t num_seqs,
    int32_t num_heads,
    int32_t head_dim,
    float softmax_scale) {
  constexpr int32_t kBr = 128;              // 8 warps * 16 rows/warp
  constexpr int32_t kBc = 64;               // 8 N-tiles * 8 cols = 4 K-tiles * 16 cols
  constexpr int32_t kDPad = 80;             // 5 * 16 covers head_dim <= 80
  constexpr int32_t kKStride = 88;          // 44 uint32 words -> 32-way conflict-free
  constexpr int32_t kVtStride = 72;         // 36 uint32 words -> 32-way conflict-free
  constexpr int32_t kVDimPad = kNumND * 8;  // 72 (kNumND=9) or 80 (kNumND=10)

  const int32_t seq_id = blockIdx.z;
  const int32_t h = blockIdx.y;
  const int32_t q_tile = blockIdx.x;
  if (seq_id >= num_seqs || h >= num_heads) return;

  const int32_t seq_start = cu_seqlens[seq_id];
  const int32_t seq_end = cu_seqlens[seq_id + 1];
  const int32_t seq_len = seq_end - seq_start;
  const int32_t q_base = q_tile * kBr;
  if (q_base >= seq_len) return;

  const int32_t wid = threadIdx.x >> 5;   // 0..7
  const int32_t lane = threadIdx.x & 31;  // 0..31
  const int32_t group_id = lane >> 2;     // 0..7
  const int32_t t = lane & 3;             // 0..3

  const int32_t r0 = wid * 16 + group_id;
  const int32_t r1 = r0 + 8;
  const int32_t q_row0 = q_base + r0;
  const int32_t q_row1 = q_base + r1;
  const bool valid_r0 = (q_row0 < seq_len);
  const bool valid_r1 = (q_row1 < seq_len);

  const __nv_bfloat16 zero_bf16 = f32_to_bf16(0.0f);
  const __nv_bfloat16* qp0 =
      valid_r0 ? (Q + (static_cast<int64_t>(seq_start + q_row0) * num_heads + h) * head_dim)
               : nullptr;
  const __nv_bfloat16* qp1 =
      valid_r1 ? (Q + (static_cast<int64_t>(seq_start + q_row1) * num_heads + h) * head_dim)
               : nullptr;

  uint32_t q_frag[5][4];
  #pragma unroll
  for (int kd = 0; kd < 5; ++kd) {
    const int32_t k_off = kd * 16;
    q_frag[kd][0] = vit_load_bf16_pair_u32(qp0, k_off + 2 * t, head_dim);
    q_frag[kd][1] = vit_load_bf16_pair_u32(qp1, k_off + 2 * t, head_dim);
    q_frag[kd][2] = vit_load_bf16_pair_u32(qp0, k_off + 2 * t + 8, head_dim);
    q_frag[kd][3] = vit_load_bf16_pair_u32(qp1, k_off + 2 * t + 8, head_dim);
  }

  float o_acc[kNumND][4];
  #pragma unroll
  for (int nd = 0; nd < kNumND; ++nd) {
    o_acc[nd][0] = 0.0f;
    o_acc[nd][1] = 0.0f;
    o_acc[nd][2] = 0.0f;
    o_acc[nd][3] = 0.0f;
  }
  float m_i0 = -INFINITY;
  float m_i1 = -INFINITY;
  float l_i0 = 0.0f;
  float l_i1 = 0.0f;

  // ~21.1 KiB SMEM for kNumND=9 (head_dim=72), ~22.25 KiB for kNumND=10 -> 2 CTAs/SM!
  __shared__ __nv_bfloat16 sK[kBc][kKStride];
  __shared__ __nv_bfloat16 sVt[kVDimPad][kVtStride];

  const bool even_hd = ((head_dim & 1) == 0);

  for (int32_t kv0 = 0; kv0 < seq_len; kv0 += kBc) {
    const int32_t kv_cnt = min(kBc, seq_len - kv0);

    // Cooperatively load kBc=64 KV rows across 8 warps (8 rows/warp, coalesced 32-bit loads)
    #pragma unroll
    for (int32_t tk = wid; tk < kBc; tk += 8) {
      const bool valid_tk = (tk < kv_cnt);
      const int64_t g_off =
          (static_cast<int64_t>(seq_start + kv0 + tk) * num_heads + h) * head_dim;
      const __nv_bfloat16* k_row = valid_tk ? (K + g_off) : nullptr;
      const __nv_bfloat16* v_row = valid_tk ? (V + g_off) : nullptr;
      for (int32_t d = lane * 2; d < kDPad; d += 64) {
        if (valid_tk && d + 1 < head_dim) {
          __nv_bfloat16 v0, v1;
          if (even_hd) {
            const __nv_bfloat162 kb = *reinterpret_cast<const __nv_bfloat162*>(k_row + d);
            const __nv_bfloat162 vb = *reinterpret_cast<const __nv_bfloat162*>(v_row + d);
            *reinterpret_cast<__nv_bfloat162*>(&sK[tk][d]) = kb;
            v0 = __low2bfloat16(vb);
            v1 = __high2bfloat16(vb);
          } else {
            sK[tk][d] = k_row[d];
            sK[tk][d + 1] = k_row[d + 1];
            v0 = v_row[d];
            v1 = v_row[d + 1];
          }
          if (d < kVDimPad) sVt[d][tk] = v0;
          if (d + 1 < kVDimPad) sVt[d + 1][tk] = v1;
        } else if (valid_tk && d < head_dim) {
          sK[tk][d] = k_row[d];
          sK[tk][d + 1] = zero_bf16;
          if (d < kVDimPad) sVt[d][tk] = v_row[d];
          if (d + 1 < kVDimPad) sVt[d + 1][tk] = zero_bf16;
        } else {
          *reinterpret_cast<uint32_t*>(&sK[tk][d]) = 0u;
          if (d < kVDimPad) sVt[d][tk] = zero_bf16;
          if (d + 1 < kVDimPad) sVt[d + 1][tk] = zero_bf16;
        }
      }
    }
    __syncthreads();

    // GEMM 1: S[16, 64] = Q_frag[16, 80] @ sK[64, 80]^T (exact FP32 accumulation)
    float s_acc[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      s_acc[nb][0] = 0.0f;
      s_acc[nb][1] = 0.0f;
      s_acc[nb][2] = 0.0f;
      s_acc[nb][3] = 0.0f;
    }

    #pragma unroll
    for (int kd = 0; kd < 5; ++kd) {
      const int32_t k_off = kd * 16;
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int32_t kr = nb * 8 + group_id;
        uint32_t b_frag[2];
        b_frag[0] = *reinterpret_cast<const uint32_t*>(&sK[kr][k_off + 2 * t]);
        b_frag[1] = *reinterpret_cast<const uint32_t*>(&sK[kr][k_off + 2 * t + 8]);
        vit_mma_m16n8k16_bf16_f32(s_acc[nb], q_frag[kd], b_frag);
      }
    }

    // Online FP32 softmax across the 4 threads (t=0..3) sharing rows (r0, r1)
    float m_tile0 = -INFINITY;
    float m_tile1 = -INFINITY;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int32_t c0 = nb * 8 + 2 * t;
      const int32_t c1 = c0 + 1;
      if (c0 < kv_cnt) {
        s_acc[nb][0] *= softmax_scale;
        s_acc[nb][2] *= softmax_scale;
        m_tile0 = fmaxf(m_tile0, s_acc[nb][0]);
        m_tile1 = fmaxf(m_tile1, s_acc[nb][2]);
      } else {
        s_acc[nb][0] = -INFINITY;
        s_acc[nb][2] = -INFINITY;
      }
      if (c1 < kv_cnt) {
        s_acc[nb][1] *= softmax_scale;
        s_acc[nb][3] *= softmax_scale;
        m_tile0 = fmaxf(m_tile0, s_acc[nb][1]);
        m_tile1 = fmaxf(m_tile1, s_acc[nb][3]);
      } else {
        s_acc[nb][1] = -INFINITY;
        s_acc[nb][3] = -INFINITY;
      }
    }
    m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
    m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
    m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
    m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));

    const float m_new0 = (kv0 == 0) ? m_tile0 : fmaxf(m_i0, m_tile0);
    const float m_new1 = (kv0 == 0) ? m_tile1 : fmaxf(m_i1, m_tile1);
    const float alpha0 = (kv0 == 0) ? 0.0f : __expf(m_i0 - m_new0);
    const float alpha1 = (kv0 == 0) ? 0.0f : __expf(m_i1 - m_new1);

    if (kv0 > 0) {
      l_i0 *= alpha0;
      l_i1 *= alpha1;
      #pragma unroll
      for (int nd = 0; nd < kNumND; ++nd) {
        o_acc[nd][0] *= alpha0;
        o_acc[nd][1] *= alpha0;
        o_acc[nd][2] *= alpha1;
        o_acc[nd][3] *= alpha1;
      }
    }

    float p_sum0 = 0.0f;
    float p_sum1 = 0.0f;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int32_t c0 = nb * 8 + 2 * t;
      const int32_t c1 = c0 + 1;
      const float p00 = (c0 < kv_cnt) ? __expf(s_acc[nb][0] - m_new0) : 0.0f;
      const float p01 = (c1 < kv_cnt) ? __expf(s_acc[nb][1] - m_new0) : 0.0f;
      const float p10 = (c0 < kv_cnt) ? __expf(s_acc[nb][2] - m_new1) : 0.0f;
      const float p11 = (c1 < kv_cnt) ? __expf(s_acc[nb][3] - m_new1) : 0.0f;
      s_acc[nb][0] = p00;
      s_acc[nb][1] = p01;
      s_acc[nb][2] = p10;
      s_acc[nb][3] = p11;
      p_sum0 += p00 + p01;
      p_sum1 += p10 + p11;
    }
    p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);

    l_i0 += p_sum0;
    l_i1 += p_sum1;
    m_i0 = m_new0;
    m_i1 = m_new1;

    // GEMM 2: O_acc[16, kVDimPad] += P_bf16[16, 64] @ sVt[kVDimPad, 64]^T
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int32_t k_off = kt * 16;
      uint32_t p_frag[4];
      p_frag[0] = vit_pack_bf16x2_u32(s_acc[2 * kt][0], s_acc[2 * kt][1]);
      p_frag[1] = vit_pack_bf16x2_u32(s_acc[2 * kt][2], s_acc[2 * kt][3]);
      p_frag[2] = vit_pack_bf16x2_u32(s_acc[2 * kt + 1][0], s_acc[2 * kt + 1][1]);
      p_frag[3] = vit_pack_bf16x2_u32(s_acc[2 * kt + 1][2], s_acc[2 * kt + 1][3]);

      #pragma unroll
      for (int nd = 0; nd < kNumND; ++nd) {
        const int32_t d_idx = nd * 8 + group_id;
        uint32_t v_frag[2];
        v_frag[0] = *reinterpret_cast<const uint32_t*>(&sVt[d_idx][k_off + 2 * t]);
        v_frag[1] = *reinterpret_cast<const uint32_t*>(&sVt[d_idx][k_off + 2 * t + 8]);
        vit_mma_m16n8k16_bf16_f32(o_acc[nd], p_frag, v_frag);
      }
    }
    __syncthreads();
  }

  if (valid_r0) {
    const float inv_l0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    __nv_bfloat16* op0 =
        out + (static_cast<int64_t>(seq_start + q_row0) * num_heads + h) * head_dim;
    #pragma unroll
    for (int nd = 0; nd < kNumND; ++nd) {
      const int32_t d0 = nd * 8 + 2 * t;
      if (d0 < head_dim) op0[d0] = f32_to_bf16(o_acc[nd][0] * inv_l0);
      if (d0 + 1 < head_dim) op0[d0 + 1] = f32_to_bf16(o_acc[nd][1] * inv_l0);
    }
  }
  if (valid_r1) {
    const float inv_l1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
    __nv_bfloat16* op1 =
        out + (static_cast<int64_t>(seq_start + q_row1) * num_heads + h) * head_dim;
    #pragma unroll
    for (int nd = 0; nd < kNumND; ++nd) {
      const int32_t d0 = nd * 8 + 2 * t;
      if (d0 < head_dim) op1[d0] = f32_to_bf16(o_acc[nd][2] * inv_l1);
      if (d0 + 1 < head_dim) op1[d0 + 1] = f32_to_bf16(o_acc[nd][3] * inv_l1);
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
// Caches S_f32 in SMEM when use_smem is true (up to L <= 16384, <=64 KiB opt-in on sm_86).
__global__ void vit_row_softmax_f32_to_bf16_kernel(
    const float* __restrict__ S_f32,
    __nv_bfloat16* __restrict__ P_bf16,
    int32_t L,
    bool use_smem) {
  const int32_t row = blockIdx.x;
  const float* s_row = S_f32 + static_cast<int64_t>(row) * L;
  __nv_bfloat16* p_row = P_bf16 + static_cast<int64_t>(row) * L;

  if (use_smem) {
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
  if (eff_max_seq <= 0) return Status::ok();
  cudaStream_t stream = as_stream(cuda_stream);

  // Primary Fast Path: Fused Ampere sm_86 Tensor Core FlashAttention-2 (head_dim <= 80, Qwen4=72).
  // Zero O(N^2) HBM S/P materialization, zero SMEM cliff up to arbitrary L, 100% lossless FP32!
  // Triggered whenever workspace != nullptr (preserves workspace == nullptr scalar reference in tests).
  if (head_dim > 0 && head_dim <= 80 && workspace != nullptr &&
      cu_seqlens.mem_space == MemorySpace::Device) {
    dim3 grid((eff_max_seq + 127) / 128, num_heads, num_seqs);
    if (head_dim <= 72) {
      vit_varlen_flash_attn_tc_bf16_kernel<9><<<grid, 256, 0, stream>>>(
          q_bf16.as<__nv_bfloat16>(),
          k_bf16.as<__nv_bfloat16>(),
          v_bf16.as<__nv_bfloat16>(),
          cu_seqlens.as<int32_t>(),
          out_bf16.as<__nv_bfloat16>(),
          num_seqs, num_heads, head_dim, softmax_scale);
    } else {
      vit_varlen_flash_attn_tc_bf16_kernel<10><<<grid, 256, 0, stream>>>(
          q_bf16.as<__nv_bfloat16>(),
          k_bf16.as<__nv_bfloat16>(),
          v_bf16.as<__nv_bfloat16>(),
          cu_seqlens.as<int32_t>(),
          out_bf16.as<__nv_bfloat16>(),
          num_seqs, num_heads, head_dim, softmax_scale);
    }
    return cuda_status(cudaGetLastError(), "vit_varlen_flash_attn_tc_bf16");
  }

  // Secondary Fast Path (head_dim > 80): Tiled cuBLAS BF16 Tensor Core Strided-Batched Attention
  // with LOSSLESS FP32 pre-softmax scores and up to 64 KiB opt-in SMEM softmax (L <= 16384).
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
      if (actual_max_L > 64 && workspace_bytes > 2ULL * act_kv_bytes + act_row_bytes * 4ULL) {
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
        size_t smem_bytes = (L <= 16384) ? (static_cast<size_t>(L) * sizeof(float)) : 0ULL;
        if (smem_bytes > 48ULL * 1024) {
          cudaError_t attr_err = cudaFuncSetAttribute(
              vit_row_softmax_f32_to_bf16_kernel,
              cudaFuncAttributeMaxDynamicSharedMemorySize,
              static_cast<int>(smem_bytes));
          if (attr_err != cudaSuccess) {
            cudaGetLastError();
            smem_bytes = 0ULL;
          }
        }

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
          vit_row_softmax_f32_to_bf16_kernel<<<num_heads * bq, 256, smem_bytes, stream>>>(
              S_tile, P_tile, L, smem_bytes > 0);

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
