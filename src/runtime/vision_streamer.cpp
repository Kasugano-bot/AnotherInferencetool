#include "ait/runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ait::runtime {

namespace {

inline uint16_t float_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t bias = 0x00007FFFU + ((u >> 16) & 1U);
  return static_cast<uint16_t>((u + bias) >> 16);
}

inline float bf16_to_float(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

struct VitBlockHostRef {
  const PackTensorEntry* norm1_w = nullptr;
  const PackTensorEntry* norm1_b = nullptr;
  const PackTensorEntry* norm2_w = nullptr;
  const PackTensorEntry* norm2_b = nullptr;
  const PackTensorEntry* qkv_w = nullptr;
  const PackTensorEntry* qkv_b = nullptr;
  const PackTensorEntry* proj_w = nullptr;
  const PackTensorEntry* proj_b = nullptr;
  const PackTensorEntry* fc1_w = nullptr;
  const PackTensorEntry* fc1_b = nullptr;
  const PackTensorEntry* fc2_w = nullptr;
  const PackTensorEntry* fc2_b = nullptr;

  size_t total_bytes() const {
    auto nb = [](const PackTensorEntry* e) -> size_t { return e ? e->nbytes : 0; };
    return nb(norm1_w) + nb(norm1_b) + nb(norm2_w) + nb(norm2_b) + nb(qkv_w) + nb(qkv_b) +
           nb(proj_w) + nb(proj_b) + nb(fc1_w) + nb(fc1_b) + nb(fc2_w) + nb(fc2_b);
  }
};

// Bilinear align_corners=True interpolation of 48x48 learned pos_embed to each grid (H_g, W_g)
// in spatial-merge order (matching Qwen4MoeVisionModel.fast_pos_embed_interpolate).
void interpolate_pos_embed_host(const uint16_t* pos_embed_table,
                                int32_t num_grid_per_side,
                                int32_t hidden_size,
                                int32_t spatial_merge_size,
                                const std::vector<int32_t>& grid_thw,
                                std::vector<uint16_t>& out_pos_bf16) {
  const int32_t num_items = static_cast<int32_t>(grid_thw.size() / 3);
  int32_t total_patches = 0;
  for (int32_t i = 0; i < num_items; ++i) {
    total_patches += grid_thw[static_cast<size_t>(i * 3)] *
                     grid_thw[static_cast<size_t>(i * 3 + 1)] *
                     grid_thw[static_cast<size_t>(i * 3 + 2)];
  }
  out_pos_bf16.assign(static_cast<size_t>(total_patches) * static_cast<size_t>(hidden_size), 0);
  if (!pos_embed_table || num_grid_per_side <= 0) return;

  size_t patch_cursor = 0;
  for (int32_t item = 0; item < num_items; ++item) {
    const int32_t gt = grid_thw[static_cast<size_t>(item * 3)];
    const int32_t gh = grid_thw[static_cast<size_t>(item * 3 + 1)];
    const int32_t gw = grid_thw[static_cast<size_t>(item * 3 + 2)];
    const int32_t ms = std::max<int32_t>(1, spatial_merge_size);
    const int32_t mh = gh / ms;
    const int32_t mw = gw / ms;

    std::vector<uint16_t> single_frame(
        static_cast<size_t>(gh * gw) * static_cast<size_t>(hidden_size), 0);

    size_t idx = 0;
    for (int32_t bh = 0; bh < mh; ++bh) {
      for (int32_t bw = 0; bw < mw; ++bw) {
        for (int32_t sh = 0; sh < ms; ++sh) {
          for (int32_t sw = 0; sw < ms; ++sw) {
            const int32_t h = bh * ms + sh;
            const int32_t w = bw * ms + sw;
            const float fy =
                (gh > 1) ? (static_cast<float>(h) * static_cast<float>(num_grid_per_side - 1) /
                            static_cast<float>(gh - 1))
                         : 0.0f;
            const float fx =
                (gw > 1) ? (static_cast<float>(w) * static_cast<float>(num_grid_per_side - 1) /
                            static_cast<float>(gw - 1))
                         : 0.0f;
            const int32_t y0 = std::clamp(static_cast<int32_t>(std::floor(fy)), 0, num_grid_per_side - 1);
            const int32_t y1 = std::min(y0 + 1, num_grid_per_side - 1);
            const int32_t x0 = std::clamp(static_cast<int32_t>(std::floor(fx)), 0, num_grid_per_side - 1);
            const int32_t x1 = std::min(x0 + 1, num_grid_per_side - 1);
            const float wy = fy - static_cast<float>(y0);
            const float wx = fx - static_cast<float>(x0);
            const float w00 = (1.0f - wy) * (1.0f - wx);
            const float w01 = (1.0f - wy) * wx;
            const float w10 = wy * (1.0f - wx);
            const float w11 = wy * wx;

            const uint16_t* r00 =
                pos_embed_table + static_cast<size_t>(y0 * num_grid_per_side + x0) * hidden_size;
            const uint16_t* r01 =
                pos_embed_table + static_cast<size_t>(y0 * num_grid_per_side + x1) * hidden_size;
            const uint16_t* r10 =
                pos_embed_table + static_cast<size_t>(y1 * num_grid_per_side + x0) * hidden_size;
            const uint16_t* r11 =
                pos_embed_table + static_cast<size_t>(y1 * num_grid_per_side + x1) * hidden_size;

            uint16_t* dst = single_frame.data() + idx * static_cast<size_t>(hidden_size);
            for (int32_t d = 0; d < hidden_size; ++d) {
              const float v = w00 * bf16_to_float(r00[d]) + w01 * bf16_to_float(r01[d]) +
                              w10 * bf16_to_float(r10[d]) + w11 * bf16_to_float(r11[d]);
              dst[d] = float_to_bf16(v);
            }
            ++idx;
          }
        }
      }
    }

    for (int32_t t = 0; t < gt; ++t) {
      std::memcpy(out_pos_bf16.data() + patch_cursor * static_cast<size_t>(hidden_size),
                  single_frame.data(), single_frame.size() * sizeof(uint16_t));
      patch_cursor += static_cast<size_t>(gh * gw);
    }
  }
}

// Compute axial 2D RoPE cos/sin table [total_patches, 2, head_dim] BF16 on host
// matching Qwen4MoeVisionRotaryEmbedding (head_dim=72, spatial_dim=36, theta=10000).
void build_vit_2d_rope_table(const std::vector<int32_t>& grid_thw,
                             int32_t head_dim,
                             int32_t spatial_merge_size,
                             std::vector<uint16_t>& out_cos_sin_bf16) {
  const int32_t spatial_dim = head_dim / 2;   // 36
  const int32_t freq_dim = spatial_dim / 2;   // 18
  std::vector<float> inv_freq(static_cast<size_t>(freq_dim));
  for (int32_t i = 0; i < freq_dim; ++i) {
    inv_freq[static_cast<size_t>(i)] =
        1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(spatial_dim));
  }

  const int32_t num_items = static_cast<int32_t>(grid_thw.size() / 3);
  int32_t total_patches = 0;
  for (int32_t i = 0; i < num_items; ++i) {
    total_patches += grid_thw[static_cast<size_t>(i * 3)] *
                     grid_thw[static_cast<size_t>(i * 3 + 1)] *
                     grid_thw[static_cast<size_t>(i * 3 + 2)];
  }
  out_cos_sin_bf16.resize(static_cast<size_t>(total_patches) * 2ULL * static_cast<size_t>(head_dim));

  size_t patch_cursor = 0;
  for (int32_t item = 0; item < num_items; ++item) {
    const int32_t gt = grid_thw[static_cast<size_t>(item * 3)];
    const int32_t gh = grid_thw[static_cast<size_t>(item * 3 + 1)];
    const int32_t gw = grid_thw[static_cast<size_t>(item * 3 + 2)];
    const int32_t ms = std::max<int32_t>(1, spatial_merge_size);
    const int32_t mh = gh / ms;
    const int32_t mw = gw / ms;

    for (int32_t t = 0; t < gt; ++t) {
      for (int32_t bh = 0; bh < mh; ++bh) {
        for (int32_t bw = 0; bw < mw; ++bw) {
          for (int32_t sh = 0; sh < ms; ++sh) {
            for (int32_t sw = 0; sw < ms; ++sw) {
              const float h = static_cast<float>(bh * ms + sh);
              const float w = static_cast<float>(bw * ms + sw);
              uint16_t* cos_dst =
                  out_cos_sin_bf16.data() + patch_cursor * 2ULL * static_cast<size_t>(head_dim);
              uint16_t* sin_dst = cos_dst + head_dim;
              // Layout: [h_freqs(18), w_freqs(18), h_freqs(18), w_freqs(18)] = 72
              for (int32_t f = 0; f < freq_dim; ++f) {
                const float ah = h * inv_freq[static_cast<size_t>(f)];
                const float aw = w * inv_freq[static_cast<size_t>(f)];
                const uint16_t ch = float_to_bf16(std::cos(ah));
                const uint16_t sh_v = float_to_bf16(std::sin(ah));
                const uint16_t cw = float_to_bf16(std::cos(aw));
                const uint16_t sw_v = float_to_bf16(std::sin(aw));
                cos_dst[f] = ch;
                cos_dst[freq_dim + f] = cw;
                cos_dst[spatial_dim + f] = ch;
                cos_dst[spatial_dim + freq_dim + f] = cw;
                sin_dst[f] = sh_v;
                sin_dst[freq_dim + f] = sw_v;
                sin_dst[spatial_dim + f] = sh_v;
                sin_dst[spatial_dim + freq_dim + f] = sw_v;
              }
              ++patch_cursor;
            }
          }
        }
      }
    }
  }
}

}  // namespace

struct VisionStreamer::Impl {
  ModelConfig model_cfg;
  PinnedHostPool* pinned_pool = nullptr;
  PinnedHostPool::Allocation vit_weights_pinned;
  uint64_t payload_offset = kPackPageAlignment;
  bool has_weights = false;

  // Indexed ViT weights inside vit_weights_pinned (relative to payload_offset)
  const PackTensorEntry* patch_w = nullptr;
  const PackTensorEntry* patch_b = nullptr;
  const PackTensorEntry* pos_embed_w = nullptr;
  std::vector<VitBlockHostRef> blocks;
  const PackTensorEntry* merger_norm_w = nullptr;
  const PackTensorEntry* merger_norm_b = nullptr;
  const PackTensorEntry* merger_fc1_w = nullptr;
  const PackTensorEntry* merger_fc1_b = nullptr;
  const PackTensorEntry* merger_fc2_w = nullptr;
  const PackTensorEntry* merger_fc2_b = nullptr;

  // Dedicated H2D copy streams & events for double-buffered layer streaming
  CudaStream copy_streams[2];
  CudaEvent h2d_done[2][2];      // [gpu][slot]
  CudaEvent compute_done[2][2];  // [gpu][slot]

  const uint8_t* host_ptr_for(const PackTensorEntry* e) const {
    if (!e || !vit_weights_pinned.host_ptr || e->offset < payload_offset) return nullptr;
    const uint64_t rel = e->offset - payload_offset;
    if (rel + e->nbytes > vit_weights_pinned.nbytes) return nullptr;
    return static_cast<const uint8_t*>(vit_weights_pinned.host_ptr) + rel;
  }

  TensorView copy_entry_to_arena(const PackTensorEntry* e,
                                 DeviceArena& arena,
                                 void* copy_stream,
                                 double& h2d_ms_accum) const {
    if (!e) return TensorView{};
    const uint8_t* hptr = host_ptr_for(e);
    if (!hptr) return TensorView{};
    void* dptr = arena.alloc(static_cast<size_t>(e->nbytes), 256);
    if (!dptr) return TensorView{};
    const auto t0 = std::chrono::steady_clock::now();
    cuda_memcpy_async(dptr, hptr, static_cast<size_t>(e->nbytes),
                      MemorySpace::Device, MemorySpace::PinnedHost, copy_stream);
    const auto t1 = std::chrono::steady_clock::now();
    h2d_ms_accum += std::chrono::duration<double, std::milli>(t1 - t0).count();

    TensorView v;
    v.data = dptr;
    v.dtype = e->dtype;
    v.mem_space = MemorySpace::Device;
    v.device_id = static_cast<int8_t>(arena.device_id());
    v.ndim = static_cast<uint8_t>(std::min<size_t>(e->shape.size(), 5));
    for (uint8_t i = 0; i < v.ndim; ++i) v.shape[i] = e->shape[i];
    int64_t stride = 1;
    for (int i = static_cast<int>(v.ndim) - 1; i >= 0; --i) {
      v.strides[i] = stride;
      stride *= v.shape[i];
    }
    return v;
  }

  // Execute full 27-layer double-buffered BF16 Vision Tower for a contiguous patch slice on one GPU.
  Status run_vit_slice_on_gpu(int gpu_idx,
                              const void* h_patches_ptr,
                              int32_t num_patches,
                              const std::vector<int32_t>& sub_grid_thw,
                              const std::vector<int32_t>& sub_cu_seqlens,
                              int32_t sub_max_seqlen,
                              const std::vector<uint16_t>& sub_pos_embed,
                              const std::vector<uint16_t>& sub_cos_sin,
                              DeviceArena& arena,
                              CudaStream& compute_stream,
                              void* d_out_llm_tokens,
                              double& out_h2d_ms) {
    if (num_patches <= 0) return Status::ok();
    auto st = cuda_set_device(arena.device_id());
    if (!st) return st;

    // ArenaScope guarantees 0.00 GiB permanent VRAM after Vision encode finishes!
    ArenaScope scope(arena);

    const auto& vcfg = model_cfg.vision;
    const int32_t D = vcfg.hidden_size;           // 1152
    const int32_t I = vcfg.intermediate_size;     // 4304
    const int32_t H = vcfg.num_heads;             // 16
    const int32_t Dh = D / H;                     // 72
    const int32_t patch_dim = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size *
                              vcfg.patch_size;    // 1536
    const int32_t merge_area = vcfg.spatial_merge_size * vcfg.spatial_merge_size;
    const int32_t n_llm_tokens = num_patches / merge_area;
    void* cstream = compute_stream.native_handle();
    void* xstream = copy_streams[gpu_idx].valid() ? copy_streams[gpu_idx].native_handle() : cstream;

    // 1. Copy input patches, grid_thw, cu_seqlens, pos_embed, and axial 2D RoPE to GPU Arena.
    TensorView d_patches = arena.alloc_tensor({num_patches, patch_dim}, DType::BF16);
    TensorView d_hidden = arena.alloc_tensor({num_patches, D}, DType::BF16);
    TensorView d_norm = arena.alloc_tensor({num_patches, D}, DType::BF16);
    TensorView d_qkv = arena.alloc_tensor({num_patches, 3 * D}, DType::BF16);
    TensorView d_attn_out = arena.alloc_tensor({num_patches, D}, DType::BF16);
    TensorView d_mlp_up = arena.alloc_tensor({num_patches, I}, DType::BF16);
    TensorView d_mlp_out = arena.alloc_tensor({num_patches, D}, DType::BF16);
    TensorView d_grid =
        arena.alloc_tensor({static_cast<int64_t>(sub_grid_thw.size() / 3), 3}, DType::INT32);
    TensorView d_cu =
        arena.alloc_tensor({static_cast<int64_t>(sub_cu_seqlens.size())}, DType::INT32);
    TensorView d_cos_sin = arena.alloc_tensor({num_patches, 2, Dh}, DType::BF16);
    TensorView d_pos = arena.alloc_tensor({num_patches, D}, DType::BF16);

    if (d_patches.empty() || d_hidden.empty() || d_mlp_up.empty()) {
      return Status::error("VisionStreamer: GPU DeviceArena exhausted for ViT activations");
    }

    const auto t_h2d0 = std::chrono::steady_clock::now();
    cuda_memcpy_async(d_patches.data, h_patches_ptr, d_patches.nbytes(),
                      MemorySpace::Device, MemorySpace::PinnedHost, cstream);
    cuda_memcpy_async(d_grid.data, sub_grid_thw.data(), d_grid.nbytes(),
                      MemorySpace::Device, MemorySpace::Host, cstream);
    cuda_memcpy_async(d_cu.data, sub_cu_seqlens.data(), d_cu.nbytes(),
                      MemorySpace::Device, MemorySpace::Host, cstream);
    cuda_memcpy_async(d_cos_sin.data, sub_cos_sin.data(), d_cos_sin.nbytes(),
                      MemorySpace::Device, MemorySpace::Host, cstream);
    cuda_memcpy_async(d_pos.data, sub_pos_embed.data(), d_pos.nbytes(),
                      MemorySpace::Device, MemorySpace::Host, cstream);
    out_h2d_ms += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t_h2d0)
                      .count();

    // 2. Patch embedding: Conv3d(3 -> 1152, k=[2,16,16]) + bilinear align_corners=True pos_embed.
    {
      ArenaScope pe_scope(arena);
      TensorView d_pw = copy_entry_to_arena(patch_w, arena, cstream, out_h2d_ms);
      TensorView d_pb = copy_entry_to_arena(patch_b, arena, cstream, out_h2d_ms);
      TensorView d_pe_tbl = copy_entry_to_arena(pos_embed_w, arena, cstream, out_h2d_ms);
      st = kernels::vit::vit_patch_embed_bf16(d_patches, d_pw, d_pb, d_hidden, cstream);
      if (!st) return st;
      if (!d_pe_tbl.empty()) {
        st = kernels::vit::vit_add_pos_embed_bf16(d_hidden, d_pe_tbl, d_grid,
                                                  vcfg.spatial_merge_size, cstream);
        if (!st) return st;
      }
    }

    // 3. Double-buffered streaming across all 27 BF16 Vision Transformer blocks:
    //    Two ping-pong staging buffers in arena overlap Layer L+1 H2D on copy_stream
    //    with Layer L compute on compute_stream!
    const size_t max_blk_bytes =
        blocks.empty() ? (32ULL * 1024 * 1024) : (blocks[0].total_bytes() + 4096ULL);
    uint8_t* stage_buf[2] = {
        static_cast<uint8_t*>(arena.alloc(max_blk_bytes, 256)),
        static_cast<uint8_t*>(arena.alloc(max_blk_bytes, 256)),
    };
    if (!stage_buf[0] || !stage_buf[1]) {
      return Status::error("VisionStreamer: GPU Arena too small for double-buffered ViT weights");
    }

    struct StagedBlock {
      TensorView norm1_w, norm1_b, norm2_w, norm2_b;
      TensorView qkv_w, qkv_b, proj_w, proj_b;
      TensorView fc1_w, fc1_b, fc2_w, fc2_b;
    };

    auto stage_block_async = [&](int blk_idx, int slot) -> StagedBlock {
      StagedBlock sb{};
      const auto& ref = blocks[static_cast<size_t>(blk_idx)];
      size_t off = 0;
      auto copy_one = [&](const PackTensorEntry* e) -> TensorView {
        if (!e) return TensorView{};
        const uint8_t* hptr = host_ptr_for(e);
        if (!hptr) return TensorView{};
        off = (off + 255ULL) & ~255ULL;
        void* dptr = stage_buf[slot] + off;
        off += static_cast<size_t>(e->nbytes);
        cuda_memcpy_async(dptr, hptr, static_cast<size_t>(e->nbytes),
                          MemorySpace::Device, MemorySpace::PinnedHost, xstream);
        TensorView v;
        v.data = dptr;
        v.dtype = e->dtype;
        v.mem_space = MemorySpace::Device;
        v.device_id = static_cast<int8_t>(arena.device_id());
        v.ndim = static_cast<uint8_t>(std::min<size_t>(e->shape.size(), 5));
        for (uint8_t i = 0; i < v.ndim; ++i) v.shape[i] = e->shape[i];
        int64_t stride = 1;
        for (int i = static_cast<int>(v.ndim) - 1; i >= 0; --i) {
          v.strides[i] = stride;
          stride *= v.shape[i];
        }
        return v;
      };
      sb.norm1_w = copy_one(ref.norm1_w);
      sb.norm1_b = copy_one(ref.norm1_b);
      sb.norm2_w = copy_one(ref.norm2_w);
      sb.norm2_b = copy_one(ref.norm2_b);
      sb.qkv_w = copy_one(ref.qkv_w);
      sb.qkv_b = copy_one(ref.qkv_b);
      sb.proj_w = copy_one(ref.proj_w);
      sb.proj_b = copy_one(ref.proj_b);
      sb.fc1_w = copy_one(ref.fc1_w);
      sb.fc1_b = copy_one(ref.fc1_b);
      sb.fc2_w = copy_one(ref.fc2_w);
      sb.fc2_b = copy_one(ref.fc2_b);
      if (copy_streams[gpu_idx].valid()) h2d_done[gpu_idx][slot].record(copy_streams[gpu_idx]);
      return sb;
    };

    const int32_t depth = static_cast<int32_t>(blocks.size());
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    void* ws_ptr = arena.alloc(16ULL * 1024 * 1024, 256);
    const size_t ws_bytes = ws_ptr ? (16ULL * 1024 * 1024) : 0;

    StagedBlock staged[2];
    if (depth > 0) {
      staged[0] = stage_block_async(0, 0);
    }

    for (int32_t l = 0; l < depth; ++l) {
      const int cur = l & 1;
      const int nxt = cur ^ 1;
      // Prefetch layer l+1 on copy_stream while GPU computes layer l!
      if (l + 1 < depth) {
        if (l >= 1 && copy_streams[gpu_idx].valid()) {
          compute_done[gpu_idx][nxt].wait_on(copy_streams[gpu_idx]);
        }
        staged[nxt] = stage_block_async(l + 1, nxt);
      }
      if (copy_streams[gpu_idx].valid()) {
        h2d_done[gpu_idx][cur].wait_on(compute_stream);
      }

      const auto& blk = staged[cur];
      // Pre-LayerNorm1 -> QKV -> 2D axial RoPE -> Varlen FlashAttention -> Proj -> Residual
      st = kernels::vit::vit_layernorm_bf16(d_hidden, blk.norm1_w, blk.norm1_b, d_norm,
                                            vcfg.rms_norm_eps, cstream);
      if (!st) return st;
      st = kernels::vit::vit_linear_bf16(d_norm, blk.qkv_w, blk.qkv_b, d_qkv, true, cstream);
      if (!st) return st;

      TensorView d_q = TensorView::make_contiguous(d_qkv.data, {num_patches, H, Dh}, DType::BF16,
                                                   MemorySpace::Device,
                                                   static_cast<int8_t>(arena.device_id()));
      TensorView d_k = TensorView::make_contiguous(
          static_cast<uint8_t*>(d_qkv.data) + d_q.nbytes(), {num_patches, H, Dh}, DType::BF16,
          MemorySpace::Device, static_cast<int8_t>(arena.device_id()));
      TensorView d_v = TensorView::make_contiguous(
          static_cast<uint8_t*>(d_qkv.data) + 2 * d_q.nbytes(), {num_patches, H, Dh}, DType::BF16,
          MemorySpace::Device, static_cast<int8_t>(arena.device_id()));

      st = kernels::vit::vit_rotary_2d_bf16(d_q, d_k, d_grid, d_cos_sin, cstream);
      if (!st) return st;
      st = kernels::vit::vit_varlen_flash_attn_bf16(d_q, d_k, d_v, d_cu, sub_max_seqlen,
                                                    d_attn_out, softmax_scale, true, ws_ptr,
                                                    ws_bytes, cstream);
      if (!st) return st;
      st = kernels::vit::vit_linear_bf16(d_attn_out, blk.proj_w, blk.proj_b, d_norm, true, cstream);
      if (!st) return st;
      // Pre-LayerNorm2 -> MLP (fc1 -> gelu_pytorch_tanh -> fc2)
      st = kernels::vit::vit_layernorm_bf16(d_hidden, blk.norm2_w, blk.norm2_b, d_norm,
                                            vcfg.rms_norm_eps, cstream);
      if (!st) return st;
      st = kernels::vit::vit_linear_bf16(d_norm, blk.fc1_w, blk.fc1_b, d_mlp_up, true, cstream);
      if (!st) return st;
      st = kernels::vit::vit_gelu_tanh_bf16(d_mlp_up, d_mlp_up, cstream);
      if (!st) return st;
      st = kernels::vit::vit_linear_bf16(d_mlp_up, blk.fc2_w, blk.fc2_b, d_mlp_out, true, cstream);
      if (!st) return st;

      if (copy_streams[gpu_idx].valid()) {
        compute_done[gpu_idx][cur].record(compute_stream);
      }
    }

    // 4. Spatial 2x2 Merger (pre-shuffle LayerNorm -> [-1, 4608] -> fc1+GELU -> fc2 -> [N/4, 2048]).
    {
      ArenaScope m_scope(arena);
      TensorView mnw = copy_entry_to_arena(merger_norm_w, arena, cstream, out_h2d_ms);
      TensorView mnb = copy_entry_to_arena(merger_norm_b, arena, cstream, out_h2d_ms);
      TensorView mf1w = copy_entry_to_arena(merger_fc1_w, arena, cstream, out_h2d_ms);
      TensorView mf1b = copy_entry_to_arena(merger_fc1_b, arena, cstream, out_h2d_ms);
      TensorView mf2w = copy_entry_to_arena(merger_fc2_w, arena, cstream, out_h2d_ms);
      TensorView mf2b = copy_entry_to_arena(merger_fc2_b, arena, cstream, out_h2d_ms);
      TensorView out_view = TensorView::make_contiguous(
          d_out_llm_tokens, {n_llm_tokens, vcfg.out_hidden_size}, DType::BF16,
          MemorySpace::Device, static_cast<int8_t>(arena.device_id()));
      st = kernels::vit::vit_spatial_merger_bf16(d_hidden, mnw, mnb, mf1w, mf1b, mf2w, mf2b,
                                                 vcfg.spatial_merge_size, out_view, ws_ptr,
                                                 ws_bytes, cstream);
      if (!st) return st;
    }

    return compute_stream.synchronize();
  }
};

VisionStreamer::VisionStreamer() = default;
VisionStreamer::~VisionStreamer() { shutdown(); }

Status VisionStreamer::init(const ModelConfig& model_cfg,
                            const PackLoader& pack,
                            PinnedHostPool& pinned_pool) {
  shutdown();
  impl_ = std::make_unique<Impl>();
  impl_->model_cfg = model_cfg;
  impl_->pinned_pool = &pinned_pool;
  impl_->blocks.resize(static_cast<size_t>(std::max<int32_t>(0, model_cfg.vision.depth)));

  const std::string shard_name = shard_default_filename(ShardKind::HostVitBf16);
  const PackShardMeta* smeta = pack.manifest().find_shard(shard_name);
  if (!smeta || smeta->payload_bytes == 0) {
    // Graceful init when Vision shard is absent (text-only pack or standby).
    impl_->has_weights = false;
    return Status::ok();
  }

  // Allocate Tier-1 Pinned Host RAM (~0.832 GiB) — 0.00 GiB permanent VRAM!
  Status st = pinned_pool.allocate(static_cast<size_t>(smeta->payload_bytes), false,
                                   "host_vit_bf16", impl_->vit_weights_pinned);
  if (!st) return st;

  st = pack.load_shard_to_host(shard_name, impl_->vit_weights_pinned.host_ptr,
                               impl_->vit_weights_pinned.nbytes);
  if (!st) {
    pinned_pool.free(impl_->vit_weights_pinned.host_ptr);
    impl_->vit_weights_pinned = {};
    return st;
  }

  // Index all Vision Tower tensors from manifest.
  for (const auto& t : pack.manifest().tensors) {
    if (t.shard_file != shard_name) continue;
    const std::string& n = t.name;
    if (n.find("patch_embed.proj.weight") != std::string::npos) impl_->patch_w = &t;
    else if (n.find("patch_embed.proj.bias") != std::string::npos) impl_->patch_b = &t;
    else if (n.find("pos_embed.weight") != std::string::npos) impl_->pos_embed_w = &t;
    else if (n.find("merger.norm.weight") != std::string::npos) impl_->merger_norm_w = &t;
    else if (n.find("merger.norm.bias") != std::string::npos) impl_->merger_norm_b = &t;
    else if (n.find("merger.linear_fc1.weight") != std::string::npos) impl_->merger_fc1_w = &t;
    else if (n.find("merger.linear_fc1.bias") != std::string::npos) impl_->merger_fc1_b = &t;
    else if (n.find("merger.linear_fc2.weight") != std::string::npos) impl_->merger_fc2_w = &t;
    else if (n.find("merger.linear_fc2.bias") != std::string::npos) impl_->merger_fc2_b = &t;
    else {
      const size_t bpos = n.find("blocks.");
      if (bpos != std::string::npos) {
        const int32_t blk_id = std::atoi(n.c_str() + bpos + 7);
        if (blk_id >= 0 && static_cast<size_t>(blk_id) < impl_->blocks.size()) {
          auto& b = impl_->blocks[static_cast<size_t>(blk_id)];
          if (n.find("norm1.weight") != std::string::npos) b.norm1_w = &t;
          else if (n.find("norm1.bias") != std::string::npos) b.norm1_b = &t;
          else if (n.find("norm2.weight") != std::string::npos) b.norm2_w = &t;
          else if (n.find("norm2.bias") != std::string::npos) b.norm2_b = &t;
          else if (n.find("attn.qkv.weight") != std::string::npos) b.qkv_w = &t;
          else if (n.find("attn.qkv.bias") != std::string::npos) b.qkv_b = &t;
          else if (n.find("attn.proj.weight") != std::string::npos) b.proj_w = &t;
          else if (n.find("attn.proj.bias") != std::string::npos) b.proj_b = &t;
          else if (n.find("mlp.linear_fc1.weight") != std::string::npos) b.fc1_w = &t;
          else if (n.find("mlp.linear_fc1.bias") != std::string::npos) b.fc1_b = &t;
          else if (n.find("mlp.linear_fc2.weight") != std::string::npos) b.fc2_w = &t;
          else if (n.find("mlp.linear_fc2.bias") != std::string::npos) b.fc2_b = &t;
        }
      }
    }
  }

  int dev_count = 0;
  if (cuda_get_device_count(dev_count).is_ok() && dev_count >= 2) {
    for (int g = 0; g < 2; ++g) {
      impl_->copy_streams[g].create(g, false);
      for (int s = 0; s < 2; ++s) {
        impl_->h2d_done[g][s].create(g, false);
        impl_->compute_done[g][s].create(g, false);
      }
    }
  }

  impl_->has_weights = true;
  return Status::ok();
}

void VisionStreamer::shutdown() {
  if (!impl_) return;
  if (impl_->pinned_pool && impl_->vit_weights_pinned.host_ptr) {
    impl_->pinned_pool->free(impl_->vit_weights_pinned.host_ptr);
    impl_->vit_weights_pinned = {};
  }
  impl_.reset();
}

Status VisionStreamer::encode(const host::PreparedVisionBatch& batch,
                              DeviceArena* gpu_arenas[2],
                              CudaStream* streams[2],
                              comm::DualGpuComm&,
                              TensorView& out_llm_embeddings_gpu0,
                              TensorView& out_llm_embeddings_gpu1,
                              double& out_encode_ms,
                              double& out_stream_h2d_ms) {
  out_encode_ms = 0.0;
  out_stream_h2d_ms = 0.0;
  if (!impl_) return Status::error("VisionStreamer not initialized");
  if (batch.patches_bf16.empty() || batch.total_llm_visual_tokens == 0) return Status::ok();
  if (!impl_->has_weights) {
    return Status::error("VisionStreamer has no loaded host_vit_bf16.bin weights");
  }
  if (!gpu_arenas[0] || !gpu_arenas[1] || !streams[0] || !streams[1]) {
    return Status::error("VisionStreamer requires valid dual-GPU arenas and streams");
  }

  const auto t0 = std::chrono::steady_clock::now();
  const auto& vcfg = impl_->model_cfg.vision;
  const int32_t head_dim = vcfg.hidden_size / std::max<int32_t>(1, vcfg.num_heads);
  const int32_t num_grid_per_side =
      static_cast<int32_t>(std::lround(std::sqrt(static_cast<double>(vcfg.num_position_embeddings))));

  // Precompute interpolated learned pos_embed & axial 2D RoPE on CPU (sub-ms).
  std::vector<uint16_t> pos_embed_all;
  const auto* pos_table =
      reinterpret_cast<const uint16_t*>(impl_->host_ptr_for(impl_->pos_embed_w));
  interpolate_pos_embed_host(pos_table, num_grid_per_side, vcfg.hidden_size,
                             vcfg.spatial_merge_size, batch.grid_thw, pos_embed_all);

  std::vector<uint16_t> cos_sin_all;
  build_vit_2d_rope_table(batch.grid_thw, head_dim, vcfg.spatial_merge_size, cos_sin_all);

  const int32_t total_items = static_cast<int32_t>(batch.grid_thw.size() / 3);
  const int32_t total_patches = static_cast<int32_t>(batch.patches_bf16.shape[0]);
  const int32_t patch_dim = static_cast<int32_t>(batch.patches_bf16.shape[1]);
  const int32_t merge_area = vcfg.spatial_merge_size * vcfg.spatial_merge_size;

  // Allocate compact output embeddings [total_llm_visual_tokens, 2048] on GPU0 and GPU1
  // BEFORE entering the temporary ViT ArenaScope so outputs survive scope rollback!
  out_llm_embeddings_gpu0 = gpu_arenas[0]->alloc_tensor(
      {batch.total_llm_visual_tokens, vcfg.out_hidden_size}, DType::BF16);
  out_llm_embeddings_gpu1 = gpu_arenas[1]->alloc_tensor(
      {batch.total_llm_visual_tokens, vcfg.out_hidden_size}, DType::BF16);
  if (out_llm_embeddings_gpu0.empty() || out_llm_embeddings_gpu1.empty()) {
    return Status::error("VisionStreamer: failed to allocate output visual embeddings");
  }

  // DP=2 zero-comm parallel split when batch has >= 2 frames/items (videos & multi-image).
  const int32_t num_seqs = static_cast<int32_t>(batch.cu_seqlens.size()) - 1;
  if (num_seqs >= 2 && total_items >= 1) {
    const int32_t split_seq = num_seqs / 2;
    const int32_t split_patch = batch.cu_seqlens[static_cast<size_t>(split_seq)];
    const int32_t n_patches[2] = {split_patch, total_patches - split_patch};
    const int32_t n_vis_toks[2] = {n_patches[0] / merge_area, n_patches[1] / merge_area};

    std::vector<int32_t> cu_part[2];
    cu_part[0].assign(batch.cu_seqlens.begin(), batch.cu_seqlens.begin() + split_seq + 1);
    cu_part[1].push_back(0);
    for (int32_t s = split_seq + 1; s <= num_seqs; ++s) {
      cu_part[1].push_back(batch.cu_seqlens[static_cast<size_t>(s)] - split_patch);
    }

    // Launch GPU 0 and GPU 1 concurrently (DP=2 zero-communication during 27 ViT layers!).
    Status st_gpu[2];
    double h2d_gpu[2] = {0.0, 0.0};
    const uint8_t* base_patches = static_cast<const uint8_t*>(batch.patches_bf16.data);
    const size_t patch_stride_bytes = static_cast<size_t>(patch_dim) * 2ULL;

    std::vector<uint16_t> pos_part[2];
    pos_part[0].assign(pos_embed_all.begin(),
                       pos_embed_all.begin() +
                           static_cast<ptrdiff_t>(n_patches[0]) * vcfg.hidden_size);
    pos_part[1].assign(pos_embed_all.begin() +
                           static_cast<ptrdiff_t>(n_patches[0]) * vcfg.hidden_size,
                       pos_embed_all.end());

    std::vector<uint16_t> cs_part[2];
    cs_part[0].assign(cos_sin_all.begin(),
                      cos_sin_all.begin() + static_cast<ptrdiff_t>(n_patches[0]) * 2 * head_dim);
    cs_part[1].assign(cos_sin_all.begin() + static_cast<ptrdiff_t>(n_patches[0]) * 2 * head_dim,
                      cos_sin_all.end());

    // Build flattened per-frame (1, H, W) grid_thw halves matching cu_part[0] / cu_part[1].
    std::vector<int32_t> all_frame_grids;
    for (int32_t i = 0; i < total_items; ++i) {
      for (int32_t t = 0; t < batch.grid_thw[static_cast<size_t>(i * 3)]; ++t) {
        all_frame_grids.push_back(1);
        all_frame_grids.push_back(batch.grid_thw[static_cast<size_t>(i * 3 + 1)]);
        all_frame_grids.push_back(batch.grid_thw[static_cast<size_t>(i * 3 + 2)]);
      }
    }
    std::vector<int32_t> grid_part[2];
    grid_part[0].assign(all_frame_grids.begin(),
                        all_frame_grids.begin() + static_cast<ptrdiff_t>(split_seq * 3));
    grid_part[1].assign(all_frame_grids.begin() + static_cast<ptrdiff_t>(split_seq * 3),
                        all_frame_grids.end());

    void* dst0 = out_llm_embeddings_gpu0.data;
    void* dst1 = static_cast<uint8_t*>(out_llm_embeddings_gpu1.data) +
                 static_cast<size_t>(n_vis_toks[0]) * static_cast<size_t>(vcfg.out_hidden_size) * 2;

    std::thread t0_worker([&]() {
      st_gpu[0] = impl_->run_vit_slice_on_gpu(0, base_patches, n_patches[0], grid_part[0],
                                              cu_part[0], batch.max_seqlen, pos_part[0], cs_part[0],
                                              *gpu_arenas[0], *streams[0], dst0, h2d_gpu[0]);
    });
    std::thread t1_worker([&]() {
      st_gpu[1] = impl_->run_vit_slice_on_gpu(
          1, base_patches + static_cast<size_t>(n_patches[0]) * patch_stride_bytes, n_patches[1],
          grid_part[1], cu_part[1], batch.max_seqlen, pos_part[1], cs_part[1], *gpu_arenas[1],
          *streams[1], dst1, h2d_gpu[1]);
    });
    t0_worker.join();
    t1_worker.join();
    if (!st_gpu[0]) return st_gpu[0];
    if (!st_gpu[1]) return st_gpu[1];

    // Replicate halves across GPU0 & GPU1 via pinned host bounce (compact: < 8 MB).
    const size_t bytes0 =
        static_cast<size_t>(n_vis_toks[0]) * static_cast<size_t>(vcfg.out_hidden_size) * 2ULL;
    const size_t bytes1 =
        static_cast<size_t>(n_vis_toks[1]) * static_cast<size_t>(vcfg.out_hidden_size) * 2ULL;
    std::vector<uint8_t> bounce(bytes0 + bytes1);
    cuda_memcpy_async(bounce.data(), dst0, bytes0, MemorySpace::Host, MemorySpace::Device,
                      streams[0]->native_handle());
    cuda_memcpy_async(bounce.data() + bytes0, dst1, bytes1, MemorySpace::Host, MemorySpace::Device,
                      streams[1]->native_handle());
    streams[0]->synchronize();
    streams[1]->synchronize();
    cuda_memcpy_async(static_cast<uint8_t*>(out_llm_embeddings_gpu0.data) + bytes0,
                      bounce.data() + bytes0, bytes1, MemorySpace::Device, MemorySpace::Host,
                      streams[0]->native_handle());
    cuda_memcpy_async(out_llm_embeddings_gpu1.data, bounce.data(), bytes0, MemorySpace::Device,
                      MemorySpace::Host, streams[1]->native_handle());
    streams[0]->synchronize();
    streams[1]->synchronize();
    out_stream_h2d_ms = std::max(h2d_gpu[0], h2d_gpu[1]);
  } else {
    // Single image: execute on GPU0 (streaming double-buffered) and replicate compact embeddings to GPU1.
    Status st = impl_->run_vit_slice_on_gpu(
        0, batch.patches_bf16.data, total_patches, batch.grid_thw, batch.cu_seqlens,
        batch.max_seqlen, pos_embed_all, cos_sin_all, *gpu_arenas[0], *streams[0],
        out_llm_embeddings_gpu0.data, out_stream_h2d_ms);
    if (!st) return st;

    std::vector<uint8_t> bounce(out_llm_embeddings_gpu0.nbytes());
    cuda_memcpy_async(bounce.data(), out_llm_embeddings_gpu0.data, bounce.size(),
                      MemorySpace::Host, MemorySpace::Device, streams[0]->native_handle());
    streams[0]->synchronize();
    cuda_memcpy_async(out_llm_embeddings_gpu1.data, bounce.data(), bounce.size(),
                      MemorySpace::Device, MemorySpace::Host, streams[1]->native_handle());
    streams[1]->synchronize();
  }

  out_encode_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return Status::ok();
}

uint64_t VisionStreamer::pinned_ram_bytes() const {
  return (impl_ && impl_->vit_weights_pinned.host_ptr) ? impl_->vit_weights_pinned.nbytes : 0;
}

}  // namespace ait::runtime
