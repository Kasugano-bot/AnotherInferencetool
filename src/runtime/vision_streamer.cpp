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

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
#include <cublas_v2.h>
#include <cuda_runtime.h>
#endif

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

// De-interleave row-major [num_patches, 3 * D] QKV projection into three contiguous
// [num_patches, D] tensors (Q, K, V) on GPU via cudaMemcpy2DAsync (or host loop fallback).
Status deinterleave_qkv_device_async(const void* d_qkv,
                                     void* d_q,
                                     void* d_k,
                                     void* d_v,
                                     int32_t num_patches,
                                     int32_t dim,
                                     int device_id,
                                     void* cuda_stream) {
  if (num_patches <= 0 || dim <= 0) return Status::ok();
  const size_t row_bytes = static_cast<size_t>(dim) * sizeof(uint16_t);
  const size_t src_pitch = 3ULL * row_bytes;
  const auto* src_base = static_cast<const uint8_t*>(d_qkv);
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
  auto st = cuda_set_device(device_id);
  if (!st) return st;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  cudaError_t e0 = cudaMemcpy2DAsync(d_q, row_bytes, src_base, src_pitch, row_bytes,
                                     static_cast<size_t>(num_patches), cudaMemcpyDeviceToDevice,
                                     stream);
  cudaError_t e1 = cudaMemcpy2DAsync(d_k, row_bytes, src_base + row_bytes, src_pitch, row_bytes,
                                     static_cast<size_t>(num_patches), cudaMemcpyDeviceToDevice,
                                     stream);
  cudaError_t e2 = cudaMemcpy2DAsync(d_v, row_bytes, src_base + 2ULL * row_bytes, src_pitch,
                                     row_bytes, static_cast<size_t>(num_patches),
                                     cudaMemcpyDeviceToDevice, stream);
  if (e0 != cudaSuccess) return Status::error(cudaGetErrorString(e0));
  if (e1 != cudaSuccess) return Status::error(cudaGetErrorString(e1));
  if (e2 != cudaSuccess) return Status::error(cudaGetErrorString(e2));
  return Status::ok();
#else
  (void)device_id;
  (void)cuda_stream;
  auto* q_dst = static_cast<uint8_t*>(d_q);
  auto* k_dst = static_cast<uint8_t*>(d_k);
  auto* v_dst = static_cast<uint8_t*>(d_v);
  for (int32_t p = 0; p < num_patches; ++p) {
    const uint8_t* row = src_base + static_cast<size_t>(p) * src_pitch;
    std::memcpy(q_dst + static_cast<size_t>(p) * row_bytes, row, row_bytes);
    std::memcpy(k_dst + static_cast<size_t>(p) * row_bytes, row + row_bytes, row_bytes);
    std::memcpy(v_dst + static_cast<size_t>(p) * row_bytes, row + 2ULL * row_bytes, row_bytes);
  }
  return Status::ok();
#endif
}

// High-bandwidth FP32-accumulated BF16 residual addition: y_inout += x
// Uses cuBLAS cublasAxpyEx(CUDA_R_16BF, compute=CUDA_R_32F) on RTX 3060 (sm_86).
Status add_bf16_inplace_async(void* cublas_handle_opaque,
                              void* d_y_inout,
                              const void* d_x,
                              int64_t num_elems,
                              int device_id,
                              void* cuda_stream) {
  if (num_elems <= 0) return Status::ok();
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
  auto st = cuda_set_device(device_id);
  if (!st) return st;
  auto handle = reinterpret_cast<cublasHandle_t>(cublas_handle_opaque);
  if (!handle) return Status::error("VisionStreamer cuBLAS handle not initialized");
  cublasStatus_t cst = cublasSetStream(handle, reinterpret_cast<cudaStream_t>(cuda_stream));
  if (cst != CUBLAS_STATUS_SUCCESS) {
    return Status::error("cublasSetStream failed in VisionStreamer residual add");
  }
  const float alpha = 1.0f;
  cst = cublasAxpyEx(handle, static_cast<int>(num_elems), &alpha, CUDA_R_32F, d_x, CUDA_R_16BF, 1,
                     d_y_inout, CUDA_R_16BF, 1, CUDA_R_32F);
  if (cst != CUBLAS_STATUS_SUCCESS) {
    return Status::error("cublasAxpyEx(BF16) failed with code " + std::to_string(cst));
  }
  return Status::ok();
#else
  (void)cublas_handle_opaque;
  (void)device_id;
  (void)cuda_stream;
  auto* y = static_cast<uint16_t*>(d_y_inout);
  const auto* x = static_cast<const uint16_t*>(d_x);
  for (int64_t i = 0; i < num_elems; ++i) {
    y[i] = float_to_bf16(bf16_to_float(y[i]) + bf16_to_float(x[i]));
  }
  return Status::ok();
#endif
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

  CudaStream copy_streams[2];
  CudaEvent pe_done[2];
  CudaEvent h2d_done[2][2];
  CudaEvent compute_done[2][2];
  void* cublas_handles[2] = {nullptr, nullptr};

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

  Status run_vit_slice_on_gpu(int gpu_idx,
                              const void* h_patches_ptr,
                              MemorySpace h_patches_space,
                              int32_t num_patches,
                              const std::vector<int32_t>& sub_grid_thw,
                              const std::vector<int32_t>& sub_cu_seqlens,
                              int32_t sub_max_seqlen,
                              const std::vector<uint16_t>& sub_cos_sin,
                              DeviceArena& arena,
                              CudaStream& compute_stream,
                              void* h_out_llm_tokens,
                              double& out_h2d_ms,
                              const std::atomic<bool>* cancel_flag = nullptr) {
    if (num_patches <= 0) return Status::ok();
    auto is_cancelled = [&]() -> bool {
      return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
    };
    if (is_cancelled()) return Status::error("cancelled");

    auto st = cuda_set_device(arena.device_id());
    if (!st) return st;

    // Destroyed AFTER stream_guard so streams always drain before ArenaScope resets offset!
    ArenaScope scope(arena);
    struct StreamDrainGuard {
      CudaStream* copy_s;
      CudaStream* comp_s;
      bool armed = true;
      ~StreamDrainGuard() {
        if (!armed) return;
        if (copy_s && copy_s->valid()) (void)copy_s->synchronize();
        if (comp_s && comp_s->valid()) (void)comp_s->synchronize();
      }
    } stream_guard{&copy_streams[gpu_idx], &compute_stream, true};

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

    // 1. Allocate persistent ViT hidden state + metadata (releases patch & block scratch before merger!).
    TensorView d_hidden = arena.alloc_tensor({num_patches, D}, DType::BF16);
    TensorView d_grid =
        arena.alloc_tensor({static_cast<int64_t>(sub_grid_thw.size() / 3), 3}, DType::INT32);
    TensorView d_cu =
        arena.alloc_tensor({static_cast<int64_t>(sub_cu_seqlens.size())}, DType::INT32);
    TensorView d_cos_sin = arena.alloc_tensor({num_patches, 2, Dh}, DType::BF16);

    if (d_hidden.empty() || d_grid.empty() || d_cu.empty() || d_cos_sin.empty()) {
      return Status::error("VisionStreamer: GPU DeviceArena exhausted for ViT hidden state");
    }

    const auto t_h2d0 = std::chrono::steady_clock::now();
    cuda_memcpy_async(d_grid.data, sub_grid_thw.data(), d_grid.nbytes(),
                      MemorySpace::Device, MemorySpace::Host, cstream);
    cuda_memcpy_async(d_cu.data, sub_cu_seqlens.data(), d_cu.nbytes(),
                      MemorySpace::Device, MemorySpace::Host, cstream);
    cuda_memcpy_async(d_cos_sin.data, sub_cos_sin.data(), d_cos_sin.nbytes(),
                      MemorySpace::Device, MemorySpace::Host, cstream);
    out_h2d_ms += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t_h2d0)
                      .count();

    // 2. Patch embedding: Conv3d(3 -> 1152, k=[2,16,16]) + bilinear align_corners=True pos_embed.
    //    `d_patches` and patch weights live strictly inside `pe_scope` and are reclaimed immediately!
    {
      ArenaScope pe_scope(arena);
      TensorView d_patches = arena.alloc_tensor({num_patches, patch_dim}, DType::BF16);
      if (d_patches.empty()) {
        return Status::error("VisionStreamer: GPU DeviceArena exhausted for ViT patches");
      }
      const auto tp0 = std::chrono::steady_clock::now();
      st = cuda_memcpy_async(d_patches.data, h_patches_ptr, d_patches.nbytes(),
                             MemorySpace::Device, h_patches_space, cstream);
      if (!st) return st;
      out_h2d_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tp0)
                        .count();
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
      if (copy_streams[gpu_idx].valid() && pe_done[gpu_idx].valid()) {
        st = pe_done[gpu_idx].record(compute_stream);
        if (!st) return st;
      }
    }

    if (is_cancelled()) return Status::error("cancelled");

    // 3. Adaptive single/double-buffered streaming across all 27 BF16 Vision Transformer blocks.
    //    Uses chunked QKV & MLP projections + unified d_scratch_nd (reusing d_norm as d_attn_out)
    //    so even max-resolution 2K/4K/Retina images (up to 12,288 patches) fit comfortably inside
    //    the 384 MiB Arena while keeping >= 60 MiB free for Tensor Core cuBLAS FlashAttention!
    {
      ArenaScope blocks_scope(arena);
      const auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
      const int32_t kProjChunk = std::min<int32_t>(num_patches, 2048);

      // Single [num_patches, D] buffer reused as chunked d_norm (pre-QKV & pre-MLP) and full d_attn_out.
      TensorView d_scratch_nd = arena.alloc_tensor({num_patches, D}, DType::BF16);
      const size_t q_b = align256(static_cast<size_t>(num_patches) * static_cast<size_t>(D) * 2ULL);
      const size_t mlp_up_c_b =
          align256(static_cast<size_t>(kProjChunk) * static_cast<size_t>(I) * 2ULL);
      const size_t mlp_out_c_b =
          align256(static_cast<size_t>(kProjChunk) * static_cast<size_t>(D) * 2ULL);
      const size_t branch_slab_b =
          std::max<size_t>(static_cast<size_t>(3) * q_b, mlp_up_c_b + mlp_out_c_b);
      uint8_t* branch_slab = static_cast<uint8_t*>(arena.alloc(branch_slab_b, 256));

      size_t max_blk_bytes = 32ULL * 1024 * 1024;
      if (!blocks.empty()) {
        max_blk_bytes = 0;
        for (const auto& b : blocks) {
          max_blk_bytes = std::max<size_t>(max_blk_bytes, b.total_bytes() + 4096ULL);
        }
      }

      // Fused Tensor Core FlashAttention-2 (Dh <= 80, Qwen4=72) uses ZERO attention HBM workspace;
      // only chunked QKV scratch (min_qkv_c_b ~ 1.7 MiB, up to 16 MiB) is needed, so double-buffered
      // weight staging stays active even at N=12,288..16,384! Keep full cuBLAS workspace sizing when Dh > 80.
      const size_t used_pre_stage = arena.checkpoint().offset;
      const size_t free_pre_stage =
          (arena.capacity_bytes() > used_pre_stage + 4096ULL)
              ? ((arena.capacity_bytes() - used_pre_stage - 4096ULL) & ~255ULL)
              : 0ULL;
      const size_t min_qkv_c_b =
          align256(static_cast<size_t>(std::min<int32_t>(num_patches, 256)) * 3ULL *
                   static_cast<size_t>(D) * 2ULL);
      size_t min_tc_ws = min_qkv_c_b;
      if (Dh > 80) {
        const size_t max_l = static_cast<size_t>(std::max<int32_t>(1, sub_max_seqlen));
        const size_t est_kv_b =
            align256(static_cast<size_t>(H) * max_l * static_cast<size_t>(Dh) * 2ULL);
        const size_t est_row_b =
            static_cast<size_t>(H) *
                (max_l * (sizeof(float) + 2ULL) + 2ULL * static_cast<size_t>(Dh) * 2ULL) +
            1024ULL;
        min_tc_ws = (sub_max_seqlen > 64) ? (2ULL * est_kv_b + 8ULL * est_row_b)
                                          : (4ULL * 1024 * 1024);
      }
      const bool use_double_buf =
          (free_pre_stage >= 2ULL * max_blk_bytes + std::max(min_tc_ws, min_qkv_c_b));

      uint8_t* stage_buf[2] = {
          static_cast<uint8_t*>(arena.alloc(max_blk_bytes, 256)),
          use_double_buf ? static_cast<uint8_t*>(arena.alloc(max_blk_bytes, 256)) : nullptr,
      };
      if (d_scratch_nd.empty() || !branch_slab || !stage_buf[0] ||
          (use_double_buf && !stage_buf[1])) {
        return Status::error("VisionStreamer: GPU Arena too small for ViT blocks/activations");
      }

      const int8_t dev_id = static_cast<int8_t>(arena.device_id());
      TensorView d_q = TensorView::make_contiguous(branch_slab, {num_patches, H, Dh},
                                                   DType::BF16, MemorySpace::Device, dev_id);
      TensorView d_k = TensorView::make_contiguous(branch_slab + q_b, {num_patches, H, Dh},
                                                   DType::BF16, MemorySpace::Device, dev_id);
      TensorView d_v = TensorView::make_contiguous(branch_slab + 2ULL * q_b, {num_patches, H, Dh},
                                                   DType::BF16, MemorySpace::Device, dev_id);
      TensorView d_q_flat = TensorView::make_contiguous(branch_slab, {num_patches, D},
                                                        DType::BF16, MemorySpace::Device, dev_id);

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
          v.device_id = dev_id;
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
      const int64_t hidden_numel = static_cast<int64_t>(num_patches) * static_cast<int64_t>(D);

      // Reserve remaining free DeviceArena space (up to 192 MiB) for tiled Tensor Core ViT attention
      // AND chunked QKV scratch (non-overlapping in time: QKV finishes before attention starts!).
      const size_t used_now = arena.checkpoint().offset;
      const size_t rem_arena = (arena.capacity_bytes() > used_now + 4096ULL)
                                   ? ((arena.capacity_bytes() - used_now - 4096ULL) & ~255ULL)
                                   : 0ULL;
      const size_t ws_cap = (Dh <= 80) ? (16ULL * 1024 * 1024) : (192ULL * 1024 * 1024);
      const size_t attn_ws_bytes = std::min<size_t>(rem_arena, ws_cap);
      void* attn_ws_ptr =
          (attn_ws_bytes >= min_qkv_c_b) ? arena.alloc(attn_ws_bytes, 256) : nullptr;
      if (!attn_ws_ptr) {
        return Status::error("VisionStreamer: GPU Arena too small for ViT QKV/attention scratch");
      }

      const size_t qkv_row_bytes = static_cast<size_t>(3 * D) * sizeof(uint16_t);
      const int32_t max_qkv_chunk =
          static_cast<int32_t>(std::max<size_t>(1, attn_ws_bytes / qkv_row_bytes));
      const int32_t qkv_chunk = std::min<int32_t>(kProjChunk, max_qkv_chunk);
      const size_t row_bytes_d = static_cast<size_t>(D) * sizeof(uint16_t);
      auto* hidden_bytes_base = static_cast<uint8_t*>(d_hidden.data);
      auto* q_bytes_base = static_cast<uint8_t*>(d_q.data);
      auto* k_bytes_base = static_cast<uint8_t*>(d_k.data);
      auto* v_bytes_base = static_cast<uint8_t*>(d_v.data);

      // Strictly order copy_stream H2D block staging AFTER pe_scope completes on compute_stream so
      // stage_buf[0..1] (reusing pe_scope arena memory) NEVER clobbers live d_pw / d_pe_tbl!
      if (copy_streams[gpu_idx].valid() && pe_done[gpu_idx].valid()) {
        st = pe_done[gpu_idx].wait_on(copy_streams[gpu_idx]);
        if (!st) return st;
      }

      StagedBlock staged[2];
      if (depth > 0 && use_double_buf) {
        if (is_cancelled()) return Status::error("cancelled");
        staged[0] = stage_block_async(0, 0);
      }

      for (int32_t l = 0; l < depth; ++l) {
        if (is_cancelled()) return Status::error("cancelled");
        const int cur = use_double_buf ? (l & 1) : 0;
        if (use_double_buf) {
          const int nxt = cur ^ 1;
          if (l + 1 < depth) {
            if (l >= 1 && copy_streams[gpu_idx].valid()) {
              compute_done[gpu_idx][nxt].wait_on(copy_streams[gpu_idx]);
            }
            staged[nxt] = stage_block_async(l + 1, nxt);
          }
        } else {
          if (l >= 1 && copy_streams[gpu_idx].valid()) {
            compute_done[gpu_idx][0].wait_on(copy_streams[gpu_idx]);
          }
          staged[0] = stage_block_async(l, 0);
        }
        if (copy_streams[gpu_idx].valid()) {
          h2d_done[gpu_idx][cur].wait_on(compute_stream);
        }

        const auto& blk = staged[cur];

        // 3a. Attention branch: chunked norm1 -> qkv -> deinterleave into [N, H, Dh] Q/K/V,
        //     then full-sequence 2D RoPE + Tensor Core FlashAttention -> proj -> residual add.
        for (int32_t p0 = 0; p0 < num_patches; p0 += qkv_chunk) {
          const int32_t cp = std::min<int32_t>(qkv_chunk, num_patches - p0);
          TensorView h_c = TensorView::make_contiguous(
              hidden_bytes_base + static_cast<size_t>(p0) * row_bytes_d, {cp, D}, DType::BF16,
              MemorySpace::Device, dev_id);
          TensorView norm_c = TensorView::make_contiguous(d_scratch_nd.data, {cp, D}, DType::BF16,
                                                          MemorySpace::Device, dev_id);
          TensorView qkv_c = TensorView::make_contiguous(attn_ws_ptr, {cp, 3 * D}, DType::BF16,
                                                         MemorySpace::Device, dev_id);
          st = kernels::vit::vit_layernorm_bf16(h_c, blk.norm1_w, blk.norm1_b, norm_c,
                                                vcfg.rms_norm_eps, cstream);
          if (!st) return st;
          st = kernels::vit::vit_linear_bf16(norm_c, blk.qkv_w, blk.qkv_b, qkv_c, true, cstream);
          if (!st) return st;
          st = deinterleave_qkv_device_async(
              qkv_c.data, q_bytes_base + static_cast<size_t>(p0) * row_bytes_d,
              k_bytes_base + static_cast<size_t>(p0) * row_bytes_d,
              v_bytes_base + static_cast<size_t>(p0) * row_bytes_d, cp, D, arena.device_id(),
              cstream);
          if (!st) return st;
        }
        st = kernels::vit::vit_rotary_2d_bf16(d_q, d_k, d_grid, d_cos_sin, cstream);
        if (!st) return st;
        st = kernels::vit::vit_varlen_flash_attn_bf16(d_q, d_k, d_v, d_cu, sub_max_seqlen,
                                                      d_scratch_nd, softmax_scale, true,
                                                      attn_ws_ptr, attn_ws_bytes, cstream);
        if (!st) return st;
        // d_q is dead after attention; reuse d_q_flat [N, D] for attn.proj output!
        st = kernels::vit::vit_linear_bf16(d_scratch_nd, blk.proj_w, blk.proj_b, d_q_flat, true,
                                           cstream);
        if (!st) return st;
        // Residual add 1: d_hidden += attn_proj_out
        st = add_bf16_inplace_async(cublas_handles[gpu_idx], d_hidden.data, d_q_flat.data,
                                    hidden_numel, arena.device_id(), cstream);
        if (!st) return st;

        // 3b. Chunked MLP branch: hidden = hidden + fc2(gelu_tanh(fc1(norm2(hidden))))
        //     Reuses d_scratch_nd for norm2 chunk and branch_slab for mlp_up + mlp_out chunks.
        for (int32_t p0 = 0; p0 < num_patches; p0 += kProjChunk) {
          const int32_t cp = std::min<int32_t>(kProjChunk, num_patches - p0);
          TensorView h_c = TensorView::make_contiguous(
              hidden_bytes_base + static_cast<size_t>(p0) * row_bytes_d, {cp, D}, DType::BF16,
              MemorySpace::Device, dev_id);
          TensorView norm_c = TensorView::make_contiguous(d_scratch_nd.data, {cp, D}, DType::BF16,
                                                          MemorySpace::Device, dev_id);
          TensorView mlp_up_c = TensorView::make_contiguous(branch_slab, {cp, I}, DType::BF16,
                                                            MemorySpace::Device, dev_id);
          TensorView mlp_out_c = TensorView::make_contiguous(
              branch_slab + mlp_up_c_b, {cp, D}, DType::BF16, MemorySpace::Device, dev_id);
          st = kernels::vit::vit_layernorm_bf16(h_c, blk.norm2_w, blk.norm2_b, norm_c,
                                                vcfg.rms_norm_eps, cstream);
          if (!st) return st;
          st = kernels::vit::vit_linear_bf16(norm_c, blk.fc1_w, blk.fc1_b, mlp_up_c, true, cstream);
          if (!st) return st;
          st = kernels::vit::vit_gelu_tanh_bf16(mlp_up_c, mlp_up_c, cstream);
          if (!st) return st;
          st = kernels::vit::vit_linear_bf16(mlp_up_c, blk.fc2_w, blk.fc2_b, mlp_out_c, true,
                                             cstream);
          if (!st) return st;
          st = add_bf16_inplace_async(cublas_handles[gpu_idx], h_c.data, mlp_out_c.data,
                                      static_cast<int64_t>(cp) * static_cast<int64_t>(D),
                                      arena.device_id(), cstream);
          if (!st) return st;
        }

        if (copy_streams[gpu_idx].valid()) {
          compute_done[gpu_idx][cur].record(compute_stream);
        }
        // Keep at most 1 ViT layer in flight on GPU when cancellation is enabled so mid-ViT
        // abort drains in < 150ms while next layer's H2D staging still overlaps 100% on copy_stream!
        if (cancel_flag != nullptr && (num_patches >= 512 || (l & 3) == 3)) {
          if (copy_streams[gpu_idx].valid() && compute_done[gpu_idx][cur].valid()) {
            st = compute_done[gpu_idx][cur].synchronize();
          } else {
            st = compute_stream.synchronize();
          }
          if (!st) return st;
          if (is_cancelled()) return Status::error("cancelled");
        }
      }
      // Ensure copy_stream finished before reclaiming stage_buf for merger workspace
      if (copy_streams[gpu_idx].valid()) {
        st = copy_streams[gpu_idx].synchronize();
        if (!st) return st;
      }
    }

    if (is_cancelled()) return Status::error("cancelled");

    // 4. Spatial 2x2 Merger (pre-shuffle LayerNorm -> [-1, 4608] -> fc1+GELU -> fc2 -> [N/4, 2048]).
    //    Allocates only this slice's output inside `m_scope` and copies directly to host so
    //    multi-image turns never hold all output embeddings in GPU Arena during ViT blocks!
    {
      ArenaScope m_scope(arena);
      TensorView d_sub_out = arena.alloc_tensor({n_llm_tokens, vcfg.out_hidden_size}, DType::BF16);
      const size_t merger_buf =
          ((static_cast<size_t>(num_patches) * static_cast<size_t>(D) * 2ULL) + 255ULL) & ~255ULL;
      const size_t ws_bytes = std::max<size_t>(16ULL * 1024 * 1024, 2ULL * merger_buf + 4096ULL);
      void* ws_ptr = arena.alloc(ws_bytes, 256);
      if (d_sub_out.empty() || !ws_ptr) {
        return Status::error("VisionStreamer: GPU Arena exhausted for Spatial Merger workspace");
      }
      TensorView mnw = copy_entry_to_arena(merger_norm_w, arena, cstream, out_h2d_ms);
      TensorView mnb = copy_entry_to_arena(merger_norm_b, arena, cstream, out_h2d_ms);
      TensorView mf1w = copy_entry_to_arena(merger_fc1_w, arena, cstream, out_h2d_ms);
      TensorView mf1b = copy_entry_to_arena(merger_fc1_b, arena, cstream, out_h2d_ms);
      TensorView mf2w = copy_entry_to_arena(merger_fc2_w, arena, cstream, out_h2d_ms);
      TensorView mf2b = copy_entry_to_arena(merger_fc2_b, arena, cstream, out_h2d_ms);
      st = kernels::vit::vit_spatial_merger_bf16(d_hidden, mnw, mnb, mf1w, mf1b, mf2w, mf2b,
                                                 vcfg.spatial_merge_size, d_sub_out, ws_ptr,
                                                 ws_bytes, cstream);
      if (!st) return st;
      st = cuda_memcpy_async(h_out_llm_tokens, d_sub_out.data, d_sub_out.nbytes(),
                             MemorySpace::Host, MemorySpace::Device, cstream);
      if (!st) return st;
    }

    stream_guard.armed = false;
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
    impl_->has_weights = false;
    return Status::ok();
  }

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
  if (cuda_get_device_count(dev_count).is_ok() && dev_count >= 1) {
    const int n_dev = std::min(dev_count, 2);
    for (int g = 0; g < n_dev; ++g) {
      impl_->copy_streams[g].create(g, false);
      impl_->pe_done[g].create(g, false);
      for (int s = 0; s < 2; ++s) {
        impl_->h2d_done[g][s].create(g, false);
        impl_->compute_done[g][s].create(g, false);
      }
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
      cudaSetDevice(g);
      cublasHandle_t h = nullptr;
      if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS) {
        impl_->cublas_handles[g] = reinterpret_cast<void*>(h);
      }
#endif
    }
  }

  impl_->has_weights = true;
  return Status::ok();
}

void VisionStreamer::shutdown() {
  if (!impl_) return;
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
  for (int g = 0; g < 2; ++g) {
    if (impl_->cublas_handles[g]) {
      cudaSetDevice(g);
      cublasDestroy(reinterpret_cast<cublasHandle_t>(impl_->cublas_handles[g]));
      impl_->cublas_handles[g] = nullptr;
    }
  }
#endif
  if (impl_->pinned_pool && impl_->vit_weights_pinned.host_ptr) {
    impl_->pinned_pool->free(impl_->vit_weights_pinned.host_ptr);
    impl_->vit_weights_pinned = {};
  }
  impl_.reset();
}

Status VisionStreamer::encode_to_host(const host::PreparedVisionBatch& batch,
                                      DeviceArena* gpu_arenas[2],
                                      CudaStream* streams[2],
                                      comm::DualGpuComm&,
                                      std::vector<uint16_t>& out_host_bf16,
                                      double& out_encode_ms,
                                      double& out_stream_h2d_ms,
                                      const std::atomic<bool>* cancel_flag) {
  out_host_bf16.clear();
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

  auto is_cancelled = [&]() -> bool {
    return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
  };
  if (is_cancelled()) return Status::error("cancelled");

  struct RestoreDeviceGuard {
    int dev_id;
    ~RestoreDeviceGuard() {
      if (dev_id >= 0) (void)cuda_set_device(dev_id);
    }
  } restore_dev{streams[0]->device_id()};

  const auto t0 = std::chrono::steady_clock::now();
  const auto& vcfg = impl_->model_cfg.vision;
  const int32_t head_dim = vcfg.hidden_size / std::max<int32_t>(1, vcfg.num_heads);

  std::vector<uint16_t> cos_sin_all;
  build_vit_2d_rope_table(batch.grid_thw, head_dim, vcfg.spatial_merge_size, cos_sin_all);

  const int32_t total_items = static_cast<int32_t>(batch.grid_thw.size() / 3);
  const int32_t total_patches = static_cast<int32_t>(batch.patches_bf16.shape[0]);
  const int32_t patch_dim = static_cast<int32_t>(batch.patches_bf16.shape[1]);
  const int32_t merge_area = vcfg.spatial_merge_size * vcfg.spatial_merge_size;
  const size_t tok_elems = static_cast<size_t>(vcfg.out_hidden_size);
  const size_t tok_bytes = tok_elems * sizeof(uint16_t);

  // Write encoded LLM visual embeddings directly into caller's host vector (ZERO GPU Arena
  // output cliff on >=11 tiled 4K/8K images and ZERO redundant H2D+D2H round-trips!).
  out_host_bf16.resize(static_cast<size_t>(batch.total_llm_visual_tokens) * tok_elems);

  // Balanced DP=2 zero-comm parallel split when batch has >= 2 frames/items (videos & multi-image).
  // Uses Longest-Processing-Time (LPT) partitioning by seq_len^2 AND sub-batching capped at
  // <= 12,288 patches per GPU slice so even 12+ simultaneous 4K/8K screenshots never exhaust Arena!
  const int32_t num_seqs = static_cast<int32_t>(batch.cu_seqlens.size()) - 1;
  if (num_seqs >= 2 && total_items >= 1) {
    std::vector<int32_t> all_frame_grids;
    all_frame_grids.reserve(static_cast<size_t>(num_seqs) * 3ULL);
    for (int32_t i = 0; i < total_items; ++i) {
      for (int32_t t = 0; t < batch.grid_thw[static_cast<size_t>(i * 3)]; ++t) {
        all_frame_grids.push_back(1);
        all_frame_grids.push_back(batch.grid_thw[static_cast<size_t>(i * 3 + 1)]);
        all_frame_grids.push_back(batch.grid_thw[static_cast<size_t>(i * 3 + 2)]);
      }
    }

    // LPT greedy bin-packing over O(L^2) attention work
    std::vector<int32_t> order(static_cast<size_t>(num_seqs));
    for (int32_t s = 0; s < num_seqs; ++s) order[static_cast<size_t>(s)] = s;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      const int32_t la = batch.cu_seqlens[static_cast<size_t>(a + 1)] -
                         batch.cu_seqlens[static_cast<size_t>(a)];
      const int32_t lb = batch.cu_seqlens[static_cast<size_t>(b + 1)] -
                         batch.cu_seqlens[static_cast<size_t>(b)];
      return la > lb;
    });

    std::vector<int32_t> gpu_seqs[2];
    uint64_t gpu_work[2] = {0, 0};
    for (int32_t s : order) {
      const uint64_t len = static_cast<uint64_t>(batch.cu_seqlens[static_cast<size_t>(s + 1)] -
                                                 batch.cu_seqlens[static_cast<size_t>(s)]);
      const uint64_t w = len * len;
      const int target_g = (gpu_work[1] <= gpu_work[0]) ? 1 : 0;
      gpu_seqs[target_g].push_back(s);
      gpu_work[target_g] += w;
    }
    for (int g = 0; g < 2; ++g) {
      std::sort(gpu_seqs[g].begin(), gpu_seqs[g].end());
    }

    const uint8_t* base_patches = static_cast<const uint8_t*>(batch.patches_bf16.data);
    const size_t patch_stride_bytes = static_cast<size_t>(patch_dim) * 2ULL;
    const size_t cs_stride_elems = 2ULL * static_cast<size_t>(head_dim);
    constexpr int32_t kMaxSubBatchPatches = 12288;

    Status st_gpu[2];
    double h2d_gpu[2] = {0.0, 0.0};
    auto run_gpu_subbatches = [&](int g) {
      const auto& seqs = gpu_seqs[g];
      size_t idx = 0;
      while (idx < seqs.size()) {
        if (is_cancelled()) {
          st_gpu[g] = Status::error("cancelled");
          return;
        }
        std::vector<int32_t> sub_seqs;
        std::vector<int32_t> sub_cu;
        sub_cu.push_back(0);
        int32_t sub_patches = 0;
        int32_t sub_max_seq = 0;
        while (idx < seqs.size()) {
          const int32_t s = seqs[idx];
          const int32_t len = batch.cu_seqlens[static_cast<size_t>(s + 1)] -
                              batch.cu_seqlens[static_cast<size_t>(s)];
          if (!sub_seqs.empty() && sub_patches + len > kMaxSubBatchPatches) break;
          sub_seqs.push_back(s);
          sub_patches += len;
          if (len > sub_max_seq) sub_max_seq = len;
          sub_cu.push_back(sub_patches);
          ++idx;
        }
        const int32_t sub_vis_toks = sub_patches / merge_area;
        std::vector<uint8_t> sub_packed(static_cast<size_t>(sub_patches) * patch_stride_bytes);
        std::vector<uint16_t> sub_cs(static_cast<size_t>(sub_patches) * cs_stride_elems);
        std::vector<int32_t> sub_grid;
        sub_grid.reserve(sub_seqs.size() * 3ULL);
        size_t p_cur = 0;
        for (int32_t s : sub_seqs) {
          const int32_t p0 = batch.cu_seqlens[static_cast<size_t>(s)];
          const int32_t p1 = batch.cu_seqlens[static_cast<size_t>(s + 1)];
          const size_t len = static_cast<size_t>(p1 - p0);
          std::memcpy(sub_packed.data() + p_cur * patch_stride_bytes,
                      base_patches + static_cast<size_t>(p0) * patch_stride_bytes,
                      len * patch_stride_bytes);
          std::memcpy(sub_cs.data() + p_cur * cs_stride_elems,
                      cos_sin_all.data() + static_cast<size_t>(p0) * cs_stride_elems,
                      len * cs_stride_elems * sizeof(uint16_t));
          sub_grid.push_back(all_frame_grids[static_cast<size_t>(s * 3)]);
          sub_grid.push_back(all_frame_grids[static_cast<size_t>(s * 3 + 1)]);
          sub_grid.push_back(all_frame_grids[static_cast<size_t>(s * 3 + 2)]);
          p_cur += len;
        }

        std::vector<uint16_t> sub_out(static_cast<size_t>(sub_vis_toks) * tok_elems);
        Status st = impl_->run_vit_slice_on_gpu(
            g, sub_packed.data(), MemorySpace::Host, sub_patches, sub_grid, sub_cu, sub_max_seq,
            sub_cs, *gpu_arenas[g], *streams[g], sub_out.data(), h2d_gpu[g], cancel_flag);
        if (!st) {
          st_gpu[g] = st;
          return;
        }

        // Scatter this sub-batch directly into disjoint slices of out_host_bf16
        size_t local_tok_off = 0;
        for (int32_t s : sub_seqs) {
          const size_t orig_tok_off =
              static_cast<size_t>(batch.cu_seqlens[static_cast<size_t>(s)] / merge_area);
          const size_t seq_toks =
              static_cast<size_t>((batch.cu_seqlens[static_cast<size_t>(s + 1)] -
                                   batch.cu_seqlens[static_cast<size_t>(s)]) /
                                  merge_area);
          std::memcpy(out_host_bf16.data() + orig_tok_off * tok_elems,
                      sub_out.data() + local_tok_off * tok_elems, seq_toks * tok_bytes);
          local_tok_off += seq_toks;
        }
      }
    };

    std::thread t0_worker([&]() { run_gpu_subbatches(0); });
    std::thread t1_worker([&]() { run_gpu_subbatches(1); });
    t0_worker.join();
    t1_worker.join();
    if (!st_gpu[0]) {
      out_host_bf16.clear();
      return st_gpu[0];
    }
    if (!st_gpu[1]) {
      out_host_bf16.clear();
      return st_gpu[1];
    }
    out_stream_h2d_ms = std::max(h2d_gpu[0], h2d_gpu[1]);
  } else {
    const MemorySpace patch_space =
        (batch.patches_bf16.mem_space == MemorySpace::PinnedHost) ? MemorySpace::PinnedHost
                                                                  : MemorySpace::Host;
    // Prefer cooler GPU 1 for single-image ViT encodes (GPU 0 carries host/sampling overhead)
    Status st = impl_->run_vit_slice_on_gpu(
        1, batch.patches_bf16.data, patch_space, total_patches, batch.grid_thw, batch.cu_seqlens,
        batch.max_seqlen, cos_sin_all, *gpu_arenas[1], *streams[1], out_host_bf16.data(),
        out_stream_h2d_ms, cancel_flag);
    if (!st) {
      out_host_bf16.clear();
      return st;
    }
  }

  out_encode_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return Status::ok();
}

Status VisionStreamer::encode(const host::PreparedVisionBatch& batch,
                              DeviceArena* gpu_arenas[2],
                              CudaStream* streams[2],
                              comm::DualGpuComm& comm,
                              TensorView& out_llm_embeddings_gpu0,
                              TensorView& out_llm_embeddings_gpu1,
                              double& out_encode_ms,
                              double& out_stream_h2d_ms) {
  out_encode_ms = 0.0;
  out_stream_h2d_ms = 0.0;
  if (!impl_) return Status::error("VisionStreamer not initialized");
  if (batch.patches_bf16.empty() || batch.total_llm_visual_tokens == 0) return Status::ok();

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<uint16_t> ordered_out;
  Status st = encode_to_host(batch, gpu_arenas, streams, comm, ordered_out, out_encode_ms,
                             out_stream_h2d_ms, nullptr);
  if (!st) return st;

  const auto& vcfg = impl_->model_cfg.vision;
  out_llm_embeddings_gpu0 = gpu_arenas[0]->alloc_tensor(
      {batch.total_llm_visual_tokens, vcfg.out_hidden_size}, DType::BF16);
  out_llm_embeddings_gpu1 = gpu_arenas[1]->alloc_tensor(
      {batch.total_llm_visual_tokens, vcfg.out_hidden_size}, DType::BF16);
  if (out_llm_embeddings_gpu0.empty() || out_llm_embeddings_gpu1.empty()) {
    return Status::error("VisionStreamer: failed to allocate output visual embeddings");
  }

  const size_t nbytes = ordered_out.size() * sizeof(uint16_t);
  cuda_set_device(streams[0]->device_id());
  Status mst = cuda_memcpy_async(out_llm_embeddings_gpu0.data, ordered_out.data(), nbytes,
                                 MemorySpace::Device, MemorySpace::Host,
                                 streams[0]->native_handle());
  if (!mst) return mst;
  mst = streams[0]->synchronize();
  if (!mst) return mst;

  cuda_set_device(streams[1]->device_id());
  mst = cuda_memcpy_async(out_llm_embeddings_gpu1.data, ordered_out.data(), nbytes,
                          MemorySpace::Device, MemorySpace::Host, streams[1]->native_handle());
  if (!mst) return mst;
  mst = streams[1]->synchronize();
  if (!mst) return mst;

  cuda_set_device(streams[0]->device_id());

  out_encode_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return Status::ok();
}

uint64_t VisionStreamer::pinned_ram_bytes() const {
  return (impl_ && impl_->vit_weights_pinned.host_ptr) ? impl_->vit_weights_pinned.nbytes : 0;
}

}  // namespace ait::runtime
