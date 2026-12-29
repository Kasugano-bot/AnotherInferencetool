#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ait/config.h"
#include "ait/pack_format.h"
#include "ait/telemetry.h"
#include "ait/tensor.h"

namespace ait::host {

// ===========================================================================
// 1. Async NVMe O_DIRECT / io_uring Batch Reader
//    REAL implementation in: src/core/io_uring_reader.cpp (owned by @repo-core)
//    Used by EngramTable (NVMe BF16 mode) and RadixPrefixCache (L2 NVMe store).
// ===========================================================================
struct AsyncReadRequest {
  int fd = -1;
  uint64_t file_offset = 0;  // Must be 4096-byte aligned when O_DIRECT is active
  void* dst_buf = nullptr;   // Must be 4096-byte aligned when O_DIRECT is active
  uint32_t nbytes = 0;       // Must be multiple of 4096 when O_DIRECT is active
  uint64_t user_tag = 0;
};

struct AsyncReadCompletion {
  uint64_t user_tag = 0;
  int32_t result_bytes = 0;  // >= 0 on success, -errno on failure
};

struct IoUringStats {
  uint64_t total_reads = 0;
  uint64_t total_bytes = 0;
  double avg_read_us = 0.0;
  bool using_io_uring = false;
  bool using_o_direct = false;
};

class IoUringReader {
 public:
  IoUringReader() = default;
  ~IoUringReader();
  IoUringReader(const IoUringReader&) = delete;
  IoUringReader& operator=(const IoUringReader&) = delete;

  Status init(uint32_t queue_depth = 256);
  void shutdown();

  // Open a file read-only with O_DIRECT (automatically falls back to cached fd if unsupported).
  static Status open_file(const std::string& path, bool prefer_o_direct, int& out_fd, bool& used_o_direct);
  static void close_file(int fd);

  // Allocate/free 4096-byte page-aligned host buffers required for O_DIRECT.
  static void* alloc_aligned(size_t nbytes, size_t alignment = 4096);
  static void free_aligned(void* ptr);

  // Submit a batch of random/sequential reads and wait for all completions.
  Status submit_and_wait(const AsyncReadRequest* reqs,
                         size_t count,
                         std::vector<AsyncReadCompletion>& completions_out);

  IoUringStats stats() const;
  bool is_initialized() const { return initialized_; }

 private:
  struct Impl;
  Impl* impl_ = nullptr;
  bool initialized_ = false;
};

// ===========================================================================
// 2. Layer-1 (0-indexed) PLE / Engram Async Lookup Table (RAM FP8 / NVMe BF16)
//    Checkpoint key: model.language_model.layers.1.ple.*
//    Implemented in: src/host/engram_table.cpp (owned by @runtime-host)
// ===========================================================================
struct EngramLookupStats {
  uint64_t total_lookups = 0;
  uint64_t ram_cache_hits = 0;
  uint64_t nvme_reads = 0;
  double avg_lookup_us = 0.0;
  double cache_hit_rate = 1.0;
};

class EngramTable {
 public:
  EngramTable();
  ~EngramTable();
  EngramTable(const EngramTable&) = delete;
  EngramTable& operator=(const EngramTable&) = delete;

  Status init(const ModelConfig& model_cfg,
              const RuntimeConfig& rt_cfg,
              const PackLoader& pack,
              PinnedHostPool& pinned_pool);
  void shutdown();

  // Launch asynchronous 16-head N-gram hash lookup during GPU Layer 0 execution.
  // Writes dequantized/summed BF16 embedding [num_tokens, 2048] into pinned_out_bf16.
  // Returns an opaque ticket ID passed to wait_ready() before Layer 1 PLE runs.
  uint64_t prefetch_async(const int32_t* context_tokens,
                          int32_t total_len,
                          int32_t query_start_pos,
                          int32_t num_query_tokens,
                          void* pinned_out_bf16);

  // Block until the asynchronous prefetch ticket completes (called right before Layer 1).
  Status wait_ready(uint64_t ticket);

  EngramLookupStats stats() const;
  uint64_t ram_usage_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ===========================================================================
// 3. QSA 256K Hot/Cold KV Tier Manager (Tier-0 GPU Hot Pool + Tier-1 RAM Archive)
//    Implemented in: src/host/kv_tier_mgr.cpp (owned by @runtime-host)
// ===========================================================================
struct KvTierStats {
  uint64_t total_block_lookups = 0;
  uint64_t hot_hits = 0;
  uint64_t cold_fetches = 0;
  uint64_t evictions = 0;
  double hot_hit_rate = 1.0;
  double avg_miss_fetch_us = 0.0;
};

class KvTierManager {
 public:
  KvTierManager();
  ~KvTierManager();
  KvTierManager(const KvTierManager&) = delete;
  KvTierManager& operator=(const KvTierManager&) = delete;

  Status init(const ModelConfig& model_cfg,
              const RuntimeConfig& rt_cfg,
              PinnedHostPool& pinned_pool);
  void shutdown();

  // Mirror newly appended KV blocks into Tier-1 Pinned RAM Cold Archive (async D2H).
  Status archive_blocks_async(int32_t gpu_id,
                              int32_t qsa_layer_idx,
                              int32_t first_block_id,
                              int32_t num_blocks,
                              const void* d_k_src,
                              const void* d_v_src,
                              void* copy_stream);

  // Resolve Cold misses reported by qsa_indexer_topk:
  // Evicts LRU slots from GPU Hot Pool, launches async H2D copies from Pinned RAM,
  // and updates device block_table before qsa_sparse_decode_attn executes.
  Status resolve_and_fetch_misses(int32_t gpu_id,
                                  int32_t qsa_layer_idx,
                                  const int32_t* h_miss_block_ids,
                                  int32_t num_misses,
                                  int32_t* d_block_table,
                                  void* d_hot_k_pool,
                                  void* d_hot_v_pool,
                                  void* copy_stream);

  void reset_sequence(int32_t seq_slot = 0);
  KvTierStats stats() const;
  uint64_t cold_ram_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ===========================================================================
// 4. Two-Tier Radix Prefix & State Snapshot Cache (Tier-1 RAM + Tier-2 NVMe)
//    Stores 30L DeltaNet FP32 states (~63 MB) + 10L QSA KV/Indexer blocks.
//    Implemented in: src/host/prefix_cache.cpp (owned by @runtime-host)
// ===========================================================================
struct PrefixMatchResult {
  uint64_t snapshot_id = 0;
  int32_t matched_tokens = 0;
  bool from_nvme = false;
  double restore_ms = 0.0;
};

struct RadixCacheStats {
  uint64_t lookups = 0;
  uint64_t hits = 0;
  uint64_t l1_ram_bytes = 0;
  uint64_t l2_nvme_bytes = 0;
  double hit_rate = 0.0;
  uint64_t snapshot_count = 0;  // Includes pending writes.
  uint64_t trie_nodes = 0;      // Excludes the permanent root.
};

// Keep both buffers alive through the last GPU upload, even after LRU eviction.
struct RadixSnapshot {
  std::shared_ptr<const std::vector<uint8_t>> deltanet;
  std::shared_ptr<const std::vector<uint8_t>> qsa_kv;
};

class RadixPrefixCache {
 public:
  RadixPrefixCache();
  ~RadixPrefixCache();
  RadixPrefixCache(const RadixPrefixCache&) = delete;
  RadixPrefixCache& operator=(const RadixPrefixCache&) = delete;

  Status init(const ModelConfig& model_cfg,
              const RuntimeConfig& rt_cfg);
  void shutdown();

  // Find longest cached prefix matching token_ids[0..len).
  PrefixMatchResult lookup(const int32_t* token_ids, int32_t len) const;

  // Share L1 buffers or load and verify bounded payloads from NVMe.
  Status acquire_snapshot(uint64_t snapshot_id, size_t max_dn_bytes, size_t max_qsa_bytes,
                          RadixSnapshot& out);

  // Restore cached 30L DeltaNet states + 10L QSA KV/Indexer blocks from RAM/NVMe.
  Status restore_snapshot(uint64_t snapshot_id,
                          void* deltanet_states_buf,
                          size_t deltanet_bytes,
                          void* qsa_kv_buf,
                          size_t qsa_kv_bytes);

  // Persist a prefix state snapshot into Tier-1 RAM (and asynchronously flush to Tier-2 NVMe).
  Status insert_snapshot(const int32_t* token_ids,
                         int32_t len,
                         const void* deltanet_states_buf,
                         size_t deltanet_bytes,
                         const void* qsa_kv_buf,
                         size_t qsa_kv_bytes);

  // Transfer ownership directly from the snapshot packer.
  Status insert_snapshot(const int32_t* token_ids, int32_t len,
                         std::vector<uint8_t>&& deltanet, std::vector<uint8_t>&& qsa_kv,
                         uint64_t* inserted_id = nullptr);

  RadixCacheStats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ===========================================================================
// 5. Native Multimodal Vision Preprocessor (JPEG/PNG + FFmpeg 2fps Video)
//    Implemented in: src/host/vision_preproc.cpp (owned by @runtime-host)
// ===========================================================================
struct MediaInput {
  enum class Kind : uint8_t { ImageBytes, ImageFile, VideoBytes, VideoFile };
  Kind kind = Kind::ImageBytes;
  std::string path_or_mime;
  std::vector<uint8_t> raw_bytes;
  float video_fps = 2.0f;
  int32_t max_frames = 64;
};

struct PreparedVisionBatch {
  // Non-owning view into BF16 patch tensor [total_patches, C * temporal_patch * patch_h * patch_w].
  // Points into `patches_bf16_owned` when produced by VisionPreprocessor::preprocess(), or into
  // caller-managed memory when populated externally.
  TensorView patches_bf16;
  // Thread-safe pageable host backing storage for `patches_bf16` (zero cudaHostAlloc overhead).
  std::vector<uint16_t> patches_bf16_owned;
  // Grid dimensions per media item: [num_items, 3] (T_grid, H_grid, W_grid)
  std::vector<int32_t> grid_thw;
  // Optional per-tile text labels when an ultra-high-res (>4K/8K) image is auto-tiled
  std::vector<std::string> tile_labels;
  // Exact video frame-pair midpoint timestamps (seconds) in video reading order
  std::vector<std::vector<double>> video_pair_timestamps;
  // Variable-length sequence boundaries for FlashAttention
  std::vector<int32_t> cu_seqlens;
  int32_t max_seqlen = 0;
  int32_t total_llm_visual_tokens = 0;
  double decode_preproc_ms = 0.0;

  PreparedVisionBatch() = default;
  PreparedVisionBatch(const PreparedVisionBatch& o)
      : patches_bf16(o.patches_bf16),
        patches_bf16_owned(o.patches_bf16_owned),
        grid_thw(o.grid_thw),
        tile_labels(o.tile_labels),
        video_pair_timestamps(o.video_pair_timestamps),
        cu_seqlens(o.cu_seqlens),
        max_seqlen(o.max_seqlen),
        total_llm_visual_tokens(o.total_llm_visual_tokens),
        decode_preproc_ms(o.decode_preproc_ms) {
    if (!patches_bf16_owned.empty() && o.patches_bf16.data == o.patches_bf16_owned.data()) {
      patches_bf16.data = patches_bf16_owned.data();
    }
  }
  PreparedVisionBatch& operator=(const PreparedVisionBatch& o) {
    if (this == &o) return *this;
    const bool owned_view =
        (!o.patches_bf16_owned.empty() && o.patches_bf16.data == o.patches_bf16_owned.data());
    patches_bf16 = o.patches_bf16;
    patches_bf16_owned = o.patches_bf16_owned;
    grid_thw = o.grid_thw;
    tile_labels = o.tile_labels;
    video_pair_timestamps = o.video_pair_timestamps;
    cu_seqlens = o.cu_seqlens;
    max_seqlen = o.max_seqlen;
    total_llm_visual_tokens = o.total_llm_visual_tokens;
    decode_preproc_ms = o.decode_preproc_ms;
    if (owned_view) patches_bf16.data = patches_bf16_owned.data();
    return *this;
  }
  PreparedVisionBatch(PreparedVisionBatch&& o) noexcept { *this = std::move(o); }
  PreparedVisionBatch& operator=(PreparedVisionBatch&& o) noexcept {
    if (this == &o) return *this;
    const bool owned_view =
        (!o.patches_bf16_owned.empty() && o.patches_bf16.data == o.patches_bf16_owned.data());
    patches_bf16 = o.patches_bf16;
    patches_bf16_owned = std::move(o.patches_bf16_owned);
    grid_thw = std::move(o.grid_thw);
    tile_labels = std::move(o.tile_labels);
    video_pair_timestamps = std::move(o.video_pair_timestamps);
    cu_seqlens = std::move(o.cu_seqlens);
    max_seqlen = o.max_seqlen;
    total_llm_visual_tokens = o.total_llm_visual_tokens;
    decode_preproc_ms = o.decode_preproc_ms;
    if (owned_view) patches_bf16.data = patches_bf16_owned.data();
    return *this;
  }
};

class VisionPreprocessor {
 public:
  VisionPreprocessor();
  ~VisionPreprocessor();
  VisionPreprocessor(const VisionPreprocessor&) = delete;
  VisionPreprocessor& operator=(const VisionPreprocessor&) = delete;

  Status init(const VisionConfig& vision_cfg, PinnedHostPool& pinned_pool);
  void shutdown();

  Status preprocess(const std::vector<MediaInput>& inputs, PreparedVisionBatch& out);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ===========================================================================
// 6. Real-Time Hardware & Inference Telemetry Collector (NVML + /proc + Engine)
//    Implemented in: src/host/telemetry_collector.cpp (owned by @runtime-host)
// ===========================================================================
class TelemetryCollector {
 public:
  TelemetryCollector();
  ~TelemetryCollector();
  TelemetryCollector(const TelemetryCollector&) = delete;
  TelemetryCollector& operator=(const TelemetryCollector&) = delete;

  Status start(const ModelConfig& model_cfg, const RuntimeConfig& rt_cfg);
  void stop();

  // Thread-safe atomic updates called by ModelRunner / Server / Host subsystems.
  void update_engine_state(const EngineTelemetry& engine);
  void update_engine_optimizations(const EngineOptimizations& opt);
  void update_vram_breakdown(int gpu_id, const GpuVramBreakdown& breakdown);
  void update_ram_breakdown(const HostRamBreakdown& breakdown);
  void update_inference_metrics(const InferenceTelemetry& inf);
  void update_tier_metrics(const TierTelemetry& tiers);

  // Returns latest lock-free TelemetrySnapshot for /api/telemetry & SSE stream.
  TelemetrySnapshot snapshot() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ait::host
