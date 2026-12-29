#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ait/comm.h"
#include "ait/config.h"
#include "ait/host.h"
#include "ait/kernels.h"
#include "ait/pack_format.h"
#include "ait/tensor.h"

namespace ait::runtime {

struct GenerationRequest {
  std::string request_id;
  std::vector<int32_t> prompt_tokens;
  std::vector<host::MediaInput> media_inputs;
  // Optional pre-decoded/patchified multimodal data computed on HTTP worker thread
  // so VisionPreprocessor never runs twice or blocks the GPU scheduler thread.
  std::vector<uint16_t> precomputed_patches_bf16;
  int32_t precomputed_patch_dim = 0;
  std::vector<int32_t> precomputed_grid_thw;
  std::vector<int32_t> precomputed_cu_seqlens;
  int32_t precomputed_max_seqlen = 0;
  int32_t precomputed_total_vis_tokens = 0;
  double precomputed_preproc_ms = 0.0;

  kernels::ops::SamplingParams sampling;
  uint32_t max_new_tokens = 2048;
  std::vector<int32_t> stop_token_ids;
  bool stream = true;

  // Per-request optional overrides (-1 = use server default; 0 = disabled).
  int32_t mtp_steps_override = -1;
  // Cold prefill benchmarks must neither consume nor populate shared snapshots.
  bool use_prefix_cache = true;
  // Optional hard thinking token cap (>0 forces closing </think> once reached).
  int32_t thinking_budget_tokens = 0;

  // Millisecond-level cancellation controls:
  // `cancel_flag` can be set asynchronously by any thread; `cancel_check` (if set) is
  // polled every ~50ms on the caller thread inside ModelRunner::generate() (e.g. TCP poll).
  std::shared_ptr<std::atomic<bool>> cancel_flag;
  std::function<bool()> cancel_check;
  // Explicit seeds make stochastic MTP's draft/rejection RNG sequence observable.
  bool explicit_seed = false;
};

struct ActiveSlotInfo {
  int32_t slot_id = 0;
  std::string phase;  // "free" | "queued" | "prefilling" | "decoding"
  std::string request_id;
  uint32_t prompt_tokens = 0;
  uint32_t prefill_pos = 0;
  uint32_t generated_tokens = 0;
  uint32_t max_new_tokens = 0;
  double elapsed_ms = 0.0;
  bool stream = false;
};

struct CancelAllResult {
  uint32_t cancelled_active = 0;
  uint32_t cancelled_queued = 0;
  uint32_t active_requests_after = 0;
  uint32_t queued_requests_after = 0;
};

struct StreamedToken {
  int32_t token_id = 0;
  bool is_finished = false;
  std::string finish_reason;  // "stop" | "length" | "tool_calls"
  double ttft_ms = 0.0;
  double prefill_tps = 0.0;
  double decode_tps = 0.0;
  double raw_tps_no_mtp = 0.0;
  double mtp_accept_rate = 0.0;
  uint32_t prefix_cache_hit_tokens = 0;
  double qsa_hot_hit_rate = 1.0;
  double vit_encode_ms = 0.0;
};

using TokenCallback = std::function<bool(const StreamedToken& tok)>;

// Streams lossless BF16 27-layer Vision Tower weights from Tier-1 Pinned RAM into
// GPU0/GPU1 shared DeviceArena (mutually exclusive with Prefill) and releases immediately.
class VisionStreamer {
 public:
  VisionStreamer();
  ~VisionStreamer();
  VisionStreamer(const VisionStreamer&) = delete;
  VisionStreamer& operator=(const VisionStreamer&) = delete;

  Status init(const ModelConfig& model_cfg,
              const PackLoader& pack,
              PinnedHostPool& pinned_pool);
  void shutdown();

  // Encodes prepared image/video patches using DP=2 (multi-frame/video) or TP=2 (single large image).
  // Allocates temporary weights & activations inside gpu_arenas[0..1] via ArenaScope (0 resident VRAM).
  Status encode(const host::PreparedVisionBatch& batch,
                DeviceArena* gpu_arenas[2],
                CudaStream* streams[2],
                comm::DualGpuComm& comm,
                TensorView& out_llm_embeddings_gpu0,
                TensorView& out_llm_embeddings_gpu1,
                double& out_encode_ms,
                double& out_stream_h2d_ms);

  Status encode_to_host(const host::PreparedVisionBatch& batch,
                        DeviceArena* gpu_arenas[2],
                        CudaStream* streams[2],
                        comm::DualGpuComm& comm,
                        std::vector<uint16_t>& out_host_bf16,
                        double& out_encode_ms,
                        double& out_stream_h2d_ms,
                        const std::atomic<bool>* cancel_flag = nullptr);

  uint64_t pinned_ram_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Native Multi-Token Prediction (MTP) speculative draft & verify coordinator (K=0..5 adaptive).
class MtpScheduler {
 public:
  MtpScheduler();
  ~MtpScheduler();

  Status init(const ModelConfig& model_cfg, const RuntimeConfig& rt_cfg);
  uint32_t active_steps() const;
  void record_acceptance(uint32_t proposed, uint32_t accepted);
  double acceptance_rate() const;
  double avg_accepted_tokens() const;

  // Costs are scoped to a request. Zero means no steady-state sample yet.
  static uint32_t choose_adaptive_solo_k(uint32_t base_k,
                                         uint32_t decode_steps,
                                         double ema_acc,
                                         bool allow_boost_k5,
                                         double draft_ms = 0.0,
                                         double verify_ms = 0.0);
  static uint32_t choose_batched_k(uint32_t min_slot_k, int32_t batch_size,
                                   bool contains_greedy = false);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct RuntimeOptimizationPatch {
  bool set_frspec_enabled = false;
  bool frspec_enabled = false;
  bool set_suffix_spec = false;
  bool suffix_spec = true;
  bool set_suffix_burst = false;
  bool suffix_burst = true;
  bool set_int8_prefill = false;
  bool int8_prefill = true;
  bool set_deltanet_fast_scan = false;
  bool deltanet_fast_scan = true;
};

// End-to-end Dual RTX 3060 Qwen4-35B-A3B inference engine coordinator.
class ModelRunner {
 public:
  ModelRunner();
  ~ModelRunner();
  ModelRunner(const ModelRunner&) = delete;
  ModelRunner& operator=(const ModelRunner&) = delete;

  Status init(const RuntimeConfig& rt_cfg, host::TelemetryCollector* telemetry = nullptr);
  void shutdown();

  // Hot-swap dense_w4_gpu{0,1}.bin <-> dense_w8_gpu{0,1}.bin without reloading MoE experts.
  Status switch_profile(Profile new_profile,
                        KvMode new_kv_mode,
                        EngramMode new_engram_mode,
                        uint32_t new_mtp_steps,
                        double& reload_ms);

  // Zero-reload atomic runtime toggles for FR-Spec, SuffixDecoding, INT8 prefill, DeltaNet fast scan.
  EngineOptimizations runtime_optimizations() const;
  Status update_optimizations(const RuntimeOptimizationPatch& patch,
                              EngineOptimizations& out_current);

  Status generate(const GenerationRequest& req, const TokenCallback& on_token);
  Status run_benchmark(const BenchmarkRequest& req, BenchmarkResult& out);

  // Immediately cancel all queued and active inference requests and wait briefly for slot drain.
  CancelAllResult cancel_all_requests();
  // Snapshot per-slot scheduler visibility for /api/requests & diagnostics.
  std::vector<ActiveSlotInfo> active_slots_snapshot() const;

  const ModelConfig& model_config() const;
  const RuntimeConfig& runtime_config() const;
  bool is_ready() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ait::runtime
