#include "ait/runtime.h"
#include "frspec_vocab.h"
#include "suffix_drafter.h"
#include "../host/engram_ext.h"
#include "../host/kv_tier_ext.h"
#include "../host/mrope_utils.h"
#include "../host/paged_block_allocator.h"
#include "../host/prefill_checkpoints.h"
#include "../host/telemetry_ext.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <iomanip>
#include <iostream>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace ait::runtime {

namespace {

Status alloc_device_bytes(int device_id, size_t nbytes, void*& out_ptr) {
  out_ptr = nullptr;
  if (nbytes == 0) return Status::ok();
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
  auto st = cuda_set_device(device_id);
  if (!st) return st;
  cudaError_t err = cudaMalloc(&out_ptr, nbytes);
  if (err != cudaSuccess) {
    out_ptr = nullptr;
    return Status::error(std::string("cudaMalloc(") + std::to_string(nbytes) +
                         ") failed on GPU " + std::to_string(device_id) + ": " +
                         cudaGetErrorString(err));
  }
  return Status::ok();
#else
  (void)device_id;
  if (posix_memalign(&out_ptr, 256, nbytes) != 0) {
    out_ptr = nullptr;
    return Status::error("Host fallback alloc_device_bytes failed");
  }
  std::memset(out_ptr, 0, nbytes);
  return Status::ok();
#endif
}

void free_device_bytes(int device_id, void*& ptr) {
  if (!ptr) return;
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
  cudaSetDevice(device_id);
  cudaFree(ptr);
#else
  (void)device_id;
  std::free(ptr);
#endif
  ptr = nullptr;
}

Status memset_device_byte(int device_id, void* ptr, int value, size_t nbytes, void* stream) {
  if (!ptr || nbytes == 0) return Status::ok();
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
  cudaSetDevice(device_id);
  cudaError_t err = cudaMemsetAsync(ptr, value, nbytes, reinterpret_cast<cudaStream_t>(stream));
  if (err != cudaSuccess) {
    return Status::error(std::string("cudaMemsetAsync failed: ") + cudaGetErrorString(err));
  }
  return Status::ok();
#else
  (void)device_id;
  (void)stream;
  std::memset(ptr, value, nbytes);
  return Status::ok();
#endif
}

Status memset_device_zero(int device_id, void* ptr, size_t nbytes, void* stream) {
  return memset_device_byte(device_id, ptr, 0, nbytes, stream);
}

// 2D strided device-to-device copy for de-interleaving [T, 640] -> q_i [T, 512] + k_i [T, 128].
Status memcpy_2d_device_async(void* dst,
                              size_t dpitch,
                              const void* src,
                              size_t spitch,
                              size_t width_bytes,
                              size_t height,
                              int device_id,
                              void* stream) {
  if (width_bytes == 0 || height == 0) return Status::ok();
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
  auto st = cuda_set_device(device_id);
  if (!st) return st;
  cudaError_t err = cudaMemcpy2DAsync(dst, dpitch, src, spitch, width_bytes, height,
                                      cudaMemcpyDeviceToDevice,
                                      reinterpret_cast<cudaStream_t>(stream));
  if (err != cudaSuccess) {
    return Status::error(std::string("cudaMemcpy2DAsync failed: ") + cudaGetErrorString(err));
  }
  return Status::ok();
#else
  (void)device_id;
  (void)stream;
  auto* d = static_cast<uint8_t*>(dst);
  const auto* s = static_cast<const uint8_t*>(src);
  for (size_t r = 0; r < height; ++r) {
    std::memcpy(d + r * dpitch, s + r * spitch, width_bytes);
  }
  return Status::ok();
#endif
}

// Persistent per-GPU worker thread so GPU 0 & GPU 1 launch dual-GPU kernels in lockstep.
class GpuWorker {
 public:
  GpuWorker() = default;
  ~GpuWorker() { stop(); }

  void start(int gpu_id) {
    stop();
    gpu_id_ = gpu_id;
    stop_flag_ = false;
    thread_ = std::thread([this]() { loop(); });
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_flag_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
  }

  void submit(std::function<Status()> fn) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      task_ = std::move(fn);
      done_ = false;
      has_task_ = true;
    }
    cv_.notify_one();
  }

  Status wait() {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this]() { return done_; });
    return last_status_;
  }

 private:
  void loop() {
    cuda_set_device(gpu_id_);
    while (true) {
      std::function<Status()> fn;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this]() { return stop_flag_ || has_task_; });
        if (stop_flag_ && !has_task_) break;
        fn = std::move(task_);
        has_task_ = false;
      }
      Status st = fn ? fn() : Status::ok();
      {
        std::lock_guard<std::mutex> lock(mu_);
        last_status_ = std::move(st);
        done_ = true;
      }
      done_cv_.notify_one();
    }
  }

  int gpu_id_ = 0;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::function<Status()> task_;
  Status last_status_;
  bool has_task_ = false;
  bool done_ = true;
  bool stop_flag_ = false;
  std::thread thread_;
};

// CPU synchronization gate so GPU 0 completes Engram prefetch wait on host BEFORE
// either GPU 0 or GPU 1 issues async H2D on its copy_stream.
struct HostSyncGate {
  std::mutex mu;
  std::condition_variable cv;
  bool ready = false;
  Status status = Status::ok();

  void complete(Status st) {
    {
      std::lock_guard<std::mutex> lock(mu);
      if (!ready) {
        status = std::move(st);
        ready = true;
      }
    }
    cv.notify_all();
  }

  Status wait() {
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [this]() { return ready; });
    return status;
  }
};

struct HostSyncGateGuard {
  HostSyncGate* gate = nullptr;
  bool active = false;
  void dismiss() { active = false; }
  ~HostSyncGateGuard() {
    if (active && gate) {
      gate->complete(Status::error("GPU 0 exited before HostSyncGate completion"));
    }
  }
};

struct LayerDeviceWeights {
  HyperConnectionDesc attn_hc;
  HyperConnectionDesc mlp_hc;

  QuantLinearDesc dn_in_qkv;
  QuantLinearDesc dn_in_z;
  QuantLinearDesc dn_in_a;
  QuantLinearDesc dn_in_b;
  QuantLinearDesc dn_out_proj;
  TensorView dn_conv1d;
  TensorView dn_a_log;
  TensorView dn_dt_bias;
  TensorView dn_norm;

  QuantLinearDesc qsa_q_proj;
  QuantLinearDesc qsa_k_proj;
  QuantLinearDesc qsa_v_proj;
  QuantLinearDesc qsa_o_proj;
  QuantLinearDesc qsa_index_qk_proj;
  TensorView qsa_q_norm;
  TensorView qsa_k_norm;
  TensorView qsa_idx_q_norm;
  TensorView qsa_idx_k_norm;

  MarlinMoeLayerWeights moe;
};

struct PleDeviceWeights {
  QuantLinearDesc key_proj;
  QuantLinearDesc value_proj;
  TensorView conv1d;
  TensorView norm_query;
  TensorView norm_key;
  TensorView norm_conv;
};

struct MtpDeviceWeights {
  TensorView pre_fc_norm_embedding;
  TensorView pre_fc_norm_hidden;
  QuantLinearDesc fc_embedding;
  QuantLinearDesc fc_hidden;
  LayerDeviceWeights layer0;
  HyperConnectionDesc hc_mixer;
  bool available = false;
};

struct QsaRadixSnapHeader {
  uint32_t magic = 0x51534133U;  // "QSA3" (includes profile + engram_mode + kv_mode)
  uint32_t kv_mode = 0;
  uint32_t profile = 0;
  uint32_t engram_mode = 0;
  int32_t seq_len = 0;
  int32_t num_blocks = 0;
  int32_t num_layers = 0;
  int32_t num_gpus = 2;
};

// Snapshot memory is owned by the caller. Drain pending DMA even when a
// later copy or a KV manager operation fails before the final fence.
template <MemorySpace Destination>
struct SnapshotCopies {
  static constexpr bool upload = Destination == MemorySpace::Device;
  const CudaStream& stream;
  Status status;
  bool finished = false;
  // Mirror only tensor bytes, never host headers, padding or block tables.
  const uint8_t* host_base = nullptr;
  uint8_t* device_base = nullptr;
  size_t resident = 0;

  void mirror(const uint8_t* host, void* device, size_t offset, size_t capacity) {
    resident = (device && capacity > offset) ? capacity - offset : 0;
    host_base = host;
    device_base = resident ? static_cast<uint8_t*>(device) + offset : nullptr;
  }

  explicit SnapshotCopies(const CudaStream& s) : stream(s) {}
  ~SnapshotCopies() {
    if (!finished) (void)stream.synchronize();
  }

  void copy(void* dst, const void* src, size_t bytes) {
    if (!status || bytes == 0) return;
    if (resident) {
      const auto* host = static_cast<const uint8_t*>(upload ? src : dst);
      const size_t offset = static_cast<size_t>(host - host_base);
      if (offset < resident) {
        const size_t n = std::min(bytes, resident - offset);
        auto* cached = device_base + offset;
        status = cuda_memcpy_async(upload ? dst : cached, upload ? cached : src, n,
                                   MemorySpace::Device, MemorySpace::Device, stream.native_handle());
        if (!status) return;
        if constexpr (upload) {
          if (n == bytes) return;
          // For large snapshots transfer just the uncached suffix from RAM.
          dst = static_cast<uint8_t*>(dst) + n;
          src = host + n;
          bytes -= n;
        }
      }
    }
    status = cuda_memcpy_async(dst, src, bytes, Destination,
                               upload ? MemorySpace::Host : MemorySpace::Device,
                               stream.native_handle());
  }

  void runs(void* dst, const void* src, const int32_t* ids, int32_t count, size_t bytes) {
    if (!bytes) return;
    for (int32_t i = 0; i < count && status;) {
      const int32_t slot = ids[i];
      if (slot < 0) {
        // On download a missing hot block is filled from the cold pool below.
        if (upload) status = Status::error("Missing snapshot destination slot");
        ++i;
        continue;
      }
      int32_t n = 1;
      while (i + n < count && ids[i + n] == slot + n) ++n;
      copy(static_cast<uint8_t*>(dst) + (upload ? slot : i) * bytes,
           static_cast<const uint8_t*>(src) + (upload ? i : slot) * bytes, n * bytes);
      i += n;
    }
  }

  Status finish() {
    auto drained = stream.synchronize();
    finished = true;
    return status ? drained : status;
  }
};

struct StageTimingAccum {
  uint64_t calls = 0;
  uint64_t tokens = 0;
  double wall_ms = 0.0;
  double host_dispatch_ms = 0.0;
  double engram_host_wait_ms = 0.0;
  double gpu_total_ms = 0.0;
  double h2d_ms = 0.0;
  double ple_gpu_ms = 0.0;
  double hc4_ms = 0.0;
  double deltanet_ms = 0.0;
  double qsa_indexer_ms = 0.0;
  double moe_ms = 0.0;
  double allreduce_ms = 0.0;
  double lm_head_ms = 0.0;
};

struct RequestTimingReport {
  StageTimingAccum prefill;
  StageTimingAccum decode;
  double mtp_save_ms = 0.0;
  double mtp_draft_ms = 0.0;
  double mtp_verify_sample_ms = 0.0;
  double mtp_rollback_replay_ms = 0.0;
  double mtp_cache_sync_ms = 0.0;
  double sampling_ms = 0.0;
  double decode_total_wall_ms = 0.0;
  uint64_t generated_tokens = 0;
  uint64_t mtp_draft_steps = 0;
  uint64_t mtp_rollbacks = 0;

  void reset() { *this = RequestTimingReport{}; }
};

TensorView make_entry_view(const PackTensorEntry& e,
                           void* shard_payload_base,
                           int device_id) {
  if (!shard_payload_base || e.offset < kPackPageAlignment) return TensorView{};
  const uint64_t rel = e.offset - kPackPageAlignment;
  TensorView v;
  v.data = static_cast<uint8_t*>(shard_payload_base) + rel;
  v.dtype = e.dtype;
  v.mem_space = MemorySpace::Device;
  v.device_id = static_cast<int8_t>(device_id);
  v.ndim = static_cast<uint8_t>(std::min<size_t>(e.shape.size(), 5));
  for (uint8_t i = 0; i < v.ndim; ++i) v.shape[i] = e.shape[i];
  int64_t stride = 1;
  for (int i = static_cast<int>(v.ndim) - 1; i >= 0; --i) {
    v.strides[i] = stride;
    stride *= v.shape[i];
  }
  return v;
}

void attach_quant_field(QuantLinearDesc& desc, const PackTensorEntry& e, const TensorView& v) {
  const std::string& n = e.name;
  const bool is_scale =
      (n.find(".scales") != std::string::npos || n.find("_scales") != std::string::npos);
  const bool is_zero =
      (n.find(".qzeros") != std::string::npos || n.find("_qzeros") != std::string::npos);
  const bool is_bias = (n.size() >= 5 && n.substr(n.size() - 5) == ".bias");

  if (is_scale) {
    desc.scales = v;
    if (e.group_size != 0) desc.group_size = e.group_size;
  } else if (is_zero) {
    desc.qzeros = v;
  } else if (is_bias) {
    desc.bias = v;
  } else {
    desc.qweight = v;
    desc.scheme = e.quant_scheme;
    if (e.group_size != 0) desc.group_size = e.group_size;
    if (e.shape.size() >= 2) {
      if (e.quant_scheme == QuantScheme::MarlinW4A16_G128 ||
          e.quant_scheme == QuantScheme::MarlinW4A16_G64) {
        desc.in_features = static_cast<int32_t>(e.shape[0] * 16);
        desc.out_features = static_cast<int32_t>(e.shape[1] / 2);
      } else {
        desc.out_features = static_cast<int32_t>(e.shape[0]);
        desc.in_features = static_cast<int32_t>(e.shape[1]);
      }
    }
  }
}

bool contains(const std::string& haystack, const char* needle) {
  return haystack.find(needle) != std::string::npos;
}

struct PendingRequest {
  GenerationRequest req;
  std::chrono::steady_clock::time_point enqueue_time;
  uint32_t bypass_count = 0;

  std::mutex mu;
  std::condition_variable cv;
  std::deque<StreamedToken> token_queue;
  bool done = false;
  Status final_status = Status::ok();
  std::atomic<bool> cancelled{false};
  std::shared_ptr<std::atomic<bool>> external_cancel;

  bool is_cancelled() const {
    return cancelled.load(std::memory_order_relaxed) ||
           (external_cancel && external_cancel->load(std::memory_order_relaxed));
  }

  void push_token(const StreamedToken& tok) {
    {
      std::lock_guard<std::mutex> lock(mu);
      token_queue.push_back(tok);
    }
    cv.notify_one();
  }

  void finish(Status st) {
    {
      std::lock_guard<std::mutex> lock(mu);
      if (!done) {
        final_status = std::move(st);
        done = true;
      }
    }
    cv.notify_all();
  }
};

// When a full image would exceed the GPU budget, keep only changed
// blocks on device and reuse the immutable part of this radix snapshot.
struct PromptPrefix {
  uint64_t id = 0;
  int32_t length = 0;
  int32_t blocks = 0;
};

struct SlotState {
  int32_t slot_id = 0;
  enum class Phase : uint8_t { Free = 0, Prefilling = 1, Decoding = 2 };
  Phase phase = Phase::Free;

  std::shared_ptr<PendingRequest> req;
  std::chrono::steady_clock::time_point admit_time;
  std::chrono::steady_clock::time_point first_tok_time;

  std::vector<int32_t> context;
  std::vector<int32_t> radix_key_tokens;
  std::shared_ptr<const std::vector<uint16_t>> restored_logits;
  int32_t restored_argmax = -1;
  PromptPrefix prompt_prefix;
  host::IdlePrompt idle_prompt;
  host::IdlePrompt parked_prompt;
  bool reuse_prefix_blocks = false;
  int32_t prompt_len = 0;
  int32_t prefill_pos = 0;
  std::vector<int32_t> snapshot_targets;
  size_t next_snapshot_idx = 0;
  int32_t prefix_hit_tokens = 0;

  std::vector<int32_t> prompt_pos_3xT;
  int32_t mrope_delta = 0;
  std::vector<uint16_t> h_vis_embeddings;
  size_t vis_cursor = 0;
  size_t mtp_vis_cursor = 0;
  double vit_encode_ms = 0.0;
  double vit_h2d_ms = 0.0;

  int32_t qsa_seq_len = 0;
  int32_t mtp_seq_len = 0;
  bool mtp_full_synced = false;
  bool mtp_ready_for_draft = false;
  double mtp_ema_acc = 0.65;
  double draft_ms = 0.0;
  double verify_ms = 0.0;
  uint64_t proposed_drafts = 0;
  uint64_t accepted_drafts = 0;

  // Phase 2/3: Per-slot CPU SuffixDecoding + Burst Verify state & telemetry (zero GPU VRAM)
  SlotSuffixIndex suffix_index;
  SuffixSlotFeedback suffix_feedback{};
  uint64_t suffix_steps = 0;
  uint64_t suffix_tier1_steps = 0;
  uint64_t suffix_tier2_steps = 0;
  uint64_t suffix_proposed = 0;
  uint64_t suffix_accepted = 0;
  uint64_t suffix_burst_steps = 0;
  uint64_t suffix_burst_proposed = 0;
  uint64_t suffix_burst_accepted = 0;
  uint32_t suffix_max_k_used = 0;
  double suffix_lookup_us_sum = 0.0;

  double acceptance_rate() const {
    return proposed_drafts ? static_cast<double>(accepted_drafts) / proposed_drafts : 0.0;
  }

  void record_drafts(uint32_t proposed, uint32_t accepted) {
    if (!proposed) return;
    proposed_drafts += proposed;
    accepted_drafts += accepted;
    const double step_acc = static_cast<double>(accepted) / proposed;
    mtp_ema_acc = 0.25 * step_acc + 0.75 * mtp_ema_acc;
  }

  int32_t last_tok = 0;
  uint32_t generated_count = 0;
  uint32_t decode_steps = 0;
  uint32_t peak_batch_size = 1;
  std::string final_finish_reason;
  double ttft_ms = 0.0;
  double prefill_tps = 0.0;
  bool initialized = false;
  bool in_thinking = false;
  int32_t thinking_tokens_generated = 0;
  std::unordered_map<int32_t, int32_t> generated_tok_counts;
  std::vector<int32_t> prompt_unique_tokens;
  std::unordered_set<int32_t> prompt_unique_set;

  void clear_for_free() {
    phase = Phase::Free;
    req.reset();
    context.clear();
    radix_key_tokens.clear();
    restored_logits.reset();
    restored_argmax = -1;
    prompt_prefix = {};
    idle_prompt = {};
    parked_prompt = {};
    reuse_prefix_blocks = false;
    prompt_len = 0;
    prefill_pos = 0;
    snapshot_targets.clear();
    next_snapshot_idx = 0;
    prefix_hit_tokens = 0;
    prompt_pos_3xT.clear();
    mrope_delta = 0;
    h_vis_embeddings.clear();
    vis_cursor = 0;
    mtp_vis_cursor = 0;
    vit_encode_ms = 0.0;
    vit_h2d_ms = 0.0;
    qsa_seq_len = 0;
    mtp_seq_len = 0;
    mtp_full_synced = false;
    mtp_ready_for_draft = false;
    mtp_ema_acc = 0.65;
    draft_ms = verify_ms = 0.0;
    proposed_drafts = accepted_drafts = 0;
    suffix_index.clear();
    suffix_feedback = {};
    suffix_steps = suffix_tier1_steps = suffix_tier2_steps = 0;
    suffix_proposed = suffix_accepted = 0;
    suffix_burst_steps = suffix_burst_proposed = suffix_burst_accepted = 0;
    suffix_max_k_used = 0;
    suffix_lookup_us_sum = 0.0;
    last_tok = 0;
    generated_count = 0;
    decode_steps = 0;
    peak_batch_size = 1;
    final_finish_reason.clear();
    ttft_ms = 0.0;
    prefill_tps = 0.0;
    initialized = false;
    in_thinking = false;
    thinking_tokens_generated = 0;
    generated_tok_counts.clear();
    prompt_unique_tokens.clear();
    prompt_unique_set.clear();
  }
};

}  // namespace

struct ModelRunner::Impl {
  static constexpr int32_t kMaxSlots = static_cast<int32_t>(RuntimeConfig::kMaxSupportedBatchSize);
  static constexpr int32_t kMaxMtpVerifyM = 6;  // Supports adaptive MTP K=0..5 (verify M=1..6)
  static constexpr int32_t kMaxSoloVerifyM =
      kernels::kMaxSoloOrderRows;  // Supports Graph SuffixDecoding verify up to K=15 (M=16)
  static constexpr int32_t kMaxBurstVerifyM =
      SuffixDraftConfig::kMaxBurstDraft + 1;  // Supports TC Burst SuffixDecoding up to K=63 (M=64)
  static constexpr int32_t kMaxBatchedMtpSlots = 4;  // Batched MTP supported for B=2..4
  static constexpr int32_t kMaxBatchedMtpK = 3;      // B=2 -> K<=3 (M<=8); B=3,4 -> K<=2 (M<=12)
  static constexpr int32_t kMaxDecodeM =
      (kMaxSlots > kMaxSoloVerifyM) ? kMaxSlots : kMaxSoloVerifyM;  // Supports Batched B=1..16
  static constexpr int32_t kMaxSoloGraphSlots = 4;  // Solo B=1 graphs kept lean on slots 0..3
  static constexpr size_t kNumSoloDecodeGraphs = 9;   // 0:M1_gs, 1..6:M1..6, 7:M8, 8:M16
  static constexpr size_t kSharedWsBytes = 64ULL * 1024 * 1024;

  enum class BurstTcMode : uint8_t {
    Auto = 0,  // INT8-TC at M >= int8_min_m (default 64) + FP16-acc TC below threshold
    Fp32 = 1,  // FP32-acc TC GEMM + FP32-acc grouped MoE
    Fp16 = 2,  // FP16-acc TC GEMM + FP16-acc grouped MoE
    Int8 = 3,  // INT8-TC W8A8/W4A8 + W4A8 grouped MoE at M >= int8_min_m
  };

  struct BurstVerifyPolicy {
    BurstTcMode tc_mode = BurstTcMode::Fp16;  // Empirically fastest on Dual 3060 (+8-12% over INT8, 100% SHA-256)
    int32_t int8_min_m = 64;
    bool dn_chunkwise = false;  // Keep bit-exact sequential DeltaNet recurrence matching K=0
    bool qsa_prefill = true;    // cuBLAS/2Q TC FlashAttention-2 (+1.5-2.5%, 100% SHA-256 at <=2K & >2K!)
  };
  BurstVerifyPolicy burst_pol;

  struct VerifyReplayBuffers {
    TensorView d_engram;
    TensorView verify_ple_hc_in;
    TensorView d_h39_verify;
    std::vector<TensorView> dn_qkv;
    std::vector<TensorView> dn_z;
    std::vector<TensorView> dn_a;
    std::vector<TensorView> dn_b;
    std::vector<TensorView> qsa_idx_k;
  };

  static constexpr int32_t solo_decode_graph_index(int32_t num_tokens, bool greedy_shards) {
    if (greedy_shards && num_tokens == 1) return 0;
    if (num_tokens >= 1 && num_tokens <= kMaxMtpVerifyM) return num_tokens;
    if (num_tokens == 8) return 7;
    if (num_tokens == 16) return 8;
    return -1;
  }

  static constexpr bool is_batched_graph_size(int32_t b) {
    return (b >= 2 && b <= kernels::kDecodeTileRows) || b == 12 || b == 16;
  }

  ModelConfig model_cfg;
  RuntimeConfig rt_cfg;
  host::TelemetryCollector* telemetry = nullptr;
  std::atomic<bool> ready{false};
  bool has_pack = false;
  bool verbose_log = false;
  bool profile_timing = false;
  RequestTimingReport req_timing;

  void log_diag(const char* tag, const std::string& msg, bool force = false) const {
    if (!force && !verbose_log) return;
    ait::log_diag_line(tag, msg);
  }

  int32_t max_slots = kMaxSlots;
  int32_t max_blocks_per_slot = 65536;
  host::SharedPagedBlockAllocator block_allocator;

  // Maintenance & continuous-batching scheduler synchronization
  std::mutex maint_mu;  // Serializes switch_profile() and shutdown()
  std::mutex sched_mu;
  std::condition_variable sched_cv;
  std::condition_variable pause_cv;
  std::condition_variable cancel_drain_cv;
  std::deque<std::shared_ptr<PendingRequest>> pending_queue;
  bool stop_scheduler = false;
  bool pause_requested = false;
  bool scheduler_paused = false;
  std::thread scheduler_thread;

  std::array<SlotState, kMaxSlots> slots;
  std::array<std::shared_ptr<PendingRequest>, kMaxSlots> active_slot_reqs;
  std::array<ActiveSlotInfo, kMaxSlots> slot_snapshots;
  int32_t next_prefill_rr = 0;

  std::atomic<uint32_t> active_requests{0};
  std::atomic<uint32_t> active_batch_size{0};
  std::atomic<uint32_t> queued_requests{0};

  PackLoader pack;
  PinnedHostPool pinned_pool;
  comm::DualGpuComm comm;
  host::EngramTable engram;
  host::KvTierManager kv_tier;
  host::RadixPrefixCache radix_cache;
  uint64_t resident_snapshot_id = 0;  // Published by the scheduler after both streams drain.
  static constexpr size_t kPrefixBytes = 64ULL << 20;
  static constexpr size_t kColdStageBytes = 88ULL << 20;
  // One recurrent state occupies ~31 MiB. A long prompt stores only
  // its mutable suffix alongside the state, sharing the immutable radix
  // snapshot. Four 48 MiB images leave more room for the active KV pool.
  static constexpr size_t kPromptBytes = 48ULL << 20;
  static constexpr size_t kMaxPromptImages = 4;
  // Published only after both replicas are saved. A slot keeps its own
  // shared reference to logits if another prompt replaces the entry.
  struct HotPrompt {
    std::vector<int32_t> key;
    std::shared_ptr<const std::vector<uint16_t>> logits;
    int32_t mtp_length = 0;
    PromptPrefix prefix;
    // Raw greedy token, prior to request-specific thinking budget overrides.
    int32_t argmax = -1;
    // Valid only from the last solo completion to the very next admission.
    bool in_place = false;
  };
  std::array<HotPrompt, kMaxPromptImages> hot_prompts{};
  // Never promote these entries into the LRU. Their immutable blocks are
  // borrowed from the idle allocator. Every overwrite must be accounted for.
  host::IdlePrompt last_idle_prompt;
  // Slot zero alone may retain tier mappings while the allocator is idle.
  // No physical IDs are reserved. A miss must drop them before any writes.
  std::vector<int32_t> idle_hot_phys;
  host::VisionPreprocessor vision_preproc;
  VisionStreamer vision_streamer;
  MtpScheduler mtp;
  SuffixDrafter suffix_drafter;

  // Thread-safe Host LRU Cache for Vision Embeddings (max 64 items / 256 MiB):
  // Multi-turn Codex / DeepSeek Harness screenshot sessions reuse historical image embeddings
  // in 0.0 ms without re-running the 27-layer ViT!
  struct VisionCacheKey {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    uint64_t byte_len = 0;
    uint8_t kind = 0;
    uint32_t fps_bits = 0;
    int32_t max_frames = 0;
    int64_t max_pixels = 0;
    bool operator==(const VisionCacheKey& o) const {
      return h1 == o.h1 && h2 == o.h2 && byte_len == o.byte_len && kind == o.kind &&
             fps_bits == o.fps_bits && max_frames == o.max_frames && max_pixels == o.max_pixels;
    }
  };
  struct VisionCacheKeyHash {
    size_t operator()(const VisionCacheKey& k) const {
      return static_cast<size_t>(k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ULL) ^ k.byte_len ^
                                 (static_cast<uint64_t>(k.kind) << 56));
    }
  };
  struct VisionCacheEntry {
    VisionCacheKey key;
    std::array<int32_t, 3> grid_thw = {0, 0, 0};
    std::vector<uint16_t> embeddings_bf16;
  };
  std::mutex vis_cache_mu;
  std::list<VisionCacheEntry> vis_cache_lru;
  std::unordered_map<VisionCacheKey, std::list<VisionCacheEntry>::iterator, VisionCacheKeyHash>
      vis_cache_map;
  size_t vis_cache_bytes = 0;
  static constexpr size_t kMaxVisCacheEntries = 64;
  static constexpr size_t kMaxVisCacheBytes = 256ULL * 1024 * 1024;

  VisionCacheKey make_vis_cache_key(const host::MediaInput& mi) const {
    VisionCacheKey k{};
    k.byte_len = mi.raw_bytes.size();
    k.kind = static_cast<uint8_t>(mi.kind);
    std::memcpy(&k.fps_bits, &mi.video_fps, sizeof(uint32_t));
    k.max_frames = mi.max_frames;
    const bool is_vid = (mi.kind == host::MediaInput::Kind::VideoBytes ||
                         mi.kind == host::MediaInput::Kind::VideoFile);
    k.max_pixels = is_vid ? std::min<int64_t>(model_cfg.vision.video_max_pixels, 4194304LL)
                          : std::min<int64_t>(model_cfg.vision.image_max_pixels, 3145728LL);
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    const uint8_t* p = mi.raw_bytes.data();
    const size_t n = mi.raw_bytes.size();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      uint64_t w = 0;
      std::memcpy(&w, p + i, 8);
      h1 = (h1 ^ w) * 1099511628211ULL;
      h2 = ((h2 << 7) | (h2 >> 57)) ^ (w * 0xbf58476d1ce4e5b9ULL);
    }
    for (; i < n; ++i) {
      h1 = (h1 ^ p[i]) * 1099511628211ULL;
      h2 = (h2 * 31ULL) ^ p[i];
    }
    k.h1 = h1;
    k.h2 = h2;
    return k;
  }

  bool vis_cache_lookup(const VisionCacheKey& k,
                        std::array<int32_t, 3>& out_grid,
                        std::vector<uint16_t>& out_emb) {
    std::lock_guard<std::mutex> lock(vis_cache_mu);
    auto it = vis_cache_map.find(k);
    if (it == vis_cache_map.end()) return false;
    vis_cache_lru.splice(vis_cache_lru.begin(), vis_cache_lru, it->second);
    out_grid = it->second->grid_thw;
    out_emb = it->second->embeddings_bf16;
    return true;
  }

  void vis_cache_insert(const VisionCacheKey& k,
                        const std::array<int32_t, 3>& grid,
                        std::vector<uint16_t> emb) {
    const size_t entry_bytes = emb.size() * sizeof(uint16_t);
    if (entry_bytes == 0 || entry_bytes > kMaxVisCacheBytes) return;
    std::lock_guard<std::mutex> lock(vis_cache_mu);
    auto it = vis_cache_map.find(k);
    if (it != vis_cache_map.end()) {
      vis_cache_bytes -= it->second->embeddings_bf16.size() * sizeof(uint16_t);
      vis_cache_lru.erase(it->second);
      vis_cache_map.erase(it);
    }
    while ((vis_cache_lru.size() >= kMaxVisCacheEntries ||
            vis_cache_bytes + entry_bytes > kMaxVisCacheBytes) &&
           !vis_cache_lru.empty()) {
      const auto& back = vis_cache_lru.back();
      vis_cache_bytes -= back.embeddings_bf16.size() * sizeof(uint16_t);
      vis_cache_map.erase(back.key);
      vis_cache_lru.pop_back();
    }
    vis_cache_lru.push_front(VisionCacheEntry{k, grid, std::move(emb)});
    vis_cache_map[k] = vis_cache_lru.begin();
    vis_cache_bytes += entry_bytes;
  }

  PinnedHostPool::Allocation host_embed_pinned;
  const uint16_t* embed_table_bf16 = nullptr;
  int32_t embed_vocab_size = 0;
  std::array<const void*, 2> uva_embed_dev_ptr = {nullptr, nullptr};

  // Device/pinned control block for zero-host-sync K-step MTP draft loop (1 single H2D copy!)
  struct MtpDraftDeviceCtrl {
    int32_t tok_seq[kMaxMtpVerifyM + 1] = {};      // [0]=seed_tok (H2D); [1..K] written on-GPU!
    int32_t pos_steps[kMaxMtpVerifyM * 3] = {};    // [step*3 + 0..2]
    int32_t cache_pos_steps[kMaxMtpVerifyM] = {};  // [step]
    int32_t seq_len_steps[kMaxMtpVerifyM] = {};    // [step]
    kernels::ops::DeviceSamplingCtrl samp_steps[kMaxMtpVerifyM] = {};
    kernels::ops::DevicePenaltyCtrl pen_ctrl{};
  };

  // Device/pinned control block for zero-intermediate-sync Batched MTP Draft (B=2..4, K<=3)
  struct BatchedMtpDraftCtrl {
    static constexpr int32_t kMaxFinPosInts = 2 * 3 * kMaxBatchedMtpSlots * (kMaxBatchedMtpK + 1);
    int32_t tok_seq[(kMaxBatchedMtpK + 1) * kMaxBatchedMtpSlots] = {};  // [step * B + b]
    kernels::ops::DeviceSamplingCtrl samp[kMaxBatchedMtpK * kMaxBatchedMtpSlots] = {};
    int32_t step_metas[kMaxBatchedMtpK * 4 * kMaxSlots] = {};           // [step][4 * kMaxSlots]
    int32_t fin_pos[kMaxFinPosInts] = {};                               // [main_pos | mtp_pos]
  };

  // Pinned staging for stochastic CPU SuffixDecoding Dirac draft distribution (p_draft(t)=1.0)
  struct SuffixDraftDistStage {
    int32_t ids[kMaxBurstVerifyM * kernels::ops::kMaxSamplingDistK] = {};
    float probs[kMaxBurstVerifyM * kernels::ops::kMaxSamplingDistK] = {};
    int32_t lens[kMaxBurstVerifyM] = {};
  };

  PinnedHostPool::Allocation h_hc_stage;
  PinnedHostPool::Allocation h_engram_stage;
  PinnedHostPool::Allocation h_pos_stage;
  PinnedHostPool::Allocation h_tok_out_stage;
  PinnedHostPool::Allocation h_greedy_shards;
  PinnedHostPool::Allocation h_dyn_pos_stage;       // [0]=main_sp, [1]=main_sl, [2]=mtp_sp, [3]=mtp_sl
  PinnedHostPool::Allocation h_mtp_ctrl_stage;      // MtpDraftDeviceCtrl for zero-sync K-step MTP draft
  PinnedHostPool::Allocation h_bmtp_ctrl_stage;     // BatchedMtpDraftCtrl for B=2..4 batched draft
  PinnedHostPool::Allocation h_suffix_dist_stage;   // SuffixDraftDistStage for lossless stochastic rejection
  PinnedHostPool::Allocation h_batched_meta_stage;  // [0..15]=slot_ids, [16..31]=sp, [32..47]=sl, [48..63]=delta
  PinnedHostPool::Allocation h_bt_shadow;           // [max_slots * max_blocks_per_slot] int32 race-free shadow
  PinnedHostPool::Allocation h_pen_ids_stage;       // [kMaxPenaltyTokens + kPenaltyExtraSlots] int32
  PinnedHostPool::Allocation h_pen_cnts_stage;      // [kMaxPenaltyTokens + kPenaltyExtraSlots] int32
  static constexpr int32_t kMaxPenaltyTokens = 32768;
  static constexpr int32_t kPenaltyExtraSlots = 4096;  // Covers up to K=63 burst (64 * 63 = 4032)

  struct QsaTailBackup {
    void* tail_bf16 = nullptr;
    size_t tail_bf16_bytes = 0;
    void* tail_pos = nullptr;
    size_t tail_pos_bytes = 0;
    int32_t tail_len = 0;
    int32_t seq_len = 0;
  };

  // Fixed-address Decode & MTP scratch workspace carved ONCE from the bottom of DeviceArena
  // (0.00 GiB extra VRAM!) so CUDA Graphs bind permanent device pointers for BOTH B=1 (M=1..5)
  // and Batched B=2..4!
  struct DecodeScratch {
    bool allocated = false;
    void* ws = nullptr;
    size_t ws_bytes = 0;

    // Device-resident dynamic position scalars for B=1 Decode/MTP CUDA Graphs
    int32_t* d_dyn_start_pos = nullptr;
    int32_t* d_dyn_seq_len = nullptr;
    int32_t* d_mtp_dyn_start_pos = nullptr;
    int32_t* d_mtp_dyn_seq_len = nullptr;

    // Device-resident per-step batched metadata block (4 * kMaxSlots contiguous int32s, 1-copy H2D!)
    int32_t* d_batched_meta = nullptr;
    int32_t* d_slot_ids = nullptr;              // [kMaxSlots]
    int32_t* d_start_pos_per_slot = nullptr;    // [kMaxSlots]
    int32_t* d_seq_len_per_slot = nullptr;      // [kMaxSlots]
    int32_t* d_mrope_delta_per_slot = nullptr;  // [kMaxSlots]

    // Fixed main 40-layer decode scratch (max M = kMaxDecodeM = 5)
    TensorView d_hc;
    TensorView d_hc_ple;
    TensorView d_x;
    TensorView d_inj;
    TensorView d_pos;
    TensorView d_partial;
    TensorView d_engram;
    TensorView d_topk_ids;
    TensorView d_topk_w;

    TensorView d_dn_qkv;
    TensorView d_dn_z;
    TensorView d_dn_a;
    TensorView d_dn_b;
    TensorView d_dn_out;

    TensorView d_qgate;
    TensorView d_q;
    TensorView d_gate;
    TensorView d_k;
    TensorView d_v;
    TensorView d_idx_qk;
    TensorView d_idx_q;
    TensorView d_idx_k;
    TensorView d_attn_out;
    TensorView d_sel;
    TensorView d_miss;
    TensorView d_miss_cnt;

    TensorView d_final;
    TensorView d_local_logits;
    TensorView d_logits;
    TensorView d_h39_pool;    // [kMaxSlots, HC_DIM] per-slot last pre-mixer H_39
    TensorView d_h39_verify;  // [kMaxDecodeM, HC_DIM]

    // Fixed MTP draft & sync scratch
    TensorView d_mtp_h_cur;
    TensorView d_mtp_emb;
    TensorView d_mtp_hc;
    TensorView d_mtp_h_in;
    TensorView d_tok_out;  // [kMaxDecodeM=5] int32
    TensorView d_draft_in;
    TensorView d_acc_out;
    TensorView d_num_acc_out;
    TensorView d_pen_ids;
    TensorView d_pen_cnts;

    // Zero-sync K-step MTP draft control & lossless Leviathan draft distribution (~11 KiB in arena)
    MtpDraftDeviceCtrl* d_mtp_ctrl = nullptr;
    int32_t* d_draft_dist_ids = nullptr;    // [MV * kMaxSamplingDistK]
    float* d_draft_dist_probs = nullptr;    // [MV * kMaxSamplingDistK]
    int32_t* d_draft_dist_lens = nullptr;   // [MV]

    // Lightweight MTP Verify Replay Cache (~1.9 MiB inside existing DeviceArena)
    std::vector<TensorView> verify_dn_qkv;
    std::vector<TensorView> verify_dn_z;
    std::vector<TensorView> verify_dn_a;
    std::vector<TensorView> verify_dn_b;
    TensorView verify_ple_hc_in;
    std::vector<TensorView> verify_qsa_idx_k;

    TensorView d_h39_for_slot(int32_t slot_id) const {
      return d_h39_pool.slice_dim0(slot_id, 1);
    }
  };

  struct PerGpuDevice {
    int device_id = 0;
    GpuWorker worker;
    CudaStream compute_stream;
    CudaStream copy_stream;
    CudaEvent engram_h2d_ev;
    CudaEvent kv_write_ev;
    CudaEvent kv_copy_ev;
    CudaEvent cold_stage_ev;
    void* cold_stage = nullptr;
    bool kv_copy_ev_recorded = false;
    DeviceArena arena;
    DecodeScratch dec;
    // Reusable per-GPU pinned buffers + O(1) generation-stamp arrays for tiered KV miss resolution
    PinnedHostPool::Allocation h_miss_cnt_stage;
    PinnedHostPool::Allocation h_miss_stage;
    PinnedHostPool::Allocation h_sel_stage;
    size_t miss_stage_elems = 0;
    std::vector<uint32_t> miss_seen_gen;
    std::vector<uint32_t> prot_seen_gen;
    uint32_t seen_gen_counter = 1;
    std::vector<host::KvPagedBlockRef> dedup_misses_scratch;
    std::vector<int32_t> protected_phys_scratch;
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
    std::vector<cudaEvent_t> timing_events;
#endif

    void* moe_buf = nullptr;
    size_t moe_bytes = 0;
    void* dense_buf = nullptr;
    size_t dense_bytes = 0;

    std::vector<LayerDeviceWeights> layers;
    PleDeviceWeights ple;
    HyperConnectionDesc final_hc_mixer;
    QuantLinearDesc lm_head;
    QuantLinearDesc lm_head_draft;
    void* d_lm_perm_buf = nullptr;
    size_t lm_perm_bytes = 0;
    int32_t* d_full_perm = nullptr;        // [V] on GPU0 (maps full logit col -> orig tok ID)
    int32_t* d_local_full_perm = nullptr;  // [V/2] on GPU g (maps local shard col -> orig tok ID)
    int32_t* d_full_inv_perm = nullptr;    // [V] on GPU0 (maps orig tok ID -> full logit col)
    int32_t* d_draft_perm = nullptr;       // [V_draft] on GPU g (maps draft logit col -> orig tok ID)
    int32_t* d_draft_inv_perm = nullptr;   // [V] on GPU g (maps orig tok ID -> draft logit col or -1)
    MtpDeviceWeights mtp_weights;

    // 4-slot isolated 30L DeltaNet pools + 1-slot MTP rollback backup
    void* deltanet_state_buf = nullptr;
    size_t deltanet_state_bytes = 0;
    void* deltanet_backup_buf = nullptr;
    size_t deltanet_single_slot_bytes = 0;
    void* prefix_image = nullptr;
    std::array<void*, kMaxPromptImages> prompt_images{};
    size_t prefix_valid = 0;
    std::vector<TensorView> dn_ssm_pools;   // [n_dn], each [max_slots, v_local, 128, 128] FP32
    std::vector<TensorView> dn_conv_pools;  // [n_dn], each [max_slots, conv_dim_local, 3] BF16

    // 4-slot isolated Layer-1 PLE conv state pool + 1-slot MTP backup
    void* ple_conv_state_buf = nullptr;
    size_t ple_conv_single_slot_bytes = 0;
    void* ple_conv_backup_buf = nullptr;
    TensorView ple_conv_states_pool;  // [max_slots, 8192, 9] BF16

    // Shared 256K QSA pools + per-slot paged block tables & tails (ZERO extra KV/Indexer VRAM!)
    void* d_all_indexer_bt_buf = nullptr;
    int32_t* d_all_indexer_block_tables = nullptr;  // [max_slots * max_blocks] int32
    std::vector<void*> qsa_kv_allocs;
    std::vector<kernels::qsa::QsaLayerCacheView> qsa_caches;
    std::vector<TensorView> qsa_indexer_tails_pool;   // [n_qsa], each [max_slots, 4, 1, 128] BF16
    std::vector<int32_t*> qsa_indexer_tail_pos_pool;  // [n_qsa], each [max_slots * 3] int32
    std::vector<int32_t*> qsa_indexer_tail_len_pool;  // [n_qsa], each [max_slots] int32
    std::vector<int32_t*> d_layer_block_tables;       // [n_qsa], non-null only in tiered mode
    std::vector<QsaTailBackup> qsa_tail_backups;
    size_t qsa_indexer_bytes = 0;
    size_t qsa_kv_bytes = 0;
    size_t qsa_block_kv_bytes = 0;
    size_t qsa_block_v_bytes = 0;
    int32_t qsa_gpu_slots = 0;

    // Captured CUDA Graphs (memory-lean for 16-slot RTX 3060 budget):
    //   - Single slot, m=0 for greedy shard reduction, m=1..6 for M=1..6,
    //     m=7/8 for discrete SuffixDecoding buckets M=8/16 (slot 0 only!).
    //   - MTP draft graphs use k=1..5.
    //   - One graph per batch size up to the local LM head. The sampler
    //     runs on the same stream after replay, so mixed batches reuse it.
    std::array<std::array<CudaGraph, kNumSoloDecodeGraphs>, kMaxSoloGraphSlots> decode_graphs;
    std::array<std::array<bool, kNumSoloDecodeGraphs>, kMaxSoloGraphSlots> graph_captured{};
    std::array<std::array<bool, kNumSoloDecodeGraphs>, kMaxSoloGraphSlots> graph_warmed_up{};
    std::array<std::array<bool, kNumSoloDecodeGraphs>, kMaxSoloGraphSlots> graph_failed{};
    std::array<std::array<CudaGraph, kMaxMtpVerifyM>, kMaxSoloGraphSlots> mtp_draft_graphs;
    std::array<std::array<bool, kMaxMtpVerifyM>, kMaxSoloGraphSlots> mtp_graph_captured{};
    std::array<std::array<bool, kMaxMtpVerifyM>, kMaxSoloGraphSlots> mtp_graph_warmed_up{};
    std::array<std::array<bool, kMaxMtpVerifyM>, kMaxSoloGraphSlots> mtp_graph_failed{};

    static constexpr size_t kBatchGraphs = kMaxSlots + 1;
    std::array<CudaGraph, kBatchGraphs> batched_decode_graphs;
    std::array<bool, kBatchGraphs> batched_graph_captured{};
    std::array<bool, kBatchGraphs> batched_graph_warmed_up{};
    std::array<bool, kBatchGraphs> batched_graph_failed{};

    GpuVramBreakdown vram_bd;

    kernels::deltanet::DeltaNetLayerState dn_slot_state(int32_t dn_idx, int32_t slot_id) const {
      kernels::deltanet::DeltaNetLayerState st;
      st.ssm_state = dn_ssm_pools[static_cast<size_t>(dn_idx)].slice_dim0(slot_id, 1);
      st.conv_state = dn_conv_pools[static_cast<size_t>(dn_idx)].slice_dim0(slot_id, 1);
      return st;
    }

    TensorView ple_slot_state(int32_t slot_id) const {
      return ple_conv_states_pool.slice_dim0(slot_id, 1);
    }

    kernels::qsa::QsaLayerCacheView make_slot_qsa_view(int32_t q,
                                                       int32_t slot_id,
                                                       int32_t seq_len,
                                                       int32_t max_blocks_stride,
                                                       bool is_tiered,
                                                       const int32_t* dyn_sp = nullptr,
                                                       const int32_t* dyn_sl = nullptr) const {
      auto c = qsa_caches[static_cast<size_t>(q)];
      const int8_t dev_id = static_cast<int8_t>(device_id);
      c.seq_len = seq_len;
      c.indexer_tail_len = seq_len % std::max<int32_t>(1, c.block_size);
      c.indexer_k_tail_bf16 = qsa_indexer_tails_pool[static_cast<size_t>(q)].slice_dim0(slot_id, 1);
      c.indexer_tail_start_pos = TensorView::make_contiguous(
          qsa_indexer_tail_pos_pool[static_cast<size_t>(q)] + slot_id * 3, {3, 1}, DType::INT32,
          MemorySpace::Device, dev_id);
      int32_t* kv_bt_base = is_tiered ? d_layer_block_tables[static_cast<size_t>(q)]
                                      : d_all_indexer_block_tables;
      if (kv_bt_base) {
        c.block_table = TensorView::make_contiguous(
            kv_bt_base + static_cast<int64_t>(slot_id) * max_blocks_stride, {max_blocks_stride},
            DType::INT32, MemorySpace::Device, dev_id);
      }
      if (d_all_indexer_block_tables) {
        c.indexer_block_table = TensorView::make_contiguous(
            d_all_indexer_block_tables + static_cast<int64_t>(slot_id) * max_blocks_stride,
            {max_blocks_stride}, DType::INT32, MemorySpace::Device, dev_id);
      }
      c.d_start_pos = dyn_sp;
      c.d_seq_len = dyn_sl;
      return c;
    }

    kernels::qsa::QsaBatchedSlotViews make_batched_qsa_views(int32_t q,
                                                             int32_t batch_size,
                                                             int32_t total_slots,
                                                             int32_t max_blocks_stride,
                                                             bool is_tiered) const {
      kernels::qsa::QsaBatchedSlotViews sv;
      sv.batch_size = batch_size;
      sv.max_slots = total_slots;
      sv.max_blocks_per_slot = max_blocks_stride;
      sv.d_slot_ids = dec.d_slot_ids;
      sv.d_start_pos_per_slot = dec.d_start_pos_per_slot;
      sv.d_seq_len_per_slot = dec.d_seq_len_per_slot;
      sv.d_mrope_delta_per_slot = dec.d_mrope_delta_per_slot;
      sv.d_all_block_tables = is_tiered ? d_layer_block_tables[static_cast<size_t>(q)]
                                        : d_all_indexer_block_tables;
      sv.d_all_indexer_block_tables = is_tiered ? d_all_indexer_block_tables : nullptr;
      sv.indexer_k_tails_pool = qsa_indexer_tails_pool[static_cast<size_t>(q)].data;
      sv.d_indexer_tail_start_pos_per_slot = qsa_indexer_tail_pos_pool[static_cast<size_t>(q)];
      // Leave nullptr so batched QSA kernels always derive exact tail_len = d_start_pos_per_slot[slot] % block_size
      // seamlessly across Prefill / B=1 / B=2..4 transitions with zero stale host/device state!
      sv.d_indexer_tail_len_per_slot = nullptr;
      return sv;
    }
  };

  std::array<PerGpuDevice, 2> gpus;
  FrSpecVocabTables frspec_vocab;
  std::atomic<bool> frspec_runtime_enabled{false};
  std::atomic<bool> suffix_spec_runtime{true};
  std::atomic<bool> suffix_burst_runtime{true};
  std::atomic<uint64_t> mtp_draft_graph_gen{0};
  uint64_t observed_mtp_draft_graph_gen = 0;
  uint32_t suffix_max_draft_unclamped = 63;
  std::vector<int32_t> deltanet_layer_indices;

  bool frspec_active() const { return frspec_vocab.draft_vocab_size > 0; }
  bool frspec_shortlist_enabled() const {
    return frspec_active() && frspec_runtime_enabled.load(std::memory_order_acquire);
  }

  EngineOptimizations snapshot_optimizations() const {
    EngineOptimizations opt;
    opt.frspec_available = frspec_active();
    opt.frspec_enabled = frspec_shortlist_enabled();
    opt.draft_vocab_size =
        frspec_active() ? static_cast<uint32_t>(frspec_vocab.draft_vocab_size) : 0U;
    opt.suffix_spec = suffix_spec_runtime.load(std::memory_order_acquire);
    opt.suffix_burst = suffix_burst_runtime.load(std::memory_order_acquire);
    opt.int8_prefill = get_int8_prefill_policy().enabled;
    opt.deltanet_fast_scan = (get_deltanet_fast_scan_mode() > 0);
    return opt;
  }

  Status allocate_and_upload_frspec_tables(int gpu_idx) {
    auto& dev = gpus[static_cast<size_t>(gpu_idx)];
    free_device_bytes(dev.device_id, dev.d_lm_perm_buf);
    dev.lm_perm_bytes = 0;
    dev.d_full_perm = nullptr;
    dev.d_local_full_perm = nullptr;
    dev.d_full_inv_perm = nullptr;
    dev.d_draft_perm = nullptr;
    dev.d_draft_inv_perm = nullptr;
    if (!frspec_active()) return Status::ok();

    const int32_t V = frspec_vocab.vocab_size;
    const int32_t V_half = V / 2;
    const int32_t V_draft = frspec_vocab.draft_vocab_size;
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

    const size_t full_bytes = align256(static_cast<size_t>(V) * sizeof(int32_t));
    const size_t draft_bytes = align256(static_cast<size_t>(V_draft) * sizeof(int32_t));
    // Upload full_perm & full_inv_perm on BOTH GPUs (+1.4 MiB on GPU1) so runtime
    // FR-Spec shortlist toggle OFF -> full-248K MTP drafting stays 100% bit-exact zero-sync!
    const size_t total_bytes = full_bytes + full_bytes + draft_bytes + full_bytes;

    Status st = alloc_device_bytes(dev.device_id, total_bytes, dev.d_lm_perm_buf);
    if (!st) return st;
    dev.lm_perm_bytes = total_bytes;

    uint8_t* base = static_cast<uint8_t*>(dev.d_lm_perm_buf);
    void* cs = dev.compute_stream.native_handle();
    dev.d_full_perm = reinterpret_cast<int32_t*>(base);
    dev.d_local_full_perm = (gpu_idx == 0) ? dev.d_full_perm : (dev.d_full_perm + V_half);
    dev.d_full_inv_perm = reinterpret_cast<int32_t*>(base + full_bytes);
    dev.d_draft_perm = reinterpret_cast<int32_t*>(base + 2ULL * full_bytes);
    dev.d_draft_inv_perm = reinterpret_cast<int32_t*>(base + 2ULL * full_bytes + draft_bytes);
    st = cuda_memcpy_async(dev.d_full_perm, frspec_vocab.full_perm.data(),
                           static_cast<size_t>(V) * sizeof(int32_t),
                           MemorySpace::Device, MemorySpace::Host, cs);
    if (!st) return st;
    st = cuda_memcpy_async(dev.d_full_inv_perm, frspec_vocab.full_inv_perm.data(),
                           static_cast<size_t>(V) * sizeof(int32_t),
                           MemorySpace::Device, MemorySpace::Host, cs);
    if (!st) return st;
    st = cuda_memcpy_async(dev.d_draft_perm, frspec_vocab.draft_perm.data(),
                           static_cast<size_t>(V_draft) * sizeof(int32_t),
                           MemorySpace::Device, MemorySpace::Host, cs);
    if (!st) return st;
    st = cuda_memcpy_async(dev.d_draft_inv_perm, frspec_vocab.draft_inv_perm.data(),
                           static_cast<size_t>(V) * sizeof(int32_t),
                           MemorySpace::Device, MemorySpace::Host, cs);
    if (!st) return st;
    return dev.compute_stream.synchronize();
  }

  Status apply_frspec_lm_head_permutation() {
    gpus[0].lm_head_draft = gpus[0].lm_head;
    gpus[1].lm_head_draft = gpus[1].lm_head;
    if (!frspec_active()) return Status::ok();

    const auto t0 = std::chrono::steady_clock::now();
    const auto& lm0 = gpus[0].lm_head;
    const auto& lm1 = gpus[1].lm_head;
    const int32_t V = frspec_vocab.vocab_size;
    const int32_t V_half = V / 2;
    const int32_t draft_half = frspec_vocab.draft_vocab_size / 2;
    if (lm0.qweight.empty() || lm1.qweight.empty() || lm0.out_features != V_half ||
        lm1.out_features != V_half || lm0.in_features != lm1.in_features ||
        lm0.scheme != lm1.scheme) {
      return Status::error("FR-Spec: incompatible TP=2 lm_head descriptors for permutation");
    }

    const size_t qw_bytes = lm0.qweight.nbytes();
    const size_t sc_bytes = lm0.scales.nbytes();
    if (lm1.qweight.nbytes() != qw_bytes || lm1.scales.nbytes() != sc_bytes) {
      return Status::error("FR-Spec: mismatched TP=2 lm_head buffer sizes");
    }

    std::array<std::vector<uint8_t>, 2> src_qw, dst_qw, src_sc, dst_sc;
    for (int g = 0; g < 2; ++g) {
      src_qw[g].resize(qw_bytes);
      dst_qw[g].resize(qw_bytes);
      src_sc[g].resize(sc_bytes);
      dst_sc[g].resize(sc_bytes);
    }

    Status st = run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      void* cs = dev.compute_stream.native_handle();
      Status s = cuda_memcpy_async(src_qw[g].data(), dev.lm_head.qweight.data, qw_bytes,
                                   MemorySpace::Host, MemorySpace::Device, cs);
      if (!s) return s;
      if (sc_bytes > 0) {
        s = cuda_memcpy_async(src_sc[g].data(), dev.lm_head.scales.data, sc_bytes,
                              MemorySpace::Host, MemorySpace::Device, cs);
        if (!s) return s;
      }
      return dev.compute_stream.synchronize();
    });
    if (!st) return st;

    const int32_t K = lm0.in_features;
    if (lm0.scheme == QuantScheme::W8A16_G128 || lm0.scheme == QuantScheme::W8A16_PerChannel) {
      const uint8_t* sqw[2] = {src_qw[0].data(), src_qw[1].data()};
      const uint8_t* ssc[2] = {sc_bytes ? src_sc[0].data() : nullptr,
                               sc_bytes ? src_sc[1].data() : nullptr};
      uint8_t* dqw[2] = {dst_qw[0].data(), dst_qw[1].data()};
      uint8_t* dsc[2] = {sc_bytes ? dst_sc[0].data() : nullptr,
                         sc_bytes ? dst_sc[1].data() : nullptr};
      const size_t qw_row_b = qw_bytes / static_cast<size_t>(V_half);
      const size_t sc_row_b = sc_bytes / static_cast<size_t>(V_half);
      st = permute_lm_head_w8_host(sqw, ssc, dqw, dsc, V_half, qw_row_b, sc_row_b,
                                   frspec_vocab.full_perm);
      if (!st) return st;
    } else if (lm0.scheme == QuantScheme::MarlinW4A16_G64 ||
               lm0.scheme == QuantScheme::MarlinW4A16_G128) {
      const int32_t gsize = (lm0.group_size > 0)
                                ? lm0.group_size
                                : ((lm0.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
      const size_t sc_elem_b = (lm0.scales.dtype == DType::FP32) ? 4ULL : 2ULL;
      const uint32_t* sqw[2] = {reinterpret_cast<const uint32_t*>(src_qw[0].data()),
                                reinterpret_cast<const uint32_t*>(src_qw[1].data())};
      const uint8_t* ssc[2] = {src_sc[0].data(), src_sc[1].data()};
      uint32_t* dqw[2] = {reinterpret_cast<uint32_t*>(dst_qw[0].data()),
                          reinterpret_cast<uint32_t*>(dst_qw[1].data())};
      uint8_t* dsc[2] = {dst_sc[0].data(), dst_sc[1].data()};
      st = permute_lm_head_marlin_w4_host(sqw, ssc, dqw, dsc, V_half, K, gsize, sc_elem_b,
                                          frspec_vocab.full_perm);
      if (!st) return st;
    } else {
      return Status::error("FR-Spec: unsupported lm_head QuantScheme for in-place permutation");
    }

    st = run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      void* cs = dev.compute_stream.native_handle();
      Status s = cuda_memcpy_async(dev.lm_head.qweight.data, dst_qw[g].data(), qw_bytes,
                                   MemorySpace::Device, MemorySpace::Host, cs);
      if (!s) return s;
      if (sc_bytes > 0) {
        s = cuda_memcpy_async(dev.lm_head.scales.data, dst_sc[g].data(), sc_bytes,
                              MemorySpace::Device, MemorySpace::Host, cs);
        if (!s) return s;
      }
      return dev.compute_stream.synchronize();
    });
    if (!st) return st;

    for (int g = 0; g < 2; ++g) {
      auto& dev = gpus[static_cast<size_t>(g)];
      dev.lm_head_draft = dev.lm_head;
      dev.lm_head_draft.out_features = draft_half;
      if (dev.lm_head.scheme == QuantScheme::W8A16_G128 ||
          dev.lm_head.scheme == QuantScheme::W8A16_PerChannel) {
        dev.lm_head_draft.qweight.shape[0] = draft_half;
        if (!dev.lm_head_draft.scales.empty()) {
          dev.lm_head_draft.scales.shape[0] = draft_half;
        }
      }
    }

    const double perm_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "in-place lm_head permutation ready: draft_vocab=" << frspec_vocab.draft_vocab_size
        << "/" << V << " scheme=" << quant_scheme_name(lm0.scheme)
        << " perm_ms=" << perm_ms
        << " lut_vram_mb=" << (static_cast<double>(gpus[0].lm_perm_bytes) / (1024.0 * 1024.0))
        << "/" << (static_cast<double>(gpus[1].lm_perm_bytes) / (1024.0 * 1024.0));
    log_diag("ait-frspec", oss.str(), true);
    return Status::ok();
  }
  std::vector<int32_t> qsa_layer_indices;

  std::mutex stats_mu;
  InferenceTelemetry inf_stats;
  uint64_t ttft_samples = 0;
  double ttft_sum_ms = 0.0;
  double last_vit_encode_ms = 0.0;
  double last_vit_stream_h2d_ms = 0.0;
  double ema_agg_decode_tps = 0.0;
  double ema_slot_decode_tps = 0.0;
  double ema_raw_agg_tps = 0.0;

  static bool has_cold_uva(const kernels::qsa::QsaLayerCacheView& c) {
    return c.cold_k_uva_ptr != nullptr && c.cold_v_uva_ptr != nullptr && c.cold_max_phys_blocks > 0;
  }

  bool all_qsa_have_cold_uva() const {
    const int32_t n_main = static_cast<int32_t>(qsa_layer_indices.size());
    if (n_main <= 0) return false;
    for (int g = 0; g < 2; ++g) {
      const auto& caches = gpus[static_cast<size_t>(g)].qsa_caches;
      if (static_cast<int32_t>(caches.size()) < n_main) return false;
      for (int32_t q = 0; q < n_main; ++q) {
        if (!has_cold_uva(caches[static_cast<size_t>(q)])) return false;
      }
    }
    return true;
  }

  bool mtp_qsa_has_cold_uva() const {
    if (gpus[0].qsa_caches.empty() || gpus[1].qsa_caches.empty()) return false;
    return has_cold_uva(gpus[0].qsa_caches.back()) && has_cold_uva(gpus[1].qsa_caches.back());
  }

  Status run_dual_gpu(const std::function<Status(int)>& fn) {
    gpus[0].worker.submit([&]() {
      Status s = fn(0);
      if (!s) comm.signal_abort();
      return s;
    });
    gpus[1].worker.submit([&]() {
      Status s = fn(1);
      if (!s) comm.signal_abort();
      return s;
    });
    Status s0 = gpus[0].worker.wait();
    Status s1 = gpus[1].worker.wait();
    if (comm.is_aborted_or_timed_out()) {
      log_diag("ait-err",
               "DualGpuComm abort/timeout triggered; synchronizing streams and resetting comm state",
               true);
      gpus[0].compute_stream.synchronize();
      gpus[1].compute_stream.synchronize();
      gpus[0].copy_stream.synchronize();
      gpus[1].copy_stream.synchronize();
      comm.reset_state();
      invalidate_cuda_graphs();
      if (!s0) return s0;
      if (!s1) return s1;
      return Status::error("DualGpuComm safety timeout/abort triggered; comm epoch reset cleanly");
    }
    if (!s0) return s0;
    return s1;
  }

  void invalidate_cuda_graphs() {
    for (int g = 0; g < 2; ++g) {
      auto& dev = gpus[static_cast<size_t>(g)];
      for (int s = 0; s < kMaxSoloGraphSlots; ++s) {
        const size_t si = static_cast<size_t>(s);
        for (size_t k = 0; k < dev.decode_graphs[si].size(); ++k) {
          dev.decode_graphs[si][k].destroy();
          dev.graph_captured[si][k] = false;
          dev.graph_warmed_up[si][k] = false;
          dev.graph_failed[si][k] = false;
        }
        for (size_t k = 0; k < dev.mtp_draft_graphs[si].size(); ++k) {
          dev.mtp_draft_graphs[si][k].destroy();
          dev.mtp_graph_captured[si][k] = false;
          dev.mtp_graph_warmed_up[si][k] = false;
          dev.mtp_graph_failed[si][k] = false;
        }
      }
      for (size_t b = 0; b < dev.batched_decode_graphs.size(); ++b) {
        dev.batched_decode_graphs[b].destroy();
        dev.batched_graph_captured[b] = false;
        dev.batched_graph_warmed_up[b] = false;
        dev.batched_graph_failed[b] = false;
      }
    }
  }

  bool any_cuda_graph_captured() const {
    if (!rt_cfg.enable_cuda_graph) return false;
    const auto& dev0 = gpus[0];
    for (bool captured : dev0.batched_graph_captured) {
      if (captured) return true;
    }
    for (int s = 0; s < kMaxSoloGraphSlots; ++s) {
      for (size_t m = 0; m < kNumSoloDecodeGraphs; ++m) {
        if (dev0.graph_captured[static_cast<size_t>(s)][m]) return true;
      }
    }
    return false;
  }

  // Reserve permanent fixed-address Decode & MTP scratch buffers from the bottom of DeviceArena.
  // Called ONCE during init() after dev.arena.init(); zero extra VRAM allocated!
  Status allocate_decode_scratch(int gpu_idx) {
    auto& dev = gpus[static_cast<size_t>(gpu_idx)];
    auto& d = dev.dec;
    if (d.allocated) return Status::ok();

    const int32_t H = model_cfg.hidden_size;             // 2048
    const int32_t HC_DIM = model_cfg.hc_stream_dim();    // 8192
    const int32_t M = kMaxDecodeM;                       // 16
    const int32_t MV = kMaxSoloVerifyM;                  // 16 (B=1 MTP + Suffix verify replay)
    const int32_t n_dn = std::max<int32_t>(1, model_cfg.num_deltanet_layers());
    const int32_t n_qsa = std::max<int32_t>(1, model_cfg.num_qsa_layers());
    const int32_t v_local = std::max<int32_t>(1, model_cfg.deltanet_num_v_heads / 2);
    const int32_t kd = model_cfg.deltanet_key_head_dim;
    const int32_t vd = model_cfg.deltanet_value_head_dim;
    const int32_t qkv_dim_local =
        ((model_cfg.deltanet_num_k_heads * kd) * 2 + model_cfg.deltanet_num_v_heads * vd) / 2;
    const int32_t z_dim_local = v_local * vd;
    const int32_t qsa_hq_local = std::max<int32_t>(1, model_cfg.qsa_num_attention_heads / 2);
    const int32_t qsa_hkv_local = std::max<int32_t>(1, model_cfg.qsa_num_key_value_heads / 2);
    const int32_t qsa_hd = model_cfg.qsa_head_dim;
    const int32_t idx_hq = model_cfg.qsa_indexer_n_heads;
    const int32_t idx_hkv = model_cfg.qsa_indexer_kv_heads;
    const int32_t idx_hd = model_cfg.qsa_indexer_head_dim;

    d.ws_bytes = kSharedWsBytes;
    d.ws = dev.arena.alloc(d.ws_bytes, 256);

    const size_t dyn_elems = static_cast<size_t>(16 + 4 * kMaxSlots);
    int32_t* dyn_block = static_cast<int32_t*>(dev.arena.alloc(dyn_elems * sizeof(int32_t), 256));
    if (!d.ws || !dyn_block) {
      return Status::error("Failed to reserve fixed DecodeScratch from DeviceArena");
    }
    memset_device_zero(dev.device_id, dyn_block, dyn_elems * sizeof(int32_t),
                       dev.compute_stream.native_handle());
    d.d_dyn_start_pos = dyn_block + 0;
    d.d_dyn_seq_len = dyn_block + 1;
    d.d_mtp_dyn_start_pos = dyn_block + 2;
    d.d_mtp_dyn_seq_len = dyn_block + 3;

    d.d_batched_meta = dyn_block + 16;
    d.d_slot_ids = d.d_batched_meta + 0 * kMaxSlots;
    d.d_start_pos_per_slot = d.d_batched_meta + 1 * kMaxSlots;
    d.d_seq_len_per_slot = d.d_batched_meta + 2 * kMaxSlots;
    d.d_mrope_delta_per_slot = d.d_batched_meta + 3 * kMaxSlots;

    d.d_hc = dev.arena.alloc_tensor({M, HC_DIM}, DType::BF16);
    d.d_hc_ple = dev.arena.alloc_tensor({M, HC_DIM}, DType::BF16);
    d.d_x = dev.arena.alloc_tensor({M, H}, DType::BF16);
    d.d_inj = dev.arena.alloc_tensor({M, model_cfg.hc_count}, DType::FP32);
    d.d_pos = dev.arena.alloc_tensor({3, M}, DType::INT32);
    d.d_partial = dev.arena.alloc_tensor({M, H}, DType::BF16);
    d.d_engram = dev.arena.alloc_tensor({M, model_cfg.engram_embed_dim}, DType::BF16);
    d.d_topk_ids = dev.arena.alloc_tensor({M, model_cfg.num_experts_per_tok}, DType::INT32);
    d.d_topk_w = dev.arena.alloc_tensor({M, model_cfg.num_experts_per_tok}, DType::FP32);

    d.d_dn_qkv = dev.arena.alloc_tensor({1, M, qkv_dim_local}, DType::BF16);
    d.d_dn_z = dev.arena.alloc_tensor({1, M, z_dim_local}, DType::BF16);
    d.d_dn_a = dev.arena.alloc_tensor({1, M, v_local}, DType::BF16);
    d.d_dn_b = dev.arena.alloc_tensor({1, M, v_local}, DType::BF16);
    d.d_dn_out = dev.arena.alloc_tensor({1, M, v_local, vd}, DType::BF16);

    d.d_qgate = dev.arena.alloc_tensor({M, qsa_hq_local, 2 * qsa_hd}, DType::BF16);
    d.d_q = dev.arena.alloc_tensor({M, qsa_hq_local, qsa_hd}, DType::BF16);
    d.d_gate = dev.arena.alloc_tensor({M, qsa_hq_local, qsa_hd}, DType::BF16);
    d.d_k = dev.arena.alloc_tensor({M, qsa_hkv_local, qsa_hd}, DType::BF16);
    d.d_v = dev.arena.alloc_tensor({M, qsa_hkv_local, qsa_hd}, DType::BF16);
    d.d_idx_qk = dev.arena.alloc_tensor({M, (idx_hq + idx_hkv) * idx_hd}, DType::BF16);
    d.d_idx_q = dev.arena.alloc_tensor({M, idx_hq, idx_hd}, DType::BF16);
    d.d_idx_k = dev.arena.alloc_tensor({1, M, idx_hkv, idx_hd}, DType::BF16);
    d.d_attn_out = dev.arena.alloc_tensor({1, M, qsa_hq_local, qsa_hd}, DType::BF16);
    d.d_sel = dev.arena.alloc_tensor({M, model_cfg.qsa_top_k_blocks}, DType::INT32);
    d.d_miss = dev.arena.alloc_tensor({M, model_cfg.qsa_top_k_blocks}, DType::INT32);
    d.d_miss_cnt = dev.arena.alloc_tensor({M}, DType::INT32);

    d.d_final = dev.arena.alloc_tensor({M, H}, DType::BF16);
    d.d_local_logits = dev.arena.alloc_tensor({M, model_cfg.vocab_size / 2}, DType::BF16);
    d.d_logits = dev.arena.alloc_tensor({M, model_cfg.vocab_size}, DType::BF16);
    d.d_h39_pool = dev.arena.alloc_tensor({kMaxSlots, HC_DIM}, DType::BF16);
    d.d_h39_verify = dev.arena.alloc_tensor({M, HC_DIM}, DType::BF16);

    d.d_mtp_h_cur = dev.arena.alloc_tensor({1, HC_DIM}, DType::BF16);
    d.d_mtp_emb = dev.arena.alloc_tensor({MV, H}, DType::BF16);
    d.d_mtp_hc = dev.arena.alloc_tensor({MV, HC_DIM}, DType::BF16);
    d.d_mtp_h_in = dev.arena.alloc_tensor({MV, HC_DIM}, DType::BF16);
    d.d_tok_out = dev.arena.alloc_tensor({M}, DType::INT32);
    d.d_draft_in = dev.arena.alloc_tensor({MV}, DType::INT32);
    d.d_acc_out = dev.arena.alloc_tensor({MV}, DType::INT32);
    d.d_num_acc_out = dev.arena.alloc_tensor({1}, DType::INT32);
    d.d_pen_ids = dev.arena.alloc_tensor({kMaxPenaltyTokens + kPenaltyExtraSlots}, DType::INT32);
    d.d_pen_cnts = dev.arena.alloc_tensor({kMaxPenaltyTokens + kPenaltyExtraSlots}, DType::INT32);

    d.d_mtp_ctrl = static_cast<MtpDraftDeviceCtrl*>(dev.arena.alloc(sizeof(MtpDraftDeviceCtrl), 256));
    d.d_draft_dist_ids = static_cast<int32_t*>(dev.arena.alloc(
        static_cast<size_t>(MV) * static_cast<size_t>(kernels::ops::kMaxSamplingDistK) * sizeof(int32_t), 256));
    d.d_draft_dist_probs = static_cast<float*>(dev.arena.alloc(
        static_cast<size_t>(MV) * static_cast<size_t>(kernels::ops::kMaxSamplingDistK) * sizeof(float), 256));
    d.d_draft_dist_lens = static_cast<int32_t*>(dev.arena.alloc(
        static_cast<size_t>(MV) * sizeof(int32_t), 256));
    if (!d.d_mtp_ctrl || !d.d_draft_dist_ids || !d.d_draft_dist_probs || !d.d_draft_dist_lens) {
      return Status::error("DeviceArena exhausted allocating MTP draft rejection buffers");
    }
    memset_device_zero(dev.device_id, d.d_mtp_ctrl, sizeof(MtpDraftDeviceCtrl),
                       dev.compute_stream.native_handle());
    memset_device_zero(dev.device_id, d.d_draft_dist_lens,
                       static_cast<size_t>(MV) * sizeof(int32_t),
                       dev.compute_stream.native_handle());

    d.verify_dn_qkv.resize(static_cast<size_t>(n_dn));
    d.verify_dn_z.resize(static_cast<size_t>(n_dn));
    d.verify_dn_a.resize(static_cast<size_t>(n_dn));
    d.verify_dn_b.resize(static_cast<size_t>(n_dn));
    for (int32_t i = 0; i < n_dn; ++i) {
      d.verify_dn_qkv[static_cast<size_t>(i)] = dev.arena.alloc_tensor({1, MV, qkv_dim_local}, DType::BF16);
      d.verify_dn_z[static_cast<size_t>(i)] = dev.arena.alloc_tensor({1, MV, z_dim_local}, DType::BF16);
      d.verify_dn_a[static_cast<size_t>(i)] = dev.arena.alloc_tensor({1, MV, v_local}, DType::BF16);
      d.verify_dn_b[static_cast<size_t>(i)] = dev.arena.alloc_tensor({1, MV, v_local}, DType::BF16);
    }
    d.verify_ple_hc_in = dev.arena.alloc_tensor({MV, HC_DIM}, DType::BF16);
    d.verify_qsa_idx_k.resize(static_cast<size_t>(n_qsa));
    for (int32_t q = 0; q < n_qsa; ++q) {
      d.verify_qsa_idx_k[static_cast<size_t>(q)] = dev.arena.alloc_tensor({1, MV, idx_hkv, idx_hd}, DType::BF16);
    }

    if (d.d_logits.empty() || d.d_h39_pool.empty() || d.verify_dn_qkv.back().empty() ||
        d.verify_qsa_idx_k.back().empty()) {
      return Status::error("DeviceArena exhausted allocating DecodeScratch");
    }
    d.allocated = true;
    return Status::ok();
  }

  void bind_layer_entry(LayerDeviceWeights& lw,
                        const PackTensorEntry& e,
                        const TensorView& v,
                        int gpu_idx) {
    const std::string& n = e.name;
    if (contains(n, "attn_hyper_connection")) {
      lw.attn_hc.hc_count = model_cfg.hc_count;
      lw.attn_hc.hc_lowrank = model_cfg.hc_lowrank;
      lw.attn_hc.hidden_size = model_cfg.hidden_size;
      if (contains(n, "hc_norm")) lw.attn_hc.hc_norm = v;
      else if (contains(n, "input_mix_weight_down")) attach_quant_field(lw.attn_hc.input_mix_down, e, v);
      else if (contains(n, "input_mix_weight_up")) attach_quant_field(lw.attn_hc.input_mix_up, e, v);
      else if (contains(n, "block_inject_weight")) lw.attn_hc.block_inject_weight = v;
      return;
    }
    if (contains(n, "mlp_hyper_connection")) {
      lw.mlp_hc.hc_count = model_cfg.hc_count;
      lw.mlp_hc.hc_lowrank = model_cfg.hc_lowrank;
      lw.mlp_hc.hidden_size = model_cfg.hidden_size;
      if (contains(n, "hc_norm")) lw.mlp_hc.hc_norm = v;
      else if (contains(n, "input_mix_weight_down")) attach_quant_field(lw.mlp_hc.input_mix_down, e, v);
      else if (contains(n, "input_mix_weight_up")) attach_quant_field(lw.mlp_hc.input_mix_up, e, v);
      else if (contains(n, "block_inject_weight")) lw.mlp_hc.block_inject_weight = v;
      return;
    }

    if (contains(n, "linear_attn.")) {
      if (contains(n, "in_proj_qkv")) attach_quant_field(lw.dn_in_qkv, e, v);
      else if (contains(n, "in_proj_z")) attach_quant_field(lw.dn_in_z, e, v);
      else if (contains(n, "in_proj_a")) attach_quant_field(lw.dn_in_a, e, v);
      else if (contains(n, "in_proj_b")) attach_quant_field(lw.dn_in_b, e, v);
      else if (contains(n, "out_proj")) attach_quant_field(lw.dn_out_proj, e, v);
      else if (contains(n, "conv1d")) lw.dn_conv1d = v;
      else if (contains(n, "A_log") || contains(n, "a_log")) lw.dn_a_log = v;
      else if (contains(n, "dt_bias")) lw.dn_dt_bias = v;
      else if (contains(n, "norm")) lw.dn_norm = v;
      return;
    }

    if (contains(n, "self_attn.")) {
      if (contains(n, "indexer.")) {
        if (contains(n, "index_qk_proj")) attach_quant_field(lw.qsa_index_qk_proj, e, v);
        else if (contains(n, "q_layernorm")) lw.qsa_idx_q_norm = v;
        else if (contains(n, "k_layernorm")) lw.qsa_idx_k_norm = v;
      } else {
        if (contains(n, "q_proj")) attach_quant_field(lw.qsa_q_proj, e, v);
        else if (contains(n, "k_proj")) attach_quant_field(lw.qsa_k_proj, e, v);
        else if (contains(n, "v_proj")) attach_quant_field(lw.qsa_v_proj, e, v);
        else if (contains(n, "o_proj")) attach_quant_field(lw.qsa_o_proj, e, v);
        else if (contains(n, "q_norm")) lw.qsa_q_norm = v;
        else if (contains(n, "k_norm")) lw.qsa_k_norm = v;
      }
      return;
    }

    if (contains(n, "mlp.")) {
      lw.moe.layer_idx = e.layer_idx;
      lw.moe.num_total_experts = model_cfg.num_experts;
      lw.moe.num_local_experts = model_cfg.num_experts / 2;
      lw.moe.expert_start = gpu_idx * lw.moe.num_local_experts;
      lw.moe.hidden_size = model_cfg.hidden_size;
      lw.moe.moe_intermediate_size = model_cfg.moe_intermediate_size;

      if (e.role == TensorRole::MoeGateUpQWeight || contains(n, "experts.gate_up_qweight") ||
          (contains(n, "experts.gate_up") && !contains(n, "scale"))) {
        lw.moe.gate_up_qweight = v;
      } else if (e.role == TensorRole::MoeGateUpScales ||
                 (contains(n, "experts.gate_up") && contains(n, "scale"))) {
        lw.moe.gate_up_scales = v;
      } else if (e.role == TensorRole::MoeDownQWeight || contains(n, "experts.down_qweight") ||
                 (contains(n, "experts.down") && !contains(n, "scale"))) {
        lw.moe.down_qweight = v;
      } else if (e.role == TensorRole::MoeDownScales ||
                 (contains(n, "experts.down") && contains(n, "scale"))) {
        lw.moe.down_scales = v;
      } else if (contains(n, "shared_expert_gate")) {
        lw.moe.shared_gate_weight = v;
      } else if (e.role == TensorRole::MoeRouter ||
                 (contains(n, "mlp.gate.") && !contains(n, "shared_expert"))) {
        lw.moe.router_weight = v;
      } else if (contains(n, "shared_expert.gate_up") || contains(n, "shared_expert.gate_proj")) {
        attach_quant_field(lw.moe.shared_gate_up, e, v);
      } else if (contains(n, "shared_expert.down")) {
        attach_quant_field(lw.moe.shared_down, e, v);
      }
    }
  }

  void bind_gpu_weights(int gpu_idx) {
    auto& dev = gpus[static_cast<size_t>(gpu_idx)];
    dev.layers.assign(static_cast<size_t>(model_cfg.num_hidden_layers), LayerDeviceWeights{});
    dev.ple = PleDeviceWeights{};
    dev.final_hc_mixer = HyperConnectionDesc{};
    dev.lm_head = QuantLinearDesc{};
    dev.lm_head_draft = QuantLinearDesc{};
    dev.mtp_weights = MtpDeviceWeights{};

    const std::string moe_shard = shard_default_filename(ShardKind::GpuMoE, gpu_idx);
    const std::string dense_shard = shard_default_filename(
        rt_cfg.profile == Profile::Fidelity ? ShardKind::DenseW8 : ShardKind::DenseW4, gpu_idx);

    for (const auto& e : pack.manifest().tensors) {
      void* base = nullptr;
      if (e.shard_file == moe_shard) base = dev.moe_buf;
      else if (e.shard_file == dense_shard) base = dev.dense_buf;
      else continue;

      TensorView v = make_entry_view(e, base, dev.device_id);
      if (v.empty()) continue;

      const std::string& n = e.name;
      if (contains(n, "mtp.")) {
        dev.mtp_weights.available = true;
        if (contains(n, "mtp.layers.0.")) {
          bind_layer_entry(dev.mtp_weights.layer0, e, v, gpu_idx);
        } else if (contains(n, "pre_fc_norm_embedding")) {
          dev.mtp_weights.pre_fc_norm_embedding = v;
        } else if (contains(n, "pre_fc_norm_hidden")) {
          dev.mtp_weights.pre_fc_norm_hidden = v;
        } else if (contains(n, "fc_embedding")) {
          attach_quant_field(dev.mtp_weights.fc_embedding, e, v);
        } else if (contains(n, "fc_hidden")) {
          attach_quant_field(dev.mtp_weights.fc_hidden, e, v);
        } else if (contains(n, "hyper_connection_mixer")) {
          dev.mtp_weights.hc_mixer.hc_count = model_cfg.hc_count;
          dev.mtp_weights.hc_mixer.hc_lowrank = model_cfg.hc_lowrank;
          dev.mtp_weights.hc_mixer.hidden_size = model_cfg.hidden_size;
          if (contains(n, "hc_norm")) dev.mtp_weights.hc_mixer.hc_norm = v;
          else if (contains(n, "input_mix_weight_down"))
            attach_quant_field(dev.mtp_weights.hc_mixer.input_mix_down, e, v);
          else if (contains(n, "input_mix_weight_up"))
            attach_quant_field(dev.mtp_weights.hc_mixer.input_mix_up, e, v);
        }
      } else if (e.role == TensorRole::LmHead || contains(n, "lm_head")) {
        attach_quant_field(dev.lm_head, e, v);
      } else if (contains(n, "language_model.hyper_connection_mixer") ||
                 (e.layer_idx < 0 && contains(n, "hyper_connection_mixer"))) {
        dev.final_hc_mixer.hc_count = model_cfg.hc_count;
        dev.final_hc_mixer.hc_lowrank = model_cfg.hc_lowrank;
        dev.final_hc_mixer.hidden_size = model_cfg.hidden_size;
        if (contains(n, "hc_norm")) dev.final_hc_mixer.hc_norm = v;
        else if (contains(n, "input_mix_weight_down"))
          attach_quant_field(dev.final_hc_mixer.input_mix_down, e, v);
        else if (contains(n, "input_mix_weight_up"))
          attach_quant_field(dev.final_hc_mixer.input_mix_up, e, v);
      } else if (contains(n, ".ple.") && !contains(n, "ngram_embedding")) {
        if (contains(n, "key_proj")) attach_quant_field(dev.ple.key_proj, e, v);
        else if (contains(n, "value_proj")) attach_quant_field(dev.ple.value_proj, e, v);
        else if (contains(n, "conv1d")) dev.ple.conv1d = v;
        else if (contains(n, "norm_query")) dev.ple.norm_query = v;
        else if (contains(n, "norm_key")) dev.ple.norm_key = v;
        else if (contains(n, "norm_conv")) dev.ple.norm_conv = v;
      } else if (e.layer_idx >= 0 && e.layer_idx < model_cfg.num_hidden_layers) {
        bind_layer_entry(dev.layers[static_cast<size_t>(e.layer_idx)], e, v, gpu_idx);
      }
    }
  }

  Status allocate_states_and_kv(int gpu_idx) {
    auto& dev = gpus[static_cast<size_t>(gpu_idx)];
    release_states_and_kv(gpu_idx);

    const int32_t S = max_slots;
    const int32_t n_dn = std::max<int32_t>(1, model_cfg.num_deltanet_layers());
    const int32_t v_local = std::max<int32_t>(1, model_cfg.deltanet_num_v_heads / 2);
    const int32_t kd = model_cfg.deltanet_key_head_dim;
    const int32_t vd = model_cfg.deltanet_value_head_dim;
    const int32_t conv_dim_local =
        ((model_cfg.deltanet_num_k_heads * kd) * 2 + model_cfg.deltanet_num_v_heads * vd) / 2;
    const int32_t conv_hist = std::max<int32_t>(1, model_cfg.deltanet_conv_kernel_size - 1);

    const size_t ssm_slot_bytes =
        static_cast<size_t>(v_local) * static_cast<size_t>(kd) * static_cast<size_t>(vd) * 4ULL;
    const size_t conv_slot_bytes =
        static_cast<size_t>(conv_dim_local) * static_cast<size_t>(conv_hist) * 2ULL;
    const size_t ssm_pool_bytes = (static_cast<size_t>(S) * ssm_slot_bytes + 255ULL) & ~255ULL;
    const size_t conv_pool_bytes = (static_cast<size_t>(S) * conv_slot_bytes + 255ULL) & ~255ULL;
    const size_t layer_pool_stride = ssm_pool_bytes + conv_pool_bytes;
    const size_t single_layer_stride = ((ssm_slot_bytes + conv_slot_bytes + 255ULL) & ~255ULL);

    dev.deltanet_state_bytes = static_cast<size_t>(n_dn) * layer_pool_stride;
    dev.deltanet_single_slot_bytes = static_cast<size_t>(n_dn) * single_layer_stride;

    Status st = alloc_device_bytes(dev.device_id, dev.deltanet_state_bytes, dev.deltanet_state_buf);
    if (!st) return st;
    // Only 1-slot backup needed for B=1 MTP rollback (saves ~92 MiB/GPU!)
    st = alloc_device_bytes(dev.device_id, dev.deltanet_single_slot_bytes, dev.deltanet_backup_buf);
    if (!st) return st;
    memset_device_zero(dev.device_id, dev.deltanet_state_buf, dev.deltanet_state_bytes,
                       dev.compute_stream.native_handle());

    dev.dn_ssm_pools.resize(static_cast<size_t>(n_dn));
    dev.dn_conv_pools.resize(static_cast<size_t>(n_dn));
    for (int32_t i = 0; i < n_dn; ++i) {
      uint8_t* base = static_cast<uint8_t*>(dev.deltanet_state_buf) +
                      static_cast<size_t>(i) * layer_pool_stride;
      dev.dn_ssm_pools[static_cast<size_t>(i)] = TensorView::make_contiguous(
          base, {S, v_local, kd, vd}, DType::FP32, MemorySpace::Device,
          static_cast<int8_t>(dev.device_id));
      dev.dn_conv_pools[static_cast<size_t>(i)] = TensorView::make_contiguous(
          base + ssm_pool_bytes, {S, conv_dim_local, conv_hist}, DType::BF16,
          MemorySpace::Device, static_cast<int8_t>(dev.device_id));
    }

    dev.ple_conv_single_slot_bytes =
        static_cast<size_t>(model_cfg.hc_stream_dim()) *
        static_cast<size_t>(model_cfg.engram_conv_state_len()) * 2ULL;
    const size_t ple_pool_bytes = static_cast<size_t>(S) * dev.ple_conv_single_slot_bytes;
    st = alloc_device_bytes(dev.device_id, ple_pool_bytes, dev.ple_conv_state_buf);
    if (!st) return st;
    st = alloc_device_bytes(dev.device_id, dev.ple_conv_single_slot_bytes, dev.ple_conv_backup_buf);
    if (!st) return st;
    memset_device_zero(dev.device_id, dev.ple_conv_state_buf, ple_pool_bytes,
                       dev.compute_stream.native_handle());
    dev.ple_conv_states_pool = TensorView::make_contiguous(
        dev.ple_conv_state_buf, {S, model_cfg.hc_stream_dim(), model_cfg.engram_conv_state_len()},
        DType::BF16, MemorySpace::Device, static_cast<int8_t>(dev.device_id));

    const int32_t n_qsa_total =
        std::max<int32_t>(1, model_cfg.num_qsa_layers()) +
        (model_cfg.num_nextn_predict_layers > 0 ? 1 : 0);
    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
    const int32_t max_blocks = static_cast<int32_t>(
        (rt_cfg.max_context + static_cast<uint32_t>(blk_sz) - 1) / static_cast<uint32_t>(blk_sz));
    const int32_t kv_heads_local = std::max<int32_t>(1, model_cfg.qsa_num_key_value_heads / 2);
    const int32_t head_dim = model_cfg.qsa_head_dim;

    // Shared [max_slots, max_blocks] physical block table (reused as BOTH KV & Indexer table
    // in Fp4Vram/Fp8Vram, and permanent GPU Indexer block table in Fp8Tiered/Bf16Tiered!).
    const size_t all_idx_bt_bytes =
        static_cast<size_t>(S) * static_cast<size_t>(max_blocks) * sizeof(int32_t);
    st = alloc_device_bytes(dev.device_id, all_idx_bt_bytes, dev.d_all_indexer_bt_buf);
    if (!st) return st;
    dev.d_all_indexer_block_tables = static_cast<int32_t*>(dev.d_all_indexer_bt_buf);
    st = memset_device_byte(dev.device_id, dev.d_all_indexer_bt_buf, 0xFF, all_idx_bt_bytes,
                            dev.compute_stream.native_handle());
    if (!st) return st;

    DType kv_dt = DType::FP4_E2M1;
    size_t k_elem_packed_dim = static_cast<size_t>(head_dim) / 2;
    size_t v_elem_packed_dim = static_cast<size_t>(head_dim) / 2;
    size_t scales_per_token = static_cast<size_t>(head_dim) / 16;
    size_t block_k_bytes =
        dtype_nbytes(DType::FP4_E2M1, static_cast<int64_t>(kv_heads_local) * blk_sz * head_dim);
    size_t block_v_bytes = block_k_bytes;
    if (rt_cfg.kv_mode == KvMode::Fp8Vram || rt_cfg.kv_mode == KvMode::Fp8Tiered) {
      kv_dt = DType::FP8_E4M3;
      k_elem_packed_dim = static_cast<size_t>(head_dim);
      v_elem_packed_dim = static_cast<size_t>(head_dim);
      scales_per_token = 1;
      block_k_bytes =
          dtype_nbytes(kv_dt, static_cast<int64_t>(kv_heads_local) * blk_sz * head_dim);
      block_v_bytes = block_k_bytes;
    } else if (rt_cfg.kv_mode == KvMode::Bf16Tiered) {
      kv_dt = DType::BF16;
      k_elem_packed_dim = static_cast<size_t>(head_dim);
      v_elem_packed_dim = static_cast<size_t>(head_dim);
      scales_per_token = 0;
      block_k_bytes =
          dtype_nbytes(kv_dt, static_cast<int64_t>(kv_heads_local) * blk_sz * head_dim);
      block_v_bytes = block_k_bytes;
    } else if (rt_cfg.kv_mode == KvMode::Fwht4Vram) {
      kv_dt = DType::UINT8;
      k_elem_packed_dim = static_cast<size_t>(head_dim) / 2;
      v_elem_packed_dim = static_cast<size_t>(head_dim) / 2;
      scales_per_token = 1;
      block_k_bytes = static_cast<size_t>(kv_heads_local) * static_cast<size_t>(blk_sz) *
                      k_elem_packed_dim;
      block_v_bytes = block_k_bytes;
    } else if (rt_cfg.kv_mode == KvMode::FwhtK4V3Vram) {
      kv_dt = DType::UINT8;
      k_elem_packed_dim = static_cast<size_t>(head_dim) / 2;
      v_elem_packed_dim = (static_cast<size_t>(head_dim) * 3ULL) / 8ULL;  // 96 B/tok (64B mag + 32B sgn)
      scales_per_token = 1;
      block_k_bytes = static_cast<size_t>(kv_heads_local) * static_cast<size_t>(blk_sz) *
                      k_elem_packed_dim;
      block_v_bytes = static_cast<size_t>(kv_heads_local) * static_cast<size_t>(blk_sz) *
                      v_elem_packed_dim;
    }

    const size_t scale_bytes_per_block =
        static_cast<size_t>(kv_heads_local) * static_cast<size_t>(blk_sz) * scales_per_token * 2ULL;
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    int32_t gpu_slots = max_blocks;
    if (is_tiered) {
      const uint64_t capped_hot =
          std::min<uint64_t>(rt_cfg.hot_kv_bytes_per_gpu, 512ULL * 1024 * 1024);
      const uint64_t per_layer = capped_hot / static_cast<uint64_t>(n_qsa_total);
      const uint64_t bytes_per_slot =
          static_cast<uint64_t>(block_k_bytes + block_v_bytes) + 2ULL * scale_bytes_per_block;
      gpu_slots = static_cast<int32_t>(
          std::clamp<uint64_t>(per_layer / std::max<uint64_t>(1, bytes_per_slot), 16,
                               static_cast<uint64_t>(max_blocks)));
    }
    dev.qsa_block_kv_bytes = block_k_bytes;
    dev.qsa_block_v_bytes = block_v_bytes;
    dev.qsa_gpu_slots = gpu_slots;

    dev.qsa_caches.resize(static_cast<size_t>(n_qsa_total));
    dev.qsa_indexer_tails_pool.resize(static_cast<size_t>(n_qsa_total));
    dev.qsa_indexer_tail_pos_pool.assign(static_cast<size_t>(n_qsa_total), nullptr);
    dev.qsa_indexer_tail_len_pool.assign(static_cast<size_t>(n_qsa_total), nullptr);
    dev.d_layer_block_tables.assign(static_cast<size_t>(n_qsa_total), nullptr);
    dev.qsa_tail_backups.resize(static_cast<size_t>(n_qsa_total));
    dev.qsa_indexer_bytes = 0;
    dev.qsa_kv_bytes = all_idx_bt_bytes;

    for (int32_t q = 0; q < n_qsa_total; ++q) {
      auto& c = dev.qsa_caches[static_cast<size_t>(q)];
      c.kv_mode = rt_cfg.kv_mode;
      c.layer_qsa_idx = q;
      c.seq_len = 0;
      c.max_blocks = max_blocks;
      c.block_size = blk_sz;
      c.top_k_blocks = model_cfg.qsa_top_k_blocks;
      c.num_kv_heads_local = kv_heads_local;
      c.head_dim = head_dim;
      c.indexer_n_heads = model_cfg.qsa_indexer_n_heads;
      c.indexer_kv_heads = model_cfg.qsa_indexer_kv_heads;
      c.indexer_head_dim = model_cfg.qsa_indexer_head_dim;

      const size_t idx_k_bytes = static_cast<size_t>(max_blocks) *
                                 static_cast<size_t>(c.indexer_kv_heads) *
                                 static_cast<size_t>(c.indexer_head_dim);
      const size_t idx_s_bytes =
          static_cast<size_t>(max_blocks) * static_cast<size_t>(c.indexer_kv_heads) * 2ULL;
      const size_t idx_tail_slot_bytes =
          static_cast<size_t>(blk_sz) * static_cast<size_t>(c.indexer_kv_heads) *
          static_cast<size_t>(c.indexer_head_dim) * 2ULL;
      const size_t idx_tail_pool_bytes = static_cast<size_t>(S) * idx_tail_slot_bytes;
      const size_t idx_tail_pos_slot_bytes = 3ULL * sizeof(int32_t);
      const size_t idx_tail_pos_pool_bytes = static_cast<size_t>(S) * idx_tail_pos_slot_bytes;
      const size_t idx_tail_len_pool_bytes = static_cast<size_t>(S) * sizeof(int32_t);

      const size_t k_pool_bytes = static_cast<size_t>(gpu_slots) * block_k_bytes;
      const size_t v_pool_bytes = static_cast<size_t>(gpu_slots) * block_v_bytes;
      const size_t kv_scale_bytes = static_cast<size_t>(gpu_slots) * scale_bytes_per_block;
      // Tiered modes allocate per-layer [max_slots, max_blocks] hot-slot block tables;
      // Non-tiered modes share dev.d_all_indexer_block_tables (0 extra VRAM per layer!).
      const size_t bt_bytes = is_tiered ? all_idx_bt_bytes : 0ULL;

      const size_t total_layer_bytes =
          ((idx_k_bytes + 255ULL) & ~255ULL) + ((idx_s_bytes + 255ULL) & ~255ULL) +
          ((idx_tail_pool_bytes + 255ULL) & ~255ULL) +
          ((idx_tail_pos_pool_bytes + 255ULL) & ~255ULL) +
          ((idx_tail_len_pool_bytes + 255ULL) & ~255ULL) +
          ((idx_tail_slot_bytes + 255ULL) & ~255ULL) +
          ((idx_tail_pos_slot_bytes + 255ULL) & ~255ULL) +
          ((k_pool_bytes + 255ULL) & ~255ULL) + ((v_pool_bytes + 255ULL) & ~255ULL) +
          2ULL * ((kv_scale_bytes + 255ULL) & ~255ULL) + ((bt_bytes + 255ULL) & ~255ULL);

      void* ptr = nullptr;
      st = alloc_device_bytes(dev.device_id, total_layer_bytes, ptr);
      if (!st) return st;
      dev.qsa_kv_allocs.push_back(ptr);
      memset_device_zero(dev.device_id, ptr, total_layer_bytes, dev.compute_stream.native_handle());

      uint8_t* cur = static_cast<uint8_t*>(ptr);
      auto bump = [&](size_t nb) -> void* {
        void* p = cur;
        cur += (nb + 255ULL) & ~255ULL;
        return p;
      };

      c.indexer_k_fp8 = TensorView::make_contiguous(
          bump(idx_k_bytes), {max_blocks, c.indexer_kv_heads, c.indexer_head_dim}, DType::FP8_E4M3,
          MemorySpace::Device, static_cast<int8_t>(dev.device_id));
      c.indexer_k_scales = TensorView::make_contiguous(
          bump(idx_s_bytes), {max_blocks, c.indexer_kv_heads}, DType::FP16, MemorySpace::Device,
          static_cast<int8_t>(dev.device_id));

      dev.qsa_indexer_tails_pool[static_cast<size_t>(q)] = TensorView::make_contiguous(
          bump(idx_tail_pool_bytes), {S, blk_sz, c.indexer_kv_heads, c.indexer_head_dim},
          DType::BF16, MemorySpace::Device, static_cast<int8_t>(dev.device_id));
      dev.qsa_indexer_tail_pos_pool[static_cast<size_t>(q)] =
          static_cast<int32_t*>(bump(idx_tail_pos_pool_bytes));
      dev.qsa_indexer_tail_len_pool[static_cast<size_t>(q)] =
          static_cast<int32_t*>(bump(idx_tail_len_pool_bytes));

      // Default slot-0 view on base cache descriptor (overridden per slot via make_slot_qsa_view)
      c.indexer_k_tail_bf16 = dev.qsa_indexer_tails_pool[static_cast<size_t>(q)].slice_dim0(0, 1);
      c.indexer_tail_start_pos = TensorView::make_contiguous(
          dev.qsa_indexer_tail_pos_pool[static_cast<size_t>(q)], {3, 1}, DType::INT32,
          MemorySpace::Device, static_cast<int8_t>(dev.device_id));
      c.indexer_tail_len = 0;

      auto& tb = dev.qsa_tail_backups[static_cast<size_t>(q)];
      tb.tail_bf16 = bump(idx_tail_slot_bytes);
      tb.tail_bf16_bytes = idx_tail_slot_bytes;
      tb.tail_pos = bump(idx_tail_pos_slot_bytes);
      tb.tail_pos_bytes = idx_tail_pos_slot_bytes;

      c.k_pool = TensorView::make_contiguous(
          bump(k_pool_bytes),
          {gpu_slots, kv_heads_local, blk_sz, static_cast<int64_t>(k_elem_packed_dim)}, kv_dt,
          MemorySpace::Device, static_cast<int8_t>(dev.device_id));
      c.v_pool = TensorView::make_contiguous(
          bump(v_pool_bytes),
          {gpu_slots, kv_heads_local, blk_sz, static_cast<int64_t>(v_elem_packed_dim)}, kv_dt,
          MemorySpace::Device, static_cast<int8_t>(dev.device_id));
      if (kv_scale_bytes > 0) {
        c.k_scales = TensorView::make_contiguous(
            bump(kv_scale_bytes),
            {gpu_slots, kv_heads_local, blk_sz, static_cast<int64_t>(scales_per_token)},
            DType::FP16, MemorySpace::Device, static_cast<int8_t>(dev.device_id));
        c.v_scales = TensorView::make_contiguous(
            bump(kv_scale_bytes),
            {gpu_slots, kv_heads_local, blk_sz, static_cast<int64_t>(scales_per_token)},
            DType::FP16, MemorySpace::Device, static_cast<int8_t>(dev.device_id));
      }
      if (is_tiered) {
        int32_t* lbt = static_cast<int32_t*>(bump(bt_bytes));
        dev.d_layer_block_tables[static_cast<size_t>(q)] = lbt;
        st = memset_device_byte(dev.device_id, lbt, 0xFF, bt_bytes,
                                dev.compute_stream.native_handle());
        if (!st) return st;
        c.block_table = TensorView::make_contiguous(
            lbt, {max_blocks}, DType::INT32, MemorySpace::Device,
            static_cast<int8_t>(dev.device_id));
      } else {
        dev.d_layer_block_tables[static_cast<size_t>(q)] = nullptr;
        c.block_table = TensorView::make_contiguous(
            dev.d_all_indexer_block_tables, {max_blocks}, DType::INT32, MemorySpace::Device,
            static_cast<int8_t>(dev.device_id));
      }
      c.indexer_block_table = TensorView::make_contiguous(
          dev.d_all_indexer_block_tables, {max_blocks}, DType::INT32, MemorySpace::Device,
          static_cast<int8_t>(dev.device_id));

      // Wire Direct-UVA Cold-KV pointers (zero-host-sync PCIe 4.0 cold reads in tiered modes!).
      if (is_tiered) {
        const auto cold_uva = host::kv_tier_get_cold_uva_view(kv_tier, gpu_idx, q);
        c.cold_k_uva_ptr = cold_uva.k_uva_ptr;
        c.cold_v_uva_ptr = cold_uva.v_uva_ptr;
        c.cold_k_scales_uva_ptr = cold_uva.k_scales_uva_ptr;
        c.cold_v_scales_uva_ptr = cold_uva.v_scales_uva_ptr;
        c.cold_max_phys_blocks = cold_uva.max_phys_blocks;
      } else {
        c.cold_k_uva_ptr = nullptr;
        c.cold_v_uva_ptr = nullptr;
        c.cold_k_scales_uva_ptr = nullptr;
        c.cold_v_scales_uva_ptr = nullptr;
        c.cold_max_phys_blocks = 0;
      }

      dev.qsa_indexer_bytes += idx_k_bytes + idx_s_bytes;
      dev.qsa_kv_bytes += k_pool_bytes + v_pool_bytes + 2ULL * kv_scale_bytes + bt_bytes;
    }

    constexpr double kMiB = 1024.0 * 1024.0;
    dev.vram_bd.moe_mb = static_cast<double>(dev.moe_bytes) / kMiB;
    dev.vram_bd.dense_mb = static_cast<double>(dev.dense_bytes) / kMiB;
    dev.vram_bd.deltanet_state_mb =
        static_cast<double>(dev.deltanet_state_bytes + ple_pool_bytes) / kMiB;
    dev.vram_bd.qsa_indexer_mb = static_cast<double>(dev.qsa_indexer_bytes) / kMiB;
    dev.vram_bd.arena_mb = static_cast<double>(dev.arena.capacity_bytes()) / kMiB;
    dev.vram_bd.arena_peak_mb = static_cast<double>(dev.arena.peak_bytes()) / kMiB;
    // On initial load allocate the fixed decode scratch before optional images.
    return dev.dec.allocated ? allocate_prefix_image(gpu_idx) : Status::ok();
  }

  Status allocate_prefix_image(int gpu_idx) {
    auto& dev = gpus[static_cast<size_t>(gpu_idx)];
    // Allocate the prefix first, then as many prompt images as fit.
    // Keep a 320 MiB floor even after CUDA loads kernels and retains
    // driver allocations from a previous profile's captured graphs.
    // All images are optional, including after a W4 -> W8 reload.
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
    size_t limit = kMaxPromptImages;
    if (const char* value = std::getenv("AIT_PROMPT_CACHE_SLOTS")) {
      if (*value >= '0' && *value <= '0' + int(kMaxPromptImages) && value[1] == '\0') {
        limit = static_cast<size_t>(*value - '0');
      }
    }
    for (size_t i = 0; i <= limit; ++i) {
      void** target = i ? &dev.prompt_images[i - 1] : &dev.prefix_image;
      if (!rt_cfg.enable_radix_cache || *target) continue;
      size_t available = 0, total = 0;
      auto err = cudaMemGetInfo(&available, &total);
      if (err != cudaSuccess) return Status::error(cudaGetErrorString(err));
      const size_t bytes = i ? kPromptBytes : kPrefixBytes;
      if (available < bytes + (320ULL << 20)) break;
      err = cudaMalloc(target, bytes);
      if (err == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        *target = nullptr;
        break;
      }
      if (err != cudaSuccess) return Status::error(cudaGetErrorString(err));
    }
    if (!dev.cold_stage && rt_cfg.kv_mode == KvMode::Fp8Tiered &&
        max_blocks_per_slot > dev.qsa_gpu_slots && !std::getenv("AIT_DISABLE_KV_DMA")) {
      size_t available = 0, total = 0;
      auto err = cudaMemGetInfo(&available, &total);
      if (err != cudaSuccess) return Status::error(cudaGetErrorString(err));
      if (available >= kColdStageBytes + (320ULL << 20)) {
        err = cudaMalloc(&dev.cold_stage, kColdStageBytes);
        if (err == cudaErrorMemoryAllocation) {
          (void)cudaGetLastError();
          dev.cold_stage = nullptr;
        } else if (err != cudaSuccess) {
          return Status::error(cudaGetErrorString(err));
        }
      }
    }
#endif
    size_t images = 0;
    for (auto* ptr : dev.prompt_images) images += size_t(ptr != nullptr);
    if (rt_cfg.enable_radix_cache) {
      log_diag("ait-radix", "gpu=" + std::to_string(dev.device_id) +
                               " prompt_images=" + std::to_string(images));
    }
    const size_t image_bytes = (dev.prefix_image ? kPrefixBytes : 0) + images * kPromptBytes;
    dev.vram_bd.hot_kv_mb = static_cast<double>(
        dev.qsa_kv_bytes + image_bytes + (dev.cold_stage ? kColdStageBytes : 0)) / (1024.0 * 1024.0);
    return Status::ok();
  }

  void release_states_and_kv(int gpu_idx) {
    auto& dev = gpus[static_cast<size_t>(gpu_idx)];
    free_device_bytes(dev.device_id, dev.cold_stage);
    free_device_bytes(dev.device_id, dev.prefix_image);
    for (void*& ptr : dev.prompt_images) free_device_bytes(dev.device_id, ptr);
    dev.prefix_valid = 0;
    free_device_bytes(dev.device_id, dev.deltanet_state_buf);
    free_device_bytes(dev.device_id, dev.deltanet_backup_buf);
    free_device_bytes(dev.device_id, dev.ple_conv_state_buf);
    free_device_bytes(dev.device_id, dev.ple_conv_backup_buf);
    free_device_bytes(dev.device_id, dev.d_all_indexer_bt_buf);
    dev.d_all_indexer_block_tables = nullptr;
    for (void*& p : dev.qsa_kv_allocs) {
      free_device_bytes(dev.device_id, p);
    }
    dev.qsa_kv_allocs.clear();
    dev.qsa_caches.clear();
    dev.qsa_indexer_tails_pool.clear();
    dev.qsa_indexer_tail_pos_pool.clear();
    dev.qsa_indexer_tail_len_pool.clear();
    dev.d_layer_block_tables.clear();
    dev.qsa_tail_backups.clear();
    dev.dn_ssm_pools.clear();
    dev.dn_conv_pools.clear();
  }

  void publish_telemetry() {
    if (!telemetry) return;
    EngineTelemetry eng;
    eng.model_id = model_cfg.hf_repo_id;
    eng.profile = profile_name(rt_cfg.profile);
    eng.kv_mode = kv_mode_name(rt_cfg.kv_mode);
    eng.engram_mode = engram_mode_name(rt_cfg.engram_mode);
    eng.mtp_steps = mtp.active_steps();
    eng.max_context = rt_cfg.max_context;
    eng.max_batch_size = static_cast<uint32_t>(max_slots);
    eng.active_batch_size = active_batch_size.load();
    eng.p2p_enabled = comm.topology().p2p_0_to_1 && comm.topology().p2p_1_to_0;
    eng.transport = (comm.topology().active_transport == comm::CommTransport::PeerP2P)
                        ? "p2p"
                        : "pinned_wc";
    eng.cuda_graph_active = any_cuda_graph_captured();
    eng.ready = ready.load(std::memory_order_relaxed);
    eng.active_requests = active_requests.load();
    eng.queued_requests = queued_requests.load();
    eng.optimizations = snapshot_optimizations();
    telemetry->update_engine_state(eng);

    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    for (int g = 0; g < 2; ++g) {
      gpus[static_cast<size_t>(g)].vram_bd.arena_peak_mb =
          static_cast<double>(gpus[static_cast<size_t>(g)].arena.peak_bytes()) / kMiB;
      telemetry->update_vram_breakdown(g, gpus[static_cast<size_t>(g)].vram_bd);
    }

    const auto engram_st = engram.stats();
    const auto kv_st = kv_tier.stats();
    const auto radix_st = radix_cache.stats();
    const auto comm_st = comm.stats();

    HostRamBreakdown rbd;
    rbd.engram_mb = static_cast<double>(engram.ram_usage_bytes()) / kMiB;
    rbd.embed_mb = static_cast<double>(host_embed_pinned.nbytes) / kMiB;
    rbd.vit_mb = static_cast<double>(vision_streamer.pinned_ram_bytes()) / kMiB;
    rbd.cold_kv_mb = static_cast<double>(kv_tier.cold_ram_bytes()) / kMiB;
    rbd.radix_l1_mb = static_cast<double>(radix_st.l1_ram_bytes) / kMiB;
    rbd.radix_l2_used_gb = static_cast<double>(radix_st.l2_nvme_bytes) / kGiB;
    telemetry->update_ram_breakdown(rbd);

    TierTelemetry tiers;
    tiers.qsa_hot_kv_hit_rate = kv_st.hot_hit_rate;
    tiers.qsa_miss_fetch_avg_us = kv_st.avg_miss_fetch_us;
    tiers.engram_cache_hit_rate = engram_st.cache_hit_rate;
    tiers.engram_lookup_avg_us = engram_st.avg_lookup_us;
    tiers.radix_prefix_hit_rate = radix_st.hit_rate;
    {
      std::lock_guard<std::mutex> lock(stats_mu);
      tiers.vit_last_encode_ms = last_vit_encode_ms;
      tiers.vit_stream_h2d_ms = last_vit_stream_h2d_ms;
    }
    telemetry->update_tier_metrics(tiers);
    host::telemetry_update_io_uring_hit_rate(*telemetry, engram_st.cache_hit_rate);

    {
      std::lock_guard<std::mutex> lock(stats_mu);
      inf_stats.mtp_accept_rate = mtp.acceptance_rate();
      inf_stats.mtp_avg_accepted_tokens = mtp.avg_accepted_tokens();
      inf_stats.allreduce_avg_us = comm_st.avg_allreduce_us;
      telemetry->update_inference_metrics(inf_stats);
    }
  }

  // Transactionally allocate physical KV/Indexer blocks for `slot_id` up to `required_tokens`
  // and async-sync the newly mapped range to both GPUs' `d_all_indexer_block_tables`.
  bool ensure_and_sync_slot_blocks(int32_t slot_id, int32_t required_tokens) {
    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
    const int32_t req_blks = (required_tokens + blk_sz - 1) / blk_sz;
    int32_t first_new = 0;
    int32_t new_cnt = 0;
    if (!block_allocator.ensure_blocks(slot_id, req_blks, first_new, new_cnt)) {
      return false;
    }
    if (new_cnt <= 0) return true;

    const int32_t* src_tbl = block_allocator.slot_table_data(slot_id);
    // The indexer and cold KV are addressed by physical ID. Track every
    // allocation, including draft lookahead and partial restore attempts.
    auto& parked = slots[static_cast<size_t>(slot_id)].parked_prompt;
    if (parked.logits) {
      const int32_t end = *std::max_element(src_tbl + first_new, src_tbl + first_new + new_cnt) + 1;
      parked.overwritten = std::max(parked.overwritten, end);
      if (!parked.can_repair(end, blk_sz)) parked = {};
    }
    const int64_t row_off = static_cast<int64_t>(slot_id) * max_blocks_per_slot + first_new;
    auto* shadow = static_cast<int32_t*>(h_bt_shadow.host_ptr);
    std::memcpy(shadow + row_off, src_tbl + first_new, static_cast<size_t>(new_cnt) * sizeof(int32_t));

    const size_t patch_bytes = static_cast<size_t>(new_cnt) * sizeof(int32_t);
    Status st = run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      return cuda_memcpy_async(dev.d_all_indexer_block_tables + row_off, shadow + row_off,
                               patch_bytes, MemorySpace::Device, MemorySpace::PinnedHost,
                               dev.compute_stream.native_handle());
    });
    return st.is_ok();
  }

  // Clear this slot on both GPUs. Only a checked idle restore may keep
  // the leading part of its hot KV table. Always rebuild the indexer row.
  Status reset_slot_device_states(int32_t slot_id, int32_t keep_hot = 0) {
    if (keep_hot < 0 || keep_hot > max_blocks_per_slot)
      return Status::error("Invalid hot prefix length");
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    const int64_t row_off = static_cast<int64_t>(slot_id) * max_blocks_per_slot;
    const size_t row_bytes = static_cast<size_t>(max_blocks_per_slot) * sizeof(int32_t);
    if (h_bt_shadow.host_ptr) {
      std::memset(static_cast<int32_t*>(h_bt_shadow.host_ptr) + row_off, 0xFF, row_bytes);
    }
    return run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      void* cs = dev.compute_stream.native_handle();
      Status cleared = Status::ok();
      auto clear = [&](void* data, size_t size, int value = 0) {
        if (cleared) cleared = memset_device_byte(dev.device_id, data, value, size, cs);
      };
      for (size_t i = 0; i < dev.dn_ssm_pools.size(); ++i) {
        auto ssm = dev.dn_ssm_pools[i].slice_dim0(slot_id, 1);
        auto conv = dev.dn_conv_pools[i].slice_dim0(slot_id, 1);
        clear(ssm.data, ssm.nbytes());
        clear(conv.data, conv.nbytes());
      }
      auto ple_s = dev.ple_slot_state(slot_id);
      clear(ple_s.data, ple_s.nbytes());
      if (dev.d_all_indexer_block_tables) {
        clear(dev.d_all_indexer_block_tables + row_off, row_bytes, 0xFF);
      }
      for (size_t q = 0; q < dev.qsa_caches.size(); ++q) {
        auto tail_s = dev.qsa_indexer_tails_pool[q].slice_dim0(slot_id, 1);
        clear(tail_s.data, tail_s.nbytes());
        clear(dev.qsa_indexer_tail_pos_pool[q] + slot_id * 3, 3 * sizeof(int32_t));
        clear(dev.qsa_indexer_tail_len_pool[q] + slot_id, sizeof(int32_t));
        if (is_tiered && dev.d_layer_block_tables[q]) {
          clear(dev.d_layer_block_tables[q] + row_off + keep_hot,
                row_bytes - size_t(keep_hot) * sizeof(int32_t), 0xFF);
        }
      }
      auto drained = dev.compute_stream.synchronize();
      return cleared ? drained : cleared;
    });
  }

  // Reset ONLY MTP QSA layer (qsa_caches.back()) state for `slot_id` when re-enabling B=1 MTP
  // after a conversation participated in batched B>=2 decode.
  void reset_slot_mtp_cache(int32_t slot_id) {
    if (gpus[0].qsa_caches.size() <= qsa_layer_indices.size()) return;
    const size_t mtp_q = gpus[0].qsa_caches.size() - 1;
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    const int64_t row_off = static_cast<int64_t>(slot_id) * max_blocks_per_slot;
    const size_t row_bytes = static_cast<size_t>(max_blocks_per_slot) * sizeof(int32_t);
    if (is_tiered) {
      const int32_t cnt = block_allocator.slot_blocks(slot_id);
      if (cnt > 0) {
        const int32_t* tbl = block_allocator.slot_table_data(slot_id);
        host::kv_tier_release_phys_blocks(kv_tier, 0, static_cast<int32_t>(mtp_q), tbl, cnt);
        host::kv_tier_release_phys_blocks(kv_tier, 1, static_cast<int32_t>(mtp_q), tbl, cnt);
      }
    }
    run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      void* cs = dev.compute_stream.native_handle();
      auto tail_s = dev.qsa_indexer_tails_pool[mtp_q].slice_dim0(slot_id, 1);
      memset_device_zero(dev.device_id, tail_s.data, tail_s.nbytes(), cs);
      memset_device_zero(dev.device_id, dev.qsa_indexer_tail_pos_pool[mtp_q] + slot_id * 3,
                         3 * sizeof(int32_t), cs);
      memset_device_zero(dev.device_id, dev.qsa_indexer_tail_len_pool[mtp_q] + slot_id,
                         sizeof(int32_t), cs);
      if (is_tiered && dev.d_layer_block_tables[mtp_q]) {
        memset_device_byte(dev.device_id, dev.d_layer_block_tables[mtp_q] + row_off, 0xFF,
                           row_bytes, cs);
      }
      return dev.compute_stream.synchronize();
    });
  }

  // Transfer the first 'keep' mappings to an admitted slot with identical
  // physical IDs. With keep=0, invalidate everything before a different
  // admission (including a cancellation before initialization).
  void consume_idle_mappings(int32_t keep = 0) {
    const int32_t count = static_cast<int32_t>(idle_hot_phys.size());
    if (keep < count) {
      for (int g = 0; g < 2; ++g) {
        for (size_t q = 0; q < gpus[g].qsa_caches.size(); ++q) {
          host::kv_tier_release_phys_blocks(kv_tier, g, q, idle_hot_phys.data() + keep, count - keep);
        }
      }
    }
    idle_hot_phys.clear();
  }

  bool release_slot_resources(int32_t slot_id, bool retain_hot = false) {
    consume_idle_mappings();
    bool drained = true;
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    if (is_tiered) {
      // Ensure any in-flight D2H cold-RAM archive finishes BEFORE freeing physical IDs / hot slots!
      drained = run_dual_gpu([&](int g) -> Status {
        auto& dev = gpus[static_cast<size_t>(g)];
        auto st = dev.copy_stream.synchronize();
        dev.kv_copy_ev_recorded = false;
        if (!st || !retain_hot) return st;
        return dev.compute_stream.synchronize();
      }).is_ok();
    }

    std::vector<int32_t> freed_phys;
    block_allocator.free_slot(slot_id, &freed_phys);

    if (drained && retain_hot && slot_id == 0 && block_allocator.allocated_total() == 0 &&
        identity_mapping(freed_phys.data(), static_cast<int32_t>(freed_phys.size())) &&
        !std::getenv("AIT_DISABLE_IDLE_HOT")) {
      idle_hot_phys = std::move(freed_phys);
      return true;
    }

    if (is_tiered && !freed_phys.empty()) {
      const int32_t n_qsa = static_cast<int32_t>(gpus[0].qsa_caches.size());
      for (int g = 0; g < 2; ++g) {
        for (int32_t q = 0; q < n_qsa; ++q) {
          host::kv_tier_release_phys_blocks(kv_tier, g, q, freed_phys.data(),
                                            static_cast<int32_t>(freed_phys.size()));
        }
      }
      // Clear device tiered block table row for this slot so no stale hot slot pointers remain
      const int64_t row_off = static_cast<int64_t>(slot_id) * max_blocks_per_slot;
      const size_t row_bytes = static_cast<size_t>(max_blocks_per_slot) * sizeof(int32_t);
      const auto cleared = run_dual_gpu([&](int g) -> Status {
        auto& dev = gpus[static_cast<size_t>(g)];
        void* cs = dev.compute_stream.native_handle();
        for (int32_t q = 0; q < n_qsa; ++q) {
          if (dev.d_layer_block_tables[static_cast<size_t>(q)]) {
            auto st = memset_device_byte(dev.device_id, dev.d_layer_block_tables[q] + row_off,
                                         0xFF, row_bytes, cs);
            if (!st) return st;
          }
        }
        return dev.compute_stream.synchronize();
      });
      drained = drained && cleared.is_ok();
    }
    return drained;
  }

  // Allocate ephemeral burst-verify replay buffers (M in 17..64) from existing DeviceArena
  // inside the caller's ArenaScope (~25 MiB/GPU temporary, 0 MiB extra permanent VRAM!).
  Status allocate_burst_replay(int g, int32_t M, VerifyReplayBuffers& out) {
    auto& dev = gpus[static_cast<size_t>(g)];
    const int32_t HC_DIM = model_cfg.hc_stream_dim();
    const int32_t n_dn = std::max<int32_t>(1, model_cfg.num_deltanet_layers());
    const int32_t n_qsa = std::max<int32_t>(1, model_cfg.num_qsa_layers());
    const int32_t v_local = std::max<int32_t>(1, model_cfg.deltanet_num_v_heads / 2);
    const int32_t kd = model_cfg.deltanet_key_head_dim;
    const int32_t vd = model_cfg.deltanet_value_head_dim;
    const int32_t qkv_dim_local =
        ((model_cfg.deltanet_num_k_heads * kd) * 2 + model_cfg.deltanet_num_v_heads * vd) / 2;
    const int32_t z_dim_local = v_local * vd;
    const int32_t idx_hkv = model_cfg.qsa_indexer_kv_heads;
    const int32_t idx_hd = model_cfg.qsa_indexer_head_dim;

    out.d_engram = dev.arena.alloc_tensor({M, model_cfg.engram_embed_dim}, DType::BF16);
    out.verify_ple_hc_in = dev.arena.alloc_tensor({M, HC_DIM}, DType::BF16);
    out.d_h39_verify = dev.arena.alloc_tensor({M, HC_DIM}, DType::BF16);
    if (out.d_engram.empty() || out.verify_ple_hc_in.empty() || out.d_h39_verify.empty()) {
      return Status::error("GPU DeviceArena exhausted allocating burst verify replay headers");
    }
    out.dn_qkv.resize(static_cast<size_t>(n_dn));
    out.dn_z.resize(static_cast<size_t>(n_dn));
    out.dn_a.resize(static_cast<size_t>(n_dn));
    out.dn_b.resize(static_cast<size_t>(n_dn));
    for (int32_t i = 0; i < n_dn; ++i) {
      out.dn_qkv[static_cast<size_t>(i)] = dev.arena.alloc_tensor({1, M, qkv_dim_local}, DType::BF16);
      out.dn_z[static_cast<size_t>(i)] = dev.arena.alloc_tensor({1, M, z_dim_local}, DType::BF16);
      out.dn_a[static_cast<size_t>(i)] = dev.arena.alloc_tensor({1, M, v_local}, DType::BF16);
      out.dn_b[static_cast<size_t>(i)] = dev.arena.alloc_tensor({1, M, v_local}, DType::BF16);
      if (out.dn_qkv[static_cast<size_t>(i)].empty() || out.dn_z[static_cast<size_t>(i)].empty() ||
          out.dn_a[static_cast<size_t>(i)].empty() || out.dn_b[static_cast<size_t>(i)].empty()) {
        return Status::error("GPU DeviceArena exhausted allocating burst DeltaNet replay");
      }
    }
    out.qsa_idx_k.resize(static_cast<size_t>(n_qsa));
    for (int32_t q = 0; q < n_qsa; ++q) {
      out.qsa_idx_k[static_cast<size_t>(q)] =
          dev.arena.alloc_tensor({1, M, idx_hkv, idx_hd}, DType::BF16);
      if (out.qsa_idx_k[static_cast<size_t>(q)].empty()) {
        return Status::error("GPU DeviceArena exhausted allocating burst QSA replay");
      }
    }
    return Status::ok();
  }

  bool compact_embeddings(bool prefill, int32_t tokens) const {
    return (prefill || tokens > kMaxSoloVerifyM) && tokens >= 16 && model_cfg.hc_count == 4 &&
           model_cfg.hidden_size == 2048;
  }

  // Splice vision rows before expanding the embeddings on either CPU or GPU.
  void gather_hc4_embeddings(const int32_t* token_ids,
                             int32_t num_tokens,
                             uint16_t* dst_hc4_bf16,
                             const std::vector<uint16_t>* vis_embeds_bf16 = nullptr,
                             size_t* vis_cursor = nullptr,
                             bool compact = false) const {
    const int32_t H = model_cfg.hidden_size;  // 2048
    const int32_t C = compact ? 1 : model_cfg.hc_count;
    const size_t row_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
    const size_t num_vis =
        vis_embeds_bf16 ? (vis_embeds_bf16->size() / static_cast<size_t>(H)) : 0;

    for (int32_t t = 0; t < num_tokens; ++t) {
      const int32_t tid = token_ids[t];
      uint16_t* row_dst = dst_hc4_bf16 + static_cast<size_t>(t) * static_cast<size_t>(C * H);

      const uint16_t* src = nullptr;
      if (vis_embeds_bf16 && vis_cursor &&
          (tid == model_cfg.image_token_id || tid == model_cfg.video_token_id) &&
          *vis_cursor < num_vis) {
        src = vis_embeds_bf16->data() + (*vis_cursor) * static_cast<size_t>(H);
        ++(*vis_cursor);
      } else if (embed_table_bf16 && tid >= 0 && tid < embed_vocab_size) {
        src = embed_table_bf16 + static_cast<size_t>(tid) * static_cast<size_t>(H);
      }

      if (src) {
        for (int32_t s = 0; s < C; ++s) {
          std::memcpy(row_dst + static_cast<size_t>(s) * static_cast<size_t>(H), src, row_bytes);
        }
      } else {
        std::memset(row_dst, 0, static_cast<size_t>(C) * row_bytes);
      }
    }
  }

  // Execute one QSA attention block for a single slot `slot_id` (used by Chunked Prefill,
  // B=1 Decode/MTP/Burst main layers 0..9, and B=1 MTP layer 10!).
  Status run_qsa_attention_block(int g,
                                 int32_t slot_id,
                                 int32_t qsa_cache_idx,
                                 const LayerDeviceWeights& lw,
                                 const TensorView& d_x,
                                 const TensorView& d_pos,
                                 int32_t start_pos,
                                 int32_t num_tokens,
                                 bool is_prefill,
                                 bool use_fp16_acc,
                                 TensorView& d_partial,
                                 void* ws,
                                 size_t ws_bytes,
                                 bool kv_only = false,
                                 bool graph_capture_mode = false,
                                 bool save_verify_replay = false,
                                 const int32_t* dyn_sp = nullptr,
                                 const int32_t* dyn_sl = nullptr,
                                 bool match_solo = false,
                                 bool allow_burst_int8 = false,
                                 bool use_prefill_attn_override = false,
                                 const TensorView* burst_idx_k_dst = nullptr) {
    auto& dev = gpus[static_cast<size_t>(g)];
    ArenaScope qsa_scope(dev.arena);
    void* cs = dev.compute_stream.native_handle();
    void* xs = dev.copy_stream.native_handle();
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    auto cache = dev.make_slot_qsa_view(qsa_cache_idx, slot_id, start_pos, max_blocks_per_slot,
                                        is_tiered, dyn_sp, dyn_sl);
    const int8_t dev_id = static_cast<int8_t>(dev.device_id);

    const int32_t qsa_hq_local = model_cfg.qsa_num_attention_heads / 2;   // 8
    const int32_t qsa_hkv_local = model_cfg.qsa_num_key_value_heads / 2;  // 1
    const int32_t qsa_hd = model_cfg.qsa_head_dim;                        // 256
    const float qsa_scale = 1.0f / std::sqrt(static_cast<float>(qsa_hd));
    const int32_t idx_hq = model_cfg.qsa_indexer_n_heads;                 // 4
    const int32_t idx_hkv = model_cfg.qsa_indexer_kv_heads;               // 1
    const int32_t idx_hd = model_cfg.qsa_indexer_head_dim;                // 128

    const bool use_fixed = (!is_prefill && dev.dec.allocated && num_tokens <= kMaxDecodeM);
    const bool direct_replay_idx_k =
        (save_verify_replay && dev.dec.allocated && num_tokens <= kMaxSoloVerifyM &&
         qsa_cache_idx >= 0 &&
         static_cast<size_t>(qsa_cache_idx) < dev.dec.verify_qsa_idx_k.size());
    const bool burst_replay_idx_k =
        (save_verify_replay && burst_idx_k_dst != nullptr && !burst_idx_k_dst->empty());

    TensorView d_qgate, d_q, d_gate, d_idx_q, d_attn_out;
    TensorView d_k, d_v, d_idx_qk, d_idx_k;
    if (use_fixed) {
      if (!kv_only) {
        d_qgate = TensorView::make_contiguous(
            dev.dec.d_qgate.data, {num_tokens, qsa_hq_local, 2 * qsa_hd}, DType::BF16,
            MemorySpace::Device, dev_id);
        d_q = TensorView::make_contiguous(
            dev.dec.d_q.data, {num_tokens, qsa_hq_local, qsa_hd}, DType::BF16,
            MemorySpace::Device, dev_id);
        d_gate = TensorView::make_contiguous(
            dev.dec.d_gate.data, {num_tokens, qsa_hq_local, qsa_hd}, DType::BF16,
            MemorySpace::Device, dev_id);
        d_idx_q = TensorView::make_contiguous(
            dev.dec.d_idx_q.data, {num_tokens, idx_hq, idx_hd}, DType::BF16,
            MemorySpace::Device, dev_id);
        d_attn_out = TensorView::make_contiguous(
            dev.dec.d_attn_out.data, {1, num_tokens, qsa_hq_local, qsa_hd}, DType::BF16,
            MemorySpace::Device, dev_id);
      }
      d_k = TensorView::make_contiguous(
          dev.dec.d_k.data, {num_tokens, qsa_hkv_local, qsa_hd}, DType::BF16,
          MemorySpace::Device, dev_id);
      d_v = TensorView::make_contiguous(
          dev.dec.d_v.data, {num_tokens, qsa_hkv_local, qsa_hd}, DType::BF16,
          MemorySpace::Device, dev_id);
      d_idx_qk = TensorView::make_contiguous(
          dev.dec.d_idx_qk.data, {num_tokens, (idx_hq + idx_hkv) * idx_hd}, DType::BF16,
          MemorySpace::Device, dev_id);
      void* idx_k_ptr = direct_replay_idx_k
                            ? dev.dec.verify_qsa_idx_k[static_cast<size_t>(qsa_cache_idx)].data
                            : dev.dec.d_idx_k.data;
      d_idx_k = TensorView::make_contiguous(
          idx_k_ptr, {1, num_tokens, idx_hkv, idx_hd}, DType::BF16, MemorySpace::Device, dev_id);
    } else {
      if (!kv_only) {
        d_qgate = dev.arena.alloc_tensor({num_tokens, qsa_hq_local, 2 * qsa_hd}, DType::BF16);
        d_q = dev.arena.alloc_tensor({num_tokens, qsa_hq_local, qsa_hd}, DType::BF16);
        d_gate = dev.arena.alloc_tensor({num_tokens, qsa_hq_local, qsa_hd}, DType::BF16);
        d_idx_q = dev.arena.alloc_tensor({num_tokens, idx_hq, idx_hd}, DType::BF16);
        d_attn_out = dev.arena.alloc_tensor({1, num_tokens, qsa_hq_local, qsa_hd}, DType::BF16);
      }
      d_k = dev.arena.alloc_tensor({num_tokens, qsa_hkv_local, qsa_hd}, DType::BF16);
      d_v = dev.arena.alloc_tensor({num_tokens, qsa_hkv_local, qsa_hd}, DType::BF16);
      d_idx_qk = dev.arena.alloc_tensor({num_tokens, (idx_hq + idx_hkv) * idx_hd}, DType::BF16);
      d_idx_k = burst_replay_idx_k
                    ? TensorView::make_contiguous(burst_idx_k_dst->data,
                                                  {1, num_tokens, idx_hkv, idx_hd}, DType::BF16,
                                                  MemorySpace::Device, dev_id)
                    : (direct_replay_idx_k
                           ? TensorView::make_contiguous(
                                 dev.dec.verify_qsa_idx_k[static_cast<size_t>(qsa_cache_idx)].data,
                                 {1, num_tokens, idx_hkv, idx_hd}, DType::BF16, MemorySpace::Device,
                                 dev_id)
                           : dev.arena.alloc_tensor({1, num_tokens, idx_hkv, idx_hd}, DType::BF16));
    }

    auto int8_linear_mode = [](const QuantLinearDesc& w, const Int8PrefillPolicy& pol,
                               int32_t& out_gsize, bool& out_marlin_perm) -> bool {
      if (!pol.enabled) return false;
      if ((w.scheme == QuantScheme::W8A16_G128 || w.scheme == QuantScheme::W8A16_PerChannel) &&
          w.qweight.dtype == DType::INT8 && pol.dense_w8) {
        const int32_t wg = (w.scheme == QuantScheme::W8A16_PerChannel || w.group_size <= 0 ||
                            w.group_size >= w.in_features)
                               ? 128
                               : w.group_size;
        if (wg == 128 && (w.in_features % 128) == 0 && (w.out_features & 1) == 0) {
          out_gsize = 128;
          out_marlin_perm = false;
          return true;
        }
      }
      if ((w.scheme == QuantScheme::MarlinW4A16_G64 || w.scheme == QuantScheme::MarlinW4A16_G128) &&
          pol.dense_w4) {
        const int32_t wg = (w.group_size > 0)
                               ? w.group_size
                               : ((w.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
        if ((wg == 64 || wg == 128) && (w.in_features % wg) == 0 && (w.out_features % 64) == 0) {
          out_gsize = wg;
          out_marlin_perm = true;
          return true;
        }
      }
      return false;
    };

    const auto i8_pol = get_int8_prefill_policy();
    const bool use_int8_qsa =
        ((is_prefill && (num_tokens >= 64)) || allow_burst_int8) && !match_solo && i8_pol.enabled;

    Status st;
    bool projected = false;
    if (use_fixed && !kv_only && num_tokens >= 1 && num_tokens <= kernels::kDecodeTileRows &&
        qsa_hd == 256 && idx_hd == 128) {
      st = kernels::ops::try_qsa_projections_m1(
          d_x, lw.qsa_q_proj, lw.qsa_k_proj, lw.qsa_v_proj, lw.qsa_index_qk_proj,
          d_q, d_gate, d_k, d_v, d_idx_q, d_idx_k, projected, cs, ws, ws_bytes);
      if (!st) return st;
    }
    if (!projected) {
      int32_t x_gsize = 0;
      bool x_mperm = false;
      bool shared_xi8 = false;
      TensorView d_x_i8, d_x_sc;
      void* rem_ws = ws;
      size_t rem_ws_bytes = ws_bytes;
      if (use_int8_qsa && int8_linear_mode(lw.qsa_k_proj, i8_pol, x_gsize, x_mperm) &&
          ws != nullptr) {
        const int32_t K = lw.qsa_k_proj.in_features;
        const size_t xi8_b = (static_cast<size_t>(num_tokens) * K + 255ULL) & ~255ULL;
        const size_t xsc_b =
            (static_cast<size_t>(K / x_gsize) * num_tokens * sizeof(float) + 255ULL) & ~255ULL;
        if (ws_bytes >= xi8_b + xsc_b + (4ULL << 20)) {
          uint8_t* pws = reinterpret_cast<uint8_t*>(ws);
          d_x_i8 = TensorView::make_contiguous(pws, {num_tokens, K}, DType::INT8,
                                               MemorySpace::Device, dev_id);
          d_x_sc = TensorView::make_contiguous(pws + xi8_b, {K / x_gsize, num_tokens}, DType::FP32,
                                               MemorySpace::Device, dev_id);
          st = kernels::ops::quant_bf16_to_int8_groupwise(d_x, d_x_i8, d_x_sc, x_gsize, x_mperm, cs);
          if (!st) return st;
          shared_xi8 = true;
          rem_ws = pws + xi8_b + xsc_b;
          rem_ws_bytes = ws_bytes - (xi8_b + xsc_b);
        }
      }

      auto run_qsa_sibling = [&](const QuantLinearDesc& w, TensorView& out, bool allow_i8,
                                 bool fallback_fp16) -> Status {
        int32_t wg = 0;
        bool wm = false;
        if (shared_xi8 && allow_i8 && int8_linear_mode(w, i8_pol, wg, wm) &&
            wg == x_gsize && wm == x_mperm) {
          return kernels::ops::quant_linear_int8_bf16(d_x_i8, d_x_sc, x_gsize, x_mperm, w, out, cs);
        }
        return kernels::ops::quant_linear_bf16(d_x, w, out, fallback_fp16, rem_ws, rem_ws_bytes,
                                               cs, match_solo);
      };

      if (!kv_only) {
        st = run_qsa_sibling(lw.qsa_q_proj, d_qgate, true, use_fp16_acc);
        if (!st) return st;
        st = kernels::ops::qsa_split_q_gate_bf16(d_qgate, d_q, d_gate, cs);
        if (!st) return st;
      }
      st = run_qsa_sibling(lw.qsa_k_proj, d_k, true, use_fp16_acc);
      if (!st) return st;
      st = run_qsa_sibling(lw.qsa_v_proj, d_v, true, use_fp16_acc);
      if (!st) return st;
      st = run_qsa_sibling(lw.qsa_index_qk_proj, d_idx_qk, i8_pol.index_qk, false);
      if (!st) return st;

      const size_t q_row_bytes = static_cast<size_t>(idx_hq * idx_hd) * sizeof(uint16_t);
      const size_t k_row_bytes = static_cast<size_t>(idx_hkv * idx_hd) * sizeof(uint16_t);
      const size_t qk_pitch = q_row_bytes + k_row_bytes;
      if (!kv_only) {
        st = memcpy_2d_device_async(d_idx_q.data, q_row_bytes, d_idx_qk.data, qk_pitch, q_row_bytes,
                                    static_cast<size_t>(num_tokens), dev.device_id, cs);
        if (!st) return st;
      }
      st = memcpy_2d_device_async(d_idx_k.data, k_row_bytes,
                                  static_cast<const uint8_t*>(d_idx_qk.data) + q_row_bytes, qk_pitch,
                                  k_row_bytes, static_cast<size_t>(num_tokens), dev.device_id, cs);
      if (!st) return st;
    }

    if (!kv_only) {
      st = kernels::ops::qsa_norm_mrope_bf16(
          d_q, d_k, d_idx_q, lw.qsa_q_norm, lw.qsa_k_norm, lw.qsa_idx_q_norm,
          {d_pos.as<int32_t>(), num_tokens}, model_cfg, cs);
      if (!st) return st;
    } else {
      st = kernels::ops::rmsnorm_bf16(d_k, lw.qsa_k_norm, d_k, model_cfg.rms_norm_eps, true, 0, cs);
      if (!st) return st;
      TensorView empty_k;
      st = kernels::ops::apply_mrope_bf16(d_k, empty_k, d_pos, model_cfg.rope_theta,
                                          model_cfg.partial_rotary_factor,
                                          model_cfg.mrope_interleaved, model_cfg.mrope_section, cs);
      if (!st) return st;
    }

    // Compress 4-token Indexer K blocks into slot's physical indexer blocks (+ 0..3 tail buffer)
    st = kernels::qsa::qsa_indexer_compress_k_bf16(
        d_idx_k, lw.qsa_idx_k_norm, d_pos, model_cfg.rope_theta, model_cfg.mrope_section,
        model_cfg.rms_norm_eps, cache, start_pos, cs);
    if (!st) return st;

    const int32_t first_blk = start_pos / cache.block_size;
    const int32_t last_blk = (start_pos + num_tokens - 1) / cache.block_size;
    const int32_t num_blks = last_blk - first_blk + 1;
    const bool direct_uva = is_tiered && has_cold_uva(cache);
    std::vector<int32_t> assigned_slots;
    std::vector<int32_t> write_phys_ids;

    // Tiered KV (eager mode only; graph mode handles prepare/archive around cudaGraphLaunch!)
    if (is_tiered && !graph_capture_mode) {
      // Wait for prior copy_stream archive BEFORE preparing write slots (prevents first-eviction race!)
      if (dev.kv_copy_ev_recorded) {
        dev.kv_copy_ev.wait_on(dev.compute_stream);
      }
      std::vector<host::KvPagedBlockRef> refs(static_cast<size_t>(num_blks));
      write_phys_ids.resize(static_cast<size_t>(num_blks));
      for (int32_t i = 0; i < num_blks; ++i) {
        const int32_t lb = first_blk + i;
        const int32_t phys = block_allocator.get_phys(slot_id, lb);
        refs[static_cast<size_t>(i)] = {slot_id, lb, phys, (i == 0 && (start_pos % cache.block_size) != 0)};
        write_phys_ids[static_cast<size_t>(i)] = phys;
      }
      bool any_evicted = false;
      st = host::kv_tier_prepare_write_slots_paged(
          kv_tier, g, qsa_cache_idx, refs.data(), num_blks,
          dev.d_layer_block_tables[static_cast<size_t>(qsa_cache_idx)], max_blocks_per_slot,
          cache.k_pool.data, cache.v_pool.data,
          cache.k_scales.empty() ? nullptr : cache.k_scales.data,
          cache.v_scales.empty() ? nullptr : cache.v_scales.data, cs, assigned_slots, any_evicted);
      if (!st) return st;
      if (direct_uva && any_evicted) {
        // GPU-only stream event wait (ZERO host synchronize!) so cold UVA reads see freshly archived bytes.
        st = host::kv_tier_sync_archive_to_compute(kv_tier, g, qsa_cache_idx, xs, cs);
        if (!st) return st;
      }
    }

    // The copy stream is free after the previous attention. Queue the
    // old cold prefix before it waits for this layer's KV append. This
    // lets DMA overlap intervening layers and the indexer on compute.
    host::KvColdUvaView stage;
    if (is_prefill && !kv_only && !graph_capture_mode && direct_uva && dev.cold_stage &&
        num_tokens >= 1024 && last_blk + 1 > dev.qsa_gpu_slots) {
      st = host::kv_tier_stage_cold_prefix(
          kv_tier, g, qsa_cache_idx, block_allocator.slot_table_data(slot_id), last_blk + 1,
          first_blk, dev.cold_stage, kColdStageBytes, xs, stage);
      if (!st) return st;
      if (stage.max_phys_blocks) {
        st = dev.cold_stage_ev.record(dev.copy_stream);
        if (!st) return st;
      }
    }

    st = kernels::qsa::qsa_kv_append(d_k, d_v, d_idx_k, cache, start_pos, cs);
    if (!st) return st;
    if (!graph_capture_mode) {
      cache.seq_len = std::max(cache.seq_len, start_pos + num_tokens);
      cache.indexer_tail_len = cache.seq_len % cache.block_size;
    }

    if (is_tiered && !graph_capture_mode) {
      dev.kv_write_ev.record(dev.compute_stream);
      dev.kv_write_ev.wait_on(dev.copy_stream);
      st = host::kv_tier_archive_blocks_paged(
          kv_tier, g, qsa_cache_idx, write_phys_ids.data(), assigned_slots.data(), num_blks,
          cache.k_pool.data, cache.v_pool.data,
          cache.k_scales.empty() ? nullptr : cache.k_scales.data,
          cache.v_scales.empty() ? nullptr : cache.v_scales.data, xs);
      if (!st) return st;
      dev.kv_copy_ev.record(dev.copy_stream);
      dev.kv_copy_ev_recorded = true;
    }

    if (kv_only) return Status::ok();

    TensorView d_sel = use_fixed
                           ? TensorView::make_contiguous(
                                 dev.dec.d_sel.data, {num_tokens, model_cfg.qsa_top_k_blocks},
                                 DType::INT32, MemorySpace::Device, dev_id)
                           : dev.arena.alloc_tensor({num_tokens, model_cfg.qsa_top_k_blocks},
                                                    DType::INT32);
    TensorView d_miss;
    TensorView d_miss_cnt;
    if (is_tiered && !direct_uva) {
      d_miss = use_fixed ? TensorView::make_contiguous(
                               dev.dec.d_miss.data, {num_tokens, model_cfg.qsa_top_k_blocks},
                               DType::INT32, MemorySpace::Device, dev_id)
                         : dev.arena.alloc_tensor({num_tokens, model_cfg.qsa_top_k_blocks},
                                                  DType::INT32);
      d_miss_cnt = use_fixed ? TensorView::make_contiguous(dev.dec.d_miss_cnt.data, {num_tokens},
                                                           DType::INT32, MemorySpace::Device, dev_id)
                             : dev.arena.alloc_tensor({num_tokens}, DType::INT32);
    }

    st = kernels::qsa::qsa_indexer_topk(d_idx_q, cache, d_sel, d_miss, d_miss_cnt, ws, ws_bytes, cs);
    if (!st) return st;

    bool subchunked_prefill_done = false;
    if (is_tiered && !graph_capture_mode) {
      const int32_t num_queries_stat = is_prefill ? num_tokens : 1;
      if (direct_uva || !host::kv_tier_has_evictions(kv_tier, g, qsa_cache_idx)) {
        // Direct-UVA zero-host-sync fast path: QSA attention reads cold blocks directly over PCIe 4.0 UVA!
        host::kv_tier_record_hot_hit(kv_tier, num_queries_stat);
      } else {
        const bool use_pinned_mc =
            (dev.h_miss_cnt_stage.host_ptr != nullptr &&
             static_cast<size_t>(num_tokens) * sizeof(int32_t) <= dev.h_miss_cnt_stage.nbytes);
        std::vector<int32_t> h_miss_counts_fb;
        int32_t* h_mc_ptr = nullptr;
        MemorySpace mc_space = MemorySpace::Host;
        if (use_pinned_mc) {
          h_mc_ptr = static_cast<int32_t*>(dev.h_miss_cnt_stage.host_ptr);
          mc_space = MemorySpace::PinnedHost;
        } else {
          h_miss_counts_fb.assign(static_cast<size_t>(num_tokens), 0);
          h_mc_ptr = h_miss_counts_fb.data();
        }
        st = cuda_memcpy_async(h_mc_ptr, d_miss_cnt.data,
                               static_cast<size_t>(num_tokens) * sizeof(int32_t), mc_space,
                               MemorySpace::Device, cs);
        if (!st) return st;
        st = dev.compute_stream.synchronize();
        if (!st) return st;
        int32_t max_row_miss = 0;
        for (int32_t r = 0; r < num_tokens; ++r) {
          max_row_miss = std::max(max_row_miss, h_mc_ptr[r]);
        }
        if (max_row_miss > 0) {
          const size_t total_sel =
              static_cast<size_t>(num_tokens) * static_cast<size_t>(model_cfg.qsa_top_k_blocks);
          const bool use_pinned_sel =
              (dev.h_miss_stage.host_ptr != nullptr && dev.h_sel_stage.host_ptr != nullptr &&
               total_sel <= dev.miss_stage_elems);
          std::vector<int32_t> all_misses_fb, all_sel_fb;
          int32_t* all_misses_ptr = nullptr;
          int32_t* all_sel_ptr = nullptr;
          MemorySpace sel_space = MemorySpace::Host;
          if (use_pinned_sel) {
            all_misses_ptr = static_cast<int32_t*>(dev.h_miss_stage.host_ptr);
            all_sel_ptr = static_cast<int32_t*>(dev.h_sel_stage.host_ptr);
            sel_space = MemorySpace::PinnedHost;
          } else {
            all_misses_fb.assign(total_sel, -1);
            all_sel_fb.assign(total_sel, -1);
            all_misses_ptr = all_misses_fb.data();
            all_sel_ptr = all_sel_fb.data();
          }
          st = cuda_memcpy_async(all_misses_ptr, d_miss.data, total_sel * sizeof(int32_t),
                                 sel_space, MemorySpace::Device, xs);
          if (!st) return st;
          st = cuda_memcpy_async(all_sel_ptr, d_sel.data, total_sel * sizeof(int32_t),
                                 sel_space, MemorySpace::Device, xs);
          if (!st) return st;
          st = dev.copy_stream.synchronize();
          if (!st) return st;

          // O(1) generation-stamp deduplication (ZERO hash-table mallocs & ZERO 1M duplicate LRU touches!)
          if (static_cast<int32_t>(dev.miss_seen_gen.size()) < max_blocks_per_slot) {
            dev.miss_seen_gen.assign(static_cast<size_t>(max_blocks_per_slot), 0);
            dev.prot_seen_gen.assign(static_cast<size_t>(max_blocks_per_slot), 0);
          }
          auto next_gen = [&]() -> uint32_t {
            uint32_t g_val = ++dev.seen_gen_counter;
            if (g_val == 0) {
              std::fill(dev.miss_seen_gen.begin(), dev.miss_seen_gen.end(), 0);
              std::fill(dev.prot_seen_gen.begin(), dev.prot_seen_gen.end(), 0);
              g_val = ++dev.seen_gen_counter;
            }
            return g_val;
          };
          const uint32_t gen = next_gen();

          auto& dedup_misses = dev.dedup_misses_scratch;
          auto& protected_phys = dev.protected_phys_scratch;
          dedup_misses.clear();
          protected_phys.clear();

          for (int32_t r = 0; r < num_tokens; ++r) {
            const int32_t cnt =
                std::clamp<int32_t>(h_mc_ptr[r], 0, model_cfg.qsa_top_k_blocks);
            const size_t row_base = static_cast<size_t>(r) * model_cfg.qsa_top_k_blocks;
            for (int32_t k = 0; k < cnt; ++k) {
              const int32_t bid = all_misses_ptr[row_base + k];
              const int32_t phys = block_allocator.get_phys(slot_id, bid);
              if (bid >= 0 && phys >= 0 && phys < max_blocks_per_slot &&
                  dev.miss_seen_gen[static_cast<size_t>(phys)] != gen) {
                dev.miss_seen_gen[static_cast<size_t>(phys)] = gen;
                dedup_misses.push_back({slot_id, bid, phys, false});
              }
            }
          }
          for (int32_t pid : write_phys_ids) {
            if (pid >= 0 && pid < max_blocks_per_slot &&
                dev.prot_seen_gen[static_cast<size_t>(pid)] != gen) {
              dev.prot_seen_gen[static_cast<size_t>(pid)] = gen;
              protected_phys.push_back(pid);
            }
          }
          for (size_t idx = 0; idx < total_sel; ++idx) {
            const int32_t bid = all_sel_ptr[idx];
            if (bid < 0) continue;
            const int32_t pid = block_allocator.get_phys(slot_id, bid);
            if (pid >= 0 && pid < max_blocks_per_slot &&
                dev.prot_seen_gen[static_cast<size_t>(pid)] != gen) {
              dev.prot_seen_gen[static_cast<size_t>(pid)] = gen;
              protected_phys.push_back(pid);
            }
          }

          // Guard against ultra-long (>84K) adversarial prefill chunks whose union of selected
          // blocks exceeds the GPU hot pool capacity: greedily sub-slice queries [q0, q1) so
          // each sub-slice's union fits cleanly inside safe_pool_cap (zero self-eviction!).
          const size_t safe_pool_cap =
              static_cast<size_t>(std::max<int32_t>(1, dev.qsa_gpu_slots - 32));
          if ((is_prefill || use_prefill_attn_override) && !dedup_misses.empty() &&
              protected_phys.size() > safe_pool_cap) {
            subchunked_prefill_done = true;
            const size_t out_row_bytes =
                static_cast<size_t>(qsa_hq_local) * static_cast<size_t>(qsa_hd) * sizeof(uint16_t);
            std::vector<int32_t> row_new_phys;
            row_new_phys.reserve(static_cast<size_t>(model_cfg.qsa_top_k_blocks));
            int32_t q0 = 0;
            while (q0 < num_tokens) {
              const uint32_t sgen = next_gen();
              protected_phys.clear();
              for (int32_t pid : write_phys_ids) {
                if (pid >= 0 && pid < max_blocks_per_slot &&
                    dev.prot_seen_gen[static_cast<size_t>(pid)] != sgen) {
                  dev.prot_seen_gen[static_cast<size_t>(pid)] = sgen;
                  protected_phys.push_back(pid);
                }
              }
              int32_t q1 = q0;
              while (q1 < num_tokens) {
                row_new_phys.clear();
                const uint32_t rgen = next_gen();
                const size_t row_base =
                    static_cast<size_t>(q1) * static_cast<size_t>(model_cfg.qsa_top_k_blocks);
                for (int32_t k = 0; k < model_cfg.qsa_top_k_blocks; ++k) {
                  const int32_t bid = all_sel_ptr[row_base + k];
                  if (bid < 0) continue;
                  const int32_t phys = block_allocator.get_phys(slot_id, bid);
                  if (phys >= 0 && phys < max_blocks_per_slot &&
                      dev.prot_seen_gen[static_cast<size_t>(phys)] != sgen &&
                      dev.miss_seen_gen[static_cast<size_t>(phys)] != rgen) {
                    dev.miss_seen_gen[static_cast<size_t>(phys)] = rgen;
                    row_new_phys.push_back(phys);
                  }
                }
                if (q1 > q0 && protected_phys.size() + row_new_phys.size() > safe_pool_cap) {
                  break;
                }
                for (int32_t pid : row_new_phys) {
                  dev.prot_seen_gen[static_cast<size_t>(pid)] = sgen;
                  protected_phys.push_back(pid);
                }
                ++q1;
              }
              const int32_t sq = q1 - q0;
              const uint32_t mgen = next_gen();
              dedup_misses.clear();
              for (int32_t r = q0; r < q1; ++r) {
                const size_t row_base =
                    static_cast<size_t>(r) * static_cast<size_t>(model_cfg.qsa_top_k_blocks);
                for (int32_t k = 0; k < model_cfg.qsa_top_k_blocks; ++k) {
                  const int32_t bid = all_sel_ptr[row_base + k];
                  if (bid < 0) continue;
                  const int32_t phys = block_allocator.get_phys(slot_id, bid);
                  if (phys >= 0 && phys < max_blocks_per_slot &&
                      dev.miss_seen_gen[static_cast<size_t>(phys)] != mgen) {
                    dev.miss_seen_gen[static_cast<size_t>(phys)] = mgen;
                    if (host::kv_tier_get_hot_slot(kv_tier, g, qsa_cache_idx, phys) < 0) {
                      dedup_misses.push_back({slot_id, bid, phys, false});
                    }
                  }
                }
              }
              if (!dedup_misses.empty()) {
                std::sort(dedup_misses.begin(), dedup_misses.end(),
                          [](const host::KvPagedBlockRef& a, const host::KvPagedBlockRef& b) {
                            return a.idx_phys_blk < b.idx_phys_blk;
                          });
                st = host::kv_tier_resolve_misses_paged(
                    kv_tier, g, qsa_cache_idx, dedup_misses.data(),
                    static_cast<int32_t>(dedup_misses.size()), protected_phys.data(),
                    static_cast<int32_t>(protected_phys.size()),
                    dev.d_layer_block_tables[static_cast<size_t>(qsa_cache_idx)],
                    max_blocks_per_slot, cache.k_pool.data, cache.v_pool.data,
                    cache.k_scales.empty() ? nullptr : cache.k_scales.data,
                    cache.v_scales.empty() ? nullptr : cache.v_scales.data, xs, sq);
                if (!st) return st;
                st = dev.copy_stream.synchronize();
                if (!st) return st;
              } else {
                host::kv_tier_record_hot_hit(kv_tier, sq);
              }
              TensorView d_q_sub = d_q.slice_dim0(q0, sq);
              TensorView d_gate_sub = d_gate.slice_dim0(q0, sq);
              TensorView d_k_sub = d_k.slice_dim0(q0, sq);
              TensorView d_v_sub = d_v.slice_dim0(q0, sq);
              TensorView d_sel_sub = d_sel.slice_dim0(q0, sq);
              TensorView d_attn_out_sub = TensorView::make_contiguous(
                  static_cast<uint8_t*>(d_attn_out.data) + static_cast<size_t>(q0) * out_row_bytes,
                  {1, sq, qsa_hq_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
              st = kernels::qsa::qsa_prefill_attn(d_q_sub, d_gate_sub, d_k_sub, d_v_sub, cache,
                                                  d_sel_sub, start_pos + q0, d_attn_out_sub,
                                                  qsa_scale, ws, ws_bytes, cs);
              if (!st) return st;
              if (q1 < num_tokens) {
                st = dev.compute_stream.synchronize();
                if (!st) return st;
              }
              q0 = q1;
            }
          } else if (!dedup_misses.empty()) {
            std::sort(dedup_misses.begin(), dedup_misses.end(),
                      [](const host::KvPagedBlockRef& a, const host::KvPagedBlockRef& b) {
                        return a.idx_phys_blk < b.idx_phys_blk;
                      });
            st = host::kv_tier_resolve_misses_paged(
                kv_tier, g, qsa_cache_idx, dedup_misses.data(),
                static_cast<int32_t>(dedup_misses.size()), protected_phys.data(),
                static_cast<int32_t>(protected_phys.size()),
                dev.d_layer_block_tables[static_cast<size_t>(qsa_cache_idx)], max_blocks_per_slot,
                cache.k_pool.data, cache.v_pool.data,
                cache.k_scales.empty() ? nullptr : cache.k_scales.data,
                cache.v_scales.empty() ? nullptr : cache.v_scales.data, xs, num_queries_stat);
            if (!st) return st;
            st = dev.copy_stream.synchronize();
            if (!st) return st;
          } else {
            host::kv_tier_record_hot_hit(kv_tier, num_queries_stat);
          }
        } else {
          host::kv_tier_record_hot_hit(kv_tier, num_queries_stat);
        }
      }
    }

    if (stage.max_phys_blocks) {
      st = dev.cold_stage_ev.wait_on(dev.compute_stream);
      if (!st) return st;
      cache.cold_k_uva_ptr = stage.k_uva_ptr;
      cache.cold_v_uva_ptr = stage.v_uva_ptr;
      cache.cold_k_scales_uva_ptr = stage.k_scales_uva_ptr;
      cache.cold_v_scales_uva_ptr = stage.v_scales_uva_ptr;
      cache.cold_max_phys_blocks = stage.max_phys_blocks;
      cache.cold_prefetched = true;
    }
    if (!subchunked_prefill_done) {
      if (is_prefill || use_prefill_attn_override) {
        st = kernels::qsa::qsa_prefill_attn(d_q, d_gate, d_k, d_v, cache, d_sel, start_pos,
                                            d_attn_out, qsa_scale, ws, ws_bytes, cs);
      } else {
        st = kernels::qsa::qsa_sparse_decode_attn(d_q, d_gate, cache, d_sel, d_attn_out, qsa_scale,
                                                  ws, ws_bytes, cs);
      }
      if (!st) return st;
    }

    if (stage.max_phys_blocks) {
      // Reverse the dependency before the next layer reuses this buffer.
      st = dev.cold_stage_ev.record(dev.compute_stream);
      if (!st) return st;
      st = dev.cold_stage_ev.wait_on(dev.copy_stream);
      if (!st) return st;
    }

    TensorView d_attn_flat = TensorView::make_contiguous(
        d_attn_out.data, {num_tokens, qsa_hq_local * qsa_hd}, DType::BF16, MemorySpace::Device,
        dev_id);
    if (use_int8_qsa && ws != nullptr) {
      int32_t og = 0;
      bool om = false;
      if (int8_linear_mode(lw.qsa_o_proj, i8_pol, og, om)) {
        const int32_t K = lw.qsa_o_proj.in_features;
        const size_t ai8_b = (static_cast<size_t>(num_tokens) * K + 255ULL) & ~255ULL;
        const size_t asc_b =
            (static_cast<size_t>(K / og) * num_tokens * sizeof(float) + 255ULL) & ~255ULL;
        if (ws_bytes >= ai8_b + asc_b) {
          uint8_t* pws = reinterpret_cast<uint8_t*>(ws);
          TensorView d_ai8 = TensorView::make_contiguous(pws, {num_tokens, K}, DType::INT8,
                                                         MemorySpace::Device, dev_id);
          TensorView d_asc = TensorView::make_contiguous(pws + ai8_b, {K / og, num_tokens},
                                                         DType::FP32, MemorySpace::Device, dev_id);
          st = kernels::ops::quant_bf16_to_int8_groupwise(d_attn_flat, d_ai8, d_asc, og, om, cs);
          if (!st) return st;
          return kernels::ops::quant_linear_int8_bf16(d_ai8, d_asc, og, om, lw.qsa_o_proj,
                                                      d_partial, cs);
        }
      }
    }
    return kernels::ops::quant_linear_bf16(d_attn_flat, lw.qsa_o_proj, d_partial, use_fp16_acc, ws,
                                           ws_bytes, cs, match_solo);
  }

  // Core 40-layer single-slot execution body for one GPU (Chunked Prefill & B=1 Decode/MTP/Burst).
  Status execute_40_layers_on_gpu(int g,
                                  int32_t slot_id,
                                  int32_t start_pos,
                                  int32_t num_tokens,
                                  bool is_prefill,
                                  bool graph_capture_mode,
                                  bool save_verify_replay,
                                  const TensorView& d_logits_out_g,
                                  const TensorView& d_h39_out_g,
                                  HostSyncGate* engram_gate,
                                  uint64_t engram_ticket,
                                  bool do_time,
                                  double& step_engram_wait_ms,
                                  bool rec,
                                  size_t& ev_idx,
                                  std::vector<uint8_t>& ev_tags,
                                  bool greedy_shards,
                                  VerifyReplayBuffers* burst_replay = nullptr) {
    auto& dev = gpus[static_cast<size_t>(g)];
    ArenaScope step_scope(dev.arena);
    HostSyncGateGuard gate_guard{engram_gate, (g == 0 && engram_gate != nullptr && !graph_capture_mode)};
    void* cs = dev.compute_stream.native_handle();
    void* xs = dev.copy_stream.native_handle();
    const int8_t dev_id = static_cast<int8_t>(dev.device_id);
    const int32_t H = model_cfg.hidden_size;            // 2048
    const int32_t HC_DIM = model_cfg.hc_stream_dim();   // 8192
    const bool is_burst = (!is_prefill && num_tokens > kMaxSoloVerifyM);
    const bool use_fp16_acc =
        rt_cfg.enable_fp16_prefill_acc &&
        (is_prefill || (is_burst && burst_pol.tc_mode != BurstTcMode::Fp32));
    const bool use_fixed = (!is_prefill && dev.dec.allocated && num_tokens <= kMaxDecodeM);
    const bool match_solo =
        (!is_prefill && num_tokens >= 6 && num_tokens <= kernels::kMaxSoloOrderRows);

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
    auto mark_ev = [&](uint8_t tag) {
      if (!rec || graph_capture_mode || ev_idx >= dev.timing_events.size()) return;
      cudaEventRecord(dev.timing_events[ev_idx++], reinterpret_cast<cudaStream_t>(cs));
      if (ev_idx > 1) ev_tags.push_back(tag);
    };
    mark_ev(0);  // Start anchor
#else
    auto mark_ev = [&](uint8_t) { (void)rec; (void)ev_idx; (void)ev_tags; };
#endif

    void* ws = dev.dec.allocated ? dev.dec.ws : dev.arena.alloc(kSharedWsBytes, 256);
    const size_t ws_bytes = dev.dec.allocated ? dev.dec.ws_bytes : kSharedWsBytes;

    TensorView d_hc, d_hc_ple, d_x, d_inj, d_pos, d_partial, d_engram, d_topk_ids, d_topk_w;
    if (use_fixed) {
      d_hc = TensorView::make_contiguous(dev.dec.d_hc.data, {num_tokens, HC_DIM}, DType::BF16,
                                         MemorySpace::Device, dev_id);
      d_hc_ple = TensorView::make_contiguous(dev.dec.d_hc_ple.data, {num_tokens, HC_DIM},
                                             DType::BF16, MemorySpace::Device, dev_id);
      d_x = TensorView::make_contiguous(dev.dec.d_x.data, {num_tokens, H}, DType::BF16,
                                        MemorySpace::Device, dev_id);
      d_inj = TensorView::make_contiguous(dev.dec.d_inj.data, {num_tokens, model_cfg.hc_count},
                                          DType::FP32, MemorySpace::Device, dev_id);
      d_pos = TensorView::make_contiguous(dev.dec.d_pos.data, {3, num_tokens}, DType::INT32,
                                          MemorySpace::Device, dev_id);
      d_partial = TensorView::make_contiguous(dev.dec.d_partial.data, {num_tokens, H}, DType::BF16,
                                              MemorySpace::Device, dev_id);
      d_engram = TensorView::make_contiguous(dev.dec.d_engram.data,
                                             {num_tokens, model_cfg.engram_embed_dim}, DType::BF16,
                                             MemorySpace::Device, dev_id);
      d_topk_ids = TensorView::make_contiguous(dev.dec.d_topk_ids.data,
                                               {num_tokens, model_cfg.num_experts_per_tok},
                                               DType::INT32, MemorySpace::Device, dev_id);
      d_topk_w = TensorView::make_contiguous(dev.dec.d_topk_w.data,
                                             {num_tokens, model_cfg.num_experts_per_tok},
                                             DType::FP32, MemorySpace::Device, dev_id);
    } else {
      d_hc = dev.arena.alloc_tensor({num_tokens, HC_DIM}, DType::BF16);
      d_hc_ple = dev.arena.alloc_tensor({num_tokens, HC_DIM}, DType::BF16);
      d_x = dev.arena.alloc_tensor({num_tokens, H}, DType::BF16);
      d_inj = dev.arena.alloc_tensor({num_tokens, model_cfg.hc_count}, DType::FP32);
      d_pos = dev.arena.alloc_tensor({3, num_tokens}, DType::INT32);
      d_partial = dev.arena.alloc_tensor({num_tokens, H}, DType::BF16);
      d_engram = (save_verify_replay && burst_replay != nullptr && !burst_replay->d_engram.empty())
                     ? TensorView::make_contiguous(burst_replay->d_engram.data,
                                                   {num_tokens, model_cfg.engram_embed_dim},
                                                   DType::BF16, MemorySpace::Device, dev_id)
                     : dev.arena.alloc_tensor({num_tokens, model_cfg.engram_embed_dim},
                                              DType::BF16);
      d_topk_ids = dev.arena.alloc_tensor({num_tokens, model_cfg.num_experts_per_tok}, DType::INT32);
      d_topk_w = dev.arena.alloc_tensor({num_tokens, model_cfg.num_experts_per_tok}, DType::FP32);
    }

    if (d_hc.empty() || d_hc_ple.empty() || !ws) {
      return Status::error("GPU DeviceArena exhausted during 40-layer forward pass");
    }

    Status st;
    if (graph_capture_mode) {
      const auto* dyn_host = static_cast<const int32_t*>(h_dyn_pos_stage.host_ptr);
      st = cuda_memcpy_async(dev.dec.d_dyn_start_pos, dyn_host + 0, sizeof(int32_t),
                             MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!st) return st;
      st = cuda_memcpy_async(dev.dec.d_dyn_seq_len, dyn_host + 1, sizeof(int32_t),
                             MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!st) return st;
    }

    if (compact_embeddings(is_prefill, num_tokens)) {
      // PLE writes its output after layer 0. Reuse that storage as scratch
      // until the expansion finishes, in order on the same compute stream.
      st = cuda_memcpy_async(d_hc_ple.data, h_hc_stage.host_ptr, d_hc.nbytes() / 4,
                             MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!st) return st;
      st = kernels::ops::expand_hc4_embeddings_bf16(d_hc_ple.data, d_hc.data, num_tokens, cs);
    } else {
      st = cuda_memcpy_async(d_hc.data, h_hc_stage.host_ptr, d_hc.nbytes(),
                             MemorySpace::Device, MemorySpace::PinnedHost, cs);
    }
    if (!st) return st;
    st = cuda_memcpy_async(d_pos.data, h_pos_stage.host_ptr, d_pos.nbytes(),
                           MemorySpace::Device, MemorySpace::PinnedHost, cs);
    if (!st) return st;
    mark_ev(0);  // H2D embed + pos

    const kernels::deltanet::DeltaNetParams dn_params{
        model_cfg.deltanet_num_k_heads / 2,
        model_cfg.deltanet_num_v_heads / 2,
        model_cfg.deltanet_key_head_dim,
        model_cfg.deltanet_value_head_dim,
        model_cfg.deltanet_conv_kernel_size,
        model_cfg.deltanet_chunk_size,
        model_cfg.rms_norm_eps,
    };
    const int32_t* dyn_sp = graph_capture_mode ? dev.dec.d_dyn_start_pos : nullptr;
    const int32_t* dyn_sl = graph_capture_mode ? dev.dec.d_dyn_seq_len : nullptr;
    const bool ple_enabled = (model_cfg.engram_enabled && rt_cfg.engram_mode != EngramMode::Disabled &&
                              !dev.ple.key_proj.qweight.empty());
    const int32_t out_rows =
        !d_logits_out_g.empty()
            ? std::min<int32_t>(num_tokens, static_cast<int32_t>(d_logits_out_g.shape[0]))
            : 0;
    const bool fuse_final_mix = (!d_logits_out_g.empty() && out_rows == num_tokens);
    TensorView d_final_fused;
    if (fuse_final_mix) {
      d_final_fused =
          use_fixed ? TensorView::make_contiguous(dev.dec.d_final.data, {out_rows, H}, DType::BF16,
                                                  MemorySpace::Device, dev_id)
                    : dev.arena.alloc_tensor({out_rows, H}, DType::BF16);
    }

    const auto i8_pol = get_int8_prefill_policy();
    const bool burst_use_int8 =
        is_burst && (num_tokens >= burst_pol.int8_min_m) && i8_pol.enabled &&
        (burst_pol.tc_mode == BurstTcMode::Auto || burst_pol.tc_mode == BurstTcMode::Int8);
    const bool use_int8_prefill =
        ((is_prefill && (num_tokens >= 64)) || burst_use_int8) && !match_solo && i8_pol.enabled;
    auto int8_linear_mode = [](const QuantLinearDesc& w, const Int8PrefillPolicy& pol,
                               int32_t& out_gsize, bool& out_marlin_perm) -> bool {
      if (!pol.enabled) return false;
      if ((w.scheme == QuantScheme::W8A16_G128 || w.scheme == QuantScheme::W8A16_PerChannel) &&
          w.qweight.dtype == DType::INT8 && pol.dense_w8) {
        const int32_t wg = (w.scheme == QuantScheme::W8A16_PerChannel || w.group_size <= 0 ||
                            w.group_size >= w.in_features)
                               ? 128
                               : w.group_size;
        if (wg == 128 && (w.in_features % 128) == 0 && (w.out_features & 1) == 0) {
          out_gsize = 128;
          out_marlin_perm = false;
          return true;
        }
      }
      if ((w.scheme == QuantScheme::MarlinW4A16_G64 || w.scheme == QuantScheme::MarlinW4A16_G128) &&
          pol.dense_w4) {
        const int32_t wg = (w.group_size > 0)
                               ? w.group_size
                               : ((w.scheme == QuantScheme::MarlinW4A16_G64) ? 64 : 128);
        if ((wg == 64 || wg == 128) && (w.in_features % wg) == 0 && (w.out_features % 64) == 0) {
          out_gsize = wg;
          out_marlin_perm = true;
          return true;
        }
      }
      return false;
    };

    bool attn_premixed = false;
    for (int32_t l = 0; l < model_cfg.num_hidden_layers; ++l) {
      const auto& lw = dev.layers[static_cast<size_t>(l)];

      if (l == model_cfg.engram_layer_idx && ple_enabled) {
        if (graph_capture_mode) {
          st = cuda_memcpy_async(d_engram.data, h_engram_stage.host_ptr, d_engram.nbytes(),
                                 MemorySpace::Device, MemorySpace::PinnedHost, cs);
          if (!st) return st;
        } else {
          if (g == 0 && engram_gate) {
            const auto ew_t0 = std::chrono::steady_clock::now();
            engram_gate->complete(engram.wait_ready(engram_ticket));
            gate_guard.dismiss();
            if (do_time) {
              step_engram_wait_ms =
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ew_t0)
                      .count();
            }
          }
          if (engram_gate) {
            st = engram_gate->wait();
            if (!st) return st;
          }
          st = cuda_memcpy_async(d_engram.data, h_engram_stage.host_ptr, d_engram.nbytes(),
                                 MemorySpace::Device, MemorySpace::PinnedHost, xs);
          if (!st) return st;
          dev.engram_h2d_ev.record(dev.copy_stream);
          dev.engram_h2d_ev.wait_on(dev.compute_stream);
        }

        if (save_verify_replay && burst_replay != nullptr &&
            !burst_replay->verify_ple_hc_in.empty()) {
          st = cuda_memcpy_async(burst_replay->verify_ple_hc_in.data, d_hc.data, d_hc.nbytes(),
                                 MemorySpace::Device, MemorySpace::Device, cs);
          if (!st) return st;
        } else if (save_verify_replay && dev.dec.allocated && num_tokens <= kMaxSoloVerifyM) {
          st = cuda_memcpy_async(dev.dec.verify_ple_hc_in.data, d_hc.data, d_hc.nbytes(),
                                 MemorySpace::Device, MemorySpace::Device, cs);
          if (!st) return st;
        }

        TensorView ple_slot = dev.ple_slot_state(slot_id);
        st = kernels::ops::ple_conv_gate_bf16(
            d_engram, d_hc, dev.ple.key_proj, dev.ple.value_proj, dev.ple.conv1d,
            dev.ple.norm_query, dev.ple.norm_key, dev.ple.norm_conv, ple_slot, d_hc_ple,
            model_cfg.rms_norm_eps, ws, ws_bytes, cs);
        if (!st) return st;
        std::swap(d_hc, d_hc_ple);
        attn_premixed = false;
        mark_ev(1);
      }

      if (!attn_premixed) {
        const bool hc_i8_ok =
            use_int8_prefill &&
            (((lw.attn_hc.input_mix_down.scheme == QuantScheme::W8A16_G128 ||
               lw.attn_hc.input_mix_down.scheme == QuantScheme::W8A16_PerChannel) &&
              lw.attn_hc.input_mix_down.qweight.dtype == DType::INT8 && i8_pol.dense_w8) ||
             (lw.attn_hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G64 && i8_pol.dense_w4));
        if (hc_i8_ok) {
          st = kernels::ops::hc_pre_mix_prefill_int8_bf16(
              d_hc, lw.attn_hc, d_x, d_inj, model_cfg.rms_norm_eps, ws, ws_bytes, cs);
        } else {
          st = kernels::ops::hc_pre_mix_bf16(d_hc, lw.attn_hc, d_x, d_inj, model_cfg.rms_norm_eps,
                                             ws, ws_bytes, cs, match_solo);
        }
        if (!st) return st;
        mark_ev(2);
      }

      if (model_cfg.is_deltanet_layer(l)) {
        ArenaScope dn_scope(dev.arena);
        const int32_t dn_idx = model_cfg.deltanet_sub_index(l);
        const int32_t qkv_dim_local =
            lw.dn_in_qkv.out_features > 0 ? lw.dn_in_qkv.out_features : 4096;
        const int32_t z_dim_local = lw.dn_in_z.out_features > 0 ? lw.dn_in_z.out_features : 2048;
        const int32_t ab_dim_local = dn_params.num_v_heads_local;

        TensorView d_qkv, d_z, d_a, d_b, d_dn_out;
        const bool direct_replay =
            (save_verify_replay && dev.dec.allocated && num_tokens <= kMaxSoloVerifyM &&
             dn_idx >= 0 && static_cast<size_t>(dn_idx) < dev.dec.verify_dn_qkv.size());
        const bool burst_direct_replay =
            (save_verify_replay && burst_replay != nullptr && dn_idx >= 0 &&
             static_cast<size_t>(dn_idx) < burst_replay->dn_qkv.size());
        if (use_fixed) {
          void* qkv_p = direct_replay ? dev.dec.verify_dn_qkv[static_cast<size_t>(dn_idx)].data
                                      : dev.dec.d_dn_qkv.data;
          void* z_p = direct_replay ? dev.dec.verify_dn_z[static_cast<size_t>(dn_idx)].data
                                    : dev.dec.d_dn_z.data;
          void* a_p = direct_replay ? dev.dec.verify_dn_a[static_cast<size_t>(dn_idx)].data
                                    : dev.dec.d_dn_a.data;
          void* b_p = direct_replay ? dev.dec.verify_dn_b[static_cast<size_t>(dn_idx)].data
                                    : dev.dec.d_dn_b.data;
          d_qkv = TensorView::make_contiguous(qkv_p, {1, num_tokens, qkv_dim_local}, DType::BF16,
                                              MemorySpace::Device, dev_id);
          d_z = TensorView::make_contiguous(z_p, {1, num_tokens, z_dim_local}, DType::BF16,
                                            MemorySpace::Device, dev_id);
          d_a = TensorView::make_contiguous(a_p, {1, num_tokens, ab_dim_local}, DType::BF16,
                                            MemorySpace::Device, dev_id);
          d_b = TensorView::make_contiguous(b_p, {1, num_tokens, ab_dim_local}, DType::BF16,
                                            MemorySpace::Device, dev_id);
          d_dn_out = TensorView::make_contiguous(
              dev.dec.d_dn_out.data,
              {1, num_tokens, dn_params.num_v_heads_local, dn_params.val_head_dim}, DType::BF16,
              MemorySpace::Device, dev_id);
        } else {
          if (burst_direct_replay) {
            d_qkv = TensorView::make_contiguous(
                burst_replay->dn_qkv[static_cast<size_t>(dn_idx)].data,
                {1, num_tokens, qkv_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
            d_z = TensorView::make_contiguous(
                burst_replay->dn_z[static_cast<size_t>(dn_idx)].data,
                {1, num_tokens, z_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
            d_a = TensorView::make_contiguous(
                burst_replay->dn_a[static_cast<size_t>(dn_idx)].data,
                {1, num_tokens, ab_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
            d_b = TensorView::make_contiguous(
                burst_replay->dn_b[static_cast<size_t>(dn_idx)].data,
                {1, num_tokens, ab_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
          } else {
            d_qkv = dev.arena.alloc_tensor({1, num_tokens, qkv_dim_local}, DType::BF16);
            d_z = dev.arena.alloc_tensor({1, num_tokens, z_dim_local}, DType::BF16);
            d_a = dev.arena.alloc_tensor({1, num_tokens, ab_dim_local}, DType::BF16);
            d_b = dev.arena.alloc_tensor({1, num_tokens, ab_dim_local}, DType::BF16);
          }
          d_dn_out = dev.arena.alloc_tensor(
              {1, num_tokens, dn_params.num_v_heads_local, dn_params.val_head_dim}, DType::BF16);
        }

        bool projected = false;
        if (use_fixed && num_tokens >= 1 && num_tokens <= kernels::kDecodeTileRows) {
          st = kernels::ops::try_deltanet_projections_m1(
              d_x, lw.dn_in_qkv, lw.dn_in_z, lw.dn_in_a, lw.dn_in_b,
              d_qkv, d_z, d_a, d_b, projected, cs, ws, ws_bytes);
          if (!st) return st;
        }
        if (!projected) {
          // Use 2D [num_tokens, dim] views so quant_linear_bf16 sees output.shape[0] == num_tokens
          // and engages solo-order M=12/16 W8A16 weight reuse & split_decode_rows cleanly!
          TensorView d_qkv_2d = TensorView::make_contiguous(
              d_qkv.data, {num_tokens, qkv_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
          TensorView d_z_2d = TensorView::make_contiguous(
              d_z.data, {num_tokens, z_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
          TensorView d_a_2d = TensorView::make_contiguous(
              d_a.data, {num_tokens, ab_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
          TensorView d_b_2d = TensorView::make_contiguous(
              d_b.data, {num_tokens, ab_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
          // Shared X_i8 reuse across DeltaNet sibling projections (dn_in_qkv + dn_in_z)!
          int32_t qkv_g = 0, z_g = 0;
          bool qkv_m = false, z_m = false;
          bool dn_i8_done = false;
          if (use_int8_prefill && ws != nullptr &&
              int8_linear_mode(lw.dn_in_qkv, i8_pol, qkv_g, qkv_m) &&
              int8_linear_mode(lw.dn_in_z, i8_pol, z_g, z_m) &&
              qkv_g == z_g && qkv_m == z_m) {
            const int32_t K = lw.dn_in_qkv.in_features;
            const size_t xi8_b = (static_cast<size_t>(num_tokens) * K + 255ULL) & ~255ULL;
            const size_t xsc_b =
                (static_cast<size_t>(K / qkv_g) * num_tokens * sizeof(float) + 255ULL) & ~255ULL;
            if (ws_bytes >= xi8_b + xsc_b) {
              uint8_t* pws = reinterpret_cast<uint8_t*>(ws);
              TensorView d_xi8 = TensorView::make_contiguous(pws, {num_tokens, K}, DType::INT8,
                                                             MemorySpace::Device, dev_id);
              TensorView d_xsc = TensorView::make_contiguous(
                  pws + xi8_b, {K / qkv_g, num_tokens}, DType::FP32, MemorySpace::Device, dev_id);
              st = kernels::ops::quant_bf16_to_int8_groupwise(d_x, d_xi8, d_xsc, qkv_g, qkv_m, cs);
              if (!st) return st;
              st = kernels::ops::quant_linear_int8_bf16(d_xi8, d_xsc, qkv_g, qkv_m,
                                                        lw.dn_in_qkv, d_qkv_2d, cs);
              if (!st) return st;
              st = kernels::ops::quant_linear_int8_bf16(d_xi8, d_xsc, qkv_g, qkv_m,
                                                        lw.dn_in_z, d_z_2d, cs);
              if (!st) return st;
              dn_i8_done = true;
            }
          }
          if (!dn_i8_done) {
            st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_qkv, d_qkv_2d, use_fp16_acc, ws,
                                                 ws_bytes, cs, match_solo);
            if (!st) return st;
            st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_z, d_z_2d, use_fp16_acc, ws, ws_bytes,
                                                 cs, match_solo);
            if (!st) return st;
          }
          st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_a, d_a_2d, false, ws, ws_bytes, cs,
                                               match_solo);
          if (!st) return st;
          st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_b, d_b_2d, false, ws, ws_bytes, cs,
                                               match_solo);
          if (!st) return st;
        }

        auto dn_slot = dev.dn_slot_state(dn_idx, slot_id);
        if ((is_prefill || (is_burst && burst_pol.dn_chunkwise)) && num_tokens > 8) {
          st = kernels::deltanet::deltanet_prefill_chunkwise(
              d_qkv, d_z, lw.dn_conv1d, d_a, d_b, lw.dn_a_log, lw.dn_dt_bias, lw.dn_norm,
              dn_slot, d_dn_out, dn_params, ws, ws_bytes, cs);
        } else if (use_fixed && num_tokens == 1 && dn_params.key_head_dim == 128 &&
                   dn_params.val_head_dim == 128) {
          // This view already starts at the chosen slot. The batch-one
          // kernel uses that slot for all three operations without scratch.
          st = kernels::deltanet::deltanet_decode_batched(
              d_qkv, d_z, lw.dn_conv1d, d_a, d_b, lw.dn_a_log, lw.dn_dt_bias, lw.dn_norm,
              dn_slot.ssm_state, dn_slot.conv_state, nullptr, 1, d_dn_out, dn_params, cs);
        } else {
          st = kernels::deltanet::deltanet_decode_step(
              d_qkv, d_z, lw.dn_conv1d, d_a, d_b, lw.dn_a_log, lw.dn_dt_bias, lw.dn_norm,
              dn_slot, d_dn_out, dn_params, cs);
        }
        if (!st) return st;

        TensorView d_dn_flat = TensorView::make_contiguous(
            d_dn_out.data, {num_tokens, dn_params.num_v_heads_local * dn_params.val_head_dim},
            DType::BF16, MemorySpace::Device, dev_id);
        bool dn_out_i8_done = false;
        if (use_int8_prefill && ws != nullptr) {
          int32_t og = 0;
          bool om = false;
          if (int8_linear_mode(lw.dn_out_proj, i8_pol, og, om)) {
            const int32_t K = lw.dn_out_proj.in_features;
            const size_t oi8_b = (static_cast<size_t>(num_tokens) * K + 255ULL) & ~255ULL;
            const size_t osc_b =
                (static_cast<size_t>(K / og) * num_tokens * sizeof(float) + 255ULL) & ~255ULL;
            if (ws_bytes >= oi8_b + osc_b) {
              uint8_t* pws = reinterpret_cast<uint8_t*>(ws);
              TensorView d_oi8 = TensorView::make_contiguous(pws, {num_tokens, K}, DType::INT8,
                                                             MemorySpace::Device, dev_id);
              TensorView d_osc = TensorView::make_contiguous(
                  pws + oi8_b, {K / og, num_tokens}, DType::FP32, MemorySpace::Device, dev_id);
              st = kernels::ops::quant_bf16_to_int8_groupwise(d_dn_flat, d_oi8, d_osc, og, om, cs);
              if (!st) return st;
              st = kernels::ops::quant_linear_int8_bf16(d_oi8, d_osc, og, om,
                                                        lw.dn_out_proj, d_partial, cs);
              if (!st) return st;
              dn_out_i8_done = true;
            }
          }
        }
        if (!dn_out_i8_done) {
          st = kernels::ops::quant_linear_bf16(d_dn_flat, lw.dn_out_proj, d_partial, use_fp16_acc,
                                               ws, ws_bytes, cs, match_solo);
          if (!st) return st;
        }
        mark_ev(3);
      } else {
        const int32_t qsa_idx = model_cfg.qsa_sub_index(l);
        const TensorView* burst_idx_k_dst =
            (save_verify_replay && burst_replay != nullptr && qsa_idx >= 0 &&
             static_cast<size_t>(qsa_idx) < burst_replay->qsa_idx_k.size())
                ? &burst_replay->qsa_idx_k[static_cast<size_t>(qsa_idx)]
                : nullptr;
        st = run_qsa_attention_block(g, slot_id, qsa_idx, lw, d_x, d_pos, start_pos, num_tokens,
                                     is_prefill, use_fp16_acc, d_partial, ws, ws_bytes,
                                     /*kv_only=*/false, graph_capture_mode, save_verify_replay,
                                     dyn_sp, dyn_sl, match_solo, burst_use_int8,
                                     /*use_prefill_attn_override=*/(is_burst && burst_pol.qsa_prefill),
                                     burst_idx_k_dst);
        if (!st) return st;
        mark_ev(4);
      }

      // Fused Attention AllReduce + HC-4 Inject + MLP HC-4 Pre-Mix (eliminates 40 launches + HBM trips!)
      // When burst_pol explicitly disables INT8 (fp32/fp16 A/B mode at M=64), avoid P3-C INT8 AR+HC.
      auto run_ar_hc_pre_mix = [&](const HyperConnectionDesc& next_hc, TensorView& out_x,
                                   TensorView& out_inj) -> Status {
        if (is_burst && !burst_use_int8 && num_tokens >= 64) {
          Status s = comm.all_reduce_hc_inject_bf16(dev.device_id, d_partial.data, d_inj.data,
                                                    d_hc.data, num_tokens, H, model_cfg.hc_count, cs);
          if (!s) return s;
          return kernels::ops::hc_pre_mix_bf16(d_hc, next_hc, out_x, out_inj,
                                               model_cfg.rms_norm_eps, ws, ws_bytes, cs, match_solo);
        }
        return comm.all_reduce_hc_inject_pre_mix_bf16(
            dev.device_id, d_partial.data, d_inj.data, d_hc.data, next_hc,
            model_cfg.rms_norm_eps, out_x, out_inj, num_tokens, ws, ws_bytes, cs, match_solo);
      };
      st = run_ar_hc_pre_mix(lw.mlp_hc, d_x, d_inj);
      if (!st) return st;
      mark_ev(6);

      st = kernels::ops::moe_router_topk_bf16(d_x, lw.moe.router_weight, d_topk_ids, d_topk_w,
                                              model_cfg.num_experts_per_tok,
                                              model_cfg.norm_topk_prob, cs, ws, ws_bytes,
                                              lw.moe.shared_gate_up.qweight);
      if (!st) return st;

      if (num_tokens <= 8 || match_solo) {
        st = kernels::moe::marlin_moe_decode_fused(d_x, lw.moe, d_topk_ids, d_topk_w, d_partial,
                                                   ws, ws_bytes, cs, match_solo);
      } else if (use_int8_prefill && i8_pol.moe_w4) {
        st = kernels::moe::marlin_moe_prefill_grouped_w4a8(d_x, lw.moe, d_topk_ids, d_topk_w,
                                                           d_partial, ws, ws_bytes, cs);
      } else {
        st = kernels::moe::marlin_moe_prefill_grouped(d_x, lw.moe, d_topk_ids, d_topk_w,
                                                      d_partial, use_fp16_acc, ws, ws_bytes, cs);
      }
      if (!st) return st;
      mark_ev(5);

      const bool next_runs_ple = (l + 1 == model_cfg.engram_layer_idx && ple_enabled);
      if (l + 1 < model_cfg.num_hidden_layers && !next_runs_ple) {
        // Fused MLP AllReduce + HC-4 Inject + Next Layer Attention HC-4 Pre-Mix (38 fused sites!)
        st = run_ar_hc_pre_mix(dev.layers[static_cast<size_t>(l + 1)].attn_hc, d_x, d_inj);
        if (!st) return st;
        attn_premixed = true;
      } else if (l + 1 == model_cfg.num_hidden_layers && fuse_final_mix) {
        // Fused Layer-39 MLP AllReduce + HC-4 Inject + Final HC-4 Mixer (79th fused site!)
        TensorView empty_inj;
        st = run_ar_hc_pre_mix(dev.final_hc_mixer, d_final_fused, empty_inj);
        if (!st) return st;
        attn_premixed = false;
      } else {
        st = comm.all_reduce_hc_inject_bf16(dev.device_id, d_partial.data, d_inj.data, d_hc.data,
                                            num_tokens, H, model_cfg.hc_count, cs);
        if (!st) return st;
        attn_premixed = false;
      }
      mark_ev(6);
    }

    if ((!greedy_shards || num_tokens > 1) && !d_h39_out_g.empty()) {
      const int32_t h39_rows =
          std::min<int32_t>(num_tokens, static_cast<int32_t>(d_h39_out_g.shape[0]));
      TensorView src_h39 = d_hc.slice_dim0(num_tokens - h39_rows, h39_rows);
      st = cuda_memcpy_async(d_h39_out_g.data, src_h39.data, src_h39.nbytes(),
                             MemorySpace::Device, MemorySpace::Device, cs);
      if (!st) return st;
    }

    if (!d_logits_out_g.empty()) {
      TensorView d_final = d_final_fused;
      if (!fuse_final_mix) {
        TensorView d_hc_last = d_hc.slice_dim0(num_tokens - out_rows, out_rows);
        d_final = use_fixed ? TensorView::make_contiguous(dev.dec.d_final.data, {out_rows, H},
                                                          DType::BF16, MemorySpace::Device, dev_id)
                            : dev.arena.alloc_tensor({out_rows, H}, DType::BF16);
        st = kernels::ops::hc_final_mix_bf16(d_hc_last, dev.final_hc_mixer, d_final,
                                             model_cfg.rms_norm_eps, ws, ws_bytes, cs, match_solo);
        if (!st) return st;
        mark_ev(2);
      }

      const int32_t local_vocab = model_cfg.vocab_size / 2;
      TensorView d_local_logits =
          use_fixed ? TensorView::make_contiguous(dev.dec.d_local_logits.data,
                                                  {out_rows, local_vocab}, DType::BF16,
                                                  MemorySpace::Device, dev_id)
                    : dev.arena.alloc_tensor({out_rows, local_vocab}, DType::BF16);
      st = kernels::ops::quant_linear_bf16(d_final, dev.lm_head, d_local_logits, false, ws,
                                           ws_bytes, cs, match_solo);
      if (!st) return st;
      // All multi-row verify graphs share the same trunk. Choose the
      // sampling path after replay, just as for independent decode slots.
      if (graph_capture_mode && num_tokens > 1) return Status::ok();
      st = finish_target_logits(g, d_local_logits, d_logits_out_g, greedy_shards);
      if (!st) return st;
      mark_ev(7);
    }
    return Status::ok();
  }

  // Execute full 40-layer single-slot forward pass (Chunked Prefill & B=1 Decode/MTP/Burst).
  Status forward_40_layers(int32_t slot_id,
                           const int32_t* full_context_tokens,
                           int32_t total_context_len,
                           int32_t start_pos,
                           int32_t num_tokens,
                           const int32_t* pos_ids_3xT,
                           bool is_prefill,
                           TensorView d_logits_out[2],
                           TensorView d_h39_out[2],
                           const std::vector<uint16_t>* vis_embeds_bf16 = nullptr,
                           size_t* vis_cursor = nullptr,
                           bool save_verify_replay = false,
                           bool greedy_shards = false,
                           VerifyReplayBuffers* burst_replay = nullptr) {
    const auto fwd_wall_t0 = std::chrono::steady_clock::now();
    const bool do_time = profile_timing;

    uint64_t engram_ticket = 0;
    if (model_cfg.engram_enabled && rt_cfg.engram_mode != EngramMode::Disabled &&
        !gpus[0].ple.key_proj.qweight.empty()) {
      if (!is_prefill && rt_cfg.engram_mode == EngramMode::RamFp8 &&
          num_tokens <= kMaxSoloVerifyM) {
        // Captured decode needs the values before graph launch. Avoid a
        // round trip to the worker queue for one token or a small draft.
        host::EngramBatchedTokenWindow windows[kMaxSoloVerifyM];
        auto token = [&](int32_t p) {
          return p >= 0 && p < total_context_len ? full_context_tokens[p] : model_cfg.eos_token_id;
        };
        for (int i = 0; i < num_tokens; ++i) {
          const int32_t p = start_pos + i;
          windows[i] = {token(p - 2), token(p - 1), token(p)};
        }
        auto st = host::engram_lookup_batched_sync(engram, windows, num_tokens, h_engram_stage.host_ptr);
        if (!st) return st;
      } else {
        // Let CPU workers fetch the independent Engram rows while the
        // scheduler gathers text or vision embeddings and GPUs run layer 0.
        engram_ticket = engram.prefetch_async(
            full_context_tokens, total_context_len, start_pos, num_tokens, h_engram_stage.host_ptr);
      }
    }
    gather_hc4_embeddings(full_context_tokens + start_pos, num_tokens,
                          static_cast<uint16_t*>(h_hc_stage.host_ptr), vis_embeds_bf16, vis_cursor,
                          compact_embeddings(is_prefill, num_tokens));

    std::memcpy(h_pos_stage.host_ptr, pos_ids_3xT,
                static_cast<size_t>(num_tokens) * 3ULL * sizeof(int32_t));

    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
    const int32_t first_blk = start_pos / blk_sz;
    const int32_t last_blk = (start_pos + num_tokens - 1) / blk_sz;
    const int32_t num_blks = last_blk - first_blk + 1;
    const int32_t n_main_qsa = static_cast<int32_t>(qsa_layer_indices.size());

    bool tiered_graph_safe = !is_tiered;
    if (is_tiered && !is_prefill) {
      // Direct-UVA Cold-KV pointers are static and 100% CUDA Graph capturable even after evictions!
      if (all_qsa_have_cold_uva()) {
        tiered_graph_safe = true;
      } else {
        tiered_graph_safe = (block_allocator.allocated_total() + num_blks < gpus[0].qsa_gpu_slots);
        for (int32_t q = 0; tiered_graph_safe && q < n_main_qsa; ++q) {
          if (host::kv_tier_has_evictions(kv_tier, 0, q) ||
              host::kv_tier_has_evictions(kv_tier, 1, q)) {
            tiered_graph_safe = false;
          }
        }
      }
    }

    const size_t s_idx = static_cast<size_t>(slot_id);
    // Index zero is reserved for one-row, no-draft, greedy decode. Indices 1..6 cover
    // MTP verify M=1..6; indices 7/8 cover discrete SuffixDecoding buckets M=8/16 (slot 0 only).
    const int32_t g_idx = solo_decode_graph_index(num_tokens, greedy_shards);
    const size_t m_idx = (g_idx >= 0) ? static_cast<size_t>(g_idx) : 0ULL;
    const bool solo_graph_slot_ok =
        (num_tokens <= kMaxMtpVerifyM) ? (slot_id >= 0 && slot_id < kMaxSoloGraphSlots)
                                       : (slot_id == 0);
    const bool graph_eligible =
        (!is_prefill && g_idx >= 0 && solo_graph_slot_ok && rt_cfg.enable_cuda_graph &&
         num_tokens >= 1 && num_tokens <= kMaxSoloVerifyM &&
         rt_cfg.engram_mode != EngramMode::NvmeBf16 && gpus[0].dec.allocated &&
         !gpus[0].graph_failed[s_idx][m_idx] &&
         !gpus[1].graph_failed[s_idx][m_idx] &&
         tiered_graph_safe &&
         d_logits_out[0].data == gpus[0].dec.d_logits.data &&
         d_logits_out[1].data == gpus[1].dec.d_logits.data &&
         (!d_h39_out[0].empty() ? d_h39_out[0].data == gpus[0].dec.d_h39_verify.data : true));

    if (graph_eligible && gpus[0].graph_warmed_up[s_idx][m_idx]) {
      double step_engram_wait_ms = 0.0;
      double step_dispatch_ms = 0.0;

      if (model_cfg.engram_enabled && rt_cfg.engram_mode != EngramMode::Disabled &&
          !gpus[0].ple.key_proj.qweight.empty()) {
        const auto ew_t0 = std::chrono::steady_clock::now();
        Status est = engram.wait_ready(engram_ticket);
        engram_ticket = 0;
        if (!est) return est;
        if (do_time) {
          step_engram_wait_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ew_t0)
                  .count();
        }
      }

      auto* dyn_host = static_cast<int32_t*>(h_dyn_pos_stage.host_ptr);
      dyn_host[0] = start_pos;
      dyn_host[1] = start_pos + num_tokens;

      if (!gpus[0].graph_captured[s_idx][m_idx] || !gpus[1].graph_captured[s_idx][m_idx]) {
        Status cap_st = run_dual_gpu([&](int g) -> Status {
          auto& dev = gpus[static_cast<size_t>(g)];
          Status s = dev.decode_graphs[s_idx][m_idx].begin_capture(dev.compute_stream);
          if (s.is_ok()) {
            TensorView cap_logits = dev.dec.d_logits.slice_dim0(0, num_tokens);
            TensorView cap_h39 = dev.dec.d_h39_verify.slice_dim0(0, num_tokens);
            size_t dummy_ev = 0;
            std::vector<uint8_t> dummy_tags;
            double dummy_ew = 0.0;
            s = execute_40_layers_on_gpu(g, slot_id, start_pos, num_tokens, /*is_prefill=*/false,
                                         /*graph_capture_mode=*/true,
                                         /*save_verify_replay=*/(num_tokens > 1), cap_logits,
                                         cap_h39, nullptr, 0, false, dummy_ew, false, dummy_ev,
                                         dummy_tags, greedy_shards);
            Status end_s = dev.decode_graphs[s_idx][m_idx].end_capture(dev.compute_stream);
            if (s.is_ok()) s = end_s;
          }
          if (!s) {
            dev.decode_graphs[s_idx][m_idx].destroy();
            dev.graph_captured[s_idx][m_idx] = false;
            dev.graph_failed[s_idx][m_idx] = true;
            return s;
          }
          dev.graph_captured[s_idx][m_idx] = true;
          return Status::ok();
        });
        if (cap_st.is_ok()) {
          log_diag("ait-graph",
                   "captured decode graph slot=" + std::to_string(slot_id) +
                       " M=" + std::to_string(num_tokens) + (greedy_shards ? " greedy_shards" : ""));
          publish_telemetry();
        } else {
          log_diag("ait-warn",
                   "CUDA Graph capture (slot=" + std::to_string(slot_id) +
                       ", M=" + std::to_string(num_tokens) + ") fell back to eager: " +
                       cap_st.message,
                   true);
        }
      }

      if (gpus[0].graph_captured[s_idx][m_idx] && gpus[1].graph_captured[s_idx][m_idx]) {
        std::vector<host::KvPagedBlockRef> tiered_refs;
        std::vector<int32_t> tiered_phys;
        if (is_tiered) {
          tiered_refs.resize(static_cast<size_t>(num_blks));
          tiered_phys.resize(static_cast<size_t>(num_blks));
          for (int32_t i = 0; i < num_blks; ++i) {
            const int32_t lb = first_blk + i;
            const int32_t phys = block_allocator.get_phys(slot_id, lb);
            tiered_refs[static_cast<size_t>(i)] = {
                slot_id, lb, phys, (i == 0 && (start_pos % blk_sz) != 0)};
            tiered_phys[static_cast<size_t>(i)] = phys;
          }
        }

        Status launch_st = run_dual_gpu([&](int g) -> Status {
          auto& dev = gpus[static_cast<size_t>(g)];
          void* cs = dev.compute_stream.native_handle();
          void* xs = dev.copy_stream.native_handle();
          const auto disp_t0 = std::chrono::steady_clock::now();

          std::vector<std::vector<int32_t>> tiered_slots;
          if (is_tiered) {
            if (dev.kv_copy_ev_recorded) {
              dev.kv_copy_ev.wait_on(dev.compute_stream);
            }
            tiered_slots.resize(static_cast<size_t>(n_main_qsa));
            for (int32_t q = 0; q < n_main_qsa; ++q) {
              auto& c = dev.qsa_caches[static_cast<size_t>(q)];
              bool any_evicted = false;
              Status ps = host::kv_tier_prepare_write_slots_paged(
                  kv_tier, g, q, tiered_refs.data(), num_blks,
                  dev.d_layer_block_tables[static_cast<size_t>(q)], max_blocks_per_slot,
                  c.k_pool.data, c.v_pool.data,
                  c.k_scales.empty() ? nullptr : c.k_scales.data,
                  c.v_scales.empty() ? nullptr : c.v_scales.data, cs,
                  tiered_slots[static_cast<size_t>(q)], any_evicted);
              if (!ps) return ps;
              if (any_evicted && has_cold_uva(c)) {
                Status ss = host::kv_tier_sync_archive_to_compute(kv_tier, g, q, xs, cs);
                if (!ss) return ss;
              }
            }
          }

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
          const bool rec_g = (do_time && g == 0 && dev.timing_events.size() >= 2);
          if (rec_g) cudaEventRecord(dev.timing_events[0], reinterpret_cast<cudaStream_t>(cs));
#endif
          Status s = dev.decode_graphs[s_idx][m_idx].launch(dev.compute_stream);
          if (!s) return s;
          if (num_tokens > 1) {
            s = finish_batched_logits(g, num_tokens, greedy_shards);
            if (!s) return s;
          }
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
          if (rec_g) cudaEventRecord(dev.timing_events[1], reinterpret_cast<cudaStream_t>(cs));
#endif
          if (g == 0 && do_time) {
            step_dispatch_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - disp_t0)
                    .count();
          }

          if (is_tiered) {
            dev.kv_write_ev.record(dev.compute_stream);
            dev.kv_write_ev.wait_on(dev.copy_stream);
            for (int32_t q = 0; q < n_main_qsa; ++q) {
              auto& c = dev.qsa_caches[static_cast<size_t>(q)];
              Status as = host::kv_tier_archive_blocks_paged(
                  kv_tier, g, q, tiered_phys.data(), tiered_slots[static_cast<size_t>(q)].data(),
                  num_blks, c.k_pool.data, c.v_pool.data,
                  c.k_scales.empty() ? nullptr : c.k_scales.data,
                  c.v_scales.empty() ? nullptr : c.v_scales.data, xs);
              if (!as) return as;
              host::kv_tier_record_hot_hit(kv_tier, num_tokens);
            }
            dev.kv_copy_ev.record(dev.copy_stream);
            dev.kv_copy_ev_recorded = true;
          }

          Status sync_st = dev.compute_stream.synchronize();
          if (!sync_st) return sync_st;

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
          if (rec_g) {
            float total_ms = 0.0f;
            cudaEventElapsedTime(&total_ms, dev.timing_events[0], dev.timing_events[1]);
            req_timing.decode.gpu_total_ms += static_cast<double>(total_ms);
          }
#endif
          return Status::ok();
        });

        if (do_time && launch_st.is_ok()) {
          auto& acc = req_timing.decode;
          acc.calls += 1;
          acc.tokens += static_cast<uint64_t>(num_tokens);
          acc.wall_ms +=
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fwd_wall_t0)
                  .count();
          acc.host_dispatch_ms += step_dispatch_ms;
          acc.engram_host_wait_ms += step_engram_wait_ms;
        }
        return launch_st;
      }
    }

    // Eager Path
    HostSyncGate engram_gate;
    double step_engram_wait_ms = 0.0;
    double step_dispatch_ms = 0.0;
    std::vector<uint8_t> ev_tags;
    if (do_time) ev_tags.reserve(320);

    Status fwd_st = run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      const auto disp_t0 = std::chrono::steady_clock::now();
      const bool rec = (do_time && g == 0);
      size_t ev_idx = 0;

      Status st = execute_40_layers_on_gpu(
          g, slot_id, start_pos, num_tokens, is_prefill, /*graph_capture_mode=*/false,
          save_verify_replay, d_logits_out[g], d_h39_out[g], &engram_gate, engram_ticket, do_time,
          step_engram_wait_ms, rec, ev_idx, ev_tags, greedy_shards,
          burst_replay ? &burst_replay[static_cast<size_t>(g)] : nullptr);
      if (!st) return st;

      if (rec) {
        step_dispatch_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - disp_t0)
                .count();
      }
      Status sync_st = dev.compute_stream.synchronize();
      if (!sync_st) return sync_st;

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
      if (rec && ev_idx > 1) {
        auto& acc = is_prefill ? req_timing.prefill : req_timing.decode;
        float total_ms = 0.0f;
        cudaEventElapsedTime(&total_ms, dev.timing_events[0], dev.timing_events[ev_idx - 1]);
        acc.gpu_total_ms += static_cast<double>(total_ms);
        for (size_t i = 0; i + 1 < ev_idx && i < ev_tags.size(); ++i) {
          float seg_ms = 0.0f;
          cudaEventElapsedTime(&seg_ms, dev.timing_events[i], dev.timing_events[i + 1]);
          switch (ev_tags[i]) {
            case 0: acc.h2d_ms += seg_ms; break;
            case 1: acc.ple_gpu_ms += seg_ms; break;
            case 2: acc.hc4_ms += seg_ms; break;
            case 3: acc.deltanet_ms += seg_ms; break;
            case 4: acc.qsa_indexer_ms += seg_ms; break;
            case 5: acc.moe_ms += seg_ms; break;
            case 6: acc.allreduce_ms += seg_ms; break;
            case 7: acc.lm_head_ms += seg_ms; break;
            default: break;
          }
        }
      }
#endif
      return Status::ok();
    });

    if (fwd_st.is_ok() && graph_eligible) {
      gpus[0].graph_warmed_up[s_idx][m_idx] = true;
      gpus[1].graph_warmed_up[s_idx][m_idx] = true;
    }

    if (do_time && fwd_st.is_ok()) {
      auto& acc = is_prefill ? req_timing.prefill : req_timing.decode;
      acc.calls += 1;
      acc.tokens += static_cast<uint64_t>(num_tokens);
      acc.wall_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fwd_wall_t0)
              .count();
      acc.host_dispatch_ms += step_dispatch_ms;
      acc.engram_host_wait_ms += step_engram_wait_ms;
    }
    return fwd_st;
  }

  // =========================================================================
  // TRUE Batched Continuous-Batching Decode Forward Pass (B in {2, 3, 4})
  //   - ONE unified 40-layer dual-GPU pass (M = B tokens/step)
  //   - Zero extra KV/Indexer VRAM (shared 65,536-block pool via QsaBatchedSlotViews)
  //   - CUDA Graphs captured per active batch size B in {2, 3, 4} (dynamic d_slot_ids[B]!)
  // =========================================================================
  Status run_qsa_attention_block_batched(int g,
                                         int32_t qsa_idx,
                                         const LayerDeviceWeights& lw,
                                         const TensorView& d_x,
                                         int32_t B,
                                         const int32_t* h_slot_ids,
                                         const int32_t* h_start_pos_per_slot,
                                         TensorView& d_partial,
                                         void* ws,
                                         size_t ws_bytes,
                                         bool graph_capture_mode) {
    auto& dev = gpus[static_cast<size_t>(g)];
    void* cs = dev.compute_stream.native_handle();
    void* xs = dev.copy_stream.native_handle();
    const int8_t dev_id = static_cast<int8_t>(dev.device_id);
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);

    auto& cache = dev.qsa_caches[static_cast<size_t>(qsa_idx)];
    auto slot_views = dev.make_batched_qsa_views(qsa_idx, B, max_slots, max_blocks_per_slot, is_tiered);

    const int32_t qsa_hq_local = model_cfg.qsa_num_attention_heads / 2;   // 8
    const int32_t qsa_hkv_local = model_cfg.qsa_num_key_value_heads / 2;  // 1
    const int32_t qsa_hd = model_cfg.qsa_head_dim;                        // 256
    const float qsa_scale = 1.0f / std::sqrt(static_cast<float>(qsa_hd));
    const int32_t idx_hq = model_cfg.qsa_indexer_n_heads;                 // 4
    const int32_t idx_hkv = model_cfg.qsa_indexer_kv_heads;               // 1
    const int32_t idx_hd = model_cfg.qsa_indexer_head_dim;                // 128

    TensorView d_qgate = TensorView::make_contiguous(
        dev.dec.d_qgate.data, {B, qsa_hq_local, 2 * qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_q = TensorView::make_contiguous(
        dev.dec.d_q.data, {B, qsa_hq_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_gate = TensorView::make_contiguous(
        dev.dec.d_gate.data, {B, qsa_hq_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_k = TensorView::make_contiguous(
        dev.dec.d_k.data, {B, qsa_hkv_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_v = TensorView::make_contiguous(
        dev.dec.d_v.data, {B, qsa_hkv_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_idx_qk = TensorView::make_contiguous(
        dev.dec.d_idx_qk.data, {B, (idx_hq + idx_hkv) * idx_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_idx_q = TensorView::make_contiguous(
        dev.dec.d_idx_q.data, {B, idx_hq, idx_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_idx_k = TensorView::make_contiguous(
        dev.dec.d_idx_k.data, {B, idx_hkv, idx_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_attn_out = TensorView::make_contiguous(
        dev.dec.d_attn_out.data, {B, qsa_hq_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);

    Status st;
    bool projected = false;
    if (B >= 1 && B <= kernels::kDecodeTileRows && qsa_hd == 256 && idx_hd == 128) {
      st = kernels::ops::try_qsa_projections_m1(
          d_x, lw.qsa_q_proj, lw.qsa_k_proj, lw.qsa_v_proj, lw.qsa_index_qk_proj,
          d_q, d_gate, d_k, d_v, d_idx_q, d_idx_k, projected, cs, ws, ws_bytes);
      if (!st) return st;
    }
    if (!projected) {
      st = kernels::ops::quant_linear_bf16(d_x, lw.qsa_q_proj, d_qgate, false, ws, ws_bytes, cs, /*match_solo=*/true);
      if (!st) return st;
      st = kernels::ops::qsa_split_q_gate_bf16(d_qgate, d_q, d_gate, cs);
      if (!st) return st;
      st = kernels::ops::quant_linear_bf16(d_x, lw.qsa_k_proj, d_k, false, ws, ws_bytes, cs, /*match_solo=*/true);
      if (!st) return st;
      st = kernels::ops::quant_linear_bf16(d_x, lw.qsa_v_proj, d_v, false, ws, ws_bytes, cs, /*match_solo=*/true);
      if (!st) return st;
      st = kernels::ops::quant_linear_bf16(d_x, lw.qsa_index_qk_proj, d_idx_qk, false, ws, ws_bytes, cs, /*match_solo=*/true);
      if (!st) return st;

      const size_t q_row_bytes = static_cast<size_t>(idx_hq * idx_hd) * sizeof(uint16_t);
      const size_t k_row_bytes = static_cast<size_t>(idx_hkv * idx_hd) * sizeof(uint16_t);
      const size_t qk_pitch = q_row_bytes + k_row_bytes;
      st = memcpy_2d_device_async(d_idx_q.data, q_row_bytes, d_idx_qk.data, qk_pitch, q_row_bytes,
                                  static_cast<size_t>(B), dev.device_id, cs);
      if (!st) return st;
      st = memcpy_2d_device_async(d_idx_k.data, k_row_bytes,
                                  static_cast<const uint8_t*>(d_idx_qk.data) + q_row_bytes, qk_pitch,
                                  k_row_bytes, static_cast<size_t>(B), dev.device_id, cs);
      if (!st) return st;
    }

    st = kernels::ops::qsa_norm_mrope_bf16(
        d_q, d_k, d_idx_q, lw.qsa_q_norm, lw.qsa_k_norm, lw.qsa_idx_q_norm,
        {nullptr, 1, dev.dec.d_slot_ids, dev.dec.d_start_pos_per_slot, dev.dec.d_mrope_delta_per_slot},
        model_cfg, cs);
    if (!st) return st;

    // 1. Batched 4-token Indexer K compression into each slot's physical block table + per-slot tails
    st = kernels::qsa::qsa_indexer_compress_k_batched_bf16(
        d_idx_k, lw.qsa_idx_k_norm, /*pos_ids=*/TensorView{}, model_cfg.rope_theta,
        model_cfg.mrope_section, model_cfg.rms_norm_eps, cache, slot_views, cs);
    if (!st) return st;

    // Tiered KV eager write-slot prep across all B active slots
    const bool direct_uva = is_tiered && has_cold_uva(cache);
    std::vector<int32_t> write_phys_ids;
    std::vector<int32_t> assigned_slots;
    if (is_tiered && !graph_capture_mode) {
      if (dev.kv_copy_ev_recorded) {
        dev.kv_copy_ev.wait_on(dev.compute_stream);
      }
      std::vector<host::KvPagedBlockRef> refs(static_cast<size_t>(B));
      write_phys_ids.resize(static_cast<size_t>(B));
      for (int32_t b = 0; b < B; ++b) {
        const int32_t sid = h_slot_ids[b];
        const int32_t sp = h_start_pos_per_slot[sid];
        const int32_t lb = sp / cache.block_size;
        const int32_t phys = block_allocator.get_phys(sid, lb);
        refs[static_cast<size_t>(b)] = {sid, lb, phys, (sp % cache.block_size) != 0};
        write_phys_ids[static_cast<size_t>(b)] = phys;
      }
      bool any_evicted = false;
      st = host::kv_tier_prepare_write_slots_paged(
          kv_tier, g, qsa_idx, refs.data(), B,
          dev.d_layer_block_tables[static_cast<size_t>(qsa_idx)], max_blocks_per_slot,
          cache.k_pool.data, cache.v_pool.data,
          cache.k_scales.empty() ? nullptr : cache.k_scales.data,
          cache.v_scales.empty() ? nullptr : cache.v_scales.data, cs, assigned_slots, any_evicted);
      if (!st) return st;
      if (direct_uva && any_evicted) {
        st = host::kv_tier_sync_archive_to_compute(kv_tier, g, qsa_idx, xs, cs);
        if (!st) return st;
      }
    }

    // 2. Batched KV Append into shared k_pool / v_pool (+ scales)
    st = kernels::qsa::qsa_kv_append_batched(d_k, d_v, cache, slot_views, cs);
    if (!st) return st;

    if (is_tiered && !graph_capture_mode) {
      dev.kv_write_ev.record(dev.compute_stream);
      dev.kv_write_ev.wait_on(dev.copy_stream);
      st = host::kv_tier_archive_blocks_paged(
          kv_tier, g, qsa_idx, write_phys_ids.data(), assigned_slots.data(), B,
          cache.k_pool.data, cache.v_pool.data,
          cache.k_scales.empty() ? nullptr : cache.k_scales.data,
          cache.v_scales.empty() ? nullptr : cache.v_scales.data, xs);
      if (!st) return st;
      dev.kv_copy_ev.record(dev.copy_stream);
      dev.kv_copy_ev_recorded = true;
    }

    // 3. Batched Indexer Top-512 block selection per active slot
    TensorView d_sel = TensorView::make_contiguous(
        dev.dec.d_sel.data, {B, model_cfg.qsa_top_k_blocks}, DType::INT32, MemorySpace::Device, dev_id);
    TensorView d_miss;
    TensorView d_miss_cnt;
    if (is_tiered && !direct_uva) {
      d_miss = TensorView::make_contiguous(dev.dec.d_miss.data, {B, model_cfg.qsa_top_k_blocks},
                                           DType::INT32, MemorySpace::Device, dev_id);
      d_miss_cnt = TensorView::make_contiguous(dev.dec.d_miss_cnt.data, {B}, DType::INT32,
                                               MemorySpace::Device, dev_id);
    }

    st = kernels::qsa::qsa_indexer_topk_batched(d_idx_q, cache, slot_views, d_sel, d_miss,
                                                d_miss_cnt, ws, ws_bytes, cs);
    if (!st) return st;

    // Resolve cold KV misses across ALL B active slots simultaneously (skipped completely on Direct-UVA!)
    bool subbatched_decode_done = false;
    if (is_tiered && !graph_capture_mode) {
      if (direct_uva || !host::kv_tier_has_evictions(kv_tier, g, qsa_idx)) {
        host::kv_tier_record_hot_hit(kv_tier, B);
      } else {
        std::vector<int32_t> h_miss_counts(static_cast<size_t>(B), 0);
        st = cuda_memcpy_async(h_miss_counts.data(), d_miss_cnt.data,
                               h_miss_counts.size() * sizeof(int32_t), MemorySpace::Host,
                               MemorySpace::Device, cs);
        if (!st) return st;
        st = dev.compute_stream.synchronize();
        if (!st) return st;
        int32_t max_row_miss = 0;
        for (int32_t mc : h_miss_counts) max_row_miss = std::max(max_row_miss, mc);
        if (max_row_miss > 0) {
          const size_t total_sel =
              static_cast<size_t>(B) * static_cast<size_t>(model_cfg.qsa_top_k_blocks);
          const bool use_pinned_sel =
              (dev.h_miss_stage.host_ptr != nullptr && dev.h_sel_stage.host_ptr != nullptr &&
               total_sel <= dev.miss_stage_elems);
          std::vector<int32_t> all_misses_fb, all_sel_fb;
          int32_t* all_misses_ptr = nullptr;
          int32_t* all_sel_ptr = nullptr;
          MemorySpace sel_space = MemorySpace::Host;
          if (use_pinned_sel) {
            all_misses_ptr = static_cast<int32_t*>(dev.h_miss_stage.host_ptr);
            all_sel_ptr = static_cast<int32_t*>(dev.h_sel_stage.host_ptr);
            sel_space = MemorySpace::PinnedHost;
          } else {
            all_misses_fb.assign(total_sel, -1);
            all_sel_fb.assign(total_sel, -1);
            all_misses_ptr = all_misses_fb.data();
            all_sel_ptr = all_sel_fb.data();
          }
          st = cuda_memcpy_async(all_misses_ptr, d_miss.data, total_sel * sizeof(int32_t),
                                 sel_space, MemorySpace::Device, xs);
          if (!st) return st;
          st = cuda_memcpy_async(all_sel_ptr, d_sel.data, total_sel * sizeof(int32_t),
                                 sel_space, MemorySpace::Device, xs);
          if (!st) return st;
          st = dev.copy_stream.synchronize();
          if (!st) return st;

          if (static_cast<int32_t>(dev.miss_seen_gen.size()) < max_blocks_per_slot) {
            dev.miss_seen_gen.assign(static_cast<size_t>(max_blocks_per_slot), 0);
            dev.prot_seen_gen.assign(static_cast<size_t>(max_blocks_per_slot), 0);
          }
          auto next_gen = [&]() -> uint32_t {
            uint32_t g_val = ++dev.seen_gen_counter;
            if (g_val == 0) {
              std::fill(dev.miss_seen_gen.begin(), dev.miss_seen_gen.end(), 0);
              std::fill(dev.prot_seen_gen.begin(), dev.prot_seen_gen.end(), 0);
              g_val = ++dev.seen_gen_counter;
            }
            return g_val;
          };
          const uint32_t gen = next_gen();
          auto& dedup_misses = dev.dedup_misses_scratch;
          auto& protected_phys = dev.protected_phys_scratch;
          dedup_misses.clear();
          protected_phys.clear();

          for (int32_t pid : write_phys_ids) {
            if (pid >= 0 && pid < max_blocks_per_slot &&
                dev.prot_seen_gen[static_cast<size_t>(pid)] != gen) {
              dev.prot_seen_gen[static_cast<size_t>(pid)] = gen;
              protected_phys.push_back(pid);
            }
          }

          for (int32_t b = 0; b < B; ++b) {
            const int32_t sid = h_slot_ids[b];
            const int32_t cnt = std::clamp<int32_t>(h_miss_counts[static_cast<size_t>(b)], 0,
                                                    model_cfg.qsa_top_k_blocks);
            const size_t row_base = static_cast<size_t>(b) * model_cfg.qsa_top_k_blocks;
            for (int32_t k = 0; k < cnt; ++k) {
              const int32_t bid = all_misses_ptr[row_base + k];
              const int32_t phys = block_allocator.get_phys(sid, bid);
              if (bid >= 0 && phys >= 0 && phys < max_blocks_per_slot &&
                  dev.miss_seen_gen[static_cast<size_t>(phys)] != gen) {
                dev.miss_seen_gen[static_cast<size_t>(phys)] = gen;
                dedup_misses.push_back({sid, bid, phys, false});
              }
            }
            for (int32_t k = 0; k < model_cfg.qsa_top_k_blocks; ++k) {
              const int32_t bid = all_sel_ptr[row_base + k];
              if (bid < 0) continue;
              const int32_t phys = block_allocator.get_phys(sid, bid);
              if (phys >= 0 && phys < max_blocks_per_slot &&
                  dev.prot_seen_gen[static_cast<size_t>(phys)] != gen) {
                dev.prot_seen_gen[static_cast<size_t>(phys)] = gen;
                protected_phys.push_back(phys);
              }
            }
          }

          // Guard against B=5..16 concurrent long-context tiered decode whose combined Top-512
          // working set exceeds GPU hot pool capacity: greedily sub-batch slots [b0, b1) so no
          // slot's miss-resolution can EVER evict another in-flight slot's attended KV blocks!
          const size_t safe_pool_cap =
              static_cast<size_t>(std::max<int32_t>(1, dev.qsa_gpu_slots - 32));
          if (!dedup_misses.empty() && protected_phys.size() > safe_pool_cap) {
            subbatched_decode_done = true;
            const size_t out_row_bytes =
                static_cast<size_t>(qsa_hq_local) * static_cast<size_t>(qsa_hd) * sizeof(uint16_t);
            std::vector<int32_t> slot_new_phys;
            slot_new_phys.reserve(static_cast<size_t>(model_cfg.qsa_top_k_blocks));
            int32_t b0 = 0;
            while (b0 < B) {
              const uint32_t sgen = next_gen();
              protected_phys.clear();
              for (int32_t pid : write_phys_ids) {
                if (pid >= 0 && pid < max_blocks_per_slot &&
                    dev.prot_seen_gen[static_cast<size_t>(pid)] != sgen) {
                  dev.prot_seen_gen[static_cast<size_t>(pid)] = sgen;
                  protected_phys.push_back(pid);
                }
              }
              int32_t b1 = b0;
              while (b1 < B) {
                slot_new_phys.clear();
                const uint32_t rgen = next_gen();
                const int32_t sid = h_slot_ids[b1];
                const size_t row_base =
                    static_cast<size_t>(b1) * static_cast<size_t>(model_cfg.qsa_top_k_blocks);
                for (int32_t k = 0; k < model_cfg.qsa_top_k_blocks; ++k) {
                  const int32_t bid = all_sel_ptr[row_base + k];
                  if (bid < 0) continue;
                  const int32_t phys = block_allocator.get_phys(sid, bid);
                  if (phys >= 0 && phys < max_blocks_per_slot &&
                      dev.prot_seen_gen[static_cast<size_t>(phys)] != sgen &&
                      dev.miss_seen_gen[static_cast<size_t>(phys)] != rgen) {
                    dev.miss_seen_gen[static_cast<size_t>(phys)] = rgen;
                    slot_new_phys.push_back(phys);
                  }
                }
                if (b1 > b0 && protected_phys.size() + slot_new_phys.size() > safe_pool_cap) {
                  break;
                }
                for (int32_t pid : slot_new_phys) {
                  dev.prot_seen_gen[static_cast<size_t>(pid)] = sgen;
                  protected_phys.push_back(pid);
                }
                ++b1;
              }
              const int32_t sb = b1 - b0;
              const uint32_t mgen = next_gen();
              dedup_misses.clear();
              for (int32_t bi = b0; bi < b1; ++bi) {
                const int32_t sid = h_slot_ids[bi];
                const size_t row_base =
                    static_cast<size_t>(bi) * static_cast<size_t>(model_cfg.qsa_top_k_blocks);
                for (int32_t k = 0; k < model_cfg.qsa_top_k_blocks; ++k) {
                  const int32_t bid = all_sel_ptr[row_base + k];
                  if (bid < 0) continue;
                  const int32_t phys = block_allocator.get_phys(sid, bid);
                  if (phys >= 0 && phys < max_blocks_per_slot &&
                      dev.miss_seen_gen[static_cast<size_t>(phys)] != mgen) {
                    dev.miss_seen_gen[static_cast<size_t>(phys)] = mgen;
                    if (host::kv_tier_get_hot_slot(kv_tier, g, qsa_idx, phys) < 0) {
                      dedup_misses.push_back({sid, bid, phys, false});
                    }
                  }
                }
              }
              if (!dedup_misses.empty()) {
                std::sort(dedup_misses.begin(), dedup_misses.end(),
                          [](const host::KvPagedBlockRef& a, const host::KvPagedBlockRef& b) {
                            return a.idx_phys_blk < b.idx_phys_blk;
                          });
                st = host::kv_tier_resolve_misses_paged(
                    kv_tier, g, qsa_idx, dedup_misses.data(),
                    static_cast<int32_t>(dedup_misses.size()), protected_phys.data(),
                    static_cast<int32_t>(protected_phys.size()),
                    dev.d_layer_block_tables[static_cast<size_t>(qsa_idx)], max_blocks_per_slot,
                    cache.k_pool.data, cache.v_pool.data,
                    cache.k_scales.empty() ? nullptr : cache.k_scales.data,
                    cache.v_scales.empty() ? nullptr : cache.v_scales.data, xs, sb);
                if (!st) return st;
                st = dev.copy_stream.synchronize();
                if (!st) return st;
              } else {
                host::kv_tier_record_hot_hit(kv_tier, sb);
              }
              kernels::qsa::QsaBatchedSlotViews sub_views = slot_views;
              sub_views.batch_size = sb;
              sub_views.d_slot_ids = slot_views.d_slot_ids + b0;
              TensorView d_q_sub = d_q.slice_dim0(b0, sb);
              TensorView d_gate_sub = d_gate.slice_dim0(b0, sb);
              TensorView d_sel_sub = d_sel.slice_dim0(b0, sb);
              TensorView d_attn_out_sub = TensorView::make_contiguous(
                  static_cast<uint8_t*>(d_attn_out.data) + static_cast<size_t>(b0) * out_row_bytes,
                  {sb, qsa_hq_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
              st = kernels::qsa::qsa_sparse_decode_attn_batched(
                  d_q_sub, d_gate_sub, cache, sub_views, d_sel_sub, d_attn_out_sub, qsa_scale, ws,
                  ws_bytes, cs);
              if (!st) return st;
              if (b1 < B) {
                st = dev.compute_stream.synchronize();
                if (!st) return st;
              }
              b0 = b1;
            }
          } else if (!dedup_misses.empty()) {
            std::sort(dedup_misses.begin(), dedup_misses.end(),
                      [](const host::KvPagedBlockRef& a, const host::KvPagedBlockRef& b) {
                        return a.idx_phys_blk < b.idx_phys_blk;
                      });
            st = host::kv_tier_resolve_misses_paged(
                kv_tier, g, qsa_idx, dedup_misses.data(),
                static_cast<int32_t>(dedup_misses.size()), protected_phys.data(),
                static_cast<int32_t>(protected_phys.size()),
                dev.d_layer_block_tables[static_cast<size_t>(qsa_idx)], max_blocks_per_slot,
                cache.k_pool.data, cache.v_pool.data,
                cache.k_scales.empty() ? nullptr : cache.k_scales.data,
                cache.v_scales.empty() ? nullptr : cache.v_scales.data, xs, B);
            if (!st) return st;
            st = dev.copy_stream.synchronize();
            if (!st) return st;
          } else {
            host::kv_tier_record_hot_hit(kv_tier, B);
          }
        } else {
          host::kv_tier_record_hot_hit(kv_tier, B);
        }
      }
    }

    // 4. Batched Sparse FlashDecoding across all B isolated conversations!
    if (!subbatched_decode_done) {
      st = kernels::qsa::qsa_sparse_decode_attn_batched(d_q, d_gate, cache, slot_views, d_sel,
                                                        d_attn_out, qsa_scale, ws, ws_bytes, cs);
      if (!st) return st;
    }

    TensorView d_attn_flat = TensorView::make_contiguous(
        d_attn_out.data, {B, qsa_hq_local * qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
    return kernels::ops::quant_linear_bf16(d_attn_flat, lw.qsa_o_proj, d_partial, false, ws,
                                           ws_bytes, cs, /*match_solo=*/true);
  }

  // Core 40-layer Batched Decode body for one GPU (shared by eager B=2..4 AND Graph capture!).
  Status execute_40_layers_batched_on_gpu(int g,
                                          int32_t B,
                                          const int32_t* h_slot_ids,
                                          const int32_t* h_start_pos_per_slot,
                                          bool graph_capture_mode,
                                          HostSyncGate* engram_gate,
                                          uint64_t engram_ticket) {
    auto& dev = gpus[static_cast<size_t>(g)];
    HostSyncGateGuard gate_guard{engram_gate, (g == 0 && engram_gate != nullptr && !graph_capture_mode)};
    void* cs = dev.compute_stream.native_handle();
    void* xs = dev.copy_stream.native_handle();
    const int8_t dev_id = static_cast<int8_t>(dev.device_id);
    const int32_t H = model_cfg.hidden_size;            // 2048
    const int32_t HC_DIM = model_cfg.hc_stream_dim();   // 8192
    void* ws = dev.dec.ws;
    const size_t ws_bytes = dev.dec.ws_bytes;

    TensorView d_hc = TensorView::make_contiguous(dev.dec.d_hc.data, {B, HC_DIM}, DType::BF16,
                                                  MemorySpace::Device, dev_id);
    TensorView d_hc_ple = TensorView::make_contiguous(dev.dec.d_hc_ple.data, {B, HC_DIM},
                                                      DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_x = TensorView::make_contiguous(dev.dec.d_x.data, {B, H}, DType::BF16,
                                                 MemorySpace::Device, dev_id);
    TensorView d_inj = TensorView::make_contiguous(dev.dec.d_inj.data, {B, model_cfg.hc_count},
                                                   DType::FP32, MemorySpace::Device, dev_id);
    TensorView d_partial = TensorView::make_contiguous(dev.dec.d_partial.data, {B, H}, DType::BF16,
                                                       MemorySpace::Device, dev_id);
    TensorView d_engram = TensorView::make_contiguous(
        dev.dec.d_engram.data, {B, model_cfg.engram_embed_dim}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_topk_ids = TensorView::make_contiguous(
        dev.dec.d_topk_ids.data, {B, model_cfg.num_experts_per_tok}, DType::INT32,
        MemorySpace::Device, dev_id);
    TensorView d_topk_w = TensorView::make_contiguous(
        dev.dec.d_topk_w.data, {B, model_cfg.num_experts_per_tok}, DType::FP32,
        MemorySpace::Device, dev_id);

    // 1 single H2D copy loads d_slot_ids, d_start_pos_per_slot, d_seq_len_per_slot, d_mrope_delta_per_slot!
    Status st = cuda_memcpy_async(dev.dec.d_batched_meta, h_batched_meta_stage.host_ptr,
                                  static_cast<size_t>(4 * kMaxSlots) * sizeof(int32_t),
                                  MemorySpace::Device, MemorySpace::PinnedHost, cs);
    if (!st) return st;
    st = cuda_memcpy_async(d_hc.data, h_hc_stage.host_ptr, d_hc.nbytes(),
                           MemorySpace::Device, MemorySpace::PinnedHost, cs);
    if (!st) return st;

    const kernels::deltanet::DeltaNetParams dn_params{
        model_cfg.deltanet_num_k_heads / 2,
        model_cfg.deltanet_num_v_heads / 2,
        model_cfg.deltanet_key_head_dim,
        model_cfg.deltanet_value_head_dim,
        model_cfg.deltanet_conv_kernel_size,
        model_cfg.deltanet_chunk_size,
        model_cfg.rms_norm_eps,
    };

    const bool ple_enabled = (model_cfg.engram_enabled && rt_cfg.engram_mode != EngramMode::Disabled &&
                              !dev.ple.key_proj.qweight.empty());
    TensorView d_final = TensorView::make_contiguous(dev.dec.d_final.data, {B, H}, DType::BF16,
                                                     MemorySpace::Device, dev_id);
    bool attn_premixed = false;
    for (int32_t l = 0; l < model_cfg.num_hidden_layers; ++l) {
      const auto& lw = dev.layers[static_cast<size_t>(l)];

      // Layer-1 Batched PLE / Engram (overlapped with Layer 0 in eager/NVMe mode, direct H2D in Graph mode!)
      if (l == model_cfg.engram_layer_idx && ple_enabled) {
        if (graph_capture_mode || !engram_gate) {
          st = cuda_memcpy_async(d_engram.data, h_engram_stage.host_ptr, d_engram.nbytes(),
                                 MemorySpace::Device, MemorySpace::PinnedHost, cs);
          if (!st) return st;
        } else {
          if (g == 0) {
            engram_gate->complete(engram.wait_ready(engram_ticket));
            gate_guard.dismiss();
          }
          st = engram_gate->wait();
          if (!st) return st;
          st = cuda_memcpy_async(d_engram.data, h_engram_stage.host_ptr, d_engram.nbytes(),
                                 MemorySpace::Device, MemorySpace::PinnedHost, xs);
          if (!st) return st;
          dev.engram_h2d_ev.record(dev.copy_stream);
          dev.engram_h2d_ev.wait_on(dev.compute_stream);
        }

        st = kernels::ops::ple_conv_gate_batched_bf16(
            d_engram, d_hc, dev.ple.key_proj, dev.ple.value_proj, dev.ple.conv1d,
            dev.ple.norm_query, dev.ple.norm_key, dev.ple.norm_conv, dev.ple_conv_states_pool,
            dev.dec.d_slot_ids, B, d_hc_ple, model_cfg.rms_norm_eps, ws, ws_bytes, cs);
        if (!st) return st;
        std::swap(d_hc, d_hc_ple);
        attn_premixed = false;
      }

      // 1. Attention HC-4 Pre-Mix [B, 8192] -> d_x [B, 2048], d_inj [B, 4] (fused from prev layer for l>=2!)
      if (!attn_premixed) {
        st = kernels::ops::hc_pre_mix_bf16(d_hc, lw.attn_hc, d_x, d_inj, model_cfg.rms_norm_eps,
                                           ws, ws_bytes, cs, /*match_solo=*/true);
        if (!st) return st;
      }

      // 2. Hybrid Batched Attention: 30L DeltaNet OR 10L QSA
      if (model_cfg.is_deltanet_layer(l)) {
        const int32_t dn_idx = model_cfg.deltanet_sub_index(l);
        const int32_t qkv_dim_local =
            lw.dn_in_qkv.out_features > 0 ? lw.dn_in_qkv.out_features : 4096;
        const int32_t z_dim_local = lw.dn_in_z.out_features > 0 ? lw.dn_in_z.out_features : 2048;
        const int32_t ab_dim_local = dn_params.num_v_heads_local;

        TensorView d_qkv = TensorView::make_contiguous(
            dev.dec.d_dn_qkv.data, {B, qkv_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
        TensorView d_z = TensorView::make_contiguous(
            dev.dec.d_dn_z.data, {B, z_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
        TensorView d_a = TensorView::make_contiguous(
            dev.dec.d_dn_a.data, {B, ab_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
        TensorView d_b = TensorView::make_contiguous(
            dev.dec.d_dn_b.data, {B, ab_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
        TensorView d_dn_out = TensorView::make_contiguous(
            dev.dec.d_dn_out.data, {B, dn_params.num_v_heads_local, dn_params.val_head_dim},
            DType::BF16, MemorySpace::Device, dev_id);

        bool projected = false;
        if (B >= 1 && B <= kernels::kDecodeTileRows) {
          st = kernels::ops::try_deltanet_projections_m1(
              d_x, lw.dn_in_qkv, lw.dn_in_z, lw.dn_in_a, lw.dn_in_b,
              d_qkv, d_z, d_a, d_b, projected, cs, ws, ws_bytes);
          if (!st) return st;
        }
        if (!projected) {
          st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_qkv, d_qkv, false, ws, ws_bytes, cs, /*match_solo=*/true);
          if (!st) return st;
          st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_z, d_z, false, ws, ws_bytes, cs, /*match_solo=*/true);
          if (!st) return st;
          st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_a, d_a, false, ws, ws_bytes, cs, /*match_solo=*/true);
          if (!st) return st;
          st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_b, d_b, false, ws, ws_bytes, cs, /*match_solo=*/true);
          if (!st) return st;
        }

        st = kernels::deltanet::deltanet_decode_batched(
            d_qkv, d_z, lw.dn_conv1d, d_a, d_b, lw.dn_a_log, lw.dn_dt_bias, lw.dn_norm,
            dev.dn_ssm_pools[static_cast<size_t>(dn_idx)],
            dev.dn_conv_pools[static_cast<size_t>(dn_idx)],
            dev.dec.d_slot_ids, B, d_dn_out, dn_params, cs);
        if (!st) return st;

        TensorView d_dn_flat = TensorView::make_contiguous(
            d_dn_out.data, {B, dn_params.num_v_heads_local * dn_params.val_head_dim}, DType::BF16,
            MemorySpace::Device, dev_id);
        st = kernels::ops::quant_linear_bf16(d_dn_flat, lw.dn_out_proj, d_partial, false, ws,
                                             ws_bytes, cs, /*match_solo=*/true);
        if (!st) return st;
      } else {
        const int32_t qsa_idx = model_cfg.qsa_sub_index(l);
        st = run_qsa_attention_block_batched(g, qsa_idx, lw, d_x, B, h_slot_ids,
                                             h_start_pos_per_slot, d_partial, ws, ws_bytes,
                                             graph_capture_mode);
        if (!st) return st;
      }

      // 3. Fused Batched PHB AllReduce + HC-4 Post-Inject + MLP HC-4 Pre-Mix
      st = comm.all_reduce_hc_inject_pre_mix_bf16(
          dev.device_id, d_partial.data, d_inj.data, d_hc.data, lw.mlp_hc,
          model_cfg.rms_norm_eps, d_x, d_inj, B, ws, ws_bytes, cs, /*match_solo=*/true);
      if (!st) return st;

      // 4. Replicated Router -> Batched EP=2 Marlin MoE (M = B)
      st = kernels::ops::moe_router_topk_bf16(d_x, lw.moe.router_weight, d_topk_ids, d_topk_w,
                                              model_cfg.num_experts_per_tok,
                                              model_cfg.norm_topk_prob, cs, ws, ws_bytes,
                                              lw.moe.shared_gate_up.qweight);
      if (!st) return st;
      st = kernels::moe::marlin_moe_decode_fused(d_x, lw.moe, d_topk_ids, d_topk_w, d_partial,
                                                 ws, ws_bytes, cs, /*match_solo=*/true);
      if (!st) return st;

      // 5. Fused Batched PHB AllReduce + HC-4 Post-Inject + Next Layer Attn Pre-Mix / Final Mixer
      const bool next_runs_ple = (l + 1 == model_cfg.engram_layer_idx && ple_enabled);
      if (l + 1 < model_cfg.num_hidden_layers && !next_runs_ple) {
        st = comm.all_reduce_hc_inject_pre_mix_bf16(
            dev.device_id, d_partial.data, d_inj.data, d_hc.data,
            dev.layers[static_cast<size_t>(l + 1)].attn_hc, model_cfg.rms_norm_eps,
            d_x, d_inj, B, ws, ws_bytes, cs, /*match_solo=*/true);
        if (!st) return st;
        attn_premixed = true;
      } else if (l + 1 == model_cfg.num_hidden_layers) {
        st = comm.all_reduce_hc_inject_pre_mix_bf16(
            dev.device_id, d_partial.data, d_inj.data, d_hc.data, dev.final_hc_mixer,
            model_cfg.rms_norm_eps, d_final, TensorView{}, B, ws, ws_bytes, cs, /*match_solo=*/true);
        if (!st) return st;
        attn_premixed = false;
      } else {
        st = comm.all_reduce_hc_inject_bf16(dev.device_id, d_partial.data, d_inj.data, d_hc.data,
                                            B, H, model_cfg.hc_count, cs);
        if (!st) return st;
        attn_premixed = false;
      }
    }

    // Save each H_39 directly to its owning slot. The slot map lives
    // on device and can change between replays of a fixed-size graph.
    st = kernels::ops::scatter_h39_bf16(d_hc, dev.dec.d_slot_ids, dev.dec.d_h39_pool, cs);
    if (!st) return st;

    const int32_t local_vocab = model_cfg.vocab_size / 2;
    TensorView d_local_logits = TensorView::make_contiguous(
        dev.dec.d_local_logits.data, {B, local_vocab}, DType::BF16, MemorySpace::Device, dev_id);
    return kernels::ops::quant_linear_bf16(d_final, dev.lm_head, d_local_logits, false,
                                            ws, ws_bytes, cs, /*match_solo=*/true);
  }

  // Only GPU 0 consumes full target logits. The draft path still needs
  // both copies. Greedy requests with no penalties can skip the gather
  // and transfer just one list of candidates per row and rank to the CPU.
  Status finish_target_logits(int g, const TensorView& local, const TensorView& output, bool greedy_shards) {
    auto& dev = gpus[static_cast<size_t>(g)];
    void* cs = dev.compute_stream.native_handle();
    const int32_t rows = static_cast<int32_t>(local.shape[0]);
    if (greedy_shards) {
      auto* host = static_cast<kernels::ops::GreedyShard*>(h_greedy_shards.host_ptr);
      return kernels::ops::greedy_shard_bf16(local, output, host + g * rows, cs,
                                             dev.d_local_full_perm);
    }
    const size_t local_vocab = static_cast<size_t>(model_cfg.vocab_size / 2);
    const auto* src = local.as<uint16_t>();
    auto* dst = output.as<uint16_t>();
    for (int32_t b = 0; b < rows; ++b) {
      auto st = comm.all_gather_bf16(dev.device_id, src + b * local_vocab,
                                     dst + b * (2 * local_vocab), local_vocab, cs,
                                     /*rank0_only=*/true);
      if (!st) return st;
    }
    return Status::ok();
  }

  Status finish_batched_logits(int g, int32_t rows, bool greedy_shards) {
    auto& dec = gpus[static_cast<size_t>(g)].dec;
    return finish_target_logits(g, dec.d_local_logits.slice_dim0(0, rows), dec.d_logits,
                                greedy_shards);
  }

  Status forward_40_layers_batched(const std::vector<int32_t>& active_slot_ids,
                                   bool greedy_shards) {
    const int32_t B = static_cast<int32_t>(active_slot_ids.size());
    if (B < 2 || B > kMaxSlots) {
      return Status::error("forward_40_layers_batched: invalid batch size");
    }

    // 1. Stage B HC-4 embeddings, batched metadata, and B Engram 3-token windows on host!
    std::array<int32_t, kMaxSlots> tok_ids_b{};
    std::array<host::EngramBatchedTokenWindow, kMaxSlots> engram_wins;
    auto* meta = static_cast<int32_t*>(h_batched_meta_stage.host_ptr);
    std::memset(meta, 0, static_cast<size_t>(4 * kMaxSlots) * sizeof(int32_t));

    for (int32_t s = 0; s < kMaxSlots; ++s) {
      const auto& sl = slots[static_cast<size_t>(s)];
      if (sl.phase != SlotState::Phase::Free) {
        meta[1 * kMaxSlots + s] = sl.qsa_seq_len;
        meta[2 * kMaxSlots + s] = sl.qsa_seq_len + 1;
        meta[3 * kMaxSlots + s] = sl.mrope_delta;
      }
    }
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = active_slot_ids[static_cast<size_t>(b)];
      const auto& sl = slots[static_cast<size_t>(sid)];
      meta[b] = sid;
      const int32_t cur_idx = static_cast<int32_t>(sl.context.size()) - 1;
      tok_ids_b[static_cast<size_t>(b)] = sl.context[static_cast<size_t>(cur_idx)];
      engram_wins[static_cast<size_t>(b)].cur = sl.context[static_cast<size_t>(cur_idx)];
      engram_wins[static_cast<size_t>(b)].prev1 =
          (cur_idx >= 1) ? sl.context[static_cast<size_t>(cur_idx - 1)] : model_cfg.eos_token_id;
      engram_wins[static_cast<size_t>(b)].prev2 =
          (cur_idx >= 2) ? sl.context[static_cast<size_t>(cur_idx - 2)] : model_cfg.eos_token_id;
    }

    gather_hc4_embeddings(tok_ids_b.data(), B, static_cast<uint16_t*>(h_hc_stage.host_ptr));

    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    const int32_t n_main_qsa = static_cast<int32_t>(qsa_layer_indices.size());
    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);

    bool tiered_graph_safe = !is_tiered;
    if (is_tiered) {
      if (all_qsa_have_cold_uva()) {
        tiered_graph_safe = true;
      } else {
        tiered_graph_safe = (block_allocator.allocated_total() + B < gpus[0].qsa_gpu_slots);
        for (int32_t q = 0; tiered_graph_safe && q < n_main_qsa; ++q) {
          if (host::kv_tier_has_evictions(kv_tier, 0, q) ||
              host::kv_tier_has_evictions(kv_tier, 1, q)) {
            tiered_graph_safe = false;
          }
        }
      }
    }

    const size_t b_idx = static_cast<size_t>(B);
    const bool graph_eligible =
        (is_batched_graph_size(B) && rt_cfg.enable_cuda_graph &&
         rt_cfg.engram_mode != EngramMode::NvmeBf16 && gpus[0].dec.allocated &&
         !gpus[0].batched_graph_failed[b_idx] && !gpus[1].batched_graph_failed[b_idx] &&
         tiered_graph_safe);

    // One batched graph dispatch per rank for each captured shape.
    if (graph_eligible && gpus[0].batched_graph_warmed_up[b_idx]) {
      if (model_cfg.engram_enabled && rt_cfg.engram_mode != EngramMode::Disabled &&
          !gpus[0].ple.key_proj.qweight.empty()) {
        Status est = host::engram_lookup_batched_sync(engram, engram_wins.data(), B,
                                                      h_engram_stage.host_ptr);
        if (!est) return est;
      }

      if (!gpus[0].batched_graph_captured[b_idx] || !gpus[1].batched_graph_captured[b_idx]) {
        Status cap_st = run_dual_gpu([&](int g) -> Status {
          auto& dev = gpus[static_cast<size_t>(g)];
          Status s = dev.batched_decode_graphs[b_idx].begin_capture(dev.compute_stream);
          if (s.is_ok()) {
            s = execute_40_layers_batched_on_gpu(g, B, meta, meta + kMaxSlots,
                                                 /*graph_capture_mode=*/true, nullptr, 0);
            Status end_s = dev.batched_decode_graphs[b_idx].end_capture(dev.compute_stream);
            if (s.is_ok()) s = end_s;
          }
          if (!s) {
            dev.batched_decode_graphs[b_idx].destroy();
            dev.batched_graph_captured[b_idx] = false;
            dev.batched_graph_failed[b_idx] = true;
            return s;
          }
          dev.batched_graph_captured[b_idx] = true;
          return Status::ok();
        });
        if (cap_st.is_ok()) {
          log_diag("ait-graph", "captured batched decode graph B=" + std::to_string(B));
          publish_telemetry();
        } else {
          log_diag("ait-warn",
                   "Batched CUDA Graph capture (B=" + std::to_string(B) +
                       ") fell back to eager: " + cap_st.message,
                   true);
        }
      }

      if (gpus[0].batched_graph_captured[b_idx] && gpus[1].batched_graph_captured[b_idx]) {
        std::vector<host::KvPagedBlockRef> tiered_refs;
        std::vector<int32_t> tiered_phys;
        if (is_tiered) {
          tiered_refs.resize(static_cast<size_t>(B));
          tiered_phys.resize(static_cast<size_t>(B));
          for (int32_t b = 0; b < B; ++b) {
            const int32_t sid = active_slot_ids[static_cast<size_t>(b)];
            const int32_t sp = meta[kMaxSlots + sid];
            const int32_t lb = sp / blk_sz;
            const int32_t phys = block_allocator.get_phys(sid, lb);
            tiered_refs[static_cast<size_t>(b)] = {sid, lb, phys, (sp % blk_sz) != 0};
            tiered_phys[static_cast<size_t>(b)] = phys;
          }
        }

        return run_dual_gpu([&](int g) -> Status {
          auto& dev = gpus[static_cast<size_t>(g)];
          void* cs = dev.compute_stream.native_handle();
          void* xs = dev.copy_stream.native_handle();

          std::vector<std::vector<int32_t>> tiered_slots;
          if (is_tiered) {
            if (dev.kv_copy_ev_recorded) {
              dev.kv_copy_ev.wait_on(dev.compute_stream);
            }
            tiered_slots.resize(static_cast<size_t>(n_main_qsa));
            for (int32_t q = 0; q < n_main_qsa; ++q) {
              auto& c = dev.qsa_caches[static_cast<size_t>(q)];
              bool any_evicted = false;
              Status ps = host::kv_tier_prepare_write_slots_paged(
                  kv_tier, g, q, tiered_refs.data(), B,
                  dev.d_layer_block_tables[static_cast<size_t>(q)], max_blocks_per_slot,
                  c.k_pool.data, c.v_pool.data,
                  c.k_scales.empty() ? nullptr : c.k_scales.data,
                  c.v_scales.empty() ? nullptr : c.v_scales.data, cs,
                  tiered_slots[static_cast<size_t>(q)], any_evicted);
              if (!ps) return ps;
              if (any_evicted && has_cold_uva(c)) {
                Status ss = host::kv_tier_sync_archive_to_compute(kv_tier, g, q, xs, cs);
                if (!ss) return ss;
              }
            }
          }

          Status s = dev.batched_decode_graphs[b_idx].launch(dev.compute_stream);
          if (!s) return s;
          s = finish_batched_logits(g, B, greedy_shards);
          if (!s) return s;

          if (is_tiered) {
            dev.kv_write_ev.record(dev.compute_stream);
            dev.kv_write_ev.wait_on(dev.copy_stream);
            for (int32_t q = 0; q < n_main_qsa; ++q) {
              auto& c = dev.qsa_caches[static_cast<size_t>(q)];
              Status as = host::kv_tier_archive_blocks_paged(
                  kv_tier, g, q, tiered_phys.data(), tiered_slots[static_cast<size_t>(q)].data(),
                  B, c.k_pool.data, c.v_pool.data,
                  c.k_scales.empty() ? nullptr : c.k_scales.data,
                  c.v_scales.empty() ? nullptr : c.v_scales.data, xs);
              if (!as) return as;
              host::kv_tier_record_hot_hit(kv_tier, B);
            }
            dev.kv_copy_ev.record(dev.copy_stream);
            dev.kv_copy_ev_recorded = true;
          }
          return dev.compute_stream.synchronize();
        });
      }
    }

    // 3. Eager Batched Decode Path (warmup step 0, NVMe-BF16 Engram overlapped with Layer 0, or tiered evictions!)
    uint64_t engram_ticket = host::engram_prefetch_batched_async(
        engram, engram_wins.data(), B, h_engram_stage.host_ptr);
    HostSyncGate engram_gate;

    Status fwd_st = run_dual_gpu([&](int g) -> Status {
      Status st = execute_40_layers_batched_on_gpu(g, B, meta, meta + kMaxSlots,
                                                   /*graph_capture_mode=*/false, &engram_gate,
                                                   engram_ticket);
      if (!st) return st;
      st = finish_batched_logits(g, B, greedy_shards);
      if (!st) return st;
      return gpus[static_cast<size_t>(g)].compute_stream.synchronize();
    });

    if (fwd_st.is_ok() && graph_eligible) {
      gpus[0].batched_graph_warmed_up[b_idx] = true;
      gpus[1].batched_graph_warmed_up[b_idx] = true;
    }
    return fwd_st;
  }

  // Prefill / sync MTP QSA layer cache (qsa_caches[10]) on tokens for `slot_id`!
  Status prefill_mtp_layer_chunk(int32_t slot_id,
                                 const int32_t* shifted_tokens,
                                 int32_t start_pos,
                                 int32_t num_tokens,
                                 const int32_t* pos_ids_3xT,
                                 const TensorView d_h39_chunk[2],
                                 const std::vector<uint16_t>* vis_embeds_bf16 = nullptr,
                                 size_t* vis_cursor = nullptr) {
    if (num_tokens <= 0 || !gpus[0].mtp_weights.available) return Status::ok();
    const int32_t H = model_cfg.hidden_size;
    const int32_t HC_DIM = model_cfg.hc_stream_dim();
    const bool use_fp16_acc = (num_tokens > 8) && rt_cfg.enable_fp16_prefill_acc;
    const size_t num_vis =
        vis_embeds_bf16 ? (vis_embeds_bf16->size() / static_cast<size_t>(H)) : 0;

    auto* dst = static_cast<uint16_t*>(h_hc_stage.host_ptr);
    const size_t row_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
    for (int32_t t = 0; t < num_tokens; ++t) {
      const int32_t tid = shifted_tokens[t];
      const uint16_t* src = nullptr;
      if (vis_embeds_bf16 && vis_cursor &&
          (tid == model_cfg.image_token_id || tid == model_cfg.video_token_id) &&
          *vis_cursor < num_vis) {
        src = vis_embeds_bf16->data() + (*vis_cursor) * static_cast<size_t>(H);
        ++(*vis_cursor);
      } else if (embed_table_bf16 && tid >= 0 && tid < embed_vocab_size) {
        src = embed_table_bf16 + static_cast<size_t>(tid) * static_cast<size_t>(H);
      }
      if (src) {
        std::memcpy(dst + static_cast<size_t>(t) * static_cast<size_t>(H), src, row_bytes);
      } else {
        std::memset(dst + static_cast<size_t>(t) * static_cast<size_t>(H), 0, row_bytes);
      }
    }
    std::memcpy(h_pos_stage.host_ptr, pos_ids_3xT,
                static_cast<size_t>(num_tokens) * 3ULL * sizeof(int32_t));

    return run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      ArenaScope scope(dev.arena);
      void* cs = dev.compute_stream.native_handle();
      const size_t ws_bytes = 32ULL * 1024 * 1024;
      void* ws = dev.arena.alloc(ws_bytes, 256);

      TensorView d_emb = dev.arena.alloc_tensor({num_tokens, H}, DType::BF16);
      TensorView d_hc_mtp = dev.arena.alloc_tensor({num_tokens, HC_DIM}, DType::BF16);
      TensorView d_x = dev.arena.alloc_tensor({num_tokens, H}, DType::BF16);
      TensorView d_inj = dev.arena.alloc_tensor({num_tokens, model_cfg.hc_count}, DType::FP32);
      TensorView d_partial;
      TensorView d_pos = dev.arena.alloc_tensor({3, num_tokens}, DType::INT32);
      if (d_emb.empty() || d_hc_mtp.empty() || !ws) {
        return Status::error("GPU DeviceArena exhausted in prefill_mtp_layer_chunk");
      }

      cuda_memcpy_async(d_emb.data, h_hc_stage.host_ptr, d_emb.nbytes(),
                        MemorySpace::Device, MemorySpace::PinnedHost, cs);
      cuda_memcpy_async(d_pos.data, h_pos_stage.host_ptr, d_pos.nbytes(),
                        MemorySpace::Device, MemorySpace::PinnedHost, cs);

      Status s = kernels::ops::mtp_input_fuse_bf16(
          d_emb, d_h39_chunk[g], dev.mtp_weights.pre_fc_norm_embedding,
          dev.mtp_weights.pre_fc_norm_hidden, dev.mtp_weights.fc_embedding,
          dev.mtp_weights.fc_hidden, d_hc_mtp, model_cfg.rms_norm_eps, ws, ws_bytes, cs);
      if (!s) return s;

      const auto& mlw = dev.mtp_weights.layer0;
      if (!mlw.attn_hc.hc_norm.empty()) {
        s = kernels::ops::hc_pre_mix_bf16(d_hc_mtp, mlw.attn_hc, d_x, d_inj,
                                          model_cfg.rms_norm_eps, ws, ws_bytes, cs);
        if (!s) return s;
        const int32_t mtp_qsa_idx = static_cast<int32_t>(dev.qsa_caches.size()) - 1;
        s = run_qsa_attention_block(g, slot_id, mtp_qsa_idx, mlw, d_x, d_pos, start_pos, num_tokens,
                                    /*is_prefill=*/(num_tokens > 8), use_fp16_acc, d_partial, ws,
                                    ws_bytes, /*kv_only=*/true);
        if (!s) return s;
      }
      return dev.compute_stream.synchronize();
    });
  }

  // Execute K chained MTP draft steps back-to-back on ONE GPU with ZERO intermediate host syncs!
  // Uses UVA-mapped pinned host embed_table_bf16 + device-controlled 28-SM Top-K sampling + penalty parity,
  // and captures all K steps inside a single CUDA Graph (mtp_draft_graphs[slot_id])!
  Status execute_mtp_draft_k_steps_on_gpu(int g,
                                          int32_t slot_id,
                                          int32_t mtp_cache_pos,
                                          uint32_t k_steps,
                                          bool graph_capture_mode,
                                          bool use_shortlist) {
    auto& dev = gpus[static_cast<size_t>(g)];
    void* cs = dev.compute_stream.native_handle();
    const int8_t dev_id = static_cast<int8_t>(dev.device_id);
    const int32_t H = model_cfg.hidden_size;
    const int32_t HC_DIM = model_cfg.hc_stream_dim();
    void* ws = dev.dec.ws;
    const size_t ws_bytes = dev.dec.ws_bytes;
    const int32_t mtp_qsa_idx = static_cast<int32_t>(dev.qsa_caches.size()) - 1;
    const void* uva_emb = uva_embed_dev_ptr[static_cast<size_t>(g)];
    const auto& mlw = dev.mtp_weights.layer0;

    TensorView d_emb = TensorView::make_contiguous(dev.dec.d_mtp_emb.data, {1, H}, DType::BF16,
                                                   MemorySpace::Device, dev_id);
    TensorView d_hc_mtp = TensorView::make_contiguous(dev.dec.d_mtp_hc.data, {1, HC_DIM},
                                                      DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_x = TensorView::make_contiguous(dev.dec.d_x.data, {1, H}, DType::BF16,
                                                 MemorySpace::Device, dev_id);
    TensorView d_inj = TensorView::make_contiguous(dev.dec.d_inj.data, {1, model_cfg.hc_count},
                                                   DType::FP32, MemorySpace::Device, dev_id);
    TensorView d_partial = TensorView::make_contiguous(dev.dec.d_partial.data, {1, H}, DType::BF16,
                                                       MemorySpace::Device, dev_id);
    const int32_t draft_vocab = use_shortlist ? frspec_vocab.draft_vocab_size : model_cfg.vocab_size;
    const int32_t draft_local = draft_vocab / 2;
    const QuantLinearDesc& lm_w = use_shortlist ? dev.lm_head_draft : dev.lm_head;
    const int32_t* d_draft_map = use_shortlist ? dev.d_draft_perm : dev.d_full_perm;
    const int32_t* d_draft_inv_map = use_shortlist ? dev.d_draft_inv_perm : dev.d_full_inv_perm;
    TensorView d_logits = TensorView::make_contiguous(dev.dec.d_logits.data,
                                                      {1, draft_vocab}, DType::BF16,
                                                      MemorySpace::Device, dev_id);
    TensorView d_local_logits = TensorView::make_contiguous(
        dev.dec.d_local_logits.data, {1, draft_local}, DType::BF16,
        MemorySpace::Device, dev_id);
    TensorView d_topk_ids = TensorView::make_contiguous(
        dev.dec.d_topk_ids.data, {1, model_cfg.num_experts_per_tok}, DType::INT32,
        MemorySpace::Device, dev_id);
    TensorView d_topk_w = TensorView::make_contiguous(
        dev.dec.d_topk_w.data, {1, model_cfg.num_experts_per_tok}, DType::FP32,
        MemorySpace::Device, dev_id);

    // Refresh seed, positions, sampling and penalty controls on every graph replay.
    Status s = cuda_memcpy_async(dev.dec.d_mtp_ctrl, h_mtp_ctrl_stage.host_ptr,
                                 sizeof(MtpDraftDeviceCtrl), MemorySpace::Device,
                                 MemorySpace::PinnedHost, cs);
    if (!s) return s;

    for (uint32_t step = 0; step < k_steps; ++step) {
      const int32_t cache_pos = mtp_cache_pos + static_cast<int32_t>(step);
      TensorView d_pos = TensorView::make_contiguous(
          dev.dec.d_mtp_ctrl->pos_steps + static_cast<size_t>(step) * 3ULL, {3, 1}, DType::INT32,
          MemorySpace::Device, dev_id);

      // Zero-host-sync GPU gather of BF16 embedding row directly from UVA pinned host table!
      s = kernels::ops::gather_embed_from_uva_bf16(&dev.dec.d_mtp_ctrl->tok_seq[step], uva_emb,
                                                   embed_vocab_size, H, d_emb, cs);
      if (!s) return s;

      s = kernels::ops::mtp_input_fuse_bf16(
          d_emb, dev.dec.d_mtp_h_cur, dev.mtp_weights.pre_fc_norm_embedding,
          dev.mtp_weights.pre_fc_norm_hidden, dev.mtp_weights.fc_embedding,
          dev.mtp_weights.fc_hidden, d_hc_mtp, model_cfg.rms_norm_eps, ws, ws_bytes, cs);
      if (!s) return s;

      if (!mlw.attn_hc.hc_norm.empty()) {
        s = kernels::ops::hc_pre_mix_bf16(d_hc_mtp, mlw.attn_hc, d_x, d_inj,
                                          model_cfg.rms_norm_eps, ws, ws_bytes, cs);
        if (!s) return s;
        const int32_t* dyn_sp =
            graph_capture_mode ? (dev.dec.d_mtp_ctrl->cache_pos_steps + step) : nullptr;
        const int32_t* dyn_sl =
            graph_capture_mode ? (dev.dec.d_mtp_ctrl->seq_len_steps + step) : nullptr;
        s = run_qsa_attention_block(g, slot_id, mtp_qsa_idx, mlw, d_x, d_pos, cache_pos, 1,
                                    /*is_prefill=*/false, false, d_partial, ws, ws_bytes,
                                    /*kv_only=*/false, graph_capture_mode, false, dyn_sp, dyn_sl);
        if (!s) return s;
        // Fused Attention AllReduce + HC-4 Inject + MLP HC-4 Pre-Mix
        s = comm.all_reduce_hc_inject_pre_mix_bf16(
            dev.device_id, d_partial.data, d_inj.data, d_hc_mtp.data, mlw.mlp_hc,
            model_cfg.rms_norm_eps, d_x, d_inj, 1, ws, ws_bytes, cs);
        if (!s) return s;

        s = kernels::ops::moe_router_topk_bf16(d_x, mlw.moe.router_weight, d_topk_ids, d_topk_w,
                                               model_cfg.num_experts_per_tok,
                                               model_cfg.norm_topk_prob, cs, ws, ws_bytes,
                                               mlw.moe.shared_gate_up.qweight);
        if (!s) return s;
        s = kernels::moe::marlin_moe_decode_fused(d_x, mlw.moe, d_topk_ids, d_topk_w, d_partial,
                                                  ws, ws_bytes, cs);
        if (!s) return s;
        // Fused MLP AllReduce + HC-4 Inject + MTP Final HC-4 Mixer (updates d_hc_mtp in-place!)
        s = comm.all_reduce_hc_inject_pre_mix_bf16(
            dev.device_id, d_partial.data, d_inj.data, d_hc_mtp.data, dev.mtp_weights.hc_mixer,
            model_cfg.rms_norm_eps, d_x, TensorView{}, 1, ws, ws_bytes, cs);
        if (!s) return s;

        s = cuda_memcpy_async(dev.dec.d_mtp_h_cur.data, d_hc_mtp.data, dev.dec.d_mtp_h_cur.nbytes(),
                              MemorySpace::Device, MemorySpace::Device, cs);
        if (!s) return s;
      } else {
        s = cuda_memcpy_async(dev.dec.d_mtp_h_cur.data, d_hc_mtp.data, dev.dec.d_mtp_h_cur.nbytes(),
                              MemorySpace::Device, MemorySpace::Device, cs);
        if (!s) return s;
        s = kernels::ops::hc_final_mix_bf16(d_hc_mtp, dev.mtp_weights.hc_mixer, d_x,
                                            model_cfg.rms_norm_eps, ws, ws_bytes, cs);
        if (!s) return s;
      }
      s = kernels::ops::quant_linear_bf16(d_x, lm_w, d_local_logits, false, ws, ws_bytes, cs);
      if (!s) return s;
      s = comm.all_gather_bf16(dev.device_id, d_local_logits.data, d_logits.data,
                               static_cast<size_t>(draft_local), cs);
      if (!s) return s;

      // Both GPUs have identical draft d_logits -> apply identical penalties & deterministic 28-SM Top-K
      // sampling (mapping shortlist/full indices back to original token IDs) with ZERO sync!
      s = kernels::ops::apply_sampling_penalties_device_ctrl(
          d_logits, dev.dec.d_pen_ids.as<int32_t>(), dev.dec.d_pen_cnts.as<int32_t>(),
          &dev.dec.d_mtp_ctrl->pen_ctrl, kMaxPenaltyTokens, cs,
          dev.dec.d_mtp_ctrl->tok_seq + 1, static_cast<int32_t>(step),
          d_draft_inv_map, model_cfg.vocab_size);
      if (!s) return s;

      int32_t* dist_ids =
          (g == 0) ? (dev.dec.d_draft_dist_ids +
                      static_cast<size_t>(step) * kernels::ops::kMaxSamplingDistK)
                   : nullptr;
      float* dist_probs =
          (g == 0) ? (dev.dec.d_draft_dist_probs +
                      static_cast<size_t>(step) * kernels::ops::kMaxSamplingDistK)
                   : nullptr;
      int32_t* dist_len = (g == 0) ? (dev.dec.d_draft_dist_lens + step) : nullptr;
      s = kernels::ops::sample_token_device_ctrl(d_logits, &dev.dec.d_mtp_ctrl->samp_steps[step],
                                                 &dev.dec.d_mtp_ctrl->tok_seq[step + 1], dist_ids,
                                                 dist_probs, dist_len, cs, d_draft_map);
      if (!s) return s;
    }

    if (g == 0) {
      auto* h_stage_i32 = static_cast<int32_t*>(h_tok_out_stage.host_ptr);
      s = cuda_memcpy_async(h_stage_i32 + 20, &dev.dec.d_mtp_ctrl->tok_seq[1],
                            static_cast<size_t>(k_steps) * sizeof(int32_t),
                            MemorySpace::PinnedHost, MemorySpace::Device, cs);
      if (!s) return s;
    }
    return Status::ok();
  }

  // Host-sync fallback when UVA is unavailable or the capped history may
  // have to evict entries as more draft tokens are added.
  Status execute_mtp_draft_step_fallback_on_gpu(int g,
                                                int32_t slot_id,
                                                int32_t mtp_cache_pos,
                                                uint32_t step,
                                                bool use_shortlist,
                                                SlotState* pen_sl = nullptr) {
    auto& dev = gpus[static_cast<size_t>(g)];
    void* cs = dev.compute_stream.native_handle();
    const int8_t dev_id = static_cast<int8_t>(dev.device_id);
    const int32_t H = model_cfg.hidden_size;
    const int32_t HC_DIM = model_cfg.hc_stream_dim();
    void* ws = dev.dec.ws;
    const size_t ws_bytes = dev.dec.ws_bytes;

    TensorView d_emb = TensorView::make_contiguous(dev.dec.d_mtp_emb.data, {1, H}, DType::BF16,
                                                   MemorySpace::Device, dev_id);
    TensorView d_hc_mtp = TensorView::make_contiguous(dev.dec.d_mtp_hc.data, {1, HC_DIM},
                                                      DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_x = TensorView::make_contiguous(dev.dec.d_x.data, {1, H}, DType::BF16,
                                                 MemorySpace::Device, dev_id);
    TensorView d_inj = TensorView::make_contiguous(dev.dec.d_inj.data, {1, model_cfg.hc_count},
                                                   DType::FP32, MemorySpace::Device, dev_id);
    TensorView d_partial = TensorView::make_contiguous(dev.dec.d_partial.data, {1, H}, DType::BF16,
                                                       MemorySpace::Device, dev_id);
    TensorView d_pos = TensorView::make_contiguous(dev.dec.d_pos.data, {3, 1}, DType::INT32,
                                                   MemorySpace::Device, dev_id);
    const int32_t draft_vocab = use_shortlist ? frspec_vocab.draft_vocab_size : model_cfg.vocab_size;
    const int32_t draft_local = draft_vocab / 2;
    const QuantLinearDesc& lm_w = use_shortlist ? dev.lm_head_draft : dev.lm_head;
    const int32_t* d_draft_map = use_shortlist ? dev.d_draft_perm : dev.d_full_perm;
    TensorView d_logits = TensorView::make_contiguous(dev.dec.d_logits.data,
                                                      {1, draft_vocab}, DType::BF16,
                                                      MemorySpace::Device, dev_id);
    TensorView d_local_logits = TensorView::make_contiguous(
        dev.dec.d_local_logits.data, {1, draft_local}, DType::BF16,
        MemorySpace::Device, dev_id);

    Status s = cuda_memcpy_async(d_emb.data, h_hc_stage.host_ptr, d_emb.nbytes(),
                                 MemorySpace::Device, MemorySpace::PinnedHost, cs);
    if (!s) return s;
    s = cuda_memcpy_async(d_pos.data, h_pos_stage.host_ptr, d_pos.nbytes(),
                          MemorySpace::Device, MemorySpace::PinnedHost, cs);
    if (!s) return s;

    s = kernels::ops::mtp_input_fuse_bf16(
        d_emb, dev.dec.d_mtp_h_cur, dev.mtp_weights.pre_fc_norm_embedding,
        dev.mtp_weights.pre_fc_norm_hidden, dev.mtp_weights.fc_embedding,
        dev.mtp_weights.fc_hidden, d_hc_mtp, model_cfg.rms_norm_eps, ws, ws_bytes, cs);
    if (!s) return s;

    const auto& mlw = dev.mtp_weights.layer0;
    if (!mlw.attn_hc.hc_norm.empty()) {
      s = kernels::ops::hc_pre_mix_bf16(d_hc_mtp, mlw.attn_hc, d_x, d_inj,
                                        model_cfg.rms_norm_eps, ws, ws_bytes, cs);
      if (!s) return s;
      const int32_t mtp_qsa_idx = static_cast<int32_t>(dev.qsa_caches.size()) - 1;
      s = run_qsa_attention_block(g, slot_id, mtp_qsa_idx, mlw, d_x, d_pos, mtp_cache_pos, 1,
                                  /*is_prefill=*/false, false, d_partial, ws, ws_bytes,
                                  /*kv_only=*/false, false, false, nullptr, nullptr);
      if (!s) return s;
      s = comm.all_reduce_hc_inject_pre_mix_bf16(
          dev.device_id, d_partial.data, d_inj.data, d_hc_mtp.data, mlw.mlp_hc,
          model_cfg.rms_norm_eps, d_x, d_inj, 1, ws, ws_bytes, cs);
      if (!s) return s;

      TensorView d_topk_ids = TensorView::make_contiguous(
          dev.dec.d_topk_ids.data, {1, model_cfg.num_experts_per_tok}, DType::INT32,
          MemorySpace::Device, dev_id);
      TensorView d_topk_w = TensorView::make_contiguous(
          dev.dec.d_topk_w.data, {1, model_cfg.num_experts_per_tok}, DType::FP32,
          MemorySpace::Device, dev_id);
      s = kernels::ops::moe_router_topk_bf16(d_x, mlw.moe.router_weight, d_topk_ids, d_topk_w,
                                             model_cfg.num_experts_per_tok,
                                             model_cfg.norm_topk_prob, cs, ws, ws_bytes,
                                             mlw.moe.shared_gate_up.qweight);
      if (!s) return s;
      s = kernels::moe::marlin_moe_decode_fused(d_x, mlw.moe, d_topk_ids, d_topk_w, d_partial,
                                                ws, ws_bytes, cs);
      if (!s) return s;
      s = comm.all_reduce_hc_inject_pre_mix_bf16(
          dev.device_id, d_partial.data, d_inj.data, d_hc_mtp.data, dev.mtp_weights.hc_mixer,
          model_cfg.rms_norm_eps, d_x, TensorView{}, 1, ws, ws_bytes, cs);
      if (!s) return s;
      s = cuda_memcpy_async(dev.dec.d_mtp_h_cur.data, d_hc_mtp.data, dev.dec.d_mtp_h_cur.nbytes(),
                            MemorySpace::Device, MemorySpace::Device, cs);
      if (!s) return s;
    } else {
      s = cuda_memcpy_async(dev.dec.d_mtp_h_cur.data, d_hc_mtp.data, dev.dec.d_mtp_h_cur.nbytes(),
                            MemorySpace::Device, MemorySpace::Device, cs);
      if (!s) return s;
      s = kernels::ops::hc_final_mix_bf16(d_hc_mtp, dev.mtp_weights.hc_mixer, d_x,
                                          model_cfg.rms_norm_eps, ws, ws_bytes, cs);
      if (!s) return s;
    }
    s = kernels::ops::quant_linear_bf16(d_x, lm_w, d_local_logits, false, ws, ws_bytes, cs);
    if (!s) return s;
    s = comm.all_gather_bf16(dev.device_id, d_local_logits.data, d_logits.data,
                             static_cast<size_t>(draft_local), cs);
    if (!s) return s;

    if (g == 0) {
      if (pen_sl != nullptr && pen_sl->req && has_active_penalties(pen_sl->req->req.sampling)) {
        s = apply_slot_penalties(*pen_sl, d_logits, cs, use_shortlist);
        if (!s) return s;
      }
      int32_t* dist_ids = dev.dec.d_draft_dist_ids +
                          static_cast<size_t>(step) * kernels::ops::kMaxSamplingDistK;
      float* dist_probs = dev.dec.d_draft_dist_probs +
                          static_cast<size_t>(step) * kernels::ops::kMaxSamplingDistK;
      int32_t* dist_len = dev.dec.d_draft_dist_lens + step;
      s = kernels::ops::sample_token_device_ctrl(d_logits, &dev.dec.d_mtp_ctrl->samp_steps[step],
                                                 &dev.dec.d_mtp_ctrl->tok_seq[step + 1], dist_ids,
                                                 dist_probs, dist_len, cs, d_draft_map);
      if (!s) return s;
      auto* h_stage_i32 = static_cast<int32_t*>(h_tok_out_stage.host_ptr);
      s = cuda_memcpy_async(h_stage_i32 + 17, &dev.dec.d_mtp_ctrl->tok_seq[step + 1],
                            sizeof(int32_t), MemorySpace::PinnedHost, MemorySpace::Device, cs);
      if (!s) return s;
    }
    return Status::ok();
  }

  // Run K chained speculative draft steps on MTP layer for `slot_id` (B=1 fast path).
  // Uses zero-host-sync GPU-resident UVA embed gather + stochastic 28-SM Top-K draft sampling
  // (storing normalized draft distributions for lossless Leviathan rejection verification!).
  Status run_mtp_draft_steps(SlotState& sl,
                             int32_t seed_token,
                             int32_t mtp_cache_pos,
                             int32_t mtp_rope_base,
                             uint32_t k_steps,
                             const kernels::ops::SamplingParams& step_sp,
                             std::vector<int32_t>& out_draft_tokens,
                             bool& out_has_draft_dist) {
    out_draft_tokens.clear();
    out_has_draft_dist = false;
    const int32_t slot_id = sl.slot_id;
    if (k_steps == 0 || k_steps >= static_cast<uint32_t>(kMaxMtpVerifyM) ||
        !gpus[0].mtp_weights.available || !gpus[0].dec.allocated || !h_mtp_ctrl_stage.host_ptr) {
      return Status::ok();
    }

    // Safely drop only MTP draft graphs on scheduler thread when FR-Spec shortlist toggled live.
    const uint64_t cur_mtp_gen = mtp_draft_graph_gen.load(std::memory_order_acquire);
    if (cur_mtp_gen != observed_mtp_draft_graph_gen) {
      for (int g = 0; g < 2; ++g) {
        auto& dev = gpus[static_cast<size_t>(g)];
        for (size_t si = 0; si < dev.mtp_draft_graphs.size(); ++si) {
          for (size_t ki = 0; ki < dev.mtp_draft_graphs[si].size(); ++ki) {
            dev.mtp_draft_graphs[si][ki].destroy();
            dev.mtp_graph_captured[si][ki] = false;
            dev.mtp_graph_failed[si][ki] = false;
          }
        }
      }
      observed_mtp_draft_graph_gen = cur_mtp_gen;
    }
    const bool use_shortlist = frspec_shortlist_enabled();

    const int32_t H = model_cfg.hidden_size;
    const size_t emb_row_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    const int32_t mtp_qsa_idx = static_cast<int32_t>(gpus[0].qsa_caches.size()) - 1;
    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
    const size_t s_idx = static_cast<size_t>(slot_id);
    const bool stochastic = (step_sp.temperature > 1e-6f && step_sp.top_k != 1);
    const bool has_pen = has_active_penalties(step_sp);
    const bool use_uva = (uva_embed_dev_ptr[0] != nullptr && uva_embed_dev_ptr[1] != nullptr);
    auto* ctrl = static_cast<MtpDraftDeviceCtrl*>(h_mtp_ctrl_stage.host_ptr);
    *ctrl = MtpDraftDeviceCtrl{};
    ctrl->tok_seq[0] = seed_token;
    bool use_uva_fast = use_uva;
    if (use_uva && has_pen) {
      // Stage the seed-inclusive history once. Each GPU combines it with the
      // prefix it has sampled so far, without mutating the slot's counts.
      int32_t gen_n = 0, prompt_n = 0;
      stage_slot_penalties_host(sl, gen_n, prompt_n);
      const int32_t total = gen_n + prompt_n;
      use_uva_fast = total > 0 && total + static_cast<int32_t>(k_steps) - 1 <= kMaxPenaltyTokens &&
                     !gpus[0].dec.d_pen_ids.empty() && !gpus[0].dec.d_pen_cnts.empty() &&
                     !gpus[1].dec.d_pen_ids.empty() && !gpus[1].dec.d_pen_cnts.empty();
      if (use_uva_fast) {
        ctrl->pen_ctrl = {total, step_sp.repetition_penalty, step_sp.frequency_penalty,
                          step_sp.presence_penalty, prompt_n};
      }
    }
    for (uint32_t step = 0; step < k_steps; ++step) {
      const int32_t cache_pos = mtp_cache_pos + static_cast<int32_t>(step);
      const int32_t pos_val = mtp_rope_base + static_cast<int32_t>(step);
      ctrl->pos_steps[step * 3 + 0] = pos_val;
      ctrl->pos_steps[step * 3 + 1] = pos_val;
      ctrl->pos_steps[step * 3 + 2] = pos_val;
      ctrl->cache_pos_steps[step] = cache_pos;
      ctrl->seq_len_steps[step] = cache_pos + 1;
      ctrl->samp_steps[step].temperature = stochastic ? step_sp.temperature : 0.0f;
      ctrl->samp_steps[step].top_p = step_sp.top_p;
      ctrl->samp_steps[step].top_k = step_sp.top_k;
      // Statistically independent deterministic draft seed per (base_seed, gen_pos, draft_step):
      ctrl->samp_steps[step].seed =
          (step_sp.seed + static_cast<uint64_t>(step) * 0x9e3779b97f4a7c15ULL) ^
          0x517cc1b727220a95ULL;
    }

    auto* h_stage_i32 = static_cast<int32_t*>(h_tok_out_stage.host_ptr);

    if (use_uva_fast) {
      // Keep variable-length H2D copies outside graph capture. The permanent
      // device buffers can be reused by verification once both streams finish.
      auto upload_history = [&](int g) -> Status {
        const size_t bytes = static_cast<size_t>(ctrl->pen_ctrl.num_unique) * sizeof(int32_t);
        if (bytes == 0) return Status::ok();
        auto& dev = gpus[static_cast<size_t>(g)];
        void* cs = dev.compute_stream.native_handle();
        Status st = cuda_memcpy_async(dev.dec.d_pen_ids.data, h_pen_ids_stage.host_ptr, bytes,
                                      MemorySpace::Device, MemorySpace::PinnedHost, cs);
        if (!st) return st;
        return cuda_memcpy_async(dev.dec.d_pen_cnts.data, h_pen_cnts_stage.host_ptr, bytes,
                                 MemorySpace::Device, MemorySpace::PinnedHost, cs);
      };
      const int32_t first_blk = mtp_cache_pos / blk_sz;
      const int32_t last_blk = (mtp_cache_pos + static_cast<int32_t>(k_steps) - 1) / blk_sz;
      const int32_t num_blks = last_blk - first_blk + 1;
      const bool tiered_graph_safe =
          !is_tiered || mtp_qsa_has_cold_uva() ||
          ((block_allocator.allocated_total() + num_blks < gpus[0].qsa_gpu_slots) &&
           !host::kv_tier_has_evictions(kv_tier, 0, mtp_qsa_idx) &&
           !host::kv_tier_has_evictions(kv_tier, 1, mtp_qsa_idx));
      const bool mtp_slot_graph_ok = (slot_id >= 0 && slot_id < kMaxSoloGraphSlots);
      const size_t k_idx = static_cast<size_t>(k_steps);
      const bool graph_eligible =
          (mtp_slot_graph_ok && rt_cfg.enable_cuda_graph &&
           k_idx >= 1 && k_idx < static_cast<size_t>(kMaxMtpVerifyM) &&
           !gpus[0].mtp_graph_failed[s_idx][k_idx] && !gpus[1].mtp_graph_failed[s_idx][k_idx] &&
           tiered_graph_safe);

      if (graph_eligible && gpus[0].mtp_graph_warmed_up[s_idx][k_idx]) {
        if (!gpus[0].mtp_graph_captured[s_idx][k_idx] ||
            !gpus[1].mtp_graph_captured[s_idx][k_idx]) {
          Status cap_st = run_dual_gpu([&](int g) -> Status {
            auto& dev = gpus[static_cast<size_t>(g)];
            Status s = dev.mtp_draft_graphs[s_idx][k_idx].begin_capture(dev.compute_stream);
            if (s.is_ok()) {
              s = execute_mtp_draft_k_steps_on_gpu(g, slot_id, mtp_cache_pos, k_steps,
                                                   /*graph_capture_mode=*/true, use_shortlist);
              Status end_s = dev.mtp_draft_graphs[s_idx][k_idx].end_capture(dev.compute_stream);
              if (s.is_ok()) s = end_s;
            }
            if (!s) {
              dev.mtp_draft_graphs[s_idx][k_idx].destroy();
              dev.mtp_graph_captured[s_idx][k_idx] = false;
              dev.mtp_graph_failed[s_idx][k_idx] = true;
              return s;
            }
            dev.mtp_graph_captured[s_idx][k_idx] = true;
            return Status::ok();
          });
          if (!cap_st) {
            log_diag("ait-warn",
                     "MTP draft K-step CUDA Graph capture (slot=" + std::to_string(slot_id) +
                         ", K=" + std::to_string(k_steps) +
                         ") fell back to eager: " + cap_st.message,
                     true);
          } else {
            log_diag("ait-graph",
                     "captured zero-sync MTP draft graph slot=" + std::to_string(slot_id) +
                         " K=" + std::to_string(k_steps));
          }
        }

        if (gpus[0].mtp_graph_captured[s_idx][k_idx] && gpus[1].mtp_graph_captured[s_idx][k_idx]) {
          std::vector<host::KvPagedBlockRef> mtp_refs;
          std::vector<int32_t> mtp_phys;
          if (is_tiered) {
            mtp_refs.resize(static_cast<size_t>(num_blks));
            mtp_phys.resize(static_cast<size_t>(num_blks));
            for (int32_t bi = 0; bi < num_blks; ++bi) {
              const int32_t lb = first_blk + bi;
              const int32_t pb = block_allocator.get_phys(slot_id, lb);
              mtp_refs[static_cast<size_t>(bi)] = {
                  slot_id, lb, pb, (bi == 0 && (mtp_cache_pos % blk_sz) != 0)};
              mtp_phys[static_cast<size_t>(bi)] = pb;
            }
          }
          Status st = run_dual_gpu([&](int g) -> Status {
            auto& dev = gpus[static_cast<size_t>(g)];
            auto& mc = dev.qsa_caches[static_cast<size_t>(mtp_qsa_idx)];
            void* cs = dev.compute_stream.native_handle();
            void* xs = dev.copy_stream.native_handle();
            std::vector<int32_t> hot_slots;
            if (is_tiered) {
              if (dev.kv_copy_ev_recorded) {
                dev.kv_copy_ev.wait_on(dev.compute_stream);
              }
              bool any_ev = false;
              Status ps = host::kv_tier_prepare_write_slots_paged(
                  kv_tier, g, mtp_qsa_idx, mtp_refs.data(), num_blks,
                  dev.d_layer_block_tables[static_cast<size_t>(mtp_qsa_idx)], max_blocks_per_slot,
                  mc.k_pool.data, mc.v_pool.data,
                  mc.k_scales.empty() ? nullptr : mc.k_scales.data,
                  mc.v_scales.empty() ? nullptr : mc.v_scales.data, cs, hot_slots, any_ev);
              if (!ps) return ps;
              if (any_ev && has_cold_uva(mc)) {
                Status ss = host::kv_tier_sync_archive_to_compute(kv_tier, g, mtp_qsa_idx, xs, cs);
                if (!ss) return ss;
              }
            }
            Status s = upload_history(g);
            if (!s) return s;
            s = dev.mtp_draft_graphs[s_idx][k_idx].launch(dev.compute_stream);
            if (!s) return s;
            if (is_tiered) {
              dev.kv_write_ev.record(dev.compute_stream);
              dev.kv_write_ev.wait_on(dev.copy_stream);
              Status as = host::kv_tier_archive_blocks_paged(
                  kv_tier, g, mtp_qsa_idx, mtp_phys.data(), hot_slots.data(), num_blks,
                  mc.k_pool.data, mc.v_pool.data,
                  mc.k_scales.empty() ? nullptr : mc.k_scales.data,
                  mc.v_scales.empty() ? nullptr : mc.v_scales.data, xs);
              if (!as) return as;
              dev.kv_copy_ev.record(dev.copy_stream);
              dev.kv_copy_ev_recorded = true;
            }
            return dev.compute_stream.synchronize();
          });
          if (!st) return st;
          out_draft_tokens.assign(h_stage_i32 + 20, h_stage_i32 + 20 + k_steps);
          out_has_draft_dist = stochastic;
          return Status::ok();
        }
      }

      // Eager zero-host-sync GPU-resident K-step loop (1 run_dual_gpu + 1 sync total!)
      Status st = run_dual_gpu([&](int g) -> Status {
        Status s = upload_history(g);
        if (!s) return s;
        s = execute_mtp_draft_k_steps_on_gpu(g, slot_id, mtp_cache_pos, k_steps,
                                             /*graph_capture_mode=*/false, use_shortlist);
        if (!s) return s;
        return gpus[static_cast<size_t>(g)].compute_stream.synchronize();
      });
      if (!st) return st;
      if (graph_eligible) {
        gpus[0].mtp_graph_warmed_up[s_idx][k_idx] = true;
        gpus[1].mtp_graph_warmed_up[s_idx][k_idx] = true;
      }
      out_draft_tokens.assign(h_stage_i32 + 20, h_stage_i32 + 20 + k_steps);
      out_has_draft_dist = stochastic;
      return Status::ok();
    }

    // Incremental per-step path for non-UVA or capacity-limited histories:
    // updates temporary generated token counts after each draft token so step i sees draft[0..i-1]!
    Status prep_st = run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      void* cs = dev.compute_stream.native_handle();
      return cuda_memcpy_async(dev.dec.d_mtp_ctrl, h_mtp_ctrl_stage.host_ptr,
                               sizeof(MtpDraftDeviceCtrl), MemorySpace::Device,
                               MemorySpace::PinnedHost, cs);
    });
    if (!prep_st) return prep_st;

    struct TempDraftCountGuard {
      std::unordered_map<int32_t, int32_t>& counts;
      std::vector<int32_t> added;
      ~TempDraftCountGuard() {
        for (int32_t tid : added) {
          auto it = counts.find(tid);
          if (it != counts.end()) {
            if (it->second <= 1) counts.erase(it);
            else it->second -= 1;
          }
        }
      }
    } draft_cnt_guard{sl.generated_tok_counts, {}};

    int32_t cur_tok = seed_token;
    for (uint32_t step = 0; step < k_steps; ++step) {
      const int32_t cache_pos = mtp_cache_pos + static_cast<int32_t>(step);
      const int32_t pos_val = mtp_rope_base + static_cast<int32_t>(step);
      const int32_t pos3[3] = {pos_val, pos_val, pos_val};

      if (embed_table_bf16 && cur_tok >= 0 && cur_tok < embed_vocab_size) {
        std::memcpy(h_hc_stage.host_ptr,
                    embed_table_bf16 + static_cast<size_t>(cur_tok) * static_cast<size_t>(H),
                    emb_row_bytes);
      } else {
        std::memset(h_hc_stage.host_ptr, 0, emb_row_bytes);
      }
      std::memcpy(h_pos_stage.host_ptr, pos3, sizeof(pos3));

      Status st = run_dual_gpu([&](int g) -> Status {
        Status s = execute_mtp_draft_step_fallback_on_gpu(g, slot_id, cache_pos, step,
                                                          use_shortlist, &sl);
        if (!s) return s;
        return gpus[static_cast<size_t>(g)].compute_stream.synchronize();
      });
      if (!st) return st;
      const int32_t next_draft = h_stage_i32[17];
      out_draft_tokens.push_back(next_draft);
      if (has_pen) {
        sl.generated_tok_counts[next_draft] += 1;
        draft_cnt_guard.added.push_back(next_draft);
      }
      cur_tok = next_draft;
    }
    out_has_draft_dist = stochastic;
    return Status::ok();
  }

  // Snapshot `slot_id`'s DeltaNet + PLE + all 11 QSA tails AND seed d_mtp_h_cur <- d_h39[slot_id]!
  Status save_rollback_checkpoints(int32_t slot_id, int32_t main_seq_len, int32_t mtp_seq_len) {
    return run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      void* cs = dev.compute_stream.native_handle();
      uint8_t* bak = static_cast<uint8_t*>(dev.deltanet_backup_buf);
      for (size_t i = 0; i < dev.dn_ssm_pools.size(); ++i) {
        auto ssm = dev.dn_ssm_pools[i].slice_dim0(slot_id, 1);
        auto conv = dev.dn_conv_pools[i].slice_dim0(slot_id, 1);
        const size_t sb = ssm.nbytes();
        const size_t cb = conv.nbytes();
        const size_t stride = (sb + cb + 255ULL) & ~255ULL;
        Status st = cuda_memcpy_async(bak, ssm.data, sb, MemorySpace::Device, MemorySpace::Device, cs);
        if (!st) return st;
        st = cuda_memcpy_async(bak + sb, conv.data, cb, MemorySpace::Device, MemorySpace::Device, cs);
        if (!st) return st;
        bak += stride;
      }
      auto ple_s = dev.ple_slot_state(slot_id);
      Status st = cuda_memcpy_async(dev.ple_conv_backup_buf, ple_s.data, ple_s.nbytes(),
                                    MemorySpace::Device, MemorySpace::Device, cs);
      if (!st) return st;
      if (dev.dec.allocated) {
        auto h39_s = dev.dec.d_h39_for_slot(slot_id);
        st = cuda_memcpy_async(dev.dec.d_mtp_h_cur.data, h39_s.data, h39_s.nbytes(),
                               MemorySpace::Device, MemorySpace::Device, cs);
        if (!st) return st;
      }
      const size_t mtp_q = dev.qsa_caches.size() - 1;
      for (size_t q = 0; q < dev.qsa_caches.size(); ++q) {
        const auto& c = dev.qsa_caches[q];
        auto& b = dev.qsa_tail_backups[q];
        const int32_t sl = (q == mtp_q) ? mtp_seq_len : main_seq_len;
        b.seq_len = sl;
        b.tail_len = sl % std::max<int32_t>(1, c.block_size);
        auto tail_s = dev.qsa_indexer_tails_pool[q].slice_dim0(slot_id, 1);
        st = cuda_memcpy_async(b.tail_bf16, tail_s.data, b.tail_bf16_bytes, MemorySpace::Device,
                               MemorySpace::Device, cs);
        if (!st) return st;
        st = cuda_memcpy_async(b.tail_pos, dev.qsa_indexer_tail_pos_pool[q] + slot_id * 3,
                               b.tail_pos_bytes, MemorySpace::Device, MemorySpace::Device, cs);
        if (!st) return st;
      }
      return Status::ok();
    });
  }

  // ZERO-40L-REPLAY MTP/Suffix/Burst Finalization + Unified qsa_caches[10] Sync for `slot_id` in ONE dual-GPU pass!
  Status finalize_mtp_step(int32_t slot_id,
                           int32_t step_start_pos,
                           int32_t mtp_cache_pos,
                           int32_t mtp_rope_base,
                           int32_t h_num_acc,
                           int32_t n_verify,
                           int32_t mrope_delta,
                           const int32_t* mtp_sync_toks,
                           const VerifyReplayBuffers* burst_replay = nullptr) {
    const int32_t H = model_cfg.hidden_size;
    const int32_t HC_DIM = model_cfg.hc_stream_dim();
    const bool partial_accept = (h_num_acc < n_verify);
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);

    auto* emb_dst = static_cast<uint16_t*>(h_hc_stage.host_ptr);
    const size_t emb_row_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
    for (int32_t t = 0; t < h_num_acc; ++t) {
      const int32_t tid = mtp_sync_toks[t];
      if (embed_table_bf16 && tid >= 0 && tid < embed_vocab_size) {
        std::memcpy(emb_dst + static_cast<size_t>(t) * static_cast<size_t>(H),
                    embed_table_bf16 + static_cast<size_t>(tid) * static_cast<size_t>(H),
                    emb_row_bytes);
      } else {
        std::memset(emb_dst + static_cast<size_t>(t) * static_cast<size_t>(H), 0, emb_row_bytes);
      }
    }

    auto* pos_dst = static_cast<int32_t*>(h_pos_stage.host_ptr);
    constexpr int32_t kMtpPosOff = 256;  // Disjoint from 3 * h_num_acc (<= 192 for M <= 64!)
    for (int32_t i = 0; i < h_num_acc; ++i) {
      const int32_t p_main = step_start_pos + i + mrope_delta;
      pos_dst[i] = p_main;
      pos_dst[h_num_acc + i] = p_main;
      pos_dst[2 * h_num_acc + i] = p_main;
      const int32_t p_mtp = mtp_rope_base + i;
      pos_dst[kMtpPosOff + i] = p_mtp;
      pos_dst[kMtpPosOff + h_num_acc + i] = p_mtp;
      pos_dst[kMtpPosOff + 2 * h_num_acc + i] = p_mtp;
    }

    const kernels::deltanet::DeltaNetParams dn_params{
        model_cfg.deltanet_num_k_heads / 2,
        model_cfg.deltanet_num_v_heads / 2,
        model_cfg.deltanet_key_head_dim,
        model_cfg.deltanet_value_head_dim,
        model_cfg.deltanet_conv_kernel_size,
        model_cfg.deltanet_chunk_size,
        model_cfg.rms_norm_eps,
    };

    return run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      ArenaScope fin_scope(dev.arena);
      void* cs = dev.compute_stream.native_handle();
      const int8_t dev_id = static_cast<int8_t>(dev.device_id);
      void* ws = dev.dec.ws;
      const size_t ws_bytes = dev.dec.ws_bytes;
      const size_t mtp_qsa_idx = dev.qsa_caches.size() - 1;
      const VerifyReplayBuffers* br =
          burst_replay ? &burst_replay[static_cast<size_t>(g)] : nullptr;
      const bool use_fixed_fin = (h_num_acc <= kMaxDecodeM && dev.dec.allocated);
      Status st;

      if (partial_accept) {
        // 1. Restore pre-step DeltaNet, PLE conv, and all 11 QSA Indexer tail checkpoints for `slot_id`
        const uint8_t* bak = static_cast<const uint8_t*>(dev.deltanet_backup_buf);
        for (size_t i = 0; i < dev.dn_ssm_pools.size(); ++i) {
          auto ssm = dev.dn_ssm_pools[i].slice_dim0(slot_id, 1);
          auto conv = dev.dn_conv_pools[i].slice_dim0(slot_id, 1);
          const size_t sb = ssm.nbytes();
          const size_t cb = conv.nbytes();
          const size_t stride = (sb + cb + 255ULL) & ~255ULL;
          st = cuda_memcpy_async(ssm.data, bak, sb, MemorySpace::Device, MemorySpace::Device, cs);
          if (!st) return st;
          st = cuda_memcpy_async(conv.data, bak + sb, cb, MemorySpace::Device, MemorySpace::Device, cs);
          if (!st) return st;
          bak += stride;
        }
        auto ple_s = dev.ple_slot_state(slot_id);
        st = cuda_memcpy_async(ple_s.data, dev.ple_conv_backup_buf, ple_s.nbytes(),
                               MemorySpace::Device, MemorySpace::Device, cs);
        if (!st) return st;
        for (size_t q = 0; q < dev.qsa_caches.size(); ++q) {
          const auto& b = dev.qsa_tail_backups[q];
          auto tail_s = dev.qsa_indexer_tails_pool[q].slice_dim0(slot_id, 1);
          cuda_memcpy_async(tail_s.data, b.tail_bf16, b.tail_bf16_bytes, MemorySpace::Device,
                            MemorySpace::Device, cs);
          cuda_memcpy_async(dev.qsa_indexer_tail_pos_pool[q] + slot_id * 3, b.tail_pos,
                            b.tail_pos_bytes, MemorySpace::Device, MemorySpace::Device, cs);
        }

        // 2. Replay ONLY Layer-1 PLE dilated conv1d state on [0..h_num_acc-1]
        if (model_cfg.engram_enabled && rt_cfg.engram_mode != EngramMode::Disabled &&
            !dev.ple.key_proj.qweight.empty()) {
          void* eng_ptr = br ? br->d_engram.data : dev.dec.d_engram.data;
          void* ple_in_ptr = br ? br->verify_ple_hc_in.data : dev.dec.verify_ple_hc_in.data;
          TensorView d_eng_s = TensorView::make_contiguous(
              eng_ptr, {h_num_acc, model_cfg.engram_embed_dim}, DType::BF16,
              MemorySpace::Device, dev_id);
          TensorView d_hc_in_s = TensorView::make_contiguous(
              ple_in_ptr, {h_num_acc, HC_DIM}, DType::BF16, MemorySpace::Device, dev_id);
          TensorView d_hc_dummy =
              use_fixed_fin ? TensorView::make_contiguous(dev.dec.d_hc_ple.data,
                                                          {h_num_acc, HC_DIM}, DType::BF16,
                                                          MemorySpace::Device, dev_id)
                            : dev.arena.alloc_tensor({h_num_acc, HC_DIM}, DType::BF16);
          if (d_hc_dummy.empty()) {
            return Status::error("GPU DeviceArena exhausted in finalize_mtp_step (PLE replay)");
          }
          st = kernels::ops::ple_conv_gate_bf16(
              d_eng_s, d_hc_in_s, dev.ple.key_proj, dev.ple.value_proj, dev.ple.conv1d,
              dev.ple.norm_query, dev.ple.norm_key, dev.ple.norm_conv, ple_s, d_hc_dummy,
              model_cfg.rms_norm_eps, ws, ws_bytes, cs);
          if (!st) return st;
        }

        // 3. Replay ONLY 30L DeltaNet recurrent step on saved verify activations
        TensorView d_dn_out_s =
            use_fixed_fin
                ? TensorView::make_contiguous(
                      dev.dec.d_dn_out.data,
                      {1, h_num_acc, dn_params.num_v_heads_local, dn_params.val_head_dim},
                      DType::BF16, MemorySpace::Device, dev_id)
                : dev.arena.alloc_tensor(
                      {1, h_num_acc, dn_params.num_v_heads_local, dn_params.val_head_dim},
                      DType::BF16);
        if (d_dn_out_s.empty()) {
          return Status::error("GPU DeviceArena exhausted in finalize_mtp_step (DeltaNet replay)");
        }
        for (size_t dn_idx = 0; dn_idx < deltanet_layer_indices.size(); ++dn_idx) {
          const auto& lw = dev.layers[static_cast<size_t>(deltanet_layer_indices[dn_idx])];
          const int32_t qkv_dim = lw.dn_in_qkv.out_features > 0 ? lw.dn_in_qkv.out_features : 4096;
          const int32_t z_dim = lw.dn_in_z.out_features > 0 ? lw.dn_in_z.out_features : 2048;
          void* qkv_p = br ? br->dn_qkv[dn_idx].data : dev.dec.verify_dn_qkv[dn_idx].data;
          void* z_p = br ? br->dn_z[dn_idx].data : dev.dec.verify_dn_z[dn_idx].data;
          void* a_p = br ? br->dn_a[dn_idx].data : dev.dec.verify_dn_a[dn_idx].data;
          void* b_p = br ? br->dn_b[dn_idx].data : dev.dec.verify_dn_b[dn_idx].data;
          TensorView d_qkv = TensorView::make_contiguous(qkv_p, {1, h_num_acc, qkv_dim},
                                                         DType::BF16, MemorySpace::Device, dev_id);
          TensorView d_z = TensorView::make_contiguous(z_p, {1, h_num_acc, z_dim}, DType::BF16,
                                                       MemorySpace::Device, dev_id);
          TensorView d_a = TensorView::make_contiguous(
              a_p, {1, h_num_acc, dn_params.num_v_heads_local}, DType::BF16,
              MemorySpace::Device, dev_id);
          TensorView d_b = TensorView::make_contiguous(
              b_p, {1, h_num_acc, dn_params.num_v_heads_local}, DType::BF16,
              MemorySpace::Device, dev_id);
          auto dn_slot = dev.dn_slot_state(static_cast<int32_t>(dn_idx), slot_id);
          st = kernels::deltanet::deltanet_decode_step(
              d_qkv, d_z, lw.dn_conv1d, d_a, d_b, lw.dn_a_log, lw.dn_dt_bias, lw.dn_norm,
              dn_slot, d_dn_out_s, dn_params, cs);
          if (!st) return st;
        }

        // 4. Replay ONLY 10L QSA Indexer 4-token compression into slot's physical indexer blocks
        TensorView d_main_pos =
            use_fixed_fin ? TensorView::make_contiguous(dev.dec.d_pos.data, {3, h_num_acc},
                                                        DType::INT32, MemorySpace::Device, dev_id)
                          : dev.arena.alloc_tensor({3, h_num_acc}, DType::INT32);
        if (d_main_pos.empty()) {
          return Status::error("GPU DeviceArena exhausted in finalize_mtp_step (QSA pos)");
        }
        st = cuda_memcpy_async(d_main_pos.data, pos_dst, d_main_pos.nbytes(),
                               MemorySpace::Device, MemorySpace::PinnedHost, cs);
        if (!st) return st;
        for (size_t q = 0; q < qsa_layer_indices.size(); ++q) {
          const auto& lw = dev.layers[static_cast<size_t>(qsa_layer_indices[q])];
          auto cache = dev.make_slot_qsa_view(static_cast<int32_t>(q), slot_id, step_start_pos,
                                              max_blocks_per_slot, is_tiered);
          void* idx_k_p = br ? br->qsa_idx_k[q].data : dev.dec.verify_qsa_idx_k[q].data;
          TensorView d_idx_k = TensorView::make_contiguous(
              idx_k_p,
              {1, h_num_acc, model_cfg.qsa_indexer_kv_heads, model_cfg.qsa_indexer_head_dim},
              DType::BF16, MemorySpace::Device, dev_id);
          st = kernels::qsa::qsa_indexer_compress_k_bf16(
              d_idx_k, lw.qsa_idx_k_norm, d_main_pos, model_cfg.rope_theta,
              model_cfg.mrope_section, model_cfg.rms_norm_eps, cache, step_start_pos, cs);
          if (!st) return st;
        }
      } else {
        // Full acceptance: rewind ONLY qsa_caches[10] tail checkpoint for `slot_id`
        const auto& mb = dev.qsa_tail_backups[mtp_qsa_idx];
        auto tail_s = dev.qsa_indexer_tails_pool[mtp_qsa_idx].slice_dim0(slot_id, 1);
        cuda_memcpy_async(tail_s.data, mb.tail_bf16, mb.tail_bf16_bytes, MemorySpace::Device,
                          MemorySpace::Device, cs);
        cuda_memcpy_async(dev.qsa_indexer_tail_pos_pool[mtp_qsa_idx] + slot_id * 3, mb.tail_pos,
                          mb.tail_pos_bytes, MemorySpace::Device, MemorySpace::Device, cs);
      }

      // 5. Unified exact MTP qsa_caches[10] sync + d_h39[slot_id] seed update
      const size_t hc_row_bytes = static_cast<size_t>(HC_DIM) * sizeof(uint16_t);
      auto h39_slot = dev.dec.d_h39_for_slot(slot_id);
      const TensorView& h39_ver_src = br ? br->d_h39_verify : dev.dec.d_h39_verify;
      TensorView d_mtp_h_in =
          use_fixed_fin ? TensorView::make_contiguous(dev.dec.d_mtp_h_in.data, {h_num_acc, HC_DIM},
                                                      DType::BF16, MemorySpace::Device, dev_id)
                        : dev.arena.alloc_tensor({h_num_acc, HC_DIM}, DType::BF16);
      TensorView d_emb =
          use_fixed_fin ? TensorView::make_contiguous(dev.dec.d_mtp_emb.data, {h_num_acc, H},
                                                      DType::BF16, MemorySpace::Device, dev_id)
                        : dev.arena.alloc_tensor({h_num_acc, H}, DType::BF16);
      TensorView d_hc_mtp =
          use_fixed_fin ? TensorView::make_contiguous(dev.dec.d_mtp_hc.data, {h_num_acc, HC_DIM},
                                                      DType::BF16, MemorySpace::Device, dev_id)
                        : dev.arena.alloc_tensor({h_num_acc, HC_DIM}, DType::BF16);
      TensorView d_x =
          use_fixed_fin ? TensorView::make_contiguous(dev.dec.d_x.data, {h_num_acc, H}, DType::BF16,
                                                      MemorySpace::Device, dev_id)
                        : dev.arena.alloc_tensor({h_num_acc, H}, DType::BF16);
      TensorView d_inj =
          use_fixed_fin
              ? TensorView::make_contiguous(dev.dec.d_inj.data, {h_num_acc, model_cfg.hc_count},
                                            DType::FP32, MemorySpace::Device, dev_id)
              : dev.arena.alloc_tensor({h_num_acc, model_cfg.hc_count}, DType::FP32);
      TensorView d_mtp_pos =
          use_fixed_fin ? TensorView::make_contiguous(dev.dec.d_pos.data, {3, h_num_acc},
                                                      DType::INT32, MemorySpace::Device, dev_id)
                        : dev.arena.alloc_tensor({3, h_num_acc}, DType::INT32);
      if (d_mtp_h_in.empty() || d_emb.empty() || d_hc_mtp.empty() || d_x.empty() ||
          d_inj.empty() || d_mtp_pos.empty()) {
        return Status::error("GPU DeviceArena exhausted in finalize_mtp_step (MTP sync)");
      }
      TensorView d_partial;

      st = cuda_memcpy_async(d_mtp_h_in.data, h39_slot.data, hc_row_bytes,
                             MemorySpace::Device, MemorySpace::Device, cs);
      if (!st) return st;
      if (h_num_acc > 1) {
        st = cuda_memcpy_async(static_cast<uint8_t*>(d_mtp_h_in.data) + hc_row_bytes,
                               h39_ver_src.data,
                               static_cast<size_t>(h_num_acc - 1) * hc_row_bytes,
                               MemorySpace::Device, MemorySpace::Device, cs);
        if (!st) return st;
      }
      TensorView last_h = h39_ver_src.slice_dim0(h_num_acc - 1, 1);
      st = cuda_memcpy_async(h39_slot.data, last_h.data, hc_row_bytes,
                             MemorySpace::Device, MemorySpace::Device, cs);
      if (!st) return st;

      st = cuda_memcpy_async(d_emb.data, h_hc_stage.host_ptr, d_emb.nbytes(),
                             MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!st) return st;
      st = cuda_memcpy_async(d_mtp_pos.data, pos_dst + kMtpPosOff, d_mtp_pos.nbytes(),
                             MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!st) return st;

      st = kernels::ops::mtp_input_fuse_bf16(
          d_emb, d_mtp_h_in, dev.mtp_weights.pre_fc_norm_embedding,
          dev.mtp_weights.pre_fc_norm_hidden, dev.mtp_weights.fc_embedding,
          dev.mtp_weights.fc_hidden, d_hc_mtp, model_cfg.rms_norm_eps, ws, ws_bytes, cs);
      if (!st) return st;

      const auto& mlw = dev.mtp_weights.layer0;
      if (!mlw.attn_hc.hc_norm.empty()) {
        st = kernels::ops::hc_pre_mix_bf16(d_hc_mtp, mlw.attn_hc, d_x, d_inj,
                                           model_cfg.rms_norm_eps, ws, ws_bytes, cs);
        if (!st) return st;
        st = run_qsa_attention_block(g, slot_id, static_cast<int32_t>(mtp_qsa_idx), mlw, d_x,
                                     d_mtp_pos, mtp_cache_pos, h_num_acc, /*is_prefill=*/false,
                                     false, d_partial, ws, ws_bytes, /*kv_only=*/true);
        if (!st) return st;
      }
      return dev.compute_stream.synchronize();
    });
  }

  // Canonical logical-order Radix Prefix Snapshot pack/unpack (slot-independent & fragmentation-safe!)
  bool pack_radix_snapshot(int32_t slot_id,
                           int32_t seq_len,
                           int32_t mtp_seq_len,
                           const TensorView d_h39_last[2],
                           std::vector<uint8_t>& out_dn_ple,
                           std::vector<uint8_t>& out_qsa) {
    const size_t dn_b = gpus[0].deltanet_single_slot_bytes;
    const size_t ple_b = gpus[0].ple_conv_single_slot_bytes;
    const size_t h39_b = static_cast<size_t>(model_cfg.hc_stream_dim()) * sizeof(uint16_t);
    out_dn_ple.resize(2ULL * (dn_b + ple_b + h39_b));

    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
    const int32_t num_blocks = (seq_len + blk_sz - 1) / blk_sz;
    // Do not serialize stale KV from the optional draft layer when the
    // request used only the base model. Both payloads use the QSA3 layout.
    const int32_t main_layers = static_cast<int32_t>(qsa_layer_indices.size());
    const int32_t n_qsa = main_layers + (mtp_seq_len > 0 ? 1 : 0);
    if (n_qsa <= 0 || n_qsa > static_cast<int32_t>(gpus[0].qsa_caches.size())) return false;
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    if (block_allocator.slot_blocks(slot_id) < num_blocks) return false;
    const int32_t* slot_phys = block_allocator.slot_table_data(slot_id);

    // In tiered mode, blocks up to qsa_gpu_slots can be packed seamlessly from GPU hot slots
    // OR directly from Tier-1 Pinned Cold RAM if a concurrent slot evicted any block earlier!
    if (is_tiered) {
      if (num_blocks > gpus[0].qsa_gpu_slots) return false;
      const auto drained = run_dual_gpu([&](int g) -> Status {
        auto& dev = gpus[static_cast<size_t>(g)];
        dev.kv_copy_ev_recorded = false;
        return dev.copy_stream.synchronize();
      });
      if (!drained) return false;
    }

    QsaRadixSnapHeader hdr{};
    hdr.kv_mode = static_cast<uint32_t>(rt_cfg.kv_mode);
    hdr.profile = static_cast<uint32_t>(rt_cfg.profile);
    hdr.engram_mode = static_cast<uint32_t>(rt_cfg.engram_mode);
    hdr.seq_len = seq_len;
    hdr.num_blocks = num_blocks;
    hdr.num_layers = n_qsa;

    const auto& c0 = gpus[0].qsa_caches[0];
    const size_t idx_k_blk = static_cast<size_t>(c0.indexer_kv_heads) * c0.indexer_head_dim;
    const size_t idx_s_blk = static_cast<size_t>(c0.indexer_kv_heads) * 2ULL;
    const size_t idx_k_slice = static_cast<size_t>(num_blocks) * idx_k_blk;
    const size_t idx_s_slice = static_cast<size_t>(num_blocks) * idx_s_blk;
    const size_t tail_b = gpus[0].qsa_tail_backups[0].tail_bf16_bytes;
    const size_t tail_p_b = gpus[0].qsa_tail_backups[0].tail_pos_bytes;
    const size_t kv_blk_b = gpus[0].qsa_block_kv_bytes;
    const size_t kv_v_blk_b = gpus[0].qsa_block_v_bytes;
    const size_t k_slice = static_cast<size_t>(num_blocks) * kv_blk_b;
    const size_t v_slice = static_cast<size_t>(num_blocks) * kv_v_blk_b;
    const size_t scale_blk_b =
        c0.k_scales.empty()
            ? 0
            : (c0.k_scales.nbytes() / static_cast<size_t>(std::max<int32_t>(1, gpus[0].qsa_gpu_slots)));
    const size_t scale_slice = static_cast<size_t>(num_blocks) * scale_blk_b;
    const size_t bt_slice = is_tiered ? (static_cast<size_t>(num_blocks) * sizeof(int32_t)) : 0ULL;
    const size_t per_layer_bytes = 2ULL * sizeof(int32_t) + idx_k_slice + idx_s_slice + tail_b +
                                   tail_p_b + k_slice + v_slice + 2ULL * scale_slice + bt_slice;

    out_qsa.resize(sizeof(hdr) + 2ULL * static_cast<size_t>(n_qsa) * per_layer_bytes);
    std::memcpy(out_qsa.data(), &hdr, sizeof(hdr));

    resident_snapshot_id = 0;
    const auto packed = run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      SnapshotCopies<MemorySpace::Host> copies(dev.compute_stream);
      uint8_t* dn_dst = out_dn_ple.data() + static_cast<size_t>(g) * (dn_b + ple_b + h39_b);
      const size_t dn_bytes = dn_b + ple_b + h39_b;
      // The full snapshot always goes to host memory. While a long prompt
      // occupies the optional mirror, a shorter one uses its usual LRU image.
      dev.prefix_valid = dev.prefix_image && !slots[slot_id].parked_prompt.logits ? kPrefixBytes : 0;
      copies.mirror(dn_dst, dev.prefix_image, 0, dev.prefix_valid);
      uint8_t* dn_cur = dn_dst;
      for (size_t i = 0; i < dev.dn_ssm_pools.size(); ++i) {
        auto ssm = dev.dn_ssm_pools[i].slice_dim0(slot_id, 1);
        auto conv = dev.dn_conv_pools[i].slice_dim0(slot_id, 1);
        const size_t sb = ssm.nbytes();
        const size_t cb = conv.nbytes();
        const size_t stride = (sb + cb + 255ULL) & ~255ULL;
        copies.copy(dn_cur, ssm.data, sb);
        copies.copy(dn_cur + sb, conv.data, cb);
        dn_cur += stride;
      }
      auto ple_s = dev.ple_slot_state(slot_id);
      copies.copy(dn_dst + dn_b, ple_s.data, ple_b);
      if (!d_h39_last[g].empty()) {
        copies.copy(dn_dst + dn_b + ple_b, d_h39_last[g].data, h39_b);
      } else {
        std::memset(dn_dst + dn_b + ple_b, 0, h39_b);
        dev.prefix_valid = std::min(dev.prefix_valid, dn_b + ple_b);
      }

      uint8_t* q_dst = out_qsa.data() + sizeof(hdr) +
                       static_cast<size_t>(g) * static_cast<size_t>(n_qsa) * per_layer_bytes;
      copies.mirror(q_dst, dev.prefix_image, dn_bytes, dev.prefix_valid);
      std::vector<int32_t> kv_src_slots(static_cast<size_t>(num_blocks), -1);
      for (int32_t q = 0; q < n_qsa; ++q) {
        const auto& c = dev.qsa_caches[static_cast<size_t>(q)];
        const int32_t layer_sl = (q == main_layers) ? mtp_seq_len : seq_len;
        const int32_t layer_tail = layer_sl % blk_sz;
        uint8_t* p = q_dst + static_cast<size_t>(q) * per_layer_bytes;
        std::memcpy(p, &layer_sl, sizeof(int32_t));
        p += sizeof(int32_t);
        std::memcpy(p, &layer_tail, sizeof(int32_t));
        p += sizeof(int32_t);

        copies.runs(p, c.indexer_k_fp8.data, slot_phys, num_blocks, idx_k_blk);
        p += idx_k_slice;
        copies.runs(p, c.indexer_k_scales.data, slot_phys, num_blocks, idx_s_blk);
        p += idx_s_slice;

        auto tail_s = dev.qsa_indexer_tails_pool[static_cast<size_t>(q)].slice_dim0(slot_id, 1);
        copies.copy(p, tail_s.data, tail_b);
        p += tail_b;
        copies.copy(p, dev.qsa_indexer_tail_pos_pool[static_cast<size_t>(q)] + slot_id * 3,
                          tail_p_b);
        p += tail_p_b;

        if (is_tiered) {
          auto st = host::kv_tier_get_hot_slots(kv_tier, g, q, slot_phys, num_blocks,
                                                kv_src_slots.data());
          if (!st) return st;
          // Evicted KV is packed directly on the host. Never read unwritten
          // ranges from the device mirror on a later fragmented restore.
          if (copies.resident && std::find(kv_src_slots.begin(), kv_src_slots.end(), -1) !=
                                    kv_src_slots.end()) {
            dev.prefix_valid = std::min(dev.prefix_valid, dn_bytes + q * per_layer_bytes);
            copies.resident = 0;
          }
        } else if (q == 0) {
          std::copy_n(slot_phys, num_blocks, kv_src_slots.data());
        }
        uint8_t* dst_k_base = p;
        copies.runs(dst_k_base, c.k_pool.data, kv_src_slots.data(), num_blocks, kv_blk_b);
        p += k_slice;
        uint8_t* dst_v_base = p;
        copies.runs(dst_v_base, c.v_pool.data, kv_src_slots.data(), num_blocks, kv_v_blk_b);
        p += v_slice;
        uint8_t* dst_ks_base = nullptr;
        uint8_t* dst_vs_base = nullptr;
        if (scale_slice > 0) {
          dst_ks_base = p;
          copies.runs(dst_ks_base, c.k_scales.data, kv_src_slots.data(), num_blocks,
                          scale_blk_b);
          p += scale_slice;
          dst_vs_base = p;
          copies.runs(dst_vs_base, c.v_scales.data, kv_src_slots.data(), num_blocks,
                          scale_blk_b);
          p += scale_slice;
        }
        if (is_tiered) {
          for (int32_t lb = 0; lb < num_blocks; ++lb) {
            if (kv_src_slots[static_cast<size_t>(lb)] < 0) {
              if (!host::kv_tier_copy_block_from_cold(
                  kv_tier, g, q, slot_phys[lb],
                  dst_k_base + static_cast<size_t>(lb) * kv_blk_b,
                  dst_v_base + static_cast<size_t>(lb) * kv_blk_b,
                  dst_ks_base ? (dst_ks_base + static_cast<size_t>(lb) * scale_blk_b) : nullptr,
                  dst_vs_base ? (dst_vs_base + static_cast<size_t>(lb) * scale_blk_b) : nullptr)) {
                return Status::error("Missing cold block during radix snapshot");
              }
            }
          }
        }
        if (bt_slice > 0) {
          for (int32_t lb = 0; lb < num_blocks; ++lb) {
            std::memcpy(p + lb * sizeof(lb), &lb, sizeof(lb));
          }
        }
      }
      return copies.finish();
    });
    return packed.is_ok();
  }

  static bool identity_mapping(const int32_t* table, int32_t blocks) {
    for (int i = 0; i < blocks; ++i) {
      if (table[i] != i) return false;
    }
    return true;
  }

  // An idle pool retains its contents, but no capacity is reserved. Only
  // record the fast path when every complete, immutable block has the
  // canonical address in both pools on both GPUs. The next request must
  // reacquire and verify those addresses before skipping any transfers.
  bool contiguous_prompt_blocks(const SlotState& sl) const {
    const int blocks = hot_prompts[0].prefix.blocks;
    const int sid = sl.slot_id;
    if (!hot_prompts[0].prefix.id || blocks <= 0 || sl.peak_batch_size != 1 ||
        !sl.initialized || !sl.req || !prompt_cache_enabled(sl) ||
        !sl.generated_count || sl.radix_key_tokens != hot_prompts[0].key ||
        block_allocator.slot_blocks(sid) < blocks) return false;
    const auto* phys = block_allocator.slot_table_data(sid);
    if (!identity_mapping(phys, blocks)) return false;
    if (rt_cfg.kv_mode != KvMode::Fp8Tiered && rt_cfg.kv_mode != KvMode::Bf16Tiered) return true;

    const size_t layers = qsa_layer_indices.size() + (hot_prompts[0].mtp_length > 0 ? 1 : 0);
    std::vector<int32_t> slots_at_release(blocks);
    for (int g = 0; g < 2; ++g) {
      for (size_t q = 0; q < layers; ++q) {
        if (!host::kv_tier_get_hot_slots(kv_tier, g, q, phys, blocks, slots_at_release.data()) ||
            !identity_mapping(slots_at_release.data(), blocks)) return false;
      }
    }
    return true;
  }

  bool unpack_radix_snapshot(int32_t slot_id,
                             int32_t matched_len,
                             uint64_t snapshot_id,
                             const std::vector<uint8_t>& dn_ple,
                             const std::vector<uint8_t>& qsa_buf,
                             TensorView d_h39_out[2],
                             int32_t& out_qsa_seq_len,
                             int32_t& out_mtp_seq_len,
                             int32_t immutable_blocks = 0) {
    const size_t dn_b = gpus[0].deltanet_single_slot_bytes;
    const size_t ple_b = gpus[0].ple_conv_single_slot_bytes;
    const size_t h39_b = static_cast<size_t>(model_cfg.hc_stream_dim()) * sizeof(uint16_t);
    if (dn_ple.size() < 2ULL * (dn_b + ple_b + h39_b) ||
        qsa_buf.size() < sizeof(QsaRadixSnapHeader)) {
      return false;
    }
    QsaRadixSnapHeader hdr{};
    std::memcpy(&hdr, qsa_buf.data(), sizeof(hdr));
    const int32_t main_layers = static_cast<int32_t>(qsa_layer_indices.size());
    const bool use_mtp = slots[static_cast<size_t>(slot_id)].mtp_full_synced;
    out_mtp_seq_len = 0;
    if (hdr.magic != 0x51534133U || hdr.num_gpus != 2 || hdr.kv_mode != static_cast<uint32_t>(rt_cfg.kv_mode) ||
        hdr.profile != static_cast<uint32_t>(rt_cfg.profile) ||
        hdr.engram_mode != static_cast<uint32_t>(rt_cfg.engram_mode) ||
        hdr.num_layers != main_layers + (use_mtp ? 1 : 0) ||
        hdr.num_layers > static_cast<int32_t>(gpus[0].qsa_caches.size())) {
      return false;
    }
    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
    if (hdr.seq_len != matched_len || hdr.num_blocks != (matched_len + blk_sz - 1) / blk_sz) {
      return false;
    }
    const int32_t num_blocks = hdr.num_blocks;
    const int32_t n_qsa = hdr.num_layers;
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    if (is_tiered && num_blocks > gpus[0].qsa_gpu_slots) return false;

    const auto& c0 = gpus[0].qsa_caches[0];
    const size_t idx_k_blk = static_cast<size_t>(c0.indexer_kv_heads) * c0.indexer_head_dim;
    const size_t idx_s_blk = static_cast<size_t>(c0.indexer_kv_heads) * 2ULL;
    const size_t idx_k_slice = static_cast<size_t>(num_blocks) * idx_k_blk;
    const size_t idx_s_slice = static_cast<size_t>(num_blocks) * idx_s_blk;
    const size_t tail_b = gpus[0].qsa_tail_backups[0].tail_bf16_bytes;
    const size_t tail_p_b = gpus[0].qsa_tail_backups[0].tail_pos_bytes;
    const size_t kv_blk_b = gpus[0].qsa_block_kv_bytes;
    const size_t kv_v_blk_b = gpus[0].qsa_block_v_bytes;
    const size_t k_slice = static_cast<size_t>(num_blocks) * kv_blk_b;
    const size_t v_slice = static_cast<size_t>(num_blocks) * kv_v_blk_b;
    const size_t scale_blk_b =
        c0.k_scales.empty()
            ? 0
            : (c0.k_scales.nbytes() / static_cast<size_t>(std::max<int32_t>(1, gpus[0].qsa_gpu_slots)));
    const size_t scale_slice = static_cast<size_t>(num_blocks) * scale_blk_b;
    const size_t bt_slice = is_tiered ? (static_cast<size_t>(num_blocks) * sizeof(int32_t)) : 0ULL;
    const size_t per_layer_bytes = 2ULL * sizeof(int32_t) + idx_k_slice + idx_s_slice + tail_b +
                                   tail_p_b + k_slice + v_slice + 2ULL * scale_slice + bt_slice;
    if (qsa_buf.size() < sizeof(hdr) + 2ULL * static_cast<size_t>(n_qsa) * per_layer_bytes) {
      return false;
    }

    // Validate both replicas before allocating any slots or submitting device writes.
    out_qsa_seq_len = matched_len;
    for (int g = 0; g < 2; ++g) {
      for (int q = 0; q < n_qsa; ++q) {
        const auto* p = qsa_buf.data() + sizeof(hdr) + (g * n_qsa + q) * per_layer_bytes;
        int32_t len, tail;
        std::memcpy(&len, p, sizeof(len));
        std::memcpy(&tail, p + sizeof(len), sizeof(tail));
        if (len < 0 || len > matched_len || tail != len % blk_sz) return false;
        if (q == main_layers) {
          if (len >= matched_len || (g && len != out_mtp_seq_len)) return false;
          out_mtp_seq_len = len;
        } else if (len != matched_len) {
          return false;
        }
      }
    }

    const bool blocks_only = immutable_blocks > 0;
    if (immutable_blocks < 0 || immutable_blocks > matched_len / blk_sz ||
        (use_mtp && immutable_blocks > out_mtp_seq_len / blk_sz)) return false;
    const int32_t restore_blocks = blocks_only ? immutable_blocks : num_blocks;

    // Allocate physical blocks for slot_id and sync to GPU block tables BEFORE scattering!
    if (!ensure_and_sync_slot_blocks(slot_id, hdr.seq_len)) return false;
    const int32_t* slot_phys = block_allocator.slot_table_data(slot_id);
    const bool in_place = blocks_only && slots[static_cast<size_t>(slot_id)].reuse_prefix_blocks &&
                          identity_mapping(slot_phys, restore_blocks);

    Status st = run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      void* cs = dev.compute_stream.native_handle();
      SnapshotCopies<MemorySpace::Device> copies(dev.compute_stream);
      if (is_tiered) {
        auto drained = dev.copy_stream.synchronize();
        if (!drained) return drained;
        dev.kv_copy_ev_recorded = false;
      }
      const uint8_t* dn_src = dn_ple.data() + static_cast<size_t>(g) * (dn_b + ple_b + h39_b);
      const size_t valid = (snapshot_id && resident_snapshot_id == snapshot_id)
                               ? dev.prefix_valid : 0;
      if (!blocks_only) {
        copies.mirror(dn_src, dev.prefix_image, 0, valid);
        const uint8_t* dn_cur = dn_src;
        for (size_t i = 0; i < dev.dn_ssm_pools.size(); ++i) {
          auto ssm = dev.dn_ssm_pools[i].slice_dim0(slot_id, 1);
          auto conv = dev.dn_conv_pools[i].slice_dim0(slot_id, 1);
          const size_t sb = ssm.nbytes();
          const size_t cb = conv.nbytes();
          const size_t stride = (sb + cb + 255ULL) & ~255ULL;
          copies.copy(ssm.data, dn_cur, sb);
          copies.copy(conv.data, dn_cur + sb, cb);
          dn_cur += stride;
        }
        auto ple_s = dev.ple_slot_state(slot_id);
        copies.copy(ple_s.data, dn_src + dn_b, ple_b);
        if (!d_h39_out[g].empty()) {
          copies.copy(d_h39_out[g].data, dn_src + dn_b + ple_b, h39_b);
        }
      }

      const uint8_t* q_src = qsa_buf.data() + sizeof(hdr) +
                             static_cast<size_t>(g) * static_cast<size_t>(n_qsa) * per_layer_bytes;
      copies.mirror(q_src, dev.prefix_image, dn_b + ple_b + h39_b, valid);
      for (int32_t q = 0; q < n_qsa; ++q) {
        auto& c = dev.qsa_caches[static_cast<size_t>(q)];
        const uint8_t* p = q_src + static_cast<size_t>(q) * per_layer_bytes;
        p += 2 * sizeof(int32_t);
        if (!in_place) copies.runs(c.indexer_k_fp8.data, p, slot_phys, restore_blocks, idx_k_blk);
        p += idx_k_slice;
        if (!in_place) copies.runs(c.indexer_k_scales.data, p, slot_phys, restore_blocks, idx_s_blk);
        p += idx_s_slice;

        if (!blocks_only) {
          auto tail = dev.qsa_indexer_tails_pool[static_cast<size_t>(q)].slice_dim0(slot_id, 1);
          copies.copy(tail.data, p, tail_b);
          copies.copy(dev.qsa_indexer_tail_pos_pool[static_cast<size_t>(q)] + slot_id * 3,
                      p + tail_b, tail_p_b);
        }
        // Strides still describe the original snapshot, including the mutable tail.
        p += tail_b + tail_p_b;

        std::vector<int32_t> kv_dst_slots(static_cast<size_t>(restore_blocks), -1);
        if (is_tiered) {
          std::vector<host::KvPagedBlockRef> refs(static_cast<size_t>(restore_blocks));
          for (int32_t lb = 0; lb < restore_blocks; ++lb) {
            refs[static_cast<size_t>(lb)] = {slot_id, lb, slot_phys[lb], false};
          }
          bool dummy_ev = false;
          Status ps = host::kv_tier_prepare_write_slots_paged(
              kv_tier, g, q, refs.data(), restore_blocks,
              dev.d_layer_block_tables[static_cast<size_t>(q)], max_blocks_per_slot, c.k_pool.data,
              c.v_pool.data, c.k_scales.empty() ? nullptr : c.k_scales.data,
              c.v_scales.empty() ? nullptr : c.v_scales.data, cs, kv_dst_slots, dummy_ev);
          if (!ps) return ps;
        } else {
          for (int32_t lb = 0; lb < restore_blocks; ++lb) {
            kv_dst_slots[static_cast<size_t>(lb)] = slot_phys[lb];
          }
        }

        if (in_place && identity_mapping(kv_dst_slots.data(), restore_blocks)) continue;
        const size_t layer_end = dn_b + ple_b + h39_b + (q + 1) * per_layer_bytes;
        if (is_tiered && layer_end > valid && restore_blocks * kv_blk_b >= (256ULL << 10)) {
          if (!copies.status) return copies.status;
          const uint8_t* ks = scale_slice ? p + k_slice + v_slice : nullptr;
          const host::KvSnapshotSlice src{p, p + k_slice, ks, ks ? ks + scale_slice : nullptr,
                                          kv_blk_b, scale_blk_b};
          auto restored = host::kv_tier_restore_snapshot_paged(
              kv_tier, g, q, slot_phys, kv_dst_slots.data(), restore_blocks, src, c.k_pool.data,
              c.v_pool.data, c.k_scales.data, c.v_scales.data, cs);
          if (!restored) return restored;
          continue;
        }

        copies.runs(c.k_pool.data, p, kv_dst_slots.data(), restore_blocks, kv_blk_b);
        p += k_slice;
        copies.runs(c.v_pool.data, p, kv_dst_slots.data(), restore_blocks, kv_v_blk_b);
        p += v_slice;
        if (scale_slice > 0) {
          copies.runs(c.k_scales.data, p, kv_dst_slots.data(), restore_blocks, scale_blk_b);
          p += scale_slice;
          copies.runs(c.v_scales.data, p, kv_dst_slots.data(), restore_blocks, scale_blk_b);
          p += scale_slice;
        }
        if (is_tiered) {
          // Archive behind the upload on the same stream. A single final fence
          // covers all layers and keeps the snapshot alive until DMA completes.
          if (!copies.status) return copies.status;
          Status archived = host::kv_tier_archive_blocks_paged(
              kv_tier, g, q, slot_phys, kv_dst_slots.data(), restore_blocks, c.k_pool.data,
              c.v_pool.data, c.k_scales.empty() ? nullptr : c.k_scales.data,
              c.v_scales.empty() ? nullptr : c.v_scales.data, cs);
          if (!archived) return archived;
        }
      }
      return copies.finish();
    });
    return st.is_ok();
  }

  Status acquire_prompt_snapshot(uint64_t id, int32_t length, host::RadixSnapshot& snapshot) {
    const size_t h39_b = static_cast<size_t>(model_cfg.hc_stream_dim()) * sizeof(uint16_t);
    const size_t dn_ple_size = 2ULL * (gpus[0].deltanet_single_slot_bytes +
                                       gpus[0].ple_conv_single_slot_bytes + h39_b);
    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
    const int32_t m_blks = (length + blk_sz - 1) / blk_sz;
    const size_t est_qsa_size =
        sizeof(QsaRadixSnapHeader) +
        2ULL * gpus[0].qsa_caches.size() *
            (static_cast<size_t>(m_blks) *
                 (gpus[0].qsa_block_kv_bytes + gpus[0].qsa_block_v_bytes + 1024ULL) +
             65536ULL);
    return radix_cache.acquire_snapshot(id, dn_ple_size, est_qsa_size, snapshot);
  }

  // The scheduler is the sole owner of the LRU. Move metadata and both
  // device pointers in lockstep without copying any tensor. A concurrent
  // slot holds a private state and a shared reference to its raw logits.
  void promote_prompt(size_t i) {
    if (!i) return;
    auto move_front = [i](auto& entries) {
      std::rotate(entries.begin(), entries.begin() + i, entries.begin() + i + 1);
    };
    move_front(hot_prompts);
    for (auto& dev : gpus) move_front(dev.prompt_images);
  }

  // Reuse an existing key, otherwise fill the first free pair of buffers
  // or evict the least recently used pair. Never use an unpaired buffer.
  void reserve_prompt(const std::vector<int32_t>& key) {
    size_t chosen = 0;
    bool found_free = false;
    for (size_t i = 0; i < hot_prompts.size(); ++i) {
      if (!gpus[0].prompt_images[i] || !gpus[1].prompt_images[i]) break;
      if (hot_prompts[i].key == key) {
        chosen = i;
        break;
      }
      if (!found_free) {
        chosen = i;
        found_free = !hot_prompts[i].logits;
      }
    }
    promote_prompt(chosen);
    hot_prompts[0] = {};
  }

  // The ordinary radix entry still ends at the turn boundary. The raw
  // (pre-penalty) logits are sampled anew for every request.
  bool prompt_cache_enabled(const SlotState& sl) const {
    return rt_cfg.enable_radix_cache && sl.req->req.use_prefix_cache &&
           sl.req->req.media_inputs.empty() && sl.req->req.precomputed_patches_bf16.empty() &&
           gpus[0].prompt_images[0] && gpus[1].prompt_images[0] && sl.prompt_len > 0;
  }

  bool plan_prompt_image(SlotState& sl) const {
    if (!prompt_cache_enabled(sl)) return false;
    const auto& dev = gpus[0];
    const auto& c = dev.qsa_caches[0];
    const auto& tail = dev.qsa_tail_backups[0];
    const size_t blocks = (sl.prompt_len + model_cfg.qsa_block_size - 1) / model_cfg.qsa_block_size;
    const size_t scales = c.k_scales.empty() ? 0 : c.k_scales.nbytes() / dev.qsa_gpu_slots;
    const size_t block = static_cast<size_t>(c.indexer_kv_heads) * c.indexer_head_dim +
                         c.indexer_kv_heads * 2 + dev.qsa_block_kv_bytes + dev.qsa_block_v_bytes +
                         2 * scales;
    const size_t layers = qsa_layer_indices.size() + (sl.mtp_seq_len > 0 ? 1 : 0);
    const size_t fixed = dev.deltanet_single_slot_bytes + dev.ple_conv_single_slot_bytes +
                         model_cfg.hc_stream_dim() * 2 + layers * (tail.tail_bf16_bytes + tail.tail_pos_bytes);
    if (fixed + layers * blocks * block <= kPromptBytes) {
      sl.prompt_prefix = {};
      return true;
    }
    // Exclude the last (possibly partial) block for both main and draft KV.
    // Even a block-aligned prompt can have a draft layer one token shorter.
    auto& prefix = sl.prompt_prefix;
    if (!prefix.id || prefix.length < 2 || prefix.length >= sl.prompt_len) return false;
    prefix.blocks = (prefix.length - 1) / model_cfg.qsa_block_size;
    return prefix.blocks > 0 &&
           fixed + layers * (blocks - prefix.blocks) * block <= kPromptBytes;
  }

  bool can_use_idle_prefix(const SlotState& sl, int32_t length) const {
    return rt_cfg.kv_mode == KvMode::Fp8Tiered && sl.peak_batch_size == 1 &&
           length > gpus[0].qsa_gpu_slots * model_cfg.qsa_block_size &&
           prompt_cache_enabled(sl) && gpus[0].prefix_image && gpus[1].prefix_image &&
           all_qsa_have_cold_uva() && (!sl.mtp_full_synced || mtp_qsa_has_cold_uva()) &&
           !std::getenv("AIT_DISABLE_IDLE_PREFIX");
  }

  bool owns_idle_prefix(int32_t sid, int32_t length) const {
    const int32_t bs = model_cfg.qsa_block_size;
    const int32_t blocks = (length + bs - 1) / bs;
    return block_allocator.allocated_total() == block_allocator.slot_blocks(sid) &&
           block_allocator.slot_blocks(sid) >= blocks &&
           identity_mapping(block_allocator.slot_table_data(sid), blocks);
  }

  enum class PromptImage { Resident, IdleTile, IdleFinal };

  Status transfer_prompt(int32_t sid, int32_t length, int32_t mtp_length, bool restore,
                         int32_t skip_blocks, PromptImage kind = PromptImage::Resident) {
    const int32_t bs = model_cfg.qsa_block_size;
    const bool tiered = rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered;
    if (block_allocator.slot_blocks(sid) < (length + bs - 1) / bs)
      return Status::error("Incomplete prompt block table");
    const int32_t* phys = block_allocator.slot_table_data(sid) + skip_blocks;
    // A long request has already exceeded the mirrored radix snapshot. Its
    // authoritative copy stays in RAM. Reuse the 64 MiB GPU mirror for the
    // last natural tile and the exact prompt without growing either KV pool.
    const bool idle = kind != PromptImage::Resident;
    const size_t capacity = idle ? kPrefixBytes / 2 : kPromptBytes;
    if (idle && !restore) resident_snapshot_id = 0;
    return run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      if (idle && !restore) dev.prefix_valid = 0;
      auto* buffer = static_cast<uint8_t*>(idle ? dev.prefix_image : dev.prompt_images[0]);
      if (!buffer) return Status::error("Missing prompt buffer");
      if (kind == PromptImage::IdleFinal) buffer += capacity;
      auto& stream = dev.compute_stream;
      void* cs = stream.native_handle();
      if (tiered) {
        auto st = dev.copy_stream.synchronize();
        if (!st) return st;
        dev.kv_copy_ev_recorded = false;
      }
      // The guard drains queued work even on a partial KV restore.
      SnapshotCopies<MemorySpace::Device> guard(stream);
      size_t cursor = 0;
      auto transfer = [&](void* ptr, size_t size) {
        if (!guard.status || size == 0) return;
        if (!ptr || size > capacity - cursor) {
          guard.status = Status::error("Invalid resident prompt range");
          return;
        }
        void* image = buffer + cursor;
        guard.status = cuda_memcpy_async(restore ? ptr : image, restore ? image : ptr, size,
                                          MemorySpace::Device, MemorySpace::Device, cs);
        cursor += size;
      };
      auto tensor = [&](TensorView view) { transfer(view.data, view.nbytes()); };
      for (size_t i = 0; i < dev.dn_ssm_pools.size(); ++i) {
        tensor(dev.dn_ssm_pools[i].slice_dim0(sid, 1));
        tensor(dev.dn_conv_pools[i].slice_dim0(sid, 1));
      }
      tensor(dev.ple_slot_state(sid));
      tensor(dev.dec.d_h39_for_slot(sid));
      const auto& tail = dev.qsa_tail_backups[0];
      for (size_t q = 0; q < dev.qsa_caches.size(); ++q) {
        const int32_t tokens = q < qsa_layer_indices.size() ? length : mtp_length;
        if (tokens == 0) continue;
        const int32_t n = (tokens + bs - 1) / bs - skip_blocks;
        if (n <= 0) return Status::error("Invalid resident KV suffix");
        auto& c = dev.qsa_caches[q];
        auto runs = [&](void* base, const int32_t* slots, size_t bytes) {
          for (int i = 0; i < n && guard.status;) {
            if (slots[i] < 0) {
              guard.status = Status::error("Prompt no longer resident");
              return;
            }
            int count = 1;
            while (i + count < n && slots[i + count] == slots[i] + count) ++count;
            transfer(static_cast<uint8_t*>(base) + size_t(slots[i]) * bytes, count * bytes);
            i += count;
          }
        };
        runs(c.indexer_k_fp8.data, phys, size_t(c.indexer_kv_heads) * c.indexer_head_dim);
        runs(c.indexer_k_scales.data, phys, size_t(c.indexer_kv_heads) * 2);
        transfer(dev.qsa_indexer_tails_pool[q].slice_dim0(sid, 1).data, tail.tail_bf16_bytes);
        transfer(dev.qsa_indexer_tail_pos_pool[q] + sid * 3, tail.tail_pos_bytes);
        if (!guard.status) return guard.status;
        std::vector<int32_t> hot;
        if (tiered) {
          hot.resize(n);
          if (restore) {
            std::vector<host::KvPagedBlockRef> refs(n);
            for (int i = 0; i < n; ++i) refs[i] = {sid, i + skip_blocks, phys[i], false};
            bool evicted = false;
            auto st = host::kv_tier_prepare_write_slots_paged(
                kv_tier, g, q, refs.data(), n, dev.d_layer_block_tables[q], max_blocks_per_slot,
                c.k_pool.data, c.v_pool.data, c.k_scales.data, c.v_scales.data, cs, hot, evicted);
            if (!st) return st;
          } else {
            auto st = host::kv_tier_get_hot_slots(kv_tier, g, q, phys, n, hot.data());
            if (!st) return st;
          }
        }
        const int32_t* slots_kv = tiered ? hot.data() : phys;
        runs(c.k_pool.data, slots_kv, dev.qsa_block_kv_bytes);
        runs(c.v_pool.data, slots_kv, dev.qsa_block_v_bytes);
        if (!c.k_scales.empty()) {
          const size_t scales = c.k_scales.nbytes() / dev.qsa_gpu_slots;
          runs(c.k_scales.data, slots_kv, scales);
          runs(c.v_scales.data, slots_kv, scales);
        }
        if (!guard.status) return guard.status;
        if (tiered && restore) {
          auto st = host::kv_tier_archive_blocks_paged(
              kv_tier, g, q, phys, hot.data(), n, c.k_pool.data, c.v_pool.data,
              c.k_scales.data, c.v_scales.data, cs);
          if (!st) return st;
        }
      }
      return guard.finish();
    });
  }

  Status transfer_idle_prompt(const SlotState& sl, int32_t length, bool restore, PromptImage kind) {
    const bool final = kind == PromptImage::IdleFinal;
    const int32_t draft = sl.mtp_full_synced ? length - int(final) : 0;
    if ((!restore && sl.mtp_seq_len != draft) || !owns_idle_prefix(sl.slot_id, length))
      return Status::error("Cannot reuse tiered prompt mapping");
    const int32_t skip = host::IdlePrompt::immutable_blocks(length, draft, model_cfg.qsa_block_size);
    // The GPU indexer and archived FP8 KV/scales share physical block IDs.
    // Cold blocks still use table -1. Only the saved suffix needs new
    // hot slots, including the block a previous decode could modify.
    return transfer_prompt(sl.slot_id, length, draft, restore, skip, kind);
  }

  // The final main hidden state pairs with the next input token in the
  // shifted draft layer. This step is shared by radix and idle restores.
  Status advance_draft_boundary(SlotState& sl, int32_t length) {
    const int32_t sid = sl.slot_id;
    const size_t pos = static_cast<size_t>(length - 1);
    const size_t stride = static_cast<size_t>(sl.prompt_len);
    const int32_t pos3[3] = {sl.prompt_pos_3xT[pos], sl.prompt_pos_3xT[pos + stride],
                             sl.prompt_pos_3xT[pos + 2 * stride]};
    TensorView h39[2] = {gpus[0].dec.d_h39_for_slot(sid), gpus[1].dec.d_h39_for_slot(sid)};
    auto st = prefill_mtp_layer_chunk(
        sid, sl.context.data() + length, sl.mtp_seq_len, 1, pos3, h39,
        sl.h_vis_embeddings.empty() ? nullptr : &sl.h_vis_embeddings,
        sl.h_vis_embeddings.empty() ? nullptr : &sl.mtp_vis_cursor);
    if (st) ++sl.mtp_seq_len;
    return st;
  }

  bool repair_idle_prefix(const SlotState& sl, const host::IdlePrompt& previous, int32_t skip) {
    if (!previous.overwritten) return true;
    if (previous.overwritten > skip || !previous.can_repair(0, model_cfg.qsa_block_size) ||
        previous.snapshot_length >= sl.prompt_len) return false;
    // Reacquire by both key and ID. Eviction, replacement or NVMe demotion
    // must leave this candidate unused. The normal radix path can still run.
    const int32_t n = previous.snapshot_length;
    const auto match = radix_cache.lookup(sl.radix_key_tokens.data(), n + 1);
    host::RadixSnapshot snapshot;
    if (match.snapshot_id != previous.snapshot_id || match.matched_tokens != n + 1 ||
        match.from_nvme || !acquire_prompt_snapshot(previous.snapshot_id, n, snapshot) ||
        !snapshot.deltanet || !snapshot.qsa_kv) return false;
    int32_t qsa_len = 0, mtp_len = 0;
    TensorView unused[2]{};
    return unpack_radix_snapshot(sl.slot_id, n, previous.snapshot_id, *snapshot.deltanet,
                                 *snapshot.qsa_kv, unused, qsa_len, mtp_len, previous.overwritten);
  }

  Status restore_prompt(const SlotState& sl, const host::RadixSnapshot& snapshot) {
    const auto& prefix = hot_prompts[0].prefix;
    if (!ensure_and_sync_slot_blocks(sl.slot_id, sl.prompt_len))
      return Status::error("No free KV blocks for resident prompt");
    if (prefix.id) {
      int32_t qsa_len = 0, mtp_len = 0;
      TensorView unused[2]{};
      if (!snapshot.deltanet || !snapshot.qsa_kv ||
          !unpack_radix_snapshot(sl.slot_id, prefix.length, prefix.id, *snapshot.deltanet,
                                 *snapshot.qsa_kv, unused, qsa_len, mtp_len, prefix.blocks))
        return Status::error("Cannot restore immutable prompt blocks");
    }
    return transfer_prompt(sl.slot_id, sl.prompt_len, sl.mtp_seq_len, true, prefix.blocks);
  }

  void reset_all_sequence_states() {
    last_idle_prompt = {};
    idle_hot_phys.clear();
    block_allocator.reset_all();
    kv_tier.reset_sequence(0);
    for (int32_t s = 0; s < max_slots; ++s) {
      reset_slot_device_states(s);
    }
  }

  void print_timing_report() const {
    if (!profile_timing) return;
    const auto& r = req_timing;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    auto dump_bucket = [&](const char* label, const StageTimingAccum& a) {
      if (a.calls == 0) return;
      const double n = static_cast<double>(a.calls);
      const double sum_gpu = a.h2d_ms + a.ple_gpu_ms + a.hc4_ms + a.deltanet_ms +
                             a.qsa_indexer_ms + a.moe_ms + a.allreduce_ms + a.lm_head_ms;
      const double host_oh = std::max(0.0, a.wall_ms - a.gpu_total_ms);
      oss << "[AIT-TIMING] " << label << " (calls=" << a.calls << ", tokens=" << a.tokens
          << "):\n"
          << "  wall/call=" << (a.wall_ms / n) << " ms | gpu_total/call="
          << (a.gpu_total_ms / n) << " ms | host_dispatch/call="
          << (a.host_dispatch_ms / n) << " ms | host_overhead/call=" << (host_oh / n)
          << " ms\n"
          << "  GPU breakdown/call (ms): "
          << "H2D=" << (a.h2d_ms / n)
          << " | PLE=" << (a.ple_gpu_ms / n)
          << " (engram_wait=" << (a.engram_host_wait_ms / n) << ")"
          << " | HC4=" << (a.hc4_ms / n)
          << " | DeltaNet=" << (a.deltanet_ms / n)
          << " | QSA+Idx=" << (a.qsa_indexer_ms / n)
          << " | MoE=" << (a.moe_ms / n)
          << " | AllReduce=" << (a.allreduce_ms / n)
          << " | lm_head=" << (a.lm_head_ms / n)
          << " | sum=" << (sum_gpu / n) << "\n";
    };
    const bool cg_active = any_cuda_graph_captured();
    oss << "[AIT-TIMING] ===== Profile=" << profile_name(rt_cfg.profile)
        << " KV=" << kv_mode_name(rt_cfg.kv_mode)
        << " MTP_K=" << mtp.active_steps()
        << " MAX_BATCH=" << max_slots
        << " CUDA_GRAPH=" << (cg_active ? "ON" : "OFF")
        << " gen_toks=" << r.generated_tokens << " =====\n";
    dump_bucket("PREFILL", r.prefill);
    dump_bucket("DECODE_FWD", r.decode);
    if (r.generated_tokens > 1 && r.decode_total_wall_ms > 1e-3) {
      const double gen = static_cast<double>(r.generated_tokens - 1);
      const double mtp_tot = r.mtp_save_ms + r.mtp_draft_ms + r.mtp_verify_sample_ms +
                             r.mtp_rollback_replay_ms + r.mtp_cache_sync_ms;
      const double outer_oh =
          std::max(0.0, r.decode_total_wall_ms - r.decode.wall_ms - mtp_tot - r.sampling_ms);
      const double decode_tps = (gen * 1000.0) / r.decode_total_wall_ms;
      oss << "[AIT-TIMING] DECODE_LOOP total=" << r.decode_total_wall_ms
          << " ms (" << (r.decode_total_wall_ms / gen) << " ms/tok, "
          << decode_tps << " tok/s)\n"
          << "  MTP/gen_tok (ms): save=" << (r.mtp_save_ms / gen)
          << " | draft=" << (r.mtp_draft_ms / gen)
          << " | verify_samp=" << (r.mtp_verify_sample_ms / gen)
          << " | rollback_replay=" << (r.mtp_rollback_replay_ms / gen)
          << " (count=" << r.mtp_rollbacks << ")"
          << " | mtp_sync=" << (r.mtp_cache_sync_ms / gen)
          << " | k0_sample=" << (r.sampling_ms / gen)
          << " | outer_host=" << (outer_oh / gen) << "\n";
    }
    ait::log_stderr_atomic(oss.str());
  }

  // =========================================================================
  // Continuous Batching Scheduler Helpers (B = 1..4)
  // =========================================================================

  bool is_stop_token(const SlotState& sl, int32_t tid) const {
    // Stop ONLY on <|im_end|> (248046) and caller-provided stop_token_ids!
    // Never stop chat generation on <|endoftext|> (248044) because Qwen4 occasionally emits
    // 248044 as a document separator inside long <think> reasoning (Strata #9245).
    if (tid == 248046) return true;
    for (int32_t e : model_cfg.eos_token_ids) {
      if (e != 248044 && tid == e) return true;
    }
    if (sl.req) {
      for (int32_t s : sl.req->req.stop_token_ids) {
        if (tid == s) return true;
      }
    }
    return false;
  }

  static constexpr int32_t kQwen4ThinkOpenId = 248068;
  static constexpr int32_t kQwen4ThinkCloseId = 248069;

  uint32_t effective_mtp_steps(const SlotState& sl) const {
    const uint32_t server_k = mtp.active_steps();
    if (!sl.req || sl.req->req.mtp_steps_override < 0) return server_k;
    return std::min<uint32_t>(static_cast<uint32_t>(sl.req->req.mtp_steps_override), server_k);
  }

  void apply_thinking_budget_override(SlotState& sl, int32_t& tok) const {
    const int32_t budget = sl.req ? sl.req->req.thinking_budget_tokens : 0;
    if (budget <= 0) return;
    if (sl.in_thinking) {
      if (tok == kQwen4ThinkCloseId) {
        sl.in_thinking = false;
        return;
      }
      if (is_stop_token(sl, tok)) return;
      if (sl.thinking_tokens_generated >= budget) {
        // Hard thinking budget reached -> force closing </think> so model transitions to answer!
        tok = kQwen4ThinkCloseId;
        sl.in_thinking = false;
        return;
      }
      sl.thinking_tokens_generated += 1;
    } else if (tok == kQwen4ThinkOpenId) {
      sl.in_thinking = true;
    }
  }

  static bool has_active_penalties(const kernels::ops::SamplingParams& sp) {
    return sp.repetition_penalty != 1.0f || sp.frequency_penalty != 0.0f ||
           sp.presence_penalty != 0.0f;
  }

  static bool can_reduce_greedy_shards(const kernels::ops::SamplingParams& sp) {
    return (sp.temperature <= 1e-6f || sp.top_k == 1) && !has_active_penalties(sp);
  }

  void stage_slot_penalties_host(const SlotState& sl,
                                 int32_t& out_gen_count,
                                 int32_t& out_prompt_only_count,
                                 const std::unordered_set<int32_t>* exclude_ids = nullptr) {
    out_gen_count = 0;
    out_prompt_only_count = 0;
    if (!sl.req) return;
    const auto& sp = sl.req->req.sampling;
    if (!has_active_penalties(sp)) return;
    if (!h_pen_ids_stage.host_ptr || !h_pen_cnts_stage.host_ptr) return;

    auto* h_ids = static_cast<int32_t*>(h_pen_ids_stage.host_ptr);
    auto* h_cnts = static_cast<int32_t*>(h_pen_cnts_stage.host_ptr);
    int32_t n = 0;

    // 1. All generated tokens (receive rep_pen + freq_pen + pres_pen in ONE pass)
    for (const auto& [tid, cnt] : sl.generated_tok_counts) {
      if (cnt <= 0) continue;
      if (exclude_ids && exclude_ids->find(tid) != exclude_ids->end()) continue;
      if (n >= kMaxPenaltyTokens) break;
      h_ids[n] = tid;
      h_cnts[n] = cnt;
      ++n;
    }
    out_gen_count = n;

    // 2. Prompt-only tokens disjoint from generated_tok_counts (receive ONLY repetition_penalty,
    //    retained across EVERY generated token rather than dropped after token #0!)
    if (sp.repetition_penalty != 1.0f) {
      for (int32_t tid : sl.prompt_unique_tokens) {
        if (n >= kMaxPenaltyTokens) break;
        if (exclude_ids && exclude_ids->find(tid) != exclude_ids->end()) continue;
        if (sl.generated_tok_counts.find(tid) != sl.generated_tok_counts.end()) continue;
        h_ids[n] = tid;
        h_cnts[n] = 1;
        ++n;
      }
      out_prompt_only_count = n - out_gen_count;
    }
  }

  Status apply_slot_penalties(SlotState& sl, TensorView logits_view, void* cs,
                              bool for_draft = false) {
    if (!sl.req) return Status::ok();
    const auto& sp = sl.req->req.sampling;
    if (!has_active_penalties(sp)) return Status::ok();
    auto& dev0 = gpus[0];
    if (!dev0.dec.allocated) return Status::ok();

    int32_t gen_n = 0;
    int32_t po_n = 0;
    stage_slot_penalties_host(sl, gen_n, po_n, nullptr);
    const int32_t total = gen_n + po_n;
    if (total <= 0) return Status::ok();

    Status st = cuda_memcpy_async(dev0.dec.d_pen_ids.data, h_pen_ids_stage.host_ptr,
                                  static_cast<size_t>(total) * sizeof(int32_t),
                                  MemorySpace::Device, MemorySpace::PinnedHost, cs);
    if (!st) return st;
    st = cuda_memcpy_async(dev0.dec.d_pen_cnts.data, h_pen_cnts_stage.host_ptr,
                           static_cast<size_t>(total) * sizeof(int32_t), MemorySpace::Device,
                           MemorySpace::PinnedHost, cs);
    if (!st) return st;

    const auto* d_ids = dev0.dec.d_pen_ids.as<int32_t>();
    const auto* d_cnts = dev0.dec.d_pen_cnts.as<int32_t>();
    const int32_t* d_map = for_draft ? dev0.d_draft_inv_perm : dev0.d_full_inv_perm;
    const int32_t map_sz = d_map ? model_cfg.vocab_size : 0;
    if (gen_n > 0) {
      st = kernels::ops::apply_sampling_penalties(
          logits_view, d_ids, d_cnts, gen_n,
          sp.repetition_penalty, sp.frequency_penalty, sp.presence_penalty, cs, d_map, map_sz);
      if (!st) return st;
    }
    if (po_n > 0) {
      st = kernels::ops::apply_sampling_penalties(
          logits_view, d_ids + gen_n, d_cnts + gen_n, po_n,
          sp.repetition_penalty, 0.0f, 0.0f, cs, d_map, map_sz);
      if (!st) return st;
    }
    return Status::ok();
  }

  // Exact per-row incremental penalties for MTP verify rows 0..K:
  // Row r receives exact counts from (prompt + base generated_tok_counts + draft_toks[0..r-1]),
  // matching K=0 bit-for-bit with ZERO host-device races and ZERO GPU syncs!
  Status apply_slot_penalties_verify(SlotState& sl,
                                     TensorView verify_logits_0,
                                     const std::vector<int32_t>& draft_toks,
                                     void* cs) {
    if (!sl.req) return Status::ok();
    const auto& sp = sl.req->req.sampling;
    if (!has_active_penalties(sp)) return Status::ok();
    if (draft_toks.empty()) return apply_slot_penalties(sl, verify_logits_0, cs);
    auto& dev0 = gpus[0];
    if (!dev0.dec.allocated || !h_pen_ids_stage.host_ptr || !h_pen_cnts_stage.host_ptr) {
      return Status::ok();
    }

    // Collect unique draft tokens (<= K <= 4) so they are excluded from the shared multi-row pass
    // and applied ONCE per row with exact cumulative counts (zero double-rounding!).
    std::vector<int32_t> uniq_drafts;
    uniq_drafts.reserve(draft_toks.size());
    std::unordered_set<int32_t> excl;
    for (int32_t dt : draft_toks) {
      if (excl.insert(dt).second) uniq_drafts.push_back(dt);
    }

    int32_t gen_n = 0;
    int32_t po_n = 0;
    stage_slot_penalties_host(sl, gen_n, po_n, &excl);
    const int32_t base_total = gen_n + po_n;
    auto* d_ids = dev0.dec.d_pen_ids.as<int32_t>();
    auto* d_cnts = dev0.dec.d_pen_cnts.as<int32_t>();

    const int32_t* d_map = dev0.d_full_inv_perm;
    const int32_t map_sz = d_map ? model_cfg.vocab_size : 0;
    if (base_total > 0) {
      Status st = cuda_memcpy_async(d_ids, h_pen_ids_stage.host_ptr,
                                    static_cast<size_t>(base_total) * sizeof(int32_t),
                                    MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!st) return st;
      st = cuda_memcpy_async(d_cnts, h_pen_cnts_stage.host_ptr,
                             static_cast<size_t>(base_total) * sizeof(int32_t),
                             MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!st) return st;
      if (gen_n > 0) {
        st = kernels::ops::apply_sampling_penalties(
            verify_logits_0, d_ids, d_cnts, gen_n,
            sp.repetition_penalty, sp.frequency_penalty, sp.presence_penalty, cs, d_map, map_sz);
        if (!st) return st;
      }
      if (po_n > 0) {
        st = kernels::ops::apply_sampling_penalties(
            verify_logits_0, d_ids + gen_n, d_cnts + gen_n, po_n,
            sp.repetition_penalty, 0.0f, 0.0f, cs, d_map, map_sz);
        if (!st) return st;
      }
    }

    // Disjoint per-row slices in [kMaxPenaltyTokens .. kMaxPenaltyTokens + kPenaltyExtraSlots)
    auto* h_ids = static_cast<int32_t*>(h_pen_ids_stage.host_ptr);
    auto* h_cnts = static_cast<int32_t*>(h_pen_cnts_stage.host_ptr);
    int32_t extra_off = kMaxPenaltyTokens;
    const int32_t n_rows = static_cast<int32_t>(draft_toks.size()) + 1;
    std::vector<int32_t> row_gen_ids, row_gen_cnts, row_po_ids;
    row_gen_ids.reserve(uniq_drafts.size());
    row_gen_cnts.reserve(uniq_drafts.size());
    row_po_ids.reserve(uniq_drafts.size());

    for (int32_t r = 0; r < n_rows; ++r) {
      row_gen_ids.clear();
      row_gen_cnts.clear();
      row_po_ids.clear();
      for (int32_t tid : uniq_drafts) {
        int32_t cnt = 0;
        auto git = sl.generated_tok_counts.find(tid);
        if (git != sl.generated_tok_counts.end()) cnt += git->second;
        for (int32_t j = 0; j < r; ++j) {
          if (draft_toks[static_cast<size_t>(j)] == tid) ++cnt;
        }
        if (cnt > 0) {
          row_gen_ids.push_back(tid);
          row_gen_cnts.push_back(cnt);
        } else if (sp.repetition_penalty != 1.0f &&
                   sl.prompt_unique_set.find(tid) != sl.prompt_unique_set.end()) {
          row_po_ids.push_back(tid);
        }
      }
      const int32_t r_gen_n = static_cast<int32_t>(row_gen_ids.size());
      const int32_t r_po_n = static_cast<int32_t>(row_po_ids.size());
      const int32_t rn = r_gen_n + r_po_n;
      if (rn <= 0 || extra_off + rn > kMaxPenaltyTokens + kPenaltyExtraSlots) continue;

      for (int32_t i = 0; i < r_gen_n; ++i) {
        h_ids[extra_off + i] = row_gen_ids[static_cast<size_t>(i)];
        h_cnts[extra_off + i] = row_gen_cnts[static_cast<size_t>(i)];
      }
      for (int32_t i = 0; i < r_po_n; ++i) {
        h_ids[extra_off + r_gen_n + i] = row_po_ids[static_cast<size_t>(i)];
        h_cnts[extra_off + r_gen_n + i] = 1;
      }

      Status st = cuda_memcpy_async(d_ids + extra_off, h_ids + extra_off,
                                    static_cast<size_t>(rn) * sizeof(int32_t),
                                    MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!st) return st;
      st = cuda_memcpy_async(d_cnts + extra_off, h_cnts + extra_off,
                             static_cast<size_t>(rn) * sizeof(int32_t),
                             MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!st) return st;

      TensorView row_logits = verify_logits_0.slice_dim0(r, 1);
      if (r_gen_n > 0) {
        st = kernels::ops::apply_sampling_penalties(
            row_logits, d_ids + extra_off, d_cnts + extra_off, r_gen_n,
            sp.repetition_penalty, sp.frequency_penalty, sp.presence_penalty, cs, d_map, map_sz);
        if (!st) return st;
      }
      if (r_po_n > 0) {
        st = kernels::ops::apply_sampling_penalties(
            row_logits, d_ids + extra_off + r_gen_n, d_cnts + extra_off + r_gen_n, r_po_n,
            sp.repetition_penalty, 0.0f, 0.0f, cs, d_map, map_sz);
        if (!st) return st;
      }
      extra_off += rn;
    }
    return Status::ok();
  }

  void update_slot_snapshot(const SlotState& sl) {
    const int32_t sid = sl.slot_id;
    if (sid < 0 || sid >= kMaxSlots) return;
    std::lock_guard<std::mutex> lock(sched_mu);
    auto& snap = slot_snapshots[static_cast<size_t>(sid)];
    if (sl.phase == SlotState::Phase::Free || !sl.req) {
      snap = ActiveSlotInfo{};
      snap.slot_id = sid;
      snap.phase = "free";
      active_slot_reqs[static_cast<size_t>(sid)].reset();
      return;
    }
    snap.slot_id = sid;
    snap.request_id = sl.req->req.request_id;
    snap.phase = (sl.phase == SlotState::Phase::Prefilling) ? "prefilling" : "decoding";
    snap.prompt_tokens = static_cast<uint32_t>(std::max<int32_t>(0, sl.prompt_len));
    snap.prefill_pos = static_cast<uint32_t>(std::max<int32_t>(0, sl.prefill_pos));
    snap.generated_tokens = sl.generated_count;
    snap.max_new_tokens = sl.req->req.max_new_tokens;
    snap.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                  sl.req->enqueue_time)
            .count();
    snap.stream = sl.req->req.stream;
    active_slot_reqs[static_cast<size_t>(sid)] = sl.req;
  }

  uint32_t count_active_slots_unlocked() const {
    uint32_t n = 0;
    for (int32_t s = 0; s < max_slots; ++s) {
      if (slots[static_cast<size_t>(s)].phase != SlotState::Phase::Free) ++n;
    }
    return n;
  }

  uint32_t sum_active_context_tokens() const {
    uint32_t total = 0;
    for (int32_t s = 0; s < max_slots; ++s) {
      const auto& sl = slots[static_cast<size_t>(s)];
      if (sl.phase != SlotState::Phase::Free) {
        total += static_cast<uint32_t>(sl.context.size());
      }
    }
    return total;
  }

  void complete_and_free_slot(SlotState& sl, Status st) {
    const int32_t sid = sl.slot_id;
    auto req_ptr = sl.req;
    const bool was_cancelled = (req_ptr && req_ptr->is_cancelled());
    if (verbose_log || !st.is_ok() || was_cancelled) {
      const double dec_sec =
          (sl.generated_count > 1)
              ? std::chrono::duration<double>(std::chrono::steady_clock::now() - sl.first_tok_time)
                    .count()
              : 0.0;
      const double dec_tps =
          (sl.generated_count > 1 && dec_sec > 1e-6)
              ? (static_cast<double>(sl.generated_count - 1) / dec_sec)
              : 0.0;
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(2)
          << "id=" << (req_ptr ? req_ptr->req.request_id : "?")
          << " profile=" << profile_name(rt_cfg.profile)
          << " kv=" << kv_mode_name(rt_cfg.kv_mode)
          << " slot=" << sid
          << " B_peak=" << sl.peak_batch_size
          << " prompt=" << sl.prompt_len
          << " cached=" << sl.prefix_hit_tokens
          << " gen=" << sl.generated_count
          << " finish=" << (sl.final_finish_reason.empty() ? (was_cancelled ? "cancelled" : "none")
                                                           : sl.final_finish_reason)
          << " cancel=" << (was_cancelled ? 1 : 0)
          << " vit_ms=" << sl.vit_encode_ms
          << " ttft_ms=" << sl.ttft_ms
          << " prefill_tps=" << sl.prefill_tps
          << " decode_tps=" << dec_tps
          << " mtp_acc=" << sl.acceptance_rate()
          << " suf_steps=" << sl.suffix_steps
          << " suf_t1=" << sl.suffix_tier1_steps
          << " suf_t2=" << sl.suffix_tier2_steps
          << " suf_prop=" << sl.suffix_proposed
          << " suf_acc=" << sl.suffix_accepted
          << " suf_burst=" << sl.suffix_burst_steps
          << " suf_bprop=" << sl.suffix_burst_proposed
          << " suf_bacc=" << sl.suffix_burst_accepted
          << " suf_maxk=" << sl.suffix_max_k_used
          << " suf_us="
          << (sl.decode_steps ? (sl.suffix_lookup_us_sum / static_cast<double>(sl.decode_steps))
                              : 0.0)
          << " qsa_hot=" << kv_tier.stats().hot_hit_rate;
      if (!st.is_ok()) oss << " err=\"" << st.message << "\"";
      log_diag(st.is_ok() ? "ait-slot" : "ait-err", oss.str(), !st.is_ok());
    }
    const bool success = st.is_ok() && !was_cancelled;
    if (success && suffix_spec_runtime.load(std::memory_order_acquire) && sl.req &&
        sl.req->req.use_prefix_cache && sl.generated_count >= 4 &&
        sl.context.size() >= static_cast<size_t>(sl.prompt_len) + sl.generated_count) {
      suffix_drafter.ingest_completed_sequence(
          sl.context.data() + static_cast<size_t>(sl.prompt_len), sl.generated_count);
    }
    const bool in_place = success && contiguous_prompt_blocks(sl);
    const bool keep_idle = success && sl.initialized && sl.generated_count && sl.idle_prompt.logits &&
                           sl.peak_batch_size == 1 && owns_idle_prefix(sid, sl.prompt_len);
    const bool drained = release_slot_resources(sid, keep_idle);
    hot_prompts[0].in_place = drained && in_place;
    last_idle_prompt = {};
    if (drained && keep_idle) {
      last_idle_prompt = std::move(sl.idle_prompt);
      last_idle_prompt.key = std::move(sl.radix_key_tokens);
    } else if (drained && success && sl.initialized && sl.generated_count && sl.peak_batch_size == 1 &&
               sl.parked_prompt.logits && block_allocator.allocated_total() == 0) {
      last_idle_prompt = std::move(sl.parked_prompt);
    }
    sl.clear_for_free();
    update_slot_snapshot(sl);
    if (req_ptr) {
      req_ptr->finish(std::move(st));
    }
    const uint32_t act = count_active_slots_unlocked();
    active_requests.store(act);
    active_batch_size.store(act);
    {
      std::lock_guard<std::mutex> slock(stats_mu);
      inf_stats.active_context_len = sum_active_context_tokens();
    }
    cancel_drain_cv.notify_all();
    publish_telemetry();
    if (act == 0 && profile_timing) {
      print_timing_report();
    }
  }

  void emit_slot_token(SlotState& sl,
                       int32_t tid,
                       bool finished,
                       const std::string& reason,
                       double agg_decode_tps,
                       double per_slot_tps,
                       double raw_tps) {
    const double dec_sec = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - sl.first_tok_time)
                               .count();
    const double own_decode_tps =
        (sl.generated_count > 1 && dec_sec > 1e-6)
            ? (static_cast<double>(sl.generated_count - 1) / dec_sec)
            : per_slot_tps;
    const double own_raw_tps =
        (sl.decode_steps > 0 && dec_sec > 1e-6)
            ? (static_cast<double>(sl.decode_steps) / dec_sec)
            : own_decode_tps;

    StreamedToken st_tok;
    st_tok.token_id = tid;
    st_tok.is_finished = finished;
    st_tok.finish_reason = reason;
    if (finished && !reason.empty()) sl.final_finish_reason = reason;
    st_tok.ttft_ms = sl.ttft_ms;
    st_tok.prefill_tps = sl.prefill_tps;
    st_tok.decode_tps = own_decode_tps;
    st_tok.raw_tps_no_mtp = own_raw_tps;
    st_tok.mtp_accept_rate = sl.acceptance_rate();
    st_tok.prefix_cache_hit_tokens = static_cast<uint32_t>(sl.prefix_hit_tokens);
    st_tok.qsa_hot_hit_rate = kv_tier.stats().hot_hit_rate;
    st_tok.vit_encode_ms = sl.vit_encode_ms;

    {
      std::lock_guard<std::mutex> slock(stats_mu);
      if (agg_decode_tps > 0.0) {
        inf_stats.decode_tps = agg_decode_tps;
        inf_stats.aggregate_decode_tps = agg_decode_tps;
        inf_stats.per_slot_decode_tps = per_slot_tps;
        inf_stats.raw_tps_no_mtp = raw_tps;
      }
      inf_stats.prefill_tps = sl.prefill_tps;
      inf_stats.last_ttft_ms = sl.ttft_ms;
      inf_stats.active_context_len = sum_active_context_tokens();
      if (tid >= 0) inf_stats.total_tokens_generated += 1;
    }

    if (sl.req) {
      sl.req->push_token(st_tok);
    }
  }

  Status initialize_admitted_slot(SlotState& sl, uint32_t current_active_count) {
    // Consume before any early return, including disabled cache and vision.
    const bool previous_in_place = hot_prompts[0].in_place;
    hot_prompts[0].in_place = false;
    auto previous_idle = std::move(last_idle_prompt);
    last_idle_prompt = {};
    const auto& greq = sl.req->req;
    const int32_t sid = sl.slot_id;

    // 1. Prepare multimodal metadata & deterministic content hashes BEFORE Radix lookup so:
    //    - Multimodal prompts build collision-free negative content-hash keys for Radix Prefix Cache!
    //    - Images completely covered by a Radix prefix hit skip GPU ViT completely (0.0 ms, 0 RAM)!
    //    - Uncovered historical screenshots still hit the Host Vision Embedding LRU Cache in 0.0 ms!
    std::vector<int32_t> img_grids;
    std::vector<int32_t> vid_grids;
    host::PreparedVisionBatch vbatch;
    const bool has_vision =
        (!greq.precomputed_patches_bf16.empty() || !greq.media_inputs.empty()) &&
        rt_cfg.enable_vision;
    const auto& vcfg = model_cfg.vision;
    const int32_t patch_dim =
        vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size;
    const int32_t merge_area = std::max<int32_t>(1, vcfg.spatial_merge_size * vcfg.spatial_merge_size);
    const int32_t out_h = vcfg.out_hidden_size;

    size_t num_vis_items = 0;
    std::vector<VisionCacheKey> item_keys;
    std::vector<uint64_t> item_hash64;
    std::vector<int32_t> item_patch_start;
    std::vector<int32_t> item_patch_count;
    std::vector<int32_t> item_vis_start;
    std::vector<int32_t> item_vis_count;

    if (has_vision) {
      if (sl.req && sl.req->is_cancelled()) return Status::ok();
      Status st = Status::ok();
      if (!greq.precomputed_patches_bf16.empty()) {
        const int64_t num_patches =
            static_cast<int64_t>(greq.precomputed_patches_bf16.size()) /
            std::max<int32_t>(1, patch_dim);
        vbatch.patches_bf16 = TensorView::make_contiguous(
            const_cast<uint16_t*>(greq.precomputed_patches_bf16.data()), {num_patches, patch_dim},
            DType::BF16, MemorySpace::Host, -1);
        vbatch.grid_thw = greq.precomputed_grid_thw;
        vbatch.cu_seqlens = greq.precomputed_cu_seqlens;
        vbatch.max_seqlen = greq.precomputed_max_seqlen;
        vbatch.total_llm_visual_tokens = greq.precomputed_total_vis_tokens;
        vbatch.decode_preproc_ms = greq.precomputed_preproc_ms;
      } else {
        st = vision_preproc.preprocess(greq.media_inputs, vbatch);
        if (!st) return st;
      }

      num_vis_items = std::min(greq.media_inputs.size(), vbatch.grid_thw.size() / 3);
      if (num_vis_items == 0 && vbatch.grid_thw.size() >= 3) {
        num_vis_items = vbatch.grid_thw.size() / 3;
      }
      item_keys.resize(num_vis_items);
      item_hash64.assign(num_vis_items, 0);
      item_patch_start.assign(num_vis_items, 0);
      item_patch_count.assign(num_vis_items, 0);
      item_vis_start.assign(num_vis_items, 0);
      item_vis_count.assign(num_vis_items, 0);

      int32_t patch_cursor = 0;
      int32_t vis_tok_cursor = 0;
      const auto* patch_bytes_base = static_cast<const uint8_t*>(vbatch.patches_bf16.data);
      for (size_t i = 0; i < num_vis_items; ++i) {
        const int32_t gt = vbatch.grid_thw[i * 3];
        const int32_t gh = vbatch.grid_thw[i * 3 + 1];
        const int32_t gw = vbatch.grid_thw[i * 3 + 2];
        const int32_t pcnt = gt * gh * gw;
        const int32_t vcnt = pcnt / merge_area;
        item_patch_start[i] = patch_cursor;
        item_patch_count[i] = pcnt;
        item_vis_start[i] = vis_tok_cursor;
        item_vis_count[i] = vcnt;
        patch_cursor += pcnt;
        vis_tok_cursor += vcnt;

        const bool is_vid = (i < greq.media_inputs.size()) &&
                            (greq.media_inputs[i].kind == host::MediaInput::Kind::VideoBytes ||
                             greq.media_inputs[i].kind == host::MediaInput::Kind::VideoFile);
        auto& dst = is_vid ? vid_grids : img_grids;
        dst.push_back(gt);
        dst.push_back(gh);
        dst.push_back(gw);

        uint64_t mh = 0x517cc1b727220a95ULL;
        if (i < greq.media_inputs.size() && !greq.media_inputs[i].raw_bytes.empty()) {
          item_keys[i] = make_vis_cache_key(greq.media_inputs[i]);
          mh = item_keys[i].h1 ^ (item_keys[i].h2 * 0x9e3779b97f4a7c15ULL) ^
               (item_keys[i].byte_len * 0xbf58476d1ce4e5b9ULL);
        } else if (patch_bytes_base && pcnt > 0) {
          const uint8_t* p = patch_bytes_base +
                             static_cast<size_t>(item_patch_start[i]) *
                                 static_cast<size_t>(patch_dim) * sizeof(uint16_t);
          const size_t nbytes =
              static_cast<size_t>(pcnt) * static_cast<size_t>(patch_dim) * sizeof(uint16_t);
          uint64_t h1 = 14695981039346656037ULL;
          size_t off = 0;
          for (; off + 8 <= nbytes; off += 8) {
            uint64_t w = 0;
            std::memcpy(&w, p + off, 8);
            h1 = (h1 ^ w) * 1099511628211ULL;
          }
          for (; off < nbytes; ++off) h1 = (h1 ^ p[off]) * 1099511628211ULL;
          mh = h1;
        }
        mh ^= (static_cast<uint64_t>(gt) << 40) ^ (static_cast<uint64_t>(gh) << 20) ^
              static_cast<uint64_t>(gw) ^ (is_vid ? 0xA5A5A5A5A5A5A5A5ULL : 0ULL);
        item_hash64[i] = mh;
      }
    }

    // 2. Build prompt context, mode-namespaced deterministic multimodal Radix key tokens, & 3D mRoPE IDs
    //    `radix_key_tokens[0]` encodes (profile, kv_mode, engram_mode) in [-2^31+1 .. -2^30] so
    //    `speed` and `fidelity` snapshots coexist cleanly without shadowing each other across switches!
    sl.context = greq.prompt_tokens;
    sl.prompt_len = static_cast<int32_t>(greq.prompt_tokens.size());
    const host::PrefillCheckpoints checkpoints(sl.prompt_len, rt_cfg.prefill_chunk_size);
    const uint32_t mode_ns_bits = checkpoints.mode_bits(rt_cfg);
    sl.radix_key_tokens.clear();
    sl.radix_key_tokens.reserve(static_cast<size_t>(sl.prompt_len) + 1ULL);
    sl.radix_key_tokens.push_back(-static_cast<int32_t>(mode_ns_bits));
    sl.radix_key_tokens.insert(sl.radix_key_tokens.end(), greq.prompt_tokens.begin(),
                               greq.prompt_tokens.end());
    if (has_vision && num_vis_items > 0) {
      auto mix64 = [](uint64_t a, uint64_t b) -> uint64_t {
        uint64_t x = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
        x ^= (x >> 30);
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= (x >> 27);
        x *= 0x94d049bb133111ebULL;
        x ^= (x >> 31);
        return x;
      };
      size_t cur_item = 0;
      int32_t local_vis_idx = 0;
      for (int32_t pos = 0; pos < sl.prompt_len; ++pos) {
        const int32_t tid = sl.context[static_cast<size_t>(pos)];
        if (tid == model_cfg.image_token_id || tid == model_cfg.video_token_id) {
          while (cur_item < num_vis_items && local_vis_idx >= item_vis_count[cur_item]) {
            local_vis_idx -= item_vis_count[cur_item];
            ++cur_item;
          }
          const uint64_t mh =
              (cur_item < num_vis_items) ? item_hash64[cur_item] : 0xDEADBEEFCAFEBABEULL;
          const uint32_t mag = static_cast<uint32_t>(
              (mix64(mh, static_cast<uint64_t>(local_vis_idx)) & 0x3FFFFFFEU) | 1U);
          // Guaranteed strictly in [-1073741823, -1] — disjoint from vocab [0..248319] AND mode tag!
          sl.radix_key_tokens[static_cast<size_t>(pos) + 1ULL] = -static_cast<int32_t>(mag);
          ++local_vis_idx;
        }
      }
    }

    // Full text-only hits never run a prefill slice. Their decode position
    // delta is zero, so avoid materializing 3 * prompt_len positions.
    auto prepare_positions = [&] {
      host::compute_mrope_position_ids(greq.prompt_tokens, img_grids, vid_grids, model_cfg,
                                       sl.prompt_pos_3xT, sl.mrope_delta);
    };

    // Detect initial <think> state from prompt suffix (handles enabled, disabled, and prefills).
    sl.in_thinking = false;
    sl.thinking_tokens_generated = 0;
    for (int32_t pos = sl.prompt_len - 1; pos >= 0; --pos) {
      const int32_t tid = sl.context[static_cast<size_t>(pos)];
      if (tid == kQwen4ThinkOpenId) {
        sl.in_thinking = true;
        break;
      }
      if (tid == kQwen4ThinkCloseId || tid == 248046) {
        sl.in_thinking = false;
        break;
      }
    }

    // Track unique prompt tokens ONCE at admission (most-recent-first, capped at kMaxPenaltyTokens)
    // so repetition_penalty applies consistently to prompt + generated tokens across EVERY step!
    sl.prompt_unique_tokens.clear();
    sl.prompt_unique_set.clear();
    if (greq.sampling.repetition_penalty != 1.0f && sl.prompt_len > 0) {
      const size_t cap = std::min<size_t>(static_cast<size_t>(sl.prompt_len),
                                          static_cast<size_t>(kMaxPenaltyTokens));
      sl.prompt_unique_tokens.reserve(cap);
      sl.prompt_unique_set.reserve(cap);
      for (int32_t pos = sl.prompt_len - 1;
           pos >= 0 && static_cast<int32_t>(sl.prompt_unique_tokens.size()) < kMaxPenaltyTokens;
           --pos) {
        const int32_t tid = sl.context[static_cast<size_t>(pos)];
        if (sl.prompt_unique_set.insert(tid).second) {
          sl.prompt_unique_tokens.push_back(tid);
        }
      }
    }

    const bool cache_prompt = rt_cfg.enable_radix_cache && greq.use_prefix_cache &&
                              sl.prompt_len >= 64;
    // A request that disables MTP must not prefill the draft layer just
    // to populate a future snapshot. Keep K=0 radix entries distinct from
    // those carrying synchronized draft KV. A complete MTP prompt can
    // still supply an identical main-model state to a K=0 request.
    const bool use_mtp = gpus[0].mtp_weights.available && effective_mtp_steps(sl) > 0;
    if (!use_mtp) sl.radix_key_tokens[0] = -static_cast<int32_t>(mode_ns_bits | 0x01000000U);
    sl.mtp_full_synced = use_mtp;
    sl.mtp_ready_for_draft = use_mtp;
    sl.qsa_seq_len = 0;
    sl.mtp_seq_len = 0;

    if (previous_idle.logits && current_active_count == 1 && block_allocator.allocated_total() == 0 &&
        can_use_idle_prefix(sl, sl.prompt_len)) {
      const auto tile = rt_cfg.prefill_chunk_size;
      const int32_t length = previous_idle.match(sl.radix_key_tokens, use_mtp, tile);
      if (length > 0) {
        const bool exact = length == sl.prompt_len;
        const bool from_final = static_cast<size_t>(length) + 1 == previous_idle.key.size();
        const auto image = from_final ? PromptImage::IdleFinal : PromptImage::IdleTile;
        const int32_t draft = use_mtp ? length - int(from_final) : 0;
        const int32_t skip = host::IdlePrompt::immutable_blocks(length, draft, model_cfg.qsa_block_size);
        // Keep a hot pointer only after checking the original slot and the
        // identity mapping. Drop the previous generated suffix in all layers.
        const int32_t keep = sid == 0 && size_t(skip) <= idle_hot_phys.size() ? skip : 0;
        auto reset = reset_slot_device_states(sid, keep);
        if (!reset) return reset;
        const bool acquired = ensure_and_sync_slot_blocks(sid, length) && owns_idle_prefix(sid, length);
        consume_idle_mappings(acquired ? keep : 0);
        if (acquired && repair_idle_prefix(sl, previous_idle, skip) &&
            transfer_idle_prompt(sl, length, true, image)) {
          sl.idle_prompt.tile_end = previous_idle.tile_end;
          sl.idle_prompt.snapshot_id = previous_idle.snapshot_id;
          sl.idle_prompt.snapshot_length = previous_idle.snapshot_length;
          sl.mtp_seq_len = draft;
          sl.qsa_seq_len = sl.prefill_pos = sl.prefix_hit_tokens = length;
          if (exact) {
            sl.idle_prompt.logits = std::move(previous_idle.logits);
            sl.idle_prompt.argmax = previous_idle.argmax;
            sl.restored_logits = sl.idle_prompt.logits;
            sl.restored_argmax = sl.idle_prompt.argmax;
          } else {
            prepare_positions();
            if (from_final) {
              if (use_mtp) {
                auto st = advance_draft_boundary(sl, length);
                if (!st) return st;
              }
              // Preserve this tile before the new final image overwrites it.
              if (static_cast<uint32_t>(sl.prompt_len - length) <= tile)
                sl.idle_prompt.tile_end =
                    transfer_idle_prompt(sl, length, false, PromptImage::IdleTile) ? length : 0;
            }
          }
          sl.initialized = true;
          log_diag("ait-radix", "idle tiered hit id=" + greq.request_id +
                                    " matched=" + std::to_string(length) + "/" +
                                    std::to_string(sl.prompt_len) +
                                    " repaired_blocks=" + std::to_string(previous_idle.overwritten));
          return Status::ok();
        }
        if (!release_slot_resources(sid))
          return Status::error("Failed to drain partial tiered restore");
      }
    } else if (previous_idle.logits && current_active_count == 1 && sl.peak_batch_size == 1 &&
               block_allocator.allocated_total() == 0 && prompt_cache_enabled(sl) &&
               sl.prompt_len < previous_idle.snapshot_length) {
      const int32_t bs = model_cfg.qsa_block_size;
      if (previous_idle.can_repair((sl.prompt_len + bs - 1) / bs, bs))
        sl.parked_prompt = std::move(previous_idle);
    }
    consume_idle_mappings();

    TensorView d_h39_slot[2] = {gpus[0].dec.d_h39_for_slot(sid), gpus[1].dec.d_h39_for_slot(sid)};
    size_t hit = 0;
    bool full_hit = false;
    if (prompt_cache_enabled(sl)) {
      for (; hit < hot_prompts.size(); ++hit) {
        const auto& entry = hot_prompts[hit];
        if (!entry.logits || entry.key.size() != sl.radix_key_tokens.size()) continue;
        if (entry.key[0] != sl.radix_key_tokens[0] &&
            (use_mtp || entry.prefix.id || entry.key[0] != -static_cast<int32_t>(mode_ns_bits))) continue;
        if (use_mtp && entry.mtp_length != sl.prompt_len - 1) continue;
        if (!std::equal(entry.key.begin() + 1, entry.key.end(), sl.radix_key_tokens.begin() + 1)) continue;
        full_hit = true;
        break;
      }
    }
    host::RadixSnapshot base;
    if (full_hit) promote_prompt(hit);
    if (full_hit && hot_prompts[0].prefix.id) {
      // Do not pin an evicted snapshot or fetch it from NVMe on the fast path.
      // Acquire a reference before sampling. It stays alive through both uploads.
      const auto& prefix = hot_prompts[0].prefix;
      const auto match = radix_cache.lookup(sl.radix_key_tokens.data(), prefix.length + 1);
      full_hit = match.snapshot_id == prefix.id && match.matched_tokens == prefix.length + 1 &&
                 !match.from_nvme && acquire_prompt_snapshot(prefix.id, prefix.length, base);
      if (!full_hit) hot_prompts[0] = {};
    }
    const bool immediate = full_hit && current_active_count == 1;
    // A promoted entry cannot inherit a different prompt's block mapping.
    sl.reuse_prefix_blocks = immediate && hit == 0 && previous_in_place;
    if (!immediate) {
      auto reset = reset_slot_device_states(sid);
      if (!reset) return reset;
    }
    if (full_hit) {
      sl.mtp_seq_len = use_mtp ? hot_prompts[0].mtp_length : 0;
      if (immediate || restore_prompt(sl, base)) {
        sl.restored_logits = hot_prompts[0].logits;
        sl.restored_argmax = hot_prompts[0].argmax;
        sl.qsa_seq_len = sl.prefill_pos = sl.prefix_hit_tokens = sl.prompt_len;
        sl.initialized = true;
        log_diag("ait-radix", "resident prompt hit id=" + greq.request_id +
                                  " length=" + std::to_string(sl.prompt_len) +
                                  " reused_blocks=" + std::to_string(hot_prompts[0].prefix.blocks) +
                                  " in_place_candidate=" + std::to_string(sl.reuse_prefix_blocks));
        // While this is the only active request the scheduler owns the
        // image exclusively. Sample and emit from raw logits immediately.
        // Concurrent slots above restore first so a later miss can safely
        // replace the shared image before their next scheduling turn.
        if (immediate) return step_prefill_chunk(sl, &base);
        return Status::ok();
      }
      hot_prompts[0] = {};
      sl.mtp_seq_len = 0;
      if (!release_slot_resources(sid)) return Status::error("Failed to drain partial prompt restore");
      auto reset = reset_slot_device_states(sid);
      if (!reset) return reset;
    }
    prepare_positions();
    if (cache_prompt) {
      // Length `sl.prompt_len` = 1 mode tag + (prompt_len - 1) prompt tokens!
      const auto match = radix_cache.lookup(sl.radix_key_tokens.data(), sl.prompt_len);
      if (match.snapshot_id != 0 && match.matched_tokens > 1) {
        const int32_t matched_prompt_toks = match.matched_tokens - 1;
        host::RadixSnapshot snapshot;
        int32_t restored_qsa_sl = 0;
        int32_t restored_mtp_sl = 0;
        Status rst = acquire_prompt_snapshot(match.snapshot_id, matched_prompt_toks, snapshot);
        if (!rst.is_ok()) {
          log_diag("ait-warn",
                   "radix restore_snapshot failed id=" + greq.request_id +
                       " snap=" + std::to_string(match.snapshot_id) + ": " + rst.message,
                   true);
        } else if (!unpack_radix_snapshot(sid, matched_prompt_toks, match.snapshot_id, *snapshot.deltanet,
                                          *snapshot.qsa_kv, d_h39_slot, restored_qsa_sl,
                                          restored_mtp_sl)) {
          // A failed restore may have already uploaded part of this slot.
          if (!release_slot_resources(sid)) return Status::error("Failed to drain partial radix restore");
          auto reset = reset_slot_device_states(sid);
          if (!reset) return reset;
          log_diag("ait-warn",
                   "radix unpack_radix_snapshot rejected id=" + greq.request_id +
                       " snap=" + std::to_string(match.snapshot_id) +
                       " matched=" + std::to_string(matched_prompt_toks),
                   true);
        } else {
          if (!sl.mtp_full_synced || restored_mtp_sl == matched_prompt_toks - 1)
            sl.prompt_prefix = {match.snapshot_id, matched_prompt_toks};
          sl.prefix_hit_tokens = matched_prompt_toks;
          sl.qsa_seq_len = restored_qsa_sl;
          if (sl.mtp_full_synced) {
            if (restored_mtp_sl == sl.prefix_hit_tokens - 1) {
              sl.mtp_seq_len = restored_mtp_sl;
            } else if (restored_mtp_sl > 0 && restored_mtp_sl < sl.prefix_hit_tokens - 1) {
              // Legacy/partial MTP snapshot: continue populating MTP KV contiguously from
              // restored_mtp_sl across the new suffix instead of poisoning subsequent turns!
              sl.mtp_seq_len = restored_mtp_sl;
            } else {
              // Legacy snapshot with mtp_seq_len==0 (or out-of-range): cleanly reset MTP layer 10
              // and populate it on the newly prefilled suffix so MTP recovers cleanly!
              reset_slot_mtp_cache(sid);
              sl.mtp_seq_len = 0;
            }
          } else {
            sl.mtp_seq_len = 0;
          }
          log_diag("ait-radix",
                   "hit id=" + greq.request_id + " snap=" + std::to_string(match.snapshot_id) +
                       " matched=" + std::to_string(sl.prefix_hit_tokens) + "/" +
                       std::to_string(sl.prompt_len) +
                       " gpu_snapshot=" + std::to_string(match.snapshot_id == resident_snapshot_id &&
                            gpus[0].prefix_valid && gpus[1].prefix_valid) +
                       " nvme=" + std::to_string(match.from_nvme ? 1 : 0));
        }
      }
    }

    // Count visual tokens already covered by the restored Radix prefix so we skip encoding them!
    int32_t skipped_vis_tokens = 0;
    for (int32_t i = 0; i < sl.prefix_hit_tokens; ++i) {
      const int32_t tid = greq.prompt_tokens[static_cast<size_t>(i)];
      if (tid == model_cfg.image_token_id || tid == model_cfg.video_token_id) {
        ++skipped_vis_tokens;
      }
    }

    // 4. Native Multimodal Vision Streaming ONLY for items not completely inside [0, prefix_hit_tokens)
    sl.vit_encode_ms = 0.0;
    sl.vit_h2d_ms = 0.0;
    sl.h_vis_embeddings.clear();
    if (has_vision && num_vis_items > 0) {
      std::vector<std::vector<uint16_t>> item_embs(num_vis_items);
      std::vector<size_t> miss_items;

      for (size_t i = 0; i < num_vis_items; ++i) {
        if (item_vis_start[i] + item_vis_count[i] <= skipped_vis_tokens) {
          // Entire media item is already baked into the restored Radix KV/DeltaNet state!
          continue;
        }
        const int32_t gt = vbatch.grid_thw[i * 3];
        const int32_t gh = vbatch.grid_thw[i * 3 + 1];
        const int32_t gw = vbatch.grid_thw[i * 3 + 2];
        const bool cacheable =
            (i < greq.media_inputs.size() && !greq.media_inputs[i].raw_bytes.empty());
        if (cacheable) {
          std::array<int32_t, 3> cached_grid = {0, 0, 0};
          if (vis_cache_lookup(item_keys[i], cached_grid, item_embs[i]) &&
              cached_grid[0] == gt && cached_grid[1] == gh && cached_grid[2] == gw &&
              static_cast<int32_t>(item_embs[i].size()) == item_vis_count[i] * out_h) {
            continue;
          }
          item_embs[i].clear();
        }
        miss_items.push_back(i);
      }

      if (!miss_items.empty()) {
        if (sl.req && sl.req->is_cancelled()) return Status::ok();

        host::PreparedVisionBatch sub_batch;
        std::vector<uint16_t> sub_patches_storage;
        const bool encode_all = (miss_items.size() == num_vis_items);
        if (encode_all) {
          sub_batch = vbatch;
        } else {
          int32_t sub_total_patches = 0;
          for (size_t idx : miss_items) sub_total_patches += item_patch_count[idx];
          sub_patches_storage.resize(static_cast<size_t>(sub_total_patches) *
                                     static_cast<size_t>(patch_dim));
          const auto* src_p = static_cast<const uint16_t*>(vbatch.patches_bf16.data);
          sub_batch.cu_seqlens.push_back(0);
          int32_t run_p = 0;
          for (size_t idx : miss_items) {
            const int32_t gt = vbatch.grid_thw[idx * 3];
            const int32_t gh = vbatch.grid_thw[idx * 3 + 1];
            const int32_t gw = vbatch.grid_thw[idx * 3 + 2];
            const int32_t pcnt = item_patch_count[idx];
            std::memcpy(
                sub_patches_storage.data() +
                    static_cast<size_t>(run_p) * static_cast<size_t>(patch_dim),
                src_p + static_cast<size_t>(item_patch_start[idx]) * static_cast<size_t>(patch_dim),
                static_cast<size_t>(pcnt) * static_cast<size_t>(patch_dim) * sizeof(uint16_t));
            sub_batch.grid_thw.push_back(gt);
            sub_batch.grid_thw.push_back(gh);
            sub_batch.grid_thw.push_back(gw);
            const int32_t fseq = gh * gw;
            for (int32_t t = 0; t < gt; ++t) {
              run_p += fseq;
              sub_batch.cu_seqlens.push_back(run_p);
            }
            if (fseq > sub_batch.max_seqlen) sub_batch.max_seqlen = fseq;
            sub_batch.total_llm_visual_tokens += item_vis_count[idx];
          }
          sub_batch.patches_bf16 = TensorView::make_contiguous(
              sub_patches_storage.data(), {sub_total_patches, patch_dim}, DType::BF16,
              MemorySpace::Host, -1);
        }

        DeviceArena* arenas[2] = {&gpus[0].arena, &gpus[1].arena};
        CudaStream* streams[2] = {&gpus[0].compute_stream, &gpus[1].compute_stream};
        std::vector<uint16_t> miss_host_emb;
        const std::atomic<bool>* cancel_ptr =
            (sl.req && sl.req->external_cancel) ? sl.req->external_cancel.get()
                                                : (sl.req ? &sl.req->cancelled : nullptr);
        Status st = vision_streamer.encode_to_host(sub_batch, arenas, streams, comm,
                                                   miss_host_emb, sl.vit_encode_ms, sl.vit_h2d_ms,
                                                   cancel_ptr);
        if (!st) {
          if (sl.req && sl.req->is_cancelled()) return Status::ok();
          return st;
        }
        if (sl.req && sl.req->is_cancelled()) return Status::ok();

        size_t elem_off = 0;
        for (size_t idx : miss_items) {
          const size_t n_elems =
              static_cast<size_t>(item_vis_count[idx]) * static_cast<size_t>(out_h);
          if (elem_off + n_elems <= miss_host_emb.size()) {
            item_embs[idx].assign(miss_host_emb.begin() + static_cast<ptrdiff_t>(elem_off),
                                  miss_host_emb.begin() + static_cast<ptrdiff_t>(elem_off + n_elems));
            if (idx < greq.media_inputs.size() && !greq.media_inputs[idx].raw_bytes.empty()) {
              const std::array<int32_t, 3> g3 = {vbatch.grid_thw[idx * 3],
                                                 vbatch.grid_thw[idx * 3 + 1],
                                                 vbatch.grid_thw[idx * 3 + 2]};
              vis_cache_insert(item_keys[idx], g3, item_embs[idx]);
            }
          }
          elem_off += n_elems;
        }
      }

      // Splice ONLY remaining uncached visual tokens [skipped_vis_tokens .. total_vis) in reading order
      size_t rem_vis_elems = 0;
      for (size_t i = 0; i < num_vis_items; ++i) {
        const int32_t item_end = item_vis_start[i] + item_vis_count[i];
        if (item_end <= skipped_vis_tokens) continue;
        const int32_t trim = std::max<int32_t>(0, skipped_vis_tokens - item_vis_start[i]);
        const size_t trim_elems = static_cast<size_t>(trim) * static_cast<size_t>(out_h);
        if (trim_elems < item_embs[i].size()) {
          rem_vis_elems += (item_embs[i].size() - trim_elems);
        }
      }
      sl.h_vis_embeddings.reserve(rem_vis_elems);
      for (size_t i = 0; i < num_vis_items; ++i) {
        const int32_t item_end = item_vis_start[i] + item_vis_count[i];
        if (item_end <= skipped_vis_tokens) continue;
        const int32_t trim = std::max<int32_t>(0, skipped_vis_tokens - item_vis_start[i]);
        const size_t trim_elems = static_cast<size_t>(trim) * static_cast<size_t>(out_h);
        if (trim_elems < item_embs[i].size()) {
          sl.h_vis_embeddings.insert(sl.h_vis_embeddings.end(),
                                     item_embs[i].begin() + static_cast<ptrdiff_t>(trim_elems),
                                     item_embs[i].end());
        }
      }

      {
        std::lock_guard<std::mutex> slock(stats_mu);
        last_vit_encode_ms = sl.vit_encode_ms;
        last_vit_stream_h2d_ms = sl.vit_h2d_ms;
      }
      publish_telemetry();
    }

    // Cursors index into `sl.h_vis_embeddings` starting directly at `sl.prefix_hit_tokens`!
    sl.vis_cursor = 0;
    sl.mtp_vis_cursor = 0;
    if (sl.prefix_hit_tokens > 0 && sl.prefix_hit_tokens < sl.prompt_len) {
      if (sl.mtp_full_synced) {
        Status mst = advance_draft_boundary(sl, sl.prefix_hit_tokens);
        if (!mst) return mst;
      } else {
        const int32_t first_tid = greq.prompt_tokens[static_cast<size_t>(sl.prefix_hit_tokens)];
        if (first_tid == model_cfg.image_token_id || first_tid == model_cfg.video_token_id) {
          ++sl.mtp_vis_cursor;
        }
      }
    } else if (sl.prefix_hit_tokens == 0 && sl.prompt_len > 0) {
      const int32_t first_tid = greq.prompt_tokens[0];
      if (first_tid == model_cfg.image_token_id || first_tid == model_cfg.video_token_id) {
        ++sl.mtp_vis_cursor;
      }
    }

    // 5. Plan Radix snapshot checkpoints:
    //    (a) Leading System+Tools prefix boundary (reused across brand-new sessions on Turn 1!)
    //    (b) Final prompt prefix (`prompt_len - 1`, capped to hot GPU slots in tiered >84K mode)
    sl.prefill_pos = sl.prefix_hit_tokens;
    sl.snapshot_targets.clear();
    sl.next_snapshot_idx = 0;

    if (cache_prompt) {
      const bool is_tiered_kv =
          (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
      const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
      const int32_t max_hot_tokens =
          is_tiered_kv ? std::max<int32_t>(0, (gpus[0].qsa_gpu_slots - 1) * blk_sz) : sl.prompt_len;

      int32_t final_snap_len = sl.prompt_len - 1;
      if (is_tiered_kv) {
        const int32_t snap_blks = (final_snap_len + blk_sz - 1) / blk_sz;
        if (snap_blks > gpus[0].qsa_gpu_slots) {
          final_snap_len = std::min<int32_t>(final_snap_len, max_hot_tokens);
        }
      }

      // Detect end of consecutive leading `<|im_start|>system\n...<|im_end|>\n` blocks
      // AND the last `<|im_end|>\n` immediately before the trailing `<|im_start|>assistant\n`
      // generation suffix (Qwen4 IDs: <|im_start|>=248045, "system"=8678, "assistant"=74455,
      // "\n"=198, <|im_end|>=248046).
      constexpr int32_t kImStart = 248045;
      constexpr int32_t kImEnd = 248046;
      constexpr int32_t kRoleSystem = 8678;
      constexpr int32_t kRoleAssistant = 74455;
      constexpr int32_t kNewline = 198;
      int32_t sys_prefix_len = 0;
      int32_t scan = 0;
      while (scan + 3 < sl.prompt_len &&
             sl.context[static_cast<size_t>(scan)] == kImStart &&
             sl.context[static_cast<size_t>(scan + 1)] == kRoleSystem) {
        int32_t end_pos = scan + 2;
        while (end_pos < sl.prompt_len && sl.context[static_cast<size_t>(end_pos)] != kImEnd) {
          ++end_pos;
        }
        if (end_pos >= sl.prompt_len) break;
        scan = end_pos + 1;
        if (scan < sl.prompt_len && sl.context[static_cast<size_t>(scan)] == kNewline) {
          ++scan;
        }
        sys_prefix_len = scan;
      }

      // Find the trailing `<|im_end|>\n` boundary right before `<|im_start|>assistant\n...`:
      //   - For normal chat generation suffixes (4-5 tokens: `<|im_start|>assistant\n<think>[</think>]`),
      //     snapshotting directly at `turn_boundary_len` costs 0 extra RAM while maximizing reuse across
      //     multi-turn chats, consecutive user/tool appends, AND assistant-prefill turns!
      //   - For long assistant prefills (>8 tokens after `<|im_end|>\n`), keep BOTH `turn_boundary_len`
      //     (if distinct from `sys_prefix_len`) AND `final_snap_len`.
      int32_t turn_boundary_len = -1;
      for (int32_t pos = sl.prompt_len - 1; pos >= 1; --pos) {
        if (sl.context[static_cast<size_t>(pos)] == kImEnd) {
          int32_t after = pos + 1;
          if (after < sl.prompt_len && sl.context[static_cast<size_t>(after)] == kNewline) {
            ++after;
          }
          if (after + 2 < sl.prompt_len &&
              sl.context[static_cast<size_t>(after)] == kImStart &&
              sl.context[static_cast<size_t>(after + 1)] == kRoleAssistant &&
              sl.context[static_cast<size_t>(after + 2)] == kNewline) {
            turn_boundary_len = after;
          }
          break;
        }
      }

      if (turn_boundary_len >= 64 && turn_boundary_len < final_snap_len &&
          (sl.prompt_len - turn_boundary_len) <= 8) {
        final_snap_len = turn_boundary_len;
      }

      if (sys_prefix_len >= 256 && sl.prefix_hit_tokens < sys_prefix_len &&
          sys_prefix_len < final_snap_len) {
        const int32_t sys_blks = (sys_prefix_len + blk_sz - 1) / blk_sz;
        if (!is_tiered_kv || sys_blks <= gpus[0].qsa_gpu_slots - 1) {
          sl.snapshot_targets.push_back(sys_prefix_len);
        }
      }
      if (turn_boundary_len >= 64 && turn_boundary_len > sys_prefix_len + 64 &&
          sl.prefix_hit_tokens < turn_boundary_len && turn_boundary_len < final_snap_len) {
        const int32_t tb_blks = (turn_boundary_len + blk_sz - 1) / blk_sz;
        if (!is_tiered_kv || tb_blks <= gpus[0].qsa_gpu_slots - 1) {
          sl.snapshot_targets.push_back(turn_boundary_len);
        }
      }
      if (final_snap_len >= 64 && sl.prefix_hit_tokens < final_snap_len) {
        sl.snapshot_targets.push_back(final_snap_len);
      }
      checkpoints.align(sl.snapshot_targets, sl.prefix_hit_tokens);
    }

    sl.initialized = true;
    return Status::ok();
  }

  // Keep tile boundaries independent of the number of decoding peers.
  // A different split changes DeltaNet recurrence and sparse attention rounding.
  Status step_prefill_chunk(SlotState& sl, const host::RadixSnapshot* restore_after_first = nullptr) {
    const int32_t sid = sl.slot_id;
    int32_t max_chunk = std::max<int32_t>(1, static_cast<int32_t>(rt_cfg.prefill_chunk_size));

    // In tiered KV modes (fp8-tiered / bf16-tiered) WITHOUT Direct-UVA Cold-KV, once blocks spill
    // past the ~84K GPU hot pool, cap prefill chunk <= 512 tokens so miss-resolution never thrashes
    // the hot pool. With Direct-UVA active, keep full 2048-token prefill chunks across 70K..256K!
    const bool is_tiered_kv =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    if (is_tiered_kv && !all_qsa_have_cold_uva()) {
      bool any_evict = false;
      const int32_t n_qsa = static_cast<int32_t>(qsa_layer_indices.size());
      for (int32_t q = 0; q < n_qsa; ++q) {
        if (host::kv_tier_has_evictions(kv_tier, 0, q) ||
            host::kv_tier_has_evictions(kv_tier, 1, q)) {
          any_evict = true;
          break;
        }
      }
      if (any_evict) {
        max_chunk = std::min<int32_t>(max_chunk, 512);
      }
    }

    TensorView d_logits[2] = {gpus[0].dec.d_logits, gpus[1].dec.d_logits};
    TensorView d_h39_slot[2] = {gpus[0].dec.d_h39_for_slot(sid), gpus[1].dec.d_h39_for_slot(sid)};

    auto exec_one_slice = [&](int32_t pos, int32_t cur_len, int32_t mtp_end,
                              bool need_final_logits, bool need_final_h39) -> Status {
      if (!ensure_and_sync_slot_blocks(sid, pos + cur_len)) {
        return Status::error("SharedPagedBlockAllocator exhausted during prefill");
      }

      std::vector<int32_t> chunk_pos(static_cast<size_t>(cur_len) * 3ULL);
      for (int d = 0; d < 3; ++d) {
        std::memcpy(chunk_pos.data() + static_cast<size_t>(d) * static_cast<size_t>(cur_len),
                    sl.prompt_pos_3xT.data() +
                        static_cast<size_t>(d) * static_cast<size_t>(sl.prompt_len) +
                        static_cast<size_t>(pos),
                    static_cast<size_t>(cur_len) * sizeof(int32_t));
      }

      TensorView step_logits[2];
      if (need_final_logits) {
        step_logits[0] = d_logits[0].slice_dim0(0, 1);
        step_logits[1] = d_logits[1].slice_dim0(0, 1);
      }

      const int32_t mtp_n =
          sl.mtp_full_synced ? std::max<int32_t>(0, std::min<int32_t>(cur_len, mtp_end - pos)) : 0;

      ArenaScope chunk_h_scope0(gpus[0].arena);
      ArenaScope chunk_h_scope1(gpus[1].arena);
      TensorView chunk_h39[2];
      if (mtp_n > 0) {
        chunk_h39[0] = gpus[0].arena.alloc_tensor({cur_len, model_cfg.hc_stream_dim()}, DType::BF16);
        chunk_h39[1] = gpus[1].arena.alloc_tensor({cur_len, model_cfg.hc_stream_dim()}, DType::BF16);
      }

      TensorView no_h39[2];
      TensorView* h39_target = (mtp_n > 0) ? chunk_h39 : (need_final_h39 ? d_h39_slot : no_h39);
      Status st = forward_40_layers(
          sid, sl.context.data(), sl.prompt_len, pos, cur_len, chunk_pos.data(),
          /*is_prefill=*/true, step_logits, h39_target,
          sl.h_vis_embeddings.empty() ? nullptr : &sl.h_vis_embeddings,
          sl.h_vis_embeddings.empty() ? nullptr : &sl.vis_cursor);
      if (!st) return st;
      sl.qsa_seq_len = std::max(sl.qsa_seq_len, pos + cur_len);

      if (mtp_n > 0) {
        TensorView mtp_h_in[2] = {chunk_h39[0].slice_dim0(0, mtp_n),
                                  chunk_h39[1].slice_dim0(0, mtp_n)};
        std::vector<int32_t> mtp_pos(static_cast<size_t>(mtp_n) * 3ULL);
        for (int d = 0; d < 3; ++d) {
          std::memcpy(mtp_pos.data() + static_cast<size_t>(d) * static_cast<size_t>(mtp_n),
                      chunk_pos.data() + static_cast<size_t>(d) * static_cast<size_t>(cur_len),
                      static_cast<size_t>(mtp_n) * sizeof(int32_t));
        }
        const int32_t mtp_start = sl.mtp_seq_len;
        st = prefill_mtp_layer_chunk(
            sid, sl.context.data() + pos + 1, mtp_start, mtp_n, mtp_pos.data(), mtp_h_in,
            sl.h_vis_embeddings.empty() ? nullptr : &sl.h_vis_embeddings,
            sl.h_vis_embeddings.empty() ? nullptr : &sl.mtp_vis_cursor);
        if (!st) return st;
        sl.mtp_seq_len = mtp_start + mtp_n;
        if (need_final_h39) {
          st = run_dual_gpu([&](int g) -> Status {
            TensorView last_h = chunk_h39[g].slice_dim0(cur_len - 1, 1);
            return cuda_memcpy_async(
                d_h39_slot[g].data, last_h.data, last_h.nbytes(), MemorySpace::Device,
                MemorySpace::Device,
                gpus[static_cast<size_t>(g)].compute_stream.native_handle());
          });
          if (!st) return st;
        }
      }
      sl.prefill_pos = pos + cur_len;
      return Status::ok();
    };

    const bool waiting_for_snap = (sl.next_snapshot_idx < sl.snapshot_targets.size());
    const int32_t cur_snap_target =
        waiting_for_snap ? sl.snapshot_targets[sl.next_snapshot_idx] : -1;
    const int32_t target_end = waiting_for_snap ? cur_snap_target : sl.prompt_len;
    const int32_t cur_len = std::min<int32_t>(max_chunk, target_end - sl.prefill_pos);

    if (cur_len > 0) {
      const bool reaches_snap = (waiting_for_snap && sl.prefill_pos + cur_len == cur_snap_target);
      const bool reaches_end = (!waiting_for_snap && sl.prefill_pos + cur_len == sl.prompt_len);
      const int32_t tile_end = sl.prefill_pos + cur_len;
      const bool save_tile = !waiting_for_snap && !reaches_end && tile_end % max_chunk == 0 &&
                             sl.prompt_len - tile_end <= max_chunk && can_use_idle_prefix(sl, tile_end);
      const int32_t mtp_end = waiting_for_snap ? (cur_snap_target - 1) : (sl.prompt_len - 1);
      Status st = exec_one_slice(sl.prefill_pos, cur_len, mtp_end,
                                 /*need_final_logits=*/reaches_end,
                                 /*need_final_h39=*/(reaches_snap || reaches_end || save_tile));
      if (!st) return st;

      if (save_tile) {
        sl.idle_prompt.tile_end =
            transfer_idle_prompt(sl, tile_end, false, PromptImage::IdleTile) ? tile_end : 0;
      }

      if (reaches_snap) {
        std::vector<uint8_t> dn_ple_buf;
        std::vector<uint8_t> qsa_buf;
        if (pack_radix_snapshot(sid, cur_snap_target, sl.mtp_seq_len, d_h39_slot,
                                dn_ple_buf, qsa_buf)) {
          const size_t dn_kb = dn_ple_buf.size() / 1024;
          const size_t qsa_kb = qsa_buf.size() / 1024;
          Status ist = radix_cache.insert_snapshot(sl.radix_key_tokens.data(), cur_snap_target + 1,
                                                   std::move(dn_ple_buf), std::move(qsa_buf),
                                                   &resident_snapshot_id);
          if (!ist.is_ok()) {
            log_diag("ait-warn",
                     "radix insert_snapshot failed id=" + sl.req->req.request_id + ": " +
                         ist.message,
                     true);
          } else {
            if (!sl.mtp_full_synced || sl.mtp_seq_len == cur_snap_target - 1)
              sl.prompt_prefix = {resident_snapshot_id, cur_snap_target};
            log_diag("ait-radix",
                     "saved id=" + sl.req->req.request_id +
                         " len=" + std::to_string(cur_snap_target) +
                         " dn_kb=" + std::to_string(dn_kb) +
                         " qsa_kb=" + std::to_string(qsa_kb));
          }
        } else {
          log_diag("ait-warn",
                   "radix pack_radix_snapshot failed id=" + sl.req->req.request_id +
                       " target=" + std::to_string(cur_snap_target) +
                       " kv=" + kv_mode_name(rt_cfg.kv_mode),
                   true);
        }
        if (sl.mtp_full_synced && cur_snap_target > 0 && cur_snap_target < sl.prompt_len) {
          st = advance_draft_boundary(sl, cur_snap_target);
          if (!st) return st;
        }
        ++sl.next_snapshot_idx;

        // If this was the final snapshot and only the short generation suffix (1..8 tokens)
        // remains, immediately run those remaining tokens in the same turn to keep TTFT minimal!
        if (sl.next_snapshot_idx == sl.snapshot_targets.size() &&
            cur_snap_target < sl.prompt_len &&
            (sl.prompt_len - cur_snap_target) <= 8) {
          const int32_t tail_len = sl.prompt_len - cur_snap_target;
          st = exec_one_slice(cur_snap_target, tail_len, sl.prompt_len - 1,
                              /*need_final_logits=*/true, /*need_final_h39=*/true);
          if (!st) return st;
        }
      }
    }

    if (sl.prefill_pos < sl.prompt_len) {
      update_slot_snapshot(sl);
      return Status::ok();  // More prefill chunks remain; yield to interleaved decode / cancel checks!
    }

    // Prompt complete! Sample first output token immediately and emit!
    std::shared_ptr<std::vector<uint16_t>> raw_logits;
    const bool save_resident = !sl.restored_logits && plan_prompt_image(sl);
    const bool save_idle = !sl.restored_logits && !save_resident && can_use_idle_prefix(sl, sl.prompt_len);
    const auto& sp = sl.req->req.sampling;
    const bool greedy = can_reduce_greedy_shards(sp);
    int32_t first_tok = model_cfg.eos_token_id;
    if (sl.restored_logits && greedy && sl.restored_argmax >= 0) {
      // Avoid uploading the full vocabulary and round-tripping through
      // the sampler on a deterministic hit. Other requests use raw logits.
      first_tok = sl.restored_argmax;
    } else {
      auto& dev0 = gpus[0];
      TensorView tok_out_1 = dev0.dec.d_tok_out.slice_dim0(0, 1);
      TensorView logits_1 = d_logits[0].slice_dim0(0, 1);
      if (sl.restored_logits) {
        auto st = cuda_memcpy_async(logits_1.data, sl.restored_logits->data(), logits_1.nbytes(),
                                    MemorySpace::Device, MemorySpace::Host,
                                    dev0.compute_stream.native_handle());
        if (!st) return st;
      } else if (save_resident || save_idle) {
        raw_logits = std::make_shared<std::vector<uint16_t>>(model_cfg.vocab_size);
        auto st = cuda_memcpy_async(raw_logits->data(), logits_1.data, logits_1.nbytes(),
                                    MemorySpace::Host, MemorySpace::Device,
                                    dev0.compute_stream.native_handle());
        if (!st) return st;
      }
      Status st = apply_slot_penalties(sl, logits_1, dev0.compute_stream.native_handle());
      if (!st) return st;
      // Deterministic per-token RNG seed strictly from (base_seed, token_pos=0); NO slot_id mixing!
      st = kernels::ops::sample_tokens(logits_1, sp, tok_out_1,
                                       dev0.compute_stream.native_handle(), dev0.d_full_perm);
      if (!st) return st;
      st = cuda_memcpy_async(h_tok_out_stage.host_ptr, tok_out_1.data, sizeof(int32_t),
                             MemorySpace::PinnedHost, MemorySpace::Device,
                             dev0.compute_stream.native_handle());
      if (!st) return st;
      st = dev0.compute_stream.synchronize();
      if (!st) return st;
      std::memcpy(&first_tok, h_tok_out_stage.host_ptr, sizeof(int32_t));
    }

    sl.first_tok_time = std::chrono::steady_clock::now();
    sl.ttft_ms =
        std::chrono::duration<double, std::milli>(sl.first_tok_time - sl.req->enqueue_time).count();
    const int32_t computed_prompt = std::max<int32_t>(0, sl.prompt_len - sl.prefix_hit_tokens);
    sl.prefill_tps =
        (sl.ttft_ms > 0.0) ? (static_cast<double>(computed_prompt) * 1000.0 / sl.ttft_ms) : 0.0;
    {
      std::lock_guard<std::mutex> slock(stats_mu);
      ttft_samples += 1;
      ttft_sum_ms += sl.ttft_ms;
      inf_stats.avg_ttft_ms = ttft_sum_ms / static_cast<double>(ttft_samples);
      inf_stats.total_prompt_tokens += static_cast<uint64_t>(sl.prompt_len);
    }

    const int32_t raw_argmax = greedy ? first_tok : -1;
    apply_thinking_budget_override(sl, first_tok);
    sl.context.push_back(first_tok);
    sl.generated_tok_counts[first_tok] += 1;
    sl.last_tok = first_tok;
    sl.generated_count = 1;
    if (profile_timing) req_timing.generated_tokens += 1;

    const bool first_stop = is_stop_token(sl, first_tok) ||
                            sl.generated_count >= sl.req->req.max_new_tokens ||
                            sl.context.size() >= rt_cfg.max_context ||
                            (sl.req && sl.req->is_cancelled());
    emit_slot_token(sl, first_tok, first_stop, is_stop_token(sl, first_tok) ? "stop" : "length",
                    0.0, 0.0, 0.0);
    sl.restored_logits.reset();
    sl.restored_argmax = -1;
    if (restore_after_first && !first_stop && !sl.req->is_cancelled()) {
      auto st = reset_slot_device_states(sid);
      if (st) st = restore_prompt(sl, *restore_after_first);
      if (!st) {
        hot_prompts[0] = {};
        return st;
      }
    }
    // Publish the first token before saving the recurrent and attention
    // state. No decode step can run until the scheduler leaves this turn.
    if (save_idle && !sl.req->is_cancelled()) {
      if (transfer_idle_prompt(sl, sl.prompt_len, false, PromptImage::IdleFinal)) {
        sl.idle_prompt.logits = std::move(raw_logits);
        sl.idle_prompt.argmax = raw_argmax;
        if (sl.prompt_prefix.id) {
          sl.idle_prompt.snapshot_id = sl.prompt_prefix.id;
          sl.idle_prompt.snapshot_length = sl.prompt_prefix.length;
        }
      }
    } else if (raw_logits && !sl.req->is_cancelled()) {
      reserve_prompt(sl.radix_key_tokens);
      if (transfer_prompt(sid, sl.prompt_len, sl.mtp_seq_len, false, sl.prompt_prefix.blocks)) {
        hot_prompts[0] = {sl.radix_key_tokens, std::move(raw_logits), sl.mtp_seq_len,
                          sl.prompt_prefix, raw_argmax};
      }
    }
    if (first_stop) {
      complete_and_free_slot(sl, Status::ok());
    } else {
      sl.phase = SlotState::Phase::Decoding;
      update_slot_snapshot(sl);
      publish_telemetry();
    }
    return Status::ok();
  }

  // Fast Path B == 1: 100% preserved MTP K=0..4 + CUDA Graph single-slot decode step!
  Status step_single_slot_decode(SlotState& sl) {
    const int32_t sid = sl.slot_id;
    const auto& greq = sl.req->req;
    const uint32_t slot_mtp_k = effective_mtp_steps(sl);
    const bool use_mtp = (slot_mtp_k > 0 && gpus[0].mtp_weights.available);
    const bool do_time = profile_timing;
    const auto step_wall_t0 = std::chrono::steady_clock::now();

    // Seamlessly re-enable MTP if this slot previously stepped in batched B>=2 mode!
    if (use_mtp && !sl.mtp_ready_for_draft) {
      reset_slot_mtp_cache(sid);
      sl.mtp_seq_len = 0;
      sl.mtp_full_synced = false;
      sl.mtp_ready_for_draft = true;
    }

    const uint32_t rem_tokens = greq.max_new_tokens - sl.generated_count;
    const uint32_t ctx_rem = rt_cfg.max_context - static_cast<uint32_t>(sl.context.size());
    const uint32_t max_step_tokens = std::min<uint32_t>(rem_tokens, ctx_rem);
    // Greedy verification uses at most K=4 for MTP. Only stochastic streams may boost MTP to K=5.
    const bool allow_boost_k5 = (greq.sampling.temperature > 1e-6f && greq.sampling.top_k != 1);
    uint32_t max_spec_horizon = (use_mtp && max_step_tokens > 1) ? (max_step_tokens - 1) : 0U;
    // Clamp speculative horizon when approaching a hard thinking_budget_tokens boundary so
    // forcing </think> happens cleanly on an exact single-token step with zero state desync!
    if (max_spec_horizon > 0U && greq.thinking_budget_tokens > 0) {
      if (sl.in_thinking) {
        const int32_t think_rem =
            std::max<int32_t>(0, greq.thinking_budget_tokens - sl.thinking_tokens_generated);
        if (think_rem <= 1) {
          max_spec_horizon = 0U;
        } else {
          max_spec_horizon = std::min<uint32_t>(max_spec_horizon, static_cast<uint32_t>(think_rem - 1));
        }
      } else if (sl.thinking_tokens_generated < greq.thinking_budget_tokens) {
        // Guard the case where <think> is emitted mid-batch on a very small budget.
        const int32_t think_rem = greq.thinking_budget_tokens - sl.thinking_tokens_generated;
        max_spec_horizon = std::min<uint32_t>(max_spec_horizon, static_cast<uint32_t>(think_rem));
      }
    }

    // Incrementally sync Tier-1 per-slot suffix index with accepted context tokens (O(1)/tok).
    const bool suffix_spec_now = suffix_spec_runtime.load(std::memory_order_acquire);
    const bool suffix_burst_now = suffix_burst_runtime.load(std::memory_order_acquire);
    if (suffix_spec_now && use_mtp && sl.suffix_index.size() < sl.context.size()) {
      sl.suffix_index.append_batch(sl.context.data() + sl.suffix_index.size(),
                                   sl.context.size() - sl.suffix_index.size());
    }

    // Phase 2/3: Try zero-VRAM CPU SuffixDecoding (incl. high-order K=31/63 TC burst!) first.
    // Keep explicit-seed stochastic streams on baseline MTP so seeded RNG realizations stay exact.
    bool used_suffix = false;
    uint8_t suffix_tier = 0;
    std::vector<int32_t> draft_toks;
    draft_toks.reserve(static_cast<size_t>(kMaxBurstVerifyM));
    bool has_draft_dist = false;
    const bool suffix_eligible =
        (suffix_spec_now && use_mtp && max_spec_horizon >= 2U &&
         !(allow_boost_k5 && greq.explicit_seed));
    if (suffix_eligible) {
      std::array<int32_t, 16> stop_buf{};
      size_t stop_n = 0;
      for (int32_t sid_tok : model_cfg.eos_token_ids) {
        if (stop_n < stop_buf.size()) stop_buf[stop_n++] = sid_tok;
      }
      for (int32_t sid_tok : greq.stop_token_ids) {
        if (stop_n < stop_buf.size()) stop_buf[stop_n++] = sid_tok;
      }
      const uint32_t cap_cfg = suffix_burst_now
                                   ? std::min<uint32_t>(suffix_max_draft_unclamped, 63U)
                                   : std::min<uint32_t>(suffix_max_draft_unclamped, 15U);
      const int32_t max_suf_k = static_cast<int32_t>(std::min<uint32_t>(max_spec_horizon, cap_cfg));
      auto suf = suffix_drafter.draft(sl.suffix_index, sl.context.data(), sl.context.size(),
                                      max_suf_k, sl.suffix_feedback, stop_buf.data(), stop_n);
      sl.suffix_lookup_us_sum += suf.lookup_us;
      if (!suf.tokens.empty()) {
        used_suffix = true;
        suffix_tier = suf.tier;
        draft_toks = std::move(suf.tokens);
      }
    }

    uint32_t k_mtp = 0U;
    if (!used_suffix && max_spec_horizon > 0U) {
      const uint32_t adaptive_k = MtpScheduler::choose_adaptive_solo_k(
          slot_mtp_k, sl.decode_steps, sl.mtp_ema_acc, allow_boost_k5, sl.draft_ms, sl.verify_ms);
      k_mtp = std::min<uint32_t>(adaptive_k, max_spec_horizon);
    }

    const int32_t step_start_pos = static_cast<int32_t>(sl.context.size()) - 1;
    const int32_t mtp_cache_pos = sl.mtp_seq_len;
    const int32_t mtp_rope_base = (step_start_pos - 1) + sl.mrope_delta;

    // Pre-allocate physical blocks for full verify & draft window (shrink cleanly if pool is tight)
    uint32_t k_planned = used_suffix ? static_cast<uint32_t>(draft_toks.size()) : k_mtp;
    int32_t max_pos_needed =
        std::max(step_start_pos, mtp_cache_pos) + static_cast<int32_t>(k_planned) + 1;
    if (!ensure_and_sync_slot_blocks(sid, max_pos_needed)) {
      if (used_suffix) {
        for (size_t fallback_k : {size_t{31}, size_t{15}, size_t{7}}) {
          if (draft_toks.size() > fallback_k) {
            draft_toks.resize(fallback_k);
            k_planned = static_cast<uint32_t>(fallback_k);
            max_pos_needed =
                std::max(step_start_pos, mtp_cache_pos) + static_cast<int32_t>(k_planned) + 1;
            if (ensure_and_sync_slot_blocks(sid, max_pos_needed)) break;
          }
        }
      }
      if (!ensure_and_sync_slot_blocks(sid, max_pos_needed)) {
        if (k_planned > 0U) {
          used_suffix = false;
          draft_toks.clear();
          k_mtp = 0U;
          k_planned = 0U;
          max_pos_needed = std::max(step_start_pos, mtp_cache_pos) + 1;
        }
        if (!ensure_and_sync_slot_blocks(sid, max_pos_needed)) {
          // Pool exhausted -> emit finish-only sentinel (-1) so sl.last_tok is NEVER duplicated!
          emit_slot_token(sl, -1, true, "length", 0.0, 0.0, 0.0);
          complete_and_free_slot(sl, Status::ok());
          return Status::ok();
        }
      }
    }

    auto step_sp = greq.sampling;
    if (step_sp.temperature > 0.0f) {
      // Exact deterministic seed strictly from (base_seed, generated_count):
      // preserves bit-exact seed=12345 reproducibility across runs (A11)!
      step_sp.seed =
          greq.sampling.seed + static_cast<uint64_t>(sl.generated_count) * 0x9e3779b97f4a7c15ULL;
    }

    if (use_mtp && k_planned > 0U) {
      const auto t0 = std::chrono::steady_clock::now();
      Status saved = save_rollback_checkpoints(sid, sl.qsa_seq_len, sl.mtp_seq_len);
      if (!saved) return saved;
      if (do_time) {
        req_timing.mtp_save_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      }
    }

    // Open outer ArenaScopes before any ephemeral burst-verify allocations (0 MiB permanent VRAM!).
    // Destroyed automatically once forward_40_layers + verify + finalize_mtp_step complete.
    std::vector<int32_t> accepted;
    int32_t n_verify = 1;
    std::chrono::steady_clock::time_point draft_end;
    {
      ArenaScope burst_scope_0(gpus[0].arena);
      ArenaScope burst_scope_1(gpus[1].arena);

      int32_t* d_burst_dist_ids = nullptr;
      float* d_burst_dist_probs = nullptr;
      int32_t* d_burst_dist_lens = nullptr;
      TensorView d_burst_draft_in;
      TensorView d_burst_acc_out;

      if (used_suffix) {
        const size_t k_n = draft_toks.size();
        const bool is_burst_draft = (k_n + 1 > static_cast<size_t>(kMaxSoloVerifyM));
        // Lossless stochastic Leviathan rejection sampling for CPU suffix drafts:
        // p_draft(draft_toks[i]) = 1.0 (single-entry Dirac distribution) -> target accepts
        // draft_toks[i] with exact prob q_target(draft_toks[i]) and resamples from exact residual!
        if (step_sp.temperature > 1e-6f && step_sp.top_k != 1 && h_suffix_dist_stage.host_ptr) {
          auto& dev0 = gpus[0];
          int32_t* dist_ids_dst = dev0.dec.d_draft_dist_ids;
          float* dist_probs_dst = dev0.dec.d_draft_dist_probs;
          int32_t* dist_lens_dst = dev0.dec.d_draft_dist_lens;
          if (is_burst_draft) {
            d_burst_dist_ids = static_cast<int32_t*>(dev0.arena.alloc(
                k_n * static_cast<size_t>(kernels::ops::kMaxSamplingDistK) * sizeof(int32_t), 256));
            d_burst_dist_probs = static_cast<float*>(dev0.arena.alloc(
                k_n * static_cast<size_t>(kernels::ops::kMaxSamplingDistK) * sizeof(float), 256));
            d_burst_dist_lens =
                static_cast<int32_t*>(dev0.arena.alloc(k_n * sizeof(int32_t), 256));
            dist_ids_dst = d_burst_dist_ids;
            dist_probs_dst = d_burst_dist_probs;
            dist_lens_dst = d_burst_dist_lens;
          }
          if (dist_ids_dst && dist_probs_dst && dist_lens_dst) {
            auto* sd = static_cast<SuffixDraftDistStage*>(h_suffix_dist_stage.host_ptr);
            for (size_t i = 0; i < k_n; ++i) {
              sd->ids[i * static_cast<size_t>(kernels::ops::kMaxSamplingDistK)] = draft_toks[i];
              sd->probs[i * static_cast<size_t>(kernels::ops::kMaxSamplingDistK)] = 1.0f;
              sd->lens[i] = 1;
            }
            void* cs0 = dev0.compute_stream.native_handle();
            Status ust = cuda_memcpy_async(
                dist_ids_dst, sd->ids,
                k_n * static_cast<size_t>(kernels::ops::kMaxSamplingDistK) * sizeof(int32_t),
                MemorySpace::Device, MemorySpace::PinnedHost, cs0);
            if (!ust) return ust;
            ust = cuda_memcpy_async(
                dist_probs_dst, sd->probs,
                k_n * static_cast<size_t>(kernels::ops::kMaxSamplingDistK) * sizeof(float),
                MemorySpace::Device, MemorySpace::PinnedHost, cs0);
            if (!ust) return ust;
            ust = cuda_memcpy_async(dist_lens_dst, sd->lens, k_n * sizeof(int32_t),
                                    MemorySpace::Device, MemorySpace::PinnedHost, cs0);
            if (!ust) return ust;
            has_draft_dist = true;
          }
        }
      } else if (use_mtp && k_mtp > 0U) {
        const auto t0 = std::chrono::steady_clock::now();
        Status dst = run_mtp_draft_steps(sl, sl.last_tok, mtp_cache_pos, mtp_rope_base, k_mtp,
                                         step_sp, draft_toks, has_draft_dist);
        // A failed draft can already have advanced the MTP indexer tail.
        // Never continue the same slot with a partially written draft cache.
        if (!dst) return dst;
        if (do_time) {
          req_timing.mtp_draft_ms +=
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                  .count();
          req_timing.mtp_draft_steps += draft_toks.size();
        }
      }

      draft_end = std::chrono::steady_clock::now();
      n_verify = 1 + static_cast<int32_t>(draft_toks.size());
      const bool is_burst_verify = (n_verify > kMaxSoloVerifyM);
      if (n_verify > 1) {
        for (int32_t dt : draft_toks) sl.context.push_back(dt);
      }

      std::vector<int32_t> step_pos(static_cast<size_t>(n_verify) * 3ULL);
      for (int32_t i = 0; i < n_verify; ++i) {
        const int32_t p = step_start_pos + i + sl.mrope_delta;
        step_pos[static_cast<size_t>(i)] = p;
        step_pos[static_cast<size_t>(n_verify + i)] = p;
        step_pos[static_cast<size_t>(2 * n_verify + i)] = p;
      }

      const bool greedy_shards = (!use_mtp || n_verify > 1) && can_reduce_greedy_shards(step_sp);
      VerifyReplayBuffers burst_replay[2];
      TensorView verify_logits[2];
      TensorView verify_h39[2];
      if (is_burst_verify) {
        for (int g = 0; g < 2; ++g) {
          Status br_st = allocate_burst_replay(g, n_verify, burst_replay[g]);
          if (!br_st) return br_st;
          if (greedy_shards) {
            verify_logits[g] = gpus[static_cast<size_t>(g)].arena.alloc_tensor(
                {n_verify, static_cast<int64_t>(sizeof(kernels::ops::GreedyShard))}, DType::UINT8);
          } else {
            verify_logits[g] = gpus[static_cast<size_t>(g)].arena.alloc_tensor(
                {n_verify, model_cfg.vocab_size}, DType::BF16);
          }
          if (verify_logits[g].empty()) {
            return Status::error("GPU DeviceArena exhausted allocating burst verify logits");
          }
          verify_h39[g] = burst_replay[g].d_h39_verify;
        }
        if (!greedy_shards) {
          d_burst_draft_in =
              gpus[0].arena.alloc_tensor({static_cast<int64_t>(draft_toks.size())}, DType::INT32);
          d_burst_acc_out = gpus[0].arena.alloc_tensor({n_verify}, DType::INT32);
          if (d_burst_draft_in.empty() || d_burst_acc_out.empty()) {
            return Status::error("GPU DeviceArena exhausted allocating burst verify outputs");
          }
        }
      } else {
        verify_logits[0] = gpus[0].dec.d_logits.slice_dim0(0, n_verify);
        verify_logits[1] = gpus[1].dec.d_logits.slice_dim0(0, n_verify);
        verify_h39[0] = gpus[0].dec.d_h39_verify.slice_dim0(0, n_verify);
        verify_h39[1] = gpus[1].dec.d_h39_verify.slice_dim0(0, n_verify);
      }

      Status st = forward_40_layers(sid, sl.context.data(), static_cast<int32_t>(sl.context.size()),
                                    step_start_pos, n_verify, step_pos.data(),
                                    /*is_prefill=*/false, verify_logits, verify_h39, nullptr,
                                    nullptr, /*save_verify_replay=*/(n_verify > 1), greedy_shards,
                                    is_burst_verify ? burst_replay : nullptr);
      if (!st) return st;
      sl.decode_steps += 1;

      auto* h_stage_i32 = static_cast<int32_t*>(h_tok_out_stage.host_ptr);
      constexpr int32_t kDraftStageOff = 0;       // [0..63]
      constexpr int32_t kAccStageOff = 64;        // [64..127]
      constexpr int32_t kNumAccStageOff = 128;    // [128]
      constexpr int32_t kSingleTokStageOff = 129; // [129]
      const auto& sp = step_sp;

      accepted.reserve(static_cast<size_t>(n_verify));
      if (n_verify == 1) {
        const auto samp_t0 = std::chrono::steady_clock::now();
        if (greedy_shards) {
          accepted.push_back(kernels::ops::merge_greedy_shards(
              static_cast<const kernels::ops::GreedyShard*>(h_greedy_shards.host_ptr),
              model_cfg.vocab_size / 2, 1, frspec_active()));
        } else {
          auto& dev0 = gpus[0];
          st = apply_slot_penalties(sl, verify_logits[0], dev0.compute_stream.native_handle());
          if (!st) return st;
          TensorView tok_out_1 = dev0.dec.d_tok_out.slice_dim0(0, 1);
          st = kernels::ops::sample_tokens(verify_logits[0], sp, tok_out_1,
                                           dev0.compute_stream.native_handle(), dev0.d_full_perm);
          if (!st) return st;
          st = cuda_memcpy_async(h_stage_i32 + kSingleTokStageOff, tok_out_1.data, sizeof(int32_t),
                                 MemorySpace::PinnedHost, MemorySpace::Device,
                                 dev0.compute_stream.native_handle());
          if (!st) return st;
          st = dev0.compute_stream.synchronize();
          if (!st) return st;
          accepted.push_back(h_stage_i32[kSingleTokStageOff]);
        }
        sl.qsa_seq_len = step_start_pos + 1;
        if (do_time) {
          req_timing.sampling_ms +=
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - samp_t0)
                  .count();
        }
        TensorView d_h39_slot[2] = {gpus[0].dec.d_h39_for_slot(sid),
                                    gpus[1].dec.d_h39_for_slot(sid)};
        if (use_mtp) {
          const int32_t p3[3] = {mtp_rope_base, mtp_rope_base, mtp_rope_base};
          st = prefill_mtp_layer_chunk(sid, &sl.last_tok, mtp_cache_pos, 1, p3, d_h39_slot);
          if (!st) return st;
          sl.mtp_seq_len = mtp_cache_pos + 1;
          st = run_dual_gpu([&](int g) -> Status {
            return cuda_memcpy_async(
                d_h39_slot[g].data, verify_h39[g].data, d_h39_slot[g].nbytes(), MemorySpace::Device,
                MemorySpace::Device, gpus[static_cast<size_t>(g)].compute_stream.native_handle());
          });
          if (!st) return st;
        }
      } else {
        const auto ver_t0 = std::chrono::steady_clock::now();
        const int32_t k_drafts = static_cast<int32_t>(draft_toks.size());
        if (greedy_shards) {
          // Identical rule to mtp_accept_compare_kernel. Include the
          // first mismatch, or the bonus token if every draft matched.
          const auto* rows = static_cast<const kernels::ops::GreedyShard*>(h_greedy_shards.host_ptr);
          for (int32_t i = 0; i < n_verify; ++i) {
            const int32_t tok = kernels::ops::merge_greedy_shards(
                rows + i, model_cfg.vocab_size / 2, n_verify, frspec_active());
            accepted.push_back(tok);
            if (i == k_drafts || tok != draft_toks[static_cast<size_t>(i)]) break;
          }
        } else {
          auto& dev0 = gpus[0];
          void* cs0 = dev0.compute_stream.native_handle();
          st = apply_slot_penalties_verify(sl, verify_logits[0], draft_toks, cs0);
          if (!st) return st;
          std::memcpy(h_stage_i32 + kDraftStageOff, draft_toks.data(),
                      static_cast<size_t>(k_drafts) * sizeof(int32_t));
          TensorView d_draft =
              is_burst_verify ? d_burst_draft_in : dev0.dec.d_draft_in.slice_dim0(0, k_drafts);
          TensorView d_acc =
              is_burst_verify ? d_burst_acc_out : dev0.dec.d_acc_out.slice_dim0(0, n_verify);
          st = cuda_memcpy_async(d_draft.data, h_stage_i32 + kDraftStageOff,
                                 static_cast<size_t>(k_drafts) * sizeof(int32_t),
                                 MemorySpace::Device, MemorySpace::PinnedHost, cs0);
          if (!st) return st;
          if (has_draft_dist && sp.temperature > 1e-6f && sp.top_k != 1) {
            const int32_t* dist_ids =
                is_burst_verify ? d_burst_dist_ids : dev0.dec.d_draft_dist_ids;
            const float* dist_probs =
                is_burst_verify ? d_burst_dist_probs : dev0.dec.d_draft_dist_probs;
            const int32_t* dist_lens =
                is_burst_verify ? d_burst_dist_lens : dev0.dec.d_draft_dist_lens;
            st = kernels::ops::mtp_verify_tokens_rejection(
                verify_logits[0], d_draft, dist_ids, dist_probs, dist_lens, sp, d_acc,
                dev0.dec.d_num_acc_out, cs0, dev0.d_full_perm);
          } else {
            st = kernels::ops::mtp_verify_tokens(verify_logits[0], d_draft, sp, d_acc,
                                                 dev0.dec.d_num_acc_out, cs0, dev0.d_full_perm);
          }
          if (!st) return st;
          st = cuda_memcpy_async(h_stage_i32 + kNumAccStageOff, dev0.dec.d_num_acc_out.data,
                                 sizeof(int32_t), MemorySpace::PinnedHost, MemorySpace::Device,
                                 cs0);
          if (!st) return st;
          st = cuda_memcpy_async(h_stage_i32 + kAccStageOff, d_acc.data,
                                 static_cast<size_t>(n_verify) * sizeof(int32_t),
                                 MemorySpace::PinnedHost, MemorySpace::Device, cs0);
          if (!st) return st;
          st = dev0.compute_stream.synchronize();
          if (!st) return st;
          const int32_t count = std::clamp<int32_t>(h_stage_i32[kNumAccStageOff], 1, n_verify);
          accepted.assign(h_stage_i32 + kAccStageOff, h_stage_i32 + kAccStageOff + count);
        }
        if (do_time) {
          req_timing.mtp_verify_sample_ms +=
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ver_t0)
                  .count();
        }

        const int32_t h_num_acc = static_cast<int32_t>(accepted.size());
        const uint32_t accepted_drafts = static_cast<uint32_t>(h_num_acc - 1);
        mtp.record_acceptance(static_cast<uint32_t>(k_drafts), accepted_drafts);
        if (used_suffix) {
          sl.proposed_drafts += static_cast<uint64_t>(k_drafts);
          sl.accepted_drafts += static_cast<uint64_t>(accepted_drafts);
          sl.suffix_steps += 1;
          if (suffix_tier == 1) sl.suffix_tier1_steps += 1;
          else if (suffix_tier == 2) sl.suffix_tier2_steps += 1;
          sl.suffix_proposed += static_cast<uint64_t>(k_drafts);
          sl.suffix_accepted += static_cast<uint64_t>(accepted_drafts);
          if (k_drafts > SuffixDraftConfig::kMaxGraphDraft) {
            sl.suffix_burst_steps += 1;
            sl.suffix_burst_proposed += static_cast<uint64_t>(k_drafts);
            sl.suffix_burst_accepted += static_cast<uint64_t>(accepted_drafts);
          }
          sl.suffix_max_k_used =
              std::max<uint32_t>(sl.suffix_max_k_used, static_cast<uint32_t>(k_drafts));
          suffix_drafter.record_outcome(static_cast<uint32_t>(k_drafts), accepted_drafts,
                                        sl.suffix_feedback);
        } else {
          sl.record_drafts(static_cast<uint32_t>(k_drafts), accepted_drafts);
          sl.suffix_feedback.last_accepted_drafts = 0;
          sl.suffix_feedback.last_proposed_drafts = 0;
          sl.suffix_feedback.burst_streak = 0;
          if (sl.suffix_feedback.fail_streak > 0) sl.suffix_feedback.fail_streak -= 1;
        }

        sl.context.resize(static_cast<size_t>(step_start_pos + 1));

        std::vector<int32_t> mtp_sync_toks;
        mtp_sync_toks.reserve(static_cast<size_t>(h_num_acc));
        mtp_sync_toks.push_back(sl.last_tok);
        for (int32_t i = 0; i + 1 < h_num_acc; ++i) {
          mtp_sync_toks.push_back(accepted[static_cast<size_t>(i)]);
        }

        const auto fin_t0 = std::chrono::steady_clock::now();
        st = finalize_mtp_step(sid, step_start_pos, mtp_cache_pos, mtp_rope_base, h_num_acc,
                               n_verify, sl.mrope_delta, mtp_sync_toks.data(),
                               is_burst_verify ? burst_replay : nullptr);
        if (!st) return st;
        sl.qsa_seq_len = step_start_pos + h_num_acc;
        sl.mtp_seq_len = mtp_cache_pos + h_num_acc;
        if (do_time) {
          const double fin_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fin_t0)
                  .count();
          if (h_num_acc < n_verify) {
            req_timing.mtp_rollback_replay_ms += fin_ms;
            req_timing.mtp_rollbacks += 1;
          } else {
            req_timing.mtp_cache_sync_ms += fin_ms;
          }
        }
      }
    }

    const auto step_now = std::chrono::steady_clock::now();
    if (!used_suffix && !allow_boost_k5 && n_verify > 1 && sl.decode_steps > 2) {
      // Skip initial graph warm-up and bound later graph-capture outliers.
      auto update = [](double& estimate, double ms) {
        if (estimate == 0.0) estimate = ms;
        else estimate += 0.20 * (std::min(ms, 2.0 * estimate) - estimate);
      };
      using Millis = std::chrono::duration<double, std::milli>;
      update(sl.draft_ms, Millis(draft_end - step_wall_t0).count() / (n_verify - 1));
      update(sl.verify_ms, Millis(step_now - draft_end).count());
    }
    if (do_time) {
      req_timing.decode_total_wall_ms +=
          std::chrono::duration<double, std::milli>(step_now - step_wall_t0).count();
    }
    const double dec_sec = std::chrono::duration<double>(step_now - sl.first_tok_time).count();
    for (size_t i = 0; i < accepted.size(); ++i) {
      int32_t tok = accepted[i];
      apply_thinking_budget_override(sl, tok);
      sl.context.push_back(tok);
      sl.generated_tok_counts[tok] += 1;
      sl.last_tok = tok;
      sl.generated_count += 1;
      if (do_time) req_timing.generated_tokens += 1;
      const double cur_tps =
          (sl.generated_count > 1 && dec_sec > 1e-6)
              ? (static_cast<double>(sl.generated_count - 1) / dec_sec)
              : 0.0;
      const double cur_raw =
          (sl.decode_steps > 0 && dec_sec > 1e-6)
              ? (static_cast<double>(sl.decode_steps) / dec_sec)
              : cur_tps;
      const bool stop_now = is_stop_token(sl, tok) || sl.generated_count >= greq.max_new_tokens ||
                            sl.context.size() >= rt_cfg.max_context ||
                            (sl.req && sl.req->is_cancelled());
      emit_slot_token(sl, tok, stop_now, is_stop_token(sl, tok) ? "stop" : "length", cur_tps,
                      cur_tps, cur_raw);
      if (stop_now) {
        complete_and_free_slot(sl, Status::ok());
        return Status::ok();
      }
    }
    if (sl.generated_count <= 16 || sl.generated_count % 4 == 0) {
      update_slot_snapshot(sl);
    }
    if (sl.generated_count % 8 == 0) {
      publish_telemetry();
    }
    return Status::ok();
  }

  // =========================================================================
  // Batched MTP Speculative Decoding for B in {2, 3, 4} active slots!
  //   - ZERO permanent resident VRAM increase (all per-slot rollback backups
  //     and verify replay buffers live transiently inside DeviceArena via
  //     ArenaScope; b==0 reuses existing deltanet_backup_buf/ple_conv_backup_buf).
  //   - Slot-Major [B, L, ...] (L = K_batch + 1, M = B * L <= 12) unified 40-layer
  //     forward pass reads dense & MoE weights ONCE across all M tokens!
  //   - Exact lossless Leviathan rejection sampling + incremental penalties per slot.
  // =========================================================================
  struct BatchedMtpArenaBuffers {
    std::array<void*, kMaxBatchedMtpSlots> dn_backup{};
    std::array<void*, kMaxBatchedMtpSlots> ple_backup{};
    std::vector<std::array<void*, kMaxBatchedMtpSlots>> qsa_tail_bf16_bak;
    std::vector<std::array<void*, kMaxBatchedMtpSlots>> qsa_tail_pos_bak;

    std::vector<TensorView> verify_dn_qkv;
    std::vector<TensorView> verify_dn_z;
    std::vector<TensorView> verify_dn_a;
    std::vector<TensorView> verify_dn_b;
    TensorView verify_ple_hc_in;
    std::vector<TensorView> verify_qsa_idx_k;

    TensorView d_mtp_h_cur_b;    // [B, HC_DIM] BF16
    TensorView d_mtp_emb_b;      // [B, H] BF16
    TensorView d_mtp_hc_b;       // [B, HC_DIM] BF16
    TensorView d_mtp_emb_sync;   // [M, H] BF16
    TensorView d_mtp_hc_sync;    // [M, HC_DIM] BF16
    TensorView d_mtp_h_in_sync;  // [M, HC_DIM] BF16
    int32_t* d_fin_pos = nullptr;
    BatchedMtpDraftCtrl* d_bmtp_ctrl = nullptr;

    int32_t* d_draft_dist_ids = nullptr;    // [B * K * kMaxSamplingDistK]
    float* d_draft_dist_probs = nullptr;    // [B * K * kMaxSamplingDistK]
    int32_t* d_draft_dist_lens = nullptr;   // [B * K]
    int32_t* d_ver_draft = nullptr;         // [B * K]
    int32_t* d_ver_acc = nullptr;           // [B * L]
    int32_t* d_ver_num_acc = nullptr;       // [B]
  };

  bool allocate_batched_mtp_arena(int g,
                                  int32_t B,
                                  uint32_t k_batch,
                                  BatchedMtpArenaBuffers& out) {
    auto& dev = gpus[static_cast<size_t>(g)];
    const int32_t L = static_cast<int32_t>(k_batch) + 1;
    const int32_t M = B * L;
    const int32_t H = model_cfg.hidden_size;
    const int32_t HC_DIM = model_cfg.hc_stream_dim();
    const int32_t n_dn = static_cast<int32_t>(deltanet_layer_indices.size());
    const int32_t n_qsa_main = static_cast<int32_t>(qsa_layer_indices.size());
    const int32_t n_qsa_total = static_cast<int32_t>(dev.qsa_caches.size());
    const int32_t v_local = std::max<int32_t>(1, model_cfg.deltanet_num_v_heads / 2);
    const int32_t kd = model_cfg.deltanet_key_head_dim;
    const int32_t vd = model_cfg.deltanet_value_head_dim;
    const int32_t qkv_dim_local =
        ((model_cfg.deltanet_num_k_heads * kd) * 2 + model_cfg.deltanet_num_v_heads * vd) / 2;
    const int32_t z_dim_local = v_local * vd;
    const int32_t idx_hkv = model_cfg.qsa_indexer_kv_heads;
    const int32_t idx_hd = model_cfg.qsa_indexer_head_dim;

    // 1. Per-slot rollback checkpoints (b==0 reuses existing resident backup buffers -> 0 extra MiB!)
    for (int32_t b = 0; b < B; ++b) {
      if (b == 0) {
        out.dn_backup[0] = dev.deltanet_backup_buf;
        out.ple_backup[0] = dev.ple_conv_backup_buf;
      } else {
        out.dn_backup[static_cast<size_t>(b)] =
            dev.arena.alloc(dev.deltanet_single_slot_bytes, 256);
        out.ple_backup[static_cast<size_t>(b)] =
            dev.arena.alloc(dev.ple_conv_single_slot_bytes, 256);
      }
      if (!out.dn_backup[static_cast<size_t>(b)] || !out.ple_backup[static_cast<size_t>(b)]) {
        return false;
      }
    }
    out.qsa_tail_bf16_bak.resize(static_cast<size_t>(n_qsa_total));
    out.qsa_tail_pos_bak.resize(static_cast<size_t>(n_qsa_total));
    for (int32_t q = 0; q < n_qsa_total; ++q) {
      const auto& tb = dev.qsa_tail_backups[static_cast<size_t>(q)];
      out.qsa_tail_bf16_bak[static_cast<size_t>(q)][0] = tb.tail_bf16;
      out.qsa_tail_pos_bak[static_cast<size_t>(q)][0] = tb.tail_pos;
      for (int32_t b = 1; b < B; ++b) {
        out.qsa_tail_bf16_bak[static_cast<size_t>(q)][static_cast<size_t>(b)] =
            dev.arena.alloc(tb.tail_bf16_bytes, 256);
        out.qsa_tail_pos_bak[static_cast<size_t>(q)][static_cast<size_t>(b)] =
            dev.arena.alloc(tb.tail_pos_bytes, 256);
        if (!out.qsa_tail_bf16_bak[static_cast<size_t>(q)][static_cast<size_t>(b)] ||
            !out.qsa_tail_pos_bak[static_cast<size_t>(q)][static_cast<size_t>(b)]) {
          return false;
        }
      }
    }

    // 2. Verify replay cache for all M = B * L tokens (~4.46 MiB worst case B=4, K=2)
    out.verify_dn_qkv.resize(static_cast<size_t>(n_dn));
    out.verify_dn_z.resize(static_cast<size_t>(n_dn));
    out.verify_dn_a.resize(static_cast<size_t>(n_dn));
    out.verify_dn_b.resize(static_cast<size_t>(n_dn));
    for (int32_t i = 0; i < n_dn; ++i) {
      out.verify_dn_qkv[static_cast<size_t>(i)] =
          dev.arena.alloc_tensor({M, qkv_dim_local}, DType::BF16);
      out.verify_dn_z[static_cast<size_t>(i)] =
          dev.arena.alloc_tensor({M, z_dim_local}, DType::BF16);
      out.verify_dn_a[static_cast<size_t>(i)] =
          dev.arena.alloc_tensor({M, v_local}, DType::BF16);
      out.verify_dn_b[static_cast<size_t>(i)] =
          dev.arena.alloc_tensor({M, v_local}, DType::BF16);
      if (out.verify_dn_qkv[static_cast<size_t>(i)].empty() ||
          out.verify_dn_z[static_cast<size_t>(i)].empty() ||
          out.verify_dn_a[static_cast<size_t>(i)].empty() ||
          out.verify_dn_b[static_cast<size_t>(i)].empty()) {
        return false;
      }
    }
    out.verify_ple_hc_in = dev.arena.alloc_tensor({M, HC_DIM}, DType::BF16);
    if (out.verify_ple_hc_in.empty()) return false;
    out.verify_qsa_idx_k.resize(static_cast<size_t>(n_qsa_main));
    for (int32_t q = 0; q < n_qsa_main; ++q) {
      out.verify_qsa_idx_k[static_cast<size_t>(q)] =
          dev.arena.alloc_tensor({M, idx_hkv, idx_hd}, DType::BF16);
      if (out.verify_qsa_idx_k[static_cast<size_t>(q)].empty()) return false;
    }

    // 3. Batched MTP draft, sync & rejection-verify scratch (~0.6 MiB)
    out.d_mtp_h_cur_b = dev.arena.alloc_tensor({B, HC_DIM}, DType::BF16);
    out.d_mtp_emb_b = dev.arena.alloc_tensor({B, H}, DType::BF16);
    out.d_mtp_hc_b = dev.arena.alloc_tensor({B, HC_DIM}, DType::BF16);
    out.d_mtp_emb_sync = dev.arena.alloc_tensor({M, H}, DType::BF16);
    out.d_mtp_hc_sync = dev.arena.alloc_tensor({M, HC_DIM}, DType::BF16);
    out.d_mtp_h_in_sync = dev.arena.alloc_tensor({M, HC_DIM}, DType::BF16);
    out.d_fin_pos = static_cast<int32_t*>(dev.arena.alloc(
        static_cast<size_t>(BatchedMtpDraftCtrl::kMaxFinPosInts) * sizeof(int32_t), 256));
    out.d_bmtp_ctrl = static_cast<BatchedMtpDraftCtrl*>(
        dev.arena.alloc(sizeof(BatchedMtpDraftCtrl), 256));

    const size_t total_drafts = static_cast<size_t>(B) * static_cast<size_t>(k_batch);
    out.d_draft_dist_ids = static_cast<int32_t*>(dev.arena.alloc(
        total_drafts * static_cast<size_t>(kernels::ops::kMaxSamplingDistK) * sizeof(int32_t),
        256));
    out.d_draft_dist_probs = static_cast<float*>(dev.arena.alloc(
        total_drafts * static_cast<size_t>(kernels::ops::kMaxSamplingDistK) * sizeof(float), 256));
    out.d_draft_dist_lens = static_cast<int32_t*>(dev.arena.alloc(
        total_drafts * sizeof(int32_t), 256));
    out.d_ver_draft = static_cast<int32_t*>(dev.arena.alloc(
        static_cast<size_t>(kMaxBatchedMtpSlots * kMaxBatchedMtpK) * sizeof(int32_t), 256));
    out.d_ver_acc = static_cast<int32_t*>(dev.arena.alloc(
        static_cast<size_t>(kMaxBatchedMtpSlots * (kMaxBatchedMtpK + 1)) * sizeof(int32_t), 256));
    out.d_ver_num_acc = static_cast<int32_t*>(dev.arena.alloc(
        static_cast<size_t>(kMaxBatchedMtpSlots) * sizeof(int32_t), 256));

    if (out.d_mtp_h_cur_b.empty() || out.d_mtp_emb_b.empty() || out.d_mtp_hc_b.empty() ||
        out.d_mtp_emb_sync.empty() || out.d_mtp_hc_sync.empty() || out.d_mtp_h_in_sync.empty() ||
        !out.d_fin_pos || !out.d_bmtp_ctrl || !out.d_draft_dist_ids || !out.d_draft_dist_probs ||
        !out.d_draft_dist_lens || !out.d_ver_draft || !out.d_ver_acc || !out.d_ver_num_acc) {
      return false;
    }
    return true;
  }

  // Snapshot all B active slots' DeltaNet + PLE + all 11 QSA tails AND seed d_mtp_h_cur_b[b]!
  Status save_batched_rollback_checkpoints(const std::vector<int32_t>& active_ids,
                                           const BatchedMtpArenaBuffers bufs[2]) {
    const int32_t B = static_cast<int32_t>(active_ids.size());
    return run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      const auto& buf = bufs[g];
      void* cs = dev.compute_stream.native_handle();
      for (int32_t b = 0; b < B; ++b) {
        const int32_t sid = active_ids[static_cast<size_t>(b)];
        uint8_t* bak = static_cast<uint8_t*>(buf.dn_backup[static_cast<size_t>(b)]);
        for (size_t i = 0; i < dev.dn_ssm_pools.size(); ++i) {
          auto ssm = dev.dn_ssm_pools[i].slice_dim0(sid, 1);
          auto conv = dev.dn_conv_pools[i].slice_dim0(sid, 1);
          const size_t sb = ssm.nbytes();
          const size_t cb = conv.nbytes();
          const size_t stride = (sb + cb + 255ULL) & ~255ULL;
          Status st = cuda_memcpy_async(bak, ssm.data, sb, MemorySpace::Device,
                                        MemorySpace::Device, cs);
          if (!st) return st;
          st = cuda_memcpy_async(bak + sb, conv.data, cb, MemorySpace::Device,
                                 MemorySpace::Device, cs);
          if (!st) return st;
          bak += stride;
        }
        auto ple_s = dev.ple_slot_state(sid);
        Status st = cuda_memcpy_async(buf.ple_backup[static_cast<size_t>(b)], ple_s.data,
                                      ple_s.nbytes(), MemorySpace::Device, MemorySpace::Device, cs);
        if (!st) return st;
        auto h39_s = dev.dec.d_h39_for_slot(sid);
        auto h_cur_b = buf.d_mtp_h_cur_b.slice_dim0(b, 1);
        st = cuda_memcpy_async(h_cur_b.data, h39_s.data, h39_s.nbytes(), MemorySpace::Device,
                               MemorySpace::Device, cs);
        if (!st) return st;
        for (size_t q = 0; q < dev.qsa_caches.size(); ++q) {
          const auto& tb = dev.qsa_tail_backups[q];
          auto tail_s = dev.qsa_indexer_tails_pool[q].slice_dim0(sid, 1);
          st = cuda_memcpy_async(buf.qsa_tail_bf16_bak[q][static_cast<size_t>(b)], tail_s.data,
                                 tb.tail_bf16_bytes, MemorySpace::Device, MemorySpace::Device, cs);
          if (!st) return st;
          st = cuda_memcpy_async(buf.qsa_tail_pos_bak[q][static_cast<size_t>(b)],
                                 dev.qsa_indexer_tail_pos_pool[q] + sid * 3, tb.tail_pos_bytes,
                                 MemorySpace::Device, MemorySpace::Device, cs);
          if (!st) return st;
        }
      }
      return Status::ok();
    });
  }

  // Run K_batch chained batched MTP layer-10 draft steps across all B active slots simultaneously!
  //   - Zero-intermediate-sync UVA fast path when no slot has active penalties (1 host sync total!).
  //   - Exact incremental per-step penalty fallback when any slot has active penalties.
  Status run_batched_mtp_draft_steps(
      const std::vector<int32_t>& active_ids,
      uint32_t k_batch,
      const int32_t* mtp_cache_pos,
      const int32_t* mtp_rope_base,
      const std::array<kernels::ops::SamplingParams, kMaxBatchedMtpSlots>& step_sp,
      BatchedMtpArenaBuffers bufs[2],
      std::array<std::vector<int32_t>, kMaxBatchedMtpSlots>& out_draft_toks,
      std::array<bool, kMaxBatchedMtpSlots>& out_has_draft_dist) {
    const int32_t B = static_cast<int32_t>(active_ids.size());
    for (int32_t b = 0; b < B; ++b) {
      out_draft_toks[static_cast<size_t>(b)].clear();
      out_draft_toks[static_cast<size_t>(b)].reserve(k_batch);
      const auto& sp = step_sp[static_cast<size_t>(b)];
      out_has_draft_dist[static_cast<size_t>(b)] = (sp.temperature > 1e-6f && sp.top_k != 1);
    }

    const int32_t H = model_cfg.hidden_size;
    const size_t emb_row_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
    const int32_t mtp_qsa_idx = static_cast<int32_t>(gpus[0].qsa_caches.size()) - 1;
    const bool use_uva = (uva_embed_dev_ptr[0] != nullptr && uva_embed_dev_ptr[1] != nullptr);
    bool any_pen = false;
    for (int32_t b = 0; b < B; ++b) {
      if (has_active_penalties(step_sp[static_cast<size_t>(b)])) any_pen = true;
    }

    auto* ctrl = static_cast<BatchedMtpDraftCtrl*>(h_bmtp_ctrl_stage.host_ptr);
    *ctrl = BatchedMtpDraftCtrl{};
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = active_ids[static_cast<size_t>(b)];
      ctrl->tok_seq[b] = slots[static_cast<size_t>(sid)].last_tok;
    }
    for (uint32_t step = 0; step < k_batch; ++step) {
      int32_t* m = ctrl->step_metas + static_cast<size_t>(step) * static_cast<size_t>(4 * kMaxSlots);
      for (int32_t b = 0; b < B; ++b) {
        const int32_t sid = active_ids[static_cast<size_t>(b)];
        const int32_t cpos = mtp_cache_pos[b] + static_cast<int32_t>(step);
        m[b] = sid;
        m[1 * kMaxSlots + sid] = cpos;
        m[2 * kMaxSlots + sid] = cpos + 1;
        m[3 * kMaxSlots + sid] = mtp_rope_base[b] - mtp_cache_pos[b];

        const auto& sp = step_sp[static_cast<size_t>(b)];
        const bool stoch = (sp.temperature > 1e-6f && sp.top_k != 1);
        auto& sc = ctrl->samp[step * static_cast<uint32_t>(B) + static_cast<uint32_t>(b)];
        sc.temperature = stoch ? sp.temperature : 0.0f;
        sc.top_p = sp.top_p;
        sc.top_k = sp.top_k;
        sc.seed = (sp.seed + static_cast<uint64_t>(step) * 0x9e3779b97f4a7c15ULL) ^
                  0x517cc1b727220a95ULL;
      }
    }

    // Capture FR-Spec shortlist mode once on scheduler thread so both GPUs agree on AllGather width!
    const bool use_shortlist = frspec_shortlist_enabled();

    auto run_one_batched_mtp_layer = [&](int g, uint32_t step,
                                         const int32_t* h_step_meta) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      auto& buf = bufs[g];
      void* cs = dev.compute_stream.native_handle();
      const int8_t dev_id = static_cast<int8_t>(dev.device_id);
      void* ws = dev.dec.ws;
      const size_t ws_bytes = dev.dec.ws_bytes;

      TensorView d_x = TensorView::make_contiguous(dev.dec.d_x.data, {B, H}, DType::BF16,
                                                   MemorySpace::Device, dev_id);
      TensorView d_inj = TensorView::make_contiguous(dev.dec.d_inj.data, {B, model_cfg.hc_count},
                                                     DType::FP32, MemorySpace::Device, dev_id);
      TensorView d_partial = TensorView::make_contiguous(dev.dec.d_partial.data, {B, H},
                                                         DType::BF16, MemorySpace::Device, dev_id);
      TensorView d_topk_ids = TensorView::make_contiguous(
          dev.dec.d_topk_ids.data, {B, model_cfg.num_experts_per_tok}, DType::INT32,
          MemorySpace::Device, dev_id);
      TensorView d_topk_w = TensorView::make_contiguous(
          dev.dec.d_topk_w.data, {B, model_cfg.num_experts_per_tok}, DType::FP32,
          MemorySpace::Device, dev_id);
      const int32_t draft_vocab =
          use_shortlist ? frspec_vocab.draft_vocab_size : model_cfg.vocab_size;
      const int32_t local_vocab = draft_vocab / 2;
      const QuantLinearDesc& lm_w = use_shortlist ? dev.lm_head_draft : dev.lm_head;
      TensorView d_local_logits = TensorView::make_contiguous(
          dev.dec.d_local_logits.data, {B, local_vocab}, DType::BF16, MemorySpace::Device, dev_id);
      TensorView d_logits = TensorView::make_contiguous(
          dev.dec.d_logits.data, {B, draft_vocab}, DType::BF16, MemorySpace::Device,
          dev_id);

      Status s = kernels::ops::mtp_input_fuse_bf16(
          buf.d_mtp_emb_b, buf.d_mtp_h_cur_b, dev.mtp_weights.pre_fc_norm_embedding,
          dev.mtp_weights.pre_fc_norm_hidden, dev.mtp_weights.fc_embedding,
          dev.mtp_weights.fc_hidden, buf.d_mtp_hc_b, model_cfg.rms_norm_eps, ws, ws_bytes, cs);
      if (!s) return s;

      const auto& mlw = dev.mtp_weights.layer0;
      if (!mlw.attn_hc.hc_norm.empty()) {
        s = kernels::ops::hc_pre_mix_bf16(buf.d_mtp_hc_b, mlw.attn_hc, d_x, d_inj,
                                          model_cfg.rms_norm_eps, ws, ws_bytes, cs);
        if (!s) return s;
        s = run_qsa_attention_block_batched(g, mtp_qsa_idx, mlw, d_x, B, h_step_meta,
                                            h_step_meta + kMaxSlots, d_partial, ws, ws_bytes,
                                            /*graph_capture_mode=*/false);
        if (!s) return s;
        s = comm.all_reduce_hc_inject_pre_mix_bf16(
            dev.device_id, d_partial.data, d_inj.data, buf.d_mtp_hc_b.data, mlw.mlp_hc,
            model_cfg.rms_norm_eps, d_x, d_inj, B, ws, ws_bytes, cs);
        if (!s) return s;

        s = kernels::ops::moe_router_topk_bf16(d_x, mlw.moe.router_weight, d_topk_ids, d_topk_w,
                                               model_cfg.num_experts_per_tok,
                                               model_cfg.norm_topk_prob, cs, ws, ws_bytes,
                                               mlw.moe.shared_gate_up.qweight);
        if (!s) return s;
        s = kernels::moe::marlin_moe_decode_fused(d_x, mlw.moe, d_topk_ids, d_topk_w, d_partial,
                                                  ws, ws_bytes, cs);
        if (!s) return s;
        s = comm.all_reduce_hc_inject_pre_mix_bf16(
            dev.device_id, d_partial.data, d_inj.data, buf.d_mtp_hc_b.data,
            dev.mtp_weights.hc_mixer, model_cfg.rms_norm_eps, d_x, TensorView{}, B, ws, ws_bytes,
            cs);
        if (!s) return s;
        s = cuda_memcpy_async(buf.d_mtp_h_cur_b.data, buf.d_mtp_hc_b.data,
                              buf.d_mtp_h_cur_b.nbytes(), MemorySpace::Device,
                              MemorySpace::Device, cs);
        if (!s) return s;
      } else {
        s = cuda_memcpy_async(buf.d_mtp_h_cur_b.data, buf.d_mtp_hc_b.data,
                              buf.d_mtp_h_cur_b.nbytes(), MemorySpace::Device,
                              MemorySpace::Device, cs);
        if (!s) return s;
        s = kernels::ops::hc_final_mix_bf16(buf.d_mtp_hc_b, dev.mtp_weights.hc_mixer, d_x,
                                            model_cfg.rms_norm_eps, ws, ws_bytes, cs);
        if (!s) return s;
      }

      s = kernels::ops::quant_linear_bf16(d_x, lm_w, d_local_logits, false, ws, ws_bytes,
                                          cs);
      if (!s) return s;
      const size_t local_row_bytes = static_cast<size_t>(local_vocab) * sizeof(uint16_t);
      const size_t full_row_bytes = static_cast<size_t>(draft_vocab) * sizeof(uint16_t);
      for (int32_t b = 0; b < B; ++b) {
        const uint8_t* src_row = static_cast<const uint8_t*>(d_local_logits.data) +
                                 static_cast<size_t>(b) * local_row_bytes;
        uint8_t* dst_row =
            static_cast<uint8_t*>(d_logits.data) + static_cast<size_t>(b) * full_row_bytes;
        s = comm.all_gather_bf16(dev.device_id, src_row, dst_row,
                                 static_cast<size_t>(local_vocab), cs);
        if (!s) return s;
      }
      (void)step;
      return Status::ok();
    };

    auto* h_stage_i32 = static_cast<int32_t*>(h_tok_out_stage.host_ptr);

    if (use_uva && !any_pen) {
      // Zero-intermediate-sync UVA fast path: ALL k_batch steps execute in ONE run_dual_gpu!
      Status st = run_dual_gpu([&](int g) -> Status {
        auto& dev = gpus[static_cast<size_t>(g)];
        auto& buf = bufs[g];
        void* cs = dev.compute_stream.native_handle();
        const void* uva_emb = uva_embed_dev_ptr[static_cast<size_t>(g)];
        const int8_t dev_id = static_cast<int8_t>(dev.device_id);

        Status s = cuda_memcpy_async(buf.d_bmtp_ctrl, h_bmtp_ctrl_stage.host_ptr,
                                     sizeof(BatchedMtpDraftCtrl), MemorySpace::Device,
                                     MemorySpace::PinnedHost, cs);
        if (!s) return s;
        s = memset_device_zero(dev.device_id, buf.d_draft_dist_lens,
                               static_cast<size_t>(B) * static_cast<size_t>(k_batch) *
                                   sizeof(int32_t),
                               cs);
        if (!s) return s;

        const int32_t draft_vocab =
            use_shortlist ? frspec_vocab.draft_vocab_size : model_cfg.vocab_size;
        const int32_t* d_draft_map = use_shortlist ? dev.d_draft_perm : dev.d_full_perm;
        TensorView d_logits = TensorView::make_contiguous(
            dev.dec.d_logits.data, {B, draft_vocab}, DType::BF16, MemorySpace::Device,
            dev_id);

        for (uint32_t step = 0; step < k_batch; ++step) {
          const int32_t* h_meta =
              ctrl->step_metas + static_cast<size_t>(step) * static_cast<size_t>(4 * kMaxSlots);
          const int32_t* d_meta_src =
              buf.d_bmtp_ctrl->step_metas +
              static_cast<size_t>(step) * static_cast<size_t>(4 * kMaxSlots);
          s = cuda_memcpy_async(dev.dec.d_batched_meta, d_meta_src,
                                static_cast<size_t>(4 * kMaxSlots) * sizeof(int32_t),
                                MemorySpace::Device, MemorySpace::Device, cs);
          if (!s) return s;

          for (int32_t b = 0; b < B; ++b) {
            TensorView emb_b = buf.d_mtp_emb_b.slice_dim0(b, 1);
            s = kernels::ops::gather_embed_from_uva_bf16(
                &buf.d_bmtp_ctrl->tok_seq[step * static_cast<uint32_t>(B) + static_cast<uint32_t>(b)],
                uva_emb, embed_vocab_size, H, emb_b, cs);
            if (!s) return s;
          }

          s = run_one_batched_mtp_layer(g, step, h_meta);
          if (!s) return s;

          // Identical deterministic sampling on BOTH GPUs -> identical next draft tokens, 0 sync!
          for (int32_t b = 0; b < B; ++b) {
            const size_t dist_slot = static_cast<size_t>(b) * static_cast<size_t>(k_batch) +
                                     static_cast<size_t>(step);
            int32_t* dist_ids = (g == 0) ? (buf.d_draft_dist_ids +
                                            dist_slot * kernels::ops::kMaxSamplingDistK)
                                         : nullptr;
            float* dist_probs = (g == 0) ? (buf.d_draft_dist_probs +
                                            dist_slot * kernels::ops::kMaxSamplingDistK)
                                         : nullptr;
            int32_t* dist_len = (g == 0) ? (buf.d_draft_dist_lens + dist_slot) : nullptr;
            const size_t ctrl_idx =
                static_cast<size_t>(step) * static_cast<size_t>(B) + static_cast<size_t>(b);
            s = kernels::ops::sample_token_device_ctrl(
                d_logits.slice_dim0(b, 1), &buf.d_bmtp_ctrl->samp[ctrl_idx],
                &buf.d_bmtp_ctrl->tok_seq[(step + 1) * static_cast<uint32_t>(B) +
                                          static_cast<uint32_t>(b)],
                dist_ids, dist_probs, dist_len, cs, d_draft_map);
            if (!s) return s;
          }
        }

        if (g == 0) {
          s = cuda_memcpy_async(h_stage_i32, &buf.d_bmtp_ctrl->tok_seq[B],
                                static_cast<size_t>(k_batch) * static_cast<size_t>(B) *
                                    sizeof(int32_t),
                                MemorySpace::PinnedHost, MemorySpace::Device, cs);
          if (!s) return s;
        }
        return dev.compute_stream.synchronize();
      });
      if (!st) return st;

      for (uint32_t step = 0; step < k_batch; ++step) {
        for (int32_t b = 0; b < B; ++b) {
          out_draft_toks[static_cast<size_t>(b)].push_back(
              h_stage_i32[step * static_cast<uint32_t>(B) + static_cast<uint32_t>(b)]);
        }
      }
      return Status::ok();
    }

    // Incremental per-step fallback (active penalties on >=1 slot OR UVA unavailable)
    Status prep_st = run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      auto& buf = bufs[g];
      void* cs = dev.compute_stream.native_handle();
      Status s = cuda_memcpy_async(buf.d_bmtp_ctrl, h_bmtp_ctrl_stage.host_ptr,
                                   sizeof(BatchedMtpDraftCtrl), MemorySpace::Device,
                                   MemorySpace::PinnedHost, cs);
      if (!s) return s;
      return memset_device_zero(dev.device_id, buf.d_draft_dist_lens,
                                static_cast<size_t>(B) * static_cast<size_t>(k_batch) *
                                    sizeof(int32_t),
                                cs);
    });
    if (!prep_st) return prep_st;

    struct TempBatchedDraftGuard {
      ModelRunner::Impl* self;
      std::vector<std::pair<int32_t, int32_t>> added;  // (slot_id, tok_id)
      ~TempBatchedDraftGuard() {
        for (const auto& kv : added) {
          auto& cnts = self->slots[static_cast<size_t>(kv.first)].generated_tok_counts;
          auto it = cnts.find(kv.second);
          if (it != cnts.end()) {
            if (it->second <= 1) cnts.erase(it);
            else it->second -= 1;
          }
        }
      }
    } guard{this, {}};

    std::array<int32_t, kMaxBatchedMtpSlots> cur_toks{};
    for (int32_t b = 0; b < B; ++b) cur_toks[static_cast<size_t>(b)] = ctrl->tok_seq[b];

    for (uint32_t step = 0; step < k_batch; ++step) {
      auto* emb_dst = static_cast<uint16_t*>(h_hc_stage.host_ptr);
      for (int32_t b = 0; b < B; ++b) {
        const int32_t tid = cur_toks[static_cast<size_t>(b)];
        if (embed_table_bf16 && tid >= 0 && tid < embed_vocab_size) {
          std::memcpy(emb_dst + static_cast<size_t>(b) * static_cast<size_t>(H),
                      embed_table_bf16 + static_cast<size_t>(tid) * static_cast<size_t>(H),
                      emb_row_bytes);
        } else {
          std::memset(emb_dst + static_cast<size_t>(b) * static_cast<size_t>(H), 0, emb_row_bytes);
        }
      }
      const int32_t* h_meta =
          ctrl->step_metas + static_cast<size_t>(step) * static_cast<size_t>(4 * kMaxSlots);

      Status st = run_dual_gpu([&](int g) -> Status {
        auto& dev = gpus[static_cast<size_t>(g)];
        auto& buf = bufs[g];
        void* cs = dev.compute_stream.native_handle();
        const int8_t dev_id = static_cast<int8_t>(dev.device_id);

        const int32_t* d_meta_src =
            buf.d_bmtp_ctrl->step_metas +
            static_cast<size_t>(step) * static_cast<size_t>(4 * kMaxSlots);
        Status s = cuda_memcpy_async(dev.dec.d_batched_meta, d_meta_src,
                                     static_cast<size_t>(4 * kMaxSlots) * sizeof(int32_t),
                                     MemorySpace::Device, MemorySpace::Device, cs);
        if (!s) return s;
        s = cuda_memcpy_async(buf.d_mtp_emb_b.data, h_hc_stage.host_ptr, buf.d_mtp_emb_b.nbytes(),
                              MemorySpace::Device, MemorySpace::PinnedHost, cs);
        if (!s) return s;

        s = run_one_batched_mtp_layer(g, step, h_meta);
        if (!s) return s;

        if (g == 0) {
          const int32_t draft_vocab =
              use_shortlist ? frspec_vocab.draft_vocab_size : model_cfg.vocab_size;
          const int32_t* d_draft_map = use_shortlist ? dev.d_draft_perm : dev.d_full_perm;
          TensorView d_logits = TensorView::make_contiguous(
              dev.dec.d_logits.data, {B, draft_vocab}, DType::BF16, MemorySpace::Device,
              dev_id);
          bool pen_stage_busy = false;
          for (int32_t b = 0; b < B; ++b) {
            auto& sl = slots[static_cast<size_t>(active_ids[static_cast<size_t>(b)])];
            if (has_active_penalties(step_sp[static_cast<size_t>(b)])) {
              if (pen_stage_busy) {
                s = dev.compute_stream.synchronize();
                if (!s) return s;
              }
              s = apply_slot_penalties(sl, d_logits.slice_dim0(b, 1), cs, use_shortlist);
              if (!s) return s;
              pen_stage_busy = true;
            }
          }
          for (int32_t b = 0; b < B; ++b) {
            const size_t dist_slot = static_cast<size_t>(b) * static_cast<size_t>(k_batch) +
                                     static_cast<size_t>(step);
            const size_t ctrl_idx =
                static_cast<size_t>(step) * static_cast<size_t>(B) + static_cast<size_t>(b);
            s = kernels::ops::sample_token_device_ctrl(
                d_logits.slice_dim0(b, 1), &buf.d_bmtp_ctrl->samp[ctrl_idx],
                &buf.d_bmtp_ctrl->tok_seq[(step + 1) * static_cast<uint32_t>(B) +
                                          static_cast<uint32_t>(b)],
                buf.d_draft_dist_ids + dist_slot * kernels::ops::kMaxSamplingDistK,
                buf.d_draft_dist_probs + dist_slot * kernels::ops::kMaxSamplingDistK,
                buf.d_draft_dist_lens + dist_slot, cs, d_draft_map);
            if (!s) return s;
          }
          s = cuda_memcpy_async(h_stage_i32,
                                &buf.d_bmtp_ctrl->tok_seq[(step + 1) * static_cast<uint32_t>(B)],
                                static_cast<size_t>(B) * sizeof(int32_t), MemorySpace::PinnedHost,
                                MemorySpace::Device, cs);
          if (!s) return s;
        }
        return dev.compute_stream.synchronize();
      });
      if (!st) return st;

      for (int32_t b = 0; b < B; ++b) {
        const int32_t next_tok = h_stage_i32[b];
        out_draft_toks[static_cast<size_t>(b)].push_back(next_tok);
        cur_toks[static_cast<size_t>(b)] = next_tok;
        if (has_active_penalties(step_sp[static_cast<size_t>(b)])) {
          const int32_t sid = active_ids[static_cast<size_t>(b)];
          slots[static_cast<size_t>(sid)].generated_tok_counts[next_tok] += 1;
          guard.added.push_back({sid, next_tok});
        }
      }
    }
    return Status::ok();
  }

  // Batched MTP QSA Attention Block (Slot-Major [B, L, ...], M = B * L <= 12):
  //   - Batched Q/K/V/index_qk/O projections across all M tokens (weights read ONCE!).
  //   - Unified batched kv_tier_prepare_write_slots_paged & archive across all B slots.
  //   - Direct-UVA Cold-KV zero-host-sync fast path (skips host sync + CPU dedup!).
  //   - Per-slot causal multi-query qsa_sparse_decode_attn (num_q = L, TC + Split-KV).
  Status run_qsa_attention_block_batched_mtp(int g,
                                             int32_t qsa_idx,
                                             const LayerDeviceWeights& lw,
                                             const TensorView& d_x,
                                             const int32_t* d_pos_packed,
                                             int32_t B,
                                             int32_t L,
                                             const int32_t* active_ids,
                                             const int32_t* step_start_pos,
                                             TensorView& d_idx_k_replay,
                                             TensorView& d_partial,
                                             void* ws,
                                             size_t ws_bytes) {
    auto& dev = gpus[static_cast<size_t>(g)];
    void* cs = dev.compute_stream.native_handle();
    void* xs = dev.copy_stream.native_handle();
    const int8_t dev_id = static_cast<int8_t>(dev.device_id);
    const int32_t M = B * L;
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);

    auto& base_cache = dev.qsa_caches[static_cast<size_t>(qsa_idx)];
    const bool direct_uva = is_tiered && has_cold_uva(base_cache);

    const int32_t qsa_hq_local = model_cfg.qsa_num_attention_heads / 2;   // 8
    const int32_t qsa_hkv_local = model_cfg.qsa_num_key_value_heads / 2;  // 1
    const int32_t qsa_hd = model_cfg.qsa_head_dim;                        // 256
    const float qsa_scale = 1.0f / std::sqrt(static_cast<float>(qsa_hd));
    const int32_t idx_hq = model_cfg.qsa_indexer_n_heads;                 // 4
    const int32_t idx_hkv = model_cfg.qsa_indexer_kv_heads;               // 1
    const int32_t idx_hd = model_cfg.qsa_indexer_head_dim;                // 128

    TensorView d_qgate = TensorView::make_contiguous(
        dev.dec.d_qgate.data, {M, qsa_hq_local, 2 * qsa_hd}, DType::BF16, MemorySpace::Device,
        dev_id);
    TensorView d_q = TensorView::make_contiguous(
        dev.dec.d_q.data, {M, qsa_hq_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_gate = TensorView::make_contiguous(
        dev.dec.d_gate.data, {M, qsa_hq_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_k = TensorView::make_contiguous(
        dev.dec.d_k.data, {M, qsa_hkv_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_v = TensorView::make_contiguous(
        dev.dec.d_v.data, {M, qsa_hkv_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_idx_qk = TensorView::make_contiguous(
        dev.dec.d_idx_qk.data, {M, (idx_hq + idx_hkv) * idx_hd}, DType::BF16, MemorySpace::Device,
        dev_id);
    TensorView d_idx_q = TensorView::make_contiguous(
        dev.dec.d_idx_q.data, {M, idx_hq, idx_hd}, DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_attn_out = TensorView::make_contiguous(
        dev.dec.d_attn_out.data, {M, qsa_hq_local, qsa_hd}, DType::BF16, MemorySpace::Device,
        dev_id);

    // 1. Batched projections + Q/K/IdxQ RMSNorm across all M = B * L tokens!
    Status st = kernels::ops::quant_linear_bf16(d_x, lw.qsa_q_proj, d_qgate, false, ws, ws_bytes,
                                                cs);
    if (!st) return st;
    st = kernels::ops::qsa_split_q_gate_bf16(d_qgate, d_q, d_gate, cs);
    if (!st) return st;
    st = kernels::ops::quant_linear_bf16(d_x, lw.qsa_k_proj, d_k, false, ws, ws_bytes, cs);
    if (!st) return st;
    st = kernels::ops::quant_linear_bf16(d_x, lw.qsa_v_proj, d_v, false, ws, ws_bytes, cs);
    if (!st) return st;
    st = kernels::ops::quant_linear_bf16(d_x, lw.qsa_index_qk_proj, d_idx_qk, false, ws, ws_bytes,
                                         cs);
    if (!st) return st;

    const size_t q_row_bytes = static_cast<size_t>(idx_hq * idx_hd) * sizeof(uint16_t);
    const size_t k_row_bytes = static_cast<size_t>(idx_hkv * idx_hd) * sizeof(uint16_t);
    const size_t qk_pitch = q_row_bytes + k_row_bytes;
    st = memcpy_2d_device_async(d_idx_q.data, q_row_bytes, d_idx_qk.data, qk_pitch, q_row_bytes,
                                static_cast<size_t>(M), dev.device_id, cs);
    if (!st) return st;
    st = memcpy_2d_device_async(d_idx_k_replay.data, k_row_bytes,
                                static_cast<const uint8_t*>(d_idx_qk.data) + q_row_bytes, qk_pitch,
                                k_row_bytes, static_cast<size_t>(M), dev.device_id, cs);
    if (!st) return st;

    st = kernels::ops::qsa_norm_mrope_bf16(
        d_q, d_k, d_idx_q, lw.qsa_q_norm, lw.qsa_k_norm, lw.qsa_idx_q_norm,
        {d_pos_packed, L}, model_cfg, cs);
    if (!st) return st;

    // Compress indexer keys at each slot's own causal positions.
    std::array<kernels::qsa::QsaLayerCacheView, kMaxBatchedMtpSlots> slot_caches;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = active_ids[b];
      const int32_t sp = step_start_pos[b];
      slot_caches[static_cast<size_t>(b)] =
          dev.make_slot_qsa_view(qsa_idx, sid, sp, max_blocks_per_slot, is_tiered);

      TensorView d_pos_b = TensorView::make_contiguous(
          const_cast<int32_t*>(d_pos_packed + static_cast<size_t>(b) * 3ULL * static_cast<size_t>(L)),
          {3, L}, DType::INT32, MemorySpace::Device, dev_id);
      TensorView d_idx_k_b = TensorView::make_contiguous(
          static_cast<uint8_t*>(d_idx_k_replay.data) + static_cast<size_t>(b * L) * k_row_bytes,
          {1, L, idx_hkv, idx_hd}, DType::BF16, MemorySpace::Device, dev_id);

      st = kernels::qsa::qsa_indexer_compress_k_bf16(
          d_idx_k_b, lw.qsa_idx_k_norm, d_pos_b, model_cfg.rope_theta, model_cfg.mrope_section,
          model_cfg.rms_norm_eps, slot_caches[static_cast<size_t>(b)], sp, cs);
      if (!st) return st;
    }

    // 3. Unified Tiered KV write-slot preparation across ALL B slots (prevents cross-slot eviction!)
    std::vector<int32_t> write_phys_ids;
    std::vector<int32_t> assigned_slots;
    if (is_tiered) {
      if (dev.kv_copy_ev_recorded) {
        dev.kv_copy_ev.wait_on(dev.compute_stream);
      }
      const int32_t blk_sz = std::max<int32_t>(1, base_cache.block_size);
      std::vector<host::KvPagedBlockRef> refs;
      refs.reserve(static_cast<size_t>(B * 2));
      write_phys_ids.reserve(static_cast<size_t>(B * 2));
      for (int32_t b = 0; b < B; ++b) {
        const int32_t sid = active_ids[b];
        const int32_t sp = step_start_pos[b];
        const int32_t first_blk = sp / blk_sz;
        const int32_t last_blk = (sp + L - 1) / blk_sz;
        for (int32_t lb = first_blk; lb <= last_blk; ++lb) {
          const int32_t phys = block_allocator.get_phys(sid, lb);
          refs.push_back({sid, lb, phys, (lb == first_blk && (sp % blk_sz) != 0)});
          write_phys_ids.push_back(phys);
        }
      }
      bool any_evicted = false;
      st = host::kv_tier_prepare_write_slots_paged(
          kv_tier, g, qsa_idx, refs.data(), static_cast<int32_t>(refs.size()),
          dev.d_layer_block_tables[static_cast<size_t>(qsa_idx)], max_blocks_per_slot,
          base_cache.k_pool.data, base_cache.v_pool.data,
          base_cache.k_scales.empty() ? nullptr : base_cache.k_scales.data,
          base_cache.v_scales.empty() ? nullptr : base_cache.v_scales.data, cs, assigned_slots,
          any_evicted);
      if (!st) return st;
      if (direct_uva && any_evicted) {
        st = host::kv_tier_sync_archive_to_compute(kv_tier, g, qsa_idx, xs, cs);
        if (!st) return st;
      }
    }

    // 4. Per-slot KV append (L tokens each) + unified archive
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sp = step_start_pos[b];
      TensorView d_k_b = d_k.slice_dim0(b * L, L);
      TensorView d_v_b = d_v.slice_dim0(b * L, L);
      TensorView d_idx_k_b = TensorView::make_contiguous(
          static_cast<uint8_t*>(d_idx_k_replay.data) + static_cast<size_t>(b * L) * k_row_bytes,
          {1, L, idx_hkv, idx_hd}, DType::BF16, MemorySpace::Device, dev_id);
      auto& cb = slot_caches[static_cast<size_t>(b)];
      st = kernels::qsa::qsa_kv_append(d_k_b, d_v_b, d_idx_k_b, cb, sp, cs);
      if (!st) return st;
      cb.seq_len = std::max(cb.seq_len, sp + L);
      cb.indexer_tail_len = cb.seq_len % cb.block_size;
    }

    if (is_tiered) {
      dev.kv_write_ev.record(dev.compute_stream);
      dev.kv_write_ev.wait_on(dev.copy_stream);
      st = host::kv_tier_archive_blocks_paged(
          kv_tier, g, qsa_idx, write_phys_ids.data(), assigned_slots.data(),
          static_cast<int32_t>(write_phys_ids.size()), base_cache.k_pool.data,
          base_cache.v_pool.data,
          base_cache.k_scales.empty() ? nullptr : base_cache.k_scales.data,
          base_cache.v_scales.empty() ? nullptr : base_cache.v_scales.data, xs);
      if (!st) return st;
      dev.kv_copy_ev.record(dev.copy_stream);
      dev.kv_copy_ev_recorded = true;
    }

    // 5. Per-slot Top-512 Indexer Selection
    TensorView d_sel = TensorView::make_contiguous(
        dev.dec.d_sel.data, {M, model_cfg.qsa_top_k_blocks}, DType::INT32, MemorySpace::Device,
        dev_id);
    TensorView d_miss;
    TensorView d_miss_cnt;
    if (is_tiered && !direct_uva) {
      d_miss = TensorView::make_contiguous(dev.dec.d_miss.data, {M, model_cfg.qsa_top_k_blocks},
                                           DType::INT32, MemorySpace::Device, dev_id);
      d_miss_cnt = TensorView::make_contiguous(dev.dec.d_miss_cnt.data, {M}, DType::INT32,
                                               MemorySpace::Device, dev_id);
    }

    for (int32_t b = 0; b < B; ++b) {
      TensorView d_idx_q_b = d_idx_q.slice_dim0(b * L, L);
      TensorView d_sel_b = d_sel.slice_dim0(b * L, L);
      TensorView d_miss_b = d_miss.empty() ? TensorView{} : d_miss.slice_dim0(b * L, L);
      TensorView d_miss_cnt_b =
          d_miss_cnt.empty() ? TensorView{} : d_miss_cnt.slice_dim0(b * L, L);
      st = kernels::qsa::qsa_indexer_topk(d_idx_q_b, slot_caches[static_cast<size_t>(b)], d_sel_b,
                                          d_miss_b, d_miss_cnt_b, ws, ws_bytes, cs);
      if (!st) return st;
    }

    // 6. Tiered cold-KV miss resolution (completely skipped on Direct-UVA Cold-KV!)
    const size_t out_row_bytes =
        static_cast<size_t>(qsa_hq_local) * static_cast<size_t>(qsa_hd) * sizeof(uint16_t);
    bool subbatched_done = false;
    if (is_tiered) {
      if (direct_uva || !host::kv_tier_has_evictions(kv_tier, g, qsa_idx)) {
        host::kv_tier_record_hot_hit(kv_tier, B);
      } else {
        std::vector<int32_t> h_mc(static_cast<size_t>(M), 0);
        st = cuda_memcpy_async(h_mc.data(), d_miss_cnt.data,
                               static_cast<size_t>(M) * sizeof(int32_t), MemorySpace::Host,
                               MemorySpace::Device, cs);
        if (!st) return st;
        st = dev.compute_stream.synchronize();
        if (!st) return st;
        int32_t max_row_miss = 0;
        for (int32_t mc : h_mc) max_row_miss = std::max(max_row_miss, mc);
        if (max_row_miss > 0) {
          const size_t total_sel =
              static_cast<size_t>(M) * static_cast<size_t>(model_cfg.qsa_top_k_blocks);
          const bool use_pinned_sel =
              (dev.h_miss_stage.host_ptr != nullptr && dev.h_sel_stage.host_ptr != nullptr &&
               total_sel <= dev.miss_stage_elems);
          std::vector<int32_t> all_misses_fb, all_sel_fb;
          int32_t* all_misses_ptr = nullptr;
          int32_t* all_sel_ptr = nullptr;
          MemorySpace sel_space = MemorySpace::Host;
          if (use_pinned_sel) {
            all_misses_ptr = static_cast<int32_t*>(dev.h_miss_stage.host_ptr);
            all_sel_ptr = static_cast<int32_t*>(dev.h_sel_stage.host_ptr);
            sel_space = MemorySpace::PinnedHost;
          } else {
            all_misses_fb.assign(total_sel, -1);
            all_sel_fb.assign(total_sel, -1);
            all_misses_ptr = all_misses_fb.data();
            all_sel_ptr = all_sel_fb.data();
          }
          st = cuda_memcpy_async(all_misses_ptr, d_miss.data, total_sel * sizeof(int32_t),
                                 sel_space, MemorySpace::Device, xs);
          if (!st) return st;
          st = cuda_memcpy_async(all_sel_ptr, d_sel.data, total_sel * sizeof(int32_t), sel_space,
                                 MemorySpace::Device, xs);
          if (!st) return st;
          st = dev.copy_stream.synchronize();
          if (!st) return st;

          if (static_cast<int32_t>(dev.miss_seen_gen.size()) < max_blocks_per_slot) {
            dev.miss_seen_gen.assign(static_cast<size_t>(max_blocks_per_slot), 0);
            dev.prot_seen_gen.assign(static_cast<size_t>(max_blocks_per_slot), 0);
          }
          auto next_gen = [&]() -> uint32_t {
            uint32_t g_val = ++dev.seen_gen_counter;
            if (g_val == 0) {
              std::fill(dev.miss_seen_gen.begin(), dev.miss_seen_gen.end(), 0);
              std::fill(dev.prot_seen_gen.begin(), dev.prot_seen_gen.end(), 0);
              g_val = ++dev.seen_gen_counter;
            }
            return g_val;
          };
          const uint32_t gen = next_gen();
          auto& dedup_misses = dev.dedup_misses_scratch;
          auto& protected_phys = dev.protected_phys_scratch;
          dedup_misses.clear();
          protected_phys.clear();
          for (int32_t pid : write_phys_ids) {
            if (pid >= 0 && pid < max_blocks_per_slot &&
                dev.prot_seen_gen[static_cast<size_t>(pid)] != gen) {
              dev.prot_seen_gen[static_cast<size_t>(pid)] = gen;
              protected_phys.push_back(pid);
            }
          }
          for (int32_t b = 0; b < B; ++b) {
            const int32_t sid = active_ids[b];
            for (int32_t r = 0; r < L; ++r) {
              const int32_t row = b * L + r;
              const int32_t cnt = std::clamp<int32_t>(h_mc[static_cast<size_t>(row)], 0,
                                                      model_cfg.qsa_top_k_blocks);
              const size_t row_base =
                  static_cast<size_t>(row) * static_cast<size_t>(model_cfg.qsa_top_k_blocks);
              for (int32_t k = 0; k < cnt; ++k) {
                const int32_t bid = all_misses_ptr[row_base + k];
                const int32_t phys = block_allocator.get_phys(sid, bid);
                if (bid >= 0 && phys >= 0 && phys < max_blocks_per_slot &&
                    dev.miss_seen_gen[static_cast<size_t>(phys)] != gen) {
                  dev.miss_seen_gen[static_cast<size_t>(phys)] = gen;
                  dedup_misses.push_back({sid, bid, phys, false});
                }
              }
              for (int32_t k = 0; k < model_cfg.qsa_top_k_blocks; ++k) {
                const int32_t bid = all_sel_ptr[row_base + k];
                if (bid < 0) continue;
                const int32_t phys = block_allocator.get_phys(sid, bid);
                if (phys >= 0 && phys < max_blocks_per_slot &&
                    dev.prot_seen_gen[static_cast<size_t>(phys)] != gen) {
                  dev.prot_seen_gen[static_cast<size_t>(phys)] = gen;
                  protected_phys.push_back(phys);
                }
              }
            }
          }
          const size_t safe_pool_cap =
              static_cast<size_t>(std::max<int32_t>(1, dev.qsa_gpu_slots - 32));
          if (!dedup_misses.empty() && protected_phys.size() > safe_pool_cap) {
            subbatched_done = true;
            for (int32_t b = 0; b < B; ++b) {
              const int32_t sid = active_ids[b];
              const uint32_t sgen = next_gen();
              protected_phys.clear();
              dedup_misses.clear();
              for (int32_t pid : write_phys_ids) {
                if (pid >= 0 && pid < max_blocks_per_slot &&
                    dev.prot_seen_gen[static_cast<size_t>(pid)] != sgen) {
                  dev.prot_seen_gen[static_cast<size_t>(pid)] = sgen;
                  protected_phys.push_back(pid);
                }
              }
              for (int32_t r = 0; r < L; ++r) {
                const size_t row_base = static_cast<size_t>(b * L + r) *
                                        static_cast<size_t>(model_cfg.qsa_top_k_blocks);
                for (int32_t k = 0; k < model_cfg.qsa_top_k_blocks; ++k) {
                  const int32_t bid = all_sel_ptr[row_base + k];
                  if (bid < 0) continue;
                  const int32_t phys = block_allocator.get_phys(sid, bid);
                  if (phys >= 0 && phys < max_blocks_per_slot &&
                      dev.prot_seen_gen[static_cast<size_t>(phys)] != sgen) {
                    dev.prot_seen_gen[static_cast<size_t>(phys)] = sgen;
                    protected_phys.push_back(phys);
                    if (host::kv_tier_get_hot_slot(kv_tier, g, qsa_idx, phys) < 0) {
                      dedup_misses.push_back({sid, bid, phys, false});
                    }
                  }
                }
              }
              if (!dedup_misses.empty()) {
                std::sort(dedup_misses.begin(), dedup_misses.end(),
                          [](const host::KvPagedBlockRef& a, const host::KvPagedBlockRef& b_ref) {
                            return a.idx_phys_blk < b_ref.idx_phys_blk;
                          });
                st = host::kv_tier_resolve_misses_paged(
                    kv_tier, g, qsa_idx, dedup_misses.data(),
                    static_cast<int32_t>(dedup_misses.size()), protected_phys.data(),
                    static_cast<int32_t>(protected_phys.size()),
                    dev.d_layer_block_tables[static_cast<size_t>(qsa_idx)], max_blocks_per_slot,
                    base_cache.k_pool.data, base_cache.v_pool.data,
                    base_cache.k_scales.empty() ? nullptr : base_cache.k_scales.data,
                    base_cache.v_scales.empty() ? nullptr : base_cache.v_scales.data, xs, 1);
                if (!st) return st;
                st = dev.copy_stream.synchronize();
                if (!st) return st;
              } else {
                host::kv_tier_record_hot_hit(kv_tier, 1);
              }
              TensorView d_q_b = d_q.slice_dim0(b * L, L);
              TensorView d_gate_b = d_gate.slice_dim0(b * L, L);
              TensorView d_sel_b = d_sel.slice_dim0(b * L, L);
              TensorView d_attn_out_b = TensorView::make_contiguous(
                  static_cast<uint8_t*>(d_attn_out.data) +
                      static_cast<size_t>(b * L) * out_row_bytes,
                  {1, L, qsa_hq_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
              st = kernels::qsa::qsa_sparse_decode_attn(
                  d_q_b, d_gate_b, slot_caches[static_cast<size_t>(b)], d_sel_b, d_attn_out_b,
                  qsa_scale, ws, ws_bytes, cs);
              if (!st) return st;
              if (b + 1 < B) {
                st = dev.compute_stream.synchronize();
                if (!st) return st;
              }
            }
          } else if (!dedup_misses.empty()) {
            std::sort(dedup_misses.begin(), dedup_misses.end(),
                      [](const host::KvPagedBlockRef& a, const host::KvPagedBlockRef& b_ref) {
                        return a.idx_phys_blk < b_ref.idx_phys_blk;
                      });
            st = host::kv_tier_resolve_misses_paged(
                kv_tier, g, qsa_idx, dedup_misses.data(),
                static_cast<int32_t>(dedup_misses.size()), protected_phys.data(),
                static_cast<int32_t>(protected_phys.size()),
                dev.d_layer_block_tables[static_cast<size_t>(qsa_idx)], max_blocks_per_slot,
                base_cache.k_pool.data, base_cache.v_pool.data,
                base_cache.k_scales.empty() ? nullptr : base_cache.k_scales.data,
                base_cache.v_scales.empty() ? nullptr : base_cache.v_scales.data, xs, B);
            if (!st) return st;
            st = dev.copy_stream.synchronize();
            if (!st) return st;
          } else {
            host::kv_tier_record_hot_hit(kv_tier, B);
          }
        } else {
          host::kv_tier_record_hot_hit(kv_tier, B);
        }
      }
    }

    // 7. Per-slot causal multi-query Sparse FlashDecoding (num_q = L, Tensor Core + Split-KV)
    if (!subbatched_done) {
      for (int32_t b = 0; b < B; ++b) {
        TensorView d_q_b = d_q.slice_dim0(b * L, L);
        TensorView d_gate_b = d_gate.slice_dim0(b * L, L);
        TensorView d_sel_b = d_sel.slice_dim0(b * L, L);
        TensorView d_attn_out_b = TensorView::make_contiguous(
            static_cast<uint8_t*>(d_attn_out.data) + static_cast<size_t>(b * L) * out_row_bytes,
            {1, L, qsa_hq_local, qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
        st = kernels::qsa::qsa_sparse_decode_attn(
            d_q_b, d_gate_b, slot_caches[static_cast<size_t>(b)], d_sel_b, d_attn_out_b, qsa_scale,
            ws, ws_bytes, cs);
        if (!st) return st;
      }
    }

    // 8. ONE batched O-projection across all M tokens!
    TensorView d_attn_flat = TensorView::make_contiguous(
        d_attn_out.data, {M, qsa_hq_local * qsa_hd}, DType::BF16, MemorySpace::Device, dev_id);
    return kernels::ops::quant_linear_bf16(d_attn_flat, lw.qsa_o_proj, d_partial, false, ws,
                                           ws_bytes, cs);
  }

  // Unified 40-Layer Batched MTP Verify Forward Pass on GPU `g` (Slot-Major [B, L, ...], M=B*L<=12)
  Status execute_40_layers_batched_mtp_on_gpu(int g,
                                              int32_t B,
                                              int32_t L,
                                              const int32_t* active_ids,
                                              const int32_t* step_start_pos,
                                              BatchedMtpArenaBuffers& buf,
                                              HostSyncGate* engram_gate,
                                              uint64_t engram_ticket) {
    auto& dev = gpus[static_cast<size_t>(g)];
    HostSyncGateGuard gate_guard{engram_gate, (g == 0 && engram_gate != nullptr)};
    void* cs = dev.compute_stream.native_handle();
    void* xs = dev.copy_stream.native_handle();
    const int8_t dev_id = static_cast<int8_t>(dev.device_id);
    const int32_t M = B * L;
    const int32_t H = model_cfg.hidden_size;          // 2048
    const int32_t HC_DIM = model_cfg.hc_stream_dim(); // 8192
    void* ws = dev.dec.ws;
    const size_t ws_bytes = dev.dec.ws_bytes;

    TensorView d_hc = TensorView::make_contiguous(dev.dec.d_hc.data, {M, HC_DIM}, DType::BF16,
                                                  MemorySpace::Device, dev_id);
    TensorView d_hc_ple = TensorView::make_contiguous(dev.dec.d_hc_ple.data, {M, HC_DIM},
                                                      DType::BF16, MemorySpace::Device, dev_id);
    TensorView d_x = TensorView::make_contiguous(dev.dec.d_x.data, {M, H}, DType::BF16,
                                                 MemorySpace::Device, dev_id);
    TensorView d_inj = TensorView::make_contiguous(dev.dec.d_inj.data, {M, model_cfg.hc_count},
                                                   DType::FP32, MemorySpace::Device, dev_id);
    TensorView d_partial = TensorView::make_contiguous(dev.dec.d_partial.data, {M, H}, DType::BF16,
                                                       MemorySpace::Device, dev_id);
    TensorView d_engram = TensorView::make_contiguous(
        dev.dec.d_engram.data, {M, model_cfg.engram_embed_dim}, DType::BF16, MemorySpace::Device,
        dev_id);
    TensorView d_topk_ids = TensorView::make_contiguous(
        dev.dec.d_topk_ids.data, {M, model_cfg.num_experts_per_tok}, DType::INT32,
        MemorySpace::Device, dev_id);
    TensorView d_topk_w = TensorView::make_contiguous(
        dev.dec.d_topk_w.data, {M, model_cfg.num_experts_per_tok}, DType::FP32,
        MemorySpace::Device, dev_id);
    TensorView d_final = TensorView::make_contiguous(dev.dec.d_final.data, {M, H}, DType::BF16,
                                                     MemorySpace::Device, dev_id);

    Status st = cuda_memcpy_async(d_hc.data, h_hc_stage.host_ptr, d_hc.nbytes(),
                                  MemorySpace::Device, MemorySpace::PinnedHost, cs);
    if (!st) return st;
    int32_t* d_pos_packed = static_cast<int32_t*>(dev.dec.d_pos.data);
    st = cuda_memcpy_async(d_pos_packed, h_pos_stage.host_ptr,
                           static_cast<size_t>(3 * M) * sizeof(int32_t), MemorySpace::Device,
                           MemorySpace::PinnedHost, cs);
    if (!st) return st;

    const kernels::deltanet::DeltaNetParams dn_params{
        model_cfg.deltanet_num_k_heads / 2,
        model_cfg.deltanet_num_v_heads / 2,
        model_cfg.deltanet_key_head_dim,
        model_cfg.deltanet_value_head_dim,
        model_cfg.deltanet_conv_kernel_size,
        model_cfg.deltanet_chunk_size,
        model_cfg.rms_norm_eps,
    };

    const bool ple_enabled = (model_cfg.engram_enabled && rt_cfg.engram_mode != EngramMode::Disabled &&
                              !dev.ple.key_proj.qweight.empty());
    bool attn_premixed = false;

    for (int32_t l = 0; l < model_cfg.num_hidden_layers; ++l) {
      const auto& lw = dev.layers[static_cast<size_t>(l)];

      // Layer-1 PLE / Engram (overlapped with Layer 0, per-slot [L] conv1d + verify replay save!)
      if (l == model_cfg.engram_layer_idx && ple_enabled) {
        if (engram_gate) {
          if (g == 0) {
            engram_gate->complete(engram.wait_ready(engram_ticket));
            gate_guard.dismiss();
          }
          st = engram_gate->wait();
          if (!st) return st;
          st = cuda_memcpy_async(d_engram.data, h_engram_stage.host_ptr, d_engram.nbytes(),
                                 MemorySpace::Device, MemorySpace::PinnedHost, xs);
          if (!st) return st;
          dev.engram_h2d_ev.record(dev.copy_stream);
          dev.engram_h2d_ev.wait_on(dev.compute_stream);
        } else {
          st = cuda_memcpy_async(d_engram.data, h_engram_stage.host_ptr, d_engram.nbytes(),
                                 MemorySpace::Device, MemorySpace::PinnedHost, cs);
          if (!st) return st;
        }
        st = cuda_memcpy_async(buf.verify_ple_hc_in.data, d_hc.data, d_hc.nbytes(),
                               MemorySpace::Device, MemorySpace::Device, cs);
        if (!st) return st;
        for (int32_t b = 0; b < B; ++b) {
          const int32_t sid = active_ids[b];
          TensorView d_eng_b = d_engram.slice_dim0(b * L, L);
          TensorView d_hc_b = d_hc.slice_dim0(b * L, L);
          TensorView d_hc_ple_b = d_hc_ple.slice_dim0(b * L, L);
          auto ple_s = dev.ple_slot_state(sid);
          st = kernels::ops::ple_conv_gate_bf16(
              d_eng_b, d_hc_b, dev.ple.key_proj, dev.ple.value_proj, dev.ple.conv1d,
              dev.ple.norm_query, dev.ple.norm_key, dev.ple.norm_conv, ple_s, d_hc_ple_b,
              model_cfg.rms_norm_eps, ws, ws_bytes, cs);
          if (!st) return st;
        }
        std::swap(d_hc, d_hc_ple);
        attn_premixed = false;
      }

      // 1. Attention HC-4 Pre-Mix [M, 8192] -> d_x [M, 2048], d_inj [M, 4]
      if (!attn_premixed) {
        st = kernels::ops::hc_pre_mix_bf16(d_hc, lw.attn_hc, d_x, d_inj, model_cfg.rms_norm_eps,
                                           ws, ws_bytes, cs);
        if (!st) return st;
      }

      // 2. Hybrid Attention: 30L DeltaNet OR 10L QSA
      if (model_cfg.is_deltanet_layer(l)) {
        const int32_t dn_idx = model_cfg.deltanet_sub_index(l);
        const int32_t qkv_dim_local =
            lw.dn_in_qkv.out_features > 0 ? lw.dn_in_qkv.out_features : 4096;
        const int32_t z_dim_local = lw.dn_in_z.out_features > 0 ? lw.dn_in_z.out_features : 2048;
        const int32_t ab_dim_local = dn_params.num_v_heads_local;

        TensorView& d_qkv = buf.verify_dn_qkv[static_cast<size_t>(dn_idx)];
        TensorView& d_z = buf.verify_dn_z[static_cast<size_t>(dn_idx)];
        TensorView& d_a = buf.verify_dn_a[static_cast<size_t>(dn_idx)];
        TensorView& d_b = buf.verify_dn_b[static_cast<size_t>(dn_idx)];

        st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_qkv, d_qkv, false, ws, ws_bytes, cs);
        if (!st) return st;
        st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_z, d_z, false, ws, ws_bytes, cs);
        if (!st) return st;
        st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_a, d_a, false, ws, ws_bytes, cs);
        if (!st) return st;
        st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_b, d_b, false, ws, ws_bytes, cs);
        if (!st) return st;

        const size_t qkv_row_b = static_cast<size_t>(qkv_dim_local) * sizeof(uint16_t);
        const size_t z_row_b = static_cast<size_t>(z_dim_local) * sizeof(uint16_t);
        const size_t ab_row_b = static_cast<size_t>(ab_dim_local) * sizeof(uint16_t);
        const size_t dn_out_row_b =
            static_cast<size_t>(dn_params.num_v_heads_local * dn_params.val_head_dim) *
            sizeof(uint16_t);

        for (int32_t b = 0; b < B; ++b) {
          const int32_t sid = active_ids[b];
          TensorView qkv_b = TensorView::make_contiguous(
              static_cast<uint8_t*>(d_qkv.data) + static_cast<size_t>(b * L) * qkv_row_b,
              {1, L, qkv_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
          TensorView z_b = TensorView::make_contiguous(
              static_cast<uint8_t*>(d_z.data) + static_cast<size_t>(b * L) * z_row_b,
              {1, L, z_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
          TensorView a_b = TensorView::make_contiguous(
              static_cast<uint8_t*>(d_a.data) + static_cast<size_t>(b * L) * ab_row_b,
              {1, L, ab_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
          TensorView b_b = TensorView::make_contiguous(
              static_cast<uint8_t*>(d_b.data) + static_cast<size_t>(b * L) * ab_row_b,
              {1, L, ab_dim_local}, DType::BF16, MemorySpace::Device, dev_id);
          TensorView out_b = TensorView::make_contiguous(
              static_cast<uint8_t*>(dev.dec.d_dn_out.data) +
                  static_cast<size_t>(b * L) * dn_out_row_b,
              {1, L, dn_params.num_v_heads_local, dn_params.val_head_dim}, DType::BF16,
              MemorySpace::Device, dev_id);
          auto dn_slot = dev.dn_slot_state(dn_idx, sid);
          st = kernels::deltanet::deltanet_decode_step(
              qkv_b, z_b, lw.dn_conv1d, a_b, b_b, lw.dn_a_log, lw.dn_dt_bias, lw.dn_norm, dn_slot,
              out_b, dn_params, cs);
          if (!st) return st;
        }

        TensorView d_dn_flat = TensorView::make_contiguous(
            dev.dec.d_dn_out.data, {M, dn_params.num_v_heads_local * dn_params.val_head_dim},
            DType::BF16, MemorySpace::Device, dev_id);
        st = kernels::ops::quant_linear_bf16(d_dn_flat, lw.dn_out_proj, d_partial, false, ws,
                                             ws_bytes, cs);
        if (!st) return st;
      } else {
        const int32_t qsa_idx = model_cfg.qsa_sub_index(l);
        st = run_qsa_attention_block_batched_mtp(
            g, qsa_idx, lw, d_x, d_pos_packed, B, L, active_ids, step_start_pos,
            buf.verify_qsa_idx_k[static_cast<size_t>(qsa_idx)], d_partial, ws, ws_bytes);
        if (!st) return st;
      }

      // 3. Fused PHB AllReduce + HC-4 Post-Inject + MLP HC-4 Pre-Mix
      st = comm.all_reduce_hc_inject_pre_mix_bf16(
          dev.device_id, d_partial.data, d_inj.data, d_hc.data, lw.mlp_hc, model_cfg.rms_norm_eps,
          d_x, d_inj, M, ws, ws_bytes, cs);
      if (!st) return st;

      // 4. Replicated Router -> Batched EP=2 Marlin MoE (M <= 8 fused decode, M > 8 grouped FP32-acc!)
      st = kernels::ops::moe_router_topk_bf16(d_x, lw.moe.router_weight, d_topk_ids, d_topk_w,
                                              model_cfg.num_experts_per_tok,
                                              model_cfg.norm_topk_prob, cs, ws, ws_bytes,
                                              lw.moe.shared_gate_up.qweight);
      if (!st) return st;
      if (M <= 8) {
        st = kernels::moe::marlin_moe_decode_fused(d_x, lw.moe, d_topk_ids, d_topk_w, d_partial,
                                                   ws, ws_bytes, cs);
      } else {
        st = kernels::moe::marlin_moe_prefill_grouped(d_x, lw.moe, d_topk_ids, d_topk_w, d_partial,
                                                      /*use_fp16_acc=*/false, ws, ws_bytes, cs);
      }
      if (!st) return st;

      // 5. Fused PHB AllReduce + HC-4 Post-Inject + Next Layer Pre-Mix / Final HC-4 Mixer
      const bool next_runs_ple = (l + 1 == model_cfg.engram_layer_idx && ple_enabled);
      if (l + 1 < model_cfg.num_hidden_layers && !next_runs_ple) {
        st = comm.all_reduce_hc_inject_pre_mix_bf16(
            dev.device_id, d_partial.data, d_inj.data, d_hc.data,
            dev.layers[static_cast<size_t>(l + 1)].attn_hc, model_cfg.rms_norm_eps, d_x, d_inj, M,
            ws, ws_bytes, cs);
        if (!st) return st;
        attn_premixed = true;
      } else if (l + 1 == model_cfg.num_hidden_layers) {
        st = comm.all_reduce_hc_inject_pre_mix_bf16(
            dev.device_id, d_partial.data, d_inj.data, d_hc.data, dev.final_hc_mixer,
            model_cfg.rms_norm_eps, d_final, TensorView{}, M, ws, ws_bytes, cs);
        if (!st) return st;
        attn_premixed = false;
      } else {
        st = comm.all_reduce_hc_inject_bf16(dev.device_id, d_partial.data, d_inj.data, d_hc.data,
                                            M, H, model_cfg.hc_count, cs);
        if (!st) return st;
        attn_premixed = false;
      }
    }

    // Save all M pre-mixer H_39 rows into dev.dec.d_h39_verify [M, 8192]
    st = cuda_memcpy_async(dev.dec.d_h39_verify.data, d_hc.data, d_hc.nbytes(),
                           MemorySpace::Device, MemorySpace::Device, cs);
    if (!st) return st;

    // TP=2 lm_head -> AllGather logits [M, V]
    const int32_t local_vocab = model_cfg.vocab_size / 2;
    TensorView d_local_logits = TensorView::make_contiguous(
        dev.dec.d_local_logits.data, {M, local_vocab}, DType::BF16, MemorySpace::Device, dev_id);
    st = kernels::ops::quant_linear_bf16(d_final, dev.lm_head, d_local_logits, false, ws, ws_bytes,
                                         cs);
    if (!st) return st;

    const size_t local_row_bytes = static_cast<size_t>(local_vocab) * sizeof(uint16_t);
    const size_t full_row_bytes = static_cast<size_t>(model_cfg.vocab_size) * sizeof(uint16_t);
    for (int32_t r = 0; r < M; ++r) {
      const uint8_t* src_row = static_cast<const uint8_t*>(d_local_logits.data) +
                               static_cast<size_t>(r) * local_row_bytes;
      uint8_t* dst_row =
          static_cast<uint8_t*>(dev.dec.d_logits.data) + static_cast<size_t>(r) * full_row_bytes;
      st = comm.all_gather_bf16(dev.device_id, src_row, dst_row, static_cast<size_t>(local_vocab),
                                cs);
      if (!st) return st;
    }
    return dev.compute_stream.synchronize();
  }

  // ZERO-40L-REPLAY Batched MTP Finalization + Unified Batched qsa_caches[10] Sync across all B slots!
  Status finalize_batched_mtp_step(
      const std::vector<int32_t>& active_ids,
      int32_t L,
      const int32_t* step_start_pos,
      const int32_t* mtp_cache_pos,
      const int32_t* mtp_rope_base,
      const int32_t* h_num_acc,
      const int32_t* mrope_deltas,
      const std::array<std::vector<int32_t>, kMaxBatchedMtpSlots>& mtp_sync_toks,
      BatchedMtpArenaBuffers bufs[2]) {
    const int32_t B = static_cast<int32_t>(active_ids.size());
    const int32_t H = model_cfg.hidden_size;
    const int32_t HC_DIM = model_cfg.hc_stream_dim();
    const size_t emb_row_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
    const size_t hc_row_bytes = static_cast<size_t>(HC_DIM) * sizeof(uint16_t);
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);

    // Pack all B slots' accepted MTP sync embeddings into h_hc_stage AND all main/mtp [3, acc]
    // position slices into pinned BatchedMtpDraftCtrl::fin_pos!
    std::array<int32_t, kMaxBatchedMtpSlots> acc_row_off{};
    std::array<int32_t, kMaxBatchedMtpSlots> main_pos_off{};
    std::array<int32_t, kMaxBatchedMtpSlots> mtp_pos_off{};
    int32_t total_acc = 0;
    int32_t pos_cursor = 0;

    auto* ctrl = static_cast<BatchedMtpDraftCtrl*>(h_bmtp_ctrl_stage.host_ptr);
    int32_t* fin_pos = ctrl->fin_pos;
    auto* emb_dst = static_cast<uint16_t*>(h_hc_stage.host_ptr);

    for (int32_t b = 0; b < B; ++b) {
      const int32_t acc = h_num_acc[b];
      acc_row_off[static_cast<size_t>(b)] = total_acc;
      for (int32_t i = 0; i < acc; ++i) {
        const int32_t tid = mtp_sync_toks[static_cast<size_t>(b)][static_cast<size_t>(i)];
        uint16_t* dst_row = emb_dst + static_cast<size_t>(total_acc + i) * static_cast<size_t>(H);
        if (embed_table_bf16 && tid >= 0 && tid < embed_vocab_size) {
          std::memcpy(dst_row,
                      embed_table_bf16 + static_cast<size_t>(tid) * static_cast<size_t>(H),
                      emb_row_bytes);
        } else {
          std::memset(dst_row, 0, emb_row_bytes);
        }
      }
      total_acc += acc;

      main_pos_off[static_cast<size_t>(b)] = pos_cursor;
      for (int32_t i = 0; i < acc; ++i) {
        const int32_t p_main = step_start_pos[b] + i + mrope_deltas[b];
        fin_pos[pos_cursor + i] = p_main;
        fin_pos[pos_cursor + acc + i] = p_main;
        fin_pos[pos_cursor + 2 * acc + i] = p_main;
      }
      pos_cursor += 3 * acc;

      mtp_pos_off[static_cast<size_t>(b)] = pos_cursor;
      for (int32_t i = 0; i < acc; ++i) {
        const int32_t p_mtp = mtp_rope_base[b] + i;
        fin_pos[pos_cursor + i] = p_mtp;
        fin_pos[pos_cursor + acc + i] = p_mtp;
        fin_pos[pos_cursor + 2 * acc + i] = p_mtp;
      }
      pos_cursor += 3 * acc;
    }

    const kernels::deltanet::DeltaNetParams dn_params{
        model_cfg.deltanet_num_k_heads / 2,
        model_cfg.deltanet_num_v_heads / 2,
        model_cfg.deltanet_key_head_dim,
        model_cfg.deltanet_value_head_dim,
        model_cfg.deltanet_conv_kernel_size,
        model_cfg.deltanet_chunk_size,
        model_cfg.rms_norm_eps,
    };

    return run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      auto& buf = bufs[g];
      void* cs = dev.compute_stream.native_handle();
      void* xs = dev.copy_stream.native_handle();
      const int8_t dev_id = static_cast<int8_t>(dev.device_id);
      void* ws = dev.dec.ws;
      const size_t ws_bytes = dev.dec.ws_bytes;
      const size_t mtp_qsa_idx = dev.qsa_caches.size() - 1;

      Status st = cuda_memcpy_async(buf.d_fin_pos, fin_pos,
                                    static_cast<size_t>(pos_cursor) * sizeof(int32_t),
                                    MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!st) return st;

      const size_t idx_k_row_b = static_cast<size_t>(model_cfg.qsa_indexer_kv_heads *
                                                     model_cfg.qsa_indexer_head_dim) *
                                 sizeof(uint16_t);

      // 1..4. Per-slot partial-accept rollback + replay (and MTP layer-10 tail rewind for ALL slots)
      for (int32_t b = 0; b < B; ++b) {
        const int32_t sid = active_ids[static_cast<size_t>(b)];
        const int32_t acc = h_num_acc[b];
        if (acc < L) {
          const uint8_t* bak = static_cast<const uint8_t*>(buf.dn_backup[static_cast<size_t>(b)]);
          for (size_t i = 0; i < dev.dn_ssm_pools.size(); ++i) {
            auto ssm = dev.dn_ssm_pools[i].slice_dim0(sid, 1);
            auto conv = dev.dn_conv_pools[i].slice_dim0(sid, 1);
            const size_t sb = ssm.nbytes();
            const size_t cb = conv.nbytes();
            const size_t stride = (sb + cb + 255ULL) & ~255ULL;
            st = cuda_memcpy_async(ssm.data, bak, sb, MemorySpace::Device, MemorySpace::Device, cs);
            if (!st) return st;
            st = cuda_memcpy_async(conv.data, bak + sb, cb, MemorySpace::Device,
                                   MemorySpace::Device, cs);
            if (!st) return st;
            bak += stride;
          }
          auto ple_s = dev.ple_slot_state(sid);
          st = cuda_memcpy_async(ple_s.data, buf.ple_backup[static_cast<size_t>(b)], ple_s.nbytes(),
                                 MemorySpace::Device, MemorySpace::Device, cs);
          if (!st) return st;
          for (size_t q = 0; q < dev.qsa_caches.size(); ++q) {
            const auto& tb = dev.qsa_tail_backups[q];
            auto tail_s = dev.qsa_indexer_tails_pool[q].slice_dim0(sid, 1);
            st = cuda_memcpy_async(tail_s.data, buf.qsa_tail_bf16_bak[q][static_cast<size_t>(b)],
                                   tb.tail_bf16_bytes, MemorySpace::Device, MemorySpace::Device,
                                   cs);
            if (!st) return st;
            st = cuda_memcpy_async(dev.qsa_indexer_tail_pos_pool[q] + sid * 3,
                                   buf.qsa_tail_pos_bak[q][static_cast<size_t>(b)],
                                   tb.tail_pos_bytes, MemorySpace::Device, MemorySpace::Device, cs);
            if (!st) return st;
          }

          if (model_cfg.engram_enabled && rt_cfg.engram_mode != EngramMode::Disabled &&
              !dev.ple.key_proj.qweight.empty()) {
            TensorView d_eng_b = dev.dec.d_engram.slice_dim0(b * L, acc);
            TensorView d_hc_in_b = buf.verify_ple_hc_in.slice_dim0(b * L, acc);
            TensorView d_hc_dummy = dev.dec.d_hc_ple.slice_dim0(0, acc);
            st = kernels::ops::ple_conv_gate_bf16(
                d_eng_b, d_hc_in_b, dev.ple.key_proj, dev.ple.value_proj, dev.ple.conv1d,
                dev.ple.norm_query, dev.ple.norm_key, dev.ple.norm_conv, ple_s, d_hc_dummy,
                model_cfg.rms_norm_eps, ws, ws_bytes, cs);
            if (!st) return st;
          }

          TensorView d_dn_out_s = TensorView::make_contiguous(
              dev.dec.d_dn_out.data,
              {1, acc, dn_params.num_v_heads_local, dn_params.val_head_dim}, DType::BF16,
              MemorySpace::Device, dev_id);
          for (size_t dn_idx = 0; dn_idx < deltanet_layer_indices.size(); ++dn_idx) {
            const auto& lw = dev.layers[static_cast<size_t>(deltanet_layer_indices[dn_idx])];
            const int32_t qkv_dim =
                lw.dn_in_qkv.out_features > 0 ? lw.dn_in_qkv.out_features : 4096;
            const int32_t z_dim = lw.dn_in_z.out_features > 0 ? lw.dn_in_z.out_features : 2048;
            const size_t qkv_row_b = static_cast<size_t>(qkv_dim) * sizeof(uint16_t);
            const size_t z_row_b = static_cast<size_t>(z_dim) * sizeof(uint16_t);
            const size_t ab_row_b =
                static_cast<size_t>(dn_params.num_v_heads_local) * sizeof(uint16_t);

            TensorView d_qkv = TensorView::make_contiguous(
                static_cast<uint8_t*>(buf.verify_dn_qkv[dn_idx].data) +
                    static_cast<size_t>(b * L) * qkv_row_b,
                {1, acc, qkv_dim}, DType::BF16, MemorySpace::Device, dev_id);
            TensorView d_z = TensorView::make_contiguous(
                static_cast<uint8_t*>(buf.verify_dn_z[dn_idx].data) +
                    static_cast<size_t>(b * L) * z_row_b,
                {1, acc, z_dim}, DType::BF16, MemorySpace::Device, dev_id);
            TensorView d_a = TensorView::make_contiguous(
                static_cast<uint8_t*>(buf.verify_dn_a[dn_idx].data) +
                    static_cast<size_t>(b * L) * ab_row_b,
                {1, acc, dn_params.num_v_heads_local}, DType::BF16, MemorySpace::Device, dev_id);
            TensorView d_b = TensorView::make_contiguous(
                static_cast<uint8_t*>(buf.verify_dn_b[dn_idx].data) +
                    static_cast<size_t>(b * L) * ab_row_b,
                {1, acc, dn_params.num_v_heads_local}, DType::BF16, MemorySpace::Device, dev_id);
            auto dn_slot = dev.dn_slot_state(static_cast<int32_t>(dn_idx), sid);
            st = kernels::deltanet::deltanet_decode_step(
                d_qkv, d_z, lw.dn_conv1d, d_a, d_b, lw.dn_a_log, lw.dn_dt_bias, lw.dn_norm, dn_slot,
                d_dn_out_s, dn_params, cs);
            if (!st) return st;
          }

          TensorView d_main_pos_b = TensorView::make_contiguous(
              buf.d_fin_pos + main_pos_off[static_cast<size_t>(b)], {3, acc}, DType::INT32,
              MemorySpace::Device, dev_id);
          for (size_t q = 0; q < qsa_layer_indices.size(); ++q) {
            const auto& lw = dev.layers[static_cast<size_t>(qsa_layer_indices[q])];
            auto cache = dev.make_slot_qsa_view(static_cast<int32_t>(q), sid, step_start_pos[b],
                                                max_blocks_per_slot, is_tiered);
            TensorView d_idx_k = TensorView::make_contiguous(
                static_cast<uint8_t*>(buf.verify_qsa_idx_k[q].data) +
                    static_cast<size_t>(b * L) * idx_k_row_b,
                {1, acc, model_cfg.qsa_indexer_kv_heads, model_cfg.qsa_indexer_head_dim},
                DType::BF16, MemorySpace::Device, dev_id);
            st = kernels::qsa::qsa_indexer_compress_k_bf16(
                d_idx_k, lw.qsa_idx_k_norm, d_main_pos_b, model_cfg.rope_theta,
                model_cfg.mrope_section, model_cfg.rms_norm_eps, cache, step_start_pos[b], cs);
            if (!st) return st;
          }
        } else {
          // Full acceptance for slot b: rewind ONLY qsa_caches[10] tail checkpoint
          const auto& tb = dev.qsa_tail_backups[mtp_qsa_idx];
          auto tail_s = dev.qsa_indexer_tails_pool[mtp_qsa_idx].slice_dim0(sid, 1);
          st = cuda_memcpy_async(tail_s.data,
                                 buf.qsa_tail_bf16_bak[mtp_qsa_idx][static_cast<size_t>(b)],
                                 tb.tail_bf16_bytes, MemorySpace::Device, MemorySpace::Device, cs);
          if (!st) return st;
          st = cuda_memcpy_async(dev.qsa_indexer_tail_pos_pool[mtp_qsa_idx] + sid * 3,
                                 buf.qsa_tail_pos_bak[mtp_qsa_idx][static_cast<size_t>(b)],
                                 tb.tail_pos_bytes, MemorySpace::Device, MemorySpace::Device, cs);
          if (!st) return st;
        }
      }

      // 5. Assemble packed d_mtp_h_in_sync [total_acc, 8192] & update d_h39[sid] for ALL B slots!
      for (int32_t b = 0; b < B; ++b) {
        const int32_t sid = active_ids[static_cast<size_t>(b)];
        const int32_t acc = h_num_acc[b];
        const int32_t roff = acc_row_off[static_cast<size_t>(b)];
        auto h39_slot = dev.dec.d_h39_for_slot(sid);
        uint8_t* dst_base =
            static_cast<uint8_t*>(buf.d_mtp_h_in_sync.data) + static_cast<size_t>(roff) * hc_row_bytes;

        st = cuda_memcpy_async(dst_base, h39_slot.data, hc_row_bytes, MemorySpace::Device,
                               MemorySpace::Device, cs);
        if (!st) return st;
        if (acc > 1) {
          TensorView verify_src = dev.dec.d_h39_verify.slice_dim0(b * L, acc - 1);
          st = cuda_memcpy_async(dst_base + hc_row_bytes, verify_src.data,
                                 static_cast<size_t>(acc - 1) * hc_row_bytes, MemorySpace::Device,
                                 MemorySpace::Device, cs);
          if (!st) return st;
        }
        TensorView last_h = dev.dec.d_h39_verify.slice_dim0(b * L + acc - 1, 1);
        st = cuda_memcpy_async(h39_slot.data, last_h.data, hc_row_bytes, MemorySpace::Device,
                               MemorySpace::Device, cs);
        if (!st) return st;
      }

      // 6. ONE unified batched MTP layer-10 kv_only sync across all total_acc tokens!
      TensorView d_emb = buf.d_mtp_emb_sync.slice_dim0(0, total_acc);
      TensorView d_h_in = buf.d_mtp_h_in_sync.slice_dim0(0, total_acc);
      TensorView d_hc_mtp = buf.d_mtp_hc_sync.slice_dim0(0, total_acc);
      TensorView d_x = TensorView::make_contiguous(dev.dec.d_x.data, {total_acc, H}, DType::BF16,
                                                   MemorySpace::Device, dev_id);
      TensorView d_inj = TensorView::make_contiguous(
          dev.dec.d_inj.data, {total_acc, model_cfg.hc_count}, DType::FP32, MemorySpace::Device,
          dev_id);

      st = cuda_memcpy_async(d_emb.data, h_hc_stage.host_ptr, d_emb.nbytes(), MemorySpace::Device,
                             MemorySpace::PinnedHost, cs);
      if (!st) return st;

      st = kernels::ops::mtp_input_fuse_bf16(
          d_emb, d_h_in, dev.mtp_weights.pre_fc_norm_embedding, dev.mtp_weights.pre_fc_norm_hidden,
          dev.mtp_weights.fc_embedding, dev.mtp_weights.fc_hidden, d_hc_mtp,
          model_cfg.rms_norm_eps, ws, ws_bytes, cs);
      if (!st) return st;

      const auto& mlw = dev.mtp_weights.layer0;
      if (!mlw.attn_hc.hc_norm.empty()) {
        st = kernels::ops::hc_pre_mix_bf16(d_hc_mtp, mlw.attn_hc, d_x, d_inj,
                                           model_cfg.rms_norm_eps, ws, ws_bytes, cs);
        if (!st) return st;

        const int32_t qsa_hkv_local = model_cfg.qsa_num_key_value_heads / 2;
        const int32_t qsa_hd = model_cfg.qsa_head_dim;
        const int32_t idx_hq = model_cfg.qsa_indexer_n_heads;
        const int32_t idx_hkv = model_cfg.qsa_indexer_kv_heads;
        const int32_t idx_hd = model_cfg.qsa_indexer_head_dim;

        TensorView d_k = TensorView::make_contiguous(
            dev.dec.d_k.data, {total_acc, qsa_hkv_local, qsa_hd}, DType::BF16, MemorySpace::Device,
            dev_id);
        TensorView d_v = TensorView::make_contiguous(
            dev.dec.d_v.data, {total_acc, qsa_hkv_local, qsa_hd}, DType::BF16, MemorySpace::Device,
            dev_id);
        TensorView d_idx_qk = TensorView::make_contiguous(
            dev.dec.d_idx_qk.data, {total_acc, (idx_hq + idx_hkv) * idx_hd}, DType::BF16,
            MemorySpace::Device, dev_id);
        TensorView d_idx_k = TensorView::make_contiguous(
            dev.dec.d_idx_k.data, {total_acc, idx_hkv, idx_hd}, DType::BF16, MemorySpace::Device,
            dev_id);

        st = kernels::ops::quant_linear_bf16(d_x, mlw.qsa_k_proj, d_k, false, ws, ws_bytes, cs);
        if (!st) return st;
        st = kernels::ops::quant_linear_bf16(d_x, mlw.qsa_v_proj, d_v, false, ws, ws_bytes, cs);
        if (!st) return st;
        st = kernels::ops::quant_linear_bf16(d_x, mlw.qsa_index_qk_proj, d_idx_qk, false, ws,
                                             ws_bytes, cs);
        if (!st) return st;

        const size_t q_row_bytes = static_cast<size_t>(idx_hq * idx_hd) * sizeof(uint16_t);
        const size_t k_row_bytes = static_cast<size_t>(idx_hkv * idx_hd) * sizeof(uint16_t);
        st = memcpy_2d_device_async(d_idx_k.data, k_row_bytes,
                                    static_cast<const uint8_t*>(d_idx_qk.data) + q_row_bytes,
                                    q_row_bytes + k_row_bytes, k_row_bytes,
                                    static_cast<size_t>(total_acc), dev.device_id, cs);
        if (!st) return st;
        st = kernels::ops::rmsnorm_bf16(d_k, mlw.qsa_k_norm, d_k, model_cfg.rms_norm_eps, true, 0,
                                        cs);
        if (!st) return st;

        auto& mtp_base = dev.qsa_caches[mtp_qsa_idx];
        const bool direct_uva = is_tiered && has_cold_uva(mtp_base);
        std::vector<int32_t> write_phys_ids;
        std::vector<int32_t> assigned_slots;
        if (is_tiered) {
          if (dev.kv_copy_ev_recorded) {
            dev.kv_copy_ev.wait_on(dev.compute_stream);
          }
          const int32_t blk_sz = std::max<int32_t>(1, mtp_base.block_size);
          std::vector<host::KvPagedBlockRef> refs;
          refs.reserve(static_cast<size_t>(B * 2));
          write_phys_ids.reserve(static_cast<size_t>(B * 2));
          for (int32_t b = 0; b < B; ++b) {
            const int32_t sid = active_ids[static_cast<size_t>(b)];
            const int32_t sp = mtp_cache_pos[b];
            const int32_t acc = h_num_acc[b];
            const int32_t first_blk = sp / blk_sz;
            const int32_t last_blk = (sp + acc - 1) / blk_sz;
            for (int32_t lb = first_blk; lb <= last_blk; ++lb) {
              const int32_t phys = block_allocator.get_phys(sid, lb);
              refs.push_back({sid, lb, phys, (lb == first_blk && (sp % blk_sz) != 0)});
              write_phys_ids.push_back(phys);
            }
          }
          bool any_evicted = false;
          st = host::kv_tier_prepare_write_slots_paged(
              kv_tier, g, static_cast<int32_t>(mtp_qsa_idx), refs.data(),
              static_cast<int32_t>(refs.size()), dev.d_layer_block_tables[mtp_qsa_idx],
              max_blocks_per_slot, mtp_base.k_pool.data, mtp_base.v_pool.data,
              mtp_base.k_scales.empty() ? nullptr : mtp_base.k_scales.data,
              mtp_base.v_scales.empty() ? nullptr : mtp_base.v_scales.data, cs, assigned_slots,
              any_evicted);
          if (!st) return st;
          if (direct_uva && any_evicted) {
            st = host::kv_tier_sync_archive_to_compute(kv_tier, g,
                                                       static_cast<int32_t>(mtp_qsa_idx), xs, cs);
            if (!st) return st;
          }
        }

        TensorView empty_k;
        for (int32_t b = 0; b < B; ++b) {
          const int32_t sid = active_ids[static_cast<size_t>(b)];
          const int32_t acc = h_num_acc[b];
          const int32_t roff = acc_row_off[static_cast<size_t>(b)];
          const int32_t sp = mtp_cache_pos[b];
          TensorView d_k_b = d_k.slice_dim0(roff, acc);
          TensorView d_v_b = d_v.slice_dim0(roff, acc);
          TensorView d_idx_k_b = TensorView::make_contiguous(
              static_cast<uint8_t*>(d_idx_k.data) + static_cast<size_t>(roff) * k_row_bytes,
              {1, acc, idx_hkv, idx_hd}, DType::BF16, MemorySpace::Device, dev_id);
          TensorView d_mtp_pos_b = TensorView::make_contiguous(
              buf.d_fin_pos + mtp_pos_off[static_cast<size_t>(b)], {3, acc}, DType::INT32,
              MemorySpace::Device, dev_id);
          auto cache = dev.make_slot_qsa_view(static_cast<int32_t>(mtp_qsa_idx), sid, sp,
                                              max_blocks_per_slot, is_tiered);
          st = kernels::ops::apply_mrope_bf16(d_k_b, empty_k, d_mtp_pos_b, model_cfg.rope_theta,
                                              model_cfg.partial_rotary_factor,
                                              model_cfg.mrope_interleaved, model_cfg.mrope_section,
                                              cs);
          if (!st) return st;
          st = kernels::qsa::qsa_indexer_compress_k_bf16(
              d_idx_k_b, mlw.qsa_idx_k_norm, d_mtp_pos_b, model_cfg.rope_theta,
              model_cfg.mrope_section, model_cfg.rms_norm_eps, cache, sp, cs);
          if (!st) return st;
          st = kernels::qsa::qsa_kv_append(d_k_b, d_v_b, d_idx_k_b, cache, sp, cs);
          if (!st) return st;
        }

        if (is_tiered) {
          dev.kv_write_ev.record(dev.compute_stream);
          dev.kv_write_ev.wait_on(dev.copy_stream);
          st = host::kv_tier_archive_blocks_paged(
              kv_tier, g, static_cast<int32_t>(mtp_qsa_idx), write_phys_ids.data(),
              assigned_slots.data(), static_cast<int32_t>(write_phys_ids.size()),
              mtp_base.k_pool.data, mtp_base.v_pool.data,
              mtp_base.k_scales.empty() ? nullptr : mtp_base.k_scales.data,
              mtp_base.v_scales.empty() ? nullptr : mtp_base.v_scales.data, xs);
          if (!st) return st;
          dev.kv_copy_ev.record(dev.copy_stream);
          dev.kv_copy_ev_recorded = true;
        }
      }

      return dev.compute_stream.synchronize();
    });
  }

  // Complete Batched MTP Speculative Decoding step for B in {2, 3, 4}, K_batch in {1..3}!
  Status step_batched_mtp_decode(const std::vector<int32_t>& active_ids,
                                 uint32_t k_batch,
                                 bool& out_ran) {
    out_ran = false;
    const int32_t B = static_cast<int32_t>(active_ids.size());
    if (B < 2 || B > kMaxBatchedMtpSlots || k_batch == 0 ||
        k_batch > static_cast<uint32_t>(kMaxBatchedMtpK)) {
      return Status::ok();
    }

    ArenaScope scope0(gpus[0].arena);
    ArenaScope scope1(gpus[1].arena);
    BatchedMtpArenaBuffers bufs[2];
    if (!allocate_batched_mtp_arena(0, B, k_batch, bufs[0]) ||
        !allocate_batched_mtp_arena(1, B, k_batch, bufs[1])) {
      // DeviceArena headroom insufficient (e.g. tiny synthetic test arena) -> clean fallback!
      return Status::ok();
    }
    out_ran = true;

    // Ensure GPU streams synchronize before ArenaScope releases temporary arena buffers on error.
    struct ErrorSyncGuard {
      ModelRunner::Impl* self;
      bool armed = true;
      ~ErrorSyncGuard() {
        if (armed) {
          self->gpus[0].compute_stream.synchronize();
          self->gpus[1].compute_stream.synchronize();
        }
      }
    } err_sync_guard{this, true};

    const auto step_t0 = std::chrono::steady_clock::now();
    const bool do_time = profile_timing;
    const int32_t L = static_cast<int32_t>(k_batch) + 1;
    const int32_t M = B * L;

    std::array<int32_t, kMaxBatchedMtpSlots> step_start_pos{};
    std::array<int32_t, kMaxBatchedMtpSlots> mtp_cache_pos{};
    std::array<int32_t, kMaxBatchedMtpSlots> mtp_rope_base{};
    std::array<int32_t, kMaxBatchedMtpSlots> mrope_deltas{};
    std::array<uint32_t, kMaxBatchedMtpSlots> rem_tokens_before{};
    std::array<kernels::ops::SamplingParams, kMaxBatchedMtpSlots> step_sp{};

    for (int32_t b = 0; b < B; ++b) {
      auto& sl = slots[static_cast<size_t>(active_ids[static_cast<size_t>(b)])];
      const auto& greq = sl.req->req;
      step_start_pos[static_cast<size_t>(b)] = static_cast<int32_t>(sl.context.size()) - 1;
      mtp_cache_pos[static_cast<size_t>(b)] = sl.mtp_seq_len;
      mtp_rope_base[static_cast<size_t>(b)] =
          (step_start_pos[static_cast<size_t>(b)] - 1) + sl.mrope_delta;
      mrope_deltas[static_cast<size_t>(b)] = sl.mrope_delta;
      rem_tokens_before[static_cast<size_t>(b)] =
          (greq.max_new_tokens > sl.generated_count) ? (greq.max_new_tokens - sl.generated_count)
                                                     : 1U;
      auto sp = greq.sampling;
      if (sp.temperature > 0.0f) {
        sp.seed = greq.sampling.seed +
                  static_cast<uint64_t>(sl.generated_count) * 0x9e3779b97f4a7c15ULL;
      }
      step_sp[static_cast<size_t>(b)] = sp;
    }

    // 1. Save rollback checkpoints for all B slots + seed d_mtp_h_cur_b
    {
      const auto t0 = std::chrono::steady_clock::now();
      Status st = save_batched_rollback_checkpoints(active_ids, bufs);
      if (!st) return st;
      if (do_time) {
        req_timing.mtp_save_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
      }
    }

    // 2. Batched K_batch-step MTP Draft across all B slots simultaneously
    std::array<std::vector<int32_t>, kMaxBatchedMtpSlots> draft_toks;
    std::array<bool, kMaxBatchedMtpSlots> has_draft_dist{};
    {
      const auto t0 = std::chrono::steady_clock::now();
      Status st = run_batched_mtp_draft_steps(active_ids, k_batch, mtp_cache_pos.data(),
                                              mtp_rope_base.data(), step_sp, bufs, draft_toks,
                                              has_draft_dist);
      if (!st) return st;
      if (do_time) {
        req_timing.mtp_draft_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        req_timing.mtp_draft_steps += static_cast<uint64_t>(B) * static_cast<uint64_t>(k_batch);
      }
    }

    // 3. Stage Slot-Major [B, L, ...] verify inputs (HC-4 embeddings, packed [3, L] mRoPE IDs, Engram)
    std::array<int32_t, kMaxBatchedMtpSlots * (kMaxBatchedMtpK + 1)> verify_tok_ids{};
    std::array<host::EngramBatchedTokenWindow, kMaxBatchedMtpSlots * (kMaxBatchedMtpK + 1)>
        engram_wins;
    auto* pos_stage = static_cast<int32_t*>(h_pos_stage.host_ptr);

    for (int32_t b = 0; b < B; ++b) {
      auto& sl = slots[static_cast<size_t>(active_ids[static_cast<size_t>(b)])];
      for (int32_t dt : draft_toks[static_cast<size_t>(b)]) sl.context.push_back(dt);
      const int32_t sp_b = step_start_pos[static_cast<size_t>(b)];
      const int32_t delta_b = mrope_deltas[static_cast<size_t>(b)];
      int32_t* pos_b = pos_stage + static_cast<size_t>(b) * 3ULL * static_cast<size_t>(L);
      for (int32_t i = 0; i < L; ++i) {
        const int32_t cur_idx = sp_b + i;
        const int32_t row = b * L + i;
        const int32_t cur_tok = sl.context[static_cast<size_t>(cur_idx)];
        verify_tok_ids[static_cast<size_t>(row)] = cur_tok;
        engram_wins[static_cast<size_t>(row)].cur = cur_tok;
        engram_wins[static_cast<size_t>(row)].prev1 =
            (cur_idx >= 1) ? sl.context[static_cast<size_t>(cur_idx - 1)] : model_cfg.eos_token_id;
        engram_wins[static_cast<size_t>(row)].prev2 =
            (cur_idx >= 2) ? sl.context[static_cast<size_t>(cur_idx - 2)] : model_cfg.eos_token_id;
        const int32_t p = sp_b + i + delta_b;
        pos_b[i] = p;
        pos_b[L + i] = p;
        pos_b[2 * L + i] = p;
      }
    }

    // Restore sl.context immediately if verify fails midway
    struct ContextRestoreGuard {
      ModelRunner::Impl* self;
      const std::vector<int32_t>& ids;
      const std::array<int32_t, kMaxBatchedMtpSlots>& sp;
      bool armed = true;
      ~ContextRestoreGuard() {
        if (armed) {
          for (size_t b = 0; b < ids.size(); ++b) {
            self->slots[static_cast<size_t>(ids[b])].context.resize(
                static_cast<size_t>(sp[b] + 1));
          }
        }
      }
    } ctx_guard{this, active_ids, step_start_pos, true};

    gather_hc4_embeddings(verify_tok_ids.data(), M, static_cast<uint16_t*>(h_hc_stage.host_ptr));
    uint64_t engram_ticket = host::engram_prefetch_batched_async(
        engram, engram_wins.data(), M, h_engram_stage.host_ptr);
    HostSyncGate engram_gate;

    // 4. ONE unified 40-layer dual-GPU batched verify pass across all M = B * L tokens!
    Status st = run_dual_gpu([&](int g) -> Status {
      return execute_40_layers_batched_mtp_on_gpu(g, B, L, active_ids.data(), step_start_pos.data(),
                                                  bufs[g], &engram_gate, engram_ticket);
    });
    if (!st) return st;

    // Strip speculative draft tokens before emitting verified accepted tokens
    for (int32_t b = 0; b < B; ++b) {
      slots[static_cast<size_t>(active_ids[static_cast<size_t>(b)])].context.resize(
          static_cast<size_t>(step_start_pos[static_cast<size_t>(b)] + 1));
    }
    ctx_guard.armed = false;

    // 5. Exact per-slot incremental penalties + lossless Leviathan rejection verification on GPU 0!
    auto& dev0 = gpus[0];
    auto& buf0 = bufs[0];
    void* cs0 = dev0.compute_stream.native_handle();
    auto* h_stage_i32 = static_cast<int32_t*>(h_tok_out_stage.host_ptr);
    constexpr int32_t kAccHostOff = 16;
    constexpr int32_t kNumAccHostOff = 32;
    const int32_t k_drafts = static_cast<int32_t>(k_batch);

    {
      const auto ver_t0 = std::chrono::steady_clock::now();
      bool pen_stage_busy = false;
      for (int32_t b = 0; b < B; ++b) {
        auto& sl = slots[static_cast<size_t>(active_ids[static_cast<size_t>(b)])];
        const auto& sp = step_sp[static_cast<size_t>(b)];
        TensorView logits_b = dev0.dec.d_logits.slice_dim0(b * L, L);

        if (has_active_penalties(sp)) {
          if (pen_stage_busy) {
            st = dev0.compute_stream.synchronize();
            if (!st) return st;
          }
          st = apply_slot_penalties_verify(sl, logits_b, draft_toks[static_cast<size_t>(b)], cs0);
          if (!st) return st;
          pen_stage_busy = true;
        }

        std::memcpy(h_stage_i32 + b * k_drafts, draft_toks[static_cast<size_t>(b)].data(),
                    static_cast<size_t>(k_drafts) * sizeof(int32_t));
        TensorView d_draft_b = TensorView::make_contiguous(
            buf0.d_ver_draft + b * k_drafts, {k_drafts}, DType::INT32, MemorySpace::Device,
            static_cast<int8_t>(dev0.device_id));
        TensorView d_acc_b = TensorView::make_contiguous(
            buf0.d_ver_acc + b * L, {L}, DType::INT32, MemorySpace::Device,
            static_cast<int8_t>(dev0.device_id));
        TensorView d_num_acc_b = TensorView::make_contiguous(
            buf0.d_ver_num_acc + b, {1}, DType::INT32, MemorySpace::Device,
            static_cast<int8_t>(dev0.device_id));

        st = cuda_memcpy_async(d_draft_b.data, h_stage_i32 + b * k_drafts,
                               static_cast<size_t>(k_drafts) * sizeof(int32_t),
                               MemorySpace::Device, MemorySpace::PinnedHost, cs0);
        if (!st) return st;

        if (has_draft_dist[static_cast<size_t>(b)] && sp.temperature > 1e-6f && sp.top_k != 1) {
          const size_t dist_base = static_cast<size_t>(b) * static_cast<size_t>(k_drafts);
          st = kernels::ops::mtp_verify_tokens_rejection(
              logits_b, d_draft_b,
              buf0.d_draft_dist_ids + dist_base * kernels::ops::kMaxSamplingDistK,
              buf0.d_draft_dist_probs + dist_base * kernels::ops::kMaxSamplingDistK,
              buf0.d_draft_dist_lens + dist_base, sp, d_acc_b, d_num_acc_b, cs0,
              dev0.d_full_perm);
        } else {
          st = kernels::ops::mtp_verify_tokens(logits_b, d_draft_b, sp, d_acc_b, d_num_acc_b, cs0,
                                               dev0.d_full_perm);
        }
        if (!st) return st;
      }

      st = cuda_memcpy_async(h_stage_i32 + kAccHostOff, buf0.d_ver_acc,
                             static_cast<size_t>(M) * sizeof(int32_t), MemorySpace::PinnedHost,
                             MemorySpace::Device, cs0);
      if (!st) return st;
      st = cuda_memcpy_async(h_stage_i32 + kNumAccHostOff, buf0.d_ver_num_acc,
                             static_cast<size_t>(B) * sizeof(int32_t), MemorySpace::PinnedHost,
                             MemorySpace::Device, cs0);
      if (!st) return st;
      st = dev0.compute_stream.synchronize();
      if (!st) return st;
      if (do_time) {
        req_timing.mtp_verify_sample_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ver_t0)
                .count();
      }
    }

    std::array<int32_t, kMaxBatchedMtpSlots> h_num_acc{};
    std::array<std::vector<int32_t>, kMaxBatchedMtpSlots> accepted_b;
    std::array<std::vector<int32_t>, kMaxBatchedMtpSlots> mtp_sync_toks;
    bool any_partial = false;
    for (int32_t b = 0; b < B; ++b) {
      auto& sl = slots[static_cast<size_t>(active_ids[static_cast<size_t>(b)])];
      const int32_t acc = std::clamp<int32_t>(h_stage_i32[kNumAccHostOff + b], 1, L);
      h_num_acc[static_cast<size_t>(b)] = acc;
      if (acc < L) any_partial = true;

      if (rem_tokens_before[static_cast<size_t>(b)] > 1U) {
        const uint32_t accepted_drafts = static_cast<uint32_t>(acc - 1);
        mtp.record_acceptance(static_cast<uint32_t>(k_drafts), accepted_drafts);
        sl.record_drafts(static_cast<uint32_t>(k_drafts), accepted_drafts);
      }

      accepted_b[static_cast<size_t>(b)].reserve(static_cast<size_t>(acc));
      for (int32_t i = 0; i < acc; ++i) {
        accepted_b[static_cast<size_t>(b)].push_back(h_stage_i32[kAccHostOff + b * L + i]);
      }

      mtp_sync_toks[static_cast<size_t>(b)].reserve(static_cast<size_t>(acc));
      mtp_sync_toks[static_cast<size_t>(b)].push_back(sl.last_tok);
      for (int32_t i = 0; i + 1 < acc; ++i) {
        mtp_sync_toks[static_cast<size_t>(b)].push_back(
            accepted_b[static_cast<size_t>(b)][static_cast<size_t>(i)]);
      }
    }

    // 6. Rollback/replay partial-accept slots + unified batched MTP qsa_caches[10] sync!
    {
      const auto fin_t0 = std::chrono::steady_clock::now();
      st = finalize_batched_mtp_step(active_ids, L, step_start_pos.data(), mtp_cache_pos.data(),
                                     mtp_rope_base.data(), h_num_acc.data(), mrope_deltas.data(),
                                     mtp_sync_toks, bufs);
      if (!st) return st;
      if (do_time) {
        const double fin_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fin_t0)
                .count();
        if (any_partial) {
          req_timing.mtp_rollback_replay_ms += fin_ms;
          req_timing.mtp_rollbacks += 1;
        } else {
          req_timing.mtp_cache_sync_ms += fin_ms;
        }
      }
    }
    err_sync_guard.armed = false;  // Both GPUs synced cleanly inside finalize_batched_mtp_step!

    // 7. Compute true emitted-token throughput & raw step throughput (for real mtp_speedup telemetry!)
    int32_t emitted_est = 0;
    for (int32_t b = 0; b < B; ++b) {
      const auto& sl = slots[static_cast<size_t>(active_ids[static_cast<size_t>(b)])];
      const uint32_t rem = (sl.req->req.max_new_tokens > sl.generated_count)
                               ? (sl.req->req.max_new_tokens - sl.generated_count)
                               : 1U;
      emitted_est += std::min<int32_t>(h_num_acc[static_cast<size_t>(b)], static_cast<int32_t>(rem));
    }

    const double step_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - step_t0).count();
    if (do_time) {
      const double step_ms = step_sec * 1000.0;
      req_timing.decode_total_wall_ms += step_ms;
      req_timing.decode.calls += 1;
      req_timing.decode.tokens += static_cast<uint64_t>(emitted_est);
      req_timing.decode.wall_ms += step_ms;
    }

    const double inst_agg_tps =
        (step_sec > 1e-6) ? (static_cast<double>(emitted_est) / step_sec) : 0.0;
    const double inst_slot_tps = inst_agg_tps / static_cast<double>(B);
    const double inst_raw_agg_tps =
        (step_sec > 1e-6) ? (static_cast<double>(B) / step_sec) : 0.0;
    if (inst_agg_tps > 0.0) {
      if (ema_agg_decode_tps <= 0.0) {
        ema_agg_decode_tps = inst_agg_tps;
        ema_slot_decode_tps = inst_slot_tps;
        ema_raw_agg_tps = inst_raw_agg_tps;
      } else {
        constexpr double kAlpha = 0.25;
        ema_agg_decode_tps = kAlpha * inst_agg_tps + (1.0 - kAlpha) * ema_agg_decode_tps;
        ema_slot_decode_tps = kAlpha * inst_slot_tps + (1.0 - kAlpha) * ema_slot_decode_tps;
        ema_raw_agg_tps =
            (ema_raw_agg_tps <= 0.0)
                ? inst_raw_agg_tps
                : (kAlpha * inst_raw_agg_tps + (1.0 - kAlpha) * ema_raw_agg_tps);
      }
    }

    // 8. Advance every slot cleanly and stream all accepted tokens live!
    bool any_finished = false;
    uint32_t max_gen = 0;
    for (int32_t b = 0; b < B; ++b) {
      auto& sl = slots[static_cast<size_t>(active_ids[static_cast<size_t>(b)])];
      const int32_t acc = h_num_acc[static_cast<size_t>(b)];
      sl.qsa_seq_len = step_start_pos[static_cast<size_t>(b)] + acc;
      sl.mtp_seq_len = mtp_cache_pos[static_cast<size_t>(b)] + acc;
      sl.decode_steps += 1;

      const auto& acc_vec = accepted_b[static_cast<size_t>(b)];
      bool slot_finished = false;
      for (size_t i = 0; i < acc_vec.size(); ++i) {
        int32_t tok = acc_vec[i];
        apply_thinking_budget_override(sl, tok);
        sl.context.push_back(tok);
        sl.generated_tok_counts[tok] += 1;
        sl.last_tok = tok;
        sl.generated_count += 1;
        if (do_time) req_timing.generated_tokens += 1;
        max_gen = std::max(max_gen, sl.generated_count);

        const bool stop_now = is_stop_token(sl, tok) ||
                              sl.generated_count >= sl.req->req.max_new_tokens ||
                              sl.context.size() >= rt_cfg.max_context ||
                              (sl.req && sl.req->is_cancelled());
        emit_slot_token(sl, tok, stop_now, is_stop_token(sl, tok) ? "stop" : "length",
                        ema_agg_decode_tps, ema_slot_decode_tps, ema_raw_agg_tps);
        if (stop_now) {
          complete_and_free_slot(sl, Status::ok());
          any_finished = true;
          slot_finished = true;
          break;
        }
      }
      if (!slot_finished && (sl.generated_count <= 16 || sl.generated_count % 4 == 0)) {
        update_slot_snapshot(sl);
      }
    }
    if (!any_finished && (max_gen % 4 == 0)) {
      publish_telemetry();
    }
    return Status::ok();
  }

  // True Batched Decode Step for B >= 2 active slots (dispatches to Batched MTP for B=2..4!)
  Status step_batched_decode(const std::vector<int32_t>& decoding_slots) {
    // Every active slot gets a turn. Keep explicit-seed speculative streams
    // on their own RNG schedule, including the lengths of rejection draws.
    std::vector<int32_t> pending;
    pending.reserve(decoding_slots.size());
    for (int32_t sid : decoding_slots) {
      auto& sl = slots[static_cast<size_t>(sid)];
      if (!sl.req) continue;
      const auto& req = sl.req->req;
      const bool greedy = req.sampling.temperature <= 1e-6f || req.sampling.top_k == 1;
      if (!greedy && req.explicit_seed && effective_mtp_steps(sl) != 0) {
        if (sl.req->is_cancelled()) {
          complete_and_free_slot(sl, Status::ok());
          continue;
        }
        auto st = step_single_slot_decode(sl);
        if (!st) complete_and_free_slot(sl, std::move(st));
      } else {
        pending.push_back(sid);
      }
    }
    if (pending.empty()) return Status::ok();
    // The projections tile internally, keeping all active rows together for
    // attention, PHB exchange and the row-independent MoE kernels.
    return step_decode_group(pending);
  }

  Status step_decode_group(const std::vector<int32_t>& decoding_slots) {
    // 1. Ensure physical blocks exist for every active slot's next token
    std::vector<int32_t> active_ids;
    active_ids.reserve(decoding_slots.size());
    for (int32_t sid : decoding_slots) {
      auto& sl = slots[static_cast<size_t>(sid)];
      if (sl.req && sl.req->is_cancelled()) {
        complete_and_free_slot(sl, Status::ok());
        continue;
      }
      const int32_t req_toks = sl.qsa_seq_len + 1;
      if (!ensure_and_sync_slot_blocks(sid, req_toks)) {
        // Pool completely full across concurrent conversations -> finish cleanly with sentinel (-1)!
        emit_slot_token(sl, -1, true, "length", 0.0, 0.0, 0.0);
        complete_and_free_slot(sl, Status::ok());
        continue;
      }
      active_ids.push_back(sid);
    }

    const int32_t B = static_cast<int32_t>(active_ids.size());
    if (B == 0) return Status::ok();
    if (B == 1) return step_single_slot_decode(slots[static_cast<size_t>(active_ids[0])]);

    // 1b. Fast Batched MTP Speculative Decoding Path for B in {2, 3, 4} when all active slots
    //     have MTP enabled, synced layer-10 KV, and sufficient KV/context headroom!
    if (B >= 2 && B <= kMaxBatchedMtpSlots && gpus[0].mtp_weights.available &&
        gpus[0].dec.allocated && h_bmtp_ctrl_stage.host_ptr != nullptr) {
      bool all_mtp_ready = true;
      bool contains_greedy = false;
      uint32_t min_cap = kMaxBatchedMtpK;
      uint32_t max_rem_k = 0;
      for (int32_t sid : active_ids) {
        const auto& sl = slots[static_cast<size_t>(sid)];
        const uint32_t slot_k = effective_mtp_steps(sl);
        if (slot_k == 0 || !sl.mtp_full_synced || !sl.mtp_ready_for_draft || !sl.req) {
          all_mtp_ready = false;
          break;
        }
        const auto& greq = sl.req->req;
        contains_greedy |= greq.sampling.temperature <= 1e-6f || greq.sampling.top_k == 1;
        const uint32_t rem_tokens = (greq.max_new_tokens > sl.generated_count)
                                        ? (greq.max_new_tokens - sl.generated_count)
                                        : 0U;
        const uint32_t ctx_rem =
            (rt_cfg.max_context > static_cast<uint32_t>(sl.context.size()))
                ? (rt_cfg.max_context - static_cast<uint32_t>(sl.context.size()))
                : 0U;
        if (rem_tokens == 0 || ctx_rem <= 1) {
          all_mtp_ready = false;
          break;
        }
        if (rem_tokens > 1) {
          max_rem_k = std::max(max_rem_k, rem_tokens - 1);
        }
        uint32_t cap = std::min<uint32_t>(slot_k, ctx_rem - 1);
        if (greq.thinking_budget_tokens > 0) {
          if (sl.in_thinking) {
            const int32_t think_rem =
                std::max<int32_t>(0, greq.thinking_budget_tokens - sl.thinking_tokens_generated);
            if (think_rem <= 1) {
              cap = 0;
            } else {
              cap = std::min<uint32_t>(cap, static_cast<uint32_t>(think_rem - 1));
            }
          } else if (sl.thinking_tokens_generated < greq.thinking_budget_tokens) {
            const int32_t think_rem = greq.thinking_budget_tokens - sl.thinking_tokens_generated;
            cap = std::min<uint32_t>(cap, static_cast<uint32_t>(think_rem));
          }
        }
        min_cap = std::min(min_cap, cap);
      }

      uint32_t k_batch = (all_mtp_ready && min_cap >= 1 && max_rem_k >= 1)
                             ? MtpScheduler::choose_batched_k(std::min(min_cap, max_rem_k), B,
                                                              contains_greedy)
                             : 0U;
      while (k_batch >= 1) {
        bool all_blocks_ok = true;
        for (int32_t sid : active_ids) {
          const auto& sl = slots[static_cast<size_t>(sid)];
          const int32_t sp = static_cast<int32_t>(sl.context.size()) - 1;
          const int32_t need = std::max(sp, sl.mtp_seq_len) + static_cast<int32_t>(k_batch) + 1;
          if (!ensure_and_sync_slot_blocks(sid, need)) {
            all_blocks_ok = false;
            break;
          }
        }
        if (all_blocks_ok) break;
        --k_batch;
      }

      if (k_batch >= 1) {
        bool ran_bmtp = false;
        Status bmtp_st = step_batched_mtp_decode(active_ids, k_batch, ran_bmtp);
        if (ran_bmtp) return bmtp_st;
      }
    }

    // Only invalidate MTP sync once we actually execute a non-MTP multi-slot B>=2 batched step.
    for (int32_t sid : active_ids) {
      auto& sl = slots[static_cast<size_t>(sid)];
      sl.mtp_full_synced = false;
      sl.mtp_ready_for_draft = false;
    }

    // 2. ONE unified 40-layer dual-GPU batched forward pass (M = B)!
    const auto step_t0 = std::chrono::steady_clock::now();
    const bool greedy_shards = std::all_of(active_ids.begin(), active_ids.end(), [&](int sid) {
      return can_reduce_greedy_shards(slots[static_cast<size_t>(sid)].req->req.sampling);
    });
    Status st = forward_40_layers_batched(active_ids, greedy_shards);
    if (!st) return st;

    auto* h_toks = static_cast<int32_t*>(h_tok_out_stage.host_ptr);
    if (greedy_shards) {
      const auto* results = static_cast<const kernels::ops::GreedyShard*>(h_greedy_shards.host_ptr);
      for (int b = 0; b < B; ++b) {
        h_toks[b] = kernels::ops::merge_greedy_shards(results + b, model_cfg.vocab_size / 2, B,
                                                      frspec_active());
      }
    } else {
      // Mixed batches preserve row-specific penalties and RNG on rank 0.
      auto& dev0 = gpus[0];
      void* cs0 = dev0.compute_stream.native_handle();
      bool all_greedy = true;
      bool pen_stage_busy = false;
      for (int32_t b = 0; b < B; ++b) {
        auto& sl = slots[static_cast<size_t>(active_ids[static_cast<size_t>(b)])];
        const auto& sp = sl.req->req.sampling;
        if (sp.temperature > 0.0f) all_greedy = false;
        if (has_active_penalties(sp)) {
          if (pen_stage_busy) {
            // Ensure prior slot's H2D penalty upload completed before reusing h_pen_ids_stage!
            st = dev0.compute_stream.synchronize();
            if (!st) return st;
          }
          st = apply_slot_penalties(sl, dev0.dec.d_logits.slice_dim0(b, 1), cs0);
          if (!st) return st;
          pen_stage_busy = true;
        }
      }

      TensorView d_tok_b = dev0.dec.d_tok_out.slice_dim0(0, B);
      if (all_greedy) {
        kernels::ops::SamplingParams greedy;
        greedy.temperature = 0.0f;
        st = kernels::ops::sample_tokens(dev0.dec.d_logits.slice_dim0(0, B), greedy, d_tok_b, cs0,
                                         dev0.d_full_perm);
        if (!st) return st;
      } else {
        for (int32_t b = 0; b < B; ++b) {
          const auto& sl = slots[static_cast<size_t>(active_ids[static_cast<size_t>(b)])];
          auto sp = sl.req->req.sampling;
          if (sp.temperature > 0.0f) {
            sp.seed = sl.req->req.sampling.seed +
                      static_cast<uint64_t>(sl.generated_count) * 0x9e3779b97f4a7c15ULL;
          }
          TensorView out_tok_b = dev0.dec.d_tok_out.slice_dim0(b, 1);
          st = kernels::ops::sample_tokens(dev0.dec.d_logits.slice_dim0(b, 1), sp, out_tok_b, cs0,
                                           dev0.d_full_perm);
          if (!st) return st;
        }
      }

      st = cuda_memcpy_async(h_toks, d_tok_b.data, static_cast<size_t>(B) * sizeof(int32_t),
                             MemorySpace::PinnedHost, MemorySpace::Device, cs0);
      if (!st) return st;
      st = dev0.compute_stream.synchronize();
      if (!st) return st;
    }

    const double step_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - step_t0).count();
    if (profile_timing) {
      const double step_ms = step_sec * 1000.0;
      req_timing.decode_total_wall_ms += step_ms;
      req_timing.decode.calls += 1;
      req_timing.decode.tokens += static_cast<uint64_t>(B);
      req_timing.decode.wall_ms += step_ms;
      req_timing.generated_tokens += static_cast<uint64_t>(B);
    }
    const double inst_agg_tps =
        (step_sec > 1e-6) ? (static_cast<double>(B) / step_sec) : 0.0;
    const double inst_slot_tps = inst_agg_tps / static_cast<double>(B);
    if (inst_agg_tps > 0.0) {
      if (ema_agg_decode_tps <= 0.0) {
        ema_agg_decode_tps = inst_agg_tps;
        ema_slot_decode_tps = inst_slot_tps;
      } else {
        constexpr double kAlpha = 0.25;
        ema_agg_decode_tps = kAlpha * inst_agg_tps + (1.0 - kAlpha) * ema_agg_decode_tps;
        ema_slot_decode_tps = kAlpha * inst_slot_tps + (1.0 - kAlpha) * ema_slot_decode_tps;
      }
      ema_raw_agg_tps = ema_agg_decode_tps;
    }

    // 4. Advance all B slots and stream tokens live to each HTTP SSE thread immediately!
    bool any_finished = false;
    uint32_t max_gen = 0;
    for (int32_t b = 0; b < B; ++b) {
      auto& sl = slots[static_cast<size_t>(active_ids[static_cast<size_t>(b)])];
      int32_t tok = h_toks[b];
      apply_thinking_budget_override(sl, tok);
      sl.qsa_seq_len += 1;
      sl.context.push_back(tok);
      sl.generated_tok_counts[tok] += 1;
      sl.last_tok = tok;
      sl.generated_count += 1;
      sl.decode_steps += 1;
      max_gen = std::max(max_gen, sl.generated_count);

      const bool stop_now = is_stop_token(sl, tok) ||
                            sl.generated_count >= sl.req->req.max_new_tokens ||
                            sl.context.size() >= rt_cfg.max_context ||
                            (sl.req && sl.req->is_cancelled());
      emit_slot_token(sl, tok, stop_now, is_stop_token(sl, tok) ? "stop" : "length",
                      ema_agg_decode_tps, ema_slot_decode_tps, ema_agg_decode_tps);
      if (stop_now) {
        complete_and_free_slot(sl, Status::ok());
        any_finished = true;
      } else if (sl.generated_count % 4 == 0) {
        update_slot_snapshot(sl);
      }
    }
    if (!any_finished && (max_gen % 4 == 0)) {
      publish_telemetry();
    }
    return Status::ok();
  }

  void scheduler_loop() {
    std::vector<int32_t> newly_admitted, decoding_slots, prefilling_slots;
    newly_admitted.reserve(max_slots);
    decoding_slots.reserve(max_slots);
    prefilling_slots.reserve(max_slots);
    bool awaiting_burst = false;
    while (true) {
      const bool joined_burst = awaiting_burst;
      awaiting_burst = false;
      // 1. Reap cancelled slots & cancelled queued entries, handle pause/shutdown, and admit FIFO requests
      newly_admitted.clear();
      {
        std::unique_lock<std::mutex> lock(sched_mu);
        for (int32_t s = 0; s < max_slots; ++s) {
          auto& sl = slots[static_cast<size_t>(s)];
          if (sl.phase != SlotState::Phase::Free && sl.req && sl.req->is_cancelled()) {
            lock.unlock();
            complete_and_free_slot(sl, Status::ok());
            lock.lock();
          }
        }
        // Purge ALL cancelled requests anywhere in pending_queue (not just front!)
        if (!pending_queue.empty()) {
          bool purged_any = false;
          for (auto it = pending_queue.begin(); it != pending_queue.end();) {
            if ((*it)->is_cancelled()) {
              (*it)->finish(Status::ok());
              it = pending_queue.erase(it);
              purged_any = true;
            } else {
              ++it;
            }
          }
          if (purged_any) {
            queued_requests.store(static_cast<uint32_t>(pending_queue.size()));
            cancel_drain_cv.notify_all();
          }
        }

        if (stop_scheduler) {
          for (int32_t s = 0; s < max_slots; ++s) {
            auto& sl = slots[static_cast<size_t>(s)];
            if (sl.phase != SlotState::Phase::Free) {
              lock.unlock();
              complete_and_free_slot(sl, Status::error("ModelRunner shutting down"));
              lock.lock();
            }
          }
          while (!pending_queue.empty()) {
            auto r = pending_queue.front();
            pending_queue.pop_front();
            r->finish(Status::error("ModelRunner shutting down"));
          }
          queued_requests.store(0);
          active_requests.store(0);
          active_batch_size.store(0);
          cancel_drain_cv.notify_all();
          break;
        }

        uint32_t cur_active = count_active_slots_unlocked();

        // Pause drain for safe switch_profile()
        if (pause_requested && cur_active == 0) {
          scheduler_paused = true;
          pause_cv.notify_all();
          sched_cv.wait(lock, [this]() { return !pause_requested || stop_scheduler; });
          scheduler_paused = false;
          continue;
        }

        // Non-HOL admission with bounded aging:
        // Prefer FIFO head when it fits shared KV blocks; if head cannot fit yet, scan queued
        // requests for smaller prompts that DO fit (up to kMaxHolBypasses / kMaxHolWaitSec on
        // head so large prompts never starve!).
        const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
        constexpr uint32_t kMaxHolBypasses = 8;
        constexpr double kMaxHolWaitSec = 30.0;
        while (!pause_requested && cur_active < static_cast<uint32_t>(max_slots) &&
               !pending_queue.empty()) {
          while (!pending_queue.empty() && pending_queue.front()->is_cancelled()) {
            auto c = pending_queue.front();
            pending_queue.pop_front();
            c->finish(Status::ok());
            queued_requests.store(static_cast<uint32_t>(pending_queue.size()));
          }
          if (pending_queue.empty()) break;

          int32_t prefill_deficit = 0;
          for (int32_t s = 0; s < max_slots; ++s) {
            const auto& active_sl = slots[static_cast<size_t>(s)];
            if (active_sl.phase == SlotState::Phase::Prefilling && active_sl.prompt_len > 0) {
              const int32_t need_b = (active_sl.prompt_len + blk_sz - 1) / blk_sz;
              const int32_t have_b = block_allocator.slot_blocks(s);
              if (need_b > have_b) prefill_deficit += (need_b - have_b);
            }
          }
          const int32_t eff_free = block_allocator.free_blocks() - prefill_deficit;

          auto can_admit_req = [&](const PendingRequest& r) -> bool {
            const int32_t prompt_blks = static_cast<int32_t>(
                (r.req.prompt_tokens.size() + static_cast<size_t>(blk_sz) - 1) /
                static_cast<size_t>(blk_sz));
            const int32_t eff_headroom =
                (cur_active == 0)
                    ? 0
                    : std::min<int32_t>(64, std::max<int32_t>(0, max_blocks_per_slot - prompt_blks));
            return block_allocator.can_admit(prompt_blks, static_cast<int32_t>(cur_active), 64) &&
                   eff_free >= (prompt_blks + eff_headroom);
          };

          size_t chosen_idx = pending_queue.size();
          if (can_admit_req(*pending_queue.front())) {
            chosen_idx = 0;
          } else {
            const double head_wait_sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              pending_queue.front()->enqueue_time)
                    .count();
            const bool allow_bypass =
                (pending_queue.front()->bypass_count < kMaxHolBypasses) &&
                (head_wait_sec < kMaxHolWaitSec);
            if (allow_bypass) {
              for (size_t qi = 1; qi < pending_queue.size(); ++qi) {
                if (pending_queue[qi]->is_cancelled()) continue;
                if (can_admit_req(*pending_queue[qi])) {
                  chosen_idx = qi;
                  break;
                }
              }
            }
          }
          if (chosen_idx >= pending_queue.size()) break;

          int32_t free_sid = -1;
          for (int32_t s = 0; s < max_slots; ++s) {
            if (slots[static_cast<size_t>(s)].phase == SlotState::Phase::Free) {
              free_sid = s;
              break;
            }
          }
          if (free_sid < 0) break;

          for (size_t skipped = 0; skipped < chosen_idx; ++skipped) {
            pending_queue[skipped]->bypass_count += 1;
          }
          auto chosen_req = pending_queue[chosen_idx];
          pending_queue.erase(pending_queue.begin() + static_cast<ptrdiff_t>(chosen_idx));
          auto& sl = slots[static_cast<size_t>(free_sid)];
          sl.clear_for_free();
          sl.slot_id = free_sid;
          sl.phase = SlotState::Phase::Prefilling;
          sl.prompt_len = static_cast<int32_t>(chosen_req->req.prompt_tokens.size());
          sl.req = std::move(chosen_req);
          sl.admit_time = std::chrono::steady_clock::now();
          active_slot_reqs[static_cast<size_t>(free_sid)] = sl.req;
          {
            auto& snap = slot_snapshots[static_cast<size_t>(free_sid)];
            snap.slot_id = free_sid;
            snap.request_id = sl.req->req.request_id;
            snap.phase = "prefilling";
            snap.prompt_tokens = static_cast<uint32_t>(sl.prompt_len);
            snap.prefill_pos = 0;
            snap.generated_tokens = 0;
            snap.max_new_tokens = sl.req->req.max_new_tokens;
            snap.elapsed_ms = 0.0;
            snap.stream = sl.req->req.stream;
          }
          newly_admitted.push_back(free_sid);
          ++cur_active;

          active_requests.store(cur_active);
          active_batch_size.store(cur_active);
          queued_requests.store(static_cast<uint32_t>(pending_queue.size()));
          if (telemetry) host::telemetry_record_request(*telemetry);
        }

        if (cur_active == 0) {
          ema_agg_decode_tps = 0.0;
          ema_slot_decode_tps = 0.0;
          ema_raw_agg_tps = 0.0;
          sched_cv.wait(lock, [this]() {
            return stop_scheduler || pause_requested || !pending_queue.empty();
          });
          continue;
        }
      }

      if (!newly_admitted.empty()) {
        if (count_active_slots_unlocked() == newly_admitted.size()) {
          req_timing.reset();
        }
        publish_telemetry();
      }

      // 2. Initialize any newly admitted slots (Vision encode + mRoPE + Radix restore)
      const uint32_t cur_active_now = count_active_slots_unlocked();
      for (int32_t s = 0; s < max_slots; ++s) {
        if (slots[static_cast<size_t>(s)].phase != SlotState::Phase::Free) {
          slots[static_cast<size_t>(s)].peak_batch_size =
              std::max(slots[static_cast<size_t>(s)].peak_batch_size, cur_active_now);
        }
      }
      for (int32_t sid : newly_admitted) {
        auto& sl = slots[static_cast<size_t>(sid)];
        if (sl.phase == SlotState::Phase::Free) continue;
        if (sl.req && sl.req->is_cancelled()) {
          complete_and_free_slot(sl, Status::ok());
          continue;
        }
        Status ist = initialize_admitted_slot(sl, cur_active_now);
        if (!ist) {
          complete_and_free_slot(sl, std::move(ist));
        } else if (sl.req && sl.req->is_cancelled()) {
          complete_and_free_slot(sl, Status::ok());
        }
      }

      // Apply the same threshold when admitting a burst and selecting its
      // first tile. Otherwise a long prompt just under 1K can monopolize both
      // GPUs before a concurrent short prompt reaches the scheduler.
      constexpr int32_t kLongTileTokens = 512;
      auto long_first_tile = [&](const SlotState& sl) {
        return rt_cfg.prefill_chunk_size > kLongTileTokens &&
               sl.prompt_len - sl.prefill_pos > kLongTileTokens;
      };
      // One bounded window from enqueue. Hits and ongoing streams never wait.
      if (max_slots > 1 && cur_active_now == 1 && newly_admitted.size() == 1) {
        const auto& first = slots[static_cast<size_t>(newly_admitted.front())];
        if (first.req && long_first_tile(first)) {
          const auto deadline = first.req->enqueue_time + std::chrono::milliseconds(12);
          std::unique_lock<std::mutex> lock(sched_mu);
          if (sched_cv.wait_until(lock, deadline, [&]() {
                return stop_scheduler || pause_requested || !pending_queue.empty() ||
                       first.req->is_cancelled();
              })) {
            awaiting_burst = !pending_queue.empty();
            continue;
          }
        }
      }

      // 3. Interleave prefill with decode without changing any prompt's tile boundaries.
      decoding_slots.clear();
      prefilling_slots.clear();
      for (int32_t s = 0; s < max_slots; ++s) {
        auto& sl = slots[static_cast<size_t>(s)];
        if (sl.phase != SlotState::Phase::Free && sl.req && sl.req->is_cancelled()) {
          complete_and_free_slot(sl, Status::ok());
          continue;
        }
        if (sl.phase == SlotState::Phase::Decoding) decoding_slots.push_back(s);
        else if (sl.phase == SlotState::Phase::Prefilling) prefilling_slots.push_back(s);
      }

      // Let the first arrival decode immediately. Under a burst of short
      // prompts, admit up to two more between decode steps. Stop after one
      // if it took longer than a typical short prefill on the dual 3060.
      // Never coalesce long, partially restored or multimedia requests.
      const bool pair_short = !decoding_slots.empty() && prefilling_slots.size() >= 2 &&
          decoding_slots.size() + prefilling_slots.size() >= 5 &&
          std::all_of(prefilling_slots.begin(), prefilling_slots.end(), [&](int32_t s) {
            const auto& p = slots[static_cast<size_t>(s)];
            return p.prefill_pos == 0 && p.prompt_len <= 64 &&
                   p.prompt_len <= static_cast<int32_t>(rt_cfg.prefill_chunk_size) &&
                   p.h_vis_embeddings.empty() && p.snapshot_targets.empty();
          });
      using Clock = std::chrono::steady_clock;
      const auto deadline = pair_short ? Clock::now() + std::chrono::milliseconds(36)
                                       : Clock::time_point{};
      const int turns = prefilling_slots.empty() ? 0 : (pair_short ? 2 : 1);
      for (int turn = 0; turn < turns; ++turn) {
        if (turn && Clock::now() >= deadline) break;
        int32_t chosen_pf = prefilling_slots[0];
        for (int32_t off = 0; off < max_slots; ++off) {
          int32_t cand = (next_prefill_rr + off) % max_slots;
          if (slots[static_cast<size_t>(cand)].phase == SlotState::Phase::Prefilling) {
            chosen_pf = cand;
            next_prefill_rr = (cand + 1) % max_slots;
            break;
          }
        }
        // For a fresh burst, finish one short chat before starting a long
        // prompt. Only reorder once, then round robin protects the long one.
        if (decoding_slots.empty() && prefilling_slots.size() > 1 &&
            (joined_burst || newly_admitted.size() == prefilling_slots.size())) {
          if (long_first_tile(slots[static_cast<size_t>(chosen_pf)])) {
            for (int32_t id : prefilling_slots) {
              const auto& candidate = slots[static_cast<size_t>(id)];
              if (candidate.prompt_len - candidate.prefill_pos <= 128) {
                chosen_pf = id;
                next_prefill_rr = (id + 1) % max_slots;
                break;
              }
            }
          }
        }
        auto& sl = slots[static_cast<size_t>(chosen_pf)];
        if (sl.req && sl.req->is_cancelled()) {
          complete_and_free_slot(sl, Status::ok());
        } else {
          Status pst = step_prefill_chunk(sl);
          if (!pst) {
            complete_and_free_slot(sl, std::move(pst));
          } else if (sl.phase != SlotState::Phase::Free && sl.req && sl.req->is_cancelled()) {
            complete_and_free_slot(sl, Status::ok());
          }
        }
      }

      // 4. Decode every active slot, including the newly prefilled ones.
      decoding_slots.clear();
      for (int32_t s = 0; s < max_slots; ++s) {
        auto& sl = slots[static_cast<size_t>(s)];
        if (sl.phase == SlotState::Phase::Decoding) {
          if (sl.req && sl.req->is_cancelled()) {
            complete_and_free_slot(sl, Status::ok());
            continue;
          }
          decoding_slots.push_back(s);
        }
      }
      if (decoding_slots.size() == 1) {
        auto& sl = slots[static_cast<size_t>(decoding_slots[0])];
        Status dst = step_single_slot_decode(sl);
        if (!dst) {
          complete_and_free_slot(sl, std::move(dst));
        }
      } else if (decoding_slots.size() >= 2) {
        Status dst = step_batched_decode(decoding_slots);
        if (!dst) {
          for (int32_t sid : decoding_slots) {
            if (slots[static_cast<size_t>(sid)].phase != SlotState::Phase::Free) {
              complete_and_free_slot(slots[static_cast<size_t>(sid)], dst);
            }
          }
        }
      }
    }
  }

  // Initialize lazy CUDA modules and library handles before reporting
  // readiness. Never submit this synthetic prefill to the request queue,
  // sample it, or publish any resulting KV or logits in the prompt cache.
  Status warm_prefill() {
    const int32_t n = std::min<uint32_t>({37U, rt_cfg.prefill_chunk_size, rt_cfg.max_context});
    if (n <= 0 || !has_pack) return Status::ok();
    // Reset clears the device indexer row. Populate its mapping afterwards.
    auto st = reset_slot_device_states(0);
    if (!st) return st;
    if (!ensure_and_sync_slot_blocks(0, n)) return Status::error("Failed to reserve warmup blocks");
    std::vector<int32_t> tokens(n), positions(n * 3);
    for (int i = 0; i < n; ++i) {
      tokens[i] = i % model_cfg.vocab_size;
      positions[i] = positions[n + i] = positions[2 * n + i] = i;
    }
    TensorView logits[2] = {gpus[0].dec.d_logits.slice_dim0(0, 1),
                            gpus[1].dec.d_logits.slice_dim0(0, 1)};
    TensorView unused[2];
    st = forward_40_layers(0, tokens.data(), n, 0, n, positions.data(), true, logits, unused);
    const bool drained = release_slot_resources(0);
    const auto reset = reset_slot_device_states(0);
    req_timing.reset();
    if (!st) return st;
    return drained ? reset : Status::error("Failed to drain warmup blocks");
  }

  void start_scheduler() {
    if (scheduler_thread.joinable()) return;
    stop_scheduler = false;
    pause_requested = false;
    scheduler_paused = false;
    for (int32_t s = 0; s < kMaxSlots; ++s) {
      slots[static_cast<size_t>(s)].clear_for_free();
      slots[static_cast<size_t>(s)].slot_id = s;
    }
    scheduler_thread = std::thread([this]() { scheduler_loop(); });
  }

  void stop_scheduler_thread() {
    if (!scheduler_thread.joinable()) return;
    {
      std::lock_guard<std::mutex> lock(sched_mu);
      stop_scheduler = true;
      pause_requested = false;
    }
    sched_cv.notify_all();
    pause_cv.notify_all();
    scheduler_thread.join();
  }

  void pause_scheduler() {
    if (!scheduler_thread.joinable()) return;
    std::unique_lock<std::mutex> lock(sched_mu);
    pause_requested = true;
    sched_cv.notify_all();
    pause_cv.wait(lock, [this]() { return scheduler_paused || stop_scheduler; });
  }

  void resume_scheduler() {
    if (!scheduler_thread.joinable()) return;
    {
      std::lock_guard<std::mutex> lock(sched_mu);
      pause_requested = false;
    }
    sched_cv.notify_all();
  }
};

ModelRunner::ModelRunner() = default;
ModelRunner::~ModelRunner() { shutdown(); }

Status ModelRunner::init(const RuntimeConfig& rt_cfg, host::TelemetryCollector* telemetry) {
  shutdown();
  impl_ = std::make_unique<Impl>();
  impl_->rt_cfg = rt_cfg;
  apply_profile_defaults(impl_->rt_cfg);
  impl_->model_cfg.ensure_default_layer_types();
  impl_->telemetry = telemetry;
  impl_->max_slots = static_cast<int32_t>(
      std::clamp<uint32_t>(impl_->rt_cfg.max_batch_size, 1u, RuntimeConfig::kMaxSupportedBatchSize));
  {
    const int32_t blk_sz = std::max<int32_t>(1, impl_->model_cfg.qsa_block_size);
    impl_->max_blocks_per_slot = static_cast<int32_t>(
        (impl_->rt_cfg.max_context + static_cast<uint32_t>(blk_sz) - 1) /
        static_cast<uint32_t>(blk_sz));
    impl_->block_allocator.init(impl_->max_slots, impl_->max_blocks_per_slot);
  }
  const char* venv = std::getenv("AIT_VERBOSE_LOG");
  impl_->verbose_log = impl_->rt_cfg.verbose || (venv && venv[0] != '\0' && venv[0] != '0');
  const char* pt = std::getenv("AIT_PROFILE_TIMING");
  if (pt && pt[0] != '\0') {
    impl_->profile_timing = (pt[0] != '0');
  } else if (impl_->verbose_log) {
    impl_->profile_timing = true;
  }
  if (impl_->verbose_log) {
    impl_->log_diag("ait-init",
                    "verbose logging enabled (profile_timing=" +
                        std::to_string(impl_->profile_timing ? 1 : 0) + ")",
                    true);
  }

  for (int g = 0; g < 2; ++g) {
    impl_->gpus[static_cast<size_t>(g)].device_id = rt_cfg.gpu_ids[static_cast<size_t>(g)];
    impl_->gpus[static_cast<size_t>(g)].worker.start(rt_cfg.gpu_ids[static_cast<size_t>(g)]);
  }

  impl_->vision_preproc.init(impl_->model_cfg.vision, impl_->pinned_pool);
  if (impl_->rt_cfg.enable_radix_cache) {
    impl_->radix_cache.init(impl_->model_cfg, impl_->rt_cfg);
  }
  impl_->mtp.init(impl_->model_cfg, impl_->rt_cfg);

  if (rt_cfg.pack_dir.empty()) {
    const uint32_t V = static_cast<uint32_t>(std::max<int32_t>(0, impl_->model_cfg.vocab_size));
    const uint32_t dv = impl_->rt_cfg.draft_vocab_size;
    if (dv > 0 && dv < V && (dv % 128u) == 0u) {
      impl_->frspec_vocab.vocab_size = static_cast<int32_t>(V);
      impl_->frspec_vocab.draft_vocab_size = static_cast<int32_t>(dv);
    }
    impl_->frspec_runtime_enabled.store(impl_->frspec_active(), std::memory_order_release);
    impl_->suffix_max_draft_unclamped = std::clamp<uint32_t>(impl_->rt_cfg.suffix_max_draft, 1u, 63u);
    impl_->suffix_spec_runtime.store(impl_->rt_cfg.enable_suffix_spec, std::memory_order_release);
    impl_->suffix_burst_runtime.store(impl_->rt_cfg.enable_suffix_burst, std::memory_order_release);
    SuffixDraftConfig scfg;
    scfg.enabled = impl_->rt_cfg.enable_suffix_spec;
    scfg.enable_burst = impl_->rt_cfg.enable_suffix_burst;
    scfg.max_draft = static_cast<int32_t>(impl_->suffix_max_draft_unclamped);
    impl_->suffix_drafter.configure(scfg);
    const auto i8_pol = resolve_int8_prefill_policy(impl_->rt_cfg);
    impl_->rt_cfg.enable_int8_prefill = i8_pol.enabled;
    set_int8_prefill_policy(i8_pol);
    impl_->ready.store(false);
    impl_->has_pack = false;
    impl_->publish_telemetry();
    return Status::ok();
  }

  Status st = impl_->pack.open(rt_cfg.pack_dir);
  if (!st) return st;
  impl_->model_cfg = impl_->pack.manifest().model_config;
  impl_->model_cfg.ensure_default_layer_types();
  impl_->has_pack = true;
  impl_->deltanet_layer_indices.clear();
  impl_->qsa_layer_indices.clear();
  for (int32_t l = 0; l < impl_->model_cfg.num_hidden_layers; ++l) {
    if (impl_->model_cfg.is_deltanet_layer(l)) {
      impl_->deltanet_layer_indices.push_back(l);
    } else {
      impl_->qsa_layer_indices.push_back(l);
    }
  }
  {
    const int32_t blk_sz = std::max<int32_t>(1, impl_->model_cfg.qsa_block_size);
    impl_->max_blocks_per_slot = static_cast<int32_t>(
        (impl_->rt_cfg.max_context + static_cast<uint32_t>(blk_sz) - 1) /
        static_cast<uint32_t>(blk_sz));
    impl_->block_allocator.init(impl_->max_slots, impl_->max_blocks_per_slot);
  }

  if (!impl_->rt_cfg.draft_vocab_size_explicit) {
    if (const char* dv = std::getenv("AIT_DRAFT_VOCAB_SIZE"); dv && dv[0] != '\0') {
      char* end = nullptr;
      unsigned long parsed = std::strtoul(dv, &end, 10);
      if (dv[0] >= '0' && dv[0] <= '9' && end && *end == '\0' && parsed <= 0xFFFFFFFFUL) {
        impl_->rt_cfg.draft_vocab_size = static_cast<uint32_t>(parsed);
      }
    }
  }
  if (impl_->rt_cfg.draft_vocab_size > 0) {
    const uint32_t V = static_cast<uint32_t>(std::max<int32_t>(0, impl_->model_cfg.vocab_size));
    const uint32_t dv = impl_->rt_cfg.draft_vocab_size;
    if (dv >= V || (dv % 128u) != 0u) {
      impl_->log_diag("ait-warn",
                      "ignoring invalid draft_vocab_size=" + std::to_string(dv) +
                          " (require multiple of 128 in (0, " + std::to_string(V) + "))",
                      true);
      impl_->rt_cfg.draft_vocab_size = 0;
    } else {
      st = build_frspec_vocab_tables(static_cast<int32_t>(V), static_cast<int32_t>(dv),
                                     rt_cfg.pack_dir, impl_->frspec_vocab);
      if (!st) return st;
    }
  }
  impl_->frspec_runtime_enabled.store(impl_->frspec_active(), std::memory_order_release);

  if (!impl_->rt_cfg.enable_suffix_spec_explicit) {
    if (const char* ss = std::getenv("AIT_SUFFIX_SPEC"); ss && ss[0] != '\0') {
      impl_->rt_cfg.enable_suffix_spec = (ss[0] != '0');
    }
  }
  if (!impl_->rt_cfg.enable_suffix_burst_explicit) {
    if (const char* sb = std::getenv("AIT_SUFFIX_BURST"); sb && sb[0] != '\0') {
      impl_->rt_cfg.enable_suffix_burst = (sb[0] != '0');
    }
  }
  if (!impl_->rt_cfg.suffix_max_draft_explicit) {
    if (const char* sm = std::getenv("AIT_SUFFIX_MAX_DRAFT"); sm && sm[0] != '\0') {
      char* end = nullptr;
      unsigned long parsed = std::strtoul(sm, &end, 10);
      if (sm[0] >= '0' && sm[0] <= '9' && end && *end == '\0' && parsed >= 1 && parsed <= 63) {
        impl_->rt_cfg.suffix_max_draft = static_cast<uint32_t>(parsed);
      }
    }
  }
  impl_->suffix_max_draft_unclamped = std::clamp<uint32_t>(impl_->rt_cfg.suffix_max_draft, 1u, 63u);
  const uint32_t max_suf_cap = impl_->rt_cfg.enable_suffix_burst ? 63u : 15u;
  impl_->rt_cfg.suffix_max_draft =
      std::clamp<uint32_t>(impl_->suffix_max_draft_unclamped, 1u, max_suf_cap);
  impl_->suffix_spec_runtime.store(impl_->rt_cfg.enable_suffix_spec, std::memory_order_release);
  impl_->suffix_burst_runtime.store(impl_->rt_cfg.enable_suffix_burst, std::memory_order_release);
  {
    SuffixDraftConfig scfg;
    scfg.enabled = impl_->rt_cfg.enable_suffix_spec;
    scfg.enable_burst = impl_->rt_cfg.enable_suffix_burst;
    scfg.max_draft = static_cast<int32_t>(impl_->suffix_max_draft_unclamped);
    if (const char* ns = std::getenv("AIT_SUFFIX_NO_SNAP"); ns && ns[0] != '\0' && ns[0] != '0') {
      scfg.snap_to_graph_buckets = false;
    }
    if (const char* cc = std::getenv("AIT_SUFFIX_CORPUS_CAP"); cc && cc[0] != '\0') {
      char* end = nullptr;
      unsigned long long parsed = std::strtoull(cc, &end, 10);
      if (cc[0] >= '0' && cc[0] <= '9' && end && *end == '\0') {
        scfg.shared_corpus_capacity = static_cast<size_t>(parsed);
      }
    }
    impl_->suffix_drafter.configure(scfg);

    // Burst Tensor-Core verify execution knobs (default fp16 + qsa_prefill=1: fastest & 100% SHA-256!)
    auto& bp = impl_->burst_pol;
    bp = {};
    const char* tc_name = "fp16";
    if (const char* btc = std::getenv("AIT_SUFFIX_BURST_TC"); btc && btc[0] != '\0') {
      std::string s(btc);
      if (s == "auto") { bp.tc_mode = ModelRunner::Impl::BurstTcMode::Auto; tc_name = "auto"; }
      else if (s == "fp32") { bp.tc_mode = ModelRunner::Impl::BurstTcMode::Fp32; tc_name = "fp32"; }
      else if (s == "fp16") { bp.tc_mode = ModelRunner::Impl::BurstTcMode::Fp16; tc_name = "fp16"; }
      else if (s == "int8") { bp.tc_mode = ModelRunner::Impl::BurstTcMode::Int8; tc_name = "int8"; }
    }
    if (const char* bm = std::getenv("AIT_SUFFIX_BURST_INT8_MIN_M"); bm && bm[0] != '\0') {
      char* end = nullptr;
      unsigned long parsed = std::strtoul(bm, &end, 10);
      if (bm[0] >= '0' && bm[0] <= '9' && end && *end == '\0' && parsed >= 17 && parsed <= 64) {
        bp.int8_min_m = static_cast<int32_t>(parsed);
      }
    }
    if (const char* bd = std::getenv("AIT_SUFFIX_BURST_DN_CHUNK"); bd && bd[0] != '\0') {
      bp.dn_chunkwise = (bd[0] != '0');
    }
    if (const char* bq = std::getenv("AIT_SUFFIX_BURST_QSA_PREFILL"); bq && bq[0] != '\0') {
      bp.qsa_prefill = (bq[0] != '0');
    }

    impl_->log_diag(
        "ait-suffix",
        std::string("CPU SuffixDecoding hybrid drafter: enabled=") +
            (scfg.enabled ? "1" : "0") + " burst=" + (scfg.enable_burst ? "1" : "0") +
            " max_draft=" + std::to_string(scfg.max_draft) +
            " snap=" + (scfg.snap_to_graph_buckets ? "1" : "0") +
            " burst_tc=" + tc_name +
            " burst_i8_min_m=" + std::to_string(bp.int8_min_m) +
            " burst_dn_chunk=" + (bp.dn_chunkwise ? "1" : "0") +
            " burst_qsa_pre=" + (bp.qsa_prefill ? "1" : "0") +
            " corpus_cap=" + std::to_string(impl_->suffix_drafter.corpus().capacity()),
        true);
  }
  {
    const auto i8_pol = resolve_int8_prefill_policy(impl_->rt_cfg);
    impl_->rt_cfg.enable_int8_prefill = i8_pol.enabled;
    set_int8_prefill_policy(i8_pol);
    impl_->log_diag(
        "ait-int8",
        std::string("Ampere sm_86 INT8 TC Prefill: enabled=") + (i8_pol.enabled ? "1" : "0") +
            " dense_w8=" + (i8_pol.dense_w8 ? "1" : "0") +
            " dense_w4=" + (i8_pol.dense_w4 ? "1" : "0") +
            " moe_w4=" + (i8_pol.moe_w4 ? "1" : "0") +
            " index_qk=" + (i8_pol.index_qk ? "1" : "0") +
            " fused_ar_hc=" + (i8_pol.fused_ar_hc ? "1" : "0"),
        true);
  }

  const auto est = estimate_vram_budget(impl_->model_cfg, impl_->rt_cfg);
  if (impl_->rt_cfg.kv_mode == KvMode::Fp8Vram &&
      est.total_per_gpu_gib > VramBudgetEstimate::kTargetSafeCapGiB) {
    impl_->rt_cfg.kv_mode = KvMode::Fp8Tiered;
  }

  const auto transport = impl_->rt_cfg.enable_p2p ? comm::CommTransport::Auto
                                                  : comm::CommTransport::PinnedHostWC;
  st = impl_->comm.init(impl_->rt_cfg.gpu_ids[0], impl_->rt_cfg.gpu_ids[1], transport);
  if (!st) return st;

  const size_t max_chunk = std::max<size_t>(impl_->rt_cfg.prefill_chunk_size, 16);
  st = impl_->pinned_pool.allocate(
      max_chunk * static_cast<size_t>(impl_->model_cfg.hc_stream_dim()) * 2ULL, false,
      "hc_stage", impl_->h_hc_stage);
  if (!st) return st;
  st = impl_->pinned_pool.allocate(
      max_chunk * static_cast<size_t>(impl_->model_cfg.engram_embed_dim) * 2ULL, false,
      "engram_stage", impl_->h_engram_stage);
  if (!st) return st;
  st = impl_->pinned_pool.allocate(max_chunk * 3ULL * sizeof(int32_t), false, "pos_stage",
                                   impl_->h_pos_stage);
  if (!st) return st;
  st = impl_->pinned_pool.allocate(256 * sizeof(int32_t), false, "tok_out_stage",
                                   impl_->h_tok_out_stage);
  if (!st) return st;
  st = impl_->pinned_pool.allocate(2 * Impl::kMaxBurstVerifyM * sizeof(kernels::ops::GreedyShard),
                                   false, "greedy_shards", impl_->h_greedy_shards);
  if (!st) return st;
  st = impl_->pinned_pool.allocate(16 * sizeof(int32_t), false, "dyn_pos_stage",
                                   impl_->h_dyn_pos_stage);
  if (!st) return st;
  std::memset(impl_->h_dyn_pos_stage.host_ptr, 0, 16 * sizeof(int32_t));
  st = impl_->pinned_pool.allocate(sizeof(ModelRunner::Impl::MtpDraftDeviceCtrl), false,
                                   "mtp_ctrl_stage", impl_->h_mtp_ctrl_stage);
  if (!st) return st;
  std::memset(impl_->h_mtp_ctrl_stage.host_ptr, 0, sizeof(ModelRunner::Impl::MtpDraftDeviceCtrl));
  st = impl_->pinned_pool.allocate(sizeof(ModelRunner::Impl::BatchedMtpDraftCtrl), false,
                                   "bmtp_ctrl_stage", impl_->h_bmtp_ctrl_stage);
  if (!st) return st;
  std::memset(impl_->h_bmtp_ctrl_stage.host_ptr, 0, sizeof(ModelRunner::Impl::BatchedMtpDraftCtrl));
  st = impl_->pinned_pool.allocate(sizeof(ModelRunner::Impl::SuffixDraftDistStage), false,
                                   "suffix_dist_stage", impl_->h_suffix_dist_stage);
  if (!st) return st;
  std::memset(impl_->h_suffix_dist_stage.host_ptr, 0,
              sizeof(ModelRunner::Impl::SuffixDraftDistStage));
  const size_t batched_meta_bytes =
      static_cast<size_t>(4 * ModelRunner::Impl::kMaxSlots) * sizeof(int32_t);
  st = impl_->pinned_pool.allocate(batched_meta_bytes, false, "batched_meta_stage",
                                   impl_->h_batched_meta_stage);
  if (!st) return st;
  std::memset(impl_->h_batched_meta_stage.host_ptr, 0, batched_meta_bytes);
  const size_t bt_shadow_bytes = static_cast<size_t>(impl_->max_slots) *
                                 static_cast<size_t>(impl_->max_blocks_per_slot) * sizeof(int32_t);
  st = impl_->pinned_pool.allocate(bt_shadow_bytes, false, "bt_shadow", impl_->h_bt_shadow);
  if (!st) return st;
  std::memset(impl_->h_bt_shadow.host_ptr, 0xFF, bt_shadow_bytes);
  st = impl_->pinned_pool.allocate(
      static_cast<size_t>(Impl::kMaxPenaltyTokens + Impl::kPenaltyExtraSlots) * sizeof(int32_t),
      false, "pen_ids_stage", impl_->h_pen_ids_stage);
  if (!st) return st;
  st = impl_->pinned_pool.allocate(
      static_cast<size_t>(Impl::kMaxPenaltyTokens + Impl::kPenaltyExtraSlots) * sizeof(int32_t),
      false, "pen_cnts_stage", impl_->h_pen_cnts_stage);
  if (!st) return st;
  const size_t miss_elems = max_chunk * static_cast<size_t>(impl_->model_cfg.qsa_top_k_blocks);
  for (int g = 0; g < 2; ++g) {
    auto& dev = impl_->gpus[static_cast<size_t>(g)];
    st = impl_->pinned_pool.allocate(max_chunk * sizeof(int32_t), false,
                                     "miss_cnt_g" + std::to_string(g), dev.h_miss_cnt_stage);
    if (!st) return st;
    st = impl_->pinned_pool.allocate(miss_elems * sizeof(int32_t), false,
                                     "miss_sel_g" + std::to_string(g), dev.h_miss_stage);
    if (!st) return st;
    st = impl_->pinned_pool.allocate(miss_elems * sizeof(int32_t), false,
                                     "all_sel_g" + std::to_string(g), dev.h_sel_stage);
    if (!st) return st;
    dev.miss_stage_elems = miss_elems;
    dev.miss_seen_gen.assign(static_cast<size_t>(impl_->max_blocks_per_slot), 0);
    dev.prot_seen_gen.assign(static_cast<size_t>(impl_->max_blocks_per_slot), 0);
  }

  const std::string embed_shard = shard_default_filename(ShardKind::HostEmbedBf16);
  if (const auto* em = impl_->pack.manifest().find_shard(embed_shard);
      em && em->payload_bytes > 0) {
    st = impl_->pinned_pool.allocate(static_cast<size_t>(em->payload_bytes), false,
                                     "host_embed_bf16", impl_->host_embed_pinned);
    if (!st) return st;
    st = impl_->pack.load_shard_to_host(embed_shard, impl_->host_embed_pinned.host_ptr,
                                        impl_->host_embed_pinned.nbytes);
    if (!st) return st;
    impl_->embed_table_bf16 = static_cast<const uint16_t*>(impl_->host_embed_pinned.host_ptr);
    impl_->embed_vocab_size = impl_->model_cfg.vocab_size;
    for (int g = 0; g < 2; ++g) {
      const void* dev_ptr = nullptr;
      if (kernels::ops::resolve_uva_device_ptr(impl_->rt_cfg.gpu_ids[static_cast<size_t>(g)],
                                               impl_->host_embed_pinned.host_ptr, &dev_ptr)) {
        impl_->uva_embed_dev_ptr[static_cast<size_t>(g)] = dev_ptr;
      }
    }
    impl_->log_diag("ait-uva",
                    std::string("host_embed_bf16 UVA zero-sync gather: gpu0=") +
                        (impl_->uva_embed_dev_ptr[0] ? "ON" : "fallback") + " gpu1=" +
                        (impl_->uva_embed_dev_ptr[1] ? "ON" : "fallback"));
  }

  st = impl_->engram.init(impl_->model_cfg, impl_->rt_cfg, impl_->pack, impl_->pinned_pool);
  if (!st) return st;
  st = impl_->kv_tier.init(impl_->model_cfg, impl_->rt_cfg, impl_->pinned_pool);
  if (!st) return st;
  if (impl_->rt_cfg.enable_vision) {
    st = impl_->vision_streamer.init(impl_->model_cfg, impl_->pack, impl_->pinned_pool);
    if (!st) return st;
  }

  st = impl_->run_dual_gpu([&](int g) -> Status {
    auto& dev = impl_->gpus[static_cast<size_t>(g)];
    Status s = dev.compute_stream.create(dev.device_id, true);
    if (!s) return s;
    s = dev.copy_stream.create(dev.device_id, false);
    if (!s) return s;
    s = dev.engram_h2d_ev.create(dev.device_id, false);
    if (!s) return s;
    s = dev.kv_write_ev.create(dev.device_id, false);
    if (!s) return s;
    s = dev.cold_stage_ev.create(dev.device_id, false);
    if (!s) return s;
    s = dev.kv_copy_ev.create(dev.device_id, false);
    if (!s) return s;
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
    if (impl_->profile_timing && g == 0) {
      cudaSetDevice(dev.device_id);
      dev.timing_events.resize(320, nullptr);
      for (auto& ev : dev.timing_events) {
        cudaEventCreateWithFlags(&ev, cudaEventDefault);
      }
    }
#endif
    s = dev.arena.init(dev.device_id, impl_->rt_cfg.gpu_arena_bytes_per_gpu);
    if (!s) return s;

    const std::string moe_name = shard_default_filename(ShardKind::GpuMoE, g);
    if (const auto* sm = impl_->pack.manifest().find_shard(moe_name); sm && sm->payload_bytes > 0) {
      dev.moe_bytes = static_cast<size_t>(sm->payload_bytes);
      s = alloc_device_bytes(dev.device_id, dev.moe_bytes, dev.moe_buf);
      if (!s) return s;
      s = impl_->pack.load_shard_to_device(moe_name, dev.device_id, dev.moe_buf, dev.moe_bytes,
                                           nullptr);
      if (!s) return s;
    }

    const std::string dense_name = shard_default_filename(
        impl_->rt_cfg.profile == Profile::Fidelity ? ShardKind::DenseW8 : ShardKind::DenseW4, g);
    if (const auto* sm = impl_->pack.manifest().find_shard(dense_name);
        sm && sm->payload_bytes > 0) {
      dev.dense_bytes = static_cast<size_t>(sm->payload_bytes);
      s = alloc_device_bytes(dev.device_id, dev.dense_bytes, dev.dense_buf);
      if (!s) return s;
      s = impl_->pack.load_shard_to_device(dense_name, dev.device_id, dev.dense_buf,
                                           dev.dense_bytes, nullptr);
      if (!s) return s;
    }

    impl_->bind_gpu_weights(g);
    s = impl_->allocate_states_and_kv(g);
    if (!s) return s;
    s = impl_->allocate_decode_scratch(g);
    if (!s) return s;
    s = impl_->allocate_and_upload_frspec_tables(g);
    if (!s) return s;
    return impl_->allocate_prefix_image(g);
  });
  if (!st) return st;

  st = impl_->apply_frspec_lm_head_permutation();
  if (!st) return st;

  if (impl_->rt_cfg.kv_mode == KvMode::Fp8Tiered || impl_->rt_cfg.kv_mode == KvMode::Bf16Tiered) {
    impl_->log_diag("ait-uva",
                    std::string("cold_kv Direct-UVA zero-sync fast path: main_qsa=") +
                        (impl_->all_qsa_have_cold_uva() ? "ON" : "fallback") + " mtp_qsa=" +
                        (impl_->mtp_qsa_has_cold_uva() ? "ON" : "fallback"));
  }

  st = impl_->warm_prefill();
  if (!st) return st;
  impl_->ready.store(true);
  impl_->start_scheduler();
  impl_->publish_telemetry();
  return Status::ok();
}

void ModelRunner::shutdown() {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->maint_mu);
  impl_->ready.store(false);
  // Wake any in-flight GPU spin-wait immediately so SIGTERM never stalls waiting on scheduler_thread!
  impl_->comm.signal_abort();
  impl_->stop_scheduler_thread();
  impl_->hot_prompts = {};
  impl_->last_idle_prompt = {};
  impl_->idle_hot_phys.clear();
  impl_->resident_snapshot_id = 0;
  impl_->invalidate_cuda_graphs();
  for (int g = 0; g < 2; ++g) {
    auto& dev = impl_->gpus[static_cast<size_t>(g)];
    dev.worker.stop();
    impl_->release_states_and_kv(g);
    free_device_bytes(dev.device_id, dev.d_lm_perm_buf);
    dev.lm_perm_bytes = 0;
    free_device_bytes(dev.device_id, dev.dense_buf);
    free_device_bytes(dev.device_id, dev.moe_buf);
    dev.arena.release();
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
    if (!dev.timing_events.empty()) {
      cudaSetDevice(dev.device_id);
      for (auto& ev : dev.timing_events) {
        if (ev) cudaEventDestroy(ev);
      }
      dev.timing_events.clear();
    }
#endif
    dev.cold_stage_ev.destroy();
    dev.kv_copy_ev.destroy();
    dev.kv_write_ev.destroy();
    dev.engram_h2d_ev.destroy();
    dev.copy_stream.destroy();
    dev.compute_stream.destroy();
  }
  impl_->vision_streamer.shutdown();
  impl_->vision_preproc.shutdown();
  impl_->radix_cache.shutdown();
  impl_->kv_tier.shutdown();
  impl_->engram.shutdown();
  impl_->comm.shutdown();
  impl_->pinned_pool.release_all();
  impl_.reset();
}

Status ModelRunner::switch_profile(Profile new_profile,
                                   KvMode new_kv_mode,
                                   EngramMode new_engram_mode,
                                   uint32_t new_mtp_steps,
                                   double& reload_ms) {
  reload_ms = 0.0;
  if (!impl_) return Status::error("ModelRunner not initialized");

  std::lock_guard<std::mutex> lock(impl_->maint_mu);
  const auto t0 = std::chrono::steady_clock::now();

  const uint32_t clamped_mtp = std::min<uint32_t>(new_mtp_steps, 4U);
  const bool profile_changed = (new_profile != impl_->rt_cfg.profile);
  const bool kv_changed = (new_kv_mode != impl_->rt_cfg.kv_mode);
  const bool engram_changed = (new_engram_mode != impl_->rt_cfg.engram_mode);
  const bool mtp_changed = (clamped_mtp != impl_->rt_cfg.mtp_steps);

  if (!profile_changed && !kv_changed && !engram_changed && !mtp_changed) {
    reload_ms = 0.0;
    std::ostringstream oss;
    oss << "noop already active " << profile_name(impl_->rt_cfg.profile) << "/"
        << kv_mode_name(impl_->rt_cfg.kv_mode) << "/engram="
        << engram_mode_name(impl_->rt_cfg.engram_mode) << "/mtp=" << impl_->rt_cfg.mtp_steps;
    impl_->log_diag("ait-profile", oss.str());
    return Status::ok();
  }

  RuntimeConfig trial_cfg = impl_->rt_cfg;
  trial_cfg.profile = new_profile;
  trial_cfg.kv_mode = new_kv_mode;
  trial_cfg.engram_mode = new_engram_mode;
  trial_cfg.mtp_steps = clamped_mtp;

  const auto est = estimate_vram_budget(impl_->model_cfg, trial_cfg);
  if (est.exceeds_usable_vram || est.total_per_gpu_gib > VramBudgetEstimate::kUsableVramCapGiB) {
    return Status::error("Requested profile/kv_mode exceeds RTX 3060 11.65 GiB usable VRAM (" +
                         std::to_string(est.total_per_gpu_gib) +
                         " GiB); use fp8-tiered, fwht4-vram, fwht-k4v3-vram, or fp4-vram");
  }

  // Pre-validate dense shards BEFORE releasing existing buffers so failures leave engine intact!
  if (impl_->has_pack && profile_changed) {
    for (int g = 0; g < 2; ++g) {
      const std::string dense_name = shard_default_filename(
          new_profile == Profile::Fidelity ? ShardKind::DenseW8 : ShardKind::DenseW4, g);
      const auto* sm = impl_->pack.manifest().find_shard(dense_name);
      if (!sm || sm->payload_bytes == 0) {
        return Status::error("Missing dense shard for profile switch: " + dense_name);
      }
    }
  }

  // Cleanly drain all active continuous-batching slots before mutating weights/buffers!
  impl_->pause_scheduler();
  struct ResumeGuard {
    Impl* p;
    ~ResumeGuard() { p->resume_scheduler(); }
  } resume_guard{impl_.get()};

  // Synchronize ALL GPU compute & copy streams and reset comm/shadow state cleanly!
  if (impl_->has_pack) {
    impl_->run_dual_gpu([&](int g) -> Status {
      auto& dev = impl_->gpus[static_cast<size_t>(g)];
      dev.compute_stream.synchronize();
      dev.copy_stream.synchronize();
      dev.kv_copy_ev_recorded = false;
      return Status::ok();
    });
    impl_->comm.reset_state();
  }
  if (impl_->h_bt_shadow.host_ptr) {
    std::memset(impl_->h_bt_shadow.host_ptr, 0xFF, impl_->h_bt_shadow.nbytes);
  }

  const RuntimeConfig old_cfg = impl_->rt_cfg;
  const bool was_ready = impl_->ready.load();
  impl_->rt_cfg = trial_cfg;
  impl_->resident_snapshot_id = 0;
  impl_->hot_prompts = {};
  impl_->last_idle_prompt = {};
  impl_->consume_idle_mappings();
  impl_->mtp.init(impl_->model_cfg, impl_->rt_cfg);
  if (profile_changed || kv_changed || engram_changed) {
    impl_->invalidate_cuda_graphs();
  }
  impl_->block_allocator.reset_all();

  if (impl_->has_pack) {
    // Mark not-ready BEFORE freeing any GPU buffers so no partial-teardown zombie state can occur!
    if (profile_changed || kv_changed || engram_changed) {
      impl_->ready.store(false);
    }

    bool kv_torn_down = false;
    bool dense_torn_down = false;
    bool engram_torn_down = false;

    auto rollback_to_old = [&](const Status& orig_err) -> Status {
      impl_->log_diag("ait-err",
                      "switch_profile failed (" + orig_err.message + "); attempting rollback to " +
                          profile_name(old_cfg.profile) + "/" + kv_mode_name(old_cfg.kv_mode),
                      true);
      impl_->run_dual_gpu([&](int g) -> Status {
        auto& dev = impl_->gpus[static_cast<size_t>(g)];
        dev.compute_stream.synchronize();
        dev.copy_stream.synchronize();
        dev.kv_copy_ev_recorded = false;
        return Status::ok();
      });
      impl_->comm.reset_state();
      impl_->rt_cfg = old_cfg;
      impl_->mtp.init(impl_->model_cfg, old_cfg);
      impl_->invalidate_cuda_graphs();
      impl_->block_allocator.reset_all();

      Status rb = Status::ok();
      if (kv_torn_down) {
        impl_->run_dual_gpu([&](int g) -> Status {
          impl_->release_states_and_kv(g);
          return Status::ok();
        });
      }
      if (dense_torn_down) {
        rb = impl_->run_dual_gpu([&](int g) -> Status {
          auto& dev = impl_->gpus[static_cast<size_t>(g)];
          free_device_bytes(dev.device_id, dev.cold_stage);
          free_device_bytes(dev.device_id, dev.prefix_image);
          for (void*& ptr : dev.prompt_images) free_device_bytes(dev.device_id, ptr);
          dev.prefix_valid = 0;
          dev.vram_bd.hot_kv_mb = static_cast<double>(dev.qsa_kv_bytes) / (1024.0 * 1024.0);
          free_device_bytes(dev.device_id, dev.dense_buf);
          dev.dense_bytes = 0;

          const std::string dense_name = shard_default_filename(
              old_cfg.profile == Profile::Fidelity ? ShardKind::DenseW8 : ShardKind::DenseW4, g);
          const auto* sm = impl_->pack.manifest().find_shard(dense_name);
          if (!sm || sm->payload_bytes == 0) {
            return Status::error("Rollback missing old dense shard: " + dense_name);
          }
          dev.dense_bytes = static_cast<size_t>(sm->payload_bytes);
          Status s = alloc_device_bytes(dev.device_id, dev.dense_bytes, dev.dense_buf);
          if (!s) return s;
          s = impl_->pack.load_shard_to_device(dense_name, dev.device_id, dev.dense_buf,
                                               dev.dense_bytes, nullptr);
          if (!s) {
            free_device_bytes(dev.device_id, dev.dense_buf);
            dev.dense_bytes = 0;
            return s;
          }
          impl_->bind_gpu_weights(g);
          dev.vram_bd.dense_mb = static_cast<double>(dev.dense_bytes) / (1024.0 * 1024.0);
          return Status::ok();
        });
        if (rb) rb = impl_->apply_frspec_lm_head_permutation();
      }
      if (rb && kv_torn_down) {
        rb = impl_->kv_tier.init(impl_->model_cfg, old_cfg, impl_->pinned_pool);
        if (rb) {
          rb = impl_->run_dual_gpu([&](int g) -> Status {
            Status s = impl_->allocate_states_and_kv(g);
            if (!s) {
              impl_->release_states_and_kv(g);
              return s;
            }
            return impl_->gpus[static_cast<size_t>(g)].compute_stream.synchronize();
          });
        }
      }
      if (rb && engram_torn_down) {
        rb = impl_->engram.init(impl_->model_cfg, old_cfg, impl_->pack, impl_->pinned_pool);
      }

      if (rb) {
        impl_->ready.store(was_ready);
        impl_->publish_telemetry();
        impl_->log_diag("ait-profile",
                        "rollback succeeded; restored " + std::string(profile_name(old_cfg.profile)) +
                            "/" + kv_mode_name(old_cfg.kv_mode),
                        true);
        return orig_err;
      }

      // Rollback also failed: keep ready=false so no request can touch partially-freed buffers!
      impl_->ready.store(false);
      impl_->publish_telemetry();
      return Status::error(orig_err.message + " (rollback to " + profile_name(old_cfg.profile) +
                           "/" + kv_mode_name(old_cfg.kv_mode) + " also failed: " + rb.message +
                           "; engine marked not-ready)");
    };

    if (kv_changed) {
      kv_torn_down = true;
      impl_->run_dual_gpu([&](int g) -> Status {
        impl_->release_states_and_kv(g);
        return Status::ok();
      });
    }

    if (profile_changed) {
      dense_torn_down = true;
      Status st = impl_->run_dual_gpu([&](int g) -> Status {
        auto& dev = impl_->gpus[static_cast<size_t>(g)];
        // A W4 -> W8 switch can consume the headroom that admitted the
        // optional mirror. Re-evaluate it only after the new weights load.
        if (!kv_changed) {
          free_device_bytes(dev.device_id, dev.cold_stage);
          free_device_bytes(dev.device_id, dev.prefix_image);
          for (void*& ptr : dev.prompt_images) free_device_bytes(dev.device_id, ptr);
          dev.prefix_valid = 0;
          dev.vram_bd.hot_kv_mb = static_cast<double>(dev.qsa_kv_bytes) / (1024.0 * 1024.0);
        }
        free_device_bytes(dev.device_id, dev.dense_buf);
        dev.dense_bytes = 0;

        const std::string dense_name = shard_default_filename(
            new_profile == Profile::Fidelity ? ShardKind::DenseW8 : ShardKind::DenseW4, g);
        const auto* sm = impl_->pack.manifest().find_shard(dense_name);
        dev.dense_bytes = static_cast<size_t>(sm->payload_bytes);
        Status s = alloc_device_bytes(dev.device_id, dev.dense_bytes, dev.dense_buf);
        if (!s) return s;
        s = impl_->pack.load_shard_to_device(dense_name, dev.device_id, dev.dense_buf,
                                             dev.dense_bytes, nullptr);
        if (!s) {
          free_device_bytes(dev.device_id, dev.dense_buf);
          dev.dense_bytes = 0;
          return s;
        }
        impl_->bind_gpu_weights(g);
        dev.vram_bd.dense_mb = static_cast<double>(dev.dense_bytes) / (1024.0 * 1024.0);
        return Status::ok();
      });
      if (!st) return rollback_to_old(st);
      st = impl_->apply_frspec_lm_head_permutation();
      if (!st) return rollback_to_old(st);
    }

    if (kv_changed) {
      Status st = impl_->kv_tier.init(impl_->model_cfg, impl_->rt_cfg, impl_->pinned_pool);
      if (!st) return rollback_to_old(st);
      st = impl_->run_dual_gpu([&](int g) -> Status {
        Status s = impl_->allocate_states_and_kv(g);
        if (!s) {
          impl_->release_states_and_kv(g);
          return s;
        }
        return impl_->gpus[static_cast<size_t>(g)].compute_stream.synchronize();
      });
      if (!st) return rollback_to_old(st);
    }

    if (engram_changed) {
      engram_torn_down = true;
      Status st =
          impl_->engram.init(impl_->model_cfg, impl_->rt_cfg, impl_->pack, impl_->pinned_pool);
      if (!st) return rollback_to_old(st);
    }

    if (profile_changed && !kv_changed) {
      Status st = impl_->run_dual_gpu([&](int g) { return impl_->allocate_prefix_image(g); });
      if (!st) return rollback_to_old(st);
    }

    impl_->ready.store(was_ready);
  }

  reload_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "switch " << profile_name(old_cfg.profile) << "/" << kv_mode_name(old_cfg.kv_mode)
        << "/mtp=" << old_cfg.mtp_steps << " -> " << profile_name(impl_->rt_cfg.profile) << "/"
        << kv_mode_name(impl_->rt_cfg.kv_mode) << "/mtp=" << impl_->rt_cfg.mtp_steps
        << " reload_ms=" << reload_ms << " est_vram_gib=" << est.total_per_gpu_gib << "/"
        << VramBudgetEstimate::kUsableVramCapGiB;
    impl_->log_diag("ait-profile", oss.str(), true);
  }
  impl_->publish_telemetry();
  return Status::ok();
}

EngineOptimizations ModelRunner::runtime_optimizations() const {
  if (!impl_) return EngineOptimizations{};
  return impl_->snapshot_optimizations();
}

Status ModelRunner::update_optimizations(const RuntimeOptimizationPatch& patch,
                                         EngineOptimizations& out_current) {
  if (!impl_) return Status::error("ModelRunner not initialized");

  if (patch.set_frspec_enabled) {
    if (patch.frspec_enabled && !impl_->frspec_active()) {
      out_current = impl_->snapshot_optimizations();
      return Status::error(
          "FR-Spec 128K was disabled at startup (--draft-vocab-size 0); restart server to enable");
    }
    const bool prev = impl_->frspec_runtime_enabled.exchange(
        patch.frspec_enabled && impl_->frspec_active(), std::memory_order_acq_rel);
    if (prev != (patch.frspec_enabled && impl_->frspec_active())) {
      impl_->mtp_draft_graph_gen.fetch_add(1, std::memory_order_acq_rel);
    }
  }

  if (patch.set_suffix_spec || patch.set_suffix_burst) {
    const bool next_spec = patch.set_suffix_spec
                               ? patch.suffix_spec
                               : impl_->suffix_spec_runtime.load(std::memory_order_acquire);
    const bool next_burst = patch.set_suffix_burst
                                ? patch.suffix_burst
                                : impl_->suffix_burst_runtime.load(std::memory_order_acquire);
    impl_->suffix_spec_runtime.store(next_spec, std::memory_order_release);
    impl_->suffix_burst_runtime.store(next_burst, std::memory_order_release);
    impl_->suffix_drafter.set_runtime_toggles(next_spec, next_burst);
  }

  if (patch.set_int8_prefill) {
    Int8PrefillPolicy pol;
    pol.enabled = patch.int8_prefill;
    pol.dense_w8 = patch.int8_prefill;
    pol.dense_w4 = false;  // Keep W4A16-g64 default on speed dense/HC
    pol.moe_w4 = patch.int8_prefill;
    pol.index_qk = patch.int8_prefill;
    pol.fused_ar_hc = patch.int8_prefill;
    set_int8_prefill_policy(pol);
  }

  if (patch.set_deltanet_fast_scan) {
    set_deltanet_fast_scan_mode(patch.deltanet_fast_scan ? 1 : 0);
  }

  out_current = impl_->snapshot_optimizations();
  if (impl_->telemetry) {
    impl_->telemetry->update_engine_optimizations(out_current);
  }
  {
    std::ostringstream oss;
    oss << "live optimizations updated: frspec=" << (out_current.frspec_enabled ? "1" : "0")
        << " (avail=" << (out_current.frspec_available ? "1" : "0")
        << ",V=" << out_current.draft_vocab_size << ")"
        << " suffix_spec=" << (out_current.suffix_spec ? "1" : "0")
        << " suffix_burst=" << (out_current.suffix_burst ? "1" : "0")
        << " int8_prefill=" << (out_current.int8_prefill ? "1" : "0")
        << " deltanet_fast_scan=" << (out_current.deltanet_fast_scan ? "1" : "0");
    impl_->log_diag("ait-opt", oss.str(), true);
  }
  return Status::ok();
}

Status ModelRunner::generate(const GenerationRequest& req, const TokenCallback& on_token) {
  if (!impl_) return Status::error("ModelRunner not initialized");
  if (req.prompt_tokens.empty()) {
    return Status::error("GenerationRequest prompt_tokens is empty");
  }
  if (req.prompt_tokens.size() >= impl_->rt_cfg.max_context) {
    return Status::error("Prompt length (" + std::to_string(req.prompt_tokens.size()) +
                         " tokens) exceeds max_context (" +
                         std::to_string(impl_->rt_cfg.max_context) +
                         "); at least 1 token of generation headroom is required");
  }
  if (!impl_->ready.load()) {
    return Status::error("ModelRunner is in standby mode (no .q4pack weights loaded)");
  }

  auto preq = std::make_shared<PendingRequest>();
  preq->req = req;
  preq->external_cancel = req.cancel_flag;
  preq->enqueue_time = std::chrono::steady_clock::now();

  if (preq->is_cancelled() || (req.cancel_check && req.cancel_check())) {
    return Status::ok();
  }

  {
    std::lock_guard<std::mutex> lock(impl_->sched_mu);
    if (impl_->stop_scheduler) {
      return Status::error("ModelRunner shutting down");
    }
    impl_->pending_queue.push_back(preq);
    impl_->queued_requests.store(static_cast<uint32_t>(impl_->pending_queue.size()));
  }
  impl_->sched_cv.notify_all();
  impl_->publish_telemetry();

  auto cancel_and_purge = [&]() {
    preq->cancelled.store(true);
    if (preq->external_cancel) preq->external_cancel->store(true);
    bool purged = false;
    {
      std::lock_guard<std::mutex> qlock(impl_->sched_mu);
      for (auto it = impl_->pending_queue.begin(); it != impl_->pending_queue.end(); ++it) {
        if (*it == preq) {
          impl_->pending_queue.erase(it);
          impl_->queued_requests.store(static_cast<uint32_t>(impl_->pending_queue.size()));
          purged = true;
          break;
        }
      }
    }
    impl_->sched_cv.notify_all();
    if (purged) {
      preq->finish(Status::ok());
      impl_->cancel_drain_cv.notify_all();
      impl_->publish_telemetry();
    }
  };

  auto last_cancel_poll = std::chrono::steady_clock::now();

  // Block ONLY this HTTP worker thread, polling cancel_flag / cancel_check every ~50 ms across
  // queued wait, long Prefilling, AND Decoding (both stream=true and stream=false!) so client
  // TCP disconnects immediately free slots & shared 256K KV blocks!
  while (true) {
    std::deque<StreamedToken> batch;
    bool is_done = false;
    Status final_st = Status::ok();
    {
      std::unique_lock<std::mutex> lock(preq->mu);
      preq->cv.wait_for(lock, std::chrono::milliseconds(50), [&]() {
        return !preq->token_queue.empty() || preq->done || preq->is_cancelled();
      });
      batch.swap(preq->token_queue);
      is_done = preq->done;
      if (is_done) final_st = preq->final_status;
    }

    if (batch.empty() && !is_done) {
      last_cancel_poll = std::chrono::steady_clock::now();
      if (preq->is_cancelled() || (req.cancel_check && req.cancel_check())) {
        cancel_and_purge();
        return Status::ok();
      }
      continue;
    }

    for (const auto& tok : batch) {
      if (on_token && !on_token(tok)) {
        cancel_and_purge();
        return Status::ok();
      }
    }

    if (is_done) {
      return final_st;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now - last_cancel_poll >= std::chrono::milliseconds(50)) {
      last_cancel_poll = now;
      if (preq->is_cancelled() || (req.cancel_check && req.cancel_check())) {
        cancel_and_purge();
        return Status::ok();
      }
    }
  }
}

CancelAllResult ModelRunner::cancel_all_requests() {
  CancelAllResult res;
  if (!impl_) return res;

  std::vector<std::shared_ptr<PendingRequest>> to_finish;
  {
    std::lock_guard<std::mutex> lock(impl_->sched_mu);
    while (!impl_->pending_queue.empty()) {
      auto r = impl_->pending_queue.front();
      impl_->pending_queue.pop_front();
      r->cancelled.store(true);
      if (r->external_cancel) r->external_cancel->store(true);
      to_finish.push_back(std::move(r));
      res.cancelled_queued += 1;
    }
    impl_->queued_requests.store(0);

    for (int32_t s = 0; s < impl_->max_slots; ++s) {
      auto& ar = impl_->active_slot_reqs[static_cast<size_t>(s)];
      if (ar) {
        ar->cancelled.store(true);
        if (ar->external_cancel) ar->external_cancel->store(true);
        res.cancelled_active += 1;
      }
    }
  }
  for (auto& r : to_finish) {
    r->finish(Status::ok());
  }
  impl_->sched_cv.notify_all();

  // Wait up to 5s for active GPU step/chunk to finish cleanly and release all slots + KV blocks
  {
    std::unique_lock<std::mutex> lock(impl_->sched_mu);
    impl_->cancel_drain_cv.wait_for(lock, std::chrono::seconds(5), [&]() {
      return (impl_->active_requests.load() == 0 && impl_->queued_requests.load() == 0) ||
             impl_->stop_scheduler;
    });
  }

  res.active_requests_after = impl_->active_requests.load();
  res.queued_requests_after = impl_->queued_requests.load();
  impl_->log_diag("ait-cancel",
                  "cancel-all active=" + std::to_string(res.cancelled_active) +
                      " queued=" + std::to_string(res.cancelled_queued) +
                      " remaining_active=" + std::to_string(res.active_requests_after) +
                      " remaining_queued=" + std::to_string(res.queued_requests_after),
                  true);
  impl_->publish_telemetry();
  return res;
}

std::vector<ActiveSlotInfo> ModelRunner::active_slots_snapshot() const {
  std::vector<ActiveSlotInfo> out;
  if (!impl_) return out;
  std::lock_guard<std::mutex> lock(impl_->sched_mu);
  const auto now = std::chrono::steady_clock::now();
  for (int32_t s = 0; s < impl_->max_slots; ++s) {
    const auto& ar = impl_->active_slot_reqs[static_cast<size_t>(s)];
    if (!ar) continue;
    auto info = impl_->slot_snapshots[static_cast<size_t>(s)];
    info.elapsed_ms =
        std::chrono::duration<double, std::milli>(now - ar->enqueue_time).count();
    out.push_back(std::move(info));
  }
  for (const auto& qr : impl_->pending_queue) {
    if (!qr) continue;
    ActiveSlotInfo info;
    info.slot_id = -1;
    info.request_id = qr->req.request_id;
    info.phase = "queued";
    info.prompt_tokens = static_cast<uint32_t>(qr->req.prompt_tokens.size());
    info.prefill_pos = 0;
    info.generated_tokens = 0;
    info.max_new_tokens = qr->req.max_new_tokens;
    info.elapsed_ms =
        std::chrono::duration<double, std::milli>(now - qr->enqueue_time).count();
    info.stream = qr->req.stream;
    out.push_back(std::move(info));
  }
  return out;
}

Status ModelRunner::run_benchmark(const BenchmarkRequest& req, BenchmarkResult& out) {
  if (!impl_) return Status::error("ModelRunner not initialized");
  out.type = req.type;
  out.profile = req.profile.empty() ? profile_name(impl_->rt_cfg.profile) : req.profile;
  out.prompt_len = req.prompt_len;
  out.gen_len = req.gen_len;
  out.status = "running";
  out.progress_pct = 5.0;

  if (req.type == "microbench") {
    const auto t0 = std::chrono::steady_clock::now();

    host::IoUringReader uring;
    if (uring.init(64).is_ok()) {
      const std::string probe_file = "/tmp/ait_microbench_nvme.bin";
      {
        int wfd = ::open(probe_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (wfd >= 0) {
          std::vector<uint8_t> zeros(4 * 1024 * 1024, 0xA5);
          (void)::write(wfd, zeros.data(), zeros.size());
          ::fsync(wfd);
          ::close(wfd);
        }
      }
      int rfd = -1;
      bool odirect = false;
      if (host::IoUringReader::open_file(probe_file, true, rfd, odirect).is_ok()) {
        void* buf = host::IoUringReader::alloc_aligned(16 * 4096, 4096);
        if (buf) {
          std::vector<host::AsyncReadRequest> reqs(16);
          for (size_t i = 0; i < 16; ++i) {
            reqs[i] = {rfd, i * 65536ULL, static_cast<uint8_t*>(buf) + i * 4096, 4096, i};
          }
          std::vector<host::AsyncReadCompletion> comps;
          for (int it = 0; it < 16; ++it) {
            uring.submit_and_wait(reqs.data(), reqs.size(), comps);
          }
          host::IoUringReader::free_aligned(buf);
        }
        host::IoUringReader::close_file(rfd);
      }
      ::unlink(probe_file.c_str());
      const auto ust = uring.stats();
      out.ttft_ms = ust.avg_read_us / 1000.0;
      uring.shutdown();
    }

    if (impl_->telemetry) {
      const auto snap = impl_->telemetry->snapshot();
      out.peak_vram_gpu0_mb = snap.gpus[0].vram_used_mb;
      out.peak_vram_gpu1_mb = snap.gpus[1].vram_used_mb;
    }

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    out.prefill_tps = (elapsed_ms > 0.0) ? (256.0 * 1000.0 / elapsed_ms) : 0.0;
    out.qsa_hot_hit_rate = impl_->kv_tier.stats().hot_hit_rate;
    out.progress_pct = 100.0;
    out.status = "completed";
    return Status::ok();
  }

  if (!impl_->ready.load()) {
    out.status = "failed";
    out.error = "Model weights not loaded (standby mode); run type='microbench' or load --pack-dir";
    return Status::error(out.error);
  }

  if (!req.profile.empty()) {
    Profile target_p = impl_->rt_cfg.profile;
    if (!parse_profile(req.profile, target_p)) {
      out.status = "failed";
      out.error = "Unknown benchmark profile";
      return Status::error(out.error);
    }
    if (target_p != impl_->rt_cfg.profile) {
      double rms = 0.0;
      Status sw = switch_profile(target_p, impl_->rt_cfg.kv_mode, impl_->rt_cfg.engram_mode,
                                 impl_->rt_cfg.mtp_steps, rms);
      if (!sw) {
        out.status = "failed";
        out.error = sw.message;
        return sw;
      }
    }
  }
  out.progress_pct = 10.0;

  auto cancel_flag = std::make_shared<std::atomic<bool>>(false);
  GenerationRequest greq;
  greq.request_id = out.run_id;
  greq.use_prefix_cache = (req.type != "prefill");
  out.mtp_steps = std::min(req.mtp_steps, impl_->mtp.active_steps());
  greq.mtp_steps_override = static_cast<int32_t>(out.mtp_steps);
  greq.max_new_tokens = std::max<uint32_t>(1, req.gen_len);
  greq.sampling.temperature = 0.0f;
  greq.cancel_flag = cancel_flag;

  const uint32_t max_bench_plen =
      (impl_->rt_cfg.max_context > 64)
          ? (impl_->rt_cfg.max_context - 64)
          : std::max<uint32_t>(1U, impl_->rt_cfg.max_context - 1U);
  const uint32_t min_bench_plen = std::min<uint32_t>(32U, max_bench_plen);
  uint32_t plen = std::clamp<uint32_t>(req.prompt_len, min_bench_plen, max_bench_plen);

  // Real deterministic needle passkey for needle_256k recall verification
  const std::vector<int32_t> needle_passkey = {19, 22, 16, 24, 18, 21};  // "471936" digit tokens

  if (req.type == "vision") {
    if (!impl_->rt_cfg.enable_vision) {
      out.status = "failed";
      out.error = "Vision benchmark requested while vision is disabled";
      return Status::error(out.error);
    }
    const auto& vcfg = impl_->model_cfg.vision;
    const int32_t merge = std::max<int32_t>(1, vcfg.spatial_merge_size);
    const int32_t patch_dim =
        vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size;
    // Synthesize a 1024x1024 image (64x64 patches = 4096 patches -> 1024 visual tokens),
    // automatically shrinking if max_context is smaller (e.g. in compact test configs).
    int32_t gh = 64;
    int32_t gw = 64;
    while (gh > merge && static_cast<uint32_t>((gh * gw) / (merge * merge) + 32) > max_bench_plen) {
      gh = std::max(merge, (gh / 2 / merge) * merge);
      gw = std::max(merge, (gw / 2 / merge) * merge);
    }
    const int32_t num_patches = gh * gw;
    const int32_t vis_toks = num_patches / (merge * merge);

    static std::atomic<uint64_t> vision_bench_nonce{1};
    const uint64_t nonce = vision_bench_nonce.fetch_add(1, std::memory_order_relaxed);

    greq.precomputed_patch_dim = patch_dim;
    greq.precomputed_patches_bf16.resize(static_cast<size_t>(num_patches) *
                                         static_cast<size_t>(patch_dim));
    // Realistic non-zero BF16 gradient pattern + unique per-run nonce so Radix never skips ViT!
    for (size_t i = 0; i < greq.precomputed_patches_bf16.size(); ++i) {
      const uint16_t v = static_cast<uint16_t>(0x3C00u + ((i * 17u + nonce) & 0x01FFu));
      greq.precomputed_patches_bf16[i] = v;
    }
    greq.precomputed_grid_thw = {1, gh, gw};
    greq.precomputed_cu_seqlens = {0, num_patches};
    greq.precomputed_max_seqlen = num_patches;
    greq.precomputed_total_vis_tokens = vis_toks;
    greq.precomputed_preproc_ms = 0.0;

    greq.prompt_tokens.clear();
    greq.prompt_tokens.reserve(static_cast<size_t>(vis_toks) + 16ULL);
    greq.prompt_tokens.push_back(248045);  // <|im_start|>
    greq.prompt_tokens.push_back(872);     // user
    greq.prompt_tokens.push_back(198);     // \n
    greq.prompt_tokens.push_back(static_cast<int32_t>(1000 + (nonce % 30000)));
    greq.prompt_tokens.push_back(impl_->model_cfg.vision_start_token_id);
    for (int32_t i = 0; i < vis_toks; ++i) {
      greq.prompt_tokens.push_back(impl_->model_cfg.image_token_id);
    }
    greq.prompt_tokens.push_back(impl_->model_cfg.vision_end_token_id);
    greq.prompt_tokens.push_back(248046);  // <|im_end|>
    greq.prompt_tokens.push_back(198);     // \n
    greq.prompt_tokens.push_back(248045);  // <|im_start|>
    greq.prompt_tokens.push_back(74455);   // assistant
    greq.prompt_tokens.push_back(198);     // \n
    plen = static_cast<uint32_t>(greq.prompt_tokens.size());
    out.prompt_len = plen;
  } else {
    greq.prompt_tokens.resize(plen);
    for (uint32_t i = 0; i < plen; ++i) {
      greq.prompt_tokens[i] = static_cast<int32_t>(1000 + (i * 131) % 30000);
    }
    if (req.type == "needle_256k" && plen > needle_passkey.size() + 16) {
      const size_t insert_at = plen / 2;
      std::copy(needle_passkey.begin(), needle_passkey.end(),
                greq.prompt_tokens.begin() + static_cast<ptrdiff_t>(insert_at));
    }
  }

  out.prompt_len = plen;
  std::vector<int32_t> generated_ids;
  const uint32_t target_gen = greq.max_new_tokens;

  Status st = generate(greq, [&](const StreamedToken& tok) {
    out.ttft_ms = tok.ttft_ms;
    out.prefix_cache_hit_tokens = std::min(tok.prefix_cache_hit_tokens, plen);
    const uint32_t computed = plen - out.prefix_cache_hit_tokens;
    out.prefill_tps = tok.ttft_ms > 0.0 ? (1000.0 * computed / tok.ttft_ms) : 0.0;
    out.decode_tps = tok.decode_tps;
    out.raw_tps_no_mtp = tok.raw_tps_no_mtp;
    out.mtp_accept_rate = tok.mtp_accept_rate;
    out.qsa_hot_hit_rate = tok.qsa_hot_hit_rate;
    if (tok.token_id >= 0) {
      generated_ids.push_back(tok.token_id);
    }
    const double gen_frac =
        std::min(1.0, static_cast<double>(generated_ids.size()) / static_cast<double>(target_gen));
    out.progress_pct = std::min(99.0, 40.0 + 59.0 * gen_frac);
    return !cancel_flag->load(std::memory_order_relaxed);
  });

  if (cancel_flag->load(std::memory_order_relaxed)) {
    out.status = "cancelled";
    out.error = "Benchmark cancelled";
    if (impl_->telemetry) {
      const auto snap = impl_->telemetry->snapshot();
      out.peak_vram_gpu0_mb = snap.gpus[0].vram_used_mb;
      out.peak_vram_gpu1_mb = snap.gpus[1].vram_used_mb;
    }
    return Status::ok();
  }
  if (!st) {
    out.status = "failed";
    out.error = st.message;
    return st;
  }

  out.gen_len = static_cast<uint32_t>(generated_ids.size());
  if (req.type == "needle_256k") {
    // Real recall check: verify whether the exact passkey sequence appears in generated output!
    auto it = std::search(generated_ids.begin(), generated_ids.end(), needle_passkey.begin(),
                          needle_passkey.end());
    out.needle_accuracy = (it != generated_ids.end()) ? 1.0 : 0.0;
  }
  if (impl_->telemetry) {
    const auto snap = impl_->telemetry->snapshot();
    out.peak_vram_gpu0_mb = snap.gpus[0].vram_used_mb;
    out.peak_vram_gpu1_mb = snap.gpus[1].vram_used_mb;
  }
  out.progress_pct = 100.0;
  out.status = "completed";
  return Status::ok();
}

const ModelConfig& ModelRunner::model_config() const {
  static const ModelConfig kDefault;
  return impl_ ? impl_->model_cfg : kDefault;
}

const RuntimeConfig& ModelRunner::runtime_config() const {
  static const RuntimeConfig kDefault;
  return impl_ ? impl_->rt_cfg : kDefault;
}

bool ModelRunner::is_ready() const { return impl_ && impl_->ready.load(); }

}  // namespace ait::runtime
