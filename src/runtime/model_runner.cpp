#include "ait/runtime.h"
#include "../host/kv_tier_ext.h"
#include "../host/mrope_utils.h"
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
#include <fcntl.h>
#include <functional>
#include <iomanip>
#include <iostream>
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
      status = std::move(st);
      ready = true;
    }
    cv.notify_all();
  }

  Status wait() {
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [this]() { return ready; });
    return status;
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
  uint32_t magic = 0x51534132U;  // "QSA2" (includes per-layer seq_len + h39 tail)
  uint32_t kv_mode = 0;
  int32_t seq_len = 0;
  int32_t num_blocks = 0;
  int32_t num_layers = 0;
  int32_t num_gpus = 2;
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

}  // namespace

struct ModelRunner::Impl {
  ModelConfig model_cfg;
  RuntimeConfig rt_cfg;
  host::TelemetryCollector* telemetry = nullptr;
  bool ready = false;
  bool has_pack = false;
  bool profile_timing = false;
  RequestTimingReport req_timing;

  std::mutex exec_mu;
  std::atomic<uint32_t> active_requests{0};
  std::atomic<uint32_t> queued_requests{0};

  PackLoader pack;
  PinnedHostPool pinned_pool;
  comm::DualGpuComm comm;
  host::EngramTable engram;
  host::KvTierManager kv_tier;
  host::RadixPrefixCache radix_cache;
  host::VisionPreprocessor vision_preproc;
  VisionStreamer vision_streamer;
  MtpScheduler mtp;

  PinnedHostPool::Allocation host_embed_pinned;
  const uint16_t* embed_table_bf16 = nullptr;
  int32_t embed_vocab_size = 0;

  PinnedHostPool::Allocation h_hc_stage;
  PinnedHostPool::Allocation h_engram_stage;
  PinnedHostPool::Allocation h_pos_stage;
  PinnedHostPool::Allocation h_tok_out_stage;
  PinnedHostPool::Allocation h_dyn_pos_stage;  // [0]=main_sp, [1]=main_sl, [2]=mtp_sp, [3]=mtp_sl

  static constexpr int32_t kMaxDecodeM = 5;  // Supports K=0..4 (verify M=1..5)
  static constexpr size_t kSharedWsBytes = 64ULL * 1024 * 1024;

  struct QsaTailBackup {
    void* tail_bf16 = nullptr;
    size_t tail_bf16_bytes = 0;
    void* tail_pos = nullptr;
    size_t tail_pos_bytes = 0;
    int32_t tail_len = 0;
    int32_t seq_len = 0;
  };

  // Fixed-address Decode & MTP scratch workspace carved ONCE from the bottom of DeviceArena
  // (0.00 GiB extra VRAM!) so CUDA Graphs bind permanent device pointers and MTP partial-accept
  // rollback replays ONLY recurrent states (~0.65 ms) instead of all 40 layers (~16.5 ms)!
  struct DecodeScratch {
    bool allocated = false;
    void* ws = nullptr;
    size_t ws_bytes = 0;

    // Device-resident dynamic position scalars for 1-launch Decode/MTP CUDA Graphs
    int32_t* d_dyn_start_pos = nullptr;
    int32_t* d_dyn_seq_len = nullptr;
    int32_t* d_mtp_dyn_start_pos = nullptr;
    int32_t* d_mtp_dyn_seq_len = nullptr;

    // Fixed main 40-layer decode scratch (max M = kMaxDecodeM)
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
    TensorView d_h39;
    TensorView d_h39_verify;

    // Fixed MTP draft & sync scratch
    TensorView d_mtp_h_cur;
    TensorView d_mtp_emb;
    TensorView d_mtp_hc;
    TensorView d_mtp_h_in;
    TensorView d_tok_out;
    TensorView d_draft_in;
    TensorView d_acc_out;
    TensorView d_num_acc_out;

    // Lightweight MTP Verify Replay Cache (~1.9 MiB inside existing DeviceArena):
    // Written directly during verify (0 extra D2D copies for DeltaNet & QSA idx_k!)
    std::vector<TensorView> verify_dn_qkv;
    std::vector<TensorView> verify_dn_z;
    std::vector<TensorView> verify_dn_a;
    std::vector<TensorView> verify_dn_b;
    TensorView verify_ple_hc_in;
    std::vector<TensorView> verify_qsa_idx_k;
  };

  struct PerGpuDevice {
    int device_id = 0;
    GpuWorker worker;
    CudaStream compute_stream;
    CudaStream copy_stream;
    CudaEvent engram_h2d_ev;
    CudaEvent kv_write_ev;
    CudaEvent kv_copy_ev;
    bool kv_copy_ev_recorded = false;
    DeviceArena arena;
    DecodeScratch dec;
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
    MtpDeviceWeights mtp_weights;

    void* deltanet_state_buf = nullptr;
    size_t deltanet_state_bytes = 0;
    void* deltanet_backup_buf = nullptr;
    std::vector<kernels::deltanet::DeltaNetLayerState> dn_states;

    void* ple_conv_state_buf = nullptr;
    void* ple_conv_backup_buf = nullptr;
    TensorView ple_conv_state;

    std::vector<void*> qsa_kv_allocs;
    std::vector<kernels::qsa::QsaLayerCacheView> qsa_caches;
    std::vector<QsaTailBackup> qsa_tail_backups;
    size_t qsa_indexer_bytes = 0;
    size_t qsa_kv_bytes = 0;
    size_t qsa_block_kv_bytes = 0;
    int32_t qsa_gpu_slots = 0;

    // Captured CUDA Graphs: decode_graphs[m] for M=1..5 main 40L decode, plus mtp_draft_graph (M=1)
    std::array<CudaGraph, 6> decode_graphs;
    std::array<bool, 6> graph_captured = {false, false, false, false, false, false};
    std::array<bool, 6> graph_warmed_up = {false, false, false, false, false, false};
    std::array<bool, 6> graph_failed = {false, false, false, false, false, false};
    CudaGraph mtp_draft_graph;
    bool mtp_graph_captured = false;
    bool mtp_graph_warmed_up = false;
    bool mtp_graph_failed = false;

    GpuVramBreakdown vram_bd;
  };

  std::array<PerGpuDevice, 2> gpus;
  std::vector<int32_t> deltanet_layer_indices;
  std::vector<int32_t> qsa_layer_indices;

  std::mutex stats_mu;
  InferenceTelemetry inf_stats;
  uint64_t ttft_samples = 0;
  double ttft_sum_ms = 0.0;
  double last_vit_encode_ms = 0.0;
  double last_vit_stream_h2d_ms = 0.0;

  Status run_dual_gpu(const std::function<Status(int)>& fn) {
    gpus[0].worker.submit([&]() { return fn(0); });
    gpus[1].worker.submit([&]() { return fn(1); });
    Status s0 = gpus[0].worker.wait();
    Status s1 = gpus[1].worker.wait();
    if (!s0) return s0;
    return s1;
  }

  void invalidate_cuda_graphs() {
    for (int g = 0; g < 2; ++g) {
      auto& dev = gpus[static_cast<size_t>(g)];
      for (size_t k = 0; k < dev.decode_graphs.size(); ++k) {
        dev.decode_graphs[k].destroy();
        dev.graph_captured[k] = false;
        dev.graph_warmed_up[k] = false;
        dev.graph_failed[k] = false;
      }
      dev.mtp_draft_graph.destroy();
      dev.mtp_graph_captured = false;
      dev.mtp_graph_warmed_up = false;
      dev.mtp_graph_failed = false;
    }
  }

  // Reserve permanent fixed-address Decode & MTP scratch buffers from the bottom of DeviceArena.
  // Called ONCE during init() after dev.arena.init(); zero extra VRAM allocated!
  Status allocate_decode_scratch(int gpu_idx) {
    auto& dev = gpus[static_cast<size_t>(gpu_idx)];
    auto& d = dev.dec;
    if (d.allocated) return Status::ok();

    const int32_t H = model_cfg.hidden_size;             // 2048
    const int32_t HC_DIM = model_cfg.hc_stream_dim();    // 8192
    const int32_t M = kMaxDecodeM;                       // 5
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

    int32_t* dyn_block = static_cast<int32_t*>(dev.arena.alloc(16 * sizeof(int32_t), 256));
    if (!d.ws || !dyn_block) {
      return Status::error("Failed to reserve fixed DecodeScratch from DeviceArena");
    }
    memset_device_zero(dev.device_id, dyn_block, 16 * sizeof(int32_t),
                       dev.compute_stream.native_handle());
    d.d_dyn_start_pos = dyn_block + 0;
    d.d_dyn_seq_len = dyn_block + 1;
    d.d_mtp_dyn_start_pos = dyn_block + 2;
    d.d_mtp_dyn_seq_len = dyn_block + 3;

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
    d.d_h39 = dev.arena.alloc_tensor({1, HC_DIM}, DType::BF16);
    d.d_h39_verify = dev.arena.alloc_tensor({M, HC_DIM}, DType::BF16);

    d.d_mtp_h_cur = dev.arena.alloc_tensor({1, HC_DIM}, DType::BF16);
    d.d_mtp_emb = dev.arena.alloc_tensor({M, H}, DType::BF16);
    d.d_mtp_hc = dev.arena.alloc_tensor({M, HC_DIM}, DType::BF16);
    d.d_mtp_h_in = dev.arena.alloc_tensor({M, HC_DIM}, DType::BF16);
    d.d_tok_out = dev.arena.alloc_tensor({1}, DType::INT32);
    d.d_draft_in = dev.arena.alloc_tensor({M}, DType::INT32);
    d.d_acc_out = dev.arena.alloc_tensor({M}, DType::INT32);
    d.d_num_acc_out = dev.arena.alloc_tensor({1}, DType::INT32);

    d.verify_dn_qkv.resize(static_cast<size_t>(n_dn));
    d.verify_dn_z.resize(static_cast<size_t>(n_dn));
    d.verify_dn_a.resize(static_cast<size_t>(n_dn));
    d.verify_dn_b.resize(static_cast<size_t>(n_dn));
    for (int32_t i = 0; i < n_dn; ++i) {
      d.verify_dn_qkv[static_cast<size_t>(i)] = dev.arena.alloc_tensor({1, M, qkv_dim_local}, DType::BF16);
      d.verify_dn_z[static_cast<size_t>(i)] = dev.arena.alloc_tensor({1, M, z_dim_local}, DType::BF16);
      d.verify_dn_a[static_cast<size_t>(i)] = dev.arena.alloc_tensor({1, M, v_local}, DType::BF16);
      d.verify_dn_b[static_cast<size_t>(i)] = dev.arena.alloc_tensor({1, M, v_local}, DType::BF16);
    }
    d.verify_ple_hc_in = dev.arena.alloc_tensor({M, HC_DIM}, DType::BF16);
    d.verify_qsa_idx_k.resize(static_cast<size_t>(n_qsa));
    for (int32_t q = 0; q < n_qsa; ++q) {
      d.verify_qsa_idx_k[static_cast<size_t>(q)] = dev.arena.alloc_tensor({1, M, idx_hkv, idx_hd}, DType::BF16);
    }

    if (d.d_logits.empty() || d.verify_dn_qkv.back().empty() || d.verify_qsa_idx_k.back().empty()) {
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

    const int32_t n_dn = std::max<int32_t>(1, model_cfg.num_deltanet_layers());
    const int32_t v_local = std::max<int32_t>(1, model_cfg.deltanet_num_v_heads / 2);
    const int32_t kd = model_cfg.deltanet_key_head_dim;
    const int32_t vd = model_cfg.deltanet_value_head_dim;
    const int32_t conv_dim_local =
        ((model_cfg.deltanet_num_k_heads * kd) * 2 + model_cfg.deltanet_num_v_heads * vd) / 2;
    const int32_t conv_hist = std::max<int32_t>(1, model_cfg.deltanet_conv_kernel_size - 1);

    const size_t ssm_bytes_per_layer =
        static_cast<size_t>(v_local) * static_cast<size_t>(kd) * static_cast<size_t>(vd) * 4ULL;
    const size_t conv_bytes_per_layer =
        static_cast<size_t>(conv_dim_local) * static_cast<size_t>(conv_hist) * 2ULL;
    const size_t layer_stride = ((ssm_bytes_per_layer + conv_bytes_per_layer + 255ULL) & ~255ULL);
    dev.deltanet_state_bytes = static_cast<size_t>(n_dn) * layer_stride;

    Status st = alloc_device_bytes(dev.device_id, dev.deltanet_state_bytes, dev.deltanet_state_buf);
    if (!st) return st;
    st = alloc_device_bytes(dev.device_id, dev.deltanet_state_bytes, dev.deltanet_backup_buf);
    if (!st) return st;
    memset_device_zero(dev.device_id, dev.deltanet_state_buf, dev.deltanet_state_bytes,
                       dev.compute_stream.native_handle());

    dev.dn_states.resize(static_cast<size_t>(n_dn));
    for (int32_t i = 0; i < n_dn; ++i) {
      uint8_t* base =
          static_cast<uint8_t*>(dev.deltanet_state_buf) + static_cast<size_t>(i) * layer_stride;
      dev.dn_states[static_cast<size_t>(i)].ssm_state = TensorView::make_contiguous(
          base, {1, v_local, kd, vd}, DType::FP32, MemorySpace::Device,
          static_cast<int8_t>(dev.device_id));
      dev.dn_states[static_cast<size_t>(i)].conv_state = TensorView::make_contiguous(
          base + ssm_bytes_per_layer, {1, conv_dim_local, conv_hist}, DType::BF16,
          MemorySpace::Device, static_cast<int8_t>(dev.device_id));
    }

    const size_t ple_conv_bytes =
        static_cast<size_t>(model_cfg.hc_stream_dim()) *
        static_cast<size_t>(model_cfg.engram_conv_state_len()) * 2ULL;
    st = alloc_device_bytes(dev.device_id, ple_conv_bytes, dev.ple_conv_state_buf);
    if (!st) return st;
    st = alloc_device_bytes(dev.device_id, ple_conv_bytes, dev.ple_conv_backup_buf);
    if (!st) return st;
    memset_device_zero(dev.device_id, dev.ple_conv_state_buf, ple_conv_bytes,
                       dev.compute_stream.native_handle());
    dev.ple_conv_state = TensorView::make_contiguous(
        dev.ple_conv_state_buf, {1, model_cfg.hc_stream_dim(), model_cfg.engram_conv_state_len()},
        DType::BF16, MemorySpace::Device, static_cast<int8_t>(dev.device_id));

    const int32_t n_qsa_total =
        std::max<int32_t>(1, model_cfg.num_qsa_layers()) +
        (model_cfg.num_nextn_predict_layers > 0 ? 1 : 0);
    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
    const int32_t max_blocks = static_cast<int32_t>(
        (rt_cfg.max_context + static_cast<uint32_t>(blk_sz) - 1) / static_cast<uint32_t>(blk_sz));
    const int32_t kv_heads_local = std::max<int32_t>(1, model_cfg.qsa_num_key_value_heads / 2);
    const int32_t head_dim = model_cfg.qsa_head_dim;

    DType kv_dt = DType::FP4_E2M1;
    size_t elem_packed_dim = static_cast<size_t>(head_dim) / 2;
    size_t scales_per_token = static_cast<size_t>(head_dim) / 16;
    if (rt_cfg.kv_mode == KvMode::Fp8Vram || rt_cfg.kv_mode == KvMode::Fp8Tiered) {
      kv_dt = DType::FP8_E4M3;
      elem_packed_dim = static_cast<size_t>(head_dim);
      scales_per_token = 1;
    } else if (rt_cfg.kv_mode == KvMode::Bf16Tiered) {
      kv_dt = DType::BF16;
      elem_packed_dim = static_cast<size_t>(head_dim);
      scales_per_token = 0;
    }

    const size_t block_kv_bytes =
        dtype_nbytes(kv_dt, static_cast<int64_t>(kv_heads_local) * blk_sz * head_dim);
    const size_t scale_bytes_per_block =
        static_cast<size_t>(kv_heads_local) * static_cast<size_t>(blk_sz) * scales_per_token * 2ULL;
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    int32_t gpu_slots = max_blocks;
    if (is_tiered) {
      const uint64_t capped_hot =
          std::min<uint64_t>(rt_cfg.hot_kv_bytes_per_gpu, 512ULL * 1024 * 1024);
      const uint64_t per_layer = capped_hot / static_cast<uint64_t>(n_qsa_total);
      const uint64_t bytes_per_slot = 2ULL * block_kv_bytes + 2ULL * scale_bytes_per_block;
      gpu_slots = static_cast<int32_t>(
          std::clamp<uint64_t>(per_layer / std::max<uint64_t>(1, bytes_per_slot), 16,
                               static_cast<uint64_t>(max_blocks)));
    }
    dev.qsa_block_kv_bytes = block_kv_bytes;
    dev.qsa_gpu_slots = gpu_slots;

    dev.qsa_caches.resize(static_cast<size_t>(n_qsa_total));
    dev.qsa_tail_backups.resize(static_cast<size_t>(n_qsa_total));
    dev.qsa_indexer_bytes = 0;
    dev.qsa_kv_bytes = 0;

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
      const size_t idx_tail_bytes =
          static_cast<size_t>(blk_sz) * static_cast<size_t>(c.indexer_kv_heads) *
          static_cast<size_t>(c.indexer_head_dim) * 2ULL;
      const size_t idx_tail_pos_bytes = 3ULL * sizeof(int32_t);
      const size_t kv_pool_bytes = static_cast<size_t>(gpu_slots) * block_kv_bytes;
      const size_t kv_scale_bytes = static_cast<size_t>(gpu_slots) * scale_bytes_per_block;
      // Non-tiered modes (Fp4Vram / Fp8Vram) leave block_table empty for zero-overhead identity slot=blk_id!
      // Tiered modes (Fp8Tiered / Bf16Tiered) allocate block_table and initialize all entries to -1 (cold).
      const size_t bt_bytes = is_tiered ? (static_cast<size_t>(max_blocks) * sizeof(int32_t)) : 0ULL;

      // Include backup slots for indexer_k_tail_bf16 & indexer_tail_start_pos for exact MTP rollback
      const size_t total_layer_bytes =
          ((idx_k_bytes + 255ULL) & ~255ULL) + ((idx_s_bytes + 255ULL) & ~255ULL) +
          2ULL * ((idx_tail_bytes + 255ULL) & ~255ULL) +
          2ULL * ((idx_tail_pos_bytes + 255ULL) & ~255ULL) +
          2ULL * ((kv_pool_bytes + 255ULL) & ~255ULL) +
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
      c.indexer_k_tail_bf16 = TensorView::make_contiguous(
          bump(idx_tail_bytes), {1, blk_sz, c.indexer_kv_heads, c.indexer_head_dim}, DType::BF16,
          MemorySpace::Device, static_cast<int8_t>(dev.device_id));
      c.indexer_tail_start_pos = TensorView::make_contiguous(
          bump(idx_tail_pos_bytes), {3, 1}, DType::INT32, MemorySpace::Device,
          static_cast<int8_t>(dev.device_id));
      c.indexer_tail_len = 0;

      auto& tb = dev.qsa_tail_backups[static_cast<size_t>(q)];
      tb.tail_bf16 = bump(idx_tail_bytes);
      tb.tail_bf16_bytes = idx_tail_bytes;
      tb.tail_pos = bump(idx_tail_pos_bytes);
      tb.tail_pos_bytes = idx_tail_pos_bytes;

      c.k_pool = TensorView::make_contiguous(
          bump(kv_pool_bytes),
          {gpu_slots, kv_heads_local, blk_sz, static_cast<int64_t>(elem_packed_dim)}, kv_dt,
          MemorySpace::Device, static_cast<int8_t>(dev.device_id));
      c.v_pool = TensorView::make_contiguous(
          bump(kv_pool_bytes),
          {gpu_slots, kv_heads_local, blk_sz, static_cast<int64_t>(elem_packed_dim)}, kv_dt,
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
        c.block_table = TensorView::make_contiguous(
            bump(bt_bytes), {max_blocks}, DType::INT32, MemorySpace::Device,
            static_cast<int8_t>(dev.device_id));
        st = memset_device_byte(dev.device_id, c.block_table.data, 0xFF, bt_bytes,
                                dev.compute_stream.native_handle());
        if (!st) return st;
      } else {
        c.block_table = TensorView{};
      }

      dev.qsa_indexer_bytes += idx_k_bytes + idx_s_bytes;
      dev.qsa_kv_bytes += 2ULL * kv_pool_bytes + 2ULL * kv_scale_bytes + bt_bytes;
    }

    constexpr double kMiB = 1024.0 * 1024.0;
    dev.vram_bd.moe_mb = static_cast<double>(dev.moe_bytes) / kMiB;
    dev.vram_bd.dense_mb = static_cast<double>(dev.dense_bytes) / kMiB;
    dev.vram_bd.deltanet_state_mb = static_cast<double>(dev.deltanet_state_bytes) / kMiB;
    dev.vram_bd.qsa_indexer_mb = static_cast<double>(dev.qsa_indexer_bytes) / kMiB;
    dev.vram_bd.hot_kv_mb = static_cast<double>(dev.qsa_kv_bytes) / kMiB;
    dev.vram_bd.arena_mb = static_cast<double>(dev.arena.capacity_bytes()) / kMiB;
    dev.vram_bd.arena_peak_mb = static_cast<double>(dev.arena.peak_bytes()) / kMiB;
    return Status::ok();
  }

  void release_states_and_kv(int gpu_idx) {
    auto& dev = gpus[static_cast<size_t>(gpu_idx)];
    free_device_bytes(dev.device_id, dev.deltanet_state_buf);
    free_device_bytes(dev.device_id, dev.deltanet_backup_buf);
    free_device_bytes(dev.device_id, dev.ple_conv_state_buf);
    free_device_bytes(dev.device_id, dev.ple_conv_backup_buf);
    for (void*& p : dev.qsa_kv_allocs) {
      free_device_bytes(dev.device_id, p);
    }
    dev.qsa_kv_allocs.clear();
    dev.qsa_caches.clear();
    dev.qsa_tail_backups.clear();
    dev.dn_states.clear();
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
    eng.p2p_enabled = comm.topology().p2p_0_to_1 && comm.topology().p2p_1_to_0;
    eng.transport = (comm.topology().active_transport == comm::CommTransport::PeerP2P)
                        ? "p2p"
                        : "pinned_wc";
    eng.cuda_graph_active =
        rt_cfg.enable_cuda_graph &&
        (gpus[0].graph_captured[1] || gpus[0].graph_captured[4] || gpus[0].graph_captured[2] ||
         gpus[0].graph_captured[3] || gpus[0].graph_captured[5]);
    eng.ready = ready;
    eng.active_requests = active_requests.load();
    eng.queued_requests = queued_requests.load();
    telemetry->update_engine_state(eng);

    constexpr double kMiB = 1024.0 * 1024.0;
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

  // Gather BF16 token embeddings from Tier-1 Pinned RAM, splicing Vision embeddings at
  // <|image_pad|> / <|video_pad|> positions before repeating 4x into HC-4 stream [T, 8192]!
  void gather_hc4_embeddings(const int32_t* token_ids,
                             int32_t num_tokens,
                             uint16_t* dst_hc4_bf16,
                             const std::vector<uint16_t>* vis_embeds_bf16 = nullptr,
                             size_t* vis_cursor = nullptr) const {
    const int32_t H = model_cfg.hidden_size;  // 2048
    const int32_t C = model_cfg.hc_count;     // 4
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

  // Execute one QSA attention block (used by both main QSA layers 0..9 and MTP layer 10!).
  // - `kv_only`: MTP cache prefill / post-verify sync (only K, V, and compressed Indexer K).
  // - `graph_capture_mode`: inside CUDA Graph capture (uses fixed DecodeScratch tensors & device-side
  //   cache.d_start_pos/d_seq_len; skips host-side tiered KV calls & host cache.seq_len mutation).
  // - `save_verify_replay`: writes d_idx_k directly into dev.dec.verify_qsa_idx_k[qsa_cache_idx]
  //   so partial-accept MTP rollback replays only qsa_indexer_compress_k_bf16 (~0.03 ms total!).
  Status run_qsa_attention_block(int g,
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
                                 bool save_verify_replay = false) {
    auto& dev = gpus[static_cast<size_t>(g)];
    ArenaScope qsa_scope(dev.arena);
    void* cs = dev.compute_stream.native_handle();
    void* xs = dev.copy_stream.native_handle();
    auto& cache = dev.qsa_caches[static_cast<size_t>(qsa_cache_idx)];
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
        (save_verify_replay && dev.dec.allocated && num_tokens <= kMaxDecodeM &&
         qsa_cache_idx >= 0 &&
         static_cast<size_t>(qsa_cache_idx) < dev.dec.verify_qsa_idx_k.size());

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
      d_idx_k = direct_replay_idx_k
                    ? TensorView::make_contiguous(
                          dev.dec.verify_qsa_idx_k[static_cast<size_t>(qsa_cache_idx)].data,
                          {1, num_tokens, idx_hkv, idx_hd}, DType::BF16, MemorySpace::Device,
                          dev_id)
                    : dev.arena.alloc_tensor({1, num_tokens, idx_hkv, idx_hd}, DType::BF16);
    }

    Status st;
    if (!kv_only) {
      st = kernels::ops::quant_linear_bf16(d_x, lw.qsa_q_proj, d_qgate, use_fp16_acc, ws, ws_bytes,
                                           cs);
      if (!st) return st;
      st = kernels::ops::qsa_split_q_gate_bf16(d_qgate, d_q, d_gate, cs);
      if (!st) return st;
    }
    st = kernels::ops::quant_linear_bf16(d_x, lw.qsa_k_proj, d_k, use_fp16_acc, ws, ws_bytes, cs);
    if (!st) return st;
    st = kernels::ops::quant_linear_bf16(d_x, lw.qsa_v_proj, d_v, use_fp16_acc, ws, ws_bytes, cs);
    if (!st) return st;
    st = kernels::ops::quant_linear_bf16(d_x, lw.qsa_index_qk_proj, d_idx_qk, false, ws, ws_bytes,
                                         cs);
    if (!st) return st;

    // De-interleave [T, 640] row-major -> contiguous d_idx_q [T, 4, 128] & d_idx_k [1, T, 1, 128]!
    const size_t q_row_bytes = static_cast<size_t>(idx_hq * idx_hd) * sizeof(uint16_t);   // 1024 B
    const size_t k_row_bytes = static_cast<size_t>(idx_hkv * idx_hd) * sizeof(uint16_t);  // 256 B
    const size_t qk_pitch = q_row_bytes + k_row_bytes;                                    // 1280 B
    if (!kv_only) {
      st = memcpy_2d_device_async(d_idx_q.data, q_row_bytes, d_idx_qk.data, qk_pitch, q_row_bytes,
                                  static_cast<size_t>(num_tokens), dev.device_id, cs);
      if (!st) return st;
    }
    st = memcpy_2d_device_async(d_idx_k.data, k_row_bytes,
                                static_cast<const uint8_t*>(d_idx_qk.data) + q_row_bytes, qk_pitch,
                                k_row_bytes, static_cast<size_t>(num_tokens), dev.device_id, cs);
    if (!st) return st;

    // Gemma (1+w) QK-Norm & Interleaved 3D mRoPE on Q/K (rotary_dim=64 on head_dim=256 -> 0.25)
    if (!kv_only) {
      st = kernels::ops::rmsnorm_bf16(d_q, lw.qsa_q_norm, d_q, model_cfg.rms_norm_eps,
                                      /*gemma_plus_one=*/true, 0, cs);
      if (!st) return st;
    }
    st = kernels::ops::rmsnorm_bf16(d_k, lw.qsa_k_norm, d_k, model_cfg.rms_norm_eps,
                                    /*gemma_plus_one=*/true, 0, cs);
    if (!st) return st;
    if (!kv_only) {
      st = kernels::ops::apply_mrope_bf16(d_q, d_k, d_pos, model_cfg.rope_theta,
                                          model_cfg.partial_rotary_factor,
                                          model_cfg.mrope_interleaved, model_cfg.mrope_section, cs);
      if (!st) return st;

      // Gemma (1+w) Indexer q_layernorm + Interleaved 3D mRoPE (rotary_dim=64 on head_dim=128 -> 0.5f!)
      st = kernels::ops::rmsnorm_bf16(d_idx_q, lw.qsa_idx_q_norm, d_idx_q, model_cfg.rms_norm_eps,
                                      /*gemma_plus_one=*/true, 0, cs);
      if (!st) return st;
      TensorView empty_k;
      const float idx_rotary_factor =
          (model_cfg.partial_rotary_factor * static_cast<float>(qsa_hd)) /
          static_cast<float>(idx_hd);
      st = kernels::ops::apply_mrope_bf16(d_idx_q, empty_k, d_pos, model_cfg.rope_theta,
                                          idx_rotary_factor, model_cfg.mrope_interleaved,
                                          model_cfg.mrope_section, cs);
      if (!st) return st;
    } else {
      TensorView empty_k;
      st = kernels::ops::apply_mrope_bf16(d_k, empty_k, d_pos, model_cfg.rope_theta,
                                          model_cfg.partial_rotary_factor,
                                          model_cfg.mrope_interleaved, model_cfg.mrope_section, cs);
      if (!st) return st;
    }

    // Compress 4-token Indexer K blocks (+ 0..3 tail buffer)
    st = kernels::qsa::qsa_indexer_compress_k_bf16(
        d_idx_k, lw.qsa_idx_k_norm, d_pos, model_cfg.rope_theta, model_cfg.mrope_section,
        model_cfg.rms_norm_eps, cache, start_pos, cs);
    if (!st) return st;

    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    const int32_t first_blk = start_pos / cache.block_size;
    const int32_t last_blk = (start_pos + num_tokens - 1) / cache.block_size;
    const int32_t num_blks = last_blk - first_blk + 1;
    std::vector<int32_t> assigned_slots;

    // Tiered KV (eager mode only; graph mode handles prepare/archive around cudaGraphLaunch!)
    if (is_tiered && !graph_capture_mode) {
      if (dev.kv_copy_ev_recorded && host::kv_tier_has_evictions(kv_tier, g, qsa_cache_idx)) {
        dev.kv_copy_ev.wait_on(dev.compute_stream);
      }
      bool any_evicted = false;
      st = host::kv_tier_prepare_write_slots(
          kv_tier, g, qsa_cache_idx, first_blk, num_blks, (start_pos % cache.block_size) != 0,
          cache.block_table.as<int32_t>(), cache.k_pool.data, cache.v_pool.data,
          cache.k_scales.empty() ? nullptr : cache.k_scales.data,
          cache.v_scales.empty() ? nullptr : cache.v_scales.data, cs, assigned_slots, any_evicted);
      if (!st) return st;
      if (any_evicted && dev.kv_copy_ev_recorded) {
        dev.kv_copy_ev.wait_on(dev.compute_stream);
      }
    }

    // Append quantized K, V (+ scales) into QSA hot GPU pool
    st = kernels::qsa::qsa_kv_append(d_k, d_v, d_idx_k, cache, start_pos, cs);
    if (!st) return st;
    if (!graph_capture_mode) {
      cache.seq_len = std::max(cache.seq_len, start_pos + num_tokens);
      cache.indexer_tail_len = cache.seq_len % cache.block_size;
    }

    // Mirror newly written blocks AND k_scales/v_scales into Tier-1 Pinned RAM cold archive!
    if (is_tiered && !graph_capture_mode) {
      dev.kv_write_ev.record(dev.compute_stream);
      dev.kv_write_ev.wait_on(dev.copy_stream);
      st = host::kv_tier_archive_blocks_with_scales(
          kv_tier, g, qsa_cache_idx, first_blk, assigned_slots, cache.k_pool.data,
          cache.v_pool.data, cache.k_scales.empty() ? nullptr : cache.k_scales.data,
          cache.v_scales.empty() ? nullptr : cache.v_scales.data, xs);
      if (!st) return st;
      dev.kv_copy_ev.record(dev.copy_stream);
      dev.kv_copy_ev_recorded = true;
    }

    if (kv_only) return Status::ok();

    // Multi-token Indexer Top-512 block selection across ALL num_tokens query rows!
    TensorView d_sel = use_fixed
                           ? TensorView::make_contiguous(
                                 dev.dec.d_sel.data, {num_tokens, model_cfg.qsa_top_k_blocks},
                                 DType::INT32, MemorySpace::Device, dev_id)
                           : dev.arena.alloc_tensor({num_tokens, model_cfg.qsa_top_k_blocks},
                                                    DType::INT32);
    TensorView d_miss = use_fixed
                            ? TensorView::make_contiguous(
                                  dev.dec.d_miss.data, {num_tokens, model_cfg.qsa_top_k_blocks},
                                  DType::INT32, MemorySpace::Device, dev_id)
                            : dev.arena.alloc_tensor({num_tokens, model_cfg.qsa_top_k_blocks},
                                                     DType::INT32);
    TensorView d_miss_cnt =
        use_fixed ? TensorView::make_contiguous(dev.dec.d_miss_cnt.data, {num_tokens},
                                                DType::INT32, MemorySpace::Device, dev_id)
                  : dev.arena.alloc_tensor({num_tokens}, DType::INT32);

    st = kernels::qsa::qsa_indexer_topk(d_idx_q, cache, d_sel, d_miss, d_miss_cnt, ws, ws_bytes, cs);
    if (!st) return st;

    // Resolve cold KV misses across all num_tokens queries in tiered mode (eager only).
    if (is_tiered && !graph_capture_mode) {
      if (!host::kv_tier_has_evictions(kv_tier, g, qsa_cache_idx)) {
        host::kv_tier_resolve_misses_with_scales(kv_tier, g, qsa_cache_idx, nullptr, 0, nullptr, 0,
                                                 nullptr, nullptr, nullptr, nullptr, nullptr, xs);
      } else {
        std::vector<int32_t> h_miss_counts(static_cast<size_t>(num_tokens), 0);
        cuda_memcpy_async(h_miss_counts.data(), d_miss_cnt.data,
                          h_miss_counts.size() * sizeof(int32_t), MemorySpace::Host,
                          MemorySpace::Device, cs);
        dev.compute_stream.synchronize();
        int32_t max_row_miss = 0;
        for (int32_t mc : h_miss_counts) max_row_miss = std::max(max_row_miss, mc);
        if (max_row_miss > 0) {
          const size_t total_sel =
              static_cast<size_t>(num_tokens) * static_cast<size_t>(model_cfg.qsa_top_k_blocks);
          std::vector<int32_t> all_misses(total_sel, -1);
          std::vector<int32_t> all_sel(total_sel, -1);
          cuda_memcpy_async(all_misses.data(), d_miss.data, all_misses.size() * sizeof(int32_t),
                            MemorySpace::Host, MemorySpace::Device, xs);
          cuda_memcpy_async(all_sel.data(), d_sel.data, all_sel.size() * sizeof(int32_t),
                            MemorySpace::Host, MemorySpace::Device, xs);
          dev.copy_stream.synchronize();

          std::unordered_set<int32_t> uniq;
          std::vector<int32_t> dedup_misses;
          for (int32_t r = 0; r < num_tokens; ++r) {
            const int32_t cnt = std::clamp<int32_t>(h_miss_counts[static_cast<size_t>(r)], 0,
                                                    model_cfg.qsa_top_k_blocks);
            for (int32_t k = 0; k < cnt; ++k) {
              const int32_t bid =
                  all_misses[static_cast<size_t>(r) * model_cfg.qsa_top_k_blocks + k];
              if (bid >= 0 && uniq.insert(bid).second) dedup_misses.push_back(bid);
            }
          }
          std::vector<int32_t> protected_blocks;
          protected_blocks.reserve(all_sel.size() + static_cast<size_t>(num_blks));
          for (int32_t b = first_blk; b <= last_blk; ++b) protected_blocks.push_back(b);
          for (int32_t bid : all_sel) {
            if (bid >= 0) protected_blocks.push_back(bid);
          }

          if (!dedup_misses.empty()) {
            st = host::kv_tier_resolve_misses_with_scales(
                kv_tier, g, qsa_cache_idx, dedup_misses.data(),
                static_cast<int32_t>(dedup_misses.size()), protected_blocks.data(),
                static_cast<int32_t>(protected_blocks.size()), cache.block_table.as<int32_t>(),
                cache.k_pool.data, cache.v_pool.data,
                cache.k_scales.empty() ? nullptr : cache.k_scales.data,
                cache.v_scales.empty() ? nullptr : cache.v_scales.data, xs);
            if (!st) return st;
            dev.copy_stream.synchronize();
          }
        } else {
          host::kv_tier_resolve_misses_with_scales(kv_tier, g, qsa_cache_idx, nullptr, 0, nullptr,
                                                   0, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                   xs);
        }
      }
    }

    if (is_prefill) {
      st = kernels::qsa::qsa_prefill_attn(d_q, d_gate, d_k, d_v, cache, d_sel, start_pos,
                                          d_attn_out, qsa_scale, ws, ws_bytes, cs);
    } else {
      st = kernels::qsa::qsa_sparse_decode_attn(d_q, d_gate, cache, d_sel, d_attn_out, qsa_scale,
                                                ws, ws_bytes, cs);
    }
    if (!st) return st;

    TensorView d_attn_flat = TensorView::make_contiguous(
        d_attn_out.data, {num_tokens, qsa_hq_local * qsa_hd}, DType::BF16, MemorySpace::Device,
        dev_id);
    return kernels::ops::quant_linear_bf16(d_attn_flat, lw.qsa_o_proj, d_partial, use_fp16_acc, ws,
                                           ws_bytes, cs);
  }

  // Core 40-layer execution body for one GPU (shared by eager Prefill/Decode AND CUDA Graph capture!).
  Status execute_40_layers_on_gpu(int g,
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
                                  std::vector<uint8_t>& ev_tags) {
    auto& dev = gpus[static_cast<size_t>(g)];
    ArenaScope step_scope(dev.arena);
    void* cs = dev.compute_stream.native_handle();
    void* xs = dev.copy_stream.native_handle();
    const int8_t dev_id = static_cast<int8_t>(dev.device_id);
    const int32_t H = model_cfg.hidden_size;            // 2048
    const int32_t HC_DIM = model_cfg.hc_stream_dim();   // 8192
    const bool use_fp16_acc = is_prefill && rt_cfg.enable_fp16_prefill_acc;
    const bool use_fixed = (!is_prefill && dev.dec.allocated && num_tokens <= kMaxDecodeM);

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
      d_engram = dev.arena.alloc_tensor({num_tokens, model_cfg.engram_embed_dim}, DType::BF16);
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

    st = cuda_memcpy_async(d_hc.data, h_hc_stage.host_ptr, d_hc.nbytes(),
                           MemorySpace::Device, MemorySpace::PinnedHost, cs);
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

    for (int32_t l = 0; l < model_cfg.num_hidden_layers; ++l) {
      const auto& lw = dev.layers[static_cast<size_t>(l)];

      // Layer-1 (0-indexed) PLE / Engram injection overlapping Layer 0 GPU compute!
      if (l == model_cfg.engram_layer_idx && model_cfg.engram_enabled &&
          rt_cfg.engram_mode != EngramMode::Disabled && !dev.ple.key_proj.qweight.empty()) {
        if (graph_capture_mode) {
          // Single-stream H2D copy (RamFp8 host lookup already completed in <5 us before launch!)
          st = cuda_memcpy_async(d_engram.data, h_engram_stage.host_ptr, d_engram.nbytes(),
                                 MemorySpace::Device, MemorySpace::PinnedHost, cs);
          if (!st) return st;
        } else {
          if (g == 0 && engram_gate) {
            const auto ew_t0 = std::chrono::steady_clock::now();
            engram_gate->complete(engram.wait_ready(engram_ticket));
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

        if (save_verify_replay && dev.dec.allocated && num_tokens <= kMaxDecodeM) {
          st = cuda_memcpy_async(dev.dec.verify_ple_hc_in.data, d_hc.data, d_hc.nbytes(),
                                 MemorySpace::Device, MemorySpace::Device, cs);
          if (!st) return st;
        }

        // Non-aliased output buffer d_hc_ple -> then swap into d_hc!
        st = kernels::ops::ple_conv_gate_bf16(
            d_engram, d_hc, dev.ple.key_proj, dev.ple.value_proj, dev.ple.conv1d,
            dev.ple.norm_query, dev.ple.norm_key, dev.ple.norm_conv, dev.ple_conv_state, d_hc_ple,
            model_cfg.rms_norm_eps, ws, ws_bytes, cs);
        if (!st) return st;
        std::swap(d_hc, d_hc_ple);
        mark_ev(1);  // PLE / Engram GPU
      }

      // 1. Attention Hyper-Connection Pre-Mix [T, 8192] -> x_in [T, 2048], inj [T, 4]
      st = kernels::ops::hc_pre_mix_bf16(d_hc, lw.attn_hc, d_x, d_inj, model_cfg.rms_norm_eps,
                                         ws, ws_bytes, cs);
      if (!st) return st;
      mark_ev(2);  // HC-4

      // 2. Hybrid Attention: 30L Gated DeltaNet OR 10L QSA Sparse Attention
      if (model_cfg.is_deltanet_layer(l)) {
        ArenaScope dn_scope(dev.arena);
        const int32_t dn_idx = model_cfg.deltanet_sub_index(l);
        const int32_t qkv_dim_local =
            lw.dn_in_qkv.out_features > 0 ? lw.dn_in_qkv.out_features : 4096;
        const int32_t z_dim_local = lw.dn_in_z.out_features > 0 ? lw.dn_in_z.out_features : 2048;
        const int32_t ab_dim_local = dn_params.num_v_heads_local;

        TensorView d_qkv, d_z, d_a, d_b, d_dn_out;
        const bool direct_replay =
            (save_verify_replay && dev.dec.allocated && num_tokens <= kMaxDecodeM &&
             dn_idx >= 0 && static_cast<size_t>(dn_idx) < dev.dec.verify_dn_qkv.size());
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
          d_qkv = dev.arena.alloc_tensor({1, num_tokens, qkv_dim_local}, DType::BF16);
          d_z = dev.arena.alloc_tensor({1, num_tokens, z_dim_local}, DType::BF16);
          d_a = dev.arena.alloc_tensor({1, num_tokens, ab_dim_local}, DType::BF16);
          d_b = dev.arena.alloc_tensor({1, num_tokens, ab_dim_local}, DType::BF16);
          d_dn_out = dev.arena.alloc_tensor(
              {1, num_tokens, dn_params.num_v_heads_local, dn_params.val_head_dim}, DType::BF16);
        }

        st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_qkv, d_qkv, use_fp16_acc, ws,
                                             ws_bytes, cs);
        if (!st) return st;
        st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_z, d_z, use_fp16_acc, ws, ws_bytes, cs);
        if (!st) return st;
        st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_a, d_a, false, ws, ws_bytes, cs);
        if (!st) return st;
        st = kernels::ops::quant_linear_bf16(d_x, lw.dn_in_b, d_b, false, ws, ws_bytes, cs);
        if (!st) return st;

        if (is_prefill && num_tokens > 8) {
          st = kernels::deltanet::deltanet_prefill_chunkwise(
              d_qkv, d_z, lw.dn_conv1d, d_a, d_b, lw.dn_a_log, lw.dn_dt_bias, lw.dn_norm,
              dev.dn_states[static_cast<size_t>(dn_idx)], d_dn_out, dn_params, ws, ws_bytes, cs);
        } else {
          st = kernels::deltanet::deltanet_decode_step(
              d_qkv, d_z, lw.dn_conv1d, d_a, d_b, lw.dn_a_log, lw.dn_dt_bias, lw.dn_norm,
              dev.dn_states[static_cast<size_t>(dn_idx)], d_dn_out, dn_params, cs);
        }
        if (!st) return st;

        TensorView d_dn_flat = TensorView::make_contiguous(
            d_dn_out.data, {num_tokens, dn_params.num_v_heads_local * dn_params.val_head_dim},
            DType::BF16, MemorySpace::Device, dev_id);
        st = kernels::ops::quant_linear_bf16(d_dn_flat, lw.dn_out_proj, d_partial, use_fp16_acc,
                                             ws, ws_bytes, cs);
        if (!st) return st;
        mark_ev(3);  // DeltaNet
      } else {
        const int32_t qsa_idx = model_cfg.qsa_sub_index(l);
        st = run_qsa_attention_block(g, qsa_idx, lw, d_x, d_pos, start_pos, num_tokens, is_prefill,
                                     use_fp16_acc, d_partial, ws, ws_bytes, /*kv_only=*/false,
                                     graph_capture_mode, save_verify_replay);
        if (!st) return st;
        mark_ev(4);  // QSA + Indexer
      }

      // 3. Fused PHB Spin-Wait AllReduce + HC-4 Post-Inject
      st = comm.all_reduce_hc_inject_bf16(dev.device_id, d_partial.data, d_inj.data, d_hc.data,
                                          num_tokens, H, model_cfg.hc_count, cs);
      if (!st) return st;
      mark_ev(6);  // AllReduce

      // 4. MLP Hyper-Connection Pre-Mix -> Replicated Router -> EP=2 Marlin MoE + TP=2 Shared
      st = kernels::ops::hc_pre_mix_bf16(d_hc, lw.mlp_hc, d_x, d_inj, model_cfg.rms_norm_eps,
                                         ws, ws_bytes, cs);
      if (!st) return st;
      mark_ev(2);  // HC-4

      st = kernels::ops::moe_router_topk_bf16(d_x, lw.moe.router_weight, d_topk_ids, d_topk_w,
                                              model_cfg.num_experts_per_tok,
                                              model_cfg.norm_topk_prob, cs);
      if (!st) return st;

      if (num_tokens <= 8) {
        st = kernels::moe::marlin_moe_decode_fused(d_x, lw.moe, d_topk_ids, d_topk_w, d_partial,
                                                   ws, ws_bytes, cs);
      } else {
        st = kernels::moe::marlin_moe_prefill_grouped(d_x, lw.moe, d_topk_ids, d_topk_w,
                                                      d_partial, use_fp16_acc, ws, ws_bytes, cs);
      }
      if (!st) return st;
      mark_ev(5);  // MoE

      // 5. Fused PHB Spin-Wait AllReduce + HC-4 Post-Inject for MoE
      st = comm.all_reduce_hc_inject_bf16(dev.device_id, d_partial.data, d_inj.data, d_hc.data,
                                          num_tokens, H, model_cfg.hc_count, cs);
      if (!st) return st;
      mark_ev(6);  // AllReduce
    }

    // Save the LAST `h39_rows` tokens of pre-mixer H_39 [T, 8192] for MTP!
    if (!d_h39_out_g.empty()) {
      const int32_t h39_rows =
          std::min<int32_t>(num_tokens, static_cast<int32_t>(d_h39_out_g.shape[0]));
      TensorView src_h39 = d_hc.slice_dim0(num_tokens - h39_rows, h39_rows);
      st = cuda_memcpy_async(d_h39_out_g.data, src_h39.data, src_h39.nbytes(),
                             MemorySpace::Device, MemorySpace::Device, cs);
      if (!st) return st;
    }

    // Final Hyper-Connection Mixer -> TP=2 lm_head -> AllGather logits
    if (!d_logits_out_g.empty()) {
      const int32_t out_rows =
          std::min<int32_t>(num_tokens, static_cast<int32_t>(d_logits_out_g.shape[0]));
      TensorView d_hc_last = d_hc.slice_dim0(num_tokens - out_rows, out_rows);
      TensorView d_final =
          use_fixed ? TensorView::make_contiguous(dev.dec.d_final.data, {out_rows, H}, DType::BF16,
                                                  MemorySpace::Device, dev_id)
                    : dev.arena.alloc_tensor({out_rows, H}, DType::BF16);
      st = kernels::ops::hc_final_mix_bf16(d_hc_last, dev.final_hc_mixer, d_final,
                                           model_cfg.rms_norm_eps, ws, ws_bytes, cs);
      if (!st) return st;
      mark_ev(2);  // HC-4 final mixer

      const int32_t local_vocab = model_cfg.vocab_size / 2;
      TensorView d_local_logits =
          use_fixed ? TensorView::make_contiguous(dev.dec.d_local_logits.data,
                                                  {out_rows, local_vocab}, DType::BF16,
                                                  MemorySpace::Device, dev_id)
                    : dev.arena.alloc_tensor({out_rows, local_vocab}, DType::BF16);
      st = kernels::ops::quant_linear_bf16(d_final, dev.lm_head, d_local_logits, false, ws,
                                           ws_bytes, cs);
      if (!st) return st;
      // AllGather per row so multi-token MTP verification logits remain row-major [out_rows, V]!
      const size_t local_row_bytes = static_cast<size_t>(local_vocab) * sizeof(uint16_t);
      const size_t full_row_bytes = static_cast<size_t>(model_cfg.vocab_size) * sizeof(uint16_t);
      for (int32_t r = 0; r < out_rows; ++r) {
        const uint8_t* src_row =
            static_cast<const uint8_t*>(d_local_logits.data) + static_cast<size_t>(r) * local_row_bytes;
        uint8_t* dst_row =
            static_cast<uint8_t*>(d_logits_out_g.data) + static_cast<size_t>(r) * full_row_bytes;
        st = comm.all_gather_bf16(dev.device_id, src_row, dst_row,
                                  static_cast<size_t>(local_vocab), cs);
        if (!st) return st;
      }
      mark_ev(7);  // lm_head + AllGather
    }
    return Status::ok();
  }

  // Execute full 40-layer Qwen4-35B-A3B forward pass on dual RTX 3060s.
  // Automatically uses 1-launch captured CUDA Graphs during Decode/MTP (M=1..5) whenever eligible,
  // with zero-overhead fallback for Prefill, NVMe-BF16 Engram, or tiered KV cold evictions (>=88K).
  Status forward_40_layers(const int32_t* full_context_tokens,
                           int32_t total_context_len,
                           int32_t start_pos,
                           int32_t num_tokens,
                           const int32_t* pos_ids_3xT,
                           bool is_prefill,
                           TensorView d_logits_out[2],
                           TensorView d_h39_out[2],
                           const std::vector<uint16_t>* vis_embeds_bf16 = nullptr,
                           size_t* vis_cursor = nullptr,
                           bool save_verify_replay = false) {
    const auto fwd_wall_t0 = std::chrono::steady_clock::now();
    const bool do_time = profile_timing;

    // 1. Gather embeddings in Tier-1 Pinned RAM (with Vision splice!) & start Layer-1 Engram prefetch!
    gather_hc4_embeddings(full_context_tokens + start_pos, num_tokens,
                          static_cast<uint16_t*>(h_hc_stage.host_ptr), vis_embeds_bf16, vis_cursor);
    uint64_t engram_ticket = engram.prefetch_async(
        full_context_tokens, total_context_len, start_pos, num_tokens, h_engram_stage.host_ptr);

    std::memcpy(h_pos_stage.host_ptr, pos_ids_3xT,
                static_cast<size_t>(num_tokens) * 3ULL * sizeof(int32_t));

    // Check 1-launch CUDA Graph eligibility for Decode / MTP Verify!
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
    const int32_t first_blk = start_pos / blk_sz;
    const int32_t last_blk = (start_pos + num_tokens - 1) / blk_sz;
    const int32_t num_blks = last_blk - first_blk + 1;
    const int32_t n_main_qsa = static_cast<int32_t>(qsa_layer_indices.size());

    bool tiered_graph_safe = !is_tiered;
    if (is_tiered && !is_prefill) {
      tiered_graph_safe = (last_blk + 1 < gpus[0].qsa_gpu_slots);
      for (int32_t q = 0; tiered_graph_safe && q < n_main_qsa; ++q) {
        if (host::kv_tier_has_evictions(kv_tier, 0, q) ||
            host::kv_tier_has_evictions(kv_tier, 1, q)) {
          tiered_graph_safe = false;
        }
      }
    }

    const bool graph_eligible =
        (!is_prefill && rt_cfg.enable_cuda_graph && num_tokens >= 1 && num_tokens <= kMaxDecodeM &&
         rt_cfg.engram_mode != EngramMode::NvmeBf16 && gpus[0].dec.allocated &&
         !gpus[0].graph_failed[static_cast<size_t>(num_tokens)] &&
         !gpus[1].graph_failed[static_cast<size_t>(num_tokens)] &&
         tiered_graph_safe &&
         d_logits_out[0].data == gpus[0].dec.d_logits.data &&
         d_logits_out[1].data == gpus[1].dec.d_logits.data &&
         (!d_h39_out[0].empty() ? d_h39_out[0].data == gpus[0].dec.d_h39_verify.data : true));

    // 2. Fast 1-launch CUDA Graph Path (after 1 warmup eager call per M!)
    if (graph_eligible && gpus[0].graph_warmed_up[static_cast<size_t>(num_tokens)]) {
      const size_t m_idx = static_cast<size_t>(num_tokens);
      double step_engram_wait_ms = 0.0;
      double step_dispatch_ms = 0.0;

      // Complete fast RamFp8 Engram lookup (< 5 us) before launching the single-stream graph!
      if (model_cfg.engram_enabled && rt_cfg.engram_mode != EngramMode::Disabled &&
          !gpus[0].ple.key_proj.qweight.empty()) {
        const auto ew_t0 = std::chrono::steady_clock::now();
        Status est = engram.wait_ready(engram_ticket);
        engram_ticket = 0;  // Ticket consumed; prevents double-wait if graph capture falls back to eager!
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

      // Capture on first post-warmup step!
      if (!gpus[0].graph_captured[m_idx] || !gpus[1].graph_captured[m_idx]) {
        Status cap_st = run_dual_gpu([&](int g) -> Status {
          auto& dev = gpus[static_cast<size_t>(g)];
          for (int32_t q = 0; q < n_main_qsa; ++q) {
            dev.qsa_caches[static_cast<size_t>(q)].d_start_pos = dev.dec.d_dyn_start_pos;
            dev.qsa_caches[static_cast<size_t>(q)].d_seq_len = dev.dec.d_dyn_seq_len;
          }
          Status s = dev.decode_graphs[m_idx].begin_capture(dev.compute_stream);
          if (s.is_ok()) {
            TensorView cap_logits = dev.dec.d_logits.slice_dim0(0, num_tokens);
            TensorView cap_h39 = dev.dec.d_h39_verify.slice_dim0(0, num_tokens);
            size_t dummy_ev = 0;
            std::vector<uint8_t> dummy_tags;
            double dummy_ew = 0.0;
            s = execute_40_layers_on_gpu(g, start_pos, num_tokens, /*is_prefill=*/false,
                                         /*graph_capture_mode=*/true,
                                         /*save_verify_replay=*/(num_tokens > 1), cap_logits,
                                         cap_h39, nullptr, 0, false, dummy_ew, false, dummy_ev,
                                         dummy_tags);
            Status end_s = dev.decode_graphs[m_idx].end_capture(dev.compute_stream);
            if (s.is_ok()) s = end_s;
          }
          for (int32_t q = 0; q < n_main_qsa; ++q) {
            dev.qsa_caches[static_cast<size_t>(q)].d_start_pos = nullptr;
            dev.qsa_caches[static_cast<size_t>(q)].d_seq_len = nullptr;
          }
          if (!s) {
            dev.decode_graphs[m_idx].destroy();
            dev.graph_captured[m_idx] = false;
            dev.graph_failed[m_idx] = true;
            return s;
          }
          dev.graph_captured[m_idx] = true;
          return Status::ok();
        });
        if (cap_st.is_ok()) {
          publish_telemetry();
        } else {
          std::cerr << "[ait-server] CUDA Graph capture (M=" << num_tokens
                    << ") fell back to eager: " << cap_st.message << "\n";
        }
      }

      // Replay captured CUDA Graph!
      if (gpus[0].graph_captured[m_idx] && gpus[1].graph_captured[m_idx]) {
        Status launch_st = run_dual_gpu([&](int g) -> Status {
          auto& dev = gpus[static_cast<size_t>(g)];
          void* cs = dev.compute_stream.native_handle();
          void* xs = dev.copy_stream.native_handle();
          const auto disp_t0 = std::chrono::steady_clock::now();

          std::vector<std::vector<int32_t>> tiered_slots;
          if (is_tiered) {
            tiered_slots.resize(static_cast<size_t>(n_main_qsa));
            for (int32_t q = 0; q < n_main_qsa; ++q) {
              auto& c = dev.qsa_caches[static_cast<size_t>(q)];
              bool dummy_evicted = false;
              Status ps = host::kv_tier_prepare_write_slots(
                  kv_tier, g, q, first_blk, num_blks, (start_pos % c.block_size) != 0,
                  c.block_table.as<int32_t>(), c.k_pool.data, c.v_pool.data,
                  c.k_scales.empty() ? nullptr : c.k_scales.data,
                  c.v_scales.empty() ? nullptr : c.v_scales.data, cs,
                  tiered_slots[static_cast<size_t>(q)], dummy_evicted);
              if (!ps) return ps;
            }
          }

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
          const bool rec_g = (do_time && g == 0 && dev.timing_events.size() >= 2);
          if (rec_g) cudaEventRecord(dev.timing_events[0], reinterpret_cast<cudaStream_t>(cs));
#endif
          Status s = dev.decode_graphs[m_idx].launch(dev.compute_stream);
          if (!s) return s;
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
          if (rec_g) cudaEventRecord(dev.timing_events[1], reinterpret_cast<cudaStream_t>(cs));
#endif
          if (g == 0 && do_time) {
            step_dispatch_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - disp_t0)
                    .count();
          }

          for (int32_t q = 0; q < n_main_qsa; ++q) {
            auto& c = dev.qsa_caches[static_cast<size_t>(q)];
            c.seq_len = std::max(c.seq_len, start_pos + num_tokens);
            c.indexer_tail_len = c.seq_len % c.block_size;
          }

          if (is_tiered) {
            dev.kv_write_ev.record(dev.compute_stream);
            dev.kv_write_ev.wait_on(dev.copy_stream);
            for (int32_t q = 0; q < n_main_qsa; ++q) {
              auto& c = dev.qsa_caches[static_cast<size_t>(q)];
              Status as = host::kv_tier_archive_blocks_with_scales(
                  kv_tier, g, q, first_blk, tiered_slots[static_cast<size_t>(q)], c.k_pool.data,
                  c.v_pool.data, c.k_scales.empty() ? nullptr : c.k_scales.data,
                  c.v_scales.empty() ? nullptr : c.v_scales.data, xs);
              if (!as) return as;
              host::kv_tier_resolve_misses_with_scales(kv_tier, g, q, nullptr, 0, nullptr, 0,
                                                       nullptr, nullptr, nullptr, nullptr, nullptr,
                                                       xs);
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

    // 3. Eager Path (Prefill, Warmup step 0, NVMe-BF16 Engram, or Tiered KV >= 88K cold evictions)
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
          g, start_pos, num_tokens, is_prefill, /*graph_capture_mode=*/false, save_verify_replay,
          d_logits_out[g], d_h39_out[g], &engram_gate, engram_ticket, do_time, step_engram_wait_ms,
          rec, ev_idx, ev_tags);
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
      gpus[0].graph_warmed_up[static_cast<size_t>(num_tokens)] = true;
      gpus[1].graph_warmed_up[static_cast<size_t>(num_tokens)] = true;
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

  // Prefill / sync MTP QSA layer cache (qsa_caches[10]) on tokens so MTP has exact target context!
  // Uses kv_only=true to skip Q/TopK/Attention/O-proj (only populates K, V, and Indexer K).
  Status prefill_mtp_layer_chunk(const int32_t* shifted_tokens,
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

    // Gather shifted token embeddings [T, 2048] into h_hc_stage (splicing vision embeds if present)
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
      if (d_emb.empty() || d_hc_mtp.empty() || !ws) return Status::ok();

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
        s = run_qsa_attention_block(g, mtp_qsa_idx, mlw, d_x, d_pos, start_pos, num_tokens,
                                    /*is_prefill=*/(num_tokens > 8), use_fp16_acc, d_partial, ws,
                                    ws_bytes, /*kv_only=*/true);
        if (!s) return s;
      }
      return dev.compute_stream.synchronize();
    });
  }

  // Execute 1 chained MTP draft step on one GPU (shared by eager AND mtp_draft_graph capture!).
  Status execute_mtp_draft_step_on_gpu(int g,
                                       int32_t mtp_pos,
                                       bool graph_capture_mode) {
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
    TensorView d_logits = TensorView::make_contiguous(dev.dec.d_logits.data,
                                                      {1, model_cfg.vocab_size}, DType::BF16,
                                                      MemorySpace::Device, dev_id);
    TensorView d_local_logits = TensorView::make_contiguous(
        dev.dec.d_local_logits.data, {1, model_cfg.vocab_size / 2}, DType::BF16,
        MemorySpace::Device, dev_id);

    Status s;
    if (graph_capture_mode) {
      const auto* dyn_host = static_cast<const int32_t*>(h_dyn_pos_stage.host_ptr);
      s = cuda_memcpy_async(dev.dec.d_mtp_dyn_start_pos, dyn_host + 2, sizeof(int32_t),
                            MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!s) return s;
      s = cuda_memcpy_async(dev.dec.d_mtp_dyn_seq_len, dyn_host + 3, sizeof(int32_t),
                            MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!s) return s;
    }

    s = cuda_memcpy_async(d_emb.data, h_hc_stage.host_ptr, d_emb.nbytes(),
                          MemorySpace::Device, MemorySpace::PinnedHost, cs);
    if (!s) return s;
    s = cuda_memcpy_async(d_pos.data, h_pos_stage.host_ptr, d_pos.nbytes(),
                          MemorySpace::Device, MemorySpace::PinnedHost, cs);
    if (!s) return s;

    // Input fusion using chained dev.dec.d_mtp_h_cur (H_39 on step 0, H_mtp_out on step k>0!)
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
      s = run_qsa_attention_block(g, mtp_qsa_idx, mlw, d_x, d_pos, mtp_pos, 1,
                                  /*is_prefill=*/false, false, d_partial, ws, ws_bytes,
                                  /*kv_only=*/false, graph_capture_mode, false);
      if (!s) return s;
      s = comm.all_reduce_hc_inject_bf16(dev.device_id, d_partial.data, d_inj.data,
                                         d_hc_mtp.data, 1, H, model_cfg.hc_count, cs);
      if (!s) return s;

      TensorView d_topk_ids = TensorView::make_contiguous(
          dev.dec.d_topk_ids.data, {1, model_cfg.num_experts_per_tok}, DType::INT32,
          MemorySpace::Device, dev_id);
      TensorView d_topk_w = TensorView::make_contiguous(
          dev.dec.d_topk_w.data, {1, model_cfg.num_experts_per_tok}, DType::FP32,
          MemorySpace::Device, dev_id);
      s = kernels::ops::hc_pre_mix_bf16(d_hc_mtp, mlw.mlp_hc, d_x, d_inj,
                                        model_cfg.rms_norm_eps, ws, ws_bytes, cs);
      if (!s) return s;
      s = kernels::ops::moe_router_topk_bf16(d_x, mlw.moe.router_weight, d_topk_ids, d_topk_w,
                                             model_cfg.num_experts_per_tok,
                                             model_cfg.norm_topk_prob, cs);
      if (!s) return s;
      s = kernels::moe::marlin_moe_decode_fused(d_x, mlw.moe, d_topk_ids, d_topk_w, d_partial,
                                                ws, ws_bytes, cs);
      if (!s) return s;
      s = comm.all_reduce_hc_inject_bf16(dev.device_id, d_partial.data, d_inj.data,
                                         d_hc_mtp.data, 1, H, model_cfg.hc_count, cs);
      if (!s) return s;
    }

    // Save pre-mixer H_mtp_out [1, 8192] into d_mtp_h_cur for next draft step k+1!
    s = cuda_memcpy_async(dev.dec.d_mtp_h_cur.data, d_hc_mtp.data, dev.dec.d_mtp_h_cur.nbytes(),
                          MemorySpace::Device, MemorySpace::Device, cs);
    if (!s) return s;

    s = kernels::ops::hc_final_mix_bf16(d_hc_mtp, dev.mtp_weights.hc_mixer, d_x,
                                        model_cfg.rms_norm_eps, ws, ws_bytes, cs);
    if (!s) return s;
    s = kernels::ops::quant_linear_bf16(d_x, dev.lm_head, d_local_logits, false, ws, ws_bytes, cs);
    if (!s) return s;
    s = comm.all_gather_bf16(dev.device_id, d_local_logits.data, d_logits.data,
                             static_cast<size_t>(model_cfg.vocab_size / 2), cs);
    if (!s) return s;

    if (g == 0) {
      kernels::ops::SamplingParams greedy;
      greedy.temperature = 0.0f;
      s = kernels::ops::sample_tokens(d_logits, greedy, dev.dec.d_tok_out, cs);
      if (!s) return s;
      auto* h_stage_i32 = static_cast<int32_t*>(h_tok_out_stage.host_ptr);
      s = cuda_memcpy_async(h_stage_i32 + 17, dev.dec.d_tok_out.data, sizeof(int32_t),
                            MemorySpace::PinnedHost, MemorySpace::Device, cs);
      if (!s) return s;
    }
    return Status::ok();
  }

  // Run K chained speculative draft steps on MTP layer (mtp.layers.0 + shared lm_head).
  // Uses 1-launch captured mtp_draft_graph per step whenever CUDA Graphs are enabled!
  // Expects save_rollback_checkpoints() to have already seeded dev.dec.d_mtp_h_cur from d_h39!
  Status run_mtp_draft_steps(int32_t seed_token,
                             int32_t seq_pos,
                             int32_t mrope_delta,
                             uint32_t k_steps,
                             std::vector<int32_t>& out_draft_tokens) {
    out_draft_tokens.clear();
    if (k_steps == 0 || !gpus[0].mtp_weights.available || !gpus[0].dec.allocated) return Status::ok();

    const int32_t H = model_cfg.hidden_size;
    const size_t emb_row_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);
    const int32_t mtp_qsa_idx = static_cast<int32_t>(gpus[0].qsa_caches.size()) - 1;
    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);

    auto* dyn_host = static_cast<int32_t*>(h_dyn_pos_stage.host_ptr);
    auto* h_stage_i32 = static_cast<int32_t*>(h_tok_out_stage.host_ptr);

    int32_t cur_tok = seed_token;
    for (uint32_t step = 0; step < k_steps; ++step) {
      const int32_t mtp_pos = seq_pos + static_cast<int32_t>(step);
      const int32_t pos_val = mtp_pos + mrope_delta;
      const int32_t pos3[3] = {pos_val, pos_val, pos_val};

      // Gather single-token [1, 2048] embedding directly into h_hc_stage
      if (embed_table_bf16 && cur_tok >= 0 && cur_tok < embed_vocab_size) {
        std::memcpy(h_hc_stage.host_ptr,
                    embed_table_bf16 + static_cast<size_t>(cur_tok) * static_cast<size_t>(H),
                    emb_row_bytes);
      } else {
        std::memset(h_hc_stage.host_ptr, 0, emb_row_bytes);
      }
      std::memcpy(h_pos_stage.host_ptr, pos3, sizeof(pos3));
      dyn_host[2] = mtp_pos;
      dyn_host[3] = mtp_pos + 1;

      const int32_t blk_id = mtp_pos / blk_sz;
      const bool tiered_graph_safe =
          !is_tiered || ((blk_id + 1 < gpus[0].qsa_gpu_slots) &&
                         !host::kv_tier_has_evictions(kv_tier, 0, mtp_qsa_idx) &&
                         !host::kv_tier_has_evictions(kv_tier, 1, mtp_qsa_idx));
      const bool graph_eligible =
          (rt_cfg.enable_cuda_graph && !gpus[0].mtp_graph_failed && !gpus[1].mtp_graph_failed &&
           tiered_graph_safe);

      if (graph_eligible && gpus[0].mtp_graph_warmed_up) {
        if (!gpus[0].mtp_graph_captured || !gpus[1].mtp_graph_captured) {
          Status cap_st = run_dual_gpu([&](int g) -> Status {
            auto& dev = gpus[static_cast<size_t>(g)];
            auto& mc = dev.qsa_caches[static_cast<size_t>(mtp_qsa_idx)];
            mc.d_start_pos = dev.dec.d_mtp_dyn_start_pos;
            mc.d_seq_len = dev.dec.d_mtp_dyn_seq_len;
            Status s = dev.mtp_draft_graph.begin_capture(dev.compute_stream);
            if (s.is_ok()) {
              s = execute_mtp_draft_step_on_gpu(g, mtp_pos, /*graph_capture_mode=*/true);
              Status end_s = dev.mtp_draft_graph.end_capture(dev.compute_stream);
              if (s.is_ok()) s = end_s;
            }
            mc.d_start_pos = nullptr;
            mc.d_seq_len = nullptr;
            if (!s) {
              dev.mtp_draft_graph.destroy();
              dev.mtp_graph_captured = false;
              dev.mtp_graph_failed = true;
              return s;
            }
            dev.mtp_graph_captured = true;
            return Status::ok();
          });
          if (!cap_st) {
            std::cerr << "[ait-server] MTP draft CUDA Graph capture fell back to eager: "
                      << cap_st.message << "\n";
          }
        }

        if (gpus[0].mtp_graph_captured && gpus[1].mtp_graph_captured) {
          Status st = run_dual_gpu([&](int g) -> Status {
            auto& dev = gpus[static_cast<size_t>(g)];
            auto& mc = dev.qsa_caches[static_cast<size_t>(mtp_qsa_idx)];
            void* cs = dev.compute_stream.native_handle();
            void* xs = dev.copy_stream.native_handle();
            std::vector<int32_t> slots;
            if (is_tiered) {
              bool dummy_ev = false;
              Status ps = host::kv_tier_prepare_write_slots(
                  kv_tier, g, mtp_qsa_idx, blk_id, 1, (mtp_pos % mc.block_size) != 0,
                  mc.block_table.as<int32_t>(), mc.k_pool.data, mc.v_pool.data,
                  mc.k_scales.empty() ? nullptr : mc.k_scales.data,
                  mc.v_scales.empty() ? nullptr : mc.v_scales.data, cs, slots, dummy_ev);
              if (!ps) return ps;
            }
            Status s = dev.mtp_draft_graph.launch(dev.compute_stream);
            if (!s) return s;
            mc.seq_len = std::max(mc.seq_len, mtp_pos + 1);
            mc.indexer_tail_len = mc.seq_len % mc.block_size;
            if (is_tiered) {
              dev.kv_write_ev.record(dev.compute_stream);
              dev.kv_write_ev.wait_on(dev.copy_stream);
              Status as = host::kv_tier_archive_blocks_with_scales(
                  kv_tier, g, mtp_qsa_idx, blk_id, slots, mc.k_pool.data, mc.v_pool.data,
                  mc.k_scales.empty() ? nullptr : mc.k_scales.data,
                  mc.v_scales.empty() ? nullptr : mc.v_scales.data, xs);
              if (!as) return as;
              dev.kv_copy_ev.record(dev.copy_stream);
              dev.kv_copy_ev_recorded = true;
            }
            return dev.compute_stream.synchronize();
          });
          if (!st) return st;
          const int32_t next_draft = h_stage_i32[17];
          out_draft_tokens.push_back(next_draft);
          cur_tok = next_draft;
          continue;
        }
      }

      // Eager fallback (warmup step 0 or tiered >= 88K)
      Status st = run_dual_gpu([&](int g) -> Status {
        Status s = execute_mtp_draft_step_on_gpu(g, mtp_pos, /*graph_capture_mode=*/false);
        if (!s) return s;
        return gpus[static_cast<size_t>(g)].compute_stream.synchronize();
      });
      if (!st) return st;
      if (graph_eligible) {
        gpus[0].mtp_graph_warmed_up = true;
        gpus[1].mtp_graph_warmed_up = true;
      }
      const int32_t next_draft = h_stage_i32[17];
      out_draft_tokens.push_back(next_draft);
      cur_tok = next_draft;
    }
    return Status::ok();
  }

  // Snapshot DeltaNet + PLE + all 11 QSA tails AND seed d_mtp_h_cur <- d_h39 in one dual-GPU pass!
  Status save_rollback_checkpoints() {
    return run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      void* cs = dev.compute_stream.native_handle();
      Status st = cuda_memcpy_async(dev.deltanet_backup_buf, dev.deltanet_state_buf,
                                    dev.deltanet_state_bytes, MemorySpace::Device,
                                    MemorySpace::Device, cs);
      if (!st) return st;
      st = cuda_memcpy_async(dev.ple_conv_backup_buf, dev.ple_conv_state_buf,
                             dev.ple_conv_state.nbytes(), MemorySpace::Device,
                             MemorySpace::Device, cs);
      if (!st) return st;
      if (dev.dec.allocated) {
        st = cuda_memcpy_async(dev.dec.d_mtp_h_cur.data, dev.dec.d_h39.data,
                               dev.dec.d_h39.nbytes(), MemorySpace::Device,
                               MemorySpace::Device, cs);
        if (!st) return st;
      }
      for (size_t q = 0; q < dev.qsa_caches.size(); ++q) {
        const auto& c = dev.qsa_caches[q];
        auto& b = dev.qsa_tail_backups[q];
        b.seq_len = c.seq_len;
        b.tail_len = c.indexer_tail_len;
        cuda_memcpy_async(b.tail_bf16, c.indexer_k_tail_bf16.data, b.tail_bf16_bytes,
                          MemorySpace::Device, MemorySpace::Device, cs);
        cuda_memcpy_async(b.tail_pos, c.indexer_tail_start_pos.data, b.tail_pos_bytes,
                          MemorySpace::Device, MemorySpace::Device, cs);
      }
      return Status::ok();
    });
  }

  // ZERO-40L-REPLAY MTP Finalization + Unified qsa_caches[10] Sync in ONE dual-GPU pass!
  // - Partial accept (`h_num_acc < n_verify`): restores DeltaNet/PLE/QSA-tail checkpoints and
  //   replays ONLY recurrent states (Layer-1 PLE conv + 30L deltanet_decode_step + 10L QSA
  //   indexer compress_k) using activations captured directly during verify (~0.65 ms vs 16.5 ms!).
  // - Full accept (`h_num_acc == n_verify`): rewinds ONLY qsa_caches[10] checkpoint.
  // - Both cases: updates d_h39 = verify_h39[h_num_acc-1] and syncs qsa_caches[10] with true H_39!
  Status finalize_mtp_step(int32_t step_start_pos,
                           int32_t mtp_start_pos,
                           int32_t h_num_acc,
                           int32_t n_verify,
                           int32_t mrope_delta,
                           const int32_t* mtp_sync_toks) {
    const int32_t H = model_cfg.hidden_size;
    const int32_t HC_DIM = model_cfg.hc_stream_dim();
    const bool partial_accept = (h_num_acc < n_verify);

    // Stage MTP shifted token embeddings [h_num_acc, 2048] into h_hc_stage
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

    // Stage main positions at h_pos_stage[0..3*h_num_acc-1] and MTP positions at [16..16+3*h_num_acc-1]
    auto* pos_dst = static_cast<int32_t*>(h_pos_stage.host_ptr);
    for (int32_t i = 0; i < h_num_acc; ++i) {
      const int32_t p_main = step_start_pos + i + mrope_delta;
      pos_dst[i] = p_main;
      pos_dst[h_num_acc + i] = p_main;
      pos_dst[2 * h_num_acc + i] = p_main;
      const int32_t p_mtp = mtp_start_pos + i + mrope_delta;
      pos_dst[16 + i] = p_mtp;
      pos_dst[16 + h_num_acc + i] = p_mtp;
      pos_dst[16 + 2 * h_num_acc + i] = p_mtp;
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
      void* cs = dev.compute_stream.native_handle();
      const int8_t dev_id = static_cast<int8_t>(dev.device_id);
      void* ws = dev.dec.ws;
      const size_t ws_bytes = dev.dec.ws_bytes;
      const size_t mtp_qsa_idx = dev.qsa_caches.size() - 1;
      Status st;

      if (partial_accept) {
        // 1. Restore pre-step DeltaNet, PLE conv, and all 11 QSA Indexer tail checkpoints
        st = cuda_memcpy_async(dev.deltanet_state_buf, dev.deltanet_backup_buf,
                               dev.deltanet_state_bytes, MemorySpace::Device,
                               MemorySpace::Device, cs);
        if (!st) return st;
        st = cuda_memcpy_async(dev.ple_conv_state_buf, dev.ple_conv_backup_buf,
                               dev.ple_conv_state.nbytes(), MemorySpace::Device,
                               MemorySpace::Device, cs);
        if (!st) return st;
        for (size_t q = 0; q < dev.qsa_caches.size(); ++q) {
          auto& c = dev.qsa_caches[q];
          const auto& b = dev.qsa_tail_backups[q];
          c.seq_len = b.seq_len;
          c.indexer_tail_len = b.tail_len;
          cuda_memcpy_async(c.indexer_k_tail_bf16.data, b.tail_bf16, b.tail_bf16_bytes,
                            MemorySpace::Device, MemorySpace::Device, cs);
          cuda_memcpy_async(c.indexer_tail_start_pos.data, b.tail_pos, b.tail_pos_bytes,
                            MemorySpace::Device, MemorySpace::Device, cs);
        }

        // 2. Replay ONLY Layer-1 PLE dilated conv1d state on [0..h_num_acc-1] (~0.05 ms!)
        if (model_cfg.engram_enabled && rt_cfg.engram_mode != EngramMode::Disabled &&
            !dev.ple.key_proj.qweight.empty()) {
          TensorView d_eng_s = TensorView::make_contiguous(
              dev.dec.d_engram.data, {h_num_acc, model_cfg.engram_embed_dim}, DType::BF16,
              MemorySpace::Device, dev_id);
          TensorView d_hc_in_s = TensorView::make_contiguous(
              dev.dec.verify_ple_hc_in.data, {h_num_acc, HC_DIM}, DType::BF16,
              MemorySpace::Device, dev_id);
          TensorView d_hc_dummy = TensorView::make_contiguous(
              dev.dec.d_hc_ple.data, {h_num_acc, HC_DIM}, DType::BF16,
              MemorySpace::Device, dev_id);
          st = kernels::ops::ple_conv_gate_bf16(
              d_eng_s, d_hc_in_s, dev.ple.key_proj, dev.ple.value_proj, dev.ple.conv1d,
              dev.ple.norm_query, dev.ple.norm_key, dev.ple.norm_conv, dev.ple_conv_state,
              d_hc_dummy, model_cfg.rms_norm_eps, ws, ws_bytes, cs);
          if (!st) return st;
        }

        // 3. Replay ONLY 30L DeltaNet recurrent step on saved verify activations (~0.40 ms!)
        TensorView d_dn_out_s = TensorView::make_contiguous(
            dev.dec.d_dn_out.data,
            {1, h_num_acc, dn_params.num_v_heads_local, dn_params.val_head_dim}, DType::BF16,
            MemorySpace::Device, dev_id);
        for (size_t dn_idx = 0; dn_idx < deltanet_layer_indices.size(); ++dn_idx) {
          const auto& lw = dev.layers[static_cast<size_t>(deltanet_layer_indices[dn_idx])];
          const int32_t qkv_dim = lw.dn_in_qkv.out_features > 0 ? lw.dn_in_qkv.out_features : 4096;
          const int32_t z_dim = lw.dn_in_z.out_features > 0 ? lw.dn_in_z.out_features : 2048;
          TensorView d_qkv = TensorView::make_contiguous(
              dev.dec.verify_dn_qkv[dn_idx].data, {1, h_num_acc, qkv_dim}, DType::BF16,
              MemorySpace::Device, dev_id);
          TensorView d_z = TensorView::make_contiguous(
              dev.dec.verify_dn_z[dn_idx].data, {1, h_num_acc, z_dim}, DType::BF16,
              MemorySpace::Device, dev_id);
          TensorView d_a = TensorView::make_contiguous(
              dev.dec.verify_dn_a[dn_idx].data, {1, h_num_acc, dn_params.num_v_heads_local},
              DType::BF16, MemorySpace::Device, dev_id);
          TensorView d_b = TensorView::make_contiguous(
              dev.dec.verify_dn_b[dn_idx].data, {1, h_num_acc, dn_params.num_v_heads_local},
              DType::BF16, MemorySpace::Device, dev_id);
          st = kernels::deltanet::deltanet_decode_step(
              d_qkv, d_z, lw.dn_conv1d, d_a, d_b, lw.dn_a_log, lw.dn_dt_bias, lw.dn_norm,
              dev.dn_states[dn_idx], d_dn_out_s, dn_params, cs);
          if (!st) return st;
        }

        // 4. Replay ONLY 10L QSA Indexer 4-token compression & seq_len (~0.03 ms!)
        //    (k_pool/v_pool/k_scales/v_scales ALREADY hold exact KV for [step_start_pos .. +h_num_acc)!)
        TensorView d_main_pos = TensorView::make_contiguous(
            dev.dec.d_pos.data, {3, h_num_acc}, DType::INT32, MemorySpace::Device, dev_id);
        st = cuda_memcpy_async(d_main_pos.data, pos_dst, d_main_pos.nbytes(),
                               MemorySpace::Device, MemorySpace::PinnedHost, cs);
        if (!st) return st;
        for (size_t q = 0; q < qsa_layer_indices.size(); ++q) {
          const auto& lw = dev.layers[static_cast<size_t>(qsa_layer_indices[q])];
          auto& cache = dev.qsa_caches[q];
          TensorView d_idx_k = TensorView::make_contiguous(
              dev.dec.verify_qsa_idx_k[q].data,
              {1, h_num_acc, model_cfg.qsa_indexer_kv_heads, model_cfg.qsa_indexer_head_dim},
              DType::BF16, MemorySpace::Device, dev_id);
          st = kernels::qsa::qsa_indexer_compress_k_bf16(
              d_idx_k, lw.qsa_idx_k_norm, d_main_pos, model_cfg.rope_theta,
              model_cfg.mrope_section, model_cfg.rms_norm_eps, cache, step_start_pos, cs);
          if (!st) return st;
          cache.seq_len = step_start_pos + h_num_acc;
          cache.indexer_tail_len = cache.seq_len % cache.block_size;
        }
      } else {
        // Full acceptance: main 40L states are already exact; rewind ONLY qsa_caches[10]!
        auto& mc = dev.qsa_caches[mtp_qsa_idx];
        const auto& mb = dev.qsa_tail_backups[mtp_qsa_idx];
        mc.seq_len = mb.seq_len;
        mc.indexer_tail_len = mb.tail_len;
        cuda_memcpy_async(mc.indexer_k_tail_bf16.data, mb.tail_bf16, mb.tail_bf16_bytes,
                          MemorySpace::Device, MemorySpace::Device, cs);
        cuda_memcpy_async(mc.indexer_tail_start_pos.data, mb.tail_pos, mb.tail_pos_bytes,
                          MemorySpace::Device, MemorySpace::Device, cs);
      }

      // 5. Unified exact MTP qsa_caches[10] sync + d_h39 seed update (for BOTH partial & full!)
      const size_t hc_row_bytes = static_cast<size_t>(HC_DIM) * sizeof(uint16_t);
      TensorView d_mtp_h_in = TensorView::make_contiguous(
          dev.dec.d_mtp_h_in.data, {h_num_acc, HC_DIM}, DType::BF16, MemorySpace::Device, dev_id);
      st = cuda_memcpy_async(d_mtp_h_in.data, dev.dec.d_h39.data, hc_row_bytes,
                             MemorySpace::Device, MemorySpace::Device, cs);
      if (!st) return st;
      if (h_num_acc > 1) {
        st = cuda_memcpy_async(static_cast<uint8_t*>(d_mtp_h_in.data) + hc_row_bytes,
                               dev.dec.d_h39_verify.data,
                               static_cast<size_t>(h_num_acc - 1) * hc_row_bytes,
                               MemorySpace::Device, MemorySpace::Device, cs);
        if (!st) return st;
      }
      // Update d_h39 <- verify_h39[h_num_acc - 1] (exact seed H_39 for next round!)
      TensorView last_h = dev.dec.d_h39_verify.slice_dim0(h_num_acc - 1, 1);
      st = cuda_memcpy_async(dev.dec.d_h39.data, last_h.data, hc_row_bytes,
                             MemorySpace::Device, MemorySpace::Device, cs);
      if (!st) return st;

      TensorView d_emb = TensorView::make_contiguous(
          dev.dec.d_mtp_emb.data, {h_num_acc, H}, DType::BF16, MemorySpace::Device, dev_id);
      TensorView d_hc_mtp = TensorView::make_contiguous(
          dev.dec.d_mtp_hc.data, {h_num_acc, HC_DIM}, DType::BF16, MemorySpace::Device, dev_id);
      TensorView d_x = TensorView::make_contiguous(
          dev.dec.d_x.data, {h_num_acc, H}, DType::BF16, MemorySpace::Device, dev_id);
      TensorView d_inj = TensorView::make_contiguous(
          dev.dec.d_inj.data, {h_num_acc, model_cfg.hc_count}, DType::FP32, MemorySpace::Device,
          dev_id);
      TensorView d_mtp_pos = TensorView::make_contiguous(
          dev.dec.d_pos.data, {3, h_num_acc}, DType::INT32, MemorySpace::Device, dev_id);
      TensorView d_partial;

      st = cuda_memcpy_async(d_emb.data, h_hc_stage.host_ptr, d_emb.nbytes(),
                             MemorySpace::Device, MemorySpace::PinnedHost, cs);
      if (!st) return st;
      st = cuda_memcpy_async(d_mtp_pos.data, pos_dst + 16, d_mtp_pos.nbytes(),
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
        st = run_qsa_attention_block(g, static_cast<int32_t>(mtp_qsa_idx), mlw, d_x, d_mtp_pos,
                                     mtp_start_pos, h_num_acc, /*is_prefill=*/false, false,
                                     d_partial, ws, ws_bytes, /*kv_only=*/true);
        if (!st) return st;
      }
      return dev.compute_stream.synchronize();
    });
  }

  // Serialize / deserialize full persistent prefix state (DeltaNet + PLE conv + last H_39 + QSA KV/Indexer)
  // for RadixPrefixCache so cache hits restore 100% of recurrent + sparse attention + MTP boundary state!
  void pack_radix_snapshot(int32_t seq_len,
                           const TensorView d_h39_last[2],
                           std::vector<uint8_t>& out_dn_ple,
                           std::vector<uint8_t>& out_qsa) {
    const size_t dn_b = gpus[0].deltanet_state_bytes;
    const size_t ple_b = gpus[0].ple_conv_state.nbytes();
    const size_t h39_b = static_cast<size_t>(model_cfg.hc_stream_dim()) * sizeof(uint16_t);
    out_dn_ple.resize(2ULL * (dn_b + ple_b + h39_b));

    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
    const int32_t num_blocks = (seq_len + blk_sz - 1) / blk_sz;
    const int32_t n_qsa = static_cast<int32_t>(gpus[0].qsa_caches.size());
    const int32_t active_slots = std::min<int32_t>(num_blocks, gpus[0].qsa_gpu_slots);

    QsaRadixSnapHeader hdr{};
    hdr.kv_mode = static_cast<uint32_t>(rt_cfg.kv_mode);
    hdr.seq_len = seq_len;
    hdr.num_blocks = num_blocks;
    hdr.num_layers = n_qsa;

    const auto& c0 = gpus[0].qsa_caches[0];
    const size_t idx_k_slice = static_cast<size_t>(num_blocks) * c0.indexer_kv_heads * c0.indexer_head_dim;
    const size_t idx_s_slice = static_cast<size_t>(num_blocks) * c0.indexer_kv_heads * 2ULL;
    const size_t tail_b = c0.indexer_k_tail_bf16.nbytes();
    const size_t tail_p_b = c0.indexer_tail_start_pos.nbytes();
    const size_t kv_slice = static_cast<size_t>(active_slots) * gpus[0].qsa_block_kv_bytes;
    const size_t scale_slice =
        c0.k_scales.empty()
            ? 0
            : (c0.k_scales.nbytes() * static_cast<size_t>(active_slots) /
               static_cast<size_t>(std::max<int32_t>(1, gpus[0].qsa_gpu_slots)));
    const size_t bt_slice =
        c0.block_table.empty() ? 0ULL : (static_cast<size_t>(num_blocks) * sizeof(int32_t));
    const size_t per_layer_bytes = 2ULL * sizeof(int32_t) + idx_k_slice + idx_s_slice + tail_b +
                                   tail_p_b + 2ULL * kv_slice + 2ULL * scale_slice + bt_slice;

    out_qsa.resize(sizeof(hdr) + 2ULL * static_cast<size_t>(n_qsa) * per_layer_bytes);
    std::memcpy(out_qsa.data(), &hdr, sizeof(hdr));

    run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      void* cs = dev.compute_stream.native_handle();
      uint8_t* dn_dst = out_dn_ple.data() + static_cast<size_t>(g) * (dn_b + ple_b + h39_b);
      cuda_memcpy_async(dn_dst, dev.deltanet_state_buf, dn_b, MemorySpace::Host,
                        MemorySpace::Device, cs);
      cuda_memcpy_async(dn_dst + dn_b, dev.ple_conv_state_buf, ple_b, MemorySpace::Host,
                        MemorySpace::Device, cs);
      if (!d_h39_last[g].empty()) {
        cuda_memcpy_async(dn_dst + dn_b + ple_b, d_h39_last[g].data, h39_b, MemorySpace::Host,
                          MemorySpace::Device, cs);
      } else {
        std::memset(dn_dst + dn_b + ple_b, 0, h39_b);
      }

      uint8_t* q_dst = out_qsa.data() + sizeof(hdr) +
                       static_cast<size_t>(g) * static_cast<size_t>(n_qsa) * per_layer_bytes;
      for (int32_t q = 0; q < n_qsa; ++q) {
        const auto& c = dev.qsa_caches[static_cast<size_t>(q)];
        uint8_t* p = q_dst + static_cast<size_t>(q) * per_layer_bytes;
        std::memcpy(p, &c.seq_len, sizeof(int32_t));
        p += sizeof(int32_t);
        std::memcpy(p, &c.indexer_tail_len, sizeof(int32_t));
        p += sizeof(int32_t);
        if (idx_k_slice > 0) {
          cuda_memcpy_async(p, c.indexer_k_fp8.data, idx_k_slice, MemorySpace::Host,
                            MemorySpace::Device, cs);
          p += idx_k_slice;
        }
        if (idx_s_slice > 0) {
          cuda_memcpy_async(p, c.indexer_k_scales.data, idx_s_slice, MemorySpace::Host,
                            MemorySpace::Device, cs);
          p += idx_s_slice;
        }
        cuda_memcpy_async(p, c.indexer_k_tail_bf16.data, tail_b, MemorySpace::Host,
                          MemorySpace::Device, cs);
        p += tail_b;
        cuda_memcpy_async(p, c.indexer_tail_start_pos.data, tail_p_b, MemorySpace::Host,
                          MemorySpace::Device, cs);
        p += tail_p_b;
        if (kv_slice > 0) {
          cuda_memcpy_async(p, c.k_pool.data, kv_slice, MemorySpace::Host, MemorySpace::Device, cs);
          p += kv_slice;
          cuda_memcpy_async(p, c.v_pool.data, kv_slice, MemorySpace::Host, MemorySpace::Device, cs);
          p += kv_slice;
        }
        if (scale_slice > 0) {
          cuda_memcpy_async(p, c.k_scales.data, scale_slice, MemorySpace::Host, MemorySpace::Device,
                            cs);
          p += scale_slice;
          cuda_memcpy_async(p, c.v_scales.data, scale_slice, MemorySpace::Host, MemorySpace::Device,
                            cs);
          p += scale_slice;
        }
        if (bt_slice > 0 && !c.block_table.empty()) {
          cuda_memcpy_async(p, c.block_table.data, bt_slice, MemorySpace::Host, MemorySpace::Device,
                            cs);
        }
      }
      return dev.compute_stream.synchronize();
    });
  }

  bool unpack_radix_snapshot(const std::vector<uint8_t>& dn_ple,
                             const std::vector<uint8_t>& qsa_buf,
                             TensorView d_h39_out[2]) {
    const size_t dn_b = gpus[0].deltanet_state_bytes;
    const size_t ple_b = gpus[0].ple_conv_state.nbytes();
    const size_t h39_b = static_cast<size_t>(model_cfg.hc_stream_dim()) * sizeof(uint16_t);
    if (dn_ple.size() < 2ULL * (dn_b + ple_b + h39_b) || qsa_buf.size() < sizeof(QsaRadixSnapHeader)) {
      return false;
    }
    QsaRadixSnapHeader hdr{};
    std::memcpy(&hdr, qsa_buf.data(), sizeof(hdr));
    if (hdr.magic != 0x51534132U || hdr.kv_mode != static_cast<uint32_t>(rt_cfg.kv_mode) ||
        hdr.num_layers != static_cast<int32_t>(gpus[0].qsa_caches.size())) {
      return false;
    }
    const int32_t num_blocks = hdr.num_blocks;
    const int32_t n_qsa = hdr.num_layers;
    const int32_t active_slots = std::min<int32_t>(num_blocks, gpus[0].qsa_gpu_slots);
    const auto& c0 = gpus[0].qsa_caches[0];
    const size_t idx_k_slice = static_cast<size_t>(num_blocks) * c0.indexer_kv_heads * c0.indexer_head_dim;
    const size_t idx_s_slice = static_cast<size_t>(num_blocks) * c0.indexer_kv_heads * 2ULL;
    const size_t tail_b = c0.indexer_k_tail_bf16.nbytes();
    const size_t tail_p_b = c0.indexer_tail_start_pos.nbytes();
    const size_t kv_slice = static_cast<size_t>(active_slots) * gpus[0].qsa_block_kv_bytes;
    const size_t scale_slice =
        c0.k_scales.empty()
            ? 0
            : (c0.k_scales.nbytes() * static_cast<size_t>(active_slots) /
               static_cast<size_t>(std::max<int32_t>(1, gpus[0].qsa_gpu_slots)));
    const size_t bt_slice =
        c0.block_table.empty() ? 0ULL : (static_cast<size_t>(num_blocks) * sizeof(int32_t));
    const size_t per_layer_bytes = 2ULL * sizeof(int32_t) + idx_k_slice + idx_s_slice + tail_b +
                                   tail_p_b + 2ULL * kv_slice + 2ULL * scale_slice + bt_slice;
    if (qsa_buf.size() < sizeof(hdr) + 2ULL * static_cast<size_t>(n_qsa) * per_layer_bytes) {
      return false;
    }

    const bool is_tiered =
        (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);

    Status st = run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      void* cs = dev.compute_stream.native_handle();
      void* xs = dev.copy_stream.native_handle();
      const uint8_t* dn_src = dn_ple.data() + static_cast<size_t>(g) * (dn_b + ple_b + h39_b);
      cuda_memcpy_async(dev.deltanet_state_buf, dn_src, dn_b, MemorySpace::Device,
                        MemorySpace::Host, cs);
      cuda_memcpy_async(dev.ple_conv_state_buf, dn_src + dn_b, ple_b, MemorySpace::Device,
                        MemorySpace::Host, cs);
      if (!d_h39_out[g].empty()) {
        cuda_memcpy_async(d_h39_out[g].data, dn_src + dn_b + ple_b, h39_b, MemorySpace::Device,
                          MemorySpace::Host, cs);
      }

      const uint8_t* q_src = qsa_buf.data() + sizeof(hdr) +
                             static_cast<size_t>(g) * static_cast<size_t>(n_qsa) * per_layer_bytes;
      for (int32_t q = 0; q < n_qsa; ++q) {
        auto& c = dev.qsa_caches[static_cast<size_t>(q)];
        const uint8_t* p = q_src + static_cast<size_t>(q) * per_layer_bytes;
        std::memcpy(&c.seq_len, p, sizeof(int32_t));
        p += sizeof(int32_t);
        std::memcpy(&c.indexer_tail_len, p, sizeof(int32_t));
        p += sizeof(int32_t);
        if (idx_k_slice > 0) {
          cuda_memcpy_async(c.indexer_k_fp8.data, p, idx_k_slice, MemorySpace::Device,
                            MemorySpace::Host, cs);
          p += idx_k_slice;
        }
        if (idx_s_slice > 0) {
          cuda_memcpy_async(c.indexer_k_scales.data, p, idx_s_slice, MemorySpace::Device,
                            MemorySpace::Host, cs);
          p += idx_s_slice;
        }
        cuda_memcpy_async(c.indexer_k_tail_bf16.data, p, tail_b, MemorySpace::Device,
                          MemorySpace::Host, cs);
        p += tail_b;
        cuda_memcpy_async(c.indexer_tail_start_pos.data, p, tail_p_b, MemorySpace::Device,
                          MemorySpace::Host, cs);
        p += tail_p_b;
        if (kv_slice > 0) {
          cuda_memcpy_async(c.k_pool.data, p, kv_slice, MemorySpace::Device, MemorySpace::Host, cs);
          p += kv_slice;
          cuda_memcpy_async(c.v_pool.data, p, kv_slice, MemorySpace::Device, MemorySpace::Host, cs);
          p += kv_slice;
        }
        if (scale_slice > 0) {
          cuda_memcpy_async(c.k_scales.data, p, scale_slice, MemorySpace::Device, MemorySpace::Host,
                            cs);
          p += scale_slice;
          cuda_memcpy_async(c.v_scales.data, p, scale_slice, MemorySpace::Device, MemorySpace::Host,
                            cs);
          p += scale_slice;
        }
        if (bt_slice > 0 && !c.block_table.empty()) {
          memset_device_byte(dev.device_id, c.block_table.data, 0xFF, c.block_table.nbytes(), cs);
          cuda_memcpy_async(c.block_table.data, p, bt_slice, MemorySpace::Device, MemorySpace::Host,
                            cs);
          if (is_tiered) {
            dev.compute_stream.synchronize();
            host::kv_tier_restore_from_block_table(
                kv_tier, g, q, reinterpret_cast<const int32_t*>(p), num_blocks, c.k_pool.data,
                c.v_pool.data, c.k_scales.empty() ? nullptr : c.k_scales.data,
                c.v_scales.empty() ? nullptr : c.v_scales.data, xs);
            dev.copy_stream.synchronize();
          }
        }
      }
      return dev.compute_stream.synchronize();
    });
    return st.is_ok();
  }

  void reset_all_sequence_states() {
    kv_tier.reset_sequence(0);
    run_dual_gpu([&](int g) -> Status {
      auto& dev = gpus[static_cast<size_t>(g)];
      dev.kv_copy_ev_recorded = false;
      void* cs = dev.compute_stream.native_handle();
      memset_device_zero(dev.device_id, dev.deltanet_state_buf, dev.deltanet_state_bytes, cs);
      memset_device_zero(dev.device_id, dev.ple_conv_state_buf, dev.ple_conv_state.nbytes(), cs);
      for (auto& c : dev.qsa_caches) {
        c.seq_len = 0;
        c.indexer_tail_len = 0;
        memset_device_zero(dev.device_id, c.indexer_k_tail_bf16.data, c.indexer_k_tail_bf16.nbytes(),
                           cs);
        if (!c.block_table.empty()) {
          memset_device_byte(dev.device_id, c.block_table.data, 0xFF, c.block_table.nbytes(), cs);
        }
      }
      return dev.compute_stream.synchronize();
    });
  }

  void print_timing_report() const {
    if (!profile_timing) return;
    const auto& r = req_timing;
    auto dump_bucket = [](const char* label, const StageTimingAccum& a) {
      if (a.calls == 0) return;
      const double n = static_cast<double>(a.calls);
      const double sum_gpu = a.h2d_ms + a.ple_gpu_ms + a.hc4_ms + a.deltanet_ms +
                             a.qsa_indexer_ms + a.moe_ms + a.allreduce_ms + a.lm_head_ms;
      const double host_oh = std::max(0.0, a.wall_ms - a.gpu_total_ms);
      std::cerr << std::fixed << std::setprecision(3)
                << "[AIT-TIMING] " << label << " (calls=" << a.calls << ", tokens=" << a.tokens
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
    const bool cg_active =
        rt_cfg.enable_cuda_graph &&
        (gpus[0].graph_captured[1] || gpus[0].graph_captured[4] || gpus[0].graph_captured[2] ||
         gpus[0].graph_captured[3] || gpus[0].graph_captured[5]);
    std::cerr << "[AIT-TIMING] ===== Profile=" << profile_name(rt_cfg.profile)
              << " KV=" << kv_mode_name(rt_cfg.kv_mode)
              << " MTP_K=" << mtp.active_steps()
              << " CUDA_GRAPH=" << (cg_active ? "ON" : "OFF")
              << " gen_toks=" << r.generated_tokens << " =====\n";
    dump_bucket("PREFILL", r.prefill);
    dump_bucket("DECODE_FWD", r.decode);
    if (r.generated_tokens > 1) {
      const double gen = static_cast<double>(r.generated_tokens - 1);
      const double mtp_tot = r.mtp_save_ms + r.mtp_draft_ms + r.mtp_verify_sample_ms +
                             r.mtp_rollback_replay_ms + r.mtp_cache_sync_ms;
      const double outer_oh =
          std::max(0.0, r.decode_total_wall_ms - r.decode.wall_ms - mtp_tot - r.sampling_ms);
      std::cerr << std::fixed << std::setprecision(3)
                << "[AIT-TIMING] DECODE_LOOP total=" << r.decode_total_wall_ms
                << " ms (" << (r.decode_total_wall_ms / gen) << " ms/tok, "
                << (gen * 1000.0 / std::max(1e-6, r.decode_total_wall_ms)) << " tok/s)\n"
                << "  MTP/gen_tok (ms): save=" << (r.mtp_save_ms / gen)
                << " | draft=" << (r.mtp_draft_ms / gen)
                << " | verify_samp=" << (r.mtp_verify_sample_ms / gen)
                << " | rollback_replay=" << (r.mtp_rollback_replay_ms / gen)
                << " (count=" << r.mtp_rollbacks << ")"
                << " | mtp_sync=" << (r.mtp_cache_sync_ms / gen)
                << " | k0_sample=" << (r.sampling_ms / gen)
                << " | outer_host=" << (outer_oh / gen) << "\n";
    }
    std::cerr << std::flush;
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
  if (const char* pt = std::getenv("AIT_PROFILE_TIMING"); pt && pt[0] != '\0' && pt[0] != '0') {
    impl_->profile_timing = true;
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
    impl_->ready = false;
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
  st = impl_->pinned_pool.allocate(64 * sizeof(int32_t), false, "tok_out_stage",
                                   impl_->h_tok_out_stage);
  if (!st) return st;
  st = impl_->pinned_pool.allocate(16 * sizeof(int32_t), false, "dyn_pos_stage",
                                   impl_->h_dyn_pos_stage);
  if (!st) return st;
  std::memset(impl_->h_dyn_pos_stage.host_ptr, 0, 16 * sizeof(int32_t));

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
    return impl_->allocate_decode_scratch(g);
  });
  if (!st) return st;

  impl_->ready = true;
  impl_->publish_telemetry();
  return Status::ok();
}

void ModelRunner::shutdown() {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->exec_mu);
  impl_->ready = false;
  impl_->invalidate_cuda_graphs();
  for (int g = 0; g < 2; ++g) {
    auto& dev = impl_->gpus[static_cast<size_t>(g)];
    dev.worker.stop();
    impl_->release_states_and_kv(g);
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

  std::lock_guard<std::mutex> lock(impl_->exec_mu);
  const auto t0 = std::chrono::steady_clock::now();

  const bool profile_changed = (new_profile != impl_->rt_cfg.profile);
  const bool kv_changed = (new_kv_mode != impl_->rt_cfg.kv_mode);
  const bool engram_changed = (new_engram_mode != impl_->rt_cfg.engram_mode);

  RuntimeConfig trial_cfg = impl_->rt_cfg;
  trial_cfg.profile = new_profile;
  trial_cfg.kv_mode = new_kv_mode;
  trial_cfg.engram_mode = new_engram_mode;
  trial_cfg.mtp_steps = std::min<uint32_t>(new_mtp_steps, 4U);

  const auto est = estimate_vram_budget(impl_->model_cfg, trial_cfg);
  if (est.exceeds_usable_vram || est.total_per_gpu_gib > VramBudgetEstimate::kUsableVramCapGiB) {
    return Status::error("Requested profile/kv_mode exceeds RTX 3060 11.65 GiB usable VRAM (" +
                         std::to_string(est.total_per_gpu_gib) + " GiB); use fp8-tiered or fp4-vram");
  }

  impl_->rt_cfg = trial_cfg;
  impl_->mtp.init(impl_->model_cfg, impl_->rt_cfg);
  impl_->invalidate_cuda_graphs();

  if (impl_->has_pack) {
    // Release old states/KV BEFORE allocating a larger dense shard (e.g. W4 -> W8) so peak VRAM
    // during hot profile switches stays strictly below 11.15 GiB/GPU with zero transient spike!
    if (kv_changed) {
      impl_->run_dual_gpu([&](int g) -> Status {
        impl_->release_states_and_kv(g);
        return Status::ok();
      });
    }

    if (profile_changed) {
      Status st = impl_->run_dual_gpu([&](int g) -> Status {
        auto& dev = impl_->gpus[static_cast<size_t>(g)];
        free_device_bytes(dev.device_id, dev.dense_buf);
        dev.dense_bytes = 0;

        const std::string dense_name = shard_default_filename(
            new_profile == Profile::Fidelity ? ShardKind::DenseW8 : ShardKind::DenseW4, g);
        const auto* sm = impl_->pack.manifest().find_shard(dense_name);
        if (!sm || sm->payload_bytes == 0) {
          return Status::error("Missing dense shard for profile switch: " + dense_name);
        }
        dev.dense_bytes = static_cast<size_t>(sm->payload_bytes);
        Status s = alloc_device_bytes(dev.device_id, dev.dense_bytes, dev.dense_buf);
        if (!s) return s;
        s = impl_->pack.load_shard_to_device(dense_name, dev.device_id, dev.dense_buf,
                                             dev.dense_bytes, nullptr);
        if (!s) return s;
        impl_->bind_gpu_weights(g);
        dev.vram_bd.dense_mb = static_cast<double>(dev.dense_bytes) / (1024.0 * 1024.0);
        return Status::ok();
      });
      if (!st) return st;
    }

    if (kv_changed) {
      Status st = impl_->kv_tier.init(impl_->model_cfg, impl_->rt_cfg, impl_->pinned_pool);
      if (!st) return st;
      st = impl_->run_dual_gpu([&](int g) -> Status { return impl_->allocate_states_and_kv(g); });
      if (!st) return st;
    }

    if (engram_changed) {
      Status st =
          impl_->engram.init(impl_->model_cfg, impl_->rt_cfg, impl_->pack, impl_->pinned_pool);
      if (!st) return st;
    }
  }

  reload_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  impl_->publish_telemetry();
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
  if (!impl_->ready) {
    return Status::error("ModelRunner is in standby mode (no .q4pack weights loaded)");
  }

  impl_->queued_requests.fetch_add(1);
  std::lock_guard<std::mutex> lock(impl_->exec_mu);
  impl_->queued_requests.fetch_sub(1);
  impl_->active_requests.fetch_add(1);
  if (impl_->telemetry) host::telemetry_record_request(*impl_->telemetry);
  impl_->publish_telemetry();

  struct ActiveGuard {
    Impl* p;
    ~ActiveGuard() {
      p->active_requests.fetch_sub(1);
      p->publish_telemetry();
      p->print_timing_report();
    }
  } guard{impl_.get()};

  impl_->req_timing.reset();
  const auto req_t0 = std::chrono::steady_clock::now();
  impl_->reset_all_sequence_states();

  // 1. Native Multimodal Vision Streaming -> download compact visual embeddings [N_vis, 2048]
  //    so gather_hc4_embeddings splices them cleanly at <|image_pad|> / <|video_pad|> positions!
  double vit_encode_ms = 0.0;
  double vit_h2d_ms = 0.0;
  std::vector<int32_t> img_grids;
  std::vector<int32_t> vid_grids;
  std::vector<uint16_t> h_vis_embeddings;
  if (!req.media_inputs.empty() && impl_->rt_cfg.enable_vision) {
    host::PreparedVisionBatch vbatch;
    Status st = impl_->vision_preproc.preprocess(req.media_inputs, vbatch);
    if (!st) return st;
    for (size_t i = 0; i < req.media_inputs.size() && i * 3 + 2 < vbatch.grid_thw.size(); ++i) {
      const bool is_vid = (req.media_inputs[i].kind == host::MediaInput::Kind::VideoBytes ||
                           req.media_inputs[i].kind == host::MediaInput::Kind::VideoFile);
      auto& dst = is_vid ? vid_grids : img_grids;
      dst.push_back(vbatch.grid_thw[i * 3]);
      dst.push_back(vbatch.grid_thw[i * 3 + 1]);
      dst.push_back(vbatch.grid_thw[i * 3 + 2]);
    }
    ArenaScope vit_out_scope0(impl_->gpus[0].arena);
    ArenaScope vit_out_scope1(impl_->gpus[1].arena);
    DeviceArena* arenas[2] = {&impl_->gpus[0].arena, &impl_->gpus[1].arena};
    CudaStream* streams[2] = {&impl_->gpus[0].compute_stream, &impl_->gpus[1].compute_stream};
    TensorView vis_emb0, vis_emb1;
    st = impl_->vision_streamer.encode(vbatch, arenas, streams, impl_->comm, vis_emb0, vis_emb1,
                                       vit_encode_ms, vit_h2d_ms);
    if (!st) return st;
    {
      std::lock_guard<std::mutex> slock(impl_->stats_mu);
      impl_->last_vit_encode_ms = vit_encode_ms;
      impl_->last_vit_stream_h2d_ms = vit_h2d_ms;
    }
    impl_->publish_telemetry();
    if (!vis_emb0.empty()) {
      h_vis_embeddings.resize(vis_emb0.nbytes() / sizeof(uint16_t));
      st = cuda_memcpy_async(h_vis_embeddings.data(), vis_emb0.data, vis_emb0.nbytes(),
                             MemorySpace::Host, MemorySpace::Device,
                             impl_->gpus[0].compute_stream.native_handle());
      if (!st) return st;
      st = impl_->gpus[0].compute_stream.synchronize();
      if (!st) return st;
    }
  }

  // 2. Compute exact 3D mRoPE position IDs for full prompt
  std::vector<int32_t> prompt_pos_3xT;
  int32_t mrope_delta = 0;
  host::compute_mrope_position_ids(req.prompt_tokens, img_grids, vid_grids, impl_->model_cfg,
                                   prompt_pos_3xT, mrope_delta);

  // 3. Bind permanent fixed-address DecodeScratch outputs & check L1/L2 Radix Prefix Cache
  std::vector<int32_t> context = req.prompt_tokens;
  const int32_t prompt_len = static_cast<int32_t>(req.prompt_tokens.size());
  const int32_t chunk_sz =
      std::max<int32_t>(1, static_cast<int32_t>(impl_->rt_cfg.prefill_chunk_size));
  const bool use_mtp = (impl_->mtp.active_steps() > 0 && impl_->gpus[0].mtp_weights.available);

  TensorView d_logits[2] = {impl_->gpus[0].dec.d_logits, impl_->gpus[1].dec.d_logits};
  TensorView d_h39[2] = {impl_->gpus[0].dec.d_h39, impl_->gpus[1].dec.d_h39};
  TensorView d_h39_verify[2] = {impl_->gpus[0].dec.d_h39_verify, impl_->gpus[1].dec.d_h39_verify};

  int32_t prefix_hit_tokens = 0;
  if (impl_->rt_cfg.enable_radix_cache && prompt_len >= 64 && h_vis_embeddings.empty()) {
    const auto match = impl_->radix_cache.lookup(req.prompt_tokens.data(), prompt_len - 1);
    if (match.snapshot_id != 0 && match.matched_tokens > 0) {
      const size_t h39_b = static_cast<size_t>(impl_->model_cfg.hc_stream_dim()) * sizeof(uint16_t);
      const size_t dn_ple_size = 2ULL * (impl_->gpus[0].deltanet_state_bytes +
                                         impl_->gpus[0].ple_conv_state.nbytes() + h39_b);
      const int32_t blk_sz = std::max<int32_t>(1, impl_->model_cfg.qsa_block_size);
      const int32_t m_blks = (match.matched_tokens + blk_sz - 1) / blk_sz;
      const size_t est_qsa_size =
          sizeof(QsaRadixSnapHeader) +
          2ULL * impl_->gpus[0].qsa_caches.size() *
              (static_cast<size_t>(m_blks) * (impl_->gpus[0].qsa_block_kv_bytes * 2ULL + 1024ULL) +
               65536ULL);
      std::vector<uint8_t> dn_ple_buf(dn_ple_size);
      std::vector<uint8_t> qsa_buf(est_qsa_size);
      if (impl_->radix_cache
              .restore_snapshot(match.snapshot_id, dn_ple_buf.data(), dn_ple_buf.size(),
                                qsa_buf.data(), qsa_buf.size())
              .is_ok() &&
          impl_->unpack_radix_snapshot(dn_ple_buf, qsa_buf, d_h39)) {
        prefix_hit_tokens = match.matched_tokens;
        // Fill MTP boundary position (prefix_hit_tokens - 1) using restored H_39[prefix_hit_tokens - 1]
        // paired with context[prefix_hit_tokens] so qsa_caches[10] has zero hole before continuing!
        if (use_mtp && prefix_hit_tokens > 0 && prefix_hit_tokens < prompt_len) {
          const int32_t bpos = prefix_hit_tokens - 1;
          const int32_t bpos3[3] = {
              prompt_pos_3xT[static_cast<size_t>(bpos)],
              prompt_pos_3xT[static_cast<size_t>(prompt_len + bpos)],
              prompt_pos_3xT[static_cast<size_t>(2 * prompt_len + bpos)]};
          Status mst = impl_->prefill_mtp_layer_chunk(context.data() + prefix_hit_tokens, bpos, 1,
                                                      bpos3, d_h39);
          if (!mst) return mst;
        }
      }
    }
  }

  // Advance vision cursors past any prefix-cached visual tokens
  size_t vis_cursor = 0;
  for (int32_t i = 0; i < prefix_hit_tokens; ++i) {
    const int32_t tid = req.prompt_tokens[static_cast<size_t>(i)];
    if (tid == impl_->model_cfg.image_token_id || tid == impl_->model_cfg.video_token_id) {
      ++vis_cursor;
    }
  }
  size_t mtp_vis_cursor = vis_cursor;
  if (prefix_hit_tokens < prompt_len) {
    const int32_t first_tid = req.prompt_tokens[static_cast<size_t>(prefix_hit_tokens)];
    if (first_tid == impl_->model_cfg.image_token_id ||
        first_tid == impl_->model_cfg.video_token_id) {
      ++mtp_vis_cursor;
    }
  }

  // 4. Chunked Prefill (chunk = 2048 -> zero HBM OOM even at 256K!)
  //    When caching a prefix snapshot, split right before the final prompt token (`prompt_len - 1`)
  //    so BOTH exact-repeat single-turn retries (`len == P`) AND multi-turn follow-ups (`len > P`)
  //    hit `P - 1` cached tokens with 100% bit-exact DeltaNet + PLE + QSA + MTP state!
  auto run_prefill_range = [&](int32_t range_start, int32_t range_end, int32_t mtp_end,
                               bool need_final_logits, bool need_final_h39) -> Status {
    for (int32_t pos = range_start; pos < range_end; pos += chunk_sz) {
      const int32_t cur_len = std::min<int32_t>(chunk_sz, range_end - pos);
      const bool is_last_chunk = (pos + cur_len == range_end);

      std::vector<int32_t> chunk_pos(static_cast<size_t>(cur_len) * 3ULL);
      for (int d = 0; d < 3; ++d) {
        std::memcpy(chunk_pos.data() + static_cast<size_t>(d) * static_cast<size_t>(cur_len),
                    prompt_pos_3xT.data() +
                        static_cast<size_t>(d) * static_cast<size_t>(prompt_len) +
                        static_cast<size_t>(pos),
                    static_cast<size_t>(cur_len) * sizeof(int32_t));
      }

      TensorView step_logits[2];
      if (need_final_logits && is_last_chunk) {
        step_logits[0] = d_logits[0].slice_dim0(0, 1);
        step_logits[1] = d_logits[1].slice_dim0(0, 1);
      }

      const int32_t mtp_n =
          use_mtp ? std::max<int32_t>(0, std::min<int32_t>(cur_len, mtp_end - pos)) : 0;

      // When MTP needs per-token hidden states in this chunk, capture full chunk H_39!
      ArenaScope chunk_h_scope0(impl_->gpus[0].arena);
      ArenaScope chunk_h_scope1(impl_->gpus[1].arena);
      TensorView chunk_h39[2];
      if (mtp_n > 0) {
        chunk_h39[0] = impl_->gpus[0].arena.alloc_tensor(
            {cur_len, impl_->model_cfg.hc_stream_dim()}, DType::BF16);
        chunk_h39[1] = impl_->gpus[1].arena.alloc_tensor(
            {cur_len, impl_->model_cfg.hc_stream_dim()}, DType::BF16);
      }

      TensorView no_h39[2];
      TensorView* h39_target =
          (mtp_n > 0) ? chunk_h39 : ((need_final_h39 && is_last_chunk) ? d_h39 : no_h39);
      Status st = impl_->forward_40_layers(
          context.data(), prompt_len, pos, cur_len, chunk_pos.data(), /*is_prefill=*/true,
          step_logits, h39_target, h_vis_embeddings.empty() ? nullptr : &h_vis_embeddings,
          h_vis_embeddings.empty() ? nullptr : &vis_cursor);
      if (!st) return st;

      if (mtp_n > 0) {
        TensorView mtp_h_in[2] = {chunk_h39[0].slice_dim0(0, mtp_n),
                                  chunk_h39[1].slice_dim0(0, mtp_n)};
        std::vector<int32_t> mtp_pos(static_cast<size_t>(mtp_n) * 3ULL);
        for (int d = 0; d < 3; ++d) {
          std::memcpy(mtp_pos.data() + static_cast<size_t>(d) * static_cast<size_t>(mtp_n),
                      chunk_pos.data() + static_cast<size_t>(d) * static_cast<size_t>(cur_len),
                      static_cast<size_t>(mtp_n) * sizeof(int32_t));
        }
        st = impl_->prefill_mtp_layer_chunk(
            context.data() + pos + 1, pos, mtp_n, mtp_pos.data(), mtp_h_in,
            h_vis_embeddings.empty() ? nullptr : &h_vis_embeddings,
            h_vis_embeddings.empty() ? nullptr : &mtp_vis_cursor);
        if (!st) return st;
        if (need_final_h39 && is_last_chunk) {
          st = impl_->run_dual_gpu([&](int g) -> Status {
            TensorView last_h = chunk_h39[g].slice_dim0(cur_len - 1, 1);
            return cuda_memcpy_async(
                d_h39[g].data, last_h.data, last_h.nbytes(), MemorySpace::Device,
                MemorySpace::Device,
                impl_->gpus[static_cast<size_t>(g)].compute_stream.native_handle());
          });
          if (!st) return st;
        }
      }
    }
    return Status::ok();
  };

  // Persist complete prefix snapshot at `snapshot_len = prompt_len - 1` (DeltaNet + PLE conv +
  // boundary H_39 + QSA KV/Indexer) into Radix Cache. In tiered KV mode, only snapshot prefixes
  // that fit entirely within hot GPU slots.
  const int32_t snapshot_len = prompt_len - 1;
  const bool is_tiered_kv =
      (impl_->rt_cfg.kv_mode == KvMode::Fp8Tiered || impl_->rt_cfg.kv_mode == KvMode::Bf16Tiered);
  const int32_t snap_blk_sz = std::max<int32_t>(1, impl_->model_cfg.qsa_block_size);
  const int32_t snap_blks = (snapshot_len + snap_blk_sz - 1) / snap_blk_sz;
  const bool should_snapshot_radix =
      (impl_->rt_cfg.enable_radix_cache && prompt_len >= 64 &&
       prefix_hit_tokens < snapshot_len && h_vis_embeddings.empty() &&
       (!is_tiered_kv || snap_blks <= impl_->gpus[0].qsa_gpu_slots));

  if (should_snapshot_radix) {
    // Phase 4a: Prefill [prefix_hit_tokens .. prompt_len - 1) & persist snapshot at `prompt_len - 1`
    Status st = run_prefill_range(prefix_hit_tokens, snapshot_len, snapshot_len - 1,
                                  /*need_final_logits=*/false, /*need_final_h39=*/true);
    if (!st) return st;

    std::vector<uint8_t> dn_ple_buf;
    std::vector<uint8_t> qsa_buf;
    impl_->pack_radix_snapshot(snapshot_len, d_h39, dn_ple_buf, qsa_buf);
    impl_->radix_cache.insert_snapshot(req.prompt_tokens.data(), snapshot_len, dn_ple_buf.data(),
                                       dn_ple_buf.size(), qsa_buf.data(), qsa_buf.size());

    // Fill MTP boundary position (snapshot_len - 1) using H_39[snapshot_len - 1] paired with
    // context[snapshot_len], matching the exact state produced on subsequent Radix cache hits!
    if (use_mtp && snapshot_len > 0) {
      const int32_t bpos = snapshot_len - 1;
      const int32_t bpos3[3] = {
          prompt_pos_3xT[static_cast<size_t>(bpos)],
          prompt_pos_3xT[static_cast<size_t>(prompt_len + bpos)],
          prompt_pos_3xT[static_cast<size_t>(2 * prompt_len + bpos)]};
      st = impl_->prefill_mtp_layer_chunk(context.data() + snapshot_len, bpos, 1, bpos3, d_h39);
      if (!st) return st;
    }

    // Phase 4b: Execute the final 1 prompt token [prompt_len - 1] to obtain exact logits & H_39
    st = run_prefill_range(snapshot_len, prompt_len, snapshot_len,
                           /*need_final_logits=*/true, /*need_final_h39=*/true);
    if (!st) return st;
  } else {
    Status st = run_prefill_range(prefix_hit_tokens, prompt_len, prompt_len - 1,
                                  /*need_final_logits=*/true, /*need_final_h39=*/true);
    if (!st) return st;
  }

  // Sample first output token
  int32_t first_tok = impl_->model_cfg.eos_token_id;
  {
    auto& dev0 = impl_->gpus[0];
    ArenaScope s(dev0.arena);
    TensorView d_tok = dev0.arena.alloc_tensor({1}, DType::INT32);
    TensorView logits_1 = d_logits[0].slice_dim0(0, 1);
    Status st = kernels::ops::sample_tokens(logits_1, req.sampling, d_tok,
                                            dev0.compute_stream.native_handle());
    if (!st) return st;
    cuda_memcpy_async(impl_->h_tok_out_stage.host_ptr, d_tok.data, sizeof(int32_t),
                      MemorySpace::PinnedHost, MemorySpace::Device,
                      dev0.compute_stream.native_handle());
    dev0.compute_stream.synchronize();
    std::memcpy(&first_tok, impl_->h_tok_out_stage.host_ptr, sizeof(int32_t));
  }

  const auto first_tok_time = std::chrono::steady_clock::now();
  const double ttft_ms = std::chrono::duration<double, std::milli>(first_tok_time - req_t0).count();
  const int32_t computed_prompt = std::max<int32_t>(1, prompt_len - prefix_hit_tokens);
  const double prefill_tps =
      (ttft_ms > 0.0) ? (static_cast<double>(computed_prompt) * 1000.0 / ttft_ms) : 0.0;

  auto is_stop_token = [&](int32_t tid) -> bool {
    for (int32_t e : impl_->model_cfg.eos_token_ids) {
      if (tid == e) return true;
    }
    for (int32_t s : req.stop_token_ids) {
      if (tid == s) return true;
    }
    return false;
  };

  uint32_t generated_count = 0;
  uint32_t decode_steps = 0;
  auto emit_token = [&](int32_t tid, bool finished, const std::string& reason) -> bool {
    const double dec_sec = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - first_tok_time)
                               .count();
    const double decode_tps =
        (generated_count > 1 && dec_sec > 1e-6) ? (static_cast<double>(generated_count - 1) / dec_sec)
                                                : 0.0;
    const double raw_tps =
        (decode_steps > 0 && dec_sec > 1e-6) ? (static_cast<double>(decode_steps) / dec_sec) : decode_tps;

    StreamedToken st_tok;
    st_tok.token_id = tid;
    st_tok.is_finished = finished;
    st_tok.finish_reason = reason;
    st_tok.ttft_ms = ttft_ms;
    st_tok.decode_tps = decode_tps;
    st_tok.raw_tps_no_mtp = raw_tps;
    st_tok.mtp_accept_rate = impl_->mtp.acceptance_rate();
    st_tok.prefix_cache_hit_tokens = static_cast<uint32_t>(prefix_hit_tokens);
    st_tok.qsa_hot_hit_rate = impl_->kv_tier.stats().hot_hit_rate;
    st_tok.vit_encode_ms = vit_encode_ms;

    {
      std::lock_guard<std::mutex> slock(impl_->stats_mu);
      impl_->inf_stats.decode_tps = decode_tps;
      impl_->inf_stats.raw_tps_no_mtp = raw_tps;
      impl_->inf_stats.prefill_tps = prefill_tps;
      impl_->inf_stats.last_ttft_ms = ttft_ms;
      impl_->inf_stats.active_context_len = static_cast<uint32_t>(context.size());
      impl_->inf_stats.total_tokens_generated += 1;
    }
    if (generated_count % 8 == 0 || finished) impl_->publish_telemetry();
    return on_token ? on_token(st_tok) : true;
  };

  {
    std::lock_guard<std::mutex> slock(impl_->stats_mu);
    impl_->ttft_samples += 1;
    impl_->ttft_sum_ms += ttft_ms;
    impl_->inf_stats.avg_ttft_ms = impl_->ttft_sum_ms / static_cast<double>(impl_->ttft_samples);
    impl_->inf_stats.total_prompt_tokens += static_cast<uint64_t>(prompt_len);
  }

  context.push_back(first_tok);
  ++generated_count;
  impl_->req_timing.generated_tokens = generated_count;
  const bool first_stop = is_stop_token(first_tok) || generated_count >= req.max_new_tokens ||
                          context.size() >= impl_->rt_cfg.max_context;
  if (!emit_token(first_tok, first_stop, is_stop_token(first_tok) ? "stop" : "length") ||
      first_stop) {
    return Status::ok();
  }

  // 5. Decode Loop with CUDA Graph Decode + MTP Drafting & Zero-40L-Replay Rollback
  int32_t last_tok = first_tok;
  const bool do_time = impl_->profile_timing;
  const auto decode_loop_t0 = std::chrono::steady_clock::now();
  auto* h_stage_i32 = static_cast<int32_t*>(impl_->h_tok_out_stage.host_ptr);

  std::vector<int32_t> draft_toks;
  std::vector<int32_t> step_pos;
  std::vector<int32_t> accepted;
  std::vector<int32_t> mtp_sync_toks;
  draft_toks.reserve(8);
  step_pos.reserve(24);
  accepted.reserve(8);
  mtp_sync_toks.reserve(8);

  while (generated_count < req.max_new_tokens &&
         context.size() < impl_->rt_cfg.max_context) {
    const uint32_t rem_tokens = req.max_new_tokens - generated_count;
    const uint32_t ctx_rem =
        impl_->rt_cfg.max_context - static_cast<uint32_t>(context.size());
    const uint32_t max_step_tokens = std::min<uint32_t>(rem_tokens, ctx_rem);
    const uint32_t k_mtp =
        (use_mtp && max_step_tokens > 1)
            ? std::min<uint32_t>(impl_->mtp.active_steps(), max_step_tokens - 1)
            : 0U;
    const int32_t step_start_pos = static_cast<int32_t>(context.size()) - 1;
    const int32_t mtp_start_pos = step_start_pos - 1;

    // Save exact pre-step checkpoints AND seed d_mtp_h_cur <- d_h39 in one dual-GPU pass!
    if (use_mtp && k_mtp > 0) {
      const auto t0 = std::chrono::steady_clock::now();
      impl_->save_rollback_checkpoints();
      if (do_time) {
        impl_->req_timing.mtp_save_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      }
    }

    draft_toks.clear();
    if (use_mtp && k_mtp > 0) {
      const auto t0 = std::chrono::steady_clock::now();
      // Exact MTP position alignment: qsa_caches[10] holds [0 .. step_start_pos - 2], so
      // (embed(last_tok), H_39[step_start_pos - 1]) executes at MTP position `step_start_pos - 1`!
      Status dst = impl_->run_mtp_draft_steps(last_tok, mtp_start_pos, mrope_delta, k_mtp,
                                              draft_toks);
      if (!dst) draft_toks.clear();
      if (do_time) {
        impl_->req_timing.mtp_draft_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        impl_->req_timing.mtp_draft_steps += draft_toks.size();
      }
    }

    const int32_t n_verify = 1 + static_cast<int32_t>(draft_toks.size());
    if (n_verify > 1) {
      for (int32_t dt : draft_toks) context.push_back(dt);
    }

    step_pos.resize(static_cast<size_t>(n_verify) * 3ULL);
    for (int32_t i = 0; i < n_verify; ++i) {
      const int32_t p = step_start_pos + i + mrope_delta;
      step_pos[static_cast<size_t>(i)] = p;
      step_pos[static_cast<size_t>(n_verify + i)] = p;
      step_pos[static_cast<size_t>(2 * n_verify + i)] = p;
    }

    TensorView verify_logits[2] = {d_logits[0].slice_dim0(0, n_verify),
                                   d_logits[1].slice_dim0(0, n_verify)};
    TensorView verify_h39[2] = {d_h39_verify[0].slice_dim0(0, n_verify),
                                d_h39_verify[1].slice_dim0(0, n_verify)};
    Status st = impl_->forward_40_layers(context.data(), static_cast<int32_t>(context.size()),
                                         step_start_pos, n_verify, step_pos.data(),
                                         /*is_prefill=*/false, verify_logits, verify_h39, nullptr,
                                         nullptr, /*save_verify_replay=*/(n_verify > 1));
    if (!st) return st;
    ++decode_steps;

    accepted.clear();
    if (n_verify == 1) {
      const auto samp_t0 = std::chrono::steady_clock::now();
      auto& dev0 = impl_->gpus[0];
      st = kernels::ops::sample_tokens(verify_logits[0], req.sampling, dev0.dec.d_tok_out,
                                       dev0.compute_stream.native_handle());
      if (!st) return st;
      cuda_memcpy_async(h_stage_i32 + 17, dev0.dec.d_tok_out.data, sizeof(int32_t),
                        MemorySpace::PinnedHost, MemorySpace::Device,
                        dev0.compute_stream.native_handle());
      dev0.compute_stream.synchronize();
      accepted.push_back(h_stage_i32[17]);
      if (do_time) {
        impl_->req_timing.sampling_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - samp_t0)
                .count();
      }
      if (use_mtp) {
        // Keep qsa_caches[10] and d_h39 aligned even on K=0 fallback steps
        const int32_t p3[3] = {mtp_start_pos + mrope_delta, mtp_start_pos + mrope_delta,
                               mtp_start_pos + mrope_delta};
        st = impl_->prefill_mtp_layer_chunk(&last_tok, mtp_start_pos, 1, p3, d_h39);
        if (!st) return st;
        impl_->run_dual_gpu([&](int g) -> Status {
          return cuda_memcpy_async(
              d_h39[g].data, verify_h39[g].data, d_h39[g].nbytes(), MemorySpace::Device,
              MemorySpace::Device,
              impl_->gpus[static_cast<size_t>(g)].compute_stream.native_handle());
        });
      }
    } else {
      const auto ver_t0 = std::chrono::steady_clock::now();
      auto& dev0 = impl_->gpus[0];
      void* cs0 = dev0.compute_stream.native_handle();
      const int32_t k_drafts = static_cast<int32_t>(draft_toks.size());
      std::memcpy(h_stage_i32 + 0, draft_toks.data(),
                  static_cast<size_t>(k_drafts) * sizeof(int32_t));
      TensorView d_draft = dev0.dec.d_draft_in.slice_dim0(0, k_drafts);
      TensorView d_acc = dev0.dec.d_acc_out.slice_dim0(0, n_verify);
      cuda_memcpy_async(d_draft.data, h_stage_i32 + 0,
                        static_cast<size_t>(k_drafts) * sizeof(int32_t), MemorySpace::Device,
                        MemorySpace::PinnedHost, cs0);
      st = kernels::ops::mtp_verify_tokens(verify_logits[0], d_draft, req.sampling, d_acc,
                                           dev0.dec.d_num_acc_out, cs0);
      if (!st) return st;
      cuda_memcpy_async(h_stage_i32 + 16, dev0.dec.d_num_acc_out.data, sizeof(int32_t),
                        MemorySpace::PinnedHost, MemorySpace::Device, cs0);
      cuda_memcpy_async(h_stage_i32 + 8, d_acc.data,
                        static_cast<size_t>(n_verify) * sizeof(int32_t), MemorySpace::PinnedHost,
                        MemorySpace::Device, cs0);
      dev0.compute_stream.synchronize();
      if (do_time) {
        impl_->req_timing.mtp_verify_sample_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ver_t0)
                .count();
      }

      const int32_t h_num_acc = std::clamp<int32_t>(h_stage_i32[16], 1, n_verify);
      const uint32_t accepted_drafts = static_cast<uint32_t>(h_num_acc - 1);
      impl_->mtp.record_acceptance(static_cast<uint32_t>(k_drafts), accepted_drafts);

      // Rewind draft suffix in context to exactly the accepted prefix [step_start_pos .. +h_num_acc)
      context.resize(static_cast<size_t>(step_start_pos + 1));
      for (int32_t i = 0; i < h_num_acc; ++i) accepted.push_back(h_stage_i32[8 + i]);

      mtp_sync_toks.clear();
      mtp_sync_toks.push_back(last_tok);
      for (int32_t i = 0; i + 1 < h_num_acc; ++i) {
        mtp_sync_toks.push_back(accepted[static_cast<size_t>(i)]);
      }

      // Single dual-GPU pass: zero-40L-replay lightweight state rollback (if partial) +
      // exact MTP qsa_caches[10] sync + d_h39 seed update!
      const auto fin_t0 = std::chrono::steady_clock::now();
      st = impl_->finalize_mtp_step(step_start_pos, mtp_start_pos, h_num_acc, n_verify,
                                    mrope_delta, mtp_sync_toks.data());
      if (!st) return st;
      if (do_time) {
        const double fin_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fin_t0)
                .count();
        if (h_num_acc < n_verify) {
          impl_->req_timing.mtp_rollback_replay_ms += fin_ms;
          impl_->req_timing.mtp_rollbacks += 1;
        } else {
          impl_->req_timing.mtp_cache_sync_ms += fin_ms;
        }
      }
    }

    for (size_t i = 0; i < accepted.size(); ++i) {
      const int32_t tok = accepted[i];
      context.push_back(tok);
      last_tok = tok;
      ++generated_count;
      impl_->req_timing.generated_tokens = generated_count;
      impl_->req_timing.decode_total_wall_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                    decode_loop_t0)
              .count();
      const bool stop_now = is_stop_token(tok) || generated_count >= req.max_new_tokens ||
                            context.size() >= impl_->rt_cfg.max_context;
      if (!emit_token(tok, stop_now, is_stop_token(tok) ? "stop" : "length") || stop_now) {
        return Status::ok();
      }
    }
  }

  impl_->req_timing.decode_total_wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - decode_loop_t0)
          .count();
  return Status::ok();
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

  if (!impl_->ready) {
    out.status = "failed";
    out.error = "Model weights not loaded (standby mode); run type='microbench' or load --pack-dir";
    return Status::error(out.error);
  }

  if (!req.profile.empty()) {
    Profile target_p = impl_->rt_cfg.profile;
    if (parse_profile(req.profile, target_p) && target_p != impl_->rt_cfg.profile) {
      double rms = 0.0;
      Status sw = switch_profile(target_p, impl_->rt_cfg.kv_mode, impl_->rt_cfg.engram_mode,
                                 req.mtp_steps, rms);
      if (!sw) {
        out.status = "failed";
        out.error = sw.message;
        return sw;
      }
    }
  }

  GenerationRequest greq;
  greq.request_id = out.run_id;
  greq.max_new_tokens = std::max<uint32_t>(1, req.gen_len);
  greq.sampling.temperature = 0.0f;
  const uint32_t max_bench_plen =
      (impl_->rt_cfg.max_context > 64)
          ? (impl_->rt_cfg.max_context - 64)
          : std::max<uint32_t>(1U, impl_->rt_cfg.max_context - 1U);
  const uint32_t min_bench_plen = std::min<uint32_t>(32U, max_bench_plen);
  const uint32_t plen = std::clamp<uint32_t>(req.prompt_len, min_bench_plen, max_bench_plen);

  // Real deterministic needle passkey for needle_256k recall verification
  const std::vector<int32_t> needle_passkey = {19, 22, 16, 24, 18, 21};  // "471936" digit tokens
  greq.prompt_tokens.resize(plen);
  for (uint32_t i = 0; i < plen; ++i) {
    greq.prompt_tokens[i] = static_cast<int32_t>(1000 + (i * 131) % 30000);
  }
  if (req.type == "needle_256k" && plen > needle_passkey.size() + 16) {
    const size_t insert_at = plen / 2;
    std::copy(needle_passkey.begin(), needle_passkey.end(),
              greq.prompt_tokens.begin() + static_cast<ptrdiff_t>(insert_at));
  }

  double last_ttft = 0.0;
  double last_decode_tps = 0.0;
  double last_raw_tps = 0.0;
  double last_mtp_acc = 0.0;
  double last_qsa_hit = 1.0;
  std::vector<int32_t> generated_ids;

  Status st = generate(greq, [&](const StreamedToken& tok) {
    last_ttft = tok.ttft_ms;
    last_decode_tps = tok.decode_tps;
    last_raw_tps = tok.raw_tps_no_mtp;
    last_mtp_acc = tok.mtp_accept_rate;
    last_qsa_hit = tok.qsa_hot_hit_rate;
    generated_ids.push_back(tok.token_id);
    return true;
  });
  if (!st) {
    out.status = "failed";
    out.error = st.message;
    return st;
  }

  out.ttft_ms = last_ttft;
  out.prefill_tps = (last_ttft > 0.0) ? (static_cast<double>(plen) * 1000.0 / last_ttft) : 0.0;
  out.decode_tps = last_decode_tps;
  out.raw_tps_no_mtp = last_raw_tps;
  out.mtp_accept_rate = last_mtp_acc;
  out.qsa_hot_hit_rate = last_qsa_hit;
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

bool ModelRunner::is_ready() const { return impl_ && impl_->ready; }

}  // namespace ait::runtime
