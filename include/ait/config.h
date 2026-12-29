#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <vector>

namespace ait {

enum class Profile : uint8_t {
  Speed = 0,     // Attention/Shared/HC/lm_head W4A16-g64, FP4-QAT VRAM KV, RAM-FP8 Engram
  Fidelity = 1,  // Attention/Shared/HC/lm_head W8A16, FP8-Tiered KV, RAM-FP8 or NVMe-BF16 Engram
};

enum class EngramMode : uint8_t {
  RamFp8 = 0,    // 19.09 GiB FP8-E4M3 table pinned in 64 GB RAM
  NvmeBf16 = 1,  // 38.19 GiB lossless BF16 on Gen4 NVMe (io_uring O_DIRECT) + 14 GiB RAM LRU
  Disabled = 2,  // Bypass Layer-1 PLE/Engram lookup (debugging / ablation only)
};

enum class KvMode : uint8_t {
  Fp4Vram = 0,       // Full 256K QAT FP4-E2M1 resident in VRAM (~880 MiB/GPU)
  Fp8Tiered = 1,     // 512 MiB/GPU Hot KV pool + full 256K FP8 cold archive in Pinned RAM
  Fp8Vram = 2,       // Full 256K FP8-E4M3 resident in VRAM (~1496 MiB/GPU)
  Bf16Tiered = 3,    // 512 MiB/GPU Hot KV pool + full 256K lossless BF16 archive in Pinned RAM
  Fwht4Vram = 4,     // Full 256K FWHT-256 Rotated 4-bit Lloyd-Max KV in VRAM (~715 MiB/GPU)
  FwhtK4V3Vram = 5,  // Full 256K FWHT-256 Rotated K=4-bit / V=3-bit Lloyd-Max KV in VRAM (~627 MiB/GPU)
};

enum class LayerType : uint8_t {
  GatedDeltaNet = 0,
  QsaSparseAttention = 1,
  FullAttention = 2,
};

const char* profile_name(Profile p);
const char* engram_mode_name(EngramMode m);
const char* kv_mode_name(KvMode m);
const char* layer_type_name(LayerType t);

bool parse_profile(const std::string& s, Profile& out);
bool parse_engram_mode(const std::string& s, EngramMode& out);
bool parse_kv_mode(const std::string& s, KvMode& out);

struct VisionConfig {
  std::string model_type = "qwen4_moe_vision";
  int32_t depth = 27;
  int32_t hidden_size = 1152;
  int32_t intermediate_size = 4304;
  int32_t num_heads = 16;
  int32_t patch_size = 16;
  int32_t temporal_patch_size = 2;
  int32_t spatial_merge_size = 2;
  int32_t in_channels = 3;
  int32_t num_position_embeddings = 2304;
  int32_t out_hidden_size = 2048;
  int64_t image_min_pixels = 65536;
  int64_t image_max_pixels = 16777216;
  int64_t video_min_pixels = 4096;
  int64_t video_max_pixels = 25165824;
  std::array<float, 3> norm_mean = {0.5f, 0.5f, 0.5f};
  std::array<float, 3> norm_std = {0.5f, 0.5f, 0.5f};
  float default_video_fps = 2.0f;
  float rms_norm_eps = 1e-6f;
  bool enabled = true;
};

struct ModelConfig {
  std::string hf_repo_id = "Qwen/Qwen4-35B-A3B";
  std::string hf_revision = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
  std::string model_type = "qwen4_moe";
  bool reconciled_with_hf = true;

  // Core LLM dimensions (reconciled with official Qwen/Qwen4-35B-A3B config.json)
  int32_t num_hidden_layers = 40;
  int32_t full_attention_interval = 4;  // Layers 3,7,11,15,19,23,27,31,35,39 are QSA
  int32_t hidden_size = 2048;
  int32_t vocab_size = 248320;
  int32_t max_position_embeddings = 1048576;
  float rms_norm_eps = 1e-6f;
  double rope_theta = 10000000.0;
  float partial_rotary_factor = 0.25f;  // 64 of 256 head_dim rotated
  bool mrope_interleaved = true;
  std::array<int32_t, 3> mrope_section = {11, 11, 10};  // 11+11+10 = 32 pairs = 64 dims
  bool tie_word_embeddings = false;

  // Verified Qwen4 special token IDs
  int32_t bos_token_id = 248044;
  int32_t eos_token_id = 248044;
  std::vector<int32_t> eos_token_ids = {248046, 248044};
  int32_t pad_token_id = 248044;
  int32_t vision_start_token_id = 248053;
  int32_t vision_end_token_id = 248054;
  int32_t image_token_id = 248056;
  int32_t video_token_id = 248057;

  // 4-stream Hyper-Connections (replaces standard pre/post RMSNorms & final norm!)
  int32_t hc_count = 4;        // Stream width = hc_count * hidden_size = 8192
  int32_t hc_lowrank = 256;    // Low-rank mixing bottleneck [256, 8192] & [8192, 256]

  // Hybrid layer schedule (30 Gated DeltaNet + 10 QSA Sparse Attention)
  std::vector<LayerType> layer_types;

  // QSA Sparse Full Attention (10 layers: 3, 7, 11, ..., 39)
  int32_t qsa_num_attention_heads = 16;
  int32_t qsa_num_key_value_heads = 2;
  int32_t qsa_head_dim = 256;
  bool qsa_fused_output_gate = true;  // Per-head interleaved [16, 512] -> [Q_256, gate_256]; TP=2 [0:4096]/[4096:8192] is head-aligned
  int32_t qsa_indexer_budget = 2048;  // 2048 tokens = 512 compressed blocks
  int32_t qsa_block_size = 4;         // indexer_compress_ratio = 4 -> 65,536 blocks @ 256K
  int32_t qsa_top_k_blocks = 512;     // Top-512 causal complete blocks (+ incomplete tail 0..3 tokens; NO unconditional local window!)
  int32_t qsa_indexer_n_heads = 4;
  int32_t qsa_indexer_kv_heads = 1;   // index_qk_proj[640,2048] = 4*128 Q + 1*128 K
  int32_t qsa_indexer_head_dim = 128;
  bool qsa_qk_norm = true;

  // Gated DeltaNet Linear Attention (30 layers: 0,1,2, 4,5,6, ..., 36,37,38)
  int32_t deltanet_num_k_heads = 16;
  int32_t deltanet_num_v_heads = 32;
  int32_t deltanet_key_head_dim = 128;
  int32_t deltanet_value_head_dim = 128;
  int32_t deltanet_conv_kernel_size = 4;
  int32_t deltanet_chunk_size = 64;

  // Routed + Shared MoE (40 layers; checkpoint uses fused 3D gate_up_proj[256,1024,2048] & down_proj[256,2048,512])
  int32_t num_experts = 256;
  int32_t num_experts_per_tok = 8;
  int32_t moe_intermediate_size = 512;
  int32_t shared_expert_intermediate_size = 512;
  bool norm_topk_prob = true;
  bool shared_expert_has_gate = true;

  // PLE / Engram table (0-indexed checkpoint key: model.language_model.layers.1.ple.*)
  bool engram_enabled = true;
  int32_t engram_layer_idx = 1;  // 0-indexed layer 1 (config.json ple_layer_ids=[2] is 1-indexed)
  uint64_t engram_num_rows = 160003584ULL;  // 128 shards x 1,250,028 rows
  int32_t engram_shard_rows = 1250028;
  int32_t engram_split_parts = 128;
  int32_t engram_head_dim = 128;
  int32_t engram_embed_dim = 2048;  // 16 heads x 128 dim
  int32_t engram_num_heads = 16;    // (ngram_size - 1) * heads_per_ngram = 2 * 8 = 16
  int32_t engram_ngram_size = 3;    // 2-gram + 3-gram
  int32_t engram_heads_per_ngram = 8;
  int32_t engram_conv_kernel_size = 4;
  int32_t engram_conv_dilation = 3;  // Dilated causal conv1d (kernel=4, dilation=3 -> state_len=9)
  int32_t engram_conv_state_len() const {
    return (engram_conv_kernel_size - 1) * engram_conv_dilation;  // 9
  }
  std::array<int64_t, 3> engram_layer_multipliers = {
      23703573157769LL, 20109073645365LL, 8052911324071LL};
  std::array<int64_t, 16> engram_heads_offsets = {
      0,         10000019,  20000098,  30000201,  40000322,  50000461,
      60000602,  70000771,  80000960,  90001183,  100001412, 110001659,
      120001912, 130002173, 140002444, 150002747};
  std::array<int64_t, 16> engram_heads_vocab_sizes = {
      10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
      10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};

  // Native Multi-Token Prediction (MTP): 1 full QSA+MoE+HC layer (0.8586B total)
  int32_t num_nextn_predict_layers = 1;
  bool mtp_has_moe = true;
  bool mtp_use_dedicated_embeddings = false;
  bool mtp_index_share = true;

  // Native Multimodal Vision Tower (27L BF16, 0.832 GiB)
  VisionConfig vision;

  int32_t hc_stream_dim() const { return hc_count * hidden_size; }  // 8192
  void ensure_default_layer_types();
  bool is_qsa_layer(int32_t layer_idx) const;
  bool is_deltanet_layer(int32_t layer_idx) const;
  int32_t qsa_sub_index(int32_t layer_idx) const;
  int32_t deltanet_sub_index(int32_t layer_idx) const;
  int32_t num_qsa_layers() const;
  int32_t num_deltanet_layers() const;
};

struct RuntimeConfig {
  std::string pack_dir;
  std::string tokenizer_path;

  Profile profile = Profile::Speed;
  uint32_t max_context = 262144;
  EngramMode engram_mode = EngramMode::RamFp8;
  KvMode kv_mode = KvMode::Fp4Vram;
  bool kv_mode_explicit = false;
  bool engram_mode_explicit = false;

  static constexpr uint32_t kMaxSupportedBatchSize = 16;

  uint32_t mtp_steps = 3;
  uint32_t draft_vocab_size = 131072;  // FR-Spec MTP draft shortlist size (default 128K; 0 = full vocab, else multiple of 128)
  bool draft_vocab_size_explicit = false;
  bool enable_suffix_spec = true;       // Zero-VRAM CPU SuffixDecoding hybrid drafter (ArcticInference style)
  bool enable_suffix_spec_explicit = false;
  bool enable_suffix_burst = true;      // High-order Tensor-Core Suffix Burst Verify (K=31/63, M=32/64)
  bool enable_suffix_burst_explicit = false;
  uint32_t suffix_max_draft = 63;       // Max CPU suffix draft tokens (clamped 1..63; M <= 16 graph, M <= 64 TC burst)
  bool suffix_max_draft_explicit = false;
  uint32_t prefill_chunk_size = 2048;
  uint32_t max_batch_size = 16;  // Concurrent continuous-batching slots (clamped 1..16)

  // Tier 0 (VRAM per GPU — verified usable cap on RTX 3060 is 11.65 GiB, target < 11.1 GiB!)
  // Peak 252 MiB with 2048-token prefill and 16 slots. Keep headroom for
  // transients while leaving space for CUDA graphs over profile switches.
  uint64_t gpu_arena_bytes_per_gpu = 320ULL * 1024 * 1024;
  uint64_t hot_kv_bytes_per_gpu = 512ULL * 1024 * 1024;
  bool hot_kv_explicit = false;
  std::array<int32_t, 2> gpu_ids = {0, 1};

  // Tier 1 (64 GB Pinned DDR4 RAM) budgets
  uint64_t engram_ram_cache_bytes = 14ULL * 1024 * 1024 * 1024;
  uint64_t radix_ram_bytes = 16ULL * 1024 * 1024 * 1024;
  // Optional whole-host RAM ceiling (0 = disabled; 50..95 = dynamically grow L1 Radix RAM
  // cache up to MemTotal * pct/100 while enforcing MemAvailable >= MemTotal * (100 - pct)/100).
  uint32_t radix_ram_target_pct = 0;

  // Tier 2 (1 TB Gen4 NVMe) settings
  std::string radix_nvme_dir = "/data/radix_cache";
  uint64_t radix_nvme_max_bytes = 256ULL * 1024 * 1024 * 1024;
  uint32_t io_uring_queue_depth = 256;

  // Execution optimizations
  bool enable_cuda_graph = true;
  bool enable_fp16_prefill_acc = true;  // Uses sm_86 102 TFLOPS FP16-acc on safe projections
  bool enable_int8_prefill = true;      // Uses sm_86 102 TOPS/GPU INT8 TC (W8A8+W4A8) + Fused AR+HC Prefill
  bool enable_int8_prefill_explicit = false;
  bool enable_p2p = false;              // Consumer RTX 3060 has P2P=0; use UVA Pinned-WC (3.09 us!)
  bool enable_radix_cache = true;
  bool enable_vision = true;

  // HTTP / WebUI Server
  std::string host = "0.0.0.0";
  uint16_t port = 8080;
  std::string webui_dist_dir = "web/dist";
  uint32_t telemetry_interval_ms = 250;
  bool verbose = false;
};

struct VramBudgetEstimate {
  static constexpr double kUsableVramCapGiB = 11.65;
  static constexpr double kTargetSafeCapGiB = 11.10;
  static constexpr double kCudaContextOverheadGiB = 0.30;

  double moe_gib = 0.0;
  double dense_gib = 0.0;  // TP=2 DeltaNet/QSA/Shared + Replicated HC-4/PLE/Indexer/Router
  double lm_head_gib = 0.0;
  double mtp_gib = 0.0;
  double deltanet_state_gib = 0.0;
  double qsa_indexer_gib = 0.0;
  double kv_vram_gib = 0.0;
  double arena_and_ctx_gib = 0.0;
  double total_per_gpu_gib = 0.0;
  double headroom_usable_gib = 0.0;  // 11.65 - total_per_gpu_gib
  bool exceeds_usable_vram = false;
};

struct Int8PrefillPolicy {
  bool enabled = true;      // Master switch (--[no-]int8-prefill / AIT_INT8_PREFILL)
  bool dense_w8 = true;     // W8A8-g128 dense + HC-4 (AIT_INT8_DENSE)
  bool dense_w4 = false;    // Default off: W4A16-g64 beats W4A8-g64 on speed dense/HC (override: AIT_INT8_W4_DENSE=1)     // W4A8-g64 dense + HC-4 for speed profile (AIT_INT8_W4_DENSE)
  bool moe_w4 = true;       // W4A8-g128 grouped MoE for both profiles (AIT_INT8_MOE)
  bool index_qk = true;     // INT8 TC on QSA index_qk_proj (AIT_INT8_INDEX_QK)
  bool fused_ar_hc = true;  // P3-C Fused AllReduce + HC-4 Norm-Quant (AIT_FUSED_AR_HC)
};

Int8PrefillPolicy resolve_int8_prefill_policy(const RuntimeConfig& cfg);
Int8PrefillPolicy get_int8_prefill_policy();
void set_int8_prefill_policy(const Int8PrefillPolicy& policy);

// Atomic runtime mode for DeltaNet FP16-TC chunkwise-64 prefill scan:
//   0 = BF16 baseline, 1 = FP16-TC fast scan (default), 2 = FP16->FP32 MMA scan.
// First read honors AIT_DN_FAST_SCAN; negative value resets to env resolution.
int get_deltanet_fast_scan_mode();
void set_deltanet_fast_scan_mode(int mode);

void apply_profile_defaults(RuntimeConfig& cfg);

bool parse_cli_args(int argc, char** argv, RuntimeConfig& out, std::string& error_msg);

bool load_model_config_from_hf_json(const std::string& config_json_path,
                                    ModelConfig& out,
                                    std::string& error_msg);

VramBudgetEstimate estimate_vram_budget(const ModelConfig& model, const RuntimeConfig& rt);

inline std::mutex& stderr_log_mutex() {
  static std::mutex mu;
  return mu;
}

inline void log_stderr_atomic(const std::string& text) {
  if (text.empty()) return;
  std::lock_guard<std::mutex> lock(stderr_log_mutex());
  (void)std::fwrite(text.data(), 1, text.size(), stderr);
  std::fflush(stderr);
}

inline void log_diag_line(const char* tag, const std::string& msg) {
  const auto now = std::chrono::system_clock::now();
  const auto ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
  const std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm tm_buf{};
  localtime_r(&tt, &tm_buf);
  char ts[32];
  std::snprintf(ts, sizeof(ts), "%02d:%02d:%02d.%03d",
                tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec, static_cast<int>(ms.count()));
  std::string line;
  line.reserve(32 + std::strlen(tag) + msg.size());
  line.push_back('[');
  line.append(ts);
  line.append("] [");
  line.append(tag);
  line.append("] ");
  line.append(msg);
  line.push_back('\n');
  log_stderr_atomic(line);
}

}  // namespace ait
