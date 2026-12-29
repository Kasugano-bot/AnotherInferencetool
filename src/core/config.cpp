#include "ait/config.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <sstream>

#include "ait/json.h"

namespace ait {

const char* profile_name(Profile p) {
  switch (p) {
    case Profile::Speed: return "speed";
    case Profile::Fidelity: return "fidelity";
  }
  return "speed";
}

const char* engram_mode_name(EngramMode m) {
  switch (m) {
    case EngramMode::RamFp8: return "ram-fp8";
    case EngramMode::NvmeBf16: return "nvme-bf16";
    case EngramMode::Disabled: return "disabled";
  }
  return "ram-fp8";
}

const char* kv_mode_name(KvMode m) {
  switch (m) {
    case KvMode::Fp4Vram: return "fp4-vram";
    case KvMode::Fp8Tiered: return "fp8-tiered";
    case KvMode::Fp8Vram: return "fp8-vram";
    case KvMode::Bf16Tiered: return "bf16-tiered";
    case KvMode::Fwht4Vram: return "fwht4-vram";
    case KvMode::FwhtK4V3Vram: return "fwht-k4v3-vram";
  }
  return "fp4-vram";
}

const char* layer_type_name(LayerType t) {
  switch (t) {
    case LayerType::GatedDeltaNet: return "linear_attention";
    case LayerType::QsaSparseAttention: return "qsa_sparse_attention";
    case LayerType::FullAttention: return "full_attention";
  }
  return "unknown";
}

bool parse_profile(const std::string& s, Profile& out) {
  if (s == "speed" || s == "max-speed" || s == "fast") {
    out = Profile::Speed;
    return true;
  }
  if (s == "fidelity" || s == "high-fidelity" || s == "hq") {
    out = Profile::Fidelity;
    return true;
  }
  return false;
}

bool parse_engram_mode(const std::string& s, EngramMode& out) {
  if (s == "ram-fp8" || s == "ram_fp8") {
    out = EngramMode::RamFp8;
    return true;
  }
  if (s == "nvme-bf16" || s == "nvme_bf16") {
    out = EngramMode::NvmeBf16;
    return true;
  }
  if (s == "disabled" || s == "off") {
    out = EngramMode::Disabled;
    return true;
  }
  return false;
}

bool parse_kv_mode(const std::string& s, KvMode& out) {
  if (s == "fp4-vram" || s == "fp4_vram") {
    out = KvMode::Fp4Vram;
    return true;
  }
  if (s == "fp8-tiered" || s == "fp8_tiered") {
    out = KvMode::Fp8Tiered;
    return true;
  }
  if (s == "fp8-vram" || s == "fp8_vram") {
    out = KvMode::Fp8Vram;
    return true;
  }
  if (s == "bf16-tiered" || s == "bf16_tiered") {
    out = KvMode::Bf16Tiered;
    return true;
  }
  if (s == "fwht4-vram" || s == "fwht4_vram") {
    out = KvMode::Fwht4Vram;
    return true;
  }
  if (s == "fwht-k4v3-vram" || s == "fwht_k4v3_vram" || s == "fwht43-vram") {
    out = KvMode::FwhtK4V3Vram;
    return true;
  }
  return false;
}

void ModelConfig::ensure_default_layer_types() {
  if (static_cast<int32_t>(layer_types.size()) == num_hidden_layers) return;
  layer_types.clear();
  layer_types.reserve(static_cast<size_t>(num_hidden_layers));
  const int32_t interval = full_attention_interval > 0 ? full_attention_interval : 4;
  // Verified Qwen4-35B-A3B cadence: full_attention_interval = 4 ->
  // QSA layers at indices [3, 7, 11, 15, 19, 23, 27, 31, 35, 39], DeltaNet on all others.
  for (int32_t i = 0; i < num_hidden_layers; ++i) {
    if ((i + 1) % interval == 0) {
      layer_types.push_back(LayerType::QsaSparseAttention);
    } else {
      layer_types.push_back(LayerType::GatedDeltaNet);
    }
  }
}

bool ModelConfig::is_qsa_layer(int32_t layer_idx) const {
  if (layer_idx < 0 || layer_idx >= static_cast<int32_t>(layer_types.size())) return false;
  return layer_types[static_cast<size_t>(layer_idx)] == LayerType::QsaSparseAttention ||
         layer_types[static_cast<size_t>(layer_idx)] == LayerType::FullAttention;
}

bool ModelConfig::is_deltanet_layer(int32_t layer_idx) const {
  if (layer_idx < 0 || layer_idx >= static_cast<int32_t>(layer_types.size())) return false;
  return layer_types[static_cast<size_t>(layer_idx)] == LayerType::GatedDeltaNet;
}

int32_t ModelConfig::qsa_sub_index(int32_t layer_idx) const {
  if (!is_qsa_layer(layer_idx)) return -1;
  int32_t idx = 0;
  for (int32_t i = 0; i < layer_idx; ++i) {
    if (is_qsa_layer(i)) ++idx;
  }
  return idx;
}

int32_t ModelConfig::deltanet_sub_index(int32_t layer_idx) const {
  if (!is_deltanet_layer(layer_idx)) return -1;
  int32_t idx = 0;
  for (int32_t i = 0; i < layer_idx; ++i) {
    if (is_deltanet_layer(i)) ++idx;
  }
  return idx;
}

int32_t ModelConfig::num_qsa_layers() const {
  int32_t n = 0;
  for (int32_t i = 0; i < static_cast<int32_t>(layer_types.size()); ++i) {
    if (is_qsa_layer(i)) ++n;
  }
  return n;
}

int32_t ModelConfig::num_deltanet_layers() const {
  int32_t n = 0;
  for (int32_t i = 0; i < static_cast<int32_t>(layer_types.size()); ++i) {
    if (is_deltanet_layer(i)) ++n;
  }
  return n;
}

void apply_profile_defaults(RuntimeConfig& cfg) {
  cfg.max_batch_size =
      std::clamp<uint32_t>(cfg.max_batch_size, 1u, RuntimeConfig::kMaxSupportedBatchSize);
  if (!cfg.kv_mode_explicit) {
    cfg.kv_mode = (cfg.profile == Profile::Speed) ? KvMode::Fp4Vram : KvMode::Fp8Tiered;
  }
  if (!cfg.engram_mode_explicit) {
    cfg.engram_mode = EngramMode::RamFp8;
  }
  if (!cfg.hot_kv_explicit) {
    // The 12 GiB cards can keep 512 MiB of tiered KV alongside the
    // fixed decode arena and the optional resident prompt images.
    cfg.hot_kv_bytes_per_gpu = 512ULL << 20;
  }
}

namespace {

bool parse_u32(const std::string& s, uint32_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  unsigned long v = std::strtoul(s.c_str(), &end, 10);
  if (end != s.c_str() + s.size()) return false;
  out = static_cast<uint32_t>(v);
  return true;
}

bool parse_u64(const std::string& s, uint64_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (end != s.c_str() + s.size()) return false;
  out = static_cast<uint64_t>(v);
  return true;
}

}  // namespace

bool parse_cli_args(int argc, char** argv, RuntimeConfig& out, std::string& error_msg) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto need_val = [&](std::string& val) -> bool {
      if (i + 1 >= argc) {
        error_msg = "Missing value for CLI flag: " + arg;
        return false;
      }
      val = argv[++i];
      return true;
    };

    if (arg == "--model" || arg == "--pack-dir" || arg == "-m") {
      if (!need_val(out.pack_dir)) return false;
    } else if (arg == "--tokenizer") {
      if (!need_val(out.tokenizer_path)) return false;
    } else if (arg == "--profile") {
      std::string v;
      if (!need_val(v)) return false;
      if (!parse_profile(v, out.profile)) {
        error_msg = "Invalid --profile value (expected speed|fidelity): " + v;
        return false;
      }
    } else if (arg == "--max-context") {
      std::string v;
      if (!need_val(v) || !parse_u32(v, out.max_context)) {
        error_msg = "Invalid --max-context value: " + v;
        return false;
      }
    } else if (arg == "--engram-mode") {
      std::string v;
      if (!need_val(v)) return false;
      if (!parse_engram_mode(v, out.engram_mode)) {
        error_msg = "Invalid --engram-mode (expected ram-fp8|nvme-bf16|disabled): " + v;
        return false;
      }
      out.engram_mode_explicit = true;
    } else if (arg == "--kv-mode") {
      std::string v;
      if (!need_val(v)) return false;
      if (!parse_kv_mode(v, out.kv_mode)) {
        error_msg =
            "Invalid --kv-mode (expected fp4-vram|fp8-tiered|fp8-vram|bf16-tiered|fwht4-vram|fwht-k4v3-vram): " +
            v;
        return false;
      }
      out.kv_mode_explicit = true;
    } else if (arg == "--mtp-steps") {
      std::string v;
      if (!need_val(v) || !parse_u32(v, out.mtp_steps) || out.mtp_steps > 4) {
        error_msg = "Invalid --mtp-steps (expected 0..4): " + v;
        return false;
      }
    } else if (arg == "--draft-vocab-size") {
      std::string v;
      if (!need_val(v) || !parse_u32(v, out.draft_vocab_size)) {
        error_msg = "Invalid --draft-vocab-size: " + v;
        return false;
      }
      out.draft_vocab_size_explicit = true;
    } else if (arg == "--suffix-spec") {
      out.enable_suffix_spec = true;
      out.enable_suffix_spec_explicit = true;
    } else if (arg == "--no-suffix-spec") {
      out.enable_suffix_spec = false;
      out.enable_suffix_spec_explicit = true;
    } else if (arg == "--suffix-burst") {
      out.enable_suffix_burst = true;
      out.enable_suffix_burst_explicit = true;
    } else if (arg == "--no-suffix-burst") {
      out.enable_suffix_burst = false;
      out.enable_suffix_burst_explicit = true;
    } else if (arg == "--suffix-max-draft") {
      std::string v;
      uint32_t n = 0;
      if (!need_val(v) || !parse_u32(v, n) || n < 1 || n > 63) {
        error_msg = "Invalid --suffix-max-draft (expected 1..63): " + v;
        return false;
      }
      out.suffix_max_draft = n;
      out.suffix_max_draft_explicit = true;
    } else if (arg == "--prefill-chunk") {
      std::string v;
      if (!need_val(v) || !parse_u32(v, out.prefill_chunk_size)) {
        error_msg = "Invalid --prefill-chunk: " + v;
        return false;
      }
    } else if (arg == "--max-batch-size") {
      std::string v;
      uint32_t b = 0;
      if (!need_val(v) || !parse_u32(v, b)) {
        error_msg = "Invalid --max-batch-size (expected 1..16): " + v;
        return false;
      }
      out.max_batch_size = std::clamp<uint32_t>(b, 1u, RuntimeConfig::kMaxSupportedBatchSize);
    } else if (arg == "--host") {
      if (!need_val(out.host)) return false;
    } else if (arg == "--port" || arg == "-p") {
      std::string v;
      uint32_t p = 0;
      if (!need_val(v) || !parse_u32(v, p) || p > 65535) {
        error_msg = "Invalid --port: " + v;
        return false;
      }
      out.port = static_cast<uint16_t>(p);
    } else if (arg == "--webui-dist") {
      if (!need_val(out.webui_dist_dir)) return false;
    } else if (arg == "--radix-nvme-dir" || arg == "--radix-cache-dir") {
      if (!need_val(out.radix_nvme_dir)) return false;
    } else if (arg == "--radix-ram-gb") {
      std::string v;
      uint64_t gb = 0;
      if (!need_val(v) || !parse_u64(v, gb) || gb == 0 || gb > 4096) {
        error_msg = "Invalid --radix-ram-gb (expected 1..4096): " + v;
        return false;
      }
      out.radix_ram_bytes = gb * 1024ULL * 1024ULL * 1024ULL;
      out.radix_ram_target_pct = 0;
    } else if (arg == "--radix-ram-target-pct") {
      std::string v;
      uint32_t pct = 0;
      if (!need_val(v) || !parse_u32(v, pct) || pct < 50 || pct > 95) {
        error_msg = "Invalid --radix-ram-target-pct (expected 50..95): " + v;
        return false;
      }
      out.radix_ram_target_pct = pct;
    } else if (arg == "--radix-nvme-gb") {
      std::string v;
      uint64_t gb = 0;
      if (!need_val(v) || !parse_u64(v, gb) || gb > 65536) {
        error_msg = "Invalid --radix-nvme-gb (expected 0..65536): " + v;
        return false;
      }
      out.radix_nvme_max_bytes = gb * 1024ULL * 1024ULL * 1024ULL;
    } else if (arg == "--telemetry-interval-ms") {
      std::string v;
      if (!need_val(v) || !parse_u32(v, out.telemetry_interval_ms)) {
        error_msg = "Invalid --telemetry-interval-ms: " + v;
        return false;
      }
    } else if (arg == "--gpu-arena-mb") {
      std::string v;
      uint64_t mb = 0;
      if (!need_val(v) || !parse_u64(v, mb)) {
        error_msg = "Invalid --gpu-arena-mb: " + v;
        return false;
      }
      out.gpu_arena_bytes_per_gpu = mb * 1024ULL * 1024ULL;
    } else if (arg == "--hot-kv-mb") {
      std::string v;
      uint64_t mb = 0;
      if (!need_val(v) || !parse_u64(v, mb)) {
        error_msg = "Invalid --hot-kv-mb: " + v;
        return false;
      }
      out.hot_kv_bytes_per_gpu = mb * 1024ULL * 1024ULL;
      out.hot_kv_explicit = true;
    } else if (arg == "--no-cuda-graph") {
      out.enable_cuda_graph = false;
    } else if (arg == "--no-fp16-prefill-acc") {
      out.enable_fp16_prefill_acc = false;
    } else if (arg == "--int8-prefill") {
      out.enable_int8_prefill = true;
      out.enable_int8_prefill_explicit = true;
    } else if (arg == "--no-int8-prefill") {
      out.enable_int8_prefill = false;
      out.enable_int8_prefill_explicit = true;
    } else if (arg == "--enable-p2p") {
      out.enable_p2p = true;
    } else if (arg == "--no-p2p") {
      out.enable_p2p = false;
    } else if (arg == "--no-radix-cache") {
      out.enable_radix_cache = false;
    } else if (arg == "--no-vision") {
      out.enable_vision = false;
    } else if (arg == "--verbose" || arg == "-v") {
      out.verbose = true;
    } else {
      error_msg = "Unknown CLI flag: " + arg;
      return false;
    }
  }
  apply_profile_defaults(out);
  return true;
}

bool load_model_config_from_hf_json(const std::string& config_json_path,
                                    ModelConfig& out,
                                    std::string& error_msg) {
  JsonValue root;
  if (!parse_json_file(config_json_path, root, error_msg)) {
    return false;
  }
  if (!root.is_object()) {
    error_msg = "Root of config.json must be a JSON object";
    return false;
  }

  const JsonValue* text = root.find("text_config");
  if (!text || !text->is_object()) text = &root;

  auto get_i32 = [](const JsonValue& obj, const char* k, int32_t& dst) {
    if (const auto* v = obj.find(k); v && v->is_number()) {
      dst = static_cast<int32_t>(v->as_int());
    }
  };
  auto get_f32 = [](const JsonValue& obj, const char* k, float& dst) {
    if (const auto* v = obj.find(k); v && v->is_number()) {
      dst = static_cast<float>(v->as_double());
    }
  };
  auto get_f64 = [](const JsonValue& obj, const char* k, double& dst) {
    if (const auto* v = obj.find(k); v && v->is_number()) {
      dst = v->as_double();
    }
  };
  auto get_bool = [](const JsonValue& obj, const char* k, bool& dst) {
    if (const auto* v = obj.find(k); v && v->is_bool()) {
      dst = v->as_bool();
    }
  };

  if (const auto* v = root.find("model_type"); v && v->is_string()) {
    out.model_type = v->as_string();
  }
  get_bool(root, "tie_word_embeddings", out.tie_word_embeddings);
  get_i32(root, "image_token_id", out.image_token_id);
  get_i32(root, "video_token_id", out.video_token_id);
  get_i32(root, "vision_start_token_id", out.vision_start_token_id);
  get_i32(root, "vision_end_token_id", out.vision_end_token_id);

  // Text config fields (exact Qwen4-35B-A3B HF schema)
  get_i32(*text, "num_hidden_layers", out.num_hidden_layers);
  get_i32(*text, "full_attention_interval", out.full_attention_interval);
  get_i32(*text, "hidden_size", out.hidden_size);
  get_i32(*text, "vocab_size", out.vocab_size);
  get_i32(*text, "max_position_embeddings", out.max_position_embeddings);
  get_f32(*text, "rms_norm_eps", out.rms_norm_eps);
  get_f32(*text, "partial_rotary_factor", out.partial_rotary_factor);
  get_bool(*text, "tie_word_embeddings", out.tie_word_embeddings);
  get_i32(*text, "bos_token_id", out.bos_token_id);
  get_i32(*text, "eos_token_id", out.eos_token_id);

  // Hyper-Connections
  get_i32(*text, "hc_count", out.hc_count);
  get_i32(*text, "hc_lowrank", out.hc_lowrank);

  // QSA Full Attention + Indexer
  get_i32(*text, "num_attention_heads", out.qsa_num_attention_heads);
  get_i32(*text, "num_key_value_heads", out.qsa_num_key_value_heads);
  get_i32(*text, "head_dim", out.qsa_head_dim);
  if (const auto* ogt = text->find("output_gate_type"); ogt && ogt->is_string()) {
    out.qsa_fused_output_gate = (ogt->as_string() == "sigmoid");
  }
  get_i32(*text, "indexer_budget", out.qsa_indexer_budget);
  get_i32(*text, "indexer_compress_ratio", out.qsa_block_size);
  get_i32(*text, "indexer_head_dim", out.qsa_indexer_head_dim);
  get_i32(*text, "indexer_kv_heads", out.qsa_indexer_kv_heads);
  get_i32(*text, "indexer_n_heads", out.qsa_indexer_n_heads);
  if (out.qsa_block_size > 0) {
    out.qsa_top_k_blocks = out.qsa_indexer_budget / out.qsa_block_size;
  }

  // RoPE parameters (exact key in Qwen4: "rope_parameters")
  const JsonValue* rp = text->find("rope_parameters");
  if (!rp) rp = text->find("rope_scaling");
  if (rp && rp->is_object()) {
    get_f64(*rp, "rope_theta", out.rope_theta);
    get_f32(*rp, "partial_rotary_factor", out.partial_rotary_factor);
    get_bool(*rp, "mrope_interleaved", out.mrope_interleaved);
    if (const auto* ms = rp->find("mrope_section"); ms && ms->is_array() && ms->as_array().size() == 3) {
      for (size_t i = 0; i < 3; ++i) {
        out.mrope_section[i] = static_cast<int32_t>(ms->as_array()[i].as_int());
      }
    }
  } else {
    get_f64(*text, "rope_theta", out.rope_theta);
  }

  // Gated DeltaNet
  get_i32(*text, "linear_num_key_heads", out.deltanet_num_k_heads);
  get_i32(*text, "linear_num_value_heads", out.deltanet_num_v_heads);
  get_i32(*text, "linear_key_head_dim", out.deltanet_key_head_dim);
  get_i32(*text, "linear_value_head_dim", out.deltanet_value_head_dim);
  get_i32(*text, "linear_conv_kernel_dim", out.deltanet_conv_kernel_size);

  // MoE
  get_i32(*text, "num_experts", out.num_experts);
  get_i32(*text, "num_experts_per_tok", out.num_experts_per_tok);
  get_i32(*text, "moe_intermediate_size", out.moe_intermediate_size);
  get_i32(*text, "shared_expert_intermediate_size", out.shared_expert_intermediate_size);
  get_bool(*text, "norm_topk_prob", out.norm_topk_prob);

  // PLE / Engram (note: HF ple_layer_ids=[2] is 1-indexed; checkpoint tensor is layers.1.ple.*)
  if (const auto* ple_ids = text->find("ple_layer_ids"); ple_ids && ple_ids->is_array() &&
      !ple_ids->as_array().empty()) {
    const int32_t id_1based = static_cast<int32_t>(ple_ids->as_array()[0].as_int(2));
    out.engram_layer_idx = std::max<int32_t>(0, id_1based - 1);
    out.engram_enabled = true;
  }
  get_i32(*text, "ple_embed_dim", out.engram_embed_dim);
  get_i32(*text, "ple_conv_kernel_size", out.engram_conv_kernel_size);
  get_i32(*text, "ngram_size", out.engram_ngram_size);
  get_i32(*text, "heads_per_ngram", out.engram_heads_per_ngram);
  get_i32(*text, "split_ngram_parts", out.engram_split_parts);
  if (out.engram_ngram_size > 1 && out.engram_heads_per_ngram > 0) {
    out.engram_num_heads = (out.engram_ngram_size - 1) * out.engram_heads_per_ngram;
    if (out.engram_num_heads > 0) {
      out.engram_head_dim = out.engram_embed_dim / out.engram_num_heads;
    }
  }

  // MTP
  get_i32(*text, "mtp_num_hidden_layers", out.num_nextn_predict_layers);
  get_bool(*text, "mtp_use_dedicated_embeddings", out.mtp_use_dedicated_embeddings);

  // Layer types
  if (const auto* lt = text->find("layer_types"); lt && lt->is_array()) {
    out.layer_types.clear();
    for (const auto& item : lt->as_array()) {
      std::string s = item.as_string_or("");
      if (s.find("linear") != std::string::npos || s.find("delta") != std::string::npos) {
        out.layer_types.push_back(LayerType::GatedDeltaNet);
      } else if (s.find("qsa") != std::string::npos || s.find("sparse") != std::string::npos) {
        out.layer_types.push_back(LayerType::QsaSparseAttention);
      } else {
        out.layer_types.push_back(LayerType::FullAttention);
      }
    }
  }
  out.ensure_default_layer_types();

  // Vision config
  if (const auto* vc = root.find("vision_config"); vc && vc->is_object()) {
    if (const auto* vt = vc->find("model_type"); vt && vt->is_string()) {
      out.vision.model_type = vt->as_string();
    }
    get_i32(*vc, "depth", out.vision.depth);
    get_i32(*vc, "hidden_size", out.vision.hidden_size);
    get_i32(*vc, "intermediate_size", out.vision.intermediate_size);
    get_i32(*vc, "num_heads", out.vision.num_heads);
    get_i32(*vc, "patch_size", out.vision.patch_size);
    get_i32(*vc, "temporal_patch_size", out.vision.temporal_patch_size);
    get_i32(*vc, "spatial_merge_size", out.vision.spatial_merge_size);
    get_i32(*vc, "in_channels", out.vision.in_channels);
    get_i32(*vc, "num_position_embeddings", out.vision.num_position_embeddings);
    get_i32(*vc, "out_hidden_size", out.vision.out_hidden_size);
    out.vision.enabled = true;
  }

  out.reconciled_with_hf = true;
  return true;
}

VramBudgetEstimate estimate_vram_budget(const ModelConfig& model, const RuntimeConfig& rt) {
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  VramBudgetEstimate est;

  // Verified EP=2 routed MoE experts: 40 layers x 128 local experts x 3 x 2048 x 512 = 16.106B params/GPU.
  // Marlin W4A16-g128 = 4.125 bits/param (0.515625 B/param) -> 7.734 GiB/GPU.
  const double local_experts = static_cast<double>(model.num_experts) / 2.0;
  const double moe_params_per_gpu = static_cast<double>(model.num_hidden_layers) *
                                    local_experts * 3.0 *
                                    static_cast<double>(model.hidden_size) *
                                    static_cast<double>(model.moe_intermediate_size);
  est.moe_gib = (moe_params_per_gpu * (4.125 / 8.0)) / kGiB;

  // Verified Dense breakdown:
  //   TP=2 halved: DeltaNet (1.012B) + QSA (0.273B) + Shared Expert (0.126B) = 0.706B/GPU
  //   Replicated:  HC-4 (0.343B) + PLE proj (0.021B) + Indexer (0.013B) + Router/Norms (0.024B) = 0.401B/GPU
  //   Total ~1.107B/GPU -> Speed (W4-g64 + BF16 small norms/router) ~0.58 GiB, Fidelity (W8-g128) ~1.07 GiB.
  const bool is_w8 = (rt.profile == Profile::Fidelity);
  est.dense_gib = is_w8 ? 1.07 : 0.58;

  // lm_head [248320, 2048] TP=2 = 0.2543B/GPU -> 0.13 GiB (W4-g64) / 0.24 GiB (W8A16-g128).
  const double lm_params_per_gpu =
      0.5 * static_cast<double>(model.vocab_size) * static_cast<double>(model.hidden_size);
  est.lm_head_gib = (lm_params_per_gpu * ((is_w8 ? 8.125 : 4.25) / 8.0)) / kGiB;

  // MTP: 0.8586B total (1 full QSA+MoE+HC layer), EP=2/TP=2 -> 0.429B/GPU -> 0.22 GiB (W4) / 0.25 GiB (W8 dense).
  est.mtp_gib = (rt.mtp_steps > 0) ? (is_w8 ? 0.25 : 0.22) : 0.0;

  // Per-slot recurrent states + paged block tables across max_slots = clamp(max_batch_size, 1, 4):
  //   - 30L DeltaNet FP32 SSM state (TP=2: 16 v_heads/GPU x 128 x 128 x 4B) = 30.00 MiB/slot/GPU
  //   - 30L DeltaNet BF16 Conv1D state (4096 x 3 x 2B)                      =  0.70 MiB/slot/GPU
  //   - Layer-1 PLE dilated Conv1D state (8192 x 9 x 2B)                    =  0.14 MiB/slot/GPU
  //   - Per-slot QSA block table(s) + 11L indexer 4-token tail buffers      = ~0.26 MiB/slot (VRAM)
  //                                                                           or ~2.76 MiB/slot (tiered)
  //   Total ~31.1-33.6 MiB/slot/GPU -> ~124-134 MiB/GPU for 4 concurrent slots (shared 256K KV pool
  //   adds ZERO extra KV/Indexer VRAM!).
  const double ctx_scale = static_cast<double>(rt.max_context) / 262144.0;
  const int32_t n_dn = model.layer_types.empty() ? 30 : model.num_deltanet_layers();
  // Note: mtp.layers.0 is ALSO a full QSA layer -> 11 QSA layers (10 main + 1 MTP) when MTP enabled!
  const int32_t n_qsa_main = model.layer_types.empty() ? 10 : model.num_qsa_layers();
  const int32_t n_qsa_total = n_qsa_main + (rt.mtp_steps > 0 ? model.num_nextn_predict_layers : 0);
  const double num_blocks = static_cast<double>(rt.max_context) /
                            static_cast<double>(std::max(1, model.qsa_block_size));
  const uint32_t max_slots =
      std::clamp<uint32_t>(rt.max_batch_size, 1u, RuntimeConfig::kMaxSupportedBatchSize);
  const bool is_tiered_kv =
      (rt.kv_mode == KvMode::Fp8Tiered || rt.kv_mode == KvMode::Bf16Tiered);

  const double conv_dim_local =
      (static_cast<double>(model.deltanet_num_k_heads) * model.deltanet_key_head_dim * 2.0 +
       static_cast<double>(model.deltanet_num_v_heads) * model.deltanet_value_head_dim) /
      2.0;
  const double conv_hist = static_cast<double>(std::max<int32_t>(1, model.deltanet_conv_kernel_size - 1));
  const double dn_ssm_bytes_per_slot = static_cast<double>(n_dn) *
                                       (static_cast<double>(model.deltanet_num_v_heads) / 2.0) *
                                       static_cast<double>(model.deltanet_key_head_dim) *
                                       static_cast<double>(model.deltanet_value_head_dim) * 4.0;
  const double dn_conv_bytes_per_slot =
      static_cast<double>(n_dn) * conv_dim_local * conv_hist * 2.0;
  const double ple_conv_bytes_per_slot =
      static_cast<double>(model.hc_stream_dim()) *
      static_cast<double>(model.engram_conv_state_len()) * 2.0;
  const double slot_bt_bytes_per_slot =
      static_cast<double>(is_tiered_kv ? n_qsa_total : 1) * num_blocks * 4.0;
  const double slot_idx_tail_bytes_per_slot =
      static_cast<double>(n_qsa_total) * static_cast<double>(std::max(1, model.qsa_block_size)) *
      static_cast<double>(model.qsa_indexer_kv_heads) *
      static_cast<double>(model.qsa_indexer_head_dim) * 2.0;
  const double per_slot_state_bytes = dn_ssm_bytes_per_slot + dn_conv_bytes_per_slot +
                                      ple_conv_bytes_per_slot + slot_bt_bytes_per_slot +
                                      slot_idx_tail_bytes_per_slot;
  est.deltanet_state_gib = (static_cast<double>(max_slots) * per_slot_state_bytes) / kGiB;

  // 10+1 QSA layers shared 256K FP8 Indexer (65,536 blocks x 1 kv_head x 128 dim x 1.0625 B) = 0.091 GiB/GPU.
  const double idx_bytes = static_cast<double>(n_qsa_total) * num_blocks *
                           static_cast<double>(model.qsa_indexer_kv_heads) *
                           static_cast<double>(model.qsa_indexer_head_dim) * 1.0625;
  est.qsa_indexer_gib = idx_bytes / kGiB;

  // 10+1 QSA layers 256K KV Cache (TP=2 -> 1 KV head/GPU x 256 dim x 2 (K+V)):
  //   FP4-g16 (5 bits/elem incl. FP16 group-16 scales): 11 * 262144 * 512 * (5/8) = 0.859 GiB/GPU
  //   FP8-vram (8.5 bits/elem incl. scales):            11 * 262144 * 512 * (8.5/8) = 1.461 GiB/GPU
  //   FWHT4-vram (4.0625 bits/elem incl. g256 FP16):    11 * 262144 * 512 * (4.0625/8) = 0.698 GiB/GPU
  //   FWHT-K4V3-vram (3.5625 bits/elem incl. g256):     11 * 262144 * 512 * (3.5625/8) = 0.612 GiB/GPU
  const double kv_elems_per_gpu = static_cast<double>(n_qsa_total) *
                                  static_cast<double>(rt.max_context) *
                                  (static_cast<double>(model.qsa_num_key_value_heads) / 2.0) *
                                  static_cast<double>(model.qsa_head_dim) * 2.0;
  switch (rt.kv_mode) {
    case KvMode::Fp4Vram:
      est.kv_vram_gib = (kv_elems_per_gpu * (5.0 / 8.0)) / kGiB;
      break;
    case KvMode::Fp8Tiered:
    case KvMode::Bf16Tiered:
      est.kv_vram_gib = static_cast<double>(rt.hot_kv_bytes_per_gpu) / kGiB;
      break;
    case KvMode::Fp8Vram:
      est.kv_vram_gib = (kv_elems_per_gpu * (8.5 / 8.0)) / kGiB;
      break;
    case KvMode::Fwht4Vram:
      est.kv_vram_gib = (kv_elems_per_gpu * (4.0625 / 8.0)) / kGiB;
      break;
    case KvMode::FwhtK4V3Vram:
      est.kv_vram_gib = (kv_elems_per_gpu * (3.5625 / 8.0)) / kGiB;
      break;
  }

  // Unified Arena + ~0.30 GiB CUDA 13 + cuBLAS context overhead
  est.arena_and_ctx_gib =
      static_cast<double>(rt.gpu_arena_bytes_per_gpu) / kGiB + VramBudgetEstimate::kCudaContextOverheadGiB;
  est.total_per_gpu_gib = est.moe_gib + est.dense_gib + est.lm_head_gib + est.mtp_gib +
                          est.deltanet_state_gib + est.qsa_indexer_gib + est.kv_vram_gib +
                          est.arena_and_ctx_gib;
  est.headroom_usable_gib = VramBudgetEstimate::kUsableVramCapGiB - est.total_per_gpu_gib;
  est.exceeds_usable_vram = (est.total_per_gpu_gib > VramBudgetEstimate::kUsableVramCapGiB);
  (void)ctx_scale;
  return est;
}

namespace {

uint32_t pack_int8_policy(const Int8PrefillPolicy& p) {
  return (p.enabled ? 1u : 0u) | (p.dense_w8 ? 2u : 0u) | (p.dense_w4 ? 4u : 0u) |
         (p.moe_w4 ? 8u : 0u) | (p.index_qk ? 16u : 0u) | (p.fused_ar_hc ? 32u : 0u);
}

Int8PrefillPolicy unpack_int8_policy(uint32_t bits) {
  Int8PrefillPolicy p;
  p.enabled = (bits & 1u) != 0u;
  p.dense_w8 = (bits & 2u) != 0u;
  p.dense_w4 = (bits & 4u) != 0u;
  p.moe_w4 = (bits & 8u) != 0u;
  p.index_qk = (bits & 16u) != 0u;
  p.fused_ar_hc = (bits & 32u) != 0u;
  return p;
}

bool env_flag_override(const char* name, bool default_val) {
  const char* v = std::getenv(name);
  if (!v || v[0] == '\0') return default_val;
  return v[0] != '0';
}

std::atomic<uint32_t>& int8_policy_bits() {
  static std::atomic<uint32_t> s_bits{0xFFFFFFFFu};
  return s_bits;
}

std::atomic<int>& deltanet_fast_scan_mode_atomic() {
  static std::atomic<int> s_mode{-1};
  return s_mode;
}

int resolve_deltanet_fast_scan_from_env() {
  const char* env = std::getenv("AIT_DN_FAST_SCAN");
  if (env == nullptr || env[0] == '\0') return 1;
  if (env[0] == '0' && env[1] == '\0') return 0;
  if (env[0] == '2' && env[1] == '\0') return 2;
  return 1;
}

}  // namespace

Int8PrefillPolicy resolve_int8_prefill_policy(const RuntimeConfig& cfg) {
  Int8PrefillPolicy p;
  if (cfg.enable_int8_prefill_explicit) {
    p.enabled = cfg.enable_int8_prefill;
  } else {
    p.enabled = env_flag_override("AIT_INT8_PREFILL", cfg.enable_int8_prefill);
  }
  p.dense_w8 = p.enabled && env_flag_override("AIT_INT8_DENSE", true);
  p.dense_w4 = p.enabled && env_flag_override("AIT_INT8_W4_DENSE", false);
  p.moe_w4 = p.enabled && env_flag_override("AIT_INT8_MOE", true);
  p.index_qk = p.enabled && env_flag_override("AIT_INT8_INDEX_QK", true);
  // P3-C follows master switch by default, while allowing independent AIT_FUSED_AR_HC=0|1 A/B.
  p.fused_ar_hc = env_flag_override("AIT_FUSED_AR_HC", p.enabled);
  return p;
}

Int8PrefillPolicy get_int8_prefill_policy() {
  uint32_t bits = int8_policy_bits().load(std::memory_order_acquire);
  if (bits == 0xFFFFFFFFu) {
    RuntimeConfig def_cfg;
    const auto pol = resolve_int8_prefill_policy(def_cfg);
    bits = pack_int8_policy(pol);
    uint32_t expected = 0xFFFFFFFFu;
    if (!int8_policy_bits().compare_exchange_strong(expected, bits, std::memory_order_acq_rel)) {
      bits = expected;
    }
  }
  return unpack_int8_policy(bits);
}

void set_int8_prefill_policy(const Int8PrefillPolicy& policy) {
  int8_policy_bits().store(pack_int8_policy(policy), std::memory_order_release);
}

int get_deltanet_fast_scan_mode() {
  int mode = deltanet_fast_scan_mode_atomic().load(std::memory_order_acquire);
  if (mode < 0) {
    const int resolved = resolve_deltanet_fast_scan_from_env();
    int expected = -1;
    if (deltanet_fast_scan_mode_atomic().compare_exchange_strong(
            expected, resolved, std::memory_order_acq_rel)) {
      mode = resolved;
    } else {
      mode = (expected >= 0) ? expected : resolved;
    }
  }
  return mode;
}

void set_deltanet_fast_scan_mode(int mode) {
  if (mode < 0) {
    deltanet_fast_scan_mode_atomic().store(-1, std::memory_order_release);
    return;
  }
  deltanet_fast_scan_mode_atomic().store(std::clamp(mode, 0, 2), std::memory_order_release);
}

}  // namespace ait
