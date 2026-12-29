#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

#include "ait/config.h"
#include "ait/host.h"
#include "ait/json.h"
#include "ait/pack_format.h"
#include "ait/telemetry.h"
#include "ait/tensor.h"

namespace {

#define CHECK(cond)                                                                           \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond << std::endl;       \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

void test_crc64_ecma() {
  CHECK(ait::compute_crc64(nullptr, 0) == 0);
  CHECK(ait::compute_crc64("123456789", 9) == 0x6C40DF5F0B497347ULL);
  std::vector<uint8_t> buf(4104);
  for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(i * 71 + i / 13);
  for (size_t offset = 0; offset < 8; ++offset) {
    uint64_t reference = 0;
    for (size_t i = 0; i < 4097; ++i) {
      reference ^= static_cast<uint64_t>(buf[offset + i]) << 56;
      for (int j = 0; j < 8; ++j) {
        reference = (reference << 1) ^ ((reference >> 63) ? 0x42F0E1EBA9EA3693ULL : 0ULL);
      }
      if (i < 64 || i >= 4087) CHECK(ait::compute_crc64(buf.data() + offset, i + 1) == reference);
    }
  }
}

void test_json_roundtrip() {
  const std::string sample = R"({
    "name": "Qwen4-35B-A3B",
    "layers": 40,
    "eps": 1e-6,
    "active": true,
    "nothing": null,
    "arr": [1, 2.5, "ok\nline", {"nested": -42}]
  })";
  ait::JsonValue v;
  std::string err;
  CHECK(ait::parse_json(sample, v, err));
  CHECK(v.is_object());
  CHECK(v.find("name")->as_string() == "Qwen4-35B-A3B");
  CHECK(v.find("layers")->as_int() == 40);
  CHECK(std::abs(v.find("eps")->as_double() - 1e-6) < 1e-12);
  CHECK(v.find("active")->as_bool() == true);
  CHECK(v.find("nothing")->is_null());
  CHECK(v.find("arr")->as_array().size() == 4);
  CHECK(v.find("arr")->as_array()[2].as_string() == "ok\nline");
  CHECK(v.find("arr")->as_array()[3].find("nested")->as_int() == -42);

  std::string dumped = v.dump(2);
  ait::JsonValue v2;
  CHECK(ait::parse_json(dumped, v2, err));
  CHECK(v2.find("name")->as_string() == "Qwen4-35B-A3B");
  CHECK(v2.find("arr")->as_array()[3].find("nested")->as_int() == -42);
}

void test_config_cli_and_vram_budget() {
  ait::ModelConfig mc;
  mc.ensure_default_layer_types();
  CHECK(mc.num_hidden_layers == 40);
  CHECK(mc.num_qsa_layers() == 10);
  CHECK(mc.num_deltanet_layers() == 30);
  CHECK(mc.is_deltanet_layer(0));
  CHECK(mc.is_deltanet_layer(1));
  CHECK(mc.is_qsa_layer(3));
  CHECK(mc.qsa_sub_index(3) == 0);
  CHECK(mc.qsa_sub_index(39) == 9);
  CHECK(mc.hc_stream_dim() == 8192);
  CHECK(mc.engram_layer_idx == 1);
  CHECK(mc.engram_conv_state_len() == 9);

  // Speed profile CLI
  const char* argv1[] = {"ait-server", "--model", "/data/q4", "--profile", "speed",
                         "--max-context", "262144", "--mtp-steps", "3"};
  ait::RuntimeConfig rt1;
  std::string err;
  CHECK(ait::parse_cli_args(9, const_cast<char**>(argv1), rt1, err));
  CHECK(rt1.profile == ait::Profile::Speed);
  CHECK(rt1.kv_mode == ait::KvMode::Fp4Vram);
  CHECK(rt1.engram_mode == ait::EngramMode::RamFp8);
  CHECK(rt1.mtp_steps == 3);
  CHECK(rt1.max_batch_size == 16);
  const auto b1 = ait::estimate_vram_budget(mc, rt1);
  CHECK(!b1.exceeds_usable_vram);
  CHECK(b1.total_per_gpu_gib < ait::VramBudgetEstimate::kTargetSafeCapGiB);

  // --max-batch-size flag: valid 1..16, clamping (0 -> 1, 32 -> 16), and per-slot VRAM accounting
  {
    const char* argv_b1[] = {"ait-server", "--profile", "speed", "--max-batch-size", "1"};
    ait::RuntimeConfig rt_b1;
    CHECK(ait::parse_cli_args(5, const_cast<char**>(argv_b1), rt_b1, err));
    CHECK(rt_b1.max_batch_size == 1);
    const auto est_b1 = ait::estimate_vram_budget(mc, rt_b1);
    CHECK(!est_b1.exceeds_usable_vram);
    // 15 extra slots add ~466 MiB/GPU (~0.455 GiB) with ZERO extra KV/Indexer VRAM!
    const double delta_gib = b1.total_per_gpu_gib - est_b1.total_per_gpu_gib;
    CHECK(delta_gib > 0.40 && delta_gib < 0.52);
    CHECK(std::abs(b1.kv_vram_gib - est_b1.kv_vram_gib) < 1e-9);
    CHECK(std::abs(b1.qsa_indexer_gib - est_b1.qsa_indexer_gib) < 1e-9);

    const char* argv_hi[] = {"ait-server", "--max-batch-size", "32"};
    ait::RuntimeConfig rt_hi;
    CHECK(ait::parse_cli_args(3, const_cast<char**>(argv_hi), rt_hi, err));
    CHECK(rt_hi.max_batch_size == 16);

    const char* argv_lo[] = {"ait-server", "--max-batch-size", "0"};
    ait::RuntimeConfig rt_lo;
    CHECK(ait::parse_cli_args(3, const_cast<char**>(argv_lo), rt_lo, err));
    CHECK(rt_lo.max_batch_size == 1);

    const char* argv_bad[] = {"ait-server", "--max-batch-size", "abc"};
    ait::RuntimeConfig rt_bad;
    CHECK(!ait::parse_cli_args(3, const_cast<char**>(argv_bad), rt_bad, err));
  }

  // Fidelity profile CLI (tiered KV fits comfortably < 11.1 GiB) + --radix-cache-dir & cache caps
  const char* argv2[] = {"ait-server", "--profile", "fidelity", "--engram-mode", "nvme-bf16",
                         "--kv-mode", "fp8-tiered", "--mtp-steps", "3",
                         "--radix-cache-dir", "/data/cache/radix",
                         "--radix-ram-target-pct", "95", "--radix-nvme-gb", "500"};
  ait::RuntimeConfig rt2;
  CHECK(ait::parse_cli_args(15, const_cast<char**>(argv2), rt2, err));
  CHECK(rt2.profile == ait::Profile::Fidelity);
  CHECK(rt2.kv_mode == ait::KvMode::Fp8Tiered);
  CHECK(rt2.engram_mode == ait::EngramMode::NvmeBf16);
  CHECK(rt2.radix_nvme_dir == "/data/cache/radix");
  CHECK(rt2.radix_ram_target_pct == 95);
  CHECK(rt2.radix_nvme_max_bytes == 500ULL * 1024ULL * 1024ULL * 1024ULL);
  {
    const char* argv_ram[] = {"ait-server", "--radix-ram-gb", "32", "--radix-nvme-gb", "500"};
    ait::RuntimeConfig rt_ram;
    CHECK(ait::parse_cli_args(5, const_cast<char**>(argv_ram), rt_ram, err));
    CHECK(rt_ram.radix_ram_bytes == 32ULL * 1024ULL * 1024ULL * 1024ULL);
    CHECK(rt_ram.radix_ram_target_pct == 0);
    CHECK(rt_ram.radix_nvme_max_bytes == 500ULL * 1024ULL * 1024ULL * 1024ULL);

    const char* argv_bad_pct[] = {"ait-server", "--radix-ram-target-pct", "99"};
    ait::RuntimeConfig rt_bad_pct;
    CHECK(!ait::parse_cli_args(3, const_cast<char**>(argv_bad_pct), rt_bad_pct, err));
  }
  const auto b2 = ait::estimate_vram_budget(mc, rt2);
  CHECK(!b2.exceeds_usable_vram);
  CHECK(b2.total_per_gpu_gib < ait::VramBudgetEstimate::kTargetSafeCapGiB);

  // Fidelity + full 256K FP8-VRAM (11 QSA layers incl. MTP) MUST flag exceeds_usable_vram (> 11.65 GiB)!
  const char* argv3[] = {"ait-server", "--profile", "fidelity", "--kv-mode", "fp8-vram",
                         "--max-context", "262144", "--mtp-steps", "3"};
  ait::RuntimeConfig rt3;
  CHECK(ait::parse_cli_args(9, const_cast<char**>(argv3), rt3, err));
  const auto b3 = ait::estimate_vram_budget(mc, rt3);
  CHECK(b3.exceeds_usable_vram);

  // FWHT-256 Rotated 4-bit & K4V3 100%-VRAM KV modes: CLI parse, naming, & VRAM budgets (< 11.65 GiB!)
  {
    const char* argv_fw4[] = {"ait-server", "--profile", "fidelity", "--kv-mode", "fwht4-vram",
                              "--max-context", "262144", "--mtp-steps", "3"};
    ait::RuntimeConfig rt_fw4;
    CHECK(ait::parse_cli_args(9, const_cast<char**>(argv_fw4), rt_fw4, err));
    CHECK(rt_fw4.kv_mode == ait::KvMode::Fwht4Vram);
    CHECK(std::string(ait::kv_mode_name(rt_fw4.kv_mode)) == "fwht4-vram");
    const auto b_fw4 = ait::estimate_vram_budget(mc, rt_fw4);
    CHECK(!b_fw4.exceeds_usable_vram);
    CHECK(b_fw4.kv_vram_gib > 0.69 && b_fw4.kv_vram_gib < 0.71);  // ~715 MiB = 0.698 GiB

    const char* argv_fw43[] = {"ait-server", "--profile", "fidelity", "--kv-mode", "fwht-k4v3-vram",
                               "--max-context", "262144", "--mtp-steps", "3"};
    ait::RuntimeConfig rt_fw43;
    CHECK(ait::parse_cli_args(9, const_cast<char**>(argv_fw43), rt_fw43, err));
    CHECK(rt_fw43.kv_mode == ait::KvMode::FwhtK4V3Vram);
    CHECK(std::string(ait::kv_mode_name(rt_fw43.kv_mode)) == "fwht-k4v3-vram");
    const auto b_fw43 = ait::estimate_vram_budget(mc, rt_fw43);
    CHECK(!b_fw43.exceeds_usable_vram);
    CHECK(b_fw43.kv_vram_gib > 0.60 && b_fw43.kv_vram_gib < 0.62);  // ~627 MiB = 0.612 GiB
    CHECK(b_fw43.kv_vram_gib < b_fw4.kv_vram_gib);
    CHECK(b_fw4.kv_vram_gib < b1.kv_vram_gib);  // Saves ~165 MiB vs fp4-vram!
  }

  // Real HF config.json parsing test
  const std::string cfg_path = "/tmp/ait_test_hf_config_" + std::to_string(::getpid()) + ".json";
  {
    std::ofstream ofs(cfg_path);
    ofs << R"({
      "model_type": "qwen4_moe",
      "image_token_id": 248056,
      "video_token_id": 248057,
      "tie_word_embeddings": false,
      "text_config": {
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "hidden_size": 2048,
        "vocab_size": 248320,
        "hc_count": 4,
        "hc_lowrank": 256,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "output_gate_type": "sigmoid",
        "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000},
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "ple_layer_ids": [2]
      },
      "vision_config": {
        "depth": 27, "hidden_size": 1152, "intermediate_size": 4304, "patch_size": 16
      }
    })";
  }
  ait::ModelConfig parsed;
  CHECK(ait::load_model_config_from_hf_json(cfg_path, parsed, err));
  CHECK(parsed.reconciled_with_hf);
  CHECK(parsed.hc_count == 4 && parsed.hc_lowrank == 256);
  CHECK(parsed.qsa_fused_output_gate == true);
  CHECK(parsed.qsa_top_k_blocks == 512);
  CHECK(parsed.qsa_indexer_head_dim == 128);
  CHECK(parsed.engram_layer_idx == 1);
  CHECK(parsed.mrope_section[0] == 11 && parsed.mrope_section[2] == 10);
  CHECK(parsed.vision.patch_size == 16);
  ::unlink(cfg_path.c_str());
}

void test_arena_and_pinned_pool() {
  ait::DeviceArena arena;
  CHECK(arena.init(0, 1024 * 1024).is_ok());
  CHECK(arena.capacity_bytes() == 1024 * 1024);

  auto t1 = arena.alloc_tensor({4, 2048}, ait::DType::BF16);
  CHECK(!t1.empty());
  CHECK(t1.nbytes() == 4 * 2048 * 2);
  CHECK(t1.is_contiguous());
  CHECK(reinterpret_cast<uintptr_t>(t1.data) % 256 == 0);

  auto sliced = t1.slice_dim0(1, 2);
  CHECK(sliced.shape[0] == 2 && sliced.shape[1] == 2048);

  const size_t before_scope = arena.used_bytes();
  {
    ait::ArenaScope scope(arena);
    auto tmp = arena.alloc_tensor({256, 1024}, ait::DType::BF16);
    CHECK(!tmp.empty());
    CHECK(arena.used_bytes() > before_scope);
    CHECK(arena.peak_bytes() >= arena.used_bytes());
  }
  CHECK(arena.used_bytes() == before_scope);
  arena.reset();
  CHECK(arena.used_bytes() == 0);

  ait::PinnedHostPool pool;
  ait::PinnedHostPool::Allocation alloc1, alloc2;
  CHECK(pool.allocate(8192, false, "embed", alloc1).is_ok());
  CHECK(pool.allocate(4096, true, "phb_wc", alloc2).is_ok());
  CHECK(alloc2.device_ptr != nullptr);
  CHECK(pool.total_allocated_bytes() == 8192 + 4096);
  CHECK(pool.free(alloc1.host_ptr).is_ok());
  CHECK(pool.total_allocated_bytes() == 4096);
  pool.release_all();
  CHECK(pool.allocation_count() == 0);
}

void test_pack_format_and_safetensors_and_uring() {
  const std::string dir = "/tmp/ait_test_pack_" + std::to_string(::getpid());
  CHECK(std::system(("mkdir -p " + dir).c_str()) == 0);

  // 1. Write valid .q4pack shard with 4096B aligned PackShardHeader + payload
  const std::string shard_path = dir + "/gpu0.bin";
  std::vector<uint32_t> payload(1024);
  for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint32_t>(i * 2654435761u);

  ait::PackShardHeader hdr{};
  hdr.shard_kind = static_cast<uint32_t>(ait::ShardKind::GpuMoE);
  hdr.gpu_id = 0;
  hdr.alignment = ait::kPackPageAlignment;
  hdr.payload_offset = ait::kPackPageAlignment;
  hdr.payload_bytes = payload.size() * sizeof(uint32_t);
  hdr.total_file_bytes = hdr.payload_offset + hdr.payload_bytes;
  hdr.num_tensors = 1;
  ait::finalize_shard_header(hdr);
  CHECK(ait::validate_shard_header(hdr, hdr.total_file_bytes).is_ok());

  {
    std::ofstream ofs(shard_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(hdr.payload_bytes));
  }

  // Write manifest.json with same logical tensor name in TWO shards to verify composite index!
  {
    std::ofstream ofs(dir + "/manifest.json");
    ofs << R"({
      "format_version": 1,
      "model_config": {"num_hidden_layers": 40, "hidden_size": 2048},
      "shards": [
        {"filename": "gpu0.bin", "kind": "gpu_moe", "gpu_id": 0, "file_bytes": 8192, "payload_bytes": 4096, "num_tensors": 1},
        {"filename": "gpu1.bin", "kind": "gpu_moe", "gpu_id": 1, "file_bytes": 8192, "payload_bytes": 4096, "num_tensors": 1}
      ],
      "tensors": [
        {"name": "layers.0.mlp.experts.gate_up.qweight", "shard": "gpu0.bin", "offset": 4096, "nbytes": 4096, "dtype": "UINT32", "quant_scheme": "marlin_w4a16_g128", "group_size": 128, "shape": [1024], "role": "moe_gate_up_qweight", "layer_idx": 0, "gpu_id": 0},
        {"name": "layers.0.mlp.experts.gate_up.qweight", "shard": "gpu1.bin", "offset": 4096, "nbytes": 4096, "dtype": "UINT32", "quant_scheme": "marlin_w4a16_g128", "group_size": 128, "shape": [1024], "role": "moe_gate_up_qweight", "layer_idx": 0, "gpu_id": 1}
      ]
    })";
  }

  ait::PackLoader loader;
  CHECK(loader.open(dir).is_ok());
  const auto* tentry = loader.manifest().find_tensor("gpu0.bin", "layers.0.mlp.experts.gate_up.qweight");
  const auto* tentry1 = loader.manifest().find_tensor("gpu1.bin", "layers.0.mlp.experts.gate_up.qweight");
  CHECK(tentry != nullptr && tentry->gpu_id == 0);
  CHECK(tentry1 != nullptr && tentry1->gpu_id == 1);
  CHECK(loader.manifest().find_all_tensors("layers.0.mlp.experts.gate_up.qweight").size() == 2);
  CHECK(tentry->quant_scheme == ait::QuantScheme::MarlinW4A16_G128);

  ait::MmapShard mshard;
  CHECK(loader.mmap_shard("gpu0.bin", mshard).is_ok());
  auto view = mshard.tensor_view(*tentry);
  CHECK(!view.empty());
  CHECK(view.as<uint32_t>()[123] == payload[123]);

  // Test IoUringReader (io_uring on Linux, pread fallback on macOS)
  ait::host::IoUringReader reader;
  CHECK(reader.init(16).is_ok());
  int fd = -1;
  bool used_odirect = false;
  CHECK(ait::host::IoUringReader::open_file(shard_path, true, fd, used_odirect).is_ok());
  void* aligned_buf = ait::host::IoUringReader::alloc_aligned(4096, 4096);
  CHECK(aligned_buf != nullptr);
  ait::host::AsyncReadRequest req{fd, 4096, aligned_buf, 4096, 777};
  std::vector<ait::host::AsyncReadCompletion> comps;
  CHECK(reader.submit_and_wait(&req, 1, comps).is_ok());
  CHECK(comps.size() == 1 && comps[0].user_tag == 777 && comps[0].result_bytes == 4096);
  CHECK(std::memcmp(aligned_buf, payload.data(), 4096) == 0);
  ait::host::IoUringReader::free_aligned(aligned_buf);
  ait::host::IoUringReader::close_file(fd);
  reader.shutdown();

  // 2. Test SafetensorsReader on synthetic safetensors file
  const std::string st_path = dir + "/test.safetensors";
  const std::string st_hdr =
      R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"__metadata__":{"format":"pt"}})";
  const uint64_t hlen = st_hdr.size();
  const float fvals[4] = {1.5f, -2.25f, 3.75f, 4.0f};
  {
    std::ofstream ofs(st_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    ofs.write(st_hdr.data(), static_cast<std::streamsize>(st_hdr.size()));
    ofs.write(reinterpret_cast<const char*>(fvals), sizeof(fvals));
  }
  ait::SafetensorsReader st_reader;
  CHECK(st_reader.open(st_path).is_ok());
  const auto* w = st_reader.find("w");
  CHECK(w != nullptr && w->dtype == ait::DType::FP32 && w->nbytes == 16);
  auto wview = st_reader.tensor_view(*w);
  // The variable-length JSON header can leave the mapped payload unaligned.
  CHECK(!wview.empty() && wview.nbytes() == sizeof(fvals));
  CHECK(std::memcmp(wview.data, fvals, sizeof(fvals)) == 0);
  st_reader.close();

  std::system(("rm -rf " + dir).c_str());
}

bool is_valid_utf8(const std::string& s) {
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80U) {
      ++i;
      continue;
    }
    if (c0 >= 0xC2U && c0 <= 0xDFU && i + 1 < n) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
      if ((c1 & 0xC0U) == 0x80U) {
        i += 2;
        continue;
      }
    } else if (c0 >= 0xE0U && c0 <= 0xEFU && i + 2 < n) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
      if (((c1 & 0xC0U) == 0x80U) && ((c2 & 0xC0U) == 0x80U) &&
          !(c0 == 0xE0U && c1 < 0xA0U) && !(c0 == 0xEDU && c1 >= 0xA0U)) {
        i += 3;
        continue;
      }
    } else if (c0 >= 0xF0U && c0 <= 0xF4U && i + 3 < n) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
      if (((c1 & 0xC0U) == 0x80U) && ((c2 & 0xC0U) == 0x80U) && ((c3 & 0xC0U) == 0x80U) &&
          !(c0 == 0xF0U && c1 < 0x90U) && !(c0 == 0xF4U && c1 >= 0x90U)) {
        i += 4;
        continue;
      }
    }
    return false;
  }
  return true;
}

void test_json_utf8_sanitization() {
  // 1. Valid CJK + 4-byte emoji preserved losslessly
  {
    const std::string valid = "你好世界🚀🎉Rust编程";
    ait::JsonValue obj = ait::JsonValue::object();
    obj["text"] = valid;
    const std::string dumped = obj.dump();
    CHECK(is_valid_utf8(dumped));
    ait::JsonValue parsed;
    std::string err;
    CHECK(ait::parse_json(dumped, parsed, err));
    CHECK(parsed.find("text")->as_string() == valid);
  }

  // 2. Raw PNG header byte 0x89, truncated 3-byte CJK, truncated 4-byte emoji,
  //    stray continuation 0x80, overlong 0xC0 0xAF, UTF-16 surrogate 0xED 0xA0 0x80
  {
    const std::string hostile[] = {
        std::string("\x89PNG\r\n\x1a\n", 8),
        std::string("你好\xE4\xBD", 8),               // truncated 3-byte CJK
        std::string("🚀\xF0\x9F\x9A", 7),            // truncated 4-byte emoji
        std::string("abc\x80\xBFxyz", 8),            // stray continuation bytes
        std::string("\xC0\xAF", 2),                  // overlong slash
        std::string("\xED\xA0\x80", 3),              // UTF-16 surrogate
        std::string("ok\xFF", 3),                    // invalid byte 0xFF
    };
    for (const auto& raw : hostile) {
      ait::JsonValue obj = ait::JsonValue::object();
      obj["snippet"] = raw;
      const std::string dumped = obj.dump();
      CHECK(is_valid_utf8(dumped));
      // Must contain U+FFFD replacement character for every hostile input
      CHECK(dumped.find("\xEF\xBF\xBD") != std::string::npos);
      ait::JsonValue parsed;
      std::string err;
      CHECK(ait::parse_json(dumped, parsed, err));
      CHECK(is_valid_utf8(parsed.find("snippet")->as_string()));
    }
  }
}

void test_telemetry_json_schema() {
  ait::TelemetrySnapshot snap;
  snap.timestamp_ms = 1797943200123LL;
  snap.engine.ready = true;
  snap.engine.transport = "pinned_wc";
  snap.engine.max_batch_size = 4;
  snap.engine.active_batch_size = 3;
  snap.engine.kv_mode = "fwht4-vram";
  snap.engine.optimizations.frspec_available = true;
  snap.engine.optimizations.frspec_enabled = false;
  snap.engine.optimizations.draft_vocab_size = 131072;
  snap.engine.optimizations.suffix_spec = true;
  snap.engine.optimizations.suffix_burst = false;
  snap.engine.optimizations.int8_prefill = true;
  snap.engine.optimizations.deltanet_fast_scan = false;
  snap.gpus[0].id = 0;
  snap.gpus[1].id = 1;
  snap.inference.decode_tps = 384.2;
  snap.inference.aggregate_decode_tps = 290.4;
  snap.inference.per_slot_decode_tps = 96.8;
  snap.inference.allreduce_avg_us = 3.09;

  const std::string js = ait::telemetry_to_json_string(snap);
  ait::JsonValue parsed;
  std::string err;
  CHECK(ait::parse_json(js, parsed, err));
  CHECK(parsed.find("gpus")->as_array().size() == 2);
  CHECK(parsed.find("engine")->find("transport")->as_string() == "pinned_wc");
  CHECK(parsed.find("engine")->find("kv_mode")->as_string() == "fwht4-vram");
  CHECK(parsed.find("engine")->find("max_batch_size")->as_int() == 4);
  CHECK(parsed.find("engine")->find("active_batch_size")->as_int() == 3);
  const auto* opt = parsed.find("engine")->find("optimizations");
  CHECK(opt && opt->is_object());
  CHECK(opt->find("frspec_available")->as_bool() == true);
  CHECK(opt->find("frspec_enabled")->as_bool() == false);
  CHECK(opt->find("draft_vocab_size")->as_int() == 131072);
  CHECK(opt->find("suffix_spec")->as_bool() == true);
  CHECK(opt->find("suffix_burst")->as_bool() == false);
  CHECK(opt->find("int8_prefill")->as_bool() == true);
  CHECK(opt->find("deltanet_fast_scan")->as_bool() == false);
  CHECK(std::abs(parsed.find("inference")->find("allreduce_avg_us")->as_double() - 3.09) < 1e-6);
  CHECK(std::abs(parsed.find("inference")->find("aggregate_decode_tps")->as_double() - 290.4) < 1e-6);
  CHECK(std::abs(parsed.find("inference")->find("per_slot_decode_tps")->as_double() - 96.8) < 1e-6);
}

void test_deltanet_fast_scan_atomic_policy() {
  const int saved = ait::get_deltanet_fast_scan_mode();
  const char* prev_env = std::getenv("AIT_DN_FAST_SCAN");
  const bool had_env = (prev_env != nullptr);
  const std::string env_val = prev_env ? prev_env : "";

  ::unsetenv("AIT_DN_FAST_SCAN");
  ait::set_deltanet_fast_scan_mode(-1);
  CHECK(ait::get_deltanet_fast_scan_mode() == 1);

  ::setenv("AIT_DN_FAST_SCAN", "0", 1);
  ait::set_deltanet_fast_scan_mode(-1);
  CHECK(ait::get_deltanet_fast_scan_mode() == 0);

  ::setenv("AIT_DN_FAST_SCAN", "2", 1);
  ait::set_deltanet_fast_scan_mode(-1);
  CHECK(ait::get_deltanet_fast_scan_mode() == 2);

  ait::set_deltanet_fast_scan_mode(0);
  CHECK(ait::get_deltanet_fast_scan_mode() == 0);
  ait::set_deltanet_fast_scan_mode(1);
  CHECK(ait::get_deltanet_fast_scan_mode() == 1);
  ait::set_deltanet_fast_scan_mode(99);
  CHECK(ait::get_deltanet_fast_scan_mode() == 2);

  if (had_env) ::setenv("AIT_DN_FAST_SCAN", env_val.c_str(), 1);
  else ::unsetenv("AIT_DN_FAST_SCAN");
  ait::set_deltanet_fast_scan_mode(saved);
}

}  // namespace

int main() {
  test_crc64_ecma();
  test_json_roundtrip();
  test_json_utf8_sanitization();
  test_config_cli_and_vram_budget();
  test_arena_and_pinned_pool();
  test_pack_format_and_safetensors_and_uring();
  test_telemetry_json_schema();
  test_deltanet_fast_scan_atomic_policy();
  std::cout << "[PASS] All ait_core C++20 unit tests passed!\n";
  return 0;
}
