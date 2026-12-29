#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "ait/json.h"

namespace ait {

struct GpuVramBreakdown {
  double moe_mb = 0.0;
  double dense_mb = 0.0;
  double lm_head_mb = 0.0;
  double mtp_mb = 0.0;
  double deltanet_state_mb = 0.0;
  double qsa_indexer_mb = 0.0;
  double hot_kv_mb = 0.0;
  double arena_mb = 0.0;
  double arena_peak_mb = 0.0;
};

struct GpuTelemetry {
  int32_t id = 0;
  std::string name = "NVIDIA GeForce RTX 3060";
  std::string pci_bus_id;
  double temp_c = 0.0;
  double fan_pct = 0.0;
  double power_w = 0.0;
  double power_limit_w = 170.0;
  uint32_t sm_clock_mhz = 0;
  uint32_t mem_clock_mhz = 0;
  double gpu_util_pct = 0.0;
  double mem_util_pct = 0.0;
  double vram_used_mb = 0.0;
  double vram_usable_mb = 11930.0;  // 11.65 GiB verified usable VRAM on RTX 3060 12 GB
  double vram_total_mb = 12288.0;   // 12.00 GiB nominal VRAM
  double pcie_tx_mbps = 0.0;
  double pcie_rx_mbps = 0.0;
  std::string pstate = "P0";
  uint32_t pcie_gen = 4;
  uint32_t pcie_max_gen = 4;
  uint32_t pcie_width = 8;
  std::vector<std::string> throttle_reasons;
  GpuVramBreakdown vram_breakdown;
};

struct HostRamBreakdown {
  double engram_mb = 0.0;
  double embed_mb = 0.0;
  double vit_mb = 0.0;
  double cold_kv_mb = 0.0;
  double radix_l1_mb = 0.0;
  // Optional live L2 NVMe radix cache usage (>=0 updates HostTelemetry::radix_l2_used_gb).
  double radix_l2_used_gb = -1.0;
};

struct HostTelemetry {
  double cpu_util_pct = 0.0;
  std::vector<double> cpu_threads_util_pct;  // 16 logical threads on Ryzen 7 5700X
  double cpu_clock_mhz = 0.0;
  bool cpu_boost_enabled = false;
  double cpu_temp_c = 0.0;
  std::array<double, 3> load_avg = {0.0, 0.0, 0.0};
  double ram_used_mb = 0.0;
  double ram_total_mb = 65536.0;
  double pinned_ram_mb = 0.0;
  double swap_used_mb = 0.0;
  double swap_total_mb = 0.0;
  HostRamBreakdown ram_breakdown;
  double nvme_temp_c = 0.0;
  double nvme_read_mbps = 0.0;
  double nvme_write_mbps = 0.0;
  double nvme_iops = 0.0;
  double nvme_used_gb = 0.0;
  double nvme_total_gb = 1000.0;
  double io_uring_hit_rate = 0.0;
  double radix_l2_used_gb = 0.0;
  double radix_l2_max_gb = 256.0;
};

struct EngineOptimizations {
  bool frspec_available = false;
  bool frspec_enabled = false;
  uint32_t draft_vocab_size = 0;
  bool suffix_spec = true;
  bool suffix_burst = true;
  bool int8_prefill = true;
  bool deltanet_fast_scan = true;
};

struct EngineTelemetry {
  std::string model_id = "Qwen/Qwen4-35B-A3B";
  std::string profile = "speed";        // "speed" | "fidelity"
  std::string kv_mode = "fp4-vram";     // "fp4-vram" | "fp8-tiered" | "fp8-vram" | "bf16-tiered" | "fwht4-vram" | "fwht-k4v3-vram"
  std::string engram_mode = "ram-fp8";  // "ram-fp8" | "nvme-bf16" | "disabled"
  uint32_t mtp_steps = 3;
  uint32_t max_context = 262144;
  uint32_t max_batch_size = 16;    // Max concurrent continuous-batching slots (1..16)
  uint32_t active_batch_size = 0;  // Active slots currently running in parallel (0..max_batch_size)
  bool p2p_enabled = false;
  std::string transport = "pinned_wc";  // "p2p" | "pinned_wc"
  bool cuda_graph_active = false;
  bool ready = false;
  double uptime_sec = 0.0;
  uint32_t active_requests = 0;
  uint32_t queued_requests = 0;
  uint64_t total_requests = 0;
  EngineOptimizations optimizations;
};

struct InferenceTelemetry {
  double decode_tps = 0.0;
  double raw_tps_no_mtp = 0.0;
  double aggregate_decode_tps = 0.0;  // Aggregate decode throughput across all active slots (tok/s)
  double per_slot_decode_tps = 0.0;   // Per-slot decode throughput (tok/s per active conversation)
  double prefill_tps = 0.0;
  double last_ttft_ms = 0.0;
  double avg_ttft_ms = 0.0;
  double mtp_accept_rate = 0.0;          // 0.0 - 1.0
  double mtp_avg_accepted_tokens = 1.0;  // 1.0 - (K+1)
  double mtp_speedup = 1.0;
  double allreduce_avg_us = 0.0;
  uint32_t active_context_len = 0;
  uint64_t total_tokens_generated = 0;
  uint64_t total_prompt_tokens = 0;
};

struct TierTelemetry {
  double qsa_hot_kv_hit_rate = 1.0;     // 0.0 - 1.0
  double qsa_miss_fetch_avg_us = 0.0;
  double engram_cache_hit_rate = 1.0;   // 0.0 - 1.0
  double engram_lookup_avg_us = 0.0;
  double radix_prefix_hit_rate = 0.0;   // 0.0 - 1.0
  double vit_last_encode_ms = 0.0;
  double vit_stream_h2d_ms = 0.0;
};

struct TelemetrySnapshot {
  int64_t timestamp_ms = 0;
  EngineTelemetry engine;
  std::array<GpuTelemetry, 2> gpus;
  HostTelemetry host;
  InferenceTelemetry inference;
  TierTelemetry tiers;
};

struct BenchmarkRequest {
  std::string type = "decode";  // "decode" | "prefill" | "needle_256k" | "vision" | "microbench"
  uint32_t prompt_len = 2048;
  uint32_t gen_len = 256;
  std::string profile = "";     // Optional override; empty uses current active profile
  uint32_t mtp_steps = 3;
};

struct BenchmarkResult {
  std::string run_id;
  std::string type;
  std::string status = "pending";  // "pending" | "running" | "completed" | "cancelled" | "failed"
  std::string profile;
  double progress_pct = 0.0;
  uint32_t prompt_len = 0;
  uint32_t gen_len = 0;
  uint32_t prefix_cache_hit_tokens = 0;
  uint32_t mtp_steps = 0;
  double ttft_ms = 0.0;
  double prefill_tps = 0.0;
  double decode_tps = 0.0;
  double raw_tps_no_mtp = 0.0;
  double mtp_accept_rate = 0.0;
  double peak_vram_gpu0_mb = 0.0;
  double peak_vram_gpu1_mb = 0.0;
  double qsa_hot_hit_rate = 0.0;
  double needle_accuracy = 0.0;  // Populated for needle_256k
  std::string error;
};

// Exact canonical JSON serializers shared by server & unit tests (see docs/TELEMETRY_API.md).
JsonValue optimizations_to_json(const EngineOptimizations& opt);
JsonValue telemetry_to_json(const TelemetrySnapshot& snap);
std::string telemetry_to_json_string(const TelemetrySnapshot& snap, int indent = -1);

JsonValue benchmark_result_to_json(const BenchmarkResult& res);
std::string benchmark_result_to_json_string(const BenchmarkResult& res, int indent = -1);

}  // namespace ait
