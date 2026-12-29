#include "ait/telemetry.h"

namespace ait {

JsonValue optimizations_to_json(const EngineOptimizations& opt) {
  JsonValue j = JsonValue::object();
  j["frspec_available"] = opt.frspec_available;
  j["frspec_enabled"] = opt.frspec_enabled;
  j["draft_vocab_size"] = opt.draft_vocab_size;
  j["suffix_spec"] = opt.suffix_spec;
  j["suffix_burst"] = opt.suffix_burst;
  j["int8_prefill"] = opt.int8_prefill;
  j["deltanet_fast_scan"] = opt.deltanet_fast_scan;
  return j;
}

JsonValue telemetry_to_json(const TelemetrySnapshot& snap) {
  JsonValue root = JsonValue::object();
  root["timestamp_ms"] = snap.timestamp_ms;

  JsonValue eng = JsonValue::object();
  eng["model_id"] = snap.engine.model_id;
  eng["profile"] = snap.engine.profile;
  eng["kv_mode"] = snap.engine.kv_mode;
  eng["engram_mode"] = snap.engine.engram_mode;
  eng["mtp_steps"] = snap.engine.mtp_steps;
  eng["max_context"] = snap.engine.max_context;
  eng["max_batch_size"] = snap.engine.max_batch_size;
  eng["active_batch_size"] = snap.engine.active_batch_size;
  eng["p2p_enabled"] = snap.engine.p2p_enabled;
  eng["transport"] = snap.engine.transport;
  eng["cuda_graph_active"] = snap.engine.cuda_graph_active;
  eng["ready"] = snap.engine.ready;
  eng["uptime_sec"] = snap.engine.uptime_sec;
  eng["active_requests"] = snap.engine.active_requests;
  eng["queued_requests"] = snap.engine.queued_requests;
  eng["total_requests"] = snap.engine.total_requests;
  eng["optimizations"] = optimizations_to_json(snap.engine.optimizations);
  root["engine"] = std::move(eng);

  JsonValue gpus = JsonValue::array();
  for (const auto& g : snap.gpus) {
    JsonValue jg = JsonValue::object();
    jg["id"] = g.id;
    jg["name"] = g.name;
    jg["pci_bus_id"] = g.pci_bus_id;
    jg["temp_c"] = g.temp_c;
    jg["fan_pct"] = g.fan_pct;
    jg["power_w"] = g.power_w;
    jg["power_limit_w"] = g.power_limit_w;
    jg["sm_clock_mhz"] = g.sm_clock_mhz;
    jg["mem_clock_mhz"] = g.mem_clock_mhz;
    jg["gpu_util_pct"] = g.gpu_util_pct;
    jg["mem_util_pct"] = g.mem_util_pct;
    jg["vram_used_mb"] = g.vram_used_mb;
    jg["vram_usable_mb"] = g.vram_usable_mb;
    jg["vram_total_mb"] = g.vram_total_mb;
    jg["pcie_tx_mbps"] = g.pcie_tx_mbps;
    jg["pcie_rx_mbps"] = g.pcie_rx_mbps;
    jg["pstate"] = g.pstate;
    jg["pcie_gen"] = g.pcie_gen;
    jg["pcie_max_gen"] = g.pcie_max_gen;
    jg["pcie_width"] = g.pcie_width;
    JsonValue tr = JsonValue::array();
    for (const auto& r : g.throttle_reasons) tr.push_back(r);
    jg["throttle_reasons"] = std::move(tr);

    JsonValue vb = JsonValue::object();
    vb["moe_mb"] = g.vram_breakdown.moe_mb;
    vb["dense_mb"] = g.vram_breakdown.dense_mb;
    vb["lm_head_mb"] = g.vram_breakdown.lm_head_mb;
    vb["mtp_mb"] = g.vram_breakdown.mtp_mb;
    vb["deltanet_state_mb"] = g.vram_breakdown.deltanet_state_mb;
    vb["qsa_indexer_mb"] = g.vram_breakdown.qsa_indexer_mb;
    vb["hot_kv_mb"] = g.vram_breakdown.hot_kv_mb;
    vb["arena_mb"] = g.vram_breakdown.arena_mb;
    vb["arena_peak_mb"] = g.vram_breakdown.arena_peak_mb;
    jg["vram_breakdown"] = std::move(vb);

    gpus.push_back(std::move(jg));
  }
  root["gpus"] = std::move(gpus);

  JsonValue host = JsonValue::object();
  host["cpu_util_pct"] = snap.host.cpu_util_pct;
  JsonValue cpu_thr = JsonValue::array();
  for (double u : snap.host.cpu_threads_util_pct) cpu_thr.push_back(u);
  host["cpu_threads_util_pct"] = std::move(cpu_thr);
  host["cpu_clock_mhz"] = snap.host.cpu_clock_mhz;
  host["cpu_boost_enabled"] = snap.host.cpu_boost_enabled;
  host["cpu_temp_c"] = snap.host.cpu_temp_c;
  JsonValue la = JsonValue::array();
  for (double x : snap.host.load_avg) la.push_back(x);
  host["load_avg"] = std::move(la);
  host["ram_used_mb"] = snap.host.ram_used_mb;
  host["ram_total_mb"] = snap.host.ram_total_mb;
  host["pinned_ram_mb"] = snap.host.pinned_ram_mb;
  host["swap_used_mb"] = snap.host.swap_used_mb;
  host["swap_total_mb"] = snap.host.swap_total_mb;
  JsonValue rb = JsonValue::object();
  rb["engram_mb"] = snap.host.ram_breakdown.engram_mb;
  rb["embed_mb"] = snap.host.ram_breakdown.embed_mb;
  rb["vit_mb"] = snap.host.ram_breakdown.vit_mb;
  rb["cold_kv_mb"] = snap.host.ram_breakdown.cold_kv_mb;
  rb["radix_l1_mb"] = snap.host.ram_breakdown.radix_l1_mb;
  host["ram_breakdown"] = std::move(rb);
  host["nvme_temp_c"] = snap.host.nvme_temp_c;
  host["nvme_read_mbps"] = snap.host.nvme_read_mbps;
  host["nvme_write_mbps"] = snap.host.nvme_write_mbps;
  host["nvme_iops"] = snap.host.nvme_iops;
  host["nvme_used_gb"] = snap.host.nvme_used_gb;
  host["nvme_total_gb"] = snap.host.nvme_total_gb;
  host["io_uring_hit_rate"] = snap.host.io_uring_hit_rate;
  host["radix_l2_used_gb"] = snap.host.radix_l2_used_gb;
  host["radix_l2_max_gb"] = snap.host.radix_l2_max_gb;
  root["host"] = std::move(host);

  JsonValue inf = JsonValue::object();
  inf["decode_tps"] = snap.inference.decode_tps;
  inf["raw_tps_no_mtp"] = snap.inference.raw_tps_no_mtp;
  inf["aggregate_decode_tps"] = snap.inference.aggregate_decode_tps;
  inf["per_slot_decode_tps"] = snap.inference.per_slot_decode_tps;
  inf["prefill_tps"] = snap.inference.prefill_tps;
  inf["last_ttft_ms"] = snap.inference.last_ttft_ms;
  inf["avg_ttft_ms"] = snap.inference.avg_ttft_ms;
  inf["mtp_accept_rate"] = snap.inference.mtp_accept_rate;
  inf["mtp_avg_accepted_tokens"] = snap.inference.mtp_avg_accepted_tokens;
  inf["mtp_speedup"] = snap.inference.mtp_speedup;
  inf["allreduce_avg_us"] = snap.inference.allreduce_avg_us;
  inf["active_context_len"] = snap.inference.active_context_len;
  inf["total_tokens_generated"] = snap.inference.total_tokens_generated;
  inf["total_prompt_tokens"] = snap.inference.total_prompt_tokens;
  root["inference"] = std::move(inf);

  JsonValue tiers = JsonValue::object();
  tiers["qsa_hot_kv_hit_rate"] = snap.tiers.qsa_hot_kv_hit_rate;
  tiers["qsa_miss_fetch_avg_us"] = snap.tiers.qsa_miss_fetch_avg_us;
  tiers["engram_cache_hit_rate"] = snap.tiers.engram_cache_hit_rate;
  tiers["engram_lookup_avg_us"] = snap.tiers.engram_lookup_avg_us;
  tiers["radix_prefix_hit_rate"] = snap.tiers.radix_prefix_hit_rate;
  tiers["vit_last_encode_ms"] = snap.tiers.vit_last_encode_ms;
  tiers["vit_stream_h2d_ms"] = snap.tiers.vit_stream_h2d_ms;
  root["tiers"] = std::move(tiers);

  return root;
}

std::string telemetry_to_json_string(const TelemetrySnapshot& snap, int indent) {
  return telemetry_to_json(snap).dump(indent);
}

JsonValue benchmark_result_to_json(const BenchmarkResult& res) {
  JsonValue j = JsonValue::object();
  j["run_id"] = res.run_id;
  j["type"] = res.type;
  j["status"] = res.status;
  j["profile"] = res.profile;
  j["progress_pct"] = res.progress_pct;
  j["prompt_len"] = res.prompt_len;
  j["gen_len"] = res.gen_len;
  j["prefix_cache_hit_tokens"] = res.prefix_cache_hit_tokens;
  j["mtp_steps"] = res.mtp_steps;
  j["ttft_ms"] = res.ttft_ms;
  j["prefill_tps"] = res.prefill_tps;
  j["decode_tps"] = res.decode_tps;
  j["raw_tps_no_mtp"] = res.raw_tps_no_mtp;
  j["mtp_accept_rate"] = res.mtp_accept_rate;
  j["peak_vram_gpu0_mb"] = res.peak_vram_gpu0_mb;
  j["peak_vram_gpu1_mb"] = res.peak_vram_gpu1_mb;
  j["qsa_hot_hit_rate"] = res.qsa_hot_hit_rate;
  j["needle_accuracy"] = res.needle_accuracy;
  j["error"] = res.error;
  return j;
}

std::string benchmark_result_to_json_string(const BenchmarkResult& res, int indent) {
  return benchmark_result_to_json(res).dump(indent);
}

}  // namespace ait
