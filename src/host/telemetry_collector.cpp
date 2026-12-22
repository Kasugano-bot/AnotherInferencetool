#include "ait/host.h"

#include <mutex>

namespace ait::host {

// Scaffold stub for @runtime-host (NVML + /proc + engine metrics TelemetryCollector).
struct TelemetryCollector::Impl {
  mutable std::mutex mu;
  TelemetrySnapshot snap;
};

TelemetryCollector::TelemetryCollector() = default;
TelemetryCollector::~TelemetryCollector() { stop(); }

Status TelemetryCollector::start(const ModelConfig& model_cfg, const RuntimeConfig& rt_cfg) {
  impl_ = std::make_unique<Impl>();
  impl_->snap.engine.model_id = model_cfg.hf_repo_id;
  impl_->snap.engine.profile = profile_name(rt_cfg.profile);
  impl_->snap.engine.kv_mode = kv_mode_name(rt_cfg.kv_mode);
  impl_->snap.engine.engram_mode = engram_mode_name(rt_cfg.engram_mode);
  impl_->snap.engine.mtp_steps = rt_cfg.mtp_steps;
  impl_->snap.engine.max_context = rt_cfg.max_context;
  impl_->snap.gpus[0].id = rt_cfg.gpu_ids[0];
  impl_->snap.gpus[1].id = rt_cfg.gpu_ids[1];
  return Status::ok();
}

void TelemetryCollector::stop() { impl_.reset(); }

void TelemetryCollector::update_engine_state(const EngineTelemetry& engine) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->snap.engine = engine;
}

void TelemetryCollector::update_vram_breakdown(int gpu_id, const GpuVramBreakdown& breakdown) {
  if (!impl_ || gpu_id < 0 || gpu_id > 1) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->snap.gpus[static_cast<size_t>(gpu_id)].vram_breakdown = breakdown;
}

void TelemetryCollector::update_ram_breakdown(const HostRamBreakdown& breakdown) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->snap.host.ram_breakdown = breakdown;
}

void TelemetryCollector::update_inference_metrics(const InferenceTelemetry& inf) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->snap.inference = inf;
}

void TelemetryCollector::update_tier_metrics(const TierTelemetry& tiers) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->snap.tiers = tiers;
}

TelemetrySnapshot TelemetryCollector::snapshot() const {
  if (!impl_) return TelemetrySnapshot{};
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->snap;
}

}  // namespace ait::host
