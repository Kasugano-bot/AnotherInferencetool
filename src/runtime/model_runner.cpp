#include "ait/runtime.h"

namespace ait::runtime {

// Scaffold stub for @runtime-host (Dual RTX 3060 Qwen4-35B-A3B ModelRunner).
struct ModelRunner::Impl {
  ModelConfig model_cfg;
  RuntimeConfig rt_cfg;
  bool ready = false;
};

ModelRunner::ModelRunner() = default;
ModelRunner::~ModelRunner() { shutdown(); }

Status ModelRunner::init(const RuntimeConfig& rt_cfg, host::TelemetryCollector*) {
  impl_ = std::make_unique<Impl>();
  impl_->rt_cfg = rt_cfg;
  impl_->model_cfg.ensure_default_layer_types();
  impl_->ready = false;
  return Status::ok();
}

void ModelRunner::shutdown() { impl_.reset(); }

Status ModelRunner::switch_profile(Profile, KvMode, EngramMode, uint32_t, double&) {
  return Status::error("ModelRunner::switch_profile not yet implemented (owned by @runtime-host)");
}

Status ModelRunner::generate(const GenerationRequest&, const TokenCallback&) {
  return Status::error("ModelRunner::generate not yet implemented (owned by @runtime-host)");
}

Status ModelRunner::run_benchmark(const BenchmarkRequest&, BenchmarkResult&) {
  return Status::error("ModelRunner::run_benchmark not yet implemented (owned by @runtime-host)");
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
