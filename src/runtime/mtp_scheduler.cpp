#include "ait/runtime.h"

#include <algorithm>
#include <atomic>
#include <mutex>

namespace ait::runtime {

struct MtpScheduler::Impl {
  mutable std::mutex mu;
  ModelConfig model_cfg;
  RuntimeConfig rt_cfg;
  uint32_t max_steps = 3;
  uint32_t active_steps = 3;
  uint64_t total_proposed = 0;
  uint64_t total_accepted = 0;
  uint64_t total_rounds = 0;
  uint32_t consecutive_low_rounds = 0;
};

MtpScheduler::MtpScheduler() = default;
MtpScheduler::~MtpScheduler() = default;

Status MtpScheduler::init(const ModelConfig& model_cfg, const RuntimeConfig& rt_cfg) {
  impl_ = std::make_unique<Impl>();
  impl_->model_cfg = model_cfg;
  impl_->rt_cfg = rt_cfg;
  const bool has_mtp_layer = (model_cfg.num_nextn_predict_layers > 0);
  impl_->max_steps = has_mtp_layer ? std::min<uint32_t>(rt_cfg.mtp_steps, 4U) : 0U;
  impl_->active_steps = impl_->max_steps;
  return Status::ok();
}

uint32_t MtpScheduler::active_steps() const {
  if (!impl_) return 0;
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->active_steps;
}

void MtpScheduler::record_acceptance(uint32_t proposed, uint32_t accepted) {
  if (!impl_ || proposed == 0) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  const uint32_t clamped_acc = std::min(accepted, proposed);
  impl_->total_proposed += proposed;
  impl_->total_accepted += clamped_acc;
  impl_->total_rounds += 1;

  // Track acceptance streak; keep configured K active while maintaining exact telemetry stats.
  if (clamped_acc == 0) {
    ++impl_->consecutive_low_rounds;
  } else {
    impl_->consecutive_low_rounds = 0;
  }
}

double MtpScheduler::acceptance_rate() const {
  if (!impl_) return 0.0;
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (impl_->total_proposed == 0) return 0.0;
  return static_cast<double>(impl_->total_accepted) / static_cast<double>(impl_->total_proposed);
}

double MtpScheduler::avg_accepted_tokens() const {
  if (!impl_) return 1.0;
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (impl_->total_rounds == 0) return 1.0;
  // Each verification step accepts 1 guaranteed bonus token from target logits + accepted drafts.
  return 1.0 +
         static_cast<double>(impl_->total_accepted) / static_cast<double>(impl_->total_rounds);
}

}  // namespace ait::runtime
