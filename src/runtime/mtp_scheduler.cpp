#include "ait/runtime.h"

namespace ait::runtime {

// Scaffold stub for @runtime-host (MTP speculative draft & verification coordinator).
struct MtpScheduler::Impl {
  uint32_t steps = 0;
  uint64_t proposed = 0;
  uint64_t accepted = 0;
  uint64_t rounds = 0;
};

MtpScheduler::MtpScheduler() = default;
MtpScheduler::~MtpScheduler() = default;

Status MtpScheduler::init(const ModelConfig&, const RuntimeConfig& rt_cfg) {
  impl_ = std::make_unique<Impl>();
  impl_->steps = rt_cfg.mtp_steps;
  return Status::ok();
}

uint32_t MtpScheduler::active_steps() const { return impl_ ? impl_->steps : 0; }

void MtpScheduler::record_acceptance(uint32_t proposed, uint32_t accepted) {
  if (!impl_) return;
  impl_->proposed += proposed;
  impl_->accepted += accepted;
  impl_->rounds += 1;
}

double MtpScheduler::acceptance_rate() const {
  if (!impl_ || impl_->proposed == 0) return 0.0;
  return static_cast<double>(impl_->accepted) / static_cast<double>(impl_->proposed);
}

double MtpScheduler::avg_accepted_tokens() const {
  if (!impl_ || impl_->rounds == 0) return 1.0;
  return 1.0 + static_cast<double>(impl_->accepted) / static_cast<double>(impl_->rounds);
}

}  // namespace ait::runtime
