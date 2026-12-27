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

uint32_t MtpScheduler::choose_adaptive_solo_k(uint32_t base_k,
                                              uint32_t decode_steps,
                                              double ema_acc,
                                              bool allow_boost_k5,
                                              double draft_ms,
                                              double verify_ms) {
  if (base_k == 0U) return 0U;
  uint32_t k = std::min<uint32_t>(base_k, 4U);
  // On two 3060s the extra draft passes cost more than the accepted tokens
  // for ordinary greedy text. Start at two and expand on predictable spans.
  // Keep stochastic scheduling stable because changing K consumes different RNG draws.
  if (!allow_boost_k5) {
    if (k <= 1U) return k;
    if (decode_steps < 6 || draft_ms <= 0 || verify_ms <= 0) {
      return ema_acc < 0.87 ? 2U : k;
    }
    // Compare expected tokens per millisecond at depths 1, 2 and the
    // configured maximum. Each later draft requires all earlier ones to pass.
    // The small-M target GEMVs also grow with each extra verification row.
    const double marginal = draft_ms + 0.10 * verify_ms;
    const double p = std::clamp(ema_acc, 0.0, 1.0);
    const double rate1 = (1.0 + p) / (verify_ms + marginal);
    const double rate2 = (1.0 + p + p*p) / (verify_ms + 2 * marginal);
    if (rate1 > 1.08 * rate2) return 1U;
    if (k == 2 || p < 0.80) return 2U;
    const double extra = p*p*p * (k == 4 ? 1.0 + p : 1.0);
    const double rate_max = (1.0 + p + p*p + extra) / (verify_ms + k * marginal);
    return rate_max > 1.04 * rate2 ? k : 2U;
  }
  if (allow_boost_k5 && base_k >= 4U && decode_steps >= 6U && ema_acc >= 0.78) {
    return 5U;
  }
  if (decode_steps >= 8U && ema_acc < 0.42) {
    return std::min<uint32_t>(k, 2U);
  }
  return k;
}

uint32_t MtpScheduler::choose_batched_k(uint32_t min_slot_k, int32_t batch_size,
                                        bool contains_greedy) {
  if (min_slot_k == 0U || batch_size < 2 || batch_size > 4) return 0U;
  // Six or more verification rows switch the HC and W8 projections to
  // tensor cores. Keep greedy streams on the same path as solo verification.
  if (contains_greedy) return batch_size == 2 ? 1U : 0U;
  if (batch_size == 2) return std::min<uint32_t>(min_slot_k, 3U);  // M <= 8
  return std::min<uint32_t>(min_slot_k, 2U);                       // B=3 -> M<=9, B=4 -> M<=12
}

}  // namespace ait::runtime
