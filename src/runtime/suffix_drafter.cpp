#include "suffix_drafter.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <mutex>

namespace ait::runtime {

namespace {

inline uint64_t hash_trigram(int32_t a, int32_t b, int32_t c) noexcept {
  uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL;
  h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL;
  h = (h ^ (h >> 30)) * 0x94d049bb133111ebULL;
  h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x517cc1b727220a95ULL;
  h ^= (h >> 27);
  h *= 0x9e3779b97f4a7c15ULL;
  return h ^ (h >> 31);
}

inline size_t round_down_pow2(size_t n) noexcept {
  if (n < 64) return 0;
  size_t p = 64;
  while (p <= (n >> 1)) p <<= 1;
  return p;
}

inline bool is_stop_tok(int32_t tok, const int32_t* stop_ids, size_t num_stop_ids) noexcept {
  if (!stop_ids || num_stop_ids == 0) return false;
  for (size_t i = 0; i < num_stop_ids; ++i) {
    if (stop_ids[i] == tok) return true;
  }
  return false;
}

inline float min_conf_for_match(int32_t mlen, float base_min_conf) noexcept {
  if (mlen >= 6) return std::min(base_min_conf, 0.50f);
  if (mlen == 5) return std::min(base_min_conf, 0.55f);
  if (mlen == 4) return base_min_conf;
  return std::max(base_min_conf, 0.75f);
}

struct TokenVote {
  int32_t token = 0;
  float weight = 0.0f;
  int32_t count = 0;
};

template <typename NextTokenFn>
bool build_consensus_draft(const std::vector<std::pair<int32_t, float>>& initial_cands,
                           int32_t best_mlen,
                           int32_t min_match_len,
                           bool allow_consensus_minus1,
                           float base_min_conf,
                           float max_spec_factor,
                           int32_t min_draft,
                           int32_t max_draft,
                           const int32_t* stop_ids,
                           size_t num_stop_ids,
                           NextTokenFn&& next_token_fn,
                           std::vector<int32_t>& out_tokens,
                           int32_t& out_agree0,
                           float& out_conf0) {
  out_tokens.clear();
  out_agree0 = 0;
  out_conf0 = 0.0f;
  if (initial_cands.empty() || max_draft < min_draft || best_mlen < 3) return false;

  const int32_t k_target = std::clamp<int32_t>(
      static_cast<int32_t>(std::floor(max_spec_factor * static_cast<float>(best_mlen))),
      min_draft, max_draft);

  // Stack-allocated active candidate index list (<= 64 entries => zero heap allocation!)
  std::array<int32_t, 64> active_idx{};
  std::array<float, 64> active_w{};
  size_t active_n = std::min<size_t>(initial_cands.size(), active_idx.size());
  for (size_t i = 0; i < active_n; ++i) {
    active_idx[i] = initial_cands[i].first;
    active_w[i] = initial_cands[i].second;
  }

  std::array<TokenVote, 64> votes{};
  out_tokens.reserve(static_cast<size_t>(k_target));

  for (int32_t step = 0; step < k_target && active_n > 0; ++step) {
    size_t num_votes = 0;
    float total_w = 0.0f;
    for (size_t i = 0; i < active_n; ++i) {
      int32_t tok = -1;
      if (!next_token_fn(active_idx[i], step, out_tokens, tok)) continue;
      total_w += active_w[i];
      bool found = false;
      for (size_t v = 0; v < num_votes; ++v) {
        if (votes[v].token == tok) {
          votes[v].weight += active_w[i];
          votes[v].count += 1;
          found = true;
          break;
        }
      }
      if (!found && num_votes < votes.size()) {
        votes[num_votes++] = TokenVote{tok, active_w[i], 1};
      }
    }

    if (num_votes == 0 || total_w <= 0.0f) break;

    size_t best_v = 0;
    for (size_t v = 1; v < num_votes; ++v) {
      if (votes[v].weight > votes[best_v].weight ||
          (votes[v].weight == votes[best_v].weight && votes[v].count > votes[best_v].count)) {
        best_v = v;
      }
    }

    const int32_t chosen = votes[best_v].token;
    const float conf = votes[best_v].weight / total_w;
    const int32_t agree = votes[best_v].count;

    if (step == 0) {
      out_agree0 = agree;
      out_conf0 = conf;
      const float req_conf = min_conf_for_match(best_mlen, base_min_conf);
      const bool normal_ok = (best_mlen >= min_match_len && conf >= req_conf);
      const bool consensus_ok = (allow_consensus_minus1 && best_mlen == min_match_len - 1 &&
                                 best_mlen >= 3 && agree >= 2 && conf >= 0.75f);
      if (!normal_ok && !consensus_ok) {
        return false;
      }
    } else if (num_votes > 1 && conf < 0.45f && step >= min_draft) {
      // Branching continuation with low agreement -> stop drafting here instead of wasting rows.
      break;
    }

    out_tokens.push_back(chosen);
    if (is_stop_tok(chosen, stop_ids, num_stop_ids)) {
      break;
    }

    // Narrow active candidates to those matching `chosen` at this step.
    size_t next_n = 0;
    for (size_t i = 0; i < active_n; ++i) {
      int32_t tok = -1;
      if (next_token_fn(active_idx[i], step, out_tokens, tok) && tok == chosen) {
        active_idx[next_n] = active_idx[i];
        active_w[next_n] = active_w[i];
        ++next_n;
      }
    }
    active_n = next_n;
  }

  return static_cast<int32_t>(out_tokens.size()) >= min_draft;
}

}  // namespace

// ===========================================================================
// Tier-1: SlotSuffixIndex
// ===========================================================================

void SlotSuffixIndex::ensure_buckets() {
  if (buckets_.empty()) {
    buckets_.resize(kBucketCount);
    gen_ = 1;
  }
}

void SlotSuffixIndex::clear() {
  tokens_.clear();
  prev_.clear();
  hash3_.clear();
  if (!buckets_.empty()) {
    ++gen_;
    if (gen_ == 0) {
      for (auto& b : buckets_) {
        b.head = -1;
        b.gen = 0;
      }
      gen_ = 1;
    }
  }
}

void SlotSuffixIndex::reserve(size_t n) {
  tokens_.reserve(n);
  prev_.reserve(n);
  hash3_.reserve(n);
}

void SlotSuffixIndex::append(int32_t token) {
  ensure_buckets();
  const int32_t pos = static_cast<int32_t>(tokens_.size());
  tokens_.push_back(token);
  if (pos >= 2) {
    const uint64_t h = hash_trigram(tokens_[static_cast<size_t>(pos - 2)],
                                    tokens_[static_cast<size_t>(pos - 1)], token);
    hash3_.push_back(h);
    auto& b = buckets_[static_cast<size_t>(h) & kBucketMask];
    const int32_t old_head = (b.gen == gen_) ? b.head : -1;
    prev_.push_back(old_head);
    b.head = pos;
    b.gen = gen_;
  } else {
    hash3_.push_back(0);
    prev_.push_back(-1);
  }
}

void SlotSuffixIndex::append_batch(const int32_t* tokens, size_t count) {
  if (!tokens || count == 0) return;
  ensure_buckets();
  const size_t need = tokens_.size() + count;
  if (need > tokens_.capacity()) {
    reserve(need);
  }
  for (size_t i = 0; i < count; ++i) {
    append(tokens[i]);
  }
}

void SlotSuffixIndex::truncate(size_t new_len) {
  if (new_len >= tokens_.size()) return;
  if (new_len == 0) {
    clear();
    return;
  }
  // Unlink in strictly reverse order so every popped entry is guaranteed to be its bucket head!
  for (size_t pos = tokens_.size(); pos > new_len; --pos) {
    const size_t i = pos - 1;
    if (i >= 2 && !buckets_.empty()) {
      auto& b = buckets_[static_cast<size_t>(hash3_[i]) & kBucketMask];
      if (b.gen == gen_ && b.head == static_cast<int32_t>(i)) {
        b.head = prev_[i];
      }
    }
  }
  tokens_.resize(new_len);
  prev_.resize(new_len);
  hash3_.resize(new_len);
}

int32_t SlotSuffixIndex::find_matches(const int32_t* ctx,
                                      size_t ctx_len,
                                      std::vector<Candidate>& out_cands) const {
  out_cands.clear();
  if (!ctx || ctx_len < 3 || tokens_.size() < 4 || buckets_.empty()) return 0;

  const int32_t t2 = ctx[ctx_len - 3];
  const int32_t t1 = ctx[ctx_len - 2];
  const int32_t t0 = ctx[ctx_len - 1];
  const uint64_t h3 = hash_trigram(t2, t1, t0);
  const auto& b = buckets_[static_cast<size_t>(h3) & kBucketMask];
  if (b.gen != gen_ || b.head < 2) return 0;

  const int32_t n_tok = static_cast<int32_t>(tokens_.size());
  const int32_t q_len = static_cast<int32_t>(ctx_len);
  int32_t best_mlen = 0;
  int32_t scanned = 0;
  int32_t rank = 0;

  for (int32_t p = b.head; p >= 2 && scanned < kMaxChainScan; p = prev_[static_cast<size_t>(p)]) {
    ++scanned;
    // Require at least 1 token following `p` (skip exact tail p == n_tok - 1).
    if (p >= n_tok - 1) continue;
    if (hash3_[static_cast<size_t>(p)] != h3) continue;
    if (tokens_[static_cast<size_t>(p)] != t0 || tokens_[static_cast<size_t>(p - 1)] != t1 ||
        tokens_[static_cast<size_t>(p - 2)] != t2) {
      continue;
    }

    int32_t mlen = 3;
    const int32_t max_ext = std::min<int32_t>(kMaxMatchLen, std::min<int32_t>(p + 1, q_len));
    while (mlen < max_ext &&
           tokens_[static_cast<size_t>(p - mlen)] == ctx[static_cast<size_t>(q_len - 1 - mlen)]) {
      ++mlen;
    }
    best_mlen = std::max(best_mlen, mlen);
    out_cands.push_back(Candidate{p, mlen, rank++});
  }
  return best_mlen;
}

// ===========================================================================
// Tier-2: SharedSuffixCorpus
// ===========================================================================

SharedSuffixCorpus::SharedSuffixCorpus(size_t capacity) { reset(capacity); }

void SharedSuffixCorpus::reset(size_t capacity) {
  std::unique_lock<std::shared_mutex> lock(mu_);
  cap_ = round_down_pow2(capacity);
  mask_ = (cap_ > 0) ? (cap_ - 1) : 0;
  const size_t num_buckets = (cap_ > 0) ? std::min<size_t>(cap_, 1ULL << 19) : 0;
  bucket_mask_ = (num_buckets > 0) ? (num_buckets - 1) : 0;
  write_pos_ = 0;
  next_doc_id_ = 1;
  ring_tok_.assign(cap_, 0);
  ring_hash3_.assign(cap_, 0);
  ring_pos_.assign(cap_, -1);
  ring_prev_.assign(cap_, -1);
  ring_doc_.assign(cap_, 0);
  buckets_.assign(num_buckets, -1);
}

void SharedSuffixCorpus::clear() {
  std::unique_lock<std::shared_mutex> lock(mu_);
  write_pos_ = 0;
  next_doc_id_ = 1;
  std::fill(ring_pos_.begin(), ring_pos_.end(), -1);
  std::fill(ring_prev_.begin(), ring_prev_.end(), -1);
  std::fill(ring_doc_.begin(), ring_doc_.end(), 0);
  std::fill(buckets_.begin(), buckets_.end(), -1);
}

int64_t SharedSuffixCorpus::total_ingested() const {
  std::shared_lock<std::shared_mutex> lock(mu_);
  return write_pos_;
}

bool SharedSuffixCorpus::is_live_locked(int64_t pos) const noexcept {
  if (pos < 0 || cap_ == 0) return false;
  if (pos < write_pos_ - static_cast<int64_t>(cap_)) return false;
  return ring_pos_[static_cast<size_t>(pos) & mask_] == pos;
}

void SharedSuffixCorpus::ingest_document(const int32_t* tokens, size_t count) {
  if (!tokens || count < 4 || cap_ == 0) return;
  std::unique_lock<std::shared_mutex> lock(mu_);
  const uint32_t doc_id = next_doc_id_++;
  if (next_doc_id_ == 0) next_doc_id_ = 1;

  // If a single document exceeds capacity, ingest only its most recent `cap_` tokens.
  const size_t start = (count > cap_) ? (count - cap_) : 0;
  for (size_t i = start; i < count; ++i) {
    const int64_t pos = write_pos_++;
    const size_t slot = static_cast<size_t>(pos) & mask_;
    ring_tok_[slot] = tokens[i];
    ring_pos_[slot] = pos;
    ring_doc_[slot] = doc_id;
    if (i >= start + 2) {
      const uint64_t h = hash_trigram(tokens[i - 2], tokens[i - 1], tokens[i]);
      ring_hash3_[slot] = h;
      const size_t b = static_cast<size_t>(h) & bucket_mask_;
      const int64_t old_head = buckets_[b];
      ring_prev_[slot] = is_live_locked(old_head) ? old_head : -1;
      buckets_[b] = pos;
    } else {
      ring_hash3_[slot] = 0;
      ring_prev_[slot] = -1;
    }
  }
}

bool SharedSuffixCorpus::query_draft(const int32_t* ctx,
                                     size_t ctx_len,
                                     int32_t max_draft,
                                     int32_t min_match_len,
                                     bool allow_consensus_minus1,
                                     float max_spec_factor,
                                     int32_t min_draft,
                                     const int32_t* stop_ids,
                                     size_t num_stop_ids,
                                     SuffixDraftResult& out) const {
  if (!ctx || ctx_len < 3 || cap_ == 0 || max_draft < min_draft) return false;
  std::shared_lock<std::shared_mutex> lock(mu_);
  if (write_pos_ < 4) return false;

  const int32_t t2 = ctx[ctx_len - 3];
  const int32_t t1 = ctx[ctx_len - 2];
  const int32_t t0 = ctx[ctx_len - 1];
  const uint64_t h3 = hash_trigram(t2, t1, t0);
  int64_t p = buckets_[static_cast<size_t>(h3) & bucket_mask_];
  if (!is_live_locked(p)) return false;

  std::vector<Candidate> cands;
  cands.reserve(16);
  const int32_t q_len = static_cast<int32_t>(ctx_len);
  int32_t best_mlen = 0;
  int32_t scanned = 0;
  int32_t rank = 0;

  while (is_live_locked(p) && scanned < kMaxChainScan) {
    ++scanned;
    const size_t s0 = static_cast<size_t>(p) & mask_;
    const int64_t next_p = ring_prev_[s0];
    if (ring_hash3_[s0] == h3 && is_live_locked(p - 2) && is_live_locked(p + 1)) {
      const uint32_t doc = ring_doc_[s0];
      const size_t s1 = static_cast<size_t>(p - 1) & mask_;
      const size_t s2 = static_cast<size_t>(p - 2) & mask_;
      const size_t sn = static_cast<size_t>(p + 1) & mask_;
      if (ring_doc_[s1] == doc && ring_doc_[s2] == doc && ring_doc_[sn] == doc &&
          ring_tok_[s0] == t0 && ring_tok_[s1] == t1 && ring_tok_[s2] == t2) {
        int32_t mlen = 3;
        const int32_t max_ext = std::min<int32_t>(kMaxMatchLen, q_len);
        while (mlen < max_ext && is_live_locked(p - mlen)) {
          const size_t sm = static_cast<size_t>(p - mlen) & mask_;
          if (ring_doc_[sm] != doc ||
              ring_tok_[sm] != ctx[static_cast<size_t>(q_len - 1 - mlen)]) {
            break;
          }
          ++mlen;
        }
        best_mlen = std::max(best_mlen, mlen);
        cands.push_back(Candidate{p, doc, mlen, rank++});
      }
    }
    p = next_p;
  }

  if (cands.empty() || best_mlen < std::max<int32_t>(3, min_match_len - 1)) return false;

  const int32_t floor_mlen = (best_mlen >= 6) ? (best_mlen - 1) : best_mlen;
  std::vector<std::pair<int32_t, float>> weighted;
  weighted.reserve(cands.size());
  for (size_t i = 0; i < cands.size(); ++i) {
    if (cands[i].match_len < floor_mlen) continue;
    const float w = static_cast<float>(cands[i].match_len * cands[i].match_len) *
                    (1.0f + 0.25f / (1.0f + static_cast<float>(cands[i].rank)));
    weighted.emplace_back(static_cast<int32_t>(i), w);
  }

  int32_t agree0 = 0;
  float conf0 = 0.0f;
  std::vector<int32_t> drafted;
  const bool ok = build_consensus_draft(
      weighted, best_mlen, min_match_len, allow_consensus_minus1, 0.65f, max_spec_factor,
      min_draft, max_draft, stop_ids, num_stop_ids,
      [&](int32_t cand_idx, int32_t step, const std::vector<int32_t>&, int32_t& tok_out) -> bool {
        const auto& c = cands[static_cast<size_t>(cand_idx)];
        const int64_t tp = c.pos + 1 + step;
        if (!is_live_locked(tp)) return false;
        const size_t sl = static_cast<size_t>(tp) & mask_;
        if (ring_doc_[sl] != c.doc_id) return false;
        tok_out = ring_tok_[sl];
        return true;
      },
      drafted, agree0, conf0);

  if (!ok) return false;
  out.tokens = std::move(drafted);
  out.match_len = best_mlen;
  out.agree_count = agree0;
  out.confidence = conf0;
  out.tier = 2;
  return true;
}

// ===========================================================================
// Two-tier Coordinator: SuffixDrafter
// ===========================================================================

SuffixDrafter::SuffixDrafter(const SuffixDraftConfig& cfg)
    : cfg_(cfg), corpus_(cfg.shared_corpus_capacity) {
  configure(cfg);
}

void SuffixDrafter::configure(const SuffixDraftConfig& cfg) {
  cfg_ = cfg;
  const int32_t hard_cap =
      cfg_.enable_burst ? SuffixDraftConfig::kMaxBurstDraft : SuffixDraftConfig::kMaxGraphDraft;
  cfg_.min_draft = std::clamp<int32_t>(cfg_.min_draft, 1, SuffixDraftConfig::kMaxGraphDraft);
  configured_max_draft_ =
      std::clamp<int32_t>(cfg.max_draft, cfg_.min_draft, SuffixDraftConfig::kMaxBurstDraft);
  cfg_.max_draft = std::clamp<int32_t>(configured_max_draft_, cfg_.min_draft, hard_cap);
  cfg_.burst_min_accept_rate = std::clamp<float>(cfg_.burst_min_accept_rate, 0.50f, 1.0f);
  enabled_atomic_.store(cfg_.enabled, std::memory_order_release);
  burst_atomic_.store(cfg_.enable_burst, std::memory_order_release);
  if (corpus_.capacity() != round_down_pow2(cfg_.shared_corpus_capacity)) {
    corpus_.reset(cfg_.shared_corpus_capacity);
  }
}

void SuffixDrafter::set_runtime_toggles(bool enabled, bool enable_burst) noexcept {
  enabled_atomic_.store(enabled, std::memory_order_release);
  burst_atomic_.store(enable_burst, std::memory_order_release);
}

int32_t SuffixDrafter::snap_draft_length(int32_t raw_k, int32_t max_allowed_k, bool snap_buckets) {
  const int32_t k = std::min(raw_k, max_allowed_k);
  if (k <= 0) return 0;
  if (!snap_buckets) return k;
  // Dual-3060 physics & VRAM guard:
  //   - M=3 (K=2) and M=5 (K=4) are ALREADY captured by baseline MTP (0 MiB extra VRAM).
  //   - M=8 (K=7, 14.3ms -> 552 tok/s) and M=16 (K=15, 25.4ms -> 630 tok/s) are the ONLY
  //     2 extra decode graph buckets (strictly snap K <= 19 to {2,4,7,15} -> 0 extra graphs!).
  //   - K >= 20 (M=21..64) uses the dynamic DeviceArena FP16-TC prefill/grouped-MoE path
  //     (0 CUDA Graphs, 0 permanent VRAM, ~24.5ms @ M=32, ~30-32ms @ M=64!), so pass exact K
  //     through unchanged (never wastefully truncate K=55->31 near EOF/stop or K=24->15!).
  if (k >= 20) return k;
  if (k >= 15) return 15;
  if (k >= 7) return 7;
  if (k >= 4) return 4;
  if (k >= 2) return 2;
  return 0;
}

SuffixDraftResult SuffixDrafter::draft(const SlotSuffixIndex& slot_index,
                                       const int32_t* ctx,
                                       size_t ctx_len,
                                       int32_t max_draft_override,
                                       const SuffixSlotFeedback& feedback,
                                       const int32_t* stop_ids,
                                       size_t num_stop_ids) {
  SuffixDraftResult res;
  const bool enabled_now = enabled_atomic_.load(std::memory_order_acquire);
  if (!enabled_now || !ctx || ctx_len < 3) return res;

  const bool burst_now = burst_atomic_.load(std::memory_order_acquire);
  const int32_t hard_cap =
      burst_now ? SuffixDraftConfig::kMaxBurstDraft : SuffixDraftConfig::kMaxGraphDraft;
  const int32_t max_k = std::min<int32_t>(std::min<int32_t>(configured_max_draft_, hard_cap),
                                          max_draft_override);
  if (max_k < cfg_.min_draft) return res;

  const auto t0 = std::chrono::steady_clock::now();

  // Hysteresis & anti-thrashing thresholds:
  // - Hot streak (prev suffix accepted >= 3 tokens): relax min_match slightly to stay in groove.
  // - Zero/low-accept fail_streak >= 1: raise bar cleanly so diverging spans don't thrash.
  // - Burst Verify (K=20..63, M=21..64): requires an ALREADY verified verbatim streak with
  //   sustained >= burst_min_accept_rate (default 85%), dropping back immediately on any break!
  const int32_t cooldown = std::min<int32_t>(feedback.fail_streak, 2);
  const bool hot_streak = (feedback.fail_streak == 0 && feedback.last_accepted_drafts >= 3);
  const float last_acc_rate =
      (feedback.last_proposed_drafts > 0)
          ? (static_cast<float>(feedback.last_accepted_drafts) /
             static_cast<float>(feedback.last_proposed_drafts))
          : 1.0f;
  const bool sustained_high_acc =
      (feedback.fail_streak == 0 && last_acc_rate + 1e-4f >= cfg_.burst_min_accept_rate);
  const bool allow_long_boost =
      (feedback.fail_streak == 0 && feedback.last_accepted_drafts >= cfg_.long_boost_min_streak);
  const bool allow_burst32 =
      (burst_now && max_k >= 20 && sustained_high_acc &&
       feedback.last_accepted_drafts >= cfg_.burst32_min_streak);
  const bool allow_burst64 =
      (burst_now && max_k >= 32 && sustained_high_acc &&
       feedback.last_accepted_drafts >= cfg_.burst64_min_streak);
  const float eff_spec_factor = allow_burst64
                                    ? std::max(cfg_.max_spec_factor, 2.25f)
                                    : (allow_burst32
                                           ? std::max(cfg_.max_spec_factor, 2.00f)
                                           : (hot_streak ? std::max(cfg_.max_spec_factor, 1.75f)
                                                         : cfg_.max_spec_factor));
  const int32_t eff_min_t1 = hot_streak ? std::max<int32_t>(3, cfg_.min_match_tier1 - 1)
                                        : (cfg_.min_match_tier1 + cooldown);
  const int32_t eff_min_t2 = cfg_.min_match_tier2 + cooldown;

  // Dual-3060 physics-calibrated adaptive ladder:
  //   - Cold-start 5-token match probes safely at K=4 (M=5 = 10.8ms < MTP K=4's 13.7ms!).
  //   - Longer matches (mlen >= 6) or hot streaks scale immediately to K=7 (M=8 = 14.3ms -> 552 tok/s).
  //   - Verified verbatim streaks escalate (skipping redundant 25.4ms K=15 when burst is enabled!):
  //       mlen >= 12 & prev_acc >= 6  & acc >= 85% -> K=20..31 (M=21..32 FP16-TC burst, ~24.5ms!)
  //       mlen >= 24 & prev_acc >= 18 & acc >= 85% -> K=32..63 (M=33..64 FP16-TC burst, ~30-32ms!)
  //     (When burst is disabled, falls back cleanly to K=15 [M=16 graph].)
  auto cap_for_match = [&](int32_t mlen) -> int32_t {
    if (!cfg_.snap_to_graph_buckets) return max_k;
    if (allow_burst64 && mlen >= cfg_.burst64_min_match && max_k >= 32) {
      return std::min<int32_t>(max_k, 63);
    }
    if (allow_burst32 && mlen >= cfg_.burst32_min_match && max_k >= 20) {
      return std::min<int32_t>(max_k, 31);
    }
    if (allow_long_boost && mlen >= cfg_.long_boost_min_match && max_k >= 15) {
      return std::min<int32_t>(max_k, 15);
    }
    if (!hot_streak && mlen <= 5) {
      return std::min<int32_t>(max_k, 4);
    }
    return std::min<int32_t>(max_k, 7);
  };

  // 1. Tier-1: Active slot sequence lookup (zero-lock, L2/L3 hot)
  std::vector<SlotSuffixIndex::Candidate> t1_cands;
  const int32_t t1_best_mlen = slot_index.find_matches(ctx, ctx_len, t1_cands);

  SuffixDraftResult t1_res;
  bool t1_ok = false;
  if (t1_best_mlen >= std::max<int32_t>(3, eff_min_t1 - 1) && !t1_cands.empty()) {
    const int32_t t1_max_k = cap_for_match(t1_best_mlen);
    const int32_t floor_mlen = (t1_best_mlen >= 6) ? (t1_best_mlen - 1) : t1_best_mlen;
    std::vector<std::pair<int32_t, float>> weighted;
    weighted.reserve(t1_cands.size());
    for (size_t i = 0; i < t1_cands.size(); ++i) {
      if (t1_cands[i].match_len < floor_mlen) continue;
      const float w = static_cast<float>(t1_cands[i].match_len * t1_cands[i].match_len) *
                      (1.0f + 0.25f / (1.0f + static_cast<float>(t1_cands[i].rank)));
      weighted.emplace_back(static_cast<int32_t>(i), w);
    }

    const auto& slot_toks = slot_index.tokens();
    const int32_t n_slot = static_cast<int32_t>(slot_toks.size());
    int32_t agree0 = 0;
    float conf0 = 0.0f;
    std::vector<int32_t> drafted;
    t1_ok = build_consensus_draft(
        weighted, t1_best_mlen, eff_min_t1, /*allow_consensus_minus1=*/(cooldown == 0),
        cfg_.min_confidence, eff_spec_factor, cfg_.min_draft, t1_max_k, stop_ids, num_stop_ids,
        [&](int32_t cand_idx, int32_t step, const std::vector<int32_t>& so_far,
            int32_t& tok_out) -> bool {
          const int32_t idx = t1_cands[static_cast<size_t>(cand_idx)].pos + 1 + step;
          if (idx < n_slot) {
            tok_out = slot_toks[static_cast<size_t>(idx)];
            return true;
          }
          // Periodic pattern continuation (e.g. repeating lines/delimiters)
          const int32_t d_idx = idx - n_slot;
          if (d_idx >= 0 && d_idx < static_cast<int32_t>(so_far.size())) {
            tok_out = so_far[static_cast<size_t>(d_idx)];
            return true;
          }
          return false;
        },
        drafted, agree0, conf0);
    if (t1_ok) {
      t1_res.tokens = std::move(drafted);
      t1_res.match_len = t1_best_mlen;
      t1_res.agree_count = agree0;
      t1_res.confidence = conf0;
      t1_res.tier = 1;
    }
  }

  // 2. Tier-2: Shared session corpus lookup (skip when Tier-1 already has a long >=8-tok match!).
  //    Keep Tier-2 strictly within the bit-exact match_solo=true CUDA-Graph envelope (K <= 15):
  //    cross-request prose matches carry razor-thin natural-language ties where Tensor-Core MMA
  //    reduction order can flip a greedy token, whereas Tier-1 in-context copy/edit tokens are
  //    overwhelmingly sharp and escalate freely into K=20..63 FP16-TC burst!
  SuffixDraftResult t2_res;
  bool t2_ok = false;
  if ((!t1_ok || t1_res.match_len < 8) && corpus_.capacity() > 0) {
    const int32_t t2_hard = std::min<int32_t>(max_k, SuffixDraftConfig::kMaxGraphDraft);
    const int32_t t2_max_k = (allow_long_boost && t2_hard >= 15) ? t2_hard
                                                                 : std::min<int32_t>(t2_hard, 7);
    const float t2_spec_factor =
        hot_streak ? std::max(cfg_.max_spec_factor, 1.75f) : cfg_.max_spec_factor;
    t2_ok = corpus_.query_draft(ctx, ctx_len, t2_max_k, eff_min_t2,
                                /*allow_consensus_minus1=*/(cooldown == 0), t2_spec_factor,
                                cfg_.min_draft, stop_ids, num_stop_ids, t2_res);
    if (t2_ok && cfg_.snap_to_graph_buckets) {
      const int32_t cap = std::min<int32_t>(cap_for_match(t2_res.match_len), t2_hard);
      if (static_cast<int32_t>(t2_res.tokens.size()) > cap) {
        t2_res.tokens.resize(static_cast<size_t>(cap));
      }
    }
  }

  // Prefer Tier-1 (in-context) unless Tier-2 has a strictly longer match by >= 2 tokens!
  if (t1_ok && (!t2_ok || t1_res.match_len + 1 >= t2_res.match_len)) {
    res = std::move(t1_res);
  } else if (t2_ok) {
    res = std::move(t2_res);
  }

  // Snap draft length cleanly to Dual-3060 verify buckets (avoid uncaptured eager M=7,9,10,13,14!)
  if (!res.tokens.empty()) {
    const int32_t snapped = snap_draft_length(static_cast<int32_t>(res.tokens.size()), max_k,
                                              cfg_.snap_to_graph_buckets);
    if (snapped < cfg_.min_draft) {
      res.tokens.clear();
      res.tier = 0;
    } else if (snapped < static_cast<int32_t>(res.tokens.size())) {
      res.tokens.resize(static_cast<size_t>(snapped));
    }
  }

  const double elapsed_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  res.lookup_us = elapsed_us;

  {
    std::unique_lock<std::shared_mutex> lock(stats_mu_);
    stats_.queries += 1;
    stats_.lookup_us_sum += elapsed_us;
    if (!res.tokens.empty()) {
      stats_.hits += 1;
      if (res.tier == 1) stats_.tier1_hits += 1;
      else if (res.tier == 2) stats_.tier2_hits += 1;
      if (static_cast<int32_t>(res.tokens.size()) > SuffixDraftConfig::kMaxGraphDraft) {
        stats_.burst_hits += 1;
      }
    }
  }
  return res;
}

void SuffixDrafter::ingest_completed_sequence(const int32_t* tokens, size_t count) {
  if (!enabled_atomic_.load(std::memory_order_acquire) || !tokens || count < 4) return;
  corpus_.ingest_document(tokens, count);
}

void SuffixDrafter::record_outcome(uint32_t proposed,
                                   uint32_t accepted,
                                   SuffixSlotFeedback& feedback) {
  if (proposed == 0) return;
  const uint32_t clamped = std::min(accepted, proposed);
  feedback.last_proposed_drafts = static_cast<int32_t>(proposed);
  feedback.last_accepted_drafts = static_cast<int32_t>(clamped);
  const float acc_rate = static_cast<float>(clamped) / static_cast<float>(proposed);
  // Treat 0 accepted OR <= 1 accepted on a >= 4-token draft (<25% yield) as a false trigger
  // so noisy 5-token boilerplate matches in novel code immediately cool down instead of thrashing!
  if (clamped == 0 || (proposed >= 4 && clamped <= 1)) {
    feedback.fail_streak = std::min<int32_t>(feedback.fail_streak + 1, 4);
    feedback.burst_streak = 0;
  } else {
    feedback.fail_streak = 0;
    if (acc_rate + 1e-4f >= cfg_.burst_min_accept_rate && clamped >= 4) {
      feedback.burst_streak = std::min<int32_t>(feedback.burst_streak + 1, 16);
    } else {
      feedback.burst_streak = 0;
    }
  }
  std::unique_lock<std::shared_mutex> lock(stats_mu_);
  stats_.proposed_tokens += proposed;
  stats_.accepted_tokens += clamped;
  if (static_cast<int32_t>(proposed) > SuffixDraftConfig::kMaxGraphDraft) {
    stats_.burst_proposed_tokens += proposed;
    stats_.burst_accepted_tokens += clamped;
  }
}

void SuffixDrafter::clear_corpus() { corpus_.clear(); }

SuffixTelemetry SuffixDrafter::telemetry() const {
  std::shared_lock<std::shared_mutex> lock(stats_mu_);
  return stats_;
}

}  // namespace ait::runtime
