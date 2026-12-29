#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <vector>

namespace ait::runtime {

struct SuffixDraftConfig {
  static constexpr int32_t kMaxGraphDraft = 15;  // Max CUDA-Graph decode draft (M = 16)
  static constexpr int32_t kMaxBurstDraft = 63;  // Max Tensor-Core burst verify draft (M = 64)

  bool enabled = true;
  bool enable_burst = true;           // Allow high-order TC burst verify K=31/63 (M=32/64)
  int32_t min_draft = 2;              // Minimum draft length K to trigger (M = K + 1 >= 3)
  int32_t max_draft = 63;             // Hard cap on K_suf (1..63; clamped to 15 if !enable_burst)
  int32_t min_match_tier1 = 5;        // Cold-start min match len in active slot (4 allowed if multi-hit consensus or hot streak)
  int32_t min_match_tier2 = 5;        // Cold-start min match len in shared session corpus
  float max_spec_factor = 1.50f;      // ArcticInference adaptive K <= floor(max_spec_factor * match_len)
  float min_confidence = 0.65f;       // Min step-0 continuation vote share
  int32_t long_boost_min_match = 12;  // Min match len + hot streak required to cross M>8 split cliff to K=15 (M=16)
  int32_t long_boost_min_streak = 6;  // Prev suffix accepted drafts required before boosting K=7 -> K=15
  int32_t burst32_min_match = 12;     // Dual-3060 calibrated: M=24..32 FP16-TC (~24.5ms) <= M=16 graph (25.4ms)!
  int32_t burst32_min_streak = 6;     // Verified K=7 streak (>=6/7 >=85%) skips redundant 25.4ms K=15 rung -> K=20..31!
  int32_t burst64_min_match = 24;     // Min exact match len required to escalate K=24..31 -> K=63 (M=64)
  int32_t burst64_min_streak = 18;    // Prev burst accepted drafts required before K=63 (M=64, ~30-32ms)
  float burst_min_accept_rate = 0.85f;  // Sustained previous-step accept ratio required to enter/stay in burst
  bool snap_to_graph_buckets = true;  // Snap K<=19 to CUDA-Graph buckets {2,4,7,15}; K>=20 uses dynamic eager TC burst
  size_t shared_corpus_capacity = 1ULL << 20;  // 1,048,576 tokens (~24 MiB RAM, 0 GPU VRAM)
};

struct SuffixDraftResult {
  std::vector<int32_t> tokens;  // Empty => no strong suffix match (fall back to GPU MTP)
  int32_t match_len = 0;        // Longest exact suffix match length
  int32_t agree_count = 0;      // Number of occurrences agreeing on first drafted token
  float confidence = 0.0f;      // Weighted continuation agreement at step 0
  uint8_t tier = 0;             // 0 = none, 1 = per-slot active sequence, 2 = shared corpus
  double lookup_us = 0.0;       // Wall-clock CPU lookup time in microseconds
};

struct SuffixSlotFeedback {
  int32_t last_accepted_drafts = 0;  // Accepted draft tokens on last suffix step (streak hysteresis)
  int32_t last_proposed_drafts = 0;  // Proposed draft tokens on last suffix step (accept-ratio check)
  int32_t fail_streak = 0;           // Consecutive low-yield suffix attempts (anti-thrashing cooldown)
  int32_t burst_streak = 0;          // Consecutive >=85% high-accept suffix steps
};

struct SuffixTelemetry {
  uint64_t queries = 0;
  uint64_t hits = 0;
  uint64_t tier1_hits = 0;
  uint64_t tier2_hits = 0;
  uint64_t burst_hits = 0;
  uint64_t proposed_tokens = 0;
  uint64_t accepted_tokens = 0;
  uint64_t burst_proposed_tokens = 0;
  uint64_t burst_accepted_tokens = 0;
  double lookup_us_sum = 0.0;

  double hit_rate() const {
    return queries ? static_cast<double>(hits) / static_cast<double>(queries) : 0.0;
  }
  double accept_rate() const {
    return proposed_tokens
               ? static_cast<double>(accepted_tokens) / static_cast<double>(proposed_tokens)
               : 0.0;
  }
  double avg_lookup_us() const {
    return queries ? lookup_us_sum / static_cast<double>(queries) : 0.0;
  }
};

// Tier-1 Per-Slot Active Sequence Suffix Index:
//   - O(1) incremental append (up to 256K tokens)
//   - O(k) exact rollback via truncate(new_len)
//   - O(1) reset via generation-stamped hash buckets (zero memset on clear!)
//   - < 10 us typical lookup on Ryzen 7 5700X
class SlotSuffixIndex {
 public:
  static constexpr size_t kBucketCount = 1ULL << 16;  // 65,536 buckets (512 KiB; fits in L2/L3)
  static constexpr size_t kBucketMask = kBucketCount - 1;
  static constexpr int32_t kMaxChainScan = 64;
  static constexpr int32_t kMaxMatchLen = 128;

  SlotSuffixIndex() = default;

  void clear();
  void reserve(size_t n);
  void append(int32_t token);
  void append_batch(const int32_t* tokens, size_t count);
  void truncate(size_t new_len);

  size_t size() const noexcept { return tokens_.size(); }
  bool empty() const noexcept { return tokens_.empty(); }
  const std::vector<int32_t>& tokens() const noexcept { return tokens_; }

  struct Candidate {
    int32_t pos = -1;
    int32_t match_len = 0;
    int32_t rank = 0;
  };

  // Find up to kMaxChainScan recent exact >=3-gram matches for the tail of `ctx[0..ctx_len)`.
  // Returns longest match length (0 if none).
  int32_t find_matches(const int32_t* ctx,
                       size_t ctx_len,
                       std::vector<Candidate>& out_cands) const;

 private:
  struct Bucket {
    int32_t head = -1;
    uint32_t gen = 0;
  };

  void ensure_buckets();

  std::vector<int32_t> tokens_;
  std::vector<int32_t> prev_;
  std::vector<uint64_t> hash3_;
  std::vector<Bucket> buckets_;
  uint32_t gen_ = 1;
};

// Tier-2 Shared Bounded Session Corpus:
//   - Power-of-2 ring buffer (default 1M tokens ~= 24 MiB RAM, 0 GPU VRAM)
//   - O(1) implicit LRU ring eviction (zero delete/rehash pauses)
//   - Strict per-document boundary tags (matches & continuations never bleed across docs)
//   - Reader/writer lock (zero contention on hot decode path)
class SharedSuffixCorpus {
 public:
  static constexpr int32_t kMaxChainScan = 64;
  static constexpr int32_t kMaxMatchLen = 128;

  explicit SharedSuffixCorpus(size_t capacity = 1ULL << 20);

  void reset(size_t capacity);
  void clear();
  void ingest_document(const int32_t* tokens, size_t count);

  size_t capacity() const noexcept { return cap_; }
  int64_t total_ingested() const;

  struct Candidate {
    int64_t pos = -1;
    uint32_t doc_id = 0;
    int32_t match_len = 0;
    int32_t rank = 0;
  };

  // Thread-safe lookup of recent exact >=3-gram matches for `ctx[0..ctx_len)`.
  // Also copies the winning continuation slices under the shared lock so callers
  // never race with concurrent ingestion.
  bool query_draft(const int32_t* ctx,
                   size_t ctx_len,
                   int32_t max_draft,
                   int32_t min_match_len,
                   bool allow_consensus_minus1,
                   float max_spec_factor,
                   int32_t min_draft,
                   const int32_t* stop_ids,
                   size_t num_stop_ids,
                   SuffixDraftResult& out) const;

 private:
  bool is_live_locked(int64_t pos) const noexcept;

  size_t cap_ = 0;
  size_t mask_ = 0;
  size_t bucket_mask_ = 0;
  int64_t write_pos_ = 0;
  uint32_t next_doc_id_ = 1;

  std::vector<int32_t> ring_tok_;
  std::vector<uint64_t> ring_hash3_;
  std::vector<int64_t> ring_pos_;
  std::vector<int64_t> ring_prev_;
  std::vector<uint32_t> ring_doc_;
  std::vector<int64_t> buckets_;
  mutable std::shared_mutex mu_;
};

// Two-tier CPU SuffixDecoding Drafter Coordinator (ArcticInference style).
class SuffixDrafter {
 public:
  explicit SuffixDrafter(const SuffixDraftConfig& cfg = SuffixDraftConfig{});

  void configure(const SuffixDraftConfig& cfg);
  const SuffixDraftConfig& config() const noexcept { return cfg_; }
  void set_runtime_toggles(bool enabled, bool enable_burst) noexcept;
  bool runtime_enabled() const noexcept { return enabled_atomic_.load(std::memory_order_acquire); }
  bool runtime_burst_enabled() const noexcept {
    return burst_atomic_.load(std::memory_order_acquire);
  }

  // Snap draft length K into Dual-3060 discrete verify buckets {2, 4, 7, 15, 31, 63}
  // (M = K + 1 in {3, 5, 8, 16} via CUDA Graph decode; M in {32, 64} via DeviceArena TC burst).
  static int32_t snap_draft_length(int32_t raw_k, int32_t max_allowed_k, bool snap_buckets);

  // Query Tier-1 (slot) + Tier-2 (shared corpus) and return a calibrated linear draft.
  // Returns result with empty `tokens` when no high-confidence match exists (fall back to GPU MTP).
  SuffixDraftResult draft(const SlotSuffixIndex& slot_index,
                          const int32_t* ctx,
                          size_t ctx_len,
                          int32_t max_draft_override,
                          const SuffixSlotFeedback& feedback,
                          const int32_t* stop_ids = nullptr,
                          size_t num_stop_ids = 0);

  void ingest_completed_sequence(const int32_t* tokens, size_t count);
  void record_outcome(uint32_t proposed, uint32_t accepted, SuffixSlotFeedback& feedback);
  void clear_corpus();

  SuffixTelemetry telemetry() const;
  const SharedSuffixCorpus& corpus() const noexcept { return corpus_; }

 private:
  SuffixDraftConfig cfg_;
  int32_t configured_max_draft_ = SuffixDraftConfig::kMaxBurstDraft;
  std::atomic<bool> enabled_atomic_{true};
  std::atomic<bool> burst_atomic_{true};
  SharedSuffixCorpus corpus_;

  mutable std::shared_mutex stats_mu_;
  SuffixTelemetry stats_;
};

}  // namespace ait::runtime
