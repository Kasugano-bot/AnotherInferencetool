#include "ait/host.h"
#include "engram_ext.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define AIT_ENGRAM_AVX2 1
#endif

#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

namespace ait::host {

namespace {

inline int64_t euclid_mod(int64_t a, int64_t b) {
  int64_t r = a % b;
  return (r < 0) ? (r + b) : r;
}

inline uint16_t float_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  // Round-to-nearest-even for BF16
  if ((u & 0x7F800000U) == 0x7F800000U) {
    // NaN / Inf
    if ((u & 0x007FFFFFU) != 0) u |= 0x00400000U;
    return static_cast<uint16_t>(u >> 16);
  }
  const uint32_t rounding_bias = 0x00007FFFU + ((u >> 16) & 1U);
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float fp16_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
  const uint32_t exp = (h >> 10) & 0x1FU;
  const uint32_t mant = h & 0x03FFU;
  uint32_t f_bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      f_bits = sign;
    } else {
      // Subnormal FP16
      float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    f_bits = sign | 0x7F800000U | (mant << 13);
  } else {
    f_bits = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f_bits, sizeof(out));
  return out;
}

inline float bf16_to_float(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

// Build OCP FP8-E4M3FN lookup table (256 entries -> float).
std::array<float, 256> make_fp8_e4m3_lut() {
  std::array<float, 256> lut{};
  for (int i = 0; i < 256; ++i) {
    const uint8_t b = static_cast<uint8_t>(i);
    const bool neg = (b & 0x80U) != 0;
    const int exp = (b >> 3) & 0x0F;
    const int mant = b & 0x07;
    float val = 0.0f;
    if (exp == 15 && mant == 7) {
      val = 0.0f;  // NaN in E4M3FN -> clamp safely to 0
    } else if (exp == 0) {
      val = std::ldexp(static_cast<float>(mant), -9);  // 2^-6 * (mant / 8)
    } else {
      val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
    }
    lut[static_cast<size_t>(i)] = neg ? -val : val;
  }
  return lut;
}

#if defined(AIT_ENGRAM_AVX2)
// E4M3FN has exponent bias 7. Placing its magnitude in half bits 7..13
// gives bias 15, so multiply by 2^8 to recover the exact value, including
// subnormals. Clamp 0x7f to zero before restoring the sign, as in the LUT.
// Match the scalar ties-to-even rounding when packing BF16 lanes.
// Leave non-finite scales or products that could overflow to float_to_bf16.
__attribute__((target("avx2,f16c")))
void unpack_fp8_head(const uint8_t* src, float scale, uint16_t* dst) {
  const auto mul = _mm256_set1_ps(scale);
  const auto bias = _mm256_set1_epi32(0x7fff);
  const auto one = _mm256_set1_epi32(1);
  for (int d = 0; d < 128; d += 16) {
    __m256i rounded[2];
    for (int h = 0; h < 2; ++h) {
      const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + d + 8 * h));
      const auto b = _mm_cvtepu8_epi16(bytes);
      const auto sign = _mm_slli_epi16(_mm_and_si128(b, _mm_set1_epi16(128)), 8);
      const auto mag = _mm_and_si128(b, _mm_set1_epi16(127));
      const auto clipped = _mm_andnot_si128(_mm_cmpeq_epi16(mag, _mm_set1_epi16(127)), mag);
      const auto bits16 = _mm_or_si128(sign, _mm_slli_epi16(clipped, 7));
      const auto values = _mm256_mul_ps(_mm256_cvtph_ps(bits16), _mm256_set1_ps(256.f));
      const auto bits = _mm256_castps_si256(_mm256_mul_ps(values, mul));
      const auto lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), one);
      rounded[h] = _mm256_srli_epi32(_mm256_add_epi32(bits, _mm256_add_epi32(bias, lsb)), 16);
    }
    const auto words = _mm256_packus_epi32(rounded[0], rounded[1]);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + d),
                        _mm256_permute4x64_epi64(words, _MM_SHUFFLE(3, 1, 2, 0)));
  }
}
#endif

std::string join_path(const std::string& dir, const std::string& file) {
  if (dir.empty()) return file;
  if (dir.back() == '/') return dir + file;
  return dir + "/" + file;
}

// Compute exact 16-head PLE/Engram row IDs for a single query position `pos` inside
// `context_tokens[0..total_len)` matching Qwen4MoeTextNGramEmbedding.forward().
inline void compute_qwen4_engram_rows(const ModelConfig& cfg,
                                      int32_t t0,
                                      int32_t prev1,
                                      int32_t prev2,
                                      uint64_t* out_rows_16) {
  const int32_t eos = cfg.eos_token_id;
  // Exact _shift_right_ignore_eos semantics across EOS boundaries:
  // If prev1 == eos, segment reset occurred at pos-1, so both shift-1 and shift-2 clamp to eos.
  const int64_t s0 = static_cast<int64_t>(t0);
  const int64_t s1 = (prev1 == eos) ? static_cast<int64_t>(eos) : static_cast<int64_t>(prev1);
  const int64_t s2 = (prev1 == eos || prev2 == eos) ? static_cast<int64_t>(eos)
                                                    : static_cast<int64_t>(prev2);

  const uint64_t m0 = static_cast<uint64_t>(cfg.engram_layer_multipliers[0]);
  const uint64_t m1 = static_cast<uint64_t>(cfg.engram_layer_multipliers[1]);
  const uint64_t m2 = static_cast<uint64_t>(cfg.engram_layer_multipliers[2]);

  const uint64_t term0 = static_cast<uint64_t>(s0) * m0;
  const uint64_t term1 = static_cast<uint64_t>(s1) * m1;
  const uint64_t term2 = static_cast<uint64_t>(s2) * m2;

  const int64_t mix2 = static_cast<int64_t>(term0 ^ term1);
  const int64_t mix3 = static_cast<int64_t>((term0 ^ term1) ^ term2);

  // Heads 0..7: bigram (n=2); Heads 8..15: trigram (n=3)
  for (int h = 0; h < 8; ++h) {
    const int64_t mod = euclid_mod(mix2, cfg.engram_heads_vocab_sizes[static_cast<size_t>(h)]);
    out_rows_16[h] = static_cast<uint64_t>(mod + cfg.engram_heads_offsets[static_cast<size_t>(h)]);
  }
  for (int h = 8; h < 16; ++h) {
    const int64_t mod = euclid_mod(mix3, cfg.engram_heads_vocab_sizes[static_cast<size_t>(h)]);
    out_rows_16[h] = static_cast<uint64_t>(mod + cfg.engram_heads_offsets[static_cast<size_t>(h)]);
  }
}

// 4096-byte page LRU cache for NVMe BF16 mode (16 rows of 256B per page).
// Allocates page storage in 4 MiB chunks lazily so unit tests use tiny RAM while
// production smoothly scales up to rt_cfg.engram_ram_cache_bytes (14 GiB).
class PageLruCache {
 public:
  static constexpr size_t kPageBytes = 4096;
  static constexpr size_t kPagesPerSlab = 1024;  // 4 MiB per slab

  PageLruCache() = default;
  ~PageLruCache() { clear(); }

  void init(uint64_t max_bytes) {
    clear();
    max_pages_ = std::max<size_t>(64, static_cast<size_t>(max_bytes / kPageBytes));
  }

  void clear() {
    map_.clear();
    lru_.clear();
    for (uint8_t* slab : slabs_) {
      IoUringReader::free_aligned(slab);
    }
    slabs_.clear();
    next_slab_page_ = kPagesPerSlab;
    cached_pages_ = 0;
  }

  const uint8_t* get(uint64_t page_idx) {
    auto it = map_.find(page_idx);
    if (it == map_.end()) return nullptr;
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->data;
  }

  uint8_t* insert_or_get(uint64_t page_idx, const uint8_t* page_data) {
    auto it = map_.find(page_idx);
    if (it != map_.end()) {
      std::memcpy(it->second->data, page_data, kPageBytes);
      lru_.splice(lru_.begin(), lru_, it->second);
      return it->second->data;
    }

    uint8_t* slot = nullptr;
    if (cached_pages_ < max_pages_) {
      slot = alloc_page_slot();
    }
    if (!slot) {
      // Evict LRU tail and reuse its backing 4KB slot.
      auto tail = std::prev(lru_.end());
      slot = tail->data;
      map_.erase(tail->page_idx);
      lru_.erase(tail);
      --cached_pages_;
    }

    std::memcpy(slot, page_data, kPageBytes);
    lru_.push_front(Entry{page_idx, slot});
    map_[page_idx] = lru_.begin();
    ++cached_pages_;
    return slot;
  }

  uint64_t used_bytes() const { return static_cast<uint64_t>(cached_pages_) * kPageBytes; }

 private:
  struct Entry {
    uint64_t page_idx = 0;
    uint8_t* data = nullptr;
  };

  uint8_t* alloc_page_slot() {
    if (next_slab_page_ >= kPagesPerSlab) {
      void* p = IoUringReader::alloc_aligned(kPagesPerSlab * kPageBytes, kPageBytes);
      if (!p) return nullptr;
      slabs_.push_back(static_cast<uint8_t*>(p));
      next_slab_page_ = 0;
    }
    uint8_t* ptr = slabs_.back() + (next_slab_page_ * kPageBytes);
    ++next_slab_page_;
    return ptr;
  }

  size_t max_pages_ = 0;
  size_t cached_pages_ = 0;
  std::vector<uint8_t*> slabs_;
  size_t next_slab_page_ = kPagesPerSlab;
  std::list<Entry> lru_;
  std::unordered_map<uint64_t, std::list<Entry>::iterator> map_;
};

}  // namespace

struct EngramTableState {
  struct Job {
    uint64_t ticket = 0;
    std::vector<int32_t> window_tokens;  // Sequential mode: [t_{start-2}, t_{start-1}, t_start, ...]
    std::vector<EngramBatchedTokenWindow> batched_windows;  // Non-empty for independent B-slot decode!
    int32_t num_query_tokens = 0;
    void* pinned_out_bf16 = nullptr;
  };

  ModelConfig model_cfg;
  RuntimeConfig rt_cfg;
  EngramMode mode = EngramMode::Disabled;
  std::array<float, 256> fp8_lut = make_fp8_e4m3_lut();
#if defined(AIT_ENGRAM_AVX2)
  const bool vector_fp8 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
#endif

  // Tier-1 RAM FP8 storage
  MmapShard fp8_shard;
  const uint8_t* fp8_table_ptr = nullptr;
  const uint8_t* fp8_scales_ptr = nullptr;
  DType fp8_scales_dtype = DType::FP16;
  bool fp8_mlocked = false;
  uint64_t table_num_rows = 0;
  uint64_t ram_bytes = 0;

  // Tier-2 NVMe BF16 storage
  IoUringReader uring;
  int nvme_fd = -1;
  bool nvme_o_direct = false;
  uint64_t nvme_table_file_offset = kPackPageAlignment;
  PageLruCache page_cache;
  uint8_t* io_scratch = nullptr;
  size_t io_scratch_pages = 0;

  // A ticket covers every row of one caller's staging buffer. RAM lookups
  // can be split between workers, but the NVMe LRU and ring have one owner.
  struct Completion {
    int pending = 0;
    Status status = Status::ok();
  };
  std::mutex queue_mu;
  std::condition_variable queue_cv;
  std::condition_variable done_cv;
  std::deque<Job> jobs;
  std::unordered_map<uint64_t, Completion> tickets;
  uint64_t next_ticket = 1;
  bool stop_worker = false;
  std::vector<std::thread> workers;

  // Telemetry stats
  mutable std::mutex stats_mu;
  uint64_t total_lookups = 0;
  uint64_t ram_cache_hits = 0;
  uint64_t nvme_reads = 0;
  double total_lookup_us = 0.0;

  ~EngramTableState() { stop(); }

  void start_worker() {
    stop_worker = false;
    unsigned count = 1;
    if (mode == EngramMode::RamFp8) {
      count = std::clamp(std::thread::hardware_concurrency() / 4U, 1U, 4U);
      if (const char* s = std::getenv("AIT_ENGRAM_THREADS");
          s && s[0] >= '1' && s[0] <= '4' && !s[1]) count = s[0] - '0';
    }
    for (unsigned i = 0; i < count; ++i) workers.emplace_back([this]() { worker_loop(); });
  }

  uint64_t submit(Job job) {
    // Small decode batches stay intact. For prefill each slice owns a
    // disjoint output range and carries the two tokens before its first row.
    const int32_t n = job.num_query_tokens;
    const int parts = job.batched_windows.empty()
                          ? std::clamp(n / 128, 1, static_cast<int>(workers.size())) : 1;
    uint64_t ticket;
    {
      std::lock_guard<std::mutex> lock(queue_mu);
      ticket = next_ticket++;
      tickets[ticket].pending = parts;
      if (parts == 1) {
        job.ticket = ticket;
        jobs.push_back(std::move(job));
      } else {
        for (int i = 0; i < parts; ++i) {
          const int begin = static_cast<int>(int64_t(n) * i / parts);
          const int end = static_cast<int>(int64_t(n) * (i + 1) / parts);
          auto& slice = jobs.emplace_back();
          slice.ticket = ticket;
          slice.num_query_tokens = end - begin;
          slice.window_tokens.assign(job.window_tokens.begin() + begin,
                                     job.window_tokens.begin() + end + 2);
          slice.pinned_out_bf16 = static_cast<uint16_t*>(job.pinned_out_bf16) +
                                  static_cast<size_t>(begin) * model_cfg.engram_embed_dim;
        }
      }
    }
    if (parts == 1) queue_cv.notify_one();
    else queue_cv.notify_all();
    return ticket;
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(queue_mu);
      stop_worker = true;
    }
    queue_cv.notify_all();
    for (auto& worker : workers) if (worker.joinable()) worker.join();
    workers.clear();
    if (io_scratch) {
      IoUringReader::free_aligned(io_scratch);
      io_scratch = nullptr;
      io_scratch_pages = 0;
    }
    if (nvme_fd >= 0) {
      IoUringReader::close_file(nvme_fd);
      nvme_fd = -1;
    }
    uring.shutdown();
    page_cache.clear();
    if (fp8_mlocked && fp8_shard.is_open()) {
#if defined(__linux__) || defined(__APPLE__)
      ::munlock(fp8_shard.base_ptr(), fp8_shard.file_size());
#endif
      fp8_mlocked = false;
    }
    fp8_shard.close();
  }

  void ensure_io_scratch(size_t pages_needed) {
    if (pages_needed <= io_scratch_pages) return;
    if (io_scratch) IoUringReader::free_aligned(io_scratch);
    const size_t alloc_pages = std::max<size_t>(pages_needed, 64);
    io_scratch = static_cast<uint8_t*>(
        IoUringReader::alloc_aligned(alloc_pages * PageLruCache::kPageBytes, 4096));
    io_scratch_pages = io_scratch ? alloc_pages : 0;
  }

  float read_scale(uint64_t row_id) const {
    if (!fp8_scales_ptr) return 1.0f;
    if (fp8_scales_dtype == DType::FP16) {
      uint16_t h = 0;
      std::memcpy(&h, fp8_scales_ptr + row_id * 2, 2);
      return fp16_to_float(h);
    } else if (fp8_scales_dtype == DType::BF16) {
      uint16_t b = 0;
      std::memcpy(&b, fp8_scales_ptr + row_id * 2, 2);
      return bf16_to_float(b);
    } else if (fp8_scales_dtype == DType::FP32) {
      float f = 1.0f;
      std::memcpy(&f, fp8_scales_ptr + row_id * 4, 4);
      return f;
    }
    return 1.0f;
  }

  Status execute_job(const Job& job, const EngramBatchedTokenWindow* borrowed = nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    auto* out = static_cast<uint16_t*>(job.pinned_out_bf16);
    const int32_t n_toks = job.num_query_tokens;
    const int32_t head_dim = model_cfg.engram_head_dim;   // 128
    const int32_t num_heads = model_cfg.engram_num_heads;  // 16
    const int32_t embed_dim = model_cfg.engram_embed_dim;  // 2048

    if (!out || n_toks <= 0) return Status::ok();

    if (mode == EngramMode::Disabled || (mode == EngramMode::RamFp8 && !fp8_table_ptr) ||
        (mode == EngramMode::NvmeBf16 && nvme_fd < 0)) {
      std::memset(out, 0, static_cast<size_t>(n_toks) * static_cast<size_t>(embed_dim) * 2);
      return Status::ok();
    }

    uint64_t job_hits = 0;
    uint64_t job_nvme_reads = 0;
    const auto* windows = borrowed ? borrowed :
        (job.batched_windows.empty() ? nullptr : job.batched_windows.data());

    auto get_triplet = [&](int32_t q, int32_t& prev2, int32_t& prev1, int32_t& cur) {
      if (windows) {
        const auto& w = windows[q];
        prev2 = w.prev2;
        prev1 = w.prev1;
        cur = w.cur;
      } else {
        prev2 = job.window_tokens[static_cast<size_t>(q)];
        prev1 = job.window_tokens[static_cast<size_t>(q + 1)];
        cur = job.window_tokens[static_cast<size_t>(q + 2)];
      }
    };

    if (mode == EngramMode::RamFp8) {
      for (int32_t q = 0; q < n_toks; ++q) {
        int32_t prev2 = 0, prev1 = 0, cur = 0;
        get_triplet(q, prev2, prev1, cur);
        uint64_t rows[16];
        compute_qwen4_engram_rows(model_cfg, cur, prev1, prev2, rows);

        uint16_t* tok_dst = out + static_cast<size_t>(q) * static_cast<size_t>(embed_dim);
        // Fetch the independent heads before decoding any one of them. The
        // table and per-row scales live in different, widely scattered pages.
        for (int h = 0; h < num_heads; ++h) {
          auto& row = rows[h];
          if (table_num_rows > 0 && row >= table_num_rows) row %= table_num_rows;
#if defined(__GNUC__) || defined(__clang__)
          const auto* src = fp8_table_ptr + row * static_cast<uint64_t>(head_dim);
          __builtin_prefetch(src, 0, 1);
          if (head_dim > 64) __builtin_prefetch(src + 64, 0, 1);
          if (fp8_scales_ptr) {
            const size_t stride = (fp8_scales_dtype == DType::FP32) ? 4 : 2;
            __builtin_prefetch(fp8_scales_ptr + row * stride, 0, 1);
          }
#endif
        }
        for (int h = 0; h < num_heads; ++h) {
          const uint64_t row = rows[h];
          const uint8_t* src_row = fp8_table_ptr + row * static_cast<uint64_t>(head_dim);
          const float scale = read_scale(row);
          uint16_t* dst_head = tok_dst + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
#if defined(AIT_ENGRAM_AVX2)
          if (vector_fp8 && head_dim == 128 && std::fabs(scale) <= 0x1p110f) {
            unpack_fp8_head(src_row, scale, dst_head);
          } else
#endif
          {
            for (int d = 0; d < head_dim; ++d) {
              dst_head[d] = float_to_bf16(fp8_lut[src_row[d]] * scale);
            }
          }
          ++job_hits;
        }
      }
    } else if (mode == EngramMode::NvmeBf16) {
      // 1. Compute all row IDs for the batch and identify missed 4KB NVMe pages.
      const size_t total_head_lookups = static_cast<size_t>(n_toks) * static_cast<size_t>(num_heads);
      std::vector<uint64_t> all_rows(total_head_lookups);
      std::vector<uint64_t> missed_pages;
      std::unordered_map<uint64_t, size_t> missed_page_idx_map;

      const uint64_t row_bytes = static_cast<uint64_t>(head_dim) * 2ULL;  // 256 bytes
      const uint64_t rows_per_page = PageLruCache::kPageBytes / row_bytes;  // 16 rows/4KB page

      for (int32_t q = 0; q < n_toks; ++q) {
        int32_t prev2 = 0, prev1 = 0, cur = 0;
        get_triplet(q, prev2, prev1, cur);
        uint64_t* rows = &all_rows[static_cast<size_t>(q) * static_cast<size_t>(num_heads)];
        compute_qwen4_engram_rows(model_cfg, cur, prev1, prev2, rows);

        for (int h = 0; h < num_heads; ++h) {
          if (table_num_rows > 0 && rows[h] >= table_num_rows) rows[h] %= table_num_rows;
          const uint64_t page_id = rows[h] / rows_per_page;
          if (page_cache.get(page_id) != nullptr) {
            ++job_hits;
          } else if (missed_page_idx_map.find(page_id) == missed_page_idx_map.end()) {
            missed_page_idx_map[page_id] = missed_pages.size();
            missed_pages.push_back(page_id);
          }
        }
      }

      // 2. Batch-read all unique missed 4KB pages via io_uring O_DIRECT.
      if (!missed_pages.empty()) {
        ensure_io_scratch(missed_pages.size());
        if (!io_scratch) {
          return Status::error("EngramTable failed to allocate 4KB-aligned io_uring scratch");
        }
        std::vector<AsyncReadRequest> reqs;
        reqs.reserve(missed_pages.size());
        for (size_t i = 0; i < missed_pages.size(); ++i) {
          AsyncReadRequest req;
          req.fd = nvme_fd;
          req.file_offset = nvme_table_file_offset + missed_pages[i] * PageLruCache::kPageBytes;
          req.dst_buf = io_scratch + i * PageLruCache::kPageBytes;
          req.nbytes = static_cast<uint32_t>(PageLruCache::kPageBytes);
          req.user_tag = i;
          reqs.push_back(req);
        }
        std::vector<AsyncReadCompletion> comps;
        Status st = uring.submit_and_wait(reqs.data(), reqs.size(), comps);
        if (!st) return st;

        for (const auto& c : comps) {
          if (c.result_bytes < 0) {
            return Status::error("EngramTable NVMe read error: errno=" +
                                 std::to_string(-c.result_bytes));
          }
          const size_t idx = static_cast<size_t>(c.user_tag);
          const uint8_t* page_buf = io_scratch + idx * PageLruCache::kPageBytes;
          page_cache.insert_or_get(missed_pages[idx], page_buf);
          ++job_nvme_reads;
        }
      }

      // 3. Copy all 16-head BF16 rows into pinned_out_bf16.
      for (int32_t q = 0; q < n_toks; ++q) {
        const uint64_t* rows = &all_rows[static_cast<size_t>(q) * static_cast<size_t>(num_heads)];
        uint16_t* tok_dst = out + static_cast<size_t>(q) * static_cast<size_t>(embed_dim);
        for (int h = 0; h < num_heads; ++h) {
          const uint64_t row = rows[h];
          const uint64_t page_id = row / rows_per_page;
          const uint64_t row_in_page = row % rows_per_page;
          const uint8_t* page_ptr = page_cache.get(page_id);
          uint16_t* dst_head = tok_dst + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
          if (page_ptr) {
            std::memcpy(dst_head, page_ptr + row_in_page * row_bytes, row_bytes);
          } else {
            std::memset(dst_head, 0, row_bytes);
          }
        }
      }
      ram_bytes = page_cache.used_bytes();
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    {
      std::lock_guard<std::mutex> lock(stats_mu);
      total_lookups += static_cast<uint64_t>(n_toks) * static_cast<uint64_t>(num_heads);
      ram_cache_hits += job_hits;
      nvme_reads += job_nvme_reads;
      total_lookup_us += elapsed_us;
    }
    return Status::ok();
  }

  void worker_loop() {
    while (true) {
      Job job;
      {
        std::unique_lock<std::mutex> lock(queue_mu);
        queue_cv.wait(lock, [this]() { return stop_worker || !jobs.empty(); });
        if (stop_worker && jobs.empty()) break;
        job = std::move(jobs.front());
        jobs.pop_front();
      }
      Status st = execute_job(job);
      bool ready;
      {
        std::lock_guard<std::mutex> lock(queue_mu);
        auto& result = tickets.at(job.ticket);
        if (!st && result.status) result.status = std::move(st);
        ready = --result.pending == 0;
      }
      if (ready) done_cv.notify_all();
    }
  }
};

struct EngramTable::Impl : public EngramTableState {};

namespace {
std::mutex g_engram_reg_mu;
std::unordered_map<const EngramTable*, EngramTableState*> g_engram_reg;
}  // namespace

EngramTable::EngramTable() = default;
EngramTable::~EngramTable() { shutdown(); }

Status EngramTable::init(const ModelConfig& model_cfg,
                         const RuntimeConfig& rt_cfg,
                         const PackLoader& pack,
                         PinnedHostPool&) {
  shutdown();
  impl_ = std::make_unique<Impl>();
  {
    std::lock_guard<std::mutex> lock(g_engram_reg_mu);
    g_engram_reg[this] = impl_.get();
  }
  impl_->model_cfg = model_cfg;
  impl_->rt_cfg = rt_cfg;
  impl_->mode = rt_cfg.engram_mode;
  impl_->table_num_rows = model_cfg.engram_num_rows;

  if (!model_cfg.engram_enabled || rt_cfg.engram_mode == EngramMode::Disabled) {
    impl_->mode = EngramMode::Disabled;
    impl_->start_worker();
    return Status::ok();
  }

  const auto& manifest = pack.manifest();
  if (manifest.pack_dir.empty()) {
    impl_->mode = EngramMode::Disabled;
    impl_->start_worker();
    return Status::ok();
  }

  if (rt_cfg.engram_mode == EngramMode::RamFp8) {
    const std::string shard_name = shard_default_filename(ShardKind::EngramFp8);
    if (manifest.find_shard(shard_name) != nullptr) {
      Status st = pack.mmap_shard(shard_name, impl_->fp8_shard, /*populate=*/false);
      if (!st) return st;

      // Locate table and scales tensors by role (or name fallback).
      const PackTensorEntry* table_entry = nullptr;
      const PackTensorEntry* scales_entry = nullptr;
      for (const auto& t : manifest.tensors) {
        if (t.shard_file != shard_name) continue;
        if (t.role == TensorRole::EngramTable || t.name.find("table") != std::string::npos ||
            t.name.find("ngram_embedding") != std::string::npos) {
          if (!table_entry && t.role != TensorRole::EngramScales &&
              t.name.find("scale") == std::string::npos) {
            table_entry = &t;
          }
        }
        if (t.role == TensorRole::EngramScales || t.name.find("scale") != std::string::npos) {
          scales_entry = &t;
        }
      }

      if (table_entry) {
        impl_->fp8_table_ptr = impl_->fp8_shard.base_ptr() + table_entry->offset;
        if (!table_entry->shape.empty() && table_entry->shape[0] > 0) {
          impl_->table_num_rows = static_cast<uint64_t>(table_entry->shape[0]);
        }
      } else if (impl_->fp8_shard.file_size() > kPackPageAlignment) {
        impl_->fp8_table_ptr = impl_->fp8_shard.base_ptr() + kPackPageAlignment;
      }

      if (scales_entry) {
        impl_->fp8_scales_ptr = impl_->fp8_shard.base_ptr() + scales_entry->offset;
        impl_->fp8_scales_dtype = scales_entry->dtype;
      }

      impl_->ram_bytes = impl_->fp8_shard.file_size();

      // Best-effort mlock into 64 GB Pinned DDR4 RAM (succeeds under root on 192.168.121.3).
#if defined(__linux__)
      ::madvise(const_cast<uint8_t*>(impl_->fp8_shard.base_ptr()), impl_->fp8_shard.file_size(),
                MADV_RANDOM);
      if (::mlock(impl_->fp8_shard.base_ptr(), impl_->fp8_shard.file_size()) == 0) {
        impl_->fp8_mlocked = true;
      }
#endif
    } else {
      impl_->mode = EngramMode::Disabled;
    }
  } else if (rt_cfg.engram_mode == EngramMode::NvmeBf16) {
    const std::string shard_name = shard_default_filename(ShardKind::EngramBf16);
    if (manifest.find_shard(shard_name) != nullptr) {
      const std::string path = join_path(manifest.pack_dir, shard_name);
      Status st = impl_->uring.init(rt_cfg.io_uring_queue_depth);
      if (!st) return st;
      st = IoUringReader::open_file(path, /*prefer_o_direct=*/true, impl_->nvme_fd,
                                    impl_->nvme_o_direct);
      if (!st) return st;

      for (const auto& t : manifest.tensors) {
        if (t.shard_file == shard_name &&
            (t.role == TensorRole::EngramTable || t.name.find("ngram") != std::string::npos ||
             t.name.find("engram") != std::string::npos)) {
          impl_->nvme_table_file_offset = t.offset;
          if (!t.shape.empty() && t.shape[0] > 0) {
            impl_->table_num_rows = static_cast<uint64_t>(t.shape[0]);
          }
          break;
        }
      }
      impl_->page_cache.init(rt_cfg.engram_ram_cache_bytes);
      impl_->ram_bytes = 0;
    } else {
      impl_->mode = EngramMode::Disabled;
    }
  }

  impl_->start_worker();
  return Status::ok();
}

void EngramTable::shutdown() {
  {
    std::lock_guard<std::mutex> lock(g_engram_reg_mu);
    g_engram_reg.erase(this);
  }
  impl_.reset();
}

uint64_t EngramTable::prefetch_async(const int32_t* context_tokens,
                                     int32_t total_len,
                                     int32_t query_start_pos,
                                     int32_t num_query_tokens,
                                     void* pinned_out_bf16) {
  if (!impl_ || num_query_tokens <= 0 || !pinned_out_bf16) return 0;

  Impl::Job job;
  job.num_query_tokens = num_query_tokens;
  job.pinned_out_bf16 = pinned_out_bf16;
  job.window_tokens.resize(static_cast<size_t>(num_query_tokens) + 2,
                           impl_->model_cfg.eos_token_id);

  // Populate 2-token history window [start-2, start-1, start, ..., start+n-1],
  // padding out-of-range positions with eos_token_id (248044).
  for (int32_t i = -2; i < num_query_tokens; ++i) {
    const int32_t pos = query_start_pos + i;
    if (context_tokens && pos >= 0 && pos < total_len) {
      job.window_tokens[static_cast<size_t>(i + 2)] = context_tokens[pos];
    } else {
      job.window_tokens[static_cast<size_t>(i + 2)] = impl_->model_cfg.eos_token_id;
    }
  }

  return impl_->submit(std::move(job));
}

Status EngramTable::wait_ready(uint64_t ticket) {
  if (!impl_ || ticket == 0) return Status::ok();
  std::unique_lock<std::mutex> lock(impl_->queue_mu);
  impl_->done_cv.wait(lock, [this, ticket]() {
    auto it = impl_->tickets.find(ticket);
    return it != impl_->tickets.end() && it->second.pending == 0;
  });
  auto it = impl_->tickets.find(ticket);
  Status st = std::move(it->second.status);
  impl_->tickets.erase(it);
  return st;
}

EngramLookupStats EngramTable::stats() const {
  EngramLookupStats st;
  if (!impl_) return st;
  std::lock_guard<std::mutex> lock(impl_->stats_mu);
  st.total_lookups = impl_->total_lookups;
  st.ram_cache_hits = impl_->ram_cache_hits;
  st.nvme_reads = impl_->nvme_reads;
  if (impl_->total_lookups > 0) {
    const double token_lookups =
        static_cast<double>(impl_->total_lookups) /
        static_cast<double>(std::max<int32_t>(1, impl_->model_cfg.engram_num_heads));
    st.avg_lookup_us = impl_->total_lookup_us / std::max(1.0, token_lookups);
    st.cache_hit_rate = static_cast<double>(impl_->ram_cache_hits) /
                        static_cast<double>(impl_->total_lookups);
  } else {
    st.cache_hit_rate = 1.0;
  }
  return st;
}

uint64_t EngramTable::ram_usage_bytes() const {
  if (!impl_) return 0;
  return impl_->ram_bytes;
}

uint64_t engram_prefetch_batched_async(EngramTable& table,
                                       const EngramBatchedTokenWindow* windows,
                                       int32_t batch_size,
                                       void* pinned_out_bf16) {
  if (!windows || batch_size <= 0 || !pinned_out_bf16) return 0;
  EngramTableState* impl = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_engram_reg_mu);
    auto it = g_engram_reg.find(&table);
    if (it != g_engram_reg.end()) impl = it->second;
  }
  if (!impl) return 0;

  EngramTableState::Job job;
  job.num_query_tokens = batch_size;
  job.pinned_out_bf16 = pinned_out_bf16;
  job.batched_windows.assign(windows, windows + batch_size);

  return impl->submit(std::move(job));
}

Status engram_lookup_batched_sync(EngramTable& table,
                                  const EngramBatchedTokenWindow* windows,
                                  int32_t batch_size,
                                  void* pinned_out_bf16) {
  if (!windows || batch_size <= 0 || !pinned_out_bf16) return Status::ok();
  EngramTableState* impl = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_engram_reg_mu);
    auto it = g_engram_reg.find(&table);
    if (it != g_engram_reg.end()) impl = it->second;
  }
  if (!impl) return Status::ok();

  // For RamFp8 / Disabled (read-only mmap table), execute directly on caller thread (~3-8 us)!
  if (impl->mode != EngramMode::NvmeBf16) {
    EngramTableState::Job job;
    job.num_query_tokens = batch_size;
    job.pinned_out_bf16 = pinned_out_bf16;
    return impl->execute_job(job, windows);
  }
  // For NVMe-BF16 (stateful page_cache & io_uring owned by worker thread), dispatch through worker!
  uint64_t ticket = engram_prefetch_batched_async(table, windows, batch_size, pinned_out_bf16);
  return table.wait_ready(ticket);
}

}  // namespace ait::host
