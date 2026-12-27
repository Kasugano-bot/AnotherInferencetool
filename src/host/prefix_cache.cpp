#include "ait/host.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <iomanip>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ait::host {

namespace {

inline constexpr char kRadixMagic[8] = {'A', 'I', 'T', 'R', 'A', 'D', '0', '1'};
inline constexpr uint32_t kRadixVersion = 1;
inline constexpr uint64_t kPageAlign = 4096ULL;

inline uint64_t align_up_page(uint64_t v) {
  return (v + kPageAlign - 1ULL) & ~(kPageAlign - 1ULL);
}

bool read_host_meminfo_bytes(uint64_t& total_bytes, uint64_t& avail_bytes) {
  total_bytes = 0;
  avail_bytes = 0;
#ifdef __linux__
  std::FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return false;
  char line[256];
  bool got_total = false;
  bool got_avail = false;
  while (std::fgets(line, sizeof(line), f)) {
    unsigned long long kb = 0;
    if (!got_total && std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
      total_bytes = static_cast<uint64_t>(kb) * 1024ULL;
      got_total = true;
    } else if (!got_avail && std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
      avail_bytes = static_cast<uint64_t>(kb) * 1024ULL;
      got_avail = true;
    }
    if (got_total && got_avail) break;
  }
  std::fclose(f);
  return got_total && got_avail && total_bytes > 0;
#else
  return false;
#endif
}

struct alignas(64) RadixFileHeader {
  char magic[8];
  uint32_t version;
  uint32_t reserved0;
  uint64_t snapshot_id;
  uint64_t num_tokens;
  uint64_t deltanet_bytes;
  uint64_t qsa_kv_bytes;
  uint64_t tokens_offset;
  uint64_t deltanet_offset;
  uint64_t qsa_kv_offset;
  uint64_t payload_crc64;
  uint64_t header_crc64;
  uint8_t padding[4096 - 88];
};
static_assert(sizeof(RadixFileHeader) == 4096, "RadixFileHeader must be 4096B aligned");

void finalize_radix_header(RadixFileHeader& h) {
  std::memcpy(h.magic, kRadixMagic, sizeof(kRadixMagic));
  h.version = kRadixVersion;
  h.header_crc64 = compute_crc64(&h, offsetof(RadixFileHeader, header_crc64));
}

bool validate_radix_header(const RadixFileHeader& h) {
  if (std::memcmp(h.magic, kRadixMagic, sizeof(kRadixMagic)) != 0) return false;
  if (h.version != kRadixVersion) return false;
  const uint64_t expected = compute_crc64(&h, offsetof(RadixFileHeader, header_crc64));
  return h.header_crc64 == expected;
}

bool write_all_fd(int fd, const void* buf, size_t nbytes) {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t w = ::write(fd, p + done, nbytes - done);
    if (w <= 0) {
      if (errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(w);
  }
  return true;
}

bool write_zero_pad(int fd, size_t nbytes) {
  static const uint8_t zeros[4096] = {0};
  while (nbytes > 0) {
    const size_t chunk = std::min<size_t>(nbytes, sizeof(zeros));
    if (!write_all_fd(fd, zeros, chunk)) return false;
    nbytes -= chunk;
  }
  return true;
}

struct SnapshotEntry {
  uint64_t id = 0;
  std::vector<int32_t> tokens;
  uint64_t deltanet_bytes = 0;
  uint64_t qsa_kv_bytes = 0;
  uint64_t payload_crc64 = 0;

  // Tier-1 RAM payload (shared with async NVMe flush worker -> zero double-copy!)
  bool in_l1_ram = false;
  std::shared_ptr<std::vector<uint8_t>> deltanet_ram;
  std::shared_ptr<std::vector<uint8_t>> qsa_kv_ram;

  // Tier-2 NVMe file metadata
  bool flush_pending = false;
  bool on_nvme = false;
  std::string nvme_path;
  uint64_t nvme_file_bytes = 0;

  // Iterators into L1 and L2 LRU lists
  std::list<uint64_t>::iterator l1_lru_it;
  std::list<uint64_t>::iterator l2_lru_it;
};

struct RadixNode {
  std::vector<int32_t> edge_tokens;
  uint64_t snapshot_id = 0;  // 0 means no snapshot anchored at this node
  std::unordered_map<int32_t, std::unique_ptr<RadixNode>> children;
};

}  // namespace

struct RadixPrefixCache::Impl {
  struct FlushTask {
    uint64_t snapshot_id = 0;
    std::string final_path;
    std::vector<int32_t> tokens;
    std::shared_ptr<std::vector<uint8_t>> deltanet;
    std::shared_ptr<std::vector<uint8_t>> qsa_kv;
    uint64_t payload_crc64 = 0;
    uint64_t reserved_bytes = 0;

    uint64_t retained_bytes() const {
      return sizeof(FlushTask) + final_path.capacity() + tokens.capacity() * sizeof(int32_t) +
             (deltanet ? deltanet->capacity() : 0) + (qsa_kv ? qsa_kv->capacity() : 0);
    }
  };

  ModelConfig model_cfg;
  RuntimeConfig rt_cfg;
  std::string nvme_dir;
  uint64_t l1_max_bytes = 16ULL * 1024 * 1024 * 1024;
  uint64_t l1_min_avail_bytes = 0;
  uint64_t l2_max_bytes = 256ULL * 1024 * 1024 * 1024;

  mutable std::mutex mu;
  std::unique_ptr<RadixNode> root = std::make_unique<RadixNode>();
  uint64_t trie_nodes = 0;
  std::unordered_map<uint64_t, std::unique_ptr<SnapshotEntry>> snapshots;
  std::list<uint64_t> l1_lru;  // front = MRU, back = LRU
  std::list<uint64_t> l2_lru;  // front = MRU, back = LRU
  uint64_t next_snapshot_id = 1;

  uint64_t l1_ram_bytes = 0;
  uint64_t l2_nvme_bytes = 0;
  mutable uint64_t lookups = 0;
  mutable uint64_t hits = 0;

  IoUringReader uring;

  // Async NVMe persistence worker
  std::mutex flush_mu;
  std::condition_variable flush_cv;
  std::condition_variable flush_space_cv;
  std::deque<FlushTask> flush_queue;
  // Count both queued and in-flight buffers. Evicting L1 does not free these
  // shared payloads until the writer releases its last reference.
  static constexpr uint64_t kFlushBudget = 512ULL << 20;
  uint64_t flush_bytes = 0;
  bool stop_flusher = true;
  std::thread flush_thread;

  ~Impl() { stop(); }

  void start_flusher() {
    stop_flusher = false;
    flush_thread = std::thread([this]() { flusher_loop(); });
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(flush_mu);
      stop_flusher = true;
    }
    flush_cv.notify_all();
    flush_space_cv.notify_all();
    if (flush_thread.joinable()) flush_thread.join();
    uring.shutdown();
  }

  // Insert token sequence into compressed radix trie and attach snapshot_id.
  void trie_insert_locked(const int32_t* tokens, int32_t len, uint64_t snap_id) {
    RadixNode* cur = root.get();
    int32_t pos = 0;
    while (pos < len) {
      const int32_t key = tokens[pos];
      auto it = cur->children.find(key);
      if (it == cur->children.end()) {
        auto leaf = std::make_unique<RadixNode>();
        leaf->edge_tokens.assign(tokens + pos, tokens + len);
        leaf->snapshot_id = snap_id;
        cur->children[key] = std::move(leaf);
        ++trie_nodes;
        return;
      }
      RadixNode* child = it->second.get();
      const auto& edge = child->edge_tokens;
      size_t common = 0;
      const size_t max_cmp = std::min<size_t>(edge.size(), static_cast<size_t>(len - pos));
      while (common < max_cmp && edge[common] == tokens[pos + static_cast<int32_t>(common)]) {
        ++common;
      }
      if (common == edge.size()) {
        pos += static_cast<int32_t>(common);
        cur = child;
      } else {
        // Split existing edge at `common`
        auto split = std::make_unique<RadixNode>();
        split->edge_tokens.assign(edge.begin(), edge.begin() + static_cast<ptrdiff_t>(common));

        // Move remaining suffix of child under split
        child->edge_tokens.erase(child->edge_tokens.begin(),
                                 child->edge_tokens.begin() + static_cast<ptrdiff_t>(common));
        const int32_t rem_key = child->edge_tokens[0];
        split->children[rem_key] = std::move(it->second);

        pos += static_cast<int32_t>(common);
        if (pos == len) {
          split->snapshot_id = snap_id;
        } else {
          auto branch = std::make_unique<RadixNode>();
          branch->edge_tokens.assign(tokens + pos, tokens + len);
          branch->snapshot_id = snap_id;
          split->children[tokens[pos]] = std::move(branch);
          ++trie_nodes;
        }
        it->second = std::move(split);
        ++trie_nodes;
        return;
      }
    }
    cur->snapshot_id = snap_id;
  }

  // Called with mu held. The LRU can still contain older snapshots of the
  // same key. Only unlink a node if it still names this particular version.
  void trie_erase_locked(const SnapshotEntry& entry) {
    std::vector<RadixNode*> parents;
    auto* cur = root.get();
    const auto& tokens = entry.tokens;
    size_t pos = 0;
    while (pos < tokens.size()) {
      auto it = cur->children.find(tokens[pos]);
      if (it == cur->children.end()) return;
      parents.push_back(cur);
      cur = it->second.get();
      const auto& edge = cur->edge_tokens;
      if (edge.size() > tokens.size() - pos ||
          !std::equal(edge.begin(), edge.end(), tokens.data() + pos)) return;
      pos += edge.size();
    }
    if (cur->snapshot_id != entry.id) return;
    cur->snapshot_id = 0;
    while (!parents.empty() && !cur->snapshot_id && cur->children.size() <= 1) {
      if (!cur->children.empty()) {
        auto child = std::move(cur->children.begin()->second);
        cur->edge_tokens.insert(cur->edge_tokens.end(), child->edge_tokens.begin(),
                                child->edge_tokens.end());
        cur->snapshot_id = child->snapshot_id;
        cur->children = std::move(child->children);
        --trie_nodes;
        break;
      }
      const int32_t key = cur->edge_tokens.front();
      cur = parents.back();
      parents.pop_back();
      cur->children.erase(key);
      --trie_nodes;
    }
  }

  void drop_if_unused_locked(SnapshotEntry& entry) {
    if (entry.in_l1_ram || entry.on_nvme || entry.flush_pending) return;
    const uint64_t id = entry.id;
    trie_erase_locked(entry);
    snapshots.erase(id);
  }

  void evict_l1_if_needed_locked() {
    uint64_t pressure_deficit = 0;
    if (l1_min_avail_bytes > 0) {
      uint64_t mem_total = 0;
      uint64_t mem_avail = 0;
      if (read_host_meminfo_bytes(mem_total, mem_avail) && mem_avail < l1_min_avail_bytes) {
        pressure_deficit = l1_min_avail_bytes - mem_avail;
      }
    }
    uint64_t freed_bytes = 0;
    while (!l1_lru.empty() && (l1_ram_bytes > l1_max_bytes || freed_bytes < pressure_deficit)) {
      const uint64_t victim_id = l1_lru.back();
      auto it = snapshots.find(victim_id);
      if (it == snapshots.end()) {
        l1_lru.pop_back();
        continue;
      }
      auto& entry = *it->second;
      if (entry.in_l1_ram) {
        const uint64_t sz = (entry.deltanet_ram ? entry.deltanet_ram->size() : 0ULL) +
                            (entry.qsa_kv_ram ? entry.qsa_kv_ram->size() : 0ULL);
        entry.deltanet_ram.reset();
        entry.qsa_kv_ram.reset();
        entry.in_l1_ram = false;
        l1_ram_bytes = (l1_ram_bytes >= sz) ? (l1_ram_bytes - sz) : 0;
        freed_bytes += sz;
      }
      l1_lru.pop_back();
      drop_if_unused_locked(entry);
    }
  }

  void evict_l2_if_needed_locked() {
    while (l2_nvme_bytes > l2_max_bytes && !l2_lru.empty()) {
      const uint64_t victim_id = l2_lru.back();
      l2_lru.pop_back();
      auto it = snapshots.find(victim_id);
      if (it == snapshots.end()) continue;
      auto& entry = *it->second;
      if (entry.on_nvme) {
        ::unlink(entry.nvme_path.c_str());
        l2_nvme_bytes = (l2_nvme_bytes >= entry.nvme_file_bytes)
                            ? (l2_nvme_bytes - entry.nvme_file_bytes)
                            : 0;
        entry.on_nvme = false;
        entry.nvme_file_bytes = 0;
      }
      drop_if_unused_locked(entry);
    }
  }

  bool write_snapshot_file(FlushTask& task, uint64_t& out_file_bytes) {
    if (nvme_dir.empty()) return false;
    const size_t dn_size = task.deltanet ? task.deltanet->size() : 0;
    const size_t qsa_size = task.qsa_kv ? task.qsa_kv->size() : 0;

    // Compute payload CRC64 on the background flush worker thread (never stalls GPU scheduler!)
    if (task.payload_crc64 == 0 && (dn_size > 0 || qsa_size > 0)) {
      uint64_t crc = 0;
      if (dn_size > 0) crc ^= compute_crc64(task.deltanet->data(), dn_size);
      if (qsa_size > 0) crc ^= compute_crc64(task.qsa_kv->data(), qsa_size);
      task.payload_crc64 = crc;
    }

    const std::string tmp_path = task.final_path + ".tmp";
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;

    const uint64_t tokens_bytes = task.tokens.size() * sizeof(int32_t);
    const uint64_t tokens_off = kPageAlign;
    const uint64_t deltanet_off = tokens_off + align_up_page(tokens_bytes);
    const uint64_t qsa_off = deltanet_off + align_up_page(dn_size);
    const uint64_t total_bytes = qsa_off + align_up_page(qsa_size);

    RadixFileHeader hdr{};
    hdr.snapshot_id = task.snapshot_id;
    hdr.num_tokens = task.tokens.size();
    hdr.deltanet_bytes = dn_size;
    hdr.qsa_kv_bytes = qsa_size;
    hdr.tokens_offset = tokens_off;
    hdr.deltanet_offset = deltanet_off;
    hdr.qsa_kv_offset = qsa_off;
    hdr.payload_crc64 = task.payload_crc64;
    finalize_radix_header(hdr);

    bool ok = write_all_fd(fd, &hdr, sizeof(hdr));
    if (ok && tokens_bytes > 0) ok = write_all_fd(fd, task.tokens.data(), tokens_bytes);
    if (ok) ok = write_zero_pad(fd, static_cast<size_t>(align_up_page(tokens_bytes) - tokens_bytes));

    if (ok && dn_size > 0) {
      ok = write_all_fd(fd, task.deltanet->data(), dn_size);
    }
    if (ok) {
      ok = write_zero_pad(
          fd, static_cast<size_t>(align_up_page(dn_size) - dn_size));
    }

    if (ok && qsa_size > 0) {
      ok = write_all_fd(fd, task.qsa_kv->data(), qsa_size);
    }
    if (ok) {
      ok = write_zero_pad(
          fd, static_cast<size_t>(align_up_page(qsa_size) - qsa_size));
    }

    ::close(fd);
    if (!ok) {
      ::unlink(tmp_path.c_str());
      return false;
    }
    if (::rename(tmp_path.c_str(), task.final_path.c_str()) != 0) {
      ::unlink(tmp_path.c_str());
      return false;
    }
    out_file_bytes = total_bytes;
    return true;
  }

  void flusher_loop() {
    while (true) {
      FlushTask task;
      {
        std::unique_lock<std::mutex> lock(flush_mu);
        flush_cv.wait(lock, [this]() { return stop_flusher || !flush_queue.empty(); });
        if (stop_flusher && flush_queue.empty()) break;
        task = std::move(flush_queue.front());
        flush_queue.pop_front();
      }
      uint64_t file_bytes = 0;
      const bool written = write_snapshot_file(task, file_bytes);
      {
        std::lock_guard<std::mutex> lock(mu);
        auto it = snapshots.find(task.snapshot_id);
        if (it != snapshots.end()) {
          auto& e = *it->second;
          e.flush_pending = false;
          if (!written) {
            drop_if_unused_locked(e);
          } else if (!e.on_nvme) {
            e.payload_crc64 = task.payload_crc64;
            e.on_nvme = true;
            e.nvme_path = task.final_path;
            e.nvme_file_bytes = file_bytes;
            l2_lru.push_front(e.id);
            e.l2_lru_it = l2_lru.begin();
            l2_nvme_bytes += file_bytes;
            evict_l2_if_needed_locked();
          }
        }
      }
      // Release the byte reservation on both success and I/O failure.
      const uint64_t bytes = task.reserved_bytes;
      task = {};
      {
        std::lock_guard<std::mutex> lock(flush_mu);
        flush_bytes -= bytes;
      }
      flush_space_cv.notify_all();
    }
  }

  // Scan existing persistent L2 NVMe snapshots on startup and rebuild Radix Trie.
  // Sorted chronologically (oldest -> newest) so newer snapshots win identical trie edges
  // and sit at the MRU front of l2_lru, then immediately enforces l2_max_bytes!
  void recover_from_nvme() {
    if (nvme_dir.empty()) return;
    std::error_code ec;
    if (!std::filesystem::exists(nvme_dir, ec)) return;

    struct RecoveredSnap {
      std::filesystem::file_time_type mtime{};
      RadixFileHeader hdr{};
      std::vector<int32_t> tokens;
      std::string path;
      uint64_t file_bytes = 0;
    };
    std::vector<RecoveredSnap> found;

    for (const auto& dir_ent : std::filesystem::directory_iterator(nvme_dir, ec)) {
      if (!dir_ent.is_regular_file()) continue;
      const auto path = dir_ent.path().string();
      if (path.size() >= 11 && path.substr(path.size() - 11) == ".aitrad.tmp") {
        ::unlink(path.c_str());
        continue;
      }
      if (path.size() < 7 || path.substr(path.size() - 7) != ".aitrad") continue;

      int fd = ::open(path.c_str(), O_RDONLY);
      if (fd < 0) continue;

      RadixFileHeader hdr{};
      ssize_t hr = ::pread(fd, &hdr, sizeof(hdr), 0);
      if (hr != static_cast<ssize_t>(sizeof(hdr)) || !validate_radix_header(hdr)) {
        ::close(fd);
        continue;
      }

      struct stat st{};
      if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(RadixFileHeader))) {
        ::close(fd);
        continue;
      }
      const uint64_t file_sz = static_cast<uint64_t>(st.st_size);
      const uint64_t tok_bytes_u64 = hdr.num_tokens * sizeof(int32_t);
      if (tok_bytes_u64 > file_sz || hdr.tokens_offset > file_sz - tok_bytes_u64 ||
          hdr.deltanet_bytes > file_sz || hdr.deltanet_offset > file_sz - hdr.deltanet_bytes ||
          hdr.qsa_kv_bytes > file_sz || hdr.qsa_kv_offset > file_sz - hdr.qsa_kv_bytes) {
        ::close(fd);
        continue;
      }

      std::vector<int32_t> tokens(static_cast<size_t>(hdr.num_tokens));
      const size_t tok_bytes = static_cast<size_t>(tok_bytes_u64);
      if (tok_bytes > 0) {
        ssize_t tr = ::pread(fd, tokens.data(), tok_bytes, static_cast<off_t>(hdr.tokens_offset));
        if (tr != static_cast<ssize_t>(tok_bytes)) {
          ::close(fd);
          continue;
        }
      }
      ::close(fd);

      RecoveredSnap rec;
      rec.mtime = dir_ent.last_write_time(ec);
      rec.hdr = hdr;
      rec.tokens = std::move(tokens);
      rec.path = path;
      rec.file_bytes = file_sz;
      found.push_back(std::move(rec));
    }

    // Sort oldest -> newest so newer entries take precedence in both trie and MRU l2_lru!
    std::sort(found.begin(), found.end(), [](const RecoveredSnap& a, const RecoveredSnap& b) {
      if (a.mtime != b.mtime) return a.mtime < b.mtime;
      return a.hdr.snapshot_id < b.hdr.snapshot_id;
    });

    for (auto& rec : found) {
      auto existing = snapshots.find(rec.hdr.snapshot_id);
      if (existing != snapshots.end()) {
        auto& prev = *existing->second;
        if (prev.on_nvme) {
          l2_lru.erase(prev.l2_lru_it);
          l2_nvme_bytes = (l2_nvme_bytes >= prev.nvme_file_bytes)
                              ? (l2_nvme_bytes - prev.nvme_file_bytes)
                              : 0;
        }
        trie_erase_locked(prev);
        snapshots.erase(existing);
      }

      auto entry = std::make_unique<SnapshotEntry>();
      entry->id = rec.hdr.snapshot_id;
      entry->tokens = std::move(rec.tokens);
      entry->deltanet_bytes = rec.hdr.deltanet_bytes;
      entry->qsa_kv_bytes = rec.hdr.qsa_kv_bytes;
      entry->payload_crc64 = rec.hdr.payload_crc64;
      entry->in_l1_ram = false;
      entry->on_nvme = true;
      entry->nvme_path = std::move(rec.path);
      entry->nvme_file_bytes = rec.file_bytes;

      if (entry->id >= next_snapshot_id) next_snapshot_id = entry->id + 1;
      trie_insert_locked(entry->tokens.data(), static_cast<int32_t>(entry->tokens.size()),
                         entry->id);
      l2_lru.push_front(entry->id);
      entry->l2_lru_it = l2_lru.begin();
      l2_nvme_bytes += entry->nvme_file_bytes;
      snapshots[entry->id] = std::move(entry);
    }

    evict_l2_if_needed_locked();
  }

  Status read_aligned_section(int fd, uint64_t file_off, void* dst, size_t nbytes) {
    if (nbytes == 0 || !dst) return Status::ok();
    const uint64_t aligned_bytes = align_up_page(nbytes);
    void* aligned_buf = IoUringReader::alloc_aligned(static_cast<size_t>(aligned_bytes), kPageAlign);
    if (!aligned_buf) return Status::error("RadixPrefixCache failed to alloc aligned read buffer");

    // Read in chunks up to 8 MiB per io_uring SQE to keep queue bounded and fast.
    constexpr uint64_t kMaxChunk = 8ULL * 1024 * 1024;
    std::vector<AsyncReadRequest> reqs;
    std::vector<uint32_t> min_valid_bytes;
    for (uint64_t off = 0; off < aligned_bytes; off += kMaxChunk) {
      const uint64_t chunk = std::min<uint64_t>(kMaxChunk, aligned_bytes - off);
      const uint64_t rem_valid = (off < nbytes) ? std::min<uint64_t>(chunk, nbytes - off) : 0ULL;
      AsyncReadRequest r;
      r.fd = fd;
      r.file_offset = file_off + off;
      r.dst_buf = static_cast<uint8_t*>(aligned_buf) + off;
      r.nbytes = static_cast<uint32_t>(chunk);
      r.user_tag = reqs.size();
      reqs.push_back(r);
      min_valid_bytes.push_back(static_cast<uint32_t>(rem_valid));
    }

    std::vector<AsyncReadCompletion> comps;
    Status st = uring.submit_and_wait(reqs.data(), reqs.size(), comps);
    if (st) {
      if (comps.size() != reqs.size()) {
        st = Status::error("RadixPrefixCache NVMe read completion count mismatch");
      } else {
        for (const auto& c : comps) {
          if (c.result_bytes < 0) {
            st = Status::error("RadixPrefixCache NVMe read error: errno=" +
                               std::to_string(-c.result_bytes));
            break;
          }
          if (c.user_tag >= min_valid_bytes.size() ||
              static_cast<uint32_t>(c.result_bytes) < min_valid_bytes[c.user_tag]) {
            st = Status::error("RadixPrefixCache NVMe short read (truncated snapshot file)");
            break;
          }
        }
      }
    }
    if (st) {
      std::memcpy(dst, aligned_buf, nbytes);
    }
    IoUringReader::free_aligned(aligned_buf);
    return st;
  }
};

RadixPrefixCache::RadixPrefixCache() = default;
RadixPrefixCache::~RadixPrefixCache() { shutdown(); }

Status RadixPrefixCache::init(const ModelConfig& model_cfg, const RuntimeConfig& rt_cfg) {
  shutdown();
  impl_ = std::make_unique<Impl>();
  impl_->model_cfg = model_cfg;
  impl_->rt_cfg = rt_cfg;
  impl_->l1_max_bytes = rt_cfg.radix_ram_bytes;
  impl_->l1_min_avail_bytes = 0;
  impl_->l2_max_bytes = rt_cfg.radix_nvme_max_bytes;
  impl_->nvme_dir = rt_cfg.radix_nvme_dir;
  if (rt_cfg.radix_ram_target_pct >= 50 && rt_cfg.radix_ram_target_pct <= 95) {
    uint64_t mem_total = 0;
    uint64_t mem_avail = 0;
    if (read_host_meminfo_bytes(mem_total, mem_avail)) {
      impl_->l1_min_avail_bytes =
          (mem_total * static_cast<uint64_t>(100U - rt_cfg.radix_ram_target_pct)) / 100ULL;
      impl_->l1_max_bytes =
          (mem_total * static_cast<uint64_t>(rt_cfg.radix_ram_target_pct)) / 100ULL;
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(2)
          << "dynamic L1 RAM budget: target_host_ram=" << rt_cfg.radix_ram_target_pct << "%"
          << " (MemTotal=" << (static_cast<double>(mem_total) / (1024.0 * 1024.0 * 1024.0))
          << " GiB, min_avail_reserve="
          << (static_cast<double>(impl_->l1_min_avail_bytes) / (1024.0 * 1024.0 * 1024.0))
          << " GiB), L2 NVMe cap="
          << (static_cast<double>(impl_->l2_max_bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB";
      ait::log_diag_line("ait-radix", oss.str());
    }
  }

  Status st = impl_->uring.init(rt_cfg.io_uring_queue_depth);
  if (!st) return st;

  if (!impl_->nvme_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(impl_->nvme_dir, ec);
    if (ec) {
      // Fallback to /tmp/ait_radix_cache if configured directory is not writable.
      impl_->nvme_dir = "/tmp/ait_radix_cache";
      std::filesystem::create_directories(impl_->nvme_dir, ec);
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->recover_from_nvme();
  }

  impl_->start_flusher();
  return Status::ok();
}

void RadixPrefixCache::shutdown() { impl_.reset(); }

PrefixMatchResult RadixPrefixCache::lookup(const int32_t* token_ids, int32_t len) const {
  PrefixMatchResult res;
  if (!impl_ || !token_ids || len <= 0) return res;

  std::lock_guard<std::mutex> lock(impl_->mu);
  ++impl_->lookups;

  const RadixNode* cur = impl_->root.get();
  int32_t pos = 0;
  uint64_t best_snap = 0;
  int32_t best_len = 0;

  while (pos < len) {
    auto it = cur->children.find(token_ids[pos]);
    if (it == cur->children.end()) break;
    const RadixNode* child = it->second.get();
    const auto& edge = child->edge_tokens;
    if (static_cast<size_t>(len - pos) < edge.size()) break;
    bool match = true;
    for (size_t i = 0; i < edge.size(); ++i) {
      if (edge[i] != token_ids[pos + static_cast<int32_t>(i)]) {
        match = false;
        break;
      }
    }
    if (!match) break;
    pos += static_cast<int32_t>(edge.size());
    cur = child;
    if (cur->snapshot_id != 0) {
      auto sit = impl_->snapshots.find(cur->snapshot_id);
      if (sit != impl_->snapshots.end() && (sit->second->in_l1_ram || sit->second->on_nvme)) {
        best_snap = cur->snapshot_id;
        best_len = pos;
      }
    }
  }

  if (best_snap != 0) {
    auto sit = impl_->snapshots.find(best_snap);
    if (sit != impl_->snapshots.end()) {
      ++impl_->hits;
      res.snapshot_id = best_snap;
      res.matched_tokens = best_len;
      res.from_nvme = !sit->second->in_l1_ram;
    }
  }
  return res;
}

Status RadixPrefixCache::restore_snapshot(uint64_t snapshot_id,
                                          void* deltanet_states_buf,
                                          size_t deltanet_bytes,
                                          void* qsa_kv_buf,
                                          size_t qsa_kv_bytes) {
  RadixSnapshot snap;
  Status st = acquire_snapshot(snapshot_id, deltanet_states_buf ? deltanet_bytes : 0,
                               qsa_kv_buf ? qsa_kv_bytes : 0, snap);
  if (!st) return st;
  if (!snap.deltanet->empty()) {
    std::memcpy(deltanet_states_buf, snap.deltanet->data(), snap.deltanet->size());
  }
  if (!snap.qsa_kv->empty()) {
    std::memcpy(qsa_kv_buf, snap.qsa_kv->data(), snap.qsa_kv->size());
  }
  return Status::ok();
}

Status RadixPrefixCache::acquire_snapshot(uint64_t snapshot_id, size_t deltanet_bytes,
                                          size_t qsa_kv_bytes, RadixSnapshot& out) {
  out = {};
  if (!impl_ || snapshot_id == 0) {
    return Status::error("RadixPrefixCache::restore_snapshot invalid snapshot_id");
  }

  std::string nvme_path;
  uint64_t expected_dn = 0;
  uint64_t expected_qsa = 0;
  uint64_t expected_crc = 0;

  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto it = impl_->snapshots.find(snapshot_id);
    if (it == impl_->snapshots.end()) {
      return Status::error("Snapshot not found: " + std::to_string(snapshot_id));
    }
    auto& e = *it->second;
    if (deltanet_bytes < e.deltanet_bytes || qsa_kv_bytes < e.qsa_kv_bytes) {
      return Status::error("Destination buffer too small for radix snapshot restore");
    }
    if (e.in_l1_ram) {
      if ((e.deltanet_bytes > 0 && (!e.deltanet_ram || e.deltanet_ram->size() != e.deltanet_bytes)) ||
          (e.qsa_kv_bytes > 0 && (!e.qsa_kv_ram || e.qsa_kv_ram->size() != e.qsa_kv_bytes))) {
        return Status::error("Corrupt L1 radix snapshot payload size mismatch");
      }
      out = {e.deltanet_ram, e.qsa_kv_ram};
      impl_->l1_lru.splice(impl_->l1_lru.begin(), impl_->l1_lru, e.l1_lru_it);
      if (e.on_nvme) {
        impl_->l2_lru.splice(impl_->l2_lru.begin(), impl_->l2_lru, e.l2_lru_it);
      }
      return Status::ok();
    }
    if (!e.on_nvme) {
      return Status::error("Snapshot evicted from both L1 RAM and L2 NVMe");
    }
    nvme_path = e.nvme_path;
    expected_dn = e.deltanet_bytes;
    expected_qsa = e.qsa_kv_bytes;
    expected_crc = e.payload_crc64;
  }

  // Tier-2 NVMe restore via io_uring O_DIRECT.
  int fd = -1;
  bool used_o_direct = false;
  Status st = IoUringReader::open_file(nvme_path, true, fd, used_o_direct);
  if (!st) return st;

  struct stat fst{};
  if (::fstat(fd, &fst) != 0 || fst.st_size < static_cast<off_t>(sizeof(RadixFileHeader))) {
    IoUringReader::close_file(fd);
    return Status::error("Failed to stat Radix snapshot file on NVMe");
  }
  const uint64_t file_sz = static_cast<uint64_t>(fst.st_size);

  void* hdr_buf = IoUringReader::alloc_aligned(sizeof(RadixFileHeader), kPageAlign);
  if (!hdr_buf) {
    IoUringReader::close_file(fd);
    return Status::error("Failed to alloc aligned header buffer");
  }
  AsyncReadRequest hreq{fd, 0, hdr_buf, static_cast<uint32_t>(sizeof(RadixFileHeader)), 0};
  std::vector<AsyncReadCompletion> hcomps;
  st = impl_->uring.submit_and_wait(&hreq, 1, hcomps);
  RadixFileHeader hdr{};
  if (st && !hcomps.empty() && hcomps[0].result_bytes == static_cast<int32_t>(sizeof(RadixFileHeader))) {
    std::memcpy(&hdr, hdr_buf, sizeof(hdr));
  } else {
    st = Status::error("Failed to read Radix snapshot header from NVMe");
  }
  IoUringReader::free_aligned(hdr_buf);
  if (!st) {
    IoUringReader::close_file(fd);
    return st;
  }
  if (!validate_radix_header(hdr)) {
    IoUringReader::close_file(fd);
    return Status::error("Corrupt Radix snapshot header on NVMe");
  }
  if (hdr.snapshot_id != snapshot_id ||
      hdr.deltanet_bytes != expected_dn ||
      hdr.qsa_kv_bytes != expected_qsa) {
    IoUringReader::close_file(fd);
    return Status::error("Radix snapshot NVMe header metadata/size mismatch");
  }
  if (expected_dn > file_sz || hdr.deltanet_offset > file_sz - expected_dn ||
      expected_qsa > file_sz || hdr.qsa_kv_offset > file_sz - expected_qsa) {
    IoUringReader::close_file(fd);
    return Status::error("Radix snapshot NVMe file truncated relative to header byte sizes");
  }

  auto dn_copy = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(expected_dn));
  auto qsa_copy = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(expected_qsa));
  auto* deltanet_states_buf = dn_copy->data();
  auto* qsa_kv_buf = qsa_copy->data();
  st = impl_->read_aligned_section(fd, hdr.deltanet_offset, deltanet_states_buf,
                                   static_cast<size_t>(expected_dn));
  if (st) {
    st = impl_->read_aligned_section(fd, hdr.qsa_kv_offset, qsa_kv_buf,
                                     static_cast<size_t>(expected_qsa));
  }
  IoUringReader::close_file(fd);
  if (!st) return st;

  // Verify payload integrity.
  uint64_t crc = 0;
  if (expected_dn > 0 && deltanet_states_buf) {
    crc ^= compute_crc64(deltanet_states_buf, static_cast<size_t>(expected_dn));
  }
  if (expected_qsa > 0 && qsa_kv_buf) {
    crc ^= compute_crc64(qsa_kv_buf, static_cast<size_t>(expected_qsa));
  }
  const uint64_t check_crc = (expected_crc != 0) ? expected_crc : hdr.payload_crc64;
  if (check_crc != 0 && crc != check_crc) {
    return Status::error("Radix snapshot NVMe payload CRC64 mismatch");
  }

  // Refresh L2 LRU on NVMe hit and promote back into Tier-1 L1 RAM cache if budget allows.
  {
    out = {dn_copy, qsa_copy};
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto it = impl_->snapshots.find(snapshot_id);
    if (it != impl_->snapshots.end()) {
      auto& e = *it->second;
      if (e.on_nvme) {
        impl_->l2_lru.splice(impl_->l2_lru.begin(), impl_->l2_lru, e.l2_lru_it);
      }
      if (!e.in_l1_ram && (expected_dn + expected_qsa) <= impl_->l1_max_bytes) {
        e.deltanet_ram = std::move(dn_copy);
        e.qsa_kv_ram = std::move(qsa_copy);
        e.in_l1_ram = true;
        impl_->l1_lru.push_front(e.id);
        e.l1_lru_it = impl_->l1_lru.begin();
        impl_->l1_ram_bytes += expected_dn + expected_qsa;
        impl_->evict_l1_if_needed_locked();
      }
    }
  }
  return Status::ok();
}

Status RadixPrefixCache::insert_snapshot(const int32_t* token_ids,
                                         int32_t len,
                                         const void* deltanet_states_buf,
                                         size_t deltanet_bytes,
                                         const void* qsa_kv_buf,
                                         size_t qsa_kv_bytes) {
  if (!impl_) return Status::error("RadixPrefixCache not initialized");
  if (!token_ids || len <= 0) return Status::ok();

  std::vector<uint8_t> dn(deltanet_bytes), qsa(qsa_kv_bytes);
  if (deltanet_bytes && deltanet_states_buf) std::memcpy(dn.data(), deltanet_states_buf, deltanet_bytes);
  if (qsa_kv_bytes && qsa_kv_buf) std::memcpy(qsa.data(), qsa_kv_buf, qsa_kv_bytes);
  return insert_snapshot(token_ids, len, std::move(dn), std::move(qsa));
}

Status RadixPrefixCache::insert_snapshot(const int32_t* token_ids, int32_t len,
                                         std::vector<uint8_t>&& deltanet,
                                         std::vector<uint8_t>&& qsa_kv, uint64_t* inserted_id) {
  if (inserted_id) *inserted_id = 0;
  if (!impl_) return Status::error("RadixPrefixCache not initialized");
  if (!token_ids || len <= 0) return Status::ok();

  const size_t deltanet_bytes = deltanet.size();
  const size_t qsa_kv_bytes = qsa_kv.size();
  const uint64_t total_sz = deltanet_bytes + qsa_kv_bytes;
  const uint64_t disk_sz = kPageAlign + align_up_page(sizeof(int32_t) * static_cast<size_t>(len)) +
                           align_up_page(deltanet_bytes) + align_up_page(qsa_kv_bytes);
  const bool persist = !impl_->nvme_dir.empty() && disk_sz <= impl_->l2_max_bytes;
  if (!persist && total_sz > impl_->l1_max_bytes) {
    return Status::error("Radix snapshot exceeds both RAM and NVMe budgets");
  }
  auto dn_buf = std::make_shared<std::vector<uint8_t>>(std::move(deltanet));
  auto qsa_buf = std::make_shared<std::vector<uint8_t>>(std::move(qsa_kv));

  Impl::FlushTask task;
  auto entry = std::make_unique<SnapshotEntry>();
  entry->tokens.assign(token_ids, token_ids + len);
  if (persist) task.tokens = entry->tokens;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    const uint64_t snap_id = impl_->next_snapshot_id++;
    entry->id = snap_id;
    entry->deltanet_bytes = deltanet_bytes;
    entry->qsa_kv_bytes = qsa_kv_bytes;
    entry->payload_crc64 = 0;  // Computed off-thread by background NVMe flusher

    if (persist) {
      // L1 eviction may run before the writer even obtains a queue slot.
      entry->flush_pending = true;
      task.snapshot_id = snap_id;
      task.final_path = impl_->nvme_dir + "/snap_" + std::to_string(snap_id) + ".aitrad";
      task.deltanet = dn_buf;
      task.qsa_kv = qsa_buf;
      task.payload_crc64 = 0;
    }

    if (total_sz <= impl_->l1_max_bytes) {
      entry->deltanet_ram = std::move(dn_buf);
      entry->qsa_kv_ram = std::move(qsa_buf);
      entry->in_l1_ram = true;
      impl_->l1_lru.push_front(snap_id);
      entry->l1_lru_it = impl_->l1_lru.begin();
      impl_->l1_ram_bytes += total_sz;
    } else {
      entry->in_l1_ram = false;
    }

    impl_->trie_insert_locked(token_ids, len, snap_id);
    impl_->snapshots[snap_id] = std::move(entry);
    impl_->evict_l1_if_needed_locked();
    if (!persist && !impl_->snapshots.count(snap_id)) {
      return Status::error("Insufficient free RAM for radix snapshot");
    }
    if (inserted_id) *inserted_id = snap_id;
  }

  if (task.snapshot_id != 0) {
    const uint64_t bytes = task.retained_bytes();
    task.reserved_bytes = bytes;
    auto& writer = *impl_;
    {
      // Never wait under the trie/LRU lock. A single oversized snapshot may
      // proceed alone to preserve persistence for long contexts.
      std::unique_lock<std::mutex> flock(writer.flush_mu);
      writer.flush_space_cv.wait(flock, [&] {
        return writer.stop_flusher || writer.flush_bytes == 0 ||
               (bytes <= Impl::kFlushBudget && writer.flush_bytes <= Impl::kFlushBudget - bytes);
      });
      if (writer.stop_flusher) {
        flock.unlock();
        std::lock_guard<std::mutex> lock(writer.mu);
        auto it = writer.snapshots.find(task.snapshot_id);
        if (it != writer.snapshots.end()) {
          it->second->flush_pending = false;
          writer.drop_if_unused_locked(*it->second);
        }
        if (inserted_id) *inserted_id = 0;
        return Status::error("Radix NVMe writer stopped");
      }
      writer.flush_queue.push_back(std::move(task));
      writer.flush_bytes += bytes;
    }
    writer.flush_cv.notify_one();
  }
  return Status::ok();
}

RadixCacheStats RadixPrefixCache::stats() const {
  RadixCacheStats st;
  if (!impl_) return st;
  std::lock_guard<std::mutex> lock(impl_->mu);
  st.lookups = impl_->lookups;
  st.hits = impl_->hits;
  st.l1_ram_bytes = impl_->l1_ram_bytes;
  st.l2_nvme_bytes = impl_->l2_nvme_bytes;
  st.snapshot_count = impl_->snapshots.size();
  st.trie_nodes = impl_->trie_nodes;
  if (impl_->lookups > 0) {
    st.hit_rate = static_cast<double>(impl_->hits) / static_cast<double>(impl_->lookups);
  }
  return st;
}

}  // namespace ait::host
