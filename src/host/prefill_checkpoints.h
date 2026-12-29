#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "ait/config.h"

namespace ait::host {

// Short-lived metadata for the two recurrent states in the FP8 prefix buffer.
// Only successful solo requests can publish or carry this metadata. Short
// intervening requests track the range to repair from the same radix entry.
struct IdlePrompt {
  std::vector<int32_t> key;  // mode (including MTP and tile size), then token IDs
  std::shared_ptr<const std::vector<uint16_t>> logits;
  int32_t argmax = -1;
  int32_t tile_end = 0;
  uint64_t snapshot_id = 0;
  int32_t snapshot_length = 0;
  int32_t overwritten = 0;

  int32_t match(const std::vector<int32_t>& next, bool mtp, uint32_t tile_size = 0) const {
    if (!logits || key.size() < 2 || next.size() < 2) return 0;
    if (key == next) return static_cast<int32_t>(key.size() - 1);
    // A complete final tile is also a valid non-final main-model tile.
    // Its draft KV is one token shorter and must advance on the new suffix.
    if (tile_size && key.size() < next.size() && (key.size() - 1) % tile_size == 0 &&
        std::equal(key.begin(), key.end(), next.begin()))
      return static_cast<int32_t>(key.size() - 1);
    // A non-final draft tile consumes shifted input through token [tile_end].
    // Require that token too. At least one main token must remain to get logits.
    if (tile_end <= 0 || static_cast<size_t>(tile_end) >= std::min(key.size(), next.size()) - 1)
      return 0;
    return std::equal(key.begin(), key.begin() + 1 + tile_end + int(mtp), next.begin())
               ? tile_end : 0;
  }

  static int32_t immutable_blocks(int32_t length, int32_t draft, int32_t block_size) {
    // Keep the last block of both layers even when just one ends at a block boundary.
    if (length <= 0 || draft < 0 || draft > length || block_size <= 0) return 0;
    return ((draft ? draft : length) - 1) / block_size;
  }

  // A radix snapshot excludes the final shifted draft token. Conservatively
  // omit its last block in both modes. No CPU snapshot is pinned by this key.
  bool can_repair(int32_t blocks, int32_t block_size) const {
    return snapshot_id && snapshot_length > 1 && blocks >= 0 && block_size > 0 &&
           std::max(blocks, overwritten) <= (snapshot_length - 1) / block_size;
  }
};

// Multi-chunk prefill must run the same tiles on a radix miss as with
// caching disabled. A checkpoint partway through a tile changes both
// DeltaNet rounding and the shape of the sparse attention calculation.
class PrefillCheckpoints {
 public:
  PrefillCheckpoints(int32_t length, uint32_t chunk_size)
      : tile_(std::max(1, static_cast<int32_t>(chunk_size))), tiled_(length > tile_) {}

  uint32_t mode_bits(const RuntimeConfig& cfg) const {
    const auto profile = static_cast<uint32_t>(cfg.profile);
    const auto kv = static_cast<uint32_t>(cfg.kv_mode);
    const auto engram = static_cast<uint32_t>(cfg.engram_mode);
    // Single-tile requests retain the existing turn/system prefix keys.
    if (!tiled_) return 0x40000000U | (profile << 16) | (kv << 8) | engram;
    // Keep old, possibly unaligned NVMe entries out of this namespace.
    // Bits 5..23 hold the tile size (at most 262143 for a split 256K
    // prompt). Bit 24 is reserved for requests with MTP disabled.
    // Bits 25..28 carry high kv_mode bits (kv >= 4) without changing
    // legacy keys for kv in {0..3}.
    return 0x60000000U | (((kv >> 2) & 0xfU) << 25) |
           ((static_cast<uint32_t>(tile_) & 0x7ffffU) << 5) |
           (profile << 4) | ((kv & 3U) << 2) | engram;
  }

  void align(std::vector<int32_t>& targets, int32_t restored) const {
    if (!tiled_) return;
    size_t kept = 0;
    for (int32_t target : targets) {
      target -= target % tile_;
      if (target < 64 || target <= restored || (kept && targets[kept - 1] >= target)) continue;
      targets[kept++] = target;
    }
    targets.resize(kept);
  }

 private:
  const int32_t tile_;
  const bool tiled_;
};

}  // namespace ait::host
