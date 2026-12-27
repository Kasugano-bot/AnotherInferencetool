#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "ait/config.h"

namespace ait::host {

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
    return 0x60000000U | ((static_cast<uint32_t>(tile_) & 0x7ffffU) << 5) |
           (profile << 4) | (kv << 2) | engram;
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
