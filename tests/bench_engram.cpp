// CPU-only lookup timing against the model's RAM FP8 table. Exercise 8 windows
// per length and compare every result with the synchronous, unsplit path.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "ait/host.h"
#include "../src/host/engram_ext.h"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: bench_engram <pack-dir>\n";
    return 2;
  }
  ait::ModelConfig mc;
  mc.ensure_default_layer_types();
  ait::RuntimeConfig cfg;
  cfg.engram_mode = ait::EngramMode::RamFp8;
  ait::PackLoader pack;
  ait::PinnedHostPool pool;
  ait::host::EngramTable table;
  if (auto s = pack.open(argv[1]); !s) {
    std::cerr << s.message << '\n';
    return 1;
  }
  if (auto s = table.init(mc, cfg, pack, pool); !s || !table.ram_usage_bytes()) {
    std::cerr << "RAM FP8 table unavailable " << s.message << '\n';
    return 1;
  }
  std::mt19937 rng(7821);
  for (const int n : {1, 37, 257, 1021, 2048}) {
    constexpr int windows = 8;
    std::vector<int32_t> ids(windows * n + 2);
    for (auto& t : ids) t = static_cast<int32_t>(rng() % 240000);
    std::vector<ait::host::EngramBatchedTokenWindow> context(n);
    const size_t width = static_cast<size_t>(n) * mc.engram_embed_dim;
    std::vector<uint16_t> out(width), reference(windows * width);
    for (int w = 0; w < windows; ++w) {
      for (int i = 0; i < n; ++i) {
        const auto* p = ids.data() + w * n + i;
        context[i] = {p[0], p[1], p[2]};
      }
      auto st = ait::host::engram_lookup_batched_sync(table, context.data(), n, reference.data() + w * width);
      if (!st) return 1;
    }
    std::vector<double> times;
    for (int i = 0; i < 5 * windows; ++i) {
      const int w = i % windows;
      const auto t0 = std::chrono::steady_clock::now();
      const auto ticket = table.prefetch_async(ids.data(), static_cast<int32_t>(ids.size()), w * n + 2,
                                               n, out.data());
      if (!ticket || !table.wait_ready(ticket)) return 1;
      const auto t1 = std::chrono::steady_clock::now();
      if (!std::equal(out.begin(), out.end(), reference.data() + w * width)) {
        std::cerr << "Lookup mismatch at length " << n << ", window " << w << '\n';
        return 1;
      }
      if (i >= windows) times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    std::cout << n << ',' << (times[15] + times[16]) / 2 << ',' << times[30] << '\n';
  }
}
