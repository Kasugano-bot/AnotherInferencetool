// Standalone retention check. Build once per revision against the matching
// ait_host and ait_core libraries. Use a separate process for each mode.
#include "ait/host.h"
#include <cstdint>
#include <iostream>
#include <string>
#include <sys/resource.h>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string mode = argv[1];
  if (mode != "unique" && mode != "replace" && mode != "oversize") return 2;
  ait::RuntimeConfig cfg;
  cfg.radix_ram_target_pct = 0;
  cfg.radix_ram_bytes = 1024;
  cfg.radix_nvme_max_bytes = 0;
  cfg.radix_nvme_dir.clear();
  ait::host::RadixPrefixCache cache;
  if (!cache.init(ait::ModelConfig{}, cfg)) return 1;
  std::vector<int32_t> prompt(8192, 42);
  std::cout << "mode,insertions,ram_bytes,peak_kib\n";
  for (int i = 0; i <= 4096; ++i) {
    if (i) {
      if (mode != "replace") prompt[1] = i;
      std::vector<uint8_t> state(mode == "oversize" ? 2048 : 512), kv(512);
      auto status = cache.insert_snapshot(prompt.data(), prompt.size(), std::move(state), std::move(kv));
      if (!status && mode != "oversize") return 1;
    }
    if (i == 0 || i == 1 || !(i % 1024)) {
      const auto hit = cache.lookup(prompt.data(), prompt.size());
      if (bool(hit.snapshot_id) != (i != 0 && mode != "oversize")) return 1;
      struct rusage usage{};
      if (getrusage(RUSAGE_SELF, &usage)) return 1;
      long kib = usage.ru_maxrss;
#ifdef __APPLE__
      kib /= 1024;
#endif
      std::cout << mode << ',' << i << ',' << cache.stats().l1_ram_bytes << ',' << kib << '\n';
    }
  }
}
