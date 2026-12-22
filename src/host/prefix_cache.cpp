#include "ait/host.h"

namespace ait::host {

// Scaffold stub for @runtime-host (Two-Tier RAM + NVMe Radix Prefix & DeltaNet/QSA Snapshot Cache).
struct RadixPrefixCache::Impl {};

RadixPrefixCache::RadixPrefixCache() = default;
RadixPrefixCache::~RadixPrefixCache() { shutdown(); }

Status RadixPrefixCache::init(const ModelConfig&, const RuntimeConfig&) {
  impl_ = std::make_unique<Impl>();
  return Status::ok();
}

void RadixPrefixCache::shutdown() { impl_.reset(); }

PrefixMatchResult RadixPrefixCache::lookup(const int32_t*, int32_t) const {
  return PrefixMatchResult{};
}

Status RadixPrefixCache::restore_snapshot(uint64_t, void*, size_t, void*, size_t) {
  return Status::error("RadixPrefixCache not yet implemented (owned by @runtime-host)");
}

Status RadixPrefixCache::insert_snapshot(const int32_t*, int32_t, const void*, size_t,
                                         const void*, size_t) {
  return Status::ok();
}

RadixCacheStats RadixPrefixCache::stats() const { return RadixCacheStats{}; }

}  // namespace ait::host
