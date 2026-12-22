#include "ait/host.h"

namespace ait::host {

// Scaffold stub for @runtime-host (QSA 256K Hot GPU / Cold Pinned RAM KV Tier Manager).
struct KvTierManager::Impl {};

KvTierManager::KvTierManager() = default;
KvTierManager::~KvTierManager() { shutdown(); }

Status KvTierManager::init(const ModelConfig&, const RuntimeConfig&, PinnedHostPool&) {
  impl_ = std::make_unique<Impl>();
  return Status::ok();
}

void KvTierManager::shutdown() { impl_.reset(); }

Status KvTierManager::archive_blocks_async(int32_t, int32_t, int32_t, int32_t,
                                           const void*, const void*, void*) {
  return Status::ok();
}

Status KvTierManager::resolve_and_fetch_misses(int32_t, int32_t, const int32_t*, int32_t,
                                               int32_t*, void*, void*, void*) {
  return Status::ok();
}

void KvTierManager::reset_sequence(int32_t) {}
KvTierStats KvTierManager::stats() const { return KvTierStats{}; }
uint64_t KvTierManager::cold_ram_bytes() const { return 0; }

}  // namespace ait::host
