#include "ait/host.h"

namespace ait::host {

// Scaffold stub for @runtime-host (Tier-1 RAM FP8 & Tier-2 NVMe BF16 Layer-1 PLE/Engram table).
struct EngramTable::Impl {};

EngramTable::EngramTable() = default;
EngramTable::~EngramTable() { shutdown(); }

Status EngramTable::init(const ModelConfig&, const RuntimeConfig&, const PackLoader&,
                         PinnedHostPool&) {
  impl_ = std::make_unique<Impl>();
  return Status::ok();
}

void EngramTable::shutdown() { impl_.reset(); }

uint64_t EngramTable::prefetch_async(const int32_t*, int32_t, int32_t, int32_t, void*) {
  return 0;
}

Status EngramTable::wait_ready(uint64_t) { return Status::ok(); }

EngramLookupStats EngramTable::stats() const { return EngramLookupStats{}; }
uint64_t EngramTable::ram_usage_bytes() const { return 0; }

}  // namespace ait::host
