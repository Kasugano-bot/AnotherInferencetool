#pragma once

#include <cstdint>

#include "ait/host.h"

namespace ait::host {

// Per-slot 3-token context window {prev2, prev1, cur} for batched B=1..4 decode Engram lookup.
// Out-of-bounds positions (pos < 1 or pos < 2) should be filled with model_cfg.eos_token_id.
struct EngramBatchedTokenWindow {
  int32_t prev2 = 248044;
  int32_t prev1 = 248044;
  int32_t cur = 248044;
};

// Launch one asynchronous batched Engram lookup across `batch_size` independent conversation slots
// (each with its own 2-token history), writing [batch_size, 2048] BF16 into `pinned_out_bf16`.
// In NVMe-BF16 mode, batches ALL missed 4KB pages across all B slots into ONE io_uring call!
uint64_t engram_prefetch_batched_async(EngramTable& table,
                                       const EngramBatchedTokenWindow* windows,
                                       int32_t batch_size,
                                       void* pinned_out_bf16);

// Synchronous fast-path batched lookup (ideal for RamFp8 right before launching a CUDA Graph:
// completes B=1..4 lookups in ~3-8 us with zero worker-thread wakeup latency!).
Status engram_lookup_batched_sync(EngramTable& table,
                                  const EngramBatchedTokenWindow* windows,
                                  int32_t batch_size,
                                  void* pinned_out_bf16);

}  // namespace ait::host
