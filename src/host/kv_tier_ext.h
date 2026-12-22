#pragma once

#include <cstdint>
#include <vector>

#include "ait/host.h"

namespace ait::host {

// Prepare GPU hot slots for logical blocks [first_block_id, first_block_id + num_blocks)
// BEFORE qsa_kv_append executes on compute_stream.
// - Updates d_block_table on compute_stream (-1 for evicted blocks, slot for new blocks).
// - If `first_block_partial` is true and first_block_id was previously evicted, restores its
//   already-written tokens + scales from Tier-1 cold archive into its newly acquired slot
//   on compute_stream before qsa_kv_append appends the remaining tokens of that block.
// - Outputs exact assigned hot slot indices in `out_slots`.
// - Sets `out_any_evicted = true` if any occupied slot was evicted.
Status kv_tier_prepare_write_slots(KvTierManager& mgr,
                                   int32_t gpu_id,
                                   int32_t qsa_layer_idx,
                                   int32_t first_block_id,
                                   int32_t num_blocks,
                                   bool first_block_partial,
                                   int32_t* d_block_table,
                                   void* d_hot_k_pool,
                                   void* d_hot_v_pool,
                                   void* d_hot_k_scales,
                                   void* d_hot_v_scales,
                                   void* compute_stream,
                                   std::vector<int32_t>& out_slots,
                                   bool& out_any_evicted);

// Mirror newly written blocks [first_block_id, first_block_id + assigned_slots.size())
// from their exact assigned GPU hot slots (K/V pools AND K/V scales) into Tier-1 Pinned RAM.
Status kv_tier_archive_blocks_with_scales(KvTierManager& mgr,
                                          int32_t gpu_id,
                                          int32_t qsa_layer_idx,
                                          int32_t first_block_id,
                                          const std::vector<int32_t>& assigned_slots,
                                          const void* d_hot_k_pool,
                                          const void* d_hot_v_pool,
                                          const void* d_hot_k_scales,
                                          const void* d_hot_v_scales,
                                          void* copy_stream);

// True if this (gpu, qsa_layer) has evicted at least one block in the current sequence,
// meaning cold misses are possible and d_miss_cnt must be checked.
bool kv_tier_has_evictions(const KvTierManager& mgr, int32_t gpu_id, int32_t qsa_layer_idx);

// Resolve cold misses reported by qsa_indexer_topk, restoring BOTH K/V pools AND K/V scales
// into GPU hot slots and patching d_block_table on copy_stream.
// Touches `h_protected_blocks` in LRU beforehand so hot blocks needed by the current query
// are never evicted during miss resolution.
Status kv_tier_resolve_misses_with_scales(KvTierManager& mgr,
                                          int32_t gpu_id,
                                          int32_t qsa_layer_idx,
                                          const int32_t* h_miss_block_ids,
                                          int32_t num_misses,
                                          const int32_t* h_protected_blocks,
                                          int32_t num_protected,
                                          int32_t* d_block_table,
                                          void* d_hot_k_pool,
                                          void* d_hot_v_pool,
                                          void* d_hot_k_scales,
                                          void* d_hot_v_scales,
                                          void* copy_stream);

// Synchronize CPU LRU state and Tier-1 cold archive after restoring a Radix prefix snapshot.
Status kv_tier_restore_from_block_table(KvTierManager& mgr,
                                        int32_t gpu_id,
                                        int32_t qsa_layer_idx,
                                        const int32_t* h_block_table,
                                        int32_t num_blocks,
                                        const void* d_hot_k_pool,
                                        const void* d_hot_v_pool,
                                        const void* d_hot_k_scales,
                                        const void* d_hot_v_scales,
                                        void* copy_stream);

}  // namespace ait::host
