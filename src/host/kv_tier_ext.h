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

// ===========================================================================
// Multi-Slot Continuous Batching Paged Tiered KV Helpers (B = 1..4)
//
// Each active (slot_id, logical_blk) maps to a globally unique permanent
// `idx_phys_blk in [0..max_blocks-1]` assigned by SharedPagedBlockAllocator.
// Tier-1 Cold RAM archive and GPU Hot LRU are indexed by `idx_phys_blk`
// (ZERO extra Cold RAM or Hot VRAM across 4 concurrent slots!), while
// `d_all_block_tables[slot_id * max_blocks + logical_blk]` tracks the live
// GPU hot slot (or -1 if cold).
// ===========================================================================
struct KvPagedBlockRef {
  int32_t slot_id = 0;
  int32_t logical_blk = 0;
  int32_t idx_phys_blk = 0;
  bool is_partial = false;  // true if appending into an already-started 4-tok block
};

// Prepare GPU hot slots for an arbitrary batch of (slot, logical, idx_phys) write targets
// across 1..4 slots before qsa_kv_append / qsa_kv_append_batched.
Status kv_tier_prepare_write_slots_paged(KvTierManager& mgr,
                                         int32_t gpu_id,
                                         int32_t qsa_layer_idx,
                                         const KvPagedBlockRef* refs,
                                         int32_t num_refs,
                                         int32_t* d_all_block_tables,
                                         int32_t max_blocks_per_slot,
                                         void* d_hot_k_pool,
                                         void* d_hot_v_pool,
                                         void* d_hot_k_scales,
                                         void* d_hot_v_scales,
                                         void* compute_stream,
                                         std::vector<int32_t>& out_hot_slots,
                                         bool& out_any_evicted);

// Mirror newly written blocks from their assigned GPU hot slots into Tier-1 Cold RAM
// keyed by each block's unique `idx_phys_blk`.
Status kv_tier_archive_blocks_paged(KvTierManager& mgr,
                                    int32_t gpu_id,
                                    int32_t qsa_layer_idx,
                                    const int32_t* idx_phys_blks,
                                    const int32_t* hot_slots,
                                    int32_t num_blocks,
                                    const void* d_hot_k_pool,
                                    const void* d_hot_v_pool,
                                    const void* d_hot_k_scales,
                                    const void* d_hot_v_scales,
                                    void* copy_stream);

// Logical-order snapshot arrays. The caller owns freshly assigned blocks,
// has drained their previous archives, and will synchronize before reuse.
struct KvSnapshotSlice {
  const uint8_t* k;
  const uint8_t* v;
  const uint8_t* ks;
  const uint8_t* vs;
  size_t block_bytes;
  size_t scale_bytes;
};

Status kv_tier_restore_snapshot_paged(KvTierManager& mgr, int32_t gpu_id, int32_t qsa_layer_idx,
                                      const int32_t* phys, const int32_t* hot, int32_t count,
                                      const KvSnapshotSlice& src, void* hot_k, void* hot_v,
                                      void* hot_ks, void* hot_vs, void* stream);

// Resolve cold misses across 1..4 concurrent slots, touching all `h_protected_idx_phys`
// first so resolving one slot's cold miss NEVER evicts any active slot's hot blocks!
Status kv_tier_resolve_misses_paged(KvTierManager& mgr,
                                    int32_t gpu_id,
                                    int32_t qsa_layer_idx,
                                    const KvPagedBlockRef* misses,
                                    int32_t num_misses,
                                    const int32_t* h_protected_idx_phys,
                                    int32_t num_protected,
                                    int32_t* d_all_block_tables,
                                    int32_t max_blocks_per_slot,
                                    void* d_hot_k_pool,
                                    void* d_hot_v_pool,
                                    void* d_hot_k_scales,
                                    void* d_hot_v_scales,
                                    void* copy_stream,
                                    int32_t num_queries = 1);

// Lock-free fast-path stats update when num_misses == 0 (avoids any mutex acquisition!).
void kv_tier_record_hot_hit(KvTierManager& mgr, int32_t num_queries = 1);

// Reclaim hot GPU slots owned by a completed/cancelled conversation's `idx_phys_blks`.
// Resets `evictions_this_seq = 0` automatically when all hot slots become free.
void kv_tier_release_phys_blocks(KvTierManager& mgr,
                                 int32_t gpu_id,
                                 int32_t qsa_layer_idx,
                                 const int32_t* idx_phys_blks,
                                 int32_t num_blocks);

// Resolve all physical IDs in a snapshot under one layer lock.
Status kv_tier_get_hot_slots(const KvTierManager& mgr, int32_t gpu_id, int32_t qsa_layer_idx,
                             const int32_t* phys, int32_t count, int32_t* slots);

// Query current GPU hot slot for a given `idx_phys_blk` (-1 if cold / not resident).
int32_t kv_tier_get_hot_slot(const KvTierManager& mgr,
                             int32_t gpu_id,
                             int32_t qsa_layer_idx,
                             int32_t idx_phys_blk);

// Copy one archived block's K/V (and optional K/V scales) directly from Tier-1 Pinned Cold RAM
// into host snapshot buffers (used when packing Radix snapshots after tiered evictions!).
bool kv_tier_copy_block_from_cold(const KvTierManager& mgr,
                                  int32_t gpu_id,
                                  int32_t qsa_layer_idx,
                                  int32_t idx_phys_blk,
                                  void* dst_k,
                                  void* dst_v,
                                  void* dst_ks,
                                  void* dst_vs);

// ===========================================================================
// Zero-Host-Sync Direct-UVA Cold-KV View & GPU-Only Archive Synchronization
// ===========================================================================
struct KvColdUvaView {
  const void* k_uva_ptr = nullptr;
  const void* v_uva_ptr = nullptr;
  const void* k_scales_uva_ptr = nullptr;
  const void* v_scales_uva_ptr = nullptr;
  int32_t max_phys_blocks = 0;
};

KvColdUvaView kv_tier_get_cold_uva_view(const KvTierManager& mgr,
                                        int32_t gpu_id,
                                        int32_t qsa_layer_idx);

// Copy a contiguous cold prefix while the GPU scores the current
// queries. An empty result asks the caller to keep using the UVA path.
// The caller orders the archive, transfers and staging-buffer reuse.
Status kv_tier_stage_cold_prefix(const KvTierManager& mgr, int32_t gpu_id, int32_t layer_idx,
                                 const int32_t* phys, int32_t block_count, int32_t first_write,
                                 void* stage, size_t capacity, void* stream, KvColdUvaView& out);

// Records a GPU event after archiving written blocks on copy_stream; if any hot slot
// was evicted in prepare_write_slots, inserts a GPU-only cudaStreamWaitEvent(compute_stream, archive_done)
// (ZERO host CPU synchronize!) so cold UVA reads always see freshly archived bytes!
Status kv_tier_sync_archive_to_compute(KvTierManager& mgr,
                                       int32_t gpu_id,
                                       int32_t qsa_layer_idx,
                                       void* copy_stream,
                                       void* compute_stream);

}  // namespace ait::host
