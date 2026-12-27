#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ait::host {

// ===========================================================================
// Shared Dynamic 256K Paged Physical Block Allocator (ZERO Extra KV VRAM)
//
// Manages ONE shared pool of `total_physical_blocks` (e.g. 65,536 = 256K / 4)
// across `max_slots` (1..4) concurrent continuous-batching slots:
//   - Single active conversation (B=1) from idle receives contiguous identity
//     blocks 0, 1, 2, ... up to ALL `total_physical_blocks` (full 256K!).
//   - Multiple concurrent conversations (B=2..4) dynamically allocate physical
//     blocks on demand and immediately return them on completion/cancellation.
//   - When all slots become idle (`allocated_total() == 0`), the allocator
//     resets in O(1) so future B=1 runs regain contiguous block locality.
// ===========================================================================
class SharedPagedBlockAllocator {
 public:
  SharedPagedBlockAllocator() = default;

  void init(int32_t max_slots, int32_t total_physical_blocks) {
    max_slots_ = std::max<int32_t>(1, max_slots);
    total_blocks_ = std::max<int32_t>(1, total_physical_blocks);
    slot_tables_.assign(static_cast<size_t>(max_slots_),
                        std::vector<int32_t>(static_cast<size_t>(total_blocks_), -1));
    slot_num_blocks_.assign(static_cast<size_t>(max_slots_), 0);
    recycled_free_.clear();
    recycled_free_.reserve(static_cast<size_t>(total_blocks_));
    next_fresh_block_ = 0;
    allocated_total_ = 0;
  }

  void reset_all() {
    for (auto& tbl : slot_tables_) {
      std::fill(tbl.begin(), tbl.end(), -1);
    }
    std::fill(slot_num_blocks_.begin(), slot_num_blocks_.end(), 0);
    recycled_free_.clear();
    next_fresh_block_ = 0;
    allocated_total_ = 0;
  }

  int32_t max_slots() const { return max_slots_; }
  int32_t total_blocks() const { return total_blocks_; }
  int32_t allocated_total() const { return allocated_total_; }
  int32_t free_blocks() const { return total_blocks_ - allocated_total_; }

  int32_t slot_blocks(int32_t slot_id) const {
    if (slot_id < 0 || slot_id >= max_slots_) return 0;
    return slot_num_blocks_[static_cast<size_t>(slot_id)];
  }

  int32_t get_phys(int32_t slot_id, int32_t logical_blk) const {
    if (slot_id < 0 || slot_id >= max_slots_ || logical_blk < 0 || logical_blk >= total_blocks_) {
      return -1;
    }
    return slot_tables_[static_cast<size_t>(slot_id)][static_cast<size_t>(logical_blk)];
  }

  const int32_t* slot_table_data(int32_t slot_id) const {
    if (slot_id < 0 || slot_id >= max_slots_) return nullptr;
    return slot_tables_[static_cast<size_t>(slot_id)].data();
  }

  // Admission check for a new request needing `prompt_blocks`:
  //   - When no other slot is active (`active_slots == 0`), allow up to the full
  //     256K pool (`free_blocks >= prompt_blocks`) so B=1 256K never deadlocks.
  //   - When other slots are active (`active_slots > 0`), require `headroom_blocks`
  //     (default 64 = 256 tokens) of spare physical blocks so active chats never starve.
  bool can_admit(int32_t prompt_blocks,
                 int32_t active_slots,
                 int32_t headroom_blocks = 64) const {
    if (prompt_blocks < 0 || prompt_blocks > total_blocks_) return false;
    if (active_slots <= 0) {
      return free_blocks() >= prompt_blocks;
    }
    const int32_t eff_headroom =
        std::min<int32_t>(std::max<int32_t>(0, headroom_blocks),
                          std::max<int32_t>(0, total_blocks_ - prompt_blocks));
    return free_blocks() >= (prompt_blocks + eff_headroom);
  }

  // Transactionally ensure `slot_id` owns physical blocks for logical [0 .. required_logical_blocks).
  // On success: sets `out_first_new_logical` and `out_new_count` to the newly allocated range
  // (0 if already sufficient) and returns true.
  // On failure (insufficient free blocks): leaves all state untouched and returns false.
  bool ensure_blocks(int32_t slot_id,
                     int32_t required_logical_blocks,
                     int32_t& out_first_new_logical,
                     int32_t& out_new_count) {
    out_first_new_logical = 0;
    out_new_count = 0;
    if (slot_id < 0 || slot_id >= max_slots_) return false;
    if (required_logical_blocks < 0 || required_logical_blocks > total_blocks_) return false;

    const int32_t cur = slot_num_blocks_[static_cast<size_t>(slot_id)];
    if (required_logical_blocks <= cur) {
      out_first_new_logical = cur;
      out_new_count = 0;
      return true;
    }

    const int32_t delta = required_logical_blocks - cur;
    if (free_blocks() < delta) return false;

    auto& tbl = slot_tables_[static_cast<size_t>(slot_id)];
    for (int32_t lb = cur; lb < required_logical_blocks; ++lb) {
      int32_t phys = -1;
      if (!recycled_free_.empty()) {
        phys = recycled_free_.back();
        recycled_free_.pop_back();
      } else {
        phys = next_fresh_block_++;
      }
      tbl[static_cast<size_t>(lb)] = phys;
      ++allocated_total_;
    }
    slot_num_blocks_[static_cast<size_t>(slot_id)] = required_logical_blocks;
    out_first_new_logical = cur;
    out_new_count = delta;
    return true;
  }

  // Release all physical blocks owned by `slot_id`, optionally outputting the freed
  // physical IDs (for KvTierManager hot-slot reclamation).
  void free_slot(int32_t slot_id, std::vector<int32_t>* out_freed_phys = nullptr) {
    if (out_freed_phys) out_freed_phys->clear();
    if (slot_id < 0 || slot_id >= max_slots_) return;

    const int32_t count = slot_num_blocks_[static_cast<size_t>(slot_id)];
    if (count <= 0) return;

    auto& tbl = slot_tables_[static_cast<size_t>(slot_id)];
    if (out_freed_phys) out_freed_phys->reserve(static_cast<size_t>(count));
    const auto first_recycled = recycled_free_.size();
    for (int32_t lb = 0; lb < count; ++lb) {
      const int32_t phys = tbl[static_cast<size_t>(lb)];
      if (phys >= 0) {
        if (out_freed_phys) out_freed_phys->push_back(phys);
        recycled_free_.push_back(phys);
        tbl[static_cast<size_t>(lb)] = -1;
        --allocated_total_;
      }
    }
    slot_num_blocks_[static_cast<size_t>(slot_id)] = 0;

    // O(1) defragmentation when all slots become idle so next B=1 gets identity 0,1,2,...
    if (allocated_total_ == 0) {
      recycled_free_.clear();
      next_fresh_block_ = 0;
    } else {
      // Reuse each released run in forward order to coalesce host/device copies.
      std::reverse(recycled_free_.begin() + first_recycled, recycled_free_.end());
    }
  }

 private:
  int32_t max_slots_ = 4;
  int32_t total_blocks_ = 65536;
  std::vector<std::vector<int32_t>> slot_tables_;
  std::vector<int32_t> slot_num_blocks_;
  std::vector<int32_t> recycled_free_;
  int32_t next_fresh_block_ = 0;
  int32_t allocated_total_ = 0;
};

}  // namespace ait::host
