#include "ait/host.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace ait::host {

namespace {

// O(1) array-backed LRU table over a fixed number of GPU hot pool slots.
// Zero dynamic allocations on the hot decode path.
struct LayerHotLru {
  int32_t max_blocks = 0;
  int32_t num_hot_slots = 0;

  // logical_block_id -> gpu hot slot (-1 if cold / unmapped)
  std::vector<int32_t> block_to_slot;
  // gpu hot slot -> logical_block_id (-1 if free)
  std::vector<int32_t> slot_to_block;

  // Intrusive doubly linked list over [0..num_hot_slots-1]
  std::vector<int32_t> prev;
  std::vector<int32_t> next;
  std::vector<int32_t> free_slots;
  int32_t head = -1;  // MRU
  int32_t tail = -1;  // LRU

  void init(int32_t logical_blocks, int32_t hot_slots) {
    max_blocks = logical_blocks;
    num_hot_slots = std::max<int32_t>(1, hot_slots);
    block_to_slot.assign(static_cast<size_t>(max_blocks), -1);
    slot_to_block.assign(static_cast<size_t>(num_hot_slots), -1);
    prev.assign(static_cast<size_t>(num_hot_slots), -1);
    next.assign(static_cast<size_t>(num_hot_slots), -1);
    free_slots.clear();
    free_slots.reserve(static_cast<size_t>(num_hot_slots));
    for (int32_t s = num_hot_slots - 1; s >= 0; --s) {
      free_slots.push_back(s);
    }
    head = -1;
    tail = -1;
  }

  void reset() {
    std::fill(block_to_slot.begin(), block_to_slot.end(), -1);
    std::fill(slot_to_block.begin(), slot_to_block.end(), -1);
    std::fill(prev.begin(), prev.end(), -1);
    std::fill(next.begin(), next.end(), -1);
    free_slots.clear();
    for (int32_t s = num_hot_slots - 1; s >= 0; --s) {
      free_slots.push_back(s);
    }
    head = -1;
    tail = -1;
  }

  void unlink(int32_t slot) {
    const int32_t p = prev[static_cast<size_t>(slot)];
    const int32_t n = next[static_cast<size_t>(slot)];
    if (p >= 0) {
      next[static_cast<size_t>(p)] = n;
    } else if (head == slot) {
      head = n;
    }
    if (n >= 0) {
      prev[static_cast<size_t>(n)] = p;
    } else if (tail == slot) {
      tail = p;
    }
    prev[static_cast<size_t>(slot)] = -1;
    next[static_cast<size_t>(slot)] = -1;
  }

  void push_front(int32_t slot) {
    prev[static_cast<size_t>(slot)] = -1;
    next[static_cast<size_t>(slot)] = head;
    if (head >= 0) {
      prev[static_cast<size_t>(head)] = slot;
    } else {
      tail = slot;
    }
    head = slot;
  }

  void touch(int32_t slot) {
    if (slot == head || slot < 0) return;
    unlink(slot);
    push_front(slot);
  }

  // Acquire a slot for `logical_block`. Returns slot index and sets `evicted_block_out`
  // to the displaced logical block ID (or -1 if a free slot was used).
  int32_t acquire_slot(int32_t logical_block, int32_t& evicted_block_out) {
    evicted_block_out = -1;
    int32_t slot = -1;
    if (!free_slots.empty()) {
      slot = free_slots.back();
      free_slots.pop_back();
    } else {
      slot = tail;
      unlink(slot);
      evicted_block_out = slot_to_block[static_cast<size_t>(slot)];
      if (evicted_block_out >= 0 && evicted_block_out < max_blocks) {
        block_to_slot[static_cast<size_t>(evicted_block_out)] = -1;
      }
    }
    slot_to_block[static_cast<size_t>(slot)] = logical_block;
    if (logical_block >= 0 && logical_block < max_blocks) {
      block_to_slot[static_cast<size_t>(logical_block)] = slot;
    }
    push_front(slot);
    return slot;
  }
};

}  // namespace

struct KvTierManager::Impl {
  ModelConfig model_cfg;
  RuntimeConfig rt_cfg;
  PinnedHostPool* pinned_pool = nullptr;

  bool is_tiered = false;
  int32_t num_qsa_layers = 10;
  int32_t max_blocks = 65536;
  size_t block_bytes_per_tensor = 0;  // K or V bytes per single logical block per GPU
  int32_t hot_slots_per_layer = 0;

  struct PerLayerState {
    LayerHotLru lru;
    PinnedHostPool::Allocation cold_k;
    PinnedHostPool::Allocation cold_v;
    PinnedHostPool::Allocation bt_stage;  // Small pinned staging for d_block_table updates
  };

  // [gpu_idx 0..1][qsa_layer_idx 0..num_qsa_layers-1]
  std::array<std::vector<PerLayerState>, 2> layers;
  uint64_t cold_ram_allocated = 0;

  mutable std::mutex mu;
  uint64_t total_block_lookups = 0;
  uint64_t hot_hits = 0;
  uint64_t cold_fetches = 0;
  uint64_t evictions = 0;
  double total_miss_fetch_us = 0.0;

  size_t compute_block_bytes() const {
    const int32_t kv_heads_local = std::max<int32_t>(1, model_cfg.qsa_num_key_value_heads / 2);
    const size_t elems = static_cast<size_t>(model_cfg.qsa_block_size) *
                         static_cast<size_t>(kv_heads_local) *
                         static_cast<size_t>(model_cfg.qsa_head_dim);
    switch (rt_cfg.kv_mode) {
      case KvMode::Fp4Vram:
        return (elems + 1) / 2;  // 512 B/block
      case KvMode::Fp8Vram:
      case KvMode::Fp8Tiered:
        return elems;  // 1024 B/block
      case KvMode::Bf16Tiered:
        return elems * 2;  // 2048 B/block
    }
    return elems;
  }

  Status ensure_cold_allocated(int gpu_idx, int layer_idx) {
    auto& st = layers[static_cast<size_t>(gpu_idx)][static_cast<size_t>(layer_idx)];
    if (st.cold_k.host_ptr != nullptr) return Status::ok();
    if (!pinned_pool) return Status::error("KvTierManager has no PinnedHostPool");

    const size_t tensor_bytes = static_cast<size_t>(max_blocks) * block_bytes_per_tensor;
    const std::string prefix = "kv_cold_g" + std::to_string(gpu_idx) + "_l" + std::to_string(layer_idx);
    Status s = pinned_pool->allocate(tensor_bytes, false, prefix + "_k", st.cold_k);
    if (!s) return s;
    s = pinned_pool->allocate(tensor_bytes, false, prefix + "_v", st.cold_v);
    if (!s) {
      pinned_pool->free(st.cold_k.host_ptr);
      st.cold_k = {};
      return s;
    }
    // 4096-entry pinned staging array for int32 block_table updates.
    s = pinned_pool->allocate(4096 * sizeof(int32_t), false, prefix + "_bt", st.bt_stage);
    if (!s) {
      pinned_pool->free(st.cold_k.host_ptr);
      pinned_pool->free(st.cold_v.host_ptr);
      st.cold_k = {};
      st.cold_v = {};
      return s;
    }
    cold_ram_allocated += 2ULL * tensor_bytes + 4096ULL * sizeof(int32_t);
    return Status::ok();
  }
};

KvTierManager::KvTierManager() = default;
KvTierManager::~KvTierManager() { shutdown(); }

Status KvTierManager::init(const ModelConfig& model_cfg,
                           const RuntimeConfig& rt_cfg,
                           PinnedHostPool& pinned_pool) {
  shutdown();
  impl_ = std::make_unique<Impl>();
  impl_->model_cfg = model_cfg;
  impl_->model_cfg.ensure_default_layer_types();
  impl_->rt_cfg = rt_cfg;
  impl_->pinned_pool = &pinned_pool;

  // Allocate 10 main QSA layers + 1 MTP QSA layer (11 total when MTP is enabled, per #15).
  const int32_t base_qsa = std::max<int32_t>(1, impl_->model_cfg.num_qsa_layers());
  const int32_t mtp_qsa = (impl_->model_cfg.num_nextn_predict_layers > 0) ? 1 : 0;
  impl_->num_qsa_layers = base_qsa + mtp_qsa;
  const int32_t blk_sz = std::max<int32_t>(1, impl_->model_cfg.qsa_block_size);
  impl_->max_blocks = static_cast<int32_t>((rt_cfg.max_context + static_cast<uint32_t>(blk_sz) - 1) /
                                           static_cast<uint32_t>(blk_sz));
  impl_->block_bytes_per_tensor = impl_->compute_block_bytes();
  impl_->is_tiered = (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);

  if (impl_->is_tiered) {
    // Strictly cap per-GPU Hot KV pool to rt_cfg.hot_kv_bytes_per_gpu (<= 0.50 GiB/GPU).
    const uint64_t capped_hot_bytes =
        std::min<uint64_t>(rt_cfg.hot_kv_bytes_per_gpu, 512ULL * 1024ULL * 1024ULL);
    const uint64_t per_layer_bytes = capped_hot_bytes / static_cast<uint64_t>(impl_->num_qsa_layers);
    const uint64_t bytes_per_kv_pair = 2ULL * impl_->block_bytes_per_tensor;
    impl_->hot_slots_per_layer =
        static_cast<int32_t>(std::max<uint64_t>(16, per_layer_bytes / bytes_per_kv_pair));
    impl_->hot_slots_per_layer = std::min<int32_t>(impl_->hot_slots_per_layer, impl_->max_blocks);
  } else {
    impl_->hot_slots_per_layer = impl_->max_blocks;
  }

  for (int g = 0; g < 2; ++g) {
    impl_->layers[static_cast<size_t>(g)].resize(static_cast<size_t>(impl_->num_qsa_layers));
    for (int l = 0; l < impl_->num_qsa_layers; ++l) {
      impl_->layers[static_cast<size_t>(g)][static_cast<size_t>(l)].lru.init(
          impl_->max_blocks, impl_->hot_slots_per_layer);
    }
  }
  return Status::ok();
}

void KvTierManager::shutdown() {
  if (!impl_) return;
  if (impl_->pinned_pool) {
    for (int g = 0; g < 2; ++g) {
      for (auto& st : impl_->layers[static_cast<size_t>(g)]) {
        if (st.cold_k.host_ptr) impl_->pinned_pool->free(st.cold_k.host_ptr);
        if (st.cold_v.host_ptr) impl_->pinned_pool->free(st.cold_v.host_ptr);
        if (st.bt_stage.host_ptr) impl_->pinned_pool->free(st.bt_stage.host_ptr);
      }
    }
  }
  impl_.reset();
}

Status KvTierManager::archive_blocks_async(int32_t gpu_id,
                                           int32_t qsa_layer_idx,
                                           int32_t first_block_id,
                                           int32_t num_blocks,
                                           const void* d_k_src,
                                           const void* d_v_src,
                                           void* copy_stream) {
  if (!impl_) return Status::error("KvTierManager not initialized");
  if (num_blocks <= 0) return Status::ok();
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= impl_->num_qsa_layers) {
    return Status::error("KvTierManager::archive_blocks_async invalid gpu_id or qsa_layer_idx");
  }
  if (first_block_id < 0 || first_block_id + num_blocks > impl_->max_blocks) {
    return Status::error("KvTierManager::archive_blocks_async block range out of bounds");
  }

  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->is_tiered) {
    // Full VRAM mode: direct 1:1 mapping in hot pool, zero cold D2H traffic needed.
    auto& lru = impl_->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)].lru;
    for (int32_t b = first_block_id; b < first_block_id + num_blocks; ++b) {
      lru.block_to_slot[static_cast<size_t>(b)] = b;
      lru.slot_to_block[static_cast<size_t>(b)] = b;
    }
    return Status::ok();
  }

  Status st = impl_->ensure_cold_allocated(gpu_id, qsa_layer_idx);
  if (!st) return st;

  auto& layer = impl_->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
  const size_t offset = static_cast<size_t>(first_block_id) * impl_->block_bytes_per_tensor;
  const size_t nbytes = static_cast<size_t>(num_blocks) * impl_->block_bytes_per_tensor;

  if (d_k_src) {
    st = cuda_memcpy_async(static_cast<uint8_t*>(layer.cold_k.host_ptr) + offset,
                           d_k_src, nbytes,
                           MemorySpace::PinnedHost, MemorySpace::Device, copy_stream);
    if (!st) return st;
  }
  if (d_v_src) {
    st = cuda_memcpy_async(static_cast<uint8_t*>(layer.cold_v.host_ptr) + offset,
                           d_v_src, nbytes,
                           MemorySpace::PinnedHost, MemorySpace::Device, copy_stream);
    if (!st) return st;
  }

  // Track newly appended blocks as MRU in the hot pool (evicting oldest if full).
  for (int32_t b = first_block_id; b < first_block_id + num_blocks; ++b) {
    int32_t existing = layer.lru.block_to_slot[static_cast<size_t>(b)];
    if (existing >= 0) {
      layer.lru.touch(existing);
    } else {
      int32_t evicted = -1;
      layer.lru.acquire_slot(b, evicted);
      if (evicted >= 0) ++impl_->evictions;
    }
  }
  return Status::ok();
}

Status KvTierManager::resolve_and_fetch_misses(int32_t gpu_id,
                                               int32_t qsa_layer_idx,
                                               const int32_t* h_miss_block_ids,
                                               int32_t num_misses,
                                               int32_t* d_block_table,
                                               void* d_hot_k_pool,
                                               void* d_hot_v_pool,
                                               void* copy_stream) {
  if (!impl_) return Status::error("KvTierManager not initialized");
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= impl_->num_qsa_layers) {
    return Status::error("KvTierManager::resolve_and_fetch_misses invalid gpu_id or qsa_layer_idx");
  }

  std::lock_guard<std::mutex> lock(impl_->mu);
  const int32_t budget_blocks = impl_->model_cfg.qsa_top_k_blocks;
  if (num_misses <= 0 || !h_miss_block_ids || !impl_->is_tiered) {
    impl_->total_block_lookups += static_cast<uint64_t>(budget_blocks);
    impl_->hot_hits += static_cast<uint64_t>(budget_blocks);
    return Status::ok();
  }

  Status st = impl_->ensure_cold_allocated(gpu_id, qsa_layer_idx);
  if (!st) return st;

  const auto t0 = std::chrono::steady_clock::now();
  auto& layer = impl_->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
  auto* stage_i32 = static_cast<int32_t*>(layer.bt_stage.host_ptr);
  size_t stage_idx = 0;

  uint64_t fetched_now = 0;
  for (int32_t i = 0; i < num_misses; ++i) {
    const int32_t logical_id = h_miss_block_ids[i];
    if (logical_id < 0 || logical_id >= impl_->max_blocks) continue;

    // Already hot? Just touch LRU.
    int32_t existing = layer.lru.block_to_slot[static_cast<size_t>(logical_id)];
    if (existing >= 0) {
      layer.lru.touch(existing);
      continue;
    }

    int32_t evicted_logical = -1;
    const int32_t slot = layer.lru.acquire_slot(logical_id, evicted_logical);
    if (evicted_logical >= 0) {
      ++impl_->evictions;
      if (d_block_table && stage_i32 && stage_idx < 4096) {
        stage_i32[stage_idx] = -1;
        st = cuda_memcpy_async(d_block_table + evicted_logical, &stage_i32[stage_idx],
                               sizeof(int32_t), MemorySpace::Device, MemorySpace::PinnedHost,
                               copy_stream);
        if (!st) return st;
        ++stage_idx;
      }
    }

    const size_t cold_off = static_cast<size_t>(logical_id) * impl_->block_bytes_per_tensor;
    const size_t hot_off = static_cast<size_t>(slot) * impl_->block_bytes_per_tensor;
    if (d_hot_k_pool) {
      st = cuda_memcpy_async(static_cast<uint8_t*>(d_hot_k_pool) + hot_off,
                             static_cast<const uint8_t*>(layer.cold_k.host_ptr) + cold_off,
                             impl_->block_bytes_per_tensor,
                             MemorySpace::Device, MemorySpace::PinnedHost, copy_stream);
      if (!st) return st;
    }
    if (d_hot_v_pool) {
      st = cuda_memcpy_async(static_cast<uint8_t*>(d_hot_v_pool) + hot_off,
                             static_cast<const uint8_t*>(layer.cold_v.host_ptr) + cold_off,
                             impl_->block_bytes_per_tensor,
                             MemorySpace::Device, MemorySpace::PinnedHost, copy_stream);
      if (!st) return st;
    }
    if (d_block_table && stage_i32 && stage_idx < 4096) {
      stage_i32[stage_idx] = slot;
      st = cuda_memcpy_async(d_block_table + logical_id, &stage_i32[stage_idx],
                             sizeof(int32_t), MemorySpace::Device, MemorySpace::PinnedHost,
                             copy_stream);
      if (!st) return st;
      ++stage_idx;
    }
    ++fetched_now;
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double fetch_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

  const uint64_t step_total =
      std::max<uint64_t>(static_cast<uint64_t>(budget_blocks), fetched_now);
  impl_->total_block_lookups += step_total;
  impl_->hot_hits += (step_total - fetched_now);
  impl_->cold_fetches += fetched_now;
  if (fetched_now > 0) {
    impl_->total_miss_fetch_us += fetch_us;
  }
  return Status::ok();
}

void KvTierManager::reset_sequence(int32_t) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  for (int g = 0; g < 2; ++g) {
    for (auto& layer : impl_->layers[static_cast<size_t>(g)]) {
      layer.lru.reset();
    }
  }
}

KvTierStats KvTierManager::stats() const {
  KvTierStats st;
  if (!impl_) return st;
  std::lock_guard<std::mutex> lock(impl_->mu);
  st.total_block_lookups = impl_->total_block_lookups;
  st.hot_hits = impl_->hot_hits;
  st.cold_fetches = impl_->cold_fetches;
  st.evictions = impl_->evictions;
  if (impl_->total_block_lookups > 0) {
    st.hot_hit_rate = static_cast<double>(impl_->hot_hits) /
                      static_cast<double>(impl_->total_block_lookups);
  } else {
    st.hot_hit_rate = 1.0;
  }
  if (impl_->cold_fetches > 0) {
    st.avg_miss_fetch_us = impl_->total_miss_fetch_us / static_cast<double>(impl_->cold_fetches);
  }
  return st;
}

uint64_t KvTierManager::cold_ram_bytes() const {
  if (!impl_) return 0;
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->cold_ram_allocated;
}

}  // namespace ait::host
