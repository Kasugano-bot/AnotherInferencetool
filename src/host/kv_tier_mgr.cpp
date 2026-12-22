#include "ait/host.h"
#include "kv_tier_ext.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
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

  // Bind an exact (logical_block -> slot) pair (used when restoring a Radix snapshot).
  void bind_exact(int32_t logical_block, int32_t slot) {
    if (logical_block < 0 || logical_block >= max_blocks || slot < 0 || slot >= num_hot_slots) {
      return;
    }
    // Remove slot from free_slots if present
    auto it = std::find(free_slots.begin(), free_slots.end(), slot);
    if (it != free_slots.end()) {
      free_slots.erase(it);
    } else if (slot_to_block[static_cast<size_t>(slot)] >= 0) {
      unlink(slot);
      block_to_slot[static_cast<size_t>(slot_to_block[static_cast<size_t>(slot)])] = -1;
    }
    slot_to_block[static_cast<size_t>(slot)] = logical_block;
    block_to_slot[static_cast<size_t>(logical_block)] = slot;
    push_front(slot);
  }
};

struct KvTierState {
  ModelConfig model_cfg;
  RuntimeConfig rt_cfg;
  PinnedHostPool* pinned_pool = nullptr;

  bool is_tiered = false;
  int32_t num_qsa_layers = 10;
  int32_t max_blocks = 65536;
  size_t block_bytes_per_tensor = 0;  // K or V bytes per single logical block per GPU
  size_t scale_bytes_per_block = 0;   // K or V scale bytes per single logical block per GPU
  int32_t hot_slots_per_layer = 0;

  // Immutable pinned constants for race-free async d_block_table scalar patches
  PinnedHostPool::Allocation k_neg_one;   // 1 x int32_t == -1
  PinnedHostPool::Allocation k_slot_ids;  // [hot_slots_per_layer] int32_t == 0, 1, ...

  struct PerLayerState {
    LayerHotLru lru;
    PinnedHostPool::Allocation cold_k;
    PinnedHostPool::Allocation cold_v;
    PinnedHostPool::Allocation cold_k_scales;
    PinnedHostPool::Allocation cold_v_scales;
    PinnedHostPool::Allocation h_block_table;  // Pinned shadow copy [max_blocks] int32_t
    uint64_t evictions_this_seq = 0;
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

  size_t compute_scale_bytes() const {
    const int32_t kv_heads_local = std::max<int32_t>(1, model_cfg.qsa_num_key_value_heads / 2);
    const int32_t blk_sz = std::max<int32_t>(1, model_cfg.qsa_block_size);
    size_t scales_per_tok = 0;
    switch (rt_cfg.kv_mode) {
      case KvMode::Fp4Vram:
        scales_per_tok = static_cast<size_t>(model_cfg.qsa_head_dim) / 16;
        break;
      case KvMode::Fp8Vram:
      case KvMode::Fp8Tiered:
        scales_per_tok = 1;
        break;
      case KvMode::Bf16Tiered:
        scales_per_tok = 0;
        break;
    }
    return static_cast<size_t>(kv_heads_local) * static_cast<size_t>(blk_sz) * scales_per_tok * 2ULL;
  }

  Status ensure_constants_allocated() {
    if (k_neg_one.host_ptr != nullptr) return Status::ok();
    if (!pinned_pool) return Status::error("KvTierManager has no PinnedHostPool");
    Status s = pinned_pool->allocate(sizeof(int32_t), false, "kv_bt_neg_one", k_neg_one);
    if (!s) return s;
    *static_cast<int32_t*>(k_neg_one.host_ptr) = -1;

    const size_t ids_bytes = static_cast<size_t>(hot_slots_per_layer) * sizeof(int32_t);
    s = pinned_pool->allocate(ids_bytes, false, "kv_bt_slot_ids", k_slot_ids);
    if (!s) {
      pinned_pool->free(k_neg_one.host_ptr);
      k_neg_one = {};
      return s;
    }
    auto* ids = static_cast<int32_t*>(k_slot_ids.host_ptr);
    for (int32_t i = 0; i < hot_slots_per_layer; ++i) ids[i] = i;
    cold_ram_allocated += sizeof(int32_t) + ids_bytes;
    return Status::ok();
  }

  Status ensure_cold_allocated(int gpu_idx, int layer_idx) {
    auto& st = layers[static_cast<size_t>(gpu_idx)][static_cast<size_t>(layer_idx)];
    if (st.cold_k.host_ptr != nullptr) return Status::ok();
    if (!pinned_pool) return Status::error("KvTierManager has no PinnedHostPool");

    Status s = ensure_constants_allocated();
    if (!s) return s;

    const size_t tensor_bytes = static_cast<size_t>(max_blocks) * block_bytes_per_tensor;
    const size_t scale_bytes = static_cast<size_t>(max_blocks) * scale_bytes_per_block;
    const size_t bt_bytes = static_cast<size_t>(max_blocks) * sizeof(int32_t);
    const std::string prefix = "kv_cold_g" + std::to_string(gpu_idx) + "_l" + std::to_string(layer_idx);

    auto cleanup = [&]() {
      if (st.cold_k.host_ptr) { pinned_pool->free(st.cold_k.host_ptr); st.cold_k = {}; }
      if (st.cold_v.host_ptr) { pinned_pool->free(st.cold_v.host_ptr); st.cold_v = {}; }
      if (st.cold_k_scales.host_ptr) { pinned_pool->free(st.cold_k_scales.host_ptr); st.cold_k_scales = {}; }
      if (st.cold_v_scales.host_ptr) { pinned_pool->free(st.cold_v_scales.host_ptr); st.cold_v_scales = {}; }
      if (st.h_block_table.host_ptr) { pinned_pool->free(st.h_block_table.host_ptr); st.h_block_table = {}; }
    };

    s = pinned_pool->allocate(tensor_bytes, false, prefix + "_k", st.cold_k);
    if (!s) { cleanup(); return s; }
    s = pinned_pool->allocate(tensor_bytes, false, prefix + "_v", st.cold_v);
    if (!s) { cleanup(); return s; }
    if (scale_bytes > 0) {
      s = pinned_pool->allocate(scale_bytes, false, prefix + "_ks", st.cold_k_scales);
      if (!s) { cleanup(); return s; }
      s = pinned_pool->allocate(scale_bytes, false, prefix + "_vs", st.cold_v_scales);
      if (!s) { cleanup(); return s; }
    }
    s = pinned_pool->allocate(bt_bytes, false, prefix + "_bt", st.h_block_table);
    if (!s) { cleanup(); return s; }
    std::memset(st.h_block_table.host_ptr, 0xFF, bt_bytes);  // Initialize all entries to -1

    cold_ram_allocated += 2ULL * tensor_bytes + 2ULL * scale_bytes + bt_bytes;
    return Status::ok();
  }

  Status copy_cold_block_to_hot(const PerLayerState& layer,
                                int32_t logical_id,
                                int32_t slot,
                                void* d_hot_k_pool,
                                void* d_hot_v_pool,
                                void* d_hot_k_scales,
                                void* d_hot_v_scales,
                                void* stream) const {
    const size_t cold_off = static_cast<size_t>(logical_id) * block_bytes_per_tensor;
    const size_t hot_off = static_cast<size_t>(slot) * block_bytes_per_tensor;
    Status st;
    if (d_hot_k_pool) {
      st = cuda_memcpy_async(static_cast<uint8_t*>(d_hot_k_pool) + hot_off,
                             static_cast<const uint8_t*>(layer.cold_k.host_ptr) + cold_off,
                             block_bytes_per_tensor,
                             MemorySpace::Device, MemorySpace::PinnedHost, stream);
      if (!st) return st;
    }
    if (d_hot_v_pool) {
      st = cuda_memcpy_async(static_cast<uint8_t*>(d_hot_v_pool) + hot_off,
                             static_cast<const uint8_t*>(layer.cold_v.host_ptr) + cold_off,
                             block_bytes_per_tensor,
                             MemorySpace::Device, MemorySpace::PinnedHost, stream);
      if (!st) return st;
    }
    if (scale_bytes_per_block > 0) {
      const size_t sc_cold_off = static_cast<size_t>(logical_id) * scale_bytes_per_block;
      const size_t sc_hot_off = static_cast<size_t>(slot) * scale_bytes_per_block;
      if (d_hot_k_scales && layer.cold_k_scales.host_ptr) {
        st = cuda_memcpy_async(static_cast<uint8_t*>(d_hot_k_scales) + sc_hot_off,
                               static_cast<const uint8_t*>(layer.cold_k_scales.host_ptr) + sc_cold_off,
                               scale_bytes_per_block,
                               MemorySpace::Device, MemorySpace::PinnedHost, stream);
        if (!st) return st;
      }
      if (d_hot_v_scales && layer.cold_v_scales.host_ptr) {
        st = cuda_memcpy_async(static_cast<uint8_t*>(d_hot_v_scales) + sc_hot_off,
                               static_cast<const uint8_t*>(layer.cold_v_scales.host_ptr) + sc_cold_off,
                               scale_bytes_per_block,
                               MemorySpace::Device, MemorySpace::PinnedHost, stream);
        if (!st) return st;
      }
    }
    return Status::ok();
  }
};

std::mutex g_kv_reg_mu;
std::unordered_map<const KvTierManager*, KvTierState*> g_kv_reg;

KvTierState* lookup_state(const KvTierManager& mgr) {
  std::lock_guard<std::mutex> lock(g_kv_reg_mu);
  auto it = g_kv_reg.find(&mgr);
  return (it != g_kv_reg.end()) ? it->second : nullptr;
}

}  // namespace

struct KvTierManager::Impl : public KvTierState {};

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
  impl_->scale_bytes_per_block = impl_->compute_scale_bytes();
  impl_->is_tiered = (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);

  if (impl_->is_tiered) {
    // Strictly cap per-GPU Hot KV pool to rt_cfg.hot_kv_bytes_per_gpu (<= 0.50 GiB/GPU),
    // accounting for BOTH K/V data AND K/V scales!
    const uint64_t capped_hot_bytes =
        std::min<uint64_t>(rt_cfg.hot_kv_bytes_per_gpu, 512ULL * 1024ULL * 1024ULL);
    const uint64_t per_layer_bytes = capped_hot_bytes / static_cast<uint64_t>(impl_->num_qsa_layers);
    const uint64_t bytes_per_kv_pair =
        2ULL * impl_->block_bytes_per_tensor + 2ULL * impl_->scale_bytes_per_block;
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

  // Pre-allocate ALL Tier-1 Pinned RAM cold pools (K, V, K_scales, V_scales, h_block_table)
  // upfront during init() when tiered mode is active, eliminating any first-request TTFT spike!
  if (impl_->is_tiered) {
    for (int g = 0; g < 2; ++g) {
      for (int l = 0; l < impl_->num_qsa_layers; ++l) {
        Status st = impl_->ensure_cold_allocated(g, l);
        if (!st) {
          shutdown();
          return st;
        }
      }
    }
  }

  {
    std::lock_guard<std::mutex> lock(g_kv_reg_mu);
    g_kv_reg[this] = impl_.get();
  }
  return Status::ok();
}

void KvTierManager::shutdown() {
  {
    std::lock_guard<std::mutex> lock(g_kv_reg_mu);
    g_kv_reg.erase(this);
  }
  if (!impl_) return;
  if (impl_->pinned_pool) {
    for (int g = 0; g < 2; ++g) {
      for (auto& st : impl_->layers[static_cast<size_t>(g)]) {
        if (st.cold_k.host_ptr) impl_->pinned_pool->free(st.cold_k.host_ptr);
        if (st.cold_v.host_ptr) impl_->pinned_pool->free(st.cold_v.host_ptr);
        if (st.cold_k_scales.host_ptr) impl_->pinned_pool->free(st.cold_k_scales.host_ptr);
        if (st.cold_v_scales.host_ptr) impl_->pinned_pool->free(st.cold_v_scales.host_ptr);
        if (st.h_block_table.host_ptr) impl_->pinned_pool->free(st.h_block_table.host_ptr);
      }
    }
    if (impl_->k_neg_one.host_ptr) impl_->pinned_pool->free(impl_->k_neg_one.host_ptr);
    if (impl_->k_slot_ids.host_ptr) impl_->pinned_pool->free(impl_->k_slot_ids.host_ptr);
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

  auto* h_bt = static_cast<int32_t*>(layer.h_block_table.host_ptr);
  for (int32_t b = first_block_id; b < first_block_id + num_blocks; ++b) {
    int32_t existing = layer.lru.block_to_slot[static_cast<size_t>(b)];
    if (existing >= 0) {
      layer.lru.touch(existing);
    } else {
      int32_t evicted = -1;
      int32_t slot = layer.lru.acquire_slot(b, evicted);
      if (h_bt) h_bt[b] = slot;
      if (evicted >= 0) {
        if (h_bt) h_bt[evicted] = -1;
        ++impl_->evictions;
        ++layer.evictions_this_seq;
      }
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
  return kv_tier_resolve_misses_with_scales(*this, gpu_id, qsa_layer_idx, h_miss_block_ids,
                                            num_misses, nullptr, 0, d_block_table, d_hot_k_pool,
                                            d_hot_v_pool, nullptr, nullptr, copy_stream);
}

void KvTierManager::reset_sequence(int32_t) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mu);
  for (int g = 0; g < 2; ++g) {
    for (auto& layer : impl_->layers[static_cast<size_t>(g)]) {
      layer.lru.reset();
      layer.evictions_this_seq = 0;
      if (layer.h_block_table.host_ptr) {
        std::memset(layer.h_block_table.host_ptr, 0xFF,
                    static_cast<size_t>(impl_->max_blocks) * sizeof(int32_t));
      }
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

// ===========================================================================
// Extended Internal Helpers (src/host/kv_tier_ext.h)
// ===========================================================================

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
                                   bool& out_any_evicted) {
  out_slots.clear();
  out_any_evicted = false;
  if (num_blocks <= 0) return Status::ok();

  KvTierState* s = lookup_state(mgr);
  if (!s) return Status::error("kv_tier_prepare_write_slots: KvTierManager not initialized");
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= s->num_qsa_layers) {
    return Status::error("kv_tier_prepare_write_slots: invalid gpu_id or qsa_layer_idx");
  }
  if (first_block_id < 0 || first_block_id + num_blocks > s->max_blocks) {
    return Status::error("kv_tier_prepare_write_slots: block range out of bounds");
  }

  out_slots.resize(static_cast<size_t>(num_blocks));
  if (!s->is_tiered) {
    for (int32_t i = 0; i < num_blocks; ++i) {
      out_slots[static_cast<size_t>(i)] = first_block_id + i;
    }
    return Status::ok();
  }

  std::lock_guard<std::mutex> lock(s->mu);
  Status st = s->ensure_cold_allocated(gpu_id, qsa_layer_idx);
  if (!st) return st;

  auto& layer = s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
  auto* h_bt = static_cast<int32_t*>(layer.h_block_table.host_ptr);

  bool any_new = false;
  std::vector<int32_t> evicted_list;
  for (int32_t i = 0; i < num_blocks; ++i) {
    const int32_t b = first_block_id + i;
    const int32_t existing = layer.lru.block_to_slot[static_cast<size_t>(b)];
    if (existing >= 0) {
      layer.lru.touch(existing);
      out_slots[static_cast<size_t>(i)] = existing;
      continue;
    }

    int32_t evicted = -1;
    const int32_t slot = layer.lru.acquire_slot(b, evicted);
    out_slots[static_cast<size_t>(i)] = slot;
    h_bt[b] = slot;
    any_new = true;
    if (evicted >= 0) {
      h_bt[evicted] = -1;
      evicted_list.push_back(evicted);
      ++s->evictions;
      ++layer.evictions_this_seq;
      out_any_evicted = true;
    }

    // If appending into an already-started partial block that was previously evicted to cold RAM,
    // restore its earlier tokens & scales into the newly acquired slot BEFORE qsa_kv_append writes!
    if (i == 0 && first_block_partial && layer.evictions_this_seq > 0) {
      st = s->copy_cold_block_to_hot(layer, b, slot, d_hot_k_pool, d_hot_v_pool, d_hot_k_scales,
                                     d_hot_v_scales, compute_stream);
      if (!st) return st;
    }
  }

  if (!any_new || !d_block_table) return Status::ok();

  if (evicted_list.size() > 32) {
    return cuda_memcpy_async(d_block_table, h_bt,
                             static_cast<size_t>(s->max_blocks) * sizeof(int32_t),
                             MemorySpace::Device, MemorySpace::PinnedHost, compute_stream);
  }

  for (int32_t ev : evicted_list) {
    st = cuda_memcpy_async(d_block_table + ev, s->k_neg_one.host_ptr, sizeof(int32_t),
                           MemorySpace::Device, MemorySpace::PinnedHost, compute_stream);
    if (!st) return st;
  }

  if (num_blocks == 1) {
    const auto* slot_ids = static_cast<const int32_t*>(s->k_slot_ids.host_ptr);
    return cuda_memcpy_async(d_block_table + first_block_id, slot_ids + out_slots[0],
                             sizeof(int32_t), MemorySpace::Device, MemorySpace::PinnedHost,
                             compute_stream);
  }
  return cuda_memcpy_async(d_block_table + first_block_id, h_bt + first_block_id,
                           static_cast<size_t>(num_blocks) * sizeof(int32_t),
                           MemorySpace::Device, MemorySpace::PinnedHost, compute_stream);
}

Status kv_tier_archive_blocks_with_scales(KvTierManager& mgr,
                                          int32_t gpu_id,
                                          int32_t qsa_layer_idx,
                                          int32_t first_block_id,
                                          const std::vector<int32_t>& assigned_slots,
                                          const void* d_hot_k_pool,
                                          const void* d_hot_v_pool,
                                          const void* d_hot_k_scales,
                                          const void* d_hot_v_scales,
                                          void* copy_stream) {
  if (assigned_slots.empty()) return Status::ok();
  KvTierState* s = lookup_state(mgr);
  if (!s) return Status::error("kv_tier_archive_blocks_with_scales: KvTierManager not initialized");
  if (!s->is_tiered) return Status::ok();
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= s->num_qsa_layers) {
    return Status::error("kv_tier_archive_blocks_with_scales: invalid gpu_id or qsa_layer_idx");
  }

  std::lock_guard<std::mutex> lock(s->mu);
  Status st = s->ensure_cold_allocated(gpu_id, qsa_layer_idx);
  if (!st) return st;

  auto& layer = s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
  const size_t n = assigned_slots.size();
  size_t i = 0;
  while (i < n) {
    const int32_t slot0 = assigned_slots[i];
    if (slot0 < 0) {
      ++i;
      continue;
    }
    size_t run = 1;
    while (i + run < n && assigned_slots[i + run] == slot0 + static_cast<int32_t>(run)) {
      ++run;
    }
    const int32_t blk0 = first_block_id + static_cast<int32_t>(i);
    const size_t cold_off = static_cast<size_t>(blk0) * s->block_bytes_per_tensor;
    const size_t hot_off = static_cast<size_t>(slot0) * s->block_bytes_per_tensor;
    const size_t nbytes = run * s->block_bytes_per_tensor;

    if (d_hot_k_pool) {
      st = cuda_memcpy_async(static_cast<uint8_t*>(layer.cold_k.host_ptr) + cold_off,
                             static_cast<const uint8_t*>(d_hot_k_pool) + hot_off,
                             nbytes, MemorySpace::PinnedHost, MemorySpace::Device, copy_stream);
      if (!st) return st;
    }
    if (d_hot_v_pool) {
      st = cuda_memcpy_async(static_cast<uint8_t*>(layer.cold_v.host_ptr) + cold_off,
                             static_cast<const uint8_t*>(d_hot_v_pool) + hot_off,
                             nbytes, MemorySpace::PinnedHost, MemorySpace::Device, copy_stream);
      if (!st) return st;
    }
    if (s->scale_bytes_per_block > 0) {
      const size_t sc_cold_off = static_cast<size_t>(blk0) * s->scale_bytes_per_block;
      const size_t sc_hot_off = static_cast<size_t>(slot0) * s->scale_bytes_per_block;
      const size_t sc_bytes = run * s->scale_bytes_per_block;
      if (d_hot_k_scales && layer.cold_k_scales.host_ptr) {
        st = cuda_memcpy_async(static_cast<uint8_t*>(layer.cold_k_scales.host_ptr) + sc_cold_off,
                               static_cast<const uint8_t*>(d_hot_k_scales) + sc_hot_off,
                               sc_bytes, MemorySpace::PinnedHost, MemorySpace::Device, copy_stream);
        if (!st) return st;
      }
      if (d_hot_v_scales && layer.cold_v_scales.host_ptr) {
        st = cuda_memcpy_async(static_cast<uint8_t*>(layer.cold_v_scales.host_ptr) + sc_cold_off,
                               static_cast<const uint8_t*>(d_hot_v_scales) + sc_hot_off,
                               sc_bytes, MemorySpace::PinnedHost, MemorySpace::Device, copy_stream);
        if (!st) return st;
      }
    }
    i += run;
  }
  return Status::ok();
}

bool kv_tier_has_evictions(const KvTierManager& mgr, int32_t gpu_id, int32_t qsa_layer_idx) {
  KvTierState* s = lookup_state(mgr);
  if (!s || !s->is_tiered) return false;
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= s->num_qsa_layers) {
    return false;
  }
  std::lock_guard<std::mutex> lock(s->mu);
  return s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)]
             .evictions_this_seq > 0;
}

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
                                          void* copy_stream) {
  KvTierState* s = lookup_state(mgr);
  if (!s) return Status::error("KvTierManager not initialized");
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= s->num_qsa_layers) {
    return Status::error("KvTierManager::resolve_and_fetch_misses invalid gpu_id or qsa_layer_idx");
  }

  std::lock_guard<std::mutex> lock(s->mu);
  const int32_t budget_blocks = s->model_cfg.qsa_top_k_blocks;
  if (num_misses <= 0 || !h_miss_block_ids || !s->is_tiered) {
    s->total_block_lookups += static_cast<uint64_t>(budget_blocks);
    s->hot_hits += static_cast<uint64_t>(budget_blocks);
    return Status::ok();
  }

  Status st = s->ensure_cold_allocated(gpu_id, qsa_layer_idx);
  if (!st) return st;

  const auto t0 = std::chrono::steady_clock::now();
  auto& layer = s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
  auto* h_bt = static_cast<int32_t*>(layer.h_block_table.host_ptr);
  const auto* slot_ids = static_cast<const int32_t*>(s->k_slot_ids.host_ptr);

  // Touch all hot blocks selected by the current query FIRST so acquiring miss slots
  // never displaces a hot block that qsa_sparse_decode_attn is about to attend to!
  if (h_protected_blocks && num_protected > 0) {
    for (int32_t i = 0; i < num_protected; ++i) {
      const int32_t pb = h_protected_blocks[i];
      if (pb >= 0 && pb < s->max_blocks) {
        const int32_t pslot = layer.lru.block_to_slot[static_cast<size_t>(pb)];
        if (pslot >= 0) layer.lru.touch(pslot);
      }
    }
  }

  uint64_t fetched_now = 0;
  for (int32_t i = 0; i < num_misses; ++i) {
    const int32_t logical_id = h_miss_block_ids[i];
    if (logical_id < 0 || logical_id >= s->max_blocks) continue;

    int32_t existing = layer.lru.block_to_slot[static_cast<size_t>(logical_id)];
    if (existing >= 0) {
      layer.lru.touch(existing);
      continue;
    }

    int32_t evicted_logical = -1;
    const int32_t slot = layer.lru.acquire_slot(logical_id, evicted_logical);
    h_bt[logical_id] = slot;
    if (evicted_logical >= 0) {
      h_bt[evicted_logical] = -1;
      ++s->evictions;
      ++layer.evictions_this_seq;
      if (d_block_table) {
        st = cuda_memcpy_async(d_block_table + evicted_logical, s->k_neg_one.host_ptr,
                               sizeof(int32_t), MemorySpace::Device, MemorySpace::PinnedHost,
                               copy_stream);
        if (!st) return st;
      }
    }

    st = s->copy_cold_block_to_hot(layer, logical_id, slot, d_hot_k_pool, d_hot_v_pool,
                                   d_hot_k_scales, d_hot_v_scales, copy_stream);
    if (!st) return st;

    if (d_block_table) {
      st = cuda_memcpy_async(d_block_table + logical_id, slot_ids + slot, sizeof(int32_t),
                             MemorySpace::Device, MemorySpace::PinnedHost, copy_stream);
      if (!st) return st;
    }
    ++fetched_now;
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double fetch_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

  const uint64_t step_total =
      std::max<uint64_t>(static_cast<uint64_t>(budget_blocks), fetched_now);
  s->total_block_lookups += step_total;
  s->hot_hits += (step_total - fetched_now);
  s->cold_fetches += fetched_now;
  if (fetched_now > 0) {
    s->total_miss_fetch_us += fetch_us;
  }
  return Status::ok();
}

Status kv_tier_restore_from_block_table(KvTierManager& mgr,
                                        int32_t gpu_id,
                                        int32_t qsa_layer_idx,
                                        const int32_t* h_block_table,
                                        int32_t num_blocks,
                                        const void* d_hot_k_pool,
                                        const void* d_hot_v_pool,
                                        const void* d_hot_k_scales,
                                        const void* d_hot_v_scales,
                                        void* copy_stream) {
  KvTierState* s = lookup_state(mgr);
  if (!s || !s->is_tiered || !h_block_table || num_blocks <= 0) return Status::ok();
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= s->num_qsa_layers) {
    return Status::error("kv_tier_restore_from_block_table: invalid gpu_id or qsa_layer_idx");
  }

  std::vector<int32_t> slots(static_cast<size_t>(num_blocks), -1);
  {
    std::lock_guard<std::mutex> lock(s->mu);
    Status st = s->ensure_cold_allocated(gpu_id, qsa_layer_idx);
    if (!st) return st;
    auto& layer = s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
    layer.lru.reset();
    layer.evictions_this_seq = 0;
    auto* h_bt = static_cast<int32_t*>(layer.h_block_table.host_ptr);
    std::memset(h_bt, 0xFF, static_cast<size_t>(s->max_blocks) * sizeof(int32_t));
    for (int32_t b = 0; b < num_blocks && b < s->max_blocks; ++b) {
      const int32_t slot = h_block_table[b];
      if (slot >= 0 && slot < s->hot_slots_per_layer) {
        layer.lru.bind_exact(b, slot);
        h_bt[b] = slot;
        slots[static_cast<size_t>(b)] = slot;
      }
    }
  }
  return kv_tier_archive_blocks_with_scales(mgr, gpu_id, qsa_layer_idx, 0, slots, d_hot_k_pool,
                                            d_hot_v_pool, d_hot_k_scales, d_hot_v_scales,
                                            copy_stream);
}

}  // namespace ait::host
