#include "ait/host.h"
#include "kv_tier_ext.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace ait::host {

namespace {

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
const void* resolve_uva_device_ptr_for_gpu(int device_id, const void* host_ptr) {
  if (!host_ptr || device_id < 0) return nullptr;
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || device_id >= dev_count) {
    cudaGetLastError();
    return nullptr;
  }
  int prev_dev = 0;
  const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (!had_prev) cudaGetLastError();
  if (cudaSetDevice(device_id) != cudaSuccess) {
    cudaGetLastError();
    if (had_prev) cudaSetDevice(prev_dev);
    return nullptr;
  }
  int can_map = 0;
  int unified_addr = 0;
  cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device_id);
  cudaDeviceGetAttribute(&unified_addr, cudaDevAttrUnifiedAddressing, device_id);
  const void* out_ptr = nullptr;
  if (can_map && unified_addr) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, host_ptr) == cudaSuccess &&
        attr.type == cudaMemoryTypeHost && attr.devicePointer != nullptr) {
      out_ptr = attr.devicePointer;
    } else {
      cudaGetLastError();
      void* dp = nullptr;
      if (cudaHostGetDevicePointer(&dp, const_cast<void*>(host_ptr), 0) == cudaSuccess &&
          dp != nullptr) {
        out_ptr = dp;
      } else {
        cudaGetLastError();
      }
    }
  }
  if (had_prev && prev_dev != device_id) {
    cudaSetDevice(prev_dev);
  }
  return out_ptr;
}
#endif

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
  // Only the suffix popped from this stack can be out of order after release.
  size_t untouched_slots = 0;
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
    untouched_slots = free_slots.size();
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
    untouched_slots = free_slots.size();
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
      untouched_slots = std::min(untouched_slots, free_slots.size());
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

  void bind_exact(int32_t logical_block, int32_t slot) {
    if (logical_block < 0 || logical_block >= max_blocks || slot < 0 || slot >= num_hot_slots) {
      return;
    }
    auto it = std::find(free_slots.begin(), free_slots.end(), slot);
    if (it != free_slots.end()) {
      untouched_slots = std::min(untouched_slots, static_cast<size_t>(it - free_slots.begin()));
      free_slots.erase(it);
    } else if (slot_to_block[static_cast<size_t>(slot)] >= 0) {
      unlink(slot);
      block_to_slot[static_cast<size_t>(slot_to_block[static_cast<size_t>(slot)])] = -1;
    }
    slot_to_block[static_cast<size_t>(slot)] = logical_block;
    block_to_slot[static_cast<size_t>(logical_block)] = slot;
    push_front(slot);
  }

  bool release_block(int32_t block_id) {
    if (block_id < 0 || block_id >= max_blocks) return false;
    const int32_t slot = block_to_slot[static_cast<size_t>(block_id)];
    if (slot < 0) return false;
    unlink(slot);
    block_to_slot[static_cast<size_t>(block_id)] = -1;
    slot_to_block[static_cast<size_t>(slot)] = -1;
    free_slots.push_back(slot);
    return true;
  }

  bool is_empty() const {
    return static_cast<int32_t>(free_slots.size()) == num_hot_slots;
  }
};

struct BlockTransfer {
  int32_t phys_blk = 0;
  int32_t hot_slot = 0;
};

struct BlockTablePatch {
  int32_t slot_id = 0;
  int32_t logical_blk = 0;
  int32_t hot_slot = -1;  // -1 for eviction
};

struct ColdLayerPtrs {
  uint8_t* cold_k = nullptr;
  uint8_t* cold_v = nullptr;
  uint8_t* cold_ks = nullptr;
  uint8_t* cold_vs = nullptr;
  int32_t* h_bt = nullptr;
};

// Coalesce contiguous (phys_blk + r, hot_slot + r) runs and issue async H2D or D2H copies
// OUTSIDE any mutex! Eliminates the cross-GPU AB-BA deadlock permanently and slashes PCIe
// launch overhead during >84K tiered prefill/decode.
Status issue_coalesced_kv_copies(const ColdLayerPtrs& cp,
                                 std::vector<BlockTransfer>& transfers,
                                 bool cold_to_hot,
                                 size_t block_bytes,
                                 size_t scale_bytes,
                                 void* d_hot_k_pool,
                                 void* d_hot_v_pool,
                                 void* d_hot_k_scales,
                                 void* d_hot_v_scales,
                                 void* stream) {
  if (transfers.empty()) return Status::ok();
  if (transfers.size() > 1) {
    bool sorted = true;
    for (size_t i = 1; i < transfers.size(); ++i) {
      if (transfers[i].phys_blk < transfers[i - 1].phys_blk) {
        sorted = false;
        break;
      }
    }
    if (!sorted) {
      std::sort(transfers.begin(), transfers.end(),
                [](const BlockTransfer& a, const BlockTransfer& b) {
                  return (a.phys_blk != b.phys_blk) ? (a.phys_blk < b.phys_blk)
                                                    : (a.hot_slot < b.hot_slot);
                });
    }
  }

  const MemorySpace dst_space = cold_to_hot ? MemorySpace::Device : MemorySpace::PinnedHost;
  const MemorySpace src_space = cold_to_hot ? MemorySpace::PinnedHost : MemorySpace::Device;

  size_t i = 0;
  const size_t n = transfers.size();
  while (i < n) {
    const int32_t p0 = transfers[i].phys_blk;
    const int32_t h0 = transfers[i].hot_slot;
    size_t run = 1;
    while (i + run < n && transfers[i + run].phys_blk == p0 + static_cast<int32_t>(run) &&
           transfers[i + run].hot_slot == h0 + static_cast<int32_t>(run)) {
      ++run;
    }

    const size_t cold_off = static_cast<size_t>(p0) * block_bytes;
    const size_t hot_off = static_cast<size_t>(h0) * block_bytes;
    const size_t nbytes = run * block_bytes;
    Status st;

    if (d_hot_k_pool && cp.cold_k) {
      void* dst = cold_to_hot ? static_cast<void*>(static_cast<uint8_t*>(d_hot_k_pool) + hot_off)
                              : static_cast<void*>(cp.cold_k + cold_off);
      const void* src =
          cold_to_hot ? static_cast<const void*>(cp.cold_k + cold_off)
                      : static_cast<const void*>(static_cast<const uint8_t*>(d_hot_k_pool) + hot_off);
      st = cuda_memcpy_async(dst, src, nbytes, dst_space, src_space, stream);
      if (!st) return st;
    }
    if (d_hot_v_pool && cp.cold_v) {
      void* dst = cold_to_hot ? static_cast<void*>(static_cast<uint8_t*>(d_hot_v_pool) + hot_off)
                              : static_cast<void*>(cp.cold_v + cold_off);
      const void* src =
          cold_to_hot ? static_cast<const void*>(cp.cold_v + cold_off)
                      : static_cast<const void*>(static_cast<const uint8_t*>(d_hot_v_pool) + hot_off);
      st = cuda_memcpy_async(dst, src, nbytes, dst_space, src_space, stream);
      if (!st) return st;
    }
    if (scale_bytes > 0) {
      const size_t sc_cold_off = static_cast<size_t>(p0) * scale_bytes;
      const size_t sc_hot_off = static_cast<size_t>(h0) * scale_bytes;
      const size_t sc_bytes = run * scale_bytes;
      if (d_hot_k_scales && cp.cold_ks) {
        void* dst =
            cold_to_hot ? static_cast<void*>(static_cast<uint8_t*>(d_hot_k_scales) + sc_hot_off)
                        : static_cast<void*>(cp.cold_ks + sc_cold_off);
        const void* src =
            cold_to_hot
                ? static_cast<const void*>(cp.cold_ks + sc_cold_off)
                : static_cast<const void*>(static_cast<const uint8_t*>(d_hot_k_scales) + sc_hot_off);
        st = cuda_memcpy_async(dst, src, sc_bytes, dst_space, src_space, stream);
        if (!st) return st;
      }
      if (d_hot_v_scales && cp.cold_vs) {
        void* dst =
            cold_to_hot ? static_cast<void*>(static_cast<uint8_t*>(d_hot_v_scales) + sc_hot_off)
                        : static_cast<void*>(cp.cold_vs + sc_cold_off);
        const void* src =
            cold_to_hot
                ? static_cast<const void*>(cp.cold_vs + sc_cold_off)
                : static_cast<const void*>(static_cast<const uint8_t*>(d_hot_v_scales) + sc_hot_off);
        st = cuda_memcpy_async(dst, src, sc_bytes, dst_space, src_space, stream);
        if (!st) return st;
      }
    }
    i += run;
  }
  return Status::ok();
}

struct KvTierState {
  ModelConfig model_cfg;
  RuntimeConfig rt_cfg;
  PinnedHostPool* pinned_pool = nullptr;

  bool is_tiered = false;
  int32_t num_qsa_layers = 10;
  int32_t max_slots = 4;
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
    PinnedHostPool::Allocation h_block_table;  // Pinned shadow copy [max_slots * max_blocks] int32_t
    std::vector<int32_t> phys_owner_slot;      // [max_blocks] -> owning slot_id (or -1)
    std::vector<int32_t> phys_owner_logical;   // [max_blocks] -> owning logical_blk (or -1)
    std::atomic<uint64_t> evictions_this_seq{0};
    KvColdUvaView cold_uva_view{};
    void* archive_done_event = nullptr;  // cudaEvent_t (cudaEventDisableTiming) on rt_cfg.gpu_ids[gpu_idx]
    int archive_event_dev_id = -1;
    std::atomic<bool> archive_event_recorded{false};

    ColdLayerPtrs cold_ptrs() const {
      return ColdLayerPtrs{
          static_cast<uint8_t*>(cold_k.host_ptr),
          static_cast<uint8_t*>(cold_v.host_ptr),
          static_cast<uint8_t*>(cold_k_scales.host_ptr),
          static_cast<uint8_t*>(cold_v_scales.host_ptr),
          static_cast<int32_t*>(h_block_table.host_ptr),
      };
    }
  };

  // Strictly isolated per-GPU mutexes (GPU 0 & GPU 1 NEVER share a mutex!)
  // and NEVER held across any cuda_memcpy_async call.
  std::array<std::mutex, 2> gpu_mu;
  std::mutex alloc_mu;
  std::array<std::vector<std::unique_ptr<PerLayerState>>, 2> layers;

  std::atomic<uint64_t> cold_ram_allocated{0};
  std::atomic<uint64_t> total_block_lookups{0};
  std::atomic<uint64_t> hot_hits{0};
  std::atomic<uint64_t> cold_fetches{0};
  std::atomic<uint64_t> evictions{0};
  std::atomic<uint64_t> total_miss_fetch_ns{0};

  size_t compute_block_bytes() const {
    const int32_t kv_heads_local = std::max<int32_t>(1, model_cfg.qsa_num_key_value_heads / 2);
    const size_t elems = static_cast<size_t>(model_cfg.qsa_block_size) *
                         static_cast<size_t>(kv_heads_local) *
                         static_cast<size_t>(model_cfg.qsa_head_dim);
    switch (rt_cfg.kv_mode) {
      case KvMode::Fp4Vram:
      case KvMode::Fwht4Vram:
      case KvMode::FwhtK4V3Vram:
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
      case KvMode::Fwht4Vram:
      case KvMode::FwhtK4V3Vram:
        scales_per_tok = 1;
        break;
      case KvMode::Bf16Tiered:
        scales_per_tok = 0;
        break;
    }
    return static_cast<size_t>(kv_heads_local) * static_cast<size_t>(blk_sz) * scales_per_tok * 2ULL;
  }

  Status ensure_constants_allocated() {
    std::lock_guard<std::mutex> alock(alloc_mu);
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
    cold_ram_allocated.fetch_add(sizeof(int32_t) + ids_bytes, std::memory_order_relaxed);
    return Status::ok();
  }

  // Must be called with gpu_mu[gpu_idx] held (or during single-threaded init()).
  Status ensure_cold_allocated_locked(int gpu_idx, int layer_idx) {
    auto& st = *layers[static_cast<size_t>(gpu_idx)][static_cast<size_t>(layer_idx)];
    if (st.cold_k.host_ptr != nullptr) return Status::ok();
    if (!pinned_pool) return Status::error("KvTierManager has no PinnedHostPool");

    Status s = ensure_constants_allocated();
    if (!s) return s;

    const size_t tensor_bytes = static_cast<size_t>(max_blocks) * block_bytes_per_tensor;
    const size_t scale_bytes = static_cast<size_t>(max_blocks) * scale_bytes_per_block;
    const size_t bt_bytes =
        static_cast<size_t>(max_slots) * static_cast<size_t>(max_blocks) * sizeof(int32_t);
    const std::string prefix =
        "kv_cold_g" + std::to_string(gpu_idx) + "_l" + std::to_string(layer_idx);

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
    std::memset(st.h_block_table.host_ptr, 0xFF, bt_bytes);

    cold_ram_allocated.fetch_add(2ULL * tensor_bytes + 2ULL * scale_bytes + bt_bytes,
                                 std::memory_order_relaxed);

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
    const int dev_id = rt_cfg.gpu_ids[static_cast<size_t>(gpu_idx)];
    const void* k_uva = resolve_uva_device_ptr_for_gpu(dev_id, st.cold_k.host_ptr);
    const void* v_uva = resolve_uva_device_ptr_for_gpu(dev_id, st.cold_v.host_ptr);
    const void* ks_uva = (scale_bytes > 0)
                             ? resolve_uva_device_ptr_for_gpu(dev_id, st.cold_k_scales.host_ptr)
                             : nullptr;
    const void* vs_uva = (scale_bytes > 0)
                             ? resolve_uva_device_ptr_for_gpu(dev_id, st.cold_v_scales.host_ptr)
                             : nullptr;
    const bool scales_ok = (scale_bytes == 0) || (ks_uva != nullptr && vs_uva != nullptr);
    if (k_uva != nullptr && v_uva != nullptr && scales_ok) {
      st.cold_uva_view.k_uva_ptr = k_uva;
      st.cold_uva_view.v_uva_ptr = v_uva;
      st.cold_uva_view.k_scales_uva_ptr = ks_uva;
      st.cold_uva_view.v_scales_uva_ptr = vs_uva;
      st.cold_uva_view.max_phys_blocks = max_blocks;
    } else {
      st.cold_uva_view = {};
    }

    if (st.archive_done_event == nullptr) {
      int dev_count = 0;
      if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_id >= 0 && dev_id < dev_count) {
        int prev_dev = 0;
        const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (!had_prev) cudaGetLastError();
        if (cudaSetDevice(dev_id) == cudaSuccess) {
          cudaEvent_t ev = nullptr;
          if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
            st.archive_done_event = reinterpret_cast<void*>(ev);
            st.archive_event_dev_id = dev_id;
          } else {
            cudaGetLastError();
          }
          if (had_prev && prev_dev != dev_id) {
            cudaSetDevice(prev_dev);
          }
        } else {
          cudaGetLastError();
        }
      } else {
        cudaGetLastError();
      }
    }
#endif
    return Status::ok();
  }

  Status record_archive_event(PerLayerState& layer, void* copy_stream) const {
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
    if (layer.archive_done_event == nullptr) return Status::ok();
    int prev_dev = 0;
    bool switched = false;
    if (copy_stream == nullptr && layer.archive_event_dev_id >= 0) {
      if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != layer.archive_event_dev_id) {
        if (cudaSetDevice(layer.archive_event_dev_id) == cudaSuccess) {
          switched = true;
        }
      }
    }
    cudaError_t err = cudaEventRecord(reinterpret_cast<cudaEvent_t>(layer.archive_done_event),
                                      reinterpret_cast<cudaStream_t>(copy_stream));
    if (switched) cudaSetDevice(prev_dev);
    if (err != cudaSuccess) {
      return Status::error(std::string("KvTierManager archive cudaEventRecord failed: ") +
                           cudaGetErrorString(err));
    }
    layer.archive_event_recorded.store(true, std::memory_order_release);
#else
    (void)layer;
    (void)copy_stream;
#endif
    return Status::ok();
  }

  Status wait_archive_event(const PerLayerState& layer, void* compute_stream) const {
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
    if (layer.archive_done_event == nullptr ||
        !layer.archive_event_recorded.load(std::memory_order_acquire)) {
      return Status::ok();
    }
    int prev_dev = 0;
    bool switched = false;
    if (compute_stream == nullptr && layer.archive_event_dev_id >= 0) {
      if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != layer.archive_event_dev_id) {
        if (cudaSetDevice(layer.archive_event_dev_id) == cudaSuccess) {
          switched = true;
        }
      }
    }
    cudaError_t err =
        cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(compute_stream),
                            reinterpret_cast<cudaEvent_t>(layer.archive_done_event), 0);
    if (switched) cudaSetDevice(prev_dev);
    if (err != cudaSuccess) {
      return Status::error(std::string("KvTierManager archive cudaStreamWaitEvent failed: ") +
                           cudaGetErrorString(err));
    }
#else
    (void)layer;
    (void)compute_stream;
#endif
    return Status::ok();
  }

  Status issue_block_table_patches(int32_t* d_all_block_tables,
                                   int32_t stride,
                                   const int32_t* h_bt,
                                   const std::vector<BlockTablePatch>& patches,
                                   const std::array<int32_t, RuntimeConfig::kMaxSupportedBatchSize>& dirty_min,
                                   const std::array<int32_t, RuntimeConfig::kMaxSupportedBatchSize>& dirty_max,
                                   void* stream) const {
    if (!d_all_block_tables || patches.empty()) return Status::ok();
    const auto* slot_ids = static_cast<const int32_t*>(k_slot_ids.host_ptr);
    if (patches.size() <= 16) {
      for (const auto& p : patches) {
        const int64_t off = static_cast<int64_t>(p.slot_id) * stride + p.logical_blk;
        const void* src_val = (p.hot_slot < 0) ? k_neg_one.host_ptr : (slot_ids + p.hot_slot);
        Status st = cuda_memcpy_async(d_all_block_tables + off, src_val, sizeof(int32_t),
                                      MemorySpace::Device, MemorySpace::PinnedHost, stream);
        if (!st) return st;
      }
      return Status::ok();
    }
    // Bulk dirty-slice DMA per dirty slot (1 single DMA instead of hundreds/thousands of 4B copies!)
    for (int32_t sl = 0; sl < max_slots; ++sl) {
      const int32_t dmin = dirty_min[static_cast<size_t>(sl)];
      const int32_t dmax = dirty_max[static_cast<size_t>(sl)];
      if (dmax < dmin || dmin < 0 || dmax >= stride) continue;
      const int64_t off = static_cast<int64_t>(sl) * stride + dmin;
      const size_t nbytes = static_cast<size_t>(dmax - dmin + 1) * sizeof(int32_t);
      Status st = cuda_memcpy_async(d_all_block_tables + off, h_bt + off, nbytes,
                                    MemorySpace::Device, MemorySpace::PinnedHost, stream);
      if (!st) return st;
    }
    return Status::ok();
  }
};

std::shared_mutex g_kv_reg_mu;
std::unordered_map<const KvTierManager*, KvTierState*> g_kv_reg;

KvTierState* lookup_state(const KvTierManager& mgr) {
  std::shared_lock<std::shared_mutex> lock(g_kv_reg_mu);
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

  // Allocate 10 main QSA layers + 1 MTP QSA layer (11 total when MTP is enabled).
  const int32_t base_qsa = std::max<int32_t>(1, impl_->model_cfg.num_qsa_layers());
  const int32_t mtp_qsa = (impl_->model_cfg.num_nextn_predict_layers > 0) ? 1 : 0;
  impl_->num_qsa_layers = base_qsa + mtp_qsa;
  impl_->max_slots = static_cast<int32_t>(
      std::clamp<uint32_t>(rt_cfg.max_batch_size, 1u, RuntimeConfig::kMaxSupportedBatchSize));
  const int32_t blk_sz = std::max<int32_t>(1, impl_->model_cfg.qsa_block_size);
  impl_->max_blocks = static_cast<int32_t>((rt_cfg.max_context + static_cast<uint32_t>(blk_sz) - 1) /
                                           static_cast<uint32_t>(blk_sz));
  impl_->block_bytes_per_tensor = impl_->compute_block_bytes();
  impl_->scale_bytes_per_block = impl_->compute_scale_bytes();
  impl_->is_tiered = (rt_cfg.kv_mode == KvMode::Fp8Tiered || rt_cfg.kv_mode == KvMode::Bf16Tiered);

  if (impl_->is_tiered) {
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
    impl_->layers[static_cast<size_t>(g)].clear();
    impl_->layers[static_cast<size_t>(g)].reserve(static_cast<size_t>(impl_->num_qsa_layers));
    for (int l = 0; l < impl_->num_qsa_layers; ++l) {
      auto layer = std::make_unique<KvTierState::PerLayerState>();
      layer->lru.init(impl_->max_blocks, impl_->hot_slots_per_layer);
      layer->phys_owner_slot.assign(static_cast<size_t>(impl_->max_blocks), -1);
      layer->phys_owner_logical.assign(static_cast<size_t>(impl_->max_blocks), -1);
      impl_->layers[static_cast<size_t>(g)].push_back(std::move(layer));
    }
  }

  if (impl_->is_tiered) {
    for (int g = 0; g < 2; ++g) {
      for (int l = 0; l < impl_->num_qsa_layers; ++l) {
        Status st = impl_->ensure_cold_allocated_locked(g, l);
        if (!st) {
          shutdown();
          return st;
        }
      }
    }
  }

  {
    std::unique_lock<std::shared_mutex> lock(g_kv_reg_mu);
    g_kv_reg[this] = impl_.get();
  }
  return Status::ok();
}

void KvTierManager::shutdown() {
  {
    std::unique_lock<std::shared_mutex> lock(g_kv_reg_mu);
    g_kv_reg.erase(this);
  }
  if (!impl_) return;
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
  {
    int prev_dev = 0;
    const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!had_prev) cudaGetLastError();
    for (int g = 0; g < 2; ++g) {
      for (auto& st_ptr : impl_->layers[static_cast<size_t>(g)]) {
        if (!st_ptr || st_ptr->archive_done_event == nullptr) continue;
        if (st_ptr->archive_event_dev_id >= 0) {
          cudaSetDevice(st_ptr->archive_event_dev_id);
        }
        cudaEventDestroy(reinterpret_cast<cudaEvent_t>(st_ptr->archive_done_event));
        st_ptr->archive_done_event = nullptr;
        st_ptr->archive_event_recorded.store(false, std::memory_order_relaxed);
      }
    }
    if (had_prev) cudaSetDevice(prev_dev);
  }
#endif
  if (impl_->pinned_pool) {
    for (int g = 0; g < 2; ++g) {
      for (auto& st_ptr : impl_->layers[static_cast<size_t>(g)]) {
        if (!st_ptr) continue;
        auto& st = *st_ptr;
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

  ColdLayerPtrs cp{};
  {
    std::lock_guard<std::mutex> lock(impl_->gpu_mu[static_cast<size_t>(gpu_id)]);
    auto& layer = *impl_->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
    if (!impl_->is_tiered) {
      for (int32_t b = first_block_id; b < first_block_id + num_blocks; ++b) {
        layer.lru.block_to_slot[static_cast<size_t>(b)] = b;
        layer.lru.slot_to_block[static_cast<size_t>(b)] = b;
      }
      return Status::ok();
    }

    Status st = impl_->ensure_cold_allocated_locked(gpu_id, qsa_layer_idx);
    if (!st) return st;
    cp = layer.cold_ptrs();

    auto* h_bt = cp.h_bt;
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
          impl_->evictions.fetch_add(1, std::memory_order_relaxed);
          layer.evictions_this_seq.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }
  }

  // Issue D2H DMA strictly OUTSIDE gpu_mu!
  const size_t offset = static_cast<size_t>(first_block_id) * impl_->block_bytes_per_tensor;
  const size_t nbytes = static_cast<size_t>(num_blocks) * impl_->block_bytes_per_tensor;
  if (d_k_src && cp.cold_k) {
    Status st = cuda_memcpy_async(cp.cold_k + offset, d_k_src, nbytes,
                                  MemorySpace::PinnedHost, MemorySpace::Device, copy_stream);
    if (!st) return st;
  }
  if (d_v_src && cp.cold_v) {
    Status st = cuda_memcpy_async(cp.cold_v + offset, d_v_src, nbytes,
                                  MemorySpace::PinnedHost, MemorySpace::Device, copy_stream);
    if (!st) return st;
  }
  auto& layer = *impl_->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
  return impl_->record_archive_event(layer, copy_stream);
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
  std::scoped_lock lock(impl_->gpu_mu[0], impl_->gpu_mu[1]);
  for (int g = 0; g < 2; ++g) {
    for (auto& layer_ptr : impl_->layers[static_cast<size_t>(g)]) {
      auto& layer = *layer_ptr;
      layer.lru.reset();
      std::fill(layer.phys_owner_slot.begin(), layer.phys_owner_slot.end(), -1);
      std::fill(layer.phys_owner_logical.begin(), layer.phys_owner_logical.end(), -1);
      layer.evictions_this_seq.store(0, std::memory_order_relaxed);
      if (layer.h_block_table.host_ptr) {
        std::memset(layer.h_block_table.host_ptr, 0xFF,
                    static_cast<size_t>(impl_->max_slots) *
                        static_cast<size_t>(impl_->max_blocks) * sizeof(int32_t));
      }
    }
  }
}

KvTierStats KvTierManager::stats() const {
  KvTierStats st;
  if (!impl_) return st;
  st.total_block_lookups = impl_->total_block_lookups.load(std::memory_order_relaxed);
  st.hot_hits = impl_->hot_hits.load(std::memory_order_relaxed);
  st.cold_fetches = impl_->cold_fetches.load(std::memory_order_relaxed);
  st.evictions = impl_->evictions.load(std::memory_order_relaxed);
  if (st.total_block_lookups > 0) {
    st.hot_hit_rate = static_cast<double>(st.hot_hits) /
                      static_cast<double>(st.total_block_lookups);
  } else {
    st.hot_hit_rate = 1.0;
  }
  if (st.cold_fetches > 0) {
    const double total_us =
        static_cast<double>(impl_->total_miss_fetch_ns.load(std::memory_order_relaxed)) / 1000.0;
    st.avg_miss_fetch_us = total_us / static_cast<double>(st.cold_fetches);
  }
  return st;
}

uint64_t KvTierManager::cold_ram_bytes() const {
  if (!impl_) return 0;
  return impl_->cold_ram_allocated.load(std::memory_order_relaxed);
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

  ColdLayerPtrs cp{};
  std::vector<BlockTransfer> partial_restores;
  std::vector<BlockTablePatch> patches;
  std::array<int32_t, RuntimeConfig::kMaxSupportedBatchSize> dirty_min;
  std::array<int32_t, RuntimeConfig::kMaxSupportedBatchSize> dirty_max;
  dirty_min.fill(INT_MAX);
  dirty_max.fill(-1);

  {
    std::lock_guard<std::mutex> lock(s->gpu_mu[static_cast<size_t>(gpu_id)]);
    Status st = s->ensure_cold_allocated_locked(gpu_id, qsa_layer_idx);
    if (!st) return st;

    auto& layer = *s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
    cp = layer.cold_ptrs();
    auto* h_bt = cp.h_bt;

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
      patches.push_back({0, b, slot});
      dirty_min[0] = std::min(dirty_min[0], b);
      dirty_max[0] = std::max(dirty_max[0], b);
      if (evicted >= 0) {
        h_bt[evicted] = -1;
        patches.push_back({0, evicted, -1});
        dirty_min[0] = std::min(dirty_min[0], evicted);
        dirty_max[0] = std::max(dirty_max[0], evicted);
        s->evictions.fetch_add(1, std::memory_order_relaxed);
        layer.evictions_this_seq.fetch_add(1, std::memory_order_relaxed);
        out_any_evicted = true;
      }

      if (i == 0 && first_block_partial &&
          layer.evictions_this_seq.load(std::memory_order_relaxed) > 0) {
        partial_restores.push_back({b, slot});
      }
    }
  }

  // Ensure any in-flight archive on copy_stream finishes BEFORE overwriting evicted hot slots,
  // restoring partial cold blocks, or exposing evicted cold blocks to direct-UVA reads!
  if (out_any_evicted || !partial_restores.empty()) {
    const auto& layer = *s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
    Status wst = s->wait_archive_event(layer, compute_stream);
    if (!wst) return wst;
  }

  Status st = issue_coalesced_kv_copies(cp, partial_restores, /*cold_to_hot=*/true,
                                        s->block_bytes_per_tensor, s->scale_bytes_per_block,
                                        d_hot_k_pool, d_hot_v_pool, d_hot_k_scales, d_hot_v_scales,
                                        compute_stream);
  if (!st) return st;
  return s->issue_block_table_patches(d_block_table, s->max_blocks, cp.h_bt, patches, dirty_min,
                                      dirty_max, compute_stream);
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

  ColdLayerPtrs cp{};
  {
    std::lock_guard<std::mutex> lock(s->gpu_mu[static_cast<size_t>(gpu_id)]);
    Status st = s->ensure_cold_allocated_locked(gpu_id, qsa_layer_idx);
    if (!st) return st;
    cp = s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)]->cold_ptrs();
  }

  std::vector<BlockTransfer> transfers;
  transfers.reserve(assigned_slots.size());
  for (size_t i = 0; i < assigned_slots.size(); ++i) {
    const int32_t slot0 = assigned_slots[i];
    const int32_t blk0 = first_block_id + static_cast<int32_t>(i);
    if (blk0 >= 0 && blk0 < s->max_blocks && slot0 >= 0 && slot0 < s->hot_slots_per_layer) {
      transfers.push_back({blk0, slot0});
    }
  }
  Status st = issue_coalesced_kv_copies(cp, transfers, /*cold_to_hot=*/false,
                                        s->block_bytes_per_tensor, s->scale_bytes_per_block,
                                        const_cast<void*>(d_hot_k_pool),
                                        const_cast<void*>(d_hot_v_pool),
                                        const_cast<void*>(d_hot_k_scales),
                                        const_cast<void*>(d_hot_v_scales), copy_stream);
  if (!st) return st;
  if (!transfers.empty()) {
    auto& layer = *s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
    return s->record_archive_event(layer, copy_stream);
  }
  return Status::ok();
}

bool kv_tier_has_evictions(const KvTierManager& mgr, int32_t gpu_id, int32_t qsa_layer_idx) {
  KvTierState* s = lookup_state(mgr);
  if (!s || !s->is_tiered) return false;
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= s->num_qsa_layers) {
    return false;
  }
  return s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)]
             ->evictions_this_seq.load(std::memory_order_relaxed) > 0;
}

void kv_tier_record_hot_hit(KvTierManager& mgr, int32_t num_queries) {
  KvTierState* s = lookup_state(mgr);
  if (!s) return;
  const uint64_t q = static_cast<uint64_t>(std::max<int32_t>(1, num_queries));
  const uint64_t lookups = q * static_cast<uint64_t>(s->model_cfg.qsa_top_k_blocks);
  s->total_block_lookups.fetch_add(lookups, std::memory_order_relaxed);
  s->hot_hits.fetch_add(lookups, std::memory_order_relaxed);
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

  const int32_t budget_blocks = s->model_cfg.qsa_top_k_blocks;
  if (num_misses <= 0 || !h_miss_block_ids || !s->is_tiered) {
    s->total_block_lookups.fetch_add(static_cast<uint64_t>(budget_blocks),
                                     std::memory_order_relaxed);
    s->hot_hits.fetch_add(static_cast<uint64_t>(budget_blocks), std::memory_order_relaxed);
    return Status::ok();
  }

  const auto t0 = std::chrono::steady_clock::now();
  ColdLayerPtrs cp{};
  std::vector<BlockTransfer> transfers;
  std::vector<BlockTablePatch> patches;
  std::array<int32_t, RuntimeConfig::kMaxSupportedBatchSize> dirty_min;
  std::array<int32_t, RuntimeConfig::kMaxSupportedBatchSize> dirty_max;
  dirty_min.fill(INT_MAX);
  dirty_max.fill(-1);
  transfers.reserve(static_cast<size_t>(num_misses));
  patches.reserve(static_cast<size_t>(num_misses) * 2ULL);

  {
    std::lock_guard<std::mutex> lock(s->gpu_mu[static_cast<size_t>(gpu_id)]);
    Status st = s->ensure_cold_allocated_locked(gpu_id, qsa_layer_idx);
    if (!st) return st;

    auto& layer = *s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
    cp = layer.cold_ptrs();
    auto* h_bt = cp.h_bt;

    if (h_protected_blocks && num_protected > 0) {
      for (int32_t i = 0; i < num_protected; ++i) {
        const int32_t pb = h_protected_blocks[i];
        if (pb >= 0 && pb < s->max_blocks) {
          const int32_t pslot = layer.lru.block_to_slot[static_cast<size_t>(pb)];
          if (pslot >= 0) layer.lru.touch(pslot);
        }
      }
    }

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
      patches.push_back({0, logical_id, slot});
      dirty_min[0] = std::min(dirty_min[0], logical_id);
      dirty_max[0] = std::max(dirty_max[0], logical_id);
      if (evicted_logical >= 0) {
        h_bt[evicted_logical] = -1;
        patches.push_back({0, evicted_logical, -1});
        dirty_min[0] = std::min(dirty_min[0], evicted_logical);
        dirty_max[0] = std::max(dirty_max[0], evicted_logical);
        s->evictions.fetch_add(1, std::memory_order_relaxed);
        layer.evictions_this_seq.fetch_add(1, std::memory_order_relaxed);
      }
      transfers.push_back({logical_id, slot});
    }
  }

  Status st = issue_coalesced_kv_copies(cp, transfers, /*cold_to_hot=*/true,
                                        s->block_bytes_per_tensor, s->scale_bytes_per_block,
                                        d_hot_k_pool, d_hot_v_pool, d_hot_k_scales, d_hot_v_scales,
                                        copy_stream);
  if (!st) return st;
  st = s->issue_block_table_patches(d_block_table, s->max_blocks, cp.h_bt, patches, dirty_min,
                                    dirty_max, copy_stream);
  if (!st) return st;

  const auto t1 = std::chrono::steady_clock::now();
  const uint64_t fetch_ns =
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  const uint64_t fetched_now = static_cast<uint64_t>(transfers.size());
  const uint64_t step_total =
      std::max<uint64_t>(static_cast<uint64_t>(budget_blocks), fetched_now);
  s->total_block_lookups.fetch_add(step_total, std::memory_order_relaxed);
  s->hot_hits.fetch_add(step_total - fetched_now, std::memory_order_relaxed);
  s->cold_fetches.fetch_add(fetched_now, std::memory_order_relaxed);
  if (fetched_now > 0) {
    s->total_miss_fetch_ns.fetch_add(fetch_ns, std::memory_order_relaxed);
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
    std::lock_guard<std::mutex> lock(s->gpu_mu[static_cast<size_t>(gpu_id)]);
    Status st = s->ensure_cold_allocated_locked(gpu_id, qsa_layer_idx);
    if (!st) return st;
    auto& layer = *s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
    layer.lru.reset();
    layer.evictions_this_seq.store(0, std::memory_order_relaxed);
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

// ===========================================================================
// Multi-Slot Continuous Batching Paged Tiered KV Helpers (B = 1..4)
// ===========================================================================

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
                                         bool& out_any_evicted) {
  out_hot_slots.clear();
  out_any_evicted = false;
  if (num_refs <= 0 || !refs) return Status::ok();

  KvTierState* s = lookup_state(mgr);
  if (!s) return Status::error("kv_tier_prepare_write_slots_paged: KvTierManager not initialized");
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= s->num_qsa_layers) {
    return Status::error("kv_tier_prepare_write_slots_paged: invalid gpu_id or qsa_layer_idx");
  }

  out_hot_slots.resize(static_cast<size_t>(num_refs), -1);
  if (!s->is_tiered) {
    for (int32_t i = 0; i < num_refs; ++i) {
      out_hot_slots[static_cast<size_t>(i)] = refs[i].idx_phys_blk;
    }
    return Status::ok();
  }

  const int32_t stride = (max_blocks_per_slot > 0) ? max_blocks_per_slot : s->max_blocks;
  ColdLayerPtrs cp{};
  std::vector<BlockTransfer> partial_restores;
  std::vector<BlockTablePatch> patches;
  patches.reserve(static_cast<size_t>(num_refs) * 2ULL);
  std::array<int32_t, RuntimeConfig::kMaxSupportedBatchSize> dirty_min;
  std::array<int32_t, RuntimeConfig::kMaxSupportedBatchSize> dirty_max;
  dirty_min.fill(INT_MAX);
  dirty_max.fill(-1);

  {
    std::lock_guard<std::mutex> lock(s->gpu_mu[static_cast<size_t>(gpu_id)]);
    Status st = s->ensure_cold_allocated_locked(gpu_id, qsa_layer_idx);
    if (!st) return st;

    auto& layer = *s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
    cp = layer.cold_ptrs();
    auto* h_bt = cp.h_bt;

    for (int32_t i = 0; i < num_refs; ++i) {
      const auto& r = refs[i];
      if (r.slot_id < 0 || r.slot_id >= s->max_slots || r.logical_blk < 0 ||
          r.logical_blk >= stride || r.idx_phys_blk < 0 || r.idx_phys_blk >= s->max_blocks) {
        return Status::error("kv_tier_prepare_write_slots_paged: block ref out of bounds");
      }

      const int64_t flat_idx = static_cast<int64_t>(r.slot_id) * stride + r.logical_blk;
      const int32_t existing = layer.lru.block_to_slot[static_cast<size_t>(r.idx_phys_blk)];
      if (existing >= 0) {
        layer.lru.touch(existing);
        out_hot_slots[static_cast<size_t>(i)] = existing;
        layer.phys_owner_slot[static_cast<size_t>(r.idx_phys_blk)] = r.slot_id;
        layer.phys_owner_logical[static_cast<size_t>(r.idx_phys_blk)] = r.logical_blk;
        if (h_bt[flat_idx] != existing) {
          h_bt[flat_idx] = existing;
          patches.push_back({r.slot_id, r.logical_blk, existing});
          dirty_min[static_cast<size_t>(r.slot_id)] =
              std::min(dirty_min[static_cast<size_t>(r.slot_id)], r.logical_blk);
          dirty_max[static_cast<size_t>(r.slot_id)] =
              std::max(dirty_max[static_cast<size_t>(r.slot_id)], r.logical_blk);
        }
        continue;
      }

      int32_t evicted_phys = -1;
      const int32_t hot_slot = layer.lru.acquire_slot(r.idx_phys_blk, evicted_phys);
      out_hot_slots[static_cast<size_t>(i)] = hot_slot;
      if (evicted_phys >= 0 && evicted_phys < s->max_blocks) {
        const int32_t ev_s = layer.phys_owner_slot[static_cast<size_t>(evicted_phys)];
        const int32_t ev_lb = layer.phys_owner_logical[static_cast<size_t>(evicted_phys)];
        if (ev_s >= 0 && ev_s < s->max_slots && ev_lb >= 0 && ev_lb < stride) {
          const int64_t ev_flat = static_cast<int64_t>(ev_s) * stride + ev_lb;
          h_bt[ev_flat] = -1;
          patches.push_back({ev_s, ev_lb, -1});
          dirty_min[static_cast<size_t>(ev_s)] =
              std::min(dirty_min[static_cast<size_t>(ev_s)], ev_lb);
          dirty_max[static_cast<size_t>(ev_s)] =
              std::max(dirty_max[static_cast<size_t>(ev_s)], ev_lb);
        }
        layer.phys_owner_slot[static_cast<size_t>(evicted_phys)] = -1;
        layer.phys_owner_logical[static_cast<size_t>(evicted_phys)] = -1;
        s->evictions.fetch_add(1, std::memory_order_relaxed);
        layer.evictions_this_seq.fetch_add(1, std::memory_order_relaxed);
        out_any_evicted = true;
      }

      layer.phys_owner_slot[static_cast<size_t>(r.idx_phys_blk)] = r.slot_id;
      layer.phys_owner_logical[static_cast<size_t>(r.idx_phys_blk)] = r.logical_blk;
      h_bt[flat_idx] = hot_slot;
      patches.push_back({r.slot_id, r.logical_blk, hot_slot});
      dirty_min[static_cast<size_t>(r.slot_id)] =
          std::min(dirty_min[static_cast<size_t>(r.slot_id)], r.logical_blk);
      dirty_max[static_cast<size_t>(r.slot_id)] =
          std::max(dirty_max[static_cast<size_t>(r.slot_id)], r.logical_blk);

      if (r.is_partial) {
        partial_restores.push_back({r.idx_phys_blk, hot_slot});
      }
    }
  }

  // Issue ALL CUDA sync/copies strictly OUTSIDE gpu_mu!
  // If any hot slot is evicted OR a partial block is restored from cold RAM, wait (GPU-only,
  // ZERO host sync!) on this layer's last archive_done_event so evicted blocks are guaranteed
  // freshly archived before overwriting their old hot slot or reading them via direct UVA!
  if (out_any_evicted || !partial_restores.empty()) {
    const auto& layer = *s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
    Status wst = s->wait_archive_event(layer, compute_stream);
    if (!wst) return wst;
  }

  Status st = issue_coalesced_kv_copies(cp, partial_restores, /*cold_to_hot=*/true,
                                        s->block_bytes_per_tensor, s->scale_bytes_per_block,
                                        d_hot_k_pool, d_hot_v_pool, d_hot_k_scales, d_hot_v_scales,
                                        compute_stream);
  if (!st) return st;
  return s->issue_block_table_patches(d_all_block_tables, stride, cp.h_bt, patches, dirty_min,
                                      dirty_max, compute_stream);
}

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
                                    void* copy_stream) {
  if (num_blocks <= 0 || !idx_phys_blks || !hot_slots) return Status::ok();
  KvTierState* s = lookup_state(mgr);
  if (!s) return Status::error("kv_tier_archive_blocks_paged: KvTierManager not initialized");
  if (!s->is_tiered) return Status::ok();
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= s->num_qsa_layers) {
    return Status::error("kv_tier_archive_blocks_paged: invalid gpu_id or qsa_layer_idx");
  }

  ColdLayerPtrs cp{};
  {
    std::lock_guard<std::mutex> lock(s->gpu_mu[static_cast<size_t>(gpu_id)]);
    Status st = s->ensure_cold_allocated_locked(gpu_id, qsa_layer_idx);
    if (!st) return st;
    cp = s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)]->cold_ptrs();
  }

  std::vector<BlockTransfer> transfers;
  transfers.reserve(static_cast<size_t>(num_blocks));
  for (int32_t i = 0; i < num_blocks; ++i) {
    const int32_t p = idx_phys_blks[i];
    const int32_t h = hot_slots[i];
    if (p >= 0 && p < s->max_blocks && h >= 0 && h < s->hot_slots_per_layer) {
      transfers.push_back({p, h});
    }
  }
  Status st = issue_coalesced_kv_copies(cp, transfers, /*cold_to_hot=*/false,
                                        s->block_bytes_per_tensor, s->scale_bytes_per_block,
                                        const_cast<void*>(d_hot_k_pool),
                                        const_cast<void*>(d_hot_v_pool),
                                        const_cast<void*>(d_hot_k_scales),
                                        const_cast<void*>(d_hot_v_scales), copy_stream);
  if (!st) return st;
  if (!transfers.empty()) {
    auto& layer = *s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
    return s->record_archive_event(layer, copy_stream);
  }
  return Status::ok();
}

Status kv_tier_restore_snapshot_paged(KvTierManager& mgr, int32_t gpu_id, int32_t qsa_layer_idx,
                                      const int32_t* phys, const int32_t* hot, int32_t count,
                                      const KvSnapshotSlice& src, void* hot_k, void* hot_v,
                                      void* hot_ks, void* hot_vs, void* stream) {
  auto* s = lookup_state(mgr);
  if (!s || !s->is_tiered || gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 ||
      qsa_layer_idx >= s->num_qsa_layers || count < 1 || count > s->hot_slots_per_layer ||
      !phys || !hot || !src.k || !src.v || !hot_k || !hot_v ||
      src.block_bytes != s->block_bytes_per_tensor || src.scale_bytes != s->scale_bytes_per_block ||
      (src.scale_bytes && (!src.ks || !src.vs || !hot_ks || !hot_vs))) {
    return Status::error("Invalid tiered KV snapshot slice");
  }
  ColdLayerPtrs cp{};
  std::vector<BlockTransfer> transfers;
  transfers.reserve(count);
  {
    std::lock_guard<std::mutex> lock(s->gpu_mu[static_cast<size_t>(gpu_id)]);
    auto& layer = *s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
    cp = layer.cold_ptrs();
    if (!cp.cold_k || !cp.cold_v || (src.scale_bytes && (!cp.cold_ks || !cp.cold_vs)))
      return Status::error("Missing pinned KV archive");
    for (int i = 0; i < count; ++i) {
      if (phys[i] < 0 || phys[i] >= s->max_blocks || hot[i] < 0 ||
          hot[i] >= s->hot_slots_per_layer || layer.lru.block_to_slot[phys[i]] != hot[i])
        return Status::error("Stale KV snapshot assignment");
      transfers.push_back({phys[i], hot[i]});
    }
  }

  // Stage directly into the physical cold archive, then upload from
  // pinned memory. A device-to-host copy of the same data is unnecessary.
  for (int i = 0; i < count;) {
    int n = 1;
    while (i + n < count && phys[i + n] == phys[i] + n) ++n;
    auto copy = [&](uint8_t* dst, const uint8_t* ptr, size_t stride) {
      std::memcpy(dst + phys[i] * stride, ptr + i * stride, n * stride);
    };
    copy(cp.cold_k, src.k, src.block_bytes);
    copy(cp.cold_v, src.v, src.block_bytes);
    if (src.scale_bytes) {
      copy(cp.cold_ks, src.ks, src.scale_bytes);
      copy(cp.cold_vs, src.vs, src.scale_bytes);
    }
    i += n;
  }
  return issue_coalesced_kv_copies(cp, transfers, /*cold_to_hot=*/true, src.block_bytes, src.scale_bytes,
                                   hot_k, hot_v, hot_ks, hot_vs, stream);
}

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
                                    int32_t num_queries) {
  KvTierState* s = lookup_state(mgr);
  if (!s) return Status::error("kv_tier_resolve_misses_paged: KvTierManager not initialized");
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= s->num_qsa_layers) {
    return Status::error("kv_tier_resolve_misses_paged: invalid gpu_id or qsa_layer_idx");
  }

  const int32_t budget_blocks = s->model_cfg.qsa_top_k_blocks;
  const uint64_t q_cnt = static_cast<uint64_t>(std::max<int32_t>(1, num_queries));
  if (num_misses <= 0 || !misses || !s->is_tiered) {
    const uint64_t lookups = q_cnt * static_cast<uint64_t>(budget_blocks);
    s->total_block_lookups.fetch_add(lookups, std::memory_order_relaxed);
    s->hot_hits.fetch_add(lookups, std::memory_order_relaxed);
    return Status::ok();
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t stride = (max_blocks_per_slot > 0) ? max_blocks_per_slot : s->max_blocks;
  ColdLayerPtrs cp{};
  std::vector<BlockTransfer> transfers;
  std::vector<BlockTablePatch> patches;
  transfers.reserve(static_cast<size_t>(num_misses));
  patches.reserve(static_cast<size_t>(num_misses) * 2ULL);
  std::array<int32_t, RuntimeConfig::kMaxSupportedBatchSize> dirty_min;
  std::array<int32_t, RuntimeConfig::kMaxSupportedBatchSize> dirty_max;
  dirty_min.fill(INT_MAX);
  dirty_max.fill(-1);

  {
    std::lock_guard<std::mutex> lock(s->gpu_mu[static_cast<size_t>(gpu_id)]);
    Status st = s->ensure_cold_allocated_locked(gpu_id, qsa_layer_idx);
    if (!st) return st;

    auto& layer = *s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
    cp = layer.cold_ptrs();
    auto* h_bt = cp.h_bt;

    // Pin/touch ALL active slots' protected blocks FIRST so resolving one slot's cold miss
    // NEVER evicts any active slot's hot blocks needed in the same attention step!
    if (h_protected_idx_phys && num_protected > 0) {
      for (int32_t i = 0; i < num_protected; ++i) {
        const int32_t pid = h_protected_idx_phys[i];
        if (pid >= 0 && pid < s->max_blocks) {
          const int32_t pslot = layer.lru.block_to_slot[static_cast<size_t>(pid)];
          if (pslot >= 0) layer.lru.touch(pslot);
        }
      }
    }

    for (int32_t i = 0; i < num_misses; ++i) {
      const auto& m = misses[i];
      if (m.slot_id < 0 || m.slot_id >= s->max_slots || m.logical_blk < 0 ||
          m.logical_blk >= stride || m.idx_phys_blk < 0 || m.idx_phys_blk >= s->max_blocks) {
        continue;
      }

      const int64_t flat_idx = static_cast<int64_t>(m.slot_id) * stride + m.logical_blk;
      const int32_t existing = layer.lru.block_to_slot[static_cast<size_t>(m.idx_phys_blk)];
      if (existing >= 0) {
        layer.lru.touch(existing);
        if (h_bt[flat_idx] != existing) {
          h_bt[flat_idx] = existing;
          patches.push_back({m.slot_id, m.logical_blk, existing});
          dirty_min[static_cast<size_t>(m.slot_id)] =
              std::min(dirty_min[static_cast<size_t>(m.slot_id)], m.logical_blk);
          dirty_max[static_cast<size_t>(m.slot_id)] =
              std::max(dirty_max[static_cast<size_t>(m.slot_id)], m.logical_blk);
        }
        continue;
      }

      int32_t evicted_phys = -1;
      const int32_t hot_slot = layer.lru.acquire_slot(m.idx_phys_blk, evicted_phys);
      if (evicted_phys >= 0 && evicted_phys < s->max_blocks) {
        const int32_t ev_s = layer.phys_owner_slot[static_cast<size_t>(evicted_phys)];
        const int32_t ev_lb = layer.phys_owner_logical[static_cast<size_t>(evicted_phys)];
        if (ev_s >= 0 && ev_s < s->max_slots && ev_lb >= 0 && ev_lb < stride) {
          const int64_t ev_flat = static_cast<int64_t>(ev_s) * stride + ev_lb;
          h_bt[ev_flat] = -1;
          patches.push_back({ev_s, ev_lb, -1});
          dirty_min[static_cast<size_t>(ev_s)] =
              std::min(dirty_min[static_cast<size_t>(ev_s)], ev_lb);
          dirty_max[static_cast<size_t>(ev_s)] =
              std::max(dirty_max[static_cast<size_t>(ev_s)], ev_lb);
        }
        layer.phys_owner_slot[static_cast<size_t>(evicted_phys)] = -1;
        layer.phys_owner_logical[static_cast<size_t>(evicted_phys)] = -1;
        s->evictions.fetch_add(1, std::memory_order_relaxed);
        layer.evictions_this_seq.fetch_add(1, std::memory_order_relaxed);
      }

      layer.phys_owner_slot[static_cast<size_t>(m.idx_phys_blk)] = m.slot_id;
      layer.phys_owner_logical[static_cast<size_t>(m.idx_phys_blk)] = m.logical_blk;
      h_bt[flat_idx] = hot_slot;
      patches.push_back({m.slot_id, m.logical_blk, hot_slot});
      dirty_min[static_cast<size_t>(m.slot_id)] =
          std::min(dirty_min[static_cast<size_t>(m.slot_id)], m.logical_blk);
      dirty_max[static_cast<size_t>(m.slot_id)] =
          std::max(dirty_max[static_cast<size_t>(m.slot_id)], m.logical_blk);

      transfers.push_back({m.idx_phys_blk, hot_slot});
    }
  }

  // Issue ALL coalesced K/V/scale H2D + bulk dirty-slice block-table DMA strictly OUTSIDE gpu_mu!
  Status st = issue_coalesced_kv_copies(cp, transfers, /*cold_to_hot=*/true,
                                        s->block_bytes_per_tensor, s->scale_bytes_per_block,
                                        d_hot_k_pool, d_hot_v_pool, d_hot_k_scales, d_hot_v_scales,
                                        copy_stream);
  if (!st) return st;
  st = s->issue_block_table_patches(d_all_block_tables, stride, cp.h_bt, patches, dirty_min,
                                    dirty_max, copy_stream);
  if (!st) return st;

  const auto t1 = std::chrono::steady_clock::now();
  const uint64_t fetch_ns =
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  const uint64_t fetched_now = static_cast<uint64_t>(transfers.size());
  const uint64_t step_total =
      std::max<uint64_t>(q_cnt * static_cast<uint64_t>(budget_blocks), fetched_now);
  s->total_block_lookups.fetch_add(step_total, std::memory_order_relaxed);
  s->hot_hits.fetch_add(step_total - fetched_now, std::memory_order_relaxed);
  s->cold_fetches.fetch_add(fetched_now, std::memory_order_relaxed);
  if (fetched_now > 0) {
    s->total_miss_fetch_ns.fetch_add(fetch_ns, std::memory_order_relaxed);
  }
  return Status::ok();
}

void kv_tier_release_phys_blocks(KvTierManager& mgr,
                                 int32_t gpu_id,
                                 int32_t qsa_layer_idx,
                                 const int32_t* idx_phys_blks,
                                 int32_t num_blocks) {
  KvTierState* s = lookup_state(mgr);
  if (!s || !s->is_tiered || !idx_phys_blks || num_blocks <= 0) return;
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= s->num_qsa_layers) return;

  std::lock_guard<std::mutex> lock(s->gpu_mu[static_cast<size_t>(gpu_id)]);
  auto& layer = *s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
  auto* h_bt = static_cast<int32_t*>(layer.h_block_table.host_ptr);

  for (int32_t i = 0; i < num_blocks; ++i) {
    const int32_t pid = idx_phys_blks[i];
    if (pid < 0 || pid >= s->max_blocks) continue;
    const int32_t own_s = layer.phys_owner_slot[static_cast<size_t>(pid)];
    const int32_t own_lb = layer.phys_owner_logical[static_cast<size_t>(pid)];
    if (h_bt && own_s >= 0 && own_s < s->max_slots && own_lb >= 0 && own_lb < s->max_blocks) {
      h_bt[static_cast<int64_t>(own_s) * s->max_blocks + own_lb] = -1;
    }
    layer.phys_owner_slot[static_cast<size_t>(pid)] = -1;
    layer.phys_owner_logical[static_cast<size_t>(pid)] = -1;
    layer.lru.release_block(pid);
  }
  if (layer.lru.is_empty()) {
    // Popping a stack populated in logical order would assign reversed GPU
    // slots to the next prompt. That turns each contiguous KV copy into
    // thousands of tiny DMA submissions. Reorder only when no live slot
    // references this layer and leave the unused part of the pool untouched.
    auto& lru = layer.lru;
    std::iota(lru.free_slots.rbegin(), lru.free_slots.rend() - lru.untouched_slots, 0);
    lru.untouched_slots = lru.free_slots.size();
    layer.evictions_this_seq.store(0, std::memory_order_relaxed);
  }
}

Status kv_tier_get_hot_slots(const KvTierManager& mgr, int32_t gpu_id, int32_t qsa_layer_idx,
                             const int32_t* phys, int32_t count, int32_t* slots) {
  KvTierState* s = lookup_state(mgr);
  if (!s || gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 ||
      qsa_layer_idx >= s->num_qsa_layers || !phys || !slots || count < 0) {
    return Status::error("Invalid KV hot slot query");
  }
  std::lock_guard<std::mutex> lock(s->gpu_mu[static_cast<size_t>(gpu_id)]);
  const auto* mapping = s->is_tiered ? s->layers[gpu_id][qsa_layer_idx]->lru.block_to_slot.data()
                                     : nullptr;
  for (int32_t i = 0; i < count; ++i) {
    if (phys[i] < 0 || phys[i] >= s->max_blocks) return Status::error("Invalid KV block ID");
    slots[i] = s->is_tiered ? mapping[phys[i]] : phys[i];
  }
  return Status::ok();
}

int32_t kv_tier_get_hot_slot(const KvTierManager& mgr,
                             int32_t gpu_id,
                             int32_t qsa_layer_idx,
                             int32_t idx_phys_blk) {
  KvTierState* s = lookup_state(mgr);
  if (!s || gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= s->num_qsa_layers) {
    return -1;
  }
  if (idx_phys_blk < 0 || idx_phys_blk >= s->max_blocks) return -1;
  if (!s->is_tiered) return idx_phys_blk;
  std::lock_guard<std::mutex> lock(s->gpu_mu[static_cast<size_t>(gpu_id)]);
  return s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)]
      ->lru.block_to_slot[static_cast<size_t>(idx_phys_blk)];
}

bool kv_tier_copy_block_from_cold(const KvTierManager& mgr,
                                  int32_t gpu_id,
                                  int32_t qsa_layer_idx,
                                  int32_t idx_phys_blk,
                                  void* dst_k,
                                  void* dst_v,
                                  void* dst_ks,
                                  void* dst_vs) {
  KvTierState* s = lookup_state(mgr);
  if (!s || !s->is_tiered || gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 ||
      qsa_layer_idx >= s->num_qsa_layers || idx_phys_blk < 0 || idx_phys_blk >= s->max_blocks) {
    return false;
  }
  ColdLayerPtrs cp{};
  {
    std::lock_guard<std::mutex> lock(s->gpu_mu[static_cast<size_t>(gpu_id)]);
    cp = s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)]->cold_ptrs();
  }
  if (!cp.cold_k || !cp.cold_v) return false;
  const size_t kv_off = static_cast<size_t>(idx_phys_blk) * s->block_bytes_per_tensor;
  if (dst_k) std::memcpy(dst_k, cp.cold_k + kv_off, s->block_bytes_per_tensor);
  if (dst_v) std::memcpy(dst_v, cp.cold_v + kv_off, s->block_bytes_per_tensor);
  if (s->scale_bytes_per_block > 0) {
    const size_t sc_off = static_cast<size_t>(idx_phys_blk) * s->scale_bytes_per_block;
    if (dst_ks && cp.cold_ks) std::memcpy(dst_ks, cp.cold_ks + sc_off, s->scale_bytes_per_block);
    if (dst_vs && cp.cold_vs) std::memcpy(dst_vs, cp.cold_vs + sc_off, s->scale_bytes_per_block);
  }
  return true;
}

KvColdUvaView kv_tier_get_cold_uva_view(const KvTierManager& mgr,
                                        int32_t gpu_id,
                                        int32_t qsa_layer_idx) {
  KvColdUvaView out{};
  KvTierState* s = lookup_state(mgr);
  if (!s || !s->is_tiered || gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 ||
      qsa_layer_idx >= s->num_qsa_layers) {
    return out;
  }
  // cold_uva_view is populated during init() before registration and immutable until shutdown().
  return s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)]->cold_uva_view;
}

Status kv_tier_stage_cold_prefix(const KvTierManager& mgr, int32_t gpu_id, int32_t layer_idx,
                                 const int32_t* phys, int32_t block_count, int32_t first_write,
                                 void* stage, size_t capacity, void* stream, KvColdUvaView& out) {
  out = {};
  KvTierState* s = lookup_state(mgr);
  if (!s || gpu_id < 0 || gpu_id > 1 || layer_idx < 0 || layer_idx >= s->num_qsa_layers ||
      !phys || block_count < 0 || block_count > s->max_blocks || first_write < 0 ||
      first_write > block_count) {
    return Status::error("Invalid cold KV prefix request");
  }
  if (!stage || !s->is_tiered || !s->scale_bytes_per_block) return Status::ok();
  const auto& layer = *s->layers[gpu_id][layer_idx];
  int32_t cold = 0;
  ColdLayerPtrs src;
  {
    std::lock_guard<std::mutex> lock(s->gpu_mu[gpu_id]);
    // A full-table scan also verifies that none of the current writes
    // were evicted. Multiple slots, restores and partial-block rewrites
    // can all break the usual cold-prefix/hot-suffix pattern.
    const auto& slots = layer.lru.block_to_slot;
    for (int32_t i = 0; i < block_count; ++i) {
      if (phys[i] != i) return Status::ok();
      if (slots[i] < 0) {
        if (i != cold || i >= first_write) return Status::ok();
        ++cold;
      }
    }
    src = layer.cold_ptrs();
  }
  const size_t data_bytes = static_cast<size_t>(cold) * s->block_bytes_per_tensor;
  const size_t scale_bytes = static_cast<size_t>(cold) * s->scale_bytes_per_block;
  if (!cold || data_bytes + scale_bytes > capacity / 2) return Status::ok();
  auto st = s->wait_archive_event(layer, stream);
  if (!st) return st;
  auto* dst = static_cast<uint8_t*>(stage);
  const uint8_t* sources[] = {src.cold_k, src.cold_v, src.cold_ks, src.cold_vs};
  for (int i = 0; i < 4; ++i) {
    const size_t bytes = i < 2 ? data_bytes : scale_bytes;
    st = cuda_memcpy_async(dst, sources[i], bytes, MemorySpace::Device, MemorySpace::PinnedHost, stream);
    if (!st) return st;
    dst += bytes;
  }
  auto* base = static_cast<uint8_t*>(stage);
  out = {base, base + data_bytes, base + 2 * data_bytes,
         base + 2 * data_bytes + scale_bytes, cold};
  return Status::ok();
}

Status kv_tier_sync_archive_to_compute(KvTierManager& mgr,
                                       int32_t gpu_id,
                                       int32_t qsa_layer_idx,
                                       void* copy_stream,
                                       void* compute_stream) {
  KvTierState* s = lookup_state(mgr);
  if (!s) return Status::error("kv_tier_sync_archive_to_compute: KvTierManager not initialized");
  if (!s->is_tiered) return Status::ok();
  if (gpu_id < 0 || gpu_id > 1 || qsa_layer_idx < 0 || qsa_layer_idx >= s->num_qsa_layers) {
    return Status::error("kv_tier_sync_archive_to_compute: invalid gpu_id or qsa_layer_idx");
  }
  if (copy_stream != nullptr && copy_stream == compute_stream) return Status::ok();
  auto& layer = *s->layers[static_cast<size_t>(gpu_id)][static_cast<size_t>(qsa_layer_idx)];
  if (copy_stream != nullptr) {
    Status st = s->record_archive_event(layer, copy_stream);
    if (!st) return st;
  }
  return s->wait_archive_event(layer, compute_stream);
}

}  // namespace ait::host
