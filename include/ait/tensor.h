#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ait {

struct Status {
  int32_t code = 0;  // 0 == OK
  std::string message;

  static Status ok() { return Status{0, {}}; }
  static Status error(std::string msg, int32_t c = -1) {
    return Status{c == 0 ? -1 : c, std::move(msg)};
  }
  bool is_ok() const { return code == 0; }
  explicit operator bool() const { return is_ok(); }
};

enum class DType : uint8_t {
  FP32 = 0,
  FP16 = 1,
  BF16 = 2,
  FP8_E4M3 = 3,
  FP8_E5M2 = 4,
  FP4_E2M1 = 5,
  INT8 = 6,
  INT4_PACKED = 7,  // Packed 8x INT4 inside uint32_t
  UINT32 = 8,
  INT32 = 9,
  INT64 = 10,
  UINT8 = 11,
};

enum class QuantScheme : uint8_t {
  None = 0,
  MarlinW4A16_G128 = 1,  // sm_86 Marlin tile 16x64 INT4, group_size=128
  MarlinW4A16_G64 = 2,   // sm_86 Marlin tile 16x64 INT4, group_size=64
  W8A16_PerChannel = 3,  // INT8/FP8 per-out-channel weight-only
  W8A16_G128 = 4,        // W8A16 group-128 for high-fidelity dense & lm_head
  Fp8E4M3_Block = 5,     // FP8-E4M3 with per-row/per-block scale (Engram, Indexer, Tiered KV)
  Fp4E2M1_QatG16 = 6,    // Qwen4 QAT FP4-E2M1 with group-16 scale (VRAM 256K KV)
};

enum class MemorySpace : uint8_t {
  Host = 0,
  PinnedHost = 1,    // cudaHostAllocDefault (cached host RAM, fast DMA)
  PinnedHostWC = 2,  // cudaHostAllocWriteCombined | cudaHostAllocMapped (PHB mailbox)
  Device = 3,        // GPU GDDR6 VRAM
  Unified = 4,
  MmapFile = 5,
};

inline uint32_t dtype_bits(DType dt) {
  switch (dt) {
    case DType::FP32:
    case DType::UINT32:
    case DType::INT32:
      return 32;
    case DType::FP16:
    case DType::BF16:
      return 16;
    case DType::FP8_E4M3:
    case DType::FP8_E5M2:
    case DType::INT8:
    case DType::UINT8:
      return 8;
    case DType::FP4_E2M1:
      return 4;
    case DType::INT4_PACKED:
      return 32;  // Each element is a uint32_t holding 8x INT4 nibbles
    case DType::INT64:
      return 64;
  }
  return 0;
}

inline size_t dtype_nbytes(DType dt, int64_t numel) {
  if (numel <= 0) return 0;
  uint32_t bits = dtype_bits(dt);
  return (static_cast<size_t>(numel) * bits + 7) / 8;
}

const char* dtype_name(DType dt);
const char* quant_scheme_name(QuantScheme q);
bool parse_dtype(const std::string& s, DType& out);
bool parse_quant_scheme(const std::string& s, QuantScheme& out);

// Non-owning lightweight multi-dimensional view (up to 5D), safe to pass by value into kernels.
struct TensorView {
  void* data = nullptr;
  std::array<int64_t, 5> shape = {0, 0, 0, 0, 0};
  std::array<int64_t, 5> strides = {0, 0, 0, 0, 0};  // In elements
  uint8_t ndim = 0;
  DType dtype = DType::BF16;
  MemorySpace mem_space = MemorySpace::Device;
  int8_t device_id = -1;

  bool empty() const { return data == nullptr || ndim == 0 || numel() == 0; }

  int64_t numel() const {
    if (ndim == 0) return 0;
    int64_t n = 1;
    for (uint8_t i = 0; i < ndim; ++i) n *= shape[i];
    return n;
  }

  size_t nbytes() const { return dtype_nbytes(dtype, numel()); }

  bool is_contiguous() const {
    if (ndim == 0) return true;
    int64_t expected = 1;
    for (int i = static_cast<int>(ndim) - 1; i >= 0; --i) {
      if (shape[i] != 1 && strides[i] != expected) return false;
      expected *= shape[i];
    }
    return true;
  }

  template <typename T>
  T* as() const {
    return reinterpret_cast<T*>(data);
  }

  static TensorView make_contiguous(void* ptr,
                                    std::initializer_list<int64_t> dims,
                                    DType dt,
                                    MemorySpace space = MemorySpace::Device,
                                    int8_t dev = 0) {
    TensorView v;
    v.data = ptr;
    v.dtype = dt;
    v.mem_space = space;
    v.device_id = dev;
    v.ndim = static_cast<uint8_t>(dims.size() > 5 ? 5 : dims.size());
    size_t idx = 0;
    for (int64_t d : dims) {
      if (idx < 5) v.shape[idx++] = d;
    }
    int64_t stride = 1;
    for (int i = static_cast<int>(v.ndim) - 1; i >= 0; --i) {
      v.strides[i] = stride;
      stride *= v.shape[i];
    }
    return v;
  }

  TensorView slice_dim0(int64_t start, int64_t count) const {
    TensorView out = *this;
    if (ndim == 0 || start < 0 || count < 0 || start + count > shape[0]) {
      out.data = nullptr;
      out.ndim = 0;
      return out;
    }
    const size_t elem_offset = static_cast<size_t>(start) * static_cast<size_t>(strides[0]);
    const size_t byte_offset = dtype_nbytes(dtype, static_cast<int64_t>(elem_offset));
    out.data = static_cast<uint8_t*>(data) + byte_offset;
    out.shape[0] = count;
    return out;
  }
};

// Descriptor for a single quantized linear projection (Attention, Shared Expert, lm_head, or MTP).
struct QuantLinearDesc {
  QuantScheme scheme = QuantScheme::None;
  int32_t in_features = 0;   // K
  int32_t out_features = 0;  // N (local TP shard)
  int32_t group_size = 128;  // 128, 64, or -1 (per-channel)
  TensorView qweight;        // Marlin packed uint32 [K/16, N*2] or W8 [N, K]
  TensorView scales;         // FP16/BF16 per-group scales (Marlin-permuted for W4)
  TensorView qzeros;         // Optional packed zero points (empty for symmetric INT4)
  TensorView g_idx;          // Optional GPTQ desc_act index (empty for AWQ)
  TensorView bias;           // Optional BF16/FP16 bias [N]
};

// 4-stream Hyper-Connection block (replaces standard pre/post RMSNorm in Qwen4-35B-A3B).
// Checkpoint keys:
//   layers.<L>.{attn,mlp}_hyper_connection.{hc_norm[8192], input_mix_weight_down[256,8192],
//                                           input_mix_weight_up[8192,256], block_inject_weight[4,8192]}
//   model.language_model.hyper_connection_mixer.{hc_norm[8192], input_mix_weight_down[256,8192],
//                                                input_mix_weight_up[8192,256]}
struct HyperConnectionDesc {
  int32_t hc_count = 4;
  int32_t hc_lowrank = 256;
  int32_t hidden_size = 2048;
  TensorView hc_norm;              // BF16 [hc_count * hidden_size] (8192)
  QuantLinearDesc input_mix_down;  // [hc_lowrank, hc_count * hidden_size] (256 x 8192)
  QuantLinearDesc input_mix_up;    // [hc_count * hidden_size, hc_lowrank] (8192 x 256)
  TensorView block_inject_weight;  // BF16 [hc_count, hc_count * hidden_size] (4 x 8192); empty on final mixer
};

// One GPU's EP=2 shard of 128 local routed experts + replicated router + TP=2 shared expert.
struct MarlinMoeLayerWeights {
  int32_t layer_idx = 0;
  int32_t expert_start = 0;       // 0 on GPU0, 128 on GPU1
  int32_t num_local_experts = 0;  // 128
  int32_t num_total_experts = 256;
  int32_t hidden_size = 2048;
  int32_t moe_intermediate_size = 512;
  QuantScheme routed_scheme = QuantScheme::MarlinW4A16_G128;

  // Stacked across local experts [num_local_experts, ...]
  TensorView gate_up_qweight;  // Marlin packed [E_local, K/16, (2*I)*2] uint32
  TensorView gate_up_scales;   // Marlin-permuted [E_local, K/g, 2*I] fp16/bf16
  TensorView down_qweight;     // Marlin packed [E_local, I/16, K*2] uint32
  TensorView down_scales;      // Marlin-permuted [E_local, I/g, K] fp16/bf16

  // Replicated router weight [num_total_experts, hidden_size] BF16/FP32 for zero-dispatch EP=2
  TensorView router_weight;

  // TP=2 Shared Expert (W4A16-g64 in speed profile, W8A16 in fidelity profile)
  QuantLinearDesc shared_gate_up;
  QuantLinearDesc shared_down;
  TensorView shared_gate_weight;  // Optional sigmoid scalar gate [1, hidden_size] BF16
};

// ---------------------------------------------------------------------------
// Core CUDA & Memory RAII Wrappers (implemented in src/core/cuda_utils.cpp & arena.cpp)
// Opaque handles allow non-CUDA translation units to include tensor.h cleanly.
// ---------------------------------------------------------------------------

class CudaStream {
 public:
  CudaStream() = default;
  ~CudaStream();
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;
  CudaStream(CudaStream&& other) noexcept;
  CudaStream& operator=(CudaStream&& other) noexcept;

  Status create(int device_id, bool high_priority = false);
  void destroy();
  Status synchronize() const;

  void* native_handle() const { return handle_; }
  int device_id() const { return device_id_; }
  bool valid() const { return handle_ != nullptr; }

 private:
  void* handle_ = nullptr;
  int device_id_ = -1;
};

class CudaEvent {
 public:
  CudaEvent() = default;
  ~CudaEvent();
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
  CudaEvent(CudaEvent&& other) noexcept;
  CudaEvent& operator=(CudaEvent&& other) noexcept;

  Status create(int device_id, bool enable_timing = true);
  void destroy();
  Status record(const CudaStream& stream);
  Status record_raw(void* raw_cuda_stream);
  Status synchronize() const;
  Status wait_on(const CudaStream& stream) const;
  static float elapsed_ms(const CudaEvent& start, const CudaEvent& end);

  void* native_handle() const { return handle_; }
  bool valid() const { return handle_ != nullptr; }

 private:
  void* handle_ = nullptr;
  int device_id_ = -1;
};

class CudaGraph {
 public:
  CudaGraph() = default;
  ~CudaGraph();
  CudaGraph(const CudaGraph&) = delete;
  CudaGraph& operator=(const CudaGraph&) = delete;
  CudaGraph(CudaGraph&& other) noexcept;
  CudaGraph& operator=(CudaGraph&& other) noexcept;

  Status begin_capture(const CudaStream& stream);
  Status end_capture(const CudaStream& stream);
  Status launch(const CudaStream& stream) const;
  void destroy();

  bool ready() const { return exec_ != nullptr; }

 private:
  void* graph_ = nullptr;
  void* exec_ = nullptr;
  int device_id_ = -1;
};

struct CudaDeviceInfo {
  int device_id = -1;
  std::string name;
  std::string pci_bus_id;
  int sm_major = 0;
  int sm_minor = 0;
  size_t total_vram_bytes = 0;
  size_t free_vram_bytes = 0;
  int multiprocessor_count = 0;
};

Status cuda_get_device_count(int& count);
Status cuda_get_device_info(int device_id, CudaDeviceInfo& out);
Status cuda_set_device(int device_id);
Status cuda_can_access_peer(int src_dev, int dst_dev, bool& can_access);
Status cuda_enable_peer_access(int src_dev, int dst_dev);
Status cuda_memcpy_async(void* dst, const void* src, size_t nbytes,
                         MemorySpace dst_space, MemorySpace src_space,
                         void* cuda_stream);
Status cuda_stream_synchronize(void* raw_cuda_stream);

// Bump-allocated VRAM workspace with checkpoint/restore for mutually exclusive
// Chunked Prefill / Streaming Vision Tower / Decode scratch reuse.
class DeviceArena {
 public:
  struct Checkpoint {
    size_t offset = 0;
  };

  DeviceArena() = default;
  ~DeviceArena();
  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;

  Status init(int device_id, size_t capacity_bytes);
  void release();

  void* alloc(size_t nbytes, size_t alignment = 256);
  TensorView alloc_tensor(std::initializer_list<int64_t> dims, DType dt, size_t alignment = 256);

  Checkpoint checkpoint() const { return Checkpoint{offset_}; }
  void restore(Checkpoint cp);
  void reset() { offset_ = 0; }

  int device_id() const { return device_id_; }
  size_t capacity_bytes() const { return capacity_; }
  size_t used_bytes() const { return offset_; }
  size_t peak_bytes() const { return peak_; }
  void* base_ptr() const { return base_; }

 private:
  int device_id_ = -1;
  void* base_ = nullptr;
  size_t capacity_ = 0;
  size_t offset_ = 0;
  size_t peak_ = 0;
};

// Scoped checkpoint guard for automatic DeviceArena rollback (e.g. after ViT streaming).
class ArenaScope {
 public:
  explicit ArenaScope(DeviceArena& arena) : arena_(arena), cp_(arena.checkpoint()) {}
  ~ArenaScope() { arena_.restore(cp_); }
  ArenaScope(const ArenaScope&) = delete;
  ArenaScope& operator=(const ArenaScope&) = delete;

 private:
  DeviceArena& arena_;
  DeviceArena::Checkpoint cp_;
};

// Managed pool for Tier-1 Pinned Host DDR4 allocations (cached + write-combined WC).
class PinnedHostPool {
 public:
  struct Allocation {
    void* host_ptr = nullptr;
    void* device_ptr = nullptr;  // Non-null when write_combined/mapped is true
    size_t nbytes = 0;
    bool write_combined = false;
    std::string tag;
  };

  PinnedHostPool() = default;
  ~PinnedHostPool();
  PinnedHostPool(const PinnedHostPool&) = delete;
  PinnedHostPool& operator=(const PinnedHostPool&) = delete;

  Status allocate(size_t nbytes, bool write_combined, const std::string& tag, Allocation& out);
  Status free(void* host_ptr);
  void release_all();

  size_t total_allocated_bytes() const { return total_bytes_; }
  size_t allocation_count() const { return allocations_.size(); }

 private:
  std::vector<Allocation> allocations_;
  size_t total_bytes_ = 0;
};

}  // namespace ait
