#include "ait/tensor.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace ait {

namespace {
size_t align_up(size_t value, size_t alignment) {
  if (alignment <= 1) return value;
  return (value + alignment - 1) & ~(alignment - 1);
}
}  // namespace

// ---------------------------------------------------------------------------
// DeviceArena
// ---------------------------------------------------------------------------

DeviceArena::~DeviceArena() { release(); }

Status DeviceArena::init(int device_id, size_t capacity_bytes) {
  release();
  if (capacity_bytes == 0) {
    return Status::error("DeviceArena capacity_bytes must be > 0");
  }
  device_id_ = device_id;
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
  cudaError_t err = cudaSetDevice(device_id);
  if (err != cudaSuccess) {
    return Status::error(std::string("DeviceArena cudaSetDevice failed: ") +
                         cudaGetErrorString(err));
  }
  err = cudaMalloc(&base_, capacity_bytes);
  if (err != cudaSuccess) {
    base_ = nullptr;
    return Status::error(std::string("DeviceArena cudaMalloc failed: ") +
                         cudaGetErrorString(err));
  }
#else
  if (posix_memalign(&base_, 256, capacity_bytes) != 0) {
    base_ = nullptr;
    return Status::error("DeviceArena host-fallback posix_memalign failed");
  }
#endif
  capacity_ = capacity_bytes;
  offset_ = 0;
  peak_ = 0;
  return Status::ok();
}

void DeviceArena::release() {
  if (base_) {
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
    cudaSetDevice(device_id_);
    cudaFree(base_);
#else
    std::free(base_);
#endif
    base_ = nullptr;
  }
  capacity_ = 0;
  offset_ = 0;
  peak_ = 0;
  device_id_ = -1;
}

void* DeviceArena::alloc(size_t nbytes, size_t alignment) {
  if (!base_ || nbytes == 0) return nullptr;
  const size_t aligned_off = align_up(offset_, alignment);
  if (aligned_off + nbytes > capacity_) {
    return nullptr;
  }
  void* ptr = static_cast<uint8_t*>(base_) + aligned_off;
  offset_ = aligned_off + nbytes;
  if (offset_ > peak_) peak_ = offset_;
  return ptr;
}

TensorView DeviceArena::alloc_tensor(std::initializer_list<int64_t> dims,
                                     DType dt,
                                     size_t alignment) {
  int64_t numel = 1;
  for (int64_t d : dims) numel *= d;
  const size_t bytes = dtype_nbytes(dt, numel);
  void* ptr = alloc(bytes, alignment);
  if (!ptr) return TensorView{};
  return TensorView::make_contiguous(ptr, dims, dt, MemorySpace::Device,
                                     static_cast<int8_t>(device_id_));
}

void DeviceArena::restore(Checkpoint cp) {
  if (cp.offset <= offset_) {
    offset_ = cp.offset;
  }
}

// ---------------------------------------------------------------------------
// PinnedHostPool
// ---------------------------------------------------------------------------

PinnedHostPool::~PinnedHostPool() { release_all(); }

Status PinnedHostPool::allocate(size_t nbytes,
                                bool write_combined,
                                const std::string& tag,
                                Allocation& out) {
  if (nbytes == 0) {
    return Status::error("PinnedHostPool allocate requires nbytes > 0");
  }
  void* host_ptr = nullptr;
  void* dev_ptr = nullptr;

#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
  unsigned int flags = cudaHostAllocPortable;
  if (write_combined) {
    flags = cudaHostAllocWriteCombined | cudaHostAllocMapped | cudaHostAllocPortable;
  }
  cudaError_t err = cudaHostAlloc(&host_ptr, nbytes, flags);
  if (err != cudaSuccess) {
    return Status::error(std::string("cudaHostAlloc failed for '") + tag + "': " +
                         cudaGetErrorString(err));
  }
  if (write_combined) {
    err = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
    if (err != cudaSuccess) {
      cudaFreeHost(host_ptr);
      return Status::error(std::string("cudaHostGetDevicePointer failed for '") + tag + "': " +
                           cudaGetErrorString(err));
    }
  }
#else
  if (posix_memalign(&host_ptr, 4096, nbytes) != 0) {
    return Status::error("PinnedHostPool host-fallback posix_memalign failed for: " + tag);
  }
  if (write_combined) dev_ptr = host_ptr;
#endif

  Allocation rec;
  rec.host_ptr = host_ptr;
  rec.device_ptr = dev_ptr;
  rec.nbytes = nbytes;
  rec.write_combined = write_combined;
  rec.tag = tag;

  allocations_.push_back(rec);
  total_bytes_ += nbytes;
  out = rec;
  return Status::ok();
}

Status PinnedHostPool::free(void* host_ptr) {
  if (!host_ptr) return Status::ok();
  auto it = std::find_if(allocations_.begin(), allocations_.end(),
                         [host_ptr](const Allocation& a) { return a.host_ptr == host_ptr; });
  if (it == allocations_.end()) {
    return Status::error("PinnedHostPool::free pointer not found");
  }
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
  cudaFreeHost(it->host_ptr);
#else
  std::free(it->host_ptr);
#endif
  total_bytes_ -= it->nbytes;
  allocations_.erase(it);
  return Status::ok();
}

void PinnedHostPool::release_all() {
  for (const auto& a : allocations_) {
#if defined(AIT_ENABLE_CUDA) && AIT_ENABLE_CUDA
    cudaFreeHost(a.host_ptr);
#else
    std::free(a.host_ptr);
#endif
  }
  allocations_.clear();
  total_bytes_ = 0;
}

}  // namespace ait
