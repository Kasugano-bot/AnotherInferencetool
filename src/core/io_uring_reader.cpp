#include "ait/host.h"

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <unistd.h>

#if defined(AIT_ENABLE_IO_URING) && AIT_ENABLE_IO_URING && defined(__linux__)
#include <liburing.h>
#define AIT_USE_LIBURING 1
#else
#define AIT_USE_LIBURING 0
#endif

namespace ait::host {

struct IoUringReader::Impl {
#if AIT_USE_LIBURING
  io_uring ring{};
  bool ring_ready = false;
#endif
  uint32_t queue_depth = 256;
  std::mutex mu;
  uint64_t total_reads = 0;
  uint64_t total_bytes = 0;
  double total_us = 0.0;
};

IoUringReader::~IoUringReader() { shutdown(); }

Status IoUringReader::init(uint32_t queue_depth) {
  shutdown();
  impl_ = new Impl();
  impl_->queue_depth = queue_depth > 0 ? queue_depth : 256;
#if AIT_USE_LIBURING
  int ret = io_uring_queue_init(impl_->queue_depth, &impl_->ring, 0);
  if (ret < 0) {
    delete impl_;
    impl_ = nullptr;
    return Status::error(std::string("io_uring_queue_init failed: ") + std::strerror(-ret), ret);
  }
  impl_->ring_ready = true;
#endif
  initialized_ = true;
  return Status::ok();
}

void IoUringReader::shutdown() {
  if (impl_) {
#if AIT_USE_LIBURING
    if (impl_->ring_ready) {
      io_uring_queue_exit(&impl_->ring);
      impl_->ring_ready = false;
    }
#endif
    delete impl_;
    impl_ = nullptr;
  }
  initialized_ = false;
}

Status IoUringReader::open_file(const std::string& path,
                                bool prefer_o_direct,
                                int& out_fd,
                                bool& used_o_direct) {
  out_fd = -1;
  used_o_direct = false;
  int flags = O_RDONLY;
#if defined(O_DIRECT)
  if (prefer_o_direct) {
    int fd = ::open(path.c_str(), flags | O_DIRECT);
    if (fd >= 0) {
      out_fd = fd;
      used_o_direct = true;
      return Status::ok();
    }
  }
#else
  (void)prefer_o_direct;
#endif
  int fd = ::open(path.c_str(), flags);
  if (fd < 0) {
    return Status::error("Failed to open file '" + path + "': " + std::strerror(errno), errno);
  }
  out_fd = fd;
  return Status::ok();
}

void IoUringReader::close_file(int fd) {
  if (fd >= 0) ::close(fd);
}

void* IoUringReader::alloc_aligned(size_t nbytes, size_t alignment) {
  if (nbytes == 0) return nullptr;
  if (alignment < sizeof(void*)) alignment = sizeof(void*);
  size_t padded = (nbytes + alignment - 1) & ~(alignment - 1);
  void* ptr = nullptr;
  if (posix_memalign(&ptr, alignment, padded) != 0) {
    return nullptr;
  }
  return ptr;
}

void IoUringReader::free_aligned(void* ptr) {
  if (ptr) std::free(ptr);
}

Status IoUringReader::submit_and_wait(const AsyncReadRequest* reqs,
                                      size_t count,
                                      std::vector<AsyncReadCompletion>& completions_out) {
  if (!initialized_ || !impl_) {
    return Status::error("IoUringReader not initialized");
  }
  completions_out.clear();
  if (count == 0) return Status::ok();
  completions_out.reserve(count);

  std::lock_guard<std::mutex> lock(impl_->mu);
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t batch_bytes = 0;

#if AIT_USE_LIBURING
  size_t submitted_total = 0;
  while (submitted_total < count) {
    size_t chunk = count - submitted_total;
    if (chunk > impl_->queue_depth) chunk = impl_->queue_depth;

    for (size_t i = 0; i < chunk; ++i) {
      const auto& r = reqs[submitted_total + i];
      io_uring_sqe* sqe = io_uring_get_sqe(&impl_->ring);
      if (!sqe) {
        return Status::error("io_uring_get_sqe returned null unexpectedly");
      }
      io_uring_prep_read(sqe, r.fd, r.dst_buf, r.nbytes, r.file_offset);
      io_uring_sqe_set_data64(sqe, r.user_tag);
    }

    int ret = io_uring_submit(&impl_->ring);
    if (ret < 0) {
      return Status::error(std::string("io_uring_submit failed: ") + std::strerror(-ret), ret);
    }

    for (size_t i = 0; i < chunk; ++i) {
      io_uring_cqe* cqe = nullptr;
      int wret = io_uring_wait_cqe(&impl_->ring, &cqe);
      if (wret < 0) {
        return Status::error(std::string("io_uring_wait_cqe failed: ") + std::strerror(-wret),
                             wret);
      }
      AsyncReadCompletion comp;
      comp.user_tag = io_uring_cqe_get_data64(cqe);
      comp.result_bytes = cqe->res;
      if (cqe->res > 0) batch_bytes += static_cast<uint64_t>(cqe->res);
      completions_out.push_back(comp);
      io_uring_cqe_seen(&impl_->ring, cqe);
    }
    submitted_total += chunk;
  }
#else
  for (size_t i = 0; i < count; ++i) {
    const auto& r = reqs[i];
    ssize_t n = ::pread(r.fd, r.dst_buf, r.nbytes, static_cast<off_t>(r.file_offset));
    AsyncReadCompletion comp;
    comp.user_tag = r.user_tag;
    comp.result_bytes = (n >= 0) ? static_cast<int32_t>(n) : -errno;
    if (n > 0) batch_bytes += static_cast<uint64_t>(n);
    completions_out.push_back(comp);
  }
#endif

  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count();
  impl_->total_reads += count;
  impl_->total_bytes += batch_bytes;
  impl_->total_us += elapsed_us;
  return Status::ok();
}

IoUringStats IoUringReader::stats() const {
  IoUringStats st;
  if (!impl_) return st;
  std::lock_guard<std::mutex> lock(impl_->mu);
  st.total_reads = impl_->total_reads;
  st.total_bytes = impl_->total_bytes;
  st.avg_read_us = (impl_->total_reads > 0)
                       ? (impl_->total_us / static_cast<double>(impl_->total_reads))
                       : 0.0;
#if AIT_USE_LIBURING
  st.using_io_uring = true;
#else
  st.using_io_uring = false;
#endif
#if defined(O_DIRECT)
  st.using_o_direct = true;
#else
  st.using_o_direct = false;
#endif
  return st;
}

}  // namespace ait::host
