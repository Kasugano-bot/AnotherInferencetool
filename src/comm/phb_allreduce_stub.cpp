#include "ait/comm.h"

namespace ait::comm {

struct DualGpuComm::Impl {};

DualGpuComm::~DualGpuComm() { shutdown(); }

Status DualGpuComm::init(int gpu0, int gpu1, CommTransport, size_t) {
  topology_.gpu0 = gpu0;
  topology_.gpu1 = gpu1;
  topology_.active_transport = CommTransport::PinnedHostWC;
  initialized_ = true;
  return Status::ok();
}

void DualGpuComm::shutdown() {
  delete impl_;
  impl_ = nullptr;
  initialized_ = false;
}

CommStats DualGpuComm::stats() const { return CommStats{}; }

Status DualGpuComm::all_reduce_sum_bf16(int, void*, size_t, void*) {
  return Status::error("Host stub: CUDA disabled");
}

Status DualGpuComm::all_reduce_rmsnorm_bf16(int, const void*, void*, void*, const void*, float,
                                            int32_t, int32_t, void*) {
  return Status::error("Host stub: CUDA disabled");
}

Status DualGpuComm::all_reduce_hc_inject_bf16(int, const void*, const void*, void*, int32_t,
                                              int32_t, int32_t, void*) {
  return Status::error("Host stub: CUDA disabled");
}

Status DualGpuComm::all_reduce_hc_inject_pre_mix_bf16(int, const void*, const void*, void*,
                                                      const HyperConnectionDesc&, float,
                                                      TensorView, TensorView, int32_t,
                                                      void*, size_t, void*, bool) {
  return Status::error("Host stub: CUDA disabled");
}

Status DualGpuComm::all_gather_bf16(int, const void*, void*, size_t, void*, bool) {
  return Status::error("Host stub: CUDA disabled");
}

Status DualGpuComm::barrier(int, void*) {
  return Status::error("Host stub: CUDA disabled");
}

void DualGpuComm::signal_abort() {}

bool DualGpuComm::is_aborted_or_timed_out() const { return false; }

Status DualGpuComm::reset_state() { return Status::ok(); }

}  // namespace ait::comm
