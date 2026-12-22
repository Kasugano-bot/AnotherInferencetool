#include "ait/comm.h"

namespace ait::comm {

// Scaffold stub for @kernels to replace with UVA Mapped Pinned-WC / P2P sm_86 Spin-Wait AllReduce.
struct DualGpuComm::Impl {};

DualGpuComm::~DualGpuComm() { shutdown(); }

Status DualGpuComm::init(int gpu0, int gpu1, CommTransport requested, size_t) {
  topology_.gpu0 = gpu0;
  topology_.gpu1 = gpu1;
  topology_.p2p_0_to_1 = false;
  topology_.p2p_1_to_0 = false;
  topology_.active_transport =
      (requested == CommTransport::PeerP2P) ? CommTransport::PeerP2P : CommTransport::PinnedHostWC;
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
  return Status::error("DualGpuComm::all_reduce_sum_bf16 not yet implemented (owned by @kernels)");
}

Status DualGpuComm::all_reduce_rmsnorm_bf16(int, const void*, void*, void*, const void*, float,
                                            int32_t, int32_t, void*) {
  return Status::error("DualGpuComm::all_reduce_rmsnorm_bf16 not yet implemented (owned by @kernels)");
}

Status DualGpuComm::all_reduce_hc_inject_bf16(int, const void*, const void*, void*, int32_t,
                                              int32_t, int32_t, void*) {
  return Status::error("DualGpuComm::all_reduce_hc_inject_bf16 not yet implemented (owned by @kernels)");
}

Status DualGpuComm::all_gather_bf16(int, const void*, void*, size_t, void*) {
  return Status::error("DualGpuComm::all_gather_bf16 not yet implemented (owned by @kernels)");
}

Status DualGpuComm::barrier(int, void*) {
  return Status::error("DualGpuComm::barrier not yet implemented (owned by @kernels)");
}

}  // namespace ait::comm
