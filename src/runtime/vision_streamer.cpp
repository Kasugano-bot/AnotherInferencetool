#include "ait/runtime.h"

namespace ait::runtime {

// Scaffold stub for @runtime-host (Lossless BF16 Streaming Vision Tower executor).
struct VisionStreamer::Impl {};

VisionStreamer::VisionStreamer() = default;
VisionStreamer::~VisionStreamer() { shutdown(); }

Status VisionStreamer::init(const ModelConfig&, const PackLoader&, PinnedHostPool&) {
  impl_ = std::make_unique<Impl>();
  return Status::ok();
}

void VisionStreamer::shutdown() { impl_.reset(); }

Status VisionStreamer::encode(const host::PreparedVisionBatch&, DeviceArena* [2], CudaStream* [2],
                              comm::DualGpuComm&, TensorView&, TensorView&, double&, double&) {
  return Status::error("VisionStreamer::encode not yet implemented (owned by @runtime-host)");
}

uint64_t VisionStreamer::pinned_ram_bytes() const { return 0; }

}  // namespace ait::runtime
