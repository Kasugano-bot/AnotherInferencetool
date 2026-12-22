#include "ait/host.h"

namespace ait::host {

// Scaffold stub for @runtime-host (JPEG/PNG + FFmpeg 2fps video VisionPreprocessor).
struct VisionPreprocessor::Impl {};

VisionPreprocessor::VisionPreprocessor() = default;
VisionPreprocessor::~VisionPreprocessor() { shutdown(); }

Status VisionPreprocessor::init(const VisionConfig&, PinnedHostPool&) {
  impl_ = std::make_unique<Impl>();
  return Status::ok();
}

void VisionPreprocessor::shutdown() { impl_.reset(); }

Status VisionPreprocessor::preprocess(const std::vector<MediaInput>&, PreparedVisionBatch&) {
  return Status::error("VisionPreprocessor not yet implemented (owned by @runtime-host)");
}

}  // namespace ait::host
