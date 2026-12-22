#include "ait/kernels.h"

namespace ait::kernels::deltanet {

// Scaffold stubs for @kernels to replace with Gated DeltaNet fused decode & Chunkwise-64 prefill.
Status deltanet_decode_step(const TensorView&, const TensorView&, const TensorView&,
                            const TensorView&, const TensorView&, const TensorView&,
                            const TensorView&, const TensorView&, DeltaNetLayerState&,
                            TensorView&, const DeltaNetParams&, void*) {
  return Status::error("deltanet::deltanet_decode_step not yet implemented (owned by @kernels)");
}

Status deltanet_prefill_chunkwise(const TensorView&, const TensorView&, const TensorView&,
                                  const TensorView&, const TensorView&, const TensorView&,
                                  const TensorView&, const TensorView&, DeltaNetLayerState&,
                                  TensorView&, const DeltaNetParams&, void*, size_t, void*) {
  return Status::error("deltanet::deltanet_prefill_chunkwise not yet implemented (owned by @kernels)");
}

}  // namespace ait::kernels::deltanet
