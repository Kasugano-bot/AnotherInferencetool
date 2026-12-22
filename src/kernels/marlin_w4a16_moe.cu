#include "ait/kernels.h"

namespace ait::kernels::moe {

// Scaffold stubs for @kernels to replace with sm_86 Marlin W4A16 persistent fused MoE & grouped GEMM.
Status marlin_gemm_w4a16(const TensorView&, const QuantLinearDesc&, TensorView&, bool,
                         void*, size_t, void*) {
  return Status::error("moe::marlin_gemm_w4a16 not yet implemented (owned by @kernels)");
}
Status marlin_moe_decode_fused(const TensorView&, const MarlinMoeLayerWeights&, const TensorView&,
                               const TensorView&, TensorView&, void*, size_t, void*) {
  return Status::error("moe::marlin_moe_decode_fused not yet implemented (owned by @kernels)");
}
Status marlin_moe_prefill_grouped(const TensorView&, const MarlinMoeLayerWeights&, const TensorView&,
                                  const TensorView&, TensorView&, bool, void*, size_t, void*) {
  return Status::error("moe::marlin_moe_prefill_grouped not yet implemented (owned by @kernels)");
}
size_t marlin_moe_workspace_bytes(int32_t max_tokens, int32_t hidden_size,
                                  int32_t moe_intermediate_size, int32_t num_local_experts,
                                  int32_t top_k) {
  const size_t per_tok = static_cast<size_t>(top_k) *
                         static_cast<size_t>(hidden_size + 2 * moe_intermediate_size) * 2;
  return static_cast<size_t>(max_tokens) * per_tok +
         static_cast<size_t>(num_local_experts + 1) * sizeof(int32_t) * 4;
}

}  // namespace ait::kernels::moe
