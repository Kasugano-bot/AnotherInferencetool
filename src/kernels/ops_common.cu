#include "ait/kernels.h"

namespace ait::kernels::ops {

// Scaffold stubs for @kernels to replace with sm_86 CUDA implementations.
Status rmsnorm_bf16(const TensorView&, const TensorView&, TensorView&, float, bool, int32_t, void*) {
  return Status::error("ops::rmsnorm_bf16 not yet implemented (owned by @kernels)");
}
Status fused_add_rmsnorm_bf16(const TensorView&, TensorView&, const TensorView&, TensorView&, float, bool, void*) {
  return Status::error("ops::fused_add_rmsnorm_bf16 not yet implemented (owned by @kernels)");
}
Status rmsnorm_gated_sigmoid_bf16(const TensorView&, const TensorView&, const TensorView&, TensorView&, float, void*) {
  return Status::error("ops::rmsnorm_gated_sigmoid_bf16 not yet implemented (owned by @kernels)");
}
Status silu_mul_fused_bf16(const TensorView&, TensorView&, void*) {
  return Status::error("ops::silu_mul_fused_bf16 not yet implemented (owned by @kernels)");
}
Status apply_mrope_bf16(TensorView&, TensorView&, const TensorView&, double, float, bool,
                        const std::array<int32_t, 3>&, void*) {
  return Status::error("ops::apply_mrope_bf16 not yet implemented (owned by @kernels)");
}
Status hc_pre_mix_bf16(const TensorView&, const HyperConnectionDesc&, TensorView&, TensorView&,
                       float, void*, size_t, void*) {
  return Status::error("ops::hc_pre_mix_bf16 not yet implemented (owned by @kernels)");
}
Status hc_post_inject_bf16(const TensorView&, const TensorView&, TensorView&, void*) {
  return Status::error("ops::hc_post_inject_bf16 not yet implemented (owned by @kernels)");
}
Status hc_final_mix_bf16(const TensorView&, const HyperConnectionDesc&, TensorView&, float,
                         void*, size_t, void*) {
  return Status::error("ops::hc_final_mix_bf16 not yet implemented (owned by @kernels)");
}
Status ple_conv_gate_bf16(const TensorView&, const TensorView&, const QuantLinearDesc&,
                          const QuantLinearDesc&, const TensorView&, const TensorView&,
                          const TensorView&, const TensorView&, TensorView&, TensorView&,
                          float, void*, size_t, void*) {
  return Status::error("ops::ple_conv_gate_bf16 not yet implemented (owned by @kernels)");
}
Status mtp_input_fuse_bf16(const TensorView&, const TensorView&, const TensorView&,
                           const TensorView&, const QuantLinearDesc&, const QuantLinearDesc&,
                           TensorView&, float, void*, size_t, void*) {
  return Status::error("ops::mtp_input_fuse_bf16 not yet implemented (owned by @kernels)");
}
Status qsa_split_q_gate_bf16(const TensorView&, TensorView&, TensorView&, void*) {
  return Status::error("ops::qsa_split_q_gate_bf16 not yet implemented (owned by @kernels)");
}
Status moe_router_topk_bf16(const TensorView&, const TensorView&, TensorView&, TensorView&,
                            int32_t, bool, void*) {
  return Status::error("ops::moe_router_topk_bf16 not yet implemented (owned by @kernels)");
}
Status quant_linear_bf16(const TensorView&, const QuantLinearDesc&, TensorView&, bool,
                         void*, size_t, void*) {
  return Status::error("ops::quant_linear_bf16 not yet implemented (owned by @kernels)");
}
Status dequant_fp8_e4m3_to_bf16(const TensorView&, const TensorView&, TensorView&, int32_t, void*) {
  return Status::error("ops::dequant_fp8_e4m3_to_bf16 not yet implemented (owned by @kernels)");
}
Status quant_bf16_to_fp8_e4m3(const TensorView&, TensorView&, TensorView&, int32_t, void*) {
  return Status::error("ops::quant_bf16_to_fp8_e4m3 not yet implemented (owned by @kernels)");
}
Status quant_bf16_to_fp4_qat(const TensorView&, TensorView&, TensorView&, int32_t, void*) {
  return Status::error("ops::quant_bf16_to_fp4_qat not yet implemented (owned by @kernels)");
}
Status sample_tokens(const TensorView&, const SamplingParams&, TensorView&, void*) {
  return Status::error("ops::sample_tokens not yet implemented (owned by @kernels)");
}
Status mtp_verify_tokens(const TensorView&, const TensorView&, const SamplingParams&,
                         TensorView&, TensorView&, void*) {
  return Status::error("ops::mtp_verify_tokens not yet implemented (owned by @kernels)");
}

}  // namespace ait::kernels::ops
