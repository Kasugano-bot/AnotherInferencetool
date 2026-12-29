#include "ait/kernels.h"

// Host-only build stub (AIT_ENABLE_CUDA=OFF) so ait-server links cleanly on non-CUDA hosts.
namespace ait::kernels {

namespace ops {
Status rmsnorm_bf16(const TensorView&, const TensorView&, TensorView&, float, bool, int32_t, void*) {
  return Status::error("CUDA disabled");
}
Status fused_add_rmsnorm_bf16(const TensorView&, TensorView&, const TensorView&, TensorView&, float, bool, void*) {
  return Status::error("CUDA disabled");
}
Status rmsnorm_gated_sigmoid_bf16(const TensorView&, const TensorView&, const TensorView&, TensorView&, float, void*) {
  return Status::error("CUDA disabled");
}
Status silu_mul_fused_bf16(const TensorView&, TensorView&, void*) {
  return Status::error("CUDA disabled");
}
Status qsa_norm_mrope_bf16(TensorView&, TensorView&, TensorView&, const TensorView&,
                           const TensorView&, const TensorView&, const QsaPositions&,
                           const ModelConfig&, void*) {
  return Status::error("CUDA disabled");
}
Status apply_mrope_bf16(TensorView&, TensorView&, const TensorView&, double, float, bool,
                        const std::array<int32_t, 3>&, void*) {
  return Status::error("CUDA disabled");
}
Status apply_mrope_batched_bf16(TensorView&, TensorView&, const int32_t*, const int32_t*,
                                const int32_t*, const int32_t*, int32_t, double, float, bool,
                                const std::array<int32_t, 3>&, void*) {
  return Status::error("CUDA disabled");
}
Status expand_hc4_embeddings_bf16(const void*, void*, int32_t, void*) {
  return Status::error("CUDA disabled");
}
Status hc_pre_mix_bf16(const TensorView&, const HyperConnectionDesc&, TensorView&, TensorView&,
                       float, void*, size_t, void*, bool) {
  return Status::error("CUDA disabled");
}
Status hc_post_inject_bf16(const TensorView&, const TensorView&, TensorView&, void*) {
  return Status::error("CUDA disabled");
}
Status hc_final_mix_bf16(const TensorView&, const HyperConnectionDesc&, TensorView&, float,
                         void*, size_t, void*, bool) {
  return Status::error("CUDA disabled");
}
Status ple_conv_gate_bf16(const TensorView&, const TensorView&, const QuantLinearDesc&,
                          const QuantLinearDesc&, const TensorView&, const TensorView&,
                          const TensorView&, const TensorView&, TensorView&, TensorView&,
                          float, void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
Status ple_conv_gate_batched_bf16(const TensorView&, const TensorView&, const QuantLinearDesc&,
                                  const QuantLinearDesc&, const TensorView&, const TensorView&,
                                  const TensorView&, const TensorView&, TensorView&,
                                  const int32_t*, int32_t, TensorView&, float, void*, size_t,
                                  void*) {
  return Status::error("CUDA disabled");
}
Status mtp_input_fuse_bf16(const TensorView&, const TensorView&, const TensorView&,
                           const TensorView&, const QuantLinearDesc&, const QuantLinearDesc&,
                           TensorView&, float, void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
Status qsa_split_q_gate_bf16(const TensorView&, TensorView&, TensorView&, void*) {
  return Status::error("CUDA disabled");
}
Status moe_router_topk_bf16(const TensorView&, const TensorView&, TensorView&, TensorView&,
                            int32_t, bool, void*, void*, size_t, const TensorView&) {
  return Status::error("CUDA disabled");
}
Status quant_linear_bf16(const TensorView&, const QuantLinearDesc&, TensorView&, bool,
                         void*, size_t, void*, bool) {
  return Status::error("CUDA disabled");
}
Status quant_bf16_to_int8_groupwise(const TensorView&, TensorView&, TensorView&, int32_t, bool,
                                    void*) {
  return Status::error("CUDA disabled");
}
Status silu_mul_quant_int8_groupwise(const TensorView&, TensorView&, TensorView&, int32_t, bool,
                                     void*) {
  return Status::error("CUDA disabled");
}
Status quant_linear_int8_bf16(const TensorView&, const TensorView&, int32_t, bool,
                              const QuantLinearDesc&, TensorView&, void*) {
  return Status::error("CUDA disabled");
}
Status hc_pre_mix_prefill_int8_bf16(const TensorView&, const HyperConnectionDesc&, TensorView&,
                                    TensorView&, float, void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
Status hc_pre_mix_from_hnorm_prefill(const void*, const float*, int32_t, const HyperConnectionDesc&,
                                     TensorView&, int32_t, void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
Status try_deltanet_projections_m1(
    const TensorView&, const QuantLinearDesc&, const QuantLinearDesc&, const QuantLinearDesc&,
    const QuantLinearDesc&, TensorView&, TensorView&, TensorView&, TensorView&, bool& launched, void*,
    void*, size_t) {
  launched = false;
  return Status::ok();
}
Status try_qsa_projections_m1(
    const TensorView&, const QuantLinearDesc&, const QuantLinearDesc&, const QuantLinearDesc&,
    const QuantLinearDesc&, TensorView&, TensorView&, TensorView&, TensorView&, TensorView&,
    TensorView&, bool& launched, void*, void*, size_t) {
  launched = false;
  return Status::ok();
}
Status dequant_fp8_e4m3_to_bf16(const TensorView&, const TensorView&, TensorView&, int32_t, void*) {
  return Status::error("CUDA disabled");
}
Status quant_bf16_to_fp8_e4m3(const TensorView&, TensorView&, TensorView&, int32_t, void*) {
  return Status::error("CUDA disabled");
}
Status quant_bf16_to_fp4_qat(const TensorView&, TensorView&, TensorView&, int32_t, void*) {
  return Status::error("CUDA disabled");
}
bool resolve_uva_device_ptr(int, const void*, const void** out_dev_ptr) {
  if (out_dev_ptr) *out_dev_ptr = nullptr;
  return false;
}
Status gather_embed_from_uva_bf16(const int32_t*, const void*, int32_t, int32_t,
                                  TensorView&, void*) {
  return Status::error("CUDA disabled");
}
Status apply_sampling_penalties(TensorView&, const int32_t*, const int32_t*, int32_t,
                                float, float, float, void*, const int32_t*, int32_t) {
  return Status::error("CUDA disabled");
}
Status apply_sampling_penalties_device_ctrl(TensorView&, const int32_t*, const int32_t*,
                                            const DevicePenaltyCtrl*, int32_t, void*,
                                            const int32_t*, int32_t, const int32_t*, int32_t) {
  return Status::error("CUDA disabled");
}
Status scatter_h39_bf16(const TensorView&, const int32_t*, TensorView&, void*) {
  return Status::error("CUDA disabled");
}
Status greedy_shard_bf16(const TensorView&, const TensorView&, GreedyShard*, void*,
                         const int32_t*) {
  return Status::error("CUDA disabled");
}
Status sample_tokens(const TensorView&, const SamplingParams&, TensorView&, void*,
                     const int32_t*) {
  return Status::error("CUDA disabled");
}
Status sample_token_device_ctrl(const TensorView&, const DeviceSamplingCtrl*, int32_t*,
                                int32_t*, float*, int32_t*, void*, const int32_t*) {
  return Status::error("CUDA disabled");
}
Status mtp_verify_tokens(const TensorView&, const TensorView&, const SamplingParams&,
                         TensorView&, TensorView&, void*, const int32_t*) {
  return Status::error("CUDA disabled");
}
Status mtp_verify_tokens_rejection(const TensorView&, const TensorView&, const int32_t*,
                                   const float*, const int32_t*, const SamplingParams&,
                                   TensorView&, TensorView&, void*, const int32_t*) {
  return Status::error("CUDA disabled");
}
}  // namespace ops

namespace moe {
Status marlin_gemm_w4a16(const TensorView&, const QuantLinearDesc&, TensorView&, bool,
                         void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
Status marlin_moe_decode_fused(const TensorView&, const MarlinMoeLayerWeights&, const TensorView&,
                               const TensorView&, TensorView&, void*, size_t, void*, bool) {
  return Status::error("CUDA disabled");
}
Status marlin_moe_prefill_grouped(const TensorView&, const MarlinMoeLayerWeights&, const TensorView&,
                                  const TensorView&, TensorView&, bool, void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
Status marlin_moe_prefill_grouped_w4a8(const TensorView&, const MarlinMoeLayerWeights&,
                                       const TensorView&, const TensorView&, TensorView&, void*,
                                       size_t, void*) {
  return Status::error("CUDA disabled");
}
size_t marlin_moe_workspace_bytes(int32_t max_tokens, int32_t hidden_size,
                                  int32_t moe_intermediate_size, int32_t num_local_experts,
                                  int32_t top_k) {
  return static_cast<size_t>(max_tokens) * static_cast<size_t>(top_k) *
             static_cast<size_t>(hidden_size + 2 * moe_intermediate_size) * 2 +
         static_cast<size_t>(num_local_experts + 1) * 16;
}
}  // namespace moe

namespace deltanet {
Status deltanet_decode_step(const TensorView&, const TensorView&, const TensorView&,
                            const TensorView&, const TensorView&, const TensorView&,
                            const TensorView&, const TensorView&, DeltaNetLayerState&,
                            TensorView&, const DeltaNetParams&, void*) {
  return Status::error("CUDA disabled");
}
Status deltanet_decode_batched(const TensorView&, const TensorView&, const TensorView&,
                               const TensorView&, const TensorView&, const TensorView&,
                               const TensorView&, const TensorView&, TensorView&, TensorView&,
                               const int32_t*, int32_t, TensorView&, const DeltaNetParams&, void*) {
  return Status::error("CUDA disabled");
}
Status deltanet_prefill_chunkwise(const TensorView&, const TensorView&, const TensorView&,
                                  const TensorView&, const TensorView&, const TensorView&,
                                  const TensorView&, const TensorView&, DeltaNetLayerState&,
                                  TensorView&, const DeltaNetParams&, void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
}  // namespace deltanet

namespace qsa {
Status qsa_indexer_compress_k_bf16(const TensorView&, const TensorView&, const TensorView&,
                                   double, const std::array<int32_t, 3>&, float,
                                   QsaLayerCacheView&, int32_t, void*) {
  return Status::error("CUDA disabled");
}
Status qsa_kv_append(const TensorView&, const TensorView&, const TensorView&,
                     QsaLayerCacheView&, int32_t, void*) {
  return Status::error("CUDA disabled");
}
Status qsa_indexer_topk(const TensorView&, const QsaLayerCacheView&, TensorView&,
                        TensorView&, TensorView&, void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
Status qsa_sparse_decode_attn(const TensorView&, const TensorView&, const QsaLayerCacheView&,
                              const TensorView&, TensorView&, float, void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
Status qsa_prefill_attn(const TensorView&, const TensorView&, const TensorView&,
                        const TensorView&, const QsaLayerCacheView&, const TensorView&,
                        int32_t, TensorView&, float, void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
Status qsa_indexer_compress_k_batched_bf16(const TensorView&, const TensorView&, const TensorView&,
                                           double, const std::array<int32_t, 3>&, float,
                                           QsaLayerCacheView&, const QsaBatchedSlotViews&, void*) {
  return Status::error("CUDA disabled");
}
Status qsa_kv_append_batched(const TensorView&, const TensorView&, QsaLayerCacheView&,
                             const QsaBatchedSlotViews&, void*) {
  return Status::error("CUDA disabled");
}
Status qsa_indexer_topk_batched(const TensorView&, const QsaLayerCacheView&,
                                const QsaBatchedSlotViews&, TensorView&, TensorView&,
                                TensorView&, void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
Status qsa_sparse_decode_attn_batched(const TensorView&, const TensorView&,
                                      const QsaLayerCacheView&, const QsaBatchedSlotViews&,
                                      const TensorView&, TensorView&, float, void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
}  // namespace qsa

namespace vit {
Status vit_patch_embed_bf16(const TensorView&, const TensorView&, const TensorView&,
                            TensorView&, void*) {
  return Status::error("CUDA disabled");
}
Status vit_add_pos_embed_bf16(TensorView&, const TensorView&, const TensorView&, int32_t, void*) {
  return Status::error("CUDA disabled");
}
Status vit_layernorm_bf16(const TensorView&, const TensorView&, const TensorView&, TensorView&,
                          float, void*) {
  return Status::error("CUDA disabled");
}
Status vit_gelu_tanh_bf16(const TensorView&, TensorView&, void*) {
  return Status::error("CUDA disabled");
}
Status vit_rotary_2d_bf16(TensorView&, TensorView&, const TensorView&, const TensorView&, void*) {
  return Status::error("CUDA disabled");
}
Status vit_varlen_flash_attn_bf16(const TensorView&, const TensorView&, const TensorView&,
                                  const TensorView&, int32_t, TensorView&, float, bool,
                                  void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
Status vit_linear_bf16(const TensorView&, const TensorView&, const TensorView&, TensorView&,
                       bool, void*) {
  return Status::error("CUDA disabled");
}
Status vit_spatial_merger_bf16(const TensorView&, const TensorView&, const TensorView&,
                               const TensorView&, const TensorView&, const TensorView&,
                               const TensorView&, int32_t, TensorView&, void*, size_t, void*) {
  return Status::error("CUDA disabled");
}
}  // namespace vit

}  // namespace ait::kernels
