#pragma once

#include <cstddef>
#include <cstdint>

#include "ait/config.h"
#include "ait/tensor.h"

namespace ait::kernels {

// For continuous batching, match_solo requests the same reduction order as
// an independent one-token decode. A single graph can carry all 16 slots,
// while register-heavy projections use smaller tiles on the 3060.
inline constexpr int kMaxSoloOrderRows = 16;
inline constexpr int kDecodeTileRows = 8;
static_assert(kMaxSoloOrderRows == 2 * kDecodeTileRows);
static_assert(RuntimeConfig::kMaxSupportedBatchSize <= kMaxSoloOrderRows);

// ===========================================================================
// 1. Common Elementwise, Norm, RoPE, Quantized Dense & Sampling Ops
//    Implemented in: src/kernels/ops_common.cu
// ===========================================================================
namespace ops {

// y = rmsnorm(x, weight, eps).
// CRITICAL Qwen4-35B-A3B rule:
//   - gemma_plus_one = true  -> (1.0f + weight) * rms_norm_fp32(x)
//     (used by hc_norm, q_norm, k_norm, indexer.{q,k}_layernorm, ple.norm_*, mtp.pre_fc_norm_*)
//   - group_size > 0         -> normalize each group of group_size elements independently
//     (e.g. group_size=2048 on 8192-dim hc_norm & ple.norm_*; group_size=0 means full last dim)
Status rmsnorm_bf16(const TensorView& x,
                    const TensorView& weight,
                    TensorView& out,
                    float eps,
                    bool gemma_plus_one,
                    int32_t group_size,
                    void* cuda_stream);

// residual += x; out = rmsnorm(residual, weight, eps, gemma_plus_one)
Status fused_add_rmsnorm_bf16(const TensorView& x,
                              TensorView& residual_inout,
                              const TensorView& weight,
                              TensorView& out,
                              float eps,
                              bool gemma_plus_one,
                              void* cuda_stream);

// Gated RMSNorm for DeltaNet linear_attn.norm[128] ONLY:
// Standard weight (NO +1.0!): y = weight * rms_norm_fp32(x).to(bf16) * sigmoid(z.fp32)
Status rmsnorm_gated_sigmoid_bf16(const TensorView& x,
                                  const TensorView& gate_z,
                                  const TensorView& weight,
                                  TensorView& out,
                                  float eps,
                                  void* cuda_stream);

// out[i] = silu(gate[i]) * up[i]  (for gate_up fused [num_tokens, 2*inter] -> [num_tokens, inter])
Status silu_mul_fused_bf16(const TensorView& gate_up,
                           TensorView& out,
                           void* cuda_stream);

// Position sources for main Q/K and indexer Q. A packed prompt or
// verification batch has layout [slots, 3, steps]. One-token decode
// can instead resolve positions from graph-resident slot tables.
struct QsaPositions {
  const int32_t* packed = nullptr;
  int32_t steps = 1;
  const int32_t* slot_ids = nullptr;
  const int32_t* starts = nullptr;
  const int32_t* deltas = nullptr;
};

Status qsa_norm_mrope_bf16(TensorView& q, TensorView& k, TensorView& index_q,
                           const TensorView& q_norm, const TensorView& k_norm,
                           const TensorView& index_norm, const QsaPositions& pos,
                           const ModelConfig& config, void* cuda_stream);

// 3D Multimodal RoPE (mRoPE) applied in-place to Q [T, Hq, D] and K [T, Hkv, D].
// Qwen4-35B-A3B verified params: partial_rotary_factor=0.25 (64/256 dims), mrope_interleaved=true,
// mrope_section={11, 11, 10}. pos_ids: int32 [3, T] (temporal, height, width positions).
Status apply_mrope_bf16(TensorView& q_inout,
                        TensorView& k_inout,
                        const TensorView& pos_ids,
                        double rope_theta,
                        float partial_rotary_factor,
                        bool mrope_interleaved,
                        const std::array<int32_t, 3>& mrope_section,
                        void* cuda_stream);

// Batched 3D Multimodal RoPE (mRoPE) for Continuous Batching Decode (B = 1..4, 1 token/slot).
// Applies mRoPE in-place to Q [B, Hq, D] and optional K [B, Hkv, D] (k_inout may be empty for Indexer Q).
// Position resolution per batch item b in [0..batch_size-1] (100% CUDA-Graph capturable):
//   - If d_pos_ids_3d != nullptr: reads explicit 3D int32 positions (t, h, w) from d_pos_ids_3d[dim * B + b]
//     (layout [3, B] int32, matching apply_mrope_bf16).
//   - Otherwise (d_pos_ids_3d == nullptr): resolves slot = (d_slot_ids ? d_slot_ids[b] : b),
//     pos = d_start_pos_per_slot[slot] + (d_mrope_delta_per_slot ? d_mrope_delta_per_slot[slot] : 0),
//     and uses (pos, pos, pos) for (t, h, w) with zero host position staging!
Status apply_mrope_batched_bf16(TensorView& q_inout,
                                TensorView& k_inout,
                                const int32_t* d_pos_ids_3d,
                                const int32_t* d_slot_ids,
                                const int32_t* d_start_pos_per_slot,
                                const int32_t* d_mrope_delta_per_slot,
                                int32_t batch_size,
                                double rope_theta,
                                float partial_rotary_factor,
                                bool mrope_interleaved,
                                const std::array<int32_t, 3>& mrope_section,
                                void* cuda_stream);

// Broadcast one BF16 embedding per token [T, 2048] to [T, 4, 2048] on device.
Status expand_hc4_embeddings_bf16(const void* embeddings, void* streams, int32_t rows,
                                  void* cuda_stream);

// 4-stream Hyper-Connection (HC-4, stream width 4 x 2048 = 8192) GatedResidual equations:
//   H_n = GroupedRMSNorm_1p(H, group=2048)
//   M   = sigmoid(W_up(silu(W_down(H_n) / 4.0)))             -> [T, 4, 2048]
//   x_in = mean_{s=0..3}(M[:, s, :] * H_n[:, s, :])          -> [T, 2048]
//   inj  = 2.0 * sigmoid(W_inject(H_n) / 4.0)                -> [T, 4]
Status hc_pre_mix_bf16(const TensorView& hc_stream_in,   // [T, 8192] BF16
                       const HyperConnectionDesc& hc,
                       TensorView& block_input_out,      // [T, 2048] BF16
                       TensorView& inj_weights_out,      // [T, 4] BF16/FP32
                       float eps,
                       void* workspace,
                       size_t workspace_bytes,
                       void* cuda_stream,
                       bool match_solo = false);

// H_out[t, s, d] = H[t, s, d] + y[t, d] * inj[t, s]
Status hc_post_inject_bf16(const TensorView& block_output_in,  // [T, 2048] BF16 (post-AllReduce)
                           const TensorView& inj_weights_in,   // [T, 4]
                           TensorView& hc_stream_inout,        // [T, 8192] BF16
                           void* cuda_stream);

// Final hyper_connection_mixer collapsing 4 streams [T, 8192] -> [T, 2048] before lm_head.
Status hc_final_mix_bf16(const TensorView& hc_stream_in,
                         const HyperConnectionDesc& final_mixer,
                         TensorView& hidden_out,
                         float eps,
                         void* workspace,
                         size_t workspace_bytes,
                         void* cuda_stream,
                         bool match_solo = false);

// Layer-1 PLE / Engram GPU projection + signed-sqrt gating + dilated causal conv1d (k=4, d=3, state_len=9):
//   K = GroupedRMSNorm_1p(key_proj(E), 2048).view(4, 2048)
//   Q = GroupedRMSNorm_1p(H, 2048).view(4, 2048)
//   V = value_proj(E) [2048]
//   g = sum_d(K * Q) / sqrt(2048); g = sign(g) * sqrt(max(|g|, 1e-6))
//   gv = (sigmoid(g) * V.unsqueeze(-2)).flatten(-2) [8192]
//   H_out = H + gv + silu(causal_conv1d_dil3(GroupedRMSNorm_1p(gv, 2048)))
// key_proj & val_proj use QuantLinearDesc so speed (W4), fidelity (W8), and lossless BF16 (None) all work seamlessly.
Status ple_conv_gate_bf16(const TensorView& engram_emb_bf16,  // [T, 2048] from Tier-1/2 EngramTable
                          const TensorView& hc_stream_in,     // [T, 8192]
                          const QuantLinearDesc& key_proj,    // [8192, 2048]
                          const QuantLinearDesc& val_proj,    // [2048, 2048]
                          const TensorView& conv1d_weight,    // [8192, 1, 4]
                          const TensorView& norm_query,       // [8192]
                          const TensorView& norm_key,         // [8192]
                          const TensorView& norm_conv,        // [8192]
                          TensorView& conv_state_inout,       // [batch, 8192, 9] (dilation=3, k=4)
                          TensorView& hc_stream_out,          // [T, 8192]
                          float eps,
                          void* workspace,
                          size_t workspace_bytes,
                          void* cuda_stream);

// Batched Layer-1 PLE / Engram projection + signed-sqrt gating + dilated causal conv1d (k=4, d=3, state_len=9)
// for Continuous Batching Decode (B active slots, 1 token/slot, 100% CUDA-Graph capturable).
// Shares 100% of key_proj/val_proj weight reads across all B tokens; updates ONLY conv_states_pool[slot]
// where slot = (d_slot_ids ? d_slot_ids[b] : b) for b in [0..batch_size-1] (inactive slots untouched).
//   engram_emb_bf16:  [B, 2048] BF16
//   hc_stream_in:     [B, 8192] BF16
//   conv_states_pool: [max_slots, 8192, 9] BF16
//   d_slot_ids:       device int32 [B] (distinct active slots in [0..max_slots-1]; identity if nullptr)
//   hc_stream_out:    [B, 8192] BF16 (must not alias hc_stream_in)
Status ple_conv_gate_batched_bf16(const TensorView& engram_emb_bf16,
                                  const TensorView& hc_stream_in,
                                  const QuantLinearDesc& key_proj,
                                  const QuantLinearDesc& val_proj,
                                  const TensorView& conv1d_weight,
                                  const TensorView& norm_query,
                                  const TensorView& norm_key,
                                  const TensorView& norm_conv,
                                  TensorView& conv_states_pool,
                                  const int32_t* d_slot_ids,
                                  int32_t batch_size,
                                  TensorView& hc_stream_out,
                                  float eps,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  void* cuda_stream);

// MTP input fusion:
//   e = fc_embedding(GemmaRMSNorm_1p(embed(tok), 2048))
//   h = fc_hidden(GemmaRMSNorm_1p_ungrouped(H_prev_8192, 8192).view(4, 2048))
//   H_mtp_in = (e.unsqueeze(-2) + h).view(8192)
Status mtp_input_fuse_bf16(const TensorView& token_embed_bf16,      // [T, 2048]
                           const TensorView& prev_hc_stream_bf16,   // [T, 8192]
                           const TensorView& pre_fc_norm_embed,     // [2048]
                           const TensorView& pre_fc_norm_hidden,    // [8192] ungrouped GemmaRMSNorm!
                           const QuantLinearDesc& fc_embedding,     // [2048, 2048]
                           const QuantLinearDesc& fc_hidden,        // [2048, 2048]
                           TensorView& out_mtp_hc_stream_bf16,      // [T, 8192]
                           float eps,
                           void* workspace,
                           size_t workspace_bytes,
                           void* cuda_stream);

// Split per-head interleaved QSA q_proj output [T, Hq_local, 512] -> Q[T, Hq_local, 256] + gate[T, Hq_local, 256].
Status qsa_split_q_gate_bf16(const TensorView& q_and_gate_interleaved,
                             TensorView& q_out,
                             TensorView& gate_out,
                             void* cuda_stream);

// MoE Router GEMV/GEMM + Top-K selection + renormalization (replicated on both GPUs for zero-dispatch EP=2).
// router_weight: [num_experts, hidden_size] BF16
// topk_ids: int32 [num_tokens, top_k]
// topk_weights: fp32 [num_tokens, top_k]
// Optional per-stream workspace for T * num_experts FP32 logits. The
// model runner supplies its existing scratch buffer, including in CUDA graphs.
// An optional shared expert weight view lets the single-token router prefetch
// the independent gate/up matrix while it selects the routed experts.
Status moe_router_topk_bf16(const TensorView& hidden,
                            const TensorView& router_weight,
                            TensorView& topk_ids,
                            TensorView& topk_weights,
                            int32_t top_k,
                            bool norm_topk_prob,
                            void* cuda_stream,
                            void* workspace = nullptr,
                            size_t workspace_bytes = 0,
                            const TensorView& shared_gate_up_qweight = {});

// Quantized Dense Linear (Attention, Shared Expert, lm_head, MTP):
// Dispatches automatically based on desc.scheme:
//   - MarlinW4A16_G64 / MarlinW4A16_G128 (--profile speed)
//   - W8A16_G128 / W8A16_PerChannel      (--profile fidelity)
// use_fp16_acc: true during Prefill to unlock sm_86 102 TFLOPS FP16 accumulation.
Status quant_linear_bf16(const TensorView& input,
                         const QuantLinearDesc& weight,
                         TensorView& output,
                         bool use_fp16_acc,
                         void* workspace,
                         size_t workspace_bytes,
                         void* cuda_stream,
                         bool match_solo = false);

// ---------------------------------------------------------------------------
// Ampere sm_86 INT8 Tensor Core Prefill Ops (mma.sync.aligned.m16n8k32.s8)
//   - 102 TOPS/GPU (204 TOPS dual-3060), INT32->FP32 exact zero-I2F (0x4B400000)
//   - Zero extra weight VRAM, zero repack of existing W8A16-g128 / MarlinW4 weights!
//   - Used ONLY for Prefill chunks (M >= 32); Decode (M <= 16) stays 100% untouched.
// ---------------------------------------------------------------------------

// Dynamic per-group-K (group_size in {64, 128}) BF16 -> symmetric INT8 [-127..+127] activation quant.
// Writes group-major FP32 scales [K/group_size, M] for 100% coalesced GEMM scale reads.
// When marlin_k_perm=true, writes each 16-elem K-chunk in Marlin {0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15}
// order so W4A8 m16n8k32.s8 consumes existing Marlin W4 weights with ZERO warp shuffles!
Status quant_bf16_to_int8_groupwise(const TensorView& input_bf16,
                                    TensorView& out_i8,
                                    TensorView& out_scales_f32,
                                    int32_t group_size,
                                    bool marlin_k_perm,
                                    void* cuda_stream);

// Fused silu(gate) * up -> groupwise INT8 quantization for Shared Expert down projection.
// gate_up_bf16: [M, 2*I] BF16 -> out_i8: [M, I] INT8, out_scales_f32: [I/group_size, M] FP32.
Status silu_mul_quant_int8_groupwise(const TensorView& gate_up_bf16,
                                     TensorView& out_i8,
                                     TensorView& out_scales_f32,
                                     int32_t group_size,
                                     bool marlin_k_perm,
                                     void* cuda_stream);

// Pre-quantized INT8 Tensor Core Prefill Linear (supports shared X_i8 reuse across sibling projs!).
// Supports W8A16_G128 / W8A16_PerChannel (marlin_k_perm=false, act_group_size=128) and
// MarlinW4A16_G64 / MarlinW4A16_G128 (marlin_k_perm=true, act_group_size == weight.group_size).
Status quant_linear_int8_bf16(const TensorView& input_i8,
                              const TensorView& input_scales_f32,
                              int32_t act_group_size,
                              bool marlin_k_perm,
                              const QuantLinearDesc& weight,
                              TensorView& output_bf16,
                              void* cuda_stream);

// Standalone INT8 TC Prefill HC-4 Pre-Mix (for Layer 0 / post-PLE Layer 1 without preceding AllReduce).
Status hc_pre_mix_prefill_int8_bf16(const TensorView& hc_stream_in,
                                    const HyperConnectionDesc& hc,
                                    TensorView& block_input_out,
                                    TensorView& inj_weights_out,
                                    float eps,
                                    void* workspace,
                                    size_t workspace_bytes,
                                    void* cuda_stream);

// P3-C HC-4 Prefill Down+Up consumer for pre-normalized h_norm emitted directly by fused AllReduce+HC!
//   hnorm_mode: 0 = FP16 [T, 8192]
//               1 = W8A8-g128 INT8 [T, 8192] + FP32 scales [64, T]
//               2 = W4A8-g64 Marlin-permuted INT8 [T, 8192] + FP32 scales [128, T]
Status hc_pre_mix_from_hnorm_prefill(const void* h_norm_ptr,
                                     const float* h_norm_scales,
                                     int32_t hnorm_mode,
                                     const HyperConnectionDesc& hc,
                                     TensorView& block_input_out,
                                     int32_t T,
                                     void* workspace,
                                     size_t workspace_bytes,
                                     void* cuda_stream);

// Decode input projections (M = 1..kDecodeTileRows) for the two TP shards of Qwen4-35B-A3B.
// A successful return with launched=false leaves outputs untouched. The caller
// then runs the individual projections for a different layout or quantization.
Status try_deltanet_projections_m1(
    const TensorView& x, const QuantLinearDesc& qkv, const QuantLinearDesc& z,
    const QuantLinearDesc& a, const QuantLinearDesc& b, TensorView& out_qkv,
    TensorView& out_z, TensorView& out_a, TensorView& out_b, bool& launched, void* stream,
    void* workspace = nullptr, size_t workspace_bytes = 0);

Status try_qsa_projections_m1(
    const TensorView& x, const QuantLinearDesc& q_gate, const QuantLinearDesc& k,
    const QuantLinearDesc& v, const QuantLinearDesc& index_qk, TensorView& out_q,
    TensorView& out_gate, TensorView& out_k, TensorView& out_v,
    TensorView& out_index_q, TensorView& out_index_k, bool& launched, void* stream,
    void* workspace = nullptr, size_t workspace_bytes = 0);

// On-the-fly FP8/FP4 conversion helpers for Engram, Indexer & KV Cache.
Status dequant_fp8_e4m3_to_bf16(const TensorView& src_fp8,
                                const TensorView& scales_fp16,
                                TensorView& dst_bf16,
                                int32_t group_size,
                                void* cuda_stream);

Status quant_bf16_to_fp8_e4m3(const TensorView& src_bf16,
                              TensorView& dst_fp8,
                              TensorView& dst_scales_fp16,
                              int32_t group_size,
                              void* cuda_stream);

Status quant_bf16_to_fp4_qat(const TensorView& src_bf16,
                             TensorView& dst_fp4_packed,
                             TensorView& dst_scales_fp16,
                             int32_t group_size,
                             void* cuda_stream);

// Maximum sparse distribution support stored for lossless Leviathan MTP rejection sampling.
static constexpr int32_t kMaxSamplingDistK = 128;

// Greedy argmax or Top-K/Top-P sampling from BF16/FP32 logits [batch, vocab].
struct SamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int32_t top_k = 0;
  uint64_t seed = 42;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  float repetition_penalty = 1.0f;
};

// Device-resident sampling control block (CUDA-Graph capturable for dynamic temp/top_p/top_k/seed).
struct DeviceSamplingCtrl {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int32_t top_k = 0;
  int32_t _pad = 0;
  uint64_t seed = 42;
};

// Device-resident penalty control block. The last num_prompt_only entries have
// repetition history but no generated occurrences before this draft round.
struct DevicePenaltyCtrl {
  int32_t num_unique = 0;
  float repetition_penalty = 1.0f;
  float frequency_penalty = 0.0f;
  float presence_penalty = 0.0f;
  int32_t num_prompt_only = 0;
};

// Resolve UVA-mapped device pointer for a pinned host buffer on `device_id`.
// Returns true and writes *out_dev_ptr if GPU kernels on `device_id` can read host_ptr directly.
bool resolve_uva_device_ptr(int device_id, const void* host_ptr, const void** out_dev_ptr);

// Gather one BF16 embedding row [1, hidden_size] on-GPU from UVA-mapped host embed table indexed by
// device-resident `*d_token_id` (eliminates intermediate host syncs in chained MTP draft loops!).
Status gather_embed_from_uva_bf16(const int32_t* d_token_id,
                                  const void* uva_embed_table_bf16,
                                  int32_t vocab_size,
                                  int32_t hidden_size,
                                  TensorView& out_embed_bf16,
                                  void* cuda_stream);

// Apply repetition / frequency / presence penalties in-place to logits [batch, vocab].
// Optional d_tok_to_idx[tok_map_size] maps original token IDs -> logit column index (or -1 if absent).
Status apply_sampling_penalties(TensorView& logits,
                                const int32_t* d_seen_ids,
                                const int32_t* d_seen_counts,
                                int32_t num_unique,
                                float repetition_penalty,
                                float frequency_penalty,
                                float presence_penalty,
                                void* cuda_stream,
                                const int32_t* d_tok_to_idx = nullptr,
                                int32_t tok_map_size = 0);

// CUDA Graph replay reads history and coefficients from device memory. For MTP,
// d_prior_drafts contains the already sampled draft prefix, excluding the seed.
// Optional d_tok_to_idx[tok_map_size] maps original token IDs -> logit column index (or -1 if absent).
Status apply_sampling_penalties_device_ctrl(TensorView& logits,
                                            const int32_t* d_seen_ids,
                                            const int32_t* d_seen_counts,
                                            const DevicePenaltyCtrl* d_ctrl,
                                            int32_t max_unique,
                                            void* cuda_stream,
                                            const int32_t* d_prior_drafts = nullptr,
                                            int32_t num_prior_drafts = 0,
                                            const int32_t* d_tok_to_idx = nullptr,
                                            int32_t tok_map_size = 0);

// Scatter active pre-mixer rows directly into the per-slot MTP state.
// slot_ids is the device-side batch map, length rows.shape[0], with unique IDs.
Status scatter_h39_bf16(const TensorView& rows, const int32_t* slot_ids,
                         TensorView& pool, void* cuda_stream);

// For unpenalized greedy decode the two vocab shards need only exchange
// their maxima. Each CTA reports its score and a shard-relative (or mapped global) id.
struct GreedyShard {
  static constexpr int kBlocks = 64;
  float scores[kBlocks];
  int32_t ids[kBlocks];
};

Status greedy_shard_bf16(const TensorView& local_logits, const TensorView& scratch,
                         GreedyShard* pinned_result, void* cuda_stream,
                         const int32_t* d_idx_to_tok = nullptr);

// Each rank writes one result per row to its own contiguous host range.
// When ids_are_global is true (FR-Spec permuted lm_head), shard.ids already contain
// original global token IDs in [0 .. 2*local_vocab - 1].
inline int32_t merge_greedy_shards(const GreedyShard* shards, int32_t local_vocab,
                                    int32_t rank_stride = 1, bool ids_are_global = false) {
  int32_t best = -1;
  float score = 0;
  const int32_t id_cap = ids_are_global ? (2 * local_vocab) : local_vocab;
  for (int rank = 0; rank < 2; ++rank) {
    const auto& shard = shards[rank * rank_stride];
    for (int i = 0; i < GreedyShard::kBlocks; ++i) {
      const int32_t id = shard.ids[i];
      if (id < 0 || id >= id_cap) continue;
      const int32_t token = ids_are_global ? id : (rank * local_vocab + id);
      const float value = shard.scores[i];
      // Mirror the CUDA comparator, including first-index wins for ties.
      if (best < 0 || value > score || (value == score && token < best)) {
        best = token;
        score = value;
      }
    }
  }
  return best < 0 ? 0 : best;
}

// 28-SM 2-stage parallel Top-K / Top-P / Argmax sampling from BF16/FP16/FP32 logits [batch, vocab].
// Optional d_idx_to_tok[vocab] maps logit column indices -> original token IDs (preserving tie-breaking).
Status sample_tokens(const TensorView& logits,
                     const SamplingParams& params,
                     TensorView& out_token_ids,  // int32 [batch]
                     void* cuda_stream,
                     const int32_t* d_idx_to_tok = nullptr);

// Device-controlled 28-SM 2-stage sampling for 1 row (100% CUDA-Graph capturable).
// When out_dist_ids/probs/len are non-null and stochastic (temp > 1e-6 && top_k != 1), also stores
// the exact normalized Top-K/Top-P filtered distribution (up to kMaxSamplingDistK entries).
Status sample_token_device_ctrl(const TensorView& logits_1row,
                                const DeviceSamplingCtrl* d_ctrl,
                                int32_t* d_out_token_id,
                                int32_t* d_out_dist_ids,
                                float* d_out_dist_probs,
                                int32_t* d_out_dist_len,
                                void* cuda_stream,
                                const int32_t* d_idx_to_tok = nullptr);

// Verify K speculative draft tokens against target logits in a single GPU step.
Status mtp_verify_tokens(const TensorView& target_logits,   // [K+1, vocab]
                         const TensorView& draft_tokens,    // int32 [K]
                         const SamplingParams& params,
                         TensorView& accepted_tokens,       // int32 [K+1]
                         TensorView& num_accepted_out,      // int32 [1]
                         void* cuda_stream,
                         const int32_t* d_idx_to_tok = nullptr);

// Lossless Leviathan et al. speculative rejection sampling verification:
//   - Greedy (temperature <= 1e-6 || top_k == 1): exact zero-overhead argmax equality path.
//   - Stochastic: accepts draft[i] with exact prob min(1, q_target(draft[i]) / p_draft(draft[i])),
//     resamples from exact normalized residual max(0, q_target - p_draft) on first rejection,
//     or samples bonus (K+1)-th token from q_target[K] if all K drafts accepted.
Status mtp_verify_tokens_rejection(const TensorView& target_logits,      // [K+1, vocab]
                                   const TensorView& draft_tokens,       // int32 [K]
                                   const int32_t* d_draft_dist_ids,      // [K * kMaxSamplingDistK]
                                   const float* d_draft_dist_probs,      // [K * kMaxSamplingDistK]
                                   const int32_t* d_draft_dist_lens,     // [K]
                                   const SamplingParams& params,
                                   TensorView& accepted_tokens,          // int32 [K+1]
                                   TensorView& num_accepted_out,         // int32 [1]
                                   void* cuda_stream,
                                   const int32_t* d_idx_to_tok = nullptr);

}  // namespace ops

// ===========================================================================
// 2. sm_86 Marlin W4A16 Fused MoE Kernels
//    Implemented in: src/kernels/marlin_w4a16_moe.cu
// ===========================================================================
namespace moe {

// Core reusable sm_86 Marlin W4A16 GEMM: C[M, N] = A[M, K] @ dequant(B_marlin[K/16, N*2])
// Supports M = 1..4096, group_size in {64, 128}, FP16 or FP32 accumulation.
Status marlin_gemm_w4a16(const TensorView& a_bf16,
                         const QuantLinearDesc& b_marlin,
                         TensorView& c_bf16,
                         bool use_fp16_acc,
                         void* workspace,
                         size_t workspace_bytes,
                         void* cuda_stream);

// Decode Persistent Fused MoE (M <= 8, covers single-token Decode + MTP K=3..4):
// Computes Gate+Up -> SiLU*Mul -> Down in registers/SMEM with ZERO HBM intermediate round-trip.
// Only executes experts in [weights.expert_start, weights.expert_start + weights.num_local_experts).
// Adds local EP=2 partial results into output [M, hidden_size] (zeroed if no local expert hit).
Status marlin_moe_decode_fused(const TensorView& hidden_bf16,      // [M, hidden_size]
                               const MarlinMoeLayerWeights& weights,
                               const TensorView& topk_ids,         // int32 [M, top_k]
                               const TensorView& topk_weights,     // fp32  [M, top_k]
                               TensorView& out_partial_bf16,       // [M, hidden_size]
                               void* workspace,
                               size_t workspace_bytes,
                               void* cuda_stream,
                               bool match_solo = false);

// Prefill Grouped MoE (M > 8):
// Counting-sorts (token, slot) pairs belonging to local EP=2 experts into contiguous groups,
// executes Grouped Marlin W4A16 GEMM (FP16-acc = 102 TFLOPS across 2x 3060), SiLU*Mul, Down GEMM,
// and weighted scatter-add into out_partial_bf16.
Status marlin_moe_prefill_grouped(const TensorView& hidden_bf16,   // [M, hidden_size]
                                  const MarlinMoeLayerWeights& weights,
                                  const TensorView& topk_ids,      // int32 [M, top_k]
                                  const TensorView& topk_weights,  // fp32  [M, top_k]
                                  TensorView& out_partial_bf16,    // [M, hidden_size]
                                  bool use_fp16_acc,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  void* cuda_stream);

// Prefill Grouped W4A8 INT8 Tensor Core MoE (sm_86 mma.m16n8k32.s8, 102 TOPS/GPU):
// Consumes existing Marlin W4A16-g128 routed weights with ZERO repack (5-op u4->s8 unpack +
// Marlin-K-permuted per-K128 X_i8 + fused SwiGLU->Marlin-INT8 requant + deterministic gather-reduce).
Status marlin_moe_prefill_grouped_w4a8(const TensorView& hidden_bf16,   // [M, hidden_size]
                                       const MarlinMoeLayerWeights& weights,
                                       const TensorView& topk_ids,      // int32 [M, top_k]
                                       const TensorView& topk_weights,  // fp32  [M, top_k]
                                       TensorView& out_partial_bf16,    // [M, hidden_size]
                                       void* workspace,
                                       size_t workspace_bytes,
                                       void* cuda_stream);

// Returns required scratch workspace bytes for Decode/Prefill MoE given max_tokens.
size_t marlin_moe_workspace_bytes(int32_t max_tokens,
                                  int32_t hidden_size,
                                  int32_t moe_intermediate_size,
                                  int32_t num_local_experts,
                                  int32_t top_k);

}  // namespace moe

// ===========================================================================
// 3. Gated DeltaNet Linear Attention Kernels (30 Layers)
//    Implemented in: src/kernels/gated_deltanet.cu
// ===========================================================================
namespace deltanet {

struct DeltaNetLayerState {
  // Recurrent matrix state: [batch, num_v_heads_local, key_head_dim, val_head_dim] FP32
  TensorView ssm_state;
  // Short causal Conv1D sliding state: [batch, conv_dim_local, conv_kernel - 1] BF16
  TensorView conv_state;
};

struct DeltaNetParams {
  int32_t num_k_heads_local = 8;
  int32_t num_v_heads_local = 16;
  int32_t key_head_dim = 128;
  int32_t val_head_dim = 128;
  int32_t conv_kernel_size = 4;
  int32_t chunk_size = 64;
  float eps = 1e-6f;
};

// Fused Decode Step (supports num_steps = 1 for normal decode, or 1..5 for MTP verification!).
// Updates conv_state and ssm_state in-place.
// Verified Qwen4-35B-A3B DeltaNet shapes (TP=2 sharded):
//   qkv_proj:    [batch, num_steps, 4096] BF16 (local half of 8192)
//   z_proj:      [batch, num_steps, 2048] BF16 (local half of 4096 output gate)
//   conv_weight: [4096, 4] BF16
//   a_proj, b_proj: [batch, num_steps, 16] BF16 (local half of 32 v_heads)
//   a_log, dt_bias: [16] FP32/BF16, norm_weight: [128] BF16
//   out:         [batch, num_steps, 16, 128] BF16
Status deltanet_decode_step(const TensorView& qkv_proj,
                            const TensorView& z_proj,
                            const TensorView& conv_weight,
                            const TensorView& a_proj,
                            const TensorView& b_proj,
                            const TensorView& a_log,
                            const TensorView& dt_bias,
                            const TensorView& norm_weight,
                            DeltaNetLayerState& state,
                            TensorView& out_bf16,
                            const DeltaNetParams& params,
                            void* cuda_stream);

// Batched 1-step Continuous Batching Decode across B active slots (1 token/slot, 100% CUDA-Graph capturable).
// Processes all B active tokens simultaneously; each batch row b in [0..batch_size-1] reads and updates
// ONLY slot = (d_slot_ids ? d_slot_ids[b] : b) in ssm_states_pool and conv_states_pool (inactive slots untouched).
//   qkv_proj:         [B, conv_dim_local] (or [B, 1, 4096]) BF16
//   z_proj:           [B, num_v_heads_local * val_head_dim] (or [B, 1, 2048]) BF16
//   conv_weight:      [conv_dim_local, conv_kernel_size] BF16
//   a_proj, b_proj:   [B, num_v_heads_local] (or [B, 1, 16]) BF16
//   a_log, dt_bias:   [num_v_heads_local] FP32/BF16
//   norm_weight:      [val_head_dim] BF16/FP32 (standard-w sigmoid-gated RMSNorm, NO +1.0!)
//   ssm_states_pool:  [max_slots, num_v_heads_local, key_head_dim, val_head_dim] FP32
//   conv_states_pool: [max_slots, conv_dim_local, conv_kernel_size - 1] BF16
//                     (history len = 3 for k=4, matching DeltaNetLayerState::conv_state so slot s == slice_dim0(s, 1))
//   d_slot_ids:       device int32 [B] (distinct active slots in [0..max_slots-1]; identity if nullptr)
//   batch_size:       number of active slots B (1..max_slots)
//   out_bf16:         [B, num_v_heads_local, val_head_dim] BF16
Status deltanet_decode_batched(const TensorView& qkv_proj,
                               const TensorView& z_proj,
                               const TensorView& conv_weight,
                               const TensorView& a_proj,
                               const TensorView& b_proj,
                               const TensorView& a_log,
                               const TensorView& dt_bias,
                               const TensorView& norm_weight,
                               TensorView& ssm_states_pool,
                               TensorView& conv_states_pool,
                               const int32_t* d_slot_ids,
                               int32_t batch_size,
                               TensorView& out_bf16,
                               const DeltaNetParams& params,
                               void* cuda_stream);

// Chunkwise-64 Parallel Prefill:
// Converts sequential DeltaNet recurrence into intra-chunk Tensor Core GEMMs + inter-chunk state scan.
Status deltanet_prefill_chunkwise(const TensorView& qkv_proj,      // [batch, seq_len, conv_dim_local]
                                  const TensorView& z_proj,        // [batch, seq_len, out_dim_local]
                                  const TensorView& conv_weight,
                                  const TensorView& a_proj,
                                  const TensorView& b_proj,
                                  const TensorView& a_log,
                                  const TensorView& dt_bias,
                                  const TensorView& norm_weight,
                                  DeltaNetLayerState& state,
                                  TensorView& out_bf16,            // [batch, seq_len, H_v, D_v]
                                  const DeltaNetParams& params,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  void* cuda_stream);

}  // namespace deltanet

// ===========================================================================
// 4. QSA Sparse Attention + Warp-Parallel FP8 Indexer (10 Layers, 256K Context)
//    Implemented in: src/kernels/qsa_sparse_attn.cu
// ===========================================================================
namespace qsa {

struct QsaLayerCacheView {
  KvMode kv_mode = KvMode::Fp4Vram;
  int32_t layer_qsa_idx = 0;       // [0..9] (10 for MTP QSA layer)
  int32_t seq_len = 0;             // Current total tokens stored
  int32_t max_blocks = 65536;      // 262144 / 4
  int32_t block_size = 4;          // indexer_compress_ratio = 4
  int32_t top_k_blocks = 512;      // Top-512 causal complete blocks (+ incomplete tail 0..3 tokens)
  int32_t num_kv_heads_local = 1;  // TP=2 over 2 KV heads -> 1 KV head per GPU!
  int32_t head_dim = 256;
  int32_t indexer_n_heads = 4;     // index_qk_proj[640,2048] is replicated on both GPUs!
  int32_t indexer_kv_heads = 1;
  int32_t indexer_head_dim = 128;

  // GPU-resident 256K FP8 Indexer keys (~80 MB/GPU across 10+1 layers):
  // [max_blocks, indexer_kv_heads=1, indexer_head_dim=128] FP8_E4M3 + [max_blocks, 1] FP16
  TensorView indexer_k_fp8;
  TensorView indexer_k_scales;

  // Cross-step incomplete 0..3 token tail buffer for 4-token Indexer compression:
  // Stores raw per-token k_i [batch, 4, 1, 128] BF16 + 3D mRoPE pos_ids [3, batch] of block's 1st token.
  TensorView indexer_k_tail_bf16;
  TensorView indexer_tail_start_pos;  // int32 [3, batch]
  int32_t indexer_tail_len = 0;       // 0..3 (seq_len % block_size)

  // GPU-resident KV pool (full 256K in Fp4Vram/Fp8Vram, or Hot Pool in Fp8Tiered/Bf16Tiered)
  // Layout: [num_gpu_slots, num_kv_heads_local, block_size, head_dim_packed]
  TensorView k_pool;
  TensorView v_pool;
  TensorView k_scales;  // Per-group FP16 scales (FP4-g16 or FP8 per-token)
  TensorView v_scales;

  // Maps logical micro-block ID [0..num_blocks-1] -> GPU slot index [0..num_gpu_slots-1],
  // or -1 if the block is currently Cold in Tier-1 Pinned RAM!
  TensorView block_table;  // int32 [max_blocks]

  // Optional physical block map for GPU-resident `indexer_k_fp8` / `indexer_k_scales`:
  // int32 [max_blocks] mapping logical micro-block ID -> physical indexer block in [0..max_blocks-1].
  // When empty (default, 100% backwards compatible with B=1), indexer_k_fp8 uses identity `phys = logical`.
  // When non-empty (e.g. chunked prefill for slot s in 4-way Continuous Batching sharing ONE 65,536-block
  // pool), qsa_indexer_compress_k_bf16 and qsa_indexer_topk translate `logical_blk -> indexer_block_table[logical_blk]`.
  TensorView indexer_block_table;  // optional int32 [max_blocks]

  // Optional GPU-accessible UVA pointers to Tier-1 Pinned Cold RAM archive (indexed by phys_blk).
  // When a selected block has block_table[logical_blk] < 0, QSA attention kernels read directly
  // from cold_*_uva_ptr[phys_blk] over PCIe 4.0 UVA with ZERO host sync & ZERO hot-pool thrashing!
  const void* cold_k_uva_ptr = nullptr;
  const void* cold_v_uva_ptr = nullptr;
  const void* cold_k_scales_uva_ptr = nullptr;
  const void* cold_v_scales_uva_ptr = nullptr;
  int32_t cold_max_phys_blocks = 0;
  // During long prefill these four pointers may instead point into a
  // stream-ordered device copy of every currently cold block in this slot.
  bool cold_prefetched = false;

  // Optional device-side dynamic position pointers for CUDA Graph capture (Decode/MTP M <= 8).
  // When nullptr, kernels fall back to host `start_pos` and `cache.seq_len` (100% backwards compatible).
  const int32_t* d_start_pos = nullptr;  // device int32[1]: dynamic start_pos for compress_k & kv_append
  const int32_t* d_seq_len = nullptr;    // device int32[1]: dynamic post-append seq_len for indexer_topk & sparse_decode_attn
};

// ===========================================================================
// Shared Dynamic 256K Paged KV Pool Descriptor for Continuous Batching (B = 1..4)
//
// PHYSICAL BLOCK INDEXING INVARIANT (ZERO extra KV/Indexer VRAM across all slots!):
//   All `max_blocks = 65536` (256K tokens) live in ONE shared `cache.indexer_k_fp8` /
//   `cache.indexer_k_scales` AND ONE shared `cache.k_pool` / `cache.v_pool` per QSA layer.
//   Each concurrent slot `s in [0..max_slots-1]` owns a logical->physical row
//   `d_all_block_tables[s * max_blocks_per_slot + logical_blk]`:
//     1. Non-tiered VRAM modes (`Fp4Vram` / `Fp8Vram`, where `num_gpu_slots == max_blocks`):
//        `d_all_indexer_block_tables` is `nullptr`. BOTH `indexer_k_fp8`/`indexer_k_scales`
//        AND `k_pool`/`v_pool`/`k_scales`/`v_scales` are indexed by the EXACT SAME physical
//        block ID `phys_blk = d_all_block_tables[s * max_blocks_per_slot + logical_blk]`.
//     2. Tiered KV modes (`Fp8Tiered` / `Bf16Tiered`, where KV blocks may be evicted to `-1`
//        in `d_all_block_tables` while all 65,536 FP8 indexer keys remain GPU-resident):
//        `d_all_indexer_block_tables` (non-null) maps `(s, logical_blk) -> idx_phys_blk in
//        [0..max_blocks-1]` for `indexer_k_fp8`/`indexer_k_scales`, while `d_all_block_tables`
//        maps `(s, logical_blk) -> kv_phys_blk in [0..num_gpu_slots-1]` (or `-1` if cold).
//   `selected_blocks` and `miss_blocks` ALWAYS hold per-slot LOGICAL block IDs in
//   `[0..seq_len[s]/block_size - 1]` (padded with `-1`), guaranteeing 100% conversation
//   isolation across slots and seamless cold-miss resolution before attention.
// ===========================================================================
struct QsaBatchedSlotViews {
  int32_t batch_size = 0;                 // Active batch size B (1..max_slots)
  int32_t max_slots = 4;                  // Total concurrent slot pool capacity (1..4)
  int32_t max_blocks_per_slot = 65536;    // Logical block table stride per slot (max_context / block_size)

  // Device-resident per-step active slot routing & per-slot sequence lengths (CUDA-Graph capturable):
  const int32_t* d_slot_ids = nullptr;              // device int32 [B]: active slot index per batch row (identity if nullptr)
  const int32_t* d_start_pos_per_slot = nullptr;    // device int32 [max_slots]: pre-append token pos per slot
  const int32_t* d_seq_len_per_slot = nullptr;      // device int32 [max_slots]: post-append seq_len (start_pos + 1) per slot
  const int32_t* d_mrope_delta_per_slot = nullptr;  // optional device int32 [max_slots]: mRoPE delta if pos_ids omitted

  // Flat [max_slots, max_blocks_per_slot] row-major physical block tables on device:
  const int32_t* d_all_block_tables = nullptr;          // device int32 [max_slots * max_blocks_per_slot] (KV phys blk or -1)
  const int32_t* d_all_indexer_block_tables = nullptr;  // optional device int32 [max_slots * max_blocks_per_slot] (nullptr -> reuse d_all_block_tables)

  // Per-slot cross-step incomplete 0..3 token Indexer K tail buffers on device (mutated in-place by compress_k_batched):
  //   indexer_k_tails_pool:              [max_slots, block_size=4, indexer_kv_heads=1, indexer_head_dim=128] BF16
  //   d_indexer_tail_start_pos_per_slot: [max_slots, 3] int32 ({t, h, w} 3D mRoPE pos of each slot's tail block token 0)
  //   d_indexer_tail_len_per_slot:       optional [max_slots] int32 (when nullptr, derived as d_start_pos_per_slot[slot] % block_size)
  void* indexer_k_tails_pool = nullptr;
  int32_t* d_indexer_tail_start_pos_per_slot = nullptr;
  int32_t* d_indexer_tail_len_per_slot = nullptr;
};

// Compress per-token raw indexer_k_raw_bf16 [batch, num_tokens, 1, 128] across 4-token blocks:
//   FP32 mean(4 tokens) -> GemmaRMSNorm_1p(128) -> interleaved mRoPE_64(first token pos_id)
//   -> quantize to FP8-E4M3 + FP16 scale into cache.indexer_k_fp8 / cache.indexer_k_scales,
//   maintaining cache.indexer_k_tail_bf16 across decode steps when num_tokens % 4 != 0.
Status qsa_indexer_compress_k_bf16(const TensorView& indexer_k_raw_bf16,
                                   const TensorView& k_layernorm_weight,
                                   const TensorView& pos_ids,  // int32 [3, num_tokens]
                                   double rope_theta,
                                   const std::array<int32_t, 3>& mrope_section,
                                   float eps,
                                   QsaLayerCacheView& cache,
                                   int32_t start_pos,
                                   void* cuda_stream);

// Append newly computed K/V [batch, num_tokens, Hkv_local, D] and Indexer K into cache.
Status qsa_kv_append(const TensorView& k_bf16,
                     const TensorView& v_bf16,
                     const TensorView& indexer_k_bf16,
                     QsaLayerCacheView& cache,
                     int32_t start_pos,
                     void* cuda_stream);

// Warp-parallel FP8 Indexer Top-K Block Selection (~35 us/layer across 65,536 blocks).
// Outputs:
//   selected_blocks: int32 [batch, num_selected] (logical block IDs: Top-K + local window)
//   miss_blocks:     int32 [batch, max_misses]   (logical block IDs where block_table[id] == -1)
//   miss_count:      int32 [batch]               (number of cold blocks needing Tier-1 RAM fetch)
// Supports index_share_for_mtp_iteration: reuse selected_blocks across K MTP draft steps.
Status qsa_indexer_topk(const TensorView& indexer_q_bf16,  // [batch, indexer_heads_local, indexer_dim]
                        const QsaLayerCacheView& cache,
                        TensorView& selected_blocks,
                        TensorView& miss_blocks,
                        TensorView& miss_count,
                        void* workspace,
                        size_t workspace_bytes,
                        void* cuda_stream);

// Sparse FlashDecoding over selected_blocks (reads FP4-E2M1 or FP8-E4M3 or BF16 pages from GPU pool).
// Supports num_q_tokens = 1 (normal decode) or K+1 (MTP verification with causal mask among draft tokens).
// output_gate_bf16 (optional, from fused q_proj[8192,2048]): applies out *= sigmoid(gate) before o_proj.
Status qsa_sparse_decode_attn(const TensorView& q_bf16,        // [batch, num_q_tokens, Hq_local, D]
                              const TensorView& output_gate_bf16,
                              const QsaLayerCacheView& cache,
                              const TensorView& selected_blocks,
                              TensorView& out_bf16,            // [batch, num_q_tokens, Hq_local, D]
                              float softmax_scale,
                              void* workspace,
                              size_t workspace_bytes,
                              void* cuda_stream);

// Chunked Prefill FlashAttention (causal, up to 256K context in chunks of 2048).
Status qsa_prefill_attn(const TensorView& q_bf16,          // [batch, chunk_len, Hq_local, D]
                        const TensorView& output_gate_bf16,
                        const TensorView& k_chunk_bf16,
                        const TensorView& v_chunk_bf16,
                        const QsaLayerCacheView& cache,
                        const TensorView& selected_blocks,  // Optional sparse blocks for long history
                        int32_t start_pos,
                        TensorView& out_bf16,
                        float softmax_scale,
                        void* workspace,
                        size_t workspace_bytes,
                        void* cuda_stream);

// --- Batched Continuous-Batching Decode QSA Kernels (B = 1..4, 1 token/slot, CUDA-Graph capturable) ---

// Compress any newly completed 4-token blocks across B active slots into shared cache.indexer_k_fp8 / scales
// using each slot's physical block table (`idx_phys_blk = idx_bt[slot * max_blocks + logical_blk]`), and
// update each slot's incomplete tail in `slots.indexer_k_tails_pool[slot]` & `d_indexer_tail_start_pos_per_slot[slot*3..]`.
//   indexer_k_raw_bf16: [B, 1, 128] (or [B, 128]) BF16
//   pos_ids:            [3, B] INT32/INT64 (or empty to derive pos = d_start_pos_per_slot[slot] + delta)
Status qsa_indexer_compress_k_batched_bf16(const TensorView& indexer_k_raw_bf16,
                                           const TensorView& k_layernorm_weight,
                                           const TensorView& pos_ids,
                                           double rope_theta,
                                           const std::array<int32_t, 3>& mrope_section,
                                           float eps,
                                           QsaLayerCacheView& cache,
                                           const QsaBatchedSlotViews& slots,
                                           void* cuda_stream);

// Append 1 new K/V token per active slot b in [0..B-1] into shared cache.k_pool / cache.v_pool (+ scales)
// using `kv_phys_blk = slots.d_all_block_tables[slot * max_blocks_per_slot + (pos / block_size)]`.
//   k_bf16, v_bf16: [B, num_kv_heads_local, head_dim] BF16
Status qsa_kv_append_batched(const TensorView& k_bf16,
                             const TensorView& v_bf16,
                             QsaLayerCacheView& cache,
                             const QsaBatchedSlotViews& slots,
                             void* cuda_stream);

// Batched Warp-Parallel FP8 Indexer Top-K across B active slots (scores each slot's own physical blocks
// [0..seq_len[slot]/4 - 1] via `idx_bt` and writes Top-K_sel LOGICAL block IDs into selected_blocks[b, :]).
// Optionally populates cold KV miss_blocks[b, :] & miss_count[b] where d_all_block_tables[slot, bid] < 0.
//   indexer_q_bf16:  [B, indexer_n_heads, indexer_head_dim] BF16
//   selected_blocks: [B, K_sel] INT32 (per-slot logical block IDs, padded with -1)
//   miss_blocks:     optional [B, K_miss] INT32 (may be empty)
//   miss_count:      optional [B] INT32 (may be empty)
Status qsa_indexer_topk_batched(const TensorView& indexer_q_bf16,
                                const QsaLayerCacheView& cache,
                                const QsaBatchedSlotViews& slots,
                                TensorView& selected_blocks,
                                TensorView& miss_blocks,
                                TensorView& miss_count,
                                void* workspace,
                                size_t workspace_bytes,
                                void* cuda_stream);

// Batched Sparse FlashDecoding across B active slots (1 query token/slot, 100% isolated per conversation).
// Attends each slot b's own selected logical blocks selected_blocks[b, :] (or 0..num_complete-1 when
// num_complete <= K_sel) + slot b's incomplete tail block (0..3 tokens) in shared cache.k_pool / cache.v_pool
// via `kv_phys_blk = slots.d_all_block_tables[slot * max_blocks_per_slot + logical_blk]`, with optional
// fused `out *= sigmoid(output_gate_bf16)`.
//   q_bf16:           [B, Hq_local, head_dim] BF16
//   output_gate_bf16: [B, Hq_local, head_dim] BF16 or empty
//   selected_blocks:  [B, K_sel] INT32 (logical block IDs from qsa_indexer_topk_batched)
//   out_bf16:         [B, Hq_local, head_dim] BF16
Status qsa_sparse_decode_attn_batched(const TensorView& q_bf16,
                                      const TensorView& output_gate_bf16,
                                      const QsaLayerCacheView& cache,
                                      const QsaBatchedSlotViews& slots,
                                      const TensorView& selected_blocks,
                                      TensorView& out_bf16,
                                      float softmax_scale,
                                      void* workspace,
                                      size_t workspace_bytes,
                                      void* cuda_stream);

}  // namespace qsa

// ===========================================================================
// 5. Native Multimodal Vision Tower Kernels (27L Lossless BF16 Streaming ViT)
//    Implemented in: src/kernels/vit_kernels.cu
// ===========================================================================
namespace vit {

// 3D temporal-spatial patch embedding: [num_patches, C*T_p*H_p*W_p] @ W_patch + bias -> [num_patches, D_vit]
Status vit_patch_embed_bf16(const TensorView& patches_bf16,
                            const TensorView& weight_bf16,
                            const TensorView& bias_bf16,
                            TensorView& out_bf16,
                            void* cuda_stream);

// Bilinear align_corners=True interpolation of pos_embed[48*48, 1152] + in-place add to patch tokens.
Status vit_add_pos_embed_bf16(TensorView& patches_inout,
                              const TensorView& pos_embed_bf16,  // [2304, 1152]
                              const TensorView& grid_thw,        // int32 [num_items, 3]
                              int32_t spatial_merge_size,
                              void* cuda_stream);

// Standard LayerNorm (mean + variance, eps=1e-6) with weight and bias for Vision Tower blocks & merger.
Status vit_layernorm_bf16(const TensorView& x,
                          const TensorView& weight,
                          const TensorView& bias,
                          TensorView& out,
                          float eps,
                          void* cuda_stream);

// Elementwise gelu_pytorch_tanh activation for Vision Tower MLP.
Status vit_gelu_tanh_bf16(const TensorView& x, TensorView& out, void* cuda_stream);

// 2D spatial RoPE for variable-resolution images & video frame pairs.
Status vit_rotary_2d_bf16(TensorView& q_inout,
                          TensorView& k_inout,
                          const TensorView& grid_thw,      // int32 [num_items, 3]
                          const TensorView& cos_sin_table,
                          void* cuda_stream);

// Variable-length FlashAttention over packed image/video patch sequences (cu_seqlens).
// Uses FP16-acc on sm_86 when use_fp16_acc=true (~102 TFLOPS across 2x 3060 in DP=2/TP=2).
Status vit_varlen_flash_attn_bf16(const TensorView& q_bf16,
                                  const TensorView& k_bf16,
                                  const TensorView& v_bf16,
                                  const TensorView& cu_seqlens,  // int32 [num_seqs + 1]
                                  int32_t max_seqlen,
                                  TensorView& out_bf16,
                                  float softmax_scale,
                                  bool use_fp16_acc,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  void* cuda_stream);

// Native BF16 / FP16-acc dense linear for streamed ViT blocks (0 quantized loss).
Status vit_linear_bf16(const TensorView& input,
                       const TensorView& weight,
                       const TensorView& bias,
                       TensorView& output,
                       bool use_fp16_acc,
                       void* cuda_stream);

// Pre-shuffle LayerNorm(1152)+bias -> 2x2 Spatial Patch Merger [-1, 4608] -> fc1+GELU -> fc2 -> [N/4, 2048].
Status vit_spatial_merger_bf16(const TensorView& patches_bf16,
                               const TensorView& norm_weight,
                               const TensorView& norm_bias,
                               const TensorView& fc1_weight,
                               const TensorView& fc1_bias,
                               const TensorView& fc2_weight,
                               const TensorView& fc2_bias,
                               int32_t spatial_merge_size,
                               TensorView& out_llm_tokens_bf16,
                               void* workspace,
                               size_t workspace_bytes,
                               void* cuda_stream);

}  // namespace vit

}  // namespace ait::kernels
