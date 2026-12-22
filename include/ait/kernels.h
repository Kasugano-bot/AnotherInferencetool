#pragma once

#include <cstddef>
#include <cstdint>

#include "ait/config.h"
#include "ait/tensor.h"

namespace ait::kernels {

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
                       void* cuda_stream);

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
                         void* cuda_stream);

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
Status moe_router_topk_bf16(const TensorView& hidden,
                            const TensorView& router_weight,
                            TensorView& topk_ids,
                            TensorView& topk_weights,
                            int32_t top_k,
                            bool norm_topk_prob,
                            void* cuda_stream);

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
                         void* cuda_stream);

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

// Greedy argmax or Top-K/Top-P sampling from BF16/FP32 logits [batch, vocab].
struct SamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int32_t top_k = 0;
  uint64_t seed = 42;
};

Status sample_tokens(const TensorView& logits,
                     const SamplingParams& params,
                     TensorView& out_token_ids,  // int32 [batch]
                     void* cuda_stream);

// Verify K speculative draft tokens against target logits in a single GPU step.
Status mtp_verify_tokens(const TensorView& target_logits,   // [K+1, vocab]
                         const TensorView& draft_tokens,    // int32 [K]
                         const SamplingParams& params,
                         TensorView& accepted_tokens,       // int32 [K+1]
                         TensorView& num_accepted_out,      // int32 [1]
                         void* cuda_stream);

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
                               void* cuda_stream);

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

  // Optional device-side dynamic position pointers for CUDA Graph capture (Decode/MTP M <= 8).
  // When nullptr, kernels fall back to host `start_pos` and `cache.seq_len` (100% backwards compatible).
  const int32_t* d_start_pos = nullptr;  // device int32[1]: dynamic start_pos for compress_k & kv_append
  const int32_t* d_seq_len = nullptr;    // device int32[1]: dynamic post-append seq_len for indexer_topk & sparse_decode_attn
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
