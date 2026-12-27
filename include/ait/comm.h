#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "ait/tensor.h"

namespace ait::comm {

enum class CommTransport : uint8_t {
  Auto = 0,          // Prefer native PCIe PHB P2P, auto-fallback to Pinned Host WC
  PeerP2P = 1,       // Force cudaDeviceEnablePeerAccess direct GPU0<->GPU1 writes
  PinnedHostWC = 2,  // Lock-free write-combined mapped host RAM mailbox (zero NCCL)
};

struct DualGpuTopology {
  int gpu0 = 0;
  int gpu1 = 1;
  bool p2p_0_to_1 = false;
  bool p2p_1_to_0 = false;
  CommTransport active_transport = CommTransport::PinnedHostWC;
  double measured_4kb_rtt_us = 0.0;
};

struct CommStats {
  uint64_t allreduce_calls = 0;
  uint64_t total_bytes_transferred = 0;
  double avg_allreduce_us = 0.0;
};

// Lock-free Dual-GPU PHB Spin-Wait AllReduce + Fused RMSNorm communicator.
// Verified on 2x RTX 3060 (P2P=0): UVA Mapped Pinned-WC Spin-Wait delivers 3.09 us (4 KB)
// and 6.35 us (16 KB) AllReduce (~0.25 ms across all 80 AllReduces/token), fully CUDA Graph capturable.
class DualGpuComm {
 public:
  DualGpuComm() = default;
  ~DualGpuComm();
  DualGpuComm(const DualGpuComm&) = delete;
  DualGpuComm& operator=(const DualGpuComm&) = delete;

  // Initialize dual-GPU ring/mailbox buffers supporting up to max_payload_bytes per call.
  Status init(int gpu0,
              int gpu1,
              CommTransport requested = CommTransport::PinnedHostWC,
              size_t max_payload_bytes = 16ULL * 1024 * 1024);

  void shutdown();

  const DualGpuTopology& topology() const { return topology_; }
  CommStats stats() const;
  bool is_initialized() const { return initialized_; }

  // In-place BF16 Sum AllReduce across GPU0 and GPU1 (graph-capturable).
  Status all_reduce_sum_bf16(int gpu_id,
                             void* d_buf,
                             size_t num_elements,
                             void* cuda_stream);

  // Fused PHB Spin-Wait AllReduce + Residual Add + RMSNorm:
  //   sum = all_reduce_sum(d_partial_in)
  //   d_residual_inout += sum
  //   d_norm_out = rmsnorm(d_residual_inout, d_norm_weight, eps)
  // Eliminates one full HBM pass and synchronizes both GPUs in a single kernel launch.
  Status all_reduce_rmsnorm_bf16(int gpu_id,
                                 const void* d_partial_in,
                                 void* d_residual_inout,
                                 void* d_norm_out,
                                 const void* d_norm_weight,
                                 float eps,
                                 int32_t num_tokens,
                                 int32_t hidden_size,
                                 void* cuda_stream);

  // Fused PHB Spin-Wait AllReduce + 4-stream Hyper-Connection block inject:
  //   y = all_reduce_sum(d_partial_in)                  // [T, 2048] (4 KB/tok -> 3.09 us)
  //   hc_stream[t, s, d] += y[t, d] * inj_weights[t, s] // s in 0..3
  Status all_reduce_hc_inject_bf16(int gpu_id,
                                   const void* d_partial_in,
                                   const void* d_inj_weights,
                                   void* d_hc_stream_inout,
                                   int32_t num_tokens,
                                   int32_t hidden_size,
                                   int32_t hc_count,
                                   void* cuda_stream);

  // Fused PHB Spin-Wait AllReduce + 4-stream HC Inject + Next Sublayer HC Pre-Mix.
  // Eliminates 79 kernel launches and 79 full d_hc [T, 4, 2048] HBM read/write round-trips per step.
  // Equivalent to:
  //   all_reduce_hc_inject_bf16(gpu_id, d_partial_in, d_prev_inj_weights, d_hc_stream_inout,
  //                             num_tokens, next_hc.hidden_size, next_hc.hc_count, cuda_stream);
  //   kernels::ops::hc_pre_mix_bf16(d_hc_stream_inout, next_hc, d_next_x_out, d_next_inj_out,
  //                                 rms_eps, workspace, workspace_bytes, cuda_stream);
  // - Updates d_hc_stream_inout [T, hc_count*hidden_size] BF16 in-place.
  // - Safe when d_prev_inj_weights == d_next_inj_out.data (in-place d_inj reuse).
  // - d_next_inj_out may be empty TensorView{} (e.g. final_hc_mixer / mtp_weights.hc_mixer).
  // - Supports any num_tokens >= 1 (fast fused CUDA-Graph-capturable path for T <= 16 decode/MTP/batched-MTP,
  //   clean fallback for prefill T > 16).
  Status all_reduce_hc_inject_pre_mix_bf16(int gpu_id,
                                           const void* d_partial_in,
                                           const void* d_prev_inj_weights,
                                           void* d_hc_stream_inout,
                                           const HyperConnectionDesc& next_hc,
                                           float rms_eps,
                                           TensorView d_next_x_out,
                                           TensorView d_next_inj_out,
                                           int32_t num_tokens,
                                           void* workspace,
                                           size_t workspace_bytes,
                                           void* cuda_stream,
                                           bool match_solo = false);

  // AllGather along dim-1 (used for TP=2 lm_head logits or TP=2 ViT patches).
  Status all_gather_bf16(int gpu_id,
                         const void* d_local_in,
                         void* d_gathered_out,
                         size_t local_num_elements,
                         void* cuda_stream,
                         // Both ranks must agree. Rank 1 output may be skipped.
                         bool rank0_only = false);

  // Zero-payload spin-wait barrier between GPU0 and GPU1.
  Status barrier(int gpu_id, void* cuda_stream);

  // Defense-in-depth abort & recovery controls:
  // signal_abort() writes a UVA mapped pinned host abort flag so any GPU kernel spinning
  // in spin_wait_epoch() exits cleanly within microseconds (0 overhead on the 3 us fast path).
  void signal_abort();
  bool is_aborted_or_timed_out() const;
  // Synchronize both GPUs and reset all mailbox flags, device epoch counters, and abort/timeout flags.
  Status reset_state();

 private:
  struct Impl;
  Impl* impl_ = nullptr;
  DualGpuTopology topology_{};
  bool initialized_ = false;
};

}  // namespace ait::comm
