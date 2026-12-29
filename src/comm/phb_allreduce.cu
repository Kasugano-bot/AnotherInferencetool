#include "ait/comm.h"
#include "ait/kernels.h"
#include "../kernels/fp8_encode.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace ait::kernels::ops {
Status hc_pre_mix_from_hnorm_bf16(const TensorView& h_norm,
                                  const HyperConnectionDesc& hc,
                                  TensorView& block_input_out,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  void* cuda_stream,
                                  bool match_solo,
                                  const void* h_norm_f16 = nullptr);
}  // namespace ait::kernels::ops

namespace ait::comm {

namespace {

constexpr size_t kSmallMaxBytes = 65536;  // 64 KiB fast single-barrier path (covers Decode T=1..16 & Batched MTP!)
// Each tagged HC row owns its own ping-pong payload and epoch. Row zero
// can therefore alternate between solo and batched calls without letting
// a larger batch consume a stale word from a previous round.
constexpr int kTaggedRows = kernels::kMaxSoloOrderRows;
constexpr size_t kTaggedRowBytes = 1024 * sizeof(uint64_t);
constexpr size_t kTaggedBytes = kTaggedRows * kTaggedRowBytes;
constexpr size_t kSmallEpochBytes = (1 + kTaggedRows) * sizeof(uint32_t);
constexpr int kLargeBlocks = 28;          // Matches RTX 3060 28 SMs for multi-MB Prefill AllReduce
constexpr int kPrefillWindow = 3;         // 3 x 4 KiB of FP8 payload per CTA
constexpr int kFlagStrideU32 = 32;        // 128 bytes per flag -> zero false sharing on PCIe cache lines

inline Status cuda_err(cudaError_t err, const char* op) {
  if (err == cudaSuccess) return Status::ok();
  return Status::error(std::string(op) + " failed: " + cudaGetErrorString(err),
                       static_cast<int32_t>(err));
}

// System-scope acquire load & release store on Ampere sm_86 (PTX 7.0+).
__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* addr) {
  uint32_t val;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
  return val;
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* addr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

// Cache-volatile (bypass L1, invalidate L2) 128-bit & 16-bit loads for reading peer PCIe mailbox.
__device__ __forceinline__ uint4 ld_cv_u4(const uint4* addr) {
  uint4 v;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(addr));
  return v;
}

__device__ __forceinline__ uint16_t ld_cv_u16(const uint16_t* addr) {
  uint16_t v;
  asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(addr));
  return v;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_u8_comm(float x) {
  return kernels::detail::f32_to_fp8_e4m3_u8(x);
}

__device__ __forceinline__ float fp8_e4m3_u8_to_f32_comm(uint8_t bits) {
  __nv_fp8_e4m3 v;
  v.__x = bits;
  return static_cast<float>(v);
}

// Add two packed uint4 vectors containing 8x BF16 each (in FP32 for exact precision).
__device__ __forceinline__ uint4 add_bf16x8_u4(uint4 a, uint4 b) {
  const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
  uint4 out;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fa = __bfloat1622float2(a2[i]);
    float2 fb = __bfloat1622float2(b2[i]);
    o2[i] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
  }
  return out;
}

// Fast-path spin wait with zero overhead on the ~3 us happy path:
// optional Ampere hardware __nanosleep backoff (0 = tight spin) to avoid PCIe TLP congestion,
// and checks UVA mapped pinned abort flag & clock64() safety cap (~10s) every 256 iterations.
__device__ __forceinline__ bool spin_wait_epoch(const uint32_t* peer_flag,
                                                uint32_t epoch,
                                                const uint32_t* d_abort_flag,
                                                uint32_t* d_timed_out,
                                                uint64_t max_spin_cycles,
                                                uint32_t backoff_ns = 0u) {
  uint32_t iter = 0u;
  uint64_t t0 = 0ULL;
  while (static_cast<int32_t>(ld_acquire_sys_u32(peer_flag) - epoch) < 0) {
    if (backoff_ns > 0u) {
      __nanosleep(backoff_ns);
    }
    ++iter;
    if ((iter & 255u) == 0u) {
      if (ld_acquire_sys_u32(d_abort_flag) != 0u) {
        return false;
      }
      const uint64_t now = clock64();
      if (t0 == 0ULL) {
        t0 = now;
      } else if ((now - t0) >= max_spin_cycles) {
        st_release_sys_u32(d_timed_out, 1u);
        return false;
      }
    }
  }
  return true;
}

__device__ __forceinline__ void publish_epoch_sys(uint32_t* my_flag, uint32_t epoch, bool skip_fence) {
  if (!skip_fence) {
    __threadfence_system();
  }
  st_release_sys_u32(my_flag, epoch);
}

__device__ __forceinline__ void prefetch_l2_line(const void* addr) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
}

__device__ __forceinline__ float comm_sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float comm_silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float comm_load_scale_f32(const void* ptr, int64_t idx, DType dt) {
  if (dt == DType::FP16) {
    return __half2float(__ldg(reinterpret_cast<const __half*>(ptr) + idx));
  } else if (dt == DType::BF16) {
    return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(ptr) + idx));
  }
  return __ldg(reinterpret_cast<const float*>(ptr) + idx);
}

__device__ __forceinline__ uint32_t comm_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t res;
  asm volatile("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
  return res;
}

__device__ __forceinline__ __half2 comm_dequant_u4x2_f16x2(uint32_t q_shifted, __half2 scale2) {
  constexpr uint32_t kMask = 0x000f000fu;
  constexpr uint32_t kFp16Exp1024 = 0x64006400u;
  constexpr uint32_t kFp16Bias1032 = 0x64086408u;
  uint32_t h_raw = comm_lop3_and_or(q_shifted, kMask, kFp16Exp1024);
  __half2 h2 = *reinterpret_cast<const __half2*>(&h_raw);
  __half2 bias2 = *reinterpret_cast<const __half2*>(&kFp16Bias1032);
  return __hmul2(__hsub2(h2, bias2), scale2);
}

__device__ __forceinline__ uint32_t comm_f16x2_to_bf16x2_u32(__half2 h2) {
  float2 f2 = __half22float2(h2);
  __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint32_t comm_i8x2_to_bf16x2(uint32_t two_bytes) {
  float f0 = static_cast<float>(static_cast<int8_t>(two_bytes & 0xFFu));
  float f1 = static_cast<float>(static_cast<int8_t>((two_bytes >> 8) & 0xFFu));
  return (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
}

__device__ __forceinline__ void comm_mma_m16n8k16_bf16_f32(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void comm_load_marlin_scales_8(const void* __restrict__ scales_row,
                                                          DType scale_dtype,
                                                          int32_t tn,
                                                          int32_t col,
                                                          __half (&s_out)[8]) {
  const int32_t base = tn * 64 + col * 8;
  if (scale_dtype == DType::FP16) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(scales_row) + base));
    *reinterpret_cast<uint4*>(s_out) = v;
  } else if (scale_dtype == DType::BF16) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(
        reinterpret_cast<const __nv_bfloat16*>(scales_row) + base));
    const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_out[i] = __float2half(__bfloat162float(bv[i]));
  } else {
    const float* fv = reinterpret_cast<const float*>(scales_row) + base;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_out[i] = __float2half(__ldg(&fv[i]));
  }
}

__device__ __forceinline__ float comm_dot_bf16x4_f32(uint2 aq, float w0, float w1, float w2, float w3) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&aq);
  float2 f0 = __bfloat1622float2(b2[0]);
  float2 f1 = __bfloat1622float2(b2[1]);
  return fmaf(f0.x, w0, fmaf(f0.y, w1, fmaf(f1.x, w2, f1.y * w3)));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// ---------------------------------------------------------------------------
// 1. Single-Block Small-Payload Spin-Wait AllReduce (<= 64 KiB)
//    100% CUDA Graph capturable via device-side monotonic epoch counter!
// ---------------------------------------------------------------------------
__global__ void allreduce_small_bf16_kernel(
    __nv_bfloat16* __restrict__ d_buf,
    size_t num_elements,
    uint8_t* __restrict__ my_mb0,
    uint8_t* __restrict__ my_mb1,
    const uint8_t* __restrict__ peer_mb0,
    const uint8_t* __restrict__ peer_mb1,
    uint32_t* __restrict__ my_flag0,
    uint32_t* __restrict__ my_flag1,
    const uint32_t* __restrict__ peer_flag0,
    const uint32_t* __restrict__ peer_flag1,
    uint32_t* __restrict__ d_epoch,
    const uint32_t* __restrict__ d_abort_flag,
    uint32_t* __restrict__ d_timed_out,
    uint64_t max_spin_cycles,
    uint32_t spin_backoff_ns,
    bool skip_fence) {
  __shared__ uint32_t s_epoch;
  __shared__ int s_aborted;
  if (threadIdx.x == 0) {
    uint32_t ep = (*d_epoch) + 1u;
    *d_epoch = ep;
    s_epoch = ep;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t epoch = s_epoch;
  const uint32_t slot = epoch & 1u;

  uint8_t* my_mb = slot ? my_mb1 : my_mb0;
  const uint8_t* peer_mb = slot ? peer_mb1 : peer_mb0;
  uint32_t* my_flag = slot ? my_flag1 : my_flag0;
  const uint32_t* peer_flag = slot ? peer_flag1 : peer_flag0;

  const size_t vec_n = num_elements / 8;
  uint4* d_vec = reinterpret_cast<uint4*>(d_buf);
  uint4* my_vec = reinterpret_cast<uint4*>(my_mb);
  const uint4* peer_vec = reinterpret_cast<const uint4*>(peer_mb);

  // Phase 1: Write local tensor to mailbox using 128-bit coalesced stores; keep single-shot reg_lv for <=4KB!
  uint4 reg_lv = make_uint4(0u, 0u, 0u, 0u);
  if (vec_n <= static_cast<size_t>(blockDim.x)) {
    if (threadIdx.x < vec_n) {
      reg_lv = d_vec[threadIdx.x];
      my_vec[threadIdx.x] = reg_lv;
    }
  } else {
    for (size_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
      my_vec[i] = d_vec[i];
    }
  }
  for (size_t i = vec_n * 8 + threadIdx.x; i < num_elements; i += blockDim.x) {
    reinterpret_cast<uint16_t*>(my_mb)[i] = reinterpret_cast<uint16_t*>(d_buf)[i];
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    publish_epoch_sys(my_flag, epoch, skip_fence);
    if (!spin_wait_epoch(peer_flag, epoch, d_abort_flag, d_timed_out, max_spin_cycles, spin_backoff_ns)) {
      s_aborted = 1;
    }
  }
  __syncthreads();
  if (s_aborted) return;

  // Phase 2: Read peer's mailbox bypassing L1/L2 stale cache lines & sum in FP32
  if (vec_n <= static_cast<size_t>(blockDim.x)) {
    if (threadIdx.x < vec_n) {
      uint4 peer_v = ld_cv_u4(&peer_vec[threadIdx.x]);
      d_vec[threadIdx.x] = add_bf16x8_u4(reg_lv, peer_v);
    }
  } else {
    for (size_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
      uint4 local_v = d_vec[i];
      uint4 peer_v = ld_cv_u4(&peer_vec[i]);
      d_vec[i] = add_bf16x8_u4(local_v, peer_v);
    }
  }
  for (size_t i = vec_n * 8 + threadIdx.x; i < num_elements; i += blockDim.x) {
    uint16_t pb = ld_cv_u16(&reinterpret_cast<const uint16_t*>(peer_mb)[i]);
    __nv_bfloat16 pv = *reinterpret_cast<__nv_bfloat16*>(&pb);
    d_buf[i] = __float2bfloat16(__bfloat162float(d_buf[i]) + __bfloat162float(pv));
  }
}

// ---------------------------------------------------------------------------
// 2. Multi-Block (28 CTAs) Large-Payload Spin-Wait AllReduce (> 32 KiB)
//    Independent per-block epoch flags pipeline PCIe writes & reads across SMs.
// ---------------------------------------------------------------------------
__global__ void allreduce_large_bf16_kernel(
    __nv_bfloat16* __restrict__ d_buf,
    size_t num_elements,
    uint8_t* __restrict__ my_mb0,
    uint8_t* __restrict__ my_mb1,
    const uint8_t* __restrict__ peer_mb0,
    const uint8_t* __restrict__ peer_mb1,
    uint32_t* __restrict__ my_flags0,
    uint32_t* __restrict__ my_flags1,
    const uint32_t* __restrict__ peer_flags0,
    const uint32_t* __restrict__ peer_flags1,
    uint32_t* __restrict__ d_block_epochs,
    const uint32_t* __restrict__ d_abort_flag,
    uint32_t* __restrict__ d_timed_out,
    uint64_t max_spin_cycles) {
  const int bid = blockIdx.x;
  __shared__ uint32_t s_epoch;
  __shared__ int s_aborted;
  if (threadIdx.x == 0) {
    uint32_t ep = d_block_epochs[bid] + 1u;
    d_block_epochs[bid] = ep;
    s_epoch = ep;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t epoch = s_epoch;
  const uint32_t slot = epoch & 1u;

  uint8_t* my_mb = slot ? my_mb1 : my_mb0;
  const uint8_t* peer_mb = slot ? peer_mb1 : peer_mb0;
  uint32_t* my_flag = (slot ? my_flags1 : my_flags0) + bid * kFlagStrideU32;
  const uint32_t* peer_flag = (slot ? peer_flags1 : peer_flags0) + bid * kFlagStrideU32;

  const size_t total_vec = num_elements / 8;
  const size_t vec_per_blk = (total_vec + gridDim.x - 1) / gridDim.x;
  const size_t v_start = static_cast<size_t>(bid) * vec_per_blk;
  const size_t v_end = min(v_start + vec_per_blk, total_vec);

  uint4* d_vec = reinterpret_cast<uint4*>(d_buf);
  uint4* my_vec = reinterpret_cast<uint4*>(my_mb);
  const uint4* peer_vec = reinterpret_cast<const uint4*>(peer_mb);

  #pragma unroll 4
  for (size_t i = v_start + threadIdx.x; i < v_end; i += blockDim.x) {
    my_vec[i] = d_vec[i];
  }
  if (bid == gridDim.x - 1) {
    for (size_t i = total_vec * 8 + threadIdx.x; i < num_elements; i += blockDim.x) {
      reinterpret_cast<uint16_t*>(my_mb)[i] = reinterpret_cast<uint16_t*>(d_buf)[i];
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    st_release_sys_u32(my_flag, epoch);
    if (!spin_wait_epoch(peer_flag, epoch, d_abort_flag, d_timed_out, max_spin_cycles)) {
      s_aborted = 1;
    }
  }
  __syncthreads();
  if (s_aborted) return;

  #pragma unroll 4
  for (size_t i = v_start + threadIdx.x; i < v_end; i += blockDim.x) {
    uint4 local_v = d_vec[i];
    uint4 peer_v = ld_cv_u4(&peer_vec[i]);
    d_vec[i] = add_bf16x8_u4(local_v, peer_v);
  }
  if (bid == gridDim.x - 1) {
    for (size_t i = total_vec * 8 + threadIdx.x; i < num_elements; i += blockDim.x) {
      uint16_t pb = ld_cv_u16(&reinterpret_cast<const uint16_t*>(peer_mb)[i]);
      __nv_bfloat16 pv = *reinterpret_cast<__nv_bfloat16*>(&pb);
      d_buf[i] = __float2bfloat16(__bfloat162float(d_buf[i]) + __bfloat162float(pv));
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Fused Single-Block AllReduce + Residual Add + Gemma (1+w) RMSNorm (Small <= 32 KiB)
// ---------------------------------------------------------------------------
__global__ void allreduce_rmsnorm_small_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_partial_in,
    __nv_bfloat16* __restrict__ d_residual_inout,
    __nv_bfloat16* __restrict__ d_norm_out,
    const __nv_bfloat16* __restrict__ d_norm_weight,
    float eps,
    int32_t num_tokens,
    int32_t hidden_size,
    uint8_t* __restrict__ my_mb0,
    uint8_t* __restrict__ my_mb1,
    const uint8_t* __restrict__ peer_mb0,
    const uint8_t* __restrict__ peer_mb1,
    uint32_t* __restrict__ my_flag0,
    uint32_t* __restrict__ my_flag1,
    const uint32_t* __restrict__ peer_flag0,
    const uint32_t* __restrict__ peer_flag1,
    uint32_t* __restrict__ d_epoch,
    const uint32_t* __restrict__ d_abort_flag,
    uint32_t* __restrict__ d_timed_out,
    uint64_t max_spin_cycles) {
  __shared__ uint32_t s_epoch;
  __shared__ int s_aborted;
  __shared__ float s_warp_sums[16];
  if (threadIdx.x == 0) {
    uint32_t ep = (*d_epoch) + 1u;
    *d_epoch = ep;
    s_epoch = ep;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t epoch = s_epoch;
  const uint32_t slot = epoch & 1u;

  uint8_t* my_mb = slot ? my_mb1 : my_mb0;
  const uint8_t* peer_mb = slot ? peer_mb1 : peer_mb0;
  uint32_t* my_flag = slot ? my_flag1 : my_flag0;
  const uint32_t* peer_flag = slot ? peer_flag1 : peer_flag0;

  const size_t total_elems = static_cast<size_t>(num_tokens) * hidden_size;
  const size_t total_vec = total_elems / 8;

  // Phase 1: Publish partial_in
  const uint4* in_vec = reinterpret_cast<const uint4*>(d_partial_in);
  uint4* my_vec = reinterpret_cast<uint4*>(my_mb);
  for (size_t i = threadIdx.x; i < total_vec; i += blockDim.x) {
    my_vec[i] = in_vec[i];
  }
  for (size_t i = total_vec * 8 + threadIdx.x; i < total_elems; i += blockDim.x) {
    reinterpret_cast<uint16_t*>(my_mb)[i] = reinterpret_cast<const uint16_t*>(d_partial_in)[i];
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    st_release_sys_u32(my_flag, epoch);
    if (!spin_wait_epoch(peer_flag, epoch, d_abort_flag, d_timed_out, max_spin_cycles)) {
      s_aborted = 1;
    }
  }
  __syncthreads();
  if (s_aborted) return;

  // Phase 2: Per-token residual add + RMSNorm
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;

  const uint16_t* peer_u16 = reinterpret_cast<const uint16_t*>(peer_mb);
  for (int32_t t = 0; t < num_tokens; ++t) {
    const size_t base = static_cast<size_t>(t) * hidden_size;
    float sum_sq = 0.0f;
    for (int32_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
      uint16_t pb = ld_cv_u16(&peer_u16[base + d]);
      __nv_bfloat16 pv = *reinterpret_cast<__nv_bfloat16*>(&pb);
      float red = __bfloat162float(d_partial_in[base + d]) + __bfloat162float(pv);
      float r = __bfloat162float(d_residual_inout[base + d]) + red;
      __nv_bfloat16 r_bf16 = __float2bfloat16(r);
      d_residual_inout[base + d] = r_bf16;
      float rf = __bfloat162float(r_bf16);
      sum_sq += rf * rf;
    }
    sum_sq = warp_sum_f32(sum_sq);
    if (lane == 0) s_warp_sums[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
      float v = (lane < num_warps) ? s_warp_sums[lane] : 0.0f;
      v = warp_sum_f32(v);
      if (lane == 0) s_warp_sums[0] = rsqrtf(v / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp_sums[0];
    for (int32_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
      float rf = __bfloat162float(d_residual_inout[base + d]);
      float wf = 1.0f + __bfloat162float(d_norm_weight[d]);
      d_norm_out[base + d] = __float2bfloat16(rf * inv_rms * wf);
    }
    __syncthreads();
  }
}

// Non-fused residual add + Gemma RMSNorm helper for large payloads (> 32 KiB)
__global__ void residual_add_rmsnorm_large_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_reduced,
    __nv_bfloat16* __restrict__ d_residual_inout,
    __nv_bfloat16* __restrict__ d_norm_out,
    const __nv_bfloat16* __restrict__ d_norm_weight,
    float eps,
    int32_t hidden_size) {
  const int32_t t = blockIdx.x;
  const size_t base = static_cast<size_t>(t) * hidden_size;
  __shared__ float s_warp_sums[8];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;

  float sum_sq = 0.0f;
  for (int32_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    float r = __bfloat162float(d_residual_inout[base + d]) + __bfloat162float(d_reduced[base + d]);
    __nv_bfloat16 r_bf16 = __float2bfloat16(r);
    d_residual_inout[base + d] = r_bf16;
    float rf = __bfloat162float(r_bf16);
    sum_sq += rf * rf;
  }
  sum_sq = warp_sum_f32(sum_sq);
  if (lane == 0) s_warp_sums[wid] = sum_sq;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < num_warps) ? s_warp_sums[lane] : 0.0f;
    v = warp_sum_f32(v);
    if (lane == 0) s_warp_sums[0] = rsqrtf(v / static_cast<float>(hidden_size) + eps);
  }
  __syncthreads();
  const float inv_rms = s_warp_sums[0];
  for (int32_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
    float rf = __bfloat162float(d_residual_inout[base + d]);
    float wf = 1.0f + __bfloat162float(d_norm_weight[d]);
    d_norm_out[base + d] = __float2bfloat16(rf * inv_rms * wf);
  }
}

// ---------------------------------------------------------------------------
// 4. Fused Single-Block AllReduce + 4-Stream Hyper-Connection Inject (Small <= 32 KiB)
//    y[t, d] = all_reduce_sum(d_partial_in[t, d])
//    hc_stream[t, s, d] += y[t, d] * inj_weights[t, s]   (s in 0..hc_count-1)
// ---------------------------------------------------------------------------
__global__ void allreduce_hc_inject_small_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_partial_in,
    const float* __restrict__ d_inj_weights,
    __nv_bfloat16* __restrict__ d_hc_stream_inout,
    int32_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    uint8_t* __restrict__ my_mb0,
    uint8_t* __restrict__ my_mb1,
    const uint8_t* __restrict__ peer_mb0,
    const uint8_t* __restrict__ peer_mb1,
    uint32_t* __restrict__ my_flag0,
    uint32_t* __restrict__ my_flag1,
    const uint32_t* __restrict__ peer_flag0,
    const uint32_t* __restrict__ peer_flag1,
    uint32_t* __restrict__ d_epoch,
    const uint32_t* __restrict__ d_abort_flag,
    uint32_t* __restrict__ d_timed_out,
    uint64_t max_spin_cycles,
    uint32_t spin_backoff_ns,
    bool skip_fence) {
  __shared__ uint32_t s_epoch;
  __shared__ int s_aborted;
  if (threadIdx.x == 0) {
    uint32_t ep = (*d_epoch) + 1u;
    *d_epoch = ep;
    s_epoch = ep;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t epoch = s_epoch;
  const uint32_t slot = epoch & 1u;

  uint8_t* my_mb = slot ? my_mb1 : my_mb0;
  const uint8_t* peer_mb = slot ? peer_mb1 : peer_mb0;
  uint32_t* my_flag = slot ? my_flag1 : my_flag0;
  const uint32_t* peer_flag = slot ? peer_flag1 : peer_flag0;

  const size_t total_elems = static_cast<size_t>(num_tokens) * hidden_size;
  const size_t total_vec = total_elems / 8;

  const uint4* in_vec = reinterpret_cast<const uint4*>(d_partial_in);
  uint4* my_vec = reinterpret_cast<uint4*>(my_mb);
  const uint4* peer_vec = reinterpret_cast<const uint4*>(peer_mb);

  // Phase 1: Write local partial [T, H] to mailbox; keep single-shot reg_lv for <=4KB!
  uint4 reg_lv = make_uint4(0u, 0u, 0u, 0u);
  if (total_vec <= static_cast<size_t>(blockDim.x)) {
    if (threadIdx.x < total_vec) {
      reg_lv = in_vec[threadIdx.x];
      my_vec[threadIdx.x] = reg_lv;
    }
  } else {
    for (size_t i = threadIdx.x; i < total_vec; i += blockDim.x) {
      my_vec[i] = in_vec[i];
    }
  }
  for (size_t i = total_vec * 8 + threadIdx.x; i < total_elems; i += blockDim.x) {
    reinterpret_cast<uint16_t*>(my_mb)[i] = reinterpret_cast<const uint16_t*>(d_partial_in)[i];
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    publish_epoch_sys(my_flag, epoch, skip_fence);
    if (!spin_wait_epoch(peer_flag, epoch, d_abort_flag, d_timed_out, max_spin_cycles, spin_backoff_ns)) {
      s_aborted = 1;
    }
  }
  __syncthreads();
  if (s_aborted) return;

  // Phase 2: Vectorized read of peer partial + immediate 4-stream HC residual inject in registers!
  if ((hidden_size & 7) == 0) {
    const int32_t vec_h = hidden_size >> 3;
    uint4* hc_vec = reinterpret_cast<uint4*>(d_hc_stream_inout);
    for (size_t idx = threadIdx.x; idx < total_vec; idx += blockDim.x) {
      const int32_t t = static_cast<int32_t>(idx / vec_h);
      const int32_t vd = static_cast<int32_t>(idx % vec_h);

      uint4 lv = (total_vec <= static_cast<size_t>(blockDim.x)) ? reg_lv : in_vec[idx];
      uint4 pv = ld_cv_u4(&peer_vec[idx]);
      const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
      const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);

      float y_f[8];
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 fl = __bfloat1622float2(l2[k]);
        float2 fp = __bfloat1622float2(p2[k]);
        // Match BF16 post-AllReduce value before HC inject
        __nv_bfloat162 s2 = __floats2bfloat162_rn(fl.x + fp.x, fl.y + fp.y);
        float2 fs = __bfloat1622float2(s2);
        y_f[2 * k] = fs.x;
        y_f[2 * k + 1] = fs.y;
      }

      const size_t hc_tok_base = static_cast<size_t>(t) * hc_count * vec_h;
      for (int32_t s = 0; s < hc_count; ++s) {
        const float w = d_inj_weights[static_cast<size_t>(t) * hc_count + s];
        const size_t hc_idx = hc_tok_base + static_cast<size_t>(s) * vec_h + vd;
        uint4 cur = hc_vec[hc_idx];
        __nv_bfloat162* c2 = reinterpret_cast<__nv_bfloat162*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 fc = __bfloat1622float2(c2[k]);
          c2[k] = __floats2bfloat162_rn(fc.x + y_f[2 * k] * w, fc.y + y_f[2 * k + 1] * w);
        }
        hc_vec[hc_idx] = cur;
      }
    }
  } else {
    const uint16_t* peer_u16 = reinterpret_cast<const uint16_t*>(peer_mb);
    for (size_t idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
      const int32_t t = static_cast<int32_t>(idx / hidden_size);
      const int32_t d = static_cast<int32_t>(idx % hidden_size);
      uint16_t pb = ld_cv_u16(&peer_u16[idx]);
      __nv_bfloat16 pv = *reinterpret_cast<__nv_bfloat16*>(&pb);
      float y = __bfloat162float(__float2bfloat16(__bfloat162float(d_partial_in[idx]) + __bfloat162float(pv)));
      for (int32_t s = 0; s < hc_count; ++s) {
        float w = d_inj_weights[static_cast<size_t>(t) * hc_count + s];
        size_t hc_idx = (static_cast<size_t>(t) * hc_count + s) * hidden_size + d;
        float c = __bfloat162float(d_hc_stream_inout[hc_idx]);
        d_hc_stream_inout[hc_idx] = __float2bfloat16(c + y * w);
      }
    }
  }
}

// Multi-block fused AllReduce + HC-4 Inject for large Prefill payloads (> 32 KiB)
__global__ void allreduce_hc_inject_large_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_partial_in,
    const float* __restrict__ d_inj_weights,
    __nv_bfloat16* __restrict__ d_hc_stream_inout,
    int32_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    uint8_t* __restrict__ my_mb0,
    uint8_t* __restrict__ my_mb1,
    const uint8_t* __restrict__ peer_mb0,
    const uint8_t* __restrict__ peer_mb1,
    uint32_t* __restrict__ my_flags0,
    uint32_t* __restrict__ my_flags1,
    const uint32_t* __restrict__ peer_flags0,
    const uint32_t* __restrict__ peer_flags1,
    uint32_t* __restrict__ d_block_epochs,
    const uint32_t* __restrict__ d_abort_flag,
    uint32_t* __restrict__ d_timed_out,
    uint64_t max_spin_cycles) {
  const int bid = blockIdx.x;
  __shared__ uint32_t s_epoch;
  __shared__ int s_aborted;
  if (threadIdx.x == 0) {
    uint32_t ep = d_block_epochs[bid] + 1u;
    d_block_epochs[bid] = ep;
    s_epoch = ep;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t epoch = s_epoch;
  const uint32_t slot = epoch & 1u;

  uint8_t* my_mb = slot ? my_mb1 : my_mb0;
  const uint8_t* peer_mb = slot ? peer_mb1 : peer_mb0;
  uint32_t* my_flag = (slot ? my_flags1 : my_flags0) + bid * kFlagStrideU32;
  const uint32_t* peer_flag = (slot ? peer_flags1 : peer_flags0) + bid * kFlagStrideU32;

  const size_t total_elems = static_cast<size_t>(num_tokens) * hidden_size;
  const size_t total_vec = total_elems / 8;
  const size_t vec_per_blk = (total_vec + gridDim.x - 1) / gridDim.x;
  const size_t v_start = static_cast<size_t>(bid) * vec_per_blk;
  const size_t v_end = min(v_start + vec_per_blk, total_vec);

  const uint4* in_vec = reinterpret_cast<const uint4*>(d_partial_in);
  uint4* my_vec = reinterpret_cast<uint4*>(my_mb);
  const uint4* peer_vec = reinterpret_cast<const uint4*>(peer_mb);

  #pragma unroll 4
  for (size_t i = v_start + threadIdx.x; i < v_end; i += blockDim.x) {
    my_vec[i] = in_vec[i];
  }
  if (bid == gridDim.x - 1) {
    for (size_t i = total_vec * 8 + threadIdx.x; i < total_elems; i += blockDim.x) {
      reinterpret_cast<uint16_t*>(my_mb)[i] = reinterpret_cast<const uint16_t*>(d_partial_in)[i];
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    st_release_sys_u32(my_flag, epoch);
    if (!spin_wait_epoch(peer_flag, epoch, d_abort_flag, d_timed_out, max_spin_cycles)) {
      s_aborted = 1;
    }
  }
  __syncthreads();
  if (s_aborted) return;

  if ((hidden_size & 7) == 0) {
    const int32_t vec_h = hidden_size >> 3;
    uint4* hc_vec = reinterpret_cast<uint4*>(d_hc_stream_inout);
    #pragma unroll 2
    for (size_t idx = v_start + threadIdx.x; idx < v_end; idx += blockDim.x) {
      const int32_t t = static_cast<int32_t>(idx / vec_h);
      const int32_t vd = static_cast<int32_t>(idx % vec_h);

      uint4 lv = in_vec[idx];
      uint4 pv = ld_cv_u4(&peer_vec[idx]);
      const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
      const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);

      float y_f[8];
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 fl = __bfloat1622float2(l2[k]);
        float2 fp = __bfloat1622float2(p2[k]);
        __nv_bfloat162 s2 = __floats2bfloat162_rn(fl.x + fp.x, fl.y + fp.y);
        float2 fs = __bfloat1622float2(s2);
        y_f[2 * k] = fs.x;
        y_f[2 * k + 1] = fs.y;
      }

      const size_t hc_tok_base = static_cast<size_t>(t) * hc_count * vec_h;
      for (int32_t s = 0; s < hc_count; ++s) {
        const float w = d_inj_weights[static_cast<size_t>(t) * hc_count + s];
        const size_t hc_idx = hc_tok_base + static_cast<size_t>(s) * vec_h + vd;
        uint4 cur = hc_vec[hc_idx];
        __nv_bfloat162* c2 = reinterpret_cast<__nv_bfloat162*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 fc = __bfloat1622float2(c2[k]);
          c2[k] = __floats2bfloat162_rn(fc.x + y_f[2 * k] * w, fc.y + y_f[2 * k + 1] * w);
        }
        hc_vec[hc_idx] = cur;
      }
    }
  } else {
    const uint16_t* peer_u16 = reinterpret_cast<const uint16_t*>(peer_mb);
    const size_t e_start = v_start * 8;
    const size_t e_end = (bid == gridDim.x - 1) ? total_elems : (v_end * 8);
    for (size_t idx = e_start + threadIdx.x; idx < e_end; idx += blockDim.x) {
      const int32_t t = static_cast<int32_t>(idx / hidden_size);
      const int32_t d = static_cast<int32_t>(idx % hidden_size);
      uint16_t pb = ld_cv_u16(&peer_u16[idx]);
      __nv_bfloat16 pv = *reinterpret_cast<__nv_bfloat16*>(&pb);
      float y = __bfloat162float(__float2bfloat16(__bfloat162float(d_partial_in[idx]) + __bfloat162float(pv)));
      for (int32_t s = 0; s < hc_count; ++s) {
        float w = d_inj_weights[static_cast<size_t>(t) * hc_count + s];
        size_t hc_idx = (static_cast<size_t>(t) * hc_count + s) * hidden_size + d;
        float c = __bfloat162float(d_hc_stream_inout[hc_idx]);
        d_hc_stream_inout[hc_idx] = __float2bfloat16(c + y * w);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4B. FP8-E4M3 (Group-128 FP16 Scale) Quantized Prefill AllReduce + HC-4 Inject
//     100% 128-bit `uint4` coalesced PCIe WC writes & `ld.global.cv.v4.u32` reads!
//     Cuts PCIe Gen4 x8 payload strictly in HALF (8 MB -> 4.06 MB for T=2048)!
//     SYMMETRIC DEQUANT INVARIANT: Both GPU 0 and GPU 1 sum
//       dequant(quant(local)) + dequant(quant(peer))
//     in IEEE-754 FP32 (strictly commutative -> 100% BIT-EXACT identical hc_stream
//     across both GPUs so replicated MoE routers & Indexers NEVER diverge!).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float subgrp8_max_f32(float v) {
  // A partial last tile can contain fewer than four 8-lane groups per warp.
  const uint32_t mask = 0xffu << (threadIdx.x & 24);
  v = fmaxf(v, __shfl_xor_sync(mask, v, 4));
  v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
  v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
  return v;
}

__device__ __forceinline__ uint4 quant16_bf16_to_fp8_u4(
    uint4 v0, uint4 v1, float inv_s) {
  const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
  auto pack4 = [&](const __nv_bfloat162 p0, const __nv_bfloat162 p1) -> uint32_t {
    const float2 f0 = __bfloat1622float2(p0);
    const float2 f1 = __bfloat1622float2(p1);
    const uint32_t q0 = f32_to_fp8_e4m3_u8_comm(f0.x * inv_s);
    const uint32_t q1 = f32_to_fp8_e4m3_u8_comm(f0.y * inv_s);
    const uint32_t q2 = f32_to_fp8_e4m3_u8_comm(f1.x * inv_s);
    const uint32_t q3 = f32_to_fp8_e4m3_u8_comm(f1.y * inv_s);
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  };
  return make_uint4(pack4(b0[0], b0[1]), pack4(b0[2], b0[3]),
                    pack4(b1[0], b1[1]), pack4(b1[2], b1[3]));
}

__device__ __forceinline__ float max16_bf16_u4(uint4 v0, uint4 v1) {
  const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
  float m = 0.0f;
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float2 f0 = __bfloat1622float2(b0[p]);
    const float2 f1 = __bfloat1622float2(b1[p]);
    m = fmaxf(m, fmaxf(fabsf(f0.x), fabsf(f0.y)));
    m = fmaxf(m, fmaxf(fabsf(f1.x), fabsf(f1.y)));
  }
  return m;
}

template <bool kQwen>
__global__ void allreduce_hc_inject_large_fp8_kernel(
    const __nv_bfloat16* __restrict__ d_partial_in,
    const float* __restrict__ d_inj_weights,
    __nv_bfloat16* __restrict__ d_hc_stream_inout,
    int32_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    uint8_t* __restrict__ my_mb0,
    uint8_t* __restrict__ my_mb1,
    const uint8_t* __restrict__ peer_mb0,
    const uint8_t* __restrict__ peer_mb1,
    uint32_t* __restrict__ my_flags0,
    uint32_t* __restrict__ my_flags1,
    const uint32_t* __restrict__ peer_flags0,
    const uint32_t* __restrict__ peer_flags1,
    uint32_t* __restrict__ d_block_epochs,
    const uint32_t* __restrict__ d_abort_flag,
    uint32_t* __restrict__ d_timed_out,
    uint64_t max_spin_cycles, bool skip_fence) {
  if constexpr (kQwen) {
    hidden_size = 2048;
    hc_count = 4;
  }
  const int bid = blockIdx.x;
  __shared__ uint32_t s_epoch;
  __shared__ int s_aborted;
  __shared__ float s_fp8_lut[256];
  __shared__ __align__(16) uint16_t s_tx[kPrefillWindow * 32];
  __shared__ __align__(16) uint16_t s_rx[kPrefillWindow * 32];

  s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32_comm(static_cast<uint8_t>(threadIdx.x));
  if (threadIdx.x == 0) {
    uint32_t ep = d_block_epochs[bid] + 1u;
    d_block_epochs[bid] = ep;
    s_epoch = ep;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t epoch = s_epoch;
  const uint32_t slot = epoch & 1u;

  uint8_t* my_mb = slot ? my_mb1 : my_mb0;
  const uint8_t* peer_mb = slot ? peer_mb1 : peer_mb0;
  uint32_t* my_flag = (slot ? my_flags1 : my_flags0) + bid * kFlagStrideU32;
  const uint32_t* peer_flag = (slot ? peer_flags1 : peer_flags0) + bid * kFlagStrideU32;

  const int32_t groups_per_tok = hidden_size >> 7;  // hidden_size / 128
  const size_t total_groups = static_cast<size_t>(num_tokens) * static_cast<size_t>(groups_per_tok);
  const size_t scale_off = (total_groups * 128ULL + 255ULL) & ~255ULL;

  uint4* my_fp8_u4 = reinterpret_cast<uint4*>(my_mb);
  uint16_t* my_scales_u16 = reinterpret_cast<uint16_t*>(my_mb + scale_off);
  const uint4* peer_fp8_u4 = reinterpret_cast<const uint4*>(peer_mb);
  const uint16_t* peer_scales_u16 = reinterpret_cast<const uint16_t*>(peer_mb + scale_off);

  // Align each CTA's group range to 32-group (4096B FP8 + 64B scale) boundaries for 100% uint4 alignment!
  const size_t total_tiles32 = (total_groups + 31ULL) >> 5;
  const size_t tiles_per_blk = (total_tiles32 + gridDim.x - 1) / gridDim.x;
  const size_t t_start = min(static_cast<size_t>(bid) * tiles_per_blk, total_tiles32);
  const size_t t_end = min(t_start + tiles_per_blk, total_tiles32);

  // 256 threads = 32 sub-groups of 8 lanes; each lane handles 16 elements = 2 uint4 BF16 = 1 uint4 FP8!
  const int32_t sg = threadIdx.x >> 3;  // 0..31 (group offset within 32-group tile)
  const int32_t sl = threadIdx.x & 7;   // 0..7  (16-elem chunk within 128-elem group)
  const uint4* in_u4 = reinterpret_cast<const uint4*>(d_partial_in);

  // Preserve our own payload in shared memory for the return leg.
  __shared__ uint4 local_fp8[kPrefillWindow][256];
  __shared__ float local_sf[kPrefillWindow][256];
  // Send the first window, then issue the next window's writes while
  // previous-window PCIe reads and the local injection are in flight.
  auto send_tile = [&](size_t tile, int local_tile) {
    const size_t g0 = tile << 5;
    const size_t g = g0 + static_cast<size_t>(sg);
    if (g < total_groups) {
      const uint4 v0 = in_u4[g * 16ULL + sl * 2];
      const uint4 v1 = in_u4[g * 16ULL + sl * 2 + 1];
      const float amax = subgrp8_max_f32(max16_bf16_u4(v0, v1));
      const __half sh = __float2half(fmaxf(amax * (1.0f / 448.0f), 1e-7f));
      const float sf = __half2float(sh);
      const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
      if (sl == 0) {
        s_tx[local_tile * 32 + sg] = *reinterpret_cast<const uint16_t*>(&sh);
      }
      const uint4 q = quant16_bf16_to_fp8_u4(v0, v1, inv_s);
      local_fp8[local_tile][threadIdx.x] = q;
      local_sf[local_tile][threadIdx.x] = sf;
      my_fp8_u4[g * 8ULL + sl] = q;
    }
  };
  const size_t u4_h = static_cast<size_t>(hidden_size >> 3);
  uint4* hc_u4 = reinterpret_cast<uint4*>(d_hc_stream_inout);
  for (size_t tile = t_start; tile < min(t_start + kPrefillWindow, t_end); ++tile) {
    send_tile(tile, tile - t_start);
  }

  // Idle CTAs participate in the first handshake too. Epoch counters
  // stay in lockstep even when consecutive launches have different shapes.
  size_t start = t_start;
  int window = 0;
  do {
    const size_t stop = min(start + kPrefillWindow, t_end);
    const size_t base = start << 5;
    const int count = static_cast<int>(min(stop << 5, total_groups) - min(base, total_groups));
    __syncthreads();
    if (threadIdx.x < (count >> 3)) {
      reinterpret_cast<uint4*>(my_scales_u16 + base)[threadIdx.x] =
          reinterpret_cast<const uint4*>(s_tx)[threadIdx.x];
    }
    if (threadIdx.x < (count & 7)) {
      const int tail = (count & ~7) + threadIdx.x;
      my_scales_u16[base + tail] = s_tx[tail];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      // The CTA barrier orders the payload and scales before the
      // system release. Retain the explicit fence for forced-fence runs.
      publish_epoch_sys(my_flag + window, epoch, skip_fence);
      if (!spin_wait_epoch(peer_flag + window, epoch, d_abort_flag, d_timed_out, max_spin_cycles)) {
        s_aborted = 1;
      }
    }
    __syncthreads();
    if (s_aborted) return;
    auto read_peer = [&](size_t tile) {
      const size_t g = (tile << 5) + sg;
      return tile < stop && g < total_groups
                 ? ld_cv_u4(&peer_fp8_u4[g * 8ULL + sl])
                 : make_uint4(0, 0, 0, 0);
    };
    uint4 pending = read_peer(start);
    if (threadIdx.x < (count >> 3)) {
      reinterpret_cast<uint4*>(s_rx)[threadIdx.x] =
          ld_cv_u4(reinterpret_cast<const uint4*>(peer_scales_u16 + base) + threadIdx.x);
    }
    if (threadIdx.x < (count & 7)) {
      const int tail = (count & ~7) + threadIdx.x;
      s_rx[tail] = ld_cv_u16(&peer_scales_u16[base + tail]);
    }
    __syncthreads();
    for (size_t tile = start; tile < stop; ++tile) {
      const int local_tile = static_cast<int>(tile - start);
      const uint4 peer_q = pending;
      pending = read_peer(tile + 1);
      const size_t g = (tile << 5) + sg;
      if (g < total_groups) {
        const uint16_t p_sc_u16 = s_rx[local_tile * 32 + sg];
        const float peer_sf = __half2float(*reinterpret_cast<const __half*>(&p_sc_u16));

        const float my_sf = local_sf[local_tile][threadIdx.x];
        const uint4 my_q = local_fp8[local_tile][threadIdx.x];
        if (tile + kPrefillWindow < t_end) send_tile(tile + kPrefillWindow, local_tile);

        auto sum4_to_bf16x4 = [&](uint32_t mq, uint32_t pq, __nv_bfloat162& out0, __nv_bfloat162& out1) {
          const float a0 = s_fp8_lut[mq & 0xffu] * my_sf + s_fp8_lut[pq & 0xffu] * peer_sf;
          const float a1 = s_fp8_lut[(mq >> 8) & 0xffu] * my_sf + s_fp8_lut[(pq >> 8) & 0xffu] * peer_sf;
          const float a2 = s_fp8_lut[(mq >> 16) & 0xffu] * my_sf + s_fp8_lut[(pq >> 16) & 0xffu] * peer_sf;
          const float a3 = s_fp8_lut[(mq >> 24) & 0xffu] * my_sf + s_fp8_lut[(pq >> 24) & 0xffu] * peer_sf;
          out0 = __floats2bfloat162_rn(a0, a1);
          out1 = __floats2bfloat162_rn(a2, a3);
        };

        __nv_bfloat162 s0[4], s1[4];
        sum4_to_bf16x4(my_q.x, peer_q.x, s0[0], s0[1]);
        sum4_to_bf16x4(my_q.y, peer_q.y, s0[2], s0[3]);
        sum4_to_bf16x4(my_q.z, peer_q.z, s1[0], s1[1]);
        sum4_to_bf16x4(my_q.w, peer_q.w, s1[2], s1[3]);

        const int32_t t = static_cast<int32_t>(g / static_cast<size_t>(groups_per_tok));
        const int32_t g_in_t = static_cast<int32_t>(g % static_cast<size_t>(groups_per_tok));
        const size_t u4_col0 = static_cast<size_t>(g_in_t) * 16ULL + static_cast<size_t>(sl) * 2ULL;
        const size_t hc_tok_base = static_cast<size_t>(t) * static_cast<size_t>(hc_count) * u4_h;

        #pragma unroll 4
        for (int32_t s = 0; s < hc_count; ++s) {
          const float w = __ldg(&d_inj_weights[static_cast<size_t>(t) * hc_count + s]);
          const size_t idx0 = hc_tok_base + static_cast<size_t>(s) * u4_h + u4_col0;
          uint4 c0 = hc_u4[idx0];
          uint4 c1 = hc_u4[idx0 + 1];
          __nv_bfloat162* c0_2 = reinterpret_cast<__nv_bfloat162*>(&c0);
          __nv_bfloat162* c1_2 = reinterpret_cast<__nv_bfloat162*>(&c1);
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 fc0 = __bfloat1622float2(c0_2[p]);
            const float2 fs0 = __bfloat1622float2(s0[p]);
            c0_2[p] = __floats2bfloat162_rn(fc0.x + fs0.x * w, fc0.y + fs0.y * w);
            const float2 fc1 = __bfloat1622float2(c1_2[p]);
            const float2 fs1 = __bfloat1622float2(s1[p]);
            c1_2[p] = __floats2bfloat162_rn(fc1.x + fs1.x * w, fc1.y + fs1.y * w);
          }
          hc_u4[idx0] = c0;
          hc_u4[idx0 + 1] = c1;
        }
      }
    }
    start = stop;
    ++window;
  } while (start < t_end);
}

// ---------------------------------------------------------------------------
// 4C. Phase 3C: Fused FP8-E4M3 Prefill AllReduce + HC-4 Inject + GroupedRMSNorm_1p
//     + Per-K128/K64 INT8 (or FP16) h_norm Quant + Next Sublayer inj_weights!
//     Eliminates 79x 33.55 MB = 2.65 GB redundant d_hc HBM re-reads + 79 launches!
//     Preserves exact kPrefillWindow PCIe overlap, exact GPU0==GPU1 symmetry, and
//     exact FP32 RMSNorm + inj_weights math (safe for in-place prev_inj == next_inj!).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float subgrp4_max_f32(float v) {
  const uint32_t mask = 0xfu << (threadIdx.x & 28);
  v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
  v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
  return v;
}

__device__ __forceinline__ float comm_warp_reduce_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ uint32_t comm_pack4_s8(int32_t a, int32_t b, int32_t c, int32_t d) {
  return (static_cast<uint32_t>(a) & 0xffu) |
         ((static_cast<uint32_t>(b) & 0xffu) << 8) |
         ((static_cast<uint32_t>(c) & 0xffu) << 16) |
         ((static_cast<uint32_t>(d) & 0xffu) << 24);
}

template <bool kMarlinPerm>
__device__ __forceinline__ uint4 comm_quant16_f32_to_u4(const float (&vals)[16], float inv_scale) {
  int32_t q[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    q[i] = __float2int_rn(fminf(fmaxf(vals[i] * inv_scale, -127.0f), 127.0f));
  }
  if constexpr (kMarlinPerm) {
    return make_uint4(
        comm_pack4_s8(q[0], q[8], q[1], q[9]),
        comm_pack4_s8(q[2], q[10], q[3], q[11]),
        comm_pack4_s8(q[4], q[12], q[5], q[13]),
        comm_pack4_s8(q[6], q[14], q[7], q[15]));
  } else {
    return make_uint4(
        comm_pack4_s8(q[0], q[1], q[2], q[3]),
        comm_pack4_s8(q[4], q[5], q[6], q[7]),
        comm_pack4_s8(q[8], q[9], q[10], q[11]),
        comm_pack4_s8(q[12], q[13], q[14], q[15]));
  }
}

// kHNormMode: 0 = FP16 [T, 8192]
//             1 = W8A8-g128 standard INT8 [T, 8192] + FP32 scales [64, T]
//             2 = W4A8-g64 Marlin-K-perm INT8 [T, 8192] + FP32 scales [128, T]
template <int kHNormMode, bool kNormFp32, bool kNextInjFp32>
__global__ void allreduce_hc_inject_norm_quant_large_fp8_kernel(
    const __nv_bfloat16* __restrict__ d_partial_in,
    const float* __restrict__ d_prev_inj_weights,
    __nv_bfloat16* __restrict__ d_hc_stream_inout,
    const void* __restrict__ d_hc_norm_w,          // [8192] BF16 or FP32
    const __nv_bfloat16* __restrict__ d_next_inj_w,// optional [4, 8192] BF16
    void* __restrict__ d_h_norm_out,               // [T, 8192] (__half if mode 0 else int8_t)
    float* __restrict__ d_h_norm_scales_out,       // [64 or 128, T] FP32 (mode 1 or 2)
    void* __restrict__ d_next_inj_out,             // optional [T, 4] FP32 or BF16
    float rms_eps,
    int32_t num_tokens,
    uint8_t* __restrict__ my_mb0,
    uint8_t* __restrict__ my_mb1,
    const uint8_t* __restrict__ peer_mb0,
    const uint8_t* __restrict__ peer_mb1,
    uint32_t* __restrict__ my_flags0,
    uint32_t* __restrict__ my_flags1,
    const uint32_t* __restrict__ peer_flags0,
    const uint32_t* __restrict__ peer_flags1,
    uint32_t* __restrict__ d_block_epochs,
    const uint32_t* __restrict__ d_abort_flag,
    uint32_t* __restrict__ d_timed_out,
    uint64_t max_spin_cycles,
    bool skip_fence) {
  constexpr int32_t kH = 2048;
  constexpr int32_t kHcCount = 4;
  constexpr int32_t kHcDim = 8192;
  constexpr int32_t kGroupsPerTok = 16;  // 2048 / 128

  const int bid = blockIdx.x;
  __shared__ uint32_t s_epoch;
  __shared__ int s_aborted;
  __shared__ float s_fp8_lut[256];
  __shared__ __align__(16) uint16_t s_tx[kPrefillWindow * 32];
  __shared__ __align__(16) uint16_t s_rx[kPrefillWindow * 32];
  __shared__ float s_wsum[2][4];
  __shared__ float s_idot[2][4][4];

  s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32_comm(static_cast<uint8_t>(threadIdx.x));
  if (threadIdx.x == 0) {
    uint32_t ep = d_block_epochs[bid] + 1u;
    d_block_epochs[bid] = ep;
    s_epoch = ep;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t epoch = s_epoch;
  const uint32_t slot = epoch & 1u;

  uint8_t* my_mb = slot ? my_mb1 : my_mb0;
  const uint8_t* peer_mb = slot ? peer_mb1 : peer_mb0;
  uint32_t* my_flag = (slot ? my_flags1 : my_flags0) + bid * kFlagStrideU32;
  const uint32_t* peer_flag = (slot ? peer_flags1 : peer_flags0) + bid * kFlagStrideU32;

  const size_t total_groups = static_cast<size_t>(num_tokens) * static_cast<size_t>(kGroupsPerTok);
  const size_t scale_off = (total_groups * 128ULL + 255ULL) & ~255ULL;

  uint4* my_fp8_u4 = reinterpret_cast<uint4*>(my_mb);
  uint16_t* my_scales_u16 = reinterpret_cast<uint16_t*>(my_mb + scale_off);
  const uint4* peer_fp8_u4 = reinterpret_cast<const uint4*>(peer_mb);
  const uint16_t* peer_scales_u16 = reinterpret_cast<const uint16_t*>(peer_mb + scale_off);

  // Each 32-group tile covers EXACTLY 2 complete 2048-dim tokens (tok_slot 0 in warps 0..3, 1 in warps 4..7)!
  const size_t total_tiles32 = (total_groups + 31ULL) >> 5;
  const size_t tiles_per_blk = (total_tiles32 + gridDim.x - 1) / gridDim.x;
  const size_t t_start = min(static_cast<size_t>(bid) * tiles_per_blk, total_tiles32);
  const size_t t_end = min(t_start + tiles_per_blk, total_tiles32);

  const int32_t sg = threadIdx.x >> 3;        // 0..31
  const int32_t sl = threadIdx.x & 7;         // 0..7 (16 elems/lane)
  const int32_t tok_slot = sg >> 4;           // 0..1 (2 complete tokens per tile!)
  const int32_t g_in_s = sg & 15;             // 0..15 (128-elem group within 2048!)
  const int32_t twid = (threadIdx.x >> 5) & 3;// 0..3 (4 warps per token)
  const int32_t lane = threadIdx.x & 31;
  const uint4* in_u4 = reinterpret_cast<const uint4*>(d_partial_in);

  __shared__ uint4 local_fp8[kPrefillWindow][256];
  __shared__ float local_sf[kPrefillWindow][256];

  auto send_tile = [&](size_t tile, int local_tile) {
    const size_t g = (tile << 5) + static_cast<size_t>(sg);
    if (g < total_groups) {
      const uint4 v0 = in_u4[g * 16ULL + sl * 2];
      const uint4 v1 = in_u4[g * 16ULL + sl * 2 + 1];
      const float amax = subgrp8_max_f32(max16_bf16_u4(v0, v1));
      const __half sh = __float2half(fmaxf(amax * (1.0f / 448.0f), 1e-7f));
      const float sf = __half2float(sh);
      const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
      if (sl == 0) {
        s_tx[local_tile * 32 + sg] = *reinterpret_cast<const uint16_t*>(&sh);
      }
      const uint4 q = quant16_bf16_to_fp8_u4(v0, v1, inv_s);
      local_fp8[local_tile][threadIdx.x] = q;
      local_sf[local_tile][threadIdx.x] = sf;
      my_fp8_u4[g * 8ULL + sl] = q;
    }
  };

  constexpr size_t kU4H = kH >> 3;  // 256 uint4s per 2048-dim stream
  uint4* hc_u4 = reinterpret_cast<uint4*>(d_hc_stream_inout);
  const bool do_next_inj = (d_next_inj_w != nullptr && d_next_inj_out != nullptr);

  for (size_t tile = t_start; tile < min(t_start + kPrefillWindow, t_end); ++tile) {
    send_tile(tile, static_cast<int>(tile - t_start));
  }

  size_t start = t_start;
  int window = 0;
  do {
    const size_t stop = min(start + kPrefillWindow, t_end);
    const size_t base = start << 5;
    const int count = static_cast<int>(min(stop << 5, total_groups) - min(base, total_groups));
    __syncthreads();
    if (threadIdx.x < (count >> 3)) {
      reinterpret_cast<uint4*>(my_scales_u16 + base)[threadIdx.x] =
          reinterpret_cast<const uint4*>(s_tx)[threadIdx.x];
    }
    if (threadIdx.x < (count & 7)) {
      const int tail = (count & ~7) + threadIdx.x;
      my_scales_u16[base + tail] = s_tx[tail];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      publish_epoch_sys(my_flag + window, epoch, skip_fence);
      if (!spin_wait_epoch(peer_flag + window, epoch, d_abort_flag, d_timed_out, max_spin_cycles)) {
        s_aborted = 1;
      }
    }
    __syncthreads();
    if (s_aborted) return;

    auto read_peer = [&](size_t tile) {
      const size_t g = (tile << 5) + sg;
      return tile < stop && g < total_groups
                 ? ld_cv_u4(&peer_fp8_u4[g * 8ULL + sl])
                 : make_uint4(0, 0, 0, 0);
    };
    uint4 pending = read_peer(start);
    if (threadIdx.x < (count >> 3)) {
      reinterpret_cast<uint4*>(s_rx)[threadIdx.x] =
          ld_cv_u4(reinterpret_cast<const uint4*>(peer_scales_u16 + base) + threadIdx.x);
    }
    if (threadIdx.x < (count & 7)) {
      const int tail = (count & ~7) + threadIdx.x;
      s_rx[tail] = ld_cv_u16(&peer_scales_u16[base + tail]);
    }
    __syncthreads();

    for (size_t tile = start; tile < stop; ++tile) {
      const int local_tile = static_cast<int>(tile - start);
      const uint4 peer_q = pending;
      pending = read_peer(tile + 1);

      const int32_t t = static_cast<int32_t>((tile << 1) + tok_slot);
      const bool valid = (t < num_tokens);

      __nv_bfloat162 s0[4], s1[4];
      float prev_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (valid) {
        const uint16_t p_sc_u16 = s_rx[local_tile * 32 + sg];
        const float peer_sf = __half2float(*reinterpret_cast<const __half*>(&p_sc_u16));
        const float my_sf = local_sf[local_tile][threadIdx.x];
        const uint4 my_q = local_fp8[local_tile][threadIdx.x];
        if (tile + kPrefillWindow < t_end) send_tile(tile + kPrefillWindow, local_tile);

        auto sum4_to_bf16x4 = [&](uint32_t mq, uint32_t pq, __nv_bfloat162& out0, __nv_bfloat162& out1) {
          const float a0 = s_fp8_lut[mq & 0xffu] * my_sf + s_fp8_lut[pq & 0xffu] * peer_sf;
          const float a1 = s_fp8_lut[(mq >> 8) & 0xffu] * my_sf + s_fp8_lut[(pq >> 8) & 0xffu] * peer_sf;
          const float a2 = s_fp8_lut[(mq >> 16) & 0xffu] * my_sf + s_fp8_lut[(pq >> 16) & 0xffu] * peer_sf;
          const float a3 = s_fp8_lut[(mq >> 24) & 0xffu] * my_sf + s_fp8_lut[(pq >> 24) & 0xffu] * peer_sf;
          out0 = __floats2bfloat162_rn(a0, a1);
          out1 = __floats2bfloat162_rn(a2, a3);
        };
        sum4_to_bf16x4(my_q.x, peer_q.x, s0[0], s0[1]);
        sum4_to_bf16x4(my_q.y, peer_q.y, s0[2], s0[3]);
        sum4_to_bf16x4(my_q.z, peer_q.z, s1[0], s1[1]);
        sum4_to_bf16x4(my_q.w, peer_q.w, s1[2], s1[3]);

        // Load ALL 4 prev_inj_weights before writing next_inj_out (100% safe for in-place aliasing!)
        #pragma unroll
        for (int s = 0; s < kHcCount; ++s) {
          prev_w[s] = __ldg(&d_prev_inj_weights[static_cast<size_t>(t) * kHcCount + s]);
        }
      }

      const size_t u4_col0 = static_cast<size_t>(g_in_s) * 16ULL + static_cast<size_t>(sl) * 2ULL;
      const int32_t elem_col0 = g_in_s * 128 + sl * 16;
      const size_t hc_tok_base = static_cast<size_t>(t) * static_cast<size_t>(kHcCount) * kU4H;

      float next_dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

      #pragma unroll 4
      for (int32_t s = 0; s < kHcCount; ++s) {
        float hc_new_f[16];
        float sum_sq = 0.0f;
        if (valid) {
          const float w = prev_w[s];
          const size_t idx0 = hc_tok_base + static_cast<size_t>(s) * kU4H + u4_col0;
          uint4 c0 = hc_u4[idx0];
          uint4 c1 = hc_u4[idx0 + 1];
          __nv_bfloat162* c0_2 = reinterpret_cast<__nv_bfloat162*>(&c0);
          __nv_bfloat162* c1_2 = reinterpret_cast<__nv_bfloat162*>(&c1);
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 fc0 = __bfloat1622float2(c0_2[p]);
            const float2 fs0 = __bfloat1622float2(s0[p]);
            c0_2[p] = __floats2bfloat162_rn(fc0.x + fs0.x * w, fc0.y + fs0.y * w);
            const float2 fc1 = __bfloat1622float2(c1_2[p]);
            const float2 fs1 = __bfloat1622float2(s1[p]);
            c1_2[p] = __floats2bfloat162_rn(fc1.x + fs1.x * w, fc1.y + fs1.y * w);
          }
          // Store exact updated BF16 HC stream back to d_hc_stream_inout
          hc_u4[idx0] = c0;
          hc_u4[idx0 + 1] = c1;

          // Re-extract BF16-rounded values directly from registers (ZERO HBM re-read!)
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 fn0 = __bfloat1622float2(c0_2[p]);
            const float2 fn1 = __bfloat1622float2(c1_2[p]);
            hc_new_f[2 * p]     = fn0.x; hc_new_f[2 * p + 1] = fn0.y;
            hc_new_f[8 + 2 * p] = fn1.x; hc_new_f[9 + 2 * p] = fn1.y;
            sum_sq += fn0.x * fn0.x + fn0.y * fn0.y + fn1.x * fn1.x + fn1.y * fn1.y;
          }
        }
        sum_sq = comm_warp_reduce_sum(sum_sq);
        if (lane == 0) s_wsum[tok_slot][twid] = sum_sq;
        __syncthreads();

        if (valid) {
          const float total_sq = s_wsum[tok_slot][0] + s_wsum[tok_slot][1] +
                                 s_wsum[tok_slot][2] + s_wsum[tok_slot][3];
          const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(kH)) + rms_eps);
          const int32_t d_off = s * kH + elem_col0;

          float yf[16];
          uint4 y_bf0, y_bf1;
          __nv_bfloat162* yb0 = reinterpret_cast<__nv_bfloat162*>(&y_bf0);
          __nv_bfloat162* yb1 = reinterpret_cast<__nv_bfloat162*>(&y_bf1);

          if constexpr (!kNormFp32) {
            const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(d_hc_norm_w) + d_off));
            const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(d_hc_norm_w) + d_off + 8));
            const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
            const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float2 fw0 = __bfloat1622float2(wb0[p]);
              const float2 fw1 = __bfloat1622float2(wb1[p]);
              yf[2 * p]     = hc_new_f[2 * p]     * inv_rms * (1.0f + fw0.x);
              yf[2 * p + 1] = hc_new_f[2 * p + 1] * inv_rms * (1.0f + fw0.y);
              yf[8 + 2 * p] = hc_new_f[8 + 2 * p] * inv_rms * (1.0f + fw1.x);
              yf[9 + 2 * p] = hc_new_f[9 + 2 * p] * inv_rms * (1.0f + fw1.y);
              yb0[p] = __floats2bfloat162_rn(yf[2 * p], yf[2 * p + 1]);
              yb1[p] = __floats2bfloat162_rn(yf[8 + 2 * p], yf[9 + 2 * p]);
            }
          } else {
            const float* wf = reinterpret_cast<const float*>(d_hc_norm_w) + d_off;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              yf[2 * p]     = hc_new_f[2 * p]     * inv_rms * (1.0f + __ldg(&wf[2 * p]));
              yf[2 * p + 1] = hc_new_f[2 * p + 1] * inv_rms * (1.0f + __ldg(&wf[2 * p + 1]));
              yf[8 + 2 * p] = hc_new_f[8 + 2 * p] * inv_rms * (1.0f + __ldg(&wf[8 + 2 * p]));
              yf[9 + 2 * p] = hc_new_f[9 + 2 * p] * inv_rms * (1.0f + __ldg(&wf[9 + 2 * p]));
              yb0[p] = __floats2bfloat162_rn(yf[2 * p], yf[2 * p + 1]);
              yb1[p] = __floats2bfloat162_rn(yf[8 + 2 * p], yf[9 + 2 * p]);
            }
          }

          // Emit normalized stream directly into h_norm (FP16 or W8A8/W4A8 INT8!)
          if constexpr (kHNormMode == 0) {
            uint4 ho0, ho1;
            __half2* h2_0 = reinterpret_cast<__half2*>(&ho0);
            __half2* h2_1 = reinterpret_cast<__half2*>(&ho1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              h2_0[p] = __floats2half2_rn(yf[2 * p], yf[2 * p + 1]);
              h2_1[p] = __floats2half2_rn(yf[8 + 2 * p], yf[9 + 2 * p]);
            }
            uint4* dst = reinterpret_cast<uint4*>(
                reinterpret_cast<__half*>(d_h_norm_out) + static_cast<size_t>(t) * kHcDim + d_off);
            dst[0] = ho0;
            dst[1] = ho1;
          } else if constexpr (kHNormMode == 1) {
            float lmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) lmax = fmaxf(lmax, fabsf(yf[i]));
            const float amax = subgrp8_max_f32(lmax);
            const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-7f);
            const float inv_sc = (amax > 1e-12f) ? (1.0f / sc) : 0.0f;
            *reinterpret_cast<uint4*>(
                reinterpret_cast<int8_t*>(d_h_norm_out) + static_cast<size_t>(t) * kHcDim + d_off) =
                comm_quant16_f32_to_u4<false>(yf, inv_sc);
            if (sl == 0) {
              const int32_t g_idx = s * 16 + g_in_s;
              d_h_norm_scales_out[static_cast<size_t>(g_idx) * num_tokens + t] = sc;
            }
          } else {
            float lmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) lmax = fmaxf(lmax, fabsf(yf[i]));
            const float amax = subgrp4_max_f32(lmax);
            const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-7f);
            const float inv_sc = (amax > 1e-12f) ? (1.0f / sc) : 0.0f;
            *reinterpret_cast<uint4*>(
                reinterpret_cast<int8_t*>(d_h_norm_out) + static_cast<size_t>(t) * kHcDim + d_off) =
                comm_quant16_f32_to_u4<true>(yf, inv_sc);
            if ((sl & 3) == 0) {
              const int32_t g_idx = s * 32 + g_in_s * 2 + (sl >> 2);
              d_h_norm_scales_out[static_cast<size_t>(g_idx) * num_tokens + t] = sc;
            }
          }

          // Accumulate next sublayer block_inject_weight[0..3, 8192] dot products in FP32
          if (do_next_inj) {
            #pragma unroll 4
            for (int ns = 0; ns < 4; ++ns) {
              const uint4* nw_u4 = reinterpret_cast<const uint4*>(
                  d_next_inj_w + static_cast<size_t>(ns) * kHcDim + d_off);
              const uint4 nw0 = __ldg(&nw_u4[0]);
              const uint4 nw1 = __ldg(&nw_u4[1]);
              const __nv_bfloat162* nb0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
              const __nv_bfloat162* nb1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
              #pragma unroll
              for (int p = 0; p < 4; ++p) {
                const float2 fy0 = __bfloat1622float2(yb0[p]);
                const float2 fn0 = __bfloat1622float2(nb0[p]);
                const float2 fy1 = __bfloat1622float2(yb1[p]);
                const float2 fn1 = __bfloat1622float2(nb1[p]);
                next_dot[ns] += fy0.x * fn0.x + fy0.y * fn0.y + fy1.x * fn1.x + fy1.y * fn1.y;
              }
            }
          }
        }
        __syncthreads();
      }

      if (do_next_inj) {
        #pragma unroll 4
        for (int ns = 0; ns < 4; ++ns) {
          const float wd = comm_warp_reduce_sum(next_dot[ns]);
          if (lane == 0) s_idot[tok_slot][ns][twid] = wd;
        }
        __syncthreads();
        if (valid && twid == 0 && lane < 4) {
          const float tot = s_idot[tok_slot][lane][0] + s_idot[tok_slot][lane][1] +
                            s_idot[tok_slot][lane][2] + s_idot[tok_slot][lane][3];
          const float val = 2.0f * comm_sigmoid_f32(tot * 0.25f);
          const size_t idx = static_cast<size_t>(t) * kHcCount + lane;
          if constexpr (kNextInjFp32) {
            reinterpret_cast<float*>(d_next_inj_out)[idx] = val;
          } else {
            reinterpret_cast<__nv_bfloat16*>(d_next_inj_out)[idx] = __float2bfloat16(val);
          }
        }
        __syncthreads();
      }
    }
    start = stop;
    ++window;
  } while (start < t_end);
}

// ---------------------------------------------------------------------------
// 5. AllGather BF16 (Small & Large)
//    rank 0 writes [0 .. local_n), rank 1 writes [local_n .. 2*local_n)
// ---------------------------------------------------------------------------
__global__ void allgather_small_bf16_kernel(
    int rank,
    const __nv_bfloat16* __restrict__ d_local_in,
    __nv_bfloat16* __restrict__ d_gathered_out,
    size_t local_num_elements,
    uint8_t* __restrict__ my_mb0,
    uint8_t* __restrict__ my_mb1,
    const uint8_t* __restrict__ peer_mb0,
    const uint8_t* __restrict__ peer_mb1,
    uint32_t* __restrict__ my_flag0,
    uint32_t* __restrict__ my_flag1,
    const uint32_t* __restrict__ peer_flag0,
    const uint32_t* __restrict__ peer_flag1,
    uint32_t* __restrict__ d_epoch,
    const uint32_t* __restrict__ d_abort_flag,
    uint32_t* __restrict__ d_timed_out,
    uint64_t max_spin_cycles) {
  __shared__ uint32_t s_epoch;
  __shared__ int s_aborted;
  if (threadIdx.x == 0) {
    uint32_t ep = (*d_epoch) + 1u;
    *d_epoch = ep;
    s_epoch = ep;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t epoch = s_epoch;
  const uint32_t slot = epoch & 1u;

  uint8_t* my_mb = slot ? my_mb1 : my_mb0;
  const uint8_t* peer_mb = slot ? peer_mb1 : peer_mb0;
  uint32_t* my_flag = slot ? my_flag1 : my_flag0;
  const uint32_t* peer_flag = slot ? peer_flag1 : peer_flag0;

  __nv_bfloat16* my_dst = d_gathered_out + (rank == 0 ? 0 : local_num_elements);
  __nv_bfloat16* peer_dst = d_gathered_out + (rank == 0 ? local_num_elements : 0);

  const size_t vec_n = local_num_elements / 8;
  const uint4* in_vec = reinterpret_cast<const uint4*>(d_local_in);
  uint4* my_mb_vec = reinterpret_cast<uint4*>(my_mb);
  uint4* my_dst_vec = reinterpret_cast<uint4*>(my_dst);

  for (size_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
    uint4 v = in_vec[i];
    my_mb_vec[i] = v;
    my_dst_vec[i] = v;
  }
  for (size_t i = vec_n * 8 + threadIdx.x; i < local_num_elements; i += blockDim.x) {
    uint16_t v = reinterpret_cast<const uint16_t*>(d_local_in)[i];
    reinterpret_cast<uint16_t*>(my_mb)[i] = v;
    reinterpret_cast<uint16_t*>(my_dst)[i] = v;
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    st_release_sys_u32(my_flag, epoch);
    if (!spin_wait_epoch(peer_flag, epoch, d_abort_flag, d_timed_out, max_spin_cycles)) {
      s_aborted = 1;
    }
  }
  __syncthreads();
  if (s_aborted) return;

  const uint4* peer_mb_vec = reinterpret_cast<const uint4*>(peer_mb);
  uint4* peer_dst_vec = reinterpret_cast<uint4*>(peer_dst);
  for (size_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
    peer_dst_vec[i] = ld_cv_u4(&peer_mb_vec[i]);
  }
  for (size_t i = vec_n * 8 + threadIdx.x; i < local_num_elements; i += blockDim.x) {
    reinterpret_cast<uint16_t*>(peer_dst)[i] =
        ld_cv_u16(&reinterpret_cast<const uint16_t*>(peer_mb)[i]);
  }
}

__global__ void allgather_large_bf16_kernel(
    int rank, bool rank0_only,
    const __nv_bfloat16* __restrict__ d_local_in,
    __nv_bfloat16* __restrict__ d_gathered_out,
    size_t local_num_elements,
    uint8_t* __restrict__ my_mb0,
    uint8_t* __restrict__ my_mb1,
    const uint8_t* __restrict__ peer_mb0,
    const uint8_t* __restrict__ peer_mb1,
    uint32_t* __restrict__ my_flags0,
    uint32_t* __restrict__ my_flags1,
    const uint32_t* __restrict__ peer_flags0,
    const uint32_t* __restrict__ peer_flags1,
    uint32_t* __restrict__ d_block_epochs,
    const uint32_t* __restrict__ d_abort_flag,
    uint32_t* __restrict__ d_timed_out,
    uint64_t max_spin_cycles) {
  const int bid = blockIdx.x;
  __shared__ uint32_t s_epoch;
  __shared__ int s_aborted;
  if (threadIdx.x == 0) {
    uint32_t ep = d_block_epochs[bid] + 1u;
    d_block_epochs[bid] = ep;
    s_epoch = ep;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t epoch = s_epoch;
  const uint32_t slot = epoch & 1u;

  uint8_t* my_mb = slot ? my_mb1 : my_mb0;
  const uint8_t* peer_mb = slot ? peer_mb1 : peer_mb0;
  uint32_t* my_flag = (slot ? my_flags1 : my_flags0) + bid * kFlagStrideU32;
  const uint32_t* peer_flag = (slot ? peer_flags1 : peer_flags0) + bid * kFlagStrideU32;

  __nv_bfloat16* my_dst = d_gathered_out + (rank == 0 ? 0 : local_num_elements);
  __nv_bfloat16* peer_dst = d_gathered_out + (rank == 0 ? local_num_elements : 0);

  const size_t total_vec = local_num_elements / 8;
  const size_t vec_per_blk = (total_vec + gridDim.x - 1) / gridDim.x;
  const size_t v_start = static_cast<size_t>(bid) * vec_per_blk;
  const size_t v_end = min(v_start + vec_per_blk, total_vec);

  const uint4* in_vec = reinterpret_cast<const uint4*>(d_local_in);
  uint4* my_mb_vec = reinterpret_cast<uint4*>(my_mb);
  uint4* my_dst_vec = reinterpret_cast<uint4*>(my_dst);

  for (size_t i = v_start + threadIdx.x; i < v_end; i += blockDim.x) {
    uint4 v = in_vec[i];
    if (!rank0_only || rank == 1) my_mb_vec[i] = v;
    if (!rank0_only || rank == 0) my_dst_vec[i] = v;
  }
  if (bid == gridDim.x - 1) {
    for (size_t i = total_vec * 8 + threadIdx.x; i < local_num_elements; i += blockDim.x) {
      uint16_t v = reinterpret_cast<const uint16_t*>(d_local_in)[i];
      if (!rank0_only || rank == 1) reinterpret_cast<uint16_t*>(my_mb)[i] = v;
      if (!rank0_only || rank == 0) reinterpret_cast<uint16_t*>(my_dst)[i] = v;
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    st_release_sys_u32(my_flag, epoch);
    if (!spin_wait_epoch(peer_flag, epoch, d_abort_flag, d_timed_out, max_spin_cycles)) {
      s_aborted = 1;
    }
  }
  __syncthreads();
  // Both ranks still participate in every epoch, including flag publication
  // and the peer wait, so the producer cannot lap the double-buffered reader.
  if (s_aborted || (rank0_only && rank == 1)) return;

  const uint4* peer_mb_vec = reinterpret_cast<const uint4*>(peer_mb);
  uint4* peer_dst_vec = reinterpret_cast<uint4*>(peer_dst);
  for (size_t i = v_start + threadIdx.x; i < v_end; i += blockDim.x) {
    peer_dst_vec[i] = ld_cv_u4(&peer_mb_vec[i]);
  }
  if (bid == gridDim.x - 1) {
    for (size_t i = total_vec * 8 + threadIdx.x; i < local_num_elements; i += blockDim.x) {
      reinterpret_cast<uint16_t*>(peer_dst)[i] =
          ld_cv_u16(&reinterpret_cast<const uint16_t*>(peer_mb)[i]);
    }
  }
}

// ---------------------------------------------------------------------------
// 4C. Fused Single-Block AllReduce + HC-4 Inject + GroupedRMSNorm_1p + Next-Inject (T <= 16)
//     Used as Design A / fallback for BF16/non-256 lowrank/non-cooperative launches.
//     Eliminates 1 kernel launch + full d_hc [T, 8192] HBM re-read per transition,
//     and is 100% aliasing-safe when d_prev_inj_weights == d_next_inj_out!
// ---------------------------------------------------------------------------
// Each naturally aligned, system-scope 64-bit load/store to mapped
// memory transfers a complete BF16 pair and its epoch atomically. There
// is no separate flag or payload whose ordering would require a fence.
// The two slots alternate on a dedicated counter, so even at wraparound
// the only stale value in this slot is two epochs behind.
__device__ __forceinline__ void send_hc_word(uint64_t* dst, uint32_t data, uint32_t epoch) {
  const uint64_t word = (static_cast<uint64_t>(epoch) << 32) | data;
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(dst), "l"(word) : "memory");
}

__device__ __forceinline__ uint64_t read_hc_word(const uint64_t* src) {
  uint64_t word;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(word) : "l"(src) : "memory");
  return word;
}

__device__ __forceinline__ uint32_t add_hc_pair(uint32_t a, uint64_t b) {
  const uint32_t packed = static_cast<uint32_t>(b);
  const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
  const float2 y = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed));
  const auto sum = __floats2bfloat162_rn(x.x + y.x, x.y + y.y);
  return *reinterpret_cast<const uint32_t*>(&sum);
}

template <bool kTagged, bool kMulti = false>
__global__ void __launch_bounds__(512) allreduce_hc_inject_norm_inject_small_kernel(
    const __nv_bfloat16* __restrict__ d_partial_in,
    const float* d_prev_inj_weights,
    __nv_bfloat16* __restrict__ d_hc_stream_inout,
    const void* __restrict__ d_hc_norm_w,
    bool norm_w_fp32,
    const __nv_bfloat16* __restrict__ d_next_inj_w,  // optional [4, 8192]
    __nv_bfloat16* __restrict__ d_hnorm_out,         // [T, 8192]
    void* d_next_inj_out,               // optional [T, 4] FP32 or BF16
    bool next_inj_fp32,
    float eps,
    int32_t num_tokens,
    uint8_t* __restrict__ my_mb0,
    uint8_t* __restrict__ my_mb1,
    const uint8_t* __restrict__ peer_mb0,
    const uint8_t* __restrict__ peer_mb1,
    uint32_t* __restrict__ my_flag0,
    uint32_t* __restrict__ my_flag1,
    const uint32_t* __restrict__ peer_flag0,
    const uint32_t* __restrict__ peer_flag1,
    uint32_t* __restrict__ d_epoch,
    const uint32_t* __restrict__ d_abort_flag,
    uint32_t* __restrict__ d_timed_out,
    uint64_t max_spin_cycles,
    uint32_t spin_backoff_ns,
    bool skip_fence,
    const uint8_t* down_weight, const uint8_t* up_weight, int weight_bytes,
    __half* __restrict__ d_hnorm_f16_out = nullptr) {
  if constexpr (kTagged) {
    // Let the PCIe stores from the leading row CTAs leave before fetching
    // packed HC weights into L2 on idle SMs. The next GEMV is independent
    // of cache residency. Keep more of L2 free for multi-row W8 inputs.
    const int rows = kMulti ? num_tokens : 1;
    if (blockIdx.x >= rows) {
      const bool w4 = weight_bytes == (1 << 20);
      const int budget = kMulti && !w4 ? (512 << 10) : (2 << 20);
      __nanosleep(kMulti ? (w4 ? 4000 : 2500) : 1200);
      constexpr int line = kMulti ? 128 : 64;
      const int first = ((blockIdx.x - rows) * blockDim.x + threadIdx.x) * line;
      const int stride = (gridDim.x - rows) * blockDim.x * line;
      for (int i = first; i < budget; i += stride) {
        prefetch_l2_line(i < weight_bytes ? down_weight + i : up_weight + (i - weight_bytes));
      }
      return;
    }
  }
  constexpr int32_t H = 2048;
  constexpr int32_t HC = 4;
  constexpr int kThreads = 512;
  constexpr int kStreamThreads = kThreads / HC;
  constexpr int kStreamWarps = kStreamThreads / 32;
  constexpr int kVectors = 256 / kStreamThreads;
  constexpr int32_t VEC_H = 256;

  static_assert(!kMulti || kTagged);
  const int row = kMulti ? blockIdx.x : 0;
  if constexpr (kMulti) {
    d_partial_in += row * H;
    d_prev_inj_weights += row * HC;
    d_hc_stream_inout += row * HC * H;
    d_hnorm_out += row * HC * H;
    if (d_hnorm_f16_out != nullptr) d_hnorm_f16_out += row * HC * H;
    if (d_next_inj_out) {
      d_next_inj_out = static_cast<uint8_t*>(d_next_inj_out) +
                       row * HC * (next_inj_fp32 ? sizeof(float) : sizeof(__nv_bfloat16));
    }
  }
  __shared__ uint32_t s_epoch;
  __shared__ int s_aborted;
  __shared__ float s_prev_inj[16][4];
  __shared__ alignas(16) __nv_bfloat16 s_y[2048];
  __shared__ float s_wsum[4][8];

  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t s = tid / kStreamThreads;
  const int32_t stid = tid % kStreamThreads;
  const int32_t sw = stid >> 5;
  const bool inject = d_next_inj_w != nullptr && d_next_inj_out != nullptr;
  const int tokens = kTagged ? 1 : num_tokens;
  // Read the local pair in parallel with the epoch and injection weights.
  uint32_t lv0 = 0, lv1 = 0;
  if constexpr (kTagged) {
    lv0 = reinterpret_cast<const uint32_t*>(d_partial_in)[tid];
    lv1 = reinterpret_cast<const uint32_t*>(d_partial_in)[tid + kThreads];
  }
  if (tid == 0) {
    uint32_t ep = d_epoch[kTagged ? 1 + row : 0] + 1u;
    d_epoch[kTagged ? 1 + row : 0] = ep;
    s_epoch = ep;
    s_aborted = 0;
  }
  if (tid < tokens * HC) {
    s_prev_inj[tid >> 2][tid & 3] = d_prev_inj_weights[tid];
  }
  __syncthreads();
  const uint32_t epoch = s_epoch;
  const uint32_t slot = epoch & 1u;

  uint8_t* my_mb = slot ? my_mb1 : my_mb0;
  const uint8_t* peer_mb = slot ? peer_mb1 : peer_mb0;
  uint32_t* my_flag = slot ? my_flag1 : my_flag0;
  const uint32_t* peer_flag = slot ? peer_flag1 : peer_flag0;

  const size_t total_vec = static_cast<size_t>(tokens) * VEC_H;
  const uint4* in_vec = reinterpret_cast<const uint4*>(d_partial_in);
  uint4* my_vec = reinterpret_cast<uint4*>(my_mb);
  const uint4* peer_vec = reinterpret_cast<const uint4*>(peer_mb);

  if constexpr (kTagged) {
    auto* dst = reinterpret_cast<uint64_t*>(my_mb + kSmallMaxBytes + row * kTaggedRowBytes);
    send_hc_word(dst + tid, lv0, epoch);
    send_hc_word(dst + tid + kThreads, lv1, epoch);
  } else {
    for (size_t i = tid; i < total_vec; i += kThreads) my_vec[i] = in_vec[i];
  }
  __syncthreads();

  // All lanes have published both halves. Start the first PCIe read
  // before the independent weight loads, then retry only stale epochs.
  const auto* src = reinterpret_cast<const uint64_t*>(peer_mb + kSmallMaxBytes + row * kTaggedRowBytes);
  uint64_t v0 = 0, v1 = 0;
  if constexpr (kTagged) {
    v0 = read_hc_word(src + tid);
    v1 = read_hc_word(src + tid + kThreads);
  }

  // Each warp owns a fixed part of one HC stream, for both normalization
  // and all four next-injection dots. Issue its independent weight reads
  // before the peer wait, keeping the normalized vector in registers.
  uint4 next_w[kVectors][4], scale[kVectors], current[kVectors];
  #pragma unroll
  for (int it = 0; it < kVectors; ++it) {
    const int vi = s * VEC_H + stid + it * kStreamThreads;
    if constexpr (kTagged) {
      current[it] = reinterpret_cast<const uint4*>(d_hc_stream_inout)[vi];
    }
    if (!norm_w_fp32) scale[it] = __ldg(reinterpret_cast<const uint4*>(d_hc_norm_w) + vi);
    if (inject) {
      #pragma unroll
      for (int row = 0; row < HC; ++row) {
        next_w[it][row] = __ldg(reinterpret_cast<const uint4*>(d_next_inj_w) + row * 1024 + vi);
      }
    }
  }

  if constexpr (kTagged) {
    uint64_t t0 = 0;
    for (unsigned iter = 1;; ++iter) {
      if (uint32_t(v0 >> 32) == epoch && uint32_t(v1 >> 32) == epoch) break;
      if (spin_backoff_ns) __nanosleep(spin_backoff_ns);
      if ((iter & 255u) == 0) {
        if (ld_acquire_sys_u32(d_abort_flag)) {
          atomicExch(&s_aborted, 1);
          break;
        }
        const uint64_t now = clock64();
        if (!t0) t0 = now;
        if (now - t0 >= max_spin_cycles) {
          if (atomicExch(&s_aborted, 1) == 0) st_release_sys_u32(d_timed_out, 1u);
          break;
        }
      }
      v0 = read_hc_word(src + tid);
      v1 = read_hc_word(src + tid + kThreads);
    }
    reinterpret_cast<uint32_t*>(s_y)[tid] = add_hc_pair(lv0, v0);
    reinterpret_cast<uint32_t*>(s_y)[tid + kThreads] = add_hc_pair(lv1, v1);
  } else if (tid == 0) {
    publish_epoch_sys(my_flag, epoch, skip_fence);
    if (!spin_wait_epoch(peer_flag, epoch, d_abort_flag, d_timed_out, max_spin_cycles, spin_backoff_ns)) {
      s_aborted = 1;
    }
  }
  __syncthreads();
  if (s_aborted) return;

  for (int32_t t = 0; t < tokens; ++t) {
    if constexpr (!kTagged) {
      if (tid < VEC_H) {
        const size_t idx = static_cast<size_t>(t) * VEC_H + tid;
        reinterpret_cast<uint4*>(s_y)[tid] = add_bf16x8_u4(in_vec[idx], ld_cv_u4(&peer_vec[idx]));
      }
      __syncthreads();
    }

    // 2. Fused HC-4 inject + write d_hc + keep updated d_hc in registers for GroupedRMSNorm_1p!
    const float w_inj = s_prev_inj[t][s];
    uint4* hc_sv = reinterpret_cast<uint4*>(d_hc_stream_inout + (static_cast<size_t>(t) * HC + s) * H);
    const uint4* y_sv = reinterpret_cast<const uint4*>(s_y);
    uint4 h_upd[kVectors];
    float sq_it[kVectors] = {};
    #pragma unroll
    for (int it = 0; it < kVectors; ++it) {
      const int32_t vi = stid + it * kStreamThreads;
      uint4 cur = kTagged ? current[it] : hc_sv[vi];
      uint4 yv = y_sv[vi];
      __nv_bfloat162* c2 = reinterpret_cast<__nv_bfloat162*>(&cur);
      const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 fc = __bfloat1622float2(c2[p]);
        float2 fy = __bfloat1622float2(y2[p]);
        __nv_bfloat162 u2 = __floats2bfloat162_rn(fc.x + fy.x * w_inj, fc.y + fy.y * w_inj);
        c2[p] = u2;
        float2 fu = __bfloat1622float2(u2);
        sq_it[it] += fu.x * fu.x + fu.y * fu.y;
      }
      hc_sv[vi] = cur;
      h_upd[it] = cur;
    }
    // Match the exact 8-warp reduction order of comm_coop_ar_inject_norm_phase (bit-exact T=1 == T=5!)
    #pragma unroll
    for (int it = 0; it < kVectors; ++it) {
      const float v = warp_sum_f32(sq_it[it]);
      if (lane == 0) s_wsum[s][sw + it * kStreamWarps] = v;
    }
    __syncthreads();
    if (sw == 0) {
      float v = (lane < 8) ? s_wsum[s][lane] : 0.0f;
      v = warp_sum_f32(v);
      if (lane == 0) s_wsum[s][0] = rsqrtf(v * (1.0f / static_cast<float>(H)) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wsum[s][0];

    uint4* ov = reinterpret_cast<uint4*>(d_hnorm_out + (static_cast<size_t>(t) * HC + s) * H);
    uint4* ov_f16 = d_hnorm_f16_out
                        ? reinterpret_cast<uint4*>(d_hnorm_f16_out + (static_cast<size_t>(t) * HC + s) * H)
                        : nullptr;
    __shared__ float s_inj_red[4][4][8];
    const int32_t w_base = s * H;
    #pragma unroll
    for (int it = 0; it < kVectors; ++it) {
      const int32_t vi = stid + it * kStreamThreads;
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&h_upd[it]);
      uint4 res;
      __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
      const int32_t d0 = w_base + (vi << 3);
      if (norm_w_fp32) {
        const float* wf = reinterpret_cast<const float*>(d_hc_norm_w) + d0;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 f = __bfloat1622float2(b2[p]);
          r2[p] = __floats2bfloat162_rn(f.x * inv_rms * (1.0f + __ldg(&wf[2 * p])),
                                        f.y * inv_rms * (1.0f + __ldg(&wf[2 * p + 1])));
        }
      } else {
        const uint4 wv = scale[it];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 f = __bfloat1622float2(b2[p]);
          float2 fw = __bfloat1622float2(w2[p]);
          r2[p] = __floats2bfloat162_rn(f.x * inv_rms * (1.0f + fw.x),
                                        f.y * inv_rms * (1.0f + fw.y));
        }
      }
      ov[vi] = res;
      if (ov_f16 != nullptr) {
        uint4 res_f16;
        __half2* h2 = reinterpret_cast<__half2*>(&res_f16);
        #pragma unroll
        for (int p = 0; p < 4; ++p) h2[p] = __float22half2_rn(__bfloat1622float2(r2[p]));
        ov_f16[vi] = res_f16;
      }
      if (inject) {
        #pragma unroll
        for (int row = 0; row < HC; ++row) {
          const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&next_w[it][row]);
          float dot = 0.0f;
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 a = __bfloat1622float2(r2[p]);
            const float2 b = __bfloat1622float2(w2[p]);
            dot += a.x * b.x + a.y * b.y;
          }
          dot = warp_sum_f32(dot);
          if (lane == 0) s_inj_red[row][s][sw + it * kStreamWarps] = dot;
        }
      }
    }
    if (inject) {
      __syncthreads();
      if (sw == 0 && lane == 0) {
        float tot_all = 0.0f;
        #pragma unroll
        for (int32_t st = 0; st < 4; ++st) {
          float tot_s = 0.0f;
          #pragma unroll
          for (int w = 0; w < 8; ++w) tot_s += s_inj_red[s][st][w];
          tot_all += tot_s;
        }
        const float val = 2.0f * comm_sigmoid_f32(tot_all * 0.25f);
        const size_t out_idx = static_cast<size_t>(t) * HC + s;
        if (next_inj_fp32) {
          reinterpret_cast<float*>(d_next_inj_out)[out_idx] = val;
        } else {
          reinterpret_cast<__nv_bfloat16*>(d_next_inj_out)[out_idx] = __float2bfloat16(val);
        }
      }
    }
    if (t + 1 < tokens) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 4D. 1-Kernel High-Occupancy Cooperative Fused AllReduce + HC-4 Inject + GroupedRMSNorm_1p
//     + Next-Inject + W_down+SiLU + W_up+Sigmoid*H_norm+Mean (T = 2..16!)
//     - Eliminates 3..6 kernel launches per transition (237..474 launches/step)!
//     - Overlaps L2 prefetch of W_down (1..2 MB) with CTA 0's ~3 us PCIe spin-wait RTT!
//     - Zero HBM d_hc re-read, zero HBM up[T, 8192] buffer, zero permanent VRAM!
//     - 100% bit-exact T=1 == T=2..5 (kCapM=1 vs kCapM=5), Tensor Core MMA for T=6..16!
// ---------------------------------------------------------------------------
struct CoopHcArParams {
  const __nv_bfloat16* d_partial_in;
  const float* d_prev_inj_weights;
  __nv_bfloat16* d_hc_stream_inout;
  const void* d_hc_norm_w;
  bool norm_w_fp32;
  const __nv_bfloat16* d_next_inj_w;
  void* d_next_inj_out;
  bool next_inj_fp32;
  __nv_bfloat16* d_next_x_out;
  float eps;
  int32_t num_tokens;
  const void* w_down_q;
  const void* w_down_s;
  DType w_down_s_dt;
  int32_t w_down_g;
  const void* w_up_q;
  const void* w_up_s;
  DType w_up_s_dt;
  int32_t w_up_g;
  size_t w_down_bytes;
  bool enable_l2_prefetch;
  uint8_t* ws;
  uint8_t* my_mb0;
  uint8_t* my_mb1;
  const uint8_t* peer_mb0;
  const uint8_t* peer_mb1;
  uint32_t* my_flag0;
  uint32_t* my_flag1;
  const uint32_t* peer_flag0;
  const uint32_t* peer_flag1;
  uint32_t* d_epoch;
  const uint32_t* d_abort_flag;
  uint32_t* d_timed_out;
  uint64_t max_spin_cycles;
  uint32_t spin_backoff_ns;
  bool skip_fence;
};

constexpr size_t kCoopWsYOff = 0ULL;             // 16 * 2048 * 2 = 64 KiB
constexpr size_t kCoopWsHnormOff = 65536ULL;     // 16 * 8192 * 2 = 256 KiB
constexpr size_t kCoopWsDownOff = 327680ULL;     // 16 * 256 * 2  = 8 KiB
constexpr size_t kCoopWsInjPartsOff = 335872ULL; // 16 * 4 * 4 * 4 = 1 KiB
constexpr size_t kCoopWsPrevSnapOff = 336896ULL; // 16 * 4 * 4    = 256 B
constexpr size_t kCoopWsAbortOff = 337152ULL;    // 256 B
constexpr size_t kCoopWsSkOff = 337408ULL;       // 7 * 16 * 256 * 4 = 112 KiB (<= 128 KiB)
constexpr size_t kCoopMinWsBytes = 512ULL * 1024ULL;

// Shared Phase 0 (AllReduce) & Phase 1 (HC-Inject + RMSNorm + Next-Inject)
// Fast path for T == 1: CTA 0 fuses Phase 0 + Phase 1 in registers with ONLY 1 grid.sync()
// and zero d_y_buf / d_inj_parts round-trips (bit-exact identical to T >= 2!).
__device__ __forceinline__ bool comm_coop_ar_inject_norm_phase(
    const CoopHcArParams& P,
    cooperative_groups::grid_group& grid) {
  __nv_bfloat16* d_y_buf = reinterpret_cast<__nv_bfloat16*>(P.ws + kCoopWsYOff);
  __nv_bfloat16* d_hnorm_buf = reinterpret_cast<__nv_bfloat16*>(P.ws + kCoopWsHnormOff);
  float* d_inj_parts = reinterpret_cast<float*>(P.ws + kCoopWsInjPartsOff);
  float* d_prev_snap = reinterpret_cast<float*>(P.ws + kCoopWsPrevSnapOff);
  int32_t* d_abort_ws = reinterpret_cast<int32_t*>(P.ws + kCoopWsAbortOff);

  const int32_t tid = threadIdx.x;  // 0..255
  const int32_t wid = tid >> 5;     // 0..7
  const int32_t lane = tid & 31;    // 0..31
  const int32_t bid = blockIdx.x;
  const int32_t T = P.num_tokens;
  const bool do_inj = (P.d_next_inj_w != nullptr && P.d_next_inj_out != nullptr);

  __shared__ uint32_t s_epoch;
  __shared__ float s_b8[8];
  __shared__ float s_dot[8][4];
  __shared__ float s_prev4[4];

  if (T == 1) {
    if (bid == 0) {
      if (tid == 0) {
        uint32_t ep = (*P.d_epoch) + 1u;
        *P.d_epoch = ep;
        s_epoch = ep;
        *d_abort_ws = 0;
      }
      if (tid < 4) {
        s_prev4[tid] = P.d_prev_inj_weights[tid];
      }
      __syncthreads();
      const uint32_t epoch = s_epoch;
      const uint32_t slot = epoch & 1u;

      uint8_t* my_mb = slot ? P.my_mb1 : P.my_mb0;
      const uint8_t* peer_mb = slot ? P.peer_mb1 : P.peer_mb0;
      uint32_t* my_flag = slot ? P.my_flag1 : P.my_flag0;
      const uint32_t* peer_flag = slot ? P.peer_flag1 : P.peer_flag0;

      const uint4* in_vec = reinterpret_cast<const uint4*>(P.d_partial_in);
      uint4* my_vec = reinterpret_cast<uint4*>(my_mb);
      const uint4* peer_vec = reinterpret_cast<const uint4*>(peer_mb);

      const uint4 reg_lv = in_vec[tid];
      my_vec[tid] = reg_lv;
      __syncthreads();

      if (tid == 0) {
        publish_epoch_sys(my_flag, epoch, P.skip_fence);
        if (!spin_wait_epoch(peer_flag, epoch, P.d_abort_flag, P.d_timed_out,
                             P.max_spin_cycles, P.spin_backoff_ns)) {
          *d_abort_ws = 1;
        }
      }
      __syncthreads();

      if (*d_abort_ws == 0) {
        const uint4 yv = add_bf16x8_u4(reg_lv, ld_cv_u4(&peer_vec[tid]));
        const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
        float inj_tot = 0.0f;

        #pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
          const float w_inj = s_prev4[s];
          uint4* hc_u4 = reinterpret_cast<uint4*>(P.d_hc_stream_inout + static_cast<size_t>(s) * 2048);
          uint4* hn_u4 = reinterpret_cast<uint4*>(d_hnorm_buf + static_cast<size_t>(s) * 2048);

          uint4 cur = hc_u4[tid];
          __nv_bfloat162* c2 = reinterpret_cast<__nv_bfloat162*>(&cur);
          float sum_sq = 0.0f;
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            float2 fc = __bfloat1622float2(c2[p]);
            float2 fy = __bfloat1622float2(y2[p]);
            __nv_bfloat162 u2 = __floats2bfloat162_rn(fc.x + fy.x * w_inj, fc.y + fy.y * w_inj);
            c2[p] = u2;
            float2 fu = __bfloat1622float2(u2);
            sum_sq += fu.x * fu.x + fu.y * fu.y;
          }
          hc_u4[tid] = cur;

          sum_sq = warp_sum_f32(sum_sq);
          if (lane == 0) s_b8[wid] = sum_sq;
          __syncthreads();
          if (wid == 0) {
            float v = (lane < 8) ? s_b8[lane] : 0.0f;
            v = warp_sum_f32(v);
            if (lane == 0) s_b8[0] = rsqrtf(v * (1.0f / 2048.0f) + P.eps);
          }
          __syncthreads();
          const float inv_rms = s_b8[0];

          uint4 hn_v;
          __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&hn_v);
          const int32_t w_base = s * 2048;
          if (P.norm_w_fp32) {
            const float* wf = reinterpret_cast<const float*>(P.d_hc_norm_w) + w_base + (tid << 3);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              float2 f = __bfloat1622float2(c2[p]);
              h2[p] = __floats2bfloat162_rn(f.x * inv_rms * (1.0f + __ldg(&wf[2 * p])),
                                            f.y * inv_rms * (1.0f + __ldg(&wf[2 * p + 1])));
            }
          } else {
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(P.d_hc_norm_w) + w_base) + tid);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              float2 f = __bfloat1622float2(c2[p]);
              float2 fw = __bfloat1622float2(w2[p]);
              h2[p] = __floats2bfloat162_rn(f.x * inv_rms * (1.0f + fw.x),
                                            f.y * inv_rms * (1.0f + fw.y));
            }
          }
          hn_u4[tid] = hn_v;

          if (do_inj) {
            float dots[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
              const uint4* iw_u4 = reinterpret_cast<const uint4*>(
                  P.d_next_inj_w + static_cast<size_t>(r * 4 + s) * 2048);
              uint4 iw = __ldg(&iw_u4[tid]);
              const __nv_bfloat162* iw2 = reinterpret_cast<const __nv_bfloat162*>(&iw);
              float d = 0.0f;
              #pragma unroll
              for (int p = 0; p < 4; ++p) {
                float2 fa = __bfloat1622float2(h2[p]);
                float2 fb = __bfloat1622float2(iw2[p]);
                d += fa.x * fb.x + fa.y * fb.y;
              }
              dots[r] = warp_sum_f32(d);
            }
            if (lane == 0) {
              s_dot[wid][0] = dots[0];
              s_dot[wid][1] = dots[1];
              s_dot[wid][2] = dots[2];
              s_dot[wid][3] = dots[3];
            }
            __syncthreads();
            if (tid < 4) {
              float tot_s = 0.0f;
              #pragma unroll
              for (int w = 0; w < 8; ++w) tot_s += s_dot[w][tid];
              inj_tot += tot_s;
            }
            __syncthreads();
          }
        }

        if (do_inj && tid < 4) {
          const float val = 2.0f * comm_sigmoid_f32(inj_tot * 0.25f);
          if (P.next_inj_fp32) {
            reinterpret_cast<float*>(P.d_next_inj_out)[tid] = val;
          } else {
            reinterpret_cast<__nv_bfloat16*>(P.d_next_inj_out)[tid] = __float2bfloat16(val);
          }
        }
      }
    } else if (P.enable_l2_prefetch && P.w_down_bytes > 0) {
      const uint8_t* p_base = reinterpret_cast<const uint8_t*>(P.w_down_q);
      const size_t total_lines = P.w_down_bytes >> 7;
      const size_t p_tid = static_cast<size_t>(bid - 1) * 256ULL + tid;
      const size_t p_stride = static_cast<size_t>(gridDim.x - 1) * 256ULL;
      for (size_t ln = p_tid; ln < total_lines; ln += p_stride) {
        prefetch_l2_line(p_base + (ln << 7));
      }
    }

    grid.sync();
    return (*d_abort_ws == 0);
  }

  // T = 2..16 path: CTA 0 performs AllReduce, then T*4 CTAs execute Phase 1 in parallel!
  if (bid == 0) {
    if (tid == 0) {
      uint32_t ep = (*P.d_epoch) + 1u;
      *P.d_epoch = ep;
      s_epoch = ep;
      *d_abort_ws = 0;
    }
    if (tid < T * 4) {
      d_prev_snap[tid] = P.d_prev_inj_weights[tid];
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;
    const uint32_t slot = epoch & 1u;

    uint8_t* my_mb = slot ? P.my_mb1 : P.my_mb0;
    const uint8_t* peer_mb = slot ? P.peer_mb1 : P.peer_mb0;
    uint32_t* my_flag = slot ? P.my_flag1 : P.my_flag0;
    const uint32_t* peer_flag = slot ? P.peer_flag1 : P.peer_flag0;

    const size_t total_vec = static_cast<size_t>(T) * 256ULL;
    const uint4* in_vec = reinterpret_cast<const uint4*>(P.d_partial_in);
    uint4* my_vec = reinterpret_cast<uint4*>(my_mb);
    const uint4* peer_vec = reinterpret_cast<const uint4*>(peer_mb);
    uint4* y_vec = reinterpret_cast<uint4*>(d_y_buf);

    for (size_t i = tid; i < total_vec; i += 256) {
      my_vec[i] = in_vec[i];
    }
    __syncthreads();

    if (tid == 0) {
      publish_epoch_sys(my_flag, epoch, P.skip_fence);
      if (!spin_wait_epoch(peer_flag, epoch, P.d_abort_flag, P.d_timed_out,
                           P.max_spin_cycles, P.spin_backoff_ns)) {
        *d_abort_ws = 1;
      }
    }
    __syncthreads();

    if (*d_abort_ws == 0) {
      for (size_t i = tid; i < total_vec; i += 256) {
        uint4 lv = in_vec[i];
        uint4 pv = ld_cv_u4(&peer_vec[i]);
        y_vec[i] = add_bf16x8_u4(lv, pv);
      }
    }
  } else if (P.enable_l2_prefetch && P.w_down_bytes > 0) {
    const uint8_t* p_base = reinterpret_cast<const uint8_t*>(P.w_down_q);
    const size_t total_lines = P.w_down_bytes >> 7;
    const size_t p_tid = static_cast<size_t>(bid - 1) * 256ULL + tid;
    const size_t p_stride = static_cast<size_t>(gridDim.x - 1) * 256ULL;
    for (size_t ln = p_tid; ln < total_lines; ln += p_stride) {
      prefetch_l2_line(p_base + (ln << 7));
    }
  }

  grid.sync();
  if (*d_abort_ws != 0) return false;

  // Phase 1: Parallel HC-4 Inject + GroupedRMSNorm_1p + Register-Kept Partial Next-Inject Dot!
  const int32_t total_tasks = T * 4;
  for (int32_t task = bid; task < total_tasks; task += gridDim.x) {
    const int32_t t = task >> 2;
    const int32_t s = task & 3;
    const float w_inj = d_prev_snap[task];

    const uint4* y_u4 = reinterpret_cast<const uint4*>(d_y_buf + static_cast<size_t>(t) * 2048);
    uint4* hc_u4 = reinterpret_cast<uint4*>(P.d_hc_stream_inout + static_cast<size_t>(task) * 2048);
    uint4* hn_u4 = reinterpret_cast<uint4*>(d_hnorm_buf + static_cast<size_t>(task) * 2048);

    uint4 cur = hc_u4[tid];
    uint4 yv = y_u4[tid];
    __nv_bfloat162* c2 = reinterpret_cast<__nv_bfloat162*>(&cur);
    const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
    float sum_sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 fc = __bfloat1622float2(c2[p]);
      float2 fy = __bfloat1622float2(y2[p]);
      __nv_bfloat162 u2 = __floats2bfloat162_rn(fc.x + fy.x * w_inj, fc.y + fy.y * w_inj);
      c2[p] = u2;
      float2 fu = __bfloat1622float2(u2);
      sum_sq += fu.x * fu.x + fu.y * fu.y;
    }
    hc_u4[tid] = cur;

    sum_sq = warp_sum_f32(sum_sq);
    if (lane == 0) s_b8[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
      float v = (lane < 8) ? s_b8[lane] : 0.0f;
      v = warp_sum_f32(v);
      if (lane == 0) s_b8[0] = rsqrtf(v * (1.0f / 2048.0f) + P.eps);
    }
    __syncthreads();
    const float inv_rms = s_b8[0];

    uint4 hn_v;
    __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&hn_v);
    const int32_t w_base = s * 2048;
    if (P.norm_w_fp32) {
      const float* wf = reinterpret_cast<const float*>(P.d_hc_norm_w) + w_base + (tid << 3);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f = __bfloat1622float2(c2[p]);
        h2[p] = __floats2bfloat162_rn(f.x * inv_rms * (1.0f + __ldg(&wf[2 * p])),
                                      f.y * inv_rms * (1.0f + __ldg(&wf[2 * p + 1])));
      }
    } else {
      uint4 wv = __ldg(reinterpret_cast<const uint4*>(
          reinterpret_cast<const __nv_bfloat16*>(P.d_hc_norm_w) + w_base) + tid);
      const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f = __bfloat1622float2(c2[p]);
        float2 fw = __bfloat1622float2(w2[p]);
        h2[p] = __floats2bfloat162_rn(f.x * inv_rms * (1.0f + fw.x),
                                      f.y * inv_rms * (1.0f + fw.y));
      }
    }
    hn_u4[tid] = hn_v;

    if (do_inj) {
      float dots[4];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const uint4* iw_u4 = reinterpret_cast<const uint4*>(
            P.d_next_inj_w + static_cast<size_t>(r * 4 + s) * 2048);
        uint4 iw = __ldg(&iw_u4[tid]);
        const __nv_bfloat162* iw2 = reinterpret_cast<const __nv_bfloat162*>(&iw);
        float d = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 fa = __bfloat1622float2(h2[p]);
          float2 fb = __bfloat1622float2(iw2[p]);
          d += fa.x * fb.x + fa.y * fb.y;
        }
        d = warp_sum_f32(d);
        dots[r] = d;
      }
      if (lane == 0) {
        s_dot[wid][0] = dots[0];
        s_dot[wid][1] = dots[1];
        s_dot[wid][2] = dots[2];
        s_dot[wid][3] = dots[3];
      }
      __syncthreads();
      if (tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_dot[w][tid];
        d_inj_parts[(t * 4 + tid) * 4 + s] = tot;
      }
      __syncthreads();
    }
  }

  grid.sync();
  if (bid == 0 && do_inj && tid < total_tasks) {
    const float tot = d_inj_parts[tid * 4 + 0] + d_inj_parts[tid * 4 + 1] +
                      d_inj_parts[tid * 4 + 2] + d_inj_parts[tid * 4 + 3];
    const float val = 2.0f * comm_sigmoid_f32(tot * 0.25f);
    if (P.next_inj_fp32) {
      reinterpret_cast<float*>(P.d_next_inj_out)[tid] = val;
    } else {
      reinterpret_cast<__nv_bfloat16*>(P.d_next_inj_out)[tid] = __float2bfloat16(val);
    }
  }
  return true;
}

// Coop Kernel 1: W8A16 (INT8/FP8) M = 1..5 (kCapM=1 for T=1, kCapM=5 for T=2..5 -> 100% bit-exact!)
// 2 rows/CTA (4 warps/row) in W_down -> 128 pairs, 128 tiles in W_up -> 1-wave zero-tail at 128 CTAs!
template <bool kIsFp8, int kCapM>
__global__ __launch_bounds__(256, 5) void allreduce_hc_inject_pre_mix_coop_w8_m1_m5_kernel(
    CoopHcArParams P) {
  auto grid = cooperative_groups::this_grid();
  __shared__ float s_fp8_lut[kIsFp8 ? 256 : 1];
  if constexpr (kIsFp8) {
    s_fp8_lut[threadIdx.x] = fp8_e4m3_u8_to_f32_comm(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();
  }

  if (!comm_coop_ar_inject_norm_phase(P, grid)) return;

  const int32_t tid = threadIdx.x;
  const int32_t hb = tid >> 7;         // 0 or 1 (2 rows/CTA in Phase 2)
  const int32_t htid = tid & 127;      // 0..127
  const int32_t hwid = (tid >> 5) & 3; // 0..3 (4 warps/row)
  const int32_t lane = tid & 31;
  const int32_t bid = blockIdx.x;
  const int32_t T = P.num_tokens;

  const __nv_bfloat16* d_hnorm = reinterpret_cast<const __nv_bfloat16*>(P.ws + kCoopWsHnormOff);
  __nv_bfloat16* d_down = reinterpret_cast<__nv_bfloat16*>(P.ws + kCoopWsDownOff);

  __shared__ float s_wred[2][4][kCapM];
  __shared__ alignas(16) __nv_bfloat16 s_down[kCapM][256];

  // Phase 2: W_down [256, 8192] + (1/4)*SiLU (2 rows/CTA, 4 warps/row -> 128 pairs total!)
  const uint8_t* Wd = reinterpret_cast<const uint8_t*>(P.w_down_q);
  const bool dn_pch = (P.w_down_g <= 0 || P.w_down_g >= 8192);
  const int32_t dn_ng = dn_pch ? 1 : (8192 / P.w_down_g);

  for (int32_t pair = bid; pair < 128; pair += gridDim.x) {
    const int32_t n = pair * 2 + hb;
    const uint4* w_vec = reinterpret_cast<const uint4*>(Wd + static_cast<size_t>(n) * 8192);
    const float ch_s = dn_pch ? comm_load_scale_f32(P.w_down_s, n, P.w_down_s_dt) : 1.0f;
    float acc[kCapM];
    #pragma unroll
    for (int m = 0; m < kCapM; ++m) acc[m] = 0.0f;

    // vec16_k = 8192 / 16 = 512 -> 4 uint4s per thread across 128 threads!
    #pragma unroll 1
    for (int it = 0; it < 4; ++it) {
      const int32_t i = htid + it * 128;
      const float sc = dn_pch
                           ? ch_s
                           : comm_load_scale_f32(
                                 P.w_down_s, static_cast<int64_t>(n) * dn_ng + ((i << 4) / P.w_down_g),
                                 P.w_down_s_dt);
      const uint4 wv = __ldg(&w_vec[i]);
      const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t u = wa[q];
        float w0, w1, w2, w3;
        if constexpr (kIsFp8) {
          w0 = s_fp8_lut[u & 0xffu] * sc;
          w1 = s_fp8_lut[(u >> 8) & 0xffu] * sc;
          w2 = s_fp8_lut[(u >> 16) & 0xffu] * sc;
          w3 = s_fp8_lut[u >> 24] * sc;
        } else {
          w0 = static_cast<float>(static_cast<int8_t>(u)) * sc;
          w1 = static_cast<float>(static_cast<int8_t>(u >> 8)) * sc;
          w2 = static_cast<float>(static_cast<int8_t>(u >> 16)) * sc;
          w3 = static_cast<float>(static_cast<int8_t>(u >> 24)) * sc;
        }
        #pragma unroll
        for (int m = 0; m < kCapM; ++m) {
          if (m < T) {
            const uint2* au2 = reinterpret_cast<const uint2*>(d_hnorm + static_cast<size_t>(m) * 8192);
            // d_hnorm is produced by this cooperative grid before grid.sync().
            // Only immutable weights may use the non-coherent read-only cache.
            acc[m] += comm_dot_bf16x4_f32(au2[4 * i + q], w0, w1, w2, w3);
          }
        }
      }
    }

    #pragma unroll
    for (int m = 0; m < kCapM; ++m) {
      if (m < T) {
        float v = warp_sum_f32(acc[m]);
        if (lane == 0) s_wred[hb][hwid][m] = v;
      }
    }
    __syncthreads();
    if (htid < T) {
      const float sum = s_wred[hb][0][htid] + s_wred[hb][1][htid] +
                        s_wred[hb][2][htid] + s_wred[hb][3][htid];
      const float v_bf = __bfloat162float(__float2bfloat16(sum));
      d_down[htid * 256 + n] = __float2bfloat16(comm_silu_f32(v_bf * 0.25f));
    }
    if (pair + gridDim.x < 128) __syncthreads();
  }

  grid.sync();

  // Phase 3: W_up [8192, 256] + sigmoid(up)*h_norm + 0.25*sum_s (128 tiles -> 1 wave at 128 CTAs!)
  for (int32_t i = tid; i < T * 256; i += 256) {
    s_down[i >> 8][i & 255] = d_down[i];
  }
  __syncthreads();

  const uint8_t* Wu = reinterpret_cast<const uint8_t*>(P.w_up_q);
  const bool up_pch = (P.w_up_g <= 0 || P.w_up_g >= 256);
  const int32_t up_ng = up_pch ? 1 : (256 / P.w_up_g);
  const int32_t sub_lane = tid & 15;
  const int32_t row_in_blk = tid >> 4;
  const uint32_t lane_mask = 0xffffu << (((tid & 31) >> 4) * 16);

  for (int32_t tile = bid; tile < 128; tile += gridDim.x) {
    const int32_t d = tile * 16 + row_in_blk;
    float mix_acc[kCapM];
    #pragma unroll
    for (int m = 0; m < kCapM; ++m) mix_acc[m] = 0.0f;

    for (int32_t s = 0; s < 4; ++s) {
      const int32_t gn = s * 2048 + d;
      const uint4* w_vec = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(gn) * 256);
      const uint4 wv = __ldg(&w_vec[sub_lane]);
      const int32_t grp = up_pch ? 0 : ((sub_lane << 4) / P.w_up_g);
      const float sc = comm_load_scale_f32(P.w_up_s, static_cast<int64_t>(gn) * up_ng + grp, P.w_up_s_dt);
      float up_acc[kCapM];
      #pragma unroll
      for (int m = 0; m < kCapM; ++m) up_acc[m] = 0.0f;

      if constexpr (!kIsFp8) {
        // Match ops_common.cu::w8a16_hc_up_mix_reduce_kernel instruction-for-instruction so
        // T=1 (Fast Path 2) and T=2..5 (Fast Path 1 Coop) are 100% BIT-EXACT (K=0 == K=4)!
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        #pragma unroll
        for (int m = 0; m < kCapM; ++m) {
          if (m < T) {
            const uint4* a_vec = reinterpret_cast<const uint4*>(&s_down[m][0]);
            uint4 av0 = a_vec[2 * sub_lane];
            uint4 av1 = a_vec[2 * sub_lane + 1];
            const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
            const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
            float loc = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              float2 fa0 = __bfloat1622float2(ab0[p]);
              float2 fa1 = __bfloat1622float2(ab1[p]);
              loc += fa0.x * float(wb[2 * p]) + fa0.y * float(wb[2 * p + 1]) +
                     fa1.x * float(wb[8 + 2 * p]) + fa1.y * float(wb[8 + 2 * p + 1]);
            }
            up_acc[m] += loc * sc;
          }
        }
      } else {
        const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint32_t u = wa[q];
          const float w0 = s_fp8_lut[u & 0xffu] * sc;
          const float w1 = s_fp8_lut[(u >> 8) & 0xffu] * sc;
          const float w2 = s_fp8_lut[(u >> 16) & 0xffu] * sc;
          const float w3 = s_fp8_lut[u >> 24] * sc;
          #pragma unroll
          for (int m = 0; m < kCapM; ++m) {
            if (m < T) {
              const uint2 aq = reinterpret_cast<const uint2*>(&s_down[m][0])[4 * sub_lane + q];
              up_acc[m] += comm_dot_bf16x4_f32(aq, w0, w1, w2, w3);
            }
          }
        }
      }
      #pragma unroll
      for (int m = 0; m < kCapM; ++m) {
        if (m < T) {
          float v = up_acc[m];
          #pragma unroll
          for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(lane_mask, v, off);
          if (sub_lane == 0) {
            float gate = comm_sigmoid_f32(__bfloat162float(__float2bfloat16(v)));
            float hn = __bfloat162float(d_hnorm[static_cast<size_t>(m) * 8192 + gn]);
            mix_acc[m] += gate * hn;
          }
        }
      }
    }
    if (sub_lane == 0) {
      #pragma unroll
      for (int m = 0; m < kCapM; ++m) {
        if (m < T) {
          P.d_next_x_out[static_cast<size_t>(m) * 2048 + d] = __float2bfloat16(mix_acc[m] * 0.25f);
        }
      }
    }
  }
}

// Coop Kernel 2: W8A16 (INT8/FP8) Tensor Core M = 6..16 (mma.m16n8k16, high-occupancy Split-K!)
// Phase 2: 32 N-tiles x sk_cnt Split-K -> direct fused SiLU reduce into s_down_u32!
// Phase 3: 128 tiles of 16 dims (4 warps/8-dims K-split-4) -> full occupancy across 64..128 CTAs!
template <bool kIsFp8>
__global__ __launch_bounds__(256, 5) void allreduce_hc_inject_pre_mix_coop_w8_tc_m16_kernel(
    CoopHcArParams P) {
  auto grid = cooperative_groups::this_grid();
  __shared__ uint16_t s_fp8_bf16[kIsFp8 ? 256 : 1];
  if constexpr (kIsFp8) {
    s_fp8_bf16[threadIdx.x] =
        static_cast<uint16_t>(__float_as_uint(fp8_e4m3_u8_to_f32_comm(static_cast<uint8_t>(threadIdx.x))) >> 16);
    __syncthreads();
  }

  if (!comm_coop_ar_inject_norm_phase(P, grid)) return;

  const int32_t tid_cta = threadIdx.x;
  const int32_t wid = tid_cta >> 5;
  const int32_t lane = tid_cta & 31;
  const int32_t group_id = lane >> 2;
  const int32_t tid = lane & 3;
  const int32_t bid = blockIdx.x;
  const int32_t T = P.num_tokens;

  const __nv_bfloat16* d_hnorm = reinterpret_cast<const __nv_bfloat16*>(P.ws + kCoopWsHnormOff);
  float* d_sk = reinterpret_cast<float*>(P.ws + kCoopWsSkOff);

  __shared__ alignas(16) uint32_t s_W[8][8][20];       // 5.12 KiB (64B/row, 0 bank conflict)
  __shared__ float s_red[8][16][8];                    // 4.00 KiB
  __shared__ alignas(16) uint32_t s_down_u32[16][132]; // 8.45 KiB

  auto run4_w = [&](float (&dst)[4], const uint32_t (&a_arr)[4][4]) {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t p0 = s_W[wid][group_id][ks * 4 + (tid >> 1)];
      const uint32_t p1 = s_W[wid][group_id][ks * 4 + 2 + (tid >> 1)];
      const uint32_t two0 = (tid & 1) ? (p0 >> 16) : (p0 & 0xFFFFu);
      const uint32_t two1 = (tid & 1) ? (p1 >> 16) : (p1 & 0xFFFFu);
      uint32_t b_reg[2];
      if constexpr (kIsFp8) {
        b_reg[0] = static_cast<uint32_t>(s_fp8_bf16[two0 & 0xFFu]) |
                   (static_cast<uint32_t>(s_fp8_bf16[two0 >> 8]) << 16);
        b_reg[1] = static_cast<uint32_t>(s_fp8_bf16[two1 & 0xFFu]) |
                   (static_cast<uint32_t>(s_fp8_bf16[two1 >> 8]) << 16);
      } else {
        b_reg[0] = comm_i8x2_to_bf16x2(two0);
        b_reg[1] = comm_i8x2_to_bf16x2(two1);
      }
      comm_mma_m16n8k16_bf16_f32(dst, a_arr[ks], b_reg);
    }
  };

  // Phase 2: W_down [256, 8192] via Grid Split-K (32 N-tiles x sk_cnt splits -> zero tail wave!)
  const uint8_t* Wd = reinterpret_cast<const uint8_t*>(P.w_down_q);
  const bool dn_pch = (P.w_down_g <= 0 || P.w_down_g >= 8192);
  const int32_t dn_ng = dn_pch ? 1 : (8192 / P.w_down_g);

  const int32_t sk_cnt = max(1, static_cast<int32_t>(gridDim.x) >> 5);  // gridDim.x / 32
  const int32_t n_tile = bid & 31;
  const int32_t sk_id = bid >> 5;
  if (sk_id < sk_cnt) {
    const int32_t n_base = n_tile * 8;
    const int32_t n_even = n_base + tid * 2;
    const int32_t n_odd = n_even + 1;
    const int32_t total_chunks = 16;  // 8192 / 512
    const int32_t chunks_per_sk = (total_chunks + sk_cnt - 1) / sk_cnt;
    const int32_t c_start = sk_id * chunks_per_sk;
    const int32_t c_end = min(c_start + chunks_per_sk, total_chunks);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t c = c_start; c < c_end; ++c) {
      const int32_t k_cta = c * 512;
      const int32_t k_tile = k_cta + wid * 64;
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(
          Wd + static_cast<size_t>(n_base + group_id) * 8192 + k_tile) + tid);
      s_W[wid][group_id][tid * 4 + 0] = wv.x;
      s_W[wid][group_id][tid * 4 + 1] = wv.y;
      s_W[wid][group_id][tid * 4 + 2] = wv.z;
      s_W[wid][group_id][tid * 4 + 3] = wv.w;
      __syncwarp();

      uint32_t a_reg[4][4];
      const int32_t r0 = group_id, r1 = group_id + 8;
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int32_t kb = k_tile + ks * 16;
        if (r0 < T) {
          const __nv_bfloat16* ar0 = d_hnorm + static_cast<size_t>(r0) * 8192 + kb;
          a_reg[ks][0] = *reinterpret_cast<const uint32_t*>(ar0 + 2 * tid);
          a_reg[ks][2] = *reinterpret_cast<const uint32_t*>(ar0 + 2 * tid + 8);
        } else {
          a_reg[ks][0] = 0u; a_reg[ks][2] = 0u;
        }
        if (r1 < T) {
          const __nv_bfloat16* ar1 = d_hnorm + static_cast<size_t>(r1) * 8192 + kb;
          a_reg[ks][1] = *reinterpret_cast<const uint32_t*>(ar1 + 2 * tid);
          a_reg[ks][3] = *reinterpret_cast<const uint32_t*>(ar1 + 2 * tid + 8);
        } else {
          a_reg[ks][1] = 0u; a_reg[ks][3] = 0u;
        }
      }

      if (dn_pch) {
        run4_w(acc, a_reg);
      } else {
        float grp_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        run4_w(grp_d, a_reg);
        const int32_t grp = k_tile / P.w_down_g;
        const float se = comm_load_scale_f32(P.w_down_s, static_cast<int64_t>(n_even) * dn_ng + grp, P.w_down_s_dt);
        const float so = comm_load_scale_f32(P.w_down_s, static_cast<int64_t>(n_odd) * dn_ng + grp, P.w_down_s_dt);
        acc[0] = fmaf(grp_d[0], se, acc[0]);
        acc[1] = fmaf(grp_d[1], so, acc[1]);
        acc[2] = fmaf(grp_d[2], se, acc[2]);
        acc[3] = fmaf(grp_d[3], so, acc[3]);
      }
      __syncwarp();
    }

    s_red[wid][group_id][tid * 2] = acc[0];
    s_red[wid][group_id][tid * 2 + 1] = acc[1];
    s_red[wid][group_id + 8][tid * 2] = acc[2];
    s_red[wid][group_id + 8][tid * 2 + 1] = acc[3];
    __syncthreads();

    if (wid == 0) {
      float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        sum0 += s_red[w][group_id][tid * 2];
        sum1 += s_red[w][group_id][tid * 2 + 1];
        sum2 += s_red[w][group_id + 8][tid * 2];
        sum3 += s_red[w][group_id + 8][tid * 2 + 1];
      }
      const float se = dn_pch ? comm_load_scale_f32(P.w_down_s, n_even, P.w_down_s_dt) : 1.0f;
      const float so = dn_pch ? comm_load_scale_f32(P.w_down_s, n_odd, P.w_down_s_dt) : 1.0f;
      if (group_id < T) {
        d_sk[(static_cast<size_t>(sk_id) * T + group_id) * 256 + n_even] = sum0 * se;
        d_sk[(static_cast<size_t>(sk_id) * T + group_id) * 256 + n_odd] = sum1 * so;
      }
      if (group_id + 8 < T) {
        d_sk[(static_cast<size_t>(sk_id) * T + group_id + 8) * 256 + n_even] = sum2 * se;
        d_sk[(static_cast<size_t>(sk_id) * T + group_id + 8) * 256 + n_odd] = sum3 * so;
      }
    }
  }

  grid.sync();

  // Fused Split-K finalize + (1/4)*SiLU directly into EVERY CTA's s_down_u32[16][132]!
  const size_t sk_stride = static_cast<size_t>(T) * 256ULL;
  for (int32_t idx = tid_cta; idx < 16 * 128; idx += 256) {
    const int32_t r = idx >> 7;
    const int32_t c = idx & 127;
    if (r < T) {
      const size_t base = static_cast<size_t>(r) * 256ULL + static_cast<size_t>(c) * 2ULL;
      float s0 = 0.0f, s1 = 0.0f;
      for (int32_t sk = 0; sk < sk_cnt; ++sk) {
        s0 += d_sk[static_cast<size_t>(sk) * sk_stride + base];
        s1 += d_sk[static_cast<size_t>(sk) * sk_stride + base + 1];
      }
      const float v0 = comm_silu_f32(__bfloat162float(__float2bfloat16(s0)) * 0.25f);
      const float v1 = comm_silu_f32(__bfloat162float(__float2bfloat16(s1)) * 0.25f);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
      s_down_u32[r][c] = *reinterpret_cast<const uint32_t*>(&b2);
    } else {
      s_down_u32[r][c] = 0u;
    }
  }
  __syncthreads();

  // Phase 3: W_up [8192, 256] + sigmoid(up)*h_norm + 0.25*sum_s
  // 128 tiles of 16 dims (g2 = 0..1 -> 2 N-tiles/CTA; kq = 0..3 -> 4-way K-split of K=256!)
  const uint8_t* Wu = reinterpret_cast<const uint8_t*>(P.w_up_q);
  const bool up_pch = (P.w_up_g <= 0 || P.w_up_g >= 256);
  const int32_t up_ng = up_pch ? 1 : (256 / P.w_up_g);
  const int32_t g2 = wid >> 2;  // 0 or 1
  const int32_t kq = wid & 3;   // 0..3 -> k0 = kq * 64
  const int32_t k0 = kq * 64;

  for (int32_t c_tile = bid; c_tile < 128; c_tile += gridDim.x) {
    const int32_t d_base = c_tile * 16 + g2 * 8;
    const int32_t d_even = d_base + tid * 2;
    const int32_t d_odd = d_even + 1;
    float mix_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int32_t s = 0; s < 4; ++s) {
      const int32_t gn_base = s * 2048 + d_base;
      const int32_t gn_even = s * 2048 + d_even;
      const int32_t gn_odd = s * 2048 + d_odd;
      float up_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(
          Wu + static_cast<size_t>(gn_base + group_id) * 256 + k0) + tid);
      s_W[wid][group_id][tid * 4 + 0] = wv.x;
      s_W[wid][group_id][tid * 4 + 1] = wv.y;
      s_W[wid][group_id][tid * 4 + 2] = wv.z;
      s_W[wid][group_id][tid * 4 + 3] = wv.w;
      __syncwarp();

      uint32_t a_reg[4][4];
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int32_t col0 = (k0 >> 1) + ks * 8 + tid;
        a_reg[ks][0] = s_down_u32[group_id][col0];
        a_reg[ks][1] = s_down_u32[group_id + 8][col0];
        a_reg[ks][2] = s_down_u32[group_id][col0 + 4];
        a_reg[ks][3] = s_down_u32[group_id + 8][col0 + 4];
      }
      run4_w(up_acc, a_reg);
      if (!up_pch) {
        const int32_t grp = k0 / P.w_up_g;
        const float se = comm_load_scale_f32(P.w_up_s, static_cast<int64_t>(gn_even) * up_ng + grp, P.w_up_s_dt);
        const float so = comm_load_scale_f32(P.w_up_s, static_cast<int64_t>(gn_odd) * up_ng + grp, P.w_up_s_dt);
        up_acc[0] *= se;
        up_acc[1] *= so;
        up_acc[2] *= se;
        up_acc[3] *= so;
      }

      s_red[wid][group_id][tid * 2] = up_acc[0];
      s_red[wid][group_id][tid * 2 + 1] = up_acc[1];
      s_red[wid][group_id + 8][tid * 2] = up_acc[2];
      s_red[wid][group_id + 8][tid * 2 + 1] = up_acc[3];
      __syncthreads();

      if (kq == 0) {
        const int32_t wb = g2 * 4;
        float u0 = s_red[wb][group_id][tid * 2] + s_red[wb + 1][group_id][tid * 2] +
                   s_red[wb + 2][group_id][tid * 2] + s_red[wb + 3][group_id][tid * 2];
        float u1 = s_red[wb][group_id][tid * 2 + 1] + s_red[wb + 1][group_id][tid * 2 + 1] +
                   s_red[wb + 2][group_id][tid * 2 + 1] + s_red[wb + 3][group_id][tid * 2 + 1];
        float u2 = s_red[wb][group_id + 8][tid * 2] + s_red[wb + 1][group_id + 8][tid * 2] +
                   s_red[wb + 2][group_id + 8][tid * 2] + s_red[wb + 3][group_id + 8][tid * 2];
        float u3 = s_red[wb][group_id + 8][tid * 2 + 1] + s_red[wb + 1][group_id + 8][tid * 2 + 1] +
                   s_red[wb + 2][group_id + 8][tid * 2 + 1] + s_red[wb + 3][group_id + 8][tid * 2 + 1];
        const float se = up_pch ? comm_load_scale_f32(P.w_up_s, gn_even, P.w_up_s_dt) : 1.0f;
        const float so = up_pch ? comm_load_scale_f32(P.w_up_s, gn_odd, P.w_up_s_dt) : 1.0f;
        if (group_id < T) {
          mix_acc[0] += comm_sigmoid_f32(__bfloat162float(__float2bfloat16(u0 * se))) *
                        __bfloat162float(d_hnorm[static_cast<size_t>(group_id) * 8192 + gn_even]);
          mix_acc[1] += comm_sigmoid_f32(__bfloat162float(__float2bfloat16(u1 * so))) *
                        __bfloat162float(d_hnorm[static_cast<size_t>(group_id) * 8192 + gn_odd]);
        }
        if (group_id + 8 < T) {
          mix_acc[2] += comm_sigmoid_f32(__bfloat162float(__float2bfloat16(u2 * se))) *
                        __bfloat162float(d_hnorm[static_cast<size_t>(group_id + 8) * 8192 + gn_even]);
          mix_acc[3] += comm_sigmoid_f32(__bfloat162float(__float2bfloat16(u3 * so))) *
                        __bfloat162float(d_hnorm[static_cast<size_t>(group_id + 8) * 8192 + gn_odd]);
        }
      }
      __syncthreads();
    }

    if (kq == 0) {
      if (group_id < T) {
        P.d_next_x_out[static_cast<size_t>(group_id) * 2048 + d_even] = __float2bfloat16(mix_acc[0] * 0.25f);
        P.d_next_x_out[static_cast<size_t>(group_id) * 2048 + d_odd] = __float2bfloat16(mix_acc[1] * 0.25f);
      }
      if (group_id + 8 < T) {
        P.d_next_x_out[static_cast<size_t>(group_id + 8) * 2048 + d_even] = __float2bfloat16(mix_acc[2] * 0.25f);
        P.d_next_x_out[static_cast<size_t>(group_id + 8) * 2048 + d_odd] = __float2bfloat16(mix_acc[3] * 0.25f);
      }
    }
  }
}

// Coop Kernel 3: Marlin W4A16 (G64/G128) M = 1..5 (kCapM=1 for T=1, kCapM=5 for T=2..5 -> 100% bit-exact!)
template <int kCapM>
__global__ void allreduce_hc_inject_pre_mix_coop_w4_m1_m5_kernel(CoopHcArParams P) {
  auto grid = cooperative_groups::this_grid();
  if (!comm_coop_ar_inject_norm_phase(P, grid)) return;

  const int32_t tid = threadIdx.x;
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t col = lane >> 2;
  const int32_t t_lane = lane & 3;
  const int32_t bid = blockIdx.x;
  const int32_t T = P.num_tokens;

  const __nv_bfloat16* d_hnorm = reinterpret_cast<const __nv_bfloat16*>(P.ws + kCoopWsHnormOff);
  float* d_sk = reinterpret_cast<float*>(P.ws + kCoopWsSkOff);

  __shared__ float s_out[8][kCapM][64];
  __shared__ alignas(16) __half s_down[kCapM][256];
  __shared__ float s_mix[kCapM][64];

  // Phase 2: Marlin W4A16 W_down [256, 8192]: 4 N-tiles × sk_cnt (=7 on 28 SMs) Split-K CTAs!
  const int32_t sk_cnt = gridDim.x >> 2;
  const int32_t tn_dn = bid & 3;
  const int32_t sk_id = bid >> 2;
  if (sk_id < sk_cnt) {
    const int32_t num_k_tiles = 8192 >> 4;  // 512
    const int32_t tiles_per_sk = (num_k_tiles + sk_cnt - 1) / sk_cnt;
    const int32_t tk_start = sk_id * tiles_per_sk;
    const int32_t tk_end = min(tk_start + tiles_per_sk, num_k_tiles);
    const int32_t k_tpg = P.w_down_g >> 4;
    const int32_t s_eb = (P.w_down_s_dt == DType::FP32) ? 4 : 2;
    const uint32_t* Bq = reinterpret_cast<const uint32_t*>(P.w_down_q);

    float acc[kCapM][8];
    #pragma unroll
    for (int m = 0; m < kCapM; ++m)
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[m][i] = 0.0f;

    int32_t cached_g = -1;
    __half s_reg[8];
    for (int32_t tk = tk_start + wid; tk < tk_end; tk += 8) {
      const int32_t g = tk / k_tpg;
      if (g != cached_g) {
        cached_g = g;
        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(P.w_down_s) +
                               static_cast<size_t>(g) * 256 * s_eb;
        comm_load_marlin_scales_8(s_row, P.w_down_s_dt, tn_dn, col, s_reg);
      }
      const int32_t k0 = tk << 4;
      __half2 a0[kCapM], a1[kCapM];
      #pragma unroll
      for (int m = 0; m < kCapM; ++m) {
        if (m < T) {
          const __nv_bfloat16* ar = d_hnorm + static_cast<size_t>(m) * 8192 + k0;
          a0[m] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t_lane)));
          a1[m] = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ar + 2 * t_lane + 8)));
        } else {
          a0[m] = __float2half2_rn(0.0f);
          a1[m] = __float2half2_rn(0.0f);
        }
      }
      const uint4 qw = __ldg(reinterpret_cast<const uint4*>(
          Bq + static_cast<size_t>(tk) * 512 + tn_dn * 128 + lane * 4));
      const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t w = words[j];
        const __half2 sc0 = __half2half2(s_reg[2 * j]);
        const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
        const __half2 b00 = comm_dequant_u4x2_f16x2(w, sc0);
        const __half2 b01 = comm_dequant_u4x2_f16x2(w >> 4, sc0);
        const __half2 b10 = comm_dequant_u4x2_f16x2(w >> 8, sc1);
        const __half2 b11 = comm_dequant_u4x2_f16x2(w >> 12, sc1);
        #pragma unroll
        for (int m = 0; m < kCapM; ++m) {
          if (m < T) {
            float2 p0 = __half22float2(__hfma2(a0[m], b00, __hmul2(a1[m], b01)));
            float2 p1 = __half22float2(__hfma2(a0[m], b10, __hmul2(a1[m], b11)));
            acc[m][2 * j]     += p0.x + p0.y;
            acc[m][2 * j + 1] += p1.x + p1.y;
          }
        }
      }
    }

    #pragma unroll
    for (int m = 0; m < kCapM; ++m) {
      if (m < T) {
        #pragma unroll
        for (int m8 = 0; m8 < 8; ++m8) {
          float v = acc[m][m8];
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          if (t_lane == 0) s_out[wid][m][col + 8 * m8] = v;
        }
      }
    }
    __syncthreads();
    for (int32_t idx = tid; idx < T * 64; idx += 256) {
      const int32_t m = idx >> 6;
      const int32_t ln = idx & 63;
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_out[w][m][ln];
      d_sk[(static_cast<size_t>(sk_id) * T + m) * 256 + tn_dn * 64 + ln] = sum;
    }
  }

  grid.sync();

  // Reduce Split-K + (1/4)*SiLU directly into every CTA's SMEM s_down[kCapM][256] (ZERO extra barrier!)
  const int32_t total_dn = T * 256;
  for (int32_t idx = tid; idx < total_dn; idx += 256) {
    float sum = 0.0f;
    for (int32_t s = 0; s < sk_cnt; ++s) sum += d_sk[static_cast<size_t>(s) * total_dn + idx];
    const float v_bf = __bfloat162float(__float2bfloat16(sum));
    const float sv = __bfloat162float(__float2bfloat16(comm_silu_f32(v_bf * 0.25f)));
    s_down[idx >> 8][idx & 255] = __float2half(sv);
  }
  __syncthreads();

  // Phase 3: Marlin W4A16 W_up [8192, 256] + sigmoid(up)*h_norm + 0.25*sum_s (32 N-tiles covering H=2048)
  const uint32_t* Bu = reinterpret_cast<const uint32_t*>(P.w_up_q);
  const int32_t up_tpg = P.w_up_g >> 4;
  const int32_t up_seb = (P.w_up_s_dt == DType::FP32) ? 4 : 2;

  for (int32_t tn = bid; tn < 32; tn += gridDim.x) {
    for (int32_t idx = tid; idx < T * 64; idx += 256) {
      s_mix[idx >> 6][idx & 63] = 0.0f;
    }
    __syncthreads();

    for (int32_t s = 0; s < 4; ++s) {
      const int32_t tn_s = s * 32 + tn;
      float acc[kCapM][8];
      #pragma unroll
      for (int m = 0; m < kCapM; ++m)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i] = 0.0f;

      int32_t cached_g = -1;
      __half s_reg[8];
      for (int32_t tk = wid; tk < 16; tk += 8) {
        const int32_t g = tk / up_tpg;
        if (g != cached_g) {
          cached_g = g;
          const uint8_t* s_row = reinterpret_cast<const uint8_t*>(P.w_up_s) +
                                 static_cast<size_t>(g) * 8192 * up_seb;
          comm_load_marlin_scales_8(s_row, P.w_up_s_dt, tn_s, col, s_reg);
        }
        const int32_t k0 = tk << 4;
        __half2 a0[kCapM], a1[kCapM];
        #pragma unroll
        for (int m = 0; m < kCapM; ++m) {
          a0[m] = *reinterpret_cast<const __half2*>(&s_down[m][k0 + 2 * t_lane]);
          a1[m] = *reinterpret_cast<const __half2*>(&s_down[m][k0 + 2 * t_lane + 8]);
        }
        const uint4 qw = __ldg(reinterpret_cast<const uint4*>(
            Bu + static_cast<size_t>(tk) * 16384 + tn_s * 128 + lane * 4));
        const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t w = words[j];
          const __half2 sc0 = __half2half2(s_reg[2 * j]);
          const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
          const __half2 b00 = comm_dequant_u4x2_f16x2(w, sc0);
          const __half2 b01 = comm_dequant_u4x2_f16x2(w >> 4, sc0);
          const __half2 b10 = comm_dequant_u4x2_f16x2(w >> 8, sc1);
          const __half2 b11 = comm_dequant_u4x2_f16x2(w >> 12, sc1);
          #pragma unroll
          for (int m = 0; m < kCapM; ++m) {
            if (m < T) {
              float2 p0 = __half22float2(__hfma2(a0[m], b00, __hmul2(a1[m], b01)));
              float2 p1 = __half22float2(__hfma2(a0[m], b10, __hmul2(a1[m], b11)));
              acc[m][2 * j]     += p0.x + p0.y;
              acc[m][2 * j + 1] += p1.x + p1.y;
            }
          }
        }
      }
      #pragma unroll
      for (int m = 0; m < kCapM; ++m) {
        if (m < T) {
          #pragma unroll
          for (int m8 = 0; m8 < 8; ++m8) {
            float v = acc[m][m8];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (t_lane == 0) s_out[wid][m][col + 8 * m8] = v;
          }
        }
      }
      __syncthreads();
      for (int32_t idx = tid; idx < T * 64; idx += 256) {
        const int32_t m = idx >> 6;
        const int32_t ln = idx & 63;
        float up_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) up_sum += s_out[w][m][ln];
        const float gate = comm_sigmoid_f32(__bfloat162float(__float2bfloat16(up_sum)));
        const float hn = __bfloat162float(d_hnorm[static_cast<size_t>(m) * 8192 + s * 2048 + tn * 64 + ln]);
        s_mix[m][ln] += gate * hn;
      }
      __syncthreads();
    }

    for (int32_t idx = tid; idx < T * 64; idx += 256) {
      const int32_t m = idx >> 6;
      const int32_t ln = idx & 63;
      P.d_next_x_out[static_cast<size_t>(m) * 2048 + tn * 64 + ln] = __float2bfloat16(s_mix[m][ln] * 0.25f);
    }
    __syncthreads();
  }
}

// Coop Kernel 4: Marlin W4A16 Tensor Core M = 6..16 (2-pass SMEM reduce -> ~28 KiB SMEM!)
__global__ void allreduce_hc_inject_pre_mix_coop_w4_tc_m16_kernel(CoopHcArParams P) {
  auto grid = cooperative_groups::this_grid();
  if (!comm_coop_ar_inject_norm_phase(P, grid)) return;

  const int32_t tid = threadIdx.x;
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2;
  const int32_t t_lane = lane & 3;
  const int32_t bid = blockIdx.x;
  const int32_t T = P.num_tokens;
  const int32_t r0 = group_id, r1 = group_id + 8;

  const __nv_bfloat16* d_hnorm = reinterpret_cast<const __nv_bfloat16*>(P.ws + kCoopWsHnormOff);
  float* d_sk = reinterpret_cast<float*>(P.ws + kCoopWsSkOff);

  __shared__ float s_out[4][16][64];       // 16 KiB (2-pass across warps 0..3 & 4..7!)
  __shared__ alignas(16) __nv_bfloat16 s_down[16][256]; // 8 KiB
  __shared__ float s_mix[16][64];           // 4 KiB

  // Phase 2: Marlin W4A16 W_down [256, 8192] TC
  const int32_t sk_cnt = gridDim.x >> 2;
  const int32_t tn_dn = bid & 3;
  const int32_t sk_id = bid >> 2;
  if (sk_id < sk_cnt) {
    const int32_t num_k_tiles = 8192 >> 4;
    const int32_t tiles_per_sk = (num_k_tiles + sk_cnt - 1) / sk_cnt;
    const int32_t tk_start = sk_id * tiles_per_sk;
    const int32_t tk_end = min(tk_start + tiles_per_sk, num_k_tiles);
    const int32_t k_tpg = P.w_down_g >> 4;
    const int32_t s_eb = (P.w_down_s_dt == DType::FP32) ? 4 : 2;
    const uint32_t* Bq = reinterpret_cast<const uint32_t*>(P.w_down_q);

    float acc[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
    }
    int32_t cached_g = -1;
    __half s_reg[8];
    for (int32_t tk = tk_start + wid; tk < tk_end; tk += 8) {
      const int32_t g = tk / k_tpg;
      if (g != cached_g) {
        cached_g = g;
        const uint8_t* s_row = reinterpret_cast<const uint8_t*>(P.w_down_s) +
                               static_cast<size_t>(g) * 256 * s_eb;
        comm_load_marlin_scales_8(s_row, P.w_down_s_dt, tn_dn, group_id, s_reg);
      }
      const int32_t k0 = tk << 4;
      uint32_t frag_a[4] = {0u, 0u, 0u, 0u};
      if (r0 < T) {
        const __nv_bfloat16* ar0 = d_hnorm + static_cast<size_t>(r0) * 8192 + k0;
        frag_a[0] = *reinterpret_cast<const uint32_t*>(ar0 + 2 * t_lane);
        frag_a[2] = *reinterpret_cast<const uint32_t*>(ar0 + 2 * t_lane + 8);
      }
      if (r1 < T) {
        const __nv_bfloat16* ar1 = d_hnorm + static_cast<size_t>(r1) * 8192 + k0;
        frag_a[1] = *reinterpret_cast<const uint32_t*>(ar1 + 2 * t_lane);
        frag_a[3] = *reinterpret_cast<const uint32_t*>(ar1 + 2 * t_lane + 8);
      }
      const uint4 qw = __ldg(reinterpret_cast<const uint4*>(
          Bq + static_cast<size_t>(tk) * 512 + tn_dn * 128 + lane * 4));
      const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t w = words[j];
        const __half2 sc0 = __half2half2(s_reg[2 * j]);
        const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
        uint32_t fb0[2] = {comm_f16x2_to_bf16x2_u32(comm_dequant_u4x2_f16x2(w, sc0)),
                           comm_f16x2_to_bf16x2_u32(comm_dequant_u4x2_f16x2(w >> 4, sc0))};
        comm_mma_m16n8k16_bf16_f32(acc[2 * j], frag_a, fb0);
        uint32_t fb1[2] = {comm_f16x2_to_bf16x2_u32(comm_dequant_u4x2_f16x2(w >> 8, sc1)),
                           comm_f16x2_to_bf16x2_u32(comm_dequant_u4x2_f16x2(w >> 12, sc1))};
        comm_mma_m16n8k16_bf16_f32(acc[2 * j + 1], frag_a, fb1);
      }
    }

    // 2-pass SMEM reduction across 8 warps
    if (wid < 4) {
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int32_t c0 = nb * 8 + 2 * t_lane;
        s_out[wid][r0][c0] = acc[nb][0];
        s_out[wid][r0][c0 + 1] = acc[nb][1];
        s_out[wid][r1][c0] = acc[nb][2];
        s_out[wid][r1][c0 + 1] = acc[nb][3];
      }
    }
    __syncthreads();
    for (int32_t idx = tid; idx < T * 64; idx += 256) {
      const int32_t m = idx >> 6, ln = idx & 63;
      d_sk[(static_cast<size_t>(sk_id) * T + m) * 256 + tn_dn * 64 + ln] =
          s_out[0][m][ln] + s_out[1][m][ln] + s_out[2][m][ln] + s_out[3][m][ln];
    }
    __syncthreads();
    if (wid >= 4) {
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int32_t c0 = nb * 8 + 2 * t_lane;
        s_out[wid - 4][r0][c0] = acc[nb][0];
        s_out[wid - 4][r0][c0 + 1] = acc[nb][1];
        s_out[wid - 4][r1][c0] = acc[nb][2];
        s_out[wid - 4][r1][c0 + 1] = acc[nb][3];
      }
    }
    __syncthreads();
    for (int32_t idx = tid; idx < T * 64; idx += 256) {
      const int32_t m = idx >> 6, ln = idx & 63;
      d_sk[(static_cast<size_t>(sk_id) * T + m) * 256 + tn_dn * 64 + ln] +=
          s_out[0][m][ln] + s_out[1][m][ln] + s_out[2][m][ln] + s_out[3][m][ln];
    }
  }

  grid.sync();

  // Reduce Split-K + (1/4)*SiLU directly into s_down[16][256]
  const int32_t total_dn = T * 256;
  for (int32_t idx = tid; idx < total_dn; idx += 256) {
    float sum = 0.0f;
    for (int32_t s = 0; s < sk_cnt; ++s) sum += d_sk[static_cast<size_t>(s) * total_dn + idx];
    const float v_bf = __bfloat162float(__float2bfloat16(sum));
    s_down[idx >> 8][idx & 255] = __float2bfloat16(comm_silu_f32(v_bf * 0.25f));
  }
  __syncthreads();

  // Phase 3: Marlin W4A16 W_up [8192, 256] TC + sigmoid*h_norm + 0.25*sum_s
  const uint32_t* Bu = reinterpret_cast<const uint32_t*>(P.w_up_q);
  const int32_t up_tpg = P.w_up_g >> 4;
  const int32_t up_seb = (P.w_up_s_dt == DType::FP32) ? 4 : 2;

  for (int32_t tn = bid; tn < 32; tn += gridDim.x) {
    for (int32_t idx = tid; idx < T * 64; idx += 256) {
      s_mix[idx >> 6][idx & 63] = 0.0f;
    }
    __syncthreads();

    for (int32_t s = 0; s < 4; ++s) {
      const int32_t tn_s = s * 32 + tn;
      float acc[8][4];
      #pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
      }
      int32_t cached_g = -1;
      __half s_reg[8];
      for (int32_t tk = wid; tk < 16; tk += 8) {
        const int32_t g = tk / up_tpg;
        if (g != cached_g) {
          cached_g = g;
          const uint8_t* s_row = reinterpret_cast<const uint8_t*>(P.w_up_s) +
                                 static_cast<size_t>(g) * 8192 * up_seb;
          comm_load_marlin_scales_8(s_row, P.w_up_s_dt, tn_s, group_id, s_reg);
        }
        const int32_t k0 = tk << 4;
        uint32_t frag_a[4] = {0u, 0u, 0u, 0u};
        if (r0 < T) {
          frag_a[0] = *reinterpret_cast<const uint32_t*>(&s_down[r0][k0 + 2 * t_lane]);
          frag_a[2] = *reinterpret_cast<const uint32_t*>(&s_down[r0][k0 + 2 * t_lane + 8]);
        }
        if (r1 < T) {
          frag_a[1] = *reinterpret_cast<const uint32_t*>(&s_down[r1][k0 + 2 * t_lane]);
          frag_a[3] = *reinterpret_cast<const uint32_t*>(&s_down[r1][k0 + 2 * t_lane + 8]);
        }
        const uint4 qw = __ldg(reinterpret_cast<const uint4*>(
            Bu + static_cast<size_t>(tk) * 16384 + tn_s * 128 + lane * 4));
        const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t w = words[j];
          const __half2 sc0 = __half2half2(s_reg[2 * j]);
          const __half2 sc1 = __half2half2(s_reg[2 * j + 1]);
          uint32_t fb0[2] = {comm_f16x2_to_bf16x2_u32(comm_dequant_u4x2_f16x2(w, sc0)),
                             comm_f16x2_to_bf16x2_u32(comm_dequant_u4x2_f16x2(w >> 4, sc0))};
          comm_mma_m16n8k16_bf16_f32(acc[2 * j], frag_a, fb0);
          uint32_t fb1[2] = {comm_f16x2_to_bf16x2_u32(comm_dequant_u4x2_f16x2(w >> 8, sc1)),
                             comm_f16x2_to_bf16x2_u32(comm_dequant_u4x2_f16x2(w >> 12, sc1))};
          comm_mma_m16n8k16_bf16_f32(acc[2 * j + 1], frag_a, fb1);
        }
      }

      // 2-pass SMEM reduce across 8 warps into per-thread register `part03`, then add `part47`!
      float part03[4];
      if (wid < 4) {
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
          const int32_t c0 = nb * 8 + 2 * t_lane;
          s_out[wid][r0][c0] = acc[nb][0];
          s_out[wid][r0][c0 + 1] = acc[nb][1];
          s_out[wid][r1][c0] = acc[nb][2];
          s_out[wid][r1][c0 + 1] = acc[nb][3];
        }
      }
      __syncthreads();
      for (int32_t it = 0; it < 4; ++it) {
        const int32_t idx = tid + it * 256;
        if (idx < T * 64) {
          const int32_t m = idx >> 6, ln = idx & 63;
          part03[it] = s_out[0][m][ln] + s_out[1][m][ln] + s_out[2][m][ln] + s_out[3][m][ln];
        }
      }
      __syncthreads();
      if (wid >= 4) {
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
          const int32_t c0 = nb * 8 + 2 * t_lane;
          s_out[wid - 4][r0][c0] = acc[nb][0];
          s_out[wid - 4][r0][c0 + 1] = acc[nb][1];
          s_out[wid - 4][r1][c0] = acc[nb][2];
          s_out[wid - 4][r1][c0 + 1] = acc[nb][3];
        }
      }
      __syncthreads();
      for (int32_t it = 0; it < 4; ++it) {
        const int32_t idx = tid + it * 256;
        if (idx < T * 64) {
          const int32_t m = idx >> 6, ln = idx & 63;
          const float up_sum = part03[it] + s_out[0][m][ln] + s_out[1][m][ln] +
                               s_out[2][m][ln] + s_out[3][m][ln];
          const float gate = comm_sigmoid_f32(__bfloat162float(__float2bfloat16(up_sum)));
          const float hn = __bfloat162float(d_hnorm[static_cast<size_t>(m) * 8192 + s * 2048 + tn * 64 + ln]);
          s_mix[m][ln] += gate * hn;
        }
      }
      __syncthreads();
    }

    for (int32_t idx = tid; idx < T * 64; idx += 256) {
      const int32_t m = idx >> 6, ln = idx & 63;
      P.d_next_x_out[static_cast<size_t>(m) * 2048 + tn * 64 + ln] = __float2bfloat16(s_mix[m][ln] * 0.25f);
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 6. Zero-Payload Spin-Wait Barrier
// ---------------------------------------------------------------------------
__global__ void barrier_spin_kernel(
    uint32_t* __restrict__ my_flag0,
    uint32_t* __restrict__ my_flag1,
    const uint32_t* __restrict__ peer_flag0,
    const uint32_t* __restrict__ peer_flag1,
    uint32_t* __restrict__ d_epoch,
    const uint32_t* __restrict__ d_abort_flag,
    uint32_t* __restrict__ d_timed_out,
    uint64_t max_spin_cycles) {
  uint32_t ep = (*d_epoch) + 1u;
  *d_epoch = ep;
  uint32_t slot = ep & 1u;
  uint32_t* my_flag = slot ? my_flag1 : my_flag0;
  const uint32_t* peer_flag = slot ? peer_flag1 : peer_flag0;
  __threadfence_system();
  st_release_sys_u32(my_flag, ep);
  (void)spin_wait_epoch(peer_flag, ep, d_abort_flag, d_timed_out, max_spin_cycles);
}

}  // namespace

// ---------------------------------------------------------------------------
// DualGpuComm::Impl
// ---------------------------------------------------------------------------
struct DualGpuComm::Impl {
  int gpus[2] = {0, 1};
  size_t max_payload_bytes = 0;

  // Host-allocated UVA mapped pinned buffers:
  //   small_mb_host[rank][slot] -> small payload + tagged HC words
  //   large_mb_host[rank][slot] -> max_payload_bytes WC mailbox
  //   flags_host                -> cache-line padded atomic flags
  uint8_t* small_mb_host[2][2] = {};
  uint8_t* small_mb_dev[2][2][2] = {};  // [accessing_rank][owner_rank][slot]

  uint8_t* large_mb_host[2][2] = {};
  uint8_t* large_mb_dev[2][2][2] = {};  // [accessing_rank][owner_rank][slot]

  uint32_t* small_flags_host = nullptr;  // 4 * kFlagStrideU32 uint32s: [owner][slot]
  uint32_t* small_flags_dev[2] = {};     // [accessing_rank]

  uint32_t* large_flags_host = nullptr;  // 4 * kLargeBlocks * kFlagStrideU32 uint32s
  uint32_t* large_flags_dev[2] = {};     // [accessing_rank]

  // UVA mapped pinned control words: [0] = abort_flag, [kFlagStrideU32] = timed_out
  uint32_t* ctrl_flags_host = nullptr;
  uint32_t* ctrl_flags_dev[2] = {};
  uint64_t max_spin_cycles[2] = {18000000000ULL, 18000000000ULL};

  // Device-resident monotonic epoch counters (enables 100% CUDA Graph capture!)
  uint32_t* d_epoch_small[2] = {};  // per rank [ordinary, tagged row 0, ..., tagged row 15]
  uint32_t* d_epoch_large[2] = {};

  // Scratch device buffer per GPU for large all_reduce_rmsnorm_bf16
  __nv_bfloat16* d_rmsnorm_scratch[2] = {};
  size_t rmsnorm_scratch_bytes = 0;

  std::atomic<uint64_t> ar_calls{0};
  std::atomic<uint64_t> ar_bytes{0};
  double measured_4kb_us = 0.0;
  bool enable_fp8_prefill_ar = true;
  bool use_small_mb_wb = true;       // Verified 4.15 us 4KB / 7.62 us 16KB RTT (-24% vs WC+fence!)
  uint32_t spin_backoff_ns = 0u;
  bool skip_sys_fence = true;        // PTX 7.0+ st.release.sys.global.u32 is a full system release
  bool enable_coop_hc_ar = true;
  bool enable_tagged_hc = true;
  bool prefetch_hc = true;
  bool enable_l2_prefetch = false;   // Proven faster without speculative L2 prefetch across T=1..16
  int coop_grid_override = 0;        // Optional diagnostic override via AIT_COOP_GRID_OVERRIDE
  int coop_blocks_w8_m1[2][2] = {};  // [rank][is_fp8]
  int coop_blocks_w8_m5[2][2] = {};  // [rank][is_fp8]
  int coop_blocks_w8_tc[2][2] = {};  // [rank][is_fp8]
  int coop_blocks_w4_m1[2] = {};     // [rank]
  int coop_blocks_w4_m5[2] = {};     // [rank]
  int coop_blocks_w4_tc[2] = {};     // [rank]

  int rank_of(int gpu_id) const {
    if (gpu_id == gpus[0]) return 0;
    if (gpu_id == gpus[1]) return 1;
    return -1;
  }

  uint32_t* small_flag_ptr(int accessing_rank, int owner_rank, int slot) const {
    return small_flags_dev[accessing_rank] + (owner_rank * 2 + slot) * kFlagStrideU32;
  }

  uint32_t* large_flag_ptr(int accessing_rank, int owner_rank, int slot) const {
    return large_flags_dev[accessing_rank] + (owner_rank * 2 + slot) * kLargeBlocks * kFlagStrideU32;
  }

  const uint32_t* abort_flag_ptr(int accessing_rank) const {
    return ctrl_flags_dev[accessing_rank];
  }

  uint32_t* timed_out_ptr(int accessing_rank) const {
    return ctrl_flags_dev[accessing_rank] + kFlagStrideU32;
  }
};

DualGpuComm::~DualGpuComm() { shutdown(); }

Status DualGpuComm::init(int gpu0, int gpu1, CommTransport requested, size_t max_payload_bytes) {
  shutdown();
  if (gpu0 == gpu1) {
    return Status::error("DualGpuComm requires two distinct GPU IDs");
  }
  int dev_count = 0;
  auto st = cuda_err(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
  if (!st) return st;
  if (gpu0 < 0 || gpu0 >= dev_count || gpu1 < 0 || gpu1 >= dev_count) {
    return Status::error("DualGpuComm invalid GPU device IDs");
  }

  int p2p01 = 0, p2p10 = 0;
  cudaDeviceCanAccessPeer(&p2p01, gpu0, gpu1);
  cudaDeviceCanAccessPeer(&p2p10, gpu1, gpu0);

  topology_.gpu0 = gpu0;
  topology_.gpu1 = gpu1;
  topology_.p2p_0_to_1 = (p2p01 != 0);
  topology_.p2p_1_to_0 = (p2p10 != 0);

  if (requested == CommTransport::PeerP2P && !(topology_.p2p_0_to_1 && topology_.p2p_1_to_0)) {
    return Status::error("PeerP2P explicitly requested but PCIe P2P is unavailable on these GPUs");
  }
  // On dual RTX 3060 (P2P=0) and by default, use UVA Mapped Pinned-WC Spin-Wait (3.09 us 4KB!).
  topology_.active_transport = CommTransport::PinnedHostWC;

  if (max_payload_bytes < kSmallMaxBytes) max_payload_bytes = kSmallMaxBytes;
  // Align to 4096 bytes
  max_payload_bytes = (max_payload_bytes + 4095ULL) & ~4095ULL;

  impl_ = new Impl();
  impl_->gpus[0] = gpu0;
  impl_->gpus[1] = gpu1;
  impl_->max_payload_bytes = max_payload_bytes;
  if (const char* env_no_fp8 = std::getenv("AIT_DISABLE_FP8_ALLREDUCE");
      env_no_fp8 != nullptr && env_no_fp8[0] == '1') {
    impl_->enable_fp8_prefill_ar = false;
  }
  if (const char* env_wc = std::getenv("AIT_SMALL_MB_WC");
      env_wc != nullptr && env_wc[0] == '1') {
    impl_->use_small_mb_wb = false;
  }
  if (const char* env_wb = std::getenv("AIT_SMALL_MB_WB");
      env_wb != nullptr && env_wb[0] == '0') {
    impl_->use_small_mb_wb = false;
  }
  if (const char* env_bo = std::getenv("AIT_SPIN_BACKOFF_NS");
      env_bo != nullptr && env_bo[0] != '\0') {
    long v = std::strtol(env_bo, nullptr, 10);
    if (v > 0 && v <= 1000) impl_->spin_backoff_ns = static_cast<uint32_t>(v);
  }
  if (const char* env_ff = std::getenv("AIT_FORCE_SYS_FENCE");
      env_ff != nullptr && env_ff[0] == '1') {
    impl_->skip_sys_fence = false;
  }
  if (const char* env_sf = std::getenv("AIT_SKIP_SYS_FENCE");
      env_sf != nullptr && env_sf[0] == '0') {
    impl_->skip_sys_fence = false;
  }
  if (const char* env = std::getenv("AIT_DISABLE_TAGGED_HC");
      env && env[0] == '1') {
    impl_->enable_tagged_hc = false;
  }
  if (const char* env = std::getenv("AIT_DISABLE_HC_PREFETCH"); env && env[0] == '1') {
    impl_->prefetch_hc = false;
  }
  if (const char* env_nc = std::getenv("AIT_DISABLE_COOP_HC_AR");
      env_nc != nullptr && env_nc[0] == '1') {
    impl_->enable_coop_hc_ar = false;
  }
  if (const char* env_lp = std::getenv("AIT_ENABLE_L2_PREFETCH");
      env_lp != nullptr && env_lp[0] == '1') {
    impl_->enable_l2_prefetch = true;
  }
  if (const char* env_cg = std::getenv("AIT_COOP_GRID_OVERRIDE");
      env_cg != nullptr && env_cg[0] != '\0') {
    long v = std::strtol(env_cg, nullptr, 10);
    if (v >= 4 && v <= 256) impl_->coop_grid_override = static_cast<int>(v);
  }

  const unsigned int wc_flags = impl_->use_small_mb_wb
                                    ? (cudaHostAllocMapped | cudaHostAllocPortable)
                                    : (cudaHostAllocMapped | cudaHostAllocWriteCombined | cudaHostAllocPortable);
  const unsigned int flag_flags =
      cudaHostAllocMapped | cudaHostAllocPortable;

  // Ensure both CUDA contexts are initialized with cudaDeviceMapHost
  for (int r = 0; r < 2; ++r) {
    st = cuda_err(cudaSetDevice(impl_->gpus[r]), "cudaSetDevice");
    if (!st) { shutdown(); return st; }
    cudaSetDeviceFlags(cudaDeviceMapHost);
    cudaGetLastError();  // Ignore cudaErrorSetOnActiveProcess if context already active
  }

  // Write-Back cacheable mapped host RAM for large Prefill payloads (> 32 KiB) avoids
  // PCIe uncacheable read stalls (~2.5-3x faster Prefill AllReduce vs Write-Combined!).
  const unsigned int large_flags = cudaHostAllocMapped | cudaHostAllocPortable;

  // Allocate small WC mailboxes (low-latency Decode) & large WB mailboxes (high-BW Prefill)
  for (int owner = 0; owner < 2; ++owner) {
    for (int slot = 0; slot < 2; ++slot) {
      st = cuda_err(cudaHostAlloc(reinterpret_cast<void**>(&impl_->small_mb_host[owner][slot]),
                                  kSmallMaxBytes + kTaggedBytes, wc_flags),
                    "cudaHostAlloc(small_mb)");
      if (!st) { shutdown(); return st; }
      std::memset(impl_->small_mb_host[owner][slot], 0, kSmallMaxBytes + kTaggedBytes);

      st = cuda_err(cudaHostAlloc(reinterpret_cast<void**>(&impl_->large_mb_host[owner][slot]),
                                  max_payload_bytes, large_flags),
                    "cudaHostAlloc(large_mb)");
      if (!st) { shutdown(); return st; }
      std::memset(impl_->large_mb_host[owner][slot], 0, max_payload_bytes);
    }
  }

  // Allocate cache-line-isolated atomic flags
  const size_t small_flags_bytes = 4 * kFlagStrideU32 * sizeof(uint32_t);
  const size_t large_flags_bytes = 4 * kLargeBlocks * kFlagStrideU32 * sizeof(uint32_t);
  st = cuda_err(cudaHostAlloc(reinterpret_cast<void**>(&impl_->small_flags_host),
                              small_flags_bytes, flag_flags),
                "cudaHostAlloc(small_flags)");
  if (!st) { shutdown(); return st; }
  std::memset(impl_->small_flags_host, 0, small_flags_bytes);

  st = cuda_err(cudaHostAlloc(reinterpret_cast<void**>(&impl_->large_flags_host),
                              large_flags_bytes, flag_flags),
                "cudaHostAlloc(large_flags)");
  if (!st) { shutdown(); return st; }
  std::memset(impl_->large_flags_host, 0, large_flags_bytes);

  const size_t ctrl_flags_bytes = 2 * kFlagStrideU32 * sizeof(uint32_t);
  st = cuda_err(cudaHostAlloc(reinterpret_cast<void**>(&impl_->ctrl_flags_host),
                              ctrl_flags_bytes, flag_flags),
                "cudaHostAlloc(ctrl_flags)");
  if (!st) { shutdown(); return st; }
  std::memset(impl_->ctrl_flags_host, 0, ctrl_flags_bytes);

  // Map all pointers into each GPU's address space & allocate per-GPU epoch counters
  for (int r = 0; r < 2; ++r) {
    st = cuda_err(cudaSetDevice(impl_->gpus[r]), "cudaSetDevice");
    if (!st) { shutdown(); return st; }

    int clock_khz = 0;
    if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, impl_->gpus[r]) == cudaSuccess &&
        clock_khz > 0) {
      const uint64_t cycles_10s = static_cast<uint64_t>(clock_khz) * 1000ULL * 10ULL;
      impl_->max_spin_cycles[r] = std::clamp<uint64_t>(cycles_10s, 5000000000ULL, 30000000000ULL);
    }

    for (int owner = 0; owner < 2; ++owner) {
      for (int slot = 0; slot < 2; ++slot) {
        st = cuda_err(cudaHostGetDevicePointer(
                          reinterpret_cast<void**>(&impl_->small_mb_dev[r][owner][slot]),
                          impl_->small_mb_host[owner][slot], 0),
                      "cudaHostGetDevicePointer(small_mb)");
        if (!st) { shutdown(); return st; }

        st = cuda_err(cudaHostGetDevicePointer(
                          reinterpret_cast<void**>(&impl_->large_mb_dev[r][owner][slot]),
                          impl_->large_mb_host[owner][slot], 0),
                      "cudaHostGetDevicePointer(large_mb)");
        if (!st) { shutdown(); return st; }
      }
    }

    st = cuda_err(cudaHostGetDevicePointer(
                      reinterpret_cast<void**>(&impl_->small_flags_dev[r]),
                      impl_->small_flags_host, 0),
                  "cudaHostGetDevicePointer(small_flags)");
    if (!st) { shutdown(); return st; }

    st = cuda_err(cudaHostGetDevicePointer(
                      reinterpret_cast<void**>(&impl_->large_flags_dev[r]),
                      impl_->large_flags_host, 0),
                  "cudaHostGetDevicePointer(large_flags)");
    if (!st) { shutdown(); return st; }

    st = cuda_err(cudaHostGetDevicePointer(
                      reinterpret_cast<void**>(&impl_->ctrl_flags_dev[r]),
                      impl_->ctrl_flags_host, 0),
                  "cudaHostGetDevicePointer(ctrl_flags)");
    if (!st) { shutdown(); return st; }

    st = cuda_err(cudaMalloc(&impl_->d_epoch_small[r], kSmallEpochBytes), "cudaMalloc(epoch_small)");
    if (!st) { shutdown(); return st; }
    st = cuda_err(cudaMemset(impl_->d_epoch_small[r], 0, kSmallEpochBytes), "cudaMemset(epoch_small)");
    if (!st) { shutdown(); return st; }

    st = cuda_err(cudaMalloc(&impl_->d_epoch_large[r], kLargeBlocks * sizeof(uint32_t)),
                  "cudaMalloc(epoch_large)");
    if (!st) { shutdown(); return st; }
    st = cuda_err(cudaMemset(impl_->d_epoch_large[r], 0, kLargeBlocks * sizeof(uint32_t)),
                  "cudaMemset(epoch_large)");
    if (!st) { shutdown(); return st; }

    // Query per-kernel cooperative launch occupancy (full multi-CTA/SM occupancy!)
    int coop_attr = 0;
    int num_sms = 0;
    cudaDeviceGetAttribute(&coop_attr, cudaDevAttrCooperativeLaunch, impl_->gpus[r]);
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, impl_->gpus[r]);
    if (coop_attr != 0 && num_sms >= 4) {
      // Unlock 100 KiB SMEM carveout on sm_86 for TC cooperative kernels
      cudaFuncSetCacheConfig(allreduce_hc_inject_pre_mix_coop_w8_tc_m16_kernel<false>,
                             cudaFuncCachePreferShared);
      cudaFuncSetCacheConfig(allreduce_hc_inject_pre_mix_coop_w8_tc_m16_kernel<true>,
                             cudaFuncCachePreferShared);
      cudaFuncSetCacheConfig(allreduce_hc_inject_pre_mix_coop_w4_tc_m16_kernel,
                             cudaFuncCachePreferShared);
      cudaGetLastError();

      auto query_cap = [&](auto fn, int max_cap, int align_mult) -> int {
        int active = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, 256, 0) != cudaSuccess ||
            active < 1) {
          return 0;
        }
        int total = std::min<int>(max_cap, active * num_sms);
        return (total / align_mult) * align_mult;
      };

      // W8 M=1..5: 128 pairs in W_down, 128 tiles in W_up -> cap at 128 (zero tail wave!)
      impl_->coop_blocks_w8_m1[r][0] =
          query_cap(allreduce_hc_inject_pre_mix_coop_w8_m1_m5_kernel<false, 1>, 128, 4);
      impl_->coop_blocks_w8_m1[r][1] =
          query_cap(allreduce_hc_inject_pre_mix_coop_w8_m1_m5_kernel<true, 1>, 128, 4);
      impl_->coop_blocks_w8_m5[r][0] =
          query_cap(allreduce_hc_inject_pre_mix_coop_w8_m1_m5_kernel<false, 5>, 128, 4);
      impl_->coop_blocks_w8_m5[r][1] =
          query_cap(allreduce_hc_inject_pre_mix_coop_w8_m1_m5_kernel<true, 5>, 128, 4);

      // W8 TC M=6..16: 32 N-tiles x sk_cnt Split-K -> multiple of 32 up to 128!
      impl_->coop_blocks_w8_tc[r][0] =
          query_cap(allreduce_hc_inject_pre_mix_coop_w8_tc_m16_kernel<false>, 128, 32);
      impl_->coop_blocks_w8_tc[r][1] =
          query_cap(allreduce_hc_inject_pre_mix_coop_w8_tc_m16_kernel<true>, 128, 32);

      // W4 M=1..5 & TC M=6..16: 4 N-tiles x sk_cnt Split-K, 32 W_up tiles -> cap M1/M5 to identical
      // 56 CTAs (2 CTAs/SM, sk_cnt=14 -> half Split-K reduce cost, zero W_up tail, guaranteed bit-exact T=1==T=5!)
      const int w4_m1_cap = query_cap(allreduce_hc_inject_pre_mix_coop_w4_m1_m5_kernel<1>, 56, 4);
      const int w4_m5_cap = query_cap(allreduce_hc_inject_pre_mix_coop_w4_m1_m5_kernel<5>, 56, 4);
      const int w4_m15 = std::min(w4_m1_cap, w4_m5_cap);
      impl_->coop_blocks_w4_m1[r] = w4_m15;
      impl_->coop_blocks_w4_m5[r] = w4_m15;
      impl_->coop_blocks_w4_tc[r] =
          query_cap(allreduce_hc_inject_pre_mix_coop_w4_tc_m16_kernel, 84, 4);
    }
  }

  initialized_ = true;

  // Quick 4 KB CUDA-Graph latency self-probe (measures true GPU-to-GPU PHB spin-wait RTT,
  // excluding un-graphed host cudaSetDevice + cudaLaunchKernel CPU overhead!)
  {
    cudaStream_t s0 = nullptr, s1 = nullptr;
    __nv_bfloat16* b0 = nullptr;
    __nv_bfloat16* b1 = nullptr;
    cudaSetDevice(gpu0);
    cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking);
    cudaMalloc(&b0, 4096);
    cudaMemsetAsync(b0, 0, 4096, s0);
    cudaSetDevice(gpu1);
    cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
    cudaMalloc(&b1, 4096);
    cudaMemsetAsync(b1, 0, 4096, s1);
    cudaSetDevice(gpu0);
    cudaStreamSynchronize(s0);
    cudaSetDevice(gpu1);
    cudaStreamSynchronize(s1);

    constexpr int kOpsPerGraph = 40;
    cudaGraph_t g0 = nullptr, g1 = nullptr;
    cudaGraphExec_t e0 = nullptr, e1 = nullptr;
    cudaSetDevice(gpu0);
    cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed);
    for (int i = 0; i < kOpsPerGraph; ++i) all_reduce_sum_bf16(gpu0, b0, 2048, s0);
    cudaStreamEndCapture(s0, &g0);
    cudaGraphInstantiate(&e0, g0, nullptr, nullptr, 0);

    cudaSetDevice(gpu1);
    cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed);
    for (int i = 0; i < kOpsPerGraph; ++i) all_reduce_sum_bf16(gpu1, b1, 2048, s1);
    cudaStreamEndCapture(s1, &g1);
    cudaGraphInstantiate(&e1, g1, nullptr, nullptr, 0);

    for (int i = 0; i < 3; ++i) {
      cudaSetDevice(gpu0); cudaGraphLaunch(e0, s0);
      cudaSetDevice(gpu1); cudaGraphLaunch(e1, s1);
    }
    cudaSetDevice(gpu0); cudaStreamSynchronize(s0);
    cudaSetDevice(gpu1); cudaStreamSynchronize(s1);

    constexpr int kGraphIters = 10;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kGraphIters; ++i) {
      cudaSetDevice(gpu0); cudaGraphLaunch(e0, s0);
      cudaSetDevice(gpu1); cudaGraphLaunch(e1, s1);
    }
    cudaSetDevice(gpu0); cudaStreamSynchronize(s0);
    cudaSetDevice(gpu1); cudaStreamSynchronize(s1);
    auto t1 = std::chrono::steady_clock::now();

    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (kGraphIters * kOpsPerGraph);
    topology_.measured_4kb_rtt_us = us;
    impl_->measured_4kb_us = us;
    impl_->ar_calls.store(0, std::memory_order_relaxed);
    impl_->ar_bytes.store(0, std::memory_order_relaxed);

    cudaSetDevice(gpu0);
    if (e0) cudaGraphExecDestroy(e0);
    if (g0) cudaGraphDestroy(g0);
    cudaFree(b0);
    cudaStreamDestroy(s0);
    cudaSetDevice(gpu1);
    if (e1) cudaGraphExecDestroy(e1);
    if (g1) cudaGraphDestroy(g1);
    cudaFree(b1);
    cudaStreamDestroy(s1);
  }

  return Status::ok();
}

void DualGpuComm::shutdown() {
  if (!impl_) {
    initialized_ = false;
    return;
  }
  for (int r = 0; r < 2; ++r) {
    cudaSetDevice(impl_->gpus[r]);
    if (impl_->d_epoch_small[r]) cudaFree(impl_->d_epoch_small[r]);
    if (impl_->d_epoch_large[r]) cudaFree(impl_->d_epoch_large[r]);
    if (impl_->d_rmsnorm_scratch[r]) cudaFree(impl_->d_rmsnorm_scratch[r]);
  }
  for (int owner = 0; owner < 2; ++owner) {
    for (int slot = 0; slot < 2; ++slot) {
      if (impl_->small_mb_host[owner][slot]) cudaFreeHost(impl_->small_mb_host[owner][slot]);
      if (impl_->large_mb_host[owner][slot]) cudaFreeHost(impl_->large_mb_host[owner][slot]);
    }
  }
  if (impl_->small_flags_host) cudaFreeHost(impl_->small_flags_host);
  if (impl_->large_flags_host) cudaFreeHost(impl_->large_flags_host);
  if (impl_->ctrl_flags_host) cudaFreeHost(impl_->ctrl_flags_host);

  delete impl_;
  impl_ = nullptr;
  initialized_ = false;
}

CommStats DualGpuComm::stats() const {
  CommStats s{};
  if (!impl_) return s;
  s.allreduce_calls = impl_->ar_calls.load(std::memory_order_relaxed);
  s.total_bytes_transferred = impl_->ar_bytes.load(std::memory_order_relaxed);
  s.avg_allreduce_us = impl_->measured_4kb_us;
  return s;
}

Status DualGpuComm::all_reduce_sum_bf16(int gpu_id, void* d_buf, size_t num_elements,
                                        void* cuda_stream) {
  if (!initialized_ || !impl_) return Status::error("DualGpuComm not initialized");
  if (num_elements == 0) return Status::ok();
  const int r = impl_->rank_of(gpu_id);
  if (r < 0) return Status::error("DualGpuComm: unknown gpu_id");
  const int p = 1 - r;

  auto st = cuda_err(cudaSetDevice(gpu_id), "cudaSetDevice");
  if (!st) return st;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

  const size_t total_bytes = num_elements * sizeof(__nv_bfloat16);
  if (total_bytes <= kSmallMaxBytes) {
    allreduce_small_bf16_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(d_buf),
        num_elements,
        impl_->small_mb_dev[r][r][0],
        impl_->small_mb_dev[r][r][1],
        impl_->small_mb_dev[r][p][0],
        impl_->small_mb_dev[r][p][1],
        impl_->small_flag_ptr(r, r, 0),
        impl_->small_flag_ptr(r, r, 1),
        impl_->small_flag_ptr(r, p, 0),
        impl_->small_flag_ptr(r, p, 1),
        impl_->d_epoch_small[r],
        impl_->abort_flag_ptr(r),
        impl_->timed_out_ptr(r),
        impl_->max_spin_cycles[r],
        impl_->spin_backoff_ns,
        impl_->skip_sys_fence);
    st = cuda_err(cudaGetLastError(), "allreduce_small_bf16_kernel");
  } else {
    const size_t max_elems = impl_->max_payload_bytes / sizeof(__nv_bfloat16);
    size_t offset = 0;
    while (offset < num_elements) {
      size_t chunk = (num_elements - offset > max_elems) ? max_elems : (num_elements - offset);
      allreduce_large_bf16_kernel<<<kLargeBlocks, 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(d_buf) + offset,
          chunk,
          impl_->large_mb_dev[r][r][0],
          impl_->large_mb_dev[r][r][1],
          impl_->large_mb_dev[r][p][0],
          impl_->large_mb_dev[r][p][1],
          impl_->large_flag_ptr(r, r, 0),
          impl_->large_flag_ptr(r, r, 1),
          impl_->large_flag_ptr(r, p, 0),
          impl_->large_flag_ptr(r, p, 1),
          impl_->d_epoch_large[r],
          impl_->abort_flag_ptr(r),
          impl_->timed_out_ptr(r),
          impl_->max_spin_cycles[r]);
      st = cuda_err(cudaGetLastError(), "allreduce_large_bf16_kernel");
      if (!st) return st;
      offset += chunk;
    }
  }
  if (!st) return st;
  if (r == 0) {
    impl_->ar_calls.fetch_add(1, std::memory_order_relaxed);
    impl_->ar_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
  }
  return Status::ok();
}

Status DualGpuComm::all_reduce_rmsnorm_bf16(int gpu_id,
                                            const void* d_partial_in,
                                            void* d_residual_inout,
                                            void* d_norm_out,
                                            const void* d_norm_weight,
                                            float eps,
                                            int32_t num_tokens,
                                            int32_t hidden_size,
                                            void* cuda_stream) {
  if (!initialized_ || !impl_) return Status::error("DualGpuComm not initialized");
  if (num_tokens <= 0 || hidden_size <= 0) return Status::ok();
  const int r = impl_->rank_of(gpu_id);
  if (r < 0) return Status::error("DualGpuComm: unknown gpu_id");
  const int p = 1 - r;

  auto st = cuda_err(cudaSetDevice(gpu_id), "cudaSetDevice");
  if (!st) return st;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

  const size_t num_elements = static_cast<size_t>(num_tokens) * hidden_size;
  const size_t total_bytes = num_elements * sizeof(__nv_bfloat16);

  if (total_bytes <= kSmallMaxBytes) {
    allreduce_rmsnorm_small_bf16_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_partial_in),
        reinterpret_cast<__nv_bfloat16*>(d_residual_inout),
        reinterpret_cast<__nv_bfloat16*>(d_norm_out),
        reinterpret_cast<const __nv_bfloat16*>(d_norm_weight),
        eps,
        num_tokens,
        hidden_size,
        impl_->small_mb_dev[r][r][0],
        impl_->small_mb_dev[r][r][1],
        impl_->small_mb_dev[r][p][0],
        impl_->small_mb_dev[r][p][1],
        impl_->small_flag_ptr(r, r, 0),
        impl_->small_flag_ptr(r, r, 1),
        impl_->small_flag_ptr(r, p, 0),
        impl_->small_flag_ptr(r, p, 1),
        impl_->d_epoch_small[r],
        impl_->abort_flag_ptr(r),
        impl_->timed_out_ptr(r),
        impl_->max_spin_cycles[r]);
    st = cuda_err(cudaGetLastError(), "allreduce_rmsnorm_small_bf16_kernel");
  } else {
    // Use d_norm_out as temporary staging buffer for reduced partial (same shape [T, H])
    st = cuda_err(cudaMemcpyAsync(d_norm_out, d_partial_in, total_bytes,
                                  cudaMemcpyDeviceToDevice, stream),
                  "cudaMemcpyAsync(rmsnorm_stage)");
    if (!st) return st;
    st = all_reduce_sum_bf16(gpu_id, d_norm_out, num_elements, cuda_stream);
    if (!st) return st;
    residual_add_rmsnorm_large_bf16_kernel<<<num_tokens, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_norm_out),
        reinterpret_cast<__nv_bfloat16*>(d_residual_inout),
        reinterpret_cast<__nv_bfloat16*>(d_norm_out),
        reinterpret_cast<const __nv_bfloat16*>(d_norm_weight),
        eps,
        hidden_size);
    st = cuda_err(cudaGetLastError(), "residual_add_rmsnorm_large_bf16_kernel");
    return st;
  }
  if (!st) return st;
  if (r == 0) {
    impl_->ar_calls.fetch_add(1, std::memory_order_relaxed);
    impl_->ar_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
  }
  return Status::ok();
}

Status DualGpuComm::all_reduce_hc_inject_bf16(int gpu_id,
                                              const void* d_partial_in,
                                              const void* d_inj_weights,
                                              void* d_hc_stream_inout,
                                              int32_t num_tokens,
                                              int32_t hidden_size,
                                              int32_t hc_count,
                                              void* cuda_stream) {
  if (!initialized_ || !impl_) return Status::error("DualGpuComm not initialized");
  if (num_tokens <= 0 || hidden_size <= 0 || hc_count <= 0) return Status::ok();
  const int r = impl_->rank_of(gpu_id);
  if (r < 0) return Status::error("DualGpuComm: unknown gpu_id");
  const int p = 1 - r;

  auto st = cuda_err(cudaSetDevice(gpu_id), "cudaSetDevice");
  if (!st) return st;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

  const size_t num_elements = static_cast<size_t>(num_tokens) * hidden_size;
  const size_t total_bytes = num_elements * sizeof(__nv_bfloat16);

  if (total_bytes <= kSmallMaxBytes) {
    allreduce_hc_inject_small_bf16_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_partial_in),
        reinterpret_cast<const float*>(d_inj_weights),
        reinterpret_cast<__nv_bfloat16*>(d_hc_stream_inout),
        num_tokens,
        hidden_size,
        hc_count,
        impl_->small_mb_dev[r][r][0],
        impl_->small_mb_dev[r][r][1],
        impl_->small_mb_dev[r][p][0],
        impl_->small_mb_dev[r][p][1],
        impl_->small_flag_ptr(r, r, 0),
        impl_->small_flag_ptr(r, r, 1),
        impl_->small_flag_ptr(r, p, 0),
        impl_->small_flag_ptr(r, p, 1),
        impl_->d_epoch_small[r],
        impl_->abort_flag_ptr(r),
        impl_->timed_out_ptr(r),
        impl_->max_spin_cycles[r],
        impl_->spin_backoff_ns,
        impl_->skip_sys_fence);
    st = cuda_err(cudaGetLastError(), "allreduce_hc_inject_small_bf16_kernel");
  } else if (impl_->enable_fp8_prefill_ar && num_tokens >= 32 && (hidden_size >= 128) &&
             ((hidden_size & 127) == 0)) {
    const size_t bytes_per_tok =
        static_cast<size_t>(hidden_size) + static_cast<size_t>(hidden_size >> 7) * sizeof(uint16_t);
    const size_t usable_mb =
        (impl_->max_payload_bytes > 512ULL) ? (impl_->max_payload_bytes - 512ULL) : impl_->max_payload_bytes;
    // Each block has kFlagStrideU32 window signals in each mailbox slot.
    constexpr size_t limit = static_cast<size_t>(kLargeBlocks) * kFlagStrideU32 * kPrefillWindow * 4096;
    const int32_t max_toks = static_cast<int32_t>(
        std::min(usable_mb / bytes_per_tok, limit / static_cast<size_t>(hidden_size)));
    if (max_toks == 0) return Status::error("FP8 exchange requires room for at least one row");
    int32_t t_off = 0;
    while (t_off < num_tokens) {
      int32_t t_chunk = (num_tokens - t_off > max_toks) ? max_toks : (num_tokens - t_off);
      auto launch = [&]<bool kQwen>() {
        allreduce_hc_inject_large_fp8_kernel<kQwen><<<kLargeBlocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_partial_in) +
                static_cast<size_t>(t_off) * hidden_size,
            reinterpret_cast<const float*>(d_inj_weights) + static_cast<size_t>(t_off) * hc_count,
            reinterpret_cast<__nv_bfloat16*>(d_hc_stream_inout) +
                static_cast<size_t>(t_off) * hc_count * hidden_size,
            t_chunk,
            hidden_size,
            hc_count,
            impl_->large_mb_dev[r][r][0],
            impl_->large_mb_dev[r][r][1],
            impl_->large_mb_dev[r][p][0],
            impl_->large_mb_dev[r][p][1],
            impl_->large_flag_ptr(r, r, 0),
            impl_->large_flag_ptr(r, r, 1),
            impl_->large_flag_ptr(r, p, 0),
            impl_->large_flag_ptr(r, p, 1),
            impl_->d_epoch_large[r],
            impl_->abort_flag_ptr(r),
            impl_->timed_out_ptr(r),
            impl_->max_spin_cycles[r], impl_->skip_sys_fence);
      };
      if (hidden_size == 2048 && hc_count == 4) launch.template operator()<true>();
      else launch.template operator()<false>();
      st = cuda_err(cudaGetLastError(), "allreduce_hc_inject_large_fp8_kernel");
      if (!st) return st;
      t_off += t_chunk;
    }
  } else {
    const int32_t max_toks =
        static_cast<int32_t>(impl_->max_payload_bytes / (static_cast<size_t>(hidden_size) * 2));
    int32_t t_off = 0;
    while (t_off < num_tokens) {
      int32_t t_chunk = (num_tokens - t_off > max_toks) ? max_toks : (num_tokens - t_off);
      allreduce_hc_inject_large_bf16_kernel<<<kLargeBlocks, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(d_partial_in) + static_cast<size_t>(t_off) * hidden_size,
          reinterpret_cast<const float*>(d_inj_weights) + static_cast<size_t>(t_off) * hc_count,
          reinterpret_cast<__nv_bfloat16*>(d_hc_stream_inout) +
              static_cast<size_t>(t_off) * hc_count * hidden_size,
          t_chunk,
          hidden_size,
          hc_count,
          impl_->large_mb_dev[r][r][0],
          impl_->large_mb_dev[r][r][1],
          impl_->large_mb_dev[r][p][0],
          impl_->large_mb_dev[r][p][1],
          impl_->large_flag_ptr(r, r, 0),
          impl_->large_flag_ptr(r, r, 1),
          impl_->large_flag_ptr(r, p, 0),
          impl_->large_flag_ptr(r, p, 1),
          impl_->d_epoch_large[r],
          impl_->abort_flag_ptr(r),
          impl_->timed_out_ptr(r),
          impl_->max_spin_cycles[r]);
      st = cuda_err(cudaGetLastError(), "allreduce_hc_inject_large_bf16_kernel");
      if (!st) return st;
      t_off += t_chunk;
    }
  }
  if (!st) return st;
  if (r == 0) {
    impl_->ar_calls.fetch_add(1, std::memory_order_relaxed);
    impl_->ar_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
  }
  return Status::ok();
}

Status DualGpuComm::all_reduce_hc_inject_pre_mix_bf16(int gpu_id,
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
                                                      bool match_solo) {
  if (!initialized_ || !impl_) return Status::error("DualGpuComm not initialized");
  if (num_tokens <= 0) return Status::ok();
  const int32_t H = next_hc.hidden_size;
  const int32_t HC = next_hc.hc_count;
  const int32_t lowrank = next_hc.hc_lowrank;
  if (H <= 0 || HC <= 0 || next_hc.hc_norm.empty() || d_next_x_out.empty()) {
    return Status::error("DualGpuComm::all_reduce_hc_inject_pre_mix_bf16: invalid args");
  }
  const int r = impl_->rank_of(gpu_id);
  if (r < 0) return Status::error("DualGpuComm: unknown gpu_id");
  const int p = 1 - r;

  auto st = cuda_err(cudaSetDevice(gpu_id), "cudaSetDevice");
  if (!st) return st;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  const size_t total_bytes = static_cast<size_t>(num_tokens) * H * sizeof(__nv_bfloat16);

  const bool ptr16_ok = ((reinterpret_cast<uintptr_t>(d_partial_in) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(d_hc_stream_inout) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(workspace) & 15u) == 0);

  // For 2..5 rows on the dedicated pair, the tagged exchange with
  // separate projections is faster than stopping the grid at each phase.
  // Continuous batches of 6..16 rows also need solo-order GEMV. Preserve
  // the existing cooperative tensor-core path for other large batches.
  const bool tagged = impl_->enable_tagged_hc && impl_->use_small_mb_wb && impl_->skip_sys_fence;
  const auto scheme = next_hc.input_mix_down.scheme;
  const bool packed = scheme == next_hc.input_mix_up.scheme &&
                      (scheme == QuantScheme::MarlinW4A16_G64 ||
                       (scheme == QuantScheme::W8A16_G128 &&
                        next_hc.input_mix_down.qweight.dtype == DType::INT8 &&
                        next_hc.input_mix_up.qweight.dtype == DType::INT8));
  const bool solo_gemv = (match_solo && num_tokens > 5 && num_tokens <= kernels::kMaxSoloOrderRows) ||
                         (tagged && packed && num_tokens <= 5);
  if (!solo_gemv && impl_->enable_coop_hc_ar && ptr16_ok &&
      num_tokens >= 2 && num_tokens <= 16 && HC == 4 && H == 2048 && lowrank == 256 &&
      workspace != nullptr && workspace_bytes >= kCoopMinWsBytes &&
      next_hc.input_mix_down.bias.empty() && next_hc.input_mix_up.bias.empty()) {
    const auto dn_sch = next_hc.input_mix_down.scheme;
    const auto up_sch = next_hc.input_mix_up.scheme;
    const bool both_w4 =
        (dn_sch == QuantScheme::MarlinW4A16_G64 || dn_sch == QuantScheme::MarlinW4A16_G128) &&
        (up_sch == QuantScheme::MarlinW4A16_G64 || up_sch == QuantScheme::MarlinW4A16_G128);
    const bool both_w8 =
        (dn_sch == QuantScheme::W8A16_G128 || dn_sch == QuantScheme::W8A16_PerChannel) &&
        (up_sch == QuantScheme::W8A16_G128 || up_sch == QuantScheme::W8A16_PerChannel) &&
        (next_hc.input_mix_down.qweight.dtype == next_hc.input_mix_up.qweight.dtype) &&
        (next_hc.input_mix_down.qweight.dtype == DType::INT8 ||
         next_hc.input_mix_down.qweight.dtype == DType::FP8_E4M3) &&
        ((reinterpret_cast<uintptr_t>(next_hc.input_mix_down.qweight.data) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(next_hc.input_mix_up.qweight.data) & 15u) == 0);

    if (both_w4 || both_w8) {
      CoopHcArParams P{};
      P.d_partial_in = reinterpret_cast<const __nv_bfloat16*>(d_partial_in);
      P.d_prev_inj_weights = reinterpret_cast<const float*>(d_prev_inj_weights);
      P.d_hc_stream_inout = reinterpret_cast<__nv_bfloat16*>(d_hc_stream_inout);
      P.d_hc_norm_w = next_hc.hc_norm.data;
      P.norm_w_fp32 = (next_hc.hc_norm.dtype == DType::FP32);
      P.d_next_inj_w = next_hc.block_inject_weight.empty()
                           ? nullptr
                           : next_hc.block_inject_weight.as<__nv_bfloat16>();
      P.d_next_inj_out = d_next_inj_out.empty() ? nullptr : d_next_inj_out.data;
      P.next_inj_fp32 = d_next_inj_out.empty() || (d_next_inj_out.dtype == DType::FP32);
      P.d_next_x_out = d_next_x_out.as<__nv_bfloat16>();
      P.eps = rms_eps;
      P.num_tokens = num_tokens;
      P.w_down_q = next_hc.input_mix_down.qweight.data;
      P.w_down_s = next_hc.input_mix_down.scales.data;
      P.w_down_s_dt = next_hc.input_mix_down.scales.dtype;
      P.w_down_g = both_w4
                       ? ((next_hc.input_mix_down.group_size > 0)
                              ? next_hc.input_mix_down.group_size
                              : ((dn_sch == QuantScheme::MarlinW4A16_G64) ? 64 : 128))
                       : ((dn_sch == QuantScheme::W8A16_PerChannel) ? -1
                                                                    : next_hc.input_mix_down.group_size);
      P.w_up_q = next_hc.input_mix_up.qweight.data;
      P.w_up_s = next_hc.input_mix_up.scales.data;
      P.w_up_s_dt = next_hc.input_mix_up.scales.dtype;
      P.w_up_g = both_w4
                     ? ((next_hc.input_mix_up.group_size > 0)
                            ? next_hc.input_mix_up.group_size
                            : ((up_sch == QuantScheme::MarlinW4A16_G64) ? 64 : 128))
                     : ((up_sch == QuantScheme::W8A16_PerChannel) ? -1
                                                                  : next_hc.input_mix_up.group_size);
      P.w_down_bytes = both_w4 ? (1024ULL * 1024ULL) : (2048ULL * 1024ULL);
      P.enable_l2_prefetch = impl_->enable_l2_prefetch;
      P.ws = reinterpret_cast<uint8_t*>(workspace);
      P.my_mb0 = impl_->small_mb_dev[r][r][0];
      P.my_mb1 = impl_->small_mb_dev[r][r][1];
      P.peer_mb0 = impl_->small_mb_dev[r][p][0];
      P.peer_mb1 = impl_->small_mb_dev[r][p][1];
      P.my_flag0 = impl_->small_flag_ptr(r, r, 0);
      P.my_flag1 = impl_->small_flag_ptr(r, r, 1);
      P.peer_flag0 = impl_->small_flag_ptr(r, p, 0);
      P.peer_flag1 = impl_->small_flag_ptr(r, p, 1);
      P.d_epoch = impl_->d_epoch_small[r];
      P.d_abort_flag = impl_->abort_flag_ptr(r);
      P.d_timed_out = impl_->timed_out_ptr(r);
      P.max_spin_cycles = impl_->max_spin_cycles[r];
      P.spin_backoff_ns = impl_->spin_backoff_ns;
      P.skip_fence = impl_->skip_sys_fence;

      const bool g_ok = both_w4
                            ? ((P.w_down_g == 64 || P.w_down_g == 128) &&
                               (P.w_up_g == 64 || P.w_up_g == 128))
                            : ((P.w_down_g <= 0 || P.w_down_g >= 8192 ||
                                (P.w_down_g >= 64 && (P.w_down_g & 63) == 0)) &&
                               (P.w_up_g <= 0 || P.w_up_g >= 256 ||
                                (P.w_up_g >= 64 && (P.w_up_g & 63) == 0)));
      if (g_ok) {
        const void* func = nullptr;
        int launch_blocks = 0;
        int sk_div = 0;  // 0 = no d_sk; 4 = W4 Split-K; 32 = W8 TC Split-K
        if (both_w4) {
          sk_div = 4;
          if (num_tokens == 1) {
            func = reinterpret_cast<const void*>(allreduce_hc_inject_pre_mix_coop_w4_m1_m5_kernel<1>);
            launch_blocks = impl_->coop_blocks_w4_m1[r];
          } else if (num_tokens <= 5) {
            func = reinterpret_cast<const void*>(allreduce_hc_inject_pre_mix_coop_w4_m1_m5_kernel<5>);
            launch_blocks = impl_->coop_blocks_w4_m5[r];
          } else {
            func = reinterpret_cast<const void*>(allreduce_hc_inject_pre_mix_coop_w4_tc_m16_kernel);
            launch_blocks = impl_->coop_blocks_w4_tc[r];
          }
        } else {
          const int fp8_idx = (next_hc.input_mix_down.qweight.dtype == DType::FP8_E4M3) ? 1 : 0;
          if (num_tokens == 1) {
            func = fp8_idx
                       ? reinterpret_cast<const void*>(allreduce_hc_inject_pre_mix_coop_w8_m1_m5_kernel<true, 1>)
                       : reinterpret_cast<const void*>(allreduce_hc_inject_pre_mix_coop_w8_m1_m5_kernel<false, 1>);
            launch_blocks = impl_->coop_blocks_w8_m1[r][fp8_idx];
          } else if (num_tokens <= 5) {
            // For FP8 T<=5, Fast Path 2 dispatches quant_linear_bf16 (different reduction order),
            // so route FP8 T<=5 through Fast Path 2 as well for 100% K=0 == K=4 bit-exactness!
            if (fp8_idx == 0) {
              func = reinterpret_cast<const void*>(allreduce_hc_inject_pre_mix_coop_w8_m1_m5_kernel<false, 5>);
              launch_blocks = impl_->coop_blocks_w8_m5[r][0];
            }
          } else {
            sk_div = 32;
            func = fp8_idx
                       ? reinterpret_cast<const void*>(allreduce_hc_inject_pre_mix_coop_w8_tc_m16_kernel<true>)
                       : reinterpret_cast<const void*>(allreduce_hc_inject_pre_mix_coop_w8_tc_m16_kernel<false>);
            launch_blocks = impl_->coop_blocks_w8_tc[r][fp8_idx];
          }
        }
        if (impl_->coop_grid_override > 0 && launch_blocks > 0) {
          const int align_m = (sk_div > 0) ? sk_div : 4;
          const int req = (std::min(impl_->coop_grid_override, launch_blocks) / align_m) * align_m;
          if (req >= align_m) launch_blocks = req;
        }
        if (sk_div > 0 && launch_blocks >= sk_div) {
          const size_t sk_avail = (workspace_bytes > kCoopWsSkOff) ? (workspace_bytes - kCoopWsSkOff) : 0ULL;
          const size_t slice_bytes = static_cast<size_t>(num_tokens) * 256ULL * sizeof(float);
          const int max_sk = (slice_bytes > 0) ? static_cast<int>(sk_avail / slice_bytes) : 0;
          launch_blocks = std::min<int>(launch_blocks, max_sk * sk_div);
        }
        // For W4A16 T<=5, require exact 56 CTAs (sk_cnt=14) matching internal::hc_w4a16_down_silu
        // so T=1 (Fast Path 2) and T=2..5 (Coop) share identical Split-K reduction order (bit-exact K=0==K=4!).
        if (both_w4 && num_tokens <= 5 && launch_blocks != 56) {
          launch_blocks = 0;
        }
        if (launch_blocks >= ((sk_div > 0) ? sk_div : 4)) {
          void* args[] = {&P};
          dim3 grid_dim(static_cast<unsigned int>(launch_blocks), 1, 1);
          dim3 blk_dim(256, 1, 1);
          st = cuda_err(cudaLaunchCooperativeKernel(func, grid_dim, blk_dim, args, 0, stream),
                        "allreduce_hc_inject_pre_mix_coop_kernel");
          if (!st) return st;
          if (r == 0) {
            impl_->ar_calls.fetch_add(1, std::memory_order_relaxed);
            impl_->ar_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
          }
          return Status::ok();
        }
      }
    }
  }

  // Fast Path 2 (Design A / BF16 / non-cooperative fallback for T <= 16, HC=4, H=2048):
  // One CTA per tagged row, or a single CTA for the ordinary mailbox.
  if (ptr16_ok && num_tokens >= 1 && num_tokens <= 16 && HC == 4 && H == 2048 && lowrank <= 512 &&
      workspace != nullptr) {
    const size_t hn_bytes = (static_cast<size_t>(num_tokens) * 8192 * 2 + 255ULL) & ~255ULL;
    const size_t down_bytes = (static_cast<size_t>(num_tokens) * lowrank * 2 + 255ULL) & ~255ULL;
    if (workspace_bytes >= hn_bytes + down_bytes + 65536ULL) {
      uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
      TensorView h_norm = TensorView::make_contiguous(
          ws, {num_tokens, 8192}, DType::BF16, MemorySpace::Device, static_cast<int8_t>(gpu_id));
      const bool emit_f16 =
          (num_tokens >= 2 && num_tokens <= kernels::kDecodeTileRows &&
           next_hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G64 &&
           workspace_bytes >= 2 * hn_bytes + down_bytes + 65536ULL);
      __half* h_norm_f16 = emit_f16 ? reinterpret_cast<__half*>(ws + hn_bytes) : nullptr;
      const size_t hn_total_bytes = emit_f16 ? (2 * hn_bytes) : hn_bytes;
      const auto& down = next_hc.input_mix_down.qweight;
      const auto& up = next_hc.input_mix_up.qweight;
      const size_t bytes = down.nbytes();
      const bool prefetch = num_tokens <= (bytes == (1U << 20) ? 6 : 4) &&
                            impl_->prefetch_hc && packed && lowrank == 256 &&
                            down.data && up.data && up.nbytes() == bytes &&
                            (bytes == (1U << 20) || bytes == (2U << 20));
      auto launch = [&]<bool kTagged, bool kMulti = false>() {
        // Split the launch between PCIe rows and speculative reads.
        const int rows = (kMulti ? num_tokens : 1) + (kTagged && prefetch ? (kMulti ? 17 : 41) : 0);
        allreduce_hc_inject_norm_inject_small_kernel<kTagged, kMulti><<<rows, 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_partial_in),
            reinterpret_cast<const float*>(d_prev_inj_weights),
            reinterpret_cast<__nv_bfloat16*>(d_hc_stream_inout),
            next_hc.hc_norm.data,
            next_hc.hc_norm.dtype == DType::FP32,
            next_hc.block_inject_weight.empty() ? nullptr : next_hc.block_inject_weight.as<__nv_bfloat16>(),
            h_norm.as<__nv_bfloat16>(),
            d_next_inj_out.empty() ? nullptr : d_next_inj_out.data,
            d_next_inj_out.empty() || (d_next_inj_out.dtype == DType::FP32),
            rms_eps,
            num_tokens,
            impl_->small_mb_dev[r][r][0],
            impl_->small_mb_dev[r][r][1],
            impl_->small_mb_dev[r][p][0],
            impl_->small_mb_dev[r][p][1],
            impl_->small_flag_ptr(r, r, 0),
            impl_->small_flag_ptr(r, r, 1),
            impl_->small_flag_ptr(r, p, 0),
            impl_->small_flag_ptr(r, p, 1),
            impl_->d_epoch_small[r],
            impl_->abort_flag_ptr(r),
            impl_->timed_out_ptr(r),
            impl_->max_spin_cycles[r],
            impl_->spin_backoff_ns,
            impl_->skip_sys_fence, down.as<uint8_t>(), up.as<uint8_t>(), static_cast<int>(bytes),
            h_norm_f16);
      };
      // In-place FP32 injection is row-local. A packed BF16 result could
      // overwrite another CTA's FP32 input, so retain the serial fallback.
      const bool row_local = d_next_inj_out.empty() || d_next_inj_out.dtype == DType::FP32 ||
                             d_next_inj_out.data != d_prev_inj_weights;
      if (tagged && num_tokens == 1) {
        launch.template operator()<true>();
      } else if (tagged && row_local && num_tokens <= kTaggedRows) {
        launch.template operator()<true, true>();
      } else {
        launch.template operator()<false>();
      }
      st = cuda_err(cudaGetLastError(), "allreduce_hc_inject_norm_inject_small_kernel");
      if (!st) return st;
      if (r == 0) {
        impl_->ar_calls.fetch_add(1, std::memory_order_relaxed);
        impl_->ar_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
      }
      return ait::kernels::ops::hc_pre_mix_from_hnorm_bf16(
          h_norm, next_hc, d_next_x_out, ws + hn_total_bytes, workspace_bytes - hn_total_bytes,
          cuda_stream, match_solo, h_norm_f16);
    }
  }

  // Fast Path 3A (Phase 3C — Large Prefill T >= 32 Fused AllReduce + HC-4 Inject + Norm-Quant + NextInj!):
  // Eliminates 79x 33.55 MB = 2.65 GB redundant d_hc HBM re-reads + 79 launches per 2048-tok chunk!
  const auto i8_pol = get_int8_prefill_policy();
  const bool both_w8_i8 =
      (next_hc.input_mix_down.scheme == QuantScheme::W8A16_G128 ||
       next_hc.input_mix_down.scheme == QuantScheme::W8A16_PerChannel) &&
      (next_hc.input_mix_up.scheme == QuantScheme::W8A16_G128 ||
       next_hc.input_mix_up.scheme == QuantScheme::W8A16_PerChannel) &&
      next_hc.input_mix_down.qweight.dtype == DType::INT8 &&
      next_hc.input_mix_up.qweight.dtype == DType::INT8;
  const bool both_w4_g64 =
      next_hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G64 &&
      next_hc.input_mix_up.scheme == QuantScheme::MarlinW4A16_G64 &&
      (next_hc.input_mix_down.group_size == 64 || next_hc.input_mix_down.group_size == 0) &&
      (next_hc.input_mix_up.group_size == 64 || next_hc.input_mix_up.group_size == 0);
  const bool both_quant_hc =
      both_w8_i8 ||
      ((next_hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G64 ||
        next_hc.input_mix_down.scheme == QuantScheme::MarlinW4A16_G128) &&
       (next_hc.input_mix_up.scheme == QuantScheme::MarlinW4A16_G64 ||
        next_hc.input_mix_up.scheme == QuantScheme::MarlinW4A16_G128));
  const bool row_local_prefill = d_next_inj_out.empty() || d_next_inj_out.dtype == DType::FP32 ||
                                 d_next_inj_out.data != d_prev_inj_weights;

  if (i8_pol.fused_ar_hc && impl_->enable_fp8_prefill_ar && ptr16_ok && row_local_prefill &&
      num_tokens >= 64 && H == 2048 && HC == 4 && lowrank == 256 &&
      next_hc.input_mix_up.bias.empty() && both_quant_hc && workspace != nullptr) {
    const int32_t hnorm_mode =
        (num_tokens >= 64 && i8_pol.enabled && i8_pol.dense_w8 && both_w8_i8)
            ? 1
            : ((num_tokens >= 64 && i8_pol.enabled && i8_pol.dense_w4 && both_w4_g64) ? 2 : 0);
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t hn_bytes = align256(static_cast<size_t>(num_tokens) * 8192ULL *
                                     (hnorm_mode == 0 ? sizeof(__half) : sizeof(int8_t)));
    const size_t hn_sc_bytes =
        (hnorm_mode == 0)
            ? 0ULL
            : align256(static_cast<size_t>(num_tokens) *
                       static_cast<size_t>(hnorm_mode == 1 ? 64 : 128) * sizeof(float));
    const size_t dn_req_bytes =
        (hnorm_mode == 0)
            ? align256(static_cast<size_t>(num_tokens) * 256ULL * sizeof(__half))
            : (align256(static_cast<size_t>(num_tokens) * 256ULL) +
               align256(static_cast<size_t>(num_tokens) *
                        static_cast<size_t>(hnorm_mode == 1 ? 2 : 4) * sizeof(float)));

    const size_t bytes_per_tok = 2048ULL + 16ULL * sizeof(uint16_t);
    const size_t usable_mb =
        (impl_->max_payload_bytes > 512ULL) ? (impl_->max_payload_bytes - 512ULL) : impl_->max_payload_bytes;
    constexpr size_t kLimit = static_cast<size_t>(kLargeBlocks) * kFlagStrideU32 * kPrefillWindow * 4096;
    const int32_t max_toks = static_cast<int32_t>(
        std::min<size_t>(usable_mb / bytes_per_tok, kLimit / size_t{2048}));

    if (num_tokens <= max_toks && workspace_bytes >= hn_bytes + hn_sc_bytes + dn_req_bytes) {
      uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
      void* h_norm_ptr = static_cast<void*>(ws);
      float* h_norm_scales = (hnorm_mode == 0) ? nullptr : reinterpret_cast<float*>(ws + hn_bytes);
      void* rem_ws = ws + hn_bytes + hn_sc_bytes;
      const size_t rem_bytes = workspace_bytes - (hn_bytes + hn_sc_bytes);

      const bool norm_fp32 = (next_hc.hc_norm.dtype == DType::FP32);
      const bool next_inj_fp32 = d_next_inj_out.empty() || (d_next_inj_out.dtype == DType::FP32);
      const __nv_bfloat16* next_inj_w =
          next_hc.block_inject_weight.empty() ? nullptr : next_hc.block_inject_weight.as<__nv_bfloat16>();
      void* next_inj_dst = d_next_inj_out.empty() ? nullptr : d_next_inj_out.data;

      auto launch_fused = [&]<int kMode, bool kNF32, bool kIF32>() {
        allreduce_hc_inject_norm_quant_large_fp8_kernel<kMode, kNF32, kIF32>
            <<<kLargeBlocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(d_partial_in),
                reinterpret_cast<const float*>(d_prev_inj_weights),
                reinterpret_cast<__nv_bfloat16*>(d_hc_stream_inout),
                next_hc.hc_norm.data,
                next_inj_w,
                h_norm_ptr,
                h_norm_scales,
                next_inj_dst,
                rms_eps,
                num_tokens,
                impl_->large_mb_dev[r][r][0],
                impl_->large_mb_dev[r][r][1],
                impl_->large_mb_dev[r][p][0],
                impl_->large_mb_dev[r][p][1],
                impl_->large_flag_ptr(r, r, 0),
                impl_->large_flag_ptr(r, r, 1),
                impl_->large_flag_ptr(r, p, 0),
                impl_->large_flag_ptr(r, p, 1),
                impl_->d_epoch_large[r],
                impl_->abort_flag_ptr(r),
                impl_->timed_out_ptr(r),
                impl_->max_spin_cycles[r],
                impl_->skip_sys_fence);
      };
      auto dispatch_norm = [&]<int kMode>() {
        if (norm_fp32) {
          if (next_inj_fp32) launch_fused.template operator()<kMode, true, true>();
          else launch_fused.template operator()<kMode, true, false>();
        } else {
          if (next_inj_fp32) launch_fused.template operator()<kMode, false, true>();
          else launch_fused.template operator()<kMode, false, false>();
        }
      };
      if (hnorm_mode == 1) dispatch_norm.template operator()<1>();
      else if (hnorm_mode == 2) dispatch_norm.template operator()<2>();
      else dispatch_norm.template operator()<0>();

      st = cuda_err(cudaGetLastError(), "allreduce_hc_inject_norm_quant_large_fp8_kernel");
      if (!st) return st;
      if (r == 0) {
        impl_->ar_calls.fetch_add(1, std::memory_order_relaxed);
        impl_->ar_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
      }
      return ait::kernels::ops::hc_pre_mix_from_hnorm_prefill(
          h_norm_ptr, h_norm_scales, hnorm_mode, next_hc, d_next_x_out,
          num_tokens, rem_ws, rem_bytes, cuda_stream);
    }
  }

  // Fallback Path 3B (Unfused Large Prefill T > 16 or non-standard HC geometry):
  // Safe even when d_prev_inj_weights == d_next_inj_out.data since step 1 finishes before step 2 writes!
  st = all_reduce_hc_inject_bf16(gpu_id, d_partial_in, d_prev_inj_weights, d_hc_stream_inout,
                                 num_tokens, H, HC, cuda_stream);
  if (!st) return st;
  TensorView hc_view = TensorView::make_contiguous(
      d_hc_stream_inout, {num_tokens, HC * H}, DType::BF16,
      MemorySpace::Device, static_cast<int8_t>(gpu_id));
  if (num_tokens >= 64 && i8_pol.enabled &&
      ((both_w8_i8 && i8_pol.dense_w8) || (both_w4_g64 && i8_pol.dense_w4))) {
    return ait::kernels::ops::hc_pre_mix_prefill_int8_bf16(
        hc_view, next_hc, d_next_x_out, d_next_inj_out, rms_eps, workspace, workspace_bytes,
        cuda_stream);
  }
  return ait::kernels::ops::hc_pre_mix_bf16(
      hc_view, next_hc, d_next_x_out, d_next_inj_out, rms_eps, workspace, workspace_bytes,
      cuda_stream, match_solo);
}

Status DualGpuComm::all_gather_bf16(int gpu_id,
                                    const void* d_local_in,
                                    void* d_gathered_out,
                                    size_t local_num_elements,
                                    void* cuda_stream,
                                    bool rank0_only) {
  if (!initialized_ || !impl_) return Status::error("DualGpuComm not initialized");
  if (local_num_elements == 0) return Status::ok();
  const int r = impl_->rank_of(gpu_id);
  if (r < 0) return Status::error("DualGpuComm: unknown gpu_id");
  const int p = 1 - r;

  auto st = cuda_err(cudaSetDevice(gpu_id), "cudaSetDevice");
  if (!st) return st;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

  const size_t local_bytes = local_num_elements * sizeof(__nv_bfloat16);
  if (local_bytes <= kSmallMaxBytes) {
    allgather_small_bf16_kernel<<<1, 256, 0, stream>>>(
        r,
        reinterpret_cast<const __nv_bfloat16*>(d_local_in),
        reinterpret_cast<__nv_bfloat16*>(d_gathered_out),
        local_num_elements,
        impl_->small_mb_dev[r][r][0],
        impl_->small_mb_dev[r][r][1],
        impl_->small_mb_dev[r][p][0],
        impl_->small_mb_dev[r][p][1],
        impl_->small_flag_ptr(r, r, 0),
        impl_->small_flag_ptr(r, r, 1),
        impl_->small_flag_ptr(r, p, 0),
        impl_->small_flag_ptr(r, p, 1),
        impl_->d_epoch_small[r],
        impl_->abort_flag_ptr(r),
        impl_->timed_out_ptr(r),
        impl_->max_spin_cycles[r]);
    st = cuda_err(cudaGetLastError(), "allgather_small_bf16_kernel");
  } else {
    const size_t max_elems = impl_->max_payload_bytes / sizeof(__nv_bfloat16);
    if (local_num_elements <= max_elems) {
      allgather_large_bf16_kernel<<<kLargeBlocks, 256, 0, stream>>>(
          r, rank0_only,
          reinterpret_cast<const __nv_bfloat16*>(d_local_in),
          reinterpret_cast<__nv_bfloat16*>(d_gathered_out),
          local_num_elements,
          impl_->large_mb_dev[r][r][0],
          impl_->large_mb_dev[r][r][1],
          impl_->large_mb_dev[r][p][0],
          impl_->large_mb_dev[r][p][1],
          impl_->large_flag_ptr(r, r, 0),
          impl_->large_flag_ptr(r, r, 1),
          impl_->large_flag_ptr(r, p, 0),
          impl_->large_flag_ptr(r, p, 1),
          impl_->d_epoch_large[r],
          impl_->abort_flag_ptr(r),
          impl_->timed_out_ptr(r),
          impl_->max_spin_cycles[r]);
      st = cuda_err(cudaGetLastError(), "allgather_large_bf16_kernel");
    } else {
      // Chunked large AllGather (e.g., batched lm_head logits > 16 MB)
      __nv_bfloat16* out_base = reinterpret_cast<__nv_bfloat16*>(d_gathered_out);
      const __nv_bfloat16* in_base = reinterpret_cast<const __nv_bfloat16*>(d_local_in);
      size_t off = 0;
      while (off < local_num_elements) {
        size_t chunk = (local_num_elements - off > max_elems) ? max_elems : (local_num_elements - off);
        // Copy chunk via large_mb by launching with shifted dst pointers:
        // Note: allgather_large places rank0 at dst[0..chunk) and rank1 at dst[chunk..2*chunk),
        // so for contiguous [rank0_full, rank1_full] layout we do local copy + peer copy.
        __nv_bfloat16* my_dst = out_base + (r == 0 ? 0 : local_num_elements) + off;
        __nv_bfloat16* peer_dst = out_base + (r == 0 ? local_num_elements : 0) + off;
        st = cuda_err(cudaMemcpyAsync(my_dst, in_base + off, chunk * sizeof(__nv_bfloat16),
                                      cudaMemcpyDeviceToDevice, stream),
                      "allgather_chunk_local");
        if (!st) return st;
        // Stage chunk into mailbox, sync, read peer chunk into peer_dst via barrier
        // Use small/large allgather into a 2-chunk view only when chunk == local_num_elements;
        // here we reuse allgather_large with a 2*chunk temp? Better: write dedicated peer-exchange!
        // Simple & exact: copy local -> large_mb[r][0], barrier, copy large_mb[p][0] -> peer_dst, barrier.
        st = cuda_err(cudaMemcpyAsync(impl_->large_mb_dev[r][r][0], in_base + off,
                                      chunk * sizeof(__nv_bfloat16),
                                      cudaMemcpyDeviceToDevice, stream),
                      "allgather_chunk_stage");
        if (!st) return st;
        st = barrier(gpu_id, cuda_stream);
        if (!st) return st;
        st = cuda_err(cudaMemcpyAsync(peer_dst, impl_->large_mb_dev[r][p][0],
                                      chunk * sizeof(__nv_bfloat16),
                                      cudaMemcpyDeviceToDevice, stream),
                      "allgather_chunk_fetch");
        if (!st) return st;
        st = barrier(gpu_id, cuda_stream);
        if (!st) return st;
        off += chunk;
      }
    }
  }
  return st;
}

Status DualGpuComm::barrier(int gpu_id, void* cuda_stream) {
  if (!initialized_ || !impl_) return Status::error("DualGpuComm not initialized");
  const int r = impl_->rank_of(gpu_id);
  if (r < 0) return Status::error("DualGpuComm: unknown gpu_id");
  const int p = 1 - r;

  auto st = cuda_err(cudaSetDevice(gpu_id), "cudaSetDevice");
  if (!st) return st;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

  barrier_spin_kernel<<<1, 1, 0, stream>>>(
      impl_->small_flag_ptr(r, r, 0),
      impl_->small_flag_ptr(r, r, 1),
      impl_->small_flag_ptr(r, p, 0),
      impl_->small_flag_ptr(r, p, 1),
      impl_->d_epoch_small[r],
      impl_->abort_flag_ptr(r),
      impl_->timed_out_ptr(r),
      impl_->max_spin_cycles[r]);
  return cuda_err(cudaGetLastError(), "barrier_spin_kernel");
}

void DualGpuComm::signal_abort() {
  if (!impl_ || !impl_->ctrl_flags_host) return;
  __atomic_store_n(impl_->ctrl_flags_host, 1u, __ATOMIC_RELEASE);
}

bool DualGpuComm::is_aborted_or_timed_out() const {
  if (!impl_ || !impl_->ctrl_flags_host) return false;
  return (__atomic_load_n(impl_->ctrl_flags_host, __ATOMIC_ACQUIRE) != 0u) ||
         (__atomic_load_n(impl_->ctrl_flags_host + kFlagStrideU32, __ATOMIC_ACQUIRE) != 0u);
}

Status DualGpuComm::reset_state() {
  if (!initialized_ || !impl_) return Status::ok();
  for (int r = 0; r < 2; ++r) {
    auto st = cuda_err(cudaSetDevice(impl_->gpus[r]), "cudaSetDevice(reset_state)");
    if (!st) return st;
    st = cuda_err(cudaDeviceSynchronize(), "cudaDeviceSynchronize(reset_state)");
    if (!st) return st;
  }
  const size_t small_flags_bytes = 4 * kFlagStrideU32 * sizeof(uint32_t);
  const size_t large_flags_bytes = 4 * kLargeBlocks * kFlagStrideU32 * sizeof(uint32_t);
  const size_t ctrl_flags_bytes = 2 * kFlagStrideU32 * sizeof(uint32_t);
  std::memset(impl_->small_flags_host, 0, small_flags_bytes);
  std::memset(impl_->large_flags_host, 0, large_flags_bytes);
  std::memset(impl_->ctrl_flags_host, 0, ctrl_flags_bytes);
  for (auto& rank : impl_->small_mb_host) {
    for (auto* slot : rank) std::memset(slot + kSmallMaxBytes, 0, kTaggedBytes);
  }
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  for (int r = 0; r < 2; ++r) {
    auto st = cuda_err(cudaSetDevice(impl_->gpus[r]), "cudaSetDevice(reset_state)");
    if (!st) return st;
    st = cuda_err(cudaMemset(impl_->d_epoch_small[r], 0, kSmallEpochBytes),
                  "cudaMemset(reset_epoch_small)");
    if (!st) return st;
    st = cuda_err(cudaMemset(impl_->d_epoch_large[r], 0, kLargeBlocks * sizeof(uint32_t)),
                  "cudaMemset(reset_epoch_large)");
    if (!st) return st;
    st = cuda_err(cudaDeviceSynchronize(), "cudaDeviceSynchronize(reset_state_done)");
    if (!st) return st;
  }
  return Status::ok();
}

}  // namespace ait::comm
