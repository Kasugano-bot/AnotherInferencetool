#include "ait/comm.h"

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

namespace ait::comm {

namespace {

constexpr size_t kSmallMaxBytes = 32768;  // 32 KiB fast single-block path (covers Decode 4KB & MTP 16KB)
constexpr int kLargeBlocks = 28;          // Matches RTX 3060 28 SMs for multi-MB Prefill AllReduce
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
  x = fminf(fmaxf(x, -448.0f), 448.0f);
  __nv_fp8_e4m3 v(x);
  return v.__x;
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
// checks UVA mapped pinned abort flag & clock64() safety cap (~10s) only every 256 iterations.
__device__ __forceinline__ bool spin_wait_epoch(const uint32_t* peer_flag,
                                                uint32_t epoch,
                                                const uint32_t* d_abort_flag,
                                                uint32_t* d_timed_out,
                                                uint64_t max_spin_cycles) {
  uint32_t iter = 0u;
  uint64_t t0 = 0ULL;
  while (static_cast<int32_t>(ld_acquire_sys_u32(peer_flag) - epoch) < 0) {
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

__device__ __forceinline__ float warp_sum_f32(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// ---------------------------------------------------------------------------
// 1. Single-Block Small-Payload Spin-Wait AllReduce (<= 32 KiB)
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

  const size_t vec_n = num_elements / 8;
  uint4* d_vec = reinterpret_cast<uint4*>(d_buf);
  uint4* my_vec = reinterpret_cast<uint4*>(my_mb);
  const uint4* peer_vec = reinterpret_cast<const uint4*>(peer_mb);

  // Phase 1: Write local tensor to pinned-WC mailbox using 128-bit coalesced stores
  for (size_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
    my_vec[i] = d_vec[i];
  }
  for (size_t i = vec_n * 8 + threadIdx.x; i < num_elements; i += blockDim.x) {
    reinterpret_cast<uint16_t*>(my_mb)[i] = reinterpret_cast<uint16_t*>(d_buf)[i];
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

  // Phase 2: Read peer's mailbox bypassing L1/L2 stale cache lines & sum in FP32
  for (size_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
    uint4 local_v = d_vec[i];
    uint4 peer_v = ld_cv_u4(&peer_vec[i]);
    d_vec[i] = add_bf16x8_u4(local_v, peer_v);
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

  const size_t total_elems = static_cast<size_t>(num_tokens) * hidden_size;
  const size_t total_vec = total_elems / 8;

  const uint4* in_vec = reinterpret_cast<const uint4*>(d_partial_in);
  uint4* my_vec = reinterpret_cast<uint4*>(my_mb);
  const uint4* peer_vec = reinterpret_cast<const uint4*>(peer_mb);

  // Phase 1: Write local partial [T, H] to pinned-WC mailbox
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

  // Phase 2: Vectorized read of peer partial + immediate 4-stream HC residual inject in registers!
  if ((hidden_size & 7) == 0) {
    const int32_t vec_h = hidden_size >> 3;
    uint4* hc_vec = reinterpret_cast<uint4*>(d_hc_stream_inout);
    for (size_t idx = threadIdx.x; idx < total_vec; idx += blockDim.x) {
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
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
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
    uint64_t max_spin_cycles) {
  const int bid = blockIdx.x;
  __shared__ uint32_t s_epoch;
  __shared__ int s_aborted;
  __shared__ float s_fp8_lut[256];
  __shared__ __align__(16) uint16_t s_scales[32];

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
  const size_t t_start = static_cast<size_t>(bid) * tiles_per_blk;
  const size_t t_end = min(t_start + tiles_per_blk, total_tiles32);

  // 256 threads = 32 sub-groups of 8 lanes; each lane handles 16 elements = 2 uint4 BF16 = 1 uint4 FP8!
  const int32_t sg = threadIdx.x >> 3;  // 0..31 (group offset within 32-group tile)
  const int32_t sl = threadIdx.x & 7;   // 0..7  (16-elem chunk within 128-elem group)
  const uint4* in_u4 = reinterpret_cast<const uint4*>(d_partial_in);

  // Phase 1: 128-bit coalesced quantize -> 4096B uint4 FP8 burst + 64B uint4 scale burst into WC mailbox!
  for (size_t tile = t_start; tile < t_end; ++tile) {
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
        s_scales[sg] = *reinterpret_cast<const uint16_t*>(&sh);
      }
      my_fp8_u4[g * 8ULL + sl] = quant16_bf16_to_fp8_u4(v0, v1, inv_s);
    }
    __syncthreads();
    if (g0 + 32ULL <= total_groups) {
      if (threadIdx.x < 4) {
        reinterpret_cast<uint4*>(my_scales_u16 + g0)[threadIdx.x] =
            reinterpret_cast<const uint4*>(s_scales)[threadIdx.x];
      }
    } else if (threadIdx.x < 32 && g0 + threadIdx.x < total_groups) {
      my_scales_u16[g0 + threadIdx.x] = s_scales[threadIdx.x];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    __threadfence_system();
    st_release_sys_u32(my_flag, epoch);
    if (!spin_wait_epoch(peer_flag, epoch, d_abort_flag, d_timed_out, max_spin_cycles)) {
      s_aborted = 1;
    }
  }
  __syncthreads();
  if (s_aborted) return;

  // Phase 2: 128-bit `ld.global.cv.v4.u32` PCIe bursts + symmetric local dequant + 128-bit HC-4 inject!
  const size_t u4_h = static_cast<size_t>(hidden_size >> 3);  // 8 BF16s per uint4
  uint4* hc_u4 = reinterpret_cast<uint4*>(d_hc_stream_inout);

  for (size_t tile = t_start; tile < t_end; ++tile) {
    const size_t g0 = tile << 5;
    if (g0 + 32ULL <= total_groups) {
      if (threadIdx.x < 4) {
        reinterpret_cast<uint4*>(s_scales)[threadIdx.x] =
            ld_cv_u4(reinterpret_cast<const uint4*>(peer_scales_u16 + g0) + threadIdx.x);
      }
    } else if (threadIdx.x < 32 && g0 + threadIdx.x < total_groups) {
      s_scales[threadIdx.x] = ld_cv_u16(&peer_scales_u16[g0 + threadIdx.x]);
    }
    __syncthreads();

    const size_t g = g0 + static_cast<size_t>(sg);
    if (g < total_groups) {
      const uint16_t p_sc_u16 = s_scales[sg];
      const float peer_sf = __half2float(*reinterpret_cast<const __half*>(&p_sc_u16));
      const uint4 peer_q = ld_cv_u4(&peer_fp8_u4[g * 8ULL + sl]);

      const uint4 v0 = in_u4[g * 16ULL + sl * 2];
      const uint4 v1 = in_u4[g * 16ULL + sl * 2 + 1];
      const float amax = subgrp8_max_f32(max16_bf16_u4(v0, v1));
      const __half sh = __float2half(fmaxf(amax * (1.0f / 448.0f), 1e-7f));
      const float my_sf = __half2float(sh);
      const float inv_s = (my_sf > 0.0f) ? (1.0f / my_sf) : 0.0f;
      const uint4 my_q = quant16_bf16_to_fp8_u4(v0, v1, inv_s);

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
    __syncthreads();
  }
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
    int rank,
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
    my_mb_vec[i] = v;
    my_dst_vec[i] = v;
  }
  if (bid == gridDim.x - 1) {
    for (size_t i = total_vec * 8 + threadIdx.x; i < local_num_elements; i += blockDim.x) {
      uint16_t v = reinterpret_cast<const uint16_t*>(d_local_in)[i];
      reinterpret_cast<uint16_t*>(my_mb)[i] = v;
      reinterpret_cast<uint16_t*>(my_dst)[i] = v;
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
  //   small_mb_host[rank][slot] -> 32 KiB WC mailbox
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
  uint32_t* d_epoch_small[2] = {};
  uint32_t* d_epoch_large[2] = {};

  // Scratch device buffer per GPU for large all_reduce_rmsnorm_bf16
  __nv_bfloat16* d_rmsnorm_scratch[2] = {};
  size_t rmsnorm_scratch_bytes = 0;

  std::atomic<uint64_t> ar_calls{0};
  std::atomic<uint64_t> ar_bytes{0};
  double measured_4kb_us = 0.0;
  bool enable_fp8_prefill_ar = true;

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

  const unsigned int wc_flags =
      cudaHostAllocMapped | cudaHostAllocWriteCombined | cudaHostAllocPortable;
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
                                  kSmallMaxBytes, wc_flags),
                    "cudaHostAlloc(small_mb)");
      if (!st) { shutdown(); return st; }
      std::memset(impl_->small_mb_host[owner][slot], 0, kSmallMaxBytes);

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

    st = cuda_err(cudaMalloc(&impl_->d_epoch_small[r], sizeof(uint32_t)), "cudaMalloc(epoch_small)");
    if (!st) { shutdown(); return st; }
    st = cuda_err(cudaMemset(impl_->d_epoch_small[r], 0, sizeof(uint32_t)), "cudaMemset(epoch_small)");
    if (!st) { shutdown(); return st; }

    st = cuda_err(cudaMalloc(&impl_->d_epoch_large[r], kLargeBlocks * sizeof(uint32_t)),
                  "cudaMalloc(epoch_large)");
    if (!st) { shutdown(); return st; }
    st = cuda_err(cudaMemset(impl_->d_epoch_large[r], 0, kLargeBlocks * sizeof(uint32_t)),
                  "cudaMemset(epoch_large)");
    if (!st) { shutdown(); return st; }
  }

  initialized_ = true;

  // Quick 4 KB latency self-probe (non-fatal if skipped, measures real PHB spin-wait RTT)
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

    constexpr int kWarmup = 20;
    constexpr int kIters = 100;
    for (int i = 0; i < kWarmup; ++i) {
      all_reduce_sum_bf16(gpu0, b0, 2048, s0);
      all_reduce_sum_bf16(gpu1, b1, 2048, s1);
    }
    cudaSetDevice(gpu0);
    cudaStreamSynchronize(s0);
    cudaSetDevice(gpu1);
    cudaStreamSynchronize(s1);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
      all_reduce_sum_bf16(gpu0, b0, 2048, s0);
      all_reduce_sum_bf16(gpu1, b1, 2048, s1);
    }
    cudaSetDevice(gpu0);
    cudaStreamSynchronize(s0);
    cudaSetDevice(gpu1);
    cudaStreamSynchronize(s1);
    auto t1 = std::chrono::steady_clock::now();

    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    topology_.measured_4kb_rtt_us = us;
    impl_->measured_4kb_us = us;
    // Reset stats counters after probe
    impl_->ar_calls.store(0, std::memory_order_relaxed);
    impl_->ar_bytes.store(0, std::memory_order_relaxed);

    cudaSetDevice(gpu0);
    cudaFree(b0);
    cudaStreamDestroy(s0);
    cudaSetDevice(gpu1);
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
        impl_->max_spin_cycles[r]);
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
        impl_->max_spin_cycles[r]);
    st = cuda_err(cudaGetLastError(), "allreduce_hc_inject_small_bf16_kernel");
  } else if (impl_->enable_fp8_prefill_ar && num_tokens >= 32 && (hidden_size >= 128) &&
             ((hidden_size & 127) == 0)) {
    const size_t bytes_per_tok =
        static_cast<size_t>(hidden_size) + static_cast<size_t>(hidden_size >> 7) * sizeof(uint16_t);
    const size_t usable_mb =
        (impl_->max_payload_bytes > 512ULL) ? (impl_->max_payload_bytes - 512ULL) : impl_->max_payload_bytes;
    const int32_t max_toks = std::max<int32_t>(1, static_cast<int32_t>(usable_mb / bytes_per_tok));
    int32_t t_off = 0;
    while (t_off < num_tokens) {
      int32_t t_chunk = (num_tokens - t_off > max_toks) ? max_toks : (num_tokens - t_off);
      allreduce_hc_inject_large_fp8_kernel<<<kLargeBlocks, 256, 0, stream>>>(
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
          impl_->max_spin_cycles[r]);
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

Status DualGpuComm::all_gather_bf16(int gpu_id,
                                    const void* d_local_in,
                                    void* d_gathered_out,
                                    size_t local_num_elements,
                                    void* cuda_stream) {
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
          r,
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
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  for (int r = 0; r < 2; ++r) {
    auto st = cuda_err(cudaSetDevice(impl_->gpus[r]), "cudaSetDevice(reset_state)");
    if (!st) return st;
    st = cuda_err(cudaMemset(impl_->d_epoch_small[r], 0, sizeof(uint32_t)),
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
