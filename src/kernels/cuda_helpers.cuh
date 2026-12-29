#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

#include "ait/tensor.h"
#include "fp8_encode.cuh"

namespace ait::kernels::detail {

// ---------------------------------------------------------------------------
// Error Checking Helpers
// ---------------------------------------------------------------------------
inline Status cuda_status(cudaError_t err, const char* op) {
  if (err == cudaSuccess) return Status::ok();
  return Status::error(std::string(op) + " failed: " + cudaGetErrorString(err),
                       static_cast<int32_t>(err));
}

inline Status cublas_status(cublasStatus_t st, const char* op) {
  if (st == CUBLAS_STATUS_SUCCESS) return Status::ok();
  return Status::error(std::string(op) + " failed with cuBLAS code " + std::to_string(int(st)),
                       static_cast<int32_t>(st));
}

#define AIT_CUDA_CHECK(expr)                                         \
  do {                                                               \
    cudaError_t _ait_err = (expr);                                   \
    if (_ait_err != cudaSuccess) {                                   \
      return ::ait::kernels::detail::cuda_status(_ait_err, #expr);   \
    }                                                                \
  } while (0)

#define AIT_CUBLAS_CHECK(expr)                                       \
  do {                                                               \
    cublasStatus_t _ait_st = (expr);                                 \
    if (_ait_st != CUBLAS_STATUS_SUCCESS) {                          \
      return ::ait::kernels::detail::cublas_status(_ait_st, #expr);  \
    }                                                                \
  } while (0)

inline cudaStream_t as_stream(void* s) {
  return reinterpret_cast<cudaStream_t>(s);
}

// ---------------------------------------------------------------------------
// Per-Device Cached cuBLAS Handle (thread-safe, zero creation inside Graph)
// ---------------------------------------------------------------------------
inline cublasHandle_t get_cublas_handle(int device_id) {
  static std::mutex mu[16];
  static cublasHandle_t handles[16] = {};
  if (device_id < 0 || device_id >= 16) {
    cudaGetDevice(&device_id);
  }
  if (device_id < 0 || device_id >= 16) return nullptr;
  cublasHandle_t h = handles[device_id];
  if (h != nullptr) return h;
  std::lock_guard<std::mutex> lock(mu[device_id]);
  if (handles[device_id] == nullptr) {
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(device_id);
    cublasCreate(&handles[device_id]);
    cublasSetMathMode(handles[device_id], CUBLAS_DEFAULT_MATH);
    cudaSetDevice(prev);
  }
  return handles[device_id];
}

// ---------------------------------------------------------------------------
// Fast Device Type Conversions & Activations (Ampere sm_86)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  return __float2bfloat16(x);
}

__device__ __forceinline__ float f16_to_f32(__half x) {
  return __half2float(x);
}

__device__ __forceinline__ __half f32_to_f16(float x) {
  return __float2half(x);
}

__device__ __forceinline__ float load_scale_f32(const void* ptr, int64_t idx, DType dt) {
  if (dt == DType::FP16) {
    return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
  } else if (dt == DType::BF16) {
    return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
  } else {
    return reinterpret_cast<const float*>(ptr)[idx];
  }
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

// Exact PyTorch F.softplus(x, beta=1, threshold=20)
__device__ __forceinline__ float softplus_f32(float x) {
  return (x > 20.0f) ? x : log1pf(__expf(x));
}

// Exact PyTorch nn.GELU(approximate='none') (used by ViT PatchMerger)
__device__ __forceinline__ float gelu_exact_f32(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

// Exact PyTorch F.gelu(x, approximate='tanh') ("gelu_pytorch_tanh", used by ViT MLP)
__device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

// ---------------------------------------------------------------------------
// FP8 E4M3FN & FP4 E2M1 Exact Device Codecs
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fp8_e4m3_u8_to_f32(uint8_t bits) {
  __nv_fp8_e4m3 v;
  v.__x = bits;
  return static_cast<float>(v);
}

// FP4 E2M1 exact lookup table:
//   code 0..7 :  0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0
//   code 8..15: -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t nibble) {
  static constexpr float kLut[16] = {
       0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[nibble & 0x0F];
}

__device__ __forceinline__ uint8_t f32_to_fp4_e2m1(float x) {
  uint8_t sign = (x < 0.0f) ? 8u : 0u;
  float ax = fabsf(x);
  uint8_t mag = 0u;
  if (ax >= 5.0f)      mag = 7u;  // 6.0
  else if (ax >= 3.5f) mag = 6u;  // 4.0
  else if (ax >= 2.5f) mag = 5u;  // 3.0
  else if (ax >= 1.75f) mag = 4u; // 2.0
  else if (ax >= 1.25f) mag = 3u; // 1.5
  else if (ax >= 0.75f) mag = 2u; // 1.0
  else if (ax >= 0.25f) mag = 1u; // 0.5
  else                  mag = 0u; // 0.0
  return sign | mag;
}

// ---------------------------------------------------------------------------
// Warp & Block Reduction Primitives
// ---------------------------------------------------------------------------
// One group of 16 signed W8 weights. HC and shared experts apply a
// single group scale after this dot product. Keep the FP32 reduction order.
__device__ __forceinline__ float dot_bf16_i8x16(uint4 lo, uint4 hi, uint4 weight) {
  const auto* a = reinterpret_cast<const __nv_bfloat162*>(&lo);
  const auto* b = reinterpret_cast<const __nv_bfloat162*>(&hi);
  const auto* w = reinterpret_cast<const int8_t*>(&weight);
  float sum = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 x = __bfloat1622float2(a[i]), y = __bfloat1622float2(b[i]);
    sum += x.x * float(w[2 * i]) + x.y * float(w[2 * i + 1]) +
           y.x * float(w[2 * i + 8]) + y.y * float(w[2 * i + 9]);
  }
  return sum;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ uint32_t warp_reduce_sum_u32(uint32_t val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
  }
  return val;
}

template <int kBlockSize>
__device__ __forceinline__ float block_reduce_sum(float val) {
  static_assert(kBlockSize % 32 == 0 && kBlockSize <= 1024);
  constexpr int kWarps = kBlockSize / 32;
  __shared__ float smem[kWarps];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) smem[wid] = val;
  __syncthreads();
  val = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0f;
  if (wid == 0) val = warp_reduce_sum(val);
  if (threadIdx.x == 0) smem[0] = val;
  __syncthreads();
  return smem[0];
}

template <int kBlockSize>
__device__ __forceinline__ float block_reduce_max(float val) {
  static_assert(kBlockSize % 32 == 0 && kBlockSize <= 1024);
  constexpr int kWarps = kBlockSize / 32;
  __shared__ float smem[kWarps];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  val = warp_reduce_max(val);
  if (lane == 0) smem[wid] = val;
  __syncthreads();
  val = (threadIdx.x < kWarps) ? smem[threadIdx.x] : -INFINITY;
  if (wid == 0) val = warp_reduce_max(val);
  if (threadIdx.x == 0) smem[0] = val;
  __syncthreads();
  return smem[0];
}

// Helper for computing last-dim and outer-rows of a TensorView
inline int64_t tensor_rows(const TensorView& v) {
  if (v.ndim == 0) return 0;
  int64_t r = 1;
  for (uint8_t i = 0; i + 1 < v.ndim; ++i) r *= v.shape[i];
  return r;
}

inline int64_t tensor_last_dim(const TensorView& v) {
  if (v.ndim == 0) return 0;
  return v.shape[v.ndim - 1];
}

}  // namespace ait::kernels::detail

// Internal cross-TU kernel fusion hooks (compiled inside libait_kernels.a, zero public header changes)
namespace ait::kernels::internal {

// Fused HC-4 W4A16 down projection + (1/hc_count) scale + SiLU for M <= 8 (deterministic Split-K, 0 memset!)
// Optional pre-converted h_norm_f16 avoids a separate cast launch; optional down_f16_out lets
// hc_w4a16_up_mix_reduce consume FP16 directly with zero BF16->FP16 conversion overhead.
Status hc_w4a16_down_silu(const TensorView& h_norm_bf16,
                          const QuantLinearDesc& w_down,
                          TensorView& down_silu_out,
                          float inv_hc_count,
                          void* workspace,
                          size_t workspace_bytes,
                          void* cuda_stream,
                          const void* h_norm_f16 = nullptr,
                          void* down_f16_out = nullptr);

// Fused HC-4 W4A16 up projection + sigmoid(up)*h_norm + mean over hc_count streams for M <= 8 (0 HBM up buf!)
Status hc_w4a16_up_mix_reduce(const TensorView& down_bf16,
                              const QuantLinearDesc& w_up,
                              const TensorView& h_norm_bf16,
                              TensorView& block_input_out,
                              int32_t hc_count,
                              int32_t hidden_size,
                              void* cuda_stream,
                              const void* down_f16 = nullptr);

// DeltaNet fast chunkwise-64 FP16-TC scan runtime override (-1 = use AIT_DN_FAST_SCAN env var).
void set_deltanet_fast_scan_override(int mode);

}  // namespace ait::kernels::internal
