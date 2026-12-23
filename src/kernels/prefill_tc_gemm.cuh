#pragma once

#include <cstddef>

#include "ait/tensor.h"

namespace ait::kernels::internal {

// Fast sm_86 Tensor Core Prefill Linear (M > 16) for W8A16_PerChannel, W8A16_G128,
// MarlinW4A16_G64, and MarlinW4A16_G128:
//   - Vectorized uint4 weight dequantization into bounded arena scratch (<= 64 MiB, ZERO extra VRAM)
//   - Dynamic power-of-2 row-scaled FP16 Tensor Core GEMM (CUBLAS_COMPUTE_16F = 102 TFLOPS Dual 3060)
//     when use_fp16_acc=true, or lossless BF16 FP32-acc (CUBLAS_COMPUTE_32F = 51 TFLOPS) otherwise.
Status prefill_tc_linear_bf16(const TensorView& input,
                              const QuantLinearDesc& weight,
                              TensorView& output,
                              bool use_fp16_acc,
                              void* workspace,
                              size_t workspace_bytes,
                              void* cuda_stream);

// Fast Prefill HC-4 Pre-Mix (total_T > 4):
//   1. Fused GroupedRMSNorm_1p(8192, g=2048) + block_inject_weight[4, 8192] dot in 16 KiB SMEM
//      (completely eliminates redundant 4x HBM reads of hc_compute_inject_kernel!)
//   2. Vectorized dequant + cuBLAS Tensor Core W_down + fused (1/4)*SiLU
//   3. Fused Tensor Core W_up + sigmoid(up)*h_norm + stream-mean (ZERO HBM up[T, 8192] round-trip!)
Status hc_pre_mix_prefill_fast(const TensorView& hc_stream_in,
                               const HyperConnectionDesc& hc,
                               TensorView& block_input_out,
                               TensorView& inj_weights_out,
                               float eps,
                               void* workspace,
                               size_t workspace_bytes,
                               void* cuda_stream);

}  // namespace ait::kernels::internal
