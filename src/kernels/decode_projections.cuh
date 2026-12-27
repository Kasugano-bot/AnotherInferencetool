#pragma once

#include "cuda_helpers.cuh"

namespace ait::kernels::detail {

// These kernels process exactly the active rows. Rounding the batch up
// would read unrelated slots and change the reduction order.
template <class F>
inline Status dispatch_decode_rows(int rows, F&& run) {
  switch (rows) {
    case 1: return run.template operator()<1>();
    case 2: return run.template operator()<2>();
    case 3: return run.template operator()<3>();
    case 4: return run.template operator()<4>();
    case 5: return run.template operator()<5>();
    case 6: return run.template operator()<6>();
    case 7: return run.template operator()<7>();
    case 8: return run.template operator()<8>();
    default: return Status::error("unsupported decode row count");
  }
}

// Split a wide projection into balanced tiles without splitting the entire
// graph. This keeps one cross-GPU exchange and one routing pass per layer.
template <class F>
inline Status split_decode_rows(int rows, F&& run) {
  const int first = rows / 2;
  auto st = run(0, first);
  if (!st) return st;
  return run(first, rows - first);
}

// Pass just the device pointers in kernel parameters. The projections keep
// their original packed storage and write directly to the caller's views.
struct DecodeMatrix {
  const uint4* w;
  const uint4* scale;
  __nv_bfloat16* out;
};
struct DecodeInputs {
  const uint4* x;
  DecodeMatrix first, second, third, fourth;
  __nv_bfloat16* gate;
  __nv_bfloat16* index_k;
};

enum class DecodeLayout { Linear, QueryGate, IndexQK };

template <DecodeLayout Layout>
__device__ __forceinline__ void store_decode_element(__nv_bfloat16* out, __nv_bfloat16* other,
                                                     int n, __nv_bfloat16 val) {
  if constexpr (Layout == DecodeLayout::QueryGate) {
    ((n & 256) ? other : out)[(n / 512) * 256 + (n & 255)] = val;
  } else if constexpr (Layout == DecodeLayout::IndexQK) {
    if (n < 512) out[n] = val;
    else other[n - 512] = val;
  } else {
    out[n] = val;
  }
}

// A and B have only 16 BF16 rows each. Assign one CTA per row in the same
// grid as the large projections. Preserve the original eight-warp FP32 sum
// even when a CTA contains four warps and each warp handles two stripes.
template <int Threads>
__device__ __forceinline__ void project_delta_gate(const uint4* x, DecodeMatrix m, int row) {
  static_assert(Threads == 128 || Threads == 256);
  __shared__ float partial[8];
#pragma unroll
  for (int i = threadIdx.x; i < 256; i += Threads) {
    const uint4 a = x[i], w = __ldg(m.w + row * 256 + i);
    const auto* av = reinterpret_cast<const __nv_bfloat162*>(&a);
    const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&w);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 a2 = __bfloat1622float2(av[j]), w2 = __bfloat1622float2(wv[j]);
      dot += a2.x * w2.x;
      dot += a2.y * w2.y;
    }
    dot = warp_reduce_sum(dot);
    if (!(i & 31)) partial[i >> 5] = dot;
  }
  __syncthreads();
  if (!threadIdx.x) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += partial[j];
    m.out[row] = f32_to_bf16(sum);
  }
}

}  // namespace ait::kernels::detail

namespace ait::kernels::moe {
Status project_marlin_m1(const detail::DecodeInputs& inputs, bool qsa, cudaStream_t stream);
}
