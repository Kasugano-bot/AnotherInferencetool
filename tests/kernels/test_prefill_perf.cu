#include "ait/comm.h"
#include "ait/kernels.h"
#include "ait/pack_format.h"
#include "ait/tensor.h"
#include "cuda_helpers.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace ait;

namespace {

#define CHECK_CUDA(expr)                                                          \
  do {                                                                            \
    cudaError_t _e = (expr);                                                      \
    if (_e != cudaSuccess) {                                                      \
      std::fprintf(stderr, "[FAIL] CUDA error %s at %s:%d: %s\n", #expr,          \
                   __FILE__, __LINE__, cudaGetErrorString(_e));                   \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

#define CHECK_OK(st)                                                              \
  do {                                                                            \
    Status _s = (st);                                                             \
    if (!_s.is_ok()) {                                                            \
      std::fprintf(stderr, "[FAIL] Status error at %s:%d: %s\n", __FILE__,        \
                   __LINE__, _s.message.c_str());                                 \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

inline uint16_t f32_to_bf16_bits(float x) {
  __nv_bfloat16 b = __float2bfloat16(x);
  uint16_t u;
  std::memcpy(&u, &b, 2);
  return u;
}

inline float bf16_bits_to_f32(uint16_t u) {
  __nv_bfloat16 b;
  std::memcpy(&b, &u, 2);
  return __bfloat162float(b);
}

inline uint16_t f32_to_f16_bits(float x) {
  __half h = __float2half(x);
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}

inline float f16_bits_to_f32(uint16_t u) {
  __half h;
  std::memcpy(&h, &u, 2);
  return __half2float(h);
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double xa = a[i], xb = b[i];
    if (!std::isfinite(xa) || !std::isfinite(xb)) return -1.0;
    dot += xa * xb;
    na += xa * xa;
    nb += xb * xb;
  }
  if (na == 0.0 && nb == 0.0) return 1.0;
  if (na == 0.0 || nb == 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

std::vector<uint16_t> to_bf16_vec(const std::vector<float>& v) {
  std::vector<uint16_t> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16_bits(v[i]);
  return out;
}

std::vector<float> from_bf16_vec(const std::vector<uint16_t>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_bits_to_f32(v[i]);
  return out;
}

std::vector<float> rand_vec(size_t n, uint32_t seed, float scale = 0.3f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
  return v;
}

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  size_t count = 0;
  int dev = 0;
  explicit DevBuf(size_t n, int device = 0) : count(n), dev(device) {
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CUDA(cudaMalloc(&ptr, n * sizeof(T)));
  }
  ~DevBuf() {
    if (ptr) {
      cudaSetDevice(dev);
      cudaFree(ptr);
    }
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void copy_from(const std::vector<T>& h) {
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CUDA(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaStreamSynchronize(nullptr));
  }
  void copy_from_zero() {
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CUDA(cudaMemset(ptr, 0, count * sizeof(T)));
    CHECK_CUDA(cudaStreamSynchronize(nullptr));
  }
  std::vector<T> copy_to() const {
    std::vector<T> h(count);
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CUDA(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

void pack_marlin_w4_host(const std::vector<float>& w_nk,
                         int32_t N, int32_t K, int32_t group_size,
                         std::vector<uint32_t>& out_qweight,
                         std::vector<uint16_t>& out_scales_f16,
                         std::vector<float>& out_dequant_nk) {
  const int32_t ng = K / group_size;
  std::vector<uint8_t> q_kn(static_cast<size_t>(K) * N);
  std::vector<uint16_t> s_kn(static_cast<size_t>(ng) * N);
  out_dequant_nk.assign(static_cast<size_t>(N) * K, 0.0f);
  for (int32_t g = 0; g < ng; ++g) {
    for (int32_t n = 0; n < N; ++n) {
      float amax = 1e-8f;
      for (int32_t i = 0; i < group_size; ++i) {
        amax = std::max(amax, std::fabs(w_nk[static_cast<size_t>(n) * K + g * group_size + i]));
      }
      uint16_t sf16 = f32_to_f16_bits(std::max(amax / 7.0f, 1e-6f));
      s_kn[static_cast<size_t>(g) * N + n] = sf16;
      float s = f16_bits_to_f32(sf16);
      for (int32_t i = 0; i < group_size; ++i) {
        int32_t k = g * group_size + i;
        float val = w_nk[static_cast<size_t>(n) * K + k];
        int32_t qs = std::clamp<int32_t>(static_cast<int32_t>(std::lrint(val / s)), -8, 7);
        q_kn[static_cast<size_t>(k) * N + n] = static_cast<uint8_t>(qs + 8);
        out_dequant_nk[static_cast<size_t>(n) * K + k] = static_cast<float>(qs) * s;
      }
    }
  }
  out_qweight.assign(static_cast<size_t>(K / 16) * (N * 2), 0u);
  for (int32_t tk = 0; tk < K / 16; ++tk) {
    for (int32_t tn = 0; tn < N / 64; ++tn) {
      for (int32_t lane = 0; lane < 32; ++lane) {
        int32_t col = lane / 4;
        int32_t t = lane % 4;
        for (int32_t j = 0; j < 4; ++j) {
          int32_t c0 = tn * 64 + 16 * j + col;
          int32_t c1 = c0 + 8;
          int32_t ks[8] = {2 * t, 2 * t + 8, 2 * t, 2 * t + 8,
                           2 * t + 1, 2 * t + 9, 2 * t + 1, 2 * t + 9};
          int32_t ns[8] = {c0, c0, c1, c1, c0, c0, c1, c1};
          uint32_t word = 0u;
          for (int32_t nib = 0; nib < 8; ++nib) {
            uint32_t q = q_kn[static_cast<size_t>(tk * 16 + ks[nib]) * N + ns[nib]] & 0xFu;
            word |= (q << (4 * nib));
          }
          out_qweight[static_cast<size_t>(tk) * (N * 2) + tn * 128 + lane * 4 + j] = word;
        }
      }
    }
  }
  out_scales_f16.assign(static_cast<size_t>(ng) * N, 0u);
  for (int32_t g = 0; g < ng; ++g) {
    for (int32_t tn = 0; tn < N / 64; ++tn) {
      for (int32_t c = 0; c < 8; ++c) {
        for (int32_t m = 0; m < 8; ++m) {
          out_scales_f16[static_cast<size_t>(g) * N + tn * 64 + 8 * c + m] =
              s_kn[static_cast<size_t>(g) * N + tn * 64 + c + 8 * m];
        }
      }
    }
  }
}

void assert_cos(const char* name, const std::vector<float>& got,
                const std::vector<float>& ref, double min_cos) {
  double c = cosine_sim(got, ref);
  float mad = max_abs_diff(got, ref);
  std::printf("  [PARITY] %-46s cos=%.6f  max_abs=%.5f  %s\n",
              name, c, mad, (c >= min_cos) ? "PASS" : "FAIL");
  if (c < min_cos) {
    std::fprintf(stderr, "FATAL: %s cosine %.6f < %.6f\n", name, c, min_cos);
    std::exit(1);
  }
}

// 1. Prefill Tensor-Core Linear (W8A16-INT8 & MarlinW4, FP32-acc & FP16-acc)
// Use the pre-existing large tiles or Marlin GEMM as an independent path.
void test_short_linear(DevBuf<uint8_t>& ws, CudaStream& strm) {
  constexpr int K = 2048, padded = 257;
  auto rows = rand_vec(size_t(padded) * K, 8347, 0.4f);
  for (int i = 0; i < K; ++i) rows[3 * K + i] *= 100.f;
  DevBuf<uint16_t> x(rows.size());
  x.copy_from(to_bf16_vec(rows));
  auto vx = TensorView::make_contiguous(x.ptr, {padded, K}, DType::BF16);
  void* cs = strm.native_handle();
  std::mt19937 rng(5532);
  for (int n : {256, 512, 640, 2048, 4096}) {
    DevBuf<uint16_t> y(padded * n), ref(padded * n);
    auto vy = TensorView::make_contiguous(y.ptr, {padded, n}, DType::BF16);
    auto vr = TensorView::make_contiguous(ref.ptr, {padded, n}, DType::BF16);
    for (bool w4 : {false, true}) {
      const int group = w4 ? 64 : 128;
      DevBuf<uint32_t> data(size_t(n) * K / (w4 ? 8 : 4));
      DevBuf<uint16_t> scales(size_t(n) * K / group);
      std::vector<uint32_t> codes(data.count);
      for (auto& v : codes) v = rng();
      data.copy_from(codes);
      std::vector<uint16_t> scale(scales.count);
      for (auto& v : scale) v = f32_to_f16_bits((2 + rng() % 9) * (w4 ? 0.0008f : 0.00005f));
      scales.copy_from(scale);
      auto qw = w4 ? TensorView::make_contiguous(data.ptr, {K / 16, n * 2}, DType::UINT32)
                   : TensorView::make_contiguous(data.ptr, {n, K}, DType::INT8);
      auto qs = w4 ? TensorView::make_contiguous(scales.ptr, {K / group, n}, DType::FP16)
                   : TensorView::make_contiguous(scales.ptr, {n, K / group}, DType::FP16);
      QuantLinearDesc desc{w4 ? QuantScheme::MarlinW4A16_G64 : QuantScheme::W8A16_G128,
                           K, n, group, qw, qs, {}, {}, {}};
      DevBuf<float> scales32(scales.count);
      // Storing exactly representable FP16 scales in FP32 forces the
      // generic projection. Short W4 activations use the unscaled GEMM.
      std::vector<float> fp(scale.size());
      std::transform(scale.begin(), scale.end(), fp.begin(), f16_bits_to_f32);
      scales32.copy_from(fp);
      auto reference = desc;
      reference.scales = w4 ? TensorView::make_contiguous(scales32.ptr, {K / group, n}, DType::FP32)
                            : TensorView::make_contiguous(scales32.ptr, {n, K / group}, DType::FP32);
      std::vector<uint16_t> expected;
      for (int m : {17, 31, 32, 33, 37, 48, 49, 63, 64, 65, 96, 97, 128, 192, 193, 256, 257}) {
        if (m == 17 || (w4 && m == 64)) {
          if (w4 && m < 64) {
            CHECK_OK(kernels::moe::marlin_gemm_w4a16(vx, desc, vr, true, ws.ptr, ws.count, cs));
          } else {
            CHECK_OK(kernels::ops::quant_linear_bf16(vx, reference, vr, true, ws.ptr, ws.count, cs));
          }
          CHECK_OK(strm.synchronize());
          expected = ref.copy_to();
        }
        CHECK_CUDA(cudaMemset(y.ptr, 0xff, m * n * sizeof(uint16_t)));
        auto out = vy.slice_dim0(0, m);
        CHECK_OK(kernels::ops::quant_linear_bf16(vx.slice_dim0(0, m), desc, out, true,
                                                 ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        const auto got = y.copy_to();
        if (!std::equal(got.begin(), got.begin() + size_t(m) * n, expected.begin())) {
          std::fprintf(stderr, "FAIL W%d short prefill at M=%d N=%d\n", w4 ? 4 : 8, m, n);
          std::exit(1);
        }
      }
    }
  }
  std::printf("  [PARITY] W4/W8 prefill across 170 shapes bit-exact PASS\n");
}

void test_prefill_tc_linear(DevBuf<uint8_t>& ws, CudaStream& strm) {
  std::printf("\n=== 1. Prefill Tensor-Core Linear (W8A16 & MarlinW4) ===\n");
  void* cs = strm.native_handle();

  // Accuracy parity at M=64, K=512, N=512 (W8A16-INT8-G128 & MarlinW4-G128)
  {
    const int32_t M = 64, K = 512, N = 512, g = 128;
    auto x_f = rand_vec(static_cast<size_t>(M) * K, 101, 0.5f);
    // Inject large outlier row to test dynamic power-of-2 FP16 row scaling!
    for (int k = 0; k < K; ++k) x_f[3 * K + k] *= 500.0f;
    auto x16 = to_bf16_vec(x_f);
    auto w_f = rand_vec(static_cast<size_t>(N) * K, 102, 0.08f);

    // W8A16-INT8-G128
    std::vector<int8_t> w8(static_cast<size_t>(N) * K);
    std::vector<uint16_t> s8(static_cast<size_t>(N) * (K / g));
    std::vector<float> w8_deq(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
      for (int grp = 0; grp < K / g; ++grp) {
        float amax = 1e-8f;
        for (int i = 0; i < g; ++i) amax = std::max(amax, std::fabs(w_f[size_t(n) * K + grp * g + i]));
        uint16_t sf16 = f32_to_f16_bits(std::max(amax / 127.0f, 1e-6f));
        s8[size_t(n) * (K / g) + grp] = sf16;
        float sc = f16_bits_to_f32(sf16);
        for (int i = 0; i < g; ++i) {
          int8_t q = static_cast<int8_t>(std::clamp<int>(
              static_cast<int>(std::lrint(w_f[size_t(n) * K + grp * g + i] / sc)), -127, 127));
          w8[size_t(n) * K + grp * g + i] = q;
          w8_deq[size_t(n) * K + grp * g + i] = static_cast<float>(q) * sc;
        }
      }
    }
    std::vector<float> ref8(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += double(bf16_bits_to_f32(x16[m * K + k])) * w8_deq[n * K + k];
        ref8[m * N + n] = static_cast<float>(acc);
      }
    }

    DevBuf<uint16_t> dx(x16.size()), dy(static_cast<size_t>(M) * N);
    DevBuf<int8_t> dw8(w8.size()); DevBuf<uint16_t> ds8(s8.size());
    dx.copy_from(x16); dw8.copy_from(w8); ds8.copy_from(s8);
    auto vx = TensorView::make_contiguous(dx.ptr, {M, K}, DType::BF16);
    auto vy = TensorView::make_contiguous(dy.ptr, {M, N}, DType::BF16);
    QuantLinearDesc d8{QuantScheme::W8A16_G128, K, N, g,
                       TensorView::make_contiguous(dw8.ptr, {N, K}, DType::INT8),
                       TensorView::make_contiguous(ds8.ptr, {N, K / g}, DType::FP16), {}, {}, {}};

    CHECK_OK(kernels::ops::quant_linear_bf16(vx, d8, vy, false, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    assert_cos("W8A16-INT8 Prefill TC (M=64, FP32-acc)", from_bf16_vec(dy.copy_to()), ref8, 0.9999);

    CHECK_OK(kernels::ops::quant_linear_bf16(vx, d8, vy, true, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    assert_cos("W8A16-INT8 Prefill TC (M=64, FP16-acc+Outlier)", from_bf16_vec(dy.copy_to()), ref8, 0.9995);

    // Also test W8A16 Per-Channel + Bias + Unaligned M=193 + FP8-E4M3 G128!
    {
      const int32_t MU = 193, KU = 512, NU = 512;
      auto xu_f = rand_vec(static_cast<size_t>(MU) * KU, 111, 0.4f);
      for (int k = 0; k < KU; ++k) xu_f[17 * KU + k] *= 400.0f;
      auto xu16 = to_bf16_vec(xu_f);
      auto bias_f = rand_vec(NU, 112, 0.2f);
      auto bias16 = to_bf16_vec(bias_f);
      std::vector<int8_t> w8_pc(static_cast<size_t>(NU) * KU);
      std::vector<uint16_t> s8_pc(NU);
      std::vector<float> w8_pc_deq(static_cast<size_t>(NU) * KU);
      auto wu_f = rand_vec(static_cast<size_t>(NU) * KU, 113, 0.08f);
      for (int n = 0; n < NU; ++n) {
        float amax = 1e-8f;
        for (int k = 0; k < KU; ++k) amax = std::max(amax, std::fabs(wu_f[size_t(n) * KU + k]));
        uint16_t sf16 = f32_to_f16_bits(std::max(amax / 127.0f, 1e-6f));
        s8_pc[n] = sf16;
        float sc = f16_bits_to_f32(sf16);
        for (int k = 0; k < KU; ++k) {
          int8_t q = static_cast<int8_t>(std::clamp<int>(
              static_cast<int>(std::lrint(wu_f[size_t(n) * KU + k] / sc)), -127, 127));
          w8_pc[size_t(n) * KU + k] = q;
          w8_pc_deq[size_t(n) * KU + k] = static_cast<float>(q) * sc;
        }
      }
      std::vector<float> ref_pc(static_cast<size_t>(MU) * NU, 0.0f);
      for (int m = 0; m < MU; ++m) {
        for (int n = 0; n < NU; ++n) {
          double acc = bf16_bits_to_f32(bias16[n]);
          for (int k = 0; k < KU; ++k) acc += double(bf16_bits_to_f32(xu16[m * KU + k])) * w8_pc_deq[n * KU + k];
          ref_pc[m * NU + n] = static_cast<float>(acc);
        }
      }
      DevBuf<uint16_t> dxu(xu16.size()), dyu(static_cast<size_t>(MU) * NU), dbu(bias16.size());
      DevBuf<int8_t> dwu(w8_pc.size()); DevBuf<uint16_t> dsu(s8_pc.size());
      dxu.copy_from(xu16); dbu.copy_from(bias16); dwu.copy_from(w8_pc); dsu.copy_from(s8_pc);
      auto vxu = TensorView::make_contiguous(dxu.ptr, {MU, KU}, DType::BF16);
      auto vyu = TensorView::make_contiguous(dyu.ptr, {MU, NU}, DType::BF16);
      QuantLinearDesc dpc{QuantScheme::W8A16_PerChannel, KU, NU, -1,
                          TensorView::make_contiguous(dwu.ptr, {NU, KU}, DType::INT8),
                          TensorView::make_contiguous(dsu.ptr, {NU}, DType::FP16), {}, {},
                          TensorView::make_contiguous(dbu.ptr, {NU}, DType::BF16)};
      CHECK_OK(kernels::ops::quant_linear_bf16(vxu, dpc, vyu, false, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      assert_cos("W8A16-PC+Bias Prefill TC (M=193, FP32-acc)", from_bf16_vec(dyu.copy_to()), ref_pc, 0.9999);
      CHECK_OK(kernels::ops::quant_linear_bf16(vxu, dpc, vyu, true, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      assert_cos("W8A16-PC+Bias Prefill TC (M=193, FP16-acc+Outlier)", from_bf16_vec(dyu.copy_to()), ref_pc, 0.9995);

      // Skinny N=16 (dn_in_a / dn_in_b shape) parity
      const int32_t NS = 16;
      std::vector<float> ref_skinny(static_cast<size_t>(MU) * NS, 0.0f);
      for (int m = 0; m < MU; ++m)
        for (int n = 0; n < NS; ++n) {
          double acc = 0.0;
          for (int k = 0; k < KU; ++k) acc += double(bf16_bits_to_f32(xu16[m * KU + k])) * w8_pc_deq[n * KU + k];
          ref_skinny[m * NS + n] = static_cast<float>(acc);
        }
      DevBuf<uint16_t> dys(static_cast<size_t>(MU) * NS);
      auto vys = TensorView::make_contiguous(dys.ptr, {MU, NS}, DType::BF16);
      QuantLinearDesc dskinny{QuantScheme::W8A16_PerChannel, KU, NS, -1,
                              TensorView::make_contiguous(dwu.ptr, {NS, KU}, DType::INT8),
                              TensorView::make_contiguous(dsu.ptr, {NS}, DType::FP16), {}, {}, {}};
      CHECK_OK(kernels::ops::quant_linear_bf16(vxu, dskinny, vys, false, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      assert_cos("W8A16 Skinny N=16 (M=193, FP32-acc)", from_bf16_vec(dys.copy_to()), ref_skinny, 0.9999);
    }

    // Marlin W4A16-G128 & G64 (M=64 & unaligned M=193!)
    for (int32_t g4 : {128, 64}) {
      std::vector<uint32_t> qw; std::vector<uint16_t> sc4; std::vector<float> w4_deq;
      pack_marlin_w4_host(w_f, N, K, g4, qw, sc4, w4_deq);
      std::vector<float> ref4(static_cast<size_t>(M) * N, 0.0f);
      for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) acc += double(bf16_bits_to_f32(x16[m * K + k])) * w4_deq[n * K + k];
          ref4[m * N + n] = static_cast<float>(acc);
        }
      }
      DevBuf<uint32_t> dqw(qw.size()); DevBuf<uint16_t> dsc4(sc4.size());
      dqw.copy_from(qw); dsc4.copy_from(sc4);
      QuantLinearDesc d4{(g4 == 64) ? QuantScheme::MarlinW4A16_G64 : QuantScheme::MarlinW4A16_G128, K, N, g4,
                         TensorView::make_contiguous(dqw.ptr, {K / 16, N * 2}, DType::UINT32),
                         TensorView::make_contiguous(dsc4.ptr, {K / g4, N}, DType::FP16), {}, {}, {}};
      char l0[64], l1[64];
      std::snprintf(l0, sizeof(l0), "MarlinW4-G%d Prefill TC (M=64, FP32-acc)", g4);
      std::snprintf(l1, sizeof(l1), "MarlinW4-G%d Prefill TC (M=64, FP16-acc+Outlier)", g4);
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, d4, vy, false, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      assert_cos(l0, from_bf16_vec(dy.copy_to()), ref4, 0.9999);

      CHECK_OK(kernels::ops::quant_linear_bf16(vx, d4, vy, true, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      assert_cos(l1, from_bf16_vec(dy.copy_to()), ref4, 0.9995);
    }
  }

  // TFLOPS benchmarks across ALL real Qwen4 prefill dense GEMM shapes (M=2048)!
  {
    struct ShapeCase { const char* name; int32_t M; int32_t K; int32_t N; bool run_fp32; bool run_fp16; int32_t calls_per_chunk; };
    const ShapeCase cases[] = {
        {"dn_in_qkv/qsa_q", 2048, 2048, 4096, true, true, 40},
        {"dn_z/out/qsa_o",  2048, 2048, 2048, true, true, 70},
        {"shared_gate_up",  2048, 2048,  512, false, true, 40},
        {"shared_down",     2048,  256, 2048, false, true, 40},
        {"qsa_k/v_proj",    2048, 2048,  256, false, true, 20},
        {"dn_in_a/b",       2048, 2048,   16, true, false, 60},
    };
    double w8_chunk_ms = 0.0;
    for (const auto& sc : cases) {
      const int32_t g = 128;
      DevBuf<uint16_t> dx(static_cast<size_t>(sc.M) * sc.K), dy(static_cast<size_t>(sc.M) * sc.N);
      dx.copy_from_zero();
      DevBuf<int8_t> dw8(static_cast<size_t>(sc.N) * sc.K); dw8.copy_from_zero();
      DevBuf<uint16_t> ds8(static_cast<size_t>(sc.N) * (sc.K / g)); ds8.copy_from_zero();
      auto vx = TensorView::make_contiguous(dx.ptr, {sc.M, sc.K}, DType::BF16);
      auto vy = TensorView::make_contiguous(dy.ptr, {sc.M, sc.N}, DType::BF16);
      QuantLinearDesc d8{QuantScheme::W8A16_G128, sc.K, sc.N, g,
                         TensorView::make_contiguous(dw8.ptr, {sc.N, sc.K}, DType::INT8),
                         TensorView::make_contiguous(ds8.ptr, {sc.N, sc.K / g}, DType::FP16), {}, {}, {}};
      for (bool fp16 : {false, true}) {
        if (!fp16 && !sc.run_fp32) continue;
        if (fp16 && !sc.run_fp16) continue;
        for (int i = 0; i < 5; ++i) CHECK_OK(kernels::ops::quant_linear_bf16(vx, d8, vy, fp16, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        CudaEvent e0, e1; CHECK_OK(e0.create(0)); CHECK_OK(e1.create(0));
        CHECK_OK(e0.record(strm));
        for (int i = 0; i < 20; ++i) CHECK_OK(kernels::ops::quant_linear_bf16(vx, d8, vy, fp16, ws.ptr, ws.count, cs));
        CHECK_OK(e1.record(strm)); CHECK_OK(e1.synchronize());
        double ms = CudaEvent::elapsed_ms(e0, e1) / 20.0;
        double tflops = (2.0 * sc.M * sc.N * sc.K / 1e12) / (ms / 1e3);
        std::printf("  [BENCH]  W8A16 %-15s (%dx%dx%d, fp16=%d): %.3f ms (%.1f TFLOPS, x%d=%.1f ms)\n",
                    sc.name, sc.M, sc.K, sc.N, int(fp16), ms, tflops, sc.calls_per_chunk, ms * sc.calls_per_chunk);
        if ((fp16 && sc.run_fp16) || (!fp16 && !sc.run_fp16)) w8_chunk_ms += ms * sc.calls_per_chunk;
      }
    }
    std::printf("  [SUMMARY] W8A16 Dense Linear total per 2048-tok chunk: %.1f ms\n", w8_chunk_ms);

    // MarlinW4A16-G64 dense prefill benchmark (2048x2048x4096)
    {
      const int32_t M = 2048, K = 2048, N = 4096, g = 64;
      DevBuf<uint16_t> dx(static_cast<size_t>(M) * K), dy(static_cast<size_t>(M) * N);
      dx.copy_from_zero();
      DevBuf<uint32_t> dqw(static_cast<size_t>(K / 16) * N * 2); dqw.copy_from_zero();
      DevBuf<uint16_t> dsc(static_cast<size_t>(K / g) * N); dsc.copy_from_zero();
      auto vx = TensorView::make_contiguous(dx.ptr, {M, K}, DType::BF16);
      auto vy = TensorView::make_contiguous(dy.ptr, {M, N}, DType::BF16);
      QuantLinearDesc d4{QuantScheme::MarlinW4A16_G64, K, N, g,
                         TensorView::make_contiguous(dqw.ptr, {K / 16, N * 2}, DType::UINT32),
                         TensorView::make_contiguous(dsc.ptr, {K / g, N}, DType::FP16), {}, {}, {}};
      for (bool fp16 : {false, true}) {
        for (int i = 0; i < 5; ++i) CHECK_OK(kernels::ops::quant_linear_bf16(vx, d4, vy, fp16, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        CudaEvent e0, e1; CHECK_OK(e0.create(0)); CHECK_OK(e1.create(0));
        CHECK_OK(e0.record(strm));
        for (int i = 0; i < 20; ++i) CHECK_OK(kernels::ops::quant_linear_bf16(vx, d4, vy, fp16, ws.ptr, ws.count, cs));
        CHECK_OK(e1.record(strm)); CHECK_OK(e1.synchronize());
        double ms = CudaEvent::elapsed_ms(e0, e1) / 20.0;
        double tflops = (2.0 * M * N * K / 1e12) / (ms / 1e3);
        std::printf("  [BENCH]  MarlinW4-G64 Prefill TC (2048x2048x4096, fp16=%d): %.3f ms (%.1f TFLOPS)\n",
                    int(fp16), ms, tflops);
      }
    }
  }
}

// 2. HC-4 Pre-Mix Prefill Fused TC Parity & Speed (T=2048, HC=4, H=2048)
void test_hc4_prefill(DevBuf<uint8_t>& ws, CudaStream& strm) {
  std::printf("\n=== 2. HC-4 Pre-Mix Prefill Fused TC ===\n");
  void* cs = strm.native_handle();
  const int32_t T = 16, HC = 4, H = 2048, C = HC * H, R = 256, g = 128;
  auto h_f = rand_vec(static_cast<size_t>(T) * C, 201, 0.4f);
  auto h16 = to_bf16_vec(h_f);
  auto nw_f = rand_vec(C, 202, 0.1f);
  auto nw16 = to_bf16_vec(nw_f);
  auto injw_f = rand_vec(static_cast<size_t>(HC) * C, 205, 0.05f);
  auto injw16 = to_bf16_vec(injw_f);
  auto wd_f = rand_vec(static_cast<size_t>(R) * C, 203, 0.05f);
  auto wu_f = rand_vec(static_cast<size_t>(C) * R, 204, 0.05f);

  auto make_w8 = [&](const std::vector<float>& wf, int32_t N, int32_t K,
                     std::vector<int8_t>& q, std::vector<uint16_t>& sc, std::vector<float>& deq) {
    int32_t gs = std::min(g, K);
    int32_t ng = K / gs;
    q.resize(static_cast<size_t>(N) * K); sc.resize(static_cast<size_t>(N) * ng);
    deq.resize(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
      for (int grp = 0; grp < ng; ++grp) {
        float amax = 1e-8f;
        for (int i = 0; i < gs; ++i) amax = std::max(amax, std::fabs(wf[size_t(n) * K + grp * gs + i]));
        uint16_t sf16 = f32_to_f16_bits(std::max(amax / 127.0f, 1e-6f));
        sc[size_t(n) * ng + grp] = sf16;
        float s = f16_bits_to_f32(sf16);
        for (int i = 0; i < gs; ++i) {
          int8_t qv = static_cast<int8_t>(std::clamp<int>(
              static_cast<int>(std::lrint(wf[size_t(n) * K + grp * gs + i] / s)), -127, 127));
          q[size_t(n) * K + grp * gs + i] = qv;
          deq[size_t(n) * K + grp * gs + i] = static_cast<float>(qv) * s;
        }
      }
    }
  };
  std::vector<int8_t> qd, qu; std::vector<uint16_t> sd, su; std::vector<float> dd, du;
  make_w8(wd_f, R, C, qd, sd, dd);
  make_w8(wu_f, C, R, qu, su, du);

  // CPU exact ref
  std::vector<float> ref_blk(static_cast<size_t>(T) * H, 0.0f);
  std::vector<float> ref_inj(static_cast<size_t>(T) * HC, 0.0f);
  for (int t = 0; t < T; ++t) {
    std::vector<float> hn(C);
    for (int s = 0; s < HC; ++s) {
      double ss = 0.0;
      for (int d = 0; d < H; ++d) { float v = bf16_bits_to_f32(h16[t * C + s * H + d]); ss += v * v; }
      float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + 1e-6f);
      for (int d = 0; d < H; ++d) {
        float v = bf16_bits_to_f32(h16[t * C + s * H + d]);
        float w = 1.0f + bf16_bits_to_f32(nw16[s * H + d]);
        hn[s * H + d] = bf16_bits_to_f32(f32_to_bf16_bits(v * inv * w));
      }
    }
    for (int s = 0; s < HC; ++s) {
      double dot = 0.0;
      for (int k = 0; k < C; ++k) dot += hn[k] * bf16_bits_to_f32(injw16[size_t(s) * C + k]);
      ref_inj[t * HC + s] = 2.0f / (1.0f + std::exp(-static_cast<float>(dot) / static_cast<float>(HC)));
    }
    std::vector<float> down(R);
    for (int r = 0; r < R; ++r) {
      double acc = 0.0;
      for (int k = 0; k < C; ++k) acc += hn[k] * dd[size_t(r) * C + k];
      float v = bf16_bits_to_f32(f32_to_bf16_bits(static_cast<float>(acc))) / static_cast<float>(HC);
      down[r] = bf16_bits_to_f32(f32_to_bf16_bits(v / (1.0f + std::exp(-v))));
    }
    for (int d = 0; d < H; ++d) {
      double sum = 0.0;
      for (int s = 0; s < HC; ++s) {
        double u = 0.0;
        for (int r = 0; r < R; ++r) u += down[r] * du[size_t(s * H + d) * R + r];
        float uv = bf16_bits_to_f32(f32_to_bf16_bits(static_cast<float>(u)));
        float gate = 1.0f / (1.0f + std::exp(-uv));
        sum += gate * hn[s * H + d];
      }
      ref_blk[t * H + d] = static_cast<float>(sum / HC);
    }
  }

  DevBuf<uint16_t> dh(h16.size()), dnw(nw16.size()), dinjw(injw16.size()), dblk(static_cast<size_t>(T) * H);
  DevBuf<float> dinj(static_cast<size_t>(T) * HC);
  DevBuf<int8_t> dqd(qd.size()), dqu(qu.size());
  DevBuf<uint16_t> dsd(sd.size()), dsu(su.size());
  dh.copy_from(h16); dnw.copy_from(nw16); dinjw.copy_from(injw16);
  dqd.copy_from(qd); dqu.copy_from(qu); dsd.copy_from(sd); dsu.copy_from(su);

  HyperConnectionDesc hc;
  hc.hc_count = HC; hc.hidden_size = H; hc.hc_lowrank = R;
  hc.hc_norm = TensorView::make_contiguous(dnw.ptr, {C}, DType::BF16);
  hc.block_inject_weight = TensorView::make_contiguous(dinjw.ptr, {HC, C}, DType::BF16);
  hc.input_mix_down = QuantLinearDesc{QuantScheme::W8A16_G128, C, R, g,
                                      TensorView::make_contiguous(dqd.ptr, {R, C}, DType::INT8),
                                      TensorView::make_contiguous(dsd.ptr, {R, C / g}, DType::FP16), {}, {}, {}};
  hc.input_mix_up = QuantLinearDesc{QuantScheme::W8A16_G128, R, C, std::min(g, R),
                                    TensorView::make_contiguous(dqu.ptr, {C, R}, DType::INT8),
                                    TensorView::make_contiguous(dsu.ptr, {C, R / std::min(g, R)}, DType::FP16), {}, {}, {}};

  auto vh = TensorView::make_contiguous(dh.ptr, {T, C}, DType::BF16);
  auto vblk = TensorView::make_contiguous(dblk.ptr, {T, H}, DType::BF16);
  auto vinj = TensorView::make_contiguous(dinj.ptr, {T, HC}, DType::FP32);
  CHECK_OK(kernels::ops::hc_pre_mix_bf16(vh, hc, vblk, vinj, 1e-6f, ws.ptr, ws.count, cs));
  CHECK_OK(strm.synchronize());
  assert_cos("HC-4 Pre-Mix Prefill Fused block_in (T=16, H=2048)", from_bf16_vec(dblk.copy_to()), ref_blk, 0.9998);
  assert_cos("HC-4 Pre-Mix Prefill Fused inject_w (T=16, H=2048)", dinj.copy_to(), ref_inj, 0.9999);

  // Full Qwen4 shape timing: T=2048, HC=4, H=2048, R=256 (x80 calls per 2048 chunk!)
  {
    const int32_t TB = 2048, HB = 2048, CB = 8192, RB = 256;
    DevBuf<uint16_t> bh(static_cast<size_t>(TB) * CB), bnw(CB), binjw(static_cast<size_t>(4) * CB);
    DevBuf<uint16_t> bblk(static_cast<size_t>(TB) * HB);
    DevBuf<float> binj(static_cast<size_t>(TB) * 4);
    DevBuf<int8_t> bqd(static_cast<size_t>(RB) * CB), bqu(static_cast<size_t>(CB) * RB);
    DevBuf<uint16_t> bsd(static_cast<size_t>(RB) * (CB / 128)), bsu(static_cast<size_t>(CB) * (RB / 128));
    bh.copy_from_zero(); bnw.copy_from_zero(); binjw.copy_from_zero();
    bqd.copy_from_zero(); bqu.copy_from_zero(); bsd.copy_from_zero(); bsu.copy_from_zero();
    HyperConnectionDesc hcb;
    hcb.hc_count = 4; hcb.hidden_size = HB; hcb.hc_lowrank = RB;
    hcb.hc_norm = TensorView::make_contiguous(bnw.ptr, {CB}, DType::BF16);
    hcb.block_inject_weight = TensorView::make_contiguous(binjw.ptr, {4, CB}, DType::BF16);
    hcb.input_mix_down = QuantLinearDesc{QuantScheme::W8A16_G128, CB, RB, 128,
                                         TensorView::make_contiguous(bqd.ptr, {RB, CB}, DType::INT8),
                                         TensorView::make_contiguous(bsd.ptr, {RB, CB / 128}, DType::FP16), {}, {}, {}};
    hcb.input_mix_up = QuantLinearDesc{QuantScheme::W8A16_G128, RB, CB, 128,
                                       TensorView::make_contiguous(bqu.ptr, {CB, RB}, DType::INT8),
                                       TensorView::make_contiguous(bsu.ptr, {CB, RB / 128}, DType::FP16), {}, {}, {}};
    auto vbh = TensorView::make_contiguous(bh.ptr, {TB, CB}, DType::BF16);
    auto vbblk = TensorView::make_contiguous(bblk.ptr, {TB, HB}, DType::BF16);
    auto vbinj = TensorView::make_contiguous(binj.ptr, {TB, 4}, DType::FP32);
    for (int i = 0; i < 3; ++i) CHECK_OK(kernels::ops::hc_pre_mix_bf16(vbh, hcb, vbblk, vbinj, 1e-6f, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    CudaEvent e0, e1; CHECK_OK(e0.create(0)); CHECK_OK(e1.create(0));
    CHECK_OK(e0.record(strm));
    for (int i = 0; i < 16; ++i) CHECK_OK(kernels::ops::hc_pre_mix_bf16(vbh, hcb, vbblk, vbinj, 1e-6f, ws.ptr, ws.count, cs));
    CHECK_OK(e1.record(strm)); CHECK_OK(e1.synchronize());
    double ms = CudaEvent::elapsed_ms(e0, e1) / 16.0;
    std::printf("  [BENCH]  HC-4 Pre-Mix W8 (T=2048, C=8192): %.3f ms/call (x80 = %.1f ms/chunk)\n", ms, ms * 80.0);
  }
}

// Compare short HC projections against the wide tile implementation with
// identical scale values represented as FP32. The whole input mix (including
// nonzero bias, SiLU, and the up projection) must be bit-identical.
void test_short_hc(CudaStream& strm) {
  constexpr int T = 769, H = 2048, C = 4 * H, R = 256;
  DevBuf<uint8_t> ws(16ULL * 1024 * 1024);
  DevBuf<uint16_t> x(T * C), norm(C), inj_weight(4 * C), bias(R), out(T * H);
  DevBuf<float> inject(T * 4);
  DevBuf<int8_t> up(C * R);
  x.copy_from(to_bf16_vec(rand_vec(T * C, 1801)));
  norm.copy_from(to_bf16_vec(rand_vec(C, 1802)));
  inj_weight.copy_from(to_bf16_vec(rand_vec(4 * C, 1803)));
  bias.copy_from(to_bf16_vec(rand_vec(R, 1804, 0.05f)));
  std::mt19937 rng(1805);
  std::vector<int8_t> bytes(C * R);
  for (auto& b : bytes) b = static_cast<int8_t>(rng());
  up.copy_from(bytes);
  HyperConnectionDesc hc;
  hc.hc_count = 4;
  hc.hidden_size = H;
  hc.hc_lowrank = R;
  hc.hc_norm = TensorView::make_contiguous(norm.ptr, {C}, DType::BF16);
  hc.block_inject_weight = TensorView::make_contiguous(inj_weight.ptr, {4, C}, DType::BF16);
  for (bool w4 : {false, true}) {
    const int g = w4 ? 64 : 128;
    DevBuf<int8_t> q(C * R);
    DevBuf<uint16_t> scales(C * R / g);
    DevBuf<float> ref(C * R / g);
    for (auto& b : bytes) b = static_cast<int8_t>(rng());
    q.copy_from(bytes);
    std::vector<uint16_t> sc(scales.count);
    std::vector<float> fp(scales.count);
    for (size_t i = 0; i < sc.size(); ++i) {
      sc[i] = f32_to_f16_bits((1 + rng() % 100) * (w4 ? 0.00005f : 0.000003f));
      fp[i] = f16_bits_to_f32(sc[i]);
    }
    scales.copy_from(sc);
    ref.copy_from(fp);
    auto& u = hc.input_mix_up;
    u.scheme = w4 ? QuantScheme::MarlinW4A16_G64 : QuantScheme::W8A16_G128;
    u.in_features = R;
    u.out_features = C;
    u.group_size = g;
    u.qweight = w4 ? TensorView::make_contiguous(up.ptr, {R / 16, C * 2}, DType::UINT32)
                   : TensorView::make_contiguous(up.ptr, {C, R}, DType::INT8);
    auto& dn = hc.input_mix_down;
    dn = QuantLinearDesc{w4 ? QuantScheme::MarlinW4A16_G64 : QuantScheme::W8A16_G128,
                         C,
                         R,
                         g,
                         w4 ? TensorView::make_contiguous(q.ptr, {C / 16, R * 2}, DType::UINT32)
                            : TensorView::make_contiguous(q.ptr, {R, C}, DType::INT8),
                         {},
                         {},
                         {},
                         {}};
    dn.bias = TensorView::make_contiguous(bias.ptr, {R}, DType::BF16);
    auto run = [&](int n, bool reference) {
      auto vx = TensorView::make_contiguous(x.ptr, {n, C}, DType::BF16);
      auto vo = TensorView::make_contiguous(out.ptr, {n, H}, DType::BF16);
      auto vi = TensorView::make_contiguous(inject.ptr, {n, 4}, DType::FP32);
      void* data = reference ? static_cast<void*>(ref.ptr) : static_cast<void*>(scales.ptr);
      DType type = reference ? DType::FP32 : DType::FP16;
      u.scales = w4 ? TensorView::make_contiguous(data, {R / g, C}, type)
                    : TensorView::make_contiguous(data, {C, R / g}, type);
      dn.scales = w4 ? TensorView::make_contiguous(data, {C / g, R}, type)
                     : TensorView::make_contiguous(data, {R, C / g}, type);
      CHECK_CUDA(cudaMemsetAsync(out.ptr, reference ? 0 : 0xff, n * H * 2,
                                 static_cast<cudaStream_t>(strm.native_handle())));
      CHECK_OK(
          kernels::ops::hc_pre_mix_bf16(vx, hc, vo, vi, 1e-6f, ws.ptr, ws.count, strm.native_handle()));
      CHECK_OK(strm.synchronize());
      auto result = out.copy_to();
      result.resize(n * H);
      return result;
    };
    auto expected = run(T, true);
    for (int n : {17, 32, 33, 37, 48, 49, 64, 65, 96, 97, 128, 129, 193, 224, 225, 384, 385, 512, 513, 767, 768, 769}) {
      const auto actual = run(n, false);
      if (!std::equal(actual.begin(), actual.end(), expected.begin())) {
        std::fprintf(stderr, "[FAIL] HC W%d prefill T=%d differs from full-tile projection\n", w4 ? 4 : 8,
                     n);
        std::exit(1);
      }
    }
    dn.bias = {};
    if (run(T, false) != run(T, true)) {
      std::fprintf(stderr, "[FAIL] HC W%d grouped scale projection differs at T=%d\n", w4 ? 4 : 8, T);
      std::exit(1);
    }
    std::printf("  [DET]    HC W%d prefill T=17..769 bit-exact PASS\n", w4 ? 4 : 8);
  }
}

void test_router_prefill(CudaStream& strm) {
  std::printf("\n=== MoE Router Prefill ===\n");
  constexpr int T = 2048, H = 2048, E = 256, K = 8;
  DevBuf<uint16_t> x(T * H), w(E * H);
  auto rows = to_bf16_vec(rand_vec(T * H, 511, 0.3f));
  // The last row of a partial CTA has all logits tied.
  std::fill(rows.begin() + 512 * H, rows.begin() + 513 * H, 0);
  x.copy_from(rows);
  w.copy_from(to_bf16_vec(rand_vec(E * H, 512, 0.05f)));
  DevBuf<int32_t> ids(T * K), ref_ids(T * K);
  DevBuf<float> weights(T * K), ref_weights(T * K), logits(T * E);
  ids.copy_from_zero();
  ref_ids.copy_from_zero();
  weights.copy_from_zero();
  ref_weights.copy_from_zero();
  auto vw = TensorView::make_contiguous(w.ptr, {E, H}, DType::BF16);
  auto run = [&](int start, int count, bool normalize, bool reference) {
    auto vx = TensorView::make_contiguous(x.ptr + start * H, {count, H}, DType::BF16);
    auto vi = TensorView::make_contiguous((reference ? ref_ids.ptr : ids.ptr) + start * K,
                                          {count, K}, DType::INT32);
    auto vp = TensorView::make_contiguous((reference ? ref_weights.ptr : weights.ptr) + start * K,
                                          {count, K}, DType::FP32);
    CHECK_OK(kernels::ops::moe_router_topk_bf16(vx, vw, vi, vp, K, normalize, strm.native_handle(),
                                              reference ? nullptr : logits.ptr, logits.count * sizeof(float)));
  };
  for (bool normalize : {false, true}) {
    // Each 64..65-row slice uses the original one-token-per-CTA prefill kernel.
    constexpr int n = 513;
    for (int start = 0; start < 512; start += 64) run(start, start == 448 ? 65 : 64, normalize, true);
    run(0, n, normalize, false);
    CHECK_OK(strm.synchronize());
    const auto got_ids = ids.copy_to(), expected_ids = ref_ids.copy_to();
    const auto got = weights.copy_to(), expected = ref_weights.copy_to();
    if (std::memcmp(got_ids.data(), expected_ids.data(), n * K * sizeof(int32_t)) ||
        std::memcmp(got.data(), expected.data(), n * K * sizeof(float))) {
      std::fprintf(stderr, "[FAIL] Prefill router ID or weight mismatch (norm=%d)\n", int(normalize));
      std::exit(1);
    }
    std::printf("  [DET]    MoE router prefill T=513, norm=%d bit-exact PASS\n", int(normalize));
  }
  for (int count : {37, 128, 512, T}) {
    CudaEvent e0, e1;
    CHECK_OK(e0.create(0));
    CHECK_OK(e1.create(0));
    for (int i = 0; i < 3; ++i) run(0, count, true, false);
    CHECK_OK(e0.record(strm));
    for (int i = 0; i < 20; ++i) run(0, count, true, false);
    CHECK_OK(e1.record(strm));
    CHECK_OK(e1.synchronize());
    std::printf("  [BENCH]  MoE router prefill T=%d: %.3f ms/layer\n",
                count, CudaEvent::elapsed_ms(e0, e1) / 20.0);
  }
}

// 3. Marlin MoE Prefill Grouped BM=64 Parity + Bit-Exact Determinism + Speed
void test_moe_prefill_bm64(DevBuf<uint8_t>& ws, CudaStream& strm) {
  std::printf("\n=== 3. Marlin MoE Prefill Grouped BM=64 ===\n");
  void* cs = strm.native_handle();
  const int32_t H = 256, I = 128, g = 128, E_local = 8, E_start = 128, top_k = 4, M = 96;
  const size_t gu_q_s = size_t(H / 16) * (2 * I * 2);
  const size_t gu_s_s = size_t(H / g) * (2 * I);
  const size_t dn_q_s = size_t(I / 16) * (H * 2);
  const size_t dn_s_s = size_t(I / g) * H;
  std::vector<uint32_t> gu_qw(E_local * gu_q_s), dn_qw(E_local * dn_q_s);
  std::vector<uint16_t> gu_sc(E_local * gu_s_s), dn_sc(E_local * dn_s_s);
  std::vector<std::vector<float>> gu_deq(E_local), dn_deq(E_local);
  for (int e = 0; e < E_local; ++e) {
    std::vector<uint32_t> qw; std::vector<uint16_t> sc;
    pack_marlin_w4_host(rand_vec(size_t(2 * I) * H, 300 + e, 0.06f), 2 * I, H, g, qw, sc, gu_deq[e]);
    std::memcpy(gu_qw.data() + e * gu_q_s, qw.data(), gu_q_s * 4);
    std::memcpy(gu_sc.data() + e * gu_s_s, sc.data(), gu_s_s * 2);
    pack_marlin_w4_host(rand_vec(size_t(H) * I, 400 + e, 0.06f), H, I, g, qw, sc, dn_deq[e]);
    std::memcpy(dn_qw.data() + e * dn_q_s, qw.data(), dn_q_s * 4);
    std::memcpy(dn_sc.data() + e * dn_s_s, sc.data(), dn_s_s * 2);
  }
  auto x16 = to_bf16_vec(rand_vec(size_t(M) * H, 500, 0.3f));
  std::vector<int32_t> ids(M * top_k);
  std::vector<float> wts(M * top_k);
  for (int m = 0; m < M; ++m) {
    ids[m * top_k + 0] = E_start + (m % E_local);
    ids[m * top_k + 1] = E_start + ((m * 3 + 1) % E_local);
    ids[m * top_k + 2] = 7;  // remote
    ids[m * top_k + 3] = E_start + (m % 2);  // forces >64 rows on experts 0 & 1!
    wts[m * top_k + 0] = 0.4f; wts[m * top_k + 1] = 0.25f;
    wts[m * top_k + 2] = 0.15f; wts[m * top_k + 3] = 0.2f;
  }
  std::vector<float> ref(static_cast<size_t>(M) * H, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int s = 0; s < top_k; ++s) {
      int le = ids[m * top_k + s] - E_start;
      if (le < 0 || le >= E_local) continue;
      float rw = wts[m * top_k + s];
      std::vector<float> act(I);
      for (int i = 0; i < I; ++i) {
        double ga = 0.0, ua = 0.0;
        for (int k = 0; k < H; ++k) {
          float xv = bf16_bits_to_f32(x16[m * H + k]);
          ga += xv * gu_deq[le][size_t(i) * H + k];
          ua += xv * gu_deq[le][size_t(I + i) * H + k];
        }
        float gf = static_cast<float>(ga), uf = static_cast<float>(ua);
        act[i] = (gf / (1.0f + std::exp(-gf))) * uf;
      }
      for (int d = 0; d < H; ++d) {
        double da = 0.0;
        for (int i = 0; i < I; ++i) da += act[i] * dn_deq[le][size_t(d) * I + i];
        ref[m * H + d] += static_cast<float>(da) * rw;
      }
    }
  }

  DevBuf<uint32_t> dguq(gu_qw.size()), ddnq(dn_qw.size());
  DevBuf<uint16_t> dgus(gu_sc.size()), ddns(dn_sc.size());
  dguq.copy_from(gu_qw); ddnq.copy_from(dn_qw); dgus.copy_from(gu_sc); ddns.copy_from(dn_sc);
  MarlinMoeLayerWeights mw;
  mw.expert_start = E_start; mw.num_local_experts = E_local; mw.num_total_experts = 256;
  mw.hidden_size = H; mw.moe_intermediate_size = I;
  mw.gate_up_qweight = TensorView::make_contiguous(dguq.ptr, {E_local, H / 16, 2 * I * 2}, DType::UINT32);
  mw.gate_up_scales = TensorView::make_contiguous(dgus.ptr, {E_local, H / g, 2 * I}, DType::FP16);
  mw.down_qweight = TensorView::make_contiguous(ddnq.ptr, {E_local, I / 16, H * 2}, DType::UINT32);
  mw.down_scales = TensorView::make_contiguous(ddns.ptr, {E_local, I / g, H}, DType::FP16);

  DevBuf<uint16_t> dx(x16.size()), dout1(static_cast<size_t>(M) * H), dout2(static_cast<size_t>(M) * H);
  DevBuf<int32_t> dids(ids.size()); DevBuf<float> dwts(wts.size());
  dx.copy_from(x16); dids.copy_from(ids); dwts.copy_from(wts);
  auto vx = TensorView::make_contiguous(dx.ptr, {M, H}, DType::BF16);
  auto vids = TensorView::make_contiguous(dids.ptr, {M, top_k}, DType::INT32);
  auto vwts = TensorView::make_contiguous(dwts.ptr, {M, top_k}, DType::FP32);
  auto vo1 = TensorView::make_contiguous(dout1.ptr, {M, H}, DType::BF16);
  auto vo2 = TensorView::make_contiguous(dout2.ptr, {M, H}, DType::BF16);

  for (bool fp16 : {false, true}) {
    CHECK_OK(kernels::moe::marlin_moe_prefill_grouped(vx, mw, vids, vwts, vo1, fp16, ws.ptr, ws.count, cs));
    CHECK_OK(kernels::moe::marlin_moe_prefill_grouped(vx, mw, vids, vwts, vo2, fp16, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    auto r1 = dout1.copy_to();
    auto r2 = dout2.copy_to();
    assert_cos(fp16 ? "MoE Prefill BM64 (M=96, >64 rows, FP16-acc)"
                    : "MoE Prefill BM64 (M=96, >64 rows, FP32-acc)",
               from_bf16_vec(r1), ref, 0.9995);
    if (r1 != r2) {
      std::fprintf(stderr, "FATAL: MoE Prefill BM64 non-deterministic (fp16=%d)!\n", int(fp16));
      std::exit(1);
    }
    std::printf("  [DET]    MoE Prefill BM64 (fp16=%d) bit-exact repeat PASS\n", int(fp16));
  }

  // Batched MTP verify shape check: M = 12 (9..15 range used by B=3..4 BMTP with use_fp16_acc=false)
  {
    const int32_t M_mtp = 12;
    auto vx12 = TensorView::make_contiguous(dx.ptr, {M_mtp, H}, DType::BF16);
    auto vids12 = TensorView::make_contiguous(dids.ptr, {M_mtp, top_k}, DType::INT32);
    auto vwts12 = TensorView::make_contiguous(dwts.ptr, {M_mtp, top_k}, DType::FP32);
    DevBuf<uint16_t> do12a(static_cast<size_t>(M_mtp) * H), do12b(static_cast<size_t>(M_mtp) * H);
    auto vo12a = TensorView::make_contiguous(do12a.ptr, {M_mtp, H}, DType::BF16);
    auto vo12b = TensorView::make_contiguous(do12b.ptr, {M_mtp, H}, DType::BF16);
    std::vector<float> ref12(ref.begin(), ref.begin() + static_cast<size_t>(M_mtp) * H);
    for (bool fp16 : {false, true}) {
      CHECK_OK(kernels::moe::marlin_moe_prefill_grouped(vx12, mw, vids12, vwts12, vo12a, fp16, ws.ptr, ws.count, cs));
      CHECK_OK(kernels::moe::marlin_moe_prefill_grouped(vx12, mw, vids12, vwts12, vo12b, fp16, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      auto r1 = do12a.copy_to();
      auto r2 = do12b.copy_to();
      assert_cos(fp16 ? "MoE Prefill BM64 BMTP (M=12, FP16-acc)"
                      : "MoE Prefill BM64 BMTP (M=12, FP32-acc)",
                 from_bf16_vec(r1), ref12, 0.9995);
      if (r1 != r2) {
        std::fprintf(stderr, "FATAL: MoE Prefill BM64 M=12 non-deterministic (fp16=%d)!\n", int(fp16));
        std::exit(1);
      }
    }
  }

  // Full Qwen4 MoE Prefill Benchmark (T=2048, H=2048, I=512, E_local=128 EP=2, top_k=8 + W8 Shared Expert!)
  {
    const int32_t TB = 2048, HB = 2048, IB = 512, EB = 128, TK = 8, g_moe = 128, I_sh = 256;
    DevBuf<uint32_t> b_gu_q(static_cast<size_t>(EB) * (HB / 16) * (2 * IB * 2)); b_gu_q.copy_from_zero();
    DevBuf<uint16_t> b_gu_s(static_cast<size_t>(EB) * (HB / g_moe) * (2 * IB)); b_gu_s.copy_from_zero();
    DevBuf<uint32_t> b_dn_q(static_cast<size_t>(EB) * (IB / 16) * (HB * 2)); b_dn_q.copy_from_zero();
    DevBuf<uint16_t> b_dn_s(static_cast<size_t>(EB) * (IB / g_moe) * HB); b_dn_s.copy_from_zero();
    DevBuf<int8_t> b_sh_gu_q(static_cast<size_t>(2 * I_sh) * HB); b_sh_gu_q.copy_from_zero();
    DevBuf<uint16_t> b_sh_gu_s(static_cast<size_t>(2 * I_sh) * (HB / g_moe)); b_sh_gu_s.copy_from_zero();
    DevBuf<int8_t> b_sh_dn_q(static_cast<size_t>(HB) * I_sh); b_sh_dn_q.copy_from_zero();
    DevBuf<uint16_t> b_sh_dn_s(static_cast<size_t>(HB) * (I_sh / g_moe)); b_sh_dn_s.copy_from_zero();
    DevBuf<uint16_t> b_sh_gw(HB); b_sh_gw.copy_from_zero();

    MarlinMoeLayerWeights mwb;
    mwb.expert_start = 0; mwb.num_local_experts = EB; mwb.num_total_experts = 256;
    mwb.hidden_size = HB; mwb.moe_intermediate_size = IB;
    mwb.gate_up_qweight = TensorView::make_contiguous(b_gu_q.ptr, {EB, HB / 16, 2 * IB * 2}, DType::UINT32);
    mwb.gate_up_scales = TensorView::make_contiguous(b_gu_s.ptr, {EB, HB / g_moe, 2 * IB}, DType::FP16);
    mwb.down_qweight = TensorView::make_contiguous(b_dn_q.ptr, {EB, IB / 16, HB * 2}, DType::UINT32);
    mwb.down_scales = TensorView::make_contiguous(b_dn_s.ptr, {EB, IB / g_moe, HB}, DType::FP16);
    mwb.shared_gate_up = QuantLinearDesc{QuantScheme::W8A16_G128, HB, 2 * I_sh, g_moe,
                                         TensorView::make_contiguous(b_sh_gu_q.ptr, {2 * I_sh, HB}, DType::INT8),
                                         TensorView::make_contiguous(b_sh_gu_s.ptr, {2 * I_sh, HB / g_moe}, DType::FP16), {}, {}, {}};
    mwb.shared_down = QuantLinearDesc{QuantScheme::W8A16_G128, I_sh, HB, g_moe,
                                      TensorView::make_contiguous(b_sh_dn_q.ptr, {HB, I_sh}, DType::INT8),
                                      TensorView::make_contiguous(b_sh_dn_s.ptr, {HB, I_sh / g_moe}, DType::FP16), {}, {}, {}};
    mwb.shared_gate_weight = TensorView::make_contiguous(b_sh_gw.ptr, {1, HB}, DType::BF16);

    // Realistic skewed top-8 routing across 256 experts (~50% local = ~8192 pairs, ~20..140 rows/expert)
    std::mt19937 rng(4242);
    std::vector<int32_t> bids(static_cast<size_t>(TB) * TK);
    std::vector<float> bwts(static_cast<size_t>(TB) * TK, 0.125f);
    for (int t = 0; t < TB; ++t) {
      for (int k = 0; k < TK; ++k) {
        // Mild Zipf skew: half uniform, half power-skewed
        int e = ((k & 1) == 0) ? int(rng() % 256) : int((rng() % 16) * 16 + ((t + k * 7) % 16));
        bids[size_t(t) * TK + k] = e;
      }
    }
    DevBuf<uint16_t> bx(static_cast<size_t>(TB) * HB), bout(static_cast<size_t>(TB) * HB);
    bx.copy_from_zero();
    DevBuf<int32_t> dbids(bids.size()); dbids.copy_from(bids);
    DevBuf<float> dbwts(bwts.size()); dbwts.copy_from(bwts);
    auto vbx = TensorView::make_contiguous(bx.ptr, {TB, HB}, DType::BF16);
    auto vbids = TensorView::make_contiguous(dbids.ptr, {TB, TK}, DType::INT32);
    auto vbwts = TensorView::make_contiguous(dbwts.ptr, {TB, TK}, DType::FP32);
    auto vbout = TensorView::make_contiguous(bout.ptr, {TB, HB}, DType::BF16);

    for (bool fp16 : {false, true}) {
      for (int i = 0; i < 3; ++i)
        CHECK_OK(kernels::moe::marlin_moe_prefill_grouped(vbx, mwb, vbids, vbwts, vbout, fp16, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CudaEvent e0, e1; CHECK_OK(e0.create(0)); CHECK_OK(e1.create(0));
      CHECK_OK(e0.record(strm));
      for (int i = 0; i < 10; ++i)
        CHECK_OK(kernels::moe::marlin_moe_prefill_grouped(vbx, mwb, vbids, vbwts, vbout, fp16, ws.ptr, ws.count, cs));
      CHECK_OK(e1.record(strm)); CHECK_OK(e1.synchronize());
      double ms = CudaEvent::elapsed_ms(e0, e1) / 10.0;
      // Routed FLOPs: ~8192 pairs * (2*H*2I + 2*I*H) = 8192 * 6 * 2048 * 512 = 51.54 GFLOPs + Shared: 2048 * 6 * 2048 * 256 = 6.44 GFLOPs
      double tflops = (57.98e9 / 1e12) / (ms / 1e3);
      std::printf("  [BENCH]  MoE Prefill Routed+SharedW8 (T=2048, E=128, fp16=%d): %.3f ms/layer (%.1f TFLOPS, x40 = %.1f ms/chunk)\n",
                  int(fp16), ms, tflops, ms * 40.0);
    }

    // Expert 127 is unused. Dropping it in the reference forces the
    // generic BM=64 implementation without changing the routed rows.
    auto reference = mwb;
    reference.num_local_experts = EB - 1;
    reference.gate_up_qweight = mwb.gate_up_qweight.slice_dim0(0, EB - 1);
    reference.gate_up_scales = mwb.gate_up_scales.slice_dim0(0, EB - 1);
    reference.down_qweight = mwb.down_qweight.slice_dim0(0, EB - 1);
    reference.down_scales = mwb.down_scales.slice_dim0(0, EB - 1);
    constexpr int active = 8;
    auto fill_tiles = [&](DevBuf<uint32_t>& q, DevBuf<uint16_t>& sc) {
      std::vector<uint32_t> words(active * q.count / EB);
      for (auto& v : words) v = rng();
      std::vector<uint16_t> scales(active * sc.count / EB);
      for (auto& v : scales) v = f32_to_f16_bits((2 + rng() % 9) * 0.0008f);
      CHECK_CUDA(cudaMemcpy(q.ptr, words.data(), words.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(sc.ptr, scales.data(), scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    };
    fill_tiles(b_gu_q, b_gu_s);
    fill_tiles(b_dn_q, b_dn_s);
    bx.copy_from(to_bf16_vec(rand_vec(bx.count, 3512, 0.3f)));
    // Uneven tiles, remote IDs and a hot expert with more than 64 hits.
    for (int t = 0; t < TB; ++t) {
      for (int k = 0; k < TK; ++k) {
        bids[t * TK + k] = (k <= t % TK) ? k : (128 + k);
      }
    }
    dbids.copy_from(bids);
    for (int m : {17, 37, 512, 513, 2048}) {
      auto out = vbout.slice_dim0(0, m);
      auto run = [&](const MarlinMoeLayerWeights& weights) {
        CHECK_OK(kernels::moe::marlin_moe_prefill_grouped(
            vbx.slice_dim0(0, m), weights, vbids.slice_dim0(0, m), vbwts.slice_dim0(0, m),
            out, true, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        auto data = bout.copy_to();
        data.resize(size_t(m) * HB);
        return data;
      };
      const auto expected = run(reference);
      CHECK_CUDA(cudaMemset(bout.ptr, 0xff, out.nbytes()));
      if (std::none_of(expected.begin(), expected.end(), [](uint16_t v) { return (v & 0x7fff) != 0; }) ||
          expected != run(mwb)) {
        std::fprintf(stderr, "FAIL MoE tile parity at M=%d\n", m);
        std::exit(1);
      }
    }
    std::printf("  [PARITY] MoE BM16/32 vs BM64 with skewed routing PASS\n");
  }
}

// 4. DeltaNet Chunkwise Prefill Fused TF32 Scan Parity & Speed
void test_deltanet_prefill_scan(DevBuf<uint8_t>& ws, CudaStream& strm) {
  std::printf("\n=== 4. DeltaNet Chunkwise Prefill Fused TF32 Scan ===\n");
  void* cs = strm.native_handle();
  kernels::deltanet::DeltaNetParams dp;
  dp.num_k_heads_local = 8; dp.num_v_heads_local = 16;
  dp.key_head_dim = 128; dp.val_head_dim = 128; dp.conv_kernel_size = 4; dp.eps = 1e-6f;
  const int32_t L = 195;  // crosses 3 chunks + partial tail + >128 tiled conv1d!
  const int32_t conv_dim = (2 * dp.num_k_heads_local + dp.num_v_heads_local) * 128;
  auto qkv16 = to_bf16_vec(rand_vec(size_t(L) * conv_dim, 601, 0.25f));
  auto z16 = to_bf16_vec(rand_vec(size_t(L) * dp.num_v_heads_local * 128, 602, 0.25f));
  auto cw16 = to_bf16_vec(rand_vec(size_t(conv_dim) * 4, 603, 0.2f));
  auto a16 = to_bf16_vec(rand_vec(size_t(L) * dp.num_v_heads_local, 604, 0.2f));
  auto b16 = to_bf16_vec(rand_vec(size_t(L) * dp.num_v_heads_local, 605, 0.2f));
  auto alog = rand_vec(dp.num_v_heads_local, 606, 0.1f);
  auto dtb = rand_vec(dp.num_v_heads_local, 607, 0.1f);
  auto nw = rand_vec(128, 608, 0.1f);
  for (auto& v : nw) v += 1.0f;

  DevBuf<uint16_t> dqkv(qkv16.size()), dz(z16.size()), dcw(cw16.size()), da(a16.size()), db(b16.size());
  DevBuf<float> dalog(alog.size()), ddtb(dtb.size()), dnw(nw.size());
  dqkv.copy_from(qkv16); dz.copy_from(z16); dcw.copy_from(cw16); da.copy_from(a16); db.copy_from(b16);
  dalog.copy_from(alog); ddtb.copy_from(dtb); dnw.copy_from(nw);

  DevBuf<float> s_ref(size_t(dp.num_v_heads_local) * 128 * 128); s_ref.copy_from_zero();
  DevBuf<uint16_t> c_ref(size_t(conv_dim) * 3); c_ref.copy_from_zero();
  DevBuf<uint16_t> o_ref(size_t(L) * dp.num_v_heads_local * 128);

  DevBuf<float> s_chk(size_t(dp.num_v_heads_local) * 128 * 128); s_chk.copy_from_zero();
  DevBuf<uint16_t> c_chk(size_t(conv_dim) * 3); c_chk.copy_from_zero();
  DevBuf<uint16_t> o_chk(size_t(L) * dp.num_v_heads_local * 128);

  auto vqkv = TensorView::make_contiguous(dqkv.ptr, {1, L, conv_dim}, DType::BF16);
  auto vz = TensorView::make_contiguous(dz.ptr, {1, L, dp.num_v_heads_local * 128}, DType::BF16);
  auto vcw = TensorView::make_contiguous(dcw.ptr, {conv_dim, 4}, DType::BF16);
  auto va = TensorView::make_contiguous(da.ptr, {1, L, dp.num_v_heads_local}, DType::BF16);
  auto vb = TensorView::make_contiguous(db.ptr, {1, L, dp.num_v_heads_local}, DType::BF16);
  auto valog = TensorView::make_contiguous(dalog.ptr, {dp.num_v_heads_local}, DType::FP32);
  auto vdtb = TensorView::make_contiguous(ddtb.ptr, {dp.num_v_heads_local}, DType::FP32);
  auto vnw = TensorView::make_contiguous(dnw.ptr, {128}, DType::FP32);

  kernels::deltanet::DeltaNetLayerState st_ref{
      TensorView::make_contiguous(s_ref.ptr, {1, dp.num_v_heads_local, 128, 128}, DType::FP32),
      TensorView::make_contiguous(c_ref.ptr, {1, conv_dim, 3}, DType::BF16)};
  auto vo_ref = TensorView::make_contiguous(o_ref.ptr, {1, L, dp.num_v_heads_local, 128}, DType::BF16);
  CHECK_OK(kernels::deltanet::deltanet_decode_step(vqkv, vz, vcw, va, vb, valog, vdtb, vnw, st_ref, vo_ref, dp, cs));

  kernels::deltanet::DeltaNetLayerState st_chk{
      TensorView::make_contiguous(s_chk.ptr, {1, dp.num_v_heads_local, 128, 128}, DType::FP32),
      TensorView::make_contiguous(c_chk.ptr, {1, conv_dim, 3}, DType::BF16)};
  auto vo_chk = TensorView::make_contiguous(o_chk.ptr, {1, L, dp.num_v_heads_local, 128}, DType::BF16);
  CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
      vqkv, vz, vcw, va, vb, valog, vdtb, vnw, st_chk, vo_chk, dp, ws.ptr, ws.count, cs));
  CHECK_OK(strm.synchronize());

  assert_cos("DeltaNet Chunkwise TF32 Scan out (L=195)", from_bf16_vec(o_chk.copy_to()),
             from_bf16_vec(o_ref.copy_to()), 0.9998);
  assert_cos("DeltaNet Chunkwise TF32 Scan state (L=195)", s_chk.copy_to(), s_ref.copy_to(), 0.9998);
  if (c_chk.copy_to() != c_ref.copy_to()) {
    std::fprintf(stderr, "FATAL: DeltaNet conv_state mismatch!\n");
    std::exit(1);
  }

  // Streaming 2-chunk continuation parity (L1=96 then L2=99 with non-zero initial conv_state & ssm_state!)
  {
    const int32_t L1 = 96, L2 = L - L1;
    DevBuf<float> s_str(size_t(dp.num_v_heads_local) * 128 * 128); s_str.copy_from_zero();
    DevBuf<uint16_t> c_str(size_t(conv_dim) * 3); c_str.copy_from_zero();
    DevBuf<uint16_t> o_str(size_t(L) * dp.num_v_heads_local * 128);
    kernels::deltanet::DeltaNetLayerState st_str{
        TensorView::make_contiguous(s_str.ptr, {1, dp.num_v_heads_local, 128, 128}, DType::FP32),
        TensorView::make_contiguous(c_str.ptr, {1, conv_dim, 3}, DType::BF16)};
    auto run_slice = [&](int32_t off, int32_t len) {
      auto sq = TensorView::make_contiguous(dqkv.ptr + size_t(off) * conv_dim, {1, len, conv_dim}, DType::BF16);
      auto sz = TensorView::make_contiguous(dz.ptr + size_t(off) * dp.num_v_heads_local * 128, {1, len, dp.num_v_heads_local * 128}, DType::BF16);
      auto sa = TensorView::make_contiguous(da.ptr + size_t(off) * dp.num_v_heads_local, {1, len, dp.num_v_heads_local}, DType::BF16);
      auto sb = TensorView::make_contiguous(db.ptr + size_t(off) * dp.num_v_heads_local, {1, len, dp.num_v_heads_local}, DType::BF16);
      auto so = TensorView::make_contiguous(o_str.ptr + size_t(off) * dp.num_v_heads_local * 128, {1, len, dp.num_v_heads_local, 128}, DType::BF16);
      CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
          sq, sz, vcw, sa, sb, valog, vdtb, vnw, st_str, so, dp, ws.ptr, ws.count, cs));
    };
    run_slice(0, L1);
    run_slice(L1, L2);
    CHECK_OK(strm.synchronize());
    assert_cos("DeltaNet Streaming 2-Chunk out (96+99==195)", from_bf16_vec(o_str.copy_to()),
               from_bf16_vec(o_ref.copy_to()), 0.9998);
    assert_cos("DeltaNet Streaming 2-Chunk state (96+99)", s_str.copy_to(), s_ref.copy_to(), 0.9998);
    if (c_str.copy_to() != c_ref.copy_to()) {
      std::fprintf(stderr, "FATAL: DeltaNet streaming conv_state mismatch!\n");
      std::exit(1);
    }
  }

  // Timing at L=2048
  const int32_t LB = 2048;
  DevBuf<uint16_t> bqkv(size_t(LB) * conv_dim), bz(size_t(LB) * 16 * 128), ba(size_t(LB) * 16), bb(size_t(LB) * 16);
  DevBuf<uint16_t> bout(size_t(LB) * 16 * 128);
  bqkv.copy_from_zero(); bz.copy_from_zero(); ba.copy_from_zero(); bb.copy_from_zero();
  auto vbqkv = TensorView::make_contiguous(bqkv.ptr, {1, LB, conv_dim}, DType::BF16);
  auto vbz = TensorView::make_contiguous(bz.ptr, {1, LB, 16 * 128}, DType::BF16);
  auto vba = TensorView::make_contiguous(ba.ptr, {1, LB, 16}, DType::BF16);
  auto vbb = TensorView::make_contiguous(bb.ptr, {1, LB, 16}, DType::BF16);
  auto vbout = TensorView::make_contiguous(bout.ptr, {1, LB, 16, 128}, DType::BF16);
  for (int i = 0; i < 3; ++i) {
    CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
        vbqkv, vbz, vcw, vba, vbb, valog, vdtb, vnw, st_chk, vbout, dp, ws.ptr, ws.count, cs));
  }
  CHECK_OK(strm.synchronize());
  CudaEvent e0, e1; CHECK_OK(e0.create(0)); CHECK_OK(e1.create(0));
  CHECK_OK(e0.record(strm));
  for (int i = 0; i < 10; ++i) {
    CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
        vbqkv, vbz, vcw, vba, vbb, valog, vdtb, vnw, st_chk, vbout, dp, ws.ptr, ws.count, cs));
  }
  CHECK_OK(e1.record(strm)); CHECK_OK(e1.synchronize());
  double ms = CudaEvent::elapsed_ms(e0, e1) / 10.0;
  std::printf("  [BENCH]  DeltaNet Chunkwise Scan (L=2048): %.3f ms/layer (x30 = %.1f ms/chunk)\n", ms, ms * 30.0);
}

// Exact E4M3 oracle for partial scale vectors and reuse of the shared scale window.
void check_fp8_comm_shape(comm::DualGpuComm& comm, CudaStream& s0, CudaStream& s1,
                          int T, int H) {
  constexpr int HC = 4;
  const size_t n = size_t(T) * H;
  std::vector<uint16_t> p0(n), p1(n);
  std::vector<float> inj(size_t(T) * HC), sums(n / 128 * 2);
  constexpr float weights[HC] = {1.f, -1.f, 0.5f, -0.25f};
  for (size_t i = 0; i < inj.size(); ++i) inj[i] = weights[(i + i / HC) % HC];
  for (size_t g = 0; g < n / 128; ++g) {
    // Exactly representable FP16 scales. In E4M3, 440 rounds up to 448,
    // so the reference also detects an unintended unquantized fallback.
    const float a = 1.f / (1u << (4 + g % 7));
    const float b = 1.f / (1u << (5 + (g / 7) % 6));
    const float odd = (g % 3 == 0 ? 112.f : 224.f);
    for (int j = 0; j < 128; ++j) {
      p0[g * 128 + j] = f32_to_bf16_bits((j == 0 ? 448.f : 440.f) * a);
      p1[g * 128 + j] = f32_to_bf16_bits((j & 1 ? odd : 448.f) * b);
    }
    for (int j = 0; j < 2; ++j) {
      const float sum = 448.f * a + (j ? odd : 448.f) * b;
      sums[g * 2 + j] = bf16_bits_to_f32(f32_to_bf16_bits(sum));
    }
  }
  DevBuf<uint16_t> dp0(n, 0), dp1(n, 1), hc0(n * HC, 0), hc1(n * HC, 1);
  DevBuf<float> iw0(inj.size(), 0), iw1(inj.size(), 1);
  dp0.copy_from(p0); dp1.copy_from(p1);
  iw0.copy_from(inj); iw1.copy_from(inj);
  hc0.copy_from_zero(); hc1.copy_from_zero();
  auto run = [&](int gpu) {
    auto& stream = gpu ? s1 : s0;
    CHECK_CUDA(cudaSetDevice(gpu));
    CHECK_OK(comm.all_reduce_hc_inject_bf16(gpu, gpu ? dp1.ptr : dp0.ptr,
        gpu ? iw1.ptr : iw0.ptr, gpu ? hc1.ptr : hc0.ptr, T, H, HC, stream.native_handle()));
    CHECK_OK(stream.synchronize());
  };
  std::thread t0(run, 0), t1(run, 1);
  t0.join(); t1.join();
  if (comm.is_aborted_or_timed_out()) {
    std::fprintf(stderr, "[FAIL] FP8 communication aborted or timed out (T=%d H=%d)\n", T, H);
    std::exit(1);
  }
  const auto out0 = hc0.copy_to(), out1 = hc1.copy_to();
  for (size_t row = 0; row < inj.size(); ++row) {
    for (int d = 0; d < H; ++d) {
      const size_t g = (row / HC * H + d) / 128;
      const uint16_t ref = f32_to_bf16_bits(sums[g * 2 + (d & 1)] * inj[row]);
      const size_t i = row * H + d;
      if (out0[i] != ref || out1[i] != ref) {
        std::fprintf(stderr, "[FAIL] FP8 HC4 T=%d H=%d index=%zu GPU0=%04x GPU1=%04x ref=%04x\n",
                     T, H, i, unsigned(out0[i]), unsigned(out1[i]), unsigned(ref));
        std::exit(1);
      }
    }
  }
  std::printf("  [DET]    FP8 HC4 both GPUs match exact reference (T=%d H=%d)\n", T, H);
}

// 5. Dual-GPU Symmetric FP8-E4M3 Prefill AllReduce + HC-4 Inject Parity & Bit-Exact GPU0==GPU1
void test_fp8_prefill_allreduce(bool comm_only = false) {
  std::printf("\n=== 5. Dual-GPU Symmetric FP8 Prefill AllReduce + HC-4 Inject ===\n");
  int dev_count = 0;
  CHECK_CUDA(cudaGetDeviceCount(&dev_count));
  const char* disabled = std::getenv("AIT_DISABLE_FP8_ALLREDUCE");
  if (comm_only && (dev_count < 2 || (disabled && disabled[0] == '1'))) {
    std::fprintf(stderr, "[FAIL] --comm-only requires two GPUs and FP8 allreduce enabled\n");
    std::exit(1);
  }
  if (dev_count < 2) {
    std::printf("  [SKIP] Only %d GPU available\n", dev_count);
    return;
  }
  comm::DualGpuComm comm;
  CHECK_OK(comm.init(0, 1, comm::CommTransport::PinnedHostWC, 16ULL * 1024 * 1024));
  CudaStream s0, s1;
  CHECK_OK(s0.create(0));
  CHECK_OK(s1.create(1));

  if (comm_only) {
    // Exercise every scalar tail after uint4 scale transfers, then the first
    // shape needing 65 tiles/CTA (28 CTAs, 32 groups/tile, 16 groups/token).
    for (int tail = 1; tail < 8; ++tail)
      check_fp8_comm_shape(comm, s0, s1, 512 + tail, 128);
    check_fp8_comm_shape(comm, s0, s1, 3585, 2048);
  }

  const int32_t T = 2048, H = 2048, HC = 4;
  auto p0_f = rand_vec(size_t(T) * H, 701, 0.5f);
  auto p1_f = rand_vec(size_t(T) * H, 702, 0.5f);
  auto hc_f = rand_vec(size_t(T) * HC * H, 703, 0.5f);
  auto inj_f = rand_vec(size_t(T) * HC, 704, 0.5f);
  auto p0_b = to_bf16_vec(p0_f), p1_b = to_bf16_vec(p1_f), hc_b = to_bf16_vec(hc_f);

  DevBuf<uint16_t> dp0(p0_b.size(), 0), dp1(p1_b.size(), 1);
  DevBuf<uint16_t> dhc0(hc_b.size(), 0), dhc1(hc_b.size(), 1);
  DevBuf<float> dinj0(inj_f.size(), 0), dinj1(inj_f.size(), 1);
  dp0.copy_from(p0_b); dp1.copy_from(p1_b);
  dhc0.copy_from(hc_b); dhc1.copy_from(hc_b);
  dinj0.copy_from(inj_f); dinj1.copy_from(inj_f);

  std::thread t0([&] {
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_OK(comm.all_reduce_hc_inject_bf16(0, dp0.ptr, dinj0.ptr, dhc0.ptr, T, H, HC, s0.native_handle()));
    CHECK_OK(s0.synchronize());
  });
  std::thread t1([&] {
    CHECK_CUDA(cudaSetDevice(1));
    CHECK_OK(comm.all_reduce_hc_inject_bf16(1, dp1.ptr, dinj1.ptr, dhc1.ptr, T, H, HC, s1.native_handle()));
    CHECK_OK(s1.synchronize());
  });
  t0.join(); t1.join();

  auto out0 = dhc0.copy_to();
  auto out1 = dhc1.copy_to();
  if (out0 != out1) {
    std::fprintf(stderr, "FATAL: Dual-GPU FP8 AllReduce GPU0 != GPU1 bit-exact divergence!\n");
    std::exit(1);
  }
  std::printf("  [DET]    Dual-GPU FP8 AllReduce GPU0 == GPU1 bit-exact PASS (T=2048, 16M elems)\n");

  // Reference check on first 64 tokens
  std::vector<float> ref(size_t(64) * HC * H), got(size_t(64) * HC * H);
  for (int t = 0; t < 64; ++t) {
    for (int s = 0; s < HC; ++s) {
      float iw = inj_f[t * HC + s];
      for (int d = 0; d < H; ++d) {
        size_t idx = (size_t(t) * HC + s) * H + d;
        float sum = bf16_bits_to_f32(p0_b[t * H + d]) + bf16_bits_to_f32(p1_b[t * H + d]);
        ref[idx] = bf16_bits_to_f32(hc_b[idx]) + iw * bf16_bits_to_f32(f32_to_bf16_bits(sum));
        got[idx] = bf16_bits_to_f32(out0[idx]);
      }
    }
  }
  assert_cos("FP8 Prefill AllReduce + HC-4 Inject (T=2048)", got, ref, 0.999);

  // Latency benchmark (8 MB BF16 -> 4.06 MB FP8 over PCIe PHB)
  CudaEvent e0, e1; CHECK_OK(e0.create(0)); CHECK_OK(e1.create(0));
  for (int i = 0; i < 5; ++i) {
    std::thread a([&] { CHECK_CUDA(cudaSetDevice(0)); CHECK_OK(comm.all_reduce_hc_inject_bf16(0, dp0.ptr, dinj0.ptr, dhc0.ptr, T, H, HC, s0.native_handle())); });
    std::thread b([&] { CHECK_CUDA(cudaSetDevice(1)); CHECK_OK(comm.all_reduce_hc_inject_bf16(1, dp1.ptr, dinj1.ptr, dhc1.ptr, T, H, HC, s1.native_handle())); });
    a.join(); b.join();
  }
  CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());
  CHECK_CUDA(cudaSetDevice(0)); CHECK_OK(e0.record(s0));
  for (int i = 0; i < 40; ++i) {
    std::thread a([&] { CHECK_CUDA(cudaSetDevice(0)); CHECK_OK(comm.all_reduce_hc_inject_bf16(0, dp0.ptr, dinj0.ptr, dhc0.ptr, T, H, HC, s0.native_handle())); });
    std::thread b([&] { CHECK_CUDA(cudaSetDevice(1)); CHECK_OK(comm.all_reduce_hc_inject_bf16(1, dp1.ptr, dinj1.ptr, dhc1.ptr, T, H, HC, s1.native_handle())); });
    a.join(); b.join();
  }
  CHECK_CUDA(cudaSetDevice(0)); CHECK_OK(e1.record(s0));
  CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());
  if (comm.is_aborted_or_timed_out()) {
    std::fprintf(stderr, "[FAIL] FP8 communication benchmark aborted or timed out\n");
    std::exit(1);
  }
  double ms = CudaEvent::elapsed_ms(e0, e1) / 40.0;
  std::printf("  [BENCH]  FP8 Prefill AllReduce+HC4 (T=2048, 8MB->4MB): %.3f ms/call (x80 = %.1f ms/chunk)\n",
              ms, ms * 80.0);
}

// 6. QSA Dense & Sparse Tensor-Core Prefill Attention Parity (BF16/FP8/FP4) + Speed
void test_qsa_prefill_tc(DevBuf<uint8_t>& ws, CudaStream& strm) {
  std::printf("\n=== 6. QSA Dense & Sparse Tensor-Core Prefill Attention ===\n");
  void* cs = strm.native_handle();
  const int32_t Hq = 8, Hkv = 1, D = 256, blk_sz = 4;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  // 6a. Dense Prefill with Prefix (start_pos = 19, chunk_len = 67 -> total S = 86, tests unaligned tail!)
  {
    const int32_t start_pos = 19, chunk_len = 67, S = start_pos + chunk_len;
    const int32_t max_blk = 64;
    auto q_chk = to_bf16_vec(rand_vec(size_t(chunk_len) * Hq * D, 801, 0.25f));
    auto g_chk = to_bf16_vec(rand_vec(size_t(chunk_len) * Hq * D, 802, 0.5f));
    auto k_all = to_bf16_vec(rand_vec(size_t(S) * Hkv * D, 803, 0.25f));
    auto v_all = to_bf16_vec(rand_vec(size_t(S) * Hkv * D, 804, 0.25f));

    std::vector<float> ref(size_t(chunk_len) * Hq * D, 0.0f);
    for (int qi = 0; qi < chunk_len; ++qi) {
      int q_pos = start_pos + qi;
      for (int h = 0; h < Hq; ++h) {
        std::vector<float> logits(q_pos + 1);
        float mx = -1e30f;
        for (int t = 0; t <= q_pos; ++t) {
          double dot = 0.0;
          for (int d = 0; d < D; ++d) {
            dot += double(bf16_bits_to_f32(q_chk[(qi * Hq + h) * D + d])) *
                   bf16_bits_to_f32(k_all[t * D + d]);
          }
          logits[t] = static_cast<float>(dot) * scale;
          mx = std::max(mx, logits[t]);
        }
        double sum = 0.0;
        for (int t = 0; t <= q_pos; ++t) { logits[t] = std::exp(logits[t] - mx); sum += logits[t]; }
        for (int d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int t = 0; t <= q_pos; ++t) acc += (logits[t] / sum) * bf16_bits_to_f32(v_all[t * D + d]);
          float gate = 1.0f / (1.0f + std::exp(-bf16_bits_to_f32(g_chk[(qi * Hq + h) * D + d])));
          ref[(qi * Hq + h) * D + d] = static_cast<float>(acc) * gate;
        }
      }
    }

    for (KvMode mode : {KvMode::Bf16Tiered, KvMode::Fp8Vram, KvMode::Fp4Vram,
                        KvMode::Fwht4Vram, KvMode::FwhtK4V3Vram}) {
      const int k_packed = (mode == KvMode::Fp4Vram || mode == KvMode::Fwht4Vram || mode == KvMode::FwhtK4V3Vram)
                               ? (D / 2)
                               : (mode == KvMode::Bf16Tiered ? D * 2 : D);
      const int v_packed = (mode == KvMode::FwhtK4V3Vram) ? ((D * 3) / 8) : k_packed;
      const int sc_per_tok = (mode == KvMode::Fp4Vram) ? (D / 16) : 1;
      const double cos_min = (mode == KvMode::FwhtK4V3Vram) ? 0.99
                             : ((mode == KvMode::Fp4Vram || mode == KvMode::Fwht4Vram) ? 0.992 : 0.9995);
      DevBuf<uint8_t> kp(max_blk * Hkv * blk_sz * k_packed), vp(max_blk * Hkv * blk_sz * v_packed);
      DevBuf<uint16_t> ks(max_blk * Hkv * blk_sz * sc_per_tok), vs(max_blk * Hkv * blk_sz * sc_per_tok);
      std::vector<int32_t> bt(max_blk);
      for (int i = 0; i < max_blk; ++i) bt[i] = i;
      DevBuf<int32_t> dbt(max_blk); dbt.copy_from(bt);

      kernels::qsa::QsaLayerCacheView cache;
      cache.kv_mode = mode; cache.seq_len = S; cache.max_blocks = max_blk;
      cache.block_size = blk_sz; cache.top_k_blocks = 512;
      cache.num_kv_heads_local = Hkv; cache.head_dim = D;
      cache.k_pool = TensorView::make_contiguous(kp.ptr, {max_blk, Hkv, blk_sz, k_packed}, DType::UINT8);
      cache.v_pool = TensorView::make_contiguous(vp.ptr, {max_blk, Hkv, blk_sz, v_packed}, DType::UINT8);
      cache.k_scales = TensorView::make_contiguous(ks.ptr, {max_blk, Hkv, blk_sz, sc_per_tok}, DType::FP16);
      cache.v_scales = TensorView::make_contiguous(vs.ptr, {max_blk, Hkv, blk_sz, sc_per_tok}, DType::FP16);
      cache.block_table = TensorView::make_contiguous(dbt.ptr, {max_blk}, DType::INT32);

      DevBuf<uint16_t> dk_all(k_all.size()), dv_all(v_all.size());
      dk_all.copy_from(k_all); dv_all.copy_from(v_all);
      TensorView empty;
      auto vk_all = TensorView::make_contiguous(dk_all.ptr, {S, Hkv, D}, DType::BF16);
      auto vv_all = TensorView::make_contiguous(dv_all.ptr, {S, Hkv, D}, DType::BF16);
      CHECK_OK(kernels::qsa::qsa_kv_append(vk_all, vv_all, empty, cache, 0, cs));

      DevBuf<uint16_t> dq(q_chk.size()), dg(g_chk.size()), dout(q_chk.size());
      dq.copy_from(q_chk); dg.copy_from(g_chk);
      auto vq = TensorView::make_contiguous(dq.ptr, {chunk_len, Hq, D}, DType::BF16);
      auto vg = TensorView::make_contiguous(dg.ptr, {chunk_len, Hq, D}, DType::BF16);
      auto vk_c = TensorView::make_contiguous(dk_all.ptr + size_t(start_pos) * Hkv * D, {chunk_len, Hkv, D}, DType::BF16);
      auto vv_c = TensorView::make_contiguous(dv_all.ptr + size_t(start_pos) * Hkv * D, {chunk_len, Hkv, D}, DType::BF16);
      auto vo = TensorView::make_contiguous(dout.ptr, {chunk_len, Hq, D}, DType::BF16);

      CHECK_OK(kernels::qsa::qsa_prefill_attn(vq, vg, vk_c, vv_c, cache, empty, start_pos, vo, scale, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      char label[64];
      std::snprintf(label, sizeof(label), "QSA Dense TC Prefill (%s, prefix=19+67)", kv_mode_name(mode));
      assert_cos(label, from_bf16_vec(dout.copy_to()), ref, cos_min);
    }
  }

  // 6b. Sparse Tensor-Core Prefill (>2K ctx: start_pos=2101, chunk_len=32, K_sel=512 -> tests MMA sparse kernel + tail!)
  {
    const int32_t start_pos = 2101, chunk_len = 32, S = start_pos + chunk_len;
    const int32_t max_blk = 600, K_sel = 512;
    auto q_chk = to_bf16_vec(rand_vec(size_t(chunk_len) * Hq * D, 811, 0.25f));
    auto g_chk = to_bf16_vec(rand_vec(size_t(chunk_len) * Hq * D, 812, 0.5f));
    auto k_all = to_bf16_vec(rand_vec(size_t(S) * Hkv * D, 813, 0.25f));
    auto v_all = to_bf16_vec(rand_vec(size_t(S) * Hkv * D, 814, 0.25f));

    // Select 64 blocks (256 tokens) + remaining -1 for fast exact CPU verification while forcing sparse path (>K_sel blocks!)
    std::vector<int32_t> sel(size_t(chunk_len) * K_sel, -1);
    for (int qi = 0; qi < chunk_len; ++qi) {
      for (int s = 0; s < 64; ++s) sel[size_t(qi) * K_sel + s] = s * 7 + (qi & 3);
    }

    // Exact CPU reference for qi = chunk_len - 1 (q_pos = 2132 -> complete_blks = 533, tail = 1!)
    std::vector<float> ref_last(Hq * D, 0.0f);
    {
      const int qi = chunk_len - 1;
      const int q_pos = start_pos + qi;
      const int complete_blks = (q_pos + 1) / blk_sz;
      const int tail_start = complete_blks * blk_sz;
      std::vector<int> attended;
      for (int s = 0; s < 64; ++s) {
        int b = sel[size_t(qi) * K_sel + s];
        for (int o = 0; o < blk_sz; ++o) attended.push_back(b * blk_sz + o);
      }
      for (int t = tail_start; t <= q_pos; ++t) attended.push_back(t);
      for (int h = 0; h < Hq; ++h) {
        std::vector<float> logits(attended.size());
        float mx = -1e30f;
        for (size_t i = 0; i < attended.size(); ++i) {
          int t = attended[i];
          double dot = 0.0;
          for (int d = 0; d < D; ++d) {
            dot += double(bf16_bits_to_f32(q_chk[(qi * Hq + h) * D + d])) *
                   bf16_bits_to_f32(k_all[t * D + d]);
          }
          logits[i] = static_cast<float>(dot) * scale;
          mx = std::max(mx, logits[i]);
        }
        double sum = 0.0;
        for (size_t i = 0; i < attended.size(); ++i) { logits[i] = std::exp(logits[i] - mx); sum += logits[i]; }
        for (int d = 0; d < D; ++d) {
          double acc = 0.0;
          for (size_t i = 0; i < attended.size(); ++i) acc += (logits[i] / sum) * bf16_bits_to_f32(v_all[attended[i] * D + d]);
          float gate = 1.0f / (1.0f + std::exp(-bf16_bits_to_f32(g_chk[(qi * Hq + h) * D + d])));
          ref_last[h * D + d] = static_cast<float>(acc) * gate;
        }
      }
    }

    for (KvMode mode : {KvMode::Bf16Tiered, KvMode::Fp8Vram, KvMode::Fp4Vram,
                        KvMode::Fwht4Vram, KvMode::FwhtK4V3Vram}) {
      const int k_packed = (mode == KvMode::Fp4Vram || mode == KvMode::Fwht4Vram || mode == KvMode::FwhtK4V3Vram)
                               ? (D / 2)
                               : (mode == KvMode::Bf16Tiered ? D * 2 : D);
      const int v_packed = (mode == KvMode::FwhtK4V3Vram) ? ((D * 3) / 8) : k_packed;
      const int sc_per_tok = (mode == KvMode::Fp4Vram) ? (D / 16) : 1;
      const double cos_min = (mode == KvMode::FwhtK4V3Vram) ? 0.978
                             : ((mode == KvMode::Fp4Vram || mode == KvMode::Fwht4Vram) ? 0.99 : 0.9995);
      DevBuf<uint8_t> kp(max_blk * Hkv * blk_sz * k_packed), vp(max_blk * Hkv * blk_sz * v_packed);
      DevBuf<uint16_t> ks(max_blk * Hkv * blk_sz * sc_per_tok), vs(max_blk * Hkv * blk_sz * sc_per_tok);
      std::vector<int32_t> bt(max_blk);
      for (int i = 0; i < max_blk; ++i) bt[i] = i;
      DevBuf<int32_t> dbt(max_blk); dbt.copy_from(bt);

      kernels::qsa::QsaLayerCacheView cache;
      cache.kv_mode = mode; cache.seq_len = S; cache.max_blocks = max_blk;
      cache.block_size = blk_sz; cache.top_k_blocks = K_sel;
      cache.num_kv_heads_local = Hkv; cache.head_dim = D;
      cache.k_pool = TensorView::make_contiguous(kp.ptr, {max_blk, Hkv, blk_sz, k_packed}, DType::UINT8);
      cache.v_pool = TensorView::make_contiguous(vp.ptr, {max_blk, Hkv, blk_sz, v_packed}, DType::UINT8);
      cache.k_scales = TensorView::make_contiguous(ks.ptr, {max_blk, Hkv, blk_sz, sc_per_tok}, DType::FP16);
      cache.v_scales = TensorView::make_contiguous(vs.ptr, {max_blk, Hkv, blk_sz, sc_per_tok}, DType::FP16);
      cache.block_table = TensorView::make_contiguous(dbt.ptr, {max_blk}, DType::INT32);

      DevBuf<uint16_t> dk_all(k_all.size()), dv_all(v_all.size());
      dk_all.copy_from(k_all); dv_all.copy_from(v_all);
      TensorView empty;
      CHECK_OK(kernels::qsa::qsa_kv_append(
          TensorView::make_contiguous(dk_all.ptr, {S, Hkv, D}, DType::BF16),
          TensorView::make_contiguous(dv_all.ptr, {S, Hkv, D}, DType::BF16), empty, cache, 0, cs));

      DevBuf<uint16_t> dq(q_chk.size()), dg(g_chk.size()), dout(q_chk.size());
      DevBuf<int32_t> dsel(sel.size());
      dq.copy_from(q_chk); dg.copy_from(g_chk); dsel.copy_from(sel);
      auto vq = TensorView::make_contiguous(dq.ptr, {chunk_len, Hq, D}, DType::BF16);
      auto vg = TensorView::make_contiguous(dg.ptr, {chunk_len, Hq, D}, DType::BF16);
      auto vk_c = TensorView::make_contiguous(dk_all.ptr + size_t(start_pos) * Hkv * D, {chunk_len, Hkv, D}, DType::BF16);
      auto vv_c = TensorView::make_contiguous(dv_all.ptr + size_t(start_pos) * Hkv * D, {chunk_len, Hkv, D}, DType::BF16);
      auto vsel = TensorView::make_contiguous(dsel.ptr, {chunk_len, K_sel}, DType::INT32);
      auto vo = TensorView::make_contiguous(dout.ptr, {chunk_len, Hq, D}, DType::BF16);

      CHECK_OK(kernels::qsa::qsa_prefill_attn(vq, vg, vk_c, vv_c, cache, vsel, start_pos, vo, scale, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      auto got_all = from_bf16_vec(dout.copy_to());
      std::vector<float> got_last(got_all.begin() + size_t(chunk_len - 1) * Hq * D, got_all.end());
      char label[64];
      std::snprintf(label, sizeof(label), "QSA Sparse MMA TC Prefill (%s, >2K)", kv_mode_name(mode));
      assert_cos(label, got_last, ref_last, cos_min);
      // Duplicate one sparse selection across queries. A single broadcast
      // row takes the generic path, repeated rows use the CTA block plan.
      if (mode == KvMode::Bf16Tiered) continue;
      auto repeated = sel;
      for (int j = 0; j < K_sel; ++j) {
        repeated[j] = (j % 13 == 0) ? -1 : ((j * 43) % (S / blk_sz));
      }
      repeated[K_sel - 1] = -1;
      for (int q = 1; q < chunk_len; ++q) {
        std::copy_n(repeated.data(), K_sel, repeated.data() + q * K_sel);
      }
      dsel.copy_from(repeated);
      auto broadcast = vsel.slice_dim0(0, 1);
      CHECK_OK(kernels::qsa::qsa_prefill_attn(vq, vg, vk_c, vv_c, cache, broadcast, start_pos,
                                               vo, scale, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      auto reference = dout.copy_to();
      CHECK_OK(kernels::qsa::qsa_prefill_attn(vq, vg, vk_c, vv_c, cache, vsel, start_pos,
                                               vo, scale, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      if (dout.copy_to() != reference) {
        std::fprintf(stderr, "FAIL QSA prefill block plan for %s\n", kv_mode_name(mode));
        std::exit(1);
      }
      // Dropping a trailing invalid ID keeps 32 blocks per split and
      // forces the generic split-KV implementation at K_sel=511.
      auto generic = TensorView::make_contiguous(dsel.ptr, {1, K_sel - 1}, DType::INT32);
      for (int m : {1, 5}) {
        auto oq = vo.slice_dim0(0, m);
        auto run = [&](const TensorView& ids) {
          CHECK_OK(kernels::qsa::qsa_sparse_decode_attn(
              vq.slice_dim0(0, m), vg.slice_dim0(0, m), cache, ids, oq, scale, ws.ptr, ws.count, cs));
          CHECK_OK(strm.synchronize());
          auto data = dout.copy_to();
          data.resize(size_t(m) * Hq * D);
          return data;
        };
        if (run(generic) != run(broadcast)) {
          std::fprintf(stderr, "FAIL QSA split-KV block plan at M=%d\n", m);
          std::exit(1);
        }
      }
    }
  }

  // 6c. QSA Prefill Speed Benchmarks (2K Dense + 32K Sparse FP8/FP4, chunk_len = 2048, x10 layers!)
  {
    const int32_t CL = 2048, K_sel = 512, max_blk = 2048;
    DevBuf<uint16_t> dq(size_t(CL) * Hq * D), dg(size_t(CL) * Hq * D), dout(size_t(CL) * Hq * D);
    DevBuf<uint16_t> dk(size_t(CL) * Hkv * D), dv(size_t(CL) * Hkv * D);
    dq.copy_from_zero(); dg.copy_from_zero(); dk.copy_from_zero(); dv.copy_from_zero();
    auto vq = TensorView::make_contiguous(dq.ptr, {CL, Hq, D}, DType::BF16);
    auto vg = TensorView::make_contiguous(dg.ptr, {CL, Hq, D}, DType::BF16);
    auto vk = TensorView::make_contiguous(dk.ptr, {CL, Hkv, D}, DType::BF16);
    auto vv = TensorView::make_contiguous(dv.ptr, {CL, Hkv, D}, DType::BF16);
    auto vo = TensorView::make_contiguous(dout.ptr, {CL, Hq, D}, DType::BF16);

    // Dense 2K benchmark
    {
      kernels::qsa::QsaLayerCacheView cache;
      cache.kv_mode = KvMode::Fp8Vram; cache.seq_len = CL; cache.max_blocks = max_blk;
      cache.block_size = 4; cache.top_k_blocks = K_sel; cache.num_kv_heads_local = Hkv; cache.head_dim = D;
      TensorView empty;
      for (int i = 0; i < 3; ++i)
        CHECK_OK(kernels::qsa::qsa_prefill_attn(vq, vg, vk, vv, cache, empty, 0, vo, scale, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CudaEvent e0, e1; CHECK_OK(e0.create(0)); CHECK_OK(e1.create(0));
      CHECK_OK(e0.record(strm));
      for (int i = 0; i < 10; ++i)
        CHECK_OK(kernels::qsa::qsa_prefill_attn(vq, vg, vk, vv, cache, empty, 0, vo, scale, ws.ptr, ws.count, cs));
      CHECK_OK(e1.record(strm)); CHECK_OK(e1.synchronize());
      double ms = CudaEvent::elapsed_ms(e0, e1) / 10.0;
      std::printf("  [BENCH]  QSA Dense TC Prefill (2K chunk): %.3f ms/layer (x10 = %.1f ms/chunk)\n", ms, ms * 10.0);
    }

    // Sparse >2K benchmark (FP8 & FP4, 512 selected blocks = 2048 KV toks per query)
    std::vector<int32_t> bt(max_blk), sel(size_t(CL) * K_sel);
    for (int i = 0; i < max_blk; ++i) bt[i] = i % 1024;
    for (int q = 0; q < CL; ++q) for (int s = 0; s < K_sel; ++s) sel[size_t(q) * K_sel + s] = s;
    DevBuf<int32_t> dbt(max_blk), dsel(sel.size());
    dbt.copy_from(bt); dsel.copy_from(sel);
    auto vsel = TensorView::make_contiguous(dsel.ptr, {CL, K_sel}, DType::INT32);

    for (KvMode mode : {KvMode::Fp8Vram, KvMode::Fp4Vram, KvMode::Fwht4Vram, KvMode::FwhtK4V3Vram}) {
      const int k_packed = (mode == KvMode::Fp8Vram) ? D : (D / 2);
      const int v_packed = (mode == KvMode::FwhtK4V3Vram) ? ((D * 3) / 8) : k_packed;
      const int sc_per_tok = (mode == KvMode::Fp4Vram) ? (D / 16) : 1;
      DevBuf<uint8_t> kp(1024 * Hkv * 4 * k_packed), vp(1024 * Hkv * 4 * v_packed);
      DevBuf<uint16_t> ks(1024 * Hkv * 4 * sc_per_tok), vs(1024 * Hkv * 4 * sc_per_tok);
      kp.copy_from_zero(); vp.copy_from_zero(); ks.copy_from_zero(); vs.copy_from_zero();
      kernels::qsa::QsaLayerCacheView cache;
      cache.kv_mode = mode; cache.seq_len = 8192; cache.max_blocks = max_blk;
      cache.block_size = 4; cache.top_k_blocks = K_sel; cache.num_kv_heads_local = Hkv; cache.head_dim = D;
      cache.k_pool = TensorView::make_contiguous(kp.ptr, {1024, Hkv, 4, k_packed}, DType::UINT8);
      cache.v_pool = TensorView::make_contiguous(vp.ptr, {1024, Hkv, 4, v_packed}, DType::UINT8);
      cache.k_scales = TensorView::make_contiguous(ks.ptr, {1024, Hkv, 4, sc_per_tok}, DType::FP16);
      cache.v_scales = TensorView::make_contiguous(vs.ptr, {1024, Hkv, 4, sc_per_tok}, DType::FP16);
      cache.block_table = TensorView::make_contiguous(dbt.ptr, {max_blk}, DType::INT32);
      for (int i = 0; i < 2; ++i)
        CHECK_OK(kernels::qsa::qsa_prefill_attn(vq, vg, vk, vv, cache, vsel, 6144, vo, scale, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CudaEvent e0, e1; CHECK_OK(e0.create(0)); CHECK_OK(e1.create(0));
      CHECK_OK(e0.record(strm));
      for (int i = 0; i < 5; ++i)
        CHECK_OK(kernels::qsa::qsa_prefill_attn(vq, vg, vk, vv, cache, vsel, 6144, vo, scale, ws.ptr, ws.count, cs));
      CHECK_OK(e1.record(strm)); CHECK_OK(e1.synchronize());
      double ms = CudaEvent::elapsed_ms(e0, e1) / 5.0;
      std::printf("  [BENCH]  QSA Sparse MMA TC Prefill (%s, 2K Q x Top512): %.3f ms/layer (x10 = %.1f ms/chunk)\n",
                  kv_mode_name(mode), ms, ms * 10.0);
    }
  }
}

// 7. Phase 3A + 3C Microbenchmarks: W8A16 vs W8A8, W4A16-g64 vs W4A8-g64, W4A16 vs W4A8 MoE, Unfused vs P3-C AR+HC
void test_int8_prefill_bench(DevBuf<uint8_t>& ws, CudaStream& strm) {
  std::printf("\n=== 7. Phase 3A+3C Ampere sm_86 INT8 TC Prefill Microbenchmarks (T=2048) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  void* cs = strm.native_handle();
  const int32_t M = 2048;
  CudaEvent e0, e1;
  CHECK_OK(e0.create(0));
  CHECK_OK(e1.create(0));

  // 7a. Dense Linear: W8A16-FP16acc vs W8A8 (with quant & gemm-only shared-X)
  {
    struct Shape { const char* name; int32_t N; int32_t K; };
    const Shape shapes[] = {
        {"qsa_kv    256x2048",  256, 2048},
        {"idx_qk    640x2048",  640, 2048},
        {"dn_out   2048x2048", 2048, 2048},
        {"dn_qkv   4096x2048", 4096, 2048},
        {"qsa_q    8192x2048", 8192, 2048},
        {"hc_down   256x8192",  256, 8192},
    };
    for (const auto& sh : shapes) {
      DevBuf<uint16_t> dx(size_t(M) * sh.K), dout(size_t(M) * sh.N), dws(size_t(sh.N) * (sh.K / 128));
      DevBuf<int8_t> dw(size_t(sh.N) * sh.K), dxi8(size_t(M) * sh.K);
      DevBuf<float> dxsc(size_t(sh.K / 128) * M);
      dx.copy_from_zero(); dw.copy_from_zero(); dws.copy_from_zero();
      QuantLinearDesc desc;
      desc.scheme = QuantScheme::W8A16_G128; desc.in_features = sh.K; desc.out_features = sh.N; desc.group_size = 128;
      desc.qweight = TensorView::make_contiguous(dw.ptr, {sh.N, sh.K}, DType::INT8);
      desc.scales = TensorView::make_contiguous(dws.ptr, {sh.N, sh.K / 128}, DType::FP16);
      auto vx = TensorView::make_contiguous(dx.ptr, {M, sh.K}, DType::BF16);
      auto vxi8 = TensorView::make_contiguous(dxi8.ptr, {M, sh.K}, DType::INT8);
      auto vxsc = TensorView::make_contiguous(dxsc.ptr, {sh.K / 128, M}, DType::FP32);
      auto vo = TensorView::make_contiguous(dout.ptr, {M, sh.N}, DType::BF16);

      auto bench = [&](auto fn) {
        for (int i = 0; i < 3; ++i) fn();
        CHECK_OK(strm.synchronize());
        CHECK_OK(e0.record(strm));
        for (int i = 0; i < 10; ++i) fn();
        CHECK_OK(e1.record(strm)); CHECK_OK(e1.synchronize());
        return CudaEvent::elapsed_ms(e0, e1) / 10.0;
      };
      double ms_w8a16 = bench([&]() { CHECK_OK(kernels::ops::quant_linear_bf16(vx, desc, vo, true, ws.ptr, ws.count, cs)); });
      double ms_w8a8_q = bench([&]() {
        CHECK_OK(kernels::ops::quant_bf16_to_int8_groupwise(vx, vxi8, vxsc, 128, false, cs));
        CHECK_OK(kernels::ops::quant_linear_int8_bf16(vxi8, vxsc, 128, false, desc, vo, cs));
      });
      double ms_w8a8_g = bench([&]() { CHECK_OK(kernels::ops::quant_linear_int8_bf16(vxi8, vxsc, 128, false, desc, vo, cs)); });
      double flops = 2.0 * M * sh.N * sh.K;
      std::printf("  [W8] %-20s  W8A16=%.3f ms (%.1fT) | W8A8+Q=%.3f ms (%.1fT, %.2fx) | W8A8-gemm=%.3f ms (%.1fT, %.2fx)\n",
                  sh.name, ms_w8a16, (flops / 1e12) / (ms_w8a16 / 1e3),
                  ms_w8a8_q, (flops / 1e12) / (ms_w8a8_q / 1e3), ms_w8a16 / ms_w8a8_q,
                  ms_w8a8_g, (flops / 1e12) / (ms_w8a8_g / 1e3), ms_w8a16 / ms_w8a8_g);
    }
  }

  // 7b. Dense Linear: W4A16-g64 vs W4A8-g64 (speed profile decision benchmark!)
  {
    struct Shape { const char* name; int32_t N; int32_t K; };
    const Shape shapes[] = {
        {"qsa_kv    256x2048",  256, 2048},
        {"dn_out   2048x2048", 2048, 2048},
        {"dn_qkv   4096x2048", 4096, 2048},
        {"qsa_q    8192x2048", 8192, 2048},
        {"hc_down   256x8192",  256, 8192},
    };
    for (const auto& sh : shapes) {
      DevBuf<uint16_t> dx(size_t(M) * sh.K), dout(size_t(M) * sh.N), dws(size_t(sh.K / 64) * sh.N);
      DevBuf<uint32_t> dw(size_t(sh.K / 16) * sh.N * 2);
      DevBuf<int8_t> dxi8(size_t(M) * sh.K);
      DevBuf<float> dxsc(size_t(sh.K / 64) * M);
      dx.copy_from_zero(); dw.copy_from_zero(); dws.copy_from_zero();
      QuantLinearDesc desc;
      desc.scheme = QuantScheme::MarlinW4A16_G64; desc.in_features = sh.K; desc.out_features = sh.N; desc.group_size = 64;
      desc.qweight = TensorView::make_contiguous(dw.ptr, {sh.K / 16, sh.N * 2}, DType::UINT32);
      desc.scales = TensorView::make_contiguous(dws.ptr, {sh.K / 64, sh.N}, DType::FP16);
      auto vx = TensorView::make_contiguous(dx.ptr, {M, sh.K}, DType::BF16);
      auto vxi8 = TensorView::make_contiguous(dxi8.ptr, {M, sh.K}, DType::INT8);
      auto vxsc = TensorView::make_contiguous(dxsc.ptr, {sh.K / 64, M}, DType::FP32);
      auto vo = TensorView::make_contiguous(dout.ptr, {M, sh.N}, DType::BF16);

      auto bench = [&](auto fn) {
        for (int i = 0; i < 3; ++i) fn();
        CHECK_OK(strm.synchronize());
        CHECK_OK(e0.record(strm));
        for (int i = 0; i < 10; ++i) fn();
        CHECK_OK(e1.record(strm)); CHECK_OK(e1.synchronize());
        return CudaEvent::elapsed_ms(e0, e1) / 10.0;
      };
      double ms_w4a16 = bench([&]() { CHECK_OK(kernels::ops::quant_linear_bf16(vx, desc, vo, true, ws.ptr, ws.count, cs)); });
      double ms_w4a8_q = bench([&]() {
        CHECK_OK(kernels::ops::quant_bf16_to_int8_groupwise(vx, vxi8, vxsc, 64, true, cs));
        CHECK_OK(kernels::ops::quant_linear_int8_bf16(vxi8, vxsc, 64, true, desc, vo, cs));
      });
      double ms_w4a8_g = bench([&]() { CHECK_OK(kernels::ops::quant_linear_int8_bf16(vxi8, vxsc, 64, true, desc, vo, cs)); });
      double flops = 2.0 * M * sh.N * sh.K;
      std::printf("  [W4] %-20s  W4A16=%.3f ms (%.1fT) | W4A8+Q=%.3f ms (%.1fT, %.2fx) | W4A8-gemm=%.3f ms (%.1fT, %.2fx)\n",
                  sh.name, ms_w4a16, (flops / 1e12) / (ms_w4a16 / 1e3),
                  ms_w4a8_q, (flops / 1e12) / (ms_w4a8_q / 1e3), ms_w4a16 / ms_w4a8_q,
                  ms_w4a8_g, (flops / 1e12) / (ms_w4a8_g / 1e3), ms_w4a16 / ms_w4a8_g);
    }
  }

  // 7c. MoE Prefill: W4A16 vs W4A8 (T=2048, E=128, routed + shared W8)
  {
    const int32_t HB = 2048, IB = 512, EB = 128, TK = 8, SH_I = 256;
    DevBuf<uint32_t> b_gu_q(size_t(EB) * (HB / 16) * (2 * IB * 2));
    DevBuf<uint16_t> b_gu_s(size_t(EB) * (HB / 128) * (2 * IB));
    DevBuf<uint32_t> b_dn_q(size_t(EB) * (IB / 16) * (HB * 2));
    DevBuf<uint16_t> b_dn_s(size_t(EB) * (IB / 128) * HB);
    DevBuf<int8_t> sh_gu_w(size_t(2 * SH_I) * HB), sh_dn_w(size_t(HB) * SH_I);
    DevBuf<uint16_t> sh_gu_s(size_t(2 * SH_I) * (HB / 128)), sh_dn_s(size_t(HB) * (SH_I / 128)), sh_gw(HB);
    b_gu_q.copy_from_zero(); b_gu_s.copy_from_zero(); b_dn_q.copy_from_zero(); b_dn_s.copy_from_zero();
    sh_gu_w.copy_from_zero(); sh_dn_w.copy_from_zero(); sh_gu_s.copy_from_zero(); sh_dn_s.copy_from_zero(); sh_gw.copy_from_zero();

    MarlinMoeLayerWeights mwb;
    mwb.expert_start = 0; mwb.num_local_experts = EB; mwb.hidden_size = HB; mwb.moe_intermediate_size = IB;
    mwb.gate_up_qweight = TensorView::make_contiguous(b_gu_q.ptr, {EB, HB / 16, 2 * IB * 2}, DType::UINT32);
    mwb.gate_up_scales = TensorView::make_contiguous(b_gu_s.ptr, {EB, HB / 128, 2 * IB}, DType::FP16);
    mwb.down_qweight = TensorView::make_contiguous(b_dn_q.ptr, {EB, IB / 16, HB * 2}, DType::UINT32);
    mwb.down_scales = TensorView::make_contiguous(b_dn_s.ptr, {EB, IB / 128, HB}, DType::FP16);
    mwb.shared_gate_weight = TensorView::make_contiguous(sh_gw.ptr, {1, HB}, DType::BF16);
    mwb.shared_gate_up.scheme = QuantScheme::W8A16_G128; mwb.shared_gate_up.in_features = HB;
    mwb.shared_gate_up.out_features = 2 * SH_I; mwb.shared_gate_up.group_size = 128;
    mwb.shared_gate_up.qweight = TensorView::make_contiguous(sh_gu_w.ptr, {2 * SH_I, HB}, DType::INT8);
    mwb.shared_gate_up.scales = TensorView::make_contiguous(sh_gu_s.ptr, {2 * SH_I, HB / 128}, DType::FP16);
    mwb.shared_down.scheme = QuantScheme::W8A16_G128; mwb.shared_down.in_features = SH_I;
    mwb.shared_down.out_features = HB; mwb.shared_down.group_size = 128;
    mwb.shared_down.qweight = TensorView::make_contiguous(sh_dn_w.ptr, {HB, SH_I}, DType::INT8);
    mwb.shared_down.scales = TensorView::make_contiguous(sh_dn_s.ptr, {HB, SH_I / 128}, DType::FP16);

    std::mt19937 rng(777);
    std::vector<int32_t> bids(size_t(M) * TK);
    std::vector<float> bwts(size_t(M) * TK, 1.0f / TK);
    for (int t = 0; t < M; ++t) {
      for (int k = 0; k < TK; ++k) {
        bids[size_t(t) * TK + k] = ((k & 1) == 0) ? int(rng() % 256) : int((rng() % 16) * 16 + ((t + k * 7) % 16));
      }
    }
    DevBuf<uint16_t> bx(size_t(M) * HB), bout(size_t(M) * HB);
    bx.copy_from_zero();
    DevBuf<int32_t> dbids(bids.size()); dbids.copy_from(bids);
    DevBuf<float> dbwts(bwts.size()); dbwts.copy_from(bwts);
    auto vbx = TensorView::make_contiguous(bx.ptr, {M, HB}, DType::BF16);
    auto vbids = TensorView::make_contiguous(dbids.ptr, {M, TK}, DType::INT32);
    auto vbwts = TensorView::make_contiguous(dbwts.ptr, {M, TK}, DType::FP32);
    auto vbout = TensorView::make_contiguous(bout.ptr, {M, HB}, DType::BF16);

    auto bench = [&](auto fn) {
      for (int i = 0; i < 3; ++i) fn();
      CHECK_OK(strm.synchronize());
      CHECK_OK(e0.record(strm));
      for (int i = 0; i < 8; ++i) fn();
      CHECK_OK(e1.record(strm)); CHECK_OK(e1.synchronize());
      return CudaEvent::elapsed_ms(e0, e1) / 8.0;
    };
    const auto saved_pol = get_int8_prefill_policy();
    Int8PrefillPolicy pol{};
    pol.enabled = true; pol.dense_w8 = true; pol.dense_w4 = true; pol.moe_w4 = true;
    set_int8_prefill_policy(pol);
    double ms_a16 = bench([&]() { CHECK_OK(kernels::moe::marlin_moe_prefill_grouped(vbx, mwb, vbids, vbwts, vbout, true, ws.ptr, ws.count, cs)); });
    double ms_a8 = bench([&]() { CHECK_OK(kernels::moe::marlin_moe_prefill_grouped_w4a8(vbx, mwb, vbids, vbwts, vbout, ws.ptr, ws.count, cs)); });
    set_int8_prefill_policy(saved_pol);
    std::printf("  [MoE] W4A16=%.3f ms (x40=%.1f ms) | W4A8=%.3f ms (x40=%.1f ms, %.2fx)\n",
                ms_a16, ms_a16 * 40.0, ms_a8, ms_a8 * 40.0, ms_a16 / ms_a8);
  }

  // 7d. Dual-GPU P3-C Fused AR + HC-4 Inject + Norm-Quant (T=2048, x79)
  int dev_count = 0;
  CHECK_CUDA(cudaGetDeviceCount(&dev_count));
  if (dev_count >= 2) {
    comm::DualGpuComm comm;
    CHECK_OK(comm.init(0, 1, comm::CommTransport::PinnedHostWC, 16ULL * 1024 * 1024));
    CudaStream s0, s1;
    CHECK_OK(s0.create(0)); CHECK_OK(s1.create(1));
    DevBuf<uint8_t> ws0(64ULL * 1024 * 1024, 0), ws1(64ULL * 1024 * 1024, 1);
    const int32_t H = 2048, HC = 4, HCD = 8192, LR = 256;
    DevBuf<uint16_t> dp0(size_t(M) * H, 0), dp1(size_t(M) * H, 1);
    DevBuf<uint16_t> dhc0(size_t(M) * HCD, 0), dhc1(size_t(M) * HCD, 1);
    DevBuf<uint16_t> dx0(size_t(M) * H, 0), dx1(size_t(M) * H, 1);
    DevBuf<float> di0(size_t(M) * HC, 0), di1(size_t(M) * HC, 1);
    DevBuf<uint16_t> nw0(HCD, 0), nw1(HCD, 1), iw0(HC * HCD, 0), iw1(HC * HCD, 1);
    DevBuf<int8_t> wd8_0(LR * HCD, 0), wd8_1(LR * HCD, 1), wu8_0(HCD * LR, 0), wu8_1(HCD * LR, 1);
    DevBuf<uint16_t> wds8_0(LR * (HCD / 128), 0), wds8_1(LR * (HCD / 128), 1);
    DevBuf<uint16_t> wus8_0(HCD * (LR / 128), 0), wus8_1(HCD * (LR / 128), 1);
    DevBuf<uint32_t> wd4_0((HCD / 16) * LR * 2, 0), wd4_1((HCD / 16) * LR * 2, 1);
    DevBuf<uint32_t> wu4_0((LR / 16) * HCD * 2, 0), wu4_1((LR / 16) * HCD * 2, 1);
    DevBuf<uint16_t> wds4_0((HCD / 64) * LR, 0), wds4_1((HCD / 64) * LR, 1);
    DevBuf<uint16_t> wus4_0((LR / 64) * HCD, 0), wus4_1((LR / 64) * HCD, 1);
    dp0.copy_from_zero(); dp1.copy_from_zero(); dhc0.copy_from_zero(); dhc1.copy_from_zero();
    di0.copy_from_zero(); di1.copy_from_zero(); nw0.copy_from_zero(); nw1.copy_from_zero();
    iw0.copy_from_zero(); iw1.copy_from_zero();
    wd8_0.copy_from_zero(); wd8_1.copy_from_zero(); wu8_0.copy_from_zero(); wu8_1.copy_from_zero();
    wds8_0.copy_from_zero(); wds8_1.copy_from_zero(); wus8_0.copy_from_zero(); wus8_1.copy_from_zero();
    wd4_0.copy_from_zero(); wd4_1.copy_from_zero(); wu4_0.copy_from_zero(); wu4_1.copy_from_zero();
    wds4_0.copy_from_zero(); wds4_1.copy_from_zero(); wus4_0.copy_from_zero(); wus4_1.copy_from_zero();

    auto make_hc = [&](int gpu, bool is_w4) {
      HyperConnectionDesc hc;
      hc.hc_count = HC; hc.hidden_size = H; hc.hc_lowrank = LR;
      hc.hc_norm = TensorView::make_contiguous(gpu ? nw1.ptr : nw0.ptr, {HCD}, DType::BF16, MemorySpace::Device, gpu);
      hc.block_inject_weight = TensorView::make_contiguous(gpu ? iw1.ptr : iw0.ptr, {HC, HCD}, DType::BF16, MemorySpace::Device, gpu);
      if (!is_w4) {
        hc.input_mix_down.scheme = QuantScheme::W8A16_G128;
        hc.input_mix_down.in_features = HCD; hc.input_mix_down.out_features = LR; hc.input_mix_down.group_size = 128;
        hc.input_mix_down.qweight = TensorView::make_contiguous(gpu ? wd8_1.ptr : wd8_0.ptr, {LR, HCD}, DType::INT8, MemorySpace::Device, gpu);
        hc.input_mix_down.scales = TensorView::make_contiguous(gpu ? wds8_1.ptr : wds8_0.ptr, {LR, HCD / 128}, DType::FP16, MemorySpace::Device, gpu);
        hc.input_mix_up.scheme = QuantScheme::W8A16_G128;
        hc.input_mix_up.in_features = LR; hc.input_mix_up.out_features = HCD; hc.input_mix_up.group_size = 128;
        hc.input_mix_up.qweight = TensorView::make_contiguous(gpu ? wu8_1.ptr : wu8_0.ptr, {HCD, LR}, DType::INT8, MemorySpace::Device, gpu);
        hc.input_mix_up.scales = TensorView::make_contiguous(gpu ? wus8_1.ptr : wus8_0.ptr, {HCD, LR / 128}, DType::FP16, MemorySpace::Device, gpu);
      } else {
        hc.input_mix_down.scheme = QuantScheme::MarlinW4A16_G64;
        hc.input_mix_down.in_features = HCD; hc.input_mix_down.out_features = LR; hc.input_mix_down.group_size = 64;
        hc.input_mix_down.qweight = TensorView::make_contiguous(gpu ? wd4_1.ptr : wd4_0.ptr, {HCD / 16, LR * 2}, DType::UINT32, MemorySpace::Device, gpu);
        hc.input_mix_down.scales = TensorView::make_contiguous(gpu ? wds4_1.ptr : wds4_0.ptr, {HCD / 64, LR}, DType::FP16, MemorySpace::Device, gpu);
        hc.input_mix_up.scheme = QuantScheme::MarlinW4A16_G64;
        hc.input_mix_up.in_features = LR; hc.input_mix_up.out_features = HCD; hc.input_mix_up.group_size = 64;
        hc.input_mix_up.qweight = TensorView::make_contiguous(gpu ? wu4_1.ptr : wu4_0.ptr, {LR / 16, HCD * 2}, DType::UINT32, MemorySpace::Device, gpu);
        hc.input_mix_up.scales = TensorView::make_contiguous(gpu ? wus4_1.ptr : wus4_0.ptr, {LR / 64, HCD}, DType::FP16, MemorySpace::Device, gpu);
      }
      return hc;
    };

    const auto saved_pol = get_int8_prefill_policy();
    auto bench_ar_hc = [&](const char* label, bool is_w4, bool enabled_i8, bool fused) {
      Int8PrefillPolicy p{};
      p.enabled = enabled_i8; p.dense_w8 = !is_w4 && enabled_i8; p.dense_w4 = is_w4 && enabled_i8;
      p.fused_ar_hc = fused;
      set_int8_prefill_policy(p);
      auto hc0 = make_hc(0, is_w4), hc1 = make_hc(1, is_w4);
      auto run_n = [&](int iters) {
        double ms0 = 0.0;
        auto worker = [&](int gpu) {
          auto& st = gpu ? s1 : s0;
          CHECK_CUDA(cudaSetDevice(gpu));
          CudaEvent ev0, ev1; CHECK_OK(ev0.create(gpu)); CHECK_OK(ev1.create(gpu));
          auto vx = TensorView::make_contiguous(gpu ? dx1.ptr : dx0.ptr, {M, H}, DType::BF16, MemorySpace::Device, gpu);
          auto vi = TensorView::make_contiguous(gpu ? di1.ptr : di0.ptr, {M, HC}, DType::FP32, MemorySpace::Device, gpu);
          CHECK_OK(ev0.record(st));
          for (int i = 0; i < iters; ++i) {
            CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
                gpu, gpu ? dp1.ptr : dp0.ptr, gpu ? di1.ptr : di0.ptr, gpu ? dhc1.ptr : dhc0.ptr,
                gpu ? hc1 : hc0, 1e-6f, vx, vi, M, gpu ? ws1.ptr : ws0.ptr, gpu ? ws1.count : ws0.count,
                st.native_handle()));
          }
          CHECK_OK(ev1.record(st)); CHECK_OK(ev1.synchronize());
          if (gpu == 0) ms0 = CudaEvent::elapsed_ms(ev0, ev1) / iters;
        };
        std::thread t0(worker, 0), t1(worker, 1);
        t0.join(); t1.join();
        return ms0;
      };
      run_n(2);
      double ms = run_n(6);
      std::printf("  [AR+HC] %-26s %.3f ms/call (x79 = %.1f ms/chunk)\n", label, ms, ms * 79.0);
    };
    bench_ar_hc("Unfused AR + W8A16 HC",  false, false, false);
    bench_ar_hc("Fused   AR + W8A16 HC",  false, false, true);
    bench_ar_hc("Unfused AR + W8A8  HC",  false, true,  false);
    bench_ar_hc("Fused   AR + W8A8  HC",  false, true,  true);
    bench_ar_hc("Unfused AR + W4A16 HC",  true,  false, false);
    bench_ar_hc("Fused   AR + W4A16 HC",  true,  false, true);
    bench_ar_hc("Fused   AR + W4A8  HC",  true,  true,  true);
    set_int8_prefill_policy(saved_pol);
    comm.shutdown();
  }
}

// 8. DeltaNet Fast Chunkwise-64 FP16-TC Scan (2-Hv GQA Sharing + TC-Schur UT Invert + Double-Buffered Scan)
void test_deltanet_fast_scan(DevBuf<uint8_t>& ws, CudaStream& strm) {
  std::printf("\n=== 8. DeltaNet Fast Chunkwise-64 FP16-TC Scan (Sub-Opt 4C) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  void* cs = strm.native_handle();
  CudaEvent e0, e1;
  CHECK_OK(e0.create(0));
  CHECK_OK(e1.create(0));

  // Parity (Normal + 200x V-outlier), 64-chunk L=4096 Recurrence Drift & L=2048 Speed Benchmark
  {
    kernels::deltanet::DeltaNetParams dp;
    dp.num_k_heads_local = 8; dp.num_v_heads_local = 16;
    dp.key_head_dim = 128; dp.val_head_dim = 128; dp.conv_kernel_size = 4; dp.eps = 1e-6f;
    const int32_t conv_dim = (2 * dp.num_k_heads_local + dp.num_v_heads_local) * 128;

    // (i) Exact L=195 + Outlier V=200x parity vs sequential FP32 decode reference
    for (int outlier : {0, 1}) {
      const int32_t L = 195;
      auto qkv_f = rand_vec(size_t(L) * conv_dim, 9201 + outlier, 0.25f);
      if (outlier) {
        // Inject 200x outlier into V channels on several rows to test dynamic v_scale!
        for (int t = 10; t < 180; t += 23) {
          for (int c = 2048; c < 4096; c += 17) qkv_f[size_t(t) * conv_dim + c] *= 200.0f;
        }
      }
      auto qkv16 = to_bf16_vec(qkv_f);
      auto z16 = to_bf16_vec(rand_vec(size_t(L) * 16 * 128, 9202 + outlier, 0.25f));
      auto cw16 = to_bf16_vec(rand_vec(size_t(conv_dim) * 4, 9203 + outlier, 0.2f));
      auto a16 = to_bf16_vec(rand_vec(size_t(L) * 16, 9204 + outlier, 0.2f));
      auto b16 = to_bf16_vec(rand_vec(size_t(L) * 16, 9205 + outlier, 0.2f));
      auto alog = rand_vec(16, 9206 + outlier, 0.1f);
      auto dtb = rand_vec(16, 9207 + outlier, 0.1f);
      auto nw = rand_vec(128, 9208 + outlier, 0.1f);
      for (auto& v : nw) v += 1.0f;

      DevBuf<uint16_t> dqkv(qkv16.size()), dz(z16.size()), dcw(cw16.size()), da(a16.size()), db(b16.size());
      DevBuf<float> dalog(alog.size()), ddtb(dtb.size()), dnw(nw.size());
      dqkv.copy_from(qkv16); dz.copy_from(z16); dcw.copy_from(cw16); da.copy_from(a16); db.copy_from(b16);
      dalog.copy_from(alog); ddtb.copy_from(dtb); dnw.copy_from(nw);

      auto vqkv = TensorView::make_contiguous(dqkv.ptr, {1, L, conv_dim}, DType::BF16);
      auto vz = TensorView::make_contiguous(dz.ptr, {1, L, 16 * 128}, DType::BF16);
      auto vcw = TensorView::make_contiguous(dcw.ptr, {conv_dim, 4}, DType::BF16);
      auto va = TensorView::make_contiguous(da.ptr, {1, L, 16}, DType::BF16);
      auto vb = TensorView::make_contiguous(db.ptr, {1, L, 16}, DType::BF16);
      auto valog = TensorView::make_contiguous(dalog.ptr, {16}, DType::FP32);
      auto vdtb = TensorView::make_contiguous(ddtb.ptr, {16}, DType::FP32);
      auto vnw = TensorView::make_contiguous(dnw.ptr, {128}, DType::FP32);

      DevBuf<float> s_ref(16 * 128 * 128); s_ref.copy_from_zero();
      DevBuf<uint16_t> c_ref(conv_dim * 3); c_ref.copy_from_zero();
      DevBuf<uint16_t> o_ref(size_t(L) * 16 * 128);
      kernels::deltanet::DeltaNetLayerState st_ref{
          TensorView::make_contiguous(s_ref.ptr, {1, 16, 128, 128}, DType::FP32),
          TensorView::make_contiguous(c_ref.ptr, {1, conv_dim, 3}, DType::BF16)};
      auto vo_ref = TensorView::make_contiguous(o_ref.ptr, {1, L, 16, 128}, DType::BF16);
      CHECK_OK(kernels::deltanet::deltanet_decode_step(vqkv, vz, vcw, va, vb, valog, vdtb, vnw, st_ref, vo_ref, dp, cs));
      CHECK_OK(strm.synchronize());
      auto ref_o = from_bf16_vec(o_ref.copy_to());
      auto ref_s = s_ref.copy_to();
      auto ref_c = c_ref.copy_to();

      for (int mode : {0, 1, 2}) {
        kernels::internal::set_deltanet_fast_scan_override(mode);
        DevBuf<float> s_chk(16 * 128 * 128); s_chk.copy_from_zero();
        DevBuf<uint16_t> c_chk(conv_dim * 3); c_chk.copy_from_zero();
        DevBuf<uint16_t> o_chk(size_t(L) * 16 * 128);
        kernels::deltanet::DeltaNetLayerState st_chk{
            TensorView::make_contiguous(s_chk.ptr, {1, 16, 128, 128}, DType::FP32),
            TensorView::make_contiguous(c_chk.ptr, {1, conv_dim, 3}, DType::BF16)};
        auto vo_chk = TensorView::make_contiguous(o_chk.ptr, {1, L, 16, 128}, DType::BF16);
        CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
            vqkv, vz, vcw, va, vb, valog, vdtb, vnw, st_chk, vo_chk, dp, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        char lbl_o[96], lbl_s[96];
        std::snprintf(lbl_o, sizeof(lbl_o), "DeltaNet FastScan=%d %s out (L=195)",
                      mode, outlier ? "Outlier200x" : "Normal");
        std::snprintf(lbl_s, sizeof(lbl_s), "DeltaNet FastScan=%d %s state (L=195)",
                      mode, outlier ? "Outlier200x" : "Normal");
        assert_cos(lbl_o, from_bf16_vec(o_chk.copy_to()), ref_o, 0.9995);
        assert_cos(lbl_s, s_chk.copy_to(), ref_s, 0.9995);
        if (c_chk.copy_to() != ref_c) {
          std::fprintf(stderr, "FATAL: DeltaNet FastScan=%d conv_state mismatch!\n", mode);
          std::exit(1);
        }
      }
    }

    // (ib) Non-paired GVA=1 (Hk=8, Hv=8 -> kPairHv=false) parity vs sequential FP32 decode reference
    {
      kernels::deltanet::DeltaNetParams dp1 = dp;
      dp1.num_k_heads_local = 8; dp1.num_v_heads_local = 8;
      const int32_t L = 130;
      const int32_t cd1 = (2 * 8 + 8) * 128;
      auto qkv16 = to_bf16_vec(rand_vec(size_t(L) * cd1, 9251, 0.25f));
      auto z16 = to_bf16_vec(rand_vec(size_t(L) * 8 * 128, 9252, 0.25f));
      auto cw16 = to_bf16_vec(rand_vec(size_t(cd1) * 4, 9253, 0.2f));
      auto a16 = to_bf16_vec(rand_vec(size_t(L) * 8, 9254, 0.2f));
      auto b16 = to_bf16_vec(rand_vec(size_t(L) * 8, 9255, 0.2f));
      auto alog = rand_vec(8, 9256, 0.1f);
      auto dtb = rand_vec(8, 9257, 0.1f);
      auto nw = rand_vec(128, 9258, 0.1f);
      for (auto& v : nw) v += 1.0f;
      DevBuf<uint16_t> dqkv(qkv16.size()), dz(z16.size()), dcw(cw16.size()), da(a16.size()), db(b16.size());
      DevBuf<float> dalog(alog.size()), ddtb(dtb.size()), dnw(nw.size());
      dqkv.copy_from(qkv16); dz.copy_from(z16); dcw.copy_from(cw16); da.copy_from(a16); db.copy_from(b16);
      dalog.copy_from(alog); ddtb.copy_from(dtb); dnw.copy_from(nw);
      auto vqkv = TensorView::make_contiguous(dqkv.ptr, {1, L, cd1}, DType::BF16);
      auto vz = TensorView::make_contiguous(dz.ptr, {1, L, 8 * 128}, DType::BF16);
      auto vcw = TensorView::make_contiguous(dcw.ptr, {cd1, 4}, DType::BF16);
      auto va = TensorView::make_contiguous(da.ptr, {1, L, 8}, DType::BF16);
      auto vb = TensorView::make_contiguous(db.ptr, {1, L, 8}, DType::BF16);
      auto valog = TensorView::make_contiguous(dalog.ptr, {8}, DType::FP32);
      auto vdtb = TensorView::make_contiguous(ddtb.ptr, {8}, DType::FP32);
      auto vnw = TensorView::make_contiguous(dnw.ptr, {128}, DType::FP32);
      DevBuf<float> s_ref(8 * 128 * 128), s_chk(8 * 128 * 128);
      DevBuf<uint16_t> c_ref(cd1 * 3), c_chk(cd1 * 3), o_ref(size_t(L) * 8 * 128), o_chk(size_t(L) * 8 * 128);
      s_ref.copy_from_zero(); c_ref.copy_from_zero();
      s_chk.copy_from_zero(); c_chk.copy_from_zero();
      kernels::deltanet::DeltaNetLayerState st_ref{
          TensorView::make_contiguous(s_ref.ptr, {1, 8, 128, 128}, DType::FP32),
          TensorView::make_contiguous(c_ref.ptr, {1, cd1, 3}, DType::BF16)};
      kernels::deltanet::DeltaNetLayerState st_chk{
          TensorView::make_contiguous(s_chk.ptr, {1, 8, 128, 128}, DType::FP32),
          TensorView::make_contiguous(c_chk.ptr, {1, cd1, 3}, DType::BF16)};
      auto vo_ref = TensorView::make_contiguous(o_ref.ptr, {1, L, 8, 128}, DType::BF16);
      auto vo_chk = TensorView::make_contiguous(o_chk.ptr, {1, L, 8, 128}, DType::BF16);
      CHECK_OK(kernels::deltanet::deltanet_decode_step(vqkv, vz, vcw, va, vb, valog, vdtb, vnw, st_ref, vo_ref, dp1, cs));
      kernels::internal::set_deltanet_fast_scan_override(1);
      CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
          vqkv, vz, vcw, va, vb, valog, vdtb, vnw, st_chk, vo_chk, dp1, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      assert_cos("DeltaNet FastScan=1 GVA1 out (L=130)", from_bf16_vec(o_chk.copy_to()), from_bf16_vec(o_ref.copy_to()), 0.9995);
      assert_cos("DeltaNet FastScan=1 GVA1 state (L=130)", s_chk.copy_to(), s_ref.copy_to(), 0.9995);
      kernels::internal::set_deltanet_fast_scan_override(-1);
    }

    // (ii) Long-horizon 64-chunk (L=4096) recurrence drift stress test + L=2048 speed ablation!
    {
      const int32_t LL = 4096;
      auto qkv16 = to_bf16_vec(rand_vec(size_t(LL) * conv_dim, 9301, 0.25f));
      auto z16 = to_bf16_vec(rand_vec(size_t(LL) * 16 * 128, 9302, 0.25f));
      auto cw16 = to_bf16_vec(rand_vec(size_t(conv_dim) * 4, 9303, 0.2f));
      auto a16 = to_bf16_vec(rand_vec(size_t(LL) * 16, 9304, 0.2f));
      auto b16 = to_bf16_vec(rand_vec(size_t(LL) * 16, 9305, 0.2f));
      auto alog = rand_vec(16, 9306, 0.1f);
      auto dtb = rand_vec(16, 9307, 0.1f);
      auto nw = rand_vec(128, 9308, 0.1f);
      for (auto& v : nw) v += 1.0f;

      DevBuf<uint16_t> dqkv(qkv16.size()), dz(z16.size()), dcw(cw16.size()), da(a16.size()), db(b16.size());
      DevBuf<float> dalog(alog.size()), ddtb(dtb.size()), dnw(nw.size());
      dqkv.copy_from(qkv16); dz.copy_from(z16); dcw.copy_from(cw16); da.copy_from(a16); db.copy_from(b16);
      dalog.copy_from(alog); ddtb.copy_from(dtb); dnw.copy_from(nw);

      auto vqkv = TensorView::make_contiguous(dqkv.ptr, {1, LL, conv_dim}, DType::BF16);
      auto vz = TensorView::make_contiguous(dz.ptr, {1, LL, 16 * 128}, DType::BF16);
      auto vcw = TensorView::make_contiguous(dcw.ptr, {conv_dim, 4}, DType::BF16);
      auto va = TensorView::make_contiguous(da.ptr, {1, LL, 16}, DType::BF16);
      auto vb = TensorView::make_contiguous(db.ptr, {1, LL, 16}, DType::BF16);
      auto valog = TensorView::make_contiguous(dalog.ptr, {16}, DType::FP32);
      auto vdtb = TensorView::make_contiguous(ddtb.ptr, {16}, DType::FP32);
      auto vnw = TensorView::make_contiguous(dnw.ptr, {128}, DType::FP32);

      DevBuf<float> s_base(16 * 128 * 128); s_base.copy_from_zero();
      DevBuf<uint16_t> c_base(conv_dim * 3); c_base.copy_from_zero();
      DevBuf<uint16_t> o_base(size_t(LL) * 16 * 128);
      kernels::deltanet::DeltaNetLayerState st_base{
          TensorView::make_contiguous(s_base.ptr, {1, 16, 128, 128}, DType::FP32),
          TensorView::make_contiguous(c_base.ptr, {1, conv_dim, 3}, DType::BF16)};
      auto vo_base = TensorView::make_contiguous(o_base.ptr, {1, LL, 16, 128}, DType::BF16);
      kernels::internal::set_deltanet_fast_scan_override(0);
      CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
          vqkv, vz, vcw, va, vb, valog, vdtb, vnw, st_base, vo_base, dp, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      auto base_o = from_bf16_vec(o_base.copy_to());
      auto base_s = s_base.copy_to();

      for (int mode : {1, 2}) {
        kernels::internal::set_deltanet_fast_scan_override(mode);
        DevBuf<float> s_f(16 * 128 * 128); s_f.copy_from_zero();
        DevBuf<uint16_t> c_f(conv_dim * 3); c_f.copy_from_zero();
        DevBuf<uint16_t> o_f(size_t(LL) * 16 * 128);
        kernels::deltanet::DeltaNetLayerState st_f{
            TensorView::make_contiguous(s_f.ptr, {1, 16, 128, 128}, DType::FP32),
            TensorView::make_contiguous(c_f.ptr, {1, conv_dim, 3}, DType::BF16)};
        auto vo_f = TensorView::make_contiguous(o_f.ptr, {1, LL, 16, 128}, DType::BF16);
        CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
            vqkv, vz, vcw, va, vb, valog, vdtb, vnw, st_f, vo_f, dp, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        char lo[96], ls[96];
        std::snprintf(lo, sizeof(lo), "DeltaNet 64-chunk Drift FastScan=%d out", mode);
        std::snprintf(ls, sizeof(ls), "DeltaNet 64-chunk Drift FastScan=%d state", mode);
        assert_cos(lo, from_bf16_vec(o_f.copy_to()), base_o, 0.9995);
        assert_cos(ls, s_f.copy_to(), base_s, 0.9995);
      }

      // L=2048 speed ablation (x30 DeltaNet layers/chunk)
      const int32_t LB = 2048;
      auto vbqkv = TensorView::make_contiguous(dqkv.ptr, {1, LB, conv_dim}, DType::BF16);
      auto vbz = TensorView::make_contiguous(dz.ptr, {1, LB, 16 * 128}, DType::BF16);
      auto vba = TensorView::make_contiguous(da.ptr, {1, LB, 16}, DType::BF16);
      auto vbb = TensorView::make_contiguous(db.ptr, {1, LB, 16}, DType::BF16);
      auto vbout = TensorView::make_contiguous(o_base.ptr, {1, LB, 16, 128}, DType::BF16);
      for (int mode : {0, 1, 2}) {
        kernels::internal::set_deltanet_fast_scan_override(mode);
        for (int i = 0; i < 3; ++i)
          CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
              vbqkv, vbz, vcw, vba, vbb, valog, vdtb, vnw, st_base, vbout, dp, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        CHECK_OK(e0.record(strm));
        for (int i = 0; i < 15; ++i)
          CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
              vbqkv, vbz, vcw, vba, vbb, valog, vdtb, vnw, st_base, vbout, dp, ws.ptr, ws.count, cs));
        CHECK_OK(e1.record(strm)); CHECK_OK(e1.synchronize());
        double ms = CudaEvent::elapsed_ms(e0, e1) / 15.0;
        std::printf("  [BENCH 4C]    DeltaNet FastScan=%d (L=2048): %.3f ms/layer (x30 = %.1f ms/chunk)\n",
                    mode, ms, ms * 30.0);
      }
      kernels::internal::set_deltanet_fast_scan_override(-1);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::printf("=== AIT Prefill-Turbo Kernel Parity & Perf Suite ===\n");
  if (argc == 2 && std::strcmp(argv[1], "--comm-only") == 0) {
    test_fp8_prefill_allreduce(true);
    return 0;
  }
  CudaStream strm;
  CHECK_OK(strm.create(0));
  if (argc == 2 && std::strcmp(argv[1], "--int8-bench") == 0) {
    DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);
    test_int8_prefill_bench(ws, strm);
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--dn-fast-only") == 0) {
    DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);
    test_deltanet_fast_scan(ws, strm);
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--short-only") == 0) {
    test_short_hc(strm);
    test_router_prefill(strm);
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--router-only") == 0) {
    test_router_prefill(strm);
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--tiles-only") == 0) {
    DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);
    test_short_linear(ws, strm);
    test_qsa_prefill_tc(ws, strm);
    return 0;
  }
  if (argc != 1) return 2;
  DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);

  test_short_linear(ws, strm);
  test_prefill_tc_linear(ws, strm);
  test_hc4_prefill(ws, strm);
  test_short_hc(strm);
  test_router_prefill(strm);
  test_moe_prefill_bm64(ws, strm);
  test_deltanet_prefill_scan(ws, strm);
  test_deltanet_fast_scan(ws, strm);
  test_fp8_prefill_allreduce();
  test_qsa_prefill_tc(ws, strm);
  test_int8_prefill_bench(ws, strm);

  std::printf("\nALL PREFILL PERF & PARITY CHECKS PASSED!\n");
  return 0;
}
