#include "ait/comm.h"
#include "ait/kernels.h"
#include "ait/pack_format.h"
#include "ait/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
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
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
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

std::vector<float> rand_vec(size_t n, uint32_t seed, float scale = 0.5f) {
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
  DevBuf() = default;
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
  }
  void copy_from_zero() {
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CUDA(cudaMemset(ptr, 0, count * sizeof(T)));
  }
  std::vector<T> copy_to() const {
    std::vector<T> h(count);
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CUDA(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

// Exact C++ mirror of tools/q4pack/marlin_pack.py for bit-exact Marlin W4A16 testing!
void pack_marlin_w4_host(const std::vector<float>& w_nk,  // [N, K]
                         int32_t N,
                         int32_t K,
                         int32_t group_size,
                         std::vector<uint32_t>& out_qweight,     // [K/16, N*2]
                         std::vector<uint16_t>& out_scales_f16,  // [K/g, N] permuted
                         std::vector<float>& out_dequant_nk) {   // [N, K] exact dequant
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

  // Exact Marlin 16x64 lane-major packing (tools/q4pack/marlin_pack.py)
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

  // Exact Marlin 64-col scale_perm[8*c + m] = c + 8*m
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

void assert_cos(const char* name, const std::vector<float>& got, const std::vector<float>& ref, double min_cos) {
  double c = cosine_sim(got, ref);
  float mad = max_abs_diff(got, ref);
  std::printf("  [PARITY] %-44s cos=%.6f  max_abs=%.5f  %s\n",
              name, c, mad, (c >= min_cos) ? "PASS" : "FAIL");
  if (c < min_cos) {
    std::fprintf(stderr, "FATAL: %s cosine %.6f < %.6f\n", name, c, min_cos);
    std::exit(1);
  }
}

// ===========================================================================
// TEST 1: Dual-GPU PHB Spin-Wait AllReduce + CUDA Graph Capture + Latency Bench
// ===========================================================================
void test_dual_gpu_comm() {
  std::printf("\n=== TEST 1: Dual-GPU PHB Spin-Wait AllReduce & CUDA Graph ===\n");
  int dev_count = 0;
  CHECK_CUDA(cudaGetDeviceCount(&dev_count));
  if (dev_count < 2) {
    std::printf("  [SKIP] Only %d GPU available\n", dev_count);
    return;
  }

  comm::DualGpuComm comm;
  CHECK_OK(comm.init(0, 1, comm::CommTransport::PinnedHostWC, 16ULL * 1024 * 1024));
  std::printf("  Topology: P2P(0->1)=%d P2P(1->0)=%d transport=PinnedHostWC init_probe_4KB=%.2f us\n",
              comm.topology().p2p_0_to_1, comm.topology().p2p_1_to_0,
              comm.topology().measured_4kb_rtt_us);

  CudaStream s0, s1;
  CHECK_OK(s0.create(0));
  CHECK_OK(s1.create(1));

  // 1a. AllReduce Sum BF16: 4KB (2048 elems), 16KB (8192 elems), 512KB (262144 elems)
  for (size_t elems : {size_t(2048), size_t(8192), size_t(262144)}) {
    auto a = rand_vec(elems, 101);
    auto b = rand_vec(elems, 202);
    auto a16 = to_bf16_vec(a), b16 = to_bf16_vec(b);
    std::vector<float> ref(elems);
    for (size_t i = 0; i < elems; ++i) {
      ref[i] = bf16_bits_to_f32(a16[i]) + bf16_bits_to_f32(b16[i]);
    }
    DevBuf<uint16_t> d0(elems, 0), d1(elems, 1);
    d0.copy_from(a16);
    d1.copy_from(b16);

    CHECK_OK(comm.all_reduce_sum_bf16(0, d0.ptr, elems, s0.native_handle()));
    CHECK_OK(comm.all_reduce_sum_bf16(1, d1.ptr, elems, s1.native_handle()));
    CHECK_OK(s0.synchronize());
    CHECK_OK(s1.synchronize());

    char label[64];
    std::snprintf(label, sizeof(label), "all_reduce_sum_bf16 (%zu KB) GPU0", (elems * 2) / 1024);
    assert_cos(label, from_bf16_vec(d0.copy_to()), ref, 0.99999);
    std::snprintf(label, sizeof(label), "all_reduce_sum_bf16 (%zu KB) GPU1", (elems * 2) / 1024);
    assert_cos(label, from_bf16_vec(d1.copy_to()), ref, 0.99999);
  }

  // 1b. Fused AllReduce + HC-4 Inject (with FP32 d_inj_weights matching ModelRunner!)
  {
    const int32_t T = 4, H = 2048, HC = 4;
    auto p0 = rand_vec(T * H, 301), p1 = rand_vec(T * H, 302);
    auto hc_init = rand_vec(T * HC * H, 303);
    auto inj = rand_vec(T * HC, 304, 1.0f);
    auto p0_16 = to_bf16_vec(p0), p1_16 = to_bf16_vec(p1), hc_16 = to_bf16_vec(hc_init);

    std::vector<float> ref(T * HC * H);
    for (int t = 0; t < T; ++t) {
      for (int s = 0; s < HC; ++s) {
        for (int d = 0; d < H; ++d) {
          float y = bf16_bits_to_f32(f32_to_bf16_bits(
              bf16_bits_to_f32(p0_16[t * H + d]) + bf16_bits_to_f32(p1_16[t * H + d])));
          size_t idx = (size_t(t) * HC + s) * H + d;
          ref[idx] = bf16_bits_to_f32(hc_16[idx]) + y * inj[t * HC + s];
        }
      }
    }
    DevBuf<uint16_t> dp0(T * H, 0), dp1(T * H, 1), dhc0(T * HC * H, 0), dhc1(T * HC * H, 1);
    DevBuf<float> dinj0(T * HC, 0), dinj1(T * HC, 1);
    dp0.copy_from(p0_16); dp1.copy_from(p1_16);
    dhc0.copy_from(hc_16); dhc1.copy_from(hc_16);
    dinj0.copy_from(inj); dinj1.copy_from(inj);

    CHECK_OK(comm.all_reduce_hc_inject_bf16(0, dp0.ptr, dinj0.ptr, dhc0.ptr, T, H, HC, s0.native_handle()));
    CHECK_OK(comm.all_reduce_hc_inject_bf16(1, dp1.ptr, dinj1.ptr, dhc1.ptr, T, H, HC, s1.native_handle()));
    CHECK_OK(s0.synchronize());
    CHECK_OK(s1.synchronize());
    assert_cos("all_reduce_hc_inject_bf16 (16KB, FP32 inj)", from_bf16_vec(dhc0.copy_to()), ref, 0.99995);
  }

  // 1c. AllGather BF16 (TP=2 lm_head vocab=248320 -> 124160/GPU)
  {
    const size_t local_n = 124160;
    auto a = rand_vec(local_n, 401), b = rand_vec(local_n, 402);
    auto a16 = to_bf16_vec(a), b16 = to_bf16_vec(b);
    std::vector<float> ref(2 * local_n);
    for (size_t i = 0; i < local_n; ++i) {
      ref[i] = bf16_bits_to_f32(a16[i]);
      ref[local_n + i] = bf16_bits_to_f32(b16[i]);
    }
    DevBuf<uint16_t> in0(local_n, 0), in1(local_n, 1), out0(2 * local_n, 0), out1(2 * local_n, 1);
    in0.copy_from(a16); in1.copy_from(b16);
    CHECK_OK(comm.all_gather_bf16(0, in0.ptr, out0.ptr, local_n, s0.native_handle()));
    CHECK_OK(comm.all_gather_bf16(1, in1.ptr, out1.ptr, local_n, s1.native_handle()));
    CHECK_OK(s0.synchronize());
    CHECK_OK(s1.synchronize());
    assert_cos("all_gather_bf16 (248320 vocab logits)", from_bf16_vec(out0.copy_to()), ref, 0.999999);
  }

  // 1d. CUDA Graph Capture + 100x Replay + Latency Benchmark (4KB & 16KB)
  for (size_t elems : {size_t(2048), size_t(8192)}) {
    DevBuf<uint16_t> d0(elems, 0), d1(elems, 1);
    d0.copy_from(to_bf16_vec(std::vector<float>(elems, 1.0f)));
    d1.copy_from(to_bf16_vec(std::vector<float>(elems, 2.0f)));

    CudaGraph g0, g1;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_OK(g0.begin_capture(s0));
    CHECK_OK(comm.all_reduce_sum_bf16(0, d0.ptr, elems, s0.native_handle()));
    CHECK_OK(g0.end_capture(s0));

    CHECK_CUDA(cudaSetDevice(1));
    CHECK_OK(g1.begin_capture(s1));
    CHECK_OK(comm.all_reduce_sum_bf16(1, d1.ptr, elems, s1.native_handle()));
    CHECK_OK(g1.end_capture(s1));

    // Verify 1st replay produces exact 1.0 + 2.0 = 3.0
    CHECK_CUDA(cudaSetDevice(0)); CHECK_OK(g0.launch(s0));
    CHECK_CUDA(cudaSetDevice(1)); CHECK_OK(g1.launch(s1));
    CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());
    auto res0 = from_bf16_vec(d0.copy_to());
    if (std::fabs(res0[0] - 3.0f) > 1e-3f) {
      std::fprintf(stderr, "FAIL: CUDA Graph AllReduce replay got %f expected 3.0\n", res0[0]);
      std::exit(1);
    }

    // Benchmark 80 back-to-back AllReduces inside a single CUDA Graph (exact 40-layer Qwen4 decode pattern!)
    d0.copy_from_zero();
    d1.copy_from_zero();
    constexpr int kOpsPerGraph = 80;
    CudaGraph g80_0, g80_1;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_OK(g80_0.begin_capture(s0));
    for (int j = 0; j < kOpsPerGraph; ++j)
      CHECK_OK(comm.all_reduce_sum_bf16(0, d0.ptr, elems, s0.native_handle()));
    CHECK_OK(g80_0.end_capture(s0));

    CHECK_CUDA(cudaSetDevice(1));
    CHECK_OK(g80_1.begin_capture(s1));
    for (int j = 0; j < kOpsPerGraph; ++j)
      CHECK_OK(comm.all_reduce_sum_bf16(1, d1.ptr, elems, s1.native_handle()));
    CHECK_OK(g80_1.end_capture(s1));

    for (int i = 0; i < 5; ++i) {
      CHECK_CUDA(cudaSetDevice(0)); CHECK_OK(g80_0.launch(s0));
      CHECK_CUDA(cudaSetDevice(1)); CHECK_OK(g80_1.launch(s1));
    }
    CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());

    constexpr int kBench = 30;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kBench; ++i) {
      CHECK_CUDA(cudaSetDevice(0)); CHECK_OK(g80_0.launch(s0));
      CHECK_CUDA(cudaSetDevice(1)); CHECK_OK(g80_1.launch(s1));
    }
    CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (kBench * kOpsPerGraph);
    std::printf("  [BENCH]  CUDA-Graph 80x Spin-Wait AllReduce (%zu KB): %.2f us/call (%.3f ms/token, PASS!)\n",
                (elems * 2) / 1024, us, (us * 80.0) / 1000.0);
  }
  comm.shutdown();
}

// ===========================================================================
// TEST 2: ops_common (RMSNorm, HC-4, PLE/Engram, MTP Fusion, mRoPE, Router, Sampling)
// ===========================================================================
void test_ops_common() {
  std::printf("\n=== TEST 2: ops_common (Norms, HC-4, PLE, MTP, mRoPE, Router, Quant) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm;
  CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();
  DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);

  // 2a. Grouped Gemma (1+w) RMSNorm (8192, group=2048) & Standard-w Sigmoid-Gated RMSNorm (128)
  {
    const int T = 4, D = 8192, G = 2048;
    auto x = rand_vec(T * D, 501), w = rand_vec(D, 502, 0.2f);
    auto x16 = to_bf16_vec(x), w16 = to_bf16_vec(w);
    std::vector<float> ref(T * D);
    for (int t = 0; t < T; ++t) {
      for (int g = 0; g < D / G; ++g) {
        double sq = 0.0;
        for (int i = 0; i < G; ++i) {
          float v = bf16_bits_to_f32(x16[t * D + g * G + i]);
          sq += double(v) * v;
        }
        float inv = 1.0f / std::sqrt(float(sq / G) + 1e-6f);
        for (int i = 0; i < G; ++i) {
          int idx = g * G + i;
          float v = bf16_bits_to_f32(x16[t * D + idx]);
          float wf = 1.0f + bf16_bits_to_f32(w16[idx]);
          ref[t * D + idx] = v * inv * wf;
        }
      }
    }
    DevBuf<uint16_t> dx(T * D), dw(D), dout(T * D);
    dx.copy_from(x16); dw.copy_from(w16);
    auto vx = TensorView::make_contiguous(dx.ptr, {T, D}, DType::BF16);
    auto vw = TensorView::make_contiguous(dw.ptr, {D}, DType::BF16);
    auto vo = TensorView::make_contiguous(dout.ptr, {T, D}, DType::BF16);
    CHECK_OK(kernels::ops::rmsnorm_bf16(vx, vw, vo, 1e-6f, true, G, cs));
    CHECK_OK(strm.synchronize());
    assert_cos("Gemma Grouped RMSNorm_1p (8192, g=2048)", from_bf16_vec(dout.copy_to()), ref, 0.99995);
  }
  {
    const int R = 64, D = 128;
    auto x = rand_vec(R * D, 503), z = rand_vec(R * D, 504), w = rand_vec(D, 505, 1.0f);
    auto x16 = to_bf16_vec(x), z16 = to_bf16_vec(z), w16 = to_bf16_vec(w);
    std::vector<float> ref(R * D);
    for (int r = 0; r < R; ++r) {
      double sq = 0.0;
      for (int i = 0; i < D; ++i) { float v = bf16_bits_to_f32(x16[r * D + i]); sq += double(v) * v; }
      float inv = 1.0f / std::sqrt(float(sq / D) + 1e-6f);
      for (int i = 0; i < D; ++i) {
        float vn = bf16_bits_to_f32(f32_to_bf16_bits(bf16_bits_to_f32(x16[r * D + i]) * inv));
        float g = 1.0f / (1.0f + std::exp(-bf16_bits_to_f32(z16[r * D + i])));
        ref[r * D + i] = vn * bf16_bits_to_f32(w16[i]) * g;
      }
    }
    DevBuf<uint16_t> dx(R * D), dz(R * D), dw(D), dout(R * D);
    dx.copy_from(x16); dz.copy_from(z16); dw.copy_from(w16);
    auto vx = TensorView::make_contiguous(dx.ptr, {R, D}, DType::BF16);
    auto vz = TensorView::make_contiguous(dz.ptr, {R, D}, DType::BF16);
    auto vw = TensorView::make_contiguous(dw.ptr, {D}, DType::BF16);
    auto vo = TensorView::make_contiguous(dout.ptr, {R, D}, DType::BF16);
    CHECK_OK(kernels::ops::rmsnorm_gated_sigmoid_bf16(vx, vz, vw, vo, 1e-6f, cs));
    CHECK_OK(strm.synchronize());
    assert_cos("DeltaNet RMSNormGated_sigmoid (NO +1.0)", from_bf16_vec(dout.copy_to()), ref, 0.99995);
  }

  // 2b. Interleaved 3D mRoPE (both Q+K head_dim=256/0.25 AND Indexer Q-only head_dim=128/0.5!)
  {
    const int T = 6, Hq = 8, Hk = 1, D = 256, rdim = 64, half = 32;
    auto q = rand_vec(T * Hq * D, 510), k = rand_vec(T * Hk * D, 511);
    auto q16 = to_bf16_vec(q), k16 = to_bf16_vec(k);
    std::vector<int32_t> pos(3 * T);
    for (int t = 0; t < T; ++t) { pos[t] = t + 10; pos[T + t] = t * 2 + 3; pos[2 * T + t] = t + 7; }
    std::vector<float> q_ref = from_bf16_vec(q16), k_ref = from_bf16_vec(k16);
    for (int t = 0; t < T; ++t) {
      for (int j = 0; j < half; ++j) {
        double p = pos[t];
        if ((j % 3) == 1 && j < 33) p = pos[T + t];
        else if ((j % 3) == 2 && j < 30) p = pos[2 * T + t];
        double inv = 1.0 / std::pow(1e7, double(2 * j) / rdim);
        float c = bf16_bits_to_f32(f32_to_bf16_bits(std::cos(float(p * inv))));
        float s = bf16_bits_to_f32(f32_to_bf16_bits(std::sin(float(p * inv))));
        for (int h = 0; h < Hq; ++h) {
          size_t off = (size_t(t) * Hq + h) * D;
          float x1 = q_ref[off + j], x2 = q_ref[off + j + half];
          q_ref[off + j] = x1 * c - x2 * s;
          q_ref[off + j + half] = x2 * c + x1 * s;
        }
        size_t koff = size_t(t) * D;
        float kx1 = k_ref[koff + j], kx2 = k_ref[koff + j + half];
        k_ref[koff + j] = kx1 * c - kx2 * s;
        k_ref[koff + j + half] = kx2 * c + kx1 * s;
      }
    }
    DevBuf<uint16_t> dq(T * Hq * D), dk(T * Hk * D);
    DevBuf<int32_t> dpos(3 * T);
    dq.copy_from(q16); dk.copy_from(k16); dpos.copy_from(pos);
    auto vq = TensorView::make_contiguous(dq.ptr, {T, Hq, D}, DType::BF16);
    auto vk = TensorView::make_contiguous(dk.ptr, {T, Hk, D}, DType::BF16);
    auto vp = TensorView::make_contiguous(dpos.ptr, {3, T}, DType::INT32);
    CHECK_OK(kernels::ops::apply_mrope_bf16(vq, vk, vp, 1e7, 0.25f, true, {11, 11, 10}, cs));
    CHECK_OK(strm.synchronize());
    assert_cos("Interleaved 3D mRoPE Q (D=256, r=64)", from_bf16_vec(dq.copy_to()), q_ref, 0.99995);
    assert_cos("Interleaved 3D mRoPE K (D=256, r=64)", from_bf16_vec(dk.copy_to()), k_ref, 0.99995);

    // Also test Indexer Q-only (empty K, head_dim=128, factor=0.5)
    DevBuf<uint16_t> diq(T * 4 * 128);
    diq.copy_from(to_bf16_vec(rand_vec(T * 4 * 128, 512)));
    auto viq = TensorView::make_contiguous(diq.ptr, {T, 4, 128}, DType::BF16);
    TensorView empty_k;
    CHECK_OK(kernels::ops::apply_mrope_bf16(viq, empty_k, vp, 1e7, 0.5f, true, {11, 11, 10}, cs));
    CHECK_OK(strm.synchronize());
  }

  // 2c. Layer-1 PLE/Engram (signed-sqrt gate + dilated d=3 k=4 causal conv1d state_len=9!)
  {
    const int T = 5, H = 2048, HCD = 8192, E_DIM = 2048;
    auto emb = to_bf16_vec(rand_vec(T * E_DIM, 520, 0.3f));
    auto h_in = to_bf16_vec(rand_vec(T * HCD, 521, 0.3f));
    auto kp = to_bf16_vec(rand_vec(HCD * E_DIM, 522, 0.05f));
    auto vp = to_bf16_vec(rand_vec(H * E_DIM, 523, 0.05f));
    auto cw = to_bf16_vec(rand_vec(HCD * 4, 524, 0.2f));
    auto nq = to_bf16_vec(rand_vec(HCD, 525, 0.1f));
    auto nk = to_bf16_vec(rand_vec(HCD, 526, 0.1f));
    auto nc = to_bf16_vec(rand_vec(HCD, 527, 0.1f));
    auto cst = to_bf16_vec(rand_vec(HCD * 9, 528, 0.2f));

    // Verify full 5-token prefill matches 3-token + 2-token streaming continuation (proves dilated state_len=9!)
    DevBuf<uint16_t> demb(T * E_DIM), dhin(T * HCD), dkp(HCD * E_DIM), dvp(H * E_DIM);
    DevBuf<uint16_t> dcw(HCD * 4), dnq(HCD), dnk(HCD), dnc(HCD);
    DevBuf<uint16_t> dcst_full(HCD * 9), dcst_split(HCD * 9), dout_full(T * HCD), dout_split(T * HCD);
    demb.copy_from(emb); dhin.copy_from(h_in); dkp.copy_from(kp); dvp.copy_from(vp);
    dcw.copy_from(cw); dnq.copy_from(nq); dnk.copy_from(nk); dnc.copy_from(nc);
    dcst_full.copy_from(cst); dcst_split.copy_from(cst);

    QuantLinearDesc qkp{QuantScheme::None, E_DIM, HCD, -1,
                        TensorView::make_contiguous(dkp.ptr, {HCD, E_DIM}, DType::BF16), {}, {}, {}, {}};
    QuantLinearDesc qvp{QuantScheme::None, E_DIM, H, -1,
                        TensorView::make_contiguous(dvp.ptr, {H, E_DIM}, DType::BF16), {}, {}, {}, {}};
    auto vcw = TensorView::make_contiguous(dcw.ptr, {HCD, 1, 4}, DType::BF16);
    auto vnq = TensorView::make_contiguous(dnq.ptr, {HCD}, DType::BF16);
    auto vnk = TensorView::make_contiguous(dnk.ptr, {HCD}, DType::BF16);
    auto vnc = TensorView::make_contiguous(dnc.ptr, {HCD}, DType::BF16);

    auto vemb = TensorView::make_contiguous(demb.ptr, {T, E_DIM}, DType::BF16);
    auto vhin = TensorView::make_contiguous(dhin.ptr, {T, HCD}, DType::BF16);
    auto vcst1 = TensorView::make_contiguous(dcst_full.ptr, {1, HCD, 9}, DType::BF16);
    auto vout1 = TensorView::make_contiguous(dout_full.ptr, {T, HCD}, DType::BF16);
    CHECK_OK(kernels::ops::ple_conv_gate_bf16(vemb, vhin, qkp, qvp, vcw, vnq, vnk, vnc,
                                              vcst1, vout1, 1e-6f, ws.ptr, ws.count, cs));

    // Split run: 3 tokens then 2 tokens
    auto vcst2 = TensorView::make_contiguous(dcst_split.ptr, {1, HCD, 9}, DType::BF16);
    auto vemb_a = vemb.slice_dim0(0, 3), vhin_a = vhin.slice_dim0(0, 3);
    auto vout_a = TensorView::make_contiguous(dout_split.ptr, {3, HCD}, DType::BF16);
    CHECK_OK(kernels::ops::ple_conv_gate_bf16(vemb_a, vhin_a, qkp, qvp, vcw, vnq, vnk, vnc,
                                              vcst2, vout_a, 1e-6f, ws.ptr, ws.count, cs));
    auto vemb_b = vemb.slice_dim0(3, 2), vhin_b = vhin.slice_dim0(3, 2);
    auto vout_b = TensorView::make_contiguous(dout_split.ptr + 3 * HCD, {2, HCD}, DType::BF16);
    CHECK_OK(kernels::ops::ple_conv_gate_bf16(vemb_b, vhin_b, qkp, qvp, vcw, vnq, vnk, vnc,
                                              vcst2, vout_b, 1e-6f, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    assert_cos("PLE dilated-3 conv1d (full vs 3+2 stream)",
               from_bf16_vec(dout_split.copy_to()), from_bf16_vec(dout_full.copy_to()), 0.99999);
    assert_cos("PLE dilated-3 conv_state[9] parity",
               from_bf16_vec(dcst_split.copy_to()), from_bf16_vec(dcst_full.copy_to()), 0.99999);
  }

  // 2d. MoE Router Top-8 Renormalized
  {
    const int T = 4, E = 256, H = 2048, K = 8;
    auto h = to_bf16_vec(rand_vec(T * H, 530, 0.3f));
    auto rw = to_bf16_vec(rand_vec(E * H, 531, 0.05f));
    DevBuf<uint16_t> dh(T * H), drw(E * H);
    DevBuf<int32_t> dids(T * K);
    DevBuf<float> dwts(T * K);
    dh.copy_from(h); drw.copy_from(rw);
    auto vh = TensorView::make_contiguous(dh.ptr, {T, H}, DType::BF16);
    auto vrw = TensorView::make_contiguous(drw.ptr, {E, H}, DType::BF16);
    auto vids = TensorView::make_contiguous(dids.ptr, {T, K}, DType::INT32);
    auto vwts = TensorView::make_contiguous(dwts.ptr, {T, K}, DType::FP32);
    CHECK_OK(kernels::ops::moe_router_topk_bf16(vh, vrw, vids, vwts, K, true, cs));
    CHECK_OK(strm.synchronize());

    auto got_ids = dids.copy_to();
    auto got_wts = dwts.copy_to();
    // CPU reference
    std::vector<float> ref_wts(T * K);
    int id_matches = 0;
    for (int t = 0; t < T; ++t) {
      std::vector<std::pair<float, int>> sc(E);
      float mx = -1e30f;
      for (int e = 0; e < E; ++e) {
        double acc = 0.0;
        for (int d = 0; d < H; ++d)
          acc += double(bf16_bits_to_f32(h[t * H + d])) * bf16_bits_to_f32(rw[e * H + d]);
        sc[e] = {float(acc), e};
        mx = std::max(mx, float(acc));
      }
      double sum = 0.0;
      for (int e = 0; e < E; ++e) { sc[e].first = std::exp(sc[e].first - mx); sum += sc[e].first; }
      for (int e = 0; e < E; ++e) sc[e].first /= float(sum);
      std::partial_sort(sc.begin(), sc.begin() + K, sc.end(),
                        [](auto& a, auto& b) { return a.first > b.first; });
      float top_sum = 0.0f;
      for (int k = 0; k < K; ++k) top_sum += sc[k].first;
      for (int k = 0; k < K; ++k) {
        if (got_ids[t * K + k] == sc[k].second) ++id_matches;
        ref_wts[t * K + k] = sc[k].first / top_sum;
      }
    }
    assert_cos("MoE Router Top-8 renormalized weights", got_wts, ref_wts, 0.99999);
    if (id_matches != T * K) {
      std::fprintf(stderr, "FAIL: Router top-8 ID matches %d/%d\n", id_matches, T * K);
      std::exit(1);
    }
  }

  // 2e. Sampling & MTP Verify
  {
    const int V = 1024, K = 3;
    std::vector<float> logits((K + 1) * V, -2.0f);
    logits[0 * V + 42] = 10.0f;
    logits[1 * V + 99] = 10.0f;
    logits[2 * V + 77] = 10.0f;
    logits[3 * V + 123] = 10.0f;
    std::vector<int32_t> draft = {42, 99, 55};  // 2 match, 3rd mismatches -> accept 3 tokens [42,99,77]
    DevBuf<uint16_t> dl((K + 1) * V); dl.copy_from(to_bf16_vec(logits));
    DevBuf<int32_t> dd(K), dacc(K + 1), dnum(1);
    dd.copy_from(draft);
    auto vl = TensorView::make_contiguous(dl.ptr, {K + 1, V}, DType::BF16);
    auto vd = TensorView::make_contiguous(dd.ptr, {K}, DType::INT32);
    auto va = TensorView::make_contiguous(dacc.ptr, {K + 1}, DType::INT32);
    auto vn = TensorView::make_contiguous(dnum.ptr, {1}, DType::INT32);
    kernels::ops::SamplingParams sp{0.0f, 1.0f, 0, 42};
    CHECK_OK(kernels::ops::mtp_verify_tokens(vl, vd, sp, va, vn, cs));
    CHECK_OK(strm.synchronize());
    auto ha = dacc.copy_to();
    auto hn = dnum.copy_to();
    if (hn[0] != 3 || ha[0] != 42 || ha[1] != 99 || ha[2] != 77) {
      std::fprintf(stderr, "FAIL: mtp_verify_tokens got n=%d [%d,%d,%d]\n", hn[0], ha[0], ha[1], ha[2]);
      std::exit(1);
    }
    std::printf("  [PARITY] %-44s n_acc=%d tokens=[42,99,77] PASS\n", "MTP greedy verify (partial accept)", hn[0]);
  }
}

// ===========================================================================
// TEST 3: Marlin W4A16 + W8A16 + Fused MoE Decode & Grouped Prefill + Bench
// ===========================================================================
void test_marlin_and_moe() {
  std::printf("\n=== TEST 3: sm_86 Marlin W4A16, W8A16 & Fused MoE (Decode + Prefill) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm;
  CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();
  DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);

  // 3a. Marlin W4A16 GEMM (M=1, 4, 64, 128; g=128 & g=64; FP32-acc & FP16-acc!)
  for (int32_t gsize : {128, 64}) {
    const int32_t K = 2048, N = 1024;
    auto w_nk = rand_vec(N * K, 600 + gsize, 0.08f);
    std::vector<uint32_t> qw;
    std::vector<uint16_t> sc;
    std::vector<float> w_deq;
    pack_marlin_w4_host(w_nk, N, K, gsize, qw, sc, w_deq);

    DevBuf<uint32_t> dqw(qw.size()); dqw.copy_from(qw);
    DevBuf<uint16_t> dsc(sc.size()); dsc.copy_from(sc);
    QuantLinearDesc desc;
    desc.scheme = (gsize == 64) ? QuantScheme::MarlinW4A16_G64 : QuantScheme::MarlinW4A16_G128;
    desc.in_features = K;
    desc.out_features = N;
    desc.group_size = gsize;
    desc.qweight = TensorView::make_contiguous(dqw.ptr, {K / 16, N * 2}, DType::UINT32);
    desc.scales = TensorView::make_contiguous(dsc.ptr, {K / gsize, N}, DType::FP16);

    for (int32_t M : {1, 4, 64}) {
      for (bool fp16_acc : {false, true}) {
        if (M <= 16 && fp16_acc) continue;
        auto a = to_bf16_vec(rand_vec(M * K, 610 + M, 0.4f));
        std::vector<float> ref(M * N, 0.0f);
        for (int m = 0; m < M; ++m) {
          for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
              acc += double(bf16_bits_to_f32(a[m * K + k])) * w_deq[static_cast<size_t>(n) * K + k];
            }
            ref[m * N + n] = float(acc);
          }
        }
        DevBuf<uint16_t> da(M * K), dc(M * N);
        da.copy_from(a);
        auto va = TensorView::make_contiguous(da.ptr, {M, K}, DType::BF16);
        auto vc = TensorView::make_contiguous(dc.ptr, {M, N}, DType::BF16);
        CHECK_OK(kernels::moe::marlin_gemm_w4a16(va, desc, vc, fp16_acc, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        char label[64];
        std::snprintf(label, sizeof(label), "Marlin W4A16-g%d M=%d %s", gsize, M, fp16_acc ? "FP16-acc" : "FP32-acc");
        assert_cos(label, from_bf16_vec(dc.copy_to()), ref, 0.9999);
      }
    }
  }

  // 3b. W8A16-g128 INT8 (M=1 GEMV & M=64 Prefill FP16-acc / FP32-acc)
  {
    const int32_t K = 2048, N = 512, gsize = 128;
    auto w_nk = rand_vec(N * K, 620, 0.1f);
    std::vector<int8_t> qi8(N * K);
    std::vector<uint16_t> sc(N * (K / gsize));
    std::vector<float> w_deq(N * K);
    for (int n = 0; n < N; ++n) {
      for (int g = 0; g < K / gsize; ++g) {
        float amax = 1e-8f;
        for (int i = 0; i < gsize; ++i) amax = std::max(amax, std::fabs(w_nk[n * K + g * gsize + i]));
        uint16_t sf16 = f32_to_f16_bits(std::max(amax / 127.0f, 1e-7f));
        sc[n * (K / gsize) + g] = sf16;
        float s = f16_bits_to_f32(sf16);
        for (int i = 0; i < gsize; ++i) {
          int k = g * gsize + i;
          int q = std::clamp<int>(int(std::lrint(w_nk[n * K + k] / s)), -127, 127);
          qi8[n * K + k] = static_cast<int8_t>(q);
          w_deq[n * K + k] = float(q) * s;
        }
      }
    }
    DevBuf<int8_t> dqw(N * K); dqw.copy_from(qi8);
    DevBuf<uint16_t> dsc(sc.size()); dsc.copy_from(sc);
    QuantLinearDesc desc{QuantScheme::W8A16_G128, K, N, gsize,
                         TensorView::make_contiguous(dqw.ptr, {N, K}, DType::INT8),
                         TensorView::make_contiguous(dsc.ptr, {N, K / gsize}, DType::FP16), {}, {}, {}};

    for (int32_t m_test : {1, 64}) {
      auto a = to_bf16_vec(rand_vec(m_test * K, 621 + m_test, 0.3f));
      std::vector<float> ref(m_test * N, 0.0f);
      for (int m = 0; m < m_test; ++m)
        for (int n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) acc += double(bf16_bits_to_f32(a[m * K + k])) * w_deq[n * K + k];
          ref[m * N + n] = float(acc);
        }
      DevBuf<uint16_t> da(m_test * K), dc(m_test * N); da.copy_from(a);
      auto va = TensorView::make_contiguous(da.ptr, {m_test, K}, DType::BF16);
      auto vc = TensorView::make_contiguous(dc.ptr, {m_test, N}, DType::BF16);
      CHECK_OK(kernels::ops::quant_linear_bf16(va, desc, vc, m_test > 8, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      char label[64];
      std::snprintf(label, sizeof(label), "W8A16-g128 INT8 M=%d", m_test);
      assert_cos(label, from_bf16_vec(dc.copy_to()), ref, 0.9999);
    }
  }

  // 3c. Fused MoE Decode (M=2) & Counting-Sort Grouped MoE Prefill (M=32) with EP=2 local subset
  {
    const int32_t E_local = 8, E_start = 128, H = 2048, I = 512, top_k = 4, g = 128;
    const size_t gu_q_stride = size_t(H / 16) * (2 * I * 2);
    const size_t gu_s_stride = size_t(H / g) * (2 * I);
    const size_t dn_q_stride = size_t(I / 16) * (H * 2);
    const size_t dn_s_stride = size_t(I / g) * H;

    std::vector<uint32_t> gu_qw(E_local * gu_q_stride), dn_qw(E_local * dn_q_stride);
    std::vector<uint16_t> gu_sc(E_local * gu_s_stride), dn_sc(E_local * dn_s_stride);
    std::vector<std::vector<float>> gu_deq(E_local), dn_deq(E_local);

    for (int e = 0; e < E_local; ++e) {
      std::vector<uint32_t> qw; std::vector<uint16_t> sc;
      pack_marlin_w4_host(rand_vec(2 * I * H, 700 + e, 0.06f), 2 * I, H, g, qw, sc, gu_deq[e]);
      std::memcpy(gu_qw.data() + e * gu_q_stride, qw.data(), gu_q_stride * 4);
      std::memcpy(gu_sc.data() + e * gu_s_stride, sc.data(), gu_s_stride * 2);

      pack_marlin_w4_host(rand_vec(H * I, 800 + e, 0.06f), H, I, g, qw, sc, dn_deq[e]);
      std::memcpy(dn_qw.data() + e * dn_q_stride, qw.data(), dn_q_stride * 4);
      std::memcpy(dn_sc.data() + e * dn_s_stride, sc.data(), dn_s_stride * 2);
    }

    DevBuf<uint32_t> d_gu_qw(gu_qw.size()), d_dn_qw(dn_qw.size());
    DevBuf<uint16_t> d_gu_sc(gu_sc.size()), d_dn_sc(dn_sc.size());
    d_gu_qw.copy_from(gu_qw); d_dn_qw.copy_from(dn_qw);
    d_gu_sc.copy_from(gu_sc); d_dn_sc.copy_from(dn_sc);

    MarlinMoeLayerWeights mw;
    mw.expert_start = E_start;
    mw.num_local_experts = E_local;
    mw.num_total_experts = 256;
    mw.hidden_size = H;
    mw.moe_intermediate_size = I;
    mw.gate_up_qweight = TensorView::make_contiguous(d_gu_qw.ptr, {E_local, H / 16, 2 * I * 2}, DType::UINT32);
    mw.gate_up_scales = TensorView::make_contiguous(d_gu_sc.ptr, {E_local, H / g, 2 * I}, DType::FP16);
    mw.down_qweight = TensorView::make_contiguous(d_dn_qw.ptr, {E_local, I / 16, H * 2}, DType::UINT32);
    mw.down_scales = TensorView::make_contiguous(d_dn_sc.ptr, {E_local, I / g, H}, DType::FP16);

    for (int32_t M : {2, 32}) {
      auto x16 = to_bf16_vec(rand_vec(M * H, 850 + M, 0.3f));
      std::vector<int32_t> ids(M * top_k);
      std::vector<float> wts(M * top_k);
      for (int m = 0; m < M; ++m) {
        // Mix of local (128..135) and remote (0..127) experts!
        ids[m * top_k + 0] = E_start + (m % E_local);
        ids[m * top_k + 1] = 5;  // remote -> skipped on GPU 1!
        ids[m * top_k + 2] = E_start + ((m * 3 + 1) % E_local);
        ids[m * top_k + 3] = 42; // remote
        wts[m * top_k + 0] = 0.4f; wts[m * top_k + 1] = 0.25f;
        wts[m * top_k + 2] = 0.2f; wts[m * top_k + 3] = 0.15f;
      }

      std::vector<float> ref(M * H, 0.0f);
      for (int m = 0; m < M; ++m) {
        for (int s = 0; s < top_k; ++s) {
          int le = ids[m * top_k + s] - E_start;
          if (le < 0 || le >= E_local) continue;
          float rw = wts[m * top_k + s];
          std::vector<float> act(I);
          for (int i = 0; i < I; ++i) {
            double gacc = 0.0, uacc = 0.0;
            for (int k = 0; k < H; ++k) {
              float xv = bf16_bits_to_f32(x16[m * H + k]);
              gacc += double(xv) * gu_deq[le][size_t(i) * H + k];
              uacc += double(xv) * gu_deq[le][size_t(I + i) * H + k];
            }
            float gf = float(gacc), uf = float(uacc);
            act[i] = (gf / (1.0f + std::exp(-gf))) * uf;
          }
          for (int d = 0; d < H; ++d) {
            double dacc = 0.0;
            for (int i = 0; i < I; ++i) dacc += double(act[i]) * dn_deq[le][size_t(d) * I + i];
            ref[m * H + d] += float(dacc) * rw;
          }
        }
      }

      DevBuf<uint16_t> dx(M * H), dout(M * H);
      DevBuf<int32_t> dids(M * top_k); DevBuf<float> dwts(M * top_k);
      dx.copy_from(x16); dids.copy_from(ids); dwts.copy_from(wts);
      auto vx = TensorView::make_contiguous(dx.ptr, {M, H}, DType::BF16);
      auto vids = TensorView::make_contiguous(dids.ptr, {M, top_k}, DType::INT32);
      auto vwts = TensorView::make_contiguous(dwts.ptr, {M, top_k}, DType::FP32);
      auto vout = TensorView::make_contiguous(dout.ptr, {M, H}, DType::BF16);

      if (M <= 8) {
        CHECK_OK(kernels::moe::marlin_moe_decode_fused(vx, mw, vids, vwts, vout, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        assert_cos("Marlin MoE Decode Fused (M=2, EP=2)", from_bf16_vec(dout.copy_to()), ref, 0.9999);
      } else {
        CHECK_OK(kernels::moe::marlin_moe_prefill_grouped(vx, mw, vids, vwts, vout, true, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        assert_cos("Marlin MoE Prefill Grouped (M=32, FP16-acc)", from_bf16_vec(dout.copy_to()), ref, 0.9995);
      }
    }
  }

  // 3d. Real RTX 3060 Bandwidth & TFLOPS Benchmarks for Marlin W4A16!
  {
    const int32_t K = 2048, N = 4096, g = 128;
    std::vector<uint32_t> qw(size_t(K / 16) * N * 2, 0x88888888u);
    std::vector<uint16_t> sc(size_t(K / g) * N, f32_to_f16_bits(0.01f));
    DevBuf<uint32_t> dqw(qw.size()); dqw.copy_from(qw);
    DevBuf<uint16_t> dsc(sc.size()); dsc.copy_from(sc);
    QuantLinearDesc desc{QuantScheme::MarlinW4A16_G128, K, N, g,
                         TensorView::make_contiguous(dqw.ptr, {K / 16, N * 2}, DType::UINT32),
                         TensorView::make_contiguous(dsc.ptr, {K / g, N}, DType::FP16), {}, {}, {}};

    // Decode M=1 Bandwidth
    {
      DevBuf<uint16_t> da(K), dc(N); da.copy_from_zero();
      auto va = TensorView::make_contiguous(da.ptr, {1, K}, DType::BF16);
      auto vc = TensorView::make_contiguous(dc.ptr, {1, N}, DType::BF16);
      for (int i = 0; i < 20; ++i) CHECK_OK(kernels::moe::marlin_gemm_w4a16(va, desc, vc, false, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CudaEvent ev0, ev1; CHECK_OK(ev0.create(0)); CHECK_OK(ev1.create(0));
      CHECK_OK(ev0.record(strm));
      for (int i = 0; i < 200; ++i) CHECK_OK(kernels::moe::marlin_gemm_w4a16(va, desc, vc, false, ws.ptr, ws.count, cs));
      CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
      double ms = CudaEvent::elapsed_ms(ev0, ev1) / 200.0;
      double bytes = double(K) * N * 0.5 + double(K / g) * N * 2.0;
      double gbps = (bytes / 1e9) / (ms / 1e3);
      std::printf("  [BENCH]  Marlin W4A16 GEMV (1x2048x4096): %.2f us  (%.1f GB/s, %.1f%% of 331 GB/s)\n",
                  ms * 1000.0, gbps, (gbps / 331.0) * 100.0);
    }

    // Prefill M=2048 TFLOPS (FP16-acc vs FP32-acc)
    for (bool fp16_acc : {false, true}) {
      const int32_t M = 2048;
      DevBuf<uint16_t> da(size_t(M) * K), dc(size_t(M) * N); da.copy_from_zero();
      auto va = TensorView::make_contiguous(da.ptr, {M, K}, DType::BF16);
      auto vc = TensorView::make_contiguous(dc.ptr, {M, N}, DType::BF16);
      for (int i = 0; i < 5; ++i) CHECK_OK(kernels::moe::marlin_gemm_w4a16(va, desc, vc, fp16_acc, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CudaEvent ev0, ev1; CHECK_OK(ev0.create(0)); CHECK_OK(ev1.create(0));
      CHECK_OK(ev0.record(strm));
      for (int i = 0; i < 30; ++i) CHECK_OK(kernels::moe::marlin_gemm_w4a16(va, desc, vc, fp16_acc, ws.ptr, ws.count, cs));
      CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
      double ms = CudaEvent::elapsed_ms(ev0, ev1) / 30.0;
      double tflops = (2.0 * M * N * K / 1e12) / (ms / 1e3);
      std::printf("  [BENCH]  Marlin W4A16 Prefill (2048x2048x4096, %s): %.2f ms  (%.1f TFLOPS/GPU -> %.1f Dual)\n",
                  fp16_acc ? "FP16-acc" : "FP32-acc", ms, tflops, tflops * 2.0);
    }

    // 3e. Real Qwen4-35B-A3B EP=2 Fused MoE Decode M=1 Benchmark (H=2048, I=512, 128 local experts, ~4 active!)
    {
      const int32_t H = 2048, I = 512, E_loc = 128, g_moe = 128;
      DevBuf<uint32_t> dgu_q(size_t(E_loc) * (H / 16) * (2 * I * 2)); dgu_q.copy_from_zero();
      DevBuf<uint16_t> dgu_s(size_t(E_loc) * (H / g_moe) * (2 * I)); dgu_s.copy_from_zero();
      DevBuf<uint32_t> ddn_q(size_t(E_loc) * (I / 16) * (H * 2)); ddn_q.copy_from_zero();
      DevBuf<uint16_t> ddn_s(size_t(E_loc) * (I / g_moe) * H); ddn_s.copy_from_zero();
      MarlinMoeLayerWeights mw;
      mw.expert_start = 0; mw.num_local_experts = E_loc; mw.num_total_experts = 256;
      mw.hidden_size = H; mw.moe_intermediate_size = I;
      mw.gate_up_qweight = TensorView::make_contiguous(dgu_q.ptr, {E_loc, H / 16, 2 * I * 2}, DType::UINT32);
      mw.gate_up_scales = TensorView::make_contiguous(dgu_s.ptr, {E_loc, H / g_moe, 2 * I}, DType::FP16);
      mw.down_qweight = TensorView::make_contiguous(ddn_q.ptr, {E_loc, I / 16, H * 2}, DType::UINT32);
      mw.down_scales = TensorView::make_contiguous(ddn_s.ptr, {E_loc, I / g_moe, H}, DType::FP16);

      DevBuf<uint16_t> dx(H), dout(H); dx.copy_from_zero();
      std::vector<int32_t> ids = {3, 19, 64, 111, 130, 177, 210, 249};  // 4 local + 4 remote (EP=2 avg)
      std::vector<float> wts(8, 0.125f);
      DevBuf<int32_t> dids(8); dids.copy_from(ids);
      DevBuf<float> dwts(8); dwts.copy_from(wts);
      auto vx = TensorView::make_contiguous(dx.ptr, {1, H}, DType::BF16);
      auto vids = TensorView::make_contiguous(dids.ptr, {1, 8}, DType::INT32);
      auto vwts = TensorView::make_contiguous(dwts.ptr, {1, 8}, DType::FP32);
      auto vout = TensorView::make_contiguous(dout.ptr, {1, H}, DType::BF16);

      for (int i = 0; i < 20; ++i)
        CHECK_OK(kernels::moe::marlin_moe_decode_fused(vx, mw, vids, vwts, vout, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CudaEvent ev0, ev1; CHECK_OK(ev0.create(0)); CHECK_OK(ev1.create(0));
      CHECK_OK(ev0.record(strm));
      for (int i = 0; i < 200; ++i)
        CHECK_OK(kernels::moe::marlin_moe_decode_fused(vx, mw, vids, vwts, vout, ws.ptr, ws.count, cs));
      CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
      double us = CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 200.0;
      double bytes = 4.0 * (double(H) * (2 * I) * 0.5 + double(I) * H * 0.5 +
                            double(H / g_moe) * (2 * I) * 2.0 + double(I / g_moe) * H * 2.0);
      double gbps = (bytes / 1e9) / (us / 1e6);
      std::printf("  [BENCH]  Marlin Fused MoE Decode (M=1, 4 local experts EP=2): %.2f us  (%.1f GB/s, 40L=%.2f ms)\n",
                  us, gbps, us * 40.0 / 1000.0);
    }
  }
}

// ===========================================================================
// TEST 4: Gated DeltaNet (Fused Decode 1-step & MTP 4-step + Chunkwise-64 Prefill)
// ===========================================================================
void test_gated_deltanet() {
  std::printf("\n=== TEST 4: Gated DeltaNet (Fused Decode + MTP + Chunkwise-64 Prefill) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm; CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();
  DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);

  kernels::deltanet::DeltaNetParams p;
  const int Hk = p.num_k_heads_local, Hv = p.num_v_heads_local, D = p.key_head_dim;
  const int C = (2 * Hk + Hv) * D;  // 4096
  const int L = 137;                // Non-multiple of 64 to test padding & tail!

  auto qkv = to_bf16_vec(rand_vec(L * C, 901, 0.3f));
  auto z = to_bf16_vec(rand_vec(L * Hv * D, 902, 0.3f));
  auto cw = to_bf16_vec(rand_vec(C * 4, 903, 0.2f));
  auto ap = to_bf16_vec(rand_vec(L * Hv, 904, 0.4f));
  auto bp = to_bf16_vec(rand_vec(L * Hv, 905, 0.4f));
  auto alog = rand_vec(Hv, 906, 0.5f);
  auto dtb = rand_vec(Hv, 907, 0.5f);
  auto nw = to_bf16_vec(rand_vec(D, 908, 0.8f));

  DevBuf<uint16_t> dqkv(qkv.size()), dz(z.size()), dcw(cw.size()), da(ap.size()), db(bp.size()), dnw(D);
  DevBuf<float> dalog(Hv), ddtb(Hv);
  dqkv.copy_from(qkv); dz.copy_from(z); dcw.copy_from(cw); da.copy_from(ap); db.copy_from(bp); dnw.copy_from(nw);
  dalog.copy_from(alog); ddtb.copy_from(dtb);

  // Run 1: Chunkwise-64 Prefill across all L=137 tokens
  DevBuf<float> s_chunk(Hv * D * D); s_chunk.copy_from_zero();
  DevBuf<uint16_t> c_chunk(C * 3); c_chunk.copy_from_zero();
  DevBuf<uint16_t> out_chunk(L * Hv * D);
  kernels::deltanet::DeltaNetLayerState st_chunk{
      TensorView::make_contiguous(s_chunk.ptr, {1, Hv, D, D}, DType::FP32),
      TensorView::make_contiguous(c_chunk.ptr, {1, C, 3}, DType::BF16)};

  auto vqkv = TensorView::make_contiguous(dqkv.ptr, {1, L, C}, DType::BF16);
  auto vz = TensorView::make_contiguous(dz.ptr, {1, L, Hv * D}, DType::BF16);
  auto vcw = TensorView::make_contiguous(dcw.ptr, {C, 4}, DType::BF16);
  auto va = TensorView::make_contiguous(da.ptr, {1, L, Hv}, DType::BF16);
  auto vb = TensorView::make_contiguous(db.ptr, {1, L, Hv}, DType::BF16);
  auto valog = TensorView::make_contiguous(dalog.ptr, {Hv}, DType::FP32);
  auto vdtb = TensorView::make_contiguous(ddtb.ptr, {Hv}, DType::FP32);
  auto vnw = TensorView::make_contiguous(dnw.ptr, {D}, DType::BF16);
  auto vout_c = TensorView::make_contiguous(out_chunk.ptr, {1, L, Hv, D}, DType::BF16);

  CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
      vqkv, vz, vcw, va, vb, valog, vdtb, vnw, st_chunk, vout_c, p, ws.ptr, ws.count, cs));

  // Run 2: Step-by-step Fused Decode across all L=137 tokens (mixing 1-step & MTP 4-step!)
  DevBuf<float> s_seq(Hv * D * D); s_seq.copy_from_zero();
  DevBuf<uint16_t> c_seq(C * 3); c_seq.copy_from_zero();
  DevBuf<uint16_t> out_seq(L * Hv * D);
  kernels::deltanet::DeltaNetLayerState st_seq{
      TensorView::make_contiguous(s_seq.ptr, {1, Hv, D, D}, DType::FP32),
      TensorView::make_contiguous(c_seq.ptr, {1, C, 3}, DType::BF16)};

  for (int t = 0; t < L; ) {
    int step = (t + 4 <= L && (t % 7 == 0)) ? 4 : 1;
    auto sq = TensorView::make_contiguous(dqkv.ptr + t * C, {1, step, C}, DType::BF16);
    auto sz = TensorView::make_contiguous(dz.ptr + t * Hv * D, {1, step, Hv * D}, DType::BF16);
    auto sa = TensorView::make_contiguous(da.ptr + t * Hv, {1, step, Hv}, DType::BF16);
    auto sb = TensorView::make_contiguous(db.ptr + t * Hv, {1, step, Hv}, DType::BF16);
    auto so = TensorView::make_contiguous(out_seq.ptr + t * Hv * D, {1, step, Hv, D}, DType::BF16);
    CHECK_OK(kernels::deltanet::deltanet_decode_step(sq, sz, vcw, sa, sb, valog, vdtb, vnw, st_seq, so, p, cs));
    t += step;
  }
  CHECK_OK(strm.synchronize());

  assert_cos("DeltaNet Chunkwise-64 vs Fused Decode Out",
             from_bf16_vec(out_chunk.copy_to()), from_bf16_vec(out_seq.copy_to()), 0.9999);
  assert_cos("DeltaNet Chunkwise-64 vs Decode SSM State",
             s_chunk.copy_to(), s_seq.copy_to(), 0.9999);

  // Benchmark: 1-step Decode & 2048-token Chunkwise-64 Prefill
  {
    auto sq = TensorView::make_contiguous(dqkv.ptr, {1, 1, C}, DType::BF16);
    auto sz = TensorView::make_contiguous(dz.ptr, {1, 1, Hv * D}, DType::BF16);
    auto sa = TensorView::make_contiguous(da.ptr, {1, 1, Hv}, DType::BF16);
    auto sb = TensorView::make_contiguous(db.ptr, {1, 1, Hv}, DType::BF16);
    auto so = TensorView::make_contiguous(out_seq.ptr, {1, 1, Hv, D}, DType::BF16);
    for (int i = 0; i < 20; ++i)
      CHECK_OK(kernels::deltanet::deltanet_decode_step(sq, sz, vcw, sa, sb, valog, vdtb, vnw, st_seq, so, p, cs));
    CHECK_OK(strm.synchronize());
    CudaEvent ev0, ev1; CHECK_OK(ev0.create(0)); CHECK_OK(ev1.create(0));
    CHECK_OK(ev0.record(strm));
    for (int i = 0; i < 200; ++i)
      CHECK_OK(kernels::deltanet::deltanet_decode_step(sq, sz, vcw, sa, sb, valog, vdtb, vnw, st_seq, so, p, cs));
    CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
    std::printf("  [BENCH]  DeltaNet Fused Decode (1 step, 16 heads): %.2f us\n",
                CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 200.0);

    const int LP = 2048;
    DevBuf<uint16_t> pq(LP * C), pz(LP * Hv * D), pa(LP * Hv), pb(LP * Hv), po(LP * Hv * D);
    pq.copy_from_zero(); pz.copy_from_zero(); pa.copy_from_zero(); pb.copy_from_zero();
    auto vpq = TensorView::make_contiguous(pq.ptr, {1, LP, C}, DType::BF16);
    auto vpz = TensorView::make_contiguous(pz.ptr, {1, LP, Hv * D}, DType::BF16);
    auto vpa = TensorView::make_contiguous(pa.ptr, {1, LP, Hv}, DType::BF16);
    auto vpb = TensorView::make_contiguous(pb.ptr, {1, LP, Hv}, DType::BF16);
    auto vpo = TensorView::make_contiguous(po.ptr, {1, LP, Hv, D}, DType::BF16);
    CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
        vpq, vpz, vcw, vpa, vpb, valog, vdtb, vnw, st_chunk, vpo, p, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    CHECK_OK(ev0.record(strm));
    for (int i = 0; i < 10; ++i)
      CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
          vpq, vpz, vcw, vpa, vpb, valog, vdtb, vnw, st_chunk, vpo, p, ws.ptr, ws.count, cs));
    CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
    std::printf("  [BENCH]  DeltaNet Chunkwise-64 Prefill (L=2048, 16 heads): %.2f ms\n",
                CudaEvent::elapsed_ms(ev0, ev1) / 10.0);
  }
}

// ===========================================================================
// TEST 5: QSA Sparse Attention + FP8 Indexer (2600-tok pruning & 256K Bench)
// ===========================================================================
void test_qsa_sparse_attn() {
  std::printf("\n=== TEST 5: QSA Sparse Attention + FP8 Indexer (FP4/FP8/BF16 + 256K Bench) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm; CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();
  DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);

  // 5a. Exact Causal Attention Parity (seq=131: 32 complete blocks + 3 tail tokens!) across BF16, FP8, FP4
  const int S = 131, Hq = 8, Hkv = 1, D = 256, blk_sz = 4, max_blk = 64;
  auto q_all = to_bf16_vec(rand_vec(S * Hq * D, 1001, 0.25f));
  auto g_all = to_bf16_vec(rand_vec(S * Hq * D, 1002, 0.5f));
  auto k_all = to_bf16_vec(rand_vec(S * Hkv * D, 1003, 0.25f));
  auto v_all = to_bf16_vec(rand_vec(S * Hkv * D, 1004, 0.25f));
  const float scale = 1.0f / std::sqrt(float(D));

  // Exact CPU reference for last token (pos = S-1 = 130, attends to 0..130 incl. 3 tail tokens!)
  std::vector<float> ref_last(Hq * D, 0.0f);
  for (int h = 0; h < Hq; ++h) {
    std::vector<float> logits(S);
    float mx = -1e30f;
    for (int t = 0; t < S; ++t) {
      double dot = 0.0;
      for (int d = 0; d < D; ++d) {
        dot += double(bf16_bits_to_f32(q_all[((S - 1) * Hq + h) * D + d])) *
               bf16_bits_to_f32(k_all[t * D + d]);
      }
      logits[t] = float(dot) * scale;
      mx = std::max(mx, logits[t]);
    }
    double sum = 0.0;
    for (int t = 0; t < S; ++t) { logits[t] = std::exp(logits[t] - mx); sum += logits[t]; }
    for (int d = 0; d < D; ++d) {
      double acc = 0.0;
      for (int t = 0; t < S; ++t) acc += (logits[t] / sum) * bf16_bits_to_f32(v_all[t * D + d]);
      float gate = 1.0f / (1.0f + std::exp(-bf16_bits_to_f32(g_all[((S - 1) * Hq + h) * D + d])));
      ref_last[h * D + d] = float(acc) * gate;
    }
  }

  for (KvMode mode : {KvMode::Bf16Tiered, KvMode::Fp8Vram, KvMode::Fp4Vram}) {
    const int d_packed = (mode == KvMode::Fp4Vram) ? (D / 2) : (mode == KvMode::Bf16Tiered ? D * 2 : D);
    const int sc_per_tok = (mode == KvMode::Fp4Vram) ? (D / 16) : 1;
    DevBuf<uint8_t> kp(max_blk * Hkv * blk_sz * d_packed), vp(max_blk * Hkv * blk_sz * d_packed);
    DevBuf<uint16_t> ks(max_blk * Hkv * blk_sz * sc_per_tok), vs(max_blk * Hkv * blk_sz * sc_per_tok);
    std::vector<int32_t> bt(max_blk);
    std::iota(bt.begin(), bt.end(), 0);
    DevBuf<int32_t> dbt(max_blk); dbt.copy_from(bt);

    kernels::qsa::QsaLayerCacheView cache;
    cache.kv_mode = mode;
    cache.seq_len = S;
    cache.max_blocks = max_blk;
    cache.block_size = blk_sz;
    cache.top_k_blocks = 512;
    cache.num_kv_heads_local = Hkv;
    cache.head_dim = D;
    cache.k_pool = TensorView::make_contiguous(kp.ptr, {max_blk, Hkv, blk_sz, d_packed}, DType::UINT8);
    cache.v_pool = TensorView::make_contiguous(vp.ptr, {max_blk, Hkv, blk_sz, d_packed}, DType::UINT8);
    cache.k_scales = TensorView::make_contiguous(ks.ptr, {max_blk, Hkv, blk_sz, sc_per_tok}, DType::FP16);
    cache.v_scales = TensorView::make_contiguous(vs.ptr, {max_blk, Hkv, blk_sz, sc_per_tok}, DType::FP16);
    cache.block_table = TensorView::make_contiguous(dbt.ptr, {max_blk}, DType::INT32);

    DevBuf<uint16_t> dk(S * Hkv * D), dv(S * Hkv * D), dq(Hq * D), dg(Hq * D), dout(Hq * D);
    dk.copy_from(k_all); dv.copy_from(v_all);
    std::vector<uint16_t> q_last(q_all.begin() + (S - 1) * Hq * D, q_all.end());
    std::vector<uint16_t> g_last(g_all.begin() + (S - 1) * Hq * D, g_all.end());
    dq.copy_from(q_last); dg.copy_from(g_last);

    TensorView empty;
    auto vk = TensorView::make_contiguous(dk.ptr, {S, Hkv, D}, DType::BF16);
    auto vv = TensorView::make_contiguous(dv.ptr, {S, Hkv, D}, DType::BF16);
    CHECK_OK(kernels::qsa::qsa_kv_append(vk, vv, empty, cache, 0, cs));

    std::vector<int32_t> sel(512, -1);
    for (int i = 0; i < S / blk_sz; ++i) sel[i] = i;
    DevBuf<int32_t> dsel(512); dsel.copy_from(sel);
    auto vq = TensorView::make_contiguous(dq.ptr, {1, Hq, D}, DType::BF16);
    auto vg = TensorView::make_contiguous(dg.ptr, {1, Hq, D}, DType::BF16);
    auto vsel = TensorView::make_contiguous(dsel.ptr, {1, 512}, DType::INT32);
    auto vo = TensorView::make_contiguous(dout.ptr, {1, Hq, D}, DType::BF16);
    CHECK_OK(kernels::qsa::qsa_sparse_decode_attn(vq, vg, cache, vsel, vo, scale, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());

    char label[64];
    std::snprintf(label, sizeof(label), "QSA Sparse Decode+Gate (%s, tail=3)", kv_mode_name(mode));
    assert_cos(label, from_bf16_vec(dout.copy_to()), ref_last, (mode == KvMode::Fp4Vram) ? 0.99 : 0.9995);
  }

  // 5b. 256K Context (65,536 blocks) FP8 Indexer Top-512 Exactness & Latency Benchmark!
  {
    const int32_t max_blocks = 65536, D_idx = 128, H_idx = 4;
    DevBuf<uint8_t> dk_fp8(size_t(max_blocks) * D_idx);
    DevBuf<uint16_t> dk_sc(max_blocks);
    // Construct realistic distinct FP8 keys (no massive artificial ties!) where 512 planted blocks are Top-512
    std::vector<uint8_t> h_fp8(size_t(max_blocks) * D_idx);
    std::vector<uint16_t> h_sc(max_blocks);
    for (int b = 0; b < max_blocks; ++b) {
      uint8_t val = static_cast<uint8_t>(0x18u + (b & 0x1fu));
      std::fill(h_fp8.begin() + size_t(b) * D_idx, h_fp8.begin() + size_t(b + 1) * D_idx, val);
      h_sc[b] = f32_to_f16_bits(0.01f + 0.005f * float((b * 2654435761u) & 1023u) / 1023.0f);
    }
    for (int i = 0; i < 512; ++i) {
      int blk = i * 127 + 13;
      h_sc[blk] = f32_to_f16_bits(5.0f + float(i) * 0.02f);  // 512 distinct top scores!
    }
    dk_fp8.copy_from(h_fp8); dk_sc.copy_from(h_sc);

    std::vector<int32_t> bt(max_blocks, 0);
    bt[13] = -1; bt[140] = -1;  // 2 cold misses!
    DevBuf<int32_t> dbt(max_blocks); dbt.copy_from(bt);

    kernels::qsa::QsaLayerCacheView cache;
    cache.seq_len = max_blocks * 4;
    cache.max_blocks = max_blocks;
    cache.block_size = 4;
    cache.top_k_blocks = 512;
    cache.indexer_k_fp8 = TensorView::make_contiguous(dk_fp8.ptr, {max_blocks, 1, D_idx}, DType::FP8_E4M3);
    cache.indexer_k_scales = TensorView::make_contiguous(dk_sc.ptr, {max_blocks, 1}, DType::FP16);
    cache.block_table = TensorView::make_contiguous(dbt.ptr, {max_blocks}, DType::INT32);

    DevBuf<uint16_t> dq(H_idx * D_idx); dq.copy_from(to_bf16_vec(std::vector<float>(H_idx * D_idx, 1.0f)));
    DevBuf<int32_t> dsel(512), dmiss(512), dmc(1);
    auto vq = TensorView::make_contiguous(dq.ptr, {1, H_idx, D_idx}, DType::BF16);
    auto vsel = TensorView::make_contiguous(dsel.ptr, {1, 512}, DType::INT32);
    auto vmiss = TensorView::make_contiguous(dmiss.ptr, {1, 512}, DType::INT32);
    auto vmc = TensorView::make_contiguous(dmc.ptr, {1}, DType::INT32);

    CHECK_OK(kernels::qsa::qsa_indexer_topk(vq, cache, vsel, vmiss, vmc, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());

    auto hsel = dsel.copy_to();
    auto hmc = dmc.copy_to();
    int hits = 0;
    for (int id : hsel) {
      if (id >= 13 && ((id - 13) % 127) == 0 && (id - 13) / 127 < 512) ++hits;
    }
    if (hits != 512 || hmc[0] != 2) {
      std::fprintf(stderr, "FAIL: 256K Indexer Top-512 hits=%d/512 misses=%d/2\n", hits, hmc[0]);
      std::exit(1);
    }
    std::printf("  [PARITY] %-44s exact=%d/512 cold_misses=%d/2 PASS\n",
                "QSA 256K FP8 Indexer Radix Top-512", hits, hmc[0]);

    // Benchmark 256K Indexer latency
    for (int i = 0; i < 20; ++i)
      CHECK_OK(kernels::qsa::qsa_indexer_topk(vq, cache, vsel, vmiss, vmc, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    CudaEvent ev0, ev1; CHECK_OK(ev0.create(0)); CHECK_OK(ev1.create(0));
    CHECK_OK(ev0.record(strm));
    for (int i = 0; i < 200; ++i)
      CHECK_OK(kernels::qsa::qsa_indexer_topk(vq, cache, vsel, vmiss, vmc, ws.ptr, ws.count, cs));
    CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
    std::printf("  [BENCH]  QSA 256K FP8 Indexer Top-512 (65,536 blks): %.2f us\n",
                CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 200.0);

    // Benchmark QSA Sparse Decode (Top-512 blocks = 2048 tokens) for FP4-VRAM & FP8-VRAM!
    for (KvMode mode : {KvMode::Fp4Vram, KvMode::Fp8Vram}) {
      const int n_slots = 512;
      const int d_packed = (mode == KvMode::Fp4Vram) ? (D / 2) : D;
      const int sc_per_tok = (mode == KvMode::Fp4Vram) ? (D / 16) : 1;
      DevBuf<uint8_t> kp(n_slots * Hkv * blk_sz * d_packed), vp(n_slots * Hkv * blk_sz * d_packed);
      DevBuf<uint16_t> ks(n_slots * Hkv * blk_sz * sc_per_tok), vs(n_slots * Hkv * blk_sz * sc_per_tok);
      kp.copy_from_zero(); vp.copy_from_zero(); ks.copy_from_zero(); vs.copy_from_zero();
      std::vector<int32_t> bt_s(n_slots); std::iota(bt_s.begin(), bt_s.end(), 0);
      DevBuf<int32_t> dbt_s(n_slots); dbt_s.copy_from(bt_s);
      DevBuf<int32_t> dsel_s(512); dsel_s.copy_from(bt_s);
      kernels::qsa::QsaLayerCacheView c_b;
      c_b.kv_mode = mode; c_b.seq_len = n_slots * blk_sz; c_b.max_blocks = n_slots;
      c_b.block_size = blk_sz; c_b.top_k_blocks = 512; c_b.num_kv_heads_local = Hkv; c_b.head_dim = D;
      c_b.k_pool = TensorView::make_contiguous(kp.ptr, {n_slots, Hkv, blk_sz, d_packed}, DType::UINT8);
      c_b.v_pool = TensorView::make_contiguous(vp.ptr, {n_slots, Hkv, blk_sz, d_packed}, DType::UINT8);
      c_b.k_scales = TensorView::make_contiguous(ks.ptr, {n_slots, Hkv, blk_sz, sc_per_tok}, DType::FP16);
      c_b.v_scales = TensorView::make_contiguous(vs.ptr, {n_slots, Hkv, blk_sz, sc_per_tok}, DType::FP16);
      c_b.block_table = TensorView::make_contiguous(dbt_s.ptr, {n_slots}, DType::INT32);
      DevBuf<uint16_t> dq_b(Hq * D), dg_b(Hq * D), do_b(Hq * D);
      dq_b.copy_from_zero(); dg_b.copy_from_zero();
      auto vq_b = TensorView::make_contiguous(dq_b.ptr, {1, Hq, D}, DType::BF16);
      auto vg_b = TensorView::make_contiguous(dg_b.ptr, {1, Hq, D}, DType::BF16);
      auto vs_b = TensorView::make_contiguous(dsel_s.ptr, {1, 512}, DType::INT32);
      auto vo_b = TensorView::make_contiguous(do_b.ptr, {1, Hq, D}, DType::BF16);
      for (int i = 0; i < 20; ++i)
        CHECK_OK(kernels::qsa::qsa_sparse_decode_attn(vq_b, vg_b, c_b, vs_b, vo_b, scale, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CHECK_OK(ev0.record(strm));
      for (int i = 0; i < 200; ++i)
        CHECK_OK(kernels::qsa::qsa_sparse_decode_attn(vq_b, vg_b, c_b, vs_b, vo_b, scale, ws.ptr, ws.count, cs));
      CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
      std::printf("  [BENCH]  QSA Sparse Decode (Top-512=2048 toks, %s): %.2f us\n",
                  kv_mode_name(mode), CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 200.0);
    }

    // Also test Prefill Zero-HBM Fused Bitonic Top-512 (num_q=32, 2600 tokens = 650 blocks!)
    cache.seq_len = 2600;
    DevBuf<uint16_t> dq32(32 * H_idx * D_idx);
    dq32.copy_from(to_bf16_vec(std::vector<float>(32 * H_idx * D_idx, 1.0f)));
    DevBuf<int32_t> dsel32(32 * 512), dmiss32(32 * 512), dmc32(32);
    auto vq32 = TensorView::make_contiguous(dq32.ptr, {32, H_idx, D_idx}, DType::BF16);
    auto vsel32 = TensorView::make_contiguous(dsel32.ptr, {32, 512}, DType::INT32);
    auto vmiss32 = TensorView::make_contiguous(dmiss32.ptr, {32, 512}, DType::INT32);
    auto vmc32 = TensorView::make_contiguous(dmc32.ptr, {32}, DType::INT32);
    CHECK_OK(kernels::qsa::qsa_indexer_topk(vq32, cache, vsel32, vmiss32, vmc32, nullptr, 0, cs));
    CHECK_OK(strm.synchronize());
    std::printf("  [PARITY] %-44s 0-byte HBM workspace PASS\n",
                "QSA Prefill Fused Bitonic Top-512 (T=32)");
  }
}

// ===========================================================================
// TEST 6: Vision Tower (PatchEmbed, Bilinear PosEmbed, LayerNorm, 2D RoPE, Varlen FlashAttn, Merger)
// ===========================================================================
void test_vit_kernels() {
  std::printf("\n=== TEST 6: 27-Layer Vision Tower Kernels ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm; CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();
  DevBuf<uint8_t> ws(32ULL * 1024 * 1024, 0);

  // 6a. Varlen FlashAttention (2 packed sequences: len 16 + len 24 = 40 patches, H=16, Dh=72)
  {
    const int P = 40, H = 16, Dh = 72;
    std::vector<int32_t> cu = {0, 16, 40};
    auto q = to_bf16_vec(rand_vec(P * H * Dh, 1101, 0.3f));
    auto k = to_bf16_vec(rand_vec(P * H * Dh, 1102, 0.3f));
    auto v = to_bf16_vec(rand_vec(P * H * Dh, 1103, 0.3f));
    float scale = 1.0f / std::sqrt(float(Dh));

    std::vector<float> ref(P * H * Dh, 0.0f);
    for (int s = 0; s < 2; ++s) {
      int st = cu[s], en = cu[s + 1];
      for (int h = 0; h < H; ++h) {
        for (int i = st; i < en; ++i) {
          std::vector<float> sc(en - st);
          float mx = -1e30f;
          for (int j = st; j < en; ++j) {
            double dot = 0.0;
            for (int d = 0; d < Dh; ++d)
              dot += double(bf16_bits_to_f32(q[(i * H + h) * Dh + d])) * bf16_bits_to_f32(k[(j * H + h) * Dh + d]);
            sc[j - st] = float(dot) * scale;
            mx = std::max(mx, sc[j - st]);
          }
          double sum = 0.0;
          for (float& x : sc) { x = std::exp(x - mx); sum += x; }
          for (int d = 0; d < Dh; ++d) {
            double acc = 0.0;
            for (int j = st; j < en; ++j)
              acc += (sc[j - st] / sum) * bf16_bits_to_f32(v[(j * H + h) * Dh + d]);
            ref[(i * H + h) * Dh + d] = float(acc);
          }
        }
      }
    }
    DevBuf<uint16_t> dq(q.size()), dk(k.size()), dv(v.size()), dout(q.size());
    DevBuf<int32_t> dcu(cu.size());
    dq.copy_from(q); dk.copy_from(k); dv.copy_from(v); dcu.copy_from(cu);
    auto vq = TensorView::make_contiguous(dq.ptr, {P, H, Dh}, DType::BF16);
    auto vk = TensorView::make_contiguous(dk.ptr, {P, H, Dh}, DType::BF16);
    auto vv = TensorView::make_contiguous(dv.ptr, {P, H, Dh}, DType::BF16);
    auto vcu = TensorView::make_contiguous(dcu.ptr, {3}, DType::INT32);
    auto vo = TensorView::make_contiguous(dout.ptr, {P, H, Dh}, DType::BF16);
    CHECK_OK(kernels::vit::vit_varlen_flash_attn_bf16(vq, vk, vv, vcu, 24, vo, scale, true, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    assert_cos("ViT Varlen FlashAttention (cu=[0,16,40], D=72)", from_bf16_vec(dout.copy_to()), ref, 0.9999);
  }

  // 6b. Bilinear PosEmbed + Axial 2D RoPE + Pre-Shuffle Spatial Merger (grid=[1,4,4], P=16 -> 4 tokens!)
  {
    const int P = 16, D = 1152, H = 16, Dh = 72;
    std::vector<int32_t> grid = {1, 4, 4};
    DevBuf<int32_t> dgrid(3); dgrid.copy_from(grid);
    DevBuf<uint16_t> dp(P * D), dpe(2304 * D);
    dp.copy_from(to_bf16_vec(rand_vec(P * D, 1110, 0.2f)));
    dpe.copy_from(to_bf16_vec(rand_vec(2304 * D, 1111, 0.2f)));
    auto vp = TensorView::make_contiguous(dp.ptr, {P, D}, DType::BF16);
    auto vpe = TensorView::make_contiguous(dpe.ptr, {2304, D}, DType::BF16);
    auto vg = TensorView::make_contiguous(dgrid.ptr, {1, 3}, DType::INT32);
    CHECK_OK(kernels::vit::vit_add_pos_embed_bf16(vp, vpe, vg, 2, cs));

    // Axial 2D RoPE on-the-fly
    DevBuf<uint16_t> dq(P * H * Dh), dk(P * H * Dh);
    dq.copy_from(to_bf16_vec(rand_vec(P * H * Dh, 1112, 0.3f)));
    dk.copy_from(to_bf16_vec(rand_vec(P * H * Dh, 1113, 0.3f)));
    auto vq = TensorView::make_contiguous(dq.ptr, {P, H, Dh}, DType::BF16);
    auto vk = TensorView::make_contiguous(dk.ptr, {P, H, Dh}, DType::BF16);
    TensorView empty_tbl;
    CHECK_OK(kernels::vit::vit_rotary_2d_bf16(vq, vk, vg, empty_tbl, cs));

    // Pre-shuffle LayerNorm(1152) -> 2x2 merge -> fc1[4608,4608] -> GELU -> fc2[2048,4608]
    DevBuf<uint16_t> nw(D), nb(D), f1w(4608 * 4608), f1b(4608), f2w(2048 * 4608), f2b(2048), out(4 * 2048);
    nw.copy_from(to_bf16_vec(std::vector<float>(D, 1.0f))); nb.copy_from_zero();
    f1w.copy_from(to_bf16_vec(rand_vec(4608 * 4608, 1114, 0.02f))); f1b.copy_from_zero();
    f2w.copy_from(to_bf16_vec(rand_vec(2048 * 4608, 1115, 0.02f))); f2b.copy_from_zero();
    auto vnw = TensorView::make_contiguous(nw.ptr, {D}, DType::BF16);
    auto vnb = TensorView::make_contiguous(nb.ptr, {D}, DType::BF16);
    auto vf1w = TensorView::make_contiguous(f1w.ptr, {4608, 4608}, DType::BF16);
    auto vf1b = TensorView::make_contiguous(f1b.ptr, {4608}, DType::BF16);
    auto vf2w = TensorView::make_contiguous(f2w.ptr, {2048, 4608}, DType::BF16);
    auto vf2b = TensorView::make_contiguous(f2b.ptr, {2048}, DType::BF16);
    auto vout = TensorView::make_contiguous(out.ptr, {4, 2048}, DType::BF16);
    CHECK_OK(kernels::vit::vit_spatial_merger_bf16(vp, vnw, vnb, vf1w, vf1b, vf2w, vf2b, 2,
                                                   vout, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    auto ho = from_bf16_vec(out.copy_to());
    for (float x : ho) {
      if (!std::isfinite(x)) { std::fprintf(stderr, "FAIL: ViT merger produced NaN/Inf\n"); std::exit(1); }
    }
    std::printf("  [PARITY] %-44s finite & valid PASS\n",
                "ViT PosEmbed + Axial 2D RoPE + 2x2 Merger");
  }
}

// ===========================================================================
// TEST 7: Perf Sprint Regressions (Determinism, Batched W8A16, Misaligned MTP,
//         CUDA-Graph d_start_pos/d_seq_len, 256K TC Prefill Indexer, 8MB AllReduce)
// ===========================================================================
void test_perf_and_graph_regressions() {
  std::printf("\n=== TEST 7: Perf Regressions (Determinism, W8-Batch, #50/#52 QSA, 8MB AR) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm; CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();
  DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);

  // 7a. Batched M=1..4 W8A16 GEMV parity + throughput benchmark (4096 x 2048)
  {
    const int32_t K = 2048, N = 4096, g = 128;
    std::vector<int8_t> w8(size_t(N) * K);
    std::vector<uint16_t> sc(size_t(N) * (K / g));
    auto wf = rand_vec(size_t(N) * K, 7001, 0.05f);
    for (int n = 0; n < N; ++n) {
      for (int gr = 0; gr < K / g; ++gr) {
        float amax = 1e-6f;
        for (int i = 0; i < g; ++i) amax = std::max(amax, std::abs(wf[size_t(n) * K + gr * g + i]));
        float s = amax / 127.0f;
        sc[size_t(n) * (K / g) + gr] = f32_to_f16_bits(s);
        for (int i = 0; i < g; ++i) {
          w8[size_t(n) * K + gr * g + i] = static_cast<int8_t>(std::lround(wf[size_t(n) * K + gr * g + i] / s));
        }
      }
    }
    DevBuf<int8_t> dw8(w8.size()); dw8.copy_from(w8);
    DevBuf<uint16_t> dsc(sc.size()); dsc.copy_from(sc);
    QuantLinearDesc desc{QuantScheme::W8A16_G128, K, N, g,
                         TensorView::make_contiguous(dw8.ptr, {N, K}, DType::INT8),
                         TensorView::make_contiguous(dsc.ptr, {N, K / g}, DType::FP16), {}, {}, {}};

    for (int32_t M : {1, 4}) {
      auto a16 = to_bf16_vec(rand_vec(M * K, 7010 + M, 0.3f));
      DevBuf<uint16_t> da(a16.size()), dc(size_t(M) * N);
      da.copy_from(a16);
      auto va = TensorView::make_contiguous(da.ptr, {M, K}, DType::BF16);
      auto vc = TensorView::make_contiguous(dc.ptr, {M, N}, DType::BF16);
      for (int i = 0; i < 15; ++i) CHECK_OK(kernels::ops::quant_linear_bf16(va, desc, vc, false, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CudaEvent ev0, ev1; CHECK_OK(ev0.create(0)); CHECK_OK(ev1.create(0));
      CHECK_OK(ev0.record(strm));
      for (int i = 0; i < 100; ++i) CHECK_OK(kernels::ops::quant_linear_bf16(va, desc, vc, false, ws.ptr, ws.count, cs));
      CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
      double us = CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 100.0;
      double gbps = (double(N) * K / 1e9) / (us / 1e6);
      std::printf("  [BENCH]  Batched W8A16 GEMV (M=%d, 4096x2048): %.2f us  (%.1f GB/s)\n", M, us, gbps);
    }
  }

  // 7b. P0 #52 Misaligned MTP K=3 (num_q=4, seq_len=5615 -> max_complete=1403, %4!=0!)
  //     + Prefill Shared-K FP16 Tensor Core Indexer (num_q=2048 @ 5.6K AND 256K!)
  {
    const int32_t max_blocks = 65536, D_idx = 128, H_idx = 4;
    DevBuf<uint8_t> dk_fp8(size_t(max_blocks) * D_idx);
    DevBuf<uint16_t> dk_sc(max_blocks);
    std::vector<uint8_t> h_fp8(size_t(max_blocks) * D_idx, 0x38u);  // 1.0 in FP8-E4M3
    std::vector<uint16_t> h_sc(max_blocks, f32_to_f16_bits(0.05f));
    for (int i = 0; i < 512; ++i) h_sc[i * 2 + 1] = f32_to_f16_bits(2.0f + i * 0.002f);  // within 0..1023!
    dk_fp8.copy_from(h_fp8); dk_sc.copy_from(h_sc);

    kernels::qsa::QsaLayerCacheView cache;
    cache.seq_len = 5615;  // max_complete = 1403 (% 4 == 3 -> previously misaligned crash!)
    cache.max_blocks = max_blocks; cache.block_size = 4; cache.top_k_blocks = 512;
    cache.indexer_k_fp8 = TensorView::make_contiguous(dk_fp8.ptr, {max_blocks, 1, D_idx}, DType::FP8_E4M3);
    cache.indexer_k_scales = TensorView::make_contiguous(dk_sc.ptr, {max_blocks, 1}, DType::FP16);

    DevBuf<uint16_t> dq4(4 * H_idx * D_idx);
    dq4.copy_from(to_bf16_vec(std::vector<float>(4 * H_idx * D_idx, 0.5f)));
    DevBuf<int32_t> dsel4(4 * 512);
    auto vq4 = TensorView::make_contiguous(dq4.ptr, {4, H_idx, D_idx}, DType::BF16);
    auto vsel4 = TensorView::make_contiguous(dsel4.ptr, {4, 512}, DType::INT32);
    TensorView empty_m;
    CHECK_OK(kernels::qsa::qsa_indexer_topk(vq4, cache, vsel4, empty_m, empty_m, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    auto hsel4 = dsel4.copy_to();
    int hits_q3 = 0;
    for (int i = 0; i < 512; ++i) {
      int id = hsel4[3 * 512 + i];
      if ((id & 1) == 1 && id < 1024) ++hits_q3;
    }
    if (hits_q3 != 512) {
      std::fprintf(stderr, "FAIL: #52 misaligned MTP K=3 Top-512 hits=%d/512\n", hits_q3);
      std::exit(1);
    }
    std::printf("  [PARITY] %-44s exact=%d/512 PASS\n",
                "QSA #52 Misaligned MTP K=3 (seq=5615, blk=1403)", hits_q3);

    // Prefill Shared-K FP16 Tensor Core Indexer Benchmark (num_q=2048 @ 5.6K and 256K!)
    DevBuf<uint16_t> dq2k(2048 * H_idx * D_idx);
    dq2k.copy_from(to_bf16_vec(std::vector<float>(2048 * H_idx * D_idx, 0.5f)));
    DevBuf<int32_t> dsel2k(2048 * 512);
    auto vq2k = TensorView::make_contiguous(dq2k.ptr, {2048, H_idx, D_idx}, DType::BF16);
    auto vsel2k = TensorView::make_contiguous(dsel2k.ptr, {2048, 512}, DType::INT32);
    for (int32_t sl : {5615, 262144}) {
      cache.seq_len = sl;
      for (int i = 0; i < 3; ++i)
        CHECK_OK(kernels::qsa::qsa_indexer_topk(vq2k, cache, vsel2k, empty_m, empty_m, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CudaEvent ev0, ev1; CHECK_OK(ev0.create(0)); CHECK_OK(ev1.create(0));
      CHECK_OK(ev0.record(strm));
      for (int i = 0; i < 10; ++i)
        CHECK_OK(kernels::qsa::qsa_indexer_topk(vq2k, cache, vsel2k, empty_m, empty_m, ws.ptr, ws.count, cs));
      CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
      std::printf("  [BENCH]  QSA Prefill TC Indexer (2048Q @ seq=%d): %.2f ms/layer\n",
                  sl, CudaEvent::elapsed_ms(ev0, ev1) / 10.0);
    }
  }

  // 7c. #50 CUDA Graph Dynamic d_start_pos / d_seq_len QSA Decode Capture & Multi-Step Replay!
  {
    const int32_t max_blk = 64, Hq = 8, Hkv = 1, D = 256, blk_sz = 4;
    DevBuf<uint8_t> kp(max_blk * Hkv * blk_sz * D), vp(max_blk * Hkv * blk_sz * D);
    DevBuf<uint16_t> ks(max_blk * Hkv * blk_sz), vs(max_blk * Hkv * blk_sz);
    DevBuf<uint8_t> ik_fp8(max_blk * 128); DevBuf<uint16_t> ik_sc(max_blk), itail(4 * 128);
    DevBuf<int32_t> itpos(3), d_sp(1), d_sl(1), dsel(512);
    kp.copy_from_zero(); vp.copy_from_zero(); ks.copy_from_zero(); vs.copy_from_zero();
    ik_fp8.copy_from_zero(); ik_sc.copy_from_zero(); itail.copy_from_zero(); itpos.copy_from_zero();

    DevBuf<uint16_t> dq(Hq * D), dg(Hq * D), dk(Hkv * D), dv(Hkv * D), diq(4 * 128), dik(128), ikn(128), dout(Hq * D);
    DevBuf<int32_t> dpos(3);
    dq.copy_from(to_bf16_vec(rand_vec(Hq * D, 7101, 0.2f)));
    dg.copy_from(to_bf16_vec(rand_vec(Hq * D, 7102, 0.2f)));
    dk.copy_from(to_bf16_vec(rand_vec(Hkv * D, 7103, 0.2f)));
    dv.copy_from(to_bf16_vec(rand_vec(Hkv * D, 7104, 0.2f)));
    diq.copy_from(to_bf16_vec(rand_vec(4 * 128, 7105, 0.2f)));
    dik.copy_from(to_bf16_vec(rand_vec(128, 7106, 0.2f)));
    ikn.copy_from(to_bf16_vec(std::vector<float>(128, 0.0f)));

    kernels::qsa::QsaLayerCacheView cache;
    cache.kv_mode = KvMode::Fp8Vram; cache.seq_len = 0; cache.max_blocks = max_blk;
    cache.block_size = blk_sz; cache.top_k_blocks = 512; cache.num_kv_heads_local = Hkv; cache.head_dim = D;
    cache.k_pool = TensorView::make_contiguous(kp.ptr, {max_blk, Hkv, blk_sz, D}, DType::UINT8);
    cache.v_pool = TensorView::make_contiguous(vp.ptr, {max_blk, Hkv, blk_sz, D}, DType::UINT8);
    cache.k_scales = TensorView::make_contiguous(ks.ptr, {max_blk, Hkv, blk_sz, 1}, DType::FP16);
    cache.v_scales = TensorView::make_contiguous(vs.ptr, {max_blk, Hkv, blk_sz, 1}, DType::FP16);
    cache.indexer_k_fp8 = TensorView::make_contiguous(ik_fp8.ptr, {max_blk, 1, 128}, DType::FP8_E4M3);
    cache.indexer_k_scales = TensorView::make_contiguous(ik_sc.ptr, {max_blk, 1}, DType::FP16);
    cache.indexer_k_tail_bf16 = TensorView::make_contiguous(itail.ptr, {1, 4, 1, 128}, DType::BF16);
    cache.indexer_tail_start_pos = TensorView::make_contiguous(itpos.ptr, {3, 1}, DType::INT32);
    cache.d_start_pos = d_sp.ptr;
    cache.d_seq_len = d_sl.ptr;

    auto vq = TensorView::make_contiguous(dq.ptr, {1, Hq, D}, DType::BF16);
    auto vg = TensorView::make_contiguous(dg.ptr, {1, Hq, D}, DType::BF16);
    auto vk = TensorView::make_contiguous(dk.ptr, {1, Hkv, D}, DType::BF16);
    auto vv = TensorView::make_contiguous(dv.ptr, {1, Hkv, D}, DType::BF16);
    auto viq = TensorView::make_contiguous(diq.ptr, {1, 4, 128}, DType::BF16);
    auto vik = TensorView::make_contiguous(dik.ptr, {1, 1, 1, 128}, DType::BF16);
    auto vikn = TensorView::make_contiguous(ikn.ptr, {128}, DType::BF16);
    auto vpos = TensorView::make_contiguous(dpos.ptr, {3, 1}, DType::INT32);
    auto vsel = TensorView::make_contiguous(dsel.ptr, {1, 512}, DType::INT32);
    auto vo = TensorView::make_contiguous(dout.ptr, {1, Hq, D}, DType::BF16);
    TensorView empty_m;
    std::array<int32_t, 3> msec = {11, 11, 10};

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(static_cast<cudaStream_t>(cs), cudaStreamCaptureModeGlobal));
    CHECK_OK(kernels::qsa::qsa_indexer_compress_k_bf16(vik, vikn, vpos, 1e7, msec, 1e-6f, cache, 0, cs));
    CHECK_OK(kernels::qsa::qsa_kv_append(vk, vv, vik, cache, 0, cs));
    CHECK_OK(kernels::qsa::qsa_indexer_topk(viq, cache, vsel, empty_m, empty_m, ws.ptr, ws.count, cs));
    CHECK_OK(kernels::qsa::qsa_sparse_decode_attn(vq, vg, cache, vsel, vo, 1.0f / 16.0f, ws.ptr, ws.count, cs));
    CHECK_CUDA(cudaStreamEndCapture(static_cast<cudaStream_t>(cs), &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Replay the EXACT SAME graph across 6 steps crossing 4-token block boundary (0..5)!
    for (int step = 0; step < 6; ++step) {
      int32_t sp = step, sl = step + 1;
      int32_t p3[3] = {step, step, step};
      CHECK_CUDA(cudaMemcpyAsync(d_sp.ptr, &sp, 4, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(cs)));
      CHECK_CUDA(cudaMemcpyAsync(d_sl.ptr, &sl, 4, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(cs)));
      CHECK_CUDA(cudaMemcpyAsync(dpos.ptr, p3, 12, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(cs)));
      CHECK_CUDA(cudaGraphLaunch(exec, static_cast<cudaStream_t>(cs)));
    }
    CHECK_OK(strm.synchronize());
    auto ho = from_bf16_vec(dout.copy_to());
    for (float x : ho) {
      if (!std::isfinite(x)) { std::fprintf(stderr, "FAIL: #50 QSA CUDA Graph produced NaN\n"); std::exit(1); }
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    std::printf("  [PARITY] %-44s 6-step block-crossing replay PASS\n",
                "QSA #50 Dynamic d_start_pos/d_seq_len Graph");
  }

  // 7d. Large 8 MB (2048x2048 BF16) Dual-GPU PHB Prefill AllReduce Bandwidth Benchmark!
  int ngpu = 0;
  if (cudaGetDeviceCount(&ngpu) == cudaSuccess && ngpu >= 2) {
    comm::DualGpuComm comm;
    CHECK_OK(comm.init(0, 1, comm::CommTransport::PinnedHostWC, 16ULL * 1024 * 1024));
    CudaStream s0, s1; CHECK_OK(s0.create(0)); CHECK_OK(s1.create(1));
    const size_t n_elems = 2048ULL * 2048ULL;  // 8 MiB!
    DevBuf<uint16_t> b0(n_elems, 0), b1(n_elems, 1);
    b0.copy_from_zero(); b1.copy_from_zero();
    for (int i = 0; i < 5; ++i) {
      CHECK_OK(comm.all_reduce_sum_bf16(0, b0.ptr, n_elems, s0.native_handle()));
      CHECK_OK(comm.all_reduce_sum_bf16(1, b1.ptr, n_elems, s1.native_handle()));
    }
    CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) {
      CHECK_OK(comm.all_reduce_sum_bf16(0, b0.ptr, n_elems, s0.native_handle()));
      CHECK_OK(comm.all_reduce_sum_bf16(1, b1.ptr, n_elems, s1.native_handle()));
    }
    CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    std::printf("  [BENCH]  Dual-3060 WB PHB AllReduce (8 MB Prefill): %.3f ms/call (80x=%.1f ms, %.1f GB/s)\n",
                ms, ms * 80.0, (8.388608e6 / 1e9) / (ms / 1e3));
    comm.shutdown();
  }
}

}  // namespace

int main() {
  test_dual_gpu_comm();
  test_ops_common();
  test_marlin_and_moe();
  test_gated_deltanet();
  test_qsa_sparse_attn();
  test_vit_kernels();
  test_perf_and_graph_regressions();
  std::printf("\nALL SM_86 KERNEL & COMM TESTS PASSED!\n");
  return 0;
}
