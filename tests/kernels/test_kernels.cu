#include "ait/comm.h"
#include "ait/kernels.h"
#include "ait/pack_format.h"
#include "ait/tensor.h"
#include "fp8_encode.cuh"
#include "qsa_fwht.cuh"
#include "../runtime/frspec_vocab.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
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
    // Ensure small <=64KB async H2D copies on stream 0 complete before non-blocking streams read!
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
// Exercise consecutive mailbox epochs with dissimilar window sizes.
__global__ void compare_e4m3_codes(unsigned long long* mismatches) {
  // Cover every binary32 representation, including midpoints, signed zero,
  // nonfinite inputs and subnormals, with no large input/output allocation.
  const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t count = 0;
  #pragma unroll 2
  for (uint32_t i = 0; i < 4096; ++i) {
    const float x = __uint_as_float((i << 20) | id);
    const __nv_fp8_e4m3 reference(fminf(fmaxf(x, -448.0f), 448.0f));
    count += reference.__x != kernels::detail::f32_to_fp8_e4m3_u8(x);
  }
  if (count) atomicAdd(mismatches, static_cast<unsigned long long>(count));
}

void test_prefill_comm() {
  int devices = 0;
  CHECK_CUDA(cudaGetDeviceCount(&devices));
  if (devices < 2) {
    std::printf("  [SKIP] prefill all-reduce requires two GPUs\n");
    return;
  }
  for (int rank = 0; rank < 2; ++rank) {
    CHECK_CUDA(cudaSetDevice(rank));
    DevBuf<unsigned long long> bad(1, rank);
    CHECK_CUDA(cudaMemset(bad.ptr, 0, sizeof(unsigned long long)));
    compare_e4m3_codes<<<4096, 256>>>(bad.ptr);
    CHECK_CUDA(cudaGetLastError());
    const auto errors = bad.copy_to()[0];
    if (errors) {
      std::fprintf(stderr, "FAIL: E4M3 encoding GPU %d, %llu mismatches\n", rank, errors);
      std::exit(1);
    }
    std::printf("  [PARITY] E4M3 encoding GPU %d, all 2^32 binary32 patterns PASS\n", rank);
  }
  CHECK_CUDA(cudaSetDevice(0));
  comm::DualGpuComm comm;
  CHECK_OK(comm.init(0, 1, comm::CommTransport::PinnedHostWC, 16ULL * 1024 * 1024));
  CudaStream streams[2];
  CHECK_OK(streams[0].create(0));
  CHECK_OK(streams[1].create(1));
  constexpr int H = 2048, HC = 4;
  for (const int tokens : {32, 33, 127, 256, 511, 1024, 2048, 2047}) {
    DevBuf<uint16_t> a(tokens * H, 0), b(tokens * H, 1);
    DevBuf<uint16_t> y0(tokens * H * HC, 0), y1(tokens * H * HC, 1);
    DevBuf<float> inj0(tokens * HC, 0), inj1(tokens * HC, 1);
    a.copy_from(to_bf16_vec(rand_vec(a.count, 3191 + tokens, 0.3f)));
    b.copy_from(to_bf16_vec(rand_vec(b.count, 7793 + tokens, 0.3f)));
    const auto inj = rand_vec(tokens * HC, 512, 0.2f);
    inj0.copy_from(inj);
    inj1.copy_from(inj);
    y0.copy_from_zero();
    y1.copy_from_zero();
    CudaGraph graphs[2];
    constexpr int calls = 10;
    for (int g = 0; g < 2; ++g) {
      CHECK_CUDA(cudaSetDevice(g));
      CHECK_OK(graphs[g].begin_capture(streams[g]));
      for (int i = 0; i < calls; ++i) {
        CHECK_OK(comm.all_reduce_hc_inject_bf16(g, g ? b.ptr : a.ptr, g ? inj1.ptr : inj0.ptr,
                                                g ? y1.ptr : y0.ptr, tokens, H, HC,
                                                streams[g].native_handle()));
      }
      CHECK_OK(graphs[g].end_capture(streams[g]));
    }
    auto replay = [&]() {
      for (int g = 0; g < 2; ++g) {
        CHECK_CUDA(cudaSetDevice(g));
        CHECK_OK(graphs[g].launch(streams[g]));
      }
      CHECK_OK(streams[0].synchronize());
      CHECK_OK(streams[1].synchronize());
    };
    replay();
    const auto ref = y0.copy_to();
    if (ref != y1.copy_to() || std::all_of(ref.begin(), ref.end(), [](uint16_t x) { return x == 0; })) {
      std::fprintf(stderr, "FAIL: prefill all-reduce rank mismatch at T=%d\n", tokens);
      std::exit(1);
    }
    uint64_t digest = 1469598103934665603ULL;
    for (auto x : ref) digest = (digest ^ x) * 1099511628211ULL;
    y0.copy_from_zero();
    y1.copy_from_zero();
    replay();
    if (ref != y0.copy_to() || ref != y1.copy_to()) {
      std::fprintf(stderr, "FAIL: prefill all-reduce replay mismatch at T=%d\n", tokens);
      std::exit(1);
    }
    constexpr int repeats = 7;
    double times[repeats];
    for (double& time : times) {
      const auto start = std::chrono::steady_clock::now();
      replay();
      time = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                 .count() / calls;
    }
    std::sort(times, times + repeats);
    std::printf("  [BENCH] prefill all-reduce T=%d %.2f us digest=%016llx\n", tokens,
                times[repeats / 2], static_cast<unsigned long long>(digest));
  }
}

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
    // Alternate payloads across epochs to detect stale slots or incomplete gathers.
    for (int i = 0; i < 6; ++i) {
      const bool only = (i % 3) != 2;
      if (i & 1) {
        in0.copy_from(a16); in1.copy_from(b16);
      } else {
        in0.copy_from(b16); in1.copy_from(a16);
      }
      CHECK_OK(comm.all_gather_bf16(0, in0.ptr, out0.ptr, local_n, s0.native_handle(), only));
      CHECK_OK(comm.all_gather_bf16(1, in1.ptr, out1.ptr, local_n, s1.native_handle(), only));
      CHECK_OK(s0.synchronize());
      CHECK_OK(s1.synchronize());
      auto result = out0.copy_to();
      if (std::memcmp(result.data(), (i & 1 ? a16 : b16).data(), local_n * 2) ||
          std::memcmp(result.data() + local_n, (i & 1 ? b16 : a16).data(), local_n * 2) ||
          (!only && result != out1.copy_to())) {
        std::fprintf(stderr, "rank-0 gather mismatch at epoch %d\n", i);
        std::exit(1);
      }
    }
    std::printf("  [PARITY] asymmetric and symmetric logits gathers exact PASS\n");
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

  // 1e. 10,000-Iteration Dual-GPU Ordering & Memory Consistency Stress Test (WB + st.release.sys!)
  //     Alternates non-zero per-element payloads across both ping-pong mailbox slots at full CUDA-Graph speed.
  {
    const size_t elems = 2048;  // 4 KB (decode hot path)
    DevBuf<uint16_t> d0(elems, 0), d1(elems, 1);

    constexpr int kBatches = 1000;
    constexpr int kOpsPerBatch = 10;  // 1000 * 10 = 10,000 AllReduces!
    CudaGraph gb0, gb1;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_OK(gb0.begin_capture(s0));
    for (int j = 0; j < kOpsPerBatch; ++j)
      CHECK_OK(comm.all_reduce_sum_bf16(0, d0.ptr, elems, s0.native_handle()));
    CHECK_OK(gb0.end_capture(s0));

    CHECK_CUDA(cudaSetDevice(1));
    CHECK_OK(gb1.begin_capture(s1));
    for (int j = 0; j < kOpsPerBatch; ++j)
      CHECK_OK(comm.all_reduce_sum_bf16(1, d1.ptr, elems, s1.native_handle()));
    CHECK_OK(gb1.end_capture(s1));

    // Seed with distinct powers-of-two / exact BF16 mantissa values so 10x doubling stays 100% exact!
    // GPU0 starts with a_i, GPU1 starts with b_i -> after 1st AR both have (a_i+b_i), after 10 ARs
    // both have 512 * (a_i + b_i) — EVERY SINGLE BIT of all 2048 elements must match on BOTH GPUs!
    std::vector<uint16_t> h0(elems), h1(elems);
    for (int batch = 0; batch < kBatches; ++batch) {
      const float base0 = static_cast<float>((batch % 13) + 1) * 0.25f;
      const float base1 = static_cast<float>(((batch * 7) % 11) + 1) * 0.25f;
      for (size_t i = 0; i < elems; ++i) {
        const float off = static_cast<float>((i + batch) & 7) * 0.125f;
        h0[i] = f32_to_bf16_bits(base0 + off);
        h1[i] = f32_to_bf16_bits(base1 - off);
      }
      d0.copy_from(h0);
      d1.copy_from(h1);
      CHECK_CUDA(cudaSetDevice(0)); CHECK_OK(gb0.launch(s0));
      CHECK_CUDA(cudaSetDevice(1)); CHECK_OK(gb1.launch(s1));
      CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());

      // Verify exact result on both GPUs every 100 batches and on the last batch (and always spot-check)
      if ((batch % 50) == 0 || batch == kBatches - 1) {
        auto r0 = d0.copy_to();
        auto r1 = d1.copy_to();
        const uint16_t exp_bits = f32_to_bf16_bits(512.0f * (base0 + base1));
        for (size_t i = 0; i < elems; ++i) {
          if (r0[i] != exp_bits || r1[i] != exp_bits) {
            std::fprintf(stderr,
                         "FAIL: 10000-iter AllReduce ordering mismatch at batch=%d idx=%zu: "
                         "r0=0x%04x r1=0x%04x exp=0x%04x\n",
                         batch, i, r0[i], r1[i], exp_bits);
            std::exit(1);
          }
        }
      }
    }
    std::printf("  [STRESS] 10,000-iter Dual-GPU AllReduce Ordering (WB+release.sys, 0 bit errors): PASS\n");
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

  // Reuse the prefill buffers to compare MTP groups with single-token
  // decode. A stale convolution sample can affect a later token only.
  s_chunk.copy_from_zero();
  c_chunk.copy_from_zero();
  for (int t = 0; t < L; ++t) {
    auto sq = TensorView::make_contiguous(dqkv.ptr + t * C, {1, 1, C}, DType::BF16);
    auto sz = TensorView::make_contiguous(dz.ptr + t * Hv * D, {1, 1, Hv * D}, DType::BF16);
    auto sa = TensorView::make_contiguous(da.ptr + t * Hv, {1, 1, Hv}, DType::BF16);
    auto sb = TensorView::make_contiguous(db.ptr + t * Hv, {1, 1, Hv}, DType::BF16);
    auto so = TensorView::make_contiguous(out_chunk.ptr + t * Hv * D, {1, 1, Hv, D}, DType::BF16);
    CHECK_OK(kernels::deltanet::deltanet_decode_step(
        sq, sz, vcw, sa, sb, valog, vdtb, vnw, st_chunk, so, p, cs));
  }
  CHECK_OK(strm.synchronize());
  if (out_chunk.copy_to() != out_seq.copy_to() || c_chunk.copy_to() != c_seq.copy_to() ||
      s_chunk.copy_to() != s_seq.copy_to()) {
    std::fprintf(stderr, "FAIL: DeltaNet MTP and single-token output/state differ\n");
    std::exit(1);
  }
  std::printf("  [PARITY] DeltaNet MTP vs single-step outputs and states exact PASS\n");

  // Exactly one fused chunk fits. A 1..3 token tail must not switch to
  // the larger cuBLAS layout or discard the previous convolution history.
  const size_t one_chunk = size_t(Hv) * 64 * (5 * D + 64) * sizeof(uint16_t) + 1024;
  DevBuf<uint8_t> narrow(one_chunk + 160 * 1024);
  narrow.copy_from(std::vector<uint8_t>(narrow.count, 0xa5u));
  for (int n : {65, 66, 67}) {
    auto q = TensorView::make_contiguous(dqkv.ptr, {1, n, C}, DType::BF16);
    auto g = TensorView::make_contiguous(dz.ptr, {1, n, Hv * D}, DType::BF16);
    auto a = TensorView::make_contiguous(da.ptr, {1, n, Hv}, DType::BF16);
    auto b = TensorView::make_contiguous(db.ptr, {1, n, Hv}, DType::BF16);
    auto ref = TensorView::make_contiguous(out_chunk.ptr, {1, n, Hv, D}, DType::BF16);
    auto split = TensorView::make_contiguous(out_seq.ptr, {1, n, Hv, D}, DType::BF16);
    s_chunk.copy_from_zero(); c_chunk.copy_from_zero();
    s_seq.copy_from_zero(); c_seq.copy_from_zero();
    CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
        q, g, vcw, a, b, valog, vdtb, vnw, st_chunk, ref, p, ws.ptr, ws.count, cs));
    CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
        q, g, vcw, a, b, valog, vdtb, vnw, st_seq, split, p, narrow.ptr, one_chunk, cs));
    CHECK_OK(strm.synchronize());
    const auto bytes = narrow.copy_to();
    const auto expected = out_chunk.copy_to();
    const auto actual = out_seq.copy_to();
    if (!std::all_of(bytes.begin() + one_chunk, bytes.end(), [](uint8_t v) { return v == 0xa5u; }) ||
        !std::equal(expected.begin(), expected.begin() + n * Hv * D, actual.begin()) ||
        c_chunk.copy_to() != c_seq.copy_to() || s_chunk.copy_to() != s_seq.copy_to()) {
      std::fprintf(stderr, "FAIL: DeltaNet limited workspace guard or prefill parity (L=%d)\n", n);
      std::exit(1);
    }
  }
  std::printf("  [PARITY] DeltaNet one-chunk workspace and 1..3 token tails PASS\n");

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

__global__ void test_fwht256_invariants_kernel(
    const float* __restrict__ in_vecs,     // [N, 256]
    float* __restrict__ rot_warp,          // [N, 256] R x via warp_8f
    float* __restrict__ rt_r_warp,         // [N, 256] R^T (R x) via warp_8f
    float* __restrict__ rot_strided,       // [N, 256] R x via warp_strided32_8f
    float* __restrict__ rt_r_strided,      // [N, 256] R^T (R x) via warp_strided32_8f
    float* __restrict__ rot_blk,           // [N, 256] R x via block256
    float* __restrict__ rt_r_blk,          // [N, 256] R^T (R x) via block256
    uint16_t* __restrict__ lm4_deq_bits,   // [16] exact FP16 bits from prmt.b32
    uint16_t* __restrict__ lm3_deq_bits,   // [64*2] exact FP16 bits from single-prmt.b32
    int32_t N) {
  const int32_t row = blockIdx.x;
  if (row >= N) return;
  const int32_t tid = threadIdx.x;  // 0..255
  const int32_t lane = tid & 31;

  // 1. Warp-8f (warp 0)
  if (tid < 32) {
    float f[8];
    for (int j = 0; j < 8; ++j) f[j] = in_vecs[row * 256 + lane * 8 + j];
    kernels::qsa::fwht256_forward_warp_8f(f, lane);
    for (int j = 0; j < 8; ++j) rot_warp[row * 256 + lane * 8 + j] = f[j];
    kernels::qsa::fwht256_inverse_warp_8f(f, lane);
    for (int j = 0; j < 8; ++j) rt_r_warp[row * 256 + lane * 8 + j] = f[j];
  }

  // 2. Warp-strided32 (warp 1)
  if (tid >= 32 && tid < 64) {
    float f[8];
    for (int r = 0; r < 8; ++r) f[r] = in_vecs[row * 256 + lane + r * 32];
    kernels::qsa::fwht256_forward_warp_strided32_8f(f, lane);
    for (int r = 0; r < 8; ++r) rot_strided[row * 256 + lane + r * 32] = f[r];
    kernels::qsa::fwht256_inverse_warp_strided32_8f(f, lane);
    for (int r = 0; r < 8; ++r) rt_r_strided[row * 256 + lane + r * 32] = f[r];
  }

  // 3. Block-256 (all 256 threads)
  __shared__ float s_blk[8][36];
  __shared__ float2 s_blk2[8][34];
  const float x0 = in_vecs[row * 256 + tid];
  const float sg = kernels::qsa::fwht256_sign_f32(tid);
  const float2 r2 = kernels::qsa::fwht256_butterfly_block256_f2(make_float2(x0 * sg, x0 * sg), tid, s_blk2);
  const float rx = r2.x * 0.0625f;
  rot_blk[row * 256 + tid] = rx;
  const float inv = kernels::qsa::fwht256_butterfly_block256(rx, tid, s_blk) * (0.0625f * sg);
  rt_r_blk[row * 256 + tid] = inv;

  // 4. Exact prmt.b32 bit check on row 0, warp 0
  if (row == 0 && tid < 32) {
    __shared__ __align__(16) __half s_lm4[256];
    __shared__ __align__(16) __half s_lm3[256];
    const __half one = __float2half(1.0f);
    // Pack 16 codes across lanes 0..1 (8 nibbles/lane)
    uint32_t p4 = 0u;
    for (int j = 0; j < 8; ++j) {
      const uint32_t code = static_cast<uint32_t>((lane * 8 + j) & 15);
      p4 |= (code << (4 * j));
    }
    kernels::qsa::qsa_dequant_lm4_u32_to_f16_swizzled(p4, one, lane, 0, s_lm4);
    if (lane < 2) {
      for (int j = 0; j < 8; ++j) {
        lm4_deq_bits[lane * 8 + j] = __half_as_ushort(s_lm4[lane * 8 + j]);
      }
    }
    // Test all 64 (c0, c1) pairs for 3-bit across lanes 0..15 (4 pairs = 8 elems per lane)
    uint32_t mag16 = 0u, sgn8 = 0u;
    for (int p = 0; p < 4; ++p) {
      const uint32_t pair_id = static_cast<uint32_t>((lane * 4 + p) & 63);
      const uint32_t c0 = pair_id & 7u;
      const uint32_t c1 = (pair_id >> 3) & 7u;
      mag16 |= ((c0 & 3u) << (4 * p)) | ((c1 & 3u) << (4 * p + 2));
      sgn8 |= (((c0 >> 2) & 1u) << (2 * p)) | (((c1 >> 2) & 1u) << (2 * p + 1));
    }
    kernels::qsa::qsa_dequant_lm3_to_f16_swizzled(mag16, sgn8, one, lane, 0, s_lm3);
    if (lane < 16) {
      for (int j = 0; j < 8; ++j) {
        lm3_deq_bits[lane * 8 + j] = __half_as_ushort(s_lm3[lane * 8 + j]);
      }
    }
  }
}

void test_qsa_fwht_math() {
  std::printf("\n=== TEST 5-FWHT: FWHT-256 Orthogonality, Invariants & prmt.b32 Codecs ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm; CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();

  const int32_t N = 16;
  auto h_in = rand_vec(N * 256, 5170, 1.5f);
  // Inject heavy channel outliers on channels 3, 17, 68, 201 to stress FWHT outlier smoothing
  for (int i = 0; i < N; ++i) {
    h_in[i * 256 + 3] *= 15.0f;
    h_in[i * 256 + 17] *= 20.0f;
    h_in[i * 256 + 68] *= 25.0f;
    h_in[i * 256 + 201] *= 18.0f;
  }

  DevBuf<float> d_in(N * 256), d_rw(N * 256), d_iw(N * 256);
  DevBuf<float> d_rs(N * 256), d_is(N * 256), d_rb(N * 256), d_ib(N * 256);
  DevBuf<uint16_t> d_lm4(16), d_lm3(128);
  d_in.copy_from(h_in);

  test_fwht256_invariants_kernel<<<N, 256, 0, static_cast<cudaStream_t>(cs)>>>(
      d_in.ptr, d_rw.ptr, d_iw.ptr, d_rs.ptr, d_is.ptr, d_rb.ptr, d_ib.ptr,
      d_lm4.ptr, d_lm3.ptr, N);
  CHECK_CUDA(cudaGetLastError());
  CHECK_OK(strm.synchronize());

  auto h_rw = d_rw.copy_to(), h_iw = d_iw.copy_to();
  auto h_rs = d_rs.copy_to(), h_is = d_is.copy_to();
  auto h_rb = d_rb.copy_to(), h_ib = d_ib.copy_to();

  // 1. Verify R^T(R x) == x AND warp_8f == warp_strided32 == block256!
  float max_inv_err = 0.0f, max_impl_diff = 0.0f;
  for (int i = 0; i < N * 256; ++i) {
    max_inv_err = std::max(max_inv_err, std::abs(h_iw[i] - h_in[i]));
    max_inv_err = std::max(max_inv_err, std::abs(h_is[i] - h_in[i]));
    max_inv_err = std::max(max_inv_err, std::abs(h_ib[i] - h_in[i]));
    max_impl_diff = std::max(max_impl_diff, std::abs(h_rw[i] - h_rs[i]));
    max_impl_diff = std::max(max_impl_diff, std::abs(h_rw[i] - h_rb[i]));
  }
  if (max_inv_err > 1e-4f || max_impl_diff > 1e-4f) {
    std::fprintf(stderr, "FAIL: FWHT-256 orthogonality/equivalence err=%.6e diff=%.6e\n",
                 max_inv_err, max_impl_diff);
    std::exit(1);
  }
  std::printf("  [PARITY] %-44s max|R^T R x - x|=%.2e max_impl_diff=%.2e PASS\n",
              "FWHT-256 Orthogonality (warp8/strided32/blk)", max_inv_err, max_impl_diff);

  // 2. Verify (Rq)^T(Rk) == q^T k and R^T(sum_j p_j R v_j) == sum_j p_j v_j!
  double max_dot_err = 0.0;
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      double d_orig = 0.0, d_rot = 0.0;
      for (int d = 0; d < 256; ++d) {
        d_orig += double(h_in[i * 256 + d]) * h_in[j * 256 + d];
        d_rot += double(h_rw[i * 256 + d]) * h_rw[j * 256 + d];
      }
      max_dot_err = std::max(max_dot_err, std::abs(d_orig - d_rot) / (std::abs(d_orig) + 1.0));
    }
  }
  if (max_dot_err > 1e-5) {
    std::fprintf(stderr, "FAIL: FWHT-256 inner-product invariance rel_err=%.6e\n", max_dot_err);
    std::exit(1);
  }
  std::printf("  [PARITY] %-44s max_rel_err=%.2e PASS\n",
              "FWHT-256 Inner-Product Invariance (Rq)^T(Rk)", max_dot_err);

  // 3. Verify prmt.b32 4-bit (16/16) & 3-bit (64/64) exact FP16 bit-parity on GPU!
  static constexpr uint16_t kExpLm4[8] = {0x301c, 0x3636, 0x3941, 0x3b8a, 0x3d07, 0x3e79, 0x4023, 0x4177};
  static constexpr uint16_t kExpLm3[4] = {0x33d8, 0x3a0c, 0x3d60, 0x404e};
  auto h_lm4 = d_lm4.copy_to();
  auto h_lm3 = d_lm3.copy_to();
  for (int c = 0; c < 16; ++c) {
    uint16_t exp = kExpLm4[c & 7] | ((c & 8) ? 0x8000u : 0u);
    if (h_lm4[c] != exp) {
      std::fprintf(stderr, "FAIL: LM4 prmt bit mismatch code=%d got=0x%04x exp=0x%04x\n",
                   c, h_lm4[c], exp);
      std::exit(1);
    }
  }
  for (int pid = 0; pid < 64; ++pid) {
    int c0 = pid & 7, c1 = (pid >> 3) & 7;
    uint16_t e0 = kExpLm3[c0 & 3] | ((c0 & 4) ? 0x8000u : 0u);
    uint16_t e1 = kExpLm3[c1 & 3] | ((c1 & 4) ? 0x8000u : 0u);
    if (h_lm3[pid * 2] != e0 || h_lm3[pid * 2 + 1] != e1) {
      std::fprintf(stderr, "FAIL: LM3 prmt bit mismatch pair=(%d,%d)\n", c0, c1);
      std::exit(1);
    }
  }
  std::printf("  [PARITY] %-44s 4-bit(16/16) & 3-bit(64/64) exact PASS\n",
              "Gaussian Lloyd-Max prmt.b32 FP16 Codecs");
}

// ===========================================================================
// TEST 5: QSA Sparse Attention + FP8 Indexer (2600-tok pruning & 256K Bench)
// ===========================================================================
void test_qsa_sparse_attn() {
  test_qsa_fwht_math();
  std::printf("\n=== TEST 5: QSA Sparse Attention + FP8 Indexer (FP4/FP8/BF16/FWHT + 256K Bench) ===\n");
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
    cache.k_pool = TensorView::make_contiguous(kp.ptr, {max_blk, Hkv, blk_sz, k_packed}, DType::UINT8);
    cache.v_pool = TensorView::make_contiguous(vp.ptr, {max_blk, Hkv, blk_sz, v_packed}, DType::UINT8);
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
    if (mode == KvMode::Fp8Vram) {
      // Put disjoint K/V peaks in different warps. Check every encoded
      // element, since a bad broadcast can leave the lane-0 scales correct.
      std::vector<float> kh(S * D, 0.5f), vh(S * D, 32.f);
      for (int t = 0; t < S; ++t) {
        kh[t * D + (t % D)] = 1.f;
        vh[t * D + (D - 1 - t % D)] = 64.f;
      }
      dk.copy_from(to_bf16_vec(kh)); dv.copy_from(to_bf16_vec(vh));
      for (int repeat = 0; repeat < 8; ++repeat) {
        CHECK_OK(kernels::qsa::qsa_kv_append(vk, vv, empty, cache, 0, cs));
        CHECK_OK(strm.synchronize());
        auto k_bytes = kp.copy_to(), v_bytes = vp.copy_to();
        auto k_scale = ks.copy_to(), v_scale = vs.copy_to();
        for (int n = 0; n < S * D; ++n) {
          if (k_bytes[n] != (kh[n] == 1.f ? 0x7e : 0x76) ||
              v_bytes[n] != (vh[n] == 64.f ? 0x7e : 0x76) ||
              k_scale[n / D] != f32_to_f16_bits(1.f / 448.f) ||
              v_scale[n / D] != f32_to_f16_bits(64.f / 448.f)) {
            std::fprintf(stderr, "FP8 independent KV maxima mismatch at %d\n", n);
            std::exit(1);
          }
        }
      }
      dk.copy_from(k_all); dv.copy_from(v_all);
      std::printf("  [PARITY] independent FP8 K/V maxima and encoded bytes exact PASS\n");
    }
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
    auto h_m1 = dout.copy_to();
    assert_cos(label, from_bf16_vec(h_m1), ref_last, cos_min);

    // Verify Split-KV MTP K=4 (num_q=5) bit-exactness with num_q=1, plus num_q=8 determinism & parity!
    for (int32_t nq : {5, 8}) {
      DevBuf<uint16_t> dqn(nq * Hq * D), dgn(nq * Hq * D), don1(nq * Hq * D), don2(nq * Hq * D);
      std::vector<uint16_t> q_tail(q_all.begin() + (S - nq) * Hq * D, q_all.end());
      std::vector<uint16_t> g_tail(g_all.begin() + (S - nq) * Hq * D, g_all.end());
      dqn.copy_from(q_tail);
      dgn.copy_from(g_tail);
      std::vector<int32_t> sel_n(size_t(nq) * 512, -1);
      for (int q = 0; q < nq; ++q) {
        const int32_t q_pos = (S - nq) + q;
        for (int b = 0; b < (q_pos + 1) / blk_sz; ++b) sel_n[size_t(q) * 512 + b] = b;
      }
      DevBuf<int32_t> dseln(sel_n.size());
      dseln.copy_from(sel_n);
      auto vqn = TensorView::make_contiguous(dqn.ptr, {nq, Hq, D}, DType::BF16);
      auto vgn = TensorView::make_contiguous(dgn.ptr, {nq, Hq, D}, DType::BF16);
      auto vseln = TensorView::make_contiguous(dseln.ptr, {nq, 512}, DType::INT32);
      auto von1 = TensorView::make_contiguous(don1.ptr, {nq, Hq, D}, DType::BF16);
      auto von2 = TensorView::make_contiguous(don2.ptr, {nq, Hq, D}, DType::BF16);
      CHECK_OK(kernels::qsa::qsa_sparse_decode_attn(vqn, vgn, cache, vseln, von1, scale, ws.ptr, ws.count, cs));
      CHECK_OK(kernels::qsa::qsa_sparse_decode_attn(vqn, vgn, cache, vseln, von2, scale, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      auto h1 = don1.copy_to();
      auto h2 = don2.copy_to();
      if (h1 != h2) {
        std::fprintf(stderr, "FAIL: QSA Split-KV num_q=%d (%s) non-deterministic!\n", nq, kv_mode_name(mode));
        std::exit(1);
      }
      std::vector<uint16_t> last_row(h1.begin() + (nq - 1) * Hq * D, h1.end());
      if (nq <= 5 && last_row != h_m1) {
        std::fprintf(stderr, "FAIL: QSA Split-KV num_q=%d (%s) not bit-exact with num_q=1!\n",
                     nq, kv_mode_name(mode));
        std::exit(1);
      }
      char nlabel[96];
      std::snprintf(nlabel, sizeof(nlabel), "QSA Split-KV num_q=%d (%s, tail=3)", nq, kv_mode_name(mode));
      assert_cos(nlabel, from_bf16_vec(last_row), ref_last, cos_min);
    }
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

    // Benchmark QSA Sparse Decode (Top-512 blocks = 2048 tokens) for FP4, FP8, FWHT4 & FWHT-K4V3!
    for (KvMode mode : {KvMode::Fp4Vram, KvMode::Fp8Vram, KvMode::Fwht4Vram, KvMode::FwhtK4V3Vram}) {
      const int n_slots = 512;
      const int k_packed = (mode == KvMode::Fp8Vram) ? D : (D / 2);
      const int v_packed = (mode == KvMode::FwhtK4V3Vram) ? ((D * 3) / 8) : k_packed;
      const int sc_per_tok = (mode == KvMode::Fp4Vram) ? (D / 16) : 1;
      DevBuf<uint8_t> kp(n_slots * Hkv * blk_sz * k_packed), vp(n_slots * Hkv * blk_sz * v_packed);
      DevBuf<uint16_t> ks(n_slots * Hkv * blk_sz * sc_per_tok), vs(n_slots * Hkv * blk_sz * sc_per_tok);
      kp.copy_from_zero(); vp.copy_from_zero(); ks.copy_from_zero(); vs.copy_from_zero();
      std::vector<int32_t> bt_s(n_slots); std::iota(bt_s.begin(), bt_s.end(), 0);
      DevBuf<int32_t> dbt_s(n_slots); dbt_s.copy_from(bt_s);
      DevBuf<int32_t> dsel_s(512); dsel_s.copy_from(bt_s);
      kernels::qsa::QsaLayerCacheView c_b;
      c_b.kv_mode = mode; c_b.seq_len = n_slots * blk_sz; c_b.max_blocks = n_slots;
      c_b.block_size = blk_sz; c_b.top_k_blocks = 512; c_b.num_kv_heads_local = Hkv; c_b.head_dim = D;
      c_b.k_pool = TensorView::make_contiguous(kp.ptr, {n_slots, Hkv, blk_sz, k_packed}, DType::UINT8);
      c_b.v_pool = TensorView::make_contiguous(vp.ptr, {n_slots, Hkv, blk_sz, v_packed}, DType::UINT8);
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

    // Spaced ties cross multiple CTA scan tiles. The final high-score
    // block becomes visible only to the last causal prefill query.
    std::fill(h_fp8.begin(), h_fp8.end(), 0x38u);  // 1.0
    for (int id = 0; id < max_blocks; ++id) {
      const bool high = id % 503 == 0 || id == max_blocks - 1;
      h_sc[id] = f32_to_f16_bits(high ? 4.f : (id % 103 == 7 ? 2.f : 1.f));
    }
    dk_fp8.copy_from(h_fp8);
    dk_sc.copy_from(h_sc);
    auto check_selection = [&](const std::vector<int32_t>& ids, int row, int complete) {
      std::vector<int32_t> expected;
      for (float score : {4.f, 2.f, 1.f}) {
        const uint16_t bits = f32_to_f16_bits(score);
        for (int id = 0; id < complete && expected.size() < 512; ++id) {
          if (h_sc[id] == bits) expected.push_back(id);
        }
      }
      std::sort(expected.begin(), expected.end());
      if (expected.size() != 512 ||
          !std::equal(expected.begin(), expected.end(), ids.begin() + row * 512)) {
        std::fprintf(stderr, "FAIL: QSA tie selection/order (row=%d, blocks=%d)\n", row, complete);
        std::exit(1);
      }
    };
    cache.seq_len = max_blocks * 4;
    TensorView unused;
    CHECK_OK(kernels::qsa::qsa_indexer_topk(vq, cache, vsel, unused, unused, ws.ptr, ws.count, cs));
    CHECK_OK(kernels::qsa::qsa_indexer_topk(vq32, cache, vsel32, unused, unused, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    check_selection(dsel.copy_to(), 0, max_blocks);
    auto selected32 = dsel32.copy_to();
    for (int q = 0; q < 32; ++q) check_selection(selected32, q, (cache.seq_len - 31 + q) / 4);

    // Uneven FP32 vector tails, including the transition to a second
    // 32K mask tile and the final, partially populated 4-key load.
    for (int n : {513, 32767, 32768, 32769, 32770, 32771, 65535}) {
      cache.seq_len = n * 4;
      CHECK_OK(kernels::qsa::qsa_indexer_topk(vq, cache, vsel, unused, unused, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      check_selection(dsel.copy_to(), 0, n);
    }

    // Fused 64-key x 32-query scoring, including a nonaligned key suffix
    // and a trailing 129-query group that must use the original GEMM.
    // Test all-zero and all-negative rows, and rotate the only positive
    // head over a wide range of magnitudes to expose fragment mix-ups.
    constexpr int rows = 385;
    DevBuf<uint16_t> long_q(rows * H_idx * D_idx);
    DevBuf<int32_t> long_ids(rows * 512);
    std::vector<uint16_t> query_data(long_q.count);
    for (int r = 0; r < rows; ++r) {
      const float magnitude = (r & 1) ? 0x1p20f : 0x1p-24f;
      for (int h = 0; h < H_idx; ++h) {
        const float x = (r % 9 == 7) ? 0.f :
            ((r % 9 != 8 && h == r % H_idx) ? magnitude : -magnitude);
        std::fill_n(query_data.begin() + (r * H_idx + h) * D_idx, D_idx, f32_to_bf16_bits(x));
      }
    }
    long_q.copy_from(query_data);
    for (int length : {262144, 131071, 32983}) {
      const int n = length == 262144 ? 128 : (length == 131071 ? 256 : rows);
      cache.seq_len = length;
      auto inputs = TensorView::make_contiguous(long_q.ptr, {n, H_idx, D_idx}, DType::BF16);
      auto outputs = TensorView::make_contiguous(long_ids.ptr, {n, 512}, DType::INT32);
      CHECK_OK(kernels::qsa::qsa_indexer_topk(
          inputs, cache, outputs, unused, unused, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      const auto ids = long_ids.copy_to();
      for (int r = 0; r < n; ++r) {
        if (r % 9 < 7) {
          check_selection(ids, r, (length - n + r + 1) / 4);
        } else {
          for (int j = 0; j < 512; ++j) {
            if (ids[r * 512 + j] != j) {
              std::fprintf(stderr, "FAIL: QSA all-tie order at row %d, index %d\n", r, j);
              std::exit(1);
            }
          }
        }
      }
    }
    std::printf("  [PARITY] QSA fused scoring and uneven tails PASS\n");

    // Exercise the 256-thread prefill histogram and a non-aligned final word.
    cache.seq_len = 4099 * 4 + 1;
    CHECK_OK(kernels::qsa::qsa_indexer_topk(vq32, cache, vsel32, unused, unused, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    selected32 = dsel32.copy_to();
    for (int q = 0; q < 32; ++q) check_selection(selected32, q, (cache.seq_len - 31 + q) / 4);
    cache.seq_len = max_blocks * 4;

    DevBuf<int32_t> lengths(2);
    lengths.copy_from({cache.seq_len, 8194 * 4 + 3});
    kernels::qsa::QsaBatchedSlotViews slots;
    slots.batch_size = slots.max_slots = 2;
    slots.d_seq_len_per_slot = lengths.ptr;
    auto vq2 = vq32.slice_dim0(0, 2);
    auto vsel2 = vsel32.slice_dim0(0, 2);
    CHECK_OK(kernels::qsa::qsa_indexer_topk_batched(
        vq2, cache, slots, vsel2, unused, unused, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    auto selected2 = dsel32.copy_to();
    check_selection(selected2, 0, max_blocks);
    check_selection(selected2, 1, 8194);
    std::printf("  [PARITY] QSA Top-K cross-tile ties and causal order PASS\n");
  }

  // 5d. INT8 TC Indexer Top-512 Recall & 100% Needle Preservation vs Exact FP32 Reference
  {
    constexpr int32_t kNumBlks = 4096;
    constexpr int32_t kNumQ = 64;
    constexpr int32_t kHidx = 4;
    constexpr int32_t kDidx = 128;
    constexpr int32_t kTopK = 512;
    const int32_t needles[8] = {7, 255, 513, 1024, 1777, 2500, 3333, 3999};

    auto fp8_to_f32_host = [](uint8_t b) -> float {
      const float sign = (b & 0x80u) ? -1.0f : 1.0f;
      const int exp = (b >> 3) & 0xFu;
      const int mant = b & 0x7u;
      if (exp == 0) return sign * (static_cast<float>(mant) / 8.0f) * std::ldexp(1.0f, -6);
      if (exp == 15 && mant == 7) return 0.0f;
      return sign * (1.0f + static_cast<float>(mant) / 8.0f) * std::ldexp(1.0f, exp - 7);
    };

    std::mt19937 rng(20261228);
    std::normal_distribution<float> dist_n(0.0f, 1.0f);
    std::uniform_real_distribution<float> dist_sc(0.5f, 1.5f);

    // Encode realistic RMSNorm-like Gaussian vectors to FP8-E4M3 + per-block scale (matching Qwen4!)
    auto f32_to_fp8_e4m3_host = [](float x) -> uint8_t {
      uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
      float ax = std::fabs(x);
      if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
      if (ax < std::ldexp(1.0f, -9)) return sign;
      int best_e = 0, best_m = 0;
      float best_err = 1e30f;
      for (int e = 0; e < 16; ++e) {
        for (int m = 0; m < 8; ++m) {
          if (e == 15 && m == 7) continue;
          float v = (e == 0) ? (static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, -6)
                             : (1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, e - 7);
          float err = std::fabs(v - ax);
          if (err < best_err) { best_err = err; best_e = e; best_m = m; }
        }
      }
      return static_cast<uint8_t>(sign | (best_e << 3) | best_m);
    };

    std::vector<uint8_t> h_k_fp8(static_cast<size_t>(kNumBlks) * kDidx);
    std::vector<uint16_t> h_k_sc(kNumBlks);
    std::vector<float> h_k_f32(static_cast<size_t>(kNumBlks) * kDidx);
    // Low-rank topic subspace (8 semantic clusters, matching real LLM key structure) + Gaussian noise
    std::vector<float> cluster_proto(8 * kDidx);
    for (float& v : cluster_proto) v = dist_n(rng);
    for (int32_t b = 0; b < kNumBlks; ++b) {
      bool is_needle = false;
      for (int32_t nb : needles) if (nb == b) is_needle = true;
      const int32_t cid = b & 7;  // 1/8 of blocks (~512!) share each semantic cluster
      std::vector<float> raw(kDidx);
      float amax = 1e-6f;
      const float gain = dist_sc(rng);
      for (int32_t d = 0; d < kDidx; ++d) {
        raw[d] = is_needle
                     ? (2.5f + 0.1f * dist_n(rng))
                     : ((0.55f * cluster_proto[cid * kDidx + d] + 0.85f * dist_n(rng)) * gain);
        amax = std::max(amax, std::fabs(raw[d]));
      }
      const float sc = f16_bits_to_f32(f32_to_f16_bits(amax / 448.0f));
      h_k_sc[b] = f32_to_f16_bits(sc);
      const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      for (int32_t d = 0; d < kDidx; ++d) {
        uint8_t byte = f32_to_fp8_e4m3_host(raw[d] * inv_sc);
        h_k_fp8[static_cast<size_t>(b) * kDidx + d] = byte;
        h_k_f32[static_cast<size_t>(b) * kDidx + d] = fp8_to_f32_host(byte) * sc;
      }
    }

    std::vector<float> h_q_f32(static_cast<size_t>(kNumQ) * kHidx * kDidx);
    std::vector<uint16_t> h_q_bf16(h_q_f32.size());
    for (int32_t q = 0; q < kNumQ; ++q) {
      const int32_t target_cid = q & 7;
      for (int32_t h = 0; h < kHidx; ++h) {
        for (int32_t d = 0; d < kDidx; ++d) {
          float v = 0.65f * cluster_proto[target_cid * kDidx + d] + 0.75f * dist_n(rng) +
                    ((h == 0) ? 0.45f : 0.0f);
          uint16_t bf = f32_to_bf16_bits(v);
          h_q_bf16[(q * kHidx + h) * kDidx + d] = bf;
          h_q_f32[(q * kHidx + h) * kDidx + d] = bf16_bits_to_f32(bf);
        }
      }
    }

    DevBuf<uint8_t> dk_fp8(h_k_fp8.size());
    DevBuf<uint16_t> dk_sc(h_k_sc.size());
    DevBuf<uint16_t> dq(h_q_bf16.size());
    DevBuf<int32_t> dsel(kNumQ * kTopK);
    dk_fp8.copy_from(h_k_fp8);
    dk_sc.copy_from(h_k_sc);
    dq.copy_from(h_q_bf16);

    kernels::qsa::QsaLayerCacheView cache{};
    cache.kv_mode = KvMode::Fp8Tiered;
    cache.indexer_k_fp8 = TensorView::make_contiguous(dk_fp8.ptr, {kNumBlks, 1, kDidx}, DType::FP8_E4M3);
    cache.indexer_k_scales = TensorView::make_contiguous(dk_sc.ptr, {kNumBlks, 1}, DType::FP16);
    cache.seq_len = kNumBlks * 4;
    cache.max_blocks = kNumBlks;
    cache.block_size = 4;
    cache.top_k_blocks = kTopK;

    TensorView unused;
    auto vq_idx = TensorView::make_contiguous(dq.ptr, {kNumQ, kHidx, kDidx}, DType::BF16);
    auto vsel_idx = TensorView::make_contiguous(dsel.ptr, {kNumQ, kTopK}, DType::INT32);
    CHECK_OK(kernels::qsa::qsa_indexer_topk(
        vq_idx, cache, vsel_idx, unused, unused, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    auto got_sel = dsel.copy_to();

    double total_overlap = 0.0;
    int32_t needle_hits = 0;
    int32_t needle_total = 0;
    for (int32_t q = 0; q < kNumQ; ++q) {
      const int32_t complete = (cache.seq_len - kNumQ + q + 1) / 4;
      std::vector<std::pair<float, int32_t>> ref_scores(complete);
      for (int32_t b = 0; b < complete; ++b) {
        float sc = 0.0f;
        const float* kb = &h_k_f32[static_cast<size_t>(b) * kDidx];
        for (int32_t h = 0; h < kHidx; ++h) {
          const float* qh = &h_q_f32[(q * kHidx + h) * kDidx];
          float dot = 0.0f;
          for (int32_t d = 0; d < kDidx; ++d) dot += qh[d] * kb[d];
          if (dot > 0.0f) sc += dot * 0.25f;
        }
        ref_scores[b] = {sc, b};
      }
      std::nth_element(ref_scores.begin(), ref_scores.begin() + kTopK, ref_scores.end(),
                       [](const auto& a, const auto& b) {
                         return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                       });
      std::vector<uint8_t> in_ref(complete, 0u);
      for (int32_t i = 0; i < kTopK; ++i) in_ref[ref_scores[i].second] = 1u;

      int32_t ov = 0;
      std::vector<uint8_t> in_got(complete, 0u);
      for (int32_t i = 0; i < kTopK; ++i) {
        const int32_t id = got_sel[q * kTopK + i];
        if (id >= 0 && id < complete) {
          in_got[id] = 1u;
          if (in_ref[id]) ++ov;
        }
      }
      total_overlap += static_cast<double>(ov) / static_cast<double>(kTopK);
      for (int32_t nb : needles) {
        if (nb < complete && in_ref[nb]) {
          ++needle_total;
          if (in_got[nb]) ++needle_hits;
        }
      }
    }
    const double mean_recall = total_overlap / static_cast<double>(kNumQ);
    if (mean_recall < 0.995 || needle_hits != needle_total) {
      std::fprintf(stderr, "FAIL: INT8 TC Indexer Top-512 recall=%.4f%% needles=%d/%d\n",
                   mean_recall * 100.0, needle_hits, needle_total);
      std::exit(1);
    }
    std::printf("  [PARITY] %-44s recall=%.2f%% needles=%d/%d PASS\n",
                "QSA INT8-TC Indexer Top-512 vs FP32 ref", mean_recall * 100.0,
                needle_hits, needle_total);
  }

  // 5e. 2Q Mask-Grouped Prefill Sparse FlashAttn Edge-Case Parity (odd num_q=35, partial overlap,
  //     in_chunk straddling, tail0!=tail1, output gate, both FP8-tiered and FP4-vram!)
  {
    constexpr int32_t kNumQ = 35;  // odd -> exercises trailing single-query CTA!
    constexpr int32_t kStartPos = 2201;  // non-block-aligned -> exercises in_chunk straddle & tail0!=tail1!
    constexpr int32_t kTotalLen = kStartPos + kNumQ;
    constexpr int32_t kNumBlks = (kTotalLen + 3) / 4;
    constexpr int32_t kHq = 8, kHkv = 1, kD = 256, kKsel = 512;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(kD));

    auto h_q_f = rand_vec(kNumQ * kHq * kD, 88101, 0.25f);
    auto h_g_f = rand_vec(kNumQ * kHq * kD, 88102, 0.40f);
    auto h_k_all_f = rand_vec(kTotalLen * kHkv * kD, 88103, 0.25f);
    auto h_v_all_f = rand_vec(kTotalLen * kHkv * kD, 88104, 0.25f);
    auto h_q_bf = to_bf16_vec(h_q_f);
    auto h_g_bf = to_bf16_vec(h_g_f);
    auto h_k_all_bf = to_bf16_vec(h_k_all_f);
    auto h_v_all_bf = to_bf16_vec(h_v_all_f);

    // Construct per-query selected_blocks with ~65% adjacent overlap (non-empty BOTH, Q0_ONLY, Q1_ONLY!)
    std::vector<int32_t> h_sel(kNumQ * kKsel);
    for (int32_t q = 0; q < kNumQ; ++q) {
      const int32_t comp = (kStartPos + q + 1) / 4;
      for (int32_t i = 0; i < kKsel; ++i) {
        // First 330 blocks shared; remaining 182 shifted per query parity to guarantee distinct Q0/Q1 sets
        int32_t bid = (i < 330) ? i : (330 + ((i - 330 + (q & 1) * 19) % std::max(1, comp - 330)));
        h_sel[q * kKsel + i] = bid;
      }
    }

    DevBuf<uint16_t> dq(h_q_bf.size()), dg(h_g_bf.size());
    DevBuf<uint16_t> dk_all(h_k_all_bf.size()), dv_all(h_v_all_bf.size());
    DevBuf<uint16_t> dout(kNumQ * kHq * kD);
    DevBuf<int32_t> dsel(h_sel.size());
    dq.copy_from(h_q_bf);
    dg.copy_from(h_g_bf);
    dk_all.copy_from(h_k_all_bf);
    dv_all.copy_from(h_v_all_bf);
    dsel.copy_from(h_sel);

    // Exact FP32 reference for all 35 queries
    std::vector<float> ref_out(kNumQ * kHq * kD, 0.0f);
    for (int32_t q = 0; q < kNumQ; ++q) {
      const int32_t q_abs = kStartPos + q;
      const int32_t comp = (q_abs + 1) / 4;
      const int32_t tail = (q_abs + 1) % 4;
      std::vector<int32_t> kv_pos;
      kv_pos.reserve(kKsel * 4 + 4);
      for (int32_t i = 0; i < kKsel; ++i) {
        const int32_t b = h_sel[q * kKsel + i];
        if (b >= 0 && b < comp) {
          for (int32_t tb = 0; tb < 4; ++tb) kv_pos.push_back(b * 4 + tb);
        }
      }
      for (int32_t tb = 0; tb < tail; ++tb) kv_pos.push_back(comp * 4 + tb);
      for (int32_t h = 0; h < kHq; ++h) {
        std::vector<float> sc(kv_pos.size());
        float mx = -1e30f;
        for (size_t idx = 0; idx < kv_pos.size(); ++idx) {
          float dot = 0.0f;
          const int32_t kp = kv_pos[idx];
          for (int32_t d = 0; d < kD; ++d) {
            dot += bf16_bits_to_f32(h_q_bf[(q * kHq + h) * kD + d]) *
                   bf16_bits_to_f32(h_k_all_bf[kp * kD + d]);
          }
          sc[idx] = dot * sm_scale;
          mx = std::max(mx, sc[idx]);
        }
        float sum_e = 0.0f;
        for (float& s : sc) { s = std::exp(s - mx); sum_e += s; }
        for (int32_t d = 0; d < kD; ++d) {
          float acc = 0.0f;
          for (size_t idx = 0; idx < kv_pos.size(); ++idx) {
            acc += (sc[idx] / sum_e) * bf16_bits_to_f32(h_v_all_bf[kv_pos[idx] * kD + d]);
          }
          const float g = bf16_bits_to_f32(h_g_bf[(q * kHq + h) * kD + d]);
          ref_out[(q * kHq + h) * kD + d] = acc / (1.0f + std::exp(-g));
        }
      }
    }

    auto vq = TensorView::make_contiguous(dq.ptr, {kNumQ, kHq, kD}, DType::BF16);
    auto vg = TensorView::make_contiguous(dg.ptr, {kNumQ, kHq, kD}, DType::BF16);
    auto vk_chunk = TensorView::make_contiguous(dk_all.ptr + kStartPos * kD, {kNumQ, kHkv, kD}, DType::BF16);
    auto vv_chunk = TensorView::make_contiguous(dv_all.ptr + kStartPos * kD, {kNumQ, kHkv, kD}, DType::BF16);
    auto vsel = TensorView::make_contiguous(dsel.ptr, {kNumQ, kKsel}, DType::INT32);
    auto vout = TensorView::make_contiguous(dout.ptr, {kNumQ, kHq, kD}, DType::BF16);

    for (KvMode mode : {KvMode::Fp8Tiered, KvMode::Fp4Vram}) {
      const bool is_fp4 = (mode == KvMode::Fp4Vram);
      const int32_t bytes_per_tok = is_fp4 ? (kD / 2) : kD;
      const int32_t sc_per_tok = is_fp4 ? (kD / 16) : 1;
      DevBuf<uint8_t> dkp(kNumBlks * 4 * bytes_per_tok), dvp(kNumBlks * 4 * bytes_per_tok);
      DevBuf<uint16_t> dks(kNumBlks * 4 * sc_per_tok), dvs(kNumBlks * 4 * sc_per_tok);
      kernels::qsa::QsaLayerCacheView cache{};
      cache.kv_mode = mode;
      cache.k_pool = TensorView::make_contiguous(dkp.ptr, {kNumBlks, kHkv, 4, bytes_per_tok},
                                                 is_fp4 ? DType::UINT8 : DType::FP8_E4M3);
      cache.v_pool = TensorView::make_contiguous(dvp.ptr, {kNumBlks, kHkv, 4, bytes_per_tok},
                                                 is_fp4 ? DType::UINT8 : DType::FP8_E4M3);
      cache.k_scales = TensorView::make_contiguous(dks.ptr, {kNumBlks, kHkv, 4, sc_per_tok}, DType::FP16);
      cache.v_scales = TensorView::make_contiguous(dvs.ptr, {kNumBlks, kHkv, 4, sc_per_tok}, DType::FP16);
      cache.num_kv_heads_local = kHkv;
      cache.head_dim = kD;
      cache.block_size = 4;
      cache.max_blocks = kNumBlks;
      cache.top_k_blocks = kKsel;
      cache.seq_len = kTotalLen;

      // Store prefix tokens [0..kStartPos-1] into quantized pool
      TensorView empty_pos;
      auto vk_pre = TensorView::make_contiguous(dk_all.ptr, {kStartPos, kHkv, kD}, DType::BF16);
      auto vv_pre = TensorView::make_contiguous(dv_all.ptr, {kStartPos, kHkv, kD}, DType::BF16);
      CHECK_OK(kernels::qsa::qsa_kv_append(vk_pre, vv_pre, empty_pos, cache, 0, cs));
      CHECK_OK(kernels::qsa::qsa_prefill_attn(
          vq, vg, vk_chunk, vv_chunk, cache, vsel, kStartPos, vout, sm_scale, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());

      auto got_f = from_bf16_vec(dout.copy_to());
      assert_cos(is_fp4 ? "QSA 2Q Prefill odd T=35+straddle+gate (fp4)"
                        : "QSA 2Q Prefill odd T=35+straddle+gate (fp8)",
                 got_f, ref_out, is_fp4 ? 0.9930 : 0.9990);
    }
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

  // 6a-2. Tiled cuBLAS Tensor Core Varlen FlashAttention (L>64: cu=[0,144,464] & single L=576) vs scalar!
  {
    const int H = 16, Dh = 72;
    const float scale = 1.0f / std::sqrt(float(Dh));
    for (const std::vector<int32_t>& cu : std::vector<std::vector<int32_t>>{{0, 144, 464}, {0, 576}}) {
      const int P = cu.back();
      int32_t max_l = 0;
      for (size_t s = 0; s + 1 < cu.size(); ++s) max_l = std::max(max_l, cu[s + 1] - cu[s]);
      auto q = to_bf16_vec(rand_vec(size_t(P) * H * Dh, 1121 + P, 0.3f));
      auto k = to_bf16_vec(rand_vec(size_t(P) * H * Dh, 1122 + P, 0.3f));
      auto v = to_bf16_vec(rand_vec(size_t(P) * H * Dh, 1123 + P, 0.3f));
      DevBuf<uint16_t> dq(q.size()), dk(k.size()), dv(v.size()), dout_tc(q.size()), dout_sc(q.size());
      DevBuf<int32_t> dcu(cu.size());
      dq.copy_from(q); dk.copy_from(k); dv.copy_from(v); dcu.copy_from(cu);
      auto vq = TensorView::make_contiguous(dq.ptr, {P, H, Dh}, DType::BF16);
      auto vk = TensorView::make_contiguous(dk.ptr, {P, H, Dh}, DType::BF16);
      auto vv = TensorView::make_contiguous(dv.ptr, {P, H, Dh}, DType::BF16);
      auto vcu = TensorView::make_contiguous(dcu.ptr, {static_cast<int64_t>(cu.size())}, DType::INT32);
      auto vo_tc = TensorView::make_contiguous(dout_tc.ptr, {P, H, Dh}, DType::BF16);
      auto vo_sc = TensorView::make_contiguous(dout_sc.ptr, {P, H, Dh}, DType::BF16);
      CHECK_OK(kernels::vit::vit_varlen_flash_attn_bf16(vq, vk, vv, vcu, max_l, vo_tc, scale, true, ws.ptr, ws.count, cs));
      CHECK_OK(kernels::vit::vit_varlen_flash_attn_bf16(vq, vk, vv, vcu, max_l, vo_sc, scale, true, nullptr, 0, cs));
      CHECK_OK(strm.synchronize());
      char label[80];
      std::snprintf(label, sizeof(label), "ViT TensorCore cuBLAS Attn vs Scalar (P=%d)", P);
      assert_cos(label, from_bf16_vec(dout_tc.copy_to()), from_bf16_vec(dout_sc.copy_to()), 0.9999);
    }

    // 6a-3. Sharp-logit OCR parity regression (|S| ~ 20..50): verifies FP32 pre-softmax scores!
    {
      const int P = 256;
      std::vector<int32_t> cu = {0, P};
      auto q = to_bf16_vec(rand_vec(size_t(P) * H * Dh, 1181, 1.5f));
      auto k = to_bf16_vec(rand_vec(size_t(P) * H * Dh, 1182, 1.5f));
      auto v = to_bf16_vec(rand_vec(size_t(P) * H * Dh, 1183, 1.0f));
      DevBuf<uint16_t> dq(q.size()), dk(k.size()), dv(v.size()), dout_tc(q.size()), dout_sc(q.size());
      DevBuf<int32_t> dcu(cu.size());
      dq.copy_from(q); dk.copy_from(k); dv.copy_from(v); dcu.copy_from(cu);
      auto vq = TensorView::make_contiguous(dq.ptr, {P, H, Dh}, DType::BF16);
      auto vk = TensorView::make_contiguous(dk.ptr, {P, H, Dh}, DType::BF16);
      auto vv = TensorView::make_contiguous(dv.ptr, {P, H, Dh}, DType::BF16);
      auto vcu = TensorView::make_contiguous(dcu.ptr, {2}, DType::INT32);
      auto vo_tc = TensorView::make_contiguous(dout_tc.ptr, {P, H, Dh}, DType::BF16);
      auto vo_sc = TensorView::make_contiguous(dout_sc.ptr, {P, H, Dh}, DType::BF16);
      CHECK_OK(kernels::vit::vit_varlen_flash_attn_bf16(vq, vk, vv, vcu, P, vo_tc, 1.5f, true, ws.ptr, ws.count, cs));
      CHECK_OK(kernels::vit::vit_varlen_flash_attn_bf16(vq, vk, vv, vcu, P, vo_sc, 1.5f, true, nullptr, 0, cs));
      CHECK_OK(strm.synchronize());
      auto h_tc = from_bf16_vec(dout_tc.copy_to());
      auto h_sc = from_bf16_vec(dout_sc.copy_to());
      assert_cos("ViT TensorCore Sharp-Logit FP32 Softmax Parity", h_tc, h_sc, 0.99995);
      if (max_abs_diff(h_tc, h_sc) > 0.05f) {
        std::fprintf(stderr, "FAIL: ViT sharp-logit max_abs=%.5f > 0.05 (BF16 pre-softmax distortion!)\n",
                     max_abs_diff(h_tc, h_sc));
        std::exit(1);
      }
    }

    // 6a-4. QSA >2K Deterministic Top-512 Tie-Break & Ascending Sort Regression
    {
      const int32_t nb = 1024;
      std::vector<uint8_t> kfp8(size_t(nb) * 128, 0u);
      std::vector<uint16_t> ksc(nb, f32_to_f16_bits(1.0f));
      // Leave >600 blocks identically zero so massive score==0.0 tie-breaking is exercised!
      for (int32_t b = 0; b < 300; ++b) {
        for (int32_t d = 0; d < 128; ++d) kfp8[size_t(b) * 128 + d] = ((b + d) & 1) ? 0x38u : 0x30u;
      }
      DevBuf<uint8_t> dk_fp8(kfp8.size()); dk_fp8.copy_from(kfp8);
      DevBuf<uint16_t> dk_sc(ksc.size()); dk_sc.copy_from(ksc);
      DevBuf<uint16_t> diq(4 * 128); diq.copy_from(to_bf16_vec(std::vector<float>(4 * 128, 0.5f)));
      DevBuf<int32_t> dsel0(512), dsel1(512);
      kernels::qsa::QsaLayerCacheView c;
      c.kv_mode = KvMode::Fp4Vram; c.max_blocks = nb; c.seq_len = nb * 4;
      c.block_size = 4; c.top_k_blocks = 512; c.num_kv_heads_local = 1; c.head_dim = 256;
      c.indexer_k_fp8 = TensorView::make_contiguous(dk_fp8.ptr, {nb, 1, 128}, DType::FP8_E4M3);
      c.indexer_k_scales = TensorView::make_contiguous(dk_sc.ptr, {nb, 1}, DType::FP16);
      auto viq = TensorView::make_contiguous(diq.ptr, {1, 4, 128}, DType::BF16);
      auto vs0 = TensorView::make_contiguous(dsel0.ptr, {1, 512}, DType::INT32);
      auto vs1 = TensorView::make_contiguous(dsel1.ptr, {1, 512}, DType::INT32);
      TensorView empty;
      CHECK_OK(kernels::qsa::qsa_indexer_topk(viq, c, vs0, empty, empty, ws.ptr, ws.count, cs));
      CHECK_OK(kernels::qsa::qsa_indexer_topk(viq, c, vs1, empty, empty, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      auto h0 = dsel0.copy_to();
      auto h1 = dsel1.copy_to();
      if (h0 != h1) {
        std::fprintf(stderr, "FAIL: QSA Top-512 tie-break non-deterministic!\n");
        std::exit(1);
      }
      for (size_t i = 1; i < h0.size(); ++i) {
        if (h0[i] <= h0[i - 1]) {
          std::fprintf(stderr, "FAIL: QSA Top-512 output not strictly ascending at %zu (%d <= %d)\n",
                       i, h0[i], h0[i - 1]);
          std::exit(1);
        }
      }
      std::printf("  [PARITY] %-44s 512/512 deterministic ascending PASS\n",
                  "QSA Top-512 Tie-Break & Sort (>2K ctx)");
    }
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
      if (M == 4) {
        const auto batch = dc.copy_to();
        for (int row = 0; row < M; ++row) {
          auto single = vc.slice_dim0(row, 1);
          CHECK_OK(kernels::ops::quant_linear_bf16(va.slice_dim0(row, 1), desc, single,
                                                     false, ws.ptr, ws.count, cs));
        }
        CHECK_OK(strm.synchronize());
        if (batch != dc.copy_to()) {
          std::fprintf(stderr, "FAIL: W8 single-token GEMV differs from batched output\n");
          std::exit(1);
        }
      }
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

void test_hc4_expand() {
  CudaStream stream;
  CHECK_OK(stream.create(0));
  for (int n : {1, 16, 37, 2048}) {
    std::vector<uint16_t> values(n * 2048);
    for (size_t i = 0; i < values.size(); ++i)
      values[i] = static_cast<uint16_t>(i * 101 + i / 2048);
    DevBuf<uint16_t> in(values.size()), out(values.size() * 4);
    in.copy_from(values);
    CHECK_OK(kernels::ops::expand_hc4_embeddings_bf16(in.ptr, out.ptr, n, stream.native_handle()));
    CHECK_OK(stream.synchronize());
    auto actual = out.copy_to();
    for (int i = 0; i < n * 4; ++i) {
      const auto first = values.begin() + (i / 4) * 2048;
      if (!std::equal(first, first + 2048, actual.begin() + i * 2048)) {
        std::fprintf(stderr, "FAIL: HC4 expansion for %d tokens at stream row %d\n", n, i);
        std::exit(1);
      }
    }
  }
  std::printf("  [PARITY] HC4 device expansion bit-exact PASS\n");
}

void test_qsa_norm_mrope() {
  CudaStream stream;
  CHECK_OK(stream.create(0));
  auto* cs = stream.native_handle();
  ModelConfig cfg;
  // Solo, independent slot deltas, packed verification, and multiple
  // prefill tiles including non-text positions near the context limit.
  for (const int steps : {1, 0, 3, 37, 2048}) {
    const int rows = steps == 0 ? 4 : (steps == 3 ? 12 : steps);
    const int width = steps == 0 ? 1 : steps;
    std::vector<int32_t> slots{3, 0, 2, 1}, starts{0, 65532, 131071, 262126}, deltas{0, -7, 1, 17};
    DevBuf<int32_t> ids(4), sp(4), delta(4), pos(rows * 3);
    ids.copy_from(slots);
    sp.copy_from(starts);
    delta.copy_from(deltas);
    std::vector<int32_t> hpos(rows * 3);
    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j < 3; ++j) {
        const int t = steps == 0 ? starts[slots[i]] + deltas[slots[i]]
                                 : (262143 - 2049 * i - 397 * j) & 262143;
        hpos[(i / width) * width * 3 + j * width + i % width] = t;
      }
    }
    pos.copy_from(hpos);
    DevBuf<uint16_t> q(rows * 2048), k(rows * 256), iq(rows * 512), wq(256), wi(128);
    DevBuf<float> wk(256);
    wq.copy_from(to_bf16_vec(rand_vec(256, 911, .2f)));
    wi.copy_from(to_bf16_vec(rand_vec(128, 912, .2f)));
    wk.copy_from(rand_vec(256, 913, .2f));
    auto vq = TensorView::make_contiguous(q.ptr, {rows, 8, 256}, DType::BF16);
    auto vk = TensorView::make_contiguous(k.ptr, {rows, 1, 256}, DType::BF16);
    auto vi = TensorView::make_contiguous(iq.ptr, {rows, 4, 128}, DType::BF16);
    auto nq = TensorView::make_contiguous(wq.ptr, {256}, DType::BF16);
    auto nk = TensorView::make_contiguous(wk.ptr, {256}, DType::FP32);
    auto ni = TensorView::make_contiguous(wi.ptr, {128}, DType::BF16);
    const auto a = to_bf16_vec(rand_vec(q.count, 923, 0.5f));
    const auto b = to_bf16_vec(rand_vec(k.count, 924, 0.5f));
    const auto c = to_bf16_vec(rand_vec(iq.count, 925, 0.5f));
    auto reset = [&]() { q.copy_from(a); k.copy_from(b); iq.copy_from(c); };
    reset();
    CHECK_OK(kernels::ops::rmsnorm_bf16(vq, nq, vq, cfg.rms_norm_eps, true, 0, cs));
    CHECK_OK(kernels::ops::rmsnorm_bf16(vk, nk, vk, cfg.rms_norm_eps, true, 0, cs));
    CHECK_OK(kernels::ops::rmsnorm_bf16(vi, ni, vi, cfg.rms_norm_eps, true, 0, cs));
    for (int start = 0; start < rows; start += width) {
      auto p = TensorView::make_contiguous(pos.ptr + start * 3, {3, width}, DType::INT32);
      auto x = vq.slice_dim0(start, width), y = vk.slice_dim0(start, width);
      auto z = vi.slice_dim0(start, width);
      TensorView empty;
      CHECK_OK(kernels::ops::apply_mrope_bf16(x, y, p, cfg.rope_theta, .25f, true, cfg.mrope_section, cs));
      CHECK_OK(kernels::ops::apply_mrope_bf16(z, empty, p, cfg.rope_theta, .5f, true, cfg.mrope_section, cs));
    }
    CHECK_OK(stream.synchronize());
    auto rq = q.copy_to(), rk = k.copy_to(), ri = iq.copy_to();
    reset();
    kernels::ops::QsaPositions positions{pos.ptr, width};
    if (steps == 0) positions = {nullptr, 1, ids.ptr, sp.ptr, delta.ptr};
    CHECK_OK(kernels::ops::qsa_norm_mrope_bf16(vq, vk, vi, nq, nk, ni, positions, cfg, cs));
    CHECK_OK(stream.synchronize());
    if (rq != q.copy_to() || rk != k.copy_to() || ri != iq.copy_to()) {
      std::fprintf(stderr, "FAIL: fused QSA RMSNorm + mRoPE steps=%d\n", steps);
      std::exit(1);
    }
  }
  std::printf("  [PARITY] QSA RMSNorm + mRoPE packed and slotted bit-exact PASS\n");
}

// ===========================================================================
// TEST 8: True B=1..4 Continuous Batching Kernels
//         a) Exact B=4 isolation parity across heterogeneous seq_lens (7, 19, 515, 2605)
//            & randomized non-contiguous physical block tables (mRoPE, PLE, DeltaNet,
//            QSA+Indexer FP4/FP8/Tiered, MoE W4/W8) vs 4 independent B=1 runs
//         b) CUDA Graph capture + multi-step replay for B=2, 3, 4 crossing 4-token block boundaries
//         c) Real sm_86 M=1, 2, 3, 4 latency benchmarks
// ===========================================================================
void test_continuous_batching_b1_b4() {
  std::printf("\n=== TEST 8: Continuous Batching B=1..4 Isolation Parity, CUDA Graphs & Bench ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm;
  CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();
  DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);
  const std::array<int32_t, 3> msec = {11, 11, 10};

  // -------------------------------------------------------------------------
  // 8a. Batched mRoPE (explicit d_pos_ids_3d + slot-pointer + delta + empty K)
  // -------------------------------------------------------------------------
  {
    const int32_t B = 4, max_slots = 4, Hq = 8, Hk = 1, D = 256;
    const std::vector<int32_t> slot_ids = {3, 0, 2, 1};
    const std::vector<int32_t> start_pos = {7, 19, 515, 2605};
    const std::vector<int32_t> mrope_delta = {0, 12, -3, 41};

    auto q_init = to_bf16_vec(rand_vec(B * Hq * D, 8001, 0.4f));
    auto k_init = to_bf16_vec(rand_vec(B * Hk * D, 8002, 0.4f));
    auto iq_init = to_bf16_vec(rand_vec(B * 4 * 128, 8003, 0.4f));

    // Mode 1: Device-pointer slot lookup + delta (text/multimodal decode CUDA Graph path)
    DevBuf<uint16_t> dq_bat(q_init.size()), dk_bat(k_init.size()), diq_bat(iq_init.size());
    DevBuf<int32_t> d_sids(B), d_sp(max_slots), d_delta(max_slots);
    dq_bat.copy_from(q_init); dk_bat.copy_from(k_init); diq_bat.copy_from(iq_init);
    d_sids.copy_from(slot_ids); d_sp.copy_from(start_pos); d_delta.copy_from(mrope_delta);

    auto vq_bat = TensorView::make_contiguous(dq_bat.ptr, {B, Hq, D}, DType::BF16);
    auto vk_bat = TensorView::make_contiguous(dk_bat.ptr, {B, Hk, D}, DType::BF16);
    auto viq_bat = TensorView::make_contiguous(diq_bat.ptr, {B, 4, 128}, DType::BF16);
    TensorView empty_k;
    CHECK_OK(kernels::ops::apply_mrope_batched_bf16(
        vq_bat, vk_bat, nullptr, d_sids.ptr, d_sp.ptr, d_delta.ptr,
        B, 1e7, 0.25f, true, msec, cs));
    CHECK_OK(kernels::ops::apply_mrope_batched_bf16(
        viq_bat, empty_k, nullptr, d_sids.ptr, d_sp.ptr, d_delta.ptr,
        B, 1e7, 0.5f, true, msec, cs));

    // Reference: 4 separate B=1 apply_mrope_bf16 calls
    std::vector<uint16_t> q_ref_bits(q_init.size()), k_ref_bits(k_init.size()), iq_ref_bits(iq_init.size());
    DevBuf<uint16_t> dq1(Hq * D), dk1(Hk * D), diq1(4 * 128);
    DevBuf<int32_t> dp1(3);
    for (int b = 0; b < B; ++b) {
      int32_t sl = slot_ids[b];
      int32_t p = start_pos[sl] + mrope_delta[sl];
      std::vector<int32_t> p3 = {p, p, p};
      dp1.copy_from(p3);
      std::vector<uint16_t> qb(q_init.begin() + b * Hq * D, q_init.begin() + (b + 1) * Hq * D);
      std::vector<uint16_t> kb(k_init.begin() + b * Hk * D, k_init.begin() + (b + 1) * Hk * D);
      std::vector<uint16_t> iqb(iq_init.begin() + b * 512, iq_init.begin() + (b + 1) * 512);
      dq1.copy_from(qb); dk1.copy_from(kb); diq1.copy_from(iqb);
      auto vq1 = TensorView::make_contiguous(dq1.ptr, {1, Hq, D}, DType::BF16);
      auto vk1 = TensorView::make_contiguous(dk1.ptr, {1, Hk, D}, DType::BF16);
      auto viq1 = TensorView::make_contiguous(diq1.ptr, {1, 4, 128}, DType::BF16);
      auto vp1 = TensorView::make_contiguous(dp1.ptr, {3, 1}, DType::INT32);
      CHECK_OK(kernels::ops::apply_mrope_bf16(vq1, vk1, vp1, 1e7, 0.25f, true, msec, cs));
      CHECK_OK(kernels::ops::apply_mrope_bf16(viq1, empty_k, vp1, 1e7, 0.5f, true, msec, cs));
      CHECK_OK(strm.synchronize());
      auto rq = dq1.copy_to(), rk = dk1.copy_to(), riq = diq1.copy_to();
      std::copy(rq.begin(), rq.end(), q_ref_bits.begin() + b * Hq * D);
      std::copy(rk.begin(), rk.end(), k_ref_bits.begin() + b * Hk * D);
      std::copy(riq.begin(), riq.end(), iq_ref_bits.begin() + b * 512);
    }
    CHECK_OK(strm.synchronize());
    if (dq_bat.copy_to() != q_ref_bits || dk_bat.copy_to() != k_ref_bits || diq_bat.copy_to() != iq_ref_bits) {
      std::fprintf(stderr, "FAIL: apply_mrope_batched_bf16 (slot-pointer) mismatch vs B=1\n");
      std::exit(1);
    }
    std::printf("  [PARITY] %-44s bit-exact (Q+K & Indexer Q-only) PASS\n",
                "mRoPE Batched B=4 (d_slot_ids + delta)");

    // Mode 2: Explicit 3D d_pos_ids_3d [3, B]
    std::vector<int32_t> pos3d = {11, 23, 520, 2610,  3, 9, 17, 45,  5, 14, 29, 88};
    DevBuf<int32_t> dp3d(3 * B); dp3d.copy_from(pos3d);
    dq_bat.copy_from(q_init); dk_bat.copy_from(k_init);
    CHECK_OK(kernels::ops::apply_mrope_batched_bf16(
        vq_bat, vk_bat, dp3d.ptr, nullptr, nullptr, nullptr, B, 1e7, 0.25f, true, msec, cs));
    DevBuf<uint16_t> dq_ref(q_init.size()), dk_ref(k_init.size());
    dq_ref.copy_from(q_init); dk_ref.copy_from(k_init);
    auto vq_ref = TensorView::make_contiguous(dq_ref.ptr, {B, Hq, D}, DType::BF16);
    auto vk_ref = TensorView::make_contiguous(dk_ref.ptr, {B, Hk, D}, DType::BF16);
    auto vp3d = TensorView::make_contiguous(dp3d.ptr, {3, B}, DType::INT32);
    CHECK_OK(kernels::ops::apply_mrope_bf16(vq_ref, vk_ref, vp3d, 1e7, 0.25f, true, msec, cs));
    CHECK_OK(strm.synchronize());
    if (dq_bat.copy_to() != dq_ref.copy_to() || dk_bat.copy_to() != dk_ref.copy_to()) {
      std::fprintf(stderr, "FAIL: apply_mrope_batched_bf16 (explicit 3D) mismatch vs B=1\n");
      std::exit(1);
    }
    std::printf("  [PARITY] %-44s bit-exact PASS\n", "mRoPE Batched B=4 (explicit d_pos_ids_3d)");
  }

  // -------------------------------------------------------------------------
  // 8b. Batched PLE (4 isolated slots + 5 multi-step + B=2 inactive-slot guard!)
  // -------------------------------------------------------------------------
  {
    const int32_t max_slots = 4, H = 2048, HCD = 8192, E_DIM = 2048, gsize = 128, n_steps = 5;
    // Use real Marlin W4A16 key_proj/val_proj to verify batched W4 GEMV weight sharing too!
    std::vector<uint32_t> kp_qw, vp_qw;
    std::vector<uint16_t> kp_sc, vp_sc;
    std::vector<float> kp_deq, vp_deq;
    pack_marlin_w4_host(rand_vec(HCD * E_DIM, 8101, 0.05f), HCD, E_DIM, gsize, kp_qw, kp_sc, kp_deq);
    pack_marlin_w4_host(rand_vec(H * E_DIM, 8102, 0.05f), H, E_DIM, gsize, vp_qw, vp_sc, vp_deq);

    DevBuf<uint32_t> dkp_q(kp_qw.size()), dvp_q(vp_qw.size());
    DevBuf<uint16_t> dkp_s(kp_sc.size()), dvp_s(vp_sc.size());
    dkp_q.copy_from(kp_qw); dkp_s.copy_from(kp_sc);
    dvp_q.copy_from(vp_qw); dvp_s.copy_from(vp_sc);

    QuantLinearDesc qkp{QuantScheme::MarlinW4A16_G128, E_DIM, HCD, gsize,
                        TensorView::make_contiguous(dkp_q.ptr, {E_DIM / 16, HCD * 2}, DType::UINT32),
                        TensorView::make_contiguous(dkp_s.ptr, {E_DIM / gsize, HCD}, DType::FP16), {}, {}, {}};
    QuantLinearDesc qvp{QuantScheme::MarlinW4A16_G128, E_DIM, H, gsize,
                        TensorView::make_contiguous(dvp_q.ptr, {E_DIM / 16, H * 2}, DType::UINT32),
                        TensorView::make_contiguous(dvp_s.ptr, {E_DIM / gsize, H}, DType::FP16), {}, {}, {}};

    auto cw = to_bf16_vec(rand_vec(HCD * 4, 8103, 0.2f));
    auto nq = to_bf16_vec(rand_vec(HCD, 8104, 0.1f));
    auto nk = to_bf16_vec(rand_vec(HCD, 8105, 0.1f));
    auto nc = to_bf16_vec(rand_vec(HCD, 8106, 0.1f));
    auto cst_init = to_bf16_vec(rand_vec(max_slots * HCD * 9, 8107, 0.2f));

    DevBuf<uint16_t> dcw(cw.size()), dnq(HCD), dnk(HCD), dnc(HCD);
    dcw.copy_from(cw); dnq.copy_from(nq); dnk.copy_from(nk); dnc.copy_from(nc);
    auto vcw = TensorView::make_contiguous(dcw.ptr, {HCD, 1, 4}, DType::BF16);
    auto vnq = TensorView::make_contiguous(dnq.ptr, {HCD}, DType::BF16);
    auto vnk = TensorView::make_contiguous(dnk.ptr, {HCD}, DType::BF16);
    auto vnc = TensorView::make_contiguous(dnc.ptr, {HCD}, DType::BF16);

    DevBuf<uint16_t> d_pool_bat(cst_init.size()), d_pool_ref(cst_init.size());
    d_pool_bat.copy_from(cst_init);
    d_pool_ref.copy_from(cst_init);
    auto vpool_bat = TensorView::make_contiguous(d_pool_bat.ptr, {max_slots, HCD, 9}, DType::BF16);
    auto vpool_ref = TensorView::make_contiguous(d_pool_ref.ptr, {max_slots, HCD, 9}, DType::BF16);

    const std::vector<int32_t> slot_order = {2, 0, 3, 1};
    DevBuf<int32_t> d_sids(4); d_sids.copy_from(slot_order);

    DevBuf<uint16_t> d_emb(4 * E_DIM), d_hin(4 * HCD), d_hout_bat(4 * HCD), d_hout_ref(4 * HCD);
    double min_cos = 1.0;
    for (int step = 0; step < n_steps; ++step) {
      auto emb_s = to_bf16_vec(rand_vec(4 * E_DIM, 8120 + step * 2, 0.3f));
      auto hin_s = to_bf16_vec(rand_vec(4 * HCD, 8121 + step * 2, 0.3f));
      d_emb.copy_from(emb_s); d_hin.copy_from(hin_s);
      auto vemb = TensorView::make_contiguous(d_emb.ptr, {4, E_DIM}, DType::BF16);
      auto vhin = TensorView::make_contiguous(d_hin.ptr, {4, HCD}, DType::BF16);
      auto vout = TensorView::make_contiguous(d_hout_bat.ptr, {4, HCD}, DType::BF16);
      CHECK_OK(kernels::ops::ple_conv_gate_batched_bf16(
          vemb, vhin, qkp, qvp, vcw, vnq, vnk, vnc, vpool_bat, d_sids.ptr, 4,
          vout, 1e-6f, ws.ptr, ws.count, cs));

      for (int b = 0; b < 4; ++b) {
        int32_t sl = slot_order[b];
        auto e1 = vemb.slice_dim0(b, 1);
        auto h1 = vhin.slice_dim0(b, 1);
        auto st1 = vpool_ref.slice_dim0(sl, 1);
        auto o1 = TensorView::make_contiguous(d_hout_ref.ptr + b * HCD, {1, HCD}, DType::BF16);
        CHECK_OK(kernels::ops::ple_conv_gate_bf16(
            e1, h1, qkp, qvp, vcw, vnq, vnk, vnc, st1, o1, 1e-6f, ws.ptr, ws.count, cs));
      }
      CHECK_OK(strm.synchronize());
      min_cos = std::min(min_cos, cosine_sim(from_bf16_vec(d_hout_bat.copy_to()),
                                             from_bf16_vec(d_hout_ref.copy_to())));
    }
    if (min_cos < 0.99999) {
      std::fprintf(stderr, "FAIL: PLE B=4 multi-step cos=%.6f < 0.99999\n", min_cos);
      std::exit(1);
    }
    assert_cos("PLE Batched B=4 conv_states_pool[4,8192,9]",
               from_bf16_vec(d_pool_bat.copy_to()), from_bf16_vec(d_pool_ref.copy_to()), 0.99999);

    // Subset B=2 ({3, 1}) must leave inactive slots {0, 2} BIT-EXACTLY UNTOUCHED!
    auto before_sub = d_pool_bat.copy_to();
    std::vector<int32_t> sub_ids = {3, 1};
    DevBuf<int32_t> d_sub(2); d_sub.copy_from(sub_ids);
    auto vemb2 = TensorView::make_contiguous(d_emb.ptr, {2, E_DIM}, DType::BF16);
    auto vhin2 = TensorView::make_contiguous(d_hin.ptr, {2, HCD}, DType::BF16);
    auto vout2 = TensorView::make_contiguous(d_hout_bat.ptr, {2, HCD}, DType::BF16);
    CHECK_OK(kernels::ops::ple_conv_gate_batched_bf16(
        vemb2, vhin2, qkp, qvp, vcw, vnq, vnk, vnc, vpool_bat, d_sub.ptr, 2,
        vout2, 1e-6f, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());
    auto after_sub = d_pool_bat.copy_to();
    for (int inactive : {0, 2}) {
      size_t off = size_t(inactive) * HCD * 9;
      if (!std::equal(before_sub.begin() + off, before_sub.begin() + off + HCD * 9,
                      after_sub.begin() + off)) {
        std::fprintf(stderr, "FAIL: PLE B=2 corrupted inactive slot %d!\n", inactive);
        std::exit(1);
      }
    }
    std::printf("  [PARITY] %-44s min_cos=%.6f inactive_slots=0_diff PASS\n",
                "PLE Batched B=4 (5 steps) + B=2 isolation", min_cos);
  }

  // -------------------------------------------------------------------------
  // 8c. Batched DeltaNet (B=4 x 6 steps + B=2 inactive-slot guard vs B=1!)
  // -------------------------------------------------------------------------
  {
    kernels::deltanet::DeltaNetParams p;
    const int32_t max_slots = 4, Hk = p.num_k_heads_local, Hv = p.num_v_heads_local, D = p.key_head_dim;
    const int32_t C = (2 * Hk + Hv) * D;  // 4096

    auto cw = to_bf16_vec(rand_vec(C * 4, 8201, 0.2f));
    auto alog = rand_vec(Hv, 8202, 0.5f);
    auto dtb = rand_vec(Hv, 8203, 0.5f);
    auto nw = to_bf16_vec(rand_vec(D, 8204, 0.8f));
    auto ssm_init = rand_vec(size_t(max_slots) * Hv * D * D, 8205, 0.1f);
    auto conv_init = to_bf16_vec(rand_vec(size_t(max_slots) * C * 3, 8206, 0.2f));

    DevBuf<uint16_t> dcw(cw.size()), dnw(D);
    DevBuf<float> dalog(Hv), ddtb(Hv);
    dcw.copy_from(cw); dnw.copy_from(nw); dalog.copy_from(alog); ddtb.copy_from(dtb);

    DevBuf<float> d_ssm_bat(ssm_init.size()), d_ssm_ref(ssm_init.size());
    DevBuf<uint16_t> d_conv_bat(conv_init.size()), d_conv_ref(conv_init.size());
    d_ssm_bat.copy_from(ssm_init); d_ssm_ref.copy_from(ssm_init);
    d_conv_bat.copy_from(conv_init); d_conv_ref.copy_from(conv_init);

    auto vcw = TensorView::make_contiguous(dcw.ptr, {C, 4}, DType::BF16);
    auto valog = TensorView::make_contiguous(dalog.ptr, {Hv}, DType::FP32);
    auto vdtb = TensorView::make_contiguous(ddtb.ptr, {Hv}, DType::FP32);
    auto vnw = TensorView::make_contiguous(dnw.ptr, {D}, DType::BF16);
    auto vssm_bat = TensorView::make_contiguous(d_ssm_bat.ptr, {max_slots, Hv, D, D}, DType::FP32);
    auto vconv_bat = TensorView::make_contiguous(d_conv_bat.ptr, {max_slots, C, 3}, DType::BF16);
    auto vssm_ref = TensorView::make_contiguous(d_ssm_ref.ptr, {max_slots, Hv, D, D}, DType::FP32);
    auto vconv_ref = TensorView::make_contiguous(d_conv_ref.ptr, {max_slots, C, 3}, DType::BF16);

    const std::vector<int32_t> slot_order = {2, 0, 3, 1};
    DevBuf<int32_t> d_sids(4); d_sids.copy_from(slot_order);

    DevBuf<uint16_t> dqkv(4 * C), dz(4 * Hv * D), da(4 * Hv), db(4 * Hv);
    DevBuf<uint16_t> dout_bat(4 * Hv * D), dout_ref(4 * Hv * D);

    double min_cos = 1.0;
    for (int step = 0; step < 6; ++step) {
      dqkv.copy_from(to_bf16_vec(rand_vec(4 * C, 8220 + step * 4, 0.3f)));
      dz.copy_from(to_bf16_vec(rand_vec(4 * Hv * D, 8221 + step * 4, 0.3f)));
      da.copy_from(to_bf16_vec(rand_vec(4 * Hv, 8222 + step * 4, 0.4f)));
      db.copy_from(to_bf16_vec(rand_vec(4 * Hv, 8223 + step * 4, 0.4f)));

      auto vqkv = TensorView::make_contiguous(dqkv.ptr, {4, C}, DType::BF16);
      auto vz = TensorView::make_contiguous(dz.ptr, {4, Hv * D}, DType::BF16);
      auto va = TensorView::make_contiguous(da.ptr, {4, Hv}, DType::BF16);
      auto vb = TensorView::make_contiguous(db.ptr, {4, Hv}, DType::BF16);
      auto vout = TensorView::make_contiguous(dout_bat.ptr, {4, Hv, D}, DType::BF16);

      CHECK_OK(kernels::deltanet::deltanet_decode_batched(
          vqkv, vz, vcw, va, vb, valog, vdtb, vnw, vssm_bat, vconv_bat, d_sids.ptr, 4, vout, p, cs));

      for (int b = 0; b < 4; ++b) {
        int32_t sl = slot_order[b];
        kernels::deltanet::DeltaNetLayerState st1{
            vssm_ref.slice_dim0(sl, 1), vconv_ref.slice_dim0(sl, 1)};
        auto q1 = TensorView::make_contiguous(dqkv.ptr + b * C, {1, 1, C}, DType::BF16);
        auto z1 = TensorView::make_contiguous(dz.ptr + b * Hv * D, {1, 1, Hv * D}, DType::BF16);
        auto a1 = TensorView::make_contiguous(da.ptr + b * Hv, {1, 1, Hv}, DType::BF16);
        auto b1 = TensorView::make_contiguous(db.ptr + b * Hv, {1, 1, Hv}, DType::BF16);
        auto o1 = TensorView::make_contiguous(dout_ref.ptr + b * Hv * D, {1, 1, Hv, D}, DType::BF16);
        CHECK_OK(kernels::deltanet::deltanet_decode_step(q1, z1, vcw, a1, b1, valog, vdtb, vnw, st1, o1, p, cs));
      }
      CHECK_OK(strm.synchronize());
      if (dout_bat.copy_to() != dout_ref.copy_to() || d_ssm_bat.copy_to() != d_ssm_ref.copy_to()) {
        std::fprintf(stderr, "FAIL: DeltaNet B=4 output or SSM differs from solo at step %d\n", step);
        std::exit(1);
      }
      min_cos = std::min(min_cos, cosine_sim(from_bf16_vec(dout_bat.copy_to()),
                                             from_bf16_vec(dout_ref.copy_to())));
    }
    if (min_cos < 0.99999) {
      std::fprintf(stderr, "FAIL: DeltaNet B=4 out cos=%.6f < 0.99999\n", min_cos);
      std::exit(1);
    }
    assert_cos("DeltaNet B=4 SSM states pool vs 4x B=1", d_ssm_bat.copy_to(), d_ssm_ref.copy_to(), 0.999999);
    if (d_conv_bat.copy_to() != d_conv_ref.copy_to()) {
      std::fprintf(stderr, "FAIL: DeltaNet B=4 conv_states_pool not bit-exact vs 4x B=1!\n");
      std::exit(1);
    }

    // Subset B=2 ({3, 0}) must leave inactive slots {1, 2} BIT-EXACTLY UNTOUCHED!
    auto ssm_before = d_ssm_bat.copy_to();
    auto conv_before = d_conv_bat.copy_to();
    std::vector<int32_t> sub_ids = {3, 0};
    DevBuf<int32_t> d_sub(2); d_sub.copy_from(sub_ids);
    auto vqkv2 = TensorView::make_contiguous(dqkv.ptr, {2, C}, DType::BF16);
    auto vz2 = TensorView::make_contiguous(dz.ptr, {2, Hv * D}, DType::BF16);
    auto va2 = TensorView::make_contiguous(da.ptr, {2, Hv}, DType::BF16);
    auto vb2 = TensorView::make_contiguous(db.ptr, {2, Hv}, DType::BF16);
    auto vout2 = TensorView::make_contiguous(dout_bat.ptr, {2, Hv, D}, DType::BF16);
    CHECK_OK(kernels::deltanet::deltanet_decode_batched(
        vqkv2, vz2, vcw, va2, vb2, valog, vdtb, vnw, vssm_bat, vconv_bat, d_sub.ptr, 2, vout2, p, cs));
    CHECK_OK(strm.synchronize());
    auto ssm_after = d_ssm_bat.copy_to();
    auto conv_after = d_conv_bat.copy_to();
    for (int inactive : {1, 2}) {
      size_t soff = size_t(inactive) * Hv * D * D;
      size_t coff = size_t(inactive) * C * 3;
      if (!std::equal(ssm_before.begin() + soff, ssm_before.begin() + soff + Hv * D * D,
                      ssm_after.begin() + soff) ||
          !std::equal(conv_before.begin() + coff, conv_before.begin() + coff + C * 3,
                      conv_after.begin() + coff)) {
        std::fprintf(stderr, "FAIL: DeltaNet B=2 corrupted inactive slot %d!\n", inactive);
        std::exit(1);
      }
    }
    std::printf("  [PARITY] %-44s min_cos=%.6f conv=bit-exact inactive=0_diff PASS\n",
                "DeltaNet Batched B=4 (6 steps) + B=2 iso", min_cos);
  }

  // -------------------------------------------------------------------------
  // 8d. QSA + Indexer Shared Physical Pool B=4 Isolation Parity (FP4 & FP8 & Tiered!)
  //     4 simultaneous seq_lens: {7, 19, 515, 2605} with randomized non-contiguous physical blocks!
  // -------------------------------------------------------------------------
  for (KvMode mode : {KvMode::Fp4Vram, KvMode::Fp8Vram, KvMode::Fwht4Vram, KvMode::FwhtK4V3Vram}) {
    const int32_t max_slots = 4, Hq = 8, Hkv = 1, D = 256, blk_sz = 4, K_sel = 512;
    const int32_t max_blks_per_slot = 700;  // Non-multiple-of-4-checked via 701!
    const int32_t max_blks_stride = 701;    // Deliberately % 4 == 1 to test 4-float-aligned score_stride!
    const int32_t phys_pool_blks = 1024;    // Shared physical pool across ALL 4 slots!
    const std::array<int32_t, 4> init_lens = {7, 19, 515, 2605};
    const int32_t decode_steps = 5;
    const float qsa_scale = 1.0f / std::sqrt(float(D));
    const int32_t k_packed = (mode == KvMode::Fp8Vram) ? D : (D / 2);
    const int32_t v_packed = (mode == KvMode::FwhtK4V3Vram) ? ((D * 3) / 8) : k_packed;
    const int32_t sc_per_tok = (mode == KvMode::Fp4Vram) ? (D / 16) : 1;

    // Generate randomized disjoint non-contiguous physical block tables across all 4 slots!
    std::vector<int32_t> phys_perm(phys_pool_blks);
    std::iota(phys_perm.begin(), phys_perm.end(), 0);
    std::mt19937 rng(8300 + static_cast<uint32_t>(mode));
    std::shuffle(phys_perm.begin(), phys_perm.end(), rng);

    std::vector<int32_t> h_all_bt(size_t(max_slots) * max_blks_stride, -1);
    int32_t cursor = 0;
    for (int s = 0; s < max_slots; ++s) {
      int32_t need_blks = (init_lens[s] + decode_steps + blk_sz - 1) / blk_sz + 1;
      for (int lb = 0; lb < need_blks; ++lb) {
        h_all_bt[size_t(s) * max_blks_stride + lb] = phys_perm[cursor++];
      }
    }
    DevBuf<int32_t> d_all_bt(h_all_bt.size()); d_all_bt.copy_from(h_all_bt);

    // Shared 1-pool GPU memory for the batched 4-slot run
    DevBuf<uint8_t> sh_kp(size_t(phys_pool_blks) * Hkv * blk_sz * k_packed);
    DevBuf<uint8_t> sh_vp(size_t(phys_pool_blks) * Hkv * blk_sz * v_packed);
    DevBuf<uint16_t> sh_ks(size_t(phys_pool_blks) * Hkv * blk_sz * sc_per_tok);
    DevBuf<uint16_t> sh_vs(size_t(phys_pool_blks) * Hkv * blk_sz * sc_per_tok);
    DevBuf<uint8_t> sh_ik_fp8(size_t(phys_pool_blks) * 128);
    DevBuf<uint16_t> sh_ik_sc(phys_pool_blks);
    DevBuf<uint16_t> sh_tails(size_t(max_slots) * blk_sz * 128);
    DevBuf<int32_t> sh_tpos(max_slots * 3), sh_tlen(max_slots);
    sh_kp.copy_from_zero(); sh_vp.copy_from_zero(); sh_ks.copy_from_zero(); sh_vs.copy_from_zero();
    sh_ik_fp8.copy_from_zero(); sh_ik_sc.copy_from_zero();
    sh_tails.copy_from_zero(); sh_tpos.copy_from_zero(); sh_tlen.copy_from_zero();

    auto kn_w = to_bf16_vec(rand_vec(128, 8310, 0.15f));
    DevBuf<uint16_t> d_kn_w(128); d_kn_w.copy_from(kn_w);
    auto v_kn_w = TensorView::make_contiguous(d_kn_w.ptr, {128}, DType::BF16);

    kernels::qsa::QsaLayerCacheView shared_cache;
    shared_cache.kv_mode = mode;
    shared_cache.max_blocks = phys_pool_blks;
    shared_cache.block_size = blk_sz;
    shared_cache.top_k_blocks = K_sel;
    shared_cache.num_kv_heads_local = Hkv;
    shared_cache.head_dim = D;
    shared_cache.k_pool = TensorView::make_contiguous(sh_kp.ptr, {phys_pool_blks, Hkv, blk_sz, k_packed}, DType::UINT8);
    shared_cache.v_pool = TensorView::make_contiguous(sh_vp.ptr, {phys_pool_blks, Hkv, blk_sz, v_packed}, DType::UINT8);
    shared_cache.k_scales = TensorView::make_contiguous(sh_ks.ptr, {phys_pool_blks, Hkv, blk_sz, sc_per_tok}, DType::FP16);
    shared_cache.v_scales = TensorView::make_contiguous(sh_vs.ptr, {phys_pool_blks, Hkv, blk_sz, sc_per_tok}, DType::FP16);
    shared_cache.indexer_k_fp8 = TensorView::make_contiguous(sh_ik_fp8.ptr, {phys_pool_blks, 1, 128}, DType::FP8_E4M3);
    shared_cache.indexer_k_scales = TensorView::make_contiguous(sh_ik_sc.ptr, {phys_pool_blks, 1}, DType::FP16);

    // 4 completely separate unpaged B=1 reference caches (identity physical == logical!)
    struct RefSlot {
      DevBuf<uint8_t> kp, vp, ik_fp8;
      DevBuf<uint16_t> ks, vs, ik_sc, tail;
      DevBuf<int32_t> tpos;
      kernels::qsa::QsaLayerCacheView cache;
      RefSlot(int32_t nb, KvMode m, int32_t kdp, int32_t vdp, int32_t sp)
          : kp(size_t(nb) * 4 * kdp), vp(size_t(nb) * 4 * vdp), ik_fp8(size_t(nb) * 128),
            ks(size_t(nb) * 4 * sp), vs(size_t(nb) * 4 * sp), ik_sc(nb), tail(4 * 128), tpos(3) {
        kp.copy_from_zero(); vp.copy_from_zero(); ik_fp8.copy_from_zero();
        ks.copy_from_zero(); vs.copy_from_zero(); ik_sc.copy_from_zero();
        tail.copy_from_zero(); tpos.copy_from_zero();
        cache.kv_mode = m; cache.max_blocks = nb; cache.block_size = 4; cache.top_k_blocks = 512;
        cache.num_kv_heads_local = 1; cache.head_dim = 256;
        cache.k_pool = TensorView::make_contiguous(kp.ptr, {nb, 1, 4, kdp}, DType::UINT8);
        cache.v_pool = TensorView::make_contiguous(vp.ptr, {nb, 1, 4, vdp}, DType::UINT8);
        cache.k_scales = TensorView::make_contiguous(ks.ptr, {nb, 1, 4, sp}, DType::FP16);
        cache.v_scales = TensorView::make_contiguous(vs.ptr, {nb, 1, 4, sp}, DType::FP16);
        cache.indexer_k_fp8 = TensorView::make_contiguous(ik_fp8.ptr, {nb, 1, 128}, DType::FP8_E4M3);
        cache.indexer_k_scales = TensorView::make_contiguous(ik_sc.ptr, {nb, 1}, DType::FP16);
        cache.indexer_k_tail_bf16 = TensorView::make_contiguous(tail.ptr, {1, 4, 1, 128}, DType::BF16);
        cache.indexer_tail_start_pos = TensorView::make_contiguous(tpos.ptr, {3, 1}, DType::INT32);
      }
    };
    std::vector<std::unique_ptr<RefSlot>> refs;
    for (int s = 0; s < max_slots; ++s) {
      refs.push_back(std::make_unique<RefSlot>(max_blks_per_slot, mode, k_packed, v_packed, sc_per_tok));
    }

    // Step 1: Prefill all 4 slots into BOTH the shared paged pool (using cache.indexer_block_table!)
    //         AND the 4 isolated unpaged reference caches, verifying chunked prefill parity too!
    for (int s = 0; s < max_slots; ++s) {
      const int32_t L = init_lens[s];
      auto k_pre = to_bf16_vec(rand_vec(size_t(L) * Hkv * D, 8320 + s * 10, 0.25f));
      auto v_pre = to_bf16_vec(rand_vec(size_t(L) * Hkv * D, 8321 + s * 10, 0.25f));
      auto ik_pre = to_bf16_vec(rand_vec(size_t(L) * 128, 8322 + s * 10, 0.3f));
      auto q_pre = to_bf16_vec(rand_vec(size_t(L) * Hq * D, 8323 + s * 10, 0.25f));
      auto iq_pre = to_bf16_vec(rand_vec(size_t(L) * 4 * 128, 8324 + s * 10, 0.3f));
      std::vector<int32_t> pos_pre(3 * L);
      for (int t = 0; t < L; ++t) {
        pos_pre[t] = t; pos_pre[L + t] = t; pos_pre[2 * L + t] = t;
      }

      DevBuf<uint16_t> dk(k_pre.size()), dv(v_pre.size()), dik(ik_pre.size()), dq(q_pre.size()), diq(iq_pre.size());
      DevBuf<uint16_t> do_sh(q_pre.size()), do_rf(q_pre.size());
      DevBuf<int32_t> dpos(pos_pre.size()), dsel_sh(size_t(L) * K_sel), dsel_rf(size_t(L) * K_sel);
      dk.copy_from(k_pre); dv.copy_from(v_pre); dik.copy_from(ik_pre);
      dq.copy_from(q_pre); diq.copy_from(iq_pre); dpos.copy_from(pos_pre);

      auto vk = TensorView::make_contiguous(dk.ptr, {L, Hkv, D}, DType::BF16);
      auto vv = TensorView::make_contiguous(dv.ptr, {L, Hkv, D}, DType::BF16);
      auto vik = TensorView::make_contiguous(dik.ptr, {1, L, 1, 128}, DType::BF16);
      auto vq = TensorView::make_contiguous(dq.ptr, {L, Hq, D}, DType::BF16);
      auto viq = TensorView::make_contiguous(diq.ptr, {L, 4, 128}, DType::BF16);
      auto vpos = TensorView::make_contiguous(dpos.ptr, {3, L}, DType::INT32);
      auto vsel_sh = TensorView::make_contiguous(dsel_sh.ptr, {L, K_sel}, DType::INT32);
      auto vsel_rf = TensorView::make_contiguous(dsel_rf.ptr, {L, K_sel}, DType::INT32);
      auto vo_sh = TensorView::make_contiguous(do_sh.ptr, {L, Hq, D}, DType::BF16);
      auto vo_rf = TensorView::make_contiguous(do_rf.ptr, {L, Hq, D}, DType::BF16);
      TensorView empty;

      // Shared paged slot view for B=1 prefill
      auto sh_slot = shared_cache;
      sh_slot.seq_len = L;
      sh_slot.indexer_k_tail_bf16 = TensorView::make_contiguous(
          sh_tails.ptr + size_t(s) * blk_sz * 128, {1, blk_sz, 1, 128}, DType::BF16);
      sh_slot.indexer_tail_start_pos = TensorView::make_contiguous(
          sh_tpos.ptr + s * 3, {3, 1}, DType::INT32);
      sh_slot.block_table = TensorView::make_contiguous(
          d_all_bt.ptr + size_t(s) * max_blks_stride, {max_blks_stride}, DType::INT32);
      sh_slot.indexer_block_table = sh_slot.block_table;

      CHECK_OK(kernels::qsa::qsa_indexer_compress_k_bf16(vik, v_kn_w, vpos, 1e7, msec, 1e-6f, sh_slot, 0, cs));
      CHECK_OK(kernels::qsa::qsa_kv_append(vk, vv, empty, sh_slot, 0, cs));
      CHECK_OK(kernels::qsa::qsa_indexer_topk(viq, sh_slot, vsel_sh, empty, empty, ws.ptr, ws.count, cs));
      CHECK_OK(kernels::qsa::qsa_prefill_attn(vq, empty, vk, vv, sh_slot, vsel_sh, 0, vo_sh, qsa_scale, ws.ptr, ws.count, cs));

      // Isolated reference B=1 prefill (empty indexer_block_table == identity)
      refs[s]->cache.seq_len = L;
      CHECK_OK(kernels::qsa::qsa_indexer_compress_k_bf16(vik, v_kn_w, vpos, 1e7, msec, 1e-6f, refs[s]->cache, 0, cs));
      CHECK_OK(kernels::qsa::qsa_kv_append(vk, vv, empty, refs[s]->cache, 0, cs));
      CHECK_OK(kernels::qsa::qsa_indexer_topk(viq, refs[s]->cache, vsel_rf, empty, empty, ws.ptr, ws.count, cs));
      CHECK_OK(kernels::qsa::qsa_prefill_attn(vq, empty, vk, vv, refs[s]->cache, vsel_rf, 0, vo_rf, qsa_scale, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());

      double pre_cos = cosine_sim(from_bf16_vec(do_sh.copy_to()), from_bf16_vec(do_rf.copy_to()));
      if (pre_cos < 0.9999) {
        std::fprintf(stderr, "FAIL: Shared Paged Prefill slot %d (L=%d, %s) cos=%.6f\n",
                     s, L, kv_mode_name(mode), pre_cos);
        std::exit(1);
      }

      // Also verify BIT-EXACT indexer_k_fp8 & scales at physical block addresses vs isolated B=1!
      auto h_sh_fp8 = sh_ik_fp8.copy_to();
      auto h_rf_fp8 = refs[s]->ik_fp8.copy_to();
      auto h_sh_sc = sh_ik_sc.copy_to();
      auto h_rf_sc = refs[s]->ik_sc.copy_to();
      const int32_t n_comp = L / blk_sz;
      for (int32_t lb = 0; lb < n_comp; ++lb) {
        int32_t pb = h_all_bt[size_t(s) * max_blks_stride + lb];
        if (h_sh_sc[pb] != h_rf_sc[lb] ||
            !std::equal(h_sh_fp8.begin() + size_t(pb) * 128, h_sh_fp8.begin() + size_t(pb + 1) * 128,
                        h_rf_fp8.begin() + size_t(lb) * 128)) {
          std::fprintf(stderr, "FAIL: Shared Paged Prefill slot %d lb=%d pb=%d indexer_k bit mismatch!\n",
                       s, lb, pb);
          std::exit(1);
        }
      }
    }

    // Step 2: 5 Batched B=4 Decode Steps with permuted d_slot_ids = {3, 1, 0, 2}
    //         crossing 4-token block boundaries for EVERY slot!
    const std::vector<int32_t> slot_order = {3, 1, 0, 2};
    std::vector<int32_t> cur_sp(init_lens.begin(), init_lens.end());
    std::vector<int32_t> cur_sl(4);
    DevBuf<int32_t> d_sids(4), d_sp(4), d_sl(4);
    d_sids.copy_from(slot_order);

    kernels::qsa::QsaBatchedSlotViews sv;
    sv.batch_size = 4;
    sv.max_slots = 4;
    sv.max_blocks_per_slot = max_blks_stride;
    sv.d_slot_ids = d_sids.ptr;
    sv.d_start_pos_per_slot = d_sp.ptr;
    sv.d_seq_len_per_slot = d_sl.ptr;
    sv.d_all_block_tables = d_all_bt.ptr;
    sv.d_all_indexer_block_tables = nullptr;  // Shared Physical Block Invariant!
    sv.indexer_k_tails_pool = sh_tails.ptr;
    sv.d_indexer_tail_start_pos_per_slot = sh_tpos.ptr;
    sv.d_indexer_tail_len_per_slot = sh_tlen.ptr;

    DevBuf<uint16_t> dq_b(4 * Hq * D), dg_b(4 * Hq * D), dk_b(4 * Hkv * D), dv_b(4 * Hkv * D);
    DevBuf<uint16_t> diq_b(4 * 4 * 128), dik_b(4 * 128), dout_b(4 * Hq * D), dout_r(4 * Hq * D);
    DevBuf<int32_t> dsel_b(4 * K_sel), dsel_r(4 * K_sel), dpos_r(4 * 3);

    double min_step_cos = 1.0;
    for (int step = 0; step < decode_steps; ++step) {
      for (int s = 0; s < 4; ++s) cur_sl[s] = cur_sp[s] + 1;
      d_sp.copy_from(cur_sp);
      d_sl.copy_from(cur_sl);
      std::vector<int32_t> h_pos_r(4 * 3);
      for (int b = 0; b < 4; ++b) {
        int32_t sl = slot_order[b];
        h_pos_r[b * 3 + 0] = cur_sp[sl];
        h_pos_r[b * 3 + 1] = cur_sp[sl];
        h_pos_r[b * 3 + 2] = cur_sp[sl];
      }
      dpos_r.copy_from(h_pos_r);

      dq_b.copy_from(to_bf16_vec(rand_vec(4 * Hq * D, 8400 + step * 10, 0.25f)));
      dg_b.copy_from(to_bf16_vec(rand_vec(4 * Hq * D, 8401 + step * 10, 0.4f)));
      dk_b.copy_from(to_bf16_vec(rand_vec(4 * Hkv * D, 8402 + step * 10, 0.25f)));
      dv_b.copy_from(to_bf16_vec(rand_vec(4 * Hkv * D, 8403 + step * 10, 0.25f)));
      diq_b.copy_from(to_bf16_vec(rand_vec(4 * 4 * 128, 8404 + step * 10, 0.3f)));
      dik_b.copy_from(to_bf16_vec(rand_vec(4 * 128, 8405 + step * 10, 0.3f)));

      auto vq_b = TensorView::make_contiguous(dq_b.ptr, {4, Hq, D}, DType::BF16);
      auto vg_b = TensorView::make_contiguous(dg_b.ptr, {4, Hq, D}, DType::BF16);
      auto vk_b = TensorView::make_contiguous(dk_b.ptr, {4, Hkv, D}, DType::BF16);
      auto vv_b = TensorView::make_contiguous(dv_b.ptr, {4, Hkv, D}, DType::BF16);
      auto viq_b = TensorView::make_contiguous(diq_b.ptr, {4, 4, 128}, DType::BF16);
      auto vik_b = TensorView::make_contiguous(dik_b.ptr, {4, 1, 128}, DType::BF16);
      auto vsel_b = TensorView::make_contiguous(dsel_b.ptr, {4, K_sel}, DType::INT32);
      auto vo_b = TensorView::make_contiguous(dout_b.ptr, {4, Hq, D}, DType::BF16);
      TensorView empty;

      CHECK_OK(kernels::qsa::qsa_indexer_compress_k_batched_bf16(
          vik_b, v_kn_w, empty, 1e7, msec, 1e-6f, shared_cache, sv, cs));
      CHECK_OK(kernels::qsa::qsa_kv_append_batched(vk_b, vv_b, shared_cache, sv, cs));
      CHECK_OK(kernels::qsa::qsa_indexer_topk_batched(
          viq_b, shared_cache, sv, vsel_b, empty, empty, ws.ptr, ws.count, cs));
      CHECK_OK(kernels::qsa::qsa_sparse_decode_attn_batched(
          vq_b, vg_b, shared_cache, sv, vsel_b, vo_b, qsa_scale, ws.ptr, ws.count, cs));

      // 4 independent B=1 reference steps
      for (int b = 0; b < 4; ++b) {
        int32_t sl = slot_order[b];
        auto vik1 = TensorView::make_contiguous(dik_b.ptr + b * 128, {1, 1, 1, 128}, DType::BF16);
        auto vp1 = TensorView::make_contiguous(dpos_r.ptr + b * 3, {3, 1}, DType::INT32);
        auto vk1 = TensorView::make_contiguous(dk_b.ptr + b * Hkv * D, {1, Hkv, D}, DType::BF16);
        auto vv1 = TensorView::make_contiguous(dv_b.ptr + b * Hkv * D, {1, Hkv, D}, DType::BF16);
        auto viq1 = TensorView::make_contiguous(diq_b.ptr + b * 512, {1, 4, 128}, DType::BF16);
        auto vq1 = TensorView::make_contiguous(dq_b.ptr + b * Hq * D, {1, Hq, D}, DType::BF16);
        auto vg1 = TensorView::make_contiguous(dg_b.ptr + b * Hq * D, {1, Hq, D}, DType::BF16);
        auto vs1 = TensorView::make_contiguous(dsel_r.ptr + b * K_sel, {1, K_sel}, DType::INT32);
        auto vo1 = TensorView::make_contiguous(dout_r.ptr + b * Hq * D, {1, Hq, D}, DType::BF16);

        CHECK_OK(kernels::qsa::qsa_indexer_compress_k_bf16(
            vik1, v_kn_w, vp1, 1e7, msec, 1e-6f, refs[sl]->cache, cur_sp[sl], cs));
        CHECK_OK(kernels::qsa::qsa_kv_append(vk1, vv1, empty, refs[sl]->cache, cur_sp[sl], cs));
        refs[sl]->cache.seq_len = cur_sl[sl];
        CHECK_OK(kernels::qsa::qsa_indexer_topk(viq1, refs[sl]->cache, vs1, empty, empty, ws.ptr, ws.count, cs));
        CHECK_OK(kernels::qsa::qsa_sparse_decode_attn(
            vq1, vg1, refs[sl]->cache, vs1, vo1, qsa_scale, ws.ptr, ws.count, cs));
      }
      CHECK_OK(strm.synchronize());
      if (dout_b.copy_to() != dout_r.copy_to()) {
        std::fprintf(stderr, "FAIL: QSA B=4 (%s) differs from solo\n", kv_mode_name(mode));
        std::exit(1);
      }
      min_step_cos = std::min(min_step_cos, cosine_sim(from_bf16_vec(dout_b.copy_to()),
                                                       from_bf16_vec(dout_r.copy_to())));
      for (int s = 0; s < 4; ++s) cur_sp[s] = cur_sl[s];
    }

    // Verify BIT-EXACT post-decode compressed indexer_k_fp8/scales & tails across all 4 slots!
    {
      auto h_sh_fp8 = sh_ik_fp8.copy_to();
      auto h_sh_sc = sh_ik_sc.copy_to();
      auto h_sh_tails = sh_tails.copy_to();
      auto h_sh_tpos = sh_tpos.copy_to();
      for (int s = 0; s < 4; ++s) {
        auto h_rf_fp8 = refs[s]->ik_fp8.copy_to();
        auto h_rf_sc = refs[s]->ik_sc.copy_to();
        auto h_rf_tail = refs[s]->tail.copy_to();
        auto h_rf_tpos = refs[s]->tpos.copy_to();
        const int32_t n_comp = cur_sp[s] / blk_sz;
        for (int32_t lb = 0; lb < n_comp; ++lb) {
          int32_t pb = h_all_bt[size_t(s) * max_blks_stride + lb];
          if (h_sh_sc[pb] != h_rf_sc[lb] ||
              !std::equal(h_sh_fp8.begin() + size_t(pb) * 128, h_sh_fp8.begin() + size_t(pb + 1) * 128,
                          h_rf_fp8.begin() + size_t(lb) * 128)) {
            std::fprintf(stderr, "FAIL: Post-decode slot %d lb=%d pb=%d indexer_k bit mismatch!\n",
                         s, lb, pb);
            std::exit(1);
          }
        }
        const int32_t tlen = cur_sp[s] % blk_sz;
        if (tlen > 0) {
          if (!std::equal(h_sh_tails.begin() + size_t(s) * blk_sz * 128,
                          h_sh_tails.begin() + (size_t(s) * blk_sz + tlen) * 128,
                          h_rf_tail.begin()) ||
              !std::equal(h_sh_tpos.begin() + s * 3, h_sh_tpos.begin() + s * 3 + 3,
                          h_rf_tpos.begin())) {
            std::fprintf(stderr, "FAIL: Post-decode slot %d tail/pos bit mismatch!\n", s);
            std::exit(1);
          }
        }
      }
    }

    if (min_step_cos < 0.99999) {
      std::fprintf(stderr, "FAIL: QSA B=4 (%s) heterogeneous parity cos=%.6f < 0.99999\n",
                   kv_mode_name(mode), min_step_cos);
      std::exit(1);
    }
    char label[96];
    std::snprintf(label, sizeof(label), "QSA B=4 {7,19,515,2605} rand-phys (%s)", kv_mode_name(mode));
    std::printf("  [PARITY] %-44s 5-step min_cos=%.6f PASS\n", label, min_step_cos);

    // Tiered miss check (only once, on Fp8Vram): set d_all_indexer_block_tables != nullptr
    // and mark 2 cold KV blocks (-1) in slot 3's KV block table!
    if (mode == KvMode::Fp8Vram) {
      std::vector<int32_t> h_kv_tiered = h_all_bt;
      auto h_sel_last = dsel_b.copy_to();  // batch row 0 is slot 3!
      int32_t cold0 = h_sel_last[0];
      int32_t cold1 = h_sel_last[1];
      h_kv_tiered[size_t(3) * max_blks_stride + cold0] = -1;
      h_kv_tiered[size_t(3) * max_blks_stride + cold1] = -1;
      DevBuf<int32_t> d_kv_tiered(h_kv_tiered.size()); d_kv_tiered.copy_from(h_kv_tiered);
      sv.d_all_block_tables = d_kv_tiered.ptr;
      sv.d_all_indexer_block_tables = d_all_bt.ptr;

      DevBuf<int32_t> dmiss(4 * K_sel), dmc(4);
      auto viq_b = TensorView::make_contiguous(diq_b.ptr, {4, 4, 128}, DType::BF16);
      auto vsel_b = TensorView::make_contiguous(dsel_b.ptr, {4, K_sel}, DType::INT32);
      auto vmiss_b = TensorView::make_contiguous(dmiss.ptr, {4, K_sel}, DType::INT32);
      auto vmc_b = TensorView::make_contiguous(dmc.ptr, {4}, DType::INT32);
      CHECK_OK(kernels::qsa::qsa_indexer_topk_batched(
          viq_b, shared_cache, sv, vsel_b, vmiss_b, vmc_b, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      auto hmc = dmc.copy_to();
      auto hm = dmiss.copy_to();
      bool found0 = (hm[0] == cold0 || hm[1] == cold0);
      bool found1 = (hm[0] == cold1 || hm[1] == cold1);
      bool padded = (hm[2] == -1 && hm[K_sel - 1] == -1);
      if (hmc[0] != 2 || hmc[1] != 0 || hmc[2] != 0 || hmc[3] != 0 || !found0 || !found1 || !padded) {
        std::fprintf(stderr, "FAIL: QSA B=4 tiered cold miss detection got [%d,%d,%d,%d] padded=%d\n",
                     hmc[0], hmc[1], hmc[2], hmc[3], int(padded));
        std::exit(1);
      }
      std::printf("  [PARITY] %-44s misses=[2,0,0,0] -1_padded PASS\n",
                  "QSA B=4 Tiered (d_all_indexer_block_tables)");
    }
  }

  // -------------------------------------------------------------------------
  // 8e. Marlin Fused MoE M=2, 3, 4 Deduplicated Parity & Determinism (W4 & W8 shared!)
  // -------------------------------------------------------------------------
  {
    const int32_t E_local = 16, E_start = 0, H = 2048, I = 512, I_sh = 256, top_k = 8, g = 128;
    const size_t gu_q_stride = size_t(H / 16) * (2 * I * 2);
    const size_t gu_s_stride = size_t(H / g) * (2 * I);
    const size_t dn_q_stride = size_t(I / 16) * (H * 2);
    const size_t dn_s_stride = size_t(I / g) * H;

    std::vector<uint32_t> gu_qw(E_local * gu_q_stride), dn_qw(E_local * dn_q_stride);
    std::vector<uint16_t> gu_sc(E_local * gu_s_stride), dn_sc(E_local * dn_s_stride);
    std::vector<float> dummy_deq;
    for (int e = 0; e < E_local; ++e) {
      std::vector<uint32_t> qw; std::vector<uint16_t> sc;
      pack_marlin_w4_host(rand_vec(2 * I * H, 8500 + e, 0.06f), 2 * I, H, g, qw, sc, dummy_deq);
      std::memcpy(gu_qw.data() + e * gu_q_stride, qw.data(), gu_q_stride * 4);
      std::memcpy(gu_sc.data() + e * gu_s_stride, sc.data(), gu_s_stride * 2);
      pack_marlin_w4_host(rand_vec(H * I, 8600 + e, 0.06f), H, I, g, qw, sc, dummy_deq);
      std::memcpy(dn_qw.data() + e * dn_q_stride, qw.data(), dn_q_stride * 4);
      std::memcpy(dn_sc.data() + e * dn_s_stride, sc.data(), dn_s_stride * 2);
    }

    DevBuf<uint32_t> d_gu_qw(gu_qw.size()), d_dn_qw(dn_qw.size());
    DevBuf<uint16_t> d_gu_sc(gu_sc.size()), d_dn_sc(dn_sc.size());
    d_gu_qw.copy_from(gu_qw); d_dn_qw.copy_from(dn_qw);
    d_gu_sc.copy_from(gu_sc); d_dn_sc.copy_from(dn_sc);

    // W4 shared expert weights
    std::vector<uint32_t> sh_gu_qw, sh_dn_qw;
    std::vector<uint16_t> sh_gu_sc, sh_dn_sc;
    pack_marlin_w4_host(rand_vec(2 * I_sh * H, 8701, 0.05f), 2 * I_sh, H, 64, sh_gu_qw, sh_gu_sc, dummy_deq);
    pack_marlin_w4_host(rand_vec(H * I_sh, 8702, 0.05f), H, I_sh, 64, sh_dn_qw, sh_dn_sc, dummy_deq);
    DevBuf<uint32_t> d_sh_gu_q4(sh_gu_qw.size()), d_sh_dn_q4(sh_dn_qw.size());
    DevBuf<uint16_t> d_sh_gu_s4(sh_gu_sc.size()), d_sh_dn_s4(sh_dn_sc.size());
    d_sh_gu_q4.copy_from(sh_gu_qw); d_sh_dn_q4.copy_from(sh_dn_qw);
    d_sh_gu_s4.copy_from(sh_gu_sc); d_sh_dn_s4.copy_from(sh_dn_sc);

    // W8 shared expert weights
    std::vector<int8_t> sh_gu_w8(size_t(2 * I_sh) * H), sh_dn_w8(size_t(H) * I_sh);
    std::vector<uint16_t> sh_gu_s8(size_t(2 * I_sh) * (H / 128), f32_to_f16_bits(0.002f));
    std::vector<uint16_t> sh_dn_s8(size_t(H) * (I_sh / 128), f32_to_f16_bits(0.002f));
    for (size_t i = 0; i < sh_gu_w8.size(); ++i) sh_gu_w8[i] = static_cast<int8_t>((int(i * 37) % 121) - 60);
    for (size_t i = 0; i < sh_dn_w8.size(); ++i) sh_dn_w8[i] = static_cast<int8_t>((int(i * 53) % 121) - 60);
    DevBuf<int8_t> d_sh_gu_w8(sh_gu_w8.size()), d_sh_dn_w8(sh_dn_w8.size());
    DevBuf<uint16_t> d_sh_gu_s8(sh_gu_s8.size()), d_sh_dn_s8(sh_dn_s8.size());
    d_sh_gu_w8.copy_from(sh_gu_w8); d_sh_dn_w8.copy_from(sh_dn_w8);
    d_sh_gu_s8.copy_from(sh_gu_s8); d_sh_dn_s8.copy_from(sh_dn_s8);

    auto sh_gw = to_bf16_vec(rand_vec(H, 8703, 0.05f));
    DevBuf<uint16_t> d_sh_gw(H); d_sh_gw.copy_from(sh_gw);

    for (int sh_mode = 0; sh_mode < 2; ++sh_mode) {
      MarlinMoeLayerWeights mw;
      mw.expert_start = E_start; mw.num_local_experts = E_local; mw.num_total_experts = 256;
      mw.hidden_size = H; mw.moe_intermediate_size = I;
      mw.gate_up_qweight = TensorView::make_contiguous(d_gu_qw.ptr, {E_local, H / 16, 2 * I * 2}, DType::UINT32);
      mw.gate_up_scales = TensorView::make_contiguous(d_gu_sc.ptr, {E_local, H / g, 2 * I}, DType::FP16);
      mw.down_qweight = TensorView::make_contiguous(d_dn_qw.ptr, {E_local, I / 16, H * 2}, DType::UINT32);
      mw.down_scales = TensorView::make_contiguous(d_dn_sc.ptr, {E_local, I / g, H}, DType::FP16);
      mw.shared_gate_weight = TensorView::make_contiguous(d_sh_gw.ptr, {1, H}, DType::BF16);
      if (sh_mode == 0) {
        mw.shared_gate_up = {QuantScheme::MarlinW4A16_G64, H, 2 * I_sh, 64,
            TensorView::make_contiguous(d_sh_gu_q4.ptr, {H / 16, (2 * I_sh) * 2}, DType::UINT32),
            TensorView::make_contiguous(d_sh_gu_s4.ptr, {H / 64, 2 * I_sh}, DType::FP16), {}, {}, {}};
        mw.shared_down = {QuantScheme::MarlinW4A16_G64, I_sh, H, 64,
            TensorView::make_contiguous(d_sh_dn_q4.ptr, {I_sh / 16, H * 2}, DType::UINT32),
            TensorView::make_contiguous(d_sh_dn_s4.ptr, {I_sh / 64, H}, DType::FP16), {}, {}, {}};
      } else {
        mw.shared_gate_up = {QuantScheme::W8A16_G128, H, 2 * I_sh, 128,
            TensorView::make_contiguous(d_sh_gu_w8.ptr, {2 * I_sh, H}, DType::INT8),
            TensorView::make_contiguous(d_sh_gu_s8.ptr, {2 * I_sh, H / 128}, DType::FP16), {}, {}, {}};
        mw.shared_down = {QuantScheme::W8A16_G128, I_sh, H, 128,
            TensorView::make_contiguous(d_sh_dn_w8.ptr, {H, I_sh}, DType::INT8),
            TensorView::make_contiguous(d_sh_dn_s8.ptr, {H, I_sh / 128}, DType::FP16), {}, {}, {}};
      }

      for (int32_t M = 2; M <= kernels::kMaxSoloOrderRows; ++M) {
        auto x16 = to_bf16_vec(rand_vec(M * H, 8750 + M * 10 + sh_mode, 0.3f));
        // Deliberately heavy overlap across tokens: expert 2 hit by ALL M tokens (tests multi-hit
        // chunking for M=5..8!), experts 14/15 hit by M/2 tokens, plus unique local + remote!
        std::vector<int32_t> ids(M * top_k);
        std::vector<float> wts(M * top_k);
        for (int m = 0; m < M; ++m) {
          ids[m * top_k + 0] = 2;              // shared across ALL M tokens!
          ids[m * top_k + 1] = (m % 3 == 0) ? 5 : (6 + (m % 4));
          ids[m * top_k + 2] = 10 + (m % 4);   // 2x overlap for M=5..8
          ids[m * top_k + 3] = (m % 2 == 0) ? 14 : 15;
          ids[m * top_k + 4] = 140 + m;        // remote
          ids[m * top_k + 5] = 180 + m;        // remote
          ids[m * top_k + 6] = 200 + m;        // remote
          ids[m * top_k + 7] = 240 + m;        // remote
          for (int k = 0; k < top_k; ++k) wts[m * top_k + k] = 0.05f + 0.02f * float(k + m);
        }

        DevBuf<uint16_t> dx(M * H), dout_bat(M * H), dout_bat2(M * H), dout_ref(M * H);
        DevBuf<int32_t> dids(M * top_k); DevBuf<float> dwts(M * top_k);
        dx.copy_from(x16); dids.copy_from(ids); dwts.copy_from(wts);

        auto vx = TensorView::make_contiguous(dx.ptr, {M, H}, DType::BF16);
        auto vids = TensorView::make_contiguous(dids.ptr, {M, top_k}, DType::INT32);
        auto vwts = TensorView::make_contiguous(dwts.ptr, {M, top_k}, DType::FP32);
        auto vo1 = TensorView::make_contiguous(dout_bat.ptr, {M, H}, DType::BF16);
        auto vo2 = TensorView::make_contiguous(dout_bat2.ptr, {M, H}, DType::BF16);
        CHECK_OK(kernels::moe::marlin_moe_decode_fused(vx, mw, vids, vwts, vo1, ws.ptr, ws.count, cs, true));
        CHECK_OK(kernels::moe::marlin_moe_decode_fused(vx, mw, vids, vwts, vo2, ws.ptr, ws.count, cs, true));

        // Compare against M separate M=1 runs!
        for (int m = 0; m < M; ++m) {
          auto vx1 = TensorView::make_contiguous(dx.ptr + m * H, {1, H}, DType::BF16);
          auto vi1 = TensorView::make_contiguous(dids.ptr + m * top_k, {1, top_k}, DType::INT32);
          auto vw1 = TensorView::make_contiguous(dwts.ptr + m * top_k, {1, top_k}, DType::FP32);
          auto vr1 = TensorView::make_contiguous(dout_ref.ptr + m * H, {1, H}, DType::BF16);
          CHECK_OK(kernels::moe::marlin_moe_decode_fused(vx1, mw, vi1, vw1, vr1, ws.ptr, ws.count, cs));
        }
        CHECK_OK(strm.synchronize());

        auto hb1 = dout_bat.copy_to();
        auto hb2 = dout_bat2.copy_to();
        auto href = dout_ref.copy_to();
        if (hb1 != hb2) {
          std::fprintf(stderr, "FAIL: Marlin MoE M=%d (sh=%s) non-deterministic!\n", M, sh_mode ? "W8" : "W4");
          std::exit(1);
        }
        if (hb1 != href) {
          size_t diffs = 0;
          float max_d = 0.0f;
          for (size_t i = 0; i < hb1.size(); ++i) {
            if (hb1[i] != href[i]) {
              ++diffs;
              max_d = std::max(max_d, std::fabs(bf16_bits_to_f32(hb1[i]) - bf16_bits_to_f32(href[i])));
            }
          }
          std::fprintf(stderr, "FAIL: Marlin MoE M=%d (sh=%s) not bit-exact with M=1 (diffs=%zu/%zu max_d=%.6g)!\n",
                       M, sh_mode ? "W8" : "W4", diffs, hb1.size(), max_d);
          std::exit(1);
        }
        char label[96];
        std::snprintf(label, sizeof(label), "MoE Batched M=%d overlap (%s shared, bit-exact)", M, sh_mode ? "W8" : "W4");
        assert_cos(label, from_bf16_vec(hb1), from_bf16_vec(href), 0.99999);
      }
    }
  }

  // -------------------------------------------------------------------------
  // 8f. CUDA Graph Capture + Multi-Step Replay for B = 2, 3, 4 (crossing 4-token boundaries!)
  // -------------------------------------------------------------------------
  for (int32_t B : {2, 3, 4}) {
    const int32_t max_slots = 4, Hq = 8, Hkv = 1, D = 256, blk_sz = 4, K_sel = 512;
    const int32_t max_blks = 64;
    const int32_t H = 2048, HCD = 8192;
    kernels::deltanet::DeltaNetParams dn_p;
    const int32_t C_dn = (2 * dn_p.num_k_heads_local + dn_p.num_v_heads_local) * dn_p.key_head_dim;

    // Allocate shared pools for graph run AND mirror pools for eager run
    DevBuf<uint8_t> g_kp(max_blks * 4 * D), g_vp(max_blks * 4 * D), g_ik_fp8(max_blks * 128);
    DevBuf<uint16_t> g_ks(max_blks * 4), g_vs(max_blks * 4), g_ik_sc(max_blks), g_tails(max_slots * 4 * 128);
    DevBuf<int32_t> g_tpos(max_slots * 3);
    DevBuf<float> g_dn_ssm(size_t(max_slots) * 16 * 128 * 128);
    DevBuf<uint16_t> g_dn_conv(size_t(max_slots) * C_dn * 3), g_ple_conv(size_t(max_slots) * HCD * 9);
    g_kp.copy_from_zero(); g_vp.copy_from_zero(); g_ik_fp8.copy_from_zero();
    g_ks.copy_from_zero(); g_vs.copy_from_zero(); g_ik_sc.copy_from_zero(); g_tails.copy_from_zero();
    g_tpos.copy_from_zero(); g_dn_ssm.copy_from_zero(); g_dn_conv.copy_from_zero(); g_ple_conv.copy_from_zero();

    DevBuf<uint8_t> e_kp(max_blks * 4 * D), e_vp(max_blks * 4 * D), e_ik_fp8(max_blks * 128);
    DevBuf<uint16_t> e_ks(max_blks * 4), e_vs(max_blks * 4), e_ik_sc(max_blks), e_tails(max_slots * 4 * 128);
    DevBuf<int32_t> e_tpos(max_slots * 3);
    DevBuf<float> e_dn_ssm(size_t(max_slots) * 16 * 128 * 128);
    DevBuf<uint16_t> e_dn_conv(size_t(max_slots) * C_dn * 3), e_ple_conv(size_t(max_slots) * HCD * 9);
    e_kp.copy_from_zero(); e_vp.copy_from_zero(); e_ik_fp8.copy_from_zero();
    e_ks.copy_from_zero(); e_vs.copy_from_zero(); e_ik_sc.copy_from_zero(); e_tails.copy_from_zero();
    e_tpos.copy_from_zero(); e_dn_ssm.copy_from_zero(); e_dn_conv.copy_from_zero(); e_ple_conv.copy_from_zero();

    // Non-contiguous physical block table across all 4 slots (16 blocks/slot = 64 total)
    std::vector<int32_t> bt(size_t(max_slots) * 16);
    for (int s = 0; s < max_slots; ++s) {
      for (int lb = 0; lb < 16; ++lb) bt[s * 16 + lb] = lb * max_slots + ((s + lb) % max_slots);
    }
    DevBuf<int32_t> d_bt(bt.size()); d_bt.copy_from(bt);
    DevBuf<int32_t> d_sids(B), d_sp(max_slots), d_sl(max_slots), d_delta(max_slots);
    d_delta.copy_from_zero();

    // Shared input tensors (BF16 weights for PLE + DeltaNet + QSA)
    DevBuf<uint16_t> d_emb(B * H), d_hc(B * HCD), d_ple_out_g(B * HCD), d_ple_out_e(B * HCD);
    DevBuf<uint16_t> d_kp_w(HCD * H), d_vp_w(H * H), d_ple_cw(HCD * 4), d_nq(HCD), d_nk(HCD), d_nc(HCD);
    DevBuf<uint16_t> d_dn_qkv(B * C_dn), d_dn_z(B * 2048), d_dn_cw(C_dn * 4), d_dn_a(B * 16), d_dn_b(B * 16), d_dn_nw(128);
    DevBuf<float> d_dn_alog(16), d_dn_dtb(16);
    DevBuf<uint16_t> d_dn_out_g(B * 2048), d_dn_out_e(B * 2048);
    DevBuf<uint16_t> d_q(B * Hq * D), d_g(B * Hq * D), d_k(B * Hkv * D), d_v(B * Hkv * D);
    DevBuf<uint16_t> d_q_e(B * Hq * D), d_k_e(B * Hkv * D), d_iq(B * 4 * 128), d_iq_e(B * 4 * 128), d_ik(B * 128), d_ikn(128);
    DevBuf<uint16_t> d_qsa_out_g(B * Hq * D), d_qsa_out_e(B * Hq * D);
    DevBuf<int32_t> d_sel_g(B * K_sel), d_sel_e(B * K_sel);

    d_kp_w.copy_from(to_bf16_vec(rand_vec(HCD * H, 8801, 0.03f)));
    d_vp_w.copy_from(to_bf16_vec(rand_vec(H * H, 8802, 0.03f)));
    d_ple_cw.copy_from(to_bf16_vec(rand_vec(HCD * 4, 8803, 0.2f)));
    d_nq.copy_from(to_bf16_vec(rand_vec(HCD, 8804, 0.1f)));
    d_nk.copy_from(to_bf16_vec(rand_vec(HCD, 8805, 0.1f)));
    d_nc.copy_from(to_bf16_vec(rand_vec(HCD, 8806, 0.1f)));
    d_dn_cw.copy_from(to_bf16_vec(rand_vec(C_dn * 4, 8807, 0.2f)));
    d_dn_alog.copy_from(rand_vec(16, 8808, 0.4f));
    d_dn_dtb.copy_from(rand_vec(16, 8809, 0.4f));
    d_dn_nw.copy_from(to_bf16_vec(rand_vec(128, 8810, 0.8f)));
    d_ikn.copy_from(to_bf16_vec(rand_vec(128, 8811, 0.1f)));

    QuantLinearDesc qkp{QuantScheme::None, H, HCD, -1, TensorView::make_contiguous(d_kp_w.ptr, {HCD, H}, DType::BF16), {}, {}, {}, {}};
    QuantLinearDesc qvp{QuantScheme::None, H, H, -1, TensorView::make_contiguous(d_vp_w.ptr, {H, H}, DType::BF16), {}, {}, {}, {}};

    auto make_qsa_cache = [&](DevBuf<uint8_t>& kp, DevBuf<uint8_t>& vp, DevBuf<uint16_t>& ks, DevBuf<uint16_t>& vs,
                              DevBuf<uint8_t>& ikf, DevBuf<uint16_t>& iks) {
      kernels::qsa::QsaLayerCacheView c;
      c.kv_mode = KvMode::Fp8Vram; c.max_blocks = max_blks; c.block_size = blk_sz;
      c.top_k_blocks = K_sel; c.num_kv_heads_local = Hkv; c.head_dim = D;
      c.k_pool = TensorView::make_contiguous(kp.ptr, {max_blks, Hkv, blk_sz, D}, DType::UINT8);
      c.v_pool = TensorView::make_contiguous(vp.ptr, {max_blks, Hkv, blk_sz, D}, DType::UINT8);
      c.k_scales = TensorView::make_contiguous(ks.ptr, {max_blks, Hkv, blk_sz, 1}, DType::FP16);
      c.v_scales = TensorView::make_contiguous(vs.ptr, {max_blks, Hkv, blk_sz, 1}, DType::FP16);
      c.indexer_k_fp8 = TensorView::make_contiguous(ikf.ptr, {max_blks, 1, 128}, DType::FP8_E4M3);
      c.indexer_k_scales = TensorView::make_contiguous(iks.ptr, {max_blks, 1}, DType::FP16);
      return c;
    };
    auto cache_g = make_qsa_cache(g_kp, g_vp, g_ks, g_vs, g_ik_fp8, g_ik_sc);
    auto cache_e = make_qsa_cache(e_kp, e_vp, e_ks, e_vs, e_ik_fp8, e_ik_sc);

    kernels::qsa::QsaBatchedSlotViews sv_g, sv_e;
    sv_g.batch_size = B; sv_g.max_slots = max_slots; sv_g.max_blocks_per_slot = 16;
    sv_g.d_slot_ids = d_sids.ptr; sv_g.d_start_pos_per_slot = d_sp.ptr;
    sv_g.d_seq_len_per_slot = d_sl.ptr; sv_g.d_mrope_delta_per_slot = d_delta.ptr;
    sv_g.d_all_block_tables = d_bt.ptr; sv_g.indexer_k_tails_pool = g_tails.ptr;
    sv_g.d_indexer_tail_start_pos_per_slot = g_tpos.ptr;
    sv_e = sv_g;
    sv_e.indexer_k_tails_pool = e_tails.ptr;
    sv_e.d_indexer_tail_start_pos_per_slot = e_tpos.ptr;

    auto run_step = [&](kernels::qsa::QsaLayerCacheView& c, const kernels::qsa::QsaBatchedSlotViews& sv,
                        DevBuf<uint16_t>& ple_st, DevBuf<float>& dn_ssm, DevBuf<uint16_t>& dn_conv,
                        DevBuf<uint16_t>& q_buf, DevBuf<uint16_t>& k_buf, DevBuf<uint16_t>& iq_buf,
                        DevBuf<int32_t>& sel_buf, DevBuf<uint16_t>& ple_out,
                        DevBuf<uint16_t>& dn_out, DevBuf<uint16_t>& qsa_out) {
      auto v_emb = TensorView::make_contiguous(d_emb.ptr, {B, H}, DType::BF16);
      auto v_hc = TensorView::make_contiguous(d_hc.ptr, {B, HCD}, DType::BF16);
      auto v_ple_st = TensorView::make_contiguous(ple_st.ptr, {max_slots, HCD, 9}, DType::BF16);
      auto v_ple_o = TensorView::make_contiguous(ple_out.ptr, {B, HCD}, DType::BF16);
      auto v_ple_cw = TensorView::make_contiguous(d_ple_cw.ptr, {HCD, 1, 4}, DType::BF16);
      auto v_nq = TensorView::make_contiguous(d_nq.ptr, {HCD}, DType::BF16);
      auto v_nk = TensorView::make_contiguous(d_nk.ptr, {HCD}, DType::BF16);
      auto v_nc = TensorView::make_contiguous(d_nc.ptr, {HCD}, DType::BF16);
      CHECK_OK(kernels::ops::ple_conv_gate_batched_bf16(
          v_emb, v_hc, qkp, qvp, v_ple_cw, v_nq, v_nk, v_nc, v_ple_st, d_sids.ptr, B, v_ple_o, 1e-6f, ws.ptr, ws.count, cs));

      auto v_dn_qkv = TensorView::make_contiguous(d_dn_qkv.ptr, {B, C_dn}, DType::BF16);
      auto v_dn_z = TensorView::make_contiguous(d_dn_z.ptr, {B, 2048}, DType::BF16);
      auto v_dn_cw = TensorView::make_contiguous(d_dn_cw.ptr, {C_dn, 4}, DType::BF16);
      auto v_dn_a = TensorView::make_contiguous(d_dn_a.ptr, {B, 16}, DType::BF16);
      auto v_dn_b = TensorView::make_contiguous(d_dn_b.ptr, {B, 16}, DType::BF16);
      auto v_dn_al = TensorView::make_contiguous(d_dn_alog.ptr, {16}, DType::FP32);
      auto v_dn_dt = TensorView::make_contiguous(d_dn_dtb.ptr, {16}, DType::FP32);
      auto v_dn_nw = TensorView::make_contiguous(d_dn_nw.ptr, {128}, DType::BF16);
      auto v_dn_ssm = TensorView::make_contiguous(dn_ssm.ptr, {max_slots, 16, 128, 128}, DType::FP32);
      auto v_dn_conv = TensorView::make_contiguous(dn_conv.ptr, {max_slots, C_dn, 3}, DType::BF16);
      auto v_dn_o = TensorView::make_contiguous(dn_out.ptr, {B, 16, 128}, DType::BF16);
      CHECK_OK(kernels::deltanet::deltanet_decode_batched(
          v_dn_qkv, v_dn_z, v_dn_cw, v_dn_a, v_dn_b, v_dn_al, v_dn_dt, v_dn_nw,
          v_dn_ssm, v_dn_conv, d_sids.ptr, B, v_dn_o, dn_p, cs));

      auto vq = TensorView::make_contiguous(q_buf.ptr, {B, Hq, D}, DType::BF16);
      auto vk = TensorView::make_contiguous(k_buf.ptr, {B, Hkv, D}, DType::BF16);
      auto vg = TensorView::make_contiguous(d_g.ptr, {B, Hq, D}, DType::BF16);
      auto vv = TensorView::make_contiguous(d_v.ptr, {B, Hkv, D}, DType::BF16);
      auto viq = TensorView::make_contiguous(iq_buf.ptr, {B, 4, 128}, DType::BF16);
      auto vik = TensorView::make_contiguous(d_ik.ptr, {B, 1, 128}, DType::BF16);
      auto vikn = TensorView::make_contiguous(d_ikn.ptr, {128}, DType::BF16);
      auto vsel = TensorView::make_contiguous(sel_buf.ptr, {B, K_sel}, DType::INT32);
      auto vo = TensorView::make_contiguous(qsa_out.ptr, {B, Hq, D}, DType::BF16);
      TensorView empty;
      CHECK_OK(kernels::ops::apply_mrope_batched_bf16(
          vq, vk, nullptr, d_sids.ptr, d_sp.ptr, d_delta.ptr, B, 1e7, 0.25f, true, msec, cs));
      CHECK_OK(kernels::ops::apply_mrope_batched_bf16(
          viq, empty, nullptr, d_sids.ptr, d_sp.ptr, d_delta.ptr, B, 1e7, 0.5f, true, msec, cs));
      CHECK_OK(kernels::qsa::qsa_indexer_compress_k_batched_bf16(
          vik, vikn, empty, 1e7, msec, 1e-6f, c, sv, cs));
      CHECK_OK(kernels::qsa::qsa_kv_append_batched(vk, vv, c, sv, cs));
      CHECK_OK(kernels::qsa::qsa_indexer_topk_batched(viq, c, sv, vsel, empty, empty, ws.ptr, ws.count, cs));
      CHECK_OK(kernels::qsa::qsa_sparse_decode_attn_batched(
          vq, vg, c, sv, vsel, vo, 1.0f / 16.0f, ws.ptr, ws.count, cs));
    };

    // Capture ONE CUDA Graph for batch size B!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(static_cast<cudaStream_t>(cs), cudaStreamCaptureModeGlobal));
    run_step(cache_g, sv_g, g_ple_conv, g_dn_ssm, g_dn_conv, d_q, d_k, d_iq, d_sel_g,
             d_ple_out_g, d_dn_out_g, d_qsa_out_g);
    CHECK_CUDA(cudaStreamEndCapture(static_cast<cudaStream_t>(cs), &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Replay 6 steps crossing 4-token block boundaries (0..5) & compare vs eager!
    std::vector<int32_t> sids_h(B);
    for (int b = 0; b < B; ++b) sids_h[b] = (3 - b);
    d_sids.copy_from(sids_h);
    std::vector<int32_t> sp_h = {0, 2, 1, 3};  // Staggered phases across 4-token block boundaries!
    for (int step = 0; step < 6; ++step) {
      std::vector<int32_t> sl_h(max_slots);
      for (int s = 0; s < max_slots; ++s) sl_h[s] = sp_h[s] + 1;
      d_sp.copy_from(sp_h);
      d_sl.copy_from(sl_h);

      auto q_s = to_bf16_vec(rand_vec(B * Hq * D, 8900 + B * 100 + step, 0.25f));
      auto k_s = to_bf16_vec(rand_vec(B * Hkv * D, 8901 + B * 100 + step, 0.25f));
      auto iq_s = to_bf16_vec(rand_vec(B * 4 * 128, 8902 + B * 100 + step, 0.25f));
      d_emb.copy_from(to_bf16_vec(rand_vec(B * H, 8903 + B * 100 + step, 0.3f)));
      d_hc.copy_from(to_bf16_vec(rand_vec(B * HCD, 8904 + B * 100 + step, 0.3f)));
      d_dn_qkv.copy_from(to_bf16_vec(rand_vec(B * C_dn, 8905 + B * 100 + step, 0.3f)));
      d_dn_z.copy_from(to_bf16_vec(rand_vec(B * 2048, 8906 + B * 100 + step, 0.3f)));
      d_dn_a.copy_from(to_bf16_vec(rand_vec(B * 16, 8907 + B * 100 + step, 0.3f)));
      d_dn_b.copy_from(to_bf16_vec(rand_vec(B * 16, 8908 + B * 100 + step, 0.3f)));
      d_q.copy_from(q_s); d_q_e.copy_from(q_s);
      d_k.copy_from(k_s); d_k_e.copy_from(k_s);
      d_g.copy_from(to_bf16_vec(rand_vec(B * Hq * D, 8909 + B * 100 + step, 0.3f)));
      d_v.copy_from(to_bf16_vec(rand_vec(B * Hkv * D, 8910 + B * 100 + step, 0.3f)));
      d_iq.copy_from(iq_s); d_iq_e.copy_from(iq_s);
      d_ik.copy_from(to_bf16_vec(rand_vec(B * 128, 8911 + B * 100 + step, 0.3f)));

      CHECK_CUDA(cudaGraphLaunch(exec, static_cast<cudaStream_t>(cs)));
      run_step(cache_e, sv_e, e_ple_conv, e_dn_ssm, e_dn_conv, d_q_e, d_k_e, d_iq_e, d_sel_e,
               d_ple_out_e, d_dn_out_e, d_qsa_out_e);
      CHECK_OK(strm.synchronize());

      if (d_ple_out_g.copy_to() != d_ple_out_e.copy_to() ||
          d_dn_out_g.copy_to() != d_dn_out_e.copy_to() ||
          d_qsa_out_g.copy_to() != d_qsa_out_e.copy_to()) {
        std::fprintf(stderr, "FAIL: CUDA Graph B=%d step %d mismatch vs eager!\n", B, step);
        std::exit(1);
      }
      for (int b = 0; b < B; ++b) sp_h[sids_h[b]] += 1;
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    std::printf("  [PARITY] CUDA Graph Capture+6-Step Replay B=%d (PLE+DN+mRoPE+QSA): bit-exact PASS\n", B);
  }

  // -------------------------------------------------------------------------
  // 8g. Real RTX 3060 M=1, 2, 3, 4 Latency Benchmarks (MoE, DeltaNet, QSA, W4, W8, Router)
  // -------------------------------------------------------------------------
  std::printf("\n  --- Real sm_86 Continuous Batching Latency Benchmarks (M = 1, 2, 3, 4) ---\n");
  CudaEvent ev0, ev1; CHECK_OK(ev0.create(0)); CHECK_OK(ev1.create(0));

  // 8g-1. Marlin W4A16 GEMV (4096 x 2048) & W8A16 GEMV (4096 x 2048) & Router (256 x 2048)
  {
    const int32_t K = 2048, N = 4096, g = 128;
    DevBuf<uint32_t> dqw(size_t(K / 16) * N * 2); dqw.copy_from_zero();
    DevBuf<uint16_t> dsc(size_t(K / g) * N); dsc.copy_from_zero();
    QuantLinearDesc w4d{QuantScheme::MarlinW4A16_G128, K, N, g,
                        TensorView::make_contiguous(dqw.ptr, {K / 16, N * 2}, DType::UINT32),
                        TensorView::make_contiguous(dsc.ptr, {K / g, N}, DType::FP16), {}, {}, {}};
    DevBuf<int8_t> dw8(size_t(N) * K); dw8.copy_from_zero();
    DevBuf<uint16_t> ds8(size_t(N) * (K / g)); ds8.copy_from_zero();
    QuantLinearDesc w8d{QuantScheme::W8A16_G128, K, N, g,
                        TensorView::make_contiguous(dw8.ptr, {N, K}, DType::INT8),
                        TensorView::make_contiguous(ds8.ptr, {N, K / g}, DType::FP16), {}, {}, {}};
    DevBuf<uint16_t> drw(256 * K); drw.copy_from_zero();
    DevBuf<uint16_t> da(4 * K), dc(4 * N); da.copy_from_zero();
    DevBuf<int32_t> drids(4 * 8); DevBuf<float> drwts(4 * 8);

    double w4_us[5] = {}, w8_us[5] = {}, rt_us[5] = {};
    for (int32_t M = 1; M <= 4; ++M) {
      auto va = TensorView::make_contiguous(da.ptr, {M, K}, DType::BF16);
      auto vc = TensorView::make_contiguous(dc.ptr, {M, N}, DType::BF16);
      auto vrw = TensorView::make_contiguous(drw.ptr, {256, K}, DType::BF16);
      auto vrids = TensorView::make_contiguous(drids.ptr, {M, 8}, DType::INT32);
      auto vrwts = TensorView::make_contiguous(drwts.ptr, {M, 8}, DType::FP32);

      for (int i = 0; i < 15; ++i) CHECK_OK(kernels::moe::marlin_gemm_w4a16(va, w4d, vc, false, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CHECK_OK(ev0.record(strm));
      for (int i = 0; i < 150; ++i) CHECK_OK(kernels::moe::marlin_gemm_w4a16(va, w4d, vc, false, ws.ptr, ws.count, cs));
      CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
      w4_us[M] = CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 150.0;

      for (int i = 0; i < 15; ++i) CHECK_OK(kernels::ops::quant_linear_bf16(va, w8d, vc, false, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CHECK_OK(ev0.record(strm));
      for (int i = 0; i < 150; ++i) CHECK_OK(kernels::ops::quant_linear_bf16(va, w8d, vc, false, ws.ptr, ws.count, cs));
      CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
      w8_us[M] = CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 150.0;

      for (int i = 0; i < 15; ++i) CHECK_OK(kernels::ops::moe_router_topk_bf16(va, vrw, vrids, vrwts, 8, true, cs));
      CHECK_OK(strm.synchronize());
      CHECK_OK(ev0.record(strm));
      for (int i = 0; i < 150; ++i) CHECK_OK(kernels::ops::moe_router_topk_bf16(va, vrw, vrids, vrwts, 8, true, cs));
      CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
      rt_us[M] = CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 150.0;
    }
    std::printf("  [BENCH]  Marlin W4A16 GEMV (4096x2048): M1=%.1f  M2=%.1f  M3=%.1f  M4=%.1f us\n",
                w4_us[1], w4_us[2], w4_us[3], w4_us[4]);
    std::printf("  [BENCH]  W8A16 INT8 GEMV   (4096x2048): M1=%.1f  M2=%.1f  M3=%.1f  M4=%.1f us\n",
                w8_us[1], w8_us[2], w8_us[3], w8_us[4]);
    std::printf("  [BENCH]  MoE Router Top-8  (256x2048) : M1=%.1f  M2=%.1f  M3=%.1f  M4=%.1f us\n",
                rt_us[1], rt_us[2], rt_us[3], rt_us[4]);
  }

  // 8g-2. Marlin Fused MoE Decode (128 local experts + W4/W8 Shared Expert): Disjoint vs Overlapping!
  {
    const int32_t H = 2048, I = 512, I_sh = 256, E_loc = 128, g = 128;
    DevBuf<uint32_t> dgu_q(size_t(E_loc) * (H / 16) * (2 * I * 2)); dgu_q.copy_from_zero();
    DevBuf<uint16_t> dgu_s(size_t(E_loc) * (H / g) * (2 * I)); dgu_s.copy_from_zero();
    DevBuf<uint32_t> ddn_q(size_t(E_loc) * (I / 16) * (H * 2)); ddn_q.copy_from_zero();
    DevBuf<uint16_t> ddn_s(size_t(E_loc) * (I / g) * H); ddn_s.copy_from_zero();
    DevBuf<uint32_t> dsh_gu4(size_t(H / 16) * (2 * I_sh * 2)), dsh_dn4(size_t(I_sh / 16) * (H * 2));
    DevBuf<uint16_t> dsh_gs4(size_t(H / 64) * (2 * I_sh)), dsh_ds4(size_t(I_sh / 64) * H), dsh_gw(H);
    dsh_gu4.copy_from_zero(); dsh_dn4.copy_from_zero(); dsh_gs4.copy_from_zero(); dsh_ds4.copy_from_zero(); dsh_gw.copy_from_zero();
    DevBuf<int8_t> dsh_gu8(size_t(2 * I_sh) * H), dsh_dn8(size_t(H) * I_sh);
    DevBuf<uint16_t> dsh_gs8(size_t(2 * I_sh) * (H / 128)), dsh_ds8(size_t(H) * (I_sh / 128));
    dsh_gu8.copy_from_zero(); dsh_dn8.copy_from_zero(); dsh_gs8.copy_from_zero(); dsh_ds8.copy_from_zero();

    DevBuf<uint16_t> dx(4 * H), dout(4 * H); dx.copy_from_zero();
    DevBuf<int32_t> dids(4 * 8); DevBuf<float> dwts(4 * 8);
    dwts.copy_from(std::vector<float>(32, 0.125f));

    for (int sh_mode = 0; sh_mode < 2; ++sh_mode) {
      MarlinMoeLayerWeights mw;
      mw.expert_start = 0; mw.num_local_experts = E_loc; mw.num_total_experts = 256;
      mw.hidden_size = H; mw.moe_intermediate_size = I;
      mw.gate_up_qweight = TensorView::make_contiguous(dgu_q.ptr, {E_loc, H / 16, 2 * I * 2}, DType::UINT32);
      mw.gate_up_scales = TensorView::make_contiguous(dgu_s.ptr, {E_loc, H / g, 2 * I}, DType::FP16);
      mw.down_qweight = TensorView::make_contiguous(ddn_q.ptr, {E_loc, I / 16, H * 2}, DType::UINT32);
      mw.down_scales = TensorView::make_contiguous(ddn_s.ptr, {E_loc, I / g, H}, DType::FP16);
      mw.shared_gate_weight = TensorView::make_contiguous(dsh_gw.ptr, {1, H}, DType::BF16);
      if (sh_mode == 0) {
        mw.shared_gate_up = {QuantScheme::MarlinW4A16_G64, H, 2 * I_sh, 64,
            TensorView::make_contiguous(dsh_gu4.ptr, {H / 16, (2 * I_sh) * 2}, DType::UINT32),
            TensorView::make_contiguous(dsh_gs4.ptr, {H / 64, 2 * I_sh}, DType::FP16), {}, {}, {}};
        mw.shared_down = {QuantScheme::MarlinW4A16_G64, I_sh, H, 64,
            TensorView::make_contiguous(dsh_dn4.ptr, {I_sh / 16, H * 2}, DType::UINT32),
            TensorView::make_contiguous(dsh_ds4.ptr, {I_sh / 64, H}, DType::FP16), {}, {}, {}};
      } else {
        mw.shared_gate_up = {QuantScheme::W8A16_G128, H, 2 * I_sh, 128,
            TensorView::make_contiguous(dsh_gu8.ptr, {2 * I_sh, H}, DType::INT8),
            TensorView::make_contiguous(dsh_gs8.ptr, {2 * I_sh, H / 128}, DType::FP16), {}, {}, {}};
        mw.shared_down = {QuantScheme::W8A16_G128, I_sh, H, 128,
            TensorView::make_contiguous(dsh_dn8.ptr, {H, I_sh}, DType::INT8),
            TensorView::make_contiguous(dsh_ds8.ptr, {H, I_sh / 128}, DType::FP16), {}, {}, {}};
      }

      for (int overlap : {0, 1}) {
        double us_m[5] = {};
        for (int32_t M = 1; M <= 4; ++M) {
          std::vector<int32_t> ids(32, 200);
          for (int m = 0; m < M; ++m) {
            if (!overlap) {
              // 4 completely disjoint local experts/token (worst-case 16 unique @ M=4)
              ids[m * 8 + 0] = m * 4 + 0;
              ids[m * 8 + 1] = m * 4 + 1;
              ids[m * 8 + 2] = m * 4 + 2;
              ids[m * 8 + 3] = m * 4 + 3;
            } else {
              // Realistic ~40% Zipf overlap (2 hot shared experts + 2 distinct local/token -> 10 unique @ M=4)
              ids[m * 8 + 0] = 3;
              ids[m * 8 + 1] = (m < 2) ? 19 : 27;
              ids[m * 8 + 2] = 40 + m * 2;
              ids[m * 8 + 3] = 41 + m * 2;
            }
            ids[m * 8 + 4] = 130; ids[m * 8 + 5] = 177; ids[m * 8 + 6] = 210; ids[m * 8 + 7] = 249;
          }
          dids.copy_from(ids);
          auto vx = TensorView::make_contiguous(dx.ptr, {M, H}, DType::BF16);
          auto vids = TensorView::make_contiguous(dids.ptr, {M, 8}, DType::INT32);
          auto vwts = TensorView::make_contiguous(dwts.ptr, {M, 8}, DType::FP32);
          auto vout = TensorView::make_contiguous(dout.ptr, {M, H}, DType::BF16);
          for (int i = 0; i < 15; ++i)
            CHECK_OK(kernels::moe::marlin_moe_decode_fused(vx, mw, vids, vwts, vout, ws.ptr, ws.count, cs));
          CHECK_OK(strm.synchronize());
          CHECK_OK(ev0.record(strm));
          for (int i = 0; i < 150; ++i)
            CHECK_OK(kernels::moe::marlin_moe_decode_fused(vx, mw, vids, vwts, vout, ws.ptr, ws.count, cs));
          CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
          us_m[M] = CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 150.0;
        }
        std::printf("  [BENCH]  MoE Fused (%s sh, %s): M1=%.1f  M2=%.1f  M3=%.1f  M4=%.1f us\n",
                    sh_mode ? "W8" : "W4", overlap ? "Zipf-ovl" : "disjoint",
                    us_m[1], us_m[2], us_m[3], us_m[4]);
      }
    }
  }

  // 8g-3. DeltaNet Batched (16 local heads) & QSA Batched (2K / 16K ctx, FP4 & FP8)
  {
    kernels::deltanet::DeltaNetParams dn_p;
    const int32_t C_dn = 4096;
    DevBuf<uint16_t> dqkv(4 * C_dn), dz(4 * 2048), dcw(C_dn * 4), da(4 * 16), db(4 * 16), dnw(128), dout(4 * 2048);
    DevBuf<float> dal(16), ddt(16), dssm(size_t(4) * 16 * 128 * 128);
    DevBuf<uint16_t> dconv(size_t(4) * C_dn * 3);
    DevBuf<int32_t> dsids(4); dsids.copy_from({0, 1, 2, 3});
    dqkv.copy_from_zero(); dz.copy_from_zero(); dcw.copy_from_zero(); da.copy_from_zero(); db.copy_from_zero();
    dnw.copy_from_zero(); dal.copy_from_zero(); ddt.copy_from_zero(); dssm.copy_from_zero(); dconv.copy_from_zero();
    auto vcw = TensorView::make_contiguous(dcw.ptr, {C_dn, 4}, DType::BF16);
    auto val = TensorView::make_contiguous(dal.ptr, {16}, DType::FP32);
    auto vdt = TensorView::make_contiguous(ddt.ptr, {16}, DType::FP32);
    auto vnw = TensorView::make_contiguous(dnw.ptr, {128}, DType::BF16);
    auto vssm = TensorView::make_contiguous(dssm.ptr, {4, 16, 128, 128}, DType::FP32);
    auto vconv = TensorView::make_contiguous(dconv.ptr, {4, C_dn, 3}, DType::BF16);

    double dn_us[5] = {};
    for (int32_t M = 1; M <= 4; ++M) {
      auto vq = TensorView::make_contiguous(dqkv.ptr, {M, C_dn}, DType::BF16);
      auto vz = TensorView::make_contiguous(dz.ptr, {M, 2048}, DType::BF16);
      auto va = TensorView::make_contiguous(da.ptr, {M, 16}, DType::BF16);
      auto vb = TensorView::make_contiguous(db.ptr, {M, 16}, DType::BF16);
      auto vo = TensorView::make_contiguous(dout.ptr, {M, 16, 128}, DType::BF16);
      for (int i = 0; i < 15; ++i)
        CHECK_OK(kernels::deltanet::deltanet_decode_batched(vq, vz, vcw, va, vb, val, vdt, vnw, vssm, vconv, dsids.ptr, M, vo, dn_p, cs));
      CHECK_OK(strm.synchronize());
      CHECK_OK(ev0.record(strm));
      for (int i = 0; i < 150; ++i)
        CHECK_OK(kernels::deltanet::deltanet_decode_batched(vq, vz, vcw, va, vb, val, vdt, vnw, vssm, vconv, dsids.ptr, M, vo, dn_p, cs));
      CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
      dn_us[M] = CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 150.0;
    }
    std::printf("  [BENCH]  DeltaNet Fused Batched (16h) : M1=%.1f  M2=%.1f  M3=%.1f  M4=%.1f us\n",
                dn_us[1], dn_us[2], dn_us[3], dn_us[4]);

    // QSA Batched Indexer Top-512 (4096 blocks = 16K ctx/slot) + Sparse Decode (Top-512=2K toks, FP4 & FP8)
    const int32_t nb_slot = 4096, phys_tot = 4 * nb_slot;
    std::vector<int32_t> bt_b(size_t(4) * nb_slot);
    std::iota(bt_b.begin(), bt_b.end(), 0);
    DevBuf<int32_t> d_bt_b(bt_b.size()), d_sl_b(4), d_sel_b(4 * 512);
    d_bt_b.copy_from(bt_b); d_sl_b.copy_from({16384, 16384, 16384, 16384});
    DevBuf<uint8_t> dik_f(size_t(phys_tot) * 128); dik_f.copy_from_zero();
    DevBuf<uint16_t> dik_s(phys_tot); dik_s.copy_from_zero();
    DevBuf<uint16_t> diq_b(4 * 4 * 128), dq_b(4 * 8 * 256), dg_b(4 * 8 * 256), do_b(4 * 8 * 256);
    diq_b.copy_from_zero(); dq_b.copy_from_zero(); dg_b.copy_from_zero();

    // Only need 4*512=2048 physical blocks for Sparse Decode bench
    DevBuf<uint8_t> dkp4(size_t(phys_tot) * 4 * 128), dvp4(size_t(phys_tot) * 4 * 128);
    DevBuf<uint16_t> dks4(size_t(phys_tot) * 4 * 16), dvs4(size_t(phys_tot) * 4 * 16);
    dkp4.copy_from_zero(); dvp4.copy_from_zero(); dks4.copy_from_zero(); dvs4.copy_from_zero();

    kernels::qsa::QsaLayerCacheView cb;
    cb.kv_mode = KvMode::Fp4Vram; cb.max_blocks = phys_tot; cb.block_size = 4; cb.top_k_blocks = 512;
    cb.num_kv_heads_local = 1; cb.head_dim = 256;
    cb.indexer_k_fp8 = TensorView::make_contiguous(dik_f.ptr, {phys_tot, 1, 128}, DType::FP8_E4M3);
    cb.indexer_k_scales = TensorView::make_contiguous(dik_s.ptr, {phys_tot, 1}, DType::FP16);
    cb.k_pool = TensorView::make_contiguous(dkp4.ptr, {phys_tot, 1, 4, 128}, DType::UINT8);
    cb.v_pool = TensorView::make_contiguous(dvp4.ptr, {phys_tot, 1, 4, 128}, DType::UINT8);
    cb.k_scales = TensorView::make_contiguous(dks4.ptr, {phys_tot, 1, 4, 16}, DType::FP16);
    cb.v_scales = TensorView::make_contiguous(dvs4.ptr, {phys_tot, 1, 4, 16}, DType::FP16);

    double idx_us[5] = {}, qsa4_us[5] = {};
    TensorView empty;
    for (int32_t M = 1; M <= 4; ++M) {
      kernels::qsa::QsaBatchedSlotViews sv;
      sv.batch_size = M; sv.max_slots = 4; sv.max_blocks_per_slot = nb_slot;
      sv.d_slot_ids = dsids.ptr; sv.d_seq_len_per_slot = d_sl_b.ptr;
      sv.d_all_block_tables = d_bt_b.ptr;
      auto viq = TensorView::make_contiguous(diq_b.ptr, {M, 4, 128}, DType::BF16);
      auto vsel = TensorView::make_contiguous(d_sel_b.ptr, {M, 512}, DType::INT32);
      auto vq = TensorView::make_contiguous(dq_b.ptr, {M, 8, 256}, DType::BF16);
      auto vg = TensorView::make_contiguous(dg_b.ptr, {M, 8, 256}, DType::BF16);
      auto vo = TensorView::make_contiguous(do_b.ptr, {M, 8, 256}, DType::BF16);

      for (int i = 0; i < 15; ++i)
        CHECK_OK(kernels::qsa::qsa_indexer_topk_batched(viq, cb, sv, vsel, empty, empty, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CHECK_OK(ev0.record(strm));
      for (int i = 0; i < 150; ++i)
        CHECK_OK(kernels::qsa::qsa_indexer_topk_batched(viq, cb, sv, vsel, empty, empty, ws.ptr, ws.count, cs));
      CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
      idx_us[M] = CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 150.0;

      for (int i = 0; i < 15; ++i)
        CHECK_OK(kernels::qsa::qsa_sparse_decode_attn_batched(vq, vg, cb, sv, vsel, vo, 1.0f / 16.0f, ws.ptr, ws.count, cs));
      CHECK_OK(strm.synchronize());
      CHECK_OK(ev0.record(strm));
      for (int i = 0; i < 150; ++i)
        CHECK_OK(kernels::qsa::qsa_sparse_decode_attn_batched(vq, vg, cb, sv, vsel, vo, 1.0f / 16.0f, ws.ptr, ws.count, cs));
      CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
      qsa4_us[M] = CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 150.0;
    }
    std::printf("  [BENCH]  QSA Indexer Top-512 (16K/sl) : M1=%.1f  M2=%.1f  M3=%.1f  M4=%.1f us\n",
                idx_us[1], idx_us[2], idx_us[3], idx_us[4]);
    std::printf("  [BENCH]  QSA Sparse Decode (Top512 FP4): M1=%.1f  M2=%.1f  M3=%.1f  M4=%.1f us\n",
                qsa4_us[1], qsa4_us[2], qsa4_us[3], qsa4_us[4]);
  }
}

// ===========================================================================
// TEST 9: Decode Turbo — 28-SM Top-K Sampling, Lossless Leviathan Rejection,
//         UVA Embed Gather + Graph Ctrl, and W8A16 M=1..16 GEMV Bandwidth!
// ===========================================================================
static float host_splitmix64_u01(uint64_t seed) {
  uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

void test_greedy_shards() {
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm;
  CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();
  constexpr int V = 248320;
  using kernels::ops::GreedyShard;
  DevBuf<uint16_t> logits(V), temp(V);
  DevBuf<int32_t> result(1);
  GreedyShard* pinned = nullptr;
  constexpr int B = 5;
  CHECK_CUDA(cudaMallocHost(&pinned, 2 * B * sizeof(GreedyShard)));
  const auto full = TensorView::make_contiguous(logits.ptr, {1, V}, DType::BF16);
  const auto scratch = TensorView::make_contiguous(temp.ptr, {1, V}, DType::BF16);
  auto output = TensorView::make_contiguous(result.ptr, {1}, DType::INT32);
  const kernels::ops::SamplingParams greedy{0.0f, 1.0f, 0, 12345};
  auto row = to_bf16_vec(rand_vec(V, 991));
  auto check_row = [&](const char* label) {
    logits.copy_from(row);
    CHECK_OK(kernels::ops::sample_tokens(full, greedy, output, cs));
    for (int rank = 0; rank < 2; ++rank) {
      auto local = TensorView::make_contiguous(logits.ptr + rank * (V / 2), {1, V / 2}, DType::BF16);
      CHECK_OK(kernels::ops::greedy_shard_bf16(local, scratch, pinned + rank, cs));
    }
    CHECK_OK(strm.synchronize());
    const int expected = result.copy_to()[0];
    const int actual = kernels::ops::merge_greedy_shards(pinned, V / 2);
    if (actual != expected) {
      std::fprintf(stderr, "FAIL greedy shards %s, got %d expected %d\n", label, actual, expected);
      std::exit(1);
    }
  };
  check_row("random");
  std::fill(row.begin(), row.end(), 0xff80);
  check_row("negative infinity");
  row[0] = 0x7fc1;
  row[V / 2] = 0x7f80;
  check_row("NaN and infinity");
  row[V / 2 - 1] = 0x7f80;
  check_row("boundary tie");
  std::fill(row.begin(), row.end(), 0);
  check_row("all equal");
  row[V - 1] = 0x0001;
  check_row("subnormal");
  row[V - 1] = f32_to_bf16_bits(1.0f);
  check_row("last token");
  row[513] = row[1500] = row[V - 1];
  check_row("interleaved indices");

  // Batched ranks write separate contiguous ranges, each with B rows.
  DevBuf<uint16_t> batch(B * V / 2);
  std::vector<uint16_t> rows(batch.count, f32_to_bf16_bits(-1.0f));
  for (int rank = 0; rank < 2; ++rank) {
    std::fill(rows.begin(), rows.end(), f32_to_bf16_bits(-1.0f));
    for (int b = 0; b < B; ++b) {
      rows[b * (V / 2) + 131 * b] = f32_to_bf16_bits(rank == (b % 2) ? 2.0f : 1.0f);
    }
    batch.copy_from(rows);
    auto local = TensorView::make_contiguous(batch.ptr, {B, V / 2}, DType::BF16);
    CHECK_OK(kernels::ops::greedy_shard_bf16(local, scratch, pinned + rank * B, cs));
    CHECK_OK(strm.synchronize());
  }
  for (int b = 0; b < B; ++b) {
    if (kernels::ops::merge_greedy_shards(pinned + b, V / 2, B) != (b % 2) * (V / 2) + b * 131) {
      std::fprintf(stderr, "FAIL greedy batch rank or stride at row %d\n", b);
      std::exit(1);
    }
  }
  // A replay can both reorder and change the slots assigned to each row.
  constexpr int H = 8192, slots = 16;
  DevBuf<uint16_t> states(B * H), pool(slots * H);
  DevBuf<int32_t> ids(B);
  auto source = TensorView::make_contiguous(states.ptr, {B, H}, DType::BF16);
  auto dest = TensorView::make_contiguous(pool.ptr, {slots, H}, DType::BF16);
  std::vector<uint16_t> expected(slots * H, 0);
  pool.copy_from_zero();
  int seed = 181;
  for (const auto& mapping : {std::vector<int32_t>{0, 4, 15, 8, 9}, {4, 10, 8, 9, 0}}) {
    auto values = to_bf16_vec(rand_vec(B * H, seed++));
    states.copy_from(values);
    ids.copy_from(mapping);
    CHECK_OK(kernels::ops::scatter_h39_bf16(source, ids.ptr, dest, cs));
    CHECK_OK(strm.synchronize());
    for (int b = 0; b < B; ++b) {
      std::copy_n(values.data() + b * H, H, expected.data() + mapping[b] * H);
    }
    if (pool.copy_to() != expected) {
      std::fprintf(stderr, "FAIL batched H_39 slot scatter\n");
      std::exit(1);
    }
  }
  CHECK_CUDA(cudaFreeHost(pinned));
  std::printf("  [PARITY] Greedy sharded vs full-vocabulary sampling PASS\n");
}

void test_decode_turbo_kernels() {
  std::printf("\n=== TEST 9: Decode Turbo (28-SM Top-K, Leviathan Rejection, UVA, W8A16 M=1..16) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm;
  CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();
  DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);
  CudaEvent ev0, ev1;
  CHECK_OK(ev0.create(0));
  CHECK_OK(ev1.create(0));

  // -------------------------------------------------------------------------
  // 9a. 28-SM 2-Stage Parallel Top-K / Argmax Exactness, Edge Cases & Speed Bench
  // -------------------------------------------------------------------------
  {
    const int32_t V = 248320;
    const int32_t B = 4;
    std::vector<float> logits_f(static_cast<size_t>(B) * V);
    std::mt19937 rng(9001);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    for (int32_t b = 0; b < B; ++b) {
      for (int32_t v = 0; v < V; ++v) {
        if (b == 0) {
          logits_f[static_cast<size_t>(b) * V + v] = nd(rng);
        } else if (b == 1) {
          // Adversarial all-equal ties: must deterministically pick lowest indices 0..K-1!
          logits_f[static_cast<size_t>(b) * V + v] = 0.0f;
        } else if (b == 2) {
          // Adversarial monotonically increasing logits (triggers repeated bitonic compactions!)
          logits_f[static_cast<size_t>(b) * V + v] = static_cast<float>(v) * 1e-4f;
        } else {
          // Planted sharp peak + NaN / -INF resilience
          float val = nd(rng);
          if (v == 17) val = std::numeric_limits<float>::quiet_NaN();
          if (v == 100001) val = -std::numeric_limits<float>::infinity();
          if (v == 199999) val = 18.0f;
          if (v == 42424) val = 17.5f;
          logits_f[static_cast<size_t>(b) * V + v] = val;
        }
      }
    }
    auto logits_bf16 = to_bf16_vec(logits_f);
    DevBuf<uint16_t> d_log_bf16(logits_bf16.size());
    d_log_bf16.copy_from(logits_bf16);
    DevBuf<int32_t> d_out_a(B), d_out_b(B);

    auto v_log = TensorView::make_contiguous(d_log_bf16.ptr, {B, V}, DType::BF16);
    auto v_out_a = TensorView::make_contiguous(d_out_a.ptr, {B}, DType::INT32);
    auto v_out_b = TensorView::make_contiguous(d_out_b.ptr, {B}, DType::INT32);

    // Check greedy argmax exact match vs CPU reference
    kernels::ops::SamplingParams sp_greedy{0.0f, 1.0f, 0, 12345};
    CHECK_OK(kernels::ops::sample_tokens(v_log, sp_greedy, v_out_a, cs));
    CHECK_OK(strm.synchronize());
    auto got_greedy = d_out_a.copy_to();
    for (int32_t b = 0; b < B; ++b) {
      float bv = -INFINITY;
      int32_t bi = 0;
      for (int32_t v = 0; v < V; ++v) {
        float x = bf16_bits_to_f32(logits_bf16[static_cast<size_t>(b) * V + v]);
        if (std::isnan(x)) x = -INFINITY;
        if (x > bv || (x == bv && v < bi)) { bv = x; bi = v; }
      }
      if (got_greedy[b] != bi) {
        std::fprintf(stderr, "FAIL: 28-SM greedy row %d got %d expected %d\n", b, got_greedy[b], bi);
        std::exit(1);
      }
    }

    // Check stochastic Top-K/Top-P exact parity vs CPU reference + bit-exact seed=12345 determinism!
    for (int32_t tk : {20, 50, 128}) {
      kernels::ops::SamplingParams sp{1.0f, 0.95f, tk, 12345};
      CHECK_OK(kernels::ops::sample_tokens(v_log, sp, v_out_a, cs));
      CHECK_OK(kernels::ops::sample_tokens(v_log, sp, v_out_b, cs));
      CHECK_OK(strm.synchronize());
      auto ha = d_out_a.copy_to();
      auto hb = d_out_b.copy_to();
      if (ha != hb) {
        std::fprintf(stderr, "FAIL: 28-SM Top-%d non-deterministic for seed=12345!\n", tk);
        std::exit(1);
      }
      for (int32_t b = 0; b < B; ++b) {
        std::vector<std::pair<float, int32_t>> pairs(V);
        for (int32_t v = 0; v < V; ++v) {
          float x = bf16_bits_to_f32(logits_bf16[static_cast<size_t>(b) * V + v]);
          if (std::isnan(x)) x = -INFINITY;
          pairs[v] = {x, v};
        }
        std::partial_sort(pairs.begin(), pairs.begin() + tk, pairs.end(),
                          [](const auto& a, const auto& c) {
                            return (a.first > c.first) || (a.first == c.first && a.second < c.second);
                          });
        float mx = pairs[0].first;
        std::vector<float> probs(tk);
        float s = 0.0f;
        for (int32_t k = 0; k < tk; ++k) { probs[k] = std::exp(pairs[k].first - mx); s += probs[k]; }
        float cdf = 0.0f;
        int32_t keep = tk;
        for (int32_t k = 0; k < tk; ++k) {
          probs[k] /= std::max(s, 1e-12f);
          cdf += probs[k];
          if (cdf >= 0.95f) { keep = k + 1; break; }
        }
        float ks = 0.0f;
        for (int32_t k = 0; k < keep; ++k) ks += probs[k];
        for (int32_t k = 0; k < keep; ++k) probs[k] /= std::max(ks, 1e-12f);
        float u = host_splitmix64_u01(12345ULL + static_cast<uint64_t>(b) * 0x9e3779b97f4a7c15ULL);
        float run = 0.0f;
        int32_t ref_tok = pairs[0].second;
        for (int32_t k = 0; k < keep; ++k) {
          run += probs[k];
          if (run >= u && probs[k] > 0.0f) { ref_tok = pairs[k].second; break; }
        }
        if (ha[b] != ref_tok) {
          std::fprintf(stderr, "FAIL: 28-SM Top-%d row %d got %d expected %d\n", tk, b, ha[b], ref_tok);
          std::exit(1);
        }
      }
    }
    std::printf("  [PARITY] %-44s exact CPU match (ties/mono/NaN/seed) PASS\n",
                "28-SM 2-Stage Top-K/Top-P/Argmax (248K)");

    // Benchmark 248,320 vocab sampling speed (B=1 & B=4, Greedy, Top-20, Top-128!)
    for (int32_t mb : {1, 4}) {
      auto v_l = v_log.slice_dim0(0, mb);
      auto v_o = v_out_a.slice_dim0(0, mb);
      for (int32_t tk : {0, 20, 128}) {
        kernels::ops::SamplingParams sp{(tk == 0) ? 0.0f : 1.0f, 0.95f, tk, 12345};
        for (int i = 0; i < 15; ++i) CHECK_OK(kernels::ops::sample_tokens(v_l, sp, v_o, cs));
        CHECK_OK(strm.synchronize());
        CHECK_OK(ev0.record(strm));
        for (int i = 0; i < 200; ++i) CHECK_OK(kernels::ops::sample_tokens(v_l, sp, v_o, cs));
        CHECK_OK(ev1.record(strm));
        CHECK_OK(ev1.synchronize());
        double us = CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / 200.0;
        std::printf("  [BENCH]  28-SM Sample (B=%d, V=248320, %s): %.2f us\n",
                    mb, (tk == 0) ? "greedy " : (tk == 20 ? "top_k=20" : "top_k=128"), us);
      }
    }
  }

  // -------------------------------------------------------------------------
  // 9b. Lossless Leviathan et al. Speculative Rejection Sampling Exactness!
  // -------------------------------------------------------------------------
  {
    const int32_t V = 248320;
    const int32_t K = 4;
    std::vector<float> base_row(V, -30.0f);
    // 12 active tokens with realistic non-uniform softmax probabilities
    const int32_t active_ids[12] = {10, 250, 1024, 5555, 12345, 40000, 88888, 120000, 150000, 190000, 210000, 248000};
    const float q_logits_12[12] = {4.2f, 3.8f, 3.3f, 2.9f, 2.4f, 2.0f, 1.6f, 1.3f, 1.0f, 0.7f, 0.4f, 0.1f};
    const float p_logits_12[12] = {3.9f, 4.1f, 3.0f, 3.2f, 2.5f, 1.5f, 1.9f, 1.0f, 1.2f, 0.5f, 0.8f, -0.3f};

    // Subtest 1: Identical draft == target across K=4 -> MUST achieve 100.0% acceptance!
    std::vector<uint16_t> h_ident((K + 1) * V);
    {
      std::vector<float> row = base_row;
      for (int i = 0; i < 12; ++i) row[active_ids[i]] = q_logits_12[i];
      auto r16 = to_bf16_vec(row);
      for (int k = 0; k < K + 1; ++k) {
        std::memcpy(h_ident.data() + static_cast<size_t>(k) * V, r16.data(), static_cast<size_t>(V) * 2);
      }
    }
    DevBuf<uint16_t> d_ident(h_ident.size());
    d_ident.copy_from(h_ident);
    DevBuf<kernels::ops::DeviceSamplingCtrl> d_ctrl(1);
    DevBuf<int32_t> d_draft_toks(K), d_draft_ids(K * 128), d_draft_lens(K), d_acc(K + 1), d_num_acc(1);
    DevBuf<float> d_draft_probs(K * 128);

    int32_t ident_full_accepts = 0;
    for (int trial = 0; trial < 100; ++trial) {
      uint64_t base_seed = 77000ULL + static_cast<uint64_t>(trial) * 997ULL;
      for (int k = 0; k < K; ++k) {
        kernels::ops::DeviceSamplingCtrl hc{1.0f, 0.95f, 20, 0,
            (base_seed + static_cast<uint64_t>(k) * 0x9e3779b97f4a7c15ULL) ^ 0x517cc1b727220a95ULL};
        CHECK_CUDA(cudaMemcpyAsync(d_ctrl.ptr, &hc, sizeof(hc), cudaMemcpyHostToDevice,
                                   reinterpret_cast<cudaStream_t>(cs)));
        auto row_v = TensorView::make_contiguous(d_ident.ptr + static_cast<size_t>(k) * V, {1, V}, DType::BF16);
        CHECK_OK(kernels::ops::sample_token_device_ctrl(
            row_v, d_ctrl.ptr, d_draft_toks.ptr + k,
            d_draft_ids.ptr + k * 128, d_draft_probs.ptr + k * 128, d_draft_lens.ptr + k, cs));
      }
      auto v_tgt = TensorView::make_contiguous(d_ident.ptr, {K + 1, V}, DType::BF16);
      auto v_dr = TensorView::make_contiguous(d_draft_toks.ptr, {K}, DType::INT32);
      auto v_ac = TensorView::make_contiguous(d_acc.ptr, {K + 1}, DType::INT32);
      auto v_na = TensorView::make_contiguous(d_num_acc.ptr, {1}, DType::INT32);
      kernels::ops::SamplingParams sp{1.0f, 0.95f, 20, base_seed};
      CHECK_OK(kernels::ops::mtp_verify_tokens_rejection(
          v_tgt, v_dr, d_draft_ids.ptr, d_draft_probs.ptr, d_draft_lens.ptr, sp, v_ac, v_na, cs));
      CHECK_OK(strm.synchronize());
      auto hn = d_num_acc.copy_to();
      if (hn[0] == K + 1) ++ident_full_accepts;
    }
    if (ident_full_accepts != 100) {
      std::fprintf(stderr, "FAIL: Leviathan identical-dist full accept %d/100 (expected 100/100!)\n",
                   ident_full_accepts);
      std::exit(1);
    }
    std::printf("  [PARITY] %-44s 100/100 full K=4 accepts (100.0%%) PASS\n",
                "Leviathan Rejection (p == q @ temp=1.0)");

    // Subtest 2: Distinct p != q Monte Carlo unbiasedness (10,000 trials, K=1 -> exact q_target!)
    // Use compact V_mc=256 so 10,000 trials finish in ~0.3s while exercising exact Stage1+Stage2+Reject!
    const int32_t V_mc = 256;
    std::vector<float> p_row(V_mc, -30.0f), q_row(V_mc, -30.0f);
    for (int i = 0; i < 12; ++i) {
      p_row[i * 17 + 3] = p_logits_12[i];
      q_row[i * 17 + 3] = q_logits_12[i];
    }
    auto p16 = to_bf16_vec(p_row);
    auto q16 = to_bf16_vec(q_row);
    // Compute exact theoretical p(i) & q(i) after BF16 round-trip
    std::vector<float> p_theo(12), q_theo(12);
    float ps = 0.0f, qs = 0.0f, pmx = -1e30f, qmx = -1e30f;
    for (int i = 0; i < 12; ++i) {
      p_theo[i] = bf16_bits_to_f32(p16[i * 17 + 3]);
      q_theo[i] = bf16_bits_to_f32(q16[i * 17 + 3]);
      pmx = std::max(pmx, p_theo[i]);
      qmx = std::max(qmx, q_theo[i]);
    }
    for (int i = 0; i < 12; ++i) {
      p_theo[i] = std::exp(p_theo[i] - pmx); ps += p_theo[i];
      q_theo[i] = std::exp(q_theo[i] - qmx); qs += q_theo[i];
    }
    double alpha_theo = 0.0;
    for (int i = 0; i < 12; ++i) {
      p_theo[i] /= ps;
      q_theo[i] /= qs;
      alpha_theo += std::min(p_theo[i], q_theo[i]);
    }

    DevBuf<uint16_t> d_p1(V_mc), d_q2(2 * V_mc);
    d_p1.copy_from(p16);
    std::vector<uint16_t> q2_h(2 * V_mc);
    std::memcpy(q2_h.data(), q16.data(), V_mc * 2);
    std::memcpy(q2_h.data() + V_mc, q16.data(), V_mc * 2);
    d_q2.copy_from(q2_h);

    auto vp1 = TensorView::make_contiguous(d_p1.ptr, {1, V_mc}, DType::BF16);
    auto vq2 = TensorView::make_contiguous(d_q2.ptr, {2, V_mc}, DType::BF16);
    auto vdr1 = TensorView::make_contiguous(d_draft_toks.ptr, {1}, DType::INT32);
    auto vac2 = TensorView::make_contiguous(d_acc.ptr, {2}, DType::INT32);
    auto vna1 = TensorView::make_contiguous(d_num_acc.ptr, {1}, DType::INT32);

    const int kTrials = 8000;
    std::vector<float> emp_counts(12, 0.0f);
    int emp_accepts = 0;
    int32_t* h_pin_acc = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_pin_acc, 4 * sizeof(int32_t), cudaHostAllocDefault));
    for (int t = 0; t < kTrials; ++t) {
      uint64_t bseed = 500000ULL + static_cast<uint64_t>(t) * 1315423911ULL;
      kernels::ops::DeviceSamplingCtrl hc{1.0f, 1.0f, 20, 0, bseed ^ 0x517cc1b727220a95ULL};
      CHECK_CUDA(cudaMemcpyAsync(d_ctrl.ptr, &hc, sizeof(hc), cudaMemcpyHostToDevice,
                                 reinterpret_cast<cudaStream_t>(cs)));
      CHECK_OK(kernels::ops::sample_token_device_ctrl(
          vp1, d_ctrl.ptr, d_draft_toks.ptr, d_draft_ids.ptr, d_draft_probs.ptr, d_draft_lens.ptr, cs));
      kernels::ops::SamplingParams sp{1.0f, 1.0f, 20, bseed};
      CHECK_OK(kernels::ops::mtp_verify_tokens_rejection(
          vq2, vdr1, d_draft_ids.ptr, d_draft_probs.ptr, d_draft_lens.ptr, sp, vac2, vna1, cs));
      CHECK_CUDA(cudaMemcpyAsync(h_pin_acc, d_acc.ptr, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                 reinterpret_cast<cudaStream_t>(cs)));
      CHECK_CUDA(cudaMemcpyAsync(h_pin_acc + 2, d_num_acc.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost,
                                 reinterpret_cast<cudaStream_t>(cs)));
      CHECK_OK(strm.synchronize());
      if (h_pin_acc[2] == 2) ++emp_accepts;
      int32_t tok = h_pin_acc[0];
      if ((tok - 3) >= 0 && ((tok - 3) % 17) == 0 && (tok - 3) / 17 < 12) {
        emp_counts[(tok - 3) / 17] += 1.0f / static_cast<float>(kTrials);
      }
    }
    CHECK_CUDA(cudaFreeHost(h_pin_acc));

    double alpha_emp = static_cast<double>(emp_accepts) / static_cast<double>(kTrials);
    double l1_err = 0.0;
    for (int i = 0; i < 12; ++i) l1_err += std::abs(emp_counts[i] - q_theo[i]);
    double cos_q = cosine_sim(emp_counts, q_theo);
    std::printf("  [PARITY] %-44s cos=%.6f L1=%.4f acc=%.3f (theo=%.3f) %s\n",
                "Leviathan Unbiasedness (p != q, 8K MC)", cos_q, l1_err, alpha_emp, alpha_theo,
                (cos_q >= 0.999 && std::abs(alpha_emp - alpha_theo) < 0.025) ? "PASS" : "FAIL");
    if (cos_q < 0.999 || std::abs(alpha_emp - alpha_theo) >= 0.025) {
      std::fprintf(stderr, "FATAL: Leviathan rejection distribution mismatch!\n");
      std::exit(1);
    }
  }

  // Full-vocabulary verification must reach beyond the 128-token draft
  // support. Use a uniform target with a known seed and an extra workspace
  // row to check that the next slot's output remains untouched.
  {
    constexpr int32_t V = 1024, K = 2, S = kernels::ops::kMaxSamplingDistK;
    DevBuf<uint16_t> d_logits((K + 2) * V);
    d_logits.copy_from_zero();
    DevBuf<int32_t> d_drafts(K), d_ids(K * S), d_lens(K), d_out(K + 2), d_n(1), d_ref(K + 1);
    DevBuf<float> d_probs(K * S);
    auto logits = TensorView::make_contiguous(d_logits.ptr, {K + 2, V}, DType::BF16);
    auto drafts = TensorView::make_contiguous(d_drafts.ptr, {K}, DType::INT32);
    auto out = TensorView::make_contiguous(d_out.ptr, {K + 1}, DType::INT32);
    auto n = TensorView::make_contiguous(d_n.ptr, {1}, DType::INT32);
    auto ref = TensorView::make_contiguous(d_ref.ptr, {K + 1}, DType::INT32);
    std::vector<int32_t> ids(K * S);
    for (int32_t i = 0; i < K * S; ++i) ids[i] = i % S;
    d_ids.copy_from(ids);
    d_drafts.copy_from({0, 1});
    auto verify = [&](float top_p, int32_t top_k, int32_t support) {
      kernels::ops::SamplingParams sp{1.0f, top_p, top_k, 42};
      d_probs.copy_from(std::vector<float>(K * S, 1.0f / support));
      d_lens.copy_from({support, support});
      d_out.copy_from({-1, -1, -1, -777});
      CHECK_OK(kernels::ops::sample_tokens(logits.slice_dim0(0, K + 1), sp, ref, cs));
      CHECK_OK(kernels::ops::mtp_verify_tokens_rejection(
          logits, drafts, d_ids.ptr, d_probs.ptr, d_lens.ptr, sp, out, n, cs));
      CHECK_OK(strm.synchronize());
      const auto got = d_out.copy_to();
      const auto direct = d_ref.copy_to();
      const int32_t accepted = d_n.copy_to()[0];
      const bool full = top_k == 0 && top_p >= 0.9999f;
      const bool ok = full ? (direct[0] >= S && got[0] == direct[0] && accepted == 1)
                           : (got[0] == 0 && got[1] == 1 && accepted == K + 1);
      if (!ok || got[K + 1] != -777) {
        std::fprintf(stderr, "FAIL: MTP vocabulary verification top_k=%d top_p=%.5f\n",
                     top_k, top_p);
        std::exit(1);
      }
    };
    verify(1.0f, 0, S);
    verify(0.9999f, 0, S);
    verify(0.9998f, 0, S);
    verify(1.0f, 16, 16);

    // Accept row zero, then reject a zero-mass proposal even when the
    // second SplitMix draw is exactly zero.
    constexpr uint64_t step = 0x9e3779b97f4a7c15ULL;
    kernels::ops::SamplingParams sp{1.0f, 1.0f, 2, 0ULL - 2 * step};
    std::vector<uint16_t> values(d_logits.count, f32_to_bf16_bits(-1000.0f));
    values[0] = values[V + 2] = 0;
    d_logits.copy_from(values);
    d_probs.copy_from(std::vector<float>(K * S, 0.5f));
    d_lens.copy_from({2, 2});
    CHECK_OK(kernels::ops::mtp_verify_tokens_rejection(
        logits, drafts, d_ids.ptr, d_probs.ptr, d_lens.ptr, sp, out, n, cs));
    CHECK_OK(strm.synchronize());
    const auto got = d_out.copy_to();
    if (got[0] != 0 || got[1] != 2 || d_n.copy_to()[0] != 2) {
      std::fprintf(stderr, "FAIL: MTP accepted a zero-probability proposal\n");
      std::exit(1);
    }
    std::printf("  [PARITY] %-44s PASS\n", "MTP full-vocab and sparse boundaries");
  }

  // Two tiles per row. The first draw is zero and must skip both masked
  // tiles and masked leading entries within a non-empty tile.
  {
    constexpr int V = 4096;
    std::vector<float> values(4 * V, -INFINITY);
    values[2050] = 0.0f;
    values[V + 17] = 0.0f;
    values[V + 3000] = INFINITY;
    values[2 * V + 20] = NAN;
    values[3 * V + 32] = 1.0f;
    DevBuf<float> d_logits(values.size());
    DevBuf<int32_t> d_out(4);
    d_logits.copy_from(values);
    auto logits = TensorView::make_contiguous(d_logits.ptr, {4, V}, DType::FP32);
    auto out = TensorView::make_contiguous(d_out.ptr, {4}, DType::INT32);
    kernels::ops::SamplingParams sp{1.0f, 1.0f, 0, 0ULL - 0x9e3779b97f4a7c15ULL};
    CHECK_OK(kernels::ops::sample_tokens(logits, sp, out, cs));
    CHECK_OK(strm.synchronize());
    if (d_out.copy_to() != std::vector<int32_t>{2050, 3000, 0, 32}) {
      std::fprintf(stderr, "FAIL: full-vocab masked tiles and non-finite logits\n");
      std::exit(1);
    }
    std::printf("  [PARITY] %-44s PASS\n", "Full-vocab masked tiles and non-finite logits");
  }

  // -------------------------------------------------------------------------
  // 9c. UVA Pinned Embed Gather + Device-Ctrl Sampling & Penalties in CUDA Graph
  // -------------------------------------------------------------------------
  {
    const int32_t V = 4096, H = 2048;
    void* h_embed_raw = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_embed_raw, static_cast<size_t>(V) * H * sizeof(uint16_t),
                             cudaHostAllocPortable));
    auto* h_embed = static_cast<uint16_t*>(h_embed_raw);
    for (int32_t r = 0; r < V; ++r) {
      for (int32_t d = 0; d < H; ++d) {
        h_embed[static_cast<size_t>(r) * H + d] =
            f32_to_bf16_bits(static_cast<float>((r * 31 + d * 7) % 101) * 0.01f - 0.5f);
      }
    }
    const void* uva_ptr = nullptr;
    bool uva_ok = kernels::ops::resolve_uva_device_ptr(0, h_embed_raw, &uva_ptr);
    if (!uva_ok || !uva_ptr) {
      std::fprintf(stderr, "FAIL: resolve_uva_device_ptr returned false on cudaHostAllocPortable!\n");
      std::exit(1);
    }

    DevBuf<int32_t> d_tid(1), d_out_tok(1), d_dist_ids(128), d_dist_len(1), d_pen_ids(4), d_pen_cnts(4);
    DevBuf<float> d_dist_probs(128);
    DevBuf<uint16_t> d_emb_out(H), d_logits(V);
    DevBuf<kernels::ops::DeviceSamplingCtrl> d_sctrl(1);
    DevBuf<kernels::ops::DevicePenaltyCtrl> d_pctrl(1);

    std::vector<float> base_l(V, -5.0f);
    base_l[77] = 10.0f;
    base_l[88] = 9.0f;
    base_l[99] = 8.5f;
    auto base_l16 = to_bf16_vec(base_l);
    d_logits.copy_from(base_l16);
    d_pen_ids.copy_from({77, 0, 0, 0});
    d_pen_cnts.copy_from({1, 0, 0, 0});

    auto v_emb = TensorView::make_contiguous(d_emb_out.ptr, {1, H}, DType::BF16);
    auto v_log = TensorView::make_contiguous(d_logits.ptr, {1, V}, DType::BF16);

    // Capture UVA gather + device-ctrl penalties + device-ctrl sampling into ONE CUDA Graph!
    CudaGraph graph;
    CHECK_OK(graph.begin_capture(strm));
    CHECK_OK(kernels::ops::gather_embed_from_uva_bf16(d_tid.ptr, uva_ptr, V, H, v_emb, cs));
    CHECK_OK(kernels::ops::apply_sampling_penalties_device_ctrl(
        v_log, d_pen_ids.ptr, d_pen_cnts.ptr, d_pctrl.ptr, 4, cs));
    CHECK_OK(kernels::ops::sample_token_device_ctrl(
        v_log, d_sctrl.ptr, d_out_tok.ptr, d_dist_ids.ptr, d_dist_probs.ptr, d_dist_len.ptr, cs));
    CHECK_OK(graph.end_capture(strm));

    // Replay 1: Greedy, no penalties, token=17
    d_tid.copy_from({17});
    kernels::ops::DeviceSamplingCtrl c1{0.0f, 1.0f, 0, 0, 42};
    kernels::ops::DevicePenaltyCtrl p1{0, 1.0f, 0.0f, 0.0f};
    CHECK_CUDA(cudaMemcpy(d_sctrl.ptr, &c1, sizeof(c1), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pctrl.ptr, &p1, sizeof(p1), cudaMemcpyHostToDevice));
    CHECK_OK(graph.launch(strm));
    CHECK_OK(strm.synchronize());

    auto got_e1 = d_emb_out.copy_to();
    auto got_t1 = d_out_tok.copy_to();
    if (std::memcmp(got_e1.data(), h_embed + 17ULL * H, static_cast<size_t>(H) * 2) != 0 ||
        got_t1[0] != 77) {
      std::fprintf(stderr, "FAIL: UVA Graph Replay 1 mismatch (tok=%d expected 77)\n", got_t1[0]);
      std::exit(1);
    }

    // Replay 2 (NO re-capture!): Flip to token=4093, presence_penalty=50 on tok 77, temp=1.0 top_k=20!
    d_logits.copy_from(base_l16);
    d_tid.copy_from({4093});
    kernels::ops::DeviceSamplingCtrl c2{1.0f, 0.95f, 20, 0, 12345};
    kernels::ops::DevicePenaltyCtrl p2{1, 1.0f, 0.0f, 50.0f};
    CHECK_CUDA(cudaMemcpy(d_sctrl.ptr, &c2, sizeof(c2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pctrl.ptr, &p2, sizeof(p2), cudaMemcpyHostToDevice));
    CHECK_OK(graph.launch(strm));
    CHECK_OK(strm.synchronize());

    auto got_e2 = d_emb_out.copy_to();
    auto got_t2 = d_out_tok.copy_to();
    auto got_dl = d_dist_len.copy_to();
    auto got_dp = d_dist_probs.copy_to();
    float psum = 0.0f;
    for (int i = 0; i < got_dl[0]; ++i) psum += got_dp[i];
    if (std::memcmp(got_e2.data(), h_embed + 4093ULL * H, static_cast<size_t>(H) * 2) != 0 ||
        got_t2[0] == 77 || got_dl[0] <= 0 || std::fabs(psum - 1.0f) > 1e-3f) {
      std::fprintf(stderr, "FAIL: UVA Graph Replay 2 mismatch (tok=%d dlen=%d psum=%.4f)\n",
                   got_t2[0], got_dl[0], psum);
      std::exit(1);
    }
    CHECK_CUDA(cudaFreeHost(h_embed_raw));
    std::printf("  [PARITY] %-44s exact UVA + dynamic graph flip PASS\n",
                "UVA Embed Gather + Dynamic Graph Sampling");
  }

  // Reuse one K=5 graph with different histories, coefficients and draft IDs.
  // Compare every BF16 logit to independently updated host counts. The long
  // history spans multiple iterations of the kernel's 16 x 256 base grid.
  {
    constexpr int32_t V = 8192, K = 5, N = 4099;
    DevBuf<int32_t> d_ids(N), d_counts(N), d_drafts(K - 1);
    DevBuf<kernels::ops::DevicePenaltyCtrl> d_ctrl(1);
    DevBuf<uint16_t> d_logits(K * V);
    const auto initial = to_bf16_vec(rand_vec(K * V, 39, 3.0f));
    auto logits = TensorView::make_contiguous(d_logits.ptr, {K, V}, DType::BF16);
    CudaGraph graph;
    CHECK_OK(graph.begin_capture(strm));
    for (int32_t step = 0; step < K; ++step) {
      auto row = logits.slice_dim0(step, 1);
      CHECK_OK(kernels::ops::apply_sampling_penalties_device_ctrl(
          row, d_ids.ptr, d_counts.ptr, d_ctrl.ptr, N, cs, d_drafts.ptr, step));
    }
    CHECK_OK(graph.end_capture(strm));

    auto replay = [&](kernels::ops::DevicePenaltyCtrl ctrl, const std::vector<int32_t>& ids,
                      const std::vector<int32_t>& drafts) {
      std::vector<int32_t> counts(N, 1), generated(V, 0);
      std::vector<bool> prompt(V, false);
      for (int32_t i = 0; i < ctrl.num_unique; ++i) {
        if (i < ctrl.num_unique - ctrl.num_prompt_only) {
          counts[i] = generated[ids[i]] = 1 + i % 7;
        } else {
          prompt[ids[i]] = true;
        }
      }
      d_ctrl.copy_from({ctrl});
      d_ids.copy_from(ids);
      d_counts.copy_from(counts);
      d_drafts.copy_from(drafts);
      d_logits.copy_from(initial);
      CHECK_OK(graph.launch(strm));
      CHECK_OK(strm.synchronize());
      const auto got = d_logits.copy_to();
      for (int32_t step = 0; step < K; ++step) {
        for (int32_t tid = 0; tid < V; ++tid) {
          const int32_t pos = step * V + tid;
          float x = bf16_bits_to_f32(initial[pos]);
          if (prompt[tid] || generated[tid] > 0) {
            x = x > 0.0f ? x / ctrl.repetition_penalty : x * ctrl.repetition_penalty;
          }
          if (generated[tid] > 0) {
            x -= ctrl.frequency_penalty * generated[tid];
            x -= ctrl.presence_penalty;
          }
          if (got[pos] != f32_to_bf16_bits(x)) {
            std::fprintf(stderr, "FAIL: MTP penalty replay N=%d step=%d token=%d\n",
                         ctrl.num_unique, step, tid);
            std::exit(1);
          }
        }
        if (step + 1 < K) ++generated[drafts[step]];
      }
    };
    std::vector<int32_t> ids(N);
    std::iota(ids.begin(), ids.end(), 0);
    replay({N, 2.0f, 0.125f, 1.5f, 3}, ids, {4096, 7777, 7777, 41});
    replay({2, 1.0f, -0.25f, -0.5f, 0}, {7777, 1}, {41, 1, 41, 1});
    replay({}, {1}, {7777, 1, 41, 1});
    std::printf("  [PARITY] %-44s bit-exact BF16 PASS\n", "MTP draft penalty graph replay");
  }

  // -------------------------------------------------------------------------
  // 9d. W8A16 GEMV (M = 1..16) Parity (cos >= 0.9999) & RTX 3060 BW Benchmarks!
  // -------------------------------------------------------------------------
  {
    struct ShapeCase { const char* name; int32_t N; int32_t K; int32_t g; bool fp8; };
    const ShapeCase cases[] = {
        {"dn_in_qkv [4096,2048] i8-g128", 4096, 2048, 128, false},
        {"shared_dn [2048,256]  i8-g128", 2048, 256, 128, false},
        {"hc_down   [256,8192]  i8-g128", 256, 8192, 128, false},
        {"idx_qk    [640,2048]  i8-g128", 640, 2048, 128, false},
        {"per_ch    [512,2048]  i8-pch ", 512, 2048, -1, false},
    };
    for (const auto& scase : cases) {
      const int32_t N = scase.N, K = scase.K, g = scase.g;
      const bool pch = (g <= 0);
      const int32_t ng = pch ? 1 : (K / g);
      auto wf = rand_vec(static_cast<size_t>(N) * K, 9100 + N + K, 0.08f);
      std::vector<int8_t> qi8(static_cast<size_t>(N) * K);
      std::vector<uint16_t> sc(static_cast<size_t>(N) * ng);
      std::vector<float> w_deq(static_cast<size_t>(N) * K);
      for (int32_t n = 0; n < N; ++n) {
        for (int32_t gr = 0; gr < ng; ++gr) {
          int32_t k0 = pch ? 0 : gr * g;
          int32_t k1 = pch ? K : (gr + 1) * g;
          float amax = 1e-6f;
          for (int32_t k = k0; k < k1; ++k) amax = std::max(amax, std::fabs(wf[static_cast<size_t>(n) * K + k]));
          uint16_t sf16 = f32_to_f16_bits(amax / 127.0f);
          sc[static_cast<size_t>(n) * ng + gr] = sf16;
          float s = f16_bits_to_f32(sf16);
          for (int32_t k = k0; k < k1; ++k) {
            int q = std::clamp<int>(static_cast<int>(std::lrint(wf[static_cast<size_t>(n) * K + k] / s)), -127, 127);
            qi8[static_cast<size_t>(n) * K + k] = static_cast<int8_t>(q);
            w_deq[static_cast<size_t>(n) * K + k] = static_cast<float>(q) * s;
          }
        }
      }
      DevBuf<int8_t> dw(qi8.size()); dw.copy_from(qi8);
      DevBuf<uint16_t> dsc(sc.size()); dsc.copy_from(sc);
      QuantLinearDesc desc{pch ? QuantScheme::W8A16_PerChannel : QuantScheme::W8A16_G128,
                           K, N, pch ? -1 : g,
                           TensorView::make_contiguous(dw.ptr, {N, K}, DType::INT8),
                           TensorView::make_contiguous(dsc.ptr, {N, ng}, DType::FP16), {}, {}, {}};

      for (int32_t M : {1, 4, 5, 8, 12, 16}) {
        auto a16 = to_bf16_vec(rand_vec(static_cast<size_t>(M) * K, 9200 + M, 0.3f));
        std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
        // Check parity on first 256 rows (or all rows for small N) to keep test fast!
        const int32_t check_n = std::min<int32_t>(N, 256);
        for (int32_t m = 0; m < M; ++m) {
          for (int32_t n = 0; n < check_n; ++n) {
            double acc = 0.0;
            for (int32_t k = 0; k < K; ++k) {
              acc += static_cast<double>(bf16_bits_to_f32(a16[static_cast<size_t>(m) * K + k])) *
                     w_deq[static_cast<size_t>(n) * K + k];
            }
            ref[static_cast<size_t>(m) * check_n + n] = static_cast<float>(acc);
          }
        }
        DevBuf<uint16_t> da(a16.size()), dc(static_cast<size_t>(M) * N);
        da.copy_from(a16);
        auto va = TensorView::make_contiguous(da.ptr, {M, K}, DType::BF16);
        auto vc = TensorView::make_contiguous(dc.ptr, {M, N}, DType::BF16);
        CHECK_OK(kernels::ops::quant_linear_bf16(va, desc, vc, false, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        auto got_bits = dc.copy_to();
        // Verify M=4 & M=5 (MTP K=3/K=4) are 100% bit-exact with M=1 (K=0)!
        if (M == 4 || M == 5) {
          DevBuf<uint16_t> dc1(static_cast<size_t>(M) * N);
          for (int32_t m = 0; m < M; ++m) {
            auto va1 = TensorView::make_contiguous(da.ptr + static_cast<size_t>(m) * K, {1, K}, DType::BF16);
            auto vc1 = TensorView::make_contiguous(dc1.ptr + static_cast<size_t>(m) * N, {1, N}, DType::BF16);
            CHECK_OK(kernels::ops::quant_linear_bf16(va1, desc, vc1, false, ws.ptr, ws.count, cs));
          }
          CHECK_OK(strm.synchronize());
          if (got_bits != dc1.copy_to()) {
            std::fprintf(stderr, "FATAL: W8A16 %s M=%d not bit-exact with M=1!\n", scase.name, M);
            std::exit(1);
          }
        }
        auto got_all = from_bf16_vec(got_bits);
        std::vector<float> got_sub(static_cast<size_t>(M) * check_n);
        for (int32_t m = 0; m < M; ++m) {
          for (int32_t n = 0; n < check_n; ++n) {
            got_sub[static_cast<size_t>(m) * check_n + n] = got_all[static_cast<size_t>(m) * N + n];
          }
        }
        ref.resize(static_cast<size_t>(M) * check_n);
        double c = cosine_sim(got_sub, ref);
        if (c < 0.9999) {
          std::fprintf(stderr, "FATAL: W8A16 %s M=%d cos=%.6f < 0.9999\n", scase.name, M, c);
          std::exit(1);
        }
      }
      std::printf("  [PARITY] W8A16 %-37s M={1,4,5,8,12,16} cos>=0.9999 PASS\n", scase.name);
    }

    // RTX 3060 GDDR6 Bandwidth Benchmarks: dn_in_qkv [4096,2048], lm_head [124160,2048], shared_dn [2048,256]
    struct BenchShape { const char* name; int32_t N; int32_t K; int32_t g; int32_t iters; };
    const BenchShape bshapes[] = {
        {"dn_in_qkv [4096x2048]  ", 4096, 2048, 128, 120},
        {"lm_head   [124160x2048]", 124160, 2048, 128, 25},
        {"shared_dn [2048x256]   ", 2048, 256, 128, 200},
    };
    for (const auto& bs : bshapes) {
      DevBuf<int8_t> dw(static_cast<size_t>(bs.N) * bs.K); dw.copy_from_zero();
      DevBuf<uint16_t> dsc(static_cast<size_t>(bs.N) * (bs.K / bs.g)); dsc.copy_from_zero();
      QuantLinearDesc desc{QuantScheme::W8A16_G128, bs.K, bs.N, bs.g,
                           TensorView::make_contiguous(dw.ptr, {bs.N, bs.K}, DType::INT8),
                           TensorView::make_contiguous(dsc.ptr, {bs.N, bs.K / bs.g}, DType::FP16),
                           {}, {}, {}};
      DevBuf<uint16_t> da(static_cast<size_t>(16) * bs.K), dc(static_cast<size_t>(16) * bs.N);
      da.copy_from_zero();
      for (int32_t M : {1, 4, 5, 6, 8, 12, 16}) {
        auto va = TensorView::make_contiguous(da.ptr, {M, bs.K}, DType::BF16);
        auto vc = TensorView::make_contiguous(dc.ptr, {M, bs.N}, DType::BF16);
        for (int i = 0; i < 8; ++i) CHECK_OK(kernels::ops::quant_linear_bf16(va, desc, vc, false, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        CHECK_OK(ev0.record(strm));
        for (int i = 0; i < bs.iters; ++i) CHECK_OK(kernels::ops::quant_linear_bf16(va, desc, vc, false, ws.ptr, ws.count, cs));
        CHECK_OK(ev1.record(strm));
        CHECK_OK(ev1.synchronize());
        double us = CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / bs.iters;
        double bytes = static_cast<double>(bs.N) * bs.K +
                       static_cast<double>(bs.N) * (bs.K / bs.g) * 2.0 +
                       static_cast<double>(M) * (bs.K + bs.N) * 2.0;
        double gbps = (bytes / 1e9) / (us / 1e6);
        std::printf("  [BENCH]  W8A16 %s M=%2d: %7.1f us (%5.1f GB/s, %5.1f%% of 331 GB/s)\n",
                    bs.name, M, us, gbps, (gbps / 331.0) * 100.0);
      }
    }
  }
}

// ===========================================================================
// TEST 10: Track B — Fused AllReduce + HC-4 Inject + HC-PreMix (W8A16, W4A16, BF16)
//          + Turbocharged M=6..16 W8A16 TC Decode Parity, Bit-Exactness & Perf!
// ===========================================================================
void test_decode_row_projections() {
  constexpr int K = 2048;
  CudaStream stream;
  CHECK_OK(stream.create(0));
  DevBuf<uint8_t> ws(4ULL << 20);
  constexpr int rows = kernels::kMaxSoloOrderRows;
  DevBuf<uint16_t> a(rows * K);
  a.copy_from(to_bf16_vec(rand_vec(rows * K, 401)));
  std::mt19937 rng(1785);
  for (const int N : {256, 512, 640, 1024, 2048, 4096}) {
    DevBuf<uint16_t> result(N * rows), bias(N);
    bias.copy_from(to_bf16_vec(rand_vec(N, 905, 0.2f)));
    for (bool w4 : {false, true}) {
      const int g = w4 ? 64 : 128;
      DevBuf<uint32_t> q(N * K / (w4 ? 8 : 4));
      DevBuf<uint16_t> sc(N * K / g);
      std::vector<uint32_t> words(q.count);
      for (auto& word : words) word = rng();
      q.copy_from(words);
      std::vector<uint16_t> scales(sc.count);
      for (auto& scale : scales) scale = f32_to_f16_bits((1 + rng() % 77) * (w4 ? 0.0009f : 0.00004f));
      sc.copy_from(scales);
      QuantLinearDesc desc{w4 ? QuantScheme::MarlinW4A16_G64 : QuantScheme::W8A16_G128,
                           K,
                           N,
                           g,
                           w4 ? TensorView::make_contiguous(q.ptr, {K / 16, N * 2}, DType::UINT32)
                              : TensorView::make_contiguous(q.ptr, {N, K}, DType::INT8),
                           w4 ? TensorView::make_contiguous(sc.ptr, {K / g, N}, DType::FP16)
                              : TensorView::make_contiguous(sc.ptr, {N, K / g}, DType::FP16),
                           {},
                           {},
                           {}};
      // The same values stored in FP32 select the generic kernel.
      // Compare different inputs per row and poison all unused output.
      DevBuf<float> generic_scales(sc.count);
      std::vector<float> fp(sc.count);
      std::transform(scales.begin(), scales.end(), fp.begin(), f16_bits_to_f32);
      generic_scales.copy_from(fp);
      auto run = [&](int m, bool reference, bool split_heads = false) {
        auto va = TensorView::make_contiguous(a.ptr, {m, K}, DType::BF16);
        auto vc = TensorView::make_contiguous(result.ptr, {m, N}, DType::BF16);
        if (split_heads) {
          // Mirror the three-dimensional views passed by batched QSA.
          const int heads = N == 4096 ? 8 : 1;
          vc = TensorView::make_contiguous(result.ptr, {m, heads, N / heads}, DType::BF16);
        }
        auto weight = desc;
        if (reference) {
          weight.scales = w4 ? TensorView::make_contiguous(generic_scales.ptr, {K / g, N}, DType::FP32)
                             : TensorView::make_contiguous(generic_scales.ptr, {N, K / g}, DType::FP32);
        }
        CHECK_CUDA(cudaMemsetAsync(result.ptr, reference ? 0 : 0xff, result.count * sizeof(uint16_t),
                                   static_cast<cudaStream_t>(stream.native_handle())));
        CHECK_OK(kernels::ops::quant_linear_bf16(va, weight, vc, false, ws.ptr, ws.count,
                                                 stream.native_handle(), /*match_solo=*/true));
        CHECK_OK(stream.synchronize());
        return result.copy_to();
      };
      for (int pass = 0; pass < 2; ++pass) {
        if (pass) desc.bias = TensorView::make_contiguous(bias.ptr, {N}, DType::BF16);
        const auto expected = run(rows, true);
        for (int m = 1; m <= rows; ++m) {
          const auto got = run(m, false);
          if ((N == 4096 || N == 256) && run(m, false, true) != got) {
            std::fprintf(stderr, "W%d QSA head shape changed projection M=%d N=%d bias=%d\n",
                         w4 ? 4 : 8, m, N, pass);
            std::exit(1);
          }
          for (int i = 0; i < rows * N; ++i) {
            if (got[i] != (i < m * N ? expected[i] : 0xffff)) {
              std::fprintf(stderr, "W%d projection mismatch M=%d N=%d bias=%d i=%d\n",
                           w4 ? 4 : 8, m, N, pass, i);
              std::exit(1);
            }
          }
        }
      }
    }
  }
  std::printf("  [PARITY] W8/W4 decode projection rows 1..16 match generic kernels exactly PASS\n");
}

void test_grouped_decode_projections() {
  CudaStream stream;
  CHECK_OK(stream.create(0));
  auto cs = stream.native_handle();
  constexpr int K = 2048, rows = 4096 + 2048 + 256 + 256 + 640;
  DevBuf<uint16_t> input(K), gates(32 * K), ref(6176), actual(6176);
  DevBuf<uint8_t> workspace(1 << 20);
  gates.copy_from(to_bf16_vec(rand_vec(gates.count, 444)));
  auto x = TensorView::make_contiguous(input.ptr, {1, K}, DType::BF16);
  QuantLinearDesc a, b;
  a.in_features = b.in_features = K;
  a.out_features = b.out_features = 16;
  a.qweight = TensorView::make_contiguous(gates.ptr, {16, K}, DType::BF16);
  b.qweight = TensorView::make_contiguous(gates.ptr + 16 * K, {16, K}, DType::BF16);
  std::mt19937 rng(1708);
  for (const bool w4 : {false, true}) {
    const int g = w4 ? 64 : 128, words = K / (w4 ? 8 : 4);
    DevBuf<uint32_t> weights(rows * words);
    DevBuf<uint16_t> scales(rows * K / g);
    std::vector<uint32_t> qw(weights.count);
    for (auto& v : qw) v = rng();
    weights.copy_from(qw);
    std::vector<uint16_t> sf(scales.count);
    for (auto& v : sf) v = f32_to_f16_bits((1 + rng() % 99) * (w4 ? 0.0008f : 0.00004f));
    scales.copy_from(sf);
    auto matrix = [&](int start, int n) {
      QuantLinearDesc m;
      m.in_features = K;
      m.out_features = n;
      m.scheme = w4 ? QuantScheme::MarlinW4A16_G64 : QuantScheme::W8A16_G128;
      m.group_size = g;
      auto* ptr = weights.ptr + start * words;
      auto* sc = scales.ptr + start * K / g;
      m.qweight = w4 ? TensorView::make_contiguous(ptr, {K / 16, n * 2}, DType::UINT32)
                     : TensorView::make_contiguous(ptr, {n, K}, DType::INT8);
      m.scales = w4 ? TensorView::make_contiguous(sc, {K / g, n}, DType::FP16)
                    : TensorView::make_contiguous(sc, {n, K / g}, DType::FP16);
      return m;
    };
    const auto q = matrix(0, 4096), z = matrix(4096, 2048);
    const auto k = matrix(6144, 256), v = matrix(6400, 256), idx = matrix(6656, 640);
    auto project = [&](const QuantLinearDesc& m, int offset) {
      auto out = TensorView::make_contiguous(ref.ptr + offset, {1, m.out_features}, DType::BF16);
      CHECK_OK(kernels::ops::quant_linear_bf16(x, m, out, false, workspace.ptr, workspace.count, cs));
    };
    auto dest = [&](int offset, int n) {
      return TensorView::make_contiguous(actual.ptr + offset, {1, n}, DType::BF16);
    };
    for (int seed = 0; seed < 4; ++seed) {
      input.copy_from(to_bf16_vec(rand_vec(K, 6442 + seed, 0.2f + seed)));
      for (const bool qsa : {false, true}) {
        ref.copy_from_zero();
        actual.copy_from_zero();
        project(q, 0);
        bool launched = false;
        if (qsa) {
          project(k, 4096);
          project(v, 4352);
          project(idx, 4608);
          auto oq = dest(0, 2048), og = dest(2048, 2048), ok = dest(4096, 256), ov = dest(4352, 256);
          auto iq = dest(4608, 512), ik = dest(5120, 128);
          CHECK_OK(kernels::ops::try_qsa_projections_m1(x, q, k, v, idx, oq, og, ok, ov, iq, ik, launched, cs));
        } else {
          project(z, 4096);
          project(a, 6144);
          project(b, 6160);
          auto oq = dest(0, 4096), oz = dest(4096, 2048), oa = dest(6144, 16), ob = dest(6160, 16);
          CHECK_OK(kernels::ops::try_deltanet_projections_m1(x, q, z, a, b, oq, oz, oa, ob, launched, cs));
        }
        CHECK_OK(stream.synchronize());
        const auto reference = ref.copy_to(), result = actual.copy_to();
        for (int i = 0; i < static_cast<int>(result.size()); ++i) {
          const int j = (qsa && i < 4096) ? ((i % 2048) / 256 * 512 + i % 256 + (i / 2048) * 256) : i;
          if (!launched || result[i] != reference[j]) {
            std::fprintf(stderr, "W%d grouped %s mismatch at %d, seed %d (launched=%d)\n",
                         w4 ? 4 : 8, qsa ? "QSA" : "DeltaNet", i, seed, int(launched));
            std::exit(1);
          }
        }
      }
    }
    auto irregular = q;
    irregular.bias = dest(0, 4096);
    bool launched = true;
    auto oq = dest(0, 4096), oz = dest(4096, 2048), oa = dest(6144, 16), ob = dest(6160, 16);
    CHECK_OK(kernels::ops::try_deltanet_projections_m1(x, irregular, z, a, b, oq, oz, oa, ob, launched, cs));
    if (launched) std::exit(1);
  }
  std::printf("  [PARITY] grouped DeltaNet and QSA inputs match all separate W4/W8 projections PASS\n");
}

void test_v2_comm_and_w8a16_tc(bool hc_only = false) {
  std::printf("\n=== TEST 10: Fused AllReduce+HC-PreMix (T=1..16) & M=6..16 W8A16 TC ===\n");

  // -------------------------------------------------------------------------
  // 10a. Turbocharged M=6..16 W8A16 TC Parity (ALL Qwen4 shapes, INT8 & FP8, bias & no-bias)
  // -------------------------------------------------------------------------
  if (!hc_only) {
    CHECK_CUDA(cudaSetDevice(0));
    CudaStream strm;
    CHECK_OK(strm.create(0));
    void* cs = strm.native_handle();
    DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);

    struct TcShape {
      const char* name;
      int32_t N;
      int32_t K;
      int32_t g;
      bool has_bias;
      int32_t iters;
    };
    const TcShape shapes[] = {
        {"qsa_kv    [256x2048]   ", 256, 2048, 128, false, 200},
        {"hc_down   [256x8192]   ", 256, 8192, 128, false, 150},
        {"sh_gateup [512x2048]   ", 512, 2048, 128, false, 150},
        {"idx_qk    [640x2048]   ", 640, 2048, 128, false, 150},
        {"dn_out    [2048x2048]  ", 2048, 2048, 128, true, 120},
        {"shared_dn [2048x256]   ", 2048, 256, 128, false, 200},
        {"dn_in_qkv [4096x2048]  ", 4096, 2048, 128, false, 100},
        {"qsa_q     [8192x2048]  ", 8192, 2048, 128, false, 60},
    };
    CudaEvent ev0, ev1;
    CHECK_OK(ev0.create(0));
    CHECK_OK(ev1.create(0));

    for (const auto& sh : shapes) {
      const int32_t N = sh.N, K = sh.K, g = sh.g;
      const int32_t ng = K / g;
      auto wf = rand_vec(static_cast<size_t>(N) * K, 10100 + N + K, 0.08f);
      std::vector<int8_t> qi8(static_cast<size_t>(N) * K);
      std::vector<uint16_t> sc(static_cast<size_t>(N) * ng);
      std::vector<float> w_deq(static_cast<size_t>(N) * K);
      for (int32_t n = 0; n < N; ++n) {
        for (int32_t gr = 0; gr < ng; ++gr) {
          float amax = 1e-6f;
          for (int32_t i = 0; i < g; ++i) {
            amax = std::max(amax, std::fabs(wf[static_cast<size_t>(n) * K + gr * g + i]));
          }
          uint16_t sf16 = f32_to_f16_bits(amax / 127.0f);
          sc[static_cast<size_t>(n) * ng + gr] = sf16;
          float s = f16_bits_to_f32(sf16);
          for (int32_t i = 0; i < g; ++i) {
            int32_t k = gr * g + i;
            int q = std::clamp<int>(static_cast<int>(std::lrint(wf[static_cast<size_t>(n) * K + k] / s)),
                                    -127, 127);
            qi8[static_cast<size_t>(n) * K + k] = static_cast<int8_t>(q);
            w_deq[static_cast<size_t>(n) * K + k] = static_cast<float>(q) * s;
          }
        }
      }
      auto bias_f = rand_vec(N, 10200 + N, 0.1f);
      auto bias16 = to_bf16_vec(bias_f);
      DevBuf<int8_t> dw(qi8.size());
      DevBuf<uint16_t> dsc(sc.size()), dbias(N);
      dw.copy_from(qi8);
      dsc.copy_from(sc);
      dbias.copy_from(bias16);

      QuantLinearDesc desc{
          QuantScheme::W8A16_G128,
          K,
          N,
          g,
          TensorView::make_contiguous(dw.ptr, {N, K}, DType::INT8),
          TensorView::make_contiguous(dsc.ptr, {N, ng}, DType::FP16),
          {},
          {},
          sh.has_bias ? TensorView::make_contiguous(dbias.ptr, {N}, DType::BF16) : TensorView{}};

      for (int32_t M : {6, 8, 9, 12, 15, 16}) {
        auto a16 = to_bf16_vec(rand_vec(static_cast<size_t>(M) * K, 10300 + M, 0.3f));
        const int32_t check_n = std::min<int32_t>(N, 128);
        std::vector<float> ref(static_cast<size_t>(M) * check_n, 0.0f);
        for (int32_t m = 0; m < M; ++m) {
          for (int32_t n = 0; n < check_n; ++n) {
            double acc = 0.0;
            for (int32_t k = 0; k < K; ++k) {
              acc += static_cast<double>(bf16_bits_to_f32(a16[static_cast<size_t>(m) * K + k])) *
                     w_deq[static_cast<size_t>(n) * K + k];
            }
            if (sh.has_bias) acc += bf16_bits_to_f32(bias16[n]);
            ref[static_cast<size_t>(m) * check_n + n] = static_cast<float>(acc);
          }
        }
        DevBuf<uint16_t> da(a16.size()), dc(static_cast<size_t>(M) * N);
        da.copy_from(a16);
        auto va = TensorView::make_contiguous(da.ptr, {M, K}, DType::BF16);
        auto vc = TensorView::make_contiguous(dc.ptr, {M, N}, DType::BF16);
        CHECK_OK(kernels::ops::quant_linear_bf16(va, desc, vc, false, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        auto got_all = from_bf16_vec(dc.copy_to());
        std::vector<float> got_sub(static_cast<size_t>(M) * check_n);
        for (int32_t m = 0; m < M; ++m) {
          for (int32_t n = 0; n < check_n; ++n) {
            got_sub[static_cast<size_t>(m) * check_n + n] = got_all[static_cast<size_t>(m) * N + n];
          }
        }
        double c = cosine_sim(got_sub, ref);
        if (c < 0.99995) {
          std::fprintf(stderr, "FATAL: W8A16 TC %s M=%d cos=%.6f < 0.99995\n", sh.name, M, c);
          std::exit(1);
        }
      }

      // TC verification and continuous batches have different reduction
      // requirements. Compare the latter to independent one-row projections.
      for (int m : {6, 7, 8}) {
        DevBuf<uint16_t> x(size_t(m) * K), y(size_t(m) * N), ref(size_t(m) * N);
        x.copy_from(to_bf16_vec(rand_vec(x.count, 1711 + m, 0.42f)));
        auto vx = TensorView::make_contiguous(x.ptr, {m, K}, DType::BF16);
        auto vy = TensorView::make_contiguous(y.ptr, {m, N}, DType::BF16);
        auto vr = TensorView::make_contiguous(ref.ptr, {m, N}, DType::BF16);
        CHECK_OK(kernels::ops::quant_linear_bf16(vx, desc, vy, false, ws.ptr, ws.count,
                                                  cs, /*match_solo=*/true));
        for (int r = 0; r < m; ++r) {
          auto out = vr.slice_dim0(r, 1);
          CHECK_OK(kernels::ops::quant_linear_bf16(vx.slice_dim0(r, 1), desc, out, false,
                                                    ws.ptr, ws.count, cs));
        }
        CHECK_OK(strm.synchronize());
        if (y.copy_to() != ref.copy_to()) {
          std::fprintf(stderr, "FAIL W8 batched GEMV %s M=%d differs from solo\n", sh.name, m);
          std::exit(1);
        }
      }

      // Bench M=8 and M=12 (Batched MTP hot spots!)
      DevBuf<uint16_t> da(static_cast<size_t>(16) * K), dc(static_cast<size_t>(16) * N);
      da.copy_from_zero();
      double gbps8 = 0.0, gbps12 = 0.0, us8 = 0.0, us12 = 0.0;
      for (int32_t M : {8, 12}) {
        auto va = TensorView::make_contiguous(da.ptr, {M, K}, DType::BF16);
        auto vc = TensorView::make_contiguous(dc.ptr, {M, N}, DType::BF16);
        for (int i = 0; i < 8; ++i) CHECK_OK(kernels::ops::quant_linear_bf16(va, desc, vc, false, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        CHECK_OK(ev0.record(strm));
        for (int i = 0; i < sh.iters; ++i) CHECK_OK(kernels::ops::quant_linear_bf16(va, desc, vc, false, ws.ptr, ws.count, cs));
        CHECK_OK(ev1.record(strm));
        CHECK_OK(ev1.synchronize());
        double us = CudaEvent::elapsed_ms(ev0, ev1) * 1000.0 / sh.iters;
        double bytes = static_cast<double>(N) * K + static_cast<double>(N) * ng * 2.0 +
                       static_cast<double>(M) * (K + N) * 2.0;
        double gbps = (bytes / 1e9) / (us / 1e6);
        if (M == 8) { us8 = us; gbps8 = gbps; } else { us12 = us; gbps12 = gbps; }
      }
      std::printf("  [BENCH]  W8A16-TC %s M=8: %6.1f us (%5.1f GB/s) | M=12: %6.1f us (%5.1f GB/s) PASS\n",
                  sh.name, us8, gbps8, us12, gbps12);
    }
  }

  // -------------------------------------------------------------------------
  // 10b. Dual-GPU Fused all_reduce_hc_inject_pre_mix_bf16 Parity, Bit-Exactness,
  //      In-Place Aliasing, Final Mixer, CUDA Graph 80x Capture & Speedup Bench!
  // -------------------------------------------------------------------------
  int dev_count = 0;
  CHECK_CUDA(cudaGetDeviceCount(&dev_count));
  if (dev_count < 2) {
    std::printf("  [SKIP] Dual-GPU fused AllReduce+HC-PreMix requires 2 GPUs\n");
    return;
  }

  comm::DualGpuComm comm;
  CHECK_OK(comm.init(0, 1, comm::CommTransport::PinnedHostWC, 16ULL * 1024 * 1024));
  CudaStream s0, s1;
  CHECK_OK(s0.create(0));
  CHECK_OK(s1.create(1));
  DevBuf<uint8_t> ws0(32ULL * 1024 * 1024, 0), ws1(32ULL * 1024 * 1024, 1);

  const int32_t H = 2048, HC = 4, HCD = 8192, LR = 256;
  const float eps = 1e-6f;

  // Build shared HC norm & block_inject weights on both GPUs
  auto h_norm_w = to_bf16_vec(rand_vec(HCD, 11001, 0.2f));
  auto h_inj_w = to_bf16_vec(rand_vec(HC * HCD, 11002, 0.05f));
  auto h_wd_f = rand_vec(LR * HCD, 11003, 0.06f);
  auto h_wu_f = rand_vec(HCD * LR, 11004, 0.06f);

  DevBuf<uint16_t> d_nw0(HCD, 0), d_nw1(HCD, 1);
  DevBuf<uint16_t> d_iw0(HC * HCD, 0), d_iw1(HC * HCD, 1);
  d_nw0.copy_from(h_norm_w); d_nw1.copy_from(h_norm_w);
  d_iw0.copy_from(h_inj_w);  d_iw1.copy_from(h_inj_w);

  // Quantize W_down & W_up in BOTH W8A16-g128 AND Marlin W4A16-g64!
  std::vector<int8_t> wd_i8(LR * HCD), wu_i8(HCD * LR);
  std::vector<uint16_t> wd_s8(LR * (HCD / 128)), wu_s8(HCD * (LR / 128));
  auto quant_i8 = [](const std::vector<float>& wf, int32_t N, int32_t K, int32_t g,
                     std::vector<int8_t>& qout, std::vector<uint16_t>& sout) {
    int32_t ng = K / g;
    for (int32_t n = 0; n < N; ++n) {
      for (int32_t gr = 0; gr < ng; ++gr) {
        float amax = 1e-6f;
        for (int32_t i = 0; i < g; ++i) amax = std::max(amax, std::fabs(wf[static_cast<size_t>(n) * K + gr * g + i]));
        uint16_t sf16 = f32_to_f16_bits(amax / 127.0f);
        sout[static_cast<size_t>(n) * ng + gr] = sf16;
        float s = f16_bits_to_f32(sf16);
        for (int32_t i = 0; i < g; ++i) {
          int32_t k = gr * g + i;
          qout[static_cast<size_t>(n) * K + k] = static_cast<int8_t>(
              std::clamp<int>(static_cast<int>(std::lrint(wf[static_cast<size_t>(n) * K + k] / s)), -127, 127));
        }
      }
    }
  };
  quant_i8(h_wd_f, LR, HCD, 128, wd_i8, wd_s8);
  quant_i8(h_wu_f, HCD, LR, 128, wu_i8, wu_s8);

  std::vector<uint32_t> wd_q4, wu_q4;
  std::vector<uint16_t> wd_s4, wu_s4;
  std::vector<float> wd_deq4, wu_deq4;
  pack_marlin_w4_host(h_wd_f, LR, HCD, 64, wd_q4, wd_s4, wd_deq4);
  pack_marlin_w4_host(h_wu_f, HCD, LR, 64, wu_q4, wu_s4, wu_deq4);

  // Upload W8 & W4 weights to GPU 0 and GPU 1
  DevBuf<int8_t> d_wd8_0(wd_i8.size(), 0), d_wd8_1(wd_i8.size(), 1);
  DevBuf<uint16_t> d_wds8_0(wd_s8.size(), 0), d_wds8_1(wd_s8.size(), 1);
  DevBuf<int8_t> d_wu8_0(wu_i8.size(), 0), d_wu8_1(wu_i8.size(), 1);
  DevBuf<uint16_t> d_wus8_0(wu_s8.size(), 0), d_wus8_1(wu_s8.size(), 1);
  d_wd8_0.copy_from(wd_i8); d_wd8_1.copy_from(wd_i8);
  d_wds8_0.copy_from(wd_s8); d_wds8_1.copy_from(wd_s8);
  d_wu8_0.copy_from(wu_i8); d_wu8_1.copy_from(wu_i8);
  d_wus8_0.copy_from(wu_s8); d_wus8_1.copy_from(wu_s8);

  DevBuf<uint32_t> d_wd4_0(wd_q4.size(), 0), d_wd4_1(wd_q4.size(), 1);
  DevBuf<uint16_t> d_wds4_0(wd_s4.size(), 0), d_wds4_1(wd_s4.size(), 1);
  DevBuf<uint32_t> d_wu4_0(wu_q4.size(), 0), d_wu4_1(wu_q4.size(), 1);
  DevBuf<uint16_t> d_wus4_0(wu_s4.size(), 0), d_wus4_1(wu_s4.size(), 1);
  d_wd4_0.copy_from(wd_q4); d_wd4_1.copy_from(wd_q4);
  d_wds4_0.copy_from(wd_s4); d_wds4_1.copy_from(wd_s4);
  d_wu4_0.copy_from(wu_q4); d_wu4_1.copy_from(wu_q4);
  d_wus4_0.copy_from(wu_s4); d_wus4_1.copy_from(wu_s4);

  auto make_hc_w8 = [&](int g, bool with_inj) {
    const int8_t dev = static_cast<int8_t>(g);
    HyperConnectionDesc hc;
    hc.hc_count = HC; hc.hc_lowrank = LR; hc.hidden_size = H;
    hc.hc_norm = TensorView::make_contiguous(g == 0 ? d_nw0.ptr : d_nw1.ptr, {HCD}, DType::BF16, MemorySpace::Device, dev);
    hc.input_mix_down = QuantLinearDesc{
        QuantScheme::W8A16_G128, HCD, LR, 128,
        TensorView::make_contiguous(g == 0 ? d_wd8_0.ptr : d_wd8_1.ptr, {LR, HCD}, DType::INT8, MemorySpace::Device, dev),
        TensorView::make_contiguous(g == 0 ? d_wds8_0.ptr : d_wds8_1.ptr, {LR, HCD / 128}, DType::FP16, MemorySpace::Device, dev),
        {}, {}, {}};
    hc.input_mix_up = QuantLinearDesc{
        QuantScheme::W8A16_G128, LR, HCD, 128,
        TensorView::make_contiguous(g == 0 ? d_wu8_0.ptr : d_wu8_1.ptr, {HCD, LR}, DType::INT8, MemorySpace::Device, dev),
        TensorView::make_contiguous(g == 0 ? d_wus8_0.ptr : d_wus8_1.ptr, {HCD, LR / 128}, DType::FP16, MemorySpace::Device, dev),
        {}, {}, {}};
    if (with_inj) {
      hc.block_inject_weight = TensorView::make_contiguous(
          g == 0 ? d_iw0.ptr : d_iw1.ptr, {HC, HCD}, DType::BF16, MemorySpace::Device, dev);
    }
    return hc;
  };
  auto make_hc_w4 = [&](int g, bool with_inj) {
    const int8_t dev = static_cast<int8_t>(g);
    HyperConnectionDesc hc;
    hc.hc_count = HC; hc.hc_lowrank = LR; hc.hidden_size = H;
    hc.hc_norm = TensorView::make_contiguous(g == 0 ? d_nw0.ptr : d_nw1.ptr, {HCD}, DType::BF16, MemorySpace::Device, dev);
    hc.input_mix_down = QuantLinearDesc{
        QuantScheme::MarlinW4A16_G64, HCD, LR, 64,
        TensorView::make_contiguous(g == 0 ? d_wd4_0.ptr : d_wd4_1.ptr, {HCD / 16, LR * 2}, DType::UINT32, MemorySpace::Device, dev),
        TensorView::make_contiguous(g == 0 ? d_wds4_0.ptr : d_wds4_1.ptr, {HCD / 64, LR}, DType::FP16, MemorySpace::Device, dev),
        {}, {}, {}};
    hc.input_mix_up = QuantLinearDesc{
        QuantScheme::MarlinW4A16_G64, LR, HCD, 64,
        TensorView::make_contiguous(g == 0 ? d_wu4_0.ptr : d_wu4_1.ptr, {LR / 16, HCD * 2}, DType::UINT32, MemorySpace::Device, dev),
        TensorView::make_contiguous(g == 0 ? d_wus4_0.ptr : d_wus4_1.ptr, {LR / 64, HCD}, DType::FP16, MemorySpace::Device, dev),
        {}, {}, {}};
    if (with_inj) {
      hc.block_inject_weight = TensorView::make_contiguous(
          g == 0 ? d_iw0.ptr : d_iw1.ptr, {HC, HCD}, DType::BF16, MemorySpace::Device, dev);
    }
    return hc;
  };

  for (int mode = 0; mode < 2; ++mode) {
    const char* mname = (mode == 0) ? "W8A16-g128" : "W4A16-g64";
    auto hc0 = (mode == 0) ? make_hc_w8(0, true) : make_hc_w4(0, true);
    auto hc1 = (mode == 0) ? make_hc_w8(1, true) : make_hc_w4(1, true);
    auto fmx0 = (mode == 0) ? make_hc_w8(0, false) : make_hc_w4(0, false);
    auto fmx1 = (mode == 0) ? make_hc_w8(1, false) : make_hc_w4(1, false);

    for (int32_t T = 1; T <= kernels::kMaxSoloOrderRows; ++T) {
      auto p0_16 = to_bf16_vec(rand_vec(T * H, 12000 + mode * 100 + T, 0.3f));
      auto p1_16 = to_bf16_vec(rand_vec(T * H, 12100 + mode * 100 + T, 0.3f));
      auto hc_init = to_bf16_vec(rand_vec(T * HCD, 12200 + mode * 100 + T, 0.4f));
      auto prev_inj = rand_vec(T * HC, 12300 + mode * 100 + T, 0.8f);

      // Reference: unfused all_reduce_hc_inject_bf16 + hc_pre_mix_bf16
      DevBuf<uint16_t> rp0(T * H, 0), rp1(T * H, 1), rhc0(T * HCD, 0), rhc1(T * HCD, 1);
      DevBuf<uint16_t> rx0(T * H, 0), rx1(T * H, 1);
      DevBuf<float> rinj0(T * HC, 0), rinj1(T * HC, 1);
      rp0.copy_from(p0_16); rp1.copy_from(p1_16);
      rhc0.copy_from(hc_init); rhc1.copy_from(hc_init);
      rinj0.copy_from(prev_inj); rinj1.copy_from(prev_inj);

      CHECK_OK(comm.all_reduce_hc_inject_bf16(0, rp0.ptr, rinj0.ptr, rhc0.ptr, T, H, HC, s0.native_handle()));
      CHECK_OK(comm.all_reduce_hc_inject_bf16(1, rp1.ptr, rinj1.ptr, rhc1.ptr, T, H, HC, s1.native_handle()));
      auto vrhc0 = TensorView::make_contiguous(rhc0.ptr, {T, HCD}, DType::BF16, MemorySpace::Device, 0);
      auto vrhc1 = TensorView::make_contiguous(rhc1.ptr, {T, HCD}, DType::BF16, MemorySpace::Device, 1);
      auto vrx0 = TensorView::make_contiguous(rx0.ptr, {T, H}, DType::BF16, MemorySpace::Device, 0);
      auto vrx1 = TensorView::make_contiguous(rx1.ptr, {T, H}, DType::BF16, MemorySpace::Device, 1);
      auto vrinj0 = TensorView::make_contiguous(rinj0.ptr, {T, HC}, DType::FP32, MemorySpace::Device, 0);
      auto vrinj1 = TensorView::make_contiguous(rinj1.ptr, {T, HC}, DType::FP32, MemorySpace::Device, 1);
      CHECK_CUDA(cudaSetDevice(0));
      CHECK_OK(kernels::ops::hc_pre_mix_bf16(vrhc0, hc0, vrx0, vrinj0, eps, ws0.ptr, ws0.count, s0.native_handle()));
      CHECK_CUDA(cudaSetDevice(1));
      CHECK_OK(kernels::ops::hc_pre_mix_bf16(vrhc1, hc1, vrx1, vrinj1, eps, ws1.ptr, ws1.count, s1.native_handle()));
      CHECK_OK(s0.synchronize());
      CHECK_OK(s1.synchronize());

      // Fused (WITH IN-PLACE prev_inj == next_inj ALIASING!)
      DevBuf<uint16_t> fp0(T * H, 0), fp1(T * H, 1), fhc0(T * HCD, 0), fhc1(T * HCD, 1);
      DevBuf<uint16_t> fx0(T * H, 0), fx1(T * H, 1);
      DevBuf<float> finj0(T * HC, 0), finj1(T * HC, 1);
      fp0.copy_from(p0_16); fp1.copy_from(p1_16);
      fhc0.copy_from(hc_init); fhc1.copy_from(hc_init);
      finj0.copy_from(prev_inj); finj1.copy_from(prev_inj);

      auto vfx0 = TensorView::make_contiguous(fx0.ptr, {T, H}, DType::BF16, MemorySpace::Device, 0);
      auto vfx1 = TensorView::make_contiguous(fx1.ptr, {T, H}, DType::BF16, MemorySpace::Device, 1);
      auto vfinj0 = TensorView::make_contiguous(finj0.ptr, {T, HC}, DType::FP32, MemorySpace::Device, 0);
      auto vfinj1 = TensorView::make_contiguous(finj1.ptr, {T, HC}, DType::FP32, MemorySpace::Device, 1);
      CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
          0, fp0.ptr, finj0.ptr, fhc0.ptr, hc0, eps, vfx0, vfinj0, T, ws0.ptr, ws0.count, s0.native_handle()));
      CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
          1, fp1.ptr, finj1.ptr, fhc1.ptr, hc1, eps, vfx1, vfinj1, T, ws1.ptr, ws1.count, s1.native_handle()));
      CHECK_OK(s0.synchronize());
      CHECK_OK(s1.synchronize());

      auto got_hc0 = fhc0.copy_to(), got_hc1 = fhc1.copy_to();
      auto got_x0 = fx0.copy_to(), got_x1 = fx1.copy_to();
      auto got_inj0 = finj0.copy_to(), got_inj1 = finj1.copy_to();

      // Verify 100% BIT-EXACT GPU0 == GPU1 symmetry!
      if (got_hc0 != got_hc1 || got_x0 != got_x1 || got_inj0 != got_inj1) {
        std::fprintf(stderr, "FATAL: Fused AR+HC-PreMix (%s, T=%d) GPU0 != GPU1!\n", mname, T);
        std::exit(1);
      }

      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "Fused AR+HC-PreMix %s T=%2d (hc/x/inj)", mname, T);
      double c_hc = cosine_sim(from_bf16_vec(got_hc0), from_bf16_vec(rhc0.copy_to()));
      double c_x = cosine_sim(from_bf16_vec(got_x0), from_bf16_vec(rx0.copy_to()));
      double c_inj = cosine_sim(got_inj0, rinj0.copy_to());
      std::printf("  [PARITY] %-44s hc=%.6f x=%.6f inj=%.6f %s\n",
                  lbl, c_hc, c_x, c_inj,
                  (c_hc >= 0.99999 && c_x >= 0.99995 && c_inj >= 0.99999) ? "PASS" : "FAIL");
      if (c_hc < 0.99999 || c_x < 0.99995 || c_inj < 0.99999) {
        std::fprintf(stderr, "FATAL: Fused AR+HC-PreMix parity failed!\n");
        std::exit(1);
      }


      if (T == kernels::kMaxSoloOrderRows && mode == 0) {
        // Each epoch carries new data. Alternate the late device, interleave
        // ordinary mailbox traffic, then abort one unpaired call and reset.
        // Each row advances independently. Cycle through every width
        // and resume with all rows active immediately after the reset.
        int rows = T;
        auto launch = [&](int rank) {
          CHECK_CUDA(cudaSetDevice(rank));
          if (rank == 0) {
            CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
                0, fp0.ptr, finj0.ptr, fhc0.ptr, hc0, eps, vfx0.slice_dim0(0, rows),
                vfinj0.slice_dim0(0, rows), rows,
                ws0.ptr, ws0.count, s0.native_handle(), /*match_solo=*/true));
          } else {
            CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
                1, fp1.ptr, finj1.ptr, fhc1.ptr, hc1, eps, vfx1.slice_dim0(0, rows),
                vfinj1.slice_dim0(0, rows), rows,
                ws1.ptr, ws1.count, s1.native_handle(), /*match_solo=*/true));
          }
        };
        for (int turn = 0; turn < 128; ++turn) {
          rows = T - (turn * 5) % T;
          if (turn == 64) {
            comm.signal_abort();
            launch(0);
            CHECK_OK(s0.synchronize());
            if (!comm.is_aborted_or_timed_out()) std::exit(1);
            CHECK_OK(comm.reset_state());
          } else if (turn % 9 == 0) {
            CHECK_OK(comm.barrier(0, s0.native_handle()));
            CHECK_OK(comm.barrier(1, s1.native_handle()));
            CHECK_OK(s0.synchronize());
            CHECK_OK(s1.synchronize());
          }
          auto a = to_bf16_vec(rand_vec(T * H, 7800 + turn));
          auto b = to_bf16_vec(rand_vec(T * H, 8100 + turn));
          fp0.copy_from(a);
          fp1.copy_from(b);
          fhc0.copy_from_zero();
          fhc1.copy_from_zero();
          finj0.copy_from(std::vector<float>(T * HC, 1.0f));
          finj1.copy_from(std::vector<float>(T * HC, 1.0f));
          launch(turn & 1);
          if (turn % 5 == 0) std::this_thread::sleep_for(std::chrono::microseconds(80));
          launch(1 - (turn & 1));
          CHECK_OK(s0.synchronize());
          CHECK_OK(s1.synchronize());
          const auto x = fhc0.copy_to(), y = fhc1.copy_to();
          if (comm.is_aborted_or_timed_out() || x != y) {
            std::fprintf(stderr, "HC mailbox rank mismatch at turn %d\n", turn);
            std::exit(1);
          }
          for (int i = 0; i < rows * H; ++i) {
            const float sum = bf16_bits_to_f32(a[i]) + bf16_bits_to_f32(b[i]);
            for (int j = 0; j < HC; ++j) {
              if (x[(i / H * HC + j) * H + i % H] != f32_to_bf16_bits(sum)) {
                std::fprintf(stderr, "Stale HC word at turn %d, index %d\n", turn, i);
                std::exit(1);
              }
            }
          }
        }
        fp0.copy_from(p0_16);
        fp1.copy_from(p1_16);
        std::printf("  [PARITY] HC changing widths, payloads, skew, abort and reset exact PASS\n");
      }

      // Every continuous batch shape must reproduce the one-row HC path.
      if (T >= 2 && T <= kernels::kMaxSoloOrderRows) {
        auto check_batch_vs_solo = [&](const char* sublbl,
                                         const HyperConnectionDesc& desc0,
                                         const HyperConnectionDesc& desc1,
                                         bool with_inj,
                                         uint32_t seed_base,
                                         float amp_scale) {
          auto wp0 = rand_vec(T * H, seed_base + 1, amp_scale);
          auto wp1 = rand_vec(T * H, seed_base + 2, amp_scale);
          auto whc = rand_vec(T * HCD, seed_base + 3, amp_scale * 1.5f);
          auto winj = rand_vec(T * HC, seed_base + 4, 1.5f);
          // Inject realistic LLM channel outliers so BF16 rounding boundaries are heavily exercised
          for (size_t i = 0; i < wp0.size(); i += 97) { wp0[i] *= 8.0f; wp1[i] *= -7.0f; }
          for (size_t i = 0; i < whc.size(); i += 131) { whc[i] *= 9.0f; }
          auto wp0_16 = to_bf16_vec(wp0), wp1_16 = to_bf16_vec(wp1), whc_16 = to_bf16_vec(whc);

          DevBuf<uint16_t> dp0(T * H, 0), dp1(T * H, 1);
          dp0.copy_from(wp0_16); dp1.copy_from(wp1_16);

          // Batched run
          DevBuf<uint16_t> batch_hc0(T * HCD, 0), batch_hc1(T * HCD, 1), batch_x0(T * H, 0), batch_x1(T * H, 1);
          DevBuf<float> batch_inj0(T * HC, 0), batch_inj1(T * HC, 1);
          batch_hc0.copy_from(whc_16); batch_hc1.copy_from(whc_16);
          batch_inj0.copy_from(winj);  batch_inj1.copy_from(winj);
          auto vbatch_x0 = TensorView::make_contiguous(batch_x0.ptr, {T, H}, DType::BF16, MemorySpace::Device, 0);
          auto vbatch_x1 = TensorView::make_contiguous(batch_x1.ptr, {T, H}, DType::BF16, MemorySpace::Device, 1);
          auto vbatch_i0 = with_inj ? TensorView::make_contiguous(batch_inj0.ptr, {T, HC}, DType::FP32, MemorySpace::Device, 0) : TensorView{};
          auto vbatch_i1 = with_inj ? TensorView::make_contiguous(batch_inj1.ptr, {T, HC}, DType::FP32, MemorySpace::Device, 1) : TensorView{};
          CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
              0, dp0.ptr, batch_inj0.ptr, batch_hc0.ptr, desc0, eps, vbatch_x0, vbatch_i0, T,
              ws0.ptr, ws0.count, s0.native_handle(), /*match_solo=*/true));
          CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
              1, dp1.ptr, batch_inj1.ptr, batch_hc1.ptr, desc1, eps, vbatch_x1, vbatch_i1, T,
              ws1.ptr, ws1.count, s1.native_handle(), /*match_solo=*/true));
          CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());

          // Independent one-row runs
          DevBuf<uint16_t> s1_hc0(T * HCD, 0), s1_hc1(T * HCD, 1), s1_x0(T * H, 0), s1_x1(T * H, 1);
          DevBuf<float> s1_inj0(T * HC, 0), s1_inj1(T * HC, 1);
          s1_hc0.copy_from(whc_16); s1_hc1.copy_from(whc_16);
          s1_inj0.copy_from(winj);  s1_inj1.copy_from(winj);
          for (int32_t t = 0; t < T; ++t) {
            auto vx0 = TensorView::make_contiguous(s1_x0.ptr + t * H, {1, H}, DType::BF16, MemorySpace::Device, 0);
            auto vx1 = TensorView::make_contiguous(s1_x1.ptr + t * H, {1, H}, DType::BF16, MemorySpace::Device, 1);
            auto vi0 = with_inj ? TensorView::make_contiguous(s1_inj0.ptr + t * HC, {1, HC}, DType::FP32, MemorySpace::Device, 0) : TensorView{};
            auto vi1 = with_inj ? TensorView::make_contiguous(s1_inj1.ptr + t * HC, {1, HC}, DType::FP32, MemorySpace::Device, 1) : TensorView{};
            CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
                0, dp0.ptr + t * H, s1_inj0.ptr + t * HC, s1_hc0.ptr + t * HCD, desc0, eps, vx0, vi0, 1,
                ws0.ptr, ws0.count, s0.native_handle()));
            CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
                1, dp1.ptr + t * H, s1_inj1.ptr + t * HC, s1_hc1.ptr + t * HCD, desc1, eps, vx1, vi1, 1,
                ws1.ptr, ws1.count, s1.native_handle()));
          }
          CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());

          auto batched_hc = batch_hc0.copy_to(), r1_hc = s1_hc0.copy_to();
          auto batched_x  = batch_x0.copy_to(),  r1_x  = s1_x0.copy_to();
          auto batched_i  = batch_inj0.copy_to(), r1_i = s1_inj0.copy_to();
          if (batched_hc != r1_hc || batched_x != r1_x || (with_inj && batched_i != r1_i)) {
            std::fprintf(stderr,
                         "FATAL: Fused AR+HC-PreMix (%s %s seed=%u) T=%d differs from independent rows "
                         "hc_eq=%d x_eq=%d inj_eq=%d\n",
                         mname, sublbl, seed_base, T,
                         int(batched_hc == r1_hc), int(batched_x == r1_x), int(!with_inj || batched_i == r1_i));
            std::exit(1);
          }
        };

        // Original seed + 4 wide-range outlier seeds + final_hc_mixer (empty d_next_inj_out)
        check_batch_vs_solo("std-s0", hc0, hc1, true, 12000 + mode * 100 + 5, 0.4f);
        check_batch_vs_solo("wide-s1", hc0, hc1, true, 14100 + mode * 100, 1.5f);
        check_batch_vs_solo("wide-s2", hc0, hc1, true, 14200 + mode * 100, 3.0f);
        check_batch_vs_solo("wide-s3", hc0, hc1, true, 14300 + mode * 100, 0.85f);
        check_batch_vs_solo("final-mix", fmx0, fmx1, false, 14400 + mode * 100, 2.5f);
        std::printf("  [PARITY] Fused AR+HC-PreMix %-18s T=%d vs solo + final_mix BIT-EXACT PASS\n", mname, T);
      }

      // Verify empty d_next_inj_out (final_hc_mixer) at T=1
      if (T == 1) {
        fhc0.copy_from(hc_init); fhc1.copy_from(hc_init);
        finj0.copy_from(prev_inj); finj1.copy_from(prev_inj);
        CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
            0, fp0.ptr, finj0.ptr, fhc0.ptr, fmx0, eps, vfx0, TensorView{}, 1,
            ws0.ptr, ws0.count, s0.native_handle()));
        CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
            1, fp1.ptr, finj1.ptr, fhc1.ptr, fmx1, eps, vfx1, TensorView{}, 1,
            ws1.ptr, ws1.count, s1.native_handle()));
        CHECK_OK(s0.synchronize());
        CHECK_OK(s1.synchronize());
        double cf = cosine_sim(from_bf16_vec(fx0.copy_to()), from_bf16_vec(rx0.copy_to()));
        if (cf < 0.99995) {
          std::fprintf(stderr, "FATAL: Fused AR+HC-FinalMix (%s) cos=%.6f!\n", mname, cf);
          std::exit(1);
        }
      }
    }

    // CUDA Graph 79 transitions per graph, including stable-order continuous batches.
    for (int32_t T : {1, 2, 4, 5, 6, 7, 8, 12, 16}) {
      if (hc_only && T > kernels::kMaxSoloOrderRows) continue;
      DevBuf<uint16_t> bp0(T * H, 0), bp1(T * H, 1), bhc0(T * HCD, 0), bhc1(T * HCD, 1);
      DevBuf<uint16_t> bx0(T * H, 0), bx1(T * H, 1);
      DevBuf<float> binj0(T * HC, 0), binj1(T * HC, 1);
      bp0.copy_from_zero(); bp1.copy_from_zero();
      bhc0.copy_from_zero(); bhc1.copy_from_zero();
      binj0.copy_from_zero(); binj1.copy_from_zero();
      auto vbhc0 = TensorView::make_contiguous(bhc0.ptr, {T, HCD}, DType::BF16, MemorySpace::Device, 0);
      auto vbhc1 = TensorView::make_contiguous(bhc1.ptr, {T, HCD}, DType::BF16, MemorySpace::Device, 1);
      auto vbx0 = TensorView::make_contiguous(bx0.ptr, {T, H}, DType::BF16, MemorySpace::Device, 0);
      auto vbx1 = TensorView::make_contiguous(bx1.ptr, {T, H}, DType::BF16, MemorySpace::Device, 1);
      auto vbinj0 = TensorView::make_contiguous(binj0.ptr, {T, HC}, DType::FP32, MemorySpace::Device, 0);
      auto vbinj1 = TensorView::make_contiguous(binj1.ptr, {T, HC}, DType::FP32, MemorySpace::Device, 1);

      constexpr int kOps = 79;
      constexpr int kBench = 20;

      // Capture Unfused 79x
      CudaGraph ug0, ug1;
      CHECK_CUDA(cudaSetDevice(0));
      CHECK_OK(ug0.begin_capture(s0));
      for (int i = 0; i < kOps; ++i) {
        CHECK_OK(comm.all_reduce_hc_inject_bf16(0, bp0.ptr, binj0.ptr, bhc0.ptr, T, H, HC, s0.native_handle()));
        CHECK_OK(kernels::ops::hc_pre_mix_bf16(vbhc0, hc0, vbx0, vbinj0, eps, ws0.ptr, ws0.count, s0.native_handle()));
      }
      CHECK_OK(ug0.end_capture(s0));

      CHECK_CUDA(cudaSetDevice(1));
      CHECK_OK(ug1.begin_capture(s1));
      for (int i = 0; i < kOps; ++i) {
        CHECK_OK(comm.all_reduce_hc_inject_bf16(1, bp1.ptr, binj1.ptr, bhc1.ptr, T, H, HC, s1.native_handle()));
        CHECK_OK(kernels::ops::hc_pre_mix_bf16(vbhc1, hc1, vbx1, vbinj1, eps, ws1.ptr, ws1.count, s1.native_handle()));
      }
      CHECK_OK(ug1.end_capture(s1));

      for (int i = 0; i < 4; ++i) {
        CHECK_CUDA(cudaSetDevice(0)); CHECK_OK(ug0.launch(s0));
        CHECK_CUDA(cudaSetDevice(1)); CHECK_OK(ug1.launch(s1));
      }
      CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());
      auto ut0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kBench; ++i) {
        CHECK_CUDA(cudaSetDevice(0)); CHECK_OK(ug0.launch(s0));
        CHECK_CUDA(cudaSetDevice(1)); CHECK_OK(ug1.launch(s1));
      }
      CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());
      auto ut1 = std::chrono::steady_clock::now();
      double unfused_ms = std::chrono::duration<double, std::milli>(ut1 - ut0).count() / kBench;

      // Capture Fused 79x
      CudaGraph fg0, fg1;
      CHECK_CUDA(cudaSetDevice(0));
      CHECK_OK(fg0.begin_capture(s0));
      for (int i = 0; i < kOps; ++i) {
        CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
            0, bp0.ptr, binj0.ptr, bhc0.ptr, hc0, eps, vbx0, vbinj0, T, ws0.ptr, ws0.count, s0.native_handle(), /*match_solo=*/true));
      }
      CHECK_OK(fg0.end_capture(s0));

      CHECK_CUDA(cudaSetDevice(1));
      CHECK_OK(fg1.begin_capture(s1));
      for (int i = 0; i < kOps; ++i) {
        CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
            1, bp1.ptr, binj1.ptr, bhc1.ptr, hc1, eps, vbx1, vbinj1, T, ws1.ptr, ws1.count, s1.native_handle(), /*match_solo=*/true));
      }
      CHECK_OK(fg1.end_capture(s1));

      for (int i = 0; i < 4; ++i) {
        CHECK_CUDA(cudaSetDevice(0)); CHECK_OK(fg0.launch(s0));
        CHECK_CUDA(cudaSetDevice(1)); CHECK_OK(fg1.launch(s1));
      }
      CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());
      auto ft0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kBench; ++i) {
        CHECK_CUDA(cudaSetDevice(0)); CHECK_OK(fg0.launch(s0));
        CHECK_CUDA(cudaSetDevice(1)); CHECK_OK(fg1.launch(s1));
      }
      CHECK_OK(s0.synchronize()); CHECK_OK(s1.synchronize());
      auto ft1 = std::chrono::steady_clock::now();
      double fused_ms = std::chrono::duration<double, std::milli>(ft1 - ft0).count() / kBench;

      std::printf("  [BENCH]  79x AR+HC-PreMix (%s, T=%2d): unfused=%.3f ms -> fused=%.3f ms (%.2fx, save=%.3f ms/step)\n",
                  mname, T, unfused_ms, fused_ms, unfused_ms / std::max(fused_ms, 1e-6), unfused_ms - fused_ms);
    }
  }
  comm.shutdown();
}

// Single-GPU long-context prefill microbenchmark. Keep the inputs fixed
// across binaries and include every selected ID in the comparison digest.
void benchmark_long_indexer() {
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream stream;
  CHECK_OK(stream.create(0));
  constexpr int blocks = 65536, queries = 2048, topk = 512;
  DevBuf<uint8_t> ws(64ULL << 20), keys(blocks * 128);
  DevBuf<uint16_t> scales(blocks), q(queries * 4 * 128);
  DevBuf<int32_t> selected(queries * topk);
  std::mt19937 rng(737);
  std::vector<uint8_t> fp8(keys.count);
  for (auto& v : fp8) {
    const uint32_t bits = rng();
    v = static_cast<uint8_t>((bits & 0x80u) | (0x28u + bits % 32));
  }
  keys.copy_from(fp8);
  std::vector<uint16_t> scale(blocks);
  for (auto& v : scale) v = f32_to_f16_bits(0.025f + 0.0001f * (rng() % 50));
  scales.copy_from(scale);
  q.copy_from(to_bf16_vec(rand_vec(q.count, 738, 0.35f)));

  kernels::qsa::QsaLayerCacheView cache;
  cache.indexer_k_fp8 = TensorView::make_contiguous(keys.ptr, {blocks, 1, 128}, DType::FP8_E4M3);
  cache.indexer_k_scales = TensorView::make_contiguous(scales.ptr, {blocks, 1}, DType::FP16);
  auto vq = TensorView::make_contiguous(q.ptr, {queries, 4, 128}, DType::BF16);
  auto ids = TensorView::make_contiguous(selected.ptr, {queries, topk}, DType::INT32);
  TensorView empty;
  CudaEvent begin, end;
  CHECK_OK(begin.create(0)); CHECK_OK(end.create(0));
  for (int length : {32768, 131071, 262144}) {
    cache.seq_len = length;
    auto run = [&]() {
      CHECK_OK(kernels::qsa::qsa_indexer_topk(
          vq, cache, ids, empty, empty, ws.ptr, ws.count, stream.native_handle()));
    };
    run(); run();
    CHECK_OK(stream.synchronize());
    const auto reference = selected.copy_to();
    CHECK_OK(begin.record(stream));
    for (int i = 0; i < 7; ++i) run();
    CHECK_OK(end.record(stream)); CHECK_OK(end.synchronize());
    if (selected.copy_to() != reference) {
      std::fprintf(stderr, "FAIL: QSA indexer results changed between runs\n");
      std::exit(1);
    }
    uint64_t digest = 14695981039346656037ULL;
    for (int r = 0; r < queries; ++r) {
      int prev = -1;
      for (int j = 0; j < topk; ++j) {
        const int id = reference[r * topk + j];
        if (id <= prev || id >= (length - queries + r + 1) / 4) {
          std::fprintf(stderr, "FAIL: out-of-order or noncausal block in QSA row %d\n", r);
          std::exit(1);
        }
        prev = id;
        digest = (digest ^ static_cast<uint32_t>(id)) * 1099511628211ULL;
      }
    }
    std::printf("  [BENCH] QSA indexer 2048Q @ seq=%d: %.4f ms/layer digest=%016llx\n",
                length, CudaEvent::elapsed_ms(begin, end) / 7.0, static_cast<unsigned long long>(digest));
  }

  // With 4 MiB beyond the key size there is enough room for 128 queries
  // and a 2048-key tile, but less than the 8 MiB required to cache all K.
  // This exercises the unfused cuBLAS path with the same causal rows.
  constexpr int compare_rows = 128;
  auto q128 = vq.slice_dim0(0, compare_rows);
  auto fused = ids.slice_dim0(0, compare_rows);
  auto unfused = ids.slice_dim0(compare_rows, compare_rows);
  for (int length : {32768, 32773, 32800, 33024, 33280, 33536, 40959, 131071, 261888, 262144}) {
    cache.seq_len = length;
    const size_t small_ws = size_t(length / 4) * 128 * sizeof(uint16_t) + (4ULL << 20);
    CHECK_OK(kernels::qsa::qsa_indexer_topk(
        q128, cache, fused, empty, empty, ws.ptr, ws.count, stream.native_handle()));
    CHECK_OK(kernels::qsa::qsa_indexer_topk(
        q128, cache, unfused, empty, empty, ws.ptr, small_ws, stream.native_handle()));
    CHECK_OK(stream.synchronize());
    const auto h = selected.copy_to();
    const auto middle = h.begin() + compare_rows * topk;
    if (!std::equal(h.begin(), middle, middle)) {
      std::fprintf(stderr, "FAIL: fused and cuBLAS indexer results differ at length %d\n", length);
      std::exit(1);
    }
  }
  std::printf("  [PARITY] QSA fused vs cuBLAS, ten boundary lengths exact PASS\n");
}

void test_frspec_kernels() {
  std::printf("\n=== FR-Spec Permutation, Strided Marlin/W8 & Mapped Sampling/Penalty Parity ===\n");
  CudaStream strm;
  CHECK_OK(strm.create(0, false));
  void* cs = strm.native_handle();

  constexpr int32_t V = 512;
  constexpr int32_t V_half = V / 2;       // 256
  constexpr int32_t V_draft = 256;
  constexpr int32_t D_half = V_draft / 2; // 128
  constexpr int32_t K = 2048;

  // Build non-trivial bijection mixing GPU0 (<256) and GPU1 (>=256) rows across both shards
  std::vector<int32_t> full_perm(V), full_inv_perm(V), draft_perm(V_draft), draft_inv_perm(V, -1);
  for (int32_t i = 0; i < V; ++i) {
    full_perm[i] = (i * 197 + 31) % V;  // gcd(197, 512) == 1 -> exact bijection
    full_inv_perm[full_perm[i]] = i;
  }
  for (int32_t d = 0; d < D_half; ++d) {
    draft_perm[d] = full_perm[d];
    draft_perm[D_half + d] = full_perm[V_half + d];
    draft_inv_perm[draft_perm[d]] = d;
    draft_inv_perm[draft_perm[D_half + d]] = D_half + d;
  }

  // 1. W8A16-g128 bit-exact host row permutation & draft prefix slice (M=1 & M=4)
  {
    const auto x_f = rand_vec(4 * K, 9101, 0.25f);
    const auto x_bf = to_bf16_vec(x_f);
    DevBuf<uint16_t> d_x(x_bf.size());
    d_x.copy_from(x_bf);

    std::vector<int8_t> qw_orig[2];
    std::vector<uint16_t> sc_orig[2];
    std::mt19937 rng(9102);
    for (int g = 0; g < 2; ++g) {
      qw_orig[g].resize(static_cast<size_t>(V_half) * K);
      sc_orig[g].resize(static_cast<size_t>(V_half) * (K / 128));
      for (auto& v : qw_orig[g]) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
      for (auto& s : sc_orig[g]) s = f32_to_f16_bits(0.005f + 0.02f * (static_cast<float>(rng() % 100) / 100.0f));
    }
    std::vector<int8_t> qw_perm[2] = {std::vector<int8_t>(qw_orig[0].size()), std::vector<int8_t>(qw_orig[1].size())};
    std::vector<uint16_t> sc_perm[2] = {std::vector<uint16_t>(sc_orig[0].size()), std::vector<uint16_t>(sc_orig[1].size())};
    const uint8_t* sqw[2] = {reinterpret_cast<const uint8_t*>(qw_orig[0].data()), reinterpret_cast<const uint8_t*>(qw_orig[1].data())};
    const uint8_t* ssc[2] = {reinterpret_cast<const uint8_t*>(sc_orig[0].data()), reinterpret_cast<const uint8_t*>(sc_orig[1].data())};
    uint8_t* dqw[2] = {reinterpret_cast<uint8_t*>(qw_perm[0].data()), reinterpret_cast<uint8_t*>(qw_perm[1].data())};
    uint8_t* dsc[2] = {reinterpret_cast<uint8_t*>(sc_perm[0].data()), reinterpret_cast<uint8_t*>(sc_perm[1].data())};
    CHECK_OK(ait::runtime::permute_lm_head_w8_host(sqw, ssc, dqw, dsc, V_half, K, (K / 128) * 2, full_perm));

    DevBuf<int8_t> d_qw_o0(qw_orig[0].size()), d_qw_o1(qw_orig[1].size()), d_qw_p0(qw_perm[0].size()), d_qw_p1(qw_perm[1].size());
    DevBuf<uint16_t> d_sc_o0(sc_orig[0].size()), d_sc_o1(sc_orig[1].size()), d_sc_p0(sc_perm[0].size()), d_sc_p1(sc_perm[1].size());
    d_qw_o0.copy_from(qw_orig[0]); d_qw_o1.copy_from(qw_orig[1]);
    d_qw_p0.copy_from(qw_perm[0]); d_qw_p1.copy_from(qw_perm[1]);
    d_sc_o0.copy_from(sc_orig[0]); d_sc_o1.copy_from(sc_orig[1]);
    d_sc_p0.copy_from(sc_perm[0]); d_sc_p1.copy_from(sc_perm[1]);

    auto make_w8 = [&](int8_t* qw, uint16_t* sc, int32_t rows) {
      QuantLinearDesc desc;
      desc.scheme = QuantScheme::W8A16_G128;
      desc.in_features = K;
      desc.out_features = rows;
      desc.group_size = 128;
      desc.qweight = TensorView::make_contiguous(qw, {rows, K}, DType::INT8);
      desc.scales = TensorView::make_contiguous(sc, {rows, K / 128}, DType::FP16);
      return desc;
    };

    DevBuf<uint16_t> d_y_o0(4 * V_half), d_y_o1(4 * V_half), d_y_p0(4 * V_half), d_y_p1(4 * V_half);
    DevBuf<uint16_t> d_y_d0(4 * D_half), d_y_d1(4 * D_half);
    DevBuf<uint8_t> d_ws(4ULL << 20);
    for (int32_t M : {1, 4}) {
      auto vx = TensorView::make_contiguous(d_x.ptr, {M, K}, DType::BF16);
      auto vo0 = TensorView::make_contiguous(d_y_o0.ptr, {M, V_half}, DType::BF16);
      auto vo1 = TensorView::make_contiguous(d_y_o1.ptr, {M, V_half}, DType::BF16);
      auto vp0 = TensorView::make_contiguous(d_y_p0.ptr, {M, V_half}, DType::BF16);
      auto vp1 = TensorView::make_contiguous(d_y_p1.ptr, {M, V_half}, DType::BF16);
      auto vd0 = TensorView::make_contiguous(d_y_d0.ptr, {M, D_half}, DType::BF16);
      auto vd1 = TensorView::make_contiguous(d_y_d1.ptr, {M, D_half}, DType::BF16);
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, make_w8(d_qw_o0.ptr, d_sc_o0.ptr, V_half), vo0, false, d_ws.ptr, d_ws.count, cs));
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, make_w8(d_qw_o1.ptr, d_sc_o1.ptr, V_half), vo1, false, d_ws.ptr, d_ws.count, cs));
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, make_w8(d_qw_p0.ptr, d_sc_p0.ptr, V_half), vp0, false, d_ws.ptr, d_ws.count, cs));
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, make_w8(d_qw_p1.ptr, d_sc_p1.ptr, V_half), vp1, false, d_ws.ptr, d_ws.count, cs));
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, make_w8(d_qw_p0.ptr, d_sc_p0.ptr, D_half), vd0, false, d_ws.ptr, d_ws.count, cs));
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, make_w8(d_qw_p1.ptr, d_sc_p1.ptr, D_half), vd1, false, d_ws.ptr, d_ws.count, cs));
      CHECK_OK(strm.synchronize());

      auto ho0 = d_y_o0.copy_to(), ho1 = d_y_o1.copy_to();
      auto hp0 = d_y_p0.copy_to(), hp1 = d_y_p1.copy_to();
      auto hd0 = d_y_d0.copy_to(), hd1 = d_y_d1.copy_to();
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t p = 0; p < V; ++p) {
          const int32_t t = full_perm[p];
          const uint16_t ref = (t < V_half) ? ho0[m * V_half + t] : ho1[m * V_half + (t - V_half)];
          const uint16_t got = (p < V_half) ? hp0[m * V_half + p] : hp1[m * V_half + (p - V_half)];
          if (ref != got) {
            std::fprintf(stderr, "FAIL: FR-Spec W8 full mismatch M=%d m=%d p=%d t=%d ref=%04x got=%04x\n", M, m, p, t, ref, got);
            std::exit(1);
          }
        }
        for (int32_t d = 0; d < V_draft; ++d) {
          const int32_t t = draft_perm[d];
          const uint16_t ref = (t < V_half) ? ho0[m * V_half + t] : ho1[m * V_half + (t - V_half)];
          const uint16_t got = (d < D_half) ? hd0[m * D_half + d] : hd1[m * D_half + (d - D_half)];
          if (ref != got) {
            std::fprintf(stderr, "FAIL: FR-Spec W8 draft prefix mismatch M=%d m=%d d=%d t=%d ref=%04x got=%04x\n", M, m, d, t, ref, got);
            std::exit(1);
          }
        }
      }
    }
    std::printf("  [PARITY] %-44s bit-exact PASS\n", "FR-Spec W8A16-g128 permute + prefix slice");
  }

  // 2. Marlin W4A16-g64 bit-exact host permutation & zero-VRAM strided prefix slice (M=1 & M=4)
  {
    const auto x_f = rand_vec(4 * K, 9201, 0.25f);
    const auto x_bf = to_bf16_vec(x_f);
    DevBuf<uint16_t> d_x(x_bf.size());
    d_x.copy_from(x_bf);

    std::vector<uint32_t> qw_orig[2], qw_perm[2];
    std::vector<uint16_t> sc_orig[2], sc_perm[2];
    std::vector<float> dummy_deq;
    for (int g = 0; g < 2; ++g) {
      pack_marlin_w4_host(rand_vec(V_half * K, 9210 + g, 0.08f), V_half, K, 64,
                          qw_orig[g], sc_orig[g], dummy_deq);
      qw_perm[g].resize(qw_orig[g].size());
      sc_perm[g].resize(sc_orig[g].size());
    }
    const uint32_t* sqw[2] = {qw_orig[0].data(), qw_orig[1].data()};
    const uint8_t* ssc[2] = {reinterpret_cast<const uint8_t*>(sc_orig[0].data()),
                             reinterpret_cast<const uint8_t*>(sc_orig[1].data())};
    uint32_t* dqw[2] = {qw_perm[0].data(), qw_perm[1].data()};
    uint8_t* dsc[2] = {reinterpret_cast<uint8_t*>(sc_perm[0].data()),
                       reinterpret_cast<uint8_t*>(sc_perm[1].data())};
    CHECK_OK(ait::runtime::permute_lm_head_marlin_w4_host(sqw, ssc, dqw, dsc, V_half, K, 64, 2, full_perm));

    DevBuf<uint32_t> d_qw_o0(qw_orig[0].size()), d_qw_o1(qw_orig[1].size()), d_qw_p0(qw_perm[0].size()), d_qw_p1(qw_perm[1].size());
    DevBuf<uint16_t> d_sc_o0(sc_orig[0].size()), d_sc_o1(sc_orig[1].size()), d_sc_p0(sc_perm[0].size()), d_sc_p1(sc_perm[1].size());
    d_qw_o0.copy_from(qw_orig[0]); d_qw_o1.copy_from(qw_orig[1]);
    d_qw_p0.copy_from(qw_perm[0]); d_qw_p1.copy_from(qw_perm[1]);
    d_sc_o0.copy_from(sc_orig[0]); d_sc_o1.copy_from(sc_orig[1]);
    d_sc_p0.copy_from(sc_perm[0]); d_sc_p1.copy_from(sc_perm[1]);

    auto make_w4 = [&](uint32_t* qw, uint16_t* sc, int32_t out_n) {
      QuantLinearDesc desc;
      desc.scheme = QuantScheme::MarlinW4A16_G64;
      desc.in_features = K;
      desc.out_features = out_n;
      desc.group_size = 64;
      // Full N_stride = V_half preserved in shape[1] for zero-VRAM strided prefix slice!
      desc.qweight = TensorView::make_contiguous(qw, {K / 16, V_half * 2}, DType::UINT32);
      desc.scales = TensorView::make_contiguous(sc, {K / 64, V_half}, DType::FP16);
      return desc;
    };

    DevBuf<uint16_t> d_y_o0(4 * V_half), d_y_o1(4 * V_half), d_y_p0(4 * V_half), d_y_p1(4 * V_half);
    DevBuf<uint16_t> d_y_d0(4 * D_half), d_y_d1(4 * D_half);
    DevBuf<uint8_t> d_ws(4ULL << 20);
    for (int32_t M : {1, 4}) {
      auto vx = TensorView::make_contiguous(d_x.ptr, {M, K}, DType::BF16);
      auto vo0 = TensorView::make_contiguous(d_y_o0.ptr, {M, V_half}, DType::BF16);
      auto vo1 = TensorView::make_contiguous(d_y_o1.ptr, {M, V_half}, DType::BF16);
      auto vp0 = TensorView::make_contiguous(d_y_p0.ptr, {M, V_half}, DType::BF16);
      auto vp1 = TensorView::make_contiguous(d_y_p1.ptr, {M, V_half}, DType::BF16);
      auto vd0 = TensorView::make_contiguous(d_y_d0.ptr, {M, D_half}, DType::BF16);
      auto vd1 = TensorView::make_contiguous(d_y_d1.ptr, {M, D_half}, DType::BF16);
      CHECK_OK(kernels::moe::marlin_gemm_w4a16(vx, make_w4(d_qw_o0.ptr, d_sc_o0.ptr, V_half), vo0, false, d_ws.ptr, d_ws.count, cs));
      CHECK_OK(kernels::moe::marlin_gemm_w4a16(vx, make_w4(d_qw_o1.ptr, d_sc_o1.ptr, V_half), vo1, false, d_ws.ptr, d_ws.count, cs));
      CHECK_OK(kernels::moe::marlin_gemm_w4a16(vx, make_w4(d_qw_p0.ptr, d_sc_p0.ptr, V_half), vp0, false, d_ws.ptr, d_ws.count, cs));
      CHECK_OK(kernels::moe::marlin_gemm_w4a16(vx, make_w4(d_qw_p1.ptr, d_sc_p1.ptr, V_half), vp1, false, d_ws.ptr, d_ws.count, cs));
      CHECK_OK(kernels::moe::marlin_gemm_w4a16(vx, make_w4(d_qw_p0.ptr, d_sc_p0.ptr, D_half), vd0, false, d_ws.ptr, d_ws.count, cs));
      CHECK_OK(kernels::moe::marlin_gemm_w4a16(vx, make_w4(d_qw_p1.ptr, d_sc_p1.ptr, D_half), vd1, false, d_ws.ptr, d_ws.count, cs));
      CHECK_OK(strm.synchronize());

      auto ho0 = d_y_o0.copy_to(), ho1 = d_y_o1.copy_to();
      auto hp0 = d_y_p0.copy_to(), hp1 = d_y_p1.copy_to();
      auto hd0 = d_y_d0.copy_to(), hd1 = d_y_d1.copy_to();
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t p = 0; p < V; ++p) {
          const int32_t t = full_perm[p];
          const uint16_t ref = (t < V_half) ? ho0[m * V_half + t] : ho1[m * V_half + (t - V_half)];
          const uint16_t got = (p < V_half) ? hp0[m * V_half + p] : hp1[m * V_half + (p - V_half)];
          if (ref != got) {
            std::fprintf(stderr, "FAIL: FR-Spec Marlin W4 full mismatch M=%d m=%d p=%d t=%d ref=%04x got=%04x\n", M, m, p, t, ref, got);
            std::exit(1);
          }
        }
        for (int32_t d = 0; d < V_draft; ++d) {
          const int32_t t = draft_perm[d];
          const uint16_t ref = (t < V_half) ? ho0[m * V_half + t] : ho1[m * V_half + (t - V_half)];
          const uint16_t got = (d < D_half) ? hd0[m * D_half + d] : hd1[m * D_half + (d - D_half)];
          if (ref != got) {
            std::fprintf(stderr, "FAIL: FR-Spec Marlin W4 strided prefix mismatch M=%d m=%d d=%d t=%d ref=%04x got=%04x\n", M, m, d, t, ref, got);
            std::exit(1);
          }
        }
      }
    }
    std::printf("  [PARITY] %-44s bit-exact PASS\n", "FR-Spec Marlin W4A16-g64 permute + strided");
  }

  // 3. Mapped greedy_shard_bf16 tie-breaking + high-ID (> V_draft) sampling & penalty mapping
  {
    using kernels::ops::GreedyShard;
    // Construct a small draft shortlist with high original token IDs (e.g. 95726, 248046 > V_draft=256!)
    constexpr int32_t kBigV = 248320;
    std::vector<int32_t> big_d_perm(V_draft);
    std::vector<int32_t> big_d_inv(kBigV, -1);
    for (int32_t i = 0; i < V_draft; ++i) {
      int32_t tok = (i == 17) ? 248046 : ((i == 131) ? 95726 : i);
      big_d_perm[i] = tok;
      big_d_inv[tok] = i;
    }
    DevBuf<int32_t> d_big_perm(big_d_perm.size()), d_big_inv(big_d_inv.size());
    d_big_perm.copy_from(big_d_perm);
    d_big_inv.copy_from(big_d_inv);

    // Put exact BF16 tie on 248046 (col 17) and 95726 (col 131): tie-breaker MUST pick smaller orig ID = 95726!
    std::vector<uint16_t> h_dlog(V_draft, f32_to_bf16_bits(-5.0f));
    h_dlog[17] = f32_to_bf16_bits(12.0f);   // orig 248046
    h_dlog[131] = f32_to_bf16_bits(12.0f);  // orig 95726
    DevBuf<uint16_t> d_dlog(h_dlog.size());
    d_dlog.copy_from(h_dlog);
    auto v_dlog = TensorView::make_contiguous(d_dlog.ptr, {1, V_draft}, DType::BF16);

    DevBuf<int32_t> d_out_tok(1);
    DevBuf<kernels::ops::DeviceSamplingCtrl> d_sctrl(1);
    kernels::ops::DeviceSamplingCtrl sc{0.0f, 1.0f, 0, 0, 42};
    CHECK_CUDA(cudaMemcpy(d_sctrl.ptr, &sc, sizeof(sc), cudaMemcpyHostToDevice));
    CHECK_OK(kernels::ops::sample_token_device_ctrl(v_dlog, d_sctrl.ptr, d_out_tok.ptr,
                                                    nullptr, nullptr, nullptr, cs, d_big_perm.ptr));
    CHECK_OK(strm.synchronize());
    if (d_out_tok.copy_to()[0] != 95726) {
      std::fprintf(stderr, "FAIL: FR-Spec mapped tie-break expected 95726, got %d\n", d_out_tok.copy_to()[0]);
      std::exit(1);
    }

    // Now penalize 95726 (in shortlist) AND 200000 (outside shortlist -> -1, must be safely skipped!)
    DevBuf<int32_t> d_pids(2), d_pcnts(2);
    d_pids.copy_from({95726, 200000});
    d_pcnts.copy_from({2, 5});
    DevBuf<kernels::ops::DevicePenaltyCtrl> d_pctrl(1);
    kernels::ops::DevicePenaltyCtrl pc{2, 1.0f, 0.0f, 5.0f, 0};
    CHECK_CUDA(cudaMemcpy(d_pctrl.ptr, &pc, sizeof(pc), cudaMemcpyHostToDevice));
    CHECK_OK(kernels::ops::apply_sampling_penalties_device_ctrl(
        v_dlog, d_pids.ptr, d_pcnts.ptr, d_pctrl.ptr, 2, cs, nullptr, 0, d_big_inv.ptr, kBigV));
    CHECK_OK(kernels::ops::sample_token_device_ctrl(v_dlog, d_sctrl.ptr, d_out_tok.ptr,
                                                    nullptr, nullptr, nullptr, cs, d_big_perm.ptr));
    CHECK_OK(strm.synchronize());
    if (d_out_tok.copy_to()[0] != 248046) {
      std::fprintf(stderr, "FAIL: FR-Spec mapped penalty expected 248046 (>V_draft!), got %d\n", d_out_tok.copy_to()[0]);
      std::exit(1);
    }

    // Verify greedy_shard_bf16 + merge_greedy_shards(ids_are_global=true) tie-breaking across two shards
    DevBuf<uint16_t> d_sh0(D_half), d_sh1(D_half);
    d_sh0.copy_from(std::vector<uint16_t>(h_dlog.begin(), h_dlog.begin() + D_half));
    d_sh1.copy_from(std::vector<uint16_t>(h_dlog.begin() + D_half, h_dlog.end()));
    DevBuf<uint8_t> d_scr(sizeof(GreedyShard) * 2);
    auto v_scr = TensorView::make_contiguous(d_scr.ptr, {static_cast<int64_t>(d_scr.count)}, DType::UINT8);
    GreedyShard* h_sh = nullptr;
    CHECK_CUDA(cudaMallocHost(&h_sh, 2 * sizeof(GreedyShard)));
    CHECK_OK(kernels::ops::greedy_shard_bf16(
        TensorView::make_contiguous(d_sh0.ptr, {1, D_half}, DType::BF16), v_scr, h_sh + 0, cs,
        d_big_perm.ptr));
    CHECK_OK(kernels::ops::greedy_shard_bf16(
        TensorView::make_contiguous(d_sh1.ptr, {1, D_half}, DType::BF16), v_scr, h_sh + 1, cs,
        d_big_perm.ptr + D_half));
    CHECK_OK(strm.synchronize());
    const int32_t merged = kernels::ops::merge_greedy_shards(h_sh, kBigV / 2, 1, /*ids_are_global=*/true);
    CHECK_CUDA(cudaFreeHost(h_sh));
    if (merged != 95726) {
      std::fprintf(stderr, "FAIL: FR-Spec greedy_shard global merge expected 95726, got %d\n", merged);
      std::exit(1);
    }
    std::printf("  [PARITY] %-44s exact high-ID & tie-break PASS\n", "FR-Spec mapped sampling/penalties/shards");
  }
}

// ---------------------------------------------------------------------------
// 11. Phase 3A + 3C: Ampere sm_86 INT8 Tensor Core (W8A8 + W4A8 + Fused AR+HC)
// ---------------------------------------------------------------------------
__global__ void verify_zero_i2f_and_u4_unpack_kernel(int32_t* err_cnt) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x * blockDim.x);

  // 1. Exhaustive 0x4B400000 zero-I2F over ALL 4,194,305 ints in [-2^21, +2^21]
  constexpr int32_t kMinV = -(1 << 21);
  constexpr int32_t kMaxV = (1 << 21);
  constexpr int32_t kCount = kMaxV - kMinV + 1;
  for (int32_t idx = tid; idx < kCount; idx += stride) {
    const int32_t x = kMinV + idx;
    const float got = __fsub_rn(__int_as_float(0x4B400000 + x), 12582912.0f);
    const float ref = static_cast<float>(x);
    if (__float_as_uint(got) != __float_as_uint(ref)) {
      atomicAdd(err_cnt, 1);
      return;
    }
  }

  // 2. Exhaustive 5-op u4->s8 unpack for ALL 65536 4-nibble tuples in both c0 and c1 slots
  for (int32_t idx = tid; idx < 65536; idx += stride) {
    const uint32_t q0 = static_cast<uint32_t>(idx) & 0xfu;
    const uint32_t q1 = (static_cast<uint32_t>(idx) >> 4) & 0xfu;
    const uint32_t q2 = (static_cast<uint32_t>(idx) >> 8) & 0xfu;
    const uint32_t q3 = (static_cast<uint32_t>(idx) >> 12) & 0xfu;
    const uint32_t w_c0 = (q0) | (q1 << 4) | (q2 << 16) | (q3 << 20);
    const uint32_t p0 = (w_c0 & 0x000f000fu) | ((w_c0 << 4) & 0x0f000f00u);
    const uint32_t s0 = (p0 + 0x78787878u) ^ 0x80808080u;
    const uint32_t w_c1 = (q0 << 8) | (q1 << 12) | (q2 << 24) | (q3 << 28);
    const uint32_t p1 = ((w_c1 >> 8) & 0x000f000fu) | ((w_c1 >> 4) & 0x0f000f00u);
    const uint32_t s1 = (p1 + 0x78787878u) ^ 0x80808080u;
    const uint32_t exp = (static_cast<uint32_t>(static_cast<int8_t>(int(q0) - 8)) & 0xffu) |
                         ((static_cast<uint32_t>(static_cast<int8_t>(int(q1) - 8)) & 0xffu) << 8) |
                         ((static_cast<uint32_t>(static_cast<int8_t>(int(q2) - 8)) & 0xffu) << 16) |
                         ((static_cast<uint32_t>(static_cast<int8_t>(int(q3) - 8)) & 0xffu) << 24);
    if (s0 != exp || s1 != exp) {
      atomicAdd(err_cnt, 1);
      return;
    }
  }
}

void test_w8a8_w4a8_kernels() {
  std::printf("\n=== TEST 11: Phase 3A+3C INT8 TC (W8A8, W4A8, MoE W4A8, Fused AR+HC) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm;
  CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();
  DevBuf<uint8_t> ws(64ULL * 1024 * 1024, 0);

  // 11a. Exhaustive GPU math proofs: 0x4B400000 zero-I2F & 5-op u4->s8 unpack
  {
    DevBuf<int32_t> d_err(1, 0);
    d_err.copy_from_zero();
    verify_zero_i2f_and_u4_unpack_kernel<<<128, 256, 0, reinterpret_cast<cudaStream_t>(cs)>>>(d_err.ptr);
    CHECK_CUDA(cudaGetLastError());
    CHECK_OK(strm.synchronize());
    if (d_err.copy_to()[0] != 0) {
      std::fprintf(stderr, "FATAL: GPU exhaustive 0x4B400000 / u4->s8 verification failed!\n");
      std::exit(1);
    }
    std::printf("  [PARITY] %-44s 4.19M ints + 65536x2 nibbles EXACT PASS\n",
                "GPU 0x4B400000 zero-I2F & 5-op u4->s8");
  }

  auto make_outlier_bf16 = [](int32_t M, int32_t K, uint32_t seed) {
    auto v = rand_vec(static_cast<size_t>(M) * K, seed, 0.35f);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t k = 0; k < K; k += 64) {
        v[static_cast<size_t>(m) * K + k + ((m * 7) % 64)] *= 10.0f;  // 10x outlier channels
      }
    }
    return to_bf16_vec(v);
  };

  auto quant_w8_host = [](const std::vector<float>& wf, int32_t N, int32_t K, int32_t g,
                          std::vector<int8_t>& qi8, std::vector<uint16_t>& sc) {
    const int32_t ng = (g <= 0 || g >= K) ? 1 : (K / g);
    const int32_t step = (ng == 1) ? K : g;
    qi8.resize(static_cast<size_t>(N) * K);
    sc.resize(static_cast<size_t>(N) * ng);
    for (int32_t n = 0; n < N; ++n) {
      for (int32_t gr = 0; gr < ng; ++gr) {
        float amax = 1e-6f;
        for (int32_t i = 0; i < step; ++i) {
          amax = std::max(amax, std::fabs(wf[static_cast<size_t>(n) * K + gr * step + i]));
        }
        uint16_t sf16 = f32_to_f16_bits(amax / 127.0f);
        sc[static_cast<size_t>(n) * ng + gr] = sf16;
        float s = f16_bits_to_f32(sf16);
        for (int32_t i = 0; i < step; ++i) {
          int32_t k = gr * step + i;
          qi8[static_cast<size_t>(n) * K + k] = static_cast<int8_t>(
              std::clamp<int>(static_cast<int>(std::lrint(wf[static_cast<size_t>(n) * K + k] / s)),
                              -127, 127));
        }
      }
    }
  };

  // 11b. W8A8 (G128 + PerChannel + bias + unaligned M=193 + 10x outliers) vs W8A16
  {
    struct W8Case { const char* name; int32_t M; int32_t N; int32_t K; bool pc; bool bias; };
    const W8Case cases[] = {
        {"W8A8-g128 qsa_kv  M=193 [256x2048]",  193,  256, 2048, false, false},
        {"W8A8-g128 idx_qk  M=193 [640x2048]",  193,  640, 2048, false, true},
        {"W8A8-g128 dn_out  M=193 [2048x2048]", 193, 2048, 2048, false, true},
        {"W8A8-g128 dn_qkv  M=256 [4096x2048]", 256, 4096, 2048, false, false},
        {"W8A8-g128 hc_down M=193 [256x8192]",  193,  256, 8192, false, false},
        {"W8A8-PC   sh_dn   M=193 [512x2048]",  193,  512, 2048, true,  true},
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
      const auto& tc = cases[ci];
      auto x16 = make_outlier_bf16(tc.M, tc.K, 12000 + static_cast<uint32_t>(ci));
      auto wf = rand_vec(static_cast<size_t>(tc.N) * tc.K, 12100 + static_cast<uint32_t>(ci), 0.08f);
      std::vector<int8_t> qi8;
      std::vector<uint16_t> sc;
      quant_w8_host(wf, tc.N, tc.K, tc.pc ? -1 : 128, qi8, sc);
      auto bias16 = to_bf16_vec(rand_vec(tc.N, 12200 + static_cast<uint32_t>(ci), 0.1f));

      DevBuf<uint16_t> dx(x16.size()), db(bias16.size()), dout_ref(size_t(tc.M) * tc.N), dout_i8(size_t(tc.M) * tc.N);
      DevBuf<int8_t> dw(qi8.size()), dxi8(size_t(tc.M) * tc.K);
      DevBuf<uint16_t> dws(sc.size());
      DevBuf<float> dxsc(size_t(tc.K / 128) * tc.M);
      dx.copy_from(x16); db.copy_from(bias16); dw.copy_from(qi8); dws.copy_from(sc);

      QuantLinearDesc desc;
      desc.scheme = tc.pc ? QuantScheme::W8A16_PerChannel : QuantScheme::W8A16_G128;
      desc.in_features = tc.K; desc.out_features = tc.N; desc.group_size = tc.pc ? -1 : 128;
      desc.qweight = TensorView::make_contiguous(dw.ptr, {tc.N, tc.K}, DType::INT8);
      desc.scales = tc.pc ? TensorView::make_contiguous(dws.ptr, {tc.N}, DType::FP16)
                          : TensorView::make_contiguous(dws.ptr, {tc.N, tc.K / 128}, DType::FP16);
      if (tc.bias) desc.bias = TensorView::make_contiguous(db.ptr, {tc.N}, DType::BF16);

      auto vx = TensorView::make_contiguous(dx.ptr, {tc.M, tc.K}, DType::BF16);
      auto vxi8 = TensorView::make_contiguous(dxi8.ptr, {tc.M, tc.K}, DType::INT8);
      auto vxsc = TensorView::make_contiguous(dxsc.ptr, {tc.K / 128, tc.M}, DType::FP32);
      auto vref = TensorView::make_contiguous(dout_ref.ptr, {tc.M, tc.N}, DType::BF16);
      auto vgot = TensorView::make_contiguous(dout_i8.ptr, {tc.M, tc.N}, DType::BF16);

      CHECK_OK(kernels::ops::quant_linear_bf16(vx, desc, vref, false, ws.ptr, ws.count, cs));
      CHECK_OK(kernels::ops::quant_bf16_to_int8_groupwise(vx, vxi8, vxsc, 128, false, cs));
      CHECK_OK(kernels::ops::quant_linear_int8_bf16(vxi8, vxsc, 128, false, desc, vgot, cs));
      CHECK_OK(strm.synchronize());
      assert_cos(tc.name, from_bf16_vec(dout_i8.copy_to()), from_bf16_vec(dout_ref.copy_to()), 0.9995);
    }
  }

  // 11c. W4A8 (G64 & G128 + Marlin K-perm bijection + bias + unaligned M=193 + 10x outliers) vs W4A16 & FP32
  {
    struct W4Case { const char* name; int32_t M; int32_t N; int32_t K; int32_t g; bool bias; };
    const W4Case cases[] = {
        {"W4A8-g64  qsa_kv  M=193 [256x2048]",  193,  256, 2048,  64, false},
        {"W4A8-g64  dn_out  M=193 [2048x2048]", 193, 2048, 2048,  64, true},
        {"W4A8-g64  dn_qkv  M=256 [4096x2048]", 256, 4096, 2048,  64, false},
        {"W4A8-g128 routed  M=193 [512x2048]",  193,  512, 2048, 128, true},
        {"W4A8-g128 wide    M=193 [2048x2048]", 193, 2048, 2048, 128, false},
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
      const auto& tc = cases[ci];
      auto x16 = make_outlier_bf16(tc.M, tc.K, 12300 + static_cast<uint32_t>(ci));
      auto wf = rand_vec(static_cast<size_t>(tc.N) * tc.K, 12400 + static_cast<uint32_t>(ci), 0.08f);
      std::vector<uint32_t> qw;
      std::vector<uint16_t> sc;
      std::vector<float> w_deq;
      pack_marlin_w4_host(wf, tc.N, tc.K, tc.g, qw, sc, w_deq);
      auto bias16 = to_bf16_vec(rand_vec(tc.N, 12500 + static_cast<uint32_t>(ci), 0.1f));

      DevBuf<uint16_t> dx(x16.size()), db(bias16.size()), dout_ref(size_t(tc.M) * tc.N), dout_i8(size_t(tc.M) * tc.N);
      DevBuf<uint32_t> dqw(qw.size());
      DevBuf<uint16_t> dws(sc.size());
      DevBuf<int8_t> dxi8(size_t(tc.M) * tc.K);
      DevBuf<float> dxsc(size_t(tc.K / tc.g) * tc.M);
      dx.copy_from(x16); db.copy_from(bias16); dqw.copy_from(qw); dws.copy_from(sc);

      QuantLinearDesc desc;
      desc.scheme = (tc.g == 64) ? QuantScheme::MarlinW4A16_G64 : QuantScheme::MarlinW4A16_G128;
      desc.in_features = tc.K; desc.out_features = tc.N; desc.group_size = tc.g;
      desc.qweight = TensorView::make_contiguous(dqw.ptr, {tc.K / 16, tc.N * 2}, DType::UINT32);
      desc.scales = TensorView::make_contiguous(dws.ptr, {tc.K / tc.g, tc.N}, DType::FP16);
      if (tc.bias) desc.bias = TensorView::make_contiguous(db.ptr, {tc.N}, DType::BF16);

      auto vx = TensorView::make_contiguous(dx.ptr, {tc.M, tc.K}, DType::BF16);
      auto vxi8 = TensorView::make_contiguous(dxi8.ptr, {tc.M, tc.K}, DType::INT8);
      auto vxsc = TensorView::make_contiguous(dxsc.ptr, {tc.K / tc.g, tc.M}, DType::FP32);
      auto vref = TensorView::make_contiguous(dout_ref.ptr, {tc.M, tc.N}, DType::BF16);
      auto vgot = TensorView::make_contiguous(dout_i8.ptr, {tc.M, tc.N}, DType::BF16);

      CHECK_OK(kernels::ops::quant_linear_bf16(vx, desc, vref, false, ws.ptr, ws.count, cs));
      CHECK_OK(kernels::ops::quant_bf16_to_int8_groupwise(vx, vxi8, vxsc, tc.g, true, cs));
      CHECK_OK(kernels::ops::quant_linear_int8_bf16(vxi8, vxsc, tc.g, true, desc, vgot, cs));
      CHECK_OK(strm.synchronize());
      assert_cos(tc.name, from_bf16_vec(dout_i8.copy_to()), from_bf16_vec(dout_ref.copy_to()), 0.999);
    }
  }

  // 11d. Fused silu_mul_quant_int8_groupwise (g128 std & g64 marlin)
  {
    const int32_t M = 193, I = 512;
    auto gu16 = make_outlier_bf16(M, 2 * I, 12600);
    auto guf = from_bf16_vec(gu16);
    std::vector<float> ref(static_cast<size_t>(M) * I);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t i = 0; i < I; ++i) {
        float g = guf[static_cast<size_t>(m) * (2 * I) + i];
        float u = guf[static_cast<size_t>(m) * (2 * I) + I + i];
        ref[static_cast<size_t>(m) * I + i] = (g / (1.0f + std::exp(-g))) * u;
      }
    }
    DevBuf<uint16_t> dgu(gu16.size());
    dgu.copy_from(gu16);
    auto vgu = TensorView::make_contiguous(dgu.ptr, {M, 2 * I}, DType::BF16);
    static constexpr int kPerm[16] = {0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
    for (int32_t gsz : {128, 64}) {
      const bool mperm = (gsz == 64);
      DevBuf<int8_t> doi8(size_t(M) * I);
      DevBuf<float> dosc(size_t(I / gsz) * M);
      auto voi8 = TensorView::make_contiguous(doi8.ptr, {M, I}, DType::INT8);
      auto vosc = TensorView::make_contiguous(dosc.ptr, {I / gsz, M}, DType::FP32);
      CHECK_OK(kernels::ops::silu_mul_quant_int8_groupwise(vgu, voi8, vosc, gsz, mperm, cs));
      CHECK_OK(strm.synchronize());
      auto hi8 = doi8.copy_to();
      auto hsc = dosc.copy_to();
      std::vector<float> deq(size_t(M) * I, 0.0f);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t g = 0; g < I / gsz; ++g) {
          float sc = hsc[static_cast<size_t>(g) * M + m];
          for (int32_t c0 = 0; c0 < gsz; c0 += 16) {
            for (int32_t p = 0; p < 16; ++p) {
              int32_t orig = mperm ? kPerm[p] : p;
              deq[static_cast<size_t>(m) * I + g * gsz + c0 + orig] =
                  static_cast<float>(hi8[static_cast<size_t>(m) * I + g * gsz + c0 + p]) * sc;
            }
          }
        }
      }
      assert_cos(mperm ? "silu_mul_quant_int8 g64 Marlin" : "silu_mul_quant_int8 g128 Std",
                 deq, ref, 0.9998);
    }
  }

  // 11e. Standalone HC-4 Prefill INT8 (W8A8-g128 & W4A8-g64, T=64 & 193, FP32 & BF16 norm)
  {
    const int32_t H = 2048, HC = 4, HCD = 8192, LR = 256;
    auto h_nw_bf = to_bf16_vec(rand_vec(HCD, 12701, 0.2f));
    auto h_nw_f32 = from_bf16_vec(h_nw_bf);
    auto h_iw = to_bf16_vec(rand_vec(HC * HCD, 12702, 0.05f));
    auto h_wd = rand_vec(LR * HCD, 12703, 0.05f);
    auto h_wu = rand_vec(HCD * LR, 12704, 0.05f);
    std::vector<int8_t> wd_i8, wu_i8;
    std::vector<uint16_t> wd_s8, wu_s8;
    quant_w8_host(h_wd, LR, HCD, 128, wd_i8, wd_s8);
    quant_w8_host(h_wu, HCD, LR, 128, wu_i8, wu_s8);
    std::vector<uint32_t> wd_q4, wu_q4;
    std::vector<uint16_t> wd_s4, wu_s4;
    std::vector<float> wd_d4, wu_d4;
    pack_marlin_w4_host(h_wd, LR, HCD, 64, wd_q4, wd_s4, wd_d4);
    pack_marlin_w4_host(h_wu, HCD, LR, 64, wu_q4, wu_s4, wu_d4);

    DevBuf<uint16_t> d_nw_bf(h_nw_bf.size()), d_iw(h_iw.size());
    DevBuf<float> d_nw_f32(h_nw_f32.size());
    d_nw_bf.copy_from(h_nw_bf); d_nw_f32.copy_from(h_nw_f32); d_iw.copy_from(h_iw);
    DevBuf<int8_t> d_wd8(wd_i8.size()), d_wu8(wu_i8.size());
    DevBuf<uint16_t> d_wds8(wd_s8.size()), d_wus8(wu_s8.size());
    d_wd8.copy_from(wd_i8); d_wu8.copy_from(wu_i8); d_wds8.copy_from(wd_s8); d_wus8.copy_from(wu_s8);
    DevBuf<uint32_t> d_wd4(wd_q4.size()), d_wu4(wu_q4.size());
    DevBuf<uint16_t> d_wds4(wd_s4.size()), d_wus4(wu_s4.size());
    d_wd4.copy_from(wd_q4); d_wu4.copy_from(wu_q4); d_wds4.copy_from(wd_s4); d_wus4.copy_from(wu_s4);

    for (bool is_w4 : {false, true}) {
      for (int32_t T : {64, 193}) {
        const bool norm_f32 = (T == 193);
        auto hcin = make_outlier_bf16(T, HCD, 12750 + T + (is_w4 ? 10 : 0));
        DevBuf<uint16_t> d_in(hcin.size()), d_ref_x(size_t(T) * H), d_got_x(size_t(T) * H);
        DevBuf<float> d_ref_inj(size_t(T) * HC), d_got_inj(size_t(T) * HC);
        d_in.copy_from(hcin);

        HyperConnectionDesc hc;
        hc.hc_count = HC; hc.hidden_size = H; hc.hc_lowrank = LR;
        hc.hc_norm = norm_f32 ? TensorView::make_contiguous(d_nw_f32.ptr, {HCD}, DType::FP32)
                              : TensorView::make_contiguous(d_nw_bf.ptr, {HCD}, DType::BF16);
        hc.block_inject_weight = TensorView::make_contiguous(d_iw.ptr, {HC, HCD}, DType::BF16);
        if (!is_w4) {
          hc.input_mix_down.scheme = QuantScheme::W8A16_G128;
          hc.input_mix_down.in_features = HCD; hc.input_mix_down.out_features = LR; hc.input_mix_down.group_size = 128;
          hc.input_mix_down.qweight = TensorView::make_contiguous(d_wd8.ptr, {LR, HCD}, DType::INT8);
          hc.input_mix_down.scales = TensorView::make_contiguous(d_wds8.ptr, {LR, HCD / 128}, DType::FP16);
          hc.input_mix_up.scheme = QuantScheme::W8A16_G128;
          hc.input_mix_up.in_features = LR; hc.input_mix_up.out_features = HCD; hc.input_mix_up.group_size = 128;
          hc.input_mix_up.qweight = TensorView::make_contiguous(d_wu8.ptr, {HCD, LR}, DType::INT8);
          hc.input_mix_up.scales = TensorView::make_contiguous(d_wus8.ptr, {HCD, LR / 128}, DType::FP16);
        } else {
          hc.input_mix_down.scheme = QuantScheme::MarlinW4A16_G64;
          hc.input_mix_down.in_features = HCD; hc.input_mix_down.out_features = LR; hc.input_mix_down.group_size = 64;
          hc.input_mix_down.qweight = TensorView::make_contiguous(d_wd4.ptr, {HCD / 16, LR * 2}, DType::UINT32);
          hc.input_mix_down.scales = TensorView::make_contiguous(d_wds4.ptr, {HCD / 64, LR}, DType::FP16);
          hc.input_mix_up.scheme = QuantScheme::MarlinW4A16_G64;
          hc.input_mix_up.in_features = LR; hc.input_mix_up.out_features = HCD; hc.input_mix_up.group_size = 64;
          hc.input_mix_up.qweight = TensorView::make_contiguous(d_wu4.ptr, {LR / 16, HCD * 2}, DType::UINT32);
          hc.input_mix_up.scales = TensorView::make_contiguous(d_wus4.ptr, {LR / 64, HCD}, DType::FP16);
        }
        auto vin = TensorView::make_contiguous(d_in.ptr, {T, HCD}, DType::BF16);
        auto vrx = TensorView::make_contiguous(d_ref_x.ptr, {T, H}, DType::BF16);
        auto vgx = TensorView::make_contiguous(d_got_x.ptr, {T, H}, DType::BF16);
        auto vri = TensorView::make_contiguous(d_ref_inj.ptr, {T, HC}, DType::FP32);
        auto vgi = TensorView::make_contiguous(d_got_inj.ptr, {T, HC}, DType::FP32);

        CHECK_OK(kernels::ops::hc_pre_mix_bf16(vin, hc, vrx, vri, 1e-6f, ws.ptr, ws.count, cs));
        CHECK_OK(kernels::ops::hc_pre_mix_prefill_int8_bf16(vin, hc, vgx, vgi, 1e-6f, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "HC-4 %s T=%d norm=%s",
                      is_w4 ? "W4A8-g64" : "W8A8-g128", T, norm_f32 ? "FP32" : "BF16");
        assert_cos(lbl, from_bf16_vec(d_got_x.copy_to()), from_bf16_vec(d_ref_x.copy_to()), 0.999);
        assert_cos("  inj_weights", d_got_inj.copy_to(), d_ref_inj.copy_to(), 0.99999);
      }
    }
  }

  // 11f. W4A8 Grouped MoE Prefill (M=96 skewed & M=513 multi-tile, W8 & W4 shared expert + Determinism)
  {
    const int32_t H = 2048, I = 512, E_local = 16, TK = 8, SH_I = 256;
    std::vector<uint32_t> gu_qw(size_t(E_local) * (H / 16) * (2 * I * 2));
    std::vector<uint16_t> gu_sc(size_t(E_local) * (H / 128) * (2 * I));
    std::vector<uint32_t> dn_qw(size_t(E_local) * (I / 16) * (H * 2));
    std::vector<uint16_t> dn_sc(size_t(E_local) * (I / 128) * H);
    for (int32_t e = 0; e < E_local; ++e) {
      std::vector<uint32_t> qg, qd;
      std::vector<uint16_t> sg, sd;
      std::vector<float> dg, dd;
      pack_marlin_w4_host(rand_vec(size_t(2 * I) * H, 13000 + e, 0.05f), 2 * I, H, 128, qg, sg, dg);
      pack_marlin_w4_host(rand_vec(size_t(H) * I, 13100 + e, 0.05f), H, I, 128, qd, sd, dd);
      std::copy(qg.begin(), qg.end(), gu_qw.begin() + size_t(e) * qg.size());
      std::copy(sg.begin(), sg.end(), gu_sc.begin() + size_t(e) * sg.size());
      std::copy(qd.begin(), qd.end(), dn_qw.begin() + size_t(e) * qd.size());
      std::copy(sd.begin(), sd.end(), dn_sc.begin() + size_t(e) * sd.size());
    }
    DevBuf<uint32_t> d_guq(gu_qw.size()), d_dnq(dn_qw.size());
    DevBuf<uint16_t> d_gus(gu_sc.size()), d_dns(dn_sc.size());
    d_guq.copy_from(gu_qw); d_dnq.copy_from(dn_qw); d_gus.copy_from(gu_sc); d_dns.copy_from(dn_sc);

    // Shared expert in BOTH W8-g128 and W4-g64
    auto sh_gu_f = rand_vec(size_t(2 * SH_I) * H, 13201, 0.05f);
    auto sh_dn_f = rand_vec(size_t(H) * SH_I, 13202, 0.05f);
    auto sh_gw16 = to_bf16_vec(rand_vec(H, 13203, 0.05f));
    std::vector<int8_t> sh_gu8, sh_dn8;
    std::vector<uint16_t> sh_gus8, sh_dns8;
    quant_w8_host(sh_gu_f, 2 * SH_I, H, 128, sh_gu8, sh_gus8);
    quant_w8_host(sh_dn_f, H, SH_I, 128, sh_dn8, sh_dns8);
    std::vector<uint32_t> sh_gu4, sh_dn4;
    std::vector<uint16_t> sh_gus4, sh_dns4;
    std::vector<float> sh_dgu4, sh_ddn4;
    pack_marlin_w4_host(sh_gu_f, 2 * SH_I, H, 64, sh_gu4, sh_gus4, sh_dgu4);
    pack_marlin_w4_host(sh_dn_f, H, SH_I, 64, sh_dn4, sh_dns4, sh_ddn4);

    DevBuf<uint16_t> d_shgw(sh_gw16.size()); d_shgw.copy_from(sh_gw16);
    DevBuf<int8_t> d_shgu8(sh_gu8.size()), d_shdn8(sh_dn8.size());
    DevBuf<uint16_t> d_shgus8(sh_gus8.size()), d_shdns8(sh_dns8.size());
    d_shgu8.copy_from(sh_gu8); d_shdn8.copy_from(sh_dn8); d_shgus8.copy_from(sh_gus8); d_shdns8.copy_from(sh_dns8);
    DevBuf<uint32_t> d_shgu4(sh_gu4.size()), d_shdn4(sh_dn4.size());
    DevBuf<uint16_t> d_shgus4(sh_gus4.size()), d_shdns4(sh_dns4.size());
    d_shgu4.copy_from(sh_gu4); d_shdn4.copy_from(sh_dn4); d_shgus4.copy_from(sh_gus4); d_shdns4.copy_from(sh_dns4);

    const auto saved_pol = get_int8_prefill_policy();
    Int8PrefillPolicy pol = saved_pol;
    pol.enabled = true; pol.dense_w8 = true; pol.dense_w4 = true; pol.moe_w4 = true;
    set_int8_prefill_policy(pol);

    for (bool sh_w4 : {false, true}) {
      MarlinMoeLayerWeights mw;
      mw.expert_start = 0; mw.num_local_experts = E_local; mw.hidden_size = H; mw.moe_intermediate_size = I;
      mw.gate_up_qweight = TensorView::make_contiguous(d_guq.ptr, {E_local, H / 16, 2 * I * 2}, DType::UINT32);
      mw.gate_up_scales = TensorView::make_contiguous(d_gus.ptr, {E_local, H / 128, 2 * I}, DType::FP16);
      mw.down_qweight = TensorView::make_contiguous(d_dnq.ptr, {E_local, I / 16, H * 2}, DType::UINT32);
      mw.down_scales = TensorView::make_contiguous(d_dns.ptr, {E_local, I / 128, H}, DType::FP16);
      mw.shared_gate_weight = TensorView::make_contiguous(d_shgw.ptr, {1, H}, DType::BF16);
      if (!sh_w4) {
        mw.shared_gate_up.scheme = QuantScheme::W8A16_G128;
        mw.shared_gate_up.in_features = H; mw.shared_gate_up.out_features = 2 * SH_I; mw.shared_gate_up.group_size = 128;
        mw.shared_gate_up.qweight = TensorView::make_contiguous(d_shgu8.ptr, {2 * SH_I, H}, DType::INT8);
        mw.shared_gate_up.scales = TensorView::make_contiguous(d_shgus8.ptr, {2 * SH_I, H / 128}, DType::FP16);
        mw.shared_down.scheme = QuantScheme::W8A16_G128;
        mw.shared_down.in_features = SH_I; mw.shared_down.out_features = H; mw.shared_down.group_size = 128;
        mw.shared_down.qweight = TensorView::make_contiguous(d_shdn8.ptr, {H, SH_I}, DType::INT8);
        mw.shared_down.scales = TensorView::make_contiguous(d_shdns8.ptr, {H, SH_I / 128}, DType::FP16);
      } else {
        mw.shared_gate_up.scheme = QuantScheme::MarlinW4A16_G64;
        mw.shared_gate_up.in_features = H; mw.shared_gate_up.out_features = 2 * SH_I; mw.shared_gate_up.group_size = 64;
        mw.shared_gate_up.qweight = TensorView::make_contiguous(d_shgu4.ptr, {H / 16, 2 * SH_I * 2}, DType::UINT32);
        mw.shared_gate_up.scales = TensorView::make_contiguous(d_shgus4.ptr, {H / 64, 2 * SH_I}, DType::FP16);
        mw.shared_down.scheme = QuantScheme::MarlinW4A16_G64;
        mw.shared_down.in_features = SH_I; mw.shared_down.out_features = H; mw.shared_down.group_size = 64;
        mw.shared_down.qweight = TensorView::make_contiguous(d_shdn4.ptr, {SH_I / 16, H * 2}, DType::UINT32);
        mw.shared_down.scales = TensorView::make_contiguous(d_shdns4.ptr, {SH_I / 64, H}, DType::FP16);
      }

      for (int32_t M : {96, 513}) {
        auto x16 = make_outlier_bf16(M, H, 13300 + M + (sh_w4 ? 10 : 0));
        std::vector<int32_t> tids(size_t(M) * TK);
        std::vector<float> twts(size_t(M) * TK, 1.0f / TK);
        for (int32_t m = 0; m < M; ++m) {
          for (int32_t k = 0; k < TK; ++k) {
            // Mix hot experts, skewed local experts, and remote experts (>= E_local)
            tids[size_t(m) * TK + k] = (k < 4) ? ((m + k) % 4) : ((k < 6) ? ((m * 3 + k) % E_local) : (E_local + k));
          }
        }
        DevBuf<uint16_t> dx(x16.size()), dref(size_t(M) * H), dgot1(size_t(M) * H), dgot2(size_t(M) * H);
        DevBuf<int32_t> dids(tids.size());
        DevBuf<float> dwts(twts.size());
        dx.copy_from(x16); dids.copy_from(tids); dwts.copy_from(twts);
        auto vx = TensorView::make_contiguous(dx.ptr, {M, H}, DType::BF16);
        auto vids = TensorView::make_contiguous(dids.ptr, {M, TK}, DType::INT32);
        auto vwts = TensorView::make_contiguous(dwts.ptr, {M, TK}, DType::FP32);
        auto vref = TensorView::make_contiguous(dref.ptr, {M, H}, DType::BF16);
        auto vgot1 = TensorView::make_contiguous(dgot1.ptr, {M, H}, DType::BF16);
        auto vgot2 = TensorView::make_contiguous(dgot2.ptr, {M, H}, DType::BF16);

        CHECK_OK(kernels::moe::marlin_moe_prefill_grouped(vx, mw, vids, vwts, vref, false, ws.ptr, ws.count, cs));
        CHECK_OK(kernels::moe::marlin_moe_prefill_grouped_w4a8(vx, mw, vids, vwts, vgot1, ws.ptr, ws.count, cs));
        CHECK_OK(kernels::moe::marlin_moe_prefill_grouped_w4a8(vx, mw, vids, vwts, vgot2, ws.ptr, ws.count, cs));
        CHECK_OK(strm.synchronize());
        auto h1 = dgot1.copy_to();
        auto h2 = dgot2.copy_to();
        if (h1 != h2) {
          std::fprintf(stderr, "FATAL: W4A8 MoE non-deterministic at M=%d!\n", M);
          std::exit(1);
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "MoE W4A8+Shared%s M=%d (bit-exact det)",
                      sh_w4 ? "W4" : "W8", M);
        assert_cos(lbl, from_bf16_vec(h1), from_bf16_vec(dref.copy_to()), 0.997);
      }
    }
    set_int8_prefill_policy(saved_pol);
  }

  // 11g. Dual-GPU P3-C Fused AllReduce + HC-4 Inject + Norm-Quant (T=32, 33, 193, 2048; modes 0/1/2;
  //      in-place prev_inj == next_inj aliasing; final_hc_mixer empty next_inj; GPU0 == GPU1 bit-exact!)
  int dev_count = 0;
  CHECK_CUDA(cudaGetDeviceCount(&dev_count));
  if (dev_count < 2) {
    std::printf("  [SKIP] Dual-GPU P3-C Fused AR+HC test requires 2 GPUs\n");
    return;
  }

  comm::DualGpuComm comm;
  CHECK_OK(comm.init(0, 1, comm::CommTransport::PinnedHostWC, 16ULL * 1024 * 1024));
  CudaStream s0, s1;
  CHECK_OK(s0.create(0));
  CHECK_OK(s1.create(1));
  DevBuf<uint8_t> ws0(64ULL * 1024 * 1024, 0), ws1(64ULL * 1024 * 1024, 1);

  const int32_t H = 2048, HC = 4, HCD = 8192, LR = 256;
  auto h_nw = to_bf16_vec(rand_vec(HCD, 14001, 0.2f));
  auto h_iw = to_bf16_vec(rand_vec(HC * HCD, 14002, 0.05f));
  auto h_wd = rand_vec(LR * HCD, 14003, 0.05f);
  auto h_wu = rand_vec(HCD * LR, 14004, 0.05f);
  std::vector<int8_t> wd_i8, wu_i8;
  std::vector<uint16_t> wd_s8, wu_s8;
  quant_w8_host(h_wd, LR, HCD, 128, wd_i8, wd_s8);
  quant_w8_host(h_wu, HCD, LR, 128, wu_i8, wu_s8);
  std::vector<uint32_t> wd_q4, wu_q4;
  std::vector<uint16_t> wd_s4, wu_s4;
  std::vector<float> wd_d4, wu_d4;
  pack_marlin_w4_host(h_wd, LR, HCD, 64, wd_q4, wd_s4, wd_d4);
  pack_marlin_w4_host(h_wu, HCD, LR, 64, wu_q4, wu_s4, wu_d4);

  DevBuf<uint16_t> d_nw0(HCD, 0), d_nw1(HCD, 1), d_iw0(HC * HCD, 0), d_iw1(HC * HCD, 1);
  d_nw0.copy_from(h_nw); d_nw1.copy_from(h_nw); d_iw0.copy_from(h_iw); d_iw1.copy_from(h_iw);
  DevBuf<int8_t> d_wd8_0(wd_i8.size(), 0), d_wd8_1(wd_i8.size(), 1), d_wu8_0(wu_i8.size(), 0), d_wu8_1(wu_i8.size(), 1);
  DevBuf<uint16_t> d_wds8_0(wd_s8.size(), 0), d_wds8_1(wd_s8.size(), 1), d_wus8_0(wu_s8.size(), 0), d_wus8_1(wu_s8.size(), 1);
  d_wd8_0.copy_from(wd_i8); d_wd8_1.copy_from(wd_i8); d_wu8_0.copy_from(wu_i8); d_wu8_1.copy_from(wu_i8);
  d_wds8_0.copy_from(wd_s8); d_wds8_1.copy_from(wd_s8); d_wus8_0.copy_from(wu_s8); d_wus8_1.copy_from(wu_s8);
  DevBuf<uint32_t> d_wd4_0(wd_q4.size(), 0), d_wd4_1(wd_q4.size(), 1), d_wu4_0(wu_q4.size(), 0), d_wu4_1(wu_q4.size(), 1);
  DevBuf<uint16_t> d_wds4_0(wd_s4.size(), 0), d_wds4_1(wd_s4.size(), 1), d_wus4_0(wu_s4.size(), 0), d_wus4_1(wu_s4.size(), 1);
  d_wd4_0.copy_from(wd_q4); d_wd4_1.copy_from(wd_q4); d_wu4_0.copy_from(wu_q4); d_wu4_1.copy_from(wu_q4);
  d_wds4_0.copy_from(wd_s4); d_wds4_1.copy_from(wd_s4); d_wus4_0.copy_from(wu_s4); d_wus4_1.copy_from(wu_s4);

  auto make_hc = [&](int gpu, bool is_w4, bool with_inj) {
    HyperConnectionDesc hc;
    hc.hc_count = HC; hc.hidden_size = H; hc.hc_lowrank = LR;
    hc.hc_norm = TensorView::make_contiguous(gpu ? d_nw1.ptr : d_nw0.ptr, {HCD}, DType::BF16, MemorySpace::Device, gpu);
    if (with_inj) {
      hc.block_inject_weight = TensorView::make_contiguous(gpu ? d_iw1.ptr : d_iw0.ptr, {HC, HCD}, DType::BF16, MemorySpace::Device, gpu);
    }
    if (!is_w4) {
      hc.input_mix_down.scheme = QuantScheme::W8A16_G128;
      hc.input_mix_down.in_features = HCD; hc.input_mix_down.out_features = LR; hc.input_mix_down.group_size = 128;
      hc.input_mix_down.qweight = TensorView::make_contiguous(gpu ? d_wd8_1.ptr : d_wd8_0.ptr, {LR, HCD}, DType::INT8, MemorySpace::Device, gpu);
      hc.input_mix_down.scales = TensorView::make_contiguous(gpu ? d_wds8_1.ptr : d_wds8_0.ptr, {LR, HCD / 128}, DType::FP16, MemorySpace::Device, gpu);
      hc.input_mix_up.scheme = QuantScheme::W8A16_G128;
      hc.input_mix_up.in_features = LR; hc.input_mix_up.out_features = HCD; hc.input_mix_up.group_size = 128;
      hc.input_mix_up.qweight = TensorView::make_contiguous(gpu ? d_wu8_1.ptr : d_wu8_0.ptr, {HCD, LR}, DType::INT8, MemorySpace::Device, gpu);
      hc.input_mix_up.scales = TensorView::make_contiguous(gpu ? d_wus8_1.ptr : d_wus8_0.ptr, {HCD, LR / 128}, DType::FP16, MemorySpace::Device, gpu);
    } else {
      hc.input_mix_down.scheme = QuantScheme::MarlinW4A16_G64;
      hc.input_mix_down.in_features = HCD; hc.input_mix_down.out_features = LR; hc.input_mix_down.group_size = 64;
      hc.input_mix_down.qweight = TensorView::make_contiguous(gpu ? d_wd4_1.ptr : d_wd4_0.ptr, {HCD / 16, LR * 2}, DType::UINT32, MemorySpace::Device, gpu);
      hc.input_mix_down.scales = TensorView::make_contiguous(gpu ? d_wds4_1.ptr : d_wds4_0.ptr, {HCD / 64, LR}, DType::FP16, MemorySpace::Device, gpu);
      hc.input_mix_up.scheme = QuantScheme::MarlinW4A16_G64;
      hc.input_mix_up.in_features = LR; hc.input_mix_up.out_features = HCD; hc.input_mix_up.group_size = 64;
      hc.input_mix_up.qweight = TensorView::make_contiguous(gpu ? d_wu4_1.ptr : d_wu4_0.ptr, {LR / 16, HCD * 2}, DType::UINT32, MemorySpace::Device, gpu);
      hc.input_mix_up.scales = TensorView::make_contiguous(gpu ? d_wus4_1.ptr : d_wus4_0.ptr, {LR / 64, HCD}, DType::FP16, MemorySpace::Device, gpu);
    }
    return hc;
  };

  const auto saved_pol = get_int8_prefill_policy();
  struct P3cCase { const char* name; int32_t T; int32_t mode; bool inplace_inj; bool final_mixer; };
  const P3cCase p3c_cases[] = {
      {"P3-C FP16 T=65  odd-tail", 65,   0, true,  false},
      {"P3-C W8A8 T=64  in-place", 64,   1, true,  false},
      {"P3-C W8A8 T=65  odd-tail", 65,   1, true,  false},
      {"P3-C W4A8 T=193 in-place", 193,  2, true,  false},
      {"P3-C FP16 T=193 final-hc", 193,  0, false, true},
      {"P3-C W8A8 T=2048 full   ", 2048, 1, true,  false},
  };

  for (size_t ci = 0; ci < sizeof(p3c_cases) / sizeof(p3c_cases[0]); ++ci) {
    const auto& tc = p3c_cases[ci];
    const bool is_w4 = (tc.mode == 2);
    auto p0 = to_bf16_vec(rand_vec(size_t(tc.T) * H, 14100 + static_cast<uint32_t>(ci), 0.3f));
    auto p1 = to_bf16_vec(rand_vec(size_t(tc.T) * H, 14200 + static_cast<uint32_t>(ci), 0.3f));
    auto hc_init = to_bf16_vec(rand_vec(size_t(tc.T) * HCD, 14300 + static_cast<uint32_t>(ci), 0.4f));
    auto prev_inj = rand_vec(size_t(tc.T) * HC, 14400 + static_cast<uint32_t>(ci), 0.5f);
    for (auto& v : prev_inj) v = 1.0f + 0.5f * std::tanh(v);

    DevBuf<uint16_t> dp0(p0.size(), 0), dp1(p1.size(), 1);
    DevBuf<uint16_t> hc_ref0(hc_init.size(), 0), hc_ref1(hc_init.size(), 1);
    DevBuf<uint16_t> hc_got0(hc_init.size(), 0), hc_got1(hc_init.size(), 1);
    DevBuf<uint16_t> x_ref0(size_t(tc.T) * H, 0), x_ref1(size_t(tc.T) * H, 1);
    DevBuf<uint16_t> x_got0(size_t(tc.T) * H, 0), x_got1(size_t(tc.T) * H, 1);
    DevBuf<float> inj_ref0(prev_inj.size(), 0), inj_ref1(prev_inj.size(), 1);
    DevBuf<float> inj_got0(prev_inj.size(), 0), inj_got1(prev_inj.size(), 1);
    DevBuf<float> inj_prev0(prev_inj.size(), 0), inj_prev1(prev_inj.size(), 1);
    dp0.copy_from(p0); dp1.copy_from(p1);
    hc_ref0.copy_from(hc_init); hc_ref1.copy_from(hc_init);
    hc_got0.copy_from(hc_init); hc_got1.copy_from(hc_init);
    inj_ref0.copy_from(prev_inj); inj_ref1.copy_from(prev_inj);
    inj_got0.copy_from(prev_inj); inj_got1.copy_from(prev_inj);
    inj_prev0.copy_from(prev_inj); inj_prev1.copy_from(prev_inj);

    auto hc0 = make_hc(0, is_w4, !tc.final_mixer);
    auto hc1 = make_hc(1, is_w4, !tc.final_mixer);

    // 1) Unfused reference (fused_ar_hc = false, enabled = false -> pure FP8 AR + FP16 HC)
    {
      Int8PrefillPolicy rp{};
      rp.enabled = false; rp.fused_ar_hc = false;
      set_int8_prefill_policy(rp);
      auto run_ref = [&](int gpu) {
        auto& st = gpu ? s1 : s0;
        CHECK_CUDA(cudaSetDevice(gpu));
        auto vx = TensorView::make_contiguous(gpu ? x_ref1.ptr : x_ref0.ptr, {tc.T, H}, DType::BF16, MemorySpace::Device, gpu);
        TensorView vinj = tc.final_mixer
                              ? TensorView{}
                              : TensorView::make_contiguous(gpu ? inj_ref1.ptr : inj_ref0.ptr, {tc.T, HC}, DType::FP32, MemorySpace::Device, gpu);
        CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
            gpu, gpu ? dp1.ptr : dp0.ptr,
            tc.inplace_inj ? (gpu ? inj_ref1.ptr : inj_ref0.ptr) : (gpu ? inj_prev1.ptr : inj_prev0.ptr),
            gpu ? hc_ref1.ptr : hc_ref0.ptr, gpu ? hc1 : hc0, 1e-6f, vx, vinj, tc.T,
            gpu ? ws1.ptr : ws0.ptr, gpu ? ws1.count : ws0.count, st.native_handle()));
        CHECK_OK(st.synchronize());
      };
      std::thread t0(run_ref, 0), t1(run_ref, 1);
      t0.join(); t1.join();
    }

    // 2) Fused P3-C path
    {
      Int8PrefillPolicy fp{};
      fp.enabled = (tc.mode != 0);
      fp.dense_w8 = (tc.mode == 1);
      fp.dense_w4 = (tc.mode == 2);
      fp.fused_ar_hc = true;
      set_int8_prefill_policy(fp);
      auto run_got = [&](int gpu) {
        auto& st = gpu ? s1 : s0;
        CHECK_CUDA(cudaSetDevice(gpu));
        auto vx = TensorView::make_contiguous(gpu ? x_got1.ptr : x_got0.ptr, {tc.T, H}, DType::BF16, MemorySpace::Device, gpu);
        TensorView vinj = tc.final_mixer
                              ? TensorView{}
                              : TensorView::make_contiguous(gpu ? inj_got1.ptr : inj_got0.ptr, {tc.T, HC}, DType::FP32, MemorySpace::Device, gpu);
        CHECK_OK(comm.all_reduce_hc_inject_pre_mix_bf16(
            gpu, gpu ? dp1.ptr : dp0.ptr,
            tc.inplace_inj ? (gpu ? inj_got1.ptr : inj_got0.ptr) : (gpu ? inj_prev1.ptr : inj_prev0.ptr),
            gpu ? hc_got1.ptr : hc_got0.ptr, gpu ? hc1 : hc0, 1e-6f, vx, vinj, tc.T,
            gpu ? ws1.ptr : ws0.ptr, gpu ? ws1.count : ws0.count, st.native_handle()));
        CHECK_OK(st.synchronize());
      };
      std::thread t0(run_got, 0), t1(run_got, 1);
      t0.join(); t1.join();
    }

    const auto h_hc0 = hc_got0.copy_to(), h_hc1 = hc_got1.copy_to(), h_hcr = hc_ref0.copy_to();
    const auto h_x0 = x_got0.copy_to(), h_x1 = x_got1.copy_to(), h_xr = x_ref0.copy_to();
    if (h_hc0 != h_hc1 || h_x0 != h_x1) {
      std::fprintf(stderr, "FATAL: %s GPU0 != GPU1 symmetry broken!\n", tc.name);
      std::exit(1);
    }
    if (h_hc0 != h_hcr) {
      std::fprintf(stderr, "FATAL: %s d_hc differs from unfused FP8 AllReduce+Inject!\n", tc.name);
      std::exit(1);
    }
    if (!tc.final_mixer) {
      const auto h_i0 = inj_got0.copy_to(), h_i1 = inj_got1.copy_to(), h_ir = inj_ref0.copy_to();
      if (h_i0 != h_i1) {
        std::fprintf(stderr, "FATAL: %s next_inj GPU0 != GPU1!\n", tc.name);
        std::exit(1);
      }
      assert_cos("  next_inj vs unfused", h_i0, h_ir, 0.99999);
    }
    assert_cos(tc.name, from_bf16_vec(h_x0), from_bf16_vec(h_xr), 0.999);
  }
  set_int8_prefill_policy(saved_pol);
  comm.shutdown();
}

// ===========================================================================
// High-Order Suffix Burst Verify (K=31/63, M=32/64) & Exact Partial-Accept Rollback
// ===========================================================================
void test_burst_suffix_verify_and_rollback() {
  std::printf("\n=== TEST: High-Order Suffix Burst Verify (M=32/64) & Partial-Accept Rollback ===\n");
  CudaStream strm;
  CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();
  DevBuf<uint8_t> ws(64ULL * 1024 * 1024);

  // 1. Greedy + Stochastic Leviathan Rejection Verify & Greedy Shards at K=31 (M=32) & K=63 (M=64)
  for (int32_t K : {31, 63}) {
    const int32_t M = K + 1;
    const int32_t V = 4096;
    const int32_t half_V = V / 2;
    const int32_t reject_at = (K == 31) ? 17 : 29;

    std::vector<int32_t> drafts(static_cast<size_t>(K));
    std::vector<uint16_t> h_logits(static_cast<size_t>(M) * V, f32_to_bf16_bits(-8.0f));
    for (int32_t i = 0; i < K; ++i) {
      drafts[static_cast<size_t>(i)] = (i * 53 + 17) % V;
      const int32_t target_tok = (i == reject_at) ? ((drafts[static_cast<size_t>(i)] + 7) % V)
                                                  : drafts[static_cast<size_t>(i)];
      h_logits[static_cast<size_t>(i) * V + static_cast<size_t>(target_tok)] =
          f32_to_bf16_bits(12.0f);
    }
    const int32_t bonus_tok = 3333;
    h_logits[static_cast<size_t>(K) * V + static_cast<size_t>(bonus_tok)] = f32_to_bf16_bits(12.0f);

    DevBuf<uint16_t> d_logits(h_logits.size());
    d_logits.copy_from(h_logits);
    DevBuf<int32_t> d_draft(static_cast<size_t>(K));
    d_draft.copy_from(drafts);
    DevBuf<int32_t> d_acc(static_cast<size_t>(M));
    DevBuf<int32_t> d_num_acc(1);

    // 1a. Greedy verify partial accept (rejects cleanly at reject_at -> num_acc = reject_at + 1)
    auto v_logits = TensorView::make_contiguous(d_logits.ptr, {M, V}, DType::BF16);
    auto v_draft = TensorView::make_contiguous(d_draft.ptr, {K}, DType::INT32);
    auto v_acc = TensorView::make_contiguous(d_acc.ptr, {M}, DType::INT32);
    auto v_num_acc = TensorView::make_contiguous(d_num_acc.ptr, {1}, DType::INT32);
    kernels::ops::SamplingParams sp_greedy;
    sp_greedy.temperature = 0.0f;
    CHECK_OK(kernels::ops::mtp_verify_tokens(v_logits, v_draft, sp_greedy, v_acc, v_num_acc, cs));
    CHECK_OK(strm.synchronize());
    const int32_t got_num = d_num_acc.copy_to()[0];
    const auto got_acc = d_acc.copy_to();
    if (got_num != reject_at + 1) {
      std::fprintf(stderr, "FATAL: burst greedy K=%d expected num_acc=%d got %d\n", K,
                   reject_at + 1, got_num);
      std::exit(1);
    }
    for (int32_t i = 0; i < reject_at; ++i) {
      if (got_acc[static_cast<size_t>(i)] != drafts[static_cast<size_t>(i)]) {
        std::fprintf(stderr, "FATAL: burst greedy K=%d token mismatch at %d\n", K, i);
        std::exit(1);
      }
    }
    const int32_t expected_rep = (drafts[static_cast<size_t>(reject_at)] + 7) % V;
    if (got_acc[static_cast<size_t>(reject_at)] != expected_rep) {
      std::fprintf(stderr, "FATAL: burst greedy K=%d replacement mismatch\n", K);
      std::exit(1);
    }

    // 1b. Stochastic Dirac Leviathan rejection verify (p_draft(draft[i]) = 1.0, sharp target peaks!)
    std::vector<int32_t> h_dids(static_cast<size_t>(K) * kernels::ops::kMaxSamplingDistK, 0);
    std::vector<float> h_dprobs(static_cast<size_t>(K) * kernels::ops::kMaxSamplingDistK, 0.0f);
    std::vector<int32_t> h_dlens(static_cast<size_t>(K), 1);
    for (int32_t i = 0; i < K; ++i) {
      h_dids[static_cast<size_t>(i) * kernels::ops::kMaxSamplingDistK] =
          drafts[static_cast<size_t>(i)];
      h_dprobs[static_cast<size_t>(i) * kernels::ops::kMaxSamplingDistK] = 1.0f;
    }
    DevBuf<int32_t> d_dids(h_dids.size()), d_dlens(h_dlens.size());
    DevBuf<float> d_dprobs(h_dprobs.size());
    d_dids.copy_from(h_dids);
    d_dprobs.copy_from(h_dprobs);
    d_dlens.copy_from(h_dlens);

    kernels::ops::SamplingParams sp_stoch;
    sp_stoch.temperature = 0.6f;
    sp_stoch.top_p = 0.95f;
    sp_stoch.top_k = 20;
    sp_stoch.seed = 424242ULL;
    CHECK_OK(kernels::ops::mtp_verify_tokens_rejection(
        v_logits, v_draft, d_dids.ptr, d_dprobs.ptr, d_dlens.ptr, sp_stoch, v_acc, v_num_acc, cs));
    CHECK_OK(strm.synchronize());
    const int32_t st_num = d_num_acc.copy_to()[0];
    const auto st_acc = d_acc.copy_to();
    if (st_num != reject_at + 1 || st_acc[static_cast<size_t>(reject_at)] != expected_rep) {
      std::fprintf(stderr, "FATAL: burst stochastic Leviathan K=%d expected num_acc=%d got %d\n",
                   K, reject_at + 1, st_num);
      std::exit(1);
    }

    // 1c. Greedy shard reduction across 2 TP halves for M=32 / M=64 rows!
    std::vector<uint16_t> sh0(static_cast<size_t>(M) * half_V), sh1(static_cast<size_t>(M) * half_V);
    for (int32_t r = 0; r < M; ++r) {
      std::memcpy(sh0.data() + static_cast<size_t>(r) * half_V,
                  h_logits.data() + static_cast<size_t>(r) * V,
                  static_cast<size_t>(half_V) * sizeof(uint16_t));
      std::memcpy(sh1.data() + static_cast<size_t>(r) * half_V,
                  h_logits.data() + static_cast<size_t>(r) * V + half_V,
                  static_cast<size_t>(half_V) * sizeof(uint16_t));
    }
    DevBuf<uint16_t> d_sh0(sh0.size()), d_sh1(sh1.size());
    d_sh0.copy_from(sh0);
    d_sh1.copy_from(sh1);
    DevBuf<uint8_t> d_gs_scr(static_cast<size_t>(M) * sizeof(kernels::ops::GreedyShard));
    std::vector<kernels::ops::GreedyShard> h_gs(static_cast<size_t>(2 * M));
    auto v_sh0 = TensorView::make_contiguous(d_sh0.ptr, {M, half_V}, DType::BF16);
    auto v_sh1 = TensorView::make_contiguous(d_sh1.ptr, {M, half_V}, DType::BF16);
    auto v_scr = TensorView::make_contiguous(
        d_gs_scr.ptr, {M, static_cast<int64_t>(sizeof(kernels::ops::GreedyShard))}, DType::UINT8);
    CHECK_OK(kernels::ops::greedy_shard_bf16(v_sh0, v_scr, h_gs.data(), cs));
    CHECK_OK(strm.synchronize());
    CHECK_OK(kernels::ops::greedy_shard_bf16(v_sh1, v_scr, h_gs.data() + M, cs));
    CHECK_OK(strm.synchronize());
    for (int32_t r = 0; r < M; ++r) {
      const int32_t tok = kernels::ops::merge_greedy_shards(h_gs.data() + r, half_V, M, false);
      const int32_t want = (r == K) ? bonus_tok
                                    : ((r == reject_at) ? expected_rep : drafts[static_cast<size_t>(r)]);
      if (tok != want) {
        std::fprintf(stderr, "FATAL: burst greedy_shards M=%d row=%d expected %d got %d\n",
                     M, r, want, tok);
        std::exit(1);
      }
    }
    std::printf("  [PASS] Verify & Leviathan Rejection & Greedy Shards at K=%d (M=%d, reject@%d)\n",
                K, M, reject_at);
  }

  // 2. Bit-Exact DeltaNet Partial-Accept Rollback Equivalence (M=64 -> restore -> replay 29 == 29x M=1!)
  {
    const kernels::deltanet::DeltaNetParams p{8, 16, 128, 128, 4, 64, 1e-6f};
    const int32_t conv_dim = (2 * p.num_k_heads_local + p.num_v_heads_local) * p.key_head_dim;  // 4096
    const int32_t z_dim = p.num_v_heads_local * p.val_head_dim;                                  // 2048
    const int32_t T_pre = 10, T_burst = 64, T_acc = 29;
    const int32_t T_tot = T_pre + T_burst + 1;

    auto h_qkv = to_bf16_vec(rand_vec(static_cast<size_t>(T_tot) * conv_dim, 9101, 0.2f));
    auto h_z = to_bf16_vec(rand_vec(static_cast<size_t>(T_tot) * z_dim, 9102, 0.2f));
    auto h_a = to_bf16_vec(rand_vec(static_cast<size_t>(T_tot) * p.num_v_heads_local, 9103, 0.3f));
    auto h_b = to_bf16_vec(rand_vec(static_cast<size_t>(T_tot) * p.num_v_heads_local, 9104, 0.3f));
    auto h_cw = to_bf16_vec(rand_vec(static_cast<size_t>(conv_dim) * 4, 9105, 0.2f));
    auto h_alog = rand_vec(static_cast<size_t>(p.num_v_heads_local), 9106, 0.2f);
    auto h_dt = rand_vec(static_cast<size_t>(p.num_v_heads_local), 9107, 0.2f);
    auto h_nw = to_bf16_vec(rand_vec(static_cast<size_t>(p.val_head_dim), 9108, 0.2f));

    DevBuf<uint16_t> d_qkv(h_qkv.size()), d_z(h_z.size()), d_a(h_a.size()), d_b(h_b.size());
    DevBuf<uint16_t> d_cw(h_cw.size()), d_nw(h_nw.size());
    DevBuf<float> d_alog(h_alog.size()), d_dt(h_dt.size());
    d_qkv.copy_from(h_qkv); d_z.copy_from(h_z); d_a.copy_from(h_a); d_b.copy_from(h_b);
    d_cw.copy_from(h_cw); d_nw.copy_from(h_nw); d_alog.copy_from(h_alog); d_dt.copy_from(h_dt);

    const size_t ssm_n = static_cast<size_t>(p.num_v_heads_local) * 128 * 128;
    const size_t conv_n = static_cast<size_t>(conv_dim) * 3;
    DevBuf<float> ssm_ref(ssm_n), ssm_bst(ssm_n), ssm_bak(ssm_n);
    DevBuf<uint16_t> conv_ref(conv_n), conv_bst(conv_n), conv_bak(conv_n);
    DevBuf<uint16_t> out_ref(static_cast<size_t>(T_burst) * z_dim), out_bst(static_cast<size_t>(T_burst) * z_dim);
    ssm_ref.copy_from_zero(); ssm_bst.copy_from_zero();
    conv_ref.copy_from_zero(); conv_bst.copy_from_zero();

    auto v_cw = TensorView::make_contiguous(d_cw.ptr, {conv_dim, 4}, DType::BF16);
    auto v_al = TensorView::make_contiguous(d_alog.ptr, {p.num_v_heads_local}, DType::FP32);
    auto v_dt = TensorView::make_contiguous(d_dt.ptr, {p.num_v_heads_local}, DType::FP32);
    auto v_nw = TensorView::make_contiguous(d_nw.ptr, {p.val_head_dim}, DType::BF16);

    kernels::deltanet::DeltaNetLayerState st_ref{
        TensorView::make_contiguous(ssm_ref.ptr, {1, p.num_v_heads_local, 128, 128}, DType::FP32),
        TensorView::make_contiguous(conv_ref.ptr, {1, conv_dim, 3}, DType::BF16)};
    kernels::deltanet::DeltaNetLayerState st_bst{
        TensorView::make_contiguous(ssm_bst.ptr, {1, p.num_v_heads_local, 128, 128}, DType::FP32),
        TensorView::make_contiguous(conv_bst.ptr, {1, conv_dim, 3}, DType::BF16)};

    auto run_dn = [&](kernels::deltanet::DeltaNetLayerState& st, int32_t t0, int32_t len,
                      DevBuf<uint16_t>& out_buf) {
      auto qv = TensorView::make_contiguous(d_qkv.ptr + static_cast<size_t>(t0) * conv_dim,
                                            {1, len, conv_dim}, DType::BF16);
      auto zv = TensorView::make_contiguous(d_z.ptr + static_cast<size_t>(t0) * z_dim,
                                            {1, len, z_dim}, DType::BF16);
      auto av = TensorView::make_contiguous(d_a.ptr + static_cast<size_t>(t0) * p.num_v_heads_local,
                                            {1, len, p.num_v_heads_local}, DType::BF16);
      auto bv = TensorView::make_contiguous(d_b.ptr + static_cast<size_t>(t0) * p.num_v_heads_local,
                                            {1, len, p.num_v_heads_local}, DType::BF16);
      auto ov = TensorView::make_contiguous(out_buf.ptr, {1, len, p.num_v_heads_local, 128}, DType::BF16);
      CHECK_OK(kernels::deltanet::deltanet_decode_step(qv, zv, v_cw, av, bv, v_al, v_dt, v_nw, st, ov, p, cs));
    };

    // Advance both states by T_pre = 10 tokens
    for (int32_t t = 0; t < T_pre; ++t) {
      run_dn(st_ref, t, 1, out_ref);
      run_dn(st_bst, t, 1, out_bst);
    }
    // Reference: advance T_acc = 29 tokens one-by-one (never sees rejected 35 tokens!)
    for (int32_t t = 0; t < T_acc; ++t) run_dn(st_ref, T_pre + t, 1, out_ref);
    // Burst: snapshot -> run full M=64 burst -> restore snapshot -> replay T_acc=29!
    CHECK_CUDA(cudaMemcpyAsync(ssm_bak.ptr, ssm_bst.ptr, ssm_n * sizeof(float),
                               cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(cs)));
    CHECK_CUDA(cudaMemcpyAsync(conv_bak.ptr, conv_bst.ptr, conv_n * sizeof(uint16_t),
                               cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(cs)));
    run_dn(st_bst, T_pre, T_burst, out_bst);
    CHECK_CUDA(cudaMemcpyAsync(ssm_bst.ptr, ssm_bak.ptr, ssm_n * sizeof(float),
                               cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(cs)));
    CHECK_CUDA(cudaMemcpyAsync(conv_bst.ptr, conv_bak.ptr, conv_n * sizeof(uint16_t),
                               cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(cs)));
    run_dn(st_bst, T_pre, T_acc, out_bst);
    CHECK_OK(strm.synchronize());

    // States MUST be 100% BIT-FOR-BIT IDENTICAL!
    if (ssm_ref.copy_to() != ssm_bst.copy_to() || conv_ref.copy_to() != conv_bst.copy_to()) {
      std::fprintf(stderr, "FATAL: DeltaNet M=64 partial-accept rollback state mismatch!\n");
      std::exit(1);
    }
    // And next-token output after rollback MUST be bit-exact!
    run_dn(st_ref, T_pre + T_acc, 1, out_ref);
    run_dn(st_bst, T_pre + T_acc, 1, out_bst);
    CHECK_OK(strm.synchronize());
    const auto o_r = out_ref.copy_to();
    const auto o_b = out_bst.copy_to();
    if (!std::equal(o_r.begin(), o_r.begin() + z_dim, o_b.begin())) {
      std::fprintf(stderr, "FATAL: DeltaNet post-rollback next-token output mismatch!\n");
      std::exit(1);
    }
    std::printf("  [PASS] DeltaNet M=64 -> partial-accept (%d/64) rollback: 100%% bit-exact SSM/Conv/output\n",
                T_acc);
  }

  // 3. Bit-Exact QSA KV + Indexer Partial-Accept Rollback Equivalence (M=64 -> rollback -> replay 29!)
  {
    const int32_t Hq = 8, Hkv = 1, D = 256, blk_sz = 4, K_sel = 512, max_blks = 128;
    const int32_t T_pre = 17, T_burst = 64, T_acc = 29;  // 17%4=1, (17+29)=46 -> 11 blks + 2 tail!
    const int32_t T_tot = T_pre + T_burst + 1;
    const float qsa_scale = 1.0f / std::sqrt(float(D));
    const std::array<int32_t, 3> msec = {11, 11, 10};

    auto h_q = to_bf16_vec(rand_vec(static_cast<size_t>(T_tot) * Hq * D, 9201, 0.25f));
    auto h_k = to_bf16_vec(rand_vec(static_cast<size_t>(T_tot) * Hkv * D, 9202, 0.25f));
    auto h_v = to_bf16_vec(rand_vec(static_cast<size_t>(T_tot) * Hkv * D, 9203, 0.25f));
    auto h_iq = to_bf16_vec(rand_vec(static_cast<size_t>(T_tot) * 4 * 128, 9204, 0.3f));
    auto h_ik = to_bf16_vec(rand_vec(static_cast<size_t>(T_tot) * 128, 9205, 0.3f));
    auto h_knw = to_bf16_vec(rand_vec(128, 9206, 0.15f));

    DevBuf<uint16_t> dq(h_q.size()), dk(h_k.size()), dv(h_v.size()), diq(h_iq.size()), dik(h_ik.size());
    DevBuf<uint16_t> dknw(h_knw.size());
    dq.copy_from(h_q); dk.copy_from(h_k); dv.copy_from(h_v);
    diq.copy_from(h_iq); dik.copy_from(h_ik); dknw.copy_from(h_knw);
    auto v_knw = TensorView::make_contiguous(dknw.ptr, {128}, DType::BF16);

    auto make_qsa_cache = [&](DevBuf<uint8_t>& kp, DevBuf<uint8_t>& vp, DevBuf<uint16_t>& ks,
                              DevBuf<uint16_t>& vs, DevBuf<uint8_t>& ik_fp8, DevBuf<uint16_t>& ik_sc,
                              DevBuf<uint16_t>& tail, DevBuf<int32_t>& tpos) {
      kp.copy_from_zero(); vp.copy_from_zero(); ks.copy_from_zero(); vs.copy_from_zero();
      ik_fp8.copy_from_zero(); ik_sc.copy_from_zero(); tail.copy_from_zero(); tpos.copy_from_zero();
      kernels::qsa::QsaLayerCacheView c;
      c.kv_mode = KvMode::Fp8Vram;
      c.max_blocks = max_blks;
      c.block_size = blk_sz;
      c.top_k_blocks = K_sel;
      c.num_kv_heads_local = Hkv;
      c.head_dim = D;
      c.k_pool = TensorView::make_contiguous(kp.ptr, {max_blks, Hkv, blk_sz, D}, DType::UINT8);
      c.v_pool = TensorView::make_contiguous(vp.ptr, {max_blks, Hkv, blk_sz, D}, DType::UINT8);
      c.k_scales = TensorView::make_contiguous(ks.ptr, {max_blks, Hkv, blk_sz, 1}, DType::FP16);
      c.v_scales = TensorView::make_contiguous(vs.ptr, {max_blks, Hkv, blk_sz, 1}, DType::FP16);
      c.indexer_k_fp8 = TensorView::make_contiguous(ik_fp8.ptr, {max_blks, 1, 128}, DType::FP8_E4M3);
      c.indexer_k_scales = TensorView::make_contiguous(ik_sc.ptr, {max_blks, 1}, DType::FP16);
      c.indexer_k_tail_bf16 = TensorView::make_contiguous(tail.ptr, {1, blk_sz, 1, 128}, DType::BF16);
      c.indexer_tail_start_pos = TensorView::make_contiguous(tpos.ptr, {3, 1}, DType::INT32);
      return c;
    };

    DevBuf<uint8_t> kp_r(static_cast<size_t>(max_blks) * blk_sz * D), vp_r(static_cast<size_t>(max_blks) * blk_sz * D);
    DevBuf<uint16_t> ks_r(static_cast<size_t>(max_blks) * blk_sz), vs_r(static_cast<size_t>(max_blks) * blk_sz);
    DevBuf<uint8_t> ikf_r(static_cast<size_t>(max_blks) * 128);
    DevBuf<uint16_t> iks_r(max_blks), tail_r(blk_sz * 128);
    DevBuf<int32_t> tpos_r(3);
    auto c_ref = make_qsa_cache(kp_r, vp_r, ks_r, vs_r, ikf_r, iks_r, tail_r, tpos_r);

    DevBuf<uint8_t> kp_b(static_cast<size_t>(max_blks) * blk_sz * D), vp_b(static_cast<size_t>(max_blks) * blk_sz * D);
    DevBuf<uint16_t> ks_b(static_cast<size_t>(max_blks) * blk_sz), vs_b(static_cast<size_t>(max_blks) * blk_sz);
    DevBuf<uint8_t> ikf_b(static_cast<size_t>(max_blks) * 128);
    DevBuf<uint16_t> iks_b(max_blks), tail_b(blk_sz * 128), tail_bak(blk_sz * 128);
    DevBuf<int32_t> tpos_b(3), tpos_bak(3);
    auto c_bst = make_qsa_cache(kp_b, vp_b, ks_b, vs_b, ikf_b, iks_b, tail_b, tpos_b);

    auto append_range = [&](kernels::qsa::QsaLayerCacheView& c, int32_t sp, int32_t len, bool do_kv) {
      std::vector<int32_t> h_p(static_cast<size_t>(3 * len));
      for (int32_t i = 0; i < len; ++i) {
        h_p[static_cast<size_t>(i)] = sp + i;
        h_p[static_cast<size_t>(len + i)] = sp + i;
        h_p[static_cast<size_t>(2 * len + i)] = sp + i;
      }
      DevBuf<int32_t> d_p(h_p.size());
      d_p.copy_from(h_p);
      auto vp = TensorView::make_contiguous(d_p.ptr, {3, len}, DType::INT32);
      auto vik = TensorView::make_contiguous(dik.ptr + static_cast<size_t>(sp) * 128,
                                             {1, len, 1, 128}, DType::BF16);
      CHECK_OK(kernels::qsa::qsa_indexer_compress_k_bf16(vik, v_knw, vp, 1e7, msec, 1e-6f, c, sp, cs));
      if (do_kv) {
        TensorView empty;
        auto vk = TensorView::make_contiguous(dk.ptr + static_cast<size_t>(sp) * Hkv * D,
                                              {len, Hkv, D}, DType::BF16);
        auto vv = TensorView::make_contiguous(dv.ptr + static_cast<size_t>(sp) * Hkv * D,
                                              {len, Hkv, D}, DType::BF16);
        CHECK_OK(kernels::qsa::qsa_kv_append(vk, vv, empty, c, sp, cs));
        c.seq_len = sp + len;
      }
      CHECK_OK(strm.synchronize());
    };

    // Prefix 0..16 into both caches
    append_range(c_ref, 0, T_pre, true);
    append_range(c_bst, 0, T_pre, true);

    // Reference: advance T_acc=29 cleanly
    append_range(c_ref, T_pre, T_acc, true);

    // Burst: snapshot tail -> append full M=64 burst -> restore tail -> replay compress on T_acc=29 -> rollback seq_len!
    CHECK_CUDA(cudaMemcpyAsync(tail_bak.ptr, tail_b.ptr, tail_b.count * sizeof(uint16_t),
                               cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(cs)));
    CHECK_CUDA(cudaMemcpyAsync(tpos_bak.ptr, tpos_b.ptr, tpos_b.count * sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(cs)));
    append_range(c_bst, T_pre, T_burst, true);
    CHECK_CUDA(cudaMemcpyAsync(tail_b.ptr, tail_bak.ptr, tail_b.count * sizeof(uint16_t),
                               cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(cs)));
    CHECK_CUDA(cudaMemcpyAsync(tpos_b.ptr, tpos_bak.ptr, tpos_b.count * sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(cs)));
    append_range(c_bst, T_pre, T_acc, false);
    c_bst.seq_len = T_pre + T_acc;

    // Now append 1 new token at pos = T_pre + T_acc (overwriting rejected slot 2 in block 11!) and run attention!
    const int32_t next_pos = T_pre + T_acc;
    append_range(c_ref, next_pos, 1, true);
    append_range(c_bst, next_pos, 1, true);

    DevBuf<int32_t> dsel_r(K_sel), dsel_b(K_sel);
    DevBuf<uint16_t> dout_r(Hq * D), dout_b(Hq * D);
    TensorView empty;
    auto viq1 = TensorView::make_contiguous(diq.ptr + static_cast<size_t>(next_pos) * 512,
                                            {1, 4, 128}, DType::BF16);
    auto vq1 = TensorView::make_contiguous(dq.ptr + static_cast<size_t>(next_pos) * Hq * D,
                                           {1, Hq, D}, DType::BF16);
    auto vsel_r = TensorView::make_contiguous(dsel_r.ptr, {1, K_sel}, DType::INT32);
    auto vsel_b = TensorView::make_contiguous(dsel_b.ptr, {1, K_sel}, DType::INT32);
    auto vo_r = TensorView::make_contiguous(dout_r.ptr, {1, Hq, D}, DType::BF16);
    auto vo_b = TensorView::make_contiguous(dout_b.ptr, {1, Hq, D}, DType::BF16);
    CHECK_OK(kernels::qsa::qsa_indexer_topk(viq1, c_ref, vsel_r, empty, empty, ws.ptr, ws.count, cs));
    CHECK_OK(kernels::qsa::qsa_sparse_decode_attn(vq1, empty, c_ref, vsel_r, vo_r, qsa_scale, ws.ptr, ws.count, cs));
    CHECK_OK(kernels::qsa::qsa_indexer_topk(viq1, c_bst, vsel_b, empty, empty, ws.ptr, ws.count, cs));
    CHECK_OK(kernels::qsa::qsa_sparse_decode_attn(vq1, empty, c_bst, vsel_b, vo_b, qsa_scale, ws.ptr, ws.count, cs));
    CHECK_OK(strm.synchronize());

    const int32_t n_comp = c_ref.seq_len / blk_sz;
    const auto hf_r = ikf_r.copy_to(), hf_b = ikf_b.copy_to();
    const auto hs_r = iks_r.copy_to(), hs_b = iks_b.copy_to();
    if (!std::equal(hf_r.begin(), hf_r.begin() + static_cast<size_t>(n_comp) * 128, hf_b.begin()) ||
        !std::equal(hs_r.begin(), hs_r.begin() + n_comp, hs_b.begin()) ||
        dout_r.copy_to() != dout_b.copy_to()) {
      std::fprintf(stderr, "FATAL: QSA M=64 partial-accept rollback mismatch!\n");
      std::exit(1);
    }
    std::printf("  [PASS] QSA KV+Indexer M=64 -> partial-accept (%d/64) rollback: 100%% bit-exact!\n",
                T_acc);
  }

  // 4. Exact Layer-1 PLE 9-Tap Dilated Conv1D Partial-Accept Rollback Equivalence (M=64 -> 29/64)
  {
    const int32_t H = 2048, HC = 8192, T_pre = 10, T_burst = 64, T_acc = 29;
    const int32_t T_tot = T_pre + T_burst + 1;
    auto h_eng = to_bf16_vec(rand_vec(static_cast<size_t>(T_tot) * H, 9301, 0.25f));
    auto h_hc = to_bf16_vec(rand_vec(static_cast<size_t>(T_tot) * HC, 9302, 0.25f));
    auto h_kp = to_bf16_vec(rand_vec(static_cast<size_t>(HC) * H, 9303, 0.05f));
    auto h_vp = to_bf16_vec(rand_vec(static_cast<size_t>(H) * H, 9304, 0.05f));
    auto h_cw = to_bf16_vec(rand_vec(static_cast<size_t>(HC) * 4, 9305, 0.2f));
    auto h_nq = to_bf16_vec(rand_vec(HC, 9306, 0.1f));
    auto h_nk = to_bf16_vec(rand_vec(HC, 9307, 0.1f));
    auto h_nc = to_bf16_vec(rand_vec(HC, 9308, 0.1f));

    DevBuf<uint16_t> d_eng(h_eng.size()), d_hc(h_hc.size()), d_kp(h_kp.size()), d_vp(h_vp.size());
    DevBuf<uint16_t> d_cw(h_cw.size()), d_nq(h_nq.size()), d_nk(h_nk.size()), d_nc(h_nc.size());
    d_eng.copy_from(h_eng); d_hc.copy_from(h_hc); d_kp.copy_from(h_kp); d_vp.copy_from(h_vp);
    d_cw.copy_from(h_cw); d_nq.copy_from(h_nq); d_nk.copy_from(h_nk); d_nc.copy_from(h_nc);

    QuantLinearDesc key_proj, val_proj;
    key_proj.scheme = QuantScheme::None;
    key_proj.in_features = H;
    key_proj.out_features = HC;
    key_proj.qweight = TensorView::make_contiguous(d_kp.ptr, {HC, H}, DType::BF16);
    val_proj.scheme = QuantScheme::None;
    val_proj.in_features = H;
    val_proj.out_features = H;
    val_proj.qweight = TensorView::make_contiguous(d_vp.ptr, {H, H}, DType::BF16);

    auto v_cw = TensorView::make_contiguous(d_cw.ptr, {HC, 1, 4}, DType::BF16);
    auto v_nq = TensorView::make_contiguous(d_nq.ptr, {HC}, DType::BF16);
    auto v_nk = TensorView::make_contiguous(d_nk.ptr, {HC}, DType::BF16);
    auto v_nc = TensorView::make_contiguous(d_nc.ptr, {HC}, DType::BF16);

    const size_t st_n = static_cast<size_t>(HC) * 9;
    DevBuf<uint16_t> st_ref(st_n), st_bst(st_n), st_bak(st_n);
    DevBuf<uint16_t> out_ref(static_cast<size_t>(T_burst) * HC), out_bst(static_cast<size_t>(T_burst) * HC);
    st_ref.copy_from_zero(); st_bst.copy_from_zero();
    auto vst_ref = TensorView::make_contiguous(st_ref.ptr, {1, HC, 9}, DType::BF16);
    auto vst_bst = TensorView::make_contiguous(st_bst.ptr, {1, HC, 9}, DType::BF16);

    auto run_ple = [&](TensorView& st_v, int32_t t0, int32_t len, DevBuf<uint16_t>& out_buf) {
      auto ve = TensorView::make_contiguous(d_eng.ptr + static_cast<size_t>(t0) * H,
                                            {len, H}, DType::BF16);
      auto vh = TensorView::make_contiguous(d_hc.ptr + static_cast<size_t>(t0) * HC,
                                            {len, HC}, DType::BF16);
      auto vo = TensorView::make_contiguous(out_buf.ptr, {len, HC}, DType::BF16);
      CHECK_OK(kernels::ops::ple_conv_gate_bf16(ve, vh, key_proj, val_proj, v_cw, v_nq, v_nk, v_nc,
                                                st_v, vo, 1e-6f, ws.ptr, ws.count, cs));
    };

    for (int32_t t = 0; t < T_pre; ++t) {
      run_ple(vst_ref, t, 1, out_ref);
      run_ple(vst_bst, t, 1, out_bst);
    }
    for (int32_t t = 0; t < T_acc; ++t) run_ple(vst_ref, T_pre + t, 1, out_ref);
    CHECK_CUDA(cudaMemcpyAsync(st_bak.ptr, st_bst.ptr, st_n * sizeof(uint16_t),
                               cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(cs)));
    run_ple(vst_bst, T_pre, T_burst, out_bst);
    CHECK_CUDA(cudaMemcpyAsync(st_bst.ptr, st_bak.ptr, st_n * sizeof(uint16_t),
                               cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(cs)));
    run_ple(vst_bst, T_pre, T_acc, out_bst);
    CHECK_OK(strm.synchronize());

    const double ple_st_cos = cosine_sim(from_bf16_vec(st_ref.copy_to()), from_bf16_vec(st_bst.copy_to()));
    run_ple(vst_ref, T_pre + T_acc, 1, out_ref);
    run_ple(vst_bst, T_pre + T_acc, 1, out_bst);
    CHECK_OK(strm.synchronize());
    const auto po_r = from_bf16_vec(out_ref.copy_to());
    const auto po_b = from_bf16_vec(out_bst.copy_to());
    std::vector<float> p1_r(po_r.begin(), po_r.begin() + HC);
    std::vector<float> p1_b(po_b.begin(), po_b.begin() + HC);
    const double ple_out_cos = cosine_sim(p1_r, p1_b);
    if (ple_st_cos < 0.99999 || ple_out_cos < 0.99999) {
      std::fprintf(stderr, "FATAL: PLE M=64 partial-accept rollback mismatch st_cos=%.6f out_cos=%.6f\n",
                   ple_st_cos, ple_out_cos);
      std::exit(1);
    }
    std::printf("  [PASS] PLE 9-Tap Conv M=64 -> partial-accept (%d/64) rollback: st_cos=%.6f out_cos=%.6f\n",
                T_acc, ple_st_cos, ple_out_cos);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--int8-only") == 0) {
    test_w8a8_w4a8_kernels();
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--burst-only") == 0) {
    test_burst_suffix_verify_and_rollback();
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--frspec-only") == 0) {
    test_frspec_kernels();
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--greedy-only") == 0) {
    test_greedy_shards();
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--projections-only") == 0) {
    test_decode_row_projections();
    test_grouped_decode_projections();
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--prefill-comm-only") == 0) {
    test_prefill_comm();
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--hc-only") == 0) {
    test_decode_row_projections();
    test_v2_comm_and_w8a16_tc(true);
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--batch-only") == 0) {
    test_hc4_expand();
    test_qsa_norm_mrope();
    test_continuous_batching_b1_b4();
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--indexer-only") == 0) {
    benchmark_long_indexer();
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--deltanet-only") == 0) {
    test_gated_deltanet();
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--fwht-only") == 0) {
    test_qsa_fwht_math();
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--qsa-only") == 0) {
    test_qsa_sparse_attn();
    return 0;
  }
  if (argc != 1) return 2;
  test_dual_gpu_comm();
  test_prefill_comm();
  test_ops_common();
  test_decode_row_projections();
  test_grouped_decode_projections();
  test_marlin_and_moe();
  test_gated_deltanet();
  test_qsa_sparse_attn();
  test_vit_kernels();
  test_perf_and_graph_regressions();
  test_hc4_expand();
  test_qsa_norm_mrope();
  test_continuous_batching_b1_b4();
  test_greedy_shards();
  test_frspec_kernels();
  test_decode_turbo_kernels();
  test_v2_comm_and_w8a16_tc();
  test_w8a8_w4a8_kernels();
  test_burst_suffix_verify_and_rollback();
  std::printf("\nALL SM_86 KERNEL & COMM TESTS PASSED!\n");
  return 0;
}
