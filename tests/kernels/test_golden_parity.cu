// Real-Weight Official PyTorch Golden Parity Test for Qwen4-35B-A3B sm_86 Kernels & Dual-GPU PHB Comm
//
// Validates every kernel family against real Qwen4-35B-A3B weights (/data/models/Qwen4-35B-A3B-q4pack)
// and official PyTorch transformers 5.27.1 golden references (/data/cache/golden_refs/layer_golden/):
//   1. 27-Layer Vision Tower (Image [1,28,28] + Video [2,28,28] -> patch_embed, block0, last_hidden, pooler)
//   2. Layer-0 Full Dual-GPU Block (HC-4 + TP=2 Gated DeltaNet + EP=2 Real Marlin W4A16 MoE + PHB AllReduce,
//      both Prefill T=16 and Decode T=1!)
//   3. Layer-1 PLE / Engram (signed-sqrt gating + dilated d=3 k=4 causal conv1d, Prefill T=16 + Decode T=1)
//   4. Layer-3 TP=2 QSA Sparse Attention + 4-tok Indexer K Compress + 2,600-tok Real FP8 Indexer Top-512
//   5. MTP-0 Input Fusion (ungrouped 8192 Gemma RMSNorm + fc_embedding + fc_hidden)
//
// Gracefully skips (exit 0) if the pack or golden reference directory is not present on this host.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "ait/comm.h"
#include "ait/config.h"
#include "ait/kernels.h"
#include "ait/pack_format.h"
#include "ait/tensor.h"

using namespace ait;

namespace {

#define CHECK_CUDA(expr)                                                               \
  do {                                                                                 \
    cudaError_t _e = (expr);                                                           \
    if (_e != cudaSuccess) {                                                           \
      std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,                \
                   cudaGetErrorString(_e));                                            \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

#define CHECK_OK(expr)                                                                 \
  do {                                                                                 \
    Status _s = (expr);                                                                \
    if (!_s) {                                                                         \
      std::fprintf(stderr, "STATUS FAIL %s:%d: %s\n", __FILE__, __LINE__,              \
                   _s.message.c_str());                                                \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

inline float bf16_to_f32_h(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16_h(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + r) >> 16);
}

inline float fp16_to_f32_h(uint16_t h) {
  __half hv;
  std::memcpy(&hv, &h, 2);
  return __half2float(hv);
}

inline float fp8_e4m3_to_f32_h(uint8_t b) {
  __nv_fp8_e4m3 v;
  v.__x = b;
  return static_cast<float>(v);
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b, double* out_max_abs = nullptr) {
  if (a.size() != b.size() || a.empty()) return -1.0;
  double dot = 0.0, na = 0.0, nb = 0.0, ma = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return -2.0;
    double va = a[i], vb = b[i];
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
    ma = std::max(ma, std::abs(va - vb));
  }
  if (out_max_abs) *out_max_abs = ma;
  if (na == 0.0 && nb == 0.0) return 1.0;
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
}

void assert_cos(const char* name, const std::vector<float>& got, const std::vector<float>& ref, double min_cos) {
  double ma = 0.0;
  double c = cosine_sim(got, ref, &ma);
  std::printf("  [GOLDEN] %-50s cos=%.6f  max_abs=%.5f  %s\n",
              name, c, ma, (c >= min_cos) ? "PASS" : "FAIL");
  if (c < min_cos) {
    std::fprintf(stderr, "FATAL GOLDEN PARITY FAILURE in %s: cos=%.6f < %.6f (max_abs=%.5f)\n",
                 name, c, min_cos, ma);
    std::exit(1);
  }
}

struct DevMem {
  void* ptr = nullptr;
  size_t bytes = 0;
  int dev = 0;
  DevMem() = default;
  explicit DevMem(size_t nbytes, int d = 0) : bytes(nbytes), dev(d) {
    if (nbytes > 0) {
      CHECK_CUDA(cudaSetDevice(dev));
      CHECK_CUDA(cudaMalloc(&ptr, nbytes));
    }
  }
  ~DevMem() {
    if (ptr) {
      cudaSetDevice(dev);
      cudaFree(ptr);
    }
  }
  DevMem(const DevMem&) = delete;
  DevMem& operator=(const DevMem&) = delete;
  DevMem(DevMem&& o) noexcept : ptr(o.ptr), bytes(o.bytes), dev(o.dev) { o.ptr = nullptr; }
  DevMem& operator=(DevMem&& o) noexcept {
    if (this != &o) {
      if (ptr) { cudaSetDevice(dev); cudaFree(ptr); }
      ptr = o.ptr; bytes = o.bytes; dev = o.dev; o.ptr = nullptr;
    }
    return *this;
  }
  void zero() {
    if (bytes > 0) {
      CHECK_CUDA(cudaSetDevice(dev));
      CHECK_CUDA(cudaMemset(ptr, 0, bytes));
    }
  }
  void h2d(const void* src, size_t nbytes) {
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CUDA(cudaMemcpy(ptr, src, nbytes, cudaMemcpyHostToDevice));
  }
  void d2h(void* dst, size_t nbytes) const {
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CUDA(cudaMemcpy(dst, ptr, nbytes, cudaMemcpyDeviceToHost));
  }
};

std::vector<float> d_bf16_to_f32(const DevMem& m, size_t count) {
  std::vector<uint16_t> h(count);
  m.d2h(h.data(), count * 2);
  std::vector<float> f(count);
  for (size_t i = 0; i < count; ++i) f[i] = bf16_to_f32_h(h[i]);
  return f;
}

std::vector<float> d_f32_to_vec(const DevMem& m, size_t count) {
  std::vector<float> f(count);
  m.d2h(f.data(), count * 4);
  return f;
}

std::vector<float> st_to_f32(const SafetensorsReader& sr, const std::string& name) {
  const auto* e = sr.find(name);
  if (!e) {
    std::fprintf(stderr, "Missing safetensors key: %s\n", name.c_str());
    std::exit(1);
  }
  const uint8_t* p = sr.tensor_data(*e);
  int64_t n = 1;
  for (auto s : e->shape) n *= s;
  std::vector<float> out(static_cast<size_t>(n));
  if (e->dtype == DType::BF16) {
    const uint16_t* b = reinterpret_cast<const uint16_t*>(p);
    for (int64_t i = 0; i < n; ++i) out[i] = bf16_to_f32_h(b[i]);
  } else if (e->dtype == DType::FP32) {
    std::memcpy(out.data(), p, static_cast<size_t>(n) * 4);
  } else {
    std::fprintf(stderr, "Unsupported dtype in st_to_f32 for %s\n", name.c_str());
    std::exit(1);
  }
  return out;
}

std::vector<int64_t> st_to_i64(const SafetensorsReader& sr, const std::string& name) {
  const auto* e = sr.find(name);
  if (!e) { std::fprintf(stderr, "Missing key: %s\n", name.c_str()); std::exit(1); }
  int64_t n = 1;
  for (auto s : e->shape) n *= s;
  std::vector<int64_t> out(static_cast<size_t>(n));
  std::memcpy(out.data(), sr.tensor_data(*e), static_cast<size_t>(n) * 8);
  return out;
}

std::vector<int32_t> st_to_i32(const SafetensorsReader& sr, const std::string& name) {
  const auto* e = sr.find(name);
  if (!e) { std::fprintf(stderr, "Missing key: %s\n", name.c_str()); std::exit(1); }
  int64_t n = 1;
  for (auto s : e->shape) n *= s;
  std::vector<int32_t> out(static_cast<size_t>(n));
  std::memcpy(out.data(), sr.tensor_data(*e), static_cast<size_t>(n) * 4);
  return out;
}

struct LoadedTensor {
  DevMem mem;
  TensorView view;
};

LoadedTensor upload_pack_tensor(const PackLoader& pack,
                                const MmapShard& shard,
                                const std::string& shard_file,
                                const std::string& name,
                                int dev) {
  const auto* e = pack.manifest().find_tensor(shard_file, name);
  if (!e) {
    std::fprintf(stderr, "Missing pack tensor %s :: %s\n", shard_file.c_str(), name.c_str());
    std::exit(1);
  }
  TensorView hv = shard.tensor_view(*e);
  LoadedTensor lt;
  lt.mem = DevMem(static_cast<size_t>(e->nbytes), dev);
  lt.mem.h2d(hv.data, static_cast<size_t>(e->nbytes));
  lt.view.data = lt.mem.ptr;
  lt.view.dtype = e->dtype;
  lt.view.mem_space = MemorySpace::Device;
  lt.view.device_id = static_cast<int8_t>(dev);
  lt.view.ndim = static_cast<uint8_t>(std::min<size_t>(e->shape.size(), 5));
  for (uint8_t i = 0; i < lt.view.ndim; ++i) lt.view.shape[i] = e->shape[i];
  int64_t st = 1;
  for (int i = static_cast<int>(lt.view.ndim) - 1; i >= 0; --i) {
    lt.view.strides[i] = st;
    st *= lt.view.shape[i];
  }
  return lt;
}

struct LoadedQuantLinear {
  LoadedTensor qw;
  LoadedTensor sc;
  QuantLinearDesc desc;
};

LoadedQuantLinear upload_quant_linear(const PackLoader& pack,
                                      const MmapShard& shard,
                                      const std::string& shard_file,
                                      const std::string& base_name,
                                      int dev) {
  LoadedQuantLinear lql;
  const auto* e_qw = pack.manifest().find_tensor(shard_file, base_name + ".qweight");
  if (e_qw) {
    lql.qw = upload_pack_tensor(pack, shard, shard_file, base_name + ".qweight", dev);
    lql.sc = upload_pack_tensor(pack, shard, shard_file, base_name + ".scales", dev);
    lql.desc.scheme = e_qw->quant_scheme;
    lql.desc.group_size = e_qw->group_size > 0 ? e_qw->group_size : 128;
    if (e_qw->quant_scheme == QuantScheme::W8A16_G128 || e_qw->quant_scheme == QuantScheme::W8A16_PerChannel) {
      lql.desc.out_features = static_cast<int32_t>(e_qw->shape[0]);
      lql.desc.in_features = static_cast<int32_t>(e_qw->shape[1]);
    } else {
      lql.desc.in_features = static_cast<int32_t>(e_qw->shape[0] * 16);
      lql.desc.out_features = static_cast<int32_t>(e_qw->shape[1] / 2);
    }
    lql.desc.qweight = lql.qw.view;
    lql.desc.scales = lql.sc.view;
  } else {
    // Unquantized BF16 weight [N, K]
    lql.qw = upload_pack_tensor(pack, shard, shard_file, base_name + ".weight", dev);
    lql.desc.scheme = QuantScheme::None;
    lql.desc.out_features = static_cast<int32_t>(lql.qw.view.shape[0]);
    lql.desc.in_features = static_cast<int32_t>(lql.qw.view.shape[1]);
    lql.desc.qweight = lql.qw.view;
  }
  return lql;
}

struct LoadedHC {
  LoadedTensor norm;
  LoadedTensor inj;
  LoadedQuantLinear down;
  LoadedQuantLinear up;
  HyperConnectionDesc desc;
};

LoadedHC upload_hc(const PackLoader& pack,
                   const MmapShard& gpu_shard, const std::string& gpu_fn,
                   const MmapShard& w8_shard, const std::string& w8_fn,
                   const std::string& prefix,
                   int dev) {
  LoadedHC hc;
  hc.norm = upload_pack_tensor(pack, gpu_shard, gpu_fn, prefix + ".hc_norm", dev);
  hc.inj = upload_pack_tensor(pack, gpu_shard, gpu_fn, prefix + ".block_inject_weight", dev);
  hc.down = upload_quant_linear(pack, w8_shard, w8_fn, prefix + ".input_mix_weight_down", dev);
  hc.up = upload_quant_linear(pack, w8_shard, w8_fn, prefix + ".input_mix_weight_up", dev);
  hc.desc.hc_norm = hc.norm.view;
  hc.desc.block_inject_weight = hc.inj.view;
  hc.desc.input_mix_down = hc.down.desc;
  hc.desc.input_mix_up = hc.up.desc;
  return hc;
}

// Helper GPU kernels for ViT residual add & QKV split in test harness
__global__ void test_add_bf16_inplace_kernel(__nv_bfloat16* dst, const __nv_bfloat16* src, int64_t n) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
  }
}

__global__ void test_split_vit_qkv_kernel(const __nv_bfloat16* qkv,
                                          __nv_bfloat16* q,
                                          __nv_bfloat16* k,
                                          __nv_bfloat16* v,
                                          int32_t P,
                                          int32_t D) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = static_cast<int64_t>(P) * D;
  if (idx >= total) return;
  int32_t p = static_cast<int32_t>(idx / D);
  int32_t d = static_cast<int32_t>(idx % D);
  const __nv_bfloat16* row = qkv + static_cast<int64_t>(p) * (3 * D);
  q[idx] = row[d];
  k[idx] = row[D + d];
  v[idx] = row[2 * D + d];
}

__global__ void test_split_idx_qk_kernel(const __nv_bfloat16* qk,
                                         __nv_bfloat16* iq,
                                         __nv_bfloat16* ik,
                                         int32_t T) {
  int32_t t = blockIdx.x;
  int32_t i = threadIdx.x;
  if (t >= T) return;
  const __nv_bfloat16* row = qk + static_cast<int64_t>(t) * 640;
  if (i < 512) iq[static_cast<int64_t>(t) * 512 + i] = row[i];
  if (i < 128) ik[static_cast<int64_t>(t) * 128 + i] = row[512 + i];
}

// ===========================================================================
// 1. Real 27-Layer Vision Tower (Image & Video)
// ===========================================================================
void run_golden_vision(const PackLoader& pack, const std::string& golden_dir) {
  std::printf("\n=== GOLDEN 1: 27-Layer Lossless BF16 Vision Tower (Image + Video) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm; CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();

  SafetensorsReader sr;
  CHECK_OK(sr.open(golden_dir + "/vision.safetensors"));
  MmapShard vit_shard;
  CHECK_OK(pack.mmap_shard("host_vit_bf16.bin", vit_shard));

  auto pw = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", "model.visual.patch_embed.proj.weight", 0);
  auto pb = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", "model.visual.patch_embed.proj.bias", 0);
  auto pos_emb = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", "model.visual.pos_embed.weight", 0);
  auto mn_w = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", "model.visual.merger.norm.weight", 0);
  auto mn_b = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", "model.visual.merger.norm.bias", 0);
  auto mf1_w = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", "model.visual.merger.linear_fc1.weight", 0);
  auto mf1_b = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", "model.visual.merger.linear_fc1.bias", 0);
  auto mf2_w = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", "model.visual.merger.linear_fc2.weight", 0);
  auto mf2_b = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", "model.visual.merger.linear_fc2.bias", 0);

  struct BlkW {
    LoadedTensor n1w, n1b, n2w, n2b, qkvw, qkvb, pw, pb, fc1w, fc1b, fc2w, fc2b;
  };
  std::vector<BlkW> blks(27);
  for (int l = 0; l < 27; ++l) {
    std::string p = "model.visual.blocks." + std::to_string(l) + ".";
    blks[l].n1w = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", p + "norm1.weight", 0);
    blks[l].n1b = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", p + "norm1.bias", 0);
    blks[l].n2w = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", p + "norm2.weight", 0);
    blks[l].n2b = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", p + "norm2.bias", 0);
    blks[l].qkvw = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", p + "attn.qkv.weight", 0);
    blks[l].qkvb = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", p + "attn.qkv.bias", 0);
    blks[l].pw = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", p + "attn.proj.weight", 0);
    blks[l].pb = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", p + "attn.proj.bias", 0);
    blks[l].fc1w = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", p + "mlp.linear_fc1.weight", 0);
    blks[l].fc1b = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", p + "mlp.linear_fc1.bias", 0);
    blks[l].fc2w = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", p + "mlp.linear_fc2.weight", 0);
    blks[l].fc2b = upload_pack_tensor(pack, vit_shard, "host_vit_bf16.bin", p + "mlp.linear_fc2.bias", 0);
  }

  DevMem ws(32ULL * 1024 * 1024, 0);

  for (const std::string& kind : {"image", "video"}) {
    auto pix_f32 = st_to_f32(sr, kind + "_pixel_values_fp32");
    auto grid_i64 = st_to_i64(sr, kind + "_grid_thw");
    const int32_t T_g = static_cast<int32_t>(grid_i64[0]);
    const int32_t H_g = static_cast<int32_t>(grid_i64[1]);
    const int32_t W_g = static_cast<int32_t>(grid_i64[2]);
    const int32_t P = T_g * H_g * W_g;
    const int32_t D = 1152, H = 16, Dh = 72, I = 4304;

    std::vector<uint16_t> pix_bf16(pix_f32.size());
    for (size_t i = 0; i < pix_f32.size(); ++i) pix_bf16[i] = f32_to_bf16_h(pix_f32[i]);

    std::vector<int32_t> grid_i32 = {T_g, H_g, W_g};
    // Exact Qwen4 ViT cu_seqlens: each temporal slice (frame pair) has H_g * W_g patches!
    std::vector<int32_t> cu_seq(static_cast<size_t>(T_g + 1));
    for (int t = 0; t <= T_g; ++t) cu_seq[t] = t * H_g * W_g;

    DevMem d_pix(pix_bf16.size() * 2), d_h(size_t(P) * D * 2), d_norm(size_t(P) * D * 2);
    DevMem d_qkv(size_t(P) * 3 * D * 2), d_q(size_t(P) * D * 2), d_k(size_t(P) * D * 2), d_v(size_t(P) * D * 2);
    DevMem d_ao(size_t(P) * D * 2), d_up(size_t(P) * I * 2), d_mlp(size_t(P) * D * 2);
    DevMem d_grid(3 * 4), d_cu(cu_seq.size() * 4), d_pool(size_t(P / 4) * 2048 * 2);
    d_pix.h2d(pix_bf16.data(), pix_bf16.size() * 2);
    d_grid.h2d(grid_i32.data(), 12);
    d_cu.h2d(cu_seq.data(), cu_seq.size() * 4);

    auto v_pix = TensorView::make_contiguous(d_pix.ptr, {P, 1536}, DType::BF16);
    auto v_h = TensorView::make_contiguous(d_h.ptr, {P, D}, DType::BF16);
    auto v_norm = TensorView::make_contiguous(d_norm.ptr, {P, D}, DType::BF16);
    auto v_qkv = TensorView::make_contiguous(d_qkv.ptr, {P, 3 * D}, DType::BF16);
    auto v_q = TensorView::make_contiguous(d_q.ptr, {P, H, Dh}, DType::BF16);
    auto v_k = TensorView::make_contiguous(d_k.ptr, {P, H, Dh}, DType::BF16);
    auto v_v = TensorView::make_contiguous(d_v.ptr, {P, H, Dh}, DType::BF16);
    auto v_ao = TensorView::make_contiguous(d_ao.ptr, {P, H, Dh}, DType::BF16);
    auto v_ao2d = TensorView::make_contiguous(d_ao.ptr, {P, D}, DType::BF16);
    auto v_up = TensorView::make_contiguous(d_up.ptr, {P, I}, DType::BF16);
    auto v_mlp = TensorView::make_contiguous(d_mlp.ptr, {P, D}, DType::BF16);
    auto v_grid = TensorView::make_contiguous(d_grid.ptr, {1, 3}, DType::INT32);
    auto v_cu = TensorView::make_contiguous(d_cu.ptr, {T_g + 1}, DType::INT32);
    auto v_pool = TensorView::make_contiguous(d_pool.ptr, {P / 4, 2048}, DType::BF16);
    TensorView empty_tbl;

    CudaEvent ev0, ev1; CHECK_OK(ev0.create(0)); CHECK_OK(ev1.create(0));
    CHECK_OK(ev0.record(strm));

    CHECK_OK(kernels::vit::vit_patch_embed_bf16(v_pix, pw.view, pb.view, v_h, cs));
    CHECK_OK(strm.synchronize());
    assert_cos((kind + " patch_embed_out").c_str(),
               d_bf16_to_f32(d_h, size_t(P) * D),
               st_to_f32(sr, kind + "_patch_embed_out_bf16"), 0.9999);
    CHECK_OK(kernels::vit::vit_add_pos_embed_bf16(v_h, pos_emb.view, v_grid, 2, cs));

    const float scale = 1.0f / std::sqrt(float(Dh));
    for (int l = 0; l < 27; ++l) {
      auto& b = blks[l];
      CHECK_OK(kernels::vit::vit_layernorm_bf16(v_h, b.n1w.view, b.n1b.view, v_norm, 1e-6f, cs));
      CHECK_OK(kernels::vit::vit_linear_bf16(v_norm, b.qkvw.view, b.qkvb.view, v_qkv, false, cs));
      int nblk = (P * D + 255) / 256;
      test_split_vit_qkv_kernel<<<nblk, 256, 0, static_cast<cudaStream_t>(cs)>>>(
          static_cast<const __nv_bfloat16*>(d_qkv.ptr), static_cast<__nv_bfloat16*>(d_q.ptr),
          static_cast<__nv_bfloat16*>(d_k.ptr), static_cast<__nv_bfloat16*>(d_v.ptr), P, D);
      CHECK_OK(kernels::vit::vit_rotary_2d_bf16(v_q, v_k, v_grid, empty_tbl, cs));
      CHECK_OK(kernels::vit::vit_varlen_flash_attn_bf16(v_q, v_k, v_v, v_cu, H_g * W_g,
                                                        v_ao, scale, false, ws.ptr, ws.bytes, cs));
      CHECK_OK(kernels::vit::vit_linear_bf16(v_ao2d, b.pw.view, b.pb.view, v_norm, false, cs));
      test_add_bf16_inplace_kernel<<<nblk, 256, 0, static_cast<cudaStream_t>(cs)>>>(
          static_cast<__nv_bfloat16*>(d_h.ptr), static_cast<const __nv_bfloat16*>(d_norm.ptr),
          int64_t(P) * D);

      CHECK_OK(kernels::vit::vit_layernorm_bf16(v_h, b.n2w.view, b.n2b.view, v_norm, 1e-6f, cs));
      CHECK_OK(kernels::vit::vit_linear_bf16(v_norm, b.fc1w.view, b.fc1b.view, v_up, false, cs));
      CHECK_OK(kernels::vit::vit_gelu_tanh_bf16(v_up, v_up, cs));
      CHECK_OK(kernels::vit::vit_linear_bf16(v_up, b.fc2w.view, b.fc2b.view, v_mlp, false, cs));
      test_add_bf16_inplace_kernel<<<nblk, 256, 0, static_cast<cudaStream_t>(cs)>>>(
          static_cast<__nv_bfloat16*>(d_h.ptr), static_cast<const __nv_bfloat16*>(d_mlp.ptr),
          int64_t(P) * D);

      if (l == 0) {
        CHECK_OK(strm.synchronize());
        assert_cos((kind + " block0_out (2D RoPE + Varlen FlashAttn)").c_str(),
                   d_bf16_to_f32(d_h, size_t(P) * D),
                   st_to_f32(sr, kind + "_block0_out_bf16"), 0.9999);
      }
    }
    CHECK_OK(strm.synchronize());
    auto got_last = d_bf16_to_f32(d_h, size_t(P) * D);
    double c_last_bf = cosine_sim(got_last, st_to_f32(sr, kind + "_last_hidden_state_bf16"));
    double c_last_fp = cosine_sim(got_last, st_to_f32(sr, kind + "_last_hidden_state_fp32"));
    std::printf("  [GOLDEN] %-50s vs_bf16=%.6f vs_fp32=%.6f  %s\n",
                (kind + " 27L last_hidden_state").c_str(), c_last_bf, c_last_fp,
                (std::max(c_last_bf, c_last_fp) >= 0.996) ? "PASS" : "FAIL");
    if (std::max(c_last_bf, c_last_fp) < 0.996) std::exit(1);

    CHECK_OK(kernels::vit::vit_spatial_merger_bf16(
        v_h, mn_w.view, mn_b.view, mf1_w.view, mf1_b.view, mf2_w.view, mf2_b.view,
        2, v_pool, ws.ptr, ws.bytes, cs));
    CHECK_OK(ev1.record(strm)); CHECK_OK(ev1.synchronize());
    auto got_pool = d_bf16_to_f32(d_pool, size_t(P / 4) * 2048);
    double c_pool_bf = cosine_sim(got_pool, st_to_f32(sr, kind + "_pooler_output_bf16"));
    double c_pool_fp = cosine_sim(got_pool, st_to_f32(sr, kind + "_pooler_output_fp32"));
    std::printf("  [GOLDEN] %-50s vs_bf16=%.6f vs_fp32=%.6f  %s\n",
                (kind + " 27L + 2x2 Merger pooler_output (2048d)").c_str(), c_pool_bf, c_pool_fp,
                (std::max(c_pool_bf, c_pool_fp) >= 0.998) ? "PASS" : "FAIL");
    if (std::max(c_pool_bf, c_pool_fp) < 0.998) std::exit(1);
    std::printf("  [TIMING] 27L ViT %s (%d patches -> %d LLM toks): %.2f ms\n",
                kind.c_str(), P, P / 4, CudaEvent::elapsed_ms(ev0, ev1));
  }
}

// ===========================================================================
// 2. Real Layer-0 Full Dual-GPU Block (HC-4 + TP=2 DeltaNet + EP=2 Real Marlin W4A16 MoE)
// ===========================================================================
void run_golden_layer0(const PackLoader& pack, const std::string& golden_dir, comm::DualGpuComm& comm) {
  std::printf("\n=== GOLDEN 2: Layer-0 Dual-GPU (HC-4 + TP=2 DeltaNet + EP=2 Marlin W4A16 MoE) ===\n");
  SafetensorsReader sr;
  CHECK_OK(sr.open(golden_dir + "/layer0.safetensors"));

  MmapShard gpu_s[2], w8_s[2];
  CHECK_OK(pack.mmap_shard("gpu0.bin", gpu_s[0]));
  CHECK_OK(pack.mmap_shard("gpu1.bin", gpu_s[1]));
  CHECK_OK(pack.mmap_shard("dense_w8_gpu0.bin", w8_s[0]));
  CHECK_OK(pack.mmap_shard("dense_w8_gpu1.bin", w8_s[1]));

  struct L0Dev {
    CudaStream strm;
    DevMem ws;
    LoadedHC attn_hc, mlp_hc;
    LoadedQuantLinear qkv, z, a_proj, b_proj, out_proj;
    LoadedTensor conv_w, a_log, dt_bias, dn_norm;
    LoadedTensor router_w, sh_gate_w;
    LoadedQuantLinear sh_gu, sh_dn;
    LoadedTensor moe_gu_q, moe_gu_s, moe_dn_q, moe_dn_s;
    MarlinMoeLayerWeights mw;
    DevMem ssm_state, conv_state;
  } d[2];

  for (int g = 0; g < 2; ++g) {
    CHECK_CUDA(cudaSetDevice(g));
    CHECK_OK(d[g].strm.create(g));
    d[g].ws = DevMem(64ULL * 1024 * 1024, g);
    std::string gf = g == 0 ? "gpu0.bin" : "gpu1.bin";
    std::string wf = g == 0 ? "dense_w8_gpu0.bin" : "dense_w8_gpu1.bin";

    d[g].attn_hc = upload_hc(pack, gpu_s[g], gf, w8_s[g], wf, "layers.0.attn_hyper_connection", g);
    d[g].mlp_hc = upload_hc(pack, gpu_s[g], gf, w8_s[g], wf, "layers.0.mlp_hyper_connection", g);
    d[g].qkv = upload_quant_linear(pack, w8_s[g], wf, "layers.0.linear_attn.in_proj_qkv", g);
    d[g].z = upload_quant_linear(pack, w8_s[g], wf, "layers.0.linear_attn.in_proj_z", g);
    d[g].a_proj = upload_quant_linear(pack, gpu_s[g], gf, "layers.0.linear_attn.in_proj_a", g);
    d[g].b_proj = upload_quant_linear(pack, gpu_s[g], gf, "layers.0.linear_attn.in_proj_b", g);
    d[g].out_proj = upload_quant_linear(pack, w8_s[g], wf, "layers.0.linear_attn.out_proj", g);
    d[g].conv_w = upload_pack_tensor(pack, gpu_s[g], gf, "layers.0.linear_attn.conv1d.weight", g);
    d[g].a_log = upload_pack_tensor(pack, gpu_s[g], gf, "layers.0.linear_attn.A_log", g);
    d[g].dt_bias = upload_pack_tensor(pack, gpu_s[g], gf, "layers.0.linear_attn.dt_bias", g);
    d[g].dn_norm = upload_pack_tensor(pack, gpu_s[g], gf, "layers.0.linear_attn.norm.weight", g);

    d[g].router_w = upload_pack_tensor(pack, gpu_s[g], gf, "layers.0.mlp.gate.weight", g);
    d[g].sh_gate_w = upload_pack_tensor(pack, gpu_s[g], gf, "layers.0.mlp.shared_expert_gate.weight", g);
    d[g].sh_gu = upload_quant_linear(pack, w8_s[g], wf, "layers.0.mlp.shared_expert.gate_up", g);
    d[g].sh_dn = upload_quant_linear(pack, w8_s[g], wf, "layers.0.mlp.shared_expert.down_proj", g);
    d[g].moe_gu_q = upload_pack_tensor(pack, gpu_s[g], gf, "layers.0.mlp.experts.gate_up.qweight", g);
    d[g].moe_gu_s = upload_pack_tensor(pack, gpu_s[g], gf, "layers.0.mlp.experts.gate_up.scales", g);
    d[g].moe_dn_q = upload_pack_tensor(pack, gpu_s[g], gf, "layers.0.mlp.experts.down.qweight", g);
    d[g].moe_dn_s = upload_pack_tensor(pack, gpu_s[g], gf, "layers.0.mlp.experts.down.scales", g);

    d[g].mw.expert_start = g * 128;
    d[g].mw.num_local_experts = 128;
    d[g].mw.num_total_experts = 256;
    d[g].mw.hidden_size = 2048;
    d[g].mw.moe_intermediate_size = 512;
    d[g].mw.gate_up_qweight = d[g].moe_gu_q.view;
    d[g].mw.gate_up_scales = d[g].moe_gu_s.view;
    d[g].mw.down_qweight = d[g].moe_dn_q.view;
    d[g].mw.down_scales = d[g].moe_dn_s.view;
    d[g].mw.router_weight = d[g].router_w.view;
    d[g].mw.shared_gate_up = d[g].sh_gu.desc;
    d[g].mw.shared_down = d[g].sh_dn.desc;
    d[g].mw.shared_gate_weight = d[g].sh_gate_w.view;

    d[g].ssm_state = DevMem(16 * 128 * 128 * 4, g);
    d[g].conv_state = DevMem(4096 * 3 * 2, g);
    d[g].ssm_state.zero();
    d[g].conv_state.zero();
  }

  auto run_step = [&](const std::string& tag, int32_t T, bool is_prefill) {
    const auto* e_in = sr.find(is_prefill ? "h_in_prefill_bf16" : "h_in_decode_bf16");
    const uint8_t* h_in_ptr = sr.tensor_data(*e_in);

    DevMem d_h[2], d_x[2], d_inj[2], d_qkv[2], d_z[2], d_a[2], d_b[2], d_dno[2], d_part[2], d_ar[2];
    DevMem d_ids[2], d_wts[2];
    for (int g = 0; g < 2; ++g) {
      d_h[g] = DevMem(size_t(T) * 8192 * 2, g);
      d_h[g].h2d(h_in_ptr, size_t(T) * 8192 * 2);
      d_x[g] = DevMem(size_t(T) * 2048 * 2, g);
      d_inj[g] = DevMem(size_t(T) * 4 * 4, g);
      d_qkv[g] = DevMem(size_t(T) * 4096 * 2, g);
      d_z[g] = DevMem(size_t(T) * 2048 * 2, g);
      d_a[g] = DevMem(size_t(T) * 16 * 2, g);
      d_b[g] = DevMem(size_t(T) * 16 * 2, g);
      d_dno[g] = DevMem(size_t(T) * 16 * 128 * 2, g);
      d_part[g] = DevMem(size_t(T) * 2048 * 2, g);
      d_ar[g] = DevMem(size_t(T) * 2048 * 2, g);
      d_ids[g] = DevMem(size_t(T) * 8 * 4, g);
      d_wts[g] = DevMem(size_t(T) * 8 * 4, g);
    }

    auto dual_exec = [&](auto fn) {
      std::thread t0([&]() { CHECK_CUDA(cudaSetDevice(0)); fn(0); });
      std::thread t1([&]() { CHECK_CUDA(cudaSetDevice(1)); fn(1); });
      t0.join(); t1.join();
    };

    // 1) HC-4 Pre-Mix + TP=2 DeltaNet + PHB AllReduce
    dual_exec([&](int g) {
      void* cs = d[g].strm.native_handle();
      auto vh = TensorView::make_contiguous(d_h[g].ptr, {T, 8192}, DType::BF16, MemorySpace::Device, g);
      auto vx = TensorView::make_contiguous(d_x[g].ptr, {T, 2048}, DType::BF16, MemorySpace::Device, g);
      auto vinj = TensorView::make_contiguous(d_inj[g].ptr, {T, 4}, DType::FP32, MemorySpace::Device, g);
      CHECK_OK(kernels::ops::hc_pre_mix_bf16(vh, d[g].attn_hc.desc, vx, vinj, 1e-6f,
                                             d[g].ws.ptr, d[g].ws.bytes, cs));

      auto vqkv = TensorView::make_contiguous(d_qkv[g].ptr, {1, T, 4096}, DType::BF16, MemorySpace::Device, g);
      auto vz = TensorView::make_contiguous(d_z[g].ptr, {1, T, 2048}, DType::BF16, MemorySpace::Device, g);
      auto va = TensorView::make_contiguous(d_a[g].ptr, {1, T, 16}, DType::BF16, MemorySpace::Device, g);
      auto vb = TensorView::make_contiguous(d_b[g].ptr, {1, T, 16}, DType::BF16, MemorySpace::Device, g);
      auto vdno = TensorView::make_contiguous(d_dno[g].ptr, {1, T, 16, 128}, DType::BF16, MemorySpace::Device, g);
      auto vdno2d = TensorView::make_contiguous(d_dno[g].ptr, {T, 2048}, DType::BF16, MemorySpace::Device, g);
      auto vpart = TensorView::make_contiguous(d_part[g].ptr, {T, 2048}, DType::BF16, MemorySpace::Device, g);

      CHECK_OK(kernels::ops::quant_linear_bf16(vx, d[g].qkv.desc, vqkv, false, d[g].ws.ptr, d[g].ws.bytes, cs));
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, d[g].z.desc, vz, false, d[g].ws.ptr, d[g].ws.bytes, cs));
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, d[g].a_proj.desc, va, false, d[g].ws.ptr, d[g].ws.bytes, cs));
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, d[g].b_proj.desc, vb, false, d[g].ws.ptr, d[g].ws.bytes, cs));

      kernels::deltanet::DeltaNetLayerState st{
          TensorView::make_contiguous(d[g].ssm_state.ptr, {1, 16, 128, 128}, DType::FP32, MemorySpace::Device, g),
          TensorView::make_contiguous(d[g].conv_state.ptr, {1, 4096, 3}, DType::BF16, MemorySpace::Device, g)};
      kernels::deltanet::DeltaNetParams p;
      if (is_prefill) {
        CHECK_OK(kernels::deltanet::deltanet_prefill_chunkwise(
            vqkv, vz, d[g].conv_w.view, va, vb, d[g].a_log.view, d[g].dt_bias.view, d[g].dn_norm.view,
            st, vdno, p, d[g].ws.ptr, d[g].ws.bytes, cs));
      } else {
        CHECK_OK(kernels::deltanet::deltanet_decode_step(
            vqkv, vz, d[g].conv_w.view, va, vb, d[g].a_log.view, d[g].dt_bias.view, d[g].dn_norm.view,
            st, vdno, p, cs));
      }
      CHECK_OK(kernels::ops::quant_linear_bf16(vdno2d, d[g].out_proj.desc, vpart, false,
                                               d[g].ws.ptr, d[g].ws.bytes, cs));
      CHECK_OK(comm.all_reduce_sum_bf16(g, d_part[g].ptr, size_t(T) * 2048, cs));
      CHECK_OK(kernels::ops::hc_post_inject_bf16(vpart, vinj, vh, cs));
      CHECK_OK(d[g].strm.synchronize());
    });

    if (is_prefill) {
      assert_cos("L0 Prefill HC-4 attn_mixed_in", d_bf16_to_f32(d_x[0], size_t(T) * 2048),
                 st_to_f32(sr, "attn_mixed_in_bf16"), 0.9995);
      assert_cos("L0 Prefill HC-4 attn_inj_weights", d_f32_to_vec(d_inj[0], size_t(T) * 4),
                 st_to_f32(sr, "attn_inj_weights_bf16"), 0.9995);
      assert_cos("L0 Prefill TP=2 DeltaNet + PHB AllReduce", d_bf16_to_f32(d_part[0], size_t(T) * 2048),
                 st_to_f32(sr, "deltanet_out_bf16"), 0.999);
      assert_cos("L0 Prefill post_attn_h (HC-4 inject)", d_bf16_to_f32(d_h[0], size_t(T) * 8192),
                 st_to_f32(sr, "post_attn_h_bf16"), 0.9995);
    }

    // Check concatenated TP=2 SSM recurrent state [32, 128, 128] FP32
    auto s0 = d_f32_to_vec(d[0].ssm_state, 16 * 128 * 128);
    auto s1 = d_f32_to_vec(d[1].ssm_state, 16 * 128 * 128);
    s0.insert(s0.end(), s1.begin(), s1.end());
    assert_cos((tag + " TP=2 DeltaNet SSM State [32x128x128]").c_str(), s0,
               st_to_f32(sr, is_prefill ? "recurrent_state_after_prefill_fp32" : "recurrent_state_after_decode_fp32"),
               0.999);

    // 2) MLP HC-4 Pre-Mix + EP=2 Real Marlin W4A16 MoE + Shared Expert + Fused AllReduce+HC-Inject!
    dual_exec([&](int g) {
      void* cs = d[g].strm.native_handle();
      auto vh = TensorView::make_contiguous(d_h[g].ptr, {T, 8192}, DType::BF16, MemorySpace::Device, g);
      auto vx = TensorView::make_contiguous(d_x[g].ptr, {T, 2048}, DType::BF16, MemorySpace::Device, g);
      auto vinj = TensorView::make_contiguous(d_inj[g].ptr, {T, 4}, DType::FP32, MemorySpace::Device, g);
      CHECK_OK(kernels::ops::hc_pre_mix_bf16(vh, d[g].mlp_hc.desc, vx, vinj, 1e-6f,
                                             d[g].ws.ptr, d[g].ws.bytes, cs));

      auto vids = TensorView::make_contiguous(d_ids[g].ptr, {T, 8}, DType::INT32, MemorySpace::Device, g);
      auto vwts = TensorView::make_contiguous(d_wts[g].ptr, {T, 8}, DType::FP32, MemorySpace::Device, g);
      CHECK_OK(kernels::ops::moe_router_topk_bf16(vx, d[g].router_w.view, vids, vwts, 8, true, cs));

      auto vpart = TensorView::make_contiguous(d_part[g].ptr, {T, 2048}, DType::BF16, MemorySpace::Device, g);
      if (is_prefill) {
        CHECK_OK(kernels::moe::marlin_moe_prefill_grouped(vx, d[g].mw, vids, vwts, vpart, false,
                                                          d[g].ws.ptr, d[g].ws.bytes, cs));
      } else {
        CHECK_OK(kernels::moe::marlin_moe_decode_fused(vx, d[g].mw, vids, vwts, vpart,
                                                       d[g].ws.ptr, d[g].ws.bytes, cs));
      }
      CHECK_OK(comm.all_reduce_sum_bf16(g, d_part[g].ptr, size_t(T) * 2048, cs));
      CHECK_OK(kernels::ops::hc_post_inject_bf16(vpart, vinj, vh, cs));
      CHECK_OK(d[g].strm.synchronize());
    });

    if (is_prefill) {
      assert_cos("L0 Prefill EP=2 Real Marlin W4A16 MoE + Shared", d_bf16_to_f32(d_part[0], size_t(T) * 2048),
                 st_to_f32(sr, "moe_out_bf16"), 0.995);
    }
    // Note: h_out includes INT4-quantized (W4A16-g128) MoE routed experts vs lossless BF16 PyTorch reference
    assert_cos((tag + " Full Layer-0 h_out [8192] (W4 MoE)").c_str(), d_bf16_to_f32(d_h[0], size_t(T) * 8192),
               st_to_f32(sr, is_prefill ? "h_out_prefill_bf16" : "h_out_decode_bf16"), 0.997);
  };

  run_step("L0 Prefill(16)", 16, true);
  run_step("L0 Decode(1)", 1, false);
}

// ===========================================================================
// 3. Real Layer-1 PLE / Engram (Dilated d=3 k=4 Causal Conv1D + Signed-Sqrt Gate)
// ===========================================================================
void run_golden_layer1_ple(const PackLoader& pack, const std::string& golden_dir) {
  std::printf("\n=== GOLDEN 3: Layer-1 PLE / Engram (Prefill T=16 + Decode T=1) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm; CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();

  SafetensorsReader sr;
  CHECK_OK(sr.open(golden_dir + "/layer1_ple.safetensors"));
  MmapShard g0, w8;
  CHECK_OK(pack.mmap_shard("gpu0.bin", g0));
  CHECK_OK(pack.mmap_shard("dense_w8_gpu0.bin", w8));

  auto key_proj = upload_quant_linear(pack, w8, "dense_w8_gpu0.bin", "layers.1.ple.key_proj", 0);
  auto val_proj = upload_quant_linear(pack, w8, "dense_w8_gpu0.bin", "layers.1.ple.value_proj", 0);
  auto conv_w = upload_pack_tensor(pack, g0, "gpu0.bin", "layers.1.ple.conv1d.weight", 0);
  auto nq = upload_pack_tensor(pack, g0, "gpu0.bin", "layers.1.ple.norm_query.weight", 0);
  auto nk = upload_pack_tensor(pack, g0, "gpu0.bin", "layers.1.ple.norm_key.weight", 0);
  auto nc = upload_pack_tensor(pack, g0, "gpu0.bin", "layers.1.ple.norm_conv.weight", 0);

  DevMem ws(32ULL * 1024 * 1024, 0);
  DevMem conv_state(8192 * 9 * 2, 0);
  conv_state.zero();
  auto v_cstate = TensorView::make_contiguous(conv_state.ptr, {1, 8192, 9}, DType::BF16);

  for (bool is_prefill : {true, false}) {
    const int32_t T = is_prefill ? 16 : 1;
    const auto* ee = sr.find(is_prefill ? "engram_e_prefill_bf16" : "engram_e_decode_bf16");
    const auto* eh = sr.find(is_prefill ? "h_in_prefill_bf16" : "h_in_decode_bf16");
    DevMem d_e(size_t(T) * 2048 * 2), d_h(size_t(T) * 8192 * 2), d_out(size_t(T) * 8192 * 2);
    d_e.h2d(sr.tensor_data(*ee), size_t(T) * 2048 * 2);
    d_h.h2d(sr.tensor_data(*eh), size_t(T) * 8192 * 2);

    auto ve = TensorView::make_contiguous(d_e.ptr, {T, 2048}, DType::BF16);
    auto vh = TensorView::make_contiguous(d_h.ptr, {T, 8192}, DType::BF16);
    auto vo = TensorView::make_contiguous(d_out.ptr, {T, 8192}, DType::BF16);

    CHECK_OK(kernels::ops::ple_conv_gate_bf16(
        ve, vh, key_proj.desc, val_proj.desc, conv_w.view, nq.view, nk.view, nc.view,
        v_cstate, vo, 1e-6f, ws.ptr, ws.bytes, cs));
    CHECK_OK(strm.synchronize());

    assert_cos(is_prefill ? "L1 PLE Prefill(16) post_ple_h" : "L1 PLE Decode(1) post_ple_h",
               d_bf16_to_f32(d_out, size_t(T) * 8192),
               st_to_f32(sr, is_prefill ? "post_ple_h_prefill_bf16" : "post_ple_h_decode_bf16"), 0.999);
    assert_cos(is_prefill ? "L1 PLE Prefill(16) conv_state[9]" : "L1 PLE Decode(1) conv_state[9]",
               d_bf16_to_f32(conv_state, 8192 * 9),
               st_to_f32(sr, is_prefill ? "ple_conv_state_after_prefill_bf16" : "ple_conv_state_after_decode_bf16"),
               0.999);
  }
}

// ===========================================================================
// 4. Real Layer-3 TP=2 QSA Sparse Attention + 2,600-tok Real FP8 Indexer Top-512
// ===========================================================================
void run_golden_layer3_qsa(const PackLoader& pack, const std::string& golden_dir, comm::DualGpuComm& comm) {
  std::printf("\n=== GOLDEN 4: Layer-3 TP=2 QSA Attention + 2,600-tok FP8 Indexer Pruning ===\n");
  SafetensorsReader sr;
  CHECK_OK(sr.open(golden_dir + "/layer3_qsa.safetensors"));

  MmapShard gpu_s[2], w8_s[2];
  CHECK_OK(pack.mmap_shard("gpu0.bin", gpu_s[0]));
  CHECK_OK(pack.mmap_shard("gpu1.bin", gpu_s[1]));
  CHECK_OK(pack.mmap_shard("dense_w8_gpu0.bin", w8_s[0]));
  CHECK_OK(pack.mmap_shard("dense_w8_gpu1.bin", w8_s[1]));

  const int32_t T = 16;
  const auto* eh = sr.find("h_in_16_prefill_bf16");
  auto pos_i64 = st_to_i64(sr, "pos3d_prefill");
  std::vector<int32_t> pos_i32(3 * T);
  for (int i = 0; i < 3 * T; ++i) pos_i32[i] = static_cast<int32_t>(pos_i64[i]);

  DevMem d_ar[2], d_idx_k_fp8_0, d_idx_k_sc_0;
  std::thread th[2];
  for (int g = 0; g < 2; ++g) {
    th[g] = std::thread([&, g]() {
      CHECK_CUDA(cudaSetDevice(g));
      CudaStream strm; CHECK_OK(strm.create(g));
      void* cs = strm.native_handle();
      DevMem ws(32ULL * 1024 * 1024, g);
      std::string gf = g == 0 ? "gpu0.bin" : "gpu1.bin";
      std::string wf = g == 0 ? "dense_w8_gpu0.bin" : "dense_w8_gpu1.bin";

      auto hc = upload_hc(pack, gpu_s[g], gf, w8_s[g], wf, "layers.3.attn_hyper_connection", g);
      auto qp = upload_quant_linear(pack, w8_s[g], wf, "layers.3.self_attn.q_proj", g);
      auto kp = upload_quant_linear(pack, w8_s[g], wf, "layers.3.self_attn.k_proj", g);
      auto vp = upload_quant_linear(pack, w8_s[g], wf, "layers.3.self_attn.v_proj", g);
      auto op = upload_quant_linear(pack, w8_s[g], wf, "layers.3.self_attn.o_proj", g);
      auto iqkp = upload_quant_linear(pack, w8_s[g], wf, "layers.3.self_attn.indexer.index_qk_proj", g);
      auto qn = upload_pack_tensor(pack, gpu_s[g], gf, "layers.3.self_attn.q_norm.weight", g);
      auto kn = upload_pack_tensor(pack, gpu_s[g], gf, "layers.3.self_attn.k_norm.weight", g);
      auto iqn = upload_pack_tensor(pack, gpu_s[g], gf, "layers.3.self_attn.indexer.q_layernorm.weight", g);
      auto ikn = upload_pack_tensor(pack, gpu_s[g], gf, "layers.3.self_attn.indexer.k_layernorm.weight", g);

      DevMem d_h(T * 8192 * 2, g), d_x(T * 2048 * 2, g), d_inj(T * 4 * 4, g), d_pos(3 * T * 4, g);
      d_h.h2d(sr.tensor_data(*eh), T * 8192 * 2);
      d_pos.h2d(pos_i32.data(), 3 * T * 4);
      auto vh = TensorView::make_contiguous(d_h.ptr, {T, 8192}, DType::BF16, MemorySpace::Device, g);
      auto vx = TensorView::make_contiguous(d_x.ptr, {T, 2048}, DType::BF16, MemorySpace::Device, g);
      auto vinj = TensorView::make_contiguous(d_inj.ptr, {T, 4}, DType::FP32, MemorySpace::Device, g);
      auto vpos = TensorView::make_contiguous(d_pos.ptr, {3, T}, DType::INT32, MemorySpace::Device, g);

      CHECK_OK(kernels::ops::hc_pre_mix_bf16(vh, hc.desc, vx, vinj, 1e-6f, ws.ptr, ws.bytes, cs));

      DevMem d_qg(T * 8 * 512 * 2, g), d_q(T * 8 * 256 * 2, g), d_gt(T * 8 * 256 * 2, g);
      DevMem d_k(T * 1 * 256 * 2, g), d_v(T * 1 * 256 * 2, g);
      DevMem d_iqk(T * 640 * 2, g), d_iq(T * 4 * 128 * 2, g), d_ik(T * 1 * 128 * 2, g);
      DevMem d_ao(T * 8 * 256 * 2, g), d_part(T * 2048 * 2, g);
      d_ar[g] = DevMem(T * 2048 * 2, g);

      auto vqg = TensorView::make_contiguous(d_qg.ptr, {T, 8, 512}, DType::BF16, MemorySpace::Device, g);
      auto vq = TensorView::make_contiguous(d_q.ptr, {T, 8, 256}, DType::BF16, MemorySpace::Device, g);
      auto vgt = TensorView::make_contiguous(d_gt.ptr, {T, 8, 256}, DType::BF16, MemorySpace::Device, g);
      auto vk = TensorView::make_contiguous(d_k.ptr, {T, 1, 256}, DType::BF16, MemorySpace::Device, g);
      auto vv = TensorView::make_contiguous(d_v.ptr, {T, 1, 256}, DType::BF16, MemorySpace::Device, g);
      auto viqk = TensorView::make_contiguous(d_iqk.ptr, {T, 640}, DType::BF16, MemorySpace::Device, g);
      auto viq = TensorView::make_contiguous(d_iq.ptr, {T, 4, 128}, DType::BF16, MemorySpace::Device, g);
      auto vik = TensorView::make_contiguous(d_ik.ptr, {1, T, 1, 128}, DType::BF16, MemorySpace::Device, g);

      CHECK_OK(kernels::ops::quant_linear_bf16(vx, qp.desc, vqg, false, ws.ptr, ws.bytes, cs));
      CHECK_OK(kernels::ops::qsa_split_q_gate_bf16(vqg, vq, vgt, cs));
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, kp.desc, vk, false, ws.ptr, ws.bytes, cs));
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, vp.desc, vv, false, ws.ptr, ws.bytes, cs));
      CHECK_OK(kernels::ops::quant_linear_bf16(vx, iqkp.desc, viqk, false, ws.ptr, ws.bytes, cs));
      test_split_idx_qk_kernel<<<T, 512, 0, static_cast<cudaStream_t>(cs)>>>(
          static_cast<const __nv_bfloat16*>(d_iqk.ptr),
          static_cast<__nv_bfloat16*>(d_iq.ptr),
          static_cast<__nv_bfloat16*>(d_ik.ptr), T);

      CHECK_OK(kernels::ops::rmsnorm_bf16(vq, qn.view, vq, 1e-6f, true, 0, cs));
      CHECK_OK(kernels::ops::rmsnorm_bf16(vk, kn.view, vk, 1e-6f, true, 0, cs));
      std::array<int32_t, 3> msec = {11, 11, 10};
      CHECK_OK(kernels::ops::apply_mrope_bf16(vq, vk, vpos, 1e7, 0.25f, true, msec, cs));
      CHECK_OK(kernels::ops::rmsnorm_bf16(viq, iqn.view, viq, 1e-6f, true, 0, cs));
      TensorView empty_k;
      CHECK_OK(kernels::ops::apply_mrope_bf16(viq, empty_k, vpos, 1e7, 0.5f, true, msec, cs));

      // Setup BF16 QSA cache for exact prefill check
      DevMem dk_pool(16 * 1 * 4 * 256 * 2, g), dv_pool(16 * 1 * 4 * 256 * 2, g);
      DevMem dik_fp8(16 * 128, g), dik_sc(16 * 2, g), dtail(4 * 128 * 2, g), dtail_pos(3 * 4, g);
      dtail.zero(); dtail_pos.zero();
      std::vector<int32_t> bt(16);
      for (int i = 0; i < 16; ++i) bt[i] = i;
      DevMem dbt(16 * 4, g); dbt.h2d(bt.data(), 64);

      kernels::qsa::QsaLayerCacheView cache;
      cache.kv_mode = KvMode::Bf16Tiered;
      cache.seq_len = 0; cache.max_blocks = 16; cache.block_size = 4; cache.top_k_blocks = 512;
      cache.num_kv_heads_local = 1; cache.head_dim = 256;
      cache.indexer_k_fp8 = TensorView::make_contiguous(dik_fp8.ptr, {16, 1, 128}, DType::FP8_E4M3, MemorySpace::Device, g);
      cache.indexer_k_scales = TensorView::make_contiguous(dik_sc.ptr, {16, 1}, DType::FP16, MemorySpace::Device, g);
      cache.indexer_k_tail_bf16 = TensorView::make_contiguous(dtail.ptr, {1, 4, 1, 128}, DType::BF16, MemorySpace::Device, g);
      cache.indexer_tail_start_pos = TensorView::make_contiguous(dtail_pos.ptr, {3, 1}, DType::INT32, MemorySpace::Device, g);
      cache.k_pool = TensorView::make_contiguous(dk_pool.ptr, {16, 1, 4, 256 * 2}, DType::UINT8, MemorySpace::Device, g);
      cache.v_pool = TensorView::make_contiguous(dv_pool.ptr, {16, 1, 4, 256 * 2}, DType::UINT8, MemorySpace::Device, g);
      cache.block_table = TensorView::make_contiguous(dbt.ptr, {16}, DType::INT32, MemorySpace::Device, g);

      CHECK_OK(kernels::qsa::qsa_indexer_compress_k_bf16(
          vik, ikn.view, vpos, 1e7, msec, 1e-6f, cache, 0, cs));
      CHECK_OK(kernels::qsa::qsa_kv_append(vk, vv, vik, cache, 0, cs));
      cache.seq_len = T;

      auto vao = TensorView::make_contiguous(d_ao.ptr, {1, T, 8, 256}, DType::BF16, MemorySpace::Device, g);
      auto vao2d = TensorView::make_contiguous(d_ao.ptr, {T, 2048}, DType::BF16, MemorySpace::Device, g);
      auto vpart = TensorView::make_contiguous(d_ar[g].ptr, {T, 2048}, DType::BF16, MemorySpace::Device, g);
      TensorView empty_sel;
      CHECK_OK(kernels::qsa::qsa_prefill_attn(vq, vgt, vk, vv, cache, empty_sel, 0, vao,
                                              1.0f / std::sqrt(256.0f), ws.ptr, ws.bytes, cs));
      CHECK_OK(kernels::ops::quant_linear_bf16(vao2d, op.desc, vpart, false, ws.ptr, ws.bytes, cs));
      CHECK_OK(comm.all_reduce_sum_bf16(g, d_ar[g].ptr, size_t(T) * 2048, cs));
      CHECK_OK(strm.synchronize());

      if (g == 0) {
        d_idx_k_fp8_0 = std::move(dik_fp8);
        d_idx_k_sc_0 = std::move(dik_sc);
      }
    });
  }
  th[0].join(); th[1].join();

  assert_cos("L3 TP=2 QSA Prefill(16) attn_out + PHB AllReduce",
             d_bf16_to_f32(d_ar[0], size_t(T) * 2048),
             st_to_f32(sr, "attn_out_16_bf16"), 0.999);

  // 4a-kv. Real Qwen4 L3 QSA KV-cache quantization fidelity A/B (100% from quantized KV cache!)
  {
    struct KvEvalCase {
      const char* label;
      KvMode mode;
      int k_packed;
      int v_packed;
      int sc_per_tok;
      double min_cos;
    };
    const KvEvalCase cases[] = {
        {"L3 QSA Real-KV Decode (fp8-vram)", KvMode::Fp8Vram, 256, 256, 1, 0.999},
        {"L3 QSA Real-KV Decode (fp4-vram g16)", KvMode::Fp4Vram, 128, 128, 16, 0.990},
        {"L3 QSA Real-KV Decode (fwht4-vram g256)", KvMode::Fwht4Vram, 128, 128, 1, 0.990},
        {"L3 QSA Real-KV Decode (fwht4-vram g64)", KvMode::Fwht4Vram, 128, 128, 4, 0.990},
        {"L3 QSA Real-KV Decode (fwht-k4v3-vram g256)", KvMode::FwhtK4V3Vram, 128, 96, 1, 0.980},
    };
    const auto golden_out = st_to_f32(sr, "attn_out_16_bf16");
    for (const auto& kc : cases) {
      DevMem d_kv_ar[2];
      std::thread kv_th[2];
      for (int g = 0; g < 2; ++g) {
        kv_th[g] = std::thread([&, g]() {
          CHECK_CUDA(cudaSetDevice(g));
          CudaStream strm; CHECK_OK(strm.create(g));
          void* cs = strm.native_handle();
          DevMem ws(32ULL * 1024 * 1024, g);
          std::string gf = g == 0 ? "gpu0.bin" : "gpu1.bin";
          std::string wf = g == 0 ? "dense_w8_gpu0.bin" : "dense_w8_gpu1.bin";
          auto hc = upload_hc(pack, gpu_s[g], gf, w8_s[g], wf, "layers.3.attn_hyper_connection", g);
          auto qp = upload_quant_linear(pack, w8_s[g], wf, "layers.3.self_attn.q_proj", g);
          auto kp = upload_quant_linear(pack, w8_s[g], wf, "layers.3.self_attn.k_proj", g);
          auto vp = upload_quant_linear(pack, w8_s[g], wf, "layers.3.self_attn.v_proj", g);
          auto op = upload_quant_linear(pack, w8_s[g], wf, "layers.3.self_attn.o_proj", g);
          auto qn = upload_pack_tensor(pack, gpu_s[g], gf, "layers.3.self_attn.q_norm.weight", g);
          auto kn = upload_pack_tensor(pack, gpu_s[g], gf, "layers.3.self_attn.k_norm.weight", g);

          DevMem d_h(T * 8192 * 2, g), d_x(T * 2048 * 2, g), d_inj(T * 4 * 4, g), d_pos(3 * T * 4, g);
          d_h.h2d(sr.tensor_data(*eh), T * 8192 * 2);
          d_pos.h2d(pos_i32.data(), 3 * T * 4);
          auto vh = TensorView::make_contiguous(d_h.ptr, {T, 8192}, DType::BF16, MemorySpace::Device, g);
          auto vx = TensorView::make_contiguous(d_x.ptr, {T, 2048}, DType::BF16, MemorySpace::Device, g);
          auto vinj = TensorView::make_contiguous(d_inj.ptr, {T, 4}, DType::FP32, MemorySpace::Device, g);
          auto vpos = TensorView::make_contiguous(d_pos.ptr, {3, T}, DType::INT32, MemorySpace::Device, g);
          CHECK_OK(kernels::ops::hc_pre_mix_bf16(vh, hc.desc, vx, vinj, 1e-6f, ws.ptr, ws.bytes, cs));

          DevMem d_qg(T * 8 * 512 * 2, g), d_q(T * 8 * 256 * 2, g), d_gt(T * 8 * 256 * 2, g);
          DevMem d_k(T * 1 * 256 * 2, g), d_v(T * 1 * 256 * 2, g), d_ao(T * 8 * 256 * 2, g);
          d_kv_ar[g] = DevMem(T * 2048 * 2, g);
          auto vqg = TensorView::make_contiguous(d_qg.ptr, {T, 8, 512}, DType::BF16, MemorySpace::Device, g);
          auto vq = TensorView::make_contiguous(d_q.ptr, {T, 8, 256}, DType::BF16, MemorySpace::Device, g);
          auto vgt = TensorView::make_contiguous(d_gt.ptr, {T, 8, 256}, DType::BF16, MemorySpace::Device, g);
          auto vk = TensorView::make_contiguous(d_k.ptr, {T, 1, 256}, DType::BF16, MemorySpace::Device, g);
          auto vv = TensorView::make_contiguous(d_v.ptr, {T, 1, 256}, DType::BF16, MemorySpace::Device, g);
          CHECK_OK(kernels::ops::quant_linear_bf16(vx, qp.desc, vqg, false, ws.ptr, ws.bytes, cs));
          CHECK_OK(kernels::ops::qsa_split_q_gate_bf16(vqg, vq, vgt, cs));
          CHECK_OK(kernels::ops::quant_linear_bf16(vx, kp.desc, vk, false, ws.ptr, ws.bytes, cs));
          CHECK_OK(kernels::ops::quant_linear_bf16(vx, vp.desc, vv, false, ws.ptr, ws.bytes, cs));
          CHECK_OK(kernels::ops::rmsnorm_bf16(vq, qn.view, vq, 1e-6f, true, 0, cs));
          CHECK_OK(kernels::ops::rmsnorm_bf16(vk, kn.view, vk, 1e-6f, true, 0, cs));
          std::array<int32_t, 3> msec = {11, 11, 10};
          CHECK_OK(kernels::ops::apply_mrope_bf16(vq, vk, vpos, 1e7, 0.25f, true, msec, cs));

          DevMem dk_pool(16 * 4 * kc.k_packed, g), dv_pool(16 * 4 * kc.v_packed, g);
          DevMem dk_sc(16 * 4 * kc.sc_per_tok * 2, g), dv_sc(16 * 4 * kc.sc_per_tok * 2, g);
          std::vector<int32_t> bt(16);
          for (int i = 0; i < 16; ++i) bt[i] = i;
          DevMem dbt(16 * 4, g); dbt.h2d(bt.data(), 64);

          kernels::qsa::QsaLayerCacheView cache;
          cache.kv_mode = kc.mode;
          cache.seq_len = T; cache.max_blocks = 16; cache.block_size = 4; cache.top_k_blocks = 512;
          cache.num_kv_heads_local = 1; cache.head_dim = 256;
          cache.k_pool = TensorView::make_contiguous(dk_pool.ptr, {16, 1, 4, kc.k_packed}, DType::UINT8, MemorySpace::Device, g);
          cache.v_pool = TensorView::make_contiguous(dv_pool.ptr, {16, 1, 4, kc.v_packed}, DType::UINT8, MemorySpace::Device, g);
          cache.k_scales = TensorView::make_contiguous(dk_sc.ptr, {16, 1, 4, kc.sc_per_tok}, DType::FP16, MemorySpace::Device, g);
          cache.v_scales = TensorView::make_contiguous(dv_sc.ptr, {16, 1, 4, kc.sc_per_tok}, DType::FP16, MemorySpace::Device, g);
          cache.block_table = TensorView::make_contiguous(dbt.ptr, {16}, DType::INT32, MemorySpace::Device, g);

          TensorView empty;
          CHECK_OK(kernels::qsa::qsa_kv_append(vk, vv, empty, cache, 0, cs));

          auto vao = TensorView::make_contiguous(d_ao.ptr, {T, 8, 256}, DType::BF16, MemorySpace::Device, g);
          auto vao2d = TensorView::make_contiguous(d_ao.ptr, {T, 2048}, DType::BF16, MemorySpace::Device, g);
          auto vpart = TensorView::make_contiguous(d_kv_ar[g].ptr, {T, 2048}, DType::BF16, MemorySpace::Device, g);
          // Read 100% from quantized KV cache across all T=16 causal queries via qsa_sparse_decode_attn!
          CHECK_OK(kernels::qsa::qsa_sparse_decode_attn(
              vq, vgt, cache, empty, vao, 1.0f / std::sqrt(256.0f), ws.ptr, ws.bytes, cs));
          CHECK_OK(kernels::ops::quant_linear_bf16(vao2d, op.desc, vpart, false, ws.ptr, ws.bytes, cs));
          CHECK_OK(comm.all_reduce_sum_bf16(g, d_kv_ar[g].ptr, size_t(T) * 2048, cs));
          CHECK_OK(strm.synchronize());
        });
      }
      kv_th[0].join(); kv_th[1].join();
      assert_cos(kc.label, d_bf16_to_f32(d_kv_ar[0], size_t(T) * 2048), golden_out, kc.min_cos);
    }
  }

  // Verify 4-token compressed Indexer K (FP8 dequant vs golden BF16 [1, 4, 128])
  std::vector<uint8_t> h_fp8(4 * 128);
  std::vector<uint16_t> h_sc(4);
  d_idx_k_fp8_0.d2h(h_fp8.data(), 4 * 128);
  d_idx_k_sc_0.d2h(h_sc.data(), 8);
  std::vector<float> idx_k_deq(4 * 128);
  for (int b = 0; b < 4; ++b) {
    float sc = fp16_to_f32_h(h_sc[b]);
    for (int d = 0; d < 128; ++d) idx_k_deq[b * 128 + d] = fp8_e4m3_to_f32_h(h_fp8[b * 128 + d]) * sc;
  }
  assert_cos("L3 Indexer 4-tok K Compress (FP8 dequant)", idx_k_deq,
             st_to_f32(sr, "indexer_k_comp_16_bf16"), 0.995);

  // 4b. 2,600-token REAL Indexer Top-512 block selection vs official HF golden!
  {
    CHECK_CUDA(cudaSetDevice(0));
    CudaStream strm; CHECK_OK(strm.create(0));
    void* cs = strm.native_handle();
    DevMem ws(16ULL * 1024 * 1024, 0);

    const int32_t num_blks = 650;
    const auto* ek2600 = sr.find("seq2600_k_compressed_bf16");
    const auto* eq2600 = sr.find("seq2600_q_last_normed_bf16");
    auto ref_tok_ids = st_to_i32(sr, "seq2600_topk_indices_last_i32");

    DevMem dk_bf16(num_blks * 128 * 2), dk_fp8(num_blks * 128), dk_sc(num_blks * 2);
    dk_bf16.h2d(sr.tensor_data(*ek2600), num_blks * 128 * 2);
    auto vkb = TensorView::make_contiguous(dk_bf16.ptr, {num_blks, 128}, DType::BF16);
    auto vkf = TensorView::make_contiguous(dk_fp8.ptr, {num_blks, 1, 128}, DType::FP8_E4M3);
    auto vks = TensorView::make_contiguous(dk_sc.ptr, {num_blks, 1}, DType::FP16);
    CHECK_OK(kernels::ops::quant_bf16_to_fp8_e4m3(vkb, vkf, vks, 128, cs));

    DevMem dq(4 * 128 * 2), dsel(512 * 4), dpos2599(3 * 4);
    dq.h2d(sr.tensor_data(*eq2600), 4 * 128 * 2);
    int32_t hpos2599[3] = {2599, 2599, 2599};
    dpos2599.h2d(hpos2599, 12);

    auto vq = TensorView::make_contiguous(dq.ptr, {1, 4, 128}, DType::BF16);
    auto vp2599 = TensorView::make_contiguous(dpos2599.ptr, {3, 1}, DType::INT32);
    TensorView empty_k_rope;
    std::array<int32_t, 3> msec = {11, 11, 10};
    // seq2600_q_last_normed_bf16 was hooked at q_layernorm (pre-mRoPE); apply interleaved mRoPE at pos=2599!
    CHECK_OK(kernels::ops::apply_mrope_bf16(vq, empty_k_rope, vp2599, 1e7, 0.5f, true, msec, cs));

    kernels::qsa::QsaLayerCacheView cache;
    cache.seq_len = 2600; cache.max_blocks = 650; cache.block_size = 4; cache.top_k_blocks = 512;
    cache.indexer_k_fp8 = vkf;
    cache.indexer_k_scales = vks;

    auto vsel = TensorView::make_contiguous(dsel.ptr, {1, 512}, DType::INT32);
    TensorView empty_m;
    CHECK_OK(kernels::qsa::qsa_indexer_topk(vq, cache, vsel, empty_m, empty_m, ws.ptr, ws.bytes, cs));
    CHECK_OK(strm.synchronize());

    std::vector<int32_t> got_blks(512);
    dsel.d2h(got_blks.data(), 512 * 4);

    // Extract unique complete block IDs from HF's token-level topk_indices [2051] (valid >= 0, < 2600)
    std::unordered_set<int32_t> ref_blks;
    for (int32_t tid : ref_tok_ids) {
      if (tid >= 0 && tid < 2600) ref_blks.insert(tid / 4);
    }
    int overlap = 0;
    for (int32_t b : got_blks) {
      if (ref_blks.count(b)) ++overlap;
    }
    double recall = double(overlap) / 512.0;
    std::printf("  [GOLDEN] %-50s overlap=%d/512 (%.2f%%, ref_blks=%zu)  %s\n",
                "L3 2600-tok Real FP8 Indexer Top-512 vs HF",
                overlap, recall * 100.0, ref_blks.size(), (recall >= 0.98) ? "PASS" : "FAIL");
    if (recall < 0.98) {
      std::fprintf(stderr, "FATAL: 2600-tok Indexer overlap too low: %d/512\n", overlap);
      std::exit(1);
    }
  }
}

// ===========================================================================
// 5. Real MTP-0 Input Fusion (Ungrouped 8192 Gemma RMSNorm + fc_embedding + fc_hidden)
// ===========================================================================
void run_golden_mtp0(const PackLoader& pack, const std::string& golden_dir) {
  std::printf("\n=== GOLDEN 5: MTP-0 Input Fusion (T=38, Ungrouped 8192 Gemma RMSNorm) ===\n");
  CHECK_CUDA(cudaSetDevice(0));
  CudaStream strm; CHECK_OK(strm.create(0));
  void* cs = strm.native_handle();

  SafetensorsReader sr;
  CHECK_OK(sr.open(golden_dir + "/mtp0.safetensors"));
  MmapShard g0, w8, emb_s;
  CHECK_OK(pack.mmap_shard("gpu0.bin", g0));
  CHECK_OK(pack.mmap_shard("dense_w8_gpu0.bin", w8));
  CHECK_OK(pack.mmap_shard("host_embed_bf16.bin", emb_s));

  const auto* e_emb = pack.manifest().find_tensor("host_embed_bf16.bin", "embed_tokens.weight");
  if (!e_emb) { std::fprintf(stderr, "Missing embed_tokens.weight\n"); std::exit(1); }
  const uint16_t* emb_tbl = reinterpret_cast<const uint16_t*>(emb_s.tensor_view(*e_emb).data);

  auto tok_ids = st_to_i64(sr, "shifted_input_ids");
  const int32_t T = static_cast<int32_t>(tok_ids.size());  // 38
  std::vector<uint16_t> h_emb(size_t(T) * 2048);
  for (int t = 0; t < T; ++t) {
    std::memcpy(h_emb.data() + size_t(t) * 2048, emb_tbl + size_t(tok_ids[t]) * 2048, 2048 * 2);
  }

  auto norm_e = upload_pack_tensor(pack, g0, "gpu0.bin", "mtp.pre_fc_norm_embedding.weight", 0);
  auto norm_h = upload_pack_tensor(pack, g0, "gpu0.bin", "mtp.pre_fc_norm_hidden.weight", 0);
  auto fc_e = upload_quant_linear(pack, w8, "dense_w8_gpu0.bin", "mtp.fc_embedding", 0);
  auto fc_h = upload_quant_linear(pack, w8, "dense_w8_gpu0.bin", "mtp.fc_hidden", 0);

  const auto* e_h39 = sr.find("h39_in_bf16");
  DevMem d_emb(size_t(T) * 2048 * 2), d_h39(size_t(T) * 8192 * 2), d_out(size_t(T) * 8192 * 2);
  DevMem ws(32ULL * 1024 * 1024, 0);
  d_emb.h2d(h_emb.data(), size_t(T) * 2048 * 2);
  d_h39.h2d(sr.tensor_data(*e_h39), size_t(T) * 8192 * 2);

  auto v_emb = TensorView::make_contiguous(d_emb.ptr, {T, 2048}, DType::BF16);
  auto v_h39 = TensorView::make_contiguous(d_h39.ptr, {T, 8192}, DType::BF16);
  auto v_out = TensorView::make_contiguous(d_out.ptr, {T, 8192}, DType::BF16);

  CHECK_OK(kernels::ops::mtp_input_fuse_bf16(
      v_emb, v_h39, norm_e.view, norm_h.view, fc_e.desc, fc_h.desc,
      v_out, 1e-6f, ws.ptr, ws.bytes, cs));
  CHECK_OK(strm.synchronize());

  assert_cos("MTP-0 Input Fusion (T=38) vs HF Golden",
             d_bf16_to_f32(d_out, size_t(T) * 8192),
             st_to_f32(sr, "mtp_fused_in_step0_bf16"), 0.999);
}

}  // namespace

int main() {
  const std::string pack_dir = "/data/models/Qwen4-35B-A3B-q4pack";
  const std::string golden_dir = "/data/cache/golden_refs/layer_golden";

  if (!std::filesystem::exists(pack_dir + "/manifest.json") ||
      !std::filesystem::exists(golden_dir + "/vision.safetensors")) {
    std::printf("[SKIP] Real Qwen4-35B-A3B .q4pack or golden_refs not present on this host.\n");
    return 0;
  }

  int ngpu = 0;
  CHECK_CUDA(cudaGetDeviceCount(&ngpu));
  if (ngpu < 2) {
    std::printf("[SKIP] Requires 2 GPUs for Dual-GPU TP/EP golden parity (found %d).\n", ngpu);
    return 0;
  }

  PackLoader pack;
  CHECK_OK(pack.open(pack_dir));

  comm::DualGpuComm comm;
  CHECK_OK(comm.init(0, 1, comm::CommTransport::PinnedHostWC));

  run_golden_vision(pack, golden_dir);
  run_golden_layer0(pack, golden_dir, comm);
  run_golden_layer1_ple(pack, golden_dir);
  run_golden_layer3_qsa(pack, golden_dir, comm);
  run_golden_mtp0(pack, golden_dir);

  comm.shutdown();
  std::printf("\nALL REAL-WEIGHT QWEN4-35B-A3B GOLDEN PARITY TESTS PASSED!\n");
  return 0;
}
