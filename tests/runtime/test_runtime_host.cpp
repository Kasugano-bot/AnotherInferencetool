#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "ait/config.h"
#include "ait/host.h"
#include "ait/json.h"
#include "ait/pack_format.h"
#include "ait/runtime.h"
#include "ait/telemetry.h"
#include "ait/tensor.h"
#include "kv_tier_ext.h"
#include "mrope_utils.h"
#include "telemetry_ext.h"
#include "tokenizer.h"

namespace ait::server {
int run_http_server(const RuntimeConfig& cfg,
                    runtime::ModelRunner& runner,
                    host::TelemetryCollector& telemetry);
}  // namespace ait::server

namespace {

#define CHECK(cond)                                                                           \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond << std::endl;       \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(u));
  return f;
}

inline uint16_t f32_to_fp16_simple(float f) {
  // Exact for small exact powers/integers (e.g. 1.0f -> 0x3C00, 2.0f -> 0x4000, 0.5f -> 0x3800)
  if (f == 1.0f) return 0x3C00;
  if (f == 2.0f) return 0x4000;
  if (f == 0.5f) return 0x3800;
  return 0x3C00;
}

inline int64_t euclid_mod_ref(int64_t a, int64_t b) {
  int64_t r = a % b;
  return (r < 0) ? (r + b) : r;
}

// ---------------------------------------------------------------------------
// 1. EngramTable: Exact Hash Formula + RAM FP8 + NVMe BF16 + Async Prefetch
// ---------------------------------------------------------------------------
void test_engram_ram_fp8_and_nvme_bf16() {
  const std::string dir = "/tmp/ait_test_engram_" + std::to_string(::getpid());
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  ait::ModelConfig mc;
  mc.ensure_default_layer_types();
  // Use a compact 1024-row table while verifying exact 16-head hash math + EOS reset!
  const uint64_t num_rows = 1024;
  mc.engram_num_rows = num_rows;
  // Set small prime vocab sizes summing to <= 1024 so every head indexes uniquely into [0..1023]
  const std::array<int64_t, 16> small_vocabs = {
      53, 59, 61, 67, 53, 59, 61, 67, 53, 59, 61, 67, 53, 59, 61, 67};
  int64_t off = 0;
  for (size_t h = 0; h < 16; ++h) {
    mc.engram_heads_vocab_sizes[h] = small_vocabs[h];
    mc.engram_heads_offsets[h] = off;
    off += small_vocabs[h];
  }

  // Build synthetic engram_fp8.bin: each row r filled with FP8_E4M3 0x38 (1.0) or 0x40 (2.0)
  // and per-row FP16 scale = 1.0 (even rows) or 2.0 (odd rows)
  {
    const size_t tbl_bytes = num_rows * 128;
    const size_t scl_bytes = num_rows * 2;
    std::vector<uint8_t> tbl(tbl_bytes);
    std::vector<uint16_t> scl(num_rows);
    for (uint64_t r = 0; r < num_rows; ++r) {
      // Encode (r % 4) cleanly in FP8 E4M3FN: 0x38=1.0, 0x3C=1.5, 0x40=2.0, 0x44=3.0
      static const uint8_t kFp8Vals[4] = {0x38, 0x3C, 0x40, 0x44};
      std::memset(tbl.data() + r * 128, kFp8Vals[r & 3], 128);
      scl[r] = f32_to_fp16_simple((r & 1) ? 2.0f : 1.0f);
    }

    ait::PackShardHeader hdr{};
    hdr.shard_kind = static_cast<uint32_t>(ait::ShardKind::EngramFp8);
    hdr.gpu_id = -1;
    hdr.alignment = ait::kPackPageAlignment;
    hdr.payload_offset = ait::kPackPageAlignment;
    hdr.payload_bytes = tbl_bytes + scl_bytes;
    hdr.total_file_bytes = hdr.payload_offset + hdr.payload_bytes;
    hdr.num_tensors = 2;
    ait::finalize_shard_header(hdr);

    std::ofstream ofs(dir + "/engram_fp8.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(tbl.data()), static_cast<std::streamsize>(tbl.size()));
    ofs.write(reinterpret_cast<const char*>(scl.data()), static_cast<std::streamsize>(scl_bytes));
  }

  // Build synthetic engram_bf16.bin (4096B aligned): each row r filled with BF16(float(r))
  {
    const size_t tbl_bytes = num_rows * 128 * 2;
    std::vector<uint16_t> bf16_tbl(num_rows * 128);
    for (uint64_t r = 0; r < num_rows; ++r) {
      const uint16_t v = f32_to_bf16(static_cast<float>(r + 1));
      for (size_t d = 0; d < 128; ++d) bf16_tbl[r * 128 + d] = v;
    }

    ait::PackShardHeader hdr{};
    hdr.shard_kind = static_cast<uint32_t>(ait::ShardKind::EngramBf16);
    hdr.gpu_id = -1;
    hdr.alignment = ait::kPackPageAlignment;
    hdr.payload_offset = ait::kPackPageAlignment;
    hdr.payload_bytes = tbl_bytes;
    hdr.total_file_bytes = hdr.payload_offset + hdr.payload_bytes;
    hdr.num_tensors = 1;
    ait::finalize_shard_header(hdr);

    std::ofstream ofs(dir + "/engram_bf16.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(bf16_tbl.data()),
              static_cast<std::streamsize>(tbl_bytes));
  }

  // Write manifest.json
  {
    std::ofstream ofs(dir + "/manifest.json");
    ofs << "{\n"
        << "  \"format_version\": 1,\n"
        << "  \"shards\": [\n"
        << "    {\"filename\": \"engram_fp8.bin\", \"kind\": \"engram_fp8\", \"gpu_id\": -1, \"file_bytes\": "
        << (4096 + num_rows * 130) << ", \"payload_bytes\": " << (num_rows * 130) << ", \"num_tensors\": 2},\n"
        << "    {\"filename\": \"engram_bf16.bin\", \"kind\": \"engram_bf16\", \"gpu_id\": -1, \"file_bytes\": "
        << (4096 + num_rows * 256) << ", \"payload_bytes\": " << (num_rows * 256) << ", \"num_tensors\": 1}\n"
        << "  ],\n"
        << "  \"tensors\": [\n"
        << "    {\"name\": \"engram.table\", \"shard\": \"engram_fp8.bin\", \"offset\": 4096, \"nbytes\": "
        << (num_rows * 128) << ", \"dtype\": \"FP8_E4M3\", \"shape\": [" << num_rows
        << ", 128], \"role\": \"engram_table\"},\n"
        << "    {\"name\": \"engram.scales\", \"shard\": \"engram_fp8.bin\", \"offset\": "
        << (4096 + num_rows * 128) << ", \"nbytes\": " << (num_rows * 2)
        << ", \"dtype\": \"FP16\", \"shape\": [" << num_rows << "], \"role\": \"engram_scales\"},\n"
        << "    {\"name\": \"engram.table_bf16\", \"shard\": \"engram_bf16.bin\", \"offset\": 4096, \"nbytes\": "
        << (num_rows * 256) << ", \"dtype\": \"BF16\", \"shape\": [" << num_rows
        << ", 128], \"role\": \"engram_table\"}\n"
        << "  ]\n"
        << "}\n";
  }

  ait::PackLoader pack;
  CHECK(pack.open(dir).is_ok());
  ait::PinnedHostPool pool;

  // Test sequence with an EOS reset in the middle: [10, 20, 248044 (EOS), 30, 40]
  // At pos=3 (tok=30): prev1=EOS -> shift1=EOS AND shift2=EOS (must NOT see tok=20!).
  const std::vector<int32_t> ctx = {10, 20, mc.eos_token_id, 30, 40};

  // Compute expected row for pos=3 (tok=30, prev1=EOS, prev2=EOS)
  const uint64_t m0 = static_cast<uint64_t>(mc.engram_layer_multipliers[0]);
  const uint64_t m1 = static_cast<uint64_t>(mc.engram_layer_multipliers[1]);
  const uint64_t m2 = static_cast<uint64_t>(mc.engram_layer_multipliers[2]);
  const int64_t mix2_p3 = static_cast<int64_t>((30ULL * m0) ^ (static_cast<uint64_t>(mc.eos_token_id) * m1));
  const int64_t mix3_p3 = static_cast<int64_t>(static_cast<uint64_t>(mix2_p3) ^
                                               (static_cast<uint64_t>(mc.eos_token_id) * m2));
  const uint64_t expected_row_h0 =
      static_cast<uint64_t>(euclid_mod_ref(mix2_p3, mc.engram_heads_vocab_sizes[0]) +
                            mc.engram_heads_offsets[0]);
  const uint64_t expected_row_h8 =
      static_cast<uint64_t>(euclid_mod_ref(mix3_p3, mc.engram_heads_vocab_sizes[8]) +
                            mc.engram_heads_offsets[8]);

  // Mode A: RAM FP8
  {
    ait::RuntimeConfig rt;
    rt.engram_mode = ait::EngramMode::RamFp8;
    ait::host::EngramTable table;
    CHECK(table.init(mc, rt, pack, pool).is_ok());

    std::vector<uint16_t> out(2 * 2048, 0);
    uint64_t ticket = table.prefetch_async(ctx.data(), static_cast<int32_t>(ctx.size()), 3, 2, out.data());
    CHECK(ticket > 0);
    CHECK(table.wait_ready(ticket).is_ok());

    static const float kVals[4] = {1.0f, 1.5f, 2.0f, 3.0f};
    const float exp_h0 = kVals[expected_row_h0 & 3] * ((expected_row_h0 & 1) ? 2.0f : 1.0f);
    const float exp_h8 = kVals[expected_row_h8 & 3] * ((expected_row_h8 & 1) ? 2.0f : 1.0f);
    CHECK(std::abs(bf16_to_f32(out[0]) - exp_h0) < 1e-2f);
    CHECK(std::abs(bf16_to_f32(out[8 * 128]) - exp_h8) < 1e-2f);
    CHECK(table.stats().total_lookups == 32);
    CHECK(table.stats().cache_hit_rate == 1.0);
    table.shutdown();
  }

  // Mode B: NVMe BF16 via IoUringReader + LRU cache hit on repeat lookup
  {
    ait::RuntimeConfig rt;
    rt.engram_mode = ait::EngramMode::NvmeBf16;
    rt.engram_ram_cache_bytes = 2ULL * 1024 * 1024;
    ait::host::EngramTable table;
    CHECK(table.init(mc, rt, pack, pool).is_ok());

    std::vector<uint16_t> out(2048, 0);
    uint64_t t1 = table.prefetch_async(ctx.data(), static_cast<int32_t>(ctx.size()), 3, 1, out.data());
    CHECK(table.wait_ready(t1).is_ok());
    CHECK(out[0] == f32_to_bf16(static_cast<float>(expected_row_h0 + 1)));
    CHECK(out[8 * 128] == f32_to_bf16(static_cast<float>(expected_row_h8 + 1)));
    const uint64_t nvme_reads_first = table.stats().nvme_reads;
    CHECK(nvme_reads_first > 0);

    // Second lookup of same position must be 100% RAM LRU cache hit (0 new NVMe reads)!
    uint64_t t2 = table.prefetch_async(ctx.data(), static_cast<int32_t>(ctx.size()), 3, 1, out.data());
    CHECK(table.wait_ready(t2).is_ok());
    CHECK(table.stats().nvme_reads == nvme_reads_first);
    CHECK(table.stats().ram_cache_hits >= 16);
    table.shutdown();
  }

  std::filesystem::remove_all(dir);
  std::cout << "[PASS] EngramTable (exact EOS-reset hash + RAM-FP8 + NVMe-BF16 LRU)\n";
}

// ---------------------------------------------------------------------------
// 2. KvTierManager: 11 QSA Layers + Hot/Cold Eviction + Block Table Patch
// ---------------------------------------------------------------------------
void test_kv_tier_manager() {
  ait::ModelConfig mc;
  mc.ensure_default_layer_types();
  ait::RuntimeConfig rt;
  rt.kv_mode = ait::KvMode::Fp8Tiered;
  rt.max_context = 4096;  // 1024 blocks for fast test
  rt.hot_kv_bytes_per_gpu = 11ULL * 32ULL * 2064ULL;  // 32 hot slots per layer across 11 layers (K/V + scales)

  ait::PinnedHostPool pool;
  ait::host::KvTierManager mgr;
  CHECK(mgr.init(mc, rt, pool).is_ok());
  // Verify cold Tier-1 RAM pools (K, V, K_scales, V_scales, h_block_table) are PRE-ALLOCATED in init()!
  CHECK(mgr.cold_ram_bytes() > 0);
  CHECK(!ait::host::kv_tier_has_evictions(mgr, 0, 0));

  // Archive 40 blocks (> 32 hot slots -> triggers LRU eviction) using REAL GPU DeviceArena!
  ait::DeviceArena gpu_arena;
  CHECK(gpu_arena.init(0, 4ULL * 1024 * 1024).is_ok());
  ait::CudaStream copy_stream;
  CHECK(copy_stream.create(0, false).is_ok());

  std::vector<uint8_t> h_k(40 * 1024, 0x5A);
  std::vector<uint8_t> h_v(40 * 1024, 0x3C);
  void* d_src_k = gpu_arena.alloc(h_k.size(), 256);
  void* d_src_v = gpu_arena.alloc(h_v.size(), 256);
  CHECK(d_src_k && d_src_v);
  CHECK(ait::cuda_memcpy_async(d_src_k, h_k.data(), h_k.size(), ait::MemorySpace::Device,
                               ait::MemorySpace::Host, copy_stream.native_handle())
            .is_ok());
  CHECK(ait::cuda_memcpy_async(d_src_v, h_v.data(), h_v.size(), ait::MemorySpace::Device,
                               ait::MemorySpace::Host, copy_stream.native_handle())
            .is_ok());

  CHECK(mgr.archive_blocks_async(0, 0, 0, 40, d_src_k, d_src_v, copy_stream.native_handle()).is_ok());
  CHECK(mgr.archive_blocks_async(0, 10, 0, 40, d_src_k, d_src_v, copy_stream.native_handle()).is_ok());
  CHECK(copy_stream.synchronize().is_ok());
  CHECK(ait::host::kv_tier_has_evictions(mgr, 0, 0));

  // Fetch cold blocks [0, 1, 2] back into hot GPU pool and verify real H2D DMA + block_table!
  std::vector<int32_t> h_bt(1024, -1);
  void* d_bt = gpu_arena.alloc(1024 * sizeof(int32_t), 256);
  void* d_hot_k = gpu_arena.alloc(32 * 1024, 256);
  void* d_hot_v = gpu_arena.alloc(32 * 1024, 256);
  void* d_hot_ks = gpu_arena.alloc(32 * 8, 256);
  void* d_hot_vs = gpu_arena.alloc(32 * 8, 256);
  CHECK(d_bt && d_hot_k && d_hot_v && d_hot_ks && d_hot_vs);
  CHECK(ait::cuda_memcpy_async(d_bt, h_bt.data(), 1024 * sizeof(int32_t), ait::MemorySpace::Device,
                               ait::MemorySpace::Host, copy_stream.native_handle())
            .is_ok());

  const int32_t misses[3] = {0, 1, 2};
  CHECK(mgr.resolve_and_fetch_misses(0, 0, misses, 3, static_cast<int32_t*>(d_bt), d_hot_k, d_hot_v,
                                     copy_stream.native_handle())
            .is_ok());
  std::vector<uint8_t> out_hot_k(32 * 1024, 0);
  std::vector<uint8_t> out_hot_v(32 * 1024, 0);
  CHECK(ait::cuda_memcpy_async(h_bt.data(), d_bt, 1024 * sizeof(int32_t), ait::MemorySpace::Host,
                               ait::MemorySpace::Device, copy_stream.native_handle())
            .is_ok());
  CHECK(ait::cuda_memcpy_async(out_hot_k.data(), d_hot_k, out_hot_k.size(), ait::MemorySpace::Host,
                               ait::MemorySpace::Device, copy_stream.native_handle())
            .is_ok());
  CHECK(ait::cuda_memcpy_async(out_hot_v.data(), d_hot_v, out_hot_v.size(), ait::MemorySpace::Host,
                               ait::MemorySpace::Device, copy_stream.native_handle())
            .is_ok());
  CHECK(copy_stream.synchronize().is_ok());

  CHECK(h_bt[0] >= 0 && h_bt[1] >= 0 && h_bt[2] >= 0);
  CHECK(out_hot_k[static_cast<size_t>(h_bt[0]) * 1024] == 0x5A);
  CHECK(out_hot_v[static_cast<size_t>(h_bt[0]) * 1024] == 0x3C);

  // Verify extended prepare_write_slots + archive_blocks_with_scales + cold restore of BOTH K/V AND k_scales/v_scales!
  mgr.reset_sequence(0);
  CHECK(!ait::host::kv_tier_has_evictions(mgr, 0, 1));
  std::fill(h_bt.begin(), h_bt.end(), -1);
  CHECK(ait::cuda_memcpy_async(d_bt, h_bt.data(), 1024 * sizeof(int32_t), ait::MemorySpace::Device,
                               ait::MemorySpace::Host, copy_stream.native_handle())
            .is_ok());

  for (int32_t blk = 0; blk < 40; ++blk) {
    std::vector<int32_t> slots;
    bool evicted = false;
    CHECK(ait::host::kv_tier_prepare_write_slots(mgr, 0, 1, blk, 1, false,
                                                 static_cast<int32_t*>(d_bt), d_hot_k, d_hot_v,
                                                 d_hot_ks, d_hot_vs, copy_stream.native_handle(),
                                                 slots, evicted)
              .is_ok());
    CHECK(slots.size() == 1 && slots[0] >= 0);
    std::vector<uint8_t> blk_k(1024, static_cast<uint8_t>(0x10 + blk));
    std::vector<uint8_t> blk_v(1024, static_cast<uint8_t>(0x80 + blk));
    uint16_t blk_ks[4] = {static_cast<uint16_t>(0x3C00 + blk), static_cast<uint16_t>(0x3C10 + blk),
                          static_cast<uint16_t>(0x3C20 + blk), static_cast<uint16_t>(0x3C30 + blk)};
    uint16_t blk_vs[4] = {static_cast<uint16_t>(0x4000 + blk), static_cast<uint16_t>(0x4010 + blk),
                          static_cast<uint16_t>(0x4020 + blk), static_cast<uint16_t>(0x4030 + blk)};
    CHECK(ait::cuda_memcpy_async(static_cast<uint8_t*>(d_hot_k) + static_cast<size_t>(slots[0]) * 1024,
                                 blk_k.data(), 1024, ait::MemorySpace::Device,
                                 ait::MemorySpace::Host, copy_stream.native_handle())
              .is_ok());
    CHECK(ait::cuda_memcpy_async(static_cast<uint8_t*>(d_hot_v) + static_cast<size_t>(slots[0]) * 1024,
                                 blk_v.data(), 1024, ait::MemorySpace::Device,
                                 ait::MemorySpace::Host, copy_stream.native_handle())
              .is_ok());
    CHECK(ait::cuda_memcpy_async(static_cast<uint8_t*>(d_hot_ks) + static_cast<size_t>(slots[0]) * 8,
                                 blk_ks, 8, ait::MemorySpace::Device, ait::MemorySpace::Host,
                                 copy_stream.native_handle())
              .is_ok());
    CHECK(ait::cuda_memcpy_async(static_cast<uint8_t*>(d_hot_vs) + static_cast<size_t>(slots[0]) * 8,
                                 blk_vs, 8, ait::MemorySpace::Device, ait::MemorySpace::Host,
                                 copy_stream.native_handle())
              .is_ok());
    CHECK(ait::host::kv_tier_archive_blocks_with_scales(mgr, 0, 1, blk, slots, d_hot_k, d_hot_v,
                                                        d_hot_ks, d_hot_vs,
                                                        copy_stream.native_handle())
              .is_ok());
  }
  CHECK(copy_stream.synchronize().is_ok());
  CHECK(ait::host::kv_tier_has_evictions(mgr, 0, 1));

  // Verify block 0 was evicted (-1 in d_bt), then fetch block 0 back and check BOTH data AND scales!
  CHECK(ait::cuda_memcpy_async(h_bt.data(), d_bt, 64 * sizeof(int32_t), ait::MemorySpace::Host,
                               ait::MemorySpace::Device, copy_stream.native_handle())
            .is_ok());
  CHECK(copy_stream.synchronize().is_ok());
  CHECK(h_bt[0] == -1);
  const int32_t miss0[1] = {0};
  const int32_t prot[1] = {39};
  CHECK(ait::host::kv_tier_resolve_misses_with_scales(mgr, 0, 1, miss0, 1, prot, 1,
                                                      static_cast<int32_t*>(d_bt), d_hot_k, d_hot_v,
                                                      d_hot_ks, d_hot_vs,
                                                      copy_stream.native_handle())
            .is_ok());
  std::vector<uint16_t> out_ks(32 * 4, 0), out_vs(32 * 4, 0);
  CHECK(ait::cuda_memcpy_async(h_bt.data(), d_bt, 64 * sizeof(int32_t), ait::MemorySpace::Host,
                               ait::MemorySpace::Device, copy_stream.native_handle())
            .is_ok());
  CHECK(ait::cuda_memcpy_async(out_hot_k.data(), d_hot_k, out_hot_k.size(), ait::MemorySpace::Host,
                               ait::MemorySpace::Device, copy_stream.native_handle())
            .is_ok());
  CHECK(ait::cuda_memcpy_async(out_ks.data(), d_hot_ks, out_ks.size() * 2, ait::MemorySpace::Host,
                               ait::MemorySpace::Device, copy_stream.native_handle())
            .is_ok());
  CHECK(ait::cuda_memcpy_async(out_vs.data(), d_hot_vs, out_vs.size() * 2, ait::MemorySpace::Host,
                               ait::MemorySpace::Device, copy_stream.native_handle())
            .is_ok());
  CHECK(copy_stream.synchronize().is_ok());
  CHECK(h_bt[0] >= 0 && h_bt[39] >= 0);  // Block 0 restored AND protected block 39 NOT evicted!
  CHECK(out_hot_k[static_cast<size_t>(h_bt[0]) * 1024] == 0x10);
  CHECK(out_ks[static_cast<size_t>(h_bt[0]) * 4 + 0] == 0x3C00);
  CHECK(out_ks[static_cast<size_t>(h_bt[0]) * 4 + 3] == 0x3C30);
  CHECK(out_vs[static_cast<size_t>(h_bt[0]) * 4 + 0] == 0x4000);
  CHECK(out_vs[static_cast<size_t>(h_bt[0]) * 4 + 3] == 0x4030);

  const auto st = mgr.stats();
  CHECK(st.cold_fetches >= 4);
  CHECK(st.evictions >= 16);
  CHECK(st.hot_hit_rate > 0.9);
  mgr.shutdown();
  copy_stream.destroy();
  gpu_arena.release();
  std::cout << "[PASS] KvTierManager (pre-alloc + 11 QSA layers + K/V & scales cold restore)\n";
}

// ---------------------------------------------------------------------------
// 3. RadixPrefixCache: Trie Prefix Splitting + L1 Eviction -> L2 NVMe Recovery
// ---------------------------------------------------------------------------
void test_radix_prefix_cache() {
  const std::string dir = "/tmp/ait_test_radix_" + std::to_string(::getpid());
  std::filesystem::remove_all(dir);

  ait::ModelConfig mc;
  ait::RuntimeConfig rt;
  rt.radix_nvme_dir = dir;
  rt.radix_ram_bytes = 2048;  // Tiny L1 budget to force L1 -> L2 NVMe eviction!
  rt.radix_nvme_max_bytes = 64ULL * 1024 * 1024;

  std::vector<int32_t> p1 = {100, 200, 300, 400, 500};
  std::vector<int32_t> p2 = {100, 200, 300, 999, 888};
  std::vector<uint8_t> dn1(1500, 0x11), qsa1(200, 0x22);
  std::vector<uint8_t> dn2(1500, 0x33), qsa2(200, 0x44);

  {
    ait::host::RadixPrefixCache cache;
    CHECK(cache.init(mc, rt).is_ok());
    CHECK(cache.insert_snapshot(p1.data(), static_cast<int32_t>(p1.size()), dn1.data(), dn1.size(),
                                qsa1.data(), qsa1.size())
              .is_ok());
    // Wait briefly so async NVMe flusher writes snap 1 before eviction
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    // Inserting p2 exceeds 2048B L1 budget -> evicts p1 from L1 RAM to L2 NVMe!
    CHECK(cache.insert_snapshot(p2.data(), static_cast<int32_t>(p2.size()), dn2.data(), dn2.size(),
                                qsa2.data(), qsa2.size())
              .is_ok());
    std::this_thread::sleep_for(std::chrono::milliseconds(80));

    // Query p1 + extra tokens -> must match p1 from L2 NVMe!
    std::vector<int32_t> q1 = {100, 200, 300, 400, 500, 600, 700};
    auto m1 = cache.lookup(q1.data(), static_cast<int32_t>(q1.size()));
    CHECK(m1.snapshot_id != 0 && m1.matched_tokens == 5 && m1.from_nvme);

    std::vector<uint8_t> out_dn(1500, 0), out_qsa(200, 0);
    CHECK(cache.restore_snapshot(m1.snapshot_id, out_dn.data(), out_dn.size(), out_qsa.data(),
                                 out_qsa.size())
              .is_ok());
    CHECK(out_dn == dn1 && out_qsa == qsa1);
    cache.shutdown();
  }

  // Restart recovery: brand new RadixPrefixCache instance must reload snapshots from NVMe dir!
  {
    ait::host::RadixPrefixCache recovered;
    CHECK(recovered.init(mc, rt).is_ok());
    auto m2 = recovered.lookup(p2.data(), static_cast<int32_t>(p2.size()));
    CHECK(m2.snapshot_id != 0 && m2.matched_tokens == 5 && m2.from_nvme);
    std::vector<uint8_t> out_dn(1500, 0), out_qsa(200, 0);
    CHECK(recovered.restore_snapshot(m2.snapshot_id, out_dn.data(), out_dn.size(), out_qsa.data(),
                                     out_qsa.size())
              .is_ok());
    CHECK(out_dn == dn2 && out_qsa == qsa2);
    recovered.shutdown();
  }

  // Verify exact-repeat single-turn (`prompt_len - 1` snapshot) + multi-turn + legacy edge-split!
  {
    ait::RuntimeConfig rt_exact = rt;
    rt_exact.radix_ram_bytes = 64ULL * 1024 * 1024;
    ait::host::RadixPrefixCache cache;
    CHECK(cache.init(mc, rt_exact).is_ok());

    std::vector<int32_t> prompt(300);
    for (int32_t i = 0; i < 300; ++i) prompt[static_cast<size_t>(i)] = 1000 + i;
    std::vector<uint8_t> dn_snap(512, 0x55), qsa_snap(128, 0x66);

    // 1. Insert snapshot at `prompt_len - 1` (exact ModelRunner::generate() behavior)
    const int32_t snap_len = static_cast<int32_t>(prompt.size()) - 1;
    CHECK(cache.insert_snapshot(prompt.data(), snap_len, dn_snap.data(), dn_snap.size(),
                                qsa_snap.data(), qsa_snap.size())
              .is_ok());

    // 2. Identical single-turn retry: lookup(prompt, prompt_len - 1) MUST hit `prompt_len - 1`!
    auto m_repeat = cache.lookup(prompt.data(), static_cast<int32_t>(prompt.size()) - 1);
    CHECK(m_repeat.snapshot_id != 0 && m_repeat.matched_tokens == snap_len);
    std::vector<uint8_t> out_dn(512, 0), out_qsa(128, 0);
    CHECK(cache.restore_snapshot(m_repeat.snapshot_id, out_dn.data(), out_dn.size(),
                                 out_qsa.data(), out_qsa.size())
              .is_ok());
    CHECK(out_dn == dn_snap && out_qsa == qsa_snap);

    // 3. Multi-turn follow-up sharing the same prompt prefix ALSO hits `prompt_len - 1`!
    std::vector<int32_t> follow = prompt;
    follow.push_back(9001);
    follow.push_back(9002);
    auto m_follow = cache.lookup(follow.data(), static_cast<int32_t>(follow.size()) - 1);
    CHECK(m_follow.snapshot_id == m_repeat.snapshot_id && m_follow.matched_tokens == snap_len);

    // 4. Legacy longer snapshot edge (`len = 300`) split cleanly when inserting `len = 299`!
    std::vector<int32_t> legacy(300);
    for (int32_t i = 0; i < 300; ++i) legacy[static_cast<size_t>(i)] = 5000 + i;
    std::vector<uint8_t> dn_leg(512, 0x77), qsa_leg(128, 0x88);
    CHECK(cache.insert_snapshot(legacy.data(), 300, dn_leg.data(), dn_leg.size(),
                                qsa_leg.data(), qsa_leg.size())
              .is_ok());
    // Before inserting 299, exact-repeat lookup(legacy, 299) misses:
    CHECK(cache.lookup(legacy.data(), 299).matched_tokens == 0);
    // After inserting 299 (splits existing 300-edge cleanly), BOTH 299 exact-repeat AND 300 follow-up hit!
    CHECK(cache.insert_snapshot(legacy.data(), 299, dn_snap.data(), dn_snap.size(),
                                qsa_snap.data(), qsa_snap.size())
              .is_ok());
    auto m_leg_rep = cache.lookup(legacy.data(), 299);
    CHECK(m_leg_rep.snapshot_id != 0 && m_leg_rep.matched_tokens == 299);
    std::vector<int32_t> leg_follow = legacy;
    leg_follow.push_back(9999);
    auto m_leg_ext = cache.lookup(leg_follow.data(), 300);
    CHECK(m_leg_ext.snapshot_id != 0 && m_leg_ext.matched_tokens == 300);
    cache.shutdown();
  }

  std::filesystem::remove_all(dir);
  std::cout << "[PASS] RadixPrefixCache (trie split + exact-repeat P-1 + L1->L2 NVMe eviction + recovery)\n";
}

// ---------------------------------------------------------------------------
// 4. VisionPreprocessor + Exact 3D mRoPE Position IDs
// ---------------------------------------------------------------------------
void test_vision_preproc_and_mrope() {
  ait::ModelConfig mc;
  mc.ensure_default_layer_types();
  ait::PinnedHostPool pool;
  ait::host::VisionPreprocessor vp;
  CHECK(vp.init(mc.vision, pool).is_ok());

  // Build synthetic 64x64 P6 PPM image
  const std::string hdr = "P6\n64 64\n255\n";
  ait::host::MediaInput img;
  img.kind = ait::host::MediaInput::Kind::ImageBytes;
  img.raw_bytes.assign(hdr.begin(), hdr.end());
  img.raw_bytes.resize(hdr.size() + 64 * 64 * 3, 255);  // Pure white -> normalized +1.0!

  ait::host::PreparedVisionBatch batch;
  CHECK(vp.preprocess({img}, batch).is_ok());
  CHECK(batch.grid_thw.size() == 3);
  CHECK(batch.grid_thw[0] == 1);
  // 64x64 has 4096 pixels < min_pixels 65536 -> smart_resize scales up to 256x256 (grid 16x16)!
  CHECK(batch.grid_thw[1] == 16 && batch.grid_thw[2] == 16);
  CHECK(batch.total_llm_visual_tokens == 64);  // (1*16*16)/4
  CHECK(batch.patches_bf16.shape[0] == 256 && batch.patches_bf16.shape[1] == 1536);
  // Verify white pixel normalization: (255/255 - 0.5) / 0.5 == +1.0
  CHECK(std::abs(bf16_to_f32(batch.patches_bf16.as<uint16_t>()[0]) - 1.0f) < 1e-2f);

  // Verify 3D mRoPE position IDs: 2 text + 4 image pads (grid 1,4,4 -> 2x2 merged) + 2 text
  std::vector<int32_t> ids = {10, 11, mc.image_token_id, mc.image_token_id, mc.image_token_id,
                              mc.image_token_id, 12, 13};
  std::vector<int32_t> img_grid = {1, 4, 4};
  std::vector<int32_t> pos3;
  int32_t delta = 0;
  ait::host::compute_mrope_position_ids(ids, img_grid, {}, mc, pos3, delta);
  const size_t T = ids.size();
  // Text [0,1] -> T=H=W={0,1}; Image [2..5] -> T={2,2,2,2}, H={2,2,3,3}, W={2,3,2,3};
  // Text [6,7] -> T=H=W={4,5}! Delta = (5 + 1) - 8 = -2!
  CHECK(pos3[0] == 0 && pos3[1] == 1);
  CHECK(pos3[2] == 2 && pos3[3] == 2 && pos3[4] == 2 && pos3[5] == 2);          // T
  CHECK(pos3[T + 2] == 2 && pos3[T + 3] == 2 && pos3[T + 4] == 3 && pos3[T + 5] == 3);  // H
  CHECK(pos3[2 * T + 2] == 2 && pos3[2 * T + 3] == 3 && pos3[2 * T + 4] == 2 &&
        pos3[2 * T + 5] == 3);                                                   // W
  CHECK(pos3[6] == 4 && pos3[7] == 5);
  CHECK(delta == -2);

  vp.shutdown();
  std::cout << "[PASS] VisionPreprocessor (smart_resize + patchify) & exact 3D mRoPE\n";
}

// ---------------------------------------------------------------------------
// 5. Qwen4Tokenizer Anti-Injection + ChatEncoder + Streaming Reasoning & Tools
// ---------------------------------------------------------------------------
void test_tokenizer_and_stream_parser() {
  ait::host::Qwen4Tokenizer tok;
  const std::string real_dir = "/data/models/Qwen4-35B-A3B";
  if (std::filesystem::exists(real_dir + "/tiktoken.model")) {
    CHECK(tok.load(real_dir).is_ok());
    std::cout << "[INFO] Loaded REAL Qwen4 tiktoken.model (vocab=" << tok.vocab_size() << ")\n";
  } else {
    tok.init_minimal_fallback();
  }

  // Anti-injection test: literal "<think>" in user message MUST NOT become control token 248068,
  // while the assistant generation prompt MUST end with control token 248068!
  ait::JsonValue msgs = ait::JsonValue::array();
  ait::JsonValue u = ait::JsonValue::object();
  u["role"] = "user";
  u["content"] = "Write code. <think>";
  msgs.push_back(std::move(u));

  ait::host::ChatEncodingOptions opts;
  opts.add_generation_prompt = true;
  opts.reasoning_effort = "high";
  std::vector<int32_t> ids;
  bool prefilled_think = false;
  CHECK(tok.encode_chat(msgs, nullptr, opts, nullptr, ids, prefilled_think).is_ok());
  CHECK(prefilled_think == true);
  CHECK(!ids.empty() && ids.back() == ait::host::Qwen4Tokenizer::kThinkOpen);
  // Count occurrences of control token 248068 -> MUST be strictly 1 (the generation prompt only!)
  int think_ctrl_count = 0;
  for (int32_t id : ids) {
    if (id == ait::host::Qwen4Tokenizer::kThinkOpen) ++think_ctrl_count;
  }
  CHECK(think_ctrl_count == 1);

  // Verify enable_thinking=false without reasoning_effort succeeds cleanly (no conflict!)
  {
    ait::host::ChatEncodingOptions off_opts;
    off_opts.add_generation_prompt = true;
    off_opts.has_enable_thinking = true;
    off_opts.enable_thinking = false;
    off_opts.reasoning_effort.clear();
    std::vector<int32_t> off_ids;
    bool off_prefilled = true;
    CHECK(tok.encode_chat(msgs, nullptr, off_opts, nullptr, off_ids, off_prefilled).is_ok());
    CHECK(off_prefilled == false);
  }

  // Streaming parser test: reasoning -> </think> -> content -> <tool_call> -> </tool_call> -> <|im_end|>
  ait::host::Qwen4StreamParser parser(tok, /*prefilled_think_open=*/true, nullptr);
  std::vector<int32_t> gen_stream;
  auto append_seg = [&](const std::string& s, bool allow_sp) {
    auto v = tok.tokenize_segment(s, allow_sp);
    gen_stream.insert(gen_stream.end(), v.begin(), v.end());
  };
  append_seg("Let me think carefully.", false);
  append_seg("</think>", true);
  append_seg("Calling weather tool now.", false);
  append_seg("<tool_call>\n", true);
  append_seg("<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n", false);
  append_seg("</tool_call>", true);
  append_seg("<|im_end|>", true);

  std::string streamed_reasoning, streamed_content;
  std::vector<ait::host::ParsedToolCall> streamed_tcs;
  for (int32_t id : gen_stream) {
    auto d = parser.push_token(id);
    streamed_reasoning += d.reasoning_delta;
    streamed_content += d.content_delta;
    for (auto& tc : d.tool_calls) streamed_tcs.push_back(std::move(tc));
  }
  CHECK(streamed_reasoning == "Let me think carefully.");
  CHECK(streamed_content == "Calling weather tool now.");
  CHECK(streamed_tcs.size() == 1);
  CHECK(streamed_tcs[0].name == "get_weather");
  ait::JsonValue parsed_args;
  std::string err;
  CHECK(ait::parse_json(streamed_tcs[0].arguments_json, parsed_args, err));
  CHECK(parsed_args.find("city")->as_string() == "Tokyo");
  CHECK(parsed_args.find("days")->as_int() == 3);
  std::cout << "[PASS] Qwen4Tokenizer (anti-injection + ChatEncoder) & Qwen4StreamParser\n";
}

// ---------------------------------------------------------------------------
// 6. TelemetryCollector + MtpScheduler + HTTP/SSE Live Loopback Verification
// ---------------------------------------------------------------------------
std::string http_get_local(uint16_t port, const std::string& req_str) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  CHECK(fd >= 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  bool connected = false;
  for (int attempt = 0; attempt < 40; ++attempt) {
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
      connected = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  CHECK(connected);
  ssize_t sent = ::send(fd, req_str.data(), req_str.size(), 0);
  CHECK(sent == static_cast<ssize_t>(req_str.size()));
  std::string resp;
  char buf[4096];
  // Read first chunk(s) (with timeout for SSE)
  timeval tv{};
  tv.tv_sec = 2;
  tv.tv_usec = 0;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    resp.append(buf, static_cast<size_t>(n));
    if (req_str.find("/stream") != std::string::npos && resp.find("event: telemetry") != std::string::npos) {
      break;
    }
  }
  ::close(fd);
  return resp;
}

void test_telemetry_and_http_server() {
  ait::ModelConfig mc;
  mc.ensure_default_layer_types();
  ait::RuntimeConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = static_cast<uint16_t>(18080 + (::getpid() % 1000));
  cfg.max_context = 64;
  cfg.telemetry_interval_ms = 100;
  const std::string static_dir = "/tmp/ait_test_webui_" + std::to_string(::getpid());
  std::filesystem::remove_all(static_dir);
  std::filesystem::create_directories(static_dir);
  {
    std::ofstream ofs(static_dir + "/index.html");
    ofs << "<!doctype html><html><body>AIT-WEBUI-OK</body></html>";
  }
  cfg.webui_dist_dir = static_dir;

  ait::host::TelemetryCollector telemetry;
  CHECK(telemetry.start(mc, cfg).is_ok());

  ait::runtime::ModelRunner runner;
  CHECK(runner.init(cfg, &telemetry).is_ok());

  // Verify MtpScheduler accounting
  ait::runtime::MtpScheduler mtp;
  CHECK(mtp.init(mc, cfg).is_ok());
  CHECK(mtp.active_steps() == 3);
  mtp.record_acceptance(3, 2);
  mtp.record_acceptance(3, 3);
  CHECK(std::abs(mtp.acceptance_rate() - (5.0 / 6.0)) < 1e-6);
  CHECK(std::abs(mtp.avg_accepted_tokens() - 3.5) < 1e-6);

  // Spin up HTTP/SSE server in background thread
  std::thread srv_thread([&]() { ait::server::run_http_server(cfg, runner, telemetry); });

  // 1. GET /health
  {
    std::string r = http_get_local(cfg.port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("\"status\":\"ok\"") != std::string::npos);
  }
  // 2. GET /api/telemetry (verify canonical + extended hardware fields!)
  {
    std::string r = http_get_local(cfg.port, "GET /api/telemetry HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r.find("200 OK") != std::string::npos);
    const size_t pos = r.find("\r\n\r\n");
    CHECK(pos != std::string::npos);
    ait::JsonValue j;
    std::string err;
    CHECK(ait::parse_json(r.substr(pos + 4), j, err));
    CHECK(j.contains("engine") && j.contains("gpus") && j.contains("host") &&
          j.contains("inference") && j.contains("tiers"));
    CHECK(j.find("gpus")->as_array().size() == 2);
    CHECK(j.find("gpus")->as_array()[0].contains("pstate"));
    CHECK(j.find("host")->contains("cpu_threads_util_pct"));
    CHECK(j.find("host")->contains("nvme_temp_c"));
  }
  // 3. GET /api/telemetry/stream (SSE)
  {
    std::string r = http_get_local(
        cfg.port, "GET /api/telemetry/stream?interval_ms=100 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r.find("text/event-stream") != std::string::npos);
    CHECK(r.find("event: telemetry") != std::string::npos);
  }
  // 4. GET /v1/models
  {
    std::string r = http_get_local(cfg.port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("Qwen/Qwen4-35B-A3B") != std::string::npos);
  }
  // 5. POST /api/config/profile (hot-switch to fidelity + fp8-tiered)
  {
    const std::string body = R"({"profile":"fidelity","kv_mode":"fp8-tiered","mtp_steps":3})";
    std::string req = "POST /api/config/profile HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    std::string r = http_get_local(cfg.port, req);
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("\"profile\":\"fidelity\"") != std::string::npos);
  }
  // 6. POST /api/benchmark (real microbench) + GET /api/benchmark/{run_id}
  {
    const std::string body = R"({"type":"microbench","prompt_len":256,"gen_len":16})";
    std::string req = "POST /api/benchmark HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    std::string r = http_get_local(cfg.port, req);
    CHECK(r.find("202 Accepted") != std::string::npos);
    const size_t pos = r.find("\r\n\r\n");
    ait::JsonValue ack;
    std::string err;
    CHECK(ait::parse_json(r.substr(pos + 4), ack, err));
    const std::string run_id = ack.find("run_id")->as_string();
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    std::string r2 = http_get_local(
        cfg.port, "GET /api/benchmark/" + run_id + " HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r2.find("200 OK") != std::string::npos);
    CHECK(r2.find("\"status\":\"completed\"") != std::string::npos);
  }
  // 7. Static WebUI serving + SPA fallback + directory traversal block
  {
    std::string r = http_get_local(cfg.port, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("AIT-WEBUI-OK") != std::string::npos);
    std::string r_spa =
        http_get_local(cfg.port, "GET /playground HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r_spa.find("200 OK") != std::string::npos);
    CHECK(r_spa.find("AIT-WEBUI-OK") != std::string::npos);
    std::string r_trav =
        http_get_local(cfg.port, "GET /../etc/passwd HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r_trav.find("404 Not Found") != std::string::npos);
  }
  // 8. POST /v1/chat/completions context length guard (`prompt_tokens >= max_context`) -> HTTP 400!
  {
    std::string long_msg;
    for (int i = 0; i < 120; ++i) long_msg += "overflowword" + std::to_string(i) + " ";
    for (bool stream_flag : {false, true}) {
      ait::JsonValue body = ait::JsonValue::object();
      body["model"] = "Qwen/Qwen4-35B-A3B";
      body["stream"] = stream_flag;
      body["max_tokens"] = 8;
      ait::JsonValue msgs = ait::JsonValue::array();
      ait::JsonValue u = ait::JsonValue::object();
      u["role"] = "user";
      u["content"] = long_msg;
      msgs.push_back(std::move(u));
      body["messages"] = std::move(msgs);
      const std::string body_str = body.dump();
      std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                        "Content-Type: application/json\r\nContent-Length: " +
                        std::to_string(body_str.size()) + "\r\n\r\n" + body_str;
      std::string r = http_get_local(cfg.port, req);
      CHECK(r.find("400 Bad Request") != std::string::npos);
      const size_t pos = r.find("\r\n\r\n");
      CHECK(pos != std::string::npos);
      ait::JsonValue ej;
      std::string perr;
      CHECK(ait::parse_json(r.substr(pos + 4), ej, perr));
      CHECK(ej.contains("error"));
      const auto* err_obj = ej.find("error");
      CHECK(err_obj && err_obj->contains("message") && err_obj->contains("type"));
      CHECK(err_obj->find("type")->as_string() == "invalid_request_error");
      CHECK(err_obj->find("message")->as_string().find("max_context") != std::string::npos);
    }
  }
  // 9. ModelRunner::generate() direct defense-in-depth guard (`prompt_tokens >= max_context`)
  {
    ait::runtime::GenerationRequest greq_eq;
    greq_eq.prompt_tokens.assign(cfg.max_context, 42);
    auto st_eq = runner.generate(greq_eq, {});
    CHECK(!st_eq);
    CHECK(st_eq.message.find("max_context") != std::string::npos);

    ait::runtime::GenerationRequest greq_over;
    greq_over.prompt_tokens.assign(cfg.max_context + 16, 42);
    auto st_over = runner.generate(greq_over, {});
    CHECK(!st_over);
    CHECK(st_over.message.find("max_context") != std::string::npos);
  }

  // Stop server cleanly via SIGINT
  ::kill(::getpid(), SIGINT);
  srv_thread.join();
  runner.shutdown();
  telemetry.stop();
  std::filesystem::remove_all(static_dir);
  std::cout << "[PASS] TelemetryCollector + MtpScheduler + HTTP/SSE Server endpoints\n";
}

}  // namespace

int main() {
  test_engram_ram_fp8_and_nvme_bf16();
  test_kv_tier_manager();
  test_radix_prefix_cache();
  test_vision_preproc_and_mrope();
  test_tokenizer_and_stream_parser();
  test_telemetry_and_http_server();
  std::cout << "[PASS] All @runtime-host unit & HTTP/SSE integration tests passed!\n";
  return 0;
}
