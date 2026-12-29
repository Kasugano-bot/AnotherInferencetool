#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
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
#include <unordered_set>
#include <vector>

#include "ait/config.h"
#include "ait/host.h"
#include "ait/json.h"
#include "ait/pack_format.h"
#include "ait/runtime.h"
#include "ait/telemetry.h"
#include "ait/tensor.h"
#include "engram_ext.h"
#include "kv_tier_ext.h"
#include "mrope_utils.h"
#include "paged_block_allocator.h"
#include "prefill_checkpoints.h"
#include "telemetry_ext.h"
#include "../runtime/frspec_vocab.h"
#include "../runtime/suffix_drafter.h"
#include "tokenizer.h"
#include "web_search.h"

#if defined(AIT_ENABLE_ZLIB) && AIT_ENABLE_ZLIB
#include <zlib.h>
#endif

#if defined(AIT_ENABLE_FFMPEG) && AIT_ENABLE_FFMPEG
#if __has_include(<jpeglib.h>)
#include <jpeglib.h>
#define AIT_TEST_HAS_LIBJPEG 1
#endif
#if __has_include(<png.h>)
#include <png.h>
#define AIT_TEST_HAS_LIBPNG 1
#endif
#endif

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

  // The last 16 unused rows exercise every E4M3FN encoding at eight
  // half-precision scales, including subnormal and negative values.
  constexpr uint16_t scale_bits[] = {0x3c01, 0x3803, 0xbc01, 0x7bff, 0x0001, 0x0000, 0x3555, 0x4240};
  constexpr float scales[] = {1025.f/1024, 1027.f/2048, -1025.f/1024, 65504.f,
                              0x1p-24f, 0.f, 1365.f/4096, 3.125f};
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

    for (int h = 0; h < 16; ++h) {
      const size_t row = num_rows - 16 + h;
      scl[row] = scale_bits[h / 2];
      for (int i = 0; i < 128; ++i) tbl[row * 128 + i] = static_cast<uint8_t>(h * 128 + i);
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

    // Batched B=4 RAM-FP8 lookup (sync + async) must match single-slot lookups bit-for-bit!
    const ait::host::EngramBatchedTokenWindow wins[4] = {
        {mc.eos_token_id, mc.eos_token_id, 10},  // slot 0: pos 0 of ctx
        {mc.eos_token_id, 10, 20},               // slot 1: pos 1 of ctx
        {20, mc.eos_token_id, 30},               // slot 2: pos 3 of ctx (EOS reset -> prev2=EOS!)
        {mc.eos_token_id, 30, 40},               // slot 3: pos 4 of ctx
    };
    std::vector<uint16_t> b_sync(4 * 2048, 0), b_async(4 * 2048, 0);
    CHECK(ait::host::engram_lookup_batched_sync(table, wins, 4, b_sync.data()).is_ok());
    const uint64_t bt =
        ait::host::engram_prefetch_batched_async(table, wins, 4, b_async.data());
    CHECK(bt > 0 && table.wait_ready(bt).is_ok());
    CHECK(b_sync == b_async);
    // Slot 2 matches out[0..2047] (pos 3), Slot 3 matches out[2048..4095] (pos 4)!
    for (size_t d = 0; d < 2048; ++d) {
      CHECK(b_sync[2 * 2048 + d] == out[d]);
      CHECK(b_sync[3 * 2048 + d] == out[2048 + d]);
    }

    // Compare uneven parallel partitions with an unsplit batch of exact
    // history windows. Include EOS on a boundary, a nonzero offset, tail
    // padding, and two independent tickets consumed in reverse order.
    constexpr int count = 1031;
    std::vector<int32_t> tokens(count);
    for (int i = 0; i < count; ++i) tokens[i] = i % 257 == 0 ? mc.eos_token_id : i * 197 % 238017;
    auto reference = [&](int start, int length) {
      auto token = [&](int i) { return i >= 0 && i < count ? tokens[i] : mc.eos_token_id; };
      std::vector<ait::host::EngramBatchedTokenWindow> windows(length);
      for (int i = 0; i < length; ++i) {
        const int pos = start + i;
        windows[i] = {token(pos - 2), token(pos - 1), token(pos)};
      }
      std::vector<uint16_t> result(length * 2048);
      CHECK(ait::host::engram_lookup_batched_sync(table, windows.data(), length, result.data()).is_ok());
      return result;
    };
    auto a = reference(0, count), b = reference(517, 517);
    std::vector<uint16_t> rows_a(a.size()), rows_b(b.size());
    const auto lookups = table.stats().total_lookups;
    const auto ta = table.prefetch_async(tokens.data(), count, 0, count, rows_a.data());
    const auto tb = table.prefetch_async(tokens.data(), count, 517, 517, rows_b.data());
    CHECK(ta != 0 && tb != 0 && ta != tb);
    CHECK(table.wait_ready(tb).is_ok() && table.wait_ready(ta).is_ok());
    CHECK(rows_a == a && rows_b == b);
    CHECK(table.stats().total_lookups == lookups + (count + 517) * 16);
    table.shutdown();

    auto fixed = mc;
    for (int h = 0; h < 16; ++h) {
      fixed.engram_heads_vocab_sizes[h] = 1;
      fixed.engram_heads_offsets[h] = num_rows - 16 + h;
    }
    CHECK(table.init(fixed, rt, pack, pool).is_ok());
    auto all_codes = table.prefetch_async(ctx.data(), ctx.size(), 0, 1, out.data());
    CHECK(all_codes && table.wait_ready(all_codes).is_ok());
    for (int i = 0; i < 2048; ++i) {
      const int m = i & 7, e = (i >> 3) & 15;
      float f = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(float(8 + m), e - 10);
      if (e == 15 && m == 7) f = 0.f;
      if (i & 128) f = -f;
      CHECK(out[i] == f32_to_bf16(f * scales[i / 256]));
    }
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

    // Batched B=4 NVMe-BF16 lookup (1 batched io_uring submit across all 4 slots!)
    const ait::host::EngramBatchedTokenWindow wins[4] = {
        {mc.eos_token_id, mc.eos_token_id, 10},
        {mc.eos_token_id, 10, 20},
        {20, mc.eos_token_id, 30},  // EOS reset -> matches `out`
        {mc.eos_token_id, 30, 40},
    };
    std::vector<uint16_t> b_nvme(4 * 2048, 0);
    const uint64_t bt =
        ait::host::engram_prefetch_batched_async(table, wins, 4, b_nvme.data());
    CHECK(bt > 0 && table.wait_ready(bt).is_ok());
    for (size_t d = 0; d < 2048; ++d) {
      CHECK(b_nvme[2 * 2048 + d] == out[d]);
    }
    std::vector<uint16_t> ref_p4(2048, 0);
    uint64_t t4 = table.prefetch_async(ctx.data(), static_cast<int32_t>(ctx.size()), 4, 1, ref_p4.data());
    CHECK(table.wait_ready(t4).is_ok());
    for (size_t d = 0; d < 2048; ++d) {
      CHECK(b_nvme[3 * 2048 + d] == ref_p4[d]);
    }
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
// 2b. SharedPagedBlockAllocator (Full 256K B=1, 4-Slot Dynamic Reuse & Queuing)
// ---------------------------------------------------------------------------
void test_shared_paged_block_allocator() {
  constexpr int32_t kTotalBlocks = 65536;  // 256K tokens / 4 tokens per block
  ait::host::SharedPagedBlockAllocator alloc;
  alloc.init(4, kTotalBlocks);
  CHECK(alloc.max_slots() == 4);
  CHECK(alloc.total_blocks() == kTotalBlocks);
  CHECK(alloc.free_blocks() == kTotalBlocks);
  CHECK(alloc.allocated_total() == 0);

  // 1. Single-slot B=1 can allocate ALL 65,536 blocks (full 256K) with identity mapping!
  CHECK(alloc.can_admit(kTotalBlocks, /*active_slots=*/0));
  CHECK(!alloc.can_admit(kTotalBlocks + 1, /*active_slots=*/0));
  int32_t first_new = -1, new_cnt = -1;
  CHECK(alloc.ensure_blocks(0, kTotalBlocks, first_new, new_cnt));
  CHECK(first_new == 0 && new_cnt == kTotalBlocks);
  CHECK(alloc.free_blocks() == 0 && alloc.allocated_total() == kTotalBlocks);
  CHECK(alloc.slot_blocks(0) == kTotalBlocks);
  CHECK(alloc.get_phys(0, 0) == 0);
  CHECK(alloc.get_phys(0, 1024) == 1024);
  CHECK(alloc.get_phys(0, kTotalBlocks - 1) == kTotalBlocks - 1);

  // Idempotent ensure_blocks + transactional rejection when pool exhausted
  CHECK(alloc.ensure_blocks(0, kTotalBlocks, first_new, new_cnt));
  CHECK(new_cnt == 0);
  CHECK(!alloc.ensure_blocks(1, 1, first_new, new_cnt));
  CHECK(alloc.slot_blocks(1) == 0 && alloc.free_blocks() == 0);

  // Free slot 0 -> all 65,536 blocks returned + O(1) defragmentation reset
  std::vector<int32_t> freed;
  alloc.free_slot(0, &freed);
  CHECK(static_cast<int32_t>(freed.size()) == kTotalBlocks);
  CHECK(alloc.free_blocks() == kTotalBlocks && alloc.allocated_total() == 0);
  CHECK(alloc.slot_blocks(0) == 0 && alloc.get_phys(0, 0) == -1);

  // 2. 4-slot concurrent alloc/free + non-contiguous physical reuse with zero duplicates
  CHECK(alloc.ensure_blocks(0, 100, first_new, new_cnt) && new_cnt == 100);
  CHECK(alloc.ensure_blocks(1, 200, first_new, new_cnt) && new_cnt == 200);
  CHECK(alloc.ensure_blocks(2, 150, first_new, new_cnt) && new_cnt == 150);
  CHECK(alloc.ensure_blocks(3, 250, first_new, new_cnt) && new_cnt == 250);
  CHECK(alloc.allocated_total() == 700 && alloc.free_blocks() == kTotalBlocks - 700);

  auto verify_all_unique = [&]() {
    std::unordered_set<int32_t> seen;
    int32_t total = 0;
    for (int32_t s = 0; s < 4; ++s) {
      for (int32_t lb = 0; lb < alloc.slot_blocks(s); ++lb) {
        const int32_t p = alloc.get_phys(s, lb);
        CHECK(p >= 0 && p < kTotalBlocks);
        CHECK(seen.insert(p).second);  // No duplicate physical block across active slots!
        ++total;
      }
    }
    CHECK(total == alloc.allocated_total());
  };
  verify_all_unique();

  // Free slots 1 and 2 (350 blocks recycled), then allocate 400 into slot 1 (350 recycled + 50 fresh)
  alloc.free_slot(1, &freed);
  CHECK(freed.size() == 200);
  alloc.free_slot(2, &freed);
  CHECK(freed.size() == 150);
  CHECK(alloc.allocated_total() == 350);

  CHECK(alloc.ensure_blocks(1, 400, first_new, new_cnt) && first_new == 0 && new_cnt == 400);
  CHECK(alloc.allocated_total() == 750);
  CHECK(alloc.get_phys(1, 0) == 300 && alloc.get_phys(1, 149) == 449);
  CHECK(alloc.get_phys(1, 150) == 100 && alloc.get_phys(1, 349) == 299);
  verify_all_unique();
  int32_t min_p = kTotalBlocks, max_p = -1;
  for (int32_t lb = 0; lb < 400; ++lb) {
    min_p = std::min(min_p, alloc.get_phys(1, lb));
    max_p = std::max(max_p, alloc.get_phys(1, lb));
  }
  CHECK(min_p < 700 && max_p >= 700);  // Verified non-contiguous reuse + fresh growth!

  // Grow slot 0 from 100 -> 130 without disturbing [0..99]
  const int32_t saved_s0_lb42 = alloc.get_phys(0, 42);
  CHECK(alloc.ensure_blocks(0, 130, first_new, new_cnt) && first_new == 100 && new_cnt == 30);
  CHECK(alloc.get_phys(0, 42) == saved_s0_lb42);
  verify_all_unique();

  // 3. Exhaustion & 64-block headroom queuing gate when peers are active
  const int32_t fill_s2 = alloc.free_blocks() - 100;  // Leave exactly 100 blocks free
  CHECK(alloc.ensure_blocks(2, fill_s2, first_new, new_cnt));
  CHECK(alloc.free_blocks() == 100);
  CHECK(alloc.can_admit(36, /*active_slots=*/3, /*headroom=*/64));   // 36 + 64 == 100 -> admit
  CHECK(!alloc.can_admit(37, /*active_slots=*/3, /*headroom=*/64));  // 37 + 64 > 100 -> queue!

  // Transactional failure leaves slot 3 and free_blocks untouched!
  const int32_t s3_before = alloc.slot_blocks(3);
  CHECK(!alloc.ensure_blocks(3, s3_before + 101, first_new, new_cnt));
  CHECK(alloc.slot_blocks(3) == s3_before && alloc.free_blocks() == 100);

  // Free all 4 slots -> O(1) defragmentation restores identity 0..7 for next B=1 run!
  for (int32_t s = 0; s < 4; ++s) alloc.free_slot(s);
  CHECK(alloc.allocated_total() == 0 && alloc.free_blocks() == kTotalBlocks);
  CHECK(alloc.ensure_blocks(2, 8, first_new, new_cnt));
  for (int32_t lb = 0; lb < 8; ++lb) CHECK(alloc.get_phys(2, lb) == lb);
  std::cout << "[PASS] SharedPagedBlockAllocator (256K B=1 + 4-slot reuse + headroom queuing)\n";
}

// ---------------------------------------------------------------------------
// 2c. Multi-Slot Paged KvTierManager (4 Concurrent Slots + Cross-Slot Pinning)
// ---------------------------------------------------------------------------
void test_kv_tier_manager_multislot() {
  constexpr int32_t kMaxSlots = 4;
  constexpr int32_t kMaxBlocks = 1024;
  constexpr int32_t kHotSlots = 32;

  ait::ModelConfig mc;
  mc.ensure_default_layer_types();
  ait::RuntimeConfig rt;
  rt.kv_mode = ait::KvMode::Fp8Tiered;
  rt.max_context = kMaxBlocks * 4;
  rt.max_batch_size = kMaxSlots;
  rt.hot_kv_bytes_per_gpu = 11ULL * static_cast<uint64_t>(kHotSlots) * 2064ULL;

  ait::PinnedHostPool pool;
  ait::host::KvTierManager mgr;
  CHECK(mgr.init(mc, rt, pool).is_ok());

  ait::DeviceArena gpu_arena;
  CHECK(gpu_arena.init(0, 4ULL * 1024 * 1024).is_ok());
  ait::CudaStream stream;
  CHECK(stream.create(0, false).is_ok());

  void* d_all_bt = gpu_arena.alloc(static_cast<size_t>(kMaxSlots * kMaxBlocks) * sizeof(int32_t), 256);
  void* d_hot_k = gpu_arena.alloc(static_cast<size_t>(kHotSlots) * 1024, 256);
  void* d_hot_v = gpu_arena.alloc(static_cast<size_t>(kHotSlots) * 1024, 256);
  void* d_hot_ks = gpu_arena.alloc(static_cast<size_t>(kHotSlots) * 8, 256);
  void* d_hot_vs = gpu_arena.alloc(static_cast<size_t>(kHotSlots) * 8, 256);
  CHECK(d_all_bt && d_hot_k && d_hot_v && d_hot_ks && d_hot_vs);

  std::vector<int32_t> h_all_bt(static_cast<size_t>(kMaxSlots * kMaxBlocks), -1);
  CHECK(ait::cuda_memcpy_async(d_all_bt, h_all_bt.data(), h_all_bt.size() * sizeof(int32_t),
                               ait::MemorySpace::Device, ait::MemorySpace::Host,
                               stream.native_handle())
            .is_ok());

  // Allocate fragmented physical IDs across 4 slots (16 + 10 + 10 + 10 = 46 > 32 hot slots!)
  ait::host::SharedPagedBlockAllocator alloc;
  alloc.init(kMaxSlots, kMaxBlocks);
  int32_t f0 = 0, c0 = 0;
  CHECK(alloc.ensure_blocks(0, 16, f0, c0));
  CHECK(alloc.ensure_blocks(1, 10, f0, c0));
  CHECK(alloc.ensure_blocks(2, 10, f0, c0));
  CHECK(alloc.ensure_blocks(3, 10, f0, c0));
  // Create fragmentation by freeing & reallocating slot 1
  alloc.free_slot(1);
  CHECK(alloc.ensure_blocks(1, 10, f0, c0));

  const int32_t counts[4] = {16, 10, 10, 10};
  for (int32_t s = 0; s < 4; ++s) {
    for (int32_t lb = 0; lb < counts[s]; ++lb) {
      const int32_t phys = alloc.get_phys(s, lb);
      ait::host::KvPagedBlockRef ref{s, lb, phys, false};
      std::vector<int32_t> hot_slots;
      bool evicted = false;
      CHECK(ait::host::kv_tier_prepare_write_slots_paged(
                mgr, 0, 0, &ref, 1, static_cast<int32_t*>(d_all_bt), kMaxBlocks, d_hot_k, d_hot_v,
                d_hot_ks, d_hot_vs, stream.native_handle(), hot_slots, evicted)
                .is_ok());
      CHECK(hot_slots.size() == 1 && hot_slots[0] >= 0);

      std::vector<uint8_t> bk(1024, static_cast<uint8_t>((phys * 7 + 3) & 0xFF));
      std::vector<uint8_t> bv(1024, static_cast<uint8_t>((phys * 11 + 5) & 0xFF));
      uint16_t bks[4] = {static_cast<uint16_t>(0x3C00 + phys), static_cast<uint16_t>(0x3C01 + phys),
                         static_cast<uint16_t>(0x3C02 + phys), static_cast<uint16_t>(0x3C03 + phys)};
      uint16_t bvs[4] = {static_cast<uint16_t>(0x4000 + phys), static_cast<uint16_t>(0x4001 + phys),
                         static_cast<uint16_t>(0x4002 + phys), static_cast<uint16_t>(0x4003 + phys)};
      CHECK(ait::cuda_memcpy_async(
                static_cast<uint8_t*>(d_hot_k) + static_cast<size_t>(hot_slots[0]) * 1024,
                bk.data(), 1024, ait::MemorySpace::Device, ait::MemorySpace::Host,
                stream.native_handle())
                .is_ok());
      CHECK(ait::cuda_memcpy_async(
                static_cast<uint8_t*>(d_hot_v) + static_cast<size_t>(hot_slots[0]) * 1024,
                bv.data(), 1024, ait::MemorySpace::Device, ait::MemorySpace::Host,
                stream.native_handle())
                .is_ok());
      CHECK(ait::cuda_memcpy_async(
                static_cast<uint8_t*>(d_hot_ks) + static_cast<size_t>(hot_slots[0]) * 8, bks, 8,
                ait::MemorySpace::Device, ait::MemorySpace::Host, stream.native_handle())
                .is_ok());
      CHECK(ait::cuda_memcpy_async(
                static_cast<uint8_t*>(d_hot_vs) + static_cast<size_t>(hot_slots[0]) * 8, bvs, 8,
                ait::MemorySpace::Device, ait::MemorySpace::Host, stream.native_handle())
                .is_ok());
      CHECK(ait::host::kv_tier_archive_blocks_paged(mgr, 0, 0, &phys, hot_slots.data(), 1, d_hot_k,
                                                    d_hot_v, d_hot_ks, d_hot_vs,
                                                    stream.native_handle())
                .is_ok());
    }
  }
  CHECK(stream.synchronize().is_ok());
  CHECK(ait::host::kv_tier_has_evictions(mgr, 0, 0));

  // Slot 0's earliest block (lb=0) must be cold (-1), while slots 1..3's recent blocks are hot!
  const int32_t s0_lb0_phys = alloc.get_phys(0, 0);
  CHECK(ait::host::kv_tier_get_hot_slot(mgr, 0, 0, s0_lb0_phys) == -1);

  // Four arrays from the same cold range must be ready together.
  // Keep the two resident tail blocks and all future writes out of it.
  {
    constexpr int cold = 14;
    constexpr size_t bytes = cold * 2064;
    auto* stage = static_cast<uint8_t*>(gpu_arena.alloc(bytes, 256));
    CHECK(stage != nullptr);
    ait::CudaStream copy;
    CHECK(copy.create(0, false).is_ok());
    ait::host::KvColdUvaView view;
    auto load = [&](int sid, int first, size_t capacity) {
      CHECK(ait::host::kv_tier_stage_cold_prefix(
                mgr, 0, 0, alloc.slot_table_data(sid), counts[sid], first, stage, capacity,
                copy.native_handle(), view).is_ok());
    };
    load(0, cold, bytes);
    CHECK(view.max_phys_blocks == cold && view.k_uva_ptr == stage);
    CHECK(view.v_uva_ptr == stage + cold * 1024);
    CHECK(view.k_scales_uva_ptr == stage + cold * 2048);
    CHECK(view.v_scales_uva_ptr == stage + cold * 2056);
    std::vector<uint8_t> data(bytes);
    CHECK(ait::cuda_memcpy_async(data.data(), stage, bytes, ait::MemorySpace::Host,
                                 ait::MemorySpace::Device, copy.native_handle()).is_ok());
    CHECK(copy.synchronize().is_ok());
    for (int i = 0; i < cold; ++i) {
      for (int j = 0; j < 1024; ++j) {
        CHECK(data[i * 1024 + j] == static_cast<uint8_t>(i * 7 + 3));
        CHECK(data[(i + cold) * 1024 + j] == static_cast<uint8_t>(i * 11 + 5));
      }
      for (int j = 0; j < 4; ++j) {
        uint16_t ks, vs;
        std::memcpy(&ks, data.data() + cold * 2048 + i * 8 + j * 2, 2);
        std::memcpy(&vs, data.data() + cold * 2056 + i * 8 + j * 2, 2);
        CHECK(ks == 0x3C00 + i + j && vs == 0x4000 + i + j);
      }
    }
    load(0, cold, bytes - 1);
    CHECK(!view.max_phys_blocks && !view.k_uva_ptr);
    load(0, cold - 1, bytes);
    CHECK(!view.max_phys_blocks);
    load(1, counts[1], bytes);
    CHECK(!view.max_phys_blocks);
  }

  // Collect ALL currently hot blocks of slots 1, 2, 3 as protected blocks (<= 30 < 32)
  std::vector<int32_t> protected_phys;
  for (int32_t s = 1; s < 4; ++s) {
    for (int32_t lb = 0; lb < counts[s]; ++lb) {
      const int32_t p = alloc.get_phys(s, lb);
      if (ait::host::kv_tier_get_hot_slot(mgr, 0, 0, p) >= 0) protected_phys.push_back(p);
    }
  }
  CHECK(protected_phys.size() == 30);

  // Resolve slot 0's cold miss (lb=0) -> MUST NOT evict ANY of slots 1..3's 30 protected blocks!
  ait::host::KvPagedBlockRef miss{0, 0, s0_lb0_phys, false};
  CHECK(ait::host::kv_tier_resolve_misses_paged(
            mgr, 0, 0, &miss, 1, protected_phys.data(), static_cast<int32_t>(protected_phys.size()),
            static_cast<int32_t*>(d_all_bt), kMaxBlocks, d_hot_k, d_hot_v, d_hot_ks, d_hot_vs,
            stream.native_handle())
            .is_ok());

  std::vector<uint8_t> out_k(static_cast<size_t>(kHotSlots) * 1024, 0);
  std::vector<uint8_t> out_v(static_cast<size_t>(kHotSlots) * 1024, 0);
  std::vector<uint16_t> out_ks(static_cast<size_t>(kHotSlots) * 4, 0);
  std::vector<uint16_t> out_vs(static_cast<size_t>(kHotSlots) * 4, 0);
  CHECK(ait::cuda_memcpy_async(h_all_bt.data(), d_all_bt, h_all_bt.size() * sizeof(int32_t),
                               ait::MemorySpace::Host, ait::MemorySpace::Device,
                               stream.native_handle())
            .is_ok());
  CHECK(ait::cuda_memcpy_async(out_k.data(), d_hot_k, out_k.size(), ait::MemorySpace::Host,
                               ait::MemorySpace::Device, stream.native_handle())
            .is_ok());
  CHECK(ait::cuda_memcpy_async(out_v.data(), d_hot_v, out_v.size(), ait::MemorySpace::Host,
                               ait::MemorySpace::Device, stream.native_handle())
            .is_ok());
  CHECK(ait::cuda_memcpy_async(out_ks.data(), d_hot_ks, out_ks.size() * 2, ait::MemorySpace::Host,
                               ait::MemorySpace::Device, stream.native_handle())
            .is_ok());
  CHECK(ait::cuda_memcpy_async(out_vs.data(), d_hot_vs, out_vs.size() * 2, ait::MemorySpace::Host,
                               ait::MemorySpace::Device, stream.native_handle())
            .is_ok());
  CHECK(stream.synchronize().is_ok());

  const int32_t restored_slot = h_all_bt[0];
  CHECK(restored_slot >= 0 && restored_slot < kHotSlots);
  CHECK(out_k[static_cast<size_t>(restored_slot) * 1024] ==
        static_cast<uint8_t>((s0_lb0_phys * 7 + 3) & 0xFF));
  CHECK(out_v[static_cast<size_t>(restored_slot) * 1024] ==
        static_cast<uint8_t>((s0_lb0_phys * 11 + 5) & 0xFF));
  CHECK(out_ks[static_cast<size_t>(restored_slot) * 4 + 3] ==
        static_cast<uint16_t>(0x3C03 + s0_lb0_phys));
  CHECK(out_vs[static_cast<size_t>(restored_slot) * 4 + 3] ==
        static_cast<uint16_t>(0x4003 + s0_lb0_phys));
  for (int32_t p : protected_phys) {
    CHECK(ait::host::kv_tier_get_hot_slot(mgr, 0, 0, p) >= 0);
  }

  // Releasing all 4 slots' physical blocks must reset evictions_this_seq -> false (re-enables CUDA Graphs!)
  for (int32_t s = 0; s < 4; ++s) {
    std::vector<int32_t> freed_phys;
    alloc.free_slot(s, &freed_phys);
    ait::host::kv_tier_release_phys_blocks(mgr, 0, 0, freed_phys.data(),
                                           static_cast<int32_t>(freed_phys.size()));
  }
  CHECK(!ait::host::kv_tier_has_evictions(mgr, 0, 0));

  // Both a fragmented release and a small, sequential release must leave
  // the next idle request with coalescible ascending transfers.
  for (int n : {17, 5, 32}) {
    std::vector<ait::host::KvPagedBlockRef> refs;
    std::vector<int32_t> ids, hot, lookup(n);
    for (int i = 0; i < n; ++i) {
      ids.push_back(i);
      refs.push_back({0, i, i, false});
    }
    bool evicted = false;
    CHECK(ait::host::kv_tier_prepare_write_slots_paged(
        mgr, 0, 0, refs.data(), n, static_cast<int32_t*>(d_all_bt), kMaxBlocks, d_hot_k,
        d_hot_v, d_hot_ks, d_hot_vs, stream.native_handle(), hot, evicted));
    CHECK(stream.synchronize() && !evicted && hot == ids);
    CHECK(ait::host::kv_tier_get_hot_slots(mgr, 0, 0, ids.data(), n, lookup.data()));
    CHECK(lookup == hot);
    ait::host::kv_tier_release_phys_blocks(mgr, 0, 0, ids.data(), n);
    CHECK(ait::host::kv_tier_get_hot_slots(mgr, 0, 0, ids.data(), n, lookup.data()));
    CHECK(lookup == std::vector<int32_t>(n, -1));
  }

  // Logical order can differ from both the physical archive and hot slot order.
  // Restore two contiguous runs and one isolated block, including scales.
  {
    constexpr int n = 5;
    int32_t ids[n] = {8, 9, 3, 12, 13};
    ait::host::KvPagedBlockRef refs[n];
    std::vector<uint8_t> k(n * 1024), v(n * 1024), ks(n * 8), vs(n * 8);
    for (int i = 0; i < n; ++i) {
      refs[i] = {0, i, ids[i], false};
      std::fill_n(k.data() + i * 1024, 1024, 7 + i);
      std::fill_n(v.data() + i * 1024, 1024, 21 + i);
      std::fill_n(ks.data() + i * 8, 8, 35 + i);
      std::fill_n(vs.data() + i * 8, 8, 49 + i);
    }
    std::vector<int32_t> hot;
    bool evicted = false;
    CHECK(ait::host::kv_tier_prepare_write_slots_paged(
        mgr, 0, 0, refs, n, static_cast<int32_t*>(d_all_bt), kMaxBlocks, d_hot_k, d_hot_v,
        d_hot_ks, d_hot_vs, stream.native_handle(), hot, evicted));
    CHECK(stream.synchronize() && !evicted);
    ait::host::KvSnapshotSlice slice{k.data(), v.data(), ks.data(), vs.data(), 1024, 8};
    auto restore = [&]() {
      return ait::host::kv_tier_restore_snapshot_paged(mgr, 0, 0, ids, hot.data(), n, slice,
          d_hot_k, d_hot_v, d_hot_ks, d_hot_vs, stream.native_handle());
    };
    std::swap(hot[1], hot[2]);
    CHECK(!restore());
    std::swap(hot[1], hot[2]);
    CHECK(restore());
    auto fetch = [&](const void* device, size_t stride) {
      std::vector<uint8_t> host(kHotSlots * stride);
      CHECK(ait::cuda_memcpy_async(host.data(), device, host.size(), ait::MemorySpace::Host,
                                   ait::MemorySpace::Device, stream.native_handle()));
      CHECK(stream.synchronize());
      return host;
    };
    const auto hk = fetch(d_hot_k, 1024), hv = fetch(d_hot_v, 1024);
    const auto hks = fetch(d_hot_ks, 8), hvs = fetch(d_hot_vs, 8);
    for (int i = 0; i < n; ++i) {
      uint8_t ck[1024], cv[1024], cks[8], cvs[8];
      CHECK(ait::host::kv_tier_copy_block_from_cold(mgr, 0, 0, ids[i], ck, cv, cks, cvs));
      CHECK(!std::memcmp(ck, k.data() + i * 1024, 1024) && !std::memcmp(ck, hk.data() + hot[i] * 1024, 1024));
      CHECK(!std::memcmp(cv, v.data() + i * 1024, 1024) && !std::memcmp(cv, hv.data() + hot[i] * 1024, 1024));
      CHECK(!std::memcmp(cks, ks.data() + i * 8, 8) && !std::memcmp(cks, hks.data() + hot[i] * 8, 8));
      CHECK(!std::memcmp(cvs, vs.data() + i * 8, 8) && !std::memcmp(cvs, hvs.data() + hot[i] * 8, 8));
    }
    ait::host::kv_tier_release_phys_blocks(mgr, 0, 0, ids, n);
  }

  // Verify bulk dirty-slice block-table DMA (>16 patches) + coalesced H2D + dual-GPU lock-free concurrency!
  {
    ait::DeviceArena gpu1_arena;
    ait::CudaStream stream1;
    int dev_cnt = 0;
    const bool has_gpu1 =
        (ait::cuda_get_device_count(dev_cnt).is_ok() && dev_cnt >= 2 &&
         gpu1_arena.init(1, 4ULL * 1024 * 1024).is_ok() && stream1.create(1, false).is_ok());

    auto run_gpu_stress = [&](int gpu_id, void* bt_dev, void* hk, void* hv, void* hks, void* hvs,
                              void* strm) {
      std::vector<ait::host::KvPagedBlockRef> wrefs;
      std::vector<int32_t> phys_ids;
      for (int32_t lb = 0; lb < 48; ++lb) {
        wrefs.push_back({0, lb, lb, false});
        phys_ids.push_back(lb);
      }
      std::vector<int32_t> hslots;
      bool ev = false;
      CHECK(ait::host::kv_tier_prepare_write_slots_paged(
                mgr, gpu_id, 2, wrefs.data(), static_cast<int32_t>(wrefs.size()),
                static_cast<int32_t*>(bt_dev), kMaxBlocks, hk, hv, hks, hvs, strm, hslots, ev)
                .is_ok());
      CHECK(ev);
      CHECK(ait::host::kv_tier_archive_blocks_paged(
                mgr, gpu_id, 2, phys_ids.data(), hslots.data(),
                static_cast<int32_t>(phys_ids.size()), hk, hv, hks, hvs, strm)
                .is_ok());
      // Trigger >16 cold misses in one call (exercises bulk dirty-slice DMA + coalesced copy!)
      std::vector<ait::host::KvPagedBlockRef> mrefs;
      for (int32_t lb = 0; lb < 20; ++lb) {
        if (ait::host::kv_tier_get_hot_slot(mgr, gpu_id, 2, lb) < 0) {
          mrefs.push_back({0, lb, lb, false});
        }
      }
      if (!mrefs.empty()) {
        CHECK(ait::host::kv_tier_resolve_misses_paged(
                  mgr, gpu_id, 2, mrefs.data(), static_cast<int32_t>(mrefs.size()), nullptr, 0,
                  static_cast<int32_t*>(bt_dev), kMaxBlocks, hk, hv, hks, hvs, strm, 4)
                  .is_ok());
      }
      ait::host::kv_tier_record_hot_hit(mgr, 4);
    };

    if (has_gpu1) {
      void* d_bt1 = gpu1_arena.alloc(static_cast<size_t>(kMaxSlots * kMaxBlocks) * sizeof(int32_t), 256);
      void* d_k1 = gpu1_arena.alloc(static_cast<size_t>(kHotSlots) * 1024, 256);
      void* d_v1 = gpu1_arena.alloc(static_cast<size_t>(kHotSlots) * 1024, 256);
      void* d_ks1 = gpu1_arena.alloc(static_cast<size_t>(kHotSlots) * 8, 256);
      void* d_vs1 = gpu1_arena.alloc(static_cast<size_t>(kHotSlots) * 8, 256);
      std::thread t0([&]() {
        ait::cuda_set_device(0);
        run_gpu_stress(0, d_all_bt, d_hot_k, d_hot_v, d_hot_ks, d_hot_vs, stream.native_handle());
        CHECK(stream.synchronize().is_ok());
      });
      std::thread t1([&]() {
        ait::cuda_set_device(1);
        run_gpu_stress(1, d_bt1, d_k1, d_v1, d_ks1, d_vs1, stream1.native_handle());
        CHECK(stream1.synchronize().is_ok());
      });
      t0.join();
      t1.join();
      ait::cuda_set_device(0);
      stream1.destroy();
      gpu1_arena.release();
    } else {
      run_gpu_stress(0, d_all_bt, d_hot_k, d_hot_v, d_hot_ks, d_hot_vs, stream.native_handle());
      CHECK(stream.synchronize().is_ok());
    }
  }

  mgr.shutdown();
  stream.destroy();
  gpu_arena.release();
  std::cout << "[PASS] KvTierManager multi-slot paged (4 slots + cross-slot protection + dual-GPU lock-free bulk DMA)\n";
}

// ---------------------------------------------------------------------------
// 3. RadixPrefixCache: Trie Prefix Splitting + L1 Eviction -> L2 NVMe Recovery
// ---------------------------------------------------------------------------
void test_prefill_checkpoints() {
  using ait::host::PrefillCheckpoints;
  auto check = [](int32_t n, uint32_t tile, int32_t hit,
                  std::vector<int32_t> targets, const std::vector<int32_t>& expected) {
    PrefillCheckpoints(n, tile).align(targets, hit);
    CHECK(targets == expected);
  };
  check(262080, 2048, 0, {94580}, {94208});       // tiered hot KV cap
  check(262080, 2048, 0, {262075}, {260096});     // fully resident KV
  check(2048, 2048, 0, {256, 2043}, {256, 2043});
  check(2049, 2048, 0, {300, 2044}, {});
  check(6147, 2048, 2048, {3199, 4097, 6142}, {4096});
  check(4096, 384, 0, {1023, 1152, 4091}, {768, 1152, 3840});

  // No collision with legacy keys, a different tile size, or a no-MTP key.
  std::unordered_set<uint32_t> keys;
  ait::RuntimeConfig cfg;
  for (auto p : {ait::Profile::Fidelity, ait::Profile::Speed}) {
    for (auto k : {ait::KvMode::Fp8Tiered, ait::KvMode::Fp4Vram,
                   ait::KvMode::Fp8Vram, ait::KvMode::Bf16Tiered,
                   ait::KvMode::Fwht4Vram, ait::KvMode::FwhtK4V3Vram}) {
      for (auto e : {ait::EngramMode::RamFp8, ait::EngramMode::NvmeBf16, ait::EngramMode::Disabled}) {
        cfg.profile = p;
        cfg.kv_mode = k;
        cfg.engram_mode = e;
        for (auto plan : {PrefillCheckpoints(1024, 2048), PrefillCheckpoints(4096, 2048),
                          PrefillCheckpoints(4096, 512), PrefillCheckpoints(262144, 262143)}) {
          const uint32_t mode = plan.mode_bits(cfg);
          CHECK(mode >= 0x40000000U && mode < 0x80000000U);
          CHECK(keys.insert(mode).second);
          CHECK(keys.insert(mode | 0x01000000U).second);
        }
      }
    }
  }
}

void test_idle_prompt() {
  using ait::host::IdlePrompt;
  IdlePrompt entry;
  entry.key = {-1, 10, 20, 30, 40, 50, 60};
  entry.tile_end = 4;
  CHECK(entry.match(entry.key, false) == 0);
  entry.logits = std::make_shared<std::vector<uint16_t>>(16);
  CHECK(entry.match(entry.key, false) == 6);
  CHECK(entry.match(entry.key, true) == 6);
  CHECK(entry.match({-1, 10, 20, 30, 40, 50, 99}, true) == 4);
  CHECK(entry.match({-1, 10, 20, 30, 40, 50}, true) == 4);
  CHECK(entry.match({-1, 10, 20, 30, 40, 50, 60, 70}, true) == 4);
  const std::vector<int32_t> extension{-1, 10, 20, 30, 40, 50, 60, 70};
  CHECK(entry.match(extension, false, 3) == 6);
  CHECK(entry.match(extension, true, 3) == 6);
  CHECK(entry.match(extension, true, 4) == 4);
  CHECK(entry.match({-2, 10, 20, 30, 40, 50, 60, 70}, true, 3) == 0);
  CHECK(entry.match({-1, 10, 20, 30, 40, 50, 61, 70}, true, 3) == 4);
  // Draft input is shifted by one. A changed token just after the tile
  // invalidates the draft state even though all main-model tokens match.
  CHECK(entry.match({-1, 10, 20, 30, 40, 99}, true) == 0);
  CHECK(entry.match({-1, 10, 20, 30, 40, 99}, false) == 4);
  CHECK(entry.match({-2, 10, 20, 30, 40, 50, 60}, false) == 0);
  CHECK(entry.match({-1, 10, 20, 31, 40, 50, 60}, false) == 0);
  CHECK(entry.match({-1, 10, 20, 30, 40}, false) == 0);
  CHECK(entry.match({}, true) == 0);
  entry.tile_end = 0;
  CHECK(entry.match({-1, 10, 20, 30, 40, 50, 99}, true) == 0);
  CHECK(IdlePrompt::immutable_blocks(131072, 0, 4) == 32767);
  CHECK(IdlePrompt::immutable_blocks(131073, 0, 4) == 32768);
  CHECK(IdlePrompt::immutable_blocks(131073, 131072, 4) == 32767);
  CHECK(IdlePrompt::immutable_blocks(131074, 131073, 4) == 32768);
  CHECK(IdlePrompt::immutable_blocks(260096, 260096, 4) == 65023);
  CHECK(IdlePrompt::immutable_blocks(262080, 262079, 4) == 65519);
  CHECK(IdlePrompt::immutable_blocks(0, 0, 4) == 0);
  CHECK(!entry.can_repair(1, 4));
  entry.snapshot_id = 17;
  entry.snapshot_length = 94208;
  CHECK(entry.can_repair(23551, 4));
  CHECK(!entry.can_repair(23552, 4));
  CHECK(!entry.can_repair(1, 0));
  entry.overwritten = 23552;
  CHECK(!entry.can_repair(1, 4));
}

void test_radix_retirement() {
  ait::RuntimeConfig rt;
  rt.radix_ram_target_pct = 0;
  rt.radix_ram_bytes = 16;
  rt.radix_nvme_max_bytes = 0;
  rt.radix_nvme_dir.clear();
  ait::host::RadixPrefixCache cache;
  CHECK(cache.init(ait::ModelConfig{}, rt));
  const std::vector<int32_t> a{1, 2}, b{1, 2, 3, 4}, c{1, 2, 3, 5}, d{9};
  auto put = [&](const std::vector<int32_t>& key, uint8_t value) {
    uint64_t id = 0;
    CHECK(cache.insert_snapshot(key.data(), static_cast<int32_t>(key.size()),
                                std::vector<uint8_t>(4, value), std::vector<uint8_t>(4, value), &id));
    CHECK(id != 0);
    return id;
  };
  auto get = [&](const std::vector<int32_t>& key) {
    return cache.lookup(key.data(), static_cast<int32_t>(key.size())).snapshot_id;
  };
  const auto root_id = put(a, 11);
  ait::host::RadixSnapshot retained;
  CHECK(cache.acquire_snapshot(root_id, 4, 4, retained));
  const auto b_id = put(b, 22);
  CHECK(get(c) == root_id && get(b) == b_id);
  const auto c_id = put(c, 33);
  CHECK(!get(a) && get(b) == b_id && get(c) == c_id);
  CHECK(cache.stats().snapshot_count == 2 && cache.stats().trie_nodes == 3);
  const auto d_id = put(d, 44);
  CHECK(!get(b) && get(c) == c_id && get(d) == d_id);
  CHECK(cache.stats().trie_nodes == 2);
  CHECK(retained.deltanet->front() == 11 && retained.qsa_kv->back() == 11);
  ait::host::RadixSnapshot gone;
  CHECK(!cache.acquire_snapshot(root_id, 4, 4, gone));
  for (int i = 0; i < 512; ++i) {
    const auto replacement = put(c, static_cast<uint8_t>(i));
    CHECK(get(c) == replacement);
    CHECK(cache.stats().snapshot_count == 2);
  }
  CHECK(cache.stats().trie_nodes == 1);
  const auto good = get(c);
  uint64_t rejected = good;
  CHECK(!cache.insert_snapshot(c.data(), 4, std::vector<uint8_t>(17), {}, &rejected));
  CHECK(!rejected && get(c) == good);
  for (int i = 0; i < 512; ++i) {
    const std::vector<int32_t> key{1, 2, 3, i + 100};
    const auto current = put(key, 55);
    CHECK(get(key) == current);
    CHECK(cache.stats().snapshot_count == 2 && cache.stats().trie_nodes == 3);
  }
  cache.shutdown();

  // Force disk-only inserts. One file fits. The second evicts the first,
  // including its branch in the trie. A failed write must retire its entry.
  rt.radix_nvme_dir = "/tmp/ait_test_retirement_" + std::to_string(::getpid());
  std::filesystem::remove_all(rt.radix_nvme_dir);
  rt.radix_ram_bytes = 0;
  rt.radix_nvme_max_bytes = 4 * 4096;
  CHECK(cache.init(ait::ModelConfig{}, rt));
  auto wait_until = [](auto predicate) {
    for (int i = 0; i < 500 && !predicate(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    CHECK(predicate());
  };
  put(b, 66);
  const auto disk_id = put(c, 77);
  wait_until([&] { return get(c) == disk_id; });
  CHECK(!get(b) && cache.stats().snapshot_count == 1 && cache.stats().trie_nodes == 1);
  CHECK(cache.stats().l2_nvme_bytes == rt.radix_nvme_max_bytes);
  CHECK(!cache.insert_snapshot(c.data(), 4, std::vector<uint8_t>(4097), {1}, &rejected));
  CHECK(!rejected && get(c) == disk_id);
  CHECK(cache.acquire_snapshot(disk_id, 4, 4, retained));
  CHECK(retained.deltanet->front() == 77 && retained.qsa_kv->back() == 77);
  std::filesystem::remove_all(rt.radix_nvme_dir);
  put(d, 88);
  wait_until([&] { return cache.stats().snapshot_count == 1; });
  CHECK(!get(d) && cache.stats().trie_nodes == 1);
  cache.shutdown();
  std::cout << "[PASS] Radix snapshot retirement, replacement, failed writes and trie pruning\n";
}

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
    const auto hot = cache.lookup(p1.data(), static_cast<int32_t>(p1.size()));
    ait::host::RadixSnapshot retained;
    CHECK(!cache.acquire_snapshot(hot.snapshot_id, dn1.size() - 1, qsa1.size(), retained));
    CHECK(!retained.deltanet && !retained.qsa_kv);
    CHECK(cache.acquire_snapshot(hot.snapshot_id, dn1.size(), qsa1.size(), retained).is_ok());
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
    CHECK(*retained.deltanet == dn1 && *retained.qsa_kv == qsa1);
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
    auto dn_owned = dn_snap, qsa_owned = qsa_snap;
    const auto* dn_addr = dn_owned.data();
    const auto* qsa_addr = qsa_owned.data();
    uint64_t inserted_id = 0;
    CHECK(cache.insert_snapshot(prompt.data(), snap_len, std::move(dn_owned), std::move(qsa_owned),
                                &inserted_id)
              .is_ok());

    // 2. Identical single-turn retry: lookup(prompt, prompt_len - 1) MUST hit `prompt_len - 1`!
    auto m_repeat = cache.lookup(prompt.data(), static_cast<int32_t>(prompt.size()) - 1);
    CHECK(m_repeat.snapshot_id != 0 && m_repeat.matched_tokens == snap_len);
    CHECK(m_repeat.snapshot_id == inserted_id);
    ait::host::RadixSnapshot view;
    CHECK(cache.acquire_snapshot(m_repeat.snapshot_id, dn_snap.size(), qsa_snap.size(), view));
    CHECK(view.deltanet->data() == dn_addr && view.qsa_kv->data() == qsa_addr);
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
// 4b. Vision Torture Regressions: smart_resize convergence, 8K 5-tile geometry,
//     stateless thread-safety, CMYK JPEG, EXIF 3/6/8, truncated JPEG rejection,
//     Adam7 PNG zero stderr warnings, w%16==8 sws_scale OOB, & RGBA WebP alpha.
// ---------------------------------------------------------------------------
void test_vision_formats_tiling_and_safety() {
  // 1. qwen4_smart_resize strict convergence under extreme aspect ratios & tight pixel caps
  {
    constexpr int32_t kFactor = 32;
    const std::pair<int32_t, int32_t> kShapes[] = {
        {100, 6000},  {6000, 100}, {1, 10000},   {10000, 1},  {16, 3200},
        {3200, 16},   {64, 64},    {2560, 1440}, {3840, 2160}, {7680, 4320},
    };
    const int64_t kCaps[] = {1024, 4096, 65536, 200000, 1048576, 2097152, 3145728};
    for (const auto& [h, w] : kShapes) {
      for (int64_t cap : kCaps) {
        const auto [rh, rw] = ait::host::qwen4_smart_resize(h, w, kFactor, 65536, cap);
        CHECK(rh >= kFactor && rw >= kFactor);
        CHECK(rh % kFactor == 0 && rw % kFactor == 0);
        const int64_t eff_cap = std::max<int64_t>(cap, static_cast<int64_t>(kFactor) * kFactor);
        CHECK(static_cast<int64_t>(rh) * static_cast<int64_t>(rw) <= eff_cap);
      }
    }
  }

  ait::ModelConfig mc;
  mc.ensure_default_layer_types();
  ait::PinnedHostPool pool;
  ait::host::VisionPreprocessor vp;
  CHECK(vp.init(mc.vision, pool).is_ok());

  auto make_ppm = [](int32_t w, int32_t h, uint8_t r, uint8_t g, uint8_t b) {
    const std::string hdr =
        "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<uint8_t> bytes(hdr.size() + static_cast<size_t>(w) * static_cast<size_t>(h) * 3ULL);
    std::memcpy(bytes.data(), hdr.data(), hdr.size());
    uint8_t* p = bytes.data() + hdr.size();
    const size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h);
    for (size_t i = 0; i < npix; ++i) {
      p[i * 3 + 0] = r;
      p[i * 3 + 1] = g;
      p[i * 3 + 2] = b;
    }
    return bytes;
  };

  // 2. 8K (7680x4320) 5-tile geometry + zero cudaHostAlloc + copy/move safety + concurrency
  {
    ait::host::MediaInput img8k;
    img8k.kind = ait::host::MediaInput::Kind::ImageBytes;
    img8k.raw_bytes = make_ppm(7680, 4320, 200, 100, 50);

    ait::host::PreparedVisionBatch b8k;
    CHECK(vp.preprocess({img8k}, b8k).is_ok());
    CHECK(pool.total_allocated_bytes() == 0);  // Zero cudaHostAlloc/free!
    CHECK(b8k.grid_thw.size() == 15);          // 1 overview + 4 quadrants
    CHECK(b8k.tile_labels.size() == 5);
    CHECK(b8k.tile_labels[0] == "[High-res image overview]");
    CHECK(b8k.tile_labels[1] == "[Top-left detail]");
    CHECK(b8k.tile_labels[2] == "[Top-right detail]");
    CHECK(b8k.tile_labels[3] == "[Bottom-left detail]");
    CHECK(b8k.tile_labels[4] == "[Bottom-right detail]");
    CHECK(b8k.cu_seqlens.size() == 6);
    CHECK(b8k.cu_seqlens[0] == 0);
    // Overview <= 4096 patches; every detail tile <= 8192 patches
    CHECK(b8k.grid_thw[1] * b8k.grid_thw[2] <= 4096);
    for (size_t t = 1; t < 5; ++t) {
      CHECK(b8k.grid_thw[t * 3] == 1);
      CHECK(b8k.grid_thw[t * 3 + 1] * b8k.grid_thw[t * 3 + 2] <= 8192);
    }
    CHECK(b8k.total_llm_visual_tokens == b8k.cu_seqlens.back() / 4);
    CHECK(b8k.patches_bf16.mem_space == ait::MemorySpace::Host);
    CHECK(b8k.patches_bf16.data == b8k.patches_bf16_owned.data());

    // Copy & move semantics preserve valid self-owned TensorView pointer
    ait::host::PreparedVisionBatch b_copy = b8k;
    CHECK(b_copy.patches_bf16.data == b_copy.patches_bf16_owned.data());
    CHECK(b_copy.patches_bf16.data != b8k.patches_bf16_owned.data());
    ait::host::PreparedVisionBatch b_move = std::move(b_copy);
    CHECK(b_move.patches_bf16.data == b_move.patches_bf16_owned.data());
  }

  // 3. Concurrent stateless thread-safe VisionPreprocessor::preprocess() across 4 threads
  {
    const uint8_t kColors[4][3] = {{255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {255, 255, 255}};
    std::vector<std::thread> workers;
    std::atomic<int> passed{0};
    for (int i = 0; i < 4; ++i) {
      workers.emplace_back([&, i]() {
        ait::host::MediaInput mi;
        mi.kind = ait::host::MediaInput::Kind::ImageBytes;
        mi.raw_bytes = make_ppm(256, 256, kColors[i][0], kColors[i][1], kColors[i][2]);
        ait::host::PreparedVisionBatch out;
        if (!vp.preprocess({mi}, out).is_ok() || out.patches_bf16.empty()) return;
        const uint16_t* p = out.patches_bf16.as<uint16_t>();
        const float r = bf16_to_f32(p[0]);
        const float g = bf16_to_f32(p[512]);
        const float b = bf16_to_f32(p[1024]);
        const float er = (kColors[i][0] > 128) ? 1.0f : -1.0f;
        const float eg = (kColors[i][1] > 128) ? 1.0f : -1.0f;
        const float eb = (kColors[i][2] > 128) ? 1.0f : -1.0f;
        if (std::abs(r - er) < 0.1f && std::abs(g - eg) < 0.1f && std::abs(b - eb) < 0.1f) {
          passed.fetch_add(1);
        }
      });
    }
    for (auto& w : workers) w.join();
    CHECK(passed.load() == 4);
  }

#if defined(AIT_TEST_HAS_LIBJPEG) && AIT_TEST_HAS_LIBJPEG
  // 4. CMYK & YCCK JPEG decode -> exact RGB values
  {
    auto encode_cmyk_jpeg = [](int32_t w, int32_t h, uint8_t c, uint8_t m, uint8_t y, uint8_t k,
                               J_COLOR_SPACE out_cs) {
      jpeg_compress_struct cinfo{};
      jpeg_error_mgr jerr{};
      cinfo.err = jpeg_std_error(&jerr);
      jpeg_create_compress(&cinfo);
      unsigned char* mem_buf = nullptr;
      unsigned long mem_sz = 0;
      jpeg_mem_dest(&cinfo, &mem_buf, &mem_sz);
      cinfo.image_width = static_cast<JDIMENSION>(w);
      cinfo.image_height = static_cast<JDIMENSION>(h);
      cinfo.input_components = 4;
      cinfo.in_color_space = JCS_CMYK;
      jpeg_set_defaults(&cinfo);
      jpeg_set_colorspace(&cinfo, out_cs);
      jpeg_set_quality(&cinfo, 98, TRUE);
      jpeg_start_compress(&cinfo, TRUE);
      std::vector<uint8_t> row(static_cast<size_t>(w) * 4ULL);
      for (int32_t x = 0; x < w; ++x) {
        row[static_cast<size_t>(x) * 4 + 0] = c;
        row[static_cast<size_t>(x) * 4 + 1] = m;
        row[static_cast<size_t>(x) * 4 + 2] = y;
        row[static_cast<size_t>(x) * 4 + 3] = k;
      }
      while (cinfo.next_scanline < cinfo.image_height) {
        JSAMPROW rp = row.data();
        jpeg_write_scanlines(&cinfo, &rp, 1);
      }
      jpeg_finish_compress(&cinfo);
      std::vector<uint8_t> res(mem_buf, mem_buf + mem_sz);
      jpeg_destroy_compress(&cinfo);
      std::free(mem_buf);
      return res;
    };

    // Inverted Adobe CMYK pure red (c=255, m=0, y=0, k=255) -> RGB (255, 0, 0)
    ait::host::MediaInput mi_cmyk;
    mi_cmyk.kind = ait::host::MediaInput::Kind::ImageBytes;
    mi_cmyk.raw_bytes = encode_cmyk_jpeg(256, 256, 255, 0, 0, 255, JCS_CMYK);
    ait::host::PreparedVisionBatch bc;
    CHECK(vp.preprocess({mi_cmyk}, bc).is_ok());
    const uint16_t* pc = bc.patches_bf16.as<uint16_t>();
    CHECK(bf16_to_f32(pc[0]) > 0.85f && bf16_to_f32(pc[512]) < -0.85f &&
          bf16_to_f32(pc[1024]) < -0.85f);

    // Inverted Adobe YCCK pure green (c=0, m=255, y=0, k=255) -> RGB (0, 255, 0)
    ait::host::MediaInput mi_ycck;
    mi_ycck.kind = ait::host::MediaInput::Kind::ImageBytes;
    mi_ycck.raw_bytes = encode_cmyk_jpeg(256, 256, 0, 255, 0, 255, JCS_YCCK);
    ait::host::PreparedVisionBatch by;
    CHECK(vp.preprocess({mi_ycck}, by).is_ok());
    const uint16_t* py = by.patches_bf16.as<uint16_t>();
    CHECK(bf16_to_f32(py[0]) < -0.85f && bf16_to_f32(py[512]) > 0.85f &&
          bf16_to_f32(py[1024]) < -0.85f);
  }

  // 5. EXIF Orientation 3 (180° II), 6 (90° CW MM), and 8 (90° CCW II) + Truncated JPEG rejection
  {
    auto build_exif_app1 = [](uint16_t orient, bool little_endian) {
      std::vector<uint8_t> d = {'E', 'x', 'i', 'f', 0, 0};
      auto push16 = [&](uint16_t v) {
        if (little_endian) {
          d.push_back(static_cast<uint8_t>(v & 0xFF));
          d.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        } else {
          d.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
          d.push_back(static_cast<uint8_t>(v & 0xFF));
        }
      };
      auto push32 = [&](uint32_t v) {
        if (little_endian) {
          d.push_back(static_cast<uint8_t>(v & 0xFF));
          d.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
          d.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
          d.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
        } else {
          d.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
          d.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
          d.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
          d.push_back(static_cast<uint8_t>(v & 0xFF));
        }
      };
      d.push_back(little_endian ? 'I' : 'M');
      d.push_back(little_endian ? 'I' : 'M');
      push16(42);
      push32(8);       // IFD0 offset
      push16(1);       // 1 entry
      push16(0x0112);  // Orientation tag
      push16(3);       // SHORT
      push32(1);       // count = 1
      push16(orient);  // value (inline, left-justified per TIFF 6.0)
      push16(0);
      push32(0);       // next IFD = 0
      return d;
    };

    auto encode_quadrant_jpeg = [&](uint16_t orient, bool le) {
      constexpr int32_t W = 256, H = 128;
      jpeg_compress_struct cinfo{};
      jpeg_error_mgr jerr{};
      cinfo.err = jpeg_std_error(&jerr);
      jpeg_create_compress(&cinfo);
      unsigned char* mem_buf = nullptr;
      unsigned long mem_sz = 0;
      jpeg_mem_dest(&cinfo, &mem_buf, &mem_sz);
      cinfo.image_width = W;
      cinfo.image_height = H;
      cinfo.input_components = 3;
      cinfo.in_color_space = JCS_RGB;
      jpeg_set_defaults(&cinfo);
      jpeg_set_quality(&cinfo, 98, TRUE);
      jpeg_start_compress(&cinfo, TRUE);
      if (orient != 0) {
        auto app1 = build_exif_app1(orient, le);
        jpeg_write_marker(&cinfo, JPEG_APP0 + 1, app1.data(),
                          static_cast<unsigned int>(app1.size()));
      }
      // Quadrants: TL=Red, TR=Green, BL=Blue, BR=White
      std::vector<uint8_t> row(static_cast<size_t>(W) * 3ULL);
      for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
          uint8_t r = 0, g = 0, b = 0;
          if (y < H / 2 && x < W / 2) { r = 255; }
          else if (y < H / 2 && x >= W / 2) { g = 255; }
          else if (y >= H / 2 && x < W / 2) { b = 255; }
          else { r = g = b = 255; }
          row[static_cast<size_t>(x) * 3 + 0] = r;
          row[static_cast<size_t>(x) * 3 + 1] = g;
          row[static_cast<size_t>(x) * 3 + 2] = b;
        }
        JSAMPROW rp = row.data();
        jpeg_write_scanlines(&cinfo, &rp, 1);
      }
      jpeg_finish_compress(&cinfo);
      std::vector<uint8_t> res(mem_buf, mem_buf + mem_sz);
      jpeg_destroy_compress(&cinfo);
      std::free(mem_buf);
      return res;
    };

    // Orientation 3 (180°, II): landscape (gw > gh), TL becomes old BR = White (+1,+1,+1)
    {
      ait::host::MediaInput mi{ait::host::MediaInput::Kind::ImageBytes, "",
                               encode_quadrant_jpeg(3, true), 2.0f, 64};
      ait::host::PreparedVisionBatch bo;
      CHECK(vp.preprocess({mi}, bo).is_ok());
      CHECK(bo.grid_thw[2] > bo.grid_thw[1]);
      const uint16_t* p = bo.patches_bf16.as<uint16_t>();
      CHECK(bf16_to_f32(p[0]) > 0.8f && bf16_to_f32(p[512]) > 0.8f && bf16_to_f32(p[1024]) > 0.8f);
    }
    // Orientation 6 (90° CW, MM): portrait (gh > gw), TL becomes old BL = Blue (-1,-1,+1)
    {
      ait::host::MediaInput mi{ait::host::MediaInput::Kind::ImageBytes, "",
                               encode_quadrant_jpeg(6, false), 2.0f, 64};
      ait::host::PreparedVisionBatch bo;
      CHECK(vp.preprocess({mi}, bo).is_ok());
      CHECK(bo.grid_thw[1] > bo.grid_thw[2]);
      const uint16_t* p = bo.patches_bf16.as<uint16_t>();
      CHECK(bf16_to_f32(p[0]) < -0.8f && bf16_to_f32(p[512]) < -0.8f && bf16_to_f32(p[1024]) > 0.8f);
    }
    // Orientation 8 (90° CCW, II): portrait (gh > gw), TL becomes old TR = Green (-1,+1,-1)
    {
      ait::host::MediaInput mi{ait::host::MediaInput::Kind::ImageBytes, "",
                               encode_quadrant_jpeg(8, true), 2.0f, 64};
      ait::host::PreparedVisionBatch bo;
      CHECK(vp.preprocess({mi}, bo).is_ok());
      CHECK(bo.grid_thw[1] > bo.grid_thw[2]);
      const uint16_t* p = bo.patches_bf16.as<uint16_t>();
      CHECK(bf16_to_f32(p[0]) < -0.8f && bf16_to_f32(p[512]) > 0.8f && bf16_to_f32(p[1024]) < -0.8f);
    }

    // Mid-scan truncated JPEG MUST be rejected (not silent HTTP 200 with gray garbage!)
    {
      auto full_jpg = encode_quadrant_jpeg(0, true);
      CHECK(full_jpg.size() > 200);
      full_jpg.resize(full_jpg.size() / 2);
      ait::host::MediaInput mi{ait::host::MediaInput::Kind::ImageBytes, "", full_jpg, 2.0f, 64};
      ait::host::PreparedVisionBatch bo;
      CHECK(!vp.preprocess({mi}, bo).is_ok());
    }
  }
#endif

#if defined(AIT_TEST_HAS_LIBPNG) && AIT_TEST_HAS_LIBPNG
  // 6. Adam7 interlaced PNG decode with ZERO libpng stderr warnings
  {
    std::vector<uint8_t> png_bytes;
    png_structp pw = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    CHECK(pw != nullptr);
    png_infop pi = png_create_info_struct(pw);
    CHECK(pi != nullptr);
    CHECK(setjmp(png_jmpbuf(pw)) == 0);
    png_set_write_fn(
        pw, &png_bytes,
        [](png_structp p, png_bytep d, png_size_t n) {
          auto* v = static_cast<std::vector<uint8_t>*>(png_get_io_ptr(p));
          v->insert(v->end(), d, d + n);
        },
        [](png_structp) {});
    constexpr uint32_t W = 256, H = 256;
    png_set_IHDR(pw, pi, W, H, 8, PNG_COLOR_TYPE_RGBA, PNG_INTERLACE_ADAM7,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(pw, pi);
    std::vector<uint8_t> rgba(static_cast<size_t>(W) * static_cast<size_t>(H) * 4ULL);
    for (size_t i = 0; i < static_cast<size_t>(W) * static_cast<size_t>(H); ++i) {
      rgba[i * 4 + 0] = 0;
      rgba[i * 4 + 1] = 0;
      rgba[i * 4 + 2] = 255;
      rgba[i * 4 + 3] = 255;
    }
    std::vector<png_bytep> row_ptrs(H);
    for (uint32_t y = 0; y < H; ++y) row_ptrs[y] = rgba.data() + static_cast<size_t>(y) * W * 4ULL;
    png_write_image(pw, row_ptrs.data());
    png_write_end(pw, nullptr);
    png_destroy_write_struct(&pw, &pi);

    // Capture stderr via pipe while decoding Adam7 PNG to verify ZERO libpng warnings!
    int pfd[2] = {-1, -1};
    CHECK(::pipe(pfd) == 0);
    std::fflush(stderr);
    const int saved_err = ::dup(STDERR_FILENO);
    CHECK(saved_err >= 0);
    CHECK(::dup2(pfd[1], STDERR_FILENO) >= 0);
    ::close(pfd[1]);

    ait::host::MediaInput mi{ait::host::MediaInput::Kind::ImageBytes, "", png_bytes, 2.0f, 64};
    ait::host::PreparedVisionBatch bp;
    const ait::Status pst = vp.preprocess({mi}, bp);

    std::fflush(stderr);
    CHECK(::dup2(saved_err, STDERR_FILENO) >= 0);
    ::close(saved_err);
    std::string captured_err;
    char ebuf[256];
    ssize_t rn = 0;
    while ((rn = ::read(pfd[0], ebuf, sizeof(ebuf))) > 0) {
      captured_err.append(ebuf, static_cast<size_t>(rn));
    }
    ::close(pfd[0]);

    CHECK(pst.is_ok());
    CHECK(captured_err.find("libpng warning") == std::string::npos);
    const uint16_t* p = bp.patches_bf16.as<uint16_t>();
    CHECK(bf16_to_f32(p[0]) < -0.85f && bf16_to_f32(p[512]) < -0.85f &&
          bf16_to_f32(p[1024]) > 0.85f);
  }
#endif

#if defined(AIT_ENABLE_FFMPEG) && AIT_ENABLE_FFMPEG
  // 7. w%16==8 FFmpeg sws_scale zero-OOB (360x640 & 1080x1920 YUV420P) + Transparent RGBA/YUVA WebP
  {
    // 7a. 360x256 lossless RGBA WebP (left half opaque black, right half transparent (0,0,0,0))
    static const uint8_t kWebpRgba360x256[] = {
        0x52, 0x49, 0x46, 0x46, 0x2c, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56,
        0x50, 0x38, 0x4c, 0x20, 0x00, 0x00, 0x00, 0x2f, 0x67, 0xc1, 0x3f, 0x10, 0x0f,
        0x10, 0x11, 0xf3, 0x1f, 0x82, 0x30, 0xdb, 0x68, 0x06, 0xe7, 0x4f, 0x7b, 0xdf,
        0x19, 0x2c, 0xa2, 0xff, 0x13, 0x70, 0x79, 0xc8, 0xf9, 0x2f, 0xff, 0x45, 0x0d,
    };
    // 7b. 360x256 lossy YUVA420P WebP (left half opaque black, right half transparent (0,0,0,0))
    static const uint8_t kWebpYuva360x256[] = {
        0x52, 0x49, 0x46, 0x46, 0x12, 0x01, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x58,
        0x0a, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x67, 0x01, 0x00, 0xff, 0x00, 0x00, 0x41, 0x4c,
        0x50, 0x48, 0x1c, 0x00, 0x00, 0x00, 0x01, 0x0f, 0x30, 0xff, 0x11, 0x11, 0x82, 0x30, 0xdb, 0x68,
        0x06, 0xe7, 0x4f, 0x7b, 0xdf, 0x19, 0x2c, 0xa2, 0xff, 0x13, 0x70, 0x79, 0xc8, 0xf9, 0x2f, 0xff,
        0x45, 0x0d, 0x56, 0x50, 0x38, 0x20, 0xd0, 0x00, 0x00, 0x00, 0xd0, 0x16, 0x00, 0x9d, 0x01, 0x2a,
        0x68, 0x01, 0x00, 0x01, 0x3e, 0x31, 0x18, 0x8c, 0x44, 0xa2, 0x21, 0xa1, 0x10, 0x14, 0x00, 0x20,
        0x03, 0x04, 0xb4, 0xb7, 0x70, 0xbb, 0xb0, 0x8d, 0xa0, 0x04, 0xf6, 0x01, 0xef, 0xb6, 0x4e, 0x43,
        0xdf, 0x6c, 0x9c, 0x87, 0xbe, 0xd9, 0x39, 0x0f, 0x7d, 0xb2, 0x72, 0x1e, 0xfb, 0x64, 0xe4, 0x3d,
        0xf6, 0xc9, 0xc8, 0x7b, 0xed, 0x93, 0x90, 0xf7, 0xdb, 0x27, 0x21, 0xef, 0xb6, 0x4e, 0x43, 0xdf,
        0x6c, 0x9c, 0x87, 0xbe, 0xd9, 0x39, 0x0f, 0x7d, 0xb2, 0x72, 0x1e, 0xfb, 0x64, 0xe4, 0x3d, 0xf6,
        0xc9, 0xc8, 0x7b, 0xed, 0x93, 0x90, 0xf7, 0xdb, 0x27, 0x21, 0xef, 0xb6, 0x4e, 0x43, 0xdf, 0x6c,
        0x9c, 0x87, 0xbe, 0xd9, 0x39, 0x0f, 0x7d, 0xb2, 0x72, 0x1e, 0xfb, 0x64, 0xe4, 0x3d, 0xf6, 0xc9,
        0xc8, 0x7b, 0xed, 0x93, 0x90, 0xf7, 0xdb, 0x27, 0x21, 0xef, 0xb6, 0x4e, 0x43, 0xdf, 0x6c, 0x9c,
        0x87, 0xbe, 0xd9, 0x39, 0x0f, 0x7d, 0xb2, 0x72, 0x1e, 0xfb, 0x64, 0xe4, 0x3d, 0xf6, 0xc9, 0xc8,
        0x7b, 0xed, 0x93, 0x90, 0xf7, 0xdb, 0x27, 0x21, 0xef, 0xb6, 0x4e, 0x43, 0xdf, 0x6c, 0x9c, 0x87,
        0xbe, 0xd9, 0x39, 0x0f, 0x7d, 0xb2, 0x72, 0x1e, 0xfb, 0x64, 0xe4, 0x3d, 0xf6, 0xc9, 0xc8, 0x7b,
        0xed, 0x93, 0x90, 0xf7, 0xdb, 0x27, 0x21, 0xef, 0x48, 0x00, 0xfe, 0xff, 0xf8, 0x2d, 0x90, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };

    for (const auto& blob : {std::vector<uint8_t>(std::begin(kWebpRgba360x256), std::end(kWebpRgba360x256)),
                             std::vector<uint8_t>(std::begin(kWebpYuva360x256), std::end(kWebpYuva360x256))}) {
      ait::host::MediaInput mi{ait::host::MediaInput::Kind::ImageBytes, "", blob, 2.0f, 64};
      ait::host::PreparedVisionBatch bw;
      CHECK(vp.preprocess({mi}, bw).is_ok());
      CHECK(bw.grid_thw.size() == 3 && bw.grid_thw[1] == 16 && bw.grid_thw[2] == 22);
      const uint16_t* p = bw.patches_bf16.as<uint16_t>();
      // Leftmost patch (idx 0): opaque black -> (-1, -1, -1)
      CHECK(bf16_to_f32(p[0]) < -0.8f && bf16_to_f32(p[512]) < -0.8f && bf16_to_f32(p[1024]) < -0.8f);
      // Rightmost patch (bw=10, sw=1 -> idx=41): transparent composited onto pure white -> (+1, +1, +1)!
      const uint16_t* pr = p + 41ULL * 1536ULL;
      CHECK(bf16_to_f32(pr[0]) > 0.8f && bf16_to_f32(pr[512]) > 0.8f && bf16_to_f32(pr[1024]) > 0.8f);
    }

    // 7c. w%16==8 YUV420P video frames (360x640 & 1080x1920) via YUV4MPEG2 -> zero sws_scale OOB!
    auto make_y4m = [](int32_t w, int32_t h, uint8_t yv, uint8_t uv, uint8_t vv, int32_t nframes) {
      const std::string hdr = "YUV4MPEG2 W" + std::to_string(w) + " H" + std::to_string(h) +
                              " F2:1 Ip A1:1 C420jpeg\n";
      const size_t y_sz = static_cast<size_t>(w) * static_cast<size_t>(h);
      const size_t c_sz = static_cast<size_t>(w / 2) * static_cast<size_t>(h / 2);
      std::vector<uint8_t> out;
      out.reserve(hdr.size() + static_cast<size_t>(nframes) * (6ULL + y_sz + 2ULL * c_sz));
      out.insert(out.end(), hdr.begin(), hdr.end());
      for (int32_t f = 0; f < nframes; ++f) {
        const char fhdr[6] = {'F', 'R', 'A', 'M', 'E', '\n'};
        out.insert(out.end(), fhdr, fhdr + 6);
        out.insert(out.end(), y_sz, yv);
        out.insert(out.end(), c_sz, uv);
        out.insert(out.end(), c_sz, vv);
      }
      return out;
    };

    for (const auto& [vw, vh] : std::vector<std::pair<int32_t, int32_t>>{{360, 640}, {1080, 1920}}) {
      ait::host::MediaInput mv;
      mv.kind = ait::host::MediaInput::Kind::VideoBytes;
      mv.raw_bytes = make_y4m(vw, vh, 76, 84, 255, 2);  // Solid red YUV420P
      mv.video_fps = 2.0f;
      mv.max_frames = 4;
      ait::host::PreparedVisionBatch bv;
      CHECK(vp.preprocess({mv}, bv).is_ok());
      CHECK(bv.grid_thw.size() == 3 && bv.grid_thw[0] == 1);
      const uint16_t* p = bv.patches_bf16.as<uint16_t>();
      CHECK(bf16_to_f32(p[0]) > 0.7f && bf16_to_f32(p[512]) < -0.7f && bf16_to_f32(p[1024]) < -0.7f);
    }
  }
#endif

  vp.shutdown();
  std::cout << "[PASS] Vision formats/tiling/safety (smart_resize + 8K 5-tile + CMYK + EXIF + Adam7 + WebP + w%16==8)\n";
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

  // The newline forces a pretoken boundary. Each short row follows the
  // sequential path, while their concatenation uses the CPU workers. Cover
  // heap ties, UTF-8 runs longer than 256 bytes, and control token boundaries.
  {
    std::string long_text;
    std::vector<int32_t> expected;
    std::string cjk;
    for (int i = 0; i < 87; ++i) cjk += "文";
    for (int i = 0; i < 350; ++i) {
      std::string row = std::to_string(i) + " aaabbbb don't <think> " +
                        std::string(258 + i % 8, 'a') + " " + cjk + "\n";
      const auto ids = tok.tokenize_segment(row, false);
      expected.insert(expected.end(), ids.begin(), ids.end());
      long_text += row;
    }
    std::atomic<bool> same{true};
    std::vector<std::thread> workers;
    for (int i = 0; i < 4; ++i) {
      workers.emplace_back([&] {
        if (tok.tokenize_segment(long_text, false) != expected) same = false;
      });
    }
    for (auto& worker : workers) worker.join();
    CHECK(same.load());
    const auto with_control = tok.tokenize_segment(long_text + "<think>", true);
    CHECK(std::count(with_control.begin(), with_control.end(), ait::host::Qwen4Tokenizer::kThinkOpen) == 351);
  }

  // Compare the parallel scanner and the unsplittable fallback with the
  // serial encoder. Join only after a complete newline run or a digit.
  {
    const std::string cases[] = {
        "甲乙!!!\r\n \t\n\n甲\u0301文\n", "don't ...\t a9", "中英\r\n...\n",
        // No digit or newline for >4 KiB. Each row is below the worker threshold.
        std::string(31231, 'a') + "智能\r\n"};
    for (const auto& row : cases) {
      const auto ids = tok.tokenize_segment(row, false);
      std::string text;
      std::vector<int32_t> expected;
      while (text.size() < 197 * 1024) {
        text += row;
        expected.insert(expected.end(), ids.begin(), ids.end());
      }
      CHECK(tok.tokenize_segment(text, false) == expected);
    }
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

  // Regression: all 10 Codex/DSH reasoning_effort aliases encode cleanly
  for (const char* eff : {"off", "none", "disabled", "minimal", "low", "medium", "high", "xhigh",
                          "max", "ultra", "persistent"}) {
    ait::host::ChatEncodingOptions eopt;
    eopt.add_generation_prompt = true;
    eopt.reasoning_effort = eff;
    std::vector<int32_t> eids;
    bool epre = false;
    CHECK(tok.encode_chat(msgs, nullptr, eopt, nullptr, eids, epre).is_ok());
    const bool expect_off =
        (std::string(eff) == "off" || std::string(eff) == "none" || std::string(eff) == "disabled");
    CHECK(epre == !expect_off);
  }

  // Regression (Strata #9245): <|endoftext|> (248044) inside <think> MUST NOT terminate turn early!
  {
    ait::host::Qwen4StreamParser p2(tok, true, nullptr);
    std::vector<int32_t> s2;
    auto push_seg = [&](const std::string& t, bool sp) {
      auto v = tok.tokenize_segment(t, sp);
      s2.insert(s2.end(), v.begin(), v.end());
    };
    push_seg("part1 ", false);
    s2.push_back(ait::host::Qwen4Tokenizer::kEosEndoftext);
    push_seg("part2", false);
    push_seg("</think>", true);
    push_seg("final answer", false);
    push_seg("<|im_end|>", true);
    std::string r2, c2;
    for (int32_t id : s2) {
      auto d = p2.push_token(id);
      r2 += d.reasoning_delta;
      c2 += d.content_delta;
    }
    CHECK(r2 == "part1 part2");
    CHECK(c2 == "final answer");
  }

  // Regression (Strata #8057 / #7132 / encoding_qwen4.py):
  //   - early tool_call_starts announcement, JSON fallback, truncated finish() recovery,
  //   - unique call_q4_* IDs across calls, and _reorder_tool_results() by tool_call_id!
  {
    ait::JsonValue schema_tools = ait::JsonValue::array();
    ait::JsonValue st_obj;
    std::string serr;
    CHECK(ait::parse_json(
        R"({"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"code":{"anyOf":[{"type":"string"},{"type":"null"}]},"line":{"type":"integer"}}}}})",
        st_obj, serr));
    schema_tools.push_back(std::move(st_obj));

    ait::host::Qwen4StreamParser p3(tok, false, &schema_tools);
    auto v_open = tok.tokenize_segment("<tool_call>\n", true);
    auto v_body = tok.tokenize_segment(
        "<function=edit>\n<parameter=code>\n12345\n</parameter>\n<parameter=line>\n7", false);
    bool saw_early_start = false;
    std::string early_id;
    for (int32_t id : v_open) p3.push_token(id);
    for (int32_t id : v_body) {
      auto d = p3.push_token(id);
      if (!d.tool_call_starts.empty()) {
        saw_early_start = true;
        early_id = d.tool_call_starts[0].id;
        CHECK(d.tool_call_starts[0].name == "edit");
      }
    }
    CHECK(saw_early_start);
    // Truncated mid-tool-call (no </parameter>, no </function>, no </tool_call>) -> finish() recovers it!
    auto fin = p3.finish();
    CHECK(fin.tool_calls.size() == 1);
    CHECK(fin.tool_calls[0].id == early_id);
    CHECK(fin.tool_calls[0].id != streamed_tcs[0].id);
    ait::JsonValue fa;
    CHECK(ait::parse_json(fin.tool_calls[0].arguments_json, fa, serr));
    CHECK(fa.find("code")->is_string() && fa.find("code")->as_string() == "12345");
    CHECK(fa.find("line")->is_number() && fa.find("line")->as_int() == 7);

    // Out-of-order parallel tool results reordered to match assistant.tool_calls[] + arg key order preserved!
    ait::JsonValue reorder_msgs;
    CHECK(ait::parse_json(
        R"([{"role":"user","content":"run"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"z\":\"first\",\"a\":\"second\"}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c2","content":"RES_TWO"},{"role":"tool","tool_call_id":"c1","content":"RES_ONE"}])",
        reorder_msgs, serr));
    ait::host::ChatEncodingOptions ropt;
    ropt.add_generation_prompt = false;
    ropt.reasoning_effort = "off";
    std::vector<int32_t> rids;
    bool rpre = false;
    CHECK(tok.encode_chat(reorder_msgs, nullptr, ropt, nullptr, rids, rpre).is_ok());
    const std::string rendered = tok.decode(rids, false);
    const size_t pos_one = rendered.find("RES_ONE");
    const size_t pos_two = rendered.find("RES_TWO");
    CHECK(pos_one != std::string::npos && pos_two != std::string::npos && pos_one < pos_two);
    const size_t pos_z = rendered.find("<parameter=z>");
    const size_t pos_a = rendered.find("<parameter=a>");
    CHECK(pos_z != std::string::npos && pos_a != std::string::npos && pos_z < pos_a);
  }
  std::cout << "[PASS] Qwen4Tokenizer (anti-injection + 10 efforts + 248044 guard + tool reorder + recovery)\n";
}

// ---------------------------------------------------------------------------
// 6. TelemetryCollector + MtpScheduler + HTTP/SSE Live Loopback Verification
// ---------------------------------------------------------------------------
std::string http_get_local(uint16_t port, const std::string& req_str) {
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  int fd = -1;
  bool connected = false;
  for (int attempt = 0; attempt < 40; ++attempt) {
    fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
      connected = true;
      break;
    }
    ::close(fd);
    fd = -1;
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
  // The standby tokenizer counts bytes. The Responses tool template alone
  // takes over 1K tokens, while the overflow test below still exceeds 4K.
  cfg.max_context = 4096;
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
  CHECK(mtp.choose_adaptive_solo_k(0, 0, 0.65, false) == 0);
  CHECK(mtp.choose_adaptive_solo_k(1, 0, 0.65, false) == 1);
  CHECK(mtp.choose_adaptive_solo_k(4, 0, 0.65, false) == 2);
  CHECK(mtp.choose_adaptive_solo_k(4, 10, 0.90, false) == 4);
  CHECK(mtp.choose_adaptive_solo_k(4, 10, 0.65, false) == 2);
  CHECK(mtp.choose_adaptive_solo_k(4, 0, 0.65, true) == 4);
  CHECK(mtp.choose_adaptive_solo_k(4, 10, 0.80, true) == 5);
  CHECK(mtp.choose_adaptive_solo_k(4, 10, 0.35, true) == 2);
  CHECK(mtp.choose_adaptive_solo_k(4, 10, 0.95, false, 1.0, 10.0) == 4);
  CHECK(mtp.choose_adaptive_solo_k(4, 10, 0.82, false, 5.0, 8.0) == 2);
  CHECK(mtp.choose_adaptive_solo_k(4, 10, 0.82, false, 1.0, 8.0) == 4);
  CHECK(mtp.choose_adaptive_solo_k(4, 10, 0.20, false, 2.0, 10.0) == 1);
  CHECK(mtp.choose_adaptive_solo_k(1, 10, 0.99, false, 1.0, 10.0) == 1);
  CHECK(mtp.choose_adaptive_solo_k(4, 10, 0.80, true, 7.0, 8.0) == 5);

  CHECK(mtp.choose_batched_k(0, 2, true) == 0);
  CHECK(mtp.choose_batched_k(4, 2, true) == 1);
  CHECK(mtp.choose_batched_k(4, 3, true) == 0);
  CHECK(mtp.choose_batched_k(4, 4, true) == 0);
  CHECK(mtp.choose_batched_k(4, 2, false) == 3);
  CHECK(mtp.choose_batched_k(4, 4, false) == 2);

  // Spin up HTTP/SSE server in background thread
  std::thread srv_thread([&]() { ait::server::run_http_server(cfg, runner, telemetry); });

  // 1. GET /health (verify batching fields)
  {
    std::string r = http_get_local(cfg.port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("\"status\":\"ok\"") != std::string::npos);
    const size_t pos = r.find("\r\n\r\n");
    CHECK(pos != std::string::npos);
    ait::JsonValue hj;
    std::string err;
    CHECK(ait::parse_json(r.substr(pos + 4), hj, err));
    CHECK(hj.contains("max_batch_size") && hj.find("max_batch_size")->as_int() == 16);
    CHECK(hj.contains("active_batch_size") && hj.find("active_batch_size")->as_int() == 0);
  }
  // 2. GET /api/telemetry (verify canonical + extended hardware + continuous-batching fields!)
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
    const auto* eng = j.find("engine");
    const auto* inf = j.find("inference");
    CHECK(eng && eng->contains("max_batch_size") && eng->find("max_batch_size")->as_int() == 16);
    CHECK(eng->contains("active_batch_size") && eng->find("active_batch_size")->as_int() == 0);
    CHECK(eng->contains("active_requests") && eng->contains("queued_requests"));
    CHECK(inf && inf->contains("aggregate_decode_tps") && inf->contains("per_slot_decode_tps"));
    CHECK(j.find("gpus")->as_array().size() == 2);
    CHECK(j.find("gpus")->as_array()[0].contains("pstate"));
    CHECK(j.find("gpus")->as_array()[0].contains("pcie_max_gen"));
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
  // 4. GET /v1/models (includes native web_search capability!)
  {
    std::string r = http_get_local(cfg.port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r.find("200 OK") != std::string::npos);
    CHECK(r.find("Qwen/Qwen4-35B-A3B") != std::string::npos);
    CHECK(r.find("\"web_search\"") != std::string::npos);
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
    for (int i = 0; i < 1100; ++i) long_msg += "overflowword" + std::to_string(i) + " ";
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
  // 10. 16-Way Concurrent HTTP/SSE Multiplexing (8 SSE telemetry + 4 concurrent chat + 4 JSON polls)
  //     Verifies the 24-worker pool never starves or deadlocks under 4-slot streaming + WebUI!
  {
    constexpr int kNumSse = 8;
    std::atomic<int> sse_connected{0};
    std::atomic<bool> sse_release{false};
    std::atomic<int> sse_ok{0};
    std::vector<std::thread> sse_threads;
    for (int i = 0; i < kNumSse; ++i) {
      sse_threads.emplace_back([&]() {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return;
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(cfg.port);
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
          ::close(fd);
          return;
        }
        const std::string req =
            "GET /api/telemetry/stream?interval_ms=80 HTTP/1.1\r\nHost: localhost\r\n\r\n";
        (void)::send(fd, req.data(), req.size(), 0);
        timeval tv{};
        tv.tv_sec = 3;
        tv.tv_usec = 0;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        std::string resp;
        char buf[4096];
        bool signalled = false;
        while (!sse_release.load() || !signalled) {
          ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
          if (n <= 0) break;
          resp.append(buf, static_cast<size_t>(n));
          if (!signalled && resp.find("event: telemetry") != std::string::npos) {
            signalled = true;
            sse_connected.fetch_add(1);
          }
          if (signalled && sse_release.load()) break;
        }
        ::close(fd);
        if (resp.find("text/event-stream") != std::string::npos &&
            resp.find("\"max_batch_size\":16") != std::string::npos &&
            resp.find("\"aggregate_decode_tps\"") != std::string::npos) {
          sse_ok.fetch_add(1);
        }
      });
    }

    // Wait until all 8 SSE telemetry streams are actively open & streaming
    for (int w = 0; w < 100 && sse_connected.load() < kNumSse; ++w) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    CHECK(sse_connected.load() == kNumSse);

    // Fire 4 concurrent /v1/chat/completions + 4 concurrent JSON requests while 8 SSE streams held!
    std::atomic<int> chat_concurrent_ok{0};
    std::atomic<int> json_ok{0};
    std::vector<std::thread> burst_threads;
    for (int i = 0; i < 4; ++i) {
      burst_threads.emplace_back([&, i]() {
        ait::JsonValue body = ait::JsonValue::object();
        body["model"] = "Qwen/Qwen4-35B-A3B";
        body["stream"] = true;
        body["max_tokens"] = 8;
        ait::JsonValue msgs = ait::JsonValue::array();
        ait::JsonValue u = ait::JsonValue::object();
        u["role"] = "user";
        u["content"] = "Concurrent chat slot " + std::to_string(i);
        msgs.push_back(std::move(u));
        body["messages"] = std::move(msgs);
        const std::string body_str = body.dump();
        const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                "Content-Type: application/json\r\nContent-Length: " +
                                std::to_string(body_str.size()) + "\r\n\r\n" + body_str;
        std::string r = http_get_local(cfg.port, req);
        // In standby mode (no weights loaded), concurrent requests tokenize cleanly and return 503
        if (r.find("503 Service Unavailable") != std::string::npos &&
            r.find("standby mode") != std::string::npos) {
          chat_concurrent_ok.fetch_add(1);
        }
      });
      burst_threads.emplace_back([&, i]() {
        const std::string path = (i % 2 == 0) ? "/api/telemetry" : "/health";
        std::string r = http_get_local(cfg.port, "GET " + path + " HTTP/1.1\r\nHost: localhost\r\n\r\n");
        if (r.find("200 OK") != std::string::npos &&
            r.find("\"max_batch_size\":16") != std::string::npos) {
          json_ok.fetch_add(1);
        }
      });
    }
    for (auto& t : burst_threads) t.join();
    sse_release.store(true);
    for (auto& t : sse_threads) t.join();
    CHECK(chat_concurrent_ok.load() == 4);
    CHECK(json_ok.load() == 4);
    CHECK(sse_ok.load() == kNumSse);
  }

  // 11. Emergency /api/requests + /api/requests/cancel-all + Protocol Hardening
  //     (chunked transfer-encoding, Expect: 100-continue, max_completion_tokens, bad model/base64,
  //      /v1/responses Codex API, and /v1/messages?beta=true Anthropic API!)
  {
    // GET /api/requests & POST /api/requests/cancel-all
    std::string r_reqs =
        http_get_local(cfg.port, "GET /api/requests HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r_reqs.find("200 OK") != std::string::npos);
    CHECK(r_reqs.find("\"active_requests\":0") != std::string::npos);

    std::string r_cancel = http_get_local(
        cfg.port, "POST /api/requests/cancel-all HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
    CHECK(r_cancel.find("200 OK") != std::string::npos);
    CHECK(r_cancel.find("\"cancelled_total\":0") != std::string::npos);

    // Transfer-Encoding: chunked + Expect: 100-continue + max_completion_tokens
    const std::string cbody = R"({"model":"Qwen/Qwen4-35B-A3B","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":16,"reasoning_effort":"medium"})";
    std::ostringstream hex_ss;
    hex_ss << std::hex << cbody.size();
    const std::string chunked_req =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
        "Content-Type: application/json\r\nExpect: 100-continue\r\n"
        "Transfer-Encoding: chunked\r\n\r\n" +
        hex_ss.str() + "\r\n" + cbody + "\r\n0\r\n\r\n";
    std::string r_ch = http_get_local(cfg.port, chunked_req);
    CHECK(r_ch.find("100 Continue") != std::string::npos);
    CHECK(r_ch.find("503 Service Unavailable") != std::string::npos);

    // Validation errors: empty messages -> 400, max_tokens <= 0 -> 400, bogus model -> 404,
    // corrupted base64 image -> 400, local file image_url -> 400
    auto post_json = [&](const std::string& path, const std::string& b) {
      return http_get_local(
          cfg.port, "POST " + path + " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                    "Content-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b);
    };
    CHECK(post_json("/v1/chat/completions", R"({"messages":[]})").find("400 Bad Request") != std::string::npos);
    CHECK(post_json("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":0})").find("400 Bad Request") != std::string::npos);
    CHECK(post_json("/v1/chat/completions", R"({"model":"nonexistent-model-xyz","messages":[{"role":"user","content":"hi"}]})").find("404 Not Found") != std::string::npos);
    CHECK(post_json("/v1/chat/completions", R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,!!!NOT_BASE64!!!"}}]}]})").find("400 Bad Request") != std::string::npos);
    CHECK(post_json("/v1/chat/completions", R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"/etc/passwd"}}]}]})").find("400 Bad Request") != std::string::npos);

    // Test 5 selected fidelity. Switch back once before checking the no-op.
    // A real reload under 1 ms used to match the substring "reload_ms":0.
    {
      const std::string speed = R"({"profile":"speed"})";
      const std::string switched = post_json("/api/config/profile", speed);
      CHECK(switched.find("200 OK") != std::string::npos);
      CHECK(switched.find("\"profile\":\"speed\"") != std::string::npos);
      const std::string r_noop = post_json("/api/config/profile", speed);
      CHECK(r_noop.find("200 OK") != std::string::npos);
      const auto pos = r_noop.find("\r\n\r\n");
      CHECK(pos != std::string::npos);
      ait::JsonValue response;
      std::string err;
      CHECK(ait::parse_json(r_noop.substr(pos + 4), response, err));
      const auto* reload_ms = response.find("reload_ms");
      CHECK(reload_ms && reload_ms->as_double(-1.0) == 0.0);
    }

    // Multi-turn same-effort thinking prefix invariance vs effort-change header divergence:
    // Turn 1 (`high`) and Turn 2 (`high`, stripped reasoning) share 100% of tokens through
    // `<|im_end|>\n` (and `<|im_start|>assistant\n`), whereas `off` vs `high` diverges in
    // the leading `Reasoning effort is set to <effort>.` system message.
    {
      ait::host::Qwen4Tokenizer mtok;
      mtok.init_minimal_fallback();
      ait::JsonValue t1 = ait::JsonValue::array();
      {
        ait::JsonValue u1 = ait::JsonValue::object();
        u1["role"] = "user";
        u1["content"] = "Analyze this long document carefully.";
        t1.push_back(std::move(u1));
      }
      ait::JsonValue t2 = t1;
      {
        ait::JsonValue a1 = ait::JsonValue::object();
        a1["role"] = "assistant";
        a1["reasoning_content"] = "internal reasoning that gets stripped";
        a1["content"] = "Done.";
        t2.push_back(std::move(a1));
        ait::JsonValue u2 = ait::JsonValue::object();
        u2["role"] = "user";
        u2["content"] = "Follow-up question.";
        t2.push_back(std::move(u2));
      }
      ait::host::ChatEncodingOptions opt_hi;
      opt_hi.add_generation_prompt = true;
      opt_hi.reasoning_effort = "high";
      opt_hi.preserve_thinking = false;
      std::vector<int32_t> ids1_hi, ids2_hi, ids1_off;
      bool p1 = false, p2 = false, p3 = false;
      CHECK(mtok.encode_chat(t1, nullptr, opt_hi, nullptr, ids1_hi, p1).is_ok());
      CHECK(mtok.encode_chat(t2, nullptr, opt_hi, nullptr, ids2_hi, p2).is_ok());
      CHECK(p1 && p2);
      // Turn 1 ends with `<|im_start|>assistant\n<think>`; everything before `<think>` matches Turn 2!
      CHECK(ids1_hi.size() > 8 && ids2_hi.size() > ids1_hi.size());
      for (size_t i = 0; i + 1 < ids1_hi.size(); ++i) {
        CHECK(ids1_hi[i] == ids2_hi[i]);
      }
      ait::host::ChatEncodingOptions opt_off = opt_hi;
      opt_off.reasoning_effort = "off";
      CHECK(mtok.encode_chat(t1, nullptr, opt_off, nullptr, ids1_off, p3).is_ok());
      CHECK(!p3);
      // Different effort (`off` vs `high`) diverges in the leading system instruction!
      size_t lcp = 0;
      while (lcp < ids1_off.size() && lcp < ids2_hi.size() && ids1_off[lcp] == ids2_hi[lcp]) ++lcp;
      CHECK(lcp < 40);
    }

    // POST /v1/responses (Codex 0.180.0 wire format: instructions + Turn-2 web_search_call replay + web_search tool)
    const std::string codex_body =
        R"({"model":"Qwen/Qwen4-35B-A3B","instructions":"Be concise","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]},{"type":"web_search_call","id":"ws_1_0","status":"completed","action":{"type":"search","query":"qwen4","queries":["qwen4"]}},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok","annotations":[{"type":"url_citation","url":"https://example.com","title":"Example","start_index":0,"end_index":0}]}]},{"type":"message","role":"user","content":[{"type":"input_text","text":"follow up"}]}],"tools":[{"type":"web_search","external_web_access":true},{"type":"namespace","name":"shell","tools":[{"type":"function","name":"exec_command","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}]}],"reasoning":{"effort":"persistent"},"stream":true})";
    CHECK(post_json("/v1/responses", codex_body).find("503 Service Unavailable") != std::string::npos);

    // POST /v1/chat/completions with opt-in enable_search & web_search_options
    CHECK(post_json("/v1/chat/completions",
                    R"({"model":"Qwen/Qwen4-35B-A3B","messages":[{"role":"user","content":"latest news"}],"enable_search":true,"max_tokens":16})")
              .find("503 Service Unavailable") != std::string::npos);
    CHECK(post_json("/v1/chat/completions",
                    R"({"model":"Qwen/Qwen4-35B-A3B","messages":[{"role":"user","content":"latest news"}],"web_search_options":{"search_context_size":"low"},"max_tokens":16})")
              .find("503 Service Unavailable") != std::string::npos);

    // GET /api/web-search validation (missing q -> 400)
    CHECK(http_get_local(cfg.port, "GET /api/web-search HTTP/1.1\r\nHost: localhost\r\n\r\n")
              .find("400 Bad Request") != std::string::npos);

    // HTTP Content-Encoding: gzip decompression + corrupt gzip (400) + unsupported encoding (415)
    {
      const std::string bad_enc =
          "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
          "Content-Encoding: br\r\nContent-Length: 2\r\n\r\n{}";
      CHECK(http_get_local(cfg.port, bad_enc).find("415 Unsupported Media Type") != std::string::npos);

#if defined(AIT_ENABLE_ZLIB) && AIT_ENABLE_ZLIB
      const std::string bad_gz =
          "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
          "Content-Encoding: gzip\r\nContent-Length: 8\r\n\r\nNOT_GZIP";
      CHECK(http_get_local(cfg.port, bad_gz).find("400 Bad Request") != std::string::npos);

      const std::string plain_json =
          R"({"model":"Qwen/Qwen4-35B-A3B","messages":[{"role":"user","content":"gzip compressed hello"}],"max_tokens":16})";
      z_stream zs{};
      CHECK(deflateInit2(&zs, Z_DEFAULT_COMPRESSION, Z_DEFLATED, 16 + MAX_WBITS, 8,
                         Z_DEFAULT_STRATEGY) == Z_OK);
      std::string gz_body(plain_json.size() + 128, '\0');
      zs.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(plain_json.data()));
      zs.avail_in = static_cast<uInt>(plain_json.size());
      zs.next_out = reinterpret_cast<Bytef*>(gz_body.data());
      zs.avail_out = static_cast<uInt>(gz_body.size());
      CHECK(deflate(&zs, Z_FINISH) == Z_STREAM_END);
      gz_body.resize(zs.total_out);
      deflateEnd(&zs);

      const std::string gz_req =
          "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
          "Content-Encoding: gzip\r\nContent-Length: " +
          std::to_string(gz_body.size()) + "\r\n\r\n" + gz_body;
      // Valid gzip decompresses cleanly and reaches standby runner (503, not 400)!
      CHECK(http_get_local(cfg.port, gz_req).find("503 Service Unavailable") != std::string::npos);
#endif
    }

    // POST /v1/messages?beta=true (Claude Code wire format + HTTP 413 on context overflow!)
    const std::string anth_ok =
        R"({"model":"Qwen/Qwen4-35B-A3B","system":"sys","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"max_tokens":16})";
    CHECK(post_json("/v1/messages?beta=true", anth_ok).find("503 Service Unavailable") != std::string::npos);
    std::string long_anth = R"({"model":"Qwen/Qwen4-35B-A3B","messages":[{"role":"user","content":")";
    for (int i = 0; i < 1100; ++i) long_anth += "overflow" + std::to_string(i) + " ";
    long_anth += R"("}],"max_tokens":8})";
    CHECK(post_json("/v1/messages?beta=true", long_anth).find("413 Payload Too Large") != std::string::npos);

    // 12. Live KV mode hot-switch via /v1/control/switch (fwht4-vram / fwht-k4v3-vram) +
    //     zero-reload runtime optimization toggles via /v1/control/optimizations + /v1/telemetry!
    {
      const auto saved_i8 = ait::get_int8_prefill_policy();
      const int saved_dn = ait::get_deltanet_fast_scan_mode();

      // Switch kv_mode=fwht4-vram preserving profile, then fwht-k4v3-vram + mtp_steps=4
      const std::string r_fw4 = post_json("/v1/control/switch", R"({"kv_mode":"fwht4-vram"})");
      CHECK(r_fw4.find("200 OK") != std::string::npos);
      CHECK(r_fw4.find("\"kv_mode\":\"fwht4-vram\"") != std::string::npos);
      CHECK(r_fw4.find("\"profile\":\"speed\"") != std::string::npos);

      const std::string r_fw43 =
          post_json("/v1/control/switch", R"({"kv_mode":"fwht-k4v3-vram","mtp_steps":4})");
      CHECK(r_fw43.find("200 OK") != std::string::npos);
      CHECK(r_fw43.find("\"kv_mode\":\"fwht-k4v3-vram\"") != std::string::npos);
      CHECK(r_fw43.find("\"mtp_steps\":4") != std::string::npos);

      CHECK(post_json("/v1/control/switch", R"({"kv_mode":"invalid-kv"})").find("400 Bad Request") !=
            std::string::npos);

      // GET /v1/telemetry & /v1/telemetry/stream expose engine.optimizations
      {
        const std::string r_tel =
            http_get_local(cfg.port, "GET /v1/telemetry HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_tel.find("200 OK") != std::string::npos);
        const size_t pos = r_tel.find("\r\n\r\n");
        CHECK(pos != std::string::npos);
        ait::JsonValue tj;
        std::string err;
        CHECK(ait::parse_json(r_tel.substr(pos + 4), tj, err));
        const auto* eng = tj.find("engine");
        CHECK(eng && eng->find("kv_mode")->as_string() == "fwht-k4v3-vram");
        const auto* opt = eng->find("optimizations");
        CHECK(opt && opt->is_object());
        CHECK(opt->find("frspec_available")->as_bool() == true);
        CHECK(opt->find("frspec_enabled")->as_bool() == true);
        CHECK(opt->find("draft_vocab_size")->as_int() == 131072);
        CHECK(opt->find("suffix_spec")->as_bool() == true);
        CHECK(opt->find("suffix_burst")->as_bool() == true);
        CHECK(opt->find("int8_prefill")->as_bool() == true);
        CHECK(opt->find("deltanet_fast_scan")->as_bool() == true);

        const std::string r_sse = http_get_local(
            cfg.port, "GET /v1/telemetry/stream?interval_ms=100 HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_sse.find("text/event-stream") != std::string::npos);
        CHECK(r_sse.find("\"optimizations\":") != std::string::npos);
      }

      // POST /v1/control/optimizations: invalid types -> 400; wrong method -> 405
      CHECK(post_json("/v1/control/optimizations", R"({"frspec_enabled":"yes"})")
                .find("400 Bad Request") != std::string::npos);
      CHECK(post_json("/v1/control/optimizations", R"({"suffix_spec":1})")
                .find("400 Bad Request") != std::string::npos);
      CHECK(post_json("/v1/control/optimizations", R"({"deltanet_fast_scan":null})")
                .find("400 Bad Request") != std::string::npos);
      CHECK(http_get_local(cfg.port,
                           "GET /v1/control/optimizations HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .find("405 Method Not Allowed") != std::string::npos);

      // Partial toggle OFF across all 5 runtime controls (zero weight reload!)
      {
        const std::string r_off = post_json(
            "/v1/control/optimizations",
            R"({"frspec_enabled":false,"suffix_spec":false,"suffix_burst":false,"int8_prefill":false,"deltanet_fast_scan":false})");
        CHECK(r_off.find("200 OK") != std::string::npos);
        const size_t pos = r_off.find("\r\n\r\n");
        CHECK(pos != std::string::npos);
        ait::JsonValue oj;
        std::string err;
        CHECK(ait::parse_json(r_off.substr(pos + 4), oj, err));
        CHECK(oj.find("ok")->as_bool() == true);
        const auto* opt = oj.find("optimizations");
        CHECK(opt && opt->find("frspec_available")->as_bool() == true);
        CHECK(opt->find("frspec_enabled")->as_bool() == false);
        CHECK(opt->find("suffix_spec")->as_bool() == false);
        CHECK(opt->find("suffix_burst")->as_bool() == false);
        CHECK(opt->find("int8_prefill")->as_bool() == false);
        CHECK(opt->find("deltanet_fast_scan")->as_bool() == false);

        const auto i8_off = ait::get_int8_prefill_policy();
        CHECK(!i8_off.enabled && !i8_off.dense_w8 && !i8_off.dense_w4 && !i8_off.moe_w4 &&
              !i8_off.index_qk && !i8_off.fused_ar_hc);
        CHECK(ait::get_deltanet_fast_scan_mode() == 0);
      }

      // Partial toggle ON via /api/config/optimizations alias -> preserves dense_w4=false default!
      {
        const std::string r_on = post_json(
            "/api/config/optimizations",
            R"({"frspec_enabled":true,"int8_prefill":true,"deltanet_fast_scan":true})");
        CHECK(r_on.find("200 OK") != std::string::npos);
        const size_t pos = r_on.find("\r\n\r\n");
        CHECK(pos != std::string::npos);
        ait::JsonValue oj;
        std::string err;
        CHECK(ait::parse_json(r_on.substr(pos + 4), oj, err));
        const auto* opt = oj.find("optimizations");
        CHECK(opt && opt->find("frspec_enabled")->as_bool() == true);
        CHECK(opt->find("suffix_spec")->as_bool() == false);  // untouched by partial update!
        CHECK(opt->find("suffix_burst")->as_bool() == false);
        CHECK(opt->find("int8_prefill")->as_bool() == true);
        CHECK(opt->find("deltanet_fast_scan")->as_bool() == true);

        const auto i8_on = ait::get_int8_prefill_policy();
        CHECK(i8_on.enabled && i8_on.dense_w8 && !i8_on.dense_w4 && i8_on.moe_w4 &&
              i8_on.index_qk && i8_on.fused_ar_hc);
        CHECK(ait::get_deltanet_fast_scan_mode() == 1);
      }

      // Verify telemetry snapshot immediately reflects the live toggle state
      {
        const auto snap = telemetry.snapshot();
        CHECK(snap.engine.optimizations.frspec_enabled == true);
        CHECK(snap.engine.optimizations.suffix_spec == false);
        CHECK(snap.engine.optimizations.int8_prefill == true);
        CHECK(snap.engine.optimizations.deltanet_fast_scan == true);
      }

      // Startup-disabled FR-Spec (draft_vocab_size = 0) refuses enabling at runtime
      {
        ait::RuntimeConfig no_frspec_cfg = cfg;
        no_frspec_cfg.draft_vocab_size = 0;
        no_frspec_cfg.draft_vocab_size_explicit = true;
        ait::runtime::ModelRunner r2;
        CHECK(r2.init(no_frspec_cfg, nullptr).is_ok());
        const auto o0 = r2.runtime_optimizations();
        CHECK(!o0.frspec_available && !o0.frspec_enabled && o0.draft_vocab_size == 0);
        ait::runtime::RuntimeOptimizationPatch bad_patch;
        bad_patch.set_frspec_enabled = true;
        bad_patch.frspec_enabled = true;
        ait::EngineOptimizations cur;
        CHECK(!r2.update_optimizations(bad_patch, cur).is_ok());
        CHECK(!cur.frspec_available && !cur.frspec_enabled);
        r2.shutdown();
      }

      ait::set_int8_prefill_policy(saved_i8);
      ait::set_deltanet_fast_scan_mode(saved_dn);
    }
  }

  // Stop server cleanly via SIGINT
  ::kill(::getpid(), SIGINT);
  srv_thread.join();
  runner.shutdown();
  telemetry.stop();
  std::filesystem::remove_all(static_dir);
  std::cout << "[PASS] TelemetryCollector + MtpScheduler + HTTP/SSE Server (16-way concurrent)\n";
}

void test_web_search_parsers_and_ssrf() {
  // 1. Bing RSS XML parser (with CDATA & HTML entities)
  {
    const std::string rss =
        "<rss><channel>"
        "<item><title><![CDATA[Qwen4 &amp; Release Notes]]></title>"
        "<link>https://example.com/qwen4</link>"
        "<description>Fast &lt;b&gt;hybrid&lt;/b&gt; MoE model.</description></item>"
        "<item><title>Duplicate URL</title>"
        "<link>https://example.com/qwen4</link>"
        "<description>Should dedup.</description></item>"
        "</channel></rss>";
    auto res = ait::server::parse_bing_rss_xml(rss, 5);
    CHECK(res.size() == 1);
    CHECK(res[0].title == "Qwen4 & Release Notes");
    CHECK(res[0].url == "https://example.com/qwen4");
    CHECK(res[0].snippet.find("hybrid") != std::string::npos);
  }

  // 2. DuckDuckGo HTML parser (with uddg redirect unwrap)
  {
    const std::string html =
        "<div class=\"result\"><a class=\"result__a\" "
        "href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.example.org%2Fguide&amp;rut=1\">"
        "Guide &amp; Docs</a><a class=\"result__snippet\">Official guide text.</a></div>";
    auto res = ait::server::parse_ddg_html(html, 5);
    CHECK(res.size() == 1);
    CHECK(res[0].url == "https://docs.example.org/guide");
    CHECK(res[0].title == "Guide & Docs");
    CHECK(res[0].snippet == "Official guide text.");
  }

  // 3. Wikipedia OpenSearch JSON parser
  {
    const std::string wj =
        R"(["qwen",["Qwen"],["Large language model family"],["https://en.wikipedia.org/wiki/Qwen"]])";
    auto res = ait::server::parse_wikipedia_opensearch_json(wj, 5);
    CHECK(res.size() == 1);
    CHECK(res[0].title == "Qwen");
    CHECK(res[0].url == "https://en.wikipedia.org/wiki/Qwen");
  }

  // 4. HTML stripper removes script/style and preserves valid UTF-8 on truncation
  {
    const std::string html =
        "<html><head><style>body{color:red}</style><script>alert(1)</script></head>"
        "<body><h1>Hello &amp; 你好世界</h1></body></html>";
    const std::string txt = ait::server::strip_html_to_text(html, 6000);
    CHECK(txt.find("alert") == std::string::npos);
    CHECK(txt.find("color:red") == std::string::npos);
    CHECK(txt == "Hello & 你好世界");
  }

  // 5. Strict SSRF URL guard blocks all private/loopback/link-local/non-http schemes
  {
    const char* kBlocked[] = {
        "file:///etc/passwd",
        "ftp://example.com/a",
        "http://localhost:8080/health",
        "http://127.0.0.1:8080/api/telemetry",
        "http://10.0.0.1/",
        "http://172.16.0.5/",
        "http://192.168.121.3:8080/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]:8080/",
        "http://user:pass@example.com/",
    };
    for (const char* u : kBlocked) {
      std::string h, p, ip, err;
      CHECK(!ait::server::validate_public_fetch_url(u, h, p, ip, err));
      CHECK(!err.empty());
    }
  }
  std::cout << "[PASS] WebSearch parsers (Bing RSS / DDG / Wiki / HTML) & SSRF URL guard\n";
}

void test_frspec_vocab_tables() {
  for (int32_t dv : {32768, 65536, 131072}) {
    constexpr int32_t V = 248320;
    constexpr int32_t V_half = V / 2;
    ait::runtime::FrSpecVocabTables tab;
    CHECK(ait::runtime::build_frspec_vocab_tables(V, dv, "", tab).is_ok());
    CHECK(tab.vocab_size == V);
    CHECK(tab.draft_vocab_size == dv);
    CHECK(static_cast<int32_t>(tab.full_perm.size()) == V);
    CHECK(static_cast<int32_t>(tab.full_inv_perm.size()) == V);
    CHECK(static_cast<int32_t>(tab.draft_perm.size()) == dv);
    CHECK(static_cast<int32_t>(tab.draft_inv_perm.size()) == V);

    std::vector<uint8_t> seen(static_cast<size_t>(V), 0u);
    for (int32_t p = 0; p < V; ++p) {
      const int32_t t = tab.full_perm[static_cast<size_t>(p)];
      CHECK(t >= 0 && t < V);
      CHECK(!seen[static_cast<size_t>(t)]);
      seen[static_cast<size_t>(t)] = 1u;
      CHECK(tab.full_inv_perm[static_cast<size_t>(t)] == p);
    }

    const int32_t d_half = dv / 2;
    int32_t in_shortlist = 0;
    for (int32_t d = 0; d < d_half; ++d) {
      CHECK(tab.draft_perm[static_cast<size_t>(d)] == tab.full_perm[static_cast<size_t>(d)]);
      CHECK(tab.draft_perm[static_cast<size_t>(d_half + d)] ==
            tab.full_perm[static_cast<size_t>(V_half + d)]);
    }
    for (int32_t t = 0; t < V; ++t) {
      const int32_t d = tab.draft_inv_perm[static_cast<size_t>(t)];
      if (d >= 0) {
        CHECK(d < dv);
        CHECK(tab.draft_perm[static_cast<size_t>(d)] == t);
        ++in_shortlist;
      }
    }
    CHECK(in_shortlist == dv);

    // Every special token (248044..248319), single-byte ASCII (0..255),
    // and top CJK token (95726='的', 95744='一', 95761='是') MUST sit inside shortlist!
    for (int32_t sp = 248044; sp < V; ++sp) CHECK(tab.draft_inv_perm[static_cast<size_t>(sp)] >= 0);
    for (int32_t b = 0; b < 256; ++b) CHECK(tab.draft_inv_perm[static_cast<size_t>(b)] >= 0);
    for (int32_t zh : {95726, 95744, 95753, 95759, 95761, 95762, 95772}) {
      CHECK(tab.draft_inv_perm[static_cast<size_t>(zh)] >= 0);
    }
  }

  // Default & CLI flag parsing checks
  {
    ait::RuntimeConfig def_cfg;
    CHECK(def_cfg.draft_vocab_size == 131072u);
    CHECK(!def_cfg.draft_vocab_size_explicit);

    const char* argv_zero[] = {"ait-server", "--draft-vocab-size", "0"};
    ait::RuntimeConfig cfg_zero;
    std::string err;
    CHECK(ait::parse_cli_args(3, const_cast<char**>(argv_zero), cfg_zero, err));
    CHECK(cfg_zero.draft_vocab_size == 0u);
    CHECK(cfg_zero.draft_vocab_size_explicit);

    const char* argv_64k[] = {"ait-server", "--draft-vocab-size", "65536"};
    ait::RuntimeConfig cfg_64k;
    CHECK(ait::parse_cli_args(3, const_cast<char**>(argv_64k), cfg_64k, err));
    CHECK(cfg_64k.draft_vocab_size == 65536u);
    CHECK(cfg_64k.draft_vocab_size_explicit);
  }
  std::cout << "[PASS] FR-Spec vocabulary bijection, prefix balance, CJK/special coverage & CLI\n";
}

void test_suffix_drafter() {
  using namespace ait::runtime;

  // 1. Tier-1 exact match, adaptive length, consensus filter & stop-token truncation
  {
    SuffixDraftConfig cfg;
    cfg.shared_corpus_capacity = 0;  // Isolate Tier-1
    SuffixDrafter drafter(cfg);
    SlotSuffixIndex idx;

    // Simulate a code block followed by a partial edit repeating the block header
    std::vector<int32_t> seq = {
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180,
        999, 998, 997,
        10, 20, 30, 40, 50  // 5-token exact match with prompt prefix!
    };
    idx.append_batch(seq.data(), seq.size());
    SuffixSlotFeedback fb{};
    auto r = drafter.draft(idx, seq.data(), seq.size(), 15, fb);
    CHECK(r.tier == 1);
    CHECK(r.match_len == 5);
    CHECK(r.tokens.size() == 4);  // Cold-start m=5 probes safely at K=4 (M=5)!
    CHECK(r.tokens[0] == 60 && r.tokens[1] == 70 && r.tokens[3] == 90);

    // Hot streak on m=5 scales immediately to K=7 (M=8)!
    SuffixSlotFeedback warm_fb{};
    warm_fb.last_accepted_drafts = 4;
    auto r_warm = drafter.draft(idx, seq.data(), seq.size(), 15, warm_fb);
    CHECK(r_warm.tier == 1 && r_warm.tokens.size() == 7 && r_warm.tokens[6] == 120);

    // Stop token inside continuation truncates cleanly (never drafts past EOS!)
    const int32_t stop_tok = 90;
    auto r_stop = drafter.draft(idx, seq.data(), seq.size(), 15, warm_fb, &stop_tok, 1);
    CHECK(r_stop.tier == 1);
    CHECK(r_stop.tokens.size() == 4);  // 60, 70, 80, 90 (stops right after 90)
    CHECK(r_stop.tokens.back() == 90);

    // Long match + verified hot streak boosts past M=8 cliff straight to K=15 (M=16)!
    std::vector<int32_t> long_seq;
    for (int32_t i = 0; i < 40; ++i) long_seq.push_back(1000 + i);
    long_seq.push_back(5000);
    for (int32_t i = 0; i < 14; ++i) long_seq.push_back(1000 + i);
    idx.clear();
    idx.append_batch(long_seq.data(), long_seq.size());
    SuffixSlotFeedback cold_fb{};
    auto r_cold = drafter.draft(idx, long_seq.data(), long_seq.size(), 15, cold_fb);
    CHECK(r_cold.tier == 1);
    CHECK(r_cold.match_len == 14);
    CHECK(r_cold.tokens.size() == 7);  // Cold start caps at K=7 (M=8) to avoid M>8 cliff

    SuffixSlotFeedback hot_fb{};
    hot_fb.last_accepted_drafts = 7;
    auto r_hot = drafter.draft(idx, long_seq.data(), long_seq.size(), 15, hot_fb);
    CHECK(r_hot.tier == 1);
    CHECK(r_hot.match_len == 14);
    CHECK(r_hot.tokens.size() == 15);  // Verified long streak boosts to K=15 (M=16)!
    CHECK(r_hot.tokens[0] == 1014 && r_hot.tokens[14] == 1028);

    // Weak / ambiguous 3-gram with conflicting continuations MUST NOT trigger (falls back to MTP)
    idx.clear();
    std::vector<int32_t> ambig = {
        1, 2, 3, 101, 201,
        1, 2, 3, 102, 202,
        1, 2, 3, 103, 203,
        1, 2, 3
    };
    idx.append_batch(ambig.data(), ambig.size());
    auto r_ambig = drafter.draft(idx, ambig.data(), ambig.size(), 15, cold_fb);
    CHECK(r_ambig.tokens.empty());

    // Unanimous multi-occurrence 4-gram (agree >= 2, conf >= 0.75) DOES trigger cleanly!
    idx.clear();
    std::vector<int32_t> unan = {
        6, 7, 8, 9, 42, 43, 44, 45,
        900, 901,
        6, 7, 8, 9, 42, 43, 44, 45,
        902, 903,
        6, 7, 8, 9
    };
    idx.append_batch(unan.data(), unan.size());
    auto r_unan = drafter.draft(idx, unan.data(), unan.size(), 15, cold_fb);
    CHECK(r_unan.tier == 1);
    CHECK(r_unan.match_len == 4);
    CHECK(r_unan.agree_count == 2);
    CHECK(r_unan.tokens.size() == 4);
    CHECK(r_unan.tokens[0] == 42 && r_unan.tokens[3] == 45);

    // Single-occurrence 4-gram on cold start MUST NOT false-trigger on novel prose!
    idx.clear();
    std::vector<int32_t> prose_echo = {
        6, 7, 8, 9, 42, 43, 44, 45,
        900, 901, 902,
        6, 7, 8, 9
    };
    idx.append_batch(prose_echo.data(), prose_echo.size());
    auto r_prose = drafter.draft(idx, prose_echo.data(), prose_echo.size(), 15, cold_fb);
    CHECK(r_prose.tokens.empty());
  }

  // 2. Exact O(k) rollback via truncate() & O(1) generation-stamped clear()
  {
    SlotSuffixIndex idx;
    std::vector<int32_t> base = {10, 11, 12, 13, 14, 15, 16, 17};
    idx.append_batch(base.data(), base.size());
    // Append speculative suffix then roll it back!
    std::vector<int32_t> extra = {90, 91, 92, 93, 94, 95, 90, 91, 92, 93};
    idx.append_batch(extra.data(), extra.size());
    CHECK(idx.size() == base.size() + extra.size());
    idx.truncate(base.size());
    CHECK(idx.size() == base.size());

    std::vector<SlotSuffixIndex::Candidate> cands;
    std::vector<int32_t> q_removed = {90, 91, 92, 93};
    CHECK(idx.find_matches(q_removed.data(), q_removed.size(), cands) == 0);
    CHECK(cands.empty());

    // Original base prefix remains 100% intact after rollback!
    std::vector<int32_t> q_base = {10, 11, 12, 13};
    CHECK(idx.find_matches(q_base.data(), q_base.size(), cands) == 4);
    CHECK(!cands.empty() && cands[0].pos == 3);

    // Generation-stamped clear wipes visibility in O(1)
    idx.clear();
    CHECK(idx.empty());
    CHECK(idx.find_matches(q_base.data(), q_base.size(), cands) == 0);
  }

  // 3. Tier-2 SharedSuffixCorpus: doc-boundary isolation, ring LRU eviction, thread safety
  {
    SuffixDraftConfig cfg;
    cfg.shared_corpus_capacity = 64;  // Tiny ring to exercise wrap-around eviction!
    SuffixDrafter drafter(cfg);
    SlotSuffixIndex empty_slot;

    // Document A (20 tokens): 100..119
    std::vector<int32_t> doc_a(20);
    for (int32_t i = 0; i < 20; ++i) doc_a[static_cast<size_t>(i)] = 100 + i;
    // Document B (20 tokens): 200..219
    std::vector<int32_t> doc_b(20);
    for (int32_t i = 0; i < 20; ++i) doc_b[static_cast<size_t>(i)] = 200 + i;
    drafter.ingest_completed_sequence(doc_a.data(), doc_a.size());
    drafter.ingest_completed_sequence(doc_b.data(), doc_b.size());

    // Query tail of Doc A (114..119): continuation MUST stop at Doc A boundary (never bleed into 200..)!
    std::vector<int32_t> q_boundary = {114, 115, 116, 117, 118};
    SuffixSlotFeedback fb{};
    auto r_bnd = drafter.draft(empty_slot, q_boundary.data(), q_boundary.size(), 15, fb);
    CHECK(r_bnd.tokens.empty());  // Only 1 token (119) before doc boundary < min_draft=2!

    // Query middle of Doc A (100..104): matches cleanly via Tier-2 (cold m=5 -> K=4 safe probe)!
    std::vector<int32_t> q_mid = {100, 101, 102, 103, 104};
    auto r_mid = drafter.draft(empty_slot, q_mid.data(), q_mid.size(), 15, fb);
    CHECK(r_mid.tier == 2);
    CHECK(r_mid.match_len == 5);
    CHECK(r_mid.tokens.size() == 4);
    CHECK(r_mid.tokens[0] == 105 && r_mid.tokens[3] == 108);

    // Overwrite ring buffer (> 64 tokens) -> Doc A MUST be cleanly evicted!
    std::vector<int32_t> doc_c(60);
    for (int32_t i = 0; i < 60; ++i) doc_c[static_cast<size_t>(i)] = 300 + i;
    drafter.ingest_completed_sequence(doc_c.data(), doc_c.size());
    auto r_evicted = drafter.draft(empty_slot, q_mid.data(), q_mid.size(), 15, fb);
    CHECK(r_evicted.tokens.empty());

    // Doc C is live and matches cleanly (m=6 -> K=7 directly)!
    std::vector<int32_t> q_c = {310, 311, 312, 313, 314};
    auto r_c = drafter.draft(empty_slot, q_c.data(), q_c.size(), 15, fb);
    CHECK(r_c.tier == 2);
    CHECK(r_c.tokens.size() == 4);
    CHECK(r_c.tokens[0] == 315);

    // Anti-thrashing cooldown after low-yield miss (<=1/4 accepted) raises min_match bar
    drafter.record_outcome(4, 1, fb);
    CHECK(fb.fail_streak == 1);
    auto r_cool = drafter.draft(empty_slot, q_c.data(), q_c.size(), 15, fb);
    CHECK(r_cool.tokens.empty());  // match_len=5 < eff_min_t2=6 during cooldown!
    drafter.record_outcome(7, 5, fb);
    CHECK(fb.fail_streak == 0 && fb.last_accepted_drafts == 5);
  }

  // 4. High-order Burst Escalation Ladder (K=7 -> K=31 [M=32] -> K=63 [M=64]) & Instant Drop-Back
  {
    SuffixDraftConfig cfg;
    cfg.shared_corpus_capacity = 0;  // Isolate Tier-1
    cfg.enable_burst = true;
    cfg.max_draft = 63;
    SuffixDrafter drafter(cfg);
    SlotSuffixIndex idx;

    // Build a 200-token verbatim block followed by a separator and an exact prefix match of 40 tokens.
    std::vector<int32_t> seq;
    for (int32_t i = 0; i < 200; ++i) seq.push_back(2000 + i);
    seq.push_back(9999);
    for (int32_t i = 0; i < 40; ++i) seq.push_back(2000 + i);
    idx.append_batch(seq.data(), seq.size());

    // Cold start (m=40, prev_acc=0): MUST probe safely at K=7, never jump straight to burst!
    SuffixSlotFeedback fb{};
    auto r0 = drafter.draft(idx, seq.data(), seq.size(), 63, fb);
    CHECK(r0.tier == 1 && r0.match_len == 40 && r0.tokens.size() == 7);
    drafter.record_outcome(7, 7, fb);
    CHECK(fb.burst_streak == 1 && fb.last_accepted_drafts == 7 && fb.last_proposed_drafts == 7);

    // Step 2 (prev_acc=7/7 >= 85%, m=40 >= 12): skips redundant 25.4ms K=15 -> K=31 (M=32 burst!)
    auto r1 = drafter.draft(idx, seq.data(), seq.size(), 63, fb);
    CHECK(r1.tier == 1 && r1.tokens.size() == 31);
    CHECK(r1.tokens.front() == 2040 && r1.tokens.back() == 2070);
    drafter.record_outcome(31, 29, fb);  // 29/31 = 93.5% >= 85%, >= 18!
    CHECK(fb.burst_streak == 2);

    // Step 3 (prev_acc=29/31 >= 85%, m=40 >= 24): escalates K=31 -> K=63 (M=64 burst!)
    auto r2 = drafter.draft(idx, seq.data(), seq.size(), 63, fb);
    CHECK(r2.tier == 1 && r2.tokens.size() == 63);
    CHECK(r2.tokens.front() == 2040 && r2.tokens.back() == 2102);

    // Horizon clamp mid-burst (e.g. only 40 tokens left -> dynamic eager K=40, zero wasted truncation!)
    auto r_clamp = drafter.draft(idx, seq.data(), seq.size(), 40, fb);
    CHECK(r_clamp.tier == 1 && r_clamp.tokens.size() == 40);

    // Stop token at position 20 -> 21 tokens (>=20 dynamic eager burst); at position 17 -> 18 tokens snaps to K=15!
    const int32_t stop_burst = 2060;  // offset 20 -> 21 tokens drafted -> stays K=21
    auto r_stop_b = drafter.draft(idx, seq.data(), seq.size(), 63, fb, &stop_burst, 1);
    CHECK(r_stop_b.tier == 1 && r_stop_b.tokens.size() == 21);
    const int32_t stop_graph = 2057;  // offset 17 -> 18 tokens drafted (<20) -> snaps cleanly to K=15!
    auto r_stop_g = drafter.draft(idx, seq.data(), seq.size(), 63, fb, &stop_graph, 1);
    CHECK(r_stop_g.tier == 1 && r_stop_g.tokens.size() == 15);

    // Partial accept break mid-burst (29/63 = 46% < 85%): drops IMMEDIATELY out of burst!
    drafter.record_outcome(63, 29, fb);
    CHECK(fb.burst_streak == 0 && fb.fail_streak == 0);
    auto r_break = drafter.draft(idx, seq.data(), seq.size(), 63, fb);
    CHECK(r_break.tier == 1 && r_break.tokens.size() <= 15);

    // Telemetry counts burst steps/tokens accurately!
    const auto tel = drafter.telemetry();
    CHECK(tel.burst_hits >= 4);
    CHECK(tel.burst_proposed_tokens == 31 + 63);
    CHECK(tel.burst_accepted_tokens == 29 + 29);

    // Disabling burst clamps strictly to K <= 15 even on verified hot streak!
    cfg.enable_burst = false;
    drafter.configure(cfg);
    CHECK(drafter.config().max_draft == 15);
    SuffixSlotFeedback hot_fb{};
    hot_fb.last_accepted_drafts = 31;
    hot_fb.last_proposed_drafts = 31;
    auto r_noburst = drafter.draft(idx, seq.data(), seq.size(), 63, hot_fb);
    CHECK(r_noburst.tier == 1 && r_noburst.tokens.size() == 15);

    // Tier-2 shared corpus stays capped strictly at K <= 15 (match_solo=true bit-exact envelope)
    // even when burst is enabled and feedback is on a verified hot streak!
    SuffixDraftConfig t2_cfg;
    t2_cfg.shared_corpus_capacity = 1ULL << 14;
    t2_cfg.enable_burst = true;
    t2_cfg.max_draft = 63;
    SuffixDrafter t2_drafter(t2_cfg);
    t2_drafter.ingest_completed_sequence(seq.data(), 200);
    SlotSuffixIndex empty_slot;
    std::vector<int32_t> q_t2(seq.begin(), seq.begin() + 40);
    auto r_t2 = t2_drafter.draft(empty_slot, q_t2.data(), q_t2.size(), 63, hot_fb);
    CHECK(r_t2.tier == 2 && r_t2.tokens.size() == 15);
  }

  // 4b. Latency benchmark on 32K-token sequence at K=63 burst (MUST be < 30 us/step!)
  {
    SuffixDraftConfig cfg;
    cfg.shared_corpus_capacity = 1ULL << 16;
    cfg.enable_burst = true;
    cfg.max_draft = 63;
    SuffixDrafter drafter(cfg);
    SlotSuffixIndex idx;
    std::vector<int32_t> big(32768);
    for (size_t i = 0; i < big.size(); ++i) {
      big[i] = static_cast<int32_t>((i * 2654435761ULL >> 16) % 50000);
    }
    // Inject a matching 40-token suffix at tail
    for (int i = 0; i < 40; ++i) {
      big[big.size() - 40 + static_cast<size_t>(i)] = big[4096 + static_cast<size_t>(i)];
    }
    idx.append_batch(big.data(), big.size());

    SuffixSlotFeedback fb{};
    fb.last_accepted_drafts = 31;
    fb.last_proposed_drafts = 31;
    constexpr int kIters = 1000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
      auto r = drafter.draft(idx, big.data(), big.size(), 63, fb);
      CHECK(r.tier == 1 && r.tokens.size() == 63);
    }
    const double avg_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
        static_cast<double>(kIters);
    CHECK(avg_us < 30.0);
    std::cout << "[INFO] SuffixDrafter 32K-tok K=63 burst avg lookup latency: " << avg_us << " us\n";
  }

  // 5. CLI flag parsing (--suffix-spec / --no-suffix-spec / --suffix-burst / --suffix-max-draft)
  {
    ait::RuntimeConfig def_cfg;
    CHECK(def_cfg.enable_suffix_spec);
    CHECK(!def_cfg.enable_suffix_spec_explicit);
    CHECK(def_cfg.enable_suffix_burst);
    CHECK(!def_cfg.enable_suffix_burst_explicit);
    CHECK(def_cfg.suffix_max_draft == 63u);

    const char* argv_off[] = {"ait-server", "--no-suffix-spec", "--no-suffix-burst",
                              "--suffix-max-draft", "7"};
    ait::RuntimeConfig cfg_off;
    std::string err;
    CHECK(ait::parse_cli_args(5, const_cast<char**>(argv_off), cfg_off, err));
    CHECK(!cfg_off.enable_suffix_spec);
    CHECK(cfg_off.enable_suffix_spec_explicit);
    CHECK(!cfg_off.enable_suffix_burst);
    CHECK(cfg_off.enable_suffix_burst_explicit);
    CHECK(cfg_off.suffix_max_draft == 7u);
    CHECK(cfg_off.suffix_max_draft_explicit);

    const char* argv_on[] = {"ait-server", "--suffix-spec", "--suffix-burst",
                             "--suffix-max-draft", "31"};
    ait::RuntimeConfig cfg_on;
    CHECK(ait::parse_cli_args(5, const_cast<char**>(argv_on), cfg_on, err));
    CHECK(cfg_on.enable_suffix_spec);
    CHECK(cfg_on.enable_suffix_spec_explicit);
    CHECK(cfg_on.enable_suffix_burst);
    CHECK(cfg_on.enable_suffix_burst_explicit);
    CHECK(cfg_on.suffix_max_draft == 31u);

    const char* argv_bad[] = {"ait-server", "--suffix-max-draft", "64"};
    ait::RuntimeConfig cfg_bad;
    CHECK(!ait::parse_cli_args(3, const_cast<char**>(argv_bad), cfg_bad, err));
  }

  // 6. Bucket snapping invariants (K<=19 -> CUDA-Graph {2,4,7,15}; K>=20 -> exact dynamic TC burst)
  CHECK(SuffixDrafter::snap_draft_length(2, 63, true) == 2);
  CHECK(SuffixDrafter::snap_draft_length(3, 63, true) == 2);
  CHECK(SuffixDrafter::snap_draft_length(4, 63, true) == 4);
  CHECK(SuffixDrafter::snap_draft_length(5, 63, true) == 4);
  CHECK(SuffixDrafter::snap_draft_length(6, 63, true) == 4);
  CHECK(SuffixDrafter::snap_draft_length(7, 63, true) == 7);
  CHECK(SuffixDrafter::snap_draft_length(11, 63, true) == 7);
  CHECK(SuffixDrafter::snap_draft_length(15, 63, true) == 15);
  CHECK(SuffixDrafter::snap_draft_length(19, 63, true) == 15);
  CHECK(SuffixDrafter::snap_draft_length(20, 63, true) == 20);
  CHECK(SuffixDrafter::snap_draft_length(25, 63, true) == 25);
  CHECK(SuffixDrafter::snap_draft_length(31, 63, true) == 31);
  CHECK(SuffixDrafter::snap_draft_length(50, 63, true) == 50);
  CHECK(SuffixDrafter::snap_draft_length(63, 63, true) == 63);
  CHECK(SuffixDrafter::snap_draft_length(63, 40, true) == 40);
  CHECK(SuffixDrafter::snap_draft_length(15, 10, true) == 7);

  std::cout << "[PASS] CPU SuffixDecoding + Burst (Tier-1/2, K=31/63 ladder, rollback, <30us, CLI)\n";
}

void test_int8_prefill_config_and_policy() {
  // 1. Default RuntimeConfig & CLI flag parsing
  {
    ait::RuntimeConfig def_cfg;
    CHECK(def_cfg.enable_int8_prefill);
    CHECK(!def_cfg.enable_int8_prefill_explicit);

    const char* argv_off[] = {"ait-server", "--no-int8-prefill"};
    ait::RuntimeConfig cfg_off;
    std::string err;
    CHECK(ait::parse_cli_args(2, const_cast<char**>(argv_off), cfg_off, err));
    CHECK(!cfg_off.enable_int8_prefill);
    CHECK(cfg_off.enable_int8_prefill_explicit);

    const char* argv_on[] = {"ait-server", "--int8-prefill"};
    ait::RuntimeConfig cfg_on;
    CHECK(ait::parse_cli_args(2, const_cast<char**>(argv_on), cfg_on, err));
    CHECK(cfg_on.enable_int8_prefill);
    CHECK(cfg_on.enable_int8_prefill_explicit);
  }

  // 2. Env/CLI policy resolution + atomic setter/getter
  {
    const auto saved_pol = ait::get_int8_prefill_policy();
    const char* keys[] = {"AIT_INT8_PREFILL", "AIT_INT8_DENSE", "AIT_INT8_W4_DENSE",
                          "AIT_INT8_MOE", "AIT_INT8_INDEX_QK", "AIT_FUSED_AR_HC"};
    std::vector<std::pair<std::string, std::pair<bool, std::string>>> saved_env;
    for (const char* k : keys) {
      const char* v = std::getenv(k);
      saved_env.push_back({k, {v != nullptr, v ? std::string(v) : std::string()}});
      ::unsetenv(k);
    }

    ait::RuntimeConfig cfg;
    auto p_def = ait::resolve_int8_prefill_policy(cfg);
    CHECK(p_def.enabled && p_def.dense_w8 && !p_def.dense_w4 &&
          p_def.moe_w4 && p_def.index_qk && p_def.fused_ar_hc);

    // Master env disable turns off INT8 compute & fused_ar_hc by default; AIT_FUSED_AR_HC=1 overrides independently
    ::setenv("AIT_INT8_PREFILL", "0", 1);
    auto p_env0 = ait::resolve_int8_prefill_policy(cfg);
    CHECK(!p_env0.enabled && !p_env0.dense_w8 && !p_env0.dense_w4 && !p_env0.moe_w4 &&
          !p_env0.index_qk && !p_env0.fused_ar_hc);
    ::setenv("AIT_FUSED_AR_HC", "1", 1);
    auto p_env0_fused = ait::resolve_int8_prefill_policy(cfg);
    CHECK(!p_env0_fused.enabled && p_env0_fused.fused_ar_hc);

    // Explicit CLI --int8-prefill overrides AIT_INT8_PREFILL=0; AIT_INT8_W4_DENSE=1 enables W4 dense
    cfg.enable_int8_prefill = true;
    cfg.enable_int8_prefill_explicit = true;
    ::setenv("AIT_INT8_W4_DENSE", "1", 1);
    ::setenv("AIT_FUSED_AR_HC", "0", 1);
    auto p_cli_on = ait::resolve_int8_prefill_policy(cfg);
    CHECK(p_cli_on.enabled && p_cli_on.dense_w8 && p_cli_on.dense_w4 &&
          p_cli_on.moe_w4 && p_cli_on.index_qk && !p_cli_on.fused_ar_hc);

    // Explicit CLI --no-int8-prefill overrides AIT_INT8_PREFILL=1
    ::setenv("AIT_INT8_PREFILL", "1", 1);
    cfg.enable_int8_prefill = false;
    cfg.enable_int8_prefill_explicit = true;
    auto p_cli_off = ait::resolve_int8_prefill_policy(cfg);
    CHECK(!p_cli_off.enabled && !p_cli_off.dense_w8 && !p_cli_off.moe_w4 && !p_cli_off.fused_ar_hc);

    ait::set_int8_prefill_policy(p_cli_on);
    auto p_got = ait::get_int8_prefill_policy();
    CHECK(p_got.enabled == p_cli_on.enabled && p_got.dense_w4 == p_cli_on.dense_w4 &&
          p_got.fused_ar_hc == p_cli_on.fused_ar_hc);

    // Restore environment and global policy
    for (const auto& kv : saved_env) {
      if (kv.second.first) ::setenv(kv.first.c_str(), kv.second.second.c_str(), 1);
      else ::unsetenv(kv.first.c_str());
    }
    ait::set_int8_prefill_policy(saved_pol);
  }

  // 3. SuffixDrafter atomic runtime toggle (started disabled/no-burst -> toggled live ON/OFF!)
  {
    ait::runtime::SuffixDraftConfig scfg;
    scfg.enabled = false;
    scfg.enable_burst = false;
    scfg.max_draft = 63;
    ait::runtime::SuffixDrafter drafter(scfg);
    ait::runtime::SlotSuffixIndex sidx;
    std::vector<int32_t> ctx;
    for (int i = 0; i < 120; ++i) ctx.push_back(1000 + i);
    for (int i = 0; i < 32; ++i) ctx.push_back(1000 + i);
    sidx.append_batch(ctx.data(), ctx.size());
    ait::runtime::SuffixSlotFeedback fb;
    fb.last_accepted_drafts = 24;
    fb.last_proposed_drafts = 24;
    fb.fail_streak = 0;

    // Initially disabled -> returns empty draft
    auto d0 = drafter.draft(sidx, ctx.data(), ctx.size(), 63, fb);
    CHECK(d0.tokens.empty());

    // Live toggle suffix ON, burst OFF -> caps at K <= 15
    drafter.set_runtime_toggles(true, false);
    auto d1 = drafter.draft(sidx, ctx.data(), ctx.size(), 63, fb);
    CHECK(!d1.tokens.empty() && d1.tokens.size() <= 15);

    // Live toggle suffix ON, burst ON -> escalates into K=20..63 burst immediately!
    drafter.set_runtime_toggles(true, true);
    auto d2 = drafter.draft(sidx, ctx.data(), ctx.size(), 63, fb);
    CHECK(d2.tokens.size() >= 20 && d2.tokens.size() <= 63);

    // Live toggle suffix OFF -> immediately stops drafting
    drafter.set_runtime_toggles(false, true);
    auto d3 = drafter.draft(sidx, ctx.data(), ctx.size(), 63, fb);
    CHECK(d3.tokens.empty());
  }

  std::cout << "[PASS] INT8 Prefill CLI flags & Int8PrefillPolicy resolution + Suffix live toggles\n";
}

}  // namespace

int main() {
  test_engram_ram_fp8_and_nvme_bf16();
  test_kv_tier_manager();
  test_shared_paged_block_allocator();
  test_kv_tier_manager_multislot();
  test_prefill_checkpoints();
  test_idle_prompt();
  test_radix_prefix_cache();
  test_radix_retirement();
  test_vision_preproc_and_mrope();
  test_vision_formats_tiling_and_safety();
  test_tokenizer_and_stream_parser();
  test_web_search_parsers_and_ssrf();
  test_frspec_vocab_tables();
  test_suffix_drafter();
  test_int8_prefill_config_and_policy();
  test_telemetry_and_http_server();
  std::cout << "[PASS] All @runtime-host unit & HTTP/SSE integration tests passed!\n";
  return 0;
}
