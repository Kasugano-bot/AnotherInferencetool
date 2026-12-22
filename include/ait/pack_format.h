#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "ait/config.h"
#include "ait/tensor.h"

namespace ait {

// ---------------------------------------------------------------------------
// .q4pack Binary Bundle Format Specification (v1)
//
// A single .q4pack directory supports BOTH `--profile speed` and `--profile fidelity`
// without duplicating the 32.2B routed MoE experts:
//   <pack_dir>/
//     manifest.json          ModelConfig + exact tensor directory & checksums
//     gpu0.bin               EP=2 MoE experts [0..127] (W4A16-g128) + Router + Norms + MTP(GPU0)
//     gpu1.bin               EP=2 MoE experts [128..255] (W4A16-g128) + Router + Norms + MTP(GPU1)
//     dense_w4_gpu0.bin      TP=2 Attention + Shared Expert + lm_head (W4A16-g64, --profile speed)
//     dense_w4_gpu1.bin      TP=2 Attention + Shared Expert + lm_head (W4A16-g64, --profile speed)
//     dense_w8_gpu0.bin      TP=2 Attention + Shared Expert + lm_head (W8A16, --profile fidelity)
//     dense_w8_gpu1.bin      TP=2 Attention + Shared Expert + lm_head (W8A16, --profile fidelity)
//     host_embed_bf16.bin    Lossless BF16 Token Embedding (Pinned RAM, 0.947 GiB, 0 VRAM)
//     host_vit_bf16.bin      Lossless BF16 27L Vision Tower (Pinned RAM, 0.832 GiB, streamed into GPU Arena)
//     engram_fp8.bin         Layer-1 PLE/Engram FP8-E4M3 + per-row scales (Pinned RAM, ~19.09 GiB)
//     engram_bf16.bin        Optional lossless BF16 Layer-1 PLE/Engram (38.19 GiB, 4096B aligned for io_uring O_DIRECT)
//
// Marlin sm_86 W4A16 Bit-Packing Invariant (shared by tools/q4pack and src/kernels):
//   - Tile geometry: kMarlinTileK = 16, kMarlinTileN = 64, 32 threads/warp.
//   - Packed tensor shape for weight W[K, N] (transposed from HF [N, K], K % 16 == 0, N % 64 == 0):
//       qweight: [K / 16, N * 2] of uint32_t  (logical [K/16, N/64, 32, 4], unsigned 0..15, zp = 8)
//     For tile (tk, tn), word at offset tn*128 + lane*4 + j (lane in 0..31, col=lane/4, t=lane%4, j in 0..3)
//     enables coalesced 128-bit ld.global.v4.u32 loads per thread. 8 nibbles LSB->MSB:
//       bits  0.. 3 (nib 0): (k = 2*t,     n = 16*j + col)      \-> lop3(q, 0x000f000f) = mma b0 (col0)
//       bits 16..19 (nib 4): (k = 2*t + 1, n = 16*j + col)      /
//       bits  4.. 7 (nib 1): (k = 2*t + 8, n = 16*j + col)      \-> lop3(q>>4, 0x000f000f) = mma b1 (col0)
//       bits 20..23 (nib 5): (k = 2*t + 9, n = 16*j + col)      /
//       bits  8..11 (nib 2): (k = 2*t,     n = 16*j + col + 8)  \-> lop3(q>>8, 0x000f000f) = mma b0 (col1)
//       bits 24..27 (nib 6): (k = 2*t + 1, n = 16*j + col + 8)  /
//       bits 12..15 (nib 3): (k = 2*t + 8, n = 16*j + col + 8)  \-> lop3(q>>12, 0x000f000f) = mma b1 (col1)
//       bits 28..31 (nib 7): (k = 2*t + 9, n = 16*j + col + 8)  /
//   - Scales shape: [K / group_size, N] FP16, permuted within each 64-col tile by
//       scale_perm[8*c + m] = c + 8*m  (c, m in 0..7)
//     so lane i (col = i/4) loads all 8 contiguous scales for its columns at tn*64 + 8*col in 1x 128-bit load.
//   - W8A16 format (--profile fidelity):
//       qweight: row-major [N, K] INT8 (symmetric [-127..127]), scales: [N, K / 128] FP16 (or [N] per-channel).
//   - QuantScheme::None: row-major [N, K] BF16.
// ---------------------------------------------------------------------------

inline constexpr char kPackMagic[8] = {'Q', '4', 'P', 'K', '0', '0', '0', '1'};
inline constexpr uint32_t kPackFormatVersion = 1;
inline constexpr uint32_t kPackPageAlignment = 4096;
inline constexpr uint32_t kMarlinTileK = 16;
inline constexpr uint32_t kMarlinTileN = 64;
inline constexpr uint32_t kMarlinPackFactor = 8;
inline constexpr uint8_t kMarlinNibbleOrder[8] = {0, 2, 4, 6, 1, 3, 5, 7};

enum class ShardKind : uint32_t {
  GpuMoE = 0,
  DenseW4 = 1,
  DenseW8 = 2,
  HostEmbedBf16 = 3,
  HostVitBf16 = 4,
  EngramFp8 = 5,
  EngramBf16 = 6,
};

enum class TensorRole : uint8_t {
  Unknown = 0,
  MoeGateUpQWeight = 1,
  MoeGateUpScales = 2,
  MoeDownQWeight = 3,
  MoeDownScales = 4,
  MoeRouter = 5,
  SharedExpert = 6,
  DeltaNetWeight = 7,
  QsaAttnWeight = 8,
  QsaIndexerWeight = 9,
  NormWeight = 10,
  LmHead = 11,
  MtpWeight = 12,
  TokenEmbed = 13,
  VisionTower = 14,
  EngramTable = 15,
  EngramScales = 16,
  HyperConnection = 17,
  PleProjection = 18,
};

const char* shard_kind_name(ShardKind k);
const char* shard_default_filename(ShardKind k, int gpu_id = -1);

// Fixed 4096-byte binary header at offset 0 of every .q4pack shard file.
// Directly compatible with O_DIRECT aligned reads and zero-copy mmap.
struct alignas(64) PackShardHeader {
  char magic[8];
  uint32_t format_version;
  uint32_t shard_kind;
  int32_t gpu_id;           // 0, 1, or -1 (host/NVMe)
  uint32_t alignment;       // Always 4096
  uint64_t total_file_bytes;
  uint64_t payload_offset;  // Always 4096
  uint64_t payload_bytes;
  uint64_t num_tensors;
  uint64_t header_crc64;    // CRC64-ECMA over bytes [0..offsetof(header_crc64))
  uint32_t marlin_tile_k;   // 16
  uint32_t marlin_tile_n;   // 64
  uint32_t quant_flags;     // Bit 0: AWQ-scaled, Bit 1: symmetric zp=8, Bit 2: FP16 scales (0=BF16)
  uint32_t reserved_u32;
  uint8_t reserved[4096 - 80];
};
static_assert(sizeof(PackShardHeader) == 4096, "PackShardHeader must be exactly one 4096B page");
static_assert(offsetof(PackShardHeader, header_crc64) == 56, "header_crc64 offset must match Python");

// Compute CRC64-ECMA over an arbitrary byte buffer.
uint64_t compute_crc64(const void* data, size_t len);
// Populate header_crc64 in-place.
void finalize_shard_header(PackShardHeader& hdr);
// Validate magic, version, alignment, and CRC64.
Status validate_shard_header(const PackShardHeader& hdr, uint64_t actual_file_size = 0);

struct PackTensorEntry {
  std::string name;
  std::string shard_file;
  uint64_t offset = 0;  // Byte offset from start of shard file (multiple of 256 or 4096)
  uint64_t nbytes = 0;
  DType dtype = DType::BF16;
  QuantScheme quant_scheme = QuantScheme::None;
  int32_t group_size = 0;
  std::vector<int64_t> shape;
  TensorRole role = TensorRole::Unknown;
  int32_t layer_idx = -1;  // -1 for global tensors (embed, lm_head, vision, engram)
  int32_t gpu_id = -1;     // 0, 1, or -1 for host/nvme
};

struct PackShardMeta {
  std::string filename;
  ShardKind kind = ShardKind::GpuMoE;
  int32_t gpu_id = -1;
  uint64_t file_bytes = 0;
  uint64_t payload_bytes = 0;
  uint64_t num_tensors = 0;
  std::string checksum_hex;
};

struct PackManifest {
  uint32_t format_version = kPackFormatVersion;
  std::string pack_dir;
  ModelConfig model_config;
  std::vector<PackShardMeta> shards;
  std::vector<PackTensorEntry> tensors;
  // Keyed by "shard_file::tensor_name" to avoid collisions across gpu0/gpu1 & dense_w4/dense_w8.
  std::unordered_map<std::string, size_t> shard_tensor_index;
  // Secondary lookup by tensor_name -> first matching index (for globally unique tensors).
  std::unordered_map<std::string, size_t> tensor_index;

  const PackTensorEntry* find_tensor(const std::string& shard_file, const std::string& name) const;
  const PackTensorEntry* find_tensor(const std::string& name) const;
  std::vector<const PackTensorEntry*> find_all_tensors(const std::string& name) const;
  const PackShardMeta* find_shard(const std::string& filename) const;
};

// Mmapped read-only view of a single .q4pack shard file.
class MmapShard {
 public:
  MmapShard() = default;
  ~MmapShard();
  MmapShard(const MmapShard&) = delete;
  MmapShard& operator=(const MmapShard&) = delete;
  MmapShard(MmapShard&& other) noexcept;
  MmapShard& operator=(MmapShard&& other) noexcept;

  Status open(const std::string& filepath, bool populate_pages = false);
  void close();

  const PackShardHeader& header() const { return header_; }
  const uint8_t* base_ptr() const { return static_cast<const uint8_t*>(addr_); }
  size_t file_size() const { return file_size_; }
  bool is_open() const { return addr_ != nullptr; }

  // Returns a non-owning TensorView pointing directly into the mmapped region.
  TensorView tensor_view(const PackTensorEntry& entry) const;

 private:
  void* addr_ = nullptr;
  size_t file_size_ = 0;
  int fd_ = -1;
  PackShardHeader header_{};
};

// Top-level .q4pack loader: parses manifest.json, opens host mmap shards, and
// streams GPU shards directly into pre-allocated VRAM buffers via double-buffered pinned staging.
class PackLoader {
 public:
  PackLoader() = default;
  ~PackLoader() = default;

  Status open(const std::string& pack_dir);
  const PackManifest& manifest() const { return manifest_; }

  // Map a shard into virtual address space (host_embed_bf16, host_vit_bf16, engram_fp8, etc.).
  Status mmap_shard(const std::string& filename, MmapShard& out, bool populate = false) const;

  // Stream a shard's payload directly into a contiguous GPU VRAM buffer (base_device_ptr)
  // using double-buffered pinned host staging. Returns byte offset mapping via manifest entries.
  Status load_shard_to_device(const std::string& filename,
                              int device_id,
                              void* dst_device_ptr,
                              size_t dst_capacity_bytes,
                              void* cuda_stream = nullptr) const;

  // Load a shard's payload into a pinned host RAM buffer (e.g. Token Embed, Vision Tower, Engram FP8).
  Status load_shard_to_host(const std::string& filename,
                            void* dst_host_ptr,
                            size_t dst_capacity_bytes) const;

 private:
  PackManifest manifest_;
};

// ---------------------------------------------------------------------------
// HuggingFace .safetensors Reader (zero-copy mmap + JSON header parser)
// ---------------------------------------------------------------------------

struct SafetensorsEntry {
  std::string name;
  DType dtype = DType::BF16;
  std::vector<int64_t> shape;
  uint64_t data_offset = 0;  // Offset from start of file (already includes 8 + header_len)
  uint64_t nbytes = 0;
};

class SafetensorsReader {
 public:
  SafetensorsReader() = default;
  ~SafetensorsReader();
  SafetensorsReader(const SafetensorsReader&) = delete;
  SafetensorsReader& operator=(const SafetensorsReader&) = delete;

  Status open(const std::string& filepath);
  void close();

  const std::vector<SafetensorsEntry>& entries() const { return entries_; }
  const SafetensorsEntry* find(const std::string& name) const;
  const uint8_t* tensor_data(const SafetensorsEntry& entry) const;
  TensorView tensor_view(const SafetensorsEntry& entry) const;

 private:
  void* addr_ = nullptr;
  size_t file_size_ = 0;
  int fd_ = -1;
  uint64_t payload_base_ = 0;
  std::vector<SafetensorsEntry> entries_;
  std::unordered_map<std::string, size_t> index_;
};

}  // namespace ait
