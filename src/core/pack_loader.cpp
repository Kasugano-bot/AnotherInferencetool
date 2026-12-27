#include "ait/pack_format.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ait/json.h"

namespace ait {

const char* shard_kind_name(ShardKind k) {
  switch (k) {
    case ShardKind::GpuMoE: return "gpu_moe";
    case ShardKind::DenseW4: return "dense_w4";
    case ShardKind::DenseW8: return "dense_w8";
    case ShardKind::HostEmbedBf16: return "host_embed_bf16";
    case ShardKind::HostVitBf16: return "host_vit_bf16";
    case ShardKind::EngramFp8: return "engram_fp8";
    case ShardKind::EngramBf16: return "engram_bf16";
  }
  return "unknown";
}

const char* shard_default_filename(ShardKind k, int gpu_id) {
  switch (k) {
    case ShardKind::GpuMoE: return (gpu_id == 1) ? "gpu1.bin" : "gpu0.bin";
    case ShardKind::DenseW4: return (gpu_id == 1) ? "dense_w4_gpu1.bin" : "dense_w4_gpu0.bin";
    case ShardKind::DenseW8: return (gpu_id == 1) ? "dense_w8_gpu1.bin" : "dense_w8_gpu0.bin";
    case ShardKind::HostEmbedBf16: return "host_embed_bf16.bin";
    case ShardKind::HostVitBf16: return "host_vit_bf16.bin";
    case ShardKind::EngramFp8: return "engram_fp8.bin";
    case ShardKind::EngramBf16: return "engram_bf16.bin";
  }
  return "";
}

namespace {

bool parse_shard_kind(const std::string& s, ShardKind& out) {
  if (s == "gpu_moe") { out = ShardKind::GpuMoE; return true; }
  if (s == "dense_w4") { out = ShardKind::DenseW4; return true; }
  if (s == "dense_w8") { out = ShardKind::DenseW8; return true; }
  if (s == "host_embed_bf16") { out = ShardKind::HostEmbedBf16; return true; }
  if (s == "host_vit_bf16") { out = ShardKind::HostVitBf16; return true; }
  if (s == "engram_fp8") { out = ShardKind::EngramFp8; return true; }
  if (s == "engram_bf16") { out = ShardKind::EngramBf16; return true; }
  return false;
}

TensorRole parse_tensor_role(const std::string& s) {
  if (s == "moe_gate_up_qweight") return TensorRole::MoeGateUpQWeight;
  if (s == "moe_gate_up_scales") return TensorRole::MoeGateUpScales;
  if (s == "moe_down_qweight") return TensorRole::MoeDownQWeight;
  if (s == "moe_down_scales") return TensorRole::MoeDownScales;
  if (s == "moe_router") return TensorRole::MoeRouter;
  if (s == "shared_expert") return TensorRole::SharedExpert;
  if (s == "deltanet_weight") return TensorRole::DeltaNetWeight;
  if (s == "qsa_attn_weight") return TensorRole::QsaAttnWeight;
  if (s == "qsa_indexer_weight") return TensorRole::QsaIndexerWeight;
  if (s == "norm_weight") return TensorRole::NormWeight;
  if (s == "lm_head") return TensorRole::LmHead;
  if (s == "mtp_weight") return TensorRole::MtpWeight;
  if (s == "token_embed") return TensorRole::TokenEmbed;
  if (s == "vision_tower") return TensorRole::VisionTower;
  if (s == "engram_table") return TensorRole::EngramTable;
  if (s == "engram_scales") return TensorRole::EngramScales;
  if (s == "hyper_connection") return TensorRole::HyperConnection;
  if (s == "ple_projection") return TensorRole::PleProjection;
  return TensorRole::Unknown;
}

std::string join_path(const std::string& dir, const std::string& file) {
  if (dir.empty()) return file;
  if (dir.back() == '/') return dir + file;
  return dir + "/" + file;
}

}  // namespace

// Non-reflected CRC64-ECMA, initial value 0. Slicing by 8 keeps the file
// format unchanged while avoiding 64 serial feedback steps per 8 bytes of KV.
uint64_t compute_crc64(const void* data, size_t len) {
  static constexpr auto table = [] {
    std::array<std::array<uint64_t, 256>, 8> t{};
    for (size_t i = 0; i < 256; ++i) {
      uint64_t v = static_cast<uint64_t>(i) << 56;
      for (int bit = 0; bit < 8; ++bit) {
        v = (v << 1) ^ ((v >> 63) ? 0x42F0E1EBA9EA3693ULL : 0ULL);
      }
      t[0][i] = v;
    }
    for (size_t n = 1; n < t.size(); ++n) {
      for (size_t i = 0; i < 256; ++i) {
        const uint64_t v = t[n - 1][i];
        t[n][i] = (v << 8) ^ t[0][v >> 56];
      }
    }
    return t;
  }();
  const auto* bytes = static_cast<const uint8_t*>(data);
  uint64_t crc = 0;
  while (len >= 8) {
    uint64_t word;
    std::memcpy(&word, bytes, sizeof(word));
    if constexpr (std::endian::native == std::endian::little) word = __builtin_bswap64(word);
    const uint64_t x = crc ^ word;
    crc = table[7][x >> 56] ^ table[6][(x >> 48) & 255] ^
          table[5][(x >> 40) & 255] ^ table[4][(x >> 32) & 255] ^
          table[3][(x >> 24) & 255] ^ table[2][(x >> 16) & 255] ^
          table[1][(x >> 8) & 255] ^ table[0][x & 255];
    bytes += 8;
    len -= 8;
  }
  for (size_t i = 0; i < len; ++i) crc = (crc << 8) ^ table[0][(crc >> 56) ^ bytes[i]];
  return crc;
}

void finalize_shard_header(PackShardHeader& hdr) {
  std::memcpy(hdr.magic, kPackMagic, sizeof(kPackMagic));
  hdr.format_version = kPackFormatVersion;
  if (hdr.alignment == 0) hdr.alignment = kPackPageAlignment;
  if (hdr.payload_offset == 0) hdr.payload_offset = kPackPageAlignment;
  if (hdr.marlin_tile_k == 0) hdr.marlin_tile_k = kMarlinTileK;
  if (hdr.marlin_tile_n == 0) hdr.marlin_tile_n = kMarlinTileN;
  hdr.header_crc64 = compute_crc64(&hdr, offsetof(PackShardHeader, header_crc64));
}

Status validate_shard_header(const PackShardHeader& hdr, uint64_t actual_file_size) {
  if (std::memcmp(hdr.magic, kPackMagic, sizeof(kPackMagic)) != 0) {
    return Status::error("Invalid .q4pack shard magic");
  }
  if (hdr.format_version != kPackFormatVersion) {
    return Status::error("Unsupported .q4pack format_version: " +
                         std::to_string(hdr.format_version));
  }
  if (hdr.alignment != kPackPageAlignment || hdr.payload_offset != kPackPageAlignment) {
    return Status::error("Unexpected .q4pack alignment/payload_offset (must be 4096)");
  }
  const uint64_t expected_crc = compute_crc64(&hdr, offsetof(PackShardHeader, header_crc64));
  if (hdr.header_crc64 != expected_crc) {
    return Status::error("Corrupt .q4pack header CRC64 mismatch");
  }
  if (actual_file_size > 0 && actual_file_size < hdr.payload_offset + hdr.payload_bytes) {
    return Status::error("Truncated .q4pack shard file");
  }
  return Status::ok();
}

std::string shard_tensor_key(const std::string& shard_file, const std::string& name) {
  return shard_file + "::" + name;
}

const PackTensorEntry* PackManifest::find_tensor(const std::string& shard_file,
                                                 const std::string& name) const {
  auto it = shard_tensor_index.find(shard_tensor_key(shard_file, name));
  if (it == shard_tensor_index.end()) return nullptr;
  return &tensors[it->second];
}

const PackTensorEntry* PackManifest::find_tensor(const std::string& name) const {
  auto it = tensor_index.find(name);
  if (it == tensor_index.end()) return nullptr;
  return &tensors[it->second];
}

std::vector<const PackTensorEntry*> PackManifest::find_all_tensors(const std::string& name) const {
  std::vector<const PackTensorEntry*> out;
  for (const auto& t : tensors) {
    if (t.name == name) out.push_back(&t);
  }
  return out;
}

const PackShardMeta* PackManifest::find_shard(const std::string& filename) const {
  for (const auto& s : shards) {
    if (s.filename == filename) return &s;
  }
  return nullptr;
}

// ---------------------------------------------------------------------------
// MmapShard
// ---------------------------------------------------------------------------

MmapShard::~MmapShard() { close(); }

MmapShard::MmapShard(MmapShard&& other) noexcept
    : addr_(other.addr_), file_size_(other.file_size_), fd_(other.fd_), header_(other.header_) {
  other.addr_ = nullptr;
  other.file_size_ = 0;
  other.fd_ = -1;
}

MmapShard& MmapShard::operator=(MmapShard&& other) noexcept {
  if (this != &other) {
    close();
    addr_ = other.addr_;
    file_size_ = other.file_size_;
    fd_ = other.fd_;
    header_ = other.header_;
    other.addr_ = nullptr;
    other.file_size_ = 0;
    other.fd_ = -1;
  }
  return *this;
}

Status MmapShard::open(const std::string& filepath, bool populate_pages) {
  close();
  fd_ = ::open(filepath.c_str(), O_RDONLY);
  if (fd_ < 0) {
    return Status::error("Failed to open shard '" + filepath + "': " + std::strerror(errno), errno);
  }
  struct stat st{};
  if (::fstat(fd_, &st) != 0) {
    int e = errno;
    close();
    return Status::error("fstat failed on '" + filepath + "': " + std::strerror(e), e);
  }
  if (static_cast<size_t>(st.st_size) < sizeof(PackShardHeader)) {
    close();
    return Status::error("Shard file smaller than 4096B header: " + filepath);
  }
  file_size_ = static_cast<size_t>(st.st_size);
  int flags = MAP_PRIVATE;
#if defined(MAP_POPULATE)
  if (populate_pages) flags |= MAP_POPULATE;
#else
  (void)populate_pages;
#endif
  void* p = ::mmap(nullptr, file_size_, PROT_READ, flags, fd_, 0);
  if (p == MAP_FAILED) {
    int e = errno;
    close();
    return Status::error("mmap failed on '" + filepath + "': " + std::strerror(e), e);
  }
  addr_ = p;
  std::memcpy(&header_, addr_, sizeof(PackShardHeader));
  auto vst = validate_shard_header(header_, file_size_);
  if (!vst) {
    close();
    return vst;
  }
  return Status::ok();
}

void MmapShard::close() {
  if (addr_) {
    ::munmap(addr_, file_size_);
    addr_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  file_size_ = 0;
}

TensorView MmapShard::tensor_view(const PackTensorEntry& entry) const {
  if (!addr_ || entry.offset + entry.nbytes > file_size_) {
    return TensorView{};
  }
  TensorView v;
  v.data = const_cast<uint8_t*>(base_ptr() + entry.offset);
  v.dtype = entry.dtype;
  v.mem_space = MemorySpace::MmapFile;
  v.device_id = static_cast<int8_t>(entry.gpu_id);
  v.ndim = static_cast<uint8_t>(std::min<size_t>(entry.shape.size(), 5));
  for (uint8_t i = 0; i < v.ndim; ++i) v.shape[i] = entry.shape[i];
  int64_t stride = 1;
  for (int i = static_cast<int>(v.ndim) - 1; i >= 0; --i) {
    v.strides[i] = stride;
    stride *= v.shape[i];
  }
  return v;
}

// ---------------------------------------------------------------------------
// PackLoader
// ---------------------------------------------------------------------------

Status PackLoader::open(const std::string& pack_dir) {
  manifest_ = PackManifest{};
  manifest_.pack_dir = pack_dir;

  const std::string manifest_path = join_path(pack_dir, "manifest.json");
  JsonValue root;
  std::string err;
  if (!parse_json_file(manifest_path, root, err)) {
    return Status::error("Failed to parse manifest.json: " + err);
  }
  if (!root.is_object()) {
    return Status::error("manifest.json root must be a JSON object");
  }

  if (const auto* fv = root.find("format_version"); fv && fv->is_number()) {
    manifest_.format_version = static_cast<uint32_t>(fv->as_int());
  }
  if (manifest_.format_version != kPackFormatVersion) {
    return Status::error("Unsupported manifest format_version");
  }

  // Load HF config.json from pack_dir if present, then override with manifest.model_config fields.
  const std::string hf_cfg = join_path(pack_dir, "config.json");
  if (::access(hf_cfg.c_str(), R_OK) == 0) {
    std::string cfg_err;
    load_model_config_from_hf_json(hf_cfg, manifest_.model_config, cfg_err);
  }
  if (const auto* mc = root.find("model_config"); mc && mc->is_object()) {
    auto& m = manifest_.model_config;
    if (const auto* v = mc->find("num_hidden_layers")) m.num_hidden_layers = static_cast<int32_t>(v->as_int(m.num_hidden_layers));
    if (const auto* v = mc->find("hidden_size")) m.hidden_size = static_cast<int32_t>(v->as_int(m.hidden_size));
    if (const auto* v = mc->find("vocab_size")) m.vocab_size = static_cast<int32_t>(v->as_int(m.vocab_size));
    if (const auto* v = mc->find("num_experts")) m.num_experts = static_cast<int32_t>(v->as_int(m.num_experts));
    if (const auto* v = mc->find("num_experts_per_tok")) m.num_experts_per_tok = static_cast<int32_t>(v->as_int(m.num_experts_per_tok));
    if (const auto* v = mc->find("moe_intermediate_size")) m.moe_intermediate_size = static_cast<int32_t>(v->as_int(m.moe_intermediate_size));
    if (const auto* v = mc->find("shared_expert_intermediate_size")) m.shared_expert_intermediate_size = static_cast<int32_t>(v->as_int(m.shared_expert_intermediate_size));
    m.ensure_default_layer_types();
  }

  if (const auto* shards = root.find("shards"); shards && shards->is_array()) {
    for (const auto& s : shards->as_array()) {
      PackShardMeta meta;
      meta.filename = s.find("filename") ? s.find("filename")->as_string_or("") : "";
      if (const auto* k = s.find("kind")) parse_shard_kind(k->as_string_or(""), meta.kind);
      if (const auto* g = s.find("gpu_id")) meta.gpu_id = static_cast<int32_t>(g->as_int(-1));
      if (const auto* fb = s.find("file_bytes")) meta.file_bytes = fb->as_uint(0);
      if (const auto* pb = s.find("payload_bytes")) meta.payload_bytes = pb->as_uint(0);
      if (const auto* nt = s.find("num_tensors")) meta.num_tensors = nt->as_uint(0);
      if (const auto* ck = s.find("checksum")) meta.checksum_hex = ck->as_string_or("");
      manifest_.shards.push_back(std::move(meta));
    }
  }

  if (const auto* tensors = root.find("tensors"); tensors && tensors->is_array()) {
    manifest_.tensors.reserve(tensors->as_array().size());
    for (const auto& t : tensors->as_array()) {
      PackTensorEntry entry;
      entry.name = t.find("name") ? t.find("name")->as_string_or("") : "";
      entry.shard_file = t.find("shard") ? t.find("shard")->as_string_or("") : "";
      entry.offset = t.find("offset") ? t.find("offset")->as_uint(0) : 0;
      entry.nbytes = t.find("nbytes") ? t.find("nbytes")->as_uint(0) : 0;
      if (const auto* dt = t.find("dtype")) parse_dtype(dt->as_string_or("BF16"), entry.dtype);
      if (const auto* qs = t.find("quant_scheme")) parse_quant_scheme(qs->as_string_or("none"), entry.quant_scheme);
      if (const auto* gs = t.find("group_size")) entry.group_size = static_cast<int32_t>(gs->as_int(0));
      if (const auto* r = t.find("role")) entry.role = parse_tensor_role(r->as_string_or(""));
      if (const auto* li = t.find("layer_idx")) entry.layer_idx = static_cast<int32_t>(li->as_int(-1));
      if (const auto* gi = t.find("gpu_id")) entry.gpu_id = static_cast<int32_t>(gi->as_int(-1));
      if (const auto* sh = t.find("shape"); sh && sh->is_array()) {
        for (const auto& d : sh->as_array()) entry.shape.push_back(d.as_int(0));
      }
      const size_t idx = manifest_.tensors.size();
      manifest_.shard_tensor_index[entry.shard_file + "::" + entry.name] = idx;
      if (manifest_.tensor_index.find(entry.name) == manifest_.tensor_index.end()) {
        manifest_.tensor_index[entry.name] = idx;
      }
      manifest_.tensors.push_back(std::move(entry));
    }
  }

  return Status::ok();
}

Status PackLoader::mmap_shard(const std::string& filename, MmapShard& out, bool populate) const {
  return out.open(join_path(manifest_.pack_dir, filename), populate);
}

Status PackLoader::load_shard_to_host(const std::string& filename,
                                      void* dst_host_ptr,
                                      size_t dst_capacity_bytes) const {
  if (!dst_host_ptr) return Status::error("dst_host_ptr is null");
  const std::string path = join_path(manifest_.pack_dir, filename);
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return Status::error("Failed to open shard '" + path + "': " + std::strerror(errno), errno);
  }
  PackShardHeader hdr{};
  ssize_t hread = ::pread(fd, &hdr, sizeof(hdr), 0);
  if (hread != static_cast<ssize_t>(sizeof(hdr))) {
    ::close(fd);
    return Status::error("Failed to read 4096B shard header: " + path);
  }
  struct stat st{};
  ::fstat(fd, &st);
  auto vst = validate_shard_header(hdr, static_cast<uint64_t>(st.st_size));
  if (!vst) {
    ::close(fd);
    return vst;
  }
  if (hdr.payload_bytes > dst_capacity_bytes) {
    ::close(fd);
    return Status::error("Host buffer too small for shard " + filename);
  }
  uint8_t* dst = static_cast<uint8_t*>(dst_host_ptr);
  uint64_t remaining = hdr.payload_bytes;
  uint64_t file_off = hdr.payload_offset;
  while (remaining > 0) {
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(remaining, 64ULL * 1024 * 1024));
    ssize_t n = ::pread(fd, dst, chunk, static_cast<off_t>(file_off));
    if (n <= 0) {
      int e = errno;
      ::close(fd);
      return Status::error("Short read on shard '" + path + "': " + std::strerror(e), e);
    }
    dst += n;
    file_off += static_cast<uint64_t>(n);
    remaining -= static_cast<uint64_t>(n);
  }
  ::close(fd);
  return Status::ok();
}

Status PackLoader::load_shard_to_device(const std::string& filename,
                                        int device_id,
                                        void* dst_device_ptr,
                                        size_t dst_capacity_bytes,
                                        void* cuda_stream) const {
  if (!dst_device_ptr) return Status::error("dst_device_ptr is null");
  auto st = cuda_set_device(device_id);
  if (!st) return st;

  const std::string path = join_path(manifest_.pack_dir, filename);
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return Status::error("Failed to open shard '" + path + "': " + std::strerror(errno), errno);
  }
  PackShardHeader hdr{};
  if (::pread(fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) {
    ::close(fd);
    return Status::error("Failed to read 4096B shard header: " + path);
  }
  struct stat fs{};
  ::fstat(fd, &fs);
  st = validate_shard_header(hdr, static_cast<uint64_t>(fs.st_size));
  if (!st) {
    ::close(fd);
    return st;
  }
  if (hdr.payload_bytes > dst_capacity_bytes) {
    ::close(fd);
    return Status::error("Device VRAM buffer too small for shard " + filename);
  }

  // Double-buffered 32 MiB pinned host staging for full Gen4 NVMe -> PCIe 4.0 overlap.
  constexpr size_t kStageBytes = 32ULL * 1024 * 1024;
  PinnedHostPool staging_pool;
  PinnedHostPool::Allocation bufs[2];
  for (int i = 0; i < 2; ++i) {
    st = staging_pool.allocate(kStageBytes, false, "pack_stage", bufs[i]);
    if (!st) {
      ::close(fd);
      return st;
    }
  }
  CudaEvent done_ev[2];
  for (int i = 0; i < 2; ++i) {
    st = done_ev[i].create(device_id, false);
    if (!st) {
      ::close(fd);
      return st;
    }
  }

  uint64_t remaining = hdr.payload_bytes;
  uint64_t file_off = hdr.payload_offset;
  uint64_t dev_off = 0;
  int slot = 0;
  bool slot_in_flight[2] = {false, false};

  CudaStream local_stream;
  void* stream_handle = cuda_stream;
  if (!stream_handle) {
    st = local_stream.create(device_id, false);
    if (!st) {
      ::close(fd);
      return st;
    }
    stream_handle = local_stream.native_handle();
  }

  while (remaining > 0) {
    if (slot_in_flight[slot]) {
      st = done_ev[slot].synchronize();
      if (!st) {
        ::close(fd);
        return st;
      }
      slot_in_flight[slot] = false;
    }
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(remaining, kStageBytes));
    uint8_t* stage_ptr = static_cast<uint8_t*>(bufs[slot].host_ptr);
    size_t read_done = 0;
    while (read_done < chunk) {
      ssize_t n = ::pread(fd, stage_ptr + read_done, chunk - read_done,
                          static_cast<off_t>(file_off + read_done));
      if (n <= 0) {
        int e = errno;
        ::close(fd);
        return Status::error("Short read streaming shard '" + path + "': " + std::strerror(e), e);
      }
      read_done += static_cast<size_t>(n);
    }

    st = cuda_memcpy_async(static_cast<uint8_t*>(dst_device_ptr) + dev_off,
                           stage_ptr, chunk,
                           MemorySpace::Device, MemorySpace::PinnedHost,
                           stream_handle);
    if (!st) {
      for (int i = 0; i < 2; ++i) {
        if (slot_in_flight[i]) done_ev[i].synchronize();
      }
      ::close(fd);
      return st;
    }
    // Always record completion event on the active stream (caller-supplied OR local)
    // to prevent DMA overwrite on buffer reuse and prevent UAF when staging_pool frees memory!
    st = done_ev[slot].record_raw(stream_handle);
    if (!st) {
      ::close(fd);
      return st;
    }
    slot_in_flight[slot] = true;

    file_off += chunk;
    dev_off += chunk;
    remaining -= chunk;
    slot ^= 1;
  }

  // Wait for ALL in-flight async copies to complete before staging_pool releases pinned host buffers!
  for (int i = 0; i < 2; ++i) {
    if (slot_in_flight[i]) {
      Status sync_st = done_ev[i].synchronize();
      if (st && !sync_st) st = sync_st;
    }
  }
  ::close(fd);
  return st;
}

// ---------------------------------------------------------------------------
// SafetensorsReader
// ---------------------------------------------------------------------------

SafetensorsReader::~SafetensorsReader() { close(); }

Status SafetensorsReader::open(const std::string& filepath) {
  close();
  fd_ = ::open(filepath.c_str(), O_RDONLY);
  if (fd_ < 0) {
    return Status::error("Failed to open safetensors '" + filepath + "': " + std::strerror(errno),
                         errno);
  }
  struct stat st{};
  if (::fstat(fd_, &st) != 0) {
    int e = errno;
    close();
    return Status::error("fstat failed: " + std::string(std::strerror(e)), e);
  }
  file_size_ = static_cast<size_t>(st.st_size);
  if (file_size_ < 8) {
    close();
    return Status::error("Safetensors file too small: " + filepath);
  }
  void* p = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (p == MAP_FAILED) {
    int e = errno;
    close();
    return Status::error("mmap failed: " + std::string(std::strerror(e)), e);
  }
  addr_ = p;

  uint64_t header_len = 0;
  std::memcpy(&header_len, addr_, sizeof(uint64_t));
  if (header_len == 0 || 8 + header_len > file_size_) {
    close();
    return Status::error("Invalid safetensors header length in: " + filepath);
  }
  payload_base_ = 8 + header_len;

  std::string header_json(static_cast<const char*>(addr_) + 8, static_cast<size_t>(header_len));
  JsonValue root;
  std::string err;
  if (!parse_json(header_json, root, err) || !root.is_object()) {
    close();
    return Status::error("Failed to parse safetensors JSON header: " + err);
  }

  for (const auto& [name, val] : root.as_object()) {
    if (name == "__metadata__" || !val.is_object()) continue;
    SafetensorsEntry entry;
    entry.name = name;
    if (const auto* dt = val.find("dtype")) {
      if (!parse_dtype(dt->as_string_or(""), entry.dtype)) {
        entry.dtype = DType::UINT8;
      }
    }
    if (const auto* sh = val.find("shape"); sh && sh->is_array()) {
      for (const auto& d : sh->as_array()) entry.shape.push_back(d.as_int(0));
    }
    if (const auto* offs = val.find("data_offsets"); offs && offs->is_array() &&
        offs->as_array().size() == 2) {
      const uint64_t begin = offs->as_array()[0].as_uint(0);
      const uint64_t end = offs->as_array()[1].as_uint(0);
      if (end < begin || payload_base_ + end > file_size_) {
        close();
        return Status::error("Out-of-bounds safetensors data_offsets for: " + name);
      }
      entry.data_offset = payload_base_ + begin;
      entry.nbytes = end - begin;
    }
    const size_t idx = entries_.size();
    index_[entry.name] = idx;
    entries_.push_back(std::move(entry));
  }

  return Status::ok();
}

void SafetensorsReader::close() {
  if (addr_) {
    ::munmap(addr_, file_size_);
    addr_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  file_size_ = 0;
  payload_base_ = 0;
  entries_.clear();
  index_.clear();
}

const SafetensorsEntry* SafetensorsReader::find(const std::string& name) const {
  auto it = index_.find(name);
  if (it == index_.end()) return nullptr;
  return &entries_[it->second];
}

const uint8_t* SafetensorsReader::tensor_data(const SafetensorsEntry& entry) const {
  if (!addr_ || entry.data_offset + entry.nbytes > file_size_) return nullptr;
  return static_cast<const uint8_t*>(addr_) + entry.data_offset;
}

TensorView SafetensorsReader::tensor_view(const SafetensorsEntry& entry) const {
  const uint8_t* ptr = tensor_data(entry);
  if (!ptr) return TensorView{};
  TensorView v;
  v.data = const_cast<uint8_t*>(ptr);
  v.dtype = entry.dtype;
  v.mem_space = MemorySpace::MmapFile;
  v.device_id = -1;
  v.ndim = static_cast<uint8_t>(std::min<size_t>(entry.shape.size(), 5));
  for (uint8_t i = 0; i < v.ndim; ++i) v.shape[i] = entry.shape[i];
  int64_t stride = 1;
  for (int i = static_cast<int>(v.ndim) - 1; i >= 0; --i) {
    v.strides[i] = stride;
    stride *= v.shape[i];
  }
  return v;
}

}  // namespace ait
