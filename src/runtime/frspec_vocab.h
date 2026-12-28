#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "ait/tensor.h"

namespace ait::runtime {

// Frequency-ranked vocabulary permutation tables for zero-extra-VRAM FR-Spec MTP drafting.
//
// Invariant:
//   - full_perm[p] maps permuted global logit index p in [0..V-1] -> original token ID t.
//     GPU 0 owns p in [0 .. V/2 - 1] (local row p);
//     GPU 1 owns p in [V/2 .. V - 1] (local row p - V/2).
//   - full_inv_perm[t] == p (exact inverse bijection).
//   - Top V_draft ranked tokens are split 50/50 at the prefix [0 .. V_draft/2 - 1] of EACH GPU:
//       draft_perm[d]                 == full_perm[d]                     for d in [0 .. V_draft/2 - 1]
//       draft_perm[V_draft/2 + d]     == full_perm[V/2 + d]               for d in [0 .. V_draft/2 - 1]
//   - draft_inv_perm[t] == draft logit index d in [0 .. V_draft - 1], or -1 if t is outside shortlist.
struct FrSpecVocabTables {
  int32_t vocab_size = 0;
  int32_t draft_vocab_size = 0;
  std::vector<int32_t> full_perm;       // [vocab_size]
  std::vector<int32_t> full_inv_perm;   // [vocab_size]
  std::vector<int32_t> draft_perm;      // [draft_vocab_size]
  std::vector<int32_t> draft_inv_perm;  // [vocab_size]
};

namespace detail {

inline bool is_valid_utf8_bytes(const uint8_t* data, size_t len) {
  size_t i = 0;
  while (i < len) {
    const uint8_t c = data[i];
    if (c < 0x80u) {
      ++i;
    } else if ((c & 0xE0u) == 0xC0u) {
      if (i + 1 >= len || (data[i + 1] & 0xC0u) != 0x80u || c < 0xC2u) return false;
      i += 2;
    } else if ((c & 0xF0u) == 0xE0u) {
      if (i + 2 >= len || (data[i + 1] & 0xC0u) != 0x80u || (data[i + 2] & 0xC0u) != 0x80u) {
        return false;
      }
      const uint32_t cp = ((static_cast<uint32_t>(c & 0x0Fu) << 12) |
                           (static_cast<uint32_t>(data[i + 1] & 0x3Fu) << 6) |
                           static_cast<uint32_t>(data[i + 2] & 0x3Fu));
      if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
      i += 3;
    } else if ((c & 0xF8u) == 0xF0u) {
      if (i + 3 >= len || (data[i + 1] & 0xC0u) != 0x80u || (data[i + 2] & 0xC0u) != 0x80u ||
          (data[i + 3] & 0xC0u) != 0x80u) {
        return false;
      }
      const uint32_t cp = ((static_cast<uint32_t>(c & 0x07u) << 18) |
                           (static_cast<uint32_t>(data[i + 1] & 0x3Fu) << 12) |
                           (static_cast<uint32_t>(data[i + 2] & 0x3Fu) << 6) |
                           static_cast<uint32_t>(data[i + 3] & 0x3Fu));
      if (cp < 0x10000u || cp > 0x10FFFFu) return false;
      i += 4;
    } else {
      return false;
    }
  }
  return true;
}

inline int b64_decode_nibble(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+' || c == '-') return 62;
  if (c == '/' || c == '_') return 63;
  return -1;
}

inline bool decode_base64_token(const std::string& b64, std::vector<uint8_t>& out) {
  out.clear();
  uint32_t acc = 0;
  int bits = 0;
  for (unsigned char c : b64) {
    if (c == '=') break;
    const int v = b64_decode_nibble(c);
    if (v < 0) return false;
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
    }
  }
  return true;
}

// Optionally scan <pack_dir>/tiktoken.model to flag incomplete UTF-8 multi-byte fragments
// (only ~600 tokens in Qwen4's EN+ZH ranges) so valid whole-char/word tokens take priority.
inline std::vector<uint8_t> load_utf8_validity_mask(const std::string& pack_dir,
                                                    int32_t vocab_size) {
  std::vector<uint8_t> valid(static_cast<size_t>(vocab_size), 1u);
  if (pack_dir.empty()) return valid;
  std::string path = pack_dir;
  if (path.back() != '/') path.push_back('/');
  path += "tiktoken.model";
  std::ifstream in(path);
  if (!in.is_open()) return valid;

  std::string b64;
  int32_t id = -1;
  std::vector<uint8_t> decoded;
  decoded.reserve(64);
  while (in >> b64 >> id) {
    if (id >= 256 && id < vocab_size) {
      if (decode_base64_token(b64, decoded) && !is_valid_utf8_bytes(decoded.data(), decoded.size())) {
        valid[static_cast<size_t>(id)] = 0u;
      }
    }
  }
  return valid;
}

}  // namespace detail

inline Status build_frspec_vocab_tables(int32_t vocab_size,
                                        int32_t draft_vocab_size,
                                        const std::string& pack_dir,
                                        FrSpecVocabTables& out) {
  out = FrSpecVocabTables{};
  if (vocab_size <= 0 || (vocab_size % 2) != 0) {
    return Status::error("build_frspec_vocab_tables: vocab_size must be positive and even");
  }
  if (draft_vocab_size <= 0 || draft_vocab_size >= vocab_size || (draft_vocab_size % 128) != 0) {
    return Status::error(
        "build_frspec_vocab_tables: draft_vocab_size must be a multiple of 128 in (0, vocab_size)");
  }

  const int32_t v_half = vocab_size / 2;
  const int32_t draft_half = draft_vocab_size / 2;

  std::vector<int32_t> rank_order;
  rank_order.reserve(static_cast<size_t>(vocab_size));
  std::vector<uint8_t> seen(static_cast<size_t>(vocab_size), 0u);
  auto push_unique = [&](int32_t tid) {
    if (tid >= 0 && tid < vocab_size && !seen[static_cast<size_t>(tid)]) {
      seen[static_cast<size_t>(tid)] = 1u;
      rank_order.push_back(tid);
    }
  };

  // Qwen4-35B-A3B exact verified BPE vocabulary segment layout (vocab_size = 248,320):
  //   [0      ..    255]: single-byte base ASCII / digits / UTF-8 fallback bytes (256)
  //   [256    ..  95723]: English / Code / Punctuation BPE merges in corpus frequency order (95,468)
  //   [95724  .. 148274]: Chinese / CJK BPE merges in corpus frequency order (52,551)
  //   [148275 .. 248043]: Multilingual expansion BPE merges (99,769)
  //   [248044 .. 248319]: Special / Control / Chat / Vision / Tool / Thinking tokens (276)
  constexpr int32_t kQwen4VocabSize = 248320;
  constexpr int32_t kQwen4EnStart = 256;
  constexpr int32_t kQwen4ZhStart = 95724;
  constexpr int32_t kQwen4MlStart = 148275;
  constexpr int32_t kQwen4SpecialStart = 248044;

  if (vocab_size == kQwen4VocabSize) {
    const auto utf8_ok = detail::load_utf8_validity_mask(pack_dir, vocab_size);

    // 1. All special/control/chat tokens (<|im_end|>, <think>, </think>, <tool_call>, etc.)
    for (int32_t i = kQwen4SpecialStart; i < vocab_size; ++i) push_unique(i);
    // 2. All 256 single-byte base tokens (ASCII, digits, operators, whitespace, fallback bytes)
    for (int32_t i = 0; i < kQwen4EnStart; ++i) push_unique(i);

    // 3. Frequency-ranked bilingual 5:4 (55.6% EN/Code : 44.4% ZH/CJK) interleave
    //    of valid UTF-8 tokens from Stage 1 (EN/Code) and Stage 2 (ZH/CJK).
    std::vector<int32_t> en_ids;
    std::vector<int32_t> zh_ids;
    en_ids.reserve(kQwen4ZhStart - kQwen4EnStart);
    zh_ids.reserve(kQwen4MlStart - kQwen4ZhStart);
    for (int32_t i = kQwen4EnStart; i < kQwen4ZhStart; ++i) {
      if (utf8_ok[static_cast<size_t>(i)]) en_ids.push_back(i);
    }
    for (int32_t i = kQwen4ZhStart; i < kQwen4MlStart; ++i) {
      if (utf8_ok[static_cast<size_t>(i)]) zh_ids.push_back(i);
    }
    size_t ei = 0;
    size_t zi = 0;
    while (ei < en_ids.size() || zi < zh_ids.size()) {
      for (int k = 0; k < 5 && ei < en_ids.size(); ++k) push_unique(en_ids[ei++]);
      for (int k = 0; k < 4 && zi < zh_ids.size(); ++k) push_unique(zh_ids[zi++]);
    }
    // 4. Multilingual tokens
    for (int32_t i = kQwen4MlStart; i < kQwen4SpecialStart; ++i) push_unique(i);
    // 5. Any remaining deferred incomplete UTF-8 fragments
    for (int32_t i = 0; i < vocab_size; ++i) push_unique(i);
  } else {
    // Generic fallback for non-Qwen4 / synthetic unit-test vocabularies
    for (int32_t i = 0; i < vocab_size; ++i) push_unique(i);
  }

  if (static_cast<int32_t>(rank_order.size()) != vocab_size) {
    return Status::error("build_frspec_vocab_tables: failed to build full bijection");
  }

  out.vocab_size = vocab_size;
  out.draft_vocab_size = draft_vocab_size;
  out.full_perm.resize(static_cast<size_t>(vocab_size));
  out.full_inv_perm.assign(static_cast<size_t>(vocab_size), -1);
  out.draft_perm.resize(static_cast<size_t>(draft_vocab_size));
  out.draft_inv_perm.assign(static_cast<size_t>(vocab_size), -1);

  // Interleave rank_order evenly across GPU 0 and GPU 1 so the top V_draft tokens occupy
  // local rows [0 .. V_draft/2 - 1] contiguously on BOTH GPUs (balanced 50/50 TP=2 load!).
  for (int32_t i = 0; i < v_half; ++i) {
    const int32_t t0 = rank_order[static_cast<size_t>(2 * i)];
    const int32_t t1 = rank_order[static_cast<size_t>(2 * i + 1)];
    out.full_perm[static_cast<size_t>(i)] = t0;
    out.full_perm[static_cast<size_t>(v_half + i)] = t1;
    out.full_inv_perm[static_cast<size_t>(t0)] = i;
    out.full_inv_perm[static_cast<size_t>(t1)] = v_half + i;
  }

  for (int32_t i = 0; i < draft_half; ++i) {
    const int32_t t0 = out.full_perm[static_cast<size_t>(i)];
    const int32_t t1 = out.full_perm[static_cast<size_t>(v_half + i)];
    out.draft_perm[static_cast<size_t>(i)] = t0;
    out.draft_perm[static_cast<size_t>(draft_half + i)] = t1;
    out.draft_inv_perm[static_cast<size_t>(t0)] = i;
    out.draft_inv_perm[static_cast<size_t>(t1)] = draft_half + i;
  }

  return Status::ok();
}

// Host-side bit-exact W8A16 row permutation across TP=2 GPU shards (0 extra VRAM!).
// src_qw[2], dst_qw[2]: each [V_half, K] (1 byte/elem); src_sc[2], dst_sc[2]: each [V_half, scale_row_bytes].
inline Status permute_lm_head_w8_host(const uint8_t* src_qw[2],
                                      const uint8_t* src_sc[2],
                                      uint8_t* dst_qw[2],
                                      uint8_t* dst_sc[2],
                                      int32_t v_half,
                                      size_t qw_row_bytes,
                                      size_t sc_row_bytes,
                                      const std::vector<int32_t>& full_perm) {
  const int32_t vocab_size = v_half * 2;
  if (static_cast<int32_t>(full_perm.size()) != vocab_size) {
    return Status::error("permute_lm_head_w8_host: full_perm size mismatch");
  }
  const int32_t num_threads = std::max<int32_t>(1, std::min<int32_t>(8, v_half / 4096));
  auto worker = [&](int32_t tid) {
    const int32_t start = (v_half * tid) / num_threads;
    const int32_t end = (v_half * (tid + 1)) / num_threads;
    for (int32_t dst_g = 0; dst_g < 2; ++dst_g) {
      for (int32_t dst_r = start; dst_r < end; ++dst_r) {
        const int32_t orig_t = full_perm[static_cast<size_t>(dst_g * v_half + dst_r)];
        const int32_t src_g = orig_t / v_half;
        const int32_t src_r = orig_t % v_half;
        std::memcpy(dst_qw[dst_g] + static_cast<size_t>(dst_r) * qw_row_bytes,
                    src_qw[src_g] + static_cast<size_t>(src_r) * qw_row_bytes,
                    qw_row_bytes);
        if (sc_row_bytes > 0 && src_sc[src_g] && dst_sc[dst_g]) {
          std::memcpy(dst_sc[dst_g] + static_cast<size_t>(dst_r) * sc_row_bytes,
                      src_sc[src_g] + static_cast<size_t>(src_r) * sc_row_bytes,
                      sc_row_bytes);
        }
      }
    }
  };
  if (num_threads <= 1) {
    worker(0);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(num_threads));
    for (int32_t t = 0; t < num_threads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();
  }
  return Status::ok();
}

// Host-side bit-exact sm_86 Marlin W4A16 (16x64 tile) column permutation across TP=2 GPU shards!
// Matches tools/q4pack/marlin_pack.py & include/ait/pack_format.h byte-for-byte.
//   qweight per GPU: uint32_t[K/16, V_half * 2]
//   scales  per GPU: [K/group_size, V_half] of scale_elem_bytes (2 for FP16/BF16, 4 for FP32)
inline Status permute_lm_head_marlin_w4_host(const uint32_t* src_qw[2],
                                             const uint8_t* src_sc[2],
                                             uint32_t* dst_qw[2],
                                             uint8_t* dst_sc[2],
                                             int32_t v_half,
                                             int32_t K,
                                             int32_t group_size,
                                             size_t scale_elem_bytes,
                                             const std::vector<int32_t>& full_perm) {
  const int32_t vocab_size = v_half * 2;
  if ((K % 16) != 0 || (v_half % 64) != 0 || group_size <= 0 || (K % group_size) != 0) {
    return Status::error("permute_lm_head_marlin_w4_host: invalid Marlin geometry");
  }
  if (static_cast<int32_t>(full_perm.size()) != vocab_size) {
    return Status::error("permute_lm_head_marlin_w4_host: full_perm size mismatch");
  }

  const int32_t num_k_tiles = K / 16;
  const int32_t num_n_tiles = v_half / 64;
  const size_t q_row_u32 = static_cast<size_t>(v_half) * 2ULL;

  // 1. Permute Marlin 16x64 packed nibbles tile-by-tile along K (parallel across K tiles!).
  const int32_t num_threads = std::max<int32_t>(1, std::min<int32_t>(8, num_k_tiles));
  auto qw_worker = [&](int32_t tid) {
    const int32_t tk_start = (num_k_tiles * tid) / num_threads;
    const int32_t tk_end = (num_k_tiles * (tid + 1)) / num_threads;
    // Unpacked 16 x V buffer per thread (~4 MB for Qwen4 V=248320 -> fits in L3 cache!)
    std::vector<uint8_t> tmp(16ULL * static_cast<size_t>(vocab_size));

    for (int32_t tk = tk_start; tk < tk_end; ++tk) {
      // Unpack both GPUs' tk-th tile row into tmp[k_loc, orig_tok]
      for (int32_t g = 0; g < 2; ++g) {
        const uint32_t* srow = src_qw[g] + static_cast<size_t>(tk) * q_row_u32;
        const int32_t g_base = g * v_half;
        for (int32_t tn = 0; tn < num_n_tiles; ++tn) {
          const uint32_t* tile = srow + static_cast<size_t>(tn) * 128ULL;
          const int32_t n_base = g_base + tn * 64;
          for (int32_t lane = 0; lane < 32; ++lane) {
            const int32_t col = lane >> 2;
            const int32_t t = lane & 3;
            const int32_t k0 = 2 * t;
            const int32_t k1 = k0 + 8;
            const int32_t k2 = k0 + 1;
            const int32_t k3 = k0 + 9;
            const uint32_t* lw = tile + lane * 4;
            for (int32_t j = 0; j < 4; ++j) {
              const uint32_t w = lw[j];
              const int32_t c0 = n_base + 16 * j + col;
              const int32_t c1 = c0 + 8;
              tmp[static_cast<size_t>(k0) * vocab_size + c0] = static_cast<uint8_t>((w >> 0) & 0xFu);
              tmp[static_cast<size_t>(k1) * vocab_size + c0] = static_cast<uint8_t>((w >> 4) & 0xFu);
              tmp[static_cast<size_t>(k0) * vocab_size + c1] = static_cast<uint8_t>((w >> 8) & 0xFu);
              tmp[static_cast<size_t>(k1) * vocab_size + c1] = static_cast<uint8_t>((w >> 12) & 0xFu);
              tmp[static_cast<size_t>(k2) * vocab_size + c0] = static_cast<uint8_t>((w >> 16) & 0xFu);
              tmp[static_cast<size_t>(k3) * vocab_size + c0] = static_cast<uint8_t>((w >> 20) & 0xFu);
              tmp[static_cast<size_t>(k2) * vocab_size + c1] = static_cast<uint8_t>((w >> 24) & 0xFu);
              tmp[static_cast<size_t>(k3) * vocab_size + c1] = static_cast<uint8_t>((w >> 28) & 0xFu);
            }
          }
        }
      }

      // Gather via full_perm and repack directly into dst_qw[0..1][tk, :]
      for (int32_t g = 0; g < 2; ++g) {
        uint32_t* drow = dst_qw[g] + static_cast<size_t>(tk) * q_row_u32;
        const int32_t g_base = g * v_half;
        for (int32_t tn = 0; tn < num_n_tiles; ++tn) {
          uint32_t* tile = drow + static_cast<size_t>(tn) * 128ULL;
          const int32_t p_base = g_base + tn * 64;
          for (int32_t lane = 0; lane < 32; ++lane) {
            const int32_t col = lane >> 2;
            const int32_t t = lane & 3;
            const int32_t k0 = 2 * t;
            const int32_t k1 = k0 + 8;
            const int32_t k2 = k0 + 1;
            const int32_t k3 = k0 + 9;
            uint32_t* lw = tile + lane * 4;
            for (int32_t j = 0; j < 4; ++j) {
              const int32_t o0 = full_perm[static_cast<size_t>(p_base + 16 * j + col)];
              const int32_t o1 = full_perm[static_cast<size_t>(p_base + 16 * j + col + 8)];
              uint32_t w = 0u;
              w |= static_cast<uint32_t>(tmp[static_cast<size_t>(k0) * vocab_size + o0]) << 0;
              w |= static_cast<uint32_t>(tmp[static_cast<size_t>(k1) * vocab_size + o0]) << 4;
              w |= static_cast<uint32_t>(tmp[static_cast<size_t>(k0) * vocab_size + o1]) << 8;
              w |= static_cast<uint32_t>(tmp[static_cast<size_t>(k1) * vocab_size + o1]) << 12;
              w |= static_cast<uint32_t>(tmp[static_cast<size_t>(k2) * vocab_size + o0]) << 16;
              w |= static_cast<uint32_t>(tmp[static_cast<size_t>(k3) * vocab_size + o0]) << 20;
              w |= static_cast<uint32_t>(tmp[static_cast<size_t>(k2) * vocab_size + o1]) << 24;
              w |= static_cast<uint32_t>(tmp[static_cast<size_t>(k3) * vocab_size + o1]) << 28;
              lw[j] = w;
            }
          }
        }
      }
    }
  };

  if (num_threads <= 1) {
    qw_worker(0);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(num_threads));
    for (int32_t t = 0; t < num_threads; ++t) pool.emplace_back(qw_worker, t);
    for (auto& th : pool) th.join();
  }

  // 2. Unpermute, globally permute, and re-permute Marlin scales [K/g, V_half]
  //    Recall: within each 64-col tile, scale_perm[8*c + m] = c + 8*m (c, m in 0..7).
  const int32_t num_groups = K / group_size;
  std::vector<uint8_t> tmp_sc(static_cast<size_t>(vocab_size) * scale_elem_bytes);
  for (int32_t kg = 0; kg < num_groups; ++kg) {
    for (int32_t g = 0; g < 2; ++g) {
      const uint8_t* srow =
          src_sc[g] + static_cast<size_t>(kg) * static_cast<size_t>(v_half) * scale_elem_bytes;
      const int32_t g_base = g * v_half;
      for (int32_t tn = 0; tn < num_n_tiles; ++tn) {
        const size_t tile_off = static_cast<size_t>(tn) * 64ULL;
        for (int32_t c = 0; c < 8; ++c) {
          for (int32_t m = 0; m < 8; ++m) {
            const size_t src_idx = tile_off + static_cast<size_t>(8 * c + m);
            const size_t log_idx =
                static_cast<size_t>(g_base) + tile_off + static_cast<size_t>(c + 8 * m);
            std::memcpy(tmp_sc.data() + log_idx * scale_elem_bytes,
                        srow + src_idx * scale_elem_bytes, scale_elem_bytes);
          }
        }
      }
    }
    for (int32_t g = 0; g < 2; ++g) {
      uint8_t* drow =
          dst_sc[g] + static_cast<size_t>(kg) * static_cast<size_t>(v_half) * scale_elem_bytes;
      const int32_t g_base = g * v_half;
      for (int32_t tn = 0; tn < num_n_tiles; ++tn) {
        const size_t tile_off = static_cast<size_t>(tn) * 64ULL;
        for (int32_t c = 0; c < 8; ++c) {
          for (int32_t m = 0; m < 8; ++m) {
            const size_t dst_idx = tile_off + static_cast<size_t>(8 * c + m);
            const size_t perm_pos =
                static_cast<size_t>(g_base) + tile_off + static_cast<size_t>(c + 8 * m);
            const size_t orig_t = static_cast<size_t>(full_perm[perm_pos]);
            std::memcpy(drow + dst_idx * scale_elem_bytes,
                        tmp_sc.data() + orig_t * scale_elem_bytes, scale_elem_bytes);
          }
        }
      }
    }
  }

  return Status::ok();
}

}  // namespace ait::runtime
