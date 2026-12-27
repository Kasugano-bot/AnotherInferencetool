#include "tokenizer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <sstream>
#include <thread>

namespace ait::host {

namespace {

constexpr size_t kMaxBpePretokenBytes = 256;

// ---------------------------------------------------------------------------
// Base64 Decoder
// ---------------------------------------------------------------------------
int b64_val(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+' || c == '-') return 62;
  if (c == '/' || c == '_') return 63;
  return -1;
}

// ---------------------------------------------------------------------------
// Minimal UTF-8 Codepoint Decoding & Unicode Category Classification
// Matches Qwen4 tiktoken pat_str:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//   |\p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
// ---------------------------------------------------------------------------
struct Utf8Char {
  uint32_t cp = 0;
  size_t len = 1;
};

Utf8Char decode_utf8_at(const std::string& s, size_t pos) {
  const unsigned char c0 = static_cast<unsigned char>(s[pos]);
  if (c0 < 0x80) return {c0, 1};
  if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
    const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
    if ((c1 & 0xC0) == 0x80) {
      return {((static_cast<uint32_t>(c0 & 0x1F) << 6) | (c1 & 0x3F)), 2};
    }
  } else if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
    const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
    const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
    if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
      return {((static_cast<uint32_t>(c0 & 0x0F) << 12) |
               (static_cast<uint32_t>(c1 & 0x3F) << 6) | (c2 & 0x3F)),
              3};
    }
  } else if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
    const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
    const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
    const unsigned char c3 = static_cast<unsigned char>(s[pos + 3]);
    if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
      return {((static_cast<uint32_t>(c0 & 0x07) << 18) |
               (static_cast<uint32_t>(c1 & 0x3F) << 12) |
               (static_cast<uint32_t>(c2 & 0x3F) << 6) | (c3 & 0x3F)),
              4};
    }
  }
  return {c0, 1};
}

bool is_unicode_space(uint32_t cp) {
  if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\v' || cp == '\f' || cp == '\r') return true;
  if (cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
      cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) {
    return true;
  }
  return false;
}

bool is_unicode_number(uint32_t cp) {
  if (cp >= '0' && cp <= '9') return true;
  if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9 || (cp >= 0x00BC && cp <= 0x00BE)) return true;
  if (cp >= 0xFF10 && cp <= 0xFF19) return true;  // Fullwidth digits
  if (cp >= 0x0660 && cp <= 0x0669) return true;  // Arabic-Indic digits
  if (cp >= 0x0966 && cp <= 0x096F) return true;  // Devanagari digits
  return false;
}

bool is_unicode_mark(uint32_t cp) {
  return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x1AB0 && cp <= 0x1AFF) ||
         (cp >= 0x1DC0 && cp <= 0x1DFF) || (cp >= 0x20D0 && cp <= 0x20FF) ||
         (cp >= 0xFE20 && cp <= 0xFE2F);
}

bool is_unicode_letter(uint32_t cp) {
  if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
  if (cp < 0x80) return false;
  if (cp == 0x00AA || cp == 0x00B5 || cp == 0x00BA) return true;
  if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00F6) ||
      (cp >= 0x00F8 && cp <= 0x02FF)) {
    return true;
  }
  if ((cp >= 0x0370 && cp <= 0x1FFF) && !is_unicode_mark(cp) && !is_unicode_space(cp) &&
      !is_unicode_number(cp)) {
    return true;
  }
  // Hiragana, Katakana, Bopomofo, Hangul, CJK Unified Ideographs & Extensions
  if ((cp >= 0x3041 && cp <= 0x3096) || (cp >= 0x30A1 && cp <= 0x30FA) ||
      (cp >= 0x3105 && cp <= 0x312F) || (cp >= 0x3400 && cp <= 0x4DBF) ||
      (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xAC00 && cp <= 0xD7A3) ||
      (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0xFF21 && cp <= 0xFF3A) ||
      (cp >= 0xFF41 && cp <= 0xFF5A) || (cp >= 0x20000 && cp <= 0x2FA1F)) {
    return true;
  }
  return false;
}

bool is_letter_or_mark(uint32_t cp) { return is_unicode_letter(cp) || is_unicode_mark(cp); }

// Match Qwen4 pat_str at byte position `pos`, returning byte length >= 1.
size_t match_qwen4_pretoken(const std::string& s, size_t pos) {
  const size_t n = s.size();
  if (pos >= n) return 0;

  // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
  if (s[pos] == '\'' && pos + 1 < n) {
    const char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1])));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < n) {
      const char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 2])));
      if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
        return 3;
      }
    }
  }

  const Utf8Char ch0 = decode_utf8_at(s, pos);

  // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
  {
    size_t p = pos;
    bool ok = false;
    if (is_letter_or_mark(ch0.cp)) {
      p += ch0.len;
      ok = true;
    } else if (ch0.cp != '\r' && ch0.cp != '\n' && !is_unicode_letter(ch0.cp) &&
               !is_unicode_number(ch0.cp) && pos + ch0.len < n) {
      const Utf8Char ch1 = decode_utf8_at(s, pos + ch0.len);
      if (is_letter_or_mark(ch1.cp)) {
        p = pos + ch0.len + ch1.len;
        ok = true;
      }
    }
    if (ok) {
      while (p < n) {
        const Utf8Char c = decode_utf8_at(s, p);
        if (!is_letter_or_mark(c.cp)) break;
        p += c.len;
      }
      return p - pos;
    }
  }

  // Branch 3: \p{N} (single digit)
  if (is_unicode_number(ch0.cp)) {
    return ch0.len;
  }

  // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
  {
    size_t p = pos;
    if (ch0.cp == ' ') p += 1;
    if (p < n) {
      const Utf8Char first = decode_utf8_at(s, p);
      if (!is_unicode_space(first.cp) && !is_letter_or_mark(first.cp) &&
          !is_unicode_number(first.cp)) {
        p += first.len;
        while (p < n) {
          const Utf8Char c = decode_utf8_at(s, p);
          if (is_unicode_space(c.cp) || is_letter_or_mark(c.cp) || is_unicode_number(c.cp)) break;
          p += c.len;
        }
        while (p < n && (s[p] == '\r' || s[p] == '\n')) ++p;
        return p - pos;
      }
    }
  }

  // Branch 5: \s*[\r\n]+
  if (is_unicode_space(ch0.cp)) {
    size_t p = pos;
    size_t last_newline_end = 0;
    while (p < n) {
      const Utf8Char c = decode_utf8_at(s, p);
      if (!is_unicode_space(c.cp)) break;
      p += c.len;
      if (c.cp == '\r' || c.cp == '\n') last_newline_end = p;
    }
    if (last_newline_end > pos) {
      // Advance over any contiguous trailing \r\n already covered by last_newline_end
      return last_newline_end - pos;
    }

    // Branch 6: \s+(?!\S)
    // p is end of whitespace run. If p == n, all whitespace matches.
    // Otherwise back off 1 whitespace character if there are >= 2 whitespace chars.
    if (p == n) return p - pos;
    // Find start of last whitespace char before p
    size_t scan = pos;
    size_t prev_end = pos;
    while (scan < p) {
      const Utf8Char c = decode_utf8_at(s, scan);
      if (scan + c.len == p) {
        prev_end = scan;
        break;
      }
      scan += c.len;
    }
    if (prev_end > pos) return prev_end - pos;

    // Branch 7: \s+
    return p - pos;
  }

  return ch0.len;
}

// GPT-2 bytes_to_unicode reverse table for tokenizer-compat/tokenizer.json loading.
std::unordered_map<uint32_t, uint8_t> build_gpt2_unicode_to_byte() {
  std::vector<int> bs;
  for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
  std::vector<int> cs = bs;
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);
      cs.push_back(256 + n);
      ++n;
    }
  }
  std::unordered_map<uint32_t, uint8_t> map;
  for (size_t i = 0; i < bs.size(); ++i) {
    map[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
  }
  return map;
}

std::string gpt2_token_to_raw_bytes(const std::string& token_utf8,
                                    const std::unordered_map<uint32_t, uint8_t>& u2b) {
  std::string out;
  size_t pos = 0;
  while (pos < token_utf8.size()) {
    const Utf8Char ch = decode_utf8_at(token_utf8, pos);
    auto it = u2b.find(ch.cp);
    if (it != u2b.end()) {
      out.push_back(static_cast<char>(it->second));
    } else {
      out.append(token_utf8.data() + pos, ch.len);
    }
    pos += ch.len;
  }
  return out;
}

std::string trim_whitespace(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string ltrim_whitespace(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  return s.substr(b);
}

std::string rtrim_whitespace(const std::string& s) {
  size_t e = s.size();
  while (e > 0 && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(0, e);
}

}  // namespace

bool base64_decode(const std::string& input, std::vector<uint8_t>& out) {
  out.clear();
  out.reserve((input.size() * 3) / 4);
  uint32_t buf = 0;
  int bits = 0;
  for (unsigned char c : input) {
    if (c == '=' || c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
    int v = b64_val(c);
    if (v < 0) return false;
    buf = (buf << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((buf >> bits) & 0xFFU));
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Qwen4Tokenizer
// ---------------------------------------------------------------------------

void Qwen4Tokenizer::register_default_special_tokens() {
  static const std::pair<int32_t, const char*> kDefaults[] = {
      {248044, "<|endoftext|>"},         {248045, "<|im_start|>"},
      {248046, "<|im_end|>"},            {248047, "<|object_ref_start|>"},
      {248048, "<|object_ref_end|>"},    {248049, "<|box_start|>"},
      {248050, "<|box_end|>"},           {248051, "<|quad_start|>"},
      {248052, "<|quad_end|>"},          {248053, "<|vision_start|>"},
      {248054, "<|vision_end|>"},        {248055, "<|vision_pad|>"},
      {248056, "<|image_pad|>"},         {248057, "<|video_pad|>"},
      {248058, "<tool_call>"},           {248059, "</tool_call>"},
      {248060, "<|fim_prefix|>"},        {248061, "<|fim_middle|>"},
      {248062, "<|fim_suffix|>"},        {248063, "<|fim_pad|>"},
      {248064, "<|repo_name|>"},         {248065, "<|file_sep|>"},
      {248066, "<tool_response>"},       {248067, "</tool_response>"},
      {248068, "<think>"},               {248069, "</think>"},
      {248070, "<|audio_start|>"},       {248071, "<|audio_end|>"},
      {248072, "<tts_pad>"},             {248073, "<tts_text_bos>"},
      {248074, "<tts_text_eod>"},        {248075, "<tts_text_bos_single>"},
      {248076, "<|audio_pad|>"},
  };

  if (id_to_bytes_.size() < static_cast<size_t>(kVocabSize)) {
    id_to_bytes_.resize(static_cast<size_t>(kVocabSize));
  }
  for (const auto& [id, str] : kDefaults) {
    if (id_to_special_.find(id) == id_to_special_.end()) {
      id_to_special_[id] = str;
      special_to_id_[str] = id;
      id_to_bytes_[static_cast<size_t>(id)] = str;
    }
  }
  for (int32_t id = 248044; id < kVocabSize; ++id) {
    if (id_to_special_.find(id) == id_to_special_.end()) {
      const std::string res = "<|reserved_token_" + std::to_string(id) + "|>";
      id_to_special_[id] = res;
      special_to_id_[res] = id;
      id_to_bytes_[static_cast<size_t>(id)] = res;
    }
  }

  specials_sorted_desc_.clear();
  specials_sorted_desc_.reserve(special_to_id_.size());
  for (const auto& [s, id] : special_to_id_) {
    specials_sorted_desc_.emplace_back(s, id);
  }
  std::sort(specials_sorted_desc_.begin(), specials_sorted_desc_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
}

void Qwen4Tokenizer::init_minimal_fallback() {
  id_to_bytes_.assign(static_cast<size_t>(kVocabSize), "");
  bytes_to_id_.clear();
  special_to_id_.clear();
  id_to_special_.clear();
  for (int b = 0; b < 256; ++b) {
    std::string s(1, static_cast<char>(b));
    id_to_bytes_[static_cast<size_t>(b)] = s;
    bytes_to_id_[s] = b;
  }
  register_default_special_tokens();
  loaded_ = true;
}

Status Qwen4Tokenizer::load_tiktoken_file(const std::string& tiktoken_path,
                                          const std::string& tokenizer_config_path) {
  std::ifstream ifs(tiktoken_path);
  if (!ifs) {
    return Status::error("Failed to open tiktoken.model: " + tiktoken_path);
  }

  id_to_bytes_.assign(static_cast<size_t>(kVocabSize), "");
  bytes_to_id_.clear();
  bytes_to_id_.reserve(260000);
  special_to_id_.clear();
  id_to_special_.clear();

  std::string line;
  std::vector<uint8_t> decoded;
  int32_t max_rank = -1;
  while (std::getline(ifs, line)) {
    if (line.empty()) continue;
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    const size_t sp = line.find(' ');
    if (sp == std::string::npos) continue;
    const std::string b64 = line.substr(0, sp);
    const int32_t rank = std::atoi(line.c_str() + sp + 1);
    if (rank < 0) continue;
    if (!base64_decode(b64, decoded)) continue;
    if (static_cast<size_t>(rank) >= id_to_bytes_.size()) {
      id_to_bytes_.resize(static_cast<size_t>(rank) + 1);
    }
    std::string raw(reinterpret_cast<const char*>(decoded.data()), decoded.size());
    id_to_bytes_[static_cast<size_t>(rank)] = raw;
    bytes_to_id_[raw] = rank;
    if (rank > max_rank) max_rank = rank;
  }

  if (max_rank < 0) {
    return Status::error("No tokens parsed from tiktoken.model: " + tiktoken_path);
  }

  // Load added_tokens_decoder from tokenizer_config.json if available.
  if (!tokenizer_config_path.empty() && std::filesystem::exists(tokenizer_config_path)) {
    JsonValue cfg;
    std::string err;
    if (parse_json_file(tokenizer_config_path, cfg, err) && cfg.is_object()) {
      if (const auto* atd = cfg.find("added_tokens_decoder"); atd && atd->is_object()) {
        for (const auto& [id_str, val] : atd->as_object()) {
          const int32_t id = std::atoi(id_str.c_str());
          if (id < 0 || !val.is_object()) continue;
          const auto* c = val.find("content");
          if (!c || !c->is_string()) continue;
          const std::string& content = c->as_string();
          if (static_cast<size_t>(id) >= id_to_bytes_.size()) {
            id_to_bytes_.resize(static_cast<size_t>(id) + 1);
          }
          id_to_bytes_[static_cast<size_t>(id)] = content;
          id_to_special_[id] = content;
          special_to_id_[content] = id;
        }
      }
    }
  }

  register_default_special_tokens();
  loaded_ = true;
  return Status::ok();
}

Status Qwen4Tokenizer::load_hf_tokenizer_json(const std::string& json_path) {
  JsonValue root;
  std::string err;
  if (!parse_json_file(json_path, root, err) || !root.is_object()) {
    return Status::error("Failed to parse tokenizer.json: " + err);
  }

  id_to_bytes_.assign(static_cast<size_t>(kVocabSize), "");
  bytes_to_id_.clear();
  special_to_id_.clear();
  id_to_special_.clear();

  const auto u2b = build_gpt2_unicode_to_byte();
  if (const auto* model = root.find("model"); model && model->is_object()) {
    if (const auto* vocab = model->find("vocab"); vocab && vocab->is_object()) {
      bytes_to_id_.reserve(vocab->as_object().size());
      for (const auto& [tok, id_val] : vocab->as_object()) {
        const int32_t id = static_cast<int32_t>(id_val.as_int(-1));
        if (id < 0) continue;
        if (static_cast<size_t>(id) >= id_to_bytes_.size()) {
          id_to_bytes_.resize(static_cast<size_t>(id) + 1);
        }
        const std::string raw = gpt2_token_to_raw_bytes(tok, u2b);
        id_to_bytes_[static_cast<size_t>(id)] = raw;
        bytes_to_id_[raw] = id;
      }
    }
  }

  if (const auto* added = root.find("added_tokens"); added && added->is_array()) {
    for (const auto& item : added->as_array()) {
      if (!item.is_object()) continue;
      const auto* id_v = item.find("id");
      const auto* content_v = item.find("content");
      if (!id_v || !content_v || !content_v->is_string()) continue;
      const int32_t id = static_cast<int32_t>(id_v->as_int(-1));
      if (id < 0) continue;
      if (static_cast<size_t>(id) >= id_to_bytes_.size()) {
        id_to_bytes_.resize(static_cast<size_t>(id) + 1);
      }
      id_to_bytes_[static_cast<size_t>(id)] = content_v->as_string();
      id_to_special_[id] = content_v->as_string();
      special_to_id_[content_v->as_string()] = id;
    }
  }

  register_default_special_tokens();
  loaded_ = true;
  return Status::ok();
}

Status Qwen4Tokenizer::load(const std::string& path) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (path.empty() || !fs::exists(path, ec)) {
    return Status::error("Tokenizer path does not exist: " + path);
  }

  if (fs::is_directory(path, ec)) {
    const fs::path dir(path);
    const fs::path tt = dir / "tiktoken.model";
    const fs::path tc = dir / "tokenizer_config.json";
    if (fs::exists(tt, ec)) {
      return load_tiktoken_file(tt.string(), tc.string());
    }
    const fs::path tj = dir / "tokenizer.json";
    if (fs::exists(tj, ec)) {
      return load_hf_tokenizer_json(tj.string());
    }
    const fs::path compat_tj = dir / "tokenizer-compat" / "tokenizer.json";
    if (fs::exists(compat_tj, ec)) {
      return load_hf_tokenizer_json(compat_tj.string());
    }
    return Status::error("No tiktoken.model or tokenizer.json found in: " + path);
  }

  const fs::path p(path);
  if (p.extension() == ".json") {
    return load_hf_tokenizer_json(path);
  }
  const fs::path tc = p.parent_path() / "tokenizer_config.json";
  return load_tiktoken_file(path, tc.string());
}

void Qwen4Tokenizer::byte_pair_encode(std::string_view piece, std::vector<int32_t>& out) const {
  if (piece.empty()) return;
  auto whole = bytes_to_id_.find(piece);
  if (whole != bytes_to_id_.end()) {
    out.push_back(whole->second);
    return;
  }
  if (piece.size() == 1) {
    // Fallback if minimal vocab missing byte
    out.push_back(static_cast<unsigned char>(piece[0]));
    return;
  }

  // encode_ordinary caps each piece at a UTF-8 boundary. A live node
  // starts at its byte index and ends at its successor. Zero marks an
  // erased node, including when the leftmost live node starts at zero.
  assert(piece.size() <= kMaxBpePretokenBytes);
  const auto n = static_cast<uint16_t>(piece.size());
  uint16_t next[kMaxBpePretokenBytes];
  int16_t prev[kMaxBpePretokenBytes];
  for (int i = 0; i < n; ++i) {
    next[i] = i + 1;
    prev[i] = i - 1;
  }
  struct Entry {
    int32_t rank;
    uint16_t left, end;
    bool operator>(const Entry& other) const {
      return rank == other.rank ? left > other.left : rank > other.rank;
    }
  };
  // At most n-1 initial pairs. Each merge pops at least one entry
  // before adding up to two neighbors, so even stale entries fit.
  Entry heap[2 * kMaxBpePretokenBytes];
  size_t count = 0;
  auto push_pair = [&](int left) {
    if (left < 0 || next[left] >= n) return;
    const auto end = next[next[left]];
    auto it = bytes_to_id_.find(piece.substr(left, end - left));
    if (it != bytes_to_id_.end()) {
      heap[count++] = {it->second, static_cast<uint16_t>(left), end};
      std::push_heap(heap, heap + count, std::greater<Entry>());
    }
  };
  for (int i = 0; i + 1 < n; ++i) push_pair(i);
  while (count) {
    std::pop_heap(heap, heap + count, std::greater<Entry>());
    const auto candidate = heap[--count];
    const auto left = candidate.left;
    const auto right = next[left];
    if (!right || right >= n || next[right] != candidate.end) continue;
    next[left] = candidate.end;
    next[right] = 0;
    if (candidate.end < n) prev[candidate.end] = left;
    push_pair(prev[left]);
    push_pair(left);
  }
  for (int i = 0; i < n; i = next[i]) {
    const auto sub = piece.substr(i, next[i] - i);
    auto it = bytes_to_id_.find(sub);
    if (it != bytes_to_id_.end()) {
      out.push_back(it->second);
    } else {
      for (size_t j = 0; j < sub.size(); ++j) {
        auto bit = bytes_to_id_.find(sub.substr(j, 1));
        out.push_back(bit == bytes_to_id_.end() ? static_cast<unsigned char>(sub[j]) : bit->second);
      }
    }
  }
}

void Qwen4Tokenizer::encode_ordinary(const std::string& text, std::vector<int32_t>& out) const {
  const std::string_view bytes(text);
  // Only parallelize complete pretokens. Neither UTF-8 codepoints nor
  // control-token boundaries may be split at a worker boundary.
  constexpr size_t kMinParallel = 96 * 1024;
  auto for_each_piece = [&](size_t begin, size_t limit, auto emit) {
    size_t pos = begin;
    while (pos < limit) {
      const size_t len = match_qwen4_pretoken(text, pos);
      if (len == 0) break;
      if (len <= kMaxBpePretokenBytes) {
        emit(pos, len);
      } else {
        // Chunk abnormally long unbroken runs on UTF-8 codepoint boundaries to prevent CPU DoS.
        size_t sub_pos = pos;
        const size_t end_pos = pos + len;
        while (sub_pos < end_pos) {
          size_t chunk_end = sub_pos;
          while (chunk_end < end_pos) {
            const Utf8Char ch = decode_utf8_at(text, chunk_end);
            const size_t step = std::min(ch.len, end_pos - chunk_end);
            if (chunk_end > sub_pos && (chunk_end - sub_pos) + step > kMaxBpePretokenBytes) {
              break;
            }
            chunk_end += step;
          }
          if (chunk_end == sub_pos) chunk_end = sub_pos + 1;
          emit(sub_pos, chunk_end - sub_pos);
          sub_pos = chunk_end;
        }
      }
      pos += len;
    }
  };
  if (text.size() < kMinParallel) {
    for_each_piece(0, bytes.size(), [&](size_t start, size_t len) {
      byte_pair_encode(bytes.substr(start, len), out);
    });
    return;
  }

  // Keep CPU capacity for the two GPU submission threads. Concurrent
  // requests share the same limit on *extra* threads and may run inline.
  static std::atomic<unsigned> busy{0};
  static const unsigned limit = std::min(5u, std::thread::hardware_concurrency() / 2);
  struct Lease {
    unsigned count = 0;
    ~Lease() { busy.fetch_sub(count, std::memory_order_relaxed); }
  } lease;
  const size_t desired = std::min<size_t>(limit, bytes.size() / (kMinParallel / 2) - 1);
  unsigned active = busy.load(std::memory_order_relaxed);
  while (active < limit) {
    lease.count = std::min<unsigned>(desired, limit - active);
    if (busy.compare_exchange_weak(active, active + lease.count, std::memory_order_relaxed)) break;
    lease.count = 0;
  }
  const size_t parts = lease.count + 1;
  // An ASCII digit is a single pretoken. A newline followed by
  // non-whitespace also ends a pretoken, even inside a punctuation run.
  // At these cuts workers can scan and encode independently. Always
  // inspect the original input so regex lookahead is unchanged.
  std::vector<size_t> cuts(parts + 1);
  cuts.back() = bytes.size();
  for (size_t p = 1; p < parts; ++p) {
    const size_t target = bytes.size() * p / parts;
    const size_t end = std::min(target + 4096, bytes.size() - 1);
    for (size_t i = target; i < end; ++i) {
      if ((text[i] >= '0' && text[i] <= '9') ||
          (text[i] == '\n' && !is_unicode_space(decode_utf8_at(text, i + 1).cp))) {
        cuts[p] = i + 1;
        break;
      }
    }
    if (!cuts[p]) {
      cuts.clear();
      break;
    }
  }

  // Unbroken runs can exceed the BPE byte cap. Find exact UTF-8-safe
  // pieces first in that case, then distribute the expensive merges.
  std::vector<uint16_t> lengths;
  std::vector<size_t> first_piece;
  if (cuts.empty()) {
    cuts.resize(parts + 1);
    cuts.back() = bytes.size();
    first_piece.resize(parts + 1);
    lengths.reserve(bytes.size() / 3);
    size_t part = 1;
    size_t target = bytes.size() / parts;
    for_each_piece(0, bytes.size(), [&](size_t begin, size_t len) {
      if (part < parts && begin >= target) {
        cuts[part] = begin;
        first_piece[part++] = lengths.size();
        target = bytes.size() * part / parts;
      }
      lengths.push_back(static_cast<uint16_t>(len));
    });
    first_piece.back() = lengths.size();
  }
  std::vector<std::vector<int32_t>> chunks(parts);
  std::vector<std::future<void>> jobs;
  auto encode = [&](size_t part) {
    // A request-local table reuses exact byte sequences. Offsets stay
    // valid if a worker's output vector reallocates. No text is retained.
    struct Recent {
      std::string_view key;
      size_t start, count;
    };
    std::array<Recent, 512> recent{};
    auto& ids = chunks[part];
    auto encode_piece = [&](size_t start_byte, size_t len) {
      const auto piece = bytes.substr(start_byte, len);
      auto& entry = recent[PieceHash{}(piece) % recent.size()];
      if (piece == entry.key) {
        for (size_t j = 0; j < entry.count; ++j) ids.push_back(ids[entry.start + j]);
      } else {
        const size_t start = ids.size();
        byte_pair_encode(piece, ids);
        entry = {piece, start, ids.size() - start};
      }
    };
    if (first_piece.empty()) {
      ids.reserve((cuts[part + 1] - cuts[part]) / 2);
      for_each_piece(cuts[part], cuts[part + 1], encode_piece);
    } else {
      ids.reserve((first_piece[part + 1] - first_piece[part]) * 2);
      size_t offset = cuts[part];
      for (size_t i = first_piece[part]; i < first_piece[part + 1]; ++i) {
        encode_piece(offset, lengths[i]);
        offset += lengths[i];
      }
    }
  };
  for (size_t p = 0; p + 1 < parts; ++p)
    jobs.push_back(std::async(std::launch::async | std::launch::deferred, encode, p));
  encode(parts - 1);
  for (auto& job : jobs) job.get();
  size_t total = out.size();
  for (const auto& chunk : chunks) total += chunk.size();
  out.reserve(total);
  for (const auto& chunk : chunks) out.insert(out.end(), chunk.begin(), chunk.end());
}

std::vector<int32_t> Qwen4Tokenizer::tokenize_segment(const std::string& text,
                                                      bool allow_special) const {
  std::vector<int32_t> out;
  if (text.empty()) return out;
  if (!allow_special) {
    encode_ordinary(text, out);
    return out;
  }

  // Scan text for exact control-token substrings (all Qwen4 special tokens begin with '<').
  size_t pos = 0;
  size_t plain_start = 0;
  while (pos < text.size()) {
    if (text[pos] == '<') {
      int32_t matched_id = -1;
      size_t matched_len = 0;
      for (const auto& [sp, id] : specials_sorted_desc_) {
        if (pos + sp.size() <= text.size() &&
            std::memcmp(text.data() + pos, sp.data(), sp.size()) == 0) {
          matched_id = id;
          matched_len = sp.size();
          break;
        }
      }
      if (matched_id >= 0) {
        if (pos > plain_start) {
          encode_ordinary(text.substr(plain_start, pos - plain_start), out);
        }
        out.push_back(matched_id);
        pos += matched_len;
        plain_start = pos;
        continue;
      }
    }
    ++pos;
  }
  if (plain_start < text.size()) {
    encode_ordinary(text.substr(plain_start), out);
  }
  return out;
}

std::string Qwen4Tokenizer::decode_token_bytes(int32_t token_id) const {
  if (token_id < 0 || static_cast<size_t>(token_id) >= id_to_bytes_.size()) return "";
  return id_to_bytes_[static_cast<size_t>(token_id)];
}

bool Qwen4Tokenizer::is_special_token_id(int32_t token_id) const {
  return id_to_special_.find(token_id) != id_to_special_.end();
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& token_ids,
                                   bool skip_special_tokens) const {
  std::string out;
  for (int32_t id : token_ids) {
    if (skip_special_tokens && is_special_token_id(id)) continue;
    out.append(decode_token_bytes(id));
  }
  return out;
}

namespace {

void reorder_tool_results_vec(std::vector<JsonValue>& msgs) {
  for (size_t i = 0; i < msgs.size(); ++i) {
    if (!msgs[i].is_object()) continue;
    if (msgs[i].find("role") == nullptr || msgs[i].find("role")->as_string_or("") != "assistant") {
      continue;
    }
    const JsonValue* tcs = msgs[i].find("tool_calls");
    if (!tcs || !tcs->is_array() || tcs->as_array().size() < 2) continue;
    size_t run_start = i + 1;
    size_t run_end = run_start;
    while (run_end < msgs.size() && msgs[run_end].is_object() &&
           msgs[run_end].find("role") != nullptr &&
           msgs[run_end].find("role")->as_string_or("") == "tool") {
      ++run_end;
    }
    if (run_end - run_start < 2) continue;
    std::vector<std::string> expected_ids;
    for (const auto& tc : tcs->as_array()) {
      if (tc.is_object() && tc.find("id") && tc.find("id")->is_string()) {
        expected_ids.push_back(tc.find("id")->as_string());
      }
    }
    if (expected_ids.empty()) continue;
    std::vector<bool> used(run_end - run_start, false);
    std::vector<JsonValue> reordered;
    reordered.reserve(run_end - run_start);
    for (const auto& eid : expected_ids) {
      for (size_t k = 0; k < run_end - run_start; ++k) {
        if (used[k]) continue;
        const auto& tm = msgs[run_start + k];
        const std::string tcid =
            (tm.find("tool_call_id") && tm.find("tool_call_id")->is_string())
                ? tm.find("tool_call_id")->as_string()
                : "";
        if (tcid == eid) {
          reordered.push_back(std::move(msgs[run_start + k]));
          used[k] = true;
          break;
        }
      }
    }
    for (size_t k = 0; k < run_end - run_start; ++k) {
      if (!used[k]) reordered.push_back(std::move(msgs[run_start + k]));
    }
    for (size_t k = 0; k < reordered.size(); ++k) {
      msgs[run_start + k] = std::move(reordered[k]);
    }
    i = run_end - 1;
  }
}

std::string sanitize_utf8_bytes(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  const size_t n = raw.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char c0 = static_cast<unsigned char>(raw[i]);
    if (c0 < 0x80U) {
      out.push_back(static_cast<char>(c0));
      ++i;
      continue;
    }
    if (c0 >= 0xC2U && c0 <= 0xDFU && i + 1 < n) {
      const unsigned char c1 = static_cast<unsigned char>(raw[i + 1]);
      if ((c1 & 0xC0U) == 0x80U) {
        out.append(raw.data() + i, 2);
        i += 2;
        continue;
      }
    } else if (c0 >= 0xE0U && c0 <= 0xEFU && i + 2 < n) {
      const unsigned char c1 = static_cast<unsigned char>(raw[i + 1]);
      const unsigned char c2 = static_cast<unsigned char>(raw[i + 2]);
      const bool valid_cont = ((c1 & 0xC0U) == 0x80U) && ((c2 & 0xC0U) == 0x80U);
      const bool overlong = (c0 == 0xE0U && c1 < 0xA0U);
      const bool surrogate = (c0 == 0xEDU && c1 >= 0xA0U);
      if (valid_cont && !overlong && !surrogate) {
        out.append(raw.data() + i, 3);
        i += 3;
        continue;
      }
    } else if (c0 >= 0xF0U && c0 <= 0xF4U && i + 3 < n) {
      const unsigned char c1 = static_cast<unsigned char>(raw[i + 1]);
      const unsigned char c2 = static_cast<unsigned char>(raw[i + 2]);
      const unsigned char c3 = static_cast<unsigned char>(raw[i + 3]);
      const bool valid_cont = ((c1 & 0xC0U) == 0x80U) && ((c2 & 0xC0U) == 0x80U) &&
                              ((c3 & 0xC0U) == 0x80U);
      const bool overlong = (c0 == 0xF0U && c1 < 0x90U);
      const bool above_max = (c0 == 0xF4U && c1 >= 0x90U);
      if (valid_cont && !overlong && !above_max) {
        out.append(raw.data() + i, 4);
        i += 4;
        continue;
      }
    }
    out.append("\xEF\xBF\xBD", 3);
    ++i;
  }
  return out;
}

}  // namespace

void reorder_tool_results_messages(JsonValue& messages) {
  if (!messages.is_array()) return;
  reorder_tool_results_vec(messages.as_array_mut());
}

// ---------------------------------------------------------------------------
// Qwen4ChatEncoder (100% faithful to encoding_qwen4.py & processing_qwen4.py)
// ---------------------------------------------------------------------------
Status Qwen4Tokenizer::encode_chat(const JsonValue& messages,
                                   const JsonValue* tools,
                                   const ChatEncodingOptions& opts,
                                   const VisionExpansionInfo* vision,
                                   std::vector<int32_t>& out_ids,
                                   bool& out_prefilled_think_open) const {
  out_ids.clear();
  out_prefilled_think_open = false;
  if (!messages.is_array()) {
    return Status::error("Chat messages must be a JSON array");
  }

  // Normalize thinking controls matching Qwen4ChatEncoder.THINKING_MAPPING
  // plus OpenAI / Codex CLI 0.178.0 / DeepSeek Harness aliases:
  //   off|none|disabled -> off
  //   minimal|low -> low
  //   medium|high -> high
  //   xhigh|max|ultra|persistent -> xhigh
  std::string effort = opts.reasoning_effort;
  for (char& c : effort) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (effort == "medium") {
    effort = "high";
  } else if (effort == "minimal") {
    effort = "low";
  } else if (effort == "none" || effort == "disabled") {
    effort = "off";
  } else if (effort == "max" || effort == "ultra" || effort == "persistent") {
    effort = "xhigh";
  }
  if (opts.has_enable_thinking) {
    if (!opts.enable_thinking) {
      if (!effort.empty() && effort != "off") {
        return Status::error("Conflicting enable_thinking=false and reasoning_effort=" + effort);
      }
      effort = "off";
    } else {
      if (effort == "off") {
        return Status::error("Conflicting enable_thinking=true and reasoning_effort=off");
      }
      if (effort.empty()) effort = "high";
    }
  } else if (effort.empty()) {
    effort = "high";
  }
  if (effort != "xhigh" && effort != "high" && effort != "low" && effort != "off") {
    return Status::error("Unsupported reasoning_effort: " + effort);
  }
  const bool thinking_off = (effort == "off");

  struct Segment {
    std::string text;
    bool allow_special = false;
  };
  std::vector<Segment> segs;
  auto sp = [&](const std::string& s) {
    if (!s.empty()) segs.push_back({s, true});
  };
  auto dt = [&](const std::string& s) {
    if (!s.empty()) segs.push_back({s, false});
  };

  // Copy & normalize messages (developer -> system, preserve_thinking filtering,
  // and _reorder_tool_results() matching official encoding_qwen4.py:486-535!).
  std::vector<JsonValue> msgs = messages.as_array();
  int last_user_idx = -1;
  for (size_t i = 0; i < msgs.size(); ++i) {
    if (!msgs[i].is_object()) continue;
    auto& obj = msgs[i].as_object_mut();
    auto rit = obj.find("role");
    if (rit != obj.end() && rit->second.is_string()) {
      if (rit->second.as_string() == "developer") rit->second = std::string("system");
      if (rit->second.as_string() == "user") last_user_idx = static_cast<int>(i);
    }
  }
  // Reorder consecutive role=="tool" results by tool_call_id to match preceding assistant.tool_calls
  reorder_tool_results_vec(msgs);
  if (!opts.preserve_thinking && last_user_idx >= 0) {
    for (int i = 0; i < last_user_idx; ++i) {
      auto& obj = msgs[static_cast<size_t>(i)].as_object_mut();
      if (obj.count("role") && obj["role"].as_string_or("") == "assistant") {
        obj.erase("reasoning_content");
        obj.erase("reasoning");
      }
    }
  }

  // Prepend reasoning effort system instruction matching encoding_qwen4.py!
  {
    JsonValue eff_msg = JsonValue::object();
    eff_msg["role"] = "system";
    eff_msg["content"] = "Reasoning effort is set to " + effort + ".";
    msgs.insert(msgs.begin(), std::move(eff_msg));
  }

  // Normalize tools list
  std::vector<JsonValue> tools_norm;
  if (tools && tools->is_array()) {
    for (const auto& t : tools->as_array()) {
      if (!t.is_object()) continue;
      if (t.contains("function")) {
        JsonValue norm = t;
        norm["type"] = "function";
        tools_norm.push_back(std::move(norm));
      } else {
        JsonValue norm = JsonValue::object();
        norm["type"] = "function";
        norm["function"] = t;
        tools_norm.push_back(std::move(norm));
      }
    }
  }

  auto render_content = [&](std::vector<Segment>& dst, const JsonValue* content) {
    if (!content || content->is_null()) return;
    if (content->is_string()) {
      if (!content->as_string().empty()) dst.push_back({content->as_string(), false});
      return;
    }
    if (content->is_array()) {
      for (const auto& part : content->as_array()) {
        if (part.is_string()) {
          if (!part.as_string().empty()) dst.push_back({part.as_string(), false});
          continue;
        }
        if (!part.is_object()) continue;
        const std::string ptype = part.find("type") ? part.find("type")->as_string_or("") : "";
        if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
          const std::string txt = part.find("text") ? part.find("text")->as_string_or("") : "";
          if (!txt.empty()) dst.push_back({txt, false});
        } else if (ptype == "image" || ptype == "image_url" || ptype == "input_image") {
          dst.push_back({"<|vision_start|><|image_pad|><|vision_end|>", true});
        } else if (ptype == "video" || ptype == "video_url" || ptype == "input_video") {
          dst.push_back({"<|vision_start|><|video_pad|><|vision_end|>", true});
        } else if (ptype == "audio" || ptype == "audio_url") {
          dst.push_back({"<|audio_start|><|audio_pad|><|audio_end|>", true});
        }
      }
      return;
    }
    dst.push_back({content->dump(), false});
  };

  auto render_tools_block = [&]() {
    sp("# Tools\n\n"
       "You may call one or more functions to assist with the user query.\n\n"
       "You are provided with function signatures within <tools></tools> XML tags:\n"
       "<tools>\n");
    for (const auto& t : tools_norm) {
      dt(t.dump());
      sp("\n");
    }
    sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    sp("<tool_call>\n");
    dt("<function={function-name}>\n"
       "<parameter={parameter-name}>\n"
       "{parameter-value}\n"
       "</parameter>\n"
       "</function>\n");
    sp("</tool_call>");
  };

  for (size_t i = 0; i < msgs.size(); ++i) {
    const auto& m = msgs[i];
    if (!m.is_object()) continue;
    const std::string role = m.find("role") ? m.find("role")->as_string_or("") : "";
    const JsonValue* content = m.find("content");

    if (role == "system") {
      sp("<|im_start|>system\n");
      std::vector<Segment> csegs;
      render_content(csegs, content);
      bool has_text = false;
      for (const auto& s : csegs) {
        if (!s.text.empty()) has_text = true;
        segs.push_back(s);
      }
      if (i == 0 && !tools_norm.empty()) {
        if (has_text) sp("\n\n");
        render_tools_block();
      }
      sp("<|im_end|>\n");
    } else if (role == "user") {
      sp("<|im_start|>user\n");
      render_content(segs, content);
      sp("<|im_end|>\n");
    } else if (role == "tool") {
      sp("<|im_start|>tool\n");
      render_content(segs, content);
      sp("\n<|im_end|>\n");
    } else if (role == "assistant") {
      sp("<|im_start|>assistant\n");
      std::vector<Segment> cblock;
      render_content(cblock, content);
      for (auto& s : cblock) {
        if (s.text.empty()) continue;
        if (s.allow_special) break;
        s.text = ltrim_whitespace(s.text);
        if (!s.text.empty()) break;
      }
      for (auto it = cblock.rbegin(); it != cblock.rend(); ++it) {
        if (it->text.empty()) continue;
        if (it->allow_special) break;
        it->text = rtrim_whitespace(it->text);
        if (!it->text.empty()) break;
      }

      auto extract_reasoning_str = [](const JsonValue* rv) -> std::string {
        if (!rv || rv->is_null()) return "";
        if (rv->is_string()) return trim_whitespace(rv->as_string());
        if (rv->is_array()) {
          std::string acc;
          for (const auto& el : rv->as_array()) {
            std::string part;
            if (el.is_string()) part = el.as_string();
            else if (el.is_object() && el.find("text") && el.find("text")->is_string()) {
              part = el.find("text")->as_string();
            }
            if (!part.empty()) {
              if (!acc.empty()) acc += "\n";
              acc += part;
            }
          }
          return trim_whitespace(acc);
        }
        return "";
      };

      std::string reasoning = extract_reasoning_str(m.find("reasoning_content"));
      if (reasoning.empty()) reasoning = extract_reasoning_str(m.find("reasoning"));
      sp("<think>");
      dt(reasoning);
      sp("</think>");
      for (const auto& s : cblock) {
        if (!s.text.empty()) segs.push_back(s);
      }

      // Preserve top-level JSON object key order when re-encoding tool_calls[].function.arguments
      // so multi-turn Radix prefix cache hits are NOT broken by std::map alphabetical key sorting!
      auto parse_json_obj_ordered = [](const std::string& raw,
                                       std::vector<std::pair<std::string, JsonValue>>& out_kv) -> bool {
        out_kv.clear();
        size_t p = 0;
        const size_t n = raw.size();
        auto skip_ws = [&]() {
          while (p < n && (raw[p] == ' ' || raw[p] == '\t' || raw[p] == '\r' || raw[p] == '\n')) ++p;
        };
        auto scan_string = [&](size_t& end_out) -> bool {
          if (p >= n || raw[p] != '"') return false;
          size_t q = p + 1;
          while (q < n) {
            if (raw[q] == '\\') { q += 2; continue; }
            if (raw[q] == '"') { end_out = q + 1; return true; }
            ++q;
          }
          return false;
        };
        skip_ws();
        if (p >= n || raw[p] != '{') return false;
        ++p;
        skip_ws();
        if (p < n && raw[p] == '}') return true;
        while (p < n) {
          skip_ws();
          size_t kend = 0;
          if (!scan_string(kend)) return false;
          JsonValue kjson;
          std::string perr;
          if (!parse_json(raw.substr(p, kend - p), kjson, perr) || !kjson.is_string()) return false;
          std::string key = kjson.as_string();
          p = kend;
          skip_ws();
          if (p >= n || raw[p] != ':') return false;
          ++p;
          skip_ws();
          if (p >= n) return false;
          const size_t vstart = p;
          if (raw[p] == '"') {
            size_t vend = 0;
            if (!scan_string(vend)) return false;
            p = vend;
          } else if (raw[p] == '{' || raw[p] == '[') {
            int depth = 0;
            bool in_str = false;
            while (p < n) {
              char c = raw[p];
              if (in_str) {
                if (c == '\\') { p += 2; continue; }
                if (c == '"') in_str = false;
              } else {
                if (c == '"') in_str = true;
                else if (c == '{' || c == '[') ++depth;
                else if (c == '}' || c == ']') {
                  --depth;
                  if (depth == 0) { ++p; break; }
                }
              }
              ++p;
            }
            if (depth != 0) return false;
          } else {
            while (p < n && raw[p] != ',' && raw[p] != '}' && raw[p] != ' ' &&
                   raw[p] != '\t' && raw[p] != '\r' && raw[p] != '\n') {
              ++p;
            }
          }
          JsonValue vjson;
          if (!parse_json(raw.substr(vstart, p - vstart), vjson, perr)) return false;
          out_kv.emplace_back(std::move(key), std::move(vjson));
          skip_ws();
          if (p < n && raw[p] == ',') { ++p; continue; }
          if (p < n && raw[p] == '}') return true;
          return false;
        }
        return false;
      };

      if (const auto* tcs = m.find("tool_calls"); tcs && tcs->is_array()) {
        for (const auto& tc : tcs->as_array()) {
          if (!tc.is_object()) continue;
          const JsonValue* fn = tc.find("function");
          const std::string name =
              (fn && fn->is_object() && fn->find("name"))
                  ? fn->find("name")->as_string_or("")
                  : (tc.find("name") ? tc.find("name")->as_string_or("") : "");
          const JsonValue* args =
              (fn && fn->is_object()) ? fn->find("arguments") : tc.find("arguments");
          std::vector<std::pair<std::string, JsonValue>> ordered_kv;
          bool got_ordered = false;
          if (args && args->is_string()) {
            got_ordered = parse_json_obj_ordered(args->as_string(), ordered_kv);
          }
          JsonValue parsed_args;
          if (!got_ordered) {
            if (args && args->is_string()) {
              std::string perr;
              parse_json(args->as_string(), parsed_args, perr);
            } else if (args && args->is_object()) {
              parsed_args = *args;
            }
          }
          std::string body = "<function=" + name + ">\n";
          if (got_ordered) {
            for (const auto& [k, v] : ordered_kv) {
              body += "<parameter=" + k + ">\n";
              body += v.is_string() ? v.as_string() : v.dump();
              body += "\n</parameter>\n";
            }
          } else if (parsed_args.is_object()) {
            for (const auto& [k, v] : parsed_args.as_object()) {
              body += "<parameter=" + k + ">\n";
              body += v.is_string() ? v.as_string() : v.dump();
              body += "\n</parameter>\n";
            }
          }
          body += "</function>\n";
          sp("<tool_call>\n");
          dt(body);
          sp("</tool_call>");
        }
      }
      sp("<|im_end|>\n");
    }
  }

  if (opts.add_generation_prompt) {
    sp("<|im_start|>assistant\n");
    sp("<think>");
    if (thinking_off) {
      sp("</think>");
      out_prefilled_think_open = false;
    } else {
      out_prefilled_think_open = true;
    }
  }

  // Convert segments into token IDs (preserving anti-injection boundaries).
  std::vector<int32_t> raw_ids;
  for (const auto& s : segs) {
    auto tids = tokenize_segment(s.text, s.allow_special);
    raw_ids.insert(raw_ids.end(), tids.begin(), tids.end());
  }

  // If no vision grids provided, return unexpanded IDs directly.
  if (!vision || (vision->image_grids.empty() && vision->video_grids.empty())) {
    out_ids = std::move(raw_ids);
    return Status::ok();
  }

  // Expand single <|image_pad|> / <|video_pad|> placeholders in token space
  // matching processing_qwen4.py::_expand_pad_ids verbatim!
  const int32_t merge_area =
      std::max<int32_t>(1, vision->spatial_merge_size * vision->spatial_merge_size);
  size_t img_idx = 0;
  size_t img_slot_idx = 0;
  size_t vid_idx = 0;
  out_ids.reserve(raw_ids.size() + 2048);

  for (size_t i = 0; i < raw_ids.size(); ++i) {
    const int32_t tid = raw_ids[i];
    if (tid == kImagePad && img_idx < vision->image_grids.size()) {
      const int32_t tile_count =
          (img_slot_idx < vision->image_tile_counts.size() &&
           vision->image_tile_counts[img_slot_idx] > 1)
              ? vision->image_tile_counts[img_slot_idx]
              : 1;
      ++img_slot_idx;

      if (tile_count <= 1) {
        const auto g = vision->image_grids[img_idx++];
        const int32_t n_tok = std::max<int32_t>(1, (g[0] * g[1] * g[2]) / merge_area);
        out_ids.insert(out_ids.end(), static_cast<size_t>(n_tok), kImagePad);
      } else {
        // High-res auto-tiled (>4K/8K) image: emit 1 labeled overview + 4 labeled detail tiles,
        // each inside its own <|vision_start|>..<<|vision_end|> so mRoPE assigns exact per-tile 2D coords!
        const bool had_vs = (!out_ids.empty() && out_ids.back() == kVisionStart);
        if (had_vs) out_ids.pop_back();
        const bool has_ve = (i + 1 < raw_ids.size() && raw_ids[i + 1] == kVisionEnd);
        if (has_ve) ++i;

        for (int32_t t = 0; t < tile_count && img_idx < vision->image_grids.size(); ++t) {
          const std::string label =
              (img_idx < vision->image_tile_labels.size() &&
               !vision->image_tile_labels[img_idx].empty())
                  ? vision->image_tile_labels[img_idx]
                  : ("[Tile " + std::to_string(t + 1) + "/" + std::to_string(tile_count) + "]");
          auto lbl_ids = tokenize_segment(label + "\n", false);
          out_ids.insert(out_ids.end(), lbl_ids.begin(), lbl_ids.end());
          const auto g = vision->image_grids[img_idx++];
          const int32_t n_tok = std::max<int32_t>(1, (g[0] * g[1] * g[2]) / merge_area);
          out_ids.push_back(kVisionStart);
          out_ids.insert(out_ids.end(), static_cast<size_t>(n_tok), kImagePad);
          out_ids.push_back(kVisionEnd);
        }
      }
    } else if (tid == kVideoPad && vid_idx < vision->video_grids.size()) {
      // Remove surrounding single <|vision_start|> / <|vision_end|> if we emit per-frame pairs
      // matching processing_qwen4.py::replace_video_token:
      //   <t.d seconds><|vision_start|><|video_pad|>...<|vision_end|>
      const bool had_vs = (!out_ids.empty() && out_ids.back() == kVisionStart);
      if (had_vs) out_ids.pop_back();
      const bool has_ve = (i + 1 < raw_ids.size() && raw_ids[i + 1] == kVisionEnd);
      if (has_ve) ++i;

      const auto g = vision->video_grids[vid_idx];
      const int32_t num_frames = std::max<int32_t>(1, g[0]);
      const int32_t frame_seqlen = std::max<int32_t>(1, (g[1] * g[2]) / merge_area);
      const bool has_ts =
          (vid_idx < vision->video_timestamps.size() &&
           static_cast<int32_t>(vision->video_timestamps[vid_idx].size()) >= num_frames);
      for (int32_t f = 0; f < num_frames; ++f) {
        const double sec = has_ts ? vision->video_timestamps[vid_idx][static_cast<size_t>(f)]
                                  : (static_cast<double>(f) + 0.5);
        char ts_buf[64];
        std::snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", sec);
        auto ts_ids = tokenize_segment(ts_buf, true);
        out_ids.insert(out_ids.end(), ts_ids.begin(), ts_ids.end());
        out_ids.push_back(kVisionStart);
        out_ids.insert(out_ids.end(), static_cast<size_t>(frame_seqlen), kVideoPad);
        out_ids.push_back(kVisionEnd);
      }
      ++vid_idx;
    } else {
      out_ids.push_back(tid);
    }
  }
  return Status::ok();
}

// ---------------------------------------------------------------------------
// Qwen4StreamParser (Token-ID-level Reasoning + Tool-Call Streaming Parser)
// ---------------------------------------------------------------------------

Qwen4StreamParser::Qwen4StreamParser(const Qwen4Tokenizer& tok,
                                     bool prefilled_think_open,
                                     const JsonValue* tools_schema)
    : tok_(tok),
      tools_schema_(tools_schema),
      state_(prefilled_think_open ? State::InReasoning : State::InContent) {}

std::string Qwen4StreamParser::flush_utf8_complete(std::string& pending, bool force_all) {
  if (pending.empty()) return "";
  // Check trailing incomplete UTF-8 multi-byte sequence (up to 3 bytes).
  size_t valid_end = pending.size();
  for (size_t back = 1; back <= 3 && back <= pending.size(); ++back) {
    const unsigned char c = static_cast<unsigned char>(pending[pending.size() - back]);
    if (c < 0x80U) break;  // Complete ASCII at end
    if ((c & 0xC0U) == 0xC0U) {
      size_t expected = 1;
      if (c >= 0xC2U && c <= 0xDFU) expected = 2;
      else if (c >= 0xE0U && c <= 0xEFU) expected = 3;
      else if (c >= 0xF0U && c <= 0xF4U) expected = 4;
      if (expected > 1 && back < expected) {
        valid_end = pending.size() - back;
      }
      break;
    }
  }
  if (force_all) {
    // Drop any incomplete trailing multi-byte sequence on forced finish (e.g. max_tokens mid-CJK)
    // and sanitize any stray invalid UTF-8 bytes so emitted JSON is always valid UTF-8.
    std::string out = sanitize_utf8_bytes(pending.substr(0, valid_end));
    pending.clear();
    return out;
  }
  if (valid_end == 0) return "";
  std::string out = sanitize_utf8_bytes(pending.substr(0, valid_end));
  pending.erase(0, valid_end);
  return out;
}

const JsonValue* Qwen4StreamParser::find_param_schema(const std::string& fn_name,
                                                      const std::string& param_key) const {
  if (!tools_schema_ || !tools_schema_->is_array()) return nullptr;
  for (const auto& t : tools_schema_->as_array()) {
    if (!t.is_object()) continue;
    const JsonValue* fn = t.find("function") ? t.find("function") : &t;
    if (!fn || !fn->is_object()) continue;
    if (fn->find("name") && fn->find("name")->as_string_or("") == fn_name) {
      const JsonValue* params = fn->find("parameters");
      if (params && params->is_object()) {
        const JsonValue* props = params->find("properties");
        if (props && props->is_object()) {
          return props->find(param_key);
        }
      }
    }
  }
  return nullptr;
}

bool Qwen4StreamParser::parse_tool_call_body(const std::string& body, ParsedToolCall& out) {
  static std::atomic<uint64_t> g_tool_call_uid{1};
  auto assign_id_index = [&]() {
    if (active_tool_announced_) {
      out.index = active_tool_index_;
      out.id = active_tool_id_;
    } else {
      out.index = next_tool_index_++;
      out.id = "call_q4_" + std::to_string(g_tool_call_uid.fetch_add(1, std::memory_order_relaxed));
    }
  };

  // Fallback 1: JSON-formatted tool call: {"name": "...", "arguments": {...}}
  const std::string trimmed = trim_whitespace(body);
  if (!trimmed.empty() && trimmed.front() == '{') {
    JsonValue jtc;
    std::string perr;
    if (parse_json(trimmed, jtc, perr) && jtc.is_object()) {
      const JsonValue* fn = jtc.find("function");
      const JsonValue* src = (fn && fn->is_object()) ? fn : &jtc;
      if (const auto* nv = src->find("name"); nv && nv->is_string() && !nv->as_string().empty()) {
        assign_id_index();
        out.name = nv->as_string();
        if (const auto* av = src->find("arguments")) {
          if (av->is_string()) {
            JsonValue chk;
            std::string aerr;
            out.arguments_json = parse_json(av->as_string(), chk, aerr) ? av->as_string()
                                                                        : JsonValue::object().dump();
          } else if (av->is_object()) {
            out.arguments_json = av->dump();
          } else {
            out.arguments_json = "{}";
          }
        } else {
          out.arguments_json = "{}";
        }
        return true;
      }
    }
  }

  const std::string fn_open = "<function=";
  const size_t fn_pos = body.find(fn_open);
  if (fn_pos == std::string::npos) return false;
  const size_t name_start = fn_pos + fn_open.size();
  const size_t name_end = body.find('>', name_start);
  if (name_end == std::string::npos) return false;

  const std::string fn_name = trim_whitespace(body.substr(name_start, name_end - name_start));
  if (fn_name.empty()) return false;
  const size_t fn_close = body.find("</function>", name_end);
  const std::string inner =
      (fn_close == std::string::npos) ? body.substr(name_end + 1)
                                      : body.substr(name_end + 1, fn_close - (name_end + 1));

  // Helper matching qwen4_detector.py: inspect type / type[] / anyOf / oneOf schemas cleanly.
  auto collect_schema_types = [](const JsonValue* ps, std::vector<std::string>& types) {
    auto add_from = [&](const JsonValue* s) {
      if (!s || !s->is_object()) return;
      if (const auto* tv = s->find("type")) {
        if (tv->is_string()) types.push_back(tv->as_string());
        else if (tv->is_array()) {
          for (const auto& el : tv->as_array()) {
            if (el.is_string()) types.push_back(el.as_string());
          }
        }
      }
    };
    add_from(ps);
    if (ps && ps->is_object()) {
      for (const char* comb : {"anyOf", "oneOf"}) {
        if (const auto* arr = ps->find(comb); arr && arr->is_array()) {
          for (const auto& sub : arr->as_array()) add_from(&sub);
        }
      }
    }
  };

  JsonValue args_obj = JsonValue::object();
  size_t pos = 0;
  const std::string p_open = "<parameter=";
  const std::string p_close = "</parameter>";
  while (true) {
    const size_t po = inner.find(p_open, pos);
    if (po == std::string::npos) break;
    const size_t ks = po + p_open.size();
    const size_t ke = inner.find('>', ks);
    if (ke == std::string::npos) break;
    const std::string key = trim_whitespace(inner.substr(ks, ke - ks));
    size_t vs = ke + 1;
    if (vs < inner.size() && inner[vs] == '\r') ++vs;
    if (vs < inner.size() && inner[vs] == '\n') ++vs;

    const size_t pc = inner.find(p_close, vs);
    const bool truncated_param = (pc == std::string::npos);
    size_t ve = truncated_param ? inner.size() : pc;
    if (ve > vs && inner[ve - 1] == '\n') --ve;
    if (ve > vs && inner[ve - 1] == '\r') --ve;

    const std::string raw_val = inner.substr(vs, ve - vs);
    const JsonValue* pschema = find_param_schema(fn_name, key);
    std::vector<std::string> stypes;
    collect_schema_types(pschema, stypes);
    auto has_type = [&](const char* t) {
      return std::find(stypes.begin(), stypes.end(), t) != stypes.end();
    };
    const bool allows_string = has_type("string");
    const bool allows_non_string =
        has_type("integer") || has_type("number") || has_type("boolean") ||
        has_type("object") || has_type("array");

    if (allows_string && !allows_non_string) {
      // Pure string (or ["string","null"] / anyOf string|null): preserve "123"/"true" as string,
      // unless explicitly "null" when null is allowed.
      if (has_type("null") && trim_whitespace(raw_val) == "null") {
        args_obj[key] = JsonValue(nullptr);
      } else {
        args_obj[key] = raw_val;
      }
    } else {
      JsonValue parsed;
      std::string perr;
      if (parse_json(raw_val, parsed, perr)) {
        bool valid_for_schema = stypes.empty();
        if (!valid_for_schema) {
          if (parsed.is_null() && has_type("null")) valid_for_schema = true;
          else if (parsed.is_bool() && has_type("boolean")) valid_for_schema = true;
          else if (parsed.is_number() && (has_type("number") || has_type("integer"))) valid_for_schema = true;
          else if (parsed.is_object() && has_type("object")) valid_for_schema = true;
          else if (parsed.is_array() && has_type("array")) valid_for_schema = true;
          else if (parsed.is_string() && allows_string) valid_for_schema = true;
        }
        args_obj[key] = valid_for_schema ? std::move(parsed) : JsonValue(raw_val);
      } else {
        args_obj[key] = raw_val;
      }
    }
    if (truncated_param) break;
    pos = pc + p_close.size();
  }

  assign_id_index();
  out.name = fn_name;
  out.arguments_json = args_obj.dump();
  return !out.name.empty();
}

StreamDelta Qwen4StreamParser::push_token(int32_t token_id) {
  StreamDelta delta;

  // Stop ONLY on <|im_end|> (248046)! Ignore <|endoftext|> (248044) so long <think> reasoning
  // never aborts mid-thought with empty content (Strata #9245).
  if (token_id == Qwen4Tokenizer::kImEnd) {
    return finish();
  }
  if (token_id == Qwen4Tokenizer::kEosEndoftext) {
    return delta;
  }

  // Control token state transitions (ID-level, immune to literal text in content!)
  if (token_id == Qwen4Tokenizer::kThinkOpen) {
    state_ = State::InReasoning;
    return delta;
  }
  if (token_id == Qwen4Tokenizer::kThinkClose) {
    if (state_ == State::InReasoning) {
      delta.reasoning_delta = flush_utf8_complete(utf8_buf_, true);
      full_reasoning_ += delta.reasoning_delta;
    }
    state_ = State::InContent;
    return delta;
  }
  if (token_id == Qwen4Tokenizer::kToolCallOpen) {
    if (state_ == State::InContent) {
      delta.content_delta = flush_utf8_complete(utf8_buf_, true);
      full_content_ += delta.content_delta;
    } else if (state_ == State::InReasoning) {
      delta.reasoning_delta = flush_utf8_complete(utf8_buf_, true);
      full_reasoning_ += delta.reasoning_delta;
    }
    tool_buf_.clear();
    active_tool_announced_ = false;
    active_tool_index_ = -1;
    active_tool_id_.clear();
    active_tool_name_.clear();
    state_ = State::InToolCall;
    return delta;
  }
  if (token_id == Qwen4Tokenizer::kToolCallClose) {
    if (state_ == State::InToolCall) {
      std::string raw_tc = tool_buf_;
      std::string safe_tc = flush_utf8_complete(raw_tc, true);
      ParsedToolCall tc;
      if (parse_tool_call_body(safe_tc, tc)) {
        all_tool_calls_.push_back(tc);
        delta.tool_calls.push_back(std::move(tc));
      } else if (!safe_tc.empty()) {
        full_content_ += safe_tc;
        delta.content_delta += safe_tc;
      }
      tool_buf_.clear();
      active_tool_announced_ = false;
      active_tool_index_ = -1;
      active_tool_id_.clear();
      active_tool_name_.clear();
      state_ = State::InContent;
    }
    return delta;
  }

  // Skip other non-printable special tokens
  if (tok_.is_special_token_id(token_id)) return delta;

  const std::string piece = tok_.decode_token_bytes(token_id);
  if (piece.empty()) return delta;

  if (state_ == State::InToolCall) {
    tool_buf_ += piece;
    // Emit early tool-call header delta as soon as <function=NAME> arrives so streaming clients
    // see immediate progress even on multi-KB apply_patch / write_file payloads (Strata #7132)!
    if (!active_tool_announced_) {
      const std::string fn_open = "<function=";
      const size_t fn_pos = tool_buf_.find(fn_open);
      if (fn_pos != std::string::npos) {
        const size_t ns = fn_pos + fn_open.size();
        const size_t ne = tool_buf_.find('>', ns);
        if (ne != std::string::npos) {
          const std::string fn_name = trim_whitespace(tool_buf_.substr(ns, ne - ns));
          if (!fn_name.empty()) {
            static std::atomic<uint64_t> g_early_tool_uid{1000000};
            active_tool_announced_ = true;
            active_tool_index_ = next_tool_index_++;
            active_tool_id_ =
                "call_q4_" + std::to_string(g_early_tool_uid.fetch_add(1, std::memory_order_relaxed));
            active_tool_name_ = fn_name;
            ParsedToolCall start_tc;
            start_tc.index = active_tool_index_;
            start_tc.id = active_tool_id_;
            start_tc.name = active_tool_name_;
            start_tc.arguments_json.clear();
            delta.tool_call_starts.push_back(std::move(start_tc));
          }
        }
      }
    }
    return delta;
  }

  utf8_buf_ += piece;
  std::string ready = flush_utf8_complete(utf8_buf_, false);
  if (!ready.empty()) {
    if (state_ == State::InReasoning) {
      full_reasoning_ += ready;
      delta.reasoning_delta = std::move(ready);
    } else {
      full_content_ += ready;
      delta.content_delta = std::move(ready);
    }
  }
  return delta;
}

StreamDelta Qwen4StreamParser::finish() {
  StreamDelta delta;
  if (!utf8_buf_.empty()) {
    std::string tail = flush_utf8_complete(utf8_buf_, true);
    if (state_ == State::InReasoning) {
      full_reasoning_ += tail;
      delta.reasoning_delta = std::move(tail);
    } else if (state_ == State::InContent) {
      full_content_ += tail;
      delta.content_delta = std::move(tail);
    }
  }
  // Never silently discard buffered tool calls if max_tokens / <|im_end|> fires mid-tool-call!
  if (state_ == State::InToolCall && !tool_buf_.empty()) {
    std::string raw_tc = tool_buf_;
    std::string safe_tc = flush_utf8_complete(raw_tc, true);
    ParsedToolCall tc;
    if (parse_tool_call_body(safe_tc, tc)) {
      all_tool_calls_.push_back(tc);
      delta.tool_calls.push_back(std::move(tc));
    } else if (!safe_tc.empty()) {
      full_content_ += safe_tc;
      delta.content_delta += safe_tc;
    }
    tool_buf_.clear();
    active_tool_announced_ = false;
    active_tool_index_ = -1;
    active_tool_id_.clear();
    active_tool_name_.clear();
    state_ = State::InContent;
  }
  return delta;
}

}  // namespace ait::host
