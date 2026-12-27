#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ait/config.h"
#include "ait/json.h"
#include "ait/tensor.h"

namespace ait::host {

// RFC 4648 Base64 decoder (ignores ASCII whitespace; supports standard and URL-safe alphabet).
bool base64_decode(const std::string& input, std::vector<uint8_t>& out);

// Reorders consecutive role=="tool" messages to match the preceding assistant.tool_calls[]
// ID order (matching Qwen4 encoding_qwen4.py::_reorder_tool_results). Call BEFORE
// extract_media_inputs() so visual embeddings align 1:1 with reordered tool_call_ids.
void reorder_tool_results_messages(JsonValue& messages);

struct ChatEncodingOptions {
  bool add_generation_prompt = true;
  bool has_enable_thinking = false;
  bool enable_thinking = true;
  std::string reasoning_effort = "high";  // "xhigh" | "high" | "low" | "off" | ""
  bool preserve_thinking = true;
};

struct VisionExpansionInfo {
  // For each image (or expanded high-res tile) in reading order: grid_thw = {T, H, W}
  std::vector<std::array<int32_t, 3>> image_grids;
  // Optional tile count per original user image placeholder (default 1 when empty)
  std::vector<int32_t> image_tile_counts;
  // Optional per-tile label aligned 1:1 with image_grids (empty string for untiled images)
  std::vector<std::string> image_tile_labels;
  // For each video in reading order: grid_thw = {T, H, W} + per-frame-pair timestamps
  std::vector<std::array<int32_t, 3>> video_grids;
  std::vector<std::vector<double>> video_timestamps;
  int32_t spatial_merge_size = 2;
};

// Faithful Qwen4 BPE Tokenizer + Chat Encoder matching tokenization_qwen4.py & encoding_qwen4.py.
class Qwen4Tokenizer {
 public:
  // Verified Qwen4 special / control token IDs
  static constexpr int32_t kEosEndoftext = 248044;
  static constexpr int32_t kImStart = 248045;
  static constexpr int32_t kImEnd = 248046;
  static constexpr int32_t kVisionStart = 248053;
  static constexpr int32_t kVisionEnd = 248054;
  static constexpr int32_t kVisionPad = 248055;
  static constexpr int32_t kImagePad = 248056;
  static constexpr int32_t kVideoPad = 248057;
  static constexpr int32_t kToolCallOpen = 248058;
  static constexpr int32_t kToolCallClose = 248059;
  static constexpr int32_t kToolRespOpen = 248066;
  static constexpr int32_t kToolRespClose = 248067;
  static constexpr int32_t kThinkOpen = 248068;
  static constexpr int32_t kThinkClose = 248069;
  static constexpr int32_t kAudioStart = 248070;
  static constexpr int32_t kAudioEnd = 248071;
  static constexpr int32_t kAudioPad = 248076;
  static constexpr int32_t kVocabSize = 248320;

  Qwen4Tokenizer() = default;

  // Load from model directory or direct path to tiktoken.model / tokenizer.json.
  Status load(const std::string& path);

  // Initialize minimal byte-level fallback vocabulary (for unit tests without tiktoken.model).
  void init_minimal_fallback();

  bool is_loaded() const { return loaded_; }
  int32_t vocab_size() const { return static_cast<int32_t>(id_to_bytes_.size()); }

  // Core Qwen4 TokenizerProtocol:
  //   allow_special=true  -> recognize protocol control tokens (scaffolding)
  //   allow_special=false -> anti-injection mode: special strings encode as ordinary BPE bytes
  std::vector<int32_t> tokenize_segment(const std::string& text, bool allow_special = false) const;

  // Decode raw bytes for a single token ID (or sequence of token IDs).
  std::string decode_token_bytes(int32_t token_id) const;
  std::string decode(const std::vector<int32_t>& token_ids, bool skip_special_tokens = false) const;
  bool is_special_token_id(int32_t token_id) const;
  bool is_eos_token_id(int32_t token_id) const {
    return token_id == kImEnd || token_id == kEosEndoftext;
  }

  // Render OpenAI-compatible messages + tools into exact anti-injection Qwen4 token IDs,
  // expanding image/video placeholders in token space when `vision` is provided.
  Status encode_chat(const JsonValue& messages,
                     const JsonValue* tools,
                     const ChatEncodingOptions& opts,
                     const VisionExpansionInfo* vision,
                     std::vector<int32_t>& out_ids,
                     bool& out_prefilled_think_open) const;

 private:
  Status load_tiktoken_file(const std::string& tiktoken_path,
                            const std::string& tokenizer_config_path);
  Status load_hf_tokenizer_json(const std::string& json_path);
  void register_default_special_tokens();
  void encode_ordinary(const std::string& text, std::vector<int32_t>& out) const;
  void byte_pair_encode(std::string_view piece, std::vector<int32_t>& out) const;

  bool loaded_ = false;
  std::vector<std::string> id_to_bytes_;
  struct PieceHash {
    using is_transparent = void;
    size_t operator()(std::string_view key) const noexcept { return std::hash<std::string_view>{}(key); }
  };
  std::unordered_map<std::string, int32_t, PieceHash, std::equal_to<>> bytes_to_id_;
  std::unordered_map<std::string, int32_t> special_to_id_;
  std::vector<std::pair<std::string, int32_t>> specials_sorted_desc_;
  std::unordered_map<int32_t, std::string> id_to_special_;
};

// Parsed tool call matching OpenAI Chat Completions format.
struct ParsedToolCall {
  int32_t index = 0;
  std::string id;
  std::string name;
  std::string arguments_json;
};

struct StreamDelta {
  std::string reasoning_delta;
  std::string content_delta;
  // Early header announcements when <function=NAME> arrives (before arguments finish buffering).
  std::vector<ParsedToolCall> tool_call_starts;
  std::vector<ParsedToolCall> tool_calls;
};

// Token-ID-level streaming Qwen4 Reasoning (<think>...</think>) & Tool-Call parser
// matching encoding_qwen4.py::parse_assistant_response_ids & qwen4_detector.py.
class Qwen4StreamParser {
 public:
  explicit Qwen4StreamParser(const Qwen4Tokenizer& tok,
                             bool prefilled_think_open = true,
                             const JsonValue* tools_schema = nullptr);

  // Feed one generated token ID; returns incremental UTF-8-safe deltas & completed tool calls.
  StreamDelta push_token(int32_t token_id);

  // Flush any buffered bytes on end-of-stream.
  StreamDelta finish();

  bool has_tool_calls() const { return !all_tool_calls_.empty(); }
  const std::string& full_reasoning() const { return full_reasoning_; }
  const std::string& full_content() const { return full_content_; }
  const std::vector<ParsedToolCall>& all_tool_calls() const { return all_tool_calls_; }

 private:
  enum class State : uint8_t { InReasoning, InContent, InToolCall };

  std::string flush_utf8_complete(std::string& pending_bytes, bool force_all);
  bool parse_tool_call_body(const std::string& body, ParsedToolCall& out);
  const JsonValue* find_param_schema(const std::string& fn_name, const std::string& param_key) const;

  const Qwen4Tokenizer& tok_;
  const JsonValue* tools_schema_ = nullptr;
  State state_ = State::InContent;
  std::string utf8_buf_;
  std::string tool_buf_;
  bool active_tool_announced_ = false;
  int32_t active_tool_index_ = -1;
  std::string active_tool_id_;
  std::string active_tool_name_;
  std::string full_reasoning_;
  std::string full_content_;
  std::vector<ParsedToolCall> all_tool_calls_;
  int32_t next_tool_index_ = 0;
};

}  // namespace ait::host
