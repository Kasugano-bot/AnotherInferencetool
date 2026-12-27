// Count exactly the single-turn, thinking-off requests used by bench_long.py.
// One JSON string on stdin per prompt. Reuse the server tokenizer for all rows.
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "../src/host/tokenizer.h"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: ait_chat_tokens <tokenizer-directory>\n";
    return 2;
  }
  ait::host::Qwen4Tokenizer tokenizer;
  if (auto st = tokenizer.load(argv[1]); !st) {
    std::cerr << st.message << '\n';
    return 1;
  }
  ait::host::ChatEncodingOptions options;
  options.has_enable_thinking = true;
  options.enable_thinking = false;
  options.reasoning_effort = "off";
  std::string line;
  while (std::getline(std::cin, line)) {
    ait::JsonValue content;
    std::string error;
    if (!ait::parse_json(line, content, error) || !content.is_string()) {
      std::cerr << "Expected a JSON string\n";
      return 2;
    }
    auto user = ait::JsonValue::object();
    user["role"] = "user";
    user["content"] = std::move(content);
    auto messages = ait::JsonValue::array();
    messages.push_back(std::move(user));
    std::vector<int32_t> ids;
    bool thinking = false;
    if (auto st = tokenizer.encode_chat(messages, nullptr, options, nullptr, ids, thinking); !st) {
      std::cerr << st.message << '\n';
      return 1;
    }
    std::cout << ids.size() << std::endl;
  }
  return std::cin.eof() ? 0 : 1;
}
