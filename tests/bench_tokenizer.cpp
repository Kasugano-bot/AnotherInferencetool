// CPU-only timing on the real vocabulary. Feed the same synthetic fixture to
// both revisions and compare all five binary token streams outside the timer.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "../src/host/tokenizer.h"

namespace {

std::string sample(int kind) {
  std::string text;
  std::mt19937 random(43);
  for (int i = 0; i < (kind == 3 ? 12 : 6400); ++i) {
    if (kind == 0) {
      text += "第" + std::to_string(i) + "条记录。这是需要验证的长上下文，比较中文提示词编码时间和模型首段输出速度。\n";
    } else if (kind == 1) {
      text += "  for (const auto& element_" + std::to_string(i) +
              " : labels) { instance.perform(element, thread_id); }\n";
    } else if (kind == 2) {
      for (int j = 0; j < 36; ++j) {
        const unsigned cp = 0x4e00 + random() % 1000;
        text += static_cast<char>(0xe0 | (cp >> 12));
        text += static_cast<char>(0x80 | ((cp >> 6) & 63));
        text += static_cast<char>(0x80 | (cp & 63));
      }
      text += "。\n";
    } else {
      text += "这是一个中英文 OpenAI ChatGPT 123 预算消息。\n";
    }
  }
  return text;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "Usage: bench_tokenizer <tokenizer-directory> <ledger-262080.json> <new-output-directory>\n";
    return 2;
  }
  ait::host::Qwen4Tokenizer tokenizer;
  if (auto st = tokenizer.load(argv[1]); !st) {
    std::cerr << st.message << '\n';
    return 1;
  }
  std::ifstream fixture(argv[2], std::ios::binary);
  std::string ledger((std::istreambuf_iterator<char>(fixture)), {});
  if (ledger.empty() || fixture.bad()) {
    std::cerr << "Expected a readable synthetic ledger fixture\n";
    return 1;
  }
  const std::filesystem::path output(argv[3]);
  std::error_code ec;
  if (!std::filesystem::create_directory(output, ec)) {
    std::cerr << "Expected a new output directory\n";
    return 1;
  }
  std::cout << "case,bytes,tokens,median_ms\n";
  const char* labels[] = {"ledger_json", "zh_repeated", "cpp", "cjk_random", "short"};
  for (int j = 0; j < 5; ++j) {
    const std::string text = j ? sample(j - 1) : std::move(ledger);
    const auto ref = tokenizer.tokenize_segment(text, false);
    const int repeats = j == 4 ? 200 : 1;
    std::vector<double> samples;
    for (int i = 0; i < 5; ++i) {
      const auto start = std::chrono::steady_clock::now();
      for (int k = 0; k < repeats; ++k) {
        if (tokenizer.tokenize_segment(text, false) != ref) {
          std::cerr << "Inconsistent token sequence for " << labels[j] << '\n';
          return 1;
        }
      }
      const auto elapsed = std::chrono::steady_clock::now() - start;
      samples.push_back(std::chrono::duration<double, std::milli>(elapsed).count() / repeats);
    }
    std::sort(samples.begin(), samples.end());
    std::ofstream tokens(output / (std::string(labels[j]) + ".tok"), std::ios::binary);
    tokens.write(reinterpret_cast<const char*>(ref.data()), ref.size() * sizeof(int32_t));
    tokens.close();
    if (!tokens) {
      std::cerr << "Could not save " << labels[j] << '\n';
      return 1;
    }
    std::cout << labels[j] << ',' << text.size() << ',' << ref.size() << ','
              << std::fixed << std::setprecision(4) << samples[2] << '\n';
  }
}
