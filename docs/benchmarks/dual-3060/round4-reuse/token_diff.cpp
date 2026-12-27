// Emit a length and the token IDs of each segment for binary comparison.
// Run in two builds against the same vocabulary on the same architecture.
#include "host/tokenizer.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 3) return 3;
  ait::host::Qwen4Tokenizer tok;
  if (!tok.load(argv[1])) return 2;
  std::mt19937 rng(7153);
  const std::vector<std::string> corpus{
      "    ", "\n", " \t\r\n \r\n", "\t", "Don't", "abc", "'s", "'LL", "12", "77", "９",
      "字", "字A", "。", "中文对话", "🌙", "\u0301", "\u2009", "?", "#", ". \n", "<|im_end|>",
      "<think>", " y", "1a8", "A_7", "1234567", "data:", "𝘢𝘣𝘤", "、", " ", "?!?", "\r\n ",
      "\r\n\r\n", "한글", "上海", "　", "\u2029", "\x80", "\xe3\x82", "\xc0", std::string(1, 0),
      std::string("ab\0c", 4), std::string(264, 'X'), std::string(520, '!')};
  std::ofstream out(argv[2], std::ios::binary);
  if (!out) return 1;
  uint64_t total = 0, bytes = 0, rows = 0;
  for (int i = 0; i < 72; ++i) {
    const int offset = i < 12 ? i - 6 : static_cast<int>(rng() % (384 * 1024));
    const size_t n = 96 * 1024 + offset;
    std::string s;
    while (s.size() < n) {
      switch (i % 9) {
        case 0: s += corpus[rng() % corpus.size()]; break;
        case 1: s += "中\r\n \t\r\n🚀\u0301\n"; break;
        case 2: s += "文中文文。长句 abc. \t"; break;
        case 3: s += "’  0abcdef_2 3'LL 4'vE"; break;
        case 4: s += "   \r\t \r\n\n \n "; break;
        case 5: s += std::string(20000, 'a') + "0"; break;
        case 6: s += "😎!#%?!!\r\n\r\n\r\n! \n?"; break;
        case 7: s += static_cast<char>(rng() % 256); break;
        default: s += "\r\n12A你好 <think>5"; break;
      }
    }
    s.resize(n);
    for (bool special : {false, true}) {
      const auto ids = tok.tokenize_segment(s, special);
      const uint64_t m = ids.size();
      out.write(reinterpret_cast<const char*>(&m), sizeof(m));
      out.write(reinterpret_cast<const char*>(ids.data()), m * sizeof(int32_t));
      total += m;
      bytes += n;
      ++rows;
    }
  }
  out.close();
  if (!out) return 1;
  std::cout << rows << " streams, " << bytes << " bytes, " << total << " tokens\n";
}
