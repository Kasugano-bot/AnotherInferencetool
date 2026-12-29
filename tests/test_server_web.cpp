#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "ait/config.h"
#include "ait/json.h"
#include "ait/telemetry.h"
#include "idle_connections.h"
#include "tokenizer.h"
#include "web_search.h"

namespace {

#define CHECK(cond)                                                                           \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond << std::endl;       \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

bool is_valid_utf8(const std::string& s) {
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80U) {
      ++i;
      continue;
    }
    if (c0 >= 0xC2U && c0 <= 0xDFU && i + 1 < n) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
      if ((c1 & 0xC0U) == 0x80U) {
        i += 2;
        continue;
      }
    } else if (c0 >= 0xE0U && c0 <= 0xEFU && i + 2 < n) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
      if (((c1 & 0xC0U) == 0x80U) && ((c2 & 0xC0U) == 0x80U) &&
          !(c0 == 0xE0U && c1 < 0xA0U) && !(c0 == 0xEDU && c1 >= 0xA0U)) {
        i += 3;
        continue;
      }
    } else if (c0 >= 0xF0U && c0 <= 0xF4U && i + 3 < n) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
      if (((c1 & 0xC0U) == 0x80U) && ((c2 & 0xC0U) == 0x80U) && ((c3 & 0xC0U) == 0x80U) &&
          !(c0 == 0xF0U && c1 < 0x90U) && !(c0 == 0xF4U && c1 >= 0x90U)) {
        i += 4;
        continue;
      }
    }
    return false;
  }
  return true;
}

void test_utf8_truncate_safe() {
  using ait::server::utf8_truncate_safe;
  const std::string cjk = "你好世界";  // 12 bytes (4 x 3-byte chars)
  CHECK(utf8_truncate_safe(cjk, 0).empty());
  CHECK(utf8_truncate_safe(cjk, 1).empty());
  CHECK(utf8_truncate_safe(cjk, 2).empty());
  CHECK(utf8_truncate_safe(cjk, 3) == "你");
  CHECK(utf8_truncate_safe(cjk, 4) == "你");
  CHECK(utf8_truncate_safe(cjk, 5) == "你");
  CHECK(utf8_truncate_safe(cjk, 6) == "你好");
  CHECK(utf8_truncate_safe(cjk, 11) == "你好世");
  CHECK(utf8_truncate_safe(cjk, 12) == cjk);
  CHECK(utf8_truncate_safe(cjk, 100) == cjk);

  const std::string emoji = "🚀🎉🔥";  // 12 bytes (3 x 4-byte chars)
  for (size_t cut = 0; cut <= 14; ++cut) {
    const std::string t = utf8_truncate_safe(emoji, cut);
    CHECK(t.size() <= cut);
    CHECK(is_valid_utf8(t));
  }
  CHECK(utf8_truncate_safe(emoji, 7) == "🚀");
  CHECK(utf8_truncate_safe(emoji, 8) == "🚀🎉");

  // Pre-truncated trailing multi-byte sequence and stray continuation bytes
  const std::string broken_tail = std::string("Rust\xE4\xBD", 6);
  CHECK(utf8_truncate_safe(broken_tail, 6) == "Rust");
  CHECK(utf8_truncate_safe(std::string("\x80\x80", 2), 2).empty());
  CHECK(utf8_truncate_safe(std::string("ab\xF0\x9F", 4), 4) == "ab");
  std::cout << "[PASS] utf8_truncate_safe\n";
}

void test_content_type_and_ssrf_edge_cases() {
  using ait::server::is_text_content_type;
  using ait::server::validate_public_fetch_url;

  CHECK(is_text_content_type("text/html; charset=utf-8"));
  CHECK(is_text_content_type("TEXT/PLAIN"));
  CHECK(is_text_content_type("application/json; charset=UTF-8"));
  CHECK(is_text_content_type("application/xhtml+xml"));
  CHECK(is_text_content_type("application/rss+xml"));
  CHECK(is_text_content_type("application/ld+json"));
  CHECK(!is_text_content_type("image/png"));
  CHECK(!is_text_content_type("image/jpeg"));
  CHECK(!is_text_content_type("application/pdf"));
  CHECK(!is_text_content_type("application/octet-stream"));
  CHECK(!is_text_content_type("video/mp4"));
  CHECK(!is_text_content_type("audio/mpeg"));

  const char* kMustBlock[] = {
      // Non-http schemes & userinfo
      "file:///etc/passwd",
      "ftp://1.1.1.1/",
      "http://user:pass@1.1.1.1/",
      // Empty / invalid ports
      "http://1.1.1.1:/",
      "https://example.com:/path",
      "http://[2606:4700:4700::1111]:/",
      "http://1.1.1.1:0/",
      "http://1.1.1.1:70000/",
      "http://1.1.1.1:abc/",
      "http://[2606:4700:4700::1111]junk/",
      // IPv4 private / loopback / CGNAT / TEST-NET-1,2,3 / benchmark / multicast / reserved
      "http://0.0.0.0/",
      "http://127.0.0.1/",
      "http://10.0.0.1/",
      "http://100.64.0.1/",
      "http://100.127.255.254/",
      "http://169.254.169.254/latest/meta-data/",
      "http://172.16.0.1/",
      "http://192.0.0.1/",
      "http://192.0.2.1/",
      "http://192.168.1.1/",
      "http://198.18.0.1/",
      "http://198.19.255.254/",
      "http://198.51.100.1/",
      "http://203.0.113.1/",
      "http://224.0.0.1/",
      "http://240.0.0.1/",
      "http://255.255.255.255/",
      // IPv6 loopback / unspecified / IPv4-compat / IPv4-mapped / NAT64 / 6to4 / ULA / link-local / site-local / multicast
      "http://[::]/",
      "http://[::1]/",
      "http://[::127.0.0.1]/",
      "http://[::10.0.0.1]/",
      "http://[::ffff:127.0.0.1]/",
      "http://[::ffff:198.51.100.1]/",
      "http://[64:ff9b::127.0.0.1]/",
      "http://[64:ff9b::169.254.169.254]/",
      "http://[64:ff9b:1::1]/",
      "http://[2002:7f00:1::]/",
      "http://[2002:c0a8:101::]/",
      "http://[2001:db8::1]/",
      "http://[2001:0::1]/",
      "http://[fc00::1]/",
      "http://[fd12:3456::1]/",
      "http://[fe80::1]/",
      "http://[fec0::1]/",
      "http://[ff02::1]/",
      "http://localhost./",
      "http://foo.localhost/",
      "http://service.internal/",
  };
  for (const char* u : kMustBlock) {
    std::string h, p, ip, err;
    if (validate_public_fetch_url(u, h, p, ip, err)) {
      std::cerr << "FAIL: SSRF guard unexpectedly allowed: " << u << " (resolved=" << ip << ")\n";
      std::exit(1);
    }
    CHECK(!err.empty());
  }

  // Valid public literal IPv4 and IPv6 addresses MUST pass without needing external DNS
  {
    std::string h, p, ip, err;
    CHECK(validate_public_fetch_url("https://1.1.1.1/test", h, p, ip, err));
    CHECK(h == "1.1.1.1" && p == "443" && ip == "1.1.1.1");
  }
  {
    std::string h, p, ip, err;
    CHECK(validate_public_fetch_url("https://[2606:4700:4700::1111]:8443/test", h, p, ip, err));
    CHECK(h == "2606:4700:4700::1111" && p == "8443");
  }
  std::cout << "[PASS] Content-Type filter & SSRF IPv4/IPv6/empty-port edge cases\n";
}

void test_bpe_non_quadratic_and_tool_reorder_and_stream_utf8() {
  ait::host::Qwen4Tokenizer tok;
  tok.init_minimal_fallback();

  // 1. 200,000-byte unbroken pretoken MUST complete well under 500ms (no O(L^2) DoS!)
  {
    const std::string huge_a(200000, 'a');
    const auto t0 = std::chrono::steady_clock::now();
    const auto ids = tok.tokenize_segment(huge_a, false);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ids.size() == 200000);
    CHECK(ms < 500.0);
    std::cout << "[PASS] BPE 200KB unbroken pretoken tokenized in " << ms << " ms\n";
  }

  // 2. Out-of-order parallel tool results with images reordered BEFORE extract_media_inputs()
  {
    ait::JsonValue msgs;
    std::string err;
    CHECK(ait::parse_json(
        R"([
          {"role":"user","content":"compare both"},
          {"role":"assistant","content":"","tool_calls":[
            {"id":"call_first","type":"function","function":{"name":"read_image","arguments":"{\"path\":\"first.png\"}"}},
            {"id":"call_second","type":"function","function":{"name":"read_image","arguments":"{\"path\":\"second.png\"}"}}
          ]},
          {"role":"tool","tool_call_id":"call_second","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,SECOND_IMG"}}]},
          {"role":"tool","tool_call_id":"call_first","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,FIRST_IMG"}}]}
        ])",
        msgs, err));
    ait::host::reorder_tool_results_messages(msgs);
    const auto& arr = msgs.as_array();
    CHECK(arr.size() == 4);
    CHECK(arr[2].find("tool_call_id")->as_string() == "call_first");
    CHECK(arr[2].find("content")->as_array()[0].find("image_url")->find("url")->as_string().find(
              "FIRST_IMG") != std::string::npos);
    CHECK(arr[3].find("tool_call_id")->as_string() == "call_second");
    CHECK(arr[3].find("content")->as_array()[0].find("image_url")->find("url")->as_string().find(
              "SECOND_IMG") != std::string::npos);
  }

  // 3. Truncated <tool_call> mid-CJK in Qwen4StreamParser::finish() produces valid UTF-8 JSON
  {
    ait::host::Qwen4StreamParser sp(tok, false, nullptr);
    sp.push_token(ait::host::Qwen4Tokenizer::kToolCallOpen);
    const std::string truncated =
        std::string("<function=note>\n<parameter=text>\n你好\xE4\xBD", 41);
    for (unsigned char b : truncated) {
      sp.push_token(static_cast<int32_t>(b));
    }
    const auto fin = sp.finish();
    CHECK(fin.tool_calls.size() == 1);
    CHECK(fin.tool_calls[0].name == "note");
    CHECK(is_valid_utf8(fin.tool_calls[0].arguments_json));
    ait::JsonValue parsed;
    std::string perr;
    CHECK(ait::parse_json(fin.tool_calls[0].arguments_json, parsed, perr));
    CHECK(parsed.find("text")->as_string() == "你好");
  }
  std::cout << "[PASS] reorder_tool_results_messages & truncated <tool_call> UTF-8 sanitization\n";
}

void test_forced_tool_prefill_stream_parser() {
  ait::host::Qwen4Tokenizer tok;
  tok.init_minimal_fallback();

  ait::JsonValue tools_schema;
  std::string err;
  CHECK(ait::parse_json(
      R"([
        {"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}},
        {"type":"function","function":{"name":"add_numbers","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}}}}}
      ])",
      tools_schema, err));

  // Case 1: Mode::Required (>= 2 tools) prefill: <tool_call>\n<function + model "=get_time>\n..."
  {
    ait::host::Qwen4StreamParser sp(tok, /*prefilled_think_open=*/false, &tools_schema);
    std::vector<int32_t> prefill;
    prefill.push_back(ait::host::Qwen4Tokenizer::kToolCallOpen);
    auto pfn = tok.tokenize_segment("\n<function", false);
    prefill.insert(prefill.end(), pfn.begin(), pfn.end());

    int starts = 0;
    int completions = 0;
    std::string start_id;
    ait::host::ParsedToolCall done_tc;

    for (int32_t id : prefill) {
      auto d = sp.push_token(id);
      starts += static_cast<int>(d.tool_call_starts.size());
      completions += static_cast<int>(d.tool_calls.size());
    }
    CHECK(starts == 0);
    CHECK(completions == 0);

    auto gen = tok.tokenize_segment(
        "=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n", false);
    gen.push_back(ait::host::Qwen4Tokenizer::kToolCallClose);
    gen.push_back(ait::host::Qwen4Tokenizer::kImEnd);
    for (int32_t id : gen) {
      auto d = sp.push_token(id);
      for (const auto& st : d.tool_call_starts) {
        ++starts;
        start_id = st.id;
        CHECK(st.name == "get_time");
      }
      for (const auto& tc : d.tool_calls) {
        ++completions;
        done_tc = tc;
      }
    }
    CHECK(starts == 1);
    CHECK(completions == 1);
    CHECK(done_tc.id == start_id);
    CHECK(done_tc.name == "get_time");
    ait::JsonValue parsed;
    CHECK(ait::parse_json(done_tc.arguments_json, parsed, err));
    CHECK(parsed.find("tz")->as_string() == "UTC");
    CHECK(sp.all_tool_calls().size() == 1);
  }

  // Case 2: Mode::Specific (or 1-tool Mode::Required) prefill: <tool_call>\n<function=add_numbers>\n
  // Prefill emits tool_call_starts ONCE; model continuation emits arguments + </tool_call> with
  // matching ID and ZERO duplicate starts!
  {
    ait::host::Qwen4StreamParser sp(tok, /*prefilled_think_open=*/false, &tools_schema);
    std::vector<int32_t> prefill;
    prefill.push_back(ait::host::Qwen4Tokenizer::kToolCallOpen);
    auto pfn = tok.tokenize_segment("\n<function=add_numbers>\n", false);
    prefill.insert(prefill.end(), pfn.begin(), pfn.end());

    int starts = 0;
    int completions = 0;
    std::string start_id;
    ait::host::ParsedToolCall done_tc;

    for (int32_t id : prefill) {
      auto d = sp.push_token(id);
      for (const auto& st : d.tool_call_starts) {
        ++starts;
        start_id = st.id;
        CHECK(st.name == "add_numbers");
      }
      completions += static_cast<int>(d.tool_calls.size());
    }
    CHECK(starts == 1);
    CHECK(completions == 0);

    auto gen = tok.tokenize_segment(
        "<parameter=a>\n12\n</parameter>\n<parameter=b>\n30\n</parameter>\n</function>\n", false);
    gen.push_back(ait::host::Qwen4Tokenizer::kToolCallClose);
    gen.push_back(ait::host::Qwen4Tokenizer::kImEnd);
    for (int32_t id : gen) {
      auto d = sp.push_token(id);
      starts += static_cast<int>(d.tool_call_starts.size());
      for (const auto& tc : d.tool_calls) {
        ++completions;
        done_tc = tc;
      }
    }
    CHECK(starts == 1);
    CHECK(completions == 1);
    CHECK(done_tc.id == start_id);
    CHECK(done_tc.name == "add_numbers");
    ait::JsonValue parsed;
    CHECK(ait::parse_json(done_tc.arguments_json, parsed, err));
    CHECK(parsed.find("a")->as_int() == 12);
    CHECK(parsed.find("b")->as_int() == 30);
    CHECK(sp.all_tool_calls().size() == 1);
  }

  // Case 3: Mode::Specific with zero-arg tool finishing immediately on </function></tool_call>
  {
    ait::host::Qwen4StreamParser sp(tok, /*prefilled_think_open=*/false, &tools_schema);
    std::vector<int32_t> prefill;
    prefill.push_back(ait::host::Qwen4Tokenizer::kToolCallOpen);
    auto pfn = tok.tokenize_segment("\n<function=get_time>\n", false);
    prefill.insert(prefill.end(), pfn.begin(), pfn.end());
    for (int32_t id : prefill) (void)sp.push_token(id);
    auto gen = tok.tokenize_segment("</function>\n", false);
    gen.push_back(ait::host::Qwen4Tokenizer::kToolCallClose);
    for (int32_t id : gen) (void)sp.push_token(id);
    CHECK(sp.all_tool_calls().size() == 1);
    CHECK(sp.all_tool_calls()[0].name == "get_time");
    CHECK(sp.all_tool_calls()[0].arguments_json == "{}");
  }

  std::cout << "[PASS] Forced tool_choice prefill Qwen4StreamParser (required/specific/zero-arg)\n";
}

void test_chat_idle_connections() {
  int a[2], b[2], listener[2];
  CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, a) == 0);
  CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, b) == 0);
  CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, listener) == 0);
  std::vector<int> ready;
  char byte;
  {
    ait::server::IdleConnections idle;
    CHECK(idle.enabled());
    idle.park(a[0]);
    idle.park(b[0]);
    CHECK(!idle.wait(listener[0], ready, 0));
    CHECK(ready.empty());
    CHECK(::send(b[1], "B", 1, 0) == 1);
    CHECK(::send(listener[1], "L", 1, 0) == 1);
    CHECK(idle.wait(listener[0], ready, 1000));
    CHECK(ready.size() == 1 && ready[0] == b[0]);
    CHECK(::recv(b[0], &byte, 1, MSG_DONTWAIT) == 1 && byte == 'B');
    CHECK(::recv(listener[0], &byte, 1, MSG_DONTWAIT) == 1 && byte == 'L');
    idle.park(b[0]);
    ready.clear();
    ::close(a[1]);
    CHECK(::send(b[1], "C", 1, 0) == 1);
    CHECK(!idle.wait(listener[0], ready, 1000));
    CHECK(ready.size() == 1 && ready[0] == b[0]);
    CHECK(::recv(b[0], &byte, 1, MSG_DONTWAIT) == 1 && byte == 'C');
  }
  {
    ait::server::IdleConnections expired(std::chrono::seconds(0));
    expired.park(b[0]);
    ready.clear();
    CHECK(!expired.wait(listener[0], ready, 0));
    CHECK(ready.empty());
    CHECK(::recv(b[1], &byte, 1, MSG_DONTWAIT) == 0);
  }
  ::close(b[1]);
  ::close(listener[0]);
  ::close(listener[1]);
  std::cout << "[PASS] chat socket reuse, listener fairness, disconnect and idle expiry\n";
}

void test_control_kv_modes_and_optimizations_json() {
  ait::KvMode kv = ait::KvMode::Fp4Vram;
  CHECK(ait::parse_kv_mode("fwht4-vram", kv) && kv == ait::KvMode::Fwht4Vram);
  CHECK(std::string(ait::kv_mode_name(kv)) == "fwht4-vram");
  CHECK(ait::parse_kv_mode("fwht-k4v3-vram", kv) && kv == ait::KvMode::FwhtK4V3Vram);
  CHECK(std::string(ait::kv_mode_name(kv)) == "fwht-k4v3-vram");
  CHECK(ait::parse_kv_mode("fp8-tiered", kv) && kv == ait::KvMode::Fp8Tiered);
  CHECK(ait::parse_kv_mode("fp4-vram", kv) && kv == ait::KvMode::Fp4Vram);
  CHECK(!ait::parse_kv_mode("bogus-kv", kv));

  ait::EngineOptimizations opt;
  opt.frspec_available = true;
  opt.frspec_enabled = true;
  opt.draft_vocab_size = 131072;
  opt.suffix_spec = true;
  opt.suffix_burst = false;
  opt.int8_prefill = false;
  opt.deltanet_fast_scan = true;
  const ait::JsonValue j = ait::optimizations_to_json(opt);
  CHECK(j.is_object());
  CHECK(j.find("frspec_available")->as_bool() == true);
  CHECK(j.find("frspec_enabled")->as_bool() == true);
  CHECK(j.find("draft_vocab_size")->as_int() == 131072);
  CHECK(j.find("suffix_spec")->as_bool() == true);
  CHECK(j.find("suffix_burst")->as_bool() == false);
  CHECK(j.find("int8_prefill")->as_bool() == false);
  CHECK(j.find("deltanet_fast_scan")->as_bool() == true);
  std::cout << "[PASS] control KV modes & EngineOptimizations JSON serializer\n";
}

}  // namespace

int main() {
  test_chat_idle_connections();
  test_utf8_truncate_safe();
  test_content_type_and_ssrf_edge_cases();
  test_bpe_non_quadratic_and_tool_reorder_and_stream_utf8();
  test_forced_tool_prefill_stream_parser();
  test_control_kv_modes_and_optimizations_json();
  std::cout << "[PASS] All server/web C++20 unit tests passed!\n";
  return 0;
}
