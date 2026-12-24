#include "web_search.h"

#include "ait/json.h"

#include <arpa/inet.h>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <unordered_set>

namespace ait::server {

namespace {

constexpr const char* kUserAgent = "Mozilla/5.0 (compatible; AnotherInferenceTool/1.0)";
constexpr size_t kMaxSearchRespBytes = 512ULL * 1024ULL;
constexpr size_t kMaxFetchRespBytes = 512ULL * 1024ULL;
constexpr size_t kMaxFetchPlainChars = 6000ULL;

std::string lower_str(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string trim_ws(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string collapse_ws(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  bool prev_space = true;
  for (unsigned char c : s) {
    if (std::isspace(c)) {
      if (!prev_space) {
        out.push_back(' ');
        prev_space = true;
      }
    } else {
      out.push_back(static_cast<char>(c));
      prev_space = false;
    }
  }
  if (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

void append_utf8_cp(std::string& out, uint32_t cp) {
  if (cp == 0 || cp > 0x10FFFFU) return;
  if (cp < 0x80U) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800U) {
    out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp < 0x10000U) {
    out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else {
    out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  }
}

std::string decode_entities(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] != '&') {
      out.push_back(s[i]);
      continue;
    }
    const size_t semi = s.find(';', i + 1);
    if (semi == std::string::npos || semi - i > 12) {
      out.push_back('&');
      continue;
    }
    const std::string ent = s.substr(i + 1, semi - i - 1);
    if (ent == "amp") out.push_back('&');
    else if (ent == "lt") out.push_back('<');
    else if (ent == "gt") out.push_back('>');
    else if (ent == "quot") out.push_back('"');
    else if (ent == "apos" || ent == "#39" || ent == "#x27") out.push_back('\'');
    else if (ent == "nbsp") out.push_back(' ');
    else if (ent.size() >= 2 && ent[0] == '#') {
      uint32_t cp = 0;
      char* endp = nullptr;
      if (ent[1] == 'x' || ent[1] == 'X') {
        cp = static_cast<uint32_t>(std::strtoul(ent.c_str() + 2, &endp, 16));
      } else {
        cp = static_cast<uint32_t>(std::strtoul(ent.c_str() + 1, &endp, 10));
      }
      if (endp && *endp == '\0' && cp > 0 && cp <= 0x10FFFFU) {
        append_utf8_cp(out, cp);
      } else {
        out.append(s, i, semi - i + 1);
      }
    } else {
      out.append(s, i, semi - i + 1);
    }
    i = semi;
  }
  return out;
}

std::string sanitize_utf8_str(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  const size_t n = raw.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char c0 = static_cast<unsigned char>(raw[i]);
    if (c0 < 0x80U) {
      if (c0 >= 0x20U || c0 == '\t' || c0 == '\n' || c0 == '\r') {
        out.push_back(static_cast<char>(c0));
      } else {
        out.push_back(' ');
      }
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

bool looks_like_binary_payload(const std::string& body) {
  const size_t check_n = std::min<size_t>(body.size(), 512);
  if (check_n == 0) return false;
  if (check_n >= 4) {
    const unsigned char b0 = static_cast<unsigned char>(body[0]);
    const unsigned char b1 = static_cast<unsigned char>(body[1]);
    const unsigned char b2 = static_cast<unsigned char>(body[2]);
    const unsigned char b3 = static_cast<unsigned char>(body[3]);
    if (b0 == 0x89U && b1 == 'P' && b2 == 'N' && b3 == 'G') return true;          // PNG
    if (b0 == 0xFFU && b1 == 0xD8U && b2 == 0xFFU) return true;                   // JPEG
    if (b0 == 'G' && b1 == 'I' && b2 == 'F' && b3 == '8') return true;            // GIF
    if (b0 == '%' && b1 == 'P' && b2 == 'D' && b3 == 'F') return true;            // PDF
    if (b0 == 'P' && b1 == 'K' && b2 == 0x03U && b3 == 0x04U) return true;        // ZIP/Office
    if (b0 == 0x7FU && b1 == 'E' && b2 == 'L' && b3 == 'F') return true;          // ELF
    if (b0 == 0x1FU && b1 == 0x8BU) return true;                                  // GZIP
    if (b0 == 'R' && b1 == 'I' && b2 == 'F' && b3 == 'F') return true;            // WebP/WAV/AVI
  }
  size_t bad_ctrl = 0;
  for (size_t i = 0; i < check_n; ++i) {
    const unsigned char c = static_cast<unsigned char>(body[i]);
    if (c == 0x00U) return true;
    if (c < 0x09U || (c >= 0x0EU && c < 0x20U)) ++bad_ctrl;
  }
  return bad_ctrl * 10 > check_n;
}

bool has_cjk_chars(const std::string& s) {
  for (size_t i = 0; i + 2 < s.size(); ++i) {
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 >= 0xE4U && c0 <= 0xE9U) return true;
  }
  return false;
}

// Detect anti-bot / CAPTCHA gates so we NEVER attempt to solve or bypass them and cleanly
// fall through to the next open provider.
bool looks_like_antibot_or_captcha(const std::string& body) {
  const std::string low = lower_str(body.substr(0, std::min<size_t>(body.size(), 16384)));
  static const char* kMarkers[] = {
      "cf-turnstile",
      "challenge-platform",
      "verify you are human",
      "g-recaptcha",
      "hcaptcha",
      "anomaly.js",
      "bots use duckduckgo too",
      "unusual traffic from your computer",
      "please complete the captcha",
  };
  for (const char* m : kMarkers) {
    if (low.find(m) != std::string::npos) return true;
  }
  return false;
}

bool is_private_or_reserved_ipv4(uint32_t ip_host_order) {
  const uint8_t a = static_cast<uint8_t>((ip_host_order >> 24) & 0xFFU);
  const uint8_t b = static_cast<uint8_t>((ip_host_order >> 16) & 0xFFU);
  const uint8_t c = static_cast<uint8_t>((ip_host_order >> 8) & 0xFFU);
  if (a == 0) return true;                                        // 0.0.0.0/8
  if (a == 10) return true;                                       // 10.0.0.0/8 RFC1918
  if (a == 100 && b >= 64 && b <= 127) return true;               // 100.64.0.0/10 CGNAT
  if (a == 127) return true;                                      // 127.0.0.0/8 loopback
  if (a == 169 && b == 254) return true;                          // 169.254.0.0/16 link-local
  if (a == 172 && b >= 16 && b <= 31) return true;                // 172.16.0.0/12 RFC1918
  if (a == 192 && b == 0 && c == 0) return true;                  // 192.0.0.0/24 IETF protocol
  if (a == 192 && b == 0 && c == 2) return true;                  // 192.0.2.0/24 TEST-NET-1
  if (a == 192 && b == 88 && c == 99) return true;                // 192.88.99.0/24 6to4 relay
  if (a == 192 && b == 168) return true;                          // 192.168.0.0/16 RFC1918
  if (a == 198 && (b == 18 || b == 19)) return true;              // 198.18.0.0/15 benchmark
  if (a == 198 && b == 51 && c == 100) return true;               // 198.51.100.0/24 TEST-NET-2
  if (a == 203 && b == 0 && c == 113) return true;                // 203.0.113.0/24 TEST-NET-3
  if (a >= 224) return true;                                      // multicast & reserved (224+/4, 240+/4)
  return false;
}

bool is_private_or_reserved_ipv6(const in6_addr& addr) {
  const uint8_t* b = addr.s6_addr;
  auto zeros = [&](int from, int to) -> bool {
    for (int i = from; i < to; ++i) {
      if (b[i] != 0) return false;
    }
    return true;
  };

  // :: (unspecified), ::1 (loopback), AND deprecated IPv4-compatible ::a.b.c.d (::/96)
  if (zeros(0, 12)) return true;

  // IPv4-mapped ::ffff:a.b.c.d (::ffff:0:0/96)
  if (zeros(0, 10) && b[10] == 0xFFU && b[11] == 0xFFU) {
    uint32_t v4 = (static_cast<uint32_t>(b[12]) << 24) | (static_cast<uint32_t>(b[13]) << 16) |
                  (static_cast<uint32_t>(b[14]) << 8) | static_cast<uint32_t>(b[15]);
    return is_private_or_reserved_ipv4(v4);
  }
  // IPv4-translated ::ffff:0:0:0/96
  if (zeros(0, 8) && b[8] == 0xFFU && b[9] == 0xFFU && b[10] == 0x00U && b[11] == 0x00U) {
    return true;
  }

  // NAT64 Well-Known Prefix 64:ff9b::/96 (RFC 6052) & Local-Use Prefix 64:ff9b:1::/48 (RFC 8215)
  if (b[0] == 0x00U && b[1] == 0x64U && b[2] == 0xFFU && b[3] == 0x9BU) {
    if (zeros(4, 12)) return true;                          // 64:ff9b::/96
    if (b[4] == 0x00U && b[5] == 0x01U) return true;        // 64:ff9b:1::/48
  }

  // Discard-Only 100::/64 (RFC 6666)
  if (b[0] == 0x01U && b[1] == 0x00U && zeros(2, 8)) return true;

  // Teredo 2001:0000::/32, Benchmarking 2001:2::/48, Documentation 2001:db8::/32
  if (b[0] == 0x20U && b[1] == 0x01U) {
    if (b[2] == 0x00U && b[3] == 0x00U) return true;        // 2001::/32 Teredo
    if (b[2] == 0x00U && b[3] == 0x02U && b[4] == 0x00U && b[5] == 0x00U) return true;
    if (b[2] == 0x0DU && b[3] == 0xB8U) return true;        // 2001:db8::/32 doc
  }

  // 6to4 2002::/16 (embeds arbitrary IPv4 address in b[2..5])
  if (b[0] == 0x20U && b[1] == 0x02U) return true;

  if ((b[0] & 0xFEU) == 0xFCU) return true;                      // fc00::/7 ULA
  if (b[0] == 0xFEU && (b[1] & 0xC0U) == 0x80U) return true;     // fe80::/10 link-local
  if (b[0] == 0xFEU && (b[1] & 0xC0U) == 0xC0U) return true;     // fec0::/10 site-local
  if (b[0] == 0xFFU) return true;                                // ff00::/8 multicast
  return false;
}

// Parse one or more leading HTTP response header blocks produced by `curl --include`.
// Populates final HTTP status code, Content-Type, Location, and strips headers from `raw`.
bool split_curl_http_headers(std::string& raw,
                             bool expect_redirects_followed,
                             int& out_http_code,
                             std::string& out_content_type,
                             std::string& out_location) {
  out_http_code = 0;
  out_content_type.clear();
  out_location.clear();

  size_t cursor = 0;
  bool parsed_any = false;
  while (cursor < raw.size() && raw.compare(cursor, 5, "HTTP/") == 0) {
    size_t hdr_end = raw.find("\r\n\r\n", cursor);
    size_t sep_len = 4;
    const size_t lf_end = raw.find("\n\n", cursor);
    if (lf_end != std::string::npos && (hdr_end == std::string::npos || lf_end < hdr_end)) {
      hdr_end = lf_end;
      sep_len = 2;
    }
    if (hdr_end == std::string::npos) break;

    const std::string block = raw.substr(cursor, hdr_end - cursor);
    cursor = hdr_end + sep_len;
    parsed_any = true;

    int block_code = 0;
    std::string block_ct;
    std::string block_loc;
    bool is_proxy_established = false;

    size_t line_start = 0;
    bool first_line = true;
    while (line_start <= block.size()) {
      size_t nl = block.find('\n', line_start);
      if (nl == std::string::npos) nl = block.size();
      std::string line = block.substr(line_start, nl - line_start);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      line_start = nl + 1;

      if (first_line) {
        first_line = false;
        const size_t sp = line.find(' ');
        if (sp != std::string::npos) {
          block_code = std::atoi(line.c_str() + sp + 1);
          const std::string low_line = lower_str(line);
          if (block_code == 200 && low_line.find("connection established") != std::string::npos) {
            is_proxy_established = true;
          }
        }
        continue;
      }
      const size_t colon = line.find(':');
      if (colon == std::string::npos) continue;
      const std::string k = lower_str(trim_ws(line.substr(0, colon)));
      const std::string v = trim_ws(line.substr(colon + 1));
      if (k == "content-type") block_ct = v;
      else if (k == "location") block_loc = v;
    }

    out_http_code = block_code;
    out_content_type = block_ct;
    out_location = block_loc;

    const bool is_1xx = (block_code >= 100 && block_code < 200);
    const bool is_followed_3xx =
        expect_redirects_followed &&
        (block_code == 301 || block_code == 302 || block_code == 303 || block_code == 307 ||
         block_code == 308);
    if (is_1xx || is_proxy_established || is_followed_3xx) {
      continue;
    }
    break;
  }

  if (parsed_any) {
    raw.erase(0, cursor);
  }
  return parsed_any;
}

// Safe argv-only curl execution (fork + execvp, ZERO shell invocation, cancel-safe, bounded bytes).
// Uses `--include` so HTTP status code and Content-Type are captured BEFORE the body cap triggers!
bool run_curl_argv(const std::vector<std::string>& extra_args,
                   size_t max_bytes,
                   int timeout_sec,
                   std::string& out_body,
                   int& out_http_code,
                   std::string& out_content_type,
                   std::string& out_location,
                   std::string& out_err,
                   const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
  out_body.clear();
  out_http_code = 0;
  out_content_type.clear();
  out_location.clear();
  out_err.clear();
  if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
    out_err = "cancelled";
    return false;
  }

  bool expect_redirects = false;
  for (const auto& a : extra_args) {
    if (a == "--location" || a == "-L") {
      expect_redirects = true;
      break;
    }
  }

  int pipefd[2] = {-1, -1};
  if (::pipe(pipefd) != 0) {
    out_err = "pipe() failed";
    return false;
  }

  std::vector<std::string> args;
  args.reserve(extra_args.size() + 16);
  args.push_back("curl");
  args.push_back("--silent");
  args.push_back("--show-error");
  args.push_back("--include");
  args.push_back("--compressed");
  args.push_back("--connect-timeout");
  args.push_back(std::to_string(std::max(1, std::min(timeout_sec, 4))));
  args.push_back("--max-time");
  args.push_back(std::to_string(std::max(1, timeout_sec)));
  args.push_back("-A");
  args.push_back(kUserAgent);
  for (const auto& a : extra_args) args.push_back(a);

  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (auto& a : args) argv.push_back(a.data());
  argv.push_back(nullptr);

  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    out_err = "fork() failed";
    return false;
  }
  if (pid == 0) {
    ::close(pipefd[0]);
    ::dup2(pipefd[1], STDOUT_FILENO);
    int devnull = ::open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      ::dup2(devnull, STDERR_FILENO);
      ::close(devnull);
    }
    ::close(pipefd[1]);
    ::execvp("curl", argv.data());
    _exit(127);
  }

  ::close(pipefd[1]);
  int flags = ::fcntl(pipefd[0], F_GETFL, 0);
  if (flags >= 0) ::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec + 2);
  bool killed = false;
  char buf[8192];
  constexpr size_t kHeaderReserveBytes = 65536ULL;
  const size_t read_cap = max_bytes + kHeaderReserveBytes;

  while (true) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      ::kill(pid, SIGKILL);
      killed = true;
      out_err = "cancelled";
      break;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      ::kill(pid, SIGKILL);
      killed = true;
      out_err = "timeout";
      break;
    }
    pollfd pfd{};
    pfd.fd = pipefd[0];
    pfd.events = POLLIN;
    int pr = ::poll(&pfd, 1, 50);
    if (pr < 0) {
      if (errno == EINTR) continue;
      ::kill(pid, SIGKILL);
      killed = true;
      out_err = "poll() failed";
      break;
    }
    if (pr == 0) continue;

    ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
    if (n > 0) {
      const size_t take = std::min<size_t>(static_cast<size_t>(n), read_cap - out_body.size());
      if (take > 0) out_body.append(buf, take);
      if (out_body.size() >= read_cap) {
        ::kill(pid, SIGKILL);
        killed = true;
        break;
      }
    } else if (n == 0) {
      break;
    } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
      ::kill(pid, SIGKILL);
      killed = true;
      out_err = "read() failed";
      break;
    }
  }

  ::close(pipefd[0]);
  int wstatus = 0;
  ::waitpid(pid, &wstatus, 0);

  if (!out_err.empty()) return false;

  const bool got_headers =
      split_curl_http_headers(out_body, expect_redirects, out_http_code, out_content_type,
                              out_location);
  if (out_body.size() > max_bytes) out_body.resize(max_bytes);

  if (killed && !got_headers) {
    out_err = "curl terminated before HTTP headers completed";
    return false;
  }
  if (!killed && (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0)) {
    out_err = "curl exit " + std::to_string(WIFEXITED(wstatus) ? WEXITSTATUS(wstatus) : -1);
    return false;
  }
  if (out_http_code >= 400) {
    out_err = "HTTP " + std::to_string(out_http_code);
    return false;
  }
  return true;
}

bool run_curl_argv(const std::vector<std::string>& extra_args,
                   size_t max_bytes,
                   int timeout_sec,
                   std::string& out_body,
                   int& out_http_code,
                   std::string& out_err,
                   const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
  std::string ct, loc;
  return run_curl_argv(extra_args, max_bytes, timeout_sec, out_body, out_http_code, ct, loc,
                       out_err, cancel_flag);
}

std::string resolve_redirect_url(const std::string& base_url, const std::string& location_raw) {
  const std::string loc = trim_ws(location_raw);
  if (loc.empty()) return "";
  if (loc.rfind("http://", 0) == 0 || loc.rfind("https://", 0) == 0) return loc;
  const size_t scheme_end = base_url.find("://");
  if (scheme_end == std::string::npos) return loc;
  const std::string scheme = base_url.substr(0, scheme_end);
  if (loc.rfind("//", 0) == 0) {
    return scheme + ":" + loc;
  }
  const size_t auth_start = scheme_end + 3;
  const size_t path_start = base_url.find_first_of("/?#", auth_start);
  const std::string origin =
      (path_start == std::string::npos) ? base_url : base_url.substr(0, path_start);
  if (loc.front() == '/') {
    return origin + loc;
  }
  if (path_start == std::string::npos || base_url[path_start] != '/') {
    return origin + "/" + loc;
  }
  const size_t q_or_f = base_url.find_first_of("?#", path_start);
  const std::string cur_path = (q_or_f == std::string::npos)
                                   ? base_url.substr(path_start)
                                   : base_url.substr(path_start, q_or_f - path_start);
  const size_t last_slash = cur_path.rfind('/');
  const std::string dir =
      (last_slash == std::string::npos) ? "/" : cur_path.substr(0, last_slash + 1);
  return origin + dir + loc;
}

std::string extract_xml_tag(const std::string& block, const std::string& tag) {
  const std::string open = "<" + tag + ">";
  const std::string close = "</" + tag + ">";
  size_t b = block.find(open);
  if (b == std::string::npos) return "";
  b += open.size();
  const size_t e = block.find(close, b);
  if (e == std::string::npos) return "";
  std::string val = block.substr(b, e - b);
  const std::string cdata_o = "<![CDATA[";
  const std::string cdata_c = "]]>";
  if (val.rfind(cdata_o, 0) == 0) {
    const size_t ce = val.rfind(cdata_c);
    if (ce != std::string::npos && ce >= cdata_o.size()) {
      val = val.substr(cdata_o.size(), ce - cdata_o.size());
    }
  }
  return collapse_ws(decode_entities(strip_html_to_text(val, 1024)));
}

std::string clean_ddg_href(const std::string& raw_href) {
  std::string href = decode_entities(trim_ws(raw_href));
  if (href.rfind("//", 0) == 0) href = "https:" + href;
  const size_t uddg = href.find("uddg=");
  if (uddg != std::string::npos) {
    size_t end = href.find('&', uddg + 5);
    const std::string enc =
        (end == std::string::npos) ? href.substr(uddg + 5) : href.substr(uddg + 5, end - uddg - 5);
    const std::string dec = url_decode(enc);
    if (dec.rfind("http://", 0) == 0 || dec.rfind("https://", 0) == 0) return dec;
  }
  return href;
}

void dedup_results(std::vector<WebSearchResult>& results, int max_results) {
  std::unordered_set<std::string> seen;
  std::vector<WebSearchResult> out;
  out.reserve(results.size());
  for (auto& r : results) {
    r.title = collapse_ws(r.title);
    r.url = trim_ws(r.url);
    r.snippet = collapse_ws(r.snippet);
    if (r.url.empty() || r.title.empty()) continue;
    if (r.url.rfind("http://", 0) != 0 && r.url.rfind("https://", 0) != 0) continue;
    if (!seen.insert(r.url).second) continue;
    out.push_back(std::move(r));
    if (static_cast<int>(out.size()) >= max_results) break;
  }
  results = std::move(out);
}

bool try_searxng(const std::string& base_url,
                 const std::string& query,
                 int max_results,
                 std::vector<WebSearchResult>& out,
                 const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
  std::string u = trim_ws(base_url);
  while (!u.empty() && u.back() == '/') u.pop_back();
  if (u.empty()) return false;
  const std::string full = u + "/search?q=" + url_encode(query) + "&format=json";
  std::string body, err;
  int code = 0;
  if (!run_curl_argv({"--location", "--max-redirs", "3", full}, kMaxSearchRespBytes, 5, body, code,
                     err, cancel_flag)) {
    return false;
  }
  JsonValue j;
  std::string perr;
  if (!parse_json(body, j, perr) || !j.is_object()) return false;
  const auto* arr = j.find("results");
  if (!arr || !arr->is_array()) return false;
  for (const auto& item : arr->as_array()) {
    if (!item.is_object()) continue;
    WebSearchResult r;
    r.title = item.find("title") ? item.find("title")->as_string_or("") : "";
    r.url = item.find("url") ? item.find("url")->as_string_or("") : "";
    r.snippet = item.find("content") ? item.find("content")->as_string_or("") : "";
    r.source = "searxng";
    out.push_back(std::move(r));
  }
  dedup_results(out, max_results);
  return !out.empty();
}

bool try_tavily(const std::string& api_key,
                const std::string& query,
                int max_results,
                std::vector<WebSearchResult>& out,
                const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
  JsonValue req = JsonValue::object();
  req["api_key"] = api_key;
  req["query"] = query;
  req["max_results"] = max_results;
  req["search_depth"] = "basic";
  std::string body, err;
  int code = 0;
  if (!run_curl_argv({"-X", "POST", "-H", "Content-Type: application/json", "-d", req.dump(),
                      "https://api.tavily.com/search"},
                     kMaxSearchRespBytes, 5, body, code, err, cancel_flag)) {
    return false;
  }
  JsonValue j;
  std::string perr;
  if (!parse_json(body, j, perr) || !j.is_object()) return false;
  const auto* arr = j.find("results");
  if (!arr || !arr->is_array()) return false;
  for (const auto& item : arr->as_array()) {
    if (!item.is_object()) continue;
    WebSearchResult r;
    r.title = item.find("title") ? item.find("title")->as_string_or("") : "";
    r.url = item.find("url") ? item.find("url")->as_string_or("") : "";
    r.snippet = item.find("content") ? item.find("content")->as_string_or("") : "";
    r.source = "tavily";
    out.push_back(std::move(r));
  }
  dedup_results(out, max_results);
  return !out.empty();
}

bool try_brave(const std::string& api_key,
               const std::string& query,
               int max_results,
               std::vector<WebSearchResult>& out,
               const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
  const std::string full = "https://api.search.brave.com/res/v1/web/search?q=" + url_encode(query) +
                           "&count=" + std::to_string(max_results);
  std::string body, err;
  int code = 0;
  if (!run_curl_argv({"-H", "Accept: application/json", "-H", "X-Subscription-Token: " + api_key,
                      full},
                     kMaxSearchRespBytes, 5, body, code, err, cancel_flag)) {
    return false;
  }
  JsonValue j;
  std::string perr;
  if (!parse_json(body, j, perr) || !j.is_object()) return false;
  const auto* web = j.find("web");
  const auto* arr = (web && web->is_object()) ? web->find("results") : nullptr;
  if (!arr || !arr->is_array()) return false;
  for (const auto& item : arr->as_array()) {
    if (!item.is_object()) continue;
    WebSearchResult r;
    r.title = item.find("title") ? item.find("title")->as_string_or("") : "";
    r.url = item.find("url") ? item.find("url")->as_string_or("") : "";
    r.snippet = item.find("description") ? item.find("description")->as_string_or("") : "";
    r.source = "brave";
    out.push_back(std::move(r));
  }
  dedup_results(out, max_results);
  return !out.empty();
}

bool try_serper(const std::string& api_key,
                const std::string& query,
                int max_results,
                std::vector<WebSearchResult>& out,
                const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
  JsonValue req = JsonValue::object();
  req["q"] = query;
  req["num"] = max_results;
  std::string body, err;
  int code = 0;
  if (!run_curl_argv({"-X", "POST", "-H", "Content-Type: application/json", "-H",
                      "X-API-KEY: " + api_key, "-d", req.dump(),
                      "https://google.serper.dev/search"},
                     kMaxSearchRespBytes, 5, body, code, err, cancel_flag)) {
    return false;
  }
  JsonValue j;
  std::string perr;
  if (!parse_json(body, j, perr) || !j.is_object()) return false;
  const auto* arr = j.find("organic");
  if (!arr || !arr->is_array()) return false;
  for (const auto& item : arr->as_array()) {
    if (!item.is_object()) continue;
    WebSearchResult r;
    r.title = item.find("title") ? item.find("title")->as_string_or("") : "";
    r.url = item.find("link") ? item.find("link")->as_string_or("") : "";
    r.snippet = item.find("snippet") ? item.find("snippet")->as_string_or("") : "";
    r.source = "serper";
    out.push_back(std::move(r));
  }
  dedup_results(out, max_results);
  return !out.empty();
}

bool try_bing_rss(const std::string& query,
                  int max_results,
                  std::vector<WebSearchResult>& out,
                  const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
  const std::string url = "https://cn.bing.com/search?format=rss&q=" + url_encode(query);
  std::string body, err;
  int code = 0;
  if (!run_curl_argv({"--location", "--max-redirs", "3", url}, kMaxSearchRespBytes, 5, body, code,
                     err, cancel_flag)) {
    return false;
  }
  if (looks_like_antibot_or_captcha(body)) return false;
  out = parse_bing_rss_xml(body, max_results);
  return !out.empty();
}

bool try_ddg_html(const std::string& query,
                  int max_results,
                  std::vector<WebSearchResult>& out,
                  const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
  const std::string url = "https://html.duckduckgo.com/html/?q=" + url_encode(query);
  std::string body, err;
  int code = 0;
  if (!run_curl_argv({"--location", "--max-redirs", "3", url}, kMaxSearchRespBytes, 5, body, code,
                     err, cancel_flag)) {
    return false;
  }
  if (looks_like_antibot_or_captcha(body)) return false;
  out = parse_ddg_html(body, max_results);
  return !out.empty();
}

bool try_wikipedia(const std::string& query,
                   int max_results,
                   std::vector<WebSearchResult>& out,
                   const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
  const bool prefer_zh = has_cjk_chars(query);
  const char* langs[2] = {prefer_zh ? "zh" : "en", prefer_zh ? "en" : "zh"};
  for (const char* lang : langs) {
    const std::string url = std::string("https://") + lang +
                            ".wikipedia.org/w/api.php?action=opensearch&format=json&limit=" +
                            std::to_string(max_results) + "&search=" + url_encode(query);
    std::string body, err;
    int code = 0;
    if (!run_curl_argv({"--location", "--max-redirs", "2", url}, kMaxSearchRespBytes, 5, body, code,
                       err, cancel_flag)) {
      continue;
    }
    if (looks_like_antibot_or_captcha(body)) continue;
    out = parse_wikipedia_opensearch_json(body, max_results);
    if (!out.empty()) return true;
  }
  return false;
}

}  // namespace

std::string url_encode(const std::string& s) {
  static const char kHex[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(s.size() * 3);
  for (unsigned char c : s) {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' ||
        c == '_' || c == '.' || c == '~') {
      out.push_back(static_cast<char>(c));
    } else if (c == ' ') {
      out.push_back('+');
    } else {
      out.push_back('%');
      out.push_back(kHex[(c >> 4) & 0xFU]);
      out.push_back(kHex[c & 0xFU]);
    }
  }
  return out;
}

std::string url_decode(const std::string& s) {
  auto hex_val = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '+') {
      out.push_back(' ');
    } else if (s[i] == '%' && i + 2 < s.size()) {
      int hi = hex_val(s[i + 1]);
      int lo = hex_val(s[i + 2]);
      if (hi >= 0 && lo >= 0) {
        out.push_back(static_cast<char>((hi << 4) | lo));
        i += 2;
      } else {
        out.push_back('%');
      }
    } else {
      out.push_back(s[i]);
    }
  }
  return out;
}

std::string current_server_date_iso() {
  const std::time_t now = std::time(nullptr);
  std::tm tm_buf{};
  localtime_r(&now, &tm_buf);
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", tm_buf.tm_year + 1900, tm_buf.tm_mon + 1,
                tm_buf.tm_mday);
  return std::string(buf);
}

std::string utf8_truncate_safe(const std::string& s, size_t max_bytes) {
  size_t cut = std::min(s.size(), max_bytes);
  if (cut == 0) return "";
  // If slicing inside a multi-byte sequence, back off past continuation bytes (0x80..0xBF).
  if (cut < s.size()) {
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0U) == 0x80U) {
      --cut;
    }
  }
  // Also trim any trailing incomplete multi-byte leader or stray continuation bytes within s[0..cut).
  size_t back = 0;
  while (back < 3 && back < cut &&
         (static_cast<unsigned char>(s[cut - 1 - back]) & 0xC0U) == 0x80U) {
    ++back;
  }
  if (back < cut) {
    const unsigned char lead = static_cast<unsigned char>(s[cut - 1 - back]);
    size_t expected = 1;
    if (lead >= 0xC2U && lead <= 0xDFU) expected = 2;
    else if (lead >= 0xE0U && lead <= 0xEFU) expected = 3;
    else if (lead >= 0xF0U && lead <= 0xF4U) expected = 4;
    else if (lead >= 0x80U) expected = 0;
    const size_t have = back + 1;
    if (expected == 0 || (expected > 1 && have < expected)) {
      cut -= have;
    }
  } else if (back > 0) {
    cut -= back;
  }
  return s.substr(0, cut);
}

bool is_text_content_type(const std::string& content_type) {
  std::string ct = content_type;
  const size_t semi = ct.find(';');
  if (semi != std::string::npos) ct = ct.substr(0, semi);
  ct = lower_str(trim_ws(ct));
  if (ct.empty()) return true;  // Unknown header falls back to binary magic/NUL sniff
  if (ct.rfind("text/", 0) == 0) return true;
  if (ct == "application/xhtml+xml" || ct == "application/xml" || ct == "application/json" ||
      ct == "application/ld+json" || ct == "application/rss+xml" || ct == "application/atom+xml" ||
      ct == "application/javascript" || ct == "application/x-javascript" ||
      ct == "application/ecmascript") {
    return true;
  }
  if (ct.size() > 4 && ct.compare(ct.size() - 4, 4, "+xml") == 0) return true;
  if (ct.size() > 5 && ct.compare(ct.size() - 5, 5, "+json") == 0) return true;
  return false;
}

bool validate_public_fetch_url(const std::string& url,
                               std::string& out_host,
                               std::string& out_port,
                               std::string& out_resolved_ip,
                               std::string& out_error) {
  out_host.clear();
  out_port.clear();
  out_resolved_ip.clear();
  out_error.clear();

  const std::string u = trim_ws(url);
  for (unsigned char c : u) {
    if (c < 0x20U || c == 0x7FU || std::isspace(c)) {
      out_error = "URL contains invalid whitespace or control characters";
      return false;
    }
  }

  size_t pos = 0;
  bool is_https = false;
  if (u.rfind("https://", 0) == 0) {
    is_https = true;
    pos = 8;
  } else if (u.rfind("http://", 0) == 0) {
    is_https = false;
    pos = 7;
  } else {
    out_error = "Only http:// and https:// URLs are permitted";
    return false;
  }

  size_t auth_end = u.find_first_of("/?#", pos);
  std::string authority =
      (auth_end == std::string::npos) ? u.substr(pos) : u.substr(pos, auth_end - pos);
  if (authority.empty()) {
    out_error = "URL missing host";
    return false;
  }
  if (authority.find('@') != std::string::npos || authority.find('\\') != std::string::npos) {
    out_error = "URL userinfo or backslash is not permitted";
    return false;
  }

  std::string host;
  std::string port = is_https ? "443" : "80";
  if (authority.front() == '[') {
    const size_t rb = authority.find(']');
    if (rb == std::string::npos) {
      out_error = "Malformed IPv6 host";
      return false;
    }
    host = authority.substr(1, rb - 1);
    if (rb + 1 < authority.size()) {
      if (authority[rb + 1] != ':') {
        out_error = "Malformed IPv6 authority";
        return false;
      }
      port = authority.substr(rb + 2);
      if (port.empty()) {
        out_error = "Empty URL port";
        return false;
      }
    }
  } else {
    const size_t colon = authority.rfind(':');
    if (colon != std::string::npos) {
      host = authority.substr(0, colon);
      port = authority.substr(colon + 1);
      if (port.empty()) {
        out_error = "Empty URL port";
        return false;
      }
    } else {
      host = authority;
    }
  }

  if (host.find('%') != std::string::npos) {
    out_error = "IPv6 zone identifier is not permitted";
    return false;
  }

  std::string low_host = lower_str(host);
  while (!low_host.empty() && low_host.back() == '.') low_host.pop_back();
  if (low_host.empty() || low_host == "localhost" ||
      (low_host.size() >= 10 && low_host.compare(low_host.size() - 10, 10, ".localhost") == 0) ||
      (low_host.size() >= 6 && low_host.compare(low_host.size() - 6, 6, ".local") == 0) ||
      (low_host.size() >= 9 && low_host.compare(low_host.size() - 9, 9, ".internal") == 0)) {
    out_error = "Blocked private/local hostname";
    return false;
  }
  if (port.empty() || port.size() > 5) {
    out_error = "Invalid URL port";
    return false;
  }
  for (char c : port) {
    if (!std::isdigit(static_cast<unsigned char>(c))) {
      out_error = "Invalid URL port";
      return false;
    }
  }
  const int port_num = std::atoi(port.c_str());
  if (port_num < 1 || port_num > 65535) {
    out_error = "URL port out of range (1..65535)";
    return false;
  }

  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const int gai = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
  if (gai != 0 || !res) {
    out_error = std::string("DNS resolution failed: ") + ::gai_strerror(gai);
    return false;
  }

  bool found_public = false;
  for (addrinfo* cur = res; cur != nullptr; cur = cur->ai_next) {
    if (cur->ai_family == AF_INET) {
      const auto* sin = reinterpret_cast<const sockaddr_in*>(cur->ai_addr);
      const uint32_t ip_h = ntohl(sin->sin_addr.s_addr);
      if (is_private_or_reserved_ipv4(ip_h)) {
        ::freeaddrinfo(res);
        out_error = "Blocked private/loopback/reserved IPv4 address";
        return false;
      }
      if (!found_public) {
        char ipbuf[INET_ADDRSTRLEN]{};
        if (::inet_ntop(AF_INET, &sin->sin_addr, ipbuf, sizeof(ipbuf))) {
          out_resolved_ip = ipbuf;
          found_public = true;
        }
      }
    } else if (cur->ai_family == AF_INET6) {
      const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(cur->ai_addr);
      if (is_private_or_reserved_ipv6(sin6->sin6_addr)) {
        ::freeaddrinfo(res);
        out_error = "Blocked private/loopback/reserved IPv6 address";
        return false;
      }
      if (!found_public) {
        char ipbuf[INET6_ADDRSTRLEN]{};
        if (::inet_ntop(AF_INET6, &sin6->sin6_addr, ipbuf, sizeof(ipbuf))) {
          out_resolved_ip = ipbuf;
          found_public = true;
        }
      }
    }
  }
  ::freeaddrinfo(res);

  if (!found_public) {
    out_error = "No valid public IP resolved";
    return false;
  }
  out_host = host;
  out_port = port;
  return true;
}

std::string strip_html_to_text(const std::string& html, size_t max_chars) {
  std::string out;
  out.reserve(std::min<size_t>(html.size(), max_chars + 256));
  const size_t n = html.size();
  size_t i = 0;
  bool in_tag = false;

  auto skip_tag_block = [&](const char* close_tag) -> bool {
    const std::string low_rem = lower_str(html.substr(i, std::min<size_t>(n - i, 65536)));
    const size_t end = low_rem.find(close_tag);
    if (end == std::string::npos) {
      i = n;
    } else {
      i += end + std::strlen(close_tag);
    }
    return true;
  };

  while (i < n && out.size() < max_chars + 512) {
    if (html[i] == '<') {
      const std::string head = lower_str(html.substr(i, std::min<size_t>(16, n - i)));
      if (head.rfind("<script", 0) == 0) {
        skip_tag_block("</script>");
        out.push_back(' ');
        continue;
      }
      if (head.rfind("<style", 0) == 0) {
        skip_tag_block("</style>");
        out.push_back(' ');
        continue;
      }
      if (head.rfind("<noscript", 0) == 0) {
        skip_tag_block("</noscript>");
        out.push_back(' ');
        continue;
      }
      in_tag = true;
      out.push_back(' ');
      ++i;
      continue;
    }
    if (in_tag) {
      if (html[i] == '>') in_tag = false;
      ++i;
      continue;
    }
    out.push_back(html[i]);
    ++i;
  }
  return utf8_truncate_safe(collapse_ws(decode_entities(sanitize_utf8_str(out))), max_chars);
}

std::vector<WebSearchResult> parse_bing_rss_xml(const std::string& xml, int max_results) {
  std::vector<WebSearchResult> out;
  size_t pos = 0;
  while (pos < xml.size() && static_cast<int>(out.size()) < max_results * 2) {
    const size_t ib = xml.find("<item>", pos);
    if (ib == std::string::npos) break;
    const size_t ie = xml.find("</item>", ib + 6);
    if (ie == std::string::npos) break;
    const std::string block = xml.substr(ib + 6, ie - ib - 6);
    WebSearchResult r;
    r.title = extract_xml_tag(block, "title");
    r.url = extract_xml_tag(block, "link");
    r.snippet = extract_xml_tag(block, "description");
    r.source = "bing_rss";
    if (!r.title.empty() && !r.url.empty()) {
      out.push_back(std::move(r));
    }
    pos = ie + 7;
  }
  dedup_results(out, max_results);
  return out;
}

std::vector<WebSearchResult> parse_ddg_html(const std::string& html, int max_results) {
  std::vector<WebSearchResult> out;
  size_t pos = 0;
  while (pos < html.size() && static_cast<int>(out.size()) < max_results * 2) {
    size_t a_pos = html.find("result__a", pos);
    if (a_pos == std::string::npos) break;
    size_t tag_start = html.rfind("<a", a_pos);
    if (tag_start == std::string::npos || tag_start < pos) {
      pos = a_pos + 9;
      continue;
    }
    size_t tag_end = html.find('>', a_pos);
    if (tag_end == std::string::npos) break;
    size_t close_a = html.find("</a>", tag_end + 1);
    if (close_a == std::string::npos) break;

    const std::string open_tag = html.substr(tag_start, tag_end - tag_start);
    std::string href;
    const size_t hp = open_tag.find("href=");
    if (hp != std::string::npos && hp + 6 < open_tag.size()) {
      const char q = open_tag[hp + 5];
      if (q == '"' || q == '\'') {
        const size_t he = open_tag.find(q, hp + 6);
        if (he != std::string::npos) href = open_tag.substr(hp + 6, he - hp - 6);
      }
    }

    WebSearchResult r;
    r.title = strip_html_to_text(html.substr(tag_end + 1, close_a - tag_end - 1), 300);
    r.url = clean_ddg_href(href);
    r.source = "duckduckgo";

    const size_t next_a = html.find("result__a", close_a + 4);
    const size_t snip_pos = html.find("result__snippet", close_a + 4);
    if (snip_pos != std::string::npos && (next_a == std::string::npos || snip_pos < next_a)) {
      const size_t sb = html.find('>', snip_pos);
      if (sb != std::string::npos) {
        size_t se = html.find("</a>", sb + 1);
        const size_t sd = html.find("</div>", sb + 1);
        if (sd != std::string::npos && (se == std::string::npos || sd < se)) se = sd;
        if (se != std::string::npos) {
          r.snippet = strip_html_to_text(html.substr(sb + 1, se - sb - 1), 600);
        }
      }
    }
    if (!r.title.empty() && !r.url.empty()) {
      out.push_back(std::move(r));
    }
    pos = close_a + 4;
  }
  dedup_results(out, max_results);
  return out;
}

std::vector<WebSearchResult> parse_wikipedia_opensearch_json(const std::string& json_str,
                                                             int max_results) {
  std::vector<WebSearchResult> out;
  JsonValue j;
  std::string err;
  if (!parse_json(json_str, j, err) || !j.is_array() || j.as_array().size() < 4) return out;
  const auto& arr = j.as_array();
  if (!arr[1].is_array() || !arr[2].is_array() || !arr[3].is_array()) return out;
  const auto& titles = arr[1].as_array();
  const auto& descs = arr[2].as_array();
  const auto& urls = arr[3].as_array();
  const size_t n = std::min({titles.size(), urls.size()});
  for (size_t i = 0; i < n; ++i) {
    WebSearchResult r;
    r.title = titles[i].as_string_or("");
    r.url = urls[i].as_string_or("");
    r.snippet = (i < descs.size()) ? descs[i].as_string_or("") : "";
    r.source = "wikipedia";
    out.push_back(std::move(r));
  }
  dedup_results(out, max_results);
  return out;
}

WebSearchResponse web_search(const std::string& query,
                             int max_results,
                             const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
  const auto t0 = std::chrono::steady_clock::now();
  WebSearchResponse resp;
  resp.query = trim_ws(query);
  const int lim = std::clamp(max_results, 1, 10);
  if (resp.query.empty()) {
    resp.error = "Empty search query";
    return resp;
  }

  auto finish_ms = [&]() {
    resp.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  auto check_cancel = [&]() -> bool {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      resp.error = "cancelled";
      finish_ms();
      return true;
    }
    return false;
  };

  // 1. Optional user-configured provider hooks
  if (const char* sx = std::getenv("AIT_SEARXNG_URL"); sx && sx[0] != '\0') {
    if (check_cancel()) return resp;
    if (try_searxng(sx, resp.query, lim, resp.results, cancel_flag)) {
      resp.provider = "searxng";
      finish_ms();
      return resp;
    }
  }
  if (const char* tv = std::getenv("TAVILY_API_KEY"); tv && tv[0] != '\0') {
    if (check_cancel()) return resp;
    if (try_tavily(tv, resp.query, lim, resp.results, cancel_flag)) {
      resp.provider = "tavily";
      finish_ms();
      return resp;
    }
  }
  if (const char* br = std::getenv("BRAVE_API_KEY"); br && br[0] != '\0') {
    if (check_cancel()) return resp;
    if (try_brave(br, resp.query, lim, resp.results, cancel_flag)) {
      resp.provider = "brave";
      finish_ms();
      return resp;
    }
  }
  if (const char* sp = std::getenv("SERPER_API_KEY"); sp && sp[0] != '\0') {
    if (check_cancel()) return resp;
    if (try_serper(sp, resp.query, lim, resp.results, cancel_flag)) {
      resp.provider = "serper";
      finish_ms();
      return resp;
    }
  }

  // 2. Zero-config default chain: Bing RSS -> DuckDuckGo HTML -> Wikipedia OpenSearch
  if (check_cancel()) return resp;
  if (try_bing_rss(resp.query, lim, resp.results, cancel_flag)) {
    resp.provider = "bing_rss";
    finish_ms();
    return resp;
  }
  if (check_cancel()) return resp;
  if (try_ddg_html(resp.query, lim, resp.results, cancel_flag)) {
    resp.provider = "duckduckgo";
    finish_ms();
    return resp;
  }
  if (check_cancel()) return resp;
  if (try_wikipedia(resp.query, lim, resp.results, cancel_flag)) {
    resp.provider = "wikipedia";
    finish_ms();
    return resp;
  }

  resp.error = "No search results returned by any reachable provider";
  finish_ms();
  return resp;
}

WebFetchResponse web_fetch(const std::string& url,
                           const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
  const auto t0 = std::chrono::steady_clock::now();
  WebFetchResponse resp;
  resp.url = trim_ws(url);

  auto finish_ms = [&]() {
    resp.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  constexpr int kMaxFetchRedirects = 3;
  std::string cur_url = resp.url;
  std::unordered_set<std::string> visited_urls;
  std::string body, content_type, location, err;
  int code = 0;

  for (int hop = 0; hop <= kMaxFetchRedirects; ++hop) {
    if (!visited_urls.insert(cur_url).second) {
      resp.error = "Redirect loop detected";
      finish_ms();
      return resp;
    }

    std::string host, port, resolved_ip, verr;
    if (!validate_public_fetch_url(cur_url, host, port, resolved_ip, verr)) {
      resp.error = (hop == 0) ? verr : ("Blocked redirect target: " + verr);
      finish_ms();
      return resp;
    }

    // Pin validated IP with --resolve (bracketing literal IPv6 in BOTH host & address) and
    // disable curl's internal redirects so every hop is re-validated through our SSRF guard!
    const std::string resolve_host =
        (host.find(':') != std::string::npos) ? ("[" + host + "]") : host;
    const std::string pinned_ip =
        (resolved_ip.find(':') != std::string::npos) ? ("[" + resolved_ip + "]") : resolved_ip;
    const std::string resolve_arg = resolve_host + ":" + port + ":" + pinned_ip;

    if (!run_curl_argv({"--proto", "=http,https", "--max-redirs", "0", "--resolve", resolve_arg,
                        cur_url},
                       kMaxFetchRespBytes, 5, body, code, content_type, location, err,
                       cancel_flag)) {
      resp.error = err.empty() ? "Fetch failed" : err;
      finish_ms();
      return resp;
    }

    if (code >= 300 && code < 400) {
      if (location.empty()) {
        resp.error = "HTTP " + std::to_string(code) + " redirect missing Location header";
        finish_ms();
        return resp;
      }
      if (hop == kMaxFetchRedirects) {
        resp.error = "HTTP " + std::to_string(code) + " exceeded maximum redirect hops";
        finish_ms();
        return resp;
      }
      cur_url = resolve_redirect_url(cur_url, location);
      if (cur_url.empty()) {
        resp.error = "HTTP " + std::to_string(code) + " invalid redirect Location";
        finish_ms();
        return resp;
      }
      continue;
    }

    resp.url = cur_url;
    break;
  }

  if (!is_text_content_type(content_type)) {
    std::string short_ct = content_type;
    const size_t semi = short_ct.find(';');
    if (semi != std::string::npos) short_ct = short_ct.substr(0, semi);
    resp.error = "Unsupported non-text Content-Type: " + trim_ws(short_ct);
    finish_ms();
    return resp;
  }
  if (looks_like_binary_payload(body)) {
    resp.error = "Rejected binary response payload";
    finish_ms();
    return resp;
  }
  if (looks_like_antibot_or_captcha(body)) {
    resp.error = "Target page is gated by anti-bot/CAPTCHA challenge";
    finish_ms();
    return resp;
  }

  // Extract <title> if present
  {
    const std::string low = lower_str(body.substr(0, std::min<size_t>(body.size(), 8192)));
    const size_t tb = low.find("<title");
    if (tb != std::string::npos) {
      const size_t gt = low.find('>', tb);
      const size_t te = (gt != std::string::npos) ? low.find("</title>", gt + 1) : std::string::npos;
      if (gt != std::string::npos && te != std::string::npos) {
        resp.title = strip_html_to_text(body.substr(gt + 1, te - gt - 1), 200);
      }
    }
  }
  resp.text = strip_html_to_text(body, kMaxFetchPlainChars);
  finish_ms();
  return resp;
}

}  // namespace ait::server
