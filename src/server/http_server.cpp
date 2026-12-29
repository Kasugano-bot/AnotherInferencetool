#include "ait/host.h"
#include "ait/json.h"
#include "ait/runtime.h"
#include "ait/telemetry.h"
#include "../host/mrope_utils.h"
#include "../host/telemetry_ext.h"
#include "../host/tokenizer.h"
#include "idle_connections.h"
#include "web_search.h"

#if defined(AIT_ENABLE_ZLIB) && AIT_ENABLE_ZLIB
#include <zlib.h>
#endif

#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef POLLRDHUP
#define POLLRDHUP 0
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ait::server {

namespace {

std::atomic<bool> g_shutdown_requested{false};
std::atomic<int> g_listen_fd{-1};

void handle_signal(int) {
  g_shutdown_requested.store(true);
  int fd = g_listen_fd.exchange(-1);
  if (fd >= 0) {
    ::shutdown(fd, SHUT_RDWR);
    ::close(fd);
  }
}

struct HttpRequest {
  std::string method;
  std::string raw_target;
  std::string path;
  std::string query;
  std::unordered_map<std::string, std::string> headers;
  std::string body;
  bool keep_alive = false;
};

bool send_all(int fd, const char* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool send_str(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

bool is_client_socket_disconnected(int fd) {
  struct pollfd pfd{};
  pfd.fd = fd;
  pfd.events = POLLIN | POLLERR | POLLHUP | POLLRDHUP;
  int rc = ::poll(&pfd, 1, 0);
  if (rc < 0) return (errno != EINTR);
  if (rc == 0) return false;
  if (pfd.revents & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)) return true;
  if (pfd.revents & POLLIN) {
    char ch = 0;
    ssize_t n = ::recv(fd, &ch, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;  // Clean TCP FIN / EOF from peer
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
  }
  return false;
}

const char* status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 202: return "Accepted";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 415: return "Unsupported Media Type";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default: return "OK";
  }
}

static constexpr const char* kDefaultCorsHeaders =
    "Content-Type, Authorization, X-API-Key, Anthropic-Version, Anthropic-Beta, "
    "OpenAI-Beta, OpenAI-Organization, X-Stainless-Lang, X-Stainless-Package-Version, "
    "X-Stainless-OS, X-Stainless-Arch, X-Stainless-Runtime, X-Stainless-Runtime-Version, "
    "X-Stainless-Timeout, X-Stainless-Retry-Count";

bool send_http_response(int fd,
                        int code,
                        const std::string& content_type,
                        const std::string& body,
                        const std::string& extra_allow_headers = "",
                        const std::string& extra_headers = "",
                        bool keep_alive = false) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << code << " " << status_text(code) << "\r\n"
      << "Access-Control-Allow-Origin: *\r\n"
      << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      << "Access-Control-Allow-Headers: "
      << (extra_allow_headers.empty() ? kDefaultCorsHeaders : extra_allow_headers) << "\r\n"
      << (keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n");
  if (!extra_headers.empty()) {
    oss << extra_headers;
  }
  if (!content_type.empty()) {
    oss << "Content-Type: " << content_type << "\r\n";
  }
  oss << "Content-Length: " << body.size() << "\r\n\r\n";
  const std::string hdr = oss.str();
  return send_str(fd, hdr) && (body.empty() || send_str(fd, body));
}

void send_json(int fd, int code, const JsonValue& v, const std::string& extra_headers = "") {
  send_http_response(fd, code, "application/json; charset=utf-8", v.dump(), "", extra_headers);
}

void send_error_json(int fd,
                     int code,
                     const std::string& msg,
                     const std::string& err_code = "",
                     const std::string& extra_headers = "") {
  JsonValue err = JsonValue::object();
  JsonValue inner = JsonValue::object();
  inner["message"] = msg;
  inner["type"] = (code >= 400 && code < 500) ? "invalid_request_error" : "server_error";
  if (!err_code.empty()) inner["code"] = err_code;
  err["error"] = std::move(inner);
  send_json(fd, code, err, extra_headers);
}

void send_anthropic_error_json(int fd, int code, const std::string& err_type, const std::string& msg) {
  JsonValue err = JsonValue::object();
  err["type"] = "error";
  JsonValue inner = JsonValue::object();
  inner["type"] = err_type;
  inner["message"] = msg;
  err["error"] = std::move(inner);
  send_json(fd, code, err);
}

bool send_sse_headers(int fd, bool chunked = false) {
  std::ostringstream oss;
  oss << "HTTP/1.1 200 OK\r\n"
      << "Content-Type: text/event-stream; charset=utf-8\r\n"
      << "Cache-Control: no-cache\r\n"
      << (chunked ? "Connection: keep-alive\r\nTransfer-Encoding: chunked\r\n"
                  : "Connection: close\r\n")
      << "X-Accel-Buffering: no\r\n"
      << "Access-Control-Allow-Origin: *\r\n"
      << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      << "Access-Control-Allow-Headers: " << kDefaultCorsHeaders << "\r\n\r\n";
  return send_str(fd, oss.str());
}

// Frame each event separately so clients see content immediately, even during
// a long prefill with only keepalive comments. A zero chunk ends this response.
bool send_event(int fd, const std::string& event, bool chunked, bool last = false) {
  if (!chunked) return send_str(fd, event);
  char hex[2 * sizeof(size_t)];
  const auto end = std::to_chars(hex, hex + sizeof(hex), event.size(), 16).ptr;
  std::string frame;
  frame.reserve(event.size() + sizeof(hex) + 9);
  frame.append(hex, end).append("\r\n").append(event).append("\r\n");
  if (last) frame.append("0\r\n\r\n");
  return send_str(fd, frame);
}

std::string lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool decompress_http_body(const std::string& encoding_raw,
                          std::string& body,
                          size_t max_bytes,
                          int& out_error_code) {
  std::string enc = lower_ascii(encoding_raw);
  size_t b = 0;
  while (b < enc.size() && std::isspace(static_cast<unsigned char>(enc[b]))) ++b;
  size_t e = enc.size();
  while (e > b && std::isspace(static_cast<unsigned char>(enc[e - 1]))) --e;
  enc = enc.substr(b, e - b);
  if (enc.empty() || enc == "identity") return true;

  const bool is_gzip = (enc == "gzip" || enc == "x-gzip");
  const bool is_deflate = (enc == "deflate");
  if (!is_gzip && !is_deflate) {
    out_error_code = 415;
    return false;
  }
  if (body.empty()) {
    out_error_code = 400;
    return false;
  }

#if defined(AIT_ENABLE_ZLIB) && AIT_ENABLE_ZLIB
  auto try_inflate = [&](int window_bits, std::string& out_str, int& err_code) -> bool {
    out_str.clear();
    z_stream zs{};
    zs.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(body.data()));
    zs.avail_in = static_cast<uInt>(body.size());
    if (inflateInit2(&zs, window_bits) != Z_OK) {
      err_code = 400;
      return false;
    }
    char out_buf[32768];
    int ret = Z_OK;
    while (ret == Z_OK) {
      zs.next_out = reinterpret_cast<Bytef*>(out_buf);
      zs.avail_out = static_cast<uInt>(sizeof(out_buf));
      ret = inflate(&zs, Z_NO_FLUSH);
      const size_t have = sizeof(out_buf) - static_cast<size_t>(zs.avail_out);
      if (out_str.size() + have > max_bytes) {
        inflateEnd(&zs);
        err_code = 413;
        return false;
      }
      if (have > 0) out_str.append(out_buf, have);
    }
    inflateEnd(&zs);
    if (ret != Z_STREAM_END) {
      err_code = 400;
      return false;
    }
    return true;
  };

  std::string decompressed;
  int err_code = 0;
  if (is_gzip) {
    if (!try_inflate(16 + MAX_WBITS, decompressed, err_code)) {
      out_error_code = err_code;
      return false;
    }
  } else {
    // RFC 7230 deflate may be zlib-wrapped (MAX_WBITS) or raw deflate (-MAX_WBITS)
    if (!try_inflate(MAX_WBITS, decompressed, err_code)) {
      if (err_code == 413 || !try_inflate(-MAX_WBITS, decompressed, err_code)) {
        out_error_code = err_code;
        return false;
      }
    }
  }
  body = std::move(decompressed);
  return true;
#else
  (void)max_bytes;
  out_error_code = 415;
  return false;
#endif
}

bool read_http_request(int fd, HttpRequest& req, int& out_error_code) {
  out_error_code = 0;
  constexpr size_t kMaxHeaderBytes = 64 * 1024;
  constexpr size_t kMaxBodyBytes = 128ULL * 1024 * 1024;  // 128 MiB for base64 videos

  // Apply 30s recv timeout while reading HTTP headers & body so slow/stalled clients
  // cannot pin an HTTP worker thread forever; clear before long inference streaming!
  timeval rcv_tv{};
  rcv_tv.tv_sec = 30;
  rcv_tv.tv_usec = 0;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
  struct ClearRcvTimeoutGuard {
    int sock;
    ~ClearRcvTimeoutGuard() {
      timeval zero_tv{};
      ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &zero_tv, sizeof(zero_tv));
    }
  } clear_guard{fd};

  std::string raw;
  raw.reserve(4096);
  char buf[8192];
  size_t header_end = std::string::npos;

  while (header_end == std::string::npos) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    raw.append(buf, static_cast<size_t>(n));
    header_end = raw.find("\r\n\r\n");
    if (raw.size() > kMaxHeaderBytes && header_end == std::string::npos) {
      out_error_code = 413;
      return false;
    }
  }

  const std::string header_part = raw.substr(0, header_end);
  std::istringstream hss(header_part);
  std::string req_line;
  if (!std::getline(hss, req_line)) return false;
  if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();
  bool reusable = false;
  {
    std::istringstream rl(req_line);
    std::string http_ver;
    if (!(rl >> req.method >> req.raw_target >> http_ver)) return false;
    reusable = http_ver == "HTTP/1.1" && req.method == "POST" && (rl >> std::ws).eof();
  }

  const size_t qpos = req.raw_target.find('?');
  if (qpos == std::string::npos) {
    req.path = req.raw_target;
  } else {
    req.path = req.raw_target.substr(0, qpos);
    req.query = req.raw_target.substr(qpos + 1);
  }

  std::string line;
  while (std::getline(hss, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const size_t colon = line.find(':');
    if (colon == std::string::npos) {
      reusable = false;
      continue;
    }
    std::string k = lower_ascii(line.substr(0, colon));
    if (k.empty() || k.find_first_of(" \t\r\n") != std::string::npos || req.headers.count(k)) {
      reusable = false;
    }
    std::string v = line.substr(colon + 1);
    size_t b = 0;
    while (b < v.size() && (v[b] == ' ' || v[b] == '\t')) ++b;
    req.headers[k] = v.substr(b);
  }

  // Support RFC 7230 `Transfer-Encoding: chunked`
  bool is_chunked = false;
  if (auto it = req.headers.find("transfer-encoding");
      it != req.headers.end() && lower_ascii(it->second).find("chunked") != std::string::npos) {
    is_chunked = true;
  }

  // Validate Content-Length BEFORE sending `100 Continue` so oversized (>128 MiB) payloads
  // immediately receive HTTP 413 without inviting the client to transmit the body!
  size_t content_len = 0;
  if (!is_chunked) {
    if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
      const std::string& cl_str = it->second;
      char* endp = nullptr;
      errno = 0;
      const unsigned long long parsed_cl = std::strtoull(cl_str.c_str(), &endp, 10);
      if (cl_str.empty() || cl_str[0] == '-' || endp == cl_str.c_str() || errno == ERANGE) {
        out_error_code = 400;
        return false;
      }
      if (parsed_cl > kMaxBodyBytes) {
        out_error_code = 413;
        return false;
      }
      content_len = static_cast<size_t>(parsed_cl);
    }
  }

  // Honor RFC 7231 `Expect: 100-continue` (sent by curl / Python httpx / OpenAI SDKs on large payloads)
  if (auto it = req.headers.find("expect");
      it != req.headers.end() && lower_ascii(it->second).find("100-continue") != std::string::npos) {
    if (!send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
  }

  std::string tail = raw.substr(header_end + 4);

  if (is_chunked) {
    req.body.clear();
    size_t cursor = 0;
    auto ensure_bytes = [&](size_t needed) -> bool {
      while (tail.size() - cursor < needed) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
          if (n < 0 && errno == EINTR) continue;
          return false;
        }
        tail.append(buf, static_cast<size_t>(n));
        if (tail.size() > kMaxBodyBytes + 65536ULL) {
          out_error_code = 413;
          return false;
        }
      }
      return true;
    };

    while (true) {
      size_t crlf = std::string::npos;
      while ((crlf = tail.find("\r\n", cursor)) == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
          if (n < 0 && errno == EINTR) continue;
          return false;
        }
        tail.append(buf, static_cast<size_t>(n));
        if (tail.size() - cursor > 1024) return false;
      }
      std::string sz_line = tail.substr(cursor, crlf - cursor);
      const size_t semi = sz_line.find(';');
      if (semi != std::string::npos) sz_line = sz_line.substr(0, semi);
      char* endp = nullptr;
      const unsigned long long chunk_len = std::strtoull(sz_line.c_str(), &endp, 16);
      if (endp == sz_line.c_str()) {
        out_error_code = 400;
        return false;
      }
      cursor = crlf + 2;
      if (chunk_len == 0) {
        // Consume optional trailing headers ending with CRLF
        if (tail.size() - cursor >= 2 && tail[cursor] == '\r' && tail[cursor + 1] == '\n') {
          break;
        }
        break;
      }
      if (req.body.size() + chunk_len > kMaxBodyBytes) {
        out_error_code = 413;
        return false;
      }
      if (!ensure_bytes(static_cast<size_t>(chunk_len) + 2)) return false;
      req.body.append(tail.data() + cursor, static_cast<size_t>(chunk_len));
      cursor += static_cast<size_t>(chunk_len) + 2;
      if (cursor > 65536) {
        tail.erase(0, cursor);
        cursor = 0;
      }
    }
    if (auto it = req.headers.find("content-encoding"); it != req.headers.end()) {
      if (!decompress_http_body(it->second, req.body, kMaxBodyBytes, out_error_code)) {
        return false;
      }
    }
    return true;
  }

  req.body = std::move(tail);
  if (content_len > req.body.size()) {
    req.body.reserve(content_len);
    while (req.body.size() < content_len) {
      const size_t want = std::min<size_t>(sizeof(buf), content_len - req.body.size());
      ssize_t n = ::recv(fd, buf, want, 0);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        return false;
      }
      req.body.append(buf, static_cast<size_t>(n));
    }
  } else if (content_len < req.body.size()) {
    reusable = false;  // The client has pipelined data. Close after this reply.
    req.body.resize(content_len);
  }
  // Opt in only for explicit keep-alive with a single, exact decimal length.
  // Requests with transfer coding continue to use one connection per response.
  const auto connection = req.headers.find("connection");
  const auto length = req.headers.find("content-length");
  req.keep_alive = reusable && req.path == "/v1/chat/completions" && content_len > 0 &&
                   !req.headers.count("transfer-encoding") && connection != req.headers.end() &&
                   lower_ascii(connection->second) == "keep-alive" && length != req.headers.end() &&
                   length->second.find_first_not_of("0123456789") == std::string::npos;
  if (auto it = req.headers.find("content-encoding"); it != req.headers.end()) {
    if (!decompress_http_body(it->second, req.body, kMaxBodyBytes, out_error_code)) {
      return false;
    }
  }
  return true;
}

std::string query_param(const std::string& query, const std::string& key) {
  size_t pos = 0;
  while (pos < query.size()) {
    size_t amp = query.find('&', pos);
    std::string pair =
        (amp == std::string::npos) ? query.substr(pos) : query.substr(pos, amp - pos);
    size_t eq = pair.find('=');
    if (eq != std::string::npos && pair.substr(0, eq) == key) {
      return pair.substr(eq + 1);
    }
    if (amp == std::string::npos) break;
    pos = amp + 1;
  }
  return "";
}

std::string mime_type_for_ext(const std::string& ext_raw) {
  const std::string ext = lower_ascii(ext_raw);
  if (ext == ".html" || ext == ".htm") return "text/html; charset=utf-8";
  if (ext == ".js" || ext == ".mjs") return "application/javascript; charset=utf-8";
  if (ext == ".css") return "text/css; charset=utf-8";
  if (ext == ".json") return "application/json; charset=utf-8";
  if (ext == ".svg") return "image/svg+xml";
  if (ext == ".png") return "image/png";
  if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
  if (ext == ".webp") return "image/webp";
  if (ext == ".ico") return "image/x-icon";
  if (ext == ".woff2") return "font/woff2";
  if (ext == ".woff") return "font/woff";
  if (ext == ".wasm") return "application/wasm";
  return "application/octet-stream";
}

std::string resolve_webui_dir(const RuntimeConfig& cfg) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const std::vector<std::string> candidates = {cfg.webui_dist_dir, "web/dist", "webui/dist"};
  for (const auto& c : candidates) {
    if (!c.empty() && fs::exists(c, ec) && fs::is_directory(c, ec)) {
      return fs::canonical(c, ec).string();
    }
  }
  return "";
}

bool serve_static_file(int fd, const std::string& root_dir, const std::string& req_path) {
  if (root_dir.empty()) return false;
  namespace fs = std::filesystem;
  std::error_code ec;

  std::string rel = req_path;
  if (rel.empty() || rel == "/") rel = "/index.html";
  if (rel.find("..") != std::string::npos) return false;

  fs::path candidate = fs::path(root_dir) / rel.substr(1);
  if (!fs::exists(candidate, ec) || fs::is_directory(candidate, ec)) {
    candidate = fs::path(root_dir) / "index.html";
    if (!fs::exists(candidate, ec)) return false;
  }

  fs::path canon = fs::canonical(candidate, ec);
  if (ec || canon.string().rfind(root_dir, 0) != 0) return false;

  std::ifstream ifs(canon, std::ios::binary | std::ios::ate);
  if (!ifs) return false;
  const auto sz = ifs.tellg();
  std::string content(static_cast<size_t>(sz), '\0');
  ifs.seekg(0, std::ios::beg);
  if (sz > 0) ifs.read(content.data(), sz);

  send_http_response(fd, 200, mime_type_for_ext(canon.extension().string()), content);
  return true;
}

// Strict HTTP media URL parser: only data: base64 URLs are allowed over HTTP
// (blocks local filesystem reads & rejects malformed/corrupted base64 with HTTP 400!).
Status parse_media_url(const std::string& url,
                       bool is_video,
                       float video_fps,
                       host::MediaInput& out) {
  out = host::MediaInput{};
  out.video_fps = (video_fps > 0.0f) ? video_fps : 2.0f;
  if (url.empty()) {
    return Status::error("Media URL is empty");
  }
  if (url.rfind("data:", 0) != 0) {
    return Status::error("Unsupported media URL scheme over HTTP (expected data:<mime>;base64,...)");
  }
  const size_t comma = url.find(',');
  if (comma == std::string::npos) {
    return Status::error("Malformed data: URL (missing comma separator)");
  }
  const std::string meta = url.substr(5, comma - 5);
  const std::string payload = url.substr(comma + 1);
  if (payload.empty()) {
    return Status::error("Empty base64 media payload");
  }
  out.kind = is_video ? host::MediaInput::Kind::VideoBytes : host::MediaInput::Kind::ImageBytes;
  out.path_or_mime = meta;
  if (!host::base64_decode(payload, out.raw_bytes) || out.raw_bytes.empty()) {
    return Status::error("Corrupted or invalid base64 media payload");
  }
  return Status::ok();
}

Status extract_media_inputs(const JsonValue& messages, std::vector<host::MediaInput>& out) {
  out.clear();
  if (!messages.is_array()) return Status::ok();
  for (const auto& m : messages.as_array()) {
    if (!m.is_object()) continue;
    const JsonValue* content = m.find("content");
    if (!content || !content->is_array()) continue;
    for (const auto& part : content->as_array()) {
      if (!part.is_object()) continue;
      const std::string ptype = part.find("type") ? part.find("type")->as_string_or("") : "";
      if (ptype == "image_url" || ptype == "image" || ptype == "input_image") {
        std::string url;
        if (const auto* iu = part.find("image_url")) {
          if (iu->is_string()) url = iu->as_string();
          else if (iu->is_object() && iu->find("url")) url = iu->find("url")->as_string_or("");
        } else if (const auto* im = part.find("image")) {
          url = im->as_string_or("");
        } else if (const auto* u = part.find("url")) {
          url = u->as_string_or("");
        }
        host::MediaInput mi;
        Status st = parse_media_url(url, false, 0.0f, mi);
        if (!st) return st;
        out.push_back(std::move(mi));
      } else if (ptype == "video_url" || ptype == "video" || ptype == "input_video") {
        std::string url;
        float fps = 2.0f;
        if (const auto* vu = part.find("video_url")) {
          if (vu->is_string()) url = vu->as_string();
          else if (vu->is_object()) {
            if (vu->find("url")) url = vu->find("url")->as_string_or("");
            if (vu->find("fps")) fps = static_cast<float>(vu->find("fps")->as_double(2.0));
          }
        } else if (const auto* v = part.find("video")) {
          url = v->as_string_or("");
        } else if (const auto* u = part.find("url")) {
          url = u->as_string_or("");
        }
        if (const auto* f = part.find("fps"); f && f->is_number()) {
          fps = static_cast<float>(f->as_double(fps));
        }
        host::MediaInput mi;
        Status st = parse_media_url(url, true, fps, mi);
        if (!st) return st;
        out.push_back(std::move(mi));
      }
    }
  }
  return Status::ok();
}

// Streaming-safe stop-sequence holdback filter (UTF-8 boundary aware).
struct StopSequenceFilter {
  std::vector<std::string> stops;
  size_t max_stop_len = 0;
  std::string holdback;
  bool triggered = false;
  std::string matched_stop;

  void init(const std::vector<std::string>& seqs) {
    stops.clear();
    max_stop_len = 0;
    holdback.clear();
    triggered = false;
    matched_stop.clear();
    for (const auto& s : seqs) {
      if (!s.empty()) {
        stops.push_back(s);
        max_stop_len = std::max(max_stop_len, s.size());
      }
    }
  }

  std::string push(const std::string& text) {
    if (triggered || text.empty()) return "";
    if (stops.empty()) return text;
    holdback += text;

    size_t best_pos = std::string::npos;
    std::string best_s;
    for (const auto& s : stops) {
      const size_t p = holdback.find(s);
      if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
        best_pos = p;
        best_s = s;
      }
    }
    if (best_pos != std::string::npos) {
      triggered = true;
      matched_stop = best_s;
      std::string out = holdback.substr(0, best_pos);
      holdback.clear();
      return out;
    }

    const size_t keep = (max_stop_len > 1) ? (max_stop_len - 1) : 0;
    if (holdback.size() <= keep) return "";
    size_t emit_len = holdback.size() - keep;
    // Never split a multi-byte UTF-8 codepoint at emit_len
    while (emit_len > 0 && (static_cast<unsigned char>(holdback[emit_len]) & 0xC0) == 0x80) {
      --emit_len;
    }
    if (emit_len == 0) return "";
    std::string out = holdback.substr(0, emit_len);
    holdback.erase(0, emit_len);
    return out;
  }

  std::string flush() {
    if (triggered) {
      holdback.clear();
      return "";
    }
    std::string out = std::move(holdback);
    holdback.clear();
    return out;
  }
};

void parse_stop_sequences(const JsonValue* stop_v, std::vector<std::string>& out) {
  out.clear();
  if (!stop_v || stop_v->is_null()) return;
  if (stop_v->is_string()) {
    if (!stop_v->as_string().empty()) out.push_back(stop_v->as_string());
  } else if (stop_v->is_array()) {
    for (const auto& el : stop_v->as_array()) {
      if (el.is_string() && !el.as_string().empty()) {
        out.push_back(el.as_string());
        if (out.size() >= 8) break;
      }
    }
  }
}

bool is_supported_model_name(const std::string& requested, const std::string& active_repo_id) {
  if (requested.empty()) return true;
  const std::string r = lower_ascii(requested);
  const std::string a = lower_ascii(active_repo_id);
  if (r == a || r == "default" || r == "auto" || r == "local") return true;
  const size_t slash = a.rfind('/');
  if (slash != std::string::npos && r == a.substr(slash + 1)) return true;
  if (r.rfind("qwen4", 0) == 0 || r.rfind("qwen/qwen4", 0) == 0) return true;
  return false;
}

uint64_t make_random_seed(uint64_t seq) {
  const uint64_t ns = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  uint64_t z = ns ^ (seq * 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

constexpr const char* kBuiltinWebSearchTool = "web_search";
constexpr const char* kBuiltinWebFetchTool = "web_fetch";
constexpr const char* kFallbackWebSearchTool = "__ait_web_search";
constexpr const char* kFallbackWebFetchTool = "__ait_web_fetch";
constexpr int kMaxWebSearchRounds = 3;

bool user_tools_contain_name(const JsonValue& tools_arr, const std::string& name) {
  if (!tools_arr.is_array()) return false;
  for (const auto& t : tools_arr.as_array()) {
    if (!t.is_object()) continue;
    if (const auto* fn = t.find("function"); fn && fn->is_object()) {
      if (const auto* n = fn->find("name"); n && n->is_string() && n->as_string() == name) {
        return true;
      }
    } else if (const auto* n = t.find("name"); n && n->is_string() && n->as_string() == name) {
      return true;
    }
  }
  return false;
}

JsonValue make_builtin_web_search_tool(const std::string& tool_name = kBuiltinWebSearchTool) {
  JsonValue wrap = JsonValue::object();
  wrap["type"] = "function";
  JsonValue fn = JsonValue::object();
  fn["name"] = tool_name;
  fn["description"] =
      "Search the live public internet for up-to-date facts, news, releases, documentation, and web sources.";
  JsonValue params = JsonValue::object();
  params["type"] = "object";
  JsonValue props = JsonValue::object();
  JsonValue q = JsonValue::object();
  q["type"] = "string";
  q["description"] = "Concise search query keywords";
  props["query"] = std::move(q);
  params["properties"] = std::move(props);
  JsonValue req = JsonValue::array();
  req.push_back("query");
  params["required"] = std::move(req);
  fn["parameters"] = std::move(params);
  wrap["function"] = std::move(fn);
  return wrap;
}

JsonValue make_builtin_web_fetch_tool(const std::string& tool_name = kBuiltinWebFetchTool) {
  JsonValue wrap = JsonValue::object();
  wrap["type"] = "function";
  JsonValue fn = JsonValue::object();
  fn["name"] = tool_name;
  fn["description"] = "Fetch and read the plain text of a specific public http/https URL.";
  JsonValue params = JsonValue::object();
  params["type"] = "object";
  JsonValue props = JsonValue::object();
  JsonValue u = JsonValue::object();
  u["type"] = "string";
  u["description"] = "Public http:// or https:// URL to fetch";
  props["url"] = std::move(u);
  params["properties"] = std::move(props);
  JsonValue req = JsonValue::array();
  req.push_back("url");
  params["required"] = std::move(req);
  fn["parameters"] = std::move(params);
  wrap["function"] = std::move(fn);
  return wrap;
}

void inject_system_instruction(JsonValue& working_messages, const std::string& instruction) {
  if (instruction.empty()) return;
  if (working_messages.is_array() && !working_messages.as_array().empty()) {
    auto& first = working_messages.as_array_mut()[0];
    if (first.is_object()) {
      const std::string role = first.find("role") ? first.find("role")->as_string_or("") : "";
      if (role == "system" || role == "developer") {
        auto* c = first.find("content");
        if (c && c->is_string()) {
          const std::string cur = c->as_string();
          first["content"] = cur.empty() ? instruction : (cur + "\n\n" + instruction);
          return;
        }
      }
    }
  }
  JsonValue sys = JsonValue::object();
  sys["role"] = "system";
  sys["content"] = instruction;
  JsonValue next = JsonValue::array();
  next.push_back(std::move(sys));
  if (working_messages.is_array()) {
    for (const auto& m : working_messages.as_array()) {
      next.push_back(m);
    }
  }
  working_messages = std::move(next);
}

void inject_web_search_system_hint(JsonValue& working_messages,
                                   const std::string& search_tool_name = kBuiltinWebSearchTool,
                                   const std::string& fetch_tool_name = kBuiltinWebFetchTool) {
  const std::string hint =
      "Current date: " + current_server_date_iso() +
      ". Live internet search is available via the " + search_tool_name + "(query) and " +
      fetch_tool_name +
      "(url) tools. Whenever the user asks to search the web, check recent releases/news, or verify current facts, call " +
      search_tool_name +
      "(query) first before answering, then ground your answer in the retrieved sources and cite their URLs.";
  inject_system_instruction(working_messages, hint);
}

struct ToolChoiceSpec {
  enum class Mode : uint8_t { Auto, None, Required, Specific };
  Mode mode = Mode::Auto;
  std::string specific_name;
  bool parallel_tool_calls = true;
};

std::string tool_entry_name(const JsonValue& t) {
  if (!t.is_object()) return "";
  if (const auto* fn = t.find("function"); fn && fn->is_object()) {
    if (const auto* n = fn->find("name"); n && n->is_string()) return n->as_string();
  }
  if (const auto* n = t.find("name"); n && n->is_string()) return n->as_string();
  return "";
}

bool parse_openai_tool_choice(const JsonValue& body,
                              ToolChoiceSpec& out,
                              std::string& out_err) {
  out = ToolChoiceSpec{};
  if (const auto* ptc = body.find("parallel_tool_calls"); ptc && !ptc->is_null()) {
    if (!ptc->is_bool()) {
      out_err = "'parallel_tool_calls' must be a boolean";
      return false;
    }
    out.parallel_tool_calls = ptc->as_bool(true);
  }
  const JsonValue* tc = body.find("tool_choice");
  if (!tc || tc->is_null()) return true;

  if (tc->is_string()) {
    const std::string mode = lower_ascii(tc->as_string());
    if (mode == "auto") {
      out.mode = ToolChoiceSpec::Mode::Auto;
      return true;
    }
    if (mode == "none") {
      out.mode = ToolChoiceSpec::Mode::None;
      return true;
    }
    if (mode == "required" || mode == "any") {
      out.mode = ToolChoiceSpec::Mode::Required;
      return true;
    }
    out_err = "Unsupported tool_choice string: " + tc->as_string();
    return false;
  }

  if (tc->is_object()) {
    const std::string ttype =
        tc->find("type") ? lower_ascii(tc->find("type")->as_string_or("")) : "";
    if (ttype == "none") {
      out.mode = ToolChoiceSpec::Mode::None;
      return true;
    }
    if (ttype == "auto") {
      out.mode = ToolChoiceSpec::Mode::Auto;
      return true;
    }
    if (ttype == "required" || ttype == "any") {
      out.mode = ToolChoiceSpec::Mode::Required;
      return true;
    }
    if (ttype == "function" || ttype == "tool" || ttype == "custom") {
      std::string name;
      if (const auto* fn = tc->find("function"); fn && fn->is_object() && fn->find("name")) {
        name = fn->find("name")->as_string_or("");
      } else if (const auto* n = tc->find("name")) {
        name = n->as_string_or("");
      }
      if (name.empty()) {
        out_err = "tool_choice object requires non-empty function 'name'";
        return false;
      }
      out.mode = ToolChoiceSpec::Mode::Specific;
      out.specific_name = name;
      return true;
    }
    if (ttype == "web_search" || ttype == "web_search_preview") {
      out.mode = ToolChoiceSpec::Mode::Specific;
      out.specific_name = kBuiltinWebSearchTool;
      return true;
    }
    if (ttype == "allowed_tools") {
      const std::string amode =
          tc->find("mode") ? lower_ascii(tc->find("mode")->as_string_or("auto")) : "auto";
      if (amode == "required") out.mode = ToolChoiceSpec::Mode::Required;
      else if (amode == "none") out.mode = ToolChoiceSpec::Mode::None;
      else out.mode = ToolChoiceSpec::Mode::Auto;
      return true;
    }
    out_err = "Unsupported tool_choice object type: " + ttype;
    return false;
  }

  out_err = "'tool_choice' must be a string or object";
  return false;
}

bool parse_anthropic_tool_choice(const JsonValue& body,
                                 ToolChoiceSpec& out,
                                 std::string& out_err) {
  out = ToolChoiceSpec{};
  const JsonValue* tc = body.find("tool_choice");
  if (!tc || tc->is_null()) return true;
  if (!tc->is_object()) {
    out_err = "'tool_choice' must be an object";
    return false;
  }
  if (const auto* dptu = tc->find("disable_parallel_tool_use"); dptu && dptu->is_bool()) {
    if (dptu->as_bool()) out.parallel_tool_calls = false;
  }
  const std::string ttype =
      tc->find("type") ? lower_ascii(tc->find("type")->as_string_or("auto")) : "auto";
  if (ttype == "auto") {
    out.mode = ToolChoiceSpec::Mode::Auto;
    return true;
  }
  if (ttype == "none") {
    out.mode = ToolChoiceSpec::Mode::None;
    return true;
  }
  if (ttype == "any") {
    out.mode = ToolChoiceSpec::Mode::Required;
    return true;
  }
  if (ttype == "tool") {
    const std::string name = tc->find("name") ? tc->find("name")->as_string_or("") : "";
    if (name.empty()) {
      out_err = "tool_choice with type='tool' requires a non-empty 'name'";
      return false;
    }
    out.mode = ToolChoiceSpec::Mode::Specific;
    out.specific_name = name;
    return true;
  }
  out_err = "Unsupported Anthropic tool_choice type: " + ttype;
  return false;
}

bool apply_tool_choice_constraints(const ToolChoiceSpec& spec,
                                   JsonValue& tools_arr,
                                   JsonValue& working_messages,
                                   std::string& out_err) {
  if (spec.mode == ToolChoiceSpec::Mode::None) {
    tools_arr = JsonValue::array();
    return true;
  }
  if (spec.mode == ToolChoiceSpec::Mode::Specific) {
    JsonValue filtered = JsonValue::array();
    if (tools_arr.is_array()) {
      for (const auto& t : tools_arr.as_array()) {
        if (tool_entry_name(t) == spec.specific_name) {
          filtered.push_back(t);
        }
      }
    }
    if (filtered.as_array().empty()) {
      out_err = "tool_choice specifies unknown tool: '" + spec.specific_name + "'";
      return false;
    }
    tools_arr = std::move(filtered);
    std::string hint =
        "IMPORTANT TOOL REQUIREMENT: You MUST invoke the function \"" + spec.specific_name +
        "\" using a <tool_call> block in this turn. Do NOT respond with plain text alone without calling \"" +
        spec.specific_name + "\".";
    if (!spec.parallel_tool_calls) {
      hint += " Call AT MOST ONE function in this turn.";
    }
    inject_system_instruction(working_messages, hint);
    return true;
  }
  if (spec.mode == ToolChoiceSpec::Mode::Required) {
    if (!tools_arr.is_array() || tools_arr.as_array().empty()) {
      out_err = "tool_choice='required'/'any' requires at least one tool in 'tools'";
      return false;
    }
    std::string tool_names;
    for (const auto& t : tools_arr.as_array()) {
      const std::string tn = tool_entry_name(t);
      if (!tn.empty()) {
        if (!tool_names.empty()) tool_names += ", ";
        tool_names += tn;
      }
    }
    std::string hint =
        "IMPORTANT TOOL REQUIREMENT: You MUST call at least one of the provided functions" +
        (tool_names.empty() ? std::string("") : (" (" + tool_names + ")")) +
        " using a <tool_call> block in this turn, even if the user prompt is conversational or unrelated. "
        "Do NOT answer with plain text alone without invoking a tool.";
    if (!spec.parallel_tool_calls) {
      hint += " Call EXACTLY ONE tool function in this turn (do NOT make parallel tool calls).";
    }
    inject_system_instruction(working_messages, hint);
    return true;
  }
  if (!spec.parallel_tool_calls && tools_arr.is_array() && !tools_arr.as_array().empty()) {
    inject_system_instruction(
        working_messages,
        "IMPORTANT TOOL REQUIREMENT: If you call a tool, invoke AT MOST ONE tool function in this turn. Do NOT invoke multiple tools in parallel.");
  }
  return true;
}

// For tool_choice="required"/"any" or specific function/tool, structurally prefill the assistant
// turn into Qwen4's exact <tool_call>\n<function... format so the model cannot ignore tool_choice
// even on unrelated/conversational prompts. Appends prefill tokens to `prompt_tokens` (closing
// `<think>` first if open) and writes the exact post-</think> tokens into `out_parser_prefill_tokens`
// so Qwen4StreamParser produces identical tool calls across streaming and non-streaming paths.
void apply_forced_tool_prefill(const ToolChoiceSpec& spec,
                               const JsonValue* active_tools,
                               const host::Qwen4Tokenizer& tok,
                               bool& prefilled_think_open,
                               int32_t& thinking_budget_tokens,
                               std::vector<int32_t>& prompt_tokens,
                               std::vector<int32_t>& out_parser_prefill_tokens) {
  out_parser_prefill_tokens.clear();
  if (spec.mode != ToolChoiceSpec::Mode::Required &&
      spec.mode != ToolChoiceSpec::Mode::Specific) {
    return;
  }
  if (!active_tools || !active_tools->is_array() || active_tools->as_array().empty()) {
    return;
  }

  // Close <think> immediately so the model enters <tool_call> directly instead of refusing inside
  // reasoning or spending thinking budget before emitting the required tool call.
  if (prefilled_think_open) {
    prompt_tokens.push_back(host::Qwen4Tokenizer::kThinkClose);
    prefilled_think_open = false;
    thinking_budget_tokens = 0;
  }

  std::string forced_name;
  if (spec.mode == ToolChoiceSpec::Mode::Specific) {
    forced_name = spec.specific_name;
  } else if (active_tools->as_array().size() == 1) {
    forced_name = tool_entry_name(active_tools->as_array()[0]);
  }

  out_parser_prefill_tokens.push_back(host::Qwen4Tokenizer::kToolCallOpen);
  if (!forced_name.empty()) {
    // Exact BPE-aligned prefix matching tokenizer.cpp::encode_chat:
    //   <tool_call>\n<function={name}>\n
    auto fn_ids = tok.tokenize_segment("\n<function=" + forced_name + ">\n", false);
    out_parser_prefill_tokens.insert(out_parser_prefill_tokens.end(), fn_ids.begin(), fn_ids.end());
  } else {
    // Exact BPE-aligned prefix stopping cleanly at the "<function" pretoken boundary so Qwen4
    // naturally emits "=<tool_name>>\n" without splitting merged "=<word>" BPE tokens.
    auto fn_ids = tok.tokenize_segment("\n<function", false);
    out_parser_prefill_tokens.insert(out_parser_prefill_tokens.end(), fn_ids.begin(), fn_ids.end());
  }

  prompt_tokens.insert(prompt_tokens.end(), out_parser_prefill_tokens.begin(),
                       out_parser_prefill_tokens.end());
}

bool parse_response_format_instruction(const JsonValue* fmt_obj,
                                       std::string& out_instruction,
                                       bool& out_json_mode,
                                       std::string& out_err) {
  out_instruction.clear();
  out_json_mode = false;
  if (!fmt_obj || fmt_obj->is_null()) return true;
  if (!fmt_obj->is_object()) {
    out_err = "response_format / text.format must be a JSON object";
    return false;
  }
  const std::string ftype =
      fmt_obj->find("type") ? lower_ascii(fmt_obj->find("type")->as_string_or("text")) : "text";
  if (ftype.empty() || ftype == "text") return true;

  if (ftype == "json_object") {
    out_json_mode = true;
    out_instruction =
        "IMPORTANT OUTPUT FORMAT REQUIREMENT: You MUST respond with a single valid JSON object ONLY. "
        "Start your final response directly with '{' and end with '}'. "
        "Do NOT wrap the JSON in markdown code fences (```) and do NOT include any prose or commentary outside the JSON object.";
    return true;
  }

  if (ftype == "json_schema") {
    const JsonValue* schema_holder = fmt_obj;
    if (const auto* nested = fmt_obj->find("json_schema"); nested && nested->is_object()) {
      schema_holder = nested;
    }
    const JsonValue* schema = schema_holder->find("schema");
    if (!schema || !schema->is_object()) {
      out_err = "json_schema response format requires a 'schema' object";
      return false;
    }
    const std::string name =
        schema_holder->find("name") ? schema_holder->find("name")->as_string_or("response") : "response";
    const std::string desc =
        schema_holder->find("description") ? schema_holder->find("description")->as_string_or("") : "";
    out_json_mode = true;
    std::ostringstream oss;
    oss << "IMPORTANT OUTPUT FORMAT REQUIREMENT: You MUST respond with a single valid JSON value strictly conforming to the JSON Schema below. "
        << "Output raw JSON ONLY — do NOT wrap it in markdown code fences (```) and do NOT output any text before or after the JSON.\n"
        << "Schema name: " << name << "\n";
    if (!desc.empty()) oss << "Schema description: " << desc << "\n";
    oss << "JSON Schema:\n" << schema->dump();
    out_instruction = oss.str();
    return true;
  }

  out_err = "Unsupported response_format type: " + ftype;
  return false;
}

std::string strip_json_code_fence_if_valid(const std::string& raw) {
  size_t b = 0;
  while (b < raw.size() && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  size_t e = raw.size();
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string trimmed = raw.substr(b, e - b);
  if (trimmed.size() < 7 || trimmed.rfind("```", 0) != 0) return raw;
  const size_t first_nl = trimmed.find('\n');
  if (first_nl == std::string::npos) return raw;
  const size_t close_fence = trimmed.rfind("```");
  if (close_fence == std::string::npos || close_fence <= first_nl) return raw;
  std::string inner = trimmed.substr(first_nl + 1, close_fence - first_nl - 1);
  size_t ib = 0;
  while (ib < inner.size() && std::isspace(static_cast<unsigned char>(inner[ib]))) ++ib;
  size_t ie = inner.size();
  while (ie > ib && std::isspace(static_cast<unsigned char>(inner[ie - 1]))) --ie;
  inner = inner.substr(ib, ie - ib);
  JsonValue chk;
  std::string perr;
  if (!inner.empty() && parse_json(inner, chk, perr)) {
    return inner;
  }
  return raw;
}

bool parse_and_validate_sampling(const JsonValue& body,
                                 float def_temp,
                                 float def_top_p,
                                 kernels::ops::SamplingParams& out_sampling,
                                 std::string& out_err) {
  out_sampling.temperature = def_temp;
  out_sampling.top_p = def_top_p;
  out_sampling.top_k = 20;

  if (const auto* tv = body.find("temperature"); tv && !tv->is_null()) {
    if (!tv->is_number()) {
      out_err = "'temperature' must be a number in [0.0, 2.0]";
      return false;
    }
    const double t = tv->as_double(-1.0);
    if (!std::isfinite(t) || t < 0.0 || t > 2.0) {
      out_err = "'temperature' must be between 0.0 and 2.0";
      return false;
    }
    out_sampling.temperature = static_cast<float>(t);
  }
  if (const auto* pv = body.find("top_p"); pv && !pv->is_null()) {
    if (!pv->is_number()) {
      out_err = "'top_p' must be a number in (0.0, 1.0]";
      return false;
    }
    const double p = pv->as_double(-1.0);
    if (!std::isfinite(p) || p <= 0.0 || p > 1.0) {
      out_err = "'top_p' must be > 0.0 and <= 1.0";
      return false;
    }
    out_sampling.top_p = static_cast<float>(p);
  }
  if (const auto* kv = body.find("top_k"); kv && !kv->is_null()) {
    if (!kv->is_number() || kv->as_int(-1) < 0) {
      out_err = "'top_k' must be a non-negative integer";
      return false;
    }
    out_sampling.top_k = static_cast<int32_t>(std::min<int64_t>(kv->as_int(20), 65536));
  }
  return true;
}

bool parse_optional_mtp_steps(const JsonValue& body,
                              int32_t& out_override,
                              std::string& out_err) {
  out_override = -1;
  const auto* ms = body.find("mtp_steps");
  if (!ms || ms->is_null()) return true;
  if (!ms->is_number() || ms->as_int(-1) < 0) {
    out_err = "'mtp_steps' must be a non-negative integer";
    return false;
  }
  out_override = static_cast<int32_t>(std::clamp<int64_t>(ms->as_int(-1), 0, 8));
  return true;
}

void append_unique_citations(std::vector<WebSearchResult>& dst,
                             const std::vector<WebSearchResult>& src) {
  std::unordered_set<std::string> seen;
  for (const auto& c : dst) seen.insert(c.url);
  for (const auto& c : src) {
    if (c.url.empty() || dst.size() >= 12) break;
    if (seen.insert(c.url).second) {
      dst.push_back(c);
    }
  }
}

void execute_builtin_web_tool(const host::ParsedToolCall& tc,
                              const std::string& fetch_tool_name,
                              std::vector<WebSearchResult>& all_citations,
                              std::string& out_query_display,
                              std::string& out_tool_text,
                              std::string& out_error,
                              const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
  out_query_display.clear();
  out_tool_text.clear();
  out_error.clear();

  JsonValue args;
  std::string perr;
  parse_json(tc.arguments_json, args, perr);

  if (tc.name == fetch_tool_name) {
    std::string url =
        (args.is_object() && args.find("url")) ? args.find("url")->as_string_or("") : "";
    out_query_display = url;
    const auto fr = web_fetch(url, cancel_flag);
    if (!fr.error.empty()) {
      out_error = fr.error;
      out_tool_text = "web_fetch error for " + url + ": " + fr.error;
      return;
    }
    WebSearchResult cit;
    cit.url = fr.url;
    cit.title = fr.title.empty() ? fr.url : fr.title;
    cit.snippet = utf8_truncate_safe(fr.text, 240);
    cit.source = "web_fetch";
    append_unique_citations(all_citations, {cit});
    out_tool_text = "Fetched URL: " + fr.url +
                    (fr.title.empty() ? "" : ("\nTitle: " + fr.title)) + "\nContent:\n" + fr.text;
    return;
  }

  std::string query;
  if (args.is_object()) {
    if (const auto* q = args.find("query")) query = q->as_string_or("");
    else if (const auto* q2 = args.find("q")) query = q2->as_string_or("");
  }
  out_query_display = query;
  const auto sr = web_search(query, 6, cancel_flag);
  if (sr.results.empty()) {
    out_error = sr.error.empty() ? "No search results found" : sr.error;
    out_tool_text = "Web search for \"" + query + "\" returned no results (" + out_error + ").";
    return;
  }
  append_unique_citations(all_citations, sr.results);
  std::ostringstream oss;
  oss << "Web search results for \"" << sr.query << "\" (provider=" << sr.provider << "):\n";
  for (size_t i = 0; i < sr.results.size(); ++i) {
    const auto& r = sr.results[i];
    oss << "[" << (i + 1) << "] " << r.title << "\nURL: " << r.url << "\n";
    if (!r.snippet.empty()) oss << "Snippet: " << r.snippet << "\n";
  }
  out_tool_text = oss.str();
}

void build_chat_annotations_and_citations(const std::vector<WebSearchResult>& cits,
                                          JsonValue& out_annotations,
                                          JsonValue& out_citations) {
  out_annotations = JsonValue::array();
  out_citations = JsonValue::array();
  for (const auto& c : cits) {
    JsonValue uc = JsonValue::object();
    uc["url"] = c.url;
    uc["title"] = c.title;
    uc["snippet"] = c.snippet;

    JsonValue ann = JsonValue::object();
    ann["type"] = "url_citation";
    ann["url_citation"] = uc;
    out_annotations.push_back(std::move(ann));
    out_citations.push_back(std::move(uc));
  }
}

JsonValue build_responses_url_annotations(const std::vector<WebSearchResult>& cits) {
  JsonValue anns = JsonValue::array();
  for (const auto& c : cits) {
    JsonValue ann = JsonValue::object();
    ann["type"] = "url_citation";
    ann["url"] = c.url;
    ann["title"] = c.title;
    ann["start_index"] = 0;
    ann["end_index"] = 0;
    anns.push_back(std::move(ann));
  }
  return anns;
}

struct ServerContext {
  RuntimeConfig cfg;
  bool verbose_log = false;
  runtime::ModelRunner* runner = nullptr;
  host::TelemetryCollector* telemetry = nullptr;
  host::Qwen4Tokenizer tokenizer;
  PinnedHostPool preproc_pool;
  host::VisionPreprocessor vision_preproc;
  std::string webui_dir;

  void log_diag(const char* tag, const std::string& msg, bool force = false) const {
    if (!force && !verbose_log) return;
    ait::log_diag_line(tag, msg);
  }

  std::mutex preproc_mu;
  // Per-item CPU Vision Preprocessing LRU Cache (max 64 items / 256 MiB):
  // Multi-turn screenshot chats skip redundant JPEG/PNG/FFmpeg decode + resize + patchify completely!
  struct PreprocCacheKey {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    uint64_t byte_len = 0;
    uint8_t kind = 0;
    uint32_t fps_bits = 0;
    int32_t max_frames = 0;
    bool operator==(const PreprocCacheKey& o) const {
      return h1 == o.h1 && h2 == o.h2 && byte_len == o.byte_len && kind == o.kind &&
             fps_bits == o.fps_bits && max_frames == o.max_frames;
    }
  };
  struct PreprocCacheKeyHash {
    size_t operator()(const PreprocCacheKey& k) const {
      return static_cast<size_t>(k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ULL) ^ k.byte_len);
    }
  };
  struct PreprocCacheEntry {
    PreprocCacheKey key;
    std::vector<std::array<int32_t, 3>> grids;
    std::vector<std::string> tile_labels;
    std::vector<double> video_pair_timestamps;
    std::vector<uint16_t> patches_bf16;
  };
  std::list<PreprocCacheEntry> preproc_lru;
  std::unordered_map<PreprocCacheKey, std::list<PreprocCacheEntry>::iterator, PreprocCacheKeyHash>
      preproc_map;
  size_t preproc_cache_bytes = 0;
  static constexpr size_t kMaxPreprocCacheEntries = 64;
  static constexpr size_t kMaxPreprocCacheBytes = 512ULL * 1024 * 1024;

  static PreprocCacheKey make_preproc_key(const host::MediaInput& mi) {
    PreprocCacheKey k{};
    k.byte_len = mi.raw_bytes.size();
    k.kind = static_cast<uint8_t>(mi.kind);
    std::memcpy(&k.fps_bits, &mi.video_fps, sizeof(uint32_t));
    k.max_frames = mi.max_frames;
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    const uint8_t* p = mi.raw_bytes.data();
    const size_t n = mi.raw_bytes.size();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      uint64_t w = 0;
      std::memcpy(&w, p + i, 8);
      h1 = (h1 ^ w) * 1099511628211ULL;
      h2 = ((h2 << 7) | (h2 >> 57)) ^ (w * 0xbf58476d1ce4e5b9ULL);
    }
    for (; i < n; ++i) {
      h1 = (h1 ^ p[i]) * 1099511628211ULL;
      h2 = (h2 * 31ULL) ^ p[i];
    }
    k.h1 = h1;
    k.h2 = h2;
    return k;
  }

  std::mutex bench_mu;
  std::unordered_map<std::string, BenchmarkResult> benchmarks;
  std::string active_bench_id;
  std::atomic<uint64_t> req_seq{1};
  std::atomic<int32_t> active_bench_jobs{0};
  std::atomic<int32_t> active_sse_streams{0};
  static constexpr int32_t kMaxTelemetrySseClients = 64;

  void enrich_running_benchmark_progress(BenchmarkResult& bcopy) const {
    if (bcopy.status != "running" || !runner) return;
    const auto slots = runner->active_slots_snapshot();
    for (const auto& s : slots) {
      if (s.request_id != bcopy.run_id) continue;
      double pct = bcopy.progress_pct;
      if (s.phase == "queued") {
        pct = std::max(pct, 2.0);
      } else if (s.phase == "prefilling") {
        const double pf =
            (s.prompt_tokens > 0)
                ? std::clamp(static_cast<double>(s.prefill_pos) / static_cast<double>(s.prompt_tokens),
                             0.0, 1.0)
                : 0.0;
        pct = (bcopy.type == "prefill") ? (5.0 + 85.0 * pf) : (5.0 + 45.0 * pf);
      } else if (s.phase == "decoding") {
        const double df =
            (s.max_new_tokens > 0)
                ? std::clamp(
                      static_cast<double>(s.generated_tokens) / static_cast<double>(s.max_new_tokens),
                      0.0, 1.0)
                : 0.0;
        pct = (bcopy.type == "prefill") ? (90.0 + 8.0 * df) : (50.0 + 48.0 * df);
      }
      bcopy.progress_pct = std::clamp(pct, 0.0, 99.0);
      break;
    }
  }

  // Shared single-pass multimodal preprocessing on HTTP worker thread with per-item LRU cache!
  // Releases `preproc_mu` during CPU decode/resize/patchify so concurrent uploads run in parallel.
  Status preprocess_media_once(int cfd,
                               runtime::GenerationRequest& greq,
                               host::VisionExpansionInfo& vexp) {
    vexp = host::VisionExpansionInfo{};
    vexp.spatial_merge_size = runner->model_config().vision.spatial_merge_size;
    if (greq.media_inputs.empty()) return Status::ok();
    if (!cfg.enable_vision) {
      return Status::error("Multimodal vision input is disabled on this server (--no-vision)");
    }

    const int32_t merge_area = vexp.spatial_merge_size * vexp.spatial_merge_size;
    const auto t0 = std::chrono::steady_clock::now();

    greq.precomputed_patches_bf16.clear();
    greq.precomputed_grid_thw.clear();
    greq.precomputed_cu_seqlens.clear();
    greq.precomputed_cu_seqlens.push_back(0);
    greq.precomputed_max_seqlen = 0;
    greq.precomputed_total_vis_tokens = 0;

    int32_t running_patches = 0;
    int32_t lru_hits = 0;
    std::vector<host::MediaInput> expanded_media_inputs;
    expanded_media_inputs.reserve(greq.media_inputs.size());

    for (const auto& item : greq.media_inputs) {
      if (g_shutdown_requested.load() || (cfd >= 0 && is_client_socket_disconnected(cfd))) {
        log_diag("ait-cancel", "id=" + greq.request_id + " client disconnected before vision decode",
                 true);
        return Status::error("cancelled");
      }

      const bool is_vid = (item.kind == host::MediaInput::Kind::VideoBytes ||
                           item.kind == host::MediaInput::Kind::VideoFile);
      const PreprocCacheKey key = make_preproc_key(item);

      std::vector<std::array<int32_t, 3>> grids;
      std::vector<std::string> tile_labels;
      std::vector<double> pair_ts;
      std::vector<uint16_t> patches;
      bool hit = false;

      if (!item.raw_bytes.empty()) {
        std::lock_guard<std::mutex> lock(preproc_mu);
        auto it = preproc_map.find(key);
        if (it != preproc_map.end()) {
          preproc_lru.splice(preproc_lru.begin(), preproc_lru, it->second);
          grids = it->second->grids;
          tile_labels = it->second->tile_labels;
          pair_ts = it->second->video_pair_timestamps;
          patches = it->second->patches_bf16;
          hit = true;
          ++lru_hits;
        }
      }

      if (!hit) {
        if (g_shutdown_requested.load() || (cfd >= 0 && is_client_socket_disconnected(cfd))) {
          log_diag("ait-cancel",
                   "id=" + greq.request_id + " client disconnected before vision decode", true);
          return Status::error("cancelled");
        }
        // Run CPU decode/resize/patchify completely unlocked using a thread-local preprocessor
        // and temporary pool so concurrent multimodal requests NEVER serialize on preproc_mu!
        PinnedHostPool local_pool;
        host::VisionPreprocessor local_preproc;
        local_preproc.init(runner->model_config().vision, local_pool);
        host::PreparedVisionBatch one;
        Status vst = local_preproc.preprocess({item}, one);
        if (!vst) {
          log_diag("ait-vision",
                   "vision_preproc rejected id=" + greq.request_id + ": " + vst.message);
          return vst;
        }
        for (size_t gi = 0; gi + 2 < one.grid_thw.size(); gi += 3) {
          grids.push_back({one.grid_thw[gi], one.grid_thw[gi + 1], one.grid_thw[gi + 2]});
        }
        tile_labels = one.tile_labels;
        if (!one.video_pair_timestamps.empty()) {
          pair_ts = one.video_pair_timestamps[0];
        }
        if (!one.patches_bf16.empty()) {
          const size_t n_u16 = one.patches_bf16.nbytes() / sizeof(uint16_t);
          patches.resize(n_u16);
          std::memcpy(patches.data(), one.patches_bf16.data, one.patches_bf16.nbytes());
        }
        const size_t eb = patches.size() * sizeof(uint16_t);
        if (!item.raw_bytes.empty() && eb > 0 && eb <= kMaxPreprocCacheBytes) {
          std::lock_guard<std::mutex> lock(preproc_mu);
          auto existing = preproc_map.find(key);
          if (existing != preproc_map.end()) {
            preproc_lru.splice(preproc_lru.begin(), preproc_lru, existing->second);
          } else {
            while ((preproc_lru.size() >= kMaxPreprocCacheEntries ||
                    preproc_cache_bytes + eb > kMaxPreprocCacheBytes) &&
                   !preproc_lru.empty()) {
              const auto& bk = preproc_lru.back();
              preproc_cache_bytes -= bk.patches_bf16.size() * sizeof(uint16_t);
              preproc_map.erase(bk.key);
              preproc_lru.pop_back();
            }
            preproc_lru.push_front(PreprocCacheEntry{key, grids, tile_labels, pair_ts, patches});
            preproc_map[key] = preproc_lru.begin();
            preproc_cache_bytes += eb;
          }
        }
      }

      if (grids.empty()) continue;
      greq.precomputed_patches_bf16.insert(greq.precomputed_patches_bf16.end(), patches.begin(),
                                           patches.end());

      for (size_t ti = 0; ti < grids.size(); ++ti) {
        const auto& g = grids[ti];
        greq.precomputed_grid_thw.push_back(g[0]);
        greq.precomputed_grid_thw.push_back(g[1]);
        greq.precomputed_grid_thw.push_back(g[2]);
        const int32_t frame_seqlen = g[1] * g[2];
        for (int32_t t = 0; t < g[0]; ++t) {
          running_patches += frame_seqlen;
          greq.precomputed_cu_seqlens.push_back(running_patches);
        }
        if (frame_seqlen > greq.precomputed_max_seqlen) greq.precomputed_max_seqlen = frame_seqlen;
        greq.precomputed_total_vis_tokens += (g[0] * g[1] * g[2]) / merge_area;

        if (grids.size() == 1) {
          expanded_media_inputs.push_back(item);
        } else {
          // Deterministic per-tile fingerprint keeps ModelRunner Vision LRU & Radix hashing 1:1!
          host::MediaInput tile_mi;
          tile_mi.kind = host::MediaInput::Kind::ImageBytes;
          tile_mi.path_or_mime = "image/x-ait-tile";
          tile_mi.raw_bytes.resize(32);
          uint64_t sig[4] = {key.h1, key.h2, static_cast<uint64_t>(key.byte_len),
                             static_cast<uint64_t>(ti) | (static_cast<uint64_t>(grids.size()) << 32)};
          std::memcpy(tile_mi.raw_bytes.data(), sig, sizeof(sig));
          expanded_media_inputs.push_back(std::move(tile_mi));
        }
      }

      if (is_vid) {
        const auto& g = grids[0];
        vexp.video_grids.push_back(g);
        if (static_cast<int32_t>(pair_ts.size()) >= g[0]) {
          vexp.video_timestamps.push_back(std::move(pair_ts));
        } else {
          std::vector<double> ts;
          const double fps = std::max(0.1, static_cast<double>(item.video_fps));
          for (int32_t f = 0; f < g[0]; ++f) {
            ts.push_back((static_cast<double>(2 * f) + 0.5) / fps);
          }
          vexp.video_timestamps.push_back(std::move(ts));
        }
      } else {
        vexp.image_tile_counts.push_back(static_cast<int32_t>(grids.size()));
        for (size_t ti = 0; ti < grids.size(); ++ti) {
          vexp.image_grids.push_back(grids[ti]);
          vexp.image_tile_labels.push_back(ti < tile_labels.size() ? tile_labels[ti] : "");
        }
      }
    }
    greq.media_inputs = std::move(expanded_media_inputs);
    greq.precomputed_preproc_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    {
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(2)
          << "id=" << greq.request_id << " items=" << greq.media_inputs.size()
          << " preproc_lru_hits=" << lru_hits << " patches=" << running_patches
          << " vis_toks=" << greq.precomputed_total_vis_tokens
          << " preproc_ms=" << greq.precomputed_preproc_ms;
      log_diag("ait-vision", oss.str());
    }
    return Status::ok();
  }

  void wire_client_cancel_and_keepalive(
      int cfd,
      bool stream,
      runtime::GenerationRequest& greq,
      std::shared_ptr<std::atomic<bool>>& client_ok_ptr,
      std::shared_ptr<std::chrono::steady_clock::time_point>& last_write_ptr,
      bool chunked = false) {
    greq.cancel_flag = std::make_shared<std::atomic<bool>>(false);
    greq.cancel_check = [this, cfd, stream, req_id = greq.request_id,
                         cancel_flag = greq.cancel_flag, client_ok_ptr,
                         last_write_ptr, chunked]() -> bool {
      if (g_shutdown_requested.load() || cancel_flag->load(std::memory_order_relaxed)) return true;
      if (client_ok_ptr && !client_ok_ptr->load(std::memory_order_relaxed)) return true;
      if (is_client_socket_disconnected(cfd)) {
        if (client_ok_ptr) client_ok_ptr->store(false, std::memory_order_relaxed);
        cancel_flag->store(true, std::memory_order_relaxed);
        log_diag("ait-cancel", "id=" + req_id + " client TCP disconnect detected", true);
        return true;
      }
      // Emit SSE keepalive comments every ~2.5s during long Prefills or buffered tool calls
      // so strict proxies / Codex CLI / DeepSeek Harness never hit idle read timeout (Strata #7132)!
      if (stream && last_write_ptr && client_ok_ptr &&
          client_ok_ptr->load(std::memory_order_relaxed)) {
        const auto now = std::chrono::steady_clock::now();
        if (now - *last_write_ptr >= std::chrono::milliseconds(2500)) {
          if (!send_event(cfd, ": keepalive\n\n", chunked)) {
            client_ok_ptr->store(false, std::memory_order_relaxed);
            cancel_flag->store(true, std::memory_order_relaxed);
            log_diag("ait-cancel", "id=" + req_id + " SSE keepalive write failed", true);
            return true;
          }
          *last_write_ptr = now;
        }
      }
      return false;
    };
  }

  void serve_telemetry_sse(int cfd, std::string query_str) {
    struct SseGuard {
      ServerContext* self;
      int sock;
      ~SseGuard() {
        ::close(sock);
        self->active_sse_streams.fetch_sub(1, std::memory_order_relaxed);
      }
    } guard{this, cfd};

    if (!send_sse_headers(cfd)) return;
    uint32_t interval_ms = cfg.telemetry_interval_ms;
    const std::string q_int = query_param(query_str, "interval_ms");
    if (!q_int.empty()) {
      interval_ms =
          std::clamp<uint32_t>(static_cast<uint32_t>(std::atoi(q_int.c_str())), 100, 5000);
    }
    while (!g_shutdown_requested.load()) {
      const std::string data = host::telemetry_snapshot_enriched_json(*telemetry).dump();
      const std::string frame = "event: telemetry\ndata: " + data + "\n\n";
      if (!send_str(cfd, frame)) break;

      BenchmarkResult bcopy;
      bool has_active_bench = false;
      {
        std::lock_guard<std::mutex> lock(bench_mu);
        if (!active_bench_id.empty()) {
          auto it = benchmarks.find(active_bench_id);
          if (it != benchmarks.end()) {
            bcopy = it->second;
            has_active_bench = true;
          }
        }
      }
      if (has_active_bench) {
        enrich_running_benchmark_progress(bcopy);
        const std::string bframe =
            "event: benchmark\ndata: " + benchmark_result_to_json_string(bcopy) + "\n\n";
        if (!send_str(cfd, bframe)) break;
      }
      uint32_t slept = 0;
      while (slept < interval_ms && !g_shutdown_requested.load()) {
        if (is_client_socket_disconnected(cfd)) return;
        const uint32_t step = std::min<uint32_t>(25U, interval_ms - slept);
        std::this_thread::sleep_for(std::chrono::milliseconds(step));
        slept += step;
      }
    }
  }

  static std::string allowed_methods_for_known_route(const std::string& path) {
    if (path == "/health" || path == "/api/telemetry" || path == "/api/telemetry/stream" ||
        path == "/v1/telemetry" || path == "/v1/telemetry/stream" ||
        path == "/api/requests" || path == "/api/web-search" || path == "/v1/models" ||
        path.rfind("/api/benchmark/", 0) == 0) {
      return "GET, OPTIONS";
    }
    if (path == "/api/requests/cancel-all" || path == "/api/benchmark" ||
        path == "/api/config/profile" || path == "/v1/control/switch" ||
        path == "/api/config/optimizations" || path == "/v1/control/optimizations" ||
        path == "/v1/chat/completions" || path == "/v1/responses" || path == "/v1/messages") {
      return "POST, OPTIONS";
    }
    return "";
  }

  bool handle_inference_request(int cfd, const HttpRequest& req) {
    bool complete = false;
    if (req.path == "/v1/chat/completions") {
      handle_chat_completions(cfd, req, complete);
    } else if (req.path == "/v1/responses") {
      handle_responses_api(cfd, req);
    } else if (req.path == "/v1/messages") {
      handle_anthropic_messages(cfd, req);
    } else {
      send_error_json(cfd, 404, "Endpoint not found: " + req.path);
    }
    return complete && req.keep_alive;
  }

  void handle_client(int cfd, const std::function<void(int, HttpRequest&&)>& enqueue_inference) {
    HttpRequest req;
    int read_err = 0;
    if (!read_http_request(cfd, req, read_err)) {
      if (read_err == 413) {
        send_error_json(cfd, 413, "Request payload exceeds maximum 128 MiB limit");
      } else if (read_err == 415) {
        send_error_json(cfd, 415, "Unsupported Content-Encoding (expected identity, gzip, or deflate)");
      } else if (read_err == 400) {
        send_error_json(cfd, 400, "Malformed HTTP request body");
      }
      ::close(cfd);
      return;
    }

    if (req.method == "OPTIONS") {
      std::string allow_hdrs;
      if (auto it = req.headers.find("access-control-request-headers"); it != req.headers.end()) {
        allow_hdrs = it->second;
      }
      send_http_response(cfd, 204, "", "", allow_hdrs);
      ::close(cfd);
      return;
    }

    // 1. GET /health
    if (req.method == "GET" && req.path == "/health") {
      const auto snap = telemetry->snapshot();
      JsonValue j = JsonValue::object();
      j["status"] = "ok";
      j["model"] = snap.engine.model_id;
      j["profile"] = snap.engine.profile;
      j["ready"] = runner->is_ready();
      j["max_batch_size"] = snap.engine.max_batch_size;
      j["active_batch_size"] = snap.engine.active_batch_size;
      j["active_requests"] = snap.engine.active_requests;
      j["queued_requests"] = snap.engine.queued_requests;
      j["uptime_sec"] = snap.engine.uptime_sec;
      send_json(cfd, 200, j);
      ::close(cfd);
      return;
    }

    // 2. GET /api/telemetry (and /v1/telemetry alias)
    if (req.method == "GET" && (req.path == "/api/telemetry" || req.path == "/v1/telemetry")) {
      send_json(cfd, 200, host::telemetry_snapshot_enriched_json(*telemetry));
      ::close(cfd);
      return;
    }

    // 2b. GET /api/requests (Per-slot & queue live visibility)
    if (req.method == "GET" && req.path == "/api/requests") {
      const auto snap = telemetry->snapshot();
      const auto slots = runner->active_slots_snapshot();
      JsonValue j = JsonValue::object();
      j["active_requests"] = snap.engine.active_requests;
      j["queued_requests"] = snap.engine.queued_requests;
      j["max_batch_size"] = snap.engine.max_batch_size;
      JsonValue arr = JsonValue::array();
      for (const auto& s : slots) {
        JsonValue item = JsonValue::object();
        item["slot_id"] = s.slot_id;
        item["request_id"] = s.request_id;
        item["phase"] = s.phase;
        item["prompt_tokens"] = s.prompt_tokens;
        item["prefill_pos"] = s.prefill_pos;
        item["generated_tokens"] = s.generated_tokens;
        item["max_new_tokens"] = s.max_new_tokens;
        item["elapsed_ms"] = s.elapsed_ms;
        item["stream"] = s.stream;
        arr.push_back(std::move(item));
      }
      j["requests"] = std::move(arr);
      send_json(cfd, 200, j);
      ::close(cfd);
      return;
    }

    // 2c. POST /api/requests/cancel-all (Emergency immediate cancellation of all active + queued slots)
    if (req.method == "POST" && req.path == "/api/requests/cancel-all") {
      const auto res = runner->cancel_all_requests();
      JsonValue j = JsonValue::object();
      j["status"] = "ok";
      j["cancelled_active"] = res.cancelled_active;
      j["cancelled_queued"] = res.cancelled_queued;
      j["cancelled_total"] = res.cancelled_active + res.cancelled_queued;
      j["active_requests"] = res.active_requests_after;
      j["queued_requests"] = res.queued_requests_after;
      send_json(cfd, 200, j);
      ::close(cfd);
      return;
    }

    // 3. GET /api/telemetry/stream (and /v1/telemetry/stream alias; dedicated detached thread)
    if (req.method == "GET" &&
        (req.path == "/api/telemetry/stream" || req.path == "/v1/telemetry/stream")) {
      int32_t cur_sse = active_sse_streams.load(std::memory_order_relaxed);
      while (cur_sse < kMaxTelemetrySseClients &&
             !active_sse_streams.compare_exchange_weak(cur_sse, cur_sse + 1,
                                                       std::memory_order_relaxed)) {
      }
      if (cur_sse >= kMaxTelemetrySseClients) {
        send_error_json(cfd, 503, "Too many concurrent telemetry SSE subscribers");
        ::close(cfd);
        return;
      }
      std::string q = std::move(req.query);
      std::thread([this, cfd, q = std::move(q)]() mutable {
        serve_telemetry_sse(cfd, std::move(q));
      }).detach();
      return;
    }

    // 4. POST /api/benchmark
    if (req.method == "POST" && req.path == "/api/benchmark") {
      JsonValue body;
      std::string perr;
      if (!req.body.empty() && (!parse_json(req.body, body, perr) || !body.is_object())) {
        send_error_json(cfd, 400, "Invalid JSON body: " + perr);
        ::close(cfd);
        return;
      }

      BenchmarkRequest breq;
      breq.mtp_steps = runner->runtime_config().mtp_steps;
      if (body.is_object()) {
        if (const auto* v = body.find("type")) breq.type = v->as_string_or("decode");
        if (const auto* v = body.find("prompt_len"))
          breq.prompt_len = static_cast<uint32_t>(v->as_uint(2048));
        if (const auto* v = body.find("gen_len"))
          breq.gen_len = static_cast<uint32_t>(v->as_uint(256));
        if (const auto* v = body.find("profile")) breq.profile = v->as_string_or("");
        if (const auto* v = body.find("mtp_steps"))
          breq.mtp_steps = static_cast<uint32_t>(v->as_uint(breq.mtp_steps));
      }

      const auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::system_clock::now().time_since_epoch())
                             .count();
      const std::string run_id =
          "bench-" + std::to_string(now_s) + "-" + std::to_string(req_seq.fetch_add(1));

      BenchmarkResult init_res;
      init_res.run_id = run_id;
      init_res.type = breq.type;
      init_res.status = "running";
      init_res.profile = breq.profile.empty() ? profile_name(runner->runtime_config().profile)
                                              : breq.profile;
      init_res.prompt_len = breq.prompt_len;
      init_res.gen_len = breq.gen_len;
      {
        std::lock_guard<std::mutex> lock(bench_mu);
        benchmarks[run_id] = init_res;
        active_bench_id = run_id;
      }

      active_bench_jobs.fetch_add(1);
      std::thread([this, run_id, breq]() {
        BenchmarkResult res;
        res.run_id = run_id;
        runner->run_benchmark(breq, res);
        {
          std::lock_guard<std::mutex> lock(bench_mu);
          benchmarks[run_id] = std::move(res);
        }
        active_bench_jobs.fetch_sub(1);
      }).detach();

      JsonValue ack = JsonValue::object();
      ack["run_id"] = run_id;
      ack["status"] = "running";
      send_json(cfd, 202, ack);
      ::close(cfd);
      return;
    }

    // 5. GET /api/benchmark/{run_id}
    if (req.method == "GET" && req.path.rfind("/api/benchmark/", 0) == 0) {
      const std::string run_id = req.path.substr(std::strlen("/api/benchmark/"));
      BenchmarkResult bcopy;
      bool found = false;
      {
        std::lock_guard<std::mutex> lock(bench_mu);
        auto it = benchmarks.find(run_id);
        if (it != benchmarks.end()) {
          bcopy = it->second;
          found = true;
        }
      }
      if (!found) {
        send_error_json(cfd, 404, "Benchmark run_id not found: " + run_id);
      } else {
        enrich_running_benchmark_progress(bcopy);
        send_json(cfd, 200, benchmark_result_to_json(bcopy));
      }
      ::close(cfd);
      return;
    }

    // 6. POST /api/config/profile (and /v1/control/switch alias)
    if (req.method == "POST" &&
        (req.path == "/api/config/profile" || req.path == "/v1/control/switch")) {
      JsonValue body;
      std::string perr;
      if (!parse_json(req.body, body, perr) || !body.is_object()) {
        send_error_json(cfd, 400, "Invalid JSON body: " + perr);
        ::close(cfd);
        return;
      }
      const auto& cur = runner->runtime_config();
      Profile np = cur.profile;
      KvMode nkv = cur.kv_mode;
      EngramMode neng = cur.engram_mode;
      uint32_t nmtp = cur.mtp_steps;

      if (const auto* v = body.find("profile"); v && v->is_string()) {
        if (!parse_profile(v->as_string(), np)) {
          send_error_json(cfd, 400, "Invalid profile (expected speed|fidelity)");
          ::close(cfd);
          return;
        }
        if (!body.contains("kv_mode")) {
          nkv = (np == Profile::Speed) ? KvMode::Fp4Vram : KvMode::Fp8Tiered;
        }
      }
      if (const auto* v = body.find("kv_mode"); v && v->is_string()) {
        if (!parse_kv_mode(v->as_string(), nkv)) {
          send_error_json(cfd, 400, "Invalid kv_mode");
          ::close(cfd);
          return;
        }
      }
      if (const auto* v = body.find("engram_mode"); v && v->is_string()) {
        if (!parse_engram_mode(v->as_string(), neng)) {
          send_error_json(cfd, 400, "Invalid engram_mode");
          ::close(cfd);
          return;
        }
      }
      if (const auto* v = body.find("mtp_steps"); v && v->is_number()) {
        nmtp = std::min<uint32_t>(static_cast<uint32_t>(v->as_uint(nmtp)), 4U);
      }

      double reload_ms = 0.0;
      Status st = runner->switch_profile(np, nkv, neng, nmtp, reload_ms);
      if (!st) {
        send_error_json(cfd, 400, st.message);
        ::close(cfd);
        return;
      }

      JsonValue resp = JsonValue::object();
      resp["status"] = "ok";
      resp["profile"] = profile_name(np);
      resp["kv_mode"] = kv_mode_name(nkv);
      resp["engram_mode"] = engram_mode_name(neng);
      resp["mtp_steps"] = nmtp;
      resp["reload_ms"] = reload_ms;
      send_json(cfd, 200, resp);
      ::close(cfd);
      return;
    }

    // 6a. POST /v1/control/optimizations (and /api/config/optimizations alias): zero-reload toggles
    if (req.method == "POST" &&
        (req.path == "/v1/control/optimizations" || req.path == "/api/config/optimizations")) {
      JsonValue body;
      std::string perr;
      if (!parse_json(req.body, body, perr) || !body.is_object()) {
        send_error_json(cfd, 400, "Invalid JSON body: " + perr);
        ::close(cfd);
        return;
      }
      runtime::RuntimeOptimizationPatch patch;
      auto parse_bool_field = [&](const char* key, bool& has_flag, bool& out_val) -> bool {
        const auto* v = body.find(key);
        if (!v) return true;
        if (!v->is_bool()) {
          send_error_json(cfd, 400,
                          std::string("Invalid type for '") + key + "' (expected boolean)");
          return false;
        }
        has_flag = true;
        out_val = v->as_bool();
        return true;
      };
      if (!parse_bool_field("frspec_enabled", patch.set_frspec_enabled, patch.frspec_enabled) ||
          !parse_bool_field("suffix_spec", patch.set_suffix_spec, patch.suffix_spec) ||
          !parse_bool_field("suffix_burst", patch.set_suffix_burst, patch.suffix_burst) ||
          !parse_bool_field("int8_prefill", patch.set_int8_prefill, patch.int8_prefill) ||
          !parse_bool_field("deltanet_fast_scan", patch.set_deltanet_fast_scan,
                            patch.deltanet_fast_scan)) {
        ::close(cfd);
        return;
      }

      EngineOptimizations updated;
      Status st = runner->update_optimizations(patch, updated);
      if (!st) {
        send_error_json(cfd, 400, st.message);
        ::close(cfd);
        return;
      }

      JsonValue resp = JsonValue::object();
      resp["ok"] = true;
      resp["status"] = "ok";
      resp["optimizations"] = optimizations_to_json(updated);
      send_json(cfd, 200, resp);
      ::close(cfd);
      return;
    }

    // 6b. GET /api/web-search?q=...&limit=... (Zero-config search diagnostics & E2E endpoint)
    if (req.method == "GET" && req.path == "/api/web-search") {
      const std::string q = url_decode(query_param(req.query, "q"));
      if (q.empty()) {
        send_error_json(cfd, 400, "Missing required query parameter 'q'");
        ::close(cfd);
        return;
      }
      int limit = 6;
      const std::string lim_s = query_param(req.query, "limit");
      if (!lim_s.empty()) limit = std::clamp(std::atoi(lim_s.c_str()), 1, 10);
      const auto sr = web_search(q, limit);
      JsonValue j = JsonValue::object();
      j["query"] = sr.query;
      j["provider"] = sr.provider;
      j["elapsed_ms"] = sr.elapsed_ms;
      j["count"] = static_cast<uint64_t>(sr.results.size());
      if (!sr.error.empty()) j["error"] = sr.error;
      JsonValue arr = JsonValue::array();
      for (const auto& r : sr.results) {
        JsonValue item = JsonValue::object();
        item["title"] = r.title;
        item["url"] = r.url;
        item["snippet"] = r.snippet;
        item["source"] = r.source;
        arr.push_back(std::move(item));
      }
      j["results"] = std::move(arr);
      send_json(cfd, 200, j);
      ::close(cfd);
      return;
    }

    // 7. GET /v1/models
    if (req.method == "GET" && req.path == "/v1/models") {
      JsonValue root = JsonValue::object();
      root["object"] = "list";
      JsonValue data = JsonValue::array();
      JsonValue m = JsonValue::object();
      m["id"] = runner->model_config().hf_repo_id;
      m["object"] = "model";
      m["owned_by"] = "another-inference-tool";
      m["max_model_len"] = runner->runtime_config().max_context;
      JsonValue caps = JsonValue::array();
      caps.push_back("text");
      caps.push_back("vision");
      caps.push_back("video");
      caps.push_back("reasoning");
      caps.push_back("tools");
      caps.push_back("web_search");
      m["capabilities"] = std::move(caps);
      data.push_back(std::move(m));
      root["data"] = std::move(data);
      send_json(cfd, 200, root);
      ::close(cfd);
      return;
    }

    // 8. Blocking inference endpoints -> hand off immediately to dedicated inference worker pool
    //    so 32+ concurrent generations NEVER starve /health, /api/telemetry, or /api/requests/cancel-all!
    if (req.method == "POST" &&
        (req.path == "/v1/chat/completions" || req.path == "/v1/responses" ||
         req.path == "/v1/messages")) {
      if (enqueue_inference) {
        enqueue_inference(cfd, std::move(req));
      } else {
        req.keep_alive = false;
        handle_inference_request(cfd, req);
        ::close(cfd);
      }
      return;
    }

    // 8d. Return HTTP 405 Method Not Allowed on wrong HTTP method for known API routes
    const std::string allowed = allowed_methods_for_known_route(req.path);
    if (!allowed.empty()) {
      send_error_json(cfd, 405,
                      "Method " + req.method + " not allowed for " + req.path + " (allowed: " +
                          allowed + ")",
                      "method_not_allowed", "Allow: " + allowed + "\r\n");
      ::close(cfd);
      return;
    }

    // 9. Static WebUI serving (web/dist or webui/dist) with SPA fallback
    if (req.method == "GET" && req.path.rfind("/api/", 0) != 0 && req.path.rfind("/v1/", 0) != 0) {
      if (serve_static_file(cfd, webui_dir, req.path)) {
        ::close(cfd);
        return;
      }
    }

    send_error_json(cfd, 404, "Endpoint not found: " + req.path);
    ::close(cfd);
  }

  // =========================================================================
  // POST /v1/chat/completions
  // =========================================================================
  void handle_chat_completions(int cfd, const HttpRequest& req, bool& complete) {
    JsonValue body;
    std::string perr;
    if (!parse_json(req.body, body, perr) || !body.is_object()) {
      send_error_json(cfd, 400, "Invalid JSON request body: " + perr);
      return;
    }

    const std::string requested_model =
        body.find("model") ? body.find("model")->as_string_or("") : "";
    if (!is_supported_model_name(requested_model, runner->model_config().hf_repo_id)) {
      send_error_json(cfd, 404, "Model not found: " + requested_model, "model_not_found");
      return;
    }

    const JsonValue* messages = body.find("messages");
    if (!messages || !messages->is_array() || messages->as_array().empty()) {
      send_error_json(cfd, 400, "Missing or empty 'messages' array");
      return;
    }

    ToolChoiceSpec tool_choice_spec;
    {
      std::string tc_err;
      if (!parse_openai_tool_choice(body, tool_choice_spec, tc_err)) {
        send_error_json(cfd, 400, tc_err);
        return;
      }
    }
    const bool tool_choice_none = (tool_choice_spec.mode == ToolChoiceSpec::Mode::None);
    const JsonValue* raw_tools = tool_choice_none ? nullptr : body.find("tools");

    std::string response_format_hint;
    bool json_mode_active = false;
    {
      std::string rf_err;
      if (!parse_response_format_instruction(body.find("response_format"), response_format_hint,
                                             json_mode_active, rf_err)) {
        send_error_json(cfd, 400, rf_err);
        return;
      }
    }

    int32_t mtp_override = -1;
    {
      std::string mtp_err;
      if (!parse_optional_mtp_steps(body, mtp_override, mtp_err)) {
        send_error_json(cfd, 400, mtp_err);
        return;
      }
    }

    // Opt-in server-side web search detection (100% zero impact when disabled!):
    //   - Qwen standard: "enable_search": true
    //   - OpenAI Chat Completions standard: "web_search_options": { ... }
    //   - OpenAI tools[] standard: {"type": "web_search"} / {"type": "web_search_preview"}
    bool web_search_enabled = false;
    if (!tool_choice_none) {
      if (const auto* es = body.find("enable_search"); es && es->is_bool() && es->as_bool()) {
        web_search_enabled = true;
      }
      if (const auto* wso = body.find("web_search_options"); wso && wso->is_object()) {
        web_search_enabled = true;
      }
    }
    JsonValue clean_user_tools = JsonValue::array();
    if (raw_tools && raw_tools->is_array()) {
      for (const auto& t : raw_tools->as_array()) {
        if (t.is_object()) {
          const std::string ttype =
              t.find("type") ? t.find("type")->as_string_or("function") : "function";
          if (ttype == "web_search" || ttype == "web_search_preview") {
            bool ext_ok = true;
            if (const auto* ewa = t.find("external_web_access"); ewa && ewa->is_bool()) {
              ext_ok = ewa->as_bool();
            }
            if (!tool_choice_none && ext_ok) web_search_enabled = true;
            continue;
          }
        }
        clean_user_tools.push_back(t);
      }
    }

    const std::string ws_tool_name =
        user_tools_contain_name(clean_user_tools, kBuiltinWebSearchTool)
            ? kFallbackWebSearchTool
            : kBuiltinWebSearchTool;
    const std::string wf_tool_name =
        user_tools_contain_name(clean_user_tools, kBuiltinWebFetchTool)
            ? kFallbackWebFetchTool
            : kBuiltinWebFetchTool;
    auto is_builtin_web_tool_name = [&](const std::string& n) {
      return n == ws_tool_name || n == wf_tool_name;
    };

    JsonValue working_messages = *messages;
    // Reorder consecutive role=="tool" results by tool_call_id BEFORE media extraction so visual
    // embeddings align 1:1 with reordered parallel tool results!
    host::reorder_tool_results_messages(working_messages);

    // Apply tool_choice filtering/instructions (if forcing a specific user function, disable
    // builtin web tools so the model exclusively sees the requested tool).
    if (tool_choice_spec.mode == ToolChoiceSpec::Mode::Specific &&
        !is_builtin_web_tool_name(tool_choice_spec.specific_name)) {
      web_search_enabled = false;
    }
    JsonValue search_tools_with_builtin = clean_user_tools;
    if (web_search_enabled) {
      search_tools_with_builtin.push_back(make_builtin_web_search_tool(ws_tool_name));
      search_tools_with_builtin.push_back(make_builtin_web_fetch_tool(wf_tool_name));
    }
    JsonValue active_tools =
        web_search_enabled ? search_tools_with_builtin : clean_user_tools;
    {
      std::string tc_apply_err;
      if (!apply_tool_choice_constraints(tool_choice_spec, active_tools, working_messages,
                                         tc_apply_err)) {
        send_error_json(cfd, 400, tc_apply_err);
        return;
      }
    }
    if (web_search_enabled) {
      search_tools_with_builtin = active_tools;
    } else {
      clean_user_tools = active_tools;
    }
    const JsonValue* tools =
        active_tools.as_array().empty() ? nullptr : &active_tools;

    const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;

    // Support both max_completion_tokens (OpenAI / DeepSeek Harness) and max_tokens!
    // Default omitted max tokens to 16384 (clamped to max_ctx - prompt_len) so Qwen4 <think>
    // does not get prematurely truncated at 2048! Reject explicit <= 0 with HTTP 400.
    int64_t req_max_tokens = 16384;
    bool explicit_max_tokens = false;
    if (const auto* mct = body.find("max_completion_tokens"); mct && !mct->is_null()) {
      if (!mct->is_number() || mct->as_int(0) <= 0) {
        send_error_json(cfd, 400, "'max_completion_tokens' must be a positive integer");
        return;
      }
      req_max_tokens = mct->as_int(16384);
      explicit_max_tokens = true;
    } else if (const auto* mt = body.find("max_tokens"); mt && !mt->is_null()) {
      if (!mt->is_number() || mt->as_int(0) <= 0) {
        send_error_json(cfd, 400, "'max_tokens' must be a positive integer");
        return;
      }
      req_max_tokens = mt->as_int(16384);
      explicit_max_tokens = true;
    }

    bool include_usage_stream = true;
    if (const auto* so = body.find("stream_options"); so && so->is_object()) {
      if (const auto* iu = so->find("include_usage"); iu && iu->is_bool()) {
        include_usage_stream = iu->as_bool();
      }
    }

    std::vector<std::string> stop_seqs;
    parse_stop_sequences(body.find("stop"), stop_seqs);

    const uint64_t seq = req_seq.fetch_add(1);
    runtime::GenerationRequest greq;
    greq.request_id = "chatcmpl-" + std::to_string(seq);
    greq.stream = stream;
    greq.max_new_tokens = static_cast<uint32_t>(std::clamp<int64_t>(req_max_tokens, 1, 65536));
    greq.mtp_steps_override = mtp_override;

    // Strict media extraction & single-pass vision preprocessing on HTTP worker thread
    Status mst = extract_media_inputs(working_messages, greq.media_inputs);
    if (!mst) {
      send_error_json(cfd, 400, "Invalid media input: " + mst.message);
      return;
    }
    host::VisionExpansionInfo vexp;
    if (!greq.media_inputs.empty()) {
      Status vst = preprocess_media_once(cfd, greq, vexp);
      if (!vst) {
        if (vst.message == "cancelled") return;
        send_error_json(cfd, 400, "Multimodal preprocessing failed: " + vst.message);
        return;
      }
    }

    host::ChatEncodingOptions copts;
    copts.add_generation_prompt = true;
    copts.reasoning_effort.clear();
    auto apply_thinking_opts = [&](const JsonValue& obj) {
      if (const auto* et = obj.find("enable_thinking"); et && et->is_bool()) {
        copts.has_enable_thinking = true;
        copts.enable_thinking = et->as_bool();
      }
      if (const auto* re = obj.find("reasoning_effort"); re && re->is_string()) {
        copts.reasoning_effort = re->as_string();
      }
      if (const auto* pt = obj.find("preserve_thinking"); pt && pt->is_bool()) {
        copts.preserve_thinking = pt->as_bool();
      }
    };
    if (const auto* ctk = body.find("chat_template_kwargs"); ctk && ctk->is_object()) {
      apply_thinking_opts(*ctk);
    }
    apply_thinking_opts(body);

    if (web_search_enabled) {
      inject_web_search_system_hint(working_messages, ws_tool_name, wf_tool_name);
    }
    if (!response_format_hint.empty()) {
      inject_system_instruction(working_messages, response_format_hint);
    }

    bool prefilled_think_open = true;
    Status est = tokenizer.encode_chat(working_messages, tools, copts,
                                       greq.media_inputs.empty() ? nullptr : &vexp,
                                       greq.prompt_tokens, prefilled_think_open);
    if (!est) {
      send_error_json(cfd, 400, "Chat template encoding error: " + est.message);
      return;
    }
    std::vector<int32_t> forced_tool_prefill_tokens;
    apply_forced_tool_prefill(tool_choice_spec, tools, tokenizer, prefilled_think_open,
                              greq.thinking_budget_tokens, greq.prompt_tokens,
                              forced_tool_prefill_tokens);

    // Official Qwen4 generation_config.json sampling defaults when omitted by caller:
    //   Thinking ON  : temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0
    //   Thinking OFF : temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5 (when temp > 0)
    const float def_temp = prefilled_think_open ? 1.0f : 0.7f;
    const float def_top_p = prefilled_think_open ? 0.95f : 0.80f;
    {
      std::string samp_err;
      if (!parse_and_validate_sampling(body, def_temp, def_top_p, greq.sampling, samp_err)) {
        send_error_json(cfd, 400, samp_err);
        return;
      }
    }
    if (const auto* sv = body.find("seed"); sv && sv->is_number()) {
      greq.explicit_seed = true;
      greq.sampling.seed = static_cast<uint64_t>(sv->as_int(42));
    } else {
      greq.sampling.seed = make_random_seed(seq);
    }
    if (const auto* pp = body.find("presence_penalty"); pp && pp->is_number()) {
      greq.sampling.presence_penalty =
          std::clamp<float>(static_cast<float>(pp->as_double(0.0)), -2.0f, 2.0f);
    } else if (!prefilled_think_open && greq.sampling.temperature > 0.0f) {
      greq.sampling.presence_penalty = 1.5f;
    }
    if (const auto* fp = body.find("frequency_penalty"); fp && fp->is_number()) {
      greq.sampling.frequency_penalty =
          std::clamp<float>(static_cast<float>(fp->as_double(0.0)), -2.0f, 2.0f);
    }
    if (const auto* rp = body.find("repetition_penalty"); rp && rp->is_number()) {
      greq.sampling.repetition_penalty =
          std::clamp<float>(static_cast<float>(rp->as_double(1.0)), 0.1f, 5.0f);
    }

    const uint32_t max_ctx = runner->runtime_config().max_context;
    if (greq.prompt_tokens.empty() || greq.prompt_tokens.size() >= max_ctx) {
      send_error_json(cfd, 400,
                      "Prompt length (" + std::to_string(greq.prompt_tokens.size()) +
                          " tokens) exceeds max_context (" + std::to_string(max_ctx) +
                          "); at least 1 token of generation headroom is required",
                      "context_length_exceeded");
      return;
    }
    const uint32_t max_allowed_new =
        max_ctx - static_cast<uint32_t>(greq.prompt_tokens.size());
    greq.max_new_tokens = std::min<uint32_t>(greq.max_new_tokens, max_allowed_new);

    if (!runner->is_ready()) {
      send_error_json(cfd, 503,
                      "Inference engine is in standby mode (no .q4pack model loaded yet)");
      return;
    }

    const int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
                                   std::chrono::system_clock::now().time_since_epoch())
                                   .count();
    const std::string model_id =
        requested_model.empty() ? runner->model_config().hf_repo_id : requested_model;

    uint32_t completion_tokens = 0;
    uint64_t cached_prompt_tokens = 0;
    runtime::StreamedToken last_metrics;
    std::string final_reason = "stop";
    size_t final_user_tool_count = 0;
    int search_rounds_executed = 0;
    std::vector<WebSearchResult> all_citations;
    const auto req_wall_t0 = std::chrono::steady_clock::now();

    auto client_ok_ptr = std::make_shared<std::atomic<bool>>(true);
    auto last_write_ptr =
        std::make_shared<std::chrono::steady_clock::time_point>(std::chrono::steady_clock::now());
    wire_client_cancel_and_keepalive(cfd, stream, greq, client_ok_ptr, last_write_ptr, req.keep_alive);

    auto log_req_summary = [&](int http_code, const std::string& err_msg) {
      const bool cancelled = (greq.cancel_flag && greq.cancel_flag->load()) ||
                             !client_ok_ptr->load(std::memory_order_relaxed);
      const double wall_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_wall_t0)
              .count();
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(2)
          << "id=" << greq.request_id << " ep=/v1/chat/completions http=" << http_code
          << " stream=" << (stream ? 1 : 0)
          << " profile=" << profile_name(runner->runtime_config().profile)
          << " temp=" << greq.sampling.temperature << " top_p=" << greq.sampling.top_p
          << " top_k=" << greq.sampling.top_k << " pres_pen=" << greq.sampling.presence_penalty
          << " think=" << (prefilled_think_open ? 1 : 0);
      if (greq.mtp_steps_override >= 0) oss << " mtp_ovr=" << greq.mtp_steps_override;
      oss << " prompt=" << greq.prompt_tokens.size()
          << " cached=" << std::min<uint64_t>(cached_prompt_tokens, greq.prompt_tokens.size())
          << " gen=" << completion_tokens << " finish=" << final_reason
          << " cancel=" << (cancelled ? 1 : 0)
          << " tools=" << final_user_tool_count;
      if (web_search_enabled) {
        oss << " web_search_rounds=" << search_rounds_executed
            << " citations=" << all_citations.size();
      }
      oss << " wall_ms=" << wall_ms << " vit_ms=" << last_metrics.vit_encode_ms
          << " ttft_ms=" << last_metrics.ttft_ms << " decode_tps=" << last_metrics.decode_tps;
      if (!err_msg.empty()) oss << " err=\"" << err_msg << "\"";
      log_diag(http_code >= 500 ? "ait-err" : "ait-req", oss.str(), http_code >= 500);
    };

    const uint32_t orig_req_max_new =
        static_cast<uint32_t>(std::clamp<int64_t>(req_max_tokens, 1, 65536));

    auto prepare_next_search_round = [&](int next_round,
                                         const JsonValue*& round_tools_out) -> Status {
      // Keep the same tools schema on the budgeted final round (next_round == kMaxWebSearchRounds)
      // so the Radix prefix cache hits 100% of prior rounds, and append a clear stop-searching
      // directive to the latest tool result. Only strip builtin web tools on an overflow fallback.
      const bool strip_builtin = (next_round > kMaxWebSearchRounds);
      round_tools_out = strip_builtin
                            ? (clean_user_tools.as_array().empty() ? nullptr : &clean_user_tools)
                            : &search_tools_with_builtin;
      if (next_round == kMaxWebSearchRounds && working_messages.is_array() &&
          !working_messages.as_array().empty()) {
        auto& last_m = working_messages.as_array_mut().back();
        if (last_m.is_object() && last_m.find("content") && last_m.find("content")->is_string()) {
          last_m["content"] = last_m.find("content")->as_string() +
                              "\n\n[Web search limit reached (" +
                              std::to_string(kMaxWebSearchRounds) + "/" +
                              std::to_string(kMaxWebSearchRounds) + "). Do NOT call " +
                              ws_tool_name + " or " + wf_tool_name +
                              " again. Write your final answer directly in plain text now based "
                              "on the retrieved results above and cite source URLs.]";
        }
      }
      greq.prompt_tokens.clear();
      Status re_st = tokenizer.encode_chat(working_messages, round_tools_out, copts,
                                           greq.media_inputs.empty() ? nullptr : &vexp,
                                           greq.prompt_tokens, prefilled_think_open);
      if (!re_st) return re_st;
      if (greq.prompt_tokens.empty() || greq.prompt_tokens.size() >= max_ctx) {
        return Status::error("Context exceeded max_context during web search synthesis");
      }
      const uint32_t floor_budget =
          explicit_max_tokens ? std::min<uint32_t>(orig_req_max_new, 256U) : 256U;
      const uint32_t rem_budget = (orig_req_max_new > completion_tokens)
                                      ? (orig_req_max_new - completion_tokens)
                                      : floor_budget;
      const uint32_t target_budget =
          explicit_max_tokens
              ? std::min<uint32_t>(std::max<uint32_t>(rem_budget, 1U), orig_req_max_new)
              : std::max<uint32_t>(rem_budget, 256U);
      greq.max_new_tokens = std::min<uint32_t>(
          target_budget, max_ctx - static_cast<uint32_t>(greq.prompt_tokens.size()));
      cached_prompt_tokens = 0;
      return Status::ok();
    };

    if (stream) {
      if (!send_sse_headers(cfd, req.keep_alive)) return;
      *last_write_ptr = std::chrono::steady_clock::now();

      auto emit_chunk = [&](const JsonValue& delta_obj, const JsonValue& finish_reason,
                            bool include_usage) -> bool {
        JsonValue chunk = JsonValue::object();
        chunk["id"] = greq.request_id;
        chunk["object"] = "chat.completion.chunk";
        chunk["created"] = created_ts;
        chunk["model"] = model_id;
        JsonValue choices = JsonValue::array();
        JsonValue c0 = JsonValue::object();
        c0["index"] = 0;
        c0["delta"] = delta_obj;
        c0["logprobs"] = JsonValue(nullptr);
        c0["finish_reason"] = finish_reason;
        choices.push_back(std::move(c0));
        chunk["choices"] = std::move(choices);

        if (include_usage && !all_citations.empty()) {
          JsonValue anns, cits;
          build_chat_annotations_and_citations(all_citations, anns, cits);
          chunk["citations"] = std::move(cits);
        }

        if (include_usage && include_usage_stream) {
          const uint64_t prompt_toks = static_cast<uint64_t>(greq.prompt_tokens.size());
          const uint64_t cached_toks = std::min<uint64_t>(cached_prompt_tokens, prompt_toks);
          JsonValue usage = JsonValue::object();
          usage["prompt_tokens"] = prompt_toks;
          usage["completion_tokens"] = static_cast<uint64_t>(completion_tokens);
          usage["total_tokens"] = prompt_toks + static_cast<uint64_t>(completion_tokens);
          JsonValue ptd = JsonValue::object();
          ptd["cached_tokens"] = cached_toks;
          usage["prompt_tokens_details"] = std::move(ptd);
          usage["prompt_cache_hit_tokens"] = cached_toks;
          usage["prompt_cache_miss_tokens"] = prompt_toks - cached_toks;
          chunk["usage"] = std::move(usage);

          JsonValue metrics = JsonValue::object();
          metrics["profile"] = profile_name(runner->runtime_config().profile);
          metrics["ttft_ms"] = last_metrics.ttft_ms;
          metrics["prefill_tps"] = last_metrics.prefill_tps;
          metrics["decode_tps"] = last_metrics.decode_tps;
          metrics["raw_tps_no_mtp"] = last_metrics.raw_tps_no_mtp;
          metrics["mtp_accept_rate"] = last_metrics.mtp_accept_rate;
          metrics["prefix_cache_hit_tokens"] = cached_toks;
          metrics["qsa_hot_hit_rate"] = last_metrics.qsa_hot_hit_rate;
          metrics["vit_encode_ms"] = last_metrics.vit_encode_ms;
          chunk["ait_metrics"] = metrics;
          chunk["timings"] = std::move(metrics);
        }
        const bool ok = send_event(cfd, "data: " + chunk.dump() + "\n\n", req.keep_alive);
        if (ok) {
          *last_write_ptr = std::chrono::steady_clock::now();
        } else {
          client_ok_ptr->store(false, std::memory_order_relaxed);
        }
        return ok;
      };

      // Initial assistant role delta
      {
        JsonValue d = JsonValue::object();
        d["role"] = "assistant";
        if (!emit_chunk(d, JsonValue(nullptr), false)) return;
      }

      const JsonValue* round_tools = tools;
      for (int search_round = 0;; ++search_round) {
        if (search_round > 0) {
          Status rst = prepare_next_search_round(search_round, round_tools);
          if (!rst) {
            JsonValue err_ev = JsonValue::object();
            JsonValue inner = JsonValue::object();
            inner["message"] = rst.message;
            inner["type"] = "server_error";
            err_ev["error"] = std::move(inner);
            send_event(cfd, "data: " + err_ev.dump() + "\n\n", req.keep_alive);
            send_event(cfd, "data: [DONE]\n\n", req.keep_alive, true);
            log_req_summary(500, rst.message);
            return;
          }
        }

        host::Qwen4StreamParser parser(tokenizer, prefilled_think_open, round_tools);
        std::vector<host::StreamDelta> prefill_deltas;
        if (search_round == 0 && !forced_tool_prefill_tokens.empty()) {
          for (int32_t ptid : forced_tool_prefill_tokens) {
            auto pd = parser.push_token(ptid);
            if (!pd.reasoning_delta.empty() || !pd.content_delta.empty() ||
                !pd.tool_call_starts.empty() || !pd.tool_calls.empty()) {
              prefill_deltas.push_back(std::move(pd));
            }
          }
        }
        StopSequenceFilter stop_filter;
        stop_filter.init(stop_seqs);
        std::unordered_map<int32_t, int32_t> parser_to_user_tool_idx;
        std::unordered_set<int32_t> announced_tool_indices;
        int32_t next_user_tool_idx = 0;
        int32_t completed_user_tool_calls = 0;
        bool single_tool_cap_hit = false;

        auto emit_stream_delta = [&](const host::StreamDelta& delta) -> bool {
          std::string safe_content = stop_filter.push(delta.content_delta);

          if (!delta.tool_call_starts.empty()) {
            JsonValue tcs = JsonValue::array();
            for (const auto& tc : delta.tool_call_starts) {
              if (web_search_enabled && is_builtin_web_tool_name(tc.name)) continue;
              if (!tool_choice_spec.parallel_tool_calls && next_user_tool_idx >= 1) continue;
              const int32_t uidx = next_user_tool_idx++;
              parser_to_user_tool_idx[tc.index] = uidx;
              announced_tool_indices.insert(tc.index);
              JsonValue jtc = JsonValue::object();
              jtc["index"] = uidx;
              jtc["id"] = tc.id;
              jtc["type"] = "function";
              JsonValue fn = JsonValue::object();
              fn["name"] = tc.name;
              fn["arguments"] = "";
              jtc["function"] = std::move(fn);
              tcs.push_back(std::move(jtc));
            }
            if (!tcs.as_array().empty()) {
              JsonValue dj = JsonValue::object();
              dj["tool_calls"] = std::move(tcs);
              if (!emit_chunk(dj, JsonValue(nullptr), false)) return false;
            }
          }

          JsonValue user_tcs = JsonValue::array();
          for (const auto& tc : delta.tool_calls) {
            if (web_search_enabled && is_builtin_web_tool_name(tc.name)) continue;
            if (!tool_choice_spec.parallel_tool_calls && completed_user_tool_calls >= 1) continue;
            int32_t uidx = 0;
            auto mit = parser_to_user_tool_idx.find(tc.index);
            if (mit != parser_to_user_tool_idx.end()) {
              uidx = mit->second;
            } else {
              if (!tool_choice_spec.parallel_tool_calls && next_user_tool_idx >= 1) continue;
              uidx = next_user_tool_idx++;
              parser_to_user_tool_idx[tc.index] = uidx;
            }
            JsonValue jtc = JsonValue::object();
            jtc["index"] = uidx;
            JsonValue fn = JsonValue::object();
            if (announced_tool_indices.count(tc.index) == 0) {
              jtc["id"] = tc.id;
              jtc["type"] = "function";
              fn["name"] = tc.name;
            }
            fn["arguments"] = tc.arguments_json;
            jtc["function"] = std::move(fn);
            user_tcs.push_back(std::move(jtc));
            ++completed_user_tool_calls;
            if (!tool_choice_spec.parallel_tool_calls && completed_user_tool_calls >= 1) {
              single_tool_cap_hit = true;
            }
          }

          if (!delta.reasoning_delta.empty() || !safe_content.empty() ||
              !user_tcs.as_array().empty()) {
            JsonValue dj = JsonValue::object();
            if (!delta.reasoning_delta.empty()) dj["reasoning_content"] = delta.reasoning_delta;
            if (!safe_content.empty()) dj["content"] = safe_content;
            if (!user_tcs.as_array().empty()) dj["tool_calls"] = std::move(user_tcs);
            if (!emit_chunk(dj, JsonValue(nullptr), false)) return false;
          }
          return true;
        };

        auto flush_prefill_deltas = [&]() -> bool {
          if (prefill_deltas.empty()) return true;
          auto pending = std::move(prefill_deltas);
          prefill_deltas.clear();
          for (const auto& pd : pending) {
            if (!emit_stream_delta(pd)) return false;
          }
          return true;
        };

        Status gst = runner->generate(greq, [&](const runtime::StreamedToken& tok) -> bool {
          if (!client_ok_ptr->load(std::memory_order_relaxed)) return false;
          last_metrics = tok;
          cached_prompt_tokens = std::max<uint64_t>(
              cached_prompt_tokens, static_cast<uint64_t>(tok.prefix_cache_hit_tokens));
          if (tok.token_id < 0) {
            if (tok.is_finished) {
              final_reason = tok.finish_reason.empty() ? "length" : tok.finish_reason;
            }
            return false;
          }
          ++completion_tokens;
          if (!flush_prefill_deltas()) return false;
          auto delta = parser.push_token(tok.token_id);
          if (!emit_stream_delta(delta)) return false;
          if (stop_filter.triggered) {
            final_reason = "stop";
            return false;
          }
          if (single_tool_cap_hit) {
            final_reason = "tool_calls";
            return false;
          }
          if (tok.is_finished && !tok.finish_reason.empty()) final_reason = tok.finish_reason;
          return client_ok_ptr->load(std::memory_order_relaxed);
        });

        if (!client_ok_ptr->load(std::memory_order_relaxed)) {
          log_req_summary(499, "");
          return;
        }
        if (!gst) {
          JsonValue err_ev = JsonValue::object();
          JsonValue inner = JsonValue::object();
          inner["message"] = gst.message;
          inner["type"] = "server_error";
          err_ev["error"] = std::move(inner);
          send_event(cfd, "data: " + err_ev.dump() + "\n\n", req.keep_alive);
          send_event(cfd, "data: [DONE]\n\n", req.keep_alive, true);
          log_req_summary(500, gst.message);
          return;
        }
        if (!flush_prefill_deltas()) {
          log_req_summary(499, "");
          return;
        }
        auto tail = parser.finish();
        if (!stop_filter.triggered && !single_tool_cap_hit) {
          if (!emit_stream_delta(tail)) {
            log_req_summary(499, "");
            return;
          }
          std::string rem = stop_filter.flush();
          if (!rem.empty()) {
            JsonValue dj = JsonValue::object();
            dj["content"] = rem;
            if (!emit_chunk(dj, JsonValue(nullptr), false)) {
              log_req_summary(499, "");
              return;
            }
          }
        }

        std::vector<host::ParsedToolCall> builtin_calls;
        std::vector<host::ParsedToolCall> user_calls;
        for (const auto& tc : parser.all_tool_calls()) {
          if (web_search_enabled && is_builtin_web_tool_name(tc.name)) {
            builtin_calls.push_back(tc);
          } else {
            user_calls.push_back(tc);
          }
        }
        if (!tool_choice_spec.parallel_tool_calls && user_calls.size() > 1) {
          user_calls.resize(1);
        }

        if (web_search_enabled && !builtin_calls.empty() && user_calls.empty() &&
            search_round < kMaxWebSearchRounds && !stop_filter.triggered) {
          ++search_rounds_executed;
          JsonValue asst_msg = JsonValue::object();
          asst_msg["role"] = "assistant";
          asst_msg["content"] = parser.full_content();
          if (!parser.full_reasoning().empty()) asst_msg["reasoning_content"] = parser.full_reasoning();
          JsonValue asst_tcs = JsonValue::array();
          for (const auto& tc : builtin_calls) {
            JsonValue jtc = JsonValue::object();
            jtc["id"] = tc.id;
            jtc["type"] = "function";
            JsonValue fn = JsonValue::object();
            fn["name"] = tc.name;
            fn["arguments"] = tc.arguments_json;
            jtc["function"] = std::move(fn);
            asst_tcs.push_back(std::move(jtc));
          }
          asst_msg["tool_calls"] = std::move(asst_tcs);
          working_messages.push_back(std::move(asst_msg));

          for (const auto& tc : builtin_calls) {
            if (is_client_socket_disconnected(cfd)) {
              client_ok_ptr->store(false, std::memory_order_relaxed);
              if (greq.cancel_flag) greq.cancel_flag->store(true, std::memory_order_relaxed);
              log_req_summary(499, "");
              return;
            }
            // Preview query/url before running curl so UI shows live searching pill immediately
            std::string preview_q;
            {
              JsonValue qa;
              std::string qerr;
              if (parse_json(tc.arguments_json, qa, qerr) && qa.is_object()) {
                if (qa.find("query")) preview_q = qa.find("query")->as_string_or("");
                else if (qa.find("url")) preview_q = qa.find("url")->as_string_or("");
              }
            }
            {
              JsonValue dj = JsonValue::object();
              JsonValue st_obj = JsonValue::object();
              st_obj["status"] = "searching";
              st_obj["query"] = preview_q;
              st_obj["count"] = static_cast<uint64_t>(all_citations.size());
              dj["web_search_status"] = std::move(st_obj);
              if (!emit_chunk(dj, JsonValue(nullptr), false)) {
                log_req_summary(499, "");
                return;
              }
            }
            std::string q_disp, tool_text, werr;
            execute_builtin_web_tool(tc, wf_tool_name, all_citations, q_disp, tool_text, werr,
                                     greq.cancel_flag);
            log_diag("ait-search",
                     "id=" + greq.request_id + " tool=" + tc.name + " q=\"" + q_disp +
                         "\" total_cits=" + std::to_string(all_citations.size()) +
                         (werr.empty() ? "" : (" err=\"" + werr + "\"")));
            {
              JsonValue dj = JsonValue::object();
              JsonValue st_obj = JsonValue::object();
              st_obj["status"] = werr.empty() ? "completed" : "error";
              st_obj["query"] = q_disp.empty() ? preview_q : q_disp;
              st_obj["count"] = static_cast<uint64_t>(all_citations.size());
              dj["web_search_status"] = std::move(st_obj);
              if (!emit_chunk(dj, JsonValue(nullptr), false)) {
                log_req_summary(499, "");
                return;
              }
            }
            JsonValue tmsg = JsonValue::object();
            tmsg["role"] = "tool";
            tmsg["tool_call_id"] = tc.id;
            tmsg["content"] = tool_text;
            working_messages.push_back(std::move(tmsg));
          }
          continue;
        }
        if (web_search_enabled && !builtin_calls.empty() && user_calls.empty() &&
            search_round == kMaxWebSearchRounds && parser.full_content().empty() &&
            !stop_filter.triggered) {
          JsonValue umsg = JsonValue::object();
          umsg["role"] = "user";
          umsg["content"] =
              "Web search budget reached. Now write your final answer directly in plain text "
              "using the results already retrieved above and cite source URLs.";
          working_messages.push_back(std::move(umsg));
          continue;
        }

        final_user_tool_count = user_calls.size();
        if (!all_citations.empty()) {
          JsonValue anns, cits;
          build_chat_annotations_and_citations(all_citations, anns, cits);
          JsonValue dj = JsonValue::object();
          dj["annotations"] = std::move(anns);
          dj["citations"] = std::move(cits);
          if (!emit_chunk(dj, JsonValue(nullptr), false)) {
            log_req_summary(499, "");
            return;
          }
        }
        if (!user_calls.empty() && final_reason == "stop") final_reason = "tool_calls";
        complete = emit_chunk(JsonValue::object(), JsonValue(final_reason), true) &&
                   send_event(cfd, "data: [DONE]\n\n", req.keep_alive, true);
        log_req_summary(200, "");
        return;
      }
    } else {
      const JsonValue* round_tools = tools;
      for (int search_round = 0;; ++search_round) {
        if (search_round > 0) {
          Status rst = prepare_next_search_round(search_round, round_tools);
          if (!rst) {
            send_error_json(cfd, 500, rst.message);
            log_req_summary(500, rst.message);
            return;
          }
        }

        host::Qwen4StreamParser parser(tokenizer, prefilled_think_open, round_tools);
        if (search_round == 0) {
          for (int32_t ptid : forced_tool_prefill_tokens) {
            (void)parser.push_token(ptid);
          }
        }
        StopSequenceFilter stop_filter;
        stop_filter.init(stop_seqs);
        std::string filtered_content;
        int32_t completed_user_tool_calls = 0;

        Status gst = runner->generate(greq, [&](const runtime::StreamedToken& tok) -> bool {
          last_metrics = tok;
          cached_prompt_tokens = std::max<uint64_t>(
              cached_prompt_tokens, static_cast<uint64_t>(tok.prefix_cache_hit_tokens));
          if (tok.token_id < 0) {
            if (tok.is_finished) {
              final_reason = tok.finish_reason.empty() ? "length" : tok.finish_reason;
            }
            return false;
          }
          ++completion_tokens;
          auto delta = parser.push_token(tok.token_id);
          filtered_content += stop_filter.push(delta.content_delta);
          for (const auto& tc : delta.tool_calls) {
            if (!(web_search_enabled && is_builtin_web_tool_name(tc.name))) {
              ++completed_user_tool_calls;
            }
          }
          if (stop_filter.triggered) {
            final_reason = "stop";
            return false;
          }
          if (!tool_choice_spec.parallel_tool_calls && completed_user_tool_calls >= 1) {
            final_reason = "tool_calls";
            return false;
          }
          if (tok.is_finished && !tok.finish_reason.empty()) final_reason = tok.finish_reason;
          return true;
        });
        if (!client_ok_ptr->load(std::memory_order_relaxed)) {
          log_req_summary(499, "");
          return;
        }
        if (!gst) {
          send_error_json(cfd, 500, gst.message);
          log_req_summary(500, gst.message);
          return;
        }
        auto tail = parser.finish();
        if (!stop_filter.triggered) {
          filtered_content += stop_filter.push(tail.content_delta);
          filtered_content += stop_filter.flush();
        }

        std::vector<host::ParsedToolCall> builtin_calls;
        std::vector<host::ParsedToolCall> user_calls;
        for (const auto& tc : parser.all_tool_calls()) {
          if (web_search_enabled && is_builtin_web_tool_name(tc.name)) {
            builtin_calls.push_back(tc);
          } else {
            user_calls.push_back(tc);
          }
        }
        if (!tool_choice_spec.parallel_tool_calls && user_calls.size() > 1) {
          user_calls.resize(1);
        }

        if (web_search_enabled && !builtin_calls.empty() && user_calls.empty() &&
            search_round < kMaxWebSearchRounds && !stop_filter.triggered) {
          ++search_rounds_executed;
          JsonValue asst_msg = JsonValue::object();
          asst_msg["role"] = "assistant";
          asst_msg["content"] = parser.full_content();
          if (!parser.full_reasoning().empty()) asst_msg["reasoning_content"] = parser.full_reasoning();
          JsonValue asst_tcs = JsonValue::array();
          for (const auto& tc : builtin_calls) {
            JsonValue jtc = JsonValue::object();
            jtc["id"] = tc.id;
            jtc["type"] = "function";
            JsonValue fn = JsonValue::object();
            fn["name"] = tc.name;
            fn["arguments"] = tc.arguments_json;
            jtc["function"] = std::move(fn);
            asst_tcs.push_back(std::move(jtc));
          }
          asst_msg["tool_calls"] = std::move(asst_tcs);
          working_messages.push_back(std::move(asst_msg));

          for (const auto& tc : builtin_calls) {
            if (is_client_socket_disconnected(cfd)) {
              client_ok_ptr->store(false, std::memory_order_relaxed);
              if (greq.cancel_flag) greq.cancel_flag->store(true, std::memory_order_relaxed);
              log_req_summary(499, "");
              return;
            }
            std::string q_disp, tool_text, werr;
            execute_builtin_web_tool(tc, wf_tool_name, all_citations, q_disp, tool_text, werr,
                                     greq.cancel_flag);
            log_diag("ait-search",
                     "id=" + greq.request_id + " tool=" + tc.name + " q=\"" + q_disp +
                         "\" total_cits=" + std::to_string(all_citations.size()) +
                         (werr.empty() ? "" : (" err=\"" + werr + "\"")));
            JsonValue tmsg = JsonValue::object();
            tmsg["role"] = "tool";
            tmsg["tool_call_id"] = tc.id;
            tmsg["content"] = tool_text;
            working_messages.push_back(std::move(tmsg));
          }
          continue;
        }
        if (web_search_enabled && !builtin_calls.empty() && user_calls.empty() &&
            search_round == kMaxWebSearchRounds && parser.full_content().empty() &&
            !stop_filter.triggered) {
          JsonValue umsg = JsonValue::object();
          umsg["role"] = "user";
          umsg["content"] =
              "Web search budget reached. Now write your final answer directly in plain text "
              "using the results already retrieved above and cite source URLs.";
          working_messages.push_back(std::move(umsg));
          continue;
        }

        final_user_tool_count = user_calls.size();
        if (!user_calls.empty() && final_reason == "stop") final_reason = "tool_calls";

        JsonValue resp = JsonValue::object();
        resp["id"] = greq.request_id;
        resp["object"] = "chat.completion";
        resp["created"] = created_ts;
        resp["model"] = model_id;

        std::string final_content = stop_seqs.empty() ? parser.full_content() : filtered_content;
        if (json_mode_active && user_calls.empty()) {
          final_content = strip_json_code_fence_if_valid(final_content);
        }

        JsonValue msg = JsonValue::object();
        msg["role"] = "assistant";
        msg["content"] = final_content;
        msg["refusal"] = JsonValue(nullptr);
        if (!parser.full_reasoning().empty()) {
          msg["reasoning_content"] = parser.full_reasoning();
        }
        if (!user_calls.empty()) {
          JsonValue tcs = JsonValue::array();
          for (const auto& tc : user_calls) {
            JsonValue jtc = JsonValue::object();
            jtc["id"] = tc.id;
            jtc["type"] = "function";
            JsonValue fn = JsonValue::object();
            fn["name"] = tc.name;
            fn["arguments"] = tc.arguments_json;
            jtc["function"] = std::move(fn);
            tcs.push_back(std::move(jtc));
          }
          msg["tool_calls"] = std::move(tcs);
        }
        if (!all_citations.empty()) {
          JsonValue anns, cits;
          build_chat_annotations_and_citations(all_citations, anns, cits);
          msg["annotations"] = std::move(anns);
          resp["citations"] = std::move(cits);
        }

        JsonValue c0 = JsonValue::object();
        c0["index"] = 0;
        c0["message"] = std::move(msg);
        c0["logprobs"] = JsonValue(nullptr);
        c0["finish_reason"] = final_reason;
        JsonValue choices = JsonValue::array();
        choices.push_back(std::move(c0));
        resp["choices"] = std::move(choices);

        const uint64_t prompt_toks = static_cast<uint64_t>(greq.prompt_tokens.size());
        const uint64_t cached_toks = std::min<uint64_t>(cached_prompt_tokens, prompt_toks);
        JsonValue usage = JsonValue::object();
        usage["prompt_tokens"] = prompt_toks;
        usage["completion_tokens"] = static_cast<uint64_t>(completion_tokens);
        usage["total_tokens"] = prompt_toks + static_cast<uint64_t>(completion_tokens);
        JsonValue ptd = JsonValue::object();
        ptd["cached_tokens"] = cached_toks;
        usage["prompt_tokens_details"] = std::move(ptd);
        usage["prompt_cache_hit_tokens"] = cached_toks;
        usage["prompt_cache_miss_tokens"] = prompt_toks - cached_toks;
        resp["usage"] = std::move(usage);

        JsonValue metrics = JsonValue::object();
        metrics["profile"] = profile_name(runner->runtime_config().profile);
        metrics["ttft_ms"] = last_metrics.ttft_ms;
        metrics["prefill_tps"] = last_metrics.prefill_tps;
        metrics["decode_tps"] = last_metrics.decode_tps;
        metrics["raw_tps_no_mtp"] = last_metrics.raw_tps_no_mtp;
        metrics["mtp_accept_rate"] = last_metrics.mtp_accept_rate;
        metrics["prefix_cache_hit_tokens"] = cached_toks;
        metrics["qsa_hot_hit_rate"] = last_metrics.qsa_hot_hit_rate;
        metrics["vit_encode_ms"] = last_metrics.vit_encode_ms;
        resp["ait_metrics"] = metrics;
        resp["timings"] = std::move(metrics);

        complete = send_http_response(cfd, 200, "application/json; charset=utf-8",
                                      resp.dump(), "", "", req.keep_alive);
        log_req_summary(200, "");
        return;
      }
    }
  }

  // =========================================================================
  // POST /v1/responses (OpenAI Responses API — Full Codex CLI 0.178.0 Parity!)
  // =========================================================================
  void handle_responses_api(int cfd, const HttpRequest& req) {
    JsonValue body;
    std::string perr;
    if (!parse_json(req.body, body, perr) || !body.is_object()) {
      send_error_json(cfd, 400, "Invalid JSON request body: " + perr);
      return;
    }

    const std::string requested_model =
        body.find("model") ? body.find("model")->as_string_or("") : "";
    if (!is_supported_model_name(requested_model, runner->model_config().hf_repo_id)) {
      send_error_json(cfd, 404, "Model not found: " + requested_model, "model_not_found");
      return;
    }

    const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;

    int64_t req_max_tokens = 16384;
    bool explicit_max_tokens = false;
    if (const auto* mot = body.find("max_output_tokens"); mot && !mot->is_null()) {
      if (!mot->is_number() || mot->as_int(0) <= 0) {
        send_error_json(cfd, 400, "'max_output_tokens' must be a positive integer");
        return;
      }
      req_max_tokens = mot->as_int(16384);
      explicit_max_tokens = true;
    }

    ToolChoiceSpec tool_choice_spec;
    {
      std::string tc_err;
      if (!parse_openai_tool_choice(body, tool_choice_spec, tc_err)) {
        send_error_json(cfd, 400, tc_err);
        return;
      }
    }

    std::string response_format_hint;
    bool json_mode_active = false;
    if (const auto* text_obj = body.find("text"); text_obj && text_obj->is_object()) {
      std::string rf_err;
      if (!parse_response_format_instruction(text_obj->find("format"), response_format_hint,
                                             json_mode_active, rf_err)) {
        send_error_json(cfd, 400, rf_err);
        return;
      }
    }

    int32_t mtp_override = -1;
    {
      std::string mtp_err;
      if (!parse_optional_mtp_steps(body, mtp_override, mtp_err)) {
        send_error_json(cfd, 400, mtp_err);
        return;
      }
    }

    JsonValue req_instructions_val = JsonValue(nullptr);
    JsonValue req_metadata_val = JsonValue::object();
    if (const auto* meta = body.find("metadata"); meta && meta->is_object()) {
      req_metadata_val = *meta;
    }
    JsonValue req_tool_choice_val =
        (body.find("tool_choice") && !body.find("tool_choice")->is_null())
            ? *body.find("tool_choice")
            : JsonValue("auto");

    // 1. Convert Responses API `instructions` + `input` into canonical Qwen4 messages[],
    //    grouping consecutive reasoning + assistant message + function_call(s) into ONE assistant turn!
    JsonValue messages = JsonValue::array();
    if (const auto* inst = body.find("instructions"); inst && inst->is_string() && !inst->as_string().empty()) {
      req_instructions_val = inst->as_string();
      JsonValue sm = JsonValue::object();
      sm["role"] = "system";
      sm["content"] = inst->as_string();
      messages.push_back(std::move(sm));
    }

    auto normalize_content_parts = [](const JsonValue* cv) -> JsonValue {
      if (!cv || cv->is_null()) return JsonValue(std::string(""));
      if (cv->is_string()) return *cv;
      if (!cv->is_array()) return JsonValue(cv->dump());
      JsonValue arr = JsonValue::array();
      for (const auto& part : cv->as_array()) {
        if (part.is_string()) {
          JsonValue tp = JsonValue::object();
          tp["type"] = "text";
          tp["text"] = part.as_string();
          arr.push_back(std::move(tp));
          continue;
        }
        if (!part.is_object()) continue;
        const std::string pt = part.find("type") ? part.find("type")->as_string_or("") : "";
        if (pt == "input_text" || pt == "output_text" || pt == "text" || pt == "summary_text") {
          JsonValue tp = JsonValue::object();
          tp["type"] = "text";
          tp["text"] = part.find("text") ? part.find("text")->as_string_or("") : "";
          arr.push_back(std::move(tp));
        } else if (pt == "input_image" || pt == "image_url" || pt == "image") {
          std::string url;
          if (const auto* iu = part.find("image_url")) {
            if (iu->is_string()) url = iu->as_string();
            else if (iu->is_object() && iu->find("url")) url = iu->find("url")->as_string_or("");
          } else if (const auto* im = part.find("image")) {
            url = im->as_string_or("");
          } else if (const auto* u = part.find("url")) {
            url = u->as_string_or("");
          }
          JsonValue ip = JsonValue::object();
          ip["type"] = "image_url";
          JsonValue iu_obj = JsonValue::object();
          iu_obj["url"] = url;
          ip["image_url"] = std::move(iu_obj);
          arr.push_back(std::move(ip));
        } else if (pt == "input_video" || pt == "video_url" || pt == "video") {
          std::string url;
          double fps = 2.0;
          if (const auto* vu = part.find("video_url")) {
            if (vu->is_string()) url = vu->as_string();
            else if (vu->is_object()) {
              if (vu->find("url")) url = vu->find("url")->as_string_or("");
              if (vu->find("fps")) fps = vu->find("fps")->as_double(2.0);
            }
          } else if (const auto* v = part.find("video")) {
            url = v->as_string_or("");
          } else if (const auto* u = part.find("url")) {
            url = u->as_string_or("");
          }
          if (const auto* f = part.find("fps"); f && f->is_number()) {
            fps = f->as_double(fps);
          }
          JsonValue vp = JsonValue::object();
          vp["type"] = "video_url";
          JsonValue vu_obj = JsonValue::object();
          vu_obj["url"] = url;
          vu_obj["fps"] = fps;
          vp["video_url"] = std::move(vu_obj);
          arr.push_back(std::move(vp));
        }
      }
      return arr;
    };

    const JsonValue* input = body.find("input");
    if (!input || input->is_null()) {
      send_error_json(cfd, 400, "Missing 'input' field");
      return;
    }

    size_t added_input_messages = 0;
    if (input->is_string()) {
      JsonValue um = JsonValue::object();
      um["role"] = "user";
      um["content"] = input->as_string();
      messages.push_back(std::move(um));
      ++added_input_messages;
    } else if (input->is_array()) {
      if (input->as_array().empty()) {
        send_error_json(cfd, 400, "'input' array must not be empty");
        return;
      }
      bool has_pending_asst = false;
      std::string pending_reasoning;
      std::string pending_content;
      JsonValue pending_tcs = JsonValue::array();

      auto flush_assistant = [&]() {
        if (!has_pending_asst) return;
        JsonValue am = JsonValue::object();
        am["role"] = "assistant";
        am["content"] = pending_content;
        if (!pending_reasoning.empty()) am["reasoning_content"] = pending_reasoning;
        if (!pending_tcs.as_array().empty()) am["tool_calls"] = std::move(pending_tcs);
        messages.push_back(std::move(am));
        ++added_input_messages;
        has_pending_asst = false;
        pending_reasoning.clear();
        pending_content.clear();
        pending_tcs = JsonValue::array();
      };

      for (const auto& item : input->as_array()) {
        if (item.is_string()) {
          flush_assistant();
          JsonValue um = JsonValue::object();
          um["role"] = "user";
          um["content"] = item.as_string();
          messages.push_back(std::move(um));
          ++added_input_messages;
          continue;
        }
        if (!item.is_object()) continue;
        const bool has_type = item.find("type") && item.find("type")->is_string();
        const std::string itype = has_type ? item.find("type")->as_string() : "";

        if (itype == "reasoning") {
          has_pending_asst = true;
          auto append_r = [&](const JsonValue* rv) {
            if (!rv || rv->is_null()) return;
            if (rv->is_string() && !rv->as_string().empty()) {
              if (!pending_reasoning.empty()) pending_reasoning += "\n";
              pending_reasoning += rv->as_string();
            } else if (rv->is_array()) {
              for (const auto& el : rv->as_array()) {
                if (el.is_object() && el.find("text") && el.find("text")->is_string()) {
                  const std::string t = el.find("text")->as_string();
                  if (!t.empty()) {
                    if (!pending_reasoning.empty()) pending_reasoning += "\n";
                    pending_reasoning += t;
                  }
                }
              }
            }
          };
          append_r(item.find("summary"));
          append_r(item.find("content"));
        } else if (itype == "function_call" || itype == "custom_tool_call") {
          has_pending_asst = true;
          JsonValue tc = JsonValue::object();
          const std::string cid =
              item.find("call_id") ? item.find("call_id")->as_string_or("")
                                   : (item.find("id") ? item.find("id")->as_string_or("") : "");
          tc["id"] = cid;
          tc["type"] = "function";
          JsonValue fn = JsonValue::object();
          fn["name"] = item.find("name") ? item.find("name")->as_string_or("") : "";
          if (itype == "custom_tool_call") {
            JsonValue inp_obj = JsonValue::object();
            if (const auto* iv = item.find("input")) {
              inp_obj["input"] = iv->is_string() ? iv->as_string() : iv->dump();
            } else {
              inp_obj["input"] = "";
            }
            fn["arguments"] = inp_obj.dump();
          } else if (const auto* av = item.find("arguments")) {
            fn["arguments"] = av->is_string() ? av->as_string() : av->dump();
          } else {
            fn["arguments"] = "{}";
          }
          tc["function"] = std::move(fn);
          pending_tcs.push_back(std::move(tc));
        } else if (itype == "web_search_call" || itype == "compaction" ||
                   itype == "compaction_summary") {
          // Server-side / Codex replay items that do not correspond to user messages:
          // cleanly skip without breaking consecutive assistant item grouping!
          continue;
        } else if (itype == "function_call_output" || itype == "custom_tool_call_output") {
          flush_assistant();
          JsonValue tm = JsonValue::object();
          tm["role"] = "tool";
          tm["tool_call_id"] = item.find("call_id") ? item.find("call_id")->as_string_or("") : "";
          tm["content"] = normalize_content_parts(item.find("output"));
          messages.push_back(std::move(tm));
          ++added_input_messages;
        } else if (itype == "message" || itype.empty() || item.contains("role")) {
          // type == "message" (or implicit role-based message)
          const std::string role = item.find("role") ? item.find("role")->as_string_or("user") : "user";
          if (role == "assistant") {
            has_pending_asst = true;
            const JsonValue* cv = item.find("content");
            if (cv && cv->is_string()) {
              if (!pending_content.empty() && !cv->as_string().empty()) pending_content += "\n";
              pending_content += cv->as_string();
            } else if (cv && cv->is_array()) {
              for (const auto& part : cv->as_array()) {
                if (part.is_object() && part.find("text") && part.find("text")->is_string()) {
                  if (!pending_content.empty() && !part.find("text")->as_string().empty()) {
                    pending_content += "\n";
                  }
                  pending_content += part.find("text")->as_string();
                }
              }
            }
          } else {
            flush_assistant();
            JsonValue m = JsonValue::object();
            m["role"] = role;
            m["content"] = normalize_content_parts(item.find("content"));
            messages.push_back(std::move(m));
            ++added_input_messages;
          }
        } else {
          // Unknown Responses API item type (e.g., item_reference, mcp_call, file_search_call):
          // skip safely instead of fabricating an empty role:"user" message!
          continue;
        }
      }
      flush_assistant();
    } else {
      send_error_json(cfd, 400, "'input' must be a string or array");
      return;
    }

    if (added_input_messages == 0) {
      send_error_json(cfd, 400, "'input' must contain at least one valid message or tool item");
      return;
    }

    // Reorder consecutive role=="tool" results by tool_call_id BEFORE media extraction so visual
    // embeddings align 1:1 with reordered parallel tool results!
    host::reorder_tool_results_messages(messages);

    // 2. Normalize Codex 0.178.0 / 0.180.0 tools[] (function flat, namespace flattened, custom,
    //    AND opt-in native server-side web_search / web_search_preview!)
    JsonValue norm_tools = JsonValue::array();
    JsonValue echo_tools = JsonValue::array();
    bool web_search_enabled = false;
    const bool disable_tools = (tool_choice_spec.mode == ToolChoiceSpec::Mode::None);
    if (const auto* raw_tools = body.find("tools"); raw_tools && raw_tools->is_array()) {
      echo_tools = *raw_tools;
    }
    if (!disable_tools) {
      if (const auto* raw_tools = body.find("tools"); raw_tools && raw_tools->is_array()) {
        auto add_tool_entry = [&](const JsonValue& t) {
          if (!t.is_object()) return;
          const std::string ttype = t.find("type") ? t.find("type")->as_string_or("function") : "function";
          if (ttype == "web_search" || ttype == "web_search_preview") {
            bool ext_ok = true;
            if (const auto* ewa = t.find("external_web_access"); ewa && ewa->is_bool()) {
              ext_ok = ewa->as_bool();
            }
            if (ext_ok) web_search_enabled = true;
            return;
          }
          if (ttype == "code_interpreter" || ttype == "file_search") {
            return;  // Unsupported built-in OpenAI tools have no function name — skip cleanly!
          }
          if (ttype == "function") {
            if (t.find("function") && t.find("function")->is_object()) {
              norm_tools.push_back(t);
              return;
            }
            const std::string name = t.find("name") ? t.find("name")->as_string_or("") : "";
            if (name.empty()) return;
            JsonValue wrap = JsonValue::object();
            wrap["type"] = "function";
            JsonValue fn = JsonValue::object();
            fn["name"] = name;
            if (const auto* d = t.find("description")) fn["description"] = *d;
            if (const auto* p = t.find("parameters")) fn["parameters"] = *p;
            wrap["function"] = std::move(fn);
            norm_tools.push_back(std::move(wrap));
          } else if (ttype == "custom") {
            const std::string name = t.find("name") ? t.find("name")->as_string_or("") : "";
            if (name.empty()) return;
            JsonValue wrap = JsonValue::object();
            wrap["type"] = "function";
            JsonValue fn = JsonValue::object();
            fn["name"] = name;
            if (const auto* d = t.find("description")) fn["description"] = *d;
            JsonValue params = JsonValue::object();
            params["type"] = "object";
            JsonValue props = JsonValue::object();
            JsonValue inp = JsonValue::object();
            inp["type"] = "string";
            inp["description"] = "Raw tool input payload";
            props["input"] = std::move(inp);
            params["properties"] = std::move(props);
            JsonValue req_arr = JsonValue::array();
            req_arr.push_back("input");
            params["required"] = std::move(req_arr);
            fn["parameters"] = std::move(params);
            wrap["function"] = std::move(fn);
            norm_tools.push_back(std::move(wrap));
          }
        };
        for (const auto& t : raw_tools->as_array()) {
          if (!t.is_object()) continue;
          const std::string ttype = t.find("type") ? t.find("type")->as_string_or("") : "";
          if (ttype == "namespace") {
            if (const auto* inner_tools = t.find("tools"); inner_tools && inner_tools->is_array()) {
              for (const auto& it : inner_tools->as_array()) add_tool_entry(it);
            }
          } else {
            add_tool_entry(t);
          }
        }
      }
    }
    const std::string ws_tool_name =
        user_tools_contain_name(norm_tools, kBuiltinWebSearchTool)
            ? kFallbackWebSearchTool
            : kBuiltinWebSearchTool;
    const std::string wf_tool_name =
        user_tools_contain_name(norm_tools, kBuiltinWebFetchTool)
            ? kFallbackWebFetchTool
            : kBuiltinWebFetchTool;
    auto is_builtin_web_tool_name = [&](const std::string& n) {
      return n == ws_tool_name || n == wf_tool_name;
    };
    if (tool_choice_spec.mode == ToolChoiceSpec::Mode::Specific &&
        !is_builtin_web_tool_name(tool_choice_spec.specific_name)) {
      web_search_enabled = false;
    }
    JsonValue search_tools_with_builtin = norm_tools;
    if (web_search_enabled) {
      search_tools_with_builtin.push_back(make_builtin_web_search_tool(ws_tool_name));
      search_tools_with_builtin.push_back(make_builtin_web_fetch_tool(wf_tool_name));
      inject_web_search_system_hint(messages, ws_tool_name, wf_tool_name);
    }
    JsonValue active_tools =
        web_search_enabled ? search_tools_with_builtin : norm_tools;
    {
      std::string tc_apply_err;
      if (!apply_tool_choice_constraints(tool_choice_spec, active_tools, messages, tc_apply_err)) {
        send_error_json(cfd, 400, tc_apply_err);
        return;
      }
    }
    if (web_search_enabled) {
      search_tools_with_builtin = active_tools;
    } else {
      norm_tools = active_tools;
    }
    if (!response_format_hint.empty()) {
      inject_system_instruction(messages, response_format_hint);
    }
    const JsonValue* tools_ptr =
        active_tools.as_array().empty() ? nullptr : &active_tools;

    // 3. Build GenerationRequest, extract media, encode Qwen4 prompt
    const uint64_t seq = req_seq.fetch_add(1);
    runtime::GenerationRequest greq;
    greq.request_id = "resp_" + std::to_string(seq);
    greq.stream = stream;
    greq.max_new_tokens = static_cast<uint32_t>(std::clamp<int64_t>(req_max_tokens, 1, 65536));
    greq.mtp_steps_override = mtp_override;

    Status mst = extract_media_inputs(messages, greq.media_inputs);
    if (!mst) {
      send_error_json(cfd, 400, "Invalid media input: " + mst.message);
      return;
    }
    host::VisionExpansionInfo vexp;
    if (!greq.media_inputs.empty()) {
      Status vst = preprocess_media_once(cfd, greq, vexp);
      if (!vst) {
        if (vst.message == "cancelled") return;
        send_error_json(cfd, 400, "Multimodal preprocessing failed: " + vst.message);
        return;
      }
    }

    host::ChatEncodingOptions copts;
    copts.add_generation_prompt = true;
    copts.reasoning_effort.clear();
    if (const auto* ro = body.find("reasoning"); ro && ro->is_object()) {
      if (const auto* ef = ro->find("effort"); ef && ef->is_string()) {
        copts.reasoning_effort = ef->as_string();
      }
    }
    if (const auto* re = body.find("reasoning_effort"); re && re->is_string()) {
      copts.reasoning_effort = re->as_string();
    }

    bool prefilled_think_open = true;
    Status est = tokenizer.encode_chat(messages, tools_ptr, copts,
                                       greq.media_inputs.empty() ? nullptr : &vexp,
                                       greq.prompt_tokens, prefilled_think_open);
    if (!est) {
      send_error_json(cfd, 400, "Responses API encoding error: " + est.message);
      return;
    }
    std::vector<int32_t> forced_tool_prefill_tokens;
    apply_forced_tool_prefill(tool_choice_spec, tools_ptr, tokenizer, prefilled_think_open,
                              greq.thinking_budget_tokens, greq.prompt_tokens,
                              forced_tool_prefill_tokens);

    const float def_temp = prefilled_think_open ? 1.0f : 0.7f;
    const float def_top_p = prefilled_think_open ? 0.95f : 0.80f;
    {
      std::string samp_err;
      if (!parse_and_validate_sampling(body, def_temp, def_top_p, greq.sampling, samp_err)) {
        send_error_json(cfd, 400, samp_err);
        return;
      }
    }
    if (const auto* sv = body.find("seed"); sv && sv->is_number()) {
      greq.explicit_seed = true;
      greq.sampling.seed = static_cast<uint64_t>(sv->as_int(42));
    } else {
      greq.sampling.seed = make_random_seed(seq);
    }
    if (const auto* pp = body.find("presence_penalty"); pp && pp->is_number()) {
      greq.sampling.presence_penalty =
          std::clamp<float>(static_cast<float>(pp->as_double(0.0)), -2.0f, 2.0f);
    } else if (!prefilled_think_open && greq.sampling.temperature > 0.0f) {
      greq.sampling.presence_penalty = 1.5f;
    }
    if (const auto* fp = body.find("frequency_penalty"); fp && fp->is_number()) {
      greq.sampling.frequency_penalty =
          std::clamp<float>(static_cast<float>(fp->as_double(0.0)), -2.0f, 2.0f);
    }
    if (const auto* rp = body.find("repetition_penalty"); rp && rp->is_number()) {
      greq.sampling.repetition_penalty =
          std::clamp<float>(static_cast<float>(rp->as_double(1.0)), 0.1f, 5.0f);
    }

    const uint32_t max_ctx = runner->runtime_config().max_context;
    if (greq.prompt_tokens.empty() || greq.prompt_tokens.size() >= max_ctx) {
      send_error_json(cfd, 400,
                      "Prompt length (" + std::to_string(greq.prompt_tokens.size()) +
                          " tokens) exceeds max_context (" + std::to_string(max_ctx) + ")",
                      "context_length_exceeded");
      return;
    }
    greq.max_new_tokens = std::min<uint32_t>(
        greq.max_new_tokens, max_ctx - static_cast<uint32_t>(greq.prompt_tokens.size()));

    if (!runner->is_ready()) {
      send_error_json(cfd, 503,
                      "Inference engine is in standby mode (no .q4pack model loaded yet)");
      return;
    }

    const int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
                                   std::chrono::system_clock::now().time_since_epoch())
                                   .count();
    const std::string model_id =
        requested_model.empty() ? runner->model_config().hf_repo_id : requested_model;

    std::vector<std::string> stop_seqs;
    parse_stop_sequences(body.find("stop"), stop_seqs);

    uint32_t completion_tokens = 0;
    uint64_t reasoning_tokens = 0;
    uint64_t cached_input_tokens = 0;
    runtime::StreamedToken last_metrics;
    std::string raw_finish = "stop";
    size_t final_user_tool_count = 0;
    int search_rounds_executed = 0;
    std::vector<WebSearchResult> all_citations;
    const auto req_wall_t0 = std::chrono::steady_clock::now();

    auto client_ok_ptr = std::make_shared<std::atomic<bool>>(true);
    auto last_write_ptr =
        std::make_shared<std::chrono::steady_clock::time_point>(std::chrono::steady_clock::now());
    wire_client_cancel_and_keepalive(cfd, stream, greq, client_ok_ptr, last_write_ptr);

    auto log_resp_summary = [&](int http_code, const std::string& err_msg) {
      const bool cancelled = (greq.cancel_flag && greq.cancel_flag->load()) ||
                             !client_ok_ptr->load(std::memory_order_relaxed);
      const double wall_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_wall_t0)
              .count();
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(2)
          << "id=" << greq.request_id << " ep=/v1/responses http=" << http_code
          << " stream=" << (stream ? 1 : 0)
          << " profile=" << profile_name(runner->runtime_config().profile)
          << " temp=" << greq.sampling.temperature << " top_p=" << greq.sampling.top_p
          << " top_k=" << greq.sampling.top_k << " pres_pen=" << greq.sampling.presence_penalty
          << " think=" << (prefilled_think_open ? 1 : 0);
      if (greq.mtp_steps_override >= 0) oss << " mtp_ovr=" << greq.mtp_steps_override;
      oss << " prompt=" << greq.prompt_tokens.size()
          << " cached=" << std::min<uint64_t>(cached_input_tokens, greq.prompt_tokens.size())
          << " gen=" << completion_tokens << " finish=" << raw_finish
          << " cancel=" << (cancelled ? 1 : 0)
          << " tools=" << final_user_tool_count;
      if (web_search_enabled) {
        oss << " web_search_rounds=" << search_rounds_executed
            << " citations=" << all_citations.size();
      }
      oss << " wall_ms=" << wall_ms << " vit_ms=" << last_metrics.vit_encode_ms
          << " ttft_ms=" << last_metrics.ttft_ms << " decode_tps=" << last_metrics.decode_tps;
      if (!err_msg.empty()) oss << " err=\"" << err_msg << "\"";
      log_diag(http_code >= 500 ? "ait-err" : "ait-req", oss.str(), http_code >= 500);
    };

    const uint32_t orig_req_max_new =
        static_cast<uint32_t>(std::clamp<int64_t>(req_max_tokens, 1, 65536));

    auto prepare_next_resp_search_round = [&](int next_round,
                                              const JsonValue*& round_tools_out) -> Status {
      const bool strip_builtin = (next_round > kMaxWebSearchRounds);
      round_tools_out = strip_builtin
                            ? (norm_tools.as_array().empty() ? nullptr : &norm_tools)
                            : &search_tools_with_builtin;
      if (next_round == kMaxWebSearchRounds && messages.is_array() &&
          !messages.as_array().empty()) {
        auto& last_m = messages.as_array_mut().back();
        if (last_m.is_object() && last_m.find("content") && last_m.find("content")->is_string()) {
          last_m["content"] = last_m.find("content")->as_string() +
                              "\n\n[Web search limit reached (" +
                              std::to_string(kMaxWebSearchRounds) + "/" +
                              std::to_string(kMaxWebSearchRounds) + "). Do NOT call " +
                              ws_tool_name + " or " + wf_tool_name +
                              " again. Write your final answer directly in plain text now based "
                              "on the retrieved results above and cite source URLs.]";
        }
      }
      greq.prompt_tokens.clear();
      Status re_st = tokenizer.encode_chat(messages, round_tools_out, copts,
                                           greq.media_inputs.empty() ? nullptr : &vexp,
                                           greq.prompt_tokens, prefilled_think_open);
      if (!re_st) return re_st;
      if (greq.prompt_tokens.empty() || greq.prompt_tokens.size() >= max_ctx) {
        return Status::error("Context exceeded max_context during web search synthesis");
      }
      const uint32_t floor_budget =
          explicit_max_tokens ? std::min<uint32_t>(orig_req_max_new, 256U) : 256U;
      const uint32_t rem_budget = (orig_req_max_new > completion_tokens)
                                      ? (orig_req_max_new - completion_tokens)
                                      : floor_budget;
      const uint32_t target_budget =
          explicit_max_tokens
              ? std::min<uint32_t>(std::max<uint32_t>(rem_budget, 1U), orig_req_max_new)
              : std::max<uint32_t>(rem_budget, 256U);
      greq.max_new_tokens = std::min<uint32_t>(
          target_budget, max_ctx - static_cast<uint32_t>(greq.prompt_tokens.size()));
      cached_input_tokens = 0;
      return Status::ok();
    };

    auto make_response_obj = [&](const std::string& status, const JsonValue& output_arr,
                                 bool with_usage,
                                 const std::string& incomplete_reason = "") -> JsonValue {
      JsonValue r = JsonValue::object();
      r["id"] = greq.request_id;
      r["object"] = "response";
      r["created_at"] = created_ts;
      r["status"] = status;
      r["error"] = JsonValue(nullptr);
      if (!incomplete_reason.empty()) {
        JsonValue idet = JsonValue::object();
        idet["reason"] = incomplete_reason;
        r["incomplete_details"] = std::move(idet);
      } else {
        r["incomplete_details"] = JsonValue(nullptr);
      }
      r["instructions"] = req_instructions_val;
      r["metadata"] = req_metadata_val;
      r["model"] = model_id;
      r["output"] = output_arr;
      r["parallel_tool_calls"] = tool_choice_spec.parallel_tool_calls;
      r["temperature"] = static_cast<double>(greq.sampling.temperature);
      r["tool_choice"] = req_tool_choice_val;
      r["tools"] = echo_tools;
      r["top_p"] = static_cast<double>(greq.sampling.top_p);
      if (with_usage) {
        const uint64_t input_toks = static_cast<uint64_t>(greq.prompt_tokens.size());
        const uint64_t cached_toks = std::min<uint64_t>(cached_input_tokens, input_toks);
        JsonValue u = JsonValue::object();
        u["input_tokens"] = input_toks;
        JsonValue itd = JsonValue::object();
        itd["cached_tokens"] = cached_toks;
        u["input_tokens_details"] = std::move(itd);
        u["output_tokens"] = static_cast<uint64_t>(completion_tokens);
        JsonValue otd = JsonValue::object();
        otd["reasoning_tokens"] =
            std::min<uint64_t>(reasoning_tokens, static_cast<uint64_t>(completion_tokens));
        u["output_tokens_details"] = std::move(otd);
        u["total_tokens"] = input_toks + static_cast<uint64_t>(completion_tokens);
        r["usage"] = std::move(u);
      }
      return r;
    };

    if (stream) {
      if (!send_sse_headers(cfd)) return;
      *last_write_ptr = std::chrono::steady_clock::now();

      int32_t seq_num = 0;
      auto emit_ev = [&](const std::string& ev_type, JsonValue payload) -> bool {
        payload["type"] = ev_type;
        payload["sequence_number"] = seq_num++;
        const std::string frame = "event: " + ev_type + "\ndata: " + payload.dump() + "\n\n";
        const bool ok = send_str(cfd, frame);
        if (ok) {
          *last_write_ptr = std::chrono::steady_clock::now();
        } else {
          client_ok_ptr->store(false, std::memory_order_relaxed);
        }
        return ok;
      };

      {
        JsonValue p = JsonValue::object();
        p["response"] = make_response_obj("in_progress", JsonValue::array(), false);
        if (!emit_ev("response.created", std::move(p))) return;
      }
      {
        JsonValue p = JsonValue::object();
        p["response"] = make_response_obj("in_progress", JsonValue::array(), false);
        if (!emit_ev("response.in_progress", std::move(p))) return;
      }

      JsonValue final_output = JsonValue::array();
      int32_t next_out_idx = 0;
      int32_t ws_call_counter = 0;

      const JsonValue* round_tools = tools_ptr;
      for (int search_round = 0;; ++search_round) {
        if (search_round > 0) {
          Status rst = prepare_next_resp_search_round(search_round, round_tools);
          if (!rst) {
            JsonValue fp = JsonValue::object();
            JsonValue r = make_response_obj("failed", final_output, true);
            JsonValue err = JsonValue::object();
            err["code"] = "server_error";
            err["message"] = rst.message;
            r["error"] = std::move(err);
            fp["response"] = std::move(r);
            emit_ev("response.failed", std::move(fp));
            log_resp_summary(500, rst.message);
            return;
          }
        }

        raw_finish = "stop";
        host::Qwen4StreamParser parser(tokenizer, prefilled_think_open, round_tools);
        std::vector<host::StreamDelta> prefill_deltas;
        if (search_round == 0 && !forced_tool_prefill_tokens.empty()) {
          for (int32_t ptid : forced_tool_prefill_tokens) {
            auto pd = parser.push_token(ptid);
            if (!pd.reasoning_delta.empty() || !pd.content_delta.empty() ||
                !pd.tool_call_starts.empty() || !pd.tool_calls.empty()) {
              prefill_deltas.push_back(std::move(pd));
            }
          }
        }
        StopSequenceFilter stop_filter;
        stop_filter.init(stop_seqs);
        bool in_think_toks = prefilled_think_open;
        int32_t announced_user_fcs = 0;
        int32_t completed_user_fcs = 0;
        bool single_tool_cap_hit = false;

        bool reasoning_open = false;
        int32_t rs_out_idx = -1;
        const std::string rs_id =
            (search_round == 0) ? ("rs_" + std::to_string(seq))
                                : ("rs_" + std::to_string(seq) + "_" + std::to_string(search_round));
        std::string rs_accum;

        bool msg_open = false;
        int32_t msg_out_idx = -1;
        const std::string msg_id =
            (search_round == 0) ? ("msg_" + std::to_string(seq))
                                : ("msg_" + std::to_string(seq) + "_" + std::to_string(search_round));
        std::string msg_accum;

        struct ActiveFcState {
          std::string fc_id;
          std::string call_id;
          std::string name;
          int32_t output_index = -1;
        };
        std::unordered_map<int32_t, ActiveFcState> open_fcs;

        auto close_reasoning = [&]() -> bool {
          if (!reasoning_open) return true;
          reasoning_open = false;
          {
            JsonValue p = JsonValue::object();
            p["item_id"] = rs_id;
            p["output_index"] = rs_out_idx;
            p["summary_index"] = 0;
            p["text"] = rs_accum;
            if (!emit_ev("response.reasoning_summary_text.done", std::move(p))) return false;
          }
          JsonValue part = JsonValue::object();
          part["type"] = "summary_text";
          part["text"] = rs_accum;
          {
            JsonValue p = JsonValue::object();
            p["item_id"] = rs_id;
            p["output_index"] = rs_out_idx;
            p["summary_index"] = 0;
            p["part"] = part;
            if (!emit_ev("response.reasoning_summary_part.done", std::move(p))) return false;
          }
          JsonValue item = JsonValue::object();
          item["id"] = rs_id;
          item["type"] = "reasoning";
          item["status"] = "completed";
          JsonValue sum = JsonValue::array();
          sum.push_back(std::move(part));
          item["summary"] = std::move(sum);
          {
            JsonValue p = JsonValue::object();
            p["output_index"] = rs_out_idx;
            p["item"] = item;
            if (!emit_ev("response.output_item.done", std::move(p))) return false;
          }
          final_output.push_back(std::move(item));
          return true;
        };

        auto close_message = [&](bool attach_citations) -> bool {
          if (!msg_open) return true;
          msg_open = false;
          JsonValue anns = attach_citations ? build_responses_url_annotations(all_citations)
                                            : JsonValue::array();
          if (attach_citations && !anns.as_array().empty()) {
            for (size_t ai = 0; ai < anns.as_array().size(); ++ai) {
              JsonValue ap = JsonValue::object();
              ap["item_id"] = msg_id;
              ap["output_index"] = msg_out_idx;
              ap["content_index"] = 0;
              ap["annotation_index"] = static_cast<int32_t>(ai);
              ap["annotation"] = anns.as_array()[ai];
              if (!emit_ev("response.output_text.annotation.added", std::move(ap))) return false;
            }
          }
          {
            JsonValue p = JsonValue::object();
            p["item_id"] = msg_id;
            p["output_index"] = msg_out_idx;
            p["content_index"] = 0;
            p["text"] = msg_accum;
            if (!emit_ev("response.output_text.done", std::move(p))) return false;
          }
          JsonValue part = JsonValue::object();
          part["type"] = "output_text";
          part["text"] = msg_accum;
          part["annotations"] = std::move(anns);
          {
            JsonValue p = JsonValue::object();
            p["item_id"] = msg_id;
            p["output_index"] = msg_out_idx;
            p["content_index"] = 0;
            p["part"] = part;
            if (!emit_ev("response.content_part.done", std::move(p))) return false;
          }
          JsonValue item = JsonValue::object();
          item["id"] = msg_id;
          item["type"] = "message";
          item["role"] = "assistant";
          item["status"] = "completed";
          JsonValue content = JsonValue::array();
          content.push_back(std::move(part));
          item["content"] = std::move(content);
          {
            JsonValue p = JsonValue::object();
            p["output_index"] = msg_out_idx;
            p["item"] = item;
            if (!emit_ev("response.output_item.done", std::move(p))) return false;
          }
          final_output.push_back(std::move(item));
          return true;
        };

        auto emit_resp_delta = [&](const host::StreamDelta& delta) -> bool {
          if (!delta.reasoning_delta.empty()) {
            if (!reasoning_open) {
              reasoning_open = true;
              rs_out_idx = next_out_idx++;
              JsonValue item = JsonValue::object();
              item["id"] = rs_id;
              item["type"] = "reasoning";
              item["status"] = "in_progress";
              item["summary"] = JsonValue::array();
              JsonValue p = JsonValue::object();
              p["output_index"] = rs_out_idx;
              p["item"] = std::move(item);
              if (!emit_ev("response.output_item.added", std::move(p))) return false;

              JsonValue pp = JsonValue::object();
              pp["item_id"] = rs_id;
              pp["output_index"] = rs_out_idx;
              pp["summary_index"] = 0;
              JsonValue sp = JsonValue::object();
              sp["type"] = "summary_text";
              sp["text"] = "";
              pp["part"] = std::move(sp);
              if (!emit_ev("response.reasoning_summary_part.added", std::move(pp))) return false;
            }
            rs_accum += delta.reasoning_delta;
            JsonValue dp = JsonValue::object();
            dp["item_id"] = rs_id;
            dp["output_index"] = rs_out_idx;
            dp["summary_index"] = 0;
            dp["delta"] = delta.reasoning_delta;
            if (!emit_ev("response.reasoning_summary_text.delta", std::move(dp))) return false;
          }

          const std::string safe_c = stop_filter.push(delta.content_delta);
          if (!safe_c.empty()) {
            if (!close_reasoning()) return false;
            if (!msg_open) {
              msg_open = true;
              msg_out_idx = next_out_idx++;
              JsonValue item = JsonValue::object();
              item["id"] = msg_id;
              item["type"] = "message";
              item["role"] = "assistant";
              item["status"] = "in_progress";
              item["content"] = JsonValue::array();
              JsonValue p = JsonValue::object();
              p["output_index"] = msg_out_idx;
              p["item"] = std::move(item);
              if (!emit_ev("response.output_item.added", std::move(p))) return false;

              JsonValue cp = JsonValue::object();
              cp["item_id"] = msg_id;
              cp["output_index"] = msg_out_idx;
              cp["content_index"] = 0;
              JsonValue part = JsonValue::object();
              part["type"] = "output_text";
              part["text"] = "";
              part["annotations"] = JsonValue::array();
              cp["part"] = std::move(part);
              if (!emit_ev("response.content_part.added", std::move(cp))) return false;
            }
            msg_accum += safe_c;
            JsonValue dp = JsonValue::object();
            dp["item_id"] = msg_id;
            dp["output_index"] = msg_out_idx;
            dp["content_index"] = 0;
            dp["delta"] = safe_c;
            if (!emit_ev("response.output_text.delta", std::move(dp))) return false;
          }

          for (const auto& tc : delta.tool_call_starts) {
            if (web_search_enabled && is_builtin_web_tool_name(tc.name)) continue;
            if (!tool_choice_spec.parallel_tool_calls && announced_user_fcs >= 1) continue;
            if (!close_reasoning() || !close_message(false)) return false;
            ++announced_user_fcs;
            ActiveFcState st;
            st.fc_id = "fc_" + tc.id;
            st.call_id = tc.id;
            st.name = tc.name;
            st.output_index = next_out_idx++;
            JsonValue item = JsonValue::object();
            item["id"] = st.fc_id;
            item["type"] = "function_call";
            item["call_id"] = st.call_id;
            item["name"] = st.name;
            item["arguments"] = "";
            item["status"] = "in_progress";
            JsonValue p = JsonValue::object();
            p["output_index"] = st.output_index;
            p["item"] = std::move(item);
            if (!emit_ev("response.output_item.added", std::move(p))) return false;
            open_fcs[tc.index] = std::move(st);
          }

          for (const auto& tc : delta.tool_calls) {
            if (web_search_enabled && is_builtin_web_tool_name(tc.name)) continue;
            if (!tool_choice_spec.parallel_tool_calls && completed_user_fcs >= 1) continue;
            if (!close_reasoning() || !close_message(false)) return false;
            auto it = open_fcs.find(tc.index);
            ActiveFcState st;
            if (it != open_fcs.end()) {
              st = it->second;
              open_fcs.erase(it);
            } else {
              if (!tool_choice_spec.parallel_tool_calls && announced_user_fcs >= 1) continue;
              ++announced_user_fcs;
              st.fc_id = "fc_" + tc.id;
              st.call_id = tc.id;
              st.name = tc.name;
              st.output_index = next_out_idx++;
              JsonValue item = JsonValue::object();
              item["id"] = st.fc_id;
              item["type"] = "function_call";
              item["call_id"] = st.call_id;
              item["name"] = st.name;
              item["arguments"] = "";
              item["status"] = "in_progress";
              JsonValue p = JsonValue::object();
              p["output_index"] = st.output_index;
              p["item"] = std::move(item);
              if (!emit_ev("response.output_item.added", std::move(p))) return false;
            }
            {
              JsonValue dp = JsonValue::object();
              dp["item_id"] = st.fc_id;
              dp["output_index"] = st.output_index;
              dp["delta"] = tc.arguments_json;
              if (!emit_ev("response.function_call_arguments.delta", std::move(dp))) return false;
            }
            {
              JsonValue dp = JsonValue::object();
              dp["item_id"] = st.fc_id;
              dp["output_index"] = st.output_index;
              dp["arguments"] = tc.arguments_json;
              if (!emit_ev("response.function_call_arguments.done", std::move(dp))) return false;
            }
            JsonValue done_item = JsonValue::object();
            done_item["id"] = st.fc_id;
            done_item["type"] = "function_call";
            done_item["call_id"] = st.call_id;
            done_item["name"] = st.name;
            done_item["arguments"] = tc.arguments_json;
            done_item["status"] = "completed";
            {
              JsonValue dp = JsonValue::object();
              dp["output_index"] = st.output_index;
              dp["item"] = done_item;
              if (!emit_ev("response.output_item.done", std::move(dp))) return false;
            }
            final_output.push_back(std::move(done_item));
            ++completed_user_fcs;
            if (!tool_choice_spec.parallel_tool_calls && completed_user_fcs >= 1) {
              single_tool_cap_hit = true;
            }
          }
          return true;
        };

        auto flush_prefill_deltas = [&]() -> bool {
          if (prefill_deltas.empty()) return true;
          auto pending = std::move(prefill_deltas);
          prefill_deltas.clear();
          for (const auto& pd : pending) {
            if (!emit_resp_delta(pd)) return false;
          }
          return true;
        };

        Status gst = runner->generate(greq, [&](const runtime::StreamedToken& tok) -> bool {
          if (!client_ok_ptr->load(std::memory_order_relaxed)) return false;
          last_metrics = tok;
          cached_input_tokens = std::max<uint64_t>(
              cached_input_tokens, static_cast<uint64_t>(tok.prefix_cache_hit_tokens));
          if (tok.token_id < 0) {
            if (tok.is_finished) {
              raw_finish = tok.finish_reason.empty() ? "length" : tok.finish_reason;
            }
            return false;
          }
          ++completion_tokens;
          if (!flush_prefill_deltas()) return false;
          if (tok.token_id == host::Qwen4Tokenizer::kThinkOpen) {
            in_think_toks = true;
          } else if (tok.token_id == host::Qwen4Tokenizer::kThinkClose) {
            in_think_toks = false;
          } else if (in_think_toks && tok.token_id != host::Qwen4Tokenizer::kImEnd &&
                     tok.token_id != host::Qwen4Tokenizer::kEosEndoftext) {
            ++reasoning_tokens;
          }
          auto delta = parser.push_token(tok.token_id);
          if (!emit_resp_delta(delta)) return false;
          if (stop_filter.triggered) {
            raw_finish = "stop";
            return false;
          }
          if (single_tool_cap_hit) {
            raw_finish = "tool_calls";
            return false;
          }
          if (tok.is_finished && !tok.finish_reason.empty()) raw_finish = tok.finish_reason;
          return client_ok_ptr->load(std::memory_order_relaxed);
        });

        if (!client_ok_ptr->load(std::memory_order_relaxed)) {
          log_resp_summary(499, "");
          return;
        }
        if (!gst) {
          JsonValue fp = JsonValue::object();
          JsonValue r = make_response_obj("failed", final_output, true);
          JsonValue err = JsonValue::object();
          err["code"] = "server_error";
          err["message"] = gst.message;
          r["error"] = std::move(err);
          fp["response"] = std::move(r);
          emit_ev("response.failed", std::move(fp));
          log_resp_summary(500, gst.message);
          return;
        }
        if (!flush_prefill_deltas()) {
          log_resp_summary(499, "");
          return;
        }
        auto tail = parser.finish();
        if (!stop_filter.triggered && !single_tool_cap_hit) {
          if (!emit_resp_delta(tail)) {
            log_resp_summary(499, "");
            return;
          }
          const std::string rem = stop_filter.flush();
          if (!rem.empty()) {
            host::StreamDelta rem_d;
            rem_d.content_delta = rem;
            stop_filter.init({});
            if (!emit_resp_delta(rem_d)) {
              log_resp_summary(499, "");
              return;
            }
          }
        }

        std::vector<host::ParsedToolCall> builtin_calls;
        std::vector<host::ParsedToolCall> user_calls;
        for (const auto& tc : parser.all_tool_calls()) {
          if (web_search_enabled && is_builtin_web_tool_name(tc.name)) {
            builtin_calls.push_back(tc);
          } else {
            user_calls.push_back(tc);
          }
        }
        if (!tool_choice_spec.parallel_tool_calls && user_calls.size() > 1) {
          user_calls.resize(1);
        }

        if (web_search_enabled && !builtin_calls.empty() && user_calls.empty() &&
            search_round < kMaxWebSearchRounds && !stop_filter.triggered) {
          if (!close_reasoning() || !close_message(false)) {
            log_resp_summary(499, "");
            return;
          }
          ++search_rounds_executed;

          JsonValue asst_msg = JsonValue::object();
          asst_msg["role"] = "assistant";
          asst_msg["content"] = parser.full_content();
          if (!parser.full_reasoning().empty()) asst_msg["reasoning_content"] = parser.full_reasoning();
          JsonValue asst_tcs = JsonValue::array();
          for (const auto& tc : builtin_calls) {
            JsonValue jtc = JsonValue::object();
            jtc["id"] = tc.id;
            jtc["type"] = "function";
            JsonValue fn = JsonValue::object();
            fn["name"] = tc.name;
            fn["arguments"] = tc.arguments_json;
            jtc["function"] = std::move(fn);
            asst_tcs.push_back(std::move(jtc));
          }
          asst_msg["tool_calls"] = std::move(asst_tcs);
          messages.push_back(std::move(asst_msg));

          for (const auto& tc : builtin_calls) {
            if (is_client_socket_disconnected(cfd)) {
              client_ok_ptr->store(false, std::memory_order_relaxed);
              if (greq.cancel_flag) greq.cancel_flag->store(true, std::memory_order_relaxed);
              log_resp_summary(499, "");
              return;
            }
            std::string preview_q;
            {
              JsonValue qa;
              std::string qerr;
              if (parse_json(tc.arguments_json, qa, qerr) && qa.is_object()) {
                if (qa.find("query")) preview_q = qa.find("query")->as_string_or("");
                else if (qa.find("url")) preview_q = qa.find("url")->as_string_or("");
              }
            }
            const std::string ws_id =
                "ws_" + std::to_string(seq) + "_" + std::to_string(ws_call_counter++);
            const int32_t ws_out_idx = next_out_idx++;
            {
              JsonValue ws_item = JsonValue::object();
              ws_item["id"] = ws_id;
              ws_item["type"] = "web_search_call";
              ws_item["status"] = "in_progress";
              JsonValue act = JsonValue::object();
              if (tc.name == wf_tool_name) {
                act["type"] = "open_page";
                act["url"] = preview_q;
              } else {
                act["type"] = "search";
                act["query"] = preview_q;
              }
              ws_item["action"] = std::move(act);
              JsonValue p = JsonValue::object();
              p["output_index"] = ws_out_idx;
              p["item"] = std::move(ws_item);
              if (!emit_ev("response.output_item.added", std::move(p))) {
                log_resp_summary(499, "");
                return;
              }
            }
            {
              JsonValue p = JsonValue::object();
              p["item_id"] = ws_id;
              p["output_index"] = ws_out_idx;
              if (!emit_ev("response.web_search_call.in_progress", std::move(p))) {
                log_resp_summary(499, "");
                return;
              }
            }
            {
              JsonValue p = JsonValue::object();
              p["item_id"] = ws_id;
              p["output_index"] = ws_out_idx;
              if (!emit_ev("response.web_search_call.searching", std::move(p))) {
                log_resp_summary(499, "");
                return;
              }
            }

            std::string q_disp, tool_text, werr;
            execute_builtin_web_tool(tc, wf_tool_name, all_citations, q_disp, tool_text, werr,
                                     greq.cancel_flag);
            const std::string final_q = q_disp.empty() ? preview_q : q_disp;
            log_diag("ait-search",
                     "id=" + greq.request_id + " tool=" + tc.name + " q=\"" + final_q +
                         "\" total_cits=" + std::to_string(all_citations.size()) +
                         (werr.empty() ? "" : (" err=\"" + werr + "\"")));

            {
              JsonValue p = JsonValue::object();
              p["item_id"] = ws_id;
              p["output_index"] = ws_out_idx;
              if (!emit_ev("response.web_search_call.completed", std::move(p))) {
                log_resp_summary(499, "");
                return;
              }
            }
            {
              JsonValue ws_done = JsonValue::object();
              ws_done["id"] = ws_id;
              ws_done["type"] = "web_search_call";
              ws_done["status"] = "completed";
              JsonValue act = JsonValue::object();
              if (tc.name == wf_tool_name) {
                act["type"] = "open_page";
                act["url"] = final_q;
              } else {
                act["type"] = "search";
                act["query"] = final_q;
                JsonValue qs = JsonValue::array();
                qs.push_back(final_q);
                act["queries"] = std::move(qs);
              }
              ws_done["action"] = std::move(act);
              JsonValue p = JsonValue::object();
              p["output_index"] = ws_out_idx;
              p["item"] = ws_done;
              if (!emit_ev("response.output_item.done", std::move(p))) {
                log_resp_summary(499, "");
                return;
              }
              final_output.push_back(std::move(ws_done));
            }
            JsonValue tmsg = JsonValue::object();
            tmsg["role"] = "tool";
            tmsg["tool_call_id"] = tc.id;
            tmsg["content"] = tool_text;
            messages.push_back(std::move(tmsg));
          }
          continue;
        }
        if (web_search_enabled && !builtin_calls.empty() && user_calls.empty() &&
            search_round == kMaxWebSearchRounds && parser.full_content().empty() &&
            !stop_filter.triggered) {
          JsonValue umsg = JsonValue::object();
          umsg["role"] = "user";
          umsg["content"] =
              "Web search budget reached. Now write your final answer directly in plain text "
              "using the results already retrieved above and cite source URLs.";
          messages.push_back(std::move(umsg));
          continue;
        }

        final_user_tool_count = user_calls.size();
        close_reasoning();
        close_message(!all_citations.empty());
        const bool is_incomplete = (raw_finish == "length" && !stop_filter.triggered);
        JsonValue cp = JsonValue::object();
        cp["response"] = make_response_obj(
            is_incomplete ? "incomplete" : "completed", final_output, true,
            is_incomplete ? "max_output_tokens" : "");
        emit_ev(is_incomplete ? "response.incomplete" : "response.completed", std::move(cp));
        log_resp_summary(200, "");
        return;
      }
    } else {
      JsonValue completed_ws_items = JsonValue::array();
      int32_t ws_call_counter = 0;
      const JsonValue* round_tools = tools_ptr;
      for (int search_round = 0;; ++search_round) {
        if (search_round > 0) {
          Status rst = prepare_next_resp_search_round(search_round, round_tools);
          if (!rst) {
            send_error_json(cfd, 500, rst.message);
            log_resp_summary(500, rst.message);
            return;
          }
        }

        raw_finish = "stop";
        host::Qwen4StreamParser parser(tokenizer, prefilled_think_open, round_tools);
        if (search_round == 0) {
          for (int32_t ptid : forced_tool_prefill_tokens) {
            (void)parser.push_token(ptid);
          }
        }
        StopSequenceFilter stop_filter;
        stop_filter.init(stop_seqs);
        std::string filtered_content;
        bool in_think_toks = prefilled_think_open;
        int32_t completed_user_fcs = 0;

        Status gst = runner->generate(greq, [&](const runtime::StreamedToken& tok) -> bool {
          last_metrics = tok;
          cached_input_tokens = std::max<uint64_t>(
              cached_input_tokens, static_cast<uint64_t>(tok.prefix_cache_hit_tokens));
          if (tok.token_id < 0) {
            if (tok.is_finished) {
              raw_finish = tok.finish_reason.empty() ? "length" : tok.finish_reason;
            }
            return false;
          }
          ++completion_tokens;
          if (tok.token_id == host::Qwen4Tokenizer::kThinkOpen) {
            in_think_toks = true;
          } else if (tok.token_id == host::Qwen4Tokenizer::kThinkClose) {
            in_think_toks = false;
          } else if (in_think_toks && tok.token_id != host::Qwen4Tokenizer::kImEnd &&
                     tok.token_id != host::Qwen4Tokenizer::kEosEndoftext) {
            ++reasoning_tokens;
          }
          auto delta = parser.push_token(tok.token_id);
          filtered_content += stop_filter.push(delta.content_delta);
          for (const auto& tc : delta.tool_calls) {
            if (!(web_search_enabled && is_builtin_web_tool_name(tc.name))) {
              ++completed_user_fcs;
            }
          }
          if (stop_filter.triggered) {
            raw_finish = "stop";
            return false;
          }
          if (!tool_choice_spec.parallel_tool_calls && completed_user_fcs >= 1) {
            raw_finish = "tool_calls";
            return false;
          }
          if (tok.is_finished && !tok.finish_reason.empty()) raw_finish = tok.finish_reason;
          return true;
        });
        if (!client_ok_ptr->load(std::memory_order_relaxed)) {
          log_resp_summary(499, "");
          return;
        }
        if (!gst) {
          send_error_json(cfd, 500, gst.message);
          log_resp_summary(500, gst.message);
          return;
        }
        auto tail = parser.finish();
        if (!stop_filter.triggered) {
          filtered_content += stop_filter.push(tail.content_delta);
          filtered_content += stop_filter.flush();
        }

        std::vector<host::ParsedToolCall> builtin_calls;
        std::vector<host::ParsedToolCall> user_calls;
        for (const auto& tc : parser.all_tool_calls()) {
          if (web_search_enabled && is_builtin_web_tool_name(tc.name)) {
            builtin_calls.push_back(tc);
          } else {
            user_calls.push_back(tc);
          }
        }
        if (!tool_choice_spec.parallel_tool_calls && user_calls.size() > 1) {
          user_calls.resize(1);
        }

        if (web_search_enabled && !builtin_calls.empty() && user_calls.empty() &&
            search_round < kMaxWebSearchRounds && !stop_filter.triggered) {
          ++search_rounds_executed;
          JsonValue asst_msg = JsonValue::object();
          asst_msg["role"] = "assistant";
          asst_msg["content"] = parser.full_content();
          if (!parser.full_reasoning().empty()) asst_msg["reasoning_content"] = parser.full_reasoning();
          JsonValue asst_tcs = JsonValue::array();
          for (const auto& tc : builtin_calls) {
            JsonValue jtc = JsonValue::object();
            jtc["id"] = tc.id;
            jtc["type"] = "function";
            JsonValue fn = JsonValue::object();
            fn["name"] = tc.name;
            fn["arguments"] = tc.arguments_json;
            jtc["function"] = std::move(fn);
            asst_tcs.push_back(std::move(jtc));
          }
          asst_msg["tool_calls"] = std::move(asst_tcs);
          messages.push_back(std::move(asst_msg));

          for (const auto& tc : builtin_calls) {
            if (is_client_socket_disconnected(cfd)) {
              client_ok_ptr->store(false, std::memory_order_relaxed);
              if (greq.cancel_flag) greq.cancel_flag->store(true, std::memory_order_relaxed);
              log_resp_summary(499, "");
              return;
            }
            std::string q_disp, tool_text, werr;
            execute_builtin_web_tool(tc, wf_tool_name, all_citations, q_disp, tool_text, werr,
                                     greq.cancel_flag);
            log_diag("ait-search",
                     "id=" + greq.request_id + " tool=" + tc.name + " q=\"" + q_disp +
                         "\" total_cits=" + std::to_string(all_citations.size()) +
                         (werr.empty() ? "" : (" err=\"" + werr + "\"")));
            JsonValue ws_done = JsonValue::object();
            ws_done["id"] = "ws_" + std::to_string(seq) + "_" + std::to_string(ws_call_counter++);
            ws_done["type"] = "web_search_call";
            ws_done["status"] = "completed";
            JsonValue act = JsonValue::object();
            if (tc.name == wf_tool_name) {
              act["type"] = "open_page";
              act["url"] = q_disp;
            } else {
              act["type"] = "search";
              act["query"] = q_disp;
              JsonValue qs = JsonValue::array();
              qs.push_back(q_disp);
              act["queries"] = std::move(qs);
            }
            ws_done["action"] = std::move(act);
            completed_ws_items.push_back(std::move(ws_done));

            JsonValue tmsg = JsonValue::object();
            tmsg["role"] = "tool";
            tmsg["tool_call_id"] = tc.id;
            tmsg["content"] = tool_text;
            messages.push_back(std::move(tmsg));
          }
          continue;
        }
        if (web_search_enabled && !builtin_calls.empty() && user_calls.empty() &&
            search_round == kMaxWebSearchRounds && parser.full_content().empty() &&
            !stop_filter.triggered) {
          JsonValue umsg = JsonValue::object();
          umsg["role"] = "user";
          umsg["content"] =
              "Web search budget reached. Now write your final answer directly in plain text "
              "using the results already retrieved above and cite source URLs.";
          messages.push_back(std::move(umsg));
          continue;
        }

        final_user_tool_count = user_calls.size();
        std::string final_text = stop_seqs.empty() ? parser.full_content() : filtered_content;
        if (json_mode_active && user_calls.empty()) {
          final_text = strip_json_code_fence_if_valid(final_text);
        }

        const bool is_incomplete = (raw_finish == "length" && !stop_filter.triggered);
        JsonValue output = JsonValue::array();
        for (const auto& wsi : completed_ws_items.as_array()) {
          output.push_back(wsi);
        }
        if (!parser.full_reasoning().empty()) {
          JsonValue rs = JsonValue::object();
          rs["id"] = "rs_" + std::to_string(seq);
          rs["type"] = "reasoning";
          rs["status"] = is_incomplete && final_text.empty() ? "incomplete" : "completed";
          JsonValue sum = JsonValue::array();
          JsonValue sp = JsonValue::object();
          sp["type"] = "summary_text";
          sp["text"] = parser.full_reasoning();
          sum.push_back(std::move(sp));
          rs["summary"] = std::move(sum);
          output.push_back(std::move(rs));
        }
        if (!final_text.empty() || user_calls.empty()) {
          JsonValue msg = JsonValue::object();
          msg["id"] = "msg_" + std::to_string(seq);
          msg["type"] = "message";
          msg["role"] = "assistant";
          msg["status"] = is_incomplete ? "incomplete" : "completed";
          JsonValue content = JsonValue::array();
          JsonValue tp = JsonValue::object();
          tp["type"] = "output_text";
          tp["text"] = final_text;
          tp["annotations"] = build_responses_url_annotations(all_citations);
          content.push_back(std::move(tp));
          msg["content"] = std::move(content);
          output.push_back(std::move(msg));
        }
        for (const auto& tc : user_calls) {
          JsonValue fc = JsonValue::object();
          fc["id"] = "fc_" + tc.id;
          fc["type"] = "function_call";
          fc["call_id"] = tc.id;
          fc["name"] = tc.name;
          fc["arguments"] = tc.arguments_json;
          fc["status"] = "completed";
          output.push_back(std::move(fc));
        }

        JsonValue resp = make_response_obj(
            is_incomplete ? "incomplete" : "completed", output, true,
            is_incomplete ? "max_output_tokens" : "");
        resp["output_text"] = final_text;
        send_json(cfd, 200, resp);
        log_resp_summary(200, "");
        return;
      }
    }
  }

  // =========================================================================
  // POST /v1/messages (Anthropic Messages API — Claude Code, incl. ?beta=true!)
  // =========================================================================
  void handle_anthropic_messages(int cfd, const HttpRequest& req) {
    JsonValue body;
    std::string perr;
    if (!parse_json(req.body, body, perr) || !body.is_object()) {
      send_anthropic_error_json(cfd, 400, "invalid_request_error", "Invalid JSON body: " + perr);
      return;
    }

    const JsonValue* in_msgs = body.find("messages");
    if (!in_msgs || !in_msgs->is_array() || in_msgs->as_array().empty()) {
      send_anthropic_error_json(cfd, 400, "invalid_request_error", "Missing or empty 'messages' array");
      return;
    }

    const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
    int64_t req_max_tokens = 16384;
    if (const auto* mt = body.find("max_tokens"); mt && !mt->is_null()) {
      if (!mt->is_number() || mt->as_int(0) <= 0) {
        send_anthropic_error_json(cfd, 400, "invalid_request_error", "'max_tokens' must be positive");
        return;
      }
      req_max_tokens = mt->as_int(16384);
    }

    ToolChoiceSpec tool_choice_spec;
    {
      std::string tc_err;
      if (!parse_anthropic_tool_choice(body, tool_choice_spec, tc_err)) {
        send_anthropic_error_json(cfd, 400, "invalid_request_error", tc_err);
        return;
      }
    }

    int32_t mtp_override = -1;
    {
      std::string mtp_err;
      if (!parse_optional_mtp_steps(body, mtp_override, mtp_err)) {
        send_anthropic_error_json(cfd, 400, "invalid_request_error", mtp_err);
        return;
      }
    }

    // 1. Convert Anthropic system + messages[] -> OpenAI-shaped messages[] for Qwen4ChatEncoder
    JsonValue messages = JsonValue::array();
    if (const auto* sys = body.find("system"); sys && !sys->is_null()) {
      std::string sys_text;
      if (sys->is_string()) {
        sys_text = sys->as_string();
      } else if (sys->is_array()) {
        for (const auto& blk : sys->as_array()) {
          if (blk.is_object() && blk.find("text") && blk.find("text")->is_string()) {
            if (!sys_text.empty()) sys_text += "\n";
            sys_text += blk.find("text")->as_string();
          }
        }
      }
      if (!sys_text.empty()) {
        JsonValue sm = JsonValue::object();
        sm["role"] = "system";
        sm["content"] = sys_text;
        messages.push_back(std::move(sm));
      }
    }

    auto convert_anth_media_block = [](const JsonValue& blk, bool is_video, JsonValue& out_part,
                                       std::string& out_err) -> bool {
      const auto* src = blk.find("source");
      if (!src || !src->is_object()) {
        out_err = std::string("Anthropic ") + (is_video ? "video" : "image") +
                  " block missing 'source' object";
        return false;
      }
      const std::string stype =
          src->find("type") ? lower_ascii(src->find("type")->as_string_or("")) : "";
      if (stype == "url") {
        out_err = "Anthropic media source.type='url' is not supported over HTTP; provide base64-encoded media with source.type='base64'";
        return false;
      }
      if (!stype.empty() && stype != "base64") {
        out_err = "Unsupported Anthropic media source.type='" + stype + "' (expected 'base64')";
        return false;
      }
      const std::string d_s = src->find("data") ? src->find("data")->as_string_or("") : "";
      if (d_s.empty()) {
        out_err = "Empty base64 media payload in Anthropic media block";
        return false;
      }
      const std::string mt_s =
          src->find("media_type")
              ? src->find("media_type")->as_string_or(is_video ? "video/mp4" : "image/png")
              : (is_video ? "video/mp4" : "image/png");
      if (is_video) {
        double fps = 2.0;
        if (const auto* f = blk.find("fps"); f && f->is_number()) fps = f->as_double(2.0);
        else if (const auto* f2 = src->find("fps"); f2 && f2->is_number()) fps = f2->as_double(2.0);
        out_part = JsonValue::object();
        out_part["type"] = "video_url";
        JsonValue vu = JsonValue::object();
        vu["url"] = "data:" + mt_s + ";base64," + d_s;
        vu["fps"] = fps;
        out_part["video_url"] = std::move(vu);
      } else {
        out_part = JsonValue::object();
        out_part["type"] = "image_url";
        JsonValue iu = JsonValue::object();
        iu["url"] = "data:" + mt_s + ";base64," + d_s;
        out_part["image_url"] = std::move(iu);
      }
      return true;
    };

    size_t added_non_sys_msgs = 0;
    for (const auto& m : in_msgs->as_array()) {
      if (!m.is_object()) continue;
      const std::string role = m.find("role") ? m.find("role")->as_string_or("user") : "user";
      const JsonValue* content = m.find("content");
      if (!content || content->is_string()) {
        JsonValue nm = JsonValue::object();
        nm["role"] = role;
        nm["content"] = content ? content->as_string_or("") : "";
        messages.push_back(std::move(nm));
        ++added_non_sys_msgs;
        continue;
      }
      if (!content->is_array()) {
        send_anthropic_error_json(cfd, 400, "invalid_request_error",
                                  "Message 'content' must be a string or non-empty array");
        return;
      }
      if (content->as_array().empty()) {
        send_anthropic_error_json(cfd, 400, "invalid_request_error",
                                  "Message 'content' array must not be empty");
        return;
      }

      if (role == "assistant") {
        std::string reasoning, text;
        JsonValue tcs = JsonValue::array();
        for (const auto& blk : content->as_array()) {
          if (!blk.is_object()) continue;
          const std::string bt = blk.find("type") ? blk.find("type")->as_string_or("") : "";
          if (bt == "thinking") {
            const std::string th = blk.find("thinking") ? blk.find("thinking")->as_string_or("") : "";
            if (!th.empty()) {
              if (!reasoning.empty()) reasoning += "\n";
              reasoning += th;
            }
          } else if (bt == "text") {
            const std::string tx = blk.find("text") ? blk.find("text")->as_string_or("") : "";
            if (!tx.empty()) {
              if (!text.empty()) text += "\n";
              text += tx;
            }
          } else if (bt == "tool_use") {
            JsonValue tc = JsonValue::object();
            tc["id"] = blk.find("id") ? blk.find("id")->as_string_or("") : "";
            tc["type"] = "function";
            JsonValue fn = JsonValue::object();
            fn["name"] = blk.find("name") ? blk.find("name")->as_string_or("") : "";
            fn["arguments"] = blk.find("input") ? blk.find("input")->dump() : "{}";
            tc["function"] = std::move(fn);
            tcs.push_back(std::move(tc));
          }
        }
        JsonValue am = JsonValue::object();
        am["role"] = "assistant";
        am["content"] = text;
        if (!reasoning.empty()) am["reasoning_content"] = reasoning;
        if (!tcs.as_array().empty()) am["tool_calls"] = std::move(tcs);
        messages.push_back(std::move(am));
        ++added_non_sys_msgs;
      } else {
        // User turn may contain tool_result blocks (which map to role:"tool") and/or text/image/video blocks
        JsonValue user_parts = JsonValue::array();
        auto flush_user = [&]() {
          if (user_parts.as_array().empty()) return;
          JsonValue um = JsonValue::object();
          um["role"] = role;
          um["content"] = std::move(user_parts);
          messages.push_back(std::move(um));
          ++added_non_sys_msgs;
          user_parts = JsonValue::array();
        };
        for (const auto& blk : content->as_array()) {
          if (!blk.is_object()) continue;
          const std::string bt = blk.find("type") ? blk.find("type")->as_string_or("") : "";
          if (bt == "tool_result") {
            flush_user();
            JsonValue tm = JsonValue::object();
            tm["role"] = "tool";
            tm["tool_call_id"] =
                blk.find("tool_use_id") ? blk.find("tool_use_id")->as_string_or("") : "";
            const bool is_err = blk.find("is_error") && blk.find("is_error")->as_bool(false);
            if (const auto* tc = blk.find("content")) {
              if (tc->is_string()) {
                const std::string& raw_s = tc->as_string();
                tm["content"] =
                    is_err ? (raw_s.empty() ? std::string("[Tool Error] Tool execution failed")
                                            : (std::string("[Tool Error] ") + raw_s))
                           : raw_s;
              } else if (tc->is_array()) {
                JsonValue tparts = JsonValue::array();
                if (is_err) {
                  JsonValue ep = JsonValue::object();
                  ep["type"] = "text";
                  ep["text"] = "[Tool Error] ";
                  tparts.push_back(std::move(ep));
                }
                for (const auto& p : tc->as_array()) {
                  if (p.is_object() && p.find("type")) {
                    const std::string pt = p.find("type")->as_string_or("");
                    if (pt == "image" || pt == "video") {
                      JsonValue mp;
                      std::string merr;
                      if (!convert_anth_media_block(p, pt == "video", mp, merr)) {
                        send_anthropic_error_json(cfd, 400, "invalid_request_error", merr);
                        return;
                      }
                      tparts.push_back(std::move(mp));
                      continue;
                    }
                  }
                  tparts.push_back(p);
                }
                tm["content"] = std::move(tparts);
              } else {
                const std::string dumped = tc->dump();
                tm["content"] = is_err ? (std::string("[Tool Error] ") + dumped) : dumped;
              }
            } else {
              tm["content"] = is_err ? "[Tool Error] Tool execution failed" : "";
            }
            messages.push_back(std::move(tm));
            ++added_non_sys_msgs;
          } else if (bt == "text") {
            JsonValue tp = JsonValue::object();
            tp["type"] = "text";
            tp["text"] = blk.find("text") ? blk.find("text")->as_string_or("") : "";
            user_parts.push_back(std::move(tp));
          } else if (bt == "image" || bt == "video") {
            JsonValue mp;
            std::string merr;
            if (!convert_anth_media_block(blk, bt == "video", mp, merr)) {
              send_anthropic_error_json(cfd, 400, "invalid_request_error", merr);
              return;
            }
            user_parts.push_back(std::move(mp));
          }
        }
        flush_user();
      }
    }

    if (added_non_sys_msgs == 0) {
      send_anthropic_error_json(cfd, 400, "invalid_request_error",
                                "At least one non-empty message is required");
      return;
    }

    // Reorder consecutive role=="tool" results by tool_call_id BEFORE media extraction so visual
    // embeddings align 1:1 with reordered parallel tool results!
    host::reorder_tool_results_messages(messages);

    // 2. Convert Anthropic tools[] ({name, description, input_schema}) -> OpenAI tools[]
    JsonValue norm_tools = JsonValue::array();
    const bool disable_tools = (tool_choice_spec.mode == ToolChoiceSpec::Mode::None);
    if (!disable_tools) {
      if (const auto* raw_tools = body.find("tools"); raw_tools && raw_tools->is_array()) {
        for (const auto& t : raw_tools->as_array()) {
          if (!t.is_object()) continue;
          const std::string name = t.find("name") ? t.find("name")->as_string_or("") : "";
          if (name.empty()) continue;
          JsonValue wrap = JsonValue::object();
          wrap["type"] = "function";
          JsonValue fn = JsonValue::object();
          fn["name"] = name;
          if (const auto* d = t.find("description")) fn["description"] = *d;
          if (const auto* is = t.find("input_schema")) fn["parameters"] = *is;
          wrap["function"] = std::move(fn);
          norm_tools.push_back(std::move(wrap));
        }
      }
    }
    {
      std::string tc_apply_err;
      if (!apply_tool_choice_constraints(tool_choice_spec, norm_tools, messages, tc_apply_err)) {
        send_anthropic_error_json(cfd, 400, "invalid_request_error", tc_apply_err);
        return;
      }
    }
    const JsonValue* tools_ptr = norm_tools.as_array().empty() ? nullptr : &norm_tools;

    // 3. Build GenerationRequest + vision preproc + Qwen4 chat encode
    const uint64_t seq = req_seq.fetch_add(1);
    runtime::GenerationRequest greq;
    greq.request_id = "msg_" + std::to_string(seq);
    greq.stream = stream;
    greq.max_new_tokens = static_cast<uint32_t>(std::clamp<int64_t>(req_max_tokens, 1, 65536));
    greq.mtp_steps_override = mtp_override;

    host::ChatEncodingOptions copts;
    copts.add_generation_prompt = true;
    copts.reasoning_effort.clear();
    if (const auto* th = body.find("thinking"); th && th->is_object()) {
      const std::string ttype = th->find("type") ? lower_ascii(th->find("type")->as_string_or("")) : "";
      if (ttype == "disabled") {
        copts.has_enable_thinking = true;
        copts.enable_thinking = false;
      } else if (ttype == "enabled") {
        copts.has_enable_thinking = true;
        copts.enable_thinking = true;
        if (const auto* bt = th->find("budget_tokens"); bt && !bt->is_null()) {
          if (!bt->is_number()) {
            send_anthropic_error_json(cfd, 400, "invalid_request_error",
                                      "'thinking.budget_tokens' must be an integer");
            return;
          }
          const int64_t budget = bt->as_int(0);
          if (budget < 1 || budget >= req_max_tokens) {
            send_anthropic_error_json(
                cfd, 400, "invalid_request_error",
                "'thinking.budget_tokens' (" + std::to_string(budget) +
                    ") must be >= 1 and strictly less than 'max_tokens' (" +
                    std::to_string(req_max_tokens) + ")");
            return;
          }
          greq.thinking_budget_tokens = static_cast<int32_t>(std::min<int64_t>(budget, 65536));
        }
      } else if (!ttype.empty()) {
        send_anthropic_error_json(cfd, 400, "invalid_request_error",
                                  "Unsupported thinking.type: " + ttype);
        return;
      }
    }

    Status mst = extract_media_inputs(messages, greq.media_inputs);
    if (!mst) {
      send_anthropic_error_json(cfd, 400, "invalid_request_error", mst.message);
      return;
    }
    host::VisionExpansionInfo vexp;
    if (!greq.media_inputs.empty()) {
      Status vst = preprocess_media_once(cfd, greq, vexp);
      if (!vst) {
        if (vst.message == "cancelled") return;
        send_anthropic_error_json(cfd, 400, "invalid_request_error", vst.message);
        return;
      }
    }

    bool prefilled_think_open = true;
    Status est = tokenizer.encode_chat(messages, tools_ptr, copts,
                                       greq.media_inputs.empty() ? nullptr : &vexp,
                                       greq.prompt_tokens, prefilled_think_open);
    if (!est) {
      send_anthropic_error_json(cfd, 400, "invalid_request_error", est.message);
      return;
    }
    std::vector<int32_t> forced_tool_prefill_tokens;
    apply_forced_tool_prefill(tool_choice_spec, tools_ptr, tokenizer, prefilled_think_open,
                              greq.thinking_budget_tokens, greq.prompt_tokens,
                              forced_tool_prefill_tokens);

    const float def_temp = prefilled_think_open ? 1.0f : 0.7f;
    const float def_top_p = prefilled_think_open ? 0.95f : 0.80f;
    {
      std::string samp_err;
      if (!parse_and_validate_sampling(body, def_temp, def_top_p, greq.sampling, samp_err)) {
        send_anthropic_error_json(cfd, 400, "invalid_request_error", samp_err);
        return;
      }
    }
    greq.sampling.seed = make_random_seed(seq);
    if (!prefilled_think_open && greq.sampling.temperature > 0.0f) {
      greq.sampling.presence_penalty = 1.5f;
    }

    const uint32_t max_ctx = runner->runtime_config().max_context;
    if (greq.prompt_tokens.empty() || greq.prompt_tokens.size() >= max_ctx) {
      // Return HTTP 413 so Claude Code triggers automatic conversation compaction!
      send_anthropic_error_json(cfd, 413, "invalid_request_error",
                                "prompt is too long: " + std::to_string(greq.prompt_tokens.size()) +
                                    " tokens > " + std::to_string(max_ctx) + " maximum");
      return;
    }
    greq.max_new_tokens = std::min<uint32_t>(
        greq.max_new_tokens, max_ctx - static_cast<uint32_t>(greq.prompt_tokens.size()));

    if (!runner->is_ready()) {
      send_anthropic_error_json(cfd, 503, "overloaded_error",
                                "Inference engine is in standby mode");
      return;
    }

    const std::string model_id =
        body.find("model") ? body.find("model")->as_string_or(runner->model_config().hf_repo_id)
                           : runner->model_config().hf_repo_id;

    std::vector<std::string> stop_seqs;
    parse_stop_sequences(body.find("stop_sequences"), stop_seqs);
    StopSequenceFilter stop_filter;
    stop_filter.init(stop_seqs);

    host::Qwen4StreamParser parser(tokenizer, prefilled_think_open, tools_ptr);
    std::vector<host::StreamDelta> prefill_deltas;
    for (int32_t ptid : forced_tool_prefill_tokens) {
      auto pd = parser.push_token(ptid);
      if (!pd.reasoning_delta.empty() || !pd.content_delta.empty() ||
          !pd.tool_call_starts.empty() || !pd.tool_calls.empty()) {
        prefill_deltas.push_back(std::move(pd));
      }
    }
    uint32_t completion_tokens = 0;
    uint64_t cached_input_tokens = 0;
    runtime::StreamedToken last_metrics;
    std::string raw_finish = "stop";
    const auto req_wall_t0 = std::chrono::steady_clock::now();

    auto client_ok_ptr = std::make_shared<std::atomic<bool>>(true);
    auto last_write_ptr =
        std::make_shared<std::chrono::steady_clock::time_point>(std::chrono::steady_clock::now());
    wire_client_cancel_and_keepalive(cfd, stream, greq, client_ok_ptr, last_write_ptr);

    auto map_stop_reason = [&]() -> std::string {
      if (stop_filter.triggered) return "stop_sequence";
      if (parser.has_tool_calls()) return "tool_use";
      if (raw_finish == "length") return "max_tokens";
      return "end_turn";
    };

    auto log_msg_summary = [&](int http_code, const std::string& err_msg) {
      const bool cancelled = (greq.cancel_flag && greq.cancel_flag->load()) ||
                             !client_ok_ptr->load(std::memory_order_relaxed);
      const double wall_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_wall_t0)
              .count();
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(2)
          << "id=" << greq.request_id << " ep=/v1/messages http=" << http_code
          << " stream=" << (stream ? 1 : 0)
          << " profile=" << profile_name(runner->runtime_config().profile)
          << " temp=" << greq.sampling.temperature << " top_p=" << greq.sampling.top_p
          << " top_k=" << greq.sampling.top_k << " pres_pen=" << greq.sampling.presence_penalty
          << " think=" << (prefilled_think_open ? 1 : 0);
      if (greq.mtp_steps_override >= 0) oss << " mtp_ovr=" << greq.mtp_steps_override;
      if (greq.thinking_budget_tokens > 0) oss << " think_budget=" << greq.thinking_budget_tokens;
      oss << " prompt=" << greq.prompt_tokens.size()
          << " cached=" << std::min<uint64_t>(cached_input_tokens, greq.prompt_tokens.size())
          << " gen=" << completion_tokens << " finish=" << map_stop_reason()
          << " cancel=" << (cancelled ? 1 : 0)
          << " tools=" << parser.all_tool_calls().size()
          << " wall_ms=" << wall_ms << " vit_ms=" << last_metrics.vit_encode_ms
          << " ttft_ms=" << last_metrics.ttft_ms << " decode_tps=" << last_metrics.decode_tps;
      if (!err_msg.empty()) oss << " err=\"" << err_msg << "\"";
      log_diag(http_code >= 500 ? "ait-err" : "ait-req", oss.str(), http_code >= 500);
    };

    constexpr const char* kAnthropicThinkingSignature = "ait-qwen4-thinking";

    if (stream) {
      if (!send_sse_headers(cfd)) return;
      *last_write_ptr = std::chrono::steady_clock::now();

      auto emit_ev = [&](const std::string& ev_type, const JsonValue& payload) -> bool {
        const std::string frame = "event: " + ev_type + "\ndata: " + payload.dump() + "\n\n";
        const bool ok = send_str(cfd, frame);
        if (ok) {
          *last_write_ptr = std::chrono::steady_clock::now();
        } else {
          client_ok_ptr->store(false, std::memory_order_relaxed);
        }
        return ok;
      };

      // Emit message_start lazily once prefix cache hit count is known (first token or completion)
      bool message_started = false;
      auto ensure_message_started = [&]() -> bool {
        if (message_started) return true;
        message_started = true;
        const uint64_t input_toks = static_cast<uint64_t>(greq.prompt_tokens.size());
        const uint64_t cached_toks = std::min<uint64_t>(cached_input_tokens, input_toks);
        const uint64_t uncached_input_toks =
            (input_toks >= cached_toks) ? (input_toks - cached_toks) : 0ULL;
        JsonValue ms = JsonValue::object();
        ms["type"] = "message_start";
        JsonValue msg = JsonValue::object();
        msg["id"] = greq.request_id;
        msg["type"] = "message";
        msg["role"] = "assistant";
        msg["model"] = model_id;
        msg["content"] = JsonValue::array();
        msg["stop_reason"] = JsonValue(nullptr);
        msg["stop_sequence"] = JsonValue(nullptr);
        JsonValue usage = JsonValue::object();
        usage["input_tokens"] = uncached_input_toks;
        usage["cache_creation_input_tokens"] = static_cast<uint64_t>(0);
        usage["cache_read_input_tokens"] = cached_toks;
        usage["output_tokens"] = static_cast<uint64_t>(0);
        msg["usage"] = std::move(usage);
        ms["message"] = std::move(msg);
        return emit_ev("message_start", ms);
      };

      int32_t next_blk_idx = 0;
      bool thinking_open = false;
      int32_t thinking_blk_idx = -1;
      bool text_open = false;
      int32_t text_blk_idx = -1;
      std::unordered_map<int32_t, int32_t> open_tool_blks;
      int32_t announced_anth_tools = 0;
      int32_t completed_anth_tools = 0;
      bool single_tool_cap_hit = false;

      auto close_thinking_block = [&]() -> bool {
        if (!thinking_open) return true;
        thinking_open = false;
        // Emit non-empty synthetic signature_delta before closing so Python `anthropic` SDK
        // ThinkingBlock Pydantic validation AND Claude Code/DSH both pass cleanly!
        {
          JsonValue sev = JsonValue::object();
          sev["type"] = "content_block_delta";
          sev["index"] = thinking_blk_idx;
          JsonValue sd = JsonValue::object();
          sd["type"] = "signature_delta";
          sd["signature"] = kAnthropicThinkingSignature;
          sev["delta"] = std::move(sd);
          if (!emit_ev("content_block_delta", sev)) return false;
        }
        JsonValue ev = JsonValue::object();
        ev["type"] = "content_block_stop";
        ev["index"] = thinking_blk_idx;
        return emit_ev("content_block_stop", ev);
      };

      auto close_block = [&](bool& is_open, int32_t blk_idx) -> bool {
        if (!is_open) return true;
        is_open = false;
        JsonValue ev = JsonValue::object();
        ev["type"] = "content_block_stop";
        ev["index"] = blk_idx;
        return emit_ev("content_block_stop", ev);
      };

      auto close_all_open_tool_blocks = [&]() -> bool {
        if (open_tool_blks.empty()) return true;
        std::vector<int32_t> blk_indices;
        blk_indices.reserve(open_tool_blks.size());
        for (const auto& [tidx, bidx] : open_tool_blks) {
          (void)tidx;
          blk_indices.push_back(bidx);
        }
        open_tool_blks.clear();
        std::sort(blk_indices.begin(), blk_indices.end());
        for (int32_t bidx : blk_indices) {
          JsonValue ev = JsonValue::object();
          ev["type"] = "content_block_stop";
          ev["index"] = bidx;
          if (!emit_ev("content_block_stop", ev)) return false;
        }
        return true;
      };

      auto emit_anth_delta = [&](const host::StreamDelta& delta) -> bool {
        if (!delta.reasoning_delta.empty()) {
          if (!thinking_open) {
            thinking_open = true;
            thinking_blk_idx = next_blk_idx++;
            JsonValue ev = JsonValue::object();
            ev["type"] = "content_block_start";
            ev["index"] = thinking_blk_idx;
            JsonValue cb = JsonValue::object();
            cb["type"] = "thinking";
            cb["thinking"] = "";
            ev["content_block"] = std::move(cb);
            if (!emit_ev("content_block_start", ev)) return false;
          }
          JsonValue ev = JsonValue::object();
          ev["type"] = "content_block_delta";
          ev["index"] = thinking_blk_idx;
          JsonValue d = JsonValue::object();
          d["type"] = "thinking_delta";
          d["thinking"] = delta.reasoning_delta;
          ev["delta"] = std::move(d);
          if (!emit_ev("content_block_delta", ev)) return false;
        }

        const std::string safe_c = stop_filter.push(delta.content_delta);
        if (!safe_c.empty()) {
          if (!close_thinking_block()) return false;
          if (!text_open) {
            text_open = true;
            text_blk_idx = next_blk_idx++;
            JsonValue ev = JsonValue::object();
            ev["type"] = "content_block_start";
            ev["index"] = text_blk_idx;
            JsonValue cb = JsonValue::object();
            cb["type"] = "text";
            cb["text"] = "";
            ev["content_block"] = std::move(cb);
            if (!emit_ev("content_block_start", ev)) return false;
          }
          JsonValue ev = JsonValue::object();
          ev["type"] = "content_block_delta";
          ev["index"] = text_blk_idx;
          JsonValue d = JsonValue::object();
          d["type"] = "text_delta";
          d["text"] = safe_c;
          ev["delta"] = std::move(d);
          if (!emit_ev("content_block_delta", ev)) return false;
        }

        for (const auto& tc : delta.tool_call_starts) {
          if (!tool_choice_spec.parallel_tool_calls && announced_anth_tools >= 1) continue;
          if (!close_thinking_block() || !close_block(text_open, text_blk_idx)) return false;
          ++announced_anth_tools;
          const int32_t bidx = next_blk_idx++;
          open_tool_blks[tc.index] = bidx;
          JsonValue ev = JsonValue::object();
          ev["type"] = "content_block_start";
          ev["index"] = bidx;
          JsonValue cb = JsonValue::object();
          cb["type"] = "tool_use";
          cb["id"] = tc.id;
          cb["name"] = tc.name;
          cb["input"] = JsonValue::object();
          ev["content_block"] = std::move(cb);
          if (!emit_ev("content_block_start", ev)) return false;
        }

        for (const auto& tc : delta.tool_calls) {
          if (!tool_choice_spec.parallel_tool_calls && completed_anth_tools >= 1) continue;
          if (!close_thinking_block() || !close_block(text_open, text_blk_idx)) return false;
          int32_t bidx = -1;
          auto it = open_tool_blks.find(tc.index);
          if (it != open_tool_blks.end()) {
            bidx = it->second;
            open_tool_blks.erase(it);
          } else {
            if (!tool_choice_spec.parallel_tool_calls && announced_anth_tools >= 1) continue;
            ++announced_anth_tools;
            bidx = next_blk_idx++;
            JsonValue ev = JsonValue::object();
            ev["type"] = "content_block_start";
            ev["index"] = bidx;
            JsonValue cb = JsonValue::object();
            cb["type"] = "tool_use";
            cb["id"] = tc.id;
            cb["name"] = tc.name;
            cb["input"] = JsonValue::object();
            ev["content_block"] = std::move(cb);
            if (!emit_ev("content_block_start", ev)) return false;
          }
          {
            JsonValue ev = JsonValue::object();
            ev["type"] = "content_block_delta";
            ev["index"] = bidx;
            JsonValue d = JsonValue::object();
            d["type"] = "input_json_delta";
            d["partial_json"] = tc.arguments_json;
            ev["delta"] = std::move(d);
            if (!emit_ev("content_block_delta", ev)) return false;
          }
          {
            JsonValue ev = JsonValue::object();
            ev["type"] = "content_block_stop";
            ev["index"] = bidx;
            if (!emit_ev("content_block_stop", ev)) return false;
          }
          ++completed_anth_tools;
          if (!tool_choice_spec.parallel_tool_calls && completed_anth_tools >= 1) {
            single_tool_cap_hit = true;
          }
        }
        return true;
      };

      auto flush_prefill_deltas = [&]() -> bool {
        if (prefill_deltas.empty()) return true;
        auto pending = std::move(prefill_deltas);
        prefill_deltas.clear();
        for (const auto& pd : pending) {
          if (!emit_anth_delta(pd)) return false;
        }
        return true;
      };

      Status gst = runner->generate(greq, [&](const runtime::StreamedToken& tok) -> bool {
        if (!client_ok_ptr->load(std::memory_order_relaxed)) return false;
        last_metrics = tok;
        cached_input_tokens = std::max<uint64_t>(
            cached_input_tokens, static_cast<uint64_t>(tok.prefix_cache_hit_tokens));
        if (tok.token_id < 0) {
          if (tok.is_finished) {
            raw_finish = tok.finish_reason.empty() ? "length" : tok.finish_reason;
          }
          return false;
        }
        ++completion_tokens;
        if (!ensure_message_started()) return false;
        if (!flush_prefill_deltas()) return false;
        auto delta = parser.push_token(tok.token_id);
        if (!emit_anth_delta(delta)) return false;
        if (stop_filter.triggered) return false;
        if (single_tool_cap_hit) return false;
        if (tok.is_finished && !tok.finish_reason.empty()) raw_finish = tok.finish_reason;
        return client_ok_ptr->load(std::memory_order_relaxed);
      });

      if (client_ok_ptr->load(std::memory_order_relaxed)) {
        if (!gst) {
          close_thinking_block();
          close_block(text_open, text_blk_idx);
          close_all_open_tool_blocks();
          JsonValue ev = JsonValue::object();
          ev["type"] = "error";
          JsonValue inner = JsonValue::object();
          inner["type"] = "api_error";
          inner["message"] = gst.message;
          ev["error"] = std::move(inner);
          emit_ev("error", ev);
          log_msg_summary(500, gst.message);
          return;
        }
        if (!ensure_message_started()) return;
        if (!flush_prefill_deltas()) {
          log_msg_summary(499, "");
          return;
        }
        auto tail = parser.finish();
        if (!stop_filter.triggered && !single_tool_cap_hit) {
          emit_anth_delta(tail);
          const std::string rem = stop_filter.flush();
          if (!rem.empty()) {
            host::StreamDelta rem_d;
            rem_d.content_delta = rem;
            stop_filter.init({});
            emit_anth_delta(rem_d);
          }
        }
        close_thinking_block();
        close_block(text_open, text_blk_idx);
        close_all_open_tool_blocks();

        const uint64_t input_toks = static_cast<uint64_t>(greq.prompt_tokens.size());
        const uint64_t cached_toks = std::min<uint64_t>(cached_input_tokens, input_toks);
        const uint64_t uncached_input_toks =
            (input_toks >= cached_toks) ? (input_toks - cached_toks) : 0ULL;
        JsonValue md = JsonValue::object();
        md["type"] = "message_delta";
        JsonValue d = JsonValue::object();
        d["stop_reason"] = map_stop_reason();
        d["stop_sequence"] =
            stop_filter.triggered ? JsonValue(stop_filter.matched_stop) : JsonValue(nullptr);
        md["delta"] = std::move(d);
        JsonValue u = JsonValue::object();
        u["input_tokens"] = uncached_input_toks;
        u["cache_creation_input_tokens"] = static_cast<uint64_t>(0);
        u["cache_read_input_tokens"] = cached_toks;
        u["output_tokens"] = static_cast<uint64_t>(completion_tokens);
        md["usage"] = std::move(u);
        emit_ev("message_delta", md);

        JsonValue mstop = JsonValue::object();
        mstop["type"] = "message_stop";
        emit_ev("message_stop", mstop);
        log_msg_summary(200, "");
      } else {
        log_msg_summary(499, "");
      }
    } else {
      std::string filtered_content;
      int32_t completed_anth_tools = 0;
      Status gst = runner->generate(greq, [&](const runtime::StreamedToken& tok) -> bool {
        last_metrics = tok;
        cached_input_tokens = std::max<uint64_t>(
            cached_input_tokens, static_cast<uint64_t>(tok.prefix_cache_hit_tokens));
        if (tok.token_id < 0) {
          if (tok.is_finished) {
            raw_finish = tok.finish_reason.empty() ? "length" : tok.finish_reason;
          }
          return false;
        }
        ++completion_tokens;
        auto delta = parser.push_token(tok.token_id);
        filtered_content += stop_filter.push(delta.content_delta);
        completed_anth_tools += static_cast<int32_t>(delta.tool_calls.size());
        if (stop_filter.triggered) return false;
        if (!tool_choice_spec.parallel_tool_calls && completed_anth_tools >= 1) return false;
        if (tok.is_finished && !tok.finish_reason.empty()) raw_finish = tok.finish_reason;
        return true;
      });
      if (!client_ok_ptr->load(std::memory_order_relaxed)) {
        log_msg_summary(499, "");
        return;
      }
      if (!gst) {
        send_anthropic_error_json(cfd, 500, "api_error", gst.message);
        log_msg_summary(500, gst.message);
        return;
      }
      auto tail = parser.finish();
      if (!stop_filter.triggered) {
        filtered_content += stop_filter.push(tail.content_delta);
        filtered_content += stop_filter.flush();
      }
      const std::string final_text = stop_seqs.empty() ? parser.full_content() : filtered_content;

      std::vector<host::ParsedToolCall> emitted_tcs = parser.all_tool_calls();
      if (!tool_choice_spec.parallel_tool_calls && emitted_tcs.size() > 1) {
        emitted_tcs.resize(1);
      }

      JsonValue content = JsonValue::array();
      if (!parser.full_reasoning().empty()) {
        JsonValue th = JsonValue::object();
        th["type"] = "thinking";
        th["thinking"] = parser.full_reasoning();
        th["signature"] = kAnthropicThinkingSignature;
        content.push_back(std::move(th));
      }
      if (!final_text.empty() || emitted_tcs.empty()) {
        JsonValue tx = JsonValue::object();
        tx["type"] = "text";
        tx["text"] = final_text;
        content.push_back(std::move(tx));
      }
      for (const auto& tc : emitted_tcs) {
        JsonValue tu = JsonValue::object();
        tu["type"] = "tool_use";
        tu["id"] = tc.id;
        tu["name"] = tc.name;
        JsonValue inp_obj;
        std::string aerr;
        if (parse_json(tc.arguments_json, inp_obj, aerr) && inp_obj.is_object()) {
          tu["input"] = std::move(inp_obj);
        } else {
          log_diag("ait-warn",
                   "id=" + greq.request_id + " /v1/messages tool_use non-object args fallback: " +
                       tc.name + " err=" + aerr,
                   true);
          tu["input"] = JsonValue::object();
        }
        content.push_back(std::move(tu));
      }

      const uint64_t input_toks = static_cast<uint64_t>(greq.prompt_tokens.size());
      const uint64_t cached_toks = std::min<uint64_t>(cached_input_tokens, input_toks);
      const uint64_t uncached_input_toks =
          (input_toks >= cached_toks) ? (input_toks - cached_toks) : 0ULL;
      JsonValue resp = JsonValue::object();
      resp["id"] = greq.request_id;
      resp["type"] = "message";
      resp["role"] = "assistant";
      resp["model"] = model_id;
      resp["content"] = std::move(content);
      resp["stop_reason"] = map_stop_reason();
      resp["stop_sequence"] =
          stop_filter.triggered ? JsonValue(stop_filter.matched_stop) : JsonValue(nullptr);
      JsonValue usage = JsonValue::object();
      usage["input_tokens"] = uncached_input_toks;
      usage["cache_creation_input_tokens"] = static_cast<uint64_t>(0);
      usage["cache_read_input_tokens"] = cached_toks;
      usage["output_tokens"] = static_cast<uint64_t>(completion_tokens);
      resp["usage"] = std::move(usage);

      send_json(cfd, 200, resp);
      log_msg_summary(200, "");
    }
  }
};

}  // namespace

int run_http_server(const RuntimeConfig& cfg,
                    runtime::ModelRunner& runner,
                    host::TelemetryCollector& telemetry) {
  std::signal(SIGPIPE, SIG_IGN);
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  g_shutdown_requested.store(false);

  ServerContext ctx;
  ctx.cfg = cfg;
  const char* venv = std::getenv("AIT_VERBOSE_LOG");
  ctx.verbose_log = cfg.verbose || (venv && venv[0] != '\0' && venv[0] != '0');
  ctx.runner = &runner;
  ctx.telemetry = &telemetry;
  ctx.webui_dir = resolve_webui_dir(cfg);
  ctx.vision_preproc.init(runner.model_config().vision, ctx.preproc_pool);

  std::vector<std::string> tok_candidates;
  if (!cfg.tokenizer_path.empty()) tok_candidates.push_back(cfg.tokenizer_path);
  if (!cfg.pack_dir.empty()) tok_candidates.push_back(cfg.pack_dir);
  tok_candidates.emplace_back("/data/models/Qwen4-35B-A3B");
  for (const auto& cand : tok_candidates) {
    if (ctx.tokenizer.load(cand).is_ok()) {
      ait::log_diag_line("ait-server", "Loaded Qwen4 tokenizer from " + cand +
                                           " (vocab=" + std::to_string(ctx.tokenizer.vocab_size()) +
                                           ")");
      break;
    }
  }
  if (!ctx.tokenizer.is_loaded()) {
    ctx.tokenizer.init_minimal_fallback();
    ait::log_diag_line(
        "ait-server",
        "Using minimal byte-level fallback tokenizer (pass --tokenizer <dir>)");
  }

  int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) {
    ait::log_diag_line("ait-server", "socket() failed");
    return 1;
  }
  int opt = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg.port);
  if (cfg.host == "0.0.0.0" || cfg.host.empty()) {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else {
    ::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr);
  }

  if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ait::log_diag_line("ait-server",
                       "bind() failed on " + cfg.host + ":" + std::to_string(cfg.port));
    ::close(lfd);
    return 1;
  }
  if (::listen(lfd, 128) != 0) {
    ait::log_diag_line("ait-server", "listen() failed");
    ::close(lfd);
    return 1;
  }
  g_listen_fd.store(lfd);

  constexpr size_t kControlWorkerThreads = 16;
  constexpr size_t kInferenceWorkerThreads = 48;
  {
    std::ostringstream oss;
    oss << "Listening on http://" << cfg.host << ":" << cfg.port
        << " (profile=" << profile_name(cfg.profile)
        << ", kv=" << kv_mode_name(cfg.kv_mode)
        << ", engram=" << engram_mode_name(cfg.engram_mode)
        << ", mtp=" << cfg.mtp_steps
        << ", max_batch=" << cfg.max_batch_size
        << ", control_workers=" << kControlWorkerThreads
        << ", infer_workers=" << kInferenceWorkerThreads
        << ", ready=" << (runner.is_ready() ? "true" : "false(standby)")
        << ", webui=" << (ctx.webui_dir.empty() ? "none" : ctx.webui_dir) << ")";
    ait::log_diag_line("ait-server", oss.str());
  }

  IdleConnections idle;
  struct PendingInference {
    int cfd = -1;
    HttpRequest req;
  };

  std::mutex infer_mu;
  std::condition_variable infer_cv;
  std::deque<PendingInference> infer_queue;
  bool infer_stop = false;
  std::vector<std::thread> infer_workers;
  infer_workers.reserve(kInferenceWorkerThreads);
  for (size_t i = 0; i < kInferenceWorkerThreads; ++i) {
    infer_workers.emplace_back([&]() {
      while (true) {
        PendingInference item;
        {
          std::unique_lock<std::mutex> lock(infer_mu);
          infer_cv.wait(lock, [&]() { return infer_stop || !infer_queue.empty(); });
          if (infer_stop && infer_queue.empty()) break;
          item = std::move(infer_queue.front());
          infer_queue.pop_front();
        }
        if (!idle.enabled()) item.req.keep_alive = false;
        if (ctx.handle_inference_request(item.cfd, item.req) && !g_shutdown_requested.load()) {
          idle.park(item.cfd);
        } else {
          ::close(item.cfd);
        }
      }
    });
  }

  auto enqueue_inference = [&](int cfd, HttpRequest&& req) {
    {
      std::lock_guard<std::mutex> lock(infer_mu);
      if (infer_stop) {
        ::close(cfd);
        return;
      }
      infer_queue.push_back(PendingInference{cfd, std::move(req)});
    }
    infer_cv.notify_one();
  };

  std::mutex pool_mu;
  std::condition_variable pool_cv;
  std::deque<int> conn_queue;
  bool pool_stop = false;
  std::vector<std::thread> workers;
  workers.reserve(kControlWorkerThreads);
  for (size_t i = 0; i < kControlWorkerThreads; ++i) {
    workers.emplace_back([&]() {
      while (true) {
        int cfd = -1;
        {
          std::unique_lock<std::mutex> lock(pool_mu);
          pool_cv.wait(lock, [&]() { return pool_stop || !conn_queue.empty(); });
          if (pool_stop && conn_queue.empty()) break;
          cfd = conn_queue.front();
          conn_queue.pop_front();
        }
        ctx.handle_client(cfd, enqueue_inference);
      }
    });
  }

  std::vector<int> ready;
  ready.reserve(IdleConnections::kCapacity);
  while (!g_shutdown_requested.load()) {
    ready.clear();
    const bool can_accept = idle.wait(lfd, ready);
    if (!ready.empty()) {
      {
        std::lock_guard<std::mutex> lock(pool_mu);
        conn_queue.insert(conn_queue.end(), ready.begin(), ready.end());
      }
      if (ready.size() == 1) pool_cv.notify_one();
      else pool_cv.notify_all();
    }
    if (!can_accept || g_shutdown_requested.load()) continue;
    sockaddr_in caddr{};
    socklen_t clen = sizeof(caddr);
    int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&caddr), &clen);
    if (cfd < 0) {
      if (g_shutdown_requested.load()) break;
      continue;
    }
    int nodelay = 1;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    {
      std::lock_guard<std::mutex> lock(pool_mu);
      conn_queue.push_back(cfd);
    }
    pool_cv.notify_one();
  }

  // Immediately cancel all active/queued GPU requests (including long benchmarks!) so
  // SIGTERM / `systemctl restart` drains cleanly in < 1s instead of waiting for TimeoutStopSec!
  runner.cancel_all_requests();

  {
    std::lock_guard<std::mutex> lock(pool_mu);
    pool_stop = true;
    while (!conn_queue.empty()) {
      ::close(conn_queue.front());
      conn_queue.pop_front();
    }
  }
  pool_cv.notify_all();
  for (auto& w : workers) {
    if (w.joinable()) w.join();
  }

  {
    std::lock_guard<std::mutex> lock(infer_mu);
    infer_stop = true;
    while (!infer_queue.empty()) {
      ::close(infer_queue.front().cfd);
      infer_queue.pop_front();
    }
  }
  infer_cv.notify_all();
  for (auto& w : infer_workers) {
    if (w.joinable()) w.join();
  }

  while (ctx.active_sse_streams.load() > 0 || ctx.active_bench_jobs.load() > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  int fd = g_listen_fd.exchange(-1);
  if (fd >= 0) ::close(fd);
  return 0;
}

}  // namespace ait::server
