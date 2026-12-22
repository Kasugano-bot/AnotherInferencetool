#include "ait/host.h"
#include "ait/json.h"
#include "ait/runtime.h"
#include "ait/telemetry.h"
#include "../host/mrope_utils.h"
#include "../host/telemetry_ext.h"
#include "../host/tokenizer.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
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
};

bool send_all(int fd, const char* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool send_str(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

const char* status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 202: return "Accepted";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default: return "OK";
  }
}

void send_http_response(int fd,
                        int code,
                        const std::string& content_type,
                        const std::string& body) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << code << " " << status_text(code) << "\r\n"
      << "Access-Control-Allow-Origin: *\r\n"
      << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
      << "Connection: close\r\n";
  if (!content_type.empty()) {
    oss << "Content-Type: " << content_type << "\r\n";
  }
  oss << "Content-Length: " << body.size() << "\r\n\r\n";
  const std::string hdr = oss.str();
  send_str(fd, hdr);
  if (!body.empty()) send_str(fd, body);
}

void send_json(int fd, int code, const JsonValue& v) {
  send_http_response(fd, code, "application/json; charset=utf-8", v.dump());
}

void send_error_json(int fd, int code, const std::string& msg) {
  JsonValue err = JsonValue::object();
  JsonValue inner = JsonValue::object();
  inner["message"] = msg;
  inner["type"] = (code >= 400 && code < 500) ? "invalid_request_error" : "server_error";
  err["error"] = std::move(inner);
  send_json(fd, code, err);
}

bool send_sse_headers(int fd) {
  const std::string hdr =
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: text/event-stream; charset=utf-8\r\n"
      "Cache-Control: no-cache\r\n"
      "Connection: keep-alive\r\n"
      "X-Accel-Buffering: no\r\n"
      "Access-Control-Allow-Origin: *\r\n"
      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      "Access-Control-Allow-Headers: Content-Type, Authorization\r\n\r\n";
  return send_str(fd, hdr);
}

std::string lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool read_http_request(int fd, HttpRequest& req) {
  constexpr size_t kMaxHeaderBytes = 64 * 1024;
  constexpr size_t kMaxBodyBytes = 128ULL * 1024 * 1024;  // 128 MiB for base64 videos

  std::string raw;
  raw.reserve(4096);
  char buf[8192];
  size_t header_end = std::string::npos;

  while (header_end == std::string::npos) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) return false;
    raw.append(buf, static_cast<size_t>(n));
    header_end = raw.find("\r\n\r\n");
    if (raw.size() > kMaxHeaderBytes && header_end == std::string::npos) return false;
  }

  const std::string header_part = raw.substr(0, header_end);
  std::istringstream hss(header_part);
  std::string req_line;
  if (!std::getline(hss, req_line)) return false;
  if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();
  {
    std::istringstream rl(req_line);
    std::string http_ver;
    if (!(rl >> req.method >> req.raw_target >> http_ver)) return false;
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
    if (colon == std::string::npos) continue;
    std::string k = lower_ascii(line.substr(0, colon));
    std::string v = line.substr(colon + 1);
    size_t b = 0;
    while (b < v.size() && (v[b] == ' ' || v[b] == '\t')) ++b;
    req.headers[k] = v.substr(b);
  }

  size_t content_len = 0;
  if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
    content_len = static_cast<size_t>(std::strtoull(it->second.c_str(), nullptr, 10));
  }
  if (content_len > kMaxBodyBytes) return false;

  req.body = raw.substr(header_end + 4);
  if (content_len > req.body.size()) {
    req.body.reserve(content_len);
    while (req.body.size() < content_len) {
      const size_t want = std::min<size_t>(sizeof(buf), content_len - req.body.size());
      ssize_t n = ::recv(fd, buf, want, 0);
      if (n <= 0) return false;
      req.body.append(buf, static_cast<size_t>(n));
    }
  } else if (content_len < req.body.size()) {
    req.body.resize(content_len);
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
    // SPA fallback to index.html for client-side routes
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

bool parse_media_url(const std::string& url,
                     bool is_video,
                     float video_fps,
                     host::MediaInput& out) {
  out = host::MediaInput{};
  out.video_fps = (video_fps > 0.0f) ? video_fps : 2.0f;
  if (url.rfind("data:", 0) == 0) {
    const size_t comma = url.find(',');
    if (comma == std::string::npos) return false;
    const std::string meta = url.substr(5, comma - 5);
    const std::string payload = url.substr(comma + 1);
    out.kind = is_video ? host::MediaInput::Kind::VideoBytes : host::MediaInput::Kind::ImageBytes;
    out.path_or_mime = meta;
    return host::base64_decode(payload, out.raw_bytes);
  }
  out.kind = is_video ? host::MediaInput::Kind::VideoFile : host::MediaInput::Kind::ImageFile;
  out.path_or_mime = url;
  return !url.empty();
}

void extract_media_inputs(const JsonValue& messages, std::vector<host::MediaInput>& out) {
  if (!messages.is_array()) return;
  for (const auto& m : messages.as_array()) {
    if (!m.is_object()) continue;
    const JsonValue* content = m.find("content");
    if (!content || !content->is_array()) continue;
    for (const auto& part : content->as_array()) {
      if (!part.is_object()) continue;
      const std::string ptype = part.find("type") ? part.find("type")->as_string_or("") : "";
      if (ptype == "image_url" || ptype == "image") {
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
        if (parse_media_url(url, false, 0.0f, mi)) out.push_back(std::move(mi));
      } else if (ptype == "video_url" || ptype == "video") {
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
        }
        host::MediaInput mi;
        if (parse_media_url(url, true, fps, mi)) out.push_back(std::move(mi));
      }
    }
  }
}

struct ServerContext {
  RuntimeConfig cfg;
  runtime::ModelRunner* runner = nullptr;
  host::TelemetryCollector* telemetry = nullptr;
  host::Qwen4Tokenizer tokenizer;
  PinnedHostPool preproc_pool;
  host::VisionPreprocessor vision_preproc;
  std::string webui_dir;

  std::mutex preproc_mu;
  std::mutex bench_mu;
  std::unordered_map<std::string, BenchmarkResult> benchmarks;
  std::string active_bench_id;
  std::atomic<uint64_t> req_seq{1};
  std::atomic<int32_t> active_bench_jobs{0};

  void handle_client(int cfd) {
    HttpRequest req;
    if (!read_http_request(cfd, req)) {
      ::close(cfd);
      return;
    }

    if (req.method == "OPTIONS") {
      send_http_response(cfd, 204, "", "");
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

    // 2. GET /api/telemetry
    if (req.method == "GET" && req.path == "/api/telemetry") {
      send_json(cfd, 200, host::telemetry_snapshot_enriched_json(*telemetry));
      ::close(cfd);
      return;
    }

    // 3. GET /api/telemetry/stream (SSE)
    if (req.method == "GET" && req.path == "/api/telemetry/stream") {
      if (!send_sse_headers(cfd)) {
        ::close(cfd);
        return;
      }
      uint32_t interval_ms = cfg.telemetry_interval_ms;
      const std::string q_int = query_param(req.query, "interval_ms");
      if (!q_int.empty()) {
        interval_ms = std::clamp<uint32_t>(static_cast<uint32_t>(std::atoi(q_int.c_str())), 100, 5000);
      }
      while (!g_shutdown_requested.load()) {
        const std::string data = host::telemetry_snapshot_enriched_json(*telemetry).dump();
        const std::string frame = "event: telemetry\ndata: " + data + "\n\n";
        if (!send_str(cfd, frame)) break;

        // Also emit benchmark progress on the same SSE stream when active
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
          const std::string bframe =
              "event: benchmark\ndata: " + benchmark_result_to_json_string(bcopy) + "\n\n";
          if (!send_str(cfd, bframe)) break;
        }
        // Sleep in short slices so shutdown wakes SSE connections promptly (<= 25ms)
        uint32_t slept = 0;
        while (slept < interval_ms && !g_shutdown_requested.load()) {
          const uint32_t step = std::min<uint32_t>(25U, interval_ms - slept);
          std::this_thread::sleep_for(std::chrono::milliseconds(step));
          slept += step;
        }
      }
      ::close(cfd);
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
      if (body.is_object()) {
        if (const auto* v = body.find("type")) breq.type = v->as_string_or("decode");
        if (const auto* v = body.find("prompt_len"))
          breq.prompt_len = static_cast<uint32_t>(v->as_uint(2048));
        if (const auto* v = body.find("gen_len"))
          breq.gen_len = static_cast<uint32_t>(v->as_uint(256));
        if (const auto* v = body.find("profile")) breq.profile = v->as_string_or("");
        if (const auto* v = body.find("mtp_steps"))
          breq.mtp_steps = static_cast<uint32_t>(v->as_uint(3));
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
      std::lock_guard<std::mutex> lock(bench_mu);
      auto it = benchmarks.find(run_id);
      if (it == benchmarks.end()) {
        send_error_json(cfd, 404, "Benchmark run_id not found: " + run_id);
      } else {
        send_json(cfd, 200, benchmark_result_to_json(it->second));
      }
      ::close(cfd);
      return;
    }

    // 6. POST /api/config/profile
    if (req.method == "POST" && req.path == "/api/config/profile") {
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
        // Apply sensible KV default when switching profile without explicit kv_mode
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
      m["capabilities"] = std::move(caps);
      data.push_back(std::move(m));
      root["data"] = std::move(data);
      send_json(cfd, 200, root);
      ::close(cfd);
      return;
    }

    // 8. POST /v1/chat/completions (OpenAI Native Multimodal + Reasoning + Tool-Call API)
    if (req.method == "POST" && req.path == "/v1/chat/completions") {
      handle_chat_completions(cfd, req);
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

  void handle_chat_completions(int cfd, const HttpRequest& req) {
    JsonValue body;
    std::string perr;
    if (!parse_json(req.body, body, perr) || !body.is_object()) {
      send_error_json(cfd, 400, "Invalid JSON request body: " + perr);
      return;
    }

    const JsonValue* messages = body.find("messages");
    if (!messages || !messages->is_array()) {
      send_error_json(cfd, 400, "Missing or invalid 'messages' array");
      return;
    }

    const JsonValue* tools = body.find("tools");
    const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
    const uint32_t max_tokens =
        body.find("max_tokens") ? static_cast<uint32_t>(body.find("max_tokens")->as_uint(2048))
                                : 2048U;

    runtime::GenerationRequest greq;
    greq.request_id = "chatcmpl-" + std::to_string(req_seq.fetch_add(1));
    greq.stream = stream;
    greq.max_new_tokens = std::clamp<uint32_t>(max_tokens, 1, 65536);
    greq.sampling.temperature =
        body.find("temperature") ? static_cast<float>(body.find("temperature")->as_double(0.7))
                                 : 0.7f;
    greq.sampling.top_p =
        body.find("top_p") ? static_cast<float>(body.find("top_p")->as_double(0.95)) : 0.95f;
    greq.sampling.top_k =
        body.find("top_k") ? static_cast<int32_t>(body.find("top_k")->as_int(20)) : 20;

    // Extract multimodal media inputs & precompute vision grids for exact pad expansion
    extract_media_inputs(*messages, greq.media_inputs);
    host::VisionExpansionInfo vexp;
    vexp.spatial_merge_size = runner->model_config().vision.spatial_merge_size;
    if (!greq.media_inputs.empty()) {
      host::PreparedVisionBatch vbatch;
      Status vst;
      {
        std::lock_guard<std::mutex> lock(preproc_mu);
        vst = vision_preproc.preprocess(greq.media_inputs, vbatch);
      }
      if (!vst) {
        send_error_json(cfd, 400, "Multimodal preprocessing failed: " + vst.message);
        return;
      }
      for (size_t i = 0; i < greq.media_inputs.size() && i * 3 + 2 < vbatch.grid_thw.size(); ++i) {
        const std::array<int32_t, 3> g = {vbatch.grid_thw[i * 3], vbatch.grid_thw[i * 3 + 1],
                                          vbatch.grid_thw[i * 3 + 2]};
        const bool is_vid = (greq.media_inputs[i].kind == host::MediaInput::Kind::VideoBytes ||
                             greq.media_inputs[i].kind == host::MediaInput::Kind::VideoFile);
        if (is_vid) {
          vexp.video_grids.push_back(g);
          std::vector<double> ts;
          for (int32_t f = 0; f < g[0]; ++f) ts.push_back((static_cast<double>(f) + 0.5) /
                                                          std::max(0.1f, greq.media_inputs[i].video_fps) *
                                                          2.0);
          vexp.video_timestamps.push_back(std::move(ts));
        } else {
          vexp.image_grids.push_back(g);
        }
      }
    }

    host::ChatEncodingOptions copts;
    copts.add_generation_prompt = true;
    copts.reasoning_effort.clear();  // Auto-defaults to "high" unless enable_thinking=false or explicitly set
    if (const auto* et = body.find("enable_thinking"); et && et->is_bool()) {
      copts.has_enable_thinking = true;
      copts.enable_thinking = et->as_bool();
    }
    if (const auto* re = body.find("reasoning_effort"); re && re->is_string()) {
      copts.reasoning_effort = re->as_string();
    }
    if (const auto* pt = body.find("preserve_thinking"); pt && pt->is_bool()) {
      copts.preserve_thinking = pt->as_bool();
    }

    bool prefilled_think_open = true;
    Status est = tokenizer.encode_chat(*messages, tools, copts,
                                       greq.media_inputs.empty() ? nullptr : &vexp,
                                       greq.prompt_tokens, prefilled_think_open);
    if (!est) {
      send_error_json(cfd, 400, "Chat template encoding error: " + est.message);
      return;
    }

    const uint32_t max_ctx = runner->runtime_config().max_context;
    if (greq.prompt_tokens.empty() || greq.prompt_tokens.size() >= max_ctx) {
      send_error_json(cfd, 400,
                      "Prompt length (" + std::to_string(greq.prompt_tokens.size()) +
                          " tokens) exceeds max_context (" + std::to_string(max_ctx) +
                          "); at least 1 token of generation headroom is required");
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
        body.find("model") ? body.find("model")->as_string_or(runner->model_config().hf_repo_id)
                           : runner->model_config().hf_repo_id;

    host::Qwen4StreamParser parser(tokenizer, prefilled_think_open, tools);
    uint32_t completion_tokens = 0;
    runtime::StreamedToken last_metrics;
    std::string final_reason = "stop";

    if (stream) {
      if (!send_sse_headers(cfd)) return;
      bool client_ok = true;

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
        c0["finish_reason"] = finish_reason;
        choices.push_back(std::move(c0));
        chunk["choices"] = std::move(choices);

        if (include_usage) {
          JsonValue usage = JsonValue::object();
          usage["prompt_tokens"] = static_cast<uint64_t>(greq.prompt_tokens.size());
          usage["completion_tokens"] = static_cast<uint64_t>(completion_tokens);
          usage["total_tokens"] =
              static_cast<uint64_t>(greq.prompt_tokens.size() + completion_tokens);
          chunk["usage"] = std::move(usage);

          JsonValue metrics = JsonValue::object();
          metrics["profile"] = profile_name(runner->runtime_config().profile);
          metrics["ttft_ms"] = last_metrics.ttft_ms;
          metrics["decode_tps"] = last_metrics.decode_tps;
          metrics["raw_tps_no_mtp"] = last_metrics.raw_tps_no_mtp;
          metrics["mtp_accept_rate"] = last_metrics.mtp_accept_rate;
          metrics["prefix_cache_hit_tokens"] = last_metrics.prefix_cache_hit_tokens;
          metrics["qsa_hot_hit_rate"] = last_metrics.qsa_hot_hit_rate;
          metrics["vit_encode_ms"] = last_metrics.vit_encode_ms;
          chunk["ait_metrics"] = metrics;
          chunk["timings"] = std::move(metrics);
        }
        return send_str(cfd, "data: " + chunk.dump() + "\n\n");
      };

      // Initial assistant role delta
      {
        JsonValue d = JsonValue::object();
        d["role"] = "assistant";
        client_ok = emit_chunk(d, JsonValue(nullptr), false);
      }

      Status gst = runner->generate(greq, [&](const runtime::StreamedToken& tok) -> bool {
        if (!client_ok) return false;
        ++completion_tokens;
        last_metrics = tok;
        auto delta = parser.push_token(tok.token_id);
        if (!delta.reasoning_delta.empty() || !delta.content_delta.empty() ||
            !delta.tool_calls.empty()) {
          JsonValue dj = JsonValue::object();
          if (!delta.reasoning_delta.empty()) dj["reasoning_content"] = delta.reasoning_delta;
          if (!delta.content_delta.empty()) dj["content"] = delta.content_delta;
          if (!delta.tool_calls.empty()) {
            JsonValue tcs = JsonValue::array();
            for (const auto& tc : delta.tool_calls) {
              JsonValue jtc = JsonValue::object();
              jtc["index"] = tc.index;
              jtc["id"] = tc.id;
              jtc["type"] = "function";
              JsonValue fn = JsonValue::object();
              fn["name"] = tc.name;
              fn["arguments"] = tc.arguments_json;
              jtc["function"] = std::move(fn);
              tcs.push_back(std::move(jtc));
            }
            dj["tool_calls"] = std::move(tcs);
          }
          client_ok = emit_chunk(dj, JsonValue(nullptr), false);
        }
        if (tok.is_finished && !tok.finish_reason.empty()) final_reason = tok.finish_reason;
        return client_ok;
      });
      (void)gst;

      if (client_ok) {
        auto tail = parser.finish();
        if (!tail.reasoning_delta.empty() || !tail.content_delta.empty()) {
          JsonValue dj = JsonValue::object();
          if (!tail.reasoning_delta.empty()) dj["reasoning_content"] = tail.reasoning_delta;
          if (!tail.content_delta.empty()) dj["content"] = tail.content_delta;
          emit_chunk(dj, JsonValue(nullptr), false);
        }
        if (parser.has_tool_calls() && final_reason == "stop") final_reason = "tool_calls";
        emit_chunk(JsonValue::object(), JsonValue(final_reason), true);
        send_str(cfd, "data: [DONE]\n\n");
      }
    } else {
      Status gst = runner->generate(greq, [&](const runtime::StreamedToken& tok) -> bool {
        ++completion_tokens;
        last_metrics = tok;
        parser.push_token(tok.token_id);
        if (tok.is_finished && !tok.finish_reason.empty()) final_reason = tok.finish_reason;
        return true;
      });
      if (!gst) {
        send_error_json(cfd, 500, gst.message);
        return;
      }
      parser.finish();
      if (parser.has_tool_calls() && final_reason == "stop") final_reason = "tool_calls";

      JsonValue resp = JsonValue::object();
      resp["id"] = greq.request_id;
      resp["object"] = "chat.completion";
      resp["created"] = created_ts;
      resp["model"] = model_id;

      JsonValue msg = JsonValue::object();
      msg["role"] = "assistant";
      msg["content"] = parser.full_content();
      if (!parser.full_reasoning().empty()) {
        msg["reasoning_content"] = parser.full_reasoning();
      }
      if (!parser.all_tool_calls().empty()) {
        JsonValue tcs = JsonValue::array();
        for (const auto& tc : parser.all_tool_calls()) {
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

      JsonValue c0 = JsonValue::object();
      c0["index"] = 0;
      c0["message"] = std::move(msg);
      c0["finish_reason"] = final_reason;
      JsonValue choices = JsonValue::array();
      choices.push_back(std::move(c0));
      resp["choices"] = std::move(choices);

      JsonValue usage = JsonValue::object();
      usage["prompt_tokens"] = static_cast<uint64_t>(greq.prompt_tokens.size());
      usage["completion_tokens"] = static_cast<uint64_t>(completion_tokens);
      usage["total_tokens"] = static_cast<uint64_t>(greq.prompt_tokens.size() + completion_tokens);
      resp["usage"] = std::move(usage);

      JsonValue metrics = JsonValue::object();
      metrics["profile"] = profile_name(runner->runtime_config().profile);
      metrics["ttft_ms"] = last_metrics.ttft_ms;
      metrics["decode_tps"] = last_metrics.decode_tps;
      metrics["raw_tps_no_mtp"] = last_metrics.raw_tps_no_mtp;
      metrics["mtp_accept_rate"] = last_metrics.mtp_accept_rate;
      metrics["prefix_cache_hit_tokens"] = last_metrics.prefix_cache_hit_tokens;
      metrics["qsa_hot_hit_rate"] = last_metrics.qsa_hot_hit_rate;
      metrics["vit_encode_ms"] = last_metrics.vit_encode_ms;
      resp["ait_metrics"] = metrics;
      resp["timings"] = std::move(metrics);

      send_json(cfd, 200, resp);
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
  ctx.runner = &runner;
  ctx.telemetry = &telemetry;
  ctx.webui_dir = resolve_webui_dir(cfg);
  ctx.vision_preproc.init(runner.model_config().vision, ctx.preproc_pool);

  // Load Qwen4 tokenizer (from --tokenizer, --pack-dir, or default HF repo on 192.168.121.3)
  std::vector<std::string> tok_candidates;
  if (!cfg.tokenizer_path.empty()) tok_candidates.push_back(cfg.tokenizer_path);
  if (!cfg.pack_dir.empty()) tok_candidates.push_back(cfg.pack_dir);
  tok_candidates.emplace_back("/data/models/Qwen4-35B-A3B");
  for (const auto& cand : tok_candidates) {
    if (ctx.tokenizer.load(cand).is_ok()) {
      std::cout << "[ait-server] Loaded Qwen4 tokenizer from " << cand
                << " (vocab=" << ctx.tokenizer.vocab_size() << ")\n";
      break;
    }
  }
  if (!ctx.tokenizer.is_loaded()) {
    ctx.tokenizer.init_minimal_fallback();
    std::cout << "[ait-server] Using minimal byte-level fallback tokenizer (pass --tokenizer <dir>)\n";
  }

  int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) {
    std::cerr << "[ait-server] socket() failed\n";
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
    std::cerr << "[ait-server] bind() failed on " << cfg.host << ":" << cfg.port << "\n";
    ::close(lfd);
    return 1;
  }
  if (::listen(lfd, 128) != 0) {
    std::cerr << "[ait-server] listen() failed\n";
    ::close(lfd);
    return 1;
  }
  g_listen_fd.store(lfd);

  constexpr size_t kHttpWorkerThreads = 24;
  std::cout << "[ait-server] Listening on http://" << cfg.host << ":" << cfg.port
            << " (profile=" << profile_name(cfg.profile)
            << ", kv=" << kv_mode_name(cfg.kv_mode)
            << ", engram=" << engram_mode_name(cfg.engram_mode)
            << ", mtp=" << cfg.mtp_steps
            << ", max_batch=" << cfg.max_batch_size
            << ", http_workers=" << kHttpWorkerThreads
            << ", ready=" << (runner.is_ready() ? "true" : "false(standby)")
            << ", webui=" << (ctx.webui_dir.empty() ? "none" : ctx.webui_dir) << ")\n"
            << std::flush;

  // Fixed high-concurrency HTTP/SSE worker pool (24 threads: supports 4 streaming SSE chats +
  // queued chats #5..12 + multiple /api/telemetry/stream WebUI tabs + health/metrics with zero starvation).
  std::mutex pool_mu;
  std::condition_variable pool_cv;
  std::deque<int> conn_queue;
  bool pool_stop = false;
  std::vector<std::thread> workers;
  workers.reserve(kHttpWorkerThreads);
  for (size_t i = 0; i < kHttpWorkerThreads; ++i) {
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
        ctx.handle_client(cfd);
      }
    });
  }

  while (!g_shutdown_requested.load()) {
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
  while (ctx.active_bench_jobs.load() > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  int fd = g_listen_fd.exchange(-1);
  if (fd >= 0) ::close(fd);
  return 0;
}

}  // namespace ait::server
