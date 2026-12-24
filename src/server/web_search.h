#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace ait::server {

struct WebSearchResult {
  std::string title;
  std::string url;
  std::string snippet;
  std::string source;
};

struct WebSearchResponse {
  std::string query;
  std::string provider;
  std::vector<WebSearchResult> results;
  std::string error;
  double elapsed_ms = 0.0;
};

struct WebFetchResponse {
  std::string url;
  std::string title;
  std::string text;
  std::string error;
  double elapsed_ms = 0.0;
};

std::string url_encode(const std::string& s);
std::string url_decode(const std::string& s);
std::string current_server_date_iso();

// Truncates a UTF-8 string to at most `max_bytes` bytes without splitting a multi-byte
// codepoint or leaving an incomplete trailing sequence.
std::string utf8_truncate_safe(const std::string& s, size_t max_bytes);

// Returns true iff an HTTP Content-Type header represents textual/HTML/JSON/XML content
// (rejecting images, PDFs, audio, video, octet-stream, and other binary payloads).
bool is_text_content_type(const std::string& content_type);

// Validates scheme (http/https only) and resolves host via getaddrinfo, rejecting all loopback,
// RFC1918, CGNAT, link-local, ULA, NAT64, 6to4, site-local, TEST-NET, multicast, and reserved
// IPv4/IPv6 addresses.
bool validate_public_fetch_url(const std::string& url,
                               std::string& out_host,
                               std::string& out_port,
                               std::string& out_resolved_ip,
                               std::string& out_error);

// Deterministic parsers (also covered by offline C++ unit tests).
std::vector<WebSearchResult> parse_bing_rss_xml(const std::string& xml, int max_results = 6);
std::vector<WebSearchResult> parse_ddg_html(const std::string& html, int max_results = 6);
std::vector<WebSearchResult> parse_wikipedia_opensearch_json(const std::string& json_str,
                                                             int max_results = 6);
std::string strip_html_to_text(const std::string& html, size_t max_chars = 6000);

// Zero-config live web search with optional env provider hooks:
//   AIT_SEARXNG_URL -> TAVILY_API_KEY -> BRAVE_API_KEY -> SERPER_API_KEY
//   -> Bing RSS -> DuckDuckGo HTML -> Wikipedia OpenSearch.
WebSearchResponse web_search(const std::string& query,
                             int max_results = 6,
                             const std::shared_ptr<std::atomic<bool>>& cancel_flag = nullptr);

// SSRF-hardened web page fetch (pins validated IP, <= 512 KB raw, <= 6,000 chars plain text).
WebFetchResponse web_fetch(const std::string& url,
                           const std::shared_ptr<std::atomic<bool>>& cancel_flag = nullptr);

}  // namespace ait::server
