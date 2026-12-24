#include "ait/json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace ait {

namespace {

const std::string kEmptyString;
const JsonValue::Array kEmptyArray;
const JsonValue::Object kEmptyObject;

void append_escaped_string(const std::string& s, std::string& out) {
  out.push_back('"');
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80U) {
      switch (c0) {
        case '"':
          out += "\\\"";
          break;
        case '\\':
          out += "\\\\";
          break;
        case '\b':
          out += "\\b";
          break;
        case '\f':
          out += "\\f";
          break;
        case '\n':
          out += "\\n";
          break;
        case '\r':
          out += "\\r";
          break;
        case '\t':
          out += "\\t";
          break;
        default:
          if (c0 < 0x20U) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c0));
            out += buf;
          } else {
            out.push_back(static_cast<char>(c0));
          }
          break;
      }
      ++i;
      continue;
    }

    // Validate multi-byte UTF-8 sequence; replace any invalid/truncated/overlong/surrogate
    // byte with U+FFFD ("\xEF\xBF\xBD") so serialized JSON is ALWAYS valid UTF-8.
    if (c0 >= 0xC2U && c0 <= 0xDFU && i + 1 < n) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
      if ((c1 & 0xC0U) == 0x80U) {
        out.append(s.data() + i, 2);
        i += 2;
        continue;
      }
    } else if (c0 >= 0xE0U && c0 <= 0xEFU && i + 2 < n) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
      const bool valid_cont = ((c1 & 0xC0U) == 0x80U) && ((c2 & 0xC0U) == 0x80U);
      const bool overlong = (c0 == 0xE0U && c1 < 0xA0U);
      const bool surrogate = (c0 == 0xEDU && c1 >= 0xA0U);
      if (valid_cont && !overlong && !surrogate) {
        out.append(s.data() + i, 3);
        i += 3;
        continue;
      }
    } else if (c0 >= 0xF0U && c0 <= 0xF4U && i + 3 < n) {
      const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
      const bool valid_cont = ((c1 & 0xC0U) == 0x80U) && ((c2 & 0xC0U) == 0x80U) &&
                              ((c3 & 0xC0U) == 0x80U);
      const bool overlong = (c0 == 0xF0U && c1 < 0x90U);
      const bool above_max = (c0 == 0xF4U && c1 >= 0x90U);
      if (valid_cont && !overlong && !above_max) {
        out.append(s.data() + i, 4);
        i += 4;
        continue;
      }
    }

    out.append("\xEF\xBF\xBD", 3);
    ++i;
  }
  out.push_back('"');
}

void dump_impl(const JsonValue& v, int indent, int depth, std::string& out) {
  if (v.is_null()) {
    out += "null";
  } else if (v.is_bool()) {
    out += v.as_bool() ? "true" : "false";
  } else if (v.is_int()) {
    out += std::to_string(v.as_int());
  } else if (v.is_double()) {
    double d = v.as_double();
    if (!std::isfinite(d)) {
      out += "null";
    } else {
      std::ostringstream oss;
      oss << std::setprecision(15) << d;
      std::string num = oss.str();
      if (num.find('.') == std::string::npos && num.find('e') == std::string::npos &&
          num.find('E') == std::string::npos) {
        num += ".0";
      }
      out += num;
    }
  } else if (v.is_string()) {
    append_escaped_string(v.as_string(), out);
  } else if (v.is_array()) {
    const auto& arr = v.as_array();
    if (arr.empty()) {
      out += "[]";
      return;
    }
    out.push_back('[');
    for (size_t i = 0; i < arr.size(); ++i) {
      if (i > 0) out.push_back(',');
      if (indent >= 0) {
        out.push_back('\n');
        out.append(static_cast<size_t>((depth + 1) * indent), ' ');
      }
      dump_impl(arr[i], indent, depth + 1, out);
    }
    if (indent >= 0) {
      out.push_back('\n');
      out.append(static_cast<size_t>(depth * indent), ' ');
    }
    out.push_back(']');
  } else if (v.is_object()) {
    const auto& obj = v.as_object();
    if (obj.empty()) {
      out += "{}";
      return;
    }
    out.push_back('{');
    bool first = true;
    for (const auto& [k, val] : obj) {
      if (!first) out.push_back(',');
      first = false;
      if (indent >= 0) {
        out.push_back('\n');
        out.append(static_cast<size_t>((depth + 1) * indent), ' ');
      }
      append_escaped_string(k, out);
      out.push_back(':');
      if (indent >= 0) out.push_back(' ');
      dump_impl(val, indent, depth + 1, out);
    }
    if (indent >= 0) {
      out.push_back('\n');
      out.append(static_cast<size_t>(depth * indent), ' ');
    }
    out.push_back('}');
  }
}

class JsonParser {
 public:
  explicit JsonParser(const std::string& text) : s_(text), pos_(0) {}

  bool parse(JsonValue& out, std::string& err) {
    skip_ws();
    if (!parse_value(out, err, 0)) return false;
    skip_ws();
    if (pos_ != s_.size()) {
      err = "Unexpected trailing characters at byte " + std::to_string(pos_);
      return false;
    }
    return true;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size()) {
      char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool parse_value(JsonValue& out, std::string& err, int depth) {
    if (depth > 256) {
      err = "JSON nesting depth exceeded";
      return false;
    }
    skip_ws();
    if (pos_ >= s_.size()) {
      err = "Unexpected end of JSON input";
      return false;
    }
    char c = s_[pos_];
    if (c == '{') return parse_object(out, err, depth + 1);
    if (c == '[') return parse_array(out, err, depth + 1);
    if (c == '"') {
      std::string str;
      if (!parse_string(str, err)) return false;
      out = JsonValue(std::move(str));
      return true;
    }
    if (c == 't') return parse_literal("true", JsonValue(true), out, err);
    if (c == 'f') return parse_literal("false", JsonValue(false), out, err);
    if (c == 'n') return parse_literal("null", JsonValue(nullptr), out, err);
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);

    err = std::string("Unexpected token '") + c + "' at byte " + std::to_string(pos_);
    return false;
  }

  bool parse_literal(const char* lit, JsonValue val, JsonValue& out, std::string& err) {
    size_t len = 0;
    while (lit[len] != '\0') ++len;
    if (s_.compare(pos_, len, lit) != 0) {
      err = std::string("Invalid literal expecting '") + lit + "' at byte " + std::to_string(pos_);
      return false;
    }
    pos_ += len;
    out = std::move(val);
    return true;
  }

  static void append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  bool parse_hex4(uint32_t& out, std::string& err) {
    if (pos_ + 4 > s_.size()) {
      err = "Truncated \\u escape";
      return false;
    }
    uint32_t val = 0;
    for (int i = 0; i < 4; ++i) {
      char c = s_[pos_++];
      val <<= 4;
      if (c >= '0' && c <= '9') {
        val |= static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        val |= static_cast<uint32_t>(10 + (c - 'a'));
      } else if (c >= 'A' && c <= 'F') {
        val |= static_cast<uint32_t>(10 + (c - 'A'));
      } else {
        err = "Invalid hex digit in \\u escape";
        return false;
      }
    }
    out = val;
    return true;
  }

  bool parse_string(std::string& out, std::string& err) {
    if (pos_ >= s_.size() || s_[pos_] != '"') {
      err = "Expected '\"' at byte " + std::to_string(pos_);
      return false;
    }
    ++pos_;
    out.clear();
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) {
        err = "Unescaped control char in JSON string";
        return false;
      }
      if (c == '\\') {
        if (pos_ >= s_.size()) {
          err = "Unterminated escape in JSON string";
          return false;
        }
        char esc = s_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            if (!parse_hex4(cp, err)) return false;
            if (cp >= 0xD800 && cp <= 0xDBFF) {
              if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                pos_ += 2;
                uint32_t low = 0;
                if (!parse_hex4(low, err)) return false;
                if (low >= 0xDC00 && low <= 0xDFFF) {
                  cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                }
              }
            }
            append_utf8(cp, out);
            break;
          }
          default:
            err = std::string("Invalid escape \\") + esc;
            return false;
        }
      } else {
        out.push_back(c);
      }
    }
    err = "Unterminated JSON string";
    return false;
  }

  bool parse_number(JsonValue& out, std::string& err) {
    size_t start = pos_;
    bool is_float = false;
    if (s_[pos_] == '-') ++pos_;
    if (pos_ >= s_.size()) {
      err = "Invalid number";
      return false;
    }
    if (s_[pos_] == '0') {
      ++pos_;
    } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    } else {
      err = "Invalid number syntax at byte " + std::to_string(start);
      return false;
    }
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
        err = "Expected digit after decimal point";
        return false;
      }
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
        err = "Expected digit in exponent";
        return false;
      }
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }

    std::string num_str = s_.substr(start, pos_ - start);
    char* endptr = nullptr;
    if (!is_float) {
      errno = 0;
      long long iv = std::strtoll(num_str.c_str(), &endptr, 10);
      if (errno == 0 && endptr == num_str.c_str() + num_str.size()) {
        out = JsonValue(static_cast<int64_t>(iv));
        return true;
      }
    }
    errno = 0;
    double dv = std::strtod(num_str.c_str(), &endptr);
    if (errno != 0 || endptr != num_str.c_str() + num_str.size()) {
      err = "Number out of range: " + num_str;
      return false;
    }
    out = JsonValue(dv);
    return true;
  }

  bool parse_array(JsonValue& out, std::string& err, int depth) {
    ++pos_;  // '['
    JsonValue::Array arr;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      ++pos_;
      out = JsonValue(std::move(arr));
      return true;
    }
    while (true) {
      JsonValue elem;
      if (!parse_value(elem, err, depth)) return false;
      arr.push_back(std::move(elem));
      skip_ws();
      if (pos_ >= s_.size()) {
        err = "Unterminated JSON array";
        return false;
      }
      if (s_[pos_] == ']') {
        ++pos_;
        out = JsonValue(std::move(arr));
        return true;
      }
      if (s_[pos_] != ',') {
        err = "Expected ',' or ']' in JSON array at byte " + std::to_string(pos_);
        return false;
      }
      ++pos_;
    }
  }

  bool parse_object(JsonValue& out, std::string& err, int depth) {
    ++pos_;  // '{'
    JsonValue::Object obj;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      out = JsonValue(std::move(obj));
      return true;
    }
    while (true) {
      skip_ws();
      std::string key;
      if (!parse_string(key, err)) return false;
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') {
        err = "Expected ':' after object key at byte " + std::to_string(pos_);
        return false;
      }
      ++pos_;
      JsonValue val;
      if (!parse_value(val, err, depth)) return false;
      obj[std::move(key)] = std::move(val);
      skip_ws();
      if (pos_ >= s_.size()) {
        err = "Unterminated JSON object";
        return false;
      }
      if (s_[pos_] == '}') {
        ++pos_;
        out = JsonValue(std::move(obj));
        return true;
      }
      if (s_[pos_] != ',') {
        err = "Expected ',' or '}' in JSON object at byte " + std::to_string(pos_);
        return false;
      }
      ++pos_;
    }
  }

  const std::string& s_;
  size_t pos_;
};

}  // namespace

const std::string& JsonValue::as_string() const {
  return is_string() ? std::get<std::string>(data_) : kEmptyString;
}

const JsonValue::Array& JsonValue::as_array() const {
  return is_array() ? std::get<Array>(data_) : kEmptyArray;
}

JsonValue::Array& JsonValue::as_array_mut() {
  if (!is_array()) data_ = Array{};
  return std::get<Array>(data_);
}

const JsonValue::Object& JsonValue::as_object() const {
  return is_object() ? std::get<Object>(data_) : kEmptyObject;
}

JsonValue::Object& JsonValue::as_object_mut() {
  if (!is_object()) data_ = Object{};
  return std::get<Object>(data_);
}

bool JsonValue::contains(const std::string& key) const {
  if (!is_object()) return false;
  const auto& obj = std::get<Object>(data_);
  return obj.find(key) != obj.end();
}

const JsonValue* JsonValue::find(const std::string& key) const {
  if (!is_object()) return nullptr;
  const auto& obj = std::get<Object>(data_);
  auto it = obj.find(key);
  return it != obj.end() ? &it->second : nullptr;
}

JsonValue& JsonValue::operator[](const std::string& key) {
  return as_object_mut()[key];
}

void JsonValue::push_back(JsonValue val) {
  as_array_mut().push_back(std::move(val));
}

std::string JsonValue::dump(int indent) const {
  std::string out;
  out.reserve(256);
  dump_impl(*this, indent, 0, out);
  return out;
}

bool parse_json(const std::string& text, JsonValue& out, std::string& error_msg) {
  JsonParser parser(text);
  return parser.parse(out, error_msg);
}

bool parse_json_file(const std::string& path, JsonValue& out, std::string& error_msg) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    error_msg = "Failed to open JSON file: " + path;
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return parse_json(oss.str(), out, error_msg);
}

}  // namespace ait
