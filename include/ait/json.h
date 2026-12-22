#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace ait {

class JsonValue {
 public:
  using Array = std::vector<JsonValue>;
  using Object = std::map<std::string, JsonValue>;
  using Variant = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;

  JsonValue() : data_(nullptr) {}
  JsonValue(std::nullptr_t) : data_(nullptr) {}
  JsonValue(bool v) : data_(v) {}
  JsonValue(int v) : data_(static_cast<int64_t>(v)) {}
  JsonValue(int64_t v) : data_(v) {}
  JsonValue(uint32_t v) : data_(static_cast<int64_t>(v)) {}
  JsonValue(uint64_t v) : data_(static_cast<int64_t>(v)) {}
  JsonValue(double v) : data_(v) {}
  JsonValue(float v) : data_(static_cast<double>(v)) {}
  JsonValue(const char* v) : data_(std::string(v)) {}
  JsonValue(std::string v) : data_(std::move(v)) {}
  JsonValue(Array v) : data_(std::move(v)) {}
  JsonValue(Object v) : data_(std::move(v)) {}

  static JsonValue array() { return JsonValue(Array{}); }
  static JsonValue object() { return JsonValue(Object{}); }

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(data_); }
  bool is_bool() const { return std::holds_alternative<bool>(data_); }
  bool is_int() const { return std::holds_alternative<int64_t>(data_); }
  bool is_double() const { return std::holds_alternative<double>(data_); }
  bool is_number() const { return is_int() || is_double(); }
  bool is_string() const { return std::holds_alternative<std::string>(data_); }
  bool is_array() const { return std::holds_alternative<Array>(data_); }
  bool is_object() const { return std::holds_alternative<Object>(data_); }

  bool as_bool(bool def = false) const {
    return is_bool() ? std::get<bool>(data_) : def;
  }
  int64_t as_int(int64_t def = 0) const {
    if (is_int()) return std::get<int64_t>(data_);
    if (is_double()) return static_cast<int64_t>(std::get<double>(data_));
    return def;
  }
  uint64_t as_uint(uint64_t def = 0) const {
    if (is_int()) return static_cast<uint64_t>(std::get<int64_t>(data_));
    if (is_double()) return static_cast<uint64_t>(std::get<double>(data_));
    return def;
  }
  double as_double(double def = 0.0) const {
    if (is_double()) return std::get<double>(data_);
    if (is_int()) return static_cast<double>(std::get<int64_t>(data_));
    return def;
  }
  const std::string& as_string() const;
  std::string as_string_or(const std::string& def) const {
    return is_string() ? std::get<std::string>(data_) : def;
  }
  const Array& as_array() const;
  Array& as_array_mut();
  const Object& as_object() const;
  Object& as_object_mut();

  bool contains(const std::string& key) const;
  const JsonValue* find(const std::string& key) const;
  JsonValue& operator[](const std::string& key);
  void push_back(JsonValue val);

  // Serialize to compact (indent < 0) or pretty-printed JSON.
  std::string dump(int indent = -1) const;

 private:
  Variant data_;
};

// Parse RFC 8259 JSON string. Returns true on success; populates error_msg on failure.
bool parse_json(const std::string& text, JsonValue& out, std::string& error_msg);
bool parse_json_file(const std::string& path, JsonValue& out, std::string& error_msg);

}  // namespace ait
