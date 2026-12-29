// A small JSON reader: a job's summary, a steering table. Numbers are doubles.
#pragma once
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mt {
struct Json {
  enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
  bool b = false; double num = 0; std::string str;
  std::vector<Json> arr;
  std::vector<std::pair<std::string, Json>> obj;      // (in the file's order)
  const Json* get(const std::string& k) const {
    for (auto& [key, v] : obj) if (key == k) return &v;
    return nullptr;
  }
  static Json parse(const std::string& s) {
    size_t i = 0;
    Json j = value(s, i, 0);
    ws(s, i);
    if (i != s.size()) throw std::runtime_error("JSON trailing characters");
    return j;
  }
 private:
  static constexpr int MAX_DEPTH = 256;
  static void ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }
  static unsigned hex4(const std::string& s, size_t pos) {
    if (pos > s.size() || s.size() - pos < 4) throw std::runtime_error("JSON short \\u escape");
    unsigned v = 0;
    for (size_t k = 0; k < 4; ++k) {
      unsigned char ch = (unsigned char)s[pos + k];
      if (!isxdigit(ch)) throw std::runtime_error("JSON invalid \\u escape");
      v = (v << 4) | (ch <= '9' ? (unsigned)(ch - '0') : (unsigned)((ch | 0x20) - 'a' + 10));
    }
    return v;
  }
  static std::string string(const std::string& s, size_t& i) {
    if (i >= s.size() || s[i] != '"') throw std::runtime_error("JSON expected '\"'");
    std::string out; ++i;
    while (i < s.size() && s[i] != '"') {
      if ((unsigned char)s[i] < 0x20) throw std::runtime_error("JSON control character in string");
      if (s[i] == '\\') {
        ++i;
        if (i >= s.size()) throw std::runtime_error("JSON unterminated escape");
        char c = s[i];
        if (c == '"' || c == '\\' || c == '/') out += c;
        else if (c == 'n') out += '\n'; else if (c == 't') out += '\t'; else if (c == 'r') out += '\r';
        else if (c == 'b') out += '\b'; else if (c == 'f') out += '\f';
        else if (c == 'u') {
          unsigned code = hex4(s, i + 1); i += 4;
          if (code >= 0xDC00 && code <= 0xDFFF) throw std::runtime_error("JSON unpaired low surrogate");
          if (code >= 0xD800 && code <= 0xDBFF) {
            if (s.size() - (i + 1) < 6 || s[i + 1] != '\\' || s[i + 2] != 'u')
              throw std::runtime_error("JSON unpaired high surrogate");
            unsigned low = hex4(s, i + 3);
            if (low < 0xDC00 || low > 0xDFFF) throw std::runtime_error("JSON invalid low surrogate");
            i += 6;
            unsigned cp = 0x10000u + ((code - 0xD800u) << 10) + (low - 0xDC00u);
            out += (char)(0xf0 | (cp >> 18));
            out += (char)(0x80 | ((cp >> 12) & 0x3f));
            out += (char)(0x80 | ((cp >> 6) & 0x3f));
            out += (char)(0x80 | (cp & 0x3f));
          } else if (code < 0x80) out += (char)code;
          else if (code < 0x800) { out += (char)(0xc0 | (code >> 6)); out += (char)(0x80 | (code & 0x3f)); }
          else { out += (char)(0xe0 | (code >> 12)); out += (char)(0x80 | ((code >> 6) & 0x3f)); out += (char)(0x80 | (code & 0x3f)); }
        } else throw std::runtime_error("JSON invalid escape");
        ++i;
      } else out += s[i++];
    }
    if (i >= s.size()) throw std::runtime_error("JSON unterminated string");
    ++i;
    return out;
  }
  static double number(const std::string& s, size_t& i) {
    const size_t start = i;
    if (i < s.size() && s[i] == '-') ++i;
    if (i >= s.size() || !isdigit((unsigned char)s[i])) throw std::runtime_error("JSON invalid token");
    if (s[i] == '0') {
      ++i;
      if (i < s.size() && isdigit((unsigned char)s[i])) throw std::runtime_error("JSON leading zero");
    } else {
      while (i < s.size() && isdigit((unsigned char)s[i])) ++i;
    }
    if (i < s.size() && s[i] == '.') {
      ++i;
      if (i >= s.size() || !isdigit((unsigned char)s[i])) throw std::runtime_error("JSON invalid fraction");
      while (i < s.size() && isdigit((unsigned char)s[i])) ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      if (i >= s.size() || !isdigit((unsigned char)s[i])) throw std::runtime_error("JSON invalid exponent");
      while (i < s.size() && isdigit((unsigned char)s[i])) ++i;
    }
    char* end = nullptr;
    double v = strtod(s.c_str() + start, &end);
    if (end != s.c_str() + i || !std::isfinite(v)) throw std::runtime_error("JSON invalid number");
    return v;
  }
  static Json value(const std::string& s, size_t& i, int depth) {
    if (depth > MAX_DEPTH) throw std::runtime_error("JSON nesting too deep");
    ws(s, i);
    Json j;
    if (i >= s.size()) throw std::runtime_error("JSON ends early");
    char c = s[i];
    if (c == '{') {
      j.t = OBJ; ++i; ws(s, i);
      if (i >= s.size()) throw std::runtime_error("JSON unterminated object");
      if (s[i] == '}') { ++i; return j; }
      while (true) {
        ws(s, i);
        std::string k = string(s, i);
        ws(s, i);
        if (i >= s.size() || s[i] != ':') throw std::runtime_error("JSON expected ':'");
        ++i;
        j.obj.emplace_back(std::move(k), value(s, i, depth + 1));
        ws(s, i);
        if (i >= s.size()) throw std::runtime_error("JSON unterminated object");
        if (s[i] == ',') { ++i; continue; }
        if (s[i] == '}') { ++i; break; }
        throw std::runtime_error("JSON expected ',' or '}'");
      }
    } else if (c == '[') {
      j.t = ARR; ++i; ws(s, i);
      if (i >= s.size()) throw std::runtime_error("JSON unterminated array");
      if (s[i] == ']') { ++i; return j; }
      while (true) {
        j.arr.push_back(value(s, i, depth + 1));
        ws(s, i);
        if (i >= s.size()) throw std::runtime_error("JSON unterminated array");
        if (s[i] == ',') { ++i; continue; }
        if (s[i] == ']') { ++i; break; }
        throw std::runtime_error("JSON expected ',' or ']'");
      }
    } else if (c == '"') { j.t = STR; j.str = string(s, i); }
    else if (!s.compare(i, 4, "true")) { j.t = BOOL; j.b = true; i += 4; }
    else if (!s.compare(i, 5, "false")) { j.t = BOOL; i += 5; }
    else if (!s.compare(i, 4, "null")) { i += 4; }
    else { j.t = NUM; j.num = number(s, i); }
    return j;
  }
};
}  // namespace mt
