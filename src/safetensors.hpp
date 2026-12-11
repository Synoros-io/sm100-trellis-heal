// SPDX-License-Identifier: FSL-1.1-ALv2
// Zero-dependency mmap safetensors reader, deterministic atomic safetensors writer,
// and FIPS 180-4 SHA-256 implementation for exact Box-12 verification & export.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace st {

// ---- Built-in FIPS 180-4 SHA-256 (zero external library dependency) ------------------------
class Sha256 {
public:
  Sha256() { reset(); }

  void reset() {
    state_[0] = 0x6a09e667u; state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u; state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu; state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu; state_[7] = 0x5be0cd19u;
    bit_count_ = 0;
    buf_len_ = 0;
  }

  void update(const void *data, size_t len) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    bit_count_ += static_cast<uint64_t>(len) * 8ULL;
    if (buf_len_ > 0) {
      size_t take = std::min(len, size_t(64) - buf_len_);
      std::memcpy(buf_ + buf_len_, p, take);
      buf_len_ += take;
      p += take;
      len -= take;
      if (buf_len_ == 64) {
        compress(buf_);
        buf_len_ = 0;
      }
    }
    while (len >= 64) {
      compress(p);
      p += 64;
      len -= 64;
    }
    if (len > 0) {
      std::memcpy(buf_, p, len);
      buf_len_ = len;
    }
  }

  std::string hex_digest() {
    uint8_t pad[64];
    std::memset(pad, 0, sizeof(pad));
    pad[0] = 0x80;
    size_t pad_len = (buf_len_ < 56) ? (56 - buf_len_) : (120 - buf_len_);
    uint64_t bits = bit_count_;
    update(pad, pad_len);
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    update(len_be, 8);

    static const char hex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
      uint32_t w = state_[i];
      for (int j = 0; j < 8; ++j) {
        out[size_t(i * 8 + j)] = hex[(w >> (28 - 4 * j)) & 0xFu];
      }
    }
    return out;
  }

  static std::string file_hex(const std::string &path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) throw std::runtime_error("sha256: cannot open " + path);
    struct stat sb{};
    if (fstat(fd, &sb) != 0) { ::close(fd); throw std::runtime_error("sha256: stat failed " + path); }
    Sha256 h;
    if (sb.st_size > 0) {
      void *m = mmap(nullptr, static_cast<size_t>(sb.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
      if (m == MAP_FAILED) { ::close(fd); throw std::runtime_error("sha256: mmap failed " + path); }
      h.update(m, static_cast<size_t>(sb.st_size));
      munmap(m, static_cast<size_t>(sb.st_size));
    }
    ::close(fd);
    return h.hex_digest();
  }

private:
  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

  void compress(const uint8_t blk[64]) {
    static constexpr uint32_t K[64] = {
      0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
      0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
      0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
      0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
      0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
      0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
      0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
      0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(blk[4*i]) << 24) | (uint32_t(blk[4*i+1]) << 16)
           | (uint32_t(blk[4*i+2]) << 8) | uint32_t(blk[4*i+3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
      uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
      w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=state_[0], b=state_[1], c=state_[2], d=state_[3];
    uint32_t e=state_[4], f=state_[5], g=state_[6], h=state_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = h + S1 + ch + K[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    state_[0]+=a; state_[1]+=b; state_[2]+=c; state_[3]+=d;
    state_[4]+=e; state_[5]+=f; state_[6]+=g; state_[7]+=h;
  }

  uint32_t state_[8];
  uint64_t bit_count_;
  uint8_t buf_[64];
  size_t buf_len_;
};

// ---- Safetensors Descriptor & Strict JSON Cursor -------------------------------------------
struct TensorInfo {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t offset = 0; // relative to data_base
  uint64_t nbytes = 0;

  size_t numel() const {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    return n;
  }
};

class JsonCursor {
public:
  const char *p, *end;
  JsonCursor(const char *s, size_t n) : p(s), end(s + n) {}

  void ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }
  void expect(char c) {
    ws();
    if (p >= end || *p != c)
      throw std::runtime_error(std::string("json: expected '") + c + "'");
    ++p;
  }
  bool peek(char c) { ws(); return p < end && *p == c; }

  std::string str() {
    expect('"');
    std::string out;
    while (p < end && *p != '"') {
      if (*p == '\\') {
        ++p;
        if (p >= end) throw std::runtime_error("json: truncated escape");
        char e = *p++;
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (p + 4 > end) throw std::runtime_error("json: bad \\u");
            unsigned code = 0;
            for (int i = 0; i < 4; ++i) {
              char h = *p++;
              code <<= 4;
              if (h >= '0' && h <= '9') code |= (h - '0');
              else if (h >= 'a' && h <= 'f') code |= (h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') code |= (h - 'A' + 10);
            }
            out.push_back(code < 0x80 ? static_cast<char>(code) : '?');
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(*p++);
      }
    }
    expect('"');
    return out;
  }

  uint64_t u64() {
    ws();
    if (p >= end || *p < '0' || *p > '9')
      throw std::runtime_error("json: expected unsigned integer");
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') v = v * 10 + static_cast<uint64_t>(*p++ - '0');
    return v;
  }

  void skip_value() {
    ws();
    if (p >= end) throw std::runtime_error("json: unexpected eof");
    if (*p == '"') {
      (void)str();
    } else if (*p == '{') {
      ++p;
      if (!peek('}')) {
        while (true) {
          (void)str();
          expect(':');
          skip_value();
          if (peek(',')) { ++p; continue; }
          break;
        }
      }
      expect('}');
    } else if (*p == '[') {
      ++p;
      if (!peek(']')) {
        while (true) {
          skip_value();
          if (peek(',')) { ++p; continue; }
          break;
        }
      }
      expect(']');
    } else {
      while (p < end && *p != ',' && *p != '}' && *p != ']'
             && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
    }
  }
};

// ---- Mmap Safetensors Reader ---------------------------------------------------------------
class SafeTensorsFile {
public:
  std::string path;
  int fd = -1;
  uint8_t *mapped = nullptr;
  size_t file_size = 0;
  const uint8_t *data_base = nullptr;
  std::unordered_map<std::string, TensorInfo> tensors;
  std::map<std::string, std::string> metadata;
  std::vector<std::pair<std::string, std::string>> metadata_ordered;

  SafeTensorsFile() = default;
  explicit SafeTensorsFile(const std::string &filepath) { open(filepath); }
  SafeTensorsFile(const SafeTensorsFile &) = delete;
  SafeTensorsFile &operator=(const SafeTensorsFile &) = delete;
  SafeTensorsFile(SafeTensorsFile &&o) noexcept { *this = std::move(o); }
  SafeTensorsFile &operator=(SafeTensorsFile &&o) noexcept {
    if (this != &o) {
      close();
      path = std::move(o.path); fd = o.fd; o.fd = -1;
      mapped = o.mapped; o.mapped = nullptr;
      file_size = o.file_size; o.file_size = 0;
      data_base = o.data_base; o.data_base = nullptr;
      tensors = std::move(o.tensors);
      metadata = std::move(o.metadata);
      metadata_ordered = std::move(o.metadata_ordered);
    }
    return *this;
  }
  ~SafeTensorsFile() { close(); }

  void close() {
    if (mapped && mapped != MAP_FAILED) munmap(mapped, file_size);
    mapped = nullptr; data_base = nullptr;
    if (fd >= 0) ::close(fd);
    fd = -1; file_size = 0;
  }

  static size_t dtype_elem_bytes(const std::string &dt) {
    if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
    if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
    if (dt == "F16" || dt == "BF16" || dt == "I16" || dt == "U16") return 2;
    if (dt == "I8" || dt == "U8" || dt == "BOOL" || dt == "F8_E4M3" || dt == "F8_E5M2") return 1;
    throw std::runtime_error("unsupported safetensors dtype: " + dt);
  }

  void open(const std::string &filepath) {
    close();
    tensors.clear();
    metadata.clear();
    metadata_ordered.clear();
    path = filepath;
    fd = ::open(filepath.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open safetensors: " + filepath);
    struct stat sb{};
    if (fstat(fd, &sb) != 0 || sb.st_size < 8)
      throw std::runtime_error("bad safetensors file: " + filepath);
    file_size = static_cast<size_t>(sb.st_size);
    void *m = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) throw std::runtime_error("mmap failed: " + filepath);
    mapped = static_cast<uint8_t *>(m);

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, mapped, 8);
    if (hdr_len > file_size - 8)
      throw std::runtime_error("corrupt safetensors header: " + filepath);
    data_base = mapped + 8 + hdr_len;

    JsonCursor cur(reinterpret_cast<const char *>(mapped + 8), static_cast<size_t>(hdr_len));
    cur.expect('{');
    if (!cur.peek('}')) {
      while (true) {
        std::string key = cur.str();
        cur.expect(':');
        if (key == "__metadata__") {
          cur.expect('{');
          if (!cur.peek('}')) {
            while (true) {
              std::string mk = cur.str();
              cur.expect(':');
              std::string mv = cur.str();
              metadata_ordered.emplace_back(mk, mv);
              metadata.emplace(std::move(mk), std::move(mv));
              if (cur.peek(',')) { cur.p++; continue; }
              break;
            }
          }
          cur.expect('}');
        } else {
          TensorInfo info;
          cur.expect('{');
          uint64_t start = 0, stop = 0;
          if (!cur.peek('}')) {
            while (true) {
              std::string fk = cur.str();
              cur.expect(':');
              if (fk == "dtype") {
                info.dtype = cur.str();
              } else if (fk == "shape") {
                cur.expect('[');
                if (!cur.peek(']')) {
                  while (true) {
                    info.shape.push_back(static_cast<int64_t>(cur.u64()));
                    if (cur.peek(',')) { cur.p++; continue; }
                    break;
                  }
                }
                cur.expect(']');
              } else if (fk == "data_offsets") {
                cur.expect('[');
                start = cur.u64();
                cur.expect(',');
                stop = cur.u64();
                cur.expect(']');
              } else {
                cur.skip_value();
              }
              if (cur.peek(',')) { cur.p++; continue; }
              break;
            }
          }
          cur.expect('}');
          const size_t payload_bytes = file_size - static_cast<size_t>(8 + hdr_len);
          if (stop < start || stop > payload_bytes) {
            throw std::runtime_error("safetensors out-of-range offsets for '" + key + "' in " + filepath);
          }
          info.offset = start;
          info.nbytes = stop - start;
          size_t eb = dtype_elem_bytes(info.dtype);
          uint64_t nel = 1;
          for (int64_t d : info.shape) {
            if (d < 0) throw std::runtime_error("negative shape dim in " + filepath);
            if (d > 0 && nel > (UINT64_MAX / static_cast<uint64_t>(d)))
              throw std::runtime_error("shape overflow in " + filepath);
            nel *= static_cast<uint64_t>(d);
          }
          if (nel > (UINT64_MAX / eb) || nel * eb != info.nbytes) {
            throw std::runtime_error("safetensors nbytes mismatch for '" + key + "' in " + filepath);
          }
          tensors.emplace(std::move(key), std::move(info));
        }
        if (cur.peek(',')) { cur.p++; continue; }
        break;
      }
    }
    cur.expect('}');
  }

  bool has(const std::string &name) const { return tensors.find(name) != tensors.end(); }

  const TensorInfo &info(const std::string &name) const {
    auto it = tensors.find(name);
    if (it == tensors.end())
      throw std::runtime_error("missing tensor '" + name + "' in " + path);
    return it->second;
  }

  const uint8_t *raw_ptr(const std::string &name) const { return data_base + info(name).offset; }

  template <typename T>
  const T *ptr(const std::string &name) const {
    return reinterpret_cast<const T *>(raw_ptr(name));
  }
};

// ---- Deterministic Safetensors Writer (atomic write-then-rename) ---------------------------
// Matches HuggingFace safetensors Python serializer ordering (sorted keys, exact compact JSON)
// so untouched Box-12 expert files remain byte-identical across Step-0 export & reload.
struct WriteTensor {
  std::string name;
  std::string dtype; // "F32", "BF16", "F16", "I32", "I8", "U8"
  std::vector<int64_t> shape;
  const void *data = nullptr;
  size_t nbytes = 0;
};

inline std::string json_escape(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (char c : s) {
    if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
    else if (c == '\n') out += "\\n";
    else out.push_back(c);
  }
  out.push_back('"');
  return out;
}

inline int safetensors_dtype_rank(const std::string &dt) {
  // Matches HuggingFace Rust safetensors::serialize descending alignment/enum order
  // so exported Box-12 files are 100% SHA-256 bit-identical to safetensors.torch.save_file.
  if (dt == "F64") return 0;
  if (dt == "I64") return 1;
  if (dt == "U64") return 2;
  if (dt == "F32") return 3;
  if (dt == "I32") return 4;
  if (dt == "U32") return 5;
  if (dt == "F16") return 6;
  if (dt == "BF16") return 7;
  if (dt == "I16") return 8;
  if (dt == "U16") return 9;
  if (dt == "F8_E4M3" || dt == "F8_E5M2") return 10;
  if (dt == "I8") return 11;
  if (dt == "U8") return 12;
  return 13;
}

inline void write_safetensors_atomic_ordered(
    const std::string &path,
    std::vector<WriteTensor> items,
    const std::vector<std::pair<std::string, std::string>> &metadata_ordered) {
  std::sort(items.begin(), items.end(), [](const WriteTensor &a, const WriteTensor &b) {
    int ra = safetensors_dtype_rank(a.dtype), rb = safetensors_dtype_rank(b.dtype);
    if (ra != rb) return ra < rb;
    return a.name < b.name;
  });

  std::string hdr = "{";
  bool first = true;
  if (!metadata_ordered.empty()) {
    hdr += "\"__metadata__\":{";
    bool mfirst = true;
    for (const auto &kv : metadata_ordered) {
      if (!mfirst) hdr.push_back(',');
      mfirst = false;
      hdr += json_escape(kv.first) + ":" + json_escape(kv.second);
    }
    hdr.push_back('}');
    first = false;
  }
  uint64_t off = 0;
  for (const auto &t : items) {
    if (!first) hdr.push_back(',');
    first = false;
    hdr += json_escape(t.name) + ":{\"dtype\":" + json_escape(t.dtype) + ",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
      if (i > 0) hdr.push_back(',');
      hdr += std::to_string(t.shape[i]);
    }
    uint64_t end = off + static_cast<uint64_t>(t.nbytes);
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
    off = end;
  }
  hdr.push_back('}');

  // Pad header with spaces to 8-byte alignment (standard safetensors spec)
  while ((hdr.size() & 7u) != 0) hdr.push_back(' ');

  std::string tmp_path = path + ".tmp";
  FILE *fp = std::fopen(tmp_path.c_str(), "wb");
  if (!fp) throw std::runtime_error("cannot open for write: " + tmp_path);
  uint64_t hlen = static_cast<uint64_t>(hdr.size());
  if (std::fwrite(&hlen, 8, 1, fp) != 1 || std::fwrite(hdr.data(), 1, hdr.size(), fp) != hdr.size()) {
    std::fclose(fp);
    ::unlink(tmp_path.c_str());
    throw std::runtime_error("header write failed: " + tmp_path);
  }
  for (const auto &t : items) {
    if (t.nbytes > 0 && std::fwrite(t.data, 1, t.nbytes, fp) != t.nbytes) {
      std::fclose(fp);
      ::unlink(tmp_path.c_str());
      throw std::runtime_error("tensor write failed: " + tmp_path);
    }
  }
  if (std::fflush(fp) != 0 || fsync(fileno(fp)) != 0 || std::fclose(fp) != 0) {
    ::unlink(tmp_path.c_str());
    throw std::runtime_error("fsync/close failed: " + tmp_path);
  }
  if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
    ::unlink(tmp_path.c_str());
    throw std::runtime_error("atomic rename failed: " + path);
  }
}

inline void write_safetensors_atomic(
    const std::string &path,
    std::vector<WriteTensor> items,
    const std::map<std::string, std::string> &metadata = {}) {
  std::vector<std::pair<std::string, std::string>> ordered(metadata.begin(), metadata.end());
  write_safetensors_atomic_ordered(path, std::move(items), ordered);
}

} // namespace st
