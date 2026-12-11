// SPDX-License-Identifier: FSL-1.1-ALv2
// Zero-dependency mmap binary .pack loader for Synkling 2.1 Mini healing & eval packs.
// Each .pack directory contains flat little-endian arrays:
//   input_ids.u32, labels.i32, position_ids.i32, kind_role.u8, and manifest.json.
// Extracts exact document boundaries (doc_starts, doc_lens, cu_seqlens) directly from
// position_ids resets / pad sentinels with zero Python or host allocation per step.
#pragma once

#include "config.cuh"
#include "safetensors.hpp"

#include <cstdint>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace sm100 {

struct MmapRegion {
  int fd = -1;
  uint8_t *data = nullptr;
  size_t nbytes = 0;

  MmapRegion() = default;
  MmapRegion(const MmapRegion &) = delete;
  MmapRegion &operator=(const MmapRegion &) = delete;
  MmapRegion(MmapRegion &&o) noexcept { *this = std::move(o); }
  MmapRegion &operator=(MmapRegion &&o) noexcept {
    if (this != &o) {
      close();
      fd = o.fd; o.fd = -1;
      data = o.data; o.data = nullptr;
      nbytes = o.nbytes; o.nbytes = 0;
    }
    return *this;
  }
  ~MmapRegion() { close(); }

  void open(const std::string &path) {
    close();
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("pack: cannot open " + path);
    struct stat sb{};
    if (fstat(fd, &sb) != 0) { ::close(fd); fd = -1; throw std::runtime_error("pack: stat failed " + path); }
    nbytes = static_cast<size_t>(sb.st_size);
    if (nbytes > 0) {
      void *m = mmap(nullptr, nbytes, PROT_READ, MAP_PRIVATE, fd, 0);
      if (m == MAP_FAILED) { ::close(fd); fd = -1; throw std::runtime_error("pack: mmap failed " + path); }
      data = static_cast<uint8_t *>(m);
    }
  }

  void close() {
    if (data && data != MAP_FAILED) munmap(data, nbytes);
    data = nullptr;
    if (fd >= 0) ::close(fd);
    fd = -1; nbytes = 0;
  }
};

struct PackManifest {
  int num_packs = 0;
  int seq_len = 0;
  uint64_t real_tokens = 0;
  uint64_t pad_tokens = 0;
  uint32_t pad_token_id = EOS_TOKEN_ID;
};

inline PackManifest parse_pack_manifest(const std::string &manifest_path) {
  MmapRegion reg;
  reg.open(manifest_path);
  st::JsonCursor cur(reinterpret_cast<const char *>(reg.data), reg.nbytes);
  PackManifest m;
  cur.expect('{');
  if (!cur.peek('}')) {
    while (true) {
      std::string k = cur.str();
      cur.expect(':');
      if (k == "packs") m.num_packs = static_cast<int>(cur.u64());
      else if (k == "seq_len") m.seq_len = static_cast<int>(cur.u64());
      else if (k == "real_tokens") m.real_tokens = cur.u64();
      else if (k == "pad_tokens") m.pad_tokens = cur.u64();
      else if (k == "pad_token_id") m.pad_token_id = static_cast<uint32_t>(cur.u64());
      else cur.skip_value();
      if (cur.peek(',')) { cur.p++; continue; }
      break;
    }
  }
  cur.expect('}');
  return m;
}

// Single window view inside a memory-mapped .pack directory (zero copy).
struct WindowView {
  const uint32_t *input_ids = nullptr;
  const int32_t *labels = nullptr;
  const int32_t *position_ids = nullptr;
  const uint8_t *kind_role = nullptr;
  int seq_len = 0;
  bool pure_ce = false;              // true for Identity Charter v2 (defensive_bcd pure-CE pack)
  bool fix_role_parity = false;      // repair packer bug where <|message_model|> text got odd (prompt) parity
  bool is_nonfinal_subslice = false; // matches heal/windows.py:88-98 (mask boundary-crossing final label)
};

// Inkling-2-Mini chat template special token IDs (verified from Inkling-2-Mini/tokenizer.json).
inline constexpr uint32_t TOK_MESSAGE_USER        = 200000;
inline constexpr uint32_t TOK_MESSAGE_MODEL       = 200001;
inline constexpr uint32_t TOK_MESSAGE_SYSTEM      = 200002;
inline constexpr uint32_t TOK_MESSAGE_TOOL        = 200003;
inline constexpr uint32_t TOK_MODEL_END_SAMPLING  = 200006;
inline constexpr uint32_t TOK_END_MESSAGE         = 200010;

// Repair corrupted kind_role parity inside a window when the packer marked <|message_model|>
// content_text turns as prompt (bit 0 = 1) instead of assistant (bit 0 = 0).
// Matches heal/pack_shards.py:431-436: kind_role[i] describes TARGET token i+1, resets on every
// document boundary (pos_ids[j] == 0 or sentinel), and preserves unknown prefix roles in subslices.
inline void repair_chat_role_parity(const uint32_t *ids, const int32_t *pos_ids, uint8_t *kr, int seq_len) {
  std::vector<int8_t> tok_role(seq_len, -1); // -1 = unknown/preserve, 0 = model (even), 1 = prompt (odd)
  int8_t state = -1;
  for (int j = 0; j < seq_len; ++j) {
    if (kr[j] == ROLE_PAD_SENTINEL) {
      state = -1;
      continue;
    }
    if (j > 0 && (pos_ids[j] == 0 || pos_ids[j] <= pos_ids[j - 1])) {
      state = -1; // strict document boundary reset — never bleed across packed docs
    }
    uint32_t tid = ids[j];
    if (tid == TOK_MESSAGE_MODEL) {
      state = 0;
      tok_role[j] = 0;
    } else if (tid == TOK_MESSAGE_USER || tid == TOK_MESSAGE_SYSTEM || tid == TOK_MESSAGE_TOOL) {
      state = 1;
      tok_role[j] = 1;
    } else if (tid == TOK_MODEL_END_SAMPLING) {
      tok_role[j] = 0; // <|content_model_end_sampling|> is always part of assistant generation span
      state = -1;
    } else if (tid == TOK_END_MESSAGE) {
      tok_role[j] = state; // closing <|end_message|> belongs to the turn it closes
      state = -1;
    } else {
      tok_role[j] = state;
    }
    if (kr[j] == ROLE_DOC_END_SENTINEL) {
      state = -1; // next index starts a new doc
    }
  }
  for (int i = 0; i < seq_len; ++i) {
    uint8_t v = kr[i];
    if (v >= ROLE_PAD_SENTINEL) continue;
    // kind_role[i] labels target token i+1 within the same document
    if (i + 1 < seq_len && pos_ids[i + 1] > pos_ids[i] && tok_role[i + 1] >= 0) {
      kr[i] = (tok_role[i + 1] == 0) ? static_cast<uint8_t>(v & ~1u) : static_cast<uint8_t>(v | 1u);
    }
  }
}

// Document boundary table extracted for a single packed sequence [0, T).
struct DocLayout {
  std::vector<int32_t> doc_starts; // [num_docs]
  std::vector<int32_t> doc_lens;   // [num_docs]
  std::vector<int32_t> cu_seqlens; // [num_docs + 1]
  int max_doc_len = 0;
  int64_t sum_len_sq = 0;
};

// Extract document boundaries from position_ids + kind_role (and optional forced window boundary
// every force_boundary tokens when packing 4x16K = 64K teacher windows).
// Contiguous PAD tokens (kind_role == ROLE_PAD_SENTINEL) are grouped into a single segment so
// attention does not fragment a pad tail into thousands of 1-token documents.
inline DocLayout extract_doc_layout(
    const int32_t *pos_ids,
    const uint8_t *kind_role,
    int seq_len,
    int force_boundary = 0) {
  DocLayout out;
  if (seq_len <= 0) {
    out.cu_seqlens.push_back(0);
    return out;
  }
  int start = 0;
  for (int i = 1; i < seq_len; ++i) {
    const bool prev_pad = kind_role && (kind_role[i - 1] == ROLE_PAD_SENTINEL);
    const bool cur_pad  = kind_role && (kind_role[i] == ROLE_PAD_SENTINEL);
    bool reset = false;
    if (prev_pad != cur_pad) {
      reset = true;
    } else if (!cur_pad) {
      reset = (pos_ids[i] <= pos_ids[i - 1]) || (pos_ids[i] == 0);
    }
    if (force_boundary > 0 && (i % force_boundary) == 0) reset = true;
    if (reset) {
      int len = i - start;
      out.doc_starts.push_back(start);
      out.doc_lens.push_back(len);
      out.cu_seqlens.push_back(start);
      if (len > out.max_doc_len) out.max_doc_len = len;
      out.sum_len_sq += int64_t(len) * int64_t(len);
      start = i;
    }
  }
  int last_len = seq_len - start;
  out.doc_starts.push_back(start);
  out.doc_lens.push_back(last_len);
  out.cu_seqlens.push_back(start);
  out.cu_seqlens.push_back(seq_len);
  if (last_len > out.max_doc_len) out.max_doc_len = last_len;
  out.sum_len_sq += int64_t(last_len) * int64_t(last_len);
  return out;
}

class BinaryPack {
public:
  std::string dir;
  PackManifest manifest;
  bool pure_ce = false;
  bool fix_role_parity = false;
  MmapRegion ids_reg, lbl_reg, pos_reg, kr_reg;

  void open(const std::string &pack_dir, bool is_pure_ce = false, bool repair_role_parity = false) {
    dir = pack_dir;
    pure_ce = is_pure_ce;
    fix_role_parity = repair_role_parity;
    manifest = parse_pack_manifest(pack_dir + "/manifest.json");
    ids_reg.open(pack_dir + "/input_ids.u32");
    lbl_reg.open(pack_dir + "/labels.i32");
    pos_reg.open(pack_dir + "/position_ids.i32");
    kr_reg.open(pack_dir + "/kind_role.u8");

    const size_t total_toks = size_t(manifest.num_packs) * size_t(manifest.seq_len);
    if (ids_reg.nbytes != total_toks * 4 || lbl_reg.nbytes != total_toks * 4 ||
        pos_reg.nbytes != total_toks * 4 || kr_reg.nbytes != total_toks) {
      throw std::runtime_error("pack size mismatch vs manifest in " + pack_dir);
    }
  }

  // Returns sub-window of length target_seq_len (sub-slicing 64K packs into 4x 16K windows
  // exactly like heal/windows.py when target_seq_len < manifest.seq_len).
  int num_windows(int target_seq_len) const {
    if (target_seq_len <= 0 || (manifest.seq_len % target_seq_len) != 0)
      throw std::runtime_error("pack seq_len not divisible by positive target_seq_len");
    return manifest.num_packs * (manifest.seq_len / target_seq_len);
  }

  WindowView window(int idx, int target_seq_len) const {
    const int n = num_windows(target_seq_len);
    const size_t off = size_t(idx % n) * size_t(target_seq_len);
    WindowView w;
    w.input_ids    = reinterpret_cast<const uint32_t *>(ids_reg.data) + off;
    w.labels       = reinterpret_cast<const int32_t *>(lbl_reg.data) + off;
    w.position_ids = reinterpret_cast<const int32_t *>(pos_reg.data) + off;
    const int slices_per_pack = manifest.seq_len / target_seq_len;
    const int slice_in_pack = (idx % n) % slices_per_pack;
    w.kind_role            = kr_reg.data + off;
    w.seq_len              = target_seq_len;
    w.fix_role_parity      = fix_role_parity;
    w.pure_ce              = pure_ce;
    w.is_nonfinal_subslice = (slices_per_pack > 1) && (slice_in_pack + 1 < slices_per_pack);
    return w;
  }
};

} // namespace sm100
