// SPDX-License-Identifier: FSL-1.1-ALv2
// Fast $0 CPU host selftest verifying:
//   1. SHA-256 against real pinned files (T3 basis & export_v945_refit_v2 SHA256SUMS).
//   2. Safetensors mmap reader + atomic writer bit-for-bit round-trip on Box-12 expert files.
//   3. Binary .pack mmap loader + doc boundary extraction on Identity Charter v2.
//   4. Inkling-2-Mini 48-visit topology invariants (40 sliding + 8 global, 24 cross-pass).
#include "config.cuh"
#include "pack_loader.hpp"
#include "safetensors.hpp"
#include "sculptor.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>

int main() {
  using namespace sm100;

  // 1. Verify 48-visit topology invariants
  int n_sliding = 0, n_global = 0, n_msg = 0;
  for (int v = 0; v < NUM_VISITS; ++v) {
    VisitSpec s = visit_spec(v);
    assert(s.layer >= 0 && s.layer < NUM_LAYERS);
    if (s.is_global) ++n_global; else ++n_sliding;
    if (s.has_msg) ++n_msg;
  }
  assert(n_sliding == 40 && n_global == 8 && n_msg == 24);
  static_assert(QRSG_DIM == 6592 && QKVRSG_DIM == 8640 && KV_ALL_DIM == 1088);
  static_assert((HIDDEN_SIZE % TRELLIS_OPT_BLOCK) == 0 && (EXPERT_INTER % TRELLIS_OPT_BLOCK) == 0);
  // Verify target-aligned repair_chat_role_parity + strict doc-boundary reset
  {
    std::vector<uint32_t> ids = {TOK_MESSAGE_USER, 10, TOK_END_MESSAGE, TOK_MESSAGE_MODEL, 20, 21, TOK_END_MESSAGE, 99, 100};
    std::vector<int32_t>  pos = {0, 1, 2, 3, 4, 5, 6, 0, 1}; // doc 2 starts at index 7 (plain text)
    std::vector<uint8_t>  kr  = {5, 5, 5, 5, 5, 5, 255, 5, 5}; // all odd initially, doc1 end sentinel at 6
    repair_chat_role_parity(ids.data(), pos.data(), kr.data(), static_cast<int>(ids.size()));
    assert((kr[0] & 1) == 1 && (kr[1] & 1) == 1);      // targets 10, END_MSG -> user (odd)
    assert((kr[2] & 1) == 0);                          // target TOK_MESSAGE_MODEL -> model (even)
    assert((kr[3] & 1) == 0 && (kr[4] & 1) == 0 && (kr[5] & 1) == 0); // targets 20, 21, END_MSG -> model (even)
    assert(kr[6] == 255);                              // doc-end sentinel preserved
    assert((kr[7] & 1) == 1 && (kr[8] & 1) == 1);      // doc 2 NOT bled into by doc 1
  }
  std::printf("[PASS] 48-visit topology, QKVRSG_DIM=8640 (64-aligned), block128, repair_chat_role_parity\n");

  // 2. Verify SHA-256 against pinned T3 basis and refit_v2 SHA256SUMS if provided via env
  const char *basis_env = std::getenv("T3_BASIS_PT");
  if (basis_env && basis_env[0] && std::filesystem::exists(basis_env)) {
    std::string sha = st::Sha256::file_hex(basis_env);
    assert(sha == T3_BASIS_SHA256);
    std::printf("[PASS] Built-in SHA-256 matched pinned T3 basis (%s)\n", sha.substr(0, 16).c_str());
  }

  const char *fit_env = std::getenv("FIT_DIR");
  if (fit_env && fit_env[0] && std::filesystem::exists(std::string(fit_env) + "/SHA256SUMS")) {
    std::string fit_dir = fit_env;
    std::string sha = st::Sha256::file_hex(fit_dir + "/SHA256SUMS");
    assert(sha == REFIT_V2_SHA256SUMS_SHA256);
    std::printf("[PASS] Built-in SHA-256 matched refit_v2 SHA256SUMS (%s)\n", sha.substr(0, 16).c_str());

    // Round-trip a real Box-12 expert file through SafeTensorsFile + write_safetensors_atomic
    std::string sample = fit_dir + "/layer0.gate-up.fit-" + REFIT_V2_FIT_TAG + ".b2.safetensors";
    st::SafeTensorsFile sf(sample);
    assert(sf.has("experts") && sf.has("plane.0") && sf.has("plane.1")
           && sf.has("scale") && sf.has("start_state"));
    std::vector<st::WriteTensor> items;
    for (const auto &kv : sf.tensors) {
      items.push_back({kv.first, kv.second.dtype, kv.second.shape,
                       sf.data_base + kv.second.offset, size_t(kv.second.nbytes)});
    }
    std::string tmp_out = "build/_roundtrip_test.safetensors";
    st::write_safetensors_atomic(tmp_out, items, sf.metadata);
    st::SafeTensorsFile sf2(tmp_out);
    assert(sf2.tensors.size() == sf.tensors.size() && sf2.metadata == sf.metadata);
    for (const auto &kv : sf.tensors) {
      const auto &i1 = kv.second;
      const auto &i2 = sf2.info(kv.first);
      assert(i1.dtype == i2.dtype && i1.shape == i2.shape && i1.nbytes == i2.nbytes);
      assert(std::memcmp(sf.raw_ptr(kv.first), sf2.raw_ptr(kv.first), size_t(i1.nbytes)) == 0);
    }
    std::filesystem::remove(tmp_out);
    // Bit-exact SHA-256 round-trip on the 3-bit table (whose header has held_out_db before fit_db!)
    std::string tbl3 = fit_dir + "/trellis-table-3bit.safetensors";
    st::SafeTensorsFile t3(tbl3);
    std::string orig_t3_sha = st::Sha256::file_hex(tbl3);
    const auto &ti = t3.info("table");
    st::WriteTensor wt{"table", ti.dtype, ti.shape, t3.raw_ptr("table"), size_t(ti.nbytes)};
    st::write_safetensors_atomic_ordered(tmp_out, {wt}, t3.metadata_ordered);
    std::string rt_t3_sha = st::Sha256::file_hex(tmp_out);
    assert(orig_t3_sha == rt_t3_sha);
    std::filesystem::remove(tmp_out);
    std::printf("[PASS] Box-12 & 3-bit table ordered safetensors SHA-256 bit-exact (%s)\n",
                rt_t3_sha.substr(0, 16).c_str());
  }

  // 3. Verify BinaryPack mmap loader on Identity Charter v2 if provided via env
  const char *pack_env = std::getenv("TEST_PACK_DIR");
  if (pack_env && pack_env[0] && std::filesystem::exists(std::string(pack_env) + "/manifest.json")) {
    BinaryPack pk;
    pk.open(pack_env, true);
    assert(pk.manifest.num_packs > 0 && pk.manifest.seq_len == 16384);
    WindowView w = pk.window(0, 16384);
    DocLayout dl = extract_doc_layout(w.position_ids, w.kind_role, w.seq_len);
    assert(!dl.doc_starts.empty() && dl.cu_seqlens.back() == 16384);
    std::printf("[PASS] BinaryPack mmap loader: %d packs x %d tok, win0 has %zu docs (max=%d)\n",
                pk.manifest.num_packs, pk.manifest.seq_len, dl.doc_starts.size(), dl.max_doc_len);
  }

  // 4. Verify IEEE-754 RNE BF16 conversion edge cases
  assert(f32_to_bf16_rne(1.0f) == 0x3F80u);
  assert(f32_to_bf16_rne(-2.0f) == 0xC000u);
  assert(bf16_to_f32(f32_to_bf16_rne(3.140625f)) == 3.140625f);

  // 5. Verify pure-C++ T3 Sculptor on real Inkling-2-Mini wo_ud L6..L23 if env provided
  const char *basis_st_env = std::getenv("T3_BASIS_ST");
  const char *teacher_sf_env = std::getenv("TEACHER_ST");
  if (basis_st_env && basis_st_env[0] && teacher_sf_env && teacher_sf_env[0]
      && std::filesystem::exists(basis_st_env) && std::filesystem::exists(teacher_sf_env)) {
    st::SafeTensorsFile tsf(teacher_sf_env);
    std::vector<std::vector<uint16_t>> wo_copies(NUM_LAYERS);
    uint16_t *wo_ptrs[NUM_LAYERS] = {};
    for (int li = T3_LOOP_START; li < T3_CODA_END; ++li) {
      std::string key = "model.llm.layers." + std::to_string(li) + ".attn.wo_ud.weight";
      const auto &info = tsf.info(key);
      assert(info.dtype == "BF16" && info.shape.size() == 2
             && info.shape[0] == HIDDEN_SIZE && info.shape[1] == Q_PROJ_DIM);
      wo_copies[li].resize(size_t(HIDDEN_SIZE) * Q_PROJ_DIM);
      std::memcpy(wo_copies[li].data(), tsf.raw_ptr(key), size_t(info.nbytes));
      wo_ptrs[li] = wo_copies[li].data();
    }
    SculptorAudit aud = apply_t3_sculptor_host(
        basis_st_env, basis_env ? std::string(basis_env) : std::string(), wo_ptrs);
    assert(aud.layers_edited == 18);
    assert(aud.max_err_fp32 < 1e-6 && aud.max_harm_fp32 < 1e-6);
    assert(aud.max_err_bf16 < 1e-2 && aud.max_harm_bf16 < 1e-2);
    std::printf("[PASS] Pure-C++ T3 Sculptor L6..L23: edited=%d max_err_fp32=%.2e max_harm_fp32=%.2e max_err_bf16=%.2e max_harm_bf16=%.2e\n",
                aud.layers_edited, aud.max_err_fp32, aud.max_harm_fp32, aud.max_err_bf16, aud.max_harm_bf16);
  }
  std::printf("[PASS] ALL HOST SELFTESTS PASSED\n");
  return 0;
}
