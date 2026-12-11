// SPDX-License-Identifier: FSL-1.1-ALv2
// Exact T3 Teacher Sculptor (Loop50_Coda100_wo_ud, L6..L23) in pure C++ (FP32 -> BF16).
// Matches heal/standalone_train.py:apply_teacher_sculptor_t3_in_memory() bit-for-bit:
//   - Verifies SHA-256 of the source .pt basis file against pinned T3_BASIS_SHA256 (441bf265...).
//   - Reads the 18-layer orthogonal basis vectors (u_orth, u_bias, h_hat [2304] FP32) from a
//     safetensors export of that exact basis (verified by embedded source_pt_sha256 metadata).
//   - Projects teacher wo_ud [2304, 3072] in FP32:
//       w_new = w_old - alpha * U @ (U^T @ w_old)   (alpha=0.5 on L6..17, 1.0 on L18..23)
//     and rounds to IEEE-754 RNE BF16 while checking max_err_fp32 and max_harm_fp32.
#pragma once

#include "config.cuh"
#include "safetensors.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace sm100 {

// Exact IEEE-754 round-to-nearest-even FP32 -> BF16 (matches PyTorch .to(torch.bfloat16)).
inline uint16_t f32_to_bf16_rne(float x) {
  uint32_t bits = 0;
  std::memcpy(&bits, &x, 4);
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u); // quiet NaN
  }
  uint32_t lsb = (bits >> 16) & 1u;
  uint32_t rounding_bias = 0x7FFFu + lsb;
  return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float bf16_to_f32(uint16_t h) {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float x = 0.0f;
  std::memcpy(&x, &bits, 4);
  return x;
}

struct SculptorAudit {
  int layers_edited = 0;
  double max_err_fp32 = 0.0;
  double max_harm_fp32 = 0.0;
  double max_err_bf16 = 0.0;
  double max_harm_bf16 = 0.0;
};

// Apply exact T3 Loop50_Coda100_wo_ud projection in-place to teacher wo_ud BF16 buffers [2304, 3072].
// `wo_bf16_by_layer[l]` must point to [HIDDEN_SIZE * Q_PROJ_DIM] uint16_t BF16 elements on host
// (before uploading to GPU) for all l in [T3_LOOP_START, T3_CODA_END).
inline SculptorAudit apply_t3_sculptor_host(
    const std::string &basis_safetensors_path,
    const std::string &orig_pt_path_for_sha_check,
    uint16_t *wo_bf16_by_layer[NUM_LAYERS]) {
  if (!orig_pt_path_for_sha_check.empty()) {
    std::string got_sha = st::Sha256::file_hex(orig_pt_path_for_sha_check);
    if (got_sha != T3_BASIS_SHA256) {
      throw std::runtime_error("T3 sculptor .pt SHA-256 mismatch: got " + got_sha
                               + " expected " + T3_BASIS_SHA256);
    }
  }

  st::SafeTensorsFile bf(basis_safetensors_path);
  auto it = bf.metadata.find("source_pt_sha256");
  if (it == bf.metadata.end() || it->second != T3_BASIS_SHA256) {
    throw std::runtime_error("T3 basis safetensors missing/mismatched source_pt_sha256 pin");
  }

  SculptorAudit audit;
  std::vector<float> w_old(size_t(HIDDEN_SIZE) * Q_PROJ_DIM);
  std::vector<float> w_new(size_t(HIDDEN_SIZE) * Q_PROJ_DIM);
  std::vector<double> old_u0(Q_PROJ_DIM), old_u1(Q_PROJ_DIM), old_h(Q_PROJ_DIM);

  for (int li = T3_LOOP_START; li < T3_CODA_END; ++li) {
    uint16_t *wo = wo_bf16_by_layer[li];
    if (!wo) throw std::runtime_error("T3 sculptor: null wo_ud pointer at layer " + std::to_string(li));

    const double alpha = (li < T3_LOOP_END) ? double(T3_LOOP_ALPHA) : double(T3_CODA_ALPHA);
    const std::string pfx = "L" + std::to_string(li) + ".";
    const float *u_orth = bf.ptr<float>(pfx + "u_orth");
    const float *u_bias = bf.ptr<float>(pfx + "u_bias");
    const float *h_hat  = bf.ptr<float>(pfx + "h_hat");

    // Unpack BF16 wo_ud [2304, 3072] to FP32 and verify finite.
    for (size_t i = 0; i < w_old.size(); ++i) {
      float v = bf16_to_f32(wo[i]);
      if (!std::isfinite(v)) throw std::runtime_error("T3 sculptor: non-finite wo_ud");
      w_old[i] = v;
    }

    // Compute old_u = U^T @ w_old [2, 3072] and old_h = h_hat^T @ w_old [3072].
    std::fill(old_u0.begin(), old_u0.end(), 0.0);
    std::fill(old_u1.begin(), old_u1.end(), 0.0);
    std::fill(old_h.begin(), old_h.end(), 0.0);
    for (int r = 0; r < HIDDEN_SIZE; ++r) {
      const double u0 = double(u_orth[r]);
      const double u1 = double(u_bias[r]);
      const double hh = double(h_hat[r]);
      const float *row = w_old.data() + size_t(r) * Q_PROJ_DIM;
      for (int c = 0; c < Q_PROJ_DIM; ++c) {
        const double v = double(row[c]);
        old_u0[c] += u0 * v;
        old_u1[c] += u1 * v;
        old_h[c]  += hh * v;
      }
    }

    double old_u_norm2 = 0.0, old_h_norm2 = 0.0;
    for (int c = 0; c < Q_PROJ_DIM; ++c) {
      old_u_norm2 += old_u0[c] * old_u0[c] + old_u1[c] * old_u1[c];
      old_h_norm2 += old_h[c] * old_h[c];
    }
    const double old_u_norm = std::sqrt(old_u_norm2);
    const double old_h_norm = std::sqrt(old_h_norm2);
    if (old_u_norm < 1e-8 || old_h_norm < 1e-8)
      throw std::runtime_error("T3 sculptor: degenerate baseline projection norm");

    // Apply w_new = w_old - alpha * (u_orth * old_u0 + u_bias * old_u1) and round to BF16.
    for (int r = 0; r < HIDDEN_SIZE; ++r) {
      const double au0 = alpha * double(u_orth[r]);
      const double au1 = alpha * double(u_bias[r]);
      const float *src_row = w_old.data() + size_t(r) * Q_PROJ_DIM;
      float *dst_row = w_new.data() + size_t(r) * Q_PROJ_DIM;
      uint16_t *bf_row = wo + size_t(r) * Q_PROJ_DIM;
      for (int c = 0; c < Q_PROJ_DIM; ++c) {
        float vn = static_cast<float>(double(src_row[c]) - (au0 * old_u0[c] + au1 * old_u1[c]));
        dst_row[c] = vn;
        bf_row[c] = f32_to_bf16_rne(vn);
      }
    }

    // Verify exact retention/suppression audit in FP32 and post-BF16.
    auto check_err = [&](const float *mat, bool is_bf16_mat) {
      double err_u2 = 0.0, err_h2 = 0.0;
      const double target_keep = 1.0 - alpha;
      for (int c = 0; c < Q_PROJ_DIM; ++c) {
        double nu0 = 0.0, nu1 = 0.0, nh = 0.0;
        for (int r = 0; r < HIDDEN_SIZE; ++r) {
          double v = is_bf16_mat ? double(bf16_to_f32(wo[size_t(r) * Q_PROJ_DIM + c]))
                                 : double(mat[size_t(r) * Q_PROJ_DIM + c]);
          nu0 += double(u_orth[r]) * v;
          nu1 += double(u_bias[r]) * v;
          nh  += double(h_hat[r])  * v;
        }
        double du0 = nu0 - target_keep * old_u0[c];
        double du1 = nu1 - target_keep * old_u1[c];
        double dh  = nh  - old_h[c];
        err_u2 += du0 * du0 + du1 * du1;
        err_h2 += dh * dh;
      }
      double eu = std::sqrt(err_u2) / old_u_norm;
      double eh = std::sqrt(err_h2) / old_h_norm;
      if (is_bf16_mat) {
        if (eu > audit.max_err_bf16) audit.max_err_bf16 = eu;
        if (eh > audit.max_harm_bf16) audit.max_harm_bf16 = eh;
      } else {
        if (eu > audit.max_err_fp32) audit.max_err_fp32 = eu;
        if (eh > audit.max_harm_fp32) audit.max_harm_fp32 = eh;
      }
    };
    check_err(w_new.data(), false);
    check_err(nullptr, true);
    audit.layers_edited++;
  }
  return audit;
}

} // namespace sm100
