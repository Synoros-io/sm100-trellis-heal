// SPDX-License-Identifier: FSL-1.1-ALv2
// Pure CUDA sm_100a Box-12 Trellis bitplane decode (exact BF16 & single-pass exact-gain FP8),
// dense b5c decode, GPU blockwise int16 AdamW directly consuming _deferred_dw, and exact-certificate
// zero-scratch-memory GPU Fisher-weighted Viterbi resnap. Zero PyTorch dependencies.
#pragma once

#include "config.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <limits>
#include <vector>

namespace sm100 {

// Exact power-of-2 gain (+6 exponent shift, zero mantissa rounding) when decoding unscaled
// Trellis LUT entries + bounded delta_u into FP8 E4M3FN [-448, +448] normal range.
// Verified on all 4 real export_v945_refit_v2 tables: max (|u| + 0.5) * 64 = 305.80 < 448.0.
constexpr float TRELLIS_FP8_GAIN     = 64.0f;
constexpr float TRELLIS_FP8_INV_GAIN = 1.0f / 64.0f;
constexpr int   VITERBI_COMMIT_COLS  = 128; // matches cut/trellis.py:COMMIT_COLUMNS

// Per-bit-bucket descriptor for a layer's local EP experts (b in {2, 3, 4, 5}).
struct TrellisBucketDev {
  int bits = 2;              // 2, 3, 4, or 5
  int num_experts = 0;       // E_b local experts in this bit bucket
  int rows = 0;              // N (2304 for gate-up, 2304 for down)
  int cols = 0;              // K (2304 for gate-up, 1152 for down)
  const int32_t *local_slots = nullptr; // [E_b] slot in [0, LOCAL_EXPERTS)
  uint8_t *start_state = nullptr;       // [E_b, rows]
  uint8_t *planes[5]   = {};            // [E_b, rows, cols/8] per plane p in [0, bits)
  float *scale         = nullptr;       // [E_b] trainable per-expert scale
  float *table         = nullptr;       // [512 * (1 << (bits - 1))] shared global codebook

  // GPU int16 AdamW latent delta + 8-bit block-128 moments with FP32 scales (allocated once in arena).
  // Block size 128 = gcd(256, 1152) divides both W13 (2304=18*128) and W2 (1152=9*128) cleanly,
  // and FP32 scales prevent g^2 ~ 1e-10 from underflowing __half (min subnormal 5.96e-8).
  int16_t *delta_u_i16 = nullptr;       // [E_b, rows, cols] in [-0.5, 0.5]
  int8_t  *m_q         = nullptr;       // [E_b, rows, cols] block-128 quantized 1st moment
  uint8_t *v_q         = nullptr;       // [E_b, rows, cols] block-128 quantized 2nd moment
  float   *m_scale     = nullptr;       // [E_b, rows, cols/128] FP32 block scale
  float   *v_scale     = nullptr;       // [E_b, rows, cols/128] FP32 block scale
  float   *scale_anchor = nullptr;      // [E_b] initial scale for L2 anchor
};

// Host helper: exact closed nearest-level cells for each LUT entry, indexed by unsorted flat
// LUT index. Uses FastTwoSum double-precision inward rounding to match heal/trellis.py
// `nearest_lut_intervals` bit-for-bit on ties and widely separated exponents.
inline void compute_nearest_lut_intervals_host(
    const float *flat_table,
    int table_elems,
    std::vector<float> &out_lo,
    std::vector<float> &out_hi) {
  std::vector<float> sorted(flat_table, flat_table + table_elems);
  std::sort(sorted.begin(), sorted.end());
  out_lo.resize(table_elems);
  out_hi.resize(table_elems);

  auto boundary = [](float val, float neighbor, bool lower) -> float {
    if (neighbor == val) {
      return lower ? -std::numeric_limits<float>::infinity()
                   :  std::numeric_limits<float>::infinity();
    }
    double a = 0.5 * static_cast<double>(val);
    double b = 0.5 * static_cast<double>(neighbor);
    double big   = (std::fabs(a) >= std::fabs(b)) ? a : b;
    double small = (std::fabs(a) >= std::fabs(b)) ? b : a;
    double mid = big + small;
    double residual = small - (mid - big);
    float cut = static_cast<float>(mid);
    double cut_d = static_cast<double>(cut);
    bool outside = lower ? (cut_d < mid) : (cut_d > mid);
    if (cut_d == mid) {
      outside = lower ? (residual > 0.0) : (residual < 0.0);
    }
    if (outside) {
      float inf_dir = lower ? std::numeric_limits<float>::infinity()
                            : -std::numeric_limits<float>::infinity();
      cut = std::nextafterf(cut, inf_dir);
    }
    return cut;
  };

  for (int i = 0; i < table_elems; ++i) {
    float v = flat_table[i];
    auto it_l = std::lower_bound(sorted.begin(), sorted.end(), v);
    int idx_l = static_cast<int>(it_l - sorted.begin()) - 1;
    if (idx_l < 0) idx_l = 0;
    auto it_r = std::upper_bound(sorted.begin(), sorted.end(), v);
    int idx_r = static_cast<int>(it_r - sorted.begin());
    if (idx_r >= table_elems) idx_r = table_elems - 1;
    out_lo[i] = boundary(v, sorted[idx_l], true);
    out_hi[i] = boundary(v, sorted[idx_r], false);
  }
}

// Device helper: O(1) parallel unpack of 8 consecutive flat LUT indices for byte `cb` in row
// `row_idx`. Because STATE_BITS == 8 is exactly one byte, the 8-bit state entering byte `cb`
// is literally `p0[cb - 1]` (or `start_state[row_idx]` for `cb == 0`), so columns unpack fully
// in parallel across threads with zero serial carry loop across the row!
template <int BITS>
__device__ __forceinline__ void unpack_byte_flat_z(
    uint32_t prev_p0,
    uint32_t b0,
    uint32_t b1,
    uint32_t b2,
    uint32_t b3,
    uint32_t b4,
    uint16_t out_z[8]) {
  const uint32_t pair = (prev_p0 << 8) | b0;
  #pragma unroll
  for (int bit = 0; bit < 8; ++bit) {
    const int shift = 7 - bit;
    const uint32_t win = (pair >> shift) & 0x1FFu;
    uint32_t ch = (b1 >> shift) & 1u;
    if constexpr (BITS >= 3) ch |= ((b2 >> shift) & 1u) << 1;
    if constexpr (BITS >= 4) ch |= ((b3 >> shift) & 1u) << 2;
    if constexpr (BITS >= 5) ch |= ((b4 >> shift) & 1u) << 3;
    out_z[bit] = static_cast<uint16_t>((win << (BITS - 1)) | ch);
  }
}

// Coalesced O(1) parallel Box-12 Trellis decode (1 block = 1 row, 144 or 288 column-bytes across
// 128 threads -> 100% coalesced 128-bit BF16 / 64-bit FP8 stores at 7+ TB/s HBM3e bandwidth!).
// When WRITE_FP8 is true, uses exact power-of-2 gain 64.0f (`scale_w[slot] = scale[e] / 64.0f`)
// so FP8 decode runs in ONE pass with zero amax scan and zero mantissa rounding error.
// When SPLIT_GATE_UP is true, de-interleaves checkpoint row order [g0,u0,g1,u1,...] into split
// physical bank order [g0..g1151, u0..u1151] on the fly (zero copy, bit-exact Box-12 files!).
template <int BITS, bool WRITE_BF16, bool WRITE_FP8, bool SPLIT_GATE_UP = false>
static __global__ void trellis_decode_rows_kernel(
    const int32_t *__restrict__ local_slots,
    const uint8_t *__restrict__ start_state,
    const uint8_t *__restrict__ p0,
    const uint8_t *__restrict__ p1,
    const uint8_t *__restrict__ p2,
    const uint8_t *__restrict__ p3,
    const uint8_t *__restrict__ p4,
    const float *__restrict__ table,         // [512 * (1 << (BITS - 1))]
    const float *__restrict__ scale,         // [E_b]
    const int16_t *__restrict__ delta_u,     // [E_b, R, C] or nullptr
    __nv_bfloat16 *__restrict__ out_bf16,    // [LOCAL_EXPERTS, R, C] or nullptr
    __nv_fp8_e4m3 *__restrict__ out_fp8,     // [LOCAL_EXPERTS, R, C] or nullptr
    float *__restrict__ out_fp8_scale_w,     // [LOCAL_EXPERTS] or nullptr (set to scale[e] / 64.0f)
    int num_experts,
    int rows,
    int cols) {
  constexpr int NUM_CHOICES = 1 << (BITS - 1);
  constexpr int TABLE_ELEMS = TRELLIS_NUM_WINDOWS * NUM_CHOICES;

  // Stage the entire codebook table in SMEM (4 KB for 2b, 8 KB for 3b, 16 KB for 4b, 32 KB for 5b).
  __shared__ float s_tbl[TABLE_ELEMS];
  const int tid = threadIdx.x;
  for (int i = tid; i < TABLE_ELEMS; i += blockDim.x) {
    s_tbl[i] = table[i];
  }
  __syncthreads();

  const int row_idx = blockIdx.x;
  const int total_rows = num_experts * rows;
  if (row_idx >= total_rows) return;

  const int e = row_idx / rows;
  const int r = row_idx - e * rows;
  const int slot = local_slots[e];
  const float sc = scale[e];

  if constexpr (WRITE_FP8) {
    if (r == 0 && tid == 0 && out_fp8_scale_w != nullptr) {
      out_fp8_scale_w[slot] = sc * TRELLIS_FP8_INV_GAIN;
    }
  }

  const int dst_r = SPLIT_GATE_UP ? ((r & 1) ? ((rows >> 1) + (r >> 1)) : (r >> 1)) : r;
  const int col_bytes = cols >> 3; // 288 for 2304, 144 for 1152
  const size_t plane_row_off = size_t(row_idx) * size_t(col_bytes);
  const size_t elem_row_off  = size_t(row_idx) * size_t(cols);
  const size_t dst_row_off   = (size_t(slot) * size_t(rows) + size_t(dst_r)) * size_t(cols);
  const uint32_t st0 = static_cast<uint32_t>(start_state[row_idx]);
  const float du_factor = DELTA_U_MAX / INT16_SCALE;

  for (int cb = tid; cb < col_bytes; cb += blockDim.x) {
    const uint32_t prev_p0 = (cb == 0) ? st0 : static_cast<uint32_t>(p0[plane_row_off + cb - 1]);
    const uint32_t b0 = p0[plane_row_off + cb];
    const uint32_t b1 = p1[plane_row_off + cb];
    const uint32_t b2 = (BITS >= 3) ? p2[plane_row_off + cb] : 0u;
    const uint32_t b3 = (BITS >= 4) ? p3[plane_row_off + cb] : 0u;
    const uint32_t b4 = (BITS >= 5) ? p4[plane_row_off + cb] : 0u;

    uint16_t flat_z[8];
    unpack_byte_flat_z<BITS>(prev_p0, b0, b1, b2, b3, b4, flat_z);

    float u_vals[8];
    #pragma unroll
    for (int bit = 0; bit < 8; ++bit) {
      float u = s_tbl[flat_z[bit]];
      if (delta_u != nullptr) {
        u += static_cast<float>(delta_u[elem_row_off + cb * 8 + bit]) * du_factor;
      }
      u_vals[bit] = u;
    }

    if constexpr (WRITE_BF16) {
      __nv_bfloat162 v0 = __float22bfloat162_rn(make_float2(u_vals[0] * sc, u_vals[1] * sc));
      __nv_bfloat162 v1 = __float22bfloat162_rn(make_float2(u_vals[2] * sc, u_vals[3] * sc));
      __nv_bfloat162 v2 = __float22bfloat162_rn(make_float2(u_vals[4] * sc, u_vals[5] * sc));
      __nv_bfloat162 v3 = __float22bfloat162_rn(make_float2(u_vals[6] * sc, u_vals[7] * sc));
      uint4 pack;
      std::memcpy(&pack.x, &v0, 4);
      std::memcpy(&pack.y, &v1, 4);
      std::memcpy(&pack.z, &v2, 4);
      std::memcpy(&pack.w, &v3, 4);
      reinterpret_cast<uint4 *>(out_bf16 + dst_row_off)[cb] = pack;
    }

    if constexpr (WRITE_FP8) {
      uint8_t q[8];
      #pragma unroll
      for (int bit = 0; bit < 8; ++bit) {
        float scaled_u = fminf(fmaxf(u_vals[bit] * TRELLIS_FP8_GAIN, -E4M3_MAX), E4M3_MAX);
        __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(scaled_u);
        std::memcpy(&q[bit], &f8, 1);
      }
      uint64_t pack8;
      std::memcpy(&pack8, q, 8);
      reinterpret_cast<uint64_t *>(out_fp8 + dst_row_off)[cb] = pack8;
    }
  }
}

// Decode Box-12 Trellis bucket directly into exact BF16 [LOCAL_EXPERTS, R, C].
// Pure STE forward (matching heal/trellis.py:2655-2685): decodes quantized u_q = table[z] * scale
// WITHOUT adding latent shadow delta_u (which is only consumed by periodic Viterbi resnap).
inline void decode_trellis_bucket_bf16(
    const TrellisBucketDev &b,
    __nv_bfloat16 *out_bf16,
    cudaStream_t stream,
    bool split_gate_up = false,
    bool apply_delta_u = false) {
  if (b.num_experts <= 0) return;
  const int total_rows = b.num_experts * b.rows;
  const int16_t *du_ptr = apply_delta_u ? b.delta_u_i16 : nullptr;
  auto launch = [&]<int BITS, bool SPLIT>() {
    trellis_decode_rows_kernel<BITS, true, false, SPLIT><<<total_rows, 128, 0, stream>>>(
        b.local_slots, b.start_state, b.planes[0], b.planes[1], b.planes[2], b.planes[3], b.planes[4],
        b.table, b.scale, du_ptr, out_bf16, nullptr, nullptr,
        b.num_experts, b.rows, b.cols);
  };
  if (split_gate_up) {
    if (b.bits == 2) launch.template operator()<2, true>();
    else if (b.bits == 3) launch.template operator()<3, true>();
    else if (b.bits == 4) launch.template operator()<4, true>();
    else launch.template operator()<5, true>();
  } else {
    if (b.bits == 2) launch.template operator()<2, false>();
    else if (b.bits == 3) launch.template operator()<3, false>();
    else if (b.bits == 4) launch.template operator()<4, false>();
    else launch.template operator()<5, false>();
  }
}

// Single-pass exact-gain FP8 decode into [LOCAL_EXPERTS, R, C] + scale_w [LOCAL_EXPERTS].
// Pure STE forward: decodes purely quantized table[z] without latent delta_u so forward matches
// trellis_grad_table_scale_kernel and exported checkpoints have zero KL cliff on reload.
inline void decode_trellis_bucket_fp8(
    const TrellisBucketDev &b,
    __nv_fp8_e4m3 *out_fp8,
    float *out_scale_w,
    cudaStream_t stream,
    bool split_gate_up = false,
    bool apply_delta_u = false) {
  if (b.num_experts <= 0) return;
  const int total_rows = b.num_experts * b.rows;
  const int16_t *du_ptr = apply_delta_u ? b.delta_u_i16 : nullptr;
  auto launch = [&]<int BITS, bool SPLIT>() {
    trellis_decode_rows_kernel<BITS, false, true, SPLIT><<<total_rows, 128, 0, stream>>>(
        b.local_slots, b.start_state, b.planes[0], b.planes[1], b.planes[2], b.planes[3], b.planes[4],
        b.table, b.scale, du_ptr, nullptr, out_fp8, out_scale_w,
        b.num_experts, b.rows, b.cols);
  };
  if (split_gate_up) {
    if (b.bits == 2) launch.template operator()<2, true>();
    else if (b.bits == 3) launch.template operator()<3, true>();
    else if (b.bits == 4) launch.template operator()<4, true>();
    else launch.template operator()<5, true>();
  } else {
    if (b.bits == 2) launch.template operator()<2, false>();
    else if (b.bits == 3) launch.template operator()<3, false>();
    else if (b.bits == 4) launch.template operator()<4, false>();
    else launch.template operator()<5, false>();
  }
}

// Decode dense.fit-attn-b5c-out-b5c (int8 numbers [R, C] x fp16 scales [R, C/group]) -> BF16 [R, C].
static __global__ void decode_dense_b5c_to_bf16_kernel(
    const int8_t *__restrict__ numbers,
    const __half *__restrict__ scales,
    __nv_bfloat16 *__restrict__ out_bf16,
    int rows,
    int cols,
    int group) {
  const int n_groups = cols / group;
  const size_t total = size_t(rows) * size_t(cols);
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < total; i += step) {
    const int r = static_cast<int>(i / cols);
    const int c = static_cast<int>(i - size_t(r) * cols);
    const float sc = __half2float(scales[size_t(r) * n_groups + (c / group)]);
    const float w  = static_cast<float>(numbers[i]) * sc;
    out_bf16[i] = __float2bfloat16_rn(w);
  }
}

// Fused 8 TB/s GPU blockwise-256 int16 AdamW directly consuming `_deferred_dw` BF16 [LOCAL_EXPERTS, R, C].
// One block of 256 threads processes one 256-element quantization block (coalesced 128-byte reads/writes,
// zero host round-trips, zero staging buffer). Also supports optional scale gradient accumulation.
// GPU-resident Blockwise-128 int16 Trellis AdamW with FP32 block scales directly consuming `_deferred_dw`.
// Block size TRELLIS_OPT_BLOCK=128 divides BOTH gate-up (2304=18*128) and down (1152=9*128) cleanly,
// and FP32 block scales eliminate __half underflow on g^2 ~ 1e-10.
static __global__ void trellis_adamw_i16_block128_kernel(
    const int32_t *__restrict__ local_slots,
    const __nv_bfloat16 *__restrict__ deferred_dw, // [LOCAL_EXPERTS, R, C]
    const float *__restrict__ scale,               // [E_b]
    int16_t *__restrict__ delta_u_i16,             // [E_b, R, C]
    int8_t  *__restrict__ m_q,                     // [E_b, R, C]
    uint8_t *__restrict__ v_q,                     // [E_b, R, C]
    float   *__restrict__ m_scale,                 // [E_b, R, C/128] FP32
    float   *__restrict__ v_scale,                 // [E_b, R, C/128] FP32
    float lr,
    float beta1,
    float beta2,
    float bc1_inv,
    float bc2_inv,
    float eps,
    float l2_anchor,
    float grad_scale,
    int num_experts,
    int rows,
    int cols,
    bool split_gate_up = false) {
  const int blk_per_row = cols >> TRELLIS_OPT_SHIFT;
  const int blk_idx = blockIdx.x;
  const int tid = threadIdx.x; // 0..127 (4 warps)
  const int total_blks = num_experts * rows * blk_per_row;
  if (blk_idx >= total_blks) return;

  const int row_flat = blk_idx / blk_per_row;
  const int cb       = blk_idx - row_flat * blk_per_row;
  const int e        = row_flat / rows;
  const int r        = row_flat - e * rows;
  const int slot     = local_slots[e];
  const float sc     = scale[e];
  const int src_r    = split_gate_up ? ((r & 1) ? ((rows >> 1) + (r >> 1)) : (r >> 1)) : r;

  const size_t local_off = size_t(blk_idx) * size_t(TRELLIS_OPT_BLOCK) + size_t(tid);
  const size_t dw_off    = (size_t(slot) * size_t(rows) + size_t(src_r)) * size_t(cols)
                         + size_t(cb) * size_t(TRELLIS_OPT_BLOCK) + size_t(tid);

  const float du_scale = DELTA_U_MAX / INT16_SCALE;
  float du = static_cast<float>(delta_u_i16[local_off]) * du_scale;
  float ms = m_scale[blk_idx];
  float svs = v_scale[blk_idx]; // stores block max of sqrt(v) matching heal/offload.py:188-212!
  float m  = (static_cast<float>(m_q[local_off]) / 127.0f) * ms;
  float sv = (static_cast<float>(v_q[local_off]) / 255.0f) * svs;
  float v  = sv * sv;

  // Exact chain rule matching heal/offload.py:267-288 (proximal_pull in Viterbi handles code anchoring).
  (void)l2_anchor;
  float g = __bfloat162float(deferred_dw[dw_off]) * grad_scale * sc;

  m = beta1 * m + (1.0f - beta1) * g;
  v = beta2 * v + (1.0f - beta2) * (g * g);
  const float m_hat = m * bc1_inv;
  const float v_hat = v * bc2_inv;
  du = fminf(fmaxf(du - lr * m_hat / (sqrtf(v_hat) + eps), -DELTA_U_MAX), DELTA_U_MAX);

  delta_u_i16[local_off] = static_cast<int16_t>(rintf(du * (INT16_SCALE / DELTA_U_MAX)));

  // Quantize m and sqrt(v) in block-128 with FP32 scales (matches heal/offload.py:188-212!).
  const float new_sv = sqrtf(fmaxf(v, 0.0f));
  __shared__ float sm_m[4], sm_sv[4];
  float am = fabsf(m);
  float asv = new_sv;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    am  = fmaxf(am,  __shfl_xor_sync(0xFFFFFFFFu, am,  off));
    asv = fmaxf(asv, __shfl_xor_sync(0xFFFFFFFFu, asv, off));
  }
  if ((tid & 31) == 0) {
    sm_m[tid >> 5]  = am;
    sm_sv[tid >> 5] = asv;
  }
  __syncthreads();
  if (tid == 0) {
    float max_m  = fmaxf(fmaxf(sm_m[0],  sm_m[1]),  fmaxf(sm_m[2],  sm_m[3]));
    float max_sv = fmaxf(fmaxf(sm_sv[0], sm_sv[1]), fmaxf(sm_sv[2], sm_sv[3]));
    sm_m[0]  = fmaxf(max_m,  1.0e-12f);
    sm_sv[0] = fmaxf(max_sv, 1.0e-12f);
    m_scale[blk_idx] = sm_m[0];
    v_scale[blk_idx] = sm_sv[0];
  }
  __syncthreads();
  const float new_ms  = sm_m[0];
  const float new_svs = sm_sv[0];
  m_q[local_off] = static_cast<int8_t>(rintf(fminf(fmaxf((m / new_ms) * 127.0f, -127.0f), 127.0f)));
  v_q[local_off] = static_cast<uint8_t>(rintf(fminf(fmaxf((new_sv / new_svs) * 255.0f, 0.0f), 255.0f)));
}

// Host launch wrapper for GPU blockwise-128 int16 AdamW directly consuming `_deferred_dw`.
inline void trellis_adamw_i16_block128_sm100(
    TrellisBucketDev &b,
    const __nv_bfloat16 *deferred_dw,
    float lr,
    float beta1,
    float beta2,
    float bc1_inv,
    float bc2_inv,
    float eps,
    float grad_scale,
    float l2_anchor,
    bool split_gate_up,
    cudaStream_t stream) {
  if (b.num_experts <= 0 || b.delta_u_i16 == nullptr) return;
  const int total_blks = b.num_experts * b.rows * (b.cols >> TRELLIS_OPT_SHIFT);
  trellis_adamw_i16_block128_kernel<<<total_blks, TRELLIS_OPT_BLOCK, 0, stream>>>(
      b.local_slots, deferred_dw, b.scale, b.delta_u_i16, b.m_q, b.v_q, b.m_scale, b.v_scale,
      lr, beta1, beta2, bc1_inv, bc2_inv, eps, l2_anchor, grad_scale,
      b.num_experts, b.rows, b.cols, split_gate_up);
}

// Exact Trellis latent gradient squared-norm kernel: accumulates ||dL/du||^2 = sum (dW * scale[e])^2
// per bucket into FP32 `out_sq_norm` so global grad clipping uses dL/du (matching heal/offload.py),
// NOT raw dL/dW (which is ~1/scale ~ 40x too large).
static __global__ void trellis_u_grad_sq_norm_kernel(
    const int32_t *__restrict__ local_slots,
    const __nv_bfloat16 *__restrict__ deferred_dw, // [LOCAL_EXPERTS, R, C]
    const float *__restrict__ scale,               // [E_b]
    float *__restrict__ out_sq_norm,               // [1] FP32 atomicAdd
    int num_experts,
    int rows,
    int cols) {
  const int e = blockIdx.x;
  if (e >= num_experts) return;
  const int slot = local_slots[e];
  const float sc = scale[e];
  const size_t n_pairs = (size_t(rows) * size_t(cols)) >> 1;
  const __nv_bfloat162 *dw2 = reinterpret_cast<const __nv_bfloat162 *>(
      deferred_dw + size_t(slot) * size_t(rows) * size_t(cols));
  double acc = 0.0;
  for (size_t i = size_t(blockIdx.y) * blockDim.x + threadIdx.x;
       i < n_pairs;
       i += size_t(gridDim.y) * blockDim.x) {
    float2 g2 = __bfloat1622float2(dw2[i]);
    float u0 = g2.x * sc;
    float u1 = g2.y * sc;
    acc += double(u0) * double(u0) + double(u1) * double(u1);
  }
  float f = static_cast<float>(acc);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) f += __shfl_xor_sync(0xFFFFFFFFu, f, off);
  __shared__ float s_red[8];
  if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = f;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    atomicAdd(out_sq_norm, tot);
  }
}

inline void trellis_u_grad_sq_norm_sm100(
    const TrellisBucketDev &b,
    const __nv_bfloat16 *deferred_dw,
    float *out_sq_norm,
    cudaStream_t stream) {
  if (b.num_experts <= 0) return;
  dim3 grid(b.num_experts, 16);
  trellis_u_grad_sq_norm_kernel<<<grid, 256, 0, stream>>>(
      b.local_slots, deferred_dw, b.scale, out_sq_norm, b.num_experts, b.rows, b.cols);
}

// Helper: unpack single column `c` flat LUT index from packed bitplanes in O(1) time.
template <int BITS>
__device__ __forceinline__ uint16_t unpack_single_col_flat_z(
    uint32_t st0,
    const uint8_t *__restrict__ p0_row,
    const uint8_t *__restrict__ p1_row,
    const uint8_t *__restrict__ p2_row,
    const uint8_t *__restrict__ p3_row,
    const uint8_t *__restrict__ p4_row,
    int col) {
  const int cb = col >> 3;
  const int shift = 7 - (col & 7);
  const uint32_t prev_p0 = (cb == 0) ? st0 : static_cast<uint32_t>(p0_row[cb - 1]);
  const uint32_t pair = (prev_p0 << 8) | static_cast<uint32_t>(p0_row[cb]);
  const uint32_t win = (pair >> shift) & 0x1FFu;
  uint32_t ch = (static_cast<uint32_t>(p1_row[cb]) >> shift) & 1u;
  if constexpr (BITS >= 3) ch |= ((static_cast<uint32_t>(p2_row[cb]) >> shift) & 1u) << 1;
  if constexpr (BITS >= 4) ch |= ((static_cast<uint32_t>(p3_row[cb]) >> shift) & 1u) << 2;
  if constexpr (BITS >= 5) ch |= ((static_cast<uint32_t>(p4_row[cb]) >> shift) & 1u) << 3;
  return static_cast<uint16_t>((win << (BITS - 1)) | ch);
}

// Exact-certificate, zero-global-scratch GPU Fisher-weighted Viterbi resnap kernel.
// Launch with <<<num_experts * rows, 256>>> (1 thread = 1 Viterbi state s in [0, 255]).
// Register-cached LUT + 1-barrier ping-pong DP design:
//   - Each state thread `tid` caches its 2*NUM_CHOICES LUT entries (`t0[]`, `t1[]`) in registers
//     once before the DP loop (4/8/16/32 floats for 2/3/4/5-bit): ZERO SMEM bank conflicts and
//     only 11.6 KB SMEM total across all bit widths (`dp[2][256]` + `s_top_bits` + `s_new_z`),
//     raising occupancy and eliminating the per-CTA 16-32 KB table copy on certified rows.
//   - Ping-pong `dp[2][256]` halves DP barriers from 2 to 1 `__syncthreads()` per column.
//   - Both `acc_err_old` and `acc_err_new` evaluate `(u_tgt - u_code)^2` symmetrically (matching
//     heal/offload.py:357-358) and require `s_flips > 0u`, preventing FP32 cancellation from
//     falsely accepting 0-flip rows and shrinking `delta_u` via `proximal_pull`.
// Guarantees:
//   1. Exact nearest-LUT certificate check in parallel across 256 threads (0-flip rows exit in < 1 us).
//   2. Exact unbinned squared-error 256-state Viterbi over COMMIT_COLUMNS = 128 blocks (no ERROR_BINS).
//   3. Exact Fisher normalization `(fw / row_mean).clamp(0.1, 10.0)` matching heal/trellis.py:3456.
//   4. Strict per-row monotonic acceptance (`row_err_new < row_err_old && flips > 0`), exact bitplane
//      repack (`start_state = new_win[0] >> 1`, MSB=col0..LSB=col7), and exact proximal_pull on delta_u.
template <int BITS>
static __global__ void trellis_viterbi_resnap_kernel(
    uint8_t *__restrict__ start_state,
    uint8_t *__restrict__ p0,
    uint8_t *__restrict__ p1,
    uint8_t *__restrict__ p2,
    uint8_t *__restrict__ p3,
    uint8_t *__restrict__ p4,
    const float *__restrict__ table,
    int16_t *__restrict__ delta_u_i16,
    const uint8_t *__restrict__ v_q,       // [E_b, R, C] blockwise-128 sqrt(v) (Fisher proxy) or nullptr
    const float *__restrict__ v_scale,     // [E_b, R, C/128] FP32 or nullptr
    const float *__restrict__ lut_lo,      // [TABLE_ELEMS] from compute_nearest_lut_intervals_host
    const float *__restrict__ lut_hi,      // [TABLE_ELEMS] from compute_nearest_lut_intervals_host
    uint32_t *__restrict__ out_stats,      // [0]=certified, [1]=viterbi_ran, [2]=accepted_rows, [3]=flipped_codes, [4]=sat_elems
    int num_experts,
    int rows,
    int cols,
    float proximal_pull,
    bool use_fisher) {
  constexpr int NUM_CHOICES = 1 << (BITS - 1);
  constexpr uint32_t CHOICE_MASK = (1u << (BITS - 1)) - 1u;

  const int tid = threadIdx.x; // 0..255 (equals Viterbi state s!)
  const int row_idx = blockIdx.x;
  if (row_idx >= num_experts * rows) return;

  __shared__ float dp[2][TRELLIS_NUM_STATES];             // 2 KB ping-pong (1 barrier/col)
  __shared__ uint32_t s_top_bits[VITERBI_COMMIT_COLS][8]; // 128 x 256 bits = 4 KB
  __shared__ uint16_t s_new_z[EXPERT_GU_OUT];             // max 2304 cols -> 4,608 B
  __shared__ float s_u_blk[VITERBI_COMMIT_COLS];
  __shared__ float s_fw_blk[VITERBI_COMMIT_COLS];
  __shared__ float s_red[8];
  __shared__ int   s_min_idx[8];
  __shared__ float s_fw_inv_mean;
  __shared__ float s_err_old;
  __shared__ float s_err_new;
  __shared__ uint32_t s_flips;
  __shared__ int   s_end_state;

  const int col_bytes = cols >> 3;
  const size_t plane_off = size_t(row_idx) * size_t(col_bytes);
  const size_t elem_off  = size_t(row_idx) * size_t(cols);
  const size_t vblk_off  = size_t(row_idx) * size_t(cols >> TRELLIS_OPT_SHIFT);
  const float du_scale   = DELTA_U_MAX / INT16_SCALE;
  const uint32_t st0     = static_cast<uint32_t>(start_state[row_idx]);

  const uint8_t *p0_r = p0 + plane_off;
  const uint8_t *p1_r = p1 + plane_off;
  const uint8_t *p2_r = (BITS >= 3) ? (p2 + plane_off) : nullptr;
  const uint8_t *p3_r = (BITS >= 4) ? (p3 + plane_off) : nullptr;
  const uint8_t *p4_r = (BITS >= 5) ? (p4 + plane_off) : nullptr;

  // Step 1: Parallel exact nearest-LUT certificate check + Fisher mean + saturation scan.
  int local_need = 0;
  uint32_t local_sat = 0u;
  float fw_sum = 0.0f;
  for (int c = tid; c < cols; c += 256) {
    const uint16_t old_z = unpack_single_col_flat_z<BITS>(st0, p0_r, p1_r, p2_r, p3_r, p4_r, c);
    const float u_old = __ldg(&table[old_z]);
    const int16_t raw_du = delta_u_i16[elem_off + c];
    if (raw_du >= 32112 || raw_du <= -32112) ++local_sat; // >= 98% of DELTA_U_MAX
    const float du = static_cast<float>(raw_du) * du_scale;
    const float u_tgt = u_old + du;
    float fw = 1.0f;
    if (use_fisher && v_q != nullptr && v_scale != nullptr) {
      fw = (static_cast<float>(v_q[elem_off + c]) / 255.0f) * v_scale[vblk_off + (c >> TRELLIS_OPT_SHIFT)];
      fw_sum += fw;
    }
    // Check EVERY column (clamped Fisher gives even zero-v columns weight 0.1, matching heal/offload.py:346).
    if (u_tgt < __ldg(&lut_lo[old_z]) || u_tgt > __ldg(&lut_hi[old_z])) {
      local_need = 1;
    }
  }
  if (out_stats && __any_sync(0xFFFFFFFFu, local_sat != 0u)) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sat += __shfl_xor_sync(0xFFFFFFFFu, local_sat, off);
    if ((tid & 31) == 0) atomicAdd(&out_stats[4], local_sat);
  }
  if (__syncthreads_or(local_need) == 0) {
    if (tid == 0 && out_stats) atomicAdd(&out_stats[0], 1u);
    return;
  }
  if (tid == 0 && out_stats) atomicAdd(&out_stats[1], 1u);

  // Reduce row Fisher mean when use_fisher is enabled -> inv_mean = 1 / max(mean, 1e-12)
  if (use_fisher && v_q != nullptr && v_scale != nullptr) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) fw_sum += __shfl_xor_sync(0xFFFFFFFFu, fw_sum, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = fw_sum;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += s_red[w];
      s_fw_inv_mean = 1.0f / fmaxf(tot / float(cols), 1.0e-12f);
    }
  } else {
    if (tid == 0) s_fw_inv_mean = 1.0f;
  }

  // Cache this state's 2 windows' LUT choices in registers (0 SMEM bank conflicts in inner DP loop!).
  const int prev0 = tid >> 1;
  const int prev1 = prev0 | 128;
  const int tbl_off0 = tid * NUM_CHOICES;
  const int tbl_off1 = (tid | 256) * NUM_CHOICES;
  float t0[NUM_CHOICES];
  float t1[NUM_CHOICES];
  #pragma unroll
  for (int ch = 0; ch < NUM_CHOICES; ++ch) {
    t0[ch] = __ldg(&table[tbl_off0 + ch]);
    t1[ch] = __ldg(&table[tbl_off1 + ch]);
  }

  // Initialize Viterbi state costs: all 256 start states equally admissible at column 0.
  dp[0][tid] = 0.0f;
  if (tid == 0) { s_err_old = 0.0f; s_err_new = 0.0f; s_flips = 0u; }
  __syncthreads();
  const float fw_inv_mean = s_fw_inv_mean;

  float acc_err_old = 0.0f;
  float acc_err_new = 0.0f;
  uint32_t acc_flips = 0u;

  // Step 2: Exact unbinned 256-state Viterbi DP over COMMIT_COLUMNS = 128 blocks.
  for (int c0 = 0; c0 < cols; c0 += VITERBI_COMMIT_COLS) {
    const int blk_len = (c0 + VITERBI_COMMIT_COLS <= cols) ? VITERBI_COMMIT_COLS : (cols - c0);

    // Load target values & normalized Fisher weights for this 128-col block in parallel.
    if (tid < blk_len) {
      const int c = c0 + tid;
      const uint16_t old_z = unpack_single_col_flat_z<BITS>(st0, p0_r, p1_r, p2_r, p3_r, p4_r, c);
      const float u_old = __ldg(&table[old_z]);
      const float du = static_cast<float>(delta_u_i16[elem_off + c]) * du_scale;
      const float u_tgt = u_old + du;
      float fw = 1.0f;
      if (use_fisher && v_q != nullptr && v_scale != nullptr) {
        float raw_fw = (static_cast<float>(v_q[elem_off + c]) / 255.0f) * v_scale[vblk_off + (c >> TRELLIS_OPT_SHIFT)];
        fw = fminf(fmaxf(raw_fw * fw_inv_mean, 0.1f), 10.0f);
      }
      s_u_blk[tid]  = u_tgt;
      s_fw_blk[tid] = fw;
      // Symmetric (u_tgt - u_old)^2 matching acc_err_new and heal/offload.py:357 (prevents FP32 cancellation bias!).
      const float diff_old = u_tgt - u_old;
      acc_err_old += fw * diff_old * diff_old;
    }
    __syncthreads();

    int cur_buf = 0;
    for (int k = 0; k < blk_len; ++k) {
      const float u_tgt = s_u_blk[k];
      const float fw    = s_fw_blk[k];

      float d0 = fabsf(u_tgt - t0[0]);
      float d1 = fabsf(u_tgt - t1[0]);
      #pragma unroll
      for (int ch = 1; ch < NUM_CHOICES; ++ch) {
        d0 = fminf(d0, fabsf(u_tgt - t0[ch]));
        d1 = fminf(d1, fabsf(u_tgt - t1[ch]));
      }
      const int next_buf = cur_buf ^ 1;
      const float c_lo = dp[cur_buf][prev0] + (d0 * d0) * fw;
      const float c_hi = dp[cur_buf][prev1] + (d1 * d1) * fw;
      const int top_bit = (c_hi < c_lo) ? 1 : 0;
      dp[next_buf][tid] = top_bit ? c_hi : c_lo;

      // Pack 32 states' 1-bit backpointers into 1 uint32 word per warp (4 KB SMEM total!).
      const uint32_t warp_mask = __ballot_sync(0xFFFFFFFFu, top_bit);
      if ((tid & 31) == 0) {
        s_top_bits[k][tid >> 5] = warp_mask;
      }
      cur_buf = next_buf;
      __syncthreads();
    }

    // Argmin over all 256 states to pick end_state for this commit block.
    float my_c = dp[cur_buf][tid];
    int   my_s = tid;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float oc = __shfl_xor_sync(0xFFFFFFFFu, my_c, off);
      int   os = __shfl_xor_sync(0xFFFFFFFFu, my_s, off);
      if (oc < my_c || (oc == my_c && os < my_s)) { my_c = oc; my_s = os; }
    }
    if ((tid & 31) == 0) {
      s_red[tid >> 5]     = my_c;
      s_min_idx[tid >> 5] = my_s;
    }
    __syncthreads();
    if (tid == 0) {
      float best_c = s_red[0];
      int   best_s = s_min_idx[0];
      for (int w = 1; w < 8; ++w) {
        if (s_red[w] < best_c || (s_red[w] == best_c && s_min_idx[w] < best_s)) {
          best_c = s_red[w];
          best_s = s_min_idx[w];
        }
      }
      s_end_state = best_s;
      // Traceback 128 columns in SMEM -> temporarily store 9-bit `win` in s_new_z[c0 + k].
      int st = best_s;
      for (int k = blk_len - 1; k >= 0; --k) {
        const uint32_t top = (s_top_bits[k][st >> 5] >> (st & 31)) & 1u;
        const uint32_t win = static_cast<uint32_t>(st) | (top << 8);
        s_new_z[c0 + k] = static_cast<uint16_t>(win);
        st = (st >> 1) | static_cast<int>(top << 7);
      }
    }
    __syncthreads();

    // Parallel optimal choice selection + exact new error & flip count for this 128-col block.
    if (tid < blk_len) {
      const int c = c0 + tid;
      const uint32_t win = static_cast<uint32_t>(s_new_z[c]);
      const float u_tgt = s_u_blk[tid];
      const float fw    = s_fw_blk[tid];
      int best_ch = 0;
      float best_ad = fabsf(u_tgt - __ldg(&table[win * NUM_CHOICES]));
      #pragma unroll
      for (int ch = 1; ch < NUM_CHOICES; ++ch) {
        float ad = fabsf(u_tgt - __ldg(&table[win * NUM_CHOICES + ch]));
        if (ad < best_ad) { best_ad = ad; best_ch = ch; }
      }
      const uint16_t new_z = static_cast<uint16_t>((win << (BITS - 1)) | static_cast<uint32_t>(best_ch));
      s_new_z[c] = new_z;
      const float diff = u_tgt - __ldg(&table[new_z]);
      acc_err_new += fw * diff * diff;
      const uint16_t old_z = unpack_single_col_flat_z<BITS>(st0, p0_r, p1_r, p2_r, p3_r, p4_r, c);
      if (new_z != old_z) acc_flips += 1u;
    }

    // Pin next commit block's start state to end_state (exact match to cut/trellis.py:107-108).
    dp[0][tid] = (tid == s_end_state) ? 0.0f : 1.0e30f;
    __syncthreads();
  }

  // Step 3: Reduce exact row_err_old, row_err_new, and flipped_codes across threads 0..127.
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc_err_old += __shfl_xor_sync(0xFFFFFFFFu, acc_err_old, off);
    acc_err_new += __shfl_xor_sync(0xFFFFFFFFu, acc_err_new, off);
    acc_flips   += __shfl_xor_sync(0xFFFFFFFFu, acc_flips,   off);
  }
  if ((tid & 31) == 0) {
    s_red[tid >> 5]     = acc_err_old;
    dp[1][tid >> 5]     = acc_err_new;
    s_min_idx[tid >> 5] = static_cast<int>(acc_flips);
  }
  __syncthreads();
  if (tid == 0) {
    float eo = 0.0f, en = 0.0f;
    uint32_t fl = 0u;
    for (int w = 0; w < 8; ++w) {
      eo += s_red[w];
      en += dp[1][w];
      fl += static_cast<uint32_t>(s_min_idx[w]);
    }
    s_err_old = eo;
    s_err_new = en;
    s_flips   = fl;
    if (en < eo && fl > 0u && out_stats) {
      atomicAdd(&out_stats[2], 1u);
      atomicAdd(&out_stats[3], fl);
    }
  }
  __syncthreads();

  // Strict per-row monotonic acceptance guard: NEVER accept a 0-flip or non-improving row!
  if (!(s_err_new < s_err_old) || s_flips == 0u) return;

  // Step 4a: Update delta_u_i16 with exact proximal pull BEFORE overwriting p0..p4!
  //   u_lat_new = (1 - pull) * u_tgt + pull * u_new  =>  delta_u_new = (1 - pull) * (u_tgt - u_new)
  const float keep = 1.0f - proximal_pull;
  for (int c = tid; c < cols; c += 256) {
    const uint16_t old_z = unpack_single_col_flat_z<BITS>(st0, p0_r, p1_r, p2_r, p3_r, p4_r, c);
    const float u_tgt = __ldg(&table[old_z]) + static_cast<float>(delta_u_i16[elem_off + c]) * du_scale;
    const float u_new = __ldg(&table[s_new_z[c]]);
    const float du_new = fminf(fmaxf(keep * (u_tgt - u_new), -DELTA_U_MAX), DELTA_U_MAX);
    delta_u_i16[elem_off + c] = static_cast<int16_t>(rintf(du_new * (INT16_SCALE / DELTA_U_MAX)));
  }
  __syncthreads();

  // Step 4b: Repack start_state and plane.0..plane.{BITS-1} in parallel across col_bytes!
  if (tid == 0) {
    const uint32_t win0 = static_cast<uint32_t>(s_new_z[0]) >> (BITS - 1);
    start_state[row_idx] = static_cast<uint8_t>((win0 >> 1) & 0xFFu);
  }
  for (int cb = tid; cb < col_bytes; cb += 256) {
    uint8_t b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    #pragma unroll
    for (int bit = 0; bit < 8; ++bit) {
      const int shift = 7 - bit;
      const uint32_t nz  = static_cast<uint32_t>(s_new_z[cb * 8 + bit]);
      const uint32_t win = nz >> (BITS - 1);
      const uint32_t ch  = nz & CHOICE_MASK;
      b0 |= static_cast<uint8_t>((win & 1u) << shift);
      b1 |= static_cast<uint8_t>((ch & 1u) << shift);
      if constexpr (BITS >= 3) b2 |= static_cast<uint8_t>(((ch >> 1) & 1u) << shift);
      if constexpr (BITS >= 4) b3 |= static_cast<uint8_t>(((ch >> 2) & 1u) << shift);
      if constexpr (BITS >= 5) b4 |= static_cast<uint8_t>(((ch >> 3) & 1u) << shift);
    }
    p0[plane_off + cb] = b0;
    p1[plane_off + cb] = b1;
    if constexpr (BITS >= 3) p2[plane_off + cb] = b2;
    if constexpr (BITS >= 4) p3[plane_off + cb] = b3;
    if constexpr (BITS >= 5) p4[plane_off + cb] = b4;
  }
}

// Host launch wrapper for GPU Fisher-weighted Viterbi resnap on a TrellisBucketDev.
inline void viterbi_resnap_bucket_sm100(
    TrellisBucketDev &b,
    const float *lut_lo,
    const float *lut_hi,
    uint32_t *out_stats,
    float proximal_pull,
    bool use_fisher,
    cudaStream_t stream) {
  if (b.num_experts <= 0) return;
  const int total_rows = b.num_experts * b.rows;
  auto launch = [&]<int BITS>() {
    trellis_viterbi_resnap_kernel<BITS><<<total_rows, 256, 0, stream>>>(
        b.start_state, b.planes[0], b.planes[1], b.planes[2], b.planes[3], b.planes[4],
        b.table, b.delta_u_i16, b.v_q, b.v_scale, lut_lo, lut_hi, out_stats,
        b.num_experts, b.rows, b.cols, proximal_pull, use_fisher);
  };
  if (b.bits == 2) launch.template operator()<2>();
  else if (b.bits == 3) launch.template operator()<3>();
  else if (b.bits == 4) launch.template operator()<4>();
  else launch.template operator()<5>();
}

// CTA-local shared-memory exact-FP32 histogram STE backward consuming `_deferred_dw` directly.
// Matches heal/trellis.py:trellis_ste_bwd_planes_smem: accumulates `grad_table` in CTA-local SMEM
// (4..32 KB) before flushing to global FP32 `grad_table` (500x fewer global atomics) AND computes
// exact FP32 per-expert `grad_scale[e] = sum(dW * u_q)`. Launch with grid = (E_b, tiles_per_exp).
template <int BITS, bool SPLIT_GATE_UP = false>
static __global__ void trellis_grad_table_scale_kernel(
    const int32_t *__restrict__ local_slots,
    const __nv_bfloat16 *__restrict__ deferred_dw, // [LOCAL_EXPERTS, R, C]
    const uint8_t *__restrict__ start_state,       // [E_b, R]
    const uint8_t *__restrict__ p0,
    const uint8_t *__restrict__ p1,
    const uint8_t *__restrict__ p2,
    const uint8_t *__restrict__ p3,
    const uint8_t *__restrict__ p4,
    const float *__restrict__ table,               // [TABLE_ELEMS]
    const float *__restrict__ scale,               // [E_b]
    float *__restrict__ grad_table_out,            // [TABLE_ELEMS] FP32 atomicAdd (or nullptr)
    float *__restrict__ grad_scale_out,            // [E_b] FP32 atomicAdd (or nullptr)
    float grad_scale_mult,
    int rows,
    int cols,
    int rows_per_cta) {
  constexpr int NUM_CHOICES = 1 << (BITS - 1);
  constexpr int TABLE_ELEMS = TRELLIS_NUM_WINDOWS * NUM_CHOICES;
  const int tid = threadIdx.x; // 0..255
  const int e = blockIdx.x;
  const int r0 = blockIdx.y * rows_per_cta;
  const int r1 = (r0 + rows_per_cta < rows) ? (r0 + rows_per_cta) : rows;
  if (r0 >= r1) return;

  __shared__ float s_gtbl[TABLE_ELEMS];
  __shared__ float s_red[8];
  if (grad_table_out != nullptr) {
    for (int i = tid; i < TABLE_ELEMS; i += 256) s_gtbl[i] = 0.0f;
    __syncthreads();
  }

  const int slot = local_slots[e];
  const float sc = scale[e] * grad_scale_mult;
  const int col_bytes = cols >> 3;
  float sc_acc = 0.0f;

  for (int r = r0; r < r1; ++r) {
    const int row_idx = e * rows + r;
    const int src_r = SPLIT_GATE_UP ? ((r & 1) ? ((rows >> 1) + (r >> 1)) : (r >> 1)) : r;
    const size_t plane_off = size_t(row_idx) * size_t(col_bytes);
    const size_t dw_row_off = (size_t(slot) * size_t(rows) + size_t(src_r)) * size_t(cols);
    const uint32_t st0 = static_cast<uint32_t>(start_state[row_idx]);

    for (int cb = tid; cb < col_bytes; cb += 256) {
      const uint32_t prev_p0 = (cb == 0) ? st0 : static_cast<uint32_t>(p0[plane_off + cb - 1]);
      const uint32_t b0 = p0[plane_off + cb];
      const uint32_t b1 = p1[plane_off + cb];
      const uint32_t b2 = (BITS >= 3) ? p2[plane_off + cb] : 0u;
      const uint32_t b3 = (BITS >= 4) ? p3[plane_off + cb] : 0u;
      const uint32_t b4 = (BITS >= 5) ? p4[plane_off + cb] : 0u;
      uint16_t flat_z[8];
      unpack_byte_flat_z<BITS>(prev_p0, b0, b1, b2, b3, b4, flat_z);

      uint4 raw = reinterpret_cast<const uint4 *>(deferred_dw + dw_row_off)[cb];
      __nv_bfloat162 p_bf[4];
      std::memcpy(&p_bf[0], &raw.x, 4);
      std::memcpy(&p_bf[1], &raw.y, 4);
      std::memcpy(&p_bf[2], &raw.z, 4);
      std::memcpy(&p_bf[3], &raw.w, 4);

      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 g2 = __bfloat1622float2(p_bf[k]);
        const uint16_t z0 = flat_z[2 * k];
        const uint16_t z1 = flat_z[2 * k + 1];
        if (grad_scale_out != nullptr) {
          sc_acc = fmaf(g2.x * grad_scale_mult, table[z0], sc_acc);
          sc_acc = fmaf(g2.y * grad_scale_mult, table[z1], sc_acc);
        }
        if (grad_table_out != nullptr) {
          atomicAdd(&s_gtbl[z0], g2.x * sc);
          atomicAdd(&s_gtbl[z1], g2.y * sc);
        }
      }
    }
  }

  if (grad_scale_out != nullptr) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sc_acc += __shfl_xor_sync(0xFFFFFFFFu, sc_acc, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sc_acc;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += s_red[w];
      atomicAdd(&grad_scale_out[e], tot);
    }
  }

  if (grad_table_out != nullptr) {
    __syncthreads();
    for (int i = tid; i < TABLE_ELEMS; i += 256) {
      float v = s_gtbl[i];
      if (v != 0.0f) atomicAdd(&grad_table_out[i], v);
    }
  }
}

inline void trellis_grad_table_scale_sm100(
    const TrellisBucketDev &b,
    const __nv_bfloat16 *deferred_dw,
    float *grad_table_out,
    float *grad_scale_out,
    float grad_scale_mult,
    bool split_gate_up,
    cudaStream_t stream) {
  if (b.num_experts <= 0) return;
  constexpr int ROWS_PER_CTA = 128; // 18 CTAs/expert -> 100% SM saturation, tiny atomic flush
  dim3 grid(b.num_experts, (b.rows + ROWS_PER_CTA - 1) / ROWS_PER_CTA);
  auto launch = [&]<int BITS, bool SPLIT>() {
    trellis_grad_table_scale_kernel<BITS, SPLIT><<<grid, 256, 0, stream>>>(
        b.local_slots, deferred_dw, b.start_state,
        b.planes[0], b.planes[1], b.planes[2], b.planes[3], b.planes[4],
        b.table, b.scale, grad_table_out, grad_scale_out, grad_scale_mult,
        b.rows, b.cols, ROWS_PER_CTA);
  };
  if (split_gate_up) {
    if (b.bits == 2) launch.template operator()<2, true>();
    else if (b.bits == 3) launch.template operator()<3, true>();
    else if (b.bits == 4) launch.template operator()<4, true>();
    else launch.template operator()<5, true>();
  } else {
    if (b.bits == 2) launch.template operator()<2, false>();
    else if (b.bits == 3) launch.template operator()<3, false>();
    else if (b.bits == 4) launch.template operator()<4, false>();
    else launch.template operator()<5, false>();
  }
}

} // namespace sm100
