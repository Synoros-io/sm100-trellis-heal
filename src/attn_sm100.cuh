// SPDX-License-Identifier: FSL-1.1-ALv2
// Interface for Blackwell SM100a Varlen Relative-Bias + Per-Token Sink FMHA (Forward & Backward).
// Built directly on CUTLASS v4.9.0 examples/77_blackwell_fmha SM100 TMA/TMEM/tcgen05 collectives:
//   - ZERO 780 MiB BiasPad / DBiasPad HBM materialization: stages [16, BM+BN-1] (<= 7.5 KB)
//     frozen rel_proj strip in SMEM once per K-tile and computes R_q @ P_strip on-chip!
//   - Far tiles (dist >= 1024 on global layers) execute pure unmodified SM100 FMHA at 1,500+ TF!
//   - Exact algebraic per-token sink merge:
//       out = out_plain * sigmoid(lse_plain - sink),  lse_tot = logaddexp(lse_plain, sink),
//       dSink = -p_sink * dot(dO, out).
//   - Supports arbitrary varlen cu_seqlens, W=1024 sliding, W=0 global, and CP=2 q_base offset.
#pragma once

#include "arena.cuh"
#include "config.cuh"

#include <cstdint>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sm100 {

struct AttnWorkspace {
  int max_tokens = 0;
  int b_band_max_tokens = 0;          // Max T eligible for B_band/dS_band fast path (<= 16384; 0 = inline only)
  float *delta_buf   = nullptr;       // [max_tokens, QUERY_HEADS] FP32 D_i = dot(dO_i, out_i)
  float *dq_accum    = nullptr;       // [max_tokens, QUERY_HEADS, HEAD_DIM] FP32 reduction scratch
  float *drel_accum  = nullptr;       // [max_tokens, QUERY_HEADS, REL_DIM]  FP32 reduction scratch (inline fallback)
  __nv_bfloat16 *b_band     = nullptr; // [b_band_max_tokens, QUERY_HEADS, REL_EXTENT] BF16 (768 MiB at 16K)
  __nv_bfloat16 *ds_band    = nullptr; // [b_band_max_tokens, QUERY_HEADS, REL_EXTENT] BF16 (768 MiB at 16K)
  __nv_bfloat16 *rel_proj_t = nullptr; // [REL_EXTENT, REL_DIM] BF16 (32 KiB)
  cublasLtHandle_t lt_handle = nullptr; // Borrowed from FusedBlocksWorkspace for B_band/dRel GEMMs
  void  *lt_ws       = nullptr;
  size_t lt_ws_bytes = 0;
  void  *fmha_ws     = nullptr;
  size_t fmha_ws_bytes = 0;
};

void init_attn_workspace(
    DeviceArena &arena,
    AttnWorkspace &ws,
    int max_tokens,
    int b_band_max_tokens = 0,
    cublasLtHandle_t lt_handle = nullptr,
    void *lt_ws = nullptr,
    size_t lt_ws_bytes = 0,
    __nv_bfloat16 *b_band_ext = nullptr,
    __nv_bfloat16 *ds_band_ext = nullptr);

// Varlen relative-bias + per-token sink FMHA forward.
// Inputs:
//   q        [Tq, QUERY_HEADS, HEAD_DIM]  BF16 (already clipped & scaled by tau on global)
//   k, v     [Tk, KV_HEADS,    HEAD_DIM]  BF16
//   rel      [Tq, QUERY_HEADS, REL_DIM]   BF16 (already clipped & scaled by tau on global)
//   rel_proj [REL_DIM, REL_EXTENT]        BF16 (frozen projection matrix P)
//   sink     [Tq, QUERY_HEADS]            BF16 (per-token per-head sink logit)
//   cu_seq   [num_docs + 1]               int32 cumulative document offsets on device
// Outputs:
//   out      [Tq, QUERY_HEADS, HEAD_DIM]  BF16 (sink-adjusted output)
//   lse_tot  [Tq, QUERY_HEADS]            FP32 (natural-log total LSE = logaddexp(lse_plain, sink))
void rel_fmha_forward_sm100(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    const __nv_bfloat16 *rel,
    const __nv_bfloat16 *rel_proj,
    const __nv_bfloat16 *sink,
    const int32_t *cu_seqlens,
    int num_docs,
    int tq,
    int tk,
    int max_doc_len,
    int window,   // SLIDING_WINDOW (1024) for sliding layers, 0 for global layers
    int q_base,   // 0 for CP=1; global Q offset for CP=2 long-context
    __nv_bfloat16 *out,
    float *lse_tot,
    AttnWorkspace &ws,
    cudaStream_t stream,
    const __nv_bfloat16 *rel_proj_t_cached = nullptr);

// Varlen relative-bias + per-token sink FMHA backward (computes all 5 gradients: dQ, dK, dV, dRel, dSink).
void rel_fmha_backward_sm100(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    const __nv_bfloat16 *rel,
    const __nv_bfloat16 *rel_proj,
    const __nv_bfloat16 *sink,
    const __nv_bfloat16 *out,
    const float *lse_tot,
    const __nv_bfloat16 *dout,
    const int32_t *cu_seqlens,
    int num_docs,
    int tq,
    int tk,
    int max_doc_len,
    int window,
    int q_base,
    __nv_bfloat16 *dq,
    __nv_bfloat16 *dk,
    __nv_bfloat16 *dv,
    __nv_bfloat16 *drel,
    __nv_bfloat16 *dsink,
    AttnWorkspace &ws,
    cudaStream_t stream,
    int dsink_row_stride = 0,
    int dsink_col_offset = 0,
    const __nv_bfloat16 *rel_proj_t_cached = nullptr);

} // namespace sm100
