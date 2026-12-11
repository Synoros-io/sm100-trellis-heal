// SPDX-License-Identifier: FSL-1.1-ALv2
// Interface for Fused Non-MoE/Non-Attention Block Kernels & 200K Distill Head (SM100a):
//   - Fused DepthMix (S <= 12) fwd/bwd
//   - Fused MessageGate + RMSNorm fwd/bwd (reconstructs normalized rows on-the-fly, ZERO 13.5 GiB `both`!)
//   - Fused PostQKV (short_conv/dynamic_conv + l2_clip + rms_norm + global log_scale + TQ-KV STE)
//   - Fused PostAttn (sigmoid_gate * attn_out -> W_o -> attn_sconv + residual)
//   - Fused 200K Distill Head (cuBLASLt FP8 lm_head + 1-pass 30*tanh(x/30) KL/CE + analytical d_logits)
#pragma once

#include "arena.cuh"
#include "config.cuh"

#include <cublasLt.h>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace sm100 {

struct FusedBlocksWorkspace {
  cublasLtHandle_t lt_handle = nullptr;
  void  *lt_ws = nullptr;
  size_t lt_ws_bytes = 0;

  // Scratch for MessageGate low-rank GEMMs [T, 64] & [T, 4608]
  __nv_bfloat16 *mg_both_tmp = nullptr; // [max_t, 2 * HIDDEN_SIZE] transient only (NEVER saved!)
  __nv_bfloat16 *mg_lr_tmp   = nullptr; // [max_t, CTRL_GATE_RANK]
  __nv_bfloat16 *mg_fg_tmp   = nullptr; // [max_t, 2 * HIDDEN_SIZE]

  // Scratch for 200K Distill Head [DISTILL_CHUNK, PADDED_VOCAB_SIZE]
  __nv_bfloat16 *s_logits_bf16 = nullptr; // [4096, 200064] (1.53 GiB, overwritten in-place with dlogits!)
  __nv_bfloat16 *t_logits_bf16 = nullptr; // [4096, 200064] (1.53 GiB)
  __nv_fp8_e4m3 *head_x_f8     = nullptr; // [4096, HIDDEN_SIZE]
  float         *head_x_sc     = nullptr; // [4096]
  __nv_fp8_e4m3 *head_dl_f8    = nullptr; // [4096, PADDED_VOCAB_SIZE]
  float         *head_dl_sc    = nullptr; // [4096]
  float         *loss_accum    = nullptr; // [4] = {kl_sum, ce_sum, weight_sum, top1_sum}
};

void init_fused_blocks_workspace(DeviceArena &arena, FusedBlocksWorkspace &ws, int max_t);
void destroy_fused_blocks_workspace(FusedBlocksWorkspace &ws);

// ---- 1. Fused DepthMix (S <= 12 sources, Q queries in {1, 3, 4}) ---------------------------
void depth_mix_fwd_sm100(
    const float *queries,                 // [Q, HIDDEN_SIZE] FP32
    const __nv_bfloat16 *const *sources,  // host array of S device pointers [T, HIDDEN_SIZE] BF16
    int num_sources,
    int num_queries,
    int t,
    __nv_bfloat16 *out,                   // [Q, T, HIDDEN_SIZE] BF16
    float *saved_weights,                 // [T, Q, save_stride] FP32 (for bwd, or nullptr)
    float *saved_inv_rms,                 // [T, save_stride] FP32 (for bwd, or nullptr)
    cudaStream_t stream,
    int save_stride = MAX_DEPTH_SOURCES);

// Fused DepthMix + trailing RMSNorm (non-message visits): eliminates intermediate mx HBM traffic!
void depth_mix_rms_fwd_sm100(
    const float *queries,                 // [Q, HIDDEN_SIZE] FP32 (Q in {1, 3})
    const __nv_bfloat16 *const *sources,  // S device pointers [T, HIDDEN_SIZE] BF16
    const float *const *norm_weights,     // Q device pointers [HIDDEN_SIZE] FP32
    int num_sources,
    int num_queries,
    int t,
    __nv_bfloat16 *const *outs,           // Q device pointers [T, HIDDEN_SIZE] BF16
    float *saved_weights,                 // [T, Q, save_stride] FP32 (or nullptr)
    float *saved_inv_rms,                 // [T, save_stride] FP32 (or nullptr)
    float *const *saved_rn_ir,            // Q device pointers [T] FP32 (or nullptr)
    cudaStream_t stream,
    int save_stride = MAX_DEPTH_SOURCES);

// Fast zero-reduction DepthMix reconstruction from saved (w, ir) for message-visit backward (0 replays!).
void depth_mix_reconstruct_sm100(
    const __nv_bfloat16 *const *sources,
    const float *saved_weights,
    const float *saved_inv_rms,
    int num_sources,
    int num_queries,
    int t,
    __nv_bfloat16 *out,                   // [Q, T, HIDDEN_SIZE] BF16
    cudaStream_t stream,
    int save_stride = MAX_DEPTH_SOURCES);

void depth_mix_bwd_sm100(
    const float *queries,
    const __nv_bfloat16 *const *sources,
    const float *saved_weights,
    const float *saved_inv_rms,
    const __nv_bfloat16 *dout,            // [Q, T, HIDDEN_SIZE] BF16
    int num_sources,
    int num_queries,
    int t,
    float *dqueries_accum,                // [Q, HIDDEN_SIZE] FP32 atomicAdd
    __nv_bfloat16 *const *dsources_accum, // S device pointers [T, HIDDEN_SIZE] BF16 (accumulated unless overwrite_mask bit s set!)
    cudaStream_t stream,
    int save_stride = MAX_DEPTH_SOURCES,
    uint32_t overwrite_mask = 0);

// Fused reconstruct_mx(saved w, ir) + rms_norm_bwd(exact BF16 rounded dmi) + 1-barrier depth_mix_bwd!
void depth_mix_rms_bwd_sm100(
    const float *queries,
    const __nv_bfloat16 *const *sources,
    const float *const *norm_weights,     // Q device pointers [HIDDEN_SIZE] FP32
    const float *saved_weights,
    const float *saved_inv_rms,
    const float *const *saved_rn_ir,      // Q device pointers [T] FP32
    const __nv_bfloat16 *const *douts,    // Q device pointers [T, HIDDEN_SIZE] BF16
    int num_sources,
    int num_queries,                      // 1 or 3
    int t,
    float *dqueries_accum,
    __nv_bfloat16 *const *dsources_accum,
    cudaStream_t stream,
    int save_stride = MAX_DEPTH_SOURCES,
    uint32_t overwrite_mask = 0);

// ---- 2. Fused RMSNorm (BF16 in -> BF16 out + optional FP8 quant in 1 pass!) ----------------
void rms_norm_fwd_sm100(
    const __nv_bfloat16 *x,
    const float *weight,                  // [HIDDEN_SIZE] FP32 (or nullptr for unweighted)
    int t,
    int dim,
    __nv_bfloat16 *out_bf16,
    float *saved_inv_rms,                 // [t] FP32 or nullptr
    cudaStream_t stream);

void rms_norm_bwd_sm100(
    const __nv_bfloat16 *x,
    const float *weight,
    const float *saved_inv_rms,
    const __nv_bfloat16 *dout,
    int t,
    int dim,
    __nv_bfloat16 *dx,
    cudaStream_t stream);

// ---- 3. Fused MessageGate + RMSNorm (ZERO saved `both` [T, 4608]!) -------------------------
// Computes y = (1 - tanh(lr @ W_f^T)) * x + tanh(lr @ W_g^T) * msg, where
// lr = [rms(x), rms(msg)] @ W_down^T, and optionally applies trailing rms_norm(y, norm_w) in-register!
void message_gate_fwd_sm100(
    const __nv_bfloat16 *x,               // [T, HIDDEN_SIZE]
    const __nv_bfloat16 *msg,             // [T, HIDDEN_SIZE]
    const __nv_bfloat16 *w_down,          // [CTRL_GATE_RANK, 2 * HIDDEN_SIZE]
    const __nv_bfloat16 *w_fg,            // [2 * HIDDEN_SIZE, CTRL_GATE_RANK] stacked [W_forget; W_gain]
    const float *norm_w,                  // [HIDDEN_SIZE] FP32 trailing RMSNorm weight (or nullptr)
    int t,
    __nv_bfloat16 *out_y,                 // [T, HIDDEN_SIZE] (post-norm if norm_w != nullptr)
    __nv_bfloat16 *saved_lr,              // [T, CTRL_GATE_RANK] (for bwd, or nullptr)
    float *saved_inv_rx,                  // [T] FP32 (or nullptr)
    float *saved_inv_rm,                  // [T] FP32 (or nullptr)
    float *saved_inv_ry,                  // [T] FP32 (or nullptr)
    FusedBlocksWorkspace &ws,
    cudaStream_t stream,
    int tile_t = MG_TILE);

void message_gate_bwd_sm100(
    const __nv_bfloat16 *x,
    const __nv_bfloat16 *msg,
    const __nv_bfloat16 *w_down,
    const __nv_bfloat16 *w_fg,
    const float *norm_w,
    const __nv_bfloat16 *saved_lr,
    const float *saved_inv_rx,
    const float *saved_inv_rm,
    const float *saved_inv_ry,
    const __nv_bfloat16 *dout,
    int t,
    __nv_bfloat16 *dx,
    __nv_bfloat16 *dmsg,
    float *dw_down_accum,                 // [CTRL_GATE_RANK, 2 * HIDDEN_SIZE] FP32 accum (or nullptr)
    float *dw_fg_accum,                   // [2 * HIDDEN_SIZE, CTRL_GATE_RANK] FP32 accum (or nullptr)
    FusedBlocksWorkspace &ws,
    cudaStream_t stream,
    int tile_t = MG_TILE);

// ---- 4. Fused Short Conv (4-tap doc-isolated) + Optional L2-Clip / RMSNorm / Residual ------
void short_conv_fwd_sm100(
    const __nv_bfloat16 *x,               // [T, C]
    const float *weight,                  // [C, 4] FP32
    const int32_t *pos_ids,               // [T] doc-local position (resets at 0!)
    const __nv_bfloat16 *residual,        // [T, C] optional add after conv (or nullptr)
    int t,
    int channels,
    __nv_bfloat16 *out,                   // [T, C]
    cudaStream_t stream,
    const uint8_t *valid_mask = nullptr); // optional inline zero-masking of pad rows

void short_conv_bwd_sm100(
    const __nv_bfloat16 *x,
    const float *weight,
    const int32_t *pos_ids,
    const __nv_bfloat16 *dout,
    int t,
    int channels,
    __nv_bfloat16 *dx,
    float *dw_accum,                      // [C, 4] FP32 atomicAdd (or nullptr if frozen)
    cudaStream_t stream,
    __nv_bfloat16 *copy_dy_out = nullptr, // optional inline copy of dout -> bwd_dres (0 extra D2D!)
    int dx_row_stride = 0,                // optional strided direct write into tmp_qkvrsg (0 = contiguous!)
    int dx_col_offset = 0);

// Fused sliding K ShortConv + L2-Clip (and V ShortConv + RMSNorm) in 1 register pass (-160 GB/step!)
void short_conv_k_l2clip_fwd_sm100(
    const __nv_bfloat16 *k_raw,           // [T, KV_PROJ_DIM]
    const float *weight,                  // [KV_PROJ_DIM, 4] FP32
    const int32_t *pos_ids,               // [T]
    int t,
    __nv_bfloat16 *k_clipped_out,         // [T, KV_PROJ_DIM]
    __nv_bfloat16 *k_conv_save,           // optional [T, KV_PROJ_DIM] (for bwd) or nullptr
    cudaStream_t stream);

void short_conv_v_rmsnorm_fwd_sm100(
    const __nv_bfloat16 *v_raw,           // [T, KV_PROJ_DIM]
    const float *weight,                  // [KV_PROJ_DIM, 4] FP32
    const int32_t *pos_ids,               // [T]
    int t,
    __nv_bfloat16 *v_norm_out,            // [T, KV_PROJ_DIM]
    __nv_bfloat16 *v_conv_save,           // optional [T, KV_PROJ_DIM] (for bwd) or nullptr
    float *v_ir_save,                     // optional [T * KV_HEADS] (for bwd) or nullptr
    cudaStream_t stream);

// ---- 4B. Fused Dynamic Convolution (Global layers 5,11,17,23: 4-tap static + per-token dyn) -
void dynamic_conv_fwd_sm100(
    const __nv_bfloat16 *x,               // [T, KV_PROJ_DIM] (1024 = 8 heads x 128)
    const __nv_bfloat16 *dyn_w,           // [T, KV_HEADS * 4] from tap_in @ weight_proj^T
    const float *static_w,                // [KV_HEADS, HEAD_DIM, 4] FP32 (transposed from [4, 1024])
    const int32_t *pos_ids,               // [T] doc-local position
    int t,
    __nv_bfloat16 *out,                   // [T, KV_PROJ_DIM]
    cudaStream_t stream);

void dynamic_conv_bwd_sm100(
    const __nv_bfloat16 *x,
    const __nv_bfloat16 *dyn_w,
    const float *static_w,
    const int32_t *pos_ids,
    const __nv_bfloat16 *dout,
    int t,
    __nv_bfloat16 *dx,
    __nv_bfloat16 *ddyn_w,                // [T, KV_HEADS * 4]
    float *dstatic_w_accum,               // [KV_HEADS, HEAD_DIM, 4] FP32 atomicAdd (or nullptr)
    cudaStream_t stream);

// ---- 4C. Fused TurboQuant KV STE (128-wide RHT + exact Gaussian Lloyd-Max K4/V3, pk8) ------
// In-place forward quantization of K or V [T, KV_HEADS, 128] BF16 with identity backward STE!
void turboquant_kv_ste_fwd_sm100(
    __nv_bfloat16 *kv,                    // [T, KV_HEADS, HEAD_DIM] in-place BF16
    const float *rht_signs,               // [HEAD_DIM] +/-1.0f persisted per-layer sign vector
    const int32_t *pos_ids,               // [T] doc-local position (skip if pos < prefix_keep)
    int t,
    int bits,                             // 3 (V3) or 4 (K4); 0 = no-op
    int prefix_keep,                      // 8 for glob8_k4_v3_pk8
    cudaStream_t stream);

// ---- 5. Fused L2-Clip (Q / K / Rel heads) + Global Log-Scaling -----------------------------
void l2_clip_heads_fwd_sm100(
    const __nv_bfloat16 *x,               // [T, H, D]
    const float *scale_param,             // [heads, head_dim] optional per-head scale before clip (or nullptr)
    const int32_t *pos_ids,               // [T] non-null only for global log_scaling tau(pos)
    float threshold,
    int t,
    int heads,
    int head_dim,
    __nv_bfloat16 *out,                   // [T, H, D]
    cudaStream_t stream);

void l2_clip_heads_bwd_sm100(
    const __nv_bfloat16 *x,
    const float *scale_param,
    const int32_t *pos_ids,
    const __nv_bfloat16 *dout,
    float threshold,
    int t,
    int heads,
    int head_dim,
    __nv_bfloat16 *dx,
    cudaStream_t stream,
    int dx_row_stride = 0,
    int dx_col_offset = 0);

// ---- 6. Fused Sigmoid-Gate Multiply (attn_out * sigmoid(gate)) -----------------------------
void sigmoid_gate_mul_fwd_sm100(
    const __nv_bfloat16 *attn_out,        // [T, Q_PROJ_DIM]
    const __nv_bfloat16 *gate_pre,        // [T, Q_PROJ_DIM]
    int t,
    int dim,
    __nv_bfloat16 *out,
    cudaStream_t stream);

void sigmoid_gate_mul_bwd_sm100(
    const __nv_bfloat16 *attn_out,
    const __nv_bfloat16 *gate_pre,
    const __nv_bfloat16 *dout,
    int t,
    int dim,
    __nv_bfloat16 *d_attn_out,
    __nv_bfloat16 *d_gate_pre,
    cudaStream_t stream,
    int dg_row_stride = 0,
    int dg_col_offset = 0);

// ---- 7. Fused 200K Distill Head (cuBLASLt FP8 lm_head + 1-pass softcap KL/CE + d_hidden) ---
// Computes forward loss AND exact analytical grad_s_hidden in chunk=4096 streaming passes
// (overwriting s_logits_bf16 in place with dlogits, zero saved logits!).
void distill_head_fwd_bwd_sm100(
    const __nv_bfloat16 *s_hidden,        // [T, HIDDEN_SIZE]
    const __nv_bfloat16 *t_hidden,        // [T, HIDDEN_SIZE] (nullptr on pure-CE windows!)
    const __nv_fp8_e4m3 *s_unembed_f8,    // [PADDED_VOCAB_SIZE, HIDDEN_SIZE]
    const __nv_fp8_e4m3 *s_unembed_t_f8,  // [HIDDEN_SIZE, PADDED_VOCAB_SIZE] (pre-transposed for fast FP8 d_hidden)
    float s_unembed_sc,
    const __nv_fp8_e4m3 *t_unembed_f8,    // [PADDED_VOCAB_SIZE, HIDDEN_SIZE]
    float t_unembed_sc,
    const int32_t *labels,                // [T] (-100 ignored)
    const uint8_t *kind_role,             // [T]
    int t,
    float alpha_kl,                       // 1.0 for KD, 0.0 for pure-CE Identity Charter v2
    float inv_denom,                      // 1 / global_valid_tokens
    bool need_grad,
    __nv_bfloat16 *ds_hidden_out,         // [T, HIDDEN_SIZE] (written if need_grad)
    FusedBlocksWorkspace &ws,
    cudaStream_t stream);

// ---- 8. cuBLASLt Dense Linear Wrappers (BF16 NT / NN) --------------------------------------
void cublaslt_bf16_gemm(
    cublasLtHandle_t handle,
    void *ws,
    size_t ws_bytes,
    const __nv_bfloat16 *a, // [M, K] row-major
    const __nv_bfloat16 *b, // [N, K] row-major (transposed -> K x N col-major)
    __nv_bfloat16 *c,       // [M, N] row-major
    int m, int n, int k,
    float alpha, float beta,
    cudaStream_t stream);

// Row-major C[M, K] = alpha * A[M, N] @ B[N, K] + beta * C[M, K] (for frozen dense backward dX).
void cublaslt_bf16_gemm_nn(
    cublasLtHandle_t handle,
    void *ws,
    size_t ws_bytes,
    const __nv_bfloat16 *a, // [M, N] row-major
    const __nv_bfloat16 *b, // [N, K] row-major
    __nv_bfloat16 *c,       // [M, K] row-major
    int m, int n, int k,
    float alpha, float beta,
    cudaStream_t stream);

// ---- 9. Stage 2 Helpers (Embed+RMSNorm, HiddenAlign, Train/Eval Distill, Continuous AdamW) -
void embed_lookup_norm_fwd_sm100(
    const __nv_bfloat16 *embed_weight, // [VOCAB_SIZE, HIDDEN_SIZE]
    const float *embed_norm_w,         // [HIDDEN_SIZE] FP32
    const uint32_t *input_ids,         // [T]
    int t,
    __nv_bfloat16 *out_bf16,           // [T, HIDDEN_SIZE]
    cudaStream_t stream);

// Scale-invariant per-token relative MSE across a matched loop tap (matches standalone_train.py:633).
// Accumulates loss into `loss_accum[0]` and adds exact gradient into `ds_hidden` when need_grad=true.
void hidden_align_fwd_bwd_sm100(
    const __nv_bfloat16 *s_tap,        // [T, HIDDEN_SIZE]
    const __nv_bfloat16 *t_tap,        // [T, HIDDEN_SIZE]
    const float *tok_w,                // [T] per-token weight (0 on pad / pure-CE)
    int t,
    float coeff,                       // hidden_align_weight / (global_w_sum * num_taps)
    bool need_grad,
    float *loss_accum_dev,             // [1] FP32 atomicAdd
    __nv_bfloat16 *ds_hidden_accum,    // [T, HIDDEN_SIZE] BF16 in-place add (if need_grad)
    cudaStream_t stream);

// Full QAH training DistillHead supporting per-token weights `tok_w`, `text_w`, `reverse_kl_weight`
// (beta=0.08), and unscaled d_logits with `inv_denom` applied in FP8 GEMM alpha (zero underflow!).
void distill_head_train_sm100(
    const __nv_bfloat16 *s_hidden,
    const __nv_bfloat16 *t_hidden,
    const __nv_fp8_e4m3 *s_unembed_f8,
    const __nv_fp8_e4m3 *s_unembed_t_f8,
    float s_unembed_sc,
    const __nv_fp8_e4m3 *t_unembed_f8,
    float t_unembed_sc,
    const int32_t *labels,
    const float *tok_w,
    const float *text_w,
    int t,
    float reverse_kl_weight,
    float inv_denom,
    bool need_grad,
    bool all_pure_ce,
    __nv_bfloat16 *ds_hidden_out,
    FusedBlocksWorkspace &ws,
    cudaStream_t stream);

// Exact BF16 DistillHead for Step-0 & reload parity evaluation (zero FP8 approximation!).
// Direct softcapped FKL+RKL+CE kernel entrypoint (used by Stage 1 RKL parity verification).
void distill_train_softcap_sm100(
    __nv_bfloat16 *s_logits, const __nv_bfloat16 *t_logits, const int32_t *labels,
    const float *tok_w, const float *text_w, int chunk_rows, float beta_rkl,
    bool need_grad, float *loss_accum, float *dl_amax_out, cudaStream_t stream);

void distill_head_exact_bf16_eval_sm100(
    const __nv_bfloat16 *s_hidden,
    const __nv_bfloat16 *t_hidden,
    const __nv_bfloat16 *s_unembed_bf16, // [PADDED_VOCAB_SIZE, HIDDEN_SIZE]
    const __nv_bfloat16 *t_unembed_bf16, // [PADDED_VOCAB_SIZE, HIDDEN_SIZE]
    const int32_t *labels,
    const float *tok_w,
    int t,
    FusedBlocksWorkspace &ws,
    cudaStream_t stream);

void bf16_add_inplace_sm100(__nv_bfloat16 *dst, const __nv_bfloat16 *src, size_t n, cudaStream_t stream);
void mask_valid_rows_bf16_sm100(__nv_bfloat16 *x, const uint8_t *valid_mask, int t, int dim, cudaStream_t stream);
void f32_add_l2_anchor_grad_sm100(
    float *grad_f32, const float *master_f32, const float *anchor_f32,
    float l2_lambda, size_t n, cudaStream_t stream);
void f32_add_sq_norm_sm100(const float *grad, size_t n, float *sq_norm_accum_dev, cudaStream_t stream);
void adamw_continuous_step_sm100(
    float *master_f32,
    __nv_bfloat16 *bf16_mirror, // optional (may be nullptr)
    const float *grad_f32,
    float *m_f32,
    float *v_f32,
    float *ema_f32,             // optional (may be nullptr; updated if ema_decay > 0)
    const float *anchor_f32,    // optional L2 anchor reference (may be nullptr)
    float l2_anchor_lambda,     // added to grad as lambda * (w - anchor) before clipping scale
    size_t n,
    float lr,
    float beta1,
    float beta2,
    float bc1_inv,
    float bc2_inv,
    float eps,
    float grad_scale,
    float ema_decay,
    cudaStream_t stream);

// Fast vectorized column split/concat for fused BF16 attention projections:
//   - 4-way QRSG [T, 6552] <-> (Q[3072], Rel[384], Sink[24], Gate[3072])
//   - 6-way QKVRSG [T, 8528] <-> (Q[3072], Rel[384], Sink[24], Gate[3072], K[1024], V[1024])
//   - 2-way KV+Dyn [T, 1056] <-> (KV[1024], Dyn[32])
void split_qrsg_cols_sm100(
    const __nv_bfloat16 *qrsg, int t,
    __nv_bfloat16 *q, __nv_bfloat16 *rel, __nv_bfloat16 *sink, __nv_bfloat16 *gate,
    cudaStream_t stream);
void concat_qrsg_cols_sm100(
    const __nv_bfloat16 *q, const __nv_bfloat16 *rel, const __nv_bfloat16 *sink, const __nv_bfloat16 *gate,
    int t, __nv_bfloat16 *qrsg, cudaStream_t stream);
void split_qkvrsg_cols_sm100(
    const __nv_bfloat16 *qkvrsg, int t,
    __nv_bfloat16 *q, __nv_bfloat16 *rel, __nv_bfloat16 *sink, __nv_bfloat16 *gate,
    __nv_bfloat16 *k, __nv_bfloat16 *v, cudaStream_t stream);
void concat_qkvrsg_cols_sm100(
    const __nv_bfloat16 *q, const __nv_bfloat16 *rel, const __nv_bfloat16 *sink, const __nv_bfloat16 *gate,
    const __nv_bfloat16 *k, const __nv_bfloat16 *v, int t, __nv_bfloat16 *qkvrsg, cudaStream_t stream);
void split_kv_dyn_cols_sm100(
    const __nv_bfloat16 *kv_all, int t, __nv_bfloat16 *kv, __nv_bfloat16 *dyn, cudaStream_t stream);
void concat_kv_dyn_cols_sm100(
    const __nv_bfloat16 *kv, const __nv_bfloat16 *dyn, int t, __nv_bfloat16 *kv_all, cudaStream_t stream);

// Fused split_qkvrsg/qrsg + optional raw save + exact L2-Clip(Q, Rel) in 1 pass (kills 2 launches + 350 GB!).
void split_qrsg_l2clip_fwd_sm100(
    const __nv_bfloat16 *qrsg,
    const float *q_scale, const float *rel_scale, const int32_t *abs_pos,
    int t,
    __nv_bfloat16 *q_clipped, __nv_bfloat16 *rel_clipped,
    __nv_bfloat16 *q_raw_save, __nv_bfloat16 *rel_raw_save, // optional (nullptr in teacher/no-save!)
    __nv_bfloat16 *sink, __nv_bfloat16 *gate,
    cudaStream_t stream);
void split_qkvrsg_l2clip_fwd_sm100(
    const __nv_bfloat16 *qkvrsg,
    const float *q_scale, const float *rel_scale, const int32_t *abs_pos,
    int t,
    __nv_bfloat16 *q_clipped, __nv_bfloat16 *rel_clipped,
    __nv_bfloat16 *q_raw_save, __nv_bfloat16 *rel_raw_save,
    __nv_bfloat16 *sink, __nv_bfloat16 *gate,
    __nv_bfloat16 *k_raw, __nv_bfloat16 *v_raw,
    cudaStream_t stream);

// Pre-registers dynamic-SMEM attributes on the active device during init_rank() before any P2P!
void preinit_fused_block_attrs();

} // namespace sm100
