// SPDX-License-Identifier: FSL-1.1-ALv2
// Interface for CUTLASS v4.9.0 SM100a (cta_group::2) Grouped MoE Engine:
//   - Device-only zero-sync EP=2 router (builds CUTLASS device ProblemShape + ptr arrays on GPU)
//   - Native Teacher 2-SM NVFP4 (L0..L19) & MXFP8 (L20..L23) with exact FP32 outer*factor epilogue
//   - Student 2-SM FP8 (NT fwd, NN dX sharing one weight bank, TN dW in-place into _deferred_dw)
//   - Direct NVLink-5 P2P 2-half overlapped EP all-gather & reduce-scatter (zero NCCL overhead)
#pragma once

#include "arena.cuh"
#include "config.cuh"

#include <cstdint>
#include <memory>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace sm100 {

// Pre-allocated device workspace for MoE routing + CUTLASS 2-SM grouped GEMM arguments.
// Allocated ONCE inside DeviceArena at engine init; ZERO per-step allocations or host syncs.
struct MoeWorkspace {
  int max_tokens_all = 0; // T_all = EP_SIZE * T_local (e.g. 32768 for 16K/rank, 131072 for 64K teacher)
  int max_routed     = 0; // max_tokens_all * TOP_K

  // Router outputs (all device-resident, zero .item() sync!)
  float    *router_logits = nullptr; // [max_tokens_all, NUM_EXPERTS] FP32
  int32_t  *topk_idx      = nullptr; // [max_tokens_all, TOP_K]
  float    *topk_weights  = nullptr; // [max_tokens_all, TOP_K]
  int32_t  *expert_counts = nullptr; // [LOCAL_EXPERTS] true per-expert routed counts
  int32_t  *expert_offs   = nullptr; // [LOCAL_EXPERTS + 1] exclusive prefix sum
  int32_t  *perm          = nullptr; // [max_routed] stable sorted token*TOP_K + slot indices
  int32_t  *inv_perm      = nullptr; // [max_tokens_all, TOP_K] -> sorted row or -1 if remote
  int32_t  *chunk_offs    = nullptr; // [max_chunks, LOCAL_EXPERTS] per-chunk stable scatter bases
  int       max_chunks    = 0;

  // Device-side CUTLASS grouped GEMM descriptor arrays (built by 1 tiny kernel after routing!)
  void *problem_shapes_gu = nullptr; // [LOCAL_EXPERTS] GroupProblemShape<M, 2304, 2304>
  void *problem_shapes_dn = nullptr; // [LOCAL_EXPERTS] GroupProblemShape<M, 2304, 1152>
  void *problem_shapes_dx_dn = nullptr; // [LOCAL_EXPERTS] <M, 1152, 2304>
  void *problem_shapes_dx_gu = nullptr; // [LOCAL_EXPERTS] <M, 2304, 2304>
  void *problem_shapes_dw_dn = nullptr; // [LOCAL_EXPERTS] <2304, 1152, M>
  void *problem_shapes_dw_gu = nullptr; // [LOCAL_EXPERTS] <2304, 2304, M>

  void **ptr_a  = nullptr; // [LOCAL_EXPERTS]
  void **ptr_b  = nullptr; // [LOCAL_EXPERTS]
  void **ptr_c  = nullptr; // [LOCAL_EXPERTS]
  void **ptr_d  = nullptr; // [LOCAL_EXPERTS]
  void **ptr_sfa = nullptr; // [LOCAL_EXPERTS]
  void **ptr_sfb = nullptr; // [LOCAL_EXPERTS]
  void *stride_a = nullptr; // [LOCAL_EXPERTS]
  void *stride_b = nullptr; // [LOCAL_EXPERTS]
  void *stride_c = nullptr; // [LOCAL_EXPERTS]
  void *stride_d = nullptr; // [LOCAL_EXPERTS]
  void *layout_sfa = nullptr; // [LOCAL_EXPERTS]
  void *layout_sfb = nullptr; // [LOCAL_EXPERTS]
  const float **alpha_ptrs = nullptr; // [LOCAL_EXPERTS]
  float *expert_alpha_buf  = nullptr; // [LOCAL_EXPERTS]

  // Transient routed activation scratch (reused across every visit, never saved across visits)
  __nv_fp8_e4m3 *x_sorted_f8   = nullptr; // [max_routed, HIDDEN_SIZE]
  float         *x_sorted_sc   = nullptr; // [max_routed]
  __nv_bfloat16 *gu_tmp_bf16   = nullptr; // [max_routed, EXPERT_GU_OUT]
  __nv_fp8_e4m3 *act_sorted_f8 = nullptr; // [max_routed, EXPERT_INTER]
  float         *act_sorted_sc = nullptr; // [max_routed]
  __nv_bfloat16 *dn_tmp_bf16   = nullptr; // [max_routed, HIDDEN_SIZE]

  // Native NVFP4 / MXFP8 teacher transient quant scratch
  uint8_t       *t_x_codes     = nullptr; // [max_routed, HIDDEN_SIZE/2] or [max_routed, HIDDEN_SIZE]
  uint8_t       *t_x_scales    = nullptr; // CUTLASS 128x4 swizzled scales
  float         *t_x_outer     = nullptr; // [max_routed] FP32 outer row scale
  uint8_t       *t_act_codes   = nullptr; // [max_routed, EXPERT_INTER/2] or [max_routed, EXPERT_INTER]
  uint8_t       *t_act_scales  = nullptr; // CUTLASS 128x4 swizzled scales
  float         *t_act_outer   = nullptr; // [max_routed] FP32 outer row scale

  // One workspace per rank and concurrently executing stream. These arrays never leave HBM.
  std::shared_ptr<struct MoeRouterLt> lt;
  int device_id = 0, sm_count = 0;
  uint8_t *keys_in = nullptr;
  uint8_t *unique_codes = nullptr, *unique_scales = nullptr;
  float *unique_outer = nullptr;
  const float **row_scale_ptrs = nullptr;
  __nv_fp8_e4m3 *dgu_f8 = nullptr;
  __nv_bfloat16 *dgu_bf16 = nullptr; // [max_routed, EXPERT_GU_OUT] 1-pass dual_bwd staging (halves MUFU.TANH!)
  float *expert_scales = nullptr; // four [LOCAL_EXPERTS] vectors: dy, x, act, dgu

  // CUTLASS GEMM workspace (TMA descriptors / split-K / CLC)
  void  *gemm_workspace = nullptr;
  size_t gemm_workspace_bytes = 0;
};

// Native teacher expert bank resident 100% on GPU (zero CPU offload).
struct TeacherExpertBankDev {
  bool is_nvfp4 = true; // true for L0..L19, false (MXFP8) for L20..L23
  // NVFP4: w13_codes [64, 2304, 1152] uint8 (E2M1x2), w13_scales swizzled UE4M3, w13_factor [64] FP32
  // MXFP8: w13_codes [64, 2304, 2304] uint8 (E4M3),   w13_scales swizzled UE8M0, w13_factor nullptr
  uint8_t *w13_codes  = nullptr;
  uint8_t *w13_scales = nullptr; // pre-swizzled ONCE at load time to CUTLASS Sm100 SfAtom layout!
  float   *w13_factor = nullptr; // [LOCAL_EXPERTS] = w13_weight_amax / w13_weight_outer_scale_denominator
  uint8_t *w2_codes   = nullptr;
  uint8_t *w2_scales  = nullptr; // pre-swizzled ONCE at load time to CUTLASS Sm100 SfAtom layout!
  float   *w2_factor  = nullptr; // [LOCAL_EXPERTS] = w2_weight_amax / w2_weight_outer_scale_denominator
  float   *w13_fp8_sc = nullptr; // [LOCAL_EXPERTS] precomputed amax / 448 for FP8 unpacked teacher
  float   *w2_fp8_sc  = nullptr; // [LOCAL_EXPERTS] precomputed amax / 448 for FP8 unpacked teacher
};

// Student FP8 expert bank decoded once per optimizer step from Box-12 Trellis bitplanes.
// Shared across NT forward and NN dX (zero duplicate transposed bank!).
struct StudentExpertBankDev {
  __nv_fp8_e4m3 *w13_f8 = nullptr; // [LOCAL_EXPERTS, EXPERT_GU_OUT, HIDDEN_SIZE]
  float         *w13_sc = nullptr; // [LOCAL_EXPERTS]
  __nv_fp8_e4m3 *w2_f8  = nullptr; // [LOCAL_EXPERTS, HIDDEN_SIZE, EXPERT_INTER]
  float         *w2_sc  = nullptr; // [LOCAL_EXPERTS]
  __nv_bfloat16 *dw13   = nullptr; // [LOCAL_EXPERTS, EXPERT_GU_OUT, HIDDEN_SIZE] _deferred_dw
  __nv_bfloat16 *dw2    = nullptr; // [LOCAL_EXPERTS, HIDDEN_SIZE, EXPERT_INTER]  _deferred_dw
};

// Saved activation handle per student visit for backward (only FP8 gu_save + routing meta!).
struct StudentMoeSaved {
  __nv_fp8_e4m3 *gu_save_f8      = nullptr; // [max_local_rows, EXPERT_GU_OUT]
  float         *gu_save_sc      = nullptr; // [max_local_rows]
  int32_t       *offs            = nullptr; // [LOCAL_EXPERTS + 1]
  int32_t       *perm            = nullptr; // [max_local_rows]
  int32_t       *inv_perm        = nullptr; // [T_all, TOP_K]
  float         *rw              = nullptr; // [T_all, TOP_K]
  float         *act_expert_amax = nullptr; // [LOCAL_EXPERTS] optional pre-measured per-expert act amax (-604 MB/visit bwd!)
};

// Initialize MoeWorkspace inside DeviceArena (called ONCE at startup).
void init_moe_workspace(DeviceArena &arena, MoeWorkspace &ws, int max_tokens_all);

// Pre-swizzle raw row-major NVFP4/MXFP8 weight scales into CUTLASS SM100 SfAtom layout ONCE at load.
void swizzle_teacher_weight_scales_sm100(
    const uint8_t *raw_scales,
    uint8_t *swizzled_scales,
    int num_experts,
    int n_rows,
    int k_cols,
    bool is_nvfp4,
    cudaStream_t stream);

// Device-only EP router: sigmoid(x @ W_gate^T) + bias -> top-8 -> unbiased weights * 8.0
// -> local expert filter [e_start, e_end) -> deterministic stable chunked scatter -> expert_offs/perm/inv_perm.
// ZERO host synchronization!
void route_moe_ep_sm100(
    const __nv_bfloat16 *x_all,           // [T_all, HIDDEN_SIZE]
    const __nv_bfloat16 *gate_weight_bf16,// [NUM_EXPERTS, HIDDEN_SIZE] (native checkpoint BF16)
    const float *gate_bias_f32,           // [NUM_EXPERTS]
    int t_all,
    int e_start,
    int e_end,
    MoeWorkspace &ws,
    cudaStream_t stream);

// Split EP=2 overlapped routing helpers:
//   1) route_moe_pick_local_sm100 runs on local [t_local, H] CONCURRENTLY with NVLink-5 AG push (half FLOPs!).
//   2) route_moe_scatter_from_topk_sm100 runs on all-gathered [t_all, TOP_K] topk_idx/topk_weights (~0.035 ms).
void route_moe_pick_local_sm100(
    const __nv_bfloat16 *x_local,
    const __nv_bfloat16 *gate_weight_bf16,
    const float *gate_bias_f32,
    int t_local,
    int32_t *out_topk_idx,
    float *out_topk_weights,
    MoeWorkspace &ws,
    cudaStream_t stream);

void route_moe_scatter_from_topk_sm100(
    const int32_t *topk_idx_all, // [t_all, TOP_K] (may alias ws.topk_idx)
    const float *topk_rw_all,    // [t_all, TOP_K] (may alias ws.topk_weights)
    int t_all,
    int e_start,
    int e_end,
    MoeWorkspace &ws,
    cudaStream_t stream);

// Fast 288-thread 128-bit unique-token BF16 -> FP8 quantizer (used both internally & for FP8 Teacher AG!).
void quant_unique_bf16_to_fp8_sm100(
    const __nv_bfloat16 *x,
    int t,
    __nv_fp8_e4m3 *q_out,
    float *sc_out,
    MoeWorkspace &ws,
    cudaStream_t stream);

// Exact unpack of NVFP4/MXFP8 teacher expert bank -> BF16 (matching round_expert_inputs=False eval).
void unpack_teacher_experts_bf16_sm100(
    const TeacherExpertBankDev &bank,
    __nv_bfloat16 *w13_bf16,
    __nv_bfloat16 *w2_bf16,
    cudaStream_t stream);

// Compute exact per-expert FP8 E4M3 weight scales (amax / 448) ONCE at init for FP8 unpacked teacher.
void compute_teacher_fp8_scales_sm100(
    const TeacherExpertBankDev &bank,
    float *w13_fp8_sc,
    float *w2_fp8_sc,
    cudaStream_t stream);

// Streaming unpack of NVFP4/MXFP8 teacher expert bank -> per-expert FP8 (uses precomputed w13_fp8_sc/w2_fp8_sc).
void unpack_teacher_experts_fp8_sm100(
    const TeacherExpertBankDev &bank,
    __nv_fp8_e4m3 *w13_f8,
    __nv_fp8_e4m3 *w2_f8,
    cudaStream_t stream);

// Native Teacher MoE forward (L0..L19 NVFP4 Four-Over-Six or L20..L23 MXFP8, CUTLASS 2-SM).
// Matches reference/model.py:experts(round_expert_inputs=True) exact math:
//   - Pre-expansion unique-token Four-Over-Six NVFP4 (or MXFP8) quantize
//   - 2-SM W13 GEMM with FP32 (outer * factor) before BF16
//   - Fused SoftcappedSwiGLU(4, 25) * route_weight -> BF16 -> Four-Over-Six / MXFP8 quant + swizzle
//   - 2-SM W2 GEMM with FP32 (outer * factor) before BF16 -> unweighted combine scatter-add
void teacher_moe_native_forward_sm100(
    const __nv_bfloat16 *x_all,
    const TeacherExpertBankDev &bank,
    int t_all,
    MoeWorkspace &ws,
    __nv_bfloat16 *y_all_local_contrib, // [T_all, HIDDEN_SIZE]
    cudaStream_t stream);

// Exact BF16 Box-12 student MoE forward for Step-0 & reload parity evaluation (zero FP8 error).
// Expects `w13_bf16 [LOCAL_EXPERTS, EXPERT_GU_OUT, HIDDEN_SIZE]` (split gate/up) and
// `w2_bf16 [LOCAL_EXPERTS, HIDDEN_SIZE, EXPERT_INTER]` freshly decoded via decode_trellis_bucket_bf16.
void student_moe_bf16_eval_forward_sm100(
    const __nv_bfloat16 *x_all,
    const __nv_bfloat16 *w13_bf16,
    const __nv_bfloat16 *w2_bf16,
    int t_all,
    MoeWorkspace &ws,
    void *lt_handle_ptr,
    void *lt_ws,
    size_t lt_ws_bytes,
    __nv_bfloat16 *y_all_local_contrib,
    cudaStream_t stream);

// Student MoE FP8 forward (CUTLASS 2-SM NT grouped GEMMs + fused SwiGLU+FP8+gu_save + combine).
// When `x_prequant_f8 != nullptr && x_prequant_sc != nullptr`, skips `quant_unique` (e.g. FP8 Teacher AG!).
void student_moe_fp8_forward_sm100(
    const __nv_bfloat16 *x_all,
    const StudentExpertBankDev &bank,
    int t_all,
    MoeWorkspace &ws,
    StudentMoeSaved *saved, // nullptr in eval/no_grad mode
    __nv_bfloat16 *y_all_local_contrib,
    cudaStream_t stream,
    const __nv_fp8_e4m3 *x_prequant_f8 = nullptr,
    const float *x_prequant_sc = nullptr);

// Student MoE FP8 backward (CUTLASS 2-SM NN dX + TN dW in-place accumulate into _deferred_dw).
// Runs dx_gu + combine(dX) BEFORE dw_dn + dw_gu and optionally records `dx_ready_ev` right after
// combine(dX) so the caller can overlap ep_reduce_scatter_bf16 on p2p_stream with dw_dn + dw_gu!
void student_moe_fp8_backward_sm100(
    const __nv_bfloat16 *dy_all,
    const __nv_bfloat16 *x_all,
    const StudentExpertBankDev &bank,
    const StudentMoeSaved &saved,
    int t_all,
    bool accum_dw, // false on first visit/microbatch (beta=0), true thereafter (beta=1)
    MoeWorkspace &ws,
    __nv_bfloat16 *dx_all_local_contrib,
    cudaStream_t stream,
    cudaEvent_t dx_ready_ev = nullptr);

} // namespace sm100
