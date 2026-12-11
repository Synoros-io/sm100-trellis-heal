// SPDX-License-Identifier: FSL-1.1-ALv2
// Stage 2 Full 2x B200 Single-Process Direct NVLink-5 P2P Training & Evaluation Engine.
// Zero PyTorch, zero CPU offload, zero NCCL ProcessGroup:
//   - One C++ process spawns 2 worker threads (rank 0 -> GPU 0, rank 1 -> GPU 1) sharing
//     direct NVLink-5 PeerP2P memory windows and GPU-side release/acquire signals.
//   - Resident on each B200 (183.36 GiB HBM3e):
//       * Native Teacher experts (L0..19 NVFP4, L20..23 MXFP8, 7.30 GiB) + T3 wo_ud (L6..23)
//       * Student Box-12 Trellis bitplanes (4.40 GiB) + single shared FP8 bank (11.39 GiB)
//         + BF16 _deferred_dw (22.78 GiB) + GPU blockwise int16 AdamW (46.27 GiB)
//       * Dense BF16 attention projections (fused _w_qkvrsg / _w_qrsg / _w_k_all / _w_v_all)
//         + frozen embed & FP8/BF16 unembed (~4.5 GiB)
//       * Saved 48-visit activations without `both [T,4608]` or `BiasPad` (~50 GiB at T=16K)
//   - Supports Phase 1 (16K, 4x16K=64K packed teacher, EP=2), Phase 2A/2B/2 (256K/512K/1M CP=2),
//     Phase 3 (frozen-code EMA), exact Step-0 KL gate, 152/152 SHA-256 Box-12 export, and reload.
#pragma once

#include "arena.cuh"
#include "attn_sm100.cuh"
#include "config.cuh"
#include "fused_blocks.cuh"
#include "moe_sm100.cuh"
#include "pack_loader.hpp"
#include "safetensors.hpp"
#include "sculptor.hpp"
#include "trellis_sm100.cuh"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace sm100 {

enum class RunMode {
  Evaluate,   // Exact BF16 student eval (Step-0 & reload parity gate)
  TrainPhase1,// 16K sequence, train codes + scales + tables + controllers + sconv + queries, resnap
  TrainLong,  // 256K / 512K / 1M CP=2, frozen codes (--no-train-codes), replay every 4
  TrainPhase3 // 16K frozen-code continuous EMA + raw-vs-EMA selection
};

struct TrainConfig {
  RunMode mode = RunMode::TrainPhase1;

  // Input/output paths (always passed via CLI or env, zero hardcoded workstation paths)
  std::string model_dir;        // Inkling-2-Mini directory (contains model-00001-of-00001.safetensors)
  std::string fit_dir;          // Initial Box-12 export dir (e.g. export_v945_refit_v2)
  std::string dense_file;       // dense.fit-attn-b5c-out-b5c.safetensors (optional override)
  std::string t3_basis_st;      // teacher_sculptor_basis_L6_L23.safetensors
  std::string t3_basis_pt;      // optional .pt path for raw SHA-256 verification
  std::string train_pack_list;  // comma-separated pack specs (path[:repeat[:alpha_kl[:...]]])
  std::string eval_pack_dir;    // primary held-out eval pack (e.g. public_held1_raw_64k)
  std::string eval_replies_dir; // secondary assistant-only eval pack
  std::string output_dir;       // output checkpoint / export directory

  // Sequence, microbatch & schedule
  int seq_len           = P1_SEQ_LEN;   // 16384 for P1/P3; 262144/524288/1048576 for P2
  int grad_accum        = P1_LOCAL_GA;  // 16 microbatches/step/rank (32 global = 524,288 tok)
  int teacher_pack_mbs  = 1;            // pack=1 (16K/rank -> 32K global): enables B_band fast path on teacher & frees ~9 GiB!
  int start_step        = 0;            // >0: fast-forward curriculum & LR schedule to exact resume step
  int max_steps         = 100;
  int warmup_steps      = 60;
  int eval_every        = 200;
  int save_every        = 120;
  int resnap_every      = 8;
  int ac_stride         = -1;           // -1 = auto (P1: 4 -> 36/48 saved, Long: 1 -> full AC, P3: 0 -> all 48)
  int seed              = 1234;
  bool fix_chat_role_parity = false;    // optional on-the-fly repair of <|message_model|> kind_role parity
  std::string fit_tag   = REFIT_V2_FIT_TAG;
  std::string dense_out_name = "dense.fit-attn-b5c-out-b5c-healed.safetensors";

  // Optimization hyperparameters (exact provenance: heal/standalone_train.py & run_public_t3_qah.sh)
  bool train_codes       = true;
  bool train_scales      = true;
  bool train_tables      = true;
  bool train_controllers = true;
  bool train_sconv       = true;
  bool train_queries     = true;
  bool resnap_use_fisher = true;
  // CDMA (Sun et al., ICLR 2026 arXiv:2511.18903): moderate LR decay preserves late curriculum gains
  // when paired with ascending trace quality + Phase 3 EMA; -1.0f = auto (0.45 P1, 0.30 P3, 0.10 Long).
  float min_lr_ratio     = -1.0f;
  float max_grad_norm    = 1.0f;
  bool  eval_bf16_moe    = true;        // exact BF16 Box-12 + unpacked BF16 teacher during evaluate_pack
  bool  teacher_native_nvfp4 = false;   // false = unpacked FP8 teacher (3x cleaner & faster than 4-bit NVFP4)
  bool  export_bf16_controllers = true; // export controllers as BF16 matching forward mirror (9.4488 GB <= 9.45 GB HIP cap!)
  bool  skip_input_sha_check    = false;// false = verify fit_dir/SHA256SUMS + table_sha256 headers before GPU init
  float lr_2b            = 2.5e-3f;
  float lr_scale         = 1.0e-5f;
  float lr_table         = 1.0e-4f;
  float lr_controllers   = 2.0e-5f;
  float lr_sconv         = 2.0e-5f;
  float lr_queries       = 3.0e-5f;
  float l2_anchor        = 1.0e-4f;
  float proximal_pull    = 0.15f;
  float beta1            = 0.9f;
  float beta2            = 0.95f;
  float adam_eps         = 1.0e-8f;
  float ema_decay        = 0.99f;

  // Distillation & TurboQuant KV STE
  float reverse_kl_weight   = 0.08f;
  float hidden_align_weight = 0.05f;
  int   kv_k_bits           = 4;       // 0 = BF16 bypass, 4 = glob8 K4
  int   kv_v_bits           = 3;       // 0 = BF16 bypass, 3 = glob8 V3
  int   kv_prefix_keep      = 8;       // keep first 8 doc tokens in BF16
  float kv_quant_prob       = 0.85f;   // 85% TQ-KV / 15% clean BF16 during training
  uint32_t kv_sign_seed     = 20261201u;
  std::string tq_signs_file; // optional safetensors holding exact PyTorch `turboquant_kv.signs` [24,128]

  // Parity gates & fail-closed guards
  bool  verify_step0             = true;
  bool  allow_unsculpted_teacher = false; // must explicitly opt-in to skip T3 basis
  int   eval_seq_len_max         = 16384; // bounds arena in Evaluate mode so eval_seq_len never overflows
  float step0_expected_kl        = 0.010993f;
  float step0_max_delta          = 0.0020f;
  int   profile_step             = 0;     // >0: print exact per-bucket GPU ms breakdown on 1-based step N (rank 0)
};

// Per-layer frozen dense attention weights (pre-packed for minimal cuBLASLt GEMM launches).
struct LayerDenseWeights {
  // Sliding layers: 64-aligned [wq(3072), wr(384), gate(3072), sink(24), pad(40), wk(1024), wv(1024)] = [QKVRSG_DIM=8640, 2304].
  // Global layers:  _w_qrsg [QRSG_DIM=6592, 2304], _w_k_all [KV_ALL_DIM=1088, 2304], _w_v_all [KV_ALL_DIM=1088, 2304].
  __nv_bfloat16 *w_qkvrsg = nullptr; // sliding only ([QKVRSG_DIM=8640, 2304])
  __nv_bfloat16 *w_qrsg   = nullptr; // alias of w_qkvrsg[:6592] on sliding, standalone on global
  __nv_bfloat16 *w_k_all  = nullptr; // global only ([1024 + 32 + 32, 2304])
  __nv_bfloat16 *w_v_all  = nullptr; // global only ([1024 + 32 + 32, 2304])
  __nv_bfloat16 *wo_ud      = nullptr; // [2304, 3072] (T3-sculpted for teacher L6..23; b5c for student)
  __nv_bfloat16 *rel_proj   = nullptr; // [16, 1024]
  __nv_bfloat16 *rel_proj_t = nullptr; // [1024, 16] pre-transposed once at init (eliminates 2,304 launches/step!)
};

// Shared frozen per-layer scalars/norms/router (identical between teacher & student).
struct LayerSharedFrozen {
  float *attn_norm     = nullptr; // [2304] sliding
  float *q_input_norm  = nullptr; // [2304] global
  float *k_input_norm  = nullptr; // [2304] global
  float *v_input_norm  = nullptr; // [2304] global
  float *mlp_norm      = nullptr; // [2304]
  float *q_l2_scale    = nullptr; // [24, 128]
  float *rel_l2_scale  = nullptr; // [24, 16]
  float *k_sconv_w     = nullptr; // [1024, 4] (sliding short_conv or global transposed static_w)
  float *v_sconv_w     = nullptr; // [1024, 4]
  __nv_bfloat16 *gate_weight = nullptr; // [128, 2304] native BF16 router
  float *gate_bias     = nullptr; // [128] FP32 router bias
};

// One trainable continuous parameter tensor (FP32 master + optional BF16 mirror + grad + AdamW m/v + L2 anchor).
struct TrainableParam {
  std::string name;        // HF checkpoint key without `model.llm.` (for `.raw` export)
  size_t numel       = 0;
  float lr_base      = 0.0f;
  float l2_lambda    = 0.0f;
  bool  is_replicated = true; // true -> all-reduce FP32 grad across 2 GPUs; false -> rank-local (expert scales)
  float *master_f32  = nullptr;
  __nv_bfloat16 *bf16 = nullptr; // optional BF16 view refreshed after each AdamW step
  float *grad_f32    = nullptr;
  float *m_f32       = nullptr;
  float *v_f32       = nullptr;
  float *ema_f32     = nullptr;  // Phase 3 EMA shadow
  float *anchor_f32  = nullptr;  // shipped L2 anchor copy
};

// Immutable frozen base Inkling-2-Mini continuous modules for the Teacher (~60 MiB total).
// Guarantees the teacher NEVER drifts with student AdamW updates or healed `.raw` checkpoint overrides.
struct LayerTeacherContinuous {
  float         *attn_sconv   = nullptr; // [2304, 4]
  float         *mlp_sconv    = nullptr; // [2304, 4]
  float         *attn_query   = nullptr; // [1 or 3, 2304]
  float         *mlp_query    = nullptr; // [1, 2304]
  __nv_bfloat16 *ctrl_down[4] = {};      // [64, 4608] (L6..L17 only)
  __nv_bfloat16 *ctrl_fg[4]   = {};      // [4608, 64] (L6..L17 only)
};

// Per-layer trainable continuous modules (sconv, queries, loop controllers).
struct LayerTrainable {
  TrainableParam attn_sconv;  // [2304, 4]
  TrainableParam mlp_sconv;   // [2304, 4]
  TrainableParam attn_query;  // [1, 2304] sliding or [3, 2304] global (layer > 0)
  TrainableParam mlp_query;   // [1, 2304]
  // Loop layers L6..L17 only (4 controllers: 0=attn, 1=k, 2=v, 3=mlp)
  TrainableParam ctrl_down[4]; // [64, 4608]
  TrainableParam ctrl_fg[4];   // [4608, 64] stacked [forget; gain]
};

// Saved activation bundle for one student visit (ZERO projection replay GEMMs, ZERO `both [T,4608]`!).
// Saves post-projection raw Q/K/V/Rel/Sink/Gate + att_wo instead of attn_in_{q,k,v} so backward executes
// ZERO replay projection GEMMs (eliminating 1,920 BF16 GEMMs/step!) while fitting in 171.7 / 173.75 GiB.
struct VisitActivations {
  __nv_bfloat16 *hidden_in  = nullptr; // [T, 2304]
  __nv_bfloat16 *res        = nullptr; // [T, 2304] post-attn residual (before pre-mlp DepthMix)
  __nv_bfloat16 *att_wo     = nullptr; // [T, 2304] post-wo_ud masked output (for attn_sconv bwd)
  __nv_bfloat16 *gate       = nullptr; // [T, 3072] attention sigmoid gate pre-activation
  __nv_bfloat16 *q_raw      = nullptr; // [T, 3072] raw Q before L2-Clip
  __nv_bfloat16 *rel_raw    = nullptr; // [T, 384]  raw Rel before L2-Clip
  __nv_bfloat16 *sink       = nullptr; // [T, 24]   attention sink logits
  __nv_bfloat16 *k_raw      = nullptr; // [T, 1024] raw K before conv
  __nv_bfloat16 *v_raw      = nullptr; // [T, 1024] raw V before conv
  __nv_bfloat16 *k_dyn      = nullptr; // [T, 32]   global K dynamic conv weights (global only)
  __nv_bfloat16 *v_dyn      = nullptr; // [T, 32]   global V dynamic conv weights (global only)
  __nv_bfloat16 *attn_out   = nullptr; // [T, 3072] post-FMHA output
  float         *lse_tot    = nullptr; // [T, 24]
  __nv_bfloat16 *mlp_in     = nullptr; // [T, 2304] normed MoE input
  __nv_bfloat16 *exp_out    = nullptr; // [T, 2304] pre-mlp_sconv MoE output (for exact mlp_sconv dW!)
  // DepthMix & MessageGate lightweight scalars (exact per-visit save_stride!)
  int            dm_attn_stride = 0;
  int            dm_mlp_stride  = 0;
  int            dm_msg_stride  = 0;
  float         *dm_attn_w  = nullptr; // [T, 1 or 3, dm_attn_stride]
  float         *dm_attn_ir = nullptr; // [T, dm_attn_stride]
  float         *dm_msg_a_w = nullptr; // [T, 3, dm_msg_stride] (has_msg only)
  float         *dm_msg_a_ir = nullptr;
  float         *dm_mlp_w   = nullptr; // [T, 1, dm_mlp_stride]
  float         *dm_mlp_ir  = nullptr; // [T, dm_mlp_stride]
  float         *dm_msg_m_w = nullptr; // [T, 1, dm_msg_stride] (has_msg only)
  float         *dm_msg_m_ir = nullptr;
  float         *rn_q_ir    = nullptr; // [T] (when !has_msg)
  float         *rn_k_ir    = nullptr; // [T] (global && !has_msg)
  float         *rn_v_ir    = nullptr; // [T] (global && !has_msg)
  float         *rn_mlp_ir  = nullptr; // [T] (when !has_msg)
  __nv_bfloat16 *mg_lr[4]   = {};      // [T, 64]
  float         *mg_irx[4]  = {};      // [T]
  float         *mg_irm[4]  = {};      // [T]
  float         *mg_iry[4]  = {};      // [T]
  StudentMoeSaved moe_saved{};
};

// Host-side metadata for one Box-12 safetensors bucket (needed for bit-exact 152-file export).
struct Box12BucketHostMeta {
  int bits = 0;
  int rows = 0;
  int cols = 0;
  std::string filename;                // exact filename in fit_dir
  std::vector<int> global_experts;     // sorted global expert indices in this file (all 128 across 2 ranks)
  std::vector<int> local_slot_to_file_idx; // for rank's local experts in this bucket -> index in file
  std::vector<std::string> orig_meta_keys;
  std::vector<std::string> orig_meta_vals;
};

struct EvalMetrics {
  double kl = 0.0;
  double ce = 0.0;
  double top1_agree = 0.0;
  int64_t valid_tokens = 0;
  double wall_sec = 0.0;
};

struct StepMetrics {
  int step = 0;
  double total_loss = 0.0;
  double kl_loss = 0.0;
  double ce_loss = 0.0;
  double hid_loss = 0.0;
  double grad_norm = 0.0;
  double step_sec = 0.0;
  double teacher_sec = 0.0;
  double student_sec = 0.0;
  double opt_sec = 0.0;
  double resnap_sec = 0.0;
  uint64_t resnap_certified_rows = 0;
  uint64_t resnap_dp_rows = 0;
  uint64_t resnap_accepted_rows = 0;
  uint64_t resnap_flipped_codes = 0;
  uint64_t resnap_saturated_elems = 0;
};

struct ExportMeta {
  int step = 0;
  int max_steps = 0;
  double eval_kl = -1.0;
  double eval_ce = -1.0;
  double eval_agree = -1.0;
};

// Complete per-GPU rank engine state (two instances owned in-process by TwoGpuEngine).
struct RankEngine {
  int rank = 0; // 0 or 1
  int device_id = 0;
  int world_size = 2;
  int ep_start = 0;
  int ep_end = LOCAL_EXPERTS;

  PeerP2P p2p;
  DeviceArena arena;
  FusedBlocksWorkspace fws;
  AttnWorkspace aws;
  MoeWorkspace mws; // ONE shared workspace for both Teacher (no_grad) & Student (saves 7.2 GiB!)

  // Embeddings & Unembed (exact BF16 + FP8 caches for fast 200K DistillHead)
  __nv_bfloat16 *embed_bf16         = nullptr; // [201024, 2304]
  float         *embed_norm         = nullptr; // [2304]
  float         *final_norm         = nullptr; // [2304] (model.llm.norm.weight!)
  __nv_bfloat16 *s_unembed_bf16     = nullptr; // [200064, 2304] (b5c student, zero-padded 200058..200063)
  __nv_fp8_e4m3 *s_unembed_f8       = nullptr; // [200064, 2304]
  __nv_fp8_e4m3 *s_unembed_t_f8     = nullptr; // [2304, 200064]
  float          s_unembed_f8_sc    = 1.0f;
  __nv_bfloat16 *t_unembed_bf16     = nullptr; // [200064, 2304] (base Inkling-2-Mini)
  __nv_fp8_e4m3 *t_unembed_f8       = nullptr; // [200064, 2304]
  float          t_unembed_f8_sc    = 1.0f;

  // Per-layer weights & expert banks
  LayerDenseWeights      teacher_dense[NUM_LAYERS];
  LayerDenseWeights      student_dense[NUM_LAYERS];
  LayerSharedFrozen      shared_frozen[NUM_LAYERS];
  LayerTeacherContinuous teacher_cont[NUM_LAYERS];              // immutable base teacher continuous params
  float                 *teacher_output_query = nullptr;        // [2304] immutable base teacher output_query
  float                 *teacher_loop_q_scratch[LOOP_CORE_LAYERS] = {}; // [4, 2304] immutable base teacher loop queries
  LayerTrainable         trainable[NUM_LAYERS];
  TrainableParam         output_query;
  TrainableParam         cross_pass_queries;    // [24, 2304] = [12, 2, 2304]
  TrainableParam         cross_pass_kv_queries; // [24, 2304] = [12, 2, 2304]
  float                 *loop_q_scratch[LOOP_CORE_LAYERS] = {}; // [4, 2304] student assembled [qm0, kv0, kv1, qm1]

  TeacherExpertBankDev teacher_experts[NUM_LAYERS]; // 64 local experts/GPU
  StudentExpertBankDev student_experts[NUM_LAYERS]; // 64 local experts/GPU
  __nv_fp8_e4m3       *t_tmp_w13_f8 = nullptr;      // single 1-layer shared FP8 teacher unpack buffer (324 MiB)
  __nv_fp8_e4m3       *t_tmp_w2_f8  = nullptr;      // single 1-layer shared FP8 teacher unpack buffer (162 MiB)
  bool                 teacher_fp8_resident = false;// Phase 3: all 24 layers pre-unpacked in HBM (+10.92 GiB, 0 unpacks!)
  __nv_fp8_e4m3       *t_res_w13_f8[NUM_LAYERS] = {};
  __nv_fp8_e4m3       *t_res_w2_f8[NUM_LAYERS]  = {};
  TrellisBucketDev     trellis_gu[NUM_LAYERS][4];   // b = 2, 3, 4, 5
  TrellisBucketDev     trellis_dn[NUM_LAYERS][4];   // b = 2, 3, 4, 5
  TrainableParam       trellis_scale_gu[NUM_LAYERS][4];
  TrainableParam       trellis_scale_dn[NUM_LAYERS][4];
  Box12BucketHostMeta  box12_meta_gu[NUM_LAYERS][4];
  Box12BucketHostMeta  box12_meta_dn[NUM_LAYERS][4];
  TrainableParam       trellis_tables[4];           // global 2/3/4/5-bit codebooks
  float               *trellis_lut_lo[4] = {};
  float               *trellis_lut_hi[4] = {};
  float               *rht_signs_dev     = nullptr; // [24, 128] TurboQuant KV signs

  // Transient single-visit forward/backward activation scratch (reused across all 48 visits!)
  __nv_bfloat16 *tmp_qkvrsg   = nullptr; // [T_proj_max, QKVRSG_DIM=8640]
  __nv_bfloat16 *tmp_k_all    = nullptr; // [T_max, 1056]
  __nv_bfloat16 *tmp_v_all    = nullptr; // [T_max, 1056]
  __nv_bfloat16 *tmp_q_raw    = nullptr; // [T_max, 3072]
  __nv_bfloat16 *tmp_rel_raw  = nullptr; // [T_max, 384]
  __nv_bfloat16 *tmp_sink     = nullptr; // [T_max, 24]
  __nv_bfloat16 *tmp_gate     = nullptr; // [T_max, 3072]
  __nv_bfloat16 *tmp_k_raw    = nullptr; // [T_max, 1024]
  __nv_bfloat16 *tmp_v_raw    = nullptr; // [T_max, 1024]
  __nv_bfloat16 *tmp_k_dyn    = nullptr; // [T_max, 32]
  __nv_bfloat16 *tmp_v_dyn    = nullptr; // [T_max, 32]
  __nv_bfloat16 *tmp_k_conv   = nullptr; // [T_max, 1024]
  __nv_bfloat16 *tmp_v_conv   = nullptr; // [T_max, 1024]
  float         *tmp_v_ir     = nullptr; // [T_max * 8]
  __nv_bfloat16 *tmp_q        = nullptr; // [T_max, 3072]
  __nv_bfloat16 *tmp_k        = nullptr; // [T_max, 1024]
  __nv_bfloat16 *tmp_v        = nullptr; // [T_max, 1024]
  __nv_bfloat16 *tmp_rel      = nullptr; // [T_max, 384]
  __nv_bfloat16 *tmp_gated    = nullptr; // [T_max, 3072]
  __nv_bfloat16 *tmp_att_wo   = nullptr; // [T_max, 2304]
  __nv_bfloat16 *tmp_exp_out  = nullptr; // [T_max, 2304]
  __nv_bfloat16 *tmp_dm_out   = nullptr; // [3, T_max, 2304]
  __nv_bfloat16 *tmp_msg_out  = nullptr; // [3, T_max, 2304]
  // Backward gradient buffers (reused across visits)
  __nv_bfloat16 *bwd_dh       = nullptr; // [T, 2304]
  __nv_bfloat16 *bwd_dres     = nullptr; // [T, 2304]
  __nv_bfloat16 *bwd_d_aux[8] = {};      // [8][T, 2304] (dB0, dB1_p0, dB1_p1, dB1_p2, dB2, d_end_p0, d_end_p1, scratch)
  __nv_bfloat16 *bwd_dq       = nullptr; // [T, 3072]
  __nv_bfloat16 *bwd_dk       = nullptr; // [T, 1024]
  __nv_bfloat16 *bwd_dv       = nullptr; // [T, 1024]
  __nv_bfloat16 *bwd_drel     = nullptr; // [T, 384]
  __nv_bfloat16 *bwd_dsink    = nullptr; // [T, 24]
  __nv_bfloat16 *bwd_dgate    = nullptr; // [T, 3072]
  __nv_bfloat16 *bwd_dattn_o  = nullptr; // [T, 3072]
  __nv_bfloat16 *bwd_dqi      = nullptr; // [T, 2304]
  __nv_bfloat16 *bwd_dki      = nullptr; // [T, 2304]
  __nv_bfloat16 *bwd_dvi      = nullptr; // [T, 2304]
  __nv_bfloat16 *bwd_dmsg     = nullptr; // [3, T, 2304]
  __nv_bfloat16 *bwd_dmi      = nullptr; // [3, T, 2304]
  __nv_bfloat16 *bwd_d_kdyn   = nullptr; // [T, 32]
  __nv_bfloat16 *bwd_d_vdyn   = nullptr; // [T, 32]
  __nv_bfloat16 *bwd_d_kraw   = nullptr; // [T, 1024]
  __nv_bfloat16 *bwd_d_vraw   = nullptr; // [T, 1024]
  // Finalize-hidden saved buffers
  __nv_bfloat16 *fin_hidden_in = nullptr; // [T, 2304]
  __nv_bfloat16 *fin_dm_out    = nullptr; // [T, 2304]
  float         *fin_dm_w      = nullptr; // [T, 1, MAX_DEPTH_SOURCES]
  float         *fin_dm_ir     = nullptr; // [T, MAX_DEPTH_SOURCES]
  float         *fin_rn_ir     = nullptr; // [T]
  __nv_bfloat16 *fin_out       = nullptr; // [T, 2304]

  // 6-slot event-synced pinned host staging ring (covers pack_k<=4: 1 teacher + 4 students + 1 spare!).
  static constexpr uint32_t kPinnedSlots = 6;
  struct PinnedBatchHost {
    uint32_t *ids   = nullptr;
    int32_t  *lbl   = nullptr;
    int32_t  *abs   = nullptr;
    int32_t  *conv  = nullptr;
    uint8_t  *val   = nullptr;
    float    *tw    = nullptr;
    float    *txw   = nullptr;
    float    *hw    = nullptr;
    int32_t  *cuseq = nullptr;
    uint8_t  *kr    = nullptr; // host-only scratch (avoids per-mb std::vector malloc)
    cudaEvent_t ready_ev = nullptr;
    bool in_use = false;
  };
  PinnedBatchHost pinned_ring[kPinnedSlots]{};
  uint32_t        pinned_ring_idx = 0;

  // Per-microbatch device batch buffers (double-sized for packed teacher!)
  uint32_t *dev_input_ids  = nullptr; // [T_max]
  int32_t  *dev_labels     = nullptr; // [T_max]
  int32_t  *dev_abs_pos    = nullptr; // [T_max]
  int32_t  *dev_conv_pos   = nullptr; // [T_max]
  uint8_t  *dev_valid_mask = nullptr; // [T_max]
  float    *dev_tok_w      = nullptr; // [T_max]
  float    *dev_text_w     = nullptr; // [T_max]
  float    *dev_hid_w      = nullptr; // [T_max]
  int32_t  *dev_cu_seqlens = nullptr; // [T_max + 2]

  // Teacher packed hidden outputs & loop taps (for packed teacher -> student microbatches)
  __nv_bfloat16 *teacher_final_h[4]  = {}; // [4][T, 2304]
  __nv_bfloat16 *teacher_taps[4][4]  = {}; // [4 mbs][4 taps: v5, v23, v41, v48]
  __nv_bfloat16 *student_taps[4]     = {}; // [4][T, 2304]

  // Unified visit-level activation checkpointing:
  //   - Saved visits (`visit_saved_full[v] == true`) store full VisitActivations in `student_acts[v]`.
  //   - Checkpointed visits store ONLY `ckpt_hidden_in[v]` (`[T, 2304]`) and recompute into
  //     the single shared `recompute_act` right before backward!
  //   - In TrainPhase1 (ac_stride=4): 36/48 saved -> -13.4 GiB so total arena fits cleanly in 162 GiB < 179 GiB!
  //   - In TrainLong (256K/512K/1M, ac_stride=1): 0/48 full + 1 recompute_act + chunked MoE -> fits 100% resident!
  bool             visit_saved_full[NUM_VISITS] = {};
  VisitActivations student_acts[NUM_VISITS];
  VisitActivations recompute_act{};
  __nv_bfloat16   *ckpt_hidden_in[NUM_VISITS]   = {};
  int              t_moe_cap = 0;         // local token cap for single MoE/P2P chunk (<= MOE_CHUNK_TOKENS)
  int              t_proj_cap = 0;        // local token cap for chunked QKVRSG / MessageGate scratch
  bool             shared_dw_mode = false;// true when !train_codes: 1 shared dw13/dw2 (-21.83 GiB!) flushed per visit

  // Shared NVLink-5 EP staging buffers (visible to peer over P2P!)
  __nv_bfloat16 *ep_ag_buf  = nullptr; // [T_all_max, 2304] (x_all)
  __nv_bfloat16 *ep_ag_buf1 = nullptr; // [T_all_max, 2304] (dy_all, dedicated & disjoint from tmp_qkvrsg!)
  __nv_bfloat16 *ep_rs_buf  = nullptr; // [T_all_max, 2304]
  cudaEvent_t    moe_dx_ready_ev = nullptr; // recorded after combine(dX) / pre-unpack -> triggers overlapped comm_stream!
  cudaEvent_t    moe_rs_done_ev  = nullptr; // waited by compute_stream before consuming P2P result

  // Optional zero-overhead boundary-timestamp CUDA-event profiler (allocated ONLY on rank 0 when profile_step > 0)
  enum ProfBucket : int {
    PROF_T_DM = 0, PROF_T_MG, PROF_T_CONV, PROF_T_MISC, PROF_T_DENSE, PROF_T_ATTN, PROF_T_MOE, PROF_T_PRE, PROF_T_P2P,
    PROF_SF_DM, PROF_SF_MG, PROF_SF_CONV, PROF_SF_MISC, PROF_SF_DENSE, PROF_SF_ATTN, PROF_SF_MOE, PROF_SF_PRE, PROF_SF_P2P,
    PROF_SB_DM, PROF_SB_MG, PROF_SB_CONV, PROF_SB_MISC, PROF_SB_DENSE, PROF_SB_ATTN, PROF_SB_MOE, PROF_SB_P2P,
    PROF_DISTILL, PROF_OPT, PROF_RESNAP, PROF_MISC, PROF_COUNT
  };
  static constexpr int kProfMaxEvents = 65536;
  std::vector<cudaEvent_t> prof_events;
  std::vector<int>         prof_buckets;
  int                      prof_count   = 0;
  int                      prof_dropped = 0;
  bool                     prof_active  = false;
  float         *p2p_f32_buf = nullptr; // [262144] FP32 P2P all-reduce staging (1 MiB, covers any continuous param!)
  uint32_t      *resnap_stats_dev = nullptr; // [5]: cert, dp, acc, flips, sat_elems
  float         *grad_sq_norm_dev = nullptr; // [1]
  float         *hid_loss_accum_dev = nullptr; // [1]
  uint32_t       p2p_step_token = 0;

  std::vector<TrainableParam *> all_continuous_params;
};

// Top-level 2-GPU single-process driver owning both B200s directly over NVLink-5 P2P.
class TwoGpuEngine {
public:
  TrainConfig cfg;
  int world_size = 2;
  RankEngine ranks[EP_SIZE];

  // 256-entry role & text weight LUTs matching heal/recipe.py (charter 4.0 boost scoped strictly to pure_ce charter packs!)
  float role_weight_lut[256] = {};
  float text_weight_lut[256] = {};
  std::string fit_sha256sums_hex;

  inline float effective_role_weight(uint8_t kr, bool is_charter) const {
    if (is_charter && kr == static_cast<uint8_t>((KIND_DEFENSIVE_BCD << 1) | 0)) return 4.0f;
    return role_weight_lut[kr];
  }

  void init(const TrainConfig &config);
  void shutdown();

  // Exact BF16 student eval against T3-sculpted native teacher (Step-0 & reload parity gate).
  // When `use_ema == true` (Phase 3), evaluates the EMA continuous weights without mutating master_f32.
  // When `assistant_only == true` (replies split), repairs chat role parity and scores only assistant turns (104,338 pos).
  EvalMetrics evaluate_pack(const std::string &pack_dir, bool use_tq_kv, int eval_seq_len,
                            int max_windows = 0, bool use_ema = false, bool assistant_only = false);

  // Run one full optimizer step (supports variable window seq_len <= cfg.seq_len for Phase 2 short replay!).
  StepMetrics train_step(int step_idx, const std::vector<WindowView> &rank0_mbs,
                         const std::vector<WindowView> &rank1_mbs);

  // Export all 152 Box-12 expert safetensors + 4 tables + dense/continuous weights + SHA256SUMS + checkpoint_meta.json.
  // When `use_ema == true` (Phase 3 EMA winner), exports ema_f32 instead of master_f32.
  void export_checkpoint(const std::string &export_dir, bool use_ema = false, const ExportMeta *meta = nullptr);

private:
  void init_rank(int r);
  void wire_p2p();
};

} // namespace sm100
