// SPDX-License-Identifier: FSL-1.1-ALv2
// Compile-time architecture, Box-12 Trellis, T3 Sculptor, and QAH recipe constants
// for Thinking Machines Inkling-2-Mini (Synkling 2.1 Mini) on 2x NVIDIA B200 (SM100a).
// Every constant carries its exact source provenance (config.json / reference/config.py / recipe).
#pragma once

#include <cstddef>
#include <cstdint>

namespace sm100 {

// ---- Inkling-2-Mini Architecture (from Inkling-2-Mini/config.json) -------------------------
inline constexpr int HIDDEN_SIZE          = 2304;
inline constexpr int NUM_LAYERS           = 24;
inline constexpr int LOOP_CORE_START      = 6;
inline constexpr int LOOP_CORE_END        = 18;
inline constexpr int LOOP_NUM_PASSES      = 3;
inline constexpr int LOOP_CORE_LAYERS     = LOOP_CORE_END - LOOP_CORE_START; // 12
inline constexpr int NUM_VISITS           = LOOP_CORE_START
                                          + LOOP_NUM_PASSES * LOOP_CORE_LAYERS
                                          + (NUM_LAYERS - LOOP_CORE_END);    // 6 + 36 + 6 = 48

inline constexpr int VOCAB_SIZE           = 201024;
inline constexpr int UNPADDED_VOCAB_SIZE  = 200058;
inline constexpr int PADDED_VOCAB_SIZE    = 200064; // Next multiple of 16 above 200058 for Tensor Core alignment
inline constexpr int EOS_TOKEN_ID         = 200006;

inline constexpr int QUERY_HEADS          = 24;
inline constexpr int KV_HEADS             = 8;
inline constexpr int GQA_GROUP            = QUERY_HEADS / KV_HEADS;          // 3
inline constexpr int HEAD_DIM             = 128;
inline constexpr int Q_PROJ_DIM           = QUERY_HEADS * HEAD_DIM;          // 3072
inline constexpr int KV_PROJ_DIM          = KV_HEADS * HEAD_DIM;             // 1024
inline constexpr int REL_DIM              = 16;
inline constexpr int REL_PROJ_DIM         = QUERY_HEADS * REL_DIM;           // 384
inline constexpr int REL_EXTENT           = 1024;
inline constexpr int SLIDING_WINDOW       = 1024;
inline constexpr int SCONV_TAPS           = 4;
// Packed attention projection widths (exact sums, never hardcoded literals):
// 64-aligned layout [Q(3072) | Rel(384) | Gate(3072) | Sink(24) | Pad(40)] -> QRSG=6592, QKVRSG=8640, KV_ALL=1088 (%64==0!)
inline constexpr int QRSG_GATE_OFF        = Q_PROJ_DIM + REL_PROJ_DIM;                            // 3456 (128B aligned!)
inline constexpr int QRSG_SINK_OFF        = QRSG_GATE_OFF + Q_PROJ_DIM;                           // 6528 (128B aligned!)
inline constexpr int QRSG_PAD             = 40;                                                   // 24 + 40 = 64
inline constexpr int QRSG_DIM             = QRSG_SINK_OFF + QUERY_HEADS + QRSG_PAD;               // 6592 (% 64 == 0!)
inline constexpr int QKVRSG_DIM           = QRSG_DIM + 2 * KV_PROJ_DIM;                           // 8640 (% 64 == 0!)
inline constexpr int KV_ALL_PAD           = 32;                                                   // 32 + 32 = 64
inline constexpr int KV_ALL_DIM           = KV_PROJ_DIM + KV_HEADS * SCONV_TAPS + KV_ALL_PAD;     // 1088 (% 64 == 0!)
inline constexpr int LAYERS_PER_RES_BLOCK = 6;
inline constexpr int MAX_DEPTH_SOURCES    = 12; // Max block residual sources across 48 visits (9 actual + margin)
inline constexpr int CTRL_GATE_RANK       = 64; // MessageGate bottleneck rank (config.json loop_config.gate_rank)

// Attention normalization, clipping, and log-scaling (from config.json & reference/config.py)
inline constexpr float RMS_NORM_EPS           = 1.0e-6f;
inline constexpr float L2_CLIP_NORM_EPS       = 1.0e-6f;  // reference/config.py L2_CLIP_NORM_EPSILON
inline constexpr float ROUTER_WEIGHT_SUM_EPS  = 1.0e-20f; // reference/config.py ROUTER_WEIGHT_SUM_EPSILON
inline constexpr float QK_L2_CLIP_THRESHOLD   = 22.627416997969522f; // 16 * sqrt(2)
inline constexpr float REL_L2_CLIP_THRESHOLD  = 8.0f;
inline constexpr float LOG_SCALING_FLOOR      = 8192.0f;
inline constexpr float LOG_SCALING_ALPHA      = 0.1f;
inline constexpr float FINAL_LOGIT_SOFTCAP    = 30.0f;
inline constexpr float INV_SQRT_HEAD_DIM      = 0.08838834764831845f; // 1 / sqrt(128)
inline constexpr float INV_SQRT_HIDDEN        = 0.020833333333333332f; // 1 / sqrt(2304) = 1/48
inline constexpr float SHORT_CONV_NORM        = 0.4472135954999579f;   // 1 / sqrt(4 + 1)
inline constexpr float DYN_CONV_NORM          = 0.3333333333333333f;   // 1 / sqrt(2*4 + 1)

// ---- MoE Experts (128 total -> 64 per GPU at EP=2) ----------------------------------------
inline constexpr int NUM_EXPERTS          = 128;
inline constexpr int EP_SIZE              = 2;
inline constexpr int LOCAL_EXPERTS        = NUM_EXPERTS / EP_SIZE;           // 64
inline constexpr int TOP_K                = 8;
inline constexpr int EXPERT_INTER         = 1152;
inline constexpr int EXPERT_GU_OUT        = 2 * EXPERT_INTER;                // 2304
inline constexpr float MLP_GATE_SOFTCAP   = 4.0f;
inline constexpr float MLP_UP_SOFTCAP     = 25.0f;
inline constexpr float ROUTE_SCALE        = 8.0f;
inline constexpr int NVFP4_LAYER_END      = 20; // L0..L19 are native NVFP4; L20..L23 are native MXFP8

// ---- Native Teacher Format Constants (reference/expert_formats.py) -------------------------
inline constexpr int NVFP4_BLOCK          = 16;
inline constexpr int MXFP8_BLOCK          = 32;
inline constexpr int MXFP8_EXP_BIAS       = 127;
inline constexpr float E2M1_MAX           = 6.0f;
inline constexpr float E4M3_MAX           = 448.0f;
inline constexpr float FOUROVERSIX_TARGET = 1536.0f;

// ---- Box-12 Trellis Quantization Constants (heal/trellis.py) -------------------------------
inline constexpr int TRELLIS_STATE_BITS   = 8;
inline constexpr int TRELLIS_NUM_STATES   = 1 << TRELLIS_STATE_BITS;         // 256
inline constexpr int TRELLIS_NUM_WINDOWS  = 1 << (TRELLIS_STATE_BITS + 1);   // 512
inline constexpr int TRELLIS_MIN_BITS     = 2;
inline constexpr int TRELLIS_MAX_BITS     = 5;
inline constexpr float DELTA_U_MAX        = 0.5f;   // int16 range [-32767, 32767] maps to [-0.5, 0.5]
inline constexpr float INT16_SCALE        = 32767.0f;
// Blockwise Trellis AdamW block size: gcd(256, EXPERT_INTER=1152) = 128 divides BOTH gate-up (2304=18*128)
// and down (1152=9*128) cleanly, matching heal/offload.py:_pick_block_size.
inline constexpr int   TRELLIS_OPT_BLOCK  = 128;
inline constexpr int   TRELLIS_OPT_SHIFT  = 7;      // log2(128)
// Local-token chunk cap for MoE + EP P2P on long sequences (256K/512K/1M): keeps MoeWorkspace <= 6.55 GiB.
inline constexpr int   MOE_CHUNK_TOKENS   = 32768;

// Bit-calibrated LR multipliers (Nov 25 Ablation 1/4/5, posttrain/trellis_runtime.py)
inline constexpr float BIT_LR_MULT[6]     = {0.0f, 0.0f, 1.00f, 0.54f, 0.20f, 0.09f};

// ---- T3 Teacher Sculptor Pin (Loop50_Coda100_wo_ud, L6..L23) -------------------------------
inline constexpr char T3_BASIS_SHA256[] =
    "441bf265d85ada855fcefd1f83e443535da802436ddf7e98783d4d3aead0b275";
inline constexpr char REFIT_V2_SHA256SUMS_SHA256[] =
    "72ce3d85a98e6b4c4207419eea7ce44a0f4c8bcdec1eeb3b675ed95d0a20cbe7";
inline constexpr char REFIT_V2_FIT_TAG[] =
    "arm-refsc-42a2e749d0f12f65756e32b5e3520434";
inline constexpr int T3_LOOP_START        = 6;
inline constexpr int T3_LOOP_END          = 18;
inline constexpr int T3_CODA_END          = 24;
inline constexpr float T3_LOOP_ALPHA      = 0.5f;
inline constexpr float T3_CODA_ALPHA      = 1.0f;

// ---- Pack Sentinels & Roles (public_data/identity_charter_v2/manifest.json) ----------------
inline constexpr uint8_t ROLE_PAD_SENTINEL     = 254;
inline constexpr uint8_t ROLE_DOC_END_SENTINEL = 255;
inline constexpr uint8_t KIND_DEFENSIVE_BCD    = 9;

// ---- Layer & Visit Topology Helpers --------------------------------------------------------
inline constexpr bool is_global_layer(int layer) {
  return (layer == 5) || (layer == 11) || (layer == 17) || (layer == 23);
}

inline constexpr bool is_sliding_layer(int layer) {
  return !is_global_layer(layer);
}

inline constexpr bool is_block_boundary(int layer) {
  // Block boundary every 6 layers INCLUDING layer 0 (layers 0, 6, 12, 18) -> matches reference/config.py:50!
  // At layer 0, B_emb = embed_norm(embed(ids)) is appended to blocks[] and L0 post-attn has NO residual.
  return (layer % LAYERS_PER_RES_BLOCK) == 0;
}

inline constexpr bool is_nvfp4_teacher_layer(int layer) {
  return layer < NVFP4_LAYER_END;
}

// Map visit index v in [0, 48) to physical layer index in [0, 24) and loop pass in [0, 2].
struct VisitSpec {
  int layer;
  int pass;       // 0 for stem/coda/pass0; 1 for pass1; 2 for pass2
  int loop_rel;   // -1 if outside loop core, else [0, 11]
  bool has_msg;   // true on loop passes 1 and 2 (24 cross-pass visits)
  bool is_global;
};

inline constexpr VisitSpec visit_spec(int visit) {
  if (visit < LOOP_CORE_START) {
    return {visit, 0, -1, false, is_global_layer(visit)};
  }
  const int after_stem = visit - LOOP_CORE_START;
  if (after_stem < LOOP_NUM_PASSES * LOOP_CORE_LAYERS) {
    const int pass = after_stem / LOOP_CORE_LAYERS;
    const int rel  = after_stem % LOOP_CORE_LAYERS;
    const int layer = LOOP_CORE_START + rel;
    return {layer, pass, rel, pass > 0, is_global_layer(layer)};
  }
  const int layer = LOOP_CORE_END + (after_stem - LOOP_NUM_PASSES * LOOP_CORE_LAYERS);
  return {layer, 0, -1, false, is_global_layer(layer)};
}

// Phase 1 default batch geometry (524,288 tok/step global across 2 GPUs).
inline constexpr int P1_SEQ_LEN          = 16384;
inline constexpr int P1_LOCAL_GA         = 16;   // 16 x 16K = 262,144 tok/GPU; x2 GPUs = 524,288 tok/step
inline constexpr int P1_TEACHER_PACK     = 1;    // 1 x 16K teacher (frees 7.05 GiB for zero-replay + B_band!)
inline constexpr int DISTILL_CHUNK       = 1024; // 2x larger cuBLASLt FP8 M & 2x fewer chunks (+0.95 GiB, fits easily!)
inline constexpr int MG_TILE             = 16384; // 1 full-occupancy pass at T=16384 (4x fewer launches; +108 MiB HBM)

// Hidden-alignment tap visit indices (1-based visit numbers from standalone_train.py: "5,23,41,48")
inline constexpr int HIDDEN_ALIGN_TAPS[4] = {5, 23, 41, 48};

} // namespace sm100
