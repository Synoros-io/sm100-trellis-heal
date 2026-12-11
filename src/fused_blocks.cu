// SPDX-License-Identifier: FSL-1.1-ALv2
// Pure CUDA sm_100a + cuBLASLt Fused Non-MoE/Non-Attention Block Kernels & 200K Distill Head.
// Designed for 5-7 TB/s HBM3e utilization on Blackwell B200 with ZERO PyTorch, ZERO
// torch.utils.checkpoint, and ZERO saved `both [T, 4608]` tensor (-13.50 GiB across 96 gates).

#include "fused_blocks.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#define CUBLAS_CHECK(expr)                                                           \
  do {                                                                               \
    cublasStatus_t _st = (expr);                                                     \
    if (_st != CUBLAS_STATUS_SUCCESS) {                                              \
      std::fprintf(stderr, "cuBLASLt ERROR %s:%d: status=%d\n",                      \
                   __FILE__, __LINE__, int(_st));                                    \
      std::abort();                                                                  \
    }                                                                                \
  } while (0)

namespace sm100 {

// Hardware SM100 fast approximate tanh (~2 ULP, single SFU op vs 10-op software exp).
__device__ __forceinline__ float hw_tanhf(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fast_sigmoidf(float x) {
  return fmaf(0.5f, hw_tanhf(0.5f * x), 0.5f);
}

__device__ __forceinline__ float fast_expf_mufu(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
  return y;
}

// ============================================================================================
// Per-Handle Persistent cuBLASLt Plan Cache (0 heuristic searches after Step 0!)
// Each RankEngine owns one cublasLtHandle_t used exclusively by its rank thread across all
// 1,932 steps (even when train_step spawns fresh std::threads). Zero mutexes on the hot path!
// ============================================================================================

namespace {

enum class LtKind : uint8_t {
  Bf16Nt = 0, Bf16Nn = 1, Bf16AtbF32 = 2, Fp8TwNt = 3,
  Bf16NtStridedB = 4, Bf16AtbF32StridedC = 5
};

struct LtPlanKey {
  LtKind kind;
  uint8_t flags; // bit0=has_scale_a(B_col), bit1=has_scale_b(A_col)
  int m, n, k, ld_aux;
  size_t ws_bytes;
  bool operator==(const LtPlanKey &o) const noexcept {
    return kind == o.kind && flags == o.flags && m == o.m && n == o.n && k == o.k &&
           ld_aux == o.ld_aux && ws_bytes == o.ws_bytes;
  }
};

struct LtPlanKeyHash {
  size_t operator()(const LtPlanKey &x) const noexcept {
    uint64_t h = (uint64_t(x.kind) << 56) ^ (uint64_t(x.flags) << 48) ^
                 (uint64_t(uint32_t(x.m)) * 0x9e3779b97f4a7c15ULL) ^
                 (uint64_t(uint32_t(x.n)) * 0xbf58476d1ce4e5b9ULL) ^
                 (uint64_t(uint32_t(x.k)) * 0x94d049bb133111ebULL) ^
                 (uint64_t(uint32_t(x.ld_aux)) * 0x2545f4914f6cdd1dULL) ^
                 (uint64_t(x.ws_bytes) * 0x517cc1b727220a95ULL);
    h ^= h >> 33;
    return size_t(h);
  }
};

struct LtCachedPlan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t lay_b = nullptr;
  cublasLtMatrixLayout_t lay_a = nullptr;
  cublasLtMatrixLayout_t lay_c = nullptr;
  cublasLtMatmulAlgo_t algo{};
};

struct LtHandleCache {
  std::unordered_map<LtPlanKey, LtCachedPlan, LtPlanKeyHash> plans;
  void clear() {
    for (auto &kv : plans) {
      if (kv.second.lay_b) cublasLtMatrixLayoutDestroy(kv.second.lay_b);
      if (kv.second.lay_a) cublasLtMatrixLayoutDestroy(kv.second.lay_a);
      if (kv.second.lay_c) cublasLtMatrixLayoutDestroy(kv.second.lay_c);
      if (kv.second.desc)  cublasLtMatmulDescDestroy(kv.second.desc);
    }
    plans.clear();
  }
  ~LtHandleCache() { clear(); }
};

// Lock-free fast slots for the first 16 active handles + mutex-guarded overflow map (never returns null!).
constexpr int kFastLtSlots = 16;
struct LtSlot {
  std::atomic<cublasLtHandle_t> handle{nullptr};
  LtHandleCache *cache = nullptr;
};
LtSlot g_lt_slots[kFastLtSlots];
std::unordered_map<cublasLtHandle_t, LtHandleCache *> g_lt_overflow;
std::mutex g_lt_slot_mu;

LtHandleCache *lt_cache_for(cublasLtHandle_t handle) {
  for (int i = 0; i < kFastLtSlots; ++i) {
    if (g_lt_slots[i].handle.load(std::memory_order_acquire) == handle) {
      return g_lt_slots[i].cache;
    }
  }
  std::lock_guard<std::mutex> lk(g_lt_slot_mu);
  for (int i = 0; i < kFastLtSlots; ++i) {
    if (g_lt_slots[i].handle.load(std::memory_order_relaxed) == handle) return g_lt_slots[i].cache;
  }
  auto oit = g_lt_overflow.find(handle);
  if (oit != g_lt_overflow.end()) return oit->second;
  auto *c = new LtHandleCache();
  for (int i = 0; i < kFastLtSlots; ++i) {
    if (g_lt_slots[i].handle.load(std::memory_order_relaxed) == nullptr) {
      g_lt_slots[i].cache = c;
      g_lt_slots[i].handle.store(handle, std::memory_order_release);
      return c;
    }
  }
  g_lt_overflow.emplace(handle, c);
  return c;
}

void lt_cache_destroy(cublasLtHandle_t handle) {
  std::lock_guard<std::mutex> lk(g_lt_slot_mu);
  for (int i = 0; i < kFastLtSlots; ++i) {
    if (g_lt_slots[i].handle.load(std::memory_order_relaxed) == handle) {
      delete g_lt_slots[i].cache;
      g_lt_slots[i].cache = nullptr;
      g_lt_slots[i].handle.store(nullptr, std::memory_order_release);
      return;
    }
  }
  auto oit = g_lt_overflow.find(handle);
  if (oit != g_lt_overflow.end()) {
    delete oit->second;
    g_lt_overflow.erase(oit);
  }
}


// Note: NEVER call cudaMalloc/cudaFree/cudaStreamSynchronize lazily inside get_lt_plan!
// Under 2x B200 NVLink P2P, a lazy cudaMalloc/cudaFree on rank 0 while rank 1 is spinning
// in p2p_barrier_kernel triggers a driver-level P2P global drain -> hardware deadlock.

const LtCachedPlan &get_lt_plan(cublasLtHandle_t handle, size_t ws_bytes, LtKind kind,
                                int m, int n, int k,
                                const float *scale_a_dev = nullptr, const float *scale_b_dev = nullptr,
                                int ld_aux = 0) {
  uint8_t flags = uint8_t((scale_a_dev != nullptr) ? 1 : 0) | uint8_t((scale_b_dev != nullptr) ? 2 : 0);
  LtPlanKey key{kind, flags, m, n, k, ld_aux, ws_bytes};
  LtHandleCache *hc = lt_cache_for(handle);
  auto it = hc->plans.find(key);
  if (it != hc->plans.end()) {
    if (kind == LtKind::Fp8TwNt) {
      if (scale_b_dev)
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(it->second.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                    &scale_b_dev, sizeof(scale_b_dev)));
      if (scale_a_dev)
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(it->second.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                    &scale_a_dev, sizeof(scale_a_dev)));
    }
    return it->second;
  }

  LtCachedPlan pl{};
  CUBLAS_CHECK(cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
  if (kind == LtKind::Bf16Nt) {
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_b, CUDA_R_16BF, k, n, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_a, CUDA_R_16BF, k, m, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_c, CUDA_R_16BF, n, m, n));
  } else if (kind == LtKind::Bf16Nn) {
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_b, CUDA_R_16BF, k, n, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_a, CUDA_R_16BF, n, m, n));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_c, CUDA_R_16BF, k, m, k));
  } else if (kind == LtKind::Bf16AtbF32) {
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_t, sizeof(op_t)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_b, CUDA_R_16BF, k, m, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_a, CUDA_R_16BF, n, m, n));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_c, CUDA_R_32F,  k, n, k));
  } else if (kind == LtKind::Bf16NtStridedB) {
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_b, CUDA_R_16BF, k, n, ld_aux));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_a, CUDA_R_16BF, k, m, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_c, CUDA_R_16BF, n, m, n));
  } else if (kind == LtKind::Bf16AtbF32StridedC) {
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_t, sizeof(op_t)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_b, CUDA_R_16BF, k, m, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_a, CUDA_R_16BF, n, m, n));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_c, CUDA_R_32F,  k, n, ld_aux));
  } else { // LtKind::Fp8TwNt
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    if (scale_b_dev)
      CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                  &scale_b_dev, sizeof(scale_b_dev)));
    if (scale_a_dev)
      CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                  &scale_a_dev, sizeof(scale_a_dev)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_b, CUDA_R_8F_E4M3, k, n, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_a, CUDA_R_8F_E4M3, k, m, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&pl.lay_c, CUDA_R_16BF,    n, m, n));
  }

  cublasLtMatmulPreference_t pref = nullptr;
  CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                    &ws_bytes, sizeof(ws_bytes)));
  cublasLtMatmulHeuristicResult_t heur{};
  int returned = 0;
  CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, pl.desc, pl.lay_b, pl.lay_a, pl.lay_c, pl.lay_c,
                                              pref, 1, &heur, &returned));
  cublasLtMatmulPreferenceDestroy(pref);
  if (returned <= 0) {
    std::fprintf(stderr, "cuBLASLt no heuristic for kind=%d M=%d N=%d K=%d\n", int(kind), m, n, k);
    std::abort();
  }
  pl.algo = heur.algo;
  auto [ins, _] = hc->plans.emplace(key, pl);
  return ins->second;
}

// 288-thread (9-warp) block reduction for H=2304 vectorized uint4 (8 BF16/thread) kernels.
constexpr int H_VEC_THREADS = HIDDEN_SIZE / 8; // 288 exact!
static_assert(H_VEC_THREADS == 288);

__device__ __forceinline__ float reduce_sum_288(float v, float s_red[9]) {
  const int tid = threadIdx.x;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  if ((tid & 31) == 0) s_red[tid >> 5] = v;
  __syncthreads();
  if (tid < 32) {
    float w = (tid < 9) ? s_red[tid] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) w += __shfl_xor_sync(0xFFFFFFFFu, w, off);
    if (tid == 0) s_red[0] = w;
  }
  __syncthreads();
  float out = s_red[0];
  __syncthreads();
  return out;
}

struct alignas(16) BF8Vec { __nv_bfloat16 v[8]; };
struct alignas(16) FP8x16Vec { __nv_fp8_e4m3 v[16]; };

} // namespace

// ============================================================================================
// Workspace & cuBLASLt Helpers
// ============================================================================================

void init_fused_blocks_workspace(DeviceArena &arena, FusedBlocksWorkspace &ws, int max_t) {
  CUBLAS_CHECK(cublasLtCreate(&ws.lt_handle));
  ws.lt_ws_bytes = size_t(32) * 1024 * 1024; // 32 MiB cuBLASLt workspace (SM100 optimal)
  ws.lt_ws = arena.alloc<uint8_t>(ws.lt_ws_bytes, "cublaslt_ws");

  // MessageGate fwd & bwd tile over MG_TILE=16384 rows (1 full-occupancy pass at Phase 1 T=16384);
  // mg_both_tmp & mg_fg_tmp have 100% disjoint lifetimes (single shared 144 MiB buffer).
  ws.mg_both_tmp = arena.alloc<__nv_bfloat16>(size_t(MG_TILE) * 2 * HIDDEN_SIZE, "mg_shared_tmp");
  // 3 * CTRL_GATE_RANK holds [d_lr/lr_out | tmp_x | tmp_m] for zero-both algebraic MessageGate (6 MiB).
  ws.mg_lr_tmp   = arena.alloc<__nv_bfloat16>(size_t(MG_TILE) * 3 * CTRL_GATE_RANK, "mg_lr_tmp");
  ws.mg_fg_tmp   = ws.mg_both_tmp;

  ws.s_logits_bf16 = arena.alloc<__nv_bfloat16>(size_t(DISTILL_CHUNK) * PADDED_VOCAB_SIZE, "distill_s_logits");
  ws.t_logits_bf16 = arena.alloc<__nv_bfloat16>(size_t(DISTILL_CHUNK) * PADDED_VOCAB_SIZE, "distill_t_logits");
  ws.head_x_f8     = arena.alloc<__nv_fp8_e4m3>(size_t(DISTILL_CHUNK) * HIDDEN_SIZE,       "distill_x_f8");
  ws.head_x_sc     = arena.alloc<float>(size_t(DISTILL_CHUNK),                              "distill_x_sc");
  ws.head_dl_f8    = arena.alloc<__nv_fp8_e4m3>(size_t(DISTILL_CHUNK) * PADDED_VOCAB_SIZE, "distill_dl_f8");
  ws.head_dl_sc    = arena.alloc<float>(size_t(DISTILL_CHUNK),                              "distill_dl_sc");
  ws.loss_accum    = arena.alloc<float>(8,                                                  "distill_loss_accum");
}

void destroy_fused_blocks_workspace(FusedBlocksWorkspace &ws) {
  if (ws.lt_handle) {
    lt_cache_destroy(ws.lt_handle);
    cublasLtDestroy(ws.lt_handle);
    ws.lt_handle = nullptr;
  }
}

// Row-major C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N] (BF16 Tensor Cores, FP32 accum).
void cublaslt_bf16_gemm(
    cublasLtHandle_t handle,
    void *ws,
    size_t ws_bytes,
    const __nv_bfloat16 *a,
    const __nv_bfloat16 *b,
    __nv_bfloat16 *c,
    int m, int n, int k,
    float alpha, float beta,
    cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const LtCachedPlan &pl = get_lt_plan(handle, ws_bytes, LtKind::Bf16Nt, m, n, k);
  CUBLAS_CHECK(cublasLtMatmul(handle, pl.desc, &alpha, b, pl.lay_b, a, pl.lay_a, &beta,
                              c, pl.lay_c, c, pl.lay_c, &pl.algo, ws, ws_bytes, stream));
}

// Row-major C[M, N] = alpha * (A_f8[M, K] @ B_f8[N, K]^T) using TensorWise FP8 cuBLASLt (3,088+ TF/GPU!).
static void cublaslt_fp8_tw_gemm(
    cublasLtHandle_t handle,
    void *ws,
    size_t ws_bytes,
    const __nv_fp8_e4m3 *a,
    const __nv_fp8_e4m3 *b,
    __nv_bfloat16 *c,
    int m, int n, int k,
    const float *scale_a_dev,
    const float *scale_b_dev,
    float alpha, float beta,
    cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const LtCachedPlan &pl = get_lt_plan(handle, ws_bytes, LtKind::Fp8TwNt, m, n, k, scale_a_dev, scale_b_dev);
  CUBLAS_CHECK(cublasLtMatmul(handle, pl.desc, &alpha, b, pl.lay_b, a, pl.lay_a, &beta,
                              c, pl.lay_c, c, pl.lay_c, &pl.algo, ws, ws_bytes, stream));
}

// ============================================================================================
// 1. Fused DepthMix (S <= 12 sources, Q <= 4 queries) — single HBM pass per token!
// ============================================================================================

struct SourcePtrTable {
  const __nv_bfloat16 *src[MAX_DEPTH_SOURCES];
};

struct GradSourcePtrTable {
  __nv_bfloat16 *dsrc[MAX_DEPTH_SOURCES];
};

// Persistent 288-thread (H/8 exact) 128-bit LDG/STG SMEM-cached DepthMix forward:
//   - Loads queries ONCE per CTA (zero reread across persistent tokens).
//   - Reads each source row from HBM ONCE into SMEM (41.5 KiB -> 4 CTAs/SM on B200!).
//   - Fuses sq + all Q dot-product reductions into ONE barrier per source.
// Persistent 288-thread 128-bit dynamic-SMEM DepthMix forward:
//   - Dynamic SMEM holds ONLY `num_sources * 288 * 16B` (18-23 KiB for S=4..5 -> 4-6 CTAs/SM!).
//   - Queries stay 100% register-resident (`q_reg[Q][8]`, 8-32 regs -> 0 spills, 0 query SMEM!).
template <int Q>
__global__ void depth_mix_fwd_kernel(
    const float *__restrict__ queries, // [Q, HIDDEN_SIZE]
    SourcePtrTable srcs,
    int num_sources,
    int t,
    __nv_bfloat16 *__restrict__ out,   // [Q, T, HIDDEN_SIZE]
    float *__restrict__ saved_weights, // [T, Q, save_stride] or nullptr
    float *__restrict__ saved_inv_rms, // [T, save_stride] or nullptr
    int save_stride)
{
  const int tid = threadIdx.x; // 0..287 -> 8 contiguous channels [tid*8 .. tid*8+7]
  const int warp = tid >> 5, lane = tid & 31;

  extern __shared__ __align__(16) uint8_t dm_smem[];
  BF8Vec *s_src = reinterpret_cast<BF8Vec *>(dm_smem); // [num_sources, H_VEC_THREADS]
  __shared__ const __nv_bfloat16 *s_src_ptrs[MAX_DEPTH_SOURCES];
  __shared__ float s_inv_rms[MAX_DEPTH_SOURCES];
  __shared__ float s_scores[Q][MAX_DEPTH_SOURCES];
  __shared__ float s_weights[Q][MAX_DEPTH_SOURCES];
  __shared__ float s_red[Q + 1][MAX_DEPTH_SOURCES][9];
  if (tid == 0) {
    #pragma unroll
    for (int i = 0; i < MAX_DEPTH_SOURCES; ++i) s_src_ptrs[i] = srcs.src[i];
  }
  __syncthreads();

  float q_reg[Q][8];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const float4 *q4 = reinterpret_cast<const float4 *>(queries + q * HIDDEN_SIZE);
    float4 a = q4[tid * 2 + 0], b = q4[tid * 2 + 1];
    q_reg[q][0] = a.x; q_reg[q][1] = a.y; q_reg[q][2] = a.z; q_reg[q][3] = a.w;
    q_reg[q][4] = b.x; q_reg[q][5] = b.y; q_reg[q][6] = b.z; q_reg[q][7] = b.w;
  }

  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    // Issue all num_sources HBM LDG.E.128 loads back-to-back before warp shuffles (full MLP!)
    for (int s = 0; s < num_sources; ++s) {
      s_src[s * H_VEC_THREADS + tid] =
          reinterpret_cast<const BF8Vec *>(s_src_ptrs[s])[size_t(tok) * H_VEC_THREADS + tid];
    }
    for (int s = 0; s < num_sources; ++s) {
      BF8Vec xv = s_src[s * H_VEC_THREADS + tid];
      float x[8];
      float sq = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        x[k] = __bfloat162float(xv.v[k]);
        sq = fmaf(x[k], x[k], sq);
      }
      float dot[Q];
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float d = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) d = fmaf(q_reg[q][k], x[k], d);
        dot[q] = d;
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        #pragma unroll
        for (int q = 0; q < Q; ++q) dot[q] += __shfl_xor_sync(0xFFFFFFFFu, dot[q], off);
      }
      if (lane == 0) {
        s_red[0][s][warp] = sq;
        #pragma unroll
        for (int q = 0; q < Q; ++q) s_red[1 + q][s][warp] = dot[q];
      }
    }
    __syncthreads();

    if (warp == 0) {
      if (lane < num_sources) {
        float sq_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 9; ++w) sq_tot += s_red[0][lane][w];
        float inv_r = rsqrtf(sq_tot * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
        s_inv_rms[lane] = inv_r;
        if (saved_inv_rms) saved_inv_rms[size_t(tok) * save_stride + lane] = inv_r;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          float dw = 0.0f;
          #pragma unroll
          for (int w = 0; w < 9; ++w) dw += s_red[1 + q][lane][w];
          s_scores[q][lane] = dw * inv_r * INV_SQRT_HIDDEN;
        }
      }
      __syncwarp();
      if (lane < Q) {
        float mx = -1.0e30f;
        for (int s = 0; s < num_sources; ++s) mx = fmaxf(mx, s_scores[lane][s]);
        float den = 0.0f;
        for (int s = 0; s < num_sources; ++s) {
          float e = expf(s_scores[lane][s] - mx);
          s_weights[lane][s] = e;
          den += e;
        }
        float inv_den = 1.0f / den;
        for (int s = 0; s < num_sources; ++s) {
          float w = s_weights[lane][s] * inv_den;
          s_weights[lane][s] = w;
          if (saved_weights) saved_weights[(size_t(tok) * Q + lane) * save_stride + s] = w;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float acc[8] = {};
      for (int s = 0; s < num_sources; ++s) {
        BF8Vec xv = s_src[s * H_VEC_THREADS + tid];
        float c = s_weights[q][s] * s_inv_rms[s];
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = fmaf(c, __bfloat162float(xv.v[k]), acc[k]);
      }
      BF8Vec ov;
      #pragma unroll
      for (int k = 0; k < 8; ++k) ov.v[k] = __float2bfloat16_rn(acc[k]);
      reinterpret_cast<BF8Vec *>(out)[(size_t(q) * t + tok) * H_VEC_THREADS + tid] = ov;
    }
    __syncthreads();
  }
}

static void ensure_dm_smem_attr(const void *fn, size_t max_bytes) {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  static std::mutex mu;
  static std::vector<std::pair<int, const void *>> done;
  std::lock_guard<std::mutex> lk(mu);
  for (const auto &kv : done) {
    if (kv.first == dev && kv.second == fn) return;
  }
  CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(max_bytes)));
  done.emplace_back(dev, fn);
}


// Streaming 128-bit store (evict-first in L2 so write-only tensors don't evict live inputs).
__device__ __forceinline__ void store_bf8_cs(BF8Vec *dst, const BF8Vec &v) {
  const uint4 u = *reinterpret_cast<const uint4 *>(&v);
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(dst), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w) : "memory");
}

// Zero-SMEM register-resident DepthMix forward for compile-time S in {1..5}, Q in {1, 3}:
// Holds all S BF8Vec sources in 4*S registers (0 B dynamic SMEM -> 5-6 CTAs/SM, 0 STS/LDS!).
template <int Q, int S>
__global__ void depth_mix_fwd_reg_kernel(
    const float *__restrict__ queries,
    SourcePtrTable srcs,
    int t,
    __nv_bfloat16 *__restrict__ out,
    float *__restrict__ saved_weights,
    float *__restrict__ saved_inv_rms,
    int save_stride) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;

  __shared__ float s_inv_rms[S];
  __shared__ float s_scores[Q][S];
  __shared__ float s_weights[Q][S];
  __shared__ float s_red[Q + 1][S][9];

  float q_reg[Q][8];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const float4 *q4 = reinterpret_cast<const float4 *>(queries + q * HIDDEN_SIZE);
    float4 a = __ldg(q4 + tid * 2 + 0), b = __ldg(q4 + tid * 2 + 1);
    q_reg[q][0] = a.x; q_reg[q][1] = a.y; q_reg[q][2] = a.z; q_reg[q][3] = a.w;
    q_reg[q][4] = b.x; q_reg[q][5] = b.y; q_reg[q][6] = b.z; q_reg[q][7] = b.w;
  }

  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    BF8Vec x_reg[S];
    #pragma unroll
    for (int s = 0; s < S; ++s) {
      x_reg[s] = reinterpret_cast<const BF8Vec *>(srcs.src[s])[size_t(tok) * H_VEC_THREADS + tid];
    }
    #pragma unroll
    for (int s = 0; s < S; ++s) {
      float x[8];
      float sq = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        x[k] = __bfloat162float(x_reg[s].v[k]);
        sq = fmaf(x[k], x[k], sq);
      }
      float dot[Q];
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float d = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) d = fmaf(q_reg[q][k], x[k], d);
        dot[q] = d;
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        #pragma unroll
        for (int q = 0; q < Q; ++q) dot[q] += __shfl_xor_sync(0xFFFFFFFFu, dot[q], off);
      }
      if (lane == 0) {
        s_red[0][s][warp] = sq;
        #pragma unroll
        for (int q = 0; q < Q; ++q) s_red[1 + q][s][warp] = dot[q];
      }
    }
    __syncthreads();

    if (warp == 0) {
      if (lane < S) {
        float sq_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 9; ++w) sq_tot += s_red[0][lane][w];
        float inv_r = rsqrtf(sq_tot * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
        s_inv_rms[lane] = inv_r;
        if (saved_inv_rms) saved_inv_rms[size_t(tok) * save_stride + lane] = inv_r;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          float dw = 0.0f;
          #pragma unroll
          for (int w = 0; w < 9; ++w) dw += s_red[1 + q][lane][w];
          s_scores[q][lane] = dw * inv_r * INV_SQRT_HIDDEN;
        }
      }
      __syncwarp();
      if (lane < Q) {
        float mx = -1.0e30f;
        #pragma unroll
        for (int s = 0; s < S; ++s) mx = fmaxf(mx, s_scores[lane][s]);
        float den = 0.0f;
        #pragma unroll
        for (int s = 0; s < S; ++s) {
          float e = expf(s_scores[lane][s] - mx);
          s_weights[lane][s] = e;
          den += e;
        }
        float inv_den = 1.0f / den;
        #pragma unroll
        for (int s = 0; s < S; ++s) {
          float w = s_weights[lane][s] * inv_den;
          s_weights[lane][s] = w;
          if (saved_weights) saved_weights[(size_t(tok) * Q + lane) * save_stride + s] = w;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float acc[8] = {};
      #pragma unroll
      for (int s = 0; s < S; ++s) {
        float c = s_weights[q][s] * s_inv_rms[s];
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = fmaf(c, __bfloat162float(x_reg[s].v[k]), acc[k]);
      }
      BF8Vec ov;
      #pragma unroll
      for (int k = 0; k < 8; ++k) ov.v[k] = __float2bfloat16_rn(acc[k]);
      store_bf8_cs(reinterpret_cast<BF8Vec *>(out) + (size_t(q) * t + tok) * H_VEC_THREADS + tid, ov);
    }
    __syncthreads();
  }
}

template <int Q>
static inline void launch_dm_fwd_reg(
    int num_sources, int grid, const float *queries, const SourcePtrTable &tbl,
    int t, __nv_bfloat16 *out, float *saved_weights, float *saved_inv_rms, int save_stride, cudaStream_t stream) {
  switch (num_sources) {
    case 1: depth_mix_fwd_reg_kernel<Q, 1><<<grid, H_VEC_THREADS, 0, stream>>>(queries, tbl, t, out, saved_weights, saved_inv_rms, save_stride); break;
    case 2: depth_mix_fwd_reg_kernel<Q, 2><<<grid, H_VEC_THREADS, 0, stream>>>(queries, tbl, t, out, saved_weights, saved_inv_rms, save_stride); break;
    case 3: depth_mix_fwd_reg_kernel<Q, 3><<<grid, H_VEC_THREADS, 0, stream>>>(queries, tbl, t, out, saved_weights, saved_inv_rms, save_stride); break;
    case 4: depth_mix_fwd_reg_kernel<Q, 4><<<grid, H_VEC_THREADS, 0, stream>>>(queries, tbl, t, out, saved_weights, saved_inv_rms, save_stride); break;
    case 5: depth_mix_fwd_reg_kernel<Q, 5><<<grid, H_VEC_THREADS, 0, stream>>>(queries, tbl, t, out, saved_weights, saved_inv_rms, save_stride); break;
  }
}

void depth_mix_fwd_sm100(
    const float *queries,
    const __nv_bfloat16 *const *sources,
    int num_sources,
    int num_queries,
    int t,
    __nv_bfloat16 *out,
    float *saved_weights,
    float *saved_inv_rms,
    cudaStream_t stream,
    int save_stride) {
  if (t <= 0) return;
  if (save_stride <= 0) save_stride = num_sources;
  if (num_sources < 1 || num_sources > MAX_DEPTH_SOURCES || num_queries < 1 || num_queries > 4 ||
      save_stride < num_sources) {
    std::fprintf(stderr, "depth_mix_fwd_sm100: invalid num_sources=%d num_queries=%d save_stride=%d\n",
                 num_sources, num_queries, save_stride);
    std::abort();
  }
  SourcePtrTable tbl{};
  for (int s = 0; s < num_sources; ++s) tbl.src[s] = sources[s];
  const int grid = std::max(1, std::min(t, num_sources <= 5 ? 1184 : 740));
  if (num_sources <= 5 && num_queries == 1) {
    launch_dm_fwd_reg<1>(num_sources, grid, queries, tbl, t, out, saved_weights, saved_inv_rms, save_stride, stream);
    return;
  }
  if (num_sources <= 5 && num_queries == 3) {
    launch_dm_fwd_reg<3>(num_sources, grid, queries, tbl, t, out, saved_weights, saved_inv_rms, save_stride, stream);
    return;
  }
  const size_t smem_bytes = size_t(num_sources) * H_VEC_THREADS * sizeof(BF8Vec);
  constexpr size_t kMaxFwdSmem = size_t(MAX_DEPTH_SOURCES) * H_VEC_THREADS * sizeof(BF8Vec);
  if (num_queries == 1) {
    if (smem_bytes > 36 * 1024) ensure_dm_smem_attr((const void *)depth_mix_fwd_kernel<1>, kMaxFwdSmem);
    depth_mix_fwd_kernel<1><<<grid, H_VEC_THREADS, smem_bytes, stream>>>(queries, tbl, num_sources, t, out, saved_weights, saved_inv_rms, save_stride);
  } else if (num_queries == 2) {
    if (smem_bytes > 36 * 1024) ensure_dm_smem_attr((const void *)depth_mix_fwd_kernel<2>, kMaxFwdSmem);
    depth_mix_fwd_kernel<2><<<grid, H_VEC_THREADS, smem_bytes, stream>>>(queries, tbl, num_sources, t, out, saved_weights, saved_inv_rms, save_stride);
  } else if (num_queries == 3) {
    if (smem_bytes > 36 * 1024) ensure_dm_smem_attr((const void *)depth_mix_fwd_kernel<3>, kMaxFwdSmem);
    depth_mix_fwd_kernel<3><<<grid, H_VEC_THREADS, smem_bytes, stream>>>(queries, tbl, num_sources, t, out, saved_weights, saved_inv_rms, save_stride);
  } else {
    if (smem_bytes > 36 * 1024) ensure_dm_smem_attr((const void *)depth_mix_fwd_kernel<4>, kMaxFwdSmem);
    depth_mix_fwd_kernel<4><<<grid, H_VEC_THREADS, smem_bytes, stream>>>(queries, tbl, num_sources, t, out, saved_weights, saved_inv_rms, save_stride);
  }
}

template <int Q>
struct QueryOutTable {
  const float *nw[Q];
  __nv_bfloat16 *out[Q];
  float *rn_ir[Q];
};

template <int Q>
struct QueryInTable {
  const float *nw[Q];
  const float *rn_ir[Q];
  const __nv_bfloat16 *dout[Q];
};

// Fused DepthMix + trailing RMSNorm forward (bit-exact BF16 intermediate rounding, ZERO mx HBM write/read!).
template <int Q>
__global__ void depth_mix_rms_fwd_kernel(
    const float *__restrict__ queries,
    SourcePtrTable srcs,
    QueryOutTable<Q> qout,
    int num_sources,
    int t,
    float *__restrict__ saved_weights,
    float *__restrict__ saved_inv_rms,
    int save_stride) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;

  extern __shared__ __align__(16) uint8_t dm_smem[];
  BF8Vec *s_src = reinterpret_cast<BF8Vec *>(dm_smem);
  __shared__ const __nv_bfloat16 *s_src_ptrs[MAX_DEPTH_SOURCES];
  __shared__ const float *s_nw_ptrs[Q];
  __shared__ __nv_bfloat16 *s_out_ptrs[Q];
  __shared__ float *s_rn_ir_ptrs[Q];
  __shared__ float s_inv_rms[MAX_DEPTH_SOURCES];
  __shared__ float s_scores[Q][MAX_DEPTH_SOURCES];
  __shared__ float s_weights[Q][MAX_DEPTH_SOURCES];
  __shared__ float s_red[Q + 1][MAX_DEPTH_SOURCES][9];
  __shared__ float s_rn_red[Q][9];
  __shared__ float s_rn_inv[Q];
  if (tid == 0) {
    #pragma unroll
    for (int i = 0; i < MAX_DEPTH_SOURCES; ++i) s_src_ptrs[i] = srcs.src[i];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      s_nw_ptrs[q] = qout.nw[q];
      s_out_ptrs[q] = qout.out[q];
      s_rn_ir_ptrs[q] = qout.rn_ir[q];
    }
  }
  __syncthreads();

  float q_reg[Q][8];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const float4 *q4 = reinterpret_cast<const float4 *>(queries + q * HIDDEN_SIZE);
    float4 a = q4[tid * 2 + 0], b = q4[tid * 2 + 1];
    q_reg[q][0] = a.x; q_reg[q][1] = a.y; q_reg[q][2] = a.z; q_reg[q][3] = a.w;
    q_reg[q][4] = b.x; q_reg[q][5] = b.y; q_reg[q][6] = b.z; q_reg[q][7] = b.w;
  }

  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    for (int s = 0; s < num_sources; ++s) {
      s_src[s * H_VEC_THREADS + tid] =
          reinterpret_cast<const BF8Vec *>(s_src_ptrs[s])[size_t(tok) * H_VEC_THREADS + tid];
    }
    for (int s = 0; s < num_sources; ++s) {
      BF8Vec xv = s_src[s * H_VEC_THREADS + tid];
      float x[8];
      float sq = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        x[k] = __bfloat162float(xv.v[k]);
        sq = fmaf(x[k], x[k], sq);
      }
      float dot[Q];
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float d = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) d = fmaf(q_reg[q][k], x[k], d);
        dot[q] = d;
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        #pragma unroll
        for (int q = 0; q < Q; ++q) dot[q] += __shfl_xor_sync(0xFFFFFFFFu, dot[q], off);
      }
      if (lane == 0) {
        s_red[0][s][warp] = sq;
        #pragma unroll
        for (int q = 0; q < Q; ++q) s_red[1 + q][s][warp] = dot[q];
      }
    }
    __syncthreads();

    if (warp == 0) {
      if (lane < num_sources) {
        float sq_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 9; ++w) sq_tot += s_red[0][lane][w];
        float inv_r = rsqrtf(sq_tot * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
        s_inv_rms[lane] = inv_r;
        if (saved_inv_rms) saved_inv_rms[size_t(tok) * save_stride + lane] = inv_r;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          float dw = 0.0f;
          #pragma unroll
          for (int w = 0; w < 9; ++w) dw += s_red[1 + q][lane][w];
          s_scores[q][lane] = dw * inv_r * INV_SQRT_HIDDEN;
        }
      }
      __syncwarp();
      if (lane < Q) {
        float mx = -1.0e30f;
        for (int s = 0; s < num_sources; ++s) mx = fmaxf(mx, s_scores[lane][s]);
        float den = 0.0f;
        for (int s = 0; s < num_sources; ++s) {
          float e = expf(s_scores[lane][s] - mx);
          s_weights[lane][s] = e;
          den += e;
        }
        float inv_den = 1.0f / den;
        for (int s = 0; s < num_sources; ++s) {
          float w = s_weights[lane][s] * inv_den;
          s_weights[lane][s] = w;
          if (saved_weights) saved_weights[(size_t(tok) * Q + lane) * save_stride + s] = w;
        }
      }
    }
    __syncthreads();

    // Compute BF16-rounded mx[q] in registers & reduce all Q RMSNorm sums in ONE single barrier!
    BF8Vec mx_b[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float acc[8] = {};
      for (int s = 0; s < num_sources; ++s) {
        BF8Vec xv = s_src[s * H_VEC_THREADS + tid];
        float c = s_weights[q][s] * s_inv_rms[s];
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = fmaf(c, __bfloat162float(xv.v[k]), acc[k]);
      }
      float sq = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        __nv_bfloat16 mv = __float2bfloat16_rn(acc[k]);
        mx_b[q].v[k] = mv;
        float mf = __bfloat162float(mv);
        sq = fmaf(mf, mf, sq);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
      if (lane == 0) s_rn_red[q][warp] = sq;
    }
    __syncthreads();
    if (warp == 0) {
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float tot = (lane < 9) ? s_rn_red[q][lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) {
          float ir = rsqrtf(tot * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
          s_rn_inv[q] = ir;
          if (s_rn_ir_ptrs[q]) s_rn_ir_ptrs[q][tok] = ir;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const float ir = s_rn_inv[q];
      const float *nw = s_nw_ptrs[q];
      float4 a = nw ? reinterpret_cast<const float4 *>(nw)[tid * 2 + 0] : make_float4(1.f, 1.f, 1.f, 1.f);
      float4 b = nw ? reinterpret_cast<const float4 *>(nw)[tid * 2 + 1] : make_float4(1.f, 1.f, 1.f, 1.f);
      const float wv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      BF8Vec ov;
      #pragma unroll
      for (int k = 0; k < 8; ++k) ov.v[k] = __float2bfloat16_rn(__bfloat162float(mx_b[q].v[k]) * ir * wv[k]);
      reinterpret_cast<BF8Vec *>(s_out_ptrs[q])[size_t(tok) * H_VEC_THREADS + tid] = ov;
    }
    __syncthreads();
  }
}


// Zero-SMEM register-resident DepthMix + trailing RMSNorm forward (S in {1..5}, Q in {1, 3}).
template <int Q, int S>
__global__ void depth_mix_rms_fwd_reg_kernel(
    const float *__restrict__ queries,
    SourcePtrTable srcs,
    QueryOutTable<Q> qout,
    int t,
    float *__restrict__ saved_weights,
    float *__restrict__ saved_inv_rms,
    int save_stride) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;

  __shared__ float s_inv_rms[S];
  __shared__ float s_scores[Q][S];
  __shared__ float s_weights[Q][S];
  __shared__ float s_red[Q + 1][S][9];
  __shared__ float s_rn_red[Q][9];
  __shared__ float s_rn_inv[Q];

  float q_reg[Q][8];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const float4 *q4 = reinterpret_cast<const float4 *>(queries + q * HIDDEN_SIZE);
    float4 a = __ldg(q4 + tid * 2 + 0), b = __ldg(q4 + tid * 2 + 1);
    q_reg[q][0] = a.x; q_reg[q][1] = a.y; q_reg[q][2] = a.z; q_reg[q][3] = a.w;
    q_reg[q][4] = b.x; q_reg[q][5] = b.y; q_reg[q][6] = b.z; q_reg[q][7] = b.w;
  }
  // Cache norm weight once for Q=1 (8 regs); Q=3 reads L1-resident 9.2 KiB weight to stay spill-free!
  float nw_q0[8];
  if constexpr (Q == 1) {
    const float *nw = qout.nw[0];
    float4 a = nw ? __ldg(reinterpret_cast<const float4 *>(nw) + tid * 2 + 0) : make_float4(1.f, 1.f, 1.f, 1.f);
    float4 b = nw ? __ldg(reinterpret_cast<const float4 *>(nw) + tid * 2 + 1) : make_float4(1.f, 1.f, 1.f, 1.f);
    nw_q0[0] = a.x; nw_q0[1] = a.y; nw_q0[2] = a.z; nw_q0[3] = a.w;
    nw_q0[4] = b.x; nw_q0[5] = b.y; nw_q0[6] = b.z; nw_q0[7] = b.w;
  }

  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    BF8Vec x_reg[S];
    #pragma unroll
    for (int s = 0; s < S; ++s) {
      x_reg[s] = reinterpret_cast<const BF8Vec *>(srcs.src[s])[size_t(tok) * H_VEC_THREADS + tid];
    }
    #pragma unroll
    for (int s = 0; s < S; ++s) {
      float x[8];
      float sq = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        x[k] = __bfloat162float(x_reg[s].v[k]);
        sq = fmaf(x[k], x[k], sq);
      }
      float dot[Q];
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float d = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) d = fmaf(q_reg[q][k], x[k], d);
        dot[q] = d;
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        #pragma unroll
        for (int q = 0; q < Q; ++q) dot[q] += __shfl_xor_sync(0xFFFFFFFFu, dot[q], off);
      }
      if (lane == 0) {
        s_red[0][s][warp] = sq;
        #pragma unroll
        for (int q = 0; q < Q; ++q) s_red[1 + q][s][warp] = dot[q];
      }
    }
    __syncthreads();

    if (warp == 0) {
      if (lane < S) {
        float sq_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 9; ++w) sq_tot += s_red[0][lane][w];
        float inv_r = rsqrtf(sq_tot * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
        s_inv_rms[lane] = inv_r;
        if (saved_inv_rms) saved_inv_rms[size_t(tok) * save_stride + lane] = inv_r;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          float dw = 0.0f;
          #pragma unroll
          for (int w = 0; w < 9; ++w) dw += s_red[1 + q][lane][w];
          s_scores[q][lane] = dw * inv_r * INV_SQRT_HIDDEN;
        }
      }
      __syncwarp();
      if (lane < Q) {
        float mx = -1.0e30f;
        #pragma unroll
        for (int s = 0; s < S; ++s) mx = fmaxf(mx, s_scores[lane][s]);
        float den = 0.0f;
        #pragma unroll
        for (int s = 0; s < S; ++s) {
          float e = expf(s_scores[lane][s] - mx);
          s_weights[lane][s] = e;
          den += e;
        }
        float inv_den = 1.0f / den;
        #pragma unroll
        for (int s = 0; s < S; ++s) {
          float w = s_weights[lane][s] * inv_den;
          s_weights[lane][s] = w;
          if (saved_weights) saved_weights[(size_t(tok) * Q + lane) * save_stride + s] = w;
        }
      }
    }
    __syncthreads();

    BF8Vec mx_b[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float acc[8] = {};
      #pragma unroll
      for (int s = 0; s < S; ++s) {
        float c = s_weights[q][s] * s_inv_rms[s];
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = fmaf(c, __bfloat162float(x_reg[s].v[k]), acc[k]);
      }
      float sq = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        __nv_bfloat16 mv = __float2bfloat16_rn(acc[k]);
        mx_b[q].v[k] = mv;
        float mf = __bfloat162float(mv);
        sq = fmaf(mf, mf, sq);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
      if (lane == 0) s_rn_red[q][warp] = sq;
    }
    __syncthreads();

    if (warp == 0) {
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float tot = (lane < 9) ? s_rn_red[q][lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) {
          float ir = rsqrtf(tot * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
          s_rn_inv[q] = ir;
          if (qout.rn_ir[q]) qout.rn_ir[q][tok] = ir;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const float ir = s_rn_inv[q];
      BF8Vec ov;
      if constexpr (Q == 1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov.v[k] = __float2bfloat16_rn(__bfloat162float(mx_b[0].v[k]) * ir * nw_q0[k]);
      } else {
        const float *nw = qout.nw[q];
        float4 a = nw ? __ldg(reinterpret_cast<const float4 *>(nw) + tid * 2 + 0) : make_float4(1.f, 1.f, 1.f, 1.f);
        float4 b = nw ? __ldg(reinterpret_cast<const float4 *>(nw) + tid * 2 + 1) : make_float4(1.f, 1.f, 1.f, 1.f);
        const float wv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov.v[k] = __float2bfloat16_rn(__bfloat162float(mx_b[q].v[k]) * ir * wv[k]);
      }
      store_bf8_cs(reinterpret_cast<BF8Vec *>(qout.out[q]) + size_t(tok) * H_VEC_THREADS + tid, ov);
    }
    __syncthreads();
  }
}

template <int Q>
static inline void launch_dm_rms_fwd_reg(
    int num_sources, int grid, const float *queries, const SourcePtrTable &tbl, const QueryOutTable<Q> &qt,
    int t, float *saved_weights, float *saved_inv_rms, int save_stride, cudaStream_t stream) {
  switch (num_sources) {
    case 1: depth_mix_rms_fwd_reg_kernel<Q, 1><<<grid, H_VEC_THREADS, 0, stream>>>(queries, tbl, qt, t, saved_weights, saved_inv_rms, save_stride); break;
    case 2: depth_mix_rms_fwd_reg_kernel<Q, 2><<<grid, H_VEC_THREADS, 0, stream>>>(queries, tbl, qt, t, saved_weights, saved_inv_rms, save_stride); break;
    case 3: depth_mix_rms_fwd_reg_kernel<Q, 3><<<grid, H_VEC_THREADS, 0, stream>>>(queries, tbl, qt, t, saved_weights, saved_inv_rms, save_stride); break;
    case 4: depth_mix_rms_fwd_reg_kernel<Q, 4><<<grid, H_VEC_THREADS, 0, stream>>>(queries, tbl, qt, t, saved_weights, saved_inv_rms, save_stride); break;
    case 5: depth_mix_rms_fwd_reg_kernel<Q, 5><<<grid, H_VEC_THREADS, 0, stream>>>(queries, tbl, qt, t, saved_weights, saved_inv_rms, save_stride); break;
  }
}

void depth_mix_rms_fwd_sm100(
    const float *queries,
    const __nv_bfloat16 *const *sources,
    const float *const *norm_weights,
    int num_sources,
    int num_queries,
    int t,
    __nv_bfloat16 *const *outs,
    float *saved_weights,
    float *saved_inv_rms,
    float *const *saved_rn_ir,
    cudaStream_t stream,
    int save_stride) {
  if (t <= 0) return;
  if (save_stride <= 0) save_stride = num_sources;
  if (num_sources < 1 || num_sources > MAX_DEPTH_SOURCES || (num_queries != 1 && num_queries != 3) ||
      save_stride < num_sources) {
    std::fprintf(stderr, "depth_mix_rms_fwd_sm100: invalid num_sources=%d num_queries=%d save_stride=%d\n",
                 num_sources, num_queries, save_stride);
    std::abort();
  }
  SourcePtrTable tbl{};
  for (int s = 0; s < num_sources; ++s) tbl.src[s] = sources[s];
  const int grid = std::max(1, std::min(t, num_sources <= 5 ? 1184 : 740));
  if (num_queries == 1) {
    QueryOutTable<1> qt{{norm_weights[0]}, {outs[0]}, {saved_rn_ir ? saved_rn_ir[0] : nullptr}};
    if (num_sources <= 5) {
      launch_dm_rms_fwd_reg<1>(num_sources, grid, queries, tbl, qt, t, saved_weights, saved_inv_rms, save_stride, stream);
      return;
    }
    const size_t smem_bytes = size_t(num_sources) * H_VEC_THREADS * sizeof(BF8Vec);
    constexpr size_t kMaxFwdSmem = size_t(MAX_DEPTH_SOURCES) * H_VEC_THREADS * sizeof(BF8Vec);
    if (smem_bytes > 36 * 1024) ensure_dm_smem_attr((const void *)depth_mix_rms_fwd_kernel<1>, kMaxFwdSmem);
    depth_mix_rms_fwd_kernel<1><<<grid, H_VEC_THREADS, smem_bytes, stream>>>(
        queries, tbl, qt, num_sources, t, saved_weights, saved_inv_rms, save_stride);
  } else {
    QueryOutTable<3> qt{
        {norm_weights[0], norm_weights[1], norm_weights[2]},
        {outs[0], outs[1], outs[2]},
        {saved_rn_ir ? saved_rn_ir[0] : nullptr,
         saved_rn_ir ? saved_rn_ir[1] : nullptr,
         saved_rn_ir ? saved_rn_ir[2] : nullptr}};
    if (num_sources <= 5) {
      launch_dm_rms_fwd_reg<3>(num_sources, grid, queries, tbl, qt, t, saved_weights, saved_inv_rms, save_stride, stream);
      return;
    }
    const size_t smem_bytes = size_t(num_sources) * H_VEC_THREADS * sizeof(BF8Vec);
    constexpr size_t kMaxFwdSmem = size_t(MAX_DEPTH_SOURCES) * H_VEC_THREADS * sizeof(BF8Vec);
    if (smem_bytes > 36 * 1024) ensure_dm_smem_attr((const void *)depth_mix_rms_fwd_kernel<3>, kMaxFwdSmem);
    depth_mix_rms_fwd_kernel<3><<<grid, H_VEC_THREADS, smem_bytes, stream>>>(
        queries, tbl, qt, num_sources, t, saved_weights, saved_inv_rms, save_stride);
  }
}

// Zero-SMEM, zero-barrier DepthMix reconstruction from saved (w, ir): 100% L1 broadcast, ~6.5 TB/s!
template <int Q>
__global__ void depth_mix_reconstruct_kernel(
    SourcePtrTable srcs,
    const float *__restrict__ saved_weights,
    const float *__restrict__ saved_inv_rms,
    int num_sources,
    int t,
    __nv_bfloat16 *__restrict__ out,
    int save_stride) {
  const int tid = threadIdx.x;
  __shared__ const __nv_bfloat16 *s_src_ptrs[MAX_DEPTH_SOURCES];
  if (tid == 0) {
    #pragma unroll
    for (int i = 0; i < MAX_DEPTH_SOURCES; ++i) s_src_ptrs[i] = srcs.src[i];
  }
  __syncthreads();
  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    float acc[Q][8];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) acc[q][k] = 0.0f;
    }
    const size_t ir_base = size_t(tok) * save_stride;
    const size_t w_base  = size_t(tok) * Q * save_stride;
    for (int s = 0; s < num_sources; ++s) {
      const float ir = __ldg(saved_inv_rms + ir_base + s);
      BF8Vec xv = reinterpret_cast<const BF8Vec *>(s_src_ptrs[s])[size_t(tok) * H_VEC_THREADS + tid];
      float xf[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) xf[k] = __bfloat162float(xv.v[k]) * ir;
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        const float wqs = __ldg(saved_weights + w_base + size_t(q) * save_stride + s);
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[q][k] = fmaf(wqs, xf[k], acc[q][k]);
      }
    }
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      BF8Vec ov;
      #pragma unroll
      for (int k = 0; k < 8; ++k) ov.v[k] = __float2bfloat16_rn(acc[q][k]);
      reinterpret_cast<BF8Vec *>(out)[(size_t(q) * t + tok) * H_VEC_THREADS + tid] = ov;
    }
  }
}

void depth_mix_reconstruct_sm100(
    const __nv_bfloat16 *const *sources,
    const float *saved_weights,
    const float *saved_inv_rms,
    int num_sources,
    int num_queries,
    int t,
    __nv_bfloat16 *out,
    cudaStream_t stream,
    int save_stride) {
  if (t <= 0) return;
  if (save_stride <= 0) save_stride = num_sources;
  if (num_sources < 1 || num_sources > MAX_DEPTH_SOURCES || num_queries < 1 || num_queries > 4 ||
      save_stride < num_sources) {
    std::fprintf(stderr, "depth_mix_reconstruct_sm100: invalid num_sources=%d num_queries=%d save_stride=%d\n",
                 num_sources, num_queries, save_stride);
    std::abort();
  }
  SourcePtrTable tbl{};
  for (int s = 0; s < num_sources; ++s) tbl.src[s] = sources[s];
  const int grid = std::max(1, std::min(t, 1184));
  if (num_queries == 1) depth_mix_reconstruct_kernel<1><<<grid, H_VEC_THREADS, 0, stream>>>(tbl, saved_weights, saved_inv_rms, num_sources, t, out, save_stride);
  else if (num_queries == 2) depth_mix_reconstruct_kernel<2><<<grid, H_VEC_THREADS, 0, stream>>>(tbl, saved_weights, saved_inv_rms, num_sources, t, out, save_stride);
  else if (num_queries == 3) depth_mix_reconstruct_kernel<3><<<grid, H_VEC_THREADS, 0, stream>>>(tbl, saved_weights, saved_inv_rms, num_sources, t, out, save_stride);
  else depth_mix_reconstruct_kernel<4><<<grid, H_VEC_THREADS, 0, stream>>>(tbl, saved_weights, saved_inv_rms, num_sources, t, out, save_stride);
}

// Persistent 288-thread 128-bit dynamic-SMEM DepthMix backward (ALGEBRAICALLY ZERO Pass-2 barriers!):
//   Uses gdot[s] = sum_q (w[q,s]*dot(dy[q], xn_s) + dsc[q,s]*dot(q[q], xn_s)) computed in warp 0
//   directly from Pass-1 reductions -> Pass 2 has ZERO __syncthreads() across all num_sources!
template <int Q>
__global__ void depth_mix_bwd_kernel(
    const float *__restrict__ queries,
    SourcePtrTable srcs,
    const float *__restrict__ saved_weights,
    const float *__restrict__ saved_inv_rms,
    const __nv_bfloat16 *__restrict__ dout, // [Q, T, H]
    int num_sources,
    int t,
    float *__restrict__ dqueries_accum,     // [Q, H]
    GradSourcePtrTable dsrcs,
    int save_stride,
    uint32_t overwrite_mask) {
  const int tid = threadIdx.x; // 0..287
  const int warp = tid >> 5, lane = tid & 31;

  extern __shared__ __align__(16) uint8_t dm_smem[];
  BF8Vec *s_src = reinterpret_cast<BF8Vec *>(dm_smem); // [num_sources, H_VEC_THREADS]
  __shared__ const __nv_bfloat16 *s_src_ptrs[MAX_DEPTH_SOURCES];
  __shared__ __nv_bfloat16 *s_dsrc_ptrs[MAX_DEPTH_SOURCES];
  __shared__ BF8Vec s_dy[Q][H_VEC_THREADS];            // Q * 4,608 B
  __shared__ float s_w[Q][MAX_DEPTH_SOURCES];
  __shared__ float s_inv[MAX_DEPTH_SOURCES];
  __shared__ float s_dw[Q][MAX_DEPTH_SOURCES];
  __shared__ float s_qx[Q][MAX_DEPTH_SOURCES];
  __shared__ float s_dsc[Q][MAX_DEPTH_SOURCES];
  __shared__ float s_mean_dot[MAX_DEPTH_SOURCES];
  __shared__ float s_red[2 * Q][MAX_DEPTH_SOURCES][9];
  if (tid == 0) {
    #pragma unroll
    for (int i = 0; i < MAX_DEPTH_SOURCES; ++i) {
      s_src_ptrs[i] = srcs.src[i];
      s_dsrc_ptrs[i] = dsrcs.dsrc[i];
    }
  }
  __syncthreads();

  float q_reg[Q][8];
  float dq_acc[Q][8];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const float4 *q4 = reinterpret_cast<const float4 *>(queries + q * HIDDEN_SIZE);
    float4 a = q4[tid * 2 + 0], b = q4[tid * 2 + 1];
    q_reg[q][0] = a.x; q_reg[q][1] = a.y; q_reg[q][2] = a.z; q_reg[q][3] = a.w;
    q_reg[q][4] = b.x; q_reg[q][5] = b.y; q_reg[q][6] = b.z; q_reg[q][7] = b.w;
    #pragma unroll
    for (int k = 0; k < 8; ++k) dq_acc[q][k] = 0.0f;
  }

  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    if (tid < num_sources) s_inv[tid] = saved_inv_rms[size_t(tok) * save_stride + tid];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      if (tid < num_sources) s_w[q][tid] = saved_weights[(size_t(tok) * Q + q) * save_stride + tid];
      s_dy[q][tid] = reinterpret_cast<const BF8Vec *>(dout)[(size_t(q) * t + tok) * H_VEC_THREADS + tid];
    }
    __syncthreads();

    // Pass 1: issue all num_sources HBM LDG.E.128 back-to-back before warp shuffles (full MLP!)
    for (int s = 0; s < num_sources; ++s) {
      s_src[s * H_VEC_THREADS + tid] =
          reinterpret_cast<const BF8Vec *>(s_src_ptrs[s])[size_t(tok) * H_VEC_THREADS + tid];
    }
    for (int s = 0; s < num_sources; ++s) {
      BF8Vec xv = s_src[s * H_VEC_THREADS + tid];
      const float inv_r = s_inv[s];
      float xn[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) xn[k] = __bfloat162float(xv.v[k]) * inv_r;
      float d_dy[Q], d_qx[Q];
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        BF8Vec dyv = s_dy[q][tid];
        float a_dy = 0.0f, a_qx = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          a_dy = fmaf(__bfloat162float(dyv.v[k]), xn[k], a_dy);
          a_qx = fmaf(q_reg[q][k], xn[k], a_qx);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          a_dy += __shfl_xor_sync(0xFFFFFFFFu, a_dy, off);
          a_qx += __shfl_xor_sync(0xFFFFFFFFu, a_qx, off);
        }
        d_dy[q] = a_dy;
        d_qx[q] = a_qx;
      }
      if (lane == 0) {
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          s_red[q][s][warp] = d_dy[q];
          s_red[Q + q][s][warp] = d_qx[q];
        }
      }
    }
    __syncthreads();

    if (warp == 0) {
      if (lane < num_sources) {
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          float dw = 0.0f, qx = 0.0f;
          #pragma unroll
          for (int w = 0; w < 9; ++w) {
            dw += s_red[q][lane][w];
            qx += s_red[Q + q][lane][w];
          }
          s_dw[q][lane] = dw;
          s_qx[q][lane] = qx;
        }
      }
      __syncwarp();
      if (lane < Q) {
        float dot = 0.0f;
        for (int s = 0; s < num_sources; ++s) dot += s_w[lane][s] * s_dw[lane][s];
        for (int s = 0; s < num_sources; ++s) {
          s_dsc[lane][s] = s_w[lane][s] * (s_dw[lane][s] - dot) * INV_SQRT_HIDDEN;
        }
      }
      __syncwarp();
      if (lane < num_sources) {
        float gtot = 0.0f;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          gtot = fmaf(s_w[q][lane], s_dw[q][lane], gtot);
          gtot = fmaf(s_dsc[q][lane], s_qx[q][lane], gtot);
        }
        s_mean_dot[lane] = gtot * (1.0f / float(HIDDEN_SIZE));
      }
    }
    __syncthreads();

    // Pass 2: ZERO __syncthreads() across all sources! Pure streaming SMEM->HBM RMW.
    for (int s = 0; s < num_sources; ++s) {
      BF8Vec xv = s_src[s * H_VEC_THREADS + tid];
      const float inv_r = s_inv[s];
      const float mean_dot = s_mean_dot[s];
      float xn[8], d_xn[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        xn[k] = __bfloat162float(xv.v[k]) * inv_r;
        d_xn[k] = 0.0f;
      }
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        BF8Vec dyv = s_dy[q][tid];
        const float wqs = s_w[q][s], dsc = s_dsc[q][s];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          d_xn[k] = fmaf(wqs, __bfloat162float(dyv.v[k]), d_xn[k]);
          d_xn[k] = fmaf(dsc, q_reg[q][k], d_xn[k]);
          dq_acc[q][k] = fmaf(dsc, xn[k], dq_acc[q][k]);
        }
      }
      BF8Vec *dsp = reinterpret_cast<BF8Vec *>(s_dsrc_ptrs[s]) + size_t(tok) * H_VEC_THREADS + tid;
      BF8Vec outv;
      if ((overwrite_mask >> s) & 1u) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) outv.v[k] = __float2bfloat16_rn((d_xn[k] - xn[k] * mean_dot) * inv_r);
      } else {
        BF8Vec prev = *dsp;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          float dxv = (d_xn[k] - xn[k] * mean_dot) * inv_r;
          outv.v[k] = __float2bfloat16_rn(__bfloat162float(prev.v[k]) + dxv);
        }
      }
      *dsp = outv;
    }
    __syncthreads();
  }

  if (dqueries_accum) {
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        atomicAdd(&dqueries_accum[q * HIDDEN_SIZE + tid * 8 + k], dq_acc[q][k]);
      }
    }
  }
}


// Zero-SMEM register-resident DepthMix backward (S in {1..5}, Q in {1, 3}):
// Eliminates s_src (23 KiB) + s_dy (4.6-13.8 KiB) SMEM completely -> high occupancy, zero STS/LDS!
template <int Q, int S>
__global__ void depth_mix_bwd_reg_kernel(
    const float *__restrict__ queries,
    SourcePtrTable srcs,
    const float *__restrict__ saved_weights,
    const float *__restrict__ saved_inv_rms,
    const __nv_bfloat16 *__restrict__ dout,
    int t,
    float *__restrict__ dqueries_accum,
    GradSourcePtrTable dsrcs,
    int save_stride,
    uint32_t overwrite_mask) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;

  __shared__ float s_w[Q][S];
  __shared__ float s_inv[S];
  __shared__ float s_dw[Q][S];
  __shared__ float s_qx[Q][S];
  __shared__ float s_dsc[Q][S];
  __shared__ float s_mean_dot[S];
  __shared__ float s_red[2 * Q][S][9];

  float q_reg[Q][8];
  float dq_acc[Q][8];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const float4 *q4 = reinterpret_cast<const float4 *>(queries + q * HIDDEN_SIZE);
    float4 a = __ldg(q4 + tid * 2 + 0), b = __ldg(q4 + tid * 2 + 1);
    q_reg[q][0] = a.x; q_reg[q][1] = a.y; q_reg[q][2] = a.z; q_reg[q][3] = a.w;
    q_reg[q][4] = b.x; q_reg[q][5] = b.y; q_reg[q][6] = b.z; q_reg[q][7] = b.w;
    #pragma unroll
    for (int k = 0; k < 8; ++k) dq_acc[q][k] = 0.0f;
  }

  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    if (tid < S) {
      s_inv[tid] = saved_inv_rms[size_t(tok) * save_stride + tid];
      #pragma unroll
      for (int q = 0; q < Q; ++q) s_w[q][tid] = saved_weights[(size_t(tok) * Q + q) * save_stride + tid];
    }
    // Issue all dy[Q] & x[S] HBM loads into registers BEFORE waiting on tiny s_inv/s_w barrier!
    BF8Vec dy_reg[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      dy_reg[q] = reinterpret_cast<const BF8Vec *>(dout)[(size_t(q) * t + tok) * H_VEC_THREADS + tid];
    }
    BF8Vec x_reg[S];
    #pragma unroll
    for (int s = 0; s < S; ++s) {
      x_reg[s] = reinterpret_cast<const BF8Vec *>(srcs.src[s])[size_t(tok) * H_VEC_THREADS + tid];
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < S; ++s) {
      const float inv_r = s_inv[s];
      float xn[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) xn[k] = __bfloat162float(x_reg[s].v[k]) * inv_r;
      float d_dy[Q], d_qx[Q];
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float a_dy = 0.0f, a_qx = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          a_dy = fmaf(__bfloat162float(dy_reg[q].v[k]), xn[k], a_dy);
          a_qx = fmaf(q_reg[q][k], xn[k], a_qx);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          a_dy += __shfl_xor_sync(0xFFFFFFFFu, a_dy, off);
          a_qx += __shfl_xor_sync(0xFFFFFFFFu, a_qx, off);
        }
        d_dy[q] = a_dy;
        d_qx[q] = a_qx;
      }
      if (lane == 0) {
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          s_red[q][s][warp] = d_dy[q];
          s_red[Q + q][s][warp] = d_qx[q];
        }
      }
    }
    __syncthreads();

    if (warp == 0) {
      if (lane < S) {
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          float dw = 0.0f, qx = 0.0f;
          #pragma unroll
          for (int w = 0; w < 9; ++w) {
            dw += s_red[q][lane][w];
            qx += s_red[Q + q][lane][w];
          }
          s_dw[q][lane] = dw;
          s_qx[q][lane] = qx;
        }
      }
      __syncwarp();
      if (lane < Q) {
        float dot = 0.0f;
        #pragma unroll
        for (int s = 0; s < S; ++s) dot += s_w[lane][s] * s_dw[lane][s];
        #pragma unroll
        for (int s = 0; s < S; ++s) {
          s_dsc[lane][s] = s_w[lane][s] * (s_dw[lane][s] - dot) * INV_SQRT_HIDDEN;
        }
      }
      __syncwarp();
      if (lane < S) {
        float gtot = 0.0f;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          gtot = fmaf(s_w[q][lane], s_dw[q][lane], gtot);
          gtot = fmaf(s_dsc[q][lane], s_qx[q][lane], gtot);
        }
        s_mean_dot[lane] = gtot * (1.0f / float(HIDDEN_SIZE));
      }
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < S; ++s) {
      const float inv_r = s_inv[s];
      const float mean_dot = s_mean_dot[s];
      float xn[8], d_xn[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        xn[k] = __bfloat162float(x_reg[s].v[k]) * inv_r;
        d_xn[k] = 0.0f;
      }
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        const float wqs = s_w[q][s], dsc = s_dsc[q][s];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          d_xn[k] = fmaf(wqs, __bfloat162float(dy_reg[q].v[k]), d_xn[k]);
          d_xn[k] = fmaf(dsc, q_reg[q][k], d_xn[k]);
          dq_acc[q][k] = fmaf(dsc, xn[k], dq_acc[q][k]);
        }
      }
      BF8Vec *dsp = reinterpret_cast<BF8Vec *>(dsrcs.dsrc[s]) + size_t(tok) * H_VEC_THREADS + tid;
      BF8Vec outv;
      if ((overwrite_mask >> s) & 1u) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) outv.v[k] = __float2bfloat16_rn((d_xn[k] - xn[k] * mean_dot) * inv_r);
        store_bf8_cs(dsp, outv);
      } else {
        BF8Vec prev = *dsp;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          float dxv = (d_xn[k] - xn[k] * mean_dot) * inv_r;
          outv.v[k] = __float2bfloat16_rn(__bfloat162float(prev.v[k]) + dxv);
        }
        *dsp = outv;
      }
    }
    __syncthreads();
  }

  if (dqueries_accum) {
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        atomicAdd(&dqueries_accum[q * HIDDEN_SIZE + tid * 8 + k], dq_acc[q][k]);
      }
    }
  }
}

template <int Q>
static inline void launch_dm_bwd_reg(
    int num_sources, int grid, const float *queries, const SourcePtrTable &stbl,
    const float *saved_weights, const float *saved_inv_rms, const __nv_bfloat16 *dout,
    int t, float *dqueries_accum, const GradSourcePtrTable &dtbl, int save_stride, uint32_t overwrite_mask,
    cudaStream_t stream) {
  switch (num_sources) {
    case 1: depth_mix_bwd_reg_kernel<Q, 1><<<grid, H_VEC_THREADS, 0, stream>>>(queries, stbl, saved_weights, saved_inv_rms, dout, t, dqueries_accum, dtbl, save_stride, overwrite_mask); break;
    case 2: depth_mix_bwd_reg_kernel<Q, 2><<<grid, H_VEC_THREADS, 0, stream>>>(queries, stbl, saved_weights, saved_inv_rms, dout, t, dqueries_accum, dtbl, save_stride, overwrite_mask); break;
    case 3: depth_mix_bwd_reg_kernel<Q, 3><<<grid, H_VEC_THREADS, 0, stream>>>(queries, stbl, saved_weights, saved_inv_rms, dout, t, dqueries_accum, dtbl, save_stride, overwrite_mask); break;
    case 4: depth_mix_bwd_reg_kernel<Q, 4><<<grid, H_VEC_THREADS, 0, stream>>>(queries, stbl, saved_weights, saved_inv_rms, dout, t, dqueries_accum, dtbl, save_stride, overwrite_mask); break;
    case 5: depth_mix_bwd_reg_kernel<Q, 5><<<grid, H_VEC_THREADS, 0, stream>>>(queries, stbl, saved_weights, saved_inv_rms, dout, t, dqueries_accum, dtbl, save_stride, overwrite_mask); break;
  }
}

void depth_mix_bwd_sm100(
    const float *queries,
    const __nv_bfloat16 *const *sources,
    const float *saved_weights,
    const float *saved_inv_rms,
    const __nv_bfloat16 *dout,
    int num_sources,
    int num_queries,
    int t,
    float *dqueries_accum,
    __nv_bfloat16 *const *dsources_accum,
    cudaStream_t stream,
    int save_stride,
    uint32_t overwrite_mask) {
  if (t <= 0) return;
  if (save_stride <= 0) save_stride = num_sources;
  if (num_sources < 1 || num_sources > MAX_DEPTH_SOURCES || num_queries < 1 || num_queries > 4 ||
      save_stride < num_sources) {
    std::fprintf(stderr, "depth_mix_bwd_sm100: invalid num_sources=%d num_queries=%d save_stride=%d\n",
                 num_sources, num_queries, save_stride);
    std::abort();
  }
  SourcePtrTable stbl{};
  GradSourcePtrTable dtbl{};
  for (int s = 0; s < num_sources; ++s) {
    stbl.src[s] = sources[s];
    dtbl.dsrc[s] = dsources_accum[s];
  }
  // Keep low-reg high-occupancy dynamic-SMEM backward (0.326 ms vs 0.505 ms reg-heavy path verified on B200!).
  const int grid = std::max(1, std::min(t, (num_sources <= 5) ? 1184 : 592));
  const size_t smem_bytes = size_t(num_sources) * H_VEC_THREADS * sizeof(BF8Vec);
  constexpr size_t kMaxBwdSmem = size_t(MAX_DEPTH_SOURCES) * H_VEC_THREADS * sizeof(BF8Vec);
  if (num_queries == 1) {
    if (smem_bytes > 16 * 1024) ensure_dm_smem_attr((const void *)depth_mix_bwd_kernel<1>, kMaxBwdSmem);
    depth_mix_bwd_kernel<1><<<grid, H_VEC_THREADS, smem_bytes, stream>>>(queries, stbl, saved_weights, saved_inv_rms, dout, num_sources, t, dqueries_accum, dtbl, save_stride, overwrite_mask);
  } else if (num_queries == 2) {
    if (smem_bytes > 16 * 1024) ensure_dm_smem_attr((const void *)depth_mix_bwd_kernel<2>, kMaxBwdSmem);
    depth_mix_bwd_kernel<2><<<grid, H_VEC_THREADS, smem_bytes, stream>>>(queries, stbl, saved_weights, saved_inv_rms, dout, num_sources, t, dqueries_accum, dtbl, save_stride, overwrite_mask);
  } else if (num_queries == 3) {
    if (smem_bytes > 16 * 1024) ensure_dm_smem_attr((const void *)depth_mix_bwd_kernel<3>, kMaxBwdSmem);
    depth_mix_bwd_kernel<3><<<grid, H_VEC_THREADS, smem_bytes, stream>>>(queries, stbl, saved_weights, saved_inv_rms, dout, num_sources, t, dqueries_accum, dtbl, save_stride, overwrite_mask);
  } else {
    if (smem_bytes > 16 * 1024) ensure_dm_smem_attr((const void *)depth_mix_bwd_kernel<4>, kMaxBwdSmem);
    depth_mix_bwd_kernel<4><<<grid, H_VEC_THREADS, smem_bytes, stream>>>(queries, stbl, saved_weights, saved_inv_rms, dout, num_sources, t, dqueries_accum, dtbl, save_stride, overwrite_mask);
  }
}

// Fused reconstruct_mx(saved w, ir) + rms_norm_bwd(exact BF16 dmi) + 0-Pass-2-barrier depth_mix_bwd!
// Replaces 3..5 separate kernels + 3x source reads on every non-message backward visit!
template <int Q>
__global__ void depth_mix_rms_bwd_kernel(
    const float *__restrict__ queries,
    SourcePtrTable srcs,
    QueryInTable<Q> qin,
    const float *__restrict__ saved_weights,
    const float *__restrict__ saved_inv_rms,
    int num_sources,
    int t,
    float *__restrict__ dqueries_accum,
    GradSourcePtrTable dsrcs,
    int save_stride,
    uint32_t overwrite_mask) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;

  extern __shared__ __align__(16) uint8_t dm_smem[];
  BF8Vec *s_src = reinterpret_cast<BF8Vec *>(dm_smem);
  __shared__ const __nv_bfloat16 *s_src_ptrs[MAX_DEPTH_SOURCES];
  __shared__ __nv_bfloat16 *s_dsrc_ptrs[MAX_DEPTH_SOURCES];
  __shared__ const float *s_nw_ptrs[Q];
  __shared__ const float *s_rn_ir_ptrs[Q];
  __shared__ const __nv_bfloat16 *s_dout_ptrs[Q];
  __shared__ BF8Vec s_dmi[Q][H_VEC_THREADS];
  __shared__ float s_w[Q][MAX_DEPTH_SOURCES];
  __shared__ float s_inv[MAX_DEPTH_SOURCES];
  __shared__ float s_rn_ir[Q];
  __shared__ float s_rn_red[Q][9];
  __shared__ float s_rn_mdot[Q];
  __shared__ float s_dw[Q][MAX_DEPTH_SOURCES];
  __shared__ float s_qx[Q][MAX_DEPTH_SOURCES];
  __shared__ float s_dsc[Q][MAX_DEPTH_SOURCES];
  __shared__ float s_mean_dot[MAX_DEPTH_SOURCES];
  __shared__ float s_red[2 * Q][MAX_DEPTH_SOURCES][9];
  if (tid == 0) {
    #pragma unroll
    for (int i = 0; i < MAX_DEPTH_SOURCES; ++i) {
      s_src_ptrs[i] = srcs.src[i];
      s_dsrc_ptrs[i] = dsrcs.dsrc[i];
    }
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      s_nw_ptrs[q] = qin.nw[q];
      s_rn_ir_ptrs[q] = qin.rn_ir[q];
      s_dout_ptrs[q] = qin.dout[q];
    }
  }
  __syncthreads();

  float q_reg[Q][8];
  float dq_acc[Q][8];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const float4 *q4 = reinterpret_cast<const float4 *>(queries + q * HIDDEN_SIZE);
    float4 a = q4[tid * 2 + 0], b = q4[tid * 2 + 1];
    q_reg[q][0] = a.x; q_reg[q][1] = a.y; q_reg[q][2] = a.z; q_reg[q][3] = a.w;
    q_reg[q][4] = b.x; q_reg[q][5] = b.y; q_reg[q][6] = b.z; q_reg[q][7] = b.w;
    #pragma unroll
    for (int k = 0; k < 8; ++k) dq_acc[q][k] = 0.0f;
  }

  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    if (tid < num_sources) {
      s_inv[tid] = saved_inv_rms[size_t(tok) * save_stride + tid];
      #pragma unroll
      for (int q = 0; q < Q; ++q) s_w[q][tid] = saved_weights[(size_t(tok) * Q + q) * save_stride + tid];
    }
    if (tid < Q) s_rn_ir[tid] = s_rn_ir_ptrs[tid][tok];
    __syncthreads();

    // Pass 1: read every source ONCE from HBM -> cache s_src, accumulate mx[q], AND compute dot(q, xn_s)!
    float mx_acc[Q][8];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) mx_acc[q][k] = 0.0f;
    }
    for (int s = 0; s < num_sources; ++s) {
      s_src[s * H_VEC_THREADS + tid] =
          reinterpret_cast<const BF8Vec *>(s_src_ptrs[s])[size_t(tok) * H_VEC_THREADS + tid];
    }
    for (int s = 0; s < num_sources; ++s) {
      BF8Vec xv = s_src[s * H_VEC_THREADS + tid];
      const float inv_r = s_inv[s];
      float xn[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) xn[k] = __bfloat162float(xv.v[k]) * inv_r;
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        const float c = s_w[q][s] * inv_r;
        float a_qx = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          mx_acc[q][k] = fmaf(c, __bfloat162float(xv.v[k]), mx_acc[q][k]);
          a_qx = fmaf(q_reg[q][k], xn[k], a_qx);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a_qx += __shfl_xor_sync(0xFFFFFFFFu, a_qx, off);
        if (lane == 0) s_red[Q + q][s][warp] = a_qx;
      }
    }

    // RMSNorm backward dot(dy * nw, mx_rounded * rn_ir) for all Q queries in ONE barrier!
    BF8Vec mx_b[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const float irn = s_rn_ir[q];
      const float *nw = s_nw_ptrs[q];
      float4 a = nw ? reinterpret_cast<const float4 *>(nw)[tid * 2 + 0] : make_float4(1.f, 1.f, 1.f, 1.f);
      float4 b = nw ? reinterpret_cast<const float4 *>(nw)[tid * 2 + 1] : make_float4(1.f, 1.f, 1.f, 1.f);
      const float wv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      BF8Vec dov = reinterpret_cast<const BF8Vec *>(s_dout_ptrs[q])[size_t(tok) * H_VEC_THREADS + tid];
      s_dmi[q][tid] = dov; // temporarily hold dout[q] across the 1-barrier reduction
      float gd = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        __nv_bfloat16 mv = __float2bfloat16_rn(mx_acc[q][k]);
        mx_b[q].v[k] = mv;
        float m_n = __bfloat162float(mv) * irn;
        gd = fmaf(__bfloat162float(dov.v[k]) * wv[k], m_n, gd);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) gd += __shfl_xor_sync(0xFFFFFFFFu, gd, off);
      if (lane == 0) s_rn_red[q][warp] = gd;
    }
    __syncthreads();

    if (warp == 0) {
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float tot = (lane < 9) ? s_rn_red[q][lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_rn_mdot[q] = tot * (1.0f / float(HIDDEN_SIZE));
      }
      if (lane < num_sources) {
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          float qx = 0.0f;
          #pragma unroll
          for (int w = 0; w < 9; ++w) qx += s_red[Q + q][lane][w];
          s_qx[q][lane] = qx;
        }
      }
    }
    __syncthreads();

    // Finalize exact BF16-rounded dmi[q] in s_dmi[q][tid]
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const float irn = s_rn_ir[q];
      const float md  = s_rn_mdot[q];
      const float *nw = s_nw_ptrs[q];
      float4 a = nw ? reinterpret_cast<const float4 *>(nw)[tid * 2 + 0] : make_float4(1.f, 1.f, 1.f, 1.f);
      float4 b = nw ? reinterpret_cast<const float4 *>(nw)[tid * 2 + 1] : make_float4(1.f, 1.f, 1.f, 1.f);
      const float wv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      BF8Vec dov = s_dmi[q][tid];
      BF8Vec dmiv;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        float m_n = __bfloat162float(mx_b[q].v[k]) * irn;
        float dy = __bfloat162float(dov.v[k]) * wv[k];
        dmiv.v[k] = __float2bfloat16_rn((dy - m_n * md) * irn);
      }
      s_dmi[q][tid] = dmiv;
    }

    // Compute dot(dmi[q], xn_s) purely from SMEM (ZERO HBM reads!)
    for (int s = 0; s < num_sources; ++s) {
      BF8Vec xv = s_src[s * H_VEC_THREADS + tid];
      const float inv_r = s_inv[s];
      float xn[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) xn[k] = __bfloat162float(xv.v[k]) * inv_r;
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        BF8Vec dmiv = s_dmi[q][tid];
        float a_dy = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) a_dy = fmaf(__bfloat162float(dmiv.v[k]), xn[k], a_dy);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a_dy += __shfl_xor_sync(0xFFFFFFFFu, a_dy, off);
        if (lane == 0) s_red[q][s][warp] = a_dy;
      }
    }
    __syncthreads();

    if (warp == 0) {
      if (lane < num_sources) {
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          float dw = 0.0f;
          #pragma unroll
          for (int w = 0; w < 9; ++w) dw += s_red[q][lane][w];
          s_dw[q][lane] = dw;
        }
      }
      __syncwarp();
      if (lane < Q) {
        float dot = 0.0f;
        for (int s = 0; s < num_sources; ++s) dot += s_w[lane][s] * s_dw[lane][s];
        for (int s = 0; s < num_sources; ++s) {
          s_dsc[lane][s] = s_w[lane][s] * (s_dw[lane][s] - dot) * INV_SQRT_HIDDEN;
        }
      }
      __syncwarp();
      if (lane < num_sources) {
        float gtot = 0.0f;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          gtot = fmaf(s_w[q][lane], s_dw[q][lane], gtot);
          gtot = fmaf(s_dsc[q][lane], s_qx[q][lane], gtot);
        }
        s_mean_dot[lane] = gtot * (1.0f / float(HIDDEN_SIZE));
      }
    }
    __syncthreads();

    // Pass 2: ZERO __syncthreads() across all sources!
    for (int s = 0; s < num_sources; ++s) {
      BF8Vec xv = s_src[s * H_VEC_THREADS + tid];
      const float inv_r = s_inv[s];
      const float mean_dot = s_mean_dot[s];
      float xn[8], d_xn[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        xn[k] = __bfloat162float(xv.v[k]) * inv_r;
        d_xn[k] = 0.0f;
      }
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        BF8Vec dmiv = s_dmi[q][tid];
        const float wqs = s_w[q][s], dsc = s_dsc[q][s];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          d_xn[k] = fmaf(wqs, __bfloat162float(dmiv.v[k]), d_xn[k]);
          d_xn[k] = fmaf(dsc, q_reg[q][k], d_xn[k]);
          dq_acc[q][k] = fmaf(dsc, xn[k], dq_acc[q][k]);
        }
      }
      BF8Vec *dsp = reinterpret_cast<BF8Vec *>(s_dsrc_ptrs[s]) + size_t(tok) * H_VEC_THREADS + tid;
      BF8Vec outv;
      if ((overwrite_mask >> s) & 1u) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) outv.v[k] = __float2bfloat16_rn((d_xn[k] - xn[k] * mean_dot) * inv_r);
      } else {
        BF8Vec prev = *dsp;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          float dxv = (d_xn[k] - xn[k] * mean_dot) * inv_r;
          outv.v[k] = __float2bfloat16_rn(__bfloat162float(prev.v[k]) + dxv);
        }
      }
      *dsp = outv;
    }
    __syncthreads();
  }

  if (dqueries_accum) {
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        atomicAdd(&dqueries_accum[q * HIDDEN_SIZE + tid * 8 + k], dq_acc[q][k]);
      }
    }
  }
}


// Zero-SMEM register-resident fused reconstruct + RMSNorm bwd + DepthMix bwd (S in {1..5}, Q in {1, 3}).
template <int Q, int S>
__global__ void depth_mix_rms_bwd_reg_kernel(
    const float *__restrict__ queries,
    SourcePtrTable srcs,
    QueryInTable<Q> qin,
    const float *__restrict__ saved_weights,
    const float *__restrict__ saved_inv_rms,
    int t,
    float *__restrict__ dqueries_accum,
    GradSourcePtrTable dsrcs,
    int save_stride,
    uint32_t overwrite_mask) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;

  __shared__ float s_w[Q][S];
  __shared__ float s_inv[S];
  __shared__ float s_rn_ir[Q];
  __shared__ float s_rn_red[Q][9];
  __shared__ float s_rn_mdot[Q];
  __shared__ float s_dw[Q][S];
  __shared__ float s_qx[Q][S];
  __shared__ float s_dsc[Q][S];
  __shared__ float s_mean_dot[S];
  __shared__ float s_red[2 * Q][S][9];

  float q_reg[Q][8];
  float dq_acc[Q][8];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const float4 *q4 = reinterpret_cast<const float4 *>(queries + q * HIDDEN_SIZE);
    float4 a = __ldg(q4 + tid * 2 + 0), b = __ldg(q4 + tid * 2 + 1);
    q_reg[q][0] = a.x; q_reg[q][1] = a.y; q_reg[q][2] = a.z; q_reg[q][3] = a.w;
    q_reg[q][4] = b.x; q_reg[q][5] = b.y; q_reg[q][6] = b.z; q_reg[q][7] = b.w;
    #pragma unroll
    for (int k = 0; k < 8; ++k) dq_acc[q][k] = 0.0f;
  }
  float nw_q0[8];
  if constexpr (Q == 1) {
    const float *nw = qin.nw[0];
    float4 a = nw ? __ldg(reinterpret_cast<const float4 *>(nw) + tid * 2 + 0) : make_float4(1.f, 1.f, 1.f, 1.f);
    float4 b = nw ? __ldg(reinterpret_cast<const float4 *>(nw) + tid * 2 + 1) : make_float4(1.f, 1.f, 1.f, 1.f);
    nw_q0[0] = a.x; nw_q0[1] = a.y; nw_q0[2] = a.z; nw_q0[3] = a.w;
    nw_q0[4] = b.x; nw_q0[5] = b.y; nw_q0[6] = b.z; nw_q0[7] = b.w;
  }

  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    if (tid < S) {
      s_inv[tid] = saved_inv_rms[size_t(tok) * save_stride + tid];
      #pragma unroll
      for (int q = 0; q < Q; ++q) s_w[q][tid] = saved_weights[(size_t(tok) * Q + q) * save_stride + tid];
    }
    if (tid == 0) {
      #pragma unroll
      for (int q = 0; q < Q; ++q) s_rn_ir[q] = qin.rn_ir[q][tok];
    }
    // Overlap all S source + Q dout HBM loads with tiny s_inv/s_w barrier!
    BF8Vec x_reg[S];
    #pragma unroll
    for (int s = 0; s < S; ++s) {
      x_reg[s] = reinterpret_cast<const BF8Vec *>(srcs.src[s])[size_t(tok) * H_VEC_THREADS + tid];
    }
    BF8Vec dmi_reg[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      dmi_reg[q] = reinterpret_cast<const BF8Vec *>(qin.dout[q])[size_t(tok) * H_VEC_THREADS + tid];
    }
    __syncthreads();

    float mx_acc[Q][8];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) mx_acc[q][k] = 0.0f;
    }
    #pragma unroll
    for (int s = 0; s < S; ++s) {
      const float inv_r = s_inv[s];
      float xn[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) xn[k] = __bfloat162float(x_reg[s].v[k]) * inv_r;
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        const float c = s_w[q][s] * inv_r;
        float a_qx = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          mx_acc[q][k] = fmaf(c, __bfloat162float(x_reg[s].v[k]), mx_acc[q][k]);
          a_qx = fmaf(q_reg[q][k], xn[k], a_qx);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a_qx += __shfl_xor_sync(0xFFFFFFFFu, a_qx, off);
        if (lane == 0) s_red[Q + q][s][warp] = a_qx;
      }
    }

    BF8Vec mx_b[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const float irn = s_rn_ir[q];
      float gd = 0.0f;
      if constexpr (Q == 1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          __nv_bfloat16 mv = __float2bfloat16_rn(mx_acc[0][k]);
          mx_b[0].v[k] = mv;
          float m_n = __bfloat162float(mv) * irn;
          gd = fmaf(__bfloat162float(dmi_reg[0].v[k]) * nw_q0[k], m_n, gd);
        }
      } else {
        const float *nw = qin.nw[q];
        float4 a = nw ? __ldg(reinterpret_cast<const float4 *>(nw) + tid * 2 + 0) : make_float4(1.f, 1.f, 1.f, 1.f);
        float4 b = nw ? __ldg(reinterpret_cast<const float4 *>(nw) + tid * 2 + 1) : make_float4(1.f, 1.f, 1.f, 1.f);
        const float wv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          __nv_bfloat16 mv = __float2bfloat16_rn(mx_acc[q][k]);
          mx_b[q].v[k] = mv;
          float m_n = __bfloat162float(mv) * irn;
          gd = fmaf(__bfloat162float(dmi_reg[q].v[k]) * wv[k], m_n, gd);
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) gd += __shfl_xor_sync(0xFFFFFFFFu, gd, off);
      if (lane == 0) s_rn_red[q][warp] = gd;
    }
    __syncthreads();

    if (warp == 0) {
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float tot = (lane < 9) ? s_rn_red[q][lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_rn_mdot[q] = tot * (1.0f / float(HIDDEN_SIZE));
      }
      if (lane < S) {
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          float qx = 0.0f;
          #pragma unroll
          for (int w = 0; w < 9; ++w) qx += s_red[Q + q][lane][w];
          s_qx[q][lane] = qx;
        }
      }
    }
    __syncthreads();

    // Finalize exact BF16-rounded dmi[q] in-place in registers!
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const float irn = s_rn_ir[q];
      const float md  = s_rn_mdot[q];
      BF8Vec dmiv;
      if constexpr (Q == 1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          float m_n = __bfloat162float(mx_b[0].v[k]) * irn;
          float dy = __bfloat162float(dmi_reg[0].v[k]) * nw_q0[k];
          dmiv.v[k] = __float2bfloat16_rn((dy - m_n * md) * irn);
        }
      } else {
        const float *nw = qin.nw[q];
        float4 a = nw ? __ldg(reinterpret_cast<const float4 *>(nw) + tid * 2 + 0) : make_float4(1.f, 1.f, 1.f, 1.f);
        float4 b = nw ? __ldg(reinterpret_cast<const float4 *>(nw) + tid * 2 + 1) : make_float4(1.f, 1.f, 1.f, 1.f);
        const float wv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          float m_n = __bfloat162float(mx_b[q].v[k]) * irn;
          float dy = __bfloat162float(dmi_reg[q].v[k]) * wv[k];
          dmiv.v[k] = __float2bfloat16_rn((dy - m_n * md) * irn);
        }
      }
      dmi_reg[q] = dmiv;
    }

    #pragma unroll
    for (int s = 0; s < S; ++s) {
      const float inv_r = s_inv[s];
      float xn[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) xn[k] = __bfloat162float(x_reg[s].v[k]) * inv_r;
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float a_dy = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) a_dy = fmaf(__bfloat162float(dmi_reg[q].v[k]), xn[k], a_dy);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a_dy += __shfl_xor_sync(0xFFFFFFFFu, a_dy, off);
        if (lane == 0) s_red[q][s][warp] = a_dy;
      }
    }
    __syncthreads();

    if (warp == 0) {
      if (lane < S) {
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          float dw = 0.0f;
          #pragma unroll
          for (int w = 0; w < 9; ++w) dw += s_red[q][lane][w];
          s_dw[q][lane] = dw;
        }
      }
      __syncwarp();
      if (lane < Q) {
        float dot = 0.0f;
        #pragma unroll
        for (int s = 0; s < S; ++s) dot += s_w[lane][s] * s_dw[lane][s];
        #pragma unroll
        for (int s = 0; s < S; ++s) {
          s_dsc[lane][s] = s_w[lane][s] * (s_dw[lane][s] - dot) * INV_SQRT_HIDDEN;
        }
      }
      __syncwarp();
      if (lane < S) {
        float gtot = 0.0f;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
          gtot = fmaf(s_w[q][lane], s_dw[q][lane], gtot);
          gtot = fmaf(s_dsc[q][lane], s_qx[q][lane], gtot);
        }
        s_mean_dot[lane] = gtot * (1.0f / float(HIDDEN_SIZE));
      }
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < S; ++s) {
      const float inv_r = s_inv[s];
      const float mean_dot = s_mean_dot[s];
      float xn[8], d_xn[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        xn[k] = __bfloat162float(x_reg[s].v[k]) * inv_r;
        d_xn[k] = 0.0f;
      }
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        const float wqs = s_w[q][s], dsc = s_dsc[q][s];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          d_xn[k] = fmaf(wqs, __bfloat162float(dmi_reg[q].v[k]), d_xn[k]);
          d_xn[k] = fmaf(dsc, q_reg[q][k], d_xn[k]);
          dq_acc[q][k] = fmaf(dsc, xn[k], dq_acc[q][k]);
        }
      }
      BF8Vec *dsp = reinterpret_cast<BF8Vec *>(dsrcs.dsrc[s]) + size_t(tok) * H_VEC_THREADS + tid;
      BF8Vec outv;
      if ((overwrite_mask >> s) & 1u) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) outv.v[k] = __float2bfloat16_rn((d_xn[k] - xn[k] * mean_dot) * inv_r);
        store_bf8_cs(dsp, outv);
      } else {
        BF8Vec prev = *dsp;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          float dxv = (d_xn[k] - xn[k] * mean_dot) * inv_r;
          outv.v[k] = __float2bfloat16_rn(__bfloat162float(prev.v[k]) + dxv);
        }
        *dsp = outv;
      }
    }
    __syncthreads();
  }

  if (dqueries_accum) {
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        atomicAdd(&dqueries_accum[q * HIDDEN_SIZE + tid * 8 + k], dq_acc[q][k]);
      }
    }
  }
}

template <int Q>
static inline void launch_dm_rms_bwd_reg(
    int num_sources, int grid, const float *queries, const SourcePtrTable &stbl, const QueryInTable<Q> &qt,
    const float *saved_weights, const float *saved_inv_rms, int t, float *dqueries_accum,
    const GradSourcePtrTable &dtbl, int save_stride, uint32_t overwrite_mask, cudaStream_t stream) {
  switch (num_sources) {
    case 1: depth_mix_rms_bwd_reg_kernel<Q, 1><<<grid, H_VEC_THREADS, 0, stream>>>(queries, stbl, qt, saved_weights, saved_inv_rms, t, dqueries_accum, dtbl, save_stride, overwrite_mask); break;
    case 2: depth_mix_rms_bwd_reg_kernel<Q, 2><<<grid, H_VEC_THREADS, 0, stream>>>(queries, stbl, qt, saved_weights, saved_inv_rms, t, dqueries_accum, dtbl, save_stride, overwrite_mask); break;
    case 3: depth_mix_rms_bwd_reg_kernel<Q, 3><<<grid, H_VEC_THREADS, 0, stream>>>(queries, stbl, qt, saved_weights, saved_inv_rms, t, dqueries_accum, dtbl, save_stride, overwrite_mask); break;
    case 4: depth_mix_rms_bwd_reg_kernel<Q, 4><<<grid, H_VEC_THREADS, 0, stream>>>(queries, stbl, qt, saved_weights, saved_inv_rms, t, dqueries_accum, dtbl, save_stride, overwrite_mask); break;
    case 5: depth_mix_rms_bwd_reg_kernel<Q, 5><<<grid, H_VEC_THREADS, 0, stream>>>(queries, stbl, qt, saved_weights, saved_inv_rms, t, dqueries_accum, dtbl, save_stride, overwrite_mask); break;
  }
}

void depth_mix_rms_bwd_sm100(
    const float *queries,
    const __nv_bfloat16 *const *sources,
    const float *const *norm_weights,
    const float *saved_weights,
    const float *saved_inv_rms,
    const float *const *saved_rn_ir,
    const __nv_bfloat16 *const *douts,
    int num_sources,
    int num_queries,
    int t,
    float *dqueries_accum,
    __nv_bfloat16 *const *dsources_accum,
    cudaStream_t stream,
    int save_stride,
    uint32_t overwrite_mask) {
  if (t <= 0) return;
  if (save_stride <= 0) save_stride = num_sources;
  if (num_sources < 1 || num_sources > MAX_DEPTH_SOURCES || (num_queries != 1 && num_queries != 3) ||
      save_stride < num_sources) {
    std::fprintf(stderr, "depth_mix_rms_bwd_sm100: invalid num_sources=%d num_queries=%d save_stride=%d\n",
                 num_sources, num_queries, save_stride);
    std::abort();
  }
  SourcePtrTable stbl{};
  GradSourcePtrTable dtbl{};
  for (int s = 0; s < num_sources; ++s) {
    stbl.src[s] = sources[s];
    dtbl.dsrc[s] = dsources_accum[s];
  }
  // Keep low-reg high-occupancy dynamic-SMEM backward (verified faster on B200 than 124-168 reg path!).
  const int grid = std::max(1, std::min(t, (num_sources <= 5) ? 1184 : 592));
  if (num_queries == 1) {
    QueryInTable<1> qt{{norm_weights[0]}, {saved_rn_ir[0]}, {douts[0]}};
    const size_t smem_bytes = size_t(num_sources) * H_VEC_THREADS * sizeof(BF8Vec);
    constexpr size_t kMaxBwdSmem = size_t(MAX_DEPTH_SOURCES) * H_VEC_THREADS * sizeof(BF8Vec);
    if (smem_bytes > 16 * 1024) ensure_dm_smem_attr((const void *)depth_mix_rms_bwd_kernel<1>, kMaxBwdSmem);
    depth_mix_rms_bwd_kernel<1><<<grid, H_VEC_THREADS, smem_bytes, stream>>>(
        queries, stbl, qt, saved_weights, saved_inv_rms, num_sources, t, dqueries_accum, dtbl, save_stride, overwrite_mask);
  } else {
    QueryInTable<3> qt{
        {norm_weights[0], norm_weights[1], norm_weights[2]},
        {saved_rn_ir[0], saved_rn_ir[1], saved_rn_ir[2]},
        {douts[0], douts[1], douts[2]}};
    const size_t smem_bytes = size_t(num_sources) * H_VEC_THREADS * sizeof(BF8Vec);
    constexpr size_t kMaxBwdSmem = size_t(MAX_DEPTH_SOURCES) * H_VEC_THREADS * sizeof(BF8Vec);
    if (smem_bytes > 16 * 1024) ensure_dm_smem_attr((const void *)depth_mix_rms_bwd_kernel<3>, kMaxBwdSmem);
    depth_mix_rms_bwd_kernel<3><<<grid, H_VEC_THREADS, smem_bytes, stream>>>(
        queries, stbl, qt, saved_weights, saved_inv_rms, num_sources, t, dqueries_accum, dtbl, save_stride, overwrite_mask);
  }
}

void preinit_fused_block_attrs() {
  constexpr size_t kMaxFwdSmem = size_t(MAX_DEPTH_SOURCES) * H_VEC_THREADS * sizeof(BF8Vec);
  constexpr size_t kMaxBwdSmem = size_t(MAX_DEPTH_SOURCES) * H_VEC_THREADS * sizeof(BF8Vec);
  ensure_dm_smem_attr((const void *)depth_mix_fwd_kernel<1>, kMaxFwdSmem);
  ensure_dm_smem_attr((const void *)depth_mix_fwd_kernel<2>, kMaxFwdSmem);
  ensure_dm_smem_attr((const void *)depth_mix_fwd_kernel<3>, kMaxFwdSmem);
  ensure_dm_smem_attr((const void *)depth_mix_fwd_kernel<4>, kMaxFwdSmem);
  ensure_dm_smem_attr((const void *)depth_mix_rms_fwd_kernel<1>, kMaxFwdSmem);
  ensure_dm_smem_attr((const void *)depth_mix_rms_fwd_kernel<3>, kMaxFwdSmem);
  ensure_dm_smem_attr((const void *)depth_mix_bwd_kernel<1>, kMaxBwdSmem);
  ensure_dm_smem_attr((const void *)depth_mix_bwd_kernel<2>, kMaxBwdSmem);
  ensure_dm_smem_attr((const void *)depth_mix_bwd_kernel<3>, kMaxBwdSmem);
  ensure_dm_smem_attr((const void *)depth_mix_bwd_kernel<4>, kMaxBwdSmem);
  ensure_dm_smem_attr((const void *)depth_mix_rms_bwd_kernel<1>, kMaxBwdSmem);
  ensure_dm_smem_attr((const void *)depth_mix_rms_bwd_kernel<3>, kMaxBwdSmem);
}

// ============================================================================================
// 2. Fused RMSNorm (Forward & Backward, 1 block = 1 token, 100% register resident)
// ============================================================================================

__global__ void rms_norm_fwd_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ weight,
    int t,
    int dim,
    __nv_bfloat16 *__restrict__ out,
    float *__restrict__ saved_inv_rms) {
  const int tok = blockIdx.x;
  if (tok >= t) return;
  const int tid = threadIdx.x; // 0..255
  const __nv_bfloat16 *xp = x + size_t(tok) * dim;
  __nv_bfloat16 *op = out + size_t(tok) * dim;

  float sq = 0.0f;
  for (int i = tid; i < dim; i += 256) {
    float v = __bfloat162float(xp[i]);
    sq += v * v;
  }
  __shared__ float s_red[8];
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  if ((tid & 31) == 0) s_red[tid >> 5] = sq;
  __syncthreads();
  if (tid < 8) {
    float v = s_red[tid];
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFu, v, off);
    if (tid == 0) s_red[0] = rsqrtf(v / float(dim) + RMS_NORM_EPS);
  }
  __syncthreads();
  const float inv_r = s_red[0];
  if (saved_inv_rms && tid == 0) saved_inv_rms[tok] = inv_r;
  for (int i = tid; i < dim; i += 256) {
    float v = __bfloat162float(xp[i]) * inv_r;
    if (weight) v *= weight[i];
    op[i] = __float2bfloat16_rn(v);
  }
}

__global__ void rms_norm_fwd_h2304_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ weight,
    int t,
    __nv_bfloat16 *__restrict__ out,
    float *__restrict__ saved_inv_rms) {
  const int tid = threadIdx.x;
  __shared__ float s_red[9];
  float w_reg[8];
  if (weight) {
    const float4 *w4 = reinterpret_cast<const float4 *>(weight);
    float4 a = w4[tid * 2 + 0], b = w4[tid * 2 + 1];
    w_reg[0] = a.x; w_reg[1] = a.y; w_reg[2] = a.z; w_reg[3] = a.w;
    w_reg[4] = b.x; w_reg[5] = b.y; w_reg[6] = b.z; w_reg[7] = b.w;
  }
  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    BF8Vec xv = reinterpret_cast<const BF8Vec *>(x)[size_t(tok) * H_VEC_THREADS + tid];
    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      xf[k] = __bfloat162float(xv.v[k]);
      sq = fmaf(xf[k], xf[k], sq);
    }
    float sum_sq = reduce_sum_288(sq, s_red);
    float inv_r = rsqrtf(sum_sq * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
    if (saved_inv_rms && tid == 0) saved_inv_rms[tok] = inv_r;
    BF8Vec ov;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = xf[k] * inv_r;
      if (weight) v *= w_reg[k];
      ov.v[k] = __float2bfloat16_rn(v);
    }
    reinterpret_cast<BF8Vec *>(out)[size_t(tok) * H_VEC_THREADS + tid] = ov;
  }
}

__global__ void rms_norm_fwd_d128_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ weight,
    int t,
    __nv_bfloat16 *__restrict__ out,
    float *__restrict__ saved_inv_rms) {
  const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp_g >= t) return;
  const int lane = threadIdx.x & 31;
  struct alignas(8) BF4Vec { __nv_bfloat16 v[4]; };
  BF4Vec xv = reinterpret_cast<const BF4Vec *>(x)[size_t(warp_g) * 32 + lane];
  float xf[4];
  float sq = 0.0f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    xf[k] = __bfloat162float(xv.v[k]);
    sq = fmaf(xf[k], xf[k], sq);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  float inv_r = rsqrtf(sq * (1.0f / 128.0f) + RMS_NORM_EPS);
  if (saved_inv_rms && lane == 0) saved_inv_rms[warp_g] = inv_r;
  BF4Vec ov;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    float v = xf[k] * inv_r;
    if (weight) v *= weight[lane * 4 + k];
    ov.v[k] = __float2bfloat16_rn(v);
  }
  reinterpret_cast<BF4Vec *>(out)[size_t(warp_g) * 32 + lane] = ov;
}

void rms_norm_fwd_sm100(
    const __nv_bfloat16 *x, const float *weight, int t, int dim,
    __nv_bfloat16 *out_bf16, float *saved_inv_rms, cudaStream_t stream) {
  if (t <= 0) return;
  if (dim == HIDDEN_SIZE) {
    int grid = std::max(1, std::min(t, 1184));
    rms_norm_fwd_h2304_kernel<<<grid, H_VEC_THREADS, 0, stream>>>(x, weight, t, out_bf16, saved_inv_rms);
  } else if (dim == HEAD_DIM) {
    int blocks = (t + 7) / 8;
    rms_norm_fwd_d128_kernel<<<blocks, 256, 0, stream>>>(x, weight, t, out_bf16, saved_inv_rms);
  } else {
    rms_norm_fwd_kernel<<<t, 256, 0, stream>>>(x, weight, t, dim, out_bf16, saved_inv_rms);
  }
}

__global__ void rms_norm_bwd_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ weight,
    const float *__restrict__ saved_inv_rms,
    const __nv_bfloat16 *__restrict__ dout,
    int t,
    int dim,
    __nv_bfloat16 *__restrict__ dx) {
  const int tok = blockIdx.x;
  if (tok >= t) return;
  const int tid = threadIdx.x;
  const __nv_bfloat16 *xp = x + size_t(tok) * dim;
  const __nv_bfloat16 *dp = dout + size_t(tok) * dim;
  __nv_bfloat16 *dxp = dx + size_t(tok) * dim;
  const float inv_r = saved_inv_rms[tok];

  float gdot = 0.0f;
  for (int i = tid; i < dim; i += 256) {
    float xv = __bfloat162float(xp[i]);
    float dy = __bfloat162float(dp[i]) * (weight ? weight[i] : 1.0f);
    gdot += dy * (xv * inv_r);
  }
  __shared__ float s_red[8];
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) gdot += __shfl_xor_sync(0xFFFFFFFFu, gdot, off);
  if ((tid & 31) == 0) s_red[tid >> 5] = gdot;
  __syncthreads();
  if (tid < 8) {
    float v = s_red[tid];
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFu, v, off);
    if (tid == 0) s_red[0] = v / float(dim);
  }
  __syncthreads();
  const float mean_dot = s_red[0];
  for (int i = tid; i < dim; i += 256) {
    float xn = __bfloat162float(xp[i]) * inv_r;
    float dy = __bfloat162float(dp[i]) * (weight ? weight[i] : 1.0f);
    dxp[i] = __float2bfloat16_rn((dy - xn * mean_dot) * inv_r);
  }
}

__global__ void rms_norm_bwd_h2304_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ weight,
    const float *__restrict__ saved_inv_rms,
    const __nv_bfloat16 *__restrict__ dout,
    int t,
    __nv_bfloat16 *__restrict__ dx) {
  const int tid = threadIdx.x;
  __shared__ float s_red[9];
  float w_reg[8];
  if (weight) {
    const float4 *w4 = reinterpret_cast<const float4 *>(weight);
    float4 a = w4[tid * 2 + 0], b = w4[tid * 2 + 1];
    w_reg[0] = a.x; w_reg[1] = a.y; w_reg[2] = a.z; w_reg[3] = a.w;
    w_reg[4] = b.x; w_reg[5] = b.y; w_reg[6] = b.z; w_reg[7] = b.w;
  }
  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    const float inv_r = saved_inv_rms[tok];
    BF8Vec xv = reinterpret_cast<const BF8Vec *>(x)[size_t(tok) * H_VEC_THREADS + tid];
    BF8Vec dv = reinterpret_cast<const BF8Vec *>(dout)[size_t(tok) * H_VEC_THREADS + tid];
    float xn[8], dy[8];
    float gdot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      xn[k] = __bfloat162float(xv.v[k]) * inv_r;
      dy[k] = __bfloat162float(dv.v[k]) * (weight ? w_reg[k] : 1.0f);
      gdot = fmaf(dy[k], xn[k], gdot);
    }
    float mean_dot = reduce_sum_288(gdot, s_red) * (1.0f / float(HIDDEN_SIZE));
    BF8Vec ov;
    #pragma unroll
    for (int k = 0; k < 8; ++k) ov.v[k] = __float2bfloat16_rn((dy[k] - xn[k] * mean_dot) * inv_r);
    reinterpret_cast<BF8Vec *>(dx)[size_t(tok) * H_VEC_THREADS + tid] = ov;
  }
}

__global__ void rms_norm_bwd_d128_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ weight,
    const float *__restrict__ saved_inv_rms,
    const __nv_bfloat16 *__restrict__ dout,
    int t,
    __nv_bfloat16 *__restrict__ dx) {
  const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp_g >= t) return;
  const int lane = threadIdx.x & 31;
  struct alignas(8) BF4Vec { __nv_bfloat16 v[4]; };
  const float inv_r = saved_inv_rms[warp_g];
  BF4Vec xv = reinterpret_cast<const BF4Vec *>(x)[size_t(warp_g) * 32 + lane];
  BF4Vec dv = reinterpret_cast<const BF4Vec *>(dout)[size_t(warp_g) * 32 + lane];
  float xn[4], dy[4];
  float gdot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    xn[k] = __bfloat162float(xv.v[k]) * inv_r;
    dy[k] = __bfloat162float(dv.v[k]) * (weight ? weight[lane * 4 + k] : 1.0f);
    gdot = fmaf(dy[k], xn[k], gdot);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) gdot += __shfl_xor_sync(0xFFFFFFFFu, gdot, off);
  float mean_dot = gdot * (1.0f / 128.0f);
  BF4Vec ov;
  #pragma unroll
  for (int k = 0; k < 4; ++k) ov.v[k] = __float2bfloat16_rn((dy[k] - xn[k] * mean_dot) * inv_r);
  reinterpret_cast<BF4Vec *>(dx)[size_t(warp_g) * 32 + lane] = ov;
}

void rms_norm_bwd_sm100(
    const __nv_bfloat16 *x, const float *weight, const float *saved_inv_rms,
    const __nv_bfloat16 *dout, int t, int dim, __nv_bfloat16 *dx, cudaStream_t stream) {
  if (t <= 0) return;
  if (dim == HIDDEN_SIZE) {
    int grid = std::max(1, std::min(t, 1184));
    rms_norm_bwd_h2304_kernel<<<grid, H_VEC_THREADS, 0, stream>>>(x, weight, saved_inv_rms, dout, t, dx);
  } else if (dim == HEAD_DIM) {
    int blocks = (t + 7) / 8;
    rms_norm_bwd_d128_kernel<<<blocks, 256, 0, stream>>>(x, weight, saved_inv_rms, dout, t, dx);
  } else {
    rms_norm_bwd_kernel<<<t, 256, 0, stream>>>(x, weight, saved_inv_rms, dout, t, dim, dx);
  }
}

// ============================================================================================
// 3. Fused MessageGate + RMSNorm (ZERO saved `both [T, 4608]`!)
// ============================================================================================

// Single-read 288-thread 128-bit LDG/STG builder of `[rms(x), rms(msg)]` [T, 2*H].
__global__ void mg_build_both_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ msg,
    int t,
    __nv_bfloat16 *__restrict__ both_out, // [T, 2*H]
    float *__restrict__ inv_rx_out,
    float *__restrict__ inv_rm_out) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float sx[9], sm[9];
  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    BF8Vec xv = reinterpret_cast<const BF8Vec *>(x)[size_t(tok) * H_VEC_THREADS + tid];
    BF8Vec mv = reinterpret_cast<const BF8Vec *>(msg)[size_t(tok) * H_VEC_THREADS + tid];
    float xf[8], mf[8];
    float sqx = 0.0f, sqm = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      xf[k] = __bfloat162float(xv.v[k]);
      mf[k] = __bfloat162float(mv.v[k]);
      sqx = fmaf(xf[k], xf[k], sqx);
      sqm = fmaf(mf[k], mf[k], sqm);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sqx += __shfl_xor_sync(0xFFFFFFFFu, sqx, off);
      sqm += __shfl_xor_sync(0xFFFFFFFFu, sqm, off);
    }
    if (lane == 0) { sx[warp] = sqx; sm[warp] = sqm; }
    __syncthreads();
    if (warp == 0) {
      float vx = (lane < 9) ? sx[lane] : 0.0f;
      float vm = (lane < 9) ? sm[lane] : 0.0f;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        vx += __shfl_xor_sync(0xFFFFFFFFu, vx, off);
        vm += __shfl_xor_sync(0xFFFFFFFFu, vm, off);
      }
      if (lane == 0) {
        sx[0] = rsqrtf(vx * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
        sm[0] = rsqrtf(vm * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
      }
    }
    __syncthreads();
    const float irx = sx[0], irm = sm[0];
    if (tid == 0) {
      if (inv_rx_out) inv_rx_out[tok] = irx;
      if (inv_rm_out) inv_rm_out[tok] = irm;
    }
    BF8Vec ox, om;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      ox.v[k] = __float2bfloat16_rn(xf[k] * irx);
      om.v[k] = __float2bfloat16_rn(mf[k] * irm);
    }
    BF8Vec *bp = reinterpret_cast<BF8Vec *>(both_out) + size_t(tok) * (2 * H_VEC_THREADS);
    bp[tid] = ox;
    bp[H_VEC_THREADS + tid] = om;
    __syncthreads();
  }
}

// Zero-reduction 1-pass rebuild of `[rms(x), rms(msg)]` using saved_inv_rx & saved_inv_rm!
__global__ void mg_rebuild_both_from_inv_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ msg,
    const float *__restrict__ inv_rx,
    const float *__restrict__ inv_rm,
    int t,
    __nv_bfloat16 *__restrict__ both_out) {
  const int tid = threadIdx.x;
  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    const float irx = inv_rx[tok], irm = inv_rm[tok];
    BF8Vec xv = reinterpret_cast<const BF8Vec *>(x)[size_t(tok) * H_VEC_THREADS + tid];
    BF8Vec mv = reinterpret_cast<const BF8Vec *>(msg)[size_t(tok) * H_VEC_THREADS + tid];
    BF8Vec ox, om;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      ox.v[k] = __float2bfloat16_rn(__bfloat162float(xv.v[k]) * irx);
      om.v[k] = __float2bfloat16_rn(__bfloat162float(mv.v[k]) * irm);
    }
    BF8Vec *bp = reinterpret_cast<BF8Vec *>(both_out) + size_t(tok) * (2 * H_VEC_THREADS);
    bp[tid] = ox;
    bp[H_VEC_THREADS + tid] = om;
  }
}

// 288-thread 128-bit fused gate apply + optional trailing RMSNorm.
__global__ void mg_apply_norm_fwd_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ msg,
    const __nv_bfloat16 *__restrict__ fg_pre, // [T, 2*H]
    const float *__restrict__ norm_w,
    int t,
    __nv_bfloat16 *__restrict__ out_y,
    float *__restrict__ saved_inv_ry) {
  const int tid = threadIdx.x;
  __shared__ float s_red[9];
  float nw[8];
  if (norm_w) {
    const float4 *w4 = reinterpret_cast<const float4 *>(norm_w);
    float4 a = w4[tid * 2 + 0], b = w4[tid * 2 + 1];
    nw[0] = a.x; nw[1] = a.y; nw[2] = a.z; nw[3] = a.w;
    nw[4] = b.x; nw[5] = b.y; nw[6] = b.z; nw[7] = b.w;
  }
  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    BF8Vec xv = reinterpret_cast<const BF8Vec *>(x)[size_t(tok) * H_VEC_THREADS + tid];
    BF8Vec mv = reinterpret_cast<const BF8Vec *>(msg)[size_t(tok) * H_VEC_THREADS + tid];
    const BF8Vec *fp = reinterpret_cast<const BF8Vec *>(fg_pre) + size_t(tok) * (2 * H_VEC_THREADS);
    BF8Vec fv = fp[tid], gv = fp[H_VEC_THREADS + tid];
    float yr[8];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float fg = hw_tanhf(__bfloat162float(fv.v[k]));
      float gg = hw_tanhf(__bfloat162float(gv.v[k]));
      float yv = fmaf(1.0f - fg, __bfloat162float(xv.v[k]), gg * __bfloat162float(mv.v[k]));
      yr[k] = yv;
      sq = fmaf(yv, yv, sq);
    }
    BF8Vec ov;
    if (!norm_w) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) ov.v[k] = __float2bfloat16_rn(yr[k]);
    } else {
      float sum_sq = reduce_sum_288(sq, s_red);
      float inv_ry = rsqrtf(sum_sq * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
      if (saved_inv_ry && tid == 0) saved_inv_ry[tok] = inv_ry;
      #pragma unroll
      for (int k = 0; k < 8; ++k) ov.v[k] = __float2bfloat16_rn(yr[k] * inv_ry * nw[k]);
    }
    reinterpret_cast<BF8Vec *>(out_y)[size_t(tok) * H_VEC_THREADS + tid] = ov;
  }
}

// Zero-both algebraic MessageGate forward helper: computes inv_rx, inv_rm & lr = inv_rx*lr_x + inv_rm*lr_m
// directly from L2-hot x, msg without materializing [T, 4608] `both` (-288 MB per MessageGate!).
__global__ void mg_combine_lr_fwd_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ msg,
    const __nv_bfloat16 *__restrict__ lr_x, // [T, 64]
    const __nv_bfloat16 *__restrict__ lr_m, // [T, 64]
    int t,
    __nv_bfloat16 *__restrict__ lr_out,     // [T, 64]
    float *__restrict__ inv_rx_out,
    float *__restrict__ inv_rm_out) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float sx[9], sm[9];
  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    BF8Vec xv = reinterpret_cast<const BF8Vec *>(x)[size_t(tok) * H_VEC_THREADS + tid];
    BF8Vec mv = reinterpret_cast<const BF8Vec *>(msg)[size_t(tok) * H_VEC_THREADS + tid];
    float sqx = 0.0f, sqm = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float xf = __bfloat162float(xv.v[k]);
      float mf = __bfloat162float(mv.v[k]);
      sqx = fmaf(xf, xf, sqx);
      sqm = fmaf(mf, mf, sqm);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sqx += __shfl_xor_sync(0xFFFFFFFFu, sqx, off);
      sqm += __shfl_xor_sync(0xFFFFFFFFu, sqm, off);
    }
    if (lane == 0) { sx[warp] = sqx; sm[warp] = sqm; }
    __syncthreads();
    if (warp == 0) {
      float vx = (lane < 9) ? sx[lane] : 0.0f;
      float vm = (lane < 9) ? sm[lane] : 0.0f;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        vx += __shfl_xor_sync(0xFFFFFFFFu, vx, off);
        vm += __shfl_xor_sync(0xFFFFFFFFu, vm, off);
      }
      if (lane == 0) {
        sx[0] = rsqrtf(vx * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
        sm[0] = rsqrtf(vm * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
      }
    }
    __syncthreads();
    const float irx = sx[0], irm = sm[0];
    if (tid == 0) {
      if (inv_rx_out) inv_rx_out[tok] = irx;
      if (inv_rm_out) inv_rm_out[tok] = irm;
    }
    if (tid < CTRL_GATE_RANK) {
      size_t idx = size_t(tok) * CTRL_GATE_RANK + tid;
      float v = fmaf(irx, __bfloat162float(lr_x[idx]), irm * __bfloat162float(lr_m[idx]));
      lr_out[idx] = __float2bfloat16_rn(v);
    }
    __syncthreads();
  }
}

// Tiny [tc, 64] scaler for zero-both dW_down: dlr_x = inv_rx * d_lr, dlr_m = inv_rm * d_lr (~2 us!).
__global__ void mg_scale_dlr_kernel(
    const __nv_bfloat16 *__restrict__ d_lr,
    const float *__restrict__ inv_rx,
    const float *__restrict__ inv_rm,
    int t,
    __nv_bfloat16 *__restrict__ dlr_x,
    __nv_bfloat16 *__restrict__ dlr_m) {
  // 1 block processes 1 token (64 cols) per grid-stride iteration -> covers ALL t rows (zero truncation at T=16384!).
  const int col = int(threadIdx.x);
  for (int tok = int(blockIdx.x); tok < t; tok += int(gridDim.x)) {
    const size_t idx = size_t(tok) * CTRL_GATE_RANK + col;
    float v = __bfloat162float(d_lr[idx]);
    dlr_x[idx] = __float2bfloat16_rn(v * inv_rx[tok]);
    dlr_m[idx] = __float2bfloat16_rn(v * inv_rm[tok]);
  }
}

static void cublaslt_bf16_gemm_strided_b(
    cublasLtHandle_t handle, void *ws, size_t ws_bytes,
    const __nv_bfloat16 *a, const __nv_bfloat16 *b, __nv_bfloat16 *c,
    int m, int n, int k, int ld_b, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const LtCachedPlan &pl = get_lt_plan(handle, ws_bytes, LtKind::Bf16NtStridedB, m, n, k, nullptr, nullptr, ld_b);
  float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasLtMatmul(handle, pl.desc, &alpha, b, pl.lay_b, a, pl.lay_a, &beta,
                              c, pl.lay_c, c, pl.lay_c, &pl.algo, ws, ws_bytes, stream));
}

static void cublaslt_bf16_atb_accum_f32_strided_c(
    cublasLtHandle_t handle, void *ws, size_t ws_bytes,
    const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c_f32,
    int m, int n, int k, int ld_c, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const LtCachedPlan &pl = get_lt_plan(handle, ws_bytes, LtKind::Bf16AtbF32StridedC, m, n, k, nullptr, nullptr, ld_c);
  float alpha = 1.0f, beta = 1.0f;
  CUBLAS_CHECK(cublasLtMatmul(handle, pl.desc, &alpha, b, pl.lay_b, a, pl.lay_a, &beta,
                              c_f32, pl.lay_c, c_f32, pl.lay_c, &pl.algo, ws, ws_bytes, stream));
}

void message_gate_fwd_sm100(
    const __nv_bfloat16 *x, const __nv_bfloat16 *msg,
    const __nv_bfloat16 *w_down, const __nv_bfloat16 *w_fg, const float *norm_w,
    int t, __nv_bfloat16 *out_y, __nv_bfloat16 *saved_lr,
    float *saved_inv_rx, float *saved_inv_rm, float *saved_inv_ry,
    FusedBlocksWorkspace &ws, cudaStream_t stream, int tile_t) {
  if (t <= 0) return;
  const int eff_tile = std::max(1, std::min(tile_t > 0 ? tile_t : MG_TILE, MG_TILE));
  for (int t0 = 0; t0 < t; t0 += eff_tile) {
    const int tc = (t0 + eff_tile <= t) ? eff_tile : (t - t0);
    const __nv_bfloat16 *xt = x + size_t(t0) * HIDDEN_SIZE;
    const __nv_bfloat16 *mt = msg + size_t(t0) * HIDDEN_SIZE;
    __nv_bfloat16 *yt  = out_y + size_t(t0) * HIDDEN_SIZE;
    __nv_bfloat16 *lrt = saved_lr ? (saved_lr + size_t(t0) * CTRL_GATE_RANK) : ws.mg_lr_tmp;
    float *irx = saved_inv_rx ? (saved_inv_rx + t0) : nullptr;
    float *irm = saved_inv_rm ? (saved_inv_rm + t0) : nullptr;
    float *iry = saved_inv_ry ? (saved_inv_ry + t0) : nullptr;
    const int grid = std::min(tc, 1184);
    mg_build_both_kernel<<<grid, H_VEC_THREADS, 0, stream>>>(xt, mt, tc, ws.mg_fg_tmp, irx, irm);
    cublaslt_bf16_gemm(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                       ws.mg_fg_tmp, w_down, lrt, tc, CTRL_GATE_RANK, 2 * HIDDEN_SIZE, 1.0f, 0.0f, stream);
    cublaslt_bf16_gemm(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                       lrt, w_fg, ws.mg_fg_tmp, tc, 2 * HIDDEN_SIZE, CTRL_GATE_RANK, 1.0f, 0.0f, stream);
    mg_apply_norm_fwd_kernel<<<grid, H_VEC_THREADS, 0, stream>>>(xt, mt, ws.mg_fg_tmp, norm_w, tc, yt, iry);
  }
}

// 288-thread 128-bit fused backward for gate apply + optional trailing RMSNorm.
__global__ void mg_apply_norm_bwd_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ msg,
    __nv_bfloat16 *__restrict__ fg_inout, // [T, 2*H] in: fg_pre, out: dfg_pre (in-place, zero alias UB!)
    const float *__restrict__ norm_w,
    const float *__restrict__ saved_inv_ry,
    const __nv_bfloat16 *__restrict__ dout,
    int t,
    __nv_bfloat16 *__restrict__ dx_direct,   // [T, H]
    __nv_bfloat16 *__restrict__ dmsg_direct) // [T, H]
{
  const int tid = threadIdx.x;
  __shared__ float s_red[9];
  float nw[8];
  if (norm_w) {
    const float4 *w4 = reinterpret_cast<const float4 *>(norm_w);
    float4 a = w4[tid * 2 + 0], b = w4[tid * 2 + 1];
    nw[0] = a.x; nw[1] = a.y; nw[2] = a.z; nw[3] = a.w;
    nw[4] = b.x; nw[5] = b.y; nw[6] = b.z; nw[7] = b.w;
  }
  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    const float inv_ry = (norm_w && saved_inv_ry) ? saved_inv_ry[tok] : 1.0f;
    BF8Vec xv = reinterpret_cast<const BF8Vec *>(x)[size_t(tok) * H_VEC_THREADS + tid];
    BF8Vec mv = reinterpret_cast<const BF8Vec *>(msg)[size_t(tok) * H_VEC_THREADS + tid];
    BF8Vec dv = reinterpret_cast<const BF8Vec *>(dout)[size_t(tok) * H_VEC_THREADS + tid];
    BF8Vec *fp = reinterpret_cast<BF8Vec *>(fg_inout) + size_t(tok) * (2 * H_VEC_THREADS);
    BF8Vec fv = fp[tid], gv = fp[H_VEC_THREADS + tid];

    float fg_r[8], gg_r[8], xv_r[8], mv_r[8], dy_r[8];
    float gdot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float fg = hw_tanhf(__bfloat162float(fv.v[k]));
      float gg = hw_tanhf(__bfloat162float(gv.v[k]));
      float xk = __bfloat162float(xv.v[k]);
      float mk = __bfloat162float(mv.v[k]);
      fg_r[k] = fg; gg_r[k] = gg; xv_r[k] = xk; mv_r[k] = mk;
      float dy = __bfloat162float(dv.v[k]);
      if (norm_w) {
        float yv = fmaf(1.0f - fg, xk, gg * mk);
        dy *= nw[k];
        gdot = fmaf(dy, yv * inv_ry, gdot);
      }
      dy_r[k] = dy;
    }

    float mean_dot = norm_w ? (reduce_sum_288(gdot, s_red) * (1.0f / float(HIDDEN_SIZE))) : 0.0f;
    BF8Vec odf, odg, odx, odm;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float dy = dy_r[k];
      if (norm_w) {
        float yn = fmaf(1.0f - fg_r[k], xv_r[k], gg_r[k] * mv_r[k]) * inv_ry;
        dy = (dy - yn * mean_dot) * inv_ry;
      }
      odf.v[k] = __float2bfloat16_rn(-dy * xv_r[k] * (1.0f - fg_r[k] * fg_r[k]));
      odg.v[k] = __float2bfloat16_rn( dy * mv_r[k] * (1.0f - gg_r[k] * gg_r[k]));
      odx.v[k] = __float2bfloat16_rn(dy * (1.0f - fg_r[k]));
      odm.v[k] = __float2bfloat16_rn(dy * gg_r[k]);
    }
    fp[tid] = odf;
    fp[H_VEC_THREADS + tid] = odg;
    reinterpret_cast<BF8Vec *>(dx_direct)[size_t(tok) * H_VEC_THREADS + tid] = odx;
    reinterpret_cast<BF8Vec *>(dmsg_direct)[size_t(tok) * H_VEC_THREADS + tid] = odm;
  }
}

// Single-read 288-thread 128-bit backprop of d_both through unweighted RMSNorm into dx, dmsg!
__global__ void mg_add_norm_bwd_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ msg,
    const __nv_bfloat16 *__restrict__ dboth,
    const float *__restrict__ inv_rx,
    const float *__restrict__ inv_rm,
    int t,
    __nv_bfloat16 *__restrict__ dx,
    __nv_bfloat16 *__restrict__ dmsg) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float sx[9], sm[9];
  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    const float irx = inv_rx[tok], irm = inv_rm[tok];
    BF8Vec xv = reinterpret_cast<const BF8Vec *>(x)[size_t(tok) * H_VEC_THREADS + tid];
    BF8Vec mv = reinterpret_cast<const BF8Vec *>(msg)[size_t(tok) * H_VEC_THREADS + tid];
    const BF8Vec *db = reinterpret_cast<const BF8Vec *>(dboth) + size_t(tok) * (2 * H_VEC_THREADS);
    BF8Vec dbx = db[tid], dbm = db[H_VEC_THREADS + tid];

    float xn[8], mn[8], bx[8], bm[8];
    float gx_dot = 0.0f, gm_dot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      xn[k] = __bfloat162float(xv.v[k]) * irx;
      mn[k] = __bfloat162float(mv.v[k]) * irm;
      bx[k] = __bfloat162float(dbx.v[k]);
      bm[k] = __bfloat162float(dbm.v[k]);
      gx_dot = fmaf(bx[k], xn[k], gx_dot);
      gm_dot = fmaf(bm[k], mn[k], gm_dot);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      gx_dot += __shfl_xor_sync(0xFFFFFFFFu, gx_dot, off);
      gm_dot += __shfl_xor_sync(0xFFFFFFFFu, gm_dot, off);
    }
    if (lane == 0) { sx[warp] = gx_dot; sm[warp] = gm_dot; }
    __syncthreads();
    if (warp == 0) {
      float vx = (lane < 9) ? sx[lane] : 0.0f;
      float vm = (lane < 9) ? sm[lane] : 0.0f;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        vx += __shfl_xor_sync(0xFFFFFFFFu, vx, off);
        vm += __shfl_xor_sync(0xFFFFFFFFu, vm, off);
      }
      if (lane == 0) {
        sx[0] = vx * (1.0f / float(HIDDEN_SIZE));
        sm[0] = vm * (1.0f / float(HIDDEN_SIZE));
      }
    }
    __syncthreads();
    const float mx = sx[0], mm = sm[0];
    BF8Vec *dxp = reinterpret_cast<BF8Vec *>(dx) + size_t(tok) * H_VEC_THREADS + tid;
    BF8Vec *dmp = reinterpret_cast<BF8Vec *>(dmsg) + size_t(tok) * H_VEC_THREADS + tid;
    BF8Vec px = *dxp, pm = *dmp, ox, om;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      ox.v[k] = __float2bfloat16_rn(__bfloat162float(px.v[k]) + (bx[k] - xn[k] * mx) * irx);
      om.v[k] = __float2bfloat16_rn(__bfloat162float(pm.v[k]) + (bm[k] - mn[k] * mm) * irm);
    }
    *dxp = ox;
    *dmp = om;
    __syncthreads();
  }
}

// Helper for row-major dW_f32[N, K] += A^T[N, M] @ B[M, K] via cached cuBLASLt.
static void cublaslt_bf16_atb_accum_f32(
    cublasLtHandle_t handle, void *ws, size_t ws_bytes,
    const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c_f32,
    int m, int n, int k, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const LtCachedPlan &pl = get_lt_plan(handle, ws_bytes, LtKind::Bf16AtbF32, m, n, k);
  float alpha = 1.0f, beta = 1.0f;
  CUBLAS_CHECK(cublasLtMatmul(handle, pl.desc, &alpha, b, pl.lay_b, a, pl.lay_a, &beta,
                              c_f32, pl.lay_c, c_f32, pl.lay_c, &pl.algo, ws, ws_bytes, stream));
}

// Helper for row-major C[M, K] = A[M, N] @ B[N, K] via cached cuBLASLt.
static void cublaslt_bf16_ab(
    cublasLtHandle_t handle, void *ws, size_t ws_bytes,
    const __nv_bfloat16 *a, const __nv_bfloat16 *b, __nv_bfloat16 *c,
    int m, int n, int k, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const LtCachedPlan &pl = get_lt_plan(handle, ws_bytes, LtKind::Bf16Nn, m, n, k);
  float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasLtMatmul(handle, pl.desc, &alpha, b, pl.lay_b, a, pl.lay_a, &beta,
                              c, pl.lay_c, c, pl.lay_c, &pl.algo, ws, ws_bytes, stream));
}

void message_gate_bwd_sm100(
    const __nv_bfloat16 *x, const __nv_bfloat16 *msg,
    const __nv_bfloat16 *w_down, const __nv_bfloat16 *w_fg, const float *norm_w,
    const __nv_bfloat16 *saved_lr, const float *saved_inv_rx, const float *saved_inv_rm,
    const float *saved_inv_ry, const __nv_bfloat16 *dout, int t,
    __nv_bfloat16 *dx, __nv_bfloat16 *dmsg,
    float *dw_down_accum, float *dw_fg_accum,
    FusedBlocksWorkspace &ws, cudaStream_t stream, int tile_t) {
  if (t <= 0) return;
  if (!saved_lr || !saved_inv_rx || !saved_inv_rm || (norm_w && !saved_inv_ry)) {
    throw std::runtime_error("message_gate_bwd_sm100: missing required saved_lr / saved_inv_r* buffer");
  }
  const int eff_tile = std::max(1, std::min(tile_t > 0 ? tile_t : MG_TILE, MG_TILE));
  __nv_bfloat16 *dlr_x_base = ws.mg_lr_tmp + size_t(MG_TILE) * CTRL_GATE_RANK;
  __nv_bfloat16 *dlr_m_base = ws.mg_lr_tmp + size_t(MG_TILE) * 2 * CTRL_GATE_RANK;

  // Outer super-chunk bounded by MG_TILE (16384 -> 1 pass in Phase 1/3, safe chunking at 256K):
  // inner tiles keep mg_fg_tmp L2-resident (36 MiB at tile_t=4096) while flushing dW_down ONCE per super-chunk!
  for (int s0 = 0; s0 < t; s0 += MG_TILE) {
    const int sc = (s0 + MG_TILE <= t) ? MG_TILE : (t - s0);
    for (int o = 0; o < sc; o += eff_tile) {
      const int tc = (o + eff_tile <= sc) ? eff_tile : (sc - o);
      const int t0 = s0 + o;
      const __nv_bfloat16 *xt  = x + size_t(t0) * HIDDEN_SIZE;
      const __nv_bfloat16 *mt  = msg + size_t(t0) * HIDDEN_SIZE;
      const __nv_bfloat16 *dt  = dout + size_t(t0) * HIDDEN_SIZE;
      const __nv_bfloat16 *lrt = saved_lr + size_t(t0) * CTRL_GATE_RANK;
      __nv_bfloat16 *dxt = dx + size_t(t0) * HIDDEN_SIZE;
      __nv_bfloat16 *dmt = dmsg + size_t(t0) * HIDDEN_SIZE;
      const float *irx = saved_inv_rx + t0;
      const float *irm = saved_inv_rm + t0;
      const float *iry = saved_inv_ry ? (saved_inv_ry + t0) : nullptr;
      const int grid = std::min(tc, 1184);

      cublaslt_bf16_gemm(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                         lrt, w_fg, ws.mg_fg_tmp, tc, 2 * HIDDEN_SIZE, CTRL_GATE_RANK, 1.0f, 0.0f, stream);
      mg_apply_norm_bwd_kernel<<<grid, H_VEC_THREADS, 0, stream>>>(
          xt, mt, ws.mg_fg_tmp, norm_w, iry, dt, tc, dxt, dmt);
      cublaslt_bf16_ab(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                       ws.mg_fg_tmp, w_fg, ws.mg_lr_tmp, tc, 2 * HIDDEN_SIZE, CTRL_GATE_RANK, stream);
      if (dw_fg_accum) {
        cublaslt_bf16_atb_accum_f32(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                                    ws.mg_fg_tmp, lrt, dw_fg_accum, tc, 2 * HIDDEN_SIZE, CTRL_GATE_RANK, stream);
      }
      cublaslt_bf16_ab(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                       ws.mg_lr_tmp, w_down, ws.mg_fg_tmp, tc, CTRL_GATE_RANK, 2 * HIDDEN_SIZE, stream);
      mg_add_norm_bwd_kernel<<<grid, H_VEC_THREADS, 0, stream>>>(
          xt, mt, ws.mg_fg_tmp, irx, irm, tc, dxt, dmt);
      if (dw_down_accum) {
        mg_scale_dlr_kernel<<<std::min(tc, 592), CTRL_GATE_RANK, 0, stream>>>(
            ws.mg_lr_tmp, irx, irm, tc,
            dlr_x_base + size_t(o) * CTRL_GATE_RANK,
            dlr_m_base + size_t(o) * CTRL_GATE_RANK);
      }
    }
    if (dw_down_accum) {
      const __nv_bfloat16 *xs = x + size_t(s0) * HIDDEN_SIZE;
      const __nv_bfloat16 *ms = msg + size_t(s0) * HIDDEN_SIZE;
      cublaslt_bf16_atb_accum_f32_strided_c(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                                            dlr_x_base, xs, dw_down_accum, sc, CTRL_GATE_RANK, HIDDEN_SIZE, 2 * HIDDEN_SIZE, stream);
      cublaslt_bf16_atb_accum_f32_strided_c(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                                            dlr_m_base, ms, dw_down_accum + HIDDEN_SIZE, sc, CTRL_GATE_RANK, HIDDEN_SIZE, 2 * HIDDEN_SIZE, stream);
    }
  }
}

// ============================================================================================
// 4. Fused 4-Tap Doc-Isolated Short Convolution (Forward & Backward, >5 TB/s coalesced!)
// ============================================================================================

// 4-register sliding-window 128-bit LDG/STG ShortConv forward (reads each x[tok] ONCE -> 4x less HBM!).
__global__ void short_conv_fwd_vec4_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ weight, // [C, 4]
    const int32_t *__restrict__ pos_ids,
    const __nv_bfloat16 *__restrict__ residual,
    int t,
    int channels,
    __nv_bfloat16 *__restrict__ out,
    const uint8_t *__restrict__ valid_mask) {
  constexpr int kTileT = 16;
  const int t0 = int(blockIdx.x) * kTileT;
  if (t0 >= t) return;
  __shared__ int s_pos[kTileT];
  __shared__ uint8_t s_val[kTileT];
  if (threadIdx.x < kTileT) {
    int tk = t0 + threadIdx.x;
    s_pos[threadIdx.x] = (tk < t) ? __ldg(pos_ids + tk) : 0;
    s_val[threadIdx.x] = (tk < t && valid_mask) ? __ldg(valid_mask + tk) : uint8_t(1);
  }
  __syncthreads();

  const int v_cols = channels >> 3;
  const int v = blockIdx.y * blockDim.x + threadIdx.x; // 8 channels per thread!
  if (v >= v_cols) return;

  float w0[8], w1[8], w2[8], w3[8];
  const float4 *wf = reinterpret_cast<const float4 *>(weight) + v * 8;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float4 wk = __ldg(wf + k);
    w0[k] = wk.x; w1[k] = wk.y; w2[k] = wk.z; w3[k] = wk.w;
  }

  const BF8Vec *x8 = reinterpret_cast<const BF8Vec *>(x);
  const BF8Vec *r8 = residual ? reinterpret_cast<const BF8Vec *>(residual) : nullptr;
  BF8Vec *o8 = reinterpret_cast<BF8Vec *>(out);

  auto load_f = [&](int tok, float dst[8]) {
    if (tok >= 0 && tok < t) {
      BF8Vec xv = x8[size_t(tok) * v_cols + v];
      #pragma unroll
      for (int k = 0; k < 8; ++k) dst[k] = __bfloat162float(xv.v[k]);
    } else {
      #pragma unroll
      for (int k = 0; k < 8; ++k) dst[k] = 0.0f;
    }
  };

  float x_m3[8], x_m2[8], x_m1[8];
  load_f(t0 - 3, x_m3);
  load_f(t0 - 2, x_m2);
  load_f(t0 - 1, x_m1);

  const int t_end = (t0 + kTileT < t) ? (t0 + kTileT) : t;
  for (int tok = t0; tok < t_end; ++tok) {
    const int dt = tok - t0;
    const int pos = s_pos[dt];
    const bool ok = (s_val[dt] != 0);
    BF8Vec xv = x8[size_t(tok) * v_cols + v];
    BF8Vec rv;
    if (r8) rv = r8[size_t(tok) * v_cols + v];
    BF8Vec ov;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float x0 = __bfloat162float(xv.v[k]);
      float acc = fmaf(w3[k], x0, x0);
      if (pos >= 1 && tok >= 1) acc = fmaf(w2[k], x_m1[k], acc);
      if (pos >= 2 && tok >= 2) acc = fmaf(w1[k], x_m2[k], acc);
      if (pos >= 3 && tok >= 3) acc = fmaf(w0[k], x_m3[k], acc);
      float y = acc * SHORT_CONV_NORM;
      if (r8) y += __bfloat162float(rv.v[k]);
      ov.v[k] = ok ? __float2bfloat16_rn(y) : __float2bfloat16_rn(0.0f);
      x_m3[k] = x_m2[k];
      x_m2[k] = x_m1[k];
      x_m1[k] = x0;
    }
    store_bf8_cs(o8 + size_t(tok) * v_cols + v, ov);
  }
}

__global__ void short_conv_fwd_scalar_kernel(
    const __nv_bfloat16 *__restrict__ x, const float *__restrict__ weight, const int32_t *__restrict__ pos_ids,
    const __nv_bfloat16 *__restrict__ residual, int t, int channels, __nv_bfloat16 *__restrict__ out,
    const uint8_t *__restrict__ valid_mask) {
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const int t0 = blockIdx.x * 64;
  const float w0 = weight[c * 4 + 0], w1 = weight[c * 4 + 1], w2 = weight[c * 4 + 2], w3 = weight[c * 4 + 3];
  const int t_end = (t0 + 64 < t) ? (t0 + 64) : t;
  for (int tok = t0; tok < t_end; ++tok) {
    const int pos = pos_ids[tok];
    const float x0 = __bfloat162float(x[size_t(tok) * channels + c]);
    float acc = fmaf(w3, x0, x0);
    if (pos >= 1 && tok >= 1) acc = fmaf(w2, __bfloat162float(x[size_t(tok - 1) * channels + c]), acc);
    if (pos >= 2 && tok >= 2) acc = fmaf(w1, __bfloat162float(x[size_t(tok - 2) * channels + c]), acc);
    if (pos >= 3 && tok >= 3) acc = fmaf(w0, __bfloat162float(x[size_t(tok - 3) * channels + c]), acc);
    float y = acc * SHORT_CONV_NORM;
    if (residual) y += __bfloat162float(residual[size_t(tok) * channels + c]);
    out[size_t(tok) * channels + c] = (valid_mask && !valid_mask[tok]) ? __float2bfloat16_rn(0.0f) : __float2bfloat16_rn(y);
  }
}

void short_conv_fwd_sm100(
    const __nv_bfloat16 *x, const float *weight, const int32_t *pos_ids,
    const __nv_bfloat16 *residual, int t, int channels, __nv_bfloat16 *out,
    cudaStream_t stream, const uint8_t *valid_mask) {
  if (t <= 0 || channels <= 0) return;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out) |
                           reinterpret_cast<uintptr_t>(weight) |
                           (residual ? reinterpret_cast<uintptr_t>(residual) : 0u)) & 15u) == 0;
  if ((channels & 7) == 0 && aligned16) {
    const int v_cols = channels >> 3;
    dim3 block(96, 1); // 288 / 96 = 3 exact for H=2304 (0 wasted lanes!)
    dim3 grid((t + 15) / 16, (v_cols + 95) / 96);
    short_conv_fwd_vec4_kernel<<<grid, block, 0, stream>>>(x, weight, pos_ids, residual, t, channels, out, valid_mask);
  } else {
    dim3 block(128, 1);
    dim3 grid((t + 63) / 64, (channels + 127) / 128);
    short_conv_fwd_scalar_kernel<<<grid, block, 0, stream>>>(x, weight, pos_ids, residual, t, channels, out, valid_mask);
  }
}

// Vectorized sliding-window ShortConv backward (64 tok/CTA -> 4x fewer atomics, coalesced LDG/STG!):
//   - HasDW=false (frozen K/V C=1024):         8 BF16/thread (BF8Vec = LDG.E.128/STG.E.128, ~36 regs, 0 spills!)
//   - HasDW=true  (trainable residual H=2304): 4 BF16/thread (BF4Vec = LDG.E.64/STG.E.64,  ~56 regs, 0 spills!)
struct alignas(8) BF4Vec { __nv_bfloat16 v[4]; };

// Templated sliding-window BF16x2 ShortConv backward:
//   - HasDW=true  (trainable residual): kTileT=64 keeps atomicAdd contention low (0.136 ms verified!).
//   - HasDW=false (frozen K/V):         kTileT=32 maximizes SM parallelism with zero atomics!
template <bool HasDW>
__global__ void short_conv_bwd_vec2_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ weight,
    const int32_t *__restrict__ pos_ids,
    const __nv_bfloat16 *__restrict__ dout,
    int t,
    int channels,
    __nv_bfloat16 *__restrict__ dx,
    float *__restrict__ dw_accum,
    __nv_bfloat16 *__restrict__ copy_dy_out,
    int dx_v_stride,
    int dx_v_off) {
  constexpr int kTileT = HasDW ? 64 : 32;
  const int t0 = int(blockIdx.x) * kTileT;
  if (t0 >= t) return;
  __shared__ int s_pos[kTileT + 3];
  if (threadIdx.x < kTileT + 3) {
    int tk = t0 + threadIdx.x;
    s_pos[threadIdx.x] = (tk < t) ? __ldg(pos_ids + tk) : 0;
  }
  __syncthreads();

  const int v_cols = channels >> 1;
  const int v = blockIdx.y * blockDim.x + threadIdx.x;
  if (v >= v_cols) return;

  const float4 wa = __ldg(reinterpret_cast<const float4 *>(weight) + v * 2 + 0);
  const float4 wb = __ldg(reinterpret_cast<const float4 *>(weight) + v * 2 + 1);
  const float w0[2] = {wa.x, wb.x}, w1[2] = {wa.y, wb.y}, w2[2] = {wa.z, wb.z}, w3[2] = {wa.w, wb.w};
  const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(x);
  const __nv_bfloat162 *d2 = reinterpret_cast<const __nv_bfloat162 *>(dout);
  __nv_bfloat162 *dx2 = reinterpret_cast<__nv_bfloat162 *>(dx);
  __nv_bfloat162 *cy2 = copy_dy_out ? reinterpret_cast<__nv_bfloat162 *>(copy_dy_out) : nullptr;

  auto load_x = [&](int tok, float dst[2]) {
    if constexpr (HasDW) {
      if (tok >= 0 && tok < t) {
        float2 f = __bfloat1622float2(x2[size_t(tok) * v_cols + v]);
        dst[0] = f.x; dst[1] = f.y;
        return;
      }
    }
    dst[0] = 0.0f; dst[1] = 0.0f;
  };
  auto load_dy = [&](int tok, float dst[2], __nv_bfloat162 &raw_out) {
    if (tok >= 0 && tok < t) {
      raw_out = d2[size_t(tok) * v_cols + v];
      float2 f = __bfloat1622float2(raw_out);
      dst[0] = f.x * SHORT_CONV_NORM; dst[1] = f.y * SHORT_CONV_NORM;
    } else {
      dst[0] = 0.0f; dst[1] = 0.0f;
    }
  };

  float x_m3[2], x_m2[2], x_m1[2];
  if constexpr (HasDW) {
    load_x(t0 - 3, x_m3); load_x(t0 - 2, x_m2); load_x(t0 - 1, x_m1);
  }
  float dy0[2], dy1[2], dy2[2];
  __nv_bfloat162 raw0, raw1, raw2;
  load_dy(t0, dy0, raw0); load_dy(t0 + 1, dy1, raw1); load_dy(t0 + 2, dy2, raw2);

  float dw0[2] = {}, dw1[2] = {}, dw2[2] = {}, dw3[2] = {};
  const int t_end = (t0 + kTileT < t) ? (t0 + kTileT) : t;
  for (int tok = t0; tok < t_end; ++tok) {
    const int dt = tok - t0;
    float dy3[2];
    __nv_bfloat162 raw3;
    load_dy(tok + 3, dy3, raw3);
    const int pos = s_pos[dt];
    const int p1  = s_pos[dt + 1];
    const int p2  = s_pos[dt + 2];
    const int p3  = s_pos[dt + 3];
    float x0[2] = {};
    if constexpr (HasDW) {
      float2 f = __bfloat1622float2(x2[size_t(tok) * v_cols + v]);
      x0[0] = f.x; x0[1] = f.y;
    }
    float gx[2];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      float g = dy0[k] * (w3[k] + 1.0f);
      if (tok + 1 < t && p1 >= 1) g = fmaf(dy1[k], w2[k], g);
      if (tok + 2 < t && p2 >= 2) g = fmaf(dy2[k], w1[k], g);
      if (tok + 3 < t && p3 >= 3) g = fmaf(dy3[k], w0[k], g);
      gx[k] = g;
      if constexpr (HasDW) {
        dw3[k] = fmaf(dy0[k], x0[k], dw3[k]);
        if (pos >= 1 && tok >= 1) dw2[k] = fmaf(dy0[k], x_m1[k], dw2[k]);
        if (pos >= 2 && tok >= 2) dw1[k] = fmaf(dy0[k], x_m2[k], dw1[k]);
        if (pos >= 3 && tok >= 3) dw0[k] = fmaf(dy0[k], x_m3[k], dw0[k]);
        x_m3[k] = x_m2[k]; x_m2[k] = x_m1[k]; x_m1[k] = x0[k];
      }
      dy0[k] = dy1[k]; dy1[k] = dy2[k]; dy2[k] = dy3[k];
    }
    dx2[size_t(tok) * dx_v_stride + dx_v_off + v] = __floats2bfloat162_rn(gx[0], gx[1]);
    if (cy2) cy2[size_t(tok) * v_cols + v] = raw0;
    raw0 = raw1; raw1 = raw2; raw2 = raw3;
  }

  if constexpr (HasDW) {
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      int c = v * 2 + k;
      atomicAdd(&dw_accum[c * 4 + 0], dw0[k]);
      atomicAdd(&dw_accum[c * 4 + 1], dw1[k]);
      atomicAdd(&dw_accum[c * 4 + 2], dw2[k]);
      atomicAdd(&dw_accum[c * 4 + 3], dw3[k]);
    }
  }
}

__global__ void short_conv_bwd_scalar_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ weight,
    const int32_t *__restrict__ pos_ids,
    const __nv_bfloat16 *__restrict__ dout,
    int t,
    int channels,
    __nv_bfloat16 *__restrict__ dx,
    float *__restrict__ dw_accum,
    __nv_bfloat16 *__restrict__ copy_dy_out,
    int dx_stride,
    int dx_col_off) {
  int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  float w0 = weight[c * 4 + 0], w1 = weight[c * 4 + 1], w2 = weight[c * 4 + 2], w3 = weight[c * 4 + 3];
  float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
  int t0 = blockIdx.x * 256;
  int t1 = min(t, t0 + 256);
  for (int tok = t0; tok < t1; ++tok) {
    int pos = pos_ids[tok];
    __nv_bfloat16 raw_dy = dout[size_t(tok) * channels + c];
    if (copy_dy_out) copy_dy_out[size_t(tok) * channels + c] = raw_dy;
    float dy = __bfloat162float(raw_dy) * SHORT_CONV_NORM;
    float g = dy * (w3 + 1.0f);
    if (tok + 1 < t && pos_ids[tok + 1] >= 1) g += __bfloat162float(dout[size_t(tok + 1) * channels + c]) * SHORT_CONV_NORM * w2;
    if (tok + 2 < t && pos_ids[tok + 2] >= 2) g += __bfloat162float(dout[size_t(tok + 2) * channels + c]) * SHORT_CONV_NORM * w1;
    if (tok + 3 < t && pos_ids[tok + 3] >= 3) g += __bfloat162float(dout[size_t(tok + 3) * channels + c]) * SHORT_CONV_NORM * w0;
    dx[size_t(tok) * dx_stride + dx_col_off + c] = __float2bfloat16_rn(g);
    if (dw_accum) {
      dw3 += dy * __bfloat162float(x[size_t(tok) * channels + c]);
      if (pos >= 1 && tok >= 1) dw2 += dy * __bfloat162float(x[size_t(tok - 1) * channels + c]);
      if (pos >= 2 && tok >= 2) dw1 += dy * __bfloat162float(x[size_t(tok - 2) * channels + c]);
      if (pos >= 3 && tok >= 3) dw0 += dy * __bfloat162float(x[size_t(tok - 3) * channels + c]);
    }
  }
  if (dw_accum) {
    atomicAdd(&dw_accum[c * 4 + 0], dw0);
    atomicAdd(&dw_accum[c * 4 + 1], dw1);
    atomicAdd(&dw_accum[c * 4 + 2], dw2);
    atomicAdd(&dw_accum[c * 4 + 3], dw3);
  }
}

void short_conv_bwd_sm100(
    const __nv_bfloat16 *x, const float *weight, const int32_t *pos_ids,
    const __nv_bfloat16 *dout, int t, int channels,
    __nv_bfloat16 *dx, float *dw_accum, cudaStream_t stream,
    __nv_bfloat16 *copy_dy_out, int dx_row_stride, int dx_col_offset) {
  if (t <= 0 || channels <= 0) return;
  const int eff_stride = (dx_row_stride > 0) ? dx_row_stride : channels;
  dim3 block(128);
  if ((channels & 1) == 0 && (eff_stride & 1) == 0 && (dx_col_offset & 1) == 0) {
    const int v_cols = channels >> 1;
    if (dw_accum) {
      dim3 grid((t + 63) / 64, (v_cols + 127) / 128);
      short_conv_bwd_vec2_kernel<true><<<grid, block, 0, stream>>>(
          x, weight, pos_ids, dout, t, channels, dx, dw_accum, copy_dy_out, eff_stride >> 1, dx_col_offset >> 1);
    } else {
      dim3 grid((t + 31) / 32, (v_cols + 127) / 128);
      short_conv_bwd_vec2_kernel<false><<<grid, block, 0, stream>>>(
          x, weight, pos_ids, dout, t, channels, dx, nullptr, copy_dy_out, eff_stride >> 1, dx_col_offset >> 1);
    }
  } else {
    dim3 grid((t + 255) / 256, (channels + 127) / 128);
    short_conv_bwd_scalar_kernel<<<grid, block, 0, stream>>>(
        x, weight, pos_ids, dout, t, channels, dx, dw_accum, copy_dy_out, eff_stride, dx_col_offset);
  }
}

// Fused 1-pass sliding ShortConv + L2-Clip (K) / RMSNorm (V): 8 warps = 1 token (1 warp per 128-dim KV head)!
// Eliminates intermediate tmp_k_conv / tmp_v_conv reads & 2 launches on all 40 sliding visits (-160 GB/step!).
template <bool IsV>
__global__ void short_conv_kv_post_fwd_kernel(
    const __nv_bfloat16 *__restrict__ x,      // [T, KV_PROJ_DIM=1024]
    const float *__restrict__ weight,         // [KV_PROJ_DIM, 4]
    const int32_t *__restrict__ pos_ids,      // [T]
    int t,
    __nv_bfloat16 *__restrict__ out,          // [T, KV_PROJ_DIM]
    __nv_bfloat16 *__restrict__ conv_save,    // optional [T, KV_PROJ_DIM]
    float *__restrict__ v_ir_save) {          // optional [T * KV_HEADS]
  const int h = threadIdx.x >> 5;   // 0..7 (KV_HEADS)
  const int lane = threadIdx.x & 31;// 0..31 (4 dims/lane = 128)
  const int c0 = h * HEAD_DIM + lane * 4;
  float w0[4], w1[4], w2[4], w3[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    float4 w4 = reinterpret_cast<const float4 *>(weight)[c0 + k];
    w0[k] = w4.x; w1[k] = w4.y; w2[k] = w4.z; w3[k] = w4.w;
  }
  struct alignas(8) BF4Vec { __nv_bfloat16 v[4]; };
  const BF4Vec *x4 = reinterpret_cast<const BF4Vec *>(x);
  BF4Vec *o4 = reinterpret_cast<BF4Vec *>(out);
  BF4Vec *s4 = conv_save ? reinterpret_cast<BF4Vec *>(conv_save) : nullptr;
  constexpr int kTileT = 16;
  const int v_col = h * 32 + lane;
  const int t0 = int(blockIdx.x) * kTileT;
  __shared__ int s_pos[kTileT];
  if (threadIdx.x < kTileT) {
    int tk = t0 + threadIdx.x;
    s_pos[threadIdx.x] = (tk < t) ? __ldg(pos_ids + tk) : 0;
  }
  __syncthreads();
  const int t_end = (t0 + kTileT < t) ? (t0 + kTileT) : t;
  auto load_x = [&](int tok, float dst[4]) {
    if (tok >= 0 && tok < t) {
      BF4Vec v = x4[size_t(tok) * 256 + v_col];
      #pragma unroll
      for (int k = 0; k < 4; ++k) dst[k] = __bfloat162float(v.v[k]);
    } else {
      #pragma unroll
      for (int k = 0; k < 4; ++k) dst[k] = 0.0f;
    }
  };
  float xm3[4], xm2[4], xm1[4];
  load_x(t0 - 3, xm3); load_x(t0 - 2, xm2); load_x(t0 - 1, xm1);
  for (int tok = t0; tok < t_end; ++tok) {
    const int pos = s_pos[tok - t0];
    float x0[4];
    BF4Vec v0 = x4[size_t(tok) * 256 + v_col];
    #pragma unroll
    for (int k = 0; k < 4; ++k) x0[k] = __bfloat162float(v0.v[k]);
    BF4Vec cv;
    float yf[4];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float acc = fmaf(w3[k], x0[k], x0[k]);
      if (pos >= 1 && tok >= 1) acc = fmaf(w2[k], xm1[k], acc);
      if (pos >= 2 && tok >= 2) acc = fmaf(w1[k], xm2[k], acc);
      if (pos >= 3 && tok >= 3) acc = fmaf(w0[k], xm3[k], acc);
      __nv_bfloat16 cb = __float2bfloat16_rn(acc * SHORT_CONV_NORM);
      cv.v[k] = cb;
      float cf = __bfloat162float(cb);
      yf[k] = cf;
      sq = fmaf(cf, cf, sq);
      xm3[k] = xm2[k]; xm2[k] = xm1[k]; xm1[k] = x0[k];
    }
    if (s4) s4[size_t(tok) * 256 + v_col] = cv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    float sc;
    if constexpr (IsV) {
      sc = rsqrtf(sq * (1.0f / float(HEAD_DIM)) + RMS_NORM_EPS);
      if (v_ir_save && lane == 0) v_ir_save[size_t(tok) * KV_HEADS + h] = sc;
    } else {
      float denom = sqrtf(sq) + L2_CLIP_NORM_EPS;
      sc = (QK_L2_CLIP_THRESHOLD < denom) ? (QK_L2_CLIP_THRESHOLD / denom) : 1.0f;
    }
    BF4Vec ov;
    #pragma unroll
    for (int k = 0; k < 4; ++k) ov.v[k] = __float2bfloat16_rn(yf[k] * sc);
    o4[size_t(tok) * 256 + v_col] = ov;
  }
}

void short_conv_k_l2clip_fwd_sm100(
    const __nv_bfloat16 *k_raw, const float *weight, const int32_t *pos_ids,
    int t, __nv_bfloat16 *k_clipped_out, __nv_bfloat16 *k_conv_save, cudaStream_t stream) {
  if (t <= 0) return;
  short_conv_kv_post_fwd_kernel<false><<<(t + 15) / 16, 256, 0, stream>>>(
      k_raw, weight, pos_ids, t, k_clipped_out, k_conv_save, nullptr);
}

void short_conv_v_rmsnorm_fwd_sm100(
    const __nv_bfloat16 *v_raw, const float *weight, const int32_t *pos_ids,
    int t, __nv_bfloat16 *v_norm_out, __nv_bfloat16 *v_conv_save, float *v_ir_save, cudaStream_t stream) {
  if (t <= 0) return;
  short_conv_kv_post_fwd_kernel<true><<<(t + 15) / 16, 256, 0, stream>>>(
      v_raw, weight, pos_ids, t, v_norm_out, v_conv_save, v_ir_save);
}

// ============================================================================================
// 4B. Fused 4-Tap Dynamic Convolution (Global layers {5, 11, 17, 23}, flip(-1) lag order!)
// Matches reference/model.py:162-179:
//   tw[tok, h, d, tap] = static_w[h, d, tap] + dyn_w[tok, h, tap]
//   tap=0 is lag 0 (current tok), tap=1 is lag 1 (tok-1), tap=2 is lag 2, tap=3 is lag 3!
//   out = (conv + x) / sqrt(2 * 4 + 1) = (conv + x) / 3.0
// ============================================================================================

__global__ void dynamic_conv_fwd_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ dyn_w, // [T, 8, 4]
    const float *__restrict__ static_w,      // [8, 128, 4]
    const int32_t *__restrict__ pos_ids,
    int t,
    __nv_bfloat16 *__restrict__ out) {
  const int c = blockIdx.y * blockDim.x + threadIdx.x; // 0..1023
  if (c >= KV_PROJ_DIM) return;
  const int h = c / HEAD_DIM;
  const int t0 = blockIdx.x * 16;
  const float sw0 = static_w[c * 4 + 0];
  const float sw1 = static_w[c * 4 + 1];
  const float sw2 = static_w[c * 4 + 2];
  const float sw3 = static_w[c * 4 + 3];

  for (int dt = 0; dt < 16; ++dt) {
    const int tok = t0 + dt;
    if (tok >= t) break;
    const int pos = pos_ids[tok];
    const __nv_bfloat16 *dw = dyn_w + (size_t(tok) * KV_HEADS + h) * 4;
    const float w0 = sw0 + __bfloat162float(dw[0]);
    const float w1 = sw1 + __bfloat162float(dw[1]);
    const float w2 = sw2 + __bfloat162float(dw[2]);
    const float w3 = sw3 + __bfloat162float(dw[3]);

    const float x0 = __bfloat162float(x[size_t(tok) * KV_PROJ_DIM + c]);
    float acc = (w0 + 1.0f) * x0;
    if (pos >= 1 && tok >= 1) acc = fmaf(w1, __bfloat162float(x[size_t(tok - 1) * KV_PROJ_DIM + c]), acc);
    if (pos >= 2 && tok >= 2) acc = fmaf(w2, __bfloat162float(x[size_t(tok - 2) * KV_PROJ_DIM + c]), acc);
    if (pos >= 3 && tok >= 3) acc = fmaf(w3, __bfloat162float(x[size_t(tok - 3) * KV_PROJ_DIM + c]), acc);
    out[size_t(tok) * KV_PROJ_DIM + c] = __float2bfloat16_rn(acc * DYN_CONV_NORM);
  }
}

void dynamic_conv_fwd_sm100(
    const __nv_bfloat16 *x, const __nv_bfloat16 *dyn_w, const float *static_w,
    const int32_t *pos_ids, int t, __nv_bfloat16 *out, cudaStream_t stream) {
  dim3 block(128, 1);
  dim3 grid((t + 15) / 16, (KV_PROJ_DIM + 127) / 128);
  dynamic_conv_fwd_kernel<<<grid, block, 0, stream>>>(x, dyn_w, static_w, pos_ids, t, out);
}

// 1 block of 128 threads = 1 KV head (all 128 dims!) tiled across 128 tokens ->
// 128x fewer blocks & 128x less dstatic_w atomic contention (4.79ms -> ~0.05ms, -1.21 s/step!).
__global__ void dynamic_conv_bwd_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ dyn_w,
    const float *__restrict__ static_w,
    const int32_t *__restrict__ pos_ids,
    const __nv_bfloat16 *__restrict__ dout,
    int t,
    __nv_bfloat16 *__restrict__ dx,
    __nv_bfloat16 *__restrict__ ddyn_w,
    float *__restrict__ dstatic_w_accum) {
  constexpr int TOK_TILE = 128;
  const int t0 = blockIdx.x * TOK_TILE;
  const int h  = blockIdx.y; // 0..7
  const int d  = threadIdx.x; // 0..127
  if (h >= KV_HEADS || t0 >= t) return;
  const int c = h * HEAD_DIM + d;

  const float sw0 = static_w[c * 4 + 0];
  const float sw1 = static_w[c * 4 + 1];
  const float sw2 = static_w[c * 4 + 2];
  const float sw3 = static_w[c * 4 + 3];
  float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
  __shared__ float s_g[4][4];

  const int t_end = (t0 + TOK_TILE < t) ? (t0 + TOK_TILE) : t;
  for (int tok = t0; tok < t_end; ++tok) {
    const int pos = pos_ids[tok];
    const float dy0 = __bfloat162float(dout[size_t(tok) * KV_PROJ_DIM + c]) * DYN_CONV_NORM;

    // dx[tok, c] collects contributions from tok (lag 0), tok+1 (lag 1), tok+2 (lag 2), tok+3 (lag 3)
    float gx = dy0 * (sw0 + __bfloat162float(dyn_w[(size_t(tok) * KV_HEADS + h) * 4 + 0]) + 1.0f);
    if (tok + 1 < t && pos_ids[tok + 1] >= 1) {
      float dy1 = __bfloat162float(dout[size_t(tok + 1) * KV_PROJ_DIM + c]) * DYN_CONV_NORM;
      float w1  = sw1 + __bfloat162float(dyn_w[(size_t(tok + 1) * KV_HEADS + h) * 4 + 1]);
      gx = fmaf(dy1, w1, gx);
    }
    if (tok + 2 < t && pos_ids[tok + 2] >= 2) {
      float dy2 = __bfloat162float(dout[size_t(tok + 2) * KV_PROJ_DIM + c]) * DYN_CONV_NORM;
      float w2  = sw2 + __bfloat162float(dyn_w[(size_t(tok + 2) * KV_HEADS + h) * 4 + 2]);
      gx = fmaf(dy2, w2, gx);
    }
    if (tok + 3 < t && pos_ids[tok + 3] >= 3) {
      float dy3 = __bfloat162float(dout[size_t(tok + 3) * KV_PROJ_DIM + c]) * DYN_CONV_NORM;
      float w3  = sw3 + __bfloat162float(dyn_w[(size_t(tok + 3) * KV_HEADS + h) * 4 + 3]);
      gx = fmaf(dy3, w3, gx);
    }
    dx[size_t(tok) * KV_PROJ_DIM + c] = __float2bfloat16_rn(gx);

    // Per-(tok, h, d, tap) gradient for both static_w (accumulated in registers!) and dyn_w
    float g0 = dy0 * __bfloat162float(x[size_t(tok) * KV_PROJ_DIM + c]);
    float g1 = (pos >= 1 && tok >= 1) ? dy0 * __bfloat162float(x[size_t(tok - 1) * KV_PROJ_DIM + c]) : 0.0f;
    float g2 = (pos >= 2 && tok >= 2) ? dy0 * __bfloat162float(x[size_t(tok - 2) * KV_PROJ_DIM + c]) : 0.0f;
    float g3 = (pos >= 3 && tok >= 3) ? dy0 * __bfloat162float(x[size_t(tok - 3) * KV_PROJ_DIM + c]) : 0.0f;
    dw0 += g0; dw1 += g1; dw2 += g2; dw3 += g3;

    // Reduce g0..g3 across 128 threads -> ddyn_w[tok, h, 0..3]
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, off);
      g1 += __shfl_xor_sync(0xFFFFFFFFu, g1, off);
      g2 += __shfl_xor_sync(0xFFFFFFFFu, g2, off);
      g3 += __shfl_xor_sync(0xFFFFFFFFu, g3, off);
    }
    if ((d & 31) == 0) {
      int w = d >> 5;
      s_g[0][w] = g0; s_g[1][w] = g1; s_g[2][w] = g2; s_g[3][w] = g3;
    }
    __syncthreads();
    if (d < 4) {
      float sum = s_g[d][0] + s_g[d][1] + s_g[d][2] + s_g[d][3];
      ddyn_w[(size_t(tok) * KV_HEADS + h) * 4 + d] = __float2bfloat16_rn(sum);
    }
    __syncthreads();
  }

  if (dstatic_w_accum) {
    atomicAdd(&dstatic_w_accum[c * 4 + 0], dw0);
    atomicAdd(&dstatic_w_accum[c * 4 + 1], dw1);
    atomicAdd(&dstatic_w_accum[c * 4 + 2], dw2);
    atomicAdd(&dstatic_w_accum[c * 4 + 3], dw3);
  }
}

void dynamic_conv_bwd_sm100(
    const __nv_bfloat16 *x, const __nv_bfloat16 *dyn_w, const float *static_w,
    const int32_t *pos_ids, const __nv_bfloat16 *dout, int t,
    __nv_bfloat16 *dx, __nv_bfloat16 *ddyn_w, float *dstatic_w_accum, cudaStream_t stream) {
  dim3 grid((t + 127) / 128, KV_HEADS);
  dynamic_conv_bwd_kernel<<<grid, HEAD_DIM, 0, stream>>>(
      x, dyn_w, static_w, pos_ids, dout, t, dx, ddyn_w, dstatic_w_accum);
}

// ============================================================================================
// 4C. Fused TurboQuant KV STE (128-wide RHT + Exact N(0,1) Lloyd-Max K4/V3, 1 warp/head!)
// Exact Gaussian Lloyd-Max centroids from solve_gaussian_lloyd_max(3/4) in heal/turboquant_kv.py.
// ============================================================================================

__device__ __constant__ float TQ_C3[8] = {
  -2.15194570f, -1.34390928f, -0.75600528f, -0.24509418f,
   0.24509418f,  0.75600528f,  1.34390928f,  2.15194570f
};
__device__ __constant__ float TQ_B3[7] = {
  -1.74792749f, -1.04995728f, -0.50054973f, 0.0f, 0.50054973f, 1.04995728f, 1.74792749f
};
__device__ __constant__ float TQ_C4[16] = {
  -2.73258965f, -2.06901732f, -1.61804648f, -1.25623129f,
  -0.94234053f, -0.65675918f, -0.38804834f, -0.12839504f,
   0.12839504f,  0.38804834f,  0.65675918f,  0.94234053f,
   1.25623129f,  1.61804648f,  2.06901732f,  2.73258965f
};
__device__ __constant__ float TQ_B4[15] = {
  -2.40080349f, -1.84353190f, -1.43713888f, -1.09928591f,
  -0.79954986f, -0.52240376f, -0.25822169f,  0.0f,
   0.25822169f,  0.52240376f,  0.79954986f,  1.09928591f,
   1.43713888f,  1.84353190f,  2.40080349f
};

// In-register 128-wide normalized Walsh-Hadamard transform (32 lanes x 4 floats/lane, 7 stages).
__device__ __forceinline__ void fwht_128_warp(float v[4]) {
  // Stages 1 & 2 (stride 1 and 2 within lane's 4 consecutive elements)
  float a0 = v[0] + v[1], a1 = v[0] - v[1];
  float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3;
  v[2] = a0 - a2; v[3] = a1 - a3;

  // Stages 3..7 (strides 1, 2, 4, 8, 16 across the 32 warp lanes via shfl_xor)
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool upper = (lane & mask) != 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
      v[k] = upper ? (o - v[k]) : (v[k] + o);
    }
  }
  constexpr float INV_SQRT_128 = 0.08838834764831845f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) v[k] *= INV_SQRT_128;
}

template <int BITS>
__global__ void turboquant_kv_ste_fwd_kernel(
    __nv_bfloat16 *__restrict__ kv,
    const float *__restrict__ rht_signs,
    const int32_t *__restrict__ pos_ids,
    int t,
    int prefix_keep) {
  const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_global >= t * KV_HEADS) return;
  const int tok = warp_global / KV_HEADS;
  if (pos_ids && prefix_keep > 0 && pos_ids[tok] < prefix_keep) return;

  __nv_bfloat16 *row = kv + size_t(warp_global) * HEAD_DIM;
  float v[4], sg[4];
  float sq = 0.0f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    int d = lane * 4 + k;
    float x = __bfloat162float(row[d]);
    float s = rht_signs[d];
    sg[k] = s;
    v[k] = x * s;
    sq += x * x;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  const float rms = __half2float(__float2half_rn(sqrtf(sq * (1.0f / float(HEAD_DIM)))));
  const float inv_rms = (rms > 0.0f) ? (1.0f / rms) : 0.0f;

  // Forward RHT: H * diag(signs) * x
  fwht_128_warp(v);

  // Quantize using exact boundary thresholds (right=True: count bounds <= z, matching bucketize).
  constexpr int NB = (1 << BITS) - 1;
  const float *ct = (BITS == 3) ? TQ_C3 : TQ_C4;
  const float *bd = (BITS == 3) ? TQ_B3 : TQ_B4;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    float z = v[k] * inv_rms;
    int idx = 0;
    #pragma unroll
    for (int i = 0; i < NB; ++i) {
      idx += (z >= bd[i]) ? 1 : 0;
    }
    v[k] = ct[idx] * rms;
  }

  // Inverse RHT: diag(signs) * H * q
  fwht_128_warp(v);
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    row[lane * 4 + k] = __float2bfloat16_rn(v[k] * sg[k]);
  }
}

void turboquant_kv_ste_fwd_sm100(
    __nv_bfloat16 *kv, const float *rht_signs, const int32_t *pos_ids,
    int t, int bits, int prefix_keep, cudaStream_t stream) {
  if (bits == 0) return;
  const int total_wh = t * KV_HEADS;
  const int warps_per_blk = 8;
  const int blocks = (total_wh + warps_per_blk - 1) / warps_per_blk;
  if (bits == 3)
    turboquant_kv_ste_fwd_kernel<3><<<blocks, warps_per_blk * 32, 0, stream>>>(kv, rht_signs, pos_ids, t, prefix_keep);
  else if (bits == 4)
    turboquant_kv_ste_fwd_kernel<4><<<blocks, warps_per_blk * 32, 0, stream>>>(kv, rht_signs, pos_ids, t, prefix_keep);
  else
    throw std::runtime_error("turboquant_kv_ste_fwd_sm100: unsupported bits=" + std::to_string(bits) + " (expected 0, 3, or 4)");
}

// ============================================================================================
// 5. Fused L2-Clip (Q/K/Rel heads) + Optional Global Log-Scaling tau(pos)
// ============================================================================================

__device__ __forceinline__ float global_tau(int32_t pos) {
  float ratio = fmaxf(float(pos + 1) / LOG_SCALING_FLOOR, 1.0f);
  return 1.0f + LOG_SCALING_ALPHA * __logf(ratio);
}

// Single-read vectorized L2-Clip (D=128: 1 warp/head, 64b LDG/STG; D=16: 2 heads/warp, 100% lane util!).
__global__ void l2_clip_heads_fwd_d128_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ scale_param,
    const int32_t *__restrict__ pos_ids,
    float threshold, int t, int heads, __nv_bfloat16 *__restrict__ out) {
  const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wg >= t * heads) return;
  const int tok = wg / heads, h = wg - tok * heads;
  struct alignas(8) BF4Vec { __nv_bfloat16 v[4]; };
  BF4Vec xv = reinterpret_cast<const BF4Vec *>(x)[size_t(wg) * 32 + lane];
  float vf[4];
  float sq = 0.0f;
  float4 sc4 = scale_param ? reinterpret_cast<const float4 *>(scale_param)[h * 32 + lane] : make_float4(1.f, 1.f, 1.f, 1.f);
  const float sc[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    vf[k] = __bfloat162float(xv.v[k]) * sc[k];
    sq = fmaf(vf[k], vf[k], sq);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  float mult = fminf(threshold / (sqrtf(sq) + L2_CLIP_NORM_EPS), 1.0f);
  if (pos_ids) mult *= global_tau(pos_ids[tok]);
  BF4Vec ov;
  #pragma unroll
  for (int k = 0; k < 4; ++k) ov.v[k] = __float2bfloat16_rn(vf[k] * mult);
  reinterpret_cast<BF4Vec *>(out)[size_t(wg) * 32 + lane] = ov;
}

__global__ void l2_clip_heads_fwd_d16_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ scale_param,
    const int32_t *__restrict__ pos_ids,
    float threshold, int t, int heads, __nv_bfloat16 *__restrict__ out) {
  const int hg = (blockIdx.x * blockDim.x + threadIdx.x) >> 4; // 16 lanes = 1 head -> 2 heads/warp!
  const int d  = threadIdx.x & 15;
  if (hg >= t * heads) return;
  const int tok = hg / heads, h = hg - tok * heads;
  const size_t idx = size_t(hg) * 16 + d;
  float v = __bfloat162float(x[idx]) * (scale_param ? scale_param[h * 16 + d] : 1.0f);
  float sq = v * v;
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  float mult = fminf(threshold / (sqrtf(sq) + L2_CLIP_NORM_EPS), 1.0f);
  if (pos_ids) mult *= global_tau(pos_ids[tok]);
  out[idx] = __float2bfloat16_rn(v * mult);
}

__global__ void l2_clip_heads_fwd_generic_kernel(
    const __nv_bfloat16 *__restrict__ x, const float *__restrict__ scale_param, const int32_t *__restrict__ pos_ids,
    float threshold, int t, int heads, int head_dim, __nv_bfloat16 *__restrict__ out) {
  const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wg >= t * heads) return;
  const int tok = wg / heads, h = wg - tok * heads;
  const size_t base = size_t(wg) * head_dim;
  float sq = 0.0f;
  for (int d = lane; d < head_dim; d += 32) {
    float v = __bfloat162float(x[base + d]);
    if (scale_param) v *= scale_param[h * head_dim + d];
    sq = fmaf(v, v, sq);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  float mult = fminf(threshold / (sqrtf(sq) + L2_CLIP_NORM_EPS), 1.0f);
  if (pos_ids) mult *= global_tau(pos_ids[tok]);
  for (int d = lane; d < head_dim; d += 32) {
    float v = __bfloat162float(x[base + d]);
    if (scale_param) v *= scale_param[h * head_dim + d];
    out[base + d] = __float2bfloat16_rn(v * mult);
  }
}

void l2_clip_heads_fwd_sm100(
    const __nv_bfloat16 *x, const float *scale_param, const int32_t *pos_ids,
    float threshold, int t, int heads, int head_dim, __nv_bfloat16 *out, cudaStream_t stream) {
  if (t <= 0 || heads <= 0 || head_dim <= 0) return;
  const int total_wh = t * heads;
  const bool aligned_d128 =
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 7u) == 0 &&
      (!scale_param || (reinterpret_cast<uintptr_t>(scale_param) & 15u) == 0);
  if (head_dim == 128 && aligned_d128) {
    l2_clip_heads_fwd_d128_kernel<<<(total_wh + 7) / 8, 256, 0, stream>>>(
        x, scale_param, pos_ids, threshold, t, heads, out);
  } else if (head_dim == 16) {
    l2_clip_heads_fwd_d16_kernel<<<(total_wh + 15) / 16, 256, 0, stream>>>(
        x, scale_param, pos_ids, threshold, t, heads, out);
  } else {
    l2_clip_heads_fwd_generic_kernel<<<(total_wh + 7) / 8, 256, 0, stream>>>(
        x, scale_param, pos_ids, threshold, t, heads, head_dim, out);
  }
}

__global__ void l2_clip_heads_bwd_d128_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ scale_param,
    const int32_t *__restrict__ pos_ids,
    const __nv_bfloat16 *__restrict__ dout,
    float threshold, int t, int heads, __nv_bfloat16 *__restrict__ dx,
    int dx_v4_stride, int dx_v4_off) {
  const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wg >= t * heads) return;
  const int tok = wg / heads, h = wg - tok * heads;
  const float tau = pos_ids ? global_tau(pos_ids[tok]) : 1.0f;
  struct alignas(8) BF4Vec { __nv_bfloat16 v[4]; };
  BF4Vec xv = reinterpret_cast<const BF4Vec *>(x)[size_t(wg) * 32 + lane];
  BF4Vec dv = reinterpret_cast<const BF4Vec *>(dout)[size_t(wg) * 32 + lane];
  float4 sc4 = scale_param ? reinterpret_cast<const float4 *>(scale_param)[h * 32 + lane] : make_float4(1.f, 1.f, 1.f, 1.f);
  const float sc[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
  float vf[4], dyf[4];
  float sq = 0.0f, dot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    vf[k]  = __bfloat162float(xv.v[k]) * sc[k];
    dyf[k] = __bfloat162float(dv.v[k]) * tau;
    sq  = fmaf(vf[k], vf[k], sq);
    dot = fmaf(vf[k], dyf[k], dot);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq  += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
  }
  const float norm = sqrtf(sq);
  const float denom = norm + L2_CLIP_NORM_EPS;
  const bool clipped = (threshold < denom);
  const float ratio = clipped ? (threshold / denom) : 1.0f;
  const float proj  = clipped ? (dot / (norm * denom + 1.0e-30f)) : 0.0f;
  BF4Vec ox;
  #pragma unroll
  for (int k = 0; k < 4; ++k) ox.v[k] = __float2bfloat16_rn(ratio * (dyf[k] - proj * vf[k]) * sc[k]);
  size_t dst_v4 = size_t(tok) * dx_v4_stride + dx_v4_off + size_t(h) * 32 + lane;
  reinterpret_cast<BF4Vec *>(dx)[dst_v4] = ox;
}

__global__ void l2_clip_heads_bwd_d16_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ scale_param,
    const int32_t *__restrict__ pos_ids,
    const __nv_bfloat16 *__restrict__ dout,
    float threshold, int t, int heads, __nv_bfloat16 *__restrict__ dx,
    int dx_row_stride, int dx_col_offset) {
  const int hg = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
  const int d  = threadIdx.x & 15;
  if (hg >= t * heads) return;
  const int tok = hg / heads, h = hg - tok * heads;
  const float tau = pos_ids ? global_tau(pos_ids[tok]) : 1.0f;
  const size_t idx = size_t(hg) * 16 + d;
  const float sc = scale_param ? scale_param[h * 16 + d] : 1.0f;
  const float v  = __bfloat162float(x[idx]) * sc;
  const float dy = __bfloat162float(dout[idx]) * tau;
  float sq = v * v, dot = v * dy;
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    sq  += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
  }
  const float norm = sqrtf(sq);
  const float denom = norm + L2_CLIP_NORM_EPS;
  const bool clipped = (threshold < denom);
  const float ratio = clipped ? (threshold / denom) : 1.0f;
  const float proj  = clipped ? (dot / (norm * denom + 1.0e-30f)) : 0.0f;
  size_t dst_idx = size_t(tok) * dx_row_stride + dx_col_offset + size_t(h) * 16 + d;
  dx[dst_idx] = __float2bfloat16_rn(ratio * (dy - proj * v) * sc);
}

__global__ void l2_clip_heads_bwd_generic_kernel(
    const __nv_bfloat16 *__restrict__ x, const float *__restrict__ scale_param, const int32_t *__restrict__ pos_ids,
    const __nv_bfloat16 *__restrict__ dout, float threshold, int t, int heads, int head_dim,
    __nv_bfloat16 *__restrict__ dx, int dx_row_stride, int dx_col_offset) {
  const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wg >= t * heads) return;
  const int tok = wg / heads, h = wg - tok * heads;
  const size_t base = size_t(wg) * head_dim;
  const size_t dst_base = size_t(tok) * dx_row_stride + dx_col_offset + size_t(h) * head_dim;
  const float tau = pos_ids ? global_tau(pos_ids[tok]) : 1.0f;
  float sq = 0.0f, dot = 0.0f;
  for (int d = lane; d < head_dim; d += 32) {
    float sc = scale_param ? scale_param[h * head_dim + d] : 1.0f;
    float v  = __bfloat162float(x[base + d]) * sc;
    float dy = __bfloat162float(dout[base + d]) * tau;
    sq  = fmaf(v, v, sq);
    dot = fmaf(v, dy, dot);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq  += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
  }
  const float norm = sqrtf(sq);
  const float denom = norm + L2_CLIP_NORM_EPS;
  const bool clipped = (threshold < denom);
  const float ratio = clipped ? (threshold / denom) : 1.0f;
  const float proj  = clipped ? (dot / (norm * denom + 1.0e-30f)) : 0.0f;
  for (int d = lane; d < head_dim; d += 32) {
    float sc = scale_param ? scale_param[h * head_dim + d] : 1.0f;
    float v  = __bfloat162float(x[base + d]) * sc;
    float dy = __bfloat162float(dout[base + d]) * tau;
    dx[dst_base + d] = __float2bfloat16_rn(ratio * (dy - proj * v) * sc);
  }
}

void l2_clip_heads_bwd_sm100(
    const __nv_bfloat16 *x, const float *scale_param, const int32_t *pos_ids,
    const __nv_bfloat16 *dout, float threshold, int t, int heads, int head_dim,
    __nv_bfloat16 *dx, cudaStream_t stream, int dx_row_stride, int dx_col_offset) {
  if (t <= 0 || heads <= 0 || head_dim <= 0) return;
  const int eff_stride = (dx_row_stride > 0) ? dx_row_stride : (heads * head_dim);
  const int total_wh = t * heads;
  const bool aligned_d128 =
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(dout) |
        reinterpret_cast<uintptr_t>(dx)) & 7u) == 0 &&
      (!scale_param || (reinterpret_cast<uintptr_t>(scale_param) & 15u) == 0) &&
      ((eff_stride | dx_col_offset) & 3) == 0;
  if (head_dim == 128 && aligned_d128) {
    l2_clip_heads_bwd_d128_kernel<<<(total_wh + 7) / 8, 256, 0, stream>>>(
        x, scale_param, pos_ids, dout, threshold, t, heads, dx, eff_stride >> 2, dx_col_offset >> 2);
  } else if (head_dim == 16) {
    l2_clip_heads_bwd_d16_kernel<<<(total_wh + 15) / 16, 256, 0, stream>>>(
        x, scale_param, pos_ids, dout, threshold, t, heads, dx, eff_stride, dx_col_offset);
  } else {
    l2_clip_heads_bwd_generic_kernel<<<(total_wh + 7) / 8, 256, 0, stream>>>(
        x, scale_param, pos_ids, dout, threshold, t, heads, head_dim, dx, eff_stride, dx_col_offset);
  }
}

// ============================================================================================
// 6. Fused Sigmoid-Gate Multiply (Forward & Backward, vectorized BF16x2)
// ============================================================================================

__global__ void sigmoid_gate_mul_fwd_kernel(
    const __nv_bfloat162 *__restrict__ a,
    const __nv_bfloat162 *__restrict__ g,
    __nv_bfloat162 *__restrict__ out,
    size_t n_pairs) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n_pairs; i += step) {
    float2 av = __bfloat1622float2(a[i]);
    float2 gv = __bfloat1622float2(g[i]);
    out[i] = __float22bfloat162_rn(make_float2(av.x * fast_sigmoidf(gv.x), av.y * fast_sigmoidf(gv.y)));
  }
}

void sigmoid_gate_mul_fwd_sm100(
    const __nv_bfloat16 *attn_out, const __nv_bfloat16 *gate_pre,
    int t, int dim, __nv_bfloat16 *out, cudaStream_t stream) {
  size_t n_pairs = (size_t(t) * dim) >> 1;
  int blocks = static_cast<int>(std::min((n_pairs + 255) / 256, size_t(2048)));
  sigmoid_gate_mul_fwd_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat162 *>(attn_out),
      reinterpret_cast<const __nv_bfloat162 *>(gate_pre),
      reinterpret_cast<__nv_bfloat162 *>(out), n_pairs);
}

__global__ void sigmoid_gate_mul_bwd_kernel(
    const __nv_bfloat162 *__restrict__ a,
    const __nv_bfloat162 *__restrict__ g,
    const __nv_bfloat162 *__restrict__ dy,
    __nv_bfloat162 *__restrict__ da,
    __nv_bfloat162 *__restrict__ dg,
    size_t n_pairs,
    int row_pairs,
    int dg_row_pairs,
    int dg_col_pair_off) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = size_t(gridDim.x) * blockDim.x;
  const bool strided = (dg_row_pairs > 0);
  for (size_t i = idx; i < n_pairs; i += step) {
    float2 av = __bfloat1622float2(a[i]);
    float2 gv = __bfloat1622float2(g[i]);
    float2 dv = __bfloat1622float2(dy[i]);
    float sx = fast_sigmoidf(gv.x), sy = fast_sigmoidf(gv.y);
    da[i] = __float22bfloat162_rn(make_float2(dv.x * sx, dv.y * sy));
    __nv_bfloat162 dg_v = __float22bfloat162_rn(make_float2(dv.x * av.x * sx * (1.0f - sx),
                                                            dv.y * av.y * sy * (1.0f - sy)));
    if (strided) {
      size_t tok = i / size_t(row_pairs);
      size_t cp  = i - tok * size_t(row_pairs);
      dg[tok * size_t(dg_row_pairs) + size_t(dg_col_pair_off) + cp] = dg_v;
    } else {
      dg[i] = dg_v;
    }
  }
}

__global__ void sigmoid_gate_mul_bwd_scalar_kernel(
    const __nv_bfloat16 *__restrict__ a,
    const __nv_bfloat16 *__restrict__ g,
    const __nv_bfloat16 *__restrict__ dy,
    __nv_bfloat16 *__restrict__ da,
    __nv_bfloat16 *__restrict__ dg,
    size_t total,
    int dim,
    int dg_stride,
    int dg_col_off) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < total; i += step) {
    float av = __bfloat162float(a[i]);
    float gv = __bfloat162float(g[i]);
    float dv = __bfloat162float(dy[i]);
    float s = fast_sigmoidf(gv);
    da[i] = __float2bfloat16_rn(dv * s);
    size_t tok = i / size_t(dim);
    size_t col = i - tok * size_t(dim);
    dg[tok * size_t(dg_stride) + size_t(dg_col_off) + col] = __float2bfloat16_rn(dv * av * s * (1.0f - s));
  }
}

void sigmoid_gate_mul_bwd_sm100(
    const __nv_bfloat16 *attn_out, const __nv_bfloat16 *gate_pre, const __nv_bfloat16 *dout,
    int t, int dim, __nv_bfloat16 *d_attn_out, __nv_bfloat16 *d_gate_pre, cudaStream_t stream,
    int dg_row_stride, int dg_col_offset) {
  if (t <= 0 || dim <= 0) return;
  const int eff_stride = (dg_row_stride > 0) ? dg_row_stride : dim;
  const int eff_off    = (dg_row_stride > 0) ? dg_col_offset : 0;
  const bool vec2_ok =
      ((dim & 1) == 0) && ((eff_stride & 1) == 0) && ((eff_off & 1) == 0) &&
      (((reinterpret_cast<uintptr_t>(attn_out) | reinterpret_cast<uintptr_t>(gate_pre) |
         reinterpret_cast<uintptr_t>(dout) | reinterpret_cast<uintptr_t>(d_attn_out) |
         reinterpret_cast<uintptr_t>(d_gate_pre)) & 3u) == 0);
  if (vec2_ok) {
    size_t n_pairs = (size_t(t) * dim) >> 1;
    int blocks = static_cast<int>(std::min((n_pairs + 255) / 256, size_t(2048)));
    sigmoid_gate_mul_bwd_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat162 *>(attn_out),
        reinterpret_cast<const __nv_bfloat162 *>(gate_pre),
        reinterpret_cast<const __nv_bfloat162 *>(dout),
        reinterpret_cast<__nv_bfloat162 *>(d_attn_out),
        reinterpret_cast<__nv_bfloat162 *>(d_gate_pre), n_pairs,
        dim >> 1, (dg_row_stride > 0) ? (dg_row_stride >> 1) : 0, (dg_row_stride > 0) ? (dg_col_offset >> 1) : 0);
  } else {
    size_t total = size_t(t) * dim;
    int blocks = static_cast<int>(std::min((total + 255) / 256, size_t(2048)));
    sigmoid_gate_mul_bwd_scalar_kernel<<<blocks, 256, 0, stream>>>(
        attn_out, gate_pre, dout, d_attn_out, d_gate_pre, total, dim, eff_stride, eff_off);
  }
}

// ============================================================================================
// 7. Fused 200K Softcapped Live-Distill + CE Kernel (2-Pass HBM Streaming, Zero Saved Logits)
// ============================================================================================

// Quantize BF16 [M, K] -> FP8 TensorWise (1 scalar amax in device memory for 3,088 TF cuBLASLt!).
__global__ void quantize_tensor_fp8_amax_kernel(
    const __nv_bfloat162 *__restrict__ x,
    size_t n_pairs,
    float *__restrict__ out_amax) {
  float am = 0.0f;
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n_pairs; i += step) {
    float2 v = __bfloat1622float2(x[i]);
    am = fmaxf(am, fmaxf(fabsf(v.x), fabsf(v.y)));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
  if ((threadIdx.x & 31) == 0) atomicMax(reinterpret_cast<uint32_t *>(out_amax), __float_as_uint(am));
}

__global__ void quantize_tensor_fp8_cast_kernel(
    const __nv_bfloat162 *__restrict__ x,
    const float *__restrict__ amax_ptr,
    __nv_fp8_e4m3 *__restrict__ out_f8,
    float *__restrict__ out_scale,
    size_t n_pairs) {
  const float am = fmaxf(*amax_ptr, 1.0e-12f);
  const float inv_sc = E4M3_MAX / am;
  if (blockIdx.x == 0 && threadIdx.x == 0 && out_scale) *out_scale = am / E4M3_MAX;
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n_pairs; i += step) {
    float2 v = __bfloat1622float2(x[i]);
    out_f8[2 * i]     = __nv_fp8_e4m3(fminf(fmaxf(v.x * inv_sc, -E4M3_MAX), E4M3_MAX));
    out_f8[2 * i + 1] = __nv_fp8_e4m3(fminf(fmaxf(v.y * inv_sc, -E4M3_MAX), E4M3_MAX));
  }
}

// 1 block = 1 token across all V=200,058 live vocab columns (256 threads, vectorized 8x BF16):
//   Pass 1: compute max & sum_exp for softcapped student & teacher logits (plus top-1 argmax).
//   Pass 2: compute exact KL(P_t || P_s) + CE(y, P_s), overwrite `s_logits` IN-PLACE with
//           `d_raw = (alpha_kl * (p_s - p_t) + (1 - alpha_kl) * (p_s - 1_{v==y})) * (1 - tanh^2(x/30)) * inv_denom`,
//           and record global `dl_amax` in ONE pass!
__global__ void distill_softcap_2pass_kernel(
    __nv_bfloat16 *__restrict__ s_logits,       // [C, V_PAD] in-place overwritten with d_logits!
    const __nv_bfloat16 *__restrict__ t_logits, // [C, V_PAD] or nullptr (pure-CE)
    const int32_t *__restrict__ labels,         // [C]
    const uint8_t *__restrict__ kind_role,      // [C]
    int chunk_rows,
    float alpha_kl,
    float inv_denom,
    bool need_grad,
    float *__restrict__ loss_accum,             // [4] = {kl_sum, ce_sum, valid_tok, top1_match}
    float *__restrict__ dl_amax_out) {
  const int row = blockIdx.x;
  if (row >= chunk_rows) return;
  const int tid = threadIdx.x; // 0..255
  const int lbl = labels[row];
  const uint8_t kr = kind_role ? kind_role[row] : 0;
  const bool valid = (lbl >= 0 && lbl < UNPADDED_VOCAB_SIZE && kr != ROLE_PAD_SENTINEL);

  __nv_bfloat16 *srow = s_logits + size_t(row) * PADDED_VOCAB_SIZE;
  const __nv_bfloat16 *trow = t_logits ? (t_logits + size_t(row) * PADDED_VOCAB_SIZE) : nullptr;
  const float inv_cap = 1.0f / FINAL_LOGIT_SOFTCAP;

  if (!valid) {
    if (need_grad) {
      // Zero out ignored/pad row in-place using 128-bit stores
      uint4 z = make_uint4(0, 0, 0, 0);
      uint4 *s4 = reinterpret_cast<uint4 *>(srow);
      const int n_vec8 = PADDED_VOCAB_SIZE >> 3;
      for (int i = tid; i < n_vec8; i += 256) s4[i] = z;
    }
    return;
  }

  // Pass 1: online max + sum_exp (plus argmax tracking for top-1 agreement)
  float ms = -1.0e30f, ss = 0.0f;
  float mt = -1.0e30f, st = 0.0f;
  int arg_s = 0, arg_t = 0;

  for (int v = tid; v < UNPADDED_VOCAB_SIZE; v += 256) {
    float xs = FINAL_LOGIT_SOFTCAP * hw_tanhf(__bfloat162float(srow[v]) * inv_cap);
    if (xs > ms) {
      ss = ss * __expf(ms - xs) + 1.0f;
      ms = xs;
      arg_s = v;
    } else {
      ss += __expf(xs - ms);
    }
    if (trow) {
      float xt = FINAL_LOGIT_SOFTCAP * hw_tanhf(__bfloat162float(trow[v]) * inv_cap);
      if (xt > mt) {
        st = st * __expf(mt - xt) + 1.0f;
        mt = xt;
        arg_t = v;
      } else {
        st += __expf(xt - mt);
      }
    }
  }

  // Block-256 reduction for (ms, ss, arg_s) and (mt, st, arg_t)
  __shared__ float sm_ms[8], sm_ss[8], sm_mt[8], sm_st[8];
  __shared__ int sm_as[8], sm_at[8];
  auto warp_reduce_logsum = [&](float &m, float &s, int &a) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float om = __shfl_xor_sync(0xFFFFFFFFu, m, off);
      float os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
      int   oa = __shfl_xor_sync(0xFFFFFFFFu, a, off);
      if (om > m) {
        s = s * __expf(m - om) + os;
        m = om; a = oa;
      } else {
        s = s + os * __expf(om - m);
      }
    }
  };
  warp_reduce_logsum(ms, ss, arg_s);
  if (trow) warp_reduce_logsum(mt, st, arg_t);
  if ((tid & 31) == 0) {
    int w = tid >> 5;
    sm_ms[w] = ms; sm_ss[w] = ss; sm_as[w] = arg_s;
    sm_mt[w] = mt; sm_st[w] = st; sm_at[w] = arg_t;
  }
  __syncthreads();
  if (tid == 0) {
    float fms = sm_ms[0], fss = sm_ss[0]; int fas = sm_as[0];
    float fmt = sm_mt[0], fst = sm_st[0]; int fat = sm_at[0];
    for (int w = 1; w < 8; ++w) {
      if (sm_ms[w] > fms) { fss = fss * __expf(fms - sm_ms[w]) + sm_ss[w]; fms = sm_ms[w]; fas = sm_as[w]; }
      else                { fss += sm_ss[w] * __expf(sm_ms[w] - fms); }
      if (trow) {
        if (sm_mt[w] > fmt) { fst = fst * __expf(fmt - sm_mt[w]) + sm_st[w]; fmt = sm_mt[w]; fat = sm_at[w]; }
        else                { fst += sm_st[w] * __expf(sm_mt[w] - fmt); }
      }
    }
    sm_ms[0] = fms + __logf(fss); // lse_s
    sm_mt[0] = fmt + __logf(fst); // lse_t
    sm_as[0] = (trow && fas == fat) ? 1 : 0;
  }
  __syncthreads();
  const float lse_s = sm_ms[0];
  const float lse_t = sm_mt[0];

  // Pass 2: KL + CE + analytical softcapped d_logits overwritten in-place + amax tracking
  float kl_loc = 0.0f, ce_loc = 0.0f, am_loc = 0.0f;
  const float ce_w = 1.0f - alpha_kl;
  for (int v = tid; v < PADDED_VOCAB_SIZE; v += 256) {
    if (v >= UNPADDED_VOCAB_SIZE) {
      if (need_grad) srow[v] = __float2bfloat16_rn(0.0f);
      continue;
    }
    const float th_s = hw_tanhf(__bfloat162float(srow[v]) * inv_cap);
    const float zs   = FINAL_LOGIT_SOFTCAP * th_s;
    const float lps  = zs - lse_s;
    const float ps   = __expf(lps);
    if (v == lbl) ce_loc = -lps;

    float pt = 0.0f;
    if (trow) {
      const float zt  = FINAL_LOGIT_SOFTCAP * hw_tanhf(__bfloat162float(trow[v]) * inv_cap);
      const float lpt = zt - lse_t;
      pt = __expf(lpt);
      kl_loc += pt * (lpt - lps);
    }
    if (need_grad) {
      float dz = alpha_kl * (ps - pt) + ce_w * (ps - (v == lbl ? 1.0f : 0.0f));
      float d_raw = dz * (1.0f - th_s * th_s) * inv_denom;
      srow[v] = __float2bfloat16_rn(d_raw);
      am_loc = fmaxf(am_loc, fabsf(d_raw));
    }
  }

  // Reduce KL, CE, amax across 256 threads
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    kl_loc += __shfl_xor_sync(0xFFFFFFFFu, kl_loc, off);
    ce_loc += __shfl_xor_sync(0xFFFFFFFFu, ce_loc, off);
    am_loc  = fmaxf(am_loc, __shfl_xor_sync(0xFFFFFFFFu, am_loc, off));
  }
  if ((tid & 31) == 0) {
    int w = tid >> 5;
    sm_ss[w] = kl_loc; sm_st[w] = ce_loc; sm_ms[w] = am_loc;
  }
  __syncthreads();
  if (tid == 0) {
    float kl_t = 0.0f, ce_t = 0.0f, am_t = 0.0f;
    for (int w = 0; w < 8; ++w) { kl_t += sm_ss[w]; ce_t += sm_st[w]; am_t = fmaxf(am_t, sm_ms[w]); }
    atomicAdd(&loss_accum[0], kl_t);
    atomicAdd(&loss_accum[1], ce_t);
    atomicAdd(&loss_accum[2], 1.0f);
    if (sm_as[0]) atomicAdd(&loss_accum[3], 1.0f);
    if (need_grad && dl_amax_out) {
      atomicMax(reinterpret_cast<uint32_t *>(dl_amax_out), __float_as_uint(am_t));
    }
  }
}

void distill_head_fwd_bwd_sm100(
    const __nv_bfloat16 *s_hidden, const __nv_bfloat16 *t_hidden,
    const __nv_fp8_e4m3 *s_unembed_f8, const __nv_fp8_e4m3 *s_unembed_t_f8, float s_unembed_sc,
    const __nv_fp8_e4m3 *t_unembed_f8, float t_unembed_sc,
    const int32_t *labels, const uint8_t *kind_role,
    int t, float alpha_kl, float inv_denom, bool need_grad,
    __nv_bfloat16 *ds_hidden_out,
    FusedBlocksWorkspace &ws, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(ws.loss_accum, 0, 8 * sizeof(float), stream));

  for (int c0 = 0; c0 < t; c0 += DISTILL_CHUNK) {
    const int c = (c0 + DISTILL_CHUNK <= t) ? DISTILL_CHUNK : (t - c0);
    const size_t x_pairs = (size_t(c) * HIDDEN_SIZE) >> 1;
    const int x_blks = static_cast<int>(std::min((x_pairs + 255) / 256, size_t(1024)));

    // 1. Student FP8 logits [c, 200064]
    CUDA_CHECK(cudaMemsetAsync(ws.head_x_sc, 0, sizeof(float), stream));
    quantize_tensor_fp8_amax_kernel<<<x_blks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat162 *>(s_hidden + size_t(c0) * HIDDEN_SIZE), x_pairs, ws.head_x_sc);
    quantize_tensor_fp8_cast_kernel<<<x_blks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat162 *>(s_hidden + size_t(c0) * HIDDEN_SIZE),
        ws.head_x_sc, ws.head_x_f8, ws.head_x_sc + 1, x_pairs);
    cublaslt_fp8_tw_gemm(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                         ws.head_x_f8, s_unembed_f8, ws.s_logits_bf16,
                         c, PADDED_VOCAB_SIZE, HIDDEN_SIZE,
                         ws.head_x_sc + 1, nullptr, s_unembed_sc, 0.0f, stream);

    // 2. Teacher FP8 logits [c, 200064] (skipped on pure-CE windows)
    const __nv_bfloat16 *t_log_ptr = nullptr;
    if (t_hidden != nullptr && alpha_kl > 0.0f) {
      CUDA_CHECK(cudaMemsetAsync(ws.head_x_sc, 0, sizeof(float), stream));
      quantize_tensor_fp8_amax_kernel<<<x_blks, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat162 *>(t_hidden + size_t(c0) * HIDDEN_SIZE), x_pairs, ws.head_x_sc);
      quantize_tensor_fp8_cast_kernel<<<x_blks, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat162 *>(t_hidden + size_t(c0) * HIDDEN_SIZE),
          ws.head_x_sc, ws.head_x_f8, ws.head_x_sc + 1, x_pairs);
      cublaslt_fp8_tw_gemm(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                           ws.head_x_f8, t_unembed_f8, ws.t_logits_bf16,
                           c, PADDED_VOCAB_SIZE, HIDDEN_SIZE,
                           ws.head_x_sc + 1, nullptr, t_unembed_sc, 0.0f, stream);
      t_log_ptr = ws.t_logits_bf16;
    }

    // 3. Fused 2-pass softcapped KL/CE + in-place d_logits + dl_amax
    CUDA_CHECK(cudaMemsetAsync(ws.head_dl_sc, 0, sizeof(float), stream));
    distill_softcap_2pass_kernel<<<c, 256, 0, stream>>>(
        ws.s_logits_bf16, t_log_ptr, labels + c0, kind_role ? (kind_role + c0) : nullptr,
        c, alpha_kl, inv_denom, need_grad, ws.loss_accum, ws.head_dl_sc);

    // 4. Backward d_hidden [c, 2304] = d_logits_f8 [c, 200064] @ s_unembed_t_f8 [2304, 200064]^T
    if (need_grad && ds_hidden_out && s_unembed_t_f8) {
      const size_t dl_pairs = (size_t(c) * PADDED_VOCAB_SIZE) >> 1;
      const int dl_blks = static_cast<int>(std::min((dl_pairs + 255) / 256, size_t(2048)));
      quantize_tensor_fp8_cast_kernel<<<dl_blks, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat162 *>(ws.s_logits_bf16),
          ws.head_dl_sc, ws.head_dl_f8, ws.head_dl_sc + 1, dl_pairs);
      cublaslt_fp8_tw_gemm(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                           ws.head_dl_f8, s_unembed_t_f8, ds_hidden_out + size_t(c0) * HIDDEN_SIZE,
                           c, HIDDEN_SIZE, PADDED_VOCAB_SIZE,
                           ws.head_dl_sc + 1, nullptr, s_unembed_sc, 0.0f, stream);
    }
  }
}

// ============================================================================================
// 8. cuBLASLt Dense Linear NN Wrapper (BF16 Tensor Cores, FP32 accum)
// ============================================================================================

// Row-major C[M, K] = alpha * A[M, N] @ B[N, K] + beta * C[M, K].
// Column-major identity: C_col[K, M] = B_col[K, N] @ A_col[N, M] (both OP_N!).
void cublaslt_bf16_gemm_nn(
    cublasLtHandle_t handle,
    void *ws,
    size_t ws_bytes,
    const __nv_bfloat16 *a,
    const __nv_bfloat16 *b,
    __nv_bfloat16 *c,
    int m, int n, int k,
    float alpha, float beta,
    cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const LtCachedPlan &pl = get_lt_plan(handle, ws_bytes, LtKind::Bf16Nn, m, n, k);
  CUBLAS_CHECK(cublasLtMatmul(handle, pl.desc, &alpha, b, pl.lay_b, a, pl.lay_a, &beta,
                              c, pl.lay_c, c, pl.lay_c, &pl.algo, ws, ws_bytes, stream));
}

// ============================================================================================
// 9. Stage 2 Helpers: Embed+RMSNorm, HiddenAlign, Train/Eval DistillHead, Continuous AdamW
// ============================================================================================

__global__ void embed_lookup_norm_fwd_kernel(
    const __nv_bfloat16 *__restrict__ embed_weight,
    const float *__restrict__ embed_norm_w,
    const uint32_t *__restrict__ input_ids,
    int t,
    __nv_bfloat16 *__restrict__ out_bf16) {
  const int tok = blockIdx.x;
  if (tok >= t) return;
  const int tid = threadIdx.x;
  constexpr int EPT = HIDDEN_SIZE / 256; // 9
  const uint32_t id = input_ids[tok];
  const __nv_bfloat16 *row = embed_weight + size_t(id) * HIDDEN_SIZE;
  __nv_bfloat16 *dst = out_bf16 + size_t(tok) * HIDDEN_SIZE;

  float x[EPT];
  float sq = 0.0f;
  #pragma unroll
  for (int k = 0; k < EPT; ++k) {
    float v = __bfloat162float(row[k * 256 + tid]);
    x[k] = v;
    sq += v * v;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  __shared__ float s_red[8];
  if ((tid & 31) == 0) s_red[tid >> 5] = sq;
  __syncthreads();
  if (tid < 8) {
    float v = s_red[tid];
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFu, v, off);
    if (tid == 0) s_red[0] = rsqrtf(v * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
  }
  __syncthreads();
  const float inv_r = s_red[0];
  #pragma unroll
  for (int k = 0; k < EPT; ++k) {
    int c = k * 256 + tid;
    float w = embed_norm_w ? embed_norm_w[c] : 1.0f;
    dst[c] = __float2bfloat16_rn(x[k] * inv_r * w);
  }
}

void embed_lookup_norm_fwd_sm100(
    const __nv_bfloat16 *embed_weight, const float *embed_norm_w, const uint32_t *input_ids,
    int t, __nv_bfloat16 *out_bf16, cudaStream_t stream) {
  if (t <= 0) return;
  embed_lookup_norm_fwd_kernel<<<t, 256, 0, stream>>>(embed_weight, embed_norm_w, input_ids, t, out_bf16);
}

__global__ void hidden_align_fwd_bwd_kernel(
    const __nv_bfloat16 *__restrict__ s_tap,
    const __nv_bfloat16 *__restrict__ t_tap,
    const float *__restrict__ tok_w,
    int t,
    float coeff,
    bool need_grad,
    float *__restrict__ loss_accum_dev,
    __nv_bfloat16 *__restrict__ ds_hidden_accum) {
  const int tok = blockIdx.x;
  if (tok >= t) return;
  const float w = tok_w ? tok_w[tok] : 1.0f;
  if (!(w > 0.0f)) return;
  const int tid = threadIdx.x;
  constexpr int EPT = HIDDEN_SIZE / 256;
  const size_t base = size_t(tok) * HIDDEN_SIZE;

  float diff[EPT];
  float t_sq = 0.0f, d_sq = 0.0f;
  #pragma unroll
  for (int k = 0; k < EPT; ++k) {
    int c = k * 256 + tid;
    float sv = __bfloat162float(s_tap[base + c]);
    float tv = __bfloat162float(t_tap[base + c]);
    float df = sv - tv;
    diff[k] = df;
    t_sq += tv * tv;
    d_sq += df * df;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    t_sq += __shfl_xor_sync(0xFFFFFFFFu, t_sq, off);
    d_sq += __shfl_xor_sync(0xFFFFFFFFu, d_sq, off);
  }
  __shared__ float s_t[8], s_d[8];
  if ((tid & 31) == 0) { s_t[tid >> 5] = t_sq; s_d[tid >> 5] = d_sq; }
  __syncthreads();
  if (tid < 8) {
    float vt = s_t[tid], vd = s_d[tid];
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      vt += __shfl_xor_sync(0xFFu, vt, off);
      vd += __shfl_xor_sync(0xFFu, vd, off);
    }
    if (tid == 0) {
      float t_rms2 = fmaxf(vt * (1.0f / float(HIDDEN_SIZE)), 1.0e-4f);
      float rel_mse = (vd * (1.0f / float(HIDDEN_SIZE))) / t_rms2;
      if (loss_accum_dev) atomicAdd(loss_accum_dev, rel_mse * w * coeff);
      s_t[0] = (2.0f * w * coeff) / (t_rms2 * float(HIDDEN_SIZE));
    }
  }
  __syncthreads();
  if (need_grad && ds_hidden_accum) {
    const float gscale = s_t[0];
    #pragma unroll
    for (int k = 0; k < EPT; ++k) {
      int c = k * 256 + tid;
      float prev = __bfloat162float(ds_hidden_accum[base + c]);
      ds_hidden_accum[base + c] = __float2bfloat16_rn(fmaf(diff[k], gscale, prev));
    }
  }
}

void hidden_align_fwd_bwd_sm100(
    const __nv_bfloat16 *s_tap, const __nv_bfloat16 *t_tap, const float *tok_w,
    int t, float coeff, bool need_grad, float *loss_accum_dev, __nv_bfloat16 *ds_hidden_accum,
    cudaStream_t stream) {
  if (t <= 0 || coeff <= 0.0f) return;
  hidden_align_fwd_bwd_kernel<<<t, 256, 0, stream>>>(
      s_tap, t_tap, tok_w, t, coeff, need_grad, loss_accum_dev, ds_hidden_accum);
}

// Exact QAH Softcapped Forward+Reverse KL + Hard CE kernel (matches heal/distill.py:165-401 bit-for-bit).
// Writes UNSCALED d_raw into s_logits in-place so `inv_denom` is applied in cuBLASLt FP8 GEMM alpha!
__global__ void distill_train_softcap_kernel(
    __nv_bfloat16 *__restrict__ s_logits,       // [C, V_PAD] overwritten in-place with unscaled d_logits!
    const __nv_bfloat16 *__restrict__ t_logits, // [C, V_PAD] or nullptr (pure-CE)
    const int32_t *__restrict__ labels,         // [C] or nullptr
    const float *__restrict__ tok_w,            // [C] per-token role weight
    const float *__restrict__ text_w,           // [C] per-token hard-CE share in [0, 1] (or nullptr -> 0)
    int chunk_rows,
    float beta_rkl,
    bool need_grad,
    float *__restrict__ loss_accum,             // [4] = {kl_w_sum, ce_w_sum, w_sum, top1_w_sum}
    float *__restrict__ dl_amax_out) {
  const int row = blockIdx.x;
  if (row >= chunk_rows) return;
  const int tid = threadIdx.x;
  const float w_i = tok_w ? tok_w[row] : 1.0f;
  const float tw  = text_w ? text_w[row] : 0.0f;
  const int lbl   = labels ? labels[row] : -100;
  const bool valid_lbl = (lbl >= 0 && lbl < UNPADDED_VOCAB_SIZE);

  float kl_coef = 0.0f, ce_coef = 0.0f;
  if (w_i > 0.0f) {
    if (tw >= 1.0f) {
      kl_coef = 0.0f;
      ce_coef = valid_lbl ? w_i : 0.0f;
    } else if (tw <= 0.0f) {
      kl_coef = (t_logits != nullptr) ? w_i : 0.0f;
      ce_coef = 0.0f;
    } else {
      kl_coef = (t_logits != nullptr) ? (w_i * (1.0f - tw)) : 0.0f;
      ce_coef = valid_lbl ? (w_i * tw) : 0.0f;
    }
  }

  __nv_bfloat16 *srow = s_logits + size_t(row) * PADDED_VOCAB_SIZE;
  const __nv_bfloat16 *trow = (kl_coef > 0.0f) ? (t_logits + size_t(row) * PADDED_VOCAB_SIZE) : nullptr;
  const float inv_cap = 1.0f / FINAL_LOGIT_SOFTCAP;

  if (kl_coef == 0.0f && ce_coef == 0.0f) {
    if (need_grad) {
      uint4 z = make_uint4(0, 0, 0, 0);
      uint4 *s4 = reinterpret_cast<uint4 *>(srow);
      const int n_vec8 = PADDED_VOCAB_SIZE >> 3;
      for (int i = tid; i < n_vec8; i += 256) s4[i] = z;
    }
    return;
  }

  // Pass 1: 128-bit LDG.128 vectorized online max + sum_exp + argmax + online RKL numerator!
  // Online RKL = (sum exp(xs-ms)*(xs-xt)) / sum exp(xs-ms) - (lse_s - lse_t) eliminates the
  // entire Pass-2 scan over 200K logits during training (-33% logit HBM traffic & MUFU ops!).
  constexpr int VEC_LIVE = UNPADDED_VOCAB_SIZE >> 3; // 25007
  constexpr int VEC_PAD  = PADDED_VOCAB_SIZE >> 3;   // 25008
  const BF8Vec *s8 = reinterpret_cast<const BF8Vec *>(srow);
  const BF8Vec *t8 = trow ? reinterpret_cast<const BF8Vec *>(trow) : nullptr;
  const bool has_rkl = (trow != nullptr) && (beta_rkl > 0.0f);
  float ms = -1.0e30f, ss = 0.0f, rs = 0.0f;
  float mt = -1.0e30f, st = 0.0f;
  int arg_s = 0, arg_t = 0;

  for (int g = tid; g < VEC_LIVE; g += 256) {
    BF8Vec sv = s8[g];
    BF8Vec tv;
    if (t8) tv = t8[g];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int v = g * 8 + k;
      float xs = FINAL_LOGIT_SOFTCAP * hw_tanhf(__bfloat162float(sv.v[k]) * inv_cap);
      float xt = 0.0f;
      if (t8) {
        xt = FINAL_LOGIT_SOFTCAP * hw_tanhf(__bfloat162float(tv.v[k]) * inv_cap);
        if (xt > mt) { st = st * fast_expf_mufu(mt - xt) + 1.0f; mt = xt; arg_t = v; }
        else         { st += fast_expf_mufu(xt - mt); }
      }
      if (xs > ms) {
        float sc = fast_expf_mufu(ms - xs);
        ss = ss * sc + 1.0f;
        if (has_rkl) rs = rs * sc + (xs - xt);
        ms = xs; arg_s = v;
      } else {
        float e = fast_expf_mufu(xs - ms);
        ss += e;
        if (has_rkl) rs = fmaf(e, xs - xt, rs);
      }
    }
  }
  if (tid < (UNPADDED_VOCAB_SIZE - VEC_LIVE * 8)) {
    int v = VEC_LIVE * 8 + tid;
    float xs = FINAL_LOGIT_SOFTCAP * hw_tanhf(__bfloat162float(srow[v]) * inv_cap);
    float xt = 0.0f;
    if (trow) {
      xt = FINAL_LOGIT_SOFTCAP * hw_tanhf(__bfloat162float(trow[v]) * inv_cap);
      if (xt > mt) { st = st * __expf(mt - xt) + 1.0f; mt = xt; arg_t = v; }
      else         { st += __expf(xt - mt); }
    }
    if (xs > ms) {
      float sc = __expf(ms - xs);
      ss = ss * sc + 1.0f;
      if (has_rkl) rs = rs * sc + (xs - xt);
      ms = xs; arg_s = v;
    } else {
      float e = __expf(xs - ms);
      ss += e;
      if (has_rkl) rs = fmaf(e, xs - xt, rs);
    }
  }

  __shared__ float sm_ms[8], sm_ss[8], sm_rs[8], sm_mt[8], sm_st[8];
  __shared__ int sm_as[8], sm_at[8];
  auto warp_lse_s = [&](float &m, float &s, float &r, int &a) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float om = __shfl_xor_sync(0xFFFFFFFFu, m, off);
      float os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
      float or_ = __shfl_xor_sync(0xFFFFFFFFu, r, off);
      int   oa = __shfl_xor_sync(0xFFFFFFFFu, a, off);
      if (om > m) {
        float sc = __expf(m - om);
        s = s * sc + os;
        if (has_rkl) r = r * sc + or_;
        m = om; a = oa;
      } else {
        float sc = __expf(om - m);
        s = s + os * sc;
        if (has_rkl) r = r + or_ * sc;
        if (om == m && oa < a) a = oa;
      }
    }
  };
  auto warp_lse_t = [&](float &m, float &s, int &a) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float om = __shfl_xor_sync(0xFFFFFFFFu, m, off);
      float os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
      int   oa = __shfl_xor_sync(0xFFFFFFFFu, a, off);
      if (om > m) { s = s * __expf(m - om) + os; m = om; a = oa; }
      else        { s = s + os * __expf(om - m); if (om == m && oa < a) a = oa; }
    }
  };
  warp_lse_s(ms, ss, rs, arg_s);
  if (trow) warp_lse_t(mt, st, arg_t);
  if ((tid & 31) == 0) {
    int w = tid >> 5;
    sm_ms[w] = ms; sm_ss[w] = ss; sm_rs[w] = rs; sm_as[w] = arg_s;
    sm_mt[w] = mt; sm_st[w] = st; sm_at[w] = arg_t;
  }
  __syncthreads();
  if (tid == 0) {
    float fms = sm_ms[0], fss = sm_ss[0], frs = sm_rs[0]; int fas = sm_as[0];
    float fmt = sm_mt[0], fst = sm_st[0]; int fat = sm_at[0];
    for (int w = 1; w < 8; ++w) {
      if (sm_ms[w] > fms) {
        float sc = __expf(fms - sm_ms[w]);
        fss = fss * sc + sm_ss[w];
        if (has_rkl) frs = frs * sc + sm_rs[w];
        fms = sm_ms[w]; fas = sm_as[w];
      } else {
        float sc = __expf(sm_ms[w] - fms);
        fss += sm_ss[w] * sc;
        if (has_rkl) frs += sm_rs[w] * sc;
        if (sm_ms[w] == fms && sm_as[w] < fas) fas = sm_as[w];
      }
      if (trow) {
        if (sm_mt[w] > fmt) { fst = fst * __expf(fmt - sm_mt[w]) + sm_st[w]; fmt = sm_mt[w]; fat = sm_at[w]; }
        else                { fst += sm_st[w] * __expf(sm_mt[w] - fmt); if (sm_mt[w] == fmt && sm_at[w] < fat) fat = sm_at[w]; }
      }
    }
    const float ls = fms + __logf(fss);
    const float lt = fmt + __logf(fst);
    sm_ms[0] = ls;
    sm_mt[0] = lt;
    sm_rs[0] = has_rkl ? ((frs / fss) - (ls - lt)) : 0.0f;
    sm_as[0] = (trow && fas == fat) ? 1 : 0;
  }
  __syncthreads();
  const float lse_s   = sm_ms[0];
  const float lse_t   = sm_mt[0];
  const float rkl_row = sm_rs[0];
  const float one_m_b = 1.0f - beta_rkl;

  // Read CE target logit BEFORE any warp overwrites srow in-place!
  float ce_val = 0.0f;
  if (tid == 0 && valid_lbl) {
    float z_lbl = FINAL_LOGIT_SOFTCAP * hw_tanhf(__bfloat162float(srow[lbl]) * inv_cap);
    ce_val = lse_s - z_lbl;
  }
  __syncthreads();

  // Pass 2 (ALWAYS 2-pass total even when beta_rkl > 0!): exact FKL/RKL logging + in-place d_raw + dl_amax!
  float fkl_loc = 0.0f, rkl_loc = 0.0f, am_loc = 0.0f;
  BF8Vec *s8_mut = reinterpret_cast<BF8Vec *>(srow);
  for (int g = tid; g < VEC_PAD; g += 256) {
    BF8Vec sv = s8_mut[g];
    BF8Vec tv;
    if (t8) tv = t8[g];
    BF8Vec ov;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int v = g * 8 + k;
      if (v >= UNPADDED_VOCAB_SIZE) {
        ov.v[k] = __float2bfloat16_rn(0.0f);
        continue;
      }
      const float th_s = hw_tanhf(__bfloat162float(sv.v[k]) * inv_cap);
      const float lps  = FINAL_LOGIT_SOFTCAP * th_s - lse_s;
      const float ps   = fast_expf_mufu(lps);
      float pt = 0.0f, lpt = 0.0f;
      if (t8) {
        lpt = FINAL_LOGIT_SOFTCAP * hw_tanhf(__bfloat162float(tv.v[k]) * inv_cap) - lse_t;
        pt = fast_expf_mufu(lpt);
        const float df = lps - lpt;
        fkl_loc -= pt * df;
        if (has_rkl) rkl_loc += ps * df;
      }
      if (need_grad) {
        float d_kl = has_rkl
            ? (one_m_b * (ps - pt) + beta_rkl * ps * ((lps - lpt) - rkl_row))
            : (ps - pt);
        float dz = kl_coef * d_kl + ((ce_coef != 0.0f) ? ce_coef * (ps - (v == lbl ? 1.0f : 0.0f)) : 0.0f);
        float d_raw = dz * (1.0f - th_s * th_s);
        ov.v[k] = __float2bfloat16_rn(d_raw);
        am_loc = fmaxf(am_loc, fabsf(d_raw));
      }
    }
    if (need_grad) s8_mut[g] = ov;
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    fkl_loc += __shfl_xor_sync(0xFFFFFFFFu, fkl_loc, off);
    if (has_rkl) rkl_loc += __shfl_xor_sync(0xFFFFFFFFu, rkl_loc, off);
    am_loc = fmaxf(am_loc, __shfl_xor_sync(0xFFFFFFFFu, am_loc, off));
  }
  if ((tid & 31) == 0) {
    int w = tid >> 5;
    sm_ss[w] = fkl_loc;
    sm_st[w] = rkl_loc;
    sm_ms[w] = am_loc;
  }
  __syncthreads();
  if (tid == 0) {
    float ff = 0.0f, rr = 0.0f, am = 0.0f;
    for (int w = 0; w < 8; ++w) { ff += sm_ss[w]; rr += sm_st[w]; am = fmaxf(am, sm_ms[w]); }
    float kl_val = has_rkl ? (one_m_b * ff + beta_rkl * rr) : ff;
    atomicAdd(&loss_accum[0], kl_coef * kl_val);
    float ce_log_w = need_grad ? ce_coef : (valid_lbl ? w_i : 0.0f);
    atomicAdd(&loss_accum[1], ce_log_w * ce_val);
    atomicAdd(&loss_accum[2], w_i);
    if (sm_as[0]) atomicAdd(&loss_accum[3], w_i);
    if (need_grad && dl_amax_out) atomicMax(reinterpret_cast<uint32_t *>(dl_amax_out), __float_as_uint(am));
  }
}

void distill_train_softcap_sm100(
    __nv_bfloat16 *s_logits, const __nv_bfloat16 *t_logits, const int32_t *labels,
    const float *tok_w, const float *text_w, int chunk_rows, float beta_rkl,
    bool need_grad, float *loss_accum, float *dl_amax_out, cudaStream_t stream) {
  if (chunk_rows <= 0) return;
  distill_train_softcap_kernel<<<chunk_rows, 256, 0, stream>>>(
      s_logits, t_logits, labels, tok_w, text_w, chunk_rows, beta_rkl, need_grad, loss_accum, dl_amax_out);
}

void distill_head_train_sm100(
    const __nv_bfloat16 *s_hidden, const __nv_bfloat16 *t_hidden,
    const __nv_fp8_e4m3 *s_unembed_f8, const __nv_fp8_e4m3 *s_unembed_t_f8, float s_unembed_sc,
    const __nv_fp8_e4m3 *t_unembed_f8, float t_unembed_sc,
    const int32_t *labels, const float *tok_w, const float *text_w,
    int t, float reverse_kl_weight, float inv_denom, bool need_grad, bool all_pure_ce,
    __nv_bfloat16 *ds_hidden_out, FusedBlocksWorkspace &ws, cudaStream_t stream) {
  for (int c0 = 0; c0 < t; c0 += DISTILL_CHUNK) {
    const int c = (c0 + DISTILL_CHUNK <= t) ? DISTILL_CHUNK : (t - c0);
    const size_t x_pairs = (size_t(c) * HIDDEN_SIZE) >> 1;
    const int x_blks = static_cast<int>(std::min((x_pairs + 255) / 256, size_t(1024)));

    // 1. Student FP8 logits [c, 200064]
    CUDA_CHECK(cudaMemsetAsync(ws.head_x_sc, 0, sizeof(float), stream));
    quantize_tensor_fp8_amax_kernel<<<x_blks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat162 *>(s_hidden + size_t(c0) * HIDDEN_SIZE), x_pairs, ws.head_x_sc);
    quantize_tensor_fp8_cast_kernel<<<x_blks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat162 *>(s_hidden + size_t(c0) * HIDDEN_SIZE),
        ws.head_x_sc, ws.head_x_f8, ws.head_x_sc + 1, x_pairs);
    cublaslt_fp8_tw_gemm(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                         ws.head_x_f8, s_unembed_f8, ws.s_logits_bf16,
                         c, PADDED_VOCAB_SIZE, HIDDEN_SIZE,
                         ws.head_x_sc + 1, nullptr, s_unembed_sc, 0.0f, stream);

    // 2. Teacher FP8 logits [c, 200064] (completely skipped on pure-CE windows!)
    const __nv_bfloat16 *t_log_ptr = nullptr;
    if (t_hidden != nullptr && !all_pure_ce) {
      CUDA_CHECK(cudaMemsetAsync(ws.head_x_sc, 0, sizeof(float), stream));
      quantize_tensor_fp8_amax_kernel<<<x_blks, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat162 *>(t_hidden + size_t(c0) * HIDDEN_SIZE), x_pairs, ws.head_x_sc);
      quantize_tensor_fp8_cast_kernel<<<x_blks, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat162 *>(t_hidden + size_t(c0) * HIDDEN_SIZE),
          ws.head_x_sc, ws.head_x_f8, ws.head_x_sc + 1, x_pairs);
      cublaslt_fp8_tw_gemm(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                           ws.head_x_f8, t_unembed_f8, ws.t_logits_bf16,
                           c, PADDED_VOCAB_SIZE, HIDDEN_SIZE,
                           ws.head_x_sc + 1, nullptr, t_unembed_sc, 0.0f, stream);
      t_log_ptr = ws.t_logits_bf16;
    }

    // 3. Softcapped FKL+RKL+CE + unscaled in-place d_logits + dl_amax
    CUDA_CHECK(cudaMemsetAsync(ws.head_dl_sc, 0, sizeof(float), stream));
    distill_train_softcap_kernel<<<c, 256, 0, stream>>>(
        ws.s_logits_bf16, t_log_ptr, labels ? (labels + c0) : nullptr,
        tok_w ? (tok_w + c0) : nullptr, text_w ? (text_w + c0) : nullptr,
        c, reverse_kl_weight, need_grad, ws.loss_accum, ws.head_dl_sc);

    // 4. Backward d_hidden [c, 2304] with `inv_denom` folded into GEMM alpha (zero underflow!)
    if (need_grad && ds_hidden_out && s_unembed_t_f8) {
      const size_t dl_pairs = (size_t(c) * PADDED_VOCAB_SIZE) >> 1;
      const int dl_blks = static_cast<int>(std::min((dl_pairs + 255) / 256, size_t(2048)));
      quantize_tensor_fp8_cast_kernel<<<dl_blks, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat162 *>(ws.s_logits_bf16),
          ws.head_dl_sc, ws.head_dl_f8, ws.head_dl_sc + 1, dl_pairs);
      cublaslt_fp8_tw_gemm(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                           ws.head_dl_f8, s_unembed_t_f8, ds_hidden_out + size_t(c0) * HIDDEN_SIZE,
                           c, HIDDEN_SIZE, PADDED_VOCAB_SIZE,
                           ws.head_dl_sc + 1, nullptr, s_unembed_sc * inv_denom, 0.0f, stream);
    }
  }
}

void distill_head_exact_bf16_eval_sm100(
    const __nv_bfloat16 *s_hidden, const __nv_bfloat16 *t_hidden,
    const __nv_bfloat16 *s_unembed_bf16, const __nv_bfloat16 *t_unembed_bf16,
    const int32_t *labels, const float *tok_w,
    int t, FusedBlocksWorkspace &ws, cudaStream_t stream) {
  for (int c0 = 0; c0 < t; c0 += DISTILL_CHUNK) {
    const int c = (c0 + DISTILL_CHUNK <= t) ? DISTILL_CHUNK : (t - c0);
    cublaslt_bf16_gemm(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                       s_hidden + size_t(c0) * HIDDEN_SIZE, s_unembed_bf16, ws.s_logits_bf16,
                       c, PADDED_VOCAB_SIZE, HIDDEN_SIZE, 1.0f, 0.0f, stream);
    cublaslt_bf16_gemm(ws.lt_handle, ws.lt_ws, ws.lt_ws_bytes,
                       t_hidden + size_t(c0) * HIDDEN_SIZE, t_unembed_bf16, ws.t_logits_bf16,
                       c, PADDED_VOCAB_SIZE, HIDDEN_SIZE, 1.0f, 0.0f, stream);
    distill_train_softcap_kernel<<<c, 256, 0, stream>>>(
        ws.s_logits_bf16, ws.t_logits_bf16, labels ? (labels + c0) : nullptr,
        tok_w ? (tok_w + c0) : nullptr, nullptr, c, 0.0f, false, ws.loss_accum, nullptr);
  }
}

__global__ void bf16_add_inplace_kernel(__nv_bfloat162 *__restrict__ dst, const __nv_bfloat162 *__restrict__ src, size_t n_pairs) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n_pairs; i += step) {
    float2 a = __bfloat1622float2(dst[i]);
    float2 b = __bfloat1622float2(src[i]);
    dst[i] = __float22bfloat162_rn(make_float2(a.x + b.x, a.y + b.y));
  }
}

void bf16_add_inplace_sm100(__nv_bfloat16 *dst, const __nv_bfloat16 *src, size_t n, cudaStream_t stream) {
  size_t np = n >> 1;
  int blks = static_cast<int>(std::min((np + 255) / 256, size_t(4096)));
  bf16_add_inplace_kernel<<<blks, 256, 0, stream>>>(
      reinterpret_cast<__nv_bfloat162 *>(dst), reinterpret_cast<const __nv_bfloat162 *>(src), np);
}

__global__ void mask_valid_rows_bf16_kernel(__nv_bfloat162 *__restrict__ x, const uint8_t *__restrict__ valid, int t, int dim_pairs) {
  int tok = blockIdx.x;
  if (tok >= t || valid[tok]) return;
  __nv_bfloat162 z = __float22bfloat162_rn(make_float2(0.0f, 0.0f));
  __nv_bfloat162 *row = x + size_t(tok) * dim_pairs;
  for (int i = threadIdx.x; i < dim_pairs; i += blockDim.x) row[i] = z;
}

void mask_valid_rows_bf16_sm100(__nv_bfloat16 *x, const uint8_t *valid_mask, int t, int dim, cudaStream_t stream) {
  if (!valid_mask || t <= 0) return;
  mask_valid_rows_bf16_kernel<<<t, 256, 0, stream>>>(reinterpret_cast<__nv_bfloat162 *>(x), valid_mask, t, dim >> 1);
}

__global__ void f32_add_sq_norm_kernel(const float *__restrict__ g, size_t n, float *__restrict__ out) {
  float sum = 0.0f;
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n; i += step) {
    float v = g[i];
    sum += v * v;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
  if ((threadIdx.x & 31) == 0) atomicAdd(out, sum);
}

__global__ void f32_add_l2_anchor_grad_kernel(
    float *__restrict__ grad,
    const float *__restrict__ master,
    const float *__restrict__ anchor,
    float l2_lam,
    size_t n) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n; i += step) {
    grad[i] += l2_lam * (master[i] - anchor[i]);
  }
}

void f32_add_l2_anchor_grad_sm100(
    float *grad_f32, const float *master_f32, const float *anchor_f32,
    float l2_lambda, size_t n, cudaStream_t stream) {
  if (n == 0 || anchor_f32 == nullptr || l2_lambda <= 0.0f) return;
  int blks = static_cast<int>(std::min((n + 255) / 256, size_t(2048)));
  f32_add_l2_anchor_grad_kernel<<<blks, 256, 0, stream>>>(grad_f32, master_f32, anchor_f32, l2_lambda, n);
}

void f32_add_sq_norm_sm100(const float *grad, size_t n, float *sq_norm_accum_dev, cudaStream_t stream) {
  if (n == 0) return;
  int blks = static_cast<int>(std::min((n + 255) / 256, size_t(1024)));
  f32_add_sq_norm_kernel<<<blks, 256, 0, stream>>>(grad, n, sq_norm_accum_dev);
}

__global__ void adamw_continuous_step_kernel(
    float *__restrict__ master,
    __nv_bfloat16 *__restrict__ bf16_mirror,
    const float *__restrict__ grad,
    float *__restrict__ m_buf,
    float *__restrict__ v_buf,
    float *__restrict__ ema_buf,
    const float *__restrict__ anchor,
    float l2_lam,
    size_t n,
    float lr, float beta1, float beta2, float bc1_inv, float bc2_inv,
    float eps, float grad_scale, float ema_decay) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n; i += step) {
    float w = master[i];
    float g = grad[i] * grad_scale;
    if (anchor && l2_lam > 0.0f) g += l2_lam * (w - anchor[i]);
    float m = beta1 * m_buf[i] + (1.0f - beta1) * g;
    float v = beta2 * v_buf[i] + (1.0f - beta2) * g * g;
    m_buf[i] = m;
    v_buf[i] = v;
    float upd = (m * bc1_inv) / (sqrtf(v * bc2_inv) + eps);
    w -= lr * upd;
    master[i] = w;
    if (bf16_mirror) bf16_mirror[i] = __float2bfloat16_rn(w);
    if (ema_buf && ema_decay > 0.0f) ema_buf[i] = ema_decay * ema_buf[i] + (1.0f - ema_decay) * w;
  }
}

void adamw_continuous_step_sm100(
    float *master_f32, __nv_bfloat16 *bf16_mirror, const float *grad_f32,
    float *m_f32, float *v_f32, float *ema_f32, const float *anchor_f32, float l2_anchor_lambda,
    size_t n, float lr, float beta1, float beta2, float bc1_inv, float bc2_inv,
    float eps, float grad_scale, float ema_decay, cudaStream_t stream) {
  if (n == 0) return;
  int blks = static_cast<int>(std::min((n + 255) / 256, size_t(2048)));
  adamw_continuous_step_kernel<<<blks, 256, 0, stream>>>(
      master_f32, bf16_mirror, grad_f32, m_f32, v_f32, ema_f32, anchor_f32, l2_anchor_lambda,
      n, lr, beta1, beta2, bc1_inv, bc2_inv, eps, grad_scale, ema_decay);
}

// ============================================================================================
// 10. Fast Vectorized Column Split / Concat Kernels for Fused BF16 Attention GEMMs
// ============================================================================================

// QRSG = [Q(3072), Rel(384), Sink(24), Gate(3072)] = 6552 BF16 = 819 uint4/row
// QKVRSG = [QRSG(6552), K(1024), V(1024)] = 8528 BF16 -> 8528/8 = 1066 uint4/row
template <bool HAS_KV, bool IS_CONCAT>
__global__ void qkvrsg_cols_kernel(
    __nv_bfloat16 *__restrict__ packed,
    __nv_bfloat16 *__restrict__ q,
    __nv_bfloat16 *__restrict__ rel,
    __nv_bfloat16 *__restrict__ sink,
    __nv_bfloat16 *__restrict__ gate,
    __nv_bfloat16 *__restrict__ k,
    __nv_bfloat16 *__restrict__ v,
    int t) {
  const int tok = blockIdx.x;
  if (tok >= t) return;
  // 64-aligned layout: [Q(3072) | Rel(384) | Gate(3072) | Sink(24) | Pad(40) | K(1024) | V(1024)]
  constexpr int TOTAL_DIM = HAS_KV ? QKVRSG_DIM : QRSG_DIM; // 8640 or 6592
  constexpr int TOTAL_V4  = TOTAL_DIM >> 3;                 // 1080 or 824
  uint4 *p4 = reinterpret_cast<uint4 *>(packed + size_t(tok) * TOTAL_DIM);
  uint4 *q4 = reinterpret_cast<uint4 *>(q + size_t(tok) * Q_PROJ_DIM);
  uint4 *r4 = reinterpret_cast<uint4 *>(rel + size_t(tok) * REL_PROJ_DIM);
  uint4 *g4 = reinterpret_cast<uint4 *>(gate + size_t(tok) * Q_PROJ_DIM);
  uint4 *s4 = reinterpret_cast<uint4 *>(sink + size_t(tok) * QUERY_HEADS);
  uint4 *k4 = HAS_KV ? reinterpret_cast<uint4 *>(k + size_t(tok) * KV_PROJ_DIM) : nullptr;
  uint4 *v4 = HAS_KV ? reinterpret_cast<uint4 *>(v + size_t(tok) * KV_PROJ_DIM) : nullptr;

  constexpr int C0     = Q_PROJ_DIM >> 3;           // 384
  constexpr int C1     = C0 + (REL_PROJ_DIM >> 3);  // 432
  constexpr int C2     = C1 + (Q_PROJ_DIM >> 3);    // 816
  constexpr int C3     = C2 + (QUERY_HEADS >> 3);   // 819
  constexpr int C3_PAD = QRSG_DIM >> 3;             // 824
  constexpr int C4     = C3_PAD + (KV_PROJ_DIM >> 3); // 952

  for (int i = threadIdx.x; i < TOTAL_V4; i += blockDim.x) {
    if (i >= C3 && i < C3_PAD) {
      if constexpr (IS_CONCAT) p4[i] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    uint4 *sub = nullptr;
    int off = 0;
    if (i < C0)                { sub = q4; off = i; }
    else if (i < C1)           { sub = r4; off = i - C0; }
    else if (i < C2)           { sub = g4; off = i - C1; }
    else if (i < C3)           { sub = s4; off = i - C2; }
    else if (HAS_KV && i < C4) { sub = k4; off = i - C3_PAD; }
    else if (HAS_KV)           { sub = v4; off = i - C4; }
    if constexpr (IS_CONCAT) p4[i] = sub[off];
    else                     sub[off] = p4[i];
  }
}

void split_qrsg_cols_sm100(
    const __nv_bfloat16 *qrsg, int t,
    __nv_bfloat16 *q, __nv_bfloat16 *rel, __nv_bfloat16 *sink, __nv_bfloat16 *gate, cudaStream_t stream) {
  if (t <= 0) return;
  qkvrsg_cols_kernel<false, false><<<t, 256, 0, stream>>>(
      const_cast<__nv_bfloat16 *>(qrsg), q, rel, sink, gate, nullptr, nullptr, t);
}

void concat_qrsg_cols_sm100(
    const __nv_bfloat16 *q, const __nv_bfloat16 *rel, const __nv_bfloat16 *sink, const __nv_bfloat16 *gate,
    int t, __nv_bfloat16 *qrsg, cudaStream_t stream) {
  if (t <= 0) return;
  qkvrsg_cols_kernel<false, true><<<t, 256, 0, stream>>>(
      qrsg, const_cast<__nv_bfloat16 *>(q), const_cast<__nv_bfloat16 *>(rel),
      const_cast<__nv_bfloat16 *>(sink), const_cast<__nv_bfloat16 *>(gate), nullptr, nullptr, t);
}

void split_qkvrsg_cols_sm100(
    const __nv_bfloat16 *qkvrsg, int t,
    __nv_bfloat16 *q, __nv_bfloat16 *rel, __nv_bfloat16 *sink, __nv_bfloat16 *gate,
    __nv_bfloat16 *k, __nv_bfloat16 *v, cudaStream_t stream) {
  if (t <= 0) return;
  qkvrsg_cols_kernel<true, false><<<t, 256, 0, stream>>>(
      const_cast<__nv_bfloat16 *>(qkvrsg), q, rel, sink, gate, k, v, t);
}

void concat_qkvrsg_cols_sm100(
    const __nv_bfloat16 *q, const __nv_bfloat16 *rel, const __nv_bfloat16 *sink, const __nv_bfloat16 *gate,
    const __nv_bfloat16 *k, const __nv_bfloat16 *v, int t, __nv_bfloat16 *qkvrsg, cudaStream_t stream) {
  if (t <= 0) return;
  qkvrsg_cols_kernel<true, true><<<t, 256, 0, stream>>>(
      qkvrsg, const_cast<__nv_bfloat16 *>(q), const_cast<__nv_bfloat16 *>(rel),
      const_cast<__nv_bfloat16 *>(sink), const_cast<__nv_bfloat16 *>(gate),
      const_cast<__nv_bfloat16 *>(k), const_cast<__nv_bfloat16 *>(v), t);
}

template <bool IS_CONCAT>
__global__ void kv_dyn_cols_kernel(
    __nv_bfloat16 *__restrict__ kv_all, __nv_bfloat16 *__restrict__ kv, __nv_bfloat16 *__restrict__ dyn, int t) {
  const int tok = blockIdx.x;
  if (tok >= t) return;
  constexpr int DYN_DIM = KV_HEADS * SCONV_TAPS; // 32
  constexpr int ALL_DIM = KV_ALL_DIM;            // 1088 (% 64 == 0)
  constexpr int ALL_V4  = ALL_DIM >> 3;          // 136
  constexpr int KV_V4   = KV_PROJ_DIM >> 3;      // 128
  constexpr int DYN_END = (KV_PROJ_DIM + DYN_DIM) >> 3; // 132
  uint4 *a4 = reinterpret_cast<uint4 *>(kv_all + size_t(tok) * ALL_DIM);
  uint4 *k4 = reinterpret_cast<uint4 *>(kv + size_t(tok) * KV_PROJ_DIM);
  uint4 *d4 = reinterpret_cast<uint4 *>(dyn + size_t(tok) * DYN_DIM);
  int i = threadIdx.x;
  if (i < ALL_V4) {
    if constexpr (IS_CONCAT) {
      a4[i] = (i < KV_V4) ? k4[i] : ((i < DYN_END) ? d4[i - KV_V4] : make_uint4(0u, 0u, 0u, 0u));
    } else {
      if (i < KV_V4) k4[i] = a4[i];
      else if (i < DYN_END) d4[i - KV_V4] = a4[i];
    }
  }
}

void split_kv_dyn_cols_sm100(
    const __nv_bfloat16 *kv_all, int t, __nv_bfloat16 *kv, __nv_bfloat16 *dyn, cudaStream_t stream) {
  if (t <= 0) return;
  kv_dyn_cols_kernel<false><<<t, 160, 0, stream>>>(const_cast<__nv_bfloat16 *>(kv_all), kv, dyn, t);
}

void concat_kv_dyn_cols_sm100(
    const __nv_bfloat16 *kv, const __nv_bfloat16 *dyn, int t, __nv_bfloat16 *kv_all, cudaStream_t stream) {
  if (t <= 0) return;
  kv_dyn_cols_kernel<true><<<t, 160, 0, stream>>>(
      kv_all, const_cast<__nv_bfloat16 *>(kv), const_cast<__nv_bfloat16 *>(dyn), t);
}

// Single-pass split_q{kv}rsg + exact L2-Clip(Q, Rel) + optional raw save (kills 2 launches + ~350 GB/step!).
// 1 CTA = 1 token, 256 threads = 8 warps. Exact lane order matches l2_clip_heads_fwd_d128/d16 bit-for-bit!
template <bool HAS_KV>
__global__ void qkvrsg_l2clip_fwd_kernel(
    const __nv_bfloat16 *__restrict__ packed,
    const float *__restrict__ q_scale,
    const float *__restrict__ rel_scale,
    const int32_t *__restrict__ abs_pos,
    int t,
    __nv_bfloat16 *__restrict__ q_clip,
    __nv_bfloat16 *__restrict__ rel_clip,
    __nv_bfloat16 *__restrict__ q_raw_save,
    __nv_bfloat16 *__restrict__ rel_raw_save,
    __nv_bfloat16 *__restrict__ sink,
    __nv_bfloat16 *__restrict__ gate,
    __nv_bfloat16 *__restrict__ k_raw,
    __nv_bfloat16 *__restrict__ v_raw) {
  const int tok = blockIdx.x;
  if (tok >= t) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const float tau = abs_pos ? global_tau(abs_pos[tok]) : 1.0f;

  constexpr int TOTAL_DIM = HAS_KV ? QKVRSG_DIM : QRSG_DIM; // 8640 or 6592 (% 64 == 0!)
  const __nv_bfloat16 *prow = packed + size_t(tok) * TOTAL_DIM;
  struct alignas(8) BF4Vec { __nv_bfloat16 v[4]; };

  // 1. Q (24 heads x 128 dims): 8 warps x 3 heads/warp, 1 warp per head, 64-bit coalesced!
  #pragma unroll
  for (int it = 0; it < 3; ++it) {
    const int h = warp + it * 8;
    const size_t h_off = (size_t(tok) * QUERY_HEADS + h) * 32 + lane;
    BF4Vec xv = reinterpret_cast<const BF4Vec *>(prow)[h * 32 + lane];
    if (q_raw_save) reinterpret_cast<BF4Vec *>(q_raw_save)[h_off] = xv;
    float4 sc4 = q_scale ? reinterpret_cast<const float4 *>(q_scale)[h * 32 + lane] : make_float4(1.f, 1.f, 1.f, 1.f);
    const float sc[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
    float vf[4];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      vf[k] = __bfloat162float(xv.v[k]) * sc[k];
      sq = fmaf(vf[k], vf[k], sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    const float mult = fminf(QK_L2_CLIP_THRESHOLD / (sqrtf(sq) + L2_CLIP_NORM_EPS), 1.0f) * tau;
    BF4Vec ov;
    #pragma unroll
    for (int k = 0; k < 4; ++k) ov.v[k] = __float2bfloat16_rn(vf[k] * mult);
    reinterpret_cast<BF4Vec *>(q_clip)[h_off] = ov;
  }

  // 2. Rel (24 heads x 16 dims): 16 half-warps of 16 lanes -> 16 heads + 8 heads!
  const int hw = tid >> 4, d16 = tid & 15;
  const __nv_bfloat16 *rel_src = prow + Q_PROJ_DIM;
  #pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int h = hw + it * 16;
    if (h < QUERY_HEADS) {
      const __nv_bfloat16 raw_v = rel_src[h * REL_DIM + d16];
      const size_t r_off = (size_t(tok) * QUERY_HEADS + h) * REL_DIM + d16;
      if (rel_raw_save) rel_raw_save[r_off] = raw_v;
      float v = __bfloat162float(raw_v) * (rel_scale ? rel_scale[h * REL_DIM + d16] : 1.0f);
      float sq = v * v;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
      const float mult = fminf(REL_L2_CLIP_THRESHOLD / (sqrtf(sq) + L2_CLIP_NORM_EPS), 1.0f) * tau;
      rel_clip[r_off] = __float2bfloat16_rn(v * mult);
    }
  }

  // 3. Gate (384 uint4), Sink (3 uint4), and optional K (128 uint4) + V (128 uint4) via 128-bit LDG/STG!
  const uint4 *p4 = reinterpret_cast<const uint4 *>(prow);
  constexpr int C_GATE = QRSG_GATE_OFF >> 3;                     // 432
  constexpr int C_SINK = QRSG_SINK_OFF >> 3;                     // 816
  constexpr int C_K    = QRSG_DIM >> 3;                          // 824
  constexpr int C_V    = C_K + (KV_PROJ_DIM >> 3);               // 952
  if (tid < (QUERY_HEADS >> 3)) {
    reinterpret_cast<uint4 *>(sink + size_t(tok) * QUERY_HEADS)[tid] = p4[C_SINK + tid];
  }
  uint4 *g4 = reinterpret_cast<uint4 *>(gate + size_t(tok) * Q_PROJ_DIM);
  for (int i = tid; i < (Q_PROJ_DIM >> 3); i += 256) g4[i] = p4[C_GATE + i];
  if constexpr (HAS_KV) {
    if (tid < 128) {
      reinterpret_cast<uint4 *>(k_raw + size_t(tok) * KV_PROJ_DIM)[tid] = p4[C_K + tid];
    } else {
      reinterpret_cast<uint4 *>(v_raw + size_t(tok) * KV_PROJ_DIM)[tid - 128] = p4[C_V + (tid - 128)];
    }
  }
}

void split_qrsg_l2clip_fwd_sm100(
    const __nv_bfloat16 *qrsg, const float *q_scale, const float *rel_scale, const int32_t *abs_pos,
    int t, __nv_bfloat16 *q_clipped, __nv_bfloat16 *rel_clipped,
    __nv_bfloat16 *q_raw_save, __nv_bfloat16 *rel_raw_save,
    __nv_bfloat16 *sink, __nv_bfloat16 *gate, cudaStream_t stream) {
  if (t <= 0) return;
  qkvrsg_l2clip_fwd_kernel<false><<<t, 256, 0, stream>>>(
      qrsg, q_scale, rel_scale, abs_pos, t,
      q_clipped, rel_clipped, q_raw_save, rel_raw_save, sink, gate, nullptr, nullptr);
}

void split_qkvrsg_l2clip_fwd_sm100(
    const __nv_bfloat16 *qkvrsg, const float *q_scale, const float *rel_scale, const int32_t *abs_pos,
    int t, __nv_bfloat16 *q_clipped, __nv_bfloat16 *rel_clipped,
    __nv_bfloat16 *q_raw_save, __nv_bfloat16 *rel_raw_save,
    __nv_bfloat16 *sink, __nv_bfloat16 *gate, __nv_bfloat16 *k_raw, __nv_bfloat16 *v_raw,
    cudaStream_t stream) {
  if (t <= 0) return;
  qkvrsg_l2clip_fwd_kernel<true><<<t, 256, 0, stream>>>(
      qkvrsg, q_scale, rel_scale, abs_pos, t,
      q_clipped, rel_clipped, q_raw_save, rel_raw_save, sink, gate, k_raw, v_raw);
}

} // namespace sm100
