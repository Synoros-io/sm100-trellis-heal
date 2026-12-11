// SPDX-License-Identifier: FSL-1.1-ALv2
#include "moe_sm100.cuh"
#include "fused_blocks.cuh"

#include <cublasLt.h>
#include <cuda_fp4.h>
#include <math_constants.h>
#include <cute/tensor.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace sm100 {
namespace {
constexpr int H = HIDDEN_SIZE, I = EXPERT_INTER, G = EXPERT_GU_OUT, E = LOCAL_EXPERTS;
constexpr int Threads = 128; // Four independent warps cooperate on one token/activation row.
constexpr int Vectors = I / 4; // 288 = 9 warps exact! 1 vector/thread, 0 inner loop, half the regs!
constexpr int VecThreads = Vectors;
using BF = __nv_bfloat16;
using F8 = __nv_fp8_e4m3;
using u8 = uint8_t;
static_assert(NUM_EXPERTS == 128 && E == 64 && TOP_K == 8 && G == 2 * I);
static_assert(VecThreads == 288 && (VecThreads % 32) == 0);
void check_lt(cublasStatus_t s) {
  if (s != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("MoE cuBLASLt status " + std::to_string(int(s)));
}
void check_tokens(int t, MoeWorkspace const &w) {
  if (t < 0 || t > w.max_tokens_all)
    throw std::invalid_argument("MoE token capacity exceeded");
}
int row_grid(int t, MoeWorkspace const &w) { return std::max(1, std::min(t, w.sm_count * 16)); }
__device__ float warp_max(float v) {
#pragma unroll
  for (int d = 16; d; d /= 2)
    v = fmaxf(v, __shfl_xor_sync(~0u, v, d));
  return v;
}
template <int NT = Threads> __device__ float row_max(float v) {
  __shared__ float warps[NT / 32];
  v = warp_max(v);
  if (!(threadIdx.x % 32))
    warps[threadIdx.x / 32] = v;
  __syncthreads();
  float m = warp_max((threadIdx.x % 32) < NT / 32 ? warps[threadIdx.x % 32] : 0.f);
  __syncthreads();
  return m;
}
__device__ float unit(float m) { return fmaxf(m, 1.e-12f) * (1.f / E4M3_MAX); }
__device__ float rounded(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ float htanh(float x) {
  float y;
  asm("tanh.approx.f32 %0,%1;" : "=f"(y) : "f"(x));
  return y;
}
// Exact IEEE sigmoid retained for router top-8 tie-breaking (pick); hardware tanh.approx.f32
// sigmoid (<1e-6 error vs BF16's 7.8e-3) accelerates SwiGLU & dual_bwd ALU by ~25x!
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float fast_sigmoid(float x) { return fmaf(0.5f, htanh(0.5f * x), 0.5f); }
// W13 in both banks is split: [gate[0:I], up[0:I]]. A checkpoint stored as
// [gate0,up0,gate1,up1,...] needs split_gate_and_up on BOTH codes and scales at load.
template <bool Fast> __device__ __forceinline__ float swiglu(float g, float u) {
  constexpr float inv_g = 1.f / MLP_GATE_SOFTCAP;
  constexpr float inv_u = 1.f / MLP_UP_SOFTCAP;
  float a = Fast ? htanh(g * inv_g) : tanhf(g * inv_g);
  float b = Fast ? htanh(u * inv_u) : tanhf(u * inv_u);
  float s = Fast ? fast_sigmoid(g) : sigmoid(g);
  return ((MLP_GATE_SOFTCAP * a) * s) * (MLP_UP_SOFTCAP * b);
}
__device__ int expert_for(int row, int const *offs) {
  int e = 0;
#pragma unroll
  for (int d = E / 2; d; d /= 2)
    if (offs[e + d] <= row)
      e += d;
  return e;
}

constexpr int SCATTER_CHUNK = 2048; // 8 steps x 256 threads; 128 chunks @ 32K tokens (1 single SM wave!)

// One warp owns 128 scores (8 warps/block = 256 threads). Zero atomics. Equal keys select smaller id.
template <bool WriteKeys>
__global__ void pick(float const *logits, float const *bias, int t, int lo, int hi, int *idx, float *weights,
                     u8 *keys) {
  int token = int(blockIdx.x) * (int(blockDim.x) / 32) + int(threadIdx.x) / 32;
  int lane = threadIdx.x & 31;
  if (token >= t)
    return;
  float s[4], k[4], w = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int e = 32 * j + lane;
    s[j] = sigmoid(logits[size_t(token) * NUM_EXPERTS + e]);
    k[j] = s[j] + bias[e];
  }
#pragma unroll
  for (int i = 0; i < TOP_K; ++i) {
    int jmax = 0;
#pragma unroll
    for (int j = 1; j < 4; ++j)
      if (k[j] > k[jmax])
        jmax = j;
    float best = k[jmax];
    int win = lane + 32 * jmax;
#pragma unroll
    for (int d = 16; d; d /= 2) {
      float v = __shfl_xor_sync(~0u, best, d);
      int e = __shfl_xor_sync(~0u, win, d);
      if (v > best || (v == best && e < win)) {
        best = v;
        win = e;
      }
    }
    float unbiased = __shfl_sync(~0u, s[jmax], win % 32);
    if (lane == win % 32)
      k[jmax] = -CUDART_INF_F;
    if (lane == i) {
      size_t p = size_t(token) * TOP_K + i;
      idx[p] = win;
      w = unbiased;
      if constexpr (WriteKeys)
        keys[p] = (win >= lo && win < hi) ? u8(win - lo) : u8(E);
    }
  }
  float sum = w;
#pragma unroll
  for (int d = 1; d < TOP_K; d *= 2)
    sum += __shfl_xor_sync(~0u, sum, d);
  if (lane < TOP_K)
    weights[size_t(token) * TOP_K + lane] = (w / (sum + ROUTER_WEIGHT_SUM_EPS)) * ROUTE_SCALE;
}

// Deterministic, zero-global-atomic stable 64-bucket scatter: produces bit-exact ascending slot order
// identical to cub::DeviceRadixSort::SortPairs in ~15 us with 0 spills!
template <bool FromIdx>
__global__ void chunk_hist(int64_t n_slots, void const *src, int lo, int hi, int *chunk_offs) {
  __shared__ int s_cnt[E];
  int tid = threadIdx.x, lane = tid & 31;
  if (tid < E)
    s_cnt[tid] = 0;
  __syncthreads();
  int64_t base = int64_t(blockIdx.x) * SCATTER_CHUNK;
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    int64_t slot = base + int64_t(step) * 256 + tid;
    int key = int(E);
    if (slot < n_slots) {
      if constexpr (FromIdx) {
        int win = static_cast<int const *>(src)[slot];
        key = (win >= lo && win < hi) ? (win - lo) : int(E);
      } else {
        key = int(static_cast<u8 const *>(src)[slot]);
      }
    }
    unsigned eq = __match_any_sync(0xffffffffu, key);
    if (key < E && (eq & ((1u << lane) - 1u)) == 0u)
      atomicAdd(&s_cnt[key], __popc(eq));
  }
  __syncthreads();
  if (tid < E)
    chunk_offs[size_t(blockIdx.x) * E + tid] = s_cnt[tid];
}

__global__ void scan_chunks(int n_chunks, int *chunk_offs, int *counts, int *offs) {
  __shared__ int s_tot[E];
  __shared__ int s_base[E];
  int e = threadIdx.x;
  int sum = 0;
  for (int c = 0; c < n_chunks; ++c) {
    int v = chunk_offs[size_t(c) * E + e];
    chunk_offs[size_t(c) * E + e] = sum;
    sum += v;
  }
  counts[e] = sum;
  s_tot[e] = sum;
  __syncthreads();
  if (e < 32) {
    int ca = s_tot[e], cb = s_tot[e + 32];
    int a = ca, b = cb;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      int x = __shfl_up_sync(~0u, a, d), y = __shfl_up_sync(~0u, b, d);
      if (e >= d) {
        a += x;
        b += y;
      }
    }
    int a31 = __shfl_sync(~0u, a, 31);
    offs[1 + e] = a;
    offs[33 + e] = b + a31;
    if (!e)
      offs[0] = 0;
    s_base[e] = a - ca;
    s_base[e + 32] = (b - cb) + a31;
  }
  __syncthreads();
  int gbase = s_base[e];
  for (int c = 0; c < n_chunks; ++c)
    chunk_offs[size_t(c) * E + e] += gbase;
}

template <bool FromIdx>
__global__ void scatter_stable(int64_t n_slots, void const *src, int lo, int hi, int const *chunk_offs,
                               int *perm, int *inv) {
  __shared__ int s_base[E];
  __shared__ uint16_t s_wcnt[8][E];
  __shared__ int s_wbase[8][E];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < E)
    s_base[tid] = chunk_offs[size_t(blockIdx.x) * E + tid];
  int64_t chunk_base = int64_t(blockIdx.x) * SCATTER_CHUNK;
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    s_wcnt[tid >> 6][tid & 63] = 0;
    s_wcnt[(tid >> 6) + 4][tid & 63] = 0;
    __syncthreads();
    int64_t slot = chunk_base + int64_t(step) * 256 + tid;
    int key = int(E);
    if (slot < n_slots) {
      if constexpr (FromIdx) {
        int win = static_cast<int const *>(src)[slot];
        key = (win >= lo && win < hi) ? (win - lo) : int(E);
      } else {
        key = int(static_cast<u8 const *>(src)[slot]);
      }
    }
    unsigned eq = __match_any_sync(0xffffffffu, key);
    int w_rank = __popc(eq & ((1u << lane) - 1u));
    if (key < E && w_rank == 0)
      s_wcnt[warp][key] = uint16_t(__popc(eq));
    __syncthreads();
    if (tid < E) {
      int off = s_base[tid];
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        s_wbase[w][tid] = off;
        off += int(s_wcnt[w][tid]);
      }
      s_base[tid] = off;
    }
    __syncthreads();
    if (slot < n_slots) {
      if (key < E) {
        int dst = s_wbase[warp][key] + w_rank;
        perm[dst] = int(slot);
        inv[slot] = dst;
      } else {
        inv[slot] = -1;
      }
    }
  }
}
} // namespace

// Lt descriptors are created only at initialization. The token extent may change
// between visits; the arena and descriptors are private to this in-flight stream.
struct MoeRouterLt {
  cublasLtHandle_t h{};
  cublasLtMatmulDesc_t op{};
  cublasLtMatrixLayout_t a{}, b{}, d{};
  MoeRouterLt(int t) {
    check_lt(cublasLtCreate(&h));
    // Native BF16 x BF16 -> FP32 Tensor Core accumulation: exact BF16 product, full FP32 sum, zero widen HBM!
    check_lt(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t tr = CUBLAS_OP_T;
    check_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tr, sizeof(tr)));
    check_lt(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, H, NUM_EXPERTS, H));
    check_lt(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, H, t, H));
    check_lt(cublasLtMatrixLayoutCreate(&d, CUDA_R_32F, NUM_EXPERTS, t, NUM_EXPERTS));
  }
  ~MoeRouterLt() {
    cublasLtMatrixLayoutDestroy(d);
    cublasLtMatrixLayoutDestroy(b);
    cublasLtMatrixLayoutDestroy(a);
    cublasLtMatmulDescDestroy(op);
    cublasLtDestroy(h);
  }
};
void route_moe_ep_sm100(BF const *x, BF const *gate, float const *bias, int t, int lo, int hi,
                        MoeWorkspace &w, cudaStream_t st) {
  check_tokens(t, w);
  if (lo < 0 || hi < lo || hi > NUM_EXPERTS || hi - lo > E)
    throw std::invalid_argument("invalid expert shard");
  if (!t) {
    CUDA_CHECK(cudaMemsetAsync(w.expert_offs, 0, (E + 1) * sizeof(int), st));
    CUDA_CHECK(cudaMemsetAsync(w.expert_counts, 0, E * sizeof(int), st));
    return;
  }
  auto &lt = *w.lt;
  uint64_t cols = t;
  for (auto l : {lt.b, lt.d})
    check_lt(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_COLS, &cols, sizeof(cols)));
  const float one = 1, zero = 0;
  check_lt(cublasLtMatmul(lt.h, lt.op, &one, gate, lt.a, x, lt.b, &zero, w.router_logits, lt.d,
                          w.router_logits, lt.d, nullptr, w.gemm_workspace, w.gemm_workspace_bytes, st));
  pick<true><<<(t + 7) / 8, 256, 0, st>>>(w.router_logits, bias, t, lo, hi, w.topk_idx, w.topk_weights, w.keys_in);
  int64_t n_slots = int64_t(t) * TOP_K;
  int n_chunks = int((n_slots + SCATTER_CHUNK - 1) / SCATTER_CHUNK);
  chunk_hist<false><<<n_chunks, 256, 0, st>>>(n_slots, w.keys_in, lo, hi, w.chunk_offs);
  scan_chunks<<<1, E, 0, st>>>(n_chunks, w.chunk_offs, w.expert_counts, w.expert_offs);
  scatter_stable<false><<<n_chunks, 256, 0, st>>>(n_slots, w.keys_in, lo, hi, w.chunk_offs, w.perm, w.inv_perm);
  CUDA_CHECK(cudaPeekAtLastError());
}

void route_moe_pick_local_sm100(BF const *x_local, BF const *gate, float const *bias, int t_local,
                                int32_t *out_topk_idx, float *out_topk_weights, MoeWorkspace &w, cudaStream_t st) {
  check_tokens(t_local, w);
  if (!t_local) return;
  auto &lt = *w.lt;
  uint64_t cols = t_local;
  for (auto l : {lt.b, lt.d})
    check_lt(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_COLS, &cols, sizeof(cols)));
  const float one = 1, zero = 0;
  check_lt(cublasLtMatmul(lt.h, lt.op, &one, gate, lt.a, x_local, lt.b, &zero, w.router_logits, lt.d,
                          w.router_logits, lt.d, nullptr, w.gemm_workspace, w.gemm_workspace_bytes, st));
  pick<false><<<(t_local + 7) / 8, 256, 0, st>>>(w.router_logits, bias, t_local, 0, 0, out_topk_idx, out_topk_weights, nullptr);
  CUDA_CHECK(cudaPeekAtLastError());
}

void route_moe_scatter_from_topk_sm100(int32_t const *topk_idx_all, float const *topk_rw_all, int t,
                                       int lo, int hi, MoeWorkspace &w, cudaStream_t st) {
  check_tokens(t, w);
  if (lo < 0 || hi < lo || hi > NUM_EXPERTS || hi - lo > E)
    throw std::invalid_argument("invalid expert shard");
  if (!t) {
    CUDA_CHECK(cudaMemsetAsync(w.expert_offs, 0, (E + 1) * sizeof(int), st));
    CUDA_CHECK(cudaMemsetAsync(w.expert_counts, 0, E * sizeof(int), st));
    return;
  }
  int64_t n_slots = int64_t(t) * TOP_K;
  if (topk_idx_all != w.topk_idx)
    CUDA_CHECK(cudaMemcpyAsync(w.topk_idx, topk_idx_all, size_t(n_slots) * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
  if (topk_rw_all && topk_rw_all != w.topk_weights)
    CUDA_CHECK(cudaMemcpyAsync(w.topk_weights, topk_rw_all, size_t(n_slots) * sizeof(float), cudaMemcpyDeviceToDevice, st));
  int n_chunks = int((n_slots + SCATTER_CHUNK - 1) / SCATTER_CHUNK);
  chunk_hist<true><<<n_chunks, 256, 0, st>>>(n_slots, topk_idx_all, lo, hi, w.chunk_offs);
  scan_chunks<<<1, E, 0, st>>>(n_chunks, w.chunk_offs, w.expert_counts, w.expert_offs);
  scatter_stable<true><<<n_chunks, 256, 0, st>>>(n_slots, topk_idx_all, lo, hi, w.chunk_offs, w.perm, w.inv_perm);
  CUDA_CHECK(cudaPeekAtLastError());
}
namespace {
using namespace cute;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using GBF = cutlass::bfloat16_t;
using G8 = cutlass::float_e4m3_t;
using PS = Shape<int, int, int>;
using Group = cutlass::gemm::GroupProblemShape<PS>;
namespace cf = cutlass::epilogue::fusion;
namespace cg = cutlass::gemm;
enum class Fmt { Fp8, Nv, Mx };
enum class Op { Fwd, Dx, Dw };
// Unlike a scalar group alpha alone this tree multiplies row_outer * expert_factor
// in float first. Alignment=1: an expert's compact row offset can be odd.
template <class CK>
using RowFactor = cf::Sm90EVT<
    cf::Sm90Compute<cutlass::multiplies, GBF, float, cutlass::FloatRoundStyle::round_to_nearest>,
    cf::Sm90EVT<cf::Sm90Compute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>,
                cf::Sm90ColBroadcast<0, Shape<_128, _256, CK>, float *, float, Stride<_1, _0, _0>, 1>,
                cf::Sm90ScalarBroadcastPtrArray<float, Stride<_0, _0, int64_t>>>,
    cf::Sm90AccFetch>;

// TileN=256 for N=2304 (Fwd, dx_gu, dw_gu -> ~3,000 TF); TileN=128 for N=1152 (dx_dn, dw_dn -> 0% N-pad!).
template <Fmt F, Op O, int TileN = 256> struct GroupGemm {
  static constexpr bool nv = F == Fmt::Nv, native = F != Fmt::Fp8;
  using In = std::conditional_t<nv, cutlass::nv_float4_t<cutlass::float_e2m1_t>,
                                std::conditional_t<native, cutlass::mx_float8_t<G8>, G8>>;
  using OC =
      std::conditional_t<native, cutlass::arch::OpClassBlockScaledTensorOp, cutlass::arch::OpClassTensorOp>;
  using LA = std::conditional_t<O == Op::Dw, Col, Row>;
  using LB = std::conditional_t<O == Op::Fwd, Col, Row>;
  using Schedule =
      std::conditional_t<nv, cg::KernelPtrArrayTmaWarpSpecialized2SmNvf4Sm100,
                         std::conditional_t<native, cg::KernelPtrArrayTmaWarpSpecialized2SmMxf8f6f4Sm100,
                                            cg::KernelPtrArrayTmaWarpSpecialized2SmSm100>>;
  using CK = std::conditional_t<nv, _256, _128>;
  using Tile = Shape<_256, Int<TileN>, CK>;
  using Cluster = Shape<_2, _1, _1>;
  using Fusion = std::conditional_t<O == Op::Fwd, RowFactor<CK>, cf::LinearCombination<GBF, float>>;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100, OC, Tile, Cluster, Shape<_128, _64>, float, float,
      std::conditional_t<O == Op::Dw, GBF, void>, Row *, 8, GBF, Row *, 8,
      cutlass::epilogue::PtrArrayTmaWarpSpecialized2Sm, Fusion>::CollectiveOp;
  using Main = typename cg::collective::CollectiveBuilder<
      cutlass::arch::Sm100, OC, In, LA *, (nv ? 32 : 16), In, LB *, (nv ? 32 : 16), float, Tile, Cluster,
      cg::collective::StageCountAutoCarveout<int(sizeof(typename Epi::SharedStorage))>, Schedule>::CollectiveOp;
  using Kernel = cg::kernel::GemmUniversal<Group, Main, Epi>;
  using Gemm = cg::device::GemmUniversalAdapter<Kernel>;
};
struct Arrays {
  PS *problems;
  void **a, **b, **c, **d, **sfa, **sfb;
  void *sa, *sb, *sc, *sd, *la, *lb;
  float const **row;
  float const **alpha;
  float *factors;
};
struct Buffers {
  void const *a, *b;
  BF *d;
  float const *row = nullptr;
  float const *factor = nullptr;
  float const *other_factor = nullptr;
  u8 const *sfa = nullptr;
  u8 const *sfb = nullptr;
};
// Allocate scale atoms per group rather than allowing short adjacent groups to share
// a partially written 128-row tile. This upper bound uses no device prefix sum.
__host__ __device__ constexpr size_t sf_base(int first, int e, int blocks) {
  return size_t((first + 127) / 128 + e) * 128 * ((blocks + 3) & ~3);
}
__host__ __device__ constexpr size_t sf_index(int row, int block, int blocks) {
  return size_t(row / 128) * 128 * ((blocks + 3) & ~3) + (block / 4) * 512 + (row % 32) * 16 +
         ((row % 128) / 32) * 4 + block % 4;
}
template <Fmt F, Op O, int TileN = 256>
__global__ void describe(Arrays v, Buffers p, int const *offs, int n, int k) {
  using C = GroupGemm<F, O, TileN>;
  using K = typename C::Kernel;
  int e = threadIdx.x, first = offs[e], rows = offs[e + 1] - first;
  // n,k always refer to the stored weight shape [out,in].
  int m = O == Op::Dw ? (rows ? n : 0) : rows, nn = O == Op::Fwd ? n : k,
      kk = O == Op::Dw ? max(rows, 1) : (O == Op::Dx ? n : k);
  v.problems[e] = make_shape(m, nn, kk);
  constexpr int pack = F == Fmt::Nv ? 2 : 1;
  size_t aoff = size_t(first) * (O == Op::Fwd ? k : n) / pack;
  size_t boff = O == Op::Dw ? size_t(first) * k : size_t(e) * n * k / pack;
  size_t doff = O == Op::Dw ? size_t(e) * n * k : size_t(first) * nn;
  v.a[e] = (void *)((u8 const *)p.a + aoff);
  v.b[e] = (void *)((u8 const *)p.b + boff);
  v.d[e] = p.d + doff;
  v.c[e] = v.d[e];
  v.factors[e] = (p.factor ? p.factor[e] : 1.f) * (p.other_factor ? p.other_factor[e] : 1.f);
  v.alpha[e] = v.factors + e;
  v.row[e] = p.row ? p.row + first : nullptr;
  using SA = typename K::InternalStrideA;
  using SB = typename K::InternalStrideB;
  using SC = typename K::InternalStrideC;
  using SD = typename K::InternalStrideD;
  static_assert(sizeof(SA) <= 16 && sizeof(SB) <= 16 && sizeof(SC) <= 16 && sizeof(SD) <= 16);
  // No TMA work is issued for an empty M. Keep its stride/layout metadata nonzero.
  int ld_m = max(1, m);
  ((SA *)v.sa)[e] = cutlass::make_cute_packed_stride(SA{}, make_shape(ld_m, kk, 1));
  ((SB *)v.sb)[e] = cutlass::make_cute_packed_stride(SB{}, make_shape(nn, kk, 1));
  ((SC *)v.sc)[e] = cutlass::make_cute_packed_stride(SC{}, make_shape(ld_m, nn, 1));
  ((SD *)v.sd)[e] = cutlass::make_cute_packed_stride(SD{}, make_shape(ld_m, nn, 1));
  if constexpr (F != Fmt::Fp8) {
    using Main = typename C::Main;
    using SF = typename Main::Sm1xxBlkScaledConfig;
    using A = typename Main::InternalLayoutSFA;
    using B = typename Main::InternalLayoutSFB;
    static_assert(sizeof(A) <= 64 && sizeof(B) <= 64);
    int blocks = k / SF::SFVecSize;
    v.sfa[e] = (void *)(p.sfa + sf_base(first, e, blocks));
    v.sfb[e] = (void *)(p.sfb + size_t(e) * ((n + 127) & ~127) * ((blocks + 3) & ~3));
    ((A *)v.la)[e] = SF::tile_atom_to_shape_SFA(make_shape(ld_m, nn, kk, 1));
    ((B *)v.lb)[e] = SF::tile_atom_to_shape_SFB(make_shape(ld_m, nn, kk, 1));
  }
}
template <Fmt F, Op O, int TileN = 256>
void gemm(MoeWorkspace &w, void *shapes, int const *offs, int n, int k, Buffers p, bool accum,
          cudaStream_t st) {
  using C = GroupGemm<F, O, TileN>;
  using Gm = typename C::Gemm;
  Arrays v{(PS *)shapes, w.ptr_a,          w.ptr_b,      w.ptr_c,           w.ptr_d,    w.ptr_sfa,
           w.ptr_sfb,    w.stride_a,       w.stride_b,   w.stride_c,        w.stride_d, w.layout_sfa,
           w.layout_sfb, w.row_scale_ptrs, w.alpha_ptrs, w.expert_alpha_buf};
  describe<F, O, TileN><<<1, E, 0, st>>>(v, p, offs, n, k);
  typename Gm::Arguments a{};
  a.mode = cg::GemmUniversalMode::kGrouped;
  a.problem_shape = {E, v.problems, nullptr};
  a.hw_info.device_id = w.device_id;
  a.hw_info.sm_count = w.sm_count;
  auto &ml = a.mainloop;
  auto &ep = a.epilogue;
  // Use each collective's actual pointer type (NVFP4 uses sub-byte elements).
  ml.ptr_A = (decltype(ml.ptr_A))v.a;
  ml.ptr_B = (decltype(ml.ptr_B))v.b;
  ml.dA = (decltype(ml.dA))v.sa;
  ml.dB = (decltype(ml.dB))v.sb;
  if constexpr (F != Fmt::Fp8) {
    ml.ptr_SFA = (decltype(ml.ptr_SFA))v.sfa;
    ml.ptr_SFB = (decltype(ml.ptr_SFB))v.sfb;
    ml.layout_SFA = (decltype(ml.layout_SFA))v.la;
    ml.layout_SFB = (decltype(ml.layout_SFB))v.lb;
  }
  ep.ptr_C = (decltype(ep.ptr_C))v.c;
  ep.ptr_D = (decltype(ep.ptr_D))v.d;
  ep.dC = (decltype(ep.dC))v.sc;
  ep.dD = (decltype(ep.dD))v.sd;
  if constexpr (O == Op::Fwd) {
    ep.thread.op_0.op_0.ptr_col = v.row;
    ep.thread.op_0.op_1.scalar_ptr_arrays[0] = v.alpha;
    ep.thread.op_0.op_1.dScalar[0] = {_0{}, _0{}, 1};
  } else {
    ep.thread.alpha_ptr_array = v.alpha;
    ep.thread.dAlpha = {_0{}, _0{}, 1};
    ep.thread.beta = accum ? 1.f : 0.f;
  }
  Gm g;
  if (g.get_workspace_size(a) > w.gemm_workspace_bytes)
    throw std::length_error("MoE grouped workspace too small");
  auto status = g(a, w.gemm_workspace, st);
  if (status != cutlass::Status::kSuccess)
    throw std::runtime_error(cutlassGetStatusString(status));
}
struct Nibble {
  u8 bits;
  float value;
};
__device__ Nibble e2m1(float x) {
  // RN-even gives the oracle's alternating inclusive/exclusive midpoints.
  // CUDA implements both directions with native E2M1x2 conversions on SM100a.
  __nv_fp4_e2m1 q(x);
  return {q.__x, static_cast<float>(q)};
}
struct alignas(8) BF4_N { BF v[4]; };
struct Block16Cand {
  uint64_t packed;
  u8 s;
  float error;
};
// 1 thread evaluates a full 16-element NVFP4 Four-Over-Six candidate with ZERO shuffles,
// bit-exact 4-level binary tree sum matching pairwise_block_sum, and packed 8-byte uint64 output!
__device__ __forceinline__ Block16Cand eval_nvfp4_block16(
    const float (&xv)[16], float bmax, float enc, float dec, float outer, float target_inv) {
  F8 sf(fminf(E4M3_MAX, __fmul_rn(bmax, __fmul_rn(enc, target_inv))));
  float sff = float(sf);
  float denom = __fmul_rn(sff, dec);
  float inv_d = (denom > 0.f) ? __frcp_rn(denom) : FLT_MAX;
  float mul = fminf(FLT_MAX, inv_d);
  uint64_t packed = 0;
  float err[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    auto q = e2m1(__fmul_rn(xv[k], mul));
    packed |= uint64_t(q.bits) << (k * 4);
    // Exact (q * sff) * outer association matching reference/expert_formats.py:85-88!
    err[k] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q.value, sff), outer), xv[k]));
  }
  // Exact pairwise reduction tree matching XOR distances 1, 2, 4, 8!
  float s0 = (err[0] + err[1]) + (err[2] + err[3]);
  float s1 = (err[4] + err[5]) + (err[6] + err[7]);
  float s2 = (err[8] + err[9]) + (err[10] + err[11]);
  float s3 = (err[12] + err[13]) + (err[14] + err[15]);
  return {packed, sf.__x, (s0 + s1) + (s2 + s3)};
}
template <bool Nv, bool Activation, int Width, int QThreads>
__global__ void native_quant(BF const *input, int t, int const *offs, int const *perm, float const *rw,
                             u8 *codes, u8 *scales, float *outer_scale) {
  constexpr int B = Nv ? 16 : 32, Blocks = Width / B;
  static_assert(Width % 4 == 0);
  int n = Activation ? offs[E] : t;
  if constexpr (Nv) {
    // SMEM-staged 1-thread-per-block NVFP4 Four-Over-Six: 0 shuffles, coalesced uint64 nibble stores!
    static_assert(QThreads >= Blocks);
    __shared__ float s_row[Width];
    constexpr int Vecs = Width / 4;
    for (int r = blockIdx.x; r < n; r += gridDim.x) {
      int e = Activation ? expert_for(r, offs) : 0, start = Activation ? offs[e] : 0;
      float w = Activation ? rw[perm[r]] : 1.f;
      auto row_v = reinterpret_cast<BF4_N const *>(input + size_t(r) * (Activation ? 2 * Width : Width));
      float m = 0.f;
      for (int vi = threadIdx.x; vi < Vecs; vi += QThreads) {
        BF4_N gv = row_v[vi];
        BF4_N uv{};
        if constexpr (Activation)
          uv = row_v[Vecs + vi];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
          float x = float(gv.v[l]);
          if constexpr (Activation)
            x = rounded(swiglu<true>(x, float(uv.v[l])) * w);
          s_row[vi * 4 + l] = x;
          m = fmaxf(m, fabsf(x));
        }
      }
      // row_max includes __syncthreads(), making s_row[] visible to all threads!
      m = row_max<QThreads>(m);
      float outer = m * (1.f / FOUROVERSIX_TARGET);
      float enc = fminf(FLT_MAX, __fdiv_rn(FOUROVERSIX_TARGET, m));
      float dec = __fdiv_rn(1.f, enc);
      if (!threadIdx.x)
        outer_scale[r] = outer;
      if (threadIdx.x < Blocks) {
        int b = threadIdx.x;
        float xv[16], bmax = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          xv[k] = s_row[b * 16 + k];
          bmax = fmaxf(bmax, fabsf(xv[k]));
        }
        auto six = eval_nvfp4_block16(xv, bmax, enc, dec, outer, 1.f / 6.f);
        auto four = eval_nvfp4_block16(xv, bmax, enc, dec, outer, .25f);
        auto best = (four.error < six.error) ? four : six;
        reinterpret_cast<uint64_t *>(codes)[size_t(r) * Blocks + b] = best.packed;
        size_t j = Activation ? sf_base(start, e, Blocks) + sf_index(r - start, b, Blocks)
                              : size_t(r) * Blocks + b;
        scales[j] = best.s;
      }
      __syncthreads();
    }
  } else {
    static_assert(Width % QThreads == 0);
    for (int r = blockIdx.x; r < n; r += gridDim.x) {
      int e = Activation ? expert_for(r, offs) : 0, start = Activation ? offs[e] : 0;
      float w = Activation ? rw[perm[r]] : 1.f;
      auto row = input + size_t(r) * (Activation ? 2 * Width : Width);
      if (!threadIdx.x)
        outer_scale[r] = 1.f;
#pragma unroll
      for (int i = 0; i < Width / QThreads; ++i) {
        int c = i * QThreads + threadIdx.x;
        float x = float(row[c]);
        if constexpr (Activation)
          x = rounded(swiglu<true>(x, float(row[Width + c])) * w);
        float raw = warp_max(fabsf(x)) * (1.f / E4M3_MAX);
        unsigned exp =
            raw <= 0x1p-127f ? 0u : min(254u, ((__float_as_uint(raw) + 0x007fffffu) & 0x7f800000u) >> 23);
        float inv = exp ? __fdiv_rn(1.f, __uint_as_float(exp << 23)) : 0x1p127f;
        codes[size_t(r) * Width + c] = F8(fmaxf(-E4M3_MAX, fminf(E4M3_MAX, x * inv))).__x;
        if (c % B == 0) {
          size_t j = Activation ? sf_base(start, e, Blocks) + sf_index(r - start, c / B, Blocks)
                                : size_t(r) * Blocks + c / B;
          scales[j] = u8(exp);
        }
      }
    }
  }
}
template <bool Nv>
__global__ void gather_native(int const *offs, int const *perm, u8 const *uq, u8 const *us, float const *uo,
                              u8 *q, u8 *s, float *o) {
  constexpr int bytes = H / (Nv ? 2 : 1), blocks = H / (Nv ? 16 : 32);
  for (int r = blockIdx.x; r < offs[E]; r += gridDim.x) {
    int e = expert_for(r, offs), start = offs[e], token = perm[r] / TOP_K;
    for (int j = threadIdx.x; j < bytes / 16; j += blockDim.x)
      ((uint4 *)q)[size_t(r) * (bytes / 16) + j] = ((uint4 const *)uq)[size_t(token) * (bytes / 16) + j];
    for (int j = threadIdx.x; j < blocks; j += blockDim.x)
      s[sf_base(start, e, blocks) + sf_index(r - start, j, blocks)] = us[size_t(token) * blocks + j];
    if (!threadIdx.x)
      o[r] = uo[token];
  }
}
__global__ void swizzle_raw(u8 const *raw, u8 *out, int rows, int blocks, int padded_rows, int padded_blocks) {
  int e = blockIdx.y;
  // Write padding too. It can share the last TMA scale atom with a live row.
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size_t(padded_rows) * padded_blocks;
       i += size_t(gridDim.x) * blockDim.x) {
    int r = i / padded_blocks, b = i % padded_blocks;
    out[size_t(e) * padded_rows * padded_blocks + sf_index(r, b, blocks)] =
        (r < rows && b < blocks) ? raw[(size_t(e) * rows + r) * blocks + b] : 0;
  }
}
// Double-buffered ascending expert-id combine (288 threads = H/8 exact):
__device__ __forceinline__ void st_cs_u4(uint4 *p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ void st_cs_u2(uint2 *p, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y));
}
__device__ __forceinline__ uint2 pack_fp8x8_hw(float v0, float v1, float v2, float v3,
                                               float v4, float v5, float v6, float v7) {
  uint16_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
  uint16_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3);
  uint16_t p2 = __nv_cvt_float2_to_fp8x2(make_float2(v4, v5), __NV_SATFINITE, __NV_E4M3);
  uint16_t p3 = __nv_cvt_float2_to_fp8x2(make_float2(v6, v7), __NV_SATFINITE, __NV_E4M3);
  return make_uint2(uint32_t(p0) | (uint32_t(p1) << 16),
                    uint32_t(p2) | (uint32_t(p3) << 16));
}

// Zero-sync, zero-SMEM, 4-way parallel LDG.E.128 combine (uniform L1 broadcast of inv[8]/rw[8], streaming .cs store)!
template <bool Weighted>
__global__ void combine(BF const *__restrict__ sorted, int const *__restrict__ inv,
                        float const *__restrict__ weights, BF *__restrict__ out, int t) {
  static_assert(H / 8 == 288);
  const int j = threadIdx.x;
  const uint4 *sp = reinterpret_cast<const uint4 *>(sorted);
  uint4 *op = reinterpret_cast<uint4 *>(out);
  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    const int4 *ip = reinterpret_cast<const int4 *>(inv + size_t(tok) * TOP_K);
    int4 i0 = __ldg(ip), i1 = __ldg(ip + 1);
    float4 w0 = make_float4(1.f, 1.f, 1.f, 1.f), w1 = make_float4(1.f, 1.f, 1.f, 1.f);
    if constexpr (Weighted) {
      const float4 *wp = reinterpret_cast<const float4 *>(weights + size_t(tok) * TOP_K);
      w0 = __ldg(wp);
      w1 = __ldg(wp + 1);
    }
    float v[8] = {};
    auto acc = [&](uint4 vec, float wv) {
      const BF *bp = reinterpret_cast<const BF *>(&vec);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if constexpr (Weighted) v[k] = fmaf(float(bp[k]), wv, v[k]);
        else                    v[k] += float(bp[k]);
      }
    };
    // Batch 0..3: issue up to 4 independent LDG.E.128 loads in parallel (uniform predicate -> 0 wasted loads on -1 slots!)
    uint4 c0 = (i0.x >= 0) ? __ldg(sp + size_t(i0.x) * 288 + j) : make_uint4(0u, 0u, 0u, 0u);
    uint4 c1 = (i0.y >= 0) ? __ldg(sp + size_t(i0.y) * 288 + j) : make_uint4(0u, 0u, 0u, 0u);
    uint4 c2 = (i0.z >= 0) ? __ldg(sp + size_t(i0.z) * 288 + j) : make_uint4(0u, 0u, 0u, 0u);
    uint4 c3 = (i0.w >= 0) ? __ldg(sp + size_t(i0.w) * 288 + j) : make_uint4(0u, 0u, 0u, 0u);
    if (i0.x >= 0) acc(c0, w0.x);
    if (i0.y >= 0) acc(c1, w0.y);
    if (i0.z >= 0) acc(c2, w0.z);
    if (i0.w >= 0) acc(c3, w0.w);
    // Batch 4..7:
    uint4 d0 = (i1.x >= 0) ? __ldg(sp + size_t(i1.x) * 288 + j) : make_uint4(0u, 0u, 0u, 0u);
    uint4 d1 = (i1.y >= 0) ? __ldg(sp + size_t(i1.y) * 288 + j) : make_uint4(0u, 0u, 0u, 0u);
    uint4 d2 = (i1.z >= 0) ? __ldg(sp + size_t(i1.z) * 288 + j) : make_uint4(0u, 0u, 0u, 0u);
    uint4 d3 = (i1.w >= 0) ? __ldg(sp + size_t(i1.w) * 288 + j) : make_uint4(0u, 0u, 0u, 0u);
    if (i1.x >= 0) acc(d0, w1.x);
    if (i1.y >= 0) acc(d1, w1.y);
    if (i1.z >= 0) acc(d2, w1.z);
    if (i1.w >= 0) acc(d3, w1.w);

    uint4 b;
    BF *bp = reinterpret_cast<BF *>(&b);
#pragma unroll
    for (int k = 0; k < 8; ++k) bp[k] = __float2bfloat16_rn(v[k]);
    st_cs_u4(op + size_t(tok) * 288 + j, b);
  }
}
inline bool moe_prof_on() {
  static int v = []() { const char *e = std::getenv("SM100_PROFILE_MOE"); return (e && e[0] == '1') ? 1 : 0; }();
  return v != 0;
}
struct MoeProf {
  bool on = false;
  cudaEvent_t ev[12]{};
  int n = 0;
  MoeProf(bool en, cudaStream_t st) : on(en) {
    if (on) { for (int i = 0; i < 12; ++i) CUDA_CHECK(cudaEventCreate(&ev[i])); CUDA_CHECK(cudaEventRecord(ev[n++], st)); }
  }
  void mark(cudaStream_t st) { if (on && n < 12) CUDA_CHECK(cudaEventRecord(ev[n++], st)); }
  void finish(const char *tag, const char *const *names, cudaStream_t st) {
    if (!on) return;
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::printf("    [MOE_PROF %s]", tag);
    float tot = 0.f;
    for (int i = 0; i + 1 < n; ++i) {
      float ms = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev[i], ev[i + 1]));
      tot += ms; std::printf(" %s=%.3f", names[i], ms);
    }
    std::printf(" | sum=%.3f ms\n", tot);
    for (int i = 0; i < 12; ++i) cudaEventDestroy(ev[i]);
  }
};

template <bool Nv>
void teacher(BF const *x, TeacherExpertBankDev const &b, int t, MoeWorkspace &w, BF *y, cudaStream_t st) {
  constexpr Fmt f = Nv ? Fmt::Nv : Fmt::Mx;
  static std::atomic<int> printed_nv{0}, printed_mx{0};
  bool prof = moe_prof_on() && (t >= 16384) &&
              ((Nv ? printed_nv.fetch_add(1, std::memory_order_relaxed)
                   : printed_mx.fetch_add(1, std::memory_order_relaxed)) == 5);
  MoeProf mp(prof, st);
  int grid = row_grid(t * TOP_K, w);
  constexpr int QT_H = 256;
  constexpr int QT_I = 128; // 4 warps -> 2.25x more CTAs/SM for 72-block NVFP4 & MXFP8!
  native_quant<Nv, false, H, QT_H><<<row_grid(t, w), QT_H, 0, st>>>(
      x, t, nullptr, nullptr, nullptr, w.unique_codes, w.unique_scales, w.unique_outer);
  mp.mark(st);
  gather_native<Nv><<<grid, Threads, 0, st>>>(w.expert_offs, w.perm, w.unique_codes, w.unique_scales,
                                              w.unique_outer, w.t_x_codes, w.t_x_scales, w.t_x_outer);
  mp.mark(st);
  gemm<f, Op::Fwd, 256>(
      w, w.problem_shapes_gu, w.expert_offs, G, H,
      {w.t_x_codes, b.w13_codes, w.gu_tmp_bf16, w.t_x_outer, b.w13_factor, nullptr, w.t_x_scales, b.w13_scales},
      false, st);
  mp.mark(st);
  native_quant<Nv, true, I, QT_I><<<grid, QT_I, 0, st>>>(w.gu_tmp_bf16, t, w.expert_offs, w.perm, w.topk_weights,
                                                         w.t_act_codes, w.t_act_scales, w.t_act_outer);
  mp.mark(st);
  gemm<f, Op::Fwd, 256>(w, w.problem_shapes_dn, w.expert_offs, H, I,
                        {w.t_act_codes, b.w2_codes, w.dn_tmp_bf16, w.t_act_outer, b.w2_factor, nullptr,
                         w.t_act_scales, b.w2_scales},
                        false, st);
  mp.mark(st);
  combine<false><<<row_grid(t, w), 288, 0, st>>>(w.dn_tmp_bf16, w.inv_perm, nullptr, y, t);
  mp.mark(st);
  static const char *const kNames[] = {"q_in", "gather", "gemm_gu", "q_act", "gemm_dn", "comb"};
  mp.finish(Nv ? "tmoe_nv4" : "tmoe_mx8", kNames, st);
  CUDA_CHECK(cudaPeekAtLastError());
}
} // namespace
void swizzle_teacher_weight_scales_sm100(u8 const *raw, u8 *out, int experts, int n, int k, bool nv,
                                         cudaStream_t st) {
  int blk = nv ? NVFP4_BLOCK : MXFP8_BLOCK;
  if (experts < 0 || n < 0 || k < 0 || k % blk)
    throw std::invalid_argument("invalid teacher scale bank dimensions");
  if (!experts || !n || !k)
    return;
  int blocks = k / blk;
  swizzle_raw<<<dim3(std::min(256, n), experts), 256, 0, st>>>(raw, out, n, blocks, (n + 127) & ~127,
                                                               (blocks + 3) & ~3);
  CUDA_CHECK(cudaPeekAtLastError());
}
namespace {
// Branchless 1-register E2M1 decode (0, 0.5, 1, 1.5, 2, 3, 4, 6) -> eliminates 32-way __constant__ bank serialization!
__device__ __forceinline__ float decode_e2m1(uint32_t code) {
  uint32_t mag = (0xC8643210u >> ((code & 7u) << 2)) & 0xFu;
  float v = __uint2float_rn(mag) * 0.5f;
  return (code & 8u) ? -v : v;
}

// Exact OCP MX UE8M0 decoder: sb==0 -> 2^-127 (0x00400000 subnormal), 1..254 -> 2^(sb-127), 255 -> NaN.
__device__ __forceinline__ float decode_ue8m0(u8 sb) {
  if (sb == 0) return __uint_as_float(0x00400000u);
  if (sb == 255) return CUDART_NAN_F;
  return __uint_as_float(uint32_t(sb) << 23);
}

struct alignas(16) FP8x16 { F8 v[16]; };

// SM100 hardware 1-instruction E2M1x2 -> F16x2 -> FP32x2 unpack (4 PTX ops per 8 nibbles!).
__device__ __forceinline__ void decode_e2m1x8_hw(uint32_t packed, float sc, float out[8]) {
  uint32_t h01, h23, h45, h67;
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}\n"
      : "=r"(h01), "=r"(h23), "=r"(h45), "=r"(h67) : "r"(packed));
  float2 f0 = __half22float2(reinterpret_cast<__half2 const &>(h01));
  float2 f1 = __half22float2(reinterpret_cast<__half2 const &>(h23));
  float2 f2 = __half22float2(reinterpret_cast<__half2 const &>(h45));
  float2 f3 = __half22float2(reinterpret_cast<__half2 const &>(h67));
  out[0] = f0.x * sc; out[1] = f0.y * sc;
  out[2] = f1.x * sc; out[3] = f1.y * sc;
  out[4] = f2.x * sc; out[5] = f2.y * sc;
  out[6] = f3.x * sc; out[7] = f3.y * sc;
}

// High-occupancy 2304-CTA (dim3(36, E)) SM100 unpack of NVFP4/MXFP8 teacher bank -> BF16 or per-expert FP8:
// Hardware cvt.rn.f16x2.e2m1x2 + __nv_cvt_float2_to_fp8x2 + 4x/8x coalesced uint32_t scale __shfl_sync!
template <bool Nv, bool ToFp8, int Rows, int Cols>
__global__ void unpack_teacher_matrix(u8 const *__restrict__ codes, u8 const *__restrict__ scales,
                                      float const *__restrict__ factor, float const *__restrict__ fp8_sc,
                                      void *__restrict__ out_ptr) {
  static_assert(Cols % 16 == 0 && Rows % 128 == 0);
  constexpr int Groups = Cols / 16;
  constexpr int RowsPerCta = VecThreads / Groups;
  static_assert(VecThreads % Groups == 0 && Rows % RowsPerCta == 0 && Groups % 8 == 0);
  constexpr int Blk = Nv ? NVFP4_BLOCK : MXFP8_BLOCK;
  constexpr int Blocks = Cols / Blk;
  static_assert(Blocks % 4 == 0);
  const int local_r = threadIdx.x / Groups;
  const int g = threadIdx.x - local_r * Groups;
  const int e = blockIdx.y;
  const int b = Nv ? g : (g >> 1);
  float exp_mul = Nv ? factor[e] : 1.f;
  if constexpr (ToFp8) exp_mul *= (1.f / fp8_sc[e]);
  const u8 *sc_e = scales + size_t(e) * Rows * Blocks;
  const size_t base_e = size_t(e) * Rows * Groups;
  const int r_step = int(gridDim.x) * RowsPerCta;
  for (int r = int(blockIdx.x) * RowsPerCta + local_r; r < Rows; r += r_step) {
    // 4 consecutive blocks (b&~3 .. (b&~3)+3) are contiguous & 4-byte aligned in sf_index -> 1 uint32_t LDG per 4/8 lanes!
    constexpr int ShflMask = Nv ? 3 : 7;
    uint32_t sb4 = 0u;
    if ((threadIdx.x & ShflMask) == 0) {
      sb4 = __ldg(reinterpret_cast<uint32_t const *>(sc_e + sf_index(r, b & ~3, Blocks)));
    }
    sb4 = __shfl_sync(0xffffffffu, sb4, threadIdx.x & ~ShflMask);
    u8 sb = u8((sb4 >> ((b & 3) * 8)) & 0xFFu);
    float sc = Nv ? (float(*reinterpret_cast<F8 const *>(&sb)) * exp_mul)
                  : (decode_ue8m0(sb) * (ToFp8 ? exp_mul : 1.f));
    const size_t dst_g = base_e + size_t(r) * Groups + g;
    float vals[16];
    if constexpr (Nv) {
      uint64_t pkt = __ldg(reinterpret_cast<uint64_t const *>(codes) + dst_g);
      decode_e2m1x8_hw(uint32_t(pkt),       sc, vals);
      decode_e2m1x8_hw(uint32_t(pkt >> 32), sc, vals + 8);
    } else {
      FP8x16 in = reinterpret_cast<FP8x16 const *>(codes)[dst_g];
#pragma unroll
      for (int k = 0; k < 16; ++k) vals[k] = float(in.v[k]) * sc;
    }
    if constexpr (ToFp8) {
      alignas(16) uint16_t pairs[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        pairs[k] = __nv_cvt_float2_to_fp8x2(make_float2(vals[2 * k], vals[2 * k + 1]),
                                            __NV_SATFINITE, __NV_E4M3);
      }
      *reinterpret_cast<uint4 *>(reinterpret_cast<FP8x16 *>(out_ptr) + dst_g) =
          *reinterpret_cast<uint4 const *>(pairs);
    } else {
      uint4 o0, o1;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        ((BF *)&o0)[k] = __float2bfloat16_rn(vals[k]);
        ((BF *)&o1)[k] = __float2bfloat16_rn(vals[k + 8]);
      }
      auto *dst4 = reinterpret_cast<uint4 *>(out_ptr) + dst_g * 2;
      dst4[0] = o0;
      dst4[1] = o1;
    }
  }
}

// Compute exact per-expert FP8 scale (amax / E4M3_MAX) directly from NVFP4/MXFP8 bank ONCE at startup.
template <bool Nv, int Rows, int Cols>
__global__ void compute_teacher_matrix_fp8_scale(u8 const *codes, u8 const *scales, float const *factor,
                                                 float *out_sc) {
  constexpr int Blk = Nv ? NVFP4_BLOCK : MXFP8_BLOCK;
  constexpr int Blocks = Cols / Blk;
  int e = blockIdx.x, tid = threadIdx.x;
  float fac = Nv ? factor[e] : 1.f;
  float mx = 0.f;
  constexpr int Groups = Cols / 16;
  const size_t total = size_t(Rows) * Groups;
  for (size_t idx = tid; idx < total; idx += blockDim.x) {
    int r = int(idx / Groups), g = int(idx % Groups);
    int b = Nv ? g : (g >> 1);
    u8 sb = scales[size_t(e) * Rows * Blocks + sf_index(r, b, Blocks)];
    float sc = Nv ? (float(*reinterpret_cast<F8 const *>(&sb)) * fac)
                  : decode_ue8m0(sb);
    if constexpr (Nv) {
      uint64_t pkt = reinterpret_cast<uint64_t const *>(codes)[(size_t(e) * Rows + r) * Groups + g];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        mx = fmaxf(mx, fabsf(decode_e2m1(uint32_t(pkt >> (k * 4))) * sc));
      }
    } else {
      FP8x16 in = reinterpret_cast<FP8x16 const *>(codes)[(size_t(e) * Rows + r) * Groups + g];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        mx = fmaxf(mx, fabsf(float(in.v[k]) * sc));
      }
    }
  }
  mx = row_max<256>(mx);
  if (tid == 0) out_sc[e] = unit(mx);
}
} // namespace

void unpack_teacher_experts_bf16_sm100(TeacherExpertBankDev const &b, BF *w13_bf16, BF *w2_bf16, cudaStream_t st) {
  constexpr int kUnpackCtasPerExp = 36;
  if (b.is_nvfp4) {
    unpack_teacher_matrix<true, false, G, H><<<dim3(kUnpackCtasPerExp, E), VecThreads, 0, st>>>(
        b.w13_codes, b.w13_scales, b.w13_factor, nullptr, w13_bf16);
    unpack_teacher_matrix<true, false, H, I><<<dim3(kUnpackCtasPerExp, E), VecThreads, 0, st>>>(
        b.w2_codes, b.w2_scales, b.w2_factor, nullptr, w2_bf16);
  } else {
    unpack_teacher_matrix<false, false, G, H><<<dim3(kUnpackCtasPerExp, E), VecThreads, 0, st>>>(
        b.w13_codes, b.w13_scales, nullptr, nullptr, w13_bf16);
    unpack_teacher_matrix<false, false, H, I><<<dim3(kUnpackCtasPerExp, E), VecThreads, 0, st>>>(
        b.w2_codes, b.w2_scales, nullptr, nullptr, w2_bf16);
  }
  CUDA_CHECK(cudaPeekAtLastError());
}

void compute_teacher_fp8_scales_sm100(TeacherExpertBankDev const &b, float *w13_fp8_sc, float *w2_fp8_sc,
                                      cudaStream_t st) {
  if (b.is_nvfp4) {
    compute_teacher_matrix_fp8_scale<true, G, H><<<E, 256, 0, st>>>(
        b.w13_codes, b.w13_scales, b.w13_factor, w13_fp8_sc);
    compute_teacher_matrix_fp8_scale<true, H, I><<<E, 256, 0, st>>>(
        b.w2_codes, b.w2_scales, b.w2_factor, w2_fp8_sc);
  } else {
    compute_teacher_matrix_fp8_scale<false, G, H><<<E, 256, 0, st>>>(
        b.w13_codes, b.w13_scales, nullptr, w13_fp8_sc);
    compute_teacher_matrix_fp8_scale<false, H, I><<<E, 256, 0, st>>>(
        b.w2_codes, b.w2_scales, nullptr, w2_fp8_sc);
  }
  CUDA_CHECK(cudaPeekAtLastError());
}

void unpack_teacher_experts_fp8_sm100(TeacherExpertBankDev const &b, F8 *w13_f8, F8 *w2_f8, cudaStream_t st) {
  constexpr int kUnpackCtasPerExp = 36;
  if (b.is_nvfp4) {
    unpack_teacher_matrix<true, true, G, H><<<dim3(kUnpackCtasPerExp, E), VecThreads, 0, st>>>(
        b.w13_codes, b.w13_scales, b.w13_factor, b.w13_fp8_sc, w13_f8);
    unpack_teacher_matrix<true, true, H, I><<<dim3(kUnpackCtasPerExp, E), VecThreads, 0, st>>>(
        b.w2_codes, b.w2_scales, b.w2_factor, b.w2_fp8_sc, w2_f8);
  } else {
    unpack_teacher_matrix<false, true, G, H><<<dim3(kUnpackCtasPerExp, E), VecThreads, 0, st>>>(
        b.w13_codes, b.w13_scales, nullptr, b.w13_fp8_sc, w13_f8);
    unpack_teacher_matrix<false, true, H, I><<<dim3(kUnpackCtasPerExp, E), VecThreads, 0, st>>>(
        b.w2_codes, b.w2_scales, nullptr, b.w2_fp8_sc, w2_f8);
  }
  CUDA_CHECK(cudaPeekAtLastError());
}

void teacher_moe_native_forward_sm100(BF const *x, TeacherExpertBankDev const &b, int t, MoeWorkspace &w, BF *y,
                                      cudaStream_t st) {
  check_tokens(t, w);
  if (!t)
    return;
  if (b.is_nvfp4)
    teacher<true>(x, b, t, w, y, st);
  else
    teacher<false>(x, b, t, w, y, st);
}
namespace {
struct alignas(16) BF8 { BF v[8]; };
struct alignas(8)  FP8x8 { F8 v[8]; };
struct alignas(8)  BF4 { BF v[4]; };
struct alignas(4)  FP4x8 { F8 v[4]; }; // four FP8 values, NOT an FP4 number

// 288-thread 128-bit unique-token BF16 -> FP8 quantizer (1 LDG.E.128 + 1 STG.E.64 per thread, 0 inner loop!).
__global__ void quant_unique_h2304(BF const *__restrict__ x, int t, F8 *__restrict__ q, float *__restrict__ scale) {
  static_assert(H / 8 == VecThreads);
  int j = threadIdx.x;
  for (int r = blockIdx.x; r < t; r += gridDim.x) {
    BF8 xv = ((BF8 const *)x)[size_t(r) * VecThreads + j];
    float m = 0.f;
#pragma unroll
    for (int l = 0; l < 8; ++l) m = fmaxf(m, fabsf(float(xv.v[l])));
    m = fmaxf(row_max<VecThreads>(m), 1.e-12f);
    float inv = E4M3_MAX / m;
    uint2 out = pack_fp8x8_hw(float(xv.v[0]) * inv, float(xv.v[1]) * inv, float(xv.v[2]) * inv, float(xv.v[3]) * inv,
                              float(xv.v[4]) * inv, float(xv.v[5]) * inv, float(xv.v[6]) * inv, float(xv.v[7]) * inv);
    ((uint2 *)q)[size_t(r) * VecThreads + j] = out;
    if (!j) scale[r] = m * (1.f / E4M3_MAX);
  }
}

// 288-thread 2-rows/CTA FP8 gather (144 threads/row = H/16 -> 0 idle lanes, 1 LDG.128 + 1 STG.128 per thread!).
__global__ void gather_student(int const *offs, int const *perm, F8 const *uq, float const *us, F8 *q,
                               float *s) {
  constexpr int RowVec = H / 16; // 144
  static_assert(RowVec * 2 == VecThreads);
  int half = (threadIdx.x >= RowVec) ? 1 : 0;
  int j = threadIdx.x - half * RowVec;
  int total = offs[E];
  for (int r = blockIdx.x * 2 + half; r < total; r += gridDim.x * 2) {
    int tok = perm[r] / TOP_K;
    uint4 v = __ldg(((uint4 const *)uq) + size_t(tok) * RowVec + j);
    st_cs_u4(((uint4 *)q) + size_t(r) * RowVec + j, v);
    if (!j) s[r] = us[tok];
  }
}

constexpr int BWD_FLAT_BLK = 128; // Contiguous rows/CTA -> 100% skew-free across all 148 SMs!

// 288-thread 2-rows/CTA SwiGLU + FP8 quant + optional gu_save + optional per-expert act_amax (-604 MB/visit bwd!):
// Double-buffered s_am/s_gm halves CTA barriers; contiguous 128-row blocks give <=2 atomicMax per CTA!
template <bool Save>
__global__ void activation_fwd(int const *__restrict__ offs, BF const *__restrict__ gu,
                               F8 *__restrict__ act, float *__restrict__ sa,
                               F8 *__restrict__ save, float *__restrict__ ss,
                               float *__restrict__ act_exp_amax) {
  constexpr int HalfVec = I / 8; // 144 (9 half-warps of 16 threads per row!)
  static_assert(HalfVec * 2 == VecThreads);
  __shared__ int s_offs[E + 1];
  __shared__ float s_am[2][18];
  __shared__ float s_gm[2][18];
  if (threadIdx.x <= E) s_offs[threadIdx.x] = offs[threadIdx.x];
  __syncthreads();
  const int total = s_offs[E];
  const int r_start = int(blockIdx.x) * BWD_FLAT_BLK;
  if (r_start >= total) return;
  const int r_end = min(r_start + BWD_FLAT_BLK, total);
  const int half = (threadIdx.x >= HalfVec) ? 1 : 0;
  const int j = threadIdx.x - half * HalfVec;
  const int hw = threadIdx.x >> 4;    // 0..17
  const int hlane = threadIdx.x & 15; // 0..15
  const int hw_base = half * 9;

  int cur_e = 0;
  float thr_ea = 0.f;
  if constexpr (Save) {
    if (act_exp_amax && !j && (r_start + half < r_end)) cur_e = expert_for(r_start + half, s_offs);
  }
  auto flush_ea = [&](int exp_id) {
    if (thr_ea > 0.f) atomicMax((unsigned *)act_exp_amax + exp_id, __float_as_uint(thr_ea));
    thr_ea = 0.f;
  };
  int buf = 0;
  for (int r0 = r_start; r0 < r_end; r0 += 2) {
    int r = r0 + half;
    bool active = (r < r_end);
    BF8 g{}, u{};
    float av[8] = {};
    float am = 0.f, gm = 0.f;
    if (active) {
      auto base = ((BF8 const *)gu) + size_t(r) * (2 * HalfVec);
      g = base[j];
      u = base[j + HalfVec];
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        float gg = float(g.v[l]), uu = float(u.v[l]);
        av[l] = rounded(swiglu<true>(gg, uu));
        am = fmaxf(am, fabsf(av[l]));
        if constexpr (Save)
          gm = fmaxf(gm, fmaxf(fabsf(gg), fabsf(uu)));
      }
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
      if constexpr (Save)
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, off));
    }
    if (hlane == 0) {
      s_am[buf][hw] = am;
      if constexpr (Save) s_gm[buf][hw] = gm;
    }
    __syncthreads();
    float am_tot = 0.f, gm_tot = 0.f;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      am_tot = fmaxf(am_tot, s_am[buf][hw_base + k]);
      if constexpr (Save) gm_tot = fmaxf(gm_tot, s_gm[buf][hw_base + k]);
    }
    if (active) {
      am_tot = fmaxf(am_tot, 1.e-12f);
      float ai = E4M3_MAX / am_tot, gi = 1.f, g_sc = 0.f;
      if constexpr (Save) {
        gm_tot = fmaxf(gm_tot, 1.e-12f);
        gi = E4M3_MAX / gm_tot;
        g_sc = gm_tot * (1.f / E4M3_MAX);
        if (!j) ss[r] = g_sc;
        if (act_exp_amax && !j) {
          while (cur_e + 1 < E && r >= s_offs[cur_e + 1]) {
            flush_ea(cur_e);
            ++cur_e;
          }
          thr_ea = fmaxf(thr_ea, am_tot);
        }
      }
      if (!j) sa[r] = am_tot * (1.f / E4M3_MAX);
      uint2 a_u2 = pack_fp8x8_hw(av[0] * ai, av[1] * ai, av[2] * ai, av[3] * ai,
                                 av[4] * ai, av[5] * ai, av[6] * ai, av[7] * ai);
      ((uint2 *)act)[size_t(r) * HalfVec + j] = a_u2;
      if constexpr (Save) {
        uint2 gq_u2 = pack_fp8x8_hw(float(g.v[0]) * gi, float(g.v[1]) * gi, float(g.v[2]) * gi, float(g.v[3]) * gi,
                                    float(g.v[4]) * gi, float(g.v[5]) * gi, float(g.v[6]) * gi, float(g.v[7]) * gi);
        uint2 uq_u2 = pack_fp8x8_hw(float(u.v[0]) * gi, float(u.v[1]) * gi, float(u.v[2]) * gi, float(u.v[3]) * gi,
                                    float(u.v[4]) * gi, float(u.v[5]) * gi, float(u.v[6]) * gi, float(u.v[7]) * gi);
        auto *s_u2 = reinterpret_cast<uint2 *>(save) + size_t(r) * (2 * HalfVec);
        st_cs_u2(s_u2 + j, gq_u2);
        st_cs_u2(s_u2 + j + HalfVec, uq_u2);
      }
    }
    buf ^= 1;
  }
  if constexpr (Save) {
    if (act_exp_amax && !j && (r_start + half < r_end)) flush_ea(cur_e);
  }
}
__global__ void save_perm(int const *offs, int const *perm, int *dst) {
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < offs[E]; r += gridDim.x * blockDim.x)
    dst[r] = perm[r];
}
template <class T> void save_buf(T *dst, T const *src, size_t count, cudaStream_t stream) {
  if (dst != src && count)
    CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyDeviceToDevice, stream));
}
void require_saved(StudentMoeSaved const &s) {
  if (!s.perm || !s.inv_perm || !s.offs || !s.rw || !s.gu_save_sc || !s.gu_save_f8)
    throw std::invalid_argument("unallocated StudentMoeSaved");
}
// For dW the routed row is the *K axis*. Per-row scales must not be pulled
// outside a K reduction. Measure per-expert scales first (in HBM, no host max),
// then encode directly at those scales. dX uses exactly the same encoded dY/dGU.
template <int NT = Threads> __device__ void record_amax(float *factors, int e, float m) {
  m = unit(row_max<NT>(m));
  if (!threadIdx.x)
    atomicMax((unsigned *)factors + e, __float_as_uint(m));
}
// BF8 and FP8x8 declared above for both forward & backward vectorized MoE glue.
// Fast 288-thread 128-bit unique-token amax scan (1 LDG.128 each for x & dy, 0 inner loop!).
// Uses exact monotonicity of symmetric BF16 rounding: max_l |bf16(dy_l * rw)| == bf16(max_l |dy_l| * rw).
__global__ void measure_unique_amax(BF const *dy, BF const *x, int t, float *dy_amax, float *x_amax) {
  static_assert(H / 8 == VecThreads);
  int j = threadIdx.x;
  for (int tok = blockIdx.x; tok < t; tok += gridDim.x) {
    size_t p = size_t(tok) * VecThreads + j;
    BF8 xv = ((BF8 const *)x)[p], yv = ((BF8 const *)dy)[p];
    float mx = 0.f, my = 0.f;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      mx = fmaxf(mx, fabsf(float(xv.v[l])));
      my = fmaxf(my, fabsf(float(yv.v[l])));
    }
    mx = row_max<VecThreads>(mx);
    my = row_max<VecThreads>(my);
    if (!j) {
      x_amax[tok] = mx;
      dy_amax[tok] = my;
    }
  }
}
// Expert-chunked reduction (dim3(Chunks, E)): also seeds factors[2*E+e] when act_exp_amax is saved!
__global__ void reduce_expert_amax(int const *offs, int const *perm, float const *weights,
                                   float const *dy_amax, float const *x_amax, float const *act_exp_amax,
                                   float *factors) {
  int e = blockIdx.y;
  if (act_exp_amax && blockIdx.x == 0 && threadIdx.x == 0) {
    // 1.125x headroom covers FP8 gu_save rounding (real Inkling-2-Mini worst ratio 1.0072 -> 0 clipped) w/ 0 extra MUFU!
    factors[2 * E + e] = unit(act_exp_amax[e] * 1.125f);
  }
  int start = offs[e], end = offs[e + 1];
  if (start + int(blockIdx.x) * int(blockDim.x) >= end) return;
  float my = 0.f, mx = 0.f;
  int stride = gridDim.x * blockDim.x;
  for (int r = start + blockIdx.x * blockDim.x + threadIdx.x; r < end; r += stride) {
    int slot = perm[r], tok = slot / TOP_K;
    my = fmaxf(my, rounded(dy_amax[tok] * weights[slot]));
    mx = fmaxf(mx, x_amax[tok]);
  }
  my = unit(row_max<256>(my));
  mx = unit(row_max<256>(mx));
  if (!threadIdx.x) {
    atomicMax((unsigned *)factors + e, __float_as_uint(my));
    atomicMax((unsigned *)(factors + E) + e, __float_as_uint(mx));
  }
}

// Split flat skew-free 128-row gather+quant (halves L2 working set vs paired 302 MB, hardware FP8x2 + .cs streaming store!)
template <bool Weighted>
__global__ void gather_quant_bwd_one_flat(
    int const *__restrict__ offs, int const *__restrict__ perm, float const *__restrict__ weights,
    BF const *__restrict__ src, float const *__restrict__ fac, F8 *__restrict__ dst) {
  static_assert(H / 8 == VecThreads);
  __shared__ int s_offs[E + 1];
  __shared__ float s_inv[E];
  int j = threadIdx.x;
  if (j <= E) s_offs[j] = offs[j];
  if (j < E) {
    float f = fac[j];
    s_inv[j] = (f > 0.f) ? (1.f / f) : 1.f;
  }
  __syncthreads();
  int total = s_offs[E];
  int r_start = int(blockIdx.x) * BWD_FLAT_BLK;
  if (r_start >= total) return;
  int r_end = min(r_start + BWD_FLAT_BLK, total);
  int e = expert_for(r_start, s_offs);
  float inv = s_inv[e];
  int e_end = s_offs[e + 1];
  const uint4 *src_u4 = reinterpret_cast<const uint4 *>(src);
  uint2 *dst_u2 = reinterpret_cast<uint2 *>(dst);
  for (int r = r_start; r < r_end; ++r) {
    while (r >= e_end && e + 1 < E) {
      ++e;
      e_end = s_offs[e + 1];
      inv = s_inv[e];
    }
    int slot = perm[r], tok = slot / TOP_K;
    uint4 raw = __ldg(src_u4 + size_t(tok) * VecThreads + j);
    const BF *v = reinterpret_cast<const BF *>(&raw);
    uint2 q;
    if constexpr (Weighted) {
      float rw = weights[slot];
      q = pack_fp8x8_hw(rounded(float(v[0]) * rw) * inv, rounded(float(v[1]) * rw) * inv,
                        rounded(float(v[2]) * rw) * inv, rounded(float(v[3]) * rw) * inv,
                        rounded(float(v[4]) * rw) * inv, rounded(float(v[5]) * rw) * inv,
                        rounded(float(v[6]) * rw) * inv, rounded(float(v[7]) * rw) * inv);
    } else {
      q = pack_fp8x8_hw(float(v[0]) * inv, float(v[1]) * inv, float(v[2]) * inv, float(v[3]) * inv,
                        float(v[4]) * inv, float(v[5]) * inv, float(v[6]) * inv, float(v[7]) * inv);
    }
    st_cs_u2(dst_u2 + size_t(r) * VecThreads + j, q);
  }
}

// Flat skew-free 128-row-block 1-pass SwiGLU backward:
// When DirectActFp8=true, writes act_sorted_f8 DIRECTLY in FP8 using pre-saved act_expert_amax
// (eliminates 604 MB/visit = 464 GB/step of act_bf16 round-trip!) and computes exact dgu expert amax!
template <bool DirectActFp8>
__global__ void dual_bwd_flat(
    int const *__restrict__ offs, F8 const *__restrict__ saved, float const *__restrict__ sc,
    BF const *__restrict__ da, float *__restrict__ factors,
    void *__restrict__ act_out, BF *__restrict__ dgu_bf16) {
  constexpr int HalfVec = I / 8; // 144
  static_assert(HalfVec * 2 == VecThreads);
  constexpr float inv_g = 1.f / MLP_GATE_SOFTCAP;
  constexpr float inv_u = 1.f / MLP_UP_SOFTCAP;
  __shared__ int s_offs[E + 1];
  __shared__ float s_inv_a[E];
  if (threadIdx.x <= E) s_offs[threadIdx.x] = offs[threadIdx.x];
  if constexpr (DirectActFp8) {
    if (threadIdx.x < E) {
      float fa = factors[2 * E + threadIdx.x];
      s_inv_a[threadIdx.x] = (fa > 0.f) ? (1.f / fa) : 1.f;
    }
  }
  __syncthreads();
  int total = s_offs[E];
  int r_start = int(blockIdx.x) * BWD_FLAT_BLK;
  if (r_start >= total) return;
  int r_end = min(r_start + BWD_FLAT_BLK, total);
  int half = (threadIdx.x >= HalfVec) ? 1 : 0;
  int j = threadIdx.x - half * HalfVec;

  // Fast path: 94%+ of CTAs lie strictly inside a single expert (zero per-row boundary flush!).
  int e0 = expert_for(r_start, s_offs);
  bool single_exp = (r_end <= s_offs[e0 + 1]);
  if (single_exp) {
    float ai = DirectActFp8 ? s_inv_a[e0] : 1.f;
    float ma = 0.f, md = 0.f;
    for (int r = r_start + half; r < r_end; r += 2) {
      float s = sc[r];
      size_t p = size_t(r) * (2 * HalfVec) + j;
      FP8x8 gv = ((FP8x8 const *)saved)[p], uv = ((FP8x8 const *)saved)[p + HalfVec];
      BF8 upstream = ((BF8 const *)da)[size_t(r) * HalfVec + j];
      BF8 gb, ub;
      if constexpr (DirectActFp8) {
        float av[8];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          float g = float(gv.v[l]) * s, u = float(uv.v[l]) * s, d = float(upstream.v[l]);
          float tg = htanh(g * inv_g), tu = htanh(u * inv_u), sg = fast_sigmoid(g);
          float a = MLP_GATE_SOFTCAP * tg, b = MLP_UP_SOFTCAP * tu, ags = a * sg;
          av[l] = rounded(ags * b) * ai;
          BF dg_b = __float2bfloat16_rn(d * b * ((1.f - tg * tg) * sg + ags * (1.f - sg)));
          BF du_b = __float2bfloat16_rn(d * ags * (1.f - tu * tu));
          gb.v[l] = dg_b;
          ub.v[l] = du_b;
          md = fmaxf(md, fmaxf(fabsf(float(dg_b)), fabsf(float(du_b))));
        }
        st_cs_u2(((uint2 *)act_out) + size_t(r) * HalfVec + j,
                 pack_fp8x8_hw(av[0], av[1], av[2], av[3], av[4], av[5], av[6], av[7]));
      } else {
        BF8 ab;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          float g = float(gv.v[l]) * s, u = float(uv.v[l]) * s, d = float(upstream.v[l]);
          float tg = htanh(g * inv_g), tu = htanh(u * inv_u), sg = fast_sigmoid(g);
          float a = MLP_GATE_SOFTCAP * tg, b = MLP_UP_SOFTCAP * tu, ags = a * sg;
          BF av_b = __float2bfloat16_rn(ags * b);
          BF dg_b = __float2bfloat16_rn(d * b * ((1.f - tg * tg) * sg + ags * (1.f - sg)));
          BF du_b = __float2bfloat16_rn(d * ags * (1.f - tu * tu));
          ab.v[l] = av_b;
          gb.v[l] = dg_b;
          ub.v[l] = du_b;
          ma = fmaxf(ma, fabsf(float(av_b)));
          md = fmaxf(md, fmaxf(fabsf(float(dg_b)), fabsf(float(du_b))));
        }
        ((BF8 *)act_out)[size_t(r) * HalfVec + j] = ab;
      }
      ((BF8 *)dgu_bf16)[p] = gb;
      ((BF8 *)dgu_bf16)[p + HalfVec] = ub;
    }
    if constexpr (!DirectActFp8) record_amax<VecThreads>(factors + 2 * E, e0, ma);
    record_amax<VecThreads>(factors + 3 * E, e0, md);
  } else {
    // Boundary CTA (~6% of CTAs): segment by expert so each expert gets exact CTA reduction!
    int seg_start = r_start;
    int e = e0;
    while (seg_start < r_end) {
      while (e + 1 < E && seg_start >= s_offs[e + 1]) ++e;
      int seg_end = min(r_end, s_offs[e + 1]);
      float ai = DirectActFp8 ? s_inv_a[e] : 1.f;
      float ma = 0.f, md = 0.f;
      for (int r = seg_start + half; r < seg_end; r += 2) {
        float s = sc[r];
        size_t p = size_t(r) * (2 * HalfVec) + j;
        FP8x8 gv = ((FP8x8 const *)saved)[p], uv = ((FP8x8 const *)saved)[p + HalfVec];
        BF8 upstream = ((BF8 const *)da)[size_t(r) * HalfVec + j];
        BF8 gb, ub;
        if constexpr (DirectActFp8) {
          float av[8];
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            float g = float(gv.v[l]) * s, u = float(uv.v[l]) * s, d = float(upstream.v[l]);
            float tg = htanh(g * inv_g), tu = htanh(u * inv_u), sg = fast_sigmoid(g);
            float a = MLP_GATE_SOFTCAP * tg, b = MLP_UP_SOFTCAP * tu, ags = a * sg;
            av[l] = rounded(ags * b) * ai;
            BF dg_b = __float2bfloat16_rn(d * b * ((1.f - tg * tg) * sg + ags * (1.f - sg)));
            BF du_b = __float2bfloat16_rn(d * ags * (1.f - tu * tu));
            gb.v[l] = dg_b;
            ub.v[l] = du_b;
            md = fmaxf(md, fmaxf(fabsf(float(dg_b)), fabsf(float(du_b))));
          }
          st_cs_u2(((uint2 *)act_out) + size_t(r) * HalfVec + j,
                   pack_fp8x8_hw(av[0], av[1], av[2], av[3], av[4], av[5], av[6], av[7]));
        } else {
          BF8 ab;
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            float g = float(gv.v[l]) * s, u = float(uv.v[l]) * s, d = float(upstream.v[l]);
            float tg = htanh(g * inv_g), tu = htanh(u * inv_u), sg = fast_sigmoid(g);
            float a = MLP_GATE_SOFTCAP * tg, b = MLP_UP_SOFTCAP * tu, ags = a * sg;
            BF av_b = __float2bfloat16_rn(ags * b);
            BF dg_b = __float2bfloat16_rn(d * b * ((1.f - tg * tg) * sg + ags * (1.f - sg)));
            BF du_b = __float2bfloat16_rn(d * ags * (1.f - tu * tu));
            ab.v[l] = av_b;
            gb.v[l] = dg_b;
            ub.v[l] = du_b;
            ma = fmaxf(ma, fabsf(float(av_b)));
            md = fmaxf(md, fmaxf(fabsf(float(dg_b)), fabsf(float(du_b))));
          }
          ((BF8 *)act_out)[size_t(r) * HalfVec + j] = ab;
        }
        ((BF8 *)dgu_bf16)[p] = gb;
        ((BF8 *)dgu_bf16)[p + HalfVec] = ub;
      }
      if constexpr (!DirectActFp8) record_amax<VecThreads>(factors + 2 * E, e, ma);
      record_amax<VecThreads>(factors + 3 * E, e, md);
      seg_start = seg_end;
    }
  }
}

// Flat skew-free 0-MUFU vectorized BF16 -> FP8 cast (When CastAct=false, casts ONLY dGU -> 33% less HBM!).
template <bool CastAct>
__global__ void cast_act_dgu_fp8_flat(
    int const *__restrict__ offs, BF const *__restrict__ act_bf16, BF const *__restrict__ dgu_bf16,
    float const *__restrict__ factors, F8 *__restrict__ act_f8, F8 *__restrict__ dgu_f8) {
  constexpr int HalfVec = I / 8; // 144
  static_assert(HalfVec * 2 == VecThreads);
  __shared__ int s_offs[E + 1];
  __shared__ float s_inv_a[E];
  __shared__ float s_inv_d[E];
  if (threadIdx.x <= E) s_offs[threadIdx.x] = offs[threadIdx.x];
  if (threadIdx.x < E) {
    if constexpr (CastAct) {
      float fa = factors[2 * E + threadIdx.x];
      s_inv_a[threadIdx.x] = (fa > 0.f) ? (1.f / fa) : 1.f;
    }
    float fd = factors[3 * E + threadIdx.x];
    s_inv_d[threadIdx.x] = (fd > 0.f) ? (1.f / fd) : 1.f;
  }
  __syncthreads();
  int total = s_offs[E];
  int r_start = int(blockIdx.x) * BWD_FLAT_BLK;
  if (r_start >= total) return;
  int r_end = min(r_start + BWD_FLAT_BLK, total);
  int half = (threadIdx.x >= HalfVec) ? 1 : 0;
  int j = threadIdx.x - half * HalfVec;
  int e = expert_for(r_start + half, s_offs);
  int e_end = s_offs[e + 1];
  float ai = CastAct ? s_inv_a[e] : 1.f;
  float di = s_inv_d[e];
  for (int r = r_start + half; r < r_end; r += 2) {
    while (r >= e_end && e + 1 < E) {
      ++e;
      e_end = s_offs[e + 1];
      if constexpr (CastAct) ai = s_inv_a[e];
      di = s_inv_d[e];
    }
    size_t p = size_t(r) * (2 * HalfVec) + j;
    BF8 gb = ((BF8 const *)dgu_bf16)[p];
    BF8 ub = ((BF8 const *)dgu_bf16)[p + HalfVec];
    uint2 gq = pack_fp8x8_hw(float(gb.v[0]) * di, float(gb.v[1]) * di, float(gb.v[2]) * di, float(gb.v[3]) * di,
                             float(gb.v[4]) * di, float(gb.v[5]) * di, float(gb.v[6]) * di, float(gb.v[7]) * di);
    uint2 uq = pack_fp8x8_hw(float(ub.v[0]) * di, float(ub.v[1]) * di, float(ub.v[2]) * di, float(ub.v[3]) * di,
                             float(ub.v[4]) * di, float(ub.v[5]) * di, float(ub.v[6]) * di, float(ub.v[7]) * di);
    st_cs_u2(((uint2 *)dgu_f8) + p, gq);
    st_cs_u2(((uint2 *)dgu_f8) + p + HalfVec, uq);
    if constexpr (CastAct) {
      BF8 ab = ((BF8 const *)act_bf16)[size_t(r) * HalfVec + j];
      uint2 aq = pack_fp8x8_hw(float(ab.v[0]) * ai, float(ab.v[1]) * ai, float(ab.v[2]) * ai, float(ab.v[3]) * ai,
                               float(ab.v[4]) * ai, float(ab.v[5]) * ai, float(ab.v[6]) * ai, float(ab.v[7]) * ai);
      st_cs_u2(((uint2 *)act_f8) + size_t(r) * HalfVec + j, aq);
    }
  }
}
// Empty groups have zero output tiles even for dW. Overwrite mode must still
// clear their bank; accumulation mode must leave every bit of that expert alone.
__global__ void clear_empty(int const *offs, BF *w13, BF *w2) {
  int e = blockIdx.y;
  if (offs[e] != offs[e + 1])
    return;
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < G * H / 8; j += gridDim.x * blockDim.x) {
    ((uint4 *)w13)[size_t(e) * (G * H / 8) + j] = {};
    if (j < H * I / 8)
      ((uint4 *)w2)[size_t(e) * (H * I / 8) + j] = {};
  }
}
} // namespace
namespace {
__global__ void gather_bf16_rows_eval(int const *offs, int const *perm, BF const *x, BF *sorted_x) {
  for (int r = blockIdx.x; r < offs[E]; r += gridDim.x) {
    int tok = perm[r] / TOP_K;
    for (int j = threadIdx.x; j < H / 8; j += blockDim.x)
      ((uint4 *)sorted_x)[size_t(r) * (H / 8) + j] = ((uint4 const *)x)[size_t(tok) * (H / 8) + j];
  }
}

__global__ void swiglu_bf16_eval(int const *offs, BF const *gu, BF *act_bf16) {
  int c = threadIdx.x;
  for (int r = blockIdx.x; r < offs[E]; r += gridDim.x) {
    auto base = ((BF4 const *)gu) + size_t(r) * 2 * Vectors;
    auto out  = ((BF4 *)act_bf16) + size_t(r) * Vectors;
    BF4 g = base[c];
    BF4 u = base[c + Vectors];
    BF4 a;
#pragma unroll
    for (int l = 0; l < 4; ++l)
      a.v[l] = __float2bfloat16_rn(swiglu<false>(float(g.v[l]), float(u.v[l])));
    out[c] = a;
  }
}
} // namespace

void student_moe_bf16_eval_forward_sm100(
    BF const *x, BF const *w13_bf16, BF const *w2_bf16, int t, MoeWorkspace &w,
    void *lt_handle_ptr, void *lt_ws, size_t lt_ws_bytes, BF *y, cudaStream_t st) {
  check_tokens(t, w);
  if (!t) return;
  int h_offs[E + 1] = {};
  CUDA_CHECK(cudaMemcpyAsync(h_offs, w.expert_offs, (E + 1) * sizeof(int), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  int total_rows = h_offs[E];
  if (total_rows == 0) {
    CUDA_CHECK(cudaMemsetAsync(y, 0, size_t(t) * H * sizeof(BF), st));
    return;
  }
  int grid = row_grid(total_rows, w);
  auto lt = *reinterpret_cast<cublasLtHandle_t *>(lt_handle_ptr);
  // Reuse workspace scratch: dn_tmp_bf16 holds gathered x -> then BF16 act; gu_tmp_bf16 holds GU -> then down out.
  gather_bf16_rows_eval<<<grid, Threads, 0, st>>>(w.expert_offs, w.perm, x, w.dn_tmp_bf16);
  for (int e = 0; e < E; ++e) {
    int m = h_offs[e + 1] - h_offs[e];
    if (m <= 0) continue;
    cublaslt_bf16_gemm(
        lt, lt_ws, lt_ws_bytes,
        w.dn_tmp_bf16 + size_t(h_offs[e]) * H,
        w13_bf16 + size_t(e) * G * H,
        w.gu_tmp_bf16 + size_t(h_offs[e]) * G,
        m, G, H, 1.0f, 0.0f, st);
  }
  swiglu_bf16_eval<<<grid, VecThreads, 0, st>>>(w.expert_offs, w.gu_tmp_bf16, w.dn_tmp_bf16);
  for (int e = 0; e < E; ++e) {
    int m = h_offs[e + 1] - h_offs[e];
    if (m <= 0) continue;
    cublaslt_bf16_gemm(
        lt, lt_ws, lt_ws_bytes,
        w.dn_tmp_bf16 + size_t(h_offs[e]) * I,
        w2_bf16 + size_t(e) * H * I,
        w.gu_tmp_bf16 + size_t(h_offs[e]) * H,
        m, H, I, 1.0f, 0.0f, st);
  }
  combine<true><<<row_grid(t, w), 288, 0, st>>>(w.gu_tmp_bf16, w.inv_perm, w.topk_weights, y, t);
  CUDA_CHECK(cudaPeekAtLastError());
}

void quant_unique_bf16_to_fp8_sm100(BF const *x, int t, F8 *q_out, float *sc_out,
                                    MoeWorkspace &w, cudaStream_t st) {
  if (t <= 0) return;
  quant_unique_h2304<<<row_grid(t, w), VecThreads, 0, st>>>(x, t, q_out, sc_out);
  CUDA_CHECK(cudaPeekAtLastError());
}

void student_moe_fp8_forward_sm100(BF const *x, StudentExpertBankDev const &b, int t, MoeWorkspace &w,
                                   StudentMoeSaved *s, BF *y, cudaStream_t st,
                                   F8 const *x_prequant_f8, float const *x_prequant_sc) {
  check_tokens(t, w);
  if (s) {
    require_saved(*s);
    save_buf(s->offs, w.expert_offs, E + 1, st);
  }
  if (!t)
    return;
  static std::atomic<int> printed_sf{0};
  bool prof = moe_prof_on() && (t >= 16384) && (printed_sf.fetch_add(1, std::memory_order_relaxed) == 5);
  MoeProf mp(prof, st);
  int grid = row_grid(t * TOP_K, w);
  F8 const *uq = x_prequant_f8;
  float const *usc = x_prequant_sc;
  if (!uq || !usc) {
    auto uq_mut = (F8 *)w.unique_codes;
    quant_unique_h2304<<<row_grid(t, w), VecThreads, 0, st>>>(x, t, uq_mut, w.unique_outer);
    uq = uq_mut;
    usc = w.unique_outer;
  }
  mp.mark(st);
  gather_student<<<grid, VecThreads, 0, st>>>(w.expert_offs, w.perm, uq, usc, w.x_sorted_f8, w.x_sorted_sc);
  mp.mark(st);
  gemm<Fmt::Fp8, Op::Fwd, 256>(w, w.problem_shapes_gu, w.expert_offs, G, H,
                               {w.x_sorted_f8, b.w13_f8, w.gu_tmp_bf16, w.x_sorted_sc, b.w13_sc}, false, st);
  mp.mark(st);
  int flat_blks = std::max(1, (t * TOP_K + BWD_FLAT_BLK - 1) / BWD_FLAT_BLK);
  if (s) {
    if (s->act_expert_amax)
      CUDA_CHECK(cudaMemsetAsync(s->act_expert_amax, 0, E * sizeof(float), st));
    activation_fwd<true><<<flat_blks, VecThreads, 0, st>>>(
        w.expert_offs, w.gu_tmp_bf16, w.act_sorted_f8, w.act_sorted_sc,
        s->gu_save_f8, s->gu_save_sc, s->act_expert_amax);
    if (s->perm != w.perm)
      save_perm<<<grid, Threads, 0, st>>>(w.expert_offs, w.perm, s->perm);
    save_buf(s->inv_perm, w.inv_perm, t * TOP_K, st);
    save_buf(s->rw, w.topk_weights, t * TOP_K, st);
  } else {
    activation_fwd<false><<<flat_blks, VecThreads, 0, st>>>(
        w.expert_offs, w.gu_tmp_bf16, w.act_sorted_f8, w.act_sorted_sc,
        nullptr, nullptr, nullptr);
  }
  mp.mark(st);
  gemm<Fmt::Fp8, Op::Fwd, 256>(w, w.problem_shapes_dn, w.expert_offs, H, I,
                               {w.act_sorted_f8, b.w2_f8, w.dn_tmp_bf16, w.act_sorted_sc, b.w2_sc}, false, st);
  mp.mark(st);
  combine<true><<<row_grid(t, w), 288, 0, st>>>(w.dn_tmp_bf16, w.inv_perm, w.topk_weights, y, t);
  mp.mark(st);
  static const char *const kNames[] = {"q_in", "gather", "gemm_gu", "act_sv", "gemm_dn", "comb"};
  mp.finish("smoe_fwd", kNames, st);
  CUDA_CHECK(cudaPeekAtLastError());
}

void student_moe_fp8_backward_sm100(BF const *dy, BF const *x, StudentExpertBankDev const &b,
                                    StudentMoeSaved const &s, int t, bool accum, MoeWorkspace &w, BF *dx,
                                    cudaStream_t st, cudaEvent_t dx_ready_ev) {
  check_tokens(t, w);
  require_saved(s);
  if (!accum)
    clear_empty<<<dim3(64, E), Threads, 0, st>>>(s.offs, b.dw13, b.dw2);
  if (!t) {
    if (dx_ready_ev) CUDA_CHECK(cudaEventRecord(dx_ready_ev, st));
    CUDA_CHECK(cudaPeekAtLastError());
    return;
  }
  auto fs = w.expert_scales;
  // dY8 and dGU8 share disjoint halves of dn_tmp_bf16; when s.act_expert_amax != nullptr,
  // act_sorted_f8 is written directly in FP8 inside dual_bwd_flat (-604 MB/visit!).
  static std::atomic<int> printed_sb{0};
  bool prof = moe_prof_on() && (t >= 16384) && (printed_sb.fetch_add(1, std::memory_order_relaxed) == 5);
  MoeProf mp(prof, st);
  auto dy8 = (F8 *)w.dn_tmp_bf16;
  const int flat_blks = std::max(1, (t * TOP_K + BWD_FLAT_BLK - 1) / BWD_FLAT_BLK);
  CUDA_CHECK(cudaMemsetAsync(fs, 0, 4 * E * sizeof(float), st));
  measure_unique_amax<<<row_grid(t, w), VecThreads, 0, st>>>(dy, x, t, w.unique_outer, w.x_sorted_sc);
  // Measure exact per-expert dY/X scales; when act_expert_amax is pre-measured on quantized (gq, uq),
  // write act_sorted_f8 directly inside dual_bwd_flat<true> (-755 MB/visit HBM, 0% clipping!).
  reduce_expert_amax<<<dim3(4, E), 256, 0, st>>>(
      s.offs, s.perm, s.rw, w.unique_outer, w.x_sorted_sc, s.act_expert_amax, fs);
  mp.mark(st);
  gather_quant_bwd_one_flat<true><<<flat_blks, VecThreads, 0, st>>>(
      s.offs, s.perm, s.rw, dy, fs, dy8);
  gather_quant_bwd_one_flat<false><<<flat_blks, VecThreads, 0, st>>>(
      s.offs, s.perm, nullptr, x, fs + E, w.x_sorted_f8);
  mp.mark(st);
  gemm<Fmt::Fp8, Op::Dx, 128>(w, w.problem_shapes_dx_dn, s.offs, H, I,
                              {dy8, b.w2_f8, w.gu_tmp_bf16, nullptr, fs, b.w2_sc}, false, st);
  mp.mark(st);
  if (s.act_expert_amax) {
    dual_bwd_flat<true><<<flat_blks, VecThreads, 0, st>>>(
        s.offs, s.gu_save_f8, s.gu_save_sc, w.gu_tmp_bf16, fs, w.act_sorted_f8, w.dgu_bf16);
    mp.mark(st);
    cast_act_dgu_fp8_flat<false><<<flat_blks, VecThreads, 0, st>>>(
        s.offs, nullptr, w.dgu_bf16, fs, nullptr, w.dgu_f8);
  } else {
    BF *act_bf16 = w.gu_tmp_bf16 + size_t(w.max_routed) * I;
    dual_bwd_flat<false><<<flat_blks, VecThreads, 0, st>>>(
        s.offs, s.gu_save_f8, s.gu_save_sc, w.gu_tmp_bf16, fs, act_bf16, w.dgu_bf16);
    mp.mark(st);
    cast_act_dgu_fp8_flat<true><<<flat_blks, VecThreads, 0, st>>>(
        s.offs, act_bf16, w.dgu_bf16, fs, w.act_sorted_f8, w.dgu_f8);
  }
  mp.mark(st);
  // Emit dx_gu + combine(dX) BEFORE dw_dn + dw_gu so caller can overlap ep_reduce_scatter on comm_stream!
  gemm<Fmt::Fp8, Op::Dx, 256>(w, w.problem_shapes_dx_gu, s.offs, G, H,
                              {w.dgu_f8, b.w13_f8, w.gu_tmp_bf16, nullptr, fs + 3 * E, b.w13_sc}, false, st);
  mp.mark(st);
  combine<false><<<row_grid(t, w), 288, 0, st>>>(w.gu_tmp_bf16, s.inv_perm, nullptr, dx, t);
  if (dx_ready_ev) CUDA_CHECK(cudaEventRecord(dx_ready_ev, st));
  mp.mark(st);
  gemm<Fmt::Fp8, Op::Dw, 128>(w, w.problem_shapes_dw_dn, s.offs, H, I,
                              {dy8, w.act_sorted_f8, b.dw2, nullptr, fs, fs + 2 * E}, accum, st);
  mp.mark(st);
  gemm<Fmt::Fp8, Op::Dw, 256>(w, w.problem_shapes_dw_gu, s.offs, G, H,
                              {w.dgu_f8, w.x_sorted_f8, b.dw13, nullptr, fs + 3 * E, fs + E}, accum, st);
  mp.mark(st);
  static const char *const kNames[] = {"amax", "cb_q", "dx_dn", "dual_1p", "cast_f8", "dx_gu", "comb", "dw_dn", "dw_gu"};
  mp.finish("smoe_bwd", kNames, st);
  CUDA_CHECK(cudaPeekAtLastError());
}

namespace {
template <Fmt F, Op O, int TileN = 256> size_t scratch_bytes(MoeWorkspace const &w) {
  using Gemm = typename GroupGemm<F, O, TileN>::Gemm;
  typename Gemm::Arguments a{};
  a.mode = cg::GemmUniversalMode::kGrouped;
  a.problem_shape = {E, (PS *)w.problem_shapes_gu, nullptr};
  a.hw_info.sm_count = w.sm_count;
  a.hw_info.device_id = w.device_id;
  return Gemm::get_workspace_size(a);
}
} // namespace
void init_moe_workspace(DeviceArena &arena, MoeWorkspace &w, int t) {
  if (t <= 0 || t > (INT_MAX - SCATTER_CHUNK - 128 * (E + 2)) / TOP_K)
    throw std::invalid_argument("invalid max_tokens_all");
  w.max_tokens_all = t;
  w.max_routed = t * TOP_K;
  size_t m = w.max_routed;
  w.max_chunks = int((m + SCATTER_CHUNK - 1) / SCATTER_CHUNK);
  w.device_id = arena.device_id;
  CUDA_CHECK(cudaSetDevice(w.device_id));
  CUDA_CHECK(cudaDeviceGetAttribute(&w.sm_count, cudaDevAttrMultiProcessorCount, w.device_id));
  w.lt = std::make_shared<MoeRouterLt>(t);
  w.router_logits = arena.alloc<float>(size_t(t) * NUM_EXPERTS, "router logits");
  w.topk_idx = arena.alloc<int>(m, "router top8");
  w.topk_weights = arena.alloc<float>(m, "router weights");
  w.expert_counts = arena.alloc<int>(E, "expert counts");
  w.expert_offs = arena.alloc<int>(E + 1, "expert offsets");
  w.chunk_offs = arena.alloc<int>(size_t(w.max_chunks) * E, "router chunk offsets");
  w.keys_in = arena.alloc<u8>(m, "router keys");
  w.perm = arena.alloc<int>(m, "router perm");
  w.inv_perm = arena.alloc<int>(m, "router inverse");
  for (auto slot : {&w.problem_shapes_gu, &w.problem_shapes_dn, &w.problem_shapes_dx_dn,
                    &w.problem_shapes_dx_gu, &w.problem_shapes_dw_dn, &w.problem_shapes_dw_gu})
    *slot = arena.alloc<PS>(E, "group problems");
  for (auto slot : {&w.ptr_a, &w.ptr_b, &w.ptr_c, &w.ptr_d, &w.ptr_sfa, &w.ptr_sfb})
    *slot = arena.alloc<void *>(E, "group pointers");
  for (auto slot : {&w.stride_a, &w.stride_b, &w.stride_c, &w.stride_d})
    *slot = arena.alloc<u8>(E * 16, "group strides");
  for (auto slot : {&w.layout_sfa, &w.layout_sfb})
    *slot = arena.alloc<u8>(E * 64, "group SF layouts");
  w.alpha_ptrs = arena.alloc<float const *>(E, "group alpha pointers");
  w.row_scale_ptrs = arena.alloc<float const *>(E, "group row-scale pointers");
  w.expert_alpha_buf = arena.alloc<float>(E, "group alpha");
  w.expert_scales = arena.alloc<float>(4 * E, "backward scales");
  w.x_sorted_f8 = arena.alloc<F8>(m * H, "routed x");
  w.x_sorted_sc = arena.alloc<float>(m, "routed x scales");
  w.gu_tmp_bf16 = arena.alloc<BF>(m * G, "gate/up or dAct/dX");
  w.dn_tmp_bf16 = arena.alloc<BF>(m * H, "down output or dY+dGU");
  w.dgu_bf16 = arena.alloc<BF>(m * G, "1-pass dual_bwd dGU bf16");
  static_assert(G == H);
  w.dgu_f8 = (F8 *)w.dn_tmp_bf16 + m * H;
  w.act_sorted_f8 = arena.alloc<F8>(m * I, "routed activation");
  w.act_sorted_sc = arena.alloc<float>(m, "routed activation scales");
  w.t_x_codes = (u8 *)w.x_sorted_f8;
  w.t_x_outer = w.x_sorted_sc;
  w.t_act_codes = (u8 *)w.act_sorted_f8;
  w.t_act_outer = w.act_sorted_sc;
  w.unique_codes = arena.alloc<u8>(size_t(t) * H, "unique token codes");
  w.unique_scales = arena.alloc<u8>(size_t(t) * (H / NVFP4_BLOCK), "unique token scales");
  w.unique_outer = arena.alloc<float>(t, "unique token outer");
  size_t padded_rows = align_up(m, 128) + 128 * E;
  w.t_x_scales = arena.alloc<u8>(padded_rows * align_up(H / NVFP4_BLOCK, 4), "swizzled input scales");
  w.t_act_scales = arena.alloc<u8>(padded_rows * align_up(I / NVFP4_BLOCK, 4), "swizzled activation scales");
  w.gemm_workspace_bytes = std::max({scratch_bytes<Fmt::Fp8, Op::Fwd, 256>(w),
                                     scratch_bytes<Fmt::Fp8, Op::Dx, 128>(w), scratch_bytes<Fmt::Fp8, Op::Dx, 256>(w),
                                     scratch_bytes<Fmt::Fp8, Op::Dw, 128>(w), scratch_bytes<Fmt::Fp8, Op::Dw, 256>(w),
                                     scratch_bytes<Fmt::Nv, Op::Fwd, 256>(w), scratch_bytes<Fmt::Mx, Op::Fwd, 256>(w)});
  w.gemm_workspace = arena.alloc<u8>(w.gemm_workspace_bytes, "CUTLASS grouped TMA descriptors");
}
} // namespace sm100
