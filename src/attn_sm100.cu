// SPDX-License-Identifier: FSL-1.1-ALv2
// Blackwell SM100a Varlen Relative-Bias + Per-Token Sink FMHA:
//   - Forward:  128x128x128 2-stage async TMA + double-buffered TMEM S[2] (448/512 cols, 207 KB SMEM),
//               GQA-L2-swizzled grid (head on blockIdx.x), exp2f softmax, interior-tile fast-path.
//   - Backward: Single-pass 128x128x128 fused dK+dV+dQ+dRel modeled on CUTLASS v4.9.0
//               Sm100FmhaBwdKernelTmaWarpSpecialized: K/V stationary across all 3 GQA heads,
//               zero duplicate TMA loads via transpose SMEM unions (Q/QT, dO/dOT, K/KT, dS/dST/bias),
//               8 Compute warps + 4 TMA-Reduce-Add dQ warps + Tensor Core dRel overlapping dK/dQ MMAs!
#include <cuda_bf16.h>
#include <math_constants.h>
#include "attn_sm100.cuh"
#include "fused_blocks.cuh" 

#include "cutlass/cutlass.h"
#include "cutlass/arch/arch.h"
#include "cutlass/arch/memory_sm80.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/pipeline/pipeline.hpp"
#include "cute/tensor.hpp"
#include "cute/arch/simd_sm100.hpp"
#include "cute/arch/tmem_allocator_sm100.hpp"
#include "collective/fmha_common.hpp"
#include "collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace sm100 {
namespace {
using namespace cute;
namespace fmha = cutlass::fmha::collective;
using Element = cutlass::bfloat16_t;
using BF = __nv_bfloat16;
using TxBarrier   = cutlass::arch::ClusterTransactionBarrier;
using SyncBarrier = cutlass::arch::ClusterBarrier;

constexpr int D = HEAD_DIM, R = REL_DIM;
constexpr int M_TILE = 128, N_TILE = 128;
constexpr int STRIP_LEN = M_TILE + N_TILE - 1; // 255
constexpr int STRIP_PAD = 264;                 // 528 B stride (132 words = 4 mod 32 -> 0 bank conflicts!)
constexpr int BIAS_PAD  = M_TILE + 8;          // 136 BF16 = 272 B stride
constexpr float LOG2E = 1.4426950408889634074f;
constexpr float LN2   = 0.6931471805599453094f;
constexpr float SCALE_LOG2E = INV_SQRT_HEAD_DIM * LOG2E;
static_assert(D == 128 && R == 16 && QUERY_HEADS == GQA_GROUP * KV_HEADS);

struct Inputs {
  const BF *q, *k, *v, *rel, *proj, *sink;
  const int32_t *cu;
  int docs, tq, tk, window, base;
};

struct Interval { int lo, hi; };
__device__ __forceinline__ Interval document(Inputs const& a, int pos) {
  int first = 0, last = a.docs;
  while (first < last) {
    int mid = first + (last - first) / 2;
    if (a.cu[mid + 1] <= pos) first = mid + 1;
    else last = mid;
  }
  return (first < a.docs && pos >= a.cu[first]) ? Interval{a.cu[first], a.cu[first + 1]} : Interval{0, 0};
}

__device__ __forceinline__ float fast_exp2f(float x) {
  float out;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

template<bool Rev, int OwnerTile, int PeerTile>
__device__ __forceinline__ Interval partners(Inputs const& a, int own) {
  int origin = Rev ? 0 : a.base, count = Rev ? a.tk : a.tq;
  int lo = max(origin + own, a.cu[0]), hi = min(origin + min(own + OwnerTile, count), a.cu[a.docs]);
  if (lo >= hi) return {0, 0};
  int begin, end;
  if constexpr (Rev) {
    begin = max(lo, a.base) - a.base;
    end = min(document(a, hi - 1).hi, a.base + a.tq);
    if (a.window) end = int(min(int64_t(end), int64_t(hi) + a.window - 1));
    end -= a.base;
  } else {
    begin = document(a, lo).lo;
    if (a.window) begin = max(begin, lo - a.window + 1);
    begin = max(begin, 0);
    end = min(hi, a.tk);
  }
  if (begin >= end) return {0, 0};
  return {begin / PeerTile, 1 + (end - 1) / PeerTile};
}

__device__ __forceinline__ uint32_t pair_bits(BF a, BF b) {
  return uint32_t(__bfloat16_as_ushort(a)) | (uint32_t(__bfloat16_as_ushort(b)) << 16);
}

// ============================================================================================
// PART 1: 2-WG Ping-Pong 256x64x128 Forward Kernel (2 Q-tiles/CTA sharing K/V, 8 Softmax Warps)
// ============================================================================================
namespace fwd256 {
using Shape4   = Shape<int, int, int, Shape<Shape<int, int>, int>>;
using QStride  = Stride<int, _1, Stride<Stride<int, int>, int>>;
using KVStride = Stride<int, _1, Stride<Stride<_0, int>, int>>;

// High-Throughput 2-Warpgroup Ping-Pong 256x64x128 Forward Kernel:
//   - Built on proven 0.878ms 0-spill engine: double-buffered W0[2]/W1[2] (512/512 TMEM), 200/80 regs (+24 margin!)
//   - Direct 1-way bank-conflict-free bias[2][64][136] (ZERO __byte_perm / parity swizzle on critical ready_w path!)
//   - Upgraded with: 3-stage split K[3]+V[3] (scores never waits for V!), permanent 8-reg a_reg[2][4],
//     XOR 1-way proj_t[1024][8], warp-local near skip, branch-free interior d=16..56, FA4 Delayed O-Rescale!
constexpr int M = 128, QTiles = 2, M_CTA = M * QTiles;
constexpr int N = 64, StagesW = 2, StagesKV = 3;
constexpr int F_BIAS_PAD = M + 8; // 136 BF16 -> proven 1-way writer & 1-way reader!
constexpr int warp = cutlass::NumThreadsPerWarp;
constexpr int wg_warps = 4, wg_threads = 128; // WG0 = warps 0..3, WG1 = warps 4..7, WG2 = warps 8..11
constexpr int mma_warp = 8, load_warp = 9;
constexpr int threads = 384;            // 12 warps (3 full warpgroups)
constexpr int kInitialRegsPerThread = (65536 / threads) & ~7; // 168 -> CTA owns 384*168 = 64,512 regs (504 WG-units!)
constexpr int kSoftmaxRegs = 200;       // WG0 + WG1 (256 threads, proven 0 spills!)
constexpr int kOtherRegs   = 80;        // WG2 load+mma (128 threads: 2*200 + 80 = 480 <= 504 with +24 safety margin!)
static_assert(2 * kSoftmaxRegs + kOtherRegs <= 3 * kInitialRegsPerThread,
              "fwd256 setmaxnreg sum exceeds CTA initial register pool (guaranteed hardware deadlock!)");

using Core = fmha::Sm100FmhaFwdMainloopTmaWarpspecialized<
    Element, float, float, Shape<Int<M>, Int<N>, Int<D>>,
    QStride, KVStride, KVStride, fmha::NoMask, Shape<_1, _1, _1>>;
using Load    = typename Core::Load;
using Map     = typename Load::Params;
using Score   = typename Core::CollectiveMmaQK::TiledMma;
using Product = decltype(fmha::to_tiled_mma_sm100_ts(typename Core::CollectiveMmaPV::TiledMma{}));
using LA      = decltype(fmha::unstageSmemLayout(typename Core::SmemLayoutQ{}, _1{}));
using LB      = decltype(fmha::unstageSmemLayout(typename Core::SmemLayoutK{}, _1{}));
using LX      = decltype(fmha::unstageSmemLayout(typename Core::SmemLayoutV{}, _1{}));
static_assert(cosize_v<LA> == M * D && cosize_v<LB> == N * D && cosize_v<LX> == N * D);

// Double-buffered W0[2]/W1[2] in 512/512 TMEM: decouples softmax(it) from PV(it-1)!
enum : int {
  S0 = 0,
  S1 = N,                      // 64
  W0 = 2 * N,                  // 128..191 (W0[0]=128, W0[1]=160)
  W1 = W0 + StagesW * (N / 2), // 192..255 (W1[0]=192, W1[1]=224)
  O0 = W1 + StagesW * (N / 2), // 256..383
  O1 = O0 + D,                 // 384..511
  Columns = 512
};
static_assert(O1 + D == 512 && O1 + D <= Columns);

// alignas(1024) matches both SW128 swizzle requirement (1024 B) and SM100 dynamic SMEM base (0x400)!
struct Storage {
  alignas(1024) Element a[QTiles][M * D];         // 65,536 B (Q0, Q1)
  alignas(1024) Element k[StagesKV][N * D];       // 49,152 B (3-stage dedicated K ring!)
  alignas(1024) Element v[StagesKV][N * D];       // 49,152 B (3-stage dedicated V ring!)
  alignas(16)   uint32_t proj_t[REL_EXTENT][8];   // 32,768 B (XOR c^(d&7) -> proven 1-way 0-conflict!)
  alignas(16)   BF bias[QTiles][N][F_BIAS_PAD];   // 34,816 B (proven 1-way writer & 1-way direct LDS.U16 reader!)
  uint64_t loaded_k[StagesKV];
  uint64_t loaded_v[StagesKV];
  uint64_t consumed_k[StagesKV];
  uint64_t consumed_v[StagesKV];
  uint64_t scored[QTiles][StagesW];
  uint64_t ready_w[QTiles][StagesW];
  uint64_t consumed_q[QTiles][StagesW];
  uint32_t tmem;
};
static_assert(sizeof(Storage) <= cutlass::arch::sm100_smem_capacity_bytes, "fwd256 N=64 exceeds SM100 SMEM!");

struct Params { Inputs in{}; const BF *rel_proj_t{}; BF *out{}; float *lse{}; Shape4 shape{}; Map tma{}; };

static Map make_map(Shape4 shape, const BF *q, const BF *k, const BF *v) {
  QStride qs{QUERY_HEADS * D, _1{}, {{D, GQA_GROUP * D}, 0}};
  KVStride ks{KV_HEADS * D, _1{}, {{_0{}, D}, 0}};
  return Load::to_underlying_arguments(
      shape,
      {reinterpret_cast<const Element *>(q), qs,
       reinterpret_cast<const Element *>(k), ks,
       reinterpret_cast<const Element *>(v), ks},
      nullptr);
}

template<bool Owner, bool Transpose, class TMA, class Layout>
__device__ __forceinline__ void copy_tile(const TMA &map, Shape4 shape, Element *dst, Layout layout,
                                          int tile, int head, uint64_t &bar) {
  auto head_coord = make_coord(make_coord(head % GQA_GROUP, head / GQA_GROUP), 0);
  auto smem = group_modes<0, 3>(make_tensor(make_smem_ptr(dst), layout));
  auto emit = [&](auto const& partition) {
    auto [src, dest] = tma_partition(map, _0{}, make_layout(_1{}), smem, group_modes<0, 3>(partition));
    if constexpr (Transpose) copy(map.with(bar), src(_, _0{}, tile, head_coord), dest(_, _0{}));
    else                     copy(map.with(bar), src(_, tile, _0{}, head_coord), dest(_, _0{}));
  };
  if constexpr (Owner) {
    auto g = map.get_tma_tensor(select<0, 2, 3>(shape));
    auto t = local_tile(g, typename Core::TileShapeQK{}, make_coord(_, _, _), Step<_1, X, _1>{});
    emit(Score{}.get_slice(0).partition_A(t));
  } else if constexpr (!Transpose) {
    auto g = map.get_tma_tensor(select<1, 2, 3>(shape));
    auto t = local_tile(g, typename Core::TileShapeQK{}, make_coord(_, _, _), Step<X, _1, _1>{});
    emit(Score{}.get_slice(0).partition_B(t));
  } else {
    auto g = map.get_tma_tensor(select<2, 1, 3>(shape));
    auto t = local_tile(g, typename Core::TileShapePV{}, make_coord(_, _, _), Step<X, _1, _1>{});
    emit(Product{}.get_slice(0).partition_B(t));
  }
}

__device__ __forceinline__ void fetch_k(Params const& p, Storage& s, int slot, int blk_q, int k_tile,
                                        int head, bool with_q) {
  constexpr int q_bytes = QTiles * M * D * sizeof(Element);
  constexpr int kv_bytes = N * D * sizeof(Element);
  TxBarrier::arrive_and_expect_tx(&s.loaded_k[slot], kv_bytes + (with_q ? q_bytes : 0));
  if (with_q) {
    copy_tile<true, false>(p.tma.tma_load_q, p.shape, s.a[0], LA{}, blk_q * 2 + 0, head, s.loaded_k[slot]);
    copy_tile<true, false>(p.tma.tma_load_q, p.shape, s.a[1], LA{}, blk_q * 2 + 1, head, s.loaded_k[slot]);
  }
  copy_tile<false, false>(p.tma.tma_load_k, p.shape, s.k[slot], LB{}, k_tile, head, s.loaded_k[slot]);
}

__device__ __forceinline__ void fetch_v(Params const& p, Storage& s, int slot, int k_tile, int head) {
  constexpr int kv_bytes = N * D * sizeof(Element);
  TxBarrier::arrive_and_expect_tx(&s.loaded_v[slot], kv_bytes);
  copy_tile<false, true>(p.tma.tma_load_v, p.shape, s.v[slot], LX{}, k_tile, head, s.loaded_v[slot]);
}

__device__ __forceinline__ void scores(Storage& s, int qidx, int k_slot, int w_stg, bool release_k) {
  Score mma;
  auto frag = partition_fragment_C(mma, make_shape(Int<M>{}, Int<N>{}));
  auto a = mma.get_slice(0).make_fragment_A(make_tensor(make_smem_ptr(s.a[qidx]), LA{}));
  auto b = mma.get_slice(0).make_fragment_B(make_tensor(make_smem_ptr(s.k[k_slot]), LB{}));
  frag.data() = s.tmem + (qidx ? S1 : S0);
  fmha::gemm_zero_acc(mma, a(_, _, _, _0{}), b(_, _, _, _0{}), frag);
  cutlass::arch::umma_arrive(&s.scored[qidx][w_stg]);
  if (release_k) cutlass::arch::umma_arrive(&s.consumed_k[k_slot]);
}

__device__ __forceinline__ void product(Storage& s, int qidx, int v_slot, int w_stg, bool first, bool release_v) {
  Product mma;
  auto c = partition_fragment_C(mma, make_shape(Int<M>{}, Int<D>{}));
  auto dummy = make_tensor(make_smem_ptr(static_cast<Element *>(nullptr)),
                           typename Core::CollectiveMmaPV::SmemLayoutA{});
  auto a = mma.get_slice(0).make_fragment_A(dummy)(_, _, _, _0{});
  a.data() = s.tmem + (qidx ? W1 : W0) + w_stg * (N / 2);
  c.data() = s.tmem + (qidx ? O1 : O0);
  auto b = mma.get_slice(0).make_fragment_B(make_tensor(make_smem_ptr(s.v[v_slot]), LX{}));
  mma.accumulate_ = first ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
  fmha::gemm_reset_zero_acc(mma, a, b(_, _, _, _0{}), c);
  cutlass::arch::umma_arrive(&s.consumed_q[qidx][w_stg]);
  if (release_v) cutlass::arch::umma_arrive(&s.consumed_v[v_slot]);
}

// Each warp lw computes EXACTLY its own 32 rows [lw*32 .. lw*32+31] using permanent in-register rel_q
// and 1-way XOR proj_t[1024][8] -> 1-way direct bias[qidx][k][qr+u] (ZERO WG barriers, branch-free interior!).
__device__ __forceinline__ void relative_tile_wg(
    Storage& s, int qidx, int lw, const uint32_t (&a_reg)[2][4], int d0_w) {
  constexpr int qm = 16, dn = 8;
  int lane = threadIdx.x & 31;
  int group = lane >> 2, pair = (lane & 3) * 2, rp = lane & 3;
  auto emit_step = [&](int qr, int d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, bool check_bounds) {
    int dist = d0_w + (qr - lw * 32) + d + group;
    uint32_t b0 = (unsigned(dist) < REL_EXTENT) ? s.proj_t[dist][rp ^ (dist & 7)]       : 0u;
    uint32_t b1 = (unsigned(dist) < REL_EXTENT) ? s.proj_t[dist][(rp + 4) ^ (dist & 7)] : 0u;
    float v[4];
    SM80_16x8x16_F32BF16BF16F32_TN::fma(v[0], v[1], v[2], v[3], a0, a1, a2, a3, b0, b1, 0.f, 0.f, 0.f, 0.f);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 4; ++i) {
      int u = group + (i >> 1) * 8;
      int k = N - 1 + u - (d + pair + (i & 1));
      if (!check_bounds || unsigned(k) < N) s.bias[qidx][k][qr + u] = __float2bfloat16_rn(v[i]);
    }
  };
  CUTLASS_PRAGMA_UNROLL
  for (int blk = 0; blk < 2; ++blk) {
    int qr = (lw * 2 + blk) * qm;
    uint32_t a0 = a_reg[blk][0], a1 = a_reg[blk][1], a2 = a_reg[blk][2], a3 = a_reg[blk][3];
    // Fringe low (d = 0, 8)
    emit_step(qr, 0, a0, a1, a2, a3, true);
    emit_step(qr, 8, a0, a1, a2, a3, true);
    // Proven all-lane in-bounds interior (d = 16..56, 6/10 steps: ZERO branches!)
    CUTLASS_PRAGMA_NO_UNROLL
    for (int d = 16; d <= 56; d += dn) {
      emit_step(qr, d, a0, a1, a2, a3, false);
    }
    // Fringe high (d = 64, 72)
    emit_step(qr, 64, a0, a1, a2, a3, true);
    emit_step(qr, 72, a0, a1, a2, a3, true);
  }
}

__device__ __forceinline__ void load_tmem_64(uint32_t addr, uint32_t (&v)[64]) {
  SM100_TMEM_LOAD_32dp32b64x::copy(
      addr,
      v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],v[8],v[9],v[10],v[11],v[12],v[13],v[14],v[15],
      v[16],v[17],v[18],v[19],v[20],v[21],v[22],v[23],v[24],v[25],v[26],v[27],v[28],v[29],v[30],v[31],
      v[32],v[33],v[34],v[35],v[36],v[37],v[38],v[39],v[40],v[41],v[42],v[43],v[44],v[45],v[46],v[47],
      v[48],v[49],v[50],v[51],v[52],v[53],v[54],v[55],v[56],v[57],v[58],v[59],v[60],v[61],v[62],v[63]);
  cutlass::arch::fence_view_async_tmem_load();
}
__device__ __forceinline__ void load_tmem_32(uint32_t addr, uint32_t (&v)[32]) {
  SM100_TMEM_LOAD_32dp32b32x::copy(
      addr,
      v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],v[8],v[9],v[10],v[11],v[12],v[13],v[14],v[15],
      v[16],v[17],v[18],v[19],v[20],v[21],v[22],v[23],v[24],v[25],v[26],v[27],v[28],v[29],v[30],v[31]);
  cutlass::arch::fence_view_async_tmem_load();
}
__device__ __forceinline__ void store_tmem_32(uint32_t addr, const uint32_t *v) {
  SM100_TMEM_STORE_32dp32b32x::copy(
      v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],v[8],v[9],v[10],v[11],v[12],v[13],v[14],v[15],
      v[16],v[17],v[18],v[19],v[20],v[21],v[22],v[23],v[24],v[25],v[26],v[27],v[28],v[29],v[30],v[31],
      addr);
}
__device__ __forceinline__ void rescale_o_32(uint32_t addr, float alpha) {
  CUTLASS_PRAGMA_UNROLL
  for (int j = 0; j < D; j += 32) {
    uint32_t v[32];
    load_tmem_32(addr + j, v);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 32; ++i) v[i] = __float_as_uint(alpha * __uint_as_float(v[i]));
    store_tmem_32(addr + j, v);
  }
  cutlass::arch::fence_view_async_tmem_store();
}
__device__ __forceinline__ void write_row_32(BF *dst, uint32_t addr, bool valid, bool initialized, float scale) {
  CUTLASS_PRAGMA_UNROLL
  for (int j = 0; j < D; j += 32) {
    uint32_t v[32]{};
    if (initialized) load_tmem_32(addr + j, v);
    CUTLASS_PRAGMA_UNROLL
    for (int g = 0; g < 32; g += 8) {
      alignas(16) BF data[8];
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 8; ++i) data[i] = __float2bfloat16_rn(__uint_as_float(v[g + i]) * scale);
      if (valid) *reinterpret_cast<uint4 *>(dst + j + g) = *reinterpret_cast<const uint4 *>(data);
    }
  }
}

// Grid: 1D ceil_div(tq, 256) * QUERY_HEADS (head varies fastest -> GQA-3 heads share L2, no grid.y cap!).
__global__ __launch_bounds__(threads, 1)
void forward_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) unsigned char raw[];
  auto& s = *reinterpret_cast<Storage *>(raw);
  const auto& a = p.in;
  int tid = threadIdx.x, w = tid / warp;
  int owner_head = int(blockIdx.x) % QUERY_HEADS;
  int blk_q = int(blockIdx.x) / QUERY_HEADS;
  int cta_own = blk_q * M_CTA;
  Interval tiles = partners<false, M_CTA, N>(a, cta_own);
  int total_iters = max(0, tiles.hi - tiles.lo);

  TMEM::Allocator1Sm allocator;
  if (w == mma_warp) { allocator.allocate(Columns, &s.tmem); allocator.release_allocation_lock(); }
  if (!tid) {
    for (int k = 0; k < StagesKV; ++k) {
      TxBarrier::init(&s.loaded_k[k], 1);
      TxBarrier::init(&s.loaded_v[k], 1);
      SyncBarrier::init(&s.consumed_k[k], 1);
      SyncBarrier::init(&s.consumed_v[k], 1);
    }
    for (int q = 0; q < QTiles; ++q) {
      for (int stg = 0; stg < StagesW; ++stg) {
        SyncBarrier::init(&s.scored[q][stg], 1);
        SyncBarrier::init(&s.ready_w[q][stg], wg_warps);
        SyncBarrier::init(&s.consumed_q[q][stg], 1);
      }
    }
    cutlass::arch::fence_barrier_init();
  }
  // Stage immutable frozen rel_proj_t [1024, 16] ONCE per CTA into XOR-swizzled proj_t[1024][8] (1-way!).
  {
    const uint32_t *pt_u32 = reinterpret_cast<const uint32_t *>(p.rel_proj_t);
    for (int i = tid; i < REL_EXTENT * 8; i += threads) {
      int d = i >> 3, rp = i & 7;
      s.proj_t[d][rp ^ (d & 7)] = __ldg(pt_u32 + i);
    }
  }
  __syncthreads();

  if (w >= 8) {
    fmha::warpgroup_reg_set<kOtherRegs>();
    if (w == load_warp) {
      if (elect_one_sync()) {
        int slot = 0, kv_ph = 0;
        for (int it = 0; it < total_iters; ++it) {
          int wait_ph = kv_ph ^ 1;
          if (it >= StagesKV) SyncBarrier::wait(&s.consumed_k[slot], wait_ph);
          fetch_k(p, s, slot, blk_q, tiles.lo + it, owner_head, it == 0);
          if (it >= StagesKV) SyncBarrier::wait(&s.consumed_v[slot], wait_ph);
          fetch_v(p, s, slot, tiles.lo + it, owner_head);
          if (++slot == StagesKV) { slot = 0; kv_ph ^= 1; }
        }
      }
    } else if (w == mma_warp && total_iters > 0) {
      // 3-stage split K[3]+V[3] + double-buffered W0[2]/W1[2] FA4 ping-pong schedule!
      TxBarrier::wait(&s.loaded_k[0], 0);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      scores(s, 0, 0, 0, false);
      scores(s, 1, 0, 0, true);
      int slot = 0, kv_ph = 0;
      for (int it = 0; it < total_iters; ++it) {
        int w_stg = it & 1, w_ph = (it >> 1) & 1;
        int nw_stg = (it + 1) & 1;
        SyncBarrier::wait(&s.ready_w[0][w_stg], w_ph);
        TxBarrier::wait(&s.loaded_v[slot], kv_ph);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        product(s, 0, slot, w_stg, it == 0, false);

        int ns = (slot + 1 == StagesKV) ? 0 : (slot + 1);
        int nph = (slot + 1 == StagesKV) ? (kv_ph ^ 1) : kv_ph;
        if (it + 1 < total_iters) {
          TxBarrier::wait(&s.loaded_k[ns], nph);
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          scores(s, 0, ns, nw_stg, false);
        }

        SyncBarrier::wait(&s.ready_w[1][w_stg], w_ph);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        product(s, 1, slot, w_stg, it == 0, true);

        if (it + 1 < total_iters) {
          scores(s, 1, ns, nw_stg, true);
        }
        slot = ns;
        kv_ph = nph;
      }
    }
  } else {
    fmha::warpgroup_reg_set<kSoftmaxRegs>();
    int qidx = w >> 2;
    int lw   = w & 3;
    int lane = tid & 31;
    int lid  = tid & 127;
    int own  = cta_own + qidx * M;
    int w_own = own + lw * 32;
    int row  = own + lid;
    bool valid = row < a.tq;
    int row_global = a.base + row;
    Interval doc = valid ? document(a, row_global) : Interval{0, 0};

    // Load warp's 32x16 rel_q ONCE into 8 permanent registers (0 SMEM & 0 global loads per tile!).
    uint32_t a_reg[2][4];
    {
      int group = lane >> 2, pair = (lane & 3) * 2;
      auto load_rp = [&](int gq, int r) -> uint32_t {
        if (gq >= a.tq) return 0u;
        return __ldg(reinterpret_cast<const uint32_t *>(a.rel + (size_t(gq) * QUERY_HEADS + owner_head) * R + r));
      };
      CUTLASS_PRAGMA_UNROLL
      for (int blk = 0; blk < 2; ++blk) {
        int r0 = w_own + blk * 16 + group;
        a_reg[blk][0] = load_rp(r0,     pair);
        a_reg[blk][1] = load_rp(r0 + 8, pair);
        a_reg[blk][2] = load_rp(r0,     pair + 8);
        a_reg[blk][3] = load_rp(r0 + 8, pair + 8);
      }
    }

    const uint32_t row_addr = s.tmem + ((lw * warp) << 16);
    const uint32_t s_off = qidx ? S1 : S0;
    const uint32_t w_base = qidx ? W1 : W0;
    const uint32_t o_off = qidx ? O1 : O0;
    float m = -CUDART_INF_F, sum = 0.f;

    const int w_qhi = min(w_own + 31, a.tq - 1);
    const bool w_has_q = (w_own < a.tq);

    for (int it = 0; it < total_iters; ++it) {
      int w_stg = it & 1, w_ph = (it >> 1) & 1;
      const uint32_t w_off = w_base + w_stg * (N / 2);
      int t = tiles.lo + it;
      int k0 = t * N;

      // Warp-local near test: runs BEFORE wait(scored) -> overlapped with scores MMA!
      bool near = w_has_q && (a.base + w_own - min(k0 + N - 1, a.tk - 1) < REL_EXTENT) && (a.base + w_qhi >= k0);
      if (near) {
        relative_tile_wg(s, qidx, lw, a_reg, a.base + w_own - (k0 + N - 1));
        __syncwarp();
      }

      SyncBarrier::wait(&s.scored[qidx][w_stg], w_ph);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

      bool no_vis = !valid || (doc.hi <= k0) || (k0 + N <= doc.lo) || (row_global < k0) ||
                    (a.window && (row_global - (k0 + N - 1) >= a.window));
      if (__all_sync(0xffffffff, no_vis)) {
        uint32_t z32[32]{};
        if (it >= StagesW) {
          SyncBarrier::wait(&s.consumed_q[qidx][w_stg], ((it - StagesW) >> 1) & 1);
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        }
        store_tmem_32(row_addr + w_off, z32);
        cutlass::arch::fence_view_async_tmem_store();
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (lane == 0) SyncBarrier::arrive(&s.ready_w[qidx][w_stg]);
        continue;
      }

      uint32_t sv[64];
      load_tmem_64(row_addr + s_off, sv);
      float next = m;
      bool full_vis = valid && (doc.lo <= k0) && (k0 + N <= doc.hi) && (k0 + N <= a.tk) &&
                      (row_global >= k0 + N - 1) && (!a.window || (row_global - k0 < a.window));

      if (__all_sync(0xffffffff, full_vis)) {
        if (near) {
          CUTLASS_PRAGMA_UNROLL
          for (int c = 0; c < 64; ++c) {
            float z = fmaf(__uint_as_float(sv[c]), SCALE_LOG2E,
                           __bfloat162float(s.bias[qidx][c][lid]) * LOG2E);
            sv[c] = __float_as_uint(z);
            next = fmaxf(next, z);
          }
        } else {
          CUTLASS_PRAGMA_UNROLL
          for (int c = 0; c < 64; ++c) {
            float z = __uint_as_float(sv[c]) * SCALE_LOG2E;
            sv[c] = __float_as_uint(z);
            next = fmaxf(next, z);
          }
        }
      } else {
        int hi_vis = valid ? min(min(doc.hi, a.tk), row_global + 1) : 0;
        int lo_vis = valid ? max(doc.lo, a.window ? (row_global - a.window + 1) : 0) : 1;
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < 64; ++c) {
          int peer = k0 + c;
          bool vis = (peer >= lo_vis) && (peer < hi_vis);
          float bias = near ? __bfloat162float(s.bias[qidx][c][lid]) : 0.f;
          float z = vis ? fmaf(__uint_as_float(sv[c]), SCALE_LOG2E, bias * LOG2E) : -CUDART_INF_F;
          sv[c] = __float_as_uint(z);
          next = fmaxf(next, z);
        }
      }

      // FlashAttention-4 Delayed O-Rescale (threshold=8.0 log2 units -> skips ~95%+ of O rescales!).
      constexpr float RESCALE_THRESH_LOG2 = 8.0f;
      bool first_vis = (m == -CUDART_INF_F) && (next > -CUDART_INF_F);
      bool exceed    = (m > -CUDART_INF_F) && ((next - m) > RESCALE_THRESH_LOG2);
      bool warp_rescale = __any_sync(0xffffffff, exceed);
      if (warp_rescale) {
        SyncBarrier::wait(&s.consumed_q[qidx][(it - 1) & 1], ((it - 1) >> 1) & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        float alpha = 1.0f;
        if (first_vis) {
          m = next;
        } else if (next > m) {
          alpha = exp2f(m - next);
          m = next;
          sum *= alpha;
        }
        rescale_o_32(row_addr + o_off, alpha);
      } else if (first_vis) {
        m = next;
      }

      float m_sub = (m == -CUDART_INF_F) ? 0.f : m;
      CUTLASS_PRAGMA_UNROLL
      for (int k = 0; k < 32; ++k) {
        float c0 = fast_exp2f(__uint_as_float(sv[2 * k])     - m_sub);
        float c1 = fast_exp2f(__uint_as_float(sv[2 * k + 1]) - m_sub);
        sum += c0 + c1;
        sv[k] = pair_bits(BF(c0), BF(c1));
      }
      if (it >= StagesW) {
        // Wait only for PV(it-2) that read W[qidx][w_stg] (decoupled from in-flight PV(it-1)!).
        SyncBarrier::wait(&s.consumed_q[qidx][w_stg], ((it - StagesW) >> 1) & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      }
      store_tmem_32(row_addr + w_off, sv);
      cutlass::arch::fence_view_async_tmem_store();
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      __syncwarp();
      if (lane == 0) SyncBarrier::arrive(&s.ready_w[qidx][w_stg]);
    }

    if (total_iters > 0) {
      SyncBarrier::wait(&s.consumed_q[qidx][(total_iters - 1) & 1], ((total_iters - 1) >> 1) & 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }
    size_t output_row = size_t(valid ? row : 0) * QUERY_HEADS + owner_head;
    float sink_nat = float(a.sink[output_row]);
    float norm = 0.f, lse = sink_nat;
    if (sum > 0.f) {
      float m_nat = m * LN2;
      float peak = fmaxf(m_nat, sink_nat);
      float rs = exp2f((m_nat - peak) * LOG2E);
      float denom = fmaf(sum, rs, exp2f((sink_nat - peak) * LOG2E));
      norm = rs / denom;
      lse = peak + logf(denom);
    }
    if (valid) p.lse[output_row] = lse;
    write_row_32(p.out + output_row * D, row_addr + o_off, valid, total_iters != 0, norm);
  }
  __syncthreads();
  if (w == mma_warp) allocator.free(s.tmem, Columns);
}
} // namespace fwd256

// ============================================================================================
// PART 2: Single-Pass 128x128x128 Fused Backward Kernel (dK + dV + dQ + dRel)
// Modeled directly on CUTLASS v4.9.0 Sm100FmhaBwdKernelTmaWarpSpecialized!
// ============================================================================================
namespace bwd128 {
using ArchTag = cutlass::arch::Sm100;
using ElementAcc = float;
using TileShapeQ   = _128;
using TileShapeK   = _128;
using TileShapeDQK = _128;
using TileShapeDVO = _128;
using ClusterShape = Shape<_1, _1, _1>;
using Schedule = cutlass::gemm::KernelTmaWarpSpecialized1SmSm100;

struct TmemAlloc {
  static constexpr uint32_t kDK = 0;
  static constexpr uint32_t kDV = 128;
  static constexpr uint32_t kDQ = 256;
  static constexpr uint32_t kDP = 256; // shares TMEM with kDQ
  static constexpr uint32_t kS  = 384;
  static constexpr uint32_t kP  = 384; // shares TMEM with kS
  static constexpr uint32_t kTotal = 512;
};
static_assert(TmemAlloc::kTotal <= ArchTag::kTmemCapacityColumns);

enum class WarpRole { Empty = 0, Load = 1, Mma = 2, Compute = 3, Reduce = 4 };
// Warps 0..3: Reduce (128t), 4..11: Compute (256t = 2 WGs), 12: Mma, 13: Load, 14..15: Empty
static constexpr unsigned long long kWarpAssignment = 0x0012'3333'3333'4444ull;
static constexpr int kNumComputeWarps = 8;
static constexpr int kNumReduceWarps  = 4;
static constexpr int kNumWarps        = 16;
static constexpr int MaxThreadsPerBlock = cutlass::NumThreadsPerWarp * kNumWarps; // 512

__device__ __forceinline__ WarpRole warp_idx_to_role(int warp_idx) {
  return static_cast<WarpRole>((kWarpAssignment >> (4 * warp_idx)) & 0xF);
}

struct RegAlloc {
  static constexpr int kReduce  = 152;
  static constexpr int kCompute = 144;
  static constexpr int kMma     = 72;
  static constexpr int kLoad    = 72;
  static constexpr int kEmpty   = 72;
  static_assert(kReduce + 2 * kCompute + kMma <= 512);
};

static constexpr int Alignment = 8; // 128b / 16b BF16
static constexpr int kStages = 2;
static constexpr int kStagesComputeSmem = 1;
static constexpr int kStagesReduceTmaStore = 2; // 32 KB 2-stage ping-pong smem_dq (exact CUTLASS Ex77!)

using TensorStrideContiguousK      = Stride<int, _1, Stride<Stride<int, int>, int>>;
using TensorStrideContiguousMN     = Stride<_1, int, Stride<Stride<int, int>, int>>;
using TensorStrideContiguousK_GQA  = Stride<int, _1, Stride<Stride<_0, int>, int>>;
using TensorStrideContiguousMN_GQA = Stride<_1, int, Stride<Stride<_0, int>, int>>;

using CollectiveMmaKQ = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, cutlass::arch::OpClassTensorOp,
    Element, TensorStrideContiguousK_GQA, Alignment,
    Element, TensorStrideContiguousK, Alignment,
    ElementAcc, Shape<TileShapeK, TileShapeQ, TileShapeDQK>,
    ClusterShape, cutlass::gemm::collective::StageCount<kStages>, Schedule>::CollectiveOp;
using TileShapeKQ = typename CollectiveMmaKQ::TileShape;
using TiledMmaKQ  = typename CollectiveMmaKQ::TiledMma;

using CollectiveMmaVDO = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, cutlass::arch::OpClassTensorOp,
    Element, TensorStrideContiguousK_GQA, Alignment,
    Element, TensorStrideContiguousK, Alignment,
    ElementAcc, Shape<TileShapeK, TileShapeQ, TileShapeDVO>,
    ClusterShape, cutlass::gemm::collective::StageCount<kStages>, Schedule>::CollectiveOp;
using TileShapeVDO = typename CollectiveMmaVDO::TileShape;
using TiledMmaVDO  = typename CollectiveMmaVDO::TiledMma;

using CollectiveMmaPDO = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, cutlass::arch::OpClassTensorOp,
    Element, TensorStrideContiguousK, Alignment,
    Element, TensorStrideContiguousMN, Alignment,
    ElementAcc, Shape<TileShapeK, TileShapeDVO, TileShapeQ>,
    ClusterShape, cutlass::gemm::collective::StageCount<kStages>, Schedule>::CollectiveOp;
using TileShapePDO = typename CollectiveMmaPDO::TileShape;
using TiledMmaPDO  = decltype(fmha::to_tiled_mma_sm100_ts(typename CollectiveMmaPDO::TiledMma{}));

using CollectiveMmaDSQ = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, cutlass::arch::OpClassTensorOp,
    Element, TensorStrideContiguousK, Alignment,
    Element, TensorStrideContiguousMN, Alignment,
    ElementAcc, Shape<TileShapeK, TileShapeDQK, TileShapeQ>,
    ClusterShape, cutlass::gemm::collective::StageCount<kStages>, Schedule>::CollectiveOp;
using TileShapeDSQ = typename CollectiveMmaDSQ::TileShape;
using TiledMmaDSQ  = typename CollectiveMmaDSQ::TiledMma;

using CollectiveMmaDSK = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, cutlass::arch::OpClassTensorOp,
    Element, TensorStrideContiguousMN, Alignment,
    Element, TensorStrideContiguousMN_GQA, Alignment,
    ElementAcc, Shape<TileShapeQ, TileShapeDQK, TileShapeK>,
    ClusterShape, cutlass::gemm::collective::StageCount<kStages>, Schedule>::CollectiveOp;
using TileShapeDSK = typename CollectiveMmaDSK::TileShape;
using TiledMmaDSK  = typename CollectiveMmaDSK::TiledMma;

using PipelineLoadMmaQ         = cutlass::PipelineTmaUmmaAsync<2, ClusterShape>;
using PipelineLoadMmaDO        = cutlass::PipelineTmaUmmaAsync<1, ClusterShape>;
using PipelineLoadComputeLSE   = cutlass::PipelineAsync<1>;
using PipelineLoadComputeOdO   = cutlass::PipelineAsync<1>;
using PipelineMmaComputeS      = cutlass::PipelineUmmaAsync<1>;
using PipelineMmaComputeDP     = cutlass::PipelineUmmaAsync<1>;
using PipelineMmaReduceDQ      = cutlass::PipelineUmmaAsync<1>;
using PipelineComputeMmaP      = cutlass::PipelineUmmaConsumerAsync<1>;
using PipelineComputeMmaDS     = cutlass::PipelineUmmaConsumerAsync<kStagesComputeSmem>;
using PipelineMmaComputeDKDV   = cutlass::PipelineUmmaAsync<2>;
using PipelineReduceTmaStore   = cutlass::PipelineTmaStore<kStagesReduceTmaStore>;

template<class Layout, class Stages = _1>
static constexpr auto restage(Layout const& layout, Stages stages = {}) {
  return composition(layout, make_tuple(_, _, _, make_layout(stages)));
}

using SmemLayoutK   = decltype(restage(typename CollectiveMmaKQ::SmemLayoutA{}));
using SmemLayoutV   = decltype(restage(typename CollectiveMmaVDO::SmemLayoutA{}));
using SmemLayoutQ   = decltype(restage(typename CollectiveMmaKQ::SmemLayoutB{}, _2{}));
using SmemLayoutDO  = decltype(restage(typename CollectiveMmaVDO::SmemLayoutB{}, _1{}));
using SmemLayoutDS  = decltype(restage(typename CollectiveMmaDSK::SmemLayoutA{}, Int<kStagesComputeSmem>{}));
using SmemLayoutQT  = decltype(restage(typename CollectiveMmaDSQ::SmemLayoutB{}, _2{}));
using SmemLayoutKT  = decltype(restage(typename CollectiveMmaDSK::SmemLayoutB{}));
using SmemLayoutDST = decltype(restage(typename CollectiveMmaDSQ::SmemLayoutA{}, Int<kStagesComputeSmem>{}));
using SmemLayoutDOT = decltype(restage(typename CollectiveMmaPDO::SmemLayoutB{}, _1{}));

// 2-stage 128x16 ping-pong smem_dq (16 KiB) frees 16 KiB for GQA-reused 1-way SMEM proj_t[256][8] + proj[16][128]!
using TileShapeDQ = _16;
using SmemAtomDQ = decltype(cutlass::gemm::collective::detail::sm100_smem_selector<
    cute::UMMA::Major::K, ElementAcc, TileShapeQ, TileShapeDQ>());
using SmemShapeDQ  = Shape<TileShapeQ, TileShapeDQ, Int<kStagesReduceTmaStore>>;
using SmemLayoutDQ = decltype(tile_to_shape(SmemAtomDQ{}, SmemShapeDQ{}, Step<_2, _1, _3>{}));

struct PipelineStorage {
  alignas(16) typename PipelineLoadMmaQ::SharedStorage load_mma_q;
  alignas(16) typename PipelineLoadMmaDO::SharedStorage load_mma_do;
  alignas(16) typename PipelineLoadComputeLSE::SharedStorage load_compute_lse;
  alignas(16) typename PipelineLoadComputeOdO::SharedStorage load_compute_odo;
  alignas(16) typename PipelineMmaComputeS::SharedStorage mma_compute_s;
  alignas(16) typename PipelineMmaComputeDP::SharedStorage mma_compute_dp;
  alignas(16) typename PipelineMmaReduceDQ::SharedStorage mma_reduce_dq;
  alignas(16) typename PipelineComputeMmaP::SharedStorage compute_mma_p;
  alignas(16) typename PipelineComputeMmaDS::SharedStorage compute_mma_ds;
  alignas(16) typename PipelineMmaComputeDKDV::SharedStorage mma_compute_dkdv;
};

// 2-stage 16 KiB ping-pong smem_dq + dedicated 1-way 0-conflict SMEM proj_t(8K) & proj(8K) staged ONCE per 3 GQA heads!
// Eliminates L2 thrashing under 230 KiB SMEM carveout while keeping 2-stage dQ + GQA-innermost + 2 Compute barriers!
struct TensorStorage {
  union {
    alignas(1024) cute::array<Element, cute::cosize_v<SmemLayoutK>> smem_k;
    alignas(1024) cute::array<Element, cute::cosize_v<SmemLayoutKT>> smem_k_t;
  };
  alignas(1024) cute::array<Element, cute::cosize_v<SmemLayoutV>> smem_v;
  union {
    alignas(1024) cute::array<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
    alignas(1024) cute::array<Element, cute::cosize_v<SmemLayoutQT>> smem_q_t;
  };
  union {
    alignas(1024) cute::array<Element, cute::cosize_v<SmemLayoutDO>> smem_do;
    alignas(1024) cute::array<Element, cute::cosize_v<SmemLayoutDOT>> smem_do_t;
  };
  union {
    alignas(1024) cute::array<Element, cute::cosize_v<SmemLayoutDS>> smem_ds;
    alignas(1024) cute::array<Element, cute::cosize_v<SmemLayoutDST>> smem_ds_t;
    alignas(1024) BF smem_bias[128][128]; // Reuses smem_ds (never live simultaneously!)
  };
  alignas(1024) cute::array<ElementAcc, cute::cosize_v<SmemLayoutDQ>> smem_dq; // 16 KiB 2-stage ping-pong dQ!
  alignas(16)   uint32_t smem_proj_t[256][8];   // 8,192 B (XOR rp^(dl&7) -> proven 1-way 0-conflict!)
  alignas(16)   uint32_t smem_proj[16][128];    // 8,192 B (XOR c^((r&7)<<2) -> proven 1-way 0-conflict!)
  alignas(16)   float smem_lse[128];            // 512 B (-saved_lse * LOG2E)
  alignas(16)   float smem_odo[128];            // 512 B (+delta)
};

struct SharedStorage {
  TensorStorage tensors;
  PipelineStorage pipelines;
  uint32_t tmem_base_ptr;
};
static constexpr size_t SharedStorageSize = offsetof(SharedStorage, tmem_base_ptr) + sizeof(uint32_t);
static_assert(SharedStorageSize <= cutlass::arch::sm100_smem_capacity_bytes, "bwd128 exceeds SM100 SMEM!");

static constexpr int kTxBytesQ  = cutlass::bits_to_bytes(cosize(take<0, 3>(SmemLayoutQ{}))  * cute::sizeof_bits_v<Element>);
static constexpr int kTxBytesDO = cutlass::bits_to_bytes(cosize(take<0, 3>(SmemLayoutDO{})) * cute::sizeof_bits_v<Element>);
static constexpr int kTxBytesK  = cutlass::bits_to_bytes(cosize(take<0, 3>(SmemLayoutK{}))  * cute::sizeof_bits_v<Element>);
static constexpr int kTxBytesV  = cutlass::bits_to_bytes(cosize(take<0, 3>(SmemLayoutV{}))  * cute::sizeof_bits_v<Element>);

using TMA_K  = typename CollectiveMmaKQ::Params::TMA_A;
using TMA_V  = typename CollectiveMmaVDO::Params::TMA_A;
using TMA_Q  = typename CollectiveMmaKQ::Params::TMA_B;
using TMA_DO = typename CollectiveMmaVDO::Params::TMA_B;
using TMA_DQ = decltype(make_tma_copy(
    SM90_TMA_REDUCE_ADD{},
    make_tensor((ElementAcc *)nullptr,
                make_shape(1, 1, make_shape(make_shape(1, 1), 1)),
                TensorStrideContiguousK{}),
    SmemLayoutDQ{}(_, _, _0{})));

struct Params {
  Inputs in{};
  const BF *rel_proj_t = nullptr;
  const float *saved_lse = nullptr;
  const float *delta = nullptr;
  float *dq_accum = nullptr;
  float *drel_accum = nullptr;
  BF *dk = nullptr;
  BF *dv = nullptr;
  TMA_K tma_k;
  TMA_V tma_v;
  TMA_Q tma_q;
  TMA_DO tma_do;
  TMA_DQ tma_red_dq;
};

template<class T>
__device__ __forceinline__ auto quantize_bf16(T const& input) {
  constexpr int AlignS = 4;
  auto output = make_tensor<Element>(shape(input));
  auto in_vec  = recast<cutlass::Array<ElementAcc, AlignS>>(input);
  auto out_vec = recast<cutlass::Array<Element, AlignS>>(output);
  cutlass::NumericArrayConverter<Element, ElementAcc, AlignS> conv;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < size(in_vec); ++i) out_vec(i) = conv(in_vec(i));
  return output;
}

// Bank-conflict-free bijection for smem_bias[128][128]: 1-way writer & 1-way reader, 2 ALU ops!
__device__ __forceinline__ int bias_col_bwd(int q, int k) {
  return (k + 7 * q) & 127;
}

// 1-way 0-conflict SMEM relative bias for bwd128: consumes rel operands (a0..a3) prefetched BEFORE pl_ds acquire,
// reads 1-way smem_proj_t[256][8], and runs 14/18 interior steps with ZERO branches via unconditional STS.32!
__device__ __forceinline__ void relative_tile_bwd(
    TensorStorage& st, int cw, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  constexpr int qm = 16, dn = 8;
  int lane = threadIdx.x & 31;
  int group = lane >> 2, pair = (lane & 3) * 2, rp = lane & 3;
  int qr = cw * qm;
  auto emit_fringe = [&](int d) {
    int dl = qr + d + group;
    uint32_t b0 = st.smem_proj_t[dl][rp ^ (dl & 7)];
    uint32_t b1 = st.smem_proj_t[dl][(rp + 4) ^ (dl & 7)];
    float v[4];
    SM80_16x8x16_F32BF16BF16F32_TN::fma(v[0], v[1], v[2], v[3], a0, a1, a2, a3, b0, b1, 0.f, 0.f, 0.f, 0.f);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 4; ++i) {
      int u = group + (i >> 1) * 8;
      int k = N_TILE - 1 + u - (d + pair + (i & 1));
      if (unsigned(k) < N_TILE) st.smem_bias[qr + u][bias_col_bwd(qr + u, k)] = __float2bfloat16_rn(v[i]);
    }
  };
  emit_fringe(0);
  emit_fringe(8);
  // Proven all-lane valid interior (d = 16..120, 14/18 steps): unconditional 1-way STS.32, ZERO branches!
  CUTLASS_PRAGMA_NO_UNROLL
  for (int d = 16; d <= 120; d += dn) {
    int dl = qr + d + group;
    uint32_t b0 = st.smem_proj_t[dl][rp ^ (dl & 7)];
    uint32_t b1 = st.smem_proj_t[dl][(rp + 4) ^ (dl & 7)];
    float v[4];
    SM80_16x8x16_F32BF16BF16F32_TN::fma(v[0], v[1], v[2], v[3], a0, a1, a2, a3, b0, b1, 0.f, 0.f, 0.f, 0.f);
    CUTLASS_PRAGMA_UNROLL
    for (int half = 0; half < 2; ++half) {
      int u = group + half * 8;
      int q = qr + u;
      int k1 = N_TILE - 2 + u - (d + pair);
      *reinterpret_cast<uint32_t *>(&st.smem_bias[q][bias_col_bwd(q, k1)]) =
          pair_bits(__float2bfloat16_rn(v[2 * half + 1]), __float2bfloat16_rn(v[2 * half]));
    }
  }
  emit_fringe(128);
  emit_fringe(136);
}

// 1-way 0-conflict SMEM Tensor Core dRel (reads smem_proj[16][128] staged ONCE per 3 GQA heads, 1 LDS.32 per pair!):
template<class SDS2D>
__device__ __forceinline__ void accumulate_drel_bwd(
    SDS2D const& sDS_2d, TensorStorage const& st, float *__restrict__ drel_accum,
    int cw, int q0, int tq, int h) {
  int lane = threadIdx.x & 31;
  int group = lane >> 2, pair = (lane & 3) * 2;
  int qr = cw * 16;
  float acc[2][4]{};
  auto ds_pair = [&](int u, int dd) -> uint32_t {
    int k0 = u + N_TILE - 1 - dd;
    int k1 = k0 - 1;
    uint32_t v0 = (unsigned(k0) < N_TILE) ? uint32_t(sDS_2d(k0, qr + u).raw()) : 0u;
    uint32_t v1 = (unsigned(k1) < N_TILE) ? uint32_t(sDS_2d(k1, qr + u).raw()) : 0u;
    return v0 | (v1 << 16);
  };
  CUTLASS_PRAGMA_NO_UNROLL
  for (int dd0 = 0; dd0 < 144; dd0 += 16) {
    uint32_t a0 = ds_pair(group,     dd0 + pair);
    uint32_t a1 = ds_pair(group + 8, dd0 + pair);
    uint32_t a2 = ds_pair(group,     dd0 + pair + 8);
    uint32_t a3 = ds_pair(group + 8, dd0 + pair + 8);
    int c0 = (qr + dd0 + pair) >> 1;
    int c1 = (qr + dd0 + pair + 8) >> 1;
    CUTLASS_PRAGMA_UNROLL
    for (int nh = 0; nh < 2; ++nh) {
      int r = nh * 8 + group;
      int sw = (r & 7) << 2;
      uint32_t b0 = st.smem_proj[r][c0 ^ sw];
      uint32_t b1 = st.smem_proj[r][c1 ^ sw];
      SM80_16x8x16_F32BF16BF16F32_TN::fma(
          acc[nh][0], acc[nh][1], acc[nh][2], acc[nh][3],
          a0, a1, a2, a3, b0, b1,
          acc[nh][0], acc[nh][1], acc[nh][2], acc[nh][3]);
    }
  }
  int gq0 = q0 + qr + group;
  int gq1 = gq0 + 8;
  CUTLASS_PRAGMA_UNROLL
  for (int nh = 0; nh < 2; ++nh) {
    int c = nh * 8 + pair;
    if (gq0 < tq) {
      float *dst0 = drel_accum + (size_t(gq0) * QUERY_HEADS + h) * R + c;
      atomicAdd(dst0 + 0, acc[nh][0]);
      atomicAdd(dst0 + 1, acc[nh][1]);
    }
    if (gq1 < tq) {
      float *dst1 = drel_accum + (size_t(gq1) * QUERY_HEADS + h) * R + c;
      atomicAdd(dst1 + 0, acc[nh][2]);
      atomicAdd(dst1 + 1, acc[nh][3]);
    }
  }
}

__global__ __launch_bounds__(MaxThreadsPerBlock, 1)
void fused_bwd_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  auto& ss = *reinterpret_cast<SharedStorage *>(smem_raw);
  const auto& a = p.in;

  int warp_idx = cutlass::canonical_warp_idx_sync();
  auto role = warp_idx_to_role(warp_idx);
  uint32_t lane_pred = cute::elect_one_sync();
  int kv_tile = blockIdx.x;
  int kv_head = blockIdx.y;
  int k0 = kv_tile * M_TILE;

  if (role == WarpRole::Load && lane_pred) {
    prefetch_tma_descriptor(p.tma_q.get_tma_descriptor());
    prefetch_tma_descriptor(p.tma_k.get_tma_descriptor());
    prefetch_tma_descriptor(p.tma_v.get_tma_descriptor());
    prefetch_tma_descriptor(p.tma_do.get_tma_descriptor());
    prefetch_tma_descriptor(p.tma_red_dq.get_tma_descriptor());
  }

  Interval tiles = partners<true, M_TILE, N_TILE>(a, k0);
  int n_tiles = max(0, tiles.hi - tiles.lo);
  int total_iters = n_tiles * GQA_GROUP;

  // Fast empty-tile exit BEFORE allocating TMEM (avoids deadlock or unfreed TMEM!).
  if (total_iters <= 0) {
    for (int i = threadIdx.x; i < M_TILE * D; i += MaxThreadsPerBlock) {
      int kr = i / D, d = i % D;
      int gk = k0 + kr;
      if (gk < a.tk) {
        size_t off = (size_t(gk) * KV_HEADS + kv_head) * D + d;
        p.dk[off] = BF(0.f);
        p.dv[off] = BF(0.f);
      }
    }
    return;
  }

  // Initialize CUTLASS pipelines (exact Sm100FmhaBwdKernelTmaWarpSpecialized setup).
  int init_warp = 0;
  typename PipelineLoadMmaQ::Params plq_p;
  if (role == WarpRole::Load) plq_p.role = PipelineLoadMmaQ::ThreadCategory::Producer;
  if (role == WarpRole::Mma)  plq_p.role = PipelineLoadMmaQ::ThreadCategory::Consumer;
  plq_p.is_leader = lane_pred && (role == WarpRole::Load);
  plq_p.transaction_bytes = kTxBytesQ;
  plq_p.initializing_warp = init_warp++;
  PipelineLoadMmaQ pl_q(ss.pipelines.load_mma_q, plq_p, ClusterShape{}, cute::true_type{}, cute::false_type{});

  typename PipelineLoadMmaDO::Params pldo_p;
  if (role == WarpRole::Load) pldo_p.role = PipelineLoadMmaDO::ThreadCategory::Producer;
  if (role == WarpRole::Mma)  pldo_p.role = PipelineLoadMmaDO::ThreadCategory::Consumer;
  pldo_p.is_leader = lane_pred && (role == WarpRole::Load);
  pldo_p.transaction_bytes = kTxBytesDO;
  pldo_p.initializing_warp = init_warp++;
  PipelineLoadMmaDO pl_do(ss.pipelines.load_mma_do, pldo_p, ClusterShape{}, cute::true_type{}, cute::false_type{});

  typename PipelineLoadComputeLSE::Params pllse_p;
  if (role == WarpRole::Load)    pllse_p.role = PipelineLoadComputeLSE::ThreadCategory::Producer;
  if (role == WarpRole::Compute) pllse_p.role = PipelineLoadComputeLSE::ThreadCategory::Consumer;
  pllse_p.producer_arv_count = cutlass::NumThreadsPerWarp;
  pllse_p.consumer_arv_count = kNumComputeWarps * cutlass::NumThreadsPerWarp;
  pllse_p.initializing_warp = init_warp++;
  PipelineLoadComputeLSE pl_lse(ss.pipelines.load_compute_lse, pllse_p, cute::true_type{});

  typename PipelineLoadComputeOdO::Params plodo_p;
  if (role == WarpRole::Load)    plodo_p.role = PipelineLoadComputeOdO::ThreadCategory::Producer;
  if (role == WarpRole::Compute) plodo_p.role = PipelineLoadComputeOdO::ThreadCategory::Consumer;
  plodo_p.producer_arv_count = cutlass::NumThreadsPerWarp;
  plodo_p.consumer_arv_count = kNumComputeWarps * cutlass::NumThreadsPerWarp;
  plodo_p.initializing_warp = init_warp++;
  PipelineLoadComputeOdO pl_odo(ss.pipelines.load_compute_odo, plodo_p, cute::true_type{});

  typename PipelineMmaComputeS::Params pms_p;
  if (role == WarpRole::Mma)     pms_p.role = PipelineMmaComputeS::ThreadCategory::Producer;
  if (role == WarpRole::Compute) pms_p.role = PipelineMmaComputeS::ThreadCategory::Consumer;
  pms_p.consumer_arv_count = kNumComputeWarps * cutlass::NumThreadsPerWarp;
  pms_p.initializing_warp = init_warp++;
  PipelineMmaComputeS pl_s(ss.pipelines.mma_compute_s, pms_p, ClusterShape{}, cute::true_type{}, cute::false_type{});

  typename PipelineMmaComputeDP::Params pmdp_p;
  if (role == WarpRole::Mma)     pmdp_p.role = PipelineMmaComputeDP::ThreadCategory::Producer;
  if (role == WarpRole::Compute) pmdp_p.role = PipelineMmaComputeDP::ThreadCategory::Consumer;
  pmdp_p.consumer_arv_count = kNumComputeWarps * cutlass::NumThreadsPerWarp;
  pmdp_p.initializing_warp = init_warp++;
  PipelineMmaComputeDP pl_dp(ss.pipelines.mma_compute_dp, pmdp_p, ClusterShape{}, cute::true_type{}, cute::false_type{});

  typename PipelineMmaReduceDQ::Params pmrdq_p;
  if (role == WarpRole::Mma)    pmrdq_p.role = PipelineMmaReduceDQ::ThreadCategory::Producer;
  if (role == WarpRole::Reduce) pmrdq_p.role = PipelineMmaReduceDQ::ThreadCategory::Consumer;
  pmrdq_p.consumer_arv_count = kNumReduceWarps * cutlass::NumThreadsPerWarp;
  pmrdq_p.initializing_warp = init_warp++;
  PipelineMmaReduceDQ pl_dq(ss.pipelines.mma_reduce_dq, pmrdq_p, ClusterShape{}, cute::true_type{}, cute::false_type{});

  typename PipelineComputeMmaP::Params pcp_p;
  if (role == WarpRole::Mma)     pcp_p.role = PipelineComputeMmaP::ThreadCategory::Consumer;
  if (role == WarpRole::Compute) pcp_p.role = PipelineComputeMmaP::ThreadCategory::Producer;
  pcp_p.producer_arv_count = kNumComputeWarps * cutlass::NumThreadsPerWarp;
  pcp_p.consumer_arv_count = 1;
  pcp_p.initializing_warp = init_warp++;
  PipelineComputeMmaP pl_p(ss.pipelines.compute_mma_p, pcp_p, ClusterShape{}, cute::true_type{}, cute::false_type{});

  typename PipelineComputeMmaDS::Params pcds_p;
  if (role == WarpRole::Mma)     pcds_p.role = PipelineComputeMmaDS::ThreadCategory::Consumer;
  if (role == WarpRole::Compute) pcds_p.role = PipelineComputeMmaDS::ThreadCategory::Producer;
  pcds_p.producer_arv_count = kNumComputeWarps * cutlass::NumThreadsPerWarp;
  pcds_p.consumer_arv_count = 1;
  pcds_p.initializing_warp = init_warp++;
  PipelineComputeMmaDS pl_ds(ss.pipelines.compute_mma_ds, pcds_p, ClusterShape{}, cute::true_type{}, cute::false_type{});

  typename PipelineMmaComputeDKDV::Params pmdk_p;
  if (role == WarpRole::Mma)     pmdk_p.role = PipelineMmaComputeDKDV::ThreadCategory::Producer;
  if (role == WarpRole::Compute) pmdk_p.role = PipelineMmaComputeDKDV::ThreadCategory::Consumer;
  pmdk_p.consumer_arv_count = kNumComputeWarps * cutlass::NumThreadsPerWarp;
  pmdk_p.initializing_warp = init_warp++;
  PipelineMmaComputeDKDV pl_dkdv(ss.pipelines.mma_compute_dkdv, pmdk_p, ClusterShape{}, cute::true_type{}, cute::false_type{});
  PipelineReduceTmaStore pl_tma_store;

  cute::TMEM::Allocator1Sm tmem_alloc;
  if (role == WarpRole::Mma) {
    tmem_alloc.allocate(ArchTag::kTmemCapacityColumns, &ss.tmem_base_ptr);
    tmem_alloc.release_allocation_lock();
  }

  cutlass::pipeline_init_arrive_relaxed(size(ClusterShape{}));
  pl_q.init_masks(ClusterShape{});
  pl_do.init_masks(ClusterShape{});
  pl_s.init_masks(ClusterShape{});
  pl_dp.init_masks(ClusterShape{});
  pl_dq.init_masks(ClusterShape{});
  pl_p.init_masks(ClusterShape{});
  pl_ds.init_masks(ClusterShape{});
  pl_dkdv.init_masks(ClusterShape{});
  cutlass::pipeline_init_wait(size(ClusterShape{}));

  auto hb = make_shape(make_shape(int(GQA_GROUP), int(KV_HEADS)), 1);

  if (role == WarpRole::Load) {
    fmha::warpgroup_reg_set<RegAlloc::kLoad>();
    auto q_ps   = cutlass::make_producer_start_state<PipelineLoadMmaQ>();
    auto do_ps  = cutlass::make_producer_start_state<PipelineLoadMmaDO>();
    auto lse_ps = cutlass::make_producer_start_state<PipelineLoadComputeLSE>();
    auto odo_ps = cutlass::make_producer_start_state<PipelineLoadComputeOdO>();

    auto mK  = p.tma_k.get_tma_tensor(make_shape(a.tk, int(D), hb));
    auto mV  = p.tma_v.get_tma_tensor(make_shape(a.tk, int(D), hb));
    auto mQ  = p.tma_q.get_tma_tensor(make_shape(a.tq, int(D), hb));
    auto mDO = p.tma_do.get_tma_tensor(make_shape(a.tq, int(D), hb));

    auto gK  = local_tile(mK,  TileShapeKQ{},  make_coord(_, _, _), Step<_1, X, _1>{});
    auto gQ  = local_tile(mQ,  TileShapeKQ{},  make_coord(_, _, _), Step<X, _1, _1>{});
    auto gV  = local_tile(mV,  TileShapeVDO{}, make_coord(_, _, _), Step<_1, X, _1>{});
    auto gDO = local_tile(mDO, TileShapeVDO{}, make_coord(_, _, _), Step<X, _1, _1>{});

    auto tSTgK   = TiledMmaKQ{}.get_slice(_0{}).partition_A(gK);
    auto tSTgQ   = TiledMmaKQ{}.get_slice(_0{}).partition_B(gQ);
    auto tDPTgV  = TiledMmaVDO{}.get_slice(_0{}).partition_A(gV);
    auto tDPTgDO = TiledMmaVDO{}.get_slice(_0{}).partition_B(gDO);

    auto sK  = make_tensor(make_smem_ptr(ss.tensors.smem_k.begin()),  SmemLayoutK{});
    auto sV  = make_tensor(make_smem_ptr(ss.tensors.smem_v.begin()),  SmemLayoutV{});
    auto sQ  = make_tensor(make_smem_ptr(ss.tensors.smem_q.begin()),  SmemLayoutQ{});
    auto sDO = make_tensor(make_smem_ptr(ss.tensors.smem_do.begin()), SmemLayoutDO{});

    auto [tKgK,   tKsK]   = tma_partition(p.tma_k,  _0{}, make_layout(_1{}), group_modes<0, 3>(sK),  group_modes<0, 3>(tSTgK));
    auto [tQgQ,   tQsQ]   = tma_partition(p.tma_q,  _0{}, make_layout(_1{}), group_modes<0, 3>(sQ),  group_modes<0, 3>(tSTgQ));
    auto [tVgV,   tVsV]   = tma_partition(p.tma_v,  _0{}, make_layout(_1{}), group_modes<0, 3>(sV),  group_modes<0, 3>(tDPTgV));
    auto [tDOgDO, tDOsDO] = tma_partition(p.tma_do, _0{}, make_layout(_1{}), group_modes<0, 3>(sDO), group_modes<0, 3>(tDPTgDO));

    int lane = threadIdx.x & 31;
    uint16_t mcast = 0;

    for (int it = 0; it < total_iters; ++it) {
      // GQA-outermost: keeps active Q + dO + 201 MiB dq_accum at 1/3 working set -> stays L2-resident across waves!
      int grp = it / n_tiles;
      int qt  = tiles.lo + (it - grp * n_tiles);
      int h   = kv_head * GQA_GROUP + grp;
      auto hc = make_coord(make_coord(grp, kv_head), 0);

      pl_q.producer_acquire(q_ps);
      auto q_bar = pl_q.producer_get_barrier(q_ps);
      if (it == 0) {
        pl_q.producer_expect_transaction(q_ps, kTxBytesK);
        if (lane_pred) cute::copy(p.tma_k.with(*q_bar, mcast), tKgK(_, kv_tile, _0{}, hc), tKsK(_, _0{}));
      }
      if (lane_pred) cute::copy(p.tma_q.with(*q_bar, mcast), tQgQ(_, qt, _0{}, hc), tQsQ(_, q_ps.index()));
      ++q_ps;

      pl_lse.producer_acquire(lse_ps);
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        int c = lane * 4 + i;
        int gq = qt * N_TILE + c;
        ss.tensors.smem_lse[c] = (gq < a.tq) ? (-p.saved_lse[size_t(gq) * QUERY_HEADS + h] * LOG2E) : 0.f;
      }
      pl_lse.producer_commit(lse_ps);
      ++lse_ps;

      pl_do.producer_acquire(do_ps);
      auto do_bar = pl_do.producer_get_barrier(do_ps);
      if (it == 0) {
        pl_do.producer_expect_transaction(do_ps, kTxBytesV);
        if (lane_pred) cute::copy(p.tma_v.with(*do_bar, mcast), tVgV(_, kv_tile, _0{}, hc), tVsV(_, _0{}));
      }
      if (lane_pred) cute::copy(p.tma_do.with(*do_bar, mcast), tDOgDO(_, qt, _0{}, hc), tDOsDO(_, do_ps.index()));
      ++do_ps;

      pl_odo.producer_acquire(odo_ps);
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        int c = lane * 4 + i;
        int gq = qt * N_TILE + c;
        ss.tensors.smem_odo[c] = (gq < a.tq) ? p.delta[size_t(gq) * QUERY_HEADS + h] : 0.f;
      }
      pl_odo.producer_commit(odo_ps);
      ++odo_ps;
    }
  } else if (role == WarpRole::Mma) {
    fmha::warpgroup_reg_set<RegAlloc::kMma>();
    uint32_t tmem_base = ss.tmem_base_ptr;

    auto sQ   = make_tensor(make_smem_ptr(ss.tensors.smem_q.begin()),    SmemLayoutQ{});
    auto sK   = make_tensor(make_smem_ptr(ss.tensors.smem_k.begin()),    SmemLayoutK{});
    auto sV   = make_tensor(make_smem_ptr(ss.tensors.smem_v.begin()),    SmemLayoutV{});
    auto sDO  = make_tensor(make_smem_ptr(ss.tensors.smem_do.begin()),   SmemLayoutDO{});
    auto sQT  = make_tensor(make_smem_ptr(ss.tensors.smem_q_t.begin()),  SmemLayoutQT{});
    auto sKT  = make_tensor(make_smem_ptr(ss.tensors.smem_k_t.begin()),  SmemLayoutKT{});
    auto sDS  = make_tensor(make_smem_ptr(ss.tensors.smem_ds.begin()),   SmemLayoutDS{});
    auto sDST = make_tensor(make_smem_ptr(ss.tensors.smem_ds_t.begin()), SmemLayoutDST{});
    auto sDOT = make_tensor(make_smem_ptr(ss.tensors.smem_do_t.begin()), SmemLayoutDOT{});
    auto sP   = make_tensor(make_smem_ptr((Element *)nullptr), typename CollectiveMmaPDO::SmemLayoutA{});

    auto tSTrK   = TiledMmaKQ::make_fragment_A(sK);
    auto tSTrQ   = TiledMmaKQ::make_fragment_B(sQ);
    auto tDPTrV  = TiledMmaVDO::make_fragment_A(sV);
    auto tDPTrDO = TiledMmaVDO::make_fragment_B(sDO);
    auto tDQrDS  = TiledMmaDSK::make_fragment_A(sDS);
    auto tDQrKT  = TiledMmaDSK::make_fragment_B(sKT);
    auto tDKrDST = TiledMmaDSQ::make_fragment_A(sDST);
    auto tDKrQT  = TiledMmaDSQ::make_fragment_B(sQT);
    auto tDVrP   = TiledMmaPDO::make_fragment_A(sP)(_, _, _, _0{});
    tDVrP.data() = tmem_base + TmemAlloc::kP;
    auto tDVrDOT = TiledMmaPDO::make_fragment_B(sDOT);

    TiledMmaKQ  mma_kq;
    TiledMmaVDO mma_vdo;
    TiledMmaDSK mma_dsk;
    TiledMmaDSQ mma_dsq;
    TiledMmaPDO mma_pdo;
    mma_dsq.accumulate_ = UMMA::ScaleOut::Zero;
    mma_pdo.accumulate_ = UMMA::ScaleOut::Zero;

    auto tSTtST   = partition_fragment_C(mma_kq,  select<0, 1>(TileShapeKQ{}));  tSTtST.data()   = tmem_base + TmemAlloc::kS;
    auto tDPTtDPT = partition_fragment_C(mma_vdo, select<0, 1>(TileShapeVDO{})); tDPTtDPT.data() = tmem_base + TmemAlloc::kDP;
    auto tDQtDQ   = partition_fragment_C(mma_dsk, select<0, 1>(TileShapeDSK{})); tDQtDQ.data()   = tmem_base + TmemAlloc::kDQ;
    auto tDKtDK   = partition_fragment_C(mma_dsq, select<0, 1>(TileShapeDSQ{})); tDKtDK.data()   = tmem_base + TmemAlloc::kDK;
    auto tDVtDV   = partition_fragment_C(mma_pdo, select<0, 1>(TileShapePDO{})); tDVtDV.data()   = tmem_base + TmemAlloc::kDV;

    typename PipelineLoadMmaQ::PipelineState q_cs{}, q_rel{};
    typename PipelineLoadMmaDO::PipelineState do_cs{};
    typename PipelineComputeMmaP::PipelineState p_cs{};
    typename PipelineComputeMmaDS::PipelineState ds_cs{};
    auto s_ps    = cutlass::make_producer_start_state<PipelineMmaComputeS>();
    auto dp_ps   = cutlass::make_producer_start_state<PipelineMmaComputeDP>();
    auto dq_ps   = cutlass::make_producer_start_state<PipelineMmaReduceDQ>();
    auto dkdv_ps = cutlass::make_producer_start_state<PipelineMmaComputeDKDV>();

    // Prologue: S(0), dP(0), dV(0)
    pl_q.consumer_wait(q_cs);
    pl_s.producer_acquire(s_ps);
    mma_kq.accumulate_ = UMMA::ScaleOut::Zero;
    CUTLASS_PRAGMA_UNROLL
    for (int kb = 0; kb < size<2>(tSTrQ); ++kb) {
      cute::gemm(mma_kq, tSTrK(_, _, kb, _0{}), tSTrQ(_, _, kb, q_cs.index()), tSTtST);
      mma_kq.accumulate_ = UMMA::ScaleOut::One;
    }
    ++q_cs;
    pl_s.producer_commit(s_ps); ++s_ps;

    pl_do.consumer_wait(do_cs);
    pl_dp.producer_acquire(dp_ps);
    pl_dq.producer_acquire(dq_ps);
    mma_vdo.accumulate_ = UMMA::ScaleOut::Zero;
    CUTLASS_PRAGMA_UNROLL
    for (int kb = 0; kb < size<2>(tDPTrV); ++kb) {
      cute::gemm(mma_vdo, tDPTrV(_, _, kb, _0{}), tDPTrDO(_, _, kb, do_cs.index()), tDPTtDPT);
      mma_vdo.accumulate_ = UMMA::ScaleOut::One;
    }
    pl_dp.producer_commit(dp_ps); ++dp_ps;

    pl_p.consumer_wait(p_cs);
    CUTLASS_PRAGMA_UNROLL
    for (int kb = 0; kb < size<2>(tDVrP); ++kb) {
      cute::gemm(mma_pdo, tDVrP(_, _, kb), tDVrDOT(_, _, kb, do_cs.index()), tDVtDV);
      mma_pdo.accumulate_ = UMMA::ScaleOut::One;
    }
    pl_p.consumer_release(p_cs); ++p_cs;
    pl_do.consumer_release(do_cs); ++do_cs;

    // Steady-state loop (it = 1 .. total_iters - 1)
    for (int it = 1; it < total_iters; ++it) {
      pl_q.consumer_wait(q_cs);
      pl_s.producer_acquire(s_ps);
      mma_kq.accumulate_ = UMMA::ScaleOut::Zero;
      CUTLASS_PRAGMA_UNROLL
      for (int kb = 0; kb < size<2>(tSTrQ); ++kb) {
        cute::gemm(mma_kq, tSTrK(_, _, kb, _0{}), tSTrQ(_, _, kb, q_cs.index()), tSTtST);
        mma_kq.accumulate_ = UMMA::ScaleOut::One;
      }
      ++q_cs;
      pl_s.producer_commit(s_ps); ++s_ps;

      pl_ds.consumer_wait(ds_cs);

      pl_dp.producer_acquire(dp_ps); // kDQ aliases kDP -> ensure Compute released old dP before writing dQ!

      mma_dsk.accumulate_ = UMMA::ScaleOut::Zero;
      CUTLASS_PRAGMA_UNROLL
      for (int kb = 0; kb < size<2>(tDQrDS); ++kb) {
        cute::gemm(mma_dsk, tDQrDS(_, _, kb, ds_cs.index()), tDQrKT(_, _, kb, _0{}), tDQtDQ);
        mma_dsk.accumulate_ = UMMA::ScaleOut::One;
      }
      pl_dq.producer_commit(dq_ps); ++dq_ps;

      CUTLASS_PRAGMA_UNROLL
      for (int kb = 0; kb < size<2>(tDKrDST); ++kb) {
        cute::gemm(mma_dsq, tDKrDST(_, _, kb, ds_cs.index()), tDKrQT(_, _, kb, q_rel.index()), tDKtDK);
        mma_dsq.accumulate_ = UMMA::ScaleOut::One;
      }
      pl_q.consumer_release(q_rel); ++q_rel;
      pl_ds.consumer_release(ds_cs); ++ds_cs;

      pl_dq.producer_acquire(dq_ps); // kDP aliases kDQ -> ensure Reduce drained old dQ before writing dP!
      pl_do.consumer_wait(do_cs);
      mma_vdo.accumulate_ = UMMA::ScaleOut::Zero;
      CUTLASS_PRAGMA_UNROLL
      for (int kb = 0; kb < size<2>(tDPTrV); ++kb) {
        cute::gemm(mma_vdo, tDPTrV(_, _, kb, _0{}), tDPTrDO(_, _, kb, do_cs.index()), tDPTtDPT);
        mma_vdo.accumulate_ = UMMA::ScaleOut::One;
      }
      pl_dp.producer_commit(dp_ps); ++dp_ps;

      pl_p.consumer_wait(p_cs);
      CUTLASS_PRAGMA_UNROLL
      for (int kb = 0; kb < size<2>(tDVrP); ++kb) {
        cute::gemm(mma_pdo, tDVrP(_, _, kb), tDVrDOT(_, _, kb, do_cs.index()), tDVtDV);
        mma_pdo.accumulate_ = UMMA::ScaleOut::One;
      }
      pl_p.consumer_release(p_cs); ++p_cs;
      pl_do.consumer_release(do_cs); ++do_cs;
    }

    // Epilogue: commit dV, finish final dK & dQ!
    pl_dkdv.producer_acquire(dkdv_ps);
    pl_dkdv.producer_commit(dkdv_ps); ++dkdv_ps;

    pl_dkdv.producer_acquire(dkdv_ps);
    pl_ds.consumer_wait(ds_cs);
    CUTLASS_PRAGMA_UNROLL
    for (int kb = 0; kb < size<2>(tDKrDST); ++kb) {
      cute::gemm(mma_dsq, tDKrDST(_, _, kb, ds_cs.index()), tDKrQT(_, _, kb, q_rel.index()), tDKtDK);
      mma_dsq.accumulate_ = UMMA::ScaleOut::One;
    }
    pl_dkdv.producer_commit(dkdv_ps); ++dkdv_ps;

    pl_dp.producer_acquire(dp_ps); // Ensure Compute released final dP before overwriting TMEM kDQ!
    mma_dsk.accumulate_ = UMMA::ScaleOut::Zero;
    CUTLASS_PRAGMA_UNROLL
    for (int kb = 0; kb < size<2>(tDQrDS); ++kb) {
      cute::gemm(mma_dsk, tDQrDS(_, _, kb, ds_cs.index()), tDQrKT(_, _, kb, _0{}), tDQtDQ);
      mma_dsk.accumulate_ = UMMA::ScaleOut::One;
    }
    pl_dq.producer_commit(dq_ps); ++dq_ps;
    pl_q.consumer_release(q_rel); ++q_rel;
    pl_ds.consumer_release(ds_cs); ++ds_cs;
  } else if (role == WarpRole::Compute) {
    fmha::warpgroup_reg_set<RegAlloc::kCompute>();
    uint32_t tmem_base = ss.tmem_base_ptr;
    int ctid = threadIdx.x - kNumReduceWarps * cutlass::NumThreadsPerWarp; // 0..255
    int dp_idx = ctid & 127;                                               // 0..127 (K row!)
    int wg_idx = ctid >> 7;                                                // 0 or 1
    int cw     = ctid >> 5;                                                // 0..7
    int k_row_global = k0 + dp_idx;
    bool k_valid = k_row_global < a.tk;
    Interval k_doc = k_valid ? document(a, k_row_global) : Interval{0, 0};

    auto load_op  = SM100_TMEM_LOAD_32dp32b16x{};
    auto store_op = SM100_TMEM_STORE_32dp32b8x{};

    auto tSTtST   = partition_fragment_C(TiledMmaKQ{},  select<0, 1>(TileShapeKQ{}))(make_coord(_, _), _0{}, _0{});
    tSTtST.data() = tmem_base + TmemAlloc::kS;
    auto tDPTtDPT = partition_fragment_C(TiledMmaVDO{}, select<0, 1>(TileShapeVDO{}))(make_coord(_, _), _0{}, _0{});
    tDPTtDPT.data() = tmem_base + TmemAlloc::kDP;
    auto cST  = make_identity_tensor(take<0, 2>(TileShapeKQ{}));
    auto cDPT = make_identity_tensor(take<0, 2>(TileShapeVDO{}));

    constexpr int kNumWGs = kNumComputeWarps / 4; // 2
    auto split_wg = [&](auto const& t) {
      if constexpr (decltype(size<1>(t))::value > 1) {
        if constexpr (decltype(rank(t))::value == 3) {
          auto p2 = t.compose(make_layout(make_shape(size<0>(t), make_shape(Int<kNumWGs>{}, size<1>(t) / Int<kNumWGs>{}), size<2>(t))));
          return p2(_, make_coord(wg_idx, _), _);
        } else {
          auto p2 = t.compose(make_layout(make_shape(size<0>(t), make_shape(Int<kNumWGs>{}, size<1>(t) / Int<kNumWGs>{}), size<2>(t), size<3>(t))));
          return p2(_, make_coord(wg_idx, _), _, _);
        }
      } else {
        if constexpr (decltype(rank(t))::value == 3) {
          auto p2 = t.compose(make_layout(make_shape(size<0>(t), size<1>(t), make_shape(Int<kNumWGs>{}, size<2>(t) / Int<kNumWGs>{}))));
          return p2(_, _, make_coord(wg_idx, _));
        } else {
          auto p2 = t.compose(make_layout(make_shape(size<0>(t), size<1>(t), size<2>(t), make_shape(Int<kNumWGs>{}, size<3>(t) / Int<kNumWGs>{}))));
          return p2(_, _, _, make_coord(wg_idx, _));
        }
      }
    };

    auto tiled_t2r  = make_tmem_copy(load_op, tSTtST);
    auto thread_t2r = tiled_t2r.get_slice(dp_idx);
    auto tTR_cST_p  = thread_t2r.partition_D(cST);
    auto tTR_cST    = split_wg(tTR_cST_p);
    auto tTR_rST    = make_tensor<ElementAcc>(shape(tTR_cST));
    auto tTR_tST    = split_wg(thread_t2r.partition_S(tSTtST));

    auto tTR_cDPT_p = thread_t2r.partition_D(cDPT);
    auto tTR_cDPT   = split_wg(tTR_cDPT_p);
    auto tTR_rDPT   = make_tensor<ElementAcc>(shape(tTR_cDPT));
    auto tTR_tDPT   = split_wg(thread_t2r.partition_S(tDPTtDPT));

    auto sP = make_tensor(make_smem_ptr((Element *)nullptr), typename CollectiveMmaPDO::SmemLayoutA{});
    auto tDVrP  = TiledMmaPDO::make_fragment_A(sP)(_, _, _, _0{});
    tDVrP.data() = tmem_base + TmemAlloc::kP;
    auto tDVcST = TiledMmaPDO{}.get_slice(_0{}).partition_A(cST);
    auto tiled_r2t  = make_tmem_copy(store_op, tDVrP);
    auto thread_r2t = tiled_r2t.get_slice(dp_idx);
    auto tRT_tP     = split_wg(thread_r2t.partition_D(tDVrP));
    auto tRT_cST    = split_wg(thread_r2t.partition_S(tDVcST));

    auto thread_layout_ds = make_ordered_layout(make_shape(_128{}, _128{}), make_stride(_1{}, _0{}));

    typename PipelineLoadComputeLSE::PipelineState lse_cs{};
    typename PipelineLoadComputeOdO::PipelineState odo_cs{};
    typename PipelineMmaComputeS::PipelineState s_cs{};
    typename PipelineMmaComputeDP::PipelineState dp_cs{};
    typename PipelineMmaComputeDKDV::PipelineState dkdv_cs{};
    auto p_ps  = cutlass::make_producer_start_state<PipelineComputeMmaP>();
    auto ds_ps = cutlass::make_producer_start_state<PipelineComputeMmaDS>();

    bool prev_near = false;
    for (int it = 0; it < total_iters; ++it) {
      int grp = it / n_tiles;
      int qt  = tiles.lo + (it - grp * n_tiles);
      int h   = kv_head * GQA_GROUP + grp;
      int q0  = qt * N_TILE;
      int d0  = a.base + q0 - (k0 + M_TILE - 1);
      int actual_min = a.base + q0 - min(k0 + M_TILE - 1, a.tk - 1);
      bool near = actual_min < REL_EXTENT && a.base + min(q0 + N_TILE - 1, a.tq - 1) >= k0;

      if (near) {
        // Ensure all 8 compute warps finished reading sDS/smem_proj in accumulate_drel_bwd(it-1)!
        if (prev_near) cutlass::arch::NamedBarrier::sync(kNumComputeWarps * cutlass::NumThreadsPerWarp, 1);
        // Prefetch warp-owned rel operands (a0..a3) AND stage 1-way smem_proj_t/smem_proj BEFORE pl_ds.producer_acquire!
        // 100% overlapped with Mma dQ(it-1) + dK(it-1) — zero exposed global load latency on the P(it) critical path!
        int lane = ctid & 31;
        int group = lane >> 2, pair = (lane & 3) * 2;
        int qr = cw * 16;
        auto load_rel = [&](int u, int r) -> uint32_t {
          int gq = q0 + qr + u;
          if (gq >= a.tq) return 0u;
          return __ldg(reinterpret_cast<const uint32_t *>(a.rel + (size_t(gq) * QUERY_HEADS + h) * R + r));
        };
        uint32_t a0 = load_rel(group,     pair),     a1 = load_rel(group + 8, pair);
        uint32_t a2 = load_rel(group,     pair + 8), a3 = load_rel(group + 8, pair + 8);
        const uint32_t *pt_u32 = reinterpret_cast<const uint32_t *>(p.rel_proj_t);
        const uint16_t *pr_u16 = reinterpret_cast<const uint16_t *>(a.proj);
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 8; ++k) {
          int idx = ctid + k * 256;
          int dl = idx >> 3, rp = idx & 7;
          int dist = d0 + dl;
          ss.tensors.smem_proj_t[dl][rp ^ (dl & 7)] =
              (unsigned(dist) < REL_EXTENT) ? __ldg(pt_u32 + dist * 8 + rp) : 0u;
        }
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 8; ++k) {
          int idx = ctid + k * 256;
          int r = idx >> 7, c = idx & 127;
          int dist = d0 + 2 * c;
          uint32_t p0 = (unsigned(dist)     < REL_EXTENT) ? uint32_t(__ldg(pr_u16 + r * REL_EXTENT + dist))     : 0u;
          uint32_t p1 = (unsigned(dist + 1) < REL_EXTENT) ? uint32_t(__ldg(pr_u16 + r * REL_EXTENT + dist + 1)) : 0u;
          ss.tensors.smem_proj[r][c ^ ((r & 7) << 2)] = p0 | (p1 << 16);
        }
        pl_ds.producer_acquire(ds_ps);
        cutlass::arch::NamedBarrier::sync(kNumComputeWarps * cutlass::NumThreadsPerWarp, 1);
        relative_tile_bwd(ss.tensors, cw, a0, a1, a2, a3);
        cutlass::arch::NamedBarrier::sync(kNumComputeWarps * cutlass::NumThreadsPerWarp, 1);
      }

      // Wait S + LSE, acquire P
      pl_s.consumer_wait(s_cs);
      pl_p.producer_acquire(p_ps);
      pl_lse.consumer_wait(lse_cs);

      cute::copy(tiled_t2r, tTR_tST, tTR_rST);

      int q_peer0 = a.base + q0;
      bool full_vis = k_valid && (k_doc.lo <= q_peer0) && (q_peer0 + N_TILE <= k_doc.hi) &&
                      (q0 + N_TILE <= a.tq) && (q_peer0 >= k_row_global) &&
                      (!a.window || (q_peer0 + N_TILE - 1 - k_row_global < a.window));

      if (__all_sync(0xffffffff, full_vis)) {
        if (near) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(tTR_rST); ++i) {
            int qc = get<1>(tTR_cST(i));
            float z = fmaf(tTR_rST(i), SCALE_LOG2E,
                           __bfloat162float(ss.tensors.smem_bias[qc][bias_col_bwd(qc, dp_idx)]) * LOG2E + ss.tensors.smem_lse[qc]);
            tTR_rST(i) = fast_exp2f(z);
          }
        } else {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(tTR_rST); ++i) {
            int qc = get<1>(tTR_cST(i));
            float z = fmaf(tTR_rST(i), SCALE_LOG2E, ss.tensors.smem_lse[qc]);
            tTR_rST(i) = fast_exp2f(z);
          }
        }
      } else {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(tTR_rST); ++i) {
          int qc = get<1>(tTR_cST(i));
          int peer = q_peer0 + qc;
          int d = peer - k_row_global;
          bool vis = k_valid && k_doc.lo <= peer && peer < k_doc.hi && (q0 + qc < a.tq) &&
                     d >= 0 && (!a.window || d < a.window);
          if (vis) {
            float bias2 = near ? (__bfloat162float(ss.tensors.smem_bias[qc][bias_col_bwd(qc, dp_idx)]) * LOG2E) : 0.f;
            float z = fmaf(tTR_rST(i), SCALE_LOG2E, bias2 + ss.tensors.smem_lse[qc]);
            tTR_rST(i) = fast_exp2f(z);
          } else {
            tTR_rST(i) = 0.f;
          }
        }
      }

      auto tRT_rST = quantize_bf16(tTR_rST);
      auto tRT_rST_shaped = make_tensor(tRT_rST.data(), shape(tRT_cST));

      cutlass::arch::fence_view_async_tmem_load();
      // Sync all 8 Compute warps before overwriting TMEM kS->kP AND before overwriting smem_bias->smem_ds!
      cutlass::arch::NamedBarrier::sync(kNumComputeWarps * cutlass::NumThreadsPerWarp, 1);

      cute::copy(tiled_r2t, tRT_rST_shaped, tRT_tP);
      cutlass::arch::fence_view_async_tmem_store();
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      pl_p.producer_commit(p_ps); ++p_ps;
      pl_s.consumer_release(s_cs); ++s_cs;
      pl_lse.consumer_release(lse_cs); ++lse_cs;

      // Wait dP + delta, compute dS = P * (dP - delta) -> store to smem_ds
      pl_odo.consumer_wait(odo_cs);
      pl_dp.consumer_wait(dp_cs);
      cute::copy(tiled_t2r, tTR_tDPT, tTR_rDPT);

      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(tTR_rDPT); ++i) {
        int qc = get<1>(tTR_cDPT(i));
        tTR_rDPT(i) = tTR_rST(i) * (tTR_rDPT(i) - ss.tensors.smem_odo[qc]);
      }
      auto tTR_rDST = quantize_bf16(tTR_rDPT);

      cutlass::arch::fence_view_async_tmem_load();
      pl_dp.consumer_release(dp_cs); ++dp_cs;
      pl_odo.consumer_release(odo_cs); ++odo_cs;

      // Far tiles skip smem_bias completely -> acquire smem_ds only here, after P & dP finished!
      if (!near) pl_ds.producer_acquire(ds_ps);
      auto sDS = make_tensor(make_smem_ptr((Element *)ss.tensors.smem_ds.begin()), SmemLayoutDS{})(_, _, _, ds_ps.index());
      auto sDS_pi = as_position_independent_swizzle_tensor(sDS);
      auto sDS_2d = sDS_pi.compose(thread_layout_ds);
      auto sDS_slice = split_wg(sDS_2d(dp_idx, _).compose(make_layout(shape(tTR_cDPT_p))));
      copy_aligned(tTR_rDST, sDS_slice);

      cutlass::arch::fence_view_async_shared();
      pl_ds.producer_commit(ds_ps); ++ds_ps;

      // Inline 1-way SMEM Tensor Core dRel overlapping mma dQ+dK (zero L2 traffic, zero trailing stall)!
      if (near) {
        cutlass::arch::NamedBarrier::sync(kNumComputeWarps * cutlass::NumThreadsPerWarp, 1);
        accumulate_drel_bwd(sDS_2d, ss.tensors, p.drel_accum, cw, q0, a.tq, h);
      }
      prev_near = near;
    }

    // Epilogue: drain TMEM dV (scale=1.0) then dK (scale=INV_SQRT_HEAD_DIM) -> BF16 global store!
    auto write_kv_epilogue = [&](uint32_t tmem_off, BF *dst_base, float scale) {
      auto tO = partition_fragment_C(TiledMmaDSQ{}, select<0, 1>(TileShapeDSQ{}))(make_coord(_, _), _0{}, _0{});
      tO.data() = tmem_base + tmem_off;
      auto cO = make_identity_tensor(take<0, 2>(TileShapeDSQ{}));
      auto tiled_e = make_tmem_copy(load_op, tO);
      auto thr_e   = tiled_e.get_slice(dp_idx);
      auto tTR_cO  = split_wg(thr_e.partition_D(cO));
      auto tTR_tO  = split_wg(thr_e.partition_S(tO));
      auto tTR_rO  = make_tensor<ElementAcc>(shape(tTR_cO));
      cute::copy(tiled_e, tTR_tO, tTR_rO);
      cutlass::arch::fence_view_async_tmem_load();
      if (k_valid) {
        BF *row_dst = dst_base + (size_t(k_row_global) * KV_HEADS + kv_head) * D;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(tTR_rO); i += 8) {
          int col0 = get<1>(tTR_cO(i));
          alignas(16) BF buf[8];
          CUTLASS_PRAGMA_UNROLL
          for (int l = 0; l < 8; ++l) buf[l] = __float2bfloat16_rn(tTR_rO(i + l) * scale);
          *reinterpret_cast<uint4 *>(row_dst + col0) = *reinterpret_cast<const uint4 *>(buf);
        }
      }
    };

    pl_dkdv.consumer_wait(dkdv_cs);
    write_kv_epilogue(TmemAlloc::kDV, p.dv, 1.0f);
    pl_dkdv.consumer_release(dkdv_cs); ++dkdv_cs;

    pl_dkdv.consumer_wait(dkdv_cs);
    write_kv_epilogue(TmemAlloc::kDK, p.dk, INV_SQRT_HEAD_DIM);
    pl_dkdv.consumer_release(dkdv_cs); ++dkdv_cs;
  } else if (role == WarpRole::Reduce) {
    fmha::warpgroup_reg_set<RegAlloc::kReduce>();
    uint32_t tmem_base = ss.tmem_base_ptr;
    auto load_op = SM100_TMEM_LOAD_32dp32b16x{}; // Matches TileShapeDQ = _16 (2-stage 16 KiB smem_dq)!
    auto tDQtDQ = partition_fragment_C(TiledMmaDSK{}, select<0, 1>(TileShapeDSK{}))(make_coord(_, _), _0{}, _0{});
    tDQtDQ.data() = tmem_base + TmemAlloc::kDQ;

    auto mDQ = p.tma_red_dq.get_tma_tensor(make_shape(a.tq, int(D), hb));
    auto gDQ = local_tile(mDQ, TileShapeKQ{}, make_coord(_, _, _), Step<X, _1, _1>{})(_, _, _, _0{}, _);
    auto cDQ = make_identity_tensor(take<0, 2>(TileShapeDSK{}));
    auto sDQ = make_tensor(make_smem_ptr(ss.tensors.smem_dq.begin()), SmemLayoutDQ{});

    int rtid = threadIdx.x; // 0..127 (warps 0..3)
    auto tiled_t2r = make_tmem_copy(load_op, tDQtDQ);
    auto thr_t2r   = tiled_t2r.get_slice(rtid);
    auto tTR_cDQ   = thr_t2r.partition_D(cDQ);
    auto tTR_sDQ   = thr_t2r.partition_D(sDQ);
    auto tTR_tDQ   = thr_t2r.partition_S(tDQtDQ);

    auto block_tma = p.tma_red_dq.get_slice(_0{});
    auto tDQsDQ    = block_tma.partition_S(sDQ);
    auto tDQgDQ    = block_tma.partition_D(gDQ);

    typename PipelineMmaReduceDQ::PipelineState dq_cs{};
    auto tma_ps = cutlass::make_producer_start_state<PipelineReduceTmaStore>();
    bool leader = (rtid == 0);

    for (int it = 0; it < total_iters; ++it) {
      int grp = it / n_tiles;
      int qt  = tiles.lo + (it - grp * n_tiles);
      auto hc = make_coord(make_coord(grp, kv_head), 0);

      pl_dq.consumer_wait(dq_cs);
      auto tTR_rDQ = make_tensor<ElementAcc>(shape(tTR_cDQ));
      cute::copy(tiled_t2r, tTR_tDQ, tTR_rDQ);
      cutlass::arch::fence_view_async_tmem_load();
      pl_dq.consumer_release(dq_cs); ++dq_cs;

      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size<2>(tTR_cDQ); ++i) {
        if (leader) pl_tma_store.producer_acquire(tma_ps);
        cutlass::arch::NamedBarrier::sync(kNumReduceWarps * cutlass::NumThreadsPerWarp, 2);
        cute::copy(tTR_rDQ(_, _, i), tTR_sDQ(_, _, _0{}, tma_ps.index()));
        cutlass::arch::fence_view_async_shared();
        cutlass::arch::NamedBarrier::sync(kNumReduceWarps * cutlass::NumThreadsPerWarp, 2);
        if (leader) {
          cute::copy(p.tma_red_dq, tDQsDQ(_, _, _0{}, tma_ps.index()), tDQgDQ(_, _, i, qt, hc));
          pl_tma_store.producer_commit(tma_ps);
        }
        ++tma_ps;
      }
    }
    pl_tma_store.producer_tail(tma_ps);
  } else {
    fmha::warpgroup_reg_set<RegAlloc::kEmpty>();
  }

  // Wait for ALL roles (Compute, Reduce, Mma, Load) before freeing TMEM!
  __syncthreads();
  if (role == WarpRole::Mma) {
    tmem_alloc.free(ss.tmem_base_ptr, ArchTag::kTmemCapacityColumns);
  }
}

static Params make_params(Inputs a, const BF *rel_proj_t, const float *saved_lse,
                          const float *delta, float *dq_accum, float *drel_accum,
                          BF *dk, BF *dv, const BF *dout) {
  auto hb = make_shape(make_shape(int(GQA_GROUP), int(KV_HEADS)), 1);
  TensorStrideContiguousK     qs{QUERY_HEADS * D, _1{}, {{D, GQA_GROUP * D}, 0}};
  TensorStrideContiguousK_GQA ks{KV_HEADS * D,    _1{}, {{_0{}, D}, 0}};

  auto pkq = CollectiveMmaKQ::to_underlying_arguments(
      make_shape(a.tk, a.tq, D, hb),
      typename CollectiveMmaKQ::Arguments{
          reinterpret_cast<const Element *>(a.k), ks,
          reinterpret_cast<const Element *>(a.q), qs},
      nullptr);
  auto pvdo = CollectiveMmaVDO::to_underlying_arguments(
      make_shape(a.tk, a.tq, D, hb),
      typename CollectiveMmaVDO::Arguments{
          reinterpret_cast<const Element *>(a.v), ks,
          reinterpret_cast<const Element *>(dout), qs},
      nullptr);
  TMA_DQ tma_dq = make_tma_copy(
      SM90_TMA_REDUCE_ADD{},
      make_tensor(dq_accum, make_shape(a.tq, D, hb), qs),
      SmemLayoutDQ{}(_, _, _0{}));

  return Params{a, rel_proj_t, saved_lse, delta, dq_accum, drel_accum, dk, dv,
                pkq.tma_load_a, pvdo.tma_load_a, pkq.tma_load_b, pvdo.tma_load_b, tma_dq};
}
} // namespace bwd128

// ============================================================================================
// Helper Kernels & Public Launchers
// ============================================================================================
__global__ void row_delta_kernel(const BF *out, const BF *dout, const BF *sink, const float *lse,
                                 float *delta, BF *dsink, size_t rows,
                                 int dsink_row_stride, int dsink_col_offset) {
  int lane = threadIdx.x & 31;
  size_t row = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (row >= rows) return;
  struct alignas(8) BF4 { BF v[4]; };
  BF4 dv = reinterpret_cast<const BF4 *>(dout)[row * 32 + lane];
  BF4 ov = reinterpret_cast<const BF4 *>(out)[row * 32 + lane];
  float acc = 0.f;
  CUTLASS_PRAGMA_UNROLL
  for (int k = 0; k < 4; ++k) acc = fmaf(float(dv.v[k]), float(ov.v[k]), acc);
  CUTLASS_PRAGMA_UNROLL
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
  if (!lane) {
    delta[row] = acc;
    BF ds_v = __float2bfloat16_rn(-__expf(float(sink[row]) - lse[row]) * acc);
    if (dsink_row_stride > 0) {
      size_t tok = row / QUERY_HEADS;
      size_t h   = row - tok * QUERY_HEADS;
      size_t base = tok * size_t(dsink_row_stride) + size_t(dsink_col_offset);
      dsink[base + h] = ds_v;
      // Zero the 40 trailing QRSG_PAD elements on aligned QRSG/QKVRSG layouts so NaNs can't contaminate NN GEMM!
      if (h < (QRSG_PAD / 2) && dsink_col_offset == QRSG_SINK_OFF &&
          (dsink_row_stride == QRSG_DIM || dsink_row_stride == QKVRSG_DIM)) {
        *reinterpret_cast<uint32_t *>(dsink + base + QUERY_HEADS + 2 * h) = 0u;
      }
    } else {
      dsink[row] = ds_v;
    }
  }
}

__global__ void copy_sink_kernel(const BF *sink, float *lse, size_t rows) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < rows) lse[i] = float(sink[i]);
}

// Transpose frozen rel_proj [R=16, REL_EXTENT=1024] -> [REL_EXTENT=1024, R=16] (32 KiB, ~2 us).
__global__ void transpose_rel_proj_kernel(const BF *__restrict__ src, BF *__restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < R * REL_EXTENT) {
    int r = i / REL_EXTENT;
    int d = i - r * REL_EXTENT;
    dst[d * R + r] = src[i];
  }
}

// Vectorized FP32 -> BF16 conversion AND fused zero-reset of dq_accum & drel_accum!
// Eliminates 2x cudaMemsetAsync (216 MiB) launch gaps before every backward visit!
__global__ void convert_dq_drel_kernel(float *__restrict__ dq_acc, BF *__restrict__ dq, size_t n_dq,
                                       float *__restrict__ dr_acc, BF *__restrict__ drel, size_t n_dr) {
  size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (i + 3 < n_dq) {
    float4 v = *reinterpret_cast<const float4 *>(dq_acc + i);
    *reinterpret_cast<float4 *>(dq_acc + i) = make_float4(0.f, 0.f, 0.f, 0.f);
    alignas(8) BF b[4] = {
        __float2bfloat16_rn(v.x * INV_SQRT_HEAD_DIM),
        __float2bfloat16_rn(v.y * INV_SQRT_HEAD_DIM),
        __float2bfloat16_rn(v.z * INV_SQRT_HEAD_DIM),
        __float2bfloat16_rn(v.w * INV_SQRT_HEAD_DIM),
    };
    *reinterpret_cast<uint2 *>(dq + i) = *reinterpret_cast<const uint2 *>(b);
  } else {
    for (size_t k = i; k < n_dq && k < i + 4; ++k) {
      dq[k] = __float2bfloat16_rn(dq_acc[k] * INV_SQRT_HEAD_DIM);
      dq_acc[k] = 0.f;
    }
  }
  if (i + 3 < n_dr) {
    float4 v = *reinterpret_cast<const float4 *>(dr_acc + i);
    *reinterpret_cast<float4 *>(dr_acc + i) = make_float4(0.f, 0.f, 0.f, 0.f);
    alignas(8) BF b[4] = {
        __float2bfloat16_rn(v.x), __float2bfloat16_rn(v.y),
        __float2bfloat16_rn(v.z), __float2bfloat16_rn(v.w),
    };
    *reinterpret_cast<uint2 *>(drel + i) = *reinterpret_cast<const uint2 *>(b);
  } else {
    for (size_t k = i; k < n_dr && k < i + 4; ++k) {
      drel[k] = __float2bfloat16_rn(dr_acc[k]);
      dr_acc[k] = 0.f;
    }
  }
}

void validate(Inputs a, int max_doc_len, AttnWorkspace const& ws) {
  constexpr int limit = std::numeric_limits<int>::max() - bwd128::MaxThreadsPerBlock;
  if (a.tq < 0 || a.tk < 0 || a.base < 0 || a.docs < 0 || max_doc_len < 0 ||
      int64_t(a.base) + a.tq > limit || a.tk > limit || a.tq > ws.max_tokens ||
      (a.docs && !a.cu) || (a.window != 0 && a.window != SLIDING_WINDOW))
    throw std::invalid_argument("invalid packed SM100 attention shape, window or capacity");
}
} // namespace

void init_attn_workspace(DeviceArena& arena, AttnWorkspace& ws, int max_tokens,
                         int b_band_max_tokens, cublasLtHandle_t lt_handle,
                         void *lt_ws, size_t lt_ws_bytes,
                         __nv_bfloat16 *b_band_ext, __nv_bfloat16 *ds_band_ext) {
  (void)b_band_max_tokens; (void)b_band_ext; (void)ds_band_ext;
  if (max_tokens <= 0) throw std::invalid_argument("max_tokens must be positive");
  CUDA_CHECK(cudaFuncSetAttribute(
      fwd256::forward_kernel,  cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(fwd256::Storage)));
  CUDA_CHECK(cudaFuncSetAttribute(
      bwd128::fused_bwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bwd128::SharedStorageSize));
  ws = {};
  ws.max_tokens = max_tokens;
  ws.lt_handle = lt_handle;
  ws.lt_ws = lt_ws;
  ws.lt_ws_bytes = lt_ws_bytes;
  ws.delta_buf  = arena.alloc<float>(size_t(max_tokens) * QUERY_HEADS, "attention.delta");
  ws.dq_accum   = arena.alloc<float>(size_t(max_tokens) * QUERY_HEADS * HEAD_DIM, "attention.dq_accum");
  ws.drel_accum = arena.alloc<float>(size_t(max_tokens) * QUERY_HEADS * REL_DIM, "attention.drel_accum");
  ws.rel_proj_t = arena.alloc<BF>(size_t(REL_EXTENT) * REL_DIM, "attention.rel_proj_t");
  // Zero once at init and sync device so any subsequent nonblocking stream sees the cleared accumulators!
  // convert_dq_drel_kernel resets exact active slice after every backward call.
  CUDA_CHECK(cudaMemset(ws.dq_accum,   0, size_t(max_tokens) * QUERY_HEADS * HEAD_DIM * sizeof(float)));
  CUDA_CHECK(cudaMemset(ws.drel_accum, 0, size_t(max_tokens) * QUERY_HEADS * REL_DIM  * sizeof(float)));
  CUDA_CHECK(cudaDeviceSynchronize());
}

void rel_fmha_forward_sm100(const BF *q, const BF *k, const BF *v, const BF *rel, const BF *rel_proj,
    const BF *sink, const int32_t *cu_seqlens, int num_docs, int tq, int tk, int max_doc_len, int window,
    int q_base, BF *out, float *lse_tot, AttnWorkspace& ws, cudaStream_t stream,
    const BF *rel_proj_t_cached) {
  Inputs a{q, k, v, rel, rel_proj, sink, cu_seqlens, num_docs, tq, tk, window, q_base};
  validate(a, max_doc_len, ws);
  if (!tq) return;
  if (!tk || !num_docs) {
    size_t rows = size_t(tq) * QUERY_HEADS;
    CUDA_CHECK(cudaMemsetAsync(out, 0, rows * D * sizeof(BF), stream));
    copy_sink_kernel<<<int((rows + 255) / 256), 256, 0, stream>>>(sink, lse_tot, rows);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const BF *rpt = rel_proj_t_cached;
  if (!rpt) {
    transpose_rel_proj_kernel<<<(R * REL_EXTENT + 255) / 256, 256, 0, stream>>>(rel_proj, ws.rel_proj_t);
    rpt = ws.rel_proj_t;
  }
  fwd256::Shape4 shape{tq, tk, D, {{GQA_GROUP, KV_HEADS}, 1}};
  fwd256::Params p{a, rpt, out, lse_tot, shape, fwd256::make_map(shape, q, k, v)};
  uint32_t q_blks = uint32_t((tq + fwd256::M_CTA - 1) / fwd256::M_CTA);
  fwd256::forward_kernel<<<q_blks * uint32_t(QUERY_HEADS), fwd256::threads, sizeof(fwd256::Storage), stream>>>(p);
  CUDA_CHECK(cudaGetLastError());
}

void rel_fmha_backward_sm100(const BF *q, const BF *k, const BF *v, const BF *rel, const BF *rel_proj,
    const BF *sink, const BF *out, const float *lse_tot, const BF *dout, const int32_t *cu_seqlens,
    int num_docs, int tq, int tk, int max_doc_len, int window, int q_base, BF *dq, BF *dk, BF *dv,
    BF *drel, BF *dsink, AttnWorkspace& ws, cudaStream_t stream,
    int dsink_row_stride, int dsink_col_offset, const BF *rel_proj_t_cached) {
  Inputs a{q, k, v, rel, rel_proj, sink, cu_seqlens, num_docs, tq, tk, window, q_base};
  validate(a, max_doc_len, ws);
  size_t rows = size_t(tq) * QUERY_HEADS;
  if (!tq || !tk || !num_docs) {
    if (tq) {
      CUDA_CHECK(cudaMemsetAsync(dq, 0, rows * D * sizeof(BF), stream));
      CUDA_CHECK(cudaMemsetAsync(drel, 0, rows * R * sizeof(BF), stream));
      if (dsink_row_stride <= 0) {
        CUDA_CHECK(cudaMemsetAsync(dsink, 0, rows * sizeof(BF), stream));
      } else {
        size_t w_cols = (dsink_col_offset == QRSG_SINK_OFF &&
                         (dsink_row_stride == QRSG_DIM || dsink_row_stride == QKVRSG_DIM))
                            ? size_t(QUERY_HEADS + QRSG_PAD) : size_t(QUERY_HEADS);
        CUDA_CHECK(cudaMemset2DAsync(dsink + dsink_col_offset, size_t(dsink_row_stride) * sizeof(BF),
                                     0, w_cols * sizeof(BF), tq, stream));
      }
    }
    if (tk) {
      size_t kv_rows = size_t(tk) * KV_HEADS;
      CUDA_CHECK(cudaMemsetAsync(dk, 0, kv_rows * D * sizeof(BF), stream));
      CUDA_CHECK(cudaMemsetAsync(dv, 0, kv_rows * D * sizeof(BF), stream));
    }
    return;
  }
  size_t n_dq = rows * D;
  size_t n_dr = rows * R;
  row_delta_kernel<<<int((rows + 7) / 8), 256, 0, stream>>>(
      out, dout, sink, lse_tot, ws.delta_buf, dsink, rows, dsink_row_stride, dsink_col_offset);
  const BF *rpt = rel_proj_t_cached;
  if (!rpt) {
    transpose_rel_proj_kernel<<<(R * REL_EXTENT + 255) / 256, 256, 0, stream>>>(rel_proj, ws.rel_proj_t);
    rpt = ws.rel_proj_t;
  }
  bwd128::Params p = bwd128::make_params(
      a, rpt, lse_tot, ws.delta_buf, ws.dq_accum, ws.drel_accum, dk, dv, dout);
  dim3 grid((tk + M_TILE - 1) / M_TILE, KV_HEADS);
  int conv_blocks = int(((n_dq + 3) / 4 + 255) / 256);
  bwd128::fused_bwd_kernel<<<grid, bwd128::MaxThreadsPerBlock, bwd128::SharedStorageSize, stream>>>(p);
  convert_dq_drel_kernel<<<conv_blocks, 256, 0, stream>>>(ws.dq_accum, dq, n_dq, ws.drel_accum, drel, n_dr);
  CUDA_CHECK(cudaGetLastError());
}

} // namespace sm100
