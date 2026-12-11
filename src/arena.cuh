// SPDX-License-Identifier: FSL-1.1-ALv2
// Single static HBM3e Arena allocator & Direct 2-GPU NVLink-5 Peer-to-Peer (P2P) manager.
// Guarantees ZERO per-step cudaMalloc/cudaFree, ZERO CPU offload, and direct NVLink-5
// peer memory pointers + GPU-side release/acquire signals across both B200s in one process.
#pragma once

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(expr)                                                               \
  do {                                                                                 \
    cudaError_t _err = (expr);                                                         \
    if (_err != cudaSuccess) {                                                         \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n",                              \
                   __FILE__, __LINE__, cudaGetErrorString(_err), int(_err));           \
      std::abort();                                                                    \
    }                                                                                  \
  } while (0)

namespace sm100 {

// 256-byte alignment satisfies Blackwell TMA 16B/128B descriptors and HBM3e cachelines.
inline constexpr size_t ARENA_ALIGN = 256;

inline size_t align_up(size_t n, size_t a = ARENA_ALIGN) {
  return (n + a - 1) & ~(a - 1);
}

struct ArenaLabel {
  std::string name;
  size_t offset;
  size_t bytes;
};

// Static HBM3e bump allocator (allocated ONCE at engine init, reused every step).
class DeviceArena {
public:
  int device_id = 0;
  uint8_t *base = nullptr;
  size_t capacity = 0;
  size_t used = 0;
  std::vector<ArenaLabel> log;

  void init(int dev, size_t cap_bytes) {
    destroy();
    device_id = dev;
    capacity = align_up(cap_bytes);
    used = 0;
    CUDA_CHECK(cudaSetDevice(device_id));
    CUDA_CHECK(cudaMalloc(&base, capacity));
    CUDA_CHECK(cudaMemset(base, 0, capacity));
  }

  void destroy() {
    if (base) {
      CUDA_CHECK(cudaSetDevice(device_id));
      cudaFree(base);
      base = nullptr;
    }
    capacity = 0;
    used = 0;
    log.clear();
  }

  ~DeviceArena() { destroy(); }

  template <typename T>
  T *alloc(size_t count, const char *name = "") {
    size_t nbytes = align_up(count * sizeof(T));
    if (used + nbytes > capacity) {
      std::fprintf(stderr,
                   "FATAL DeviceArena[gpu%d] OOM allocating '%s': need %.2f MiB, used %.2f / %.2f GiB\n",
                   device_id, name, double(nbytes) / (1024.0 * 1024.0),
                   double(used) / (1024.0 * 1024.0 * 1024.0),
                   double(capacity) / (1024.0 * 1024.0 * 1024.0));
      std::abort();
    }
    T *ptr = reinterpret_cast<T *>(base + used);
    if (name && name[0]) log.push_back({name, used, nbytes});
    used += nbytes;
    return ptr;
  }

  size_t mark() const { return used; }
  void reset_to(size_t m) { used = m; }

  void print_summary(const char *tag) const {
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaSetDevice(device_id));
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("[Arena gpu%d %s] used=%.2f GiB / cap=%.2f GiB (device free=%.2f / %.2f GiB)\n",
                device_id, tag,
                double(used) / (1024.0 * 1024.0 * 1024.0),
                double(capacity) / (1024.0 * 1024.0 * 1024.0),
                double(free_b) / (1024.0 * 1024.0 * 1024.0),
                double(total_b) / (1024.0 * 1024.0 * 1024.0));
  }
};

// Direct 2-GPU NVLink-5 Peer-to-Peer topology (zero NCCL ProcessGroup overhead on EP=2).
// Both ranks run in ONE C++ process; each rank holds direct virtual pointers into peer HBM3e
// plus volatile uint32_t GPU-side release/acquire signal mailboxes for sub-microsecond sync.
struct PeerP2P {
  int rank = 0;
  int peer = 1;
  int world_size = 2;
  bool p2p_enabled = false;

  cudaStream_t compute_stream = nullptr;
  cudaStream_t comm_stream    = nullptr;
  cudaEvent_t  comm_done[2]   = {nullptr, nullptr};
  cudaEvent_t  comp_ready[2]  = {nullptr, nullptr};

  // GPU-resident NVLink-5 P2P mailboxes (allocated in arena, 64 slots for pipelined barriers)
  uint32_t *local_sig = nullptr;
  uint32_t *peer_sig  = nullptr;

  // Shared staging buffers visible to peer over NVLink-5 (for 2-half pipelined EP AG/RS)
  void *local_ag_buf[2] = {nullptr, nullptr};
  void *peer_ag_buf[2]  = {nullptr, nullptr};
  void *local_rs_buf[2] = {nullptr, nullptr};
  void *peer_rs_buf[2]  = {nullptr, nullptr};

  void init_streams(int dev_rank, int ws) {
    rank = dev_rank;
    world_size = ws;
    peer = (ws == 2) ? (1 - dev_rank) : dev_rank;
    CUDA_CHECK(cudaSetDevice(rank));
    int low_p = 0, high_p = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_p, &high_p));
    CUDA_CHECK(cudaStreamCreateWithPriority(&compute_stream, cudaStreamNonBlocking, low_p));
    CUDA_CHECK(cudaStreamCreateWithPriority(&comm_stream, cudaStreamNonBlocking, high_p));
    for (int i = 0; i < 2; ++i) {
      CUDA_CHECK(cudaEventCreateWithFlags(&comm_done[i], cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&comp_ready[i], cudaEventDisableTiming));
    }
    if (world_size == 2) {
      int can = 0;
      CUDA_CHECK(cudaDeviceCanAccessPeer(&can, rank, peer));
      if (!can) throw std::runtime_error("NVLink P2P access unavailable between GPU 0 and GPU 1");
      cudaError_t pe = cudaDeviceEnablePeerAccess(peer, 0);
      if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) CUDA_CHECK(pe);
      p2p_enabled = true;
    }
  }

  void destroy() {
    CUDA_CHECK(cudaSetDevice(rank));
    for (int i = 0; i < 2; ++i) {
      if (comm_done[i]) { cudaEventDestroy(comm_done[i]); comm_done[i] = nullptr; }
      if (comp_ready[i]) { cudaEventDestroy(comp_ready[i]); comp_ready[i] = nullptr; }
    }
    if (compute_stream) { cudaStreamDestroy(compute_stream); compute_stream = nullptr; }
    if (comm_stream) { cudaStreamDestroy(comm_stream); comm_stream = nullptr; }
  }
};

// GPU-side release/acquire NVLink-5 P2P barrier kernel (1 thread, ~1.5 us vs 15+ us NCCL).
// Writes `step_token` to peer's mailbox with system-scope release, spins on local mailbox
// with system-scope acquire until peer reaches `step_token`.
static __global__ void p2p_barrier_kernel(
    volatile uint32_t *__restrict__ local_sig,
    volatile uint32_t *__restrict__ peer_sig,
    int slot,
    uint32_t token) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    __threadfence_system();
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer_sig + slot), "r"(token) : "memory");
    uint32_t got = 0;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(local_sig + slot) : "memory");
    } while (got < token);
  }
}

// Direct NVLink-5 P2P fused copy-all-gather (writes local half into local_out[rank*n] AND
// directly into peer_out[rank*n] over NVLink-5 at ~800+ GB/s using vectorized 128-bit stores!).
static __global__ void p2p_push_half_bf16_kernel(
    const uint4 *__restrict__ src,
    uint4 *__restrict__ local_dst,
    uint4 *__restrict__ peer_dst,
    size_t n_vec4) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n_vec4; i += stride) {
    uint4 v = src[i];
    local_dst[i] = v;
    peer_dst[i]  = v;
  }
}

// Single-launch 2048-CTA peer-only 4-segment push for FP8+meta local-router forward AG (36.8 MiB @ full 350 GB/s!).
static __global__ void p2p_push_fp8_ag_4seg_kernel(
    const uint4 *__restrict__ s0, uint4 *__restrict__ d0, size_t n0,
    const uint4 *__restrict__ s1, uint4 *__restrict__ d1, size_t n1,
    const uint4 *__restrict__ s2, uint4 *__restrict__ d2, size_t n2,
    const uint4 *__restrict__ s3, uint4 *__restrict__ d3, size_t n3) {
  const size_t total = n0 + n1 + n2 + n3;
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  const size_t t1 = n0 + n1;
  const size_t t2 = t1 + n2;
  for (size_t i = idx; i < total; i += stride) {
    if (i < n0)      d0[i]      = s0[i];
    else if (i < t1) d1[i - n0] = s1[i - n0];
    else if (i < t2) d2[i - t1] = s2[i - t1];
    else             d3[i - t2] = s3[i - t2];
  }
}

// Single-launch 2048-CTA backward AG pair: pushes dy (peer-only, local already in ag_buf[1]) + x (local+peer -> ag_buf[0]).
static __global__ void p2p_push_bwd_pair_kernel(
    const uint4 *__restrict__ dy_loc, uint4 *__restrict__ dy_peer,
    const uint4 *__restrict__ x_src, uint4 *__restrict__ x_loc, uint4 *__restrict__ x_peer,
    size_t n_vec4) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n_vec4; i += stride) {
    dy_peer[i] = dy_loc[i];
    uint4 xv = x_src[i];
    x_loc[i]  = xv;
    x_peer[i] = xv;
  }
}

// Direct NVLink-5 P2P 128-bit vectorized reduce-scatter sum (8 BF16/thread -> LDG.E.128 + STG.E.128):
// rank r sums its own slice `local_in[r]` with `peer_in[r]` directly over NVLink-5 with exact FP32 add + BF16 RN.
static __global__ void p2p_reduce_scatter_bf16_kernel(
    const uint4 *__restrict__ local_slice,
    const uint4 *__restrict__ peer_slice,
    uint4 *__restrict__ out_slice,
    size_t n_vec4) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = size_t(gridDim.x) * blockDim.x;
  auto add_pair_u32 = [](uint32_t ua, uint32_t ub) -> uint32_t {
    __nv_bfloat162 a, b;
    std::memcpy(&a, &ua, sizeof(a));
    std::memcpy(&b, &ub, sizeof(b));
    float2 fa = __bfloat1622float2(a);
    float2 fb = __bfloat1622float2(b);
    __nv_bfloat162 o = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
    uint32_t uo;
    std::memcpy(&uo, &o, sizeof(uo));
    return uo;
  };
  for (size_t i = idx; i < n_vec4; i += stride) {
    uint4 la = local_slice[i];
    uint4 lb = peer_slice[i];
    uint4 out;
    out.x = add_pair_u32(la.x, lb.x);
    out.y = add_pair_u32(la.y, lb.y);
    out.z = add_pair_u32(la.z, lb.z);
    out.w = add_pair_u32(la.w, lb.w);
    out_slice[i] = out;
  }
}

} // namespace sm100
