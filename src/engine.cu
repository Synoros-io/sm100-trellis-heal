// SPDX-License-Identifier: FSL-1.1-ALv2
// Stage 2 Full 2x NVIDIA B200 Single-Process Direct NVLink-5 P2P Training & Evaluation Engine.
// Zero PyTorch, zero Python runtime loop, zero CPU offload, zero NCCL ProcessGroup.

#include "engine.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace sm100 {

namespace {

// ---- Exact IEEE-754 Half (F16) -> Float32 Conversion for Box-12 b5c Dense Scales -----------
inline float f16_to_f32(uint16_t h) {
  uint32_t s = uint32_t(h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x03FFu;
  uint32_t f = 0;
  if (e == 0) {
    if (m != 0) {
      e = 1;
      while ((m & 0x0400u) == 0) { m <<= 1; --e; }
      m &= 0x03FFu;
      f = s | ((e + 112u) << 23) | (m << 13);
    } else {
      f = s;
    }
  } else if (e == 31u) {
    f = s | 0x7F800000u | (m << 13);
  } else {
    f = s | ((e + 112u) << 23) | (m << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, 4);
  return out;
}

inline double now_sec() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

inline void mkdir_p(const std::string &path) {
  std::string cur;
  for (size_t i = 0; i < path.size(); ++i) {
    cur.push_back(path[i]);
    if (path[i] == '/' && cur.size() > 1) ::mkdir(cur.c_str(), 0700);
  }
  if (!cur.empty()) ::mkdir(cur.c_str(), 0700);
}

// Convert any host safetensors tensor (F32 / BF16 / F16) into a flat FP32 vector.
std::vector<float> read_tensor_f32(const st::SafeTensorsFile &sf, const std::string &name) {
  const auto &inf = sf.info(name);
  size_t n = inf.numel();
  std::vector<float> out(n);
  if (inf.dtype == "F32") {
    std::memcpy(out.data(), sf.raw_ptr(name), n * 4);
  } else if (inf.dtype == "BF16") {
    const uint16_t *p = sf.ptr<uint16_t>(name);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
  } else if (inf.dtype == "F16") {
    const uint16_t *p = sf.ptr<uint16_t>(name);
    for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
  } else {
    throw std::runtime_error("read_tensor_f32: unsupported dtype " + inf.dtype + " for " + name);
  }
  return out;
}

// Convert any host safetensors tensor (BF16 / F32 / F16) into a flat uint16_t BF16 vector.
std::vector<uint16_t> read_tensor_bf16(const st::SafeTensorsFile &sf, const std::string &name) {
  const auto &inf = sf.info(name);
  size_t n = inf.numel();
  std::vector<uint16_t> out(n);
  if (inf.dtype == "BF16") {
    std::memcpy(out.data(), sf.raw_ptr(name), n * 2);
  } else if (inf.dtype == "F32") {
    const float *p = sf.ptr<float>(name);
    for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_rne(p[i]);
  } else if (inf.dtype == "F16") {
    const uint16_t *p = sf.ptr<uint16_t>(name);
    for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_rne(f16_to_f32(p[i]));
  } else {
    throw std::runtime_error("read_tensor_bf16: unsupported dtype " + inf.dtype + " for " + name);
  }
  return out;
}

// Decode Box-12 b5c dense matrix (I8 numbers [R, C] * F16 scales [R, C/G]) or `.raw` -> BF16 [R, C].
std::vector<uint16_t> decode_dense_matrix_bf16(const st::SafeTensorsFile &dsf, const std::string &tname) {
  if (dsf.has(tname + ".raw")) {
    return read_tensor_bf16(dsf, tname + ".raw");
  }
  const auto &n_inf = dsf.info(tname + ".numbers");
  const auto &s_inf = dsf.info(tname + ".scales");
  if (n_inf.shape.size() != 2 || s_inf.shape.size() != 2 || n_inf.shape[0] != s_inf.shape[0]) {
    throw std::runtime_error("decode_dense_matrix_bf16: bad shapes for " + tname);
  }
  const size_t rows = static_cast<size_t>(n_inf.shape[0]);
  const size_t cols = static_cast<size_t>(n_inf.shape[1]);
  const size_t groups = static_cast<size_t>(s_inf.shape[1]);
  if (groups == 0 || (cols % groups) != 0) {
    throw std::runtime_error("decode_dense_matrix_bf16: invalid groups for " + tname);
  }
  const size_t gsize = cols / groups;
  const int8_t *nums = dsf.ptr<int8_t>(tname + ".numbers");
  const uint16_t *sc_h = (s_inf.dtype == "F16") ? dsf.ptr<uint16_t>(tname + ".scales") : nullptr;
  const float *sc_f = (s_inf.dtype == "F32") ? dsf.ptr<float>(tname + ".scales") : nullptr;
  if (!sc_h && !sc_f) {
    throw std::runtime_error("decode_dense_matrix_bf16: unsupported scale dtype " + s_inf.dtype + " for " + tname);
  }

  std::vector<uint16_t> out(rows * cols);
  for (size_t r = 0; r < rows; ++r) {
    const int8_t *nr = nums + r * cols;
    uint16_t *orow = out.data() + r * cols;
    for (size_t g = 0; g < groups; ++g) {
      float sc = sc_h ? f16_to_f32(sc_h[r * groups + g]) : sc_f[r * groups + g];
      const size_t c0 = g * gsize;
      for (size_t j = 0; j < gsize; ++j) {
        orow[c0 + j] = f32_to_bf16_rne(static_cast<float>(nr[c0 + j]) * sc);
      }
    }
  }
  return out;
}

// Compute SHA-256 of an FP32 table buffer (matching heal/trellis.py:sha256_table).
std::string sha256_f32_vec(const std::vector<float> &v) {
  st::Sha256 h;
  h.update(v.data(), v.size() * sizeof(float));
  return h.hex_digest();
}

// ---- Tiny Device Kernels for Engine Control & P2P FP32 All-Reduce --------------------------

__global__ void assemble_loop_queries_kernel(
    const float *__restrict__ cp_q,    // [12, 2, 2304]
    const float *__restrict__ cp_kv_q, // [12, 2, 2304]
    float *__restrict__ out_q,         // [4, 2304] for one loop layer li_rel
    int li_rel) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= HIDDEN_SIZE) return;
  const float *qm = cp_q    + size_t(li_rel * 2) * HIDDEN_SIZE;
  const float *kv = cp_kv_q + size_t(li_rel * 2) * HIDDEN_SIZE;
  out_q[0 * HIDDEN_SIZE + c] = qm[0 * HIDDEN_SIZE + c]; // attn
  out_q[1 * HIDDEN_SIZE + c] = kv[0 * HIDDEN_SIZE + c]; // k
  out_q[2 * HIDDEN_SIZE + c] = kv[1 * HIDDEN_SIZE + c]; // v
  out_q[3 * HIDDEN_SIZE + c] = qm[1 * HIDDEN_SIZE + c]; // mlp
}

__global__ void scatter_loop_query_grads_kernel(
    const float *__restrict__ d_lq,      // [4, 2304] (0=attn, 1=k, 2=v, 3=mlp)
    float *__restrict__ d_cp_q_accum,    // [12, 2, 2304]
    float *__restrict__ d_cp_kv_accum,   // [12, 2, 2304]
    int li_rel) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= HIDDEN_SIZE) return;
  float *dqm = d_cp_q_accum  + size_t(li_rel * 2) * HIDDEN_SIZE;
  float *dkv = d_cp_kv_accum + size_t(li_rel * 2) * HIDDEN_SIZE;
  dqm[0 * HIDDEN_SIZE + c] += d_lq[0 * HIDDEN_SIZE + c];
  dkv[0 * HIDDEN_SIZE + c] += d_lq[1 * HIDDEN_SIZE + c];
  dkv[1 * HIDDEN_SIZE + c] += d_lq[2 * HIDDEN_SIZE + c];
  dqm[1 * HIDDEN_SIZE + c] += d_lq[3 * HIDDEN_SIZE + c];
}

__global__ void p2p_add_f32_kernel(float *__restrict__ dst, const float *__restrict__ peer_src, size_t n) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n; i += step) dst[i] += peer_src[i];
}

__global__ void bf16_copy_transpose_to_fp8_kernel(
    const __nv_bfloat16 *__restrict__ src, // [R, C]
    __nv_fp8_e4m3 *__restrict__ dst_f8,    // [R, C]
    __nv_fp8_e4m3 *__restrict__ dst_t_f8,  // [C, R] (optional)
    float inv_sc,
    int rows,
    int cols) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = size_t(rows) * cols;
  size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < total; i += step) {
    float v = __bfloat162float(src[i]) * inv_sc;
    __nv_fp8_e4m3 q(fminf(fmaxf(v, -E4M3_MAX), E4M3_MAX));
    dst_f8[i] = q;
    if (dst_t_f8) {
      int r = static_cast<int>(i / cols);
      int c = static_cast<int>(i - size_t(r) * cols);
      dst_t_f8[size_t(c) * rows + r] = q;
    }
  }
}

__global__ void f32_to_bf16_copy_kernel(const float *__restrict__ src, __nv_bfloat16 *__restrict__ dst, size_t n) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n; i += step) dst[i] = __float2bfloat16_rn(src[i]);
}

// ---- Direct NVLink-5 P2P Collectives (0 NCCL overhead) -------------------------------------

inline void p2p_barrier_gpu(RankEngine &re, int slot, cudaStream_t stream = nullptr) {
  if (re.world_size <= 1) return;
  re.p2p_step_token++;
  p2p_barrier_kernel<<<1, 1, 0, stream ? stream : re.p2p.compute_stream>>>(
      re.p2p.local_sig, re.p2p.peer_sig, slot, re.p2p_step_token);
}

inline void prof_start(RankEngine &re, cudaStream_t st) {
  if (!re.prof_active || re.prof_events.empty()) return;
  re.prof_count = 1;
  re.prof_dropped = 0;
  re.prof_buckets.clear();
  CUDA_CHECK(cudaEventRecord(re.prof_events[0], st));
}
inline void prof_mark(RankEngine &re, int bucket, cudaStream_t st) {
  if (!re.prof_active || re.prof_count <= 0) return;
  if (re.prof_count >= RankEngine::kProfMaxEvents) { re.prof_dropped++; return; }
  CUDA_CHECK(cudaEventRecord(re.prof_events[re.prof_count], st));
  re.prof_buckets.push_back(bucket);
  re.prof_count++;
}
inline void prof_print(const RankEngine &re, int step_1based, double wall_s) {
  if (!re.prof_active || re.prof_count <= 1) return;
  static const char *kNames[RankEngine::PROF_COUNT] = {
      "T_dm", "T_mg", "T_conv", "T_misc", "T_dense", "T_attn", "T_moe", "T_pre", "T_p2p",
      "Sf_dm", "Sf_mg", "Sf_conv", "Sf_misc", "Sf_dense", "Sf_attn", "Sf_moe", "Sf_pre", "Sf_p2p",
      "Sb_dm", "Sb_mg", "Sb_conv", "Sb_misc", "Sb_dense", "Sb_attn", "Sb_moe", "Sb_p2p",
      "Distill", "Opt", "Resnap", "Misc"};
  double sums[RankEngine::PROF_COUNT] = {};
  int counts[RankEngine::PROF_COUNT] = {};
  for (size_t i = 0; i < re.prof_buckets.size(); ++i) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, re.prof_events[i], re.prof_events[i + 1]));
    int b = re.prof_buckets[i];
    if (b >= 0 && b < RankEngine::PROF_COUNT) { sums[b] += double(ms); counts[b]++; }
  }
  double tot_ms = 0.0;
  for (int b = 0; b < RankEngine::PROF_COUNT; ++b) tot_ms += sums[b];
  std::printf("=== [StepProf step=%d rank0] GPU_total=%.3fs  wall=%.3fs  spans=%zu%s ===\n",
              step_1based, tot_ms * 1e-3, wall_s, re.prof_buckets.size(),
              re.prof_dropped > 0 ? " [WARNING: TRUNCATED]" : "");
  if (re.prof_dropped > 0) {
    std::printf("  [WARNING] dropped %d profiler spans (kProfMaxEvents=%d reached)!\n",
                re.prof_dropped, RankEngine::kProfMaxEvents);
  }
  double t_s = 0, sf_s = 0, sb_s = 0;
  for (int b = 0; b < RankEngine::PROF_COUNT; ++b) {
    if (b < 9) t_s += sums[b];
    else if (b < 18) sf_s += sums[b];
    else if (b < 26) sb_s += sums[b];
    if (counts[b] > 0) {
      std::printf("  %-10s : %7.3f s (%5.1f%%, n=%d, avg=%.3f ms)\n",
                  kNames[b], sums[b] * 1e-3, tot_ms > 0 ? (100.0 * sums[b] / tot_ms) : 0.0,
                  counts[b], sums[b] / counts[b]);
    }
  }
  std::printf("  Subtotals  : Teacher=%.3fs  StuFwd=%.3fs  StuBwd=%.3fs  Distill=%.3fs  Opt=%.3fs  Resnap=%.3fs  Misc=%.3fs\n",
              t_s * 1e-3, sf_s * 1e-3, sb_s * 1e-3,
              sums[RankEngine::PROF_DISTILL] * 1e-3, sums[RankEngine::PROF_OPT] * 1e-3,
              sums[RankEngine::PROF_RESNAP] * 1e-3, sums[RankEngine::PROF_MISC] * 1e-3);
}

inline void ep_push_fp8_ag_4seg(
    const void *s0, void *d0, size_t b0,
    const void *s1, void *d1, size_t b1,
    const void *s2, void *d2, size_t b2,
    const void *s3, void *d3, size_t b3, cudaStream_t stream) {
  const size_t n0 = b0 >> 4, n1 = b1 >> 4, n2 = b2 >> 4, n3 = b3 >> 4;
  const size_t total = n0 + n1 + n2 + n3;
  if (total == 0) return;
  int blks = static_cast<int>(std::min((total + 255) / 256, size_t(2048)));
  p2p_push_fp8_ag_4seg_kernel<<<blks, 256, 0, stream>>>(
      reinterpret_cast<const uint4 *>(s0), reinterpret_cast<uint4 *>(d0), n0,
      reinterpret_cast<const uint4 *>(s1), reinterpret_cast<uint4 *>(d1), n1,
      reinterpret_cast<const uint4 *>(s2), reinterpret_cast<uint4 *>(d2), n2,
      reinterpret_cast<const uint4 *>(s3), reinterpret_cast<uint4 *>(d3), n3);
}

inline void ep_all_gather_bf16(RankEngine &re, const __nv_bfloat16 *local_in, int t_local) {
  const size_t elems = size_t(t_local) * HIDDEN_SIZE;
  if (re.world_size == 1) {
    CUDA_CHECK(cudaMemcpyAsync(re.ep_ag_buf, local_in, elems * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, re.p2p.compute_stream));
    return;
  }
  // No entry barrier needed: previous visit's ep_reduce_scatter ended with barrier(2) AFTER both ranks
  // passed barrier(1) (finished reading ag_buf[0/1] in MoE), and ag_buf[0/1] are dedicated EP-only buffers.
  const size_t n_vec4 = elems >> 3; // 8 BF16 per uint4 (128-bit NVLink-5 burst!)
  const size_t half_off = size_t(re.rank) * elems;
  auto *local_dst = reinterpret_cast<uint4 *>(static_cast<__nv_bfloat16 *>(re.p2p.local_ag_buf[0]) + half_off);
  auto *peer_dst  = reinterpret_cast<uint4 *>(static_cast<__nv_bfloat16 *>(re.p2p.peer_ag_buf[0]) + half_off);
  int blks = static_cast<int>(std::min((n_vec4 + 255) / 256, size_t(2048)));
  p2p_push_half_bf16_kernel<<<blks, 256, 0, re.p2p.compute_stream>>>(
      reinterpret_cast<const uint4 *>(local_in), local_dst, peer_dst, n_vec4);
  p2p_barrier_gpu(re, 0);
}

// Fused 2-tensor EP all-gather for MoE backward: pushes local_a -> ag_buf[1] (dedicated ep_ag_buf1, dy_all)
// AND local_b -> ag_buf[0] (ep_ag_buf, x_all) with a single completion barrier (0 D2D copy!).
inline void ep_all_gather_pair_bf16(RankEngine &re, const __nv_bfloat16 *local_a_to_buf1,
                                    const __nv_bfloat16 *local_b_to_buf0, int t_local) {
  const size_t elems = size_t(t_local) * HIDDEN_SIZE;
  if (re.world_size == 1) {
    CUDA_CHECK(cudaMemcpyAsync(re.p2p.local_ag_buf[1], local_a_to_buf1, elems * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, re.p2p.compute_stream));
    CUDA_CHECK(cudaMemcpyAsync(re.p2p.local_ag_buf[0], local_b_to_buf0, elems * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, re.p2p.compute_stream));
    return;
  }
  const size_t n_vec4 = elems >> 3;
  const size_t half_off = size_t(re.rank) * elems;
  int blks = static_cast<int>(std::min((n_vec4 + 255) / 256, size_t(2048)));
  auto *la1 = reinterpret_cast<uint4 *>(static_cast<__nv_bfloat16 *>(re.p2p.local_ag_buf[1]) + half_off);
  auto *pa1 = reinterpret_cast<uint4 *>(static_cast<__nv_bfloat16 *>(re.p2p.peer_ag_buf[1])  + half_off);
  auto *la0 = reinterpret_cast<uint4 *>(static_cast<__nv_bfloat16 *>(re.p2p.local_ag_buf[0]) + half_off);
  auto *pa0 = reinterpret_cast<uint4 *>(static_cast<__nv_bfloat16 *>(re.p2p.peer_ag_buf[0])  + half_off);
  p2p_push_half_bf16_kernel<<<blks, 256, 0, re.p2p.compute_stream>>>(
      reinterpret_cast<const uint4 *>(local_a_to_buf1), la1, pa1, n_vec4);
  p2p_push_half_bf16_kernel<<<blks, 256, 0, re.p2p.compute_stream>>>(
      reinterpret_cast<const uint4 *>(local_b_to_buf0), la0, pa0, n_vec4);
  p2p_barrier_gpu(re, 0);
}

inline void ep_reduce_scatter_bf16_on_stream(RankEngine &re, __nv_bfloat16 *local_out, int t_local,
                                             cudaStream_t stream, size_t max_ctas = 2048) {
  const size_t elems = size_t(t_local) * HIDDEN_SIZE;
  if (re.world_size == 1) {
    CUDA_CHECK(cudaMemcpyAsync(local_out, re.ep_rs_buf, elems * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
    return;
  }
  p2p_barrier_gpu(re, 1, stream);
  const size_t half_off = size_t(re.rank) * elems;
  const auto *loc_slice  = reinterpret_cast<const uint4 *>(
      static_cast<const __nv_bfloat16 *>(re.p2p.local_rs_buf[0]) + half_off);
  const auto *peer_slice = reinterpret_cast<const uint4 *>(
      static_cast<const __nv_bfloat16 *>(re.p2p.peer_rs_buf[0]) + half_off);
  const size_t n_vec4 = elems >> 3;
  int blks = static_cast<int>(std::min((n_vec4 + 255) / 256, max_ctas));
  p2p_reduce_scatter_bf16_kernel<<<blks, 256, 0, stream>>>(
      loc_slice, peer_slice, reinterpret_cast<uint4 *>(local_out), n_vec4);
  // Barrier guarantees both ranks finished reading rs_buf AND (via barrier 1) finished reading ag_buf[0/1].
  p2p_barrier_gpu(re, 2, stream);
}

inline void ep_reduce_scatter_bf16(RankEngine &re, __nv_bfloat16 *local_out, int t_local) {
  ep_reduce_scatter_bf16_on_stream(re, local_out, t_local, re.p2p.compute_stream, 2048);
}

// Note: comm_stream 24-CTA overlap was tombstoned (regressed Sf_p2p/Sb_p2p +0.75s & stole SMs from 2-SM dw_dn/dw_gu).

inline void p2p_allreduce_sum_f32(RankEngine &re, float *peer_p2p_f32_buf, float *buf, size_t n) {
  if (re.world_size <= 1 || n == 0) return;
  constexpr size_t CHUNK = 262144;
  cudaStream_t st = re.p2p.compute_stream;
  for (size_t off = 0; off < n; off += CHUNK) {
    size_t c = std::min(CHUNK, n - off);
    CUDA_CHECK(cudaMemcpyAsync(re.p2p_f32_buf, buf + off, c * sizeof(float), cudaMemcpyDeviceToDevice, st));
    p2p_barrier_gpu(re, 3);
    int blks = static_cast<int>(std::min((c + 255) / 256, size_t(1024)));
    p2p_add_f32_kernel<<<blks, 256, 0, st>>>(buf + off, peer_p2p_f32_buf, c);
    p2p_barrier_gpu(re, 4);
  }
}

// ---- Helper: Decode All Student Box-12 Experts -> Shared FP8 Bank Once Per Step ------------

void decode_student_experts_fp8(RankEngine &re) {
  cudaStream_t st = re.p2p.compute_stream;
  for (int l = 0; l < NUM_LAYERS; ++l) {
    for (int bi = 0; bi < 4; ++bi) {
      if (re.trellis_gu[l][bi].num_experts > 0) {
        decode_trellis_bucket_fp8(
            re.trellis_gu[l][bi], re.student_experts[l].w13_f8, re.student_experts[l].w13_sc,
            st, /*split_gate_up=*/true);
      }
      if (re.trellis_dn[l][bi].num_experts > 0) {
        decode_trellis_bucket_fp8(
            re.trellis_dn[l][bi], re.student_experts[l].w2_f8, re.student_experts[l].w2_sc,
            st, /*split_gate_up=*/false);
      }
    }
  }
}

void refresh_trellis_lut_intervals(RankEngine &re) {
  cudaStream_t st = re.p2p.compute_stream;
  for (int bi = 0; bi < 4; ++bi) {
    const int n = static_cast<int>(re.trellis_tables[bi].numel);
    std::vector<float> h_tbl(n), h_lo, h_hi;
    CUDA_CHECK(cudaMemcpyAsync(h_tbl.data(), re.trellis_tables[bi].master_f32, size_t(n) * 4,
                               cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    compute_nearest_lut_intervals_host(h_tbl.data(), n, h_lo, h_hi);
    CUDA_CHECK(cudaMemcpyAsync(re.trellis_lut_lo[bi], h_lo.data(), size_t(n) * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(re.trellis_lut_hi[bi], h_hi.data(), size_t(n) * 4, cudaMemcpyHostToDevice, st));
    // Synchronize before h_lo/h_hi vectors destruct at end of loop iteration (5-bit LUT is 256 KiB!).
    CUDA_CHECK(cudaStreamSynchronize(st));
  }
}

void refresh_loop_queries(RankEngine &re) {
  cudaStream_t st = re.p2p.compute_stream;
  int blks = (HIDDEN_SIZE + 255) / 256;
  for (int r = 0; r < LOOP_CORE_LAYERS; ++r) {
    assemble_loop_queries_kernel<<<blks, 256, 0, st>>>(
        re.cross_pass_queries.master_f32, re.cross_pass_kv_queries.master_f32,
        re.loop_q_scratch[r], r);
  }
}

// Atomic write + fsync helper for text manifests (SHA256SUMS, checkpoint_meta.json).
void write_text_atomic_fsync(const std::string &dst_path, const std::string &body) {
  std::string tmp_path = dst_path + ".tmp";
  int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) throw std::runtime_error("open failed for " + tmp_path);
  const char *p = body.data();
  size_t left = body.size();
  while (left > 0) {
    ssize_t n = ::write(fd, p, left);
    if (n <= 0) {
      ::close(fd);
      ::unlink(tmp_path.c_str());
      throw std::runtime_error("write failed for " + tmp_path);
    }
    p += n;
    left -= size_t(n);
  }
  if (::fsync(fd) != 0) {
    ::close(fd);
    ::unlink(tmp_path.c_str());
    throw std::runtime_error("fsync failed for " + tmp_path);
  }
  ::close(fd);
  if (::rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
    ::unlink(tmp_path.c_str());
    throw std::runtime_error("rename failed for " + dst_path);
  }
}

// Swap master_f32 <-> ema_f32 across all Phase 3 continuous params (tables, scales, controllers,
// sconv, queries) and refresh BF16 mirrors, loop queries, and FP8 expert bank.
void swap_ema_params(RankEngine &re) {
  cudaStream_t st = re.p2p.compute_stream;
  for (TrainableParam *p : re.all_continuous_params) {
    if (!p->ema_f32) continue;
    std::swap(p->master_f32, p->ema_f32);
    if (p->bf16) {
      int blks = static_cast<int>(std::min((p->numel + 255) / 256, size_t(1024)));
      f32_to_bf16_copy_kernel<<<blks, 256, 0, st>>>(p->master_f32, p->bf16, p->numel);
    }
  }
  for (int bi = 0; bi < 4; ++bi) {
    for (int l = 0; l < NUM_LAYERS; ++l) {
      if (re.trellis_gu[l][bi].num_experts > 0) {
        re.trellis_gu[l][bi].table = re.trellis_tables[bi].master_f32;
        re.trellis_gu[l][bi].scale = re.trellis_scale_gu[l][bi].master_f32;
      }
      if (re.trellis_dn[l][bi].num_experts > 0) {
        re.trellis_dn[l][bi].table = re.trellis_tables[bi].master_f32;
        re.trellis_dn[l][bi].scale = re.trellis_scale_dn[l][bi].master_f32;
      }
    }
  }
  refresh_loop_queries(re);
  decode_student_experts_fp8(re);
}

// ---- Helper: Allocate & Upload One Continuous TrainableParam -------------------------------

// RAII guard guaranteeing EMA <-> master swap is ALWAYS restored even if eval/export throws!
struct EmaSwapGuard {
  RankEngine &re;
  bool active = false;
  EmaSwapGuard(RankEngine &r, bool enable) : re(r), active(enable) {
    if (active) swap_ema_params(re);
  }
  void restore() {
    if (active) {
      active = false;
      CUDA_CHECK(cudaSetDevice(re.device_id));
      swap_ema_params(re);
      CUDA_CHECK(cudaStreamSynchronize(re.p2p.compute_stream));
    }
  }
  ~EmaSwapGuard() {
    if (active) {
      active = false;
      try {
        cudaSetDevice(re.device_id);
        swap_ema_params(re);
        cudaStreamSynchronize(re.p2p.compute_stream);
      } catch (...) {}
    }
  }
};

void alloc_trainable_param(
    RankEngine &re,
    TrainableParam &p,
    const std::string &hf_name,
    const std::vector<float> &init_f32,
    float lr_base,
    float l2_lambda,
    bool is_replicated,
    bool need_bf16_mirror,
    bool need_opt_state,
    bool need_ema,
    const std::vector<float> *anchor_base_f32 = nullptr) {
  p.name = hf_name;
  p.numel = init_f32.size();
  p.lr_base = lr_base;
  p.l2_lambda = l2_lambda;
  p.is_replicated = is_replicated;
  p.master_f32 = re.arena.alloc<float>(p.numel, hf_name.c_str());
  CUDA_CHECK(cudaMemcpy(p.master_f32, init_f32.data(), p.numel * sizeof(float), cudaMemcpyHostToDevice));
  if (need_bf16_mirror) {
    p.bf16 = re.arena.alloc<__nv_bfloat16>(p.numel, (hf_name + ".bf16").c_str());
    std::vector<uint16_t> bf(p.numel);
    for (size_t i = 0; i < p.numel; ++i) bf[i] = f32_to_bf16_rne(init_f32[i]);
    CUDA_CHECK(cudaMemcpy(p.bf16, bf.data(), p.numel * 2, cudaMemcpyHostToDevice));
  }
  if (need_opt_state) {
    p.grad_f32 = re.arena.alloc<float>(p.numel, (hf_name + ".grad").c_str());
    p.m_f32    = re.arena.alloc<float>(p.numel, (hf_name + ".m").c_str());
    p.v_f32    = re.arena.alloc<float>(p.numel, (hf_name + ".v").c_str());
    if (l2_lambda > 0.0f) {
      const std::vector<float> &anc = (anchor_base_f32 != nullptr) ? *anchor_base_f32 : init_f32;
      if (anc.size() != p.numel) throw std::runtime_error("anchor_base_f32 size mismatch for " + hf_name);
      p.anchor_f32 = re.arena.alloc<float>(p.numel, (hf_name + ".anchor").c_str());
      CUDA_CHECK(cudaMemcpy(p.anchor_f32, anc.data(), p.numel * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (need_ema) {
      p.ema_f32 = re.arena.alloc<float>(p.numel, (hf_name + ".ema").c_str());
      CUDA_CHECK(cudaMemcpy(p.ema_f32, init_f32.data(), p.numel * sizeof(float), cudaMemcpyHostToDevice));
    }
    re.all_continuous_params.push_back(&p);
  }
}

// ---- Forward One Visit (Shared Logic for Teacher no_grad & Student train/eval) -------------

struct VisitFlowBuffers {
  // Block & cross-pass residual buffers for a full 48-visit forward pass (matches reference/model.py:390-415).
  __nv_bfloat16 *cur_h     = nullptr; // current hidden [T, 2304]
  __nv_bfloat16 *next_h    = nullptr; // output hidden [T, 2304]
  __nv_bfloat16 *B_emb     = nullptr; // embed_norm(embed(ids)) (blocks[0], appended at L0 boundary!)
  __nv_bfloat16 *B0        = nullptr; // h_after_L5 (input to L6, appended at L6 boundary)
  __nv_bfloat16 *B1_p[3]   = {};      // h_after_L11 for pass 0, 1, 2 (appended at L12 boundary)
  __nv_bfloat16 *end_p[2]  = {};      // h_after_L17 for pass 0, 1
  __nv_bfloat16 *B2        = nullptr; // h_after_L17 pass 2 (input to L18, appended at L18 boundary)
};

// Returns block source pointers BEFORE layer `l` of pass `p`, plus `n_blk` (exact match to reference/model.py).
inline void gather_blocks_for_visit(
    int visit, const VisitFlowBuffers &fb, const __nv_bfloat16 *blks_out[4], int &n_blk,
    const __nv_bfloat16 *prev_out[2], int &n_prev) {
  const VisitSpec vs = visit_spec(visit);
  n_blk = 0;
  n_prev = 0;
  if (vs.layer == 0) {
    // L0: before boundary -> blocks = []; after boundary -> blocks = [B_emb]
  } else if (vs.layer < 6) {
    // Prelude L1..L5: blocks = [B_emb]
    blks_out[n_blk++] = fb.B_emb;
  } else if (vs.layer < 18) {
    // Loop core L6..L17 (pass = 0, 1, 2):
    //   L6: before boundary -> [B_emb]; after boundary -> [B_emb, B0]
    //   L7..11: [B_emb, B0]
    //   L12: before boundary -> [B_emb, B0]; after boundary -> [B_emb, B0, B1_p[pass]]
    //   L13..17: [B_emb, B0, B1_p[pass]]
    blks_out[n_blk++] = fb.B_emb;
    if (vs.layer > 6)  blks_out[n_blk++] = fb.B0;
    if (vs.layer > 12) blks_out[n_blk++] = fb.B1_p[vs.pass];
    if (vs.has_msg) {
      // reference/model.py:400: prev_pass = (blocks[pre_nblk + 1:], hidden) = ([B1_p[pass-1]], end_p[pass-1])
      prev_out[0] = fb.B1_p[vs.pass - 1];
      prev_out[1] = fb.end_p[vs.pass - 1];
      n_prev = 2;
    }
  } else {
    // Coda L18..L23:
    //   L18: before boundary -> [B_emb, B0, B1_p[2]]; after boundary -> [B_emb, B0, B1_p[2], B2]
    blks_out[n_blk++] = fb.B_emb;
    blks_out[n_blk++] = fb.B0;
    blks_out[n_blk++] = fb.B1_p[2];
    if (vs.layer > 18) blks_out[n_blk++] = fb.B2;
  }
}

void run_visit_forward(
    RankEngine &re,
    int visit,
    bool is_teacher,
    VisitActivations *act,
    bool use_tq_kv,
    int kv_k_bits,
    int kv_v_bits,
    int kv_prefix_keep,
    bool all_valid,
    int t,
    int num_docs,
    int max_doc_len,
    int q_base,
    const __nv_bfloat16 *hidden_in,
    const VisitFlowBuffers &fb,
    __nv_bfloat16 *hidden_out,
    bool eval_bf16_moe = false,
    __nv_bfloat16 *eval_w13_bf16 = nullptr,
    __nv_bfloat16 *eval_w2_bf16 = nullptr) {
  const VisitSpec vs = visit_spec(visit);
  const int l = vs.layer;
  const bool is_glob = vs.is_global;
  const bool has_msg = vs.has_msg;
  const bool is_bnd  = is_block_boundary(l);
  cudaStream_t st = re.p2p.compute_stream;

  const LayerDenseWeights      &dw = is_teacher ? re.teacher_dense[l] : re.student_dense[l];
  const LayerSharedFrozen      &sf = re.shared_frozen[l];
  const LayerTeacherContinuous &tc = re.teacher_cont[l];
  const LayerTrainable         &tr = re.trainable[l];

  const float *attn_q_w  = is_teacher ? tc.attn_query : tr.attn_query.master_f32;
  const float *mlp_q_w   = is_teacher ? tc.mlp_query  : tr.mlp_query.master_f32;
  const float *attn_sc_w = is_teacher ? tc.attn_sconv : tr.attn_sconv.master_f32;
  const float *mlp_sc_w  = is_teacher ? tc.mlp_sconv  : tr.mlp_sconv.master_f32;
  const float *loop_q_w  = (has_msg)
      ? (is_teacher ? re.teacher_loop_q_scratch[vs.loop_rel] : re.loop_q_scratch[vs.loop_rel])
      : nullptr;

  if (act) {
    CUDA_CHECK(cudaMemcpyAsync(act->hidden_in, hidden_in, size_t(t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
  }

  const __nv_bfloat16 *blks[4] = {};
  const __nv_bfloat16 *prev_s[2] = {};
  int n_blk = 0, n_prev = 0;
  gather_blocks_for_visit(visit, fb, blks, n_blk, prev_s, n_prev);

  // ---- 1. Pre-Attention (Fused DepthMix+RMSNorm or DepthMix+L2-Tiled MessageGate) ----
  // qi/ki/vi are transient only (raw projections are saved directly instead of attn_in_{q,k,v}!).
  // Use dead scratch buffers strictly disjoint from tmp_dm_out & tmp_msg_out.
  __nv_bfloat16 *qi = re.tmp_gated;
  __nv_bfloat16 *ki = (is_glob || has_msg) ? re.tmp_att_wo  : qi;
  __nv_bfloat16 *vi = (is_glob || has_msg) ? re.tmp_exp_out : qi;

  const int PB_DM    = is_teacher ? RankEngine::PROF_T_DM    : RankEngine::PROF_SF_DM;
  const int PB_MG    = is_teacher ? RankEngine::PROF_T_MG    : RankEngine::PROF_SF_MG;
  const int PB_CONV  = is_teacher ? RankEngine::PROF_T_CONV  : RankEngine::PROF_SF_CONV;
  const int PB_MISC  = is_teacher ? RankEngine::PROF_T_MISC  : RankEngine::PROF_SF_MISC;
  const int PB_DENSE = is_teacher ? RankEngine::PROF_T_DENSE : RankEngine::PROF_SF_DENSE;
  const int PB_ATTN  = is_teacher ? RankEngine::PROF_T_ATTN  : RankEngine::PROF_SF_ATTN;
  const int PB_MOE   = is_teacher ? RankEngine::PROF_T_MOE   : RankEngine::PROF_SF_MOE;
  const int PB_PRE   = is_teacher ? RankEngine::PROF_T_PRE   : RankEngine::PROF_SF_PRE;
  const int PB_P2P   = is_teacher ? RankEngine::PROF_T_P2P   : RankEngine::PROF_SF_P2P;

  if (l == 0) {
    rms_norm_fwd_sm100(hidden_in, sf.attn_norm, t, HIDDEN_SIZE, qi, act ? act->rn_q_ir : nullptr, st);
    prof_mark(re, PB_MISC, st);
  } else {
    const __nv_bfloat16 *cur_s[MAX_DEPTH_SOURCES];
    for (int i = 0; i < n_blk; ++i) cur_s[i] = blks[i];
    cur_s[n_blk] = hidden_in;
    const int n_cur = n_blk + 1;
    const int nq_dm = is_glob ? 3 : 1;
    const int s_attn = act ? act->dm_attn_stride : n_cur;
    if (has_msg) {
      __nv_bfloat16 *dm_dst = re.tmp_dm_out;
      depth_mix_fwd_sm100(attn_q_w, cur_s, n_cur, nq_dm, t, dm_dst,
                          act ? act->dm_attn_w : nullptr, act ? act->dm_attn_ir : nullptr, st, s_attn);
      const __nv_bfloat16 *mx[3] = {
        dm_dst,
        is_glob ? (dm_dst + size_t(t) * HIDDEN_SIZE) : dm_dst,
        is_glob ? (dm_dst + size_t(2) * t * HIDDEN_SIZE) : dm_dst
      };
      const int s_msg = act ? act->dm_msg_stride : n_prev;
      depth_mix_fwd_sm100(loop_q_w, prev_s, n_prev, 3, t, re.tmp_msg_out,
                          act ? act->dm_msg_a_w : nullptr, act ? act->dm_msg_a_ir : nullptr, st, s_msg);
      prof_mark(re, PB_DM, st);
      const float *nws[3] = {
        is_glob ? sf.q_input_norm : sf.attn_norm,
        is_glob ? sf.k_input_norm : sf.attn_norm,
        is_glob ? sf.v_input_norm : sf.attn_norm
      };
      __nv_bfloat16 *dsts[3] = {qi, ki, vi};
      for (int c = 0; c < 3; ++c) {
        const __nv_bfloat16 *cd = is_teacher ? tc.ctrl_down[c] : tr.ctrl_down[c].bf16;
        const __nv_bfloat16 *cf = is_teacher ? tc.ctrl_fg[c]   : tr.ctrl_fg[c].bf16;
        message_gate_fwd_sm100(
            mx[c], re.tmp_msg_out + size_t(c) * t * HIDDEN_SIZE,
            cd, cf, nws[c], t, dsts[c],
            act ? act->mg_lr[c]  : nullptr,
            act ? act->mg_irx[c] : nullptr,
            act ? act->mg_irm[c] : nullptr,
            act ? act->mg_iry[c] : nullptr,
            re.fws, st);
      }
      prof_mark(re, PB_MG, st);
    } else if (!is_glob) {
      const float *nws[1] = {sf.attn_norm};
      __nv_bfloat16 *outs[1] = {qi};
      float *rns[1] = {act ? act->rn_q_ir : nullptr};
      depth_mix_rms_fwd_sm100(attn_q_w, cur_s, nws, n_cur, 1, t, outs,
                              act ? act->dm_attn_w : nullptr, act ? act->dm_attn_ir : nullptr, rns, st, s_attn);
      prof_mark(re, PB_DM, st);
    } else {
      const float *nws[3] = {sf.q_input_norm, sf.k_input_norm, sf.v_input_norm};
      __nv_bfloat16 *outs[3] = {qi, ki, vi};
      float *rns[3] = {act ? act->rn_q_ir : nullptr, act ? act->rn_k_ir : nullptr, act ? act->rn_v_ir : nullptr};
      depth_mix_rms_fwd_sm100(attn_q_w, cur_s, nws, n_cur, 3, t, outs,
                              act ? act->dm_attn_w : nullptr, act ? act->dm_attn_ir : nullptr, rns, st, s_attn);
      prof_mark(re, PB_DM, st);
    }
  }

  // ---- 2. Attention Projections + Fused Split/L2-Clip(Q, Rel) + Direct Save (0 bwd replay GEMMs!) ----
  __nv_bfloat16 *q_raw_dst   = act ? act->q_raw   : nullptr;
  __nv_bfloat16 *rel_raw_dst = act ? act->rel_raw : nullptr;
  __nv_bfloat16 *sink_dst    = act ? act->sink    : re.tmp_sink;
  __nv_bfloat16 *gate_dst    = act ? act->gate    : re.tmp_gate;
  __nv_bfloat16 *k_raw_dst   = act ? act->k_raw   : re.tmp_k_raw;
  __nv_bfloat16 *v_raw_dst   = act ? act->v_raw   : re.tmp_v_raw;
  __nv_bfloat16 *k_dyn_dst   = (act && is_glob) ? act->k_dyn : re.tmp_k_dyn;
  __nv_bfloat16 *v_dyn_dst   = (act && is_glob) ? act->v_dyn : re.tmp_v_dyn;

  for (int c0 = 0; c0 < t; c0 += re.t_proj_cap) {
    int ct = std::min(re.t_proj_cap, t - c0);
    const int32_t *pos_c = is_glob ? (re.dev_abs_pos + c0) : nullptr;
    if (!is_glob && !has_msg) {
      cublaslt_bf16_gemm(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                         qi + size_t(c0) * HIDDEN_SIZE, dw.w_qkvrsg, re.tmp_qkvrsg,
                         ct, QKVRSG_DIM, HIDDEN_SIZE, 1.0f, 0.0f, st);
      split_qkvrsg_l2clip_fwd_sm100(
          re.tmp_qkvrsg, sf.q_l2_scale, sf.rel_l2_scale, pos_c, ct,
          re.tmp_q   + size_t(c0) * Q_PROJ_DIM,
          re.tmp_rel + size_t(c0) * REL_PROJ_DIM,
          q_raw_dst   ? (q_raw_dst   + size_t(c0) * Q_PROJ_DIM)   : nullptr,
          rel_raw_dst ? (rel_raw_dst + size_t(c0) * REL_PROJ_DIM) : nullptr,
          sink_dst    + size_t(c0) * QUERY_HEADS,
          gate_dst    + size_t(c0) * Q_PROJ_DIM,
          k_raw_dst   + size_t(c0) * KV_PROJ_DIM,
          v_raw_dst   + size_t(c0) * KV_PROJ_DIM, st);
    } else {
      cublaslt_bf16_gemm(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                         qi + size_t(c0) * HIDDEN_SIZE, dw.w_qrsg, re.tmp_qkvrsg,
                         ct, QRSG_DIM, HIDDEN_SIZE, 1.0f, 0.0f, st);
      split_qrsg_l2clip_fwd_sm100(
          re.tmp_qkvrsg, sf.q_l2_scale, sf.rel_l2_scale, pos_c, ct,
          re.tmp_q   + size_t(c0) * Q_PROJ_DIM,
          re.tmp_rel + size_t(c0) * REL_PROJ_DIM,
          q_raw_dst   ? (q_raw_dst   + size_t(c0) * Q_PROJ_DIM)   : nullptr,
          rel_raw_dst ? (rel_raw_dst + size_t(c0) * REL_PROJ_DIM) : nullptr,
          sink_dst    + size_t(c0) * QUERY_HEADS,
          gate_dst    + size_t(c0) * Q_PROJ_DIM, st);
      if (!is_glob) {
        const __nv_bfloat16 *wk = dw.w_qkvrsg + size_t(QRSG_DIM) * HIDDEN_SIZE;
        const __nv_bfloat16 *wv = wk + size_t(KV_PROJ_DIM) * HIDDEN_SIZE;
        cublaslt_bf16_gemm(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                           ki + size_t(c0) * HIDDEN_SIZE, wk, k_raw_dst + size_t(c0) * KV_PROJ_DIM,
                           ct, KV_PROJ_DIM, HIDDEN_SIZE, 1.0f, 0.0f, st);
        cublaslt_bf16_gemm(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                           vi + size_t(c0) * HIDDEN_SIZE, wv, v_raw_dst + size_t(c0) * KV_PROJ_DIM,
                           ct, KV_PROJ_DIM, HIDDEN_SIZE, 1.0f, 0.0f, st);
      } else {
        cublaslt_bf16_gemm(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                           ki + size_t(c0) * HIDDEN_SIZE, dw.w_k_all, re.tmp_k_all,
                           ct, KV_ALL_DIM, HIDDEN_SIZE, 1.0f, 0.0f, st);
        split_kv_dyn_cols_sm100(re.tmp_k_all, ct,
                                k_raw_dst + size_t(c0) * KV_PROJ_DIM,
                                k_dyn_dst + size_t(c0) * KV_HEADS * SCONV_TAPS, st);
        cublaslt_bf16_gemm(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                           vi + size_t(c0) * HIDDEN_SIZE, dw.w_v_all, re.tmp_v_all,
                           ct, KV_ALL_DIM, HIDDEN_SIZE, 1.0f, 0.0f, st);
        split_kv_dyn_cols_sm100(re.tmp_v_all, ct,
                                v_raw_dst + size_t(c0) * KV_PROJ_DIM,
                                v_dyn_dst + size_t(c0) * KV_HEADS * SCONV_TAPS, st);
      }
    }
  }

  prof_mark(re, PB_DENSE, st);

  // ---- 3. K/V Conv + L2-Clip/RMSNorm + Optional Student-Only TurboQuant KV STE ----
  if (!is_glob) {
    short_conv_k_l2clip_fwd_sm100(k_raw_dst, sf.k_sconv_w, re.dev_conv_pos, t, re.tmp_k, nullptr, st);
    short_conv_v_rmsnorm_fwd_sm100(v_raw_dst, sf.v_sconv_w, re.dev_conv_pos, t, re.tmp_v, nullptr, nullptr, st);
  } else {
    dynamic_conv_fwd_sm100(k_raw_dst, k_dyn_dst, sf.k_sconv_w, re.dev_conv_pos, t, re.tmp_k_conv, st);
    dynamic_conv_fwd_sm100(v_raw_dst, v_dyn_dst, sf.v_sconv_w, re.dev_conv_pos, t, re.tmp_v_conv, st);
    l2_clip_heads_fwd_sm100(re.tmp_k_conv, nullptr, nullptr, QK_L2_CLIP_THRESHOLD, t, KV_HEADS, HEAD_DIM, re.tmp_k, st);
    rms_norm_fwd_sm100(re.tmp_v_conv, nullptr, t * KV_HEADS, HEAD_DIM, re.tmp_v, nullptr, st);
  }

  if (!is_teacher && use_tq_kv && is_glob && re.rht_signs_dev) {
    const float *signs_l = re.rht_signs_dev + size_t(l) * HEAD_DIM;
    if (kv_k_bits > 0) turboquant_kv_ste_fwd_sm100(re.tmp_k, signs_l, re.dev_conv_pos, t, kv_k_bits, kv_prefix_keep, st);
    if (kv_v_bits > 0) turboquant_kv_ste_fwd_sm100(re.tmp_v, signs_l, re.dev_conv_pos, t, kv_v_bits, kv_prefix_keep, st);
  }

  prof_mark(re, PB_CONV, st);

  // ---- 4. Custom SM100 tcgen05 Varlen Relative-Bias + Sink FMHA (cached rel_proj_t -> 0 transpose launches!) ----
  __nv_bfloat16 *attn_out_ptr = act ? act->attn_out : re.tmp_dm_out;
  float         *lse_ptr      = act ? act->lse_tot  : re.aws.delta_buf;
  rel_fmha_forward_sm100(
      re.tmp_q, re.tmp_k, re.tmp_v, re.tmp_rel, dw.rel_proj, sink_dst,
      re.dev_cu_seqlens, num_docs, t, t, max_doc_len,
      is_glob ? 0 : SLIDING_WINDOW, q_base, attn_out_ptr, lse_ptr, re.aws, st, dw.rel_proj_t);
  prof_mark(re, PB_ATTN, st);

  // ---- 5. Sigmoid Gate * AttnOut -> W_o -> Mask Pad -> Attn ShortConv (+ Residual) ----
  sigmoid_gate_mul_fwd_sm100(attn_out_ptr, gate_dst, t, Q_PROJ_DIM, re.tmp_gated, st);
  prof_mark(re, PB_MISC, st);
  __nv_bfloat16 *att_wo_dst = act ? act->att_wo : re.tmp_att_wo;
  cublaslt_bf16_gemm(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                     re.tmp_gated, dw.wo_ud, att_wo_dst, t, HIDDEN_SIZE, Q_PROJ_DIM, 1.0f, 0.0f, st);
  prof_mark(re, PB_DENSE, st);
  if (!all_valid) mask_valid_rows_bf16_sm100(att_wo_dst, re.dev_valid_mask, t, HIDDEN_SIZE, st);

  __nv_bfloat16 *res_ptr = act ? act->res : re.tmp_exp_out;
  short_conv_fwd_sm100(att_wo_dst, attn_sc_w, re.dev_conv_pos,
                       is_bnd ? nullptr : hidden_in, t, HIDDEN_SIZE, res_ptr, st);
  prof_mark(re, PB_CONV, st);

  // ---- 6. Pre-MLP (Fused DepthMix+RMSNorm or DepthMix+L2-Tiled MessageGate) ----
  const __nv_bfloat16 *mlp_s[MAX_DEPTH_SOURCES];
  int n_mlp_s = 0;
  for (int i = 0; i < n_blk; ++i) mlp_s[n_mlp_s++] = blks[i];
  if (is_bnd) mlp_s[n_mlp_s++] = hidden_in;
  mlp_s[n_mlp_s++] = res_ptr;

  __nv_bfloat16 *mlp_in_ptr = act ? act->mlp_in : re.tmp_att_wo;
  const int s_mlp = act ? act->dm_mlp_stride : n_mlp_s;
  if (has_msg) {
    const int s_msg = act ? act->dm_msg_stride : n_prev;
    depth_mix_fwd_sm100(mlp_q_w, mlp_s, n_mlp_s, 1, t, re.tmp_dm_out,
                        act ? act->dm_mlp_w : nullptr, act ? act->dm_mlp_ir : nullptr, st, s_mlp);
    depth_mix_fwd_sm100(loop_q_w + 3 * HIDDEN_SIZE, prev_s, n_prev, 1, t,
                        re.tmp_msg_out, act ? act->dm_msg_m_w : nullptr, act ? act->dm_msg_m_ir : nullptr, st, s_msg);
    prof_mark(re, PB_DM, st);
    const __nv_bfloat16 *cd3 = is_teacher ? tc.ctrl_down[3] : tr.ctrl_down[3].bf16;
    const __nv_bfloat16 *cf3 = is_teacher ? tc.ctrl_fg[3]   : tr.ctrl_fg[3].bf16;
    message_gate_fwd_sm100(
        re.tmp_dm_out, re.tmp_msg_out, cd3, cf3, sf.mlp_norm, t, mlp_in_ptr,
        act ? act->mg_lr[3]  : nullptr,
        act ? act->mg_irx[3] : nullptr,
        act ? act->mg_irm[3] : nullptr,
        act ? act->mg_iry[3] : nullptr,
        re.fws, st);
    prof_mark(re, PB_MG, st);
  } else {
    const float *nws[1] = {sf.mlp_norm};
    __nv_bfloat16 *outs[1] = {mlp_in_ptr};
    float *rns[1] = {act ? act->rn_mlp_ir : nullptr};
    depth_mix_rms_fwd_sm100(mlp_q_w, mlp_s, nws, n_mlp_s, 1, t, outs,
                            act ? act->dm_mlp_w : nullptr, act ? act->dm_mlp_ir : nullptr, rns, st, s_mlp);
    prof_mark(re, PB_DM, st);
  }

  // ---- 7. EP=2 MoE (chunked at t_moe_cap -> 1 call in P1/P3, exact BF16 eval option, bounded scratch at 256K..1M) ----
  const bool use_bf16_eval = (eval_bf16_moe && eval_w13_bf16 != nullptr && eval_w2_bf16 != nullptr);
  __nv_fp8_e4m3 *t_w13_ptr = re.teacher_fp8_resident ? re.t_res_w13_f8[l] : re.t_tmp_w13_f8;
  __nv_fp8_e4m3 *t_w2_ptr  = re.teacher_fp8_resident ? re.t_res_w2_f8[l]  : re.t_tmp_w2_f8;
  const bool use_t_fp8_unpack = (is_teacher && !use_bf16_eval && t_w13_ptr != nullptr && t_w2_ptr != nullptr);
  StudentExpertBankDev t_fp8_bank{};
  if (use_bf16_eval) {
    if (is_teacher) {
      unpack_teacher_experts_bf16_sm100(re.teacher_experts[l], eval_w13_bf16, eval_w2_bf16, st);
    } else {
      for (int bi = 0; bi < 4; ++bi) {
        if (re.trellis_gu[l][bi].num_experts > 0) {
          decode_trellis_bucket_bf16(re.trellis_gu[l][bi], eval_w13_bf16, st, /*split_gate_up=*/true);
        }
        if (re.trellis_dn[l][bi].num_experts > 0) {
          decode_trellis_bucket_bf16(re.trellis_dn[l][bi], eval_w2_bf16, st, /*split_gate_up=*/false);
        }
      }
    }
  } else if (use_t_fp8_unpack) {
    t_fp8_bank.w13_f8 = t_w13_ptr;
    t_fp8_bank.w13_sc = re.teacher_experts[l].w13_fp8_sc;
    t_fp8_bank.w2_f8  = t_w2_ptr;
    t_fp8_bank.w2_sc  = re.teacher_experts[l].w2_fp8_sc;
  }
  // When act == nullptr, res_ptr holds re.tmp_exp_out through Step 8; use dead re.tmp_gated for exp_dst
  // (fixes Critical #1 where reduce-scatter previously overwrote res_ptr!).
  __nv_bfloat16 *exp_dst = act ? act->exp_out : re.tmp_gated;
  const bool save_moe = (act != nullptr && t <= re.t_moe_cap);
  bool teacher_unpacked = re.teacher_fp8_resident;
  for (int c0 = 0; c0 < t; c0 += re.t_moe_cap) {
    int ct = std::min(re.t_moe_cap, t - c0);
    int ct_all = ct * re.world_size;
    const bool use_fp8_local_ag = (!use_bf16_eval && (use_t_fp8_unpack || !is_teacher) &&
                                   re.world_size == 2 && (ct & 3) == 0);
    if (use_fp8_local_ag) {
      // Halves forward AG traffic (72 MiB BF16 -> 36 MiB FP8), halves router GEMM (16K local),
      // eliminates post-barrier quant_unique, and pushes all 4 peer segments in 1 full-grid compute_stream launch.
      const __nv_bfloat16 *x_loc = mlp_in_ptr + size_t(c0) * HIDDEN_SIZE;
      auto *loc_f8_base  = static_cast<__nv_fp8_e4m3 *>(re.p2p.local_ag_buf[0]);
      auto *peer_f8_base = static_cast<__nv_fp8_e4m3 *>(re.p2p.peer_ag_buf[0]);
      auto *loc_meta_u8  = static_cast<uint8_t *>(re.p2p.local_ag_buf[1]);
      auto *peer_meta_u8 = static_cast<uint8_t *>(re.p2p.peer_ag_buf[1]);
      const size_t f8_half_b   = size_t(ct) * HIDDEN_SIZE;
      const size_t sc_half_b   = size_t(ct) * sizeof(float);
      const size_t idx_off_b   = align_up(size_t(ct_all) * sizeof(float), 256);
      const size_t idx_half_b  = size_t(ct) * TOP_K * sizeof(int32_t);
      const size_t rw_off_b    = idx_off_b + align_up(size_t(ct_all) * TOP_K * sizeof(int32_t), 256);
      const size_t rw_half_b   = size_t(ct) * TOP_K * sizeof(float);

      auto *loc_f8_h  = loc_f8_base  + size_t(re.rank) * f8_half_b;
      auto *peer_f8_h = peer_f8_base + size_t(re.rank) * f8_half_b;
      auto *loc_sc_all  = reinterpret_cast<float *>(loc_meta_u8);
      auto *loc_sc_h    = loc_sc_all + size_t(re.rank) * ct;
      auto *peer_sc_h   = reinterpret_cast<float *>(peer_meta_u8) + size_t(re.rank) * ct;
      auto *loc_idx_all = reinterpret_cast<int32_t *>(loc_meta_u8 + idx_off_b);
      auto *loc_idx_h   = loc_idx_all + size_t(re.rank) * ct * TOP_K;
      auto *peer_idx_h  = reinterpret_cast<int32_t *>(peer_meta_u8 + idx_off_b) + size_t(re.rank) * ct * TOP_K;
      auto *loc_rw_all  = reinterpret_cast<float *>(loc_meta_u8 + rw_off_b);
      auto *loc_rw_h    = loc_rw_all + size_t(re.rank) * ct * TOP_K;
      auto *peer_rw_h   = reinterpret_cast<float *>(peer_meta_u8 + rw_off_b) + size_t(re.rank) * ct * TOP_K;

      if (use_t_fp8_unpack && !teacher_unpacked) {
        unpack_teacher_experts_fp8_sm100(re.teacher_experts[l], re.t_tmp_w13_f8, re.t_tmp_w2_f8, st);
        teacher_unpacked = true;
      }
      quant_unique_bf16_to_fp8_sm100(x_loc, ct, loc_f8_h, loc_sc_h, re.mws, st);
      route_moe_pick_local_sm100(x_loc, sf.gate_weight, sf.gate_bias, ct, loc_idx_h, loc_rw_h, re.mws, st);
      prof_mark(re, PB_PRE, st);
      // 1 single 2048-CTA compute_stream push for all 4 peer segments (37.1 MiB @ full NVLink-5!).
      ep_push_fp8_ag_4seg(loc_f8_h,  peer_f8_h,  f8_half_b,
                          loc_sc_h,  peer_sc_h,  sc_half_b,
                          loc_idx_h, peer_idx_h, idx_half_b,
                          loc_rw_h,  peer_rw_h,  rw_half_b, st);
      p2p_barrier_gpu(re, 0, st);
      prof_mark(re, PB_P2P, st);
      route_moe_scatter_from_topk_sm100(loc_idx_all, loc_rw_all, ct_all, re.ep_start, re.ep_end, re.mws, st);
      if (use_t_fp8_unpack) {
        student_moe_fp8_forward_sm100(nullptr, t_fp8_bank, ct_all, re.mws, nullptr, re.ep_rs_buf, st,
                                      loc_f8_base, loc_sc_all);
      } else {
        student_moe_fp8_forward_sm100(nullptr, re.student_experts[l], ct_all, re.mws,
                                      save_moe ? &act->moe_saved : nullptr, re.ep_rs_buf, st,
                                      loc_f8_base, loc_sc_all);
      }
      prof_mark(re, PB_MOE, st);
      ep_reduce_scatter_bf16(re, exp_dst + size_t(c0) * HIDDEN_SIZE, ct);
      prof_mark(re, PB_P2P, st);
    } else {
      if (use_t_fp8_unpack && !teacher_unpacked) {
        unpack_teacher_experts_fp8_sm100(re.teacher_experts[l], re.t_tmp_w13_f8, re.t_tmp_w2_f8, st);
        teacher_unpacked = true;
      }
      ep_all_gather_bf16(re, mlp_in_ptr + size_t(c0) * HIDDEN_SIZE, ct);
      prof_mark(re, PB_P2P, st);
      route_moe_ep_sm100(re.ep_ag_buf, sf.gate_weight, sf.gate_bias, ct_all, re.ep_start, re.ep_end, re.mws, st);
      if (use_bf16_eval) {
        student_moe_bf16_eval_forward_sm100(
            re.ep_ag_buf, eval_w13_bf16, eval_w2_bf16, ct_all, re.mws,
            &re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes, re.ep_rs_buf, st);
      } else if (use_t_fp8_unpack) {
        student_moe_fp8_forward_sm100(re.ep_ag_buf, t_fp8_bank, ct_all, re.mws, nullptr, re.ep_rs_buf, st);
      } else if (is_teacher) {
        teacher_moe_native_forward_sm100(re.ep_ag_buf, re.teacher_experts[l], ct_all, re.mws, re.ep_rs_buf, st);
      } else {
        student_moe_fp8_forward_sm100(re.ep_ag_buf, re.student_experts[l], ct_all, re.mws,
                                      save_moe ? &act->moe_saved : nullptr, re.ep_rs_buf, st);
      }
      prof_mark(re, PB_MOE, st);
      ep_reduce_scatter_bf16(re, exp_dst + size_t(c0) * HIDDEN_SIZE, ct);
      prof_mark(re, PB_P2P, st);
    }
  }

  // ---- 8. Post-MLP ShortConv + Residual + Inline Pad Mask ----
  short_conv_fwd_sm100(exp_dst, mlp_sc_w, re.dev_conv_pos,
                       res_ptr, t, HIDDEN_SIZE, hidden_out, st,
                       all_valid ? nullptr : re.dev_valid_mask);
  prof_mark(re, PB_CONV, st);
}

// ---- Backward One Visit (Exact Reverse of run_visit_forward, Zero Recompute of FMHA/MoE!) --

void run_visit_backward(
    RankEngine &re,
    int visit,
    VisitActivations &act,
    bool use_tq_kv,
    int kv_k_bits,
    int kv_v_bits,
    int kv_prefix_keep,
    bool all_valid,
    bool accum_dw_layer,
    bool train_tables,
    bool train_scales,
    int t,
    int num_docs,
    int max_doc_len,
    int q_base,
    const VisitFlowBuffers &fb,
    __nv_bfloat16 *d_hidden_inout, // IN: dL/d(hidden_out); OUT: dL/d(hidden_in)
    __nv_bfloat16 *dB_emb,
    __nv_bfloat16 *dB0,
    __nv_bfloat16 *dB1_cur,
    __nv_bfloat16 *dB1_prev,
    __nv_bfloat16 *d_end_prev,
    __nv_bfloat16 *dB2,
    float *d_loop_q_accum) {
  const VisitSpec vs = visit_spec(visit);
  const int l = vs.layer;
  const bool is_glob = vs.is_global;
  const bool has_msg = vs.has_msg;
  const bool is_bnd  = is_block_boundary(l);
  cudaStream_t st = re.p2p.compute_stream;

  const LayerDenseWeights &dw = re.student_dense[l];
  const LayerSharedFrozen &sf = re.shared_frozen[l];
  LayerTrainable          &tr = re.trainable[l];

  const __nv_bfloat16 *blks[4] = {};
  const __nv_bfloat16 *prev_s[2] = {};
  int n_blk = 0, n_prev = 0;
  gather_blocks_for_visit(visit, fb, blks, n_blk, prev_s, n_prev);

  __nv_bfloat16 *dblks[4] = {};
  __nv_bfloat16 *dprev[2] = {};
  if (vs.layer == 0) {
    // before boundary: no prior blocks
  } else if (vs.layer < 6) {
    dblks[0] = dB_emb;
  } else if (vs.layer < 18) {
    int bi = 0;
    dblks[bi++] = dB_emb;
    if (vs.layer > 6)  dblks[bi++] = dB0;
    if (vs.layer > 12) dblks[bi++] = dB1_cur;
    if (vs.has_msg) { dprev[0] = dB1_prev; dprev[1] = d_end_prev; }
  } else {
    dblks[0] = dB_emb; dblks[1] = dB0; dblks[2] = dB1_cur;
    if (vs.layer > 18) dblks[3] = dB2;
  }

  // ---- 8-bwd. Post-MLP Pad Mask + ShortConv (direct-write dy into local_ag_buf[1] -> saves 72 MiB HBM copy!) ----
  const bool direct_dy_ag = (t <= re.t_moe_cap && re.world_size == 2);
  const size_t dy_half_off = size_t(re.rank) * size_t(t) * HIDDEN_SIZE;
  __nv_bfloat16 *dy_dst = direct_dy_ag
      ? (static_cast<__nv_bfloat16 *>(re.p2p.local_ag_buf[1]) + dy_half_off)
      : re.tmp_exp_out;
  if (!all_valid) mask_valid_rows_bf16_sm100(d_hidden_inout, re.dev_valid_mask, t, HIDDEN_SIZE, st);
  // Inline copy d_hidden_inout -> bwd_dres inside short_conv_bwd (eliminates 55.3 GB/step of D2D copies!)
  short_conv_bwd_sm100(act.exp_out, tr.mlp_sconv.master_f32, re.dev_conv_pos,
                       d_hidden_inout, t, HIDDEN_SIZE, dy_dst, tr.mlp_sconv.grad_f32, st, re.bwd_dres);
  prof_mark(re, RankEngine::PROF_SB_CONV, st);

  // ---- 7-bwd. EP=2 Student MoE FP8 Backward (full 2048-CTA compute_stream P2P, 100% 148-SM dw_dn/dw_gu!) ----
  for (int c0 = 0; c0 < t; c0 += re.t_moe_cap) {
    int ct = std::min(re.t_moe_cap, t - c0);
    int ct_all = ct * re.world_size;
    if (direct_dy_ag) {
      const size_t elems = size_t(ct) * HIDDEN_SIZE;
      const size_t n_vec4 = elems >> 3;
      const size_t half_off = size_t(re.rank) * elems;
      int blks = static_cast<int>(std::min((n_vec4 + 255) / 256, size_t(2048)));
      auto *dy_loc  = reinterpret_cast<const uint4 *>(static_cast<__nv_bfloat16 *>(re.p2p.local_ag_buf[1]) + half_off);
      auto *dy_peer = reinterpret_cast<uint4 *>(static_cast<__nv_bfloat16 *>(re.p2p.peer_ag_buf[1]) + half_off);
      auto *x_loc   = reinterpret_cast<uint4 *>(static_cast<__nv_bfloat16 *>(re.p2p.local_ag_buf[0]) + half_off);
      auto *x_peer  = reinterpret_cast<uint4 *>(static_cast<__nv_bfloat16 *>(re.p2p.peer_ag_buf[0]) + half_off);
      p2p_push_bwd_pair_kernel<<<blks, 256, 0, st>>>(
          dy_loc, dy_peer, reinterpret_cast<const uint4 *>(act.mlp_in), x_loc, x_peer, n_vec4);
      p2p_barrier_gpu(re, 0, st);
    } else {
      ep_all_gather_pair_bf16(re, re.tmp_exp_out + size_t(c0) * HIDDEN_SIZE,
                              act.mlp_in + size_t(c0) * HIDDEN_SIZE, ct);
    }
    prof_mark(re, RankEngine::PROF_SB_P2P, st);
    if (t > re.t_moe_cap) {
      // Long-context chunked recompute: populate act.moe_saved for this chunk right before backward.
      route_moe_ep_sm100(re.ep_ag_buf, sf.gate_weight, sf.gate_bias, ct_all, re.ep_start, re.ep_end, re.mws, st);
      student_moe_fp8_forward_sm100(re.ep_ag_buf, re.student_experts[l], ct_all, re.mws,
                                    &act.moe_saved, re.ep_rs_buf, st);
    }
    bool chunk_accum = re.shared_dw_mode ? (c0 > 0) : (accum_dw_layer || (c0 > 0));
    student_moe_fp8_backward_sm100(
        re.ep_ag_buf1, re.ep_ag_buf, re.student_experts[l], act.moe_saved,
        ct_all, chunk_accum, re.mws, re.ep_rs_buf, st, nullptr);
    prof_mark(re, RankEngine::PROF_SB_MOE, st);
    ep_reduce_scatter_bf16(re, re.bwd_dqi + size_t(c0) * HIDDEN_SIZE, ct);
    prof_mark(re, RankEngine::PROF_SB_P2P, st);
  }
  // When !train_codes (TrainLong / TrainPhase3), dw13/dw2 are a single shared 0.95 GiB scratch buffer
  // (-21.83 GiB saved!). Flush linearly into grad_table & grad_scale right after each visit.
  if (re.shared_dw_mode && (train_tables || train_scales)) {
    for (int bi = 0; bi < 4; ++bi) {
      if (re.trellis_gu[l][bi].num_experts > 0) {
        trellis_grad_table_scale_sm100(
            re.trellis_gu[l][bi], re.student_experts[l].dw13,
            train_tables ? re.trellis_tables[bi].grad_f32 : nullptr,
            train_scales ? re.trellis_scale_gu[l][bi].grad_f32 : nullptr,
            1.0f, /*split_gate_up=*/true, st);
      }
      if (re.trellis_dn[l][bi].num_experts > 0) {
        trellis_grad_table_scale_sm100(
            re.trellis_dn[l][bi], re.student_experts[l].dw2,
            train_tables ? re.trellis_tables[bi].grad_f32 : nullptr,
            train_scales ? re.trellis_scale_dn[l][bi].grad_f32 : nullptr,
            1.0f, /*split_gate_up=*/false, st);
      }
    }
  }

  // ---- 6-bwd. Pre-MLP Backward (RMSNorm + optional MessageGate + DepthMix) ----
  const __nv_bfloat16 *mlp_s[MAX_DEPTH_SOURCES];
  __nv_bfloat16 *d_mlp_s[MAX_DEPTH_SOURCES];
  int n_mlp_s = 0;
  for (int i = 0; i < n_blk; ++i) { mlp_s[n_mlp_s] = blks[i]; d_mlp_s[n_mlp_s] = dblks[i]; n_mlp_s++; }
  // Zero-memset d_hidden_inout initialization:
  //   - When is_bnd: overwrite_mask bit n_blk overwrites d_hidden_inout directly inside 6-bwd DepthMix!
  //   - When !is_bnd: short_conv_bwd(att_wo) copies bwd_dres directly into d_hidden_inout via copy_dy_out!
  const uint32_t mlp_ow_mask = is_bnd ? (1u << n_blk) : 0u;
  if (is_bnd) { mlp_s[n_mlp_s] = act.hidden_in; d_mlp_s[n_mlp_s] = d_hidden_inout; n_mlp_s++; }
  mlp_s[n_mlp_s] = act.res; d_mlp_s[n_mlp_s] = re.bwd_dres; n_mlp_s++;

  if (has_msg) {
    depth_mix_reconstruct_sm100(mlp_s, act.dm_mlp_w, act.dm_mlp_ir, n_mlp_s, 1, t, re.tmp_dm_out, st, act.dm_mlp_stride);
    depth_mix_reconstruct_sm100(prev_s, act.dm_msg_m_w, act.dm_msg_m_ir, n_prev, 1, t, re.tmp_msg_out, st, act.dm_msg_stride);
    prof_mark(re, RankEngine::PROF_SB_DM, st);
    message_gate_bwd_sm100(
        re.tmp_dm_out, re.tmp_msg_out, tr.ctrl_down[3].bf16, tr.ctrl_fg[3].bf16, sf.mlp_norm,
        act.mg_lr[3], act.mg_irx[3], act.mg_irm[3], act.mg_iry[3],
        re.bwd_dqi, t, re.bwd_dmi, re.bwd_dmsg,
        tr.ctrl_down[3].grad_f32, tr.ctrl_fg[3].grad_f32, re.fws, st);
    prof_mark(re, RankEngine::PROF_SB_MG, st);
    depth_mix_bwd_sm100(re.loop_q_scratch[vs.loop_rel] + 3 * HIDDEN_SIZE, prev_s,
                        act.dm_msg_m_w, act.dm_msg_m_ir, re.bwd_dmsg, n_prev, 1, t,
                        d_loop_q_accum ? (d_loop_q_accum + 3 * HIDDEN_SIZE) : nullptr, dprev, st, act.dm_msg_stride);
    depth_mix_bwd_sm100(tr.mlp_query.master_f32, mlp_s, act.dm_mlp_w, act.dm_mlp_ir, re.bwd_dmi,
                        n_mlp_s, 1, t, tr.mlp_query.grad_f32, d_mlp_s, st, act.dm_mlp_stride, mlp_ow_mask);
    prof_mark(re, RankEngine::PROF_SB_DM, st);
  } else {
    // 1 single fused kernel: reconstruct_mx + rms_norm_bwd + 0-Pass-2-barrier depth_mix_bwd!
    const float *nws[1] = {sf.mlp_norm};
    const float *rns[1] = {act.rn_mlp_ir};
    const __nv_bfloat16 *dos[1] = {re.bwd_dqi};
    depth_mix_rms_bwd_sm100(tr.mlp_query.master_f32, mlp_s, nws, act.dm_mlp_w, act.dm_mlp_ir, rns, dos,
                            n_mlp_s, 1, t, tr.mlp_query.grad_f32, d_mlp_s, st, act.dm_mlp_stride, mlp_ow_mask);
    prof_mark(re, RankEngine::PROF_SB_DM, st);
  }

  // ---- 5-bwd. ZERO Projection Replay GEMMs! Fused sliding K/V conv+clip/norm replay! ----
  if (!is_glob) {
    short_conv_k_l2clip_fwd_sm100(act.k_raw, sf.k_sconv_w, re.dev_conv_pos, t, re.tmp_k, re.tmp_k_conv, st);
    short_conv_v_rmsnorm_fwd_sm100(act.v_raw, sf.v_sconv_w, re.dev_conv_pos, t, re.tmp_v, re.tmp_v_conv, re.tmp_v_ir, st);
  } else {
    dynamic_conv_fwd_sm100(act.k_raw, act.k_dyn, sf.k_sconv_w, re.dev_conv_pos, t, re.tmp_k_conv, st);
    dynamic_conv_fwd_sm100(act.v_raw, act.v_dyn, sf.v_sconv_w, re.dev_conv_pos, t, re.tmp_v_conv, st);
    l2_clip_heads_fwd_sm100(re.tmp_k_conv, nullptr, nullptr, QK_L2_CLIP_THRESHOLD, t, KV_HEADS, HEAD_DIM, re.tmp_k, st);
    rms_norm_fwd_sm100(re.tmp_v_conv, nullptr, t * KV_HEADS, HEAD_DIM, re.tmp_v, re.tmp_v_ir, st);
  }
  if (use_tq_kv && is_glob && re.rht_signs_dev) {
    const float *signs_l = re.rht_signs_dev + size_t(l) * HEAD_DIM;
    if (kv_k_bits > 0) turboquant_kv_ste_fwd_sm100(re.tmp_k, signs_l, re.dev_conv_pos, t, kv_k_bits, kv_prefix_keep, st);
    if (kv_v_bits > 0) turboquant_kv_ste_fwd_sm100(re.tmp_v, signs_l, re.dev_conv_pos, t, kv_v_bits, kv_prefix_keep, st);
  }
  l2_clip_heads_fwd_sm100(act.q_raw, sf.q_l2_scale, is_glob ? re.dev_abs_pos : nullptr,
                          QK_L2_CLIP_THRESHOLD, t, QUERY_HEADS, HEAD_DIM, re.tmp_q, st);
  l2_clip_heads_fwd_sm100(act.rel_raw, sf.rel_l2_scale, is_glob ? re.dev_abs_pos : nullptr,
                          REL_L2_CLIP_THRESHOLD, t, QUERY_HEADS, REL_DIM, re.tmp_rel, st);
  prof_mark(re, RankEngine::PROF_SB_MISC, st);

  // If !is_bnd, `res = hidden_in + short_conv(att_wo)` -> inline copy bwd_dres into d_hidden_inout (0 memset, 0 add)!
  short_conv_bwd_sm100(act.att_wo, tr.attn_sconv.master_f32, re.dev_conv_pos, re.bwd_dres,
                       t, HIDDEN_SIZE, re.bwd_dqi, tr.attn_sconv.grad_f32, st,
                       is_bnd ? nullptr : d_hidden_inout);
  if (!all_valid) mask_valid_rows_bf16_sm100(re.bwd_dqi, re.dev_valid_mask, t, HIDDEN_SIZE, st);
  prof_mark(re, RankEngine::PROF_SB_CONV, st);

  // Direct-stride scatter into tmp_qkvrsg when t <= t_proj_cap (100% of Phase 1 & Phase 3 -> kills 412 GB/step concat!)
  const bool direct_qkv = (t <= re.t_proj_cap);
  const int q_stride = (!is_glob && !has_msg) ? QKVRSG_DIM : QRSG_DIM;

  // Frozen W_o backward: d_gated [T, 3072] = d_att_wo [T, 2304] @ wo_ud [2304, 3072] (NN!)
  cublaslt_bf16_gemm_nn(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                        re.bwd_dqi, dw.wo_ud, re.tmp_gated, t, HIDDEN_SIZE, Q_PROJ_DIM, 1.0f, 0.0f, st);
  prof_mark(re, RankEngine::PROF_SB_DENSE, st);
  sigmoid_gate_mul_bwd_sm100(act.attn_out, act.gate, re.tmp_gated, t, Q_PROJ_DIM,
                             re.bwd_dattn_o, direct_qkv ? re.tmp_qkvrsg : re.bwd_dgate, st,
                             direct_qkv ? q_stride : 0,
                             direct_qkv ? QRSG_GATE_OFF : 0);
  prof_mark(re, RankEngine::PROF_SB_MISC, st);

  // ---- 4-bwd. Custom SM100 tcgen05 Varlen Relative-Bias + Sink FMHA Backward (cached rel_proj_t!) ----
  rel_fmha_backward_sm100(
      re.tmp_q, re.tmp_k, re.tmp_v, re.tmp_rel, dw.rel_proj, act.sink,
      act.attn_out, act.lse_tot, re.bwd_dattn_o,
      re.dev_cu_seqlens, num_docs, t, t, max_doc_len,
      is_glob ? 0 : SLIDING_WINDOW, q_base,
      re.bwd_dq, re.bwd_dk, re.bwd_dv, re.bwd_drel,
      direct_qkv ? re.tmp_qkvrsg : re.bwd_dsink, re.aws, st,
      direct_qkv ? q_stride : 0,
      direct_qkv ? QRSG_SINK_OFF : 0, dw.rel_proj_t);
  prof_mark(re, RankEngine::PROF_SB_ATTN, st);

  // ---- 3-bwd. L2-Clip / RMSNorm / K&V Conv Backward (TurboQuant KV STE is exact identity!) ----
  l2_clip_heads_bwd_sm100(act.q_raw, sf.q_l2_scale, is_glob ? re.dev_abs_pos : nullptr,
                          re.bwd_dq, QK_L2_CLIP_THRESHOLD, t, QUERY_HEADS, HEAD_DIM,
                          direct_qkv ? re.tmp_qkvrsg : re.tmp_q, st,
                          direct_qkv ? q_stride : 0, 0);
  l2_clip_heads_bwd_sm100(act.rel_raw, sf.rel_l2_scale, is_glob ? re.dev_abs_pos : nullptr,
                          re.bwd_drel, REL_L2_CLIP_THRESHOLD, t, QUERY_HEADS, REL_DIM,
                          direct_qkv ? re.tmp_qkvrsg : re.tmp_rel, st,
                          direct_qkv ? q_stride : 0,
                          direct_qkv ? Q_PROJ_DIM : 0);
  l2_clip_heads_bwd_sm100(re.tmp_k_conv, nullptr, nullptr, re.bwd_dk,
                          QK_L2_CLIP_THRESHOLD, t, KV_HEADS, HEAD_DIM, re.tmp_k, st);
  rms_norm_bwd_sm100(re.tmp_v_conv, nullptr, re.tmp_v_ir, re.bwd_dv, t * KV_HEADS, HEAD_DIM, re.tmp_v, st);
  prof_mark(re, RankEngine::PROF_SB_MISC, st);

  if (!is_glob) {
    const bool direct_kv = direct_qkv && !has_msg;
    short_conv_bwd_sm100(act.k_raw, sf.k_sconv_w, re.dev_conv_pos, re.tmp_k,
                         t, KV_PROJ_DIM, direct_kv ? re.tmp_qkvrsg : re.bwd_d_kraw, nullptr, st, nullptr,
                         direct_kv ? QKVRSG_DIM : 0, direct_kv ? QRSG_DIM : 0);
    short_conv_bwd_sm100(act.v_raw, sf.v_sconv_w, re.dev_conv_pos, re.tmp_v,
                         t, KV_PROJ_DIM, direct_kv ? re.tmp_qkvrsg : re.bwd_d_vraw, nullptr, st, nullptr,
                         direct_kv ? QKVRSG_DIM : 0, direct_kv ? (QRSG_DIM + KV_PROJ_DIM) : 0);
  } else {
    dynamic_conv_bwd_sm100(act.k_raw, act.k_dyn, sf.k_sconv_w, re.dev_conv_pos, re.tmp_k,
                           t, re.bwd_d_kraw, re.bwd_d_kdyn, nullptr, st);
    dynamic_conv_bwd_sm100(act.v_raw, act.v_dyn, sf.v_sconv_w, re.dev_conv_pos, re.tmp_v,
                           t, re.bwd_d_vraw, re.bwd_d_vdyn, nullptr, st);
  }
  prof_mark(re, RankEngine::PROF_SB_CONV, st);

  // ---- 2-bwd. Frozen Attention Projection dX GEMMs (NN!, chunked at t_proj_cap) ----
  for (int c0 = 0; c0 < t; c0 += re.t_proj_cap) {
    int ct = std::min(re.t_proj_cap, t - c0);
    if (!is_glob && !has_msg) {
      if (!direct_qkv) {
        concat_qkvrsg_cols_sm100(
            re.tmp_q      + size_t(c0) * Q_PROJ_DIM,
            re.tmp_rel    + size_t(c0) * REL_PROJ_DIM,
            re.bwd_dsink  + size_t(c0) * QUERY_HEADS,
            re.bwd_dgate  + size_t(c0) * Q_PROJ_DIM,
            re.bwd_d_kraw + size_t(c0) * KV_PROJ_DIM,
            re.bwd_d_vraw + size_t(c0) * KV_PROJ_DIM, ct, re.tmp_qkvrsg, st);
      }
      cublaslt_bf16_gemm_nn(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                            re.tmp_qkvrsg, dw.w_qkvrsg, re.bwd_dqi + size_t(c0) * HIDDEN_SIZE,
                            ct, QKVRSG_DIM, HIDDEN_SIZE, 1.0f, 0.0f, st);
    } else {
      if (!direct_qkv) {
        concat_qrsg_cols_sm100(
            re.tmp_q     + size_t(c0) * Q_PROJ_DIM,
            re.tmp_rel   + size_t(c0) * REL_PROJ_DIM,
            re.bwd_dsink + size_t(c0) * QUERY_HEADS,
            re.bwd_dgate + size_t(c0) * Q_PROJ_DIM, ct, re.tmp_qkvrsg, st);
      }
      cublaslt_bf16_gemm_nn(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                            re.tmp_qkvrsg, dw.w_qrsg, re.bwd_dqi + size_t(c0) * HIDDEN_SIZE,
                            ct, QRSG_DIM, HIDDEN_SIZE, 1.0f, 0.0f, st);
      if (!is_glob) {
        const __nv_bfloat16 *wk = dw.w_qkvrsg + size_t(QRSG_DIM) * HIDDEN_SIZE;
        const __nv_bfloat16 *wv = wk + size_t(KV_PROJ_DIM) * HIDDEN_SIZE;
        cublaslt_bf16_gemm_nn(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                              re.bwd_d_kraw + size_t(c0) * KV_PROJ_DIM, wk,
                              re.bwd_dki + size_t(c0) * HIDDEN_SIZE, ct, KV_PROJ_DIM, HIDDEN_SIZE, 1.0f, 0.0f, st);
        cublaslt_bf16_gemm_nn(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                              re.bwd_d_vraw + size_t(c0) * KV_PROJ_DIM, wv,
                              re.bwd_dvi + size_t(c0) * HIDDEN_SIZE, ct, KV_PROJ_DIM, HIDDEN_SIZE, 1.0f, 0.0f, st);
      } else {
        concat_kv_dyn_cols_sm100(re.bwd_d_kraw + size_t(c0) * KV_PROJ_DIM,
                                 re.bwd_d_kdyn + size_t(c0) * KV_HEADS * SCONV_TAPS, ct, re.tmp_k_all, st);
        cublaslt_bf16_gemm_nn(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                              re.tmp_k_all, dw.w_k_all, re.bwd_dki + size_t(c0) * HIDDEN_SIZE,
                              ct, KV_ALL_DIM, HIDDEN_SIZE, 1.0f, 0.0f, st);
        concat_kv_dyn_cols_sm100(re.bwd_d_vraw + size_t(c0) * KV_PROJ_DIM,
                                 re.bwd_d_vdyn + size_t(c0) * KV_HEADS * SCONV_TAPS, ct, re.tmp_v_all, st);
        cublaslt_bf16_gemm_nn(re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes,
                              re.tmp_v_all, dw.w_v_all, re.bwd_dvi + size_t(c0) * HIDDEN_SIZE,
                              ct, KV_ALL_DIM, HIDDEN_SIZE, 1.0f, 0.0f, st);
      }
    }
  }

  prof_mark(re, RankEngine::PROF_SB_DENSE, st);

  // ---- 1-bwd. Pre-Attention Backward (RMSNorm + optional MessageGate + DepthMix) ----
  if (l == 0) {
    rms_norm_bwd_sm100(act.hidden_in, sf.attn_norm, act.rn_q_ir, re.bwd_dqi, t, HIDDEN_SIZE, re.tmp_dm_out, st);
    bf16_add_inplace_sm100(d_hidden_inout, re.tmp_dm_out, size_t(t) * HIDDEN_SIZE, st);
    prof_mark(re, RankEngine::PROF_SB_MISC, st);
  } else {
    const __nv_bfloat16 *cur_s[MAX_DEPTH_SOURCES];
    __nv_bfloat16 *d_cur_s[MAX_DEPTH_SOURCES];
    for (int i = 0; i < n_blk; ++i) { cur_s[i] = blks[i]; d_cur_s[i] = dblks[i]; }
    cur_s[n_blk] = act.hidden_in;
    d_cur_s[n_blk] = d_hidden_inout;
    const int n_cur = n_blk + 1;
    const int nq_dm = is_glob ? 3 : 1;

    if (has_msg) {
      depth_mix_reconstruct_sm100(cur_s, act.dm_attn_w, act.dm_attn_ir, n_cur, nq_dm, t, re.tmp_dm_out, st, act.dm_attn_stride);
      depth_mix_reconstruct_sm100(prev_s, act.dm_msg_a_w, act.dm_msg_a_ir, n_prev, 3, t, re.tmp_msg_out, st, act.dm_msg_stride);
      prof_mark(re, RankEngine::PROF_SB_DM, st);
      const __nv_bfloat16 *mx[3] = {
        re.tmp_dm_out,
        is_glob ? (re.tmp_dm_out + size_t(t) * HIDDEN_SIZE) : re.tmp_dm_out,
        is_glob ? (re.tmp_dm_out + size_t(2) * t * HIDDEN_SIZE) : re.tmp_dm_out
      };
      const float *nws[3] = {
        is_glob ? sf.q_input_norm : sf.attn_norm,
        is_glob ? sf.k_input_norm : sf.attn_norm,
        is_glob ? sf.v_input_norm : sf.attn_norm
      };
      const __nv_bfloat16 *dins[3] = {re.bwd_dqi, re.bwd_dki, re.bwd_dvi};
      for (int c = 0; c < 3; ++c) {
        message_gate_bwd_sm100(
            mx[c], re.tmp_msg_out + size_t(c) * t * HIDDEN_SIZE,
            tr.ctrl_down[c].bf16, tr.ctrl_fg[c].bf16, nws[c],
            act.mg_lr[c], act.mg_irx[c], act.mg_irm[c], act.mg_iry[c],
            dins[c], t,
            re.bwd_dmi + size_t(c) * t * HIDDEN_SIZE,
            re.bwd_dmsg + size_t(c) * t * HIDDEN_SIZE,
            tr.ctrl_down[c].grad_f32, tr.ctrl_fg[c].grad_f32, re.fws, st);
      }
      prof_mark(re, RankEngine::PROF_SB_MG, st);
      depth_mix_bwd_sm100(re.loop_q_scratch[vs.loop_rel], prev_s, act.dm_msg_a_w, act.dm_msg_a_ir,
                          re.bwd_dmsg, n_prev, 3, t, d_loop_q_accum, dprev, st, act.dm_msg_stride);
      if (!is_glob) {
        // Sliding layer shared 1 query -> sum bwd_dmi[0] + bwd_dmi[1] + bwd_dmi[2] into bwd_dmi[0]!
        bf16_add_inplace_sm100(re.bwd_dmi, re.bwd_dmi + size_t(t) * HIDDEN_SIZE, size_t(t) * HIDDEN_SIZE, st);
        bf16_add_inplace_sm100(re.bwd_dmi, re.bwd_dmi + size_t(2) * t * HIDDEN_SIZE, size_t(t) * HIDDEN_SIZE, st);
      }
      depth_mix_bwd_sm100(tr.attn_query.master_f32, cur_s, act.dm_attn_w, act.dm_attn_ir,
                          re.bwd_dmi, n_cur, nq_dm, t, tr.attn_query.grad_f32, d_cur_s, st, act.dm_attn_stride);
      prof_mark(re, RankEngine::PROF_SB_DM, st);
    } else if (!is_glob) {
      const float *nws[1] = {sf.attn_norm};
      const float *rns[1] = {act.rn_q_ir};
      const __nv_bfloat16 *dos[1] = {re.bwd_dqi};
      depth_mix_rms_bwd_sm100(tr.attn_query.master_f32, cur_s, nws, act.dm_attn_w, act.dm_attn_ir, rns, dos,
                              n_cur, 1, t, tr.attn_query.grad_f32, d_cur_s, st, act.dm_attn_stride);
      prof_mark(re, RankEngine::PROF_SB_DM, st);
    } else {
      const float *nws[3] = {sf.q_input_norm, sf.k_input_norm, sf.v_input_norm};
      const float *rns[3] = {act.rn_q_ir, act.rn_k_ir, act.rn_v_ir};
      const __nv_bfloat16 *dos[3] = {re.bwd_dqi, re.bwd_dki, re.bwd_dvi};
      depth_mix_rms_bwd_sm100(tr.attn_query.master_f32, cur_s, nws, act.dm_attn_w, act.dm_attn_ir, rns, dos,
                              n_cur, 3, t, tr.attn_query.grad_f32, d_cur_s, st, act.dm_attn_stride);
      prof_mark(re, RankEngine::PROF_SB_DM, st);
    }
  }
}

// ---- Full 48-Visit Forward Helper (Teacher or Student) -------------------------------------

void run_full_48_forward(
    RankEngine &re,
    bool is_teacher,
    bool save_for_bwd,
    bool use_tq_kv,
    int kv_k_bits,
    int kv_v_bits,
    int kv_prefix_keep,
    bool all_valid,
    int t,
    int num_docs,
    int max_doc_len,
    int q_base,
    VisitFlowBuffers &fb,
    __nv_bfloat16 *final_h_out,
    __nv_bfloat16 *taps_out[4],
    bool eval_bf16_moe = false,
    __nv_bfloat16 *eval_w13_bf16 = nullptr,
    __nv_bfloat16 *eval_w2_bf16 = nullptr) {
  cudaStream_t st = re.p2p.compute_stream;
  embed_lookup_norm_fwd_sm100(re.embed_bf16, re.embed_norm, re.dev_input_ids, t, fb.cur_h, st);
  if (!all_valid) mask_valid_rows_bf16_sm100(fb.cur_h, re.dev_valid_mask, t, HIDDEN_SIZE, st);
  CUDA_CHECK(cudaMemcpyAsync(fb.B_emb, fb.cur_h, size_t(t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));

  auto maybe_tap = [&](int v, const __nv_bfloat16 *h) {
    if (!taps_out) return;
    for (int ti = 0; ti < 3; ++ti) {
      if (v == HIDDEN_ALIGN_TAPS[ti] && taps_out[ti]) {
        CUDA_CHECK(cudaMemcpyAsync(taps_out[ti], h, size_t(t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
      }
    }
  };

  auto do_visit = [&](int v) {
    maybe_tap(v, fb.cur_h);
    VisitActivations *act_ptr = nullptr;
    if (save_for_bwd) {
      if (re.visit_saved_full[v]) {
        act_ptr = &re.student_acts[v];
      } else if (re.ckpt_hidden_in[v] != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(re.ckpt_hidden_in[v], fb.cur_h, size_t(t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
      }
    }
    run_visit_forward(re, v, is_teacher, act_ptr, use_tq_kv, kv_k_bits, kv_v_bits, kv_prefix_keep,
                      all_valid, t, num_docs, max_doc_len, q_base, fb.cur_h, fb, fb.next_h,
                      eval_bf16_moe, eval_w13_bf16, eval_w2_bf16);
    std::swap(fb.cur_h, fb.next_h);
  };

  // Prelude: visits 0..5 (L0..L5)
  for (int v = 0; v < 6; ++v) do_visit(v);
  CUDA_CHECK(cudaMemcpyAsync(fb.B0, fb.cur_h, size_t(t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));

  // Loop Passes 0, 1, 2: visits 6..41 (L6..L17 x3)
  int v_cur = 6;
  for (int pass = 0; pass < LOOP_NUM_PASSES; ++pass) {
    CUDA_CHECK(cudaMemcpyAsync(fb.cur_h, fb.B0, size_t(t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
    for (int rel = 0; rel < LOOP_CORE_LAYERS; ++rel) {
      if (rel == 6) { // entering L12 -> record B1_p[pass]
        CUDA_CHECK(cudaMemcpyAsync(fb.B1_p[pass], fb.cur_h, size_t(t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
      }
      do_visit(v_cur);
      v_cur++;
    }
    if (pass < 2) {
      CUDA_CHECK(cudaMemcpyAsync(fb.end_p[pass], fb.cur_h, size_t(t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(fb.B2, fb.cur_h, size_t(t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));

  // Coda: visits 42..47 (L18..L23)
  for (int v = 42; v < 48; ++v) do_visit(v);

  // Finalize hidden: depth_mix(output_query, [B_emb, B0, B1_p[2], B2, cur_h]) -> rms_norm(final_norm)
  if (save_for_bwd) {
    CUDA_CHECK(cudaMemcpyAsync(re.fin_hidden_in, fb.cur_h, size_t(t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
  }
  const __nv_bfloat16 *fin_s[5] = {fb.B_emb, fb.B0, fb.B1_p[2], fb.B2, fb.cur_h};
  const float *out_q = is_teacher ? re.teacher_output_query : re.output_query.master_f32;
  const float *fin_nws[1] = {re.final_norm};
  __nv_bfloat16 *fin_outs[1] = {final_h_out};
  float *fin_rns[1] = {save_for_bwd ? re.fin_rn_ir : nullptr};
  depth_mix_rms_fwd_sm100(out_q, fin_s, fin_nws, 5, 1, t, fin_outs,
                          save_for_bwd ? re.fin_dm_w : nullptr, save_for_bwd ? re.fin_dm_ir : nullptr,
                          fin_rns, st, 5);
  if (taps_out && taps_out[3]) {
    CUDA_CHECK(cudaMemcpyAsync(taps_out[3], final_h_out, size_t(t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
  }
}

// ---- Batch Upload Helper (Prepares abs_pos, conv_pos, valid_mask, tok_w, text_w, cu_seqlens) -

struct PreparedBatch {
  int t = 0;
  int num_docs = 0;
  int max_doc_len = 0;
  bool all_valid = true;
  bool all_pure_ce = true;
  double weight_sum = 0.0;
};

PreparedBatch upload_windows_to_rank(
    RankEngine &re,
    const std::vector<WindowView> &wins,
    const float role_lut[256],
    const float text_lut[256],
    bool is_eval_mode,
    bool eval_assistant_only = false) {
  PreparedBatch pb;
  int total_t = 0;
  for (const auto &w : wins) total_t += w.seq_len;
  pb.t = total_t;

  // Use 6-slot event-synced pinned host ring buffer (zero pageable H2D syncs, zero DMA overwrite races!).
  auto &ph = re.pinned_ring[re.pinned_ring_idx++ % RankEngine::kPinnedSlots];
  if (ph.in_use && ph.ready_ev) {
    CUDA_CHECK(cudaEventSynchronize(ph.ready_ev));
  }
  uint32_t *h_ids = ph.ids;
  int32_t  *h_lbl = ph.lbl;
  int32_t  *h_abs = ph.abs;
  int32_t  *h_conv = ph.conv;
  uint8_t  *h_kr  = ph.kr;
  uint8_t  *h_val = ph.val;
  float    *h_tw  = ph.tw;
  float    *h_txw = ph.txw;
  float    *h_hw  = ph.hw;

  int off = 0;
  for (const auto &w : wins) {
    std::memcpy(h_ids + off, w.input_ids, size_t(w.seq_len) * 4);
    std::memcpy(h_lbl + off, w.labels, size_t(w.seq_len) * 4);
    std::memcpy(h_abs + off, w.position_ids, size_t(w.seq_len) * 4);
    std::memcpy(h_kr  + off, w.kind_role, size_t(w.seq_len));
    if (w.fix_role_parity) {
      repair_chat_role_parity(h_ids + off, h_abs + off, h_kr + off, w.seq_len);
    }
    if (w.is_nonfinal_subslice && w.seq_len > 0) {
      int last = off + w.seq_len - 1;
      if (h_kr[last] < ROLE_PAD_SENTINEL) {
        h_lbl[last] = -100;
        h_kr[last] = ROLE_DOC_END_SENTINEL;
      }
    }
    if (h_abs[off] > 0) {
      int p0 = h_abs[off];
      for (int i = 0; i < w.seq_len && h_abs[off + i] > 0; ++i) {
        if (i > 0 && h_abs[off + i] == 0) break;
        h_abs[off + i] -= p0;
      }
    }
    off += w.seq_len;
  }

  const int force_b = (wins.size() > 1) ? wins[0].seq_len : 0;
  DocLayout layout = extract_doc_layout(h_abs, h_kr, total_t, force_b);
  pb.num_docs = static_cast<int>(layout.doc_starts.size());
  pb.max_doc_len = layout.max_doc_len;
  std::memcpy(ph.cuseq, layout.cu_seqlens.data(), layout.cu_seqlens.size() * 4);

  for (size_t di = 0; di < layout.doc_starts.size(); ++di) {
    int ds = layout.doc_starts[di], dl = layout.doc_lens[di];
    for (int j = 0; j < dl; ++j) h_conv[ds + j] = j;
  }

  int win_off = 0;
  for (const auto &wv : wins) {
    const bool is_charter = wv.pure_ce;
    for (int j = 0; j < wv.seq_len; ++j) {
      const int i = win_off + j;
      uint8_t kr = h_kr[i];
      bool not_pad = (kr != ROLE_PAD_SENTINEL);
      h_val[i] = not_pad ? 1 : 0;
      if (!not_pad) pb.all_valid = false;
      bool valid_lbl = (h_lbl[i] >= 0 && h_lbl[i] < UNPADDED_VOCAB_SIZE);
      if (is_eval_mode) {
        bool role_ok = (!eval_assistant_only) || ((kr & 1u) == 0u);
        float w = (not_pad && valid_lbl && kr != ROLE_DOC_END_SENTINEL && role_ok) ? 1.0f : 0.0f;
        h_tw[i] = w;
        h_txw[i] = 0.0f;
        h_hw[i] = 0.0f;
        pb.weight_sum += w;
        pb.all_pure_ce = false;
      } else {
        float base_rw = (is_charter && kr == static_cast<uint8_t>((KIND_DEFENSIVE_BCD << 1) | 0))
            ? 4.0f : role_lut[kr];
        float rw = (not_pad && valid_lbl && kr != ROLE_DOC_END_SENTINEL) ? base_rw : 0.0f;
        float tx = text_lut[kr];
        h_tw[i] = rw;
        h_txw[i] = tx;
        h_hw[i] = (tx < 1.0f) ? rw : 0.0f;
        pb.weight_sum += rw;
        if (rw > 0.0f && tx < 1.0f) pb.all_pure_ce = false;
      }
    }
    win_off += wv.seq_len;
  }

  cudaStream_t st = re.p2p.compute_stream;
  CUDA_CHECK(cudaMemcpyAsync(re.dev_input_ids, h_ids,  size_t(total_t) * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(re.dev_labels,    h_lbl,  size_t(total_t) * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(re.dev_abs_pos,   h_abs,  size_t(total_t) * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(re.dev_conv_pos,  h_conv, size_t(total_t) * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(re.dev_valid_mask, h_val, size_t(total_t),     cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(re.dev_tok_w,     h_tw,   size_t(total_t) * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(re.dev_text_w,    h_txw,  size_t(total_t) * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(re.dev_hid_w,     h_hw,   size_t(total_t) * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(re.dev_cu_seqlens, ph.cuseq,
                             layout.cu_seqlens.size() * 4, cudaMemcpyHostToDevice, st));
  if (ph.ready_ev) {
    CUDA_CHECK(cudaEventRecord(ph.ready_ev, st));
    ph.in_use = true;
  }
  return pb;
}

} // namespace

// ============================================================================================
// TwoGpuEngine Public Implementation
// ============================================================================================

void TwoGpuEngine::init(const TrainConfig &config) {
  cfg = config;
  if (cfg.seq_len <= 0 || cfg.grad_accum <= 0) {
    throw std::runtime_error("TwoGpuEngine::init: seq_len and grad_accum must be positive");
  }
  if (cfg.teacher_pack_mbs < 1 || cfg.teacher_pack_mbs > 4) {
    throw std::runtime_error("TwoGpuEngine::init: teacher_pack_mbs must be in [1, 4]");
  }
  auto valid_tq_bits = [](int b) { return b == 0 || b == 3 || b == 4; };
  if (!valid_tq_bits(cfg.kv_k_bits) || !valid_tq_bits(cfg.kv_v_bits)) {
    throw std::runtime_error("TwoGpuEngine::init: kv_k_bits and kv_v_bits must be in {0, 3, 4}");
  }
  if (cfg.seq_len > 262144 || (cfg.mode == RunMode::Evaluate && cfg.eval_seq_len_max > 262144)) {
    throw std::runtime_error(
        "TwoGpuEngine::init: seq_len > 262144 requires true CP=2 sequence sharding (512K payload = 226 GiB > 175 GiB B200 arena)");
  }
  if (cfg.t3_basis_st.empty() && !cfg.allow_unsculpted_teacher) {
    throw std::runtime_error(
        "TwoGpuEngine::init: --t3-basis-st is required (pass --allow-unsculpted-teacher only for diagnostics)");
  }
  int dev_cnt = 0;
  CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
  if (dev_cnt < EP_SIZE) {
    throw std::runtime_error("TwoGpuEngine::init: requires 2 GPUs for EP=2 full-model execution (found " +
                             std::to_string(dev_cnt) + "); use sm100_stage1 for single-GPU kernel gates");
  }
  world_size = EP_SIZE;

  // Verify fit_dir/SHA256SUMS integrity across all safetensors files before allocating GPUs!
  const std::string sums_path = cfg.fit_dir + "/SHA256SUMS";
  {
    struct stat sb{};
    if (::stat(sums_path.c_str(), &sb) == 0) {
      fit_sha256sums_hex = st::Sha256::file_hex(sums_path);
      if (!cfg.skip_input_sha_check) {
        std::ifstream ifs(sums_path);
        std::vector<std::pair<std::string, std::string>> entries;
        std::string line;
        while (std::getline(ifs, line)) {
          if (line.size() < 67) continue;
          std::string want = line.substr(0, 64);
          std::string fname = line.substr(66);
          if (fname.size() >= 12 && fname.compare(fname.size() - 12, 12, ".safetensors") == 0) {
            entries.emplace_back(fname, want);
          }
        }
        if (entries.size() < 156) {
          throw std::runtime_error("TwoGpuEngine::init: " + sums_path + " lists only " +
                                   std::to_string(entries.size()) + " safetensors files (expected >= 156)");
        }
        std::atomic<size_t> next_i{0};
        std::atomic<int> bad_cnt{0};
        std::string first_err;
        std::mutex err_mu;
        const int n_thr = std::min<int>(8, std::max<int>(1, static_cast<int>(entries.size())));
        std::vector<std::thread> vths;
        for (int t = 0; t < n_thr; ++t) {
          vths.emplace_back([&]() {
            while (true) {
              size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
              if (i >= entries.size()) break;
              std::string fp = cfg.fit_dir + "/" + entries[i].first;
              try {
                std::string got = st::Sha256::file_hex(fp);
                if (got != entries[i].second) {
                  bad_cnt.fetch_add(1, std::memory_order_relaxed);
                  std::lock_guard<std::mutex> lk(err_mu);
                  if (first_err.empty()) {
                    first_err = "SHA-256 mismatch on " + entries[i].first + " (got=" + got + " want=" + entries[i].second + ")";
                  }
                }
              } catch (const std::exception &ex) {
                bad_cnt.fetch_add(1, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.empty()) first_err = ex.what();
              }
            }
          });
        }
        for (auto &t : vths) t.join();
        if (bad_cnt.load() > 0) {
          throw std::runtime_error("TwoGpuEngine::init: fit_dir SHA256SUMS verification FAILED (" +
                                   std::to_string(bad_cnt.load()) + " files): " + first_err);
        }
        std::printf("[Input Verify] PASS: %zu/%zu safetensors in %s match SHA256SUMS (%s)\n",
                    entries.size(), entries.size(), cfg.fit_dir.c_str(), fit_sha256sums_hex.substr(0, 16).c_str());
      }
    } else if (!cfg.skip_input_sha_check) {
      throw std::runtime_error("TwoGpuEngine::init: missing " + sums_path + " (pass --skip-input-sha-check to bypass)");
    }
  }

  // Build exact 256-entry role & text weight LUTs matching heal/standalone_train.py:2639-2659!
  // General defensive_bcd (code 18, e.g. public_existing_native) uses weight 1.0; Identity Charter v2
  // (`w.pure_ce == true`) explicitly applies the 4.0 boost via effective_role_weight().
  std::memset(role_weight_lut, 0, sizeof(role_weight_lut));
  std::memset(text_weight_lut, 0, sizeof(text_weight_lut));
  for (int code = 0; code < 10; ++code) {
    float r_w = 1.0f, p_w = 0.03f;
    if (code == 6)      { r_w = 1.5f; p_w = 0.03f; } // highctx
    else if (code == 7) { r_w = 2.5f; p_w = 0.05f; } // ultra_1m
    else if (code == KIND_DEFENSIVE_BCD) { r_w = 1.0f; p_w = 0.0f; } // general defensive_bcd reply = 1.0, prompt = 0.0
    role_weight_lut[(code << 1) | 0] = r_w;
    role_weight_lut[(code << 1) | 1] = p_w;
  }
  // Pure KL on defensive_sec (code 8): token audit found chunk-sliced NIST excerpts; never force CE on them.
  text_weight_lut[(8 << 1) | 0] = 0.0f;
  text_weight_lut[(KIND_DEFENSIVE_BCD << 1) | 0] = 1.0f;  // defensive_bcd reply: 100% pure CE!

  // Initialize both ranks in parallel threads, capturing exceptions so partial init cleans up cleanly!
  std::vector<std::exception_ptr> init_errs(world_size);
  std::vector<std::thread> ths;
  for (int r = 0; r < world_size; ++r) {
    ths.emplace_back([this, r, &init_errs]() {
      try { init_rank(r); } catch (...) { init_errs[r] = std::current_exception(); }
    });
  }
  for (auto &t : ths) t.join();
  for (int r = 0; r < world_size; ++r) {
    if (init_errs[r]) {
      shutdown();
      std::rethrow_exception(init_errs[r]);
    }
  }

  wire_p2p();

  // Initial FP8 decode of Box-12 student experts + loop query pack on both ranks
  ths.clear();
  for (int r = 0; r < world_size; ++r) {
    ths.emplace_back([this, r, &init_errs]() {
      try {
        CUDA_CHECK(cudaSetDevice(ranks[r].device_id));
        preinit_fused_block_attrs();
        refresh_loop_queries(ranks[r]);
        decode_student_experts_fp8(ranks[r]);
        CUDA_CHECK(cudaStreamSynchronize(ranks[r].p2p.compute_stream));
        ranks[r].arena.print_summary("init_ready");
      } catch (...) { init_errs[r] = std::current_exception(); }
    });
  }
  for (auto &t : ths) t.join();
  for (int r = 0; r < world_size; ++r) {
    if (init_errs[r]) {
      shutdown();
      std::rethrow_exception(init_errs[r]);
    }
  }
}

void TwoGpuEngine::wire_p2p() {
  if (world_size < 2) return;
  for (int r = 0; r < 2; ++r) {
    int peer = 1 - r;
    ranks[r].p2p.peer_sig       = ranks[peer].p2p.local_sig;
    ranks[r].p2p.peer_ag_buf[0] = ranks[peer].p2p.local_ag_buf[0];
    ranks[r].p2p.peer_ag_buf[1] = ranks[peer].p2p.local_ag_buf[1];
    ranks[r].p2p.peer_rs_buf[0] = ranks[peer].p2p.local_rs_buf[0];
  }
}

void TwoGpuEngine::shutdown() {
  for (int r = 0; r < world_size; ++r) {
    if (ranks[r].device_id < 0) continue;
    cudaSetDevice(ranks[r].device_id);
    if (ranks[r].p2p.compute_stream) {
      cudaStreamSynchronize(ranks[r].p2p.compute_stream);
    }
    for (uint32_t s = 0; s < RankEngine::kPinnedSlots; ++s) {
      auto &ph = ranks[r].pinned_ring[s];
      if (ph.ready_ev) { cudaEventDestroy(ph.ready_ev); ph.ready_ev = nullptr; ph.in_use = false; }
      if (ph.ids)   { cudaFreeHost(ph.ids);   ph.ids = nullptr; }
      if (ph.lbl)   { cudaFreeHost(ph.lbl);   ph.lbl = nullptr; }
      if (ph.abs)   { cudaFreeHost(ph.abs);   ph.abs = nullptr; }
      if (ph.conv)  { cudaFreeHost(ph.conv);  ph.conv = nullptr; }
      if (ph.val)   { cudaFreeHost(ph.val);   ph.val = nullptr; }
      if (ph.tw)    { cudaFreeHost(ph.tw);    ph.tw = nullptr; }
      if (ph.txw)   { cudaFreeHost(ph.txw);   ph.txw = nullptr; }
      if (ph.hw)    { cudaFreeHost(ph.hw);    ph.hw = nullptr; }
      if (ph.cuseq) { cudaFreeHost(ph.cuseq); ph.cuseq = nullptr; }
      if (ph.kr)    { std::free(ph.kr);       ph.kr = nullptr; }
    }
    for (cudaEvent_t ev : ranks[r].prof_events) { if (ev) cudaEventDestroy(ev); }
    ranks[r].prof_events.clear();
    if (ranks[r].moe_dx_ready_ev) { cudaEventDestroy(ranks[r].moe_dx_ready_ev); ranks[r].moe_dx_ready_ev = nullptr; }
    if (ranks[r].moe_rs_done_ev)  { cudaEventDestroy(ranks[r].moe_rs_done_ev);  ranks[r].moe_rs_done_ev  = nullptr; }
    destroy_fused_blocks_workspace(ranks[r].fws);
    ranks[r].p2p.destroy();
    ranks[r].arena.destroy();
  }
}

void TwoGpuEngine::init_rank(int r) {
  RankEngine &re = ranks[r];
  re.rank = r;
  re.device_id = r;
  re.world_size = world_size;
  re.ep_start = r * LOCAL_EXPERTS;
  re.ep_end   = (world_size == 2) ? ((r + 1) * LOCAL_EXPERTS) : LOCAL_EXPERTS;

  re.p2p.init_streams(r, world_size);
  CUDA_CHECK(cudaSetDevice(r));

  // Size static HBM3e arena based on mode (zero per-step cudaMalloc!)
  const bool is_eval = (cfg.mode == RunMode::Evaluate);
  const bool need_train = !is_eval;
  const bool need_codes = need_train && cfg.train_codes;
  const bool need_dw    = need_train;
  const bool need_ema     = (cfg.mode == RunMode::TrainPhase3);
  // Keep shared_dw_mode strictly for 256K TrainLong; Phase 3 has 71 GiB free so per-layer deferred dW
  // matches Phase 1 exact accumulation and cuts trellis_grad_table_scale launches 16x -> 1x per step!
  re.shared_dw_mode       = need_dw && !need_codes && (cfg.mode == RunMode::TrainLong);
  re.teacher_fp8_resident = (cfg.mode == RunMode::TrainPhase3) && !cfg.teacher_native_nvfp4;

  const int t_student = is_eval ? std::max(cfg.seq_len, cfg.eval_seq_len_max) : cfg.seq_len;
  const int t_pack    = (is_eval || cfg.mode == RunMode::TrainLong) ? t_student : (cfg.seq_len * cfg.teacher_pack_mbs);
  const int t_max     = std::max(t_student, t_pack);
  re.t_moe_cap        = std::min(t_max, MOE_CHUNK_TOKENS);
  re.t_proj_cap       = std::min(t_max, MOE_CHUNK_TOKENS);
  const int t_all_moe = re.t_moe_cap * world_size;

  size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  // Reserve 4 GiB headroom for CUDA driver/cuBLASLt/CUTLASS internal state; allocate rest in single static arena!
  size_t max_safe = (free_b > (size_t(4) << 30)) ? (free_b - (size_t(4) << 30)) : (free_b * 7 / 8);
  size_t want_arena = is_eval ? std::min(size_t(96) << 30, max_safe) : max_safe;
  re.arena.init(r, want_arena);

  // P2P mailboxes & dedicated staging buffers (bounded by t_all_moe!)
  re.p2p.local_sig       = re.arena.alloc<uint32_t>(64, "p2p_sig");
  re.ep_ag_buf           = re.arena.alloc<__nv_bfloat16>(size_t(t_all_moe) * HIDDEN_SIZE, "ep_ag_buf");
  re.ep_ag_buf1          = re.arena.alloc<__nv_bfloat16>(size_t(t_all_moe) * HIDDEN_SIZE, "ep_ag_buf1");
  re.ep_rs_buf           = re.arena.alloc<__nv_bfloat16>(size_t(t_all_moe) * HIDDEN_SIZE, "ep_rs_buf");
  re.p2p.local_ag_buf[0] = re.ep_ag_buf;
  re.p2p.local_ag_buf[1] = re.ep_ag_buf1;
  re.p2p.local_rs_buf[0] = re.ep_rs_buf;
  CUDA_CHECK(cudaEventCreateWithFlags(&re.moe_dx_ready_ev, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&re.moe_rs_done_ev,  cudaEventDisableTiming));
  re.p2p_f32_buf         = re.arena.alloc<float>(262144, "p2p_f32_buf");
  re.resnap_stats_dev    = re.arena.alloc<uint32_t>(5, "resnap_stats");
  re.grad_sq_norm_dev    = re.arena.alloc<float>(4, "grad_sq_norm");
  re.hid_loss_accum_dev  = re.arena.alloc<float>(4, "hid_loss_accum");

  // Init kernel workspaces (inline Tensor Core + TMA dRel FMHA beats materialized B_band by ~3.0 s/step!)
  init_fused_blocks_workspace(re.arena, re.fws, re.t_proj_cap);
  init_moe_workspace(re.arena, re.mws, t_all_moe);
  init_attn_workspace(re.arena, re.aws, t_max, /*b_band_max_tokens=*/0,
                      re.fws.lt_handle, re.fws.lt_ws, re.fws.lt_ws_bytes);
  if (r == 0 && cfg.profile_step > 0) {
    re.prof_events.resize(RankEngine::kProfMaxEvents, nullptr);
    for (int i = 0; i < RankEngine::kProfMaxEvents; ++i) CUDA_CHECK(cudaEventCreate(&re.prof_events[i]));
    re.prof_buckets.reserve(RankEngine::kProfMaxEvents);
  }

  // ---- Load Base Inkling-2-Mini Checkpoint + Optional Dense b5c File ----
  const std::string ckpt_path = cfg.model_dir + "/model-00001-of-00001.safetensors";
  st::SafeTensorsFile base_sf(ckpt_path);

  std::string dense_path = cfg.dense_file;
  if (dense_path.empty()) {
    std::string healed = cfg.fit_dir + "/dense.fit-attn-b5c-out-b5c-healed.safetensors";
    std::string orig   = cfg.fit_dir + "/dense.fit-attn-b5c-out-b5c.safetensors";
    struct stat sb{};
    dense_path = (::stat(healed.c_str(), &sb) == 0) ? healed : orig;
  }
  st::SafeTensorsFile dense_sf(dense_path);

  const std::string PFX = "model.llm.";
  // Embeddings & Norms
  auto emb_bf = read_tensor_bf16(base_sf, PFX + "embed.weight");
  re.embed_bf16 = re.arena.alloc<__nv_bfloat16>(emb_bf.size(), "embed_bf16");
  CUDA_CHECK(cudaMemcpy(re.embed_bf16, emb_bf.data(), emb_bf.size() * 2, cudaMemcpyHostToDevice));

  auto emb_n = read_tensor_f32(base_sf, PFX + "embed_norm.weight");
  re.embed_norm = re.arena.alloc<float>(HIDDEN_SIZE, "embed_norm");
  CUDA_CHECK(cudaMemcpy(re.embed_norm, emb_n.data(), HIDDEN_SIZE * 4, cudaMemcpyHostToDevice));

  auto fin_n = read_tensor_f32(base_sf, PFX + "norm.weight");
  re.final_norm = re.arena.alloc<float>(HIDDEN_SIZE, "final_norm");
  CUDA_CHECK(cudaMemcpy(re.final_norm, fin_n.data(), HIDDEN_SIZE * 4, cudaMemcpyHostToDevice));

  // Teacher & Student Unembed (padded to PADDED_VOCAB_SIZE = 200064 with zero rows 200058..200063)
  auto upload_unembed = [&](const std::vector<uint16_t> &raw_u,
                            __nv_bfloat16 *&dst_bf16, __nv_fp8_e4m3 *&dst_f8, __nv_fp8_e4m3 *&dst_t_f8,
                            float &out_sc, bool need_t_f8, const char *tag) {
    dst_bf16 = re.arena.alloc<__nv_bfloat16>(size_t(PADDED_VOCAB_SIZE) * HIDDEN_SIZE, tag);
    CUDA_CHECK(cudaMemset(dst_bf16, 0, size_t(PADDED_VOCAB_SIZE) * HIDDEN_SIZE * 2));
    size_t copy_rows = std::min(size_t(UNPADDED_VOCAB_SIZE), raw_u.size() / HIDDEN_SIZE);
    CUDA_CHECK(cudaMemcpy(dst_bf16, raw_u.data(), copy_rows * HIDDEN_SIZE * 2, cudaMemcpyHostToDevice));
    float amax = 1.0e-12f;
    for (size_t i = 0; i < copy_rows * HIDDEN_SIZE; ++i) {
      float v = std::fabs(bf16_to_f32(raw_u[i]));
      if (v > amax) amax = v;
    }
    out_sc = amax / E4M3_MAX;
    if (need_train) {
      dst_f8 = re.arena.alloc<__nv_fp8_e4m3>(size_t(PADDED_VOCAB_SIZE) * HIDDEN_SIZE, (std::string(tag) + ".f8").c_str());
      if (need_t_f8) {
        dst_t_f8 = re.arena.alloc<__nv_fp8_e4m3>(size_t(HIDDEN_SIZE) * PADDED_VOCAB_SIZE, (std::string(tag) + ".tf8").c_str());
      }
      bf16_copy_transpose_to_fp8_kernel<<<2048, 256, 0, re.p2p.compute_stream>>>(
          dst_bf16, dst_f8, dst_t_f8, 1.0f / out_sc, PADDED_VOCAB_SIZE, HIDDEN_SIZE);
    }
  };
  auto t_unemb_raw = read_tensor_bf16(base_sf, PFX + "unembed.weight");
  auto s_unemb_raw = decode_dense_matrix_bf16(dense_sf, "unembed.weight");
  __nv_fp8_e4m3 *dummy_tf8 = nullptr;
  upload_unembed(t_unemb_raw, re.t_unembed_bf16, re.t_unembed_f8, dummy_tf8, re.t_unembed_f8_sc, false, "t_unembed");
  upload_unembed(s_unemb_raw, re.s_unembed_bf16, re.s_unembed_f8, re.s_unembed_t_f8, re.s_unembed_f8_sc, true, "s_unembed");

  // ---- Apply Exact T3 Sculptor to Teacher wo_ud (L6..L23) BEFORE Uploading to GPU ----
  std::vector<std::vector<uint16_t>> teacher_wo_host(NUM_LAYERS);
  uint16_t *wo_ptrs[NUM_LAYERS] = {};
  for (int l = 0; l < NUM_LAYERS; ++l) {
    teacher_wo_host[l] = read_tensor_bf16(base_sf, PFX + "layers." + std::to_string(l) + ".attn.wo_ud.weight");
    wo_ptrs[l] = teacher_wo_host[l].data();
  }
  if (!cfg.t3_basis_st.empty()) {
    SculptorAudit aud = apply_t3_sculptor_host(cfg.t3_basis_st, cfg.t3_basis_pt, wo_ptrs);
    if (r == 0) {
      std::printf("[T3 Sculptor] edited=%d L6..23 max_err_fp32=%.2e max_harm_fp32=%.2e max_err_bf16=%.2e\n",
                  aud.layers_edited, aud.max_err_fp32, aud.max_harm_fp32, aud.max_err_bf16);
    }
  }

  // ---- Global Queries: Immutable Base Teacher Copies + Trainable Student Copies ----
  auto upload_f32_vec = [&](const std::vector<float> &v, const char *nm) -> float * {
    float *p = re.arena.alloc<float>(v.size(), nm);
    CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
  };
  auto upload_bf16_from_f32 = [&](const std::vector<float> &v, const char *nm) -> __nv_bfloat16 * {
    std::vector<uint16_t> bf(v.size());
    for (size_t i = 0; i < v.size(); ++i) bf[i] = f32_to_bf16_rne(v[i]);
    __nv_bfloat16 *p = re.arena.alloc<__nv_bfloat16>(bf.size(), nm);
    CUDA_CHECK(cudaMemcpy(p, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
    return p;
  };

  // Teacher global queries loaded STRICTLY from base Inkling-2-Mini (never student `.raw` overrides!)
  re.teacher_output_query = upload_f32_vec(read_tensor_f32(base_sf, PFX + "attn_res.output_query"), "t_output_query");
  {
    auto t_cp_q  = read_tensor_f32(base_sf, PFX + "middle_cycle_cross_pass_queries");
    auto t_cp_kv = read_tensor_f32(base_sf, PFX + "middle_cycle_cross_pass_kv_queries");
    for (int lr = 0; lr < LOOP_CORE_LAYERS; ++lr) {
      std::vector<float> lq(4 * HIDDEN_SIZE);
      std::memcpy(lq.data() + 0 * HIDDEN_SIZE, t_cp_q.data()  + size_t(lr * 2 + 0) * HIDDEN_SIZE, HIDDEN_SIZE * 4);
      std::memcpy(lq.data() + 1 * HIDDEN_SIZE, t_cp_kv.data() + size_t(lr * 2 + 0) * HIDDEN_SIZE, HIDDEN_SIZE * 4);
      std::memcpy(lq.data() + 2 * HIDDEN_SIZE, t_cp_kv.data() + size_t(lr * 2 + 1) * HIDDEN_SIZE, HIDDEN_SIZE * 4);
      std::memcpy(lq.data() + 3 * HIDDEN_SIZE, t_cp_q.data()  + size_t(lr * 2 + 1) * HIDDEN_SIZE, HIDDEN_SIZE * 4);
      re.teacher_loop_q_scratch[lr] = upload_f32_vec(lq, "t_loop_q_scratch");
    }
  }

  auto load_continuous_f32 = [&](const std::string &short_key) {
    if (dense_sf.has(short_key + ".raw")) return read_tensor_f32(dense_sf, short_key + ".raw");
    return read_tensor_f32(base_sf, PFX + short_key);
  };
  // Always anchor L2 regularization to untouched shipped Inkling-2-Mini weights (matches heal/standalone_model.py:2704!)
  auto load_shipped_f32 = [&](const std::string &short_key) {
    return read_tensor_f32(base_sf, PFX + short_key);
  };
  {
    auto anc = load_shipped_f32("attn_res.output_query");
    alloc_trainable_param(re, re.output_query, "attn_res.output_query",
                          load_continuous_f32("attn_res.output_query"),
                          cfg.lr_queries, cfg.l2_anchor, true, false, need_train && cfg.train_queries, need_ema, &anc);
  }
  {
    auto anc = load_shipped_f32("middle_cycle_cross_pass_queries");
    alloc_trainable_param(re, re.cross_pass_queries, "middle_cycle_cross_pass_queries",
                          load_continuous_f32("middle_cycle_cross_pass_queries"),
                          cfg.lr_queries, cfg.l2_anchor, true, false, need_train && cfg.train_queries, need_ema, &anc);
  }
  {
    auto anc = load_shipped_f32("middle_cycle_cross_pass_kv_queries");
    alloc_trainable_param(re, re.cross_pass_kv_queries, "middle_cycle_cross_pass_kv_queries",
                          load_continuous_f32("middle_cycle_cross_pass_kv_queries"),
                          cfg.lr_queries, cfg.l2_anchor, true, false, need_train && cfg.train_queries, need_ema, &anc);
  }
  for (int lr = 0; lr < LOOP_CORE_LAYERS; ++lr) {
    re.loop_q_scratch[lr] = re.arena.alloc<float>(4 * HIDDEN_SIZE, "loop_q_scratch");
  }

  // ---- Global Trellis Tables (2, 3, 4, 5 bit) ----
  std::string loaded_table_shas[4];
  for (int bi = 0; bi < 4; ++bi) {
    int bits = bi + 2;
    st::SafeTensorsFile tf(cfg.fit_dir + "/trellis-table-" + std::to_string(bits) + "bit.safetensors");
    auto tv = read_tensor_f32(tf, "table");
    loaded_table_shas[bi] = sha256_f32_vec(tv);
    alloc_trainable_param(re, re.trellis_tables[bi], "trellis_table_b" + std::to_string(bits),
                          tv, cfg.lr_table, 0.0f, true, false, need_train && cfg.train_tables, need_ema);
    size_t lut_n = size_t(TRELLIS_NUM_WINDOWS) << (bits - 1);
    re.trellis_lut_lo[bi] = re.arena.alloc<float>(lut_n, "trellis_lut_lo");
    re.trellis_lut_hi[bi] = re.arena.alloc<float>(lut_n, "trellis_lut_hi");
  }

  // ---- TurboQuant KV RHT Signs [24, 128] ----
  std::vector<float> h_signs(NUM_LAYERS * HEAD_DIM);
  if (!cfg.tq_signs_file.empty()) {
    st::SafeTensorsFile tqsf(cfg.tq_signs_file);
    const auto &si = tqsf.info("turboquant_kv.signs");
    if (si.shape.size() != 2 || si.shape[0] != NUM_LAYERS || si.shape[1] != HEAD_DIM) {
      throw std::runtime_error("bad turboquant_kv.signs shape in " + cfg.tq_signs_file);
    }
    h_signs = read_tensor_f32(tqsf, "turboquant_kv.signs");
  } else if (dense_sf.has("turboquant_kv.signs")) {
    const auto &si = dense_sf.info("turboquant_kv.signs");
    if (si.shape.size() != 2 || si.shape[0] != NUM_LAYERS || si.shape[1] != HEAD_DIM) {
      throw std::runtime_error("bad turboquant_kv.signs shape in " + dense_path);
    }
    h_signs = read_tensor_f32(dense_sf, "turboquant_kv.signs");
  } else {
    std::mt19937_64 rng(cfg.kv_sign_seed);
    for (float &s : h_signs) s = (rng() & 1ULL) ? -1.0f : 1.0f;
  }
  re.rht_signs_dev = re.arena.alloc<float>(h_signs.size(), "rht_signs");
  CUDA_CHECK(cudaMemcpy(re.rht_signs_dev, h_signs.data(), h_signs.size() * 4, cudaMemcpyHostToDevice));

  // ---- Per-Layer Dense, Shared Frozen, Teacher Continuous, Trainable Continuous, Experts & Box-12 ----
  __nv_bfloat16 *shared_dw13 = nullptr;
  __nv_bfloat16 *shared_dw2  = nullptr;
  if (re.shared_dw_mode) {
    shared_dw13 = re.arena.alloc<__nv_bfloat16>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, "shared_dw13");
    shared_dw2  = re.arena.alloc<__nv_bfloat16>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER,  "shared_dw2");
  }
  if (!is_eval && !cfg.teacher_native_nvfp4 && !re.teacher_fp8_resident) {
    re.t_tmp_w13_f8 = re.arena.alloc<__nv_fp8_e4m3>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, "t_tmp_w13_f8");
    re.t_tmp_w2_f8  = re.arena.alloc<__nv_fp8_e4m3>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER,  "t_tmp_w2_f8");
  }
  std::vector<uint8_t> raw_scale_tmp;
  uint8_t *dev_raw_scale_tmp = re.arena.alloc<uint8_t>(
      size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * (HIDDEN_SIZE / NVFP4_BLOCK), "init_raw_scale_tmp");

  for (int l = 0; l < NUM_LAYERS; ++l) {
    const std::string lp = "layers." + std::to_string(l) + ".";
    const std::string ap = lp + "attn.";
    const bool is_glob = is_global_layer(l);

    auto pack_layer_dense = [&](LayerDenseWeights &dst, bool is_t) {
      auto get_w = [&](const std::string &proj) -> std::vector<uint16_t> {
        if (!is_t && proj != "attn_sink_proj") return decode_dense_matrix_bf16(dense_sf, ap + proj + ".weight");
        if (is_t && proj == "wo_ud") return teacher_wo_host[l];
        return read_tensor_bf16(base_sf, PFX + ap + proj + ".weight");
      };
      auto wq = get_w("wq_du"), wr = get_w("wr_du"), ws = get_w("attn_sink_proj"), wg = get_w("gate_attn");
      auto wk = get_w("wk_dv"), wv = get_w("wv_dv"), wo = get_w("wo_ud");
      auto rp = read_tensor_bf16(base_sf, PFX + ap + "rel_logits_proj.proj");

      // 64-aligned row order: [Q(3072) | Rel(384) | Gate(3072) | Sink(24) | Pad(40 zeros) | K(1024) | V(1024)]
      const size_t qrsg_pad_elems = size_t(QRSG_PAD) * HIDDEN_SIZE;
      const size_t kv_pad_elems   = size_t(KV_ALL_PAD) * HIDDEN_SIZE;
      if (!is_glob) {
        std::vector<uint16_t> packed;
        packed.reserve(size_t(QKVRSG_DIM) * HIDDEN_SIZE);
        packed.insert(packed.end(), wq.begin(), wq.end());
        packed.insert(packed.end(), wr.begin(), wr.end());
        packed.insert(packed.end(), wg.begin(), wg.end());
        packed.insert(packed.end(), ws.begin(), ws.end());
        packed.insert(packed.end(), qrsg_pad_elems, 0u);
        packed.insert(packed.end(), wk.begin(), wk.end());
        packed.insert(packed.end(), wv.begin(), wv.end());
        dst.w_qkvrsg = re.arena.alloc<__nv_bfloat16>(packed.size(), "w_qkvrsg");
        dst.w_qrsg = dst.w_qkvrsg;
        CUDA_CHECK(cudaMemcpy(dst.w_qkvrsg, packed.data(), packed.size() * 2, cudaMemcpyHostToDevice));
      } else {
        std::vector<uint16_t> qrsg;
        qrsg.reserve(size_t(QRSG_DIM) * HIDDEN_SIZE);
        qrsg.insert(qrsg.end(), wq.begin(), wq.end());
        qrsg.insert(qrsg.end(), wr.begin(), wr.end());
        qrsg.insert(qrsg.end(), wg.begin(), wg.end());
        qrsg.insert(qrsg.end(), ws.begin(), ws.end());
        qrsg.insert(qrsg.end(), qrsg_pad_elems, 0u);
        dst.w_qrsg = re.arena.alloc<__nv_bfloat16>(qrsg.size(), "w_qrsg");
        CUDA_CHECK(cudaMemcpy(dst.w_qrsg, qrsg.data(), qrsg.size() * 2, cudaMemcpyHostToDevice));

        auto kp = read_tensor_bf16(base_sf, PFX + ap + "k_sconv.weight_proj");
        auto vp = read_tensor_bf16(base_sf, PFX + ap + "v_sconv.weight_proj");
        std::vector<uint16_t> ka = wk; ka.insert(ka.end(), kp.begin(), kp.end()); ka.insert(ka.end(), kv_pad_elems, 0u);
        std::vector<uint16_t> va = wv; va.insert(va.end(), vp.begin(), vp.end()); va.insert(va.end(), kv_pad_elems, 0u);
        dst.w_k_all = re.arena.alloc<__nv_bfloat16>(ka.size(), "w_k_all");
        dst.w_v_all = re.arena.alloc<__nv_bfloat16>(va.size(), "w_v_all");
        CUDA_CHECK(cudaMemcpy(dst.w_k_all, ka.data(), ka.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dst.w_v_all, va.data(), va.size() * 2, cudaMemcpyHostToDevice));
      }
      dst.wo_ud = re.arena.alloc<__nv_bfloat16>(wo.size(), "wo_ud");
      CUDA_CHECK(cudaMemcpy(dst.wo_ud, wo.data(), wo.size() * 2, cudaMemcpyHostToDevice));
      dst.rel_proj = re.arena.alloc<__nv_bfloat16>(rp.size(), "rel_proj");
      CUDA_CHECK(cudaMemcpy(dst.rel_proj, rp.data(), rp.size() * 2, cudaMemcpyHostToDevice));
      // Pre-transpose frozen rel_proj [REL_DIM=16, REL_EXTENT=1024] -> [1024, 16] once at init (-2,304 launches/step!).
      std::vector<uint16_t> rp_t(size_t(REL_EXTENT) * REL_DIM);
      for (int rr = 0; rr < REL_DIM; ++rr) {
        for (int dd = 0; dd < REL_EXTENT; ++dd) {
          rp_t[size_t(dd) * REL_DIM + rr] = rp[size_t(rr) * REL_EXTENT + dd];
        }
      }
      dst.rel_proj_t = re.arena.alloc<__nv_bfloat16>(rp_t.size(), "rel_proj_t");
      CUDA_CHECK(cudaMemcpy(dst.rel_proj_t, rp_t.data(), rp_t.size() * 2, cudaMemcpyHostToDevice));
    };
    pack_layer_dense(re.teacher_dense[l], true);
    pack_layer_dense(re.student_dense[l], false);

    // Shared frozen norms, clips, k/v convs, router
    LayerSharedFrozen &sf = re.shared_frozen[l];
    auto up_f32 = [&](const std::vector<float> &v, const char *nm) -> float * {
      float *p = re.arena.alloc<float>(v.size(), nm);
      CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
      return p;
    };
    auto up_bf16 = [&](const std::vector<uint16_t> &v, const char *nm) -> __nv_bfloat16 * {
      __nv_bfloat16 *p = re.arena.alloc<__nv_bfloat16>(v.size(), nm);
      CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
      return p;
    };
    if (!is_glob) {
      sf.attn_norm = up_f32(read_tensor_f32(base_sf, PFX + lp + "attn_norm.weight"), "attn_norm");
      sf.k_sconv_w = up_f32(read_tensor_f32(base_sf, PFX + ap + "k_sconv.weight"), "k_sconv_w");
      sf.v_sconv_w = up_f32(read_tensor_f32(base_sf, PFX + ap + "v_sconv.weight"), "v_sconv_w");
    } else {
      sf.q_input_norm = up_f32(read_tensor_f32(base_sf, PFX + lp + "q_input_norm.weight"), "q_input_norm");
      sf.k_input_norm = up_f32(read_tensor_f32(base_sf, PFX + lp + "k_input_norm.weight"), "k_input_norm");
      sf.v_input_norm = up_f32(read_tensor_f32(base_sf, PFX + lp + "v_input_norm.weight"), "v_input_norm");
      auto transpose_static = [&](const std::string &kname) {
        auto sw = read_tensor_f32(base_sf, kname); // [4, 1024] -> [1024, 4]
        std::vector<float> tr_sw(KV_PROJ_DIM * SCONV_TAPS);
        for (int tap = 0; tap < SCONV_TAPS; ++tap)
          for (int c = 0; c < KV_PROJ_DIM; ++c)
            tr_sw[c * SCONV_TAPS + tap] = sw[tap * KV_PROJ_DIM + c];
        return up_f32(tr_sw, "kv_static_w");
      };
      sf.k_sconv_w = transpose_static(PFX + ap + "k_sconv.static_w");
      sf.v_sconv_w = transpose_static(PFX + ap + "v_sconv.static_w");
    }
    sf.mlp_norm     = up_f32(read_tensor_f32(base_sf, PFX + lp + "mlp_norm.weight"), "mlp_norm");
    sf.q_l2_scale   = up_f32(read_tensor_f32(base_sf, PFX + ap + "q_l2_clip.scale"), "q_l2_scale");
    sf.rel_l2_scale = up_f32(read_tensor_f32(base_sf, PFX + ap + "rel_l2_clip.scale"), "rel_l2_scale");
    sf.gate_weight  = up_bf16(read_tensor_bf16(base_sf, PFX + lp + "mlp.gate.weight"), "gate_weight");
    sf.gate_bias    = up_f32(read_tensor_f32(base_sf, PFX + lp + "mlp.gate.bias"),   "gate_bias");

    // Immutable base Teacher continuous modules (~60 MiB total across 24L; never drifts with student!)
    LayerTeacherContinuous &tc = re.teacher_cont[l];
    tc.attn_sconv = upload_f32_vec(read_tensor_f32(base_sf, PFX + lp + "attn_sconv.weight"), "t_attn_sconv");
    tc.mlp_sconv  = upload_f32_vec(read_tensor_f32(base_sf, PFX + lp + "mlp_sconv.weight"),  "t_mlp_sconv");
    if (l > 0) {
      tc.attn_query = upload_f32_vec(read_tensor_f32(base_sf, PFX + "attn_res.attn_queries." + std::to_string(l - 1)), "t_attn_q");
    }
    tc.mlp_query = upload_f32_vec(read_tensor_f32(base_sf, PFX + "attn_res.mlp_queries." + std::to_string(l)), "t_mlp_q");
    if (l >= LOOP_CORE_START && l < LOOP_CORE_END) {
      const char *cnames[4] = {"attn", "k", "v", "mlp"};
      for (int c = 0; c < 4; ++c) {
        std::string cp = PFX + lp + "controllers." + cnames[c] + ".";
        tc.ctrl_down[c] = upload_bf16_from_f32(read_tensor_f32(base_sf, cp + "down_weight"), "t_ctrl_dn");
        auto tfw = read_tensor_f32(base_sf, cp + "forget_weight");
        auto tgw = read_tensor_f32(base_sf, cp + "gain_weight");
        tfw.insert(tfw.end(), tgw.begin(), tgw.end());
        tc.ctrl_fg[c] = upload_bf16_from_f32(tfw, "t_ctrl_fg");
      }
    }

    // Trainable continuous layer modules (sconv, queries, loop controllers; always L2-anchored to shipped base!)
    LayerTrainable &tr = re.trainable[l];
    {
      auto anc = load_shipped_f32(lp + "attn_sconv.weight");
      alloc_trainable_param(re, tr.attn_sconv, lp + "attn_sconv.weight",
                            load_continuous_f32(lp + "attn_sconv.weight"),
                            cfg.lr_sconv, cfg.l2_anchor, true, false, need_train && cfg.train_sconv, need_ema, &anc);
    }
    {
      auto anc = load_shipped_f32(lp + "mlp_sconv.weight");
      alloc_trainable_param(re, tr.mlp_sconv, lp + "mlp_sconv.weight",
                            load_continuous_f32(lp + "mlp_sconv.weight"),
                            cfg.lr_sconv, cfg.l2_anchor, true, false, need_train && cfg.train_sconv, need_ema, &anc);
    }
    if (l > 0) {
      auto anc = load_shipped_f32("attn_res.attn_queries." + std::to_string(l - 1));
      alloc_trainable_param(re, tr.attn_query, "attn_res.attn_queries." + std::to_string(l - 1),
                            load_continuous_f32("attn_res.attn_queries." + std::to_string(l - 1)),
                            cfg.lr_queries, cfg.l2_anchor, true, false, need_train && cfg.train_queries, need_ema, &anc);
    }
    {
      auto anc = load_shipped_f32("attn_res.mlp_queries." + std::to_string(l));
      alloc_trainable_param(re, tr.mlp_query, "attn_res.mlp_queries." + std::to_string(l),
                            load_continuous_f32("attn_res.mlp_queries." + std::to_string(l)),
                            cfg.lr_queries, cfg.l2_anchor, true, false, need_train && cfg.train_queries, need_ema, &anc);
    }
    if (l >= LOOP_CORE_START && l < LOOP_CORE_END) {
      const char *cnames[4] = {"attn", "k", "v", "mlp"};
      for (int c = 0; c < 4; ++c) {
        std::string cp = lp + "controllers." + cnames[c] + ".";
        auto anc_d = load_shipped_f32(cp + "down_weight");
        alloc_trainable_param(re, tr.ctrl_down[c], cp + "down_weight", load_continuous_f32(cp + "down_weight"),
                              cfg.lr_controllers, cfg.l2_anchor, true, true, need_train && cfg.train_controllers, need_ema, &anc_d);
        auto fw = load_continuous_f32(cp + "forget_weight");
        auto gw = load_continuous_f32(cp + "gain_weight");
        fw.insert(fw.end(), gw.begin(), gw.end());
        auto anc_fg = load_shipped_f32(cp + "forget_weight");
        auto anc_g  = load_shipped_f32(cp + "gain_weight");
        anc_fg.insert(anc_fg.end(), anc_g.begin(), anc_g.end());
        alloc_trainable_param(re, tr.ctrl_fg[c], cp + "fg_weight", fw,
                              cfg.lr_controllers, cfg.l2_anchor, true, true, need_train && cfg.train_controllers, need_ema, &anc_fg);
      }
    }

    // Native Teacher Expert Bank (64 local experts/GPU; de-interleave W13 gate/up & pre-swizzle scales ONCE!)
    TeacherExpertBankDev &tb = re.teacher_experts[l];
    tb.is_nvfp4 = is_nvfp4_teacher_layer(l);
    const std::string ep = PFX + lp + "mlp.experts.";
    const int k_pack = tb.is_nvfp4 ? 2 : 1;
    const int blk_sz = tb.is_nvfp4 ? NVFP4_BLOCK : MXFP8_BLOCK;

    // W13 codes [64, 2304, 2304/k_pack] de-interleaved (even rows -> 0..1151, odd rows -> 1152..2303)
    {
      const size_t row_b = HIDDEN_SIZE / k_pack;
      const size_t exp_b = size_t(EXPERT_GU_OUT) * row_b;
      const uint8_t *src_c = base_sf.raw_ptr(ep + "w13_weight") + size_t(re.ep_start) * exp_b;
      std::vector<uint8_t> deint_c(size_t(LOCAL_EXPERTS) * exp_b);
      for (int e = 0; e < LOCAL_EXPERTS; ++e) {
        const uint8_t *se = src_c + size_t(e) * exp_b;
        uint8_t *de = deint_c.data() + size_t(e) * exp_b;
        for (int i = 0; i < EXPERT_INTER; ++i) {
          std::memcpy(de + size_t(i) * row_b,                se + size_t(2 * i) * row_b,     row_b);
          std::memcpy(de + size_t(EXPERT_INTER + i) * row_b, se + size_t(2 * i + 1) * row_b, row_b);
        }
      }
      tb.w13_codes = re.arena.alloc<uint8_t>(deint_c.size(), "t_w13_codes");
      CUDA_CHECK(cudaMemcpy(tb.w13_codes, deint_c.data(), deint_c.size(), cudaMemcpyHostToDevice));

      // W13 scales de-interleaved + swizzled to CUTLASS Sm100 SfAtom
      const size_t s_row_b = HIDDEN_SIZE / blk_sz;
      const size_t s_exp_b = size_t(EXPERT_GU_OUT) * s_row_b;
      const uint8_t *src_s = base_sf.raw_ptr(ep + "w13_weight_scale") + size_t(re.ep_start) * s_exp_b;
      raw_scale_tmp.resize(size_t(LOCAL_EXPERTS) * s_exp_b);
      for (int e = 0; e < LOCAL_EXPERTS; ++e) {
        const uint8_t *se = src_s + size_t(e) * s_exp_b;
        uint8_t *de = raw_scale_tmp.data() + size_t(e) * s_exp_b;
        for (int i = 0; i < EXPERT_INTER; ++i) {
          std::memcpy(de + size_t(i) * s_row_b,                se + size_t(2 * i) * s_row_b,     s_row_b);
          std::memcpy(de + size_t(EXPERT_INTER + i) * s_row_b, se + size_t(2 * i + 1) * s_row_b, s_row_b);
        }
      }
      CUDA_CHECK(cudaMemcpyAsync(dev_raw_scale_tmp, raw_scale_tmp.data(), raw_scale_tmp.size(),
                                 cudaMemcpyHostToDevice, re.p2p.compute_stream));
      size_t swiz_b = size_t(LOCAL_EXPERTS) * ((EXPERT_GU_OUT + 127) & ~127) * (((HIDDEN_SIZE / blk_sz) + 3) & ~3);
      tb.w13_scales = re.arena.alloc<uint8_t>(swiz_b, "t_w13_scales");
      swizzle_teacher_weight_scales_sm100(dev_raw_scale_tmp, tb.w13_scales, LOCAL_EXPERTS,
                                          EXPERT_GU_OUT, HIDDEN_SIZE, tb.is_nvfp4, re.p2p.compute_stream);
      CUDA_CHECK(cudaStreamSynchronize(re.p2p.compute_stream));
    }
    // W2 codes [64, 2304, 1152/k_pack] (no interleave!)
    {
      const size_t exp_b = size_t(HIDDEN_SIZE) * (EXPERT_INTER / k_pack);
      const uint8_t *src_c = base_sf.raw_ptr(ep + "w2_weight") + size_t(re.ep_start) * exp_b;
      tb.w2_codes = re.arena.alloc<uint8_t>(size_t(LOCAL_EXPERTS) * exp_b, "t_w2_codes");
      CUDA_CHECK(cudaMemcpy(tb.w2_codes, src_c, size_t(LOCAL_EXPERTS) * exp_b, cudaMemcpyHostToDevice));

      const size_t s_exp_b = size_t(HIDDEN_SIZE) * (EXPERT_INTER / blk_sz);
      const uint8_t *src_s = base_sf.raw_ptr(ep + "w2_weight_scale") + size_t(re.ep_start) * s_exp_b;
      CUDA_CHECK(cudaMemcpyAsync(dev_raw_scale_tmp, src_s, size_t(LOCAL_EXPERTS) * s_exp_b,
                                 cudaMemcpyHostToDevice, re.p2p.compute_stream));
      size_t swiz_b = size_t(LOCAL_EXPERTS) * ((HIDDEN_SIZE + 127) & ~127) * (((EXPERT_INTER / blk_sz) + 3) & ~3);
      tb.w2_scales = re.arena.alloc<uint8_t>(swiz_b, "t_w2_scales");
      swizzle_teacher_weight_scales_sm100(dev_raw_scale_tmp, tb.w2_scales, LOCAL_EXPERTS,
                                          HIDDEN_SIZE, EXPERT_INTER, tb.is_nvfp4, re.p2p.compute_stream);
      CUDA_CHECK(cudaStreamSynchronize(re.p2p.compute_stream));
    }
    if (tb.is_nvfp4) {
      auto make_fac = [&](const std::string &wname) -> float * {
        auto am = read_tensor_f32(base_sf, ep + wname + "_weight_amax");
        auto dn = read_tensor_f32(base_sf, ep + wname + "_weight_outer_scale_denominator");
        std::vector<float> f(LOCAL_EXPERTS);
        for (int e = 0; e < LOCAL_EXPERTS; ++e) {
          int ge = re.ep_start + e;
          f[e] = am[ge] / dn[(dn.size() == 1) ? 0 : ge];
        }
        return up_f32(f, "t_factor");
      };
      tb.w13_factor = make_fac("w13");
      tb.w2_factor  = make_fac("w2");
    }
    tb.w13_fp8_sc = re.arena.alloc<float>(LOCAL_EXPERTS, "t_w13_fp8_sc");
    tb.w2_fp8_sc  = re.arena.alloc<float>(LOCAL_EXPERTS, "t_w2_fp8_sc");
    compute_teacher_fp8_scales_sm100(tb, tb.w13_fp8_sc, tb.w2_fp8_sc, re.p2p.compute_stream);
    if (re.teacher_fp8_resident) {
      re.t_res_w13_f8[l] = re.arena.alloc<__nv_fp8_e4m3>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, "t_res_w13_f8");
      re.t_res_w2_f8[l]  = re.arena.alloc<__nv_fp8_e4m3>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER,  "t_res_w2_f8");
      unpack_teacher_experts_fp8_sm100(tb, re.t_res_w13_f8[l], re.t_res_w2_f8[l], re.p2p.compute_stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(re.p2p.compute_stream));

    // Student Expert Bank (single shared FP8 bank + optional BF16 _deferred_dw)
    StudentExpertBankDev &sb = re.student_experts[l];
    sb.w13_f8 = re.arena.alloc<__nv_fp8_e4m3>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, "s_w13_f8");
    sb.w13_sc = re.arena.alloc<float>(LOCAL_EXPERTS, "s_w13_sc");
    sb.w2_f8  = re.arena.alloc<__nv_fp8_e4m3>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER, "s_w2_f8");
    sb.w2_sc  = re.arena.alloc<float>(LOCAL_EXPERTS, "s_w2_sc");
    if (need_dw) {
      if (re.shared_dw_mode) {
        sb.dw13 = shared_dw13;
        sb.dw2  = shared_dw2;
      } else {
        sb.dw13 = re.arena.alloc<__nv_bfloat16>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, "s_dw13");
        sb.dw2  = re.arena.alloc<__nv_bfloat16>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER,  "s_dw2");
      }
    }

    // Load Box-12 Trellis Bitplanes for local experts [ep_start, ep_end)
    auto load_box12_part = [&](const std::string &part_name, int rows, int cols,
                               TrellisBucketDev buckets[4], TrainableParam scale_p[4], Box12BucketHostMeta meta[4]) {
      for (int bi = 0; bi < 4; ++bi) {
        int bits = bi + 2;
        std::string fname = "layer" + std::to_string(l) + "." + part_name + ".fit-" + cfg.fit_tag
                          + ".b" + std::to_string(bits) + ".safetensors";
        std::string fpath = cfg.fit_dir + "/" + fname;
        struct stat st_b{};
        if (::stat(fpath.c_str(), &st_b) != 0) continue;

        st::SafeTensorsFile bf(fpath);
        const int32_t *eids = bf.ptr<int32_t>("experts");
        const float *scs    = bf.ptr<float>("scale");
        int n_file_e = static_cast<int>(bf.info("experts").numel());

        meta[bi].bits = bits;
        meta[bi].rows = rows;
        meta[bi].cols = cols;
        meta[bi].filename = fname;
        meta[bi].global_experts.assign(eids, eids + n_file_e);
        for (const auto &kv : bf.metadata_ordered) {
          meta[bi].orig_meta_keys.push_back(kv.first);
          meta[bi].orig_meta_vals.push_back(kv.second);
          if (!cfg.skip_input_sha_check && kv.first == "table_sha256" && kv.second != loaded_table_shas[bi]) {
            throw std::runtime_error("Box-12 table_sha256 mismatch in " + fname +
                                     " (header=" + kv.second + " vs loaded_table=" + loaded_table_shas[bi] + ")");
          }
        }

        std::vector<int32_t> loc_slots;
        std::vector<float> loc_scales;
        for (int i = 0; i < n_file_e; ++i) {
          if (eids[i] >= re.ep_start && eids[i] < re.ep_end) {
            meta[bi].local_slot_to_file_idx.push_back(i);
            loc_slots.push_back(eids[i] - re.ep_start);
            loc_scales.push_back(scs[i]);
          }
        }
        int ne = static_cast<int>(loc_slots.size());
        if (ne == 0) continue;

        TrellisBucketDev &bk = buckets[bi];
        bk.bits = bits;
        bk.num_experts = ne;
        bk.rows = rows;
        bk.cols = cols;
        bk.table = re.trellis_tables[bi].master_f32;
        int32_t *slots_dev = re.arena.alloc<int32_t>(ne, "b12_slots");
        CUDA_CHECK(cudaMemcpy(slots_dev, loc_slots.data(), size_t(ne) * 4, cudaMemcpyHostToDevice));
        bk.local_slots = slots_dev;

        alloc_trainable_param(re, scale_p[bi], "L" + std::to_string(l) + "." + part_name + ".b" + std::to_string(bits) + ".scale",
                              loc_scales, cfg.lr_scale, 0.0f, false, false, need_train && cfg.train_scales, need_ema);
        bk.scale = scale_p[bi].master_f32;

        // Copy start_state [ne, rows] & planes [ne, rows, cols/8] for local experts
        const size_t col_bytes = size_t(cols) / 8;
        std::vector<uint8_t> h_ss(size_t(ne) * rows);
        const uint8_t *f_ss = bf.raw_ptr("start_state");
        for (int j = 0; j < ne; ++j) {
          std::memcpy(h_ss.data() + size_t(j) * rows, f_ss + size_t(meta[bi].local_slot_to_file_idx[j]) * rows, rows);
        }
        bk.start_state = re.arena.alloc<uint8_t>(h_ss.size(), "b12_ss");
        CUDA_CHECK(cudaMemcpy(bk.start_state, h_ss.data(), h_ss.size(), cudaMemcpyHostToDevice));

        std::vector<uint8_t> h_pl(size_t(ne) * rows * col_bytes);
        for (int p = 0; p < bits; ++p) {
          const uint8_t *f_pl = bf.raw_ptr("plane." + std::to_string(p));
          for (int j = 0; j < ne; ++j) {
            std::memcpy(h_pl.data() + size_t(j) * rows * col_bytes,
                        f_pl + size_t(meta[bi].local_slot_to_file_idx[j]) * rows * col_bytes,
                        size_t(rows) * col_bytes);
          }
          bk.planes[p] = re.arena.alloc<uint8_t>(h_pl.size(), "b12_plane");
          CUDA_CHECK(cudaMemcpy(bk.planes[p], h_pl.data(), h_pl.size(), cudaMemcpyHostToDevice));
        }

        if (need_codes) {
          size_t n_el  = size_t(ne) * rows * cols;
          size_t n_blk = n_el / TRELLIS_OPT_BLOCK;
          bk.delta_u_i16 = re.arena.alloc<int16_t>(n_el, "b12_du");
          bk.m_q         = re.arena.alloc<int8_t>(n_el,  "b12_mq");
          bk.v_q         = re.arena.alloc<uint8_t>(n_el, "b12_vq");
          bk.m_scale     = re.arena.alloc<float>(n_blk,  "b12_msc");
          bk.v_scale     = re.arena.alloc<float>(n_blk,  "b12_vsc");
        }
      }
    };
    load_box12_part("gate-up", EXPERT_GU_OUT, HIDDEN_SIZE, re.trellis_gu[l], re.trellis_scale_gu[l], re.box12_meta_gu[l]);
    load_box12_part("down",    HIDDEN_SIZE,   EXPERT_INTER, re.trellis_dn[l], re.trellis_scale_dn[l], re.box12_meta_dn[l]);
    // Fail-closed expert coverage check: every local expert [0, 64) must appear exactly once per part!
    auto check_coverage = [&](const char *part_lbl, const Box12BucketHostMeta meta[4]) {
      std::vector<int> seen(LOCAL_EXPERTS, 0);
      for (int bi = 0; bi < 4; ++bi) {
        for (int ge : meta[bi].global_experts) {
          if (ge >= re.ep_start && ge < re.ep_end) seen[ge - re.ep_start]++;
        }
      }
      for (int e = 0; e < LOCAL_EXPERTS; ++e) {
        if (seen[e] != 1) {
          throw std::runtime_error("Box-12 expert coverage error layer=" + std::to_string(l) +
                                   " part=" + part_lbl + " local_expert=" + std::to_string(e) +
                                   " seen=" + std::to_string(seen[e]));
        }
      }
    };
    check_coverage("gate-up", re.box12_meta_gu[l]);
    check_coverage("down",    re.box12_meta_dn[l]);
  }

  // ---- Allocate Transient Forward/Backward Buffers & Device Batch Arrays ----
  re.dev_input_ids  = re.arena.alloc<uint32_t>(t_max, "dev_ids");
  re.dev_labels     = re.arena.alloc<int32_t>(t_max, "dev_lbl");
  re.dev_abs_pos    = re.arena.alloc<int32_t>(t_max, "dev_abs_pos");
  re.dev_conv_pos   = re.arena.alloc<int32_t>(t_max, "dev_conv_pos");
  re.dev_valid_mask = re.arena.alloc<uint8_t>(t_max, "dev_valid");
  re.dev_tok_w      = re.arena.alloc<float>(t_max, "dev_tok_w");
  re.dev_text_w     = re.arena.alloc<float>(t_max, "dev_text_w");
  re.dev_hid_w      = re.arena.alloc<float>(t_max, "dev_hid_w");
  re.dev_cu_seqlens = re.arena.alloc<int32_t>(t_max + 2, "dev_cu_seq");

  re.tmp_qkvrsg  = re.arena.alloc<__nv_bfloat16>(size_t(re.t_proj_cap) * QKVRSG_DIM, "tmp_qkvrsg");
  // Allocate 6-slot event-synced pinned host batch staging ring (zero pageable H2D stream syncs!).
  for (uint32_t s = 0; s < RankEngine::kPinnedSlots; ++s) {
    auto &ph = re.pinned_ring[s];
    CUDA_CHECK(cudaHostAlloc(&ph.ids,   size_t(t_max) * 4,     cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ph.lbl,   size_t(t_max) * 4,     cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ph.abs,   size_t(t_max) * 4,     cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ph.conv,  size_t(t_max) * 4,     cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ph.val,   size_t(t_max),         cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ph.tw,    size_t(t_max) * 4,     cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ph.txw,   size_t(t_max) * 4,     cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ph.hw,    size_t(t_max) * 4,     cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ph.cuseq, size_t(t_max + 2) * 4, cudaHostAllocDefault));
    ph.kr = static_cast<uint8_t *>(std::malloc(size_t(t_max)));
    if (!ph.kr) throw std::bad_alloc();
    CUDA_CHECK(cudaEventCreateWithFlags(&ph.ready_ev, cudaEventDisableTiming));
    ph.in_use = false;
  }
  re.tmp_k_all   = re.arena.alloc<__nv_bfloat16>(size_t(re.t_proj_cap) * KV_ALL_DIM, "tmp_k_all");
  re.tmp_v_all   = re.arena.alloc<__nv_bfloat16>(size_t(re.t_proj_cap) * KV_ALL_DIM, "tmp_v_all");
  re.tmp_q_raw   = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * Q_PROJ_DIM, "tmp_q_raw");
  re.tmp_rel_raw = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * REL_PROJ_DIM, "tmp_rel_raw");
  re.tmp_sink    = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * QUERY_HEADS, "tmp_sink");
  re.tmp_gate    = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * Q_PROJ_DIM, "tmp_gate");
  re.tmp_k_raw   = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * KV_PROJ_DIM, "tmp_k_raw");
  re.tmp_v_raw   = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * KV_PROJ_DIM, "tmp_v_raw");
  re.tmp_k_dyn   = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * KV_HEADS * SCONV_TAPS, "tmp_k_dyn");
  re.tmp_v_dyn   = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * KV_HEADS * SCONV_TAPS, "tmp_v_dyn");
  re.tmp_k_conv  = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * KV_PROJ_DIM, "tmp_k_conv");
  re.tmp_v_conv  = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * KV_PROJ_DIM, "tmp_v_conv");
  re.tmp_v_ir    = re.arena.alloc<float>(size_t(t_max) * KV_HEADS, "tmp_v_ir");
  re.tmp_q       = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * Q_PROJ_DIM, "tmp_q");
  re.tmp_k       = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * KV_PROJ_DIM, "tmp_k");
  re.tmp_v       = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * KV_PROJ_DIM, "tmp_v");
  re.tmp_rel     = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * REL_PROJ_DIM, "tmp_rel");
  re.tmp_gated   = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * Q_PROJ_DIM, "tmp_gated");
  re.tmp_att_wo  = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * HIDDEN_SIZE, "tmp_att_wo");
  re.tmp_exp_out = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * HIDDEN_SIZE, "tmp_exp_out");
  re.tmp_dm_out  = re.arena.alloc<__nv_bfloat16>(size_t(3) * t_max * HIDDEN_SIZE, "tmp_dm_out");
  re.tmp_msg_out = re.arena.alloc<__nv_bfloat16>(size_t(3) * t_max * HIDDEN_SIZE, "tmp_msg_out");

  // Teacher packed hidden outputs & taps (only 1 buffer needed in Eval & TrainLong!)
  const int n_tbuf = (is_eval || cfg.mode == RunMode::TrainLong) ? 1 : std::min(cfg.teacher_pack_mbs, 4);
  for (int m = 0; m < n_tbuf; ++m) {
    re.teacher_final_h[m] = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "t_final_h");
    if (need_train && cfg.hidden_align_weight > 0.0f) {
      for (int ti = 0; ti < 4; ++ti) {
        re.teacher_taps[m][ti] = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "t_tap");
      }
    }
  }
  re.fin_out = re.arena.alloc<__nv_bfloat16>(size_t(t_max) * HIDDEN_SIZE, "fin_out");

  if (need_train) {
    for (int ti = 0; ti < 4; ++ti) {
      re.student_taps[ti] = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "s_tap");
    }
    re.bwd_dh      = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "bwd_dh");
    re.bwd_dres    = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "bwd_dres");
    for (int i = 0; i < 8; ++i) re.bwd_d_aux[i] = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "bwd_daux");
    re.bwd_dq      = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * Q_PROJ_DIM, "bwd_dq");
    re.bwd_dk      = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * KV_PROJ_DIM, "bwd_dk");
    re.bwd_dv      = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * KV_PROJ_DIM, "bwd_dv");
    re.bwd_drel    = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * REL_PROJ_DIM, "bwd_drel");
    re.bwd_dsink   = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * QUERY_HEADS, "bwd_dsink");
    re.bwd_dgate   = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * Q_PROJ_DIM, "bwd_dgate");
    re.bwd_dattn_o = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * Q_PROJ_DIM, "bwd_dattn_o");
    re.bwd_dqi     = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "bwd_dqi");
    re.bwd_dki     = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "bwd_dki");
    re.bwd_dvi     = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "bwd_dvi");
    re.bwd_dmsg    = re.arena.alloc<__nv_bfloat16>(size_t(3) * t_student * HIDDEN_SIZE, "bwd_dmsg");
    re.bwd_dmi     = re.arena.alloc<__nv_bfloat16>(size_t(3) * t_student * HIDDEN_SIZE, "bwd_dmi");
    re.bwd_d_kdyn  = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * KV_HEADS * SCONV_TAPS, "bwd_dkdyn");
    re.bwd_d_vdyn  = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * KV_HEADS * SCONV_TAPS, "bwd_dvdyn");
    re.bwd_d_kraw  = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * KV_PROJ_DIM, "bwd_dkraw");
    re.bwd_d_vraw  = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * KV_PROJ_DIM, "bwd_dvraw");

    re.fin_hidden_in = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "fin_hid_in");
    re.fin_dm_w      = re.arena.alloc<float>(size_t(t_student) * 5, "fin_dm_w");
    re.fin_dm_ir     = re.arena.alloc<float>(size_t(t_student) * 5, "fin_dm_ir");
    re.fin_rn_ir     = re.arena.alloc<float>(t_student, "fin_rn_ir");

    // Unified visit-level activation checkpointing:
    //   ac_stride == 0: save all 48 visits (TrainPhase1 & TrainPhase3 default: 0 recomputes, 171.7/173.75 GiB!)
    //   ac_stride >  1: skip saving full VisitActivations every ac_stride visits (sliding only)
    //   ac_stride == 1: full 6-visit block AC (TrainLong 256K -> 0/48 full + 1 recompute_act + 6 rolling block_h)
    const int eff_ac = (cfg.ac_stride >= 0)
        ? cfg.ac_stride
        : (cfg.mode == RunMode::TrainLong ? 1 : 0);

    const size_t t_moe_stu = size_t(std::min(t_student, re.t_moe_cap)) * world_size;
    const size_t max_r_stu = t_moe_stu * TOP_K;

    auto alloc_visit_act = [&](VisitActivations &a, bool is_glob_v, bool need_msg_bufs, bool need_rn_bufs,
                               int nq_attn, int s_attn, int s_mlp, int s_msg) {
      a.hidden_in = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "act_h");
      a.res       = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "act_res");
      a.att_wo    = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "act_awo");
      a.gate      = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * Q_PROJ_DIM,  "act_gate");
      a.q_raw     = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * Q_PROJ_DIM,  "act_qraw");
      a.rel_raw   = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * REL_PROJ_DIM,"act_rraw");
      a.sink      = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * QUERY_HEADS, "act_sink");
      a.k_raw     = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * KV_PROJ_DIM, "act_kraw");
      a.v_raw     = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * KV_PROJ_DIM, "act_vraw");
      if (is_glob_v) {
        a.k_dyn   = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * KV_HEADS * SCONV_TAPS, "act_kdyn");
        a.v_dyn   = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * KV_HEADS * SCONV_TAPS, "act_vdyn");
      }
      a.attn_out = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * Q_PROJ_DIM, "act_ao");
      a.lse_tot  = re.arena.alloc<float>(size_t(t_student) * QUERY_HEADS, "act_lse");
      a.mlp_in   = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "act_mi");
      a.exp_out  = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "act_eo");

      a.dm_attn_stride = s_attn;
      a.dm_mlp_stride  = s_mlp;
      a.dm_msg_stride  = s_msg;
      if (s_attn > 0) {
        a.dm_attn_w  = re.arena.alloc<float>(size_t(t_student) * nq_attn * s_attn, "act_dmaw");
        a.dm_attn_ir = re.arena.alloc<float>(size_t(t_student) * s_attn, "act_dmair");
      }
      a.dm_mlp_w   = re.arena.alloc<float>(size_t(t_student) * s_mlp, "act_dmmw");
      a.dm_mlp_ir  = re.arena.alloc<float>(size_t(t_student) * s_mlp, "act_dmmir");
      if (need_msg_bufs) {
        a.dm_msg_a_w  = re.arena.alloc<float>(size_t(t_student) * 3 * s_msg, "act_dmmaw");
        a.dm_msg_a_ir = re.arena.alloc<float>(size_t(t_student) * s_msg, "act_dmmair");
        a.dm_msg_m_w  = re.arena.alloc<float>(size_t(t_student) * s_msg, "act_dmmmw");
        a.dm_msg_m_ir = re.arena.alloc<float>(size_t(t_student) * s_msg, "act_dmmmir");
        for (int c = 0; c < 4; ++c) {
          a.mg_lr[c]  = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * CTRL_GATE_RANK, "act_mglr");
          a.mg_irx[c] = re.arena.alloc<float>(t_student, "act_mgirx");
          a.mg_irm[c] = re.arena.alloc<float>(t_student, "act_mgirm");
          a.mg_iry[c] = re.arena.alloc<float>(t_student, "act_mgiry");
        }
      }
      if (need_rn_bufs) {
        a.rn_q_ir   = re.arena.alloc<float>(t_student, "act_rnq");
        if (is_glob_v) {
          a.rn_k_ir = re.arena.alloc<float>(t_student, "act_rnk");
          a.rn_v_ir = re.arena.alloc<float>(t_student, "act_rnv");
        }
        a.rn_mlp_ir = re.arena.alloc<float>(t_student, "act_rnm");
      }

      a.moe_saved.gu_save_f8 = re.arena.alloc<__nv_fp8_e4m3>(max_r_stu * EXPERT_GU_OUT, "act_gusave");
      a.moe_saved.gu_save_sc = re.arena.alloc<float>(max_r_stu, "act_gusc");
      a.moe_saved.offs       = re.arena.alloc<int32_t>(LOCAL_EXPERTS + 1, "act_offs");
      a.moe_saved.perm       = re.arena.alloc<int32_t>(max_r_stu, "act_perm");
      a.moe_saved.inv_perm        = re.arena.alloc<int32_t>(max_r_stu, "act_invp");
      a.moe_saved.rw              = re.arena.alloc<float>(max_r_stu, "act_rw");
      a.moe_saved.act_expert_amax = re.arena.alloc<float>(LOCAL_EXPERTS, "act_exp_amax");
    };

    bool any_recompute = false;
    for (int v = 0; v < NUM_VISITS; ++v) {
      VisitSpec vs = visit_spec(v);
      const int l = vs.layer;
      const int n_blk = (l == 0) ? 0 : (l < 6 ? 1 : (l < 18 ? (1 + (l > 6 ? 1 : 0) + (l > 12 ? 1 : 0)) : (3 + (l > 18 ? 1 : 0))));
      const int s_attn = (l == 0) ? 0 : (n_blk + 1);
      const int s_mlp  = n_blk + (is_block_boundary(l) ? 1 : 0) + 1;
      const int s_msg  = vs.has_msg ? 2 : 0;
      const int nq_attn = vs.is_global ? 3 : 1;
      bool save_full = (eff_ac == 0) || (eff_ac > 1 && (((v % eff_ac) != (eff_ac - 2)) || vs.is_global));
      re.visit_saved_full[v] = save_full;
      if (save_full) {
        alloc_visit_act(re.student_acts[v], vs.is_global, vs.has_msg, !vs.has_msg, nq_attn, s_attn, s_mlp, s_msg);
      } else {
        any_recompute = true;
        if (eff_ac > 1) {
          re.ckpt_hidden_in[v] = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "ckpt_h");
        }
      }
    }
    if (any_recompute) {
      // Single universal recompute buffer (handles sliding, global, msg, and non-msg visits; max S=5, prev=2)
      alloc_visit_act(re.recompute_act, true, true, true, 3, 5, 5, 2);
      if (eff_ac == 1) {
        // 6 rolling block-entry/intra-block hidden_in buffers for 6-visit block AC (256K..512K!)
        for (int b = 0; b < LAYERS_PER_RES_BLOCK; ++b) {
          re.ckpt_hidden_in[b] = re.arena.alloc<__nv_bfloat16>(size_t(t_student) * HIDDEN_SIZE, "block_h");
        }
      }
    }
  }
}

// ============================================================================================
// Exact BF16 Evaluation (Step-0 & Reload Parity Gate)
// ============================================================================================

EvalMetrics TwoGpuEngine::evaluate_pack(
    const std::string &pack_dir, bool use_tq_kv, int eval_seq_len, int max_windows, bool use_ema, bool assistant_only) {
  const int cap_eval = (cfg.mode == RunMode::Evaluate) ? std::max(cfg.seq_len, cfg.eval_seq_len_max) : cfg.seq_len;
  if (eval_seq_len <= 0 || eval_seq_len > cap_eval) {
    throw std::runtime_error("evaluate_pack: eval_seq_len=" + std::to_string(eval_seq_len) +
                             " exceeds arena capacity " + std::to_string(cap_eval));
  }
  const double t0 = now_sec();
  BinaryPack pack;
  pack.open(pack_dir, false, assistant_only);
  int n_win = pack.num_windows(eval_seq_len);
  if (max_windows > 0 && max_windows < n_win) n_win = max_windows;

  double kl_sum = 0.0, ce_sum = 0.0, w_sum = 0.0, top1_sum = 0.0;
  std::vector<double> r_kl(world_size, 0.0), r_ce(world_size, 0.0), r_w(world_size, 0.0), r_t1(world_size, 0.0);
  std::vector<std::exception_ptr> r_err(world_size);

  // Pair up windows across the 2 EP ranks (or pad last odd window cleanly with duplicate ignored on rank 1)
  int n_steps = (n_win + world_size - 1) / world_size;

  std::vector<std::thread> ths;
  for (int r = 0; r < world_size; ++r) {
    ths.emplace_back([&, r]() {
      try {
      RankEngine &re = ranks[r];
      CUDA_CHECK(cudaSetDevice(re.device_id));
      cudaStream_t st = re.p2p.compute_stream;
      EmaSwapGuard ema_guard(re, use_ema);

      // Scratch flow buffers + optional single-layer BF16 Box-12 decode bank allocated at arena mark!
      size_t mark = re.arena.mark();
      VisitFlowBuffers fb;
      fb.cur_h    = re.arena.alloc<__nv_bfloat16>(size_t(eval_seq_len) * HIDDEN_SIZE, "ev_cur");
      fb.next_h   = re.arena.alloc<__nv_bfloat16>(size_t(eval_seq_len) * HIDDEN_SIZE, "ev_next");
      fb.B_emb    = re.arena.alloc<__nv_bfloat16>(size_t(eval_seq_len) * HIDDEN_SIZE, "ev_bemb");
      fb.B0       = re.arena.alloc<__nv_bfloat16>(size_t(eval_seq_len) * HIDDEN_SIZE, "ev_b0");
      for (int p = 0; p < 3; ++p) fb.B1_p[p] = re.arena.alloc<__nv_bfloat16>(size_t(eval_seq_len) * HIDDEN_SIZE, "ev_b1");
      for (int p = 0; p < 2; ++p) fb.end_p[p] = re.arena.alloc<__nv_bfloat16>(size_t(eval_seq_len) * HIDDEN_SIZE, "ev_end");
      fb.B2       = re.arena.alloc<__nv_bfloat16>(size_t(eval_seq_len) * HIDDEN_SIZE, "ev_b2");
      __nv_bfloat16 *t_fin = re.arena.alloc<__nv_bfloat16>(size_t(eval_seq_len) * HIDDEN_SIZE, "ev_tfin");
      __nv_bfloat16 *s_fin = re.arena.alloc<__nv_bfloat16>(size_t(eval_seq_len) * HIDDEN_SIZE, "ev_sfin");
      __nv_bfloat16 *ev_w13 = nullptr, *ev_w2 = nullptr;
      if (cfg.eval_bf16_moe) {
        // Reuse dead dw13/dw2 during training-mode evals (-0.95 GiB peak arena!)
        if (re.student_experts[0].dw13 && re.student_experts[0].dw2) {
          ev_w13 = re.student_experts[0].dw13;
          ev_w2  = re.student_experts[0].dw2;
        } else {
          ev_w13 = re.arena.alloc<__nv_bfloat16>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, "ev_w13_bf16");
          ev_w2  = re.arena.alloc<__nv_bfloat16>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER,  "ev_w2_bf16");
        }
      }

      for (int s = 0; s < n_steps; ++s) {
        int wid = s * world_size + r;
        bool real_win = (wid < n_win);
        WindowView wv = pack.window(real_win ? wid : (n_win - 1), eval_seq_len);
        PreparedBatch pb = upload_windows_to_rank(re, {wv}, role_weight_lut, text_weight_lut, /*is_eval=*/true, assistant_only);

        // 1. Exact BF16 T3 Teacher forward (unpacked NVFP4/MXFP8 -> BF16 when eval_bf16_moe, matching round_expert_inputs=False)
        run_full_48_forward(re, /*is_teacher=*/true, /*save=*/false, /*tq=*/false,
                            cfg.kv_k_bits, cfg.kv_v_bits, cfg.kv_prefix_keep,
                            pb.all_valid, pb.t, pb.num_docs, pb.max_doc_len, 0, fb, t_fin, nullptr,
                            cfg.eval_bf16_moe && !cfg.teacher_native_nvfp4, ev_w13, ev_w2);
        // 2. Exact BF16 Box-12 Student forward
        run_full_48_forward(re, /*is_teacher=*/false, /*save=*/false, use_tq_kv,
                            cfg.kv_k_bits, cfg.kv_v_bits, cfg.kv_prefix_keep,
                            pb.all_valid, pb.t, pb.num_docs, pb.max_doc_len, 0, fb, s_fin, nullptr,
                            cfg.eval_bf16_moe, ev_w13, ev_w2);

        // 3. Exact BF16 DistillHead eval (zero FP8 unembed drift!)
        if (real_win) {
          CUDA_CHECK(cudaMemsetAsync(re.fws.loss_accum, 0, 8 * sizeof(float), st));
          distill_head_exact_bf16_eval_sm100(
              s_fin, t_fin, re.s_unembed_bf16, re.t_unembed_bf16,
              re.dev_labels, re.dev_tok_w, pb.t, re.fws, st);
          float h_acc[4] = {};
          CUDA_CHECK(cudaMemcpyAsync(h_acc, re.fws.loss_accum, 4 * sizeof(float), cudaMemcpyDeviceToHost, st));
          CUDA_CHECK(cudaStreamSynchronize(st));
          r_kl[r] += h_acc[0];
          r_ce[r] += h_acc[1];
          r_w[r]  += h_acc[2];
          r_t1[r] += h_acc[3];
        }
      }
      re.arena.reset_to(mark);
      ema_guard.restore();
      } catch (...) {
        r_err[r] = std::current_exception();
      }
    });
  }
  for (auto &t : ths) t.join();
  for (int r = 0; r < world_size; ++r) {
    if (r_err[r]) std::rethrow_exception(r_err[r]);
  }

  for (int r = 0; r < world_size; ++r) {
    kl_sum += r_kl[r]; ce_sum += r_ce[r]; w_sum += r_w[r]; top1_sum += r_t1[r];
  }
  EvalMetrics em;
  em.valid_tokens = static_cast<int64_t>(std::llround(w_sum));
  em.kl = (w_sum > 0.0) ? (kl_sum / w_sum) : 0.0;
  em.ce = (w_sum > 0.0) ? (ce_sum / w_sum) : 0.0;
  em.top1_agree = (w_sum > 0.0) ? (top1_sum / w_sum) : 0.0;
  em.wall_sec = now_sec() - t0;
  return em;
}

// ============================================================================================
// Full 2x B200 Optimizer Step (Packed Teacher -> Student Fwd/Bwd -> Direct P2P Opt + Resnap)
// ============================================================================================

StepMetrics TwoGpuEngine::train_step(
    int step_idx,
    const std::vector<WindowView> &rank0_mbs,
    const std::vector<WindowView> &rank1_mbs) {
  const double t_step0 = now_sec();
  if (rank0_mbs.empty() || rank0_mbs.size() != rank1_mbs.size()) {
    throw std::runtime_error("train_step: rank microbatch lists must be non-empty and equal length");
  }
  const int n_mbs = static_cast<int>(rank0_mbs.size());
  const int step_seq = rank0_mbs[0].seq_len;
  if (step_seq <= 0 || step_seq > cfg.seq_len) {
    throw std::runtime_error("train_step: window seq_len=" + std::to_string(step_seq) +
                             " exceeds configured arena seq_len=" + std::to_string(cfg.seq_len));
  }
  const std::vector<WindowView> *mb_lists[2] = {&rank0_mbs, &rank1_mbs};
  for (int r = 0; r < world_size; ++r) {
    for (int m = 0; m < n_mbs; ++m) {
      if ((*mb_lists[r])[m].seq_len != step_seq) {
        throw std::runtime_error("train_step: all windows in a step must share the same seq_len");
      }
    }
  }

  // Pre-compute exact global weight sum across ALL microbatches & BOTH ranks on CPU (0 GPU sync!)
  double global_w_sum = 0.0;
  std::vector<uint8_t> tmp_kr;
  for (int r = 0; r < world_size; ++r) {
    for (int m = 0; m < n_mbs; ++m) {
      const WindowView &w = (*mb_lists[r])[m];
      const uint8_t *kr_ptr = w.kind_role;
      if (w.fix_role_parity) {
        tmp_kr.assign(w.kind_role, w.kind_role + w.seq_len);
        repair_chat_role_parity(w.input_ids, w.position_ids, tmp_kr.data(), w.seq_len);
        kr_ptr = tmp_kr.data();
      }
      const int eff_len = (w.is_nonfinal_subslice && w.seq_len > 0) ? (w.seq_len - 1) : w.seq_len;
      for (int i = 0; i < eff_len; ++i) {
        uint8_t kr = kr_ptr[i];
        if (kr != ROLE_PAD_SENTINEL && kr != ROLE_DOC_END_SENTINEL &&
            w.labels[i] >= 0 && w.labels[i] < UNPADDED_VOCAB_SIZE) {
          global_w_sum += effective_role_weight(kr, w.pure_ce);
        }
      }
    }
  }
  if (!(global_w_sum > 0.0) || !std::isfinite(global_w_sum)) {
    throw std::runtime_error("FATAL train_step: zero or non-finite effective supervision weight at step " +
                             std::to_string(step_idx + 1));
  }
  const float inv_denom = static_cast<float>(1.0 / global_w_sum);

  // Cosine LR multiplier with linear warmup + CDMA moderate decay floor (ICLR 2026 arXiv:2511.18903)
  const float eff_min_lr = (cfg.min_lr_ratio >= 0.0f)
      ? cfg.min_lr_ratio
      : (cfg.mode == RunMode::TrainPhase1 ? 0.45f : (cfg.mode == RunMode::TrainPhase3 ? 0.30f : 0.10f));
  float lr_mult = 1.0f;
  if (cfg.warmup_steps > 0 && step_idx < cfg.warmup_steps) {
    lr_mult = float(step_idx + 1) / float(cfg.warmup_steps);
  } else if (cfg.max_steps > cfg.warmup_steps) {
    double prog = double(step_idx - cfg.warmup_steps) / double(std::max(1, cfg.max_steps - cfg.warmup_steps));
    prog = std::min(1.0, std::max(0.0, prog));
    lr_mult = eff_min_lr + 0.5f * (1.0f - eff_min_lr) * float(1.0 + std::cos(M_PI * prog));
  }
  // Optimizer bias-correction & EMA warmup count actual updates since AdamW m/v init (handles --start-step cleanly!)
  const int opt_step = std::max(1, (step_idx - cfg.start_step) + 1);
  const float bc1_inv = 1.0f / (1.0f - std::pow(cfg.beta1, float(opt_step)));
  const float bc2_inv = 1.0f / (1.0f - std::pow(cfg.beta2, float(opt_step)));
  const bool do_resnap = cfg.train_codes && cfg.resnap_every > 0 && (((step_idx + 1) % cfg.resnap_every) == 0);
  const float ema_d = (cfg.mode == RunMode::TrainPhase3)
      ? std::min(cfg.ema_decay, float(1 + opt_step) / float(10 + opt_step)) : 0.0f;

  // Stochastic 85% TQ-KV / 15% clean BF16 draw shared deterministically across both ranks
  std::mt19937_64 kv_rng(uint64_t(cfg.seed) + 10007ULL * uint64_t(step_idx));
  std::vector<bool> mb_use_tq(n_mbs, false);
  if (cfg.kv_k_bits > 0 || cfg.kv_v_bits > 0) {
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    for (int m = 0; m < n_mbs; ++m) mb_use_tq[m] = (uni(kv_rng) < cfg.kv_quant_prob);
  }

  StepMetrics out_m;
  out_m.step = step_idx;
  std::vector<double> r_kl(world_size, 0.0), r_ce(world_size, 0.0), r_hid(world_size, 0.0);
  std::vector<double> r_t_sec(world_size, 0.0), r_s_sec(world_size, 0.0), r_o_sec(world_size, 0.0), r_rs_sec(world_size, 0.0);
  std::vector<uint64_t> r_cert_rows(world_size, 0), r_dp_rows(world_size, 0);
  std::vector<uint64_t> r_flips(world_size, 0), r_acc_rows(world_size, 0), r_sat_elems(world_size, 0);
  std::vector<std::exception_ptr> r_err(world_size);
  float global_gnorm = 0.0f;
  // Lockstep finite-check rendezvous across the 2 rank threads BEFORE any optimizer mutation!
  std::atomic<int> finite_ok[2];
  finite_ok[0].store(-1, std::memory_order_relaxed);
  finite_ok[1].store(-1, std::memory_order_relaxed);
  // Per-group lockstep CPU sync across the 2 rank threads for pure-CE teacher-forward skip (zero reuse race!).
  const int max_groups_sync = n_mbs;
  std::vector<std::atomic<int>> ce_sync_slots(size_t(2) * max_groups_sync);
  for (auto &a : ce_sync_slots) a.store(-1, std::memory_order_relaxed);

  std::vector<std::thread> ths;
  for (int r = 0; r < world_size; ++r) {
    ths.emplace_back([&, r]() {
      try {
      RankEngine &re = ranks[r];
      RankEngine &peer = ranks[(world_size == 2) ? (1 - r) : 0];
      CUDA_CHECK(cudaSetDevice(re.device_id));
      cudaStream_t st = re.p2p.compute_stream;
      const int seq = step_seq;
      const int max_pack_k = (cfg.mode == RunMode::TrainLong) ? 1 : std::min(cfg.teacher_pack_mbs, 4);
      const int pack_k = std::max(1, std::min(max_pack_k, n_mbs));
      const bool block_ac = (!re.visit_saved_full[0] && re.ckpt_hidden_in[0] != nullptr && re.ckpt_hidden_in[6] == nullptr);
      const int n_groups = (n_mbs + pack_k - 1) / pack_k;
      std::vector<cudaEvent_t> ev_t0(n_groups), ev_t1(n_groups), ev_s0(n_groups), ev_s1(n_groups);
      for (int g = 0; g < n_groups; ++g) {
        CUDA_CHECK(cudaEventCreate(&ev_t0[g])); CUDA_CHECK(cudaEventCreate(&ev_t1[g]));
        CUDA_CHECK(cudaEventCreate(&ev_s0[g])); CUDA_CHECK(cudaEventCreate(&ev_s1[g]));
      }
      cudaEvent_t ev_o0, ev_o1;
      CUDA_CHECK(cudaEventCreate(&ev_o0)); CUDA_CHECK(cudaEventCreate(&ev_o1));

      re.prof_active = (r == 0 && cfg.profile_step > 0 && (step_idx + 1) == cfg.profile_step);
      prof_start(re, st);

      // Zero continuous parameter grads + loss accumulators once at step start
      for (TrainableParam *p : re.all_continuous_params) {
        CUDA_CHECK(cudaMemsetAsync(p->grad_f32, 0, p->numel * sizeof(float), st));
      }
      CUDA_CHECK(cudaMemsetAsync(re.fws.loss_accum, 0, 8 * sizeof(float), st));
      CUDA_CHECK(cudaMemsetAsync(re.hid_loss_accum_dev, 0, sizeof(float), st));

      size_t arena_mark = re.arena.mark();
      // Scratch flow buffers (sized for packed teacher `pack_k * seq`)
      const int t_flow = pack_k * seq;
      VisitFlowBuffers fb;
      fb.cur_h    = re.arena.alloc<__nv_bfloat16>(size_t(t_flow) * HIDDEN_SIZE, "tr_cur");
      fb.next_h   = re.arena.alloc<__nv_bfloat16>(size_t(t_flow) * HIDDEN_SIZE, "tr_next");
      fb.B_emb    = re.arena.alloc<__nv_bfloat16>(size_t(t_flow) * HIDDEN_SIZE, "tr_bemb");
      fb.B0       = re.arena.alloc<__nv_bfloat16>(size_t(t_flow) * HIDDEN_SIZE, "tr_b0");
      for (int p = 0; p < 3; ++p) fb.B1_p[p] = re.arena.alloc<__nv_bfloat16>(size_t(t_flow) * HIDDEN_SIZE, "tr_b1");
      for (int p = 0; p < 2; ++p) fb.end_p[p] = re.arena.alloc<__nv_bfloat16>(size_t(t_flow) * HIDDEN_SIZE, "tr_end");
      fb.B2       = re.arena.alloc<__nv_bfloat16>(size_t(t_flow) * HIDDEN_SIZE, "tr_b2");
      __nv_bfloat16 *t_pack_taps[4] = {};
      if (cfg.hidden_align_weight > 0.0f) {
        if (pack_k == 1) {
          for (int ti = 0; ti < 4; ++ti) t_pack_taps[ti] = re.teacher_taps[0][ti];
        } else {
          for (int ti = 0; ti < 4; ++ti) t_pack_taps[ti] = re.arena.alloc<__nv_bfloat16>(size_t(t_flow) * HIDDEN_SIZE, "tr_ptap");
        }
      }
      float *d_loop_q = re.arena.alloc<float>(LOOP_CORE_LAYERS * 4 * HIDDEN_SIZE, "tr_dlq");
      CUDA_CHECK(cudaMemsetAsync(d_loop_q, 0, size_t(LOOP_CORE_LAYERS) * 4 * HIDDEN_SIZE * 4, st));
      prof_mark(re, RankEngine::PROF_MISC, st);

      bool layer_dw_started[NUM_LAYERS] = {};

      // ---- Microbatch Groups: Pack `pack_k` Teacher Windows -> Run `pack_k` Student Fwd+Bwd ----
      for (int g_idx = 0, g0 = 0; g0 < n_mbs; g0 += pack_k, ++g_idx) {
        const int g_cnt = std::min(pack_k, n_mbs - g0);
        std::vector<WindowView> pack_wins;
        for (int k = 0; k < g_cnt; ++k) pack_wins.push_back((*mb_lists[r])[g0 + k]);

        // 1. Packed Native Teacher Forward (skipped in lockstep iff BOTH ranks have pure-CE windows!)
        CUDA_CHECK(cudaEventRecord(ev_t0[g_idx], st));
        PreparedBatch pb_t = upload_windows_to_rank(re, pack_wins, role_weight_lut, text_weight_lut, false);
        prof_mark(re, RankEngine::PROF_MISC, st);
        bool skip_teacher = pb_t.all_pure_ce;
        if (world_size == 2) {
          ce_sync_slots[size_t(r) * max_groups_sync + g_idx].store(pb_t.all_pure_ce ? 1 : 0, std::memory_order_release);
          int peer_val = -1;
          while ((peer_val = ce_sync_slots[size_t(1 - r) * max_groups_sync + g_idx].load(std::memory_order_acquire)) < 0) {}
          skip_teacher = pb_t.all_pure_ce && (peer_val != 0);
        }
        if (!skip_teacher) {
          __nv_bfloat16 *t_out_ptr = (pack_k == 1) ? re.teacher_final_h[0] : re.fin_out;
          run_full_48_forward(re, /*is_teacher=*/true, /*save=*/false, /*tq=*/false,
                              cfg.kv_k_bits, cfg.kv_v_bits, cfg.kv_prefix_keep,
                              pb_t.all_valid, pb_t.t, pb_t.num_docs, pb_t.max_doc_len, 0,
                              fb, t_out_ptr, cfg.hidden_align_weight > 0.0f ? t_pack_taps : nullptr);
          if (pack_k > 1) {
            for (int k = 0; k < g_cnt; ++k) {
              CUDA_CHECK(cudaMemcpyAsync(re.teacher_final_h[k], re.fin_out + size_t(k) * seq * HIDDEN_SIZE,
                                         size_t(seq) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
              if (cfg.hidden_align_weight > 0.0f) {
                for (int ti = 0; ti < 4; ++ti) {
                  CUDA_CHECK(cudaMemcpyAsync(re.teacher_taps[k][ti], t_pack_taps[ti] + size_t(k) * seq * HIDDEN_SIZE,
                                             size_t(seq) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
                }
              }
            }
          }
          prof_mark(re, RankEngine::PROF_T_MISC, st);
        }
        CUDA_CHECK(cudaEventRecord(ev_t1[g_idx], st));

        // 2. Student Forward + DistillHead + 48-Visit Backward for each microbatch in group
        CUDA_CHECK(cudaEventRecord(ev_s0[g_idx], st));
        for (int k = 0; k < g_cnt; ++k) {
          const int mb_idx = g0 + k;
          const bool use_tq = mb_use_tq[mb_idx];
          PreparedBatch pb_s = upload_windows_to_rank(re, {(*mb_lists[r])[mb_idx]}, role_weight_lut, text_weight_lut, false);
          prof_mark(re, RankEngine::PROF_MISC, st);

          run_full_48_forward(re, /*is_teacher=*/false, /*save=*/true, use_tq,
                              cfg.kv_k_bits, cfg.kv_v_bits, cfg.kv_prefix_keep,
                              pb_s.all_valid, pb_s.t, pb_s.num_docs, pb_s.max_doc_len, 0,
                              fb, re.fin_out, cfg.hidden_align_weight > 0.0f ? re.student_taps : nullptr);
          prof_mark(re, RankEngine::PROF_SF_DM, st);

          // 200K DistillHead forward + analytical d(final_h) with inv_denom in FP8 alpha!
          distill_head_train_sm100(
              re.fin_out, re.teacher_final_h[k],
              re.s_unembed_f8, re.s_unembed_t_f8, re.s_unembed_f8_sc,
              re.t_unembed_f8, re.t_unembed_f8_sc,
              re.dev_labels, re.dev_tok_w, re.dev_text_w,
              pb_s.t, cfg.reverse_kl_weight, inv_denom, /*need_grad=*/true, pb_s.all_pure_ce,
              re.bwd_dh, re.fws, st);
          prof_mark(re, RankEngine::PROF_DISTILL, st);

          // Tap 48 hidden-align gradient injected directly into `bwd_dh` (skip when pure-CE -> never touches skipped teacher_taps!)
          const float hid_coeff = (cfg.hidden_align_weight > 0.0f && !pb_s.all_pure_ce)
                                      ? (cfg.hidden_align_weight * inv_denom * 0.25f) : 0.0f;
          if (hid_coeff > 0.0f) {
            hidden_align_fwd_bwd_sm100(re.student_taps[3], re.teacher_taps[k][3], re.dev_hid_w,
                                       pb_s.t, hid_coeff, true, re.hid_loss_accum_dev, re.bwd_dh, st);
          }

          // Zero block & cross-pass residual gradient accumulators:
          //   0=dB0, 1=dB1_p0, 2=dB1_p1, 3=dB1_p2, 4=dB2, 5=d_end_p0, 6=d_end_p1, 7=dB_emb (scratch; embed frozen)
          for (int i = 0; i < 8; ++i) {
            CUDA_CHECK(cudaMemsetAsync(re.bwd_d_aux[i], 0, size_t(pb_s.t) * HIDDEN_SIZE * 2, st));
          }
          __nv_bfloat16 *dB0 = re.bwd_d_aux[0], *dB1_p0 = re.bwd_d_aux[1], *dB1_p1 = re.bwd_d_aux[2];
          __nv_bfloat16 *dB1_p2 = re.bwd_d_aux[3], *dB2 = re.bwd_d_aux[4];
          __nv_bfloat16 *d_end_p0 = re.bwd_d_aux[5], *d_end_p1 = re.bwd_d_aux[6], *dB_emb = re.bwd_d_aux[7];

          // Finalize-hidden backward: 1 fused kernel into [dB_emb, dB0, dB1_p2, dB2, bwd_dh]
          // Move upstream d(final_h) into re.bwd_dqi so re.bwd_dh can be zeroed as d_fin_s[4]!
          CUDA_CHECK(cudaMemcpyAsync(re.bwd_dqi, re.bwd_dh, size_t(pb_s.t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
          CUDA_CHECK(cudaMemsetAsync(re.bwd_dh, 0, size_t(pb_s.t) * HIDDEN_SIZE * 2, st));
          const __nv_bfloat16 *fin_s[5] = {fb.B_emb, fb.B0, fb.B1_p[2], fb.B2, re.fin_hidden_in};
          __nv_bfloat16 *d_fin_s[5] = {dB_emb, dB0, dB1_p2, dB2, re.bwd_dh};
          const float *fin_nws[1] = {re.final_norm};
          const float *fin_rns[1] = {re.fin_rn_ir};
          const __nv_bfloat16 *fin_dos[1] = {re.bwd_dqi};
          depth_mix_rms_bwd_sm100(re.output_query.master_f32, fin_s, fin_nws, re.fin_dm_w, re.fin_dm_ir,
                                  fin_rns, fin_dos, 5, 1, pb_s.t, re.output_query.grad_f32, d_fin_s, st, 5);
          prof_mark(re, RankEngine::PROF_MISC, st);

          auto bwd_visit_call = [&](int v, const __nv_bfloat16 *recomp_hin,
                                    __nv_bfloat16 *dB1_c, __nv_bfloat16 *dB1_p, __nv_bfloat16 *d_ep) {
            VisitSpec vs = visit_spec(v);
            bool acc = layer_dw_started[vs.layer];
            layer_dw_started[vs.layer] = true;
            VisitActivations *act_use = nullptr;
            if (re.visit_saved_full[v]) {
              act_use = &re.student_acts[v];
            } else {
              const __nv_bfloat16 *hin = recomp_hin ? recomp_hin : re.ckpt_hidden_in[v];
              run_visit_forward(re, v, /*is_teacher=*/false, &re.recompute_act, use_tq,
                                cfg.kv_k_bits, cfg.kv_v_bits, cfg.kv_prefix_keep,
                                pb_s.all_valid, pb_s.t, pb_s.num_docs, pb_s.max_doc_len, 0,
                                hin, fb, fb.next_h);
              act_use = &re.recompute_act;
            }
            float *dlq_ptr = (vs.has_msg) ? (d_loop_q + size_t(vs.loop_rel) * 4 * HIDDEN_SIZE) : nullptr;
            run_visit_backward(re, v, *act_use, use_tq, cfg.kv_k_bits, cfg.kv_v_bits, cfg.kv_prefix_keep,
                               pb_s.all_valid, acc, cfg.train_tables, cfg.train_scales,
                               pb_s.t, pb_s.num_docs, pb_s.max_doc_len, 0,
                               fb, re.bwd_dh, dB_emb, dB0, dB1_c, dB1_p, d_ep, dB2, dlq_ptr);
            // Inject hidden-align tap grads at visits 41, 23, 5 right after their backward outputs d(hidden_in)!
            if (hid_coeff > 0.0f) {
              for (int ti = 0; ti < 3; ++ti) {
                if (v == HIDDEN_ALIGN_TAPS[ti]) {
                  hidden_align_fwd_bwd_sm100(re.student_taps[ti], re.teacher_taps[k][ti], re.dev_hid_w,
                                             pb_s.t, hid_coeff, true, re.hid_loss_accum_dev, re.bwd_dh, st);
                }
              }
            }
          };

          // Helper for 6-visit block [v0 .. v0+5]: in block_ac mode (TrainLong), forward 5 visits from
          // the saved block entry into rolling ckpt_hidden_in[0..5], then backprop v0+5..v0!
          auto bwd_6block = [&](int v0, const __nv_bfloat16 *entry_h, bool is_embed_entry,
                                __nv_bfloat16 *dB1_c, __nv_bfloat16 *dB1_p, __nv_bfloat16 *d_ep) {
            if (block_ac) {
              if (is_embed_entry) {
                embed_lookup_norm_fwd_sm100(re.embed_bf16, re.embed_norm, re.dev_input_ids, pb_s.t, re.ckpt_hidden_in[0], st);
                if (!pb_s.all_valid) mask_valid_rows_bf16_sm100(re.ckpt_hidden_in[0], re.dev_valid_mask, pb_s.t, HIDDEN_SIZE, st);
              } else {
                CUDA_CHECK(cudaMemcpyAsync(re.ckpt_hidden_in[0], entry_h, size_t(pb_s.t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
              }
              for (int j = 0; j < LAYERS_PER_RES_BLOCK - 1; ++j) {
                run_visit_forward(re, v0 + j, /*is_teacher=*/false, nullptr, use_tq,
                                  cfg.kv_k_bits, cfg.kv_v_bits, cfg.kv_prefix_keep,
                                  pb_s.all_valid, pb_s.t, pb_s.num_docs, pb_s.max_doc_len, 0,
                                  re.ckpt_hidden_in[j], fb, re.ckpt_hidden_in[j + 1]);
              }
              for (int j = LAYERS_PER_RES_BLOCK - 1; j >= 0; --j) {
                bwd_visit_call(v0 + j, re.ckpt_hidden_in[j], dB1_c, dB1_p, d_ep);
              }
            } else {
              for (int v = v0 + LAYERS_PER_RES_BLOCK - 1; v >= v0; --v) {
                bwd_visit_call(v, nullptr, dB1_c, dB1_p, d_ep);
              }
            }
          };

          // Coda backward: visits 47..42 (L23..L18, entry = B2)
          bwd_6block(42, fb.B2, false, dB1_p2, nullptr, nullptr);
          bf16_add_inplace_sm100(re.bwd_dh, dB2, size_t(pb_s.t) * HIDDEN_SIZE, st);

          // Loop Pass 2 backward: visits 41..36 (entry = B1_p[2]), then 35..30 (entry = B0)
          bwd_6block(36, fb.B1_p[2], false, dB1_p2, dB1_p1, d_end_p1);
          bf16_add_inplace_sm100(re.bwd_dh, dB1_p2, size_t(pb_s.t) * HIDDEN_SIZE, st);
          bwd_6block(30, fb.B0, false, dB1_p2, dB1_p1, d_end_p1);
          bf16_add_inplace_sm100(dB0, re.bwd_dh, size_t(pb_s.t) * HIDDEN_SIZE, st);

          // Loop Pass 1 backward: starts from d_end_p1!
          CUDA_CHECK(cudaMemcpyAsync(re.bwd_dh, d_end_p1, size_t(pb_s.t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
          bwd_6block(24, fb.B1_p[1], false, dB1_p1, dB1_p0, d_end_p0);
          bf16_add_inplace_sm100(re.bwd_dh, dB1_p1, size_t(pb_s.t) * HIDDEN_SIZE, st);
          bwd_6block(18, fb.B0, false, dB1_p1, dB1_p0, d_end_p0);
          bf16_add_inplace_sm100(dB0, re.bwd_dh, size_t(pb_s.t) * HIDDEN_SIZE, st);

          // Loop Pass 0 backward: starts from d_end_p0!
          CUDA_CHECK(cudaMemcpyAsync(re.bwd_dh, d_end_p0, size_t(pb_s.t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
          bwd_6block(12, fb.B1_p[0], false, dB1_p0, nullptr, nullptr);
          bf16_add_inplace_sm100(re.bwd_dh, dB1_p0, size_t(pb_s.t) * HIDDEN_SIZE, st);
          bwd_6block(6, fb.B0, false, dB1_p0, nullptr, nullptr);
          bf16_add_inplace_sm100(dB0, re.bwd_dh, size_t(pb_s.t) * HIDDEN_SIZE, st);

          // Prelude backward: visits 5..0 (L5..L0, entry = embed_lookup_norm)
          CUDA_CHECK(cudaMemcpyAsync(re.bwd_dh, dB0, size_t(pb_s.t) * HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, st));
          bwd_6block(0, nullptr, true, nullptr, nullptr, nullptr);
        }
        CUDA_CHECK(cudaEventRecord(ev_s1[g_idx], st));
      }

      // ---- 3. Once-Per-Step Trellis Deferred dW Flush -> P2P Grad Sync -> AdamW -> Resnap ----
      CUDA_CHECK(cudaEventRecord(ev_o0, st));
      // Scatter d_loop_q -> cross_pass_{queries, kv_queries}
      if (re.cross_pass_queries.grad_f32 && re.cross_pass_kv_queries.grad_f32) {
        for (int lr = 0; lr < LOOP_CORE_LAYERS; ++lr) {
          scatter_loop_query_grads_kernel<<<(HIDDEN_SIZE + 255) / 256, 256, 0, st>>>(
              d_loop_q + size_t(lr) * 4 * HIDDEN_SIZE,
              re.cross_pass_queries.grad_f32, re.cross_pass_kv_queries.grad_f32, lr);
        }
      }

      // Flush once-per-step `_deferred_dw` -> `grad_table` & `grad_scale`
      // (skipped when re.shared_dw_mode is true because each visit already flushed linearly!).
      if (!re.shared_dw_mode && (cfg.train_tables || cfg.train_scales)) {
        for (int l = 0; l < NUM_LAYERS; ++l) {
          for (int bi = 0; bi < 4; ++bi) {
            if (re.trellis_gu[l][bi].num_experts > 0) {
              trellis_grad_table_scale_sm100(
                  re.trellis_gu[l][bi], re.student_experts[l].dw13,
                  cfg.train_tables ? re.trellis_tables[bi].grad_f32 : nullptr,
                  cfg.train_scales ? re.trellis_scale_gu[l][bi].grad_f32 : nullptr,
                  1.0f, /*split_gate_up=*/true, st);
            }
            if (re.trellis_dn[l][bi].num_experts > 0) {
              trellis_grad_table_scale_sm100(
                  re.trellis_dn[l][bi], re.student_experts[l].dw2,
                  cfg.train_tables ? re.trellis_tables[bi].grad_f32 : nullptr,
                  cfg.train_scales ? re.trellis_scale_dn[l][bi].grad_f32 : nullptr,
                  1.0f, /*split_gate_up=*/false, st);
            }
          }
        }
      }

      // Direct NVLink-5 P2P All-Reduce for all replicated continuous params (controllers, sconv, queries, 4 tables)
      for (TrainableParam *p : re.all_continuous_params) {
        if (p->is_replicated) p2p_allreduce_sum_f32(re, peer.p2p_f32_buf, p->grad_f32, p->numel);
      }

      // Add shipped-base L2 anchor gradient `lambda * (master - anchor_shipped)` BEFORE grad norm & clipping
      // (matches heal/standalone_train.py:3525-3551 bit-for-bit!).
      for (TrainableParam *p : re.all_continuous_params) {
        if (p->anchor_f32 != nullptr && p->l2_lambda > 0.0f) {
          f32_add_l2_anchor_grad_sm100(p->grad_f32, p->master_f32, p->anchor_f32, p->l2_lambda, p->numel, st);
        }
      }

      // Global gradient norm across continuous params + scales + exact Trellis ||dL/du||^2 = ||dW * scale||^2!
      CUDA_CHECK(cudaMemsetAsync(re.grad_sq_norm_dev, 0, sizeof(float), st));
      for (TrainableParam *p : re.all_continuous_params) {
        // Count replicated params once (on rank 0) and rank-local params (expert scales) on each rank!
        if (!p->is_replicated || r == 0) f32_add_sq_norm_sm100(p->grad_f32, p->numel, re.grad_sq_norm_dev, st);
      }
      if (cfg.train_codes) {
        for (int l = 0; l < NUM_LAYERS; ++l) {
          for (int bi = 0; bi < 4; ++bi) {
            if (re.trellis_gu[l][bi].num_experts > 0) {
              trellis_u_grad_sq_norm_sm100(re.trellis_gu[l][bi], re.student_experts[l].dw13, re.grad_sq_norm_dev, st);
            }
            if (re.trellis_dn[l][bi].num_experts > 0) {
              trellis_u_grad_sq_norm_sm100(re.trellis_dn[l][bi], re.student_experts[l].dw2,  re.grad_sq_norm_dev, st);
            }
          }
        }
      }
      p2p_allreduce_sum_f32(re, peer.p2p_f32_buf, re.grad_sq_norm_dev, 1);

      // Single 4-byte host read of step grad_norm + loss accumulators
      float h_sq_norm = 0.0f, h_lacc[4] = {}, h_hid = 0.0f;
      CUDA_CHECK(cudaMemcpyAsync(&h_sq_norm, re.grad_sq_norm_dev, sizeof(float), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(h_lacc, re.fws.loss_accum, 4 * sizeof(float), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(&h_hid, re.hid_loss_accum_dev, sizeof(float), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      const float gnorm = std::sqrt(std::max(h_sq_norm, 0.0f));
      if (r == 0) global_gnorm = gnorm;
      r_kl[r]  = h_lacc[0] * inv_denom;
      r_ce[r]  = h_lacc[1] * inv_denom;
      r_hid[r] = h_hid;

      // Fail-closed non-finite abort across BOTH ranks BEFORE mutating any optimizer state or weights!
      const int local_ok = (std::isfinite(h_sq_norm) && std::isfinite(gnorm) &&
                            std::isfinite(r_kl[r]) && std::isfinite(r_ce[r]) && std::isfinite(r_hid[r])) ? 1 : 0;
      finite_ok[r].store(local_ok, std::memory_order_release);
      int peer_ok = 1;
      if (world_size == 2) {
        while ((peer_ok = finite_ok[1 - r].load(std::memory_order_acquire)) < 0) {}
      }
      if (!local_ok || !peer_ok) {
        for (int g = 0; g < n_groups; ++g) {
          cudaEventDestroy(ev_t0[g]); cudaEventDestroy(ev_t1[g]);
          cudaEventDestroy(ev_s0[g]); cudaEventDestroy(ev_s1[g]);
        }
        cudaEventDestroy(ev_o0); cudaEventDestroy(ev_o1);
        re.arena.reset_to(arena_mark);
        throw std::runtime_error("FATAL: non-finite loss or grad_norm at step " + std::to_string(step_idx + 1) +
                                 " (rank=" + std::to_string(r) + " gnorm=" + std::to_string(gnorm) +
                                 " kl=" + std::to_string(r_kl[r]) + " ce=" + std::to_string(r_ce[r]) +
                                 " hid=" + std::to_string(r_hid[r]) + ")");
      }

      const float clip_scale = (cfg.max_grad_norm > 0.0f && gnorm > cfg.max_grad_norm)
          ? (cfg.max_grad_norm / (gnorm + 1.0e-6f)) : 1.0f;

      // Step GPU Blockwise-128 int16 Trellis AdamW FIRST while scale[e] still holds forward-time values
      // (matches trellis_u_grad_sq_norm_sm100 and heal/offload.py:149-165!).
      if (cfg.train_codes) {
        for (int l = 0; l < NUM_LAYERS; ++l) {
          for (int bi = 0; bi < 4; ++bi) {
            float lr_b = cfg.lr_2b * BIT_LR_MULT[bi + 2] * lr_mult;
            if (re.trellis_gu[l][bi].num_experts > 0) {
              trellis_adamw_i16_block128_sm100(
                  re.trellis_gu[l][bi], re.student_experts[l].dw13,
                  lr_b, cfg.beta1, cfg.beta2, bc1_inv, bc2_inv, cfg.adam_eps,
                  clip_scale, 0.0f, /*split_gate_up=*/true, st);
            }
            if (re.trellis_dn[l][bi].num_experts > 0) {
              trellis_adamw_i16_block128_sm100(
                  re.trellis_dn[l][bi], re.student_experts[l].dw2,
                  lr_b, cfg.beta1, cfg.beta2, bc1_inv, bc2_inv, cfg.adam_eps,
                  clip_scale, 0.0f, /*split_gate_up=*/false, st);
            }
          }
        }
      }

      // Step continuous AdamW (L2 anchor already added pre-clip! + BF16 mirror refresh + optional Phase 3 EMA)
      for (TrainableParam *p : re.all_continuous_params) {
        adamw_continuous_step_sm100(
            p->master_f32, p->bf16, p->grad_f32, p->m_f32, p->v_f32, p->ema_f32,
            nullptr, 0.0f, p->numel,
            p->lr_base * lr_mult, cfg.beta1, cfg.beta2, bc1_inv, bc2_inv, cfg.adam_eps,
            clip_scale, ema_d, st);
      }

      // Periodic Zero-Global-Scratch GPU Fisher-Viterbi Resnap (timed with GPU events, excluding prior AdamW!)
      if (do_resnap) {
        prof_mark(re, RankEngine::PROF_OPT, st);
        cudaEvent_t ev_rs0 = nullptr, ev_rs1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev_rs0));
        CUDA_CHECK(cudaEventCreate(&ev_rs1));
        CUDA_CHECK(cudaEventRecord(ev_rs0, st));
        refresh_trellis_lut_intervals(re);
        CUDA_CHECK(cudaMemsetAsync(re.resnap_stats_dev, 0, 5 * sizeof(uint32_t), st));
        for (int l = 0; l < NUM_LAYERS; ++l) {
          for (int bi = 0; bi < 4; ++bi) {
            if (re.trellis_gu[l][bi].num_experts > 0) {
              viterbi_resnap_bucket_sm100(re.trellis_gu[l][bi], re.trellis_lut_lo[bi], re.trellis_lut_hi[bi],
                                          re.resnap_stats_dev, cfg.proximal_pull, cfg.resnap_use_fisher, st);
            }
            if (re.trellis_dn[l][bi].num_experts > 0) {
              viterbi_resnap_bucket_sm100(re.trellis_dn[l][bi], re.trellis_lut_lo[bi], re.trellis_lut_hi[bi],
                                          re.resnap_stats_dev, cfg.proximal_pull, cfg.resnap_use_fisher, st);
            }
          }
        }
        uint32_t h_rs[5] = {};
        CUDA_CHECK(cudaMemcpyAsync(h_rs, re.resnap_stats_dev, 5 * sizeof(uint32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaEventRecord(ev_rs1, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        float rs_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&rs_ms, ev_rs0, ev_rs1));
        CUDA_CHECK(cudaEventDestroy(ev_rs0));
        CUDA_CHECK(cudaEventDestroy(ev_rs1));
        r_rs_sec[r]    = double(rs_ms) * 1.0e-3;
        r_cert_rows[r] = h_rs[0];
        r_dp_rows[r]   = h_rs[1];
        r_acc_rows[r]  = h_rs[2];
        r_flips[r]     = h_rs[3];
        r_sat_elems[r] = h_rs[4];
        prof_mark(re, RankEngine::PROF_RESNAP, st);
      }

      // Refresh loop query views + re-decode shared FP8 student expert bank for next step!
      refresh_loop_queries(re);
      decode_student_experts_fp8(re);
      prof_mark(re, RankEngine::PROF_OPT, st);
      CUDA_CHECK(cudaEventRecord(ev_o1, st));
      CUDA_CHECK(cudaEventSynchronize(ev_o1));
      for (int g = 0; g < n_groups; ++g) {
        float t_ms = 0.0f, s_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&t_ms, ev_t0[g], ev_t1[g]));
        CUDA_CHECK(cudaEventElapsedTime(&s_ms, ev_s0[g], ev_s1[g]));
        r_t_sec[r] += double(t_ms) * 1.0e-3;
        r_s_sec[r] += double(s_ms) * 1.0e-3;
        CUDA_CHECK(cudaEventDestroy(ev_t0[g])); CUDA_CHECK(cudaEventDestroy(ev_t1[g]));
        CUDA_CHECK(cudaEventDestroy(ev_s0[g])); CUDA_CHECK(cudaEventDestroy(ev_s1[g]));
      }
      float o_ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&o_ms, ev_o0, ev_o1));
      r_o_sec[r] = double(o_ms) * 1.0e-3;
      CUDA_CHECK(cudaEventDestroy(ev_o0)); CUDA_CHECK(cudaEventDestroy(ev_o1));
      re.arena.reset_to(arena_mark);
      } catch (...) {
        finite_ok[r].store(0, std::memory_order_release);
        for (int g = 0; g < max_groups_sync; ++g) {
          ce_sync_slots[size_t(g) * 2 + r].store(0, std::memory_order_release);
        }
        r_err[r] = std::current_exception();
      }
    });
  }
  for (auto &t : ths) t.join();
  for (int r = 0; r < world_size; ++r) {
    if (r_err[r]) std::rethrow_exception(r_err[r]);
  }

  for (int r = 0; r < world_size; ++r) {
    out_m.kl_loss  += r_kl[r];
    out_m.ce_loss  += r_ce[r];
    out_m.hid_loss += r_hid[r];
    out_m.teacher_sec = std::max(out_m.teacher_sec, r_t_sec[r]);
    out_m.student_sec = std::max(out_m.student_sec, r_s_sec[r]);
    out_m.opt_sec     = std::max(out_m.opt_sec,     r_o_sec[r]);
    out_m.resnap_sec  = std::max(out_m.resnap_sec,  r_rs_sec[r]);
    out_m.resnap_certified_rows  += r_cert_rows[r];
    out_m.resnap_dp_rows         += r_dp_rows[r];
    out_m.resnap_accepted_rows   += r_acc_rows[r];
    out_m.resnap_flipped_codes   += r_flips[r];
    out_m.resnap_saturated_elems += r_sat_elems[r];
  }
  out_m.total_loss = out_m.kl_loss + out_m.ce_loss + out_m.hid_loss;
  out_m.grad_norm  = global_gnorm;
  out_m.step_sec   = now_sec() - t_step0;
  if (world_size > 0 && ranks[0].prof_active) {
    CUDA_CHECK(cudaSetDevice(ranks[0].device_id));
    prof_print(ranks[0], step_idx + 1, out_m.step_sec);
    ranks[0].prof_active = false;
  }
  return out_m;
}

// ============================================================================================
// Atomic 152/152 Bit-Exact Box-12 + Tables + Dense `.raw` + SHA256SUMS Exporter
// ============================================================================================

void TwoGpuEngine::export_checkpoint(const std::string &export_dir, bool use_ema, const ExportMeta *meta) {
  mkdir_p(export_dir);
  std::vector<std::string> written_names;
  std::vector<std::unique_ptr<EmaSwapGuard>> ema_guards;
  if (use_ema) {
    for (int r = 0; r < world_size; ++r) {
      CUDA_CHECK(cudaSetDevice(ranks[r].device_id));
      ema_guards.push_back(std::make_unique<EmaSwapGuard>(ranks[r], true));
      CUDA_CHECK(cudaStreamSynchronize(ranks[r].p2p.compute_stream));
    }
  }

  // 1. Export 4 global Trellis tables & compute live SHA-256 of each table
  std::string table_shas[4];
  CUDA_CHECK(cudaSetDevice(ranks[0].device_id));
  for (int bi = 0; bi < 4; ++bi) {
    int bits = bi + 2;
    std::string fname = "trellis-table-" + std::to_string(bits) + "bit.safetensors";
    st::SafeTensorsFile orig_tf(cfg.fit_dir + "/" + fname);
    std::vector<float> tv(ranks[0].trellis_tables[bi].numel);
    CUDA_CHECK(cudaMemcpy(tv.data(), ranks[0].trellis_tables[bi].master_f32, tv.size() * 4, cudaMemcpyDeviceToHost));
    table_shas[bi] = sha256_f32_vec(tv);
    st::WriteTensor wt{"table", "F32", {TRELLIS_NUM_WINDOWS, int64_t(1 << (bits - 1))}, tv.data(), tv.size() * 4};
    // Preserve exact original header metadata order (e.g. 3-bit table's held_out_db before fit_db) for bit-exact SHA-256!
    st::write_safetensors_atomic_ordered(export_dir + "/" + fname, {wt}, orig_tf.metadata_ordered);
    written_names.push_back(fname);
  }

  // 2. Export all 152 Box-12 expert safetensors files by gathering rank 0 + rank 1 in-process!
  auto export_part = [&](int l, bool is_gu) {
    for (int bi = 0; bi < 4; ++bi) {
      const Box12BucketHostMeta &m0 = is_gu ? ranks[0].box12_meta_gu[l][bi] : ranks[0].box12_meta_dn[l][bi];
      if (m0.filename.empty()) continue;
      const int bits = m0.bits, rows = m0.rows, cols = m0.cols;
      const int ne_tot = static_cast<int>(m0.global_experts.size());
      const size_t col_bytes = size_t(cols) / 8;

      std::vector<float>   all_scale(ne_tot, 0.0f);
      std::vector<uint8_t> all_ss(size_t(ne_tot) * rows, 0);
      std::vector<std::vector<uint8_t>> all_pl(bits, std::vector<uint8_t>(size_t(ne_tot) * rows * col_bytes, 0));

      for (int r = 0; r < world_size; ++r) {
        const Box12BucketHostMeta &mr = is_gu ? ranks[r].box12_meta_gu[l][bi] : ranks[r].box12_meta_dn[l][bi];
        const TrellisBucketDev    &bk = is_gu ? ranks[r].trellis_gu[l][bi]    : ranks[r].trellis_dn[l][bi];
        if (bk.num_experts == 0) continue;
        CUDA_CHECK(cudaSetDevice(ranks[r].device_id));
        std::vector<float> sc(bk.num_experts);
        CUDA_CHECK(cudaMemcpy(sc.data(), bk.scale, size_t(bk.num_experts) * 4, cudaMemcpyDeviceToHost));
        std::vector<uint8_t> ss(size_t(bk.num_experts) * rows);
        CUDA_CHECK(cudaMemcpy(ss.data(), bk.start_state, ss.size(), cudaMemcpyDeviceToHost));
        for (int j = 0; j < bk.num_experts; ++j) {
          int fidx = mr.local_slot_to_file_idx[j];
          all_scale[fidx] = sc[j];
          std::memcpy(all_ss.data() + size_t(fidx) * rows, ss.data() + size_t(j) * rows, rows);
        }
        std::vector<uint8_t> pl(size_t(bk.num_experts) * rows * col_bytes);
        for (int p = 0; p < bits; ++p) {
          CUDA_CHECK(cudaMemcpy(pl.data(), bk.planes[p], pl.size(), cudaMemcpyDeviceToHost));
          for (int j = 0; j < bk.num_experts; ++j) {
            int fidx = mr.local_slot_to_file_idx[j];
            std::memcpy(all_pl[p].data() + size_t(fidx) * rows * col_bytes,
                        pl.data() + size_t(j) * rows * col_bytes, size_t(rows) * col_bytes);
          }
        }
      }

      std::vector<st::WriteTensor> items;
      items.push_back({"scale", "F32", {ne_tot}, all_scale.data(), all_scale.size() * 4});
      items.push_back({"experts", "I32", {ne_tot}, m0.global_experts.data(), m0.global_experts.size() * 4});
      for (int p = 0; p < bits; ++p) {
        items.push_back({"plane." + std::to_string(p), "U8", {ne_tot, rows, int64_t(col_bytes)},
                         all_pl[p].data(), all_pl[p].size()});
      }
      items.push_back({"start_state", "U8", {ne_tot, rows}, all_ss.data(), all_ss.size()});

      std::vector<std::pair<std::string, std::string>> meta_ord;
      bool updated_sha = false;
      for (size_t i = 0; i < m0.orig_meta_keys.size(); ++i) {
        if (m0.orig_meta_keys[i] == "table_sha256") {
          meta_ord.emplace_back("table_sha256", table_shas[bi]);
          updated_sha = true;
        } else {
          meta_ord.emplace_back(m0.orig_meta_keys[i], m0.orig_meta_vals[i]);
        }
      }
      if (!updated_sha) meta_ord.emplace_back("table_sha256", table_shas[bi]);
      st::write_safetensors_atomic_ordered(export_dir + "/" + m0.filename, std::move(items), meta_ord);
      written_names.push_back(m0.filename);
    }
  };
  for (int l = 0; l < NUM_LAYERS; ++l) {
    export_part(l, true);
    export_part(l, false);
  }

  // 3. Export dense safetensors preserving all original quantized dense matrices + updated `.raw` overrides + TQ-KV signs
  std::string src_dense = cfg.dense_file;
  if (src_dense.empty()) {
    std::string healed = cfg.fit_dir + "/dense.fit-attn-b5c-out-b5c-healed.safetensors";
    std::string orig   = cfg.fit_dir + "/dense.fit-attn-b5c-out-b5c.safetensors";
    struct stat sb{};
    src_dense = (::stat(healed.c_str(), &sb) == 0) ? healed : orig;
  }
  st::SafeTensorsFile dsf(src_dense);
  std::map<std::string, std::string> dmeta = dsf.metadata;
  std::vector<st::WriteTensor> ditems;
  std::vector<std::vector<uint8_t>> owned_raw_bufs;

  // Copy all original tensors that are NOT overwritten by updated continuous `.raw` overrides
  std::map<std::string, bool> override_keys;
  auto add_f32_override = [&](const std::string &hf_name, const std::vector<int64_t> &shape, const float *dev_ptr, size_t n) {
    override_keys[hf_name + ".raw"] = true;
    std::vector<uint8_t> buf(n * 4);
    CUDA_CHECK(cudaMemcpy(buf.data(), dev_ptr, n * 4, cudaMemcpyDeviceToHost));
    owned_raw_bufs.push_back(std::move(buf));
    ditems.push_back({hf_name + ".raw", "F32", shape, owned_raw_bufs.back().data(), n * 4});
    dmeta[hf_name + ".grid"] = "healed_raw";
  };
  // Export controllers as BF16 (exact RNE match to training forward mirror; stays 9,448,809,472 B <= 9.45 GB HIP cap!).
  auto add_bf16_override = [&](const std::string &hf_name, const std::vector<int64_t> &shape, const float *dev_ptr, size_t n) {
    override_keys[hf_name + ".raw"] = true;
    std::vector<float> tmp_f32(n);
    CUDA_CHECK(cudaMemcpy(tmp_f32.data(), dev_ptr, n * 4, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> buf(n * 2);
    uint16_t *dst = reinterpret_cast<uint16_t *>(buf.data());
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rne(tmp_f32[i]);
    owned_raw_bufs.push_back(std::move(buf));
    ditems.push_back({hf_name + ".raw", "BF16", shape, owned_raw_bufs.back().data(), n * 2});
    dmeta[hf_name + ".grid"] = "healed_raw";
  };

  CUDA_CHECK(cudaSetDevice(ranks[0].device_id));
  if (cfg.mode != RunMode::Evaluate) {
    add_f32_override("attn_res.output_query", {HIDDEN_SIZE}, ranks[0].output_query.master_f32, HIDDEN_SIZE);
    add_f32_override("middle_cycle_cross_pass_queries", {24, HIDDEN_SIZE}, ranks[0].cross_pass_queries.master_f32, 24 * HIDDEN_SIZE);
    add_f32_override("middle_cycle_cross_pass_kv_queries", {24, HIDDEN_SIZE}, ranks[0].cross_pass_kv_queries.master_f32, 24 * HIDDEN_SIZE);
    for (int l = 0; l < NUM_LAYERS; ++l) {
      std::string lp = "layers." + std::to_string(l) + ".";
      add_f32_override(lp + "attn_sconv.weight", {HIDDEN_SIZE, 1, SCONV_TAPS}, ranks[0].trainable[l].attn_sconv.master_f32, HIDDEN_SIZE * SCONV_TAPS);
      add_f32_override(lp + "mlp_sconv.weight",  {HIDDEN_SIZE, 1, SCONV_TAPS}, ranks[0].trainable[l].mlp_sconv.master_f32,  HIDDEN_SIZE * SCONV_TAPS);
      if (l > 0) {
        std::vector<int64_t> qsh = is_global_layer(l) ? std::vector<int64_t>{3, HIDDEN_SIZE} : std::vector<int64_t>{HIDDEN_SIZE};
        add_f32_override("attn_res.attn_queries." + std::to_string(l - 1), qsh, ranks[0].trainable[l].attn_query.master_f32, ranks[0].trainable[l].attn_query.numel);
      }
      add_f32_override("attn_res.mlp_queries." + std::to_string(l), {HIDDEN_SIZE}, ranks[0].trainable[l].mlp_query.master_f32, HIDDEN_SIZE);
      if (l >= LOOP_CORE_START && l < LOOP_CORE_END) {
        const char *cnames[4] = {"attn", "k", "v", "mlp"};
        for (int c = 0; c < 4; ++c) {
          std::string cp = lp + "controllers." + cnames[c] + ".";
          size_t half = size_t(HIDDEN_SIZE) * CTRL_GATE_RANK;
          if (cfg.export_bf16_controllers) {
            add_bf16_override(cp + "down_weight",   {CTRL_GATE_RANK, 2 * HIDDEN_SIZE}, ranks[0].trainable[l].ctrl_down[c].master_f32, CTRL_GATE_RANK * 2 * HIDDEN_SIZE);
            add_bf16_override(cp + "forget_weight", {HIDDEN_SIZE, CTRL_GATE_RANK}, ranks[0].trainable[l].ctrl_fg[c].master_f32, half);
            add_bf16_override(cp + "gain_weight",   {HIDDEN_SIZE, CTRL_GATE_RANK}, ranks[0].trainable[l].ctrl_fg[c].master_f32 + half, half);
          } else {
            add_f32_override(cp + "down_weight",   {CTRL_GATE_RANK, 2 * HIDDEN_SIZE}, ranks[0].trainable[l].ctrl_down[c].master_f32, CTRL_GATE_RANK * 2 * HIDDEN_SIZE);
            add_f32_override(cp + "forget_weight", {HIDDEN_SIZE, CTRL_GATE_RANK}, ranks[0].trainable[l].ctrl_fg[c].master_f32, half);
            add_f32_override(cp + "gain_weight",   {HIDDEN_SIZE, CTRL_GATE_RANK}, ranks[0].trainable[l].ctrl_fg[c].master_f32 + half, half);
          }
        }
      }
    }
    if (cfg.kv_k_bits > 0 || cfg.kv_v_bits > 0) {
      override_keys["turboquant_kv.signs"] = true;
      std::vector<uint8_t> sbuf(size_t(NUM_LAYERS) * HEAD_DIM * 4);
      CUDA_CHECK(cudaMemcpy(sbuf.data(), ranks[0].rht_signs_dev, sbuf.size(), cudaMemcpyDeviceToHost));
      owned_raw_bufs.push_back(std::move(sbuf));
      ditems.push_back({"turboquant_kv.signs", "F32", {NUM_LAYERS, HEAD_DIM}, owned_raw_bufs.back().data(), owned_raw_bufs.back().size()});
      // Match Python TurboQuantKVConfig float stringification ("4.0", "3.0") in heal/standalone_model.py:2876!
      dmeta["turboquant_kv.k_bits"] = std::to_string(cfg.kv_k_bits) + ".0";
      dmeta["turboquant_kv.v_bits"] = std::to_string(cfg.kv_v_bits) + ".0";
      dmeta["turboquant_kv.prefix_keep"] = std::to_string(cfg.kv_prefix_keep);
      dmeta["turboquant_kv.all_visits"] = "0";
    }
  }
  for (const auto &kv : dsf.tensors) {
    if (override_keys.count(kv.first)) continue;
    ditems.push_back({kv.first, kv.second.dtype, kv.second.shape, dsf.raw_ptr(kv.first), kv.second.nbytes});
  }
  st::write_safetensors_atomic(export_dir + "/" + cfg.dense_out_name, std::move(ditems), dmeta);
  written_names.push_back(cfg.dense_out_name);

  // 4. Write atomic fsynced SHA256SUMS + checkpoint_meta.json
  std::sort(written_names.begin(), written_names.end());
  std::ostringstream sums_ss;
  for (const auto &nm : written_names) {
    sums_ss << st::Sha256::file_hex(export_dir + "/" + nm) << "  " << nm << "\n";
  }
  write_text_atomic_fsync(export_dir + "/SHA256SUMS", sums_ss.str());
  const std::string out_sums_sha = st::Sha256::file_hex(export_dir + "/SHA256SUMS");

  const char *mode_s = (cfg.mode == RunMode::Evaluate) ? "evaluate"
                     : (cfg.mode == RunMode::TrainPhase1) ? "train-p1"
                     : (cfg.mode == RunMode::TrainLong)   ? "train-long" : "train-p3";
  std::ostringstream meta_ss;
  meta_ss << "{\n"
          << "  \"schema\": \"sm100_checkpoint_meta.v1\",\n"
          << "  \"mode\": \"" << mode_s << "\",\n"
          << "  \"fit_dir\": \"" << cfg.fit_dir << "\",\n"
          << "  \"fit_sha256sums_sha256\": \"" << fit_sha256sums_hex << "\",\n"
          << "  \"export_sha256sums_sha256\": \"" << out_sums_sha << "\",\n"
          << "  \"file_count\": " << written_names.size() << ",\n"
          << "  \"use_ema\": " << (use_ema ? "true" : "false") << ",\n"
          << "  \"export_bf16_controllers\": " << (cfg.export_bf16_controllers ? "true" : "false") << ",\n"
          << "  \"step\": " << (meta ? meta->step : 0) << ",\n"
          << "  \"max_steps\": " << (meta ? meta->max_steps : cfg.max_steps) << ",\n"
          << "  \"eval_kl\": " << (meta ? meta->eval_kl : -1.0) << ",\n"
          << "  \"eval_ce\": " << (meta ? meta->eval_ce : -1.0) << ",\n"
          << "  \"eval_agree\": " << (meta ? meta->eval_agree : -1.0) << "\n"
          << "}\n";
  write_text_atomic_fsync(export_dir + "/checkpoint_meta.json", meta_ss.str());

  for (auto &g : ema_guards) g->restore();
  std::printf("[Export OK] wrote %zu files + SHA256SUMS (%s) to %s (ema=%s bf16_ctrl=%s)\n",
              written_names.size(), out_sums_sha.substr(0, 16).c_str(), export_dir.c_str(),
              use_ema ? "true" : "false", cfg.export_bf16_controllers ? "true" : "false");
}

} // namespace sm100
