// SPDX-License-Identifier: FSL-1.1-ALv2
// Stage 1 Blackwell SM100a Kernel Parity & Silicon Timing Gate (1x B200).
// Pure C++20/CUDA binary (ZERO PyTorch). Benchmarks every core kernel at exact Inkling-2-Mini
// Phase-1 shapes and validates finite outputs / exact internal invariants & optional binary
// oracle comparison against dumped golden tensors from reference/model.py.

#include "arena.cuh"
#include "attn_sm100.cuh"
#include "config.cuh"
#include "fused_blocks.cuh"
#include "moe_sm100.cuh"
#include "safetensors.hpp"
#include "sculptor.hpp"
#include "trellis_sm100.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <string>
#include <vector>

using namespace sm100;

// Deterministic fast GPU tensor initializer (pseudo-random Gaussian-like BF16/FP32, zero host copy)
static __global__ void fill_bf16_kernel(__nv_bfloat16 *dst, size_t n, uint32_t seed, float scale) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t st = size_t(gridDim.x) * blockDim.x;
  for (; i < n; i += st) {
    uint32_t h = static_cast<uint32_t>(i) * 747796405u + seed * 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    float v = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * scale;
    dst[i] = __float2bfloat16_rn(v);
  }
}

static __global__ void fill_f32_kernel(float *dst, size_t n, uint32_t seed, float scale) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t st = size_t(gridDim.x) * blockDim.x;
  for (; i < n; i += st) {
    uint32_t h = static_cast<uint32_t>(i) * 747796405u + seed * 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    dst[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * scale;
  }
}

static __global__ void fill_u8_kernel(uint8_t *dst, size_t n, uint32_t seed, uint8_t mask) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t st = size_t(gridDim.x) * blockDim.x;
  for (; i < n; i += st) {
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u + seed;
    dst[i] = static_cast<uint8_t>(h & mask);
  }
}

static __global__ void count_nonfinite_bf16_kernel(const __nv_bfloat16 *x, size_t n, uint32_t *bad) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t st = size_t(gridDim.x) * blockDim.x;
  uint32_t loc = 0;
  for (; i < n; i += st) {
    float v = __bfloat162float(x[i]);
    if (!isfinite(v)) ++loc;
  }
  if (loc) atomicAdd(bad, loc);
}

static uint32_t check_finite_bf16(const __nv_bfloat16 *x, size_t n, uint32_t *bad_dev, cudaStream_t s) {
  CUDA_CHECK(cudaMemsetAsync(bad_dev, 0, sizeof(uint32_t), s));
  count_nonfinite_bf16_kernel<<<256, 256, 0, s>>>(x, n, bad_dev);
  uint32_t h = 0;
  CUDA_CHECK(cudaMemcpyAsync(&h, bad_dev, sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return h;
}

template <typename Fn>
static float bench_ms(Fn &&fn, cudaStream_t stream, int warmup = 3, int iters = 10) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0, stream));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(e1, stream));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return ms / float(iters);
}

struct ParityStats {
  double max_abs = 0.0;
  double rel_l2  = 0.0;
  double cos_sim = 1.0;
  int nonfinite  = 0;
};

static ParityStats compare_f32(const float *got, const float *ref, size_t n) {
  ParityStats s{};
  double diff2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double g = double(got[i]), r = double(ref[i]);
    if (!std::isfinite(g) || !std::isfinite(r)) { ++s.nonfinite; continue; }
    double d = std::fabs(g - r);
    if (d > s.max_abs) s.max_abs = d;
    diff2 += d * d; ref2 += r * r; got2 += g * g; dot += g * r;
  }
  s.rel_l2  = std::sqrt(diff2) / std::max(std::sqrt(ref2), 1e-12);
  s.cos_sim = (ref2 > 1e-24 && got2 > 1e-24) ? (dot / (std::sqrt(ref2) * std::sqrt(got2))) : 1.0;
  return s;
}

static ParityStats compare_bf16_dev(const __nv_bfloat16 *got_dev, const uint16_t *ref_host, size_t n, cudaStream_t st) {
  std::vector<uint16_t> got_h(n);
  CUDA_CHECK(cudaMemcpyAsync(got_h.data(), got_dev, n * 2, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<float> gf(n), rf(n);
  for (size_t i = 0; i < n; ++i) {
    gf[i] = bf16_to_f32(got_h[i]);
    rf[i] = bf16_to_f32(ref_host[i]);
  }
  return compare_f32(gf.data(), rf.data(), n);
}

static ParityStats compare_f32_dev(const float *got_dev, const float *ref_host, size_t n, cudaStream_t st) {
  std::vector<float> got_h(n);
  CUDA_CHECK(cudaMemcpyAsync(got_h.data(), got_dev, n * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  return compare_f32(got_h.data(), ref_host, n);
}

static int report_parity(const char *label, const ParityStats &s, double max_rel, double min_cos) {
  bool ok = (s.nonfinite == 0 && s.rel_l2 <= max_rel && s.cos_sim >= min_cos);
  std::printf("  [PARITY] %-26s max_abs=%.4e rel_l2=%.4e cos=%.6f nf=%d  [%s]\n",
              label, s.max_abs, s.rel_l2, s.cos_sim, s.nonfinite, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

template <typename T>
static T *upload_st(DeviceArena &arena, const st::SafeTensorsFile &sf, const std::string &key, cudaStream_t st) {
  const auto &info = sf.info(key);
  size_t count = size_t(info.nbytes) / sizeof(T);
  T *ptr = arena.alloc<T>(count, key.c_str());
  CUDA_CHECK(cudaMemcpyAsync(ptr, sf.raw_ptr(key), size_t(info.nbytes), cudaMemcpyHostToDevice, st));
  return ptr;
}

static int run_oracle_parity(
    const std::string &oracle_path,
    const std::string &model_dir,
    const std::string &fit_dir,
    FusedBlocksWorkspace &fws,
    AttnWorkspace &aws,
    MoeWorkspace &mws,
    cudaStream_t stream) {
  std::printf("\n=== [0] Exact Numerical Oracle Parity Suite (%s) ===\n", oracle_path.c_str());
  st::SafeTensorsFile of(oracle_path);
  DeviceArena oa;
  oa.init(0, size_t(8) * 1024 * 1024 * 1024ULL);
  int failures = 0;

  // 1. DepthMix (S=5, Q=3, T=128)
  {
    const int T = 128, S = 5, Q = 3;
    float *q_d = upload_st<float>(oa, of, "dm.queries", stream);
    __nv_bfloat16 *srcs_d = upload_st<__nv_bfloat16>(oa, of, "dm.srcs", stream);
    __nv_bfloat16 *dout_d = upload_st<__nv_bfloat16>(oa, of, "dm.dout", stream);
    __nv_bfloat16 *y_d = oa.alloc<__nv_bfloat16>(size_t(Q) * T * HIDDEN_SIZE, "o_dm_y");
    float *sw_d = oa.alloc<float>(size_t(T) * Q * MAX_DEPTH_SOURCES, "o_dm_sw");
    float *sir_d = oa.alloc<float>(size_t(T) * MAX_DEPTH_SOURCES, "o_dm_sir");
    float *dq_d = oa.alloc<float>(size_t(Q) * HIDDEN_SIZE, "o_dm_dq");
    __nv_bfloat16 *dsrcs_d = oa.alloc<__nv_bfloat16>(size_t(S) * T * HIDDEN_SIZE, "o_dm_dsrcs");
    CUDA_CHECK(cudaMemsetAsync(dq_d, 0, size_t(Q) * HIDDEN_SIZE * 4, stream));
    CUDA_CHECK(cudaMemsetAsync(dsrcs_d, 0, size_t(S) * T * HIDDEN_SIZE * 2, stream));
    const __nv_bfloat16 *sp[MAX_DEPTH_SOURCES] = {};
    __nv_bfloat16 *dsp[MAX_DEPTH_SOURCES] = {};
    for (int s = 0; s < S; ++s) {
      sp[s]  = srcs_d  + size_t(s) * T * HIDDEN_SIZE;
      dsp[s] = dsrcs_d + size_t(s) * T * HIDDEN_SIZE;
    }
    depth_mix_fwd_sm100(q_d, sp, S, Q, T, y_d, sw_d, sir_d, stream);
    depth_mix_bwd_sm100(q_d, sp, sw_d, sir_d, dout_d, S, Q, T, dq_d, dsp, stream);
    failures += report_parity("DepthMix.y", compare_bf16_dev(y_d, of.ptr<uint16_t>("dm.y"), size_t(Q) * T * HIDDEN_SIZE, stream), 1e-2, 0.9999);
    failures += report_parity("DepthMix.dq", compare_f32_dev(dq_d, of.ptr<float>("dm.dq"), size_t(Q) * HIDDEN_SIZE, stream), 1e-2, 0.9999);
    failures += report_parity("DepthMix.dsrcs", compare_bf16_dev(dsrcs_d, of.ptr<uint16_t>("dm.dsrcs"), size_t(S) * T * HIDDEN_SIZE, stream), 1.5e-2, 0.9998);

    // Self-consistency check: depth_mix_reconstruct & fused depth_mix_rms_{fwd,bwd} with exact save_stride=S!
    __nv_bfloat16 *rec_d = oa.alloc<__nv_bfloat16>(size_t(Q) * T * HIDDEN_SIZE, "o_dm_rec");
    depth_mix_reconstruct_sm100(sp, sw_d, sir_d, S, Q, T, rec_d, stream);
    failures += report_parity("DepthMix.reconstruct", compare_bf16_dev(rec_d, of.ptr<uint16_t>("dm.y"), size_t(Q) * T * HIDDEN_SIZE, stream), 1e-2, 0.9999);

    float *nw_d = upload_st<float>(oa, of, "mg.norm_w", stream);
    const float *nws[3] = {nw_d, nw_d, nw_d};
    __nv_bfloat16 *ref_rn_d = oa.alloc<__nv_bfloat16>(size_t(Q) * T * HIDDEN_SIZE, "o_dmr_ref");
    float *ref_ir_d = oa.alloc<float>(size_t(Q) * T, "o_dmr_ir");
    __nv_bfloat16 *ref_dmi_d = oa.alloc<__nv_bfloat16>(size_t(Q) * T * HIDDEN_SIZE, "o_dmr_dmi");
    float *ref_dq_d = oa.alloc<float>(size_t(Q) * HIDDEN_SIZE, "o_dmr_rdq");
    __nv_bfloat16 *ref_ds_d = oa.alloc<__nv_bfloat16>(size_t(S) * T * HIDDEN_SIZE, "o_dmr_rds");
    CUDA_CHECK(cudaMemsetAsync(ref_dq_d, 0, size_t(Q) * HIDDEN_SIZE * 4, stream));
    CUDA_CHECK(cudaMemsetAsync(ref_ds_d, 0, size_t(S) * T * HIDDEN_SIZE * 2, stream));
    __nv_bfloat16 *rdsp[MAX_DEPTH_SOURCES] = {};
    for (int s = 0; s < S; ++s) rdsp[s] = ref_ds_d + size_t(s) * T * HIDDEN_SIZE;
    for (int q = 0; q < Q; ++q) {
      rms_norm_fwd_sm100(y_d + size_t(q) * T * HIDDEN_SIZE, nw_d, T, HIDDEN_SIZE,
                         ref_rn_d + size_t(q) * T * HIDDEN_SIZE, ref_ir_d + size_t(q) * T, stream);
      rms_norm_bwd_sm100(y_d + size_t(q) * T * HIDDEN_SIZE, nw_d, ref_ir_d + size_t(q) * T,
                         dout_d + size_t(q) * T * HIDDEN_SIZE, T, HIDDEN_SIZE,
                         ref_dmi_d + size_t(q) * T * HIDDEN_SIZE, stream);
    }
    depth_mix_bwd_sm100(q_d, sp, sw_d, sir_d, ref_dmi_d, S, Q, T, ref_dq_d, rdsp, stream);

    __nv_bfloat16 *fus_y_d = oa.alloc<__nv_bfloat16>(size_t(Q) * T * HIDDEN_SIZE, "o_dmr_fy");
    float *fus_sw_d = oa.alloc<float>(size_t(T) * Q * S, "o_dmr_fsw");
    float *fus_sir_d = oa.alloc<float>(size_t(T) * S, "o_dmr_fsir");
    float *fus_ir_d = oa.alloc<float>(size_t(Q) * T, "o_dmr_fir");
    float *fus_dq_d = oa.alloc<float>(size_t(Q) * HIDDEN_SIZE, "o_dmr_fdq");
    __nv_bfloat16 *fus_ds_d = oa.alloc<__nv_bfloat16>(size_t(S) * T * HIDDEN_SIZE, "o_dmr_fds");
    CUDA_CHECK(cudaMemsetAsync(fus_dq_d, 0, size_t(Q) * HIDDEN_SIZE * 4, stream));
    CUDA_CHECK(cudaMemsetAsync(fus_ds_d, 0, size_t(S) * T * HIDDEN_SIZE * 2, stream));
    __nv_bfloat16 *fouts[3] = {fus_y_d, fus_y_d + size_t(T) * HIDDEN_SIZE, fus_y_d + size_t(2) * T * HIDDEN_SIZE};
    float *frns[3] = {fus_ir_d, fus_ir_d + T, fus_ir_d + 2 * T};
    const float *cfrns[3] = {fus_ir_d, fus_ir_d + T, fus_ir_d + 2 * T};
    const __nv_bfloat16 *fdos[3] = {dout_d, dout_d + size_t(T) * HIDDEN_SIZE, dout_d + size_t(2) * T * HIDDEN_SIZE};
    __nv_bfloat16 *fdsp[MAX_DEPTH_SOURCES] = {};
    for (int s = 0; s < S; ++s) fdsp[s] = fus_ds_d + size_t(s) * T * HIDDEN_SIZE;
    depth_mix_rms_fwd_sm100(q_d, sp, nws, S, Q, T, fouts, fus_sw_d, fus_sir_d, frns, stream, S);
    depth_mix_rms_bwd_sm100(q_d, sp, nws, fus_sw_d, fus_sir_d, cfrns, fdos, S, Q, T, fus_dq_d, fdsp, stream, S);
    std::vector<uint16_t> h_ry(size_t(Q) * T * HIDDEN_SIZE), h_rds(size_t(S) * T * HIDDEN_SIZE);
    std::vector<float> h_rdq(size_t(Q) * HIDDEN_SIZE);
    CUDA_CHECK(cudaMemcpyAsync(h_ry.data(),  ref_rn_d, h_ry.size() * 2,  cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_rdq.data(), ref_dq_d, h_rdq.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_rds.data(), ref_ds_d, h_rds.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    failures += report_parity("DepthMixRMS.y(vs_unfused)", compare_bf16_dev(fus_y_d, h_ry.data(), h_ry.size(), stream), 1e-3, 0.99999);
    failures += report_parity("DepthMixRMS.dq(vs_unfused)", compare_f32_dev(fus_dq_d, h_rdq.data(), h_rdq.size(), stream), 1e-3, 0.99999);
    failures += report_parity("DepthMixRMS.dsrcs(vs_unfused)", compare_bf16_dev(fus_ds_d, h_rds.data(), h_rds.size(), stream), 1e-3, 0.99999);
  }

  // 2. MessageGate + RMSNorm (T=128)
  {
    const int T = 128;
    __nv_bfloat16 *x_d = upload_st<__nv_bfloat16>(oa, of, "mg.x", stream);
    __nv_bfloat16 *m_d = upload_st<__nv_bfloat16>(oa, of, "mg.msg", stream);
    __nv_bfloat16 *wd_d = upload_st<__nv_bfloat16>(oa, of, "mg.w_down", stream);
    __nv_bfloat16 *wf_d = upload_st<__nv_bfloat16>(oa, of, "mg.w_fg", stream);
    float *nw_d = upload_st<float>(oa, of, "mg.norm_w", stream);
    __nv_bfloat16 *do_d = upload_st<__nv_bfloat16>(oa, of, "mg.dout", stream);
    __nv_bfloat16 *y_d = oa.alloc<__nv_bfloat16>(size_t(T) * HIDDEN_SIZE, "o_mg_y");
    __nv_bfloat16 *lr_d = oa.alloc<__nv_bfloat16>(size_t(T) * CTRL_GATE_RANK, "o_mg_lr");
    float *irx = oa.alloc<float>(T, "o_irx"), *irm = oa.alloc<float>(T, "o_irm"), *iry = oa.alloc<float>(T, "o_iry");
    __nv_bfloat16 *dx_d = oa.alloc<__nv_bfloat16>(size_t(T) * HIDDEN_SIZE, "o_mg_dx");
    __nv_bfloat16 *dm_d = oa.alloc<__nv_bfloat16>(size_t(T) * HIDDEN_SIZE, "o_mg_dm");
    float *dwd = oa.alloc<float>(size_t(CTRL_GATE_RANK) * 2 * HIDDEN_SIZE, "o_mg_dwd");
    float *dwf = oa.alloc<float>(size_t(2 * HIDDEN_SIZE) * CTRL_GATE_RANK, "o_mg_dwf");
    CUDA_CHECK(cudaMemsetAsync(dwd, 0, size_t(CTRL_GATE_RANK) * 2 * HIDDEN_SIZE * 4, stream));
    CUDA_CHECK(cudaMemsetAsync(dwf, 0, size_t(2 * HIDDEN_SIZE) * CTRL_GATE_RANK * 4, stream));
    message_gate_fwd_sm100(x_d, m_d, wd_d, wf_d, nw_d, T, y_d, lr_d, irx, irm, iry, fws, stream);
    message_gate_bwd_sm100(x_d, m_d, wd_d, wf_d, nw_d, lr_d, irx, irm, iry, do_d, T, dx_d, dm_d, dwd, dwf, fws, stream);
    failures += report_parity("MsgGate.y", compare_bf16_dev(y_d, of.ptr<uint16_t>("mg.y"), size_t(T) * HIDDEN_SIZE, stream), 1.5e-2, 0.9998);
    failures += report_parity("MsgGate.dx", compare_bf16_dev(dx_d, of.ptr<uint16_t>("mg.dx"), size_t(T) * HIDDEN_SIZE, stream), 2e-2, 0.9995);
    failures += report_parity("MsgGate.dmsg", compare_bf16_dev(dm_d, of.ptr<uint16_t>("mg.dmsg"), size_t(T) * HIDDEN_SIZE, stream), 2e-2, 0.9995);
    failures += report_parity("MsgGate.dw_down", compare_f32_dev(dwd, of.ptr<float>("mg.dw_down"), size_t(CTRL_GATE_RANK) * 2 * HIDDEN_SIZE, stream), 2e-2, 0.9995);
    failures += report_parity("MsgGate.dw_fg", compare_f32_dev(dwf, of.ptr<float>("mg.dw_fg"), size_t(2 * HIDDEN_SIZE) * CTRL_GATE_RANK, stream), 2e-2, 0.9995);
  }

  // 3. ShortConv + DynamicConv + TurboQuant + L2Clip (T=128)
  {
    const int T = 128;
    int32_t *pos_d = upload_st<int32_t>(oa, of, "sc.pos", stream);
    __nv_bfloat16 *sc_x = upload_st<__nv_bfloat16>(oa, of, "sc.x", stream);
    float *sc_w = upload_st<float>(oa, of, "sc.w", stream);
    __nv_bfloat16 *sc_res = upload_st<__nv_bfloat16>(oa, of, "sc.res", stream);
    __nv_bfloat16 *sc_do = upload_st<__nv_bfloat16>(oa, of, "sc.dout", stream);
    __nv_bfloat16 *sc_y = oa.alloc<__nv_bfloat16>(size_t(T) * HIDDEN_SIZE, "o_sc_y");
    __nv_bfloat16 *sc_dx = oa.alloc<__nv_bfloat16>(size_t(T) * HIDDEN_SIZE, "o_sc_dx");
    float *sc_dw = oa.alloc<float>(size_t(HIDDEN_SIZE) * 4, "o_sc_dw");
    CUDA_CHECK(cudaMemsetAsync(sc_dw, 0, size_t(HIDDEN_SIZE) * 4 * 4, stream));
    short_conv_fwd_sm100(sc_x, sc_w, pos_d, sc_res, T, HIDDEN_SIZE, sc_y, stream);
    short_conv_bwd_sm100(sc_x, sc_w, pos_d, sc_do, T, HIDDEN_SIZE, sc_dx, sc_dw, stream);
    failures += report_parity("ShortConv.y", compare_bf16_dev(sc_y, of.ptr<uint16_t>("sc.y"), size_t(T) * HIDDEN_SIZE, stream), 1e-2, 0.9999);
    failures += report_parity("ShortConv.dx", compare_bf16_dev(sc_dx, of.ptr<uint16_t>("sc.dx"), size_t(T) * HIDDEN_SIZE, stream), 1e-2, 0.9999);
    failures += report_parity("ShortConv.dw", compare_f32_dev(sc_dw, of.ptr<float>("sc.dw"), size_t(HIDDEN_SIZE) * 4, stream), 1e-2, 0.9999);

    // Self-consistency check: fused short_conv_k_l2clip_fwd & short_conv_v_rmsnorm_fwd vs unfused 2-kernel path!
    __nv_bfloat16 *kv_ref_c = oa.alloc<__nv_bfloat16>(size_t(T) * KV_PROJ_DIM, "o_kv_rc");
    __nv_bfloat16 *kv_ref_k = oa.alloc<__nv_bfloat16>(size_t(T) * KV_PROJ_DIM, "o_kv_rk");
    __nv_bfloat16 *kv_ref_v = oa.alloc<__nv_bfloat16>(size_t(T) * KV_PROJ_DIM, "o_kv_rv");
    __nv_bfloat16 *kv_fus_k = oa.alloc<__nv_bfloat16>(size_t(T) * KV_PROJ_DIM, "o_kv_fk");
    __nv_bfloat16 *kv_fus_v = oa.alloc<__nv_bfloat16>(size_t(T) * KV_PROJ_DIM, "o_kv_fv");
    __nv_bfloat16 *kv_fus_c = oa.alloc<__nv_bfloat16>(size_t(T) * KV_PROJ_DIM, "o_kv_fc");
    float *kv_ref_ir = oa.alloc<float>(size_t(T) * KV_HEADS, "o_kv_rir");
    float *kv_fus_ir = oa.alloc<float>(size_t(T) * KV_HEADS, "o_kv_fir");
    short_conv_fwd_sm100(sc_x, sc_w, pos_d, nullptr, T, KV_PROJ_DIM, kv_ref_c, stream);
    l2_clip_heads_fwd_sm100(kv_ref_c, nullptr, nullptr, QK_L2_CLIP_THRESHOLD, T, KV_HEADS, HEAD_DIM, kv_ref_k, stream);
    rms_norm_fwd_sm100(kv_ref_c, nullptr, T * KV_HEADS, HEAD_DIM, kv_ref_v, kv_ref_ir, stream);
    short_conv_k_l2clip_fwd_sm100(sc_x, sc_w, pos_d, T, kv_fus_k, kv_fus_c, stream);
    short_conv_v_rmsnorm_fwd_sm100(sc_x, sc_w, pos_d, T, kv_fus_v, nullptr, kv_fus_ir, stream);
    std::vector<uint16_t> h_rk(size_t(T) * KV_PROJ_DIM), h_rv(size_t(T) * KV_PROJ_DIM);
    std::vector<float> h_rir(size_t(T) * KV_HEADS);
    CUDA_CHECK(cudaMemcpyAsync(h_rk.data(), kv_ref_k, h_rk.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_rv.data(), kv_ref_v, h_rv.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_rir.data(), kv_ref_ir, h_rir.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    failures += report_parity("ShortConvK+Clip(vs_unfused)", compare_bf16_dev(kv_fus_k, h_rk.data(), h_rk.size(), stream), 1e-3, 0.99999);
    failures += report_parity("ShortConvV+RMS(vs_unfused)", compare_bf16_dev(kv_fus_v, h_rv.data(), h_rv.size(), stream), 1e-3, 0.99999);
    failures += report_parity("ShortConvV.ir(vs_unfused)", compare_f32_dev(kv_fus_ir, h_rir.data(), h_rir.size(), stream), 1e-4, 0.999999);

    __nv_bfloat16 *dc_x = upload_st<__nv_bfloat16>(oa, of, "dc.x", stream);
    __nv_bfloat16 *dc_dyn = upload_st<__nv_bfloat16>(oa, of, "dc.dyn_w", stream);
    float *dc_sw = upload_st<float>(oa, of, "dc.static_w", stream);
    __nv_bfloat16 *dc_do = upload_st<__nv_bfloat16>(oa, of, "dc.dout", stream);
    __nv_bfloat16 *dc_y = oa.alloc<__nv_bfloat16>(size_t(T) * KV_PROJ_DIM, "o_dc_y");
    __nv_bfloat16 *dc_dx = oa.alloc<__nv_bfloat16>(size_t(T) * KV_PROJ_DIM, "o_dc_dx");
    __nv_bfloat16 *dc_ddyn = oa.alloc<__nv_bfloat16>(size_t(T) * KV_HEADS * 4, "o_dc_ddyn");
    float *dc_dsw = oa.alloc<float>(size_t(KV_PROJ_DIM) * 4, "o_dc_dsw");
    CUDA_CHECK(cudaMemsetAsync(dc_dsw, 0, size_t(KV_PROJ_DIM) * 4 * 4, stream));
    dynamic_conv_fwd_sm100(dc_x, dc_dyn, dc_sw, pos_d, T, dc_y, stream);
    dynamic_conv_bwd_sm100(dc_x, dc_dyn, dc_sw, pos_d, dc_do, T, dc_dx, dc_ddyn, dc_dsw, stream);
    failures += report_parity("DynConv.y", compare_bf16_dev(dc_y, of.ptr<uint16_t>("dc.y"), size_t(T) * KV_PROJ_DIM, stream), 1e-2, 0.9999);
    failures += report_parity("DynConv.dx", compare_bf16_dev(dc_dx, of.ptr<uint16_t>("dc.dx"), size_t(T) * KV_PROJ_DIM, stream), 1e-2, 0.9999);
    failures += report_parity("DynConv.ddyn_w", compare_bf16_dev(dc_ddyn, of.ptr<uint16_t>("dc.ddyn_w"), size_t(T) * KV_HEADS * 4, stream), 1.5e-2, 0.9998);
    failures += report_parity("DynConv.dstatic_w", compare_f32_dev(dc_dsw, of.ptr<float>("dc.dstatic_w"), size_t(KV_PROJ_DIM) * 4, stream), 1e-2, 0.9999);

    float *tq_sg = upload_st<float>(oa, of, "tq.signs", stream);
    __nv_bfloat16 *tq_k4 = upload_st<__nv_bfloat16>(oa, of, "tq.in", stream);
    __nv_bfloat16 *tq_v3 = upload_st<__nv_bfloat16>(oa, of, "tq.in", stream);
    turboquant_kv_ste_fwd_sm100(tq_k4, tq_sg, pos_d, T, 4, 8, stream);
    turboquant_kv_ste_fwd_sm100(tq_v3, tq_sg, pos_d, T, 3, 8, stream);
    failures += report_parity("TurboQuant.K4_pk8", compare_bf16_dev(tq_k4, of.ptr<uint16_t>("tq.k4"), size_t(T) * KV_PROJ_DIM, stream), 1e-2, 0.9999);
    failures += report_parity("TurboQuant.V3_pk8", compare_bf16_dev(tq_v3, of.ptr<uint16_t>("tq.v3"), size_t(T) * KV_PROJ_DIM, stream), 1e-2, 0.9999);

    __nv_bfloat16 *lc_x = upload_st<__nv_bfloat16>(oa, of, "lc.x", stream);
    float *lc_sc = upload_st<float>(oa, of, "lc.scale", stream);
    int32_t *lc_pos = upload_st<int32_t>(oa, of, "lc.pos", stream);
    __nv_bfloat16 *lc_do = upload_st<__nv_bfloat16>(oa, of, "lc.dout", stream);
    __nv_bfloat16 *lc_y = oa.alloc<__nv_bfloat16>(size_t(T) * Q_PROJ_DIM, "o_lc_y");
    __nv_bfloat16 *lc_dx = oa.alloc<__nv_bfloat16>(size_t(T) * Q_PROJ_DIM, "o_lc_dx");
    l2_clip_heads_fwd_sm100(lc_x, lc_sc, lc_pos, QK_L2_CLIP_THRESHOLD, T, QUERY_HEADS, HEAD_DIM, lc_y, stream);
    l2_clip_heads_bwd_sm100(lc_x, lc_sc, lc_pos, lc_do, QK_L2_CLIP_THRESHOLD, T, QUERY_HEADS, HEAD_DIM, lc_dx, stream);
    failures += report_parity("L2Clip+LogScale.y", compare_bf16_dev(lc_y, of.ptr<uint16_t>("lc.y"), size_t(T) * Q_PROJ_DIM, stream), 1e-2, 0.9999);
    failures += report_parity("L2Clip+LogScale.dx", compare_bf16_dev(lc_dx, of.ptr<uint16_t>("lc.dx"), size_t(T) * Q_PROJ_DIM, stream), 1e-2, 0.9999);
  }

  // 4. Relative-Bias + Per-Token Sink FMHA (slide, glob, cp2 q_base=379) — fwd + ALL 5 grads!
  for (const char *tag : {"slide", "glob", "cp2"}) {
    std::string p = std::string("attn.") + tag + ".";
    const int32_t *meta = of.ptr<int32_t>(p + "meta");
    int window = meta[0], q_base = meta[1], max_doc = meta[2];
    int num_docs = int(of.info(p + "cu").shape[0]) - 1;
    int tq = int(of.info(p + "q").shape[0]);
    int tk = int(of.info(p + "k").shape[0]);
    int32_t *cu = upload_st<int32_t>(oa, of, p + "cu", stream);
    __nv_bfloat16 *q = upload_st<__nv_bfloat16>(oa, of, p + "q", stream);
    __nv_bfloat16 *k = upload_st<__nv_bfloat16>(oa, of, p + "k", stream);
    __nv_bfloat16 *v = upload_st<__nv_bfloat16>(oa, of, p + "v", stream);
    __nv_bfloat16 *rel = upload_st<__nv_bfloat16>(oa, of, p + "rel", stream);
    __nv_bfloat16 *rp = upload_st<__nv_bfloat16>(oa, of, p + "rp", stream);
    __nv_bfloat16 *sink = upload_st<__nv_bfloat16>(oa, of, p + "sink", stream);
    __nv_bfloat16 *dout = upload_st<__nv_bfloat16>(oa, of, p + "dout", stream);

    __nv_bfloat16 *out = oa.alloc<__nv_bfloat16>(size_t(tq) * Q_PROJ_DIM, "o_a_out");
    float *lse = oa.alloc<float>(size_t(tq) * QUERY_HEADS, "o_a_lse");
    __nv_bfloat16 *dq = oa.alloc<__nv_bfloat16>(size_t(tq) * Q_PROJ_DIM, "o_a_dq");
    __nv_bfloat16 *dk = oa.alloc<__nv_bfloat16>(size_t(tk) * KV_PROJ_DIM, "o_a_dk");
    __nv_bfloat16 *dv = oa.alloc<__nv_bfloat16>(size_t(tk) * KV_PROJ_DIM, "o_a_dv");
    __nv_bfloat16 *drel = oa.alloc<__nv_bfloat16>(size_t(tq) * REL_PROJ_DIM, "o_a_drel");
    __nv_bfloat16 *dsink = oa.alloc<__nv_bfloat16>(size_t(tq) * QUERY_HEADS, "o_a_dsink");

    rel_fmha_forward_sm100(q, k, v, rel, rp, sink, cu, num_docs, tq, tk, max_doc, window, q_base, out, lse, aws, stream);
    rel_fmha_backward_sm100(q, k, v, rel, rp, sink, out, lse, dout, cu, num_docs, tq, tk, max_doc, window, q_base, dq, dk, dv, drel, dsink, aws, stream);

    failures += report_parity((p + "out").c_str(), compare_bf16_dev(out, of.ptr<uint16_t>(p + "out"), size_t(tq) * Q_PROJ_DIM, stream), 2.5e-2, 0.9995);
    failures += report_parity((p + "lse").c_str(), compare_f32_dev(lse, of.ptr<float>(p + "lse"), size_t(tq) * QUERY_HEADS, stream), 1e-2, 0.9999);
    failures += report_parity((p + "dq").c_str(), compare_bf16_dev(dq, of.ptr<uint16_t>(p + "dq"), size_t(tq) * Q_PROJ_DIM, stream), 3e-2, 0.999);
    failures += report_parity((p + "dk").c_str(), compare_bf16_dev(dk, of.ptr<uint16_t>(p + "dk"), size_t(tk) * KV_PROJ_DIM, stream), 3e-2, 0.999);
    failures += report_parity((p + "dv").c_str(), compare_bf16_dev(dv, of.ptr<uint16_t>(p + "dv"), size_t(tk) * KV_PROJ_DIM, stream), 3e-2, 0.999);
    failures += report_parity((p + "drel").c_str(), compare_bf16_dev(drel, of.ptr<uint16_t>(p + "drel"), size_t(tq) * REL_PROJ_DIM, stream), 3e-2, 0.999);
    failures += report_parity((p + "dsink").c_str(), compare_bf16_dev(dsink, of.ptr<uint16_t>(p + "dsink"), size_t(tq) * QUERY_HEADS, stream), 2e-2, 0.9995);
  }

  // 5. Real Box-12 Trellis Decode (exact bit-for-bit BF16!) + Viterbi 0-flip certificate
  if (fit_dir.empty() || !std::filesystem::exists(fit_dir)) {
    std::fprintf(stderr, "  [PARITY] Trellis.b2..5  [FAIL: --fit-dir missing or unreadable]\n");
    ++failures;
  } else {
    for (int bits : {2, 3, 4, 5}) {
      std::string key = "trellis.b" + std::to_string(bits) + ".w_bf16_r256";
      if (!of.has(key)) {
        if (bits <= 4) {
          std::fprintf(stderr, "  [PARITY] Trellis.b%d.bf16  [FAIL: oracle key %s missing]\n", bits, key.c_str());
          ++failures;
        } else {
          std::printf("  [PARITY] Trellis.b%d.bf16  [SKIP: optional oracle key %s not present]\n", bits, key.c_str());
        }
        continue;
      }
      std::string tbl_path = fit_dir + "/trellis-table-" + std::to_string(bits) + "bit.safetensors";
      std::string exp_path = fit_dir + "/layer0.gate-up.fit-" + REFIT_V2_FIT_TAG + ".b" + std::to_string(bits) + ".safetensors";
      st::SafeTensorsFile tf(tbl_path), ef(exp_path);
      TrellisBucketDev tb{};
      tb.bits = bits; tb.num_experts = 1; tb.rows = EXPERT_GU_OUT; tb.cols = HIDDEN_SIZE;
      int32_t slot0 = 0;
      int32_t *sl_d = oa.alloc<int32_t>(1, "tr_sl");
      CUDA_CHECK(cudaMemcpyAsync(sl_d, &slot0, 4, cudaMemcpyHostToDevice, stream));
      tb.local_slots = sl_d;
      tb.table = upload_st<float>(oa, tf, "table", stream);
      tb.start_state = oa.alloc<uint8_t>(EXPERT_GU_OUT, "tr_st");
      CUDA_CHECK(cudaMemcpyAsync(tb.start_state, ef.raw_ptr("start_state"), EXPERT_GU_OUT, cudaMemcpyHostToDevice, stream));
      tb.scale = oa.alloc<float>(1, "tr_sc");
      CUDA_CHECK(cudaMemcpyAsync(tb.scale, ef.raw_ptr("scale"), 4, cudaMemcpyHostToDevice, stream));
      for (int p = 0; p < bits; ++p) {
        tb.planes[p] = oa.alloc<uint8_t>(size_t(EXPERT_GU_OUT) * (HIDDEN_SIZE >> 3), "tr_pl");
        CUDA_CHECK(cudaMemcpyAsync(tb.planes[p], ef.raw_ptr("plane." + std::to_string(p)),
                                   size_t(EXPERT_GU_OUT) * (HIDDEN_SIZE >> 3), cudaMemcpyHostToDevice, stream));
      }
      __nv_bfloat16 *w_d = oa.alloc<__nv_bfloat16>(size_t(EXPERT_GU_OUT) * HIDDEN_SIZE, "tr_w");
      decode_trellis_bucket_bf16(tb, w_d, stream, false);
      std::string lbl = "Trellis.b" + std::to_string(bits) + ".bf16";
      const size_t n_check = size_t(256) * HIDDEN_SIZE;
      std::vector<uint16_t> got_u16(n_check);
      CUDA_CHECK(cudaMemcpyAsync(got_u16.data(), w_d, n_check * 2, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const uint16_t *ref_u16 = of.ptr<uint16_t>(key);
      size_t word_mismatches = 0;
      for (size_t i = 0; i < n_check; ++i) {
        if (got_u16[i] != ref_u16[i]) ++word_mismatches;
      }
      auto st_bf = compare_bf16_dev(w_d, ref_u16, n_check, stream);
      std::printf("  [PARITY] %-34s exact_u16_mismatch=%zu/%zu rel_l2=%.3e max_abs=%.3e cos=%.10f [%s]\n",
                  lbl.c_str(), word_mismatches, n_check, st_bf.rel_l2, st_bf.max_abs, st_bf.cos_sim,
                  word_mismatches == 0 ? "PASS" : "FAIL");
      if (word_mismatches != 0) ++failures;

      // Step-0 Viterbi certificate + row-by-row Fisher-enabled parity verification!
      int tbl_elems = TRELLIS_NUM_WINDOWS * (1 << (bits - 1));
      const float *tbl_h = tf.ptr<float>("table");
      std::vector<float> lo_h, hi_h;
      compute_nearest_lut_intervals_host(tbl_h, tbl_elems, lo_h, hi_h);
      float *lo_d = oa.alloc<float>(tbl_elems, "tr_lo");
      float *hi_d = oa.alloc<float>(tbl_elems, "tr_hi");
      CUDA_CHECK(cudaMemcpyAsync(lo_d, lo_h.data(), tbl_elems * 4, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(hi_d, hi_h.data(), tbl_elems * 4, cudaMemcpyHostToDevice, stream));

      const size_t n_el = size_t(EXPERT_GU_OUT) * HIDDEN_SIZE;
      const size_t n_blks = n_el >> TRELLIS_OPT_SHIFT;
      const int col_b = HIDDEN_SIZE >> 3;
      const size_t pl_bytes = size_t(EXPERT_GU_OUT) * col_b;
      tb.delta_u_i16 = oa.alloc<int16_t>(n_el, "tr_du");
      tb.v_q         = oa.alloc<uint8_t>(n_el, "tr_vq");
      tb.v_scale     = oa.alloc<float>(n_blks, "tr_vsc");
      std::vector<uint8_t> vq_h(n_el);
      std::vector<float>   vsc_h(n_blks);
      for (size_t i = 0; i < n_el; ++i) vq_h[i] = static_cast<uint8_t>(16u + ((i * 2654435761ULL) % 239u));
      for (size_t i = 0; i < n_blks; ++i) vsc_h[i] = 0.05f + 0.01f * float(i % 19u);
      CUDA_CHECK(cudaMemcpyAsync(tb.v_q, vq_h.data(), n_el, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(tb.v_scale, vsc_h.data(), n_blks * 4, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemsetAsync(tb.delta_u_i16, 0, n_el * 2, stream));
      uint32_t *vs_d = oa.alloc<uint32_t>(5, "tr_vs");
      CUDA_CHECK(cudaMemsetAsync(vs_d, 0, 5 * sizeof(uint32_t), stream));
      viterbi_resnap_bucket_sm100(tb, lo_d, hi_d, vs_d, 0.15f, true, stream);
      uint32_t vs[5] = {};
      CUDA_CHECK(cudaMemcpyAsync(vs, vs_d, 5 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      bool ok0 = (vs[0] == uint32_t(EXPERT_GU_OUT) && vs[1] == 0 && vs[2] == 0 && vs[3] == 0 && vs[4] == 0);
      std::printf("  [PARITY] Trellis.b%d.viterbi_step0  cert=%u/%d dp=%u acc=%u flips=%u sat=%u  [%s]\n",
                  bits, vs[0], EXPERT_GU_OUT, vs[1], vs[2], vs[3], vs[4], ok0 ? "PASS" : "FAIL");
      if (!ok0) ++failures;

      // Host helper to verify per-row monotonic acceptance, rejected-row byte preservation, and proximal_pull
      auto verify_viterbi_case = [&](const char *tag, int du_amp, bool require_flips) {
        // Snapshot pre-resnap start_state & planes from original file bytes
        std::vector<uint8_t> st_pre(EXPERT_GU_OUT);
        std::memcpy(st_pre.data(), ef.raw_ptr("start_state"), EXPERT_GU_OUT);
        std::vector<std::vector<uint8_t>> pl_pre(bits, std::vector<uint8_t>(pl_bytes));
        for (int p = 0; p < bits; ++p) {
          std::memcpy(pl_pre[p].data(), ef.raw_ptr("plane." + std::to_string(p)), pl_bytes);
          CUDA_CHECK(cudaMemcpyAsync(tb.planes[p], pl_pre[p].data(), pl_bytes, cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(tb.start_state, st_pre.data(), EXPERT_GU_OUT, cudaMemcpyHostToDevice, stream));
        std::vector<int16_t> du_pre(n_el);
        const uint64_t span = uint64_t(2 * du_amp + 1);
        for (size_t idx = 0; idx < n_el; ++idx) {
          du_pre[idx] = static_cast<int16_t>(int64_t((idx * 1315423911ULL + uint64_t(bits) * 97ULL) % span) - du_amp);
        }
        CUDA_CHECK(cudaMemcpyAsync(tb.delta_u_i16, du_pre.data(), n_el * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(vs_d, 0, 5 * sizeof(uint32_t), stream));
        viterbi_resnap_bucket_sm100(tb, lo_d, hi_d, vs_d, 0.15f, true, stream);

        uint32_t stats[5] = {};
        std::vector<uint8_t> st_post(EXPERT_GU_OUT);
        std::vector<std::vector<uint8_t>> pl_post(bits, std::vector<uint8_t>(pl_bytes));
        std::vector<int16_t> du_post(n_el);
        CUDA_CHECK(cudaMemcpyAsync(stats, vs_d, 5 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(st_post.data(), tb.start_state, EXPERT_GU_OUT, cudaMemcpyDeviceToHost, stream));
        for (int p = 0; p < bits; ++p) {
          CUDA_CHECK(cudaMemcpyAsync(pl_post[p].data(), tb.planes[p], pl_bytes, cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(du_post.data(), tb.delta_u_i16, n_el * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto unpack_col = [&](const std::vector<uint8_t> &st_v, const std::vector<std::vector<uint8_t>> &pl_v, int row, int col) -> uint16_t {
          int cb = col >> 3;
          int sh = 7 - (col & 7);
          size_t off = size_t(row) * col_b;
          uint32_t prev = (cb == 0) ? uint32_t(st_v[row]) : uint32_t(pl_v[0][off + cb - 1]);
          uint32_t win = (((prev << 8) | uint32_t(pl_v[0][off + cb])) >> sh) & 0x1FFu;
          uint32_t ch = (uint32_t(pl_v[1][off + cb]) >> sh) & 1u;
          if (bits >= 3) ch |= ((uint32_t(pl_v[2][off + cb]) >> sh) & 1u) << 1;
          if (bits >= 4) ch |= ((uint32_t(pl_v[3][off + cb]) >> sh) & 1u) << 2;
          if (bits >= 5) ch |= ((uint32_t(pl_v[4][off + cb]) >> sh) & 1u) << 3;
          return static_cast<uint16_t>((win << (bits - 1)) | ch);
        };

        const float du_scale = DELTA_U_MAX / INT16_SCALE;
        uint32_t changed_rows = 0, bad_rows = 0;
        uint64_t host_flips = 0;
        for (int row = 0; row < EXPERT_GU_OUT; ++row) {
          bool plane_changed = (st_post[row] != st_pre[row]);
          for (int p = 0; p < bits && !plane_changed; ++p) {
            if (std::memcmp(&pl_post[p][size_t(row) * col_b], &pl_pre[p][size_t(row) * col_b], col_b) != 0) plane_changed = true;
          }
          bool du_changed = (std::memcmp(&du_post[size_t(row) * HIDDEN_SIZE], &du_pre[size_t(row) * HIDDEN_SIZE], HIDDEN_SIZE * 2) != 0);
          if (!plane_changed && !du_changed) continue;
          if (!plane_changed && du_changed) { ++bad_rows; continue; } // rejected/0-flip row MUST NEVER mutate delta_u!
          ++changed_rows;
          // Recompute exact row Fisher mean & weighted MSE on CPU
          double fw_sum = 0.0;
          const size_t eoff = size_t(row) * HIDDEN_SIZE;
          const size_t boff = size_t(row) * (HIDDEN_SIZE >> TRELLIS_OPT_SHIFT);
          for (int c = 0; c < HIDDEN_SIZE; ++c) {
            fw_sum += (double(vq_h[eoff + c]) / 255.0) * double(vsc_h[boff + (c >> TRELLIS_OPT_SHIFT)]);
          }
          float fw_inv = 1.0f / std::max(float(fw_sum / double(HIDDEN_SIZE)), 1.0e-12f);
          double eo = 0.0, en = 0.0;
          uint32_t rflips = 0;
          bool pull_ok = true;
          for (int c = 0; c < HIDDEN_SIZE; ++c) {
            uint16_t oz = unpack_col(st_pre, pl_pre, row, c);
            uint16_t nz = unpack_col(st_post, pl_post, row, c);
            if (nz != oz) ++rflips;
            float uo = tbl_h[oz], un = tbl_h[nz];
            float ut = uo + float(du_pre[eoff + c]) * du_scale;
            float raw_fw = (float(vq_h[eoff + c]) / 255.0f) * vsc_h[boff + (c >> TRELLIS_OPT_SHIFT)];
            float fw = std::min(std::max(raw_fw * fw_inv, 0.1f), 10.0f);
            float do_ = ut - uo, dn_ = ut - un;
            eo += double(fw * do_ * do_);
            en += double(fw * dn_ * dn_);
            float exp_du = std::min(std::max(0.85f * (ut - un), -DELTA_U_MAX), DELTA_U_MAX);
            int16_t exp_q = static_cast<int16_t>(std::rintf(exp_du * (INT16_SCALE / DELTA_U_MAX)));
            if (std::abs(int(du_post[eoff + c]) - int(exp_q)) > 1) pull_ok = false;
          }
          host_flips += rflips;
          if (rflips == 0 || !(en < eo) || !pull_ok) ++bad_rows;
        }
        bool ok = (stats[1] > 0) && (bad_rows == 0) && (changed_rows == stats[2]) && (host_flips == stats[3]) &&
                  (!require_flips || (stats[2] > 0 && stats[3] > 0));
        std::printf("  [PARITY] Trellis.b%d.%-14s cert=%u dp=%u acc=%u flips=%u bad=%u  [%s]\n",
                    bits, tag, stats[0], stats[1], stats[2], stats[3], bad_rows, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
      };
      verify_viterbi_case("viterbi_tinydu", 2, false);
      if (bits == 4) verify_viterbi_case("viterbi_moddu", 3000, true);
    }
  }

  // 6. Real Inkling-2-Mini Native Teacher MoE (L0 NVFP4 & L20 MXFP8, E=0..63)
  if (model_dir.empty() || !std::filesystem::exists(model_dir + "/model-00001-of-00001.safetensors")) {
    std::fprintf(stderr, "  [PARITY] Teacher.MoE    [FAIL: --model-dir missing or unreadable]\n");
    ++failures;
  } else {
    st::SafeTensorsFile mf(model_dir + "/model-00001-of-00001.safetensors");
    const int T = 128;
    __nv_bfloat16 *mx_d = upload_st<__nv_bfloat16>(oa, of, "moe.x", stream);
    __nv_bfloat16 *my_d = oa.alloc<__nv_bfloat16>(size_t(T) * HIDDEN_SIZE, "o_moe_y");
    // Reusable scratch for real-model teacher unpack_bf16 & unpack_fp8 parity checks (~1.5 GiB inside 8 GiB oa)
    __nv_bfloat16 *unp_w13_bf = oa.alloc<__nv_bfloat16>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, "o_unp_w13_bf");
    __nv_bfloat16 *unp_w2_bf  = oa.alloc<__nv_bfloat16>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER, "o_unp_w2_bf");
    __nv_fp8_e4m3 *unp_w13_f8 = oa.alloc<__nv_fp8_e4m3>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, "o_unp_w13_f8");
    __nv_fp8_e4m3 *unp_w2_f8  = oa.alloc<__nv_fp8_e4m3>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER, "o_unp_w2_f8");
    float *unp_s13 = oa.alloc<float>(LOCAL_EXPERTS, "o_unp_s13");
    float *unp_s2  = oa.alloc<float>(LOCAL_EXPERTS, "o_unp_s2");

    struct Case { const char *tag; int li; bool is_nv4; };
    for (Case c : {Case{"nv4", 0, true}, Case{"mx8", 20, false}}) {
      std::string pfx = "model.llm.layers." + std::to_string(c.li) + ".mlp.";
      // Gate weight is native BF16 in Inkling-2-Mini checkpoint -> upload directly!
      __nv_bfloat16 *gw_d = upload_st<__nv_bfloat16>(oa, mf, pfx + "gate.weight", stream);
      float *gb_d = upload_st<float>(oa, mf, pfx + "gate.bias", stream);

      // Load E=0..63 raw codes & scales, de-interleave W13 [g0,u0,...] -> [g0..g1151, u0..u1151], swizzle scales!
      const int row_bytes_w13 = c.is_nv4 ? (HIDDEN_SIZE / 2) : HIDDEN_SIZE;
      const int blk_w13 = c.is_nv4 ? (HIDDEN_SIZE / NVFP4_BLOCK) : (HIDDEN_SIZE / MXFP8_BLOCK);
      const int row_bytes_w2 = c.is_nv4 ? (EXPERT_INTER / 2) : EXPERT_INTER;
      const int blk_w2 = c.is_nv4 ? (EXPERT_INTER / NVFP4_BLOCK) : (EXPERT_INTER / MXFP8_BLOCK);

      std::vector<uint8_t> w13_c_h(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * row_bytes_w13);
      std::vector<uint8_t> w13_s_h(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * blk_w13);
      const uint8_t *raw_c = static_cast<const uint8_t *>(mf.raw_ptr(pfx + "experts.w13_weight"));
      const uint8_t *raw_s = static_cast<const uint8_t *>(mf.raw_ptr(pfx + "experts.w13_weight_scale"));
      for (int e = 0; e < LOCAL_EXPERTS; ++e) {
        for (int i = 0; i < EXPERT_INTER; ++i) {
          size_t src_g = (size_t(e) * EXPERT_GU_OUT + 2 * i);
          size_t src_u = src_g + 1;
          size_t dst_g = (size_t(e) * EXPERT_GU_OUT + i);
          size_t dst_u = (size_t(e) * EXPERT_GU_OUT + EXPERT_INTER + i);
          std::memcpy(w13_c_h.data() + dst_g * row_bytes_w13, raw_c + src_g * row_bytes_w13, row_bytes_w13);
          std::memcpy(w13_c_h.data() + dst_u * row_bytes_w13, raw_c + src_u * row_bytes_w13, row_bytes_w13);
          std::memcpy(w13_s_h.data() + dst_g * blk_w13, raw_s + src_g * blk_w13, blk_w13);
          std::memcpy(w13_s_h.data() + dst_u * blk_w13, raw_s + src_u * blk_w13, blk_w13);
        }
      }

      TeacherExpertBankDev tb{};
      tb.is_nvfp4 = c.is_nv4;
      tb.w13_codes = oa.alloc<uint8_t>(w13_c_h.size(), "o_tw13c");
      uint8_t *raw_s13_d = oa.alloc<uint8_t>(w13_s_h.size(), "o_ts13r");
      tb.w13_scales = oa.alloc<uint8_t>(size_t(LOCAL_EXPERTS) * align_up(EXPERT_GU_OUT, 128) * align_up(blk_w13, 4), "o_ts13");
      CUDA_CHECK(cudaMemcpyAsync(tb.w13_codes, w13_c_h.data(), w13_c_h.size(), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(raw_s13_d, w13_s_h.data(), w13_s_h.size(), cudaMemcpyHostToDevice, stream));
      swizzle_teacher_weight_scales_sm100(raw_s13_d, tb.w13_scales, LOCAL_EXPERTS, EXPERT_GU_OUT, HIDDEN_SIZE, c.is_nv4, stream);

      size_t w2_c_bytes = size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * row_bytes_w2;
      size_t w2_s_bytes = size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * blk_w2;
      tb.w2_codes = oa.alloc<uint8_t>(w2_c_bytes, "o_tw2c");
      uint8_t *raw_s2_d = oa.alloc<uint8_t>(w2_s_bytes, "o_ts2r");
      tb.w2_scales = oa.alloc<uint8_t>(size_t(LOCAL_EXPERTS) * align_up(HIDDEN_SIZE, 128) * align_up(blk_w2, 4), "o_ts2");
      CUDA_CHECK(cudaMemcpyAsync(tb.w2_codes, mf.raw_ptr(pfx + "experts.w2_weight"), w2_c_bytes, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(raw_s2_d, mf.raw_ptr(pfx + "experts.w2_weight_scale"), w2_s_bytes, cudaMemcpyHostToDevice, stream));
      swizzle_teacher_weight_scales_sm100(raw_s2_d, tb.w2_scales, LOCAL_EXPERTS, HIDDEN_SIZE, EXPERT_INTER, c.is_nv4, stream);

      if (c.is_nv4) {
        std::vector<float> f13(LOCAL_EXPERTS), f2(LOCAL_EXPERTS);
        const float *a13 = mf.ptr<float>(pfx + "experts.w13_weight_amax");
        const float *d13 = mf.ptr<float>(pfx + "experts.w13_weight_outer_scale_denominator");
        const float *a2  = mf.ptr<float>(pfx + "experts.w2_weight_amax");
        const float *d2  = mf.ptr<float>(pfx + "experts.w2_weight_outer_scale_denominator");
        const size_t d13_len = mf.info(pfx + "experts.w13_weight_outer_scale_denominator").nbytes / sizeof(float);
        const size_t d2_len  = mf.info(pfx + "experts.w2_weight_outer_scale_denominator").nbytes / sizeof(float);
        for (int e = 0; e < LOCAL_EXPERTS; ++e) {
          f13[e] = a13[e] / d13[(d13_len == 1) ? 0 : e];
          f2[e]  = a2[e]  / d2[(d2_len  == 1) ? 0 : e];
        }
        tb.w13_factor = oa.alloc<float>(LOCAL_EXPERTS, "o_tf13");
        tb.w2_factor  = oa.alloc<float>(LOCAL_EXPERTS, "o_tf2");
        CUDA_CHECK(cudaMemcpyAsync(tb.w13_factor, f13.data(), LOCAL_EXPERTS * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(tb.w2_factor,  f2.data(),  LOCAL_EXPERTS * 4, cudaMemcpyHostToDevice, stream));
      }

      route_moe_ep_sm100(mx_d, gw_d, gb_d, T, 0, LOCAL_EXPERTS, mws, stream);
      teacher_moe_native_forward_sm100(mx_d, tb, T, mws, my_d, stream);

      std::string op = std::string("moe.") + c.tag + ".";
      {
        const size_t n_idx = size_t(T) * TOP_K;
        std::vector<int32_t> got_idx(n_idx);
        CUDA_CHECK(cudaMemcpyAsync(got_idx.data(), mws.topk_idx, n_idx * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int32_t *ref_idx = of.ptr<int32_t>(op + "chosen");
        size_t idx_mm = 0;
        for (size_t i = 0; i < n_idx; ++i) if (got_idx[i] != ref_idx[i]) ++idx_mm;
        std::printf("  [PARITY] %-34s exact_idx_mismatch=%zu/%zu  [%s]\n",
                    (op + "chosen").c_str(), idx_mm, n_idx, idx_mm == 0 ? "PASS" : "FAIL");
        if (idx_mm != 0) ++failures;
      }
      failures += report_parity((op + "rw").c_str(), compare_f32_dev(mws.topk_weights, of.ptr<float>(op + "rw"), size_t(T) * TOP_K, stream), 1e-4, 0.999999);
      failures += report_parity((op + "y").c_str(), compare_bf16_dev(my_d, of.ptr<uint16_t>(op + "y_ref"), size_t(T) * HIDDEN_SIZE, stream), 2.5e-2, 0.9995);

      // Isolated direct verification of hardware unpack_teacher_experts_{bf16,fp8} on Expert 0 vs exact CPU decode!
      auto decode_e4m3_cpu = [](uint8_t b) -> float {
        int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
        float v = (e == 0) ? (float(m) * (1.0f / 512.0f)) : ((1.0f + float(m) * 0.125f) * std::ldexp(1.0f, e - 7));
        return s ? -v : v;
      };
      auto decode_ue8m0_cpu = [](uint8_t b) -> float {
        return (b == 0) ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, int(b) - 127);
      };
      static constexpr float kE2M1Cpu[16] = {
          0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
          -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
      const size_t e0_n = size_t(EXPERT_GU_OUT) * HIDDEN_SIZE;
      std::vector<uint16_t> e0_bf_ref(e0_n);
      std::vector<float> e0_f32_ref(e0_n);
      float f13_0 = 1.0f;
      if (c.is_nv4) {
        const float *a13 = mf.ptr<float>(pfx + "experts.w13_weight_amax");
        const float *d13 = mf.ptr<float>(pfx + "experts.w13_weight_outer_scale_denominator");
        f13_0 = a13[0] / d13[0];
      }
      for (int r = 0; r < EXPERT_GU_OUT; ++r) {
        for (int k = 0; k < HIDDEN_SIZE; ++k) {
          float val = 0.0f;
          if (c.is_nv4) {
            uint8_t b = w13_c_h[size_t(r) * (HIDDEN_SIZE / 2) + (k >> 1)];
            int nib = (k & 1) ? (b >> 4) : (b & 0xF);
            float sc = decode_e4m3_cpu(w13_s_h[size_t(r) * (HIDDEN_SIZE / 16) + (k >> 4)]) * f13_0;
            val = kE2M1Cpu[nib] * sc;
          } else {
            uint8_t b = w13_c_h[size_t(r) * HIDDEN_SIZE + k];
            float sc = decode_ue8m0_cpu(w13_s_h[size_t(r) * (HIDDEN_SIZE / 32) + (k >> 5)]);
            val = decode_e4m3_cpu(b) * sc;
          }
          e0_f32_ref[size_t(r) * HIDDEN_SIZE + k] = val;
          e0_bf_ref[size_t(r) * HIDDEN_SIZE + k] = f32_to_bf16_rne(val);
        }
      }
      tb.w13_fp8_sc = unp_s13;
      tb.w2_fp8_sc  = unp_s2;
      unpack_teacher_experts_bf16_sm100(tb, unp_w13_bf, unp_w2_bf, stream);
      failures += report_parity((op + "unpack_w13_bf16").c_str(), compare_bf16_dev(unp_w13_bf, e0_bf_ref.data(), e0_n, stream), 5e-4, 0.999999);

      compute_teacher_fp8_scales_sm100(tb, unp_s13, unp_s2, stream);
      unpack_teacher_experts_fp8_sm100(tb, unp_w13_f8, unp_w2_f8, stream);
      {
        std::vector<uint8_t> got_f8(e0_n);
        float sc0 = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(got_f8.data(), unp_w13_f8, e0_n, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&sc0, unp_s13, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double sq_err = 0.0, sq_ref = 0.0, dot = 0.0, sq_got = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < e0_n; ++i) {
          double g = double(decode_e4m3_cpu(got_f8[i])) * double(sc0);
          double r = double(e0_f32_ref[i]);
          double d = g - r;
          sq_err += d * d; sq_ref += r * r; sq_got += g * g; dot += g * r;
          if (std::abs(d) > max_abs) max_abs = std::abs(d);
        }
        ParityStats ps{max_abs, std::sqrt(sq_err / std::max(sq_ref, 1e-30)), dot / std::sqrt(std::max(sq_got * sq_ref, 1e-30)), 0};
        failures += report_parity((op + "unpack_w13_fp8").c_str(), ps, 3.5e-2, 0.9994);
      }

      // End-to-end unpacked FP8 teacher MoE vs exact unpacked BF16 teacher MoE (eliminates native input rounding!)
      student_moe_bf16_eval_forward_sm100(mx_d, unp_w13_bf, unp_w2_bf, T, mws, &fws.lt_handle, fws.lt_ws, fws.lt_ws_bytes, my_d, stream);
      std::vector<uint16_t> y_bf16_h(size_t(T) * HIDDEN_SIZE);
      CUDA_CHECK(cudaMemcpyAsync(y_bf16_h.data(), my_d, y_bf16_h.size() * 2, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      StudentExpertBankDev t_fp8_bank{};
      t_fp8_bank.w13_f8 = unp_w13_f8; t_fp8_bank.w13_sc = unp_s13;
      t_fp8_bank.w2_f8  = unp_w2_f8;  t_fp8_bank.w2_sc  = unp_s2;
      student_moe_fp8_forward_sm100(mx_d, t_fp8_bank, T, mws, nullptr, my_d, stream);
      failures += report_parity((op + "unpack_fp8_vs_bf16").c_str(), compare_bf16_dev(my_d, y_bf16_h.data(), size_t(T) * HIDDEN_SIZE, stream), 7.5e-2, 0.9970);
    }
  }

  // 7. Exact Online 2-Pass FKL+RKL (beta_rkl=0.08) Parity Check vs FP64 CPU Reference
  {
    const int C = 4;
    const size_t n_log = size_t(C) * PADDED_VOCAB_SIZE;
    std::vector<uint16_t> hs_bf(n_log), ht_bf(n_log);
    std::vector<int32_t> h_lbl(C);
    std::vector<float> h_tw(C, 1.0f);
    for (int r = 0; r < C; ++r) {
      h_lbl[r] = 17 + r * 1009;
      for (int v = 0; v < PADDED_VOCAB_SIZE; ++v) {
        uint32_t h1 = uint32_t(r * 1000003u + v * 2654435761u);
        uint32_t h2 = h1 ^ 0x9e3779b9u;
        float fs = (float(int32_t(h1 >> 16) - 32768) / 32768.0f) * 6.0f + ((v == h_lbl[r]) ? 8.0f : 0.0f) + 2.5f * r;
        float ft = fs + (float(int32_t(h2 >> 16) - 32768) / 32768.0f) * 0.4f - 2.0f * r;
        hs_bf[size_t(r) * PADDED_VOCAB_SIZE + v] = f32_to_bf16_rne(fs);
        ht_bf[size_t(r) * PADDED_VOCAB_SIZE + v] = f32_to_bf16_rne(ft);
      }
    }
    const float beta_rkl = 0.08f;
    double ref_kl = 0.0;
    std::vector<uint16_t> ref_dl(n_log, 0);
    for (int r = 0; r < C; ++r) {
      std::vector<double> xs(UNPADDED_VOCAB_SIZE), xt(UNPADDED_VOCAB_SIZE), ths(UNPADDED_VOCAB_SIZE);
      double ms = -1e30, mt = -1e30;
      for (int v = 0; v < UNPADDED_VOCAB_SIZE; ++v) {
        double rs = double(bf16_to_f32(hs_bf[size_t(r) * PADDED_VOCAB_SIZE + v]));
        double rt = double(bf16_to_f32(ht_bf[size_t(r) * PADDED_VOCAB_SIZE + v]));
        ths[v] = std::tanh(rs / double(FINAL_LOGIT_SOFTCAP));
        xs[v] = double(FINAL_LOGIT_SOFTCAP) * ths[v];
        xt[v] = double(FINAL_LOGIT_SOFTCAP) * std::tanh(rt / double(FINAL_LOGIT_SOFTCAP));
        if (xs[v] > ms) ms = xs[v];
        if (xt[v] > mt) mt = xt[v];
      }
      double ss = 0.0, st = 0.0;
      for (int v = 0; v < UNPADDED_VOCAB_SIZE; ++v) { ss += std::exp(xs[v] - ms); st += std::exp(xt[v] - mt); }
      double ls = ms + std::log(ss), lt = mt + std::log(st);
      double fkl = 0.0, rkl = 0.0;
      for (int v = 0; v < UNPADDED_VOCAB_SIZE; ++v) {
        double lps = xs[v] - ls, lpt = xt[v] - lt;
        double ps = std::exp(lps), pt = std::exp(lpt);
        fkl += pt * (lpt - lps);
        rkl += ps * (lps - lpt);
      }
      ref_kl += (1.0 - beta_rkl) * fkl + beta_rkl * rkl;
      for (int v = 0; v < UNPADDED_VOCAB_SIZE; ++v) {
        double lps = xs[v] - ls, lpt = xt[v] - lt;
        double ps = std::exp(lps), pt = std::exp(lpt);
        double dkl = (1.0 - beta_rkl) * (ps - pt) + beta_rkl * ps * ((lps - lpt) - rkl);
        double draw = dkl * (1.0 - ths[v] * ths[v]);
        ref_dl[size_t(r) * PADDED_VOCAB_SIZE + v] = f32_to_bf16_rne(float(draw));
      }
    }
    __nv_bfloat16 *sl_d = oa.alloc<__nv_bfloat16>(n_log, "o_rkl_sl");
    __nv_bfloat16 *tl_d = oa.alloc<__nv_bfloat16>(n_log, "o_rkl_tl");
    int32_t *lb_d = oa.alloc<int32_t>(C, "o_rkl_lb");
    float *tw_d = oa.alloc<float>(C, "o_rkl_tw");
    float *acc_d = oa.alloc<float>(4, "o_rkl_acc");
    float *am_d = oa.alloc<float>(1, "o_rkl_am");
    CUDA_CHECK(cudaMemcpyAsync(sl_d, hs_bf.data(), n_log * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(tl_d, ht_bf.data(), n_log * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(lb_d, h_lbl.data(), C * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(tw_d, h_tw.data(),  C * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(acc_d, 0, 16, stream));
    CUDA_CHECK(cudaMemsetAsync(am_d,  0, 4, stream));
    distill_train_softcap_sm100(sl_d, tl_d, lb_d, tw_d, nullptr, C, beta_rkl, true, acc_d, am_d, stream);
    float h_acc[4] = {};
    CUDA_CHECK(cudaMemcpyAsync(h_acc, acc_d, 16, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double kl_err = std::fabs(double(h_acc[0]) - ref_kl) / std::max(1e-9, std::fabs(ref_kl));
    bool kl_ok = std::isfinite(h_acc[0]) && kl_err < 1e-3;
    std::printf("  [PARITY] %-34s got=%.6f ref=%.6f rel=%.2e  [%s]\n",
                "Distill.OnlineRKL(0.08).loss", h_acc[0], ref_kl, kl_err, kl_ok ? "PASS" : "FAIL");
    if (!kl_ok) ++failures;
    failures += report_parity("Distill.OnlineRKL(0.08).d_raw", compare_bf16_dev(sl_d, ref_dl.data(), n_log, stream), 1e-2, 0.9999);
  }

  std::printf("=== Oracle Parity Summary: %s (failures=%d) ===\n", failures == 0 ? "ALL PASSED" : "FAILED", failures);
  return failures;
}

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string oracle_path, model_dir, fit_dir;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--oracle") == 0) oracle_path = argv[++i];
    else if (std::strcmp(argv[i], "--model-dir") == 0) model_dir = argv[++i];
    else if (std::strcmp(argv[i], "--fit-dir") == 0) fit_dir = argv[++i];
  }
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("=== SM100 Engine Stage 1 Gate ===\n");
  std::printf("GPU: %s (SM %d.%d, %d SMs, %.2f GiB HBM3e)\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  // Single 48 GiB static arena for Stage 1 kernel gate (zero dynamic allocs!)
  DeviceArena arena;
  arena.init(0, size_t(48) * 1024 * 1024 * 1024ULL);
  uint32_t *bad_dev = arena.alloc<uint32_t>(1, "bad_cnt");

  constexpr int T_SHORT = P1_SEQ_LEN;        // 16384
  constexpr int T_ALL   = EP_SIZE * T_SHORT; // 32768 (16K/rank across EP=2)
  constexpr int T_TEACH = 4 * T_ALL;         // 131072 (4x16K=64K/rank across EP=2)

  // ---- 1. Fused Block Kernels & 200K Distill Head ------------------------------------------
  std::printf("\n--- [1] Fused Glue / Conv / Distill Head (T=%d) ---\n", T_SHORT);
  FusedBlocksWorkspace fws{};
  init_fused_blocks_workspace(arena, fws, T_SHORT);

  const int S_SRC = 9;
  __nv_bfloat16 *srcs[MAX_DEPTH_SOURCES] = {};
  __nv_bfloat16 *dsrcs[MAX_DEPTH_SOURCES] = {};
  for (int s = 0; s < S_SRC; ++s) {
    srcs[s]  = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * HIDDEN_SIZE, "dm_src");
    dsrcs[s] = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * HIDDEN_SIZE, "dm_dsrc");
    fill_bf16_kernel<<<256, 256, 0, stream>>>(srcs[s], size_t(T_SHORT) * HIDDEN_SIZE, 100 + s, 0.5f);
  }
  float *dm_q     = arena.alloc<float>(4 * HIDDEN_SIZE, "dm_q");
  float *dm_dq    = arena.alloc<float>(4 * HIDDEN_SIZE, "dm_dq");
  __nv_bfloat16 *dm_out  = arena.alloc<__nv_bfloat16>(size_t(4) * T_SHORT * HIDDEN_SIZE, "dm_out");
  __nv_bfloat16 *dm_dout = arena.alloc<__nv_bfloat16>(size_t(4) * T_SHORT * HIDDEN_SIZE, "dm_dout");
  float *dm_w     = arena.alloc<float>(size_t(T_SHORT) * 4 * MAX_DEPTH_SOURCES, "dm_w");
  float *dm_ir    = arena.alloc<float>(size_t(T_SHORT) * MAX_DEPTH_SOURCES, "dm_ir");
  fill_f32_kernel<<<64, 256, 0, stream>>>(dm_q, 4 * HIDDEN_SIZE, 200, 0.2f);
  fill_bf16_kernel<<<256, 256, 0, stream>>>(dm_dout, size_t(4) * T_SHORT * HIDDEN_SIZE, 201, 0.2f);

  float dm_fwd_ms = bench_ms([&]() {
    depth_mix_fwd_sm100(dm_q, srcs, S_SRC, 1, T_SHORT, dm_out, dm_w, dm_ir, stream);
  }, stream);
  float dm_bwd_ms = bench_ms([&]() {
    depth_mix_bwd_sm100(dm_q, srcs, dm_w, dm_ir, dm_dout, S_SRC, 1, T_SHORT, dm_dq, dsrcs, stream);
  }, stream);
  std::printf("  DepthMix(S=9,Q=1)     : fwd=%.3f ms  bwd=%.3f ms  nonfinite=%u\n",
              dm_fwd_ms, dm_bwd_ms, check_finite_bf16(dm_out, size_t(T_SHORT) * HIDDEN_SIZE, bad_dev, stream));
  float dm4_fwd_ms = bench_ms([&]() {
    depth_mix_fwd_sm100(dm_q, srcs, 4, 1, T_SHORT, dm_out, dm_w, dm_ir, stream);
  }, stream);
  float dm4_bwd_ms = bench_ms([&]() {
    depth_mix_bwd_sm100(dm_q, srcs, dm_w, dm_ir, dm_dout, 4, 1, T_SHORT, dm_dq, dsrcs, stream);
  }, stream);
  std::printf("  DepthMix(S=4,Q=1)     : fwd=%.3f ms  bwd=%.3f ms\n", dm4_fwd_ms, dm4_bwd_ms);
  float dm53_fwd_ms = bench_ms([&]() {
    depth_mix_fwd_sm100(dm_q, srcs, 5, 3, T_SHORT, dm_out, dm_w, dm_ir, stream);
  }, stream);
  float dm53_bwd_ms = bench_ms([&]() {
    depth_mix_bwd_sm100(dm_q, srcs, dm_w, dm_ir, dm_dout, 5, 3, T_SHORT, dm_dq, dsrcs, stream);
  }, stream);
  std::printf("  DepthMix(S=5,Q=3)     : fwd=%.3f ms  bwd=%.3f ms\n", dm53_fwd_ms, dm53_bwd_ms);
  // Dense QKVRSG (16384x8640x2304) & O_proj (16384x2304x3072) cuBLASLt autotuned timing:
  {
    __nv_bfloat16 *w_qkv = arena.alloc<__nv_bfloat16>(size_t(QKVRSG_DIM) * HIDDEN_SIZE, "bench_w_qkv");
    __nv_bfloat16 *y_qkv = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * QKVRSG_DIM, "bench_y_qkv");
    fill_bf16_kernel<<<128, 256, 0, stream>>>(w_qkv, size_t(QKVRSG_DIM) * HIDDEN_SIZE, 222, 0.02f);
    float qkv_fwd_ms = bench_ms([&]() {
      cublaslt_bf16_gemm(fws.lt_handle, fws.lt_ws, fws.lt_ws_bytes,
                         srcs[0], w_qkv, y_qkv, T_SHORT, QKVRSG_DIM, HIDDEN_SIZE, 1.0f, 0.0f, stream);
    }, stream);
    float qkv_bwd_ms = bench_ms([&]() {
      cublaslt_bf16_gemm_nn(fws.lt_handle, fws.lt_ws, fws.lt_ws_bytes,
                            y_qkv, w_qkv, dsrcs[0], T_SHORT, QKVRSG_DIM, HIDDEN_SIZE, 1.0f, 0.0f, stream);
    }, stream);
    float o_fwd_ms = bench_ms([&]() {
      cublaslt_bf16_gemm(fws.lt_handle, fws.lt_ws, fws.lt_ws_bytes,
                         y_qkv, w_qkv, dm_out, T_SHORT, HIDDEN_SIZE, Q_PROJ_DIM, 1.0f, 0.0f, stream);
    }, stream);
    std::printf("  Dense BF16(16K)       : QKV_fwd=%.3f ms  QKV_bwd=%.3f ms  O_fwd=%.3f ms\n",
                qkv_fwd_ms, qkv_bwd_ms, o_fwd_ms);
  }

  __nv_bfloat16 *mg_wd   = arena.alloc<__nv_bfloat16>(size_t(CTRL_GATE_RANK) * 2 * HIDDEN_SIZE, "mg_wd");
  __nv_bfloat16 *mg_wfg  = arena.alloc<__nv_bfloat16>(size_t(2 * HIDDEN_SIZE) * CTRL_GATE_RANK, "mg_wfg");
  float *mg_nw           = arena.alloc<float>(HIDDEN_SIZE, "mg_nw");
  __nv_bfloat16 *mg_lr   = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * CTRL_GATE_RANK, "mg_lr");
  float *mg_irx          = arena.alloc<float>(T_SHORT, "mg_irx");
  float *mg_irm          = arena.alloc<float>(T_SHORT, "mg_irm");
  float *mg_iry          = arena.alloc<float>(T_SHORT, "mg_iry");
  float *mg_dwd          = arena.alloc<float>(size_t(CTRL_GATE_RANK) * 2 * HIDDEN_SIZE, "mg_dwd");
  float *mg_dwfg         = arena.alloc<float>(size_t(2 * HIDDEN_SIZE) * CTRL_GATE_RANK, "mg_dwfg");
  fill_bf16_kernel<<<64, 256, 0, stream>>>(mg_wd, size_t(CTRL_GATE_RANK) * 2 * HIDDEN_SIZE, 300, 0.05f);
  fill_bf16_kernel<<<64, 256, 0, stream>>>(mg_wfg, size_t(2 * HIDDEN_SIZE) * CTRL_GATE_RANK, 301, 0.05f);
  fill_f32_kernel<<<16, 256, 0, stream>>>(mg_nw, HIDDEN_SIZE, 302, 1.0f);

  float mg_fwd_ms = bench_ms([&]() {
    message_gate_fwd_sm100(srcs[0], srcs[1], mg_wd, mg_wfg, mg_nw, T_SHORT,
                           dm_out, mg_lr, mg_irx, mg_irm, mg_iry, fws, stream);
  }, stream);
  float mg_bwd_ms = bench_ms([&]() {
    message_gate_bwd_sm100(srcs[0], srcs[1], mg_wd, mg_wfg, mg_nw, mg_lr, mg_irx, mg_irm, mg_iry,
                           dm_dout, T_SHORT, dsrcs[0], dsrcs[1], mg_dwd, mg_dwfg, fws, stream);
  }, stream);
  std::printf("  MessageGate+RMSNorm(4K): fwd=%.3f ms  bwd=%.3f ms  nonfinite=%u\n",
              mg_fwd_ms, mg_bwd_ms, check_finite_bf16(dm_out, size_t(T_SHORT) * HIDDEN_SIZE, bad_dev, stream));
  for (int tile : {2048, 8192, 16384}) {
    float fms = bench_ms([&]() {
      message_gate_fwd_sm100(srcs[0], srcs[1], mg_wd, mg_wfg, mg_nw, T_SHORT,
                             dm_out, mg_lr, mg_irx, mg_irm, mg_iry, fws, stream, tile);
    }, stream);
    float bms = bench_ms([&]() {
      message_gate_bwd_sm100(srcs[0], srcs[1], mg_wd, mg_wfg, mg_nw, mg_lr, mg_irx, mg_irm, mg_iry,
                             dm_dout, T_SHORT, dsrcs[0], dsrcs[1], mg_dwd, mg_dwfg, fws, stream, tile);
    }, stream);
    std::printf("  MessageGate(tile=%5d): fwd=%.3f ms  bwd=%.3f ms\n", tile, fms, bms);
  }
  // Full-T=16384 dW_down row-16383 regression check (guards against grid-stride omission beyond row 591!):
  {
    CUDA_CHECK(cudaMemsetAsync(dsrcs[2], 0, size_t(T_SHORT) * HIDDEN_SIZE * 2, stream)); // zero dout except last row
    CUDA_CHECK(cudaMemcpyAsync(dsrcs[2] + size_t(T_SHORT - 1) * HIDDEN_SIZE,
                               dm_dout + size_t(T_SHORT - 1) * HIDDEN_SIZE,
                               size_t(HIDDEN_SIZE) * 2, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(fws.mg_lr_tmp, 0, size_t(MG_TILE) * 3 * CTRL_GATE_RANK * sizeof(__nv_bfloat16), stream));
    CUDA_CHECK(cudaMemsetAsync(mg_dwd, 0, size_t(CTRL_GATE_RANK) * 2 * HIDDEN_SIZE * 4, stream));
    CUDA_CHECK(cudaMemsetAsync(mg_dwfg, 0, size_t(2 * HIDDEN_SIZE) * CTRL_GATE_RANK * 4, stream));
    message_gate_bwd_sm100(srcs[0], srcs[1], mg_wd, mg_wfg, mg_nw, mg_lr, mg_irx, mg_irm, mg_iry,
                           dsrcs[2], T_SHORT, dsrcs[0], dsrcs[1], mg_dwd, mg_dwfg, fws, stream);
    std::vector<float> h_dwd(size_t(CTRL_GATE_RANK) * 2 * HIDDEN_SIZE);
    CUDA_CHECK(cudaMemcpyAsync(h_dwd.data(), mg_dwd, h_dwd.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double sq_x = 0.0, sq_m = 0.0;
    for (int r = 0; r < CTRL_GATE_RANK; ++r) {
      for (int c = 0; c < HIDDEN_SIZE; ++c) {
        double vx = h_dwd[size_t(r) * 2 * HIDDEN_SIZE + c];
        double vm = h_dwd[size_t(r) * 2 * HIDDEN_SIZE + HIDDEN_SIZE + c];
        sq_x += vx * vx; sq_m += vm * vm;
      }
    }
    bool ok = (sq_x > 1e-6 && sq_m > 1e-6 && std::isfinite(sq_x) && std::isfinite(sq_m));
    std::printf("  [%s] MessageGate T=16384 tail-row dW_down : ||dx||=%.4e ||dm||=%.4e\n",
                ok ? "PASS" : "FAIL", std::sqrt(sq_x), std::sqrt(sq_m));
    if (!ok) return 1;
  }

  // Short conv (4-tap doc-isolated)
  float *sc_w  = arena.alloc<float>(HIDDEN_SIZE * 4, "sc_w");
  float *sc_dw = arena.alloc<float>(HIDDEN_SIZE * 4, "sc_dw");
  int32_t *pos_dev = arena.alloc<int32_t>(T_SHORT, "pos_dev");
  std::vector<int32_t> pos_host(T_SHORT);
  for (int i = 0; i < T_SHORT; ++i) pos_host[i] = i % 4096;
  CUDA_CHECK(cudaMemcpyAsync(pos_dev, pos_host.data(), size_t(T_SHORT) * 4, cudaMemcpyHostToDevice, stream));
  fill_f32_kernel<<<16, 256, 0, stream>>>(sc_w, HIDDEN_SIZE * 4, 400, 0.2f);

  float sc_fwd_ms = bench_ms([&]() {
    short_conv_fwd_sm100(srcs[0], sc_w, pos_dev, srcs[1], T_SHORT, HIDDEN_SIZE, dm_out, stream);
  }, stream);
  float sc_bwd_ms = bench_ms([&]() {
    short_conv_bwd_sm100(srcs[0], sc_w, pos_dev, dm_dout, T_SHORT, HIDDEN_SIZE, dsrcs[0], sc_dw, stream);
  }, stream);
  std::printf("  ShortConv+Resid(H=2304): fwd=%.3f ms  bwd=%.3f ms\n", sc_fwd_ms, sc_bwd_ms);

  // DynamicConv (global layers {5, 11, 17, 23}, 8 KV heads x 128 dims, 4 taps)
  __nv_bfloat16 *dc_x    = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * KV_PROJ_DIM, "dc_x");
  __nv_bfloat16 *dc_dw   = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * KV_HEADS * 4, "dc_dw");
  __nv_bfloat16 *dc_out  = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * KV_PROJ_DIM, "dc_out");
  __nv_bfloat16 *dc_dx   = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * KV_PROJ_DIM, "dc_dx");
  __nv_bfloat16 *dc_ddw  = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * KV_HEADS * 4, "dc_ddw");
  float *dc_sw           = arena.alloc<float>(KV_PROJ_DIM * 4, "dc_sw");
  float *dc_dsw          = arena.alloc<float>(KV_PROJ_DIM * 4, "dc_dsw");
  fill_bf16_kernel<<<128, 256, 0, stream>>>(dc_x, size_t(T_SHORT) * KV_PROJ_DIM, 410, 0.3f);
  fill_bf16_kernel<<<32,  256, 0, stream>>>(dc_dw, size_t(T_SHORT) * KV_HEADS * 4, 411, 0.1f);
  fill_f32_kernel<<<16,   256, 0, stream>>>(dc_sw, KV_PROJ_DIM * 4, 412, 0.1f);

  float dc_fwd_ms = bench_ms([&]() {
    dynamic_conv_fwd_sm100(dc_x, dc_dw, dc_sw, pos_dev, T_SHORT, dc_out, stream);
  }, stream);
  float dc_bwd_ms = bench_ms([&]() {
    dynamic_conv_bwd_sm100(dc_x, dc_dw, dc_sw, pos_dev, dc_out, T_SHORT, dc_dx, dc_ddw, dc_dsw, stream);
  }, stream);
  std::printf("  DynamicConv(KV=1024)  : fwd=%.3f ms  bwd=%.3f ms  nonfinite=%u\n",
              dc_fwd_ms, dc_bwd_ms, check_finite_bf16(dc_dx, size_t(T_SHORT) * KV_PROJ_DIM, bad_dev, stream));

  // TurboQuant KV STE (K4/V3, 128-wide warp RHT)
  float *tq_signs = arena.alloc<float>(HEAD_DIM, "tq_signs");
  std::vector<float> signs_h(HEAD_DIM);
  for (int i = 0; i < HEAD_DIM; ++i) signs_h[i] = (i & 1) ? -1.0f : 1.0f;
  CUDA_CHECK(cudaMemcpyAsync(tq_signs, signs_h.data(), HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));
  float tq_k4_ms = bench_ms([&]() {
    turboquant_kv_ste_fwd_sm100(dc_out, tq_signs, pos_dev, T_SHORT, 4, 8, stream);
  }, stream);
  float tq_v3_ms = bench_ms([&]() {
    turboquant_kv_ste_fwd_sm100(dc_out, tq_signs, pos_dev, T_SHORT, 3, 8, stream);
  }, stream);
  std::printf("  TurboQuant KV STE     : K4=%.3f ms  V3=%.3f ms  nonfinite=%u\n",
              tq_k4_ms, tq_v3_ms, check_finite_bf16(dc_out, size_t(T_SHORT) * KV_PROJ_DIM, bad_dev, stream));

  // 200K Distill Head (T=16384 in 4 chunks of 4096)
  __nv_fp8_e4m3 *u_f8  = arena.alloc<__nv_fp8_e4m3>(size_t(PADDED_VOCAB_SIZE) * HIDDEN_SIZE, "s_unembed_f8");
  __nv_fp8_e4m3 *ut_f8 = arena.alloc<__nv_fp8_e4m3>(size_t(HIDDEN_SIZE) * PADDED_VOCAB_SIZE, "s_unembed_t_f8");
  fill_u8_kernel<<<256, 256, 0, stream>>>(reinterpret_cast<uint8_t *>(u_f8), size_t(PADDED_VOCAB_SIZE) * HIDDEN_SIZE, 500, 0x3Fu);
  fill_u8_kernel<<<256, 256, 0, stream>>>(reinterpret_cast<uint8_t *>(ut_f8), size_t(HIDDEN_SIZE) * PADDED_VOCAB_SIZE, 501, 0x3Fu);
  int32_t *lbl_dev = arena.alloc<int32_t>(T_SHORT, "lbl_dev");
  std::vector<int32_t> lbl_host(T_SHORT, 42);
  CUDA_CHECK(cudaMemcpyAsync(lbl_dev, lbl_host.data(), size_t(T_SHORT) * 4, cudaMemcpyHostToDevice, stream));

  uint32_t bench_nf = 0;
  float kd_ms = bench_ms([&]() {
    distill_head_train_sm100(srcs[0], srcs[1], u_f8, ut_f8, 1.0f / 448.0f, u_f8, 1.0f / 448.0f,
                             lbl_dev, nullptr, nullptr, T_SHORT, 0.08f, 1.0f / float(T_SHORT),
                             true, false, dsrcs[0], fws, stream);
  }, stream, 2, 5);
  uint32_t kd_nf = check_finite_bf16(dsrcs[0], size_t(T_SHORT) * HIDDEN_SIZE, bad_dev, stream);
  bench_nf += kd_nf;
  std::printf("  DistillHead 200K(16K) : train(rkl=0.08)=%.3f ms (x16 = %.2f s/step) nonfinite=%u\n",
              kd_ms, kd_ms * 16.0f / 1000.0f, kd_nf);

  // ---- 2. SM100a Relative-Bias + Sink FMHA (Sliding W=1024 & Global W=0, 4x4K docs) --------
  std::printf("\n--- [2] SM100a Relative-Bias + Sink FMHA (T=%d, 4x4K docs) ---\n", T_SHORT);
  AttnWorkspace aws{};
  init_attn_workspace(arena, aws, T_SHORT, /*b_band_max_tokens=*/0, fws.lt_handle, fws.lt_ws, fws.lt_ws_bytes);

  __nv_bfloat16 *q    = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * Q_PROJ_DIM, "q");
  __nv_bfloat16 *k    = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * KV_PROJ_DIM, "k");
  __nv_bfloat16 *v    = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * KV_PROJ_DIM, "v");
  __nv_bfloat16 *rel  = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * REL_PROJ_DIM, "rel");
  __nv_bfloat16 *rp   = arena.alloc<__nv_bfloat16>(size_t(REL_DIM) * REL_EXTENT, "rp");
  __nv_bfloat16 *sink = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * QUERY_HEADS, "sink");
  __nv_bfloat16 *aout = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * Q_PROJ_DIM, "aout");
  __nv_bfloat16 *ado  = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * Q_PROJ_DIM, "ado");
  float *lse          = arena.alloc<float>(size_t(T_SHORT) * QUERY_HEADS, "lse");
  __nv_bfloat16 *dq   = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * Q_PROJ_DIM, "dq");
  __nv_bfloat16 *dk   = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * KV_PROJ_DIM, "dk");
  __nv_bfloat16 *dv   = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * KV_PROJ_DIM, "dv");
  __nv_bfloat16 *drel = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * REL_PROJ_DIM, "drel");
  __nv_bfloat16 *dsnk = arena.alloc<__nv_bfloat16>(size_t(T_SHORT) * QUERY_HEADS, "dsnk");
  int32_t *cu_seq     = arena.alloc<int32_t>(5, "cu_seq");
  int32_t cu_host[5]  = {0, 4096, 8192, 12288, 16384};
  CUDA_CHECK(cudaMemcpyAsync(cu_seq, cu_host, sizeof(cu_host), cudaMemcpyHostToDevice, stream));
  fill_bf16_kernel<<<256, 256, 0, stream>>>(q, size_t(T_SHORT) * Q_PROJ_DIM, 600, 0.25f);
  fill_bf16_kernel<<<256, 256, 0, stream>>>(k, size_t(T_SHORT) * KV_PROJ_DIM, 601, 0.25f);
  fill_bf16_kernel<<<256, 256, 0, stream>>>(v, size_t(T_SHORT) * KV_PROJ_DIM, 602, 0.25f);
  fill_bf16_kernel<<<64,  256, 0, stream>>>(rel, size_t(T_SHORT) * REL_PROJ_DIM, 603, 0.25f);
  fill_bf16_kernel<<<16,  256, 0, stream>>>(rp, size_t(REL_DIM) * REL_EXTENT, 604, 0.25f);
  fill_bf16_kernel<<<32,  256, 0, stream>>>(sink, size_t(T_SHORT) * QUERY_HEADS, 605, 0.5f);
  fill_bf16_kernel<<<256, 256, 0, stream>>>(ado, size_t(T_SHORT) * Q_PROJ_DIM, 606, 0.25f);

  float sl_fwd = bench_ms([&]() {
    rel_fmha_forward_sm100(q, k, v, rel, rp, sink, cu_seq, 4, T_SHORT, T_SHORT, 4096,
                           SLIDING_WINDOW, 0, aout, lse, aws, stream);
  }, stream);
  float sl_bwd = bench_ms([&]() {
    rel_fmha_backward_sm100(q, k, v, rel, rp, sink, aout, lse, ado, cu_seq, 4, T_SHORT, T_SHORT, 4096,
                            SLIDING_WINDOW, 0, dq, dk, dv, drel, dsnk, aws, stream);
  }, stream);
  uint32_t sl_nf = check_finite_bf16(aout, size_t(T_SHORT) * Q_PROJ_DIM, bad_dev, stream)
                 + check_finite_bf16(dq, size_t(T_SHORT) * Q_PROJ_DIM, bad_dev, stream)
                 + check_finite_bf16(dk, size_t(T_SHORT) * KV_PROJ_DIM, bad_dev, stream)
                 + check_finite_bf16(dv, size_t(T_SHORT) * KV_PROJ_DIM, bad_dev, stream)
                 + check_finite_bf16(drel, size_t(T_SHORT) * REL_PROJ_DIM, bad_dev, stream);
  bench_nf += sl_nf;
  std::printf("  Sliding(W=1024)       : fwd=%.3f ms  bwd_fused=%.3f ms  T+S+B=%.3f ms (40v*16=%.2fs) nf=%u\n",
              sl_fwd, sl_bwd, 2.0f * sl_fwd + sl_bwd, (2.0f * sl_fwd + sl_bwd) * 640.0f / 1000.0f, sl_nf);

  float gl_fwd = bench_ms([&]() {
    rel_fmha_forward_sm100(q, k, v, rel, rp, sink, cu_seq, 4, T_SHORT, T_SHORT, 4096,
                           0, 0, aout, lse, aws, stream);
  }, stream);
  float gl_bwd = bench_ms([&]() {
    rel_fmha_backward_sm100(q, k, v, rel, rp, sink, aout, lse, ado, cu_seq, 4, T_SHORT, T_SHORT, 4096,
                            0, 0, dq, dk, dv, drel, dsnk, aws, stream);
  }, stream);
  uint32_t gl_nf = check_finite_bf16(aout, size_t(T_SHORT) * Q_PROJ_DIM, bad_dev, stream)
                 + check_finite_bf16(dq, size_t(T_SHORT) * Q_PROJ_DIM, bad_dev, stream)
                 + check_finite_bf16(dk, size_t(T_SHORT) * KV_PROJ_DIM, bad_dev, stream)
                 + check_finite_bf16(dv, size_t(T_SHORT) * KV_PROJ_DIM, bad_dev, stream)
                 + check_finite_bf16(drel, size_t(T_SHORT) * REL_PROJ_DIM, bad_dev, stream);
  bench_nf += gl_nf;
  std::printf("  Global (W=0, 4x4K)    : fwd=%.3f ms  bwd_fused=%.3f ms  T+S+B=%.3f ms (8v*16=%.2fs)  nf=%u\n",
              gl_fwd, gl_bwd, 2.0f * gl_fwd + gl_bwd, (2.0f * gl_fwd + gl_bwd) * 128.0f / 1000.0f, gl_nf);

  // ---- 3. CUTLASS v4.9.0 2-SM MoE (Native NVFP4/MXFP8 Teacher & FP8 Student) ----------------
  std::printf("\n--- [3] CUTLASS 2-SM Grouped MoE (E=64 local, T_all=%d -> M~131K) ---\n", T_ALL);
  MoeWorkspace mws{};
  init_moe_workspace(arena, mws, T_ALL);

  __nv_bfloat16 *x_all  = arena.alloc<__nv_bfloat16>(size_t(T_ALL) * HIDDEN_SIZE, "x_all");
  __nv_bfloat16 *y_all  = arena.alloc<__nv_bfloat16>(size_t(T_ALL) * HIDDEN_SIZE, "y_all");
  __nv_bfloat16 *dy_all = arena.alloc<__nv_bfloat16>(size_t(T_ALL) * HIDDEN_SIZE, "dy_all");
  __nv_bfloat16 *dx_all = arena.alloc<__nv_bfloat16>(size_t(T_ALL) * HIDDEN_SIZE, "dx_all");
  __nv_bfloat16 *gw = arena.alloc<__nv_bfloat16>(size_t(NUM_EXPERTS) * HIDDEN_SIZE, "gate_w");
  float *gb = arena.alloc<float>(NUM_EXPERTS, "gate_b");
  fill_bf16_kernel<<<256, 256, 0, stream>>>(x_all, size_t(T_ALL) * HIDDEN_SIZE, 700, 0.4f);
  fill_bf16_kernel<<<256, 256, 0, stream>>>(dy_all, size_t(T_ALL) * HIDDEN_SIZE, 701, 0.2f);
  fill_bf16_kernel<<<64, 256, 0, stream>>>(gw, size_t(NUM_EXPERTS) * HIDDEN_SIZE, 702, 0.05f);
  fill_f32_kernel<<<4, 256, 0, stream>>>(gb, NUM_EXPERTS, 703, 0.01f);

  float route_ms = bench_ms([&]() {
    route_moe_ep_sm100(x_all, gw, gb, T_ALL, 0, LOCAL_EXPERTS, mws, stream);
  }, stream);
  std::printf("  Zero-Sync EP Router   : %.3f ms\n", route_ms);

  // Student FP8 2-SM MoE full visit (fwd + bwd + dW in-place)
  StudentExpertBankDev sbank{};
  sbank.w13_f8 = arena.alloc<__nv_fp8_e4m3>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, "s_w13_f8");
  sbank.w13_sc = arena.alloc<float>(LOCAL_EXPERTS, "s_w13_sc");
  sbank.w2_f8  = arena.alloc<__nv_fp8_e4m3>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER, "s_w2_f8");
  sbank.w2_sc  = arena.alloc<float>(LOCAL_EXPERTS, "s_w2_sc");
  sbank.dw13   = arena.alloc<__nv_bfloat16>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, "s_dw13");
  sbank.dw2    = arena.alloc<__nv_bfloat16>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER, "s_dw2");
  fill_u8_kernel<<<256, 256, 0, stream>>>(reinterpret_cast<uint8_t *>(sbank.w13_f8),
      size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, 800, 0x3Fu);
  fill_u8_kernel<<<256, 256, 0, stream>>>(reinterpret_cast<uint8_t *>(sbank.w2_f8),
      size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER, 801, 0x3Fu);
  fill_f32_kernel<<<4, 256, 0, stream>>>(sbank.w13_sc, LOCAL_EXPERTS, 802, 0.002f);
  fill_f32_kernel<<<4, 256, 0, stream>>>(sbank.w2_sc, LOCAL_EXPERTS, 803, 0.002f);

  StudentMoeSaved ssave{};
  ssave.gu_save_f8 = arena.alloc<__nv_fp8_e4m3>(size_t(T_ALL) * TOP_K * EXPERT_GU_OUT, "ssave_gu");
  ssave.gu_save_sc = arena.alloc<float>(size_t(T_ALL) * TOP_K, "ssave_sc");
  ssave.offs       = arena.alloc<int32_t>(LOCAL_EXPERTS + 1, "ssave_offs");
  ssave.perm       = arena.alloc<int32_t>(size_t(T_ALL) * TOP_K, "ssave_perm");
  ssave.inv_perm        = arena.alloc<int32_t>(size_t(T_ALL) * TOP_K, "ssave_inv");
  ssave.rw              = arena.alloc<float>(size_t(T_ALL) * TOP_K, "ssave_rw");
  ssave.act_expert_amax = arena.alloc<float>(LOCAL_EXPERTS, "ssave_act_ea");

  float smoe_fwd_only = bench_ms([&]() {
    student_moe_fp8_forward_sm100(x_all, sbank, T_ALL, mws, &ssave, y_all, stream);
  }, stream);
  float smoe_fwd = bench_ms([&]() {
    route_moe_ep_sm100(x_all, gw, gb, T_ALL, 0, LOCAL_EXPERTS, mws, stream);
    student_moe_fp8_forward_sm100(x_all, sbank, T_ALL, mws, &ssave, y_all, stream);
  }, stream);
  float smoe_bwd = bench_ms([&]() {
    student_moe_fp8_backward_sm100(dy_all, x_all, sbank, ssave, T_ALL, true, mws, dx_all, stream);
  }, stream);
  uint32_t smoe_nf = check_finite_bf16(y_all, size_t(T_ALL) * HIDDEN_SIZE, bad_dev, stream)
                   + check_finite_bf16(dx_all, size_t(T_ALL) * HIDDEN_SIZE, bad_dev, stream)
                   + check_finite_bf16(sbank.dw13, size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, bad_dev, stream)
                   + check_finite_bf16(sbank.dw2,  size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER, bad_dev, stream);
  bench_nf += smoe_nf;
  std::printf("  Student 2-SM FP8 MoE  : fwd=%.3f ms (moe=%.3f) bwd+dW=%.3f ms tot=%.3f ms (48v*16=%.2fs) nf=%u\n",
              smoe_fwd, smoe_fwd_only, smoe_bwd, smoe_fwd + smoe_bwd, (smoe_fwd + smoe_bwd) * 768.0f / 1000.0f, smoe_nf);

  // Native Teacher NVFP4 2-SM MoE (L0..L19)
  TeacherExpertBankDev tbank_nv4{};
  tbank_nv4.is_nvfp4   = true;
  tbank_nv4.w13_codes  = arena.alloc<uint8_t>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * (HIDDEN_SIZE / 2), "t_nv4_w13");
  tbank_nv4.w13_scales = arena.alloc<uint8_t>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * (HIDDEN_SIZE / NVFP4_BLOCK) * 2, "t_nv4_s13");
  tbank_nv4.w13_factor = arena.alloc<float>(LOCAL_EXPERTS, "t_nv4_f13");
  tbank_nv4.w2_codes   = arena.alloc<uint8_t>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * (EXPERT_INTER / 2), "t_nv4_w2");
  tbank_nv4.w2_scales  = arena.alloc<uint8_t>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * (EXPERT_INTER / NVFP4_BLOCK) * 2, "t_nv4_s2");
  tbank_nv4.w2_factor  = arena.alloc<float>(LOCAL_EXPERTS, "t_nv4_f2");
  tbank_nv4.w13_fp8_sc = arena.alloc<float>(LOCAL_EXPERTS, "t_nv4_f8s13");
  tbank_nv4.w2_fp8_sc  = arena.alloc<float>(LOCAL_EXPERTS, "t_nv4_f8s2");
  fill_u8_kernel<<<256, 256, 0, stream>>>(tbank_nv4.w13_codes, size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * (HIDDEN_SIZE / 2), 900, 0x77u);
  fill_u8_kernel<<<64,  256, 0, stream>>>(tbank_nv4.w13_scales, size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * (HIDDEN_SIZE / NVFP4_BLOCK), 901, 0x3Fu);
  fill_u8_kernel<<<256, 256, 0, stream>>>(tbank_nv4.w2_codes, size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * (EXPERT_INTER / 2), 902, 0x77u);
  fill_u8_kernel<<<64,  256, 0, stream>>>(tbank_nv4.w2_scales, size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * (EXPERT_INTER / NVFP4_BLOCK), 903, 0x3Fu);
  fill_f32_kernel<<<4,  256, 0, stream>>>(tbank_nv4.w13_factor, LOCAL_EXPERTS, 904, 0.001f);
  fill_f32_kernel<<<4,  256, 0, stream>>>(tbank_nv4.w2_factor, LOCAL_EXPERTS, 905, 0.001f);
  fill_f32_kernel<<<4,  256, 0, stream>>>(tbank_nv4.w13_fp8_sc, LOCAL_EXPERTS, 906, 0.002f);
  fill_f32_kernel<<<4,  256, 0, stream>>>(tbank_nv4.w2_fp8_sc,  LOCAL_EXPERTS, 907, 0.002f);

  float t_unpack_ms = bench_ms([&]() {
    unpack_teacher_experts_fp8_sm100(tbank_nv4, sbank.w13_f8, sbank.w2_f8, stream);
  }, stream);
  float tmoe_nv4_only = bench_ms([&]() {
    teacher_moe_native_forward_sm100(x_all, tbank_nv4, T_ALL, mws, y_all, stream);
  }, stream);
  float tmoe_nv4 = bench_ms([&]() {
    route_moe_ep_sm100(x_all, gw, gb, T_ALL, 0, LOCAL_EXPERTS, mws, stream);
    teacher_moe_native_forward_sm100(x_all, tbank_nv4, T_ALL, mws, y_all, stream);
  }, stream);
  std::printf("  Teacher 2-SM NVFP4    : %.3f ms (moe=%.3f, unpack_fp8=%.3f ms, 44v*16=%.2fs) nf=%u\n",
              tmoe_nv4, tmoe_nv4_only, t_unpack_ms, tmoe_nv4 * 704.0f / 1000.0f,
              check_finite_bf16(y_all, size_t(T_ALL) * HIDDEN_SIZE, bad_dev, stream));

  // Native Teacher MXFP8 2-SM MoE (L20..L23)
  TeacherExpertBankDev tbank_mx8{};
  tbank_mx8.is_nvfp4   = false;
  tbank_mx8.w13_codes  = arena.alloc<uint8_t>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, "t_mx8_w13");
  tbank_mx8.w13_scales = arena.alloc<uint8_t>(size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * (HIDDEN_SIZE / MXFP8_BLOCK) * 2, "t_mx8_s13");
  tbank_mx8.w2_codes   = arena.alloc<uint8_t>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER, "t_mx8_w2");
  tbank_mx8.w2_scales  = arena.alloc<uint8_t>(size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * (EXPERT_INTER / MXFP8_BLOCK) * 2, "t_mx8_s2");
  fill_u8_kernel<<<256, 256, 0, stream>>>(tbank_mx8.w13_codes, size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * HIDDEN_SIZE, 910, 0x3Fu);
  fill_u8_kernel<<<64,  256, 0, stream>>>(tbank_mx8.w13_scales, size_t(LOCAL_EXPERTS) * EXPERT_GU_OUT * (HIDDEN_SIZE / MXFP8_BLOCK), 911, 0x7Fu);
  fill_u8_kernel<<<256, 256, 0, stream>>>(tbank_mx8.w2_codes, size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * EXPERT_INTER, 912, 0x3Fu);
  fill_u8_kernel<<<64,  256, 0, stream>>>(tbank_mx8.w2_scales, size_t(LOCAL_EXPERTS) * HIDDEN_SIZE * (EXPERT_INTER / MXFP8_BLOCK), 913, 0x7Fu);

  float tmoe_mx8_only = bench_ms([&]() {
    teacher_moe_native_forward_sm100(x_all, tbank_mx8, T_ALL, mws, y_all, stream);
  }, stream);
  float tmoe_mx8 = bench_ms([&]() {
    route_moe_ep_sm100(x_all, gw, gb, T_ALL, 0, LOCAL_EXPERTS, mws, stream);
    teacher_moe_native_forward_sm100(x_all, tbank_mx8, T_ALL, mws, y_all, stream);
  }, stream);
  std::printf("  Teacher 2-SM MXFP8    : %.3f ms (moe=%.3f, 4v*16=%.2fs)  nf=%u\n",
              tmoe_mx8, tmoe_mx8_only, tmoe_mx8 * 64.0f / 1000.0f,
              check_finite_bf16(y_all, size_t(T_ALL) * HIDDEN_SIZE, bad_dev, stream));

  // ---- 4. Box-12 Trellis Decode (BF16 & Single-Pass FP8) + GPU int16 AdamW + Viterbi -------
  std::printf("\n--- [4] Box-12 Trellis Decode / GPU int16 AdamW / Viterbi Resnap (E=16, 4-bit) ---\n");
  constexpr int TB_E = 16;
  constexpr int TB_R = EXPERT_GU_OUT; // 2304
  constexpr int TB_C = HIDDEN_SIZE;   // 2304
  constexpr int TB_BITS = 4;
  constexpr int TB_ELEMS = TRELLIS_NUM_WINDOWS * (1 << (TB_BITS - 1));
  TrellisBucketDev tb{};
  tb.bits = TB_BITS;
  tb.num_experts = TB_E;
  tb.rows = TB_R;
  tb.cols = TB_C;
  int32_t *tb_slots = arena.alloc<int32_t>(TB_E, "tb_slots");
  std::vector<int32_t> slots_h(TB_E);
  for (int i = 0; i < TB_E; ++i) slots_h[i] = i;
  CUDA_CHECK(cudaMemcpyAsync(tb_slots, slots_h.data(), TB_E * 4, cudaMemcpyHostToDevice, stream));
  tb.local_slots = tb_slots;
  tb.start_state = arena.alloc<uint8_t>(size_t(TB_E) * TB_R, "tb_st");
  for (int p = 0; p < TB_BITS; ++p) {
    tb.planes[p] = arena.alloc<uint8_t>(size_t(TB_E) * TB_R * (TB_C >> 3), "tb_pl");
    fill_u8_kernel<<<128, 256, 0, stream>>>(tb.planes[p], size_t(TB_E) * TB_R * (TB_C >> 3), 950 + p, 0xFFu);
  }
  fill_u8_kernel<<<16, 256, 0, stream>>>(tb.start_state, size_t(TB_E) * TB_R, 949, 0xFFu);
  tb.scale = arena.alloc<float>(TB_E, "tb_sc");
  fill_f32_kernel<<<4, 256, 0, stream>>>(tb.scale, TB_E, 960, 0.03f);
  tb.table = arena.alloc<float>(TB_ELEMS, "tb_tbl");
  std::vector<float> tbl_h(TB_ELEMS), lo_h, hi_h;
  for (int i = 0; i < TB_ELEMS; ++i) tbl_h[i] = -3.0f + 6.0f * (float(i) / float(TB_ELEMS - 1));
  compute_nearest_lut_intervals_host(tbl_h.data(), TB_ELEMS, lo_h, hi_h);
  CUDA_CHECK(cudaMemcpyAsync(tb.table, tbl_h.data(), TB_ELEMS * 4, cudaMemcpyHostToDevice, stream));
  float *lut_lo_d = arena.alloc<float>(TB_ELEMS, "tb_lo");
  float *lut_hi_d = arena.alloc<float>(TB_ELEMS, "tb_hi");
  CUDA_CHECK(cudaMemcpyAsync(lut_lo_d, lo_h.data(), TB_ELEMS * 4, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(lut_hi_d, hi_h.data(), TB_ELEMS * 4, cudaMemcpyHostToDevice, stream));

  const size_t tb_nel = size_t(TB_E) * TB_R * TB_C;
  const size_t tb_blks = tb_nel / TRELLIS_OPT_BLOCK;
  tb.delta_u_i16 = arena.alloc<int16_t>(tb_nel, "tb_du");
  tb.m_q         = arena.alloc<int8_t>(tb_nel, "tb_mq");
  tb.v_q         = arena.alloc<uint8_t>(tb_nel, "tb_vq");
  tb.m_scale     = arena.alloc<float>(tb_blks, "tb_ms");
  tb.v_scale     = arena.alloc<float>(tb_blks, "tb_vs");
  CUDA_CHECK(cudaMemsetAsync(tb.delta_u_i16, 0, tb_nel * sizeof(int16_t), stream));
  CUDA_CHECK(cudaMemsetAsync(tb.m_q, 0, tb_nel, stream));
  CUDA_CHECK(cudaMemsetAsync(tb.v_q, 0, tb_nel, stream));
  CUDA_CHECK(cudaMemsetAsync(tb.m_scale, 0, tb_blks * sizeof(float), stream));
  CUDA_CHECK(cudaMemsetAsync(tb.v_scale, 0, tb_blks * sizeof(float), stream));
  uint32_t *vit_stats = arena.alloc<uint32_t>(5, "vit_stats");
  CUDA_CHECK(cudaMemsetAsync(vit_stats, 0, 5 * sizeof(uint32_t), stream));

  float dec_bf16_ms = bench_ms([&]() {
    decode_trellis_bucket_bf16(tb, sbank.dw13, stream, /*split_gate_up=*/true);
  }, stream);
  float dec_fp8_ms = bench_ms([&]() {
    decode_trellis_bucket_fp8(tb, sbank.w13_f8, sbank.w13_sc, stream, /*split_gate_up=*/true);
  }, stream);
  float adam_ms = bench_ms([&]() {
    trellis_adamw_i16_block128_sm100(
        tb, sbank.dw13, 1e-4f, 0.9f, 0.95f, 1.0f / 0.1f, 1.0f / 0.05f,
        1e-8f, 1.0f, 0.0f, /*split_gate_up=*/true, stream);
  }, stream);
  float vit_ms = bench_ms([&]() {
    viterbi_resnap_bucket_sm100(tb, lut_lo_d, lut_hi_d, vit_stats, 0.15f, true, stream);
  }, stream, 1, 3);
  uint32_t vs_h[5] = {};
  CUDA_CHECK(cudaMemcpy(vs_h, vit_stats, 5 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  std::printf("  Trellis b4 (16 exp)   : dec_bf16=%.3f ms  dec_fp8=%.3f ms  adamw=%.3f ms  viterbi=%.3f ms (cert=%u dp=%u acc=%u flips=%u sat=%u)\n",
              dec_bf16_ms, dec_fp8_ms, adam_ms, vit_ms, vs_h[0], vs_h[1], vs_h[2], vs_h[3], vs_h[4]);

  arena.print_summary("stage1_done");
  int oracle_failures = 0;
  if (!oracle_path.empty()) {
    oracle_failures = run_oracle_parity(oracle_path, model_dir, fit_dir, fws, aws, mws, stream);
  } else {
    std::fprintf(stderr, "FATAL: Stage 1 gate requires --oracle <oracle_stage1.safetensors> (refusing silent no-op pass)\n");
    oracle_failures = 1;
  }
  destroy_fused_blocks_workspace(fws);
  CUDA_CHECK(cudaStreamDestroy(stream));
  if (bench_nf != 0) {
    std::fprintf(stderr, "FATAL: Stage 1 full-size benchmark produced %u nonfinite elements!\n", bench_nf);
    ++oracle_failures;
  }
  return oracle_failures == 0 ? 0 : 1;
}
