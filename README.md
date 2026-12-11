# sm100-trellis-heal

Zero-PyTorch C++20 / CUDA `sm_100a` (NVIDIA Blackwell B200) Quantization-Aware Healing (QAH) runtime for mixed-bit Box-12 Trellis quantized looped MoE models (`Inkling-2-Mini`, `25.3B` parameters, `9.45 GB` VRAM weight footprint).

One multi-threaded C++ binary owns both B200 GPUs directly over NVLink-5 P2P (`cudaDeviceEnablePeerAccess`) with static pre-allocated HBM3e arenas — no Python training loop, no `torch.autograd`, no `torchrun`, no NCCL ProcessGroup overhead, and no per-step `cudaMalloc`.

## Architecture

- **Target model (`Inkling-2-Mini` / Box-12 Trellis):** `24` physical layers (`6` prelude + `3×12` looped core + `6` coda = `48` visits: `40` sliding `W=1024` + `8` global), `128` routed experts (`top_k=8`, `EP=2` = `64` local experts/GPU), `2–5 bit` 8-state Trellis experts + `5-bit` packed dense projections + `BF16` controllers (`9,448,809,472 B` VRAM weight footprint).
- **Teacher & Student MoE (`src/moe_sm100.{cuh,cu}`):** CUTLASS 4.9 `cta_group::2` (2-SM) persistent grouped GEMM (`sm_100a` `tcgen05`), hardware `cvt.rn.f16x2.e2m1x2` NVFP4/MXFP8 teacher unpack, flat skew-free 128-row backward kernels, in-memory T3 weight sculpting (`src/sculptor.hpp`), and fused 4-segment NVLink-5 P2P all-gather/reduce-scatter (`src/arena.cuh`).
- **Attention (`src/attn_sm100.{cuh,cu}`):** Custom `sm_100a` FlashAttention-4 forward & backward with inline on-chip relative-position bias (`d_rel=16`, `rel_extent=1024`), algebraic per-token sink, and `glob8_k4_v3_pk8` TurboQuant KV simulation on the 8 global visits (`assets/turboquant_kv_signs_20261201.safetensors`).
- **Box-12 Trellis Optimizer & Viterbi Resnap (`src/trellis_sm100.cuh`):** Pure-STE forward decode, GPU blockwise `int16` latent / `int8` AdamW (`u_lat`, `m_i8`, `v_i8`), and exact-certificate Fisher-weighted GPU Viterbi resnap (`11,860 B` SMEM, `0` spills, `32.8 ms` on `b4`).
- **Fused Blocks & Distill (`src/fused_blocks.{cuh,cu}`):** Register-resident `DepthMix`, `MessageGate`, SMEM `Static`/`DynamicShortConv`, online 2-pass reverse-KL + CE `DistillHead` (`200,064` padded vocab), and bit-exact atomic `.safetensors` + `SHA256SUMS` checkpoint export (`src/safetensors.hpp`).

## Verified `2× B200` Results (`1,827` Steps / `1.013B` Tokens)

Full 3-phase production heal (`1,400` steps `16K` 3-stage curriculum + `27` steps `256K` with `33%` short replay + `400` steps `16K` cooldown with EMA) on `2× B200` (`524,288` tokens/step):

- **Throughput:** `15.41 s/step` (Phase 1, `170.89 / 173.75 GiB` HBM, zero recompute), `46.08 s/step` (`256K` long) / `22.93 s/step` (`16K` replay) (Phase 2A, `124.26 GiB`), `15.27 s/step` (Phase 3 with 24-layer resident FP8 teacher + EMA, `135.36 GiB`).
- **64K Held-Out Certification (Healed EMA vs Unhealed Box-12 `export_v945_refit_v2`, `157/157` SHA-256 verified):**

| Eval Lane (`seq_len = 65536`) | Unhealed KL | Healed KL | Delta | Healed Top-1 Agree |
|---|---:|---:|---:|---:|
| `BF16 raw` (`872,789` tok) | `0.011002` | `0.010524` | **-4.34%** | `96.69%` |
| `TQ-KV raw` (`glob8_k4_v3_pk8`, `872,789` tok) | `0.013101` | `0.012507` | **-4.53%** | `96.39%` (`+0.11%`) |
| `BF16 replies` assistant (`104,338` tok) | `0.011037` | `0.010630` | **-3.69%** | `96.66%` (`+0.12%`) |
| `BF16 replies` full (`404,761` tok) | `0.216523` | `0.159986` | **-26.1%** | `89.24%` |

## Build

Requires CUDA `13.0+` (`nvcc -arch=sm_100a`), a C++20 host compiler (`g++`), and NVIDIA CUTLASS `v4.9.0`.

```bash
# Host-only unit tests (safetensors SHA-256 round-trip, pack loader, config, arena math)
make host-check

# Build Stage 1 kernel parity/timing gate + Stage 2 2x B200 training/eval engine
make CUTLASS_DIR=/path/to/cutlass-v4.9.0 -j6 stage1 train
```

## Usage

```bash
# Stage 1 kernel oracle parity & silicon timing (1x B200)
./build/sm100_stage1 --oracle /path/to/oracle_stage1.safetensors   --model-dir /path/to/Inkling-2-Mini --fit-dir /path/to/box12_student

# 64K held-out evaluation (BF16 raw, TQ-KV raw, replies full + assistant-only)
./build/sm100_train --mode evaluate --eval-seq-len 65536   --model-dir /path/to/Inkling-2-Mini --fit-dir /path/to/box12_checkpoint   --eval-raw-pack /path/to/held_raw_64k.pack --eval-rep-pack /path/to/held_replies_64k.pack   --tq-signs assets/turboquant_kv_signs_20261201.safetensors

# Training (Phase 1 / Phase 2A 256K / Phase 3 cooldown + EMA)
./build/sm100_train --help
```

## Repo Layout

- `src/` — C++20 / CUDA `sm_100a` engine (`main.cu`, `engine.{cuh,cu}`, `attn_sm100.{cuh,cu}`, `moe_sm100.{cuh,cu}`, `fused_blocks.{cuh,cu}`, `trellis_sm100.cuh`, `arena.cuh`, `config.cuh`, `safetensors.hpp`, `pack_loader.hpp`, `sculptor.hpp`, `stage1_bench.cu`, `host_selftest.cpp`)
- `tools/` — offline oracle dumper (`dump_stage1_oracle.py`) and T3 sculptor basis converter (`convert_t3_basis_to_safetensors.py`)
- `assets/` — deterministic `glob8_k4_v3_pk8` RHT signs (`turboquant_kv_signs_20261201.safetensors`) and audited window drop-mask (`drop_windows_public_v2.tsv`)

## License

Licensed under **FSL-1.1-ALv2** (`Copyright 2026 Synoros`). See [`LICENSE.md`](LICENSE.md). Builds against NVIDIA CUTLASS (BSD-3-Clause).
