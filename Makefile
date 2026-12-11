# SPDX-License-Identifier: FSL-1.1-ALv2
# Pure C++20 / CUDA sm_100a (Blackwell B200) build for Synkling 2.1 Mini QAH.
# Zero PyTorch, zero Python runtime dependencies.

CUDA_HOME   ?= /usr/local/cuda
NVCC        ?= $(CUDA_HOME)/bin/nvcc
CXX         ?= g++
CUTLASS_DIR ?= /opt/cutlass
BUILD_DIR   ?= build

ARCH_FLAGS  := -gencode arch=compute_100a,code=sm_100a
CUTLASS_INC := -I$(CUTLASS_DIR)/include -I$(CUTLASS_DIR)/tools/util/include -I$(CUTLASS_DIR)/examples/77_blackwell_fmha -I$(CUTLASS_DIR)/examples/common
NVCC_FLAGS  := -std=c++20 -O3 -DNDEBUG --expt-relaxed-constexpr --expt-extended-lambda \
               -DCUTLASS_ARCH_MMA_SM100_SUPPORTED -DCUTLASS_ENABLE_TENSOR_CORE_MMA=1 \
               -diag-suppress 2908,20012,177 -lineinfo -Xptxas=-v $(ARCH_FLAGS) $(CUTLASS_INC) -Isrc
CXX_FLAGS   := -std=c++20 -O3 -Wall -Wextra -Isrc
LDFLAGS     := -L$(CUDA_HOME)/lib64 -lcudart -lcublasLt -lcublas -lcuda -lpthread

.PHONY: all host-check stage1 train clean

all: host-check

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# Fast $0 host-only syntax & unit check (safetensors, SHA-256, pack loader, config, arena math).
host-check: $(BUILD_DIR)/host_selftest
	$(BUILD_DIR)/host_selftest

$(BUILD_DIR)/host_selftest: src/host_selftest.cpp src/config.cuh src/safetensors.hpp src/pack_loader.hpp src/sculptor.hpp | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) src/host_selftest.cpp -o $@

$(BUILD_DIR)/fused_blocks.o: src/fused_blocks.cu src/fused_blocks.cuh src/arena.cuh src/config.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/moe_sm100.o: src/moe_sm100.cu src/moe_sm100.cuh src/arena.cuh src/config.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/attn_sm100.o: src/attn_sm100.cu src/attn_sm100.cuh src/arena.cuh src/config.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/stage1_bench.o: src/stage1_bench.cu src/moe_sm100.cuh src/attn_sm100.cuh src/fused_blocks.cuh src/trellis_sm100.cuh src/config.cuh src/arena.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

# Stage 1: standalone SM100a kernel parity + silicon timing gate binary (parallel per-TU compile!).
stage1: $(BUILD_DIR)/sm100_stage1

$(BUILD_DIR)/sm100_stage1: $(BUILD_DIR)/stage1_bench.o $(BUILD_DIR)/moe_sm100.o $(BUILD_DIR)/attn_sm100.o $(BUILD_DIR)/fused_blocks.o
	$(NVCC) $(ARCH_FLAGS) $^ $(LDFLAGS) -o $@

# Fast single-TU compile check for fused_blocks.cu + stage1_bench.cu (incl. trellis_sm100.cuh) ($0 CPU).
fused-obj: $(BUILD_DIR)/fused_blocks.o
core-objs: $(BUILD_DIR)/fused_blocks.o $(BUILD_DIR)/stage1_bench.o

# Stage 2: full 2x B200 single-process NVLink-5 P2P training & eval binary.
$(BUILD_DIR)/engine.o: src/engine.cu src/engine.cuh src/moe_sm100.cuh src/attn_sm100.cuh src/fused_blocks.cuh src/trellis_sm100.cuh src/config.cuh src/arena.cuh src/safetensors.hpp src/pack_loader.hpp src/sculptor.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: src/main.cu src/engine.cuh src/config.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

train: $(BUILD_DIR)/sm100_train

$(BUILD_DIR)/sm100_train: $(BUILD_DIR)/main.o $(BUILD_DIR)/engine.o $(BUILD_DIR)/moe_sm100.o $(BUILD_DIR)/attn_sm100.o $(BUILD_DIR)/fused_blocks.o
	$(NVCC) $(ARCH_FLAGS) $^ $(LDFLAGS) -o $@

clean:
	rm -rf $(BUILD_DIR)
