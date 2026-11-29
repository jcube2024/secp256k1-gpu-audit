NVCC      ?= nvcc
ARCH      ?= sm_86
CXXFLAGS  := -O3 -arch=$(ARCH) -Xcompiler -fopenmp
BUILD_DIR := build

TARGETS := \
	$(BUILD_DIR)/full_256bit_3bit_v4 \
	$(BUILD_DIR)/streaming_wagner_500k_v4 \
	$(BUILD_DIR)/ladderleak_2pct_v4 \
	$(BUILD_DIR)/cdivisor_v4_fp16_cufft \
	$(BUILD_DIR)/sieve_cvp_gpu \
	$(BUILD_DIR)/huber_sieve_gpu \
	$(BUILD_DIR)/batched_cufft_predicate \
	$(BUILD_DIR)/wagner_gpu_cub_radix \
	$(BUILD_DIR)/toroidal_resnet_v3 \
	$(BUILD_DIR)/toroidal_resnet_v4 \
	$(BUILD_DIR)/toroidal_fourier_net \
	$(BUILD_DIR)/g6k_batched_cufft_solver \
	$(BUILD_DIR)/g6k_hybrid_predicate_solver \
	$(BUILD_DIR)/bench_csr_v4_fp16_multibatch \
	$(BUILD_DIR)/gpu_bsgs_44bit \
	$(BUILD_DIR)/cdiv_ransac_lll_gpu \
	$(BUILD_DIR)/gpu_dual_xray \
	$(BUILD_DIR)/fast_dual_gen

.PHONY: all clean test

all: $(BUILD_DIR) $(TARGETS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/full_256bit_3bit_v4: cuda/full_256bit_3bit_v4.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lcufft -lsecp256k1

$(BUILD_DIR)/streaming_wagner_500k_v4: cuda/streaming_wagner_500k_v4.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lcufft

$(BUILD_DIR)/ladderleak_2pct_v4: cuda/ladderleak_2pct_v4.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lcufft

$(BUILD_DIR)/cdivisor_v4_fp16_cufft: cuda/cdivisor_v4_fp16_cufft.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lcufft

$(BUILD_DIR)/sieve_cvp_gpu: cuda/sieve_cvp_gpu.cu
	$(NVCC) -O3 -arch=$(ARCH) -Xcompiler -Wno-unused-result $< -o $@ -lcublas

$(BUILD_DIR)/huber_sieve_gpu: cuda/huber_sieve_gpu.cu
	$(NVCC) -O3 -arch=$(ARCH) $< -o $@

$(BUILD_DIR)/batched_cufft_predicate: cuda/batched_cufft_predicate.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lcufft

$(BUILD_DIR)/wagner_gpu_cub_radix: cuda/wagner_gpu_cub_radix.cu
	$(NVCC) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/toroidal_resnet_v3: cuda/toroidal_resnet_v3.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lcublas -lsecp256k1

$(BUILD_DIR)/toroidal_resnet_v4: cuda/toroidal_resnet_v4.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lcublas -lsecp256k1

$(BUILD_DIR)/toroidal_fourier_net: cuda/toroidal_fourier_net.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lcublas -lsecp256k1

$(BUILD_DIR)/g6k_batched_cufft_solver: cuda/g6k_batched_cufft_solver.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lcufft

$(BUILD_DIR)/g6k_hybrid_predicate_solver: cuda/g6k_hybrid_predicate_solver.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lcufft

$(BUILD_DIR)/bench_csr_v4_fp16_multibatch: cuda/bench_csr_v4_fp16_multibatch.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ -lcufft

$(BUILD_DIR)/gpu_bsgs_44bit: cuda/gpu_bsgs_44bit.cu
	$(NVCC) -O3 -arch=$(ARCH) $< -o $@

$(BUILD_DIR)/cdiv_ransac_lll_gpu: cuda/cdiv_ransac_lll_gpu.cu
	$(NVCC) -O3 -arch=$(ARCH) $< -o $@ -lsecp256k1

$(BUILD_DIR)/gpu_dual_xray: cuda/gpu_dual_xray.cu
	$(NVCC) -O3 -arch=$(ARCH) $< -o $@ -lcufft

$(BUILD_DIR)/fast_dual_gen: cpp/fast_dual_gen.cpp
	g++ -O3 -std=c++17 -march=native $< -o $@ -lfplll -lgmpxx -lgmp -lmpfr

test:
	python3 audit_cli.py catalog

clean:
	rm -rf $(BUILD_DIR)
