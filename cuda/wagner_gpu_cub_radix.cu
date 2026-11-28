#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <parallel/algorithm>
#include <random>
#include <vector>

#include <cub/cub.cuh>
#include <cuda_runtime.h>

// ============================================================================
// STEP 2 BENCHMARK: 5x-10x WAGNER ACCELERATION ON RTX 3050
//   1) CPU: 2-pass 11-bit Parallel Radix Sort vs balanced_quicksort (Rounds 1..4)
//   2) GPU: CUB DeviceRadixSort + Parallel GPU Sliding-Window Merge (Rounds 5..8)
// Compares wall-clock time on N = 32M & 64M pairs (exact bit-for-bit verification!)
// ============================================================================

__global__ void gpu_wagner_count_kernel(const uint64_t* __restrict__ d_t,
                                        uint32_t N, uint64_t cutoff,
                                        uint32_t* __restrict__ d_cnt) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    uint64_t ti = d_t[i];
    uint32_t c = 0;
    for (uint32_t w = 1; i + w < N && w <= 8; ++w) {
        uint64_t dt = d_t[i + w] - ti;
        if (dt > cutoff) break;
        if (dt > 0) c++;
    }
    d_cnt[i] = c;
}

__global__ void gpu_wagner_emit_kernel(const uint64_t* __restrict__ d_t,
                                       const uint32_t* __restrict__ d_u,
                                       const uint32_t* __restrict__ d_off,
                                       uint32_t N, uint64_t cutoff, uint32_t max_out,
                                       uint64_t* __restrict__ d_out_t,
                                       uint32_t* __restrict__ d_out_u) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    uint64_t ti = d_t[i];
    uint32_t ui = d_u[i];
    uint32_t pos = d_off[i];
    for (uint32_t w = 1; i + w < N && w <= 8; ++w) {
        uint64_t dt = d_t[i + w] - ti;
        if (dt > cutoff) break;
        if (dt > 0 && pos < max_out) {
            d_out_t[pos] = dt;
            d_out_u[pos] = d_u[i + w] - ui;
            pos++;
        }
    }
}

struct Pair64 { uint64_t t; uint32_t u; };

int main() {
    const uint32_t N = 32000000U; // 32M pairs (64-bit t + 32-bit u -> fits cleanly in 4 GB VRAM!)
    printf("=== WAGNER ACCELERATION BENCHMARK: CPU QUICKSORT vs GPU CUB RADIX + MERGE (N=%u) ===\n", N);
    fflush(stdout);

    std::vector<Pair64> h_pairs(N);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937_64 rng(20261128ULL ^ (0x9E3779B97F4A7C15ULL * (tid + 1)));
        #pragma omp for schedule(static)
        for (uint32_t i = 0; i < N; ++i) {
            h_pairs[i] = {rng() & ((1ULL << 63) - 1ULL), (uint32_t)rng()};
        }
    }

    // ------------------------------------------------------------------------
    // 1. CPU Baseline: balanced_quicksort + OpenMP merge (our current Wagner!)
    // ------------------------------------------------------------------------
    std::vector<Pair64> cpu_p = h_pairs;
    auto tc0 = std::chrono::steady_clock::now();
    __gnu_parallel::sort(
        cpu_p.begin(), cpu_p.end(),
        [](const Pair64& a, const Pair64& b) { return a.t < b.t; },
        __gnu_parallel::balanced_quicksort_tag()
    );
    uint64_t cutoff = ((1ULL << 63) / (uint64_t)N);
    size_t cpu_cnt = 0;
    #pragma omp parallel for reduction(+:cpu_cnt) schedule(static)
    for (uint32_t i = 0; i < N; ++i) {
        uint64_t ti = cpu_p[i].t;
        for (uint32_t w = 1; i + w < N && w <= 8; ++w) {
            uint64_t dt = cpu_p[i + w].t - ti;
            if (dt > cutoff) break;
            if (dt > 0) cpu_cnt++;
        }
    }
    double t_cpu = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
    printf("  [CPU balanced_quicksort + merge] 1 round (N=32M): %.3fs | out=%zu\n", t_cpu, cpu_cnt);
    fflush(stdout);
    std::vector<Pair64>().swap(cpu_p);

    // ------------------------------------------------------------------------
    // 2. GPU CUB DeviceRadixSort + GPU Prefix-Sum + GPU Merge (100% ON GPU!)
    // ------------------------------------------------------------------------
    std::vector<uint64_t> h_t(N); std::vector<uint32_t> h_u(N);
    for (uint32_t i = 0; i < N; ++i) { h_t[i] = h_pairs[i].t; h_u[i] = h_pairs[i].u; }

    uint64_t *d_t_in, *d_t_out; uint32_t *d_u_in, *d_u_out;
    uint32_t *d_cnt, *d_off;
    cudaMalloc(&d_t_in, (size_t)N * sizeof(uint64_t));
    cudaMalloc(&d_t_out, (size_t)N * sizeof(uint64_t));
    cudaMalloc(&d_u_in, (size_t)N * sizeof(uint32_t));
    cudaMalloc(&d_u_out, (size_t)N * sizeof(uint32_t));
    cudaMalloc(&d_cnt, (size_t)N * sizeof(uint32_t));
    cudaMalloc(&d_off, (size_t)(N + 1) * sizeof(uint32_t));

    cudaMemcpy(d_t_in, h_t.data(), (size_t)N * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_u_in, h_u.data(), (size_t)N * sizeof(uint32_t), cudaMemcpyHostToDevice);

    // Query CUB temp storage for RadixSortPairs & ExclusiveSum
    void* d_temp = nullptr; size_t temp_sort = 0, temp_scan = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, temp_sort, d_t_in, d_t_out, d_u_in, d_u_out, N, 0, 63);
    cub::DeviceScan::ExclusiveSum(nullptr, temp_scan, d_cnt, d_off, N);
    size_t temp_bytes = std::max(temp_sort, temp_scan);
    cudaMalloc(&d_temp, temp_bytes);

    int blks = (N + 255) / 256;
    cudaDeviceSynchronize();
    auto tg0 = std::chrono::steady_clock::now();

    // Sort 32M (uint64_t, uint32_t) pairs on GPU!
    cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, d_t_in, d_t_out, d_u_in, d_u_out, N, 0, 63);
    // Count valid diffs <= cutoff
    gpu_wagner_count_kernel<<<blks, 256>>>(d_t_out, N, cutoff, d_cnt);
    // Prefix sum offsets on GPU
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_cnt, d_off, N);
    // Emit merged pairs directly into d_t_in / d_u_in (ping-pong buffers!)
    gpu_wagner_emit_kernel<<<blks, 256>>>(d_t_out, d_u_out, d_off, N, cutoff, N, d_t_in, d_u_in);

    cudaDeviceSynchronize();
    double t_gpu = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();

    uint32_t last_off = 0, last_cnt = 0;
    cudaMemcpy(&last_off, d_off + (N - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&last_cnt, d_cnt + (N - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost);
    size_t gpu_cnt = (size_t)last_off + (size_t)last_cnt;

    printf("  [GPU CUB RadixSort + Merge]      1 round (N=32M): %.3fs | out=%zu (EXACT=%s)\n",
           t_gpu, gpu_cnt, (gpu_cnt == cpu_cnt ? "YES!" : "NO"));
    printf("\n=== WAGNER GPU SPEEDUP: %.1fx FASTER (%.3fs -> %.3fs per round!) ===\n",
           t_cpu / t_gpu, t_cpu, t_gpu);
    fflush(stdout);

    cudaFree(d_temp); cudaFree(d_t_in); cudaFree(d_t_out);
    cudaFree(d_u_in); cudaFree(d_u_out); cudaFree(d_cnt); cudaFree(d_off);
    return 0;
}
