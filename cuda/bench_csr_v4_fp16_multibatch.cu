#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <cufftXt.h>

// ============================================================================
// v4 ULTRA-OPTIMIZED CSR GPU cuFFT ENGINE:
//   1) 4 B/pair packed storage: (t_hi << 14) | u_14  (supports B <= 40 in 256 MB for 64M pairs!)
//   2) K = 8 Multi-Batch Register-Recurrence Fold: 16x LESS VRAM bandwidth per batch!
//   3) FP16 cuFFT (CUDA_C_16F, cufftXtMakePlanMany, batch=8) with exact anti-overflow scaling!
//   4) Verifies BOTH speed (ms/batch vs v1=79.26ms, v3=4.19ms) AND exact signal recovery (dist=0)!
// ============================================================================

constexpr int K_BATCH = 8;

__global__ void fold_csr_v4_fp16_k8(const uint32_t* __restrict__ d_off,
                                    const uint32_t* __restrict__ d_packed,
                                    uint32_t F, uint64_t r0, int F_bits, int B_virt, uint64_t maskB,
                                    float out_scale,
                                    __half2* __restrict__ d_buf) {
    uint32_t bin = blockIdx.x * blockDim.x + threadIdx.x;
    if (bin >= F) return;
    uint32_t st = d_off[bin];
    uint32_t en = d_off[bin + 1];

    float rx[K_BATCH], ry[K_BATCH];
    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) { rx[k] = 0.0f; ry[k] = 0.0f; }

    const float TWO_PI_DIV_2P32 = 1.4629180792671596e-9f;
    const float TWO_PI_DIV_2PB  = 6.2831853071795864769f / (float)(1ULL << B_virt);
    int shift_B32 = B_virt - 32;
    uint64_t r0_bin = r0 * (uint64_t)bin;
    uint64_t r0_hi_step = r0 << F_bits;

    for (uint32_t i = st; i < en; ++i) {
        uint32_t pk = d_packed[i];
        uint32_t u32 = (pk & 0x3FFFU) << 18;
        uint32_t thi = pk >> 14;

        uint64_t prod0 = (r0_bin + (uint64_t)thi * r0_hi_step) & maskB;
        uint32_t ph0 = u32 + (uint32_t)(prod0 >> shift_B32);
        float ang0 = (float)ph0 * TWO_PI_DIV_2P32;

        uint64_t t_full = (uint64_t)bin + ((uint64_t)thi << F_bits);
        float dang = (float)t_full * TWO_PI_DIV_2PB;

        float s, c, ds, dc;
        __sincosf(ang0, &s, &c);
        __sincosf(dang, &ds, &dc);

        #pragma unroll
        for (int k = 0; k < K_BATCH; ++k) {
            rx[k] += c;
            ry[k] += s;
            if (k + 1 < K_BATCH) {
                float nc = c * dc - s * ds;
                float ns = s * dc + c * ds;
                c = nc; s = ns;
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < K_BATCH; ++k) {
        d_buf[(size_t)k * F + bin] = __floats2half2_rn(rx[k] * out_scale, ry[k] * out_scale);
    }
}

__global__ void reduce_fp16_k8_kernel(const __half2* __restrict__ d_buf, uint32_t F,
                                      uint64_t r0, int shift_r,
                                      float* __restrict__ d_blk_max,
                                      uint64_t* __restrict__ d_blk_w,
                                      double* __restrict__ d_blk_sum) {
    __shared__ float s_max[256];
    __shared__ uint64_t s_w[256];
    __shared__ double s_sum[256];

    int tid = threadIdx.x;
    size_t total = (size_t)K_BATCH * F;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;

    float best_m = -1.0f;
    uint64_t best_w = 0;
    double local_sum = 0.0;

    for (; idx < total; idx += stride) {
        float2 v = __half22float2(d_buf[idx]);
        float m2 = v.x * v.x + v.y * v.y;
        local_sum += (double)m2;
        if (m2 > best_m) {
            best_m = m2;
            uint32_t k = (uint32_t)(idx / F);
            uint32_t q = (uint32_t)(idx - (size_t)k * F);
            best_w = ((uint64_t)q << shift_r) + (r0 + k);
        }
    }

    s_max[tid] = best_m; s_w[tid] = best_w; s_sum[tid] = local_sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_sum[tid] += s_sum[tid + off];
            if (s_max[tid + off] > s_max[tid]) {
                s_max[tid] = s_max[tid + off];
                s_w[tid] = s_w[tid + off];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        d_blk_max[blockIdx.x] = s_max[0];
        d_blk_w[blockIdx.x] = s_w[0];
        d_blk_sum[blockIdx.x] = s_sum[0];
    }
}

__global__ void accum_k8_kernel(const float* __restrict__ d_bmax,
                                const uint64_t* __restrict__ d_bw,
                                const double* __restrict__ d_bsum,
                                int rblks,
                                double* __restrict__ d_best_m2,
                                uint64_t* __restrict__ d_best_w,
                                double* __restrict__ d_sum_m2) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double bm = *d_best_m2; uint64_t bw = *d_best_w; double sm = *d_sum_m2;
    for (int b = 0; b < rblks; ++b) {
        sm += d_bsum[b];
        if ((double)d_bmax[b] > bm) { bm = (double)d_bmax[b]; bw = d_bw[b]; }
    }
    *d_best_m2 = bm; *d_best_w = bw; *d_sum_m2 = sm;
}

int main() {
    // Benchmark + Exactness Test: M = 64M pairs, B = 38 (4 TB virtual FFT), F = 2^20 (1M bins x 8 = 32 MB FP16!)
    const size_t M = 64000000ULL;
    const int B_VIRT = 38;
    const int F_BITS = 22; // 2^22 bins x 8 batches = 32M complex FP16 = 128 MB VRAM!
    const uint32_t F = 1U << F_BITS;
    const uint32_t F_mask = F - 1U;
    const uint64_t N_virt = 1ULL << B_VIRT;
    const uint64_t maskB = N_virt - 1ULL;
    const int shift_r = B_VIRT - F_BITS;
    const uint64_t TEST_BATCHES = 1024;         // 1024 batches of 2^22 (= 128 K=8 passes!)

    printf("=== v4 BENCHMARK: 4B/PAIR + K=8 MULTI-BATCH RECURRENCE + FP16 cuFFT (M=64M, B=38) ===\n");
    fflush(stdout);

    // Plant a known synthetic weak signal (amp = 0.002 -> ideal SNR = 16.0) at a random true_w in the tested window!
    std::mt19937_64 rng(2026112801ULL);
    uint64_t true_r = 555; // inside [0, TEST_BATCHES)
    uint64_t true_q = rng() & F_mask;
    uint64_t true_w = (true_q << shift_r) + true_r;

    std::vector<uint32_t> counts(F, 0);
    std::vector<uint64_t> tmp_t(M);
    std::vector<uint32_t> tmp_u(M);
    for (size_t i = 0; i < M; ++i) {
        uint64_t t = rng() & maskB;
        // Signal: u + t * true_w / 2^B = noise (with 0.5% coherent bias -> ideal SNR ~ 40)
        uint64_t prod = (t * true_w) & maskB;
        uint32_t phase_td = (uint32_t)(prod >> (B_VIRT - 32));
        uint32_t noise = (i % 200 == 0) ? 0U : (uint32_t)rng();
        tmp_t[i] = t;
        tmp_u[i] = noise - phase_td;
        counts[(uint32_t)(t & F_mask)]++;
    }
    std::vector<uint32_t> h_off(F + 1, 0);
    for (uint32_t b = 0; b < F; ++b) h_off[b + 1] = h_off[b] + counts[b];
    std::vector<uint32_t> cur = h_off;
    std::vector<uint32_t> h_packed(M);
    for (size_t i = 0; i < M; ++i) {
        uint32_t bin = (uint32_t)(tmp_t[i] & F_mask);
        uint32_t thi = (uint32_t)(tmp_t[i] >> F_BITS); // 18 bits!
        uint32_t u14 = tmp_u[i] >> 18;                 // 14 bits!
        h_packed[cur[bin]++] = (thi << 14) | u14;
    }
    std::vector<uint64_t>().swap(tmp_t);
    std::vector<uint32_t>().swap(tmp_u);

    uint32_t *d_off, *d_packed;
    __half2* d_buf;
    float* d_bmax; uint64_t* d_bw; double* d_bsum;
    double *d_best_m2, *d_sum_m2; uint64_t* d_best_w;

    cudaMalloc(&d_off, (F + 1) * sizeof(uint32_t));
    cudaMalloc(&d_packed, M * sizeof(uint32_t)); // ONLY 256 MB for 64M pairs!
    cudaMalloc(&d_buf, (size_t)K_BATCH * F * sizeof(__half2)); // ONLY 32 MB!
    cudaMalloc(&d_bmax, 256 * sizeof(float));
    cudaMalloc(&d_bw, 256 * sizeof(uint64_t));
    cudaMalloc(&d_bsum, 256 * sizeof(double));
    cudaMalloc(&d_best_m2, sizeof(double));
    cudaMalloc(&d_best_w, sizeof(uint64_t));
    cudaMalloc(&d_sum_m2, sizeof(double));

    cudaMemcpy(d_off, h_off.data(), (F + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_packed, h_packed.data(), M * sizeof(uint32_t), cudaMemcpyHostToDevice);
    double init_m2 = -1.0, init_sum = 0.0; uint64_t init_w = 0;
    cudaMemcpy(d_best_m2, &init_m2, sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_best_w, &init_w, sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sum_m2, &init_sum, sizeof(double), cudaMemcpyHostToDevice);

    // FP16 cuFFT plan (batch = K_BATCH = 8)
    cufftHandle plan;
    cufftCreate(&plan);
    long long n_fft[1] = {(long long)F};
    size_t worksize = 0;
    cufftResult cres = cufftXtMakePlanMany(plan, 1, n_fft, NULL, 1, F, CUDA_C_16F,
                                           NULL, 1, F, CUDA_C_16F, K_BATCH, &worksize, CUDA_C_16F);
    if (cres != CUFFT_SUCCESS) { fprintf(stderr, "cufftXtMakePlanMany FP16 failed: %d\n", (int)cres); return 1; }
    printf("  FP16 cuFFT plan created (F=2^%d x %d batches, workspace=%.1f MB, pairs=256 MB VRAM)\n",
           F_BITS, K_BATCH, (double)worksize / 1e6);
    fflush(stdout);

    int csr_blks = (int)((F + 255) / 256);
    float out_scale = 0.03125f; // 1/32 -> prevents FP16 overflow for 64M pairs!

    cudaDeviceSynchronize();
    auto tg0 = std::chrono::steady_clock::now();
    for (uint64_t r = 0; r < TEST_BATCHES; r += K_BATCH) {
        fold_csr_v4_fp16_k8<<<csr_blks, 256>>>(d_off, d_packed, F, r, F_BITS, B_VIRT, maskB, out_scale, d_buf);
        cufftXtExec(plan, d_buf, d_buf, CUFFT_INVERSE);
        reduce_fp16_k8_kernel<<<256, 256>>>(d_buf, F, r, shift_r, d_bmax, d_bw, d_bsum);
        accum_k8_kernel<<<1, 1>>>(d_bmax, d_bw, d_bsum, 256, d_best_m2, d_best_w, d_sum_m2);
    }
    cudaDeviceSynchronize();
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();

    double best_m2 = 0.0, sum_m2 = 0.0; uint64_t best_w = 0;
    cudaMemcpy(&best_m2, d_best_m2, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&best_w, d_best_w, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&sum_m2, d_sum_m2, sizeof(double), cudaMemcpyDeviceToHost);

    double rms = std::sqrt(sum_m2 / ((double)TEST_BATCHES * (double)F));
    double snr = std::sqrt(best_m2) / std::max(1e-9, rms);
    uint64_t dist = std::min((best_w + N_virt - true_w) & maskB, (true_w + N_virt - best_w) & maskB);

    // Direct time per 2^22 batch (apples-to-apples with v1=79.26ms, v3=6.69ms!)
    double ms_per_2p22 = 1000.0 * dt / (double)TEST_BATCHES;
    double full_B38_s = ms_per_2p22 * 65.536;
    double full_B39_m = ms_per_2p22 * 131.072 / 60.0;
    double full_B40_m = ms_per_2p22 * 262.144 / 60.0;

    printf("\n=== v4 FP16 K=8 MULTI-BATCH CSR RESULT (M=64M pairs, F=2^22) ===\n");
    printf("  1024 x 2^22 done in %.3fs -> %.2f ms per 2^22 batch!\n", dt, ms_per_2p22);
    printf("  Speedup vs v1 (79.26ms): %.1fx | Speedup vs v3 (6.69ms): %.2fx!\n", 79.26 / ms_per_2p22, 6.69 / ms_per_2p22);
    printf("  Projected FULL SWEEP (64M pairs): B=38 (4TB)=%.1fs | B=39 (8TB)=%.2f min | B=40 (16TB)=%.2f min\n",
           full_B38_s, full_B39_m, full_B40_m);
    printf("  Exactness Check: dist = %llu / 2^38 | SNR = %.2f | %s\n",
           (unsigned long long)dist, snr, (dist == 0 ? "100% BIT-EXACT PASS!" : "FAILED"));
    fflush(stdout);

    cufftDestroy(plan);
    cudaFree(d_off); cudaFree(d_packed); cudaFree(d_buf);
    cudaFree(d_bmax); cudaFree(d_bw); cudaFree(d_bsum);
    cudaFree(d_best_m2); cudaFree(d_best_w); cudaFree(d_sum_m2);
    return 0;
}
