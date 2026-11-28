#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>
#include <cufft.h>

// ============================================================================
// Stage 2 CUDA Solver for G6K Dual-Sieve -> Top-K Batched CSR cuFFT + Dual Predicate
// Target: Full 256-bit secp256k1, 3.50-bit MSB, ONLY 132 signatures!
// ============================================================================

__global__ void fold_csr_kernel(const uint32_t* __restrict__ d_off,
                                const uint32_t* __restrict__ d_thi,
                                const uint32_t* __restrict__ d_u,
                                uint32_t F, uint64_t r_batch, int F_bits, int B_virt, uint64_t maskB,
                                cufftComplex* __restrict__ d_buf) {
    uint32_t bin = blockIdx.x * blockDim.x + threadIdx.x;
    if (bin >= F) return;
    uint32_t st = d_off[bin], en = d_off[bin + 1];
    float rx = 0.0f, ry = 0.0f;
    uint64_t r_bin = r_batch * (uint64_t)bin;
    uint64_t r_hi_step = r_batch << F_bits;
    for (uint32_t i = st; i < en; ++i) {
        uint64_t prod = (r_bin + (uint64_t)d_thi[i] * r_hi_step) & maskB;
        uint32_t ph_s = (uint32_t)(prod >> (B_virt - 32));
        uint32_t ph = d_u[i] + ph_s;
        float ang = (float)ph * 1.4629180792671596e-9f;
        float s, c;
        __sincosf(ang, &s, &c);
        rx += c; ry += s;
    }
    d_buf[bin].x = rx; d_buf[bin].y = ry;
}

__global__ void fold_predicate_kernel(const uint32_t* __restrict__ d_off,
                                      const uint64_t* __restrict__ d_t64,
                                      const uint32_t* __restrict__ d_u,
                                      uint32_t F, uint64_t w_cand, int shift_B32,
                                      cufftComplex* __restrict__ d_buf) {
    uint32_t bin = blockIdx.x * blockDim.x + threadIdx.x;
    if (bin >= F) return;
    uint32_t st = d_off[bin], en = d_off[bin + 1];
    float rx = 0.0f, ry = 0.0f;
    for (uint32_t i = st; i < en; ++i) {
        uint64_t t = d_t64[i];
        uint64_t lo = t * w_cand;
        uint64_t hi = __umul64hi(t, w_cand);
        uint32_t ph_shift = (uint32_t)((lo >> shift_B32) | (hi << (64 - shift_B32)));
        uint32_t ph = d_u[i] + ph_shift;
        float ang = (float)ph * 1.4629180792671596e-9f;
        float s, c;
        __sincosf(ang, &s, &c);
        rx += c; ry += s;
    }
    d_buf[bin].x = rx; d_buf[bin].y = ry;
}

__global__ void reduce_mag2_kernel(const cufftComplex* __restrict__ d_buf, size_t F,
                                   float* __restrict__ d_blk_max,
                                   uint32_t* __restrict__ d_blk_idx,
                                   double* __restrict__ d_blk_sum) {
    __shared__ float s_max[256];
    __shared__ uint32_t s_idx[256];
    __shared__ double s_sum[256];
    int tid = threadIdx.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float best_m = -1.0f; uint32_t best_q = 0; double local_sum = 0.0;
    for (; i < F; i += stride) {
        cufftComplex v = d_buf[i];
        float m2 = v.x * v.x + v.y * v.y;
        local_sum += (double)m2;
        if (m2 > best_m) { best_m = m2; best_q = (uint32_t)i; }
    }
    s_max[tid] = best_m; s_idx[tid] = best_q; s_sum[tid] = local_sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_sum[tid] += s_sum[tid + off];
            if (s_max[tid + off] > s_max[tid]) { s_max[tid] = s_max[tid + off]; s_idx[tid] = s_idx[tid + off]; }
        }
        __syncthreads();
    }
    if (tid == 0) { d_blk_max[blockIdx.x] = s_max[0]; d_blk_idx[blockIdx.x] = s_idx[0]; d_blk_sum[blockIdx.x] = s_sum[0]; }
}

__global__ void collect_peaks_kernel(const cufftComplex* __restrict__ d_buf, uint32_t F,
                                     float thresh_m2, uint64_t r_batch, int shift_r,
                                     uint64_t* __restrict__ d_out_w, float* __restrict__ d_out_m2,
                                     uint32_t* __restrict__ d_out_cnt, uint32_t max_out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= F) return;
    cufftComplex v = d_buf[i];
    float m2 = v.x * v.x + v.y * v.y;
    if (m2 >= thresh_m2) {
        uint32_t pos = atomicAdd(d_out_cnt, 1U);
        if (pos < max_out) {
            d_out_w[pos] = ((uint64_t)i << shift_r) + r_batch;
            d_out_m2[pos] = m2;
        }
    }
}

struct Peak { uint64_t w; float m2; };

int main() {
    const char* path = "/tmp/g6k_35bit_hybrid_pred.bin";
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return 1; }
    uint64_t M1 = 0, M2 = 0, true_w = 0; uint32_t B1 = 0;
    if (fread(&M1, 8, 1, f) != 1 || fread(&M2, 8, 1, f) != 1 ||
        fread(&B1, 4, 1, f) != 1 || fread(&true_w, 8, 1, f) != 1) {
        fprintf(stderr, "Header read error\n"); return 1;
    }
    std::vector<uint64_t> T1(M1), T2(M2);
    std::vector<uint32_t> U1(M1), U2(M2);
    if (fread(T1.data(), 8, M1, f) != M1 || fread(U1.data(), 4, M1, f) != M1 ||
        fread(T2.data(), 8, M2, f) != M2 || fread(U2.data(), 4, M2, f) != M2) {
        fprintf(stderr, "Data read error\n"); return 1;
    }
    fclose(f);

    const int F_BITS = 22;
    uint32_t F = 1U << F_BITS, F_mask = F - 1U;
    uint64_t N_virt = 1ULL << B1, maskB = N_virt - 1ULL;
    int shift_r = (int)B1 - F_BITS;
    uint64_t n_batches = 1ULL << shift_r;

    printf("=== GPU STAGE: TOP-K CSR cuFFT (B=%u) + STAGE-2 DUAL-LATTICE PREDICATE (3.50-BIT, 132 SIGS) ===\n", B1);
    printf("  Stage1 M1=%llu (< 2^%u) | Predicate M2=%llu (< 2^59)\n",
           (unsigned long long)M1, B1, (unsigned long long)M2);
    fflush(stdout);

    // Stage 1 CSR
    std::vector<uint32_t> counts(F, 0);
    for (uint64_t i = 0; i < M1; ++i) counts[(uint32_t)(T1[i] & F_mask)]++;
    std::vector<uint32_t> h_off(F + 1, 0);
    for (uint32_t b = 0; b < F; ++b) h_off[b + 1] = h_off[b] + counts[b];
    std::vector<uint32_t> cur = h_off;
    std::vector<uint32_t> h_thi(M1), h_u(M1);
    for (uint64_t i = 0; i < M1; ++i) {
        uint32_t bin = (uint32_t)(T1[i] & F_mask);
        uint32_t pos = cur[bin]++;
        h_thi[pos] = (uint32_t)(T1[i] >> F_BITS);
        h_u[pos] = U1[i];
    }

    auto tg1 = std::chrono::steady_clock::now();
    uint32_t *d_off, *d_thi, *d_u; cufftComplex* d_buf;
    float* d_bmax; uint32_t* d_bidx; double* d_bsum;
    cudaMalloc(&d_off, (F + 1) * sizeof(uint32_t));
    cudaMalloc(&d_thi, M1 * sizeof(uint32_t));
    cudaMalloc(&d_u, M1 * sizeof(uint32_t));
    cudaMalloc(&d_buf, (size_t)F * sizeof(cufftComplex));
    cudaMalloc(&d_bmax, 256 * sizeof(float));
    cudaMalloc(&d_bidx, 256 * sizeof(uint32_t));
    cudaMalloc(&d_bsum, 256 * sizeof(double));
    cudaMemcpy(d_off, h_off.data(), (F + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_thi, h_thi.data(), M1 * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, h_u.data(), M1 * sizeof(uint32_t), cudaMemcpyHostToDevice);

    const uint32_t MAX_PEAKS = 200000;
    uint64_t* d_pk_w; float* d_pk_m2; uint32_t* d_pk_cnt;
    cudaMalloc(&d_pk_w, MAX_PEAKS * sizeof(uint64_t));
    cudaMalloc(&d_pk_m2, MAX_PEAKS * sizeof(float));
    cudaMalloc(&d_pk_cnt, sizeof(uint32_t));
    cudaMemset(d_pk_cnt, 0, sizeof(uint32_t));

    cufftHandle plan;
    cufftPlan1d(&plan, (int)F, CUFFT_C2C, 1);

    int csr_blks = (int)((F + 255) / 256);
    // Collect peaks >= ~5.0x RMS (m2 >= 25.0 * M1)
    float peak_thresh_m2 = 25.0f * (float)M1;
    std::vector<float> h_bmax(256); std::vector<uint32_t> h_bidx(256); std::vector<double> h_bsum(256);
    double best_m2 = -1.0, sum_m2 = 0.0; uint64_t best_w = 0;

    for (uint64_t r = 0; r < n_batches; ++r) {
        fold_csr_kernel<<<csr_blks, 256>>>(d_off, d_thi, d_u, F, r, F_BITS, (int)B1, maskB, d_buf);
        cufftExecC2C(plan, d_buf, d_buf, CUFFT_INVERSE);
        reduce_mag2_kernel<<<256, 256>>>(d_buf, F, d_bmax, d_bidx, d_bsum);
        collect_peaks_kernel<<<csr_blks, 256>>>(d_buf, F, peak_thresh_m2, r, shift_r, d_pk_w, d_pk_m2, d_pk_cnt, MAX_PEAKS);

        if ((r + 1) % 8192 == 0 || r + 1 == n_batches) {
            cudaMemcpy(h_bmax.data(), d_bmax, 256 * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_bsum.data(), d_bsum, 256 * sizeof(double), cudaMemcpyDeviceToHost);
            double s_cur = 0.0; for (int b = 0; b < 256; ++b) s_cur += h_bsum[b];
            sum_m2 = s_cur * (double)(r + 1); // approximate running sum for progress display
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg1).count();
            uint32_t cnt_now = 0;
            cudaMemcpy(&cnt_now, d_pk_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            printf("  [Stage1 batch %5llu/%llu] %.1fs (%.2f ms/batch) | peaks collected=%u\n",
                   (unsigned long long)(r + 1), (unsigned long long)n_batches, dt, 1000.0 * dt / (double)(r + 1), cnt_now);
            fflush(stdout);
        }
    }
    double t_s1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg1).count();

    uint32_t n_peaks = 0;
    cudaMemcpy(&n_peaks, d_pk_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    uint32_t n_copy = std::min(n_peaks, MAX_PEAKS);
    std::vector<uint64_t> h_pk_w(n_copy); std::vector<float> h_pk_m2(n_copy);
    cudaMemcpy(h_pk_w.data(), d_pk_w, n_copy * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_pk_m2.data(), d_pk_m2, n_copy * sizeof(float), cudaMemcpyDeviceToHost);

    std::vector<Peak> peaks(n_copy);
    for (uint32_t i = 0; i < n_copy; ++i) peaks[i] = {h_pk_w[i], h_pk_m2[i]};
    std::sort(peaks.begin(), peaks.end(), [](const Peak& a, const Peak& b) { return a.m2 > b.m2; });

    double rms_est = std::sqrt((double)M1);
    uint64_t dist_top1 = peaks.empty() ? maskB : std::min((peaks[0].w + N_virt - true_w) & maskB, (true_w + N_virt - peaks[0].w) & maskB);
    int true_rank = -1; double true_snr1 = 0.0;
    for (size_t i = 0; i < peaks.size(); ++i) {
        uint64_t d_i = std::min((peaks[i].w + N_virt - true_w) & maskB, (true_w + N_virt - peaks[i].w) & maskB);
        if (d_i <= 1) { true_rank = (int)i + 1; true_snr1 = std::sqrt(peaks[i].m2) / rms_est; break; }
    }
    printf("  [Stage1 Done in %.2fs] Top-1 SNR~%.2f (dist=%llu) | true key rank=#%d (SNR1~%.2f)\n",
           t_s1, peaks.empty() ? 0.0 : std::sqrt(peaks[0].m2) / rms_est, (unsigned long long)dist_top1, true_rank, true_snr1);
    fflush(stdout);

    cudaFree(d_off); cudaFree(d_thi); cudaFree(d_u);

    // Stage 2 Dual-Lattice GPU Predicate (bucket T2 by (t >> 37) & (F - 1))
    auto tg2 = std::chrono::steady_clock::now();
    std::fill(counts.begin(), counts.end(), 0);
    for (uint64_t i = 0; i < M2; ++i) counts[(uint32_t)((T2[i] >> (B1 - 1)) & F_mask)]++;
    std::vector<uint32_t> p_off(F + 1, 0);
    for (uint32_t b = 0; b < F; ++b) p_off[b + 1] = p_off[b] + counts[b];
    cur = p_off;
    std::vector<uint64_t> p_t64(M2); std::vector<uint32_t> p_u(M2);
    for (uint64_t i = 0; i < M2; ++i) {
        uint32_t bin = (uint32_t)((T2[i] >> (B1 - 1)) & F_mask);
        uint32_t pos = cur[bin]++;
        p_t64[pos] = T2[i]; p_u[pos] = U2[i];
    }

    uint32_t *d_poff, *d_pu; uint64_t* d_pt64;
    cudaMalloc(&d_poff, (F + 1) * sizeof(uint32_t));
    cudaMalloc(&d_pt64, M2 * sizeof(uint64_t));
    cudaMalloc(&d_pu, M2 * sizeof(uint32_t));
    cudaMemcpy(d_poff, p_off.data(), (F + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pt64, p_t64.data(), M2 * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pu, p_u.data(), M2 * sizeof(uint32_t), cudaMemcpyHostToDevice);

    size_t K_TEST = std::min<size_t>(peaks.size(), 4096);
    double pred_best_snr = 0.0; uint64_t pred_best_w = 0; int pred_hit_rank = -1;
    int tested = 0;

    for (size_t k = 0; k < K_TEST; ++k) {
        tested++;
        fold_predicate_kernel<<<csr_blks, 256>>>(d_poff, d_pt64, d_pu, F, peaks[k].w, (int)B1 - 32, d_buf);
        cufftExecC2C(plan, d_buf, d_buf, CUFFT_INVERSE);
        reduce_mag2_kernel<<<256, 256>>>(d_buf, F, d_bmax, d_bidx, d_bsum);
        cudaMemcpy(h_bmax.data(), d_bmax, 256 * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bsum.data(), d_bsum, 256 * sizeof(double), cudaMemcpyDeviceToHost);
        double pm2 = -1.0, psum = 0.0;
        for (int b = 0; b < 256; ++b) { psum += h_bsum[b]; if (h_bmax[b] > pm2) pm2 = h_bmax[b]; }
        double psnr = std::sqrt(pm2) / std::sqrt(psum / (double)F);
        if (psnr > pred_best_snr) { pred_best_snr = psnr; pred_best_w = peaks[k].w; pred_hit_rank = (int)k + 1; }
        if (psnr >= 9.0) break; // Zero-Knowledge Dual-Lattice Predicate HIT!
    }

    double t_s2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg2).count();
    uint64_t pred_dist = std::min((pred_best_w + N_virt - true_w) & maskB, (true_w + N_virt - pred_best_w) & maskB);

    printf("\n=== HYBRID G6K (132 SIGS) -> TOP-K + DUAL-LATTICE PREDICATE (256-BIT, 3.50-BIT MSB) RESULT ===\n");
    printf("  Stage1 GPU: %.2fs | Stage2 Predicate: %.2fs (%d cands, %.2f ms/cand)\n",
           t_s1, t_s2, tested, 1000.0 * t_s2 / std::max(1, tested));
    printf("  Top-%ub Key Match: dist = %llu / 2^%u (from rank #%d, Predicate SNR=%.2f) -> %s\n",
           B1, (unsigned long long)pred_dist, B1, pred_hit_rank, pred_best_snr, (pred_dist <= 2 ? "SOLVED!" : "FAILED"));
    fflush(stdout);

    cufftDestroy(plan);
    cudaFree(d_poff); cudaFree(d_pt64); cudaFree(d_pu); cudaFree(d_buf);
    cudaFree(d_bmax); cudaFree(d_bidx); cudaFree(d_bsum);
    cudaFree(d_pk_w); cudaFree(d_pk_m2); cudaFree(d_pk_cnt);
    return 0;
}
