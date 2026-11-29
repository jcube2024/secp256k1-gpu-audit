// ============================================================================
// gpu_dual_xray.cu
// Ultra-fast GPU cuFFT Multi-Harmonic (h = 1..8) Dual-Lattice Spectral X-Ray.
//
// Reads binary stream of (int64_t T, double phi) centered dual pairs
// (sum(a_i) == 0, |T| < 2^20, phi = U / N in [0, 1)) and evaluates
// 2^21-point inverse cuFFT across all 8 harmonics h = 1..8 in ~20 ms on RTX 3050.
//
// Outputs:
//   HARM <h> SNR=<snr> PEAK_BIN=<idx> D_TOP21=<hex>
//   BEST_H <h> SNR=<snr> TIME_MS=<ms>
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cufft.h>

#define FFT_BITS 23
#define FFT_SIZE (1 << FFT_BITS)
#define FFT_MASK (FFT_SIZE - 1)

struct DualPair {
    int64_t T;
    double phi;
    float weight;
    float a_sq;
};

__global__ void scatter_phasors_kernel(
    const DualPair * __restrict__ pairs,
    int n_pairs,
    int h,
    float c_override,
    cufftComplex * __restrict__ buf
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    int64_t t_h = pairs[i].T * (int64_t)h;
    int bin = (int)(t_h & (int64_t)FFT_MASK);
    double ang = 6.283185307179586476925286766559 * (pairs[i].phi * (double)h);
    float w = (c_override > 0.0f && pairs[i].a_sq > 0.0f)
              ? expf(-c_override * pairs[i].a_sq)
              : pairs[i].weight;
    float c = (float)cos(ang) * w;
    float s = (float)sin(ang) * w;
    atomicAdd(&buf[bin].x, c);
    atomicAdd(&buf[bin].y, s);
}

__global__ void spec_stats_kernel(
    const cufftComplex * __restrict__ spec,
    int n,
    float * __restrict__ blk_max,
    int * __restrict__ blk_idx,
    double * __restrict__ blk_sum2
) {
    __shared__ float s_max[256];
    __shared__ int s_idx[256];
    __shared__ double s_sum2[256];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    float my_max = 0.0f;
    int my_idx = 0;
    double my_s2 = 0.0;

    for (int i = gid; i < n; i += blockDim.x * gridDim.x) {
        float re = spec[i].x;
        float im = spec[i].y;
        float mag2 = re * re + im * im;
        float mag = sqrtf(mag2);
        my_s2 += (double)mag2;
        if (mag > my_max) {
            my_max = mag;
            my_idx = i;
        }
    }
    s_max[tid] = my_max;
    s_idx[tid] = my_idx;
    s_sum2[tid] = my_s2;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_max[tid + s] > s_max[tid]) {
                s_max[tid] = s_max[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
            s_sum2[tid] += s_sum2[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_max[blockIdx.x] = s_max[0];
        blk_idx[blockIdx.x] = s_idx[0];
        blk_sum2[blockIdx.x] = s_sum2[0];
    }
}

__global__ void store_norm_power_kernel(
    const cufftComplex * __restrict__ spec,
    int n,
    float inv_mean_p,
    float * __restrict__ out_p
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float re = spec[i].x;
    float im = spec[i].y;
    out_p[i] = (re * re + im * im) * inv_mean_p;
}

__global__ void scatter_clean_kernel(
    const DualPair * __restrict__ pairs,
    int n_pairs,
    double theta1,
    double a1_re,
    double a1_im,
    cufftComplex * __restrict__ buf
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    int64_t t1 = pairs[i].T;
    int bin = (int)(t1 & (int64_t)FFT_MASK);
    const double TWO_PI = 6.283185307179586476925286766559;
    double w = (double)pairs[i].weight;
    double ang_obs = TWO_PI * pairs[i].phi;
    double obs_re = cos(ang_obs) * w;
    double obs_im = sin(ang_obs) * w;
    // Subtract dirty-beam model: A1 * w * exp(-2*pi*i * T * theta1)
    double ang_mod = -TWO_PI * ((double)t1 * theta1);
    double m_c = cos(ang_mod);
    double m_s = sin(ang_mod);
    double mod_re = w * (a1_re * m_c - a1_im * m_s);
    double mod_im = w * (a1_re * m_s + a1_im * m_c);
    atomicAdd(&buf[bin].x, (float)(obs_re - mod_re));
    atomicAdd(&buf[bin].y, (float)(obs_im - mod_im));
}

__global__ void ccf_mask_4h_kernel(
    const float * __restrict__ p1,
    const float * __restrict__ p2,
    const float * __restrict__ p3,
    const float * __restrict__ p4,
    float w1, float w2, float w3, float w4,
    int n,
    float * __restrict__ e_out,
    float * __restrict__ blk_max,
    int * __restrict__ blk_idx,
    double * __restrict__ blk_sum
) {
    __shared__ float s_max[256];
    __shared__ int s_idx[256];
    __shared__ double s_sum[256];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    float my_max = 0.0f;
    int my_idx = 0;
    double my_s = 0.0;
    for (int i = gid; i < n; i += blockDim.x * gridDim.x) {
        // Because scatter_phasors_kernel places h*T at bin (h*T)&mask, all harmonics h=1..4
        // peak at the EXACT same output index i (HARPS/ESPRESSO-style CCF mask)!
        float e = (w1 > 0.0f ? w1 * p1[i] : 0.0f)
                + (w2 > 0.0f ? w2 * p2[i] : 0.0f)
                + (w3 > 0.0f ? w3 * p3[i] : 0.0f)
                + (w4 > 0.0f && p4 ? w4 * p4[i] : 0.0f);
        e_out[i] = e;
        my_s += (double)e;
        if (e > my_max) {
            my_max = e;
            my_idx = i;
        }
    }
    s_max[tid] = my_max;
    s_idx[tid] = my_idx;
    s_sum[tid] = my_s;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_max[tid + s] > s_max[tid]) {
                s_max[tid] = s_max[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_max[blockIdx.x] = s_max[0];
        blk_idx[blockIdx.x] = s_idx[0];
        blk_sum[blockIdx.x] = s_sum[0];
    }
}

__global__ void horne_accum_kernel(
    const cufftComplex * __restrict__ spec,
    int n,
    float alpha_inv_mean_p,
    float * __restrict__ horne_buf
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float re = spec[i].x;
    float im = spec[i].y;
    horne_buf[i] += (re * re + im * im) * alpha_inv_mean_p;
}

__global__ void horne_stats_kernel(
    const float * __restrict__ horne_buf,
    int n,
    float * __restrict__ blk_max,
    int * __restrict__ blk_idx,
    double * __restrict__ blk_sum
) {
    __shared__ float s_max[256];
    __shared__ int s_idx[256];
    __shared__ double s_sum[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    float my_max = 0.0f;
    int my_idx = 0;
    double my_s = 0.0;
    for (int i = gid; i < n; i += blockDim.x * gridDim.x) {
        float e = horne_buf[i];
        my_s += (double)e;
        if (e > my_max) { my_max = e; my_idx = i; }
    }
    s_max[tid] = my_max; s_idx[tid] = my_idx; s_sum[tid] = my_s;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_max[tid + s] > s_max[tid]) { s_max[tid] = s_max[tid + s]; s_idx[tid] = s_idx[tid + s]; }
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_max[blockIdx.x] = s_max[0];
        blk_idx[blockIdx.x] = s_idx[0];
        blk_sum[blockIdx.x] = s_sum[0];
    }
}

struct ProbeJob {
    std::string tag;
    std::string path;
    int max_h;
};

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <pairs.bin> [max_h=8]\n       %s --multi <tag:file:max_h> [...]\n", argv[0], argv[0]);
        return 1;
    }

    std::vector<ProbeJob> jobs;
    std::vector<std::string> horne_prefixes;
    bool multi_mode = (strcmp(argv[1], "--multi") == 0);
    if (multi_mode) {
        for (int a = 2; a < argc; a++) {
            if (strcmp(argv[a], "--horne-prefix") == 0 && a + 1 < argc) {
                horne_prefixes.push_back(argv[++a]);
                continue;
            }
            std::string s = argv[a];
            size_t c1 = s.find(':');
            size_t c2 = s.rfind(':');
            if (c1 == std::string::npos || c2 == c1) continue;
            ProbeJob job;
            job.tag = s.substr(0, c1);
            job.path = s.substr(c1 + 1, c2 - c1 - 1);
            job.max_h = atoi(s.substr(c2 + 1).c_str());
            if (job.max_h < 1) job.max_h = 1;
            if (job.max_h > 8) job.max_h = 8;
            jobs.push_back(job);
        }
    } else {
        int mh = (argc > 2) ? atoi(argv[2]) : 8;
        if (mh < 1) mh = 1;
        if (mh > 8) mh = 8;
        jobs.push_back({"DEFAULT", argv[1], mh});
    }
    if (jobs.empty()) return 1;

    auto t0 = std::chrono::high_resolution_clock::now();

    cufftComplex *d_buf = nullptr;
    const int STATS_BLOCKS = 256;
    float *d_bmax = nullptr;
    int *d_bidx = nullptr;
    double *d_bsum2 = nullptr;
    float *d_p[4] = {nullptr, nullptr, nullptr, nullptr};
    float *d_esum = nullptr;
    std::vector<float*> d_hornes(horne_prefixes.size(), nullptr);
    std::vector<int> horne_counts(horne_prefixes.size(), 0);

    bool any_harm_sum = false;
    bool any_h4 = false;
    for (const auto &j : jobs) {
        if (j.max_h >= 3) any_harm_sum = true;
        if (j.max_h >= 4) any_h4 = true;
    }

    cudaMalloc(&d_buf, (size_t)FFT_SIZE * sizeof(cufftComplex));
    cudaMalloc(&d_bmax, STATS_BLOCKS * sizeof(float));
    cudaMalloc(&d_bidx, STATS_BLOCKS * sizeof(int));
    cudaMalloc(&d_bsum2, STATS_BLOCKS * sizeof(double));
    if (any_harm_sum) {
        int np = any_h4 ? 4 : 3;
        for (int k = 0; k < np; k++) cudaMalloc(&d_p[k], (size_t)FFT_SIZE * sizeof(float));
        cudaMalloc(&d_esum, (size_t)FFT_SIZE * sizeof(float));
    }
    for (size_t hi = 0; hi < horne_prefixes.size(); hi++) {
        cudaMalloc(&d_hornes[hi], (size_t)FFT_SIZE * sizeof(float));
        cudaMemset(d_hornes[hi], 0, (size_t)FFT_SIZE * sizeof(float));
    }

    cufftHandle plan;
    cufftPlan1d(&plan, FFT_SIZE, CUFFT_C2C, 1);

    std::vector<float> h_bmax(STATS_BLOCKS);
    std::vector<int> h_bidx(STATS_BLOCKS);
    std::vector<double> h_bsum2(STATS_BLOCKS);

    DualPair *d_pairs = nullptr;
    int d_pairs_cap = 0;

    for (const auto &job : jobs) {
        if (multi_mode) printf("PROBE %s\n", job.tag.c_str());
        FILE *fp = fopen(job.path.c_str(), "rb");
        if (!fp) {
            printf("BEST_H 1 SNR=0.00 PEAK_BIN=0 PAIRS=0 TIME_MS=0.0\n");
            continue;
        }
        fseek(fp, 0, SEEK_END);
        long fsz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        int n_pairs = (int)(fsz / (long)sizeof(DualPair));
        if (n_pairs < 16) {
            fclose(fp);
            printf("BEST_H 1 SNR=0.00 PEAK_BIN=0 PAIRS=%d TIME_MS=0.0\n", n_pairs);
            continue;
        }
        std::vector<DualPair> h_pairs(n_pairs);
        size_t rd = fread(h_pairs.data(), sizeof(DualPair), n_pairs, fp);
        fclose(fp);
        if ((int)rd != n_pairs) n_pairs = (int)rd;

        if (n_pairs > d_pairs_cap) {
            if (d_pairs) cudaFree(d_pairs);
            d_pairs_cap = n_pairs + 4096;
            cudaMalloc(&d_pairs, (size_t)d_pairs_cap * sizeof(DualPair));
        }
        cudaMemcpy(d_pairs, h_pairs.data(), (size_t)n_pairs * sizeof(DualPair), cudaMemcpyHostToDevice);

        int max_h = job.max_h;
        int best_h = 1, best_bin = 0;
        double best_snr = 0.0;
        double h1_snr = 0.0, h1_sub = 0.0;

        for (int h = 1; h <= max_h; h++) {
            cudaMemset(d_buf, 0, (size_t)FFT_SIZE * sizeof(cufftComplex));
            int grid = (n_pairs + 255) / 256;
            scatter_phasors_kernel<<<grid, 256>>>(d_pairs, n_pairs, h, 0.0f, d_buf);
            cufftExecC2C(plan, d_buf, d_buf, CUFFT_INVERSE);
            spec_stats_kernel<<<STATS_BLOCKS, 256>>>(d_buf, FFT_SIZE, d_bmax, d_bidx, d_bsum2);

            cudaMemcpy(h_bmax.data(), d_bmax, STATS_BLOCKS * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_bidx.data(), d_bidx, STATS_BLOCKS * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_bsum2.data(), d_bsum2, STATS_BLOCKS * sizeof(double), cudaMemcpyDeviceToHost);

            float gmax = 0.0f;
            int gidx = 0;
            double gsum2 = 0.0;
            for (int b = 0; b < STATS_BLOCKS; b++) {
                gsum2 += h_bsum2[b];
                if (h_bmax[b] > gmax) {
                    gmax = h_bmax[b];
                    gidx = h_bidx[b];
                }
            }
            double rms = sqrt(gsum2 / (double)FFT_SIZE) + 1e-12;
            double snr = (double)gmax / rms;
            if (max_h >= 3 && h <= (any_h4 ? 4 : 3)) {
                float inv_mp = (float)((double)FFT_SIZE / (gsum2 + 1e-12));
                store_norm_power_kernel<<<(FFT_SIZE + 255) / 256, 256>>>(d_buf, FFT_SIZE, inv_mp, d_p[h - 1]);
            }
            // Horne 1986 2D window / full-256b shift stacking (inverse-variance weighting)
            if (h == 1 && n_pairs >= 64) {
                for (size_t hi = 0; hi < horne_prefixes.size(); hi++) {
                    if (job.tag.rfind(horne_prefixes[hi], 0) == 0) {
                        float alpha = (snr < 25.0) ? 1.0f : 0.25f;
                        float alpha_inv_mp = alpha * (float)((double)FFT_SIZE / (gsum2 + 1e-12));
                        horne_accum_kernel<<<(FFT_SIZE + 255) / 256, 256>>>(d_buf, FFT_SIZE, alpha_inv_mp, d_hornes[hi]);
                        horne_counts[hi]++;
                    }
                }
            }

            cufftComplex c_m1, c_0, c_p1;
            int idx_m1 = (gidx - 1) & FFT_MASK;
            int idx_p1 = (gidx + 1) & FFT_MASK;
            cudaMemcpy(&c_m1, d_buf + idx_m1, sizeof(cufftComplex), cudaMemcpyDeviceToHost);
            cudaMemcpy(&c_0,  d_buf + gidx,   sizeof(cufftComplex), cudaMemcpyDeviceToHost);
            cudaMemcpy(&c_p1, d_buf + idx_p1, sizeof(cufftComplex), cudaMemcpyDeviceToHost);
            double y_m1 = hypot((double)c_m1.x, (double)c_m1.y);
            double y_0  = hypot((double)c_0.x,  (double)c_0.y);
            double y_p1 = hypot((double)c_p1.x, (double)c_p1.y);
            double denom = (y_m1 - 2.0 * y_0 + y_p1);
            double delta = (fabs(denom) > 1e-12) ? (0.5 * (y_m1 - y_p1) / denom) : 0.0;
            if (delta > 0.5) delta = 0.5;
            if (delta < -0.5) delta = -0.5;
            double sub_bin = (double)gidx + delta;
            if (sub_bin < 0.0) sub_bin += (double)FFT_SIZE;
            if (sub_bin >= (double)FFT_SIZE) sub_bin -= (double)FFT_SIZE;

            if (h == 1) { h1_snr = snr; h1_sub = sub_bin; }
            printf("HARM %d SNR=%.3f PEAK_BIN=%d SUB_BIN=%.4f\n", h, snr, gidx, sub_bin);
            if (snr > best_snr) {
                best_snr = snr;
                best_h = h;
                best_bin = gidx;
            }
        }

        // HARPS/ESPRESSO Adaptive CCF Harmonic Masks: SHARP (h1..4), DEEP (h1+0.15*h2), EVEN (h2+0.5*h4)
        if (max_h >= 3) {
            auto run_ccf_mask = [&](const char *label, float w1, float w2, float w3, float w4) {
                ccf_mask_4h_kernel<<<STATS_BLOCKS, 256>>>(
                    d_p[0], d_p[1], d_p[2], (max_h >= 4 ? d_p[3] : nullptr),
                    w1, w2, w3, w4, FFT_SIZE, d_esum, d_bmax, d_bidx, d_bsum2
                );
                cudaMemcpy(h_bmax.data(), d_bmax, STATS_BLOCKS * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_bidx.data(), d_bidx, STATS_BLOCKS * sizeof(int), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_bsum2.data(), d_bsum2, STATS_BLOCKS * sizeof(double), cudaMemcpyDeviceToHost);
                float emax = 0.0f; int eidx = 0; double esum = 0.0;
                for (int b = 0; b < STATS_BLOCKS; b++) {
                    esum += h_bsum2[b];
                    if (h_bmax[b] > emax) { emax = h_bmax[b]; eidx = h_bidx[b]; }
                }
                double mean_e = esum / (double)FFT_SIZE + 1e-12;
                double hs_snr = sqrt((double)emax / mean_e);
                float e_m1 = 0.0f, e_0 = 0.0f, e_p1 = 0.0f;
                cudaMemcpy(&e_m1, d_esum + ((eidx - 1) & FFT_MASK), sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(&e_0,  d_esum + eidx,                    sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(&e_p1, d_esum + ((eidx + 1) & FFT_MASK), sizeof(float), cudaMemcpyDeviceToHost);
                double d_hs = (double)e_m1 - 2.0 * (double)e_0 + (double)e_p1;
                double dlt = (fabs(d_hs) > 1e-12) ? (0.5 * ((double)e_m1 - (double)e_p1) / d_hs) : 0.0;
                if (dlt > 0.5) dlt = 0.5;
                if (dlt < -0.5) dlt = -0.5;
                double hs_sub = (double)eidx + dlt;
                if (hs_sub < 0.0) hs_sub += (double)FFT_SIZE;
                if (hs_sub >= (double)FFT_SIZE) hs_sub -= (double)FFT_SIZE;
                printf("%s SNR=%.3f PEAK_BIN=%d SUB_BIN=%.4f\n", label, hs_snr, eidx, hs_sub);
            };
            run_ccf_mask("HARM_SUM", 1.0f, 0.50f, 0.25f, (max_h >= 4 ? 0.125f : 0.0f));
            run_ccf_mask("CCF_DEEP", 1.0f, 0.15f, 0.0f,  0.0f);
            if (max_h >= 4) {
                run_ccf_mask("CCF_EVEN", 0.0f, 1.0f, 0.0f, 0.50f);
            }
        }

        // 1-Step Hogbom CLEAN (dirty-beam subtraction in (u,v)-plane to expose hidden 2nd key/signal)
        if (h1_snr >= 5.4) {
            const double TWO_PI = 6.283185307179586476925286766559;
            double theta1 = h1_sub / (double)FFT_SIZE;
            double sum_re = 0.0, sum_im = 0.0, sum_w2 = 0.0;
            for (int i = 0; i < n_pairs; i++) {
                double w = (double)h_pairs[i].weight;
                double w2 = w * w;
                double ang = TWO_PI * (h_pairs[i].phi + (double)h_pairs[i].T * theta1);
                sum_re += w2 * cos(ang);
                sum_im += w2 * sin(ang);
                sum_w2 += w2;
            }
            double inv_w2 = (sum_w2 > 1e-12) ? (1.0 / sum_w2) : 0.0;
            double a1_re = sum_re * inv_w2;
            double a1_im = sum_im * inv_w2;

            cudaMemset(d_buf, 0, (size_t)FFT_SIZE * sizeof(cufftComplex));
            int grid = (n_pairs + 255) / 256;
            scatter_clean_kernel<<<grid, 256>>>(d_pairs, n_pairs, theta1, a1_re, a1_im, d_buf);
            cufftExecC2C(plan, d_buf, d_buf, CUFFT_INVERSE);
            spec_stats_kernel<<<STATS_BLOCKS, 256>>>(d_buf, FFT_SIZE, d_bmax, d_bidx, d_bsum2);
            cudaMemcpy(h_bmax.data(), d_bmax, STATS_BLOCKS * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_bidx.data(), d_bidx, STATS_BLOCKS * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_bsum2.data(), d_bsum2, STATS_BLOCKS * sizeof(double), cudaMemcpyDeviceToHost);
            float cmax = 0.0f; int cidx = 0; double csum2 = 0.0;
            for (int b = 0; b < STATS_BLOCKS; b++) {
                csum2 += h_bsum2[b];
                if (h_bmax[b] > cmax) { cmax = h_bmax[b]; cidx = h_bidx[b]; }
            }
            double crms = sqrt(csum2 / (double)FFT_SIZE) + 1e-12;
            double csnr = (double)cmax / crms;
            cufftComplex c_m1, c_0, c_p1;
            cudaMemcpy(&c_m1, d_buf + ((cidx - 1) & FFT_MASK), sizeof(cufftComplex), cudaMemcpyDeviceToHost);
            cudaMemcpy(&c_0,  d_buf + cidx,                    sizeof(cufftComplex), cudaMemcpyDeviceToHost);
            cudaMemcpy(&c_p1, d_buf + ((cidx + 1) & FFT_MASK), sizeof(cufftComplex), cudaMemcpyDeviceToHost);
            double y_m1 = hypot((double)c_m1.x, (double)c_m1.y);
            double y_0  = hypot((double)c_0.x,  (double)c_0.y);
            double y_p1 = hypot((double)c_p1.x, (double)c_p1.y);
            double denom = (y_m1 - 2.0 * y_0 + y_p1);
            double delta = (fabs(denom) > 1e-12) ? (0.5 * (y_m1 - y_p1) / denom) : 0.0;
            if (delta > 0.5) delta = 0.5;
            if (delta < -0.5) delta = -0.5;
            double csub = (double)cidx + delta;
            if (csub < 0.0) csub += (double)FFT_SIZE;
            if (csub >= (double)FFT_SIZE) csub -= (double)FFT_SIZE;
            printf("CLEAN_RES SNR=%.3f PEAK_BIN=%d SUB_BIN=%.4f\n", csnr, cidx, csub);
        }

        // Adaptive Neyman-Pearson Deep Matched-Filter (c = pi^2 / (6 * 4^4) = 0.00642 for 4-bit leaks)
        if (max_h >= 3 && h_pairs[0].a_sq > 0.0f) {
            cudaMemset(d_buf, 0, (size_t)FFT_SIZE * sizeof(cufftComplex));
            int grid = (n_pairs + 255) / 256;
            scatter_phasors_kernel<<<grid, 256>>>(d_pairs, n_pairs, 1, 0.00642f, d_buf);
            cufftExecC2C(plan, d_buf, d_buf, CUFFT_INVERSE);
            spec_stats_kernel<<<STATS_BLOCKS, 256>>>(d_buf, FFT_SIZE, d_bmax, d_bidx, d_bsum2);
            cudaMemcpy(h_bmax.data(), d_bmax, STATS_BLOCKS * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_bidx.data(), d_bidx, STATS_BLOCKS * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_bsum2.data(), d_bsum2, STATS_BLOCKS * sizeof(double), cudaMemcpyDeviceToHost);
            float dmax = 0.0f; int didx = 0; double dsum2 = 0.0;
            for (int b = 0; b < STATS_BLOCKS; b++) {
                dsum2 += h_bsum2[b];
                if (h_bmax[b] > dmax) { dmax = h_bmax[b]; didx = h_bidx[b]; }
            }
            double drms = sqrt(dsum2 / (double)FFT_SIZE) + 1e-12;
            double dsnr = (double)dmax / drms;
            cufftComplex c_m1, c_0, c_p1;
            cudaMemcpy(&c_m1, d_buf + ((didx - 1) & FFT_MASK), sizeof(cufftComplex), cudaMemcpyDeviceToHost);
            cudaMemcpy(&c_0,  d_buf + didx,                    sizeof(cufftComplex), cudaMemcpyDeviceToHost);
            cudaMemcpy(&c_p1, d_buf + ((didx + 1) & FFT_MASK), sizeof(cufftComplex), cudaMemcpyDeviceToHost);
            double y_m1 = hypot((double)c_m1.x, (double)c_m1.y);
            double y_0  = hypot((double)c_0.x,  (double)c_0.y);
            double y_p1 = hypot((double)c_p1.x, (double)c_p1.y);
            double denom = (y_m1 - 2.0 * y_0 + y_p1);
            double delta = (fabs(denom) > 1e-12) ? (0.5 * (y_m1 - y_p1) / denom) : 0.0;
            if (delta > 0.5) delta = 0.5;
            if (delta < -0.5) delta = -0.5;
            double dsub = (double)didx + delta;
            if (dsub < 0.0) dsub += (double)FFT_SIZE;
            if (dsub >= (double)FFT_SIZE) dsub -= (double)FFT_SIZE;
            printf("DEEP_MF SNR=%.3f PEAK_BIN=%d SUB_BIN=%.4f\n", dsnr, didx, dsub);
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("BEST_H %d SNR=%.3f PEAK_BIN=%d PAIRS=%d TIME_MS=%.1f\n", best_h, best_snr, best_bin, n_pairs, ms);
    }

    // Emit Horne 1986 Stack summaries for every active prefix with >= 2 accumulated probes
    for (size_t hi = 0; hi < horne_prefixes.size(); hi++) {
        if (!d_hornes[hi] || horne_counts[hi] < 2) continue;
        horne_stats_kernel<<<STATS_BLOCKS, 256>>>(d_hornes[hi], FFT_SIZE, d_bmax, d_bidx, d_bsum2);
        cudaMemcpy(h_bmax.data(), d_bmax, STATS_BLOCKS * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bidx.data(), d_bidx, STATS_BLOCKS * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bsum2.data(), d_bsum2, STATS_BLOCKS * sizeof(double), cudaMemcpyDeviceToHost);
        float hmax = 0.0f; int hidx = 0; double hsum = 0.0;
        for (int b = 0; b < STATS_BLOCKS; b++) {
            hsum += h_bsum2[b];
            if (h_bmax[b] > hmax) { hmax = h_bmax[b]; hidx = h_bidx[b]; }
        }
        double hmean = hsum / (double)FFT_SIZE + 1e-12;
        double hsnr = sqrt((double)hmax / hmean);
        float e_m1 = 0.0f, e_0 = 0.0f, e_p1 = 0.0f;
        cudaMemcpy(&e_m1, d_hornes[hi] + ((hidx - 1) & FFT_MASK), sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&e_0,  d_hornes[hi] + hidx,                    sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&e_p1, d_hornes[hi] + ((hidx + 1) & FFT_MASK), sizeof(float), cudaMemcpyDeviceToHost);
        double d_h = (double)e_m1 - 2.0 * (double)e_0 + (double)e_p1;
        double dlt = (fabs(d_h) > 1e-12) ? (0.5 * ((double)e_m1 - (double)e_p1) / d_h) : 0.0;
        if (dlt > 0.5) dlt = 0.5;
        if (dlt < -0.5) dlt = -0.5;
        double hsub = (double)hidx + dlt;
        if (hsub < 0.0) hsub += (double)FFT_SIZE;
        if (hsub >= (double)FFT_SIZE) hsub -= (double)FFT_SIZE;
        printf("HORNE_STACK PREFIX=%s WINDOWS=%d SNR=%.3f PEAK_BIN=%d SUB_BIN=%.4f\n",
               horne_prefixes[hi].c_str(), horne_counts[hi], hsnr, hidx, hsub);
    }

    cufftDestroy(plan);
    if (d_pairs) cudaFree(d_pairs);
    cudaFree(d_buf);
    cudaFree(d_bmax); cudaFree(d_bidx); cudaFree(d_bsum2);
    if (any_harm_sum) {
        int np = any_h4 ? 4 : 3;
        for (int k = 0; k < np; k++) if (d_p[k]) cudaFree(d_p[k]);
        cudaFree(d_esum);
    }
    for (float *dh : d_hornes) if (dh) cudaFree(dh);
    return 0;
}
