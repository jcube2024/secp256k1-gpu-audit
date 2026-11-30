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
#include <algorithm>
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

struct OmpModel {
    int k;
    double theta[4];
    double a_re[4];
    double a_im[4];
};

__global__ void scatter_omp_kernel(
    const DualPair * __restrict__ pairs,
    int n_pairs,
    OmpModel model,
    cufftComplex * __restrict__ buf
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    int64_t t1 = pairs[i].T;
    int bin = (int)(t1 & (int64_t)FFT_MASK);
    const double TWO_PI = 6.283185307179586476925286766559;
    double w = (double)pairs[i].weight;
    double ang_obs = TWO_PI * pairs[i].phi;
    double res_re = cos(ang_obs) * w;
    double res_im = sin(ang_obs) * w;
    // Subtract joint Compressed-Sensing OMP dirty-beam model across all k detected peaks
    for (int m = 0; m < model.k; m++) {
        double ang_m = -TWO_PI * ((double)t1 * model.theta[m]);
        double mc = cos(ang_m);
        double ms = sin(ang_m);
        res_re -= w * (model.a_re[m] * mc - model.a_im[m] * ms);
        res_im -= w * (model.a_re[m] * ms + model.a_im[m] * mc);
    }
    atomicAdd(&buf[bin].x, (float)res_re);
    atomicAdd(&buf[bin].y, (float)res_im);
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
        int best_h = 1, best_bin = 0, h1_bin = 0;
        int top_bins[4] = {0, 0, 0, 0};
        double top_snrs[4] = {0.0, 0.0, 0.0, 0.0};
        int n_top = 0;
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

            if (h == 1) {
                h1_snr = snr; h1_sub = sub_bin; h1_bin = gidx;
                // Extract Top-4 distinct candidate peaks (>=64 bins apart) from block maxima at zero GPU cost
                std::vector<std::pair<float, int>> blk_p(STATS_BLOCKS);
                for (int b = 0; b < STATS_BLOCKS; b++) blk_p[b] = {h_bmax[b], h_bidx[b]};
                std::sort(blk_p.begin(), blk_p.end(), [](const std::pair<float,int>& a, const std::pair<float,int>& b){ return a.first > b.first; });
                n_top = 0;
                for (int b = 0; b < STATS_BLOCKS && n_top < 4; b++) {
                    int cbin = blk_p[b].second;
                    bool far_ok = true;
                    for (int t = 0; t < n_top; t++) {
                        int d_b = abs(cbin - top_bins[t]);
                        if (d_b > FFT_SIZE / 2) d_b = FFT_SIZE - d_b;
                        if (d_b < 64) { far_ok = false; break; }
                    }
                    if (far_ok) {
                        top_bins[n_top] = cbin;
                        top_snrs[n_top] = (double)blk_p[b].first / rms;
                        n_top++;
                    }
                }
                if (max_h >= 4) {
                    for (int t = 0; t < n_top; t++) {
                        printf("CAND_BIN %d BIN=%d SNR=%.3f\n", t, top_bins[t], top_snrs[t]);
                    }
                }
            }
            printf("HARM %d SNR=%.3f PEAK_BIN=%d SUB_BIN=%.4f\n", h, snr, gidx, sub_bin);
            // Export 33-bin spectral patches aligned at (h * top_bins[c]) for Top-4 Multi-Peak 1D-CNN
            if (max_h >= 4 && h <= 8) {
                for (int c = 0; c < n_top; c++) {
                    int p_center = (int)(((long long)h * (long long)top_bins[c]) & (long long)FFT_MASK);
                    cufftComplex patch_c[33];
                    if (p_center >= 16 && p_center + 16 < FFT_SIZE) {
                        cudaMemcpy(patch_c, d_buf + (p_center - 16), 33 * sizeof(cufftComplex), cudaMemcpyDeviceToHost);
                    } else {
                        for (int pi = 0; pi < 33; pi++) {
                            int idx_p = (p_center + pi - 16) & FFT_MASK;
                            cudaMemcpy(&patch_c[pi], d_buf + idx_p, sizeof(cufftComplex), cudaMemcpyDeviceToHost);
                        }
                    }
                    if (c == 0) {
                        printf("PATCH_H %d", h);
                        for (int pi = 0; pi < 33; pi++) printf(" %.3f", hypot((double)patch_c[pi].x, (double)patch_c[pi].y) / rms);
                        printf("\n");
                    }
                    printf("PATCH_C %d %d", c, h);
                    for (int pi = 0; pi < 33; pi++) printf(" %.3f", hypot((double)patch_c[pi].x, (double)patch_c[pi].y) / rms);
                    printf("\n");
                }
            }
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

        // Multi-Step Compressed Sensing OMP (up to K=4 simultaneous peaks via joint complex Gram solve)
        if (h1_snr >= 5.4) {
            const double TWO_PI = 6.283185307179586476925286766559;
            OmpModel omp = {};
            omp.k = 1;
            omp.theta[0] = h1_sub / (double)FFT_SIZE;

            for (int step = 0; step < 4; step++) {
                int K = omp.k;
                // Build K x K Hermitian Gram matrix G and RHS b: G[p,q] = sum w^2 exp(2pi i T (theta_p - theta_q))
                double G_re[4][4] = {}, G_im[4][4] = {}, b_re[4] = {}, b_im[4] = {};
                for (int i = 0; i < n_pairs; i++) {
                    double w2 = (double)h_pairs[i].weight * (double)h_pairs[i].weight;
                    double t_d = (double)h_pairs[i].T;
                    double phi_i = h_pairs[i].phi;
                    double pc[4], ps[4];
                    for (int p = 0; p < K; p++) {
                        double ang = TWO_PI * (t_d * omp.theta[p]);
                        pc[p] = cos(ang);
                        ps[p] = sin(ang);
                        double ab = TWO_PI * (phi_i + t_d * omp.theta[p]);
                        b_re[p] += w2 * cos(ab);
                        b_im[p] += w2 * sin(ab);
                    }
                    for (int p = 0; p < K; p++) {
                        for (int q = 0; q < K; q++) {
                            // exp(i*(ang_p - ang_q)) = (pc[p]+i*ps[p])*(pc[q]-i*ps[q])
                            G_re[p][q] += w2 * (pc[p] * pc[q] + ps[p] * ps[q]);
                            G_im[p][q] += w2 * (ps[p] * pc[q] - pc[p] * ps[q]);
                        }
                    }
                }
                // Solve K x K complex linear system via Gauss-Jordan (tiny K <= 4)
                double A_re[4][5] = {}, A_im[4][5] = {};
                for (int p = 0; p < K; p++) {
                    for (int q = 0; q < K; q++) { A_re[p][q] = G_re[p][q]; A_im[p][q] = G_im[p][q]; }
                    A_re[p][K] = b_re[p]; A_im[p][K] = b_im[p];
                    A_re[p][p] += 1e-12;
                }
                for (int p = 0; p < K; p++) {
                    double piv_r = A_re[p][p], piv_i = A_im[p][p];
                    double mag2 = piv_r * piv_r + piv_i * piv_i + 1e-30;
                    double inv_r = piv_r / mag2, inv_i = -piv_i / mag2;
                    for (int q = p; q <= K; q++) {
                        double tr = A_re[p][q] * inv_r - A_im[p][q] * inv_i;
                        double ti = A_re[p][q] * inv_i + A_im[p][q] * inv_r;
                        A_re[p][q] = tr; A_im[p][q] = ti;
                    }
                    for (int r = 0; r < K; r++) {
                        if (r == p) continue;
                        double fr = A_re[r][p], fi = A_im[r][p];
                        for (int q = p; q <= K; q++) {
                            A_re[r][q] -= (fr * A_re[p][q] - fi * A_im[p][q]);
                            A_im[r][q] -= (fr * A_im[p][q] + fi * A_re[p][q]);
                        }
                    }
                }
                for (int p = 0; p < K; p++) { omp.a_re[p] = A_re[p][K]; omp.a_im[p] = A_im[p][K]; }

                cudaMemset(d_buf, 0, (size_t)FFT_SIZE * sizeof(cufftComplex));
                int grid = (n_pairs + 255) / 256;
                scatter_omp_kernel<<<grid, 256>>>(d_pairs, n_pairs, omp, d_buf);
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
                if (step == 0) {
                    printf("CLEAN_RES SNR=%.3f PEAK_BIN=%d SUB_BIN=%.4f\n", csnr, cidx, csub);
                }
                if (csnr < 5.4 || omp.k >= 4) break;
                printf("OMP_PEAK %d SNR=%.3f PEAK_BIN=%d SUB_BIN=%.4f\n", omp.k + 1, csnr, cidx, csub);
                omp.theta[omp.k++] = csub / (double)FFT_SIZE;
            }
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
