// ============================================================================
// cdiv_ransac_lll_gpu.cu
// Batched GPU RANSAC-LLL for 256-bit secp256k1 C-Divisor (2^20 <= C < 2^64)
// with UNKNOWN common remainder r_0, ZERO MSB leakage, and 10-50% outliers.
//
// Architecture:
//   - 1 Warp (32 threads, D <= 20 active lanes) = 1 independent RANSAC lattice.
//   - Column-parallel LLL: lane c owns column c of B[D][D] (signed 320-bit,
//     5 x uint64_t) and B_star[D][D] (FP64 in registers).
//   - ZERO warp divergence: all lanes share (k, j, q, swap) decisions.
//   - In-kernel Zero-Knowledge consensus predicate: checks anchor remainder
//     r0_est = ((u_a + t_a * d_cand) mod N) mod C across all m_tot signatures.
// ============================================================================

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <secp256k1.h>

#define MAX_D 20

// secp256k1 group order N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
// 2^256 - N = 0x14551231950B75FC4402DA1732FC9BEBF
#define N_L0 0xBFD25E8CD0364141ULL
#define N_L1 0xBAAEDCE6AF48A03BULL
#define N_L2 0xFFFFFFFFFFFFFFFEULL
#define N_L3 0xFFFFFFFFFFFFFFFFULL

// N_COMP = 2^256 - N (fits in 129 bits: 3 limbs, top limb = 1)
#define NC_L0 0x402DA1732FC9BEBFULL
#define NC_L1 0x4551231950B75FC4ULL
#define NC_L2 0x0000000000000001ULL

struct u256 {
    uint64_t v[4];
};

// Signed 320-bit two's complement integer (5 x uint64_t, range [-2^319, 2^319-1])
struct i320 {
    uint64_t v[5];
};

// ---------------- Host/Device 256-bit mod N helpers ----------------

__host__ __device__ __forceinline__ bool u256_gte_N(const u256 &a) {
    if (a.v[3] != N_L3) return a.v[3] > N_L3;
    if (a.v[2] != N_L2) return a.v[2] > N_L2;
    if (a.v[1] != N_L1) return a.v[1] > N_L1;
    return a.v[0] >= N_L0;
}

__host__ __device__ __forceinline__ uint64_t u256_add_raw(u256 &r, const u256 &a, const u256 &b) {
    unsigned __int128 c = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        c += (unsigned __int128)a.v[i] + b.v[i];
        r.v[i] = (uint64_t)c;
        c >>= 64;
    }
    return (uint64_t)c;
}

__host__ __device__ __forceinline__ uint64_t u256_sub_raw(u256 &r, const u256 &a, const u256 &b) {
    unsigned __int128 borrow = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        unsigned __int128 diff = (unsigned __int128)a.v[i] - b.v[i] - borrow;
        r.v[i] = (uint64_t)diff;
        borrow = (diff >> 127) & 1;
    }
    return (uint64_t)borrow;
}

__host__ __device__ __forceinline__ void u256_add_mod_N(u256 &r, const u256 &a, const u256 &b) {
    u256 s;
    uint64_t c = u256_add_raw(s, a, b);
    if (c || u256_gte_N(s)) {
        u256 nv = {{N_L0, N_L1, N_L2, N_L3}};
        u256_sub_raw(r, s, nv);
    } else {
        r = s;
    }
}

__host__ __device__ __forceinline__ void u256_sub_mod_N(u256 &r, const u256 &a, const u256 &b) {
    u256 d;
    uint64_t bw = u256_sub_raw(d, a, b);
    if (bw) {
        u256 nv = {{N_L0, N_L1, N_L2, N_L3}};
        u256_add_raw(r, d, nv);
    } else {
        r = d;
    }
}

// Reduce 512-bit product (8 x uint64_t) modulo secp256k1 order N
// Uses 2^256 == NC (129 bits) twice.
__host__ __device__ __forceinline__ void u512_mod_N(u256 &r, const uint64_t prod[8]) {
    // Step 1: prod[0..3] + prod[4..7] * NC -> fits in 6 limbs (<= 386 bits)
    uint64_t t[7] = {prod[0], prod[1], prod[2], prod[3], 0, 0, 0};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint64_t hi = prod[4 + i];
        unsigned __int128 c = 0;
        // * NC_L0
        c = (unsigned __int128)hi * NC_L0 + t[i];
        t[i] = (uint64_t)c;
        c >>= 64;
        // * NC_L1
        c += (unsigned __int128)hi * NC_L1 + t[i + 1];
        t[i + 1] = (uint64_t)c;
        c >>= 64;
        // * NC_L2 (= 1)
        c += (unsigned __int128)hi + t[i + 2];
        t[i + 2] = (uint64_t)c;
        c >>= 64;
        int idx = i + 3;
        while (c && idx < 7) {
            c += t[idx];
            t[idx] = (uint64_t)c;
            c >>= 64;
            idx++;
        }
    }
    // Step 2: t[0..3] + t[4..6] * NC -> fits in 5 limbs (<= 260 bits)
    uint64_t s[6] = {t[0], t[1], t[2], t[3], 0, 0};
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        uint64_t hi = t[4 + i];
        if (!hi) continue;
        unsigned __int128 c = 0;
        c = (unsigned __int128)hi * NC_L0 + s[i];
        s[i] = (uint64_t)c;
        c >>= 64;
        c += (unsigned __int128)hi * NC_L1 + s[i + 1];
        s[i + 1] = (uint64_t)c;
        c >>= 64;
        c += (unsigned __int128)hi + s[i + 2];
        s[i + 2] = (uint64_t)c;
        c >>= 64;
        int idx = i + 3;
        while (c && idx < 6) {
            c += s[idx];
            s[idx] = (uint64_t)c;
            c >>= 64;
            idx++;
        }
    }
    // Step 3: s[0..3] + s[4] * NC (s[4] <= ~16)
    uint64_t hi4 = s[4];
    u256 res = {{s[0], s[1], s[2], s[3]}};
    if (hi4) {
        unsigned __int128 c = (unsigned __int128)hi4 * NC_L0 + res.v[0];
        res.v[0] = (uint64_t)c; c >>= 64;
        c += (unsigned __int128)hi4 * NC_L1 + res.v[1];
        res.v[1] = (uint64_t)c; c >>= 64;
        c += (unsigned __int128)hi4 + res.v[2];
        res.v[2] = (uint64_t)c; c >>= 64;
        c += res.v[3];
        res.v[3] = (uint64_t)c; c >>= 64;
        while (c) {
            // Another carry out of 2^256 -> add NC
            u256 nc = {{NC_L0, NC_L1, NC_L2, 0}};
            c = u256_add_raw(res, res, nc);
        }
    }
    u256 nv = {{N_L0, N_L1, N_L2, N_L3}};
    while (u256_gte_N(res)) {
        u256_sub_raw(res, res, nv);
    }
    r = res;
}

__host__ __device__ __forceinline__ void u256_mul_mod_N(u256 &r, const u256 &a, const u256 &b) {
    uint64_t prod[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        unsigned __int128 c = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned __int128 term = (unsigned __int128)a.v[i] * b.v[j] + prod[i + j] + c;
            prod[i + j] = (uint64_t)term;
            c = term >> 64;
        }
        prod[i + 4] = (uint64_t)c;
    }
    u512_mod_N(r, prod);
}

__host__ __device__ __forceinline__ uint64_t u256_mod_u64(const u256 &a, uint64_t m) {
    if ((m & (m - 1)) == 0) return a.v[0] & (m - 1);
    unsigned __int128 rem = 0;
    #pragma unroll
    for (int i = 3; i >= 0; i--) {
        rem = (rem << 64) | a.v[i];
        rem %= m;
    }
    return (uint64_t)rem;
}

// ---------------- Signed 320-bit (i320) helpers ----------------

__device__ __forceinline__ void i320_zero(i320 &a) {
    a.v[0] = a.v[1] = a.v[2] = a.v[3] = a.v[4] = 0;
}

__device__ __forceinline__ void i320_from_u256(i320 &a, const u256 &u) {
    a.v[0] = u.v[0];
    a.v[1] = u.v[1];
    a.v[2] = u.v[2];
    a.v[3] = u.v[3];
    a.v[4] = 0;
}

__device__ __forceinline__ bool i320_is_neg(const i320 &a) {
    return (a.v[4] >> 63) != 0;
}

__device__ __forceinline__ void i320_neg(i320 &r, const i320 &a) {
    unsigned __int128 c = 1;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        c += (unsigned __int128)(~a.v[i]);
        r.v[i] = (uint64_t)c;
        c >>= 64;
    }
}

// a -= q * b  (exact 320-bit two's complement)
__device__ __forceinline__ void i320_sub_mul(i320 &a, const i320 &b, int64_t q) {
    if (q == 0) return;
    bool neg_q = (q < 0);
    uint64_t uq = neg_q ? (uint64_t)(-q) : (uint64_t)q;
    // Compute p = uq * b (mod 2^320)
    uint64_t p[5];
    unsigned __int128 c = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        c += (unsigned __int128)b.v[i] * uq;
        p[i] = (uint64_t)c;
        c >>= 64;
    }
    if (neg_q) {
        // a += p
        unsigned __int128 ca = 0;
        #pragma unroll
        for (int i = 0; i < 5; i++) {
            ca += (unsigned __int128)a.v[i] + p[i];
            a.v[i] = (uint64_t)ca;
            ca >>= 64;
        }
    } else {
        // a -= p
        unsigned __int128 bw = 0;
        #pragma unroll
        for (int i = 0; i < 5; i++) {
            unsigned __int128 diff = (unsigned __int128)a.v[i] - p[i] - bw;
            a.v[i] = (uint64_t)diff;
            bw = (diff >> 127) & 1;
        }
    }
}

// Exact-to-53-bit conversion of signed i320 to double
__device__ __forceinline__ double i320_to_double(const i320 &a) {
    bool neg = i320_is_neg(a);
    i320 mag;
    if (neg) i320_neg(mag, a);
    else mag = a;
    // Find highest non-zero limb
    double val = 0.0;
    if (mag.v[4]) {
        val = ((double)mag.v[4] * 18446744073709551616.0 + (double)mag.v[3]) * 6277101735386680763835789423207666416102355444464034512896.0; // 2^192
    } else if (mag.v[3]) {
        val = ((double)mag.v[3] * 18446744073709551616.0 + (double)mag.v[2]) * 340282366920938463463374607431768211456.0; // 2^128
    } else if (mag.v[2]) {
        val = ((double)mag.v[2] * 18446744073709551616.0 + (double)mag.v[1]) * 18446744073709551616.0; // 2^64
    } else if (mag.v[1]) {
        val = (double)mag.v[1] * 18446744073709551616.0 + (double)mag.v[0];
    } else {
        val = (double)mag.v[0];
    }
    return neg ? -val : val;
}

// Convert signed i320 to u256 mod N
__device__ __forceinline__ void i320_mod_N(u256 &out, const i320 &a) {
    bool neg = i320_is_neg(a);
    i320 mag;
    if (neg) i320_neg(mag, a);
    else mag = a;
    uint64_t p[8] = {mag.v[0], mag.v[1], mag.v[2], mag.v[3], mag.v[4], 0, 0, 0};
    u256 r;
    u512_mod_N(r, p);
    if (neg && (r.v[0] | r.v[1] | r.v[2] | r.v[3])) {
        u256 nv = {{N_L0, N_L1, N_L2, N_L3}};
        u256_sub_raw(out, nv, r);
    } else {
        out = r;
    }
}

// Check if i320 equals +1 or -1
__device__ __forceinline__ int i320_unit_sign(const i320 &a) {
    if (a.v[0] == 1ULL && (a.v[1] | a.v[2] | a.v[3] | a.v[4]) == 0ULL) return 1;
    if ((a.v[0] & a.v[1] & a.v[2] & a.v[3] & a.v[4]) == 0xFFFFFFFFFFFFFFFFULL) return -1;
    return 0;
}

// ---------------- Warp-level FP64 reduction ----------------

__device__ __forceinline__ double warp_sum_d(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

// ---------------- Constant / Global Data ----------------

__constant__ u256 c_invC;
__constant__ uint64_t c_C;
__constant__ int c_m_tot;
__constant__ int c_sub_m;      // number of differences (e.g. 16 for C=2^20)
__constant__ int c_min_cons;   // consensus threshold
__constant__ int c_weighted;   // 1 = sample via d_cdf (Toroidal weights), 0 = uniform
__constant__ int c_win_size;   // 0 = full file, >0 = sliding window size across all rows
__constant__ int c_win_stride; // sliding window step (default win_size / 2)
__constant__ double c_col_w[MAX_D];

struct Solution {
    int found;
    int draw_id;
    int match_count;
    uint64_t r0_est;
    u256 d_cand;
};

__device__ __forceinline__ uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// ============================================================================
// Main Batched RANSAC-LLL Kernel
// 1 Warp (32 threads) = 1 independent RANSAC draw & LLL reduction
// Supports arbitrarily large signature pools in global VRAM (d_t, d_u, d_cdf).
// ============================================================================
__global__ void cdiv_ransac_lll_kernel(
    const u256 * __restrict__ d_t,
    const u256 * __restrict__ d_u,
    const float * __restrict__ d_cdf,
    int total_draws,
    uint64_t base_seed,
    int max_lll_iters,
    Solution *sol,
    int *d_draws_done
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    const int m = c_sub_m;
    const int dim = m + 2;
    const double w_c = (lane < dim) ? c_col_w[lane] : 0.0;

    // Shared memory per warp: mu[MAX_D][MAX_D] + B_norm[MAX_D] + pick[MAX_D]
    extern __shared__ uint8_t smem[];
    const size_t warp_smem_bytes = (sizeof(double) * MAX_D * MAX_D + sizeof(double) * MAX_D + sizeof(int) * MAX_D);
    uint8_t *my_smem = smem + warp_in_block * warp_smem_bytes;
    double *mu_sm = (double *)my_smem;
    double *B_norm = mu_sm + MAX_D * MAX_D;
    int *pick = (int *)(B_norm + MAX_D);

    // Column-local basis B[row][lane] and GSO B_star[row][lane] in thread-local storage
    i320 B_col[MAX_D];
    double B_star[MAX_D];

    for (int draw = global_warp; draw < total_draws; draw += total_warps) {
        if (sol->found) return;

        // 1. Lane 0 samples (m + 1) distinct signature indices from [win_lo, win_hi)
        //    Supports full-file sampling AND sliding windows covering 100% of all rows!
        if (lane == 0) {
            uint64_t rng = base_seed ^ ((uint64_t)(draw + 1) * 0x9E3779B97F4A7C15ULL);
            int win_lo = 0;
            int win_hi = c_m_tot;
            if (c_win_size > 0 && c_win_size < c_m_tot) {
                int stride = (c_win_stride > 0) ? c_win_stride : (c_win_size >> 1);
                if (stride < 1) stride = 1;
                int n_win = (c_m_tot - c_win_size + stride - 1) / stride + 1;
                // Cycle through all windows deterministically across draws so 100% of file is covered!
                int w_id = draw % n_win;
                win_lo = w_id * stride;
                if (win_lo + c_win_size > c_m_tot) win_lo = c_m_tot - c_win_size;
                win_hi = win_lo + c_win_size;
            }
            int win_len = win_hi - win_lo;
            float cdf_lo = (c_weighted && win_lo > 0) ? d_cdf[win_lo - 1] : 0.0f;
            float cdf_hi = c_weighted ? d_cdf[win_hi - 1] : 1.0f;
            float cdf_span = cdf_hi - cdf_lo;

            int got = 0;
            int tries = 0;
            while (got < m + 1 && tries < 512) {
                tries++;
                int cand;
                if (c_weighted && cdf_span > 1e-7f) {
                    float u_rnd = cdf_lo + ((float)(splitmix64(rng) >> 40) * (1.0f / 16777216.0f)) * cdf_span;
                    int lo = win_lo, hi = win_hi - 1;
                    while (lo < hi) {
                        int mid = (lo + hi) >> 1;
                        if (d_cdf[mid] < u_rnd) lo = mid + 1;
                        else hi = mid;
                    }
                    cand = lo;
                } else {
                    cand = win_lo + (int)(splitmix64(rng) % (uint64_t)win_len);
                }
                bool dup = false;
                for (int p = 0; p < got; p++) {
                    if (pick[p] == cand) { dup = true; break; }
                }
                if (!dup) pick[got++] = cand;
            }
            // Deterministic fallback inside [win_lo, win_hi)
            for (int i = win_lo; got < m + 1 && i < win_hi; i++) {
                bool dup = false;
                for (int p = 0; p < got; p++) {
                    if (pick[p] == i) { dup = true; break; }
                }
                if (!dup) pick[got++] = i;
            }
        }
        __syncwarp();

        // 2. Build difference lattice column `lane` in parallel across lanes 0..dim-1
        const int anchor = pick[0];
        if (lane < dim) {
            #pragma unroll
            for (int r = 0; r < MAX_D; r++) i320_zero(B_col[r]);

            if (lane < m) {
                // Column lane: row[lane] = N, row[m] = dt, row[m+1] = du
                u256 nv = {{N_L0, N_L1, N_L2, N_L3}};
                i320_from_u256(B_col[lane], nv);

                int idx = pick[lane + 1];
                u256 dt_raw, du_raw, dt, du;
                u256_sub_mod_N(dt_raw, d_t[idx], d_t[anchor]);
                u256_sub_mod_N(du_raw, d_u[idx], d_u[anchor]);
                u256_mul_mod_N(dt, dt_raw, c_invC);
                u256_mul_mod_N(du, du_raw, c_invC);
                i320_from_u256(B_col[m], dt);
                i320_from_u256(B_col[m + 1], du);
            } else if (lane == m) {
                B_col[m].v[0] = 1ULL;
            } else if (lane == m + 1) {
                B_col[m + 1].v[0] = 1ULL;
            }
        }

        // Helper lambda: compute GSO for single row `i` (assumes 0..i-1 are valid)
        auto compute_gso_row = [&](int i) {
            double v = (lane < dim) ? (i320_to_double(B_col[i]) * w_c) : 0.0;
            for (int j = 0; j < i; j++) {
                double dot = warp_sum_d((lane < dim) ? (v * B_star[j]) : 0.0);
                double bn = B_norm[j];
                double mij = (bn > 0.0) ? (dot / bn) : 0.0;
                if (lane == 0) mu_sm[i * MAX_D + j] = mij;
                if (lane < dim) v -= mij * B_star[j];
            }
            if (lane < dim) B_star[i] = v;
            double norm2 = warp_sum_d((lane < dim) ? (v * v) : 0.0);
            if (lane == 0) B_norm[i] = norm2;
            __syncwarp();
        };

        // Lazy GSO: track highest row with valid GSO
        compute_gso_row(0);
        int gso_valid = 1;
        int k = 1;
        int iters = 0;
        const double delta = 0.75;

        // 3. Column-parallel LLL loop (exact i320 basis + lazy FP64 GSO)
        while (k < dim && iters < max_lll_iters) {
            iters++;
            if (k >= gso_valid) {
                for (int r = gso_valid; r <= k; r++) compute_gso_row(r);
                gso_valid = k + 1;
            }

            // Size-reduce row k against j = k-1 .. 0 (up to 2 passes if large q)
            for (int pass = 0; pass < 2; pass++) {
                bool any_q = false;
                for (int j = k - 1; j >= 0; j--) {
                    double mij = mu_sm[k * MAX_D + j];
                    if (fabs(mij) > 0.5) {
                        // Clamp q to safe int64 range to prevent overflow
                        double rq = rint(mij);
                        if (rq > 4e15) rq = 4e15;
                        if (rq < -4e15) rq = -4e15;
                        int64_t q = (int64_t)rq;
                        if (q != 0) {
                            any_q = true;
                            if (lane < dim) {
                                i320_sub_mul(B_col[k], B_col[j], q);
                            }
                            // Parallel mu update across lanes 0..j-1!
                            if (lane < j) {
                                mu_sm[k * MAX_D + lane] -= (double)q * mu_sm[j * MAX_D + lane];
                            } else if (lane == j) {
                                mu_sm[k * MAX_D + j] -= (double)q;
                            }
                            __syncwarp();
                        }
                    }
                }
                if (!any_q) break;
                // Only refresh full GSO row if mu drift is possible (always refresh on pass 0 if needed)
                compute_gso_row(k);
            }

            // Lovasz condition
            double mk = mu_sm[k * MAX_D + (k - 1)];
            if (B_norm[k] >= (delta - mk * mk) * B_norm[k - 1]) {
                k++;
            } else {
                // Swap rows k and k-1
                if (lane < dim) {
                    i320 tmp = B_col[k];
                    B_col[k] = B_col[k - 1];
                    B_col[k - 1] = tmp;
                }
                // Fast O(1) Lovasz GSO swap update (avoids full O(k) dot-product recompute!)
                double B_km1 = B_norm[k - 1];
                double B_k_new = B_norm[k] + mk * mk * B_km1;
                double new_mu = (B_k_new > 0.0) ? (mk * B_km1 / B_k_new) : 0.0;
                double new_Bk = (B_k_new > 0.0) ? (B_norm[k] * B_km1 / B_k_new) : 0.0;

                if (lane < dim) {
                    double bs_km1 = B_star[k - 1];
                    double bs_k = B_star[k];
                    double new_bs_km1 = bs_k + mk * bs_km1;
                    double new_bs_k = bs_km1 - new_mu * new_bs_km1;
                    B_star[k - 1] = new_bs_km1;
                    B_star[k] = new_bs_k;
                }
                // Swap mu[k-1][0..k-2] and mu[k][0..k-2] in parallel across lanes
                if (lane < k - 1) {
                    double t_mu = mu_sm[(k - 1) * MAX_D + lane];
                    mu_sm[(k - 1) * MAX_D + lane] = mu_sm[k * MAX_D + lane];
                    mu_sm[k * MAX_D + lane] = t_mu;
                }
                if (lane == 0) {
                    mu_sm[k * MAX_D + (k - 1)] = new_mu;
                    B_norm[k - 1] = B_k_new;
                    B_norm[k] = new_Bk;
                }
                // Update mu[r][k-1], mu[r][k] for already-computed rows k < r < gso_valid
                if (lane > k && lane < gso_valid) {
                    double t1 = mu_sm[lane * MAX_D + (k - 1)];
                    double t2 = mu_sm[lane * MAX_D + k];
                    mu_sm[lane * MAX_D + (k - 1)] = t2 + new_mu * (t1 - mk * t2);
                    mu_sm[lane * MAX_D + k] = t1 - mk * t2;
                }
                __syncwarp();
                // Periodically refresh GSO row to prevent FP64 drift
                if ((iters & 63) == 0) {
                    compute_gso_row(k - 1);
                    compute_gso_row(k);
                }
                k = (k > 1) ? (k - 1) : 1;
            }
        }

        // 4. Extract candidate d from rows with |B[r][m+1]| == 1 and verify ZK consensus
        for (int r = 0; r < dim; r++) {
            int sgn = 0;
            if (lane == m + 1) sgn = i320_unit_sign(B_col[r]);
            sgn = __shfl_sync(0xFFFFFFFF, sgn, m + 1);
            if (sgn == 0) continue;

            // Broadcast B[r][m] from lane m to all lanes
            i320 d_raw;
            #pragma unroll
            for (int l = 0; l < 5; l++) {
                uint64_t limb = (lane == m) ? B_col[r].v[l] : 0ULL;
                d_raw.v[l] = __shfl_sync(0xFFFFFFFF, limb, m);
            }
            if (sgn < 0) i320_neg(d_raw, d_raw);
            u256 d_cand;
            i320_mod_N(d_cand, d_raw);

            // Compute anchor remainder r0_est = ((u_a + t_a * d_cand) mod N) mod C
            u256 td, k_a;
            u256_mul_mod_N(td, d_t[anchor], d_cand);
            u256_add_mod_N(k_a, d_u[anchor], td);
            uint64_t r0_est = u256_mod_u64(k_a, c_C);

            // Fast O(1) pre-filter: check all picked signatures pick[1..m] first!
            // Rejects 99.999999% of wrong candidates in 1 warp step even if c_m_tot = 1,000,000!
            int pick_ok = 0;
            if (lane < m) {
                int idx = pick[lane + 1];
                u256 tdi, ki;
                u256_mul_mod_N(tdi, d_t[idx], d_cand);
                u256_add_mod_N(ki, d_u[idx], tdi);
                if (u256_mod_u64(ki, c_C) == r0_est) pick_ok = 1;
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                pick_ok += __shfl_xor_sync(0xFFFFFFFF, pick_ok, offset);
            }
            if (pick_ok < m) continue;

            // Full warp-parallel consensus count across ALL c_m_tot signatures in global VRAM!
            int local_cnt = 0;
            for (int i = lane; i < c_m_tot; i += 32) {
                u256 tdi, ki;
                u256_mul_mod_N(tdi, d_t[i], d_cand);
                u256_add_mod_N(ki, d_u[i], tdi);
                if (u256_mod_u64(ki, c_C) == r0_est) {
                    local_cnt++;
                }
            }
            // Warp sum of local_cnt
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                local_cnt += __shfl_xor_sync(0xFFFFFFFF, local_cnt, offset);
            }

            if (local_cnt >= c_min_cons) {
                if (lane == 0) {
                    if (atomicCAS(&sol->found, 0, 1) == 0) {
                        sol->draw_id = draw + 1;
                        sol->match_count = local_cnt;
                        sol->r0_est = r0_est;
                        sol->d_cand = d_cand;
                    }
                }
                __syncwarp();
                return;
            }
        }

        if (lane == 0) atomicAdd(d_draws_done, 1);
    }
}

// ---------------- Host helpers for Zero-Knowledge Self-Test ----------------

static u256 u256_pow_mod_N(u256 base, u256 exp) {
    u256 res = {{1, 0, 0, 0}};
    for (int i = 0; i < 4; i++) {
        uint64_t e = exp.v[i];
        for (int b = 0; b < 64; b++) {
            if (e & 1ULL) u256_mul_mod_N(res, res, base);
            u256_mul_mod_N(base, base, base);
            e >>= 1;
        }
    }
    return res;
}

static u256 u256_inv_mod_N_u256(u256 base) {
    u256 exp = {{N_L0 - 2ULL, N_L1, N_L2, N_L3}};
    return u256_pow_mod_N(base, exp);
}

static u256 u256_inv_mod_N(uint64_t c_val) {
    u256 base = {{c_val, 0, 0, 0}};
    return u256_inv_mod_N_u256(base);
}

static void print_u256_hex(const u256 &a) {
    printf("0x%016llx%016llx%016llx%016llx",
           (unsigned long long)a.v[3], (unsigned long long)a.v[2],
           (unsigned long long)a.v[1], (unsigned long long)a.v[0]);
}

static void u256_to_be32(const u256 &a, unsigned char out[32]) {
    for (int limb = 0; limb < 4; limb++) {
        uint64_t v = a.v[3 - limb];
        for (int b = 0; b < 8; b++) {
            out[limb * 8 + b] = (unsigned char)((v >> (56 - 8 * b)) & 0xFFULL);
        }
    }
}

static void print_pubkey_compressed(const u256 &d_key) {
    static secp256k1_context *ctx = nullptr;
    if (!ctx) ctx = secp256k1_context_create(SECP256K1_CONTEXT_SIGN);
    unsigned char seckey[32];
    u256_to_be32(d_key, seckey);
    secp256k1_pubkey pub;
    if (!secp256k1_ec_pubkey_create(ctx, &pub, seckey)) {
        printf("<invalid_key>");
        return;
    }
    unsigned char comp[33];
    size_t len = 33;
    secp256k1_ec_pubkey_serialize(ctx, comp, &len, &pub, SECP256K1_EC_COMPRESSED);
    for (size_t i = 0; i < len; i++) printf("%02x", comp[i]);
}

// Parse hex ("0x..." or bare 64-hex) or decimal string into u256 mod N
static bool parse_u256(const std::string &raw, u256 &out) {
    std::string s;
    for (char ch : raw) {
        if (!std::isspace((unsigned char)ch)) s.push_back(ch);
    }
    if (s.empty()) return false;
    bool is_hex = false;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        is_hex = true;
        s = s.substr(2);
    } else {
        for (char ch : s) {
            if ((ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F')) {
                is_hex = true;
                break;
            }
        }
        if (s.size() >= 32) is_hex = true;
    }
    out = {{0, 0, 0, 0}};
    if (is_hex) {
        for (char ch : s) {
            int d = -1;
            if (ch >= '0' && ch <= '9') d = ch - '0';
            else if (ch >= 'a' && ch <= 'f') d = 10 + (ch - 'a');
            else if (ch >= 'A' && ch <= 'F') d = 10 + (ch - 'A');
            else return false;
            // out = out * 16 + d
            uint64_t carry = (uint64_t)d;
            for (int i = 0; i < 4; i++) {
                uint64_t next_carry = out.v[i] >> 60;
                out.v[i] = (out.v[i] << 4) | carry;
                carry = next_carry;
            }
        }
    } else {
        for (char ch : s) {
            if (ch < '0' || ch > '9') return false;
            unsigned __int128 carry = (unsigned __int128)(ch - '0');
            for (int i = 0; i < 4; i++) {
                carry += (unsigned __int128)out.v[i] * 10;
                out.v[i] = (uint64_t)carry;
                carry >>= 64;
            }
        }
    }
    u256 nv = {{N_L0, N_L1, N_L2, N_L3}};
    while (u256_gte_N(out)) u256_sub_raw(out, out, nv);
    return (out.v[0] | out.v[1] | out.v[2] | out.v[3]) != 0;
}

struct RszRow {
    u256 t;
    u256 u;
    float score;
    int orig_idx;
};

static bool load_rsz_csv(const std::string &path, std::vector<RszRow> &rows, bool &has_scores) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    rows.clear();
    has_scores = false;
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        line_no++;
        // Strip comments / CR
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') continue;

        // Replace commas/semicolons/tabs with spaces
        for (char &ch : line) {
            if (ch == ',' || ch == ';' || ch == '\t') ch = ' ';
        }
        std::istringstream iss(line);
        std::string sr, ss, sz, sscore;
        if (!(iss >> sr >> ss >> sz)) continue;
        u256 r_val, s_val, z_val;
        if (!parse_u256(sr, r_val) || !parse_u256(ss, s_val) || !parse_u256(sz, z_val)) {
            // Likely a header row ("r,s,z,score")
            continue;
        }
        float sc = 1.0f;
        if (iss >> sscore) {
            try {
                sc = std::stof(sscore);
                if (sc < 0.0f) sc = 0.0f;
                has_scores = true;
            } catch (...) {
                sc = 1.0f;
            }
        }
        u256 s_inv = u256_inv_mod_N_u256(s_val);
        RszRow row;
        u256_mul_mod_N(row.t, r_val, s_inv);
        u256_mul_mod_N(row.u, z_val, s_inv);
        row.score = sc;
        row.orig_idx = (int)rows.size();
        rows.push_back(row);
    }
    return !rows.empty();
}

static bool run_gpu_ransac(
    const std::vector<u256> &h_t,
    const std::vector<u256> &h_u,
    const std::vector<float> &h_weights, // empty -> uniform
    uint64_t C,
    int sub_m,
    int min_cons,
    int max_draws,
    uint64_t seed,
    Solution &h_sol,
    int &h_done,
    double &dt_out,
    int win_size = 0,
    int win_stride = 0
) {
    int m_tot = (int)h_t.size();
    if (sub_m > MAX_D - 2) sub_m = MAX_D - 2;
    if (sub_m + 1 > m_tot) return false;

    u256 invC = u256_inv_mod_N(C);
    double h_col_w[MAX_D];
    int dim = sub_m + 2;
    const double N_f64 = 1.1579208923731619542e77;
    for (int c = 0; c < sub_m; c++) h_col_w[c] = 1.0;
    h_col_w[sub_m] = 1.0 / (double)C;
    h_col_w[sub_m + 1] = (N_f64 * 0.5) / (double)C;

    int weighted = (!h_weights.empty()) ? 1 : 0;
    std::vector<float> h_cdf;
    if (weighted) {
        h_cdf.resize(m_tot);
        double sum_w = 0.0;
        for (int i = 0; i < m_tot; i++) {
            // Sharpen Toroidal score p_i in [0,1] via (p_i + 1e-4)^3
            double w = std::max(0.0, (double)h_weights[i]) + 1e-4;
            w = w * w * w;
            sum_w += w;
            h_cdf[i] = (float)sum_w;
        }
        for (int i = 0; i < m_tot; i++) h_cdf[i] = (float)((double)h_cdf[i] / sum_w);
        h_cdf[m_tot - 1] = 1.0f;
    }

    u256 *d_t = nullptr, *d_u = nullptr;
    float *d_cdf = nullptr;
    cudaMalloc(&d_t, (size_t)m_tot * sizeof(u256));
    cudaMalloc(&d_u, (size_t)m_tot * sizeof(u256));
    cudaMemcpy(d_t, h_t.data(), (size_t)m_tot * sizeof(u256), cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, h_u.data(), (size_t)m_tot * sizeof(u256), cudaMemcpyHostToDevice);
    if (weighted) {
        cudaMalloc(&d_cdf, (size_t)m_tot * sizeof(float));
        cudaMemcpy(d_cdf, h_cdf.data(), (size_t)m_tot * sizeof(float), cudaMemcpyHostToDevice);
    }

    cudaMemcpyToSymbol(c_invC, &invC, sizeof(u256));
    cudaMemcpyToSymbol(c_C, &C, sizeof(uint64_t));
    cudaMemcpyToSymbol(c_m_tot, &m_tot, sizeof(int));
    cudaMemcpyToSymbol(c_sub_m, &sub_m, sizeof(int));
    cudaMemcpyToSymbol(c_min_cons, &min_cons, sizeof(int));
    cudaMemcpyToSymbol(c_weighted, &weighted, sizeof(int));
    cudaMemcpyToSymbol(c_win_size, &win_size, sizeof(int));
    cudaMemcpyToSymbol(c_win_stride, &win_stride, sizeof(int));
    cudaMemcpyToSymbol(c_col_w, h_col_w, dim * sizeof(double));

    Solution *d_sol;
    int *d_draws_done;
    cudaMalloc(&d_sol, sizeof(Solution));
    cudaMalloc(&d_draws_done, sizeof(int));
    cudaMemset(d_sol, 0, sizeof(Solution));
    cudaMemset(d_draws_done, 0, sizeof(int));

    int warps_per_block = 4;
    int threads = warps_per_block * 32;
    int blocks = 64;
    size_t smem_bytes = warps_per_block * (sizeof(double) * MAX_D * MAX_D + sizeof(double) * MAX_D + sizeof(int) * MAX_D);

    auto t0 = std::chrono::high_resolution_clock::now();
    cdiv_ransac_lll_kernel<<<blocks, threads, smem_bytes>>>(d_t, d_u, d_cdf, max_draws, seed ^ 0xCAFEBABEULL, 20000, d_sol, d_draws_done);
    cudaError_t err = cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    dt_out = std::chrono::duration<double>(t1 - t0).count();

    if (err != cudaSuccess) {
        printf("CUDA ERROR: %s\n", cudaGetErrorString(err));
        cudaFree(d_t); cudaFree(d_u); if (d_cdf) cudaFree(d_cdf);
        cudaFree(d_sol); cudaFree(d_draws_done);
        return false;
    }

    cudaMemcpy(&h_sol, d_sol, sizeof(Solution), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_done, d_draws_done, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_t); cudaFree(d_u); if (d_cdf) cudaFree(d_cdf);
    cudaFree(d_sol); cudaFree(d_draws_done);
    return true;
}

static u256 rand_u256_mod_N(std::mt19937_64 &rng) {
    u256 x;
    do {
        x.v[0] = rng(); x.v[1] = rng(); x.v[2] = rng(); x.v[3] = rng();
    } while (u256_gte_N(x) || (x.v[0] | x.v[1] | x.v[2] | x.v[3]) == 0);
    return x;
}

static bool u256_eq(const u256 &a, const u256 &b) {
    return a.v[0] == b.v[0] && a.v[1] == b.v[1] && a.v[2] == b.v[2] && a.v[3] == b.v[3];
}

// Multiply u256 by uint64_t (assumes no 256-bit overflow, used for q * C + r0)
static u256 u256_mul_u64_add(const u256 &q, uint64_t C, uint64_t r0) {
    u256 out;
    unsigned __int128 c = r0;
    for (int i = 0; i < 4; i++) {
        c += (unsigned __int128)q.v[i] * C;
        out.v[i] = (uint64_t)c;
        c >>= 64;
    }
    return out;
}

static void run_zk_test(uint64_t C, int sub_m, int m_tot, int out_pct, int max_draws, uint64_t seed, bool sim_toroid_weights = false) {
    std::mt19937_64 rng(seed);
    u256 d_true = rand_u256_mod_N(rng);
    uint64_t r0_true = 1 + (rng() % (C - 1));

    std::vector<u256> h_t(m_tot), h_u(m_tot);
    std::vector<float> h_w;
    if (sim_toroid_weights) h_w.resize(m_tot);

    int n_out = 0;
    int c_bits = 63 - __builtin_clzll(C);
    std::normal_distribution<float> norm_in(0.75f, 0.12f);
    std::normal_distribution<float> norm_out(0.28f, 0.14f);

    for (int i = 0; i < m_tot; i++) {
        h_t[i] = rand_u256_mod_N(rng);
        u256 k;
        bool is_out = ((int)(rng() % 100) < out_pct);
        if (is_out) {
            k = rand_u256_mod_N(rng);
            n_out++;
            if (sim_toroid_weights) h_w[i] = std::min(0.99f, std::max(0.01f, norm_out(rng)));
        } else {
            do {
                u256 q = rand_u256_mod_N(rng);
                q.v[0] = (q.v[0] >> c_bits) | (q.v[1] << (64 - c_bits));
                q.v[1] = (q.v[1] >> c_bits) | (q.v[2] << (64 - c_bits));
                q.v[2] = (q.v[2] >> c_bits) | (q.v[3] << (64 - c_bits));
                q.v[3] = (q.v[3] >> c_bits);
                k = u256_mul_u64_add(q, C, r0_true);
            } while (u256_gte_N(k));
            if (sim_toroid_weights) h_w[i] = std::min(0.99f, std::max(0.01f, norm_in(rng)));
        }
        u256 td;
        u256_mul_mod_N(td, h_t[i], d_true);
        u256_sub_mod_N(h_u[i], k, td);
    }
    int n_in = m_tot - n_out;
    int min_cons = std::max(sub_m + 3, (int)(m_tot * 0.30));

    Solution h_sol{};
    int h_done = 0;
    double dt = 0.0;
    if (!run_gpu_ransac(h_t, h_u, h_w, C, sub_m, min_cons, max_draws, seed, h_sol, h_done, dt)) return;

    bool exact = h_sol.found && u256_eq(h_sol.d_cand, d_true) && (h_sol.r0_est == r0_true);
    int eff_draws = h_sol.found ? std::max(h_done, 1) : h_done;
    double rate = (dt > 1e-6) ? ((double)eff_draws / dt) : 0.0;

    printf("  [%s out=%2d%% (%2d/%3d out)] %s in %6.3fs | draws=%6d (%7.0f LLL/s) | exact d&r0=%s | inliers=%3d/%3d\n",
           sim_toroid_weights ? "WEIGHTED" : "UNIFORM ",
           out_pct, n_out, m_tot,
           exact ? "SOLVED!" : (h_sol.found ? "WRONG?!" : "TIMEOUT"),
           dt, eff_draws, rate,
           exact ? "YES" : "NO ",
           h_sol.match_count, n_in);
    if (h_sol.found) {
        printf("      d_key  : "); print_u256_hex(h_sol.d_cand);
        printf(" | r0 = %llu (0x%llx)\n", (unsigned long long)h_sol.r0_est, (unsigned long long)h_sol.r0_est);
        printf("      pubkey : "); print_pubkey_compressed(h_sol.d_cand); printf("\n");
    }
}

static void print_usage(const char *prog) {
    printf("Usage:\n");
    printf("  %s --self-test [max_draws]\n", prog);
    printf("  %s --file <rsz.csv> --C <divisor_dec_or_hex> [--draws N] [--sub-m M] [--min-cons K] [--top-k K] [--seed S]\n", prog);
    printf("    CSV format: r,s,z  OR  r,s,z,score  (optional 4th column = Toroidal ResNet score for Weighted RANSAC)\n");
}

int main(int argc, char **argv) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("==================================================================================\n");
    printf(" GPU Batched Weighted RANSAC-LLL (256-bit secp256k1, UNKNOWN r0, 0b MSB)\n");
    printf(" Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("==================================================================================\n");

    std::string csv_file;
    uint64_t C = 1ULL << 20;
    int max_draws = 50000;
    int sub_m = -1;
    int min_cons = -1;
    int top_k = 0; // 0 = use ALL loaded signatures in global VRAM!
    int win_size = 0;   // 0 = full file, >0 = sliding window size across all rows
    int win_stride = 0; // 0 = auto (win_size / 2)
    uint64_t seed = 20261128ULL;
    bool self_test = (argc <= 1);

    auto is_digits = [](const std::string &s) {
        if (s.empty()) return false;
        for (char ch : s) if (!std::isdigit((unsigned char)ch)) return false;
        return true;
    };

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else if (a == "--self-test") {
            self_test = true;
            if (i + 1 < argc && is_digits(argv[i + 1])) max_draws = atoi(argv[++i]);
        }
        else if (a == "--file" && i + 1 < argc) { csv_file = argv[++i]; self_test = false; }
        else if (a == "--C" && i + 1 < argc) C = std::strtoull(argv[++i], nullptr, 0);
        else if (a == "--draws" && i + 1 < argc) max_draws = atoi(argv[++i]);
        else if (a == "--sub-m" && i + 1 < argc) sub_m = atoi(argv[++i]);
        else if (a == "--min-cons" && i + 1 < argc) min_cons = atoi(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (a == "--window" && i + 1 < argc) win_size = atoi(argv[++i]);
        else if (a == "--stride" && i + 1 < argc) win_stride = atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 0);
        else if (a[0] != '-') {
            if (is_digits(a)) { self_test = true; max_draws = atoi(a.c_str()); }
            else { csv_file = a; self_test = false; }
        }
        else {
            fprintf(stderr, "ERROR: unknown option '%s'\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }
    if (max_draws <= 0) max_draws = 50000;

    if (self_test || csv_file.empty()) {
        u256 c_u256 = {{C, 0, 0, 0}}, invC_chk = u256_inv_mod_N(C), one_chk;
        u256_mul_mod_N(one_chk, c_u256, invC_chk);
        printf("  [Arithmetic check] C * C^-1 mod N == 1: %s\n",
               (one_chk.v[0] == 1 && (one_chk.v[1] | one_chk.v[2] | one_chk.v[3]) == 0) ? "PASS" : "FAIL!");

        int sm = (sub_m > 0) ? sub_m : 16;
        run_zk_test(C, sm,  60,  0,  1000, 2026112800ULL, false);
        run_zk_test(C, sm,  60, 10, 10000, 2026112810ULL, false);
        run_zk_test(C, sm,  60, 20, 20000, 2026112820ULL, false);
        run_zk_test(C, sm,  60, 30, max_draws, 2026112830ULL, false);
        run_zk_test(C, sm, 120, 40, max_draws, 2026112840ULL, false);
        // Weighted RANSAC with simulated Toroidal ResNet pre-filter scores at 50% outliers!
        run_zk_test(C, sm, 120, 50, max_draws, 2026112850ULL, true);
        return 0;
    }

    // File mode: load (r, s, z [, score]) CSV
    std::vector<RszRow> rows;
    bool has_scores = false;
    if (!load_rsz_csv(csv_file, rows, has_scores)) {
        fprintf(stderr, "ERROR: failed to load valid (r, s, z) rows from %s\n", csv_file.c_str());
        return 1;
    }
    int total_loaded = (int)rows.size();
    if (has_scores) {
        std::sort(rows.begin(), rows.end(), [](const RszRow &a, const RszRow &b) {
            return a.score > b.score;
        });
    }
    int use_m = (top_k > 0) ? std::min(total_loaded, top_k) : total_loaded;
    if (sub_m <= 0) {
        double c_bits = std::log2((double)C);
        sub_m = std::min(MAX_D - 2, std::max(3, (int)std::ceil(256.0 / c_bits) + 3));
    }
    if (min_cons <= 0) {
        min_cons = std::min(use_m, sub_m + 4);
    }
    if (use_m < sub_m + 1) {
        fprintf(stderr, "ERROR: need at least %d signatures for C=%llu, loaded %d\n",
                sub_m + 1, (unsigned long long)C, use_m);
        return 1;
    }

    std::vector<u256> h_t(use_m), h_u(use_m);
    std::vector<float> h_w;
    if (has_scores) h_w.resize(use_m);
    for (int i = 0; i < use_m; i++) {
        h_t[i] = rows[i].t;
        h_u[i] = rows[i].u;
        if (has_scores) h_w[i] = rows[i].score;
    }

    printf("  File      : %s (%d loaded -> using %d, mode=%s%s)\n",
           csv_file.c_str(), total_loaded, use_m,
           has_scores ? "WEIGHTED-RANSAC" : "UNIFORM-RANSAC",
           (win_size > 0 && win_size < use_m) ? "+SLIDING-WINDOW" : "");
    printf("  Divisor C : %llu (%.2f bits) | lattice dim=%d (sub_m=%d) | min_cons=%d | win=%d | max_draws=%d\n",
           (unsigned long long)C, std::log2((double)C), sub_m + 2, sub_m, min_cons, win_size, max_draws);

    Solution h_sol{};
    int h_done = 0;
    double dt = 0.0;
    if (!run_gpu_ransac(h_t, h_u, h_w, C, sub_m, min_cons, max_draws, seed, h_sol, h_done, dt, win_size, win_stride)) {
        return 1;
    }
    int eff_draws = h_sol.found ? std::max(h_done, 1) : h_done;
    double rate = (dt > 1e-6) ? ((double)eff_draws / dt) : 0.0;

    if (h_sol.found) {
        printf("  STATUS    : SOLVED in %.3fs (%d draws, %.0f LLL/s)\n", dt, eff_draws, rate);
        printf("  d_key     : "); print_u256_hex(h_sol.d_cand); printf("\n");
        printf("  pubkey    : "); print_pubkey_compressed(h_sol.d_cand); printf("\n");
        printf("  r0        : %llu (0x%llx)\n", (unsigned long long)h_sol.r0_est, (unsigned long long)h_sol.r0_est);
        printf("  Consensus : %d / %d inliers matched r0 (suppressed %d outliers)\n",
               h_sol.match_count, use_m, use_m - h_sol.match_count);
    } else {
        printf("  STATUS    : NOT FOUND in %.3fs (%d draws, %.0f LLL/s)\n", dt, eff_draws, rate);
    }
    return 0;
}
