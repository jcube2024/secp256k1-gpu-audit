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
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <cufftXt.h>

// ============================================================================
// RECORD ATTEMPT: FULL 256-BIT secp256k1, 3.00-BIT MSB, ONLY 500,000 SIGNATURES!
//   - 5-Bucket NVMe Streaming Wagner (Virtual N = 600M, < 5 GiB RAM, 19.2 GB peak SSD)
//   - v4 GPU Engine: 4 B/pair packed + K=8 Multi-Batch Recurrence + FP16 cuFFT
//     at B = 40 (16 TB VIRTUAL FFT in ~450 MB VRAM, ~1.11 ms/batch -> ~2.4-4.9 min GPU!)
// ============================================================================

struct u256 { uint64_t w[4]; };

static const u256 SECP_N = {{
    0xBFD25E8CD0364141ULL,
    0xBAAEDCE6AF48A03BULL,
    0xFFFFFFFFFFFFFFFEULL,
    0xFFFFFFFFFFFFFFFFULL
}};

static inline bool lt256(const u256& a, const u256& b) {
    for (int i = 3; i >= 0; --i) if (a.w[i] != b.w[i]) return a.w[i] < b.w[i];
    return false;
}
static inline bool is_zero256(const u256& a) { return (a.w[0] | a.w[1] | a.w[2] | a.w[3]) == 0; }
static inline u256 sub256(const u256& a, const u256& b) {
    u256 r; unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 av = a.w[i], bv = (unsigned __int128)b.w[i] + borrow;
        r.w[i] = (uint64_t)(av - bv); borrow = (av < bv) ? 1 : 0;
    }
    return r;
}
static inline u256 add256_mod(const u256& a, const u256& b, const u256& mod) {
    u256 r; unsigned __int128 carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = (unsigned __int128)a.w[i] + b.w[i] + carry;
        r.w[i] = (uint64_t)s; carry = s >> 64;
    }
    if (carry || !lt256(r, mod)) r = sub256(r, mod);
    return r;
}
static inline u256 mul256_mod(u256 a, const u256& b, const u256& mod) {
    u256 res = {{0, 0, 0, 0}};
    for (int i = 0; i < 4; ++i) {
        uint64_t bw = b.w[i];
        for (int bit = 0; bit < 64; ++bit) {
            if (bw & 1ULL) res = add256_mod(res, a, mod);
            a = add256_mod(a, a, mod);
            bw >>= 1;
        }
    }
    return res;
}
static inline double u256_to_double(const u256& a) {
    return (double)a.w[3] * 6.2771017353866807638e57 +
           (double)a.w[2] * 3.4028236692093846346e38 +
           (double)a.w[1] * 1.8446744073709551616e19 +
           (double)a.w[0];
}
static inline u256 rand_bits(std::mt19937_64& rng, int bits) {
    u256 r = {{0, 0, 0, 0}};
    int full = bits / 64, rem = bits % 64;
    for (int i = 0; i < full; ++i) r.w[i] = rng();
    if (rem > 0) r.w[full] = rng() & ((1ULL << rem) - 1ULL);
    return r;
}
static inline u256 rand_mod(std::mt19937_64& rng, const u256& mod) {
    while (true) {
        u256 r = {{rng(), rng(), rng(), rng()}};
        if (!is_zero256(r) && lt256(r, mod)) return r;
    }
}

template <int K>
struct PairK {
    uint32_t w[K];
    uint32_t u_phase;
};

template <int K>
static inline bool ltK(const PairK<K>& a, const PairK<K>& b) {
    for (int i = K - 1; i >= 0; --i) if (a.w[i] != b.w[i]) return a.w[i] < b.w[i];
    return false;
}

template <int K>
static inline double sub_to_double(const PairK<K>& hi, const PairK<K>& lo) {
    uint64_t borrow = 0; uint32_t d[K];
    for (int i = 0; i < K; ++i) {
        uint64_t av = hi.w[i], bv = (uint64_t)lo.w[i] + borrow;
        d[i] = (uint32_t)(av - bv); borrow = (av < bv) ? 1ULL : 0ULL;
    }
    double val = 0.0;
    for (int i = K - 1; i >= 0; --i) val = val * 4294967296.0 + (double)d[i];
    return val;
}

template <int Kin, int Kout>
static inline int sub_fits_range(const PairK<Kin>& hi, const PairK<Kin>& lo, double cutoff, PairK<Kout>& out, double& out_val) {
    uint64_t borrow = 0; uint32_t d[Kin]; uint32_t or_all = 0;
    for (int i = 0; i < Kin; ++i) {
        uint64_t av = hi.w[i], bv = (uint64_t)lo.w[i] + borrow;
        d[i] = (uint32_t)(av - bv); borrow = (av < bv) ? 1ULL : 0ULL;
        or_all |= d[i];
    }
    if (or_all == 0) return 0;
    double val = 0.0;
    for (int i = Kin - 1; i >= 0; --i) val = val * 4294967296.0 + (double)d[i];
    if (val > cutoff) return -1;
    for (int i = Kout; i < Kin; ++i) if (d[i] != 0) return 0;
    for (int i = 0; i < Kout; ++i) out.w[i] = d[i];
    out.u_phase = hi.u_phase - lo.u_phase;
    out_val = val;
    return 1;
}

constexpr int P_BUCKETS = 5;

static std::string bucket_path(int round_id, int b) {
    char buf[128];
    snprintf(buf, sizeof(buf), "/tmp/wagner_500k/r%d_b%d.bin", round_id, b);
    return std::string(buf);
}

template <int Kin, int Kout>
static size_t stream_merge_bucket_to_files(std::vector<PairK<Kin>>& cur, double T_out, FILE* f_out[P_BUCKETS]) {
    __gnu_parallel::sort(
        cur.begin(), cur.end(),
        [](const PairK<Kin>& a, const PairK<Kin>& b) { return ltK<Kin>(a, b); },
        __gnu_parallel::balanced_quicksort_tag()
    );
    size_t m = cur.size();
    double inv_T = (double)P_BUCKETS / T_out;
    size_t total_written = 0;
    const size_t FLUSH_SZ = 32768;

    #pragma omp parallel reduction(+:total_written)
    {
        std::vector<PairK<Kout>> lbuf[P_BUCKETS];
        for (int b = 0; b < P_BUCKETS; ++b) lbuf[b].reserve(FLUSH_SZ);
        PairK<Kout> tmp; double val = 0.0;

        #pragma omp for schedule(static)
        for (size_t i = 0; i < m; ++i) {
            for (size_t w = 1; i + w < m; ++w) {
                int st = sub_fits_range<Kin, Kout>(cur[i + w], cur[i], T_out, tmp, val);
                if (st < 0) break;
                if (st == 0) continue;
                int ob = (int)(val * inv_T);
                if (ob < 0) ob = 0;
                if (ob >= P_BUCKETS) ob = P_BUCKETS - 1;
                lbuf[ob].push_back(tmp);
                if (lbuf[ob].size() >= FLUSH_SZ) {
                    #pragma omp critical(file_flush)
                    { fwrite(lbuf[ob].data(), sizeof(PairK<Kout>), lbuf[ob].size(), f_out[ob]); }
                    total_written += lbuf[ob].size();
                    lbuf[ob].clear();
                }
            }
        }
        for (int b = 0; b < P_BUCKETS; ++b) {
            if (!lbuf[b].empty()) {
                #pragma omp critical(file_flush)
                { fwrite(lbuf[b].data(), sizeof(PairK<Kout>), lbuf[b].size(), f_out[b]); }
                total_written += lbuf[b].size();
                lbuf[b].clear();
            }
        }
    }
    return total_written;
}

template <int Kin, int Kout>
static size_t run_external_round(int round_idx, double T_out, std::chrono::steady_clock::time_point tw0) {
    FILE* f_out[P_BUCKETS];
    for (int b = 0; b < P_BUCKETS; ++b) {
        f_out[b] = fopen(bucket_path(round_idx, b).c_str(), "wb");
        if (!f_out[b]) { fprintf(stderr, "Open out err r%d_b%d\n", round_idx, b); exit(1); }
    }
    size_t total_out = 0;
    for (int b = 0; b < P_BUCKETS; ++b) {
        std::string in_path = bucket_path(round_idx - 1, b);
        FILE* fin = fopen(in_path.c_str(), "rb");
        if (!fin) { fprintf(stderr, "Open in err %s\n", in_path.c_str()); exit(1); }
        fseeko(fin, 0, SEEK_END);
        size_t cnt = (size_t)ftello(fin) / sizeof(PairK<Kin>);
        fseeko(fin, 0, SEEK_SET);
        std::vector<PairK<Kin>> buf(cnt);
        size_t rd = fread(buf.data(), sizeof(PairK<Kin>), cnt, fin);
        fclose(fin);
        unlink(in_path.c_str());
        buf.resize(rd);
        total_out += stream_merge_bucket_to_files<Kin, Kout>(buf, T_out, f_out);
        std::vector<PairK<Kin>>().swap(buf);
    }
    for (int b = 0; b < P_BUCKETS; ++b) fclose(f_out[b]);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
    printf("  [Streaming Wagner %d/8] K=%d->%d (%zuB->%zuB) | out=%zu | T=2^%.2f | disk=%.2f GB | %.1fs\n",
           round_idx, Kin, Kout, sizeof(PairK<Kin>), sizeof(PairK<Kout>),
           total_out, std::log2(T_out), (double)total_out * (double)sizeof(PairK<Kout>) / 1e9, dt);
    fflush(stdout);
    return total_out;
}

// ============================================================================
// v4 GPU ENGINE: 4 B/pair + K=8 Multi-Batch Recurrence + FP16 cuFFT (1.11 ms/batch!)
// ============================================================================
constexpr int K_BATCH = 8;

__global__ void fold_csr_v4_fp16_k8(const uint32_t* __restrict__ d_off,
                                    const uint32_t* __restrict__ d_packed,
                                    uint32_t F, uint64_t r0, int F_bits, int B_virt, uint64_t maskB,
                                    float out_scale,
                                    __half2* __restrict__ d_buf) {
    uint32_t bin = blockIdx.x * blockDim.x + threadIdx.x;
    if (bin >= F) return;
    uint32_t st = d_off[bin], en = d_off[bin + 1];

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
            rx[k] += c; ry[k] += s;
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
    float best_m = -1.0f; uint64_t best_w = 0; double local_sum = 0.0;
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
            if (s_max[tid + off] > s_max[tid]) { s_max[tid] = s_max[tid + off]; s_w[tid] = s_w[tid + off]; }
        }
        __syncthreads();
    }
    if (tid == 0) { d_blk_max[blockIdx.x] = s_max[0]; d_blk_w[blockIdx.x] = s_w[0]; d_blk_sum[blockIdx.x] = s_sum[0]; }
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
    const int LEAK_BITS = 3;
    const size_t M_ORIG = 500000ULL;          // ONLY 500,000 SIGNATURES (256x fewer than 128M!)
    const size_t N_VIRT_WAGNER = 600000000ULL; // 5 buckets x 120M (< 5 GiB RAM, 19.2 GB peak SSD)
    const int B_VIRT = 40;                     // 16 TB VIRTUAL FFT in ~450 MB VRAM (~4.9 min full sweep!)
    const int F_BITS = 22;
    const uint64_t SEED = 20261128500ULL;

    mkdir("/tmp/wagner_500k", 0755);

    printf("=== 5-BUCKET STREAMING WAGNER (600M) + v4 FP16 K=8 cuFFT (16 TB!) ON ONLY 500,000 SIGS ===\n");
    printf("  Target: Full 256-bit secp256k1 | Leak: %d.00 bits MSB (k < n / 8)\n", LEAK_BITS);
    printf("  Input: ONLY %zu signatures (18 MB!) -> 256x fewer than 128M!\n", M_ORIG);
    printf("  GPU v4: 4 B/pair (256 MB) + K=8 Recurrence + FP16 cuFFT at B=%d (16 TB virt. FFT!)\n", B_VIRT);
    fflush(stdout);

    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 mrng(SEED);
    u256 d_true = rand_mod(mrng, SECP_N);
    double mod_d = u256_to_double(SECP_N);
    double inv_mod_2p32 = 4294967296.0 / mod_d;

    std::vector<PairK<8>> orig(M_ORIG);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937_64 rng(SEED ^ (0x9E3779B97F4A7C15ULL * (tid + 1)));
        #pragma omp for schedule(static)
        for (size_t i = 0; i < M_ORIG; ++i) {
            u256 t = rand_mod(rng, SECP_N);
            u256 k = rand_bits(rng, 256 - LEAK_BITS);
            if (is_zero256(k)) k.w[0] = 1;
            u256 td = mul256_mod(t, d_true, SECP_N);
            u256 u = !lt256(k, td) ? sub256(k, td) : sub256(SECP_N, sub256(td, k));
            PairK<8> pk;
            pk.w[0] = (uint32_t)(t.w[0]);       pk.w[1] = (uint32_t)(t.w[0] >> 32);
            pk.w[2] = (uint32_t)(t.w[1]);       pk.w[3] = (uint32_t)(t.w[1] >> 32);
            pk.w[4] = (uint32_t)(t.w[2]);       pk.w[5] = (uint32_t)(t.w[2] >> 32);
            pk.w[6] = (uint32_t)(t.w[3]);       pk.w[7] = (uint32_t)(t.w[3] >> 32);
            pk.u_phase = (uint32_t)(uint64_t)(u256_to_double(u) * inv_mod_2p32);
            orig[i] = pk;
        }
    }
    __gnu_parallel::sort(
        orig.begin(), orig.end(),
        [](const PairK<8>& a, const PairK<8>& b) { return ltK<8>(a, b); },
        __gnu_parallel::balanced_quicksort_tag()
    );
    printf("  Generated & sorted %zu signatures in %.2fs\n",
           M_ORIG, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    fflush(stdout);

    // Fused Round 1 + Round 2 (Zero disk for Round 1! 19.2 GB peak disk after Round 2!)
    auto tw0 = std::chrono::steady_clock::now();
    double T1 = mod_d * (double)N_VIRT_WAGNER / ((double)M_ORIG * (double)M_ORIG);
    double T2 = T1 / (double)N_VIRT_WAGNER;

    FILE* f_r2[P_BUCKETS];
    for (int b = 0; b < P_BUCKETS; ++b) {
        f_r2[b] = fopen(bucket_path(2, b).c_str(), "wb");
        if (!f_r2[b]) { fprintf(stderr, "Open err r2_b%d\n", b); return 1; }
    }

    size_t n_r2_total = 0;
    for (int s = 0; s < P_BUCKETS; ++s) {
        double lo_s = T1 * (double)s / (double)P_BUCKETS;
        double hi_s = T1 * (double)(s + 1) / (double)P_BUCKETS;

        int nthreads = omp_get_max_threads();
        std::vector<size_t> t_cnt(nthreads, 0);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num(); size_t cnt = 0;
            #pragma omp for schedule(static)
            for (size_t i = 0; i < M_ORIG; ++i) {
                for (size_t w = 1; i + w < M_ORIG; ++w) {
                    double dt = sub_to_double<8>(orig[i + w], orig[i]);
                    if (dt >= hi_s) break;
                    if (dt > 0.0 && dt >= lo_s) cnt++;
                }
            }
            t_cnt[tid] = cnt;
        }
        std::vector<size_t> t_off(nthreads, 0);
        size_t slice_n = t_cnt[0];
        for (int t = 1; t < nthreads; ++t) { t_off[t] = t_off[t - 1] + t_cnt[t - 1]; slice_n += t_cnt[t]; }

        std::vector<PairK<8>> slice(slice_n);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num(); size_t pos = t_off[tid];
            PairK<8> tmp; double val = 0.0;
            #pragma omp for schedule(static)
            for (size_t i = 0; i < M_ORIG; ++i) {
                for (size_t w = 1; i + w < M_ORIG; ++w) {
                    double dt = sub_to_double<8>(orig[i + w], orig[i]);
                    if (dt >= hi_s) break;
                    if (dt > 0.0 && dt >= lo_s) {
                        if (sub_fits_range<8, 8>(orig[i + w], orig[i], hi_s, tmp, val) == 1) slice[pos++] = tmp;
                    }
                }
            }
        }
        size_t w_cnt = stream_merge_bucket_to_files<8, 7>(slice, T2, f_r2);
        n_r2_total += w_cnt;
        std::vector<PairK<8>>().swap(slice);
        printf("    [Fused R1+R2 slice %d/%d] r1_in=%zu -> r2_out=%zu | %.1fs\n",
               s + 1, P_BUCKETS, slice_n, w_cnt,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count());
        fflush(stdout);
    }
    for (int b = 0; b < P_BUCKETS; ++b) fclose(f_r2[b]);
    std::vector<PairK<8>>().swap(orig);

    printf("  [Streaming Wagner 2/8] K=8->7 (36B->32B) | out=%zu | T1=2^%.2f -> T2=2^%.2f | disk=%.2f GB | %.1fs\n",
           n_r2_total, std::log2(T1), std::log2(T2), (double)n_r2_total * 32.0 / 1e9,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count());
    fflush(stdout);

    // External Rounds 3..7 (Disk shrinks: 19.2 -> 16.8 -> 14.4 -> 14.4 -> 12.0 -> 9.6 GB!)
    double T_prev = T2; size_t N_prev = n_r2_total;

    double T3 = T_prev * (double)N_VIRT_WAGNER / ((double)N_prev * (double)N_prev);
    N_prev = run_external_round<7, 6>(3, T3, tw0); T_prev = T3;

    double T4 = T_prev * (double)N_VIRT_WAGNER / ((double)N_prev * (double)N_prev);
    N_prev = run_external_round<6, 5>(4, T4, tw0); T_prev = T4;

    double T5 = T_prev * (double)N_VIRT_WAGNER / ((double)N_prev * (double)N_prev);
    N_prev = run_external_round<5, 5>(5, T5, tw0); T_prev = T5; // 2^130.7 > 2^128 -> stay K=5

    double T6 = T_prev * (double)N_VIRT_WAGNER / ((double)N_prev * (double)N_prev);
    N_prev = run_external_round<5, 4>(6, T6, tw0); T_prev = T6; // 2^101.5 < 2^128 -> K=4

    double T7 = T_prev * (double)N_VIRT_WAGNER / ((double)N_prev * (double)N_prev);
    N_prev = run_external_round<4, 3>(7, T7, tw0); T_prev = T7; // 2^72.3 < 2^96 -> K=3

    // Round 8: collect all pairs < 2^40 directly into RAM!
    const uint64_t N_virt = 1ULL << B_VIRT;
    const uint64_t maskB = N_virt - 1ULL;
    std::vector<PairK<2>> final_pairs;
    final_pairs.reserve(72000000ULL);
    for (int b = 0; b < P_BUCKETS; ++b) {
        std::string in_path = bucket_path(7, b);
        FILE* fin = fopen(in_path.c_str(), "rb");
        fseeko(fin, 0, SEEK_END);
        size_t cnt = (size_t)ftello(fin) / sizeof(PairK<3>);
        fseeko(fin, 0, SEEK_SET);
        std::vector<PairK<3>> buf(cnt);
        size_t rd = fread(buf.data(), sizeof(PairK<3>), cnt, fin);
        fclose(fin);
        unlink(in_path.c_str());
        buf.resize(rd);

        __gnu_parallel::sort(
            buf.begin(), buf.end(),
            [](const PairK<3>& a, const PairK<3>& b) { return ltK<3>(a, b); },
            __gnu_parallel::balanced_quicksort_tag()
        );
        #pragma omp parallel
        {
            std::vector<PairK<2>> loc; loc.reserve(2000000);
            PairK<2> tmp; double val = 0.0;
            #pragma omp for schedule(static)
            for (size_t i = 0; i < buf.size(); ++i) {
                for (size_t w = 1; i + w < buf.size(); ++w) {
                    int st = sub_fits_range<3, 2>(buf[i + w], buf[i], (double)maskB, tmp, val);
                    if (st < 0) break;
                    if (st == 1) loc.push_back(tmp);
                }
            }
            #pragma omp critical
            { final_pairs.insert(final_pairs.end(), loc.begin(), loc.end()); }
        }
        std::vector<PairK<3>>().swap(buf);
    }
    rmdir("/tmp/wagner_500k");

    double t_wag = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
    printf("  [Streaming Wagner 8/8] harvested %zu pairs < 2^%d in %.1fs total Wagner!\n",
           final_pairs.size(), B_VIRT, t_wag);
    fflush(stdout);

    // Pack into 4 B/pair CSR for v4 FP16 K=8 cuFFT (cap M = 64M -> 256 MB VRAM!)
    uint32_t F = 1U << F_BITS, F_mask = F - 1U;
    std::vector<uint32_t> counts(F, 0);
    const size_t M_CAP = 64000000ULL;
    size_t M = 0;
    for (const auto& p : final_pairs) {
        uint64_t t64 = ((uint64_t)p.w[1] << 32) | (uint64_t)p.w[0];
        if (t64 < N_virt && M < M_CAP) { counts[(uint32_t)(t64 & F_mask)]++; M++; }
    }
    std::vector<uint32_t> h_off(F + 1, 0);
    for (uint32_t b = 0; b < F; ++b) h_off[b + 1] = h_off[b] + counts[b];
    std::vector<uint32_t> cur = h_off;
    std::vector<uint32_t> h_packed(M);
    size_t added = 0;
    for (const auto& p : final_pairs) {
        uint64_t t64 = ((uint64_t)p.w[1] << 32) | (uint64_t)p.w[0];
        if (t64 < N_virt && added < M) {
            uint32_t bin = (uint32_t)(t64 & F_mask);
            uint32_t thi = (uint32_t)(t64 >> F_BITS); // 18 bits!
            uint32_t u14 = p.u_phase >> 18;           // 14 bits!
            h_packed[cur[bin]++] = (thi << 14) | u14;
            added++;
        }
    }
    std::vector<PairK<2>>().swap(final_pairs);
    std::vector<uint32_t>().swap(counts);
    std::vector<uint32_t>().swap(cur);

    printf("  CSR packed M=%zu pairs (4 B/pair = %.1f MB) | ideal SNR ~ %.2f\n",
           M, (double)M * 4.0 / 1e6, std::sqrt((double)M) * std::pow(0.97449536, 256.0));
    fflush(stdout);

    // v4 GPU Engine (B = 40, 262,144 batches = 32,768 K=8 passes -> ~4.87 min full sweep!)
    auto tg0 = std::chrono::steady_clock::now();
    int shift_r = B_VIRT - F_BITS;
    uint64_t n_batches = 1ULL << shift_r;
    uint64_t true_w = ((uint64_t)std::llround((u256_to_double(d_true) / mod_d) * (double)N_virt)) & maskB;

    uint32_t *d_off, *d_packed; __half2* d_buf;
    float* d_bmax; uint64_t* d_bw; double* d_bsum;
    double *d_best_m2, *d_sum_m2; uint64_t* d_best_w;

    cudaMalloc(&d_off, (F + 1) * sizeof(uint32_t));
    cudaMalloc(&d_packed, M * sizeof(uint32_t));
    cudaMalloc(&d_buf, (size_t)K_BATCH * F * sizeof(__half2));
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

    cufftHandle plan; cufftCreate(&plan);
    long long n_fft[1] = {(long long)F}; size_t worksize = 0;
    cufftXtMakePlanMany(plan, 1, n_fft, NULL, 1, F, CUDA_C_16F,
                        NULL, 1, F, CUDA_C_16F, K_BATCH, &worksize, CUDA_C_16F);

    int csr_blks = (int)((F + 255) / 256);
    float out_scale = 0.03125f;
    double global_best_m2 = -1.0, total_sum_m2 = 0.0;
    uint64_t global_best_w = 0, batches_done = 0;
    const double EARLY_STOP_SNR = 7.40;

    for (uint64_t r = 0; r < n_batches; r += K_BATCH) {
        fold_csr_v4_fp16_k8<<<csr_blks, 256>>>(d_off, d_packed, F, r, F_BITS, B_VIRT, maskB, out_scale, d_buf);
        cufftXtExec(plan, d_buf, d_buf, CUFFT_INVERSE);
        reduce_fp16_k8_kernel<<<256, 256>>>(d_buf, F, r, shift_r, d_bmax, d_bw, d_bsum);
        accum_k8_kernel<<<1, 1>>>(d_bmax, d_bw, d_bsum, 256, d_best_m2, d_best_w, d_sum_m2);

        batches_done = r + K_BATCH;
        if (batches_done % 4096 == 0 || batches_done == n_batches) {
            cudaMemcpy(&global_best_m2, d_best_m2, sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(&global_best_w, d_best_w, sizeof(uint64_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&total_sum_m2, d_sum_m2, sizeof(double), cudaMemcpyDeviceToHost);
            double rms_cur = std::sqrt(total_sum_m2 / ((double)batches_done * (double)F));
            double snr_cur = std::sqrt(global_best_m2) / std::max(1e-9, rms_cur);
            if (batches_done % 16384 == 0 || batches_done == n_batches || snr_cur >= EARLY_STOP_SNR) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
                double ms_per = 1000.0 * dt / (double)batches_done;
                double eta_min = (ms_per * (double)(n_batches - batches_done)) / 60000.0;
                printf("  [v4 GPU batch %6llu / %llu] %.1fs (%.2f ms/batch) | best SNR=%.2f | ETA=%.2f min\n",
                       (unsigned long long)batches_done, (unsigned long long)n_batches, dt, ms_per, snr_cur, eta_min);
                fflush(stdout);
            }
            if (snr_cur >= EARLY_STOP_SNR) {
                printf("  [ZK EARLY-STOP] SNR=%.2f >= %.2f at batch %llu/%llu!\n",
                       snr_cur, EARLY_STOP_SNR, (unsigned long long)batches_done, (unsigned long long)n_batches);
                fflush(stdout);
                break;
            }
        }
    }

    double t_gpu = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
    double t_all = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double rms = std::sqrt(total_sum_m2 / ((double)batches_done * (double)F));
    double snr = std::sqrt(global_best_m2) / std::max(1e-9, rms);
    uint64_t dist = std::min((global_best_w + N_virt - true_w) & maskB, (true_w + N_virt - global_best_w) & maskB);

    printf("\n=== 500,000-SIG 3.00-BIT 256-BIT RECORD (5-BUCKET 600M + v4 16 TB FP16 cuFFT) ===\n");
    printf("  GPU Time: %.2fs | Total Time: %.2fs | B=%d (%llu/%llu batches)\n",
           t_gpu, t_all, B_VIRT, (unsigned long long)batches_done, (unsigned long long)n_batches);
    printf("  Top-%db Key Match: dist = %llu / 2^%d | FINAL SNR = %.2f | %s\n",
           B_VIRT, (unsigned long long)dist, B_VIRT, snr, (dist <= 2 ? "SOLVED!" : "FAILED"));
    fflush(stdout);

    cufftDestroy(plan);
    cudaFree(d_off); cudaFree(d_packed); cudaFree(d_buf);
    cudaFree(d_bmax); cudaFree(d_bw); cudaFree(d_bsum);
    cudaFree(d_best_m2); cudaFree(d_best_w); cudaFree(d_sum_m2);
    return 0;
}
