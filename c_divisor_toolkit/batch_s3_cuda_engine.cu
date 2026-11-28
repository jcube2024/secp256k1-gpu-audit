// CUDA Batch-S3 Engine (X-only Vieta S3 + Warp-Tree Montgomery Batch Inversion + 2D C-BSGS)
// Совместим по CLI с batch_s3_engine.cpp; использует PTX арифметику secp256k1_fast_ops.cuh на GPU
// с точным GMP-фолбэком для нестандартных тестовых кривых.

#include <cuda_runtime.h>
#include <gmpxx.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "../interval_solver/gpu/secp256k1_fast_ops.cuh"

#define CUDA_CHECK(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            std::cerr << "CUDA error " << cudaGetErrorString(_err) << " at " << __FILE__ << ":"  \
                      << __LINE__ << "\n";                                                       \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

// ---------------- Host GMP helpers ----------------

struct GmpPoint {
    mpz_class x;
    mpz_class y;
    bool inf = false;
};

struct GmpCurve {
    mpz_class p, n, b;
    GmpPoint g;
};

static inline mpz_class mod_p(const mpz_class &v, const mpz_class &p) {
    mpz_class r = v % p;
    if (r < 0) r += p;
    return r;
}

static inline mpz_class mod_inv(const mpz_class &a, const mpz_class &m) {
    mpz_class inv;
    mpz_class am = ((a % m) + m) % m;
    if (mpz_invert(inv.get_mpz_t(), am.get_mpz_t(), m.get_mpz_t()) == 0) {
        return 0;
    }
    return inv;
}

static GmpPoint gmp_ec_neg(const GmpPoint &pt, const GmpCurve &c) {
    if (pt.inf) return pt;
    return {pt.x, mod_p(-pt.y, c.p), false};
}

static GmpPoint gmp_ec_add(const GmpPoint &p1, const GmpPoint &p2, const GmpCurve &c) {
    if (p1.inf) return p2;
    if (p2.inf) return p1;
    if (p1.x == p2.x) {
        if (mod_p(p1.y + p2.y, c.p) == 0) {
            return {0, 0, true};
        }
        mpz_class num = mod_p(3 * p1.x * p1.x, c.p);
        mpz_class den = mod_inv(mod_p(2 * p1.y, c.p), c.p);
        mpz_class lam = mod_p(num * den, c.p);
        mpz_class xr = mod_p(lam * lam - 2 * p1.x, c.p);
        mpz_class yr = mod_p(lam * (p1.x - xr) - p1.y, c.p);
        return {xr, yr, false};
    }
    mpz_class lam = mod_p((p2.y - p1.y) * mod_inv(p2.x - p1.x, c.p), c.p);
    mpz_class xr = mod_p(lam * lam - p1.x - p2.x, c.p);
    mpz_class yr = mod_p(lam * (p1.x - xr) - p1.y, c.p);
    return {xr, yr, false};
}

static GmpPoint gmp_ec_mul(mpz_class k, GmpPoint pt, const GmpCurve &c) {
    k = ((k % c.n) + c.n) % c.n;
    GmpPoint res{0, 0, true};
    while (k > 0) {
        if (mpz_odd_p(k.get_mpz_t())) {
            res = gmp_ec_add(res, pt, c);
        }
        pt = gmp_ec_add(pt, pt, c);
        k >>= 1;
    }
    return res;
}

static u256 mpz_to_u256(const mpz_class &x, const mpz_class &p) {
    mpz_class m = mod_p(x, p);
    u256 r{{0ULL, 0ULL, 0ULL, 0ULL}};
    size_t count = 0;
    mpz_export(r.v, &count, -1, sizeof(uint64_t), 0, 0, m.get_mpz_t());
    return r;
}

// ---------------- Device Jacobian EC helpers (using fp_* PTX) ----------------

__device__ __forceinline__ bool j_is_inf(const PointJ &p) {
    return u256_is_zero(p.z);
}

__device__ __forceinline__ void j_set_inf(PointJ &p) {
    p.x.v[0] = p.x.v[1] = p.x.v[2] = p.x.v[3] = 0ULL;
    p.y.v[0] = 1ULL; p.y.v[1] = p.y.v[2] = p.y.v[3] = 0ULL;
    p.z.v[0] = p.z.v[1] = p.z.v[2] = p.z.v[3] = 0ULL;
}

__device__ void j_double(PointJ &r, const PointJ &p) {
    if (j_is_inf(p) || u256_is_zero(p.y)) {
        j_set_inf(r);
        return;
    }
    u256 Y2, S, M, X3, Y3, Z3, tmp;
    fp_sqr(Y2, p.y);
    fp_mul(S, p.x, Y2);
    fp_add(S, S, S);
    fp_add(S, S, S);

    fp_sqr(M, p.x);
    fp_add(tmp, M, M);
    fp_add(M, tmp, M);

    fp_sqr(X3, M);
    fp_sub(X3, X3, S);
    fp_sub(X3, X3, S);

    fp_mul(Z3, p.y, p.z);
    fp_add(Z3, Z3, Z3);

    fp_sub(tmp, S, X3);
    fp_mul(Y3, M, tmp);

    fp_sqr(tmp, Y2);
    fp_add(tmp, tmp, tmp);
    fp_add(tmp, tmp, tmp);
    fp_add(tmp, tmp, tmp);
    fp_sub(Y3, Y3, tmp);

    r.x = X3;
    r.y = Y3;
    r.z = Z3;
}

__device__ void j_add_mixed(PointJ &r, const PointJ &p1, const PointA &p2) {
    if (j_is_inf(p1)) {
        r.x = p2.x;
        r.y = p2.y;
        r.z.v[0] = 1ULL; r.z.v[1] = r.z.v[2] = r.z.v[3] = 0ULL;
        return;
    }
    u256 Z1Z1, U2, S2, H, HH, I, J, R, V, X3, Y3, Z3, tmp;
    fp_sqr(Z1Z1, p1.z);
    fp_mul(U2, p2.x, Z1Z1);

    fp_mul(tmp, p2.y, p1.z);
    fp_mul(S2, tmp, Z1Z1);

    if (u256_cmp(p1.x, U2) == 0) {
        if (u256_cmp(p1.y, S2) != 0) {
            j_set_inf(r);
            return;
        }
        j_double(r, p1);
        return;
    }

    fp_sub(H, U2, p1.x);
    fp_sqr(HH, H);
    fp_add(I, HH, HH);
    fp_add(I, I, I);
    fp_mul(J, H, I);

    fp_sub(R, S2, p1.y);
    fp_add(R, R, R);

    fp_mul(V, p1.x, I);

    fp_sqr(X3, R);
    fp_sub(X3, X3, J);
    fp_sub(X3, X3, V);
    fp_sub(X3, X3, V);

    fp_sub(tmp, V, X3);
    fp_mul(Y3, R, tmp);

    fp_mul(tmp, p1.y, J);
    fp_add(tmp, tmp, tmp);
    fp_sub(Y3, Y3, tmp);

    fp_mul(Z3, p1.z, H);
    fp_add(Z3, Z3, Z3);

    r.x = X3;
    r.y = Y3;
    r.z = Z3;
}

__device__ void j_mul_u64(PointJ &res, const PointA &base, uint64_t k) {
    j_set_inf(res);
    if (k == 0ULL) return;
    int msb = 63 - __clzll(k);
    for (int b = msb; b >= 0; --b) {
        j_double(res, res);
        if ((k >> b) & 1ULL) {
            j_add_mixed(res, res, base);
        }
    }
}

__device__ void j_add_full(PointJ &r, const PointJ &p1, const PointJ &p2) {
    if (j_is_inf(p1)) { r = p2; return; }
    if (j_is_inf(p2)) { r = p1; return; }
    u256 Z1Z1, Z2Z2, U1, U2, S1, S2, H, I, J, R, V, X3, Y3, Z3, tmp;
    fp_sqr(Z1Z1, p1.z);
    fp_sqr(Z2Z2, p2.z);
    fp_mul(U1, p1.x, Z2Z2);
    fp_mul(U2, p2.x, Z1Z1);
    fp_mul(tmp, p1.y, p2.z);
    fp_mul(S1, tmp, Z2Z2);
    fp_mul(tmp, p2.y, p1.z);
    fp_mul(S2, tmp, Z1Z1);
    if (u256_cmp(U1, U2) == 0) {
        if (u256_cmp(S1, S2) != 0) {
            j_set_inf(r);
        } else {
            j_double(r, p1);
        }
        return;
    }
    fp_sub(H, U2, U1);
    fp_add(tmp, H, H);
    fp_sqr(I, tmp);
    fp_mul(J, H, I);
    fp_sub(R, S2, S1);
    fp_add(R, R, R);
    fp_mul(V, U1, I);
    fp_sqr(X3, R);
    fp_sub(X3, X3, J);
    fp_sub(X3, X3, V);
    fp_sub(X3, X3, V);
    fp_sub(tmp, V, X3);
    fp_mul(Y3, R, tmp);
    fp_mul(tmp, S1, J);
    fp_add(tmp, tmp, tmp);
    fp_sub(Y3, Y3, tmp);
    fp_add(tmp, p1.z, p2.z);
    fp_sqr(tmp, tmp);
    fp_sub(tmp, tmp, Z1Z1);
    fp_sub(tmp, tmp, Z2Z2);
    fp_mul(Z3, tmp, H);
    r.x = X3; r.y = Y3; r.z = Z3;
}

__device__ __forceinline__ void reconstruct_qd_tr1(
    PointJ &out,
    const PointA &Q_D,
    bool qd_inf,
    const PointA &H2_neg,
    uint64_t t,
    const PointA &H1_tilde,
    uint64_t r1
) {
    PointJ pt, pr;
    j_mul_u64(pt, H2_neg, t);
    if (!qd_inf) {
        j_add_mixed(pt, pt, Q_D);
    }
    j_mul_u64(pr, H1_tilde, r1);
    j_add_full(out, pt, pr);
}

__device__ __forceinline__ void j_to_affine_x(u256 &x_out, bool &is_inf, const PointJ &p) {
    if (j_is_inf(p)) {
        is_inf = true;
        x_out.v[0] = x_out.v[1] = x_out.v[2] = x_out.v[3] = 0ULL;
        return;
    }
    u256 zinv = fp_inv_by_val(p.z);
    u256 zinv2;
    fp_sqr(zinv2, zinv);
    fp_mul(x_out, p.x, zinv2);
    is_inf = false;
}

// ---------------- Hash Table, Compact 6x21b Fingerprint Buckets & Hit Buffer ----------------

struct HitItem {
    uint64_t t;
    uint64_t r1;
    uint64_t q_cand;
};

__device__ __forceinline__ uint64_t splitmix64_dev(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t hash_x_dev(const u256 &x, bool is_inf) {
    if (is_inf) {
        return splitmix64_dev(0xCAFEBABEDEADBEEFULL);
    }
    uint64_t h = splitmix64_dev(x.v[0] ^ 0xA0761D6478BD642FULL);
    h = splitmix64_dev(h ^ x.v[1]);
    h = splitmix64_dev(h ^ x.v[2]);
    h = splitmix64_dev(h ^ x.v[3]);
    return h;
}

// Packed 64-bit slot: [top 34 bits of hash | (q + 1) in low 30 bits]. Empty slot = 0ULL.
__device__ __forceinline__ void ht_insert_dev(
    uint64_t * __restrict__ ht,
    uint64_t ht_mask,
    uint32_t * __restrict__ d_bloom,
    uint64_t bloom_bit_mask,
    const u256 &x,
    bool is_inf,
    uint32_t q
) {
    uint64_t h = hash_x_dev(x, is_inf);
    if (d_bloom != nullptr) {
        uint32_t b1 = (uint32_t)(h & bloom_bit_mask);
        uint32_t b2 = (uint32_t)((h >> 24) & bloom_bit_mask);
        atomicOr(&d_bloom[b1 >> 5], 1U << (b1 & 31U));
        atomicOr(&d_bloom[b2 >> 5], 1U << (b2 & 31U));
    }
    uint64_t tag_hi = h & ~0x3FFFFFFFULL;
    uint64_t val = tag_hi | ((uint64_t)q + 1ULL);
    uint64_t pos = h & ht_mask;
    while (true) {
        uint64_t old = atomicCAS((unsigned long long *)&ht[pos], 0ULL, (unsigned long long)val);
        if (old == 0ULL) return;
        pos = (pos + 1ULL) & ht_mask;
    }
}

__device__ __forceinline__ void ht_lookup_dev(
    const uint64_t * __restrict__ ht,
    uint64_t ht_mask,
    const uint32_t * __restrict__ d_bloom,
    uint64_t bloom_bit_mask,
    const u256 &x,
    bool is_inf,
    const uint64_t * __restrict__ t_arr,
    uint64_t gid,
    uint64_t r1,
    HitItem * __restrict__ hits,
    uint32_t * __restrict__ hit_count,
    uint32_t max_hits
) {
    uint64_t h = hash_x_dev(x, is_inf);
    if (d_bloom != nullptr) {
        uint32_t b1 = (uint32_t)(h & bloom_bit_mask);
        if (((d_bloom[b1 >> 5] >> (b1 & 31U)) & 1U) == 0U) return;
        uint32_t b2 = (uint32_t)((h >> 24) & bloom_bit_mask);
        if (((d_bloom[b2 >> 5] >> (b2 & 31U)) & 1U) == 0U) return;
    }
    uint64_t tag_hi = h & ~0x3FFFFFFFULL;
    uint64_t pos = h & ht_mask;
    while (true) {
        uint64_t entry = ht[pos];
        if (entry == 0ULL) return;
        if ((entry & ~0x3FFFFFFFULL) == tag_hi) {
            uint32_t idx = atomicAdd(hit_count, 1U);
            if (idx < max_hits) {
                hits[idx].t = t_arr[gid];
                hits[idx].r1 = r1;
                hits[idx].q_cand = (uint64_t)((uint32_t)(entry & 0x3FFFFFFFULL) - 1U);
            }
        }
        pos = (pos + 1ULL) & ht_mask;
    }
}

// --- Compact Mode 2: 6 x 21-bit fingerprints per 16-byte ulonglong2 bucket ---

__device__ __forceinline__ bool fp_try_insert_word(unsigned long long *wptr, uint32_t fp21) {
    uint64_t cur = (uint64_t)(*wptr);
    while (true) {
        int shift = -1;
        if ((cur & 0x1FFFFFULL) == 0ULL) shift = 0;
        else if (((cur >> 21) & 0x1FFFFFULL) == 0ULL) shift = 21;
        else if (((cur >> 42) & 0x1FFFFFULL) == 0ULL) shift = 42;
        else return false;
        uint64_t next = cur | ((uint64_t)fp21 << shift);
        uint64_t old = (uint64_t)atomicCAS(wptr, (unsigned long long)cur, (unsigned long long)next);
        if (old == cur) return true;
        cur = old;
    }
}

__device__ __forceinline__ bool word_has_fp21(uint64_t w, uint32_t fp21) {
    return ((uint32_t)(w & 0x1FFFFFULL) == fp21)
        || ((uint32_t)((w >> 21) & 0x1FFFFFULL) == fp21)
        || ((uint32_t)((w >> 42) & 0x1FFFFFULL) == fp21);
}

__device__ __forceinline__ void fp_insert_6x21(
    ulonglong2 * __restrict__ buckets,
    uint64_t n_buckets,
    const u256 &x,
    bool is_inf
) {
    uint64_t h = hash_x_dev(x, is_inf);
    uint64_t h2 = splitmix64_dev(h ^ 0xD6E8FEB86659FD93ULL);
    uint32_t fp21 = (uint32_t)(h2 & 0x1FFFFFULL);
    if (fp21 == 0U) fp21 = 1U;
    uint64_t b1 = (uint64_t)(((unsigned __int128)(uint32_t)h * n_buckets) >> 32);
    if (fp_try_insert_word(&buckets[b1].x, fp21)) return;
    if (fp_try_insert_word(&buckets[b1].y, fp21)) return;
    uint64_t b = (uint64_t)(((unsigned __int128)(uint32_t)(h >> 32) * n_buckets) >> 32);
    while (true) {
        if (fp_try_insert_word(&buckets[b].x, fp21)) return;
        if (fp_try_insert_word(&buckets[b].y, fp21)) return;
        b += 1ULL;
        if (b >= n_buckets) b = 0ULL;
    }
}

__device__ __forceinline__ void fp_lookup_6x21(
    const ulonglong2 * __restrict__ buckets,
    uint64_t n_buckets,
    const u256 &x,
    bool is_inf,
    const uint64_t * __restrict__ t_arr,
    uint64_t gid,
    uint64_t r1,
    HitItem * __restrict__ hits,
    uint32_t * __restrict__ hit_count,
    uint32_t max_hits
) {
    uint64_t h = hash_x_dev(x, is_inf);
    uint64_t h2 = splitmix64_dev(h ^ 0xD6E8FEB86659FD93ULL);
    uint32_t fp21 = (uint32_t)(h2 & 0x1FFFFFULL);
    if (fp21 == 0U) fp21 = 1U;
    uint64_t b1 = (uint64_t)(((unsigned __int128)(uint32_t)h * n_buckets) >> 32);
    ulonglong2 blk = __ldg(&buckets[b1]);
    if (word_has_fp21(blk.x, fp21) || word_has_fp21(blk.y, fp21)) {
        uint32_t idx = atomicAdd(hit_count, 1U);
        if (idx < max_hits) {
            hits[idx].t = t_arr[gid];
            hits[idx].r1 = r1;
            hits[idx].q_cand = 0ULL;
        }
        return;
    }
    if ((blk.y >> 42) == 0ULL) return;
    uint64_t b = (uint64_t)(((unsigned __int128)(uint32_t)(h >> 32) * n_buckets) >> 32);
    while (true) {
        ulonglong2 blk2 = __ldg(&buckets[b]);
        if (word_has_fp21(blk2.x, fp21) || word_has_fp21(blk2.y, fp21)) {
            uint32_t idx = atomicAdd(hit_count, 1U);
            if (idx < max_hits) {
                hits[idx].t = t_arr[gid];
                hits[idx].r1 = r1;
                hits[idx].q_cand = 0ULL;
            }
            return;
        }
        if ((blk2.y >> 42) == 0ULL) return;
        b += 1ULL;
        if (b >= n_buckets) b = 0ULL;
    }
}

__device__ __forceinline__ void ver_ht_check_dev(
    const uint64_t * __restrict__ ver_ht,
    uint64_t ver_mask,
    const u256 &x,
    bool is_inf,
    uint64_t t,
    uint64_t r1,
    uint64_t j_step,
    uint64_t stride_S,
    uint64_t q_max,
    HitItem * __restrict__ exact_hits,
    uint32_t * __restrict__ exact_count,
    uint32_t max_exact
) {
    uint64_t h = hash_x_dev(x, is_inf);
    uint64_t tag_hi = h & ~0x3FFFFFFFULL;
    uint64_t pos = h & ver_mask;
    while (true) {
        uint64_t entry = ver_ht[pos];
        if (entry == 0ULL) return;
        if ((entry & ~0x3FFFFFFFULL) == tag_hi) {
            uint64_t b = (uint64_t)((uint32_t)(entry & 0x3FFFFFFFULL) - 1U);
            uint64_t base = j_step * stride_S;
            if (base + b <= q_max) {
                uint32_t idx = atomicAdd(exact_count, 1U);
                if (idx < max_exact) {
                    exact_hits[idx] = {t, r1, base + b};
                }
            }
            if (j_step > 0ULL && base >= b && base - b <= q_max) {
                uint32_t idx = atomicAdd(exact_count, 1U);
                if (idx < max_exact) {
                    exact_hits[idx] = {t, r1, base - b};
                }
            }
        }
        pos = (pos + 1ULL) & ver_mask;
    }
}

// ---------------- Warp-32 Binary-Tree Montgomery Inversion ----------------

__device__ __forceinline__ u256 warp_inv_tree(
    const u256 &val,
    bool is_zero,
    u256 *warp_tree,
    uint32_t lane
) {
    u256 one;
    one.v[0] = 1ULL; one.v[1] = one.v[2] = one.v[3] = 0ULL;
    warp_tree[32 + lane] = is_zero ? one : val;
    __syncwarp();

    if (lane < 16) fp_mul(warp_tree[16 + lane], warp_tree[32 + 2 * lane], warp_tree[32 + 2 * lane + 1]);
    __syncwarp();
    if (lane < 8)  fp_mul(warp_tree[8  + lane], warp_tree[16 + 2 * lane], warp_tree[16 + 2 * lane + 1]);
    __syncwarp();
    if (lane < 4)  fp_mul(warp_tree[4  + lane], warp_tree[8  + 2 * lane], warp_tree[8  + 2 * lane + 1]);
    __syncwarp();
    if (lane < 2)  fp_mul(warp_tree[2  + lane], warp_tree[4  + 2 * lane], warp_tree[4  + 2 * lane + 1]);
    __syncwarp();
    if (lane == 0) {
        u256 root;
        fp_mul(root, warp_tree[2], warp_tree[3]);
        warp_tree[1] = fp_inv_by_val(root);
    }
    __syncwarp();

    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        u256 res_node;
        bool act = (lane < (uint32_t)(2 * s));
        if (act) {
            uint32_t child = (uint32_t)(2 * s) + lane;
            u256 inv_p = warp_tree[child >> 1];
            u256 sib   = warp_tree[child ^ 1U];
            fp_mul(res_node, inv_p, sib);
        }
        __syncwarp();
        if (act) {
            warp_tree[2 * s + lane] = res_node;
        }
        __syncwarp();
    }

    if (is_zero) {
        u256 z;
        z.v[0] = z.v[1] = z.v[2] = z.v[3] = 0ULL;
        return z;
    }
    return warp_tree[32 + lane];
}

// Helper: one S3 step across K_CHAIN slots per thread using 1 warp-tree inversion (32*K_CHAIN chains)
template <int K_CHAIN>
__device__ __forceinline__ void s3_kstep_warp(
    u256 x_curr[K_CHAIN],
    u256 x_prev[K_CHAIN],
    uint32_t &inf_curr_mask,
    uint32_t &inf_prev_mask,
    const u256 &xH,
    const u256 &x2H,
    const u256 &two_b,
    u256 *warp_tree,
    uint32_t lane
) {
    u256 pref[K_CHAIN];
    uint32_t degen_mask = 0U;

    u256 one;
    one.v[0] = 1ULL; one.v[1] = one.v[2] = one.v[3] = 0ULL;

    #pragma unroll
    for (int k = 0; k < K_CHAIN; ++k) {
        bool inf_c = (inf_curr_mask >> k) & 1U;
        u256 d;
        fp_sub(d, x_curr[k], xH);
        bool deg = inf_c || u256_is_zero(d);
        if (deg) degen_mask |= (1U << k);

        u256 d2;
        fp_sqr(d2, d);
        u256 d2_safe = deg ? one : d2;

        if (k == 0) {
            pref[0] = d2_safe;
        } else {
            fp_mul(pref[k], pref[k - 1], d2_safe);
        }
    }

    u256 inv_prod = warp_inv_tree(pref[K_CHAIN - 1], false, warp_tree, lane);

    #pragma unroll
    for (int k = K_CHAIN - 1; k >= 0; --k) {
        bool is_deg = ((degen_mask >> k) & 1U) != 0U;
        u256 inv_d2;
        if (k == 0) {
            inv_d2 = inv_prod;
        } else {
            fp_mul(inv_d2, inv_prod, pref[k - 1]);
            if (!is_deg) {
                u256 d, d2;
                fp_sub(d, x_curr[k], xH);
                fp_sqr(d2, d);
                fp_mul(inv_prod, inv_prod, d2);
            }
        }

        u256 x_next;
        bool inf_next = false;
        bool inf_c = (inf_curr_mask >> k) & 1U;
        bool inf_p = (inf_prev_mask >> k) & 1U;

        if (!is_deg) {
            // num = 2 * ((x_curr + xH) * x_curr * xH + 2b) computed lazily here to save K_CHAIN*8 regs
            u256 sx, xx, prod, t, num, tmp;
            fp_add(sx, x_curr[k], xH);
            fp_mul(xx, x_curr[k], xH);
            fp_mul(prod, sx, xx);
            fp_add(t, prod, two_b);
            fp_add(num, t, t);
            fp_mul(tmp, num, inv_d2);
            fp_sub(x_next, tmp, x_prev[k]);
        } else if (inf_c) {
            x_next = xH;
            inf_next = false;
        } else {
            if (inf_p) {
                x_next = x2H;
                inf_next = false;
            } else {
                x_next.v[0] = x_next.v[1] = x_next.v[2] = x_next.v[3] = 0ULL;
                inf_next = true;
            }
        }

        x_prev[k] = x_curr[k];
        x_curr[k] = x_next;
        if (inf_c) inf_prev_mask |= (1U << k); else inf_prev_mask &= ~(1U << k);
        if (inf_next) inf_curr_mask |= (1U << k); else inf_curr_mask &= ~(1U << k);
    }
}

// ---------------- Bench Kernels ----------------

template <int K_CHAIN, int BLOCK_THREADS>
__global__ void bench_s3_kernel(
    u256 * __restrict__ d_curr,
    u256 * __restrict__ d_prev,
    const u256 xH,
    const u256 x2H,
    uint32_t steps,
    uint64_t * __restrict__ d_sink
) {
    __shared__ u256 smem_tree[(BLOCK_THREADS / 32) * 64];
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31U;
    u256 *warp_tree = &smem_tree[warp_in_blk * 64];

    u256 two_b;
    two_b.v[0] = 14ULL; two_b.v[1] = two_b.v[2] = two_b.v[3] = 0ULL;

    u256 x_curr[K_CHAIN], x_prev[K_CHAIN];
    uint32_t inf_c = 0U, inf_p = 0U;
    uint32_t stride = gridDim.x * blockDim.x;
    #pragma unroll
    for (int k = 0; k < K_CHAIN; ++k) {
        uint32_t idx = tid + k * stride;
        x_curr[k] = d_curr[idx];
        x_prev[k] = d_prev[idx];
    }

    for (uint32_t s = 0; s < steps; ++s) {
        s3_kstep_warp<K_CHAIN>(x_curr, x_prev, inf_c, inf_p, xH, x2H, two_b, warp_tree, lane);
    }

    uint64_t acc = 0ULL;
    #pragma unroll
    for (int k = 0; k < K_CHAIN; ++k) {
        uint32_t idx = tid + k * stride;
        d_curr[idx] = x_curr[k];
        d_prev[idx] = x_prev[k];
        acc ^= x_curr[k].v[0];
    }
    if (tid == 0) d_sink[0] = acc;
}

// ---------------- Offline Table Build Kernel ----------------

// Builds offline table [0 .. q_max] into either exact d_ht or compact 6x21b d_buckets (+ optional d_ver_ht [0..ver_max]).
template <int BLOCK_THREADS, bool USE_COMPACT_FP>
__global__ void build_offline_ht_kernel(
    uint64_t * __restrict__ d_ht,
    uint64_t ht_mask,
    uint32_t * __restrict__ d_bloom,
    uint64_t bloom_bit_mask,
    ulonglong2 * __restrict__ d_buckets,
    uint64_t n_buckets,
    uint64_t * __restrict__ d_ver_ht,
    uint64_t ver_mask,
    uint64_t ver_max,
    uint64_t q_max,
    const PointA G_pt,
    const u256 x2G
) {
    __shared__ u256 smem_tree[(BLOCK_THREADS / 32) * 64];
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total_threads = gridDim.x * blockDim.x;
    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31U;
    u256 *warp_tree = &smem_tree[warp_in_blk * 64];

    uint64_t total_items = q_max + 1ULL;
    uint64_t chunk = (total_items + total_threads - 1ULL) / total_threads;
    uint64_t q_start = (uint64_t)tid * chunk;
    uint64_t q_end = q_start + chunk;
    if (q_end > total_items) q_end = total_items;

    auto record_entry = [&](const u256 &x, bool is_inf, uint64_t q) {
        if constexpr (USE_COMPACT_FP) {
            fp_insert_6x21(d_buckets, n_buckets, x, is_inf);
            if (d_ver_ht != nullptr && q <= ver_max) {
                ht_insert_dev(d_ver_ht, ver_mask, nullptr, 0ULL, x, is_inf, (uint32_t)q);
            }
        } else {
            ht_insert_dev(d_ht, ht_mask, d_bloom, bloom_bit_mask, x, is_inf, (uint32_t)q);
        }
    };

    u256 x_c, x_p;
    bool inf_c = false, inf_p = false;

    if (q_start < q_end) {
        PointJ p0;
        j_mul_u64(p0, G_pt, q_start);
        j_to_affine_x(x_p, inf_p, p0);
        record_entry(x_p, inf_p, q_start);

        if (q_start + 1ULL < q_end) {
            PointJ p1 = p0;
            j_add_mixed(p1, p1, G_pt);
            j_to_affine_x(x_c, inf_c, p1);
            record_entry(x_c, inf_c, q_start + 1ULL);
        } else {
            x_c = G_pt.x;
            inf_c = false;
        }
    } else {
        x_p = G_pt.x;
        x_c = x2G;
    }

    u256 two_b;
    two_b.v[0] = 14ULL; two_b.v[1] = two_b.v[2] = two_b.v[3] = 0ULL;

    for (uint64_t s = 2ULL; s < chunk; ++s) {
        uint64_t q = q_start + s;
        u256 arr_c[1] = {x_c};
        u256 arr_p[1] = {x_p};
        uint32_t mc = inf_c ? 1U : 0U;
        uint32_t mp = inf_p ? 1U : 0U;
        s3_kstep_warp<1>(arr_c, arr_p, mc, mp, G_pt.x, x2G, two_b, warp_tree, lane);
        x_c = arr_c[0]; x_p = arr_p[0];
        inf_c = (mc & 1U) != 0U; inf_p = (mp & 1U) != 0U;
        if (q < q_end) {
            record_entry(x_c, inf_c, q);
        }
    }
}

// ---------------- 2D C-BSGS Segment State & Kernels ----------------

struct SearchSoA {
    uint64_t *c0, *c1, *c2, *c3;
    uint64_t *p0, *p1, *p2, *p3;
    uint64_t *t_arr;
    uint64_t *r1_next_arr;
    uint64_t *r1_end_arr;
    uint8_t  *inf_flags; // bit0 = inf_curr, bit1 = inf_prev, bit2 = active
};

template <int BLOCK_THREADS, bool USE_COMPACT_FP>
__global__ void init_2d_segments_kernel(
    SearchSoA soa,
    uint64_t n_tasks,
    uint64_t total_slots,
    uint64_t c1_val,
    uint64_t chunks_per_row,
    const PointA Q_D,
    bool qd_inf,
    const PointA H2_neg,
    const PointA H1_tilde,
    const uint64_t * __restrict__ d_ht,
    uint64_t ht_mask,
    const uint32_t * __restrict__ d_bloom,
    uint64_t bloom_bit_mask,
    const ulonglong2 * __restrict__ d_buckets,
    uint64_t n_buckets,
    HitItem * __restrict__ hits,
    uint32_t * __restrict__ hit_count,
    uint32_t max_hits
) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_slots) return;

    if (gid >= n_tasks) {
        soa.c0[gid] = H1_tilde.x.v[0]; soa.c1[gid] = H1_tilde.x.v[1];
        soa.c2[gid] = H1_tilde.x.v[2]; soa.c3[gid] = H1_tilde.x.v[3];
        soa.p0[gid] = 0ULL; soa.p1[gid] = 0ULL; soa.p2[gid] = 0ULL; soa.p3[gid] = 0ULL;
        soa.t_arr[gid] = 0ULL;
        soa.r1_next_arr[gid] = 0ULL;
        soa.r1_end_arr[gid] = 0ULL;
        soa.inf_flags[gid] = 0U; // inactive
        return;
    }

    uint64_t t = gid / chunks_per_row;
    uint64_t seg = gid % chunks_per_row;
    uint64_t r1_start = (uint64_t)(((__uint128_t)seg * c1_val) / chunks_per_row);
    uint64_t r1_end   = (uint64_t)(((__uint128_t)(seg + 1ULL) * c1_val) / chunks_per_row);

    soa.t_arr[gid] = t;
    soa.r1_end_arr[gid] = r1_end;

    if (r1_start >= r1_end) {
        soa.r1_next_arr[gid] = r1_end;
        soa.inf_flags[gid] = 0U;
        return;
    }

    PointJ cur0;
    reconstruct_qd_tr1(cur0, Q_D, qd_inf, H2_neg, t, H1_tilde, r1_start);

    auto probe_init = [&](const u256 &x, bool is_inf, uint64_t r1_val) {
        if constexpr (USE_COMPACT_FP) {
            fp_lookup_6x21(d_buckets, n_buckets, x, is_inf, soa.t_arr, gid, r1_val, hits, hit_count, max_hits);
        } else {
            ht_lookup_dev(d_ht, ht_mask, d_bloom, bloom_bit_mask, x, is_inf, soa.t_arr, gid, r1_val, hits, hit_count, max_hits);
        }
    };

    u256 xp, xc;
    bool inf_p = false, inf_c = false;
    j_to_affine_x(xp, inf_p, cur0);
    probe_init(xp, inf_p, r1_start);

    if (r1_start + 1ULL < r1_end) {
        PointJ cur1 = cur0;
        j_add_mixed(cur1, cur1, H1_tilde);
        j_to_affine_x(xc, inf_c, cur1);
        probe_init(xc, inf_c, r1_start + 1ULL);
    } else {
        xc = xp;
        inf_c = inf_p;
    }

    soa.c0[gid] = xc.v[0]; soa.c1[gid] = xc.v[1]; soa.c2[gid] = xc.v[2]; soa.c3[gid] = xc.v[3];
    soa.p0[gid] = xp.v[0]; soa.p1[gid] = xp.v[1]; soa.p2[gid] = xp.v[2]; soa.p3[gid] = xp.v[3];
    soa.r1_next_arr[gid] = r1_start + 2ULL;
    uint8_t flags = (inf_c ? 1U : 0U) | (inf_p ? 2U : 0U) | ((r1_start + 2ULL < r1_end) ? 4U : 0U);
    soa.inf_flags[gid] = flags;
}

template <int K_CHAIN, int BLOCK_THREADS, bool USE_COMPACT_FP>
__global__ void search_2d_slice_kernel(
    SearchSoA soa,
    uint64_t n_threads,
    uint32_t slice_steps,
    const u256 xH1,
    const u256 x2H1,
    const uint64_t * __restrict__ d_ht,
    uint64_t ht_mask,
    const uint32_t * __restrict__ d_bloom,
    uint64_t bloom_bit_mask,
    const ulonglong2 * __restrict__ d_buckets,
    uint64_t n_buckets,
    HitItem * __restrict__ hits,
    uint32_t * __restrict__ hit_count,
    uint32_t max_hits
) {
    __shared__ u256 smem_tree[(BLOCK_THREADS / 32) * 64];
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31U;
    u256 *warp_tree = &smem_tree[warp_in_blk * 64];

    u256 two_b;
    two_b.v[0] = 14ULL; two_b.v[1] = two_b.v[2] = two_b.v[3] = 0ULL;

    u256 x_c[K_CHAIN], x_p[K_CHAIN];
    uint64_t r1_next[K_CHAIN], r1_end[K_CHAIN];
    uint32_t inf_c_mask = 0U, inf_p_mask = 0U, active_mask = 0U;

    #pragma unroll
    for (int k = 0; k < K_CHAIN; ++k) {
        uint64_t gid = tid + (uint64_t)k * n_threads;
        x_c[k].v[0] = soa.c0[gid]; x_c[k].v[1] = soa.c1[gid];
        x_c[k].v[2] = soa.c2[gid]; x_c[k].v[3] = soa.c3[gid];
        x_p[k].v[0] = soa.p0[gid]; x_p[k].v[1] = soa.p1[gid];
        x_p[k].v[2] = soa.p2[gid]; x_p[k].v[3] = soa.p3[gid];
        r1_next[k] = soa.r1_next_arr[gid];
        r1_end[k]  = soa.r1_end_arr[gid];
        uint8_t fl = soa.inf_flags[gid];
        if (fl & 1U) inf_c_mask |= (1U << k);
        if (fl & 2U) inf_p_mask |= (1U << k);
        if (fl & 4U) active_mask |= (1U << k);
    }

    for (uint32_t s = 0; s < slice_steps; ++s) {
        if (__all_sync(0xFFFFFFFFU, active_mask == 0U)) break;

        s3_kstep_warp<K_CHAIN>(x_c, x_p, inf_c_mask, inf_p_mask, xH1, x2H1, two_b, warp_tree, lane);

        #pragma unroll
        for (int k = 0; k < K_CHAIN; ++k) {
            if ((active_mask >> k) & 1U) {
                uint64_t r1 = r1_next[k];
                if (r1 < r1_end[k]) {
                    uint64_t gid = tid + (uint64_t)k * n_threads;
                    bool inf_bit = ((inf_c_mask >> k) & 1U) != 0U;
                    if constexpr (USE_COMPACT_FP) {
                        fp_lookup_6x21(
                            d_buckets, n_buckets, x_c[k], inf_bit,
                            soa.t_arr, gid, r1, hits, hit_count, max_hits
                        );
                    } else {
                        ht_lookup_dev(
                            d_ht, ht_mask, d_bloom, bloom_bit_mask,
                            x_c[k], inf_bit, soa.t_arr, gid, r1, hits, hit_count, max_hits
                        );
                    }
                    r1 += 1ULL;
                    r1_next[k] = r1;
                    if (r1 >= r1_end[k]) {
                        active_mask &= ~(1U << k);
                    }
                } else {
                    active_mask &= ~(1U << k);
                }
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < K_CHAIN; ++k) {
        uint64_t gid = tid + (uint64_t)k * n_threads;
        soa.c0[gid] = x_c[k].v[0]; soa.c1[gid] = x_c[k].v[1];
        soa.c2[gid] = x_c[k].v[2]; soa.c3[gid] = x_c[k].v[3];
        soa.p0[gid] = x_p[k].v[0]; soa.p1[gid] = x_p[k].v[1];
        soa.p2[gid] = x_p[k].v[2]; soa.p3[gid] = x_p[k].v[3];
        soa.r1_next_arr[gid] = r1_next[k];
        uint8_t fl = (((inf_c_mask >> k) & 1U) ? 1U : 0U)
                   | (((inf_p_mask >> k) & 1U) ? 2U : 0U)
                   | (((active_mask >> k) & 1U) ? 4U : 0U);
        soa.inf_flags[gid] = fl;
    }
}

// Verifies 21-bit fingerprint hits on GPU via small giant-step S3 against exact d_ver_ht [0..M_ver].
__global__ void verify_fp_hits_kernel(
    const HitItem * __restrict__ hits,
    uint32_t n_hits,
    const PointA Q_D,
    bool qd_inf,
    const PointA H2_neg,
    const PointA H1_tilde,
    const PointA SG_pos,
    const PointA SG_neg,
    const u256 x2SG,
    uint64_t stride_S,
    uint64_t j_max,
    uint64_t q_max,
    const uint64_t * __restrict__ d_ver_ht,
    uint64_t ver_mask,
    HitItem * __restrict__ exact_hits,
    uint32_t * __restrict__ exact_count,
    uint32_t max_exact
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2U * n_hits) return;

    uint32_t h_i = idx >> 1;
    bool neg_dir = (idx & 1U) != 0U;
    uint64_t t = hits[h_i].t;
    uint64_t r1 = hits[h_i].r1;

    PointJ R;
    reconstruct_qd_tr1(R, Q_D, qd_inf, H2_neg, t, H1_tilde, r1);

    u256 x_p, x_c;
    bool inf_p = false, inf_c = false;
    j_to_affine_x(x_p, inf_p, R);

    if (!neg_dir) {
        ver_ht_check_dev(d_ver_ht, ver_mask, x_p, inf_p, t, r1, 0ULL, stride_S, q_max, exact_hits, exact_count, max_exact);
    }
    if (j_max == 0ULL) return;

    PointJ R1 = R;
    j_add_mixed(R1, R1, neg_dir ? SG_neg : SG_pos);
    j_to_affine_x(x_c, inf_c, R1);
    ver_ht_check_dev(d_ver_ht, ver_mask, x_c, inf_c, t, r1, 1ULL, stride_S, q_max, exact_hits, exact_count, max_exact);

    u256 two_b;
    two_b.v[0] = 14ULL; two_b.v[1] = two_b.v[2] = two_b.v[3] = 0ULL;
    const u256 xH = SG_pos.x;

    for (uint64_t j = 2ULL; j <= j_max; ++j) {
        u256 x_next;
        bool inf_next = false;
        u256 d;
        fp_sub(d, x_c, xH);
        if (!inf_c && !u256_is_zero(d)) {
            u256 d2, inv_d2, sx, xx, prod, t_v, num, tmp;
            fp_sqr(d2, d);
            inv_d2 = fp_inv_by_val(d2);
            fp_add(sx, x_c, xH);
            fp_mul(xx, x_c, xH);
            fp_mul(prod, sx, xx);
            fp_add(t_v, prod, two_b);
            fp_add(num, t_v, t_v);
            fp_mul(tmp, num, inv_d2);
            fp_sub(x_next, tmp, x_p);
        } else if (inf_c) {
            x_next = xH;
            inf_next = false;
        } else {
            if (inf_p) {
                x_next = x2SG;
                inf_next = false;
            } else {
                x_next.v[0] = x_next.v[1] = x_next.v[2] = x_next.v[3] = 0ULL;
                inf_next = true;
            }
        }
        x_p = x_c; inf_p = inf_c;
        x_c = x_next; inf_c = inf_next;
        ver_ht_check_dev(d_ver_ht, ver_mask, x_c, inf_c, t, r1, j, stride_S, q_max, exact_hits, exact_count, max_exact);
    }
}

// ---------------- CPU GMP fallback (for non-secp256k1 test curves / --no-gpu) ----------------

static int run_cpu_fallback_multi_key_2d(
    const GmpCurve &curve,
    const mpz_class &c1,
    const mpz_class &c2,
    uint64_t q_max,
    const std::vector<GmpPoint> &pubkeys
) {
    mpz_class D = c1 * c2;
    mpz_class invD = mod_inv(D, curve.n);
    mpz_class step1_exp = ((curve.n - 1) / c1) * mod_inv(c2, curve.n) % curve.n;
    mpz_class step2_exp = (curve.n + 1) / c2;
    GmpPoint H1 = gmp_ec_mul(step1_exp, curve.g, curve);
    GmpPoint H2p = gmp_ec_mul(step2_exp, curve.g, curve);
    GmpPoint H2n = gmp_ec_neg(H2p, curve);

    auto t0 = std::chrono::steady_clock::now();
    std::unordered_map<std::string, uint64_t> tbl;
    tbl.reserve((size_t)(q_max + 1));
    GmpPoint cur{0, 0, true};
    for (uint64_t q = 0; q <= q_max; ++q) {
        std::string key = cur.inf ? std::string("INF") : cur.x.get_str(16);
        tbl.emplace(key, q);
        cur = gmp_ec_add(cur, curve.g, curve);
    }
    auto t1 = std::chrono::steady_clock::now();
    double dt_off = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "OFFLINE_TABLE entries=" << tbl.size() << " q_max=" << q_max
              << " elapsed=" << dt_off << "s\n";

    uint64_t c1_u = c1.get_ui();
    uint64_t c2_u = c2.get_ui();
    for (size_t tidx = 0; tidx < pubkeys.size(); ++tidx) {
        auto ts = std::chrono::steady_clock::now();
        GmpPoint Q_D = gmp_ec_mul(invD, pubkeys[tidx], curve);
        bool found = false;
        uint64_t steps = 0;
        for (uint64_t t = 0; t < c2_u && !found; ++t) {
            GmpPoint pt = gmp_ec_add(Q_D, gmp_ec_mul(mpz_class((unsigned long)t), H2n, curve), curve);
            for (uint64_t r1 = 0; r1 < c1_u; ++r1) {
                steps++;
                std::string key = pt.inf ? std::string("INF") : pt.x.get_str(16);
                auto it = tbl.find(key);
                if (it != tbl.end()) {
                    uint64_t q_cand = it->second;
                    for (int sgn : {1, -1}) {
                        mpz_class k_cand = (mpz_class(sgn) * mpz_class((unsigned long)q_cand) * D
                                            + mpz_class((unsigned long)r1)
                                            + c1 * mpz_class((unsigned long)t)) % curve.n;
                        if (k_cand < 0) k_cand += curve.n;
                        GmpPoint chk = gmp_ec_mul(k_cand, curve.g, curve);
                        if (!chk.inf && chk.x == pubkeys[tidx].x && chk.y == pubkeys[tidx].y) {
                            auto te = std::chrono::steady_clock::now();
                            double dt = std::chrono::duration<double>(te - ts).count();
                            std::cout << "FOUND_KEY idx=" << tidx << " k=" << k_cand.get_str(10)
                                      << " steps=" << steps << " elapsed=" << dt << "s\n";
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                }
                pt = gmp_ec_add(pt, H1, curve);
            }
        }
        if (!found) {
            auto te = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(te - ts).count();
            std::cout << "NOT_FOUND idx=" << tidx << " steps=" << steps << " elapsed=" << dt << "s\n";
        }
    }
    return 0;
}

// ---------------- Main & GPU Drivers ----------------

static mpz_class parse_big_int(const std::string &s) {
    if (s.rfind("0x", 0) == 0 || s.rfind("0X", 0) == 0) {
        return mpz_class(s.substr(2), 16);
    }
    return mpz_class(s, 10);
}

static std::vector<GmpPoint> parse_pubkeys(const std::string &spec) {
    std::vector<GmpPoint> out;
    if (spec.empty()) return out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ';')) {
        if (item.empty()) continue;
        size_t pos = item.find(',');
        if (pos == std::string::npos) continue;
        mpz_class x = parse_big_int(item.substr(0, pos));
        mpz_class y = parse_big_int(item.substr(pos + 1));
        out.push_back({x, y, false});
    }
    return out;
}

int main(int argc, char **argv) {
    std::string mode = "bench";
    std::string p_str = "0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F";
    std::string n_str = "0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141";
    std::string gx_str = "0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798";
    std::string gy_str = "0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8";
    std::string b_str = "7";
    int threads_arg = 15;
    uint64_t steps_arg = 50000;
    int batch_arg = 256;
    std::string c1_str = "18051648";
    std::string c2_str = "1079";
    uint64_t q_max = 10000;
    std::string pubkeys_spec;
    int kchain_arg = -1;
    uint32_t gpu_blocks = 128;
    bool force_no_gpu = false;
    bool force_compact = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](std::string &dst) {
            if (i + 1 < argc) dst = argv[++i];
        };
        if (a == "--mode") next_val(mode);
        else if (a == "--p") next_val(p_str);
        else if (a == "--n") next_val(n_str);
        else if (a == "--gx") next_val(gx_str);
        else if (a == "--gy") next_val(gy_str);
        else if (a == "--b") next_val(b_str);
        else if (a == "--threads" && i + 1 < argc) threads_arg = std::stoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps_arg = std::stoull(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch_arg = std::stoi(argv[++i]);
        else if (a == "--c1") next_val(c1_str);
        else if (a == "--c2") next_val(c2_str);
        else if (a == "--q-max" && i + 1 < argc) q_max = std::stoull(argv[++i]);
        else if (a == "--pubkeys") next_val(pubkeys_spec);
        else if (a == "--kchain" && i + 1 < argc) kchain_arg = std::stoi(argv[++i]);
        else if (a == "--blocks" && i + 1 < argc) gpu_blocks = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--no-gpu") force_no_gpu = true;
        else if (a == "--compact") force_compact = true;
    }

    GmpCurve curve;
    curve.p = parse_big_int(p_str);
    curve.n = parse_big_int(n_str);
    curve.g = {parse_big_int(gx_str), parse_big_int(gy_str), false};
    curve.b = parse_big_int(b_str);

    const mpz_class SECP_P("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F", 16);
    bool is_secp_p = (curve.p == SECP_P && curve.b == 7);

    if (mode == "bench") {
        const int BLOCK_THREADS = 128;
        if (kchain_arg != 1 && kchain_arg != 2 && kchain_arg != 4) kchain_arg = 4;
        uint32_t n_threads = gpu_blocks * BLOCK_THREADS;
        uint32_t total_chains = n_threads * (uint32_t)kchain_arg;
        uint64_t requested_ops = (uint64_t)threads_arg * (uint64_t)batch_arg * steps_arg;
        uint32_t steps_per_chain = (uint32_t)std::max<uint64_t>(1ULL, (requested_ops + total_chains - 1ULL) / total_chains);
        uint64_t total_ops = (uint64_t)total_chains * (uint64_t)steps_per_chain;

        std::vector<u256> h_curr(total_chains), h_prev(total_chains);
        GmpPoint p = curve.g;
        for (uint32_t i = 0; i < total_chains; ++i) {
            if (i < 64) {
                GmpPoint pn = gmp_ec_add(p, curve.g, curve);
                h_prev[i] = mpz_to_u256(p.x, curve.p);
                h_curr[i] = mpz_to_u256(pn.x, curve.p);
                p = pn;
            } else {
                h_prev[i] = h_prev[i & 63U];
                h_curr[i] = h_curr[i & 63U];
            }
        }
        GmpPoint two_g = gmp_ec_add(curve.g, curve.g, curve);
        u256 xH = mpz_to_u256(curve.g.x, curve.p);
        u256 x2H = mpz_to_u256(two_g.x, curve.p);

        u256 *d_curr = nullptr, *d_prev = nullptr;
        uint64_t *d_sink = nullptr;
        CUDA_CHECK(cudaMalloc(&d_curr, total_chains * sizeof(u256)));
        CUDA_CHECK(cudaMalloc(&d_prev, total_chains * sizeof(u256)));
        CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint64_t)));
        CUDA_CHECK(cudaMemcpy(d_curr, h_curr.data(), total_chains * sizeof(u256), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_prev, h_prev.data(), total_chains * sizeof(u256), cudaMemcpyHostToDevice));

        auto launch_bench = [&](uint32_t st) {
            if (kchain_arg == 1)
                bench_s3_kernel<1, BLOCK_THREADS><<<gpu_blocks, BLOCK_THREADS>>>(d_curr, d_prev, xH, x2H, st, d_sink);
            else if (kchain_arg == 2)
                bench_s3_kernel<2, BLOCK_THREADS><<<gpu_blocks, BLOCK_THREADS>>>(d_curr, d_prev, xH, x2H, st, d_sink);
            else
                bench_s3_kernel<4, BLOCK_THREADS><<<gpu_blocks, BLOCK_THREADS>>>(d_curr, d_prev, xH, x2H, st, d_sink);
        };

        // Warmup
        launch_bench(1);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(d_curr, h_curr.data(), total_chains * sizeof(u256), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_prev, h_prev.data(), total_chains * sizeof(u256), cudaMemcpyHostToDevice));

        auto t0 = std::chrono::steady_clock::now();
        launch_bench(steps_per_chain);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double rate = (dt > 0.0) ? (double)total_ops / dt : 0.0;
        std::cout << "BENCH_S3 ops=" << total_ops << " elapsed=" << dt << "s rate=" << rate
                  << " steps/sec (threads=" << threads_arg << ", batch=" << batch_arg
                  << ", gpu_chains=" << total_chains << ", kchain=" << kchain_arg << ")\n";

        CUDA_CHECK(cudaFree(d_curr));
        CUDA_CHECK(cudaFree(d_prev));
        CUDA_CHECK(cudaFree(d_sink));
        return 0;
    }

    if (mode != "multi-key-2d") {
        std::cerr << "Unknown --mode: " << mode << "\n";
        return 1;
    }

    mpz_class c1 = parse_big_int(c1_str);
    mpz_class c2 = parse_big_int(c2_str);
    std::vector<GmpPoint> pubkeys = parse_pubkeys(pubkeys_spec);

    if (!is_secp_p || force_no_gpu) {
        return run_cpu_fallback_multi_key_2d(curve, c1, c2, q_max, pubkeys);
    }

    // 1. Precompute 2D constants on CPU (GMP)
    mpz_class D = c1 * c2;
    mpz_class invD = mod_inv(D, curve.n);
    mpz_class step1_exp = (((curve.n - 1) / c1) * mod_inv(c2, curve.n)) % curve.n;
    mpz_class step2_exp = (curve.n + 1) / c2;
    GmpPoint H1_pt = gmp_ec_mul(step1_exp, curve.g, curve);
    GmpPoint H1_2_pt = gmp_ec_add(H1_pt, H1_pt, curve);
    GmpPoint H2p_pt = gmp_ec_mul(step2_exp, curve.g, curve);
    GmpPoint H2n_pt = gmp_ec_neg(H2p_pt, curve);
    GmpPoint G_2_pt = gmp_ec_add(curve.g, curve.g, curve);

    PointA G_a{mpz_to_u256(curve.g.x, curve.p), mpz_to_u256(curve.g.y, curve.p)};
    PointA H1_a{mpz_to_u256(H1_pt.x, curve.p), mpz_to_u256(H1_pt.y, curve.p)};
    PointA H2n_a{mpz_to_u256(H2n_pt.x, curve.p), mpz_to_u256(H2n_pt.y, curve.p)};
    u256 x2G = mpz_to_u256(G_2_pt.x, curve.p);
    u256 x2H1 = mpz_to_u256(H1_2_pt.x, curve.p);

    // 2. Allocate search workspace & hit buffer first so free VRAM measurement is exact
    uint64_t c1_u = c1.get_ui();
    uint64_t c2_u = c2.get_ui();
    if (kchain_arg != 1 && kchain_arg != 2 && kchain_arg != 4) kchain_arg = 2;

    uint64_t desired_chains = 32768ULL;
    uint64_t chunks_per_row = std::max<uint64_t>(1ULL, std::min<uint64_t>(c1_u, (desired_chains + c2_u - 1ULL) / c2_u));
    uint64_t n_tasks = c2_u * chunks_per_row;
    const int SEARCH_BLK = 128;
    uint64_t warp_group = 32ULL * (uint64_t)kchain_arg;
    uint64_t total_slots = ((n_tasks + warp_group - 1ULL) / warp_group) * warp_group;
    uint64_t n_threads = total_slots / (uint64_t)kchain_arg;
    uint32_t search_blocks = (uint32_t)((n_threads + SEARCH_BLK - 1ULL) / SEARCH_BLK);
    uint64_t padded_threads = (uint64_t)search_blocks * SEARCH_BLK;
    total_slots = padded_threads * (uint64_t)kchain_arg;

    SearchSoA d_soa{};
    CUDA_CHECK(cudaMalloc(&d_soa.c0, total_slots * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_soa.c1, total_slots * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_soa.c2, total_slots * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_soa.c3, total_slots * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_soa.p0, total_slots * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_soa.p1, total_slots * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_soa.p2, total_slots * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_soa.p3, total_slots * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_soa.t_arr, total_slots * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_soa.r1_next_arr, total_slots * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_soa.r1_end_arr, total_slots * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_soa.inf_flags, total_slots * sizeof(uint8_t)));

    const uint32_t MAX_HITS = 65536;
    const uint32_t MAX_EXACT = 4096;
    HitItem *d_hits = nullptr;
    uint32_t *d_hit_count = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hits, MAX_HITS * sizeof(HitItem)));
    CUDA_CHECK(cudaMalloc(&d_hit_count, sizeof(uint32_t)));
    std::vector<HitItem> h_hits(MAX_HITS);

    size_t free_mem = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    const uint64_t reserve_bytes = (128ULL << 20);
    uint64_t avail_vram = ((uint64_t)free_mem > reserve_bytes) ? ((uint64_t)free_mem - reserve_bytes) : ((uint64_t)free_mem / 2ULL);

    uint64_t ht_cap = 1024ULL;
    uint64_t target_cap = (uint64_t)((double)(q_max + 1ULL) * 1.85);
    while (ht_cap < target_cap && ht_cap < (1ULL << 62)) ht_cap <<= 1ULL;
    uint64_t bloom_bits = (q_max >= 65536ULL) ? (1ULL << 24) : 0ULL;
    uint64_t bloom_bytes = (bloom_bits > 0ULL) ? ((bloom_bits >> 5) * sizeof(uint32_t)) : 0ULL;
    uint64_t mode1_bytes = ht_cap * sizeof(uint64_t) + bloom_bytes;

    bool use_compact = force_compact || (q_max >= (1ULL << 30)) || (mode1_bytes > avail_vram);

    const uint64_t VER_MAX_LIMIT = (1ULL << 20);
    uint64_t ver_max = std::min<uint64_t>(VER_MAX_LIMIT, q_max);
    uint64_t ver_cap = 1024ULL;
    uint64_t ver_target = (uint64_t)((double)(ver_max + 1ULL) * 1.85);
    while (ver_cap < ver_target) ver_cap <<= 1ULL;
    uint64_t ver_mask = ver_cap - 1ULL;
    uint64_t stride_S = 2ULL * ver_max + 1ULL;
    uint64_t j_max = (q_max > ver_max) ? ((q_max + ver_max) / stride_S) : 0ULL;

    uint64_t extra_compact_bytes = ver_cap * sizeof(uint64_t) + (uint64_t)MAX_EXACT * sizeof(HitItem) + sizeof(uint32_t);
    uint64_t avail_bucket_bytes = (avail_vram > extra_compact_bytes) ? (avail_vram - extra_compact_bytes) : 0ULL;
    uint64_t max_buckets = avail_bucket_bytes / sizeof(ulonglong2);
    uint64_t max_compact_items = (max_buckets * 6ULL * 92ULL) / 100ULL;

    if (use_compact && (q_max + 1ULL) > max_compact_items) {
        CUDA_CHECK(cudaFree(d_soa.c0)); CUDA_CHECK(cudaFree(d_soa.c1));
        CUDA_CHECK(cudaFree(d_soa.c2)); CUDA_CHECK(cudaFree(d_soa.c3));
        CUDA_CHECK(cudaFree(d_soa.p0)); CUDA_CHECK(cudaFree(d_soa.p1));
        CUDA_CHECK(cudaFree(d_soa.p2)); CUDA_CHECK(cudaFree(d_soa.p3));
        CUDA_CHECK(cudaFree(d_soa.t_arr));
        CUDA_CHECK(cudaFree(d_soa.r1_next_arr));
        CUDA_CHECK(cudaFree(d_soa.r1_end_arr));
        CUDA_CHECK(cudaFree(d_soa.inf_flags));
        CUDA_CHECK(cudaFree(d_hits));
        CUDA_CHECK(cudaFree(d_hit_count));
        return run_cpu_fallback_multi_key_2d(curve, c1, c2, q_max, pubkeys);
    }

    // 3. Build offline GPU table [0 .. q_max] (Mode 1 exact 8B or Mode 2 compact 6x21b + exact ver_ht)
    auto toff0 = std::chrono::steady_clock::now();
    uint64_t *d_ht = nullptr;
    uint64_t ht_mask = ht_cap - 1ULL;
    uint32_t *d_bloom = nullptr;
    uint64_t bloom_bit_mask = 0ULL;
    ulonglong2 *d_buckets = nullptr;
    uint64_t n_buckets = 0ULL;
    uint64_t *d_ver_ht = nullptr;
    HitItem *d_exact_hits = nullptr;
    uint32_t *d_exact_count = nullptr;
    PointA SG_pos_a{}, SG_neg_a{};
    u256 x2SG{};

    const int BUILD_BLK = 128;
    uint32_t build_warps = (uint32_t)std::min<uint64_t>(1024ULL, std::max<uint64_t>(1ULL, (q_max + 31ULL) / 32ULL));
    uint32_t build_blocks = (build_warps * 32U + BUILD_BLK - 1U) / BUILD_BLK;

    if (use_compact) {
        GmpPoint SG_pos = gmp_ec_mul(mpz_class((unsigned long)stride_S), curve.g, curve);
        GmpPoint SG_neg = gmp_ec_neg(SG_pos, curve);
        GmpPoint SG_2 = gmp_ec_add(SG_pos, SG_pos, curve);
        SG_pos_a = {mpz_to_u256(SG_pos.x, curve.p), mpz_to_u256(SG_pos.y, curve.p)};
        SG_neg_a = {mpz_to_u256(SG_neg.x, curve.p), mpz_to_u256(SG_neg.y, curve.p)};
        x2SG = mpz_to_u256(SG_2.x, curve.p);

        uint64_t ideal_buckets = (((q_max + 1ULL) * 100ULL) / 77ULL + 5ULL) / 6ULL;
        n_buckets = std::min<uint64_t>(max_buckets, std::max<uint64_t>(1024ULL, ideal_buckets));

        CUDA_CHECK(cudaMalloc(&d_buckets, n_buckets * sizeof(ulonglong2)));
        CUDA_CHECK(cudaMemset(d_buckets, 0, n_buckets * sizeof(ulonglong2)));
        CUDA_CHECK(cudaMalloc(&d_ver_ht, ver_cap * sizeof(uint64_t)));
        CUDA_CHECK(cudaMemset(d_ver_ht, 0, ver_cap * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_exact_hits, MAX_EXACT * sizeof(HitItem)));
        CUDA_CHECK(cudaMalloc(&d_exact_count, sizeof(uint32_t)));

        build_offline_ht_kernel<BUILD_BLK, true><<<build_blocks, BUILD_BLK>>>(
            nullptr, 0ULL, nullptr, 0ULL, d_buckets, n_buckets, d_ver_ht, ver_mask, ver_max, q_max, G_a, x2G
        );
    } else {
        CUDA_CHECK(cudaMalloc(&d_ht, ht_cap * sizeof(uint64_t)));
        CUDA_CHECK(cudaMemset(d_ht, 0, ht_cap * sizeof(uint64_t)));
        if (bloom_bits > 0ULL) {
            bloom_bit_mask = bloom_bits - 1ULL;
            CUDA_CHECK(cudaMalloc(&d_bloom, bloom_bytes));
            CUDA_CHECK(cudaMemset(d_bloom, 0, bloom_bytes));
        }
        build_offline_ht_kernel<BUILD_BLK, false><<<build_blocks, BUILD_BLK>>>(
            d_ht, ht_mask, d_bloom, bloom_bit_mask, nullptr, 0ULL, nullptr, 0ULL, 0ULL, q_max, G_a, x2G
        );
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto toff1 = std::chrono::steady_clock::now();
    double dt_off = std::chrono::duration<double>(toff1 - toff0).count();
    std::cout << "OFFLINE_TABLE entries=" << (q_max + 1ULL) << " q_max=" << q_max
              << " mode=" << (use_compact ? "compact6x21" : "exact64")
              << " buckets=" << n_buckets
              << " elapsed=" << dt_off << "s\n";

    uint64_t max_seg_len = (c1_u + chunks_per_row - 1ULL) / chunks_per_row;
    uint64_t max_s3_steps = (max_seg_len > 2ULL) ? (max_seg_len - 2ULL) : 0ULL;
    const uint32_t SLICE_STEPS = 4096;

    for (size_t tidx = 0; tidx < pubkeys.size(); ++tidx) {
        auto ts = std::chrono::steady_clock::now();
        GmpPoint Q_D = gmp_ec_mul(invD, pubkeys[tidx], curve);
        bool qd_inf = Q_D.inf;
        PointA Q_D_a{mpz_to_u256(Q_D.x, curve.p), mpz_to_u256(Q_D.y, curve.p)};

        CUDA_CHECK(cudaMemset(d_hit_count, 0, sizeof(uint32_t)));
        uint32_t init_blocks = (uint32_t)((total_slots + SEARCH_BLK - 1ULL) / SEARCH_BLK);
        if (use_compact) {
            init_2d_segments_kernel<SEARCH_BLK, true><<<init_blocks, SEARCH_BLK>>>(
                d_soa, n_tasks, total_slots, c1_u, chunks_per_row, Q_D_a, qd_inf, H2n_a, H1_a,
                nullptr, 0ULL, nullptr, 0ULL, d_buckets, n_buckets, d_hits, d_hit_count, MAX_HITS
            );
        } else {
            init_2d_segments_kernel<SEARCH_BLK, false><<<init_blocks, SEARCH_BLK>>>(
                d_soa, n_tasks, total_slots, c1_u, chunks_per_row, Q_D_a, qd_inf, H2n_a, H1_a,
                d_ht, ht_mask, d_bloom, bloom_bit_mask, nullptr, 0ULL, d_hits, d_hit_count, MAX_HITS
            );
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        uint64_t total_fp_hits = 0ULL;
        auto verify_slice_hits = [&](mpz_class &found_k) -> bool {
            uint32_t h_cnt = 0;
            CUDA_CHECK(cudaMemcpy(&h_cnt, d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (h_cnt == 0) return false;
            total_fp_hits += h_cnt;
            uint32_t n_copy = std::min(h_cnt, MAX_HITS);

            if (use_compact) {
                CUDA_CHECK(cudaMemset(d_exact_count, 0, sizeof(uint32_t)));
                const int VER_BLK = 128;
                uint32_t ver_blocks = (2U * n_copy + VER_BLK - 1U) / VER_BLK;
                verify_fp_hits_kernel<<<ver_blocks, VER_BLK>>>(
                    d_hits, n_copy, Q_D_a, qd_inf, H2n_a, H1_a,
                    SG_pos_a, SG_neg_a, x2SG, stride_S, j_max, q_max,
                    d_ver_ht, ver_mask, d_exact_hits, d_exact_count, MAX_EXACT
                );
                CUDA_CHECK(cudaDeviceSynchronize());
                uint32_t exact_cnt = 0;
                CUDA_CHECK(cudaMemcpy(&exact_cnt, d_exact_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (exact_cnt == 0) return false;
                n_copy = std::min(exact_cnt, MAX_EXACT);
                CUDA_CHECK(cudaMemcpy(h_hits.data(), d_exact_hits, n_copy * sizeof(HitItem), cudaMemcpyDeviceToHost));
            } else {
                CUDA_CHECK(cudaMemcpy(h_hits.data(), d_hits, n_copy * sizeof(HitItem), cudaMemcpyDeviceToHost));
            }

            for (uint32_t i = 0; i < n_copy; ++i) {
                const HitItem &it = h_hits[i];
                for (int sgn : {1, -1}) {
                    mpz_class k_cand = (mpz_class(sgn) * mpz_class((unsigned long)it.q_cand) * D
                                        + mpz_class((unsigned long)it.r1)
                                        + c1 * mpz_class((unsigned long)it.t)) % curve.n;
                    if (k_cand < 0) k_cand += curve.n;
                    GmpPoint chk = gmp_ec_mul(k_cand, curve.g, curve);
                    if (!chk.inf && chk.x == pubkeys[tidx].x && chk.y == pubkeys[tidx].y) {
                        found_k = k_cand;
                        return true;
                    }
                }
            }
            return false;
        };

        mpz_class found_k = 0;
        bool found = verify_slice_hits(found_k);
        uint64_t steps_done = std::min<uint64_t>(2ULL * n_tasks, c1_u * c2_u);

        for (uint64_t done_s = 0; done_s < max_s3_steps && !found; done_s += SLICE_STEPS) {
            uint32_t cur_slice = (uint32_t)std::min<uint64_t>(SLICE_STEPS, max_s3_steps - done_s);
            CUDA_CHECK(cudaMemset(d_hit_count, 0, sizeof(uint32_t)));
            if (use_compact) {
                if (kchain_arg == 1)
                    search_2d_slice_kernel<1, SEARCH_BLK, true><<<search_blocks, SEARCH_BLK>>>(
                        d_soa, padded_threads, cur_slice, H1_a.x, x2H1, nullptr, 0ULL, nullptr, 0ULL, d_buckets, n_buckets, d_hits, d_hit_count, MAX_HITS);
                else if (kchain_arg == 2)
                    search_2d_slice_kernel<2, SEARCH_BLK, true><<<search_blocks, SEARCH_BLK>>>(
                        d_soa, padded_threads, cur_slice, H1_a.x, x2H1, nullptr, 0ULL, nullptr, 0ULL, d_buckets, n_buckets, d_hits, d_hit_count, MAX_HITS);
                else
                    search_2d_slice_kernel<4, SEARCH_BLK, true><<<search_blocks, SEARCH_BLK>>>(
                        d_soa, padded_threads, cur_slice, H1_a.x, x2H1, nullptr, 0ULL, nullptr, 0ULL, d_buckets, n_buckets, d_hits, d_hit_count, MAX_HITS);
            } else {
                if (kchain_arg == 1)
                    search_2d_slice_kernel<1, SEARCH_BLK, false><<<search_blocks, SEARCH_BLK>>>(
                        d_soa, padded_threads, cur_slice, H1_a.x, x2H1, d_ht, ht_mask, d_bloom, bloom_bit_mask, nullptr, 0ULL, d_hits, d_hit_count, MAX_HITS);
                else if (kchain_arg == 2)
                    search_2d_slice_kernel<2, SEARCH_BLK, false><<<search_blocks, SEARCH_BLK>>>(
                        d_soa, padded_threads, cur_slice, H1_a.x, x2H1, d_ht, ht_mask, d_bloom, bloom_bit_mask, nullptr, 0ULL, d_hits, d_hit_count, MAX_HITS);
                else
                    search_2d_slice_kernel<4, SEARCH_BLK, false><<<search_blocks, SEARCH_BLK>>>(
                        d_soa, padded_threads, cur_slice, H1_a.x, x2H1, d_ht, ht_mask, d_bloom, bloom_bit_mask, nullptr, 0ULL, d_hits, d_hit_count, MAX_HITS);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            steps_done += (uint64_t)cur_slice * n_tasks;
            if (steps_done > c1_u * c2_u) steps_done = c1_u * c2_u;
            found = verify_slice_hits(found_k);
        }

        auto te = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(te - ts).count();
        if (found) {
            std::cout << "FOUND_KEY idx=" << tidx << " k=" << found_k.get_str(10)
                      << " steps=" << steps_done << " fp_hits=" << total_fp_hits
                      << " elapsed=" << dt << "s\n";
        } else {
            std::cout << "NOT_FOUND idx=" << tidx << " steps=" << steps_done
                      << " fp_hits=" << total_fp_hits << " elapsed=" << dt << "s\n";
        }
    }

    if (d_ht) CUDA_CHECK(cudaFree(d_ht));
    if (d_bloom) CUDA_CHECK(cudaFree(d_bloom));
    if (d_buckets) CUDA_CHECK(cudaFree(d_buckets));
    if (d_ver_ht) CUDA_CHECK(cudaFree(d_ver_ht));
    if (d_exact_hits) CUDA_CHECK(cudaFree(d_exact_hits));
    if (d_exact_count) CUDA_CHECK(cudaFree(d_exact_count));
    CUDA_CHECK(cudaFree(d_soa.c0)); CUDA_CHECK(cudaFree(d_soa.c1));
    CUDA_CHECK(cudaFree(d_soa.c2)); CUDA_CHECK(cudaFree(d_soa.c3));
    CUDA_CHECK(cudaFree(d_soa.p0)); CUDA_CHECK(cudaFree(d_soa.p1));
    CUDA_CHECK(cudaFree(d_soa.p2)); CUDA_CHECK(cudaFree(d_soa.p3));
    CUDA_CHECK(cudaFree(d_soa.t_arr));
    CUDA_CHECK(cudaFree(d_soa.r1_next_arr));
    CUDA_CHECK(cudaFree(d_soa.r1_end_arr));
    CUDA_CHECK(cudaFree(d_soa.inf_flags));
    CUDA_CHECK(cudaFree(d_hits));
    CUDA_CHECK(cudaFree(d_hit_count));
    return 0;
}

