#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <secp256k1.h>

struct u256 { uint64_t w[4]; };
static const u256 SECP_N = {{0xBFD25E8CD0364141ULL, 0xBAAEDCE6AF48A03BULL, 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL}};
static const u256 SECP_N_HALF = {{0x5FE92F46681B20A0ULL, 0x5D576E7357A4501DULL, 0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL}};

inline bool ge256(const u256& a, const u256& b) {
    for (int i = 3; i >= 0; --i) if (a.w[i] != b.w[i]) return a.w[i] > b.w[i];
    return true;
}
inline bool is_zero256(const u256& a) { return (a.w[0] | a.w[1] | a.w[2] | a.w[3]) == 0; }
inline u256 sub256_raw(const u256& a, const u256& b) {
    u256 r; uint64_t borrow = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 d = (unsigned __int128)a.w[i] - b.w[i] - borrow;
        r.w[i] = (uint64_t)d; borrow = (d >> 127) & 1;
    }
    return r;
}
inline u256 add_mod256(const u256& a, const u256& b, const u256& mod) {
    u256 r; uint64_t carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = (unsigned __int128)a.w[i] + b.w[i] + carry;
        r.w[i] = (uint64_t)s; carry = (uint64_t)(s >> 64);
    }
    if (carry || ge256(r, mod)) r = sub256_raw(r, mod);
    return r;
}
inline u256 sub_mod256(const u256& a, const u256& b, const u256& mod) {
    return ge256(a, b) ? sub256_raw(a, b) : sub256_raw(mod, sub256_raw(b, a));
}
inline u256 mul_mod256(const u256& a, const u256& b, const u256& mod) {
    u256 res = {{0,0,0,0}}, cur = ge256(a, mod) ? sub256_raw(a, mod) : a;
    for (int i = 0; i < 4; ++i) {
        uint64_t x = b.w[i];
        for (int bit = 0; bit < 64; ++bit) {
            if (x & 1ULL) res = add_mod256(res, cur, mod);
            cur = add_mod256(cur, cur, mod);
            x >>= 1;
        }
    }
    return res;
}
inline void rshift1(u256& a) {
    a.w[0] = (a.w[0] >> 1) | (a.w[1] << 63);
    a.w[1] = (a.w[1] >> 1) | (a.w[2] << 63);
    a.w[2] = (a.w[2] >> 1) | (a.w[3] << 63);
    a.w[3] >>= 1;
}
inline u256 div2_mod(const u256& a, const u256& mod) {
    u256 r = a;
    if (r.w[0] & 1ULL) {
        uint64_t carry = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned __int128 s = (unsigned __int128)r.w[i] + mod.w[i] + carry;
            r.w[i] = (uint64_t)s; carry = (uint64_t)(s >> 64);
        }
        rshift1(r);
        if (carry) r.w[3] |= (1ULL << 63);
    } else rshift1(r);
    return r;
}
inline u256 modinv256(const u256& a, const u256& mod) {
    if (is_zero256(a)) return {{0,0,0,0}};
    u256 u = a, v = mod, x1 = {{1,0,0,0}}, x2 = {{0,0,0,0}};
    while (true) {
        if ((u.w[0] == 1) && ((u.w[1] | u.w[2] | u.w[3]) == 0)) return x1;
        if ((v.w[0] == 1) && ((v.w[1] | v.w[2] | v.w[3]) == 0)) return x2;
        while ((u.w[0] & 1ULL) == 0) { rshift1(u); x1 = div2_mod(x1, mod); }
        while ((v.w[0] & 1ULL) == 0) { rshift1(v); x2 = div2_mod(x2, mod); }
        if (ge256(u, v)) { u = sub256_raw(u, v); x1 = sub_mod256(x1, x2, mod); }
        else { v = sub256_raw(v, u); x2 = sub_mod256(x2, x1, mod); }
    }
}
inline uint32_t mod_small_u256(const u256& a, uint32_t m) {
    unsigned __int128 rem = 0;
    for (int i = 3; i >= 0; --i) {
        rem = ((rem << 64) | a.w[i]) % m;
    }
    return (uint32_t)rem;
}
inline u256 parse_hex256(const char* s, size_t len) {
    u256 r = {{0,0,0,0}};
    auto hv = [](char c) -> uint64_t {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    };
    int bit = 0;
    for (int i = (int)len - 1; i >= 0 && bit < 256; --i) {
        r.w[bit / 64] |= (hv(s[i]) << (bit % 64));
        bit += 4;
    }
    return r;
}
inline void u256_to_be32(const u256& a, unsigned char out[32]) {
    for (int i = 0; i < 4; ++i) {
        uint64_t x = a.w[3 - i];
        for (int b = 0; b < 8; ++b) out[i * 8 + b] = (unsigned char)((x >> (56 - 8 * b)) & 0xFF);
    }
}
inline u256 be32_to_u256(const unsigned char in[32]) {
    u256 a = {{0,0,0,0}};
    for (int i = 0; i < 4; ++i) {
        uint64_t x = 0;
        for (int b = 0; b < 8; ++b) x = (x << 8) | in[i * 8 + b];
        a.w[3 - i] = x;
    }
    return a;
}
inline u256 rand_u256_modn(std::mt19937_64& rng) {
    while (true) {
        u256 x = {{rng(), rng(), rng(), rng()}};
        if (!is_zero256(x) && !ge256(x, SECP_N)) return x;
    }
}

struct Sig { u256 r, s, z, t, u; };
inline void compute_tu(Sig& sg) {
    u256 sinv = modinv256(sg.s, SECP_N);
    sg.t = mul_mod256(sg.r, sinv, SECP_N);
    sg.u = mul_mod256(sg.z, sinv, SECP_N);
}

// Fast 256x256 mod N using secp256k1 2^256 == 2^128 + NC1*2^64 + NC0 (mod N)
static const uint64_t NC0 = 0x402DA1732FC9BEBFULL;
static const uint64_t NC1 = 0x4551231950B75FC4ULL;

inline u256 mul256_mod_fast(const u256& a, const u256& b) {
    uint64_t p[8] = {0,0,0,0,0,0,0,0};
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 4; ++j) {
            unsigned __int128 cur = (unsigned __int128)a.w[i] * b.w[j] + p[i + j] + carry;
            p[i + j] = (uint64_t)cur; carry = cur >> 64;
        }
        p[i + 4] = (uint64_t)carry;
    }
    uint64_t s[7] = {p[0], p[1], p[2], p[3], 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        uint64_t hi = p[4 + i];
        unsigned __int128 f0 = (unsigned __int128)hi * NC0;
        unsigned __int128 f1 = (unsigned __int128)hi * NC1;
        unsigned __int128 c = (unsigned __int128)s[i] + (uint64_t)f0;
        s[i] = (uint64_t)c;
        c = (c >> 64) + s[i + 1] + (uint64_t)(f0 >> 64) + (uint64_t)f1;
        s[i + 1] = (uint64_t)c;
        c = (c >> 64) + s[i + 2] + (uint64_t)(f1 >> 64) + hi;
        s[i + 2] = (uint64_t)c;
        int k = i + 3; c >>= 64;
        while (c && k < 7) { c += s[k]; s[k] = (uint64_t)c; c >>= 64; ++k; }
    }
    for (int i = 0; i < 3; ++i) {
        uint64_t hi = s[4 + i];
        if (!hi) continue;
        s[4 + i] = 0;
        unsigned __int128 f0 = (unsigned __int128)hi * NC0;
        unsigned __int128 f1 = (unsigned __int128)hi * NC1;
        unsigned __int128 c = (unsigned __int128)s[i] + (uint64_t)f0;
        s[i] = (uint64_t)c;
        c = (c >> 64) + s[i + 1] + (uint64_t)(f0 >> 64) + (uint64_t)f1;
        s[i + 1] = (uint64_t)c;
        c = (c >> 64) + s[i + 2] + (uint64_t)(f1 >> 64) + hi;
        s[i + 2] = (uint64_t)c;
        int k = i + 3; c >>= 64;
        while (c && k < 7) { c += s[k]; s[k] = (uint64_t)c; c >>= 64; ++k; }
    }
    u256 r = {{s[0], s[1], s[2], s[3]}};
    uint64_t rem = s[4];
    while (rem > 0) {
        unsigned __int128 f0 = (unsigned __int128)rem * NC0;
        unsigned __int128 f1 = (unsigned __int128)rem * NC1;
        unsigned __int128 c = (unsigned __int128)r.w[0] + (uint64_t)f0;
        r.w[0] = (uint64_t)c;
        c = (c >> 64) + r.w[1] + (uint64_t)(f0 >> 64) + (uint64_t)f1;
        r.w[1] = (uint64_t)c;
        c = (c >> 64) + r.w[2] + (uint64_t)(f1 >> 64) + rem;
        r.w[2] = (uint64_t)c;
        c = (c >> 64) + r.w[3];
        r.w[3] = (uint64_t)c;
        rem = (uint64_t)(c >> 64);
    }
    while (ge256(r, SECP_N)) r = sub256_raw(r, SECP_N);
    return r;
}

// ============================================================
// v4 Features (1120 dims = 560 circular (cos, sin) pairs on T^560):
//  1. 64 single-sig binary scales x 4 fields (r,s,t,u)             = 512 (256 grps)
//  2. Multi-Lag {1,2,4,8,16}: 8 scales x 5 lags x 4 fields         = 320 (160 grps)
//  3. 16 odd prime moduli M in {3..59} x 4 fields                  = 128 ( 64 grps)
//  4. 5 Smooth C-Divisors (N-1,N+1,5N-21,5N+7,6N+1): 4 sc x 5 x 4  = 160 ( 80 grps)
// ============================================================
constexpr int SCALES_S = 64;
constexpr int NUM_LAGS = 5;
constexpr int SCALES_L = 8;
constexpr int MAX_LAG  = 16;
static const int LAGS[NUM_LAGS] = {1, 2, 4, 8, 16};

constexpr int NUM_PRIMES = 16;
static const uint32_t ODD_PRIMES[NUM_PRIMES] = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59};

constexpr int NUM_CDIV = 5;
constexpr int SCALES_C = 4;
static const char* CDIV_NAMES[NUM_CDIV] = {"N-1", "N+1", "5N-21", "5N+7", "6N+1"};
static const u256 CDIV_C[NUM_CDIV] = {
    {{0x0000000001137240ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL}},
    {{0x0000000005E282A2ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL}},
    {{0x2E6BBFB83B771AF0ULL, 0x000000000000005BULL, 0x0000000000000000ULL, 0x0000000000000000ULL}},
    {{0x01290F0C1C2EDF0CULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL}},
    {{0x000000210764BC79ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL}}
};
static const u256 CDIV_INV[NUM_CDIV] = {
    {{0xA6DED86FC07AE1E4ULL, 0x43FA04723EBD4B0DULL, 0xE7F4CF963542C63BULL, 0xFFFFFF1212CA1D22ULL}},
    {{0x319CDE1EE5809651ULL, 0x535654ADE7AFA14CULL, 0x31EAAFA2E5D841BDULL, 0x0000002B8079EB65ULL}},
    {{0x25D230A7B0B65D61ULL, 0x73CEDAAF60A506DFULL, 0x856D40639D4F7FB7ULL, 0x1861861861861861ULL}},
    {{0x31EE7F3FA2C16C9AULL, 0x2677E38587CEF83CULL, 0x02F9ABAC90CBDF2CULL, 0xB6DB6DB6DB6DB779ULL}},
    {{0x25741CFB7EA363FFULL, 0x55896125940880D2ULL, 0x56FE94B364529F3DULL, 0x000000002E813799ULL}}
};

constexpr int GRP_SINGLE = SCALES_S * 4;                      // 256
constexpr int GRP_LAG    = NUM_LAGS * SCALES_L * 4;           // 160
constexpr int GRP_PRIME  = NUM_PRIMES * 4;                    //  64
constexpr int GRP_CDIV   = NUM_CDIV * SCALES_C * 4;           //  80
constexpr int NUM_GROUPS = GRP_SINGLE + GRP_LAG + GRP_PRIME + GRP_CDIV; // 560
constexpr int FEAT_DIM   = NUM_GROUPS * 2;                    // 1120

inline uint32_t extract_window32(const u256& x, int bit_shift) {
    int hi_bit = 255 - bit_shift;
    uint32_t res = 0;
    for (int k = 0; k < 32; ++k) {
        int b = hi_bit - k;
        uint32_t bv = (b >= 0) ? (uint32_t)((x.w[b / 64] >> (b % 64)) & 1ULL) : 0;
        res = (res << 1) | bv;
    }
    return res;
}

inline void embed_u256(const u256& x, int scales, int step_bits, float* out) {
    constexpr float TWO_PI_INV32 = (float)(2.0 * M_PI / 4294967296.0);
    for (int s = 0; s < scales; ++s) {
        float ang = (float)extract_window32(x, s * step_bits) * TWO_PI_INV32;
        out[2 * s]     = std::cos(ang);
        out[2 * s + 1] = std::sin(ang);
    }
}

inline void embed_primes(const u256& x, float* out) {
    for (int p = 0; p < NUM_PRIMES; ++p) {
        uint32_t m = ODD_PRIMES[p];
        uint32_t r = mod_small_u256(x, m);
        float ang = (float)(2.0 * M_PI * (double)r / (double)m);
        out[2 * p]     = std::cos(ang);
        out[2 * p + 1] = std::sin(ang);
    }
}

void extract_v4_features(const std::vector<Sig>& sigs, size_t idx, float* out) {
    const Sig& a = sigs[idx];
    // 1. Single-sig multi-scale binary windows (512 dims)
    embed_u256(a.r, SCALES_S, 4, out + 0 * SCALES_S * 2);
    embed_u256(a.s, SCALES_S, 4, out + 1 * SCALES_S * 2);
    embed_u256(a.t, SCALES_S, 4, out + 2 * SCALES_S * 2);
    embed_u256(a.u, SCALES_S, 4, out + 3 * SCALES_S * 2);

    // 2. Multi-Lag circular phase diffs: L in {1, 2, 4, 8, 16} (320 dims)
    float* lout = out + GRP_SINGLE * 2;
    for (int li = 0; li < NUM_LAGS; ++li) {
        const Sig& b = sigs[idx + LAGS[li]];
        float* ptr = lout + li * (SCALES_L * 4 * 2);
        embed_u256(sub_mod256(b.r, a.r, SECP_N), SCALES_L, 32, ptr + 0 * SCALES_L * 2);
        embed_u256(sub_mod256(b.s, a.s, SECP_N), SCALES_L, 32, ptr + 1 * SCALES_L * 2);
        embed_u256(sub_mod256(b.t, a.t, SECP_N), SCALES_L, 32, ptr + 2 * SCALES_L * 2);
        embed_u256(sub_mod256(b.u, a.u, SECP_N), SCALES_L, 32, ptr + 3 * SCALES_L * 2);
    }

    // 3. Odd prime moduli M in {3..59} (128 dims)
    float* pout = lout + GRP_LAG * 2;
    embed_primes(a.r, pout + 0 * NUM_PRIMES * 2);
    embed_primes(a.s, pout + 1 * NUM_PRIMES * 2);
    embed_primes(a.t, pout + 2 * NUM_PRIMES * 2);
    embed_primes(a.u, pout + 3 * NUM_PRIMES * 2);

    // 4. Smooth C-Divisor Toroidal Channels (N-1, N+1, 5N-21, 5N+7, 6N+1) (160 dims)
    float* cout_p = pout + GRP_PRIME * 2;
    for (int ci = 0; ci < NUM_CDIV; ++ci) {
        const u256& invc = CDIV_INV[ci];
        float* ptr = cout_p + ci * (SCALES_C * 4 * 2);
        embed_u256(mul256_mod_fast(a.r, invc), SCALES_C, 16, ptr + 0 * SCALES_C * 2);
        embed_u256(mul256_mod_fast(a.s, invc), SCALES_C, 16, ptr + 1 * SCALES_C * 2);
        embed_u256(mul256_mod_fast(a.t, invc), SCALES_C, 16, ptr + 2 * SCALES_C * 2);
        embed_u256(mul256_mod_fast(a.u, invc), SCALES_C, 16, ptr + 3 * SCALES_C * 2);
    }
}

// ============================================================
// CUDA Kernels: VRAM-Resident Batch Gather + Learnable Feature Gate + SiLU ResNet + Dropout
// ============================================================
__global__ void gather_batch_gate_kernel(const float* X_all, const float* y_all, const int* indices,
                                         const float* gate_w, float* X_raw, float* X_gated, float* y_batch,
                                         int B, int D0) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * D0;
    if (idx < total) {
        int b = idx / D0;
        int d = idx % D0;
        int src = indices[b];
        float x = X_all[(size_t)src * D0 + d];
        X_raw[idx] = x;
        float g = gate_w[d >> 1]; // shared gate per (cos, sin) pair!
        X_gated[idx] = x * g;
        if (d == 0) y_batch[b] = y_all[src];
    }
}

__global__ void gate_grad_kernel(const float* dX_gated, const float* X_raw, float* g_gate, int B, int D0) {
    int grp = blockIdx.x * blockDim.x + threadIdx.x;
    int ngrp = D0 >> 1;
    if (grp < ngrp) {
        float acc = 0.0f;
        int d0 = grp * 2;
        for (int b = 0; b < B; ++b) {
            int off = b * D0 + d0;
            acc += dX_gated[off] * X_raw[off] + dX_gated[off + 1] * X_raw[off + 1];
        }
        g_gate[grp] = acc;
    }
}

__global__ void bias_silu_dropout(float* Y, const float* b, float* pre, float* mask, int rows, int cols, float drop_p, uint32_t seed, bool train) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        float x = Y[idx] + b[idx % cols];
        pre[idx] = x;
        float sig = 1.0f / (1.0f + expf(-fminf(fmaxf(x, -15.0f), 15.0f)));
        float v = x * sig; // SiLU / Swish
        if (train && drop_p > 0.0f) {
            uint32_t h = (uint32_t)idx ^ (seed * 747796405u + 2891336453u);
            h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
            h = (h >> 22u) ^ h;
            float u = (float)(h & 0xFFFFFFu) / 16777216.0f;
            float keep = (u >= drop_p) ? (1.0f / (1.0f - drop_p)) : 0.0f;
            mask[idx] = keep;
            Y[idx] = v * keep;
        } else {
            mask[idx] = 1.0f;
            Y[idx] = v;
        }
    }
}

__global__ void silu_drop_bwd(float* dZ, const float* pre, const float* mask, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float x = fminf(fmaxf(pre[i], -15.0f), 15.0f);
        float sig = 1.0f / (1.0f + expf(-x));
        float dsilu = sig * (1.0f + x * (1.0f - sig));
        dZ[i] *= mask[i] * dsilu;
    }
}

__global__ void add_scaled_kernel(float* dst, const float* src, float scale, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] += scale * src[i];
}

__global__ void sig_bce_grad(const float* logits, const float* b, const float* y, float* dlogits, float* losses, int* corr, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < B) {
        float z = fminf(fmaxf(logits[i] + b[0], -20.0f), 20.0f);
        float p = 1.0f / (1.0f + expf(-z));
        dlogits[i] = (p - y[i]) / (float)B;
        float yi = y[i];
        losses[i] = -(yi * logf(fmaxf(p, 1e-7f)) + (1.0f - yi) * logf(fmaxf(1.0f - p, 1e-7f)));
        corr[i] = ((p >= 0.5f) == (yi >= 0.5f)) ? 1 : 0;
    }
}

__global__ void sum_bias_grad(const float* dZ, float* db, int B, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < cols) {
        float s = 0.0f;
        for (int i = 0; i < B; ++i) s += dZ[i * cols + col];
        db[col] = s;
    }
}

__global__ void adam_l1_step(float* W, const float* g, float* m, float* v, int n, float lr, float b1t, float b2t, float wd, float l1, bool nonneg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float w = W[i];
        float sgn = (w > 0.0f) ? 1.0f : ((w < 0.0f) ? -1.0f : 0.0f);
        float gi = g[i] + wd * w + l1 * sgn;
        float mi = 0.9f * m[i] + 0.1f * gi;
        float vi = 0.999f * v[i] + 0.001f * gi * gi;
        m[i] = mi; v[i] = vi;
        float nw = w - lr * (mi / (1.0f - b1t)) / (sqrtf(vi / (1.0f - b2t)) + 1e-8f);
        if (nonneg) nw = fmaxf(0.0f, fminf(2.0f, nw)); // proximal clamp for feature gate!
        W[i] = nw;
    }
}

struct ToroidalResNetV3 {
    int D0, D1, NG;
    cublasHandle_t cb;
    float *gate, *ggate, *mgate, *vgate;
    float *W1, *b1, *W2, *b2, *W3, *b3;
    float *gW1, *gb1, *gW2, *gb2, *gW3, *gb3;
    float *mW1, *vW1, *mb1, *vb1, *mW2, *vW2, *mb2, *vb2, *mW3, *vW3, *mb3, *vb3;
    int step = 0;

    void alloc(float*& W, float*& g, float*& m, float*& v, int n, float init_val, float sc, std::mt19937& rng) {
        cudaMalloc(&W, n * sizeof(float)); cudaMalloc(&g, n * sizeof(float));
        cudaMalloc(&m, n * sizeof(float)); cudaMalloc(&v, n * sizeof(float));
        cudaMemset(m, 0, n * sizeof(float)); cudaMemset(v, 0, n * sizeof(float));
        std::vector<float> h(n, init_val);
        if (sc > 0.0f) {
            std::normal_distribution<float> dist(0.0f, sc);
            for (int i = 0; i < n; ++i) h[i] = dist(rng);
        }
        cudaMemcpy(W, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    }

    ToroidalResNetV3(int d0, int d1, uint32_t seed) : D0(d0), D1(d1), NG(d0 / 2) {
        cublasCreate(&cb);
        std::mt19937 rng(seed);
        alloc(gate, ggate, mgate, vgate, NG, 1.0f, 0.0f, rng);
        alloc(W1, gW1, mW1, vW1, D0 * D1, 0.0f, std::sqrt(2.0f / D0), rng);
        alloc(b1, gb1, mb1, vb1, D1, 0.0f, 0.0f, rng);
        alloc(W2, gW2, mW2, vW2, D1 * D1, 0.0f, std::sqrt(2.0f / D1), rng);
        alloc(b2, gb2, mb2, vb2, D1, 0.0f, 0.0f, rng);
        alloc(W3, gW3, mW3, vW3, D1, 0.0f, std::sqrt(2.0f / D1), rng);
        alloc(b3, gb3, mb3, vb3, 1, 0.0f, 0.0f, rng);
    }
    ~ToroidalResNetV3() {
        cublasDestroy(cb);
        cudaFree(gate); cudaFree(ggate); cudaFree(mgate); cudaFree(vgate);
        cudaFree(W1); cudaFree(gW1); cudaFree(mW1); cudaFree(vW1);
        cudaFree(b1); cudaFree(gb1); cudaFree(mb1); cudaFree(vb1);
        cudaFree(W2); cudaFree(gW2); cudaFree(mW2); cudaFree(vW2);
        cudaFree(b2); cudaFree(gb2); cudaFree(mb2); cudaFree(vb2);
        cudaFree(W3); cudaFree(gW3); cudaFree(mW3); cudaFree(vW3);
        cudaFree(b3); cudaFree(gb3); cudaFree(mb3); cudaFree(vb3);
    }
    void gemm(bool tA, bool tB, int M, int N, int K, const float* A, const float* B, float* C) {
        float al = 1.0f, be = 0.0f;
        cublasSgemm(cb, tB ? CUBLAS_OP_T : CUBLAS_OP_N, tA ? CUBLAS_OP_T : CUBLAS_OP_N,
                    N, M, K, &al, B, tB ? K : N, A, tA ? M : K, &be, C, N);
    }

    std::string group_name(int grp) const {
        const char* fnames[4] = {"r", "s", "t", "u"};
        char buf[64];
        if (grp < GRP_SINGLE) {
            int f = grp / SCALES_S, s = grp % SCALES_S;
            snprintf(buf, sizeof(buf), "%s[%d..%d]", fnames[f], 255 - s * 4, std::max(0, 252 - s * 4));
        } else if (grp < GRP_SINGLE + GRP_LAG) {
            int g = grp - GRP_SINGLE;
            int li = g / (SCALES_L * 4);
            int rem = g % (SCALES_L * 4);
            int f = rem / SCALES_L, s = rem % SCALES_L;
            snprintf(buf, sizeof(buf), "lag%d_%s[%d..%d]", LAGS[li], fnames[f], 255 - s * 32, std::max(0, 224 - s * 32));
        } else if (grp < GRP_SINGLE + GRP_LAG + GRP_PRIME) {
            int g = grp - GRP_SINGLE - GRP_LAG;
            int f = g / NUM_PRIMES, p = g % NUM_PRIMES;
            snprintf(buf, sizeof(buf), "%s_mod%u", fnames[f], ODD_PRIMES[p]);
        } else {
            int g = grp - GRP_SINGLE - GRP_LAG - GRP_PRIME;
            int ci = g / (SCALES_C * 4);
            int rem = g % (SCALES_C * 4);
            int f = rem / SCALES_C, s = rem % SCALES_C;
            snprintf(buf, sizeof(buf), "cdiv_%s_%s[%d..%d]", CDIV_NAMES[ci], fnames[f], 255 - s * 16, std::max(0, 240 - s * 16));
        }
        return buf;
    }

    double train_eval(const std::vector<float>& X_tr, const std::vector<float>& y_tr,
                      const std::vector<float>& X_va, const std::vector<float>& y_va,
                      int epochs, int B, float lr0, const char* tag) {
        int N_tr = (int)y_tr.size(), N_va = (int)y_va.size();

        // Upload ENTIRE train & val datasets to GPU VRAM ONCE (zero per-batch PCIe copy!)
        float *dX_tr_all, *dy_tr_all, *dX_va_all, *dy_va_all;
        int *dIdx;
        cudaMalloc(&dX_tr_all, (size_t)N_tr * D0 * sizeof(float));
        cudaMalloc(&dy_tr_all, (size_t)N_tr * sizeof(float));
        cudaMalloc(&dX_va_all, (size_t)N_va * D0 * sizeof(float));
        cudaMalloc(&dy_va_all, (size_t)N_va * sizeof(float));
        cudaMalloc(&dIdx, (size_t)std::max(N_tr, N_va) * sizeof(int));

        cudaMemcpy(dX_tr_all, X_tr.data(), (size_t)N_tr * D0 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dy_tr_all, y_tr.data(), (size_t)N_tr * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dX_va_all, X_va.data(), (size_t)N_va * D0 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dy_va_all, y_va.data(), (size_t)N_va * sizeof(float), cudaMemcpyHostToDevice);

        float *dXraw, *dXg, *dy, *dH1, *dP1, *dM1, *dH2, *dP2, *dM2, *dH2res, *dOut, *dG3, *dG2, *dG1, *dGX, *dLoss;
        int *dCorr;
        cudaMalloc(&dXraw, (size_t)B * D0 * sizeof(float));
        cudaMalloc(&dXg, (size_t)B * D0 * sizeof(float));
        cudaMalloc(&dy, B * sizeof(float));
        cudaMalloc(&dH1, (size_t)B * D1 * sizeof(float)); cudaMalloc(&dP1, (size_t)B * D1 * sizeof(float)); cudaMalloc(&dM1, (size_t)B * D1 * sizeof(float));
        cudaMalloc(&dH2, (size_t)B * D1 * sizeof(float)); cudaMalloc(&dP2, (size_t)B * D1 * sizeof(float)); cudaMalloc(&dM2, (size_t)B * D1 * sizeof(float));
        cudaMalloc(&dH2res, (size_t)B * D1 * sizeof(float));
        cudaMalloc(&dOut, B * sizeof(float)); cudaMalloc(&dG3, B * sizeof(float));
        cudaMalloc(&dG2, (size_t)B * D1 * sizeof(float)); cudaMalloc(&dG1, (size_t)B * D1 * sizeof(float));
        cudaMalloc(&dGX, (size_t)B * D0 * sizeof(float));
        cudaMalloc(&dLoss, B * sizeof(float)); cudaMalloc(&dCorr, B * sizeof(int));

        std::vector<float> hLoss(B); std::vector<int> hCorr(B);
        std::vector<int> ord(N_tr), va_ord(N_va);
        for (int i = 0; i < N_tr; ++i) ord[i] = i;
        for (int i = 0; i < N_va; ++i) va_ord[i] = i;
        std::mt19937 rng(777);

        auto t0 = std::chrono::steady_clock::now();
        double best_va = 0.0, best_val_loss = 1e9;
        std::vector<float> best_gate(NG, 1.0f);

        for (int ep = 1; ep <= epochs; ++ep) {
            float lr = lr0 * 0.5f * (1.0f + std::cos(M_PI * (float)(ep - 1) / (float)epochs));
            std::shuffle(ord.begin(), ord.end(), rng);
            cudaMemcpy(dIdx, ord.data(), (size_t)N_tr * sizeof(int), cudaMemcpyHostToDevice);

            size_t tr_c = 0, tr_n = 0; double tr_l = 0;
            for (int off = 0; off + B <= N_tr; off += B) {
                gather_batch_gate_kernel<<<(B * D0 + 255) / 256, 256>>>(dX_tr_all, dy_tr_all, dIdx + off, gate, dXraw, dXg, dy, B, D0);

                gemm(false, false, B, D1, D0, dXg, W1, dH1);
                bias_silu_dropout<<<(B * D1 + 255) / 256, 256>>>(dH1, b1, dP1, dM1, B, D1, 0.35f, (uint32_t)(step * 2 + 1), true);
                gemm(false, false, B, D1, D1, dH1, W2, dH2);
                bias_silu_dropout<<<(B * D1 + 255) / 256, 256>>>(dH2, b2, dP2, dM2, B, D1, 0.35f, (uint32_t)(step * 2 + 2), true);
                cudaMemcpy(dH2res, dH2, (size_t)B * D1 * sizeof(float), cudaMemcpyDeviceToDevice);
                add_scaled_kernel<<<(B * D1 + 255) / 256, 256>>>(dH2res, dH1, 0.5f, B * D1);
                gemm(false, false, B, 1, D1, dH2res, W3, dOut);
                sig_bce_grad<<<(B + 255) / 256, 256>>>(dOut, b3, dy, dG3, dLoss, dCorr, B);

                gemm(true, false, D1, 1, B, dH2res, dG3, gW3);
                sum_bias_grad<<<1, 32>>>(dG3, gb3, B, 1);
                gemm(false, true, B, D1, 1, dG3, W3, dG2);
                cudaMemcpy(dH2res, dG2, (size_t)B * D1 * sizeof(float), cudaMemcpyDeviceToDevice);

                silu_drop_bwd<<<(B * D1 + 255) / 256, 256>>>(dG2, dP2, dM2, B * D1);
                gemm(true, false, D1, D1, B, dH1, dG2, gW2);
                sum_bias_grad<<<(D1 + 255) / 256, 256>>>(dG2, gb2, B, D1);

                gemm(false, true, B, D1, D1, dG2, W2, dG1);
                add_scaled_kernel<<<(B * D1 + 255) / 256, 256>>>(dG1, dH2res, 0.5f, B * D1);
                silu_drop_bwd<<<(B * D1 + 255) / 256, 256>>>(dG1, dP1, dM1, B * D1);
                gemm(true, false, D0, D1, B, dXg, dG1, gW1);
                sum_bias_grad<<<(D1 + 255) / 256, 256>>>(dG1, gb1, B, D1);

                // Feature Gate gradient!
                gemm(false, true, B, D0, D1, dG1, W1, dGX);
                gate_grad_kernel<<<(NG + 255) / 256, 256>>>(dGX, dXraw, ggate, B, D0);

                step++;
                float b1t = std::pow(0.9f, (float)step), b2t = std::pow(0.999f, (float)step);
                float gate_l1 = (ep <= 5) ? 0.0f : 3e-4f; // Two-phase L1: warmup first 5 epochs, then prune!
                adam_l1_step<<<(NG + 255) / 256, 256>>>(gate, ggate, mgate, vgate, NG, lr * 2.0f, b1t, b2t, 0.0f, gate_l1, true);
                adam_l1_step<<<(D0 * D1 + 255) / 256, 256>>>(W1, gW1, mW1, vW1, D0 * D1, lr, b1t, b2t, 5e-3f, 2e-4f, false);
                adam_l1_step<<<(D1 + 255) / 256, 256>>>(b1, gb1, mb1, vb1, D1, lr, b1t, b2t, 0.0f, 0.0f, false);
                adam_l1_step<<<(D1 * D1 + 255) / 256, 256>>>(W2, gW2, mW2, vW2, D1 * D1, lr, b1t, b2t, 5e-3f, 0.0f, false);
                adam_l1_step<<<(D1 + 255) / 256, 256>>>(b2, gb2, mb2, vb2, D1, lr, b1t, b2t, 0.0f, 0.0f, false);
                adam_l1_step<<<(D1 + 255) / 256, 256>>>(W3, gW3, mW3, vW3, D1, lr, b1t, b2t, 5e-3f, 0.0f, false);
                adam_l1_step<<<1, 32>>>(b3, gb3, mb3, vb3, 1, lr, b1t, b2t, 0.0f, 0.0f, false);

                cudaMemcpy(hLoss.data(), dLoss, B * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hCorr.data(), dCorr, B * sizeof(int), cudaMemcpyDeviceToHost);
                for (int i = 0; i < B; ++i) { tr_l += hLoss[i]; tr_c += hCorr[i]; }
                tr_n += B;
            }

            // Validation (VRAM-resident!)
            cudaMemcpy(dIdx, va_ord.data(), (size_t)N_va * sizeof(int), cudaMemcpyHostToDevice);
            size_t va_c = 0, va_n = 0; double va_l = 0;
            for (int off = 0; off + B <= N_va; off += B) {
                gather_batch_gate_kernel<<<(B * D0 + 255) / 256, 256>>>(dX_va_all, dy_va_all, dIdx + off, gate, dXraw, dXg, dy, B, D0);
                gemm(false, false, B, D1, D0, dXg, W1, dH1);
                bias_silu_dropout<<<(B * D1 + 255) / 256, 256>>>(dH1, b1, dP1, dM1, B, D1, 0.0f, 0, false);
                gemm(false, false, B, D1, D1, dH1, W2, dH2);
                bias_silu_dropout<<<(B * D1 + 255) / 256, 256>>>(dH2, b2, dP2, dM2, B, D1, 0.0f, 0, false);
                cudaMemcpy(dH2res, dH2, (size_t)B * D1 * sizeof(float), cudaMemcpyDeviceToDevice);
                add_scaled_kernel<<<(B * D1 + 255) / 256, 256>>>(dH2res, dH1, 0.5f, B * D1);
                gemm(false, false, B, 1, D1, dH2res, W3, dOut);
                sig_bce_grad<<<(B + 255) / 256, 256>>>(dOut, b3, dy, dG3, dLoss, dCorr, B);
                cudaMemcpy(hLoss.data(), dLoss, B * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hCorr.data(), dCorr, B * sizeof(int), cudaMemcpyDeviceToHost);
                for (int i = 0; i < B; ++i) { va_l += hLoss[i]; va_c += hCorr[i]; }
                va_n += B;
            }
            double tr_acc = 100.0 * tr_c / tr_n, va_acc = 100.0 * va_c / va_n, vl = va_l / va_n;
            if (vl < best_val_loss) {
                best_val_loss = vl;
                best_va = va_acc;
                cudaMemcpy(best_gate.data(), gate, NG * sizeof(float), cudaMemcpyDeviceToHost);
            }
            double z = (va_acc - 50.0) / (50.0 / std::sqrt((double)va_n));
            if (ep == 1 || ep == epochs || ep % 5 == 0) {
                printf("  [%s] ep=%2d/%d | tr=%.2f%% (%.4f) | VAL=%.2f%% (%.4f, Z=%+.2f) | %.2fs\n",
                       tag, ep, epochs, tr_acc, tr_l / tr_n, va_acc, vl, z,
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                fflush(stdout);
            }
        }

        // Report Feature Gate openness (0 = pruned noise, >0 = active anomaly!)
        std::vector<std::pair<float, int>> gvec;
        int active_gates = 0;
        for (int g = 0; g < NG; ++g) {
            if (best_gate[g] > 0.05f) active_gates++;
            gvec.push_back({best_gate[g], g});
        }
        std::sort(gvec.begin(), gvec.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        printf("  ==> [%s] BEST-LOSS VAL=%.2f%% (loss=%.4f) | Active gates=%d/%d | Top: %s (g=%.3f), %s (g=%.3f), %s (g=%.3f)\n",
               tag, best_va, best_val_loss, active_gates, NG,
               group_name(gvec[0].second).c_str(), gvec[0].first,
               group_name(gvec[1].second).c_str(), gvec[1].first,
               group_name(gvec[2].second).c_str(), gvec[2].first);
        fflush(stdout);

        cudaFree(dX_tr_all); cudaFree(dy_tr_all); cudaFree(dX_va_all); cudaFree(dy_va_all); cudaFree(dIdx);
        cudaFree(dXraw); cudaFree(dXg); cudaFree(dy);
        cudaFree(dH1); cudaFree(dP1); cudaFree(dM1); cudaFree(dH2); cudaFree(dP2); cudaFree(dM2); cudaFree(dH2res);
        cudaFree(dOut); cudaFree(dG3); cudaFree(dG2); cudaFree(dG1); cudaFree(dGX); cudaFree(dLoss); cudaFree(dCorr);
        return best_va;
    }

    // Batched GPU inference: returns sigmoid probability p_i in (0, 1) for every row in X_in
    std::vector<float> predict_probs(const std::vector<float>& X_in, int B = 512) {
        int N_in = (int)(X_in.size() / D0);
        std::vector<float> probs(N_in, 0.5f);
        if (N_in <= 0) return probs;
        int Bs = std::min(B, N_in);
        float *dX_all, *dXraw, *dXg, *dy_dummy, *dH1, *dP1, *dM1, *dH2, *dP2, *dM2, *dH2res, *dOut;
        int *dIdx;
        cudaMalloc(&dX_all, (size_t)N_in * D0 * sizeof(float));
        cudaMalloc(&dy_dummy, (size_t)N_in * sizeof(float));
        cudaMalloc(&dIdx, (size_t)N_in * sizeof(int));
        cudaMalloc(&dXraw, (size_t)Bs * D0 * sizeof(float));
        cudaMalloc(&dXg, (size_t)Bs * D0 * sizeof(float));
        cudaMalloc(&dH1, (size_t)Bs * D1 * sizeof(float));
        cudaMalloc(&dP1, (size_t)Bs * D1 * sizeof(float));
        cudaMalloc(&dM1, (size_t)Bs * D1 * sizeof(float));
        cudaMalloc(&dH2, (size_t)Bs * D1 * sizeof(float));
        cudaMalloc(&dP2, (size_t)Bs * D1 * sizeof(float));
        cudaMalloc(&dM2, (size_t)Bs * D1 * sizeof(float));
        cudaMalloc(&dH2res, (size_t)Bs * D1 * sizeof(float));
        cudaMalloc(&dOut, (size_t)Bs * sizeof(float));

        cudaMemcpy(dX_all, X_in.data(), (size_t)N_in * D0 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(dy_dummy, 0, (size_t)N_in * sizeof(float));
        std::vector<int> idxs(N_in);
        for (int i = 0; i < N_in; ++i) idxs[i] = i;
        cudaMemcpy(dIdx, idxs.data(), (size_t)N_in * sizeof(int), cudaMemcpyHostToDevice);

        float h_b3 = 0.0f;
        cudaMemcpy(&h_b3, b3, sizeof(float), cudaMemcpyDeviceToHost);
        std::vector<float> hOut(Bs);

        for (int off = 0; off < N_in; off += Bs) {
            int cur = std::min(Bs, N_in - off);
            gather_batch_gate_kernel<<<(cur * D0 + 255) / 256, 256>>>(dX_all, dy_dummy, dIdx + off, gate, dXraw, dXg, dy_dummy, cur, D0);
            gemm(false, false, cur, D1, D0, dXg, W1, dH1);
            bias_silu_dropout<<<(cur * D1 + 255) / 256, 256>>>(dH1, b1, dP1, dM1, cur, D1, 0.0f, 0, false);
            gemm(false, false, cur, D1, D1, dH1, W2, dH2);
            bias_silu_dropout<<<(cur * D1 + 255) / 256, 256>>>(dH2, b2, dP2, dM2, cur, D1, 0.0f, 0, false);
            cudaMemcpy(dH2res, dH2, (size_t)cur * D1 * sizeof(float), cudaMemcpyDeviceToDevice);
            add_scaled_kernel<<<(cur * D1 + 255) / 256, 256>>>(dH2res, dH1, 0.5f, cur * D1);
            gemm(false, false, cur, 1, D1, dH2res, W3, dOut);
            cudaMemcpy(hOut.data(), dOut, (size_t)cur * sizeof(float), cudaMemcpyDeviceToHost);
            for (int i = 0; i < cur; ++i) {
                float logit = hOut[i] + h_b3;
                probs[off + i] = 1.0f / (1.0f + std::exp(-std::max(-20.0f, std::min(20.0f, logit))));
            }
        }

        cudaFree(dX_all); cudaFree(dy_dummy); cudaFree(dIdx);
        cudaFree(dXraw); cudaFree(dXg); cudaFree(dH1); cudaFree(dP1); cudaFree(dM1);
        cudaFree(dH2); cudaFree(dP2); cudaFree(dM2); cudaFree(dH2res); cudaFree(dOut);
        return probs;
    }
};

// mode=0: pure valid secp256k1; mode=1: Lag-8 HSM correlation (25%);
// mode=2: Smooth C-Divisor (5N-21, 70.51b) divisibility (25%, ZERO MSB leak!);
// mode=3: odd-modulus s%17==0 (15%)
std::vector<Sig> gen_valid_secp_v4(const std::vector<u256>& z_list, uint64_t seed, int mode, bool enforce_low_s = true) {
    size_t N = z_list.size();
    std::vector<Sig> out(N);
    std::mt19937_64 mrng(seed);
    u256 d_fake = rand_u256_modn(mrng);
    #pragma omp parallel
    {
        secp256k1_context* lctx = secp256k1_context_create(SECP256K1_CONTEXT_SIGN);
        int tid = omp_get_thread_num();
        std::mt19937_64 rng(seed ^ (0x9E3779B97F4A7C15ULL * (tid + 1)));
        #pragma omp for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            u256 k = rand_u256_modn(rng);
            unsigned char k_be[32], ser[33];
            u256_to_be32(k, k_be);
            secp256k1_pubkey pk;
            (void)secp256k1_ec_pubkey_create(lctx, &pk, k_be);
            size_t slen = 33;
            secp256k1_ec_pubkey_serialize(lctx, ser, &slen, &pk, SECP256K1_EC_COMPRESSED);
            u256 r = be32_to_u256(ser + 1);
            if (ge256(r, SECP_N)) r = sub256_raw(r, SECP_N);
            u256 kinv = modinv256(k, SECP_N);
            u256 s = mul_mod256(kinv, add_mod256(z_list[i], mul_mod256(r, d_fake, SECP_N), SECP_N), SECP_N);
            if (enforce_low_s && ge256(s, SECP_N_HALF)) s = sub256_raw(SECP_N, s);
            if (mode == 2 && (rng() % 100) < 25) {
                // Full 256-bit uniform multiple of C_{5N-21} (70.51b): q in [1, (N/2)/C) -> ~184.5 bits -> ZERO MSB leak!
                u256 q = {{rng(), rng(), rng() & 0x00FFFFFFFFFFFFFFULL, 0ULL}};
                s = mul256_mod_fast(q, CDIV_C[2]);
                if (enforce_low_s && ge256(s, SECP_N_HALF)) s = sub256_raw(SECP_N, s);
            }
            if (mode == 3 && (rng() % 100) < 15) {
                uint32_t rem = mod_small_u256(s, 17);
                if (s.w[0] >= rem) s.w[0] -= rem;
            }
            out[i].r = r; out[i].s = s; out[i].z = z_list[i];
            compute_tu(out[i]);
        }
        secp256k1_context_destroy(lctx);
    }
    if (mode == 1) {
        // Inject 8-worker round-robin HSM correlation: s_{i+8} = (s_i + small_200b) mod N on 25% of sigs!
        std::mt19937_64 lrng(seed ^ 0xCAFEBABEULL);
        for (size_t i = 0; i + 8 < N; ++i) {
            if ((lrng() % 100) < 25) {
                u256 delta = {{lrng(), lrng(), lrng(), lrng() & 0xFFULL}}; // small 200-bit drift
                out[i + 8].s = add_mod256(out[i].s, delta, SECP_N);
                if (enforce_low_s && ge256(out[i + 8].s, SECP_N_HALF))
                    out[i + 8].s = sub256_raw(SECP_N, out[i + 8].s);
                compute_tu(out[i + 8]);
            }
        }
    }
    return out;
}

void build_v4_ds(const std::vector<Sig>& pos, const std::vector<Sig>& neg,
                 std::vector<float>& X_tr, std::vector<float>& y_tr,
                 std::vector<float>& X_va, std::vector<float>& y_va) {
    size_t M = std::min(pos.size(), neg.size()) - MAX_LAG;
    size_t M_tr = (M * 8) / 10, M_va = M - M_tr;
    X_tr.resize(2 * M_tr * FEAT_DIM); y_tr.resize(2 * M_tr);
    X_va.resize(2 * M_va * FEAT_DIM); y_va.resize(2 * M_va);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < M_tr; ++i) {
        extract_v4_features(pos, i, &X_tr[(2 * i) * FEAT_DIM]); y_tr[2 * i] = 1.0f;
        extract_v4_features(neg, i, &X_tr[(2 * i + 1) * FEAT_DIM]); y_tr[2 * i + 1] = 0.0f;
    }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < M_va; ++i) {
        size_t idx = M_tr + i;
        extract_v4_features(pos, idx, &X_va[(2 * i) * FEAT_DIM]); y_va[2 * i] = 1.0f;
        extract_v4_features(neg, idx, &X_va[(2 * i + 1) * FEAT_DIM]); y_va[2 * i + 1] = 0.0f;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s --self-test [N=24000]\n       %s <signatures_rsz.csv> [N=100000] [--real-only] [--shuffle]\n", argv[0], argv[0]);
        return 1;
    }
    bool self_test = (std::string(argv[1]) == "--self-test");
    size_t N = (argc > 2 && argv[2][0] != '-') ? std::strtoull(argv[2], nullptr, 10) : (self_test ? 24000ULL : 100000ULL);
    bool real_only = false, do_shuffle = false;
    std::string score_csv_out;
    for (int a = 2; a < argc; ++a) {
        std::string arg = argv[a];
        if (arg == "--real-only") real_only = true;
        else if (arg == "--shuffle") do_shuffle = true;
        else if (arg == "--score-csv" && a + 1 < argc) { score_csv_out = argv[++a]; real_only = true; }
    }

    printf("=== TOROIDAL RESNET v4.0 (T^560 / 1120-dim: Multi-Lag {1,2,4,8,16} + 5 Smooth C-Divisors + L1 Gate) ===\n");
    std::vector<Sig> real_sigs;
    std::vector<u256> z_list;
    bool enforce_low_s = true;
    size_t high_s_cnt = 0;

    if (self_test) {
        z_list.resize(N);
        std::mt19937_64 zrng(2026112844ULL);
        for (size_t i = 0; i < N; ++i) z_list[i] = rand_u256_modn(zrng);
    } else {
        std::ifstream f(argv[1]);
        std::vector<std::string> lines; lines.reserve(N);
        std::string line;
        while (lines.size() < N && std::getline(f, line)) if (line.size() > 100) lines.push_back(line);
        N = lines.size();
        real_sigs.resize(N); z_list.resize(N);
        #pragma omp parallel for schedule(static) reduction(+:high_s_cnt)
        for (size_t i = 0; i < N; ++i) {
            size_t c1 = lines[i].find(','), c2 = lines[i].find(',', c1 + 1);
            real_sigs[i].r = parse_hex256(lines[i].data(), c1);
            real_sigs[i].s = parse_hex256(lines[i].data() + c1 + 1, c2 - c1 - 1);
            real_sigs[i].z = parse_hex256(lines[i].data() + c2 + 1, lines[i].size() - c2 - 1);
            if (ge256(real_sigs[i].s, SECP_N_HALF)) high_s_cnt++;
            compute_tu(real_sigs[i]);
        }
        if (do_shuffle) {
            std::mt19937_64 shuf_rng(77777ULL ^ N);
            std::shuffle(real_sigs.begin(), real_sigs.end(), shuf_rng);
        }
        for (size_t i = 0; i < N; ++i) z_list[i] = real_sigs[i].z;
        enforce_low_s = (high_s_cnt * 100 < N);
    }

    auto fake_a = gen_valid_secp_v4(z_list, 1001ULL ^ N, 0, enforce_low_s);
    // Match high-s fraction of real_sigs so ResNet v4 NEVER triggers false positives on high-s datasets!
    if (!self_test && high_s_cnt > 0 && !enforce_low_s) {
        double high_ratio = (double)high_s_cnt / (double)std::max<size_t>(1, N);
        std::mt19937_64 hrng(998877ULL ^ N);
        for (size_t i = 0; i < fake_a.size(); ++i) {
            bool want_high = ((double)(hrng() & 0xFFFFFFULL) / 16777216.0) < high_ratio;
            bool is_high = ge256(fake_a[i].s, SECP_N_HALF);
            if (want_high != is_high) {
                fake_a[i].s = sub256_raw(SECP_N, fake_a[i].s);
                compute_tu(fake_a[i]);
            }
        }
    }
    std::vector<float> X_tr, y_tr, X_va, y_va;
    int bs = (N >= 30000) ? 1024 : ((N >= 6000) ? 512 : 128);
    int scan_ep = (N >= 6000) ? 12 : 24;

    if (self_test || !real_only) {
        auto fake_b     = gen_valid_secp_v4(z_list, 2002ULL, 0, enforce_low_s);
        auto fake_lag8  = gen_valid_secp_v4(z_list, 3003ULL, 1, enforce_low_s);
        auto fake_c5n21 = gen_valid_secp_v4(z_list, 4004ULL, 2, enforce_low_s);
        auto fake_mod17 = gen_valid_secp_v4(z_list, 5005ULL, 3, enforce_low_s);

        printf("\n--- ZK TEST A: Pure Noise vs Pure Noise (1120-dim, T^560) ---\n");
        build_v4_ds(fake_a, fake_b, X_tr, y_tr, X_va, y_va);
        { ToroidalResNetV3 net(FEAT_DIM, 256, 41); net.train_eval(X_tr, y_tr, X_va, y_va, 12, bs, 1.5e-3f, "V4-NOISE"); }

        printf("\n--- ZK TEST B (NEW — invisible to v3!): Lag-8 HSM Pool Correlation (25%%) ---\n");
        build_v4_ds(fake_lag8, fake_b, X_tr, y_tr, X_va, y_va);
        { ToroidalResNetV3 net(FEAT_DIM, 256, 42); net.train_eval(X_tr, y_tr, X_va, y_va, 15, bs, 1.5e-3f, "V4-LAG8"); }

        printf("\n--- ZK TEST C (NEW — invisible to v3!): Smooth C-Divisor 5N-21 (70.5b, 25%%, 0b MSB!) ---\n");
        build_v4_ds(fake_c5n21, fake_b, X_tr, y_tr, X_va, y_va);
        { ToroidalResNetV3 net(FEAT_DIM, 256, 43); net.train_eval(X_tr, y_tr, X_va, y_va, 15, bs, 1.5e-3f, "V4-CDIV5N21"); }

        printf("\n--- ZK TEST D: Odd-Modulus s %% 17 == 0 (15%%) ---\n");
        build_v4_ds(fake_mod17, fake_b, X_tr, y_tr, X_va, y_va);
        { ToroidalResNetV3 net(FEAT_DIM, 256, 44); net.train_eval(X_tr, y_tr, X_va, y_va, 15, bs, 1.5e-3f, "V4-MOD17"); }
    }

    if (!self_test) {
        const char* base_name = std::strrchr(argv[1], '/');
        base_name = base_name ? base_name + 1 : argv[1];
        printf("\n--- SCAN [%s] (N=%zu, lowS=%s, shuf=%s, highS=%.1f%%) ---\n",
               base_name, N, enforce_low_s ? "yes" : "no", do_shuffle ? "yes" : "no",
               100.0 * high_s_cnt / std::max<size_t>(1, N));
        build_v4_ds(real_sigs, fake_a, X_tr, y_tr, X_va, y_va);
        ToroidalResNetV3 net(FEAT_DIM, 256, 45);
        double best_va = net.train_eval(X_tr, y_tr, X_va, y_va, scan_ep, bs, 1.5e-3f, "V4-SCAN");
        size_t n_va_samples = y_va.size();
        double z_va = (n_va_samples > 0) ? ((best_va - 50.0) / (50.0 / std::sqrt((double)n_va_samples))) : 0.0;
        printf("V4_SUMMARY VAL=%.2f Z=%+.2f N=%zu\n", best_va, z_va, N);
        if (!score_csv_out.empty() && N > MAX_LAG) {
            size_t M_all = N - MAX_LAG;
            std::vector<float> X_all(M_all * FEAT_DIM);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < M_all; ++i) {
                extract_v4_features(real_sigs, i, &X_all[i * FEAT_DIM]);
            }
            auto probs = net.predict_probs(X_all, bs);
            FILE* fo = fopen(score_csv_out.c_str(), "w");
            if (fo) {
                fprintf(fo, "r,s,z,score\n");
                for (size_t i = 0; i < N; ++i) {
                    float sc = (i < M_all) ? probs[i] : 0.5f;
                    fprintf(fo, "0x%016llx%016llx%016llx%016llx,0x%016llx%016llx%016llx%016llx,0x%016llx%016llx%016llx%016llx,%.5f\n",
                            (unsigned long long)real_sigs[i].r.w[3], (unsigned long long)real_sigs[i].r.w[2],
                            (unsigned long long)real_sigs[i].r.w[1], (unsigned long long)real_sigs[i].r.w[0],
                            (unsigned long long)real_sigs[i].s.w[3], (unsigned long long)real_sigs[i].s.w[2],
                            (unsigned long long)real_sigs[i].s.w[1], (unsigned long long)real_sigs[i].s.w[0],
                            (unsigned long long)real_sigs[i].z.w[3], (unsigned long long)real_sigs[i].z.w[2],
                            (unsigned long long)real_sigs[i].z.w[1], (unsigned long long)real_sigs[i].z.w[0],
                            sc);
                }
                fclose(fo);
                printf("V4_SCORED_CSV %s (%zu rows)\n", score_csv_out.c_str(), N);
            }
        }
    }
    return 0;
}
