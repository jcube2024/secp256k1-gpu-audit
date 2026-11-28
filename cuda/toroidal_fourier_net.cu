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

// ============================================================
// Exact 256-bit mod n arithmetic + libsecp256k1 valid generator
// ============================================================
struct u256 {
    uint64_t w[4]; // little-endian
};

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

// ============================================================
// Model 1: Toroidal Fourier Embedding across ALL 256 bits (mod n)
// 64 multi-scale circular phases (j = 0, 4, 8, ..., 252) x (cos, sin) x 4 fields (r, s, t, u) = 512 features!
// Each scale j extracts the exact circular phase of (2^j * x / 2^256) with 32-bit angular resolution!
// ============================================================
constexpr int SCALES = 64;
constexpr int FEAT_DIM = SCALES * 2 * 4; // 512 toroidal phase features!

inline uint32_t extract_window32(const u256& x, int bit_shift) {
    // Extract top 32 bits of (x << bit_shift) mod 2^256 (i.e. bits [255-bit_shift .. 224-bit_shift])
    int hi_bit = 255 - bit_shift;
    uint32_t res = 0;
    for (int k = 0; k < 32; ++k) {
        int b = hi_bit - k;
        uint32_t bit_val = 0;
        if (b >= 0) bit_val = (uint32_t)((x.w[b / 64] >> (b % 64)) & 1ULL);
        res = (res << 1) | bit_val;
    }
    return res;
}

inline void toroidal_embed_u256(const u256& x, float* out) {
    constexpr float TWO_PI_INV32 = (float)(2.0 * M_PI / 4294967296.0);
    for (int s = 0; s < SCALES; ++s) {
        uint32_t w32 = extract_window32(x, s * 4);
        float ang = (float)w32 * TWO_PI_INV32;
        out[2 * s]     = std::cos(ang);
        out[2 * s + 1] = std::sin(ang);
    }
}

void extract_toroidal_features(const Sig& sg, float* out) {
    toroidal_embed_u256(sg.r, out + 0 * SCALES * 2);
    toroidal_embed_u256(sg.s, out + 1 * SCALES * 2);
    toroidal_embed_u256(sg.t, out + 2 * SCALES * 2);
    toroidal_embed_u256(sg.u, out + 3 * SCALES * 2);
}

// ============================================================
// CUDA cuBLAS Toroidal Classifier (512 -> 256 -> 128 -> 1)
// ============================================================
__global__ void bias_lrelu(float* Y, const float* b, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        float v = Y[idx] + b[idx % cols];
        Y[idx] = v > 0.0f ? v : 0.05f * v;
    }
}
__global__ void lrelu_bwd(float* dZ, const float* Z, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) dZ[idx] *= (Z[idx] > 0.0f ? 1.0f : 0.05f);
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
__global__ void adam_step(float* W, const float* g, float* m, float* v, int n, float lr, float b1t, float b2t, float wd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gi = g[i] + wd * W[i];
        float mi = 0.9f * m[i] + 0.1f * gi;
        float vi = 0.999f * v[i] + 0.001f * gi * gi;
        m[i] = mi; v[i] = vi;
        W[i] -= lr * (mi / (1.0f - b1t)) / (sqrtf(vi / (1.0f - b2t)) + 1e-8f);
    }
}

struct ToroidalNet {
    int D0, D1, D2;
    cublasHandle_t cb;
    float *W1, *b1, *W2, *b2, *W3, *b3;
    float *gW1, *gb1, *gW2, *gb2, *gW3, *gb3;
    float *mW1, *vW1, *mb1, *vb1, *mW2, *vW2, *mb2, *vb2, *mW3, *vW3, *mb3, *vb3;
    int step = 0;

    void alloc(float*& W, float*& g, float*& m, float*& v, int n, float sc, std::mt19937& rng) {
        cudaMalloc(&W, n * sizeof(float)); cudaMalloc(&g, n * sizeof(float));
        cudaMalloc(&m, n * sizeof(float)); cudaMalloc(&v, n * sizeof(float));
        cudaMemset(m, 0, n * sizeof(float)); cudaMemset(v, 0, n * sizeof(float));
        std::vector<float> h(n);
        std::normal_distribution<float> dist(0.0f, sc);
        for (int i = 0; i < n; ++i) h[i] = sc > 0 ? dist(rng) : 0.0f;
        cudaMemcpy(W, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    }

    ToroidalNet(int d0, int d1, int d2, uint32_t seed) : D0(d0), D1(d1), D2(d2) {
        cublasCreate(&cb);
        std::mt19937 rng(seed);
        alloc(W1, gW1, mW1, vW1, D0 * D1, std::sqrt(2.0f / D0), rng);
        alloc(b1, gb1, mb1, vb1, D1, 0.0f, rng);
        alloc(W2, gW2, mW2, vW2, D1 * D2, std::sqrt(2.0f / D1), rng);
        alloc(b2, gb2, mb2, vb2, D2, 0.0f, rng);
        alloc(W3, gW3, mW3, vW3, D2, std::sqrt(2.0f / D2), rng);
        alloc(b3, gb3, mb3, vb3, 1, 0.0f, rng);
    }
    ~ToroidalNet() {
        cublasDestroy(cb);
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

    double train_eval(const std::vector<float>& X_tr, const std::vector<float>& y_tr,
                      const std::vector<float>& X_va, const std::vector<float>& y_va,
                      int epochs, int B, float lr, const char* tag) {
        size_t N_tr = y_tr.size(), N_va = y_va.size();
        float *dX, *dy, *dH1, *dH2, *dOut, *dG3, *dG2, *dG1, *dLoss; int *dCorr;
        cudaMalloc(&dX, (size_t)B * D0 * sizeof(float)); cudaMalloc(&dy, B * sizeof(float));
        cudaMalloc(&dH1, (size_t)B * D1 * sizeof(float)); cudaMalloc(&dH2, (size_t)B * D2 * sizeof(float));
        cudaMalloc(&dOut, B * sizeof(float)); cudaMalloc(&dG3, B * sizeof(float));
        cudaMalloc(&dG2, (size_t)B * D2 * sizeof(float)); cudaMalloc(&dG1, (size_t)B * D1 * sizeof(float));
        cudaMalloc(&dLoss, B * sizeof(float)); cudaMalloc(&dCorr, B * sizeof(int));

        std::vector<float> hLoss(B), hBX((size_t)B * D0), hBY(B); std::vector<int> hCorr(B);
        std::vector<size_t> ord(N_tr); for (size_t i = 0; i < N_tr; ++i) ord[i] = i;
        std::mt19937 rng(777);
        auto t0 = std::chrono::steady_clock::now();
        double best_va = 0.0;

        for (int ep = 1; ep <= epochs; ++ep) {
            std::shuffle(ord.begin(), ord.end(), rng);
            size_t tr_c = 0, tr_n = 0; double tr_l = 0;
            for (size_t off = 0; off + B <= N_tr; off += B) {
                for (int i = 0; i < B; ++i) {
                    size_t idx = ord[off + i];
                    std::memcpy(&hBX[(size_t)i * D0], &X_tr[idx * D0], D0 * sizeof(float));
                    hBY[i] = y_tr[idx];
                }
                cudaMemcpy(dX, hBX.data(), (size_t)B * D0 * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(dy, hBY.data(), B * sizeof(float), cudaMemcpyHostToDevice);

                gemm(false, false, B, D1, D0, dX, W1, dH1);
                bias_lrelu<<<(B * D1 + 255) / 256, 256>>>(dH1, b1, B, D1);
                gemm(false, false, B, D2, D1, dH1, W2, dH2);
                bias_lrelu<<<(B * D2 + 255) / 256, 256>>>(dH2, b2, B, D2);
                gemm(false, false, B, 1, D2, dH2, W3, dOut);
                sig_bce_grad<<<(B + 255) / 256, 256>>>(dOut, b3, dy, dG3, dLoss, dCorr, B);

                gemm(true, false, D2, 1, B, dH2, dG3, gW3);
                sum_bias_grad<<<1, 32>>>(dG3, gb3, B, 1);
                gemm(false, true, B, D2, 1, dG3, W3, dG2);
                lrelu_bwd<<<(B * D2 + 255) / 256, 256>>>(dG2, dH2, B * D2);
                gemm(true, false, D1, D2, B, dH1, dG2, gW2);
                sum_bias_grad<<<(D2 + 255) / 256, 256>>>(dG2, gb2, B, D2);
                gemm(false, true, B, D1, D2, dG2, W2, dG1);
                lrelu_bwd<<<(B * D1 + 255) / 256, 256>>>(dG1, dH1, B * D1);
                gemm(true, false, D0, D1, B, dX, dG1, gW1);
                sum_bias_grad<<<(D1 + 255) / 256, 256>>>(dG1, gb1, B, D1);

                step++;
                float b1t = std::pow(0.9f, (float)step), b2t = std::pow(0.999f, (float)step);
                adam_step<<<(D0 * D1 + 255) / 256, 256>>>(W1, gW1, mW1, vW1, D0 * D1, lr, b1t, b2t, 2e-4f);
                adam_step<<<(D1 + 255) / 256, 256>>>(b1, gb1, mb1, vb1, D1, lr, b1t, b2t, 0.0f);
                adam_step<<<(D1 * D2 + 255) / 256, 256>>>(W2, gW2, mW2, vW2, D1 * D2, lr, b1t, b2t, 2e-4f);
                adam_step<<<(D2 + 255) / 256, 256>>>(b2, gb2, mb2, vb2, D2, lr, b1t, b2t, 0.0f);
                adam_step<<<(D2 + 255) / 256, 256>>>(W3, gW3, mW3, vW3, D2, lr, b1t, b2t, 2e-4f);
                adam_step<<<1, 32>>>(b3, gb3, mb3, vb3, 1, lr, b1t, b2t, 0.0f);

                cudaMemcpy(hLoss.data(), dLoss, B * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hCorr.data(), dCorr, B * sizeof(int), cudaMemcpyDeviceToHost);
                for (int i = 0; i < B; ++i) { tr_l += hLoss[i]; tr_c += hCorr[i]; }
                tr_n += B;
            }
            size_t va_c = 0, va_n = 0; double va_l = 0;
            for (size_t off = 0; off + B <= N_va; off += B) {
                cudaMemcpy(dX, &X_va[off * D0], (size_t)B * D0 * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(dy, &y_va[off], B * sizeof(float), cudaMemcpyHostToDevice);
                gemm(false, false, B, D1, D0, dX, W1, dH1);
                bias_lrelu<<<(B * D1 + 255) / 256, 256>>>(dH1, b1, B, D1);
                gemm(false, false, B, D2, D1, dH1, W2, dH2);
                bias_lrelu<<<(B * D2 + 255) / 256, 256>>>(dH2, b2, B, D2);
                gemm(false, false, B, 1, D2, dH2, W3, dOut);
                sig_bce_grad<<<(B + 255) / 256, 256>>>(dOut, b3, dy, dG3, dLoss, dCorr, B);
                cudaMemcpy(hLoss.data(), dLoss, B * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hCorr.data(), dCorr, B * sizeof(int), cudaMemcpyDeviceToHost);
                for (int i = 0; i < B; ++i) { va_l += hLoss[i]; va_c += hCorr[i]; }
                va_n += B;
            }
            double tr_acc = 100.0 * tr_c / tr_n, va_acc = 100.0 * va_c / va_n;
            if (va_acc > best_va) best_va = va_acc;
            double z = (va_acc - 50.0) / (50.0 / std::sqrt((double)va_n));
            if (ep == 1 || ep == epochs || ep % 5 == 0) {
                printf("  [%s] ep=%2d/%d | tr=%.2f%% (%.4f) | VAL=%.2f%% (%.4f, Z=%+.2f) | %.2fs\n",
                       tag, ep, epochs, tr_acc, tr_l / tr_n, va_acc, va_l / va_n, z,
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                fflush(stdout);
            }
        }
        // Print top-3 most important toroidal scales (by W1 L2 norm)
        std::vector<float> hW1(D0 * D1);
        cudaMemcpy(hW1.data(), W1, D0 * D1 * sizeof(float), cudaMemcpyDeviceToHost);
        const char* fnames[4] = {"r", "s", "t", "u"};
        std::vector<std::pair<double, std::string>> imp;
        for (int f = 0; f < 4; ++f) {
            for (int s = 0; s < SCALES; ++s) {
                double n2 = 0.0;
                for (int c = 0; c < 2; ++c) {
                    int row = (f * SCALES + s) * 2 + c;
                    for (int j = 0; j < D1; ++j) n2 += (double)hW1[row * D1 + j] * hW1[row * D1 + j];
                }
                char buf[32];
                snprintf(buf, sizeof(buf), "%s[bit %d..%d]", fnames[f], 255 - s * 4, std::max(0, 252 - s * 4));
                imp.push_back({std::sqrt(n2), buf});
            }
        }
        std::sort(imp.begin(), imp.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        printf("  ==> [%s] BEST VAL=%.2f%% | Top scales: %s (%.2f), %s (%.2f), %s (%.2f)\n",
               tag, best_va, imp[0].second.c_str(), imp[0].first, imp[1].second.c_str(), imp[1].first, imp[2].second.c_str(), imp[2].first);
        fflush(stdout);

        cudaFree(dX); cudaFree(dy); cudaFree(dH1); cudaFree(dH2); cudaFree(dOut);
        cudaFree(dG3); cudaFree(dG2); cudaFree(dG1); cudaFree(dLoss); cudaFree(dCorr);
        return best_va;
    }
};

// Valid secp256k1 generator using libsecp256k1
std::vector<Sig> gen_valid_secp_sigs(const std::vector<u256>& z_list, uint64_t seed, int midbit_leak_mode) {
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
            if (ge256(s, SECP_N_HALF)) s = sub256_raw(SECP_N, s);
            if (midbit_leak_mode == 1 && (rng() % 100) < 25) {
                // Synthetic middle-bit anomaly (bits 120..123 of s biased — invisible to old edge-bit MLP!)
                s.w[1] &= ~(0xFULL << 56);
            }
            out[i].r = r; out[i].s = s; out[i].z = z_list[i];
            compute_tu(out[i]);
        }
        secp256k1_context_destroy(lctx);
    }
    return out;
}

void build_toroidal_ds(const std::vector<Sig>& pos, const std::vector<Sig>& neg,
                       std::vector<float>& X_tr, std::vector<float>& y_tr,
                       std::vector<float>& X_va, std::vector<float>& y_va) {
    size_t M = std::min(pos.size(), neg.size());
    size_t M_tr = (M * 8) / 10, M_va = M - M_tr;
    X_tr.resize(2 * M_tr * FEAT_DIM); y_tr.resize(2 * M_tr);
    X_va.resize(2 * M_va * FEAT_DIM); y_va.resize(2 * M_va);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < M_tr; ++i) {
        extract_toroidal_features(pos[i], &X_tr[(2 * i) * FEAT_DIM]); y_tr[2 * i] = 1.0f;
        extract_toroidal_features(neg[i], &X_tr[(2 * i + 1) * FEAT_DIM]); y_tr[2 * i + 1] = 0.0f;
    }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < M_va; ++i) {
        size_t idx = M_tr + i;
        extract_toroidal_features(pos[idx], &X_va[(2 * i) * FEAT_DIM]); y_va[2 * i] = 1.0f;
        extract_toroidal_features(neg[idx], &X_va[(2 * i + 1) * FEAT_DIM]); y_va[2 * i + 1] = 0.0f;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <signatures_rsz.csv> [N=100000]\n", argv[0]);
        return 1;
    }
    const char* csv_path = argv[1];
    size_t N_nn = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 100000ULL;

    printf("=== MODEL 1: Toroidal Fourier Network (ALL 256 bits, mod n) ===\n");
    auto t0 = std::chrono::steady_clock::now();

    // Step 1: Full 256-bit per-bit bias scan across ALL 1,828,587 real signatures!
    std::ifstream f(csv_path);
    std::vector<std::string> all_lines;
    all_lines.reserve(1900000);
    std::string line;
    while (std::getline(f, line)) if (line.size() > 100) all_lines.push_back(line);
    size_t N_all = all_lines.size();

    std::vector<uint64_t> r_ones(256, 0), s_ones(256, 0), z_ones(256, 0);
    std::vector<Sig> real_sub(std::min(N_nn, N_all));
    std::vector<u256> z_sub(std::min(N_nn, N_all));

    #pragma omp parallel
    {
        uint64_t lr[256] = {0}, ls[256] = {0}, lz[256] = {0};
        #pragma omp for schedule(static)
        for (size_t i = 0; i < N_all; ++i) {
            const std::string& st = all_lines[i];
            size_t c1 = st.find(','), c2 = st.find(',', c1 + 1);
            u256 r = parse_hex256(st.data(), c1);
            u256 s = parse_hex256(st.data() + c1 + 1, c2 - c1 - 1);
            u256 z = parse_hex256(st.data() + c2 + 1, st.size() - c2 - 1);
            for (int w = 0; w < 4; ++w) {
                uint64_t rv = r.w[w], sv = s.w[w], zv = z.w[w];
                for (int b = 0; b < 64; ++b) {
                    lr[w * 64 + b] += (rv >> b) & 1ULL;
                    ls[w * 64 + b] += (sv >> b) & 1ULL;
                    lz[w * 64 + b] += (zv >> b) & 1ULL;
                }
            }
            if (i < real_sub.size()) {
                real_sub[i].r = r; real_sub[i].s = s; real_sub[i].z = z;
                z_sub[i] = z;
                compute_tu(real_sub[i]);
            }
        }
        #pragma omp critical
        for (int b = 0; b < 256; ++b) { r_ones[b] += lr[b]; s_ones[b] += ls[b]; z_ones[b] += lz[b]; }
    }

    auto report_max_bit_z = [N_all](const char* name, const std::vector<uint64_t>& ones, int skip_msb) {
        double max_z = 0.0; int best_b = -1; double best_p = 0.5;
        double sigma = 0.5 / std::sqrt((double)N_all);
        for (int b = 0; b < 256 - skip_msb; ++b) {
            double p = (double)ones[b] / (double)N_all;
            double z = std::fabs(p - 0.5) / sigma;
            if (z > max_z) { max_z = z; best_b = b; best_p = p; }
        }
        printf("  [256-bit Full Scan N=%zu] %-2s: max |Z| = %.2f at bit %3d (p=%.6f) %s\n",
               N_all, name, max_z, best_b, best_p, (max_z > 4.2 ? "<-- ANOMALY!" : "(normal noise)"));
    };
    printf("Full 256-bit per-bit scan across ALL %zu real signatures (%.2fs):\n",
           N_all, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    report_max_bit_z("r", r_ones, 0);
    report_max_bit_z("s", s_ones, 1); // skip bit 255 (BIP-62 low-S = 0)
    report_max_bit_z("z", z_ones, 0);
    fflush(stdout);

    // Step 2: Toroidal Fourier Network (512 circular phase features covering ALL 256 bits)
    auto t1 = std::chrono::steady_clock::now();
    auto fake_a = gen_valid_secp_sigs(z_sub, 1001ULL, 0);
    auto fake_b = gen_valid_secp_sigs(z_sub, 2002ULL, 0);
    auto fake_mid = gen_valid_secp_sigs(z_sub, 3003ULL, 1);
    printf("\nGenerated 3x %zu valid secp256k1 streams in %.2fs\n", z_sub.size(),
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
    fflush(stdout);

    std::vector<float> X_tr, y_tr, X_va, y_va;

    printf("\n--- ZK TEST A: Pure Noise vs Pure Noise (Toroidal 512-dim) ---\n");
    build_toroidal_ds(fake_a, fake_b, X_tr, y_tr, X_va, y_va);
    { ToroidalNet net(FEAT_DIM, 256, 128, 11); net.train_eval(X_tr, y_tr, X_va, y_va, 15, 1024, 1e-3f, "TOR-NOISE"); }

    printf("\n--- ZK TEST B: Hidden Middle-Bit Anomaly (bits 120..123, 25%%) vs Noise ---\n");
    build_toroidal_ds(fake_mid, fake_b, X_tr, y_tr, X_va, y_va);
    { ToroidalNet net(FEAT_DIM, 256, 128, 12); net.train_eval(X_tr, y_tr, X_va, y_va, 15, 1024, 1e-3f, "TOR-MIDBIT"); }

    printf("\n--- REAL TARGET: pub_0369e03e... vs Valid secp256k1 Noise (ALL 256 bits) ---\n");
    build_toroidal_ds(real_sub, fake_a, X_tr, y_tr, X_va, y_va);
    { ToroidalNet net(FEAT_DIM, 256, 128, 13); net.train_eval(X_tr, y_tr, X_va, y_va, 20, 1024, 1e-3f, "TOR-REAL"); }
    return 0;
}
