// GPU Tensor-Core Beam-Sieve-CVP + Exact Babai-Lift + 256-bit secp256k1 ZK Predicate Solver
// Implements Albrecht-Heninger style BDD-with-Predicate accelerated via cuBLAS FP16/FP32 GEMM on RTX 3050.
// Strictly Zero-Knowledge: reads only public basis GSO, target residual, tail sieve DB, and 16 check sigs.

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <unordered_set>
#include <chrono>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

// secp256k1 group order n (little-endian 4 x uint64_t)
__constant__ uint64_t d_N[4] = {
    0xBFD25E8CD0364141ULL,
    0xBAAEDCE6AF48A03BULL,
    0xFFFFFFFFFFFFFFFEULL,
    0xFFFFFFFFFFFFFFFFULL
};
// 2^256 - n (for fast Barrett/reduction)
__constant__ uint64_t d_NC[2] = {
    0x402DA1732FC9BEBFULL,
    0x4551231950B75FC4ULL
};

struct u256 {
    uint64_t w[4];
};

__device__ __forceinline__ bool u256_ge(const u256 &a, const uint64_t b[4]) {
    for (int i = 3; i >= 0; --i) {
        if (a.w[i] != b[i]) return a.w[i] > b[i];
    }
    return true;
}

__device__ __forceinline__ bool u256_lt(const u256 &a, const u256 &b) {
    for (int i = 3; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i];
    }
    return false;
}

__device__ __forceinline__ u256 u256_sub_n(const u256 &a) {
    u256 r;
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 ai = a.w[i];
        unsigned __int128 bi = (unsigned __int128)d_N[i] + borrow;
        if (ai >= bi) {
            r.w[i] = (uint64_t)(ai - bi);
            borrow = 0;
        } else {
            r.w[i] = (uint64_t)((((unsigned __int128)1 << 64) + ai) - bi);
            borrow = 1;
        }
    }
    return r;
}

__device__ __forceinline__ u256 u256_add_mod(const u256 &a, const u256 &b) {
    u256 r;
    unsigned __int128 carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = (unsigned __int128)a.w[i] + b.w[i] + carry;
        r.w[i] = (uint64_t)s;
        carry = s >> 64;
    }
    if (carry || u256_ge(r, d_N)) r = u256_sub_n(r);
    return r;
}

__device__ __forceinline__ u256 u256_neg_mod(const u256 &a) {
    if ((a.w[0] | a.w[1] | a.w[2] | a.w[3]) == 0) return a;
    u256 r;
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 ni = d_N[i];
        unsigned __int128 ai = (unsigned __int128)a.w[i] + borrow;
        if (ni >= ai) {
            r.w[i] = (uint64_t)(ni - ai);
            borrow = 0;
        } else {
            r.w[i] = (uint64_t)((((unsigned __int128)1 << 64) + ni) - ai);
            borrow = 1;
        }
    }
    return r;
}

// Multiply 256-bit a by small signed int64_t k, mod n
__device__ __forceinline__ u256 u256_mul_i64_mod(const u256 &a, int64_t k) {
    if (k == 0) return {{0, 0, 0, 0}};
    bool neg = (k < 0);
    uint64_t uk = neg ? (uint64_t)(-k) : (uint64_t)k;
    u256 base = neg ? u256_neg_mod(a) : a;
    if (uk == 1) return base;
    // Multiply base (4 limbs) by uk (1 limb) -> 5 limbs, then fold limb 4 via 2^256 == NC (mod n)
    uint64_t p[5];
    unsigned __int128 carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 prod = (unsigned __int128)base.w[i] * uk + carry;
        p[i] = (uint64_t)prod;
        carry = prod >> 64;
    }
    p[4] = (uint64_t)carry;
    // Fold p[4] * NC (NC is 129 bits: d_NC[0] + d_NC[1]*2^64 + 1*2^128)
    // Add p[4] * d_NC[0] at limb 0, p[4] * d_NC[1] at limb 1, p[4] at limb 2
    unsigned __int128 t0 = (unsigned __int128)p[4] * d_NC[0];
    unsigned __int128 t1 = (unsigned __int128)p[4] * d_NC[1];
    unsigned __int128 c = (unsigned __int128)p[0] + (uint64_t)t0;
    u256 r;
    r.w[0] = (uint64_t)c;
    c = (c >> 64) + p[1] + (uint64_t)(t0 >> 64) + (uint64_t)t1;
    r.w[1] = (uint64_t)c;
    c = (c >> 64) + p[2] + (uint64_t)(t1 >> 64) + p[4];
    r.w[2] = (uint64_t)c;
    c = (c >> 64) + p[3];
    r.w[3] = (uint64_t)c;
    uint64_t hi = (uint64_t)(c >> 64);
    while (hi > 0) {
        unsigned __int128 f0 = (unsigned __int128)hi * d_NC[0];
        unsigned __int128 f1 = (unsigned __int128)hi * d_NC[1];
        unsigned __int128 cc = (unsigned __int128)r.w[0] + (uint64_t)f0;
        r.w[0] = (uint64_t)cc;
        cc = (cc >> 64) + r.w[1] + (uint64_t)(f0 >> 64) + (uint64_t)f1;
        r.w[1] = (uint64_t)cc;
        cc = (cc >> 64) + r.w[2] + (uint64_t)(f1 >> 64) + hi;
        r.w[2] = (uint64_t)cc;
        cc = (cc >> 64) + r.w[3];
        r.w[3] = (uint64_t)cc;
        hi = (uint64_t)(cc >> 64);
    }
    while (u256_ge(r, d_N)) r = u256_sub_n(r);
    return r;
}

// Full 256x256 -> 512 -> mod n (using 2^256 == NC mod n)
__device__ __forceinline__ u256 u256_mul_mod(const u256 &a, const u256 &b) {
    uint64_t p[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 4; ++j) {
            unsigned __int128 cur = (unsigned __int128)a.w[i] * b.w[j] + p[i + j] + carry;
            p[i + j] = (uint64_t)cur;
            carry = cur >> 64;
        }
        p[i + 4] = (uint64_t)carry;
    }
    // Fold upper 4 limbs (p[4..7]) * NC (129 bits: d_NC[0], d_NC[1], 1) into lower 4 limbs
    uint64_t s[7] = {p[0], p[1], p[2], p[3], 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        uint64_t hi = p[4 + i];
        unsigned __int128 f0 = (unsigned __int128)hi * d_NC[0];
        unsigned __int128 f1 = (unsigned __int128)hi * d_NC[1];
        unsigned __int128 c = (unsigned __int128)s[i] + (uint64_t)f0;
        s[i] = (uint64_t)c;
        c = (c >> 64) + s[i + 1] + (uint64_t)(f0 >> 64) + (uint64_t)f1;
        s[i + 1] = (uint64_t)c;
        c = (c >> 64) + s[i + 2] + (uint64_t)(f1 >> 64) + hi;
        s[i + 2] = (uint64_t)c;
        int k = i + 3;
        c >>= 64;
        while (c && k < 7) {
            c += s[k];
            s[k] = (uint64_t)c;
            c >>= 64;
            ++k;
        }
    }
    // Second pass: fold s[4], s[5], s[6]
    for (int i = 0; i < 3; ++i) {
        uint64_t hi = s[4 + i];
        if (!hi) continue;
        s[4 + i] = 0;
        unsigned __int128 f0 = (unsigned __int128)hi * d_NC[0];
        unsigned __int128 f1 = (unsigned __int128)hi * d_NC[1];
        unsigned __int128 c = (unsigned __int128)s[i] + (uint64_t)f0;
        s[i] = (uint64_t)c;
        c = (c >> 64) + s[i + 1] + (uint64_t)(f0 >> 64) + (uint64_t)f1;
        s[i + 1] = (uint64_t)c;
        c = (c >> 64) + s[i + 2] + (uint64_t)(f1 >> 64) + hi;
        s[i + 2] = (uint64_t)c;
        int k = i + 3;
        c >>= 64;
        while (c && k < 7) {
            c += s[k];
            s[k] = (uint64_t)c;
            c >>= 64;
            ++k;
        }
    }
    u256 r = {{s[0], s[1], s[2], s[3]}};
    uint64_t rem = s[4];
    while (rem > 0) {
        unsigned __int128 f0 = (unsigned __int128)rem * d_NC[0];
        unsigned __int128 f1 = (unsigned __int128)rem * d_NC[1];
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
    while (u256_ge(r, d_N)) r = u256_sub_n(r);
    return r;
}

// Kernel: given batch of candidate tail integer vectors x_tail (M_cand x ns),
// Babai-lift each through [0, kappa), compute d_cand = (y_babai_d + sum x_j * c_j) mod n,
// and test the 256-bit ZK ECDSA predicate!
__global__ void babai_lift_and_predicate_kernel(
    const int16_t *__restrict__ x_tail_batch,
    int M_cand,
    int D,
    int kappa,
    int ns,
    const double *__restrict__ L_mat,      // D x D lower-triangular
    const double *__restrict__ res_gs,     // D
    const u256 *__restrict__ c_vec,        // D
    u256 y_babai_d,
    const u256 *__restrict__ t_check,      // n_check
    const u256 *__restrict__ u_check,      // n_check
    int n_check,
    u256 B_bound,
    int *__restrict__ found_flag,
    u256 *__restrict__ found_key
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M_cand || *found_flag) return;

    const int16_t *xt = x_tail_batch + (size_t)tid * ns;

    // 1. Compute target for head [0, kappa):
    // We want sum_{j=0}^{kappa-1} x_j * L_mat[j, col] ~= res_gs[col] - sum_{j=kappa}^{D-1} x_j * L_mat[j, col]
    // for col = 0..kappa-1.
    // Max kappa <= 128 -> keep head_rhs[128] in local registers/memory.
    double rhs[128];
    for (int col = 0; col < kappa; ++col) {
        double acc = res_gs[col];
        for (int j = 0; j < ns; ++j) {
            int16_t xv = xt[j];
            if (xv != 0) {
                acc -= (double)xv * L_mat[(size_t)(kappa + j) * D + col];
            }
        }
        rhs[col] = acc;
    }

    // 2. Babai Nearest Plane from j = kappa-1 down to 0
    u256 d_cand = y_babai_d;
    for (int j = 0; j < ns; ++j) {
        int16_t xv = xt[j];
        if (xv != 0) {
            d_cand = u256_add_mod(d_cand, u256_mul_i64_mod(c_vec[kappa + j], (int64_t)xv));
        }
    }
    for (int j = kappa - 1; j >= 0; --j) {
        double diag = L_mat[(size_t)j * D + j];
        int64_t xj = (int64_t)llround(rhs[j] / diag);
        if (xj != 0) {
            d_cand = u256_add_mod(d_cand, u256_mul_i64_mod(c_vec[j], xj));
            for (int col = 0; col < j; ++col) {
                rhs[col] -= (double)xj * L_mat[(size_t)j * D + col];
            }
        }
    }

    // 3. Exact Zero-Knowledge ECDSA predicate check: ((u_i + t_i * d_cand) mod n) < B_bound
    for (int i = 0; i < n_check; ++i) {
        u256 k_i = u256_add_mod(u_check[i], u256_mul_mod(t_check[i], d_cand));
        if (!u256_lt(k_i, B_bound)) return;
    }

    if (atomicCAS(found_flag, 0, 1) == 0) {
        *found_key = d_cand;
    }
}

// Kernel: scan GEMM dot-product matrix Dot (B_rows x N_db) to extract all pairs (r_idx, u_idx)
// with ||r - sgn*u||^2 = r_norm2[r] + u_norm2[u] - 2*|dot| <= thresh2
struct HitPair {
    int32_t r_idx;
    int32_t u_idx; // encoded as (u_idx + 1) * (+1 if dot > 0 else -1)
    float dist2;
};

__global__ void extract_hits_kernel(
    const float *__restrict__ dot_mat,   // B_rows x N_db (row-major: row r, col u)
    const float *__restrict__ r_norm2,   // B_rows
    const float *__restrict__ u_norm2,   // N_db
    int B_rows,
    int N_db,
    float thresh2,
    HitPair *__restrict__ out_hits,
    int *__restrict__ out_count,
    int max_hits
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B_rows * N_db;
    if (idx >= total) return;
    int r = (int)(idx / N_db);
    int u = (int)(idx % N_db);
    float d = dot_mat[idx];
    float ad = fabsf(d);
    float dist2 = r_norm2[r] + u_norm2[u] - 2.0f * ad;
    if (dist2 <= thresh2) {
        int pos = atomicAdd(out_count, 1);
        if (pos < max_hits) {
            out_hits[pos].r_idx = r;
            out_hits[pos].u_idx = (d >= 0.0f) ? (u + 1) : -(u + 1);
            out_hits[pos].dist2 = dist2;
        }
    }
}

// Kernel: compute tail GS vectors U_f (N_db x ns) and u_norm2 (N_db) from X_tail and L_tail
__global__ void build_u_gs_kernel(
    const int16_t *__restrict__ X_tail,
    const float *__restrict__ L_tail, // ns x ns lower triangular
    int N_db,
    int ns,
    float *__restrict__ U_f,
    float *__restrict__ u_norm2
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N_db) return;
    const int16_t *xt = X_tail + (size_t)tid * ns;
    float *out = U_f + (size_t)tid * ns;
    float n2 = 0.0f;
    for (int col = 0; col < ns; ++col) {
        float acc = 0.0f;
        for (int j = col; j < ns; ++j) {
            int16_t xv = xt[j];
            if (xv != 0) acc += (float)xv * L_tail[j * ns + col];
        }
        out[col] = acc;
        n2 += acc * acc;
    }
    u_norm2[tid] = n2;
}

static uint64_t hash_x_tail(const int16_t *x, int ns) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < ns; ++i) {
        h ^= (uint64_t)(uint16_t)x[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <cvp_sieve_dump.bin> [beam_width=16384] [rounds=3] [thresh_ratio=1.18]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int beam_width = (argc >= 3) ? atoi(argv[2]) : 16384;
    int max_rounds = (argc >= 4) ? atoi(argv[3]) : 3;
    float thresh_ratio = (argc >= 5) ? (float)atof(argv[4]) : 1.18f;

    auto t_start = std::chrono::high_resolution_clock::now();

    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen"); return 1; }

    int32_t D, kappa, ns, db_n, n_check;
    if (fread(&D, 4, 1, f) != 1 || fread(&kappa, 4, 1, f) != 1 ||
        fread(&ns, 4, 1, f) != 1 || fread(&db_n, 4, 1, f) != 1 ||
        fread(&n_check, 4, 1, f) != 1) {
        fprintf(stderr, "Bad header\n"); return 1;
    }

    u256 B_bound, y_babai_d;
    std::vector<u256> c_vec(D), t_check(n_check), u_check(n_check);
    std::vector<double> L_mat((size_t)D * D), res_gs(D);
    std::vector<int16_t> X_tail((size_t)db_n * ns);

    fread(&B_bound, sizeof(u256), 1, f);
    fread(&y_babai_d, sizeof(u256), 1, f);
    fread(c_vec.data(), sizeof(u256), D, f);
    fread(t_check.data(), sizeof(u256), n_check, f);
    fread(u_check.data(), sizeof(u256), n_check, f);
    fread(L_mat.data(), sizeof(double), (size_t)D * D, f);
    fread(res_gs.data(), sizeof(double), D, f);
    fread(X_tail.data(), sizeof(int16_t), (size_t)db_n * ns, f);
    fclose(f);

    printf("=== GPU TENSOR-CORE BEAM-SIEVE-CVP + ZK PREDICATE SOLVER ===\n");
    printf("  D=%d, kappa=%d, ns=%d, db_n=%d | beam=%d, rounds=%d, thresh=%.3f*GH\n",
           D, kappa, ns, db_n, beam_width, max_rounds, thresh_ratio);

    // Extract L_tail (ns x ns float32)
    std::vector<float> L_tail(ns * ns, 0.0f);
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j <= i; ++j)
            L_tail[i * ns + j] = (float)L_mat[(size_t)(kappa + i) * D + (kappa + j)];

    // Upload static arrays to GPU
    int16_t *d_X_tail = nullptr;
    float *d_L_tail = nullptr, *d_U_f = nullptr, *d_u_norm2 = nullptr;
    double *d_L_mat = nullptr, *d_res_gs = nullptr;
    u256 *d_c_vec = nullptr, *d_t_check = nullptr, *d_u_check = nullptr, *d_found_key = nullptr;
    int *d_found_flag = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X_tail, (size_t)db_n * ns * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&d_L_tail, (size_t)ns * ns * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_U_f, (size_t)db_n * ns * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u_norm2, (size_t)db_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_L_mat, (size_t)D * D * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_res_gs, (size_t)D * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_c_vec, (size_t)D * sizeof(u256)));
    CUDA_CHECK(cudaMalloc(&d_t_check, (size_t)n_check * sizeof(u256)));
    CUDA_CHECK(cudaMalloc(&d_u_check, (size_t)n_check * sizeof(u256)));
    CUDA_CHECK(cudaMalloc(&d_found_flag, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_found_key, sizeof(u256)));

    CUDA_CHECK(cudaMemcpy(d_X_tail, X_tail.data(), (size_t)db_n * ns * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_L_tail, L_tail.data(), (size_t)ns * ns * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_L_mat, L_mat.data(), (size_t)D * D * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_res_gs, res_gs.data(), (size_t)D * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c_vec, c_vec.data(), (size_t)D * sizeof(u256), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_t_check, t_check.data(), (size_t)n_check * sizeof(u256), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_check, u_check.data(), (size_t)n_check * sizeof(u256), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_found_flag, 0, sizeof(int)));

    build_u_gs_kernel<<<(db_n + 255) / 256, 256>>>(d_X_tail, d_L_tail, db_n, ns, d_U_f, d_u_norm2);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> U_f_host((size_t)db_n * ns);
    CUDA_CHECK(cudaMemcpy(U_f_host.data(), d_U_f, (size_t)db_n * ns * sizeof(float), cudaMemcpyDeviceToHost));

    cublasHandle_t cublas;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_TF32_TENSOR_OP_MATH));

    // Initial residual r_0 = res_gs[kappa..D) (corresponds to x_tail = 0)
    struct BeamEntry {
        std::vector<int16_t> x;
        std::vector<float> r; // res_gs_tail - x @ L_tail
        float dist2;
    };

    BeamEntry init;
    init.x.assign(ns, 0);
    init.r.resize(ns);
    init.dist2 = 0.0f;
    for (int i = 0; i < ns; ++i) {
        init.r[i] = (float)res_gs[kappa + i];
        init.dist2 += init.r[i] * init.r[i];
    }
    printf("  Initial Babai residual ||r_0|| / GH = %.4f\n", sqrtf(init.dist2));

    // GPU buffers for batched GEMM: chunk_rows x db_n
    // Keep dot_mat <= 128 MB => chunk_rows = max(1, (32*1024*1024) / db_n)
    int chunk_rows = std::max(1, std::min(512, (int)((32ULL * 1024 * 1024) / (size_t)db_n)));
    int max_hits = 2 * 1024 * 1024;
    float *d_R_chunk = nullptr, *d_r_norm2 = nullptr, *d_dot = nullptr;
    HitPair *d_hits = nullptr;
    int *d_hit_count = nullptr;
    int16_t *d_cand_x = nullptr;

    CUDA_CHECK(cudaMalloc(&d_R_chunk, (size_t)chunk_rows * ns * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_r_norm2, (size_t)chunk_rows * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dot, (size_t)chunk_rows * db_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hits, (size_t)max_hits * sizeof(HitPair)));
    CUDA_CHECK(cudaMalloc(&d_hit_count, sizeof(int)));
    int max_pred_batch = 65536;
    CUDA_CHECK(cudaMalloc(&d_cand_x, (size_t)max_pred_batch * ns * sizeof(int16_t)));

    std::vector<BeamEntry> beam;
    beam.push_back(init);
    std::unordered_set<uint64_t> seen;
    seen.insert(hash_x_tail(init.x.data(), ns));

    // Check initial x=0
    CUDA_CHECK(cudaMemcpy(d_cand_x, init.x.data(), ns * sizeof(int16_t), cudaMemcpyHostToDevice));
    babai_lift_and_predicate_kernel<<<1, 32>>>(
        d_cand_x, 1, D, kappa, ns, d_L_mat, d_res_gs, d_c_vec, y_babai_d,
        d_t_check, d_u_check, n_check, B_bound, d_found_flag, d_found_key);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_R_chunk((size_t)chunk_rows * ns);
    std::vector<float> h_r_norm2(chunk_rows);
    std::vector<HitPair> h_hits;
    std::vector<int16_t> pred_buf;
    pred_buf.reserve((size_t)max_pred_batch * ns);

    uint64_t total_checked = 1;
    int found_flag = 0;
    CUDA_CHECK(cudaMemcpy(&found_flag, d_found_flag, sizeof(int), cudaMemcpyDeviceToHost));

    for (int round = 1; round <= max_rounds && !found_flag; ++round) {
        auto tr0 = std::chrono::high_resolution_clock::now();
        // Adaptive threshold: always allow progress from current best beam residual down to thresh_ratio
        float cur_best = sqrtf(beam[0].dist2);
        float r_thresh = (cur_best > thresh_ratio) ? std::max(thresh_ratio, cur_best * 1.02f) : thresh_ratio;
        float thresh2 = r_thresh * r_thresh;

        std::vector<BeamEntry> next_beam;
        next_beam.reserve(beam_width * 2);

        int n_beam = (int)beam.size();
        for (int off = 0; off < n_beam && !found_flag; off += chunk_rows) {
            int cur_rows = std::min(chunk_rows, n_beam - off);
            for (int r = 0; r < cur_rows; ++r) {
                memcpy(&h_R_chunk[(size_t)r * ns], beam[off + r].r.data(), ns * sizeof(float));
                h_r_norm2[r] = beam[off + r].dist2;
            }
            CUDA_CHECK(cudaMemcpy(d_R_chunk, h_R_chunk.data(), (size_t)cur_rows * ns * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_r_norm2, h_r_norm2.data(), (size_t)cur_rows * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_hit_count, 0, sizeof(int)));

            // cuBLAS column-major: Dot^T (db_n x cur_rows) = U_f^T (db_n x ns) * R_chunk (ns x cur_rows)
            // Since U_f is row-major (db_n x ns) => column-major (ns x db_n), op(A) = T gives (db_n x ns)
            // R_chunk is row-major (cur_rows x ns) => column-major (ns x cur_rows), op(B) = N gives (ns x cur_rows)
            // Result C is column-major (db_n x cur_rows) == row-major (cur_rows x db_n)!
            float alpha = 1.0f, beta = 0.0f;
            CUBLAS_CHECK(cublasSgemm(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                db_n, cur_rows, ns,
                &alpha,
                d_U_f, ns,
                d_R_chunk, ns,
                &beta,
                d_dot, db_n
            ));

            size_t total_pairs = (size_t)cur_rows * db_n;
            extract_hits_kernel<<<(total_pairs + 255) / 256, 256>>>(
                d_dot, d_r_norm2, d_u_norm2, cur_rows, db_n, thresh2,
                d_hits, d_hit_count, max_hits
            );
            int h_cnt = 0;
            CUDA_CHECK(cudaMemcpy(&h_cnt, d_hit_count, sizeof(int), cudaMemcpyDeviceToHost));
            int n_copy = std::min(h_cnt, max_hits);
            if (n_copy == 0) continue;

            h_hits.resize(n_copy);
            CUDA_CHECK(cudaMemcpy(h_hits.data(), d_hits, (size_t)n_copy * sizeof(HitPair), cudaMemcpyDeviceToHost));

            // Sort hits by dist2 ascending so we prioritize shortest residuals!
            std::sort(h_hits.begin(), h_hits.end(), [](const HitPair &a, const HitPair &b) {
                return a.dist2 < b.dist2;
            });

            pred_buf.clear();
            int n_pred = 0;
            for (int i = 0; i < n_copy; ++i) {
                int r_local = h_hits[i].r_idx;
                int u_enc = h_hits[i].u_idx;
                int sgn = (u_enc > 0) ? 1 : -1;
                int u_idx = abs(u_enc) - 1;

                // New x = beam[off + r_local].x + sgn * X_tail[u_idx]
                // (Wait: r = res_gs - x @ L_tail, so r - sgn*u = res_gs - (x + sgn*u_x) @ L_tail!)
                const auto &parent = beam[off + r_local];
                const int16_t *ux = &X_tail[(size_t)u_idx * ns];
                int16_t cand_x[128];
                for (int j = 0; j < ns; ++j) cand_x[j] = (int16_t)(parent.x[j] + sgn * ux[j]);

                uint64_t h = hash_x_tail(cand_x, ns);
                if (!seen.insert(h).second) continue;

                // Append to GPU predicate batch
                pred_buf.insert(pred_buf.end(), cand_x, cand_x + ns);
                ++n_pred;

                // Keep in next_beam (will trim to beam_width periodically across all chunks)
                if ((int)next_beam.size() < beam_width * 4) {
                    BeamEntry be;
                    be.x.assign(cand_x, cand_x + ns);
                    be.r.resize(ns);
                    const float *uf = &U_f_host[(size_t)u_idx * ns];
                    float d2 = 0.0f;
                    for (int j = 0; j < ns; ++j) {
                        float rv = parent.r[j] - (float)sgn * uf[j];
                        be.r[j] = rv;
                        d2 += rv * rv;
                    }
                    be.dist2 = d2;
                    next_beam.push_back(std::move(be));
                }

                if (n_pred == max_pred_batch) {
                    CUDA_CHECK(cudaMemcpy(d_cand_x, pred_buf.data(), (size_t)n_pred * ns * sizeof(int16_t), cudaMemcpyHostToDevice));
                    babai_lift_and_predicate_kernel<<<(n_pred + 255) / 256, 256>>>(
                        d_cand_x, n_pred, D, kappa, ns, d_L_mat, d_res_gs, d_c_vec, y_babai_d,
                        d_t_check, d_u_check, n_check, B_bound, d_found_flag, d_found_key);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    total_checked += n_pred;
                    CUDA_CHECK(cudaMemcpy(&found_flag, d_found_flag, sizeof(int), cudaMemcpyDeviceToHost));
                    pred_buf.clear();
                    n_pred = 0;
                    if (found_flag) break;
                }
            }
            if (n_pred > 0 && !found_flag) {
                CUDA_CHECK(cudaMemcpy(d_cand_x, pred_buf.data(), (size_t)n_pred * ns * sizeof(int16_t), cudaMemcpyHostToDevice));
                babai_lift_and_predicate_kernel<<<(n_pred + 255) / 256, 256>>>(
                    d_cand_x, n_pred, D, kappa, ns, d_L_mat, d_res_gs, d_c_vec, y_babai_d,
                    d_t_check, d_u_check, n_check, B_bound, d_found_flag, d_found_key);
                CUDA_CHECK(cudaDeviceSynchronize());
                total_checked += n_pred;
                CUDA_CHECK(cudaMemcpy(&found_flag, d_found_flag, sizeof(int), cudaMemcpyDeviceToHost));
            }
            if ((int)next_beam.size() > beam_width * 2) {
                std::nth_element(next_beam.begin(), next_beam.begin() + beam_width, next_beam.end(),
                    [](const BeamEntry &a, const BeamEntry &b) { return a.dist2 < b.dist2; });
                next_beam.resize(beam_width);
            }
        }

        auto tr1 = std::chrono::high_resolution_clock::now();
        double dt = std::chrono::duration<double>(tr1 - tr0).count();

        if (!next_beam.empty()) {
            std::sort(next_beam.begin(), next_beam.end(), [](const BeamEntry &a, const BeamEntry &b) {
                return a.dist2 < b.dist2;
            });
            if ((int)next_beam.size() > beam_width) next_beam.resize(beam_width);
            printf("  [Round %d] %.2fs | pairs=%.2e | new_beam=%zu | best=%.4f*GH, worst=%.4f*GH | total_checked=%llu | SOLVED=%d\n",
                   round, dt, (double)n_beam * db_n, next_beam.size(),
                   sqrtf(next_beam.front().dist2), sqrtf(next_beam.back().dist2),
                   (unsigned long long)total_checked, found_flag);
            beam = std::move(next_beam);
        } else {
            printf("  [Round %d] %.2fs | no new hits under thresh=%.3f*GH | total_checked=%llu | SOLVED=%d\n",
                   round, dt, r_thresh, (unsigned long long)total_checked, found_flag);
            break;
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double tot_s = std::chrono::duration<double>(t_end - t_start).count();

    if (found_flag) {
        u256 key;
        CUDA_CHECK(cudaMemcpy(&key, d_found_key, sizeof(u256), cudaMemcpyDeviceToHost));
        printf("\n=== SOLVED BY GPU BEAM-SIEVE-CVP + ZK PREDICATE in %.2fs! (checked=%llu) ===\n",
               tot_s, (unsigned long long)total_checked);
        printf("  RECOVERED KEY = 0x%016llx%016llx%016llx%016llx\n",
               (unsigned long long)key.w[3], (unsigned long long)key.w[2],
               (unsigned long long)key.w[1], (unsigned long long)key.w[0]);
    } else {
        printf("\n=== Finished %d rounds in %.2fs without finding key (checked=%llu) ===\n",
               max_rounds, tot_s, (unsigned long long)total_checked);
    }

    cublasDestroy(cublas);
    return found_flag ? 0 : 2;
}
