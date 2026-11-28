#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

#include <cuda_runtime.h>

// ============================================================================
// Diversity-Preserving GPU Non-Euclidean Huber / Truncated-L1 Lattice Sieve
// Each GPU thread i scans all j in [0..POOL) for best (v_i +/- v_j) with |tag| <= 1,
// outputs to separate candidate buffer (NEVER collapses pool!), then merges +
// deduplicates to keep top POOL unique vectors!
// ============================================================================

constexpr int MAX_D = 48;

__device__ __forceinline__ float huber_loss_dev(const float* v, int m, float tau, float d_weight) {
    float s = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < m; ++i) {
        float a = fabsf(v[i]);
        s += (a < tau) ? a : (tau + 0.015f * (a - tau));
    }
    s += d_weight * fabsf(v[m]);
    return s;
}

// Each thread i in [0..nCands) tries combining pool[i] with ALL pool[j] (j > i),
// emitting up to K_OUT=4 best distinct improvements per center into out_cands!
constexpr int K_OUT = 4;

__global__ void sieve_emit_kernel(const float* __restrict__ P,
                                  const float* __restrict__ P_loss,
                                  const int8_t* __restrict__ P_tag,
                                  int nPool, int nCenters, int dim, int m,
                                  float tau, float d_weight,
                                  float* __restrict__ out_loss,
                                  int* __restrict__ out_i,
                                  int* __restrict__ out_j,
                                  int8_t* __restrict__ out_sgn) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nCenters) return;

    float vi[MAX_D];
    const float* pi = P + (size_t)i * dim;
    for (int k = 0; k < m + 1; ++k) vi[k] = pi[k];
    float li = P_loss[i];
    int8_t ti = P_tag[i];

    float top_l[K_OUT];
    int top_j[K_OUT];
    int8_t top_s[K_OUT];
    for (int r = 0; r < K_OUT; ++r) { top_l[r] = 1e30f; top_j[r] = -1; top_s[r] = 0; }

    float tmp[MAX_D];
    for (int j = i + 1; j < nPool; ++j) {
        const float* pj = P + (size_t)j * dim;
        float ref = fmaxf(li, P_loss[j]) * 0.9999f;
        int8_t tj = P_tag[j];

        // vi - vj
        if (abs((int)ti - (int)tj) <= 1) {
            for (int k = 0; k < m + 1; ++k) tmp[k] = vi[k] - pj[k];
            float ls = huber_loss_dev(tmp, m, tau, d_weight);
            if (ls > 1e-6f && ls < ref && ls < top_l[K_OUT - 1]) {
                int pos = K_OUT - 1;
                while (pos > 0 && ls < top_l[pos - 1]) {
                    top_l[pos] = top_l[pos - 1]; top_j[pos] = top_j[pos - 1]; top_s[pos] = top_s[pos - 1];
                    pos--;
                }
                top_l[pos] = ls; top_j[pos] = j; top_s[pos] = -1;
            }
        }
        // vi + vj
        if (abs((int)ti + (int)tj) <= 1) {
            for (int k = 0; k < m + 1; ++k) tmp[k] = vi[k] + pj[k];
            float la = huber_loss_dev(tmp, m, tau, d_weight);
            if (la > 1e-6f && la < ref && la < top_l[K_OUT - 1]) {
                int pos = K_OUT - 1;
                while (pos > 0 && la < top_l[pos - 1]) {
                    top_l[pos] = top_l[pos - 1]; top_j[pos] = top_j[pos - 1]; top_s[pos] = top_s[pos - 1];
                    pos--;
                }
                top_l[pos] = la; top_j[pos] = j; top_s[pos] = 1;
            }
        }
    }

    for (int r = 0; r < K_OUT; ++r) {
        size_t idx = (size_t)i * K_OUT + r;
        out_loss[idx] = top_l[r];
        out_i[idx] = i;
        out_j[idx] = top_j[r];
        out_sgn[idx] = top_s[r];
    }
}

struct HostVec {
    float c[MAX_D];
    double d_exact;
    float loss;
    int inliers;
    int8_t tag;
};

static inline int count_inliers_host(const float* v, int m, float tau) {
    int cnt = 0;
    for (int i = 0; i < m; ++i) if (std::fabs(v[i]) <= tau) cnt++;
    return cnt;
}

static inline float huber_loss_host(const float* v, int m, float tau, float d_weight) {
    float s = 0.0f;
    for (int i = 0; i < m; ++i) {
        float a = std::fabs(v[i]);
        s += (a < tau) ? a : (tau + 0.015f * (a - tau));
    }
    s += d_weight * std::fabs(v[m]);
    return s;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        printf("Usage: %s <basis.txt> <tau> <pool_size> <iters>\n", argv[0]);
        return 1;
    }
    const char* path = argv[1];
    float tau = (float)std::atof(argv[2]);
    int POOL = std::atoi(argv[3]);
    int ITERS = std::atoi(argv[4]);

    std::ifstream fin(path);
    int dim = 0, m = 0;
    double d_weight_d = 0.0;
    fin >> dim >> m >> d_weight_d;
    float d_weight = (float)d_weight_d;

    std::vector<HostVec> B(dim);
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            double val; fin >> val;
            B[i].c[j] = (float)val;
            if (j == m) B[i].d_exact = val;
        }
        int64_t t; fin >> t;
        B[i].tag = (int8_t)t;
        B[i].loss = huber_loss_host(B[i].c, m, tau, d_weight);
        B[i].inliers = count_inliers_host(B[i].c, m, tau);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(2026112799ULL);
    std::uniform_int_distribution<int> r_idx(0, dim - 1);

    std::vector<HostVec> pool;
    pool.reserve(POOL * 2);
    for (int i = 0; i < dim; ++i) {
        if (std::abs((int)B[i].tag) <= 1) pool.push_back(B[i]);
    }
    while ((int)pool.size() < POOL) {
        HostVec v{};
        int k = 2 + (rng() % 5);
        int tag_sum = 0;
        for (int t = 0; t < k; ++t) {
            int bi = r_idx(rng);
            int s = (rng() & 1) ? 1 : -1;
            for (int j = 0; j < dim; ++j) v.c[j] += (float)s * B[bi].c[j];
            v.d_exact += (double)s * B[bi].d_exact;
            tag_sum += s * (int)B[bi].tag;
        }
        if (std::abs(tag_sum) > 1) continue;
        v.tag = (int8_t)tag_sum;
        v.loss = huber_loss_host(v.c, m, tau, d_weight);
        v.inliers = count_inliers_host(v.c, m, tau);
        if (v.loss > 1e-6f) pool.push_back(v);
    }
    std::sort(pool.begin(), pool.end(), [](const HostVec& a, const HostVec& b) { return a.loss < b.loss; });

    int nCenters = std::min(POOL, 2048);
    size_t maxOut = (size_t)nCenters * K_OUT;

    float *dP, *dL, *dOutL;
    int8_t *dTag, *dOutS;
    int *dOutI, *dOutJ;
    cudaMalloc(&dP, (size_t)POOL * dim * sizeof(float));
    cudaMalloc(&dL, (size_t)POOL * sizeof(float));
    cudaMalloc(&dTag, (size_t)POOL * sizeof(int8_t));
    cudaMalloc(&dOutL, maxOut * sizeof(float));
    cudaMalloc(&dOutI, maxOut * sizeof(int));
    cudaMalloc(&dOutJ, maxOut * sizeof(int));
    cudaMalloc(&dOutS, maxOut * sizeof(int8_t));

    std::vector<float> hP((size_t)POOL * dim), hL(POOL), hOutL(maxOut);
    std::vector<int8_t> hTag(POOL), hOutS(maxOut);
    std::vector<int> hOutI(maxOut), hOutJ(maxOut);

    int blks = (nCenters + 127) / 128;
    for (int it = 1; it <= ITERS; ++it) {
        int curN = (int)pool.size();
        for (int i = 0; i < curN; ++i) {
            std::memcpy(&hP[(size_t)i * dim], pool[i].c, dim * sizeof(float));
            hL[i] = pool[i].loss;
            hTag[i] = pool[i].tag;
        }
        cudaMemcpy(dP, hP.data(), (size_t)curN * dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dL, hL.data(), (size_t)curN * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dTag, hTag.data(), (size_t)curN * sizeof(int8_t), cudaMemcpyHostToDevice);

        int nc = std::min(curN, nCenters);
        sieve_emit_kernel<<<blks, 128>>>(dP, dL, dTag, curN, nc, dim, m, tau, d_weight, dOutL, dOutI, dOutJ, dOutS);

        size_t outN = (size_t)nc * K_OUT;
        cudaMemcpy(hOutL.data(), dOutL, outN * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(hOutI.data(), dOutI, outN * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hOutJ.data(), dOutJ, outN * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hOutS.data(), dOutS, outN * sizeof(int8_t), cudaMemcpyDeviceToHost);

        int added = 0;
        std::vector<HostVec> merged = pool;
        merged.reserve(pool.size() + outN);
        for (size_t r = 0; r < outN; ++r) {
            int j = hOutJ[r];
            if (j < 0) continue;
            int i = hOutI[r];
            int s = (int)hOutS[r];
            HostVec nv{};
            for (int k = 0; k < dim; ++k) nv.c[k] = pool[i].c[k] + (float)s * pool[j].c[k];
            nv.d_exact = pool[i].d_exact + (double)s * pool[j].d_exact;
            nv.tag = (int8_t)((int)pool[i].tag + s * (int)pool[j].tag);
            nv.loss = hOutL[r];
            nv.inliers = count_inliers_host(nv.c, m, tau);
            merged.push_back(nv);
            added++;
        }

        // Keep separate quotas: top 70% tag==0 + top 30% |tag|==1, deduplicated!
        std::sort(merged.begin(), merged.end(), [](const HostVec& a, const HostVec& b) { return a.loss < b.loss; });
        std::vector<HostVec> next0, next1;
        int lim0 = (POOL * 7) / 10, lim1 = POOL - lim0;
        next0.reserve(lim0); next1.reserve(lim1);

        auto is_dup = [&](const std::vector<HostVec>& vec, const HostVec& v) {
            for (int k = std::max(0, (int)vec.size() - 10); k < (int)vec.size(); ++k) {
                if (std::fabs(v.loss - vec[k].loss) < 1e-6f &&
                    std::fabs(std::fabs(v.c[0]) - std::fabs(vec[k].c[0])) < 1e-5f &&
                    std::fabs(std::fabs(v.d_exact) - std::fabs(vec[k].d_exact)) < 0.5)
                    return true;
            }
            return false;
        };
        for (const auto& v : merged) {
            if (v.tag == 0) {
                if ((int)next0.size() < lim0 && !is_dup(next0, v)) next0.push_back(v);
            } else if (std::abs((int)v.tag) == 1) {
                if ((int)next1.size() < lim1 && !is_dup(next1, v)) next1.push_back(v);
            }
            if ((int)next0.size() >= lim0 && (int)next1.size() >= lim1) break;
        }
        pool.clear();
        pool.insert(pool.end(), next1.begin(), next1.end()); // embedding vectors first!
        pool.insert(pool.end(), next0.begin(), next0.end());
        std::sort(pool.begin(), pool.end(), [](const HostVec& a, const HostVec& b) { return a.loss < b.loss; });

        float best_emb = next1.empty() ? 999.0f : next1[0].loss;
        if (it == 1 || it == ITERS || it % 5 == 0 || added == 0) {
            printf("  [GPU-Huber it=%2d/%d] added=%4d | emb=%4zu | best_emb_loss=%.4f | %.3fs\n",
                   it, ITERS, added, next1.size(), best_emb,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            fflush(stdout);
        }
        if (added == 0) break;
    }

    // Zero-Knowledge Inlier-Count Predicate: sort all embedding vectors by (inliers DESC, loss ASC)!
    std::vector<HostVec> emb_all;
    for (const auto& v : pool) if (std::abs((int)v.tag) == 1) emb_all.push_back(v);
    std::sort(emb_all.begin(), emb_all.end(), [](const HostVec& a, const HostVec& b) {
        if (a.inliers != b.inliers) return a.inliers > b.inliers;
        return a.loss < b.loss;
    });
    int printed = 0;
    for (const auto& v : emb_all) {
        double dc = (v.tag == 1) ? v.d_exact : -v.d_exact;
        printf("CAND %.0f %.6f %d/%d\n", dc, v.loss, v.inliers, m);
        if (++printed >= 15) break;
    }

    cudaFree(dP); cudaFree(dL); cudaFree(dTag);
    cudaFree(dOutL); cudaFree(dOutI); cudaFree(dOutJ); cudaFree(dOutS);
    return 0;
}
