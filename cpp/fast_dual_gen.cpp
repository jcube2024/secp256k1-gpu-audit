// ============================================================================
// fast_dual_gen.cpp
// Native C++17 + POSIX Multi-Process (fork + lock-free mmap work queue) +
// libfplll Multi-Probe Dual-Lattice Pair Generator for GPU cuFFT Spectral X-Ray.
//
// Uses copy-on-write fork() workers instead of OpenMP threads because libfplll
// 5.4.x uses non-thread-safe internal buffers in BKZ enumeration.
// Eliminates all Python/fpylll/pickle overhead while keeping 100% process
// isolation and dynamic 16-core load balancing across all probes & subsets!
//
// Input spec file format (one or more PROBE blocks):
//   PROBE <tag> <n_sigs> <m> <w_bits> <bkz_beta> <max_loops> <n_subsets> <seed> <out_bin>
//   <t_hex_0> <u_hex_0>
//   ...
//   <t_hex_{n-1}> <u_hex_{n-1}>
//
// Output stdout lines:
//   DONE <tag> <n_pairs> <elapsed_ms>
// ============================================================================

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <gmpxx.h>
#include <fplll/fplll.h>

struct DualPair {
    int64_t T;
    double phi;
    float weight;
    float a_sq;
};

struct ProbeSpec {
    std::string tag;
    int n_sigs;
    int m;
    int w_bits;
    int bkz_beta;
    int max_loops;
    int n_subsets;
    uint64_t seed;
    std::string out_bin;
    std::vector<std::string> t_hex;
    std::vector<std::string> u_hex;
};

struct TaskItem {
    int probe_idx;
    int sub_idx;
};

static const char *SECP_N_HEX = "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141";

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <spec_file> [n_workers]\n", argv[0]);
        return 1;
    }
    const char *spec_path = argv[1];
    long n_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    int n_workers = (n_cpus > 0) ? (int)n_cpus : 4;
    if (argc >= 3) {
        int nw = atoi(argv[2]);
        if (nw > 0) n_workers = nw;
    }

    auto t_start = std::chrono::steady_clock::now();

    std::ifstream fin(spec_path);
    if (!fin.is_open()) {
        fprintf(stderr, "ERROR: cannot open spec file %s\n", spec_path);
        return 1;
    }

    std::vector<ProbeSpec> probes;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string kw;
        iss >> kw;
        if (kw != "PROBE") continue;

        ProbeSpec p;
        iss >> p.tag >> p.n_sigs >> p.m >> p.w_bits >> p.bkz_beta >> p.max_loops
            >> p.n_subsets >> p.seed >> p.out_bin;
        p.t_hex.reserve(p.n_sigs);
        p.u_hex.reserve(p.n_sigs);
        for (int i = 0; i < p.n_sigs; i++) {
            std::string th, uh;
            if (!(fin >> th >> uh)) {
                fprintf(stderr, "ERROR: truncated data for probe %s at row %d\n", p.tag.c_str(), i);
                return 1;
            }
            p.t_hex.push_back(std::move(th));
            p.u_hex.push_back(std::move(uh));
        }
        probes.push_back(std::move(p));
    }
    fin.close();

    int n_probes = (int)probes.size();
    std::vector<std::vector<mpz_class>> t_mpz(n_probes), u_mpz(n_probes);
    std::vector<int> out_fds(n_probes, -1);
    for (int pi = 0; pi < n_probes; pi++) {
        int n = probes[pi].n_sigs;
        t_mpz[pi].resize(n);
        u_mpz[pi].resize(n);
        for (int i = 0; i < n; i++) {
            t_mpz[pi][i].set_str(probes[pi].t_hex[i], 16);
            u_mpz[pi][i].set_str(probes[pi].u_hex[i], 16);
        }
        out_fds[pi] = open(probes[pi].out_bin.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_APPEND, 0644);
        if (out_fds[pi] < 0) {
            fprintf(stderr, "ERROR: cannot create %s\n", probes[pi].out_bin.c_str());
            return 1;
        }
    }

    mpz_class N_ORDER;
    N_ORDER.set_str(SECP_N_HEX, 16);
    const double inv_N = 1.0 / N_ORDER.get_d();
    const int64_t T_LIMIT = (1LL << 20);

    // Load fplll GNR pruning strategies ONCE in parent (5-10x faster BKZ-28..40!)
    std::vector<fplll::Strategy> gnr_strategies;
    const char *strat_candidates[] = {
        "/usr/share/libfplll8/strategies/default.json",
        "/usr/share/fplll/strategies/default.json",
        "/usr/local/share/fplll/strategies/default.json",
    };
    for (const char *sp : strat_candidates) {
        if (access(sp, R_OK) == 0) {
            try {
                gnr_strategies = fplll::load_strategies_json(sp);
                if (!gnr_strategies.empty()) break;
            } catch (...) {}
        }
    }

    std::vector<TaskItem> tasks;
    for (int pi = 0; pi < n_probes; pi++) {
        for (int s = 0; s < probes[pi].n_subsets; s++) {
            tasks.push_back({pi, s});
        }
    }
    int n_tasks = (int)tasks.size();
    if (n_workers > n_tasks) n_workers = n_tasks;
    if (n_workers < 1) n_workers = 1;

    // Shared lock-free atomic task counter across forked workers
    void *shm = mmap(nullptr, sizeof(std::atomic<int>), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shm == MAP_FAILED) {
        fprintf(stderr, "ERROR: mmap failed\n");
        return 1;
    }
    auto *next_task = new (shm) std::atomic<int>(0);

    std::vector<pid_t> pids;
    pids.reserve(n_workers);

    for (int w = 0; w < n_workers; w++) {
        pid_t pid = fork();
        if (pid < 0) {
            fprintf(stderr, "ERROR: fork failed\n");
            return 1;
        }
        if (pid == 0) {
            // Child worker process: dynamically pull tasks until exhausted
            std::vector<std::vector<DualPair>> local_bufs(n_probes);
            mpz_class U_acc;

            while (true) {
                int ti = next_task->fetch_add(1, std::memory_order_relaxed);
                if (ti >= n_tasks) break;

                const int pi = tasks[ti].probe_idx;
                const int si_sub = tasks[ti].sub_idx;
                const ProbeSpec &pr = probes[pi];
                const int n = pr.n_sigs;
                const int m = pr.m;
                if (m <= 0 || m > n) continue;

                const int dim = m + 2;
                const int64_t W = (1LL << pr.w_bits);
                const int64_t W_sum = W * 32LL;
                const int64_t max_asq = (pr.bkz_beta >= 16) ? 1600 : 2500;

                std::mt19937_64 rng(pr.seed + (uint64_t)si_sub * 0x9E3779B97F4A7C15ULL);
                std::vector<int> idx(n);
                std::iota(idx.begin(), idx.end(), 0);
                for (int i = 0; i < m; i++) {
                    std::uniform_int_distribution<int> dist(i, n - 1);
                    int j = dist(rng);
                    std::swap(idx[i], idx[j]);
                }

                fplll::ZZ_mat<mpz_t> M(dim, dim);
                mpz_set(M(0, 0).get_data(), N_ORDER.get_mpz_t());
                for (int i = 0; i < m; i++) {
                    int row_i = idx[i];
                    mpz_set(M(i + 1, 0).get_data(), t_mpz[pi][row_i].get_mpz_t());
                    M(i + 1, i + 1) = W;
                    M(i + 1, m + 1) = W_sum;
                }
                M(m + 1, m + 1) = W_sum * 1000LL;

                fplll::lll_reduction(M, fplll::LLL_DEF_DELTA, fplll::LLL_DEF_ETA,
                                     fplll::LM_WRAPPER, fplll::FT_DEFAULT, 0, fplll::LLL_DEFAULT);

                if (pr.bkz_beta >= 16) {
                    int loops = (pr.max_loops > 0) ? pr.max_loops : 1;
                    fplll::BKZParam param(
                        pr.bkz_beta,
                        gnr_strategies,
                        fplll::LLL_DEF_DELTA,
                        fplll::BKZ_DEFAULT | fplll::BKZ_MAX_LOOPS | fplll::BKZ_NO_LLL,
                        loops
                    );
                    fplll::bkz_reduction(&M, nullptr, param, fplll::FT_LONG_DOUBLE, 0);
                }

                std::vector<int64_t> a_vec(m);
                auto &out_v = local_bufs[pi];
                for (int r = 0; r < dim; r++) {
                    if (mpz_sgn(M(r, m + 1).get_data()) != 0) continue;
                    if (!mpz_fits_slong_p(M(r, 0).get_data())) continue;
                    int64_t T = mpz_get_si(M(r, 0).get_data());
                    if (T == 0 || std::llabs(T) >= T_LIMIT) continue;

                    int64_t a_sq = 0;
                    bool ok = true;
                    for (int i = 0; i < m; i++) {
                        if (!mpz_fits_slong_p(M(r, i + 1).get_data())) {
                            ok = false;
                            break;
                        }
                        int64_t val = mpz_get_si(M(r, i + 1).get_data()) / W;
                        a_vec[i] = val;
                        a_sq += val * val;
                        if (a_sq > max_asq) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok || a_sq <= 0) continue;

                    U_acc = 0;
                    for (int i = 0; i < m; i++) {
                        if (a_vec[i] == 0) continue;
                        U_acc += a_vec[i] * u_mpz[pi][idx[i]];
                    }
                    mpz_mod(U_acc.get_mpz_t(), U_acc.get_mpz_t(), N_ORDER.get_mpz_t());
                    double phi = U_acc.get_d() * inv_N;
                    float w_mf = (float)std::exp(-0.0030 * (double)a_sq);
                    out_v.push_back({T, phi, w_mf, (float)a_sq});
                }
            }

            // Flush each probe buffer once per worker with flock()
            for (int pi = 0; pi < n_probes; pi++) {
                const auto &v = local_bufs[pi];
                if (!v.empty()) {
                    flock(out_fds[pi], LOCK_EX);
                    const char *ptr = reinterpret_cast<const char *>(v.data());
                    size_t rem = v.size() * sizeof(DualPair);
                    while (rem > 0) {
                        ssize_t wr = write(out_fds[pi], ptr, rem);
                        if (wr <= 0) break;
                        ptr += wr;
                        rem -= (size_t)wr;
                    }
                    flock(out_fds[pi], LOCK_UN);
                }
            }
            _exit(0);
        } else {
            pids.push_back(pid);
        }
    }

    for (pid_t p : pids) {
        int st = 0;
        waitpid(p, &st, 0);
    }

    munmap(shm, sizeof(std::atomic<int>));

    auto t_end = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    for (int pi = 0; pi < n_probes; pi++) {
        struct stat st_buf;
        size_t cnt = 0;
        if (fstat(out_fds[pi], &st_buf) == 0) {
            cnt = (size_t)st_buf.st_size / sizeof(DualPair);
        }
        close(out_fds[pi]);
        printf("DONE %s %zu %.1f\n", probes[pi].tag.c_str(), cnt, ms);
    }
    return 0;
}
