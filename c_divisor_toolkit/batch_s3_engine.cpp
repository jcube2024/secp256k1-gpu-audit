#include <gmp.h>
#include <gmpxx.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using u64 = uint64_t;

static double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static mpz_class parse_mpz(const std::string& s) {
    mpz_class v;
    if (s.rfind("0x", 0) == 0 || s.rfind("0X", 0) == 0) {
        v.set_str(s.substr(2), 16);
    } else {
        v.set_str(s, 10);
    }
    return v;
}

struct ECPoint {
    mpz_class x, y;
    bool inf = true;
};

static ECPoint ec_neg(const ECPoint& pt, const mpz_class& P) {
    if (pt.inf) return pt;
    mpz_class ny = P - pt.y;
    if (ny == P) ny = 0;
    return {pt.x, ny, false};
}

static ECPoint ec_add(const ECPoint& A, const ECPoint& B, const mpz_class& P) {
    if (A.inf) return B;
    if (B.inf) return A;
    if (A.x == B.x) {
        if ((A.y + B.y) % P == 0) return {0, 0, true};
        mpz_class num = (3 * A.x * A.x) % P;
        mpz_class den = (2 * A.y) % P;
        mpz_class inv;
        mpz_invert(inv.get_mpz_t(), den.get_mpz_t(), P.get_mpz_t());
        mpz_class lam = (num * inv) % P;
        mpz_class x3 = (lam * lam - 2 * A.x) % P;
        if (x3 < 0) x3 += P;
        mpz_class y3 = (lam * (A.x - x3) - A.y) % P;
        if (y3 < 0) y3 += P;
        return {x3, y3, false};
    }
    mpz_class dx = (B.x - A.x) % P;
    if (dx < 0) dx += P;
    mpz_class dy = (B.y - A.y) % P;
    if (dy < 0) dy += P;
    mpz_class inv;
    mpz_invert(inv.get_mpz_t(), dx.get_mpz_t(), P.get_mpz_t());
    mpz_class lam = (dy * inv) % P;
    mpz_class x3 = (lam * lam - A.x - B.x) % P;
    if (x3 < 0) x3 += P;
    mpz_class y3 = (lam * (A.x - x3) - A.y) % P;
    if (y3 < 0) y3 += P;
    return {x3, y3, false};
}

static ECPoint ec_mul(mpz_class k, ECPoint base, const mpz_class& P, const mpz_class& N) {
    k %= N;
    if (k < 0) k += N;
    ECPoint res{0, 0, true};
    while (k > 0) {
        if (mpz_tstbit(k.get_mpz_t(), 0)) res = ec_add(res, base, P);
        base = ec_add(base, base, P);
        k >>= 1;
    }
    return res;
}

static inline u64 tag64(const mpz_class& x) {
    // Нижние 64 бита X-координаты для компактной хеш-таблицы без коллизий в памяти
    if (mpz_size(x.get_mpz_t()) == 0) return 0;
    return static_cast<u64>(mpz_get_ui(x.get_mpz_t()));
}

// Выполняет ровно 1 шаг X-only S_3 Виета для батча из K цепочек:
//   x_next[i] = 2 * ((x_curr[i] + xH) * x_curr[i] * xH + 2*b) / (x_curr[i] - xH)^2 - x_prev[i] (mod P)
// Требует 1 батч-инверсию Монтгомери на весь батч.
// Если какая-то цепочка попадает в x_curr[i] == xH (столкновение с ±H), обрабатывает её аккуратно отдельно.
static void s3_batch_step(
    std::vector<mpz_class>& x_prev,
    std::vector<mpz_class>& x_curr,
    const mpz_class& xH,
    const mpz_class& P,
    const mpz_class& b2,
    std::vector<mpz_class>& denoms,
    std::vector<mpz_class>& pref,
    std::vector<mpz_class>& invs,
    std::vector<mpz_class>& x_next,
    mpz_class& tmp1,
    mpz_class& tmp2
) {
    const size_t K = x_curr.size();
    mpz_class acc(1);
    for (size_t i = 0; i < K; ++i) {
        mpz_sub(tmp1.get_mpz_t(), x_curr[i].get_mpz_t(), xH.get_mpz_t());
        mpz_mod(tmp1.get_mpz_t(), tmp1.get_mpz_t(), P.get_mpz_t());
        if (tmp1 == 0) {
            denoms[i] = 0;
            pref[i] = acc;
        } else {
            mpz_mul(tmp2.get_mpz_t(), tmp1.get_mpz_t(), tmp1.get_mpz_t());
            mpz_mod(denoms[i].get_mpz_t(), tmp2.get_mpz_t(), P.get_mpz_t());
            mpz_mul(acc.get_mpz_t(), acc.get_mpz_t(), denoms[i].get_mpz_t());
            mpz_mod(acc.get_mpz_t(), acc.get_mpz_t(), P.get_mpz_t());
            pref[i] = acc;
        }
    }

    mpz_class cur_inv;
    mpz_invert(cur_inv.get_mpz_t(), acc.get_mpz_t(), P.get_mpz_t());
    for (size_t idx = K; idx > 0; --idx) {
        size_t i = idx - 1;
        if (denoms[i] == 0) {
            invs[i] = 0;
        } else if (i == 0) {
            invs[0] = cur_inv;
        } else {
            mpz_mul(invs[i].get_mpz_t(), cur_inv.get_mpz_t(), pref[i - 1].get_mpz_t());
            mpz_mod(invs[i].get_mpz_t(), invs[i].get_mpz_t(), P.get_mpz_t());
            mpz_mul(cur_inv.get_mpz_t(), cur_inv.get_mpz_t(), denoms[i].get_mpz_t());
            mpz_mod(cur_inv.get_mpz_t(), cur_inv.get_mpz_t(), P.get_mpz_t());
        }
    }

    for (size_t i = 0; i < K; ++i) {
        if (invs[i] == 0) {
            x_next[i] = 0; // Вырожденный случай Q == ±H (обрабатывается вызывающим кодом)
            continue;
        }
        // numer = 2 * ((x_curr + xH) * x_curr * xH + 2*b) mod P
        mpz_add(tmp1.get_mpz_t(), x_curr[i].get_mpz_t(), xH.get_mpz_t());
        mpz_mul(tmp2.get_mpz_t(), tmp1.get_mpz_t(), x_curr[i].get_mpz_t());
        mpz_mod(tmp2.get_mpz_t(), tmp2.get_mpz_t(), P.get_mpz_t());
        mpz_mul(tmp1.get_mpz_t(), tmp2.get_mpz_t(), xH.get_mpz_t());
        mpz_add(tmp1.get_mpz_t(), tmp1.get_mpz_t(), b2.get_mpz_t());
        mpz_mul_2exp(tmp1.get_mpz_t(), tmp1.get_mpz_t(), 1);
        mpz_mod(tmp1.get_mpz_t(), tmp1.get_mpz_t(), P.get_mpz_t());

        mpz_mul(tmp2.get_mpz_t(), tmp1.get_mpz_t(), invs[i].get_mpz_t());
        mpz_sub(tmp2.get_mpz_t(), tmp2.get_mpz_t(), x_prev[i].get_mpz_t());
        mpz_mod(x_next[i].get_mpz_t(), tmp2.get_mpz_t(), P.get_mpz_t());
    }
    x_prev.swap(x_curr);
    x_curr.swap(x_next);
}

static int run_bench(const mpz_class& P, const mpz_class& N, const ECPoint& G,
                     int threads, u64 steps, size_t batch) {
    mpz_class b2 = 14 % P;
    ECPoint H = ec_mul(mpz_class(777777), G, P, N);
    double t0 = now_sec();
    std::atomic<u64> total_ops{0};
    std::vector<std::thread> pool;
    for (int tid = 0; tid < threads; ++tid) {
        pool.emplace_back([&, tid]() {
            std::vector<mpz_class> x_prev(batch), x_curr(batch);
            for (size_t i = 0; i < batch; ++i) {
                ECPoint q0 = ec_mul(mpz_class(1000 + tid * 10000 + i * 7), G, P, N);
                ECPoint q1 = ec_add(q0, H, P);
                x_prev[i] = q0.x;
                x_curr[i] = q1.x;
            }
            std::vector<mpz_class> denoms(batch), pref(batch), invs(batch), x_next(batch);
            mpz_class tmp1, tmp2;
            for (u64 s = 0; s < steps; ++s) {
                s3_batch_step(x_prev, x_curr, H.x, P, b2, denoms, pref, invs, x_next, tmp1, tmp2);
            }
            total_ops.fetch_add(steps * batch, std::memory_order_relaxed);
        });
    }
    for (auto& th : pool) th.join();
    double dt = now_sec() - t0;
    u64 tot = total_ops.load();
    std::cout << "BENCH_S3 ops=" << tot << " elapsed=" << dt
              << "s rate=" << (tot / dt) << " steps/sec (threads=" << threads
              << ", batch=" << batch << ")\n";
    return 0;
}

static int run_multi_key_2d(
    const mpz_class& P, const mpz_class& N, const ECPoint& G,
    const mpz_class& curve_b, u64 c1, u64 c2, u64 q_max,
    const std::vector<ECPoint>& targets, int threads, size_t batch
) {
    mpz_class b2 = (2 * curve_b) % P;
    mpz_class D = mpz_class(c1) * mpz_class(c2);
    mpz_class invD, invC2;
    mpz_invert(invD.get_mpz_t(), D.get_mpz_t(), N.get_mpz_t());
    mpz_class mc2(c2);
    mpz_invert(invC2.get_mpz_t(), mc2.get_mpz_t(), N.get_mpz_t());

    // Базовые точки Теоремы 7:
    // Q_D = [D^-1]Q = [q_D]G - r1*H1_tilde + t*H2_plus,
    // где H1_tilde = [c2^-1 * (n-1)/c1]G, H2_plus = [(n+1)/c2]G.
    mpz_class h1_scalar = (((N - 1) / c1) * invC2) % N;
    mpz_class h2_scalar = ((N + 1) / c2) % N;
    ECPoint H1_tilde = ec_mul(h1_scalar, G, P, N);
    ECPoint H1_neg = ec_neg(H1_tilde, P);
    ECPoint H2_plus = ec_mul(h2_scalar, G, P, N);

    // Offline X-only таблица для [q_D]G, 0 <= q_D <= q_max (через S_3 шаг +G)
    double t_off0 = now_sec();
    std::unordered_multimap<u64, u64> table;
    table.reserve(static_cast<size_t>(q_max * 1.2) + 16);
    table.emplace(0, 0); // infinity -> tag 0
    if (q_max >= 1) {
        table.emplace(tag64(G.x), 1);
    }
    if (q_max >= 2) {
        ECPoint G2 = ec_add(G, G, P);
        table.emplace(tag64(G2.x), 2);
        mpz_class xp = G.x, xc = G2.x, tmp1, tmp2, inv_d;
        for (u64 q = 3; q <= q_max; ++q) {
            mpz_sub(tmp1.get_mpz_t(), xc.get_mpz_t(), G.x.get_mpz_t());
            mpz_mod(tmp1.get_mpz_t(), tmp1.get_mpz_t(), P.get_mpz_t());
            if (tmp1 == 0) break;
            mpz_mul(tmp2.get_mpz_t(), tmp1.get_mpz_t(), tmp1.get_mpz_t());
            mpz_mod(tmp2.get_mpz_t(), tmp2.get_mpz_t(), P.get_mpz_t());
            mpz_invert(inv_d.get_mpz_t(), tmp2.get_mpz_t(), P.get_mpz_t());
            mpz_add(tmp1.get_mpz_t(), xc.get_mpz_t(), G.x.get_mpz_t());
            mpz_mul(tmp2.get_mpz_t(), tmp1.get_mpz_t(), xc.get_mpz_t());
            mpz_mod(tmp2.get_mpz_t(), tmp2.get_mpz_t(), P.get_mpz_t());
            mpz_mul(tmp1.get_mpz_t(), tmp2.get_mpz_t(), G.x.get_mpz_t());
            mpz_add(tmp1.get_mpz_t(), tmp1.get_mpz_t(), b2.get_mpz_t());
            mpz_mul_2exp(tmp1.get_mpz_t(), tmp1.get_mpz_t(), 1);
            mpz_mod(tmp1.get_mpz_t(), tmp1.get_mpz_t(), P.get_mpz_t());
            mpz_mul(tmp2.get_mpz_t(), tmp1.get_mpz_t(), inv_d.get_mpz_t());
            mpz_sub(tmp2.get_mpz_t(), tmp2.get_mpz_t(), xp.get_mpz_t());
            mpz_mod(tmp2.get_mpz_t(), tmp2.get_mpz_t(), P.get_mpz_t());
            xp = xc;
            xc = tmp2;
            table.emplace(tag64(xc), q);
        }
    }
    double dt_off = now_sec() - t_off0;
    std::cout << "OFFLINE_TABLE entries=" << table.size() << " q_max=" << q_max
              << " elapsed=" << dt_off << "s\n" << std::flush;

    // Онлайн поиск сразу по всем целям:
    // Q_D + r1*H1_tilde - t*H2_plus = [q_D]G  (так как Q_D = [q_D]G - r1*H1_tilde + t*H2_plus)
    // Для каждого (r1, t) перебираем t по внешнему потоковому индексу и движемся по r1 с шагом +H1_tilde!
    for (size_t tidx = 0; tidx < targets.size(); ++tidx) {
        double ts = now_sec();
        ECPoint Q_D = ec_mul(invD, targets[tidx], P, N);
        ECPoint H2_neg = ec_neg(H2_plus, P);

        std::atomic<u64> next_t{0};
        std::atomic<bool> found{false};
        std::atomic<u64> tot_steps{0};
        mpz_class ans_k(0);
        std::mutex ans_mtx;

        std::vector<std::thread> pool;
        for (int w = 0; w < threads; ++w) {
            pool.emplace_back([&]() {
                std::vector<u64> batch_t;
                batch_t.reserve(batch);
                std::vector<ECPoint> pts0, pts1;
                std::vector<mpz_class> xp, xc, denoms, pref, invs, x_next;
                mpz_class tmp1, tmp2;

                while (!found.load(std::memory_order_acquire)) {
                    batch_t.clear();
                    u64 t_start = next_t.fetch_add(batch, std::memory_order_relaxed);
                    if (t_start >= c2) break;
                    u64 t_end = std::min(c2, t_start + static_cast<u64>(batch));
                    size_t K = static_cast<size_t>(t_end - t_start);
                    for (u64 t = t_start; t < t_end; ++t) batch_t.push_back(t);

                    pts0.resize(K);
                    pts1.resize(K);
                    xp.resize(K);
                    xc.resize(K);

                    // Инициализируем базовую точку t=t_start и быстро сдвигаем на H2_neg для батча
                    ECPoint cur = ec_add(Q_D, ec_mul(mpz_class(t_start), H2_neg, P, N), P);
                    for (size_t i = 0; i < K; ++i) {
                        pts0[i] = cur;
                        pts1[i] = ec_add(cur, H1_tilde, P);
                        xp[i] = pts0[i].inf ? mpz_class(0) : pts0[i].x;
                        xc[i] = pts1[i].inf ? mpz_class(0) : pts1[i].x;
                        if (i + 1 < K) cur = ec_add(cur, H2_neg, P);
                    }

                    auto check_x = [&](u64 r1, u64 t_val, const mpz_class& x_val) {
                        auto range = table.equal_range(tag64(x_val));
                        for (auto it = range.first; it != range.second; ++it) {
                            u64 q_cand = it->second;
                            // Проверка ±q_cand * D + r1 + c1 * t_val (из-за X-only ±y)
                            for (int sign : {1, -1}) {
                                mpz_class k_cand = (sign == 1 ? mpz_class(q_cand) : (N - mpz_class(q_cand))) * D
                                                   + mpz_class(r1) + mpz_class(c1) * mpz_class(t_val);
                                k_cand %= N;
                                if (k_cand < 0) k_cand += N;
                                if (ec_mul(k_cand, G, P, N).x == targets[tidx].x &&
                                    ec_mul(k_cand, G, P, N).y == targets[tidx].y) {
                                    std::lock_guard<std::mutex> lk(ans_mtx);
                                    if (!found.load()) {
                                        ans_k = k_cand;
                                        found.store(true, std::memory_order_release);
                                    }
                                    return true;
                                }
                            }
                        }
                        return false;
                    };

                    // r1 = 0 и r1 = 1
                    for (size_t i = 0; i < K && !found.load(); ++i) {
                        check_x(0, batch_t[i], xp[i]);
                        if (c1 > 1 && !found.load()) check_x(1, batch_t[i], xc[i]);
                    }
                    tot_steps.fetch_add(K * (c1 > 1 ? 2 : 1), std::memory_order_relaxed);

                    if (c1 > 2 && !found.load()) {
                        denoms.resize(K);
                        pref.resize(K);
                        invs.resize(K);
                        x_next.resize(K);
                        for (u64 r1 = 2; r1 < c1 && !found.load(std::memory_order_relaxed); ++r1) {
                            s3_batch_step(xp, xc, H1_tilde.x, P, b2, denoms, pref, invs, x_next, tmp1, tmp2);
                            tot_steps.fetch_add(K, std::memory_order_relaxed);
                            for (size_t i = 0; i < K; ++i) {
                                if (xc[i] == 0) {
                                    // Вырожденный шаг: точное вычисление для редкого индекса i
                                    ECPoint ex = ec_add(pts0[i], ec_mul(mpz_class(r1), H1_tilde, P, N), P);
                                    xc[i] = ex.inf ? mpz_class(0) : ex.x;
                                }
                                if (check_x(r1, batch_t[i], xc[i])) break;
                            }
                        }
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        double dt = now_sec() - ts;
        if (found.load()) {
            std::cout << "FOUND_KEY idx=" << tidx << " k=" << ans_k.get_str()
                      << " steps=" << tot_steps.load() << " elapsed=" << dt << "s\n";
        } else {
            std::cout << "NOT_FOUND idx=" << tidx << " steps=" << tot_steps.load()
                      << " elapsed=" << dt << "s\n";
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    std::string mode = "bench";
    mpz_class P("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F", 16);
    mpz_class N("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141", 16);
    mpz_class Gx("79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798", 16);
    mpz_class Gy("483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8", 16);
    mpz_class curve_b = 7;
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads <= 0) threads = 8;
    u64 steps = 50000;
    size_t batch = 256;
    u64 c1 = 1, c2 = 1, q_max = 0;
    std::string pubkeys_arg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing arg for " << a << "\n"; std::exit(2); }
            return argv[++i];
        };
        if (a == "--mode") mode = need();
        else if (a == "--p") P = parse_mpz(need());
        else if (a == "--n") N = parse_mpz(need());
        else if (a == "--gx") Gx = parse_mpz(need());
        else if (a == "--gy") Gy = parse_mpz(need());
        else if (a == "--b") curve_b = parse_mpz(need());
        else if (a == "--threads") threads = std::stoi(need());
        else if (a == "--steps") steps = std::stoull(need());
        else if (a == "--batch") batch = std::stoull(need());
        else if (a == "--c1") c1 = std::stoull(need());
        else if (a == "--c2") c2 = std::stoull(need());
        else if (a == "--q-max") q_max = std::stoull(need());
        else if (a == "--pubkeys") pubkeys_arg = need();
    }

    ECPoint G{Gx, Gy, false};
    if (mode == "bench") {
        return run_bench(P, N, G, threads, steps, batch);
    }
    if (mode == "multi-key-2d") {
        std::vector<ECPoint> targets;
        std::stringstream ss(pubkeys_arg);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (item.empty()) continue;
            auto comma = item.find(',');
            if (comma == std::string::npos) continue;
            targets.push_back({parse_mpz(item.substr(0, comma)), parse_mpz(item.substr(comma + 1)), false});
        }
        if (q_max == 0) {
            mpz_class D = mpz_class(c1) * mpz_class(c2);
            mpz_class qm = N / D;
            q_max = mpz_get_ui(qm.get_mpz_t());
        }
        return run_multi_key_2d(P, N, G, curve_b, c1, c2, q_max, targets, threads, batch);
    }
    std::cerr << "Unknown mode: " << mode << "\n";
    return 2;
}

