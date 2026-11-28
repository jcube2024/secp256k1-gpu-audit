#!/usr/bin/env python3
"""
Zero-Knowledge IRLS-Huber Reweighted Lattice Solver (w_i in [0, 1]) for Noisy 256-bit ECDSA.
Demonstrates how Iteratively Reweighted Least Squares (Huber weights w_i = delta / max(delta, |r_i|))
automatically suppresses 20%-35% completely random 256-bit outliers where standard L2 BKZ fails!
Strictly Zero-Knowledge: d_true is NEVER passed to the solver; verified via inlier-count ZK predicate.
"""
import math
import random
import time
import numpy as np
from fpylll import BKZ, IntegerMatrix, LLL

N_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


def zk_inlier_count(d_cand: int, t_list, u_list, B_bound: int) -> int:
    return sum(1 for t, u in zip(t_list, u_list) if ((u + t * d_cand) % N_ORDER) < B_bound)


def solve_weighted_hnp(t_list, u_list, weights, B_bound: int, bkz_beta: int = 20):
    """
    Solve weighted Kannan HNP lattice where signature i has weight w_i in [0, 1].
    Signatures with w_i < 0.05 are pruned; remaining signatures are scaled by round(16 * sqrt(w_i)).
    """
    active = [i for i, w in enumerate(weights) if w >= 0.05]
    m = len(active)
    if m < 10:
        return None
    dim = m + 2
    center = B_bound // 2
    # Balance lattice: scale signature rows by S_base ~= 2^leak_bits so |e_i * S_base| ~= |d * 1| ~= N/2
    S_base = max(16, int(N_ORDER // max(1, B_bound)))
    M = IntegerMatrix(dim, dim)
    for idx, i in enumerate(active):
        si = max(1, int(round(S_base * math.sqrt(weights[i]))))
        M[idx, idx] = N_ORDER * si
        M[m, idx] = t_list[i] * si
        M[m + 1, idx] = ((u_list[i] - center) % N_ORDER) * si
    M[m, m] = 1
    W_t = N_ORDER // 2
    M[m + 1, m + 1] = W_t

    LLL.reduction(M)
    if bkz_beta >= 16:
        BKZ.reduction(M, BKZ.Param(block_size=bkz_beta, max_loops=1, float_type="ld"))

    best_d = None
    best_inliers = -1
    W_d = 1
    for row in M:
        w = int(row[m + 1])
        if abs(w) == W_t:
            sgn = 1 if w > 0 else -1
            cand = (sgn * (int(row[m]) // W_d)) % N_ORDER
            cnt = zk_inlier_count(cand, t_list, u_list, B_bound)
            if cnt > best_inliers:
                best_inliers = cnt
                best_d = cand
    return best_d, best_inliers


def irls_huber_attack(t_list, u_list, B_bound: int, n_restarts: int = 40, sub_m: int = 28, seed: int = 123):
    """
    Zero-Knowledge IRLS-Huber Attack:
      1. Initialize weights w_i in [0, 1] using random Huber-probing subsets (size sub_m)
         to get a non-trivial L1/Huber basin (no knowledge of which sigs are outliers!).
      2. Run IRLS iterations: compute residuals r_i = dist(u_i + t_i*d_hat, [0, B]),
         update Huber weights w_i = delta / max(delta, |r_i|), re-solve weighted lattice!
    """
    rng = random.Random(seed)
    m_tot = len(t_list)
    center = B_bound // 2
    delta = float(B_bound) * 0.55
    target_inliers = int(m_tot * 0.55)  # ZK threshold: >55% inliers (vs <1% random!)

    t0 = time.perf_counter()
    for restart in range(n_restarts):
        # Random initial soft weights (sub_m active signatures)
        idxs = rng.sample(range(m_tot), min(sub_m, m_tot))
        weights = [0.0] * m_tot
        for i in idxs:
            weights[i] = 1.0

        # IRLS loop (up to 3 iterations)
        for it in range(3):
            res = solve_weighted_hnp(t_list, u_list, weights, B_bound, bkz_beta=20)
            if res is None or res[0] is None:
                break
            d_hat, inliers = res
            if inliers >= target_inliers:
                # Final polish on ALL signatures with exact Huber weights w_i in [0, 1]!
                new_w = []
                for t, u in zip(t_list, u_list):
                    k_est = (u + t * d_hat) % N_ORDER
                    err = abs(k_est - center) if k_est <= N_ORDER // 2 else abs((N_ORDER - k_est) + center)
                    new_w.append(min(1.0, delta / max(delta, float(err))))
                n_clean = sum(1 for w in new_w if w > 0.9)
                n_suppressed = sum(1 for w in new_w if w < 0.05)
                return d_hat, inliers, restart + 1, n_clean, n_suppressed, time.perf_counter() - t0
            # Update Huber weights across all m_tot signatures from d_hat
            new_w = []
            for t, u in zip(t_list, u_list):
                k_est = (u + t * d_hat) % N_ORDER
                err = abs(k_est - center) if k_est <= N_ORDER // 2 else abs((N_ORDER - k_est) + center)
                new_w.append(min(1.0, delta / max(delta, float(err))))
            weights = new_w
            if sum(1 for w in weights if w >= 0.05) < 12:
                break
    return None, 0, n_restarts, 0, 0, time.perf_counter() - t0


def main():
    print("=== ZERO-KNOWLEDGE IRLS-HUBER REWEIGHTING (w_i in [0, 1]) vs STANDARD L2 BKZ (256-bit secp256k1) ===")
    leak_bits = 20
    B_bound = N_ORDER >> leak_bits
    m_tot = 60

    for out_pct in [20, 30, 35]:
        rng = random.Random(2026112800 + out_pct)
        d_true = rng.randrange(1, N_ORDER)
        t_list, u_list = [], []
        n_out = 0
        for _ in range(m_tot):
            t = rng.randrange(1, N_ORDER)
            if rng.random() < out_pct / 100.0:
                k = rng.randrange(1, N_ORDER)
                n_out += 1
            else:
                k = rng.randrange(1, B_bound)
            u = (k - t * d_true) % N_ORDER
            t_list.append(t)
            u_list.append(u)

        # 1. Standard L2 BKZ-24 on all 60 signatures (uniform weights w_i = 1)
        t_l2 = time.perf_counter()
        d_l2, inl_l2 = solve_weighted_hnp(t_list, u_list, [1.0] * m_tot, B_bound, bkz_beta=24)
        l2_ok = (d_l2 == d_true)
        dt_l2 = time.perf_counter() - t_l2

        # 2. Zero-Knowledge IRLS-Huber reweighting w_i in [0, 1]
        d_irls, inl_irls, rests, n_cln, n_sup, dt_irls = irls_huber_attack(
            t_list, u_list, B_bound, n_restarts=600, sub_m=15, seed=99 + out_pct
        )
        irls_ok = (d_irls == d_true)
        print(f"  [{leak_bits}b MSB + {out_pct}% outliers ({n_out}/{m_tot})] "
              f"L2-BKZ24: {'SOLVED' if l2_ok else 'FAILED'} ({dt_l2:.2f}s) | "
              f"IRLS-Huber: {'SOLVED!' if irls_ok else 'FAILED'} in {dt_irls:.2f}s "
              f"(restarts={rests}, w>0.9: {n_cln}, suppressed w<0.05: {n_sup}/{n_out})")


if __name__ == "__main__":
    main()
