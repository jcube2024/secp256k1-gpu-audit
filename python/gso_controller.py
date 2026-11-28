#!/usr/bin/env python3
"""
GSO-Profile Parameter Controller & Feasibility Predictor for G6K + GPU Beam-Sieve-CVP.
Takes the REAL Gram-Schmidt profile ||b*_i|| (after fast LLL/BKZ-40) and analytically
predicts the optimal (kappa, ns, beam, thresh, VRAM) + solvability BEFORE running
expensive BKZ-100+ tours! Strictly Zero-Knowledge (uses only public basis GSO + leak_bits).
"""
import argparse
import math
import random
import sys
import time
import numpy as np

from fpylll import BKZ, GSO, IntegerMatrix, LLL

N_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


def predict_from_gso(r_norms: np.ndarray, leak_bits: float, S: int, max_vram_gb: float = 3.2):
    """
    Given squared GSO norms r_norms[0..D-1] of a pure HNP lattice (D = m + 1),
    evaluate every feasible tail sieve dimension ns in [44..102] and return the
    optimal (ns, kappa, ratio, n_ball, head_prob, est_vram_gb, thresh, feasible).
    """
    D = len(r_norms)
    B_bound = N_ORDER / (2.0 ** leak_bits)
    sigma = (B_bound * S) / math.sqrt(12.0)
    log2_sigma = math.log2(sigma)
    b_norms = np.sqrt(np.maximum(r_norms, 1.0))
    log2_b = np.log2(b_norms)

    best = None
    candidates = []
    for ns in range(44, min(D - 4, 104), 2):
        kappa = D - ns
        # Exact real tail GH (not idealized GSA!)
        tail_log_det = float(np.sum(log2_b[kappa:]))
        tail_gh_bits = 0.5 * math.log2(ns / (2.0 * math.pi * math.e)) + tail_log_det / ns
        # Expected ||pi_tail(e)|| = sqrt(ns) * sigma
        tail_e_bits = 0.5 * math.log2(ns) + log2_sigma
        ratio = 2.0 ** (tail_e_bits - tail_gh_bits)
        n_ball = ratio ** ns if ratio < 2.5 else float("inf")

        # Exact Head Babai probability on [0, kappa) from real ||b*_j||
        head_prob = 1.0
        for j in range(kappa):
            arg = b_norms[j] / (2.0 * math.sqrt(2.0) * sigma)
            head_prob *= math.erf(min(arg, 6.0))

        # G6K sieve DB size ~ 3.2 * (4/3)^(ns/2)
        db_n = int(3.2 * ((4.0 / 3.0) ** (ns / 2.0)))
        # GPU memory in sieve_cvp_gpu: X_tail (2B) + U_f (4B) + dot (128MB) + overhead
        est_vram_gb = (db_n * ns * 6.0 + 256e6) / (1024.0 ** 3)
        # Adaptive beam threshold: ratio + margin for beam percolation
        rec_thresh = max(1.16, min(1.36, ratio + 0.12))

        rec = {
            "ns": ns,
            "kappa": kappa,
            "ratio": ratio,
            "n_ball": n_ball,
            "head_prob": head_prob,
            "db_n": db_n,
            "est_vram_gb": est_vram_gb,
            "thresh": rec_thresh,
            "feasible": (est_vram_gb <= max_vram_gb) and (head_prob >= 0.70) and (n_ball <= 5e6),
        }
        candidates.append(rec)
        if est_vram_gb <= max_vram_gb and head_prob >= 0.70:
            if best is None or rec["n_ball"] < best["n_ball"]:
                best = rec

    return best, candidates


def evaluate_instance(leak_bits: float, m: int, bkz_beta: int = 40, seed: int = 2026112801):
    rng = random.Random(seed)
    D = m + 1
    W_d = 3
    S = max(1, int(round(W_d * (2.0 ** leak_bits))))
    d_true = rng.randrange(1, N_ORDER)
    B_bound = int(N_ORDER / (2.0 ** leak_bits))

    M = IntegerMatrix(D, D)
    for i in range(m):
        t = rng.randrange(1, N_ORDER)
        M[i, i] = N_ORDER * S
        M[m, i] = t * S
    M[m, m] = W_d

    t0 = time.perf_counter()
    LLL.reduction(M)
    for bs in (24, 32, bkz_beta):
        if bs <= bkz_beta:
            BKZ.reduction(M, BKZ.Param(block_size=bs, max_loops=1, float_type="ld"))
    dt = time.perf_counter() - t0

    gso = GSO.Mat(M, float_type="ld")
    gso.update_gso()
    r_norms = np.array([gso.get_r(i, i) for i in range(D)], dtype=np.float64)

    # Also detect the q-ary plateau length (real non-GSA diagnostic!)
    b_bits = 0.5 * np.log2(np.maximum(r_norms, 1.0))
    q_bits = math.log2(N_ORDER * S)
    q_plateau = int(np.sum(b_bits > q_bits - 0.15))

    best, _ = predict_from_gso(r_norms, leak_bits, S)
    status = "SOLVABLE on RTX 3050" if (best and best["feasible"]) else "INFEASIBLE at current BKZ (need higher beta)"
    print(f"[{leak_bits:.2f}-bit, m={m:3d}, BKZ-{bkz_beta}] {dt:5.1f}s | q-plateau={q_plateau:2d}/{D} | "
          f"opt ns={best['ns']} (kappa={best['kappa']}) | ratio={best['ratio']:.3f} | "
          f"N_ball={best['n_ball']:.2e} | Babai={best['head_prob']:.3f} | VRAM={best['est_vram_gb']:.2f} GB | "
          f"thresh={best['thresh']:.2f} => {status}")


def main():
    print("=== GSO-PROFILE PARAMETER CONTROLLER & FEASIBILITY PREDICTOR (ZERO-KNOWLEDGE) ===")
    print("  Uses ONLY public basis Gram-Schmidt norms ||b*_i|| (no secret d!) after fast BKZ-40:\n")
    for bits, m in [(4.00, 75), (3.50, 85), (3.00, 105), (2.50, 135)]:
        evaluate_instance(bits, m, bkz_beta=40)


if __name__ == "__main__":
    main()
