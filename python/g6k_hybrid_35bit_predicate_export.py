#!/usr/bin/env python3
"""
Hybrid G6K Dual-Sieve -> Top-K Batched CSR GPU cuFFT + Stage-2 Dual-Lattice Predicate
Target: Full 256-bit secp256k1, 3.50-bit MSB leak (k < n / 11.3137), ONLY m = 132 signatures!
  1) Stage 1 Dual Lattice (W = 2^37, |T| < 2^38): beta=60..88, n_sieve=86 -> ~600k vectors
  2) Stage 2 Predicate Lattice (W_pred = 2^56, |T| < 2^59): LLL+BKZ40+BKZ60 (~40s!), n_sieve=78
     -> ~50k ultra-short vectors (||a||^2 ~ 100 -> 3.5b amp ~ 0.25 -> Predicate SNR ~ 55 in 1 FFT!)
"""
import math
import random
import struct
import sys
import time
import numpy as np

import os
_default_g6k = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "G6K-GPU-Tensor")
_g6k_dir = os.environ.get("G6K_DIR", _default_g6k)
if os.path.isdir(_g6k_dir):
    sys.path.insert(0, _g6k_dir)

from fpylll import BKZ, GSO, IntegerMatrix, LLL
from g6k import Siever, SieverParams
from g6k.algorithms.bkz import pump_n_jump_bkz_tour
from g6k.utils.stats import dummy_tracer

N_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


def build_and_sieve_dual(t_list, u_centered, m, W_bits, betas, n_sieve, label):
    d = m + 1
    W = 1 << W_bits
    M = IntegerMatrix(d, d)
    M[0, 0] = N_ORDER
    for i in range(m):
        M[i + 1, 0] = t_list[i]
        M[i + 1, i + 1] = W

    t0 = time.perf_counter()
    LLL.reduction(M)
    for bs in (24, 32, 40):
        BKZ.reduction(M, BKZ.Param(block_size=bs, max_loops=1, float_type="ld"))

    gso = GSO.Mat(
        M,
        float_type="ld",
        U=IntegerMatrix.identity(d, int_type=M.int_type),
        UinvT=IntegerMatrix.identity(d, int_type=M.int_type),
    )
    gso.update_gso()
    g6k = Siever(
        gso,
        SieverParams(threads=8, gpus=1, gpu_bucketer="bgj1", dh_dim=0, dh_vecs=0, default_sieve="gpu"),
    )

    for beta in betas:
        tb = time.perf_counter()
        pump_n_jump_bkz_tour(g6k, dummy_tracer, beta, jump=4)
        b0 = math.sqrt(sum(int(x) * int(x) for x in g6k.M.B[0]))
        a0_sq = sum((int(g6k.M.B[0, j + 1]) // W) ** 2 for j in range(m))
        print(f"  [{label} beta={beta:2d}] {time.perf_counter()-tb:5.1f}s | b0=2^{math.log2(b0):.2f} | ||a0||^2={a0_sq}", flush=True)

    # Progressive sieve [0, n_sieve)
    ts = time.perf_counter()
    start_l = n_sieve - 20
    g6k.initialize_local(0, start_l, n_sieve)
    try:
        g6k(alg="gauss")
    except Exception:
        pass
    for cur_l in range(start_l - 1, -1, -1):
        g6k.extend_left(1)
        cur_n = n_sieve - cur_l
        try:
            if cur_n < 44:
                g6k(alg="gauss")
            elif cur_n < 74:
                g6k(alg="bgj1")
            else:
                g6k(alg="gpu")
        except Exception:
            pass
    db_n = len(g6k)
    print(f"  [{label} Sieve n={n_sieve}] harvested {db_n} vectors in {time.perf_counter()-ts:.1f}s", flush=True)

    T_basis = np.zeros(n_sieve, dtype=np.int64)
    phi_basis = np.zeros(n_sieve, dtype=np.int64)
    A_basis = np.zeros((n_sieve, m), dtype=np.int32)
    inv_n_2p32 = 4294967296.0 / float(N_ORDER)

    for j in range(n_sieve):
        row = g6k.M.B[j]
        T_basis[j] = int(row[0])
        U_j = 0
        for i in range(m):
            a_ji = int(row[i + 1]) // W
            A_basis[j, i] = a_ji
            if a_ji != 0:
                U_j += a_ji * u_centered[i]
        U_j %= N_ORDER
        phi_basis[j] = int(U_j * inv_n_2p32) & 0xFFFFFFFF

    X = np.fromiter((v for tup in g6k.itervalues() for v in tup), dtype=np.int16, count=db_n * n_sieve)
    X = X.reshape((db_n, n_sieve))
    T_all = X.astype(np.int64) @ T_basis
    phi_all = (X.astype(np.int64) @ phi_basis) & 0xFFFFFFFF
    neg = T_all < 0
    T_all = np.where(neg, -T_all, T_all)
    phi_all = np.where(neg, (-phi_all) & 0xFFFFFFFF, phi_all)

    samp_n = min(2000, db_n)
    A_s = X[:samp_n].astype(np.int32) @ A_basis
    a2_s = np.sum(A_s.astype(np.int64) ** 2, axis=1)
    amp_35 = np.exp(-(math.pi ** 2) / (6.0 * (4.0 ** 3.5)) * a2_s)
    print(
        f"  [{label} Stats] mean ||a||^2={float(np.mean(a2_s)):.1f} | 3.5b amp={float(np.mean(amp_35)):.5f} | tot={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return T_all, phi_all, float(np.mean(amp_35))


def main():
    leak_bits = 3.5
    m = 132
    seed = 2026112735132
    rng = random.Random(seed)

    print(f"=== HYBRID G6K + TOP-K + DUAL-LATTICE PREDICATE (m={m} sigs, 256-bit secp256k1, {leak_bits:.2f}-bit MSB) ===", flush=True)
    d_true = rng.randrange(1, N_ORDER)
    B_bound = int(N_ORDER / (2.0 ** leak_bits))
    center = B_bound >> 1

    t_list, u_centered = [], []
    for _ in range(m):
        k = rng.randrange(1, B_bound)
        t = rng.randrange(1, N_ORDER)
        u_c = (k - center - t * d_true) % N_ORDER
        t_list.append(t)
        u_centered.append(u_c)

    # 1. Stage 1 Dual Lattice (W = 2^37, B = 38)
    T1, phi1, amp1 = build_and_sieve_dual(t_list, u_centered, m, W_bits=37, betas=(60, 72, 80, 88), n_sieve=86, label="Stage1")
    nz1 = (T1 > 0) & (T1 < (1 << 38))
    T1_out = T1[nz1].astype(np.uint64)
    phi1_out = phi1[nz1].astype(np.uint32)
    B1 = 38
    print(f"  [Stage1 Export] M1={len(T1_out)} (< 2^{B1}) | expected Stage1 SNR ~ {math.sqrt(len(T1_out))*amp1:.2f}", flush=True)

    # 2. Stage 2 Predicate Dual Lattice (W_pred = 2^56, |T| < 2^59 => T >> 37 < 2^22 => ONE 2^22 FFT!)
    T2, phi2, amp2 = build_and_sieve_dual(t_list, u_centered, m, W_bits=56, betas=(60,), n_sieve=78, label="PredStage2")
    nz2 = (T2 > 0) & (T2 < (1 << 59))
    T2_out = T2[nz2][:60000].astype(np.uint64)
    phi2_out = phi2[nz2][:60000].astype(np.uint32)
    print(f"  [PredStage2 Export] M2={len(T2_out)} (< 2^59) | expected Predicate SNR ~ {math.sqrt(len(T2_out))*amp2:.2f}!", flush=True)

    N_virt = 1 << B1
    true_w = int(round((float(d_true) / float(N_ORDER)) * float(N_virt))) & (N_virt - 1)
    out_path = "/tmp/g6k_35bit_hybrid_pred.bin"
    with open(out_path, "wb") as f:
        f.write(struct.pack("<QQIQ", len(T1_out), len(T2_out), B1, true_w))
        f.write(T1_out.tobytes())
        f.write(phi1_out.tobytes())
        f.write(T2_out.tobytes())
        f.write(phi2_out.tobytes())
    print(f"  Saved {out_path}!", flush=True)


if __name__ == "__main__":
    main()
