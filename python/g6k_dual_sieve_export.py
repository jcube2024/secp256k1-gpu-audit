#!/usr/bin/env python3
"""
Stage 1 of Hybrid Attack: G6K-GPU-Tensor Dual-Lattice Sieve -> Batched CSR GPU cuFFT
Target: Full 256-bit secp256k1, 4.00-bit MSB leak (k < n / 16), ONLY m = 132 signatures!
Generates centered (t_i, u_i), builds the (m+1)-dim dual knapsack lattice on PUBLIC t_i only,
reduces with G6K-GPU-Tensor, sieves the top n_sieve=88 sublattice (~450k short vectors),
and exports (T, u_phase) binary pairs to /tmp/g6k_fft_pairs.bin for our 4-16 TB Batched CSR cuFFT.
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


def main():
    leak_bits = 4
    m = 132
    d = m + 1
    W_bits = 37
    W = 1 << W_bits
    n_sieve = 88
    seed = 20261127132
    rng = random.Random(seed)

    print(f"=== STAGE 1: G6K-GPU-TENSOR DUAL KNAPSACK SIEVE (m={m} sigs, 256-bit secp256k1, {leak_bits}.00-bit MSB) ===", flush=True)
    d_true = rng.randrange(1, N_ORDER)
    B_bound = N_ORDER >> leak_bits
    center = B_bound >> 1

    t_list = []
    u_centered = []
    for _ in range(m):
        k = rng.randrange(1, B_bound)
        t = rng.randrange(1, N_ORDER)
        # Centered u_c = (k - center - t * d) mod n  =>  u_c + t * d == (k - center) in [-n/32, +n/32)
        u_c = (k - center - t * d_true) % N_ORDER
        t_list.append(t)
        u_centered.append(u_c)

    # Dual knapsack lattice uses ONLY public t_list and N_ORDER (ZERO knowledge of d_true or u!)
    M = IntegerMatrix(d, d)
    M[0, 0] = N_ORDER
    for i in range(m):
        M[i + 1, 0] = t_list[i]
        M[i + 1, i + 1] = W

    t0 = time.perf_counter()
    LLL.reduction(M)
    for bs in (24, 32, 40):
        BKZ.reduction(M, BKZ.Param(block_size=bs, max_loops=1, float_type="ld"))
    b0_norm = math.sqrt(sum(int(x) * int(x) for x in M[0]))
    print(f"  LLL+BKZ40 done in {time.perf_counter()-t0:.1f}s | b0=2^{math.log2(b0_norm):.2f} (W=2^{W_bits})", flush=True)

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

    for beta in (60, 72, 80, 88):
        tb = time.perf_counter()
        pump_n_jump_bkz_tour(g6k, dummy_tracer, beta, jump=4)
        b0 = math.sqrt(sum(int(x) * int(x) for x in g6k.M.B[0]))
        a0_sq = sum((int(g6k.M.B[0, j + 1]) // W) ** 2 for j in range(m))
        print(f"  [GPU-G6K beta={beta:2d}] {time.perf_counter()-tb:5.1f}s | b0=2^{math.log2(b0):.2f} | |T0|=2^{math.log2(max(1, abs(int(g6k.M.B[0,0])))):.2f} | ||a0||^2={a0_sq}", flush=True)

    # Final progressive sieve up to [0, n_sieve): CPU gauss/bgj1 for small n, GPU for n >= 74!
    ts = time.perf_counter()
    start_l = n_sieve - 20
    g6k.initialize_local(0, start_l, n_sieve)
    g6k(alg="gauss")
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
    print(f"  [Final GPU Sieve n={n_sieve}] harvested {db_n} short dual vectors in {time.perf_counter()-ts:.2f}s!", flush=True)

    # Precompute T_basis[j] and u_phase_basis[j] for j = 0..n_sieve-1
    T_basis = np.zeros(n_sieve, dtype=np.int64)
    phi_basis = np.zeros(n_sieve, dtype=np.int64)
    A_basis = np.zeros((n_sieve, m), dtype=np.int16)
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

    # Extract all sieve vectors X (db_n x n_sieve) and compute T, u_phase in bulk via NumPy
    te = time.perf_counter()
    X = np.fromiter((v for tup in g6k.itervalues() for v in tup), dtype=np.int16, count=db_n * n_sieve)
    X = X.reshape((db_n, n_sieve))

    # T = X @ T_basis (use int64), phi = (X @ phi_basis) mod 2^32
    T_all = X.astype(np.int64) @ T_basis
    phi_all = (X.astype(np.int64) @ phi_basis) & 0xFFFFFFFF

    # Flip negative T -> positive T (negating u_phase accordingly)
    neg = T_all < 0
    T_all = np.where(neg, -T_all, T_all)
    phi_all = np.where(neg, (-phi_all) & 0xFFFFFFFF, phi_all)

    # Measure ||a||^2 on a 2000-vector sample to compute exact expected Fourier SNR!
    samp_n = min(2000, db_n)
    A_samp = X[:samp_n].astype(np.int32) @ A_basis.astype(np.int32)
    a2_samp = np.sum(A_samp.astype(np.int64) ** 2, axis=1)
    amp_samp = np.exp(-(math.pi ** 2) / (6.0 * (4.0 ** leak_bits)) * a2_samp)
    amp_3bit = np.exp(-(math.pi ** 2) / (6.0 * (4.0 ** 3)) * a2_samp)
    mean_a2 = float(np.mean(a2_samp))
    mean_amp = float(np.mean(amp_samp))
    mean_amp_3bit = float(np.mean(amp_3bit))

    # Choose minimal B_virt in [34..40] capturing >= 80% of valid (T > 0) vectors
    nz = T_all > 0
    T_nz = T_all[nz]
    phi_nz = phi_all[nz]
    B_virt = 36
    for B_cand in range(34, 42):
        frac = float(np.mean(T_nz < (1 << B_cand)))
        if frac >= 0.80:
            B_virt = B_cand
            break
    mask = T_nz < (1 << B_virt)
    T_out = T_nz[mask].astype(np.uint64)
    phi_out = phi_nz[mask].astype(np.uint32)
    M_out = len(T_out)
    exp_snr = math.sqrt(M_out) * mean_amp

    print(f"  [Vector Stats] M={M_out}/{db_n} (< 2^{B_virt}) | mean ||a||^2={mean_a2:.1f} | 4b amp={mean_amp:.5f} (SNR~{exp_snr:.2f}) | 3b amp={mean_amp_3bit:.5f} (SNR~{math.sqrt(M_out)*mean_amp_3bit:.2f}) ({time.perf_counter()-te:.2f}s)", flush=True)

    # Save binary file for CUDA Batched CSR cuFFT:
    # Header: uint64 M_out, uint32 B_virt, uint32 reserved, uint64 true_w (for verification only!)
    N_virt = 1 << B_virt
    true_w = int(round((float(d_true) / float(N_ORDER)) * float(N_virt))) & (N_virt - 1)
    out_path = "/tmp/g6k_fft_pairs.bin"
    with open(out_path, "wb") as f:
        f.write(struct.pack("<QIIQ", M_out, B_virt, 0, true_w))
        f.write(T_out.tobytes())
        f.write(phi_out.tobytes())
    print(f"  Exported {M_out} pairs to {out_path} (B={B_virt}, total Stage 1 time: {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
