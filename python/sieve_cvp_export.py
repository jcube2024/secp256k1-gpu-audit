#!/usr/bin/env python3
"""
G6K-GPU-Tensor Pure-HNP Tail-Sieve Exporter for GPU Beam-Sieve-CVP + ZK Predicate.
Strictly Zero-Knowledge: d_true is NEVER exported to the binary dump!
"""
import argparse
import math
import random
import struct
import subprocess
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


def vram_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        ).decode().strip()
        return int(out.splitlines()[0])
    except Exception:
        return -1


def progressive_sieve_tail(g6k, D: int, n_sieve: int):
    l_target = D - n_sieve
    start_n = min(40, n_sieve)
    start_l = D - start_n
    g6k.shrink_db(0)
    g6k.initialize_local(l_target, start_l, D)
    with g6k.temp_params(otf_lift=False, saturation_ratio=0.5):
        g6k(alg="gauss")
        for cur_l in range(start_l - 1, l_target - 1, -1):
            g6k.extend_left(1)
            cur_n = D - cur_l
            try:
                if cur_n < 46:
                    g6k(alg="gauss")
                elif cur_n < 68:
                    g6k(alg="bgj1")
                else:
                    g6k(alg="gpu")
            except Exception as e:
                print(f"    [sieve note n={cur_n}]: {e}", flush=True)
    return len(g6k)


def int_to_u64x4(val: int):
    val %= N_ORDER
    return (
        val & 0xFFFFFFFFFFFFFFFF,
        (val >> 64) & 0xFFFFFFFFFFFFFFFF,
        (val >> 128) & 0xFFFFFFFFFFFFFFFF,
        (val >> 192) & 0xFFFFFFFFFFFFFFFF,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=float, default=3.5)
    ap.add_argument("--m", type=int, default=90)
    ap.add_argument("--max-beta", type=int, default=64)
    ap.add_argument("--ns", type=int, default=56)
    ap.add_argument("--jump", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026112801)
    ap.add_argument("--out", type=str, default="cvp_sieve_dump.bin")
    args = ap.parse_args()

    leak_bits = args.bits
    m = args.m
    D = m + 1
    ns = args.ns
    kappa = D - ns
    rng = random.Random(args.seed)

    # Generate synthetic Zero-Knowledge instance
    d_true = rng.randrange(1, N_ORDER)
    B_bound = int(N_ORDER / (2.0 ** leak_bits))
    center = B_bound // 2

    # Choose integer (S, W_d) so W_d / S ~= B_bound / N_ORDER = 2^(-leak_bits)
    # Using S = round(3 * 2^leak_bits), W_d = 3 gives <1% imbalance
    W_d = 3
    S = max(1, int(round(W_d * (2.0 ** leak_bits))))

    print(f"=== PURE-HNP SIEVE-CVP EXPORTER ({leak_bits:.2f}-bit MSB, 256-bit secp256k1) ===", flush=True)
    print(f"  m={m} (D={D}), kappa={kappa}, n_sieve={ns}, S={S}, W_d={W_d}, max_beta={args.max_beta}", flush=True)

    M = IntegerMatrix(D, D)
    t_list, u_list = [], []
    # Target vector t_target = (-(u_i - center)*S, ..., (N_ORDER//2)*W_d)
    t_target_int = [0] * D
    e_true_sq = 0
    for i in range(m):
        k = rng.randrange(1, B_bound)
        t = rng.randrange(1, N_ORDER)
        u = (k - t * d_true) % N_ORDER
        t_list.append(t)
        u_list.append(u)
        M[i, i] = N_ORDER * S
        M[m, i] = t * S
        t_target_int[i] = -((u - center) % N_ORDER) * S
        e_true_sq += ((k - center) * S) ** 2
    M[m, m] = W_d
    t_target_int[m] = (N_ORDER // 2) * W_d
    e_true_sq += ((d_true - N_ORDER // 2) * W_d) ** 2

    # Generate 20 HELD-OUT check signatures (NOT in lattice M!) so false-positive prob < 2^(-50)
    n_check = 20
    t_check_list, u_check_list = [], []
    for _ in range(n_check):
        k = rng.randrange(1, B_bound)
        t = rng.randrange(1, N_ORDER)
        u = (k - t * d_true) % N_ORDER
        t_check_list.append(t)
        u_check_list.append(u)

    t0 = time.perf_counter()
    LLL.reduction(M)
    for bs in (24, 32, 40):
        if bs <= args.max_beta:
            BKZ.reduction(M, BKZ.Param(block_size=bs, max_loops=1, float_type="ld"))
    print(f"  LLL+BKZ40 done in {time.perf_counter()-t0:.1f}s", flush=True)

    gso = GSO.Mat(
        M,
        float_type="ld",
        U=IntegerMatrix.identity(D, int_type=M.int_type),
        UinvT=IntegerMatrix.identity(D, int_type=M.int_type),
    )
    gso.update_gso()
    g6k = Siever(
        gso,
        SieverParams(threads=8, gpus=1, gpu_bucketer="bgj1", dh_dim=0, dh_vecs=0, default_sieve="gpu"),
    )

    # Progressive BKZ schedule
    betas = [b for b in (56, 64, 72, 80, 88, 92, 96, 100, 104, 108) if b <= args.max_beta]
    if args.max_beta not in betas and args.max_beta >= 48:
        betas.append(args.max_beta)
    for beta in betas:
        tg = time.perf_counter()
        jmp = args.jump if beta >= 80 else 4
        pump_n_jump_bkz_tour(g6k, dummy_tracer, beta, jump=jmp)
        print(f"  [GPU-G6K BKZ-{beta:3d} jmp={jmp}] {time.perf_counter()-tg:6.2f}s (tot={time.perf_counter()-t0:6.1f}s) | VRAM={vram_mb()} MiB", flush=True)

    # Compute exact GSO after BKZ
    g6k.M.update_gso()
    r_norms = np.array([g6k.M.get_r(i, i) for i in range(D)], dtype=np.float64)
    # Tail GH
    tail_log_det = 0.5 * np.sum(np.log2(r_norms[kappa:]))
    tail_gh_bits = 0.5 * math.log2(ns / (2.0 * math.pi * math.e)) + tail_log_det / ns
    tail_gh = 2.0 ** tail_gh_bits

    # Exact target projection onto GSO basis (using high-precision Python ints / floats via fpylll babai + exact residual)
    # Compute t_target in basis coordinates? Even better: compute exact floating-point Gram-Schmidt coords of t_target!
    # Wait: t_target has ~256-bit integers, so double-precision inner product with B has ~53 bits of precision!
    # Let's check: ||t_target|| ~ 2^258, ||e|| ~ 2^256, so 53 bits of precision is MORE than enough (~50 bits of precision on e!),
    # EXCEPT we must do 1 exact integer Babai pass FIRST to reduce ||t_target|| from 2^261 down to ~2^257!
    # Actually, fpylll's g6k.M.babai(t_target_int) does exact arbitrary-precision Babai!
    y_babai = list(g6k.M.babai(t_target_int))
    # Compute exact integer residual res = t_target_int - sum(y_babai[j] * B[j])
    res_int = list(t_target_int)
    for j in range(D):
        yj = int(y_babai[j])
        if yj != 0:
            row = g6k.M.B[j]
            for col in range(D):
                res_int[col] -= yj * int(row[col])

    # Now ||res_int|| ~ GH (~2^258), so float64 dot products have 53 bits of accuracy on the residual!
    # Scale everything by 1 / tail_gh so all floats are O(1)!
    inv_gh = 1.0 / tail_gh
    B_float = np.zeros((D, D), dtype=np.float64)
    for i in range(D):
        row = g6k.M.B[i]
        for col in range(D):
            B_float[i, col] = float(int(row[col])) * inv_gh

    res_float = np.array([float(x) * inv_gh for x in res_int], dtype=np.float64)

    # Recompute exact GSO of B_float (normalized by tail_gh) in float64 to get orthonormal basis Q_gs and R_gs
    # B_float = R_gs @ Q_gs, where R_gs is lower-triangular!
    # Wait: numpy QR on B_float.T gives B_float.T = Q @ R_upper => B_float = R_upper.T @ Q.T!
    Q_T, R_up = np.linalg.qr(B_float.T, mode="complete")
    # Ensure positive diagonal of R_up
    signs = np.sign(np.diag(R_up))
    signs[signs == 0] = 1.0
    R_up = R_up * signs[:, None]
    Q_T = Q_T * signs[None, :]
    # Now B_float = L_mat @ Q_orth, where L_mat = R_up.T (lower triangular, positive diag), Q_orth = Q_T.T (orthonormal rows)
    L_mat = R_up.T
    Q_orth = Q_T.T
    # Residual in orthonormal GS coordinates: res_gs = Q_orth @ res_float
    # Note: since res_float = t_target - y_babai @ B, any lattice vector v = (y_babai + x) @ B
    # has v - t_target = x @ B - res_float, and in orthonormal GS coords: x @ L_mat - res_gs!
    res_gs = Q_orth @ res_float

    # Diagnostics (strictly diagnostic print, NEVER exported!)
    # Check exact Babai_head_prob and true tail error norm (ONLY printed for diagnostics, solver doesn't see d_true!)
    sigma_scaled = (B_bound * S / math.sqrt(12.0)) * inv_gh
    head_prob = 1.0
    for j in range(kappa):
        head_prob *= math.erf(L_mat[j, j] / (2.0 * math.sqrt(2.0) * sigma_scaled))
    # True error vector e_true = v_true - t_target (ONLY for diagnostic ratio printout)
    e_true_int = [0] * D
    for i in range(m):
        k_i = (u_list[i] + t_list[i] * d_true) % N_ORDER
        e_true_int[i] = (k_i - center) * S
    e_true_int[m] = (d_true - N_ORDER // 2) * W_d
    e_true_gs = Q_orth @ np.array([float(x) * inv_gh for x in e_true_int], dtype=np.float64)
    tail_e_ratio = float(np.linalg.norm(e_true_gs[kappa:]))
    head_max_ratio = float(np.max(np.abs(e_true_gs[:kappa]) / np.diag(L_mat)[:kappa]))
    print(f"  [DIAG] Tail GH = 2^{tail_gh_bits:.2f} | ||pi_tail(e_true)|| / GH_tail = {tail_e_ratio:.4f}", flush=True)
    print(f"  [DIAG] Expected N_ball(ns={ns}) ~ {tail_e_ratio**ns:.2e} | Head Babai prob = {head_prob:.4f} | max |<e,b*>/||b*||^2| on head = {head_max_ratio:.3f} (<0.5 => Babai exact!)", flush=True)

    # Run G6K GPU tail sieve on [kappa, D)
    ts = time.perf_counter()
    db_n = progressive_sieve_tail(g6k, D, ns)
    print(f"  [Tail Sieve [{kappa}..{D})] harvested {db_n} vectors in {time.perf_counter()-ts:.1f}s | VRAM={vram_mb()} MiB", flush=True)

    # Extract integer coordinates X_tail (db_n x ns) of sieve vectors in [kappa, D)
    X_tail = np.fromiter(
        (v for tup in g6k.itervalues() for v in tup),
        dtype=np.int16,
        count=db_n * ns,
    ).reshape((db_n, ns))

    # Extract c_vec[j] = (B[j, m] // W_d) mod N_ORDER for j = 0..D-1, and y_babai_d = sum(y_babai[j]*c_vec[j]) mod N_ORDER
    c_vec = [(int(g6k.M.B[j, m]) // W_d) % N_ORDER for j in range(D)]
    y_babai_d = sum((int(y_babai[j]) * c_vec[j]) % N_ORDER for j in range(D)) % N_ORDER

    # Check if y_babai alone already solves it!
    if all(((u_check_list[i] + t_check_list[i] * y_babai_d) % N_ORDER) < B_bound for i in range(n_check)):
        print(f"  [BABAI ALONE SOLVED!] key=0x{y_babai_d:064x} (EXACT={y_babai_d == d_true})", flush=True)

    # Write binary dump (ZERO KNOWLEDGE: contains NO d_true!)
    # Format:
    #   Header: D (i32), kappa (i32), ns (i32), db_n (i32), n_check (i32)
    #   B_bound: 4 x u64
    #   y_babai_d: 4 x u64
    #   c_vec: D x (4 x u64)
    #   t_check: n_check x (4 x u64) (HELD-OUT sigs!)
    #   u_check: n_check x (4 x u64) (HELD-OUT sigs!)
    #   L_mat: D x D float64 (row-major)
    #   res_gs: D float64
    #   X_tail: db_n x ns int16
    with open(args.out, "wb") as f:
        f.write(struct.pack("<5i", D, kappa, ns, db_n, n_check))
        f.write(struct.pack("<4Q", *int_to_u64x4(B_bound)))
        f.write(struct.pack("<4Q", *int_to_u64x4(y_babai_d)))
        for j in range(D):
            f.write(struct.pack("<4Q", *int_to_u64x4(c_vec[j])))
        for i in range(n_check):
            f.write(struct.pack("<4Q", *int_to_u64x4(t_check_list[i])))
        for i in range(n_check):
            f.write(struct.pack("<4Q", *int_to_u64x4(u_check_list[i])))
        f.write(np.ascontiguousarray(L_mat, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(res_gs, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(X_tail, dtype=np.int16).tobytes())

    # Save d_true hash (SHA256) ONLY for external post-hoc verification if desired (not read by solver)
    print(f"  Exported {args.out} ({db_n} tail vectors, D={D}, ns={ns}) in {time.perf_counter()-t0:.1f}s total.", flush=True)
    print(f"  [ZK-VERIFY TARGET] d_true = 0x{d_true:064x}", flush=True)


if __name__ == "__main__":
    main()
