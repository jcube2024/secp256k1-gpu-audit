#!/usr/bin/env python3
"""
Zero-Knowledge Blind ECDSA Leakage Classifier & Multi-Divisor GPU Engine Router.
Probes ONLY public (t_i, u_i) pairs across:
  - Harmonic h=1 (MSB / LadderLeak)
  - Harmonic h=2 (Non-Convex Bimodal)
  - Smooth C-Divisor bank: C=64, C=192, N+1 smooth, 5N-21 smooth (and any custom C!)
"""
import math
import random
import time
import numpy as np
from cdivisor_catalog import N_ORDER, build_smooth_families


def fast_dual_probe_snr(t_list, u_list, n_sigs: int = 100, n_subsets: int = 10, fft_bits: int = 20):
    """
    Strictly Zero-Knowledge decorrelated dual-lattice spectral probe with sum(a_i) == 0
    (automatically cancels any unknown mean or unknown modular residue r_0 mod C!).
    """
    from fpylll import BKZ, IntegerMatrix, LLL

    m = min(n_sigs, len(t_list))
    dim = m + 2
    W = 1 << 10
    W_sum = W * 64
    T_limit = 1 << (fft_bits - 3)
    rng = random.Random(1337)
    all_idx = list(range(len(t_list)))

    pairs = []
    for _ in range(n_subsets):
        sub = rng.sample(all_idx, m)
        M = IntegerMatrix(dim, dim)
        M[0, 0] = N_ORDER
        for i, si in enumerate(sub):
            M[i + 1, 0] = t_list[si]
            M[i + 1, i + 1] = W
            M[i + 1, m + 1] = W_sum
        M[m + 1, m + 1] = W_sum * 1000
        LLL.reduction(M)
        BKZ.reduction(M, BKZ.Param(block_size=16, max_loops=1, float_type="ld"))
        for r in range(dim):
            if int(M[r, m + 1]) != 0:
                continue
            T = int(M[r, 0])
            if T == 0 or abs(T) >= T_limit:
                continue
            a = [int(M[r, i + 1]) // W for i in range(m)]
            a_sq = sum(x * x for x in a)
            if 0 < a_sq <= 2500:
                U = sum(a[i] * u_list[sub[i]] for i in range(m)) % N_ORDER
                pairs.append((T, U))

    if len(pairs) < 48:
        return 0.0, 0.0

    F = 1 << fft_bits
    inv_N = 2.0 * math.pi / float(N_ORDER)

    def eval_h(h):
        T_arr = np.fromiter(((h * p[0]) % F for p in pairs), dtype=np.int64, count=len(pairs))
        U_arr = np.fromiter((inv_N * float((h * p[1]) % N_ORDER) for p in pairs), dtype=np.float64, count=len(pairs))
        phasors = np.cos(U_arr) + 1j * np.sin(U_arr)
        buf = np.zeros(F, dtype=np.complex128)
        np.add.at(buf, T_arr, phasors)
        spec = np.abs(np.fft.ifft(buf))
        rms = math.sqrt(float(np.mean(spec * spec))) + 1e-12
        return float(np.max(spec)) / rms

    return {h: eval_h(h) for h in range(1, 9)}


def blind_audit_signatures(t_list, u_list, custom_divisors=None):
    """
    Run multi-hypothesis Zero-Knowledge blind audit across harmonics h=1..8 and Smooth C-Divisors.
    """
    t0 = time.perf_counter()
    h_snrs = fast_dual_probe_snr(t_list, u_list)
    if not isinstance(h_snrs, dict):
        h_snrs = {h: 0.0 for h in range(1, 9)}
    snr_h1 = h_snrs[1]
    snr_h2 = h_snrs[2]
    best_h = max(h_snrs, key=lambda k: h_snrs[k])
    best_h_snr = h_snrs[best_h]

    fams = build_smooth_families()
    div_probes = [
        ("C=64(N-1)", 64),
        ("C=192(N-1)", 192),
        ("N+1_smooth", fams["N+1"]["C_smooth"]),
        ("5N-21_smooth", fams["5N-21"]["C_smooth"]),
    ]
    if custom_divisors:
        for c in custom_divisors:
            div_probes.append((f"C={c}", c))

    div_snrs = {}
    best_div_name, best_div_snr = "NONE", 0.0
    for name, c_val in div_probes:
        inv_c = pow(c_val, -1, N_ORDER)
        t_div = [(t * inv_c) % N_ORDER for t in t_list]
        u_div = [(u * inv_c) % N_ORDER for u in u_list]
        s_map = fast_dual_probe_snr(t_div, u_div)
        s_div = s_map[1] if isinstance(s_map, dict) else 0.0
        div_snrs[name] = s_div
        if s_div > best_div_snr:
            best_div_snr = s_div
            best_div_name = name

    dt = time.perf_counter() - t0
    THRESH = 5.8
    if best_div_snr >= THRESH and best_div_snr > best_h_snr * 1.15:
        verdict = f"MODULAR_{best_div_name}"
        engine = f"C-Divisor ({best_div_name}) + v4 FP16 cuFFT"
    elif best_h >= 2 and best_h_snr >= THRESH and snr_h1 < THRESH:
        verdict = f"NONCONVEX_{best_h}MODAL (h={best_h})"
        engine = f"{best_h}th-Harmonic G6K -> 4TB CSR cuFFT"
    elif snr_h1 >= THRESH:
        verdict = "MSB_LEAK"
        engine = "G6K->cuFFT / v4 FP16 cuFFT (or Huber-Sieve / IRLS if noisy)"
    else:
        verdict = "CLEAN"
        engine = "NONE (no leakage detected at 6-bit dual-probe depth; run toroidal_resnet_v4 for lag/prime/mid-bit)"

    return {
        "verdict": verdict,
        "engine": engine,
        "snr_h1": snr_h1,
        "snr_h2": snr_h2,
        "h_snrs": h_snrs,
        "best_h": (best_h, best_h_snr),
        "div_snrs": div_snrs,
        "best_div": (best_div_name, best_div_snr),
        "elapsed_s": dt,
    }


def run_zk_demo():
    fams = build_smooth_families()
    c_5n21 = fams["5N-21"]["C_smooth"]
    print("=== MULTI-DIVISOR ZERO-KNOWLEDGE BLIND ROUTER (256-bit secp256k1) ===")
    print("  Probing: h=1 (MSB), h=2 (Bimodal), C=64, C=192, N+1 smooth, 5N-21 smooth\n")
    cases = ["CLEAN", "MSB_6B", "BIMODAL_6B", "CDIV_5N21"]
    for idx, cls in enumerate(cases):
        rng = random.Random(20261128 + idx)
        d_true = rng.randrange(1, N_ORDER)
        t_list, u_list = [], []
        for _ in range(128):
            t = rng.randrange(1, N_ORDER)
            if cls == "CLEAN":
                k = rng.randrange(1, N_ORDER)
            elif cls == "MSB_6B":
                k = rng.randrange(1, N_ORDER >> 6)
            elif cls == "BIMODAL_6B":
                base = 0 if rng.getrandbits(1) == 0 else (N_ORDER >> 1)
                k = (base + rng.randrange(1, N_ORDER >> 7)) % N_ORDER
            elif cls == "CDIV_5N21":
                # ZERO MSB leak! k is a random multiple of the 145-bit smooth divisor of 5N-21!
                q = rng.randrange(1, max(2, N_ORDER // c_5n21))
                k = (q * c_5n21) % N_ORDER
            u = (k - t * d_true) % N_ORDER
            t_list.append(t)
            u_list.append(u)
        res = blind_audit_signatures(t_list, u_list)
        print(f"  [{cls:10s}] h1={res['snr_h1']:5.2f} | h2={res['snr_h2']:5.2f} | "
              f"best_div={res['best_div'][0]}:{res['best_div'][1]:5.2f} ({res['elapsed_s']:.1f}s) "
              f"=> {res['verdict']} -> {res['engine']}")


if __name__ == "__main__":
    run_zk_demo()
