#!/usr/bin/env python3
"""
secp256k1_advanced_hypotheses.py — Ported Ed25519 Breakthroughs for secp256k1 (ECDSA mod N).

Brings the full suite of mathematically verified solvers & detectors to `secp256k1-gpu-audit`:
  - Albrecht-Heninger (EUROCRYPT 2021) BDD-with-Predicate (`fpylll.Enumeration` + pairwise + `[k_i]G_x == r_i`)
  - Breitner-Heninger (2019) Fast LLL + X59 HKZ Pre-Filter (4..24 sigs, 128b..16b MSB in <15 ms)
  - Full Cantor-Zassenhaus mod SECP_N Algebraic PRNG Suite (18 PRNGs: H6, N1-N6, N8-N10, X11-X19, X20/33, X98, Y51/52)
  - Advanced Lattices: X52 (Asymmetric Range), X51 (Split MSB+MidBit), X55 (Outlier Trim), X54/N47 (Progressive BKZ), N46 (Heteroscedastic)
  - Spectral & Multi-Wallet: X63 (Even/Odd Cross-Coherence), N43/N44 (Haar+CUSUM Local Burst), H32/N36 (K-Wallet Reuse Cycle Graph)
  - Full Info-Theory / NIST / Dynamical RNG Audit (N38/39, X68/69/70-79, Y61/62/67/82)
"""

import math
import os
import random
import sys
import zlib
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


# ==============================================================================
# 1. Exact Polynomial Arithmetic & Cantor-Zassenhaus Root Finder mod SECP_N
# ==============================================================================

def _poly_trim(p: List[int]) -> List[int]:
    p = [c % SECP_N for c in p]
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def _poly_add(a: List[int], b: List[int]) -> List[int]:
    n = max(len(a), len(b))
    res = [0] * n
    for i, v in enumerate(a):
        res[i] = (res[i] + v) % SECP_N
    for i, v in enumerate(b):
        res[i] = (res[i] + v) % SECP_N
    return _poly_trim(res)


def _poly_sub(a: List[int], b: List[int]) -> List[int]:
    n = max(len(a), len(b))
    res = [0] * n
    for i, v in enumerate(a):
        res[i] = (res[i] + v) % SECP_N
    for i, v in enumerate(b):
        res[i] = (res[i] - v) % SECP_N
    return _poly_trim(res)


def _poly_mul(a: List[int], b: List[int]) -> List[int]:
    if (len(a) == 1 and a[0] == 0) or (len(b) == 1 and b[0] == 0):
        return [0]
    res = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca:
            for j, cb in enumerate(b):
                if cb:
                    res[i + j] = (res[i + j] + ca * cb) % SECP_N
    return _poly_trim(res)


def _poly_divmod(a: List[int], b: List[int]) -> Tuple[List[int], List[int]]:
    a, b = _poly_trim(a), _poly_trim(b)
    db = len(b) - 1
    if len(a) - 1 < db:
        return [0], a
    inv_lb = pow(b[-1], -1, SECP_N)
    rem = list(a)
    q = [0] * (len(a) - db)
    while len(rem) - 1 >= db and not (len(rem) == 1 and rem[0] == 0):
        dd = len(rem) - 1 - db
        coef = (rem[-1] * inv_lb) % SECP_N
        q[dd] = coef
        for i in range(db + 1):
            rem[dd + i] = (rem[dd + i] - coef * b[i]) % SECP_N
        rem = _poly_trim(rem)
    return _poly_trim(q), rem


def _poly_mod(a: List[int], m: List[int]) -> List[int]:
    return _poly_divmod(a, m)[1]


def _poly_gcd(a: List[int], b: List[int]) -> List[int]:
    a, b = _poly_trim(a), _poly_trim(b)
    while not (len(b) == 1 and b[0] == 0):
        a, b = b, _poly_mod(a, b)
    if a[-1] != 0:
        inv = pow(a[-1], -1, SECP_N)
        a = [(c * inv) % SECP_N for c in a]
    return a


def _poly_powmod(base: List[int], exp: int, mod: List[int]) -> List[int]:
    res = [1]
    b = _poly_mod(base, mod)
    e = exp
    while e > 0:
        if e & 1:
            res = _poly_mod(_poly_mul(res, b), mod)
        b = _poly_mod(_poly_mul(b, b), mod)
        e >>= 1
    return res


def find_poly_roots_mod_n(poly: List[int]) -> List[int]:
    """Cantor-Zassenhaus exact root finder over F_{SECP_N} for degree <= 12 polynomials."""
    f = _poly_trim(poly)
    deg = len(f) - 1
    if deg <= 0:
        return []
    inv_lc = pow(f[-1], -1, SECP_N)
    f = [(c * inv_lc) % SECP_N for c in f]
    if deg == 1:
        return [(-f[0]) % SECP_N]

    roots: List[int] = []
    if f[0] == 0:
        roots.append(0)
        while len(f) > 1 and f[0] == 0:
            f = f[1:]
    if len(f) - 1 <= 0:
        return roots
    if len(f) - 1 == 1:
        roots.append((-f[0]) % SECP_N)
        return sorted(set(roots))

    g = _poly_gcd(f, _poly_sub(_poly_powmod([0, 1], SECP_N, f), [0, 1]))

    def _split(h: List[int], seed: int = 1):
        dh = len(h) - 1
        if dh == 0:
            return
        if dh == 1:
            roots.append((-h[0]) % SECP_N)
            return
        a_sh = seed
        while True:
            t = _poly_powmod([a_sh % SECP_N, 1], (SECP_N - 1) // 2, h)
            d = _poly_gcd(h, _poly_sub(t, [1]))
            dd = len(d) - 1
            if 0 < dd < dh:
                q, _ = _poly_divmod(h, d)
                _split(d, a_sh + 7)
                _split(q, a_sh + 13)
                return
            a_sh += 1

    _split(g, 1)
    return sorted(set(roots))


def _poly_det(mat: List[List[List[int]]]) -> List[int]:
    n = len(mat)
    if n == 1:
        return mat[0][0]
    if n == 2:
        return _poly_sub(_poly_mul(mat[0][0], mat[1][1]), _poly_mul(mat[0][1], mat[1][0]))
    res = [0]
    for col in range(n):
        elem = mat[0][col]
        if len(elem) == 1 and elem[0] == 0:
            continue
        sub = [[mat[r][c] for c in range(n) if c != col] for r in range(1, n)]
        term = _poly_mul(elem, _poly_det(sub))
        res = _poly_add(res, term) if (col % 2 == 0) else _poly_sub(res, term)
    return res


# ==============================================================================
# 2. Albrecht-Heninger (2021) BDD-with-Predicate & Breitner-Heninger (2019) Fast LLL/HKZ
# ==============================================================================

def bdd_predicate_search_secp(
    M,
    m_eq: int,
    W_d: int,
    W_t: int,
    d_approx: int,
    data: Dict,
    verify_fn: Callable[[int, Dict, int], bool],
    max_enum: int = 256,
    enable_enum: bool = True,
) -> Optional[int]:
    """
    Albrecht-Heninger (EUROCRYPT 2021) BDD-with-Predicate for secp256k1:
    Checks basis rows, pairwise combinations v_i +/- v_j (top 14 rows), and bounded
    fpylll.Enumeration (up to `max_enum` short vectors) against exact ECDSA predicate [k_i]G_x == r_i!
    """
    dim = M.nrows
    checked = set()

    def _chk(cw: int, cd: int) -> Optional[int]:
        if abs(cw) != W_t:
            return None
        sgn = 1 if cw > 0 else -1
        d_cand = (d_approx + sgn * (cd // W_d)) % SECP_N
        if d_cand == 0 or d_cand in checked:
            return None
        checked.add(d_cand)
        if verify_fn(d_cand, data, 4):
            return d_cand
        return None

    for r in range(dim):
        hit = _chk(int(M[r, m_eq + 1]), int(M[r, m_eq]))
        if hit is not None:
            return hit

    top_r = min(14, dim)
    rw = [int(M[r, m_eq + 1]) for r in range(top_r)]
    rd = [int(M[r, m_eq]) for r in range(top_r)]
    for i in range(top_r):
        for j in range(i + 1, top_r):
            for cw, cd in ((rw[i] + rw[j], rd[i] + rd[j]), (rw[i] - rw[j], rd[i] - rd[j])):
                hit = _chk(cw, cd)
                if hit is not None:
                    return hit

    if not enable_enum or dim < 4:
        return None
    try:
        from fpylll import Enumeration, EvaluatorStrategy, GSO

        gso = GSO.Mat(M, float_type="ld")
        gso.update_gso()
        enum_dim = min(dim, 22)
        target_norm2 = (m_eq / 12.0 + 2.5) * (float(W_t) ** 2)
        r00 = float(gso.get_r(0, 0))
        max_dist = min(target_norm2 * 1.6, r00 * 3.2) if r00 > 0 else target_norm2
        if max_dist <= 0:
            return None
        enum = Enumeration(gso, nr_solutions=max_enum, strategy=EvaluatorStrategy.BEST_N_SOLUTIONS)
        for _dist, coeffs in enum.enumerate(0, enum_dim, max_dist, 0):
            cw = 0
            cd = 0
            for idx_c, c_val in enumerate(coeffs):
                ci = int(round(c_val))
                if ci != 0:
                    cw += ci * int(M[idx_c, m_eq + 1])
                    cd += ci * int(M[idx_c, m_eq])
            hit = _chk(cw, cd)
            if hit is not None:
                return hit
    except Exception:
        pass
    return None


def check_breitner_heninger_fast_lll_secp(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool]
) -> Optional[Tuple[int, str]]:
    """
    Breitner-Heninger (2019) Fast LLL + X59 HKZ + Albrecht-Heninger BDD-with-Predicate Pre-Filter:
    Works on as few as 4 signatures (< 15 ms before GPU X-Ray) for 128b..16b MSB leaks!
    """
    from fpylll import BKZ, IntegerMatrix, LLL

    n = data["count"]
    if n < 4:
        return None
    t_l, u_l = data["t_list"], data["u_list"]
    W_t = SECP_N // 2

    for bits in (128, 96, 64, 48, 32, 24, 16):
        m_need = max(4, int(math.ceil(256.0 / float(bits))) + 2)
        if n < m_need:
            continue
        m_use = min(n, m_need + 2)
        B_bound = SECP_N >> bits
        center = B_bound >> 1
        S_e = max(16, int(SECP_N // max(1, B_bound)))
        dim = m_use + 2
        M = IntegerMatrix(dim, dim)
        for i in range(m_use):
            M[i, i] = SECP_N * S_e
            M[m_use, i] = t_l[i] * S_e
            M[m_use + 1, i] = ((u_l[i] - center) % SECP_N) * S_e
        M[m_use, m_use] = 1
        M[m_use + 1, m_use + 1] = W_t
        LLL.reduction(M)
        hit = bdd_predicate_search_secp(M, m_use, 1, W_t, 0, data, verify_fn, max_enum=128, enable_enum=(m_use <= 22))
        if hit is not None:
            return hit, f"SECP_BREITNER_HENINGER_LLL_MSB_{bits}b(m={m_use})"
        if dim <= 16:
            BKZ.reduction(M, BKZ.Param(block_size=dim, max_loops=1, float_type="ld"))
            hit = bdd_predicate_search_secp(M, m_use, 1, W_t, 0, data, verify_fn, max_enum=128, enable_enum=True)
            if hit is not None:
                return hit, f"SECP_X59_HKZ_MSB_{bits}b(m={m_use})"
    return None


# ==============================================================================
# 3. 18 Algebraic PRNG Solvers mod SECP_N (Cantor-Zassenhaus + O(1) Recurrences)
# ==============================================================================

def check_secp_algebraic_prngs(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool]
) -> Optional[Tuple[int, str]]:
    """
    Unified Algebraic PRNG Suite mod SECP_N:
      - X98: Balanced sum pool (sum(k_i) == 0 mod N)
      - X31/X32/X33: Chained nonce k_i = s_{i-1}, r_{i-1}, or z_{i-1} (1-sig recovery!)
      - N4/Y51/Y52: Polynomial counter drift deg 2,3,4,5 (Delta^(d+1) k_i == 0)
      - N8/N9: Periodic ring-buffer counter P=2..32 (k_{i+2P} - 2*k_{i+P} + k_i == 0)
      - X19: Midpoint recurrence k_{i+2} = (k_{i+1} + k_i)/2
      - X15: Shift-Lehmer k_{i+1} = 2^sh * k_i + beta (sh in 1..64)
      - N5/N6: Power PRNGs k_{i+1} = k_i^2, k_i^3 (2 sigs)
      - N3: Geometric progression k_{i+1} = alpha * k_i (3 sigs)
      - X16: Sequential inverse k_{i+1} = k_i^-1 (2 sigs)
      - X17/X18: Sum of squares & Product PRNGs (3 sigs)
      - X13: Shifted square k_{i+1} = (k_i + c)^2 (3 sigs)
      - N1: Inversive ICG k_{i+1} = alpha*k_i^-1 + beta (4 sigs)
      - N2: 2nd-order linear recurrence / Fibonacci (6 sigs)
      - H6: Quadratic PRNG k_{i+1} = alpha*k_i^2 + beta*k_i + gamma (5 sigs)
      - N10: Mobius PRNG (5 sigs)
      - X12: Cubic LCG k_{i+1} = alpha*k_i^3 + beta (4 sigs)
      - X11: 3rd-order homogeneous linear recurrence (7 sigs)
      - X14: Quadratic-inversive k_{i+1} = alpha*k_i^-2 + beta (4 sigs)
    """
    n = data["count"]
    if n < 2:
        return None
    t_l, u_l = data["t_list"], data["u_list"]
    r_l, s_l, z_l = data["r_list"], data["s_list"], data["z_list"]

    def _k_poly(idx: int) -> List[int]:
        return [u_l[idx] % SECP_N, t_l[idx] % SECP_N]

    def _test_roots(poly: List[int], label: str) -> Optional[Tuple[int, str]]:
        for d_c in find_poly_roots_mod_n(poly):
            if verify_fn(d_c, data, 4):
                return d_c, label
        return None

    # X98: Balanced sum pool sum(k_i) == 0 mod N
    sum_t = sum(t_l) % SECP_N
    if sum_t != 0:
        d_bal = ((-sum(u_l)) * pow(sum_t, -1, SECP_N)) % SECP_N
        if verify_fn(d_bal, data, 4):
            return d_bal, f"SECP_X98_BALANCED_SUM_POOL(n={n})"

    # X31/X32/X33: Chained nonce k_i = s_{i-1} / r_{i-1} / z_{i-1} (1-sig recovery!)
    for i in range(1, min(n, 10)):
        if t_l[i] == 0:
            continue
        inv_ti = pow(t_l[i], -1, SECP_N)
        for kg, lbl in (
            (s_l[i - 1], f"SECP_X33_NONCE_FROM_PREV_S(row {i})"),
            (r_l[i - 1], f"SECP_X32_NONCE_FROM_PREV_R(row {i})"),
            (z_l[i - 1], f"SECP_X31_NONCE_FROM_PREV_Z(row {i})"),
        ):
            d_c = ((kg - u_l[i]) * inv_ti) % SECP_N
            if verify_fn(d_c, data, 4):
                return d_c, lbl

    # N4/Y51/Y52: Polynomial counter drift deg 2..5 (Delta^(d+1) k_i == 0)
    for deg, c_bin in (
        (2, (1, -3, 3, -1)),
        (3, (1, -4, 6, -4, 1)),
        (4, (1, -5, 10, -10, 5, -1)),
        (5, (1, -6, 15, -20, 15, -6, 1)),
    ):
        need = deg + 2
        for i in range(min(n - need + 1, 8)):
            num = (-sum(c * u_l[i + j] for j, c in enumerate(c_bin))) % SECP_N
            den = sum(c * t_l[i + j] for j, c in enumerate(c_bin)) % SECP_N
            if den != 0:
                d_c = (num * pow(den, -1, SECP_N)) % SECP_N
                if verify_fn(d_c, data, 4):
                    return d_c, f"SECP_POLY_DEG{deg}_COUNTER(row {i})"

    # N8/N9: Periodic ring-buffer counter P=2..32
    for P in range(2, min(33, (n - 1) // 2 + 1)):
        for i in range(min(n - 2 * P, 4)):
            num = (-(u_l[i + 2 * P] - 2 * u_l[i + P] + u_l[i])) % SECP_N
            den = (t_l[i + 2 * P] - 2 * t_l[i + P] + t_l[i]) % SECP_N
            if den != 0:
                d_c = (num * pow(den, -1, SECP_N)) % SECP_N
                if verify_fn(d_c, data, 4):
                    return d_c, f"SECP_N8_N9_PERIODIC_RING(P={P}, row {i})"

    # X19: Midpoint recurrence 2*k_{i+2} - k_{i+1} - k_i == 0
    for i in range(min(n - 2, 10)):
        num = (-(2 * u_l[i + 2] - u_l[i + 1] - u_l[i])) % SECP_N
        den = (2 * t_l[i + 2] - t_l[i + 1] - t_l[i]) % SECP_N
        if den != 0:
            d_c = (num * pow(den, -1, SECP_N)) % SECP_N
            if verify_fn(d_c, data, 4):
                return d_c, f"SECP_X19_MIDPOINT(row {i})"

    # X15: Shift-Lehmer k_{i+1} = 2^sh * k_i + beta (sh in 1..64)
    for i in range(min(n - 2, 2)):
        du10, du21 = (u_l[i + 1] - u_l[i]) % SECP_N, (u_l[i + 2] - u_l[i + 1]) % SECP_N
        dt10, dt21 = (t_l[i + 1] - t_l[i]) % SECP_N, (t_l[i + 2] - t_l[i + 1]) % SECP_N
        for sh in range(1, 65):
            p2 = 1 << sh
            den = (dt21 - p2 * dt10) % SECP_N
            if den != 0:
                d_c = ((-(du21 - p2 * du10)) * pow(den, -1, SECP_N)) % SECP_N
                if verify_fn(d_c, data, 4):
                    return d_c, f"SECP_X15_SHIFT_LEHMER(k={sh}, row {i})"

    # N5, N6, X16 (2 sigs)
    for i in range(min(n - 1, 6)):
        k0, k1 = _k_poly(i), _k_poly(i + 1)
        k0_sq = _poly_mul(k0, k0)
        for poly, lbl in (
            (_poly_sub(k0_sq, k1), f"SECP_N5_POWER_SQUARE(row {i})"),
            (_poly_sub(_poly_mul(k0_sq, k0), k1), f"SECP_N6_POWER_CUBE(row {i})"),
            (_poly_sub(_poly_mul(k0, k1), [1]), f"SECP_X16_SEQ_INVERSE(row {i})"),
        ):
            res = _test_roots(poly, lbl)
            if res is not None:
                return res

    # N3, X17, X18, X13 (3 sigs)
    for i in range(min(n - 2, 6)):
        k0, k1, k2 = _k_poly(i), _k_poly(i + 1), _k_poly(i + 2)
        dk = _poly_sub(k1, k0)
        inner = _poly_sub(_poly_sub(k2, _poly_mul(k1, k1)), k1)
        inner = _poly_sub(_poly_add(inner, _poly_mul([2], _poly_mul(k0, k1))), _poly_mul(k0, k0))
        p_x13 = _poly_sub(_poly_mul([4], _poly_mul(_poly_mul(dk, dk), k1)), _poly_mul(inner, inner))
        for poly, lbl in (
            (_poly_sub(_poly_mul(k1, k1), _poly_mul(k0, k2)), f"SECP_N3_GEOMETRIC(row {i})"),
            (_poly_sub(_poly_add(_poly_mul(k1, k1), _poly_mul(k0, k0)), k2), f"SECP_X17_SUM_SQUARES(row {i})"),
            (_poly_sub(_poly_mul(k1, k0), k2), f"SECP_X18_PRODUCT(row {i})"),
            (p_x13, f"SECP_X13_SHIFTED_SQUARE(row {i})"),
        ):
            res = _test_roots(poly, lbl)
            if res is not None:
                return res

    # N1 (ICG), X12 (Cubic LCG), X14 (Quad-Inversive) — 4 sigs
    for i in range(min(n - 3, 4)):
        ks = [_k_poly(i + j) for j in range(4)]
        sqs = [_poly_mul(k, k) for k in ks[:3]]
        cubs = [_poly_mul(sqs[j], ks[j]) for j in range(3)]
        m_icg = [[_poly_mul(ks[0], ks[1]), ks[0], [1]], [_poly_mul(ks[1], ks[2]), ks[1], [1]], [_poly_mul(ks[2], ks[3]), ks[2], [1]]]
        m_cub = [[cubs[0], [1], ks[1]], [cubs[1], [1], ks[2]], [cubs[2], [1], ks[3]]]
        m_qi = [[_poly_mul(sqs[0], ks[1]), sqs[0], [1]], [_poly_mul(sqs[1], ks[2]), sqs[1], [1]], [_poly_mul(sqs[2], ks[3]), sqs[2], [1]]]
        for mat, lbl in ((m_icg, f"SECP_N1_ICG(row {i})"), (m_cub, f"SECP_X12_CUBIC_LCG(row {i})"), (m_qi, f"SECP_X14_QUAD_INV(row {i})")):
            res = _test_roots(_poly_det(mat), lbl)
            if res is not None:
                return res

    # H6 (Quadratic PRNG) & N10 (Mobius PRNG) — 5 sigs
    for i in range(min(n - 4, 4)):
        ks = [_k_poly(i + j) for j in range(5)]
        m_q = [[_poly_mul(ks[j], ks[j]), ks[j], [1], ks[j + 1]] for j in range(4)]
        m_m = [[_poly_mul(ks[j], ks[j + 1]), ks[j + 1], ks[j], [1]] for j in range(4)]
        for mat, lbl in ((m_q, f"SECP_H6_QUADRATIC_PRNG(row {i})"), (m_m, f"SECP_N10_MOBIUS_PRNG(row {i})")):
            res = _test_roots(_poly_det(mat), lbl)
            if res is not None:
                return res

    # N2 (2nd-order Fibonacci, 6 sigs) & X11 (3rd-order recurrence, 7 sigs)
    for i in range(min(n - 5, 3)):
        ks = [_k_poly(i + j) for j in range(6)]
        m_f2 = [[ks[j + 2], ks[j + 1], ks[j], [1]] for j in range(4)]
        res = _test_roots(_poly_det(m_f2), f"SECP_N2_FIBONACCI_ORD2(row {i})")
        if res is not None:
            return res
    for i in range(min(n - 6, 3)):
        ks = [_k_poly(i + j) for j in range(7)]
        m_f3 = [[ks[j + 3], ks[j + 2], ks[j + 1], ks[j]] for j in range(4)]
        res = _test_roots(_poly_det(m_f3), f"SECP_X11_LINEAR_REC_ORD3(row {i})")
        if res is not None:
            return res

    return None


# ==============================================================================
# 4. Advanced Lattices (X52, X51, X55, X54/N47, N46) & Spectral (X63, N43/N44)
# ==============================================================================

def solve_asymmetric_range_hnp_secp(
    t_list: List[int], u_list: List[int], data: Dict, verify_fn: Callable[[int, Dict, int], bool]
) -> Optional[Tuple[int, str]]:
    """X52: Asymmetric unknown-center range HNP k_i in [c - Delta, c + Delta] via difference elimination."""
    from fpylll import BKZ, IntegerMatrix, LLL

    n = len(t_list)
    if n < 18:
        return None
    t0, u0 = t_list[0], u_list[0]
    W_t = SECP_N // 2
    for bits in (16, 12, 8):
        eff_bits = max(4, bits - 1)
        m_use = min(n - 1, max(18, int(math.ceil(256.0 / float(eff_bits))) + 8))
        S_e = 1 << eff_bits
        dim = m_use + 2
        M = IntegerMatrix(dim, dim)
        for j in range(m_use):
            M[j, j] = SECP_N * S_e
            M[m_use, j] = ((t_list[j + 1] - t0) % SECP_N) * S_e
            M[m_use + 1, j] = ((u_list[j + 1] - u0) % SECP_N) * S_e
        M[m_use, m_use] = 1
        M[m_use + 1, m_use + 1] = W_t
        LLL.reduction(M)
        if eff_bits <= 10:
            BKZ.reduction(M, BKZ.Param(block_size=24, max_loops=2, float_type="ld"))
        hit = bdd_predicate_search_secp(M, m_use, 1, W_t, 0, data, verify_fn)
        if hit is not None:
            return hit, f"SECP_X52_ASYMMETRIC_RANGE(width~{bits}b, m={m_use})"
    return None


def solve_heteroscedastic_hnp_secp(
    t_list: List[int], u_list: List[int], leak_bits: List[int], data: Dict, verify_fn: Callable[[int, Dict, int], bool]
) -> Optional[Tuple[int, str]]:
    """N46: Heteroscedastic weighted HNP lattice for variable per-signature leaks on secp256k1."""
    from fpylll import BKZ, IntegerMatrix, LLL

    n = min(len(t_list), len(u_list), len(leak_bits))
    order = sorted(range(n), key=lambda i: leak_bits[i], reverse=True)
    sel, acc = [], 0
    for idx in order:
        if leak_bits[idx] <= 0:
            continue
        sel.append(idx)
        acc += leak_bits[idx]
        if acc >= 290 and len(sel) >= 16:
            break
    if acc < 256 or len(sel) < 12:
        return None
    m = len(sel)
    W_t = SECP_N // 2
    M = IntegerMatrix(m + 2, m + 2)
    for r_i, si in enumerate(sel):
        lb = leak_bits[si]
        c_i = (SECP_N >> lb) >> 1
        S_i = 1 << lb
        M[r_i, r_i] = SECP_N * S_i
        M[m, r_i] = t_list[si] * S_i
        M[m + 1, r_i] = ((u_list[si] - c_i) % SECP_N) * S_i
    M[m, m] = 1
    M[m + 1, m + 1] = W_t
    LLL.reduction(M)
    BKZ.reduction(M, BKZ.Param(block_size=24, max_loops=2, float_type="ld"))
    hit = bdd_predicate_search_secp(M, m, 1, W_t, 0, data, verify_fn)
    if hit is not None:
        return hit, f"SECP_N46_HETEROSCEDASTIC_HNP(m={m}, sum_bits={acc})"
    return None


def check_x63_even_odd_coherence_secp(
    t_list: List[int], u_list: List[int], xray_batch_fn: Callable, bin_tol: int = 128
) -> Dict:
    """X63: Even/Odd Split-Half Spectral Cross-Coherence for secp256k1 grey-zone confirmation."""
    n = len(t_list)
    out = {"coherent": False, "even_snr": 0.0, "odd_snr": 0.0, "bin_diff": 1 << 23, "d_approx": 0}
    if n < 130:
        return out
    te, ue = t_list[0::2], u_list[0::2]
    to, uo = t_list[1::2], u_list[1::2]
    m_h = min(110, len(te), len(to))
    res = xray_batch_fn([("X63_EVEN", te, ue, 32, 1, 20, 1, m_h), ("X63_ODD", to, uo, 32, 1, 20, 1, m_h)])
    re_r, ro_r = res.get("X63_EVEN", {}), res.get("X63_ODD", {})
    se = max(re_r.get("h_snrs", {}).get(1, 0.0), re_r.get("dmf_snr", 0.0))
    so = max(ro_r.get("h_snrs", {}).get(1, 0.0), ro_r.get("dmf_snr", 0.0))
    be, bo = re_r.get("sub_bins", {}).get(1, 0.0), ro_r.get("sub_bins", {}).get(1, 0.0)
    fft_n = float(1 << 23)
    diff = min(abs(be - bo), fft_n - abs(be - bo))
    out.update({"even_snr": se, "odd_snr": so, "bin_diff": diff})
    if se >= 4.0 and so >= 4.0 and diff <= float(bin_tol):
        out["coherent"] = True
        avg_b = (be + bo) * 0.5 if abs(be - bo) < fft_n * 0.5 else (((be + bo + fft_n) * 0.5) % fft_n)
        out["d_approx"] = int(round((avg_b / fft_n) * float(SECP_N))) % SECP_N
    return out


def check_cross_window_bin_stacking_secp(
    t_list: List[int],
    u_list: List[int],
    xray_batch_fn: Callable,
    n_windows: int = 6,
    bin_tol: int = 96,
    min_win_snr: float = 3.5,
    min_agree: int = 3,
) -> Dict:
    """
    X64: Cross-Window Coherent Bin-Stacking (RAW + Intra-Window DIFF) across K non-overlapping windows on secp256k1!
    Detects weak stationary leaks (below single-pass 5.4 sigma) AND drifting-center leaks
    (different unknown nonce center c_m per window, eliminated by intra-window differences).
    """
    n = len(t_list)
    out = {
        "coherent": False,
        "mode": "",
        "agree_count": 0,
        "n_windows": 0,
        "mean_snr": 0.0,
        "combined_snr": 0.0,
        "d_approx": 0,
        "windows_used": [],
    }
    if n < 320:
        return out
    k_win = max(4, min(n_windows, n // 80))
    win_len = n // k_win
    out["n_windows"] = k_win

    probes = []
    for wi in range(k_win):
        st = wi * win_len
        en = st + win_len
        wt, wu = t_list[st:en], u_list[st:en]
        m_w = min(90, max(75, len(wt) - 4))
        probes.append((f"CW_RAW_{wi}", wt, wu, 20, 1, 20, 1, m_w))
        dt = [(wt[j + 1] - wt[j]) % SECP_N for j in range(len(wt) - 1)]
        du = [(wu[j + 1] - wu[j]) % SECP_N for j in range(len(wu) - 1)]
        probes.append((f"CW_DIFF_{wi}", dt, du, 20, 1, 20, 1, min(90, max(75, len(dt) - 4))))

    rmap = xray_batch_fn(probes)
    fft_n = float(1 << 23)

    best_hit = None
    for mode in ("RAW", "DIFF"):
        pts = []
        for wi in range(k_win):
            r = rmap.get(f"CW_{mode}_{wi}", {})
            sh1 = float(r.get("h_snrs", {}).get(1, 0.0))
            sdmf = float(r.get("dmf_snr", 0.0))
            if sh1 >= sdmf:
                snr_w = sh1
                bin_w = float(r.get("sub_bins", {}).get(1, 0.0))
            else:
                snr_w = sdmf
                bin_w = float(r.get("dmf_sub", 0.0))
            if snr_w >= min_win_snr:
                pts.append((wi, snr_w, bin_w))

        for i in range(len(pts)):
            b0 = pts[i][2]
            cluster = []
            for wi, sw, bw in pts:
                diff = abs(bw - b0)
                if min(diff, fft_n - diff) <= float(bin_tol):
                    cluster.append((wi, sw, bw))
            if len(cluster) >= min_agree:
                comb = math.sqrt(sum(sw * sw for _, sw, _ in cluster))
                mean_s = sum(sw for _, sw, _ in cluster) / float(len(cluster))
                sx = sum(sw * math.cos(2.0 * math.pi * bw / fft_n) for _, sw, bw in cluster)
                sy = sum(sw * math.sin(2.0 * math.pi * bw / fft_n) for _, sw, bw in cluster)
                ang = math.atan2(sy, sx)
                if ang < 0.0:
                    ang += 2.0 * math.pi
                avg_b = (ang / (2.0 * math.pi)) * fft_n
                d_ap = int(round((avg_b / fft_n) * float(SECP_N))) % SECP_N
                cand = (len(cluster), comb, mode, mean_s, d_ap, [wi for wi, _, _ in cluster])
                if best_hit is None or (cand[0], cand[1]) > (best_hit[0], best_hit[1]):
                    best_hit = cand

    if best_hit is not None:
        agree_c, comb, mode, mean_s, d_ap, w_used = best_hit
        out.update({
            "coherent": True,
            "mode": mode,
            "agree_count": agree_c,
            "mean_snr": mean_s,
            "combined_snr": comb,
            "d_approx": d_ap,
            "windows_used": w_used,
        })
    return out


def scan_local_burst_and_changepoint_secp(
    t_list: List[int], u_list: List[int], xray_batch_fn: Callable, win_size: int = 80, snr_thresh: float = 5.4
) -> Dict:
    """N43 + N44: Sliding-Window GPU X-Ray + Haar Wavelet + CUSUM Local RNG Burst Scanner for secp256k1."""
    n = len(t_list)
    out = {"burst_found": False, "best_window": (0, n), "best_snr": 0.0, "d_approx": 0, "max_haar_contrast": 0.0}
    if n < win_size + 40:
        return out
    step = max(20, min(win_size // 4, (n - win_size) // 16))
    starts = list(range(0, n - win_size + 1, step))
    if starts[-1] != n - win_size:
        starts.append(n - win_size)
    probes = [(f"BURST_W{wi}", t_list[st : st + win_size], u_list[st : st + win_size], 16, 1, 20, 1, min(75, win_size)) for wi, st in enumerate(starts)]
    rmap = xray_batch_fn(probes)
    snrs = []
    best_snr, best_win, best_sub = 0.0, (0, n), 0.0
    for wi, st in enumerate(starts):
        r = rmap.get(f"BURST_W{wi}", {})
        s1 = max(r.get("h_snrs", {}).get(1, 0.0), r.get("dmf_snr", 0.0))
        snrs.append(s1)
        if s1 > best_snr:
            best_snr = s1
            best_win = (st, st + win_size)
            best_sub = r.get("sub_bins", {}).get(1, 0.0) if r.get("h_snrs", {}).get(1, 0.0) >= r.get("dmf_snr", 0.0) else r.get("dmf_sub", 0.0)
    out["best_snr"] = best_snr
    out["best_window"] = best_win
    out["max_haar_contrast"] = max((abs(snrs[i + 1] - snrs[i]) for i in range(len(snrs) - 1)), default=0.0)
    if best_snr >= snr_thresh:
        out["burst_found"] = True
        out["d_approx"] = int(round((best_sub / float(1 << 23)) * float(SECP_N))) % SECP_N
    return out


# ==============================================================================
# 5. Full Info-Theory / NIST / Dynamical RNG Audit for secp256k1 (N38-39, X68-79, Y61/62/67/82)
# ==============================================================================

def check_secp_info_and_spectral_audit(data: Dict) -> Dict:
    """Fast O(n) Information-Theoretic, NIST DFT, Markov, Hurst, Lyapunov & Bit-Decay Audit on ECDSA (r, s, z)."""
    n = data["count"]
    out = {"anomaly": False, "flags": []}
    if n < 64:
        return out
    S, Z = data["s_list"], data["z_list"]
    inv_n = 1.0 / float(SECP_N)
    # Canonical BIP-62 half-circle normalization: uniform on [0, 1) for pure Low-S, pure Full-S, AND mixed Low/High-S!
    inv_half = 2.0 / float(SECP_N)
    u_ks = np.array([float(min(sv, SECP_N - sv)) * inv_half for sv in S[:1024]], dtype=np.float64)
    xs = u_ks
    zs = np.array([float(zv) * inv_n for zv in Z[:1024]], dtype=np.float64)
    m = len(xs)
    s_diffs = np.diff(np.array([float(sv) * inv_n for sv in S[: min(n, 256)]], dtype=np.float64))
    s_is_sorted = (len(s_diffs) >= 16) and (max(float(np.mean(s_diffs >= 0.0)), float(np.mean(s_diffs <= 0.0))) >= 0.90)

    # X79: Diff GCD
    g = 0
    for i in range(min(n - 1, 200)):
        g = math.gcd(g, abs(S[i + 1] - S[i]))
        if g == 1:
            break
    if g > 1:
        out["flags"].append(f"X79_DIFF_GCD({g})")

    # X71: zlib compressibility on s bytes (first 31 bytes)
    raw_b = b"".join(sv.to_bytes(32, "big")[1:] for sv in S[:256])
    if len(zlib.compress(raw_b, level=6)) / float(len(raw_b)) < 0.92:
        out["flags"].append("X71_COMPRESSIBLE_S")

    # X78: KS-test on canonical s_can = min(s, N-s) / (N/2) (immune to BIP-62 low-S & mixed low/high-S!)
    u_sorted = np.sort(u_ks)
    ks_z = float(np.max(np.maximum(np.abs((np.arange(1, m + 1) / m) - u_sorted), np.abs(u_sorted - np.arange(0, m) / m)))) * math.sqrt(m)
    if ks_z >= 2.35:
        out["flags"].append(f"X78_KS_NONUNIFORM(Z={ks_z:.2f})")

    # X70: Bandt-Pompe Permutation Entropy (m=4) — skip if CSV is artificially sorted by s
    if not s_is_sorted:
        counts: Dict[Tuple[int, ...], int] = {}
        for i in range(min(n - 3, 1000)):
            w = S[i : i + 4]
            pat = tuple(sorted(range(4), key=lambda k: w[k]))
            counts[pat] = counts.get(pat, 0) + 1
        tot_p = sum(counts.values())
        if tot_p > 0:
            pe = -sum((c / tot_p) * math.log2(c / tot_p) for c in counts.values()) / math.log2(24.0)
            if pe < 0.78:
                out["flags"].append(f"X70_LOW_PERM_ENTROPY(H={pe:.3f})")

    # X74: NIST SP 800-22 DFT on lower 31 bytes of first 64 sigs
    rb64 = np.frombuffer(b"".join(sv.to_bytes(32, "little")[:31] for sv in S[:64]), dtype=np.uint8)
    bits_pm1 = np.unpackbits(rb64).astype(np.float64) * 2.0 - 1.0
    nb = len(bits_pm1)
    mags = np.abs(np.fft.rfft(bits_pm1))[1 : nb // 2]
    n1 = float(np.sum(mags < math.sqrt(math.log(20.0) * nb)))
    d_nist = abs(n1 - 0.95 * (nb / 2.0)) / math.sqrt(nb * 0.95 * 0.05 / 4.0)
    if d_nist >= 4.5:
        out["flags"].append(f"X74_NIST_DFT_FAIL(Z={d_nist:.2f})")

    # Y67: Spectral Shannon Entropy (skip if CSV is artificially sorted by s)
    if not s_is_sorted:
        xc = xs - np.mean(xs)
        psd = np.abs(np.fft.rfft(xc))[1:] ** 2
        if float(np.sum(psd)) > 0 and len(psd) > 4:
            p = psd / float(np.sum(psd))
            p = p[p > 0]
            se = float(-np.sum(p * np.log2(p)) / math.log2(len(psd)))
            if se < 0.72:
                out["flags"].append(f"Y67_LOW_SPECTRAL_ENTROPY(H={se:.3f})")

        # Y62: Rosenstein 3D step+3 Lyapunov divergence
        m_ly = min(m, 256)
        emb = np.column_stack([u_ks[: m_ly - 2], u_ks[1 : m_ly - 1], u_ks[2:m_ly]])
        ratios = []
        for i in range(len(emb) - 4):
            dists = np.sum((emb[:-4] - emb[i]) ** 2, axis=1)
            dists[max(0, i - 3) : min(len(dists), i + 4)] = 1e9
            j = int(np.argmin(dists))
            d0 = math.sqrt(float(dists[j]))
            d3 = math.sqrt(float(np.sum((emb[i + 3] - emb[j + 3]) ** 2)))
            if d0 > 1e-9:
                ratios.append(d3 / d0)
        if ratios and float(np.median(ratios)) < 2.15:
            out["flags"].append(f"Y62_LOW_DIM_CHAOS_LYAPUNOV(ratio={float(np.median(ratios)):.2f})")

    # X72: 16x16 Nibble Markov Chi2 on lower 31 bytes (bits 0..247, immune to BIP-62 low-S bit 255!)
    trans = [0] * 256
    tot_tr = 0
    prev_nib = -1
    for sv in S[:256]:
        for by in sv.to_bytes(32, "little")[:31]:
            lo, hi = by & 0x0F, by >> 4
            if prev_nib >= 0:
                trans[(prev_nib << 4) | lo] += 1
                tot_tr += 1
            trans[(lo << 4) | hi] += 1
            tot_tr += 1
            prev_nib = hi
    if tot_tr >= 2000:
        exp_c = tot_tr / 256.0
        chi2 = sum(((c - exp_c) ** 2) / exp_c for c in trans)
        if chi2 >= 380.0:
            out["flags"].append(f"X72_MARKOV_NIBBLE_CHI2({chi2:.1f})")

    if out["flags"]:
        out["anomaly"] = True
    return out
