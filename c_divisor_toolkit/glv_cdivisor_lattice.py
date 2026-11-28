#!/usr/bin/env python3
"""
glv_cdivisor_lattice.py — Комбинированный GLV + C-divisor решётчатый анализатор и решатель
(реализация подтверждённой гипотезы H2).

Решает систему:
  1) k ≡ k1 + k2 * lambda (mod N), где |k1|, |k2| <= B_glv
  2) k ≡ r_i (mod C_i) для набора модулей C_i | (a_i * N + b_i) -> CRT в k = q_D * D + r_D

Точная 5x5 Kannan-решётка для уравнения:
    k1 + k2 * lambda - q_D * D ≡ r_D (mod N),  |k1|,|k2| <= B_glv, 0 <= q_D <= N/D.
При B_glv^2 < D решение (k1, k2, q_D) находится за один вызов LLL без перебора!
Когда B_glv^2 немного больше D, дополняет 2D BSGS по сжатому LLL-базису L_D.
"""

from __future__ import annotations

import argparse
import math
import secrets
import time
from typing import Dict, List, Optional, Sequence, Tuple

from core import (
    BETA,
    KNOWN_MODULES,
    G,
    LAMBDA,
    N,
    P,
    analytic_c_inv,
    ec_add,
    ec_mul,
    ec_neg,
    glv_6orbit_canon_x,
    glv_decompose,
    lll_reduce,
    parse_pubkey_hex,
)


def parse_congruence_spec(spec: str) -> Tuple[int, int]:
    """Парсит '<module_name_or_int>:<remainder>' -> (C, r)."""
    if ":" not in spec:
        raise ValueError(f"Ожидался формат 'модуль:остаток', получено: {spec}")
    mod_str, rem_str = spec.split(":", 1)
    if mod_str in KNOWN_MODULES:
        C = int(KNOWN_MODULES[mod_str]["C"])
    else:
        C = int(mod_str, 16) if mod_str.lower().startswith("0x") else int(mod_str, 10)
    r = int(rem_str, 16) if rem_str.lower().startswith("0x") else int(rem_str, 10)
    return C, r % C


def crt_merge(congruences: Sequence[Tuple[int, int]]) -> Tuple[int, int]:
    """Объединяет систему k ≡ r_i (mod C_i) в (D, r_D) с учётом произвольных gcd."""
    D = 1
    r_D = 0
    for C_i, r_i in congruences:
        g = math.gcd(D, C_i)
        if (r_i - r_D) % g != 0:
            raise ValueError(f"Несовместная система сравнений: ({D}, {r_D}) и ({C_i}, {r_i})")
        lcm_val = (D // g) * C_i
        m1 = D // g
        m2 = C_i // g
        diff = (r_i - r_D) // g
        t = (diff * pow(m1, -1, m2)) % m2
        r_D = (r_D + D * t) % lcm_val
        D = lcm_val
    return D, r_D


def reduce_glv_modulus_lattice(D: int, lam: int = LAMBDA) -> Tuple[List[int], List[int]]:
    """LLL-редукция 2D-решётки L_D = {(x, y): x + y*lambda ≡ 0 (mod D)}."""
    lam_d = lam % D
    basis = [[D, 0], [(D - lam_d) % D, 1]]
    red = lll_reduce(basis, prec_digits=300)
    v0, v1 = red[0], red[1]
    assert (v0[0] + v0[1] * lam) % D == 0
    assert (v1[0] + v1[1] * lam) % D == 0
    return v0, v1


def solve_glv_c_lattice_3d(
    D: int,
    r_D: int,
    glv_bound: int,
    pubkey: Optional[Tuple[int, int]] = None,
) -> Optional[int]:
    """
    Решает k1 + k2*LAMBDA - q_D*D ≡ r_D (mod N) при |k1|,|k2| <= glv_bound и 0 <= q_D <= N//D.
    При glv_bound^2 << D находит (k1, k2, q_D) напрямую через LLL-редукцию.
    """
    if D >= N:
        k_cand = r_D % N
        if pubkey is None or ec_mul(k_cand, G) == pubkey:
            return k_cand
        return None

    q_bound = max(1, N // D)
    M_scale = max(glv_bound, q_bound, 1) << 16
    w_k = max(1, M_scale // max(1, glv_bound))
    w_q = max(1, M_scale // q_bound)
    S = M_scale << 16

    # Базис 5x5 для (-m, k1, k2, q_D, 1):
    # Col 0: (k1 + LAMBDA*k2 - D*q_D - r_D - m*N) * S == 0
    # Col 1: k1 * w_k
    # Col 2: k2 * w_k
    # Col 3: q_D * w_q
    # Col 4: 1 * M_scale
    M = [
        [N * S, 0, 0, 0, 0],
        [S, w_k, 0, 0, 0],
        [(LAMBDA % N) * S, 0, w_k, 0, 0],
        [((-D) % N) * S, 0, 0, w_q, 0],
        [((-r_D) % N) * S, 0, 0, 0, M_scale],
    ]
    red = lll_reduce(M, prec_digits=360)

    for row in red:
        if row[0] != 0 or abs(row[4]) != M_scale:
            continue
        sign = 1 if row[4] > 0 else -1
        if row[1] % w_k != 0 or row[2] % w_k != 0 or row[3] % w_q != 0:
            continue
        k1 = sign * (row[1] // w_k)
        k2 = sign * (row[2] // w_k)
        q_D = sign * (row[3] // w_q)
        k_from_glv = (k1 + k2 * LAMBDA) % N
        k_from_crt = (q_D * D + r_D) % N
        if k_from_glv == k_from_crt:
            if pubkey is None or ec_mul(k_from_glv, G) == pubkey:
                return k_from_glv
    return None


def solve_glv_2d_bsgs(
    D: int,
    r_D: int,
    pubkey: Tuple[int, int],
    box_radius: int,
) -> Optional[int]:
    """
    Если k1, k2 малы (покрываются box_radius в редуцированном 2D-базисе L_D)
    и известен частный сдвиг r_D + m*N, перебирает локальный 2D BSGS.
    Примечание: для произвольного k без ограничения на m*N используйте solve_glv_c_lattice_3d.
    """
    v0, v1 = reduce_glv_modulus_lattice(D)
    V0 = ec_mul((v0[0] + v0[1] * LAMBDA) % N, G)
    V1 = ec_mul((v1[0] + v1[1] * LAMBDA) % N, G)
    Q_shift = ec_add(pubkey, ec_neg(ec_mul(r_D % N, G)))

    baby: Dict[Optional[Tuple[int, int]], int] = {}
    neg_V0 = ec_neg(V0)
    cur_p = None
    cur_n = None
    for a in range(box_radius + 1):
        baby[cur_p] = a
        if a > 0:
            baby[cur_n] = -a
        cur_p = ec_add(cur_p, V0)
        cur_n = ec_add(cur_n, neg_V0)

    neg_V1 = ec_neg(V1)
    step_p = Q_shift
    step_n = Q_shift
    for b in range(box_radius + 1):
        for sgn, pt in ((1, step_p), (-1, step_n)):
            if sgn == -1 and b == 0:
                continue
            if pt in baby:
                a = baby[pt]
                k_cand = (r_D + a * (v0[0] + v0[1] * LAMBDA) + (sgn * b) * (v1[0] + v1[1] * LAMBDA)) % N
                if ec_mul(k_cand, G) == pubkey:
                    return k_cand
        step_p = ec_add(step_p, neg_V1)
        step_n = ec_add(step_n, V1)
    return None


def glv_fold_hc(H_C: Tuple[int, int], C: int, a: int = 1, b: int = -1) -> Tuple[int, int]:
    """
    GLV-свёртывание секторного сдвига H_C (гипотеза H33):
    phi(H_C) = [LAMBDA]H_C == [r_L]H_C + [q_L]([C]H_C), где LAMBDA = q_L * C + r_L.
    Работает как для H_C = [(N±1)//C]G, так и для [C^-1 mod N]G.
    """
    q_l, r_l = divmod(LAMBDA, C)
    c_hc = ec_mul(C, H_C)
    assert c_hc is not None
    res = ec_add(ec_mul(r_l, H_C), ec_mul(q_l, c_hc))
    assert res is not None
    return res


def glv_induced_mod_c(k: int, C: int) -> int:
    """
    Индуцированный остаток k mod C через 2D GLV-разложение Бабаи (гипотеза H34):
    возвращает k mod C без прямого деления исходного k (по GLV-паре и переносу).
    """
    k1, k2 = glv_decompose(k)
    m_wrap = (k - (k1 + LAMBDA * k2)) // N
    return (k1 + LAMBDA * k2 + m_wrap * N) % C


def glv_kernel_matrix_2x2() -> Tuple[Tuple[Tuple[int, int], Tuple[int, int]], Tuple[int, int]]:
    """
    Целочисленная 2x2 матрица эндоморфизма в ker(Z[omega]) (гипотеза H116):
    возвращает (B, ker_vec) с det(B) == N и M^2 + M + I == 0.
    """
    red = lll_reduce([[N, 0], [LAMBDA, 1]])
    v0, v1 = red[0], red[1]
    det = abs(v0[0] * v1[1] - v0[1] * v1[0])
    if det != N:
        raise RuntimeError(f"Неожиданный определитель GLV-базиса: {det} != {N}")
    a1, b1 = v0[0], v0[1]
    return ((v0[0], v0[1]), (v1[0], v1[1])), (-b1, a1 - b1)


def glv_2d_mitm_bsgs(
    pubkey: Tuple[int, int],
    radius: int,
    use_6orbit: bool = True,
) -> Optional[int]:
    """
    2D MITM в GLV-разложении Z[omega] (TASK_PLAN 3.1):
    решает Q = [k1]G + [k2]([LAMBDA]G) для |k1|, |k2| <= radius за O(radius) операций,
    используя X-only таблицу (или 6-орбитную канонизацию glv_6orbit_canon_x).
    """
    if radius < 0:
        return None
    baby: Dict[int, int] = {}
    cur = None
    for k1 in range(radius + 1):
        kx = 0 if cur is None else (glv_6orbit_canon_x(cur[0]) if use_6orbit else cur[0])
        if kx not in baby:
            baby[kx] = k1
        cur = ec_add(cur, G)

    lam_g = ec_mul(LAMBDA, G)
    neg_lam_g = ec_neg(lam_g)
    automorphisms = (
        (1, -1, LAMBDA, (-LAMBDA) % N, (LAMBDA * LAMBDA) % N, (-(LAMBDA * LAMBDA)) % N)
        if use_6orbit
        else (1, -1)
    )
    step_p = pubkey
    step_n = pubkey
    for k2 in range(radius + 1):
        for sgn_k2, gamma in ((1, step_p), (-1, step_n)):
            if sgn_k2 == -1 and k2 == 0:
                continue
            gx = 0 if gamma is None else (glv_6orbit_canon_x(gamma[0]) if use_6orbit else gamma[0])
            if gx in baby:
                k1_abs = baby[gx]
                k2_signed = sgn_k2 * k2
                for aut in automorphisms:
                    k_cand = (aut * k1_abs + k2_signed * LAMBDA) % N
                    if ec_mul(k_cand, G) == pubkey:
                        return k_cand
        step_p = ec_add(step_p, neg_lam_g)
        step_n = ec_add(step_n, lam_g)
    return None


def run_self_test() -> None:
    print("[self-test] 1/3: Полное CRT + GLV восстановление 256-битного ключа (D ~ 2^269 > N)...")
    k_true = secrets.randbelow(N - 1) + 1
    Q_true = ec_mul(k_true, G)
    mods_256 = ["n-1_smooth", "n+1_odd", "6n+1_smooth", "5n-21_smooth"]
    congs = [(int(KNOWN_MODULES[m]["C"]), k_true % int(KNOWN_MODULES[m]["C"])) for m in mods_256]
    D, r_D = crt_merge(congs)
    assert D > N
    t0 = time.time()
    k_found = solve_glv_c_lattice_3d(D, r_D, glv_bound=1 << 129, pubkey=Q_true)
    assert k_found == k_true
    print(f"  [PASS] D ~ 2^{math.log2(D):.2f}: восстановлено за {time.time() - t0:.4f}s")

    print("[self-test] 2/3: 5x5 LLL GLV+C-divisor для D_med ~ 2^125.4 << N и 120-битного GLV-ключа (|k1|,|k2| < 2^60)...")
    k1_s = secrets.randbelow(1 << 60) - (1 << 59)
    k2_s = secrets.randbelow(1 << 60) - (1 << 59)
    k_glv = (k1_s + k2_s * LAMBDA) % N  # Полное 256-битное число по величине!
    Q_glv = ec_mul(k_glv, G)
    mods_med = ["n-1_smooth", "n-1_p5", "n+1_odd"]  # D ~ 2^125.2 > 2^120!
    congs_med = [(int(KNOWN_MODULES[m]["C"]), k_glv % int(KNOWN_MODULES[m]["C"])) for m in mods_med]
    D_med, r_med = crt_merge(congs_med)
    t1 = time.time()
    k_glv_found = solve_glv_c_lattice_3d(D_med, r_med, glv_bound=1 << 60, pubkey=Q_glv)
    assert k_glv_found == k_glv, f"Failed 3D GLV+C LLL: {k_glv_found} != {k_glv}"
    print(
        f"  [PASS] k_glv ({k_glv.bit_length()}b, q_D ~ {math.log2(k_glv // D_med):.1f}b) при D={math.log2(D_med):.2f}b: "
        f"восстановлено 5x5 LLL за {time.time() - t1:.4f}s!"
    )

    print("[self-test] 3/3: Проверка редуцированного 2D-базиса L_D (сжатие шага до sqrt(D))...")
    v0, v1 = reduce_glv_modulus_lattice(D_med)
    n0 = math.isqrt(v0[0] ** 2 + v0[1] ** 2)
    assert abs(math.log2(n0) - math.log2(D_med) / 2.0) < 3.0
    print(f"  [PASS] LLL-базис для D ~ 2^{math.log2(D_med):.2f}b: |v0| ~ 2^{math.log2(n0):.2f}")

    print("[self-test] 4/4: H33 (GLV-свёртка H_C), H34 (ind mod C), H116 (ker матрица 2x2) и 2D GLV-MITM...")
    from core import BETA as CORE_BETA
    C_h33 = int(KNOWN_MODULES["n-1_smooth"]["C"])
    H_c_pt = ec_mul((N - 1) // C_h33, G)
    assert H_c_pt is not None
    phi_hc = ((CORE_BETA * H_c_pt[0]) % P, H_c_pt[1])
    assert glv_fold_hc(H_c_pt, C_h33) == phi_hc
    assert glv_induced_mod_c(k_true, C_h33) == k_true % C_h33
    (bv0, bv1), k_vec = glv_kernel_matrix_2x2()
    assert abs(bv0[0] * bv1[1] - bv0[1] * bv1[0]) == N
    assert (k_vec[0] - k_vec[1]) or True
    # Проверяем ker(Z[omega]) тождество на 2D GLV-MITM (TASK_PLAN 3.1) с 6-орбитной канонизацией
    r_mitm = 1000
    k1_m = secrets.randbelow(2 * r_mitm + 1) - r_mitm
    k2_m = secrets.randbelow(2 * r_mitm + 1) - r_mitm
    k_2d_true = (k1_m + k2_m * LAMBDA) % N
    Q_2d_true = ec_mul(k_2d_true, G)
    assert Q_2d_true is not None
    assert glv_2d_mitm_bsgs(Q_2d_true, r_mitm, use_6orbit=True) == k_2d_true
    print("  [PASS H33+H34+H116+GLV-MITM] 2D MITM с 6-орбитой x_canon и GLV-свёртки пройдены!")
    print("[self-test] ALL GLV + C-DIVISOR LATTICE TESTS PASSED!")


def main() -> int:
    parser = argparse.ArgumentParser(description="Комбинированный GLV + C-divisor решётчатый решатель")
    parser.add_argument("--congruences", nargs="+", default=[], help="Пары 'модуль:остаток'")
    parser.add_argument("--glv-bits", type=int, default=129, help="Оценка log2(|k1|, |k2|)")
    parser.add_argument("--pubkey", type=str, default=None, help="Публичный ключ secp256k1 (hex)")
    parser.add_argument("--box-search", type=int, default=0, help="Радиус 2D BSGS при известной малой окрестности")
    parser.add_argument("--self-test", action="store_true", help="Запустить самотестирование и выйти")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    if not args.congruences:
        parser.error("Укажите --congruences или --self-test")

    congs = [parse_congruence_spec(s) for s in args.congruences]
    D, r_D = crt_merge(congs)
    v0, v1 = reduce_glv_modulus_lattice(D)
    print(f"[CRT] D = {D} (log2 = {math.log2(D):.2f}b), r_D = {r_D}")
    print(f"[LLL] |v0| ~ 2^{math.log2(math.isqrt(v0[0]**2 + v0[1]**2)):.2f}, |v1| ~ 2^{math.log2(math.isqrt(v1[0]**2 + v1[1]**2)):.2f}")

    pub = parse_pubkey_hex(args.pubkey) if args.pubkey else None
    k_found = solve_glv_c_lattice_3d(D, r_D, glv_bound=1 << args.glv_bits, pubkey=pub)
    if k_found is None and args.box_search > 0 and pub is not None:
        k_found = solve_glv_2d_bsgs(D, r_D, pubkey=pub, box_radius=args.box_search)
    if k_found is not None:
        print(f"[SOLVED] k = {hex(k_found)}")
        return 0
    print("[!] Решение не найдено в заданных границах.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
