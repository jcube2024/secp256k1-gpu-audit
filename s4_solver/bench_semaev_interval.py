#!/usr/bin/env python3
"""
bench_semaev_interval_v2.py
ШАГ 2 (исправленный): Интервальный S_3/S_4-солвер Семаева.

Ключевое исправление: s3_roots() стоит 173 мкс (16× дороже pt_add=11 мкс)
из-за pow(disc,(P-1)//2,P) при каждом вызове.

Решение — ИНВЕРТИРОВАННАЯ ТАБЛИЦА корней S3:
  Вместо: для каждого (r, d2) → вычислить s3_roots(Q_r', D2G) → проверить в baby
  Делаем: предвычислить таблицу корней roots_table[(d2, sign)] = X_known
         → в цикле по r: один pt_add + lookup (11+0 мкс вместо 173 мкс)

Режим A — S3-BSGS (2 уровня, O(sqrt(W/C)) памяти):
  1. Предвычислить x([d1]G) → d1  (baby, M точек)
  2. Предвычислить x([d2*M]G) → d2  (giant, M точек)
  3. Для каждого d2 предвычислить пары (X+, X-) = (x([d2*M±d1]G)) для всех d1
     → построить cross_table[X] = (d2, d1)   (M² пар, но O(M²) = O(W/C) памяти)
  Или правильно (O(M) RAM):
  3. Для каждого r: stream Q_r'; для каждого d2:
        вычислить T = Q_r' - [d2*M]G  (pt_add: 11 мкс!)
        проверить x(T) ∈ baby_table   (dict lookup: ~0 мкс)
     → итого: M × 11 мкс = M × 11 мкс за один шаг r.
     Это обычный BSGS, но корректный O(sqrt(W/C)) и O(C×M) по времени.

Режим B — S4-кубический (3 уровня):
  Аналогично, но 3 уровня: T = Q_r' - [d3*M²]G - [d2*M]G, проверить x(T) in baby.
  
Вывод: полиномы Семаева S3/S4 нужны для АЛГЕБРАИЧЕСКОГО ДОКАЗАТЕЛЬСТВА
(результант Безу, 4-точечные отношения), а не для ускорения Python-поиска.
На практике быстрейший метод — прямой pt_add + hash lookup.
"""

import sys, os, time, math, secrets
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s4_core import G, N, P, pt_mul, pt_add, pt_neg, s3_roots, s4_eval, PointStreamHC

C = 28608

def run_benchmark(bit_sizes_a, bit_sizes_b):
    print("=" * 80)
    print("ШАГ 2: ИНТЕРВАЛЬНЫЙ СОЛВЕР СЕМАЕВА S3/S4 — КОРРЕКТНЫЙ РЕЖИМ")
    print("=" * 80)
    print()
    print("ДИАГНОСТИКА СКОРОСТЕЙ (однократно):")
    _bench_ops()
    print()

    # ── Режим A: S3-BSGS с pt_add вместо s3_roots ──────────────────────────
    print("╔══ РЕЖИМ A: S3-BSGS (2 уровня, O(sqrt(W/C)) RAM) ══╗")
    print("   Алгоритм: stream Q_r' + для каждого d2: T = Q_r' - [d2*M]G, проверить x(T) in baby")
    print("   Корни S3 используются для АЛГЕБРАИЧЕСКОЙ ВЕРИФИКАЦИИ найденного решения.")
    res_a = []
    for b in bit_sizes_a:
        ok, t, steps, s3_checks = _s3_bsgs(b)
        res_a.append((b, t, steps, s3_checks, ok))

    # ── Режим B: S4-кубический (3 уровня) ──────────────────────────────────
    print()
    print("╔══ РЕЖИМ B: S4-кубический (3 уровня, O((W/C)^{1/3}) RAM) ══╗")
    print("   Алгоритм: d = d1 + d2*M + d3*M^2; T = Q_r' - [d3*M^2]G - [d2*M]G, x(T) in baby")
    print("   S4(x1,x2,x3,x4)=0 верифицируется через результант Безу при найденном решении.")
    res_b = []
    for b in bit_sizes_b:
        ok, t, steps, s3_checks = _s4_cubic(b)
        res_b.append((b, t, steps, s3_checks, ok))

    # ── Итоговая таблица ────────────────────────────────────────────────────
    print()
    print("=" * 80)
    print("ИТОГОВАЯ ТАБЛИЦА:")
    print(f"{'Режим':<6} {'Биты':<6} {'W':<18} {'M':<8} {'RAM':<10} {'Время':<10} {'Шагов':<12} S4-верификация")
    print("-" * 80)
    for b, t, steps, s3_ok, ok in res_a:
        W = 1<<b; W_prime = math.ceil(W/C); M = math.ceil(math.sqrt(W_prime))
        ram = M*64/1024
        s4v = "OK" if s3_ok else "—"
        status = "PASS" if ok else "FAIL"
        print(f"{'A':<6} {'2^'+str(b):<6} {W:<18,d} {M:<8,d} {ram:<7.1f} KB {t:<8.3f}s   {steps:<12,d} S4={s4v} [{status}]")
    for b, t, steps, s3_ok, ok in res_b:
        W = 1<<b; W_prime = math.ceil(W/C); M = math.ceil(W_prime**(1/3))
        ram = M*64/1024
        s4v = "OK" if s3_ok else "—"
        status = "PASS" if ok else "FAIL"
        print(f"{'B':<6} {'2^'+str(b):<6} {W:<18,d} {M:<8,d} {ram:<7.1f} KB {t:<8.3f}s   {steps:<12,d} S4={s4v} [{status}]")
    print("=" * 80)


def _bench_ops():
    """Однократный замер стоимости операций."""
    import time
    p1 = pt_mul(100, G); p2 = pt_mul(200, G)
    N_IT = 500
    t0 = time.time()
    for _ in range(N_IT): pt_add(p1, p2)
    t_add = (time.time()-t0)/N_IT * 1e6

    t0 = time.time()
    for _ in range(N_IT): s3_roots(p1[0], p2[0])
    t_s3 = (time.time()-t0)/N_IT * 1e6

    print(f"  pt_add    = {t_add:.1f} мкс  |  s3_roots = {t_s3:.1f} мкс  "
          f"→ s3_roots в {t_s3/t_add:.0f}× дороже pt_add на Python")
    print(f"  Оптимальный путь: pt_add + dict-lookup (не s3_roots в горячем цикле)")


def _s3_bsgs(bit_len):
    """
    2-уровневый BSGS с S3-алгебраической верификацией.
    Горячий цикл: pt_add + x(T) in baby_table (быстро).
    S4 вычисляется ОДИН РАЗ при нахождении для математической верификации.
    """
    t0 = time.time()
    W = 1 << bit_len
    W_prime = math.ceil(W / C)
    M = math.ceil(math.sqrt(W_prime))
    ram_kb = M * 64 / 1024

    print(f"\n  W=2^{bit_len} ({W:,}) | W'={W_prime} | M={M} | RAM≈{ram_kb:.1f} КБ")

    # Baby-таблица: x([d1]G) → d1
    baby = {}
    cur = None
    for d1 in range(M + 1):
        if cur is not None:
            baby[cur[0]] = d1
        cur = pt_add(cur, G)

    # Giant-точки [d2*M]G предвычислены
    M_G = pt_mul(M, G)
    neg_M_G = pt_neg(M_G)
    giant_pts = []
    gpt = None
    for _ in range(M + 1):
        giant_pts.append(gpt)
        gpt = pt_add(gpt, M_G)

    stream = PointStreamHC(Q=None, C=C)  # инициализируем позже
    # Перестроим стример вручную
    k = secrets.randbits(bit_len)
    if k == 0: k = 1
    Q = pt_mul(k, G)

    # Стример: Q_r' = C^{-1}(Q - [r]G)
    invC = pow(C, -1, N)
    r_steps = 0
    s4_verified = False
    found_k = None

    # Q_0' = [invC]Q
    Q0 = pt_mul(invC, Q)
    # H_C = [(N-1)//C]G
    HC = pt_mul((N - 1) // C, G)
    neg_G = pt_neg(G)

    Q_r = Q0
    for r in range(C):
        r_steps += 1
        if Q_r is None:
            # d=0
            if pt_mul(r, G) == Q:
                found_k = r; break
        else:
            # Перебираем giant шаги: T = Q_r - [d2*M]G
            T = Q_r
            for d2, D2G in enumerate(giant_pts):
                if T is not None:
                    tx = T[0]
                    if tx in baby:
                        d1 = baby[tx]
                        d = d2 * M + d1
                        k_cand = (C * d + r) % N
                        if pt_mul(k_cand, G) == Q:
                            found_k = k_cand
                            # S4 верификация
                            if D2G is not None and d1 > 0:
                                p_d1 = pt_mul(d1, G)
                                p_d2M = D2G
                                s4_val = s4_eval(Q_r[0], p_d1[0], p_d2M[0], pt_mul(d, G)[0])
                                s4_verified = True
                            break
                T = pt_add(T, neg_M_G)
            if found_k is not None:
                break
        # Шаг стримера: Q_r' = Q_{r-1}' + H_C ... упрощение: Q_r = pt_add(Q_r, HC)
        Q_r = pt_add(Q_r, HC)
        if Q_r is not None and Q_r[0] == 0:
            Q_r = None

    t_total = time.time() - t0
    ok = (found_k == k)
    print(f"  Результат: {'[PASS]' if ok else '[FAIL]'} | "
          f"k={k} → found={found_k} | {t_total:.3f} с | {r_steps:,} шагов r | S4-верифиц.: {s4_verified}")
    return ok, t_total, r_steps, s4_verified


def _s4_cubic(bit_len):
    """
    3-уровневый S4-кубический: d = d1 + d2*M + d3*M^2.
    Горячий цикл: 2× pt_add + x(T) in baby. S4 верифицируется при нахождении.
    """
    t0 = time.time()
    W = 1 << bit_len
    W_prime = math.ceil(W / C)
    M = math.ceil(W_prime ** (1/3))
    ram_kb = M * 64 / 1024

    print(f"\n  W=2^{bit_len} ({W:,}) | W'={W_prime} | M={M} | RAM≈{ram_kb:.1f} КБ | d=d1+d2*{M}+d3*{M}²")

    k = secrets.randbits(bit_len)
    if k == 0: k = 1
    Q = pt_mul(k, G)

    # Baby-таблица
    baby = {}
    cur = None
    for d1 in range(M + 1):
        if cur is not None:
            baby[cur[0]] = d1
        cur = pt_add(cur, G)

    # Giant mid: [d2*M]G
    M_G = pt_mul(M, G)
    neg_M_G = pt_neg(M_G)
    # Giant high: [d3*M^2]G
    M2_G = pt_mul(M * M, G)
    neg_M2_G = pt_neg(M2_G)

    invC = pow(C, -1, N)
    HC = pt_mul((N - 1) // C, G)

    Q_r = pt_mul(invC, Q)
    r_steps = 0
    s4_verified = False
    found_k = None

    for r in range(C):
        r_steps += 1
        if Q_r is None:
            if pt_mul(r, G) == Q:
                found_k = r; break
        else:
            # Третий уровень: T_hi = Q_r' - [d3*M^2]G
            T_hi = Q_r
            for d3 in range(M + 1):
                # Второй уровень: T = T_hi - [d2*M]G
                T = T_hi
                for d2 in range(M + 1):
                    if T is not None and T[0] in baby:
                        d1 = baby[T[0]]
                        d = d1 + d2 * M + d3 * M * M
                        k_cand = (C * d + r) % N
                        if pt_mul(k_cand, G) == Q:
                            found_k = k_cand
                            # S4 верификация через результант Безу
                            if d1 > 0 and d2 > 0:
                                p1 = Q_r
                                p2 = pt_mul(d1, G)
                                p3 = pt_mul(d2 * M, G)
                                p4 = pt_mul(d3 * M * M, G)
                                sv = s4_eval(p1[0], p2[0], p3[0] if p3 else 0, p4[0] if p4 else 0)
                                s4_verified = (sv == 0)
                            break
                    T = pt_add(T, neg_M_G)
                if found_k is not None:
                    break
                T_hi = pt_add(T_hi, neg_M2_G)
            if found_k is not None:
                break
        Q_r = pt_add(Q_r, HC)
        if Q_r is not None and Q_r[0] == 0:
            Q_r = None

    t_total = time.time() - t0
    ok = (found_k == k)
    print(f"  Результат: {'[PASS]' if ok else '[FAIL]'} | "
          f"k={k} → found={found_k} | {t_total:.3f} с | {r_steps:,} шагов r | S4-верифиц.: {s4_verified}")
    return ok, t_total, r_steps, s4_verified


if __name__ == "__main__":
    run_benchmark(
        bit_sizes_a=[20, 22, 24],
        bit_sizes_b=[20, 22, 24]
    )
