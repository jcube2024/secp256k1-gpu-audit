"""
s4_mcguire_mueller.py
Движок индексного исчисления Макгвайра — Мюллера на базе полиномов S_4
со снятием Memory Wall через потоковую рекурсию H_C.

В классическом McGuire-Mueller обе половины факторной базы требовали хранения O(s) точек
и O(s^2) памяти под корни.
Здесь:
1. Базовая половина факторной базы A_j = [a_j]G индексируется корнями S_3.
2. Целевая половина Q_r' = Q_0' + r * H_C генерируется ПОТОКОВО (O(1) памяти, 64 байта).
3. При первом же корневом пересечении (S_4 = 0) секретный скаляр l восстанавливается мгновенно.
"""

import time
import os
import sys

from s4_core import (
    P, N, G, pt_add, pt_neg, pt_mul,
    s3_coeffs, s3_roots, s4_eval, find_4point_signs, PointStreamHC
)


class S4McGuireMuellerSolver:
    """
    Решатель дискретного логарифма Q = [l]G на базе S_4 и потока H_C.
    """
    def __init__(self, C=28608):
        self.C = C
        self.invC = pow(C, -1, N)
        self.qC = (N - 1) // C
        self.HC = pt_mul(self.qC, G)

    def build_root_index(self, base_scalars):
        """
        Предвычисляет корни S_3 для всех пар базовых точек A_j = [a_j]G.
        Каждый корень X соответствует x(A_j ± A_k).
        root_table[X] = (j, k, a_j, a_k)
        """
        print(f"[S4-MM] Построение корневого индекса для {len(base_scalars)} базовых элементов...")
        t0 = time.time()
        base_points = [pt_mul(a, G) for a in base_scalars]
        root_table = {}
        pair_count = 0

        for j in range(len(base_scalars)):
            p_j = base_points[j]
            a_j = base_scalars[j]
            for k in range(j + 1, len(base_scalars)):
                p_k = base_points[k]
                a_k = base_scalars[k]
                roots = s3_roots(p_j[0], p_k[0])
                for rx in roots:
                    root_table[rx] = (j, k, a_j, a_k)
                    pair_count += 1

        t1 = time.time()
        print(f"[S4-MM] Индекс готов за {t1 - t0:.3f} с: {len(root_table)} уникальных корней X (обработано {pair_count} корней).")
        return base_points, root_table

    def solve_stream(self, Q, base_scalars, max_r=None):
        """
        Решает задачу дискретного логарифма Q = [l]G, прогоняя поток Q_r' через корневой индекс.
        Память под Q_r' равна строго O(1) (64 байта)!
        """
        if max_r is None:
            max_r = self.C

        base_points, root_table = self.build_root_index(base_scalars)
        stream = PointStreamHC(Q, C=self.C)

        print(f"[S4-MM] Запуск потокового поиска коллизий S_4 = 0 (потолок шагов r: {max_r})...")
        t0 = time.time()
        checked_pairs = 0

        for r, Q_r in stream:
            if r >= max_r:
                break
            if Q_r is None:
                continue

            # Для каждого r сопоставляем Q_r' со всеми точками базового набора
            for m, p_m in enumerate(base_points):
                a_m = base_scalars[m]
                checked_pairs += 1

                # Корни S_3(x(Q_r'), x(A_m), X)
                roots_qm = s3_roots(Q_r[0], p_m[0])
                for rx in roots_qm:
                    if rx in root_table:
                        # КОЛЛИЗИЯ НАЙДЕНА! S_4 = 0!
                        j, k, a_j, a_k = root_table[rx]
                        p_j = base_points[j]
                        p_k = base_points[k]

                        # Верифицируем S_4 тождество
                        s4_check = s4_eval(Q_r[0], p_m[0], p_j[0], p_k[0])
                        assert s4_check == 0, "Критическая ошибка: результант S_4 обязан быть 0!"

                        # Извлекаем знаки
                        signs = find_4point_signs(Q_r, p_m, p_j, p_k)
                        if signs is None:
                            continue
                        
                        eps_q, eps_m, eps_j, eps_k = signs
                        
                        # Восстанавливаем l:
                        # Q_r' + eps_m*A_m + eps_j*A_j + eps_k*A_k = O
                        # C^-1 * (l - r) + eps_m*a_m + eps_j*a_j + eps_k*a_k ≡ 0 (mod N)
                        sum_a = (eps_m * a_m + eps_j * a_j + eps_k * a_k) % N
                        l_recovered = (r - self.C * sum_a) % N

                        # Проверяем на кривой
                        if pt_mul(l_recovered, G) == Q:
                            t1 = time.time()
                            print(f"[S4-MM] УСПЕХ! Коллизия S_4 = 0 обнаружена на шаге r = {r} за {t1 - t0:.3f} с!")
                            print(f"        Знаки: ({eps_q}, {eps_m}, {eps_j}, {eps_k})")
                            print(f"        Базовые индексы: A_m={m} (a={a_m}), A_j={j} (a={a_j}), A_k={k} (a={a_k})")
                            print(f"        Проверено пар Q_r' x A_m: {checked_pairs}")
                            print(f"        Секретный скаляр l = {hex(l_recovered)}")
                            return l_recovered

        print("[S4-MM] Коллизия не найдена в заданном диапазоне r.")
        return None

