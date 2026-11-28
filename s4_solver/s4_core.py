"""
s4_core.py
Базовый модуль полиномов суммации Семаева S_3, S_4 и потоковой генерации точек H_C.
Реализует высокооптимизированную арифметику в поле F_p для эллиптической кривой secp256k1.
"""

import os
import sys

# Подключаем кривую secp256k1 из n_minus_1_solver
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "n_minus_1_solver")))
from curve import P, N, GX, GY, j_mul, j_add, to_jacobian, to_affine

G = (GX, GY)


def pt_add(p1, p2):
    """Сложение двух аффинных точек кривой (None = точка на бесконечности O)."""
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    if p1[0] == p2[0]:
        if (p1[1] + p2[1]) % P == 0:
            return None
        # Удвоение точки
        lam = (3 * p1[0] * p1[0] * pow(2 * p1[1], -1, P)) % P
        x3 = (lam * lam - 2 * p1[0]) % P
        y3 = (lam * (p1[0] - x3) - p1[1]) % P
        return (x3, y3)
    dx = (p2[0] - p1[0]) % P
    dy = (p2[1] - p1[1]) % P
    lam = (dy * pow(dx, -1, P)) % P
    x3 = (lam * lam - p1[0] - p2[0]) % P
    y3 = (lam * (p1[0] - x3) - p1[1]) % P
    return (x3, y3)


def pt_neg(p):
    """Отражение точки -P = (x, p - y)."""
    if p is None:
        return None
    return (p[0], (P - p[1]) % P)


def pt_mul(k, pt=G):
    """Скалярное умножение точки [k]P."""
    k_mod = k % N
    if k_mod == 0 or pt is None:
        return None
    return to_affine(j_mul(k_mod, to_jacobian(pt)))


# ==============================================================================
# ПОЛИНОМЫ СУММАЦИИ СЕМАЕВА (S_3 И S_4 ДЛЯ secp256k1: y^2 = x^3 + 7)
# ==============================================================================

def s3_eval(x1, x2, x3):
    """
    Вычисляет значение 3-го полинома Семаева S_3(x1, x2, x3) mod P.
    Для secp256k1 (a=0, b=7):
    S_3(x1, x2, x3) = (x1 - x2)^2 * x3^2 - 2*(x1*x2*(x1 + x2) + 14)*x3 + (x1*x2)^2 - 28*(x1 + x2)
    """
    term1 = ((x1 - x2) ** 2 * (x3 ** 2)) % P
    term2 = (-2 * (x1 * x2 * (x1 + x2) + 14) * x3) % P
    term3 = ((x1 * x2) ** 2 - 28 * (x1 + x2)) % P
    return (term1 + term2 + term3) % P


def s3_coeffs(x1, x2):
    """
    Возвращает коэффициенты (a2, a1, a0) квадратичного трехчлена относительно X:
    S_3(x1, x2, X) = a2 * X^2 + a1 * X + a0 (mod P).
    """
    a2 = ((x1 - x2) ** 2) % P
    a1 = (-2 * (x1 * x2 * (x1 + x2) + 14)) % P
    a0 = ((x1 * x2) ** 2 - 28 * (x1 + x2)) % P
    return a2, a1, a0


def s3_roots(x1, x2):
    """
    Находит корни уравнения S_3(x1, x2, X) = 0 в поле F_p.
    Корни X в точности равны x-координатам точек P1 + P2 и P1 - P2!
    Возвращает список из 0, 1 или 2 корней.
    """
    a2, a1, a0 = s3_coeffs(x1, x2)
    if a2 == 0:
        if a1 == 0:
            return []
        return [(-a0 * pow(a1, -1, P)) % P]
    
    disc = (a1 * a1 - 4 * a2 * a0) % P
    if disc == 0:
        return [(-a1 * pow(2 * a2, -1, P)) % P]
    
    # Критерий Эйлера для проверки наличия корня в F_p
    if pow(disc, (P - 1) // 2, P) != 1:
        return []
    
    # Квадратный корень в F_p (т.к. P ≡ 3 mod 4)
    sqrt_disc = pow(disc, (P + 1) // 4, P)
    inv_2a2 = pow(2 * a2, -1, P)
    r1 = ((-a1 + sqrt_disc) * inv_2a2) % P
    r2 = ((-a1 - sqrt_disc) * inv_2a2) % P
    return [r1, r2]


def s4_eval(x1, x2, x3, x4):
    """
    Вычисляет 4-й полином Семаева S_4(x1, x2, x3, x4) mod P через результант Безу
    двух квадратичных трехчленов S_3(x1, x2, X) и S_3(x3, x4, X).
    Требует ВСЕГО 8 умножений в F_p!
    """
    a2, a1, a0 = s3_coeffs(x1, x2)
    b2, b1, b0 = s3_coeffs(x3, x4)
    d0 = (a2 * b0 - a0 * b2) % P
    d1 = (a2 * b1 - a1 * b2) % P
    d2 = (a1 * b0 - a0 * b1) % P
    return (d0 * d0 - d1 * d2) % P


def find_4point_signs(P1, P2, P3, P4):
    """
    Для 4 точек, удовлетворяющих S_4(x1, x2, x3, x4) = 0,
    находит точные знаки (eps1, eps2, eps3, eps4) в {+1, -1}, такие что:
    eps1*P1 + eps2*P2 + eps3*P3 + eps4*P4 = O.
    Фиксируя eps1 = +1, проверяет 8 комбинаций оставшихся знаков за O(1) сложений точек.
    """
    p1 = P1
    for s2 in [1, -1]:
        p2 = P2 if s2 == 1 else pt_neg(P2)
        p12 = pt_add(p1, p2)
        for s3 in [1, -1]:
            p3 = P3 if s3 == 1 else pt_neg(P3)
            for s4 in [1, -1]:
                p4 = P4 if s4 == 1 else pt_neg(P4)
                p34 = pt_add(p3, p4)
                if pt_add(p12, p34) is None:
                    return (1, s2, s3, s4)
    return None


# ==============================================================================
# ПОТОКОВЫЙ ГЕНЕРАТОР ТОЧЕК H_C (СНЯТИЕ MEMORY WALL)
# ==============================================================================

class PointStreamHC:
    """
    Генерирует последовательность точек факторной базы:
    Q_r' = Q_0' + r * H_C
    за O(1) оперативной памяти (ровно 64 байта на точку H_C) и 0 скалярных умножений в цикле!
    """
    def __init__(self, Q, C=28608):
        assert (N - 1) % C == 0, f"C={C} обязан делить n-1!"
        self.C = C
        self.invC = pow(C, -1, N)
        self.qC = (N - 1) // C
        self.HC = pt_mul(self.qC, G)
        self.Q0 = pt_mul(self.invC, Q)
        self.current_pt = self.Q0
        self.current_r = 0

    def get_point(self, r):
        """Прямой доступ к r-й точке (через инкремент от Q0)."""
        if r == 0:
            return self.Q0
        return pt_add(self.Q0, pt_mul(r, self.HC))

    def __iter__(self):
        self.current_pt = self.Q0
        self.current_r = 0
        return self

    def __next__(self):
        if self.current_r >= self.C:
            raise StopIteration
        res_r = self.current_r
        res_pt = self.current_pt
        # Следующая точка получается простым сложением с H_C!
        self.current_pt = pt_add(self.current_pt, self.HC)
        self.current_r += 1
        return (res_r, res_pt)

