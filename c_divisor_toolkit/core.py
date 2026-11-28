#!/usr/bin/env python3
"""
Общее математическое ядро C-divisor инструментария для secp256k1:
- Параметры кривой (P, N, G, LAMBDA, BETA) и быстрая арифметика точек / Batch-S3.
- Каталог подтверждённых гладких/средних модулей (N-1, N+1, 6N+1, 5N+7, 5N-21).
- Обобщённая (a, b, C)-редукция и точная целочисленная LLL-редукция / Бабаи-округление.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
Gx = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
Gy = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
G = (Gx, Gy)

LAMBDA = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72
BETA = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE

# Подтверждённые модули C | (a*N + b) для secp256k1 (взаимно простые базы отмечены)
KNOWN_MODULES: Dict[str, Dict[str, object]] = {
    "n-1_smooth": {
        "a": 1,
        "b": -1,
        "C": 2**6 * 3 * 149 * 631,  # 18_051_648 (24.11b)
        "desc": "Гладкая часть (N - 1): 2^6 * 3 * 149 * 631",
    },
    "n-1_p5": {
        "a": 1,
        "b": -1,
        "C": 107361793816595537,  # 56.58b
        "desc": "57-битный простой фактор (N - 1)",
    },
    "n-1_p6": {
        "a": 1,
        "b": -1,
        "C": 174723607534414371449,  # 67.24b
        "desc": "68-битный простой фактор (N - 1)",
    },
    "n+1_smooth": {
        "a": 1,
        "b": 1,
        "C": 2 * 13 * 83 * 45751 * 509879,  # 50_340_689_170_382 (45.52b)
        "desc": "Полная гладкая часть (N + 1): 2 * 13 * 83 * 45751 * 509879",
    },
    "n+1_odd": {
        "a": 1,
        "b": 1,
        "C": 13 * 83 * 45751 * 509879,  # 25_170_344_585_191 (44.52b)
        "desc": "Нечётная гладкая часть (N + 1), взаимно проста с (N - 1)",
    },
    "6n+1_smooth": {
        "a": 6,
        "b": 1,
        "C": 29 * 193 * 281 * 90197 * 181903,  # 25_804_389_067_054_487 (54.52b)
        "desc": "Гладкая часть (6*N + 1)",
    },
    "5n-21_smooth": {
        "a": 5,
        "b": -21,
        "C": (2**4) * 13 * 19 * 109 * 181 * 271 * 1741 * 2579 * 17729 * 3170149 * 8070889 * 1869936989,
        "desc": "Гладкая часть (5*N - 21) <= 32b (~145.85b)",
    },
    "5n+7_smooth": {
        "a": 5,
        "b": 7,
        "C": (2**2) * 3 * (11**2) * 1151 * 1993 * 2473 * 10151 * 154061 * 5870273 * 12991661393,
        "desc": "Гладкая часть (5*N + 7) <= 35b (~129.53b)",
    },
    "n+2_smooth": {
        "a": 1,
        "b": 2,
        "C": (3**5) * 18719 * 458063 * 358706123,  # 69.34b
        "desc": "Гладкая часть (N + 2) <= 30b (~69.34b)",
    },
    "n+1_509879": {"a": 1, "b": 1, "C": 509879, "desc": "Простой фактор (N + 1): 509879 (18.96b)"},
    "n+1_45751": {"a": 1, "b": 1, "C": 45751, "desc": "Простой фактор (N + 1): 45751 (15.48b)"},
    "n-1_631": {"a": 1, "b": -1, "C": 631, "desc": "Простой фактор (N - 1): 631 (9.30b)"},
    "n-1_149": {"a": 1, "b": -1, "C": 149, "desc": "Простой фактор (N - 1): 149 (7.22b)"},
    "n-1_192": {"a": 1, "b": -1, "C": 192, "desc": "Фактор (N - 1): 2^6 * 3 = 192 (7.58b)"},
    "257n-796_smooth": {
        "a": 257,
        "b": -796,
        "C": 13 * 17 * 41 * 109 * 113 * 677 * 1009 * 1571 * 10889 * 15641 * 15767 * 90239 * 95929 * 246899 * 1771119263,
        "desc": "Рекордная гладкая часть (257*N - 796) <= 31b (~179.67b)",
    },
    "928n+857_smooth": {
        "a": 928,
        "b": 857,
        "C": (3**3) * 11 * 47 * 53 * 101 * 127 * 263 * 1249 * 1583 * 15919 * 23929 * 207797 * 473167 * 1147243 * 82526387,
        "desc": "Гладкая часть (928*N + 857) <= 27b (~173.55b)",
    },
    "n-1_fastinv_148b": {
        "a": 1,
        "b": -1,
        "C": (2**6) * 3 * 149 * 631 * 107361793816595537 * 174723607534414371449,
        "desc": "Макс. фактор (N - 1) без p7 (~147.92b): прямое обратное C^-1 = -p7 всего 109b (NAF=33, u2=0)",
    },
    "n+1_glv_anom": {
        "a": 1,
        "b": 1,
        "C": 2 * 83 * 45751,
        "desc": "Аномальная 2D-решётка L_C | (N+1): v0=(644, -13) (644 - 13*LAMBDA ≡ 0 mod C), в 4.28x короче sqrt(C)",
    },
    "1n-860747109_223b": {
        "a": 1,
        "b": -860747109,
        "C": 11752143052011925876594311489161607044109513054217645184223205337404,
        "desc": "Чистый сдвиг (N - 860747109) // 9852848857: 222.80b, все факторы <= 30b (100% разложено при max_p=34b)",
    },
    "1n-92643826_193b": {
        "a": 1,
        "b": -92643826,
        "C": 14360289821870341684582626907628472584583623721631805728149,
        "desc": "Чистый сдвиг (N - 92643826): 193.19b, все факторы <= 30b (63b кофактор)",
    },
    "9793n+258212_240b": {
        "a": 9793,
        "b": 258212,
        "C": (3**10) * 53 * 83 * 191 * 409 * 2803 * 4219 * 8117 * 27803 * 41621 * 47911 * 74719 * 643691 * 10570177 * 79512029 * 338017021,
        "desc": "GPU-рекорд минимального max_p<29b (9793*N+258212 полностью разложено <=30b, здесь C=239.74b < N)",
    },
    "187238n-136025_243b": {
        "a": 187238,
        "b": -136025,
        "C": 3 * 11 * 89 * 107 * 419 * 433 * 641 * 2609 * 17257 * 48497 * 85717 * 143401 * 173531 * 206993 * 724729 * 1051987 * 4482887 * 142673159,
        "desc": "GPU-рекорд 100% <=31b: (187238*N - 136025) // 1261923433 = 243.30b < N (max_p < 28b)",
    },
}

# Реестр стандартных эллиптических кривых / порядков (H112–H115, H151)
CURVE_REGISTRY: Dict[str, Dict[str, object]] = {
    "secp256k1": {"bits": 256, "N": N, "P": P, "top_shift": "187238N-136025 (<=28b)", "top_bits": 243.30},
    "NIST_P256": {
        "bits": 256,
        "N": 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551,
        "P": 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF,
        "top_shift": "N-1",
        "top_bits": 68.36,
    },
    "StarkCurve": {
        "bits": 252,
        "N": 0x0800000000000010FFFFFFFFFFFFFFFFB781126DCAE7B2321E66A241ADC64D2F,
        "P": 0x0800000000000011000000000000000000000000000000000000000000000001,
        "top_shift": "N+1",
        "top_bits": 27.09,
    },
    "BLS12_381_r": {
        "bits": 255,
        "N": 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001,
        "P": 0x1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F6241EABFFFEB153FFFFB9FEFFFFFFFFAAAB,
        "top_shift": "r-1",
        "top_bits": 71.54,
    },
    "Ed25519": {
        "bits": 253,
        "N": (1 << 252) + 27742317777372353535851937790883648493,
        "P": (1 << 255) - 19,
        "top_shift": "L-9",
        "top_bits": 61.44,
    },
}

# Полные точные простые разложения N - 1 и N + 1 (|div(N-1)|=448, |div(N+1)|=64)
NM1_PRIMES: Tuple[Tuple[int, int], ...] = (
    (2, 6),
    (3, 1),
    (149, 1),
    (631, 1),
    (107361793816595537, 1),
    (174723607534414371449, 1),
    (341948486974166000522343609283189, 1),
)
NP1_PRIMES: Tuple[Tuple[int, int], ...] = (
    (2, 1),
    (13, 1),
    (83, 1),
    (45751, 1),
    (509879, 1),
    (2300168931843757888934889794142140465088020300168077349902139959, 1),
)

# Эйзенштейнова CM-связь в Z[omega]: P = N(pi) = a_p^2 - a_p*b_p + b_p^2, N = N(pi - 1)
EISENSTEIN_CM_CONSTANTS: Dict[str, int] = {
    "a_p": 367917413016453100223835821029139468249,
    "b_p": 303414439467246543595250775667605759171,
    "t_H": 432420386565659656852420866390673177327,  # P + 1 - N = 673 * 642526577363535894282943337876185999
}

# Парето-оптимальные сбалансированные 2D пары (C_1 | N-1, C_2 | N+1, gcd=1) для Batch-S3 / Cascade-MITM
PARETO_2D_PAIRS: Dict[int, Tuple[int, int]] = {
    30: (2524, 594763),
    36: (94019, 1019758),
    40: (3008608, 509879),
    44: (282057, 84639914),
    48: (631, 606514327354),
    52: (20192, 303257163677),
    56: (1893, 50340689170382),
    60: (60576, 25170344585191),
    64: (1717788701065528592, 13),
}

# Аномально короткие 2D ядра L_C = {(u, v) : u + v*LAMBDA ≡ 0 (mod C)} среди делителей N^2 - 1 и гладких a*N + b
ANOMALOUS_GLV_LATTICES: Tuple[Dict[str, object], ...] = (
    {
        "C": 7594666,
        "source": "N+1",
        "v0": (644, -13),
        "ratio": 0.23373,
    },
    {
        "C": 267682395968,
        "source": "N^2-1",
        "v0": (514, -23401),
        "ratio": 0.04524,
    },
    {
        "C": 167840092779741,
        "source": "9793N+258212",
        "v0": (-98744, -43085),
        "ratio": 0.00832,
    },
    {
        "C": 1392197704834213711705632,
        "source": "N^2-1",
        "v0": (-15293017502, 32777749303),
        "ratio": 0.03065,
    },
    {
        "C": 191756890881008971902452031346215512906,
        "source": "1N+268369275",
        "v0": (-1945487392357868, 10621490346707199),
        "ratio": 0.00078,
    },
    {
        "C": 16851911001261596291912484539907641914386695855370387241077,
        "source": "N-1",
        "v0": (-7487874592722821005349233661, 5804345674797943767660634234),
        "ratio": 0.07298,
    },
)

# Полные 100% разложения порядков всех 5 нетривиальных твистов secp256k1 (50M + CUDA ECM)
TWIST_FACTORIZATIONS: Dict[str, Tuple[int, ...]] = {
    "E2": (3, 3, 13, 13, 3319, 22639, 1013176677300131846900870239606035638738100997248092069256697437031),
    "E3a": (2, 2, 3, 20412485227, 83380711482738671590122559, 5669387787833452836421905244327672652059),
    "E3b": (3, 199, 18979, 5128356331187950431517, 1992751017769525324118900703535975744264170999967),
    "E6a": (2, 2, 7, 7, 10903, 5290657, 10833080827, 22921299619447, 41245443549316649091297836755593555342121),
    "E6b": (109903, 12977017, 383229727, 211853322379233867315890044223858703031485253961775684523),
}

Point = Optional[Tuple[int, int]]


def ec_add(p1: Point, p2: Point, p: int = P) -> Point:
    """Аффинное сложение точек на y^2 = x^3 + 7 (mod p)."""
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = (3 * x1 * x1) * pow((2 * y1) % p, -1, p) % p
    else:
        lam = (y2 - y1) * pow((x2 - x1) % p, -1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def ec_neg(pt: Point, p: int = P) -> Point:
    if pt is None:
        return None
    return (pt[0], (p - pt[1]) % p)


def ec_mul(k: int, pt: Point = G, p: int = P, order: int = N) -> Point:
    """Быстрое бинарное скалярное умножение (с поддержкой отрицательных k)."""
    if k < 0:
        pt = ec_neg(pt, p)
        k = -k
    k %= order
    if k == 0 or pt is None:
        return None
    res: Point = None
    base: Point = pt
    while k:
        if k & 1:
            res = ec_add(res, base, p)
        base = ec_add(base, base, p)
        k >>= 1
    return res


def glv_decompose(k: int, n_order: int = N, lam: int = LAMBDA) -> Tuple[int, int]:
    """Разложение k ≡ k1 + k2*lambda (mod n) с |k1|, |k2| ~ sqrt(n)."""
    # Короткий базис secp256k1 (для стандартного N)
    a1 = 0x3086D221A7D46BCDE86C90E49284EB15
    b1 = -0xE4437ED6010E88286F547FA90ABFE4C3
    a2 = 0x114CA50F7A8E2F3F657C1108D9D44CFD8
    b2 = 0x3086D221A7D46BCDE86C90E49284EB15
    if n_order == N and lam == LAMBDA:
        c1 = (b2 * k + (n_order // 2)) // n_order
        c2 = ((-b1) * k + (n_order // 2)) // n_order
        k1 = k - c1 * a1 - c2 * a2
        k2 = -c1 * b1 - c2 * b2
        return k1, k2
    raise ValueError("Custom curve GLV decomposition requires explicit basis")


def ab_sector_shift(r: int, C: int, a: int, b: int, n_order: int = N) -> int:
    """
    Обобщённая (a, b, C)-редукция (Теорема 1):
    если (a*n + b) % C == 0 и gcd(b, C) == 1, вычисляет (r * C^-1) mod n
    через m = (r * a * (-b)^-1) mod C: floor(m*n / C) + 1 (при r%C != 0).
    """
    r %= C
    if r == 0:
        return 0
    if (a * n_order + b) % C != 0:
        raise ValueError(f"C={C} не делит a*n + b ({a}*n + {b})")
    inv_neg_b = pow((-b) % C, -1, C)
    m = (r * a * inv_neg_b) % C
    return (m * n_order) // C + 1


def s3_step_batch(x_prev: Sequence[int], x_curr: Sequence[int], xh: int, p: int = P, curve_b: int = 7) -> List[int]:
    """
    Один X-only шаг рекурсии Семаева S_3 Виета для батча цепочек над y^2 = x^3 + b (mod p)
    с единственной групповой инверсией Монтгомери:
        x_next + x_prev = 2 * ((x_curr + xh)*x_curr*xh + 2*b) / (x_curr - xh)^2.
    """
    k = len(x_curr)
    if k == 0:
        return []
    b2 = (2 * curve_b) % p
    denoms = [0] * k
    pref = [0] * k
    acc = 1
    for i in range(k):
        d = (x_curr[i] - xh) % p
        d2 = (d * d) % p
        denoms[i] = d2
        acc = (acc * d2) % p
        pref[i] = acc

    inv_all = pow(acc, -1, p)
    invs = [0] * k
    cur_inv = inv_all
    for i in range(k - 1, 0, -1):
        invs[i] = (cur_inv * pref[i - 1]) % p
        cur_inv = (cur_inv * denoms[i]) % p
    invs[0] = cur_inv

    out = [0] * k
    for i in range(k):
        xc = x_curr[i]
        numer = (2 * (((xc + xh) * xc * xh) + b2)) % p
        out[i] = (numer * invs[i] - x_prev[i]) % p
    return out


def lll_reduce(basis: Sequence[Sequence[int]], delta: float = 0.99, prec_digits: int = 300) -> List[List[int]]:
    """Высокоточная целочисленная LLL-редукция базиса решётки (Gram-Schmidt в Decimal высокой точности)."""
    from decimal import Decimal, localcontext

    n_rows = len(basis)
    n_cols = len(basis[0])
    B = [list(map(int, row)) for row in basis]

    with localcontext() as ctx:
        ctx.prec = prec_digits
        d_delta = Decimal(str(delta))
        d_half = Decimal("0.5")

        def gram_schmidt(M: List[List[int]]) -> Tuple[List[List[Decimal]], List[Decimal]]:
            ortho = [[Decimal(v) for v in row] for row in M]
            mu = [[Decimal(0)] * n_rows for _ in range(n_rows)]
            norm_sq = [Decimal(0)] * n_rows
            for i in range(n_rows):
                for j in range(i):
                    if norm_sq[j] == 0:
                        mu[i][j] = Decimal(0)
                    else:
                        dot_val = sum(Decimal(M[i][c]) * ortho[j][c] for c in range(n_cols))
                        mu[i][j] = dot_val / norm_sq[j]
                    row_j = ortho[j]
                    m_ij = mu[i][j]
                    row_i = ortho[i]
                    for c in range(n_cols):
                        row_i[c] -= m_ij * row_j[c]
                norm_sq[i] = sum(v * v for v in ortho[i])
            return mu, norm_sq

        mu, norm_sq = gram_schmidt(B)
        k = 1
        while k < n_rows:
            for j in range(k - 1, -1, -1):
                if abs(mu[k][j]) > d_half:
                    q = int(mu[k][j].to_integral_value())
                    if q != 0:
                        for c in range(n_cols):
                            B[k][c] -= q * B[j][c]
                        mu, norm_sq = gram_schmidt(B)
            if norm_sq[k] >= (d_delta - mu[k][k - 1] ** 2) * norm_sq[k - 1]:
                k += 1
            else:
                B[k], B[k - 1] = B[k - 1], B[k]
                mu, norm_sq = gram_schmidt(B)
                k = max(k - 1, 1)
    return B


def parse_pubkey_hex(pub_hex: str, p: int = P) -> Tuple[int, int]:
    """Парсит сжатый (02/03 + 64 hex) или несжатый (04 + 128 hex) публичный ключ secp256k1."""
    s = pub_hex.strip().lower()
    if s.startswith("pub_"):
        s = s[4:]
    if s.startswith("0x"):
        s = s[2:]
    if len(s) == 66 and s[:2] in ("02", "03"):
        x = int(s[2:], 16)
        rhs = (pow(x, 3, p) + 7) % p
        y = pow(rhs, (p + 1) // 4, p)
        if (y * y) % p != rhs:
            raise ValueError("Point x not on secp256k1")
        want_odd = s[:2] == "03"
        if (y & 1) != int(want_odd):
            y = p - y
        return (x, y)
    if len(s) == 130 and s[:2] == "04":
        x = int(s[2:66], 16)
        y = int(s[66:], 16)
        if (y * y - (x * x * x + 7)) % p != 0:
            raise ValueError("Uncompressed point not on secp256k1")
        return (x, y)
    raise ValueError(f"Unsupported pubkey hex format: {pub_hex}")


def analytic_c_inv(C: int, a: int = 1, b: int = -1, n_order: int = N) -> int:
    """
    Универсальная аналитическая формула инверсии (H71):
    если C | (a*n + b) и gcd(b, n) == 1, возвращает C^-1 ≡ b^-1 * ((a*n + b) // C) (mod n).
    """
    if (a * n_order + b) % C != 0:
        raise ValueError(f"C={C} не делит {a}*N + {b}")
    if math.gcd(C, n_order) != 1 or math.gcd(b % n_order, n_order) != 1:
        raise ValueError("Требуется взаимная простота C и b с порядком n")
    q = (a * n_order + b) // C
    return (pow(b % n_order, -1, n_order) * q) % n_order


def gauss_2d_reduce(v: Tuple[int, int], u: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Быстрая 2D-редукция базиса Гаусса без floating-point/Decimal (H159)."""
    vx, vy = int(v[0]), int(v[1])
    ux, uy = int(u[0]), int(u[1])
    while True:
        nv = vx * vx + vy * vy
        nu = ux * ux + uy * uy
        if nv > nu:
            vx, vy, ux, uy = ux, uy, vx, vy
            nv = nu
        if nv == 0:
            break
        dot = vx * ux + vy * uy
        mu = (2 * dot + nv) // (2 * nv) if dot >= 0 else -((2 * (-dot) + nv) // (2 * nv))
        if mu == 0:
            break
        ux -= mu * vx
        uy -= mu * vy
    return (vx, vy), (ux, uy)


def glv_c_reduce_point(pt: Point, C: int, a: int = 1, b: int = -1, p: int = P, n_order: int = N) -> Point:
    """
    GLV-ускоренное умножение [C^-1]pt через 2D-расщепление скаляра в (~127b, ~127b) (H145).
    Для делителей с коротким прямым обратным |C^-1|_signed <= 116b (напр. (N-1)//p7 -> 109b)
    или вырожденной второй компонентой u2=0 использует прямой путь без GLV-накладных расходов.
    """
    if pt is None:
        return None
    invC = analytic_c_inv(C, a, b, n_order) if (a * n_order + b) % C == 0 else pow(C, -1, n_order)
    if n_order == N and p == P:
        s_inv = invC if invC <= (n_order // 2) else invC - n_order
        if abs(s_inv).bit_length() <= 116:
            return ec_mul(s_inv, pt, p, n_order)
        u1, u2 = glv_decompose(invC, n_order=n_order, lam=LAMBDA)
        if u2 == 0:
            return ec_mul(u1, pt, p, n_order)
        if u1 == 0:
            phi_pt = ((BETA * pt[0]) % p, pt[1])
            return ec_mul(u2, phi_pt, p, n_order)
        phi_pt = ((BETA * pt[0]) % p, pt[1])
        return ec_add(ec_mul(u1, pt, p, n_order), ec_mul(u2, phi_pt, p, n_order), p)
    return ec_mul(invC, pt, p, n_order)


def reduce_point_mod_c(
    pt: Point,
    r: int,
    C: int,
    branchless: bool = False,
    p: int = P,
    n_order: int = N,
) -> Point:
    """
    Редукция точки [k]G при известном r = k mod C в [(k - r)//C]G (H146, H150).
    При branchless=True не использует условное ветвление на r==0 (через сдвиг +[C-r]G и -G).
    """
    r_mod = r % C
    if pt is None:
        return None
    invC = pow(C, -1, n_order)
    if branchless:
        shifted = ec_add(pt, ec_mul((C - r_mod) % n_order, G, p, n_order), p)
        red_shift = glv_c_reduce_point(shifted, C, p=p, n_order=n_order) if p == P and n_order == N else ec_mul(invC, shifted, p, n_order)
        return ec_add(red_shift, ec_neg(G, p), p)
    base = ec_add(pt, ec_neg(ec_mul(r_mod, G, p, n_order), p), p) if r_mod > 0 else pt
    if base is None:
        return None
    return glv_c_reduce_point(base, C, p=p, n_order=n_order) if p == P and n_order == N else ec_mul(invC, base, p, n_order)


def s3_next_x_only(x_prev: int, x_curr: int, x_step: int, p: int = P, curve_b: int = 7) -> int:
    """Один X-only шаг по Виета-формуле Семаева S_3 без Y-координат (H52, H148)."""
    num = (2 * ((x_curr + x_step) * x_curr * x_step + 2 * curve_b)) % p
    den = pow((x_curr - x_step) % p, -2, p)
    return (num * den - x_prev) % p


def montgomery_s3_ladder(k: int, x_base: int, x_double: int, p: int = P, curve_b: int = 7) -> Optional[int]:
    """Чистый X-only Монтгомери-леддер на S_3 без использования Y (H53)."""
    if k == 0:
        return None
    if k == 1:
        return x_base % p
    if k == 2:
        return x_double % p
    x0, x1 = x_base % p, x_double % p  # (P, 2P) -> разность всегда x_base!
    for bit in bin(k)[3:]:
        if bit == "0":
            # (2*x0, x0+x1) -> x0' = X(2*m*P), x1' = X((2m+1)*P)
            x1_new = s3_next_x_only(x_base, x0, x1, p=p, curve_b=curve_b)
            # X(2*x0) через S_3-дублирование при (x_P, x_P) -> используем формулу удвоения X:
            # x(2Q) = (x^4 - 8*b*x) / (4*(x^3 + b))
            x0_3 = pow(x0, 3, p)
            x0_new = ((x0 * x0_3 - 8 * curve_b * x0) * pow((4 * (x0_3 + curve_b)) % p, -1, p)) % p
            x0, x1 = x0_new, x1_new
        else:
            x0_new = s3_next_x_only(x_base, x0, x1, p=p, curve_b=curve_b)
            x1_3 = pow(x1, 3, p)
            x1_new = ((x1 * x1_3 - 8 * curve_b * x1) * pow((4 * (x1_3 + curve_b)) % p, -1, p)) % p
            x0, x1 = x0_new, x1_new
    return x0


def s3_poly_homog(
    x1: int, z1: int, x2: int, z2: int, x3: int, z3: int, p: int = P, curve_b: int = 7
) -> int:
    """
    Проективно гомогенизированный полином Семаева S_3(X_i : Z_i) (гипотеза H152).
    Корректно обрабатывает бесконечно удалённую точку O (Z = 0).
    """
    a12 = (x1 * z2 - x2 * z1) % p
    s12 = (x1 * z2 + x2 * z1) % p
    p12 = (x1 * x2) % p
    q12 = (z1 * z2) % p
    t1 = (a12 * a12 * x3 * x3) % p
    t2 = (-2 * (s12 * p12 + 2 * curve_b * q12 * q12) * x3 * z3) % p
    t3 = ((p12 * p12 - 4 * curve_b * q12 * s12) * z3 * z3) % p
    return (t1 + t2 + t3) % p


def division_poly_x_eval(m: int, x: int, p: int = P, curve_b: int = 7) -> Optional[int]:
    """
    Чисто X-координатная рекурсия делительных полиномов psi_m(x) над F_p (гипотеза H36):
    возвращает x([m]Q) = x - (psi_{m-1}*psi_{m+1}) / psi_m^2 без использования Y-координаты.
    """
    if m <= 0:
        return None
    if m == 1:
        return x % p
    x = x % p
    u = (4 * (pow(x, 3, p) + curve_b)) % p  # (2*y)^2 mod p
    u2 = (u * u) % p
    memo: Dict[int, int] = {
        0: 0,
        1: 1,
        2: 1,
        3: (3 * pow(x, 4, p) + 12 * curve_b * x) % p,
        4: (2 * (pow(x, 6, p) + 20 * curve_b * pow(x, 3, p) - 8 * curve_b * curve_b)) % p,
    }

    def f_rec(n: int) -> int:
        if n in memo:
            return memo[n]
        k = n // 2
        if n & 1:
            t1 = (f_rec(k + 2) * pow(f_rec(k), 3, p)) % p
            t2 = (f_rec(k - 1) * pow(f_rec(k + 1), 3, p)) % p
            res = (u2 * t1 - t2) % p if (k % 2 == 0) else (t1 - u2 * t2) % p
        else:
            fkm1 = f_rec(k - 1)
            fkp1 = f_rec(k + 1)
            res = (f_rec(k) * (f_rec(k + 2) * fkm1 * fkm1 - f_rec(k - 2) * fkp1 * fkp1)) % p
        memo[n] = res
        return res

    fm = f_rec(m)
    if fm == 0:
        return None
    fm_m1 = f_rec(m - 1)
    fm_p1 = f_rec(m + 1)
    num = (fm_m1 * fm_p1) % p
    den = (fm * fm) % p
    if m & 1:
        num = (num * u) % p
    else:
        den = (den * u) % p
    if den == 0:
        return None
    return (x - num * pow(den, -1, p)) % p


def glv_6orbit_canon_x(x: int, p: int = P, beta: int = BETA) -> int:
    """
    Канонический представитель 6-орбиты {±P, ±[LAMBDA]P, ±[LAMBDA^2]P} за O(1):
    min(x, beta*x mod p, beta^2*x mod p).
    """
    x0 = x % p
    x1 = (beta * x0) % p
    x2 = (beta * x1) % p
    return min(x0, x1, x2)


CURVE_PROFILES: Dict[str, Dict[str, int]] = {
    "secp256k1": {"order": N},
    "nist_p256": {
        "order": 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551,
    },
    "stark_curve": {
        "order": 3618502788666131213697322783095070105526743751716087489154079457884512865583,
    },
    "bls12_381_fr": {
        "order": 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001,
    },
    "ed25519": {
        "order": (1 << 252) + 27742317777372353535851937790883648493,
    },
}
