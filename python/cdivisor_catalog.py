#!/usr/bin/env python3
"""
Smooth C-Divisor Catalog for secp256k1 (a*N + b families + arbitrary C^-1 mod N).
Computes exact smooth divisors of N-1, N+1, 5N-21, 5N+7, 6N+1, their modular
inverses C^-1 mod N, and exact Band Structure mappings:
    k' = k * C^-1 (mod N) = (k + m(r) * N) / C,  where m(r) = (-r * N^-1) mod C.
"""
import math
from typing import Dict, List, Tuple

N_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141

# Trial primes up to 100,000 for fast smooth factorization of a*N + b
def _sieve_primes(limit: int = 100000) -> List[int]:
    is_p = bytearray(b"\x01") * (limit + 1)
    is_p[0] = is_p[1] = 0
    for i in range(2, int(limit ** 0.5) + 1):
        if is_p[i]:
            is_p[i * i : limit + 1 : i] = bytearray(len(range(i * i, limit + 1, i)))
    return [i for i, v in enumerate(is_p) if v]


_SMALL_PRIMES = _sieve_primes(100000)


def smooth_part(val: int) -> Tuple[int, List[Tuple[int, int]]]:
    """Return (smooth_divisor, [(p, exp), ...]) for primes p <= 100,000."""
    rem = abs(val)
    factors = []
    prod = 1
    for p in _SMALL_PRIMES:
        if p * p > rem:
            break
        if rem % p == 0:
            e = 0
            while rem % p == 0:
                rem //= p
                e += 1
            factors.append((p, e))
            prod *= p ** e
    return prod, factors


def build_smooth_families() -> Dict[str, dict]:
    """Analyze the 5 canonical secp256k1 smooth families (N-1, N+1, 5N-21, 5N+7, 6N+1)."""
    specs = [
        ("N-1", 1, -1),
        ("N+1", 1, +1),
        ("5N-21", 5, -21),
        ("5N+7", 5, +7),
        ("6N+1", 6, +1),
    ]
    out = {}
    for name, a, b in specs:
        val = a * N_ORDER + b
        c_smooth, facs = smooth_part(val)
        inv_c = pow(c_smooth, -1, N_ORDER)
        out[name] = {
            "a": a,
            "b": b,
            "C_smooth": c_smooth,
            "bits": math.log2(c_smooth) if c_smooth > 1 else 0.0,
            "factors": facs,
            "inv_C": inv_c,
            "N_mod_C": N_ORDER % c_smooth,
        }
    return out


def band_map(C: int, residues: List[int]) -> List[Tuple[int, int, float]]:
    """
    For any divisor C coprime to N, compute the exact band index m(r) = (-r * N^-1) mod C
    and circle angle center m(r)/C for each residue r in residues.
    """
    inv_n = pow(N_ORDER % C, -1, C)
    res = []
    for r in residues:
        m_r = (-r * inv_n) % C
        res.append((r, m_r, m_r / float(C)))
    return res


def get_probe_divisors() -> List[Tuple[str, int, int]]:
    """
    Return a curated bank of smooth C-Divisors (name, C, C^-1 mod N) for blind auditing:
      - Power-of-2 & N-1 smooth divisors (24, 48, 64, 192, plus full smooth part of N-1)
      - N+1 smooth sub-divisor
      - 5N-21 smooth sub-divisor
      - 5N+7 & 6N+1 smooth sub-divisors
    """
    fams = build_smooth_families()
    bank = [
        ("C=24 (N-1)", 24, pow(24, -1, N_ORDER)),
        ("C=48 (N-1)", 48, pow(48, -1, N_ORDER)),
        ("C=64 (N-1)", 64, pow(64, -1, N_ORDER)),
        ("C=192 (N-1)", 192, pow(192, -1, N_ORDER)),
    ]
    for name in ("N-1", "N+1", "5N-21", "5N+7", "6N+1"):
        c_val = fams[name]["C_smooth"]
        if c_val > 192:
            bank.append((f"{name} ({fams[name]['bits']:.1f}b)", c_val, fams[name]["inv_C"]))
    return bank


def print_catalog():
    fams = build_smooth_families()
    print("=== secp256k1 SMOOTH C-DIVISOR CATALOG (a*N + b FAMILIES, p <= 100,000) ===")
    for name, info in fams.items():
        fac_str = " * ".join(f"{p}^{e}" if e > 1 else f"{p}" for p, e in info["factors"][:8])
        if len(info["factors"]) > 8:
            fac_str += f" * ... ({len(info['factors'])} primes)"
        print(f"  [{name:5s}] smooth C = {info['bits']:6.2f} bits | factors: {fac_str}")
    print("\n  Example Contiguous-Arc Property (N == 1 mod 192 => m(r) = (C - r) mod C):")
    for r, m_r, frac in band_map(24, [0, 1, 2]):
        print(f"    C=24, r={r} -> band m(r)={m_r:2d} (arc [{frac:.4f}, {frac + 1/24:.4f}))")


if __name__ == "__main__":
    print_catalog()
