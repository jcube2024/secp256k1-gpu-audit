#!/usr/bin/env python3
"""
r,s,z ECDSA Signature Loader, Validator, Nonce-Reuse Checker, and Synthetic ZK Generator.

Standard ECDSA equation:
    s_i = k_i^-1 * (z_i + r_i * d) mod N
    <=> k_i = u_i + t_i * d (mod N)
where:
    t_i = r_i * s_i^-1 mod N
    u_i = z_i * s_i^-1 mod N
"""
import csv
import json
import os
import random
from typing import Dict, List, Tuple

N_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


def _parse_int(val: str) -> int:
    s = val.strip().lower()
    if s.startswith("0x"):
        return int(s, 16)
    # Heuristic: if contains hex letters a-f or length >= 60 hex chars, parse as base 16
    if any(c in "abcdef" for c in s) or len(s) >= 60:
        return int(s, 16)
    return int(s, 10)


def load_rsz_file(path: str) -> Dict:
    """
    Load ECDSA signatures in (r, s, z) format from CSV, TSV, whitespace-separated TXT, or JSONL.
    Returns dict with:
      - r_list, s_list, z_list (ints)
      - t_list, u_list (HNP scalars: t = r*s^-1 mod N, u = z*s^-1 mod N)
      - duplicates: list of (i, j) pairs with identical r_i == r_j (nonce reuse!)
      - skipped: count of malformed/header lines skipped
    """
    r_list, s_list, z_list = [], [], []
    t_list, u_list = [], []
    skipped = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            r_v = s_v = z_v = None
            if raw.startswith("{"):
                try:
                    obj = json.loads(raw)
                    r_v = _parse_int(str(obj["r"]))
                    s_v = _parse_int(str(obj["s"]))
                    z_v = _parse_int(str(obj["z"]))
                except Exception:
                    skipped += 1
                    continue
            else:
                # Support comma, semicolon, tab, or space separation
                norm = raw.replace(";", ",").replace("\t", ",")
                parts = [p.strip() for p in (norm.split(",") if "," in norm else norm.split()) if p.strip()]
                if len(parts) < 3:
                    skipped += 1
                    continue
                try:
                    r_v = _parse_int(parts[0])
                    s_v = _parse_int(parts[1])
                    z_v = _parse_int(parts[2])
                except ValueError:
                    # Likely a CSV header line like "r,s,z"
                    skipped += 1
                    continue

            if not (0 < r_v < N_ORDER and 0 < s_v < N_ORDER):
                skipped += 1
                continue
            z_v %= N_ORDER
            inv_s = pow(s_v, -1, N_ORDER)
            t_v = (r_v * inv_s) % N_ORDER
            u_v = (z_v * inv_s) % N_ORDER
            r_list.append(r_v)
            s_list.append(s_v)
            z_list.append(z_v)
            t_list.append(t_v)
            u_list.append(u_v)

    # Instant nonce-reuse check (duplicate r)
    seen_r = {}
    duplicates = []
    for idx, rv in enumerate(r_list):
        if rv in seen_r:
            duplicates.append((seen_r[rv], idx))
        else:
            seen_r[rv] = idx

    return {
        "count": len(r_list),
        "skipped": skipped,
        "r_list": r_list,
        "s_list": s_list,
        "z_list": z_list,
        "t_list": t_list,
        "u_list": u_list,
        "duplicates": duplicates,
    }


def generate_synthetic_rsz(
    out_path: str,
    leak_type: str = "msb",
    count: int = 160,
    bits: float = 6.0,
    divisor: int = 64,
    outliers: float = 0.0,
    seed: int = 20261128,
) -> Dict:
    """
    Generate a strictly synthetic Zero-Knowledge (r, s, z) CSV dataset on 256-bit secp256k1.
    The secret key d_true is NOT written to the output CSV.
    """
    rng = random.Random(seed)
    d_true = rng.randrange(1, N_ORDER)
    B_bound = int(N_ORDER / (2.0 ** bits))
    n_out = 0

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["r", "s", "z"])
        for _ in range(count):
            eff_out = outliers if outliers > 0.0 else (0.25 if leak_type == "noisy" else 0.0)
            is_outlier = (eff_out > 0.0) and (rng.random() < eff_out)
            if is_outlier or leak_type == "clean":
                k = rng.randrange(1, N_ORDER)
                if is_outlier:
                    n_out += 1
            elif leak_type in ("msb", "noisy"):
                k = rng.randrange(1, B_bound)
            elif leak_type == "bimodal":
                base = 0 if (rng.getrandbits(1) == 0) else (N_ORDER >> 1)
                k = (base + rng.randrange(1, max(2, B_bound // 2))) % N_ORDER
            elif leak_type == "trimodal":
                # Non-convex 3-interval leak: blind to BKZ, h=1 AND h=2! Only caught at h=3!
                third = N_ORDER // 3
                base = rng.randrange(3) * third
                k = (base + rng.randrange(1, max(2, B_bound // 3))) % N_ORDER
            elif leak_type == "cdiv":
                # Full 256-bit uniform k with k mod divisor == 0 (ZERO MSB leakage!)
                q = rng.randrange(1, max(2, N_ORDER // divisor))
                k = (q * divisor) % N_ORDER
                if k == 0:
                    k = divisor
            else:
                raise ValueError(f"Unknown leak_type: {leak_type}")

            r_i = rng.randrange(1, N_ORDER)
            z_i = rng.randrange(1, N_ORDER)
            # Standard ECDSA: s = k^-1 * (z + r * d) mod N
            s_i = (pow(k, -1, N_ORDER) * (z_i + r_i * d_true)) % N_ORDER
            if s_i == 0:
                s_i = 1
            w.writerow([f"0x{r_i:064x}", f"0x{s_i:064x}", f"0x{z_i:064x}"])

    return {
        "out_path": out_path,
        "count": count,
        "leak_type": leak_type,
        "bits": bits,
        "divisor": divisor,
        "outliers_actual": n_out,
        "d_true_hex": f"0x{d_true:064x}",
    }
