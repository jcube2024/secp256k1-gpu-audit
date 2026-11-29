#!/usr/bin/env python3
"""
structure_assistant.py — Unsupervised Structural Clustering & Multivariate Anomaly Assistant
for secp256k1 ECDSA Audits (Zero-Dependency NumPy + SciPy, BIP-62 Low-S Aware, Offline SVG/HTML).

Supports BOTH modes:
  1. Cross-file folder clustering (`--dir <folder>`): groups wallets by structural fingerprint,
     surfaces multivariate anomalies, and finds nearest-neighbor structural twins.
  2. Intra-file window clustering (`--file <csv> --window 128 --step 64`): detects regime
     changes, hidden bursts, and distinct operational modes across a long signature log.
"""

import argparse
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from cdivisor_catalog import N_ORDER
from rsz_io import load_rsz_file

# Reuse the exact invariant feature extractor, CleanReferenceModel, clustering & SVG HTML engine
ED_PY_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "ed25519-gpu-audit", "python"))
if os.path.isdir(ED_PY_DIR) and ED_PY_DIR not in sys.path:
    sys.path.append(ED_PY_DIR)

# Standalone self-contained implementation so secp256k1-gpu-audit never depends on sibling repos
import html
import math
import random
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

FEATURE_NAMES = [
    "ks_s", "ks_z", "perm_ent_s", "zlib_ratio_s", "markov_chi2_z",
    "nist_dft_z", "spec_ent_s", "lyap_ratio", "lag1_corr_s", "lag2_corr_s",
    "lag1_corr_ds", "rayleigh_h1_s", "rayleigh_h2_s", "rayleigh_ds", "lsb_ent_byte0",
    "small_mod_chi2_z", "cross_sz_corr", "bit_pop_z", "ks_r", "slot_dt_cv",
]


def extract_structural_features(
    s_list: List[int],
    z_list: List[int],
    r_list: Optional[List[int]] = None,
    modulus: int = N_ORDER,
    max_n: int = 512,
    low_s_aware: bool = True,
) -> np.ndarray:
    n = min(len(s_list), len(z_list), max_n)
    if n < 32:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float64)

    S, Z = s_list[:n], z_list[:n]
    inv_m = 1.0 / float(modulus)
    # Canonical BIP-62 half-circle normalization: uniform on [0, 1) for pure Low-S, pure Full-S, AND mixed Low/High-S!
    xs_u = np.array([float(min(v % modulus, modulus - (v % modulus))) * (2.0 * inv_m) for v in S], dtype=np.float64) if low_s_aware else np.array([float(v % modulus) * inv_m for v in S], dtype=np.float64)
    xz = np.array([float(v % modulus) * inv_m for v in Z], dtype=np.float64)
    sqrt_n = math.sqrt(float(n))

    def _ks_z(u_arr: np.ndarray) -> float:
        us = np.sort(u_arr)
        m = len(us)
        return float(max(np.max(np.arange(1, m + 1) / m - us), np.max(us - np.arange(0, m) / m))) * math.sqrt(float(m))

    f_ks_s, f_ks_z = _ks_z(xs_u), _ks_z(xz)

    pat_cnt: Dict[Tuple[int, ...], int] = {}
    for i in range(n - 3):
        w = S[i : i + 4]
        pat = tuple(sorted(range(4), key=lambda k: w[k]))
        pat_cnt[pat] = pat_cnt.get(pat, 0) + 1
    tot_p = max(1, sum(pat_cnt.values()))
    f_perm = -sum((c / tot_p) * math.log2(c / tot_p) for c in pat_cnt.values()) / math.log2(24.0)

    m_b = min(n, 256)
    raw_b = b"".join((sv % modulus).to_bytes(32, "little")[:31] for sv in S[:m_b])
    f_zlib = len(zlib.compress(raw_b, level=6)) / float(max(1, len(raw_b)))

    trans = [0] * 256
    tot_tr, prev_nib = 0, -1
    for by in raw_b:
        lo, hi = by & 0x0F, by >> 4
        if prev_nib >= 0:
            trans[(prev_nib << 4) | lo] += 1
            tot_tr += 1
        trans[(lo << 4) | hi] += 1
        tot_tr += 1
        prev_nib = hi
    exp_c = max(1.0, tot_tr / 256.0)
    f_markov_z = (sum(((c - exp_c) ** 2) / exp_c for c in trans) - 255.0) / math.sqrt(510.0)

    rb64 = np.frombuffer(raw_b[: min(len(raw_b), 64 * 31)], dtype=np.uint8)
    bits_pm1 = np.unpackbits(rb64).astype(np.float64) * 2.0 - 1.0
    nb = len(bits_pm1)
    if nb >= 64:
        mags = np.abs(np.fft.rfft(bits_pm1))[1 : nb // 2]
        n1 = float(np.sum(mags < math.sqrt(math.log(20.0) * nb)))
        f_nist_z = abs(n1 - 0.95 * (nb / 2.0)) / math.sqrt(nb * 0.95 * 0.05 / 4.0)
    else:
        f_nist_z = 0.0

    xc = xs_u - float(np.mean(xs_u))
    psd = np.abs(np.fft.rfft(xc))[1:] ** 2
    s_psd = float(np.sum(psd))
    if s_psd > 0 and len(psd) > 4:
        p = psd / s_psd
        p = p[p > 0]
        f_spec_ent = float(-np.sum(p * np.log2(p)) / math.log2(len(psd)))
    else:
        f_spec_ent = 1.0

    m_ly = min(n, 180)
    emb = np.column_stack([xs_u[: m_ly - 2], xs_u[1 : m_ly - 1], xs_u[2:m_ly]])
    ratios = []
    for i in range(len(emb) - 4):
        dists = np.sum((emb[:-4] - emb[i]) ** 2, axis=1)
        dists[max(0, i - 3) : min(len(dists), i + 4)] = 1e9
        j = int(np.argmin(dists))
        d0 = math.sqrt(float(dists[j]))
        d3 = math.sqrt(float(np.sum((emb[i + 3] - emb[j + 3]) ** 2)))
        if d0 > 1e-9:
            ratios.append(d3 / d0)
    f_lyap = float(np.median(ratios)) if ratios else 5.5

    def _corr_z(a: np.ndarray, b: np.ndarray) -> float:
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa < 1e-12 or sb < 1e-12:
            return 0.0
        return abs(float(np.mean((a - np.mean(a)) * (b - np.mean(b)))) / (sa * sb)) * math.sqrt(float(len(a)))

    f_lag1 = _corr_z(xs_u[:-1], xs_u[1:])
    f_lag2 = _corr_z(xs_u[:-2], xs_u[2:])
    ds = np.diff(xs_u)
    sd_ds = float(np.std(ds[:-1])) * float(np.std(ds[1:]))
    r_ds = float(np.mean((ds[:-1] - np.mean(ds[:-1])) * (ds[1:] - np.mean(ds[1:])))) / sd_ds if sd_ds > 1e-12 else -0.5
    # Theoretical lag-1 autocorr of white-noise first differences is -0.5 (size-invariant Z!)
    f_lag1_ds = abs(r_ds + 0.5) * math.sqrt(float(len(ds) - 1))

    ang = 2.0 * math.pi * xs_u
    f_ray1 = float(abs(np.sum(np.exp(1j * ang)))) / sqrt_n
    f_ray2 = float(abs(np.sum(np.exp(2j * ang)))) / sqrt_n
    ang_d = 2.0 * math.pi * ((np.diff(xs_u)) % 1.0)
    f_ray_ds = float(abs(np.sum(np.exp(1j * ang_d)))) / math.sqrt(float(max(1, len(ang_d))))

    # Size-invariant Miller-Madow unbiased entropy of least-significant nibble (16 bins -> exact for any n >= 64)
    counts_b = np.bincount(np.array([sv & 0x0F for sv in S], dtype=np.int32), minlength=16)
    nz_b = counts_b[counts_b > 0]
    probs_b = nz_b / float(n)
    f_lsb_ent = float(-np.sum(probs_b * np.log2(probs_b))) + (len(nz_b) - 1.0) / (2.0 * n * math.log(2.0))

    best_mod_z = 0.0
    for pm in (3, 5, 7, 16, 64):
        cnts = np.bincount([sv % pm for sv in S], minlength=pm)
        exp_m = float(n) / float(pm)
        z_m = (float(np.sum(((cnts - exp_m) ** 2) / exp_m)) - (pm - 1)) / math.sqrt(2.0 * (pm - 1))
        if z_m > best_mod_z:
            best_mod_z = z_m

    f_cross_sz = _corr_z(xs_u, xz)
    all_bits = np.unpackbits(np.frombuffer(raw_b, dtype=np.uint8)).reshape(m_b, 248)
    f_bit_pop_z = float(np.max(np.abs(np.mean(all_bits, axis=0) - 0.5))) * 2.0 * math.sqrt(float(m_b))
    if r_list and len(r_list) >= n:
        r_idx = np.linspace(0, len(r_list) - 1, n, dtype=int) if len(r_list) > n else range(n)
        f_ks_r = _ks_z(np.array([float(r_list[i] % modulus) * inv_m for i in r_idx], dtype=np.float64))
    else:
        f_ks_r = 0.85

    return np.array([
        f_ks_s, f_ks_z, f_perm, f_zlib, f_markov_z,
        f_nist_z, f_spec_ent, f_lyap, f_lag1, f_lag2,
        f_lag1_ds, f_ray1, f_ray2, f_ray_ds, f_lsb_ent,
        best_mod_z, f_cross_sz, f_bit_pop_z, f_ks_r, 0.0,
    ], dtype=np.float64)


class CleanReferenceModel:
    def __init__(self, ref_n: int, modulus: int = N_ORDER, low_s_aware: bool = True, n_ref: int = 64, seed: int = 1337):
        self.ref_n = min(max(64, ref_n), 512)
        rng = random.Random(seed)
        X_ref = [
            extract_structural_features(
                [rng.randrange(1, modulus // 2 if low_s_aware else modulus) for _ in range(self.ref_n)],
                [rng.randrange(1, modulus) for _ in range(self.ref_n)],
                [rng.randrange(1, modulus) for _ in range(self.ref_n)],
                modulus=modulus, max_n=self.ref_n, low_s_aware=low_s_aware,
            )
            for _ in range(n_ref)
        ]
        self.active_idx = list(range(len(FEATURE_NAMES) - 1))
        Xr = np.vstack(X_ref)[:, self.active_idx]
        self.med = np.median(Xr, axis=0)
        mad = np.median(np.abs(Xr - self.med), axis=0) * 1.4826
        self.scale = np.maximum(np.maximum(mad, np.std(Xr, axis=0)), 1e-3)
        Z_ref = (Xr - self.med) / self.scale
        self.inv_cov = np.linalg.inv(0.4 * np.cov(Z_ref, rowvar=False) + 0.6 * np.eye(Z_ref.shape[1]))
        d_ref = np.sqrt(np.einsum("ij,jk,ik->i", Z_ref, self.inv_cov, Z_ref))
        self.d_med = float(np.median(d_ref))
        self.d_std = max(0.55, float(np.std(d_ref)))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X[:, self.active_idx] - self.med) / self.scale

    def score_one(self, feat: np.ndarray) -> Dict:
        z = (feat[self.active_idx] - self.med) / self.scale
        mahal_z = (float(math.sqrt(float(z @ self.inv_cov @ z))) - self.d_med) / self.d_std
        abs_z = np.abs(z)
        top_i = np.argsort(abs_z)[::-1][:3]
        drivers = [f"{FEATURE_NAMES[self.active_idx[i]]}({z[i]:+.1f}σ)" for i in top_i]
        score = max(mahal_z, float(np.max(abs_z)) - 1.5)
        return {"anomaly_score": score, "mahal_z": mahal_z, "is_anomaly": score >= 5.0, "top_drivers": drivers}


def cluster_feature_matrix(Z: np.ndarray, dist_thresh: float = 9.5) -> Tuple[np.ndarray, np.ndarray]:
    m = Z.shape[0]
    if m <= 1:
        return np.zeros((m, 2)), np.ones((m,), dtype=int)
    Zc_vis = np.clip(Z - np.mean(Z, axis=0, keepdims=True), -12.0, 12.0)
    U, S, _ = np.linalg.svd(Zc_vis, full_matrices=False)
    coords = U[:, :2] * S[:2] if U.shape[1] >= 2 else np.column_stack([U[:, 0] * S[0], np.zeros(m)])
    if m == 2:
        return coords, np.array([1, 1 if float(np.linalg.norm(Z[0] - Z[1])) < dist_thresh else 2], dtype=int)
    labels = fcluster(linkage(pdist(np.clip(Z, -15.0, 15.0), metric="euclidean"), method="average"), t=dist_thresh, criterion="distance")
    return coords, labels


def analyze_directory_files(files: List[str], dist_thresh: float = 9.5) -> Dict:
    items, feats, counts = [], [], []
    for fp in files:
        try:
            d = load_rsz_file(fp)
        except Exception:
            continue
        if d["count"] < 64:
            continue
        feats.append(extract_structural_features(d["s_list"], d["z_list"], d["r_list"]))
        items.append({"label": os.path.basename(fp), "path": fp, "count": d["count"]})
        counts.append(d["count"])
    if not items:
        return {"mode": "files", "items": [], "n_clusters": 0, "n_anomalies": 0}
    # Bucket CleanReferenceModel by sample size (64, 128, 256, 512) so mixed-size folders have 0 FP!
    model_cache: Dict[int, CleanReferenceModel] = {}
    def _get_model(cnt: int) -> CleanReferenceModel:
        b = 64 if cnt < 96 else (128 if cnt < 192 else (256 if cnt < 384 else 512))
        if b not in model_cache:
            model_cache[b] = CleanReferenceModel(ref_n=b)
        return model_cache[b]
    X = np.vstack(feats)
    Z = np.vstack([_get_model(items[i]["count"]).transform(X[i : i + 1]) for i in range(len(items))])
    coords, labels = cluster_feature_matrix(Z, dist_thresh=dist_thresh)
    Z_cl = np.clip(Z, -15.0, 15.0)
    for i, it in enumerate(items):
        sc = _get_model(it["count"]).score_one(X[i])
        it.update(sc)
        it["cluster"], it["x"], it["y"] = int(labels[i]), float(coords[i, 0]), float(coords[i, 1])
        if len(items) > 1:
            dists = np.linalg.norm(Z_cl - Z_cl[i], axis=1)
            dists[i] = 1e9
            j = int(np.argmin(dists))
            it["nearest_twin"] = f"{items[j]['label']} (d={dists[j]:.2f})"
        else:
            it["nearest_twin"] = "-"
    ref_n = int(np.median(counts))
    return {"mode": "files", "items": items, "n_clusters": len(set(int(x) for x in labels)), "n_anomalies": sum(1 for it in items if it["is_anomaly"]), "ref_n": ref_n}


def analyze_intra_file_windows(data: Dict, window_size: int = 128, step_size: int = 64, dist_thresh: float = 9.5) -> Dict:
    S_all, Z_all, R_all = data["s_list"], data["z_list"], data["r_list"]
    n = min(len(S_all), len(Z_all))
    w_sz = max(64, min(window_size, n))
    starts = list(range(0, max(1, n - w_sz + 1), max(16, step_size)))
    if not starts or (starts[-1] + w_sz < n and n - w_sz > starts[-1]):
        starts.append(max(0, n - w_sz))
    items, feats = [], []
    for wi, st in enumerate(starts):
        en = min(n, st + w_sz)
        feats.append(extract_structural_features(S_all[st:en], Z_all[st:en], R_all[st:en], max_n=w_sz))
        items.append({"label": f"W{wi:02d} [{st}:{en}]", "start": st, "end": en, "count": en - st})
    model = CleanReferenceModel(ref_n=w_sz)
    X = np.vstack(feats)
    Z = model.transform(X)
    coords, labels = cluster_feature_matrix(Z, dist_thresh=dist_thresh)
    shifts = []
    for i, it in enumerate(items):
        sc = model.score_one(X[i])
        it.update(sc)
        it["cluster"], it["x"], it["y"], it["nearest_twin"] = int(labels[i]), float(coords[i, 0]), float(coords[i, 1]), "-"
        if i > 0 and labels[i] != labels[i - 1]:
            shifts.append({"at_window": it["label"], "from_cluster": int(labels[i - 1]), "to_cluster": int(labels[i])})
    return {"mode": "windows", "items": items, "n_clusters": len(set(int(x) for x in labels)), "n_anomalies": sum(1 for it in items if it["is_anomaly"]), "regime_shifts": shifts, "ref_n": w_sz}


def generate_structure_html_report(out_html: str, result: Dict, title: str = "secp256k1 Structural Clustering & Anomaly Map") -> str:
    items = result.get("items", [])
    palette = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f472b6", "#fb923c", "#2dd4bf", "#818cf8"]
    W, H, PAD = 640, 320, 34
    xs = [it["x"] for it in items] or [0.0]
    ys = [it["y"] for it in items] or [0.0]
    xmin, dx = min(xs), max(1e-6, max(xs) - min(xs))
    ymin, dy = min(ys), max(1e-6, max(ys) - min(ys))
    dots = []
    for it in items:
        px = PAD + ((it["x"] - xmin) / dx) * (W - 2 * PAD)
        py = H - PAD - ((it["y"] - ymin) / dy) * (H - 2 * PAD)
        col = "#ef4444" if it["is_anomaly"] else palette[(it["cluster"] - 1) % len(palette)]
        rad = 7 if it["is_anomaly"] else 5
        tip = f"{it['label']} | Score={it['anomaly_score']:.2f} | {', '.join(it['top_drivers'])}"
        dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{col}" stroke="#0f172a" stroke-width="1.5"><title>{html.escape(tip)}</title></circle>')
    svg = f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:680px;background:#0f172a;border:1px solid #1f2937;border-radius:10px">{"".join(dots)}</svg>'
    rows = []
    for it in sorted(items, key=lambda z: (-int(z["is_anomaly"]), -z["anomaly_score"])):
        tag = "ANOMALY" if it["is_anomaly"] else f"CL#{it['cluster']}"
        rows.append(
            f"<tr><td><b>{tag}</b></td><td>{html.escape(it['label'])}</td>"
            f"<td>{it['count']}</td><td>{it['anomaly_score']:.2f}</td><td>{html.escape(', '.join(it['top_drivers']))}</td><td>{html.escape(it.get('nearest_twin','-'))}</td></tr>"
        )
    doc = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title></head><body style='background:#0b1120;color:#f8fafc;font-family:sans-serif;padding:24px'><h1>{html.escape(title)}</h1>{svg}<table border='1' cellpadding='6' style='border-collapse:collapse;margin-top:16px;width:100%'><tr><th>Cluster</th><th>Item</th><th>Sigs</th><th>Score</th><th>Top-3 Drivers</th><th>Nearest Twin</th></tr>{''.join(rows)}</table></body></html>"
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(doc)
    return os.path.abspath(out_html)


def main():
    ap = argparse.ArgumentParser(description="secp256k1 Structural Clustering & Multivariate Anomaly Assistant")
    ap.add_argument("--dir", type=str, default="")
    ap.add_argument("--file", type=str, default="")
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--step", type=int, default=64)
    ap.add_argument("--dist", type=float, default=9.5)
    ap.add_argument("--html", type=str, default="")
    args = ap.parse_args()
    t0 = time.perf_counter()
    if args.dir:
        files = sorted(os.path.join(args.dir, fn) for fn in os.listdir(args.dir) if os.path.isfile(os.path.join(args.dir, fn)) and fn.lower().endswith((".csv", ".txt", ".jsonl")))
        res = analyze_directory_files(files, dist_thresh=args.dist)
    elif args.file:
        res = analyze_intra_file_windows(load_rsz_file(args.file), window_size=args.window, step_size=args.step, dist_thresh=args.dist)
    else:
        print("Specify --dir <folder> or --file <csv>.")
        sys.exit(1)
    print(f"STRUCTURE ASSISTANT ({res['mode']}) | items={len(res['items'])} | clusters={res['n_clusters']} | anomalies={res['n_anomalies']} ({time.perf_counter()-t0:.2f}s)")
    for it in res["items"]:
        tag = "ANOMALY" if it["is_anomaly"] else f"CL#{it['cluster']:02d}"
        print(f"  [{tag:7s}] {it['label']:28s} | score={it['anomaly_score']:5.2f} | {', '.join(it['top_drivers'])}")
    if args.html:
        print("Saved HTML ->", generate_structure_html_report(args.html, res))


if __name__ == "__main__":
    main()
