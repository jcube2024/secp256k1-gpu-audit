#!/usr/bin/env python3
"""
auto_pipeline.py — Fire-and-Forget, Resumable, Multi-Echelon Cross-File ECDSA Audit Pipeline.

Features:
  1. Crash-safe JSON checkpointing (`pipeline_state.json`) — Ctrl+C or reboot safe; re-running
     skips completed echelons and resumes seamlessly.
  2. True Cross-File Intelligence ("extract from each file what unlocks other files"):
     - Phase 0 Global Cross-Key Nonce Reuse & 2-pair Cross-Key GLV Reuse across ALL files.
     - Dynamic Recovered-Nonce Harvest (`known_k_pool`): whenever ANY file is solved (by any
       method), all its exact nonces k_i are indexed by GLV-canonical x-coordinate
       `min(r, beta*r mod p, beta^2*r mod p)`. Any unsolved file sharing even 1 exact or
       GLV-related nonce (k_B = +/- lambda^e * k_A) is instantly solved in O(1)!
     - Adaptive Defect Promotion (`KnowledgeBase`): if File A is solved via LSB (C=2..64),
       Mid-Bit shift, or a specific C-Divisor, the pipeline automatically enables/prioritizes
       that exact scan mode on all remaining files!
  3. 4-Echelon Optimal Scheduling (fast & highest-yield first across ALL files):
     - Echelon 0: Global Cross-Key Reuse & GLV Cross-Key Harvest (< 1s total).
     - Echelon 1: Fast Algebraic & Structural Sweep (Nonce Reuse, H89 GLV, LCG/Linear,
                  H45, H41, Toroidal Rayleigh/ResNet) (~0.2s/file).
     - Echelon 2: Adaptive GPU Dual-Lattice X-Ray (--deep-dual --ultra-xray + learned modes,
                  HARPS CCF masks, DEEP_MF, Hogbom CLEAN, Horne 1986 stack) (~4-10s/file).
     - Echelon 3: Deep Escalation (GPU RANSAC-LLL C-Divisor sweep, --dead-zone for >=1k sigs,
                  --insane-xray BKZ-36 + --lsb + --full-bits for Grey-Zone suspects).
     - Echelon 4: Heavy 3.0-bit Wagner 8-sum advisory / queue for clean >=50k-sig files.

Strictly Zero-Knowledge: every recovered private key d is verified against secp256k1 G
and independent signature consensus before being accepted or propagated.
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Set, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import cdiv_auto_audit as ca

SECP_P = ca.SECP_P
N_ORDER = ca.N_ORDER
GLV_LAMBDA = ca.GLV_LAMBDA
GLV_LAMBDA2 = ca.GLV_LAMBDA2
# secp256k1 GLV endomorphism beta (cube root of 1 mod p): psi(x, y) = (beta*x mod p, y) = lambda * P
GLV_BETA = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE
GLV_BETA2 = (GLV_BETA * GLV_BETA) % SECP_P


def glv_canonical_r(r: int) -> int:
    """Return canonical GLV-orbit representative min(r, beta*r mod p, beta^2*r mod p)."""
    r1 = (r * GLV_BETA) % SECP_P
    r2 = (r * GLV_BETA2) % SECP_P
    return min(r, r1, r2)


def verify_key_on_file(d_cand: int, data: Dict, min_check: int = 5) -> bool:
    """Strict Zero-Knowledge verification: check [k_i]G.x == r_i on independent signatures."""
    if not (1 <= d_cand < N_ORDER):
        return False
    n = data["count"]
    step = max(1, n // min_check)
    checked = 0
    matched = 0
    for i in range(0, n, step):
        r, s, z = data["r_list"][i], data["s_list"][i], data["z_list"][i]
        k = (pow(s, -1, N_ORDER) * (z + r * d_cand)) % N_ORDER
        pt = ca.ec_mul_g(k)
        checked += 1
        if pt is not None and (pt[0] % N_ORDER) == r:
            matched += 1
        if checked >= min_check:
            break
    return checked >= 2 and matched == checked


def harvest_nonces_from_solved(
    fpath: str, d_key: int, data: Dict, known_k_pool: Dict[int, Tuple[int, int, str]]
) -> int:
    """
    Extract all exact nonces k_i from a solved file and index them by GLV-canonical r.
    Returns number of newly indexed nonces.
    """
    added = 0
    bname = os.path.basename(fpath)
    for r, s, z in zip(data["r_list"], data["s_list"], data["z_list"]):
        k = (pow(s, -1, N_ORDER) * (z + r * d_key)) % N_ORDER
        cr = glv_canonical_r(r)
        if cr not in known_k_pool:
            known_k_pool[cr] = (r, k, bname)
            added += 1
    return added


def try_unlock_from_nonce_pool(
    fpath: str, data: Dict, known_k_pool: Dict[int, Tuple[int, int, str]]
) -> Optional[Tuple[int, str]]:
    """
    Check if ANY signature in `data` shares an exact OR GLV-related nonce with `known_k_pool`.
    Even 1 single matching signature instantly recovers the full 256-bit private key!
    """
    if not known_k_pool:
        return None
    for r_b, s_b, z_b in zip(data["r_list"], data["s_list"], data["z_list"]):
        cr = glv_canonical_r(r_b)
        if cr not in known_k_pool:
            continue
        r_a, k_a, src_name = known_k_pool[cr]
        # Determine GLV exponent e in {0, 1, 2} such that r_b == beta^e * r_a (mod p)
        e_match = -1
        if r_b == r_a:
            e_match = 0
        elif r_b == (r_a * GLV_BETA) % SECP_P:
            e_match = 1
        elif r_b == (r_a * GLV_BETA2) % SECP_P:
            e_match = 2
        if e_match < 0:
            continue
        lam_pow = 1 if e_match == 0 else (GLV_LAMBDA if e_match == 1 else GLV_LAMBDA2)
        k_base = (k_a * lam_pow) % N_ORDER
        r_inv = pow(r_b, -1, N_ORDER)
        for sgn in (1, -1):
            k_cand = k_base if sgn == 1 else (N_ORDER - k_base) % N_ORDER
            d_cand = ((s_b * k_cand - z_b) * r_inv) % N_ORDER
            if verify_key_on_file(d_cand, data, min_check=4):
                rel = "EXACT_NONCE" if e_match == 0 else f"GLV_LAMBDA^{e_match}"
                return d_cand, f"CROSS_FILE_CASCADE ({rel} harvested from {src_name})"
    return None


def cross_file_glv_2pair_scan(
    file_cache: Dict[str, Dict]
) -> List[Tuple[str, int, str]]:
    """
    Echelon 0: Detect BOTH exact Cross-Key Nonce Reuse AND 2-pair Cross-Key GLV Reuse
    across all files in O(total_sigs).
    """
    # Map canonical_r -> list of (fpath, r, s, z)
    orbit_map: Dict[int, List[Tuple[str, int, int, int]]] = {}
    for fpath, data in file_cache.items():
        for r, s, z in zip(data["r_list"], data["s_list"], data["z_list"]):
            cr = glv_canonical_r(r)
            orbit_map.setdefault(cr, []).append((fpath, r, s, z))

    # Group cross-file collisions by unordered file pair (fa, fb)
    pair_hits: Dict[Tuple[str, str], List[Tuple[Tuple[int, int, int], Tuple[int, int, int], int]]] = {}
    for cr, entries in orbit_map.items():
        if len(entries) < 2:
            continue
        # Only inspect distinct files
        by_file: Dict[str, Tuple[int, int, int]] = {}
        for fp, r, s, z in entries:
            if fp not in by_file:
                by_file[fp] = (r, s, z)
        if len(by_file) < 2:
            continue
        fps = sorted(by_file.keys())
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                fa, fb = fps[i], fps[j]
                ra, sa, za = by_file[fa]
                rb, sb, zb = by_file[fb]
                e_m = 0 if rb == ra else (1 if rb == (ra * GLV_BETA) % SECP_P else (2 if rb == (ra * GLV_BETA2) % SECP_P else -1))
                if e_m >= 0:
                    pair_hits.setdefault((fa, fb), []).append(((ra, sa, za), (rb, sb, zb), e_m))

    solved: Dict[str, Tuple[int, str]] = {}
    for (fa, fb), cols in pair_hits.items():
        if len(cols) < 2:
            continue
        # Solve 2x2 linear system for (d_a, d_b) across sign combos (sgn1, sgn2) in {+1, -1}^2:
        # k_b = sgn * lam^e * k_a  =>  sb^-1 (zb + rb*db) = c * sa^-1 (za + ra*da)
        (ra1, sa1, za1), (rb1, sb1, zb1), e1 = cols[0]
        (ra2, sa2, za2), (rb2, sb2, zb2), e2 = cols[1]
        l1 = 1 if e1 == 0 else (GLV_LAMBDA if e1 == 1 else GLV_LAMBDA2)
        l2 = 1 if e2 == 0 else (GLV_LAMBDA if e2 == 1 else GLV_LAMBDA2)
        sa1_i, sb1_i = pow(sa1, -1, N_ORDER), pow(sb1, -1, N_ORDER)
        sa2_i, sb2_i = pow(sa2, -1, N_ORDER), pow(sb2, -1, N_ORDER)

        found_pair = False
        for sg1 in (1, -1):
            c1 = (sg1 * l1) % N_ORDER
            # A1*da - B1*db = R1
            A1 = (c1 * ra1 * sa1_i) % N_ORDER
            B1 = (rb1 * sb1_i) % N_ORDER
            R1 = (zb1 * sb1_i - c1 * za1 * sa1_i) % N_ORDER
            for sg2 in (1, -1):
                c2 = (sg2 * l2) % N_ORDER
                A2 = (c2 * ra2 * sa2_i) % N_ORDER
                B2 = (rb2 * sb2_i) % N_ORDER
                R2 = (zb2 * sb2_i - c2 * za2 * sa2_i) % N_ORDER
                det = (A1 * (-B2) - (-B1) * A2) % N_ORDER
                if det == 0:
                    continue
                det_i = pow(det, -1, N_ORDER)
                da = ((R1 * (-B2) - (-B1) * R2) * det_i) % N_ORDER
                db = ((A1 * R2 - R1 * A2) * det_i) % N_ORDER
                if verify_key_on_file(da, file_cache[fa], 4) and verify_key_on_file(db, file_cache[fb], 4):
                    tag = "CROSS_KEY_NONCE_REUSE" if (e1 == 0 and e2 == 0) else "CROSS_KEY_GLV_REUSE"
                    if fa not in solved:
                        solved[fa] = (da, f"{tag} (paired with {os.path.basename(fb)})")
                    if fb not in solved:
                        solved[fb] = (db, f"{tag} (paired with {os.path.basename(fa)})")
                    found_pair = True
                    break
            if found_pair:
                break

    return [(fp, d, m) for fp, (d, m) in solved.items()]


def load_dedup_file(fpath: str) -> Dict:
    data = ca.load_rsz_file(fpath)
    seen = set()
    keep = []
    for i in range(data["count"]):
        k = (data["r_list"][i], data["s_list"][i], data["z_list"][i])
        if k not in seen:
            seen.add(k)
            keep.append(i)
    if len(keep) < data["count"]:
        for key in ("r_list", "s_list", "z_list", "t_list", "u_list"):
            data[key] = [data[key][i] for i in keep]
        data["count"] = len(keep)
        seen_r = {}
        dups_r = []
        for idx_i, rv in enumerate(data["r_list"]):
            if rv in seen_r:
                dups_r.append((seen_r[rv], idx_i))
            else:
                seen_r[rv] = idx_i
        data["duplicates"] = dups_r
    return data


def save_state(state_path: str, state: Dict) -> None:
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, state_path)


def run_echelon1_fast(fpath: str, data: Dict) -> Optional[Tuple[int, str]]:
    """Echelon 1: Ultra-fast algebraic & structural checks (~0.1-0.2s/file)."""
    n = data["count"]
    # 1. Same-key Nonce Reuse
    if data["duplicates"]:
        for i1, i2 in data["duplicates"]:
            r1, s1, z1 = data["r_list"][i1], data["s_list"][i1], data["z_list"][i1]
            r2, s2, z2 = data["r_list"][i2], data["s_list"][i2], data["z_list"][i2]
            if r1 == r2 and s1 != s2 and (s1 + s2) % N_ORDER != 0:
                for s2_eff in (s2, (N_ORDER - s2) % N_ORDER):
                    ds = (s1 - s2_eff) % N_ORDER
                    if ds == 0:
                        continue
                    k = ((z1 - z2) * pow(ds, -1, N_ORDER)) % N_ORDER
                    d = ((s1 * k - z1) * pow(r1, -1, N_ORDER)) % N_ORDER
                    if verify_key_on_file(d, data, 4):
                        return d, "E1_NONCE_REUSE"

    # 2. H89 GLV-Related Nonces within same file
    glv_res = ca.check_glv_related_nonces_h89(data)
    if glv_res is not None:
        d_rec, detail_s = glv_res
        if verify_key_on_file(d_rec, data, 4):
            return d_rec, f"E1_H89_GLV ({detail_s})"

    # 3. Linear Step / Affine LCG
    lcg_res = ca.check_lcg_and_linear_nonces(data["t_list"], data["u_list"])
    if lcg_res is not None:
        mode_s, d_rec = lcg_res[0], lcg_res[1]
        if verify_key_on_file(d_rec, data, 4):
            return d_rec, f"E1_{mode_s}"

    # 3.5. Ported Cantor-Zassenhaus Algebraic PRNG Suite (18 PRNGs) & Breitner-Heninger Fast LLL/HKZ (4..24 sigs)
    try:
        import secp256k1_advanced_hypotheses as sah

        prng_hit = sah.check_secp_algebraic_prngs(data, verify_key_on_file)
        if prng_hit is not None:
            return prng_hit[0], f"E1_{prng_hit[1]}"
        bh_hit = sah.check_breitner_heninger_fast_lll_secp(data, verify_key_on_file)
        if bh_hit is not None:
            return bh_hit[0], f"E1_{bh_hit[1]}"
    except Exception:
        pass

    # 4. H45 Diff-Pairs & H41 Near-C-Divisor
    fams = ca.build_smooth_families()
    h45 = ca.check_diff_divisible_pairs_h45(data["t_list"], data["u_list"], fams)
    if h45 is not None:
        h_name, _, d_rec, _, _ = h45
        if verify_key_on_file(d_rec, data, 4):
            return d_rec, f"E1_H45_DIFF_{h_name}"

    h41 = ca.check_near_c_divisor_h41(data["t_list"], data["u_list"], fams, noise_bits=16)
    if h41 is not None:
        h_name, _, d_rec, _, _ = h41
        if verify_key_on_file(d_rec, data, 4):
            return d_rec, f"E1_H41_NEAR_{h_name}"

    return None


def solve_xray_verdict(
    br: Dict, data: Dict
) -> Optional[Tuple[int, str, Dict]]:
    """Closed-loop solver for any non-CLEAN GPU X-Ray verdict; returns (d, method, defect_info)."""
    w0, w1 = br["win_slice"]
    sl_t, sl_u = data["t_list"][w0:w1], data["u_list"][w0:w1]
    verdict = br["verdict"]
    bh_k = br["best_h"][0]

    if verdict.startswith("EXT_"):
        em = br["ext_mode"]
        if em.startswith("MIDBIT_SHIFT"):
            sh = int(em.replace("MIDBIT_SHIFT", ""))
            mul_s = 1 << sh
            et = [(t * mul_s) % N_ORDER for t in sl_t]
            eu = [(u * mul_s) % N_ORDER for u in sl_u]
        elif em == "DRIFT_LAG1":
            et = [(sl_t[i + 1] - sl_t[i]) % N_ORDER for i in range(len(sl_t) - 1)]
            eu = [(sl_u[i + 1] - sl_u[i]) % N_ORDER for i in range(len(sl_u) - 1)]
        elif em == "DIFF2_NOISY_STEP":
            et = [(sl_t[i + 2] - 2 * sl_t[i + 1] + sl_t[i]) % N_ORDER for i in range(len(sl_t) - 2)]
            eu = [(sl_u[i + 2] - 2 * sl_u[i + 1] + sl_u[i]) % N_ORDER for i in range(len(sl_u) - 2)]
        elif em == "GLV_LAMBDA":
            et = [(t * GLV_LAMBDA) % N_ORDER for t in sl_t]
            eu = [(u * GLV_LAMBDA) % N_ORDER for u in sl_u]
        elif em == "GLV_LAMBDA2":
            et = [(t * GLV_LAMBDA2) % N_ORDER for t in sl_t]
            eu = [(u * GLV_LAMBDA2) % N_ORDER for u in sl_u]
        else:
            sl_z = data["z_list"][w0:w1]
            et = sl_t
            eu = [(u - z) % N_ORDER for u, z in zip(sl_u, sl_z)]
        res = ca.auto_solve_msb_leak(et, eu, d_approx=br["d_approx"])
        if res is not None and verify_key_on_file(res[0], data, 4):
            defect = {"full_bits": em.startswith("MIDBIT_SHIFT")}
            return res[0], f"XRAY_{em}", defect

    elif verdict == "MSB_LEAK":
        res = ca.auto_solve_msb_leak(sl_t, sl_u, d_approx=br["d_approx"])
        if res is not None and verify_key_on_file(res[0], data, 4):
            return res[0], f"XRAY_MSB_{res[1]}b", {}

    elif verdict.startswith("NONCONVEX_"):
        h_mul = bh_k
        t_hm = [(t * h_mul) % N_ORDER for t in sl_t]
        u_hm = [(u * h_mul) % N_ORDER for u in sl_u]
        for branch in range(h_mul):
            frac_b = ((br["sub_bin"] / float(1 << 23)) + float(branch)) / float(h_mul)
            d_ap_b = int(round(frac_b * float(N_ORDER))) % N_ORDER
            res = ca.auto_solve_msb_leak(t_hm, u_hm, d_approx=d_ap_b)
            if res is not None and verify_key_on_file(res[0], data, 4):
                return res[0], f"XRAY_NONCONVEX_H{h_mul}", {}

    elif verdict.startswith("MODULAR_"):
        if "LSB_C=" in verdict:
            hc = int(verdict.split("LSB_C=")[1].split()[0])
        elif "192" in verdict:
            hc = 192
        elif "1000" in verdict:
            hc = 1000
        else:
            hc = 64
        res = ca.auto_solve_small_cdiv(sl_t, sl_u, d_approx=br["d_approx"], hint_c=hc)
        if res is not None and verify_key_on_file(res[0], data, 4):
            d_sc, c_sc, r0_sc, _, _ = res
            return d_sc, f"XRAY_CDIV_C={c_sc}_r0={r0_sc}", {"lsb": True, "priority_c": c_sc}

    return None


def main():
    ap = argparse.ArgumentParser(
        description="Fire-and-Forget Resumable Multi-Echelon Cross-File ECDSA Audit Pipeline"
    )
    ap.add_argument("target", help="Directory of CSV/TXT/JSONL signature files (or single file)")
    ap.add_argument("--state", type=str, default="pipeline_state.json", help="Checkpoint file for resume")
    ap.add_argument("--hits", type=str, default="pipeline_hits.txt", help="Output file for all recovered keys")
    ap.add_argument("--report", type=str, default="pipeline_report.txt", help="Final summary report path")
    ap.add_argument("--html", type=str, default="secp256k1_pipeline_report.html", help="Standalone offline HTML dashboard path")
    ap.add_argument("--thorough", action="store_true", help="Enable --lsb and --full-bits on Echelon 2 as well")
    ap.add_argument("--draws", type=int, default=15000, help="GPU RANSAC-LLL draws per C in Echelon 3 (default: 15000)")
    ap.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and start fresh")
    args = ap.parse_args()

    t_global = time.perf_counter()

    # Discover input files
    if os.path.isdir(args.target):
        exts = (".csv", ".txt", ".jsonl")
        files = sorted(
            os.path.join(args.target, fn)
            for fn in os.listdir(args.target)
            if os.path.isfile(os.path.join(args.target, fn))
            and fn.lower().endswith(exts)
            and not fn.endswith(".toroid_scored.csv")
        )
    elif os.path.isfile(args.target):
        files = [args.target]
    else:
        print(f"ERROR: Target not found: {args.target}")
        sys.exit(1)

    if not files:
        print(f"ERROR: No CSV/TXT/JSONL files found in {args.target}")
        sys.exit(1)

    # Load or initialize resumable state
    if not args.no_resume and os.path.isfile(args.state):
        with open(args.state, "r", encoding="utf-8") as f:
            state = json.load(f)
        print(f"[RESUME] Loaded checkpoint from {args.state} (solved={len(state.get('solved', {}))})")
    else:
        state = {
            "solved": {},          # fpath -> {"d_hex", "pubkey", "method"}
            "e1_done": [],
            "e2_done": [],
            "e3_done": [],
            "suspects": {},        # fpath -> {"h1", "hs", "dmf", "n"}
            "wagner_queue": [],
            "knowledge": {"lsb": False, "full_bits": False, "priority_c": []},
        }

    print("================================================================================")
    print(f" AUTO-PIPELINE: {len(files)} file(s) | thorough={args.thorough} | state={args.state}")
    print("================================================================================")

    # Load & deduplicate all files into memory
    file_cache: Dict[str, Dict] = {}
    for fp in files:
        d_obj = load_dedup_file(fp)
        if d_obj["count"] >= 4:
            file_cache[fp] = d_obj
    # Order by signature count ascending so fastest files unlock knowledge for bigger files first!
    ordered_files = sorted(file_cache.keys(), key=lambda fp: file_cache[fp]["count"])
    print(f"[LOAD] Loaded {len(ordered_files)} valid files (total {sum(file_cache[f]['count'] for f in ordered_files)} unique sigs).")

    # Global recovered-nonce pool (populated from checkpoint + every newly solved file!)
    known_k_pool: Dict[int, Tuple[int, int, str]] = {}
    for fp, info in state["solved"].items():
        if fp in file_cache:
            harvest_nonces_from_solved(fp, int(info["d_hex"], 16), file_cache[fp], known_k_pool)

    def record_hit(fp: str, d_key: int, method: str, defect: Optional[Dict] = None) -> None:
        if fp in state["solved"]:
            return
        pub = ca.d_to_pubkey_hex(d_key)
        d_hex = f"0x{d_key:064x}"
        state["solved"][fp] = {"d_hex": d_hex, "pubkey": pub, "method": method}
        det = f"d_key     : {d_hex}\npubkey    : {pub}\nMethod    : {method}"
        ca.append_hit_log(args.hits, fp, method, det)
        print(f"  >>> [SOLVED] {os.path.basename(fp)} | {method}")
        print(f"      d_key  : {d_hex}")
        print(f"      pubkey : {pub}")

        # 1. Harvest ALL exact nonces k_i from this file into global pool!
        n_harv = harvest_nonces_from_solved(fp, d_key, file_cache[fp], known_k_pool)
        if n_harv > 0:
            # 2. Immediately cascade-unlock any other unsolved file sharing an exact or GLV nonce!
            cascade_queue = [fp]
            while cascade_queue:
                cascade_queue.pop(0)
                for other_fp in ordered_files:
                    if other_fp in state["solved"]:
                        continue
                    unlk = try_unlock_from_nonce_pool(other_fp, file_cache[other_fp], known_k_pool)
                    if unlk is not None:
                        d_o, m_o = unlk
                        pub_o = ca.d_to_pubkey_hex(d_o)
                        d_o_hex = f"0x{d_o:064x}"
                        state["solved"][other_fp] = {"d_hex": d_o_hex, "pubkey": pub_o, "method": m_o}
                        det_o = f"d_key     : {d_o_hex}\npubkey    : {pub_o}\nMethod    : {m_o}"
                        ca.append_hit_log(args.hits, other_fp, m_o, det_o)
                        print(f"  >>> [CASCADE UNLOCK!] {os.path.basename(other_fp)} | {m_o}")
                        print(f"      d_key  : {d_o_hex}")
                        print(f"      pubkey : {pub_o}")
                        harvest_nonces_from_solved(other_fp, d_o, file_cache[other_fp], known_k_pool)
                        cascade_queue.append(other_fp)

        # 3. Promote discovered defect into shared KnowledgeBase for remaining files!
        if defect:
            kb = state["knowledge"]
            if defect.get("lsb") and not kb["lsb"]:
                kb["lsb"] = True
                print("  >>> [KNOWLEDGE PROMOTION] LSB defect discovered -> auto-enabling --lsb on remaining files!")
            if defect.get("full_bits") and not kb["full_bits"]:
                kb["full_bits"] = True
                print("  >>> [KNOWLEDGE PROMOTION] Mid-Bit defect discovered -> auto-enabling --full-bits on remaining files!")
            pc = defect.get("priority_c")
            if pc and pc not in kb["priority_c"]:
                kb["priority_c"].append(pc)
                print(f"  >>> [KNOWLEDGE PROMOTION] Prioritizing C={pc} on remaining files!")
        save_state(args.state, state)

    # ------------------------------------------------------------------
    # ECHELON 0: Global Cross-File Nonce & GLV Reuse Harvest
    # ------------------------------------------------------------------
    print("\n--- [ECHELON 0] Global Cross-File Nonce & GLV Orbit Harvest ---")
    # First try unlocking from any previously checkpointed nonces
    for fp in ordered_files:
        if fp not in state["solved"]:
            unlk = try_unlock_from_nonce_pool(fp, file_cache[fp], known_k_pool)
            if unlk is not None:
                record_hit(fp, unlk[0], unlk[1])
    e0_hits = cross_file_glv_2pair_scan(file_cache)
    for fp, d_k, m_s in e0_hits:
        record_hit(fp, d_k, m_s)
    print(f"[ECHELON 0 DONE] Solved so far: {len(state['solved'])}/{len(ordered_files)}")

    # ------------------------------------------------------------------
    # ECHELON 1: Fast Algebraic & Structural Sweep (~0.2s/file)
    # ------------------------------------------------------------------
    print("\n--- [ECHELON 1] Fast Algebraic & Structural Sweep ---")
    e1_set: Set[str] = set(state["e1_done"])
    for fp in ordered_files:
        if fp in state["solved"] or fp in e1_set:
            continue
        res = run_echelon1_fast(fp, file_cache[fp])
        if res is not None:
            record_hit(fp, res[0], res[1])
        else:
            # Fast interdisciplinary Geo/Topo/Chaos check (~70 ms): flags nonlinear/chaotic/ring anomalies as suspects
            try:
                import toroidal_topo_chaos as ttc
                d_cur = file_cache[fp]
                geo = ttc.run_interdisciplinary_scan(d_cur["r_list"], d_cur["s_list"], d_cur["t_list"], d_cur["u_list"])
                if geo["anomaly"]:
                    state["suspects"][fp] = {
                        "h1": 0.0, "hs": 0.0, "dmf": 0.0, "n": d_cur["count"],
                        "geo": f"OT={geo['ot']['max_z']:.1f},RQA={geo['rqa']['z_rqa']:.1f},TDA={geo['tda']['max_z']:.1f}",
                    }
                    print(f"  >>> [E1 GEO/TOPO/CHAOS ALERT] {os.path.basename(fp)} -> queued for Echelon 3 escalation!")
            except Exception:
                pass
        e1_set.add(fp)
        state["e1_done"] = sorted(e1_set)
        save_state(args.state, state)

    # Echelon 1.5: Unsupervised 20D Structural Clustering & Multivariate Anomaly Triage
    try:
        import structure_assistant as sa

        unsolved_elig = [fp for fp in ordered_files if fp not in state["solved"] and file_cache[fp]["count"] >= 64]
        sa_res = None
        if len(unsolved_elig) >= 2:
            sa_res = sa.analyze_directory_files(unsolved_elig)
            print(f"  [E1.5 STRUCTURE ASSISTANT] files={len(sa_res['items'])} | clusters={sa_res['n_clusters']} | anomalies={sa_res['n_anomalies']}")
            for it in sa_res["items"]:
                if it["is_anomaly"]:
                    fp_a = it["path"]
                    state["suspects"].setdefault(fp_a, {"h1": 0.0, "hs": 0.0, "dmf": 0.0, "n": it["count"]})
                    state["suspects"][fp_a]["struct_score"] = round(it["anomaly_score"], 2)
                    state["suspects"][fp_a]["struct_cluster"] = it["cluster"]
                    state["suspects"][fp_a]["struct_drivers"] = ", ".join(it["top_drivers"])
                    print(f"  >>> [E1.5 STRUCT ANOMALY] {it['label']} (score={it['anomaly_score']:.2f}, CL#{it['cluster']}): {', '.join(it['top_drivers'])}")
        elif len(unsolved_elig) == 1 and file_cache[unsolved_elig[0]]["count"] >= 256:
            fp_one = unsolved_elig[0]
            sa_res = sa.analyze_intra_file_windows(file_cache[fp_one], window_size=128, step_size=128)
            print(f"  [E1.5 STRUCTURE ASSISTANT] windows={len(sa_res['items'])} | clusters={sa_res['n_clusters']} | anomalies={sa_res['n_anomalies']} | shifts={len(sa_res.get('regime_shifts', []))}")
            if sa_res["n_anomalies"] > 0:
                top_w = max(sa_res["items"], key=lambda z: z["anomaly_score"])
                state["suspects"].setdefault(fp_one, {"h1": 0.0, "hs": 0.0, "dmf": 0.0, "n": file_cache[fp_one]["count"]})
                state["suspects"][fp_one]["struct_win_anoms"] = sa_res["n_anomalies"]
                state["suspects"][fp_one]["struct_top_win"] = f"{top_w['label']} (score={top_w['anomaly_score']:.2f}: {', '.join(top_w['top_drivers'])})"
                print(f"  >>> [E1.5 STRUCT WINDOW ANOMALY] {os.path.basename(fp_one)}: {sa_res['n_anomalies']} anomalous window(s) -> queued for Echelon 3!")
        if sa_res is not None and args.html:
            cl_html = os.path.splitext(args.html)[0] + "_clusters.html"
            out_cl = sa.generate_structure_html_report(cl_html, sa_res)
            print(f"  [E1.5 STRUCTURE ASSISTANT] Saved 2D PCA Cluster Map -> {out_cl}")
        save_state(args.state, state)
    except Exception:
        pass
    print(f"[ECHELON 1 DONE] Solved so far: {len(state['solved'])}/{len(ordered_files)}")

    # ------------------------------------------------------------------
    # ECHELON 2: Adaptive GPU Dual-Lattice X-Ray
    # ------------------------------------------------------------------
    print("\n--- [ECHELON 2] Adaptive GPU Dual-Lattice X-Ray ---")
    e2_set: Set[str] = set(state["e2_done"])
    for idx, fp in enumerate(ordered_files, 1):
        if fp in state["solved"] or fp in e2_set:
            continue
        data = file_cache[fp]
        n = data["count"]
        if n < 60:
            e2_set.add(fp)
            state["e2_done"] = sorted(e2_set)
            save_state(args.state, state)
            continue
        kb = state["knowledge"]
        use_lsb = args.thorough or kb["lsb"]
        use_fb = args.thorough or kb["full_bits"]
        print(f"  [E2 {idx}/{len(ordered_files)}] {os.path.basename(fp)} ({n} sigs, lsb={use_lsb}, full_bits={use_fb})...")
        br = ca.fast_gpu_dual_xray(
            data["t_list"], data["u_list"], z_list=data["z_list"],
            ultra_xray=True, lsb_scan=use_lsb, full_bits=use_fb,
        )
        print(f"      verdict={br['verdict']} ({br['elapsed_s']:.2f}s) | h1={br['snr_h1']:.2f}, "
              f"hs={br['hs_snr']:.2f}, dmf={br['dmf_snr']:.2f}, ccf_e={br['ccf_even_snr']:.2f}")
        if br["verdict"] != "CLEAN":
            sol = solve_xray_verdict(br, data)
            if sol is not None:
                record_hit(fp, sol[0], sol[1], defect=sol[2])
        elif br.get("suspect"):
            state["suspects"][fp] = {
                "h1": br["snr_h1"], "hs": br["hs_snr"], "dmf": br["dmf_snr"], "n": n
            }
            print(f"      >>> [QUEUED FOR ECHELON 3 SUSPECT ESCALATION]")
        if fp not in state["solved"] and n >= 50000 and fp not in state["wagner_queue"]:
            state["wagner_queue"].append(fp)
        e2_set.add(fp)
        state["e2_done"] = sorted(e2_set)
        save_state(args.state, state)
    print(f"[ECHELON 2 DONE] Solved so far: {len(state['solved'])}/{len(ordered_files)} | Suspects: {len(state['suspects'])}")

    # ------------------------------------------------------------------
    # ECHELON 3: Deep Escalation (Suspects BKZ-36/LSB/Full-Bits + Dead-Zone + GPU C-Divisor)
    # ------------------------------------------------------------------
    print("\n--- [ECHELON 3] Deep Escalation (Suspects + Dead-Zone + GPU RANSAC-LLL) ---")
    e3_set: Set[str] = set(state["e3_done"])
    # Prioritize Grey-Zone suspects first, then remaining unsolved files
    e3_order = [fp for fp in ordered_files if fp in state["suspects"] and fp not in state["solved"]]
    e3_order += [fp for fp in ordered_files if fp not in state["suspects"] and fp not in state["solved"]]

    for fp in e3_order:
        if fp in state["solved"] or fp in e3_set:
            continue
        data = file_cache[fp]
        n = data["count"]
        is_susp = fp in state["suspects"]
        print(f"  [E3] {os.path.basename(fp)} ({n} sigs, suspect={is_susp})...")

        # 3A: If suspect or not yet scanned with --lsb / --full-bits -> run deep X-Ray escalation!
        if n >= 60 and (is_susp or not args.thorough):
            br3 = ca.fast_gpu_dual_xray(
                data["t_list"], data["u_list"], z_list=data["z_list"],
                ultra_xray=True,
                dead_zone=(n >= 1000),
                insane_xray=(is_susp and n < 1000),
                lsb_scan=True,
                full_bits=True,
            )
            print(f"      [E3 X-Ray] verdict={br3['verdict']} ({br3['elapsed_s']:.2f}s) | h1={br3['snr_h1']:.2f}, dmf={br3['dmf_snr']:.2f}")
            if br3["verdict"] != "CLEAN":
                sol = solve_xray_verdict(br3, data)
                if sol is not None:
                    record_hit(fp, sol[0], "E3_" + sol[1], defect=sol[2])

        # 3B: If still unsolved -> run GPU RANSAC-LLL C-Divisor sweep (prioritizing learned C!)
        if fp not in state["solved"]:
            extra_c = state["knowledge"].get("priority_c", [])
            ok = ca.run_audit(
                fp, draws_per_c=args.draws, extra_c=extra_c, out_log=args.hits,
                deep_dual=False, ultra_xray=False, suspects_log="",
            )
            if ok:
                # Re-parse latest hit from args.hits if solved by GPU RANSAC-LLL
                if os.path.isfile(args.hits):
                    with open(args.hits, "r", encoding="utf-8") as hf:
                        lines = hf.readlines()
                    for ln in reversed(lines):
                        if "d_key" in ln and "0x" in ln:
                            d_val = int(ln.split("0x")[1].split()[0], 16)
                            if verify_key_on_file(d_val, data, 4):
                                record_hit(fp, d_val, "E3_GPU_RANSAC_CDIV")
                            break

        e3_set.add(fp)
        state["e3_done"] = sorted(e3_set)
        save_state(args.state, state)

    # ------------------------------------------------------------------
    # ECHELON 4: Summary Report & 3.0-bit Wagner Queue
    # ------------------------------------------------------------------
    dt_tot = time.perf_counter() - t_global
    rep_lines = [
        "================================================================================",
        f" AUTO-PIPELINE FINAL REPORT ({dt_tot:.2f}s)",
        f" Scanned: {len(ordered_files)} files | Solved: {len(state['solved'])} | Unsolved: {len(ordered_files) - len(state['solved'])}",
        f" Learned KnowledgeBase: {state['knowledge']}",
        "================================================================================",
    ]
    for fp in ordered_files:
        bn = os.path.basename(fp)
        if fp in state["solved"]:
            inf = state["solved"][fp]
            rep_lines.append(f" [SOLVED] {bn:28s} | {inf['method']}")
            rep_lines.append(f"          d_key  : {inf['d_hex']}")
            rep_lines.append(f"          pubkey : {inf['pubkey']}")
        else:
            tag = "WAGNER_3BIT_ELIGIBLE" if fp in state["wagner_queue"] else "CLEAN"
            rep_lines.append(f" [{tag:20s}] {bn:28s} ({file_cache[fp]['count']} sigs)")

    if state["wagner_queue"]:
        w_bin = os.path.join(REPO_ROOT, "build", "streaming_wagner_500k_v4")
        rep_lines.append("\n[ECHELON 4 — 3.0-BIT WAGNER QUEUE (>=50k sigs)]:")
        for fp in state["wagner_queue"]:
            rep_lines.append(f"  {fp} -> run `{w_bin}`")

    report_text = "\n".join(rep_lines) + "\n"
    with open(args.report, "w", encoding="utf-8") as rf:
        rf.write(report_text)
    print("\n" + report_text)
    print(f"Saved full report to: {os.path.abspath(args.report)}")
    if args.html:
        try:
            import html_report
            html_out = html_report.generate_html_report(args.html, state, file_cache, elapsed_s=dt_tot)
            print(f"Saved interactive HTML dashboard to: {html_out}")
        except Exception as exc:
            print(f"[WARN] HTML dashboard generation skipped: {exc}")


if __name__ == "__main__":
    main()
