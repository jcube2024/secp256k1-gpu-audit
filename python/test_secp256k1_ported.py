#!/usr/bin/env python3
"""
test_secp256k1_ported.py — Strict Zero-Knowledge Verification Suite for Ported Breakthroughs
in `secp256k1-gpu-audit` (Cantor-Zassenhaus PRNGs, Breitner-Heninger Fast LLL/HKZ,
Albrecht-Heninger BDD-with-Predicate, X52, N46, Info-Theory/NIST/Lyapunov, HTML Dashboard,
plus X63 Even/Odd Coherence & N43/N44 Local Burst if GPU X-Ray binary is present).
"""

import os
import random
import sys
import tempfile
import time
from typing import Dict, List

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import cdiv_auto_audit as ca
import html_report
import secp256k1_advanced_hypotheses as sah

N = sah.SECP_N


def make_ecdsa_dataset(d_secret: int, k_list: List[int], seed: int = 100, low_s: bool = False) -> Dict:
    """Generate genuine cryptographic secp256k1 ECDSA signatures from secret (d_secret, k_list)."""
    rng = random.Random(seed)
    r_l, s_l, z_l, t_l, u_l = [], [], [], [], []
    for k in k_list:
        k_mod = k % N
        if k_mod == 0:
            k_mod = 1
        pt = ca.ec_mul_g(k_mod)
        assert pt is not None
        r = pt[0] % N
        z = rng.randrange(1, N)
        s = (pow(k_mod, -1, N) * (z + r * d_secret)) % N
        if low_s and s > (N // 2):
            s = N - s
        s_inv = pow(s, -1, N)
        t = (r * s_inv) % N
        u = (z * s_inv) % N
        r_l.append(r)
        s_l.append(s)
        z_l.append(z)
        t_l.append(t)
        u_l.append(u)
    return {
        "count": len(r_l),
        "r_list": r_l,
        "s_list": s_l,
        "z_list": z_l,
        "t_list": t_l,
        "u_list": u_l,
        "duplicates": [],
    }


def run_all() -> None:
    t0 = time.perf_counter()
    passed = 0
    failed = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, failed
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:46s} {detail}")
        if ok:
            passed += 1
        else:
            failed += 1

    print("================================================================================")
    print(" secp256k1-gpu-audit: Zero-Knowledge Verification of Ported Ed25519 Breakthroughs")
    print("================================================================================")

    rng = random.Random(20261129)
    d_sec = rng.randrange(1 << 250, N - 1)

    # 1. Clean Control (Full S, 256 sigs) -> 0 FP
    k_clean = [rng.randrange(1, N) for _ in range(256)]
    dat_clean = make_ecdsa_dataset(d_sec, k_clean, seed=1, low_s=False)
    p1 = sah.check_secp_algebraic_prngs(dat_clean, ca.verify_secp_key)
    b1 = sah.check_breitner_heninger_fast_lll_secp(dat_clean, ca.verify_secp_key)
    i1 = sah.check_secp_info_and_spectral_audit(dat_clean)
    check("1. Clean Control (Full S, 256 sigs)", p1 is None and b1 is None and not i1["anomaly"], f"flags={i1['flags']}")

    # 2. Clean Control (BIP-62 Low-S, 256 sigs) -> 0 FP
    dat_lows = make_ecdsa_dataset(d_sec, k_clean, seed=2, low_s=True)
    p2 = sah.check_secp_algebraic_prngs(dat_lows, ca.verify_secp_key)
    b2 = sah.check_breitner_heninger_fast_lll_secp(dat_lows, ca.verify_secp_key)
    i2 = sah.check_secp_info_and_spectral_audit(dat_lows)
    check("2. Clean Control (BIP-62 Low-S, 256 sigs)", p2 is None and b2 is None and not i2["anomaly"], f"flags={i2['flags']}")

    # 3. Breitner-Heninger Fast LLL (4 sigs, 128b MSB)
    k_bh4 = [rng.randrange(1, N >> 128) for _ in range(4)]
    dat_bh4 = make_ecdsa_dataset(d_sec, k_bh4, seed=3)
    res = sah.check_breitner_heninger_fast_lll_secp(dat_bh4, ca.verify_secp_key)
    check("3. Breitner-Heninger Fast LLL (4s, 128b MSB)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 4. Breitner-Heninger Fast LLL (18 sigs, 16b MSB)
    k_bh18 = [rng.randrange(1, N >> 16) for _ in range(20)]
    dat_bh18 = make_ecdsa_dataset(d_sec, k_bh18, seed=4)
    res = sah.check_breitner_heninger_fast_lll_secp(dat_bh18, ca.verify_secp_key)
    check("4. Breitner-Heninger Fast LLL (20s, 16b MSB)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 5. X98 Balanced Sum Pool (sum(k_i) == 0 mod N)
    k_sum = [rng.randrange(1, N) for _ in range(9)]
    k_sum.append((-sum(k_sum)) % N)
    dat_sum = make_ecdsa_dataset(d_sec, k_sum, seed=5)
    res = sah.check_secp_algebraic_prngs(dat_sum, ca.verify_secp_key)
    check("5. X98 Balanced Sum Pool (sum k_i = 0)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 6. X31 Chained Nonce (k_1 = s_0)
    k0 = rng.randrange(1, N)
    dat0 = make_ecdsa_dataset(d_sec, [k0], seed=6)
    k1 = dat0["s_list"][0]
    dat_ch = make_ecdsa_dataset(d_sec, [k0, k1, rng.randrange(1, N), rng.randrange(1, N)], seed=6)
    res = sah.check_secp_algebraic_prngs(dat_ch, ca.verify_secp_key)
    check("6. X31 Chained Nonce (k_1 = s_0)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 7. N4 Polynomial Drift deg 2
    c0, c1, c2 = rng.randrange(1, N), rng.randrange(1, N), rng.randrange(1, N)
    k_poly = [(c0 + c1 * i + c2 * i * i) % N for i in range(6)]
    dat_poly = make_ecdsa_dataset(d_sec, k_poly, seed=7)
    res = sah.check_secp_algebraic_prngs(dat_poly, ca.verify_secp_key)
    check("7. N4 Polynomial Drift (deg 2)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 8. N8 Periodic Ring-Buffer Counter (P=5)
    base5 = [rng.randrange(1, N) for _ in range(5)]
    step5 = [rng.randrange(1, N) for _ in range(5)]
    k_ring = [(base5[i % 5] + (i // 5) * step5[i % 5]) % N for i in range(16)]
    dat_ring = make_ecdsa_dataset(d_sec, k_ring, seed=8)
    res = sah.check_secp_algebraic_prngs(dat_ring, ca.verify_secp_key)
    check("8. N8 Periodic Ring-Buffer Counter (P=5)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 9. X19 Midpoint Recurrence
    k_mid = [rng.randrange(1, N), rng.randrange(1, N)]
    inv2 = pow(2, -1, N)
    for _ in range(4):
        k_mid.append(((k_mid[-1] + k_mid[-2]) * inv2) % N)
    dat_mid = make_ecdsa_dataset(d_sec, k_mid, seed=9)
    res = sah.check_secp_algebraic_prngs(dat_mid, ca.verify_secp_key)
    check("9. X19 Midpoint Recurrence", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 10. X15 Shift-Lehmer (sh=17)
    beta_sl = rng.randrange(1, N)
    k_sl = [rng.randrange(1, N)]
    for _ in range(4):
        k_sl.append(((k_sl[-1] << 17) + beta_sl) % N)
    dat_sl = make_ecdsa_dataset(d_sec, k_sl, seed=10)
    res = sah.check_secp_algebraic_prngs(dat_sl, ca.verify_secp_key)
    check("10. X15 Shift-Lehmer (sh=17)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 11. N5 Square PRNG (k_{i+1} = k_i^2)
    k_sq = [rng.randrange(1, N)]
    for _ in range(3):
        k_sq.append((k_sq[-1] * k_sq[-1]) % N)
    dat_sq = make_ecdsa_dataset(d_sec, k_sq, seed=11)
    res = sah.check_secp_algebraic_prngs(dat_sq, ca.verify_secp_key)
    check("11. N5 Square PRNG (k_{i+1} = k_i^2)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 12. N3 Geometric PRNG (k_{i+1} = alpha * k_i)
    alp = rng.randrange(2, N)
    k_geo = [rng.randrange(1, N)]
    for _ in range(4):
        k_geo.append((alp * k_geo[-1]) % N)
    dat_geo = make_ecdsa_dataset(d_sec, k_geo, seed=12)
    res = sah.check_secp_algebraic_prngs(dat_geo, ca.verify_secp_key)
    check("12. N3 Geometric PRNG (k_{i+1} = alpha*k_i)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 13. X16 Sequential Inverse PRNG (k_{i+1} = k_i^-1)
    k_inv0 = rng.randrange(2, N)
    k_inv = [k_inv0, pow(k_inv0, -1, N), rng.randrange(1, N), rng.randrange(1, N)]
    dat_inv = make_ecdsa_dataset(d_sec, k_inv, seed=13)
    res = sah.check_secp_algebraic_prngs(dat_inv, ca.verify_secp_key)
    check("13. X16 Inverse PRNG (k_{i+1} = k_i^-1)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 14. N1 Inversive ICG (k_{i+1} = alpha*k_i^-1 + beta)
    a_icg, b_icg = rng.randrange(2, N), rng.randrange(1, N)
    k_icg = [rng.randrange(2, N)]
    for _ in range(4):
        k_icg.append((a_icg * pow(k_icg[-1], -1, N) + b_icg) % N)
    dat_icg = make_ecdsa_dataset(d_sec, k_icg, seed=14)
    res = sah.check_secp_algebraic_prngs(dat_icg, ca.verify_secp_key)
    check("14. N1 Inversive ICG (alpha*k^-1 + beta)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 15. N2 2nd-Order Linear Recurrence (Fibonacci)
    a_f, b_f = rng.randrange(2, N), rng.randrange(2, N)
    k_fib = [rng.randrange(1, N), rng.randrange(1, N)]
    for _ in range(5):
        k_fib.append((a_f * k_fib[-1] + b_f * k_fib[-2]) % N)
    dat_fib = make_ecdsa_dataset(d_sec, k_fib, seed=15)
    res = sah.check_secp_algebraic_prngs(dat_fib, ca.verify_secp_key)
    check("15. N2 2nd-Order Linear Recurrence", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 16. H6 Quadratic PRNG (alpha*k^2 + beta*k + gamma)
    aq, bq, cq = rng.randrange(2, N), rng.randrange(1, N), rng.randrange(1, N)
    k_qd = [rng.randrange(1, N)]
    for _ in range(5):
        kv = k_qd[-1]
        k_qd.append((aq * kv * kv + bq * kv + cq) % N)
    dat_qd = make_ecdsa_dataset(d_sec, k_qd, seed=16)
    res = sah.check_secp_algebraic_prngs(dat_qd, ca.verify_secp_key)
    check("16. H6 Quadratic PRNG (a*k^2 + b*k + c)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 17. N10 Mobius PRNG ((a*k + b)/(c*k + d))
    am, bm, cm, dm = rng.randrange(2, N), rng.randrange(1, N), rng.randrange(2, N), rng.randrange(1, N)
    k_mob = [rng.randrange(1, N)]
    for _ in range(5):
        kv = k_mob[-1]
        k_mob.append(((am * kv + bm) * pow((cm * kv + dm) % N, -1, N)) % N)
    dat_mob = make_ecdsa_dataset(d_sec, k_mob, seed=17)
    res = sah.check_secp_algebraic_prngs(dat_mob, ca.verify_secp_key)
    check("17. N10 Mobius PRNG ((ak+b)/(ck+d))", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 18. X12 Cubic LCG (alpha*k^3 + beta)
    ac, bc = rng.randrange(2, N), rng.randrange(1, N)
    k_cub = [rng.randrange(1, N)]
    for _ in range(4):
        kv = k_cub[-1]
        k_cub.append((ac * pow(kv, 3, N) + bc) % N)
    dat_cub = make_ecdsa_dataset(d_sec, k_cub, seed=18)
    res = sah.check_secp_algebraic_prngs(dat_cub, ca.verify_secp_key)
    check("18. X12 Cubic LCG (alpha*k^3 + beta)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 19. X14 Quadratic-Inversive (alpha*k^-2 + beta)
    ai, bi = rng.randrange(2, N), rng.randrange(1, N)
    k_qi = [rng.randrange(2, N)]
    for _ in range(4):
        kv = k_qi[-1]
        k_qi.append((ai * pow((kv * kv) % N, -1, N) + bi) % N)
    dat_qi = make_ecdsa_dataset(d_sec, k_qi, seed=19)
    res = sah.check_secp_algebraic_prngs(dat_qi, ca.verify_secp_key)
    check("19. X14 Quadratic-Inversive (alpha*k^-2 + b)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 20. X52 Asymmetric Range HNP (k in [A, A + N>>10], unknown center A!)
    A_off = rng.randrange(1 << 240, N - (N >> 9))
    B_rng = N >> 10
    k_asym = [A_off + rng.randrange(0, B_rng) for _ in range(44)]
    dat_asym = make_ecdsa_dataset(d_sec, k_asym, seed=20)
    res = sah.solve_asymmetric_range_hnp_secp(dat_asym["t_list"], dat_asym["u_list"], dat_asym, ca.verify_secp_key)
    check("20. X52 Asymmetric Range HNP (10b shifted)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 21. N46 Heteroscedastic HNP (mixed 8b..24b leaks)
    bits_prof = [24, 20, 16, 12, 8] * 6
    k_het = [rng.randrange(1, N >> b) for b in bits_prof]
    dat_het = make_ecdsa_dataset(d_sec, k_het, seed=21)
    res = sah.solve_heteroscedastic_hnp_secp(dat_het["t_list"], dat_het["u_list"], bits_prof, dat_het, ca.verify_secp_key)
    check("21. N46 Heteroscedastic HNP (8b..24b mix)", res is not None and res[0] == d_sec, res[1] if res else "None")

    # 22. Info-Theory / NIST / Dynamical RNG Audit on broken periodic s
    dat_bad = dict(dat_clean)
    dat_bad["s_list"] = [((i % 7) * 0x01010101010101010101010101010101 + 17) % N for i in range(256)]
    i_bad = sah.check_secp_info_and_spectral_audit(dat_bad)
    check("22. Info-Theory/NIST/Lyapunov Broken RNG", i_bad["anomaly"] and len(i_bad["flags"]) >= 3, f"flags={i_bad['flags'][:3]}")

    # 23. Standalone HTML Dashboard generation
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tf:
        tmp_html = tf.name
    try:
        mock_state = {
            "solved": {"vuln.csv": {"d_hex": f"0x{d_sec:064x}", "pubkey": ca.d_to_pubkey_hex(d_sec), "method": "E1_SECP_N1_INVERSIVE_ICG"}},
            "suspects": {"susp.csv": {"h1": 4.9, "hs": 4.1, "dmf": 4.7, "n": 250}},
        }
        mock_cache = {"vuln.csv": {"count": 10}, "susp.csv": {"count": 250}, "clean.csv": {"count": 500}}
        out_p = html_report.generate_html_report(tmp_html, mock_state, mock_cache, elapsed_s=1.23)
        with open(out_p, "r", encoding="utf-8") as hf:
            html_txt = hf.read()
        ok_html = ("<!DOCTYPE html>" in html_txt) and ("E1_SECP_N1_INVERSIVE_ICG" in html_txt) and ("<svg" in html_txt)
        check("23. Standalone HTML Dashboard (html_report)", ok_html, f"bytes={len(html_txt)}")
    finally:
        if os.path.exists(tmp_html):
            os.remove(tmp_html)

    # 24-25. GPU X-Ray powered X63 Even/Odd Coherence & N43/N44 Local Burst (if binary exists)
    xray_bin = os.path.join(os.path.dirname(SCRIPT_DIR), "build", "gpu_dual_xray")
    if os.path.isfile(xray_bin):
        # X63 on 220 sigs with 8-bit MSB leak
        k_x63 = [rng.randrange(1, N >> 8) for _ in range(220)]
        dat_x63 = make_ecdsa_dataset(d_sec, k_x63, seed=24)
        x63 = sah.check_x63_even_odd_coherence_secp(dat_x63["t_list"], dat_x63["u_list"], ca._run_gpu_xray_batch)
        check(
            "24. X63 Even/Odd Coherence (220s, 8b MSB)",
            x63["coherent"],
            f"even={x63['even_snr']:.2f}, odd={x63['odd_snr']:.2f}, diff={x63['bin_diff']:.1f}",
        )

        # N43/N44 Local Burst: 100 clean + 80 leaked (8b MSB) + 100 clean = 280 sigs
        k_burst = (
            [rng.randrange(1, N) for _ in range(100)]
            + [rng.randrange(1, N >> 8) for _ in range(80)]
            + [rng.randrange(1, N) for _ in range(100)]
        )
        dat_burst = make_ecdsa_dataset(d_sec, k_burst, seed=25)
        b_res = sah.scan_local_burst_and_changepoint_secp(
            dat_burst["t_list"], dat_burst["u_list"], ca._run_gpu_xray_batch, win_size=80, snr_thresh=5.4
        )
        bw0, bw1 = b_res["best_window"]
        ok_b = b_res["burst_found"] and (70 <= bw0 <= 130)
        check(
            "25. N43/N44 Local Burst (80/280 hidden leak)",
            ok_b,
            f"win=[{bw0}:{bw1}], snr={b_res['best_snr']:.2f}, haar={b_res['max_haar_contrast']:.2f}",
        )

    dt = time.perf_counter() - t0
    print("================================================================================")
    print(f" SUMMARY: {passed}/{passed + failed} PASSED ({dt:.2f}s)")
    print("================================================================================")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    run_all()
