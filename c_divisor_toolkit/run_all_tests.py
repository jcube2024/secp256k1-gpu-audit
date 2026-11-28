#!/usr/bin/env python3
"""Запуск полного самотестирования всех инструментов C-divisor."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    repo_root = HERE.parent
    core_and_reducer_check = (
        "import sys, math; sys.path.insert(0, str(" + repr(str(HERE)) + ")); sys.path.insert(0, str(" + repr(str(repo_root / 'interval_solver')) + ")); "
        "from core import P, G, N, LAMBDA, KNOWN_MODULES, CURVE_REGISTRY, CURVE_PROFILES, NM1_PRIMES, NP1_PRIMES, EISENSTEIN_CM_CONSTANTS, PARETO_2D_PAIRS, ANOMALOUS_GLV_LATTICES, TWIST_FACTORIZATIONS, ec_mul, analytic_c_inv, glv_c_reduce_point, reduce_point_mod_c, montgomery_s3_ladder, s3_poly_homog, division_poly_x_eval, glv_6orbit_canon_x; "
        "assert 'secp256k1' in CURVE_REGISTRY and 'NIST_P256' in CURVE_REGISTRY; "
        "assert math.prod(p**e for p, e in NM1_PRIMES) == N - 1 and math.prod(p**e for p, e in NP1_PRIMES) == N + 1; "
        "ap, bp, th = EISENSTEIN_CM_CONSTANTS['a_p'], EISENSTEIN_CM_CONSTANTS['b_p'], EISENSTEIN_CM_CONSTANTS['t_H']; "
        "assert ap*ap - ap*bp + bp*bp == P and (ap-1)**2 - (ap-1)*bp + bp*bp == N and P + 1 - N == th; "
        "assert math.prod(TWIST_FACTORIZATIONS['E2']) == P + 1 + th; "
        "assert math.prod(TWIST_FACTORIZATIONS['E3a']) == P + 1 - (th + 3*bp)//2 and math.prod(TWIST_FACTORIZATIONS['E6a']) == P + 1 + (th + 3*bp)//2; "
        "assert math.prod(TWIST_FACTORIZATIONS['E3b']) == P + 1 - (th - 3*bp)//2 and math.prod(TWIST_FACTORIZATIONS['E6b']) == P + 1 + (th - 3*bp)//2; "
        "assert all((N-1) % c1 == 0 and (N+1) % c2 == 0 and math.gcd(c1, c2) == 1 for c1, c2 in PARETO_2D_PAIRS.values()); "
        "assert all((item['v0'][0] + item['v0'][1] * LAMBDA) % item['C'] == 0 for item in ANOMALOUS_GLV_LATTICES); "
        "assert all((N*N - 1) % item['C'] == 0 for item in ANOMALOUS_GLV_LATTICES if item['source'] in ('N+1', 'N-1', 'N^2-1')); "
        "assert all((m['a']*N + m['b']) % m['C'] == 0 for m in KNOWN_MODULES.values()); "
        "C148 = int(KNOWN_MODULES['n-1_fastinv_148b']['C']); "
        "assert glv_c_reduce_point(ec_mul(77 * C148, G), C148, 1, -1) == ec_mul(77, G); "
        "assert 'ed25519' in CURVE_PROFILES and 'stark_curve' in CURVE_PROFILES; "
        "assert all(division_poly_x_eval(m_div, G[0]) == ec_mul(m_div, G)[0] for m_div in range(2, 12)); "
        "assert s3_poly_homog(1, 0, G[0], 1, G[0], 1) == 0; "
        "assert glv_6orbit_canon_x(G[0]) == glv_6orbit_canon_x(ec_mul((-LAMBDA) % N, G)[0]); "
        "C5 = int(KNOWN_MODULES['5n-21_smooth']['C']); "
        "assert (C5 * analytic_c_inv(C5, 5, -21)) % N == 1; "
        "pt = ec_mul(12345 * C5, G); "
        "assert glv_c_reduce_point(pt, C5, 5, -21) == ec_mul(12345, G); "
        "assert reduce_point_mod_c(ec_mul(99 * C5 + 7, G), 7, C5, branchless=True) == ec_mul(99, G); "
        "assert montgomery_s3_ladder(7, ec_mul(11, G)[0], ec_mul(22, G)[0]) == ec_mul(77, G)[0]; "
        "from c_reducer import CReducer, CReducerCascade; "
        "from curve import to_affine; "
        "red5 = CReducer(C5, a=5, b=-21, use_glv=True); "
        "assert next(red5.target_stream(pt))[1] == ec_mul(12345, G); "
        "j_stream = red5.target_stream_jacobi(pt); "
        "assert to_affine(next(j_stream)[1]) == ec_mul(12345, G); "
        "assert to_affine(next(j_stream)[1]) == to_affine(red5.advance_jacobi(next(red5.target_stream_jacobi(pt))[1])); "
        "Cn1 = int(KNOWN_MODULES['n+1_smooth']['C']); "
        "redn1 = CReducer(Cn1, a=1, b=1, use_glv=True); "
        "assert red5.reduce_known_r_branchless(pt, 0) == ec_mul(12345, G); "
        "assert red5.reduce_known_r_branchless(ec_mul(99 * C5 + 7, G), 7) == ec_mul(99, G); "
        "casc = CReducerCascade([red5, redn1]); "
        "k0 = casc.reconstruct(42, [13, 17]); "
        "assert casc.reduce_with_residues(ec_mul(k0, G), [13, 17]) == ec_mul(42, G); "
        "C_n1_sub = int(KNOWN_MODULES['n-1_smooth']['C']); "
        "C_6n1 = int(KNOWN_MODULES['6n+1_smooth']['C']); "
        "casc_98 = CReducerCascade([CReducer(C_n1_sub, 1, -1), CReducer(C_6n1, 6, 1)]); "
        "k0_98 = casc_98.reconstruct(77, [0, 0]); "
        "assert casc_98.parallel_reduce_zero_r(ec_mul(k0_98, G)) == ec_mul(77, G); "
        "from kangaroo_engine import CKangarooSolver, CenteredXOnlyKangarooSolver, GLV6OrbitRhoSolver; "
        "k_cxk = (1 << 23) + 123456; "
        "res_cxk, ops_cxk = CenteredXOnlyKangarooSolver().solve(ec_mul(k_cxk, G), 0, 1 << 24); "
        "assert res_cxk == k_cxk; "
        "k_glv6 = (417 + (-312) * LAMBDA) % N; "
        "res_glv6, ops_glv6 = GLV6OrbitRhoSolver().solve_2d(ec_mul(k_glv6, G), R_bound=1024); "
        "assert res_glv6 == k_glv6; "
        "k_kng = 915 * C_n1_sub; "
        "res_kng, ops_kng = CKangarooSolver(CReducer(C_n1_sub, 1, -1)).solve(ec_mul(k_kng, G), 0, 1 << 36, known_r=0); "
        "assert res_kng == k_kng; "
        "k_kng_unk = 17 * 192 + 83; "
        "res_unk, _ = CKangarooSolver(CReducer(192, 1, -1)).solve(ec_mul(k_kng_unk, G), 0, 1 << 18, known_r=None); "
        "assert res_unk == k_kng_unk; "
        "k_kng_98 = casc_98.reconstruct(311, [0, 0]); "
        "res_98, _ = CKangarooSolver(casc_98).solve(ec_mul(k_kng_98, G), 0, casc_98.total_C * 1024); "
        "assert res_98 == k_kng_98; "
        "print(f'  [PASS] Core, CReducerCascade + H67/H98/H146 & CKangaroo (H142+H67+H145+H98, ops={ops_kng}) OK!')"
    )
    scripts = [
        ("Core & Generalized CReducer Checks (H122-H160, H67)", ["python3", "-c", core_and_reducer_check]),
        ("ECDSA No-LLL Algebraic Attacks (H74+H79+H89+H103)", ["python3", str(HERE / "ecdsa_no_lll_attacks.py"), "--self-test"]),
        ("ECDSA C-Diff LLL & Extended HNP Solver (H1-H156)", ["python3", str(HERE / "ecdsa_c_diff_solver.py"), "--self-test"]),
        ("Protocol, Twist, Ring, Threshold & Adaptor Attacks (H28-H140)", ["python3", str(HERE / "protocol_attacks.py"), "--self-test"]),
        ("Batch-S3 X-only Engine, 2D C-BSGS, Multi-Target & Birthday (H3+H5+H6+H144+H154)", ["python3", str(HERE / "batch_s3_scanner.py"), "--self-test"]),
        ("GLV + C-divisor 5x5 Lattice Solver (H2)", ["python3", str(HERE / "glv_cdivisor_lattice.py"), "--self-test"]),
        ("Forensic Auditor Unified Triage Pipeline", ["python3", str(HERE / "forensic_auditor.py"), "--self-test"]),
    ]
    for title, cmd in scripts:
        print("=" * 72)
        print(f"TEST SUITE: {title}")
        print("=" * 72)
        subprocess.run(cmd, check=True)
    print("\nALL C-DIVISOR TOOLKIT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

