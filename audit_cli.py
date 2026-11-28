#!/usr/bin/env python3
"""
secp256k1-gpu-audit: Unified CLI for Synthetic Zero-Knowledge ECDSA Implementation Auditing.
Supports real (r, s, z) signature files (CSV / TXT / JSONL), synthetic ZK dataset generation,
Smooth C-Divisor analysis, Blind Multi-Hypothesis Spectral Routing, GSO-Profile Feasibility
Planning, IRLS-Huber Outlier Suppression, and CUDA FP16 cuFFT / G6K Engines.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "python"))


def cmd_generate(args):
    import rsz_io

    info = rsz_io.generate_synthetic_rsz(
        out_path=args.out,
        leak_type=args.type,
        count=args.count,
        bits=args.bits,
        divisor=args.divisor,
        outliers=args.outliers,
        seed=args.seed,
    )
    print(f"=== GENERATED SYNTHETIC ZK (r, s, z) DATASET ===")
    print(f"  File       : {info['out_path']}")
    print(f"  Signatures : {info['count']} (outliers: {info['outliers_actual']})")
    print(f"  Leak Type  : {info['leak_type']} (bits={info['bits']}, divisor={info['divisor']})")
    print(f"  [ZK-ONLY] Hidden d_true (NOT written to CSV): {info['d_true_hex']}")


def cmd_audit(args):
    import rsz_io
    import blind_router

    data = rsz_io.load_rsz_file(args.input)
    print(f"=== secp256k1-gpu-audit: AUDITING (r, s, z) FILE ===")
    print(f"  Input      : {args.input}")
    print(f"  Loaded     : {data['count']} valid signatures (skipped {data['skipped']} header/invalid lines)")

    # 1. Instant Nonce-Reuse (duplicate r) check
    if data["duplicates"]:
        print(f"  [CRITICAL] NONCE REUSE DETECTED! {len(data['duplicates'])} duplicate-r pair(s) found (e.g. indices {data['duplicates'][0]})!")
    else:
        print(f"  [OK]       No duplicate-r nonce reuse detected.")

    if data["count"] < 16:
        print("  [!] Need at least 16 valid signatures to run lattice/spectral auditing.", file=sys.stderr)
        sys.exit(1)

    t_list, u_list = data["t_list"], data["u_list"]

    if args.mode in ("probe", "all"):
        custom_divs = None
        if args.divisors:
            custom_divs = [int(x.strip()) for x in args.divisors.split(",") if x.strip()]
        print(f"\n--- [1] Zero-Knowledge Blind Spectral & Smooth C-Divisor Probe ---")
        if data["count"] < 100:
            print(f"  [!] Only {data['count']} signatures available (recommended >= 100 for 6-bit dual probe).")
        res = blind_router.blind_audit_signatures(t_list, u_list, custom_divisors=custom_divs)
        print(f"  Harmonic h=1 (MSB / LadderLeak)  : SNR = {res['snr_h1']:.2f}")
        print(f"  Harmonic h=2 (Non-Convex Bimodal): SNR = {res['snr_h2']:.2f}")
        if "h_snrs" in res:
            h_line = " | ".join(f"h{h}={res['h_snrs'][h]:.2f}" for h in range(3, 9))
            print(f"  Higher Harmonics (3..8-modal)    : {h_line}")
        for dname, dsnr in res["div_snrs"].items():
            print(f"  Smooth C-Divisor [{dname:12s}] : SNR = {dsnr:.2f}")
        print(f"  Elapsed                          : {res['elapsed_s']:.2f}s")
        print(f"  >>> VERDICT : {res['verdict']}")
        print(f"  >>> ROUTE   : {res['engine']}")

    if args.mode in ("plan", "all"):
        import math
        import numpy as np
        from fpylll import BKZ, GSO, IntegerMatrix, LLL
        import gso_controller

        print(f"\n--- [2] GSO-Profile Feasibility & VRAM Planner (assumed leak={args.bits:.2f} bits) ---")
        m = min(data["count"], args.max_m)
        D = m + 1
        W_d = 3
        S = max(1, int(round(W_d * (2.0 ** args.bits))))
        M = IntegerMatrix(D, D)
        for i in range(m):
            M[i, i] = rsz_io.N_ORDER * S
            M[m, i] = t_list[i] * S
        M[m, m] = W_d
        LLL.reduction(M)
        for bs in (24, 32):
            if bs < D:
                BKZ.reduction(M, BKZ.Param(block_size=bs, max_loops=1, float_type="ld"))
        gso = GSO.Mat(M, float_type="ld")
        gso.update_gso()
        r_norms = np.array([gso.get_r(i, i) for i in range(D)], dtype=np.float64)
        best, _ = gso_controller.predict_from_gso(r_norms, args.bits, S, max_vram_gb=args.vram_gb)
        if best:
            st = "SOLVABLE on GPU" if best["feasible"] else "INFEASIBLE at current m/beta (need higher beta or more VRAM)"
            print(f"  m={m} (D={D}) | opt ns={best['ns']} (kappa={best['kappa']}) | ratio={best['ratio']:.3f} | "
                  f"N_ball={best['n_ball']:.2e} | Babai={best['head_prob']:.3f} | VRAM={best['est_vram_gb']:.2f} GB => {st}")
        else:
            print(f"  No feasible tail-sieve configuration found within {args.vram_gb:.1f} GB VRAM.")

    if args.mode == "irls":
        import irls_huber

        print(f"\n--- [3] Zero-Knowledge IRLS-Huber Outlier-Resilient Lattice Audit (bits={args.bits:.1f}) ---")
        B_bound = int(rsz_io.N_ORDER / (2.0 ** args.bits))
        m_use = min(len(t_list), 64)
        d_hat, inl, rests, n_cln, n_sup, dt = irls_huber.irls_huber_attack(
            t_list[:m_use], u_list[:m_use], B_bound, n_restarts=args.restarts, sub_m=args.sub_m
        )
        if d_hat is not None:
            print(f"  [SOLVED] Recovered key in {dt:.2f}s (restarts={rests})!")
            print(f"    Inliers (w>0.9): {n_cln}/{m_use} | Suppressed outliers (w<0.05): {n_sup}/{m_use}")
            print(f"    Key = 0x{d_hat:064x}")
        else:
            print(f"  [NO KEY FOUND] Completed {rests} IRLS restarts in {dt:.2f}s (no MSB+outlier bias detected at {args.bits:.1f} bits).")


def main():
    ap = argparse.ArgumentParser(
        prog="audit_cli.py",
        description="secp256k1-gpu-audit: Zero-Knowledge ECDSA Side-Channel & Leakage Audit Suite",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. Generate synthetic r,s,z CSV
    p_gen = sub.add_parser("generate", help="Generate synthetic Zero-Knowledge (r, s, z) CSV signatures")
    p_gen.add_argument("--type", choices=["clean", "msb", "bimodal", "trimodal", "cdiv", "noisy"], default="msb")
    p_gen.add_argument("--count", type=int, default=160, help="Number of signatures to generate")
    p_gen.add_argument("--bits", type=float, default=6.0, help="MSB/bimodal/noisy leak bits (default: 6.0)")
    p_gen.add_argument("--divisor", type=int, default=64, help="Divisor C for --type cdiv (default: 64)")
    p_gen.add_argument("--outliers", type=float, default=0.0, help="Fraction of random 256-bit outliers (0.0..0.5)")
    p_gen.add_argument("--seed", type=int, default=20261128)
    p_gen.add_argument("--out", type=str, required=True, help="Output CSV file path")

    # 2. Audit real/synthetic r,s,z file
    p_aud = sub.add_parser("audit", help="Audit an ECDSA (r, s, z) signature file (CSV / TXT / JSONL)")
    p_aud.add_argument("--input", type=str, required=True, help="Input file with r,s,z signatures")
    p_aud.add_argument("--mode", choices=["probe", "plan", "irls", "all"], default="probe", help="Audit mode")
    p_aud.add_argument("--divisors", type=str, default="", help="Extra comma-separated C-Divisors to probe (e.g. 12,24,48)")
    p_aud.add_argument("--bits", type=float, default=20.0, help="Assumed MSB bits for --mode irls / plan")
    p_aud.add_argument("--max-m", type=int, default=100, help="Max signatures for GSO planner")
    p_aud.add_argument("--vram-gb", type=float, default=3.2, help="Target GPU VRAM budget in GB")
    p_aud.add_argument("--restarts", type=int, default=300, help="Max restarts for --mode irls")
    p_aud.add_argument("--sub-m", type=int, default=15, help="Subset size for --mode irls")

    # 3. Built-in demos & catalog
    sub.add_parser("catalog", help="Print the full secp256k1 Smooth C-Divisor catalog (N±1, 5N-21, 5N+7, 6N+1)")
    sub.add_parser("probe", help="Run Zero-Knowledge Blind Leakage Classifier & Multi-Divisor Router demo")
    sub.add_parser("plan", help="Run GSO-Profile Parameter Controller & RTX 3050 VRAM Feasibility Predictor demo")
    sub.add_parser("irls", help="Run Zero-Knowledge IRLS-Huber (w_i in [0, 1]) vs L2 BKZ outlier benchmark")

    # 4. Run compiled CUDA benchmarks
    p_bench = sub.add_parser("bench", help="Run a compiled CUDA GPU benchmark engine")
    p_bench.add_argument(
        "engine",
        choices=[
            "full_256bit_3bit_v4",
            "streaming_wagner_500k_v4",
            "ladderleak_2pct_v4",
            "cdivisor_v4_fp16_cufft",
            "huber_sieve_gpu",
            "batched_cufft_predicate",
            "wagner_gpu_cub_radix",
            "toroidal_resnet_v4",
        ],
    )

    args = ap.parse_args()

    if args.cmd == "generate":
        cmd_generate(args)
    elif args.cmd == "audit":
        cmd_audit(args)
    elif args.cmd == "catalog":
        import cdivisor_catalog
        cdivisor_catalog.print_catalog()
    elif args.cmd == "probe":
        import blind_router
        blind_router.run_zk_demo()
    elif args.cmd == "plan":
        import gso_controller
        gso_controller.main()
    elif args.cmd == "irls":
        import irls_huber
        irls_huber.main()
    elif args.cmd == "bench":
        bin_path = os.path.join(ROOT, "build", args.engine)
        if not os.path.exists(bin_path):
            print(f"[!] Binary {bin_path} not built yet. Run `make all` first.", file=sys.stderr)
            sys.exit(1)
        cmd = [bin_path, "--self-test", "24000"] if args.engine == "toroidal_resnet_v4" else [bin_path]
        sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
