#!/usr/bin/env python3
"""
secp256k1-gpu-audit: Unified CLI for Synthetic Zero-Knowledge ECDSA Implementation Auditing.
Combines Smooth C-Divisor Analysis, Blind Multi-Hypothesis Spectral Routing, GSO-Profile
Feasibility Planning, IRLS-Huber Outlier Suppression, and CUDA FP16 cuFFT / G6K Engines.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "python"))


def main():
    ap = argparse.ArgumentParser(
        prog="audit_cli.py",
        description="secp256k1-gpu-audit: Zero-Knowledge ECDSA Side-Channel & Leakage Audit Suite",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("catalog", help="Print the full secp256k1 Smooth C-Divisor catalog (N±1, 5N-21, 5N+7, 6N+1)")
    sub.add_parser("probe", help="Run Zero-Knowledge Blind Leakage Classifier & Multi-Divisor Router demo")
    sub.add_parser("plan", help="Run GSO-Profile Parameter Controller & RTX 3050 VRAM Feasibility Predictor")
    sub.add_parser("irls", help="Run Zero-Knowledge IRLS-Huber (w_i in [0, 1]) vs L2 BKZ outlier benchmark")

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
        ],
    )

    args = ap.parse_args()

    if args.cmd == "catalog":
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
        sys.exit(subprocess.call([bin_path]))


if __name__ == "__main__":
    main()
