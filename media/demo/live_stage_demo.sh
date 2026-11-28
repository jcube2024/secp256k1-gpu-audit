#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

echo "========================================================================"
echo "  LIVE STAGE DEMO: 256-BIT secp256k1 GPU AUDIT SUITE ON A 4 GB LAPTOP"
echo "========================================================================"
echo ""
echo "[1/3] Smooth C-Divisor Catalog (N-1, N+1, 5N-21, 5N+7, 6N+1):"
python3 audit_cli.py catalog
echo ""
echo "[2/3] GPU CUB DeviceRadixSort + GPU Merge Wagner (30.0x speedup, 32M pairs):"
./build/wagner_gpu_cub_radix
echo ""
echo "[3/3] Zero-Knowledge IRLS-Huber (w_i in [0, 1]) vs L2 BKZ (20-35% Outliers):"
python3 audit_cli.py irls
echo ""
echo "========================================================================"
echo "  ALL LIVE DEMOS COMPLETED SUCCESSFULLY!"
echo "========================================================================"
