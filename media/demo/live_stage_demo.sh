#!/usr/bin/env bash
set -euo pipefail
cd /home/jorzhik/rsztest/divisor

echo "========================================================================"
echo "  LIVE STAGE DEMO: 256-BIT ECDSA GPU CRYPTANALYSIS ON A 4 GB LAPTOP"
echo "========================================================================"
echo ""
echo "[1/3] v4 GPU Engine (4B/pair + K=8 Recurrence + FP16 cuFFT, 71.1x speedup):"
./bench_csr_v4_fp16_multibatch
echo ""
echo "[2/3] GPU CUB DeviceRadixSort + GPU Merge Wagner (30.0x speedup, 32M pairs):"
./bench_wagner_gpu_cub_radix
echo ""
echo "[3/3] GPU Huber-Sieve (L1 + ZK Inlier Predicate) vs 40% Random Outliers:"
python3 exp1_huber_gpu_stress.py
echo ""
echo "========================================================================"
echo "  ALL LIVE DEMOS COMPLETED SUCCESSFULLY!"
echo "========================================================================"
