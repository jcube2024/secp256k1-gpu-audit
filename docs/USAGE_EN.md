# `secp256k1-gpu-audit` User Guide & CLI Reference (EN)

Step-by-step instructions for installing, generating synthetic Zero-Knowledge `(r, s, z)` signature datasets, auditing your own ECDSA signature files, and running the CUDA GPU benchmark engines.

---

## 1. Requirements & Build

### Prerequisites
- **OS:** Linux (Ubuntu 22.04 / 24.04 or compatible)
- **GPU:** NVIDIA GPU with CUDA 12.0+ (verified on `RTX 3050 Laptop`, `4 GB VRAM`, `sm_86`)
- **Python:** `3.10+` with `numpy` and `fpylll`

```bash
sudo apt update && sudo apt install -y build-essential libsecp256k1-dev python3-pip
pip install numpy fpylll

cd secp256k1-gpu-audit
# Override ARCH=sm_89 (RTX 40xx) or ARCH=sm_90 (Hopper/Blackwell) if needed
make -j4 all
```

---

## 2. Input `(r, s, z)` Signature Format

`audit_cli.py audit --input <file>` accepts ECDSA signatures from a single public key in:
- **CSV** (with or without `r,s,z` header), **TSV / whitespace-separated TXT** (`#` comments ignored), or **JSONL** (`{"r": "0x...", "s": "0x...", "z": "0x..."}`).
- Values may be **hex** (`0x...` or 60+ hex chars) or **decimal**.
- `python/rsz_io.py` automatically validates $0 < r, s < N$, checks for **duplicate-`r` nonce reuse**, and converts each signature into HNP scalars $t_i = r_i s_i^{-1} \bmod N$, $u_i = z_i s_i^{-1} \bmod N$ ($k_i \equiv u_i + t_i d \pmod N$).

---

## 3. Generating Synthetic Zero-Knowledge `(r, s, z)` Datasets

```bash
# Clean random signatures (negative control)
python3 audit_cli.py generate --type clean --count 160 --out tmp_clean.csv

# 6-bit MSB leakage
python3 audit_cli.py generate --type msb --bits 6 --count 160 --out tmp_msb.csv

# Non-convex bimodal leakage ([0, B/2) U [N/2, N/2 + B/2))
python3 audit_cli.py generate --type bimodal --bits 6 --count 160 --out tmp_bimodal.csv

# Modular C-Divisor leakage (0 bits MSB leak! k mod 64 == 0)
python3 audit_cli.py generate --type cdiv --divisor 64 --count 160 --out tmp_cdiv64.csv

# Noisy leakage (20-bit MSB + 30% completely random 256-bit outliers)
python3 audit_cli.py generate --type noisy --bits 20 --outliers 0.30 --count 64 --out tmp_noisy.csv
```

---

## 4. Auditing `(r, s, z)` Signature Files

```bash
# 1. Blind multi-hypothesis spectral & Smooth C-Divisor probe (h=1, h=2, N±1, 5N-21 + custom divisors)
python3 audit_cli.py audit --input tmp_cdiv64.csv --mode probe --divisors 12,24,48

# 2. GSO-profile VRAM & solvability planner on your loaded signatures
python3 audit_cli.py audit --input tmp_msb.csv --mode plan --bits 3.5 --vram-gb 3.2

# 3. IRLS-Huber (w_i in [0, 1]) outlier-resilient lattice audit (handles 20-35% random outliers)
python3 audit_cli.py audit --input tmp_noisy.csv --mode irls --bits 20 --restarts 300 --sub-m 15
```

### Interpreting `probe` SNR
- Decorrelated noise floor is `~3.2–4.2`; **`SNR >= 5.8`** indicates a `>6σ` leakage detection.
- High `h1` → MSB leakage; high `h2` with low `h1` → Non-Convex Bimodal; high `Smooth C-Divisor` with low `h1` → Modular `C-Divisor` bias.

---

## 5. Catalog & Compiled GPU Benchmarks

```bash
python3 audit_cli.py catalog
python3 audit_cli.py bench cdivisor_v4_fp16_cufft
python3 audit_cli.py bench full_256bit_3bit_v4
python3 audit_cli.py bench streaming_wagner_500k_v4
python3 audit_cli.py bench ladderleak_2pct_v4
python3 audit_cli.py bench huber_sieve_gpu
python3 audit_cli.py bench wagner_gpu_cub_radix

# Toroidal ResNet v4.0 (T^560 / 1120-dim, --score-csv neural exporter)
./build/toroidal_resnet_v4 --self-test 24000
./build/toroidal_resnet_v4 examples/sample_rsz.csv 100000 --real-only --score-csv scored.csv

# GPU Batched Weighted / Sliding-Window RANSAC-LLL (2,600+ LLL/s, C >= 2^20, unknown r0)
./build/cdiv_ransac_lll_gpu --self-test 50000
./build/cdiv_ransac_lll_gpu data.csv --C 0x100000 --window 17 --stride 1 --draws 50000

# Full Automated Cascade Auditor (single CSV or --dir folder + Native C++ fast_dual_gen + GPU X-Ray + ResNet v4.0)
# Covers: Cross-Key & Nonce Reuse, H89 GLV, LCG/Linear Step, Toroidal ResNet v4.0 / Rayleigh,
# H45 Diff-Pairs, H41 Near-C-Divisor (±16b), Batched 2^23 GPU X-Ray + HARM_SUM + DEEP_MF
# (5b/4.75b/4.5b MSB, Bimodal h=2, Small C=64..2^19, Mid-Bit 32/64/96, Drift, H78 Diff2, GLV, k-z),
# grey-zone suspect logging (--suspects), Echelon-3 Wagner advisory (--auto-wagner), and 23 GPU C-Divisors:
python3 python/cdiv_auto_audit.py --self-test
python3 python/cdiv_auto_audit.py data.csv --use-resnet-v4 --deep-dual --ultra-xray --draws 15000 --out hits.txt
python3 python/cdiv_auto_audit.py data.csv --dead-zone --suspects suspects.txt --auto-wagner   # 1k-30k sigs (4.5b MSB)
python3 python/cdiv_auto_audit.py data.csv --lsb --ultra-xray                                 # 5b LSB (C=32) & Split MSB+LSB (3b+3b, C=2..64)
python3 python/cdiv_auto_audit.py data.csv --full-bits                                        # full 256-bit sliding mid-bit scan (15 shifts)
python3 python/cdiv_auto_audit.py data.csv --insane-xray                                      # BKZ-36 (max_loops=2) for 150-300 sigs
python3 python/cdiv_auto_audit.py data.csv --all-scans --out hits.txt                         # full maximum-coverage scan
python3 python/cdiv_auto_audit.py --dir /path/to/folder --use-resnet-v4 --deep-dual --ultra-xray --out hits.txt

# Fire-and-Forget Resumable Multi-Echelon Pipeline (cross-file GLV/nonce cascade + adaptive defect promotion):
python3 python/auto_pipeline.py /path/to/folder --hits pipeline_hits.txt --report pipeline_report.txt
python3 python/auto_pipeline.py /path/to/folder --thorough --state pipeline_state.json

# Standalone v4 FP16 cuFFT (71.1x) & 44-bit GPU BSGS (0.83s) benchmarks
./build/bench_csr_v4_fp16_multibatch
./build/gpu_bsgs_44bit

# G6K Dual-Sieve -> 4 TB CSR cuFFT hybrids (132 sigs: non-convex bimodal & 3.5-bit Stage-2 predicate)
python3 python/g6k_nonconvex_bimodal.py && ./build/g6k_batched_cufft_solver g6k_bimodal_dump.bin
python3 python/g6k_hybrid_35bit_predicate_export.py && ./build/g6k_hybrid_predicate_solver g6k_35bit_pred_dump.bin

# Semaev S_3/S_4 X-only interval solver & Smooth C-Divisor / GLV Toolkit
python3 s4_solver/bench_s4.py
python3 c_divisor_toolkit/run_all_tests.py
```
