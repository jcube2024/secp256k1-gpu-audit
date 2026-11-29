# `secp256k1-gpu-audit`

**Zero-Knowledge GPU & ML Cryptanalysis Benchmark and Side-Channel Audit Suite for 256-bit `secp256k1` ECDSA**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA 12.0](https://img.shields.io/badge/CUDA-12.0%2B-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Curve: secp256k1](https://img.shields.io/badge/Curve-secp256k1%20256--bit-orange.svg)](#)
[![Zero-Knowledge Verified](https://img.shields.io/badge/Validation-100%25%20Synthetic%20ZK-brightgreen.svg)](#third-party-attributions--ethics)

> **All benchmarks run strictly on synthetic, Zero-Knowledge test data** generated locally to audit ECDSA implementations, hardware wallets, HSMs, and RNGs. No real-world keys or third-party addresses are targeted.

---

## Highlights — Full 256-bit `secp256k1` on a Single 4 GB Laptop (`RTX 3050 Laptop`)

We virtualized **8–16 TB** of Fourier space into **~450 MB VRAM** (`v4 FP16 cuFFT`, `71.1×` faster than baseline), built a **5-Bucket NVMe Streaming Wagner** engine (`< 5 GB RAM`), integrated **Smooth `C-Divisor`** modular transforms ($N \equiv 1 \pmod{192}$, $N \pm 1$, $5N - 21$), **GPU Tensor-Core Beam-Sieve-CVP**, **IRLS-Huber outlier suppression**, a **Zero-Knowledge Blind Leakage Router**, and a **GSO-Profile Feasibility Controller**:

| # | Engine / Attack Class | Setting (256-bit `secp256k1`) | Hardware / Memory | Verified ZK Result | Source |
|---|---|---|---|---|---|
| 1 | **v4 FP16 cuFFT (`K=8`, `4 B/pair`)** | `3.00` bits MSB, `128M` sigs, `B=39` (`8 TB` virtual FFT) | `~450 MB` VRAM, `1.03 ms/batch` | **Full 256/256-bit `d·G == Q` in `5 min 01 s`** (`SNR = 8.99 → 1132.7`) | [`cuda/full_256bit_3bit_v4.cu`](cuda/full_256bit_3bit_v4.cu) |
| 2 | **5-Bucket NVMe Streaming Wagner + v4 FP16** | `3.00` bits MSB from **only `500,000` sigs** (`256×` fewer!), `B=40` (`16 TB` FFT) | `< 5 GB` RAM, `~450 MB` VRAM, `19 GB` SSD | **`dist = 0 / 2^40`, `SNR = 7.40`, `12.4 min`** | [`cuda/streaming_wagner_500k_v4.cu`](cuda/streaming_wagner_500k_v4.cu) |
| 3 | **1-Pass Noisy `LadderLeak` (No RANSAC)** | `4.00` bits MSB + **`2.0%` random 256-bit outliers** (`2.56M` errors) | `~450 MB` VRAM, `1.12 ms/batch` | **`dist = 0 / 2^40`, `SNR = 7.40`, `6.3 min`** | [`cuda/ladderleak_2pct_v4.cu`](cuda/ladderleak_2pct_v4.cu) |
| 4 | **`C-Divisor (C=24 \| 192)` + v4 FP16 cuFFT** | **0 bits MSB leak!** `(k mod 24) ∈ {0, 1}` + `1.5%` random outliers | `~450 MB` VRAM, `1.03 ms/batch` | **Raw bias `0.00027` → `0.9738`; `dist = 0 / 2^39`, `SNR = 7.88`, `2 min 40 s`** | [`cuda/cdivisor_v4_fp16_cufft.cu`](cuda/cdivisor_v4_fp16_cufft.cu) |
| 5 | **2nd-Harmonic `G6K → 4 TB CSR cuFFT`** | **Non-Convex Bimodal** `[0, n/32) ∪ [n/2, n/2+n/32)`, `132` sigs | `~450 MB` VRAM (`BKZ-32` = `False`) | **`dist = 0 / 2^38`, `SNR = 172.90`, `29.05 s`** | [`python/g6k_nonconvex_bimodal.py`](python/g6k_nonconvex_bimodal.py) |
| 6 | **GPU Tensor-Core `Beam-Sieve-CVP`** | `3.50` bits MSB, `m=85`, `BKZ-60`, `ns=68` (`Babai` failed) | `~900 MB` VRAM (`cuBLAS TF32`) | **Exact 256-bit key in `0.21 s`** (`1,701` Babai-lifts) | [`cuda/sieve_cvp_gpu.cu`](cuda/sieve_cvp_gpu.cu) |
| 7 | **Sub-Noise-Floor `Top-K + L=8 GPU Predicate`** | `3.50` bits MSB, starved `M=8M` (Top-1 FFT failed; key at **Rank `#193`**) | `~450 MB` VRAM | **Key recovered in `0.31 s`** (`Pred SNR = 9.80`) | [`cuda/batched_cufft_predicate.cu`](cuda/batched_cufft_predicate.cu) |
| 8 | **GPU `CUB RadixSort` Wagner + `Huber-Sieve` ($L_1$)** | `32M` Wagner round / `20–40%` outliers (`L2 BKZ` fails) | RTX 3050 | **`30.0×` vs 16-core CPU (`0.045 s`)** / **`0.29–0.83 s` SOLVED** | [`cuda/wagner_gpu_cub_radix.cu`](cuda/wagner_gpu_cub_radix.cu), [`cuda/huber_sieve_gpu.cu`](cuda/huber_sieve_gpu.cu) |
| 9 | **ML / Robust Optimization Audit Suite** | `IRLS-Huber` ($w_i \in [0, 1]$), **Blind Multi-Divisor Router**, **GSO Controller** | CPU + GPU | **100% outlier suppression (`20–35%`)**, **SNR `16.5–19.7` blind routing**, **23s feasibility prediction** | [`audit_cli.py`](audit_cli.py) |
| 10 | **Toroidal ResNet v4.0 (`T^560`) & v3.1** | **Multi-Lag `{1,2,4,8,16}` + 5 Smooth `C-Divisors` + 16 Odd Primes** (`1120-dim`, L1 Gate, `cuBLAS`) | RTX 3050 (`0.77 s/test`) | **Catches Lag-8 HSM (`Z=+17.8σ`), `5N-21` 0-bit MSB (`Z=+22.6σ`), & `mod 17` (`Z=+9.0σ`) with exact gate attribution** | [`cuda/toroidal_resnet_v4.cu`](cuda/toroidal_resnet_v4.cu), [`cuda/toroidal_resnet_v3.cu`](cuda/toroidal_resnet_v3.cu) |
| 11 | **Semaev $S_3, S_4$ Solver & `C-Divisor` / GLV Toolkit** | X-only Vieta $S_3$ + $H_C$-stream $O(W^{1/3})$ solver, 44-bit GPU BSGS (`0.83 s`), Batch-$S_3$ CUDA & GLV-HNP | RTX 3050 + CPU | **Full modular & curve-side toolkit (`run_all_tests.py` + `bench_s4.py`)** | [`s4_solver/`](s4_solver/README.md), [`c_divisor_toolkit/`](c_divisor_toolkit/README.md), [`cuda/gpu_bsgs_44bit.cu`](cuda/gpu_bsgs_44bit.cu) |

![256-bit Phase Map](media/charts/fig1_phase_map_256bit.png)

---

## Architecture & Unified Audit CLI

```
Public ECDSA Signatures (t_i, u_i)  [Strictly Zero-Knowledge]
        │
        ├──► python/cdivisor_catalog.py   Smooth C-Divisors (N-1, N+1, 5N-21, 5N+7, 6N+1)
        ├──► python/blind_router.py       Zero-mean dual-lattice spectral probe (h=1, h=2, Smooth C)
        ├──► python/gso_controller.py     Real ||b*_i|| q-plateau & RTX VRAM feasibility planner
        └──► python/irls_huber.py         IRLS w_i in [0, 1] outlier suppression (20–35% outliers)
                    │
                    ▼
        Optimal CUDA GPU & Curve Engines (cuda/*, s4_solver/*, c_divisor_toolkit/*)
        ├── v4 FP16 cuFFT (8–16 TB virtual FFT in ~450 MB VRAM, 71.1× speedup)
        ├── 5-Bucket NVMe Streaming Wagner (500k -> 600M virtual pairs, <5 GB RAM)
        ├── GPU Tensor-Core Beam-Sieve-CVP & Patched G6K-GPU-Tensor (third_party/)
        ├── Toroidal ResNet v3.1 & Toroidal Fourier Net (VRAM-resident 896-dim cuBLAS)
        ├── GPU L1/Huber-Sieve & 30× GPU CUB RadixSort Wagner
        └── Semaev S_3/S_4 X-only Interval Solver, 44-bit GPU BSGS & GLV/C-Divisor Toolkit
```

### Repository Structure
- `audit_cli.py` & `python/` — Unified `(r, s, z)` CLI auditor, resumable cross-file pipeline (`auto_pipeline.py`), automated cascade (`cdiv_auto_audit.py`), geometric/topological/chaos & factor-graph BP detectors (`toroidal_topo_chaos.py`), synthetic ZK generator, Smooth `C-Divisor` catalog, Blind Multi-Divisor Router, GSO Controller, `IRLS-Huber`, and `G6K` exporters.
- `cuda/` — All **17 standalone CUDA engines** (`make -j4 all` builds into `build/`), including `toroidal_resnet_v4`, `cdiv_ransac_lll_gpu`, and `gpu_dual_xray`.
- `cpp/` — Native C++17 `libfplll` POSIX fork-pool dual-pair generator (`fast_dual_gen.cpp`) with GNR pruning strategies.
- `s4_solver/` — Semaev $S_3, S_4$ X-only Vieta + $H_C$-stream $O(W^{1/3})$ interval solver.
- `c_divisor_toolkit/` — Smooth `C-Divisor` + GLV + Batch-$S_3$ CUDA/C++ toolkit & tests.
- `third_party/G6K-GPU-Tensor/` — Our CUDA 12 / Python 3.12 / RTX 3050 patched `G6K-GPU-Tensor` (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
- `docs/` — 4-part scientific paper series (`docs/papers/01..04`), overview papers (`PAPER_EN.md`, `ARTICLE_RU.md`), RU/EN usage guides, and conference slides.
- `media/` & `examples/` — 300 DPI PNG + SVG publication charts, portable live stage demo, and sample `(r, s, z)` CSV.

### Quick Start

```bash
# 1. Build all CUDA engines (default ARCH=sm_86 for RTX 30xx; override with ARCH=sm_89 / sm_90)
make -j4 all

# 2. Generate a synthetic Zero-Knowledge (r, s, z) CSV dataset (clean / msb / bimodal / cdiv / noisy)
python3 audit_cli.py generate --type cdiv --divisor 64 --count 160 --out test_cdiv64.csv

# 3. Audit ANY (r, s, z) signature file (CSV / TXT / JSONL) — checks nonce reuse, h=1, h=2, & Smooth C-Divisors!
python3 audit_cli.py audit --input test_cdiv64.csv --mode probe --divisors 12,24,48

# 4. Run GSO-profile VRAM/solvability planning or IRLS-Huber (20-35% outliers) on an (r, s, z) file
python3 audit_cli.py audit --input test_cdiv64.csv --mode plan --bits 3.5 --vram-gb 3.2

# 5. Inspect the secp256k1 Smooth C-Divisor catalog (N±1, 5N-21, 5N+7, 6N+1)
python3 audit_cli.py catalog

# 6. Run a full 256-bit GPU benchmark (e.g., C-Divisor + v4 FP16 cuFFT)
python3 audit_cli.py bench cdivisor_v4_fp16_cufft

# 7. Full Automated Cascade Auditor (single CSV or entire folder --dir):
#    Checks Cross-Key & Nonce Reuse, H89 GLV, LCG/Linear Step, Toroidal ResNet v4.0,
#    H45 Diff-Pairs, H41 Near-C-Divisor, Iterative 2^23 GPU Dual-Lattice X-Ray
#    (5b MSB, Bimodal h=2, Small C=64..2^19, Mid-Bit 32/64/96, Drift, Diff2, GLV, Z-corr),
#    and GPU Batched Weighted/Sliding RANSAC-LLL (23 C-Divisors up to 2^128)!
python3 python/cdiv_auto_audit.py --dir /path/to/folder --use-resnet-v4 --deep-dual --draws 15000 --out hits.txt
```

---

## Documentation, Scientific Paper Series & Media

### User Guides
- **User Guide & CLI Reference (RU):** [`docs/USAGE_RU.md`](docs/USAGE_RU.md)
- **User Guide & CLI Reference (EN):** [`docs/USAGE_EN.md`](docs/USAGE_EN.md)

### 5-Part Scientific Paper Series (`docs/papers/`)
1. **Paper I — Smooth `C-Divisor` Band Structure & Invisible Modular Leakage:** [`docs/papers/01_smooth_c_divisor_and_band_structure.md`](docs/papers/01_smooth_c_divisor_and_band_structure.md) *(Theorems 1–4, $N \equiv 1 \pmod{192}$, $5N - 21$, `C=24 + v4 FP16 cuFFT`, Semaev $S_3$)*
2. **Paper II — `16 TB` Virtual `FP16 cuFFT` & `5-Bucket NVMe Streaming Wagner`:** [`docs/papers/02_memory_virtualization_16tb_fp16_cufft_wagner.md`](docs/papers/02_memory_virtualization_16tb_fp16_cufft_wagner.md) *(`71.1×` speedup, exact `L=8` law, `500k`-sig record, `LadderLeak 2%`, `Top-K` predicate, `30×` CUB Wagner)*
3. **Paper III — `G6K` Hybrids, GPU Tensor-Core `Beam-Sieve-CVP` & Robust ML Auditing:** [`docs/papers/03_g6k_hybrids_beam_sieve_cvp_and_robust_ml.md`](docs/papers/03_g6k_hybrids_beam_sieve_cvp_and_robust_ml.md) *(Non-convex bimodal `29s`, `Beam-Sieve-CVP` `0.21s`, real `2.50`-bit `q`-ary plateau, `IRLS-Huber`, Blind Router, GSO Controller)*
4. **Paper IV — Catalog of 12 Refuted Hypotheses & DGX Spark / FPGA Roadmap:** [`docs/papers/04_refuted_hypotheses_and_nextgen_hardware_roadmap.md`](docs/papers/04_refuted_hypotheses_and_nextgen_hardware_roadmap.md) *(Rigorous proofs of impossibility R1–R12 + quantitative DGX Spark 128 GB & FPGA scaling)*
5. **Paper V — Toroidal ResNet v3.1 & Toroidal Fourier Networks on $\mathbb{T}^{448}$:** [EN](docs/papers/05_toroidal_resnet_and_fourier_nets.md) | [RU](docs/knowledge_base/ru/TOROIDAL_RESNET_ARTICLE_RU.md) *(896-dim circular phase embeddings, Two-Phase L1 Feature Gate, 5% mid-bit & `mod 17` detection, and Toroidal v4 roadmap)*

### Bilingual Knowledge Base: ECC Handbook, Theorems & All 310 Hypotheses (`docs/knowledge_base/`)
- **Full Index (RU + EN):** [`docs/knowledge_base/README.md`](docs/knowledge_base/README.md)
- **Elliptic Curve Cryptography Handbook** *(Semaev $S_m$, McGuire–Mueller, zk-SNARK Pairings)*: [RU (64 KB)](docs/knowledge_base/ru/ECC_HANDBOOK_RU.md) | [EN](docs/knowledge_base/en/ECC_HANDBOOK_EN.md)
- **Smooth `C-Divisor` Theorem & `(a, b, C)` Reductions:** [RU (43 KB)](docs/knowledge_base/ru/C_DIVISOR_THEOREM_RU.md) | [EN](docs/knowledge_base/en/C_DIVISOR_THEOREM_EN.md)
- **All 310 Research Hypotheses (`H1–H310` — Confirmed, Bounded & Extended):** [RU (`H1–H160`)](docs/knowledge_base/ru/HYPOTHESES_H1_H160_RU.md) · [RU (`H161–H210`)](docs/knowledge_base/ru/HYPOTHESES_H161_H210_RU.md) · [RU (`H211–H260`)](docs/knowledge_base/ru/HYPOTHESES_H211_H260_BITCOIN_RU.md) · [RU (`H261–H310`)](docs/knowledge_base/ru/HYPOTHESES_H261_H310_CRYPTO_RU.md) | [EN Full Index](docs/knowledge_base/en/HYPOTHESES_H1_H310_EN.md)
- **Verified Facts & Explicitly Refuted Hypotheses:** [RU](docs/knowledge_base/ru/VERIFIED_AND_REFUTED_HYPOTHESES_RU.md) | [EN](docs/knowledge_base/en/VERIFIED_AND_REFUTED_HYPOTHESES_EN.md)

### Overview Articles & Media
- **Unified Overview Paper (EN):** [`docs/PAPER_EN.md`](docs/PAPER_EN.md)
- **Russian Technical Article (Habr / Conference):** [`docs/ARTICLE_RU.md`](docs/ARTICLE_RU.md)
- **Conference Slides Outline:** [`docs/SLIDES_OUTLINE.md`](docs/SLIDES_OUTLINE.md)
- **Media Assets (300 DPI PNG + SVG Charts & Live Stage Demo):** [`media/README.md`](media/README.md)

---

## Next-Generation Hardware Roadmap: NVIDIA DGX Spark + FPGA

All results above were achieved on a **single 4 GB VRAM consumer laptop (`RTX 3050 Laptop`, 15 GB RAM)**. Our empirical GSO measurements (`docs/PAPER_EN.md`, Section 5) pinpoint two exact hardware bottlenecks that next-generation hardware directly unlocks:

1. **NVIDIA DGX Spark (128 GB Unified LPDDR5x Memory + Blackwell Tensor Cores):**
   - **Why it matters:** On our 4 GB laptop, `G6K-GPU-Tensor` + `Beam-Sieve-CVP` caps out at `ns ≈ 96–98` (~3 GB VRAM), stopping short of the `2.50`-bit `q`-ary plateau (`ns ≈ 108–116`, ~25–60 GB memory). With **128 GB unified coherent memory**, DGX Spark eliminates PCIe transfers and opens **`ns = 108–116` (`beta = 115–125`)** on a desktop form factor — pushing full 256-bit `secp256k1` `Beam-Sieve-CVP` directly into the **`2.0–2.5`-bit regime**!
   - **Fourier scaling:** `128 GB` unified memory holds **`N = 2^31` (2 billion) pairs in-memory** without NVMe streaming, enabling **`2.50`-bit pure Fourier (`L = 9`)** and **`B = 42` (`64 TB` virtual FFT)**.
2. **FPGA Development Board (e.g., AMD/Xilinx UltraScale+ / Kria / Alveo):**
   - **Why it matters:** Both **v4 CSR phase-folding** (`__sincosf` + register recurrence) and **Bit-Shrinking Wagner merge-sort** are bandwidth-bound streaming pipelines with fixed bit-widths (`32-bit` packed pairs, `14-bit` phases).
   - **FPGA acceleration targets:**
     - **Pipelined CORDIC + Radix-2/4 Streaming FFT** directly in fabric/DSP slices (zero DRAM round-trips between folding and FFT!).
     - **Hardware 256-bit Modular Reduction (`secp256k1` `NC` fold) & Streaming Radix-Merge Wagner** at line rate (`100+ GB/s` HBM/DDR4).
     - **Hardware `S_3` Semaev X-only Curve Stepper** for ultra-low-power final key-window verification.

---

## Support This Open-Source Research (Hardware Fund)

This entire suite, all papers, and all reproducible CUDA/Python benchmarks are released **100% open-source under the MIT License**. If you find this research useful for auditing ECDSA implementations, cryptography education, or GPU/FPGA optimization, you can help fund our next-stage lab hardware (**NVIDIA DGX Spark + FPGA Dev Board**):

- **Goal:** NVIDIA DGX Spark (`~$3,000–$4,000`) + FPGA Dev Board (`~$1,500–$2,500`)
- **Bitcoin (BTC):** `16MnsRAKkW2jx2CbijUFwHaS1bUhadpBxT`
- **Ethereum / USDT (ERC-20):** `0xf10f3b53366c5e81285aa6dc1ebb7eff6e44101b`

Every donor/sponsor will be credited (if desired) in the upcoming **DGX Spark `2.0–2.5`-bit** and **FPGA Streaming Wagner/FFT** papers and benchmarks.

---

## Third-Party Attributions & Ethics

- Includes our CUDA 12 / Python 3.12 / RTX 3050 patched version of **G6K-GPU-Tensor** in [`third_party/G6K-GPU-Tensor/`](third_party/G6K-GPU-Tensor/) (upstream: <https://github.com/WvanWoerden/G6K-GPU-Tensor>). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`LICENSE`](LICENSE) for full attribution details.
- All tools in this repository are strictly intended for **defensive cryptographic auditing, side-channel testing of your own implementations, and reproducible academic research** using synthetic Zero-Knowledge test instances.
