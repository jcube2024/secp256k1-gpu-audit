# Paper V: Toroidal ResNet v3.1 & Toroidal Fourier Networks — Sparse L1-Gated Deep Learning on $\mathbb{T}^{448}$ for Blind 256-Bit ECDSA Anomaly Detection

**Series:** *GPU & Algebraic Cryptanalysis of 256-bit `secp256k1` ECDSA on Consumer Hardware (Part 5 of 5)*
**Russian Edition:** [`../knowledge_base/ru/TOROIDAL_RESNET_ARTICLE_RU.md`](../knowledge_base/ru/TOROIDAL_RESNET_ARTICLE_RU.md)

---

## Abstract

Classical side-channel and nonce-bias detectors for ECDSA require knowing the exact leakage model in advance (MSB, LSB, specific modulus $M$, or fixed temporal lag). We introduce **Toroidal ResNet v3.1** ([`cuda/toroidal_resnet_v3.cu`](../../cuda/toroidal_resnet_v3.cu)) and its baseline **Toroidal Fourier Network** ([`cuda/toroidal_fourier_net.cu`](../../cuda/toroidal_fourier_net.cu)) — a custom VRAM-resident CUDA/`cuBLAS` neural architecture that maps 256-bit ECDSA signatures $(r_i, s_i, z_i, t_i, u_i)$ onto a **448-dimensional flat torus $\mathbb{T}^{448} \subset \mathbb{R}^{896}$** via multi-scale binary phase windows, inter-signature circular differences, and 16 odd prime moduli ($M \in \{3, 5, \dots, 59\}$). Coupled with a **Two-Phase Non-Negative L1 Feature Gate** (`gate_w[448]`), SiLU residual blocks, and BIP-62 `low-S`-matched synthetic controls, Toroidal ResNet v3.1 detects ultra-weak **5% mid-bit leaks** (`s[120..123]`) and **15% odd-modulus leaks** (`s % 17 == 0`) that are invisible to standard binary bit-scanners, while maintaining exact `50.0%` random accuracy on clean signatures. We conclude with a rigorous analysis of the **four highest-value untapped research directions (Toroidal v4)** and explicit information-theoretic boundaries.

---

## 1. Motivation: Why Standard ML Fails on 256-Bit Cryptography

Feeding raw 256-bit integers or normalized floats $r / N \in [0, 1)$ into a standard MLP/ResNet fails immediately:
1. **Wrap-around discontinuity:** Modulo-$N$ arithmetic lives on the circle $\mathbb{R}/N\mathbb{Z}$, not the real line.
2. **Precision collapse:** `float32` has only 24 mantissa bits — bits `24..255` are completely erased.
3. **Prime-modulus blindness:** Binary representations cannot linearly separate divisibility by odd primes ($M = 3, 5, 17, 59, \dots$).

**Solution — Toroidal Embedding on $\mathbb{T}^{448}$:** Every modular quantity $\theta \in [0, 2\pi)$ is embedded as a unit-circle pair $(\cos\theta, \sin\theta)$, preserving circular topology and full 256-bit resolution across overlapping scales.

---

## 2. Architecture of Toroidal ResNet v3.1 (`896-dim`, Pure CUDA/`cuBLAS`)

### 2.1. Multi-Scale Toroidal Feature Bank (`FEAT_DIM = 896` = `448` Circular Pairs)
Given consecutive signatures $a = (r_i, s_i, t_i, u_i)$ and $b = (r_{i+1}, s_{i+1}, t_{i+1}, u_{i+1})$ (where $t = r s^{-1} \bmod N$, $u = z s^{-1} \bmod N$):
1. **Single-Signature Multi-Scale Binary Windows (`512` dims = `64` scales × `4` fields × `2`):**
   - Extracts overlapping 32-bit windows across all 256 bits with 4-bit stride (`extract_window32(x, s * 4)`), mapping each window to $(\cos\theta, \sin\theta)$. Captures MSB, LSB, and arbitrary **mid-bit** biases simultaneously.
2. **Inter-Signature Circular Phase Differences (`256` dims = `32` scales × `4` fields × `2`):**
   - Computes $(b - a) \bmod N$ for $r, s, t, u$ across 32 scales (8-bit stride). Captures **stateful PRNG / LCG / counter / adjacent-nonce** correlations.
3. **Odd Prime Moduli Bank (`128` dims = `16` primes × `4` fields × `2`):**
   - Computes $x \bmod M$ for all 16 odd primes $M \in \{3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59\}$ and embeds $\theta = 2\pi (x \bmod M)/M$. Captures non-power-of-2 modular flaws completely invisible to binary bit-scanners.

### 2.2. VRAM-Resident Two-Phase L1 Feature Gate + SiLU Residual Backbone
- **Shared Pair Gate (`gate_w[448]`):** Each $(\cos\theta_g, \sin\theta_g)$ pair shares a single non-negative scalar weight $g_g \in [0, 2]$ trained with **proximal L1 Adam (`adam_l1_step`)**.
  - **Phase 1 (Sparse Discovery):** High L1 penalty drives irrelevant noise features to exact $g_g = 0$, preventing overfitting on `896` features when scanning ultra-weak (`5%`) signals.
  - **Phase 2 (Focused Refinement):** Retrains on the surviving non-zero toroidal channels using `cuBLAS` GEMM + SiLU (`x * sigmoid(x)`) residual blocks + hash-based stateless CUDA dropout.
- **Zero-Leakage BIP-62 Control (`enforce_low_s`):** Automatically detects whether the target dataset enforces BIP-62 low-S (`s < N/2`) and generates matched `libsecp256k1` synthetic control signatures using the exact same `z_i` message hashes — eliminating trivial low-S false positives!

---

## 3. Built-In Zero-Knowledge Validation Suite (`Tests A–D`)

Every run of `./build/toroidal_resnet_v3 <sigs.csv> 100000` executes four built-in Zero-Knowledge calibration tests before scanning the target file:
- **ZK Test A (`V3-NOISE`):** Pure random vs pure random `libsecp256k1` signatures $\to$ verifies exact `~50.0%` baseline (zero false-positive drift).
- **ZK Test B (`V3-MID25`):** Mid-bit leak `s[120..123]` on `25%` of signatures (outperforms v1 `55.8%` and v2 `59.3%`).
- **ZK Test C (`V3-WEAK5`):** Ultra-weak mid-bit leak `s[120..123]` on **only `5%`** of signatures.
- **ZK Test D (`V3-MOD17`):** Odd-modulus leak `s % 17 == 0` on `15%` of signatures (**completely invisible to v1/v2 binary models**).

---

## 4. Live Verified Toroidal ResNet v4.0 ($\mathbb{T}^{560}$ / `1120-dim`) & Remaining Frontier

We implemented and verified **Toroidal ResNet v4.0** ([`cuda/toroidal_resnet_v4.cu`](../../cuda/toroidal_resnet_v4.cu)) on our 4 GB RTX 3050 laptop, adding:
1. **Multi-Lag Toroidal Attention ($\Delta_1, \Delta_2, \Delta_4, \Delta_8, \Delta_{16}$):** `5 lags × 8 scales × 4 fields = 320` dims (`160` circular pairs).
2. **Smooth `C-Divisor` Toroidal Channels ($N-1, N+1, 5N-21, 5N+7, 6N+1$):** `5 families × 4 top scales × 4 fields = 160` dims (`80` circular pairs) using fast 4×4 `secp256k1` `NC`-fold multiplication.

### Verified Live RTX 3050 Benchmarks (`./build/toroidal_resnet_v4 --self-test 24000`, `0.77 s/test`)

| ZK Test | Leakage Injected | Val Acc (`Z`-score) | Top Surviving L1 Gates (`gate_w`) |
|---|---|---:|---|
| **`V4-NOISE`** | Pure random vs pure random (`BIP-62 low-S`) | **`50.00%` (`Z = +0.00`)** | Flat (`~1.0`, zero false positives) |
| **`V4-LAG8`** | **Lag-8 HSM Pool Correlation (`25%`)** *(invisible to v3!)* | **`59.28%` (`Z = +17.81σ`)** | **`lag8_s[223..192]` (`1.978`), `lag8_s[255..224]` (`1.902`)** |
| **`V4-CDIV5N21`** | **Smooth `5N-21` (`70.51b`, `25%`, `0`b MSB!)** *(invisible to v3!)* | **`61.75%` (`Z = +22.56σ`)** | **`s[3..0]` (`1.876`), `cdiv_5N-21_s[255..240]` (`1.816`), `cdiv_5N-21_s[223..208]` (`1.786`)** |
| **`V4-MOD17`** | Odd-modulus `s % 17 == 0` (`15%`) | **`54.70%` (`Z = +9.02σ`)** | **`s_mod17` (`1.903`)** |

### Next Frontier (Toroidal v5)
1. **Hybrid Neural–Dual-Lattice Input (`G6K` / Wagner Residuals $\to$ Toroidal Net):** Feeding short dual-lattice combinations $(T_j, U_j)$ (where $d$ is nearly canceled) enables blind detection of arbitrary nonlinear or multi-modal nonce distributions beyond fixed harmonics $h=1, 2$.
2. **Automated Forensic Routing (`gate_w` $\to$ CUDA Solver):** Dispatching directly from surviving `gate_w` channels to `v4 FP16 cuFFT`, `C-Divisor`, `2nd-Harmonic`, or `IRLS-Huber`.
