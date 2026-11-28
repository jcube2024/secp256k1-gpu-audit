# Paper III: Hybrid Lattice–Fourier Cryptanalysis, GPU Tensor-Core `Beam-Sieve-CVP`, and Robust Zero-Knowledge Auditing (`IRLS-Huber`, Blind Routing, GSO Control)

**Series:** *GPU & Algebraic Cryptanalysis of 256-bit `secp256k1` ECDSA on Consumer Hardware (Part 3 of 4)*

---

## Abstract

When only `100–200` ECDSA signatures are available, pure Wagner–Fourier attacks cannot operate, while classical primal lattices (`BKZ`/`G6K`) fail completely under non-convex leakage or high outlier rates (`20–40%`). We present four hybrid and robust-optimization architectures verified on full 256-bit `secp256k1` on a single 4 GB RTX 3050 laptop: (1) **`G6K Dual-Sieve → 4 TB CSR cuFFT`** (solving `4.00` bits, `3.50` bits + Stage-2 predicate, and **non-convex bimodal leakage** in **`29.05 s`** from only `132` signatures); (2) **GPU Tensor-Core `Beam-Sieve-CVP`** (`cuBLAS` TF32 GEMM + GPU Babai-lift + 256-bit held-out ZK predicate, recovering `3.50` bits in **`0.21 s`**); (3) **Empirical Characterization of the `2.50`-Bit `q`-ary Head Plateau** (`BKZ-100, ns=94`); and (4) **Zero-Knowledge Robust ML/Optimization Audit Tools** (`GPU Huber-Sieve`, `IRLS-Huber` $w_i \in [0, 1]$, Zero-Mean Blind Router, and `GSO-Profile` Feasibility Controller).

---

## 1. `G6K Dual-Sieve → 4 TB CSR cuFFT` & Non-Convex Bimodal Recovery

### Proposition 1 (Sieve-Correlation Noise Floor)
Vectors harvested from a single `G6K` dual sieve are algebraically correlated (built from sums/differences of a shared basis). Consequently, the empirical FFT noise floor rises from the i.i.d. Rayleigh level (`~5.1`) to **`13.8–15.6`**. Running two independent sieves on randomized signature subsets cuts the correlation floor in half to **`7.69`**.

### Proposition 2 (Non-Convex Bimodal Recovery via 2nd Harmonic)
Let nonces lie in the non-convex union of two antipodal intervals $k_i \in [0, N/32) \cup [N/2, N/2 + N/32)$.
- **Primal Lattice Failure:** The convex hull of $k_i$ exceeds $N/2$, so standard `L2` Kannan/BDD lattices (`BKZ-32`) fail (`SOLVED = False`).
- **2nd-Harmonic Collapse:** Doubling the phase ($h = 2$) maps $N/2 \mapsto N \equiv 0 \pmod N$, collapsing both intervals into a single coherent peak $[0, N/16)$ with bias $\text{sinc}(1/16) = 0.9936$.

### Verified 256-Bit `G6K → cuFFT` Records (`132` Signatures Only!)

| Benchmark | Source | Signatures | GPU Time | Verified Output |
|---|---|---:|---:|---|
| **`4.00`b MSB** | [`python/g6k_dual_sieve_export.py`](../../python/g6k_dual_sieve_export.py) | `132` (`121,212×` fewer than `16M`) | `92.81 s` (`B=38`) | **`SNR = 177.16`, `dist = 0 / 2^38`, SOLVED!** |
| **`3.50`b MSB + Stage-2 Predicate** | `g6k_hybrid_predicate_solver.cu` | `132` (`13,853×` fewer than `1.83M`) | `104.76 s` + `2.87 s` pred | **`SNR1 = 40.95`, `Pred SNR = 9.30`, `dist = 0 / 2^38`, SOLVED!** |
| **Non-Convex Bimodal (Killer Demo)** | [`python/g6k_nonconvex_bimodal.py`](../../python/g6k_nonconvex_bimodal.py) | `132` (`BKZ-32` = `False`) | **`29.05 s`** (`B=38`) | **`SNR = 172.90`, `dist = 0 / 2^38`, SOLVED!** |

---

## 2. GPU Tensor-Core `Beam-Sieve-CVP` (Albrecht–Heninger on RTX 3050)

In [`cuda/sieve_cvp_gpu.cu`](../../cuda/sieve_cvp_gpu.cu) + [`python/sieve_cvp_export.py`](../../python/sieve_cvp_export.py), we eliminate the Kannan target row (`dim = m + 1`, isotropic scaling $W_d/S \approx 2^{-\ell}$) so **100%** of candidates carry valid key coordinate $c = 1$:
1. Reduce the pure HNP lattice $\mathcal{L}$ (`BKZ`) and sieve the tail $[\kappa, D)$ on GPU (`G6K-GPU-Tensor`).
2. Run multi-round **Beam-CVP** via `cuBLAS` TF32 Tensor-Core GEMM (`R @ U^T`) to explore hundreds of millions of `(residual, sieve_vec)` pairs per second.
3. For every distinct candidate `x_tail`, execute **exact FP64 GPU Babai-lifting** through $[0, \kappa)$ and test a **256-bit held-out ECDSA predicate** ($p_{\text{false}} < 2^{-50}$).

- **Verified `3.50`-bit ZK Result (`m = 85`, `BKZ-60`, `ns = 68`):** Babai alone failed (`||r_0|| = 1.5969·GH`); `Beam-Sieve-CVP` recovered the **100% exact 256-bit key in `0.21 s`** (`1,701` Babai-lifts, `best = 1.0787·GH`).
- **Empirical `2.50`-bit Barrier (`m = 135`, `BKZ-100`, `jump = 2`, `ns = 94`, `21.2 min`, `897 MiB` VRAM, `2.38M` saturated tail vectors at `15.2 TFLOPS`):** While idealized GSA predicted `||pi_tail(e)|| / GH_tail = 1.15` (`N_ball = 4.8e5`), the **real `q`-ary head plateau** shifted the tail down by `0.22` bits to **`ratio = 1.3315` (`N_ball = 4.88 × 10^{11}`)** — empirically proving why `2.50` bits requires multi-tour `BKZ-115+` (`ns = 108–116`, `25–60 GB` memory).

---

## 3. Robust Optimization & Zero-Knowledge ML Audit Modules

1. **`GPU Huber-Sieve` ($L_1$) ([`cuda/huber_sieve_gpu.cu`](../../cuda/huber_sieve_gpu.cu)):** Replaces `L2` norms with Huber/$L_1$ loss + ZK inlier-count predicate; solves **`20–40%` random outliers** in **`0.29–0.83 s`** (`dim = 34`, `4b + 25%`) where `L2 BKZ-20` fails.
2. **`IRLS-Huber` Signature Reweighting ($w_i \in [0, 1]$) ([`python/irls_huber.py`](../../python/irls_huber.py)):** Iteratively updates $w_i = \delta / \max(\delta, |r_i|)$ across noisy 256-bit signatures (`m = 60`, `20%`, `30%`, `35%` random outliers). Standard `L2-BKZ24` fails **`0/3`**; `IRLS-Huber` achieves **`3/3` exact 256-bit recovery (`0.90–4.24 s`)** and suppresses **100% of outliers** (`w_i < 0.05`).
3. **Zero-Mean Blind Leakage Router ([`python/blind_router.py`](../../python/blind_router.py)):** Enforces $\sum a_i = 0$ in decorrelated dual-lattice probes (`BKZ-16`), canceling any unknown mean or unknown modular residue $r_0 \bmod C$. From public `(r, s, z)` alone (`~7.5 s`), separates `CLEAN` (`SNR = 3.35`), `MSB` (`h1 = 19.66`), `BIMODAL` (`h2 = 18.39`), and `Smooth C-Divisor` (`C64 = 16.55`).
4. **GSO-Profile Feasibility Controller ([`python/gso_controller.py`](../../python/gso_controller.py)):** Measures the real `q`-ary plateau after fast `BKZ-40` (`7–23 s`) and predicts solvability and optimal `(ns, kappa, thresh, VRAM)` — accurately flagging `2.50` bits (`q-plateau = 32/136`, `N_ball = 9.5e10`) as infeasible on 4 GB VRAM while identifying **`3.00` bits from `105` signatures (`opt ns = 98`, `ratio = 0.902`, `2.56 GB` VRAM)** as solvable.
