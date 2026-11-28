# Paper I: Smooth `C-Divisor` Band Structure on `secp256k1`, X-Only Semaev $S_3$ Acceleration, and Breaking Invisible Modular Nonce Leakage via `v4 FP16 cuFFT`

**Series:** *GPU & Algebraic Cryptanalysis of 256-bit `secp256k1` ECDSA on Consumer Hardware (Part 1 of 4)*

---

## Abstract

We formalize the **Band Structure** induced by modular division $k' \equiv k \cdot C^{-1} \pmod N$ on the `secp256k1` scalar group $\mathbb{Z}_N$, cataloging smooth divisors $C \mid (aN + b)$ across five canonical families ($N - 1$, $N + 1$, $5N - 21$, $5N + 7$, $6N + 1$). We prove the **Contiguous-Arc Theorem** for $C \mid 192$ ($N \equiv 1 \pmod{192}$), showing that consecutive modular residues $r \in \{0, 1, \dots, t-1\}$ map onto a single contiguous arc on $\mathbb{R}/\mathbb{Z}$. Combining this transform with our `v4 FP16 cuFFT` engine, we demonstrate the first Zero-Knowledge 256-bit `secp256k1` recovery under **zero MSB leakage** (`(k mod 24) ∈ {0, 1}` + `1.50%` random 256-bit outliers) in **`2 min 40 s`** (`dist = 0 / 2^39`, `SNR = 7.88`), where both raw Fourier (`bias = 0.00027`) and primal lattices (`BKZ/G6K`) fail completely. Conversely, we prove the **Zero-Bias Cancellation Theorem**, establishing that blind `C-Divisor` multiplication cannot inflate standard MSB signatures without residue knowledge.

---

## 1. Definitions & Exact Theorems

Let $N = \text{0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141}$ be the prime order of `secp256k1`, and let $C > 1$ be an integer coprime to $N$.

### Theorem 1 (Piecewise-Linear Band Structure)
For any scalar $k \in [0, N)$ with remainder $r = k \bmod C \in \{0, \dots, C-1\}$, the modular quotient $k' = (k \cdot C^{-1}) \bmod N$ satisfies the exact integer identity:
$$k' = \frac{k + m(r)\,N}{C}, \qquad m(r) = \big(-r \cdot N^{-1}\big) \bmod C \in \{0, \dots, C-1\}.$$
**Proof.** Since $C \mid (k + m(r)N)$ iff $r + m(r)N \equiv 0 \pmod C$, we have $m(r) \equiv -r N^{-1} \pmod C$. Because $0 \le k < N$ and $0 \le m(r) \le C-1$, the quotient $(k + m(r)N)/C$ lies strictly in $[0, N)$ and satisfies $C \cdot k' \equiv k \pmod N$. By uniqueness of modular residues in $[0, N)$, $k' = (k + m(r)N)/C$. $\blacksquare$

### Corollary 1.1 (Same-Residue Interval Compression)
If $k_1 \equiv k_2 \pmod C$, then $m(r_1) = m(r_2)$ and in exact integers $k'_2 - k'_1 = (k_2 - k_1)/C$. Hence, knowing $r = k \bmod C$ compresses any interval of width $W$ to $W/C$.

### Theorem 2 (Contiguous-Arc Property for $C \mid 192$)
For `secp256k1`, $N \equiv 1 \pmod{192}$. Therefore, for every divisor $C \mid 192$ ($C \in \{2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 192\}$):
1. $N^{-1} \equiv 1 \pmod C$, hence $m(r) = (C - r) \bmod C$ and $C^{-1} \bmod N = \frac{(C - 1)N + 1}{C}$ (analytical, no Extended Euclidean Algorithm needed).
2. Any $t$ consecutive residues $r \in \{0, 1, \dots, t-1\}$ map under $k \mapsto k \cdot C^{-1} \bmod N$ into **one contiguous arc** $[-(t-1)N/C,\; +N/C)$ of total width $t N / C$ on $\mathbb{R}/N\mathbb{Z}$.

**Proof.** $m(0) = 0 \implies [0, N/C)$; $m(1) = C - 1 \implies [(C-1)N/C, N) \equiv [-N/C, 0)$; by induction $m(j) = C - j \implies [-j N/C, -(j-1)N/C)$. Their union is the single contiguous arc $[-(t-1)N/C, N/C)$. $\blacksquare$

### Theorem 3 (Generalized $aN + b$ Smooth Families on `secp256k1`)
Beyond $N - 1$, linear combinations $aN + b$ admit large smooth factors $C$ (verified via `python/cdivisor_catalog.py` for primes $p \le 10^5$):

| Family | Smooth Bits ($p \le 10^5$) | Small Prime Factors | Max Smooth Reported (`VERIFIED_HYPOTHESES.md`) |
|---|---:|---|---:|
| $N - 1$ | `24.11` bits | $2^6 \cdot 3 \cdot 149 \cdot 631$ | `24.11` bits |
| $N + 1$ | `26.56` bits | $2 \cdot 13 \cdot 83 \cdot 45751$ | `26.56` bits |
| $6N + 1$ | `37.05` bits | $29 \cdot 193 \cdot 281 \cdot 90197$ | `37.05` bits |
| $5N + 7$ | `56.21` bits | $2^2 \cdot 3 \cdot 11^2 \cdot 1151 \cdot 1993 \cdot 2473 \cdot 10151$ | `56.21` bits |
| $5N - 21$ | `70.51` bits | $2^4 \cdot 13 \cdot 19 \cdot 109 \cdot 181 \cdot 271 \cdot 1741 \cdot 2579 \cdots$ | `145.85` bits (with larger smooth bound) |

---

## 2. Theorem 4 (Zero-Bias Cancellation Against Blind Signature Inflation)

**Theorem 4.** Let $k \sim \text{Uniform}[0, B)$ with $B = \lfloor N / 2^\ell \rfloor \gg C$ and unknown residue $r = k \bmod C$. Then the transformed scalar $k' = k C^{-1} \bmod N$ has **exact zero** first-harmonic Fourier bias:
$$\mathbb{E}\!\left[e^{2\pi i k'/N}\right] = \left(\frac{1}{C} \sum_{m=0}^{C-1} e^{2\pi i m/C}\right) \cdot \text{sinc}\!\left(\frac{1}{C \cdot 2^\ell}\right) + O\!\left(\frac{C}{B}\right) = \mathbf{0}.$$
Moreover, evaluating the $C$-th harmonic yields $e^{2\pi i \cdot C k'/N} = e^{2\pi i k / N}$ (an algebraic identity). The same exact cancellation holds for pairwise differences $(k_i - k_j) C^{-1} \bmod N$.

**Implication:** `C-Divisor` **cannot** inflate standard MSB signatures when $k \bmod C$ is unknown; its true power lies in **converting modular/periodic nonce leakage** (where raw MSB bias is 0) into a sharp Fourier peak.

---

## 3. Verified 256-Bit Zero-Knowledge Benchmark: `C-Divisor (C=24) + v4 FP16 cuFFT`

- **Source:** [`cuda/cdivisor_v4_fp16_cufft.cu`](../../cuda/cdivisor_v4_fp16_cufft.cu)
- **Threat Model:** Full 256-bit `secp256k1`, **0 bits MSB leakage** ($k_i$ uniform on $[0, N)$), `98.5%` satisfy $(k_i \bmod 24) \in \{0, 1\}$, plus **`1.50%` (`1,920,579`) completely random undetectable 256-bit outliers**.
- **Public Zero-Knowledge Transform:** $(t'_i, u'_i) = (t_i \cdot 24^{-1} \bmod N,\; u_i \cdot 24^{-1} \bmod N)$.
- **Empirical Results (RTX 3050 Laptop, 4 GB VRAM):**
  - Raw 1-signature MSB bias (without `C-Divisor`): **`0.00027`** (completely blind).
  - Post-`C-Divisor` 1-signature bias: **`0.97379`** (theoretical: $0.985 \cdot \text{sinc}(1/12) = 0.97379$).
  - `L = 8` Bit-Shrinking Wagner (`128M` $\to$ `43.78M` pairs): **`86.8 s`**.
  - `v4 8 TB FP16 cuFFT` (`B = 39`, `1.03 ms/batch`, `~450 MB` VRAM): **`67.66 s`** (ZK early-stop at batch `65,536 / 131,072`).
  - **Key Recovery:** **`dist = 0 / 2^39`, `FINAL SNR = 7.88`, `SOLVED!` in `2 min 40 s` total.**

---

## 4. Curve-Side Synergy: Semaev $S_3$ X-Only Finishing

Once scalar-side Fourier/Lattice engines recover the upper $256 - w$ bits of $d$ ($w \in [26, 44]$), the remaining window $Q' = Q - [d_{\text{known}}]G = [\delta]G$ is solved on $E(\mathbb{F}_p)$ using X-only Vieta recursion from the third Semaev summation polynomial $S_3(x_1, x_2, x_3) = 0$ with Montgomery batch inversion (`2×` VRAM reduction, no $Y$-coordinate computation).
