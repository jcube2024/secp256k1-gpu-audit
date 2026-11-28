# Elliptic Curve Cryptography Handbook: Index Calculus Algorithms & Curve Architecture for Proof Systems (EN)

> **Russian full edition (64 KB):** [`../ru/ECC_HANDBOOK_RU.md`](../ru/ECC_HANDBOOK_RU.md)

---

## Part 1. Index Calculus in ECDLP & Summation Polynomials

### 1.1. Mathematical Basis of Semaev Summation Polynomials
Let $E: y^2 = x^3 + ax + b$ be an elliptic curve in short Weierstrass form over $\mathbb{F}_q$ (for `secp256k1`, $a = 0, b = 7, q = p = 2^{256} - 2^{32} - 977$). The $m$-th **Semaev summation polynomial** $S_m(X_1, \dots, X_m) \in \mathbb{F}_q[X_1, \dots, X_m]$ is the unique symmetric polynomial such that:
$$S_m(x_1, \dots, x_m) = 0 \iff \exists\, y_1, \dots, y_m \in \overline{\mathbb{F}}_q \text{ with } (x_i, y_i) \in E \text{ and } \sum_{i=1}^m (x_i, y_i) = \mathcal{O}.$$
- **Degree:** $\deg_{X_i} S_m = 2^{m-2}$ for each variable $X_i$.
- **Base case ($m = 3$, `secp256k1` $a = 0, b = 7$):**
  $$S_3(x_1, x_2, x_3) = (x_1 - x_2)^2 x_3^2 - 2\big((x_1 + x_2)(x_1 x_2) + 2b\big) x_3 + (x_1 x_2)^2 - 4b(x_1 + x_2) = 0.$$
  Because $S_3$ is quadratic in $x_3$, **Vieta's formulas** give $x(P_1 + P_2) + x(P_1 - P_2)$ purely from $x_1, x_2$ without ever computing $Y$-coordinates! This powers our X-only GPU/CPU stepping in [`s4_solver/`](../../../s4_solver/README.md) and [`c_divisor_toolkit/batch_s3_cuda_engine.cu`](../../../c_divisor_toolkit/batch_s3_cuda_engine.cu).

### 1.2. McGuire–Mueller Index Calculus & Recursive Resultants
1. **Factor Base $\mathcal{F}$:** Choose a subset of points whose $x$-coordinates lie in a low-degree vector subspace $V \subset \mathbb{F}_{p^n}$ (or bounded interval in $\mathbb{F}_p$).
2. **Relation Search via $S_m$:** For random $R = \alpha G + \beta Q$, solve $S_{m+1}(x_1, \dots, x_m, x(R)) = 0$ with $x_i \in V$ via Weil descent and Gröbner basis algorithms (F4/F5).
3. **Recursive Construction:** $S_{m+1}$ is computed via resultants $\text{Res}_Z(S_k(X_1, \dots, X_{k-1}, Z), S_{m+2-k}(Z, X_k, \dots, X_{m+1}))$, or via the 6-matrix method for $S_4$.
4. **Prime-Field Boundary ($\mathbb{F}_p$, `secp256k1`):** Over a prime field ($n = 1$), Weil descent does not reduce the degree, so $S_m$ ($m \ge 3$) index calculus has complexity worse than $O(\sqrt{p})$ Pollard Kangaroo. The practical role of $S_3$ on `secp256k1` is **X-only arithmetic acceleration** and **$O(W^{1/3})$ interval memory compression** (`s4_interval_solver.py`).

---

## Part 2. Pairing-Friendly Elliptic Curves for zk-SNARKs

### 2.1. Pairings & 5 Criteria for SNARK-Friendliness
1. **Tate & Ate Pairings:** Bilinear non-degenerate maps $e: \mathbb{G}_1 \times \mathbb{G}_2 \to \mathbb{G}_T \subset \mathbb{F}_{p^k}^\times$ enabling constant-size proofs (Groth16, PLONK, KZG commitments).
2. **5 Core Criteria:**
   - Small embedding degree $k$ (typically $k = 12$ for BN254 / BLS12-381, $k = 24$ for BLS24) balancing $\mathbb{F}_{p^k}$ arithmetic and NFS security.
   - High 2-adicity in the scalar field $r - 1$ ($2^L \mid (r - 1)$) for fast Radix-2 NTT/FFT over $\mathbb{F}_r$.
   - Prime $p \equiv 3 \pmod 4$ so quadratic extension $\mathbb{F}_{p^2} = \mathbb{F}_p[u]/(u^2 + 1)$ has minimal multiplication cost.
   - Efficient sextic/quartic twist for compressing $\mathbb{G}_2 \subset E'(\mathbb{F}_{p^{k/d}})$.
   - Resistance against Tower Number Field Sieve (TNFS / exTNFS) attacks on $\mathbb{F}_{p^k}^\times$.

### 2.2. Curve Families & Recursive Proof Cycles
- **BN254 (`k=12`):** Fast pairing, ~100-bit post-TNFS security (widely used in Ethereum precompiles).
- **BLS12-381 (`k=12`):** ~128-bit security, $2^{32} \mid (r-1)$, standard for modern zk-SNARKs & BLS signatures.
- **Pasta Curves (Pallas / Vesta):** Cycle of non-pairing curves ($|E_1(\mathbb{F}_p)| = q, |E_2(\mathbb{F}_q)| = p$) enabling Halo2 / Nova recursive proofs without trusted setup.
- **Hensel Root Lifting:** Used in curve construction and modular root lifting for structured factorizations.
