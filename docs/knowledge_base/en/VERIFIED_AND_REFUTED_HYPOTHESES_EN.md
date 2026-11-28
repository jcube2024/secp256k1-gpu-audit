# Verified Mathematical Facts, GPU Tools & Explicitly Refuted Hypotheses (EN)

> **Russian full edition:** [`../ru/VERIFIED_AND_REFUTED_HYPOTHESES_RU.md`](../ru/VERIFIED_AND_REFUTED_HYPOTHESES_RU.md)

---

## 1. Strictly Proven Mathematical Facts

1. **Smooth Scalar Division Band Structure:**
   $$k' \equiv k \cdot C^{-1} \pmod N \iff k' = \frac{k + m(r)\,N}{C}, \qquad m(r) = (-r \cdot N^{-1}) \bmod C.$$
2. **Same-Residue Distance Compression:** If $k_1 \equiv k_2 \pmod C$, then $k'_2 - k'_1 = (k_2 - k_1)/C$ in $\mathbb{Z}$.
3. **The `192` Property of `secp256k1`:** $N \equiv 1 \pmod{192} \implies m(r) = (C - r) \bmod C$ for all $C \mid 192$.
4. **Full Point-Coordinate Entropy:** Dividing $Q' = [C^{-1}]Q$ yields coordinates $(x', y')$ with full entropy (`~8 bits/byte`), `50%` avalanche effect, and zero autocorrelation — $m(r)$ cannot be inferred from $Q'$ alone.
5. **Exact `L = 8` Wagner Bit-Compression Law:** $\Delta_{\text{bits}} = 2\log_2 m + 6\log_2 N$ (verified across `128M`, `1.83M`, and `500k` runs).

---

## 2. Verified Working GPU & Audit Tools

- **14 CUDA Engines (`cuda/`):** `v4 FP16 cuFFT` (`71.1×`), 5-Bucket NVMe Streaming Wagner (`500k` sigs), `LadderLeak 2%`, `C-Divisor (C=24) + v4 cuFFT`, GPU Tensor-Core `Beam-Sieve-CVP`, `Top-K` GPU Predicate, `30×` GPU CUB Wagner, `GPU Huber-Sieve`, `Toroidal ResNet v3.1`, and `0.83 s` 44-bit GPU BSGS.
- **Unified `(r, s, z)` Audit CLI (`audit_cli.py`):** CSV/TXT/JSONL loader, duplicate-`r` detector, Smooth `C-Divisor` catalog, Zero-Mean Blind Router, GSO-Profile Feasibility Controller, and `IRLS-Huber` ($w_i \in [0, 1]$).
- **Curve & Divisor Toolkits:** `s4_solver/` ($S_3, S_4$ X-only Vieta + $O(W^{1/3})$ interval solver) and `c_divisor_toolkit/` (Golden Suite `H1–H160`).

---

## 3. Explicitly Refuted Hypotheses & Dead Ends (Do Not Repeat!)

1. **Extracting low 44 bits of $x$ via BSGS without high bits — REFUTED.** $N$ is prime; no homomorphism maps $E(\mathbb{F}_p) \to \mathbb{Z}/2^{44}\mathbb{Z}$.
2. **ARX carry / zero-pocket constraints on $x + b/a$ — REFUTED.** $x + b/a \equiv k \cdot a^{-1} \pmod N$ is bound to an unknown 256-bit nonce $k$.
3. **Curve identity $[a^{-1}]P(k) = Q + [b/a]G$ narrows search — REFUTED.** Trivial ECDSA verification identity; removes 0 unknowns.
4. **Halving branch pruning ($Q/2$ vs $(Q-G)/2$) & ZK sub-interval splitting — REFUTED.** All $2^m$ branches satisfy the same signature identity; splitting into $K$ sub-intervals costs $K\sqrt{W/K} = \sqrt{K \cdot W}$.
5. **Passive Twist attacks on `secp256k1` — INAPPLICABLE.** $\gcd(N, N') = 1$; requires an active invalid-curve oracle.
6. **Blind `C-Divisor` signature inflation — REFUTED.** Sum of $C$-th roots of unity equals exact zero; $C$-th harmonic reduces to $C \cdot C^{-1} \equiv 1$.
7. **`G6K → cuFFT` at `2.00–3.00` bits MSB — BOUNDED.** Below sieve-correlation noise floor (`7.69–15.6`) at `3.00` bits; impossible by pigeonhole at `2.00` bits.
8. **Multi-harmonic combining for standard MSB, asymmetric `w = 384` Wagner, reverse `Wagner → Primal Lattice` — REFUTED.**
9. **Prime-field Semaev $S_m$ ($m \ge 3$) index calculus — BOUNDED.** Worse than $O(\sqrt{p})$ Kangaroo over prime $\mathbb{F}_p$.
10. **1-tour `BKZ-100, ns=94` on `2.50` bits — EMPIRICALLY BOUNDED.** Real `q`-ary head plateau yields `ratio = 1.3315` (`N_ball = 4.88 × 10^{11}`); requires `BKZ-115+` (`ns = 108–116`, DGX Spark class memory).
