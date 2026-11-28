# The Smooth `C-Divisor` Theorem & Generalized `(a, b, C)` Reductions on `secp256k1` (EN)

> **Russian full edition (43 KB):** [`../ru/C_DIVISOR_THEOREM_RU.md`](../ru/C_DIVISOR_THEOREM_RU.md)

---

## 1. Core Theorem (Band Structure of Modular Division)

Let $N = \text{0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141}$ be the prime order of `secp256k1`, and let $C > 1$ with $\gcd(C, N) = 1$. For any scalar $k \in [0, N)$ with residue $r = k \bmod C$:
$$k' \equiv k \cdot C^{-1} \pmod N \iff k' = \frac{k + m(r)\,N}{C} \quad (\text{exact in } \mathbb{Z}),$$
where the **band index** is $m(r) = (-r \cdot N^{-1}) \bmod C \in \{0, 1, \dots, C-1\}$.

### Key Corollaries
1. **Same-Residue Compression:** If $k_1 \equiv k_2 \pmod C$, then $k'_2 - k'_1 = (k_2 - k_1)/C$ in exact integers — compressing any interval of width $W$ to $W/C$.
2. **Contiguous-Arc Property ($N \equiv 1 \pmod{192}$):** For every $C \mid 192$ ($2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 192$), $N^{-1} \equiv 1 \pmod C$, so $m(r) = (C - r) \bmod C$ and $C^{-1} \bmod N = ((C - 1)N + 1)/C$. Consecutive residues $\{0, 1, \dots, t-1\}$ map onto **one contiguous arc** $[-(t-1)N/C, N/C)$ on the circle.
3. **Analytical Inverse for Generalized $(a, b, C)$ Families:** Whenever $C \mid (aN + b)$ with $\gcd(b, C) = 1$, $C^{-1} \bmod N$ is computed analytically without Euclid's algorithm, and curve-side descent $[C^{-1}]P$ is accelerated $2\times$ via the `secp256k1` GLV endomorphism $\phi(x, y) = (\beta x, y)$.

---

## 2. Smooth `(a, b, C)` Families on `secp256k1`

| Family | Smooth Bits ($p \le 10^5$) | Key Factors | Extended Smooth Bound |
|---|---:|---|---:|
| $N - 1$ | `24.11` bits | $2^6 \cdot 3 \cdot 149 \cdot 631$ | `24.11` bits |
| $N + 1$ | `26.56` bits | $2 \cdot 13 \cdot 83 \cdot 45751$ | `26.56` bits |
| $6N + 1$ | `37.05` bits | $29 \cdot 193 \cdot 281 \cdot 90197$ | `37.05` bits |
| $5N + 7$ | `56.21` bits | $2^2 \cdot 3 \cdot 11^2 \cdot 1151 \cdot 1993 \cdot 2473 \cdot 10151$ | `56.21` bits |
| $5N - 21$ | `70.51` bits | $2^4 \cdot 13 \cdot 19 \cdot 109 \cdot 181 \cdot 271 \cdot 1741 \cdot 2579 \cdots$ | `145.85` bits |

---

## 3. Applications & Strict Boundaries

- **Multi-Signature Modular Nonce Leakage (`C-HNP`):** If $\ge 2$ signatures share $C_{5N-21} \mid k_i$ (or $\ge 6$ share $C_{N+1} \mid k_i$), LLL recovers the 256-bit key instantaneously (even with an *unknown* common residue $k_i \equiv r_0 \pmod C$, via pairwise differences).
- **Noisy Non-Power-of-2 Modular Leakage (`C-Divisor + v4 FP16 cuFFT`):** Verified on 256-bit `secp256k1` with **0 bits MSB leak**, `(k mod 24) ∈ {0, 1}` + `1.5%` random outliers $\to$ `dist = 0 / 2^39`, `SNR = 7.88` in **`2 min 40 s`** (`cuda/cdivisor_v4_fp16_cufft.cu`).
- **Strict Boundary (No Free Lunch Without Residue Knowledge):** Without knowing $k \bmod C$, dividing a single point $[k]G$ does not reveal $m(r)$, and blind multiplication of MSB signatures by $C^{-1}$ cancels to exact zero Fourier bias ($\sum e^{2\pi i m/C} = 0$).
