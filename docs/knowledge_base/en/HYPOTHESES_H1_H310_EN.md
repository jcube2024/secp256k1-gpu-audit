# Complete Catalog of 310 Research Hypotheses (`H1–H310`) on `secp256k1` (EN)

> **Full Russian Editions:**
> - `H1–H160` (75 KB): [`../ru/HYPOTHESES_H1_H160_RU.md`](../ru/HYPOTHESES_H1_H160_RU.md) & [`../ru/CONFIRMED_HYPOTHESES_RU.md`](../ru/CONFIRMED_HYPOTHESES_RU.md)
> - `H161–H210` (19 KB): [`../ru/HYPOTHESES_H161_H210_RU.md`](../ru/HYPOTHESES_H161_H210_RU.md)
> - `H211–H260` (Bitcoin, 19 KB): [`../ru/HYPOTHESES_H211_H260_BITCOIN_RU.md`](../ru/HYPOTHESES_H211_H260_BITCOIN_RU.md)
> - `H261–H310` (General Crypto, 20 KB): [`../ru/HYPOTHESES_H261_H310_CRYPTO_RU.md`](../ru/HYPOTHESES_H261_H310_CRYPTO_RU.md)

---

## Executive Summary of All 310 Hypotheses

Every hypothesis in this catalog was formulated under our strict Zero-Knowledge verification protocol (explicit accounting of unknowns, exclusion of trivial identities, and precondition-bounded testing).

### Block A: `H1–H160` — Confirmed Golden Suite (`c_divisor_toolkit/run_all_tests.py`)
1. **Generalized `(a, b, C)` Divisors (`H1`, `H51`, `H71`, `H145`, `H146`, `H160`):**
   - **CONFIRMED (within preconditions):** Smooth divisors across `N-1`, `N+1`, `6N+1`, `5N+7`, `5N-21` (up to `145.85` bits); analytical $C^{-1} \bmod N$; $2\times$ GLV-accelerated branchless descent $[C^{-1}]P$; full 5-branch Golden Suite regression (`H160`, 100% pass).
2. **X-Only Semaev $S_3$ & BSGS/Kangaroo Acceleration (`H3`, `H6`, `H53`, `H93`, `H148`, `H152`):**
   - **CONFIRMED:** X-only Baby-Step storage (`2×` VRAM savings, `H93`), Vieta $S_3$ X-only stepping + Montgomery batch inversion (`H3`, `H6`), and `O(1)` memory $H_C$-stream target generation (`s4_solver/`).
3. **Multi-Signature Modular Leakage & Blind Detectors (`H4`, `H76`, `H141`, `H147`, `H149`, `H155`, `H156`):**
   - **CONFIRMED:** $\ge 2$ sigs with `C_{5N-21} | k_i` or $\ge 6$ with `C_{N+1} | k_i` break the 256-bit key via LLL (including BIP-62 `LOW_S` 1-pass `H141`, multiplicative key rotation `H155`, near-$N$ overflow `H156`, and blind AUC=1.00 detector `H149`).
4. **Integer 2D Gauss Reduction (`H159`):**
   - **CONFIRMED:** Exact integer 2D Gauss reduction reaches the Minkowski bound `< sqrt(2*mod)` without floating-point drift (`c_divisor_toolkit/core.py`).
5. **Single-Point & Unknown-Residue Information Barriers (`H54`, `H58`, `H92`, `H100`, `H142`):**
   - **PROVEN BARRIERS:** A single point $[k]G$ leaks zero information about $C \mid k$ (`H54`, `H100`); unknown residue $r = x \bmod C$ requires $\sqrt{W \cdot C}$ work across $C$ classes (`H58`, `H92`, `H142`), strictly worse than $\sqrt{W}$ Kangaroo.

### Block B: `H161–H210` — GLV 2D Lattices, Hybrid Bit-Length Filters & GPU BSGS
- **CONFIRMED (with preconditions):**
  - 2D GLV decomposition $k_i \equiv k_{i,1} + \lambda k_{i,2} \pmod N$ with $|k_{i,2}| < 2^{64}$ recovers 256-bit $d$ from only $m = 5$ signatures via $(2m+2)$-dim lattice (`H161`).
  - 2D GLV-BSGS using $\phi(G) = [\lambda]G$ as giant step scans $2^{45}$ pairs $(k_1, k_2)$ with a single table (`H168`).
- **BOUNDED:** All GLV / near-$C$ anomaly scans require actual generator bias; random 256-bit keys exhibit uniform $(k_1, k_2) \sim 2^{128}$.

### Block C: `H211–H260` — Bitcoin `secp256k1` Protocol & Side-Channel Hypotheses
- Covers BIP-62 `LOW_S` bias, deterministic RFC 6979 vs faulty PRNGs, cross-input nonce correlation, Taproot/Schnorr (`BIP-340`) linear nonce leaks, and modular/non-convex side channels.
- **Key GPU Validations:** Non-convex bimodal leakage (`132` sigs, `29.05 s`), noisy `LadderLeak` (`2.0%` random errors, `6.3 min`), and `C-Divisor` (`C=24`, 0-bit MSB + `1.5%` errors, `2 min 40 s`).

### Block D: `H261–H310` — Advanced HNP, Bleichenbacher FFT, Coppersmith & Robust ML
- Covers `v4 FP16 cuFFT` (`71.1×`), 5-Bucket NVMe Streaming Wagner (`500k` sigs), Sub-Noise-Floor `Top-K` GPU predicates (`Rank #193`), GPU Tensor-Core `Beam-Sieve-CVP` (`3.50` bits in `0.21 s`), `IRLS-Huber` ($w_i \in [0, 1]$, `20–35%` outliers), Zero-Mean Blind Multi-Divisor Routing ($\sum a_i = 0$), and the empirical `2.50`-bit `q`-ary plateau barrier (`BKZ-100, ns=94`).
