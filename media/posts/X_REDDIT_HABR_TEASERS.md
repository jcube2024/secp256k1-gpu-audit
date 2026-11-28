# Ready-to-Post Teasers (X / Twitter, Reddit, Habr)

## X / Twitter Thread (EN)

**Tweet 1:**
We just open-sourced `secp256k1-gpu-audit` — a Zero-Knowledge 256-bit `secp256k1` ECDSA cryptanalysis & side-channel audit suite running on a **single 4 GB RTX 3050 laptop**!

- `16 TB` virtual FP16 cuFFT in `~450 MB` VRAM (`71.1×` speedup)
- Full 256/256-bit `3.00`-bit MSB key recovery in `5m 01s`
- `3.00` bits from **500k sigs** (`256×` fewer!) via NVMe Streaming Wagner

Repo + 4-part paper series (MIT): https://github.com/jcube2024/secp256k1-gpu-audit

**Tweet 2:**
Highlights inside the suite:
- **0-bit MSB leak cracked!** Smooth `C-Divisor` (`N ≡ 1 mod 192`, `(k mod 24) ∈ {0,1}` + `1.5%` random outliers) → `dist = 0 / 2^39` in `2m 40s` (raw Fourier bias = `0.00027`, `BKZ` fails).
- **Non-convex bimodal** (`132` sigs): `BKZ` = `False`, our 2nd-Harmonic `G6K → cuFFT` solves in `29s`.
- **GPU Tensor-Core `Beam-Sieve-CVP`**: `3.50` bits in `0.21s`.
- **12 Refuted Hypotheses** honestly documented with proofs in Paper IV!

---

## Reddit (`r/cryptography` / `r/Bitcoin`) Title & Intro (EN)

**Title:** `[Open Source] secp256k1-gpu-audit: Virtualizing 16 TB FP16 cuFFT into 450 MB VRAM, Smooth C-Divisors, GPU Beam-Sieve-CVP & 12 Refuted Hypotheses (256-bit ECDSA on a 4 GB Laptop)`

**Body:** Use `media/posts/BITCOINTALK_POST_EN.bbcode` converted to Markdown (or link directly to `README.md` + `docs/papers/01..04`).
