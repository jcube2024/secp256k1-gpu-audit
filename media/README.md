# Media Assets & Publication Figures (`media/`)

All figures are rendered at **300 DPI (`PNG`)** and vector **(`SVG`)** for papers, conference slides, and technical articles.

## Charts (`media/charts/`)

| Figure | Files | Description |
|---|---|---|
| **Fig. 1** | [`fig1_phase_map_256bit.png`](charts/fig1_phase_map_256bit.png) / [`.svg`](charts/fig1_phase_map_256bit.svg) | Complete 256-bit `secp256k1` cryptanalysis phase map on a 4 GB RTX 3050 laptop (leak bits vs signature count across Fourier, NVMe Streaming Wagner, G6K hybrids, and Beam-Sieve-CVP). |
| **Fig. 2** | [`fig2_gpu_optimization_71x.png`](charts/fig2_gpu_optimization_71x.png) / [`.svg`](charts/fig2_gpu_optimization_71x.svg) | Engineering progression from v1 FP32 (`78.9 ms/batch`) to **v4 FP16 cuFFT + `K=8` + `4 B/pair` (`1.03–1.11 ms/batch`, `71.1×` speedup)**. |
| **Fig. 3** | [`fig3_iterative_snr_3bit.png`](charts/fig3_iterative_snr_3bit.png) / [`.svg`](charts/fig3_iterative_snr_3bit.svg) | Iterative 256/256-bit key recovery at `3.00` bits MSB (`SNR: 8.99 → 1,132.7` over 12 iterations + `0.032 s` `libsecp256k1` polish). |
| **Fig. 4** | [`fig4_memory_virtualization.png`](charts/fig4_memory_virtualization.png) / [`.svg`](charts/fig4_memory_virtualization.svg) | Virtualizing **`8–16 TB`** of Fourier space into **`~450 MB` VRAM** (`35,000×` memory compression) and `< 5 GB` RAM via 5-Bucket NVMe Streaming Wagner. |

## Live Stage Demo (`media/demo/`)
- [`live_stage_demo.sh`](demo/live_stage_demo.sh) — 15-second live GPU demonstration script for conference talks.

## LaTeX Snippet
```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{media/charts/fig1_phase_map_256bit.png}
  \caption{Verified 256-bit \texttt{secp256k1} cryptanalysis phase map on a single 4~GB RTX 3050 laptop.}
  \label{fig:phase_map}
\end{figure}
```
