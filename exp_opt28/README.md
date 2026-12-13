# exp_opt28 — Focused WELQ 1.0 real-weight optimisation

Exact WELQ 1.0 framework preserved: four 4-D sub-lattices × 256 centroids =
4,096 floats = 16 KB table; 4×8 = 32 bits per 16 weights = 2.00 bpw
(2.0078 including fp16 scales). Wave prefix-XOR state passing retained.

Three optimised fields over 30 generations:
1. local Lloyd least-squares centroid warping on real regularised rows after each generation;
2. cross-lane error diffusion (simulated `v_wave_readlane_b32`): lane N subtracts a scaled reconstruction from lane N-1 (alpha 0.05–0.30), invertible from stored indices;
3. linear feedback sweep fb 1.00 → 1.50.

## Result

| layer | H-SQNR | KL-proxy | prior WELQ 1.0 | E8P | QTIP |
|---|---:|---:|---:|---:|---:|
| L0 | **28.758 dB** | 0.001334 | 28.378 | 28.190 | 30.564 |
| L10 | **33.219 dB** | 0.000482 | 32.439 | 32.393 | 34.817 |

Best config: fb=1.4483, alpha=0.2167, best L0 proxy 9.925 dB (gen 26).
Progression: proxy 9.808 (gen 0, fb=1.0) → 9.925 (gen 26, fb≈1.45) — the
stability peak is near the top of the allowed feedback range; Lloyd centroid
warping contributes the rest. Still below QTIP by ~1.8–1.6 dB. No conversion, no CUDA.
