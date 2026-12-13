# exp65 — Overlapping-Voronoi direct lookup + scalar q_all + S_sim

## Step 0 profiler (exp64, 1 pass, ms)

| module | c_star | lookup | delta_J | G_tile | flush | total |
|---|---:|---:|---:|---:|---:|---:|
| L1 gate | 159 | **1665** | 1523 | 83 | 35 | 3465 |
| L1 down | 123 | **1712** | 1588 | 115 | 108 | 3646 |

Lookup still dominates. Note exp64 Stage1 sec (12-19s) was BCD-only
(P=3, permute/inv/G-init excluded from the phase timers above).

## Voronoi index sanity

Exact-NN containment in the single nearest centroid's 32 neighbors:
Nc=2048: 38.4%, Nc=4096: 51.4% (target >=95% — missed by a wide margin).
Direct Top-1 lookup therefore loses the true neighbor ~half the time;
delta_J re-ranking over the 32 neighbors only partially compensates.

## Mini-ablation (L1 q / L1 down, H_eval SQNR, sec)

| config | L1 q | L1 down |
|---|---:|---:|
| Nc4096 S1 P3 | 27.152 / 2.6s | 20.140 / 11.2s |
| Nc4096 S4 P3 | 26.285 / 2.5s | 20.108 / 11.0s |
| Nc2048 S1 P3 | 26.924 / 2.4s | 19.739 / 9.9s |
| Nc2048 S4 P2 (selected: fastest) | 25.620 / 1.7s | 19.412 / 7.7s |
| exp63 brute reference | 27.535 | 20.673 |

No config within 0.15 dB of exp63 on both modules; S_sim=4 also degrades
accuracy (Jacobi within sim-batch). Selected fastest (Nc2048,S4,P2).

## Stage 1 (selected config, 9 modules)

| module | iter0 eval | BCD eval | RMS | maxDelta | BCD sec |
|---|---:|---:|---:|---:|---:|
| L0 q | 20.973 | 23.382 | 40.6% | 0.309 | 1.0 |
| L1 q | 21.813 | 25.620 | 35.8% | 0.244 | 1.0 |
| L1 k | 22.218 | 26.098 | 35.3% | 0.222 | 0.4 |
| L1 gate | 40.916 | 34.576 | 45.2% | 8.658 | 2.8 |
| L2 gate | 40.575 | 36.668 | 39.7% | 8.136 | 2.8 |
| L3 gate | 36.938 | 37.917 | 24.7% | 0.875 | 2.8 |
| L1 down | 13.912 | 19.412 | 33.5% | 0.428 | 3.9 |
| L2 down | 12.921 | 18.617 | 34.4% | 0.297 | 3.8 |
| L3 down | 12.013 | 16.003 | 32.9% | 0.160 | 4.1 |

## Gate verdict: FAILED — Stage 2 not run

- L1 q >=27.30 dB: **fail** (25.62); L1 k >=27.60 dB: **fail** (26.10).
  (Accuracy-best Nc4096/S1/P3 ablation: 27.152 still below 27.30.)
- RMS <=33.5%: **fail** on L0/L1 q, L1 k, L1/L2 gate (35-45%).
- No regression >0.25 dB vs exp63: **fail** (L1/L2 gate -9.1/-7.4 dB,
  maxDelta up to 8.7).
- Runtime <5 s: **pass** everywhere (0.4-4.1 s) — the speed goal is met,
  but at 51% recall the Voronoi shortcut trades away too much accuracy.
No CUDA/ROCm kernels written.

Artifacts: `scripts/fastbcd65.py`, `scripts/diag65.py`,
`results/diag65.json`.
