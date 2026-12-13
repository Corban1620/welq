# exp63 — IVF-accelerated GH-BCD + full-rank H_cal ablation (Stage 1)

IVF: 256 clusters (Lmax 491), exact 32-NN graph, Top-4 recall 81.8% on
regularised test vectors -> Top-6 used. Sanity vs exp62 brute force
(L1 q, gamma=0.20, 1-seq H_cal): IVF 21.706 dB eval vs brute 21.806 dB
(-0.10 dB, just outside +-0.08 target), runtime 16.2s vs 18.2s (-11%):
candidate search was not the bottleneck; G-update matmuls and gather are.

## Condition B (128-window H_cal, full-token grams; eig min ~0, max 37.6)

H_eval SQNR / RMS / maxDelta / cancellation, iter0 (exp55 recipe on broad H)
-> gamma=0.20 BCD (P=3), with per-module runtime:

| module | iter0 eval | gamma0.20 eval | RMS | maxDelta | canc | sec |
|---|---:|---:|---:|---:|---:|---:|
| L0 q | 20.973 | 25.556 | 32.3% | 0.175 | 0.764 | 16.2 |
| L1 q | 21.813 | **27.535** | 30.8% | 0.183 | 0.821 | 16.2 |
| L1 k | 22.218 | **27.837** | 30.9% | 0.097 | 0.838 | 4.2 |
| L1 gate | 40.916 | 43.669 | 21.2% | 0.151 | 0.987 | 48.0 |
| L2 gate | 40.575 | 44.046 | 20.8% | 0.575 | 0.988 | 48.2 |
| L3 gate | 36.938 | 39.109 | 22.8% | 0.173 | 0.977 | 48.1 |
| L1 down | 13.912 | 20.673 | 31.0% | 0.412 | 0.406 | 57.1 |
| L2 down | 12.921 | 19.928 | 31.8% | 0.331 | 0.480 | 57.0 |
| L3 down | 12.013 | 16.992 | 30.9% | 0.120 | 0.397 | 57.1 |

Broad-H iter0 alone beats 1-seq exp55 on H_eval by +1.96 dB (L1 q) /
+2.14 dB (L1 k). BCD gamma=0.20 adds a further +5.72/+5.62 dB.
RMS-guarded picks (smallest gamma with RMS<=33.5%): q/k/down -> gamma0.20,
gates -> gamma0.01-0.05 (RMS 23-28%, eval near-max). Pass convergence at
gamma0.20: P1->P5 eval 26.45->27.80 (q), 26.78->28.10 (k) — still rising.

## Condition A (1-seq H_cal) summary

gamma=2.0: L1 q 23.685 (+3.83), L1 k 23.887 (+3.81), RMS 26.5-26.8%;
gates +1.2..+1.9 dB, downs +2.8..+4.0 dB vs iter0. Runtime identical
profile (4.2-58 s/matrix).

## Gate verdict: FAILED on runtime only — Stage 2 not run

- H_eval gain >= +2.0 dB on L1 q/k: PASS (Condition B gamma0.20:
  +7.68/+7.76 vs exp55; +5.72/+5.62 vs broad iter0).
- RMS <=33.5% all modules: PASS at gamma0.20 (max 32.3%).
- No gate/down regression: PASS (all improve vs B-iter0).
- Runtime <5 s/matrix: **FAIL** (q 16.2s, gates 48s, downs 57s; only L1 k
  at 4.2s passes). IVF acceleration gave only ~11% vs brute force.
Per protocol Stage 2 was not executed. The accuracy path (broad H_cal +
gamma0.2 BCD) is validated; runtime optimisation is the blocker.
No CUDA/ROCm kernels written.

Artifacts: `scripts/diag63.py`, `results/diag63.json`.
