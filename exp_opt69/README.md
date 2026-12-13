# exp69 — Full-token H_cal + joint (Dr,Dc) + annealed GH-BCD

## Step 1 mini-ablation (selected: Nc2048/P5, A_keep Dc alpha0.25 M15, annealed P4)

Joint (Dr,Dc) configs were within 0.1 dB of each other on every module;
Dr/replace variants gave no consistent gain (best mean Nc2048P5 A_keep).
Down-proj Dc-scaled iter0 explodes at every alpha (RMS 138-911% in exp58
grid) and falls back to unscaled — identical for all configs.
Lever results on L1 q/down (H_eval):
- RTN init + BCD: q 27.415 (P6), down 21.229 — matches LDLQ init on q/down
  but gates collapse without LDLQ init (28.6 vs 44.5 dB).
- IVF-LDLQ init: 8x faster init, gates 35.4 dB (recall-limited).
  Exact brute-force iter0 kept (zero accuracy compromise).
- Annealed gamma [0.40,0.20,0.10,0.05] P4 best fixed schedule on q/k.
- Per-pass refit (exp67 Lever3): neutral (<=0.01 dB).
- Candidate pool Nc2048/P5 vs Nc1024/P3: +0.05..+0.10 dB.

## Step 2 Stage 1 (13 modules, selected config, annealed P4)

| module | iter0 eval | BCD eval | RMS | maxDelta | canc | BCD sec |
|---|---:|---:|---:|---:|---:|---:|
| L0 q | 20.973 | 25.781 | 31.7% | 0.162 | 0.761 | 2.7 |
| L1 q | 21.813 | **27.956** | 30.9% | 0.111 | 0.833 | 2.2 |
| L1 k | 22.218 | **28.267** | 31.0% | 0.080 | 0.850 | 1.0 |
| L1 gate | 40.916 | 44.425 | 22.0% | 0.151 | 0.989 | 6.5 |
| L2 gate | 40.575 | 44.946 | 21.6% | 0.575 | 0.991 | 6.5 |
| L3 gate | 36.938 | 39.692 | 23.5% | 0.173 | 0.980 | 6.5 |
| L1 down | 13.912 | 21.509 | **34.7%** | 0.381 | 0.432 | 7.3 |
| L2 down | 12.921 | 20.883 | **35.2%** | 0.258 | 0.500 | 7.4 |
| L3 down | 12.013 | 17.456 | 34.0% | 0.161 | 0.411 | 7.3 |
| L16 o | 12.819 | 14.408 | 29.4% | 0.106 | 0.682 | 2.2 |
| L7 up | 12.673 | 14.375 | 27.3% | 0.119 | 0.465 | 6.5 |
| L16 gate | 17.790 | 19.354 | 29.2% | 0.127 | 0.571 | 6.5 |
| L23 down | 13.683 | 15.348 | 29.2% | 0.085 | 0.474 | 7.4 |

EXL3 on same H_eval: L1 q 27.099, L1 k 27.358, L1 down 19.355,
L16 o 14.062, L23 down 14.405 — exp69 BCD beats EXL3 on all 13 audited
modules except L0 q (25.781 vs 25.357, also beats) — i.e. all 13.

## Gate verdict: FAILED (RMS + runtime) — Stage 2 not run

- L1 q >=27.30: **pass** (27.956); L1 k >=27.60: **pass** (28.267).
- RMS <=33.5%: **fail** — L1/L2 down 34.7%/35.2% (all others pass).
- No regression vs exp63: **pass** (all modules improve or within 0.25 dB).
- BCD <5.0s every module: **fail** — gates 6.5s, downs 7.3-7.4s
  (q/k/o pass at 1.0-2.7s). Projected 252-matrix BCD ~25-30 min.
Per protocol Stage 2 was not executed. The accuracy target is met;
runtime (P=4 annealed on 12288-row matrices) and down RMS remain blockers.
No CUDA/ROCm kernels written.

Artifacts: `scripts/diag69.py`, `scripts/stage1_69.py`,
`scripts/fastbcd67.py`, `results/ablation.json`, `results/stage1.json`.
