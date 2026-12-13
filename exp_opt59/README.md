# exp59 — Calibration audit + diagonal/off-diagonal decomposition (L1 q/k)

## Step 1 audit: current H_cal (exp38/exp55 recipe)

- **1 sequence** (`original_input_ids tensor.0`), length 2048, subsampled to
  **512 rows** per module (linspace stride). Same input activation for
  q/k/v (shared hidden state), hence identical H for L1 q and k.
- Spectrum (4096-dim): rank@1e-3*max = 283, rank@1e-6*max = 510 (<=512 by
  construction), effective rank (sum ev)^2/sum(ev^2) = **5.6** — extremely
  concentrated: a handful of directions plus a long near-null tail.

## Diagonal vs off-diagonal split on H_eval (20 WT2 windows, 2560 rows)

tr(E H_eval E^T) decomposed; off-diagonal term is negative for all methods
(LDLQ/trellis errors are anticorrelated with H off-diagonals).

| module/method | total | diagonal | off-diag | diag % | SQNR(H_eval) |
|---|---:|---:|---:|---:|---:|
| L1 q exp55 | 0.4190 | 0.5771 | -0.1581 | 137.7% | 19.851 dB |
| L1 q EXL3 | 0.0790 | 0.3223 | -0.2434 | 408.2% | 27.099 dB |
| L1 k exp55 | 0.1280 | 0.2035 | -0.0756 | 159.1% | 20.074 dB |
| L1 k EXL3 | 0.0239 | 0.1048 | -0.0809 | 438.1% | 27.358 dB |

Calibration overfit is small: exp55 SQNR on H_cal is 20.016/20.260 dB vs
19.851/20.074 dB on H_eval (-0.17/-0.19 dB). EXL3 wins mainly on the
**diagonal term itself** (0.32 vs 0.58 on q; 0.10 vs 0.20 on k), not only
via off-diagonal cancellation.

## Broader-calibration gate (128 train windows, 2048 rows/module)

Re-quantised with the exact exp55 recipe on the broader Hessian:
- L1 q: 19.829 dB on H_eval (fallback Dc=1 triggered), RMS 31.6%, maxd 0.083
  vs exp55 19.851 dB — **no improvement**.
- L1 k: 20.228 dB vs exp55 20.074 dB (**+0.15 dB** < +1.0 dB gate), RMS 32.9%.

## Verdict: gate FAILED — Stage 2 not run

H_cal is severely under-sampled (1 seq / 512 rows / eff. rank 5.6), yet
broader calibration (128 seqs) does not improve L1 q/k H_eval SQNR by the
required +1.0 dB. The +7.1 dB gap is not primarily calibration overfitting
(only ~0.2 dB transfer loss); EXL3's advantage is lower diagonal-term error
from its trellis/scaled-Hessian optimisation. Per protocol the full
252-matrix PPL re-run was not executed. No CUDA/ROCm kernels written.

Artifacts: `scripts/diag59.py`, `results/diag59.json`.
