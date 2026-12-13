# exp62 — Post-LDLQ regularised GH-BCD diagnostic (Stage 1 only)

Start: exact exp55 weights (iter0). BCD in original domain over 8-col input
blocks (descending trace order), P=3 passes, Top-64 candidates re-ranked by
exact global regularised delta_J, incremental gradient update.
gamma sweep {0, 0.05, 0.20}; post-pass scale refit clamped +-10%.

## Results (H_eval SQNR / RMS / maxDelta / cancellation / sec)

| module | iter0 (exp55) | gamma=0.20 (best) | gamma=0.05 eval |
|---|---|---|---|
| L0 q | 19.690 / 31.1% / 0.092 / 0.074 | 19.888 / 40.1% / 0.229 / 0.403 (18.3s) | 18.631 |
| L1 q | 19.851 / 32.1% / 0.118 / 0.274 | **21.806 (+1.96)** / 36.4% / 0.213 / 0.547 (18.2s) | 19.968 |
| L1 k | 20.074 / 32.9% / 0.117 / 0.371 | **22.021 (+1.95)** / 36.9% / 0.145 / 0.589 (4.6s) | 20.162 |
| L1 gate | 38.648 / 26.9% / 0.155 / 0.962 | 40.938 / 21.7% / 0.129 / 0.977 (54.5s) | 40.386 |
| L2 gate | 38.935 / 30.7% / 0.279 / 0.964 | 41.623 / 21.0% / 0.279 / 0.980 (54.1s) | 41.386 |
| L3 gate | 34.939 / 27.9% / 0.136 / 0.945 | 36.608 / 23.2% / 0.134 / 0.961 (54.1s) | 36.161 |
| L1 down | 12.981 / 34.0% / 0.606 / 0.010 | 14.101 / 33.6% / 0.616 / 0.112 (60.9s) | 11.689 |
| L2 down | 12.020 / 33.0% / 0.559 / 0.002 | 13.204 / 35.8% / 0.434 / 0.137 (60.9s) | 10.909 |
| L3 down | 10.917 / 31.4% / 0.166 / 0.014 | 11.263 / 33.9% / 0.238 / 0.087 (60.8s) | 8.890 |

gamma=0 overfits H_cal catastrophically (down RMS 101x-7.96e6x).
Post-pass scale refit: accepted only on gates at gamma>=0.05; changes
SQNR by <=0.02 dB everywhere (neutral).

## Gate verdict: FAILED (all three legs)

- L1 q/k H_eval gain at best gamma (0.20): +1.96/+1.95 dB — just under +2.0.
- RMS ceiling 33.5% violated on q/k/down at gamma=0.20 (36-40%);
  gates/down do not regress on H_eval at gamma=0.20 (all improve).
- Runtime: 4.6-60.9 s/matrix (gate <5 s/matrix fails except L1 k;
  projected full sweep ~2-3 h).
Cancellation on L1 q/k rises 0.27/0.37 -> 0.55/0.59 at gamma=0.20
(EXL3 ~0.75), confirming the mechanism but not enough. Stage 2 not run.
No CUDA/ROCm kernels written.

Artifacts: `scripts/diag62.py`, `results/stage1.json`.
