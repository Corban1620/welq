# exp50 — Global-Hessian Block Coordinate Descent (GH-BCD)

Exact global coupling via R=(Q-Y)H in the transposed regularised domain;
8-column blocks along the Hessian dimension; local target
T_b = Y_b - G_b (H_bb + lam I)^-1; Top-8 Euclidean candidates re-ranked by
exact H_bb Mahalanobis distance; R updated incrementally. Alternating
forward/backward sweeps. No Cholesky/LDL carry/clipping.

## Stage 1 results (engine-orientation SQNR, same Hessian per module)

| module | JTBQ sqnr/rms/maxd | LDLQ sqnr/rms/maxd | GH-BCD4 sqnr/rms/maxd | GH-BCD8 sqnr/rms/maxd |
|---|---|---|---|---|
| L0 q_proj | 18.20 / 34.1% / 0.111 | 30.91 / 33.8% / 0.095 | 29.48 / 54.6% / 0.352 | 30.05 / 55.1% / 0.352 |
| L10 q_proj | 15.74 / 35.7% / 0.087 | 31.04 / 33.1% / 0.088 | 30.58 / 52.4% / 0.540 | 31.05 / 52.7% / 0.540 |
| L1 gate_proj | 28.85 / 40.6% / 0.735 | 29.07 / 36.4% / 0.982 | 20.12 / 154.7% / 6.295 | 23.52 / 127.2% / 5.075 |
| L2 gate_proj | 29.05 / 48.8% / 0.774 | 28.90 / 33.9% / 0.873 | 20.01 / 186.0% / 5.827 | 22.54 / 163.0% / 5.862 |
| L3 gate_proj | 24.96 / 49.6% / 1.016 | 25.48 / 33.0% / 1.190 | 20.50 / 141.1% / 6.034 | 22.21 / 128.6% / 5.593 |

Damping rescue test (L1 gate, sweeps=4): lam_frac 0.01 -> RMS 142.9%,
maxd 4.53, 17.10 dB; 0.1 -> 101.9% / 3.28 / 18.11 dB; 0.5 -> 89.5% / 3.37 /
17.44 dB. Still catastrophic vs LDLQ (36.4% / 0.98 / 29.07 dB).

## Stage-gate verdict: FAILED — Stage 2 not run

- On q_proj, GH-BCD8 matches LDLQ SQNR (L0 30.05 vs 30.91; L10 31.05 vs
  31.04) but at 52-55% raw RMS and maxd 0.35-0.54 — it parks error in the
  Hessian nullspace far more aggressively than LDLQ.
- On L1-L3 gate_proj it diverges: RMS 127-186%, maxd 5.1-6.3 (vs LDLQ
  0.87-1.19), SQNR 5-9 dB below LDLQ. The inverse-Hessian block targets
  Tb are themselves explosive for ill-conditioned early-gate Hessians;
  stronger local damping (up to 0.5) only partially stabilises them.
- Gate criteria (match/beat LDLQ SQNR AND gate maxd well below 0.98-1.19)
  are not met on any gate module. Per protocol, the full 252-matrix sweep
  and PPL evaluation were **not** run.
- JTBQ remains the spike-free reference (maxd 0.09-0.11 on q, but
  0.74-1.02 on gates and -13..-15 dB SQNR vs LDLQ on q).

No CUDA/ROCm kernels written. Artifacts: `scripts/ghbcd.py`,
`scripts/stage1.py`, `results/stage1.json`.
