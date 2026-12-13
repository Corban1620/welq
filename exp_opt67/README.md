# exp67 — Forensic gap audit (exp66 vs EXL3) + 5-lever ablation

## Part A.1 Per-projection breakdown of exp66 (252 modules, broad H_cal)

| proj | n | SQNR mean/min | RMS mean/max | gamma05 FB | KL share |
|---|---:|---:|---:|---:|---:|
| q | 36 | 26.54 / 25.33 | 31.5% / 34.8% | 4 | 4.7% |
| k | 36 | 25.72 / 23.97 | 31.4% / 34.4% | 6 | 5.9% |
| v | 36 | 20.18 / 18.76 | 31.2% / 34.3% | 3 | 20.8% |
| o | 36 | 19.30 / 17.07 | 32.5% / 35.0% | 3 | 28.5% |
| gate | 36 | 26.19 / 22.19 | 31.2% / 33.8% | 1 | 8.3% |
| up | 36 | 20.43 / 17.51 | 31.2% / 33.7% | 1 | 22.9% |
| down | 36 | 25.71 / 22.19 | 31.7% / 34.6% | 20 | 8.8% |

Total gamma=0.50 fallbacks: 38 (20 of them down_proj). Dc=1 fallbacks were
not logged per-module in exp66 (guardrail inside iter0); the 32 exp55-style
fallbacks are tracked in exp55 metrics.

Worst SQNR modules are mid-layer o_proj (L16 17.07, L20 17.12, L18 17.34,
L21 17.40 dB) and L7 up (17.51). Worst KL: same o_proj set + L7/L9/L10 up.

## Part A.2 Family-swap KLD attribution (exp66 base 12.555 / 0.3972)

| swap -> EXL3 | PPL | KLD | delta KLD |
|---|---:|---:|---:|
| q only | 12.595 | 0.3990 | +0.0018 |
| k only | 12.703 | 0.4076 | +0.0104 |
| v only | 12.539 | 0.3907 | -0.0065 |
| o only | 12.459 | 0.3824 | -0.0148 |
| gate only | 12.347 | 0.3684 | -0.0288 |
| up only | 12.388 | 0.3772 | -0.0200 |
| down only | 12.547 | 0.3830 | -0.0142 |
| fallback38 only | 12.378 | 0.3641 | -0.0331 |

Stock gap is +0.0856 KLD. Single-family swaps recover at most 0.029
(gate); q/k swaps are neutral-to-negative — the remaining gap is
distributed/interacting, largest in gate+up+fallback modules.

## Part A.3 Module audit on H_eval (exp66 vs EXL3)

| module | exp66 SQNR/RMS/maxd/canc | EXL3 SQNR/RMS/maxd/canc |
|---|---|---|
| L1 q | 25.04 / 34.8% / 0.166 / 0.777 | 27.10 / 32.4% / 0.135 / 0.755 |
| L1 k | 25.94 / 30.2% / 0.107 / 0.789 | 27.36 / 32.6% / 0.118 / 0.772 |
| L1 gate | **42.91** / 21.6% / 0.188 / 0.986 | 42.29 / 29.8% / 0.071 / 0.968 |
| L1 down | 16.37 / 33.2% / 0.737 / 0.229 | 19.36 / 23.1% / 0.368 / 0.224 |
| L16 o | 12.31 / 32.6% / 0.155 / 0.595 | 14.06 / 30.7% / 0.117 / 0.656 |
| L20 o | 12.90 / 31.7% / 0.135 / 0.673 | 14.59 / 30.8% / 0.122 / 0.725 |
| L4 o | 14.98 / 30.9% / 0.167 / 0.528 | 15.38 / 30.2% / 0.124 / 0.510 |
| L7 up | 13.23 / 28.2% / 0.094 / 0.341 | 13.36 / 28.2% / 0.094 / 0.360 |

exp66 already beats EXL3 on L1 gate (SQNR+RMS); deficits concentrate in
L1 down/o_proj/up where EXL3 RMS is 23-31% vs exp66 28-33%.

## Part B lever results (H_eval SQNR deltas vs exp66 control g0.2/P3)

- **L1 init:** RTN init + BCD matches on q/k (27.4-27.6) but gates collapse
  (28.6 vs 44.5) — LDLQ init is essential for gates. IVF-LDLQ init is
  ~8x faster (0.2-0.8s vs RTN 0.7-6.5s) but gates drop to 35.4 dB.
  exp55 LDLQ init remains best overall.
- **L2 gamma/pass:** annealed annA [0.40,0.20,0.10,0.05] P4 is best on
  q/k (+0.45/+0.45 dB over fixed g0.2/P3: 27.89/28.20) and gates
  (44.39 vs 43.61). Fixed gamma0.2/P5 also gains +0.27/+0.27.
- **L3 refit:** neutral everywhere (identical SQNR to 0.01 dB; clamps
  never bind beyond the BCD solution).
- **L4 Dc alpha (worst o/up):** no effect (<=0.03 dB across alpha 0-0.375).
- **L5 candidate pool:** Nc1024/P6 and Nc2048/P5 add only +0.05..+0.15 dB
  over P3 on L1 q/down/o — recall is not the binding constraint.

## Verdict

Remaining gap to EXL3 is distributed (gate/up/fallback swaps each recover
0.02-0.03 KLD; no single family dominates). Best lever is annealed gamma
(+0.45 dB on L1 q/k). exp66 (12.555/0.3972) remains the best full model.
No CUDA/ROCm kernels written.

Artifacts: `scripts/diag67.py`, `scripts/swap67.py`, `results/diag67.json`,
`results/swaps.json`.
