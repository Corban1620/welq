# exp52 — Forensic inspection: L1-L3 gate_proj spikes

Tensors: W_orig (BF16 source), W_exl3 (vendor-native dequant, exp41 pathway),
W_exp51 (exp51 incoherence pipeline re-run for these modules only).
Hessian: fresh capture as exp38 (512 subsampled calibration rows).

## Headline findings

1. **Every top-10 worst coordinate in L1, L2 and L3 gate is in input
   channel c=26** — whose Hessian diagonal sits at the **99.8th percentile**
   (58.5 / 91.0 / 76.9 for L1/L2/L3). W_orig there is tiny (-0.24..+0.004),
   W_exp51 is ±0.49..1.29, W_exl3 tracks W_orig to within 0.0002-0.022.
2. **Concentration:** diagonal Hessian attribution puts **97.4% (L1) /
   98.4% (L2) / 98.7% (L3)** of weighted squared error in the worst 0.1% of
   coordinates (essentially the whole c=26 column), 99.9% in the worst 1%.
   Exact per-output-row energy is spread out (top-10 rows only 1.0-1.5%):
   the damage is one input channel across all 12,288 output rows.
3. **Not codebook saturation:** regularised 8-D vectors containing the worst
   coordinates have norms 2.0-5.1 and max-abs 1.2-3.7, well inside the refined
   codebook (max norm 7.975, max coord 6.105). The regularised values
   themselves are unremarkable (-2.0..+3.4).
4. **Scale product is mundane:** su[c26] x sv[r] = 0.19-0.35 for worst cells.

## Mechanism

Channel 26 is a massive activation outlier. In the rotated domain its
Hessian row/column dominates the LDL factorisation, so LDLQ error feedback
funnels compensation for *other* rows' quantisation errors into row 26's
adjusted targets (exp43: spike exists pre-refit, grows with feedback).
The inverse Hadamard transforms then concentrate that coherent row error
back onto the single (r, 26) coordinates in the original basis, producing
~1.0 deltas on weights whose true values are ~0.01. EXL3's scaled-Hessian
trellis instead distributes this compensation along the Viterbi path and
its refit scales (suh/svh) absorb the outlier channel, keeping every
coordinate within ~0.02 of source.

## Top-10 worst coordinates

### L2 gate_proj (all c=26, Hdiag=91.00, 99.8th pct)

| r | W_orig | W_exp51 (delta) | W_exl3 (delta) | reg vec norm/max |
|---:|---:|---:|---:|---:|
| 1206 | -0.0640 | -0.8583 (0.794) | -0.0660 (0.002) | 3.93 / 3.51 |
| 4174 | +0.0003 | -0.6787 (0.679) | +0.0051 (0.005) | 3.71 / 2.62 |
| 9291 | -0.0199 | +0.6345 (0.654) | -0.0229 (0.003) | 2.22 / 1.21 |
| 10569 | +0.0043 | -0.6174 (0.622) | +0.0056 (0.001) | 2.26 / 1.61 |
| 6617 | -0.0156 | +0.6049 (0.621) | -0.0257 (0.010) | 4.06 / 2.35 |
| 3149 | -0.0250 | -0.6207 (0.596) | -0.0101 (0.015) | 2.41 / 1.56 |
| 4269 | -0.0176 | +0.5756 (0.593) | -0.0142 (0.003) | 1.98 / 1.29 |
| 318 | -0.0200 | +0.5723 (0.592) | -0.0150 (0.005) | 3.35 / 2.07 |
| 9482 | -0.0747 | +0.4879 (0.563) | -0.0746 (0.000) | 2.29 / 1.45 |
| 10220 | -0.0079 | -0.5662 (0.558) | -0.0059 (0.002) | 3.46 / 2.24 |

### L3 gate_proj (all c=26, Hdiag=76.88, 99.8th pct)

| r | W_orig | W_exp51 (delta) | W_exl3 (delta) | reg vec norm/max |
|---:|---:|---:|---:|---:|
| 922 | -0.0064 | -1.0670 (1.061) | -0.0053 (0.001) | 4.33 / 3.36 |
| 1629 | -0.2432 | -1.2884 (1.045) | -0.2598 (0.017) | 4.39 / 3.37 |
| 6819 | -0.0243 | -1.0489 (1.025) | -0.0269 (0.003) | 2.56 / 1.48 |
| 4469 | -0.0981 | -1.0704 (0.972) | -0.1099 (0.012) | 5.08 / 3.15 |
| 511 | -0.0248 | -0.9904 (0.966) | -0.0416 (0.017) | 3.57 / 2.15 |
| 2663 | +0.0077 | +0.9615 (0.954) | +0.0079 (0.000) | 2.13 / 1.36 |
| 5604 | -0.0001 | -0.9370 (0.937) | -0.0093 (0.009) | 2.79 / 2.03 |
| 6582 | -0.0085 | -0.9415 (0.933) | -0.0091 (0.001) | 2.30 / 1.52 |
| 3858 | -0.0270 | -0.9313 (0.904) | -0.0301 (0.003) | 2.57 / 1.85 |
| 1683 | -0.0413 | -0.9276 (0.886) | -0.0488 (0.008) | 3.18 / 2.26 |

L1 gate is identical in structure (all c=26, Hdiag=58.47, worst delta 0.964,
EXL3 delta <=0.022). Full machine-readable data: `results/forensic.json`.
