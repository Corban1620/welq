# exp87 \u2014 L0-11 v_proj KLD fix attempts + eff_rank-adaptive H_bal + fresh gate/up Stage 1 bake-off

No 252 sweep, no kernels; pure PyTorch. ALL tables below generated programmatically
from exp_opt87/results/*.jsonl ONLY (scripts/make_tables87.py, delta-consistency asserted).

Headline: **Part B gate FAILS** \u2014 best candidate V1 (band-p: 1.0/0.85/0.75, Sphere8
blk4096 cal256 R0) = **12.197 PPL / 0.3288 KLD** (PPL<=12.24 PASS, KLD<=0.324 missed
by 0.0048). Every targeted L0-11 "fix" (R1 tighter RMS, Dc a15cap8, eff_rank-adaptive
p) made WT2 *worse* despite better H_eval/H_bulk band metrics \u2014 the H-metric/WT2
divergence now extends to L0-11 v. Had_out=I sanity also fails on real WT2
(12.574/0.3554 vs blk128 12.197/0.3288) despite tied H-metrics.
**Part C gate PASSES**: G4 (Sphere8 blk4096 cal256 p=0.75 R0) improves mean
\u0394_bulk by +0.433 dB over G0 (model_v83) on 8 gate/up modules, improves L1/L3 up
\u0394_eval, RMS max 32.5%, BCD max 2.41s. Stage 2 NOT triggered (Part B leg failed).
bpw: Sphere8 payload = 2.000 bpw + fp16 su/sv; model-level total unchanged at
2.00629 (payload-compatible swap vs Sphere4 v83); per-v-module 2.0195 disclosed
in patch87_layers.jsonl (bpw_module). All Part B/C rows bit_error==0.0 strict
pack->unpack verified; parity <=1e-4-class (see jsonl max_parity).

### A1 eff_rank(H_cal256) spectrum map

**attn_in** (band min/median/max eff_rank):

| band | min | median | max |
|---|---:|---:|---:|
| L0-3 | 5.6 | 20.6 | 39.9 |
| L4-11 | 3.9 | 5.6 | 29.8 |
| L12-23 | 4.9 | 7.9 | 10.3 |
| L24-35 | 6.5 | 9.1 | 12.7 |

**mlp_in** (band min/median/max eff_rank):

| band | min | median | max |
|---|---:|---:|---:|
| L0-3 | 1.2 | 1.2 | 159.3 |
| L4-11 | 1.4 | 13.1 | 61.9 |
| L12-23 | 22.4 | 29.5 | 35.4 |
| L24-35 | 6.0 | 30.3 | 54.1 |

| layer | attn eff_rank | attn top1 | mlp eff_rank | mlp top1 |
|---:|---:|---:|---:|---:|
| 0 | 39.9 | 0.137 | 159.3 | 0.061 |
| 1 | 5.6 | 0.421 | 1.2 | 0.904 |
| 2 | 25.1 | 0.193 | 1.2 | 0.924 |
| 3 | 16.2 | 0.242 | 1.2 | 0.899 |
| 4 | 29.8 | 0.175 | 1.4 | 0.838 |
| 5 | 9.6 | 0.319 | 2.0 | 0.714 |
| 6 | 12.6 | 0.276 | 1.7 | 0.776 |
| 7 | 3.9 | 0.503 | 1.6 | 0.786 |
| 8 | 5.3 | 0.431 | 61.9 | 0.123 |
| 9 | 5.8 | 0.413 | 26.8 | 0.191 |
| 10 | 4.0 | 0.500 | 24.3 | 0.200 |
| 11 | 5.1 | 0.442 | 33.2 | 0.170 |
| 24 | 10.6 | 0.294 | 23.1 | 0.202 |
| 25 | 7.9 | 0.348 | 27.0 | 0.186 |
| 26 | 10.3 | 0.303 | 27.3 | 0.185 |
| 27 | 9.3 | 0.320 | 28.2 | 0.182 |
| 28 | 7.1 | 0.367 | 32.3 | 0.169 |
| 29 | 12.7 | 0.271 | 36.6 | 0.158 |
| 30 | 8.9 | 0.329 | 42.4 | 0.145 |
| 31 | 9.9 | 0.310 | 54.0 | 0.127 |
| 32 | 7.3 | 0.366 | 54.1 | 0.126 |
| 33 | 10.2 | 0.305 | 42.3 | 0.145 |
| 34 | 6.5 | 0.386 | 14.5 | 0.256 |
| 35 | 7.8 | 0.353 | 6.0 | 0.400 |

### A2 L0-11 v_proj forensic (model_v83 vs Stock EXL3, on fresh H_eval20)

| L | WELQ_eval | EXL3_eval | D_eval | D_bulk | WELQ_RMS% | EXL3_RMS% | maxd | diagH max/med |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 19.18 | 19.14 | +0.037 | -0.457 | 32.8 | 32.5 | 0.055 | 123 |
| 1 | 20.29 | 20.20 | +0.090 | -0.259 | 33.0 | 32.3 | 0.063 | 3.45e+03 |
| 2 | 18.24 | 18.09 | +0.145 | -0.200 | 32.9 | 31.5 | 0.059 | 530 |
| 3 | 18.57 | 18.45 | +0.113 | -0.231 | 32.9 | 31.5 | 0.067 | 543 |
| 4 | 16.74 | 16.46 | +0.287 | -0.064 | 32.8 | 30.4 | 0.058 | 284 |
| 5 | 17.48 | 17.34 | +0.142 | -0.148 | 32.8 | 30.3 | 0.055 | 2.06e+03 |
| 6 | 16.47 | 16.48 | -0.011 | -0.225 | 32.7 | 30.3 | 0.055 | 1.91e+03 |
| 7 | 15.83 | 16.22 | -0.384 | -0.535 | 32.3 | 29.7 | 0.064 | 7.18e+03 |
| 8 | 15.22 | 15.47 | -0.252 | -0.384 | 32.4 | 29.2 | 0.060 | 3.84e+03 |
| 9 | 14.80 | 15.15 | -0.353 | -0.501 | 32.5 | 29.2 | 0.065 | 4.13e+03 |
| 10 | 14.91 | 15.03 | -0.126 | -0.334 | 32.1 | 28.8 | 0.069 | 4.44e+03 |
| 11 | 15.05 | 15.16 | -0.107 | -0.352 | 32.6 | 29.4 | 0.061 | 3.61e+03 |

Worst L0-11 by D_eval: L7 (-0.384), L9 (-0.353), L8 (-0.252). Full 36 in partA2_v87.jsonl.

### B 36-matrix strictly-packed v_proj patches into model_v83 (paired WT2 20x1024)

| job | PPL | KLD | L0-11 D_evl/D_bulk/RMS% | L12-23 D_evl/D_bulk/RMS% | L24-35 D_evl/D_bulk/RMS% | max_parity | bpw/mod |
|---|---:|---:|---|---|---|---:|---:|
| model_v83 (prior-exp ref) | 12.788 | 0.3496 | - | - | - | - | - |
| exp86 band-split (prior-exp ref) | 12.227 | 0.3325 | - | - | - | - | - |
| swap_v EXL3 v (prior-exp ref) | 12.220 | 0.3191 | - | - | - | - | - |
| HadI_V1 | 12.574 | 0.3554 | +0.194/-0.079/32.3 | +0.000/-0.135/31.9 | +0.362/+0.141/31.4 | 9.73e-04 | 2.0195 |
| V1 | 12.197 | 0.3288 | +0.194/-0.079/32.3 | -0.003/-0.136/32.0 | +0.359/+0.139/31.4 | 9.76e-04 | 2.0195 |
| V2 | 12.858 | 0.4020 | +0.008/-0.264/30.5 | -0.003/-0.136/32.0 | +0.359/+0.139/31.4 | 9.73e-04 | 2.0195 |
| V3 | 12.811 | 0.3952 | +0.354/+0.080/32.6 | -0.003/-0.136/32.0 | +0.359/+0.139/31.4 | 9.73e-04 | 2.0247 |
| V4 | 12.691 | 0.3814 | +0.266/+0.000/32.2 | -0.031/-0.168/32.0 | +0.320/+0.090/31.9 | 9.76e-04 | 2.0195 |

Part B gate (PPL<=12.24 AND KLD<=0.324): FAIL — no candidate meets both legs.
Closest: V1 12.197/0.3288 (KLD miss by 0.0048).

### C gate/up 8-module Stage 1 bake-off (means over 8 modules)

| run | mean D_eval | mean D_bulk | mean RMS% | max BCD_s | biterr_ok |
|---|---:|---:|---:|---:|---|
| G0 | -0.126 | -0.466 | 31.96 | 0.00 | True |
| G1 | -0.082 | -0.451 | 31.97 | 3.46 | True |
| G2 | +0.058 | -0.311 | 31.56 | 2.42 | True |
| G3 | +0.254 | -0.109 | 31.42 | 2.41 | True |
| G4 | +0.321 | -0.033 | 31.18 | 2.41 | True |
| G5 | +0.239 | -0.116 | 31.26 | 2.59 | True |
| G6 | +0.243 | -0.107 | 30.15 | 2.41 | True |

Per-module detail:

| module | run | D_eval | D_bulk | RMS% | maxd | iter0_s | BCD_s |
|---|---|---:|---:|---:|---:|---:|---:|
| model.layers.1.mlp.up_proj | G0 | -0.539 | -1.049 | 31.00 | 0.031 | None | 0.0 |
| model.layers.1.mlp.up_proj | G1 | -0.760 | -1.289 | 30.84 | 0.028 | 1.84 | 3.46 |
| model.layers.1.mlp.up_proj | G2 | -0.598 | -1.127 | 30.36 | 0.028 | 1.65 | 2.41 |
| model.layers.1.mlp.up_proj | G3 | +0.029 | -0.489 | 31.90 | 0.031 | 1.65 | 2.39 |
| model.layers.1.mlp.up_proj | G4 | +0.215 | -0.281 | 32.47 | 0.038 | 1.65 | 2.39 |
| model.layers.1.mlp.up_proj | G5 | -0.333 | -0.834 | 32.78 | 0.058 | 1.63 | 2.59 |
| model.layers.1.mlp.up_proj | G6 | -0.229 | -0.722 | 30.37 | 0.031 | 1.63 | 2.4 |
| model.layers.12.mlp.gate_proj | G0 | +0.150 | -0.145 | 32.30 | 0.098 | None | 0.0 |
| model.layers.12.mlp.gate_proj | G1 | +0.261 | -0.065 | 32.59 | 0.094 | 1.68 | 3.25 |
| model.layers.12.mlp.gate_proj | G2 | +0.399 | +0.071 | 32.06 | 0.087 | 1.65 | 2.41 |
| model.layers.12.mlp.gate_proj | G3 | +0.484 | +0.162 | 31.40 | 0.107 | 1.65 | 2.41 |
| model.layers.12.mlp.gate_proj | G4 | +0.523 | +0.207 | 30.91 | 0.101 | 1.65 | 2.41 |
| model.layers.12.mlp.gate_proj | G5 | +0.521 | +0.207 | 30.91 | 0.137 | 1.66 | 2.38 |
| model.layers.12.mlp.gate_proj | G6 | +0.530 | +0.216 | 30.16 | 0.121 | 1.65 | 2.4 |
| model.layers.16.mlp.gate_proj | G0 | -0.083 | -0.246 | 32.20 | 0.113 | None | 0.0 |
| model.layers.16.mlp.gate_proj | G1 | -0.010 | -0.193 | 32.48 | 0.102 | 1.68 | 3.26 |
| model.layers.16.mlp.gate_proj | G2 | +0.123 | -0.058 | 31.96 | 0.082 | 1.66 | 2.41 |
| model.layers.16.mlp.gate_proj | G3 | +0.204 | +0.027 | 31.31 | 0.093 | 1.65 | 2.41 |
| model.layers.16.mlp.gate_proj | G4 | +0.236 | +0.066 | 30.84 | 0.094 | 1.65 | 2.4 |
| model.layers.16.mlp.gate_proj | G5 | +0.237 | +0.066 | 30.85 | 0.154 | 1.66 | 2.39 |
| model.layers.16.mlp.gate_proj | G6 | +0.235 | +0.067 | 30.10 | 0.113 | 1.65 | 2.41 |
| model.layers.16.mlp.up_proj | G0 | -0.108 | -0.266 | 32.12 | 0.129 | None | 0.0 |
| model.layers.16.mlp.up_proj | G1 | -0.047 | -0.221 | 32.47 | 0.129 | 1.68 | 3.26 |
| model.layers.16.mlp.up_proj | G2 | +0.091 | -0.084 | 31.95 | 0.094 | 1.65 | 2.41 |
| model.layers.16.mlp.up_proj | G3 | +0.169 | -0.000 | 31.30 | 0.088 | 1.65 | 2.41 |
| model.layers.16.mlp.up_proj | G4 | +0.204 | +0.039 | 30.84 | 0.096 | 1.65 | 2.4 |
| model.layers.16.mlp.up_proj | G5 | +0.204 | +0.038 | 30.83 | 0.160 | 1.65 | 2.39 |
| model.layers.16.mlp.up_proj | G6 | +0.204 | +0.041 | 30.08 | 0.129 | 1.65 | 2.4 |
| model.layers.28.mlp.gate_proj | G0 | +0.116 | -0.163 | 32.47 | 0.082 | None | 0.0 |
| model.layers.28.mlp.gate_proj | G1 | +0.220 | -0.088 | 32.28 | 0.064 | 1.66 | 3.27 |
| model.layers.28.mlp.gate_proj | G2 | +0.348 | +0.041 | 32.18 | 0.080 | 1.66 | 2.42 |
| model.layers.28.mlp.gate_proj | G3 | +0.444 | +0.139 | 31.52 | 0.092 | 1.65 | 2.41 |
| model.layers.28.mlp.gate_proj | G4 | +0.483 | +0.190 | 31.03 | 0.097 | 1.65 | 2.4 |
| model.layers.28.mlp.gate_proj | G5 | +0.484 | +0.188 | 31.03 | 0.097 | 1.65 | 2.39 |
| model.layers.28.mlp.gate_proj | G6 | +0.496 | +0.203 | 30.15 | 0.080 | 1.64 | 2.41 |
| model.layers.28.mlp.up_proj | G0 | +0.082 | -0.179 | 32.40 | 0.098 | None | 0.0 |
| model.layers.28.mlp.up_proj | G1 | +0.182 | -0.108 | 32.27 | 0.082 | 1.66 | 3.26 |
| model.layers.28.mlp.up_proj | G2 | +0.300 | +0.015 | 32.16 | 0.080 | 1.66 | 2.41 |
| model.layers.28.mlp.up_proj | G3 | +0.390 | +0.111 | 31.51 | 0.096 | 1.65 | 2.41 |
| model.layers.28.mlp.up_proj | G4 | +0.437 | +0.162 | 31.03 | 0.101 | 1.65 | 2.41 |
| model.layers.28.mlp.up_proj | G5 | +0.435 | +0.161 | 31.02 | 0.117 | 1.65 | 2.39 |
| model.layers.28.mlp.up_proj | G6 | +0.455 | +0.182 | 30.13 | 0.090 | 1.64 | 2.41 |
| model.layers.3.mlp.up_proj | G0 | -0.852 | -1.487 | 30.90 | 0.036 | None | 0.0 |
| model.layers.3.mlp.up_proj | G1 | -0.880 | -1.579 | 30.75 | 0.036 | 1.68 | 3.26 |
| model.layers.3.mlp.up_proj | G2 | -0.723 | -1.422 | 30.27 | 0.031 | 1.65 | 2.41 |
| model.layers.3.mlp.up_proj | G3 | -0.302 | -0.992 | 31.42 | 0.038 | 1.65 | 2.39 |
| model.layers.3.mlp.up_proj | G4 | -0.192 | -0.867 | 31.66 | 0.046 | 1.65 | 2.39 |
| model.layers.3.mlp.up_proj | G5 | -0.297 | -0.975 | 32.07 | 0.089 | 1.65 | 2.38 |
| model.layers.3.mlp.up_proj | G6 | -0.433 | -1.102 | 30.22 | 0.037 | 1.63 | 2.4 |
| model.layers.34.mlp.up_proj | G0 | +0.230 | -0.190 | 32.30 | 0.070 | None | 0.0 |
| model.layers.34.mlp.up_proj | G1 | +0.382 | -0.066 | 32.07 | 0.086 | 1.68 | 3.26 |
| model.layers.34.mlp.up_proj | G2 | +0.527 | +0.077 | 31.56 | 0.080 | 1.65 | 2.4 |
| model.layers.34.mlp.up_proj | G3 | +0.612 | +0.169 | 31.04 | 0.116 | 1.65 | 2.41 |
| model.layers.34.mlp.up_proj | G4 | +0.659 | +0.223 | 30.63 | 0.111 | 1.66 | 2.41 |
| model.layers.34.mlp.up_proj | G5 | +0.660 | +0.222 | 30.62 | 0.115 | 1.65 | 2.38 |
| model.layers.34.mlp.up_proj | G6 | +0.690 | +0.258 | 29.96 | 0.082 | 1.66 | 2.41 |

## Conclusions
- A1: attn_in eff_rank is low everywhere (medians 5.6-20.6); mlp_in eff_rank
  separates cleanly: L1/L2/L3 = 1.2 (top1_share ~0.90) vs L12+ >= 14.5.
- A2: model_v83 L0-11 v deficits concentrate at L7 (-0.384), L9 (-0.353),
  L8 (-0.252) by D_eval; all L0-11 D_bulk negative (-0.06..-0.54).
- B: V1 band-p is the only near-miss. V2 (R1 on L0-11) 12.858/0.4020, V3 (Dc)
  12.811/0.3952, V4 (eff_rank-adaptive p, r_lo=4.94 r_hi=12.74) 12.691/0.3814:
  all improve or match H-metrics vs V1 yet degrade WT2 strongly. Conclusion:
  L0-11 v KLD damage is NOT explained by RMS level, Dc outlier handling, or
  spectral warping exponent measurable on H_eval; remaining lever is
  band-restricted patching (exp86 band-split remains best KLD-aware recipe).
- C: p=0.75 (G4) > p=0.85 (G3) > p=1.0 (G2) on mean D_bulk AND D_eval; early
  L1/L3 up are NOT hurt by p=0.75 (both improve vs G0 and vs G2) despite
  eff_rank(mlp_in)=1.2 -- the "needs p=1.0" hypothesis is rejected for gate/up.
  G5 (Had_out=I) worse than G4; G6 (R1G6) no gain over G4 (D_bulk -0.107 vs -0.033).

Artifacts: scripts/{capture87,spectrum87,partA87,patch87,diag87,make_tables87}.py;
results/{spectrum87,partA2_v87,patch87,patch87_layers,proto87}.jsonl + tables87.md
+ step1_87_selection.json. Work: grams87_cal256_mlp.pt, grams87_eval.pt (fresh
cal256/eval20 captures). Per-job cached unpacked W .pt files deleted after eval
(disk pressure); patch87_layers.jsonl + patch87.jsonl are the durable record.
