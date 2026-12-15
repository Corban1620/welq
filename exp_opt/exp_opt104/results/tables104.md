### Step 0 — exact 252-matrix / 144-fused-launch audit

- n_matrices=252 (72 q/o + 72 k/v + 72 gate/up + 36 down), params=6,945,767,424, packed=1741.9 MB @2.00630bpw (assert 1730-1750), BF16=13.89 GB.
- exp101 Sym8-1024 GEMV: wrong-gatecount 6.69ms -> corrected 9.58ms. exp103 trellis (T32LDS only): V2-L14 27.79ms, V4 22.89ms, V1 36.57ms (252-count).
- Fused 144 launches = 36 QKV[6144,4096] + 36 O[4096,4096] + 36 Gate+Up[24576,4096] + 36 Down[4096,12288]. BF16 true ~24.3ms/tok (ticket; our fused BF16 measured in kernel104.jsonl).

### Step 1 — Col256 6-module quality (mean3 dB vs EXL3)

| module | v95 | Emp102 | V2L14 iter0->post | V4 iter0->post | V2L12 iter0->post |
|---|---:|---:|---:|---:|---:|
| L0.q | -0.19 | -1.20 | -0.24->-0.10 | -0.26->-0.16 | -0.36->-0.23 |
| L1.q | -0.03 | -1.80 | -0.22->-0.07 | -0.21->-0.09 | -0.33->-0.19 |
| L1.gate | +1.19 | -0.33 | -1.35->+0.49 | -1.10->+0.58 | -1.36->+0.43 |
| L1.down | +4.44 | +2.95 | +4.18->+4.45 | +4.09->+4.29 | +3.89->+4.14 |
| L21.v | -0.39 | -0.69 | -0.47->-0.45 | -0.55->-0.54 | -0.60->-0.58 |
| L35.down | +0.05 | -0.33 | +0.06->+0.08 | -0.04->-0.04 | -0.10->-0.07 |
- V2-L14-ICDF-Col256: 6-mod avg mean3 +0.734 dB, beats EXL3 3/6, mean solve 131.2s, max RMS 0.3309, BCDgain avg +0.408 dB, biterr max 0.0e+00.
- V4-L16-Sym4-Col256: 6-mod avg mean3 +0.674 dB, beats EXL3 2/6, mean solve 226.8s, max RMS 0.3242, BCDgain avg +0.351 dB, biterr max 0.0e+00.
- V2-L12-ICDF-Col256: 6-mod avg mean3 +0.583 dB, beats EXL3 2/6, mean solve 134.6s, max RMS 0.3257, BCDgain avg +0.391 dB, biterr max 0.0e+00.
- 16x16 control L1.q: iter0 mean3 -8.789 (plain encode, no LDLQ) vs Col256 iter0 above -- Col256 >> 16x16.
- 16x16 control L21.v: iter0 mean3 -6.896 (plain encode, no LDLQ) vs Col256 iter0 above -- Col256 >> 16x16.

| module | run | dWT2 | dC4 | dOOD3 | RMS | BCD_s | solve_s |
|---|---|---:|---:|---:|---:|---:|---:|
| L0.q | V2-L14-ICDF-Col256 | +0.15 | -0.24 | -0.20 | 0.307 | 20.4 | 58.2 |
| L0.q | V4-L16-Sym4-Col256 | +0.09 | -0.30 | -0.26 | 0.3109 | 32.1 | 97.4 |
| L0.q | V2-L12-ICDF-Col256 | +0.01 | -0.36 | -0.33 | 0.3118 | 19.5 | 55.8 |
| L1.q | V2-L14-ICDF-Col256 | +0.01 | -0.16 | -0.06 | 0.3145 | 20.2 | 57.9 |
| L1.q | V4-L16-Sym4-Col256 | -0.01 | -0.18 | -0.08 | 0.3187 | 32.1 | 97.4 |
| L1.q | V2-L12-ICDF-Col256 | -0.11 | -0.28 | -0.18 | 0.3196 | 19.7 | 56.0 |
| L1.gate | V2-L14-ICDF-Col256 | +0.59 | +0.33 | +0.56 | 0.3046 | 25.1 | 66.1 |
| L1.gate | V4-L16-Sym4-Col256 | +0.69 | +0.41 | +0.64 | 0.3085 | 37.3 | 115.3 |
| L1.gate | V2-L12-ICDF-Col256 | +0.53 | +0.26 | +0.49 | 0.3095 | 24.1 | 63.0 |
| L1.down | V2-L14-ICDF-Col256 | +4.22 | +4.59 | +4.53 | 0.3309 | 72.3 | 357.6 |
| L1.down | V4-L16-Sym4-Col256 | +4.07 | +4.43 | +4.37 | 0.3242 | 106.7 | 669.5 |
| L1.down | V2-L12-ICDF-Col256 | +3.93 | +4.29 | +4.22 | 0.3257 | 69.8 | 395.0 |
| L21.v | V2-L14-ICDF-Col256 | -0.56 | -0.40 | -0.39 | 0.2873 | 18.5 | 55.0 |
| L21.v | V4-L16-Sym4-Col256 | -0.65 | -0.51 | -0.47 | 0.2911 | 23.3 | 70.7 |
| L21.v | V2-L12-ICDF-Col256 | -0.72 | -0.54 | -0.50 | 0.292 | 17.8 | 52.9 |
| L35.down | V2-L14-ICDF-Col256 | +0.23 | -0.07 | +0.07 | 0.3078 | 71.5 | 192.2 |
| L35.down | V4-L16-Sym4-Col256 | +0.12 | -0.19 | -0.05 | 0.3122 | 106.8 | 310.7 |
| L35.down | V2-L12-ICDF-Col256 | +0.09 | -0.22 | -0.08 | 0.3128 | 69.4 | 185.1 |

### Step 2 — Col256 kernels (median us / eff GB/s; fused-Had128 epilogue in-kernel for SK1)

| shape | V2L14 SK1 | V2L14 SK4+epi | V4 SK1 | V4 SK4+epi | BF16 (corr. run) |
|---|---:|---:|---:|---:|---:|
| q | 8284.4/0.5 | 2264.0/1.9 | 3917.2/1.1 | 1101.6/3.8 | 76.7/- |
| k | 8249.3/0.1 | 2041.0/0.5 | 3917.4/0.3 | 985.6/1.1 | 28.7/- |
| gate | 8659.6/1.5 | 4426.7/2.8 | 4324.0/2.9 | 2440.6/5.2 | 170.8/- |
| down | 24541.8/0.5 | 6544.7/1.9 | 11790.4/1.1 | 3261.3/3.9 | 167.5/- |
| QKV | 7865.9/0.8 | 2330.2/2.7 | 3918.0/1.6 | 1230.9/5.1 | 62.4/- |
| O | 7853.6/0.5 | 2190.5/1.9 | 3911.4/1.1 | 1099.7/3.8 | 44.4/- |
| GateUp | 9246.7/2.7 | 7590.6/3.3 | 4862.4/5.2 | 4781.4/5.3 | 326.2/- |
- parity (28 pairs): worst cos 0.99999982, worst rel_L2 7.97e-07, worst maxdiff 4.46e-04.
- pre-WHT N=4096: old 13.9us -> pre2 10.9us.
- pre-WHT N=12288: old 13.7us -> pre2 10.9us.
- V2-L14-ICDF SK1: GEMV(fused144) 1782.29ms + shared-pre2 1.57ms = TOTAL 1783.86 ms/tok (1 tok/s linear).
- V2-L14-ICDF SK4: GEMV(fused144) 672.89ms + shared-pre2 1.57ms = TOTAL 674.46 ms/tok (1 tok/s linear).
- V4-L16-Sym4 SK1: GEMV(fused144) 881.36ms + shared-pre2 1.57ms = TOTAL 882.93 ms/tok (1 tok/s linear).
- V4-L16-Sym4 SK4: GEMV(fused144) 374.70ms + shared-pre2 1.57ms = TOTAL 376.27 ms/tok (3 tok/s linear).
- BF16 fused projection (measured rows): 21.6 ms/tok (ticket true BF16 ~24.3ms).
- resources Col256 V2L14 SK1: VGPRs 92, SGPRs 26, priv 0, spill 0, occ~16.
- resources Col256 V2L14 SK4: VGPRs 67, SGPRs 23, priv 0, spill 0, occ~16.
- resources Col256 V4 SK1: VGPRs 92, SGPRs 26, priv 0, spill 0, occ~16.
- resources Col256 V4 SK4: VGPRs 67, SGPRs 23, priv 0, spill 0, occ~16.
- resources epilogue: VGPRs 7, SGPRs 15, priv 0, spill 0, occ~16.
- resources wht_pre2: VGPRs 18, SGPRs 10, priv 0, spill 0, occ~16.
