### Step 0 — 9.4ms vs 6.63ms reconciliation (exp101 Sym8-1024 T32U8g medians)

- exp101 formula 72*q+72*k+72*gate+36*down = 6.69 ms (gate undercounted: 72 instead of 144 = 72 gate + 72 up).
- Correct 72*q+72*k+144*gate+36*down = 9.58 ms (matches exp102 9.4ms class). Root cause: gate_proj count error in exp101 projection.

### Step 1 — G_test trellis bake-off (4096x4096 seed123)

| config | SQNR dB | RMS % | LUT KB | Viterbi ms |
|---|---:|---:|---:|---:|
| V1-L16 | 11.546 | 26.467 | 0.5 | 125592.6 |
| V2-L16-ICDF | 11.547 | 26.462 | 0.5 | 59263.3 |
| V2-L16-2DLUT | 11.466 | 26.711 | 16.0 | 59272.8 |
| V2-L14-ICDF | 11.464 | 26.717 | 0.5 | 11368.2 |
| V4-L16-Sym4 | 11.348 | 27.076 | 16.0 | 20234.9 |
| Sphere8 K32 (exp77 B0 ref) | 10.353 | ~31.9 | - | - |
Trellis* (Step3 primary) = V2-L14-ICDF (11.464 dB, 11.4s encode); secondary = V4-L16-Sym4 (11.348 dB). V1/V2L16 SQNR-best but 60-125s encodes infeasible for BCD loops.

### Step 2 — cold-cache trellis kernels (median us / eff GB/s)

| shape | V2L14 T32LDS | V2L14 T16LDS | V4 T32LDS | V4 T32g | V1 T32LDS | load(V2L14) |
|---|---:|---:|---:|---:|---:|---:|
| q | 55.8/75.2 | 34.8/120.4 | 45.6/92.1 | 34.2/122.8 | 81.3/51.6 | 27.1/154.9 |
| k | 23.0/45.5 | 16.4/64.1 | 22.0/47.6 | 15.6/67.2 | 27.4/38.3 | 9.8/107.0 |
| gate | 131.3/95.8 | 68.3/184.2 | 106.1/118.6 | 80.3/156.7 | 168.4/74.7 | 28.3/444.3 |
| down | 89.2/141.1 | 71.4/176.1 | 76.1/165.3 | 71.8/175.3 | 124.8/100.8 | 39.3/320.3 |
| QKV | 77.6/81.0 | 42.3/148.8 | 61.1/102.9 | 45.4/138.6 | 93.3/67.4 | 26.8/235.1 |
| O | 57.2/73.3 | 36.6/114.6 | 45.2/92.8 | 34.4/121.9 | 79.7/52.6 | 28.1/149.2 |
| GateUp | 227.3/110.7 | 122.7/205.1 | 170.0/148.0 | 125.3/200.9 | 321.2/78.4 | 48.4/520.0 |
- parity V2-L14-ICDF_fp32x: worst cos 1.00000000, worst rel_L2 4.36e-07, worst maxdiff 1.91e-04
- parity V4-L16-Sym4_fp32x: worst cos 0.99999976, worst rel_L2 5.27e-07, worst maxdiff 2.62e-04
- parity V1-L16_fp32x: worst cos 0.99999970, worst rel_L2 4.33e-07, worst maxdiff 1.79e-04
- parity V2-L14-ICDF_fp16x: worst cos 0.99999982, worst rel_L2 2.09e-04, worst maxdiff 8.75e-02
- WHT measured: pre4096 13.4us pre12288 13.5us; post {1024: 9.2, 4096: 9.2, 6144: 9.2, 12288: 9.3, 24576: 9.3}; svscale+half 11.6/11.7us (launch-bound).
- V2-L14-ICDF: GEMV ind 15.96ms fused 9.83ms; shared-pre 1.93 + svscale 2.93 + post ind 3.00/fused 1.33 -> TOTAL ind 23.82ms fused 16.02ms (62 tok/s fused).
- V4-L16-Sym4: GEMV ind 13.84ms fused 8.13ms; shared-pre 1.93 + svscale 2.93 + post ind 3.00/fused 1.33 -> TOTAL ind 21.69ms fused 14.32ms (70 tok/s fused).
- V1-L16: GEMV ind 22.51ms fused 13.57ms; shared-pre 1.93 + svscale 2.93 + post ind 3.00/fused 1.33 -> TOTAL ind 30.37ms fused 19.76ms (51 tok/s fused).
- BF16 ref: 38.7 ms/tok (exp101 measured). Gate <=7.5ms fused.

- resources V1 T32LDS fp16: VGPRs 25, SGPRs 13, priv 0, spill 0, occ~16.
- resources V2L14 T32LDS fp16: VGPRs 92, SGPRs 21, priv 0, spill 0, occ~16.
- resources V2L14 T32g fp16: VGPRs 105, SGPRs 45, priv 0, spill 0, occ~14.
- resources V4 T32LDS fp16: VGPRs 26, SGPRs 13, priv 0, spill 0, occ~16.
- resources V4 T32g fp16: VGPRs 100, SGPRs 14, priv 0, spill 0, occ~15.
- resources V2L16ICDF T32LDS fp16: VGPRs 93, SGPRs 25, priv 0, spill 0, occ~16.

### Step 3 — 6-module quality (mean3 dB vs EXL3)

| module | v95 | Sym1024(exp101) | Emp(exp102) | V2-L14 iter0->post | V4 iter0->post |
|---|---:|---:|---:|---:|---:|
| L0.q | -0.19 | -1.71 | -1.20 | -0.56->-0.34 | -0.57->-0.41 |
| L1.q | -0.03 | -1.76 | -1.80 | -0.95->-1.18 | -0.97->-1.32 |
| L1.gate | +1.19 | -1.00 | -0.33 | -5.15->-0.57 | -4.92->-0.61 |
| L1.down | +4.44 | +2.94 | +2.95 | +3.81->+4.01 | +3.79->+3.94 |
| L21.v | -0.39 | -1.39 | -0.69 | -1.08->-1.06 | -1.18->-1.17 |
| L35.down | +0.05 | -1.06 | -0.33 | -0.69->-0.79 | -0.81->-0.97 |
- V2-L14-ICDF: 6-mod avg mean3 +0.014 dB, beats EXL3 1/6, mean solve 204.9s, max RMS 0.3306, biterr max 2.4e-07.
- V4-L16-Sym4: 6-mod avg mean3 -0.091 dB, beats EXL3 1/6, mean solve 297.7s, max RMS 0.3269, biterr max 2.4e-07.

| module | run | dWT2 | dC4 | dOOD3 | RMS | BCD_s | solve_s |
|---|---|---:|---:|---:|---:|---:|---:|
| L0.q | V2-L14-ICDF | -0.12 | -0.47 | -0.43 | 0.3057 | 19.4 | 62.3 |
| L0.q | V4-L16-Sym4 | -0.19 | -0.55 | -0.51 | 0.3098 | 28.2 | 85.1 |
| L1.q | V2-L14-ICDF | -1.17 | -1.25 | -1.11 | 0.3135 | 77.3 | 134.9 |
| L1.q | V4-L16-Sym4 | -1.31 | -1.40 | -1.26 | 0.3175 | 113.3 | 190.3 |
| L1.gate | V2-L14-ICDF | -0.54 | -0.71 | -0.46 | 0.3026 | 228.0 | 333.0 |
| L1.gate | V4-L16-Sym4 | -0.58 | -0.74 | -0.51 | 0.3067 | 337.0 | 477.2 |
| L1.down | V2-L14-ICDF | +3.71 | +4.15 | +4.18 | 0.3306 | 58.0 | 312.7 |
| L1.down | V4-L16-Sym4 | +3.65 | +4.08 | +4.10 | 0.3269 | 84.8 | 489.2 |
| L21.v | V2-L14-ICDF | -1.20 | -1.07 | -0.91 | 0.2871 | 20.2 | 38.9 |
| L21.v | V4-L16-Sym4 | -1.31 | -1.17 | -1.02 | 0.2909 | 28.7 | 53.1 |
| L35.down | V2-L14-ICDF | -0.46 | -0.95 | -0.96 | 0.3059 | 232.3 | 347.8 |
| L35.down | V4-L16-Sym4 | -0.61 | -1.13 | -1.17 | 0.3106 | 339.7 | 491.5 |
