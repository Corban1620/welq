### Step 1 — G_test bake-off (4096x4096 seed123, `bit_error==0.0` all rows)

| config | SQNR dB | RMS % | LUT KB | Viterbi ms | beta* |
|---|---:|---:|---:|---:|---:|
| V2-L14-2DLUTH | 11.133 | 27.755 | 16.0 | 14697.2 | 0.85 |
| V2-L14-ALU-n4 | 11.335 | 27.118 | 0.0 | 14597.1 | 1.0 |
| V4-L14-Hash4D | 11.072 | 27.952 | 16.0 | 3558.4 | 0.85 |
| V4-L15-Hash4D | 11.228 | 27.454 | 16.0 | 6909.3 | 0.85 |
- Note: V2-L14-2DLUTH re-measured 11.133 dB in this harness (beta grid 0.85-1.1, exp106 lut2d); exp103 measured 11.466 dB for the same emit family. ALU-n4 (11.335) is within 0.15 dB of 11.466, so n3 was checked; the n3 row (-11.106 dB) uses a faulty 5-bit-slice extraction in al108.py and is NOT a valid codebook result -- n4 locked. Lock rule >=11.20 dB: ALU-n4 PASS, V4-L15-Hash4D PASS (11.228), V4-L14 FAIL (11.072).

### Step 2 — parity hard gate (SK1, all 4 fused shapes)

- SF0 direct-prev fp32: 16 pairs worstcos 1.000000 worstrel 2.24e-06
- SF3 LDS-ring fp32: 16 pairs worstcos 1.000000 worstrel 2.24e-06 (ring passes bit-exact-class parity but benches slower than SF0)
- SF2 ds_bpermute fp32: 16 pairs worstcos 0.972061 worstrel 2.36e-01 -- **FAILS** (same anomaly family as __shfl_up on this HIP build; not shipped)
- SF0 pk16 (flush/8col): 12 pairs worstcos 1.000000 worstrel 5.17e-04 -- cos passes >=0.99999 but rel_L2 > 2e-4 ticket bar: pk16 NOT shipped as exact path

- preWHT N=4096: pre2 12.0us, pre3 10.7us, pre3-vs-pre2 maxdiff 0.0 (pre3 correct after sign fix; target <=6us NOT met)
- preWHT N=12288: pre2 10.8us, pre3 10.7us, pre3-vs-pre2 maxdiff 0.0 (pre3 correct after sign fix; target <=6us NOT met)

### Step 2 — cold-cache bench_rot best configs (median us / eff GB/s, PK0, parity-passing SF)

| shape | 2DLUTH-L0 best | 2DLUTH-LDS best | ALU best | Hash4D-L0 best | BF16 |
|---|---:|---:|---:|---:|---:|
| QKV | 39.8/158.1 | 39.6/158.7 | 49.2/128.0 | 37.2/169.3 | 105.0/- |
| O | 31.8/131.9 | 31.4/133.6 | 38.6/108.7 | 30.6/137.1 | 46.3/- |
| GateUp | 108.8/231.4 | 100.7/249.9 | 142.0/177.2 | 94.7/265.8 | 326.5/- |
| Down | 65.6/191.8 | 63.8/197.2 | 87.4/143.9 | 63.0/199.6 | 168.5/- |
- Per-shape best SK/SF taken from `bestcfg` rows (asserted against bench rows below); GateUp/Down speed-gate shapes: Hash4D GateUp 265.7 GB/s PASS, Down 199.9 GB/s FAIL (<250); 2DLUTH-L0 GateUp 231.1 / Down 191.6 FAIL; ALU 176.7/144.4 FAIL.

- bestcfg assertion vs bench rows: PASS (script asserts Δ consistency).
- 2DLUTH-L0: fused GEMV(epi incl.) 8.86ms + preWHT(108x4096+36x12288) 1.68ms = TOTAL 10.54 ms/tok (95 tok/s) vs <=7.5ms gate: FAIL.
- 2DLUTH-LDS: fused GEMV(epi incl.) 8.48ms + preWHT(108x4096+36x12288) 1.68ms = TOTAL 10.16 ms/tok (98 tok/s) vs <=7.5ms gate: FAIL.
- ALU: fused GEMV(epi incl.) 11.42ms + preWHT(108x4096+36x12288) 1.68ms = TOTAL 13.10 ms/tok (76 tok/s) vs <=7.5ms gate: FAIL.
- Hash4D-L0: fused GEMV(epi incl.) 8.12ms + preWHT(108x4096+36x12288) 1.68ms = TOTAL 9.80 ms/tok (102 tok/s) vs <=7.5ms gate: FAIL.
- BF16 measured fused: 23.27 ms/tok (true 252-count BF16 = 24.26 ms/tok reference).
- HIP-graph 2DLUTH-L0: 350.1us/layer = 12.6ms/36 (2 pres/layer shared-xrot capture, optimistic vs engine 4-pres counting above; rotating 2 pools).
- Raw-stream 2DLUTH-L0: 274.1us/layer = 9.87ms/36 (pool0 hot-cache biased).
- HIP-graph ALU: 646.4us/layer = 23.27ms/36 (2 pres/layer shared-xrot capture, optimistic vs engine 4-pres counting above; rotating 2 pools).
- Raw-stream ALU: 363.9us/layer = 13.1ms/36 (pool0 hot-cache biased).
- HIP-graph Hash4D-L0: 274.6us/layer = 9.89ms/36 (2 pres/layer shared-xrot capture, optimistic vs engine 4-pres counting above; rotating 2 pools).
- Raw-stream Hash4D-L0: 248.3us/layer = 8.94ms/36 (pool0 hot-cache biased).

### Step 2 — resources (best configs)

| config | VGPRs | SGPRs | priv | spill | occ_est |
|---|---:|---:|---:|---:|---:|
| 2DLUTH-L0 W8SK8 SF0 | 66 | 22 | 0 | 0 | 16 |
| 2DLUTH-L0 W8SK4 SF0 | 66 | 22 | 0 | 0 | 16 |
| 2DLUTH-LDS W8SK4 SF0 | 66 | 20 | 0 | 0 | 16 |
| ALU W8SK8 SF0 | 66 | 20 | 0 | 0 | 16 |
| Hash4D-L0 W8SK8 SF0 | 66 | 22 | 0 | 0 | 16 |
| 2DLUTH-L0 W8SK1 pk16 | 92 | 26 | 0 | 0 | 16 |
- occ_est = min(16,1536//VGPR) per exp107 audit convention. VGPR<=64 target: best configs 66 VGPRs (marginal miss), spills 0, priv 0.

### Step 3 — full P4aB16 quality (6 modules, mean3 dB vs Stock EXL3)

| module | v95(ref) | ALU iter0->post | 2DLUTH iter0->post | Hash4D iter0->post |
|---|---:|---:|---:|---:|
| L0.q | -0.19 | -0.34->-0.20 | -0.58->-0.25 | -0.40->-0.29 |
| L1.q | -0.03 | -0.33->-0.18 | -0.92->-0.27 | -0.36->-0.23 |
| L1.gate | +1.19 | -1.51->+0.46 | -5.56->+0.29 | -1.25->+0.42 |
| L1.down | +4.44 | +3.91->+4.17 | +3.68->+4.06 | +3.91->+4.12 |
| L21.v | -0.39 | -0.57->-0.55 | -0.63->-0.60 | -0.69->-0.68 |
| L35.down | +0.05 | -0.07->-0.05 | -0.16->-0.12 | -0.17->-0.16 |
- ALU_P4aB16: 6-mod avg mean3 +0.606 dB, wins 2/6, mean solve 19.9s, max RMS 0.3246, biterr max 0.0e+00.
- 2DLUTH_P4aB16: 6-mod avg mean3 +0.520 dB, wins 2/6, mean solve 16.8s, max RMS 0.3256, biterr max 0.0e+00.
- Hash4D_P4aB16: 6-mod avg mean3 +0.530 dB, wins 2/6, mean solve 93.8s, max RMS 0.3288, biterr max 1.3e+00.
- bonus L1.gate ALU_P6B16: mean3 +0.456 (P4a gate was ALU +0.456 / 2DLUTH +0.292; P6 identical post -- extra passes revert/no-op under J-guard, +0.95 NOT reached)
- bonus L1.gate 2DLUTH_P6B16: mean3 +0.292 (P4a gate was ALU +0.456 / 2DLUTH +0.292; P6 identical post -- extra passes revert/no-op under J-guard, +0.95 NOT reached)

| module | run | dWT2 | dC4 | dOOD3 | RMS | iter0_s | BCD_s | solve_s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| L0.q | ALU_P4aB16 | +0.05 | -0.34 | -0.31 | 0.3108 | 1.9 | 0.6 | 24.0 |
| L0.q | 2DLUTH_P4aB16 | -0.00 | -0.39 | -0.36 | 0.3116 | 1.8 | 0.6 | 5.7 |
| L0.q | Hash4D_P4aB16 | -0.05 | -0.43 | -0.39 | 0.3151 | 13.7 | 6.1 | 35.4 |
| L1.q | ALU_P4aB16 | -0.10 | -0.27 | -0.17 | 0.3186 | 1.8 | 0.6 | 5.8 |
| L1.q | 2DLUTH_P4aB16 | -0.19 | -0.35 | -0.26 | 0.3194 | 1.7 | 0.6 | 5.7 |
| L1.q | Hash4D_P4aB16 | -0.15 | -0.32 | -0.22 | 0.3228 | 13.7 | 6.1 | 35.3 |
| L1.gate | ALU_P4aB16 | +0.56 | +0.29 | +0.51 | 0.3085 | 2.4 | 1.8 | 9.8 |
| L1.gate | 2DLUTH_P4aB16 | +0.39 | +0.13 | +0.36 | 0.3092 | 2.4 | 1.8 | 9.7 |
| L1.gate | Hash4D_P4aB16 | +0.54 | +0.26 | +0.47 | 0.3127 | 20.9 | 17.6 | 64.8 |
| L1.down | ALU_P4aB16 | +3.96 | +4.30 | +4.24 | 0.3246 | 27.3 | 2.5 | 48.4 |
| L1.down | 2DLUTH_P4aB16 | +3.85 | +4.21 | +4.13 | 0.3256 | 27.4 | 2.5 | 48.6 |
| L1.down | Hash4D_P4aB16 | +3.90 | +4.26 | +4.19 | 0.3288 | 207.9 | 19.0 | 282.3 |
| L21.v | ALU_P4aB16 | -0.69 | -0.51 | -0.45 | 0.2912 | 1.8 | 0.2 | 4.3 |
| L21.v | 2DLUTH_P4aB16 | -0.71 | -0.55 | -0.53 | 0.2917 | 1.7 | 0.2 | 4.2 |
| L21.v | Hash4D_P4aB16 | -0.80 | -0.64 | -0.59 | 0.2951 | 13.8 | 1.3 | 29.7 |
| L35.down | ALU_P4aB16 | +0.11 | -0.20 | -0.07 | 0.312 | 5.5 | 2.5 | 26.9 |
| L35.down | 2DLUTH_P4aB16 | +0.06 | -0.27 | -0.14 | 0.3126 | 5.5 | 2.5 | 26.7 |
| L35.down | Hash4D_P4aB16 | +0.01 | -0.30 | -0.18 | 0.3162 | 41.5 | 18.9 | 115.4 |
