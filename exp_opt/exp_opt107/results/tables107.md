### Step 0 — forensic prints

- exp106 HIP-graph 226.5us was ONE down projection (pre2+GEMV SK1), not a full layer; full-layer SK1 sum ~515us (exp106 rows). exp105 2DLUT 290GB/s GateUp was SK4-best-config; exp106 NH2D SK8 down 250GB/s -- config choice (SK8 vs SK1) + emit (hash vs NH index) explains the gap, decomposition is launch-config, not fundamentally different kernels. exp107 Par-v2/v3 benches therefore report per-SK bests.

### Step 1a — zero-hash G_test (4096x4096 seed123)

| config | SQNR dB | RMS % | LUT KB | Viterbi ms |
|---|---:|---:|---:|---:|
| 1Mul_2C1B | 10.859 | 28.645 | 16.0 | 14664.5 |
| 1Mul_9E37 | 10.888 | 28.548 | 16.0 | 14685.7 |
| 1Mul_45D9 | 10.884 | 28.563 | 16.0 | 14688.1 |
| Ref2DLUT_hash_L16 | 11.466 | 26.711 | 16.0 | - |
| RefICDF_L14 | 11.466 | 26.713 | 0.5 | - |
| NH2D (exp106, kmeans LUT) | 10.077 | 31.34 | 16.0 | 14632 (torch) |
| NH4D (exp106) | 10.140 | 31.12 | 16.0 | 10783 (torch) |
- 1Mul drops 0.58dB vs mul+xor ref (11.466) > 0.05dB fallback threshold -> winner emission = mul+xor hash (exp103 2DLUT emit at L=10). NH* for modules = V2-L10-2DLUTH.

### Step 1b — Col256-Par-v3 kernels (median us / eff GB/s; direct prev-load path)

| shape | 2DLUTH W8SK1 | 2DLUTH W8SK4 | 2DLUTH W8SK8 | NH2D W8SK1 | Raw W8SK1 | BF16 |
|---|---:|---:|---:|---:|---:|---:|
| q | 406.3/10.3 | 85.5/49.0 | 34.0/123.5 | 83.8/50.1 | 141.4/29.7 | 37.4/- |
| k | 185.8/5.6 | 35.5/29.5 | 25.4/41.3 | 83.7/12.5 | 124.7/8.4 | 27.0/- |
| gate | 184.3/68.3 | 72.4/173.8 | 63.7/197.5 | 78.1/161.1 | 249.9/50.4 | 170.7/- |
| down | 438.5/28.7 | 80.1/157.1 | 64.8/194.2 | 199.4/63.1 | 344.0/36.6 | 168.1/- |
| QKV | 186.7/33.7 | 46.7/134.7 | 43.9/143.2 | 83.9/75.0 | 153.3/41.0 | 63.3/- |
| O | 332.1/12.6 | 35.6/117.8 | 31.5/133.1 | 171.6/24.4 | 289.0/14.5 | 45.2/- |
| GateUp | 233.5/107.8 | 112.1/224.5 | 111.0/226.8 | 89.1/282.4 | 405.3/62.1 | 326.5/- |
- 2DLUTH: fused GEMV 9.04ms + shared-pre2 1.61ms = TOTAL 10.66 ms/tok (94 tok/s).
- NH2D: fused GEMV 7.37ms + shared-pre2 1.61ms = TOTAL 8.98 ms/tok (111 tok/s).
- Raw64K: fused GEMV 29.36ms + shared-pre2 1.61ms = TOTAL 30.97 ms/tok (32 tok/s).
- HIP-graph: failed (Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CP).
- HIP-graph one-layer (pre2+QKV+O+GateUp+pre2+Down SK1): 1155.0us/layer -> 41.58ms/36 layers (raw-stream SK1 sum is higher; graph removes launch overhead only).
- BF16 fused projection (measured): 21.7 ms/tok (true 252-count BF16 = 24.26ms).
- resources NH2D W8SK1 direct: VGPRs 92, SGPRs 23, priv 0, spill 0, occ~16.
- resources 2DLUTH W8SK1 direct: VGPRs 92, SGPRs 25, priv 0, spill 0, occ~16.
- resources 2DLUTH W8SK4: VGPRs 66, SGPRs 22, priv 0, spill 0, occ~16.
- resources Raw W8SK1 direct: VGPRs 92, SGPRs 23, priv 0, spill 0, occ~16.

### Step 2 — batched-BCD quality (6 modules, mean3 dB vs EXL3)

- Bld sweep model.layers.1.mlp.gate_proj: Bld=1 iter0_dWT2 -6.202 iter0_s 2.7 (Bld>=2 Jacobi diverges -- exact GS Bld=1 locked).
- Bld sweep model.layers.1.mlp.gate_proj: Bld=2 iter0_dWT2 -46.940 iter0_s 28.4 (Bld>=2 Jacobi diverges -- exact GS Bld=1 locked).
- Bld sweep model.layers.1.mlp.gate_proj: Bld=4 iter0_dWT2 -44.381 iter0_s 22.1 (Bld>=2 Jacobi diverges -- exact GS Bld=1 locked).
- Bld sweep model.layers.1.mlp.gate_proj: Bld=8 iter0_dWT2 -43.265 iter0_s 21.3 (Bld>=2 Jacobi diverges -- exact GS Bld=1 locked).
- Bld sweep model.layers.1.mlp.down_proj: Bld=1 iter0_dWT2 +3.330 iter0_s 27.3 (Bld>=2 Jacobi diverges -- exact GS Bld=1 locked).
- Bld sweep model.layers.1.mlp.down_proj: Bld=2 iter0_dWT2 -23.486 iter0_s 40.1 (Bld>=2 Jacobi diverges -- exact GS Bld=1 locked).
- Bld sweep model.layers.1.mlp.down_proj: Bld=4 iter0_dWT2 -21.349 iter0_s 26.3 (Bld>=2 Jacobi diverges -- exact GS Bld=1 locked).
- Bld sweep model.layers.1.mlp.down_proj: Bld=8 iter0_dWT2 -20.658 iter0_s 25.3 (Bld>=2 Jacobi diverges -- exact GS Bld=1 locked).
| module | v95 | 2DLUTH iter0->post | NH4D iter0->post |
|---|---:|---:|---:|
| L0.q | -0.19 | -0.67->-0.29 | -3.06->-2.50 |
| L1.q | -0.03 | -1.04->-0.32 | -3.81->-2.79 |
| L1.gate | +1.19 | -6.09->+0.20 | -14.01->-4.64 |
| L1.down | +4.44 | +3.53->+3.97 | +1.46->+1.46 |
| L21.v | -0.39 | -0.64->-0.60 | -2.03->-2.02 |
| L35.down | +0.05 | -0.18->-0.13 | -2.55->-2.55 |
- 2DLUTH_P2B16: 6-mod avg mean3 +0.472 dB, beats EXL3 2/6, mean solve 16.7s, max RMS 0.3262, biterr max 0.0e+00.
- NH4D_P2B16: 6-mod avg mean3 -2.176 dB, beats EXL3 1/6, mean solve 213.6s, max RMS 0.3495, biterr max 1.6e+00.
- sweep L1.gate 2DLUTH_P4aB16: mean3 +0.204 (iter0 -6.091) rms 0.3095 solve 9.7s
- sweep L1.gate 2DLUTH_P6B16: mean3 +0.204 (iter0 -6.091) rms 0.3095 solve 9.8s
- sweep L1.gate 2DLUTH_P6_mult108: mean3 +0.308 (iter0 -5.641) rms 0.3093 solve 9.5s
- sweep L1.down 2DLUTH_P4aB16: mean3 +3.972 (iter0 +3.530) rms 0.3262 solve 48.4s

| module | run | dWT2 | dC4 | dOOD3 | RMS | BCD_s | solve_s |
|---|---|---:|---:|---:|---:|---:|---:|
| L0.q | 2DLUTH_P2B16 | -0.05 | -0.43 | -0.39 | 0.3118 | 0.6 | 6.1 |
| L0.q | NH4D_P2B16 | -2.34 | -2.60 | -2.57 | 0.3301 | 6.1 | 117.3 |
| L1.q | 2DLUTH_P2B16 | -0.24 | -0.41 | -0.31 | 0.3196 | 0.6 | 5.7 |
| L1.q | NH4D_P2B16 | -2.75 | -2.88 | -2.75 | 0.334 | 6.1 | 131.1 |
| L1.gate | 2DLUTH_P2B16 | +0.29 | +0.04 | +0.29 | 0.3095 | 1.8 | 9.6 |
| L1.gate | NH4D_P2B16 | -4.64 | -4.75 | -4.53 | 0.3307 | 17.6 | 190.7 |
| L1.down | 2DLUTH_P2B16 | +3.76 | +4.11 | +4.05 | 0.3262 | 2.5 | 48.3 |
| L1.down | NH4D_P2B16 | +1.27 | +1.60 | +1.50 | 0.3495 | 19.0 | 406.2 |
| L21.v | 2DLUTH_P2B16 | -0.74 | -0.56 | -0.49 | 0.2919 | 0.2 | 4.2 |
| L21.v | NH4D_P2B16 | -2.21 | -2.01 | -1.85 | 0.3264 | 1.3 | 71.0 |
| L35.down | 2DLUTH_P2B16 | +0.04 | -0.28 | -0.16 | 0.3126 | 2.5 | 26.4 |
| L35.down | NH4D_P2B16 | -2.20 | -2.81 | -2.66 | 0.3262 | 18.9 | 365.4 |
