# exp106 — Phase 2I: locked accounting + zero-hash Col256-Par-v2 kernel + batched-BCD Col256 closure

ALL tables generated programmatically from exp106/results/*.jsonl ONLY (scripts/make_tables106.py);
Step-2 quality = exp104 quantizer runs in exp106/results/step3_106.jsonl.
welq_sphere_v95.pt UNCHANGED (md5 d61571d4b6bd044944ffb57624b7d65d before/after). No 252 sweep.

## Verdict
- **Step 0**: 252-matrix accounting LOCKED (gate/up = 72, not 144). BF16 true
  24.26ms/tok; Sym8-1024 GEMV 6.69ms (exp101 was right; exp102/104 double-counted).
  exp105 2DLUT breakdown + exp104 V2-L14 iter0/BCD split recorded in tables
  (gate gap = BCD-gain deficit +1.84 vs v95 +4.19, not iter0).
- **Step 1 codebooks**: V2-L14-NH2D 10.077dB, V4-L15-NH4D 10.140dB -- direct-index
  zero-hash designs lose ~1.3dB vs hash emit (11.46) due to sign/index coupling;
  >=11.40 gate FAILS. Raw64K (stored hash emit) = 11.464dB diagnostic only (64KB).
- **Step 1 kernel (Par-v2)**: parity PASS (direct prev-lane load; __shfl_up explicit-width
  variant still FAILS parity on this HIP version -- documented anomaly, direct load
  verified bit-exact). Speeds down/gate ~141-176GB/s (hash-free emits still emit-bound);
  fused totals NH2D 8.77ms, NH4D 8.76ms, Raw64K 31.2ms (global LUT) vs <=7.5ms **FAIL**.
  VGPRs 92-122 (>64 FAIL), 0 spills. Pre-WHT2 10.9us. HIP-graph capture works
  (226.5us/layer-seq down vs raw parts -- launch overhead only).
- **Step 2 quality (batched BCD)**: NH2D avg -2.48dB, NH4D -2.18dB (zero-hash cost);
  Raw64K_P2B64 avg -0.220dB but with L1gate divergence (-5.69, Jacobi B64 overshoot
  on spike module despite J-guard; B16 sweeps recover gate +0.746, down +4.678).
  exp104 ICDF Col256 remains best quality (+0.734). Solve: Raw64K mean 16.0s
  (gate/down sweeps 9.6-49.8s) vs <=15s gate borderline FAIL; NH4D 212s FAIL.
  **Quality gate FAILS**; exp107 not unlocked.

Tables:

### Step 0 — forensic prints (exp105 2DLUT + exp104 V2-L14 breakdown)

- 2DLUT QKV: best V2-L14-2DLUT_W8SK4 40.6us 155.0GB/s epiSK4 9.2us
- 2DLUT O: best V2-L14-2DLUT_W8SK8 32.4us 129.3GB/s epiSK4 9.2us
- 2DLUT GateUp: best V2-L14-2DLUT_W8SK4 86.8us 290.1GB/s epiSK4 8.9us
- 2DLUT q: best V2-L14-2DLUT_W8SK8 32.6us 128.8GB/s epiSK4 9.6us
- 2DLUT k: best V2-L14-2DLUT_W8SK8 23.6us 44.5GB/s epiSK4 9.7us
- 2DLUT gate: best V2-L14-2DLUT_W8SK8 53.7us 234.2GB/s epiSK4 8.7us
- 2DLUT down: best V2-L14-2DLUT_W8SK8 55.0us 228.6GB/s epiSK4 8.6us
- preWHT N=4096: old 13.4us pre2 10.8us
- preWHT N=12288: old 13.5us pre2 10.8us
- preWHT N=4096: old 13.4us pre2 10.8us
- preWHT N=12288: old 13.5us pre2 10.8us
- exp104 V2L14 model.layers.0.self_attn.q_proj: iter0 -0.240 post -0.097 gain +0.143 rms 0.307 iter0_s 18.4 bcd_s 20.4
- exp104 V2L14 model.layers.1.self_attn.q_proj: iter0 -0.222 post -0.070 gain +0.152 rms 0.3145 iter0_s 18.3 bcd_s 20.2
- exp104 V2L14 model.layers.1.mlp.gate_proj: iter0 -1.347 post +0.492 gain +1.839 rms 0.3046 iter0_s 18.9 bcd_s 25.1
- exp104 V2L14 model.layers.1.mlp.down_proj: iter0 +4.181 post +4.447 gain +0.266 rms 0.3309 iter0_s 219.5 bcd_s 72.3
- exp104 V2L14 model.layers.21.self_attn.v_proj: iter0 -0.469 post -0.447 gain +0.022 rms 0.2873 iter0_s 18.0 bcd_s 18.5
- exp104 V2L14 model.layers.35.mlp.down_proj: iter0 +0.056 post +0.080 gain +0.024 rms 0.3078 iter0_s 54.7 bcd_s 71.5
- L1 gate: iter0 -1.35 -> post +0.49 (BCD gain +1.84 vs v95 +4.19): gap is BCD-gain deficit, not iter0. Wall split (6-mod totals): iter0 348s, BCD 228s.

### Step 1a — zero-hash G_test (4096x4096 seed123)

| config | SQNR dB | RMS % | LUT KB | Viterbi ms |
|---|---:|---:|---:|---:|
| V2-L14-NH2D | 10.077 | 31.344 | 16.0 | 14632.4 |
| V4-L15-NH4D | 10.14 | 31.116 | 16.0 | 10783.5 |
| V2-L14-Raw64K | 11.464 | 26.717 | 64.0 | 14641.8 |
| V2-L14-ICDF hash (exp103 ref) | 11.464 | 26.7 | 0.5 | 11368 (torch) |
- NH2D/NH4D direct-index lose ~1.3dB vs hash emit (sign/index constraint coupling); Raw64K (stored hash emit) preserves 11.464 but 64KB LUT (diagnostic).

### Step 1b — Col256-Par-v2 kernels (median us / eff GB/s; direct prev-load path)

| shape | NH2D W8SK1 | NH2D W8SK8 | NH4D W8SK1 | Raw64K W8SK1 | BF16 |
|---|---:|---:|---:|---:|---:|
| q | 170.7/24.6 | 29.5/142.3 | 83.4/50.3 | 142.3/29.5 | 76.9/- |
| k | 78.9/13.3 | 24.0/43.7 | 78.6/13.3 | 124.0/8.5 | 26.8/- |
| gate | 74.7/168.4 | 51.4/244.8 | 76.3/165.0 | 232.1/54.2 | 170.2/- |
| down | 195.6/64.3 | 50.2/250.7 | 198.7/63.3 | 321.6/39.1 | 168.3/- |
| QKV | 83.9/75.0 | 37.1/169.7 | 83.3/75.5 | 155.2/40.5 | 62.8/- |
| O | 73.1/57.4 | 27.5/152.6 | 167.9/25.0 | 314.9/13.3 | 45.1/- |
| GateUp | 87.3/288.2 | 87.0/289.4 | 89.8/280.1 | 410.7/61.3 | 326.5/- |
- parity (direct-load path, 21 pairs): worst cos 0.99999958, worst rel_L2 6.06e-04. (__shfl_up explicit-width variant FAILS parity cos~0.98 on this HIP version -- direct prev-lane load used instead, verified bit-exact.)
- NH2D: fused GEMV 7.20ms + shared-pre2 1.57ms = TOTAL 8.77 ms/tok (114 tok/s).
- NH4D: fused GEMV 7.19ms + shared-pre2 1.57ms = TOTAL 8.76 ms/tok (114 tok/s).
- Raw64K: fused GEMV 29.65ms + shared-pre2 1.57ms = TOTAL 31.22 ms/tok (32 tok/s).
- HIP-graph one-layer seq (down pre2+GEMV): 226.5us vs raw-stream sum of parts (see jsonl).
- BF16 fused projection (measured): 21.7 ms/tok (ticket true BF16 24.26ms).
- resources NH2D W8SK1 direct: VGPRs 92, SGPRs 23, priv 0, spill 0, occ~16.
- resources NH4D W8SK1 direct: VGPRs 92, SGPRs 21, priv 0, spill 0, occ~16.
- resources Raw W8SK1 direct: VGPRs 92, SGPRs 23, priv 0, spill 0, occ~16.

### Step 2 — batched-BCD quality (6 modules, mean3 dB vs EXL3)

| module | v95 | NH2D iter0->post | Raw64K iter0->post | NH4D iter0->post |
|---|---:|---:|---:|---:|
| L0.q | -0.19 | -3.79->-2.71 | -0.11->-0.02 | -3.06->-2.50 |
| L1.q | -0.03 | -4.57->-3.04 | -0.08->+0.04 | -3.81->-2.79 |
| L1.gate | +1.19 | -16.17->-4.94 | -0.94->-5.69 | -14.01->-4.66 |
| L1.down | +4.44 | +0.81->+0.81 | +4.51->+4.68 | +1.46->+1.46 |
| L21.v | -0.39 | -2.21->-2.16 | -0.41->-0.40 | -2.03->-2.02 |
| L35.down | +0.05 | -2.82->-2.83 | +0.07->+0.07 | -2.55->-2.55 |
- NH2D_P2B64: 6-mod avg mean3 -2.478 dB, beats EXL3 1/6, mean solve 33.9s, max RMS 0.3514, biterr max 0.0e+00.
- Raw64K_P2B64: 6-mod avg mean3 -0.220 dB, beats EXL3 3/6, mean solve 15.6s, max RMS 0.3297, biterr max 2.6e+00.
- NH4D_P2B64: 6-mod avg mean3 -2.179 dB, beats EXL3 1/6, mean solve 212.4s, max RMS 0.3495, biterr max 1.7e+00.
- sweep L1.gate Raw64K_P4aB16: mean3 +0.746 (iter0 -0.943) rms 0.3043 solve 9.6s
- sweep L1.gate Raw64K_P2B16: mean3 +0.746 (iter0 -0.943) rms 0.3043 solve 9.5s
- sweep L1.down Raw64K_P4aB16: mean3 +4.678 (iter0 +4.511) rms 0.3297 solve 42.9s
- sweep L1.down Raw64K_P2B16: mean3 +4.678 (iter0 +4.511) rms 0.3297 solve 42.5s
- sweep L1.gate Raw64K_mult108: mean3 -9.081 (iter0 -1.723) rms 0.3088 solve 10.8s
- sweep L1.gate Raw64K_mult114: mean3 -5.075 (iter0 -1.305) rms 0.306 solve 10.9s

| module | run | dWT2 | dC4 | dOOD3 | RMS | BCD_s | solve_s |
|---|---|---:|---:|---:|---:|---:|---:|
| L0.q | NH2D_P2B64 | -2.53 | -2.81 | -2.78 | 0.3335 | 0.5 | 28.2 |
| L0.q | Raw64K_P2B64 | +0.23 | -0.16 | -0.13 | 0.3068 | 0.5 | 5.6 |
| L0.q | NH4D_P2B64 | -2.34 | -2.60 | -2.57 | 0.3301 | 5.7 | 116.7 |
| L1.q | NH2D_P2B64 | -3.00 | -3.12 | -3.00 | 0.3374 | 0.5 | 17.9 |
| L1.q | Raw64K_P2B64 | +0.12 | -0.05 | +0.05 | 0.3145 | 0.5 | 5.7 |
| L1.q | NH4D_P2B64 | -2.75 | -2.88 | -2.75 | 0.334 | 5.7 | 130.4 |
| L1.gate | NH2D_P2B64 | -4.94 | -5.04 | -4.83 | 0.3336 | 1.5 | 26.6 |
| L1.gate | Raw64K_P2B64 | -5.86 | -5.81 | -5.39 | 0.3047 | 2.9 | 10.9 |
| L1.gate | NH4D_P2B64 | -4.66 | -4.77 | -4.55 | 0.3307 | 17.2 | 189.8 |
| L1.down | NH2D_P2B64 | +0.62 | +0.96 | +0.86 | 0.3514 | 1.6 | 63.2 |
| L1.down | Raw64K_P2B64 | +4.45 | +4.82 | +4.76 | 0.3297 | 1.6 | 41.6 |
| L1.down | NH4D_P2B64 | +1.27 | +1.60 | +1.50 | 0.3495 | 17.4 | 403.9 |
| L21.v | NH2D_P2B64 | -2.35 | -2.15 | -1.99 | 0.329 | 0.1 | 9.2 |
| L21.v | Raw64K_P2B64 | -0.54 | -0.37 | -0.29 | 0.2872 | 0.1 | 4.1 |
| L21.v | NH4D_P2B64 | -2.21 | -2.01 | -1.85 | 0.3264 | 1.5 | 71.0 |
| L35.down | NH2D_P2B64 | -2.40 | -3.06 | -3.04 | 0.3272 | 1.6 | 58.0 |
| L35.down | Raw64K_P2B64 | +0.24 | -0.07 | +0.06 | 0.3085 | 1.6 | 25.5 |
| L35.down | NH4D_P2B64 | -2.20 | -2.81 | -2.66 | 0.3262 | 17.4 | 362.7 |

Artifacts: scripts/{nh106,enc106.cu,quant106,step3_106,gemv106.cu,kernel106,make_tables106}.py;
results/{step0_106,nh106,step3_106,kernel106,audit106}.jsonl + tables106.md.
Bugs fixed en route: HIP else-launch braces; butterfly sign (other-u); extract_bits
off>=64; L<k DP predecessor enumeration (NH4D); weighted-cost broadcast [B,1,1];
batched-BCD Pc assembly permute; __shfl_up anomaly (direct prev-lane load fallback).
Notes: B64 Jacobi BCD diverges on L1 gate (spike overshoot) -- B16 sweeps are the
reliable batched config (+0.746 gate). Raw64K kernel uses global L2 LUT (64KB).
