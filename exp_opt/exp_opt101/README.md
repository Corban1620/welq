# exp101 — Phase 2E: WELQ-Sym8 sign-symmetric VQ + fp16 v_dot2 kernels + 6-module quality proof

ALL tables generated programmatically from exp101/results/*.jsonl ONLY (scripts/make_tables101.py).
welq_sphere_v95.pt UNCHANGED (md5 d61571d4b6bd044944ffb57624b7d65d before/after).

## Verdict
- **Step 1**: Sym8-1024 = 10.480 dB / 29.92% RMS on G_test (Sym8-256 10.231, Sym8-512
  10.426; E8P_exact16 brute-force = 10.380, +0.62 dB over exp100 clipped 9.757).
  Screening exactness verified (0 mismatches / 4096). Pack roundtrips bit_error 0.0.
  **G_test sub-gate FAILS marginally** (bar >=10.50 dB / RMS<=29.8%; got 10.480/29.92).
- **Step 2**: Kernels parity PASS (fp32-x: cos~1.0 rel~4e-7; fp16-x: cos~1.0 rel 2.1e-4,
  maxdiff 0.09-0.25 absolute on O(100) outputs -- rel gates: fp16x rel_L2 2.1e-4 exceeds
  ticket 1e-4 bar, fp32x passes all). Speeds: down 39.4-40.9 us (300-319 GB/s), gate
  38.0-38.8 us (325-331 GB/s) -- **>=280 GB/s gate PASS** on gate/down. Projection
  9.0-9.1 ms/tok vs <=7.5 ms gate **FAIL** (but 4.3x BF16, 14x vs exp99 Dk9).
  VGPRs<=64: only U1/U2/U4 variants (28/38/62); fastest U8 = 97-103 (0 spills, priv 0).
- **Step 3**: **Quality gate FAILS**. Sym8-1024 6-module mean3 average -0.664 dB vs
  EXL3 (1/6 modules positive: L1 down +2.94 mean3); v95 remains far ahead (L1 down
  +4.44). Sym8-256 worse (-1.053). E8P control also negative on L1q/L1down mean3.
  BCD_s: Sym8-256 mean 1.91 s (pass), Sym8-1024 mean 4.05 s (down 7.5 s exceeds 4 s).
  RMS max 0.345-0.351 (exceeds 33.5% on some modules).

Root cause: iid-Gaussian-trained VQ matches Sphere8 on G_test but not on real
heavy-tailed/spiky weight blocks; Sphere8's shell-shaped lattice + LDLQ/BCD against
real Hessians wins where it matters. The fp16 dot2 kernel is a genuine hardware asset
(memory-bound decode at ~320 GB/s, 9 ms/tok class); pairing it with a Sphere8-class
codebook (not iid VQ) is the open lever. exp102 gate NOT triggered under dual-gate terms.

Tables:

### Step 1 — G_test (4096x4096 seed123; templates fp16, exact-NN encode)

| config | SQNR dB | RMS % | beta* | LUT KB | exact-NN verify | pack roundtrip |
|---|---:|---:|---:|---:|---|---|
| E8P_exact16 | 10.38 | 30.268 | 0.9635 | 4.0 | brute-force GEMM (65536) | bit_error - |
| Sym8-256 | 10.231 | 30.794 | 1.0 | 4.0 | brute-force GEMM (65536) | bit_error 0.0 |
| Sym8-512 | 10.426 | 30.108 | 1.0 | 8.0 | 0 code / 0 sign mismatches / 4096 | bit_error 0.0 |
| Sym8-1024 | 10.48 | 29.921 | 1.0 | 16.0 | 0 code / 0 sign mismatches / 4096 | bit_error 0.0 |
| Sphere8 K32 (exp77 B0 ref) | 10.353 | ~31.9 | - | - | - | - |
Sym8* = Sym8-1024 (10.480 dB). E8P exact-NN 10.380 vs exp100 clipped 9.757 (+0.62 dB).

### Step 2 — cold-cache Sym8 kernels (median us / eff GB/s)

| shape | load | Sym256 T32U8g | Sym256 T16U8g | Sym1024 T32U8g | Sym1024 T16U8g | Sym T32U2g | Sym T32U8fp32x | BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q | 15.7/266.8 | 21.3/196.7 | 21.9/191.7 | 21.0/199.7 | 21.8/192.8 | - | 26.6/157.4 | 55.6/- |
| k | 12.0/87.4 | 10.9/96.0 | 10.8/97.1 | 10.7/97.8 | 11.0/95.3 | - | 11.7/89.8 | 28.0/- |
| gate | 28.8/436.9 | 38.7/325.3 | 38.0/331.5 | 40.2/313.3 | 38.8/324.6 | 43.5/289.1 | 51.1/246.3 | 169.5/- |
| down | 37.6/334.3 | 39.4/319.4 | 39.7/317.1 | 41.9/300.2 | 40.9/307.5 | 44.9/280.1 | 54.2/232.3 | 167.6/- |

- parity Sym8-256_fp16x: worst cos 0.99999982, worst rel_L2 2.11e-04, worst maxdiff 2.32e-01
- parity Sym8-1024_fp16x: worst cos 0.99999994, worst rel_L2 2.12e-04, worst maxdiff 2.51e-01
- parity Sym8-256_fp32x: worst cos 0.99999970, worst rel_L2 4.44e-07, worst maxdiff 1.83e-04
- parity Sym8-1024_fp32x: worst cos 0.99999994, worst rel_L2 4.47e-07, worst maxdiff 2.90e-04

| kernel | VGPRs | SGPRs | priv | spill | occ~ |
|---|---:|---:|---:|---:|---:|
| mode1 T32 g xfp16 K256 L0 U8 | 97 | 14 | 0 | 0 | 15 |
| mode1 T32 g xfp16 K1024 L0 U8 | 103 | 14 | 0 | 0 | 14 |
| mode1 T32 LDS xfp16 K256 L0 U8 | 87 | 12 | 0 | 0 | 16 |
| mode1 T32 g xfp16 K256 L0 U2 | 38 | 16 | 0 | 0 | 16 |
| mode1 T32 g xfp16 K256 L0 U1 | 28 | 16 | 0 | 0 | 16 |
| mode1 T32 g xfp16 K256 L0 U4 | 62 | 16 | 0 | 0 | 16 |
| mode0 T32 g xfp16 K256 L0 U8 | 9 | 11 | 0 | 0 | 16 |
| mode1 T32 g xfp32 K256 L0 U8 | 100 | 16 | 0 | 0 | 15 |
252-layer projection Sym8-256 (best config/shape): 9.0 ms/tok (110.9 tok/s linear-only).
252-layer projection Sym8-1024 (Sym8*) (best config/shape): 9.1 ms/tok (109.5 tok/s linear-only).
BF16 projection: 36.5 ms/tok. exp100 Prefix8 ref: 15.5 ms; exp99 Dk9 ref: 128.6 ms (source-labeled).

### Step 3 — 6-module quality (Delta SQNR dB vs EXL3; mean3 = WT2/C4/OOD3 mean)

| module | run | dWT2 | dC4 | dOOD3 | mean3 | RMS | BCD_s | Delta* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| L0.q | v95 | +0.132 | -0.403 | -0.298 | -0.190 | 0.3265 | - | - |
| L0.q | Sym8-1024 | -1.481 | -1.834 | -1.825 | -1.713 | 0.3253 | 1.99 | 1.15 |
| L0.q | Sym8-256 | -1.759 | -2.107 | -2.093 | -1.986 | 0.3353 | 0.88 | 1.15 |
| L1.down | v95 | +4.177 | +4.588 | +4.561 | +4.442 | 0.3326 | - | - |
| L1.down | Sym8-1024 | +2.737 | +3.060 | +3.021 | +2.939 | 0.345 | 7.5 | 1.075 |
| L1.down | Sym8-256 | +2.290 | +2.610 | +2.565 | +2.488 | 0.3508 | 3.8 | 1.075 |
| L1.down | E8P_exact16 | +2.599 | +2.893 | +2.873 | +2.788 | 0.3477 | 130.2 | 1.0 |
| L1.gate | v95 | +1.390 | +1.000 | +1.188 | +1.193 | 0.3224 | - | - |
| L1.gate | Sym8-1024 | -0.880 | -1.171 | -0.962 | -1.004 | 0.3265 | 3.92 | 1.15 |
| L1.gate | Sym8-256 | -1.281 | -1.569 | -1.361 | -1.404 | 0.3334 | 1.92 | 1.15 |
| L1.q | v95 | +0.108 | -0.142 | -0.044 | -0.026 | 0.3267 | - | - |
| L1.q | Sym8-1024 | -1.668 | -1.850 | -1.761 | -1.760 | 0.3283 | 2.01 | 1.15 |
| L1.q | Sym8-256 | -1.946 | -2.127 | -2.035 | -2.036 | 0.3383 | 0.75 | 1.15 |
| L1.q | E8P_exact16 | -1.749 | -1.935 | -1.837 | -1.840 | 0.3337 | 33.39 | 1.075 |
| L21.v | v95 | -0.451 | -0.318 | -0.389 | -0.386 | 0.3115 | - | - |
| L21.v | Sym8-1024 | -1.514 | -1.331 | -1.322 | -1.389 | 0.3241 | 1.44 | 0.925 |
| L21.v | Sym8-256 | -1.862 | -1.663 | -1.610 | -1.712 | 0.3286 | 0.34 | 0.925 |
| L35.down | v95 | +0.143 | -0.107 | +0.111 | +0.049 | 0.3215 | - | - |
| L35.down | Sym8-1024 | -0.855 | -1.217 | -1.108 | -1.060 | 0.3264 | 7.47 | 1.0 |
| L35.down | Sym8-256 | -1.399 | -1.821 | -1.785 | -1.668 | 0.3278 | 3.78 | 0.925 |
- Sym8-1024 6-module mean3 average: -0.664 dB; modules beating EXL3 on mean3: 1/6; mean BCD_s 4.05s; max RMS 0.345.
- Sym8-256 6-module mean3 average: -1.053 dB; modules beating EXL3 on mean3: 1/6; mean BCD_s 1.91s; max RMS 0.3508.

Artifacts: scripts/{train101,quant101,gemv101.cu,driver101,step3_101,make_tables101}.py;
results/{train101,driver101,step3_101,audit101}.jsonl + tables101.md; work/sym8_101.pt.
Bugs fixed en route: HIP else-launch braces; launcher N derived from empty fp32 tensor
in fp16 mode (N=0 -> zero output; parity NaN was 0/0); xh2 dtype reinterpret.
Notes: E8P_exact16 in train101 = exp100 templates, brute-force 65536-pt NN (beta*=0.9635).
Sym8-512 screened encode asserted exact vs full parity-corrected search (0/4096).
Module pipeline: InitB LDLQ (Delta* 1D sweep, grid edge 1.15 on q modules) + Sym8-BCD
(screened Top-32 + exact quadratic, monotone guard) + su refit; bit_error 0.0 all runs.
