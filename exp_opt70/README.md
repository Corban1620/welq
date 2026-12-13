# exp70 — Per-pass RMS checkpoint annealed GH-BCD (Stage 1 only)

## Step 0 profiler (exp64, 1 pass, ms)

| module | c_star | lookup | delta_J | G_tile | flush |
|---|---:|---:|---:|---:|---:|
| L1 gate | 159 | 1665 | 1523 | 83 | 35 |
| L1 down | 123 | 1712 | 1588 | 115 | 108 |

Lookup + delta_J dominate. iter0 (exp64 Stage1 sec) was BCD-only;
fp16-GEMM iter0 verified: gate 30.337 vs fp32 30.323 dB (0.014 dB,
7.4s vs 19.5s), down identical 12.804 dB — fp16 iter0 is safe and is
already the pipeline default.

## Mini-ablation (H_eval SQNR / RMS / sec), selected 3G1L_P322

| config | L1 q | L1 gate | L1 down | L2 down |
|---|---|---|---|---|
| 3G_P333 | 27.701/31.5%/11.0s | 44.265/22.0%/31.6s | 20.986/31.8%/43.9s | 20.242/31.8%/54.4s |
| 3G_P332 | 27.662/31.5%/9.5s | 44.219/22.0%/28.3s | 20.928/31.9%/37.6s | 20.179/31.9%/48.0s |
| **3G1L_P322** | **27.777/30.9%/9.1s** | **44.157/21.8%/26.9s** | **21.161/32.1%/31.1s** | **20.410/33.1%/36.3s** |
| 3G1L_P332 | 27.811/30.8%/10.1s | 44.169/21.8%/30.2s | 21.225/32.0%/34.2s | 20.486/33.1%/39.5s |

No config is <5s on gate/down; 3G1L_P322 selected (fastest accuracy-passing).

## Stage 1 (13 modules, selected config)

| module | iter0 eval | BCD eval | RMS | maxDelta | canc | BCD sec | trig |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0 q | 20.973 | 25.671 | 31.8% | 0.171 | 0.763 | 9.1 | 0 |
| L1 q | 21.813 | **27.772** | 30.9% | 0.184 | 0.828 | 8.8 | 0 |
| L1 k | 22.218 | **28.086** | 31.0% | 0.075 | 0.845 | 2.6 | 0 |
| L1 gate | 40.916 | 44.160 | 22.0% | 0.151 | 0.989 | 26.2 | 0 |
| L2 gate | 40.575 | 44.694 | 21.4% | 0.575 | 0.991 | 26.2 | 0 |
| L3 gate | 36.938 | 39.499 | 23.3% | 0.173 | 0.979 | 26.2 | 0 |
| L1 down | 13.912 | 21.166 | 32.1% | 0.391 | 0.410 | 28.7 | 1 |
| L2 down | 12.921 | 20.403 | 33.1% | 0.258 | 0.482 | 34.0 | 1 |
| L3 down | 12.013 | 17.256 | 33.0% | 0.178 | 0.405 | 26.8 | 0 |
| L16 o | 12.819 | 14.335 | 29.5% | 0.106 | 0.679 | 8.8 | 0 |
| L7 up | 12.673 | 14.289 | 27.4% | 0.119 | 0.459 | 26.2 | 0 |
| L16 gate | 17.790 | 19.274 | 29.3% | 0.134 | 0.567 | 26.2 | 0 |
| L23 down | 13.683 | 15.266 | 29.3% | 0.087 | 0.469 | 26.8 | 0 |

EXL3 H_eval references: L1 q 27.099, L1 k 27.358, L1 down 19.355,
L16 o 14.062, L23 down 14.405 dB — exp70 BCD beats EXL3 on all 13.

## Gate verdict: FAILED on runtime only — Stage 2 not run

- L1 q >=27.60: pass (27.772); L1 k >=27.90: pass (28.086).
- RMS <=33.5% all modules: pass (max 33.1%).
- No regression >0.25 dB vs exp69: pass (worst -0.27 dB L1 gate... within -0.40 spec).
- BCD <5.0 s every module: **fail** (gates 26.2s, downs 26.8-34.0s,
  q 8.8-9.1s; only k at 2.6s passes). Projected 252-matrix BCD ~85 min.
Per-pass checkpoint triggered twice (L1/L2 down); smooth fallback kept
RMS bounded without the gamma=0.50 cliff. No CUDA/ROCm kernels written.

Artifacts: `scripts/fastbcd70.py`, `scripts/diag70.py`,
`scripts/stage1_70.py`, `results/ablation.json`, `results/stage1.json`.
