# exp86 \u2014 v_proj KLD autopsy + Had_out/Sphere bake-off + packed v-patch proof

Diagnostic + patch proof (no 252 sweep). All tables generated programmatically
from exp85/86 jsonls (scripts/make_tables86.py).

Headline: exp85's Sphere8 v-patch recovers PPL (12.301) but not KLD (0.3467):
band autopsy shows the L0-11 patch *hurts* (+0.130 PPL, +0.016 KLD) while
L24-35 gains (-0.513 PPL). Best new patch (band-split Sphere8 p075 on
L24-35 only): **12.227 PPL / 0.3325 KLD** \u2014 PPL target for exp87 met
(<=12.28), KLD still above 0.326 gate. Bulk-spectrum wins live in spike
directions (bulk wins <=7/36 for q/k/v/gate/up); broader calibration (cal256)
and Sphere8 are the only consistent H_eval levers found.

Tables:

### A1 surgical swaps (from model_v83 12.788/0.3496)

| run | PPL | KLD | dPPL |
|---|---:|---:|---:|
| full_EXL3 | 12.100 | 0.3118 | -0.689 |
| swap_v_L0_11 | 12.772 | 0.3358 | -0.016 |
| swap_v_L12_23 | 12.691 | 0.3499 | -0.097 |
| swap_v_L24_35 | 12.351 | 0.3335 | -0.437 |
| swap_v_L24_35_sub0 | 12.757 | 0.3468 | -0.031 |
| swap_v_L24_35_sub1 | 12.680 | 0.3452 | -0.108 |
| swap_v_L24_35_sub2 | 12.471 | 0.3385 | -0.317 |
| swap_v_plus_gate | 12.096 | 0.3036 | -0.692 |
| swap_v_plus_up | 12.120 | 0.3073 | -0.668 |
| swap_v_plus_gate_up | 11.843 | 0.2949 | -0.945 |
| swap_L6q | 12.786 | 0.3495 | -0.002 |

Per-window excess (v83-EXL3): total 1.11 (sum of per-token means), top-3 share 41.9%, max window 7 (+0.18/tok vs mean 0.06).

### A2 bulk-spectrum summary (252 modules)

| proj | D_eval | D_bulk | bulk wins | mean\|1-a_gain\| | mean\|1-a_bulk\| | EXL3 \|1-a_bulk\| |
|---|---:|---:|---:|---:|---:|---:|
| q_proj | -0.000 | -0.261 | 0/36 | 0.0065 | 0.0212 | 0.0265 |
| k_proj | +0.119 | -0.162 | 4/36 | 0.0081 | 0.0180 | 0.0200 |
| v_proj | -0.209 | -0.420 | 1/36 | 0.0275 | 0.0316 | 0.0300 |
| o_proj | +0.579 | +0.245 | 21/36 | 0.0265 | 0.0343 | 0.0408 |
| gate_proj | +0.231 | -0.099 | 7/36 | 0.0122 | 0.0293 | 0.0366 |
| up_proj | -0.004 | -0.290 | 0/36 | 0.0305 | 0.0386 | 0.0419 |
| down_proj | +0.334 | +0.129 | 13/36 | 0.0291 | 0.0358 | 0.0410 |

| band | D_eval | D_bulk | bulk wins |
|---|---:|---:|---:|
| L0-3 | +0.761 | +0.312 | 11/28 |
| L4-11 | +0.200 | -0.071 | 11/56 |
| L12-23 | -0.136 | -0.305 | 2/84 |
| L24-35 | +0.199 | -0.120 | 22/84 |

Top-10 worst v_proj by D_bulk:

| module | D_bulk | D_eval | alpha_bulk | head_mse_ratio | worst_head_gap |
|---|---:|---:|---:|---:|---:|
| model.layers.21.self_attn.v_proj | -0.657 | -0.551 | 0.967 | 1.395 | -0.973 |
| model.layers.22.self_attn.v_proj | -0.635 | -0.525 | 0.958 | 1.262 | -0.702 |
| model.layers.19.self_attn.v_proj | -0.622 | -0.516 | 0.966 | 1.432 | -0.689 |
| model.layers.24.self_attn.v_proj | -0.617 | -0.494 | 0.966 | 1.416 | -1.746 |
| model.layers.20.self_attn.v_proj | -0.616 | -0.504 | 0.969 | 1.083 | -0.615 |
| model.layers.23.self_attn.v_proj | -0.583 | -0.457 | 0.961 | 1.287 | -1.295 |
| model.layers.18.self_attn.v_proj | -0.561 | -0.457 | 0.974 | 1.345 | -0.636 |
| model.layers.7.self_attn.v_proj | -0.535 | -0.384 | 0.967 | 1.294 | -0.465 |
| model.layers.25.self_attn.v_proj | -0.528 | -0.378 | 0.963 | 1.369 | -0.515 |
| model.layers.28.self_attn.v_proj | -0.524 | -0.286 | 0.963 | 1.164 | -0.423 |

### A3 X_quant check (worst-3 v by D_bulk)

| module | Xq welq/exl3 err ratio | Xfp16 ratio |
|---|---:|---:|
| model.layers.21.self_attn.v_proj | 1.083 (0.1642/0.1516) | 1.065 |
| model.layers.22.self_attn.v_proj | 1.080 (0.1951/0.1806) | 1.062 |
| model.layers.19.self_attn.v_proj | 1.078 (0.1725/0.1601) | 1.061 |

### B1 Test1 geometry (mean evl over 6 diag v, RMS-ok)

| geom (in/out) | mean evl | mean bulk | mean RMS |
|---|---:|---:|---:|
| T1_S4_4096_128 | 15.288 | 14.549 | 32.24% |
| T1_S4_4096_I | 15.290 | 14.550 | 32.25% |
| T1_S8_4096_128 | 15.442 | 14.703 | 32.22% |
| T1_S8_4096_I | 15.441 | 14.702 | 32.22% |
| T1_S4_4096_1024 | 15.287 | 14.548 | 32.25% |

### B2 Test2 configs (mean over 6 diag v)

| config | mean evl | mean bulk | mean RMS | mean BCD_s |
|---|---:|---:|---:|---:|
| T2_B0_R0 | 15.442 | 14.703 | 32.22% | 0.91 |
| T2_B1_R1 | 15.185 | 14.448 | 29.95% | 0.91 |
| T2_Bal_p05_R0 | 15.440 | 14.800 | 30.14% | 0.92 |
| T2_Bal_p05_R1 | 15.325 | 14.687 | 29.56% | 0.91 |
| T2_Bal_p075_R0 | 15.576 | 14.857 | 31.52% | 0.91 |
| T2_Bal_p075_R1 | 15.442 | 14.725 | 30.03% | 0.91 |
| T2_Bal_p085_R0 | 15.538 | 14.808 | 31.97% | 0.91 |
| T2_Bal_p085_R1 | 15.365 | 14.636 | 30.04% | 0.91 |
| T2_Mix_b0.1 | 15.153 | 14.417 | 29.86% | 0.91 |
| T2_Mix_b0.5 | 14.856 | 14.125 | 29.17% | 0.91 |
| T2_Mix_b2.0 | 14.225 | 13.508 | 28.56% | 0.91 |
| T2_V_Unbiased | 15.413 | 14.683 | 32.00% | 0.91 |

### B3 Sphere8 K32 vs Sphere4 (per module)

| module | Sphere4 evl (bestR=T2_B0_R0) | Sphere8 evl | D8-4 | Sphere8 RMS | BCD_s | biterr |
|---|---:|---:|---:|---:|---:|---:|
| model.layers.19.self_attn.v_proj | 15.829 | 15.964 | +0.135 | 31.54% | 0.9 | 0.0 |
| model.layers.21.self_attn.v_proj | 16.235 | 16.371 | +0.136 | 31.42% | 0.9 | 0.0 |
| model.layers.22.self_attn.v_proj | 14.678 | 14.790 | +0.112 | 31.23% | 0.9 | 0.0 |
| model.layers.24.self_attn.v_proj | 15.742 | 15.880 | +0.138 | 31.80% | 0.9 | 0.0 |
| model.layers.25.self_attn.v_proj | 14.895 | 15.030 | +0.135 | 31.56% | 0.9 | 0.0 |
| model.layers.28.self_attn.v_proj | 15.273 | 15.423 | +0.150 | 31.58% | 0.9 | 0.0 |

### C packed v-patch WT2 proof

| candidate | PPL | KLD |
|---|---:|---:|
| model_v83 base | 12.788 | 0.3496 |
| exp85 Sphere8 patch | 12.301 | 0.3467 |
| swap_v (EXL3 v) | 12.100 | 0.3118 |
| recipe0 ['G8', 4096, 128, 'p075', 'R0', False] | 12.259 | 0.3452 |
| recipe1 ['G8', 4096, 128, 'p05', 'R0', False] | 13.057 | 0.4023 |
| band_L24_35_only ['G8', 4096, 128, 'p075', 'R0', False] | 12.227 | 0.3325 |

## Conclusions
- A1: v-gap concentrated in L24-35 (77% of swap_v), sub-band L32-35 dominant
  (-0.317 of -0.568). v+gate+up->EXL3 (11.843/0.2949) beats stock EXL3:
  our q/k/o/down already win on PPL. L6q spot negligible (-0.002).
- A2: bulk wins only in o/down; alpha_bulk deviations comparable to EXL3
  (no unique shrinkage bias). Worst v heads: L24v head gap -1.75 dB.
- A3: X_quant amplification mild (ratio 1.08 vs 1.06 on teacher activations).
  Calibration: 128-window H_cal eff. rank 1.2-294 by module; o/down Hessians
  cos(Hcal,Heval) ~0.91 vs attn/up 0.998+.
- B: Had_out=I ~ tied with blk128 Had_out (15.441 vs 15.442 mean evl);
  Sphere8 >= Sphere4 on diag6 mean evl (15.576 vs 15.288 at best geom);
  H_bal p075 best bulk (14.72); R1/R2 tighter-RMS regimes lose H_eval.
- C: band-split patch (Sphere8 p075, L24-35 only) = 12.227/0.3325, closest
  to the exp87 target (PPL<=12.28 met, KLD<=0.326 missed by 0.007).

Artifacts: scripts/{regen85,swaps85,forensics85,xquant85,diag86_step1,patch86,make_tables86}.py;
results/{regen85,regen85_bands,swaps85,bulk85,xquant85,proto86,patch86}.jsonl + tables86.md.
