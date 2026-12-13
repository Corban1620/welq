# exp85 — v_proj & L24-35 forensic autopsy + bulk-spectrum audit + packed v patch proof

Diagnostic only (no Stage 2). All tables generated programmatically from
exp85/results/*.jsonl (scripts/make_tables84.py asserts per-row delta consistency
where stored; A1 deltas recomputed from welq/exl3 fields).

Headline: exp83's PPL gap to EXL3 is concentrated in v_proj (+gate/up) and
late layers. Swapping v+gate+up to EXL3 beats stock (11.843/0.2949 vs
12.096/0.3116): our q/k/o/down already win on PPL. Bulk-spectrum (top-8 spike
eigenvalues removed) audit shows our H_cal/H_eval wins live in spike
directions; on the bulk spectrum we lose almost everywhere (bulk wins:
q 0/36, k 4/36, v 1/36, gate 7/36, up 0/36; o 21/36, down 13/36).
X_quant amplification is mild (+2% relative). Broader calibration (256 win)
is the proven lever (L35down flips positive); Sphere8 patch recovers 86%
of swap_v PPL gain (12.301 vs 12.220 EXL3-v) but almost no KLD (0.3467 vs 0.3191).

Tables:

### A1.1 Per-projection H_eval vs H_cal (programmatic)

| proj | WELQ_Hcal_D | WELQ_Heval_D | overfit_gap | Heval wins | WELQ_RMS | EXL3_RMS |
|---|---:|---:|---:|---:|---:|---:|
| q_proj | +0.439 | -0.000 | +0.439 | 18/36 | 32.61% | 30.30% |
| k_proj | +0.556 | +0.119 | +0.437 | 23/36 | 32.67% | 30.43% |
| v_proj | +0.238 | -0.209 | +0.446 | 7/36 | 32.60% | 29.91% |
| o_proj | +1.314 | +0.579 | +0.735 | 25/36 | 32.64% | 30.60% |
| gate_proj | +0.771 | +0.231 | +0.540 | 24/36 | 32.20% | 29.56% |
| up_proj | +0.549 | -0.004 | +0.553 | 17/36 | 32.09% | 28.96% |
| down_proj | +1.483 | +0.335 | +1.148 | 24/36 | 32.50% | 28.88% |

### A1.1 By layer band

| band | mean Heval D | mean RMSdiff (ppt) | wins |
|---|---:|---:|---:|
| L0-3 | +0.761 | +2.47 | 26/28 |
| L4-11 | +0.200 | +2.67 | 35/56 |
| L12-23 | -0.136 | +2.68 | 16/84 |
| L24-35 | +0.199 | +2.72 | 61/84 |

### A1.1 Top 15 worst H_eval modules

| module | WELQ_eval | EXL3_eval | D_eval | D_cal | WELQ_RMS | EXL3_RMS | maxd |
|---|---:|---:|---:|---:|---:|---:|---:|
| model.layers.3.mlp.up_proj | 20.537 | 21.389 | -0.852 | -0.576 | 30.9% | 24.9% | 0.036 |
| model.layers.16.mlp.down_proj | 36.324 | 36.906 | -0.582 | -0.344 | 29.3% | 26.5% | 0.096 |
| model.layers.18.self_attn.o_proj | 13.919 | 14.472 | -0.553 | +0.006 | 32.2% | 30.6% | 0.052 |
| model.layers.21.self_attn.v_proj | 15.912 | 16.463 | -0.551 | -0.306 | 32.7% | 29.5% | 0.059 |
| model.layers.1.mlp.up_proj | 23.196 | 23.735 | -0.539 | -0.350 | 31.0% | 26.6% | 0.031 |
| model.layers.22.self_attn.v_proj | 14.362 | 14.887 | -0.525 | -0.305 | 32.6% | 29.3% | 0.075 |
| model.layers.19.self_attn.v_proj | 15.560 | 16.076 | -0.516 | -0.216 | 32.3% | 29.6% | 0.060 |
| model.layers.15.self_attn.o_proj | 14.593 | 15.100 | -0.507 | -0.088 | 32.3% | 31.1% | 0.050 |
| model.layers.20.self_attn.v_proj | 16.113 | 16.617 | -0.504 | -0.233 | 32.4% | 29.7% | 0.057 |
| model.layers.24.self_attn.v_proj | 15.250 | 15.745 | -0.495 | -0.214 | 32.9% | 29.9% | 0.061 |
| model.layers.18.self_attn.v_proj | 16.594 | 17.051 | -0.457 | -0.120 | 32.4% | 29.7% | 0.056 |
| model.layers.23.self_attn.v_proj | 14.711 | 15.168 | -0.457 | -0.220 | 32.6% | 29.5% | 0.059 |
| model.layers.21.self_attn.o_proj | 14.180 | 14.600 | -0.420 | -0.056 | 32.5% | 30.7% | 0.049 |
| model.layers.24.self_attn.q_proj | 22.114 | 22.508 | -0.394 | -0.124 | 32.8% | 30.1% | 0.061 |
| model.layers.26.self_attn.v_proj | 14.037 | 14.426 | -0.389 | +0.094 | 32.6% | 29.5% | 0.060 |

### A2 swaps (WT2 PPL/KLD; base 12.788/0.3496)

| run | PPL | KLD | dPPL | dKLD |
|---|---:|---:|---:|---:|
| full_EXL3 | 12.100 | 0.3118 | -0.689 | -0.0379 |
| swap_q | 12.652 | 0.3422 | -0.136 | -0.0074 |
| swap_k | 12.877 | 0.3537 | +0.089 | +0.0041 |
| swap_v | 12.220 | 0.3191 | -0.568 | -0.0305 |
| swap_o | 12.757 | 0.3452 | -0.031 | -0.0045 |
| swap_gate | 12.634 | 0.3232 | -0.154 | -0.0265 |
| swap_up | 12.550 | 0.3382 | -0.238 | -0.0115 |
| swap_down | 12.948 | 0.3570 | +0.160 | +0.0073 |
| swap_L0_3 | 12.751 | 0.3266 | -0.037 | -0.0231 |
| swap_L4_11 | 12.688 | 0.3506 | -0.100 | +0.0010 |
| swap_L12_23 | 12.567 | 0.3411 | -0.221 | -0.0086 |
| swap_L24_35 | 12.318 | 0.3396 | -0.470 | -0.0100 |
| swap_L6q | 12.786 | 0.3495 | -0.002 | -0.0002 |

Per-window: excess dNLL (v83-EXL3) total 1.11 nats over 20 windows; top-3 windows share 41.9%; max window 7 (+0.18/tok vs mean 0.06). Uniform excess => not outlier-driven.

### A3 calibration audit

Corpus: Salesforce/wikitext wikitext-2-raw-v1 train split, first 128 contiguous 1024-token chunks (131,072 tokens), single-domain clean text; disjointness vs 20 WT2-test eval windows asserted (first-16-token tuple check).

| module | eff_rank(Hcal) | min_eig/mean_diag | cos(Hcal,Heval) | relFrob |
|---|---:|---:|---:|---:|
| model.layers.1.self_attn.q_proj | 5.6 | -2.25e-04 | 0.9981 | 0.083 |
| model.layers.16.self_attn.o_proj | 39.9 | 8.75e-03 | 0.9056 | 0.430 |
| model.layers.3.mlp.up_proj | 1.2 | -3.59e-06 | 0.9992 | 0.042 |
| model.layers.23.mlp.down_proj | 294.6 | 1.84e-02 | 0.9106 | 0.483 |

### B1 Prototype 1 — RMS regimes (H_eval SQNR / RMS / BCD_s)

| module | R0 | R1 | R2 | R3 | R4(iter0) | EXL3 evl |
|---|---|---|---|---|---|---:|
| L1.down_proj | 21.421/0.3325/4.9s | 20.847/0.3169/3.7s | 20.400/0.3125/3.7s | 20.974/0.3197/4.9s | 20.633/0.3174/0.0s | 18.271 |
| L1.gate_proj | 42.917/0.3122/3.3s | 42.328/0.3009/3.3s | 41.612/0.2968/3.3s | 42.315/0.3026/3.2s | 40.160/0.3017/0.0s | 42.410 |
| L1.q_proj | 27.164/0.3299/1.8s | 26.865/0.3139/1.5s | 26.195/0.3034/1.1s | 26.947/0.3159/1.5s | 26.046/0.3090/0.0s | 27.130 |
| L16.down_proj | 36.333/0.2925/4.9s | 36.010/0.2910/4.9s | 35.924/0.2882/4.9s | 36.053/0.2895/4.9s | 32.647/0.2930/0.0s | 36.906 |
| L18.o_proj | 13.890/0.3237/1.5s | 13.622/0.3100/1.5s | 13.679/0.3043/1.9s | 13.810/0.3131/1.5s | 13.314/0.3069/0.0s | 14.472 |
| L21.v_proj | 15.907/0.3274/1.1s | 15.819/0.3098/1.1s | 15.726/0.3043/1.1s | 15.882/0.3136/1.1s | 15.020/0.3054/0.0s | 16.463 |
| L3.up_proj | 20.537/0.3090/3.6s | 20.142/0.2992/3.2s | 19.867/0.2939/3.3s | 20.192/0.2999/3.2s | 19.468/0.3038/0.0s | 21.389 |
| L35.down_proj | 23.117/0.3144/4.9s | 22.806/0.3038/4.9s | 22.559/0.2957/4.9s | 22.917/0.3030/4.9s | 22.728/0.3032/0.0s | 23.495 |

### B2 Prototype 2 — broader calibration (R0 & bestR; H_eval SQNR)

| module | cal128 R0 | cal256 R0 | cal512 R0 |
|---|---|---|---|
| L1.down_proj | 21.421/0.3325 | 23.380/0.3336 | 23.160/0.3334 |
| L1.gate_proj | 42.917/0.3122 | 43.125/0.3121 | 43.091/0.3120 |
| L1.q_proj | 27.164/0.3299 | 27.433/0.3295 | 27.489/0.3293 |
| L16.down_proj | 36.333/0.2925 | 36.402/0.2925 | 36.422/0.2925 |
| L18.o_proj | 13.890/0.3237 | 14.043/0.3234 | 14.108/0.3233 |
| L21.v_proj | 15.907/0.3274 | 15.976/0.3266 | 16.018/0.3261 |
| L3.up_proj | 20.537/0.3090 | 20.593/0.3088 | 20.716/0.3086 |
| L35.down_proj | 23.117/0.3144 | 23.920/0.3137 | 23.707/0.3127 |

### B3 Prototype 3 — Sphere8 K32 vs Sphere4 (bestR config)

| module | Sphere4 (P1 bestR evl) | Sphere8 evl (rms,bcd_s,biterr) | D8-4 |
|---|---|---|---|
| L1.down_proj | 21.421 | 21.683 (0.3297,3.9s,0.0) | +0.262 |
| L1.gate_proj | 42.917 | 42.705 (0.3132,2.4s,0.0) | -0.212 |
| L1.q_proj | 27.164 | 27.374 (0.3276,1.5s,0.0) | +0.210 |
| L16.down_proj | 36.333 | 36.455 (0.2879,3.9s,0.0) | +0.122 |
| L18.o_proj | 13.890 | 14.060 (0.3233,1.2s,0.0) | +0.170 |
| L21.v_proj | 15.907 | 15.685 (0.3274,0.9s,0.0) | -0.222 |
| L3.up_proj | 20.537 | 20.259 (0.3088,2.4s,0.0) | -0.278 |
| L35.down_proj | 23.117 | 23.252 (0.3096,3.9s,0.0) | +0.135 |

## Part C — direct packed v_proj patch proof (scripts/patch85.py)
Top-2 recipe selection found a single winner on both criteria:
Sphere8 K32, blk4096 Had_in / blk128 Had_out, H_bal p=0.75, R0 config.
All 36 v_proj matrices re-quantized with that recipe, packed (Sphere8
2xuint64 via LeaderCoder(32), bit_error 0.0 asserted per module), patched
into a hardlink copy of model_v83, evaluated paired WT2:
- patched model: PPL 12.301 / KLD 0.3467 (vs base 12.788/0.3496, swap_v 12.220/0.3191)
- recovers 86% of swap_v PPL gain (-0.487 of -0.568) but only 10% of KLD gain.

Artifacts: scripts/{forensics85,swaps85,swaps84b,xquant85,diag85_step1,patch85,make_tables84}.py;
results/{heval84,bulk85,swaps85,proto85,patch85}.jsonl + tables84.md; work/grams85_eval_v.pt.
