# exp113 — Phase 3C: L12–35 v/gate/up KLD autopsy + full 36-layer sequential H_q replay build of `work/welq_col256_v113.pt` (`V2-L14-ICDF Col256`, exact 2.006284 bpw)

ALL tables below generated programmatically via `scripts/make_tables113.py` from `exp_opt113/results/*.jsonl` ONLY (assertions: exact cell parity, `bit_error == 0.0`, 252/252 counts, 0/252 >35% RMS, kernel/engine parity, Step0 locked-recipe improvement and RMS<=33.5%, speed/VRAM gates).
`welq_col256_v111.pt` (md5 `1d110ec6d3408a57792d3389a71ffb32`), `welq_col256_v112.pt` (md5 `1d110ec6d3408a57792d3389a71ffb32`), `welq_sphere_v95.pt` (md5 `d61571d4b6bd044944ffb57624b7d65d`) and Stock EXL3 were never modified. ZERO LAMBADA data entered calibration, tuning, or quantization Hessians: calibration = exp92 TriMix cal256 windows only (128 C4-train + 64 FineWeb-Edu + 64 WT2-train); LAMBADA OOD3 is evaluation-only.

## Verdict
- **Step 0 forensic diagnosis**: on L18.v/L18.up/L28.v/L28.gate, v111 output norm ratio ||W_q X_cal||_F/||W_bf16 X_cal||_F averages **0.9822** vs v95 0.9844 and EXL3 0.9858 → systematic ~0.4% variance shrinkage despite lower bulk RMS (v111 probe mean3 -0.112 dB vs EXL3, v95 -0.212 dB, mean RMS v111/v95/EXL3 28.62/30.81/29.46%). 2×2×2 ablation (H_q/H_t × p 0.65/0.80 × mult 1.04/1.08) + post-BCD `su_eff` modes (exact ridge-free alpha=0.0, blend alpha=0.5, variance-preserving alpha=1.0 diagnostic) showed p=0.80/mult=1.04 + exact ridge-free `su_eff` scaling (`ridge`, alpha=0.0) fixes norm ratio while improving both mean3 and Δ_OOD3; pure H_q p=0.80/mult=1.04 ridge (-0.0684 / -0.0741 dB) is beaten by tiny blend lam=0.2 (-0.0173 / -0.0316 dB; vs v111 -0.1118 / -0.1006 dB), RMS mean/max 29.30/29.66% <=33.5%, norm ratio 0.9859. H_t-only control (not sequential H_q) reached +0.0344/+0.0084 dB; per instruction only pure sequential H_q or a tiny blend like lam=0.2 is allowed, and lam=0.2 strictly beats pure H_q on both metrics, so lam=0.20 was locked. Locked recipe: **p=0.80 for L12–35 v/gate/up (early-attn schedule p=1.0 L0–5, p=0.85 L6–11 q/k/v/o preserved; p=0.65 elsewhere), mult=1.04 for L12–35 v/gate/up (mult=1.08 elsewhere), su_refit_mode=ridge (alpha=0.0 exact ridge-free, fp16, fallback default if RMS>rlim), H_seq=0.80 H_q + 0.20 H_t (tiny blend proven by Step0)**.
- **Step 1 sequential H_q replay checkpoint**: `work/welq_col256_v113.pt`, 252/252 matrices, linear payload **1741897984 B = 2.006284262 bpw (exact 2.006284; payload 1736441856 B = 2.000000 bpw)**, file 1742165501 B (2.006592 bpw). Sequential replay over all 36 layers on exact TriMix cal256: capture/forward 451.7 s + iter0 680.9 s + BCD 357.7 s + pack 187.4 s + bal 276.5 s + ctx 0.2 s + other 465.0 s = solve_sum 1967.7 s (+ save 0.4 s; total wall 2608.8 s). Strict reload + `work/model_v113/`: 252/252 shape_ok, max |RMS_decoded−RMS_jsonl| 4.93e-05 (<1e-4), max bit_error 0.0, all words/container repack equal, 0/252 >33.5% and 0/252 >35% RMS; overall mean/max RMS v113 **29.56%/32.93%** vs v111 29.36%/32.97%, v95 31.16%/33.42%, EXL3 29.81%/33.49%. Direct Col256-Par-v5 kernel parity cos≥0.999999 / rel 3.86e-07 <=1e-5 PASS.
- **Step 2 quality (from strict reloaded model_v113)**: WT2 11.8879/0.29017, C4 17.4056/0.20861, LAMBADA 31.0212/0.25329; 3-domain mean PPL **20.1049** (gate <20.4984 PASS) / mean KLD **0.25069** (gate <0.25842 PASS); wins vs Stock EXL3 PPL 3/3 + KLD 2/3 = **5/6** (gate ≥5/6 PASS). INT8 lm_head WT2 sanity: |ΔPPL| 0.000656 (≤0.01), |ΔKLD| 0.000262 (≤0.001) PASS. 4-task downstream N=500: LAMBADA 63.0% / target KLD 0.3894 / teacher agree 76.8%, HellaSwag 57.0%, ARC 49.4%, Winogrande 62.6%; 4-task mean **58.00%** vs v95 56.20% (gate ≥v95 56.2% PASS), v111 58.00%, EXL3 58.65%, teacher 61.45%. Quality gate overall **PASS**.
- **Step 3 unchanged exp112 live engine on `welq_col256_v113.pt`**: step-0 logits vs HF fp32 model_v113 cos **0.9999308 / 0.9999714** (both ≥0.9999 PASS), max|diff| 0.2746/0.2064, token match 32/32 + 32/32 = 64/64; coherent 32-token sample below. Heated HIP-Graph throughput: **ctx128 9.239 ms = 108.2 tok/s** (eager 105.6), **ctx2048 10.077 ms = 99.2 tok/s** (eager 97.3), **ctx8192 11.806 ms = 84.7 tok/s** (eager 83.2); peak VRAM @ctx2048 **4.370 GB** (≤5.0 and ≤4.5 gates PASS; final peak incl ctx8192 caches 4.991 GB). Speed gate **PASS**.
- **Final All-Green Gate**: Format & Integrity **PASS**; Quality **PASS**; Downstream **PASS**; Speed/VRAM **PASS** → **ALL-GREEN PASS**.

## Method / implementation notes
- **Step0**: standalone Qwen3 layer forward (`LayerRunner`) on model_v111 over exact TriMix cal256 captured H_q for L18/L28 v+mlp (rel diff vs exp112 cached gate grams 5.8e-4/5.3e-4); evaluation-only teacher diagnostic grams for WT2/C4/OOD3 used solely for Δ metrics (never quantization Hessians). Offline Δ metrics = `sq_full_bulk` SQNR dB vs EXL3 on each eval gram; RMS% vs teacher; output norm ratio from trace(W H W^T) using TriMix calibration H_t (and H_q). Quantizer `quant113.py` identical solver to locked `quant111.py` (V2-L14-ICDF Col256, P4a B16, Bld1, gammas 0.45/0.20/0.08/0.03) plus post-BCD `su_eff` candidates: ridge exact `su_eff*diag(W_t H_rot Q^T)/diag(Q H_rot Q^T)`, variance-preserving `su_eff*sqrt(diag(W_t H_rot W_t^T)/diag(Q H_rot Q^T))`, alpha=0.5 blend (ratio blend), fallback to default if RMS>rlim.
- **Step1**: `sequential113.py` + `layerlib113.py`; X_q = teacher embeddings of 256 TriMix windows (262144 tokens; CPU bf16 2.1 GB; zero LAMBADA) propagated layer by layer through standalone Qwen3 decoder layer using newly quantized BF16-dequantized linear weights and teacher norms/QK-norm/RoPE/SDPA; captures H_q_attn_in, H_q_o_in (identity o_proj hook), H_q_mlp_in, H_q_down_in (identity down_proj hook) as bf16-WMMA→fp32 grams; blends H_seq=0.80 H_q+0.20 H_t (H_t from exp92 TriMix teacher grams; lam=0.20 locked by Step0); quantizes q/k/v/o/gate/up/down sequentially; per-layer `work/layers_v113/layer_{L}.pt` + atomic `Xq_state.pt` checkpoint makes run crash-resumable; logs per-layer capture/iter0/BCD/pack/solve and H_q-vs-H_t rel diffs. Assembly `assembly113.py` reloads `welq_col256_v113.pt` from disk and rewrites all 252 linear weights into a reflink copy of model_v112 non-linear base → `work/model_v113/`.
- **Step2/Step3**: adapt exp112 evaluators (`bench113.py`, `lmhead_quality113.py`, `zeroshot113.py`, `test_engine113.py`, `bench_engine113.py`); sibling rows for Teacher/v111/v95/Stock EXL3 copied source-labelled from exp112 results (identical protocol). Engine unchanged (`welq_engine112.py` + `welqengine112.cu`, 36-layer Split-KV GQA BF16-KV + INT8 lm_head + Col256-Par-v5), loaded with exp113 checkpoint/model paths; no recompilation of kernels (same format/variant; extension build reused).
- **LAMBADA policy**: LAMBADA OOD3 windows were used only for evaluation metrics (3-bench PPL/KLD, downstream Lambada, Step0 diagnostic SQNR); none ever entered calibration, quantization Hessians, su refit, or the sequential H_q replay (only exp92 TriMix cal256 + exp92 teacher TriMix grams used).

## Runbook / artifacts
Artifacts: `scripts/{capture_step0_113,step0_113,step0_blend113,lock_step0_113,quant113,layerlib113,sequential113,assemble_ckpt113,assembly113,verify_kernel113,bench113,lmhead_quality113,zeroshot113,merge_eval113,test_engine113,bench_engine113,identity113,make_tables113,make_readme113}.py` + `run_post113.sh`/`run_post113b.sh` (Step3 uses unchanged exp112 `welq_engine112.py`/`welqengine112.cu`);
`results/{step0_capture113,step0_113,step0_blend113,lock113,full252_113,step1_layers113,acct113,assembly113,verify_kernel113,bench113,lmhead_quality113,zeroshot113,parity113,engine113,identity113}.jsonl` + `results/tables113.md`;
`work/{welq_col256_v113.pt (1.742 GB), layers_v113/layer_0..35.pt + Xq_state.pt, model_v113/, hq113/, eval_grams113/, lock_recipe113.json, extbuildengine112(shared exp112)}` (work ignored).
Honest notes: sequential replay wall was longer than the ~35 min estimate because propagated H_q with ridge scaling triggered extra damp/BCD passes (logged per layer). The 32-token live-engine sample is coherent but repetitive (it repeats the Paris answer); greedy parity is 64/64 across both prompts. Kernels are unchanged from exp112 so speed/VRAM are expected to reproduce verbatim; exact figures are in Step 3. LAMBADA OOD3 is strictly evaluation-only; full 5,153-item Lambada split was not run (N=500 protocol). Step0 eval diagnostic grams are not used as quantization Hessians.

Tables:

### Step 0 — 90-second forensic pre-flight: L12–35 v/gate/up (H_q vs H_t, p, mult, post-BCD su_eff scaling)

- Captures: propagated H_q for L18/L28 v+gate via standalone model_v111 layer forward over exact exp92 TriMix cal256 (zero LAMBADA; gate/up grams vs exp112 cached rel_diff 0.000585 / 0.000526); evaluation-only diagnostic grams captured on teacher BF16 for WT2/C4/OOD3 windows (never used as quantization Hessians).

| matrix | model | Δ_WT2 | Δ_C4 | Δ_OOD3 | mean3 | RMS % | norm ratio Ht | norm ratio Hq |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| L18.v | v111 | -0.478 | -0.265 | -0.292 | -0.345 | 28.94 | 0.9836 | 0.9839 |
| L18.v | v95 | -0.429 | -0.265 | -0.414 | -0.369 | 31.39 | 0.9907 | 0.9909 |
| L18.v | exl3 | +0.000 | +0.000 | +0.000 | +0.000 | 29.65 | 0.9877 | 0.9882 |
| L18.up | v111 | -0.062 | +0.114 | +0.014 | +0.022 | 28.27 | 0.9779 | 0.9780 |
| L18.up | v95 | -0.331 | -0.162 | -0.322 | -0.272 | 30.39 | 0.9731 | 0.9733 |
| L18.up | exl3 | +0.000 | +0.000 | +0.000 | +0.000 | 29.06 | 0.9806 | 0.9811 |
| L28.v | v111 | -0.335 | -0.260 | -0.256 | -0.283 | 28.86 | 0.9792 | 0.9800 |
| L28.v | v95 | -0.214 | -0.195 | -0.259 | -0.223 | 31.12 | 0.9764 | 0.9769 |
| L28.v | exl3 | +0.000 | +0.000 | +0.000 | +0.000 | 29.72 | 0.9843 | 0.9851 |
| L28.gate | v111 | +0.121 | +0.225 | +0.131 | +0.159 | 28.40 | 0.9883 | 0.9892 |
| L28.gate | v95 | +0.010 | +0.081 | -0.040 | +0.017 | 30.32 | 0.9972 | 0.9978 |
| L28.gate | exl3 | +0.000 | +0.000 | +0.000 | +0.000 | 29.41 | 0.9907 | 0.9920 |
- Baseline aggregate: v111 mean3 -0.112 dB / Δ_OOD3 -0.101 dB / mean RMS 28.62% / output norm ratio 0.9822; v95 mean3 -0.212 dB / norm ratio 0.9844; EXL3 mean3 0.000 dB / RMS 29.46% / norm ratio 0.9858. v111 has systematic output-norm shrinkage below both v95 and EXL3.

| Hsrc | p | mult | su_mode | mean3 | Δ_OOD3 | RMS avg % | RMS max % | norm ratio Ht | improves v111 mean3 | improves Δ_OOD3 | RMS<=33.5% |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|
| Ht | 0.80 | 1.04 | ridge | +0.0344 | +0.0084 | 29.25 | 29.66 | 0.9862 | True | True | True |
| Ht | 0.80 | 1.04 | default | +0.0343 | +0.0085 | 29.25 | 29.65 | 0.9856 | True | True | True |
| Ht | 0.80 | 1.08 | ridge | +0.0325 | +0.0135 | 29.30 | 29.70 | 0.9854 | True | True | True |
| Ht | 0.80 | 1.08 | default | +0.0321 | +0.0134 | 29.29 | 29.69 | 0.9849 | True | True | True |
| Ht | 0.80 | 1.08 | blend05 | +0.0209 | -0.0006 | 29.39 | 29.81 | 0.9944 | True | True | True |
| Ht | 0.80 | 1.04 | blend05 | +0.0206 | -0.0069 | 29.34 | 29.76 | 0.9951 | True | True | True |
| Ht | 0.80 | 1.08 | var | -0.0223 | -0.0446 | 29.52 | 29.94 | 1.0034 | True | True | True |
| Ht | 0.80 | 1.04 | var | -0.0250 | -0.0524 | 29.47 | 29.89 | 1.0041 | True | True | True |
| Hq | 0.80 | 1.04 | ridge | -0.0684 | -0.0741 | 29.36 | 29.72 | 0.9853 | True | True | True |
| Hq | 0.80 | 1.04 | default | -0.0687 | -0.0741 | 29.36 | 29.71 | 0.9848 | True | True | True |
| Hq | 0.80 | 1.04 | blend05 | -0.0801 | -0.0878 | 29.45 | 29.82 | 0.9940 | True | True | True |
| Hq | 0.80 | 1.08 | ridge | -0.0810 | -0.0800 | 29.41 | 29.77 | 0.9847 | True | True | True |
| Hq | 0.80 | 1.08 | default | -0.0814 | -0.0800 | 29.41 | 29.76 | 0.9842 | True | True | True |
| Hq | 0.80 | 1.08 | blend05 | -0.0907 | -0.0915 | 29.50 | 29.87 | 0.9935 | True | True | True |
| Ht | 0.65 | 1.04 | ridge | -0.0967 | -0.0797 | 28.57 | 28.89 | 0.9833 | True | True | True |
| Ht | 0.65 | 1.04 | default | -0.0973 | -0.0802 | 28.57 | 28.89 | 0.9829 | True | True | True |
| Ht | 0.65 | 1.04 | blend05 | -0.1089 | -0.0944 | 28.67 | 29.00 | 0.9948 | True | True | True |
| Ht | 0.65 | 1.08 | ridge | -0.1110 | -0.0996 | 28.61 | 28.94 | 0.9821 | True | True | True |
| Ht | 0.65 | 1.08 | default | -0.1118 | -0.1006 | 28.62 | 28.94 | 0.9822 | False | False | True |
| Ht | 0.65 | 1.08 | blend05 | -0.1180 | -0.1100 | 28.72 | 29.06 | 0.9936 | False | False | True |
| Hq | 0.80 | 1.04 | var | -0.1206 | -0.1286 | 29.57 | 29.95 | 1.0028 | False | False | True |
| Hq | 0.80 | 1.08 | var | -0.1293 | -0.1308 | 29.64 | 30.01 | 1.0022 | False | False | True |
| Ht | 0.65 | 1.04 | var | -0.1710 | -0.1571 | 28.82 | 29.16 | 1.0063 | False | False | True |
| Ht | 0.65 | 1.08 | var | -0.1749 | -0.1681 | 28.88 | 29.22 | 1.0051 | False | False | True |
| Hq | 0.65 | 1.04 | ridge | -0.1889 | -0.1638 | 28.67 | 28.98 | 0.9827 | False | False | True |
| Hq | 0.65 | 1.04 | default | -0.1896 | -0.1644 | 28.66 | 28.98 | 0.9823 | False | False | True |
| Hq | 0.65 | 1.04 | blend05 | -0.1971 | -0.1737 | 28.76 | 29.08 | 0.9939 | False | False | True |
| Hq | 0.65 | 1.08 | ridge | -0.2062 | -0.1950 | 28.70 | 29.01 | 0.9816 | False | False | True |
| Hq | 0.65 | 1.08 | default | -0.2071 | -0.1961 | 28.71 | 29.01 | 0.9817 | False | False | True |
| Hq | 0.65 | 1.08 | blend05 | -0.2111 | -0.2033 | 28.81 | 29.12 | 0.9929 | False | False | True |
| Hq | 0.65 | 1.04 | var | -0.2524 | -0.2292 | 28.92 | 29.25 | 1.0052 | False | False | True |
| Hq | 0.65 | 1.08 | var | -0.2626 | -0.2561 | 28.97 | 29.29 | 1.0041 | False | False | True |

| Hsrc/lam | p | mult | su_mode | mean3 | Δ_OOD3 | RMS avg % | RMS max % | norm ratio Ht | improves v111 mean3 | improves Δ_OOD3 | RMS<=33.5% |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|
| blend_lam0.5 | 0.80 | 1.04 | ridge | +0.0244 | +0.0097 | 29.25 | 29.62 | 0.9860 | True | True | True |
| blend_lam0.5 | 0.80 | 1.04 | default | +0.0242 | +0.0096 | 29.24 | 29.62 | 0.9855 | True | True | True |
| blend_lam0.5 | 0.80 | 1.08 | ridge | +0.0157 | -0.0047 | 29.29 | 29.66 | 0.9853 | True | True | True |
| blend_lam0.5 | 0.80 | 1.08 | default | +0.0153 | -0.0049 | 29.29 | 29.66 | 0.9847 | True | True | True |
| blend_lam0.5 | 0.80 | 1.04 | blend05 | +0.0108 | -0.0063 | 29.33 | 29.72 | 0.9949 | True | True | True |
| blend_lam0.5 | 0.80 | 1.08 | blend05 | +0.0047 | -0.0170 | 29.38 | 29.77 | 0.9942 | True | True | True |
| blend_lam0.2 | 0.80 | 1.04 | ridge | -0.0173 | -0.0316 | 29.30 | 29.66 | 0.9859 | True | True | True |
| blend_lam0.2 | 0.80 | 1.04 | default | -0.0175 | -0.0316 | 29.29 | 29.65 | 0.9854 | True | True | True |
| blend_lam0.2 | 0.80 | 1.08 | ridge | -0.0219 | -0.0420 | 29.34 | 29.70 | 0.9852 | True | True | True |
| blend_lam0.2 | 0.80 | 1.08 | default | -0.0224 | -0.0424 | 29.34 | 29.69 | 0.9846 | True | True | True |
| blend_lam0.2 | 0.80 | 1.04 | blend05 | -0.0304 | -0.0465 | 29.39 | 29.76 | 0.9947 | True | True | True |
| blend_lam0.2 | 0.80 | 1.08 | blend05 | -0.0323 | -0.0541 | 29.43 | 29.80 | 0.9940 | True | True | True |
| blend_lam0.5 | 0.80 | 1.04 | var | -0.0339 | -0.0513 | 29.46 | 29.85 | 1.0039 | True | True | True |
| blend_lam0.5 | 0.80 | 1.08 | var | -0.0374 | -0.0589 | 29.52 | 29.91 | 1.0032 | True | True | True |
| blend_lam0.2 | 0.80 | 1.08 | var | -0.0730 | -0.0948 | 29.56 | 29.94 | 1.0028 | True | True | True |
| blend_lam0.2 | 0.80 | 1.04 | var | -0.0736 | -0.0899 | 29.51 | 29.89 | 1.0036 | True | True | True |
| blend_lam0.5 | 0.65 | 1.08 | ridge | -0.1294 | -0.1258 | 28.61 | 28.92 | 0.9821 | False | False | True |
| blend_lam0.5 | 0.65 | 1.08 | default | -0.1302 | -0.1267 | 28.61 | 28.91 | 0.9823 | False | False | True |
| blend_lam0.5 | 0.65 | 1.08 | blend05 | -0.1356 | -0.1348 | 28.71 | 29.03 | 0.9935 | False | False | True |
| blend_lam0.2 | 0.65 | 1.08 | ridge | -0.1474 | -0.1263 | 28.65 | 28.95 | 0.9821 | False | False | True |
| blend_lam0.2 | 0.65 | 1.08 | default | -0.1482 | -0.1275 | 28.65 | 28.95 | 0.9822 | False | False | True |
| blend_lam0.2 | 0.65 | 1.08 | blend05 | -0.1539 | -0.1350 | 28.75 | 29.06 | 0.9934 | False | False | True |
| blend_lam0.5 | 0.65 | 1.08 | var | -0.1915 | -0.1917 | 28.87 | 29.20 | 1.0050 | False | False | True |
| blend_lam0.2 | 0.65 | 1.08 | var | -0.2088 | -0.1902 | 28.91 | 29.23 | 1.0048 | False | False | True |

- **Locked Step0 recipe**: Hsrc=blend_lam0.2, p=0.80, mult=1.04, su_refit_mode=ridge; selected aggregate mean3 -0.0173 dB (v111 -0.112), Δ_OOD3 -0.0316 dB (v111 -0.101), mean/max RMS 29.30/29.66% (<=33.5% PASS), norm ratio 0.9859. Recipe JSON: `{"lam": 0.2, "lam_desc": "H_seq = 0.80*H_q + 0.20*H_t (Step0 proved tiny blend beats pure Hq on L18/L28)", "mult_default": 1.08, "mult_rules": [{"layers": [12, 35], "mult": 1.04, "types": ["v", "gate", "up"]}], "mult_schedule_desc": "mult=1.04 L12-35 v/gate/up; mult=1.08 otherwise", "p_default": 0.65, "p_rules": [{"layers": [0, 5], "p": 1.0, "types": ["q", "k", "v", "o"]}, {"layers": [6, 11], "p": 0.85, "types": ["q", "k", "v", "o"]}, {"layers": [12, 35], "p": 0.8, "types": ["v", "gate", "up"]}], "p_schedule_desc": "p=1.0 L0-5 q/k/v/o; p=0.85 L6-11 q/k/v/o; p=0.80 L12-35 v/gate/up; p=0.65 otherwise", "source_note": "sequential propagated H_q replay over exp92 TriMix cal256; lam=0.20 blend with teacher H_t from exp92 TriMix only; zero LAMBADA", "su_mode": "ridge", "su_refit_desc": "ridge-free exact post-BCD su_eff scaling: su_new = su_eff * diag(W_t H Q^T)/diag(Q H Q^T) (H_rot, no ridge), fp16-quantized, fallback default if RMS>rlim", "zero_lambada_calibration": true}`. Selection basis: allowed alpha in {0.0,0.5} (ridge/blend05) plus default control; tiny lam in {0.0,0.2}; strict mean3 AND OOD3 improvement vs v111 on L18.v/L18.up/L28.v/L28.gate with RMS<=33.5%; choose best mean3 then OOD3; Step0 proves lam=0.2 tiny blend beats pure H_q so lam=0.2 adopted; p=0.80 mult=1.04 su_refit_mode=ridge locked; p/mult schedule applied to flagged L12-35 v/gate/up with exp111 early-attn schedule preserved elsewhere; su_refit_mode applied globally..

### Step 1 — full 36-layer sequential propagated H_q replay quantization (`work/welq_col256_v113.pt`)

| metric | value |
|---|---:|
| n_matrices | 252 |
| total_params | 6945767424 |
| payload_bytes | 1736441856 |
| scale_bytes | 5455872 |
| lut_bytes | 256 |
| sign_bytes | 17408 |
| linear_payload_bytes | 1741897984 |
| file_bytes | 1742165501 |
| bpw_payload | 2.0 |
| bpw_linear | 2.0062842622471315 |
| bpw_file | 2.006592383131313 |
| nominal_2p00630_bytes | 1741911648 |
| capture_s | 451.7 |
| iter0_s | 680.9 |
| bcd_s | 357.7 |
| pack_s | 187.4 |
| bal_s | 276.5 |
| ctx_s | 0.2 |
| overhead_s | 465.0 |
| solve_sum_s | 1967.7 |
| save_s | 0.4 |
| wall_total_s | 2608.8 |
| max_rms | 0.3293 |
| mean_rms | 0.2956 |
| max_bit_error | 0.0 |
| n_over_33p5 | 0 |
| n_over_35 | 0 |
| refit_accept_count | 252 |
- Sequential wall breakdown: capture/forward replay 451.7 s + iter0 680.9 s + BCD 357.7 s + pack 187.4 s + bal 276.5 s + ctx 0.2 s + other 465.0 s = solve_sum 1967.7 s (+ checkpoint save 0.4 s); total wall 2608.8 s. Calibration: exact exp92 TriMix cal256 only, ZERO LAMBADA; source: sequential propagated H_q replay over exp92 TriMix cal256; lam=0.20 blend with teacher H_t from exp92 TriMix only; zero LAMBADA.

### Step 1b — strict reload from disk, assembly `work/model_v113/`, 252/252 integrity + kernel parity

- Untouched-checkpoint identity: v111 md5 `1d110ec6d3408a57792d3389a71ffb32`, v112 md5 `1d110ec6d3408a57792d3389a71ffb32`, v95 md5 `d61571d4b6bd044944ffb57624b7d65d` all unchanged; v113 md5 `92dadb945c5f714ed405a3332179406d` (file 1742165501 B, same size as v111 1742163069 B).
- Reload strictness: 252/252 matrices shape_ok, all words_repack_equal, all container_pack_equal; max |RMS_decoded - RMS_jsonl| = 4.93e-05 (<1e-4); max bit_error = 0.0e+00; 0/252 >33.5% and 0/252 >35% RMS.
- Overall RMS vs teacher: v113 mean/max 29.56%/32.93%; v111 29.36%/32.97%; v95 31.16%/33.42%; EXL3 29.81%/33.49%.

| family | n | mean RMS % | max RMS % | mean RMS % v111 | mean RMS % v95 | mean RMS % exl3 | max bit_error | shape_ok | words repack | container pack |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| down | 36 | 29.37 | 32.93 | 29.37 | 31.05 | 28.88 | 0.0e+00 | True | True | True |
| gate | 36 | 29.00 | 31.42 | 28.57 | 30.46 | 29.57 | 0.0e+00 | True | True | True |
| k | 36 | 29.52 | 32.67 | 29.49 | 31.24 | 30.43 | 0.0e+00 | True | True | True |
| o | 36 | 30.63 | 32.87 | 30.65 | 32.10 | 30.60 | 0.0e+00 | True | True | True |
| q | 36 | 29.49 | 32.58 | 29.46 | 31.22 | 30.30 | 0.0e+00 | True | True | True |
| up | 36 | 28.97 | 31.38 | 28.55 | 30.58 | 28.96 | 0.0e+00 | True | True | True |
| v | 36 | 29.95 | 32.78 | 29.46 | 31.48 | 29.91 | 0.0e+00 | True | True | True |

- Direct Col256-Par-v5 engine-kernel parity model.layers.0.self_attn.q_proj [4096, 4096]: cos=0.999999940, rel_L2=3.67e-07, maxdiff=3.81e-06 (cos>=0.999999 PASS, rel<=1e-5 PASS).
- Direct Col256-Par-v5 engine-kernel parity model.layers.35.mlp.down_proj [4096, 12288]: cos=1.000000119, rel_L2=3.86e-07, maxdiff=4.29e-06 (cos>=0.999999 PASS, rel<=1e-5 PASS).

### Step 2a — strict-reloaded `model_v113` 3-benchmark paired 20x1024 PPL/KLD

| bench | model | PPL | KLD (nats/tok) | n_tokens | source |
|---|---|---:|---:|---:|---|
| WT2 | teacher_bf16 | 10.2132 | 0.00000 | 20460 | exp_opt112/results/bench112.jsonl (upstream exp_opt111/results/bench111.jsonl) |
| WT2 | welq_v113 | 11.8879 | 0.29017 | 20460 | exp_opt113 fresh |
| WT2 | welq_v111 | 11.8573 | 0.30858 | 20460 | exp_opt112/results/bench112.jsonl (upstream exp_opt111/results/bench111.jsonl) |
| WT2 | welq_v95 | 11.8029 | 0.29873 | 20460 | exp_opt112/results/bench112.jsonl (upstream exp_opt111/results/bench111.jsonl) |
| WT2 | stock_exl3 | 12.1002 | 0.31168 | 20460 | exp_opt112/results/bench112.jsonl (upstream exp_opt111/results/bench111.jsonl) |
| C4 | teacher_bf16 | 15.3999 | 0.00000 | 20460 | exp_opt112/results/bench112.jsonl (upstream exp_opt111/results/bench111.jsonl) |
| C4 | welq_v113 | 17.4056 | 0.20861 | 20460 | exp_opt113 fresh |
| C4 | welq_v111 | 17.4057 | 0.22116 | 20460 | exp_opt112/results/bench112.jsonl (upstream exp_opt111/results/bench111.jsonl) |
| C4 | welq_v95 | 17.2485 | 0.20441 | 20460 | exp_opt112/results/bench112.jsonl (upstream exp_opt111/results/bench111.jsonl) |
| C4 | stock_exl3 | 18.0344 | 0.22538 | 20460 | exp_opt112/results/bench112.jsonl (upstream exp_opt111/results/bench111.jsonl) |
| OOD3 | teacher_bf16 | 27.4566 | 0.00000 | 20460 | exp_opt112/results/bench112.jsonl (upstream exp_opt111/results/bench111.jsonl) |
| OOD3 | welq_v113 | 31.0212 | 0.25329 | 20460 | exp_opt113 fresh |
| OOD3 | welq_v111 | 31.3124 | 0.27084 | 20460 | exp_opt112/results/bench112.jsonl (upstream exp_opt111/results/bench111.jsonl) |
| OOD3 | welq_v95 | 30.8646 | 0.24479 | 20460 | exp_opt112/results/bench112.jsonl (upstream exp_opt111/results/bench111.jsonl) |
| OOD3 | stock_exl3 | 31.3607 | 0.23818 | 20460 | exp_opt112/results/bench112.jsonl (upstream exp_opt111/results/bench111.jsonl) |
| 3-domain MEAN | teacher_bf16: PPL 17.6899 / KLD 0.00000 | welq_v113: PPL 20.1049 / KLD 0.25069 | welq_v111: PPL 20.1918 / KLD 0.26686 | welq_v95: PPL 19.9720 / KLD 0.24931 | stock_exl3: PPL 20.4984 / KLD 0.25842 |
- Wins vs Stock EXL3: PPL 3/3, KLD 2/3 = 5/6 (target >=5/6). vs v111: PPL 2/3, KLD 3/3. vs v95: PPL 0/3, KLD 1/3. 3-domain mean: v113 PPL 20.1049 vs EXL3 20.4984 (<20.4984 PASS); v113 KLD 0.25069 vs EXL3 0.25842 (<0.25842 PASS). Quality gate **PASS**.

| lm_head WT2 sanity check | PPL | KLD | |ΔPPL| | |ΔKLD| | pass (ΔPPL<=0.01, ΔKLD<=0.001) |
|---|---:|---:|---:|---:|---|
| v113 BF16 lm_head | 11.8879 | 0.29017 | - | - | - |
| v113 INT8-dequant lm_head | 11.8873 | 0.29043 | 0.000656 | 0.000262 | True |

### Step 2b — 4-task downstream zero-shot accuracy (N=500/task; v113 fresh + source-labelled siblings)

| task | model | acc % | target-pos KLD vs teacher | teacher top-1 agree % |
|---|---|---:|---:|---:|
| lambada | teacher_bf16 | 66.00 | 0.0000 | 100.00 |
| lambada | welq_v113 | 63.00 | 0.3894 | 76.80 |
| lambada | welq_v111 | 63.20 | 0.3755 | 78.00 |
| lambada | welq_v95 | 61.40 | 0.3764 | 75.00 |
| lambada | stock_exl3 | 68.20 | 0.3810 | 77.00 |
| hellaswag | teacher_bf16 | 61.60 | - | - |
| hellaswag | welq_v113 | 57.00 | - | - |
| hellaswag | welq_v111 | 57.60 | - | - |
| hellaswag | welq_v95 | 56.60 | - | - |
| hellaswag | stock_exl3 | 58.00 | - | - |
| arc | teacher_bf16 | 55.60 | - | - |
| arc | welq_v113 | 49.40 | - | - |
| arc | welq_v111 | 52.00 | - | - |
| arc | welq_v95 | 48.80 | - | - |
| arc | stock_exl3 | 50.40 | - | - |
| winogrande | teacher_bf16 | 62.60 | - | - |
| winogrande | welq_v113 | 62.60 | - | - |
| winogrande | welq_v111 | 59.20 | - | - |
| winogrande | welq_v95 | 58.00 | - | - |
| winogrande | stock_exl3 | 58.00 | - | - |

| model | Lambada % | HellaSwag % | ARC-C % | Winogrande % | 4-task mean acc % |
|---|---:|---:|---:|---:|---:|
| teacher_bf16 | 66.00 | 61.60 | 55.60 | 62.60 | 61.45 |
| welq_v113 | 63.00 | 57.00 | 49.40 | 62.60 | 58.00 |
| welq_v111 | 63.20 | 57.60 | 52.00 | 59.20 | 58.00 |
| welq_v95 | 61.40 | 56.60 | 48.80 | 58.00 | 56.20 |
| stock_exl3 | 68.20 | 58.00 | 50.40 | 58.00 | 58.65 |

| task | Δpp vs v111 | p vs v111 | Δpp vs v95 | p vs v95 | Δpp vs EXL3 | p vs EXL3 |
|---|---:|---:|---:|---:|---:|---:|
| lambada | -0.20 | 1 | +1.60 | 0.4608 | -5.20 | 0.002943 |
| hellaswag | -0.60 | 0.7709 | +0.40 | 0.8919 | -1.00 | 0.5601 |
| arc | -2.60 | 0.1654 | +0.60 | 0.8284 | -1.00 | 0.6785 |
| winogrande | +3.40 | 0.07116 | +4.60 | 0.01281 | +4.60 | 0.008555 |
- 4-task mean accuracy: v113 58.00% vs v95 56.20% (gate >= v95 56.2%: PASS); v111 58.00%, EXL3 58.65%, teacher 61.45%. Overall (N=2000 pooled) McNemar p vs v111 1, vs v95 0.04594, vs EXL3 0.4757.

### Step 3 — unchanged exp112 live engine on `welq_col256_v113.pt`: parity, throughput, VRAM, sample

| prompt | prompt_len | step-0 logits cos | step-0 max|diff| | token match | pass cos>=0.9999 |
|---|---:|---:|---:|---|---|
| Question: What is the capital of France? Answer:… | 16 | 0.9999308 | 0.2746 | 32/32 | True |
| Write a short Python function to compute Fibonac… | 14 | 0.9999714 | 0.2064 | 32/32 | True |
- Total token match: 64/64 across both prompts; engine logit parity gate cos>=0.9999 **PASS**.

| ctx | eager ms/tok | eager tok/s | graph ms/tok | graph tok/s | n_tokens | prefill_s |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 9.471 | 105.6 | 9.239 | 108.2 | 128 | 1.17 |
| 2048 | 10.275 | 97.3 | 10.077 | 99.2 | 128 | 19.75 |
| 8192 | 12.025 | 83.2 | 11.806 | 84.7 | 128 | 86.87 |
- Throughput gates: ctx128 graph 108.2 tok/s vs >=105 PASS; ctx2048 graph 99.2 tok/s vs >=90 PASS; ctx8192 84.7 tok/s. VRAM at ctx2048: **4.370 GB** vs <=4.5 GB gate PASS (exp112 4.370 GB; final peak incl ctx8192 caches 4.991 GB).

| ctx | linear | attn | norms_rope_silu | lm_head | embed | misc/graph | graph total |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 7.875 | 0.359 | 0.193 | 1.008 | 0.006 | -0.202 | 9.239 |
| 2048 | 7.846 | 1.112 | 0.194 | 1.008 | 0.006 | -0.089 | 10.077 |
| 8192 | 7.847 | 2.782 | 0.195 | 1.008 | 0.006 | -0.032 | 11.806 |

**Coherent live-engine sample (prompt 0):**
```text
 Paris.  The capital of France is Paris.  The capital of France is Paris.  The capital of France is Paris.  The capital of France is
```

### Final All-Green Gate (computed)

- **Format & Integrity**: exact bpw_linear 2.006284262 (2.006284), 252/252 bit_error==0, 0/252 >35% RMS, max RMS dev 4.93e-05, kernel parity PASS, engine logit cos>=0.9999: **PASS**.
- **Quality**: >=5/6 PPL/KLD wins vs Stock EXL3 (5/6: PPL 3/3, KLD 2/3), 3-domain mean PPL 20.1049 < 20.4984 (PASS), 3-domain mean KLD 0.25069 < 0.25842 (PASS), 4-task mean acc 58.00% >= v95 56.20% (PASS): **PASS**.
- **Speed**: ctx128 graph 108.2 tok/s >=105 (PASS), ctx2048 graph 99.2 tok/s >=90 (PASS), VRAM 4.370 GB <=4.5 GB (PASS): **PASS**.
- **ALL-GREEN: PASS**.

### Status summary
- Format & Integrity: **PASS** (bpw_linear 2.006284262, 252/252 bit_error0, 0/252 >35% RMS, max RMS dev 4.93e-05, kernel parity PASS, engine step-0 cos≥0.9999 PASS).
- Quality: **PASS** (wins 5/6, mean PPL 20.1049 <20.4984, mean KLD 0.25069 <0.25842); Downstream: **PASS** (4-task mean 58.00% vs v95 56.20%).
- Speed/VRAM: **PASS** (108.2 tok/s @128, 99.2 tok/s @2048, 84.7 tok/s @8192, 4.370 GB @ctx2048).
- **ALL-GREEN: PASS**.
