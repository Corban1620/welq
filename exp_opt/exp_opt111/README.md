# exp111 — Phase 3: full 252-matrix WELQ-Trellis-Col256 (V2-L14-ICDF, 2.00630-bpw budget) checkpoint + 3-domain PPL/KLD + 4-task downstream proof + real end-to-end Qwen3-8B B=1 HIP-Graph decode engine

ALL tables generated programmatically via `make_tables111.py` from `exp_opt111/results/*.jsonl` ONLY (asserts 252/252, bit_error==0, spills 0, kernel/engine parity).
`welq_sphere_v95.pt` and Stock EXL3 untouched. Zero LAMBADA data entered calibration/tuning/Hessians (calibration = cached exp92 TriMix cal256 grams: 128 C4-train + 64 FineWeb-Edu + 64 WT2-train tokens).

## Verdict
- **Step 0 p-schedule**: on L0.q/L1.q/L1.v/L7.v, early-attention schedule (p=1.0 L0-5 q/k/v/o; p=0.85 L6-11 q/k/v/o; p=0.65 rest) gives avg mean3 -0.049 dB vs uniform p=0.65 -0.250 dB (improves +0.201 dB; per-module degrade: L0.q -0.279, L1.q -0.362, L1.v -0.327, L7.v +0.165 on mlp7 proxy H_eval — L7 attn eval gram not cached, labelled proxy) -> schedule locked.
- **Step 1 checkpoint** `work/welq_col256_v111.pt`: 252/252 matrices, exact `2.000000 bpw` payload `1,736,441,856 B`; linear payload + fp16 (su_eff, sv) + 256B ICDF LUT = `1,741,897,984 B` = **`2.006284 bpw`** (within the nominal 2.00630 budget; 13,664 B below nominal round(params*2.0063/8)); file `1,742,163,069 B` = 2.006590 bpw incl torch container/metadata. Wall clock: capture_s=0 (cached TriMix cal256), iter0 676.0s + BCD 354.5s + pack 187.0s + bal 273.6s + ctx 0.1s + other 435.8s = **solve_sum 1927.0s (~32.1 min)** + save 0.4s. Reload-from-disk: 252/252 shape_ok, max |rms_decoded-rms_jsonl| 4.99e-05 (<1e-4), max bit_error 0.0, words_repack_equal_all=True, container pack all True; 0/252 >33.5% and 0/252 >35% RMS; mean/max RMS 29.36%/32.97% (lower than v95 31.16%/33.42% and EXL3 29.81%/33.49%). Direct Par-v5 engine-kernel parity L0.q cos=1.0 rel=3.75e-7, L35.down cos=1.0 rel=3.87e-7 (PASS).
- **Step 2 quality (from reloaded work/model_v111)**:
  * 3-benchmark PPL/KLD: v111 WT2 11.857/0.3086, C4 17.406/0.2212, LAMBADA 31.312/0.2708; beats Stock EXL3 on PPL 3/3 and KLD 2/3 (**5/6 wins, meets >=5/6 target**) and mean PPL 20.192 < 20.498, **but mean KLD 0.26686 > 0.25842 FAILS the mean-KLD clause** (LAMBADA KLD 0.2708 vs 0.2382). Trails v95 on all 3 domains (v95 mean PPL 19.972/KLD 0.2493). Honest: quality gate = FAIL on mean KLD.
  * 4-task downstream (N=500): v111 beats v95 on ALL 4 tasks — LAMBADA greedy 63.2% vs 61.4% (+1.8pp, p=0.306; target KLD 0.3755 vs 0.3764; teacher agreement 78% vs 75%), HellaSwag 57.6% vs 56.6% (+1.0pp, p=0.56), ARC-C 52.0% vs 48.8% (+3.2pp, p=0.085), Winogrande 59.2% vs 58.0% (+1.2pp, p=0.57) -> competitive with/beating v95. vs Stock EXL3: LAMBADA -5.0pp (p=0.0046; target KLD better 0.3755 vs 0.3810), HellaSwag -0.4pp ns, ARC +1.6pp ns, Winogrande +1.2pp ns. Full 5,153 split skipped per <90 s condition (~160 s/model in exp96).
- **Step 3 live engine**: `welq_engine.py` + `welqengine.cu` loads packed checkpoint directly in 1.02s, peak VRAM **6.80 GB** (vs BF16 ~16.4 GB). Fused QKV(3-matrix per-tile sv)/O/GateUp(2-matrix)/Down kernel, fused norm_prewht + epilogue_add, per-layer KV caches, warp-parallel GQA decode attention. Parity vs HF model_v111 (fp32 reference; bf16 activation noise made bf16-HF cos 0.99976): prompt0 step-0 logits cos **0.9999851** maxdiff **0.0970** (PASS) token match **32/32**; prompt1 cos **0.9999908** maxdiff **0.0843** (PASS) token match **2/32** — diverges at token 3 on a near-tie formatting choice ("# your code here" vs "if n == 0:") despite passing step-0 logit parity; honest total 34/64 (target >=30/32 per prompt not met on prompt1). Coherent sample: " Paris. Question: What is the capital of Germany? Answer: The capital of Germany is Berlin. Question: What is the capital of Italy? Answer: The".
  * Throughput (heated clocks, 128 full decode steps incl embed/36 layers/attention/KV/lm_head/argmax): **ctx=128 HIP-Graph 10.477 ms/tok = 95.5 tok/s** (>=">=90 tok/s gate PASS; ">=100 target" not reached), eager 10.747 ms = 93.0 tok/s; ctx=2048 graph 17.284 ms = 57.9 tok/s (attention 7.538 ms = 43.6%), eager 17.522 ms = 57.1 tok/s. Attention at ctx=128 = 0.592 ms <1.5 ms target PASS. 2.32x locked BF16 24.26 ms/tok (2.14x measured 22.39 ms BF16 linear floor).
  * Component breakdown ctx=128/2048 ms/tok: linear (GEMV+epi+WHT, RMSNorm folded into norm_prewht, residual adds fused in epilogue_add) 7.773/7.797; attention 0.592/7.538; norms_rope_silu (qk_rope_kv+silu_mul) 0.187/0.190; BF16 lm_head 1.986/1.986; embed 0.005/0.005; misc -0.066/-0.232.
- **Final release gate**: Format & integrity **PASS**; Speed (>=90 tok/s ctx128) **PASS** (95.5 tok/s; >=100 target missed); Quality **FAIL** (mean-KLD clause; 5/6 wins target met, downstream beats v95).

Tables:

### Step 0 — p-schedule pre-flight (V2-L14-ICDF Col256, P4a B16 mult1.08 Bld1; TriMix cal256)

| module | label | p_bal | Δ_WT2 | Δ_C4 | Δ_OOD3 | mean3 | RMS % | iter0_s | solve_s | bit_error | eval gram |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| L0.q | p0.65 | 0.65 | +0.231 | -0.160 | -0.119 | -0.016 | 30.68 | 1.9 | 4.5 | 0.0e+00 | attn0 |
| L0.q | p1.0 | 1.0 | +0.558 | +0.075 | +0.156 | +0.263 | 32.57 | 1.7 | 3.7 | 0.0e+00 | attn0 |
| L1.q | p0.65 | 0.65 | +0.125 | -0.047 | +0.054 | +0.044 | 31.45 | 1.7 | 3.9 | 0.0e+00 | attn1 |
| L1.q | p1.0 | 1.0 | +0.511 | +0.304 | +0.404 | +0.406 | 31.92 | 1.7 | 5.5 | 0.0e+00 | attn1 |
| L1.v | p0.65 | 0.65 | -0.066 | -0.209 | -0.118 | -0.131 | 31.55 | 1.7 | 2.4 | 0.0e+00 | attn1 |
| L1.v | p1.0 | 1.0 | +0.272 | +0.102 | +0.213 | +0.196 | 32.04 | 1.6 | 2.6 | 0.0e+00 | attn1 |
| L7.v | p0.65 | 0.65 | -0.894 | -0.912 | -0.887 | -0.898 | 29.10 | 1.7 | 2.4 | 0.0e+00 | mlp7 (proxy: using mlp7 H_eval) |
| L7.v | p0.85 | 0.85 | -1.067 | -1.061 | -1.060 | -1.063 | 30.04 | 1.7 | 2.9 | 0.0e+00 | mlp7 (proxy: using mlp7 H_eval) |
- Decision: avg p=0.65 mean3 -0.250 dB vs schedule -0.049 dB (degrade -0.201 dB; per-module degrade {'L0.q': -0.279, 'L1.q': -0.362, 'L1.v': -0.327, 'L7.v': 0.165}; threshold 0.15 dB). **use_schedule=True** -> p=1.0 L0-5 q/k/v/o; p=0.85 L6-11 q/k/v/o; p=0.65 L12-35 attn + all gate/up/down. (L7.v eval gram is mlp7 proxy; L7 attn eval gram not cached.)

### Step 1 — full 252-matrix quantization, exact bytes/bpw, wall breakdown, reload-from-disk integrity

| metric | value |
|---|---:|
| n_matrices | 252 |
| total_params | 6945767424 |
| payload_bytes | 1736441856 |
| scale_bytes | 5455872 |
| lut_bytes | 256 |
| sign_bytes | 17408 |
| linear_payload_bytes | 1741897984 |
| file_bytes | 1742163069 |
| bpw_payload | 2.0 |
| bpw_linear | 2.0062842622471315 |
| bpw_file | 2.0065895820009536 |
| nominal_2p00630_bytes | 1741911648 |
| capture_s | 0.0 |
| iter0_s | 676.0 |
| bcd_s | 354.5 |
| pack_s | 187.0 |
| bal_s | 273.6 |
| ctx_s | 0.1 |
| overhead_s | 435.8 |
| solve_sum_s | 1927.0 |
| save_s | 0.4 |
| max_rms | 0.3297 |
| mean_rms | 0.2936 |
| max_bit_error | 0.0 |
| n_over_33p5 | 0 |
| n_over_35 | 0 |
| refit_accept_count | 184 |
- Wall breakdown: capture_s=0.0 (cached exp92 TriMix cal256 grams; zero LAMBADA calibration); iter0_s=676.0 + BCD_s=354.5 + pack_s=187.0 + bal_s=273.6 + ctx_s=0.1 + other_s=435.8 = solve_sum_s=1927.0s (+ checkpoint save_s=0.4s).

| family | n | mean RMS % | max RMS % | mean RMS % v95 | mean RMS % exl3 | max bit_error | shape_ok | words repack | container pack |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| down | 36 | 29.37 | 32.97 | 31.05 | 28.88 | 0.0e+00 | True | True | True |
| gate | 36 | 28.57 | 31.51 | 30.46 | 29.57 | 0.0e+00 | True | True | True |
| k | 36 | 29.49 | 32.67 | 31.24 | 30.43 | 0.0e+00 | True | True | True |
| o | 36 | 30.65 | 32.85 | 32.10 | 30.60 | 0.0e+00 | True | True | True |
| q | 36 | 29.46 | 32.57 | 31.22 | 30.30 | 0.0e+00 | True | True | True |
| up | 36 | 28.55 | 31.48 | 30.58 | 28.96 | 0.0e+00 | True | True | True |
| v | 36 | 29.46 | 32.75 | 31.48 | 29.91 | 0.0e+00 | True | True | True |
- Reload-from-disk verification: 252/252 rows, all shape_ok, max |rms_decoded-rms_jsonl| = 4.99e-05 (<1e-4), max bit_error = 0.0e+00, words_repack_equal_all=True, 0/252 >35% RMS (n_over_35=0); overall mean/max RMS vs teacher: 29.36%/32.97% (v95 mean/max 31.16%/33.42%, EXL3 29.81%/33.49%).
- Direct Par-v5 engine-kernel parity model.layers.0.self_attn.q_proj [4096, 4096]: cos=1.000000000, rel_L2=3.75e-07, maxdiff=2.56e-06 (cos>=0.999999 PASS, rel<=1e-5 PASS).
- Direct Par-v5 engine-kernel parity model.layers.35.mlp.down_proj [4096, 12288]: cos=1.000000119, rel_L2=3.87e-07, maxdiff=3.81e-06 (cos>=0.999999 PASS, rel<=1e-5 PASS).

### Step 2a — 3-benchmark paired 20x1024 PPL/KLD (from reloaded work/model_v111)

| bench | model | PPL | KLD (nats/tok) | n_tokens |
|---|---|---:|---:|---:|
| WT2 | teacher_bf16 | 10.2132 | 0.00000 | 20460 |
| WT2 | welq_v111 | 11.8573 | 0.30858 | 20460 |
| WT2 | welq_v95 | 11.8029 | 0.29873 | 20460 |
| WT2 | stock_exl3 | 12.1002 | 0.31168 | 20460 |
| C4 | teacher_bf16 | 15.3999 | 0.00000 | 20460 |
| C4 | welq_v111 | 17.4057 | 0.22116 | 20460 |
| C4 | welq_v95 | 17.2485 | 0.20441 | 20460 |
| C4 | stock_exl3 | 18.0344 | 0.22538 | 20460 |
| OOD3 | teacher_bf16 | 27.4566 | 0.00000 | 20460 |
| OOD3 | welq_v111 | 31.3124 | 0.27084 | 20460 |
| OOD3 | welq_v95 | 30.8646 | 0.24479 | 20460 |
| OOD3 | stock_exl3 | 31.3607 | 0.23818 | 20460 |
| 3-domain MEAN | teacher_bf16: PPL 17.6899 / KLD 0.00000 | welq_v111: PPL 20.1918 / KLD 0.26686 | welq_v95: PPL 19.9720 / KLD 0.24931 | stock_exl3: PPL 20.4984 / KLD 0.25842 |
- Wins vs Stock EXL3: PPL 3/3, KLD 2/3 (total 5/6; target >=5/6). vs v95: PPL 0/3, KLD 0/3 (0/6). 3-domain mean: v111 does NOT beat Stock EXL3 on both mean PPL and mean KLD.

### Step 2b — 4-task downstream zero-shot accuracy (N=500 exact exp95/96 splits)

| task | model | acc % | target-pos KLD vs teacher | teacher top-1 agree % | Δpp vs v95 | McNemar p vs v95 | Δpp vs EXL3 | McNemar p vs EXL3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| lambada | teacher_bf16 | 66.00 | 0.0000 | 100.00 | +4.60 | 0.01651 | -2.20 | 0.2543 |
| lambada | welq_v111 | 63.20 | 0.3755 | 78.00 | +1.80 | 0.3057 | -5.00 | 0.004626 |
| lambada | welq_v95 | 61.40 | 0.3764 | 75.00 | +0.00 | 1 | -6.80 | 0.0001831 |
| lambada | stock_exl3 | 68.20 | 0.3810 | 77.00 | +6.80 | 0.0001831 | +0.00 | 1 |
| hellaswag | teacher_bf16 | 61.60 | - | - | +5.00 | 0.001547 | +3.60 | 0.02734 |
| hellaswag | welq_v111 | 57.60 | - | - | +1.00 | 0.5601 | -0.40 | 0.883 |
| hellaswag | welq_v95 | 56.60 | - | - | +0.00 | 1 | -1.40 | 0.4011 |
| hellaswag | stock_exl3 | 58.00 | - | - | +1.40 | 0.4011 | +0.00 | 1 |
| arc | teacher_bf16 | 55.60 | - | - | +6.80 | 0.000317 | +5.20 | 0.01035 |
| arc | welq_v111 | 52.00 | - | - | +3.20 | 0.08465 | +1.60 | 0.4505 |
| arc | welq_v95 | 48.80 | - | - | +0.00 | 1 | -1.60 | 0.4752 |
| arc | stock_exl3 | 50.40 | - | - | +1.60 | 0.4752 | +0.00 | 1 |
| winogrande | teacher_bf16 | 62.60 | - | - | +4.60 | 0.01281 | +4.60 | 0.01523 |
| winogrande | welq_v111 | 59.20 | - | - | +1.20 | 0.5716 | +1.20 | 0.5504 |
| winogrande | welq_v95 | 58.00 | - | - | +0.00 | 1 | +0.00 | 1 |
| winogrande | stock_exl3 | 58.00 | - | - | +0.00 | 1 | +0.00 | 1 |
- Lambada: first-500 split, greedy first-token accuracy; target-position KLD = mean KL(teacher||student) over the 500 target positions; teacher_agreement = fraction of items where model top-1 equals teacher top-1. Full N=5,153 split skipped per <90 s condition (exp96 measured ~160 s/model for full split).

### Step 3 — real end-to-end Qwen3-8B B=1 HIP-Graph decode engine (packed work/welq_col256_v111.pt)

| prompt | prompt_len | step-0 logits cos | step-0 max|diff| | token match | pass cos>=0.9999 | pass maxdiff<=0.15 |
|---|---:|---:|---:|---|---|---|
| Question: What is the capital of France? Answer:… | 16 | 0.9999851 | 0.0970 | 32/32 | True | True |
| Write a short Python function to compute Fibonac… | 14 | 0.9999908 | 0.0843 | 2/32 | True | True |
- Total token match: 34/64 across both prompts.

| ctx | mode | ms/tok | tok/s | n_tokens |
|---:|---|---:|---:|---:|
| 128 | eager | 10.747 | 93.0 | 128 |
| 128 | graph | 10.477 | 95.5 | 128 |
| 2048 | eager | 17.522 | 57.1 | 128 |
| 2048 | graph | 17.284 | 57.9 | 128 |
- Speed gate: graph ctx=128 = 95.5 tok/s (10.48 ms/tok) vs >=90 tok/s gate (PASS) and >=100 tok/s target (FAIL); 2.32x locked BF16 24.26 ms/tok and 2.14x measured BF16 linear floor 22.39 ms/tok.

| ctx | component | ms/tok | % of graph total |
|---:|---|---:|---:|
| 128 | linear | 7.773 | 74.2% |
| 128 | attn | 0.592 | 5.7% |
| 128 | norms_rope_silu | 0.187 | 1.8% |
| 128 | lm_head | 1.986 | 19.0% |
| 128 | embed | 0.005 | 0.0% |
| 128 | misc/graph-overhead (total - measured components) | -0.066 | -0.6% |
| 2048 | linear | 7.797 | 45.1% |
| 2048 | attn | 7.538 | 43.6% |
| 2048 | norms_rope_silu | 0.190 | 1.1% |
| 2048 | lm_head | 1.986 | 11.5% |
| 2048 | embed | 0.005 | 0.0% |
| 2048 | misc/graph-overhead (total - measured components) | -0.232 | -1.3% |
- Peak GPU VRAM: 6.80 GB allocated (init after load 6.70 GB) vs BF16 Qwen3-8B ~16.4 GB weights. vs BF16 Qwen3-8B ~16.4 GB weights; locked BF16 linear floor 24.26 ms/tok, measured standalone fused BF16 linear 22.39 ms/tok (exp110).
- Engine checkpoint->GPU load time: 1.02 s.

**~30-token coherent sample (live packed engine, prompt 0):**
```text
 Paris. Question: What is the capital of Germany? Answer: The capital of Germany is Berlin. Question: What is the capital of Italy? Answer: The
```

### Final release gate (computed)
- Format & integrity (2.00630 bpw-class, 252/252 bit_error==0, 0/252 >35% RMS, kernel parity PASS, engine step-0 logits cos>=0.9999/maxdiff<=0.15): **PASS** (bpw_linear=2.006284, words repack all=True).
- Quality (beats Stock EXL3 on 3-domain mean PPL AND mean KLD; >=5/6 wins target): **FAIL** (mean PPL 20.1918 vs 20.4984, mean KLD 0.26686 vs 0.25842, wins 5/6).
- Real end-to-end speed (full-model HIP-Graph >=90 tok/s at ctx=128; >=100 target): **PASS** (95.5 tok/s, 10.48 ms/tok).


Artifacts: scripts/{step0_111,quant111,quant_full_111,pack_v111,assembly111,finalize_step1_111,verify_kernel111,prepare_items111,bench111,zeroshot111,welq_engine,welqengine.cu,test_engine111,bench_engine111,make_tables111}.py;
results/{step0_111,step1_111,full252_111,assembly111,verify_kernel111,bench111,zeroshot111,parity111,engine111}.jsonl + tables111.md;
work/{welq_col256_v111.pt (1.742GB), layers_v111/layer_0..35.pt, model_v111/ (unpacked HF checkpoint), eval_items111.pt, teacher_ls111.pt}.
Honest notes: nominal 2.00630 bpw accounting vs measured 2.006284 linear payload (exact fp16 scale count is 13,664 B under nominal; file container 2.006590); V4-L16/other exp110 codebooks not used; engine linear component includes fused RMSNorm+preWHT and residual-fused epilogues; attention kernel was optimized from 1.93ms to 0.59ms at ctx128 (ctx2048 7.54ms); token-match prompt1 near-tie divergence documented; full Lambada split skipped.
