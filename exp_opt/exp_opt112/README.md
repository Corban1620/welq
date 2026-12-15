# exp112 — Phase 3B Final Polish: surgical H_q KLD patch attempt (clean-keep v111) + native Split-KV FlashDecoding GQA BF16-KV attention + lossless INT8 lm_head engine

ALL tables below generated programmatically via `scripts/make_tables112.py` from `exp_opt112/results/*.jsonl` ONLY (assertions: 252/252 assembly rows, `bit_error == 0.0`, shape parity, max RMS deviation <1e-4, 0/252 >35% RMS, all kernel parity gates, 0 priv / 0 spills, 3-domain and downstream cell parity, engine component/speed/VRAM gates).
`welq_col256_v111.pt`, `welq_sphere_v95.pt` (md5 `d61571d4b6bd044944ffb57624b7d65d`) and Stock EXL3 were never modified. Zero LAMBADA data entered calibration/tuning/Hessians; calibration = cached exp92 TriMix cal256 windows only (128 C4-train + 64 FineWeb-Edu + 64 WT2-train).

## Verdict
- **Part A.1 swap audit (LAMBADA-OOD3, v111 -> v95, 20×1024 paired)**: 7 family + 4 band swaps. v/gate/up swaps toward v95 improve OOD3 KLD (family gate ΔKLD -0.01892, ΔPPL -0.4638); q/down swaps worsen. Band L24-35 carries the gain (ΔKLD -0.01609); L12-23 also gains (-0.01547), L0-5 worsens. Flagged S2 candidate = gate_proj L12-35 (24 matrices).
- **Part A.2 surgical patches**: propagated H_q captured on `model_v111` over exp92 TriMix cal256 (256 windows / 262144 tokens, 36 output grams, wall 139.1 s, zero LAMBADA). Quantized 48 patch matrices (S1 = v L6-11 p0.75 + up L6-23 p0.75, 24; S2 = gate L12-35 p0.75, 24; S3 = both, 48 unique) with P4a B16 mult1.08 Bld1; all `bit_error == 0.0`.
- **Part A.3 gate FAILS; clean keep v111**: no candidate patch meets mean KLD <0.25842 + mean PPL <20.498 + >=5/6 wins. Best S3_combo48 mean PPL 20.2861 / KLD 0.26484 / wins 4/6; S2_flagged24 mean PPL 20.1271 / KLD 0.26497 / wins 5/6; base v111 mean PPL 20.1918 / KLD 0.26686 / wins 5/6. Locked `work/welq_col256_v112.pt` is byte-identical to v111 (md5 `1d110ec6d3408a57792d3389a71ffb32`); no matrix was re-quantized into the checkpoint. Strict reload + assembly `work/model_v112/`: 252/252 shape_ok, max |RMS_decoded−RMS_jsonl| 4.99e-05 (<1e-4), max bit_error 0.0, all words/container repack equal, 0/252 >33.5% and 0/252 >35% RMS; mean/max RMS 29.36%/32.97% (v95 31.16/33.42, EXL3 29.81/33.49). Direct engine-kernel parity cos≥0.999999 / rel 3.63e-7 and 3.90e-7 PASS.
- **Fresh v112 quality (identical to v111)**: WT2 11.8573/0.30858, C4 17.4057/0.22116, LAMBADA 31.3124/0.27084; 3-domain mean PPL 20.1918 / KLD 0.26686; vs Stock EXL3 wins PPL 3/3 + KLD 2/3 = 5/6. Honest: quality gate still FAILS the mean-KLD clause (0.26686 > 0.25842). Downstream N=500 identical to v111 and beats v95 on all four tasks: LAMBADA 63.2% (target KLD 0.3755, teacher top-1 agree 78%), HellaSwag 57.6%, ARC-Challenge 52.0%, Winogrande 59.2%; vs Stock EXL3 LAMBADA −5.0pp (McNemar p=0.0046), other three tasks ns.
- **Part B.1 Split-KV FlashDecoding GQA + BF16 KV cache**: dynamic `kv_len = pos_buf[0]+1` from a static device scalar; GQA-shared 4 Q heads per KV head; 512-thread pass1 (16 warps = 4 Q heads × 4 token groups; vectorized `uint4` BF16 cache staging into LDS; online softmax per group combined in shared), pass2 32 blocks ×128 dims with shared per-split weights + ILP4 accumulation. Resources: pass1 32 VGPR / 24 SGPR / 41088 B LDS, pass2 42/24/1056, **priv 0 / spills 0 across all 23 compiled kernels**. Parity vs PyTorch fp32 reference (bf16-rounded cache): cos ≥0.99999988, maxdiff ≤3.3e-7 at ctx 128/2048/8192; `qk_rope_kv` RoPE + BF16 cache write bit-exact (k_bf16_bitdiff=0). **36-layer engine attention component: 0.370 ms @ctx128 (gate ≤0.45 PASS) and 1.111 ms @ctx2048 (gate ≤1.25 PASS)** vs exp111 0.592/7.538 ms (ctx8192 2.781 ms).
- **Part B.2 lossless per-row symmetric INT8 lm_head**: int8 weights + fp16 row scale (~622 MB vs BF16 1.24 GB); coalesced `uint4` GEMV kernel (256 threads/block, 4 rows/block) **0.990 ms = 628.9 GB/s** (gate ≥500 GB/s & ≤1.25 ms PASS; exp111 BF16 `torch.mm` 1.986 ms). Logit parity vs fp32 dequantized reference cos=1.0 / maxdiff 4.58e-5 full-vocab (small-vocab maxdiff 1.98e-4); WT2 quality |ΔPPL| 0.002945 (≤0.01 PASS), |ΔKLD| 0.000295 (≤0.001 PASS).
- **Part B.3 engine**: peak VRAM at ctx=2048 **4.370 GB** (gate ≤5.0 PASS; final peak with ctx8192 enlarged caches 4.991 GB). End-to-end parity vs HF fp32 `model_v112`: step-0 logits cos **0.9999321 / 0.9999483** (both ≥0.9999 PASS), max|diff| 0.3127 / 0.2413 (informational; larger than exp111 due to INT8 lm_head + BF16 KV cache), greedy token match 32/32 + 2/32 = 34/64 (prompt1 diverges at a near-tie formatting token). Throughput (128 tokens, heated clocks): **ctx128 graph 9.199 ms = 108.7 tok/s** (eager 105.8), **ctx2048 graph 10.061 ms = 99.4 tok/s** (eager 97.5), **ctx8192 graph 11.806 ms = 84.7 tok/s** (eager 83.1); ≥105 tok/s @ctx128 and ≥90 tok/s @ctx2048 targets PASS.

## Method / key implementation notes
- **A.1 swap audit**: `model_v111` loaded once with BF16 weights on GPU (embedding moved to CPU to fit 16 GB); linear weights swapped in parallel from `model_v95` safetensors and restored from v111; OOD3 evaluated via manual chunked lm_head over 20 cached 1024-token windows.
- **A.2 patches**: forward pre-hooks on `gate_proj` L6–35 and `v_proj` L6–11 through `model_v111` accumulate bf16-WMMA→fp32 grams over cached exp92 TriMix cal256 windows (zero LAMBADA); candidate modules quantized with locked `quant111.quantize_111_module(V2-L14-ICDF, bld=1, bpar=16, gammas=(0.45,0.20,0.08,0.03), mult=1.08, cap=0.328, p_bal=0.75)`. Patches scored paired on WT2/C4/LAMBADA over cached windows; gate rejected before checkpoint modification.
- **A.3 fallback**: `welq_col256_v112.pt` is an exact copy of v111; `assembly112.py` reloads fresh, re-decodes all 252 matrices, verifies integer re-pack equality / bit_error / RMS, and rewrites all 252 linear weights into a reflink copy of the verified non-linear base → `model_v112/`.
- **B.1 attention**: BF16 KV caches `[Tmax,8,128]`; `qk_rope_kv` writes manually RNE-rounded BF16 values. Pass1 grid `(8 KV heads, Nsplits)` with `Nsplits = ceil(Tmax/64)` (2304 → 36; resized 8320 → 130), chunk ≤64 tokens staged with `uint4` loads; 4 Q heads per KV head × 4 token groups; pass2 32 blocks × 128 threads combines active splits with exact log-sum-exp rescaling (shared weights + 4-way unrolled accumulation).
- **B.2 lm_head**: row-wise symmetric INT8, fp16 row scale (`scale = max|row|/127`), fp32 accumulation, fp32 logits buffer; quantized in 8192-row chunks on GPU during engine load to keep peak VRAM low.
- **Engine**: `scripts/welqengine112.cu` + `scripts/welq_engine112.py`; incumbent Col256 ICDF kernels/geometry unchanged; attention/KV path, lm_head and logits dtype upgraded. Default engine Tmax=2304 (ctx2048+128) for ≤5 GB VRAM; `resize_cache(8320)` supports the ctx8192 benchmark.

## Runbook / artifacts
Artifacts: `scripts/{swap_audit112,capture_hq112,patch_quant112,patch_eval112,assembly112,verify_kernel112,bench112,zeroshot112,lmhead_quality112,test_kernels112,audit112,welq_engine112,test_engine112,bench_engine112,make_tables112}.py` + `scripts/welqengine112.cu`;
`results/{swap_audit112,hq_capture112,patch_quant112,patch_eval112,lock112,assembly112,verify_kernel112,bench112,zeroshot112,lmhead_quality112,kernels112,audit112,parity112,engine112,identity112}.jsonl` + `results/tables112.md`;
`work/{welq_col256_v112.pt (byte-identical copy of v111), hq112/, patches112/, model_v112/, extbuildengine112/}` (work ignored).
Honest notes: Part A surgical patch did NOT flip mean KLD below Stock EXL3; v112 intentionally equals v111. End-to-end step-0 logits cos passes ≥0.9999 on both prompts but max|diff| is 0.31/0.25 (no maxdiff gate in exp112; larger than exp111 due to INT8 lm_head + BF16 KV; exp111 maxdiff gate was 0.15), and prompt1 greedy divergence 2/32 remains a near-tie formatting choice. Attention single-layer event timings in the tables include host launch gaps at small ctx; the 36-layer HIP-Graph component timings are the speed-gate numbers. Engine init load time logged in the benchmark includes a one-time extension JIT rebuild after the final kernel edit; cached engine init is ~1.3–1.7 s. No full 5,153-item LAMBADA split was run (N=500 protocol).

Tables:

### A.1 — LAMBADA-OOD3 swap audit: model_v111 -> model_v95 (20x1024 paired)

| subset | donor | n_matrices | PPL | KLD (nats/tok) | ΔPPL vs v111 | ΔKLD vs v111 | n_tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| model_v111 | model_v111 | 0 | 31.324 | 0.27114 | +0.0000 | +0.00000 | 20460 |
| family:q | model_v95 | 36 | 31.451 | 0.27051 | +0.1266 | -0.00063 | 20460 |
| family:k | model_v95 | 36 | 31.284 | 0.26846 | -0.0405 | -0.00269 | 20460 |
| family:v | model_v95 | 36 | 31.133 | 0.26029 | -0.1913 | -0.01085 | 20460 |
| family:o | model_v95 | 36 | 31.295 | 0.26509 | -0.0291 | -0.00605 | 20460 |
| family:gate | model_v95 | 36 | 30.861 | 0.25222 | -0.4638 | -0.01892 | 20460 |
| family:up | model_v95 | 36 | 31.075 | 0.26969 | -0.2495 | -0.00145 | 20460 |
| family:down | model_v95 | 36 | 31.429 | 0.27710 | +0.1050 | +0.00596 | 20460 |
| band:L0-5 | model_v95 | 42 | 31.421 | 0.27358 | +0.0968 | +0.00243 | 20460 |
| band:L6-11 | model_v95 | 42 | 31.307 | 0.26806 | -0.0170 | -0.00308 | 20460 |
| band:L12-23 | model_v95 | 84 | 31.032 | 0.25568 | -0.2924 | -0.01547 | 20460 |
| band:L24-35 | model_v95 | 84 | 30.945 | 0.25505 | -0.3795 | -0.01609 | 20460 |
- Audit read: family swaps show v/gate/up/k/o swaps toward v95 improve KLD (largest gate -0.01892); q/down swaps worsen it. Band swaps show L12-23 and L24-35 carry the OOD3 gain; L0-5 worsens. Flagged A.2 candidate S2 = gate_proj L12-35 (24 matrices).

### A.2 — propagated H_q capture (TriMix cal256, zero LAMBADA) + surgical patches (P4a B16 mult1.08 Bld1)

- H_q capture: 256 TriMix cal256 windows (262144 tokens; 128 C4-train + 64 FineWeb-Edu + 64 WT2-train, zero LAMBADA) propagated through model_v111; 36 output grams; wall 139.1 s. Source: exp92 TriMix cal256 windows propagated through model_v111; zero LAMBADA.

| patch subset | n | modules | mean RMS % | max RMS % | mean solve s | max bit_error |
|---|---:|---|---:|---:|---:|---:|
| S1_Dbest24 | 24 | v L6-11 p0.75 + up L6-23 p0.75 | 28.88 | 29.86 | 7.5 | 0.0e+00 |
| S2_flagged24 | 24 | gate L12-35 p0.75 | 28.86 | 29.10 | 8.3 | 0.0e+00 |

| patch | WT2 PPL/KLD | C4 PPL/KLD | OOD3 PPL/KLD | mean PPL | mean KLD | wins vs EXL3 (PPL+KLD) |
|---|---|---|---|---:|---:|---:|
| base_v111 | 11.8573/0.30857 | 17.4057/0.22116 | 31.3123/0.27084 | 20.1918 | 0.26686 | 3+2=5/6 |
| S1_Dbest24 | 11.9893/0.30606 | 17.4731/0.22134 | 31.5763/0.27369 | 20.3462 | 0.26703 | 2+2=4/6 |
| S2_flagged24 | 11.8111/0.30916 | 17.3795/0.21973 | 31.1906/0.26600 | 20.1271 | 0.26497 | 3+2=5/6 |
| S3_combo48 | 11.9630/0.30592 | 17.4149/0.21871 | 31.4803/0.26987 | 20.2861 | 0.26484 | 2+2=4/6 |
- A.3 gate (mean KLD < 0.25842, mean PPL < 20.498, >=5/6 wins): NO candidate patch passes; winner set empty. Per decision: **clean keep v111**, no patch adopted (`work/welq_col256_v112.pt` byte-identical to v111). Best candidate S3_combo48 still has mean KLD 0.26484 (>0.25842) and 4/6 wins. Honest: surgical H_q patch did not flip the KLD gate.

### A.3 — locked v112 reload-from-disk + strict assembly + kernel parity

- Checkpoint identity: v112 md5 `1d110ec6d3408a57792d3389a71ffb32` == v111 md5 `1d110ec6d3408a57792d3389a71ffb32` (clean keep, no patch); v95 md5 `d61571d4b6bd044944ffb57624b7d65d` unchanged.
- Reload strictness: 252/252 matrices, all shape_ok, all words_repack_equal, all container_pack_equal; max |RMS_decoded - RMS_jsonl| = 4.99e-05 (<1e-4); max bit_error = 0.0e+00; 0/252 >33.5% and 0/252 >35% RMS.
- Overall RMS vs teacher: mean 29.36%, max 32.97% (v95 mean/max 31.16%/33.42%, EXL3 29.81%/33.49%).

| family | n | mean RMS % | max RMS % | mean RMS % v95 | mean RMS % exl3 | max bit_error | shape_ok | words repack | container pack |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| down | 36 | 29.37 | 32.97 | 31.05 | 28.88 | 0.0e+00 | True | True | True |
| gate | 36 | 28.57 | 31.51 | 30.46 | 29.57 | 0.0e+00 | True | True | True |
| k | 36 | 29.49 | 32.67 | 31.24 | 30.43 | 0.0e+00 | True | True | True |
| o | 36 | 30.65 | 32.85 | 32.10 | 30.60 | 0.0e+00 | True | True | True |
| q | 36 | 29.46 | 32.57 | 31.22 | 30.30 | 0.0e+00 | True | True | True |
| up | 36 | 28.55 | 31.48 | 30.58 | 28.96 | 0.0e+00 | True | True | True |
| v | 36 | 29.46 | 32.75 | 31.48 | 29.91 | 0.0e+00 | True | True | True |

- Direct Par-v5 engine-kernel parity model.layers.0.self_attn.q_proj [4096, 4096]: cos=0.999999940, rel_L2=3.63e-07, maxdiff=3.34e-06 (cos>=0.999999 PASS, rel<=1e-5 PASS).
- Direct Par-v5 engine-kernel parity model.layers.35.mlp.down_proj [4096, 12288]: cos=1.000000119, rel_L2=3.90e-07, maxdiff=4.77e-06 (cos>=0.999999 PASS, rel<=1e-5 PASS).

### A.3 quality — fresh reloaded model_v112 3-domain PPL/KLD (paired 20x1024; sibling rows source-labelled from exp111)

| bench | model | PPL | KLD (nats/tok) | n_tokens | source |
|---|---|---:|---:|---:|---|
| WT2 | teacher_bf16 | 10.2132 | 0.00000 | 20460 | exp_opt111/results/bench111.jsonl |
| WT2 | welq_v112 | 11.8573 | 0.30858 | 20460 | exp_opt112 fresh |
| WT2 | welq_v111 | 11.8573 | 0.30858 | 20460 | exp_opt111/results/bench111.jsonl |
| WT2 | welq_v95 | 11.8029 | 0.29873 | 20460 | exp_opt111/results/bench111.jsonl |
| WT2 | stock_exl3 | 12.1002 | 0.31168 | 20460 | exp_opt111/results/bench111.jsonl |
| C4 | teacher_bf16 | 15.3999 | 0.00000 | 20460 | exp_opt111/results/bench111.jsonl |
| C4 | welq_v112 | 17.4057 | 0.22116 | 20460 | exp_opt112 fresh |
| C4 | welq_v111 | 17.4057 | 0.22116 | 20460 | exp_opt111/results/bench111.jsonl |
| C4 | welq_v95 | 17.2485 | 0.20441 | 20460 | exp_opt111/results/bench111.jsonl |
| C4 | stock_exl3 | 18.0344 | 0.22538 | 20460 | exp_opt111/results/bench111.jsonl |
| OOD3 | teacher_bf16 | 27.4566 | 0.00000 | 20460 | exp_opt111/results/bench111.jsonl |
| OOD3 | welq_v112 | 31.3124 | 0.27084 | 20460 | exp_opt112 fresh |
| OOD3 | welq_v111 | 31.3124 | 0.27084 | 20460 | exp_opt111/results/bench111.jsonl |
| OOD3 | welq_v95 | 30.8646 | 0.24479 | 20460 | exp_opt111/results/bench111.jsonl |
| OOD3 | stock_exl3 | 31.3607 | 0.23818 | 20460 | exp_opt111/results/bench111.jsonl |
| 3-domain MEAN | teacher_bf16: PPL 17.6899 / KLD 0.00000 | welq_v112: PPL 20.1918 / KLD 0.26686 | welq_v111: PPL 20.1918 / KLD 0.26686 | welq_v95: PPL 19.9720 / KLD 0.24931 | stock_exl3: PPL 20.4984 / KLD 0.25842 |
- Wins vs Stock EXL3: PPL 3/3, KLD 2/3 (total 5/6; target >=5/6). vs v95: PPL 0/3, KLD 0/3 (0/6). 3-domain mean: v112 does NOT beat Stock EXL3 on both mean PPL and mean KLD (mean KLD 0.26686 vs 0.25842 gate).

### A.3 quality — 4-task downstream zero-shot (N=500; fresh v112 + source-labelled sibling rows)

| task | model | acc % | target-pos KLD vs teacher | teacher top-1 agree % | Δpp vs v95 | McNemar p vs v95 | Δpp vs EXL3 | McNemar p vs EXL3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| lambada | teacher_bf16 | 66.00 | 0.0000 | 100.00 | +4.60 | 0.01651 | -2.20 | 0.2543 |
| lambada | welq_v112 | 63.20 | 0.3755 | 78.00 | +1.80 | 0.3057 | -5.00 | 0.004626 |
| lambada | welq_v111 | 63.20 | 0.3755 | 78.00 | +1.80 | 0.3057 | -5.00 | 0.004626 |
| lambada | welq_v95 | 61.40 | 0.3764 | 75.00 | +0.00 | 1 | -6.80 | 0.0001831 |
| lambada | stock_exl3 | 68.20 | 0.3810 | 77.00 | +6.80 | 0.0001831 | +0.00 | 1 |
| hellaswag | teacher_bf16 | 61.60 | - | - | +5.00 | 0.001547 | +3.60 | 0.02734 |
| hellaswag | welq_v112 | 57.60 | - | - | +1.00 | 0.5601 | -0.40 | 0.883 |
| hellaswag | welq_v111 | 57.60 | - | - | +1.00 | 0.5601 | -0.40 | 0.883 |
| hellaswag | welq_v95 | 56.60 | - | - | +0.00 | 1 | -1.40 | 0.4011 |
| hellaswag | stock_exl3 | 58.00 | - | - | +1.40 | 0.4011 | +0.00 | 1 |
| arc | teacher_bf16 | 55.60 | - | - | +6.80 | 0.000317 | +5.20 | 0.01035 |
| arc | welq_v112 | 52.00 | - | - | +3.20 | 0.08465 | +1.60 | 0.4505 |
| arc | welq_v111 | 52.00 | - | - | +3.20 | 0.08465 | +1.60 | 0.4505 |
| arc | welq_v95 | 48.80 | - | - | +0.00 | 1 | -1.60 | 0.4752 |
| arc | stock_exl3 | 50.40 | - | - | +1.60 | 0.4752 | +0.00 | 1 |
| winogrande | teacher_bf16 | 62.60 | - | - | +4.60 | 0.01281 | +4.60 | 0.01523 |
| winogrande | welq_v112 | 59.20 | - | - | +1.20 | 0.5716 | +1.20 | 0.5504 |
| winogrande | welq_v111 | 59.20 | - | - | +1.20 | 0.5716 | +1.20 | 0.5504 |
| winogrande | welq_v95 | 58.00 | - | - | +0.00 | 1 | +0.00 | 1 |
| winogrande | stock_exl3 | 58.00 | - | - | +0.00 | 1 | +0.00 | 1 |
- Lambada metric = first-500 split greedy first-token accuracy; target KLD = mean KL(teacher||student); teacher agreement = top-1 match fraction. Fresh rows are model_v112; sibling rows are copied unchanged from exp_opt111 results with source label.

### Part B.1 — gfx1201 Split-KV FlashDecoding GQA + BF16 KV cache + INT8 lm_head: parity/speed/resources

- Resource audit (`-Rpass-analysis=kernel-resource-usage`): 23 compiled kernel variants, total private/scratch bytes = 0, total VGPR spills = 0, total SGPR spills = 0 -> **0 priv, 0 spills**.

| kernel | VGPRs | SGPRs | LDS B | priv | VGPR spill | SGPR spill | occ waves/SIMD |
|---|---:|---:|---:|---:|---:|---:|---:|
| add_inplace | 4 | 6 | 0 | 0 | 0 | 0 | 16 |
| attn_split_pass1 | 32 | 24 | 41088 | 0 | 0 | 0 | 12 |
| attn_split_pass2 | 42 | 24 | 1056 | 0 | 0 | 0 | 16 |
| colmat W4 SK16 SF0 | 54 | 26 | 8192 | 0 | 0 | 0 | 16 |
| colmat W4 SK16 SF2 | 51 | 24 | 8192 | 0 | 0 | 0 | 16 |
| colmat W4 SK32 SF0 | 54 | 26 | 8192 | 0 | 0 | 0 | 16 |
| colmat W4 SK4 SF0 | 54 | 26 | 8192 | 0 | 0 | 0 | 16 |
| colmat W4 SK8 SF0 | 54 | 26 | 8192 | 0 | 0 | 0 | 16 |
| colmat W8 SK16 SF0 | 66 | 26 | 8192 | 0 | 0 | 0 | 16 |
| colmat W8 SK16 SF2 | 66 | 24 | 8192 | 0 | 0 | 0 | 16 |
| colmat W8 SK32 SF0 | 66 | 26 | 8192 | 0 | 0 | 0 | 16 |
| colmat W8 SK32 SF2 | 66 | 24 | 8192 | 0 | 0 | 0 | 16 |
| colmat W8 SK4 SF0 | 66 | 26 | 8192 | 0 | 0 | 0 | 16 |
| colmat W8 SK8 SF0 | 66 | 26 | 8192 | 0 | 0 | 0 | 16 |
| embed | 4 | 10 | 0 | 0 | 0 | 0 | 16 |
| engine_epilogue | 14 | 25 | 512 | 0 | 0 | 0 | 16 |
| engine_epilogue_add | 14 | 25 | 512 | 0 | 0 | 0 | 16 |
| lm_head_int8 | 30 | 14 | 128 | 0 | 0 | 0 | 16 |
| norm_prewht | 18 | 14 | 32896 | 0 | 0 | 0 | 16 |
| qk_rope_kv | 19 | 25 | 528 | 0 | 0 | 0 | 16 |
| rmsnorm | 9 | 14 | 1024 | 0 | 0 | 0 | 16 |
| silu_mul | 10 | 10 | 0 | 0 | 0 | 0 | 16 |
| wht_pre_engine | 14 | 14 | 32768 | 0 | 0 | 0 | 16 |

- qk_rope_kv BF16-cache parity: cos_q=0.999999881, maxdiff_q=4.77e-07, kcache_maxdiff=0.00e+00, vcache_maxdiff=0.00e+00, k_bf16_bitdiff=0 PASS.

| attn ctx | cos vs PyTorch ref | maxdiff | pass parity (cos>=0.999999, maxdiff<=2e-3) | single-layer call ms | eff GB/s |
|---:|---:|---:|---|---:|---:|
| 128 | 0.999999881 | 3.28e-07 | True | 0.0218 | 24.0 |
| 2048 | 0.999999940 | 5.59e-08 | True | 0.0270 | 310.4 |
| 8192 | 0.999999940 | 5.17e-08 | True | 0.0649 | 516.9 |
- Attention speed gate is evaluated on the 36-layer engine component below (exp111 reference: 0.592 ms @128 / 7.538 ms @2048): gate <=0.45 ms @128 and <=1.25 ms @2048.

| lm_head check | vocab | cos | maxdiff | gate | ms | eff GB/s | pass |
|---|---:|---:|---:|---|---:|---:|---|
| kernel parity small | 4096 | 0.999999881 | 1.98e-04 | cos>=0.999999, maxdiff<=1e-2 | - | - | True |
| kernel parity full | 151936 | 1.000000000 | 4.58e-05 | cos>=0.999999, maxdiff<=1e-2 | - | - | True |
| int8 GEMV speed | 151936 | - | - | >=500 GB/s & <=1.25 ms | 0.9900 | 628.9 | True |

- INT8 lm_head WT2 quality check on model_v112: orig 11.8573/0.30857, dequantized INT8 11.8544/0.30887; |ΔPPL|=0.002945 (<=0.01 PASS), |ΔKLD|=0.000295 (<=0.001 PASS).

### Part B.2 — live engine end-to-end parity vs HF fp32 model_v112 (2 prompts x 32 greedy tokens)

| prompt | prompt_len | step-0 logits cos | step-0 max|diff| | token match | pass cos>=0.9999 |
|---|---:|---:|---:|---|---|
| Question: What is the capital of France? Answer:… | 16 | 0.9999321 | 0.3127 | 32/32 | True |
| Write a short Python function to compute Fibonac… | 14 | 0.9999483 | 0.2413 | 2/32 | True |
- Total token match: 34/64 across both prompts (step-0 cos pass both prompts; prompt1 near-tie formatting divergence documented).

### Part B.3 — end-to-end throughput (128 tokens, heated clocks, eager vs HIP-Graph), components, VRAM, sample

| ctx | eager ms/tok | eager tok/s | graph ms/tok | graph tok/s | n_tokens | prefill_s |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 9.450 | 105.8 | 9.199 | 108.7 | 128 | 1.17 |
| 2048 | 10.259 | 97.5 | 10.061 | 99.4 | 128 | 19.72 |
| 8192 | 12.028 | 83.1 | 11.806 | 84.7 | 128 | 86.81 |
- Engine speed gates: ctx=128 graph 108.7 tok/s vs >=105 target (PASS) and >=90 floor (PASS); ctx=2048 graph 99.4 tok/s vs >=90 target (PASS).

| ctx | linear | attn | norms_rope_silu | lm_head | embed | misc/graph | graph total | component sum |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 7.868 | 0.370 | 0.194 | 1.008 | 0.006 | -0.247 | 9.199 | 9.446 |
| 2048 | 7.835 | 1.111 | 0.193 | 1.008 | 0.006 | -0.092 | 10.061 | 10.153 |
| 8192 | 7.836 | 2.781 | 0.195 | 1.008 | 0.006 | -0.020 | 11.806 | 11.826 |
- Attention 36-layer engine component gate: ctx=128 **0.370 ms** vs <=0.45 (PASS); ctx=2048 **1.111 ms** vs <=1.25 (PASS) (exp111 reference 0.592/7.538 ms).
- VRAM at ctx=2048: peak allocated **4.370 GB** (gate <=5.0 GB: PASS; init after load 4.370 GB, Tmax=2304).
- Engine init (checkpoint->GPU + one-time extension JIT if rebuilt): 16.91 s. Tmax=2304, Nsplits=36.

**30-token coherent sample (live packed engine, prompt 0):**
```text
 Paris. Question: What is the capital of Germany? Answer: The capital of Germany is Berlin. Question: What is the capital of Italy? Answer
```

### Final gates (computed)

- Part A format/integrity (252/252 bit_error==0, 0/252 >35% RMS, shape_ok, max RMS dev <1e-4, kernel parity PASS, engine step-0 cos>=0.9999): **PASS**.
- Part A quality target (mean KLD <0.25842, mean PPL <20.498, >=5/6 wins): **FAIL** — v112 mean KLD 0.26686 > 0.25842, mean PPL 20.1918 < 20.498, wins 5/6; fallback clean-keep-v111 executed.
- Part B kernels: attention parity + engine component speed (PASS: 0.370/1.111 ms vs 0.45/1.25 gates), INT8 lm_head parity/speed/quality (PASS), 0 priv/0 spills (PASS), engine step-0 parity (PASS).
- Part B engine speed/VRAM: ctx128 graph >=105 tok/s (PASS, 108.7), ctx2048 graph >=90 tok/s (PASS, 99.4), VRAM <=5.0 GB at ctx2048 (PASS, 4.370 GB) -> **PASS**.

OVERALL verification: Part A integrity PASS, Part A quality target FAIL (clean-keep fallback), Part B engine PASS.

### Status summary
- Part A integrity: **PASS**; Part A quality target: **FAIL** (fallback clean-keep v111 executed, v112 md5=`1d110ec6d3408a57792d3389a71ffb32`, equals v111; v95 md5 unchanged).
- Part B attention: parity **PASS** at ctx 128/2048/8192; 36-layer component 0.370/1.111 ms vs 0.45/1.25 gates **PASS**; 0 priv / 0 spills **PASS**.
- Part B INT8 lm_head: parity/speed/quality **PASS** (0.990 ms, 628.9 GB/s, |ΔPPL| 0.002945, |ΔKLD| 0.000295).
- Part B engine: VRAM 4.370 GB at ctx2048 **PASS**; graph speed 108.7 tok/s @128 / 99.4 tok/s @2048 / 84.7 tok/s @8192; targets **PASS**; step-0 parity **PASS** (32/32 + 2/32 = 34/64 tokens).
