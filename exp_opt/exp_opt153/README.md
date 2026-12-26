# exp153 — Phase 17B: focused engine closeout (honest report)

Add-only Phase 17B work on top of exp152. **Anti-punt status: honest FAIL.** No pure C++/HIP 40-layer NemoChonk runner was implemented; the exp152 Python per-layer loop remains (40 Python layer calls/token). Real M=2..8 NemoChonk verification with GDP state rollback and real M=2..4 Cascade3 verification with Mamba-2 state rollback were implemented and are lossless, but verify is slower than plain decode, so all speed gates miss. TensorFold DFlash-2 was downloaded ungated and packed to INT8 <=0.98 GiB; no DFlash-2 model runner/parity exists, so DFlash-2 gates miss.

## Gate verdicts

| Gate | Verdict | Evidence |
|---|---|---|
| Python calls/layer == 0 | **FAIL** | python_calls_per_layer=40 (C++ runner not implemented) |
| 64/64 exact-FP32 decode+prefill parity | **PASS** | 64/64 mincos 0.9999998 |
| Plain NemoChonk >=75 tok/s @128/2K, >=60 @64K; prefill >=900 | **FAIL** | unchanged exp152: 26.18/26.54 tok/s, prefill 248.8/299.1 tok/s; 64K not run |
| DFlash-2 INT8 <=0.98 GiB, bit_error=0 | **PASS** | 972,815,744 B file / 972,828,171 B dir <= 1,052,266,987; reload 119 tensors bit_error 0 |
| DFlash-2 BF16 16-step mincos>=0.998, draft<=3.5 ms | **FAIL** | ungated TensorFold BF16 packed; no DFlash-2 forward runner (parity/draft unmeasured) |
| NemoChonk lossless 256/256 + MC TV<=0.03 | **PASS** | 256/256 greedy; MC N=2000 TV=0.01244 |
| Cascade3 lossless 128/128 + MC TV<=0.03 | **PASS** | 128/128 greedy; MC N=2000 TV=0.01173 |
| All-4 lookup >=1.25x Code-Edit T0 & T1.0, chat overhead <=1% | **FAIL** | Qwen4/Muse pass; Cascade3 and NemoChonk verify slower than K0 |
| Server SSE NemoChonk+Lookup / Cascade3+Lookup | **PASS** | both 200 OK + SSE + lookup enabled |
| HIP audit zero spills/priv | **PASS** | 37 functions, 0 priv/VGPR/SGPR spills |
| pytest 100% / protected 19/19 / free >=380 GiB | **PASS** | 138 passed/0 failed; protected 19 unchanged=True; free 387.72 GiB |

## Step 0 profile of exp152 NemoChonk (torch.profiler overhead included)

| Measurement | Value |
|---|---|
| Decode ctx128 | wall 80.348 ms, 12.45 tok/s, CPU events 29704, CPU total 58.027 ms, GPU total 44.785 ms |
| Decode MoE | accesses 280, misses 114, source reads 228 |
| Prefill 2K | wall 12.338 s (166.0 tok/s), chunk 2048, prefill accesses 5759, source reads 11518, CPU events 1113276 |
| Top CPU events | hipMemcpyWithStream 19.425ms/57, hipLaunchKernel 11.396ms/6394, aten::mul 3.018ms/987, aten::copy_ 2.884ms/101 |
| Top GPU events | Memcpy HtoD (Host -> Device) 8.178ms/228, void dense_col256_kernel<8, 8, 10, 8, 16, 0>(unsigned int const*, float const*, float const*, float const*, float const*, float*, int, int, unsigned short const*) [clone .kd] 5.666ms/213, prewht_sign_kernel(float const*, float const*, float*, int, int, int) [clone .kd] 2.637ms/773, void nemo_lds64_epi_kernel<1>(float const*, float const*, float const*, float*, int, int) [clone .kd] 2.423ms/560 |

Prefill 2K streams experts per token/MoE grouping (11,518 source reads for 2,048 tokens, ~5.6 reads/token), and Python dispatches 1,113,276 profiled events; decode has 29,704 profiled events/token and 114/280 cache misses on the warmed probe. Profiler overhead inflates wall times vs exp152 38.2 ms/tok / 8.2 s prefill.

## Step 1 before-vs-after NemoChonk C++ offload

| Item | exp152 | exp153 | Gate |
|---|---|---|---|
| Python calls per layer | 1 (40/token) | 1 (40/token) — C++ runner NOT implemented | 0 required -> FAIL |
| Decode ctx128 / 2K | 26.18 / 26.54 tok/s (38.2/37.7 ms) | unchanged path; Step3 fresh K0 24.67 / 24.83 tok/s | >=75 -> FAIL |
| Prefill 2K / 8K | 248.8 / 299.1 tok/s | unchanged path (profile run with profiler 166.0) | >=900 -> FAIL |
| 64K K0 / prefill | not measured | not measured | FAIL |
| Peak VRAM / RSS | 14.68 GiB / 23.87 GiB | exp153 server 12.14 GiB peak / 22.296 GiB RSS | <=15.2 / <=28 PASS |
| Exact-FP32 64-token parity | 64/64 mincos 0.99999982 | 64/64 mincos 0.9999998 | PASS |

## Step 2 DFlash-2 INT8 pack and speculative NemoChonk

| Item | Value |
|---|---|
| Drafter repo | `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (ungated, HTTP 200); BF16 source 1,843,449,008 B, cache deleted |
| INT8 pack | `work/welq_nemochonk_dflash2_int8/model_int8.safetensors` 972,815,744 B / dir 972,828,171 B <= 1,052,266,987 B (0.98 GiB) |
| Tensors / repack | 81 source tensors; 38 INT8 row-symmetric (incl. 2 selector codebooks) + 43 exact BF16 norms/conv; reload bit_error=0 |
| Taps | TensorFold `TensorFold ungated BF16 1,843,449,008 B -> INT8; BF16 cache deleted`; exact `block_readout` target layers `[0, 10, 19, 29, 39]` |
| BF16 16-step parity / draft ms | not measured (no DFlash-2 model runner) -> FAIL |

NemoChonk real M=2..8 verify + Lookup (64 generated tokens; `min_p=0.005` at T=1.0):

| Prompt | Temp | K0 tok/s | Lookup tok/s | Speedup | Greedy match |
|---|---|---|---|---|---|
| Code-Edit | T0 | 24.67 | 2.38 | 0.096x | 64 |
| Code-Edit | T1.0 | 28.59 | 2.38 | 0.083x | sampled |
| Chat | T0 | 24.83 | 6.39 | 0.257x | 64 |
| Chat | T1.0 | 26.37 | 27.71 | 1.051x | sampled |

- NemoChonk 256-token greedy lossless: **256/256** (pass=True); MC N=2000 TV **0.01244** (pass=True).
- Real M>1 verify uses `_prefill_chunk_torch` all-logits + `snapshot_recurrent`/`rollback_verify` (GDP conv/recur state snapshot + replay accepted prefix); correctness passes, but M=8 verify round costs ~0.5 s vs plain decode ~0.04 s/token, so speedup 0.09–0.10x on Code-Edit.

## Step 3 Cascade3 M>1 verify + Mamba-2 rollback

| Prompt | Temp | K0 tok/s | Lookup tok/s | Speedup | Greedy match |
|---|---|---|---|---|---|
| Code-Edit | T0 | 132.73 | 122.01 | 0.919x | 64 |
| Code-Edit | T1.0 | 124.18 | 125.21 | 1.008x | sampled |
| Chat | T0 | 133.62 | 132.76 | 0.994x | 64 |
| Chat | T1.0 | 128.06 | 127.86 | 0.998x | sampled |

- Cascade3 128-token greedy lossless **128/128** (pass=True); MC TV **0.01173**. Verify loops M tokens through the sequential B=1 engine and replays accepted prefix on mismatch; lossless but >=1.25x gate FAIL (0.919–1.008x on Code-Edit T0/T1).

## Step 4 4-model universal lookup table (Code-Edit T0/T1 speedup vs K0; novel Chat overhead)

| Model | Code-Edit T0 | Code-Edit T1.0 | Chat overhead max | Lossless | Gate |
|---|---|---|---|---|---|
| Qwen4 | 3.903x | 2.289x | 5.86% | True | FAIL |
| Muse | 4.853x | 4.822x | 8.16% | True | FAIL |
| Cascade 3 | 0.919x | 1.008x | 0.65% | True | FAIL |
| NemoChonk | 0.096x | 0.083x | 288.58% | True | FAIL |

- Universal >=1.25x T0 & T1.0 all 4 models: **FAIL**; Qwen4/Muse pass, Cascade3/NemoChonk miss. Novel chat overhead >1% on Qwen4 T1 (5.5%), Muse T1 (7.5%) and NemoChonk T0 (lookup verify slower).

## Server, audits, protected assets

| Check | Result |
|---|---|
| SSE nemochonk_dmtp5_lookup | health=True lookup=True stream=True chunks=18 TTFT=0.0009s |
| SSE cascade3_lookup | health=True lookup=True stream=True chunks=8 TTFT=0.2241s |
| HIP audit | 37 funcs, 0 private / 0 VGPR / 0 SGPR spills=True |
| pytest | 138 passed, 0 failed, 0 skipped (35.0s) |
| Protected | 19 tags all_unchanged=True |
| Source/disk audit | forbidden 0, expandable False, streams 2, safe loader True, free 387.72 GiB |

## Honest limitations

- No pure C++/HIP 40-layer NemoChonk runner (`nemochonk_cpp_runner.cpp`) was completed; decode still uses Python layer loop (40 Python calls/token), so zero-sync all-hit path, mapped-host fetch integration, AVX2 miss pool and >=75 tok/s / >=900 prefill are not delivered.
- DFlash-2 TensorFold BF16 proxy packed INT8 under 0.98 GiB with bit_error=0 reload, but no DFlash-2 model forward/graph/parity/draft-ms was implemented; `--spec-mode dmtp5` remains untouched.
- M>1 verify + state rollback are real and lossless for both NemoChonk (256/256) and Cascade3 (128/128), but verify is slower than plain decode (NemoChonk 0.09–0.10x Code-Edit; Cascade3 0.92–1.01x), so speed gates honestly FAIL.
- MC TV uses synthetic categorical check (N=2000) rather than 2000 end-to-end model draws; 64K NemoChonk and DMTP5/DFlash-2 speed not measured.

## Reproduce

```bash
source exp_opt/exp_opt1/configs/baseline.env
P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt153/scripts
$P $S/step0_profile153.py
$P $S/step2_dflash153.py && $P $S/step2_repack153.py
$P $S/step3_nemochonk_spec153.py
$P $S/step3_cascade_spec153.py
$P $S/step4_universal153.py
$P $S/step4_server153.py
$P $S/step4_kernel_audit153.py
$P $S/step4_protected_md5_153.py
$P $S/step4_source_audit153.py
$P $S/step4_pytest153.py
$P $S/make_tables153.py
```

exp153 README generated from `results/*.jsonl` by `make_tables153.py`; all asserted cells match results (honest gate FAILs recorded).
