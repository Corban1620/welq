# exp_opt140 — Phase 11B: CASCADE 3 CLOSEOUT (prefill/TTFT fix + on-policy cal_sc rebuild + native engine)

Prefill/TTFT fix (`391/1361 -> 2214.83/3238.04 tok/s`, warm SSE TTFT `3.17 s -> 0.229 s`), on-policy self-calibration
`cal_sc_nemotron` (50% on-policy + 50% cal_bal, zero-leakage), global cross-layer/per-expert allocation
`{2.0,2.5,3.0,3.5,4.0}` bpw + `P4aB16`, rebuilt 52-layer `WELQ-Nemotron-Cascade-3-30B-A3B-3.0bpw` strictly
`<= 12,954,361,172 B`, and same-harness showdown vs Honkware EXL3 3.0bpw / SC-3.0bpw-H5. All table cells
generated from `exp_opt/exp_opt140/results/*.jsonl` with parity and gate assertions in `scripts/make_tables140.py`.

## Step 0 — prefill/TTFT stall root cause, fix, lm_head audit & on-policy calibration

Root cause: the old `prefill_forward` MoE looped 23x128 experts in Python, doing a GPU `torch.where` sync
and a ~50-op PyTorch `had_lastdim` (stack/cat/add/sub/copy) per expert plus per-layer `empty_cache`; fixed
cost ~4.9 s regardless of T (391 tok/s @2K, 1361 @8K; warm SSE TTFT 3.17 s). Fix: sorted expert grouping with
one CPU sync/layer, fused HIP `prefill_had_in` and `prefill_moe_down_had` Hadamard kernels, BF16 slot-buffer
weighted reduction, no per-layer empty_cache; T<=48 prompts route through the 131.7 tok/s native decode graph.

| Metric | Before (exp139) | After (exp140) | Target | Verdict |
|---|---:|---:|---:|---|
| Prefill T=32 wall | 4.500 s | 0.2079 s (short route 153.94 tok/s) | - | - |
| Prefill 2K tok/s | 551.06 | **2214.83** | >=1800 (target >=2000) | PASS |
| Prefill 8K tok/s | 1377.59 | **3238.04** | >=2200 | PASS |
| Warm SSE TTFT | 3.172 s | **0.2286 s** | <=0.350 s | PASS |
| Short-route prefill-vs-decode parity (T=32) | - | cos 0.99999988, 32/32 greedy | cos>=0.9999, 32/32 | PASS |

Honest diagnostic: BF16 `prefill_forward` vs FP32 decode at T=128 gives logits cos 0.995653,
greedy 30/32 (MoE top-6 routing flips from BF16 rounding); the release
prefill-vs-decode 32/32 parity is the T<=48 decode-route path and the exp139/exp140 sequential graph-vs-eager check.

### Isolated lm_head audit on exp139 final hidden states vs corrected BF16 teacher

| Candidate | Format | Tensor bytes | Mean KL | Median KL | Top-1 | PPL | fits total | fits lm bucket |
|---|---|---:|---:|---:|---:|---:|---|---|
| bf16_reference | bf16 | 704,643,072 | 0.022809 | 0.002245 | 95.403% | 2.1432 | no | no |
| int5_row_symmetric | int5_row_symmetric | 220,463,104 | 0.028691 | 0.003106 | 94.497% | 2.1603 | yes | yes |
| int6_row_symmetric | int6_row_symmetric | 264,503,296 | 0.024150 | 0.002413 | 95.089% | 2.1430 | yes | no |
| col128_trellis_4.0 | col128_trellis | 176,428,292 | 0.023578 | 0.002340 | 95.303% | 2.1440 | yes | yes |
| col128_trellis_5.0 | col128_trellis | - | - | - | - | - | - | NOT RUN |

Locked head: **col128_trellis_4.0** (176,428,292 B; lm_head bucket ceiling 220,468,484;
fits lm bucket: True). Col128 5.0 bpw was not run: Col128 T=64 5.0 bpw needs k=10 and
L>=10 (Wbits=20, 1M-entry pair table; Viterbi K>L unsupported; L=10 edge work ~16x/tile) — infeasible for a
131072-row lm_head within this run; INT6 and Col128 4.0 trellis were measured instead.

### On-policy self-calibration `cal_sc_nemotron` (zero leakage)

| Item | Value |
|---|---:|
| Total tokens (4 buckets x 48 windows x 2048) | 393,216 |
| On-policy tokens / generated response tokens | 196,608 / 161,341 |
| Static cal_bal_nemotron tokens | 196,608 |
| Prompts used (buckets) | 97, 164, 172, 102 |
| Zero leakage vs 55-conv eval (64-char + prompt SHA256) | True (eval char64 165,270, cal 731,854) |
| Sampling | temp 0.8, top_p 0.95, max_new 640 |

## Step 1 — rebuild integrity, allocation & byte budgets

| Item | Value |
|---|---:|
| Disk after Honkware cache cleanup | 84.00 GiB (>=82 PASS) |
| BF16 download | 58.837 GiB, free after 25.17 GiB |
| Allocation rates (cold experts 589) | {'2.0': 589, '2.5': 3747, '3.0': 430, '3.5': 211, '4.0': 911} |
| Spine/shared | INT8 row-symmetric 1,486,644,992 B |
| Matrix bytes | 12,003,488,512 <= 12,003,502,128 (slack 13,616 B) |
| Expected total tensor bytes | 12,910,207,364 <= 12,954,361,172 |
| Build wall / windows / tokens | 11030.2 s / 32 / 65,536 |
| Finalize reload | 52/52 layers, 5888/5888 repack equal, bit_error 0.0, zero sidecars |
| Actual rate counts / RMS max by rate | {'2.0': 589, '2.5': 3747, '3.0': 430, '3.5': 211, '4.0': 911} / {'2.0': 0.3349, '2.5': 0.246, '3.0': 0.148, '3.5': 0.1044, '4.0': 0.0737} |
| 2.0 bpw RMS<=40% fallbacks | 0 |
| Tensor bytes | text 12,029,130,624 <= 12,029,244,240; lm_head 176,428,292; total 12,910,207,364 <= 12,954,361,172 |
| BF16 deleted after finalize PASS | +51.154 GiB, free after 62.73 GiB |

## Step 2 — same-harness quality showdown (55 convs / 34,089 assistant tokens, corrected BF16 teacher)

| Model | Mean KL | Median KL | Top-1 | PPL | ΔPPL vs BF16 |
|---|---:|---:|---:|---:|---:|
| BF16 teacher | 0.000000 | 0.000000 | 100.000% | 2.1591 | 0.000% |
| Honkware EXL3 3.0bpw | 0.036521 | 0.003835 | 94.142% | 2.1540 | -0.232% |
| Honkware EXL3 SC 3.0bpw H5 | 0.023591 | 0.002082 | 95.556% | 2.1646 | +0.258% |
| WELQ exp139 | 0.028691 | 0.003106 | 94.497% | 2.1603 | +0.056% |
| WELQ exp140 | 0.025415 | 0.002376 | 95.089% | 2.1639 | +0.226% |

- exp140 vs Honkware EXL3 3.0bpw: domain KL wins **11/11**, mean/median/top1 beat **PASS**.
- exp140 vs Honkware SC 3.0bpw H5: domain KL wins **5/11**, mean/median/top1 beat **FAIL**.
- exp140 vs WELQ exp139: domain KL wins **10/11**, mean/median/top1 beat **PASS**.
- **Quality dominance gate: FAIL** (must beat SC H5 on Mean KL, Median KL, Top-1 and >=8/11 domains; sweep 11/11 vs EXL3).

| Domain | Tokens | EXL3 3.0bpw KL | SC H5 KL | exp139 KL | exp140 KL | vs EXL3 | vs SC |
|---|---:|---:|---:|---:|---:|---|---|
| Agentic Coding | 3,583 | 0.066568 | 0.061556 | 0.047497 | 0.048357 | win | win |
| Code Editing | 3,607 | 0.025878 | 0.011274 | 0.018547 | 0.016166 | win | loss |
| Code Generation | 3,793 | 0.029318 | 0.013717 | 0.021966 | 0.019120 | win | loss |
| General Chat | 3,193 | 0.043285 | 0.023851 | 0.037242 | 0.036100 | win | loss |
| Mathematics | 3,535 | 0.027868 | 0.015623 | 0.015598 | 0.014311 | win | win |
| Multi-Turn Chat | 4,056 | 0.038470 | 0.024095 | 0.037254 | 0.031862 | win | loss |
| Short Chat | 737 | 0.071059 | 0.043183 | 0.068602 | 0.064642 | win | loss |
| Tools (Multi-Step) | 2,890 | 0.017700 | 0.012204 | 0.010879 | 0.007108 | win | win |
| Tools (No-Call) | 3,763 | 0.033439 | 0.019586 | 0.031593 | 0.026210 | win | loss |
| Tools (Parallel) | 2,112 | 0.046622 | 0.033564 | 0.035666 | 0.028349 | win | win |
| Tools (Single) | 2,820 | 0.028839 | 0.017777 | 0.019965 | 0.014363 | win | win |

## Step 2 — native engine, 128K NIAH, serving, HIP audit & pytest

| Metric | Honkware EXL3 3.0bpw | Honkware SC H5 | WELQ exp140 | Target | Verdict |
|---|---:|---:|---:|---:|---|
| K=0 ctx128 tok/s | 118.38 | 111.94 | **129.02** | >=125 | PASS |
| K=0 ctx2048 tok/s | 116.2 | 112.93 | **127.21** | >=120 | PASS |
| K=0 ctx8192 tok/s | n/a | n/a | **122.52** | >=118 | PASS |
| Peak reserved VRAM K=0 (GiB) | 11.749 | 11.793 | 12.3184 | <=13.5 | PASS |
| BF16 prefill 2K / 8K tok/s | n/a | n/a | **2220.68 / 3194.84** | >=1800 / >=2200 | PASS |
| 128K INT4 NIAH | n/a | n/a | **2/3, peak 14.359 GiB** | 3/3, <=14.5 | FAIL |
| Warm server SSE TTFT | n/a | n/a | **228.6 ms** | <=350 ms | PASS |

- Exact-FP32 parity: **128/128** greedy (min cos 0.99999928, graph-vs-eager 0.0, prefill-vs-decode 32/32).
- 128K NIAH trials: depth 0.1 FAIL (260.4s prefill), depth 0.5 PASS (259.0s prefill), depth 0.9 PASS (259.4s prefill)
- HIP audit: **100** compiled functions across `nemotron_decode.hip` + `viterbi_col256.hip`, 0 private / 0 VGPR / 0 SGPR spills (source hashes asserted).
- pytest: fast 7 passed, GPU 1 passed, all-fast 56 passed; 0 failed.
- Source purity: 66 files, 0 forbidden exp_opt imports/sys.path, 0 expandable flags; protected 10/10 MD5 unchanged.
- Cleanup: exp140 build scratch deleted; exp139 checkpoint deleted=False (quality gate MISS); free 70.40 GiB (>=65 PASS).

## Gate summary

| Gate | Verdict | Evidence |
|---|---|---|
| 52/52 bit_error 0, zero-pickle, repack, <= 12,954,361,172 B | **PASS** | total 12,910,207,364 B |
| Zero leakage vs 55-conv eval | **PASS** | 196,608 on-policy tokens |
| Quality beats SC H5 + >=8/11 domains, 11/11 vs EXL3 | **FAIL** | vs SC 5/11, vs EXL3 11/11 |
| K=0 >=125/120/118 tok/s, <=13.5 GiB | **PASS** | 129.02/127.21/122.52 |
| BF16 prefill >=1800 @2K, >=2200 @8K | **PASS** | 2220.68/3194.84 |
| 128K INT4 NIAH 3/3 <=14.5 GiB | **FAIL** | 2/3, 14.359 GiB |
| Warm SSE TTFT <=350 ms | **PASS** | 228.6 ms |
| 128/128 FP32 parity + 32/32 prefill parity | **PASS** | min cos 0.99999928 |
| HIP 0 private/spills | **PASS** | 100 functions |
| pytest fast + GPU + full all-fast green | **PASS** | 7+1+56 |
| Source purity + protected unchanged + disk >=65 GiB | **PASS** | free 70.40 GiB |

## Honest notes

- lm_head locked to col128_trellis_4.0 (176,428,292 B); fits lm_head bucket: True (INT6 fits total by shrinking expert budget; Col128 5.0 not run/infeasible as explained above).
- 2.0 bpw coldest-dead-expert RMS<=40% fallbacks: 0; actual rate counts {'2.0': 589, '2.5': 3747, '3.0': 430, '3.5': 211, '4.0': 911}.
- BF16 long-prefill vs FP32 decode parity diagnostic: cos 0.995653, greedy 30/32 (honest note; short route exact).
- Protected assets unchanged; superseded exp139 checkpoint deleted only if exp140 passed every gate (honest quality verdict is reported above); exp139 results/teacher cache kept.
