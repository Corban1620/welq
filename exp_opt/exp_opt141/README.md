# exp_opt141 — Phase 11C: CASCADE 3 FINAL QUALITY & 128K NIAH CLOSEOUT

128K isolation of exp140's depth-0.1 NIAH miss, `cal_sc512_nemotron` (516,096 tokens, 87.3% on-policy) + source-balanced `cal_mix_nemotron` (65,536 tokens), Hessian-aware INT8 LDLQ+BCD spine/shared (INT6 scalar/LDLQ rejected: +0.0028 KL), smooth `{2.25,2.5,2.75,3.0,3.5}` bpw routed experts (avg 2.754 bpw, no 2.0/4.0), 5.0-bpw-equivalent 220,468,484 B lm_head (Col128 4.0 + H-weighted 1-bit residual), rebuilt 52-layer WELQ strictly `<= 12,954,361,172 B`.

## Step 0 — 128K depth-0.1 isolation & calibration sets

| Check | Result |
|---|---|
| exp139 ckpt under exp140 fast prefill (128K INT4 NIAH) | **3/3 PASS**, peak 14.184 GiB |
| &nbsp;&nbsp;depth 0.1 passkey | PASS (259.5s prefill, `passkey-739184

I need to provide the answer`) |
| &nbsp;&nbsp;depth 0.5 passkey | PASS (258.4s prefill, `passkey-284615</think><|im_end|>`) |
| &nbsp;&nbsp;depth 0.9 passkey | PASS (258.1s prefill, `passkey-916372</think> passkey-916`) |
| Isolation verdict | prefill/KV path is correct; exp140 depth-0.1 miss came from its 589×2.0 bpw starved experts |
| cal_sc512_nemotron total tokens | 516,096 (63 windows/bucket × 4 × 2048) |
| cal_mix_nemotron source-balanced build/sens set | 65,536 tokens (8 windows/bucket, all code/math/tools/chat sources, zero leakage True) |
| On-policy / static anchors | 450,560 (87.3%) / 65,536 (12.7%) |
| New on-policy tokens / generated responses | 253,952 / 366,790 |
| Zero leakage vs 55-conv eval | True (char64 windows 165,270 eval / 1,653,962 cal) |
| Disk preflight / BF16 pull | 82.37 GiB free (>=82 PASS); BF16 58.837 GiB; deleted after finalize +51.15 GiB |

## Step 1 — right-sized spine/shared, smooth-MoE allocation, lm_head & 52-layer integrity

| Item | Value |
|---|---:|
| Spine/shared | INT8 row-symmetric LDLQ+BCD (8.0 bpw, H-aware), 1,486,644,992 B |
| Routed expert rates / counts | {'2.25': 295, '2.5': 3595, '2.75': 415, '3.0': 233, '3.5': 1350} |
| Spine downsizing proxy (INT6 vs INT8 H-relMSE) | n/a / n/a (INT6 rejected in validation) |
| Expert average bpw | 2.7542 bpw (smooth 5-rate mix; no 2.0, no 4.0) |
| Calibrated noise model (H-MSE) | {'2.25': 0.00267, '2.5': 0.00188, '2.75': 0.00131, '3.0': 0.00095, '3.5': 0.00047} |
| lm_head | Col128 4.0 (176,428,292 B) + H-weighted 1-bit residual signs/scales (44,040,192 B) = **220,468,484 B** (MSE -41.65%) |
| Text layers / total tensor bytes | 12,028,162,944 <= 12,029,244,240; **12,953,279,876 <= 12,954,361,172** |
| Unused headroom | text 1,081,296 B; total 1,081,296 B (<=2 MB target) |
| Finalize | 52/52 layers, 5888/5888 repack equal, bit_error 0.0, zero sidecars |
| Actual rate counts / RMS max | {'2.25': 295, '2.5': 3595, '2.75': 415, '3.0': 233, '3.5': 1350} / {'2.25': 0.2901, '2.5': 0.2395, '2.75': 0.1915, '3.0': 0.164, '3.5': 0.1216} |

## Step 2 — same-harness quality showdown (55 convs / 34,089 tokens, corrected BF16 teacher)

| Model | Tensor bytes | Spine / expert bit mix | Mean KL | Median KL | Top-1 | PPL | Domain wins vs SC |
|---|---:|---|---:|---:|---:|---:|---:|
| Honkware EXL3 3.0bpw | <= 12,954,361,172 (cap) | EXL3 3.0bpw | 0.036521 | 0.003835 | 94.142% | 2.1540 | — |
| Honkware SC-3.0bpw-H5 | <= 12,954,275,156 (cap) | H5 spine/shared + EXL3 2.0–3.5 experts | 0.023591 | 0.002082 | 95.556% | 2.1646 | — |
| WELQ exp139 | 12,954,242,176 | INT8 spine; {'2.5': 2892, '3.0': 2996} | 0.028691 | 0.003106 | 94.497% | 2.1603 | — |
| WELQ exp140 | 12,910,207,364 | INT8 spine; {'2.0': 589, '2.5': 3747, '3.0': 430, '3.5': 211, '4.0': 911} | 0.025415 | 0.002376 | 95.089% | 2.1639 | — |
| **WELQ exp141** | 12,953,279,876 | INT8 LDLQ spine; {'2.25': 295, '2.5': 3595, '2.75': 415, '3.0': 233, '3.5': 1350} | 0.022452 | 0.002026 | 95.421% | 2.1429 | **5/11** |

- exp141 vs SC H5: Mean KL beat **PASS**, Median KL beat **PASS**, Top-1 beat **FAIL**; domain KL wins **5/11** (need >=8); overall quality dominance gate **FAIL**.
- exp141 vs EXL3 3.0bpw: domain KL wins **11/11**; vs exp139 **11/11**; vs exp140 **11/11**.

| Domain | Tokens | EXL3 3.0bpw KL | SC H5 KL | exp139 KL | exp140 KL | exp141 KL | vs SC |
|---|---:|---:|---:|---:|---:|---:|---|
| Agentic Coding | 3,583 | 0.066568 | 0.061556 | 0.047497 | 0.048357 | 0.041212 | win |
| Code Editing | 3,607 | 0.025878 | 0.011274 | 0.018547 | 0.016166 | 0.013701 | loss |
| Code Generation | 3,793 | 0.029318 | 0.013717 | 0.021966 | 0.019120 | 0.018133 | loss |
| General Chat | 3,193 | 0.043285 | 0.023851 | 0.037242 | 0.036100 | 0.032667 | loss |
| Mathematics | 3,535 | 0.027868 | 0.015623 | 0.015598 | 0.014311 | 0.010987 | win |
| Multi-Turn Chat | 4,056 | 0.038470 | 0.024095 | 0.037254 | 0.031862 | 0.028638 | loss |
| Short Chat | 737 | 0.071059 | 0.043183 | 0.068602 | 0.064642 | 0.062626 | loss |
| Tools (Multi-Step) | 2,890 | 0.017700 | 0.012204 | 0.010879 | 0.007108 | 0.005757 | win |
| Tools (No-Call) | 3,763 | 0.033439 | 0.019586 | 0.031593 | 0.026210 | 0.023604 | loss |
| Tools (Parallel) | 2,112 | 0.046622 | 0.033564 | 0.035666 | 0.028349 | 0.025035 | win |
| Tools (Single) | 2,820 | 0.028839 | 0.017777 | 0.019965 | 0.014363 | 0.012665 | win |

## Step 2 — engine, 128K NIAH, HIP audit, pytest & disk

| Metric | WELQ exp141 | Target | Verdict |
|---|---:|---:|---|
| Exact-FP32 parity | 128/128 (min cos 0.99987000, graph-vs-eager 0.0, prefill 32/32) | 128/128, >=0.99999 | FAIL |
| K=0 ctx128 / 2048 / 8192 tok/s | 120.65 / 118.89 / 114.75 | >=125 / 120 / 118 | FAIL |
| Peak reserved VRAM K=0 | 12.3594 GiB | <=13.0 | PASS |
| BF16 prefill 2K / 8K tok/s | 2173.42 / 3187.51 | >=2100 / >=3000 | PASS |
| Warm server SSE TTFT | 245.9 ms | <=300 ms | PASS |
| 128K INT4 KV NIAH | 2/3, peak 14.419 GiB | 3/3, <=14.5 GiB | FAIL |
| HIP audit | 107 functions, 0 priv / 0 VGPR / 0 SGPR spills | 0 spills/priv | PASS |
| pytest | fast 4, GPU 1, all-fast 60 | 100% pass | PASS |
| Source purity / protected | 67 files, 0 forbidden; 10/10 MD5 unchanged | PASS | FAIL |
| Cleanup / free disk | cleanup not run (quality gate FAIL; exp139 ckpt retained); source-audit free 55.21 GiB | >=80 GiB | FAIL |

## Gate summary

| Gate | Verdict | Evidence |
|---|---|---|
| Integrity/bytes/zero-pickle | **PASS** | 12,953,279,876 B |
| Quality beats SC H5 + >=8/11 domains, 11/11 vs EXL3 | **FAIL** | vs SC 5/11, vs EXL3 11/11 |
| K=0 >=125/120/118, <=13.0 GiB | **FAIL** | 120.65/118.89/114.75 |
| Prefill >=2100/3000 | **PASS** | 2173.42/3187.51 |
| 128K INT4 NIAH 3/3 <=14.5 GiB | **FAIL** | 2/3, 14.419 GiB |
| Warm SSE TTFT <=300 ms | **PASS** | 245.9 ms |
| Parity 128/128 + 32/32 prefill | **FAIL** | min cos 0.99987000 |
| HIP 0 spills/priv | **PASS** | 107 functions |
| pytest green | **PASS** | 4+1+60 |
| Source/protected/disk>=75 + cleanup>=80 | **FAIL** | free 55.21 GiB; cleanup retained |

## Honest notes

- lm_head is Col128 4.0 + H-weighted 1-bit residual = exact 220,468,484 B (Honkware bucket ceiling), effective 5.0 bpw; residual reduced lm_head MSE by 41.65%.
- INT6 row-symmetric spine/shared was tested and rejected (full-spine LDLQ validation degraded frozen-suite KL by ~0.0028); INT8 LDLQ+BCD spine/shared is used and fits the exact ceiling with strong fidelity.
- Build calibration uses source-balanced `cal_mix_nemotron` (65,536 static public tokens, 8 windows/bucket across code/math/tools/chat sources) with H_seq=0.8 H_q+0.2 H_t and per-expert routed Hessians for up+down.
- No 2.0 bpw and no 4.0 bpw experts; actual rate counts {'2.25': 295, '2.5': 3595, '2.75': 415, '3.0': 233, '3.5': 1350}, average 2.7542 bpw; lm_head residual scale is H-weighted on calibration final hidden covariance.
- Honest misses: quality dominance FAIL vs SC H5 (Top-1 95.421% vs 95.556%, domain wins 5/11 vs required >=8 though Mean/Median KL and 11/11 vs EXL3 win); engine parity strict threshold FAIL (128/128 greedy match, min cos 0.99987 < 0.99999); K=0 speed FAIL (120.65/118.89/114.75 vs 125/120/118 tok/s); 128K NIAH 2/3 (depth 0.1/0.9 pass, depth 0.5 emitted passkey digits without prefix); source-audit disk 55.21 GiB < 75 because cleanup was not run (quality gate failed) and exp139 checkpoint retained per rule.
- Cleanup was intentionally not run: exp139/exp140 checkpoints may only be deleted after ALL exp141 gates pass. New exp141 checkpoint is complete and verified; protected assets unchanged.
- Protected assets unchanged; exp139/exp140 checkpoints were not deleted because not all gates passed; exp139 results/teacher cache kept.
