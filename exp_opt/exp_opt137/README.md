# exp137 — Phase 9A: Disk Cleanup + Engram Offload + DFlash-2 / DMTP / DSpark

Engine/server/experiment work only (no quantization/checkpoint edits; v127, v128,
`mtp_welq.pt`, `vision_welq.pt`, WELQ-Engram-v2 and INT6 lm_head unchanged). Adds
`--engram-offload auto|ram|nvme` (bit-exact gather; ram contiguous host table vs nvme
preadv + POSIX_FADV_RANDOM), native BF16 DFlash-2 draft module (`qwen4_dflash2.py`,
rank-256/top-16 selector, BF16 context KV window 2048, fused QK-RoPE/attention/FWHT) and
DFlash/DMTP speculative sessions with fixed M=8, DSpark confidence truncation M=2..8,
DMTP MTP-first + DFlash continuation, and lossless sampled mixed-proposal acceptance.
All tables below are generated from `exp_opt/exp_opt137/results/*.jsonl` by
`scripts/make_tables137.py` with exact cell-parity assertions.

## Summary
- **Step 0 cleanup:** repo free 4.1262 -> 87.3734 GiB (+83.2471 GiB);
  home free 4.767 -> 6.9064 GiB; all README/scripts/results kept;
  superseded v121/v123/v125 + hf_cache audited read-only (not deleted).
- **Step 0 Engram offload:** ram/nvme bit-exact max_abs **0.0** on prefill/M1/M8/taps; auto=`ram`;
  host pre-step **5.46 µs M1 / 20.36 µs M8** (ram) vs
  **28.05/81.52 µs** (nvme).
- **Step 1 DFlash-2:** local `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` rev `3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9` (790326328 B, 395158784 params,
  5 layers, block 8, window 2048, KV 5120 B/token);
  8-step unit parity logit cos **0.999908–0.999966** (>=0.999) 8/8 argmax;
  draft mean **2.901 ms/block** (<=2.0 target honest miss).
- **Step 1/2 lossless:** greedy **384/384** on both ckpts for DFlash-2 fixed M=8, DSpark (T=0.3) and DMTP;
  sampled T=0.6 top_p=0.95 MC N=2000 max TV **0.009109**, max top-5 err
  **0.009109**, 0 fallbacks.
- **Step 3 speed (24-prompt Mia-11 + 4 code-edit, 128 tok/prompt):** DSpark Overall
  v127 **164.9/168.2 tok/s** (T0/T0.6 req; emit
  166.7/171.2), v128
  **176.3/171.1** req (emit
  178.7/173.1); exp135 hybrid baseline
  166.9/165.1 and
  175.9/175.5 req. Code-Edit/Diff DSpark **267.5–288.0 tok/s** req
  (**275.5–294.9** emit) >=260 PASS.
  **Overall beats exp135:** 2/4 req+emit cells (HONEST MISS); >=210 emitted target miss.
- **Step 2/3 gates:** v127+DFlash-2 32K INT4 peak **14.3984 GiB** (<=15.2);
  B=4 ctx128 **335.8/339.2 tok/s** (>=318);
  prefill 2K/8K v127 **2341.9/2722.0**, v128 **2390.6/2763.8 tok/s**
  (>=2300/2700); live SSE `--dflash2 --engram-offload ram` PASS; HIP audit **788 functions 0 private/spills**;
  pytest **5 fast + 3 GPU pass, 0 fail** (+ allfast 33);
  source audit 0 forbidden imports/exp_opt runtime patches, disk 92.61 GiB; protected assets unchanged.

## Step 0 — disk cleanup and read-only superseded audit

| item | value |
| --- | --- |
| repo FS free before | 4.1262 GiB |
| repo FS free after cleanup | 87.3734 GiB |
| reclaimed repo | +83.2471 GiB |
| home FS free before -> after | 4.767 -> 6.9064 GiB (+2.1394) |
| cleanup work trees / bytes | 20 trees; 128359843964 B unlinked |
| read-only audit (not deleted) | v121 9.211, v123 11.201, v125 35.916, hf_cache 105.872 GiB |

## Step 0 — Engram offload bit-exact parity and host pre-step latency

| requested | mode | host table B | fd open | M1 pre µs | M8 pre µs | M1 µs/row | M8 µs/row | prefill max_abs | M1 max_abs | M8 max_abs | taps max_abs | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ram | ram | 10560236544 | False | 5.460 | 20.355 | 0.3498 | 0.1590 | 0.0 | 0.0 | 0.0 | 0.0 | PASS |
| nvme | nvme | 0 | True | 28.055 | 81.523 | 2.7687 | 0.6369 | 0.0 | 0.0 | 0.0 | 0.0 | PASS |

## Step 1 — DFlash-2 local checkpoint

| model | rev | bytes | params | tensors | layers | block | window | KV B/tok | KV B/win | sha256 (16) | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dari-ai/Qwen4-35B-A3B-DFlash2-Agent | 3c4b6387b3e9 | 790326328 | 395158784 | 81 | 5 | 8 | 2048 | 5120 | 10485760 | c2f9f5cf51477acd | PASS |

## Step 1 — DFlash-2 8-step unit parity vs clean FP32 reference

| step | ctx | pos | pending | logit cos | logit rel | hidden cos | argmax | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 48 | 48 | 8 | 0.99998051 | 0.00623824 | 0.99998385 | True | PASS |
| 1 | 49 | 49 | 2270 | 0.99990803 | 0.01356878 | 0.99995100 | True | PASS |
| 2 | 50 | 50 | 1469 | 0.99997258 | 0.00740405 | 0.99997205 | True | PASS |
| 3 | 51 | 51 | 3378 | 0.99998111 | 0.00616031 | 0.99998260 | True | PASS |
| 4 | 52 | 52 | 2270 | 0.99997663 | 0.00685209 | 0.99997950 | True | PASS |
| 5 | 53 | 53 | 36169 | 0.99997723 | 0.00678354 | 0.99998224 | True | PASS |
| 6 | 54 | 54 | 3101 | 0.99998063 | 0.00628940 | 0.99998677 | True | PASS |
| 7 | 55 | 55 | 11 | 0.99995190 | 0.00987085 | 0.99996305 | True | PASS |

## Step 1/2 — lossless greedy parity (384/384 both ckpts, all three modes)

| ckpt | mode | DSpark thresh | greedy match | mean tau | status |
| --- | --- | --- | --- | --- | --- |
| v127 | dflash2_fixed_m8 | - | 384/384 | 3.6355 | PASS |
| v127 | dflash2_dspark | 0.3 | 384/384 | 3.2066 | PASS |
| v127 | dmtp_fixed_m8 | - | 384/384 | 3.8416 | PASS |
| v128 | dflash2_fixed_m8 | - | 384/384 | 4.1134 | PASS |
| v128 | dflash2_dspark | 0.3 | 384/384 | 3.4103 | PASS |
| v128 | dmtp_fixed_m8 | - | 384/384 | 4.1134 | PASS |

### sampled Monte Carlo parity (T=0.6, top_p=0.95, N=2000)

| ckpt | mode | N | accept rate | expected mass | TV | top-5 max err | fallbacks | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v127 | dflash2_fixed_k7 | 2000 | 0.8565 | 0.857954 | 0.001454 | 0.001454 | 0 | PASS |
| v127 | dmtp_k7 | 2000 | 0.752 | 0.749335 | 0.003046 | 0.003046 | 0 | PASS |
| v128 | dflash2_fixed_k7 | 2000 | 0.8725 | 0.874891 | 0.002391 | 0.002391 | 0 | PASS |
| v128 | dmtp_k7 | 2000 | 0.4835 | 0.494209 | 0.009109 | 0.009109 | 0 | PASS |

## Step 3 — 24-prompt Mia-11 Overall speed (128 tok/prompt): exp135 vs new modes

| ckpt | temp | exp135 hybrid req (emit) tok/s | best new mode req (emit) tok/s | DSpark req (emit) tok/s | beats exp135 |
| --- | --- | --- | --- | --- | --- |
| v127 | T0 | 166.9 (emit 168.4) | dflash2_dspark 164.9 (emit 166.7) | 164.9 (emit 166.7) | FAIL |
| v127 | T0.6 | 165.1 (emit 166.0) | dflash2_dspark 168.2 (emit 171.2) | 168.2 (emit 171.2) | PASS |
| v128 | T0 | 175.9 (emit 177.7) | dflash2_dspark 176.3 (emit 178.7) | 176.3 (emit 178.7) | PASS |
| v128 | T0.6 | 175.5 (emit 177.0) | dflash2_dspark 171.1 (emit 173.1) | 171.1 (emit 173.1) | FAIL |

### DSpark Code-Edit/Diff prompt set

| ckpt | temp | DSpark code req tok/s | DSpark code emit tok/s | target | status |
| --- | --- | --- | --- | --- | --- |
| v127 | T0 | 277.0 | 280.8 | >=260 | PASS |
| v127 | T0.6 | 267.5 | 275.5 | >=260 | PASS |
| v128 | T0 | 277.6 | 285.2 | >=260 | PASS |
| v128 | T0.6 | 288.0 | 294.9 | >=260 | PASS |

### DSpark overall category breakdown

| ckpt | temp | category | n | req tok/s | emit tok/s | tau | mean K | draft ms | verify ms | context ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v127 | T0 | Code/Diff/Agentic | 6 | 178.9 | 182.6 | 3.341 | 3.14 | 2.79 | 14.96 | 0.191 |
| v127 | T0 | Tools/JSON | 10 | 159.3 | 160.5 | 2.941 | 3.17 | 2.79 | 15.13 | 0.192 |
| v127 | T0 | Math | 2 | 210.8 | 211.5 | 4.301 | 4.48 | 2.78 | 17.29 | 0.193 |
| v127 | T0 | Chat | 6 | 145.0 | 146.1 | 2.379 | 2.10 | 2.77 | 13.18 | 0.184 |
| v127 | T0 | Overall | 24 | 164.9 | 166.7 | 3.014 | 3.00 | 2.79 | 14.78 | 0.190 |
| v127 | T0.6 | Code/Diff/Agentic | 6 | 172.1 | 176.7 | 3.202 | 3.04 | 2.79 | 14.84 | 0.195 |
| v127 | T0.6 | Tools/JSON | 10 | 166.6 | 169.1 | 3.142 | 3.26 | 2.80 | 15.31 | 0.196 |
| v127 | T0.6 | Math | 2 | 233.6 | 238.9 | 5.295 | 5.40 | 2.78 | 18.95 | 0.201 |
| v127 | T0.6 | Chat | 6 | 145.2 | 146.7 | 2.441 | 2.25 | 2.77 | 13.48 | 0.196 |
| v127 | T0.6 | Overall | 24 | 168.2 | 171.2 | 3.161 | 3.13 | 2.79 | 15.04 | 0.196 |
| v128 | T0 | Code/Diff/Agentic | 6 | 181.7 | 183.7 | 3.165 | 3.06 | 2.79 | 14.03 | 0.191 |
| v128 | T0 | Tools/JSON | 10 | 174.9 | 177.4 | 3.150 | 3.31 | 2.80 | 14.49 | 0.192 |
| v128 | T0 | Math | 2 | 206.9 | 211.4 | 3.977 | 3.99 | 2.78 | 15.67 | 0.201 |
| v128 | T0 | Chat | 6 | 163.0 | 164.7 | 2.618 | 2.30 | 2.78 | 12.83 | 0.185 |
| v128 | T0 | Overall | 24 | 176.3 | 178.6 | 3.090 | 3.05 | 2.79 | 14.06 | 0.191 |
| v128 | T0.6 | Code/Diff/Agentic | 6 | 177.5 | 179.6 | 3.077 | 2.95 | 2.78 | 13.87 | 0.184 |
| v128 | T0.6 | Tools/JSON | 10 | 165.2 | 167.3 | 2.914 | 3.15 | 2.79 | 14.24 | 0.189 |
| v128 | T0.6 | Math | 2 | 214.0 | 214.1 | 4.253 | 4.62 | 2.78 | 16.74 | 0.192 |
| v128 | T0.6 | Chat | 6 | 160.3 | 162.5 | 2.583 | 2.27 | 2.77 | 12.79 | 0.187 |
| v128 | T0.6 | Overall | 24 | 171.1 | 173.0 | 2.984 | 3.00 | 2.78 | 13.99 | 0.188 |

## Step 2 — B=4 ctx128 regression and heated 2K/8K pure-BF16 prefill

| ckpt | ctx | KV/batch | chunk | trials/gen | tok/s (B4 aggregate) | target tok/s | peak GiB | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v127 | 2048 | bf16 | 512 | 3 | 2341.9 | 2300 | 14.1133 | PASS |
| v127 | 8192 | bf16 | 512 | 3 | 2722.0 | 2700 | 14.3633 | PASS |
| v128 | 2048 | bf16 | 512 | 3 | 2390.6 | 2300 | 12.5215 | PASS |
| v128 | 8192 | bf16 | 512 | 3 | 2763.8 | 2700 | 12.7715 | PASS |
| v127 | 128 | int4 B=4 | - | 144 | 335.8 | 318 | - | PASS |
| v128 | 128 | int4 B=4 | - | 144 | 339.2 | 318 | - | PASS |

## Step 2 — v127 + DFlash-2 + 32K INT4 VRAM gate

| setup | ctx | KV | prefill s | peak alloc GiB | peak reserved GiB | budget GiB | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v127 + DFlash-2 + 32K INT4 | 32768 | int4 | 21.82 | 14.2474 | 14.3984 | 15.2 | PASS |

## HIP kernel resource audit (`-Rpass-analysis=kernel-resource-usage`)

| HIP source | compiled functions | private >0 | VGPR/SGPR spills | source sha256 (12) | status |
| --- | --- | --- | --- | --- | --- |
| qwen4_decode.hip | 406 | 0 | 0 | 85df02f1de1e | PASS |
| gemv_col256.hip | 382 | 0 | 0 | 90ef2cb75790 | PASS |
| **total** | 788 | 0 | 0 | - | PASS |

## Gate verdict table

| gate | result | threshold | status |
| --- | --- | --- | --- |
| Engram ram/nvme offload parity | max_abs 0.0 all four; auto=ram; M1 5.46/28.05 µs ram/nvme | max_abs==0.0 | PASS |
| DFlash-2 8-step unit parity | logit cos min 0.999908 / mean 0.999966, 8/8 argmax | >=0.999 | PASS |
| DFlash-2 draft latency | 2.901 ms/block (median 2.845) | <=2.0 ms target | FAIL |
| Lossless greedy 3 modes x 2 ckpts | 384/384 all 6 rows | 384/384 exact | PASS |
| Sampled MC N=2000 TV / top-5 | max TV 0.009109, max top5 0.009109 | TV<=0.03, top5<=0.015 | PASS |
| Speed overall vs exp135 | best new beats exp135 in 2/4 ckpt x temp cells (req+emit) | strictly beat all 4 | FAIL |
| Speed overall >=210 emitted tok/s | 0/4 ckpt x temp cells | >=210 tok/s | FAIL |
| Speed Code-Edit/Diff >=260 tok/s | min req 267.5, min emit 275.5 | >=260 tok/s | PASS |
| v127 + DFlash-2 32K INT4 VRAM | peak reserved 14.3984 GiB (all_m=True) | <=15.2 GiB | PASS |
| B=4 ctx128 replicated | v127 335.8, v128 339.2 tok/s | >=318 tok/s | PASS |
| Heated 2K/8K BF16 prefill | v127 2341.9/2722.0, v128 2390.6/2763.8 tok/s | >=2300/>=2700 | PASS |
| Live welq serve --dflash2 --engram-offload ram | spec=dflash2, dflash2=True, engram=ram, SSE 64 tok status 200 @ 73.47 tok/s | SSE + health PASS | PASS |
| HIP kernel resource audit | 788 functions, 0 private / 0 spills | 0 private/spills | PASS |
| pytest tests/test_exp137.py + all fast | 5 fast (+0 fail) + 3 GPU; allfast 33 pass | 100% pass | PASS |
| Source audit | 47 files, 0 forbidden imports/sys.path, disk 92.61 GiB | 0 forbidden | PASS |
| Protected assets | v127/v128 snapshots 47/47 files; mtp MD5 3daf20e4...; vision MD5 23db3f26...; v95 MD5 d61571d4... | all unchanged | PASS |

## Protected assets (unchanged)

| protected asset | bytes/state | gate | status |
| --- | --- | --- | --- |
| v127 | 47 files / 23852860932 B | byte/mtime snapshot | PASS |
| v128 | 47 files / 21839502200 B | byte/mtime snapshot | PASS |
| mtp_welq | 452803836 B md5 3daf20e4f3618781fcfceda39dbce2e9 | unchanged | PASS |
| vision_welq | 893244337 B md5 23db3f26649d4aed0485fa40c8f5e43e | unchanged | PASS |
| v95 | 1742135475 B md5 d61571d4b6bd044944ffb57624b7d65d | unchanged | PASS |

Reproduce scripts: `exp_opt/exp_opt137/scripts/step0_disk137.py`, `step0_audit137.py`,
`step0_engram137.py`, `step1_download137.py`, `step1_parity137.py`, `step1_lossless137.py`,
`step2_vram137.py`, `step2_b4prefill137.py`, `step2_kernel_audit137.py`,
`step3_bench137.py`, `step3_server137.py`, `step3_pytest137.py`, `step3_source_audit137.py`,
`protected_md5_137.py`, `make_tables137.py`.
