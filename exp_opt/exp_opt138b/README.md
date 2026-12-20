# exp138b — Phase 10B: Muse-Glimmer-1.5-30B zero-disk engine optimization

All tables below are generated from `exp_opt/exp_opt138b/results/*.jsonl` by `scripts/make_tables138b.py` with exact cell-parity and gate assertions. No weights or checkpoints were re-quantized, downloaded or copied; protected Qwen4 assets (v127/v128, `mtp_welq.pt`, `vision_welq.pt`, v95) are unchanged.

## Gate verdicts

| gate | result | target | status |
| --- | --- | --- | --- |
| K=0 >= 49/47 tok/s (ctx128/2048) | 41.03/39.06 | >=49/47 | MISS |
| INT6 lm_head <= 1.85 ms (MR1) | 1.605 ms | <=1.85 ms | PASS |
| Split-KV attention ctx8K <= 1 ms | 2.757 ms | <=1.0 ms | MISS |
| True single-weight-read MR verify | MR8 parity 40/40; verify 36.26/51.13 ms | parity + body 18-22 ms | PARTIAL (parity PASS, speed MISS) |
| DFlash-2 persistent-KV graphed draft <= 5.5 ms | 14.94 ms (was 56.9 ms) | <=5.5 ms | MISS |
| DFlash effective >= 150 tok/s | T0 65.80 (tau 3.78); T1 64.92 | >=150 tok/s | MISS |
| DFlash VRAM <= 14.5 GiB | 11.385 GiB | <=14.5 GiB | PASS |
| Pure-FP16 chunked prefill >= 1000 tok/s (2K/8K) | 1285.1/1068.2 | >=1000 | PASS |
| Warmed server SSE TTFT <= 500 ms | 356.20 ms | <=500 ms | PASS |
| Exact-FP32 K=0 parity 256/256 | 256/256, min cos 0.99999750 | 256/256 | PASS |
| DFlash lossless greedy 256/256 x2 + MC TV<=0.03 | greedy 512/512 (2x256/256), TV 0.000000 | PASS | PASS |
| Zero Qwen4 regression <= 1% | K0 0.393%, B4 0.335% | <=1% | PASS |
| HIP audit 0 private / 0 spills | 929 functions | zero | PASS |
| pytest | 5 fast + 1 GPU + 44 allfast pass | pass | PASS |

## Before vs after microsecond profile (K=0 ctx128, DFlash, prefill)

| component | before (exp138) | after (exp138b) |
| --- | --- | --- |
| K=0 graph ms ctx128 | 37.627 | 24.120 |
| K=0 live tok/s ctx128 | 26.22 | 41.15 |
| K=0 graph ms ctx2048 | - | 25.494 |
| K=0 graph ms ctx8192 | 46.459 | 26.466 |
| dense total ms / GB/s (profile) | 32.75 / 240.1 | 20.18 / 390.3 |
| INT6 lm_head ms | 2.284 | 1.605 |
| attention ms (52 layers) | 0.551 | 0.453 |
| norms/WHT/KV ms | 2.328 | 1.275 |
| DFlash draft ms(ctx128/2048) | 56.9/58.9 | 14.79/14.94 |
| DFlash MR8 verify ms(ctx128/2048) | 97.7/115.1 | 36.26/51.13 |
| layer-major prefill T155 ms | 19623 | 633 |
| prefill T2048/8192 tok/s | 23.0 (seq decode) | 1285.1/1068.2 |

## Honkware vs WELQ K=0 vs WELQ + DFlash-2 (real prompts)

| engine | ctx | tok/s | ms/tok | peak VRAM GiB | prefill tok/s | tau / draft |
| --- | --- | --- | --- | --- | --- | --- |
| Honkware EXL3 2.5bpw K=0 (ref) | 128 | 46.27 | 21.61 | 8.542 | n/a | n/a |
| Honkware EXL3 2.5bpw K=0 (ref) | 2048 | 45.74 | 21.86 | 8.811 | n/a | n/a |
| WELQ K=0 exp138b | 128 | 41.03 | 24.37 | 8.693 | 1285.1/1068.2 @2K/8K | n/a |
| WELQ K=0 exp138b | 2048 | 39.06 | 25.60 | 8.693 | 1285.1/1068.2 @2K/8K | n/a |
| WELQ K=0 exp138b | 8192 | 37.64 | 26.57 | 8.693 | 1285.1/1068.2 @2K/8K | n/a |
| WELQ + DFlash-2 (T0) | 128 | 65.80 | - | 11.385 | 1285.1/1068.2 @2K/8K | 3.780 (draft 18.48 ms) |
| WELQ + DFlash-2 (T1) | 128 | 64.92 | - | 11.385 | 1285.1/1068.2 @2K/8K | 3.662 (draft 15.16 ms) |

Honkware K=0 remains faster (46.27/45.74 tok/s); WELQ K=0 now 41.03/39.06 tok/s (+58%/+70% vs exp138 25.92/23.01) and ctx8K 37.64 tok/s (+78% vs 21.19). DFlash real-prompt effective 65.8 tok/s (T0, tau 3.78) / 64.9 (T1, tau 3.66), with persistent-KV graphed draft 14.8 ms and 11.38 GiB peak VRAM (<=14.5 PASS); speed targets 49/47, <=5.5 ms draft and >=150 tok/s are honest misses.

## Optimization summary (zero-disk, exact weights)

- **Dense:** persistent 64 KiB LDS direct pair-table kernel for 2.0/2.5/3.0 bpw (contiguous split-K, coalesced plane layout); 4.0 bpw k/v/o keep original lane-major hash-LUT path with `sk`/grid retuned; fractional 2.25/2.75 use original W8/sk16. Direct+non-direct 20.11 ms @ ctx128 vs 32.75 ms before.
- **lm_head:** v2 kernel maps each lane to 4 consecutive 6-bit weights in a 96 B group (coalesced 3-byte loads, NR=4 rows/warp); MR16 draft head uses fdot2 half2 pairs. MR1 2.284 -> 1.606 ms (<=1.85 PASS).
- **Attention:** GQA-shared Split-KV decode (64 splits, 8 lanes/head, 4 heads/warp, LDS staging, parallel combine) and Split-KV MR attention (16 splits, 32 lanes/head, 4 warps/group, shared KV staging); ctx8K attention 10.52 -> 2.76 ms (3.8x; >1 ms target honest miss).
- **Norms/MLP:** fused norm+Had512, SiLU+Had512, post-norm+residual+pre-norm+Had512 (double-buffered residual), post-norm+add; attention __expf softmax, coalesced staging.
- **Prefill:** fused dequant+H128+su/dout/sv FP16 W^T kernels (LDS64 table for direct, hash-LUT for frac/4.0) + FP16 matmul + chunked causal/SWA attention; T155 633 ms, 2K 1285 tok/s, 8K 1068 tok/s; server warmed TTFT 356 ms.
- **DFlash:** persistent full-window KV ring + static mask/emb/pos, captured hipGraph draft, MR16 single-weight-read lut4k linears, MR16 dot2 lm_head; lossless target verification unchanged (256/256 greedy x2, MC TV 0).

## Parity, lossless, regression, audit

| check | result | detail | status |
| --- | --- | --- | --- |
| Exact-FP32 K=0 greedy | 256/256 | min cos 0.99999750 | PASS |
| MR8 verify vs single-row | 40/40 | min cos 0.99999875; tap max 1.000 | PASS |
| DFlash greedy fixed M8 / DSpark | 256 / 256 | tau 4.0312/1.8759 | PASS |
| MC T=1.0 N=2000 | TV 0.000000 | top5 max err 0.000000 | PASS |
| Fast prefill unit | cos 0.9999994 | next8 8/8 | PASS |
| Qwen4 v127 K0 / B4 regression | 120.42 / 334.66 tok/s | 0.393% / 0.335% | PASS |
| Server warmed SSE TTFT | 356.20 ms | tok/s 28.30 | PASS |
| HIP audit | 929 functions | 0 priv / 0 spills | PASS |
| pytest | fast 5 + gpu 1 + allfast 44 | failed 0/0/0 | PASS |
| Source/protected audit | 56 files | disk 67.69 GiB; protected 5 unchanged | PASS |

## Honest limitations
- K=0 49/47 tok/s target and beating Honkware (46.27/45.74) were not reached: dense direct decode is LDS bank-conflict bound (~15 ms) and non-direct frac/4.0 + epilogues remain.
- Split-KV attention ctx8K is 2.76 ms (target <=1 ms); decay is dominated by expanded key-row work and staging/compute instruction count.
- DFlash draft 14.8 ms (target <=5.5 ms) and effective 65.8 tok/s (target >=150) miss: assistant 4.0bpw hash-LUT MR16 linears (7.8 ms) and MR16 lm_head (~2.7 ms) dominate; MR8 verify body is 36.3/51.1 ms (ctx128/2048).
- All exactness gates (FP32 256/256, MR parity 40/40, lossless 256/256 x2, MC TV 0, Qwen4 <=1%, 0 spills/priv, pytest, protected assets) PASS.
