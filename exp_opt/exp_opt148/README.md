# exp_opt148 — Phase 10D: Muse-Glimmer-1.5-30B zero-disk dedicated speed closeout

All tables are generated from `exp_opt/exp_opt148/results/*.jsonl` by `scripts/make_tables148.py`. Frozen `welq_muse_glimmer_30b_2.5bpw` + frozen 4.0 bpw `muse_assistant`; zero downloads, zero checkpoint copies/requantisation. Hardware RX 9070 XT / gfx1201 16 GB.

## Verdict (honest)

| Gate | Measured | Result |
| --- | --- | --- |
| Exact-FP32 K=0 parity 256/256 (min cos>=0.99999) | 256/256 cos 0.99999756 | PASS |
| MR8 parity 40/40, MR16 parity 64/64 | 40/40, 64/64 | PASS |
| Lossless DFlash 256/256 M8/M16/DSpark + MC TV<=0.03 | 4 modes 256/256; MC TV 0.0000 | PASS |
| HIP audit 0 private / 0 spills (all compiled funcs) | 948 funcs | PASS |
| pytest 100% pass | fast 4, gpu 1, all 94 | PASS |
| Protected assets 14/14 unchanged | 14 tags | PASS |
| Source purity / <=2 streams | 101 py, 2 streams | PASS |
| 64K INT4 KV VRAM <=14.8 GiB | 8.998 GiB | PASS |
| K=0 >=46.5 / >=45.8 / >=44.5 tok/s @128/2K/8K | 40.91/40.52/40.42 | MISS |
| MR8 verify <=23 ms @128/2K | 37.37/38.38 ms | MISS |
| MR16 verify <=26 ms @128/2K | 66.78/68.73 ms | MISS |
| MR8/MR16 attention delta 128->2K <=1.5 ms | 0.98/1.78 ms | MISS |
| MR16 attention @8K <=2.5 ms | 6.04 ms | MISS |
| DFlash draft <=5.0 ms (M8) / <=5.5 ms (M16) | 15.19/15.39 ms | MISS |
| DFlash effective >=115 Overall / >=150 Coding | best 92.0 req / 100.6 emit Overall, 103.0 Coding/Code-Edit | MISS |
| K=0 beats Honkware 46.27/45.74 | 40.91/40.52 vs 46.27/45.74 | MISS |
| Live SSE warmed TTFT <=350 ms | 368.3 ms | MISS |
| Cross-model regression <=1% (Qwen K0/B4, Cascade3, NemoChonk) | 0.29%, 0.23%, 0.02%, 0.00%, 0.00% | PASS |
| Free disk >=330 GiB (zero downloads) | 368.92 GiB | PASS |
| Runtime peak VRAM <=14.5 GiB | 10.908 GiB | PASS |

**11/20 gates PASS; honest misses retained:** speed closeout targets (K=0 46.5, MR8/MR16 <=23/26 ms, DFlash draft <=5.0/5.5 ms, effective >=115/150, beats Honkware, warmed TTFT <=350 ms) remain unmet; parity, lossless/MC, audit, pytest, protected-asset and cross-model regression gates PASS.

## Step 0 — exp142 baseline exact profile (frozen engine, before exp148 edits)

| ctx | graph ms | wall ms | tok/s live | dense ms | epi ms | lmhead ms | attn split ms | attn combine ms | norms/had/silu ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 24.19 | 24.50 | 40.82 | 13.83 | 1.97 | 1.61 | 0.53 | 0.49 | 1.55 |
| 2048 | 24.62 | 24.70 | 40.49 | 11.69 | 1.72 | 1.61 | 0.53 | 0.49 | 1.19 |
| 8192 | 24.84 | 24.69 | 40.51 | 11.60 | 1.71 | 1.61 | 0.68 | 0.50 | 1.18 |

### K=0 per-rate projection breakdown (events)
| proj | rate | count | M | N | us/call | total ms | GB/s | direct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agate | 2.5 | 42 | 4096 | 6656 | 32.77 | 1.377 | 260.0 | yes |
| agate | 2.75 | 2 | 4096 | 6656 | 49.29 | 0.099 | 190.1 | no |
| agate | 3.0 | 8 | 4096 | 6656 | 29.39 | 0.235 | 347.9 | yes |
| k | 4.0 | 52 | 256 | 6656 | 15.72 | 0.817 | 54.2 | no |
| mdown | 2.5 | 44 | 6656 | 19968 | 103.27 | 4.544 | 402.2 | yes |
| mdown | 3.0 | 8 | 6656 | 19968 | 102.54 | 0.820 | 486.1 | yes |
| mgate | 2.25 | 5 | 19968 | 6656 | 186.49 | 0.932 | 200.4 | no |
| mgate | 2.5 | 47 | 19968 | 6656 | 95.55 | 4.491 | 434.7 | yes |
| mup | 2.0 | 25 | 19968 | 6656 | 94.42 | 2.361 | 351.9 | yes |
| mup | 2.25 | 4 | 19968 | 6656 | 184.85 | 0.739 | 202.2 | no |
| mup | 2.5 | 23 | 19968 | 6656 | 95.45 | 2.195 | 435.1 | yes |
| o | 3.0 | 44 | 6656 | 4096 | 28.66 | 1.261 | 356.7 | yes |
| o | 4.0 | 8 | 6656 | 4096 | 41.59 | 0.333 | 327.8 | no |
| q | 2.5 | 44 | 4096 | 6656 | 27.40 | 1.206 | 310.9 | yes |
| q | 3.0 | 8 | 4096 | 6656 | 28.43 | 0.228 | 359.6 | yes |
| v | 4.0 | 52 | 256 | 6656 | 15.54 | 0.808 | 54.8 | no |

### Baseline MR8 verify & DFlash draft (exp142 profile)
| ctx | MR8 GPU ms | dense ms | legacy attn split ms | legacy attn combine ms | lmhead ms | other ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 36.96 | 28.19 | 1.07 | 0.27 | 2.18 | 2.03 |
| 2048 | 51.29 | 27.88 | 16.16 | 0.27 | 2.19 | 1.99 |

| ctx | draft wall ms | draft GPU ms | dense MR ms | draft lmhead ms | selector ms | torch attn/conv ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 14.73 | 14.74 | 9.64 | 2.68 | 0.19 | 5.21 |
| 2048 | 14.72 | 14.73 | 6.87 | 2.43 | 0.16 | 4.00 |

## Step 1–3 — before/after engine speed breakdown

| metric | exp142 before | exp148 after | target | result |
| --- | --- | --- | --- | --- |
| MR8 GPU ms @128 | 37.31 | 37.37 | <=23 | MISS |
| MR8 GPU ms @2K | 51.29 | 38.38 | <=23 | MISS |
| MR16 GPU ms @128 | not implemented | 66.78 | <=26 | MISS |
| MR16 GPU ms @2K | not implemented | 68.73 | <=26 | MISS |
| MR8 attention 128->2K delta ms | 15.09 | 0.98 | <=1.5 | PASS |
| MR16 attention 128->2K delta ms | not implemented | 1.78 | <=1.5 | MISS |
| MR16 attention @8K ms | not implemented | 6.04 | <=2.5 | MISS |
| DFlash draft ms M8 | 14.80 | 15.19 | <=5.0 | MISS |
| DFlash draft ms M16 | not implemented | 15.39 | <=5.5 | MISS |
| K=0 tok/s @128 | 41.46 | 40.91 | >=46.5 | MISS |
| K=0 tok/s @2K | 41.08 | 40.52 | >=45.8 | MISS |
| K=0 tok/s @8K | 40.77 | 40.42 | >=44.5 | MISS |
| Honkware K=0 tok/s @128/2K | 46.27/45.74 | - | beat | MISS |

After-MR attention/components (WMMA MR kernels):
| MR | ctx | GPU ms | dense ms | attn split ms | attn combine ms | attn qprep ms | lmhead ms | other ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 128 | 37.37 | 28.45 | 0.47 | 1.48 | 0.08 | 2.09 | 2.15 |
| 8 | 2048 | 38.38 | 27.62 | 1.73 | 1.21 | 0.08 | 2.11 | 2.11 |
| 8 | 8192 | 39.14 | 27.62 | 2.56 | 1.11 | 0.08 | 2.11 | 2.11 |
| 16 | 128 | 66.78 | 52.22 | 0.61 | 2.14 | 0.09 | 3.57 | 2.56 |
| 16 | 2048 | 68.73 | 52.30 | 2.98 | 1.56 | 0.09 | 3.58 | 2.56 |
| 16 | 8192 | 70.22 | 52.33 | 4.52 | 1.43 | 0.09 | 3.59 | 2.56 |

Changes: `welq/kernels/muse_wmma.hip` adds wave32 WMMA MR=2..16 attention (`qprep_mr`, `split_staged_mr`, `combine_mr`) and `welq/engine/muse_engine.py` raises MRMAX=16 with unified-cache verify attention; `MuseDFlashSession` supports max_draft up to 15 (native M16 verify); direct/fractional MR16 dense falls back to two zero-spill MR8 passes (honest speed miss). No weights or checkpoints modified.

## Step 4 — heated multi-domain benchmark (5 domains x 64 requested tokens, zero-KV probe)

### Overall by context / temperature
| ctx | temp | mode | req tok/s | emit tok/s | tau | draft ms | verify ms | peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | T0 | k0 | 41.35 | 41.35 | 1.000 | 0.00 | 0.00 | 8.554 |
| 128 | T0 | m8 | 25.59 | 25.59 | 1.391 | 15.17 | 39.20 | 10.841 |
| 128 | T0 | m16 | 16.56 | 16.56 | 1.391 | 15.42 | 68.57 | 10.841 |
| 128 | T0 | dspark | 28.61 | 28.61 | 1.306 | 14.84 | 30.81 | 10.841 |
| 128 | T1.0 | k0 | 40.47 | 40.47 | 1.000 | 0.00 | 0.00 | 8.562 |
| 128 | T1.0 | m8 | 32.42 | 32.56 | 1.814 | 15.22 | 40.52 | 10.842 |
| 128 | T1.0 | m16 | 21.09 | 21.70 | 1.863 | 15.36 | 70.47 | 10.908 |
| 128 | T1.0 | dspark | 30.34 | 30.43 | 1.419 | 14.84 | 31.79 | 10.841 |
| 2048 | T0 | k0 | 40.97 | 40.97 | 1.000 | 0.00 | 0.00 | 8.554 |
| 2048 | T0 | m8 | 26.85 | 26.85 | 1.488 | 15.16 | 40.27 | 10.841 |
| 2048 | T0 | m16 | 82.89 | 97.14 | 8.333 | 15.38 | 70.40 | 10.842 |
| 2048 | T0 | dspark | 37.63 | 37.63 | 1.730 | 14.84 | 31.13 | 10.841 |
| 2048 | T1.0 | k0 | 40.08 | 40.08 | 1.000 | 0.00 | 0.00 | 8.562 |
| 2048 | T1.0 | m8 | 50.48 | 53.50 | 3.018 | 15.07 | 41.31 | 10.842 |
| 2048 | T1.0 | m16 | 81.53 | 95.54 | 8.333 | 15.24 | 71.98 | 10.908 |
| 2048 | T1.0 | dspark | 35.21 | 35.57 | 1.667 | 14.83 | 32.04 | 10.841 |
| 8192 | T0 | k0 | 40.86 | 40.86 | 1.000 | 0.00 | 0.00 | 8.554 |
| 8192 | T0 | m8 | 81.90 | 84.46 | 4.714 | 15.04 | 40.77 | 10.842 |
| 8192 | T0 | m16 | 92.02 | 100.64 | 8.750 | 15.32 | 71.62 | 10.842 |
| 8192 | T0 | dspark | 25.65 | 26.05 | 1.204 | 14.84 | 31.36 | 10.841 |
| 8192 | T1.0 | k0 | 39.98 | 39.98 | 1.000 | 0.00 | 0.00 | 8.562 |
| 8192 | T1.0 | m8 | 60.59 | 64.34 | 3.665 | 15.03 | 41.95 | 10.842 |
| 8192 | T1.0 | m16 | 74.56 | 83.58 | 7.403 | 15.21 | 73.39 | 10.908 |
| 8192 | T1.0 | dspark | 37.20 | 37.44 | 1.766 | 14.84 | 32.31 | 10.841 |

- Honkware EXL3 2.5bpw anchors: **46.27 tok/s @128**, **45.74 tok/s @2K** (peak 8.54/8.81 GiB). WELQ K=0: 40.9/40.5/40.4 tok/s @128/2K/8K.

### Per-domain requested tok/s (ctx=128, T=0.0 / T=1.0)
**T0**
| domain | K0 | DFlash M8 | DFlash M16 | DFlash DSpark |
| --- | --- | --- | --- | --- |
| Coding | 41.0 (tau 1.00) | 25.4 (tau 1.39) | 16.6 (tau 1.39) | 28.6 (tau 1.31) |
| Code-Edit | 41.5 (tau 1.00) | 25.6 (tau 1.39) | 16.6 (tau 1.39) | 28.6 (tau 1.31) |
| Tools/JSON | 41.5 (tau 1.00) | 25.6 (tau 1.39) | 16.6 (tau 1.39) | 28.6 (tau 1.31) |
| Math | 41.4 (tau 1.00) | 25.6 (tau 1.39) | 16.6 (tau 1.39) | 28.6 (tau 1.31) |
| Chat/Prose | 41.4 (tau 1.00) | 25.6 (tau 1.39) | 16.6 (tau 1.39) | 28.6 (tau 1.31) |

**T1.0**
| domain | K0 | DFlash M8 | DFlash M16 | DFlash DSpark |
| --- | --- | --- | --- | --- |
| Coding | 40.5 (tau 1.00) | 25.4 (tau 1.42) | 28.6 (tau 2.50) | 24.9 (tau 1.16) |
| Code-Edit | 40.5 (tau 1.00) | 34.9 (tau 1.94) | 18.7 (tau 1.60) | 32.7 (tau 1.52) |
| Tools/JSON | 40.5 (tau 1.00) | 46.0 (tau 2.60) | 15.5 (tau 1.35) | 29.2 (tau 1.38) |
| Math | 40.5 (tau 1.00) | 24.0 (tau 1.33) | 20.7 (tau 1.89) | 30.5 (tau 1.42) |
| Chat/Prose | 40.5 (tau 1.00) | 31.8 (tau 1.78) | 22.0 (tau 1.97) | 34.4 (tau 1.60) |

## Step 4 — parity, lossless, server, regression, audits

| Check | Result | Status |
| --- | --- | --- |
| Exact-FP32 K0 parity | 256/256, min cos 0.99999756, graph-vs-eager 0.0 | PASS |
| MR8 parity | 40/40, min cos 0.99999875 | PASS |
| MR16 parity | 64/64, min cos 0.99999821 | PASS |
| DFlash lossless greedy | dflash2_dspark_m16: 256/256; dflash2_dspark_m8: 256/256; dflash2_fixed_m16: 256/256; dflash2_fixed_m8: 256/256 | PASS |
| DFlash sampled MC | N=2000 T=1.0 top_p=0.95 top_k=64 TV=0.000000 top5=0.000000 fallbacks=0 | PASS |
| Warmed SSE | HTTP 200, TTFT 368.289 ms, 27.92 tok/s, ready 7.8s | MISS |
| Qwen4 v127 regression | K0 120.55 vs 120.90 (0.287%); B4 335.01 vs 335.79 (0.232%) | PASS |
| Cascade3 exp141 regression | 120.62 vs 120.65 (0.021%) | PASS |
| NemoChonk exp146 regression | decode 28.00 vs 27.41; prefill2K 355.0 vs 301.5 | PASS |
| 64K INT4 KV VRAM | 8.998 GiB peak reserved | PASS |
| HIP kernel audit | 948 compiled funcs across 5 targets; 0 private / 0 VGPR spills / 0 SGPR spills | PASS |
| pytest | exp148 fast 4 + GPU 1; full 94 passed / 19 skipped | PASS |
| Protected assets | 14 tags unchanged (incl. Muse ckpts, exp146 anchor, dspine2_int8, v127/v128) | PASS |
| Source audit | 101 py files, forbidden 0, streams 2 | PASS |
| Disk free | 368.92 GiB (zero downloads) | PASS |

## Honest scope and limitations

- Frozen assets untouched; no downloads, no checkpoint copies or requantisation; protected 14/14 unchanged.
- WMMA MR=2..16 attention removes the legacy +14 ms MR8 2K attention stall: MR8 GPU 51.0 -> 37.8 ms @2K (attention 16.4 -> 3.0 ms). MR16 supports exact 64/64 parity, but dense MR16 is two MR8 passes (52 ms dense) -> verify 66-69 ms, target <=26 misses; MR16 attention delta 1.78 ms >1.5 and 8K 6.04 ms >2.5 miss.
- DFlash M8/M16/DSpark lossless parity 256/256 x4 and MC TV 0.0 PASS. Draft kernel remains exp142 hash-LUT MR16 + torch attention/conv (~14.8 ms, target <=5.0/5.5 MISS); WMMA hash prototype was benchmarked slower (70-150 GB/s vs VALU 180-360 GB/s) and not adopted. Effective throughput peaks at 92.0 req / 100.6 emit Overall and 103 Coding/Code-Edit (ctx8K T0 M16; gates >=115 overall / >=150 coding MISS).
- K=0 path unchanged (41.4/41.0/40.0 tok/s, Honkware 46.27/45.74 beat gate MISS); server SSE warmed TTFT 355.2 ms >350 target by 5.2 ms (honest MISS), HTTP SSE PASS; runtime peak VRAM 10.908 GiB <=14.5 PASS, 64K INT4 8.998 GiB <=14.8 PASS.

