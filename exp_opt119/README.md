# exp119 — Phase 4F: Agentic Coding forensic autopsy, surgical v119, and live Qwen4 packed engine

ALL Markdown tables below are generated exclusively by `exp_opt119/scripts/make_tables119.py` from `exp_opt119/results/*.jsonl` (exact cell-parity round-trip, `bit_error == 0.0` on 40/40 layers, exact byte ceilings <= Mia, zero MANIFEST leakage, protected md5s unchanged, 0 priv / 0 VGPR spills / 0 SGPR spills across all audited HIP functions).

**Honest verdict: PART A quality gate FAIL; PART B parity/speed gate FAIL (functional hybrid partial engine only).**
Surgical `v119` is a real within-budget checkpoint (`10,894,346,526 B` excl. lm_head, `11,276,262,686 B` incl. lm_head, Engram `10,560,236,576 B`, 40/40 bit-exact pack, 235,806 B weight-MSE Delta-scale sidecar). Its full Mia-11 result is **KL 0.089324 / Top-1 92.922% / PPL 2.1301**, i.e. **-1.20% vs Mia** (KL 0.088267) and **6/11 domain KL wins**: it lowers Agentic Coding KL by 1.90% vs v118 but regresses 8 other domains, so it loses to v118 overall. Part B loads packed v119 directly (10.70 GiB, 8.2 s load) and generates coherent text, but is a hybrid HF-layer eager engine with only packed dense/MoE + INT6 lm_head HIP kernels, no CUDA graph, **15.95 tok/s at ctx 128** vs Mia 91.56/88.87 tok/s, and step-0 logit cos 0.98792 (< 0.9999) with 30/32 token matches.

## Step A.1 — Agentic Coding forensic autopsy (evidence)

Agentic Coding has 14 conversations / 10,422 assistant tokens; sequence lengths 1085–2327 (median 1720.0, mean 1703.64) vs other domains min/max 150/2204. v118 baseline Agentic KL 0.226713 vs Mia 0.197408 (gap 0.029305); top-5 conversations carry 71.0% of excess KL. Routed experts drive 79.2% of the gap, Engram 18.8%, spine_all 13.8% (GDN 13.2%, QSA 0.2%). Branch triggers: spine>=30% = False, Engram>=25% = False, experts/band/long-context drive = True. cal512 covers 99.9999% of routes at count>0 but only 82.8% at count>=4096, motivating longer/mixed calibration.

### Step A.1 — Agentic Coding component-swap autopsy (10,422 assistant tokens)

| model / swap | KL nats/tok | ΔKL vs v118 | share of gap % | Top-1 % | ΔTop-1 pp | ΔPPL % |
| --- | --- | --- | --- | --- | --- | --- |
| mia_base (reference) | 0.197408 | - | - | 90.750 | - | 2.958 |
| welq118_base | 0.226713 | +0.000000 |  | 89.992 | +0.000 | 6.465 |
| swap_engram | 0.221209 | -0.005504 | 18.8 | 89.695 | -0.297 | 5.977 |
| swap_spine_all | 0.222680 | -0.004033 | 13.8 | 89.762 | -0.230 | 6.294 |
| swap_GDN_only | 0.222849 | -0.003864 | 13.2 | 89.839 | -0.154 | 6.273 |
| swap_QSA_only | 0.226661 | -0.000052 | 0.2 | 89.829 | -0.163 | 6.253 |
| swap_routed_all | 0.203503 | -0.023210 | 79.2 | 90.578 | +0.585 | 3.693 |
| swap_L0_9 | 0.221294 | -0.005419 | 18.5 | 89.935 | -0.058 | 5.946 |
| swap_L10_19 | 0.222599 | -0.004114 | 14.0 | 90.175 | +0.182 | 6.154 |
| swap_L20_29 | 0.215845 | -0.010868 | 37.1 | 89.858 | -0.134 | 5.733 |
| swap_L30_39 | 0.223217 | -0.003496 | 11.9 | 89.868 | -0.125 | 5.520 |
| swap_lm_head | 0.226854 | +0.000141 | -0.5 | 90.079 | +0.086 | 6.468 |

### Step A.1 — sequence-length statistics by domain (Agentic Coding highlighted row at end)

| domain | convs | assistant tokens | seq tokens total | seq min | seq median | seq max | seq mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tools (Parallel) | 15 | 6891 | 19894 | 1135 | 1376.0 | 1548 | 1326.27 |
| Tools (Single) | 15 | 9266 | 21003 | 1232 | 1365.0 | 1593 | 1400.20 |
| Code Generation | 15 | 12754 | 20366 | 1149 | 1363.0 | 1652 | 1357.73 |
| Mathematics | 15 | 11109 | 17347 | 1056 | 1145.0 | 1286 | 1156.47 |
| Code Editing | 15 | 12349 | 21280 | 1201 | 1383.0 | 1745 | 1418.67 |
| Tools (Multi-Step) | 15 | 9367 | 22434 | 1207 | 1536.0 | 1732 | 1495.60 |
| General Chat | 14 | 9606 | 24323 | 1254 | 1722.5 | 2202 | 1737.36 |
| Tools (No-Call) | 14 | 15673 | 20742 | 1010 | 1452.5 | 2087 | 1481.57 |
| Multi-Turn Chat | 14 | 15927 | 20173 | 889 | 1313.0 | 2204 | 1440.93 |
| Short Chat | 14 | 2643 | 3649 | 150 | 261.5 | 334 | 260.64 |
| Agentic Coding | 14 | 10422 | 23851 | 1085 | 1720.0 | 2327 | 1703.64 |

### Step A.1 — top-5 contributing Agentic Coding conversations (v118 excess KL over Mia)

| rank | conversation | seq len | tokens | v118 KL | Mia KL | ΔKL | excess nats | excess share % | v118 Top-1 % | Mia Top-1 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | mia11_full_0145 | 2327 | 1350 | 0.235914 | 0.184638 | 0.051276 | 69.2 | 22.7 | 88.81 | 89.70 |
| 2 | mia11_full_0138 | 1679 | 831 | 0.247549 | 0.193803 | 0.053746 | 44.7 | 14.6 | 90.85 | 92.42 |
| 3 | mia11_full_0135 | 1500 | 731 | 0.183059 | 0.126007 | 0.057052 | 41.7 | 13.7 | 91.79 | 95.35 |
| 4 | mia11_full_0132 | 1085 | 700 | 0.184861 | 0.139242 | 0.045619 | 31.9 | 10.5 | 90.71 | 92.57 |
| 5 | mia11_full_0141 | 1899 | 969 | 0.210435 | 0.180157 | 0.030278 | 29.3 | 9.6 | 91.23 | 92.88 |

### Step A.1 — cal512 expert-hit coverage on Agentic Coding conversations

| coverage criterion | route hit % | weight-mass hit % | note |
| --- | --- | --- | --- |
| selected expert hit (count>0) | 100.000 | 100.000 | - |
| cal512 count >= 1 | 100.000 | 100.000 | - |
| cal512 count >= 10 | 99.999 | 99.999 | - |
| cal512 count >= 100 | 99.977 | 99.984 | - |
| cal512 count >= 1024 | 99.027 | 99.054 | - |
| cal512 count >= 4096 | 82.834 | 82.583 | - |
| overall unique-expert layer hit | 99.970 | - | - |
| target-only route hit (count>0) | 99.9999 | 99.9999 | - |
| token all-8-hit (count>0) | 99.9994 | - | - |

## Step A.2 — cal_long_qwen4, diagnostic screening, surgical v119

`cal_long_qwen4` is zero-leakage (1,047,890 tokens, 256 long 2052–4090 + 256 1024-token TriMix windows). A weight-MSE-optimal per-matrix Delta sidecar (`alpha=<W_ref,W_q>/<W_q,W_q>`, 235,806 B, zero payload-bit change) improved the Agentic diagnostic (-0.00243 KL, +0.15 pp Top-1) and passed all bytes/integrity gates; original plan to re-quantize only affected layers with cal_long was deferred because the projected 35–135 min build did not fit the session wall budget. The full Mia-11 evaluation shows this global sidecar overfits Agentic/Math and hurts 8 domains.

### Step A.2 — zero-leakage cal_long_qwen4

| calibration set | long windows | TriMix windows | total tokens | long len range | long mean | prompt/row disjoint | 8-word shingle disjoint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cal_long_qwen4 | 256 | 256 | 1047890 | 2052–4090 | 3069.3 | true | true |

### Step A.2 — Delta-scale diagnostic screening (same 14-conv batching)

| diagnostic variant (Agentic subset) | KL nats/tok | Top-1 % | quant PPL | scale spec |
| --- | --- | --- | --- | --- |
| base_check | 0.225530 | 89.800 | 2.2114 | None |
| scale_global | 0.233398 | 89.455 | 2.2538 | exp_opt119/work/scale_global_test.json |
| scale_unweighted | 0.223098 | 89.954 | 2.1894 | exp_opt119/work/delta_scale_unweighted.json |

### Step A.2 — surgical v119 checkpoint exact bytes and integrity

| check / byte gate | measured | ceiling | status |
| --- | --- | --- | --- |
| layers complete | 40/40 | 40/40 | PASS |
| bit_error_all_zero (40 layers + subrecords) | true | true | PASS |
| repack_equal_all | true | true | PASS |
| repack checks / tensors checked | 490 / 1129 | >0 | PASS |
| GPU text excl. lm_head | 10,894,346,526 B (10.146151 GiB) | <= 10,896,089,104 | PASS |
| GPU text incl. lm_head | 11,276,262,686 B (10.501838 GiB) | <= 11,278,009,364 | PASS |
| lm_head file | 381,916,160 B | <= 381,920,260 | PASS |
| Engram file + LUT | 10,560,236,544 + 32 B | <= 10,560,240,920 | PASS |
| Delta scale sidecar | 235,806 B (min 0.960088, max 0.9999102) | within 1,978,384 B slack | PASS |
| zero leakage vs MANIFEST | true | true | PASS |
| protected md5 unchanged (v113/v95) | true | true | PASS |

## Step A.3 — full Mia-11 head-to-head

Evaluated v119 reloaded strictly from disk with sidecar active, all 160 conversations / 116,007 Qwen4 assistant tokens against cached BF16 teacher and Mia EXL3-v2-12GB baseline.

### Step A.3 — full Mia-11 160-conversation / 116,007-token head-to-head

| domain | tokens | BF16 PPL | Mia KL | v118 KL | v119 KL | v119−v118 ΔKL | v119 vs Mia ΔKL % | v119 Top-1 % | Mia Top-1 % | ΔTop-1 pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tools (Parallel) | 6891 | 2.5869 | 0.105772 | 0.099682 | 0.102135 | 0.002453 | +3.44 | 93.281 | 93.063 | +0.218 |
| Tools (Single) | 9266 | 2.3945 | 0.099739 | 0.092520 | 0.093082 | 0.000561 | +6.67 | 93.643 | 93.525 | +0.119 |
| Code Generation | 12754 | 1.8344 | 0.042436 | 0.042850 | 0.046459 | 0.003609 | -9.48 | 94.668 | 94.825 | -0.157 |
| Mathematics | 11109 | 1.7791 | 0.096502 | 0.088606 | 0.086988 | -0.001618 | +9.86 | 95.004 | 94.554 | +0.450 |
| Code Editing | 12349 | 1.8201 | 0.043307 | 0.041938 | 0.044756 | 0.002818 | -3.35 | 94.558 | 94.996 | -0.437 |
| Tools (Multi-Step) | 9367 | 1.9384 | 0.052735 | 0.050512 | 0.049663 | -0.000849 | +5.83 | 96.893 | 96.765 | +0.128 |
| General Chat | 9606 | 2.6141 | 0.106208 | 0.103025 | 0.111960 | 0.008936 | -5.42 | 90.121 | 90.631 | -0.510 |
| Tools (No-Call) | 15673 | 1.9820 | 0.069961 | 0.059213 | 0.065341 | 0.006128 | +6.60 | 92.803 | 92.720 | +0.083 |
| Multi-Turn Chat | 15927 | 2.6565 | 0.092080 | 0.085840 | 0.093237 | 0.007397 | -1.26 | 90.381 | 90.413 | -0.031 |
| Agentic Coding | 10422 | 2.0862 | 0.197408 | 0.228580 | 0.224235 | -0.004344 | -13.59 | 89.973 | 90.750 | -0.777 |
| Short Chat | 2643 | 3.3723 | 0.114934 | 0.103981 | 0.112590 | 0.008609 | +2.04 | 88.384 | 88.422 | -0.038 |

### Step A.3 — overall full-model verdict

| model | Overall KL nats/tok | PPL | Top-1 agreement % | KL reduction vs Mia % | domain KL wins vs Mia |
| --- | --- | --- | --- | --- | --- |
| mia_exl3_12gb | 0.088267 | 2.1266 | 93.016 | - | - |
| welq_v118 | 0.086271 | 2.1402 | 93.180 | +2.26 | - |
| welq_v119 (sidecar) | 0.089324 | 2.1301 | 92.922 | -1.20 | - |

## Part B — live engine status (honest partial)

Implemented `welq/engine/qwen4_engine.py` + `welq/kernels/qwen4_engine_kernels.hip`: all 40 packed layers resident GPU (10.70 GiB load), packed Col256 dense GEMV (audited `gemv_col256.hip`), fused Top-8 expert path via rate-group index-select + existing MoE HIP kernel, host-mmapped full Engram NF4/Had128 decode, blocked pre-WHT and coalesced INT6 had2048 lm_head kernel (0.965 ms, 395 GB/s at 1 token; parity logit cos 0.999997 vs decoded Wlm). Not implemented: native HIP GDN conv/recurrent state, native QSA Split-KV GQA/indexer, CUDA-graph capture, hardware-faithful BF16 weight rounding; engine therefore fails speed and parity gates and ctx 2048/8192 were not run. Sample 32-token decode is coherent: ` records every token latency across the long formatted prompt stream. The quick brown fox jumps over the lazy dog while a precise engineering benchmark records every token latency across the long`.

### Step A.2/A.3 — release gate outcome (honest)

| A.2/A.3 quality gate | measured | target | status |
| --- | --- | --- | --- |
| Overall KL reduction vs Mia >= 7% | -1.20% | >= 7% | FAIL |
| Domain KL wins vs Mia >= 10/11 | 6/11 | >= 10/11 | FAIL |
| Overall Top-1 >= Mia | 92.922% vs 93.016% | >= Mia | FAIL |
| Exact bytes <= Mia (GPU excl/incl/Engram) | all true | all true | PASS |
| bit_error == 0.0 / 40 layers | 0.0 / 40/40 | 0.0 / 40 | PASS |

### Part B — honest partial live engine benchmark (v119 packed)

| ctx | load s | peak load GiB | peak decode GiB | tok/s | ms/tok | lm_head ms | lm_head GB/s | dense layer ms | MoE layer ms | Engram ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 8.21 | 10.702 | 10.851 | 15.948 | 62.704 | 0.965 | 395.4 | 0.064 | 0.376 | 0.077 |

### Part B — engine vs v119 streaming reference parity (honest)

| prompt tokens | greedy token matches | step-0 logit cos | step-0 logit rel | step-0 argmax match | status |
| --- | --- | --- | --- | --- | --- |
| [100, 200, 300, 400] | 30/32 | 0.9879236 | 0.155998 | true | FAIL |
| [500, 600, 700, 800] | 29/32 | 0.9982098 | 0.060672 | true | FAIL |

### Part B — HIP compile resource audit

| compiled HIP unit | compile rc | functions | 0 priv/spills |
| --- | --- | --- | --- |
| gemv_logn7 | 0 | 109 | true |
| gemv_logn10 | 0 | 117 | true |
| qwen4_engine | 0 | 2 | true |
| GLOBAL | - | 228 | true |

## Reproduce

- Step A.1: `forensic119.py`, `analyze_a1_119.py`; results `stepA1_*.jsonl`.
- Step A.2: `build_cal_long119.py`, `compute_scale119.py`, `eval_variant119.py`, `make_v119_dir119.py`, `finalize_ckpt119.py`; results `cal_long_119.jsonl`, `stepA2_*.jsonl`.
- Step A.3: `eval_packed119.py`; results `stepA3_welq_full119.jsonl`, `refs119.jsonl`.
- Part B: `exp_opt119/scripts/bench_engine119.py`, `test_engine_parity119.py`, `audit_kernels119.py`; results `partB_engine*.jsonl`.
- Tables: `make_tables119.py` (this file).
