# exp_opt123 — Phase 5A: Mia EXL3-16GB audit + full 40-layer cal_long WELQ-Qwen4-35B-16GB v123 + Mia-11 showdown + exp122 engine plug-in

**Status (honest):** `welq_qwen4_35b_16gb_v123` was built end-to-end from `cal_long_qwen4` (1,047,890 valid tokens, 172 batches, 1,049,462 padded): all 40 layers sequentially quantized with Spine-Col256-4bpw (`P2B16` gammas `(0.35, 0.06)`), all 256 experts/layer with the locked Step 0 policy **`A2_OptMix_20_25_30`**, `V2-Col256 P4aB16/blend05`, `n_prior=2048`, `H_seq=0.80 H_q + 0.20 H_t`. Every layer reloads with `bit_error == 0.0`, repack equality, zero sidecar bytes; GPU text bytes excl. lm_head **12,909,342,720 B (12.022762 GiB <= 12,909,355,024 B Mia-16GB ceiling)**, incl. lm_head **13,291,258,880 B (12.378449 GiB <= 13,291,275,284 B)**; Engram payload 10,560,236,544 B + 32 B LUT (`<= 10,560,240,920 B`), `lm_head_int6` 381,916,160 B (`<= 381,920,260 B`).

Full 116,007-token Mia-11: **v123 Overall KL 0.060077, Top-1 94.496%, PPL 2.1549** vs Mia v2-16GB 0.058186/94.466%/2.1519, Mia v3-16GB 0.060386/94.278%/2.1407, v121 0.084708/93.119%/2.1541. Honest quality read-out vs Mia-16GB: v123 strictly lowers Overall KL and raises Top-1 vs Mia v3-16GB (7/11 domain KL wins) and beats v121 on all 11 domains, but misses PPL vs both Mia-16GB builds and trails Mia v2-16GB in Overall KL (7/11 domain wins while Top-1 is +0.030 pp).

Engine plug-in into `welq/engine/qwen4_engine.py` (unchanged exp122 code, `WELQ_Q4_DECODE_BUILD` native HIP): exact-FP32-decoded v123 parity **64/64 + 64/64 = 128/128** greedy matches (`step-0 cos 1.000001311 / 1.000007391 >= 0.99999`); graph-vs-eager logit `max|diff| = 0.0e+00` at all ctx (exact 0.0); heated single-capture HIP-Graph wall throughput **101.75 / 97.80 / 97.37 tok/s @ctx128/2048/8192**, strictly beating Mia-16GB live `91.129 / 88.410 tok/s`; peak VRAM **12.899 GiB alloc / 12.926 GiB reserved (`<= 14.0`)**.

All Markdown tables below are generated exclusively by `exp_opt123/scripts/make_tables123.py` from `exp_opt123/results/*.jsonl` with exact cell-parity assertions, `bit_error == 0.0`, byte ceilings `<= Mia 16GB`, zero calibration leakage, 0 spills/0 privates across compiled HIP functions, engine parity/speed gates, and protected `v113`/`v95` MD5 + `v118`/`v121` snapshots unchanged (no post-hoc scale/alpha sidecars).

## Step 0 — Mia EXL3-v2/v3-16GB and v3-12GB forensic metadata audit

### Step 0 — Mia EXL3 16GB/12GB metadata (tensor index byte sums)

| tag | repo | bits | calibration | codebook | head bits | MTP bits | out_scales | 40-layer bytes | GPU text excl. lm_head B | GiB | GPU text incl. lm_head B | Engram B | lm_head B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2-16GB | Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB | 2.61 | 2048x384 | mul1 | 6 | 4 | auto | 11,883,831,312 | 12,909,355,024 | 12.022774 | 13,291,275,284 | 10,560,240,920 | 381,920,260 |
| v3-16GB | Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB | 2.61 | 4096x294 | mul1 | 6 | 4 | auto | 11,883,831,312 | 12,909,355,024 | 12.022774 | 13,291,275,284 | 10,560,240,920 | 381,920,260 |
| v3-12GB | Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB | 2.13 | 4096x294 | mul1 | 6 | 4 | auto | 9,870,565,392 | 10,896,089,104 | 10.147774 | 11,278,009,364 | 10,560,240,920 | 381,920,260 |

### Step 0 — per-family 40-layer byte sums (v2-16GB vs v3-16GB)

| family | v2-16GB 40-layer bytes | v3-16GB 40-layer bytes | identical |
| --- | --- | --- | --- |
| Engram / ngram_embedding | 41,992,192 | 41,992,192 | True |
| GDN attn | 638,369,640 | 638,369,640 | True |
| Gated Residual / HyperConnections | 677,642,240 | 677,642,240 | True |
| MoE routed experts | 10,223,738,880 | 10,223,738,880 | True |
| MoE shared experts | 79,421,920 | 79,421,920 | True |
| QSA attn | 170,834,080 | 170,834,080 | True |
| QSA indexer | 9,889,320 | 9,889,320 | True |
| routers | 41,943,040 | 41,943,040 | True |

### Step 0 — v2-16GB vs v3-16GB metadata diff

| check | result |
| --- | --- |
| text keys v2 / v3 | 31275 / 31275 |
| text key diff count | 0 |
| text layer bytes identical | True |
| text layer bit allocation identical | True |
| extra keys only in v3 | {"MTP": 788, "ngram_shard_duplicate": 128, "vision": 221} |
| v2 calibration | {"cols": 2048, "rows": 384} |
| v3 calibration | {"cols": 4096, "rows": 294} |
| v2 codebook / bits | mul1 / 2.61 |
| v3 codebook / bits | mul1 / 2.61 |
| v2 version / repo sha | 1.7.1 / 6866645ee44b889c9a417d84dd586057f53d7ca3 |
| v3 version / repo sha | 1.7.1 / 197e5d7b1bab34a7eccf071c507049b6544d4e54 |


## Step 0 — Mia EXL3-16GB full Mia-11 evaluation and live decode baseline

### Step 0 — Mia EXL3-16GB full Mia-11 (cached exp118 BF16 teacher logprobs)

| model | assistant tokens | Overall KL | Top-1 % | quant PPL | delta PPL vs BF16 | wall s | peak VRAM GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mia EXL3-v2-16GB | 116,007 | 0.058186 | 94.466 | 2.1519 | +0.122% | 206.4 | 12.515 |
| Mia EXL3-v3-16GB | 116,007 | 0.060386 | 94.278 | 2.1407 | -0.403% | 200.0 | 12.515 |

### Step 0 — Mia EXL3-16GB live B=1 decode (q4_35b ExLlamaV3 runtime, 128 generated tokens)

| model | ctx | heated tok/s | ms/tok | peak VRAM GiB | load s | TTFT s | decode wall s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mia EXL3-v2-16GB | 128 | 91.129 | 10.9735 | 12.000 | 8.73 | 0.6924 | 2.0860 |
| Mia EXL3-v2-16GB | 2048 | 88.410 | 11.3109 | 12.034 | 4.15 | 0.1092 | 1.5457 |
| Mia EXL3-v3-16GB | 128 | 90.857 | 11.0063 | 12.000 | 6.18 | 0.1646 | 1.5624 |
| Mia EXL3-v3-16GB | 2048 | 88.101 | 11.3506 | 12.034 | 5.13 | 0.1102 | 1.5517 |


## Step 0 — L25 16GB expert-allocation pre-flight (cal_long_qwen4, hidden SQNR + Agentic/smoke KL)

### Step 0 — L25 candidate quantization (V2-Col256 P4aB16/blend05, n_prior=2048)

| candidate | n20/25/30 | units | stored B | L25 Mia budget B | slack B | hidden SQNR dB | hidden RMS % | expert wall s | core s | mean RMS | max RMS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1_Unif25_plus_30 | 0/228/28 | 284 | 296,781,208 | 296,847,640 | 66,432 | 8.1536 | 39.1129 | 218.01 | 215.56 | 0.194104 | 0.210000 |
| A2_OptMix_20_25_30 | 51/126/79 | 284 | 296,781,208 | 296,847,640 | 66,432 | 8.1556 | 39.1039 | 182.58 | 180.51 | 0.198493 | 0.292600 |

### Step 0 — L25 proof-directory Agentic Coding and smoke KL (cached exp118 teacher)

| candidate | Agentic tokens | Agentic KL | Agentic Top-1 % | Agentic PPL | Agentic wall s | smoke tokens | smoke KL | smoke Top-1 % | smoke PPL | smoke wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1_Unif25_plus_30 | 10422 | 0.221481 | 90.012 | 2.2160 | 127.6 | 15766 | 0.084136 | 93.410 | 2.1295 | 145.0 |
| A2_OptMix_20_25_30 | 10422 | 0.222152 | 89.772 | 2.2186 | 128.4 | 15766 | 0.082858 | 93.410 | 2.1249 | 144.3 |

### Step 0 — pre-flight gate result

| item | value |
| --- | --- |
| locked winner policy | A2_OptMix_20_25_30 |
| winner | A2 |
| rule | no strict dominance on both KLs; lower J_proxy=0.91*smoke+0.09*agentic (A1 0.096497, A2 0.095394) |
| A1 strict dominance | False |
| A2 strict dominance | False |
| bytes equal | True |
| bit_error all zero | True |
| preflight wall s | 2342.0 |
| teacher H_t counts sum | 8,383,120 |
| quant H_q counts sum | 8,383,120 |
| valid tokens | 1,047,890 |
| L25 budget B | 296,847,640 |
| v118 spine bytes | 36,732,312 |
| max units | 284 |


## Step 1 — full 40-layer WELQ-Qwen4-35B-16GB v123 sequential build (cal_long_qwen4)

Locked policy **`A2_OptMix_20_25_30`**; `cal_long_qwen4` zero-leakage manifest `8a43b3edbbad552f…`; 40/40 layers built sequentially with reload-forward hidden SQNR vs teacher `X_t` on the same batches; atomic per-layer save and crash-resumable progress. Mean/max RMS columns include spine + expert tensors; `bit_error == 0.0` everywhere.

### Step 1 — per-layer build table (40/40, locked policy)

| L | type | Mia budget B | stored B | slack B | spine B | experts B | n20/25/30 | units | hidden SQNR dB | mean RMS % | max RMS % | carry after B | wall s | expert core s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 29.0049 | 19.6737 | 29.3000 | 66,432 | 362.9 | 180.9 |
| 1 | GDN | 338,839,832 | 338,839,216 | 616 | 78,790,320 | 260,048,896 | 51/126/79 | 284 | 28.1364 | 19.7695 | 29.6100 | 67,048 | 420.4 | 182.6 |
| 2 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 26.7894 | 19.7747 | 29.7400 | 133,480 | 373.4 | 181.1 |
| 3 | QSA | 293,640,992 | 293,635,868 | 5,124 | 34,570,012 | 259,065,856 | 51/131/74 | 279 | 25.5196 | 19.7844 | 29.6100 | 138,604 | 368.6 | 183.1 |
| 4 | GDN | 296,847,640 | 296,977,816 | -130,176 | 36,732,312 | 260,245,504 | 51/125/80 | 285 | 24.2629 | 19.7134 | 29.5900 | 8,428 | 371.8 | 181.3 |
| 5 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 23.6811 | 19.7575 | 29.6300 | 74,860 | 367.4 | 182.2 |
| 6 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 23.4388 | 19.7353 | 29.6000 | 141,292 | 374.4 | 182.3 |
| 7 | QSA | 293,640,992 | 293,635,868 | 5,124 | 34,570,012 | 259,065,856 | 51/131/74 | 279 | 23.1516 | 19.7651 | 29.3700 | 146,416 | 368.5 | 182.8 |
| 8 | GDN | 296,847,640 | 296,977,816 | -130,176 | 36,732,312 | 260,245,504 | 51/125/80 | 285 | 22.6970 | 19.7048 | 29.3500 | 16,240 | 378.1 | 182.2 |
| 9 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 21.9240 | 19.7293 | 29.4500 | 82,672 | 373.7 | 181.1 |
| 10 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 21.4958 | 19.7070 | 29.3600 | 149,104 | 371.6 | 181.1 |
| 11 | QSA | 293,640,992 | 293,635,868 | 5,124 | 34,570,012 | 259,065,856 | 51/131/74 | 279 | 20.0694 | 19.7375 | 29.3200 | 154,228 | 372.0 | 184.2 |
| 12 | GDN | 296,847,640 | 296,977,816 | -130,176 | 36,732,312 | 260,245,504 | 51/125/80 | 285 | 18.4469 | 19.6697 | 29.3700 | 24,052 | 369.5 | 180.8 |
| 13 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 16.5858 | 19.6969 | 29.3600 | 90,484 | 378.3 | 181.5 |
| 14 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 18.7170 | 19.7710 | 29.3400 | 156,916 | 381.1 | 184.4 |
| 15 | QSA | 293,640,992 | 293,635,868 | 5,124 | 34,570,012 | 259,065,856 | 51/131/74 | 279 | 17.8031 | 19.7445 | 29.3000 | 162,040 | 376.6 | 184.7 |
| 16 | GDN | 296,847,640 | 296,977,816 | -130,176 | 36,732,312 | 260,245,504 | 51/125/80 | 285 | 16.4972 | 19.6253 | 29.2300 | 31,864 | 384.5 | 181.8 |
| 17 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 13.7023 | 19.7033 | 29.2700 | 98,296 | 379.5 | 183.8 |
| 18 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 13.4135 | 19.6923 | 29.1600 | 164,728 | 375.7 | 181.6 |
| 19 | QSA | 293,640,992 | 293,635,868 | 5,124 | 34,570,012 | 259,065,856 | 51/131/74 | 279 | 12.8754 | 19.7576 | 29.2200 | 169,852 | 377.1 | 184.6 |
| 20 | GDN | 296,847,640 | 296,977,816 | -130,176 | 36,732,312 | 260,245,504 | 51/125/80 | 285 | 12.2797 | 19.6787 | 29.2100 | 39,676 | 381.8 | 182.1 |
| 21 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 10.8468 | 19.6934 | 29.3100 | 106,108 | 378.1 | 182.6 |
| 22 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 9.6977 | 19.7561 | 29.4000 | 172,540 | 374.9 | 182.2 |
| 23 | QSA | 293,640,992 | 293,635,868 | 5,124 | 34,570,012 | 259,065,856 | 51/131/74 | 279 | 8.5972 | 19.7792 | 29.2200 | 177,664 | 375.3 | 184.0 |
| 24 | GDN | 296,847,640 | 296,977,816 | -130,176 | 36,732,312 | 260,245,504 | 51/125/80 | 285 | 8.6037 | 19.7642 | 29.4100 | 47,488 | 373.4 | 181.5 |
| 25 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 9.4870 | 19.7065 | 29.3200 | 113,920 | 376.3 | 182.4 |
| 26 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 8.9022 | 19.7142 | 29.3300 | 180,352 | 372.5 | 181.2 |
| 27 | QSA | 293,640,992 | 293,635,868 | 5,124 | 34,570,012 | 259,065,856 | 51/131/74 | 279 | 8.8642 | 19.7251 | 29.2300 | 185,476 | 375.6 | 187.3 |
| 28 | GDN | 296,847,640 | 296,977,816 | -130,176 | 36,732,312 | 260,245,504 | 51/125/80 | 285 | 8.9516 | 19.6253 | 29.2200 | 55,300 | 372.2 | 181.3 |
| 29 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 9.6711 | 19.6154 | 29.1400 | 121,732 | 375.1 | 183.2 |
| 30 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 9.6408 | 19.6192 | 29.1100 | 188,164 | 375.3 | 182.0 |
| 31 | QSA | 293,640,992 | 293,635,868 | 5,124 | 34,570,012 | 259,065,856 | 51/131/74 | 279 | 9.4240 | 19.6859 | 29.1700 | 193,288 | 373.7 | 184.3 |
| 32 | GDN | 296,847,640 | 296,977,816 | -130,176 | 36,732,312 | 260,245,504 | 51/125/80 | 285 | 9.3496 | 19.5571 | 29.0300 | 63,112 | 375.5 | 183.6 |
| 33 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 10.9761 | 19.5502 | 28.9900 | 129,544 | 375.5 | 182.5 |
| 34 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 10.8144 | 19.5826 | 28.9600 | 195,976 | 379.3 | 182.9 |
| 35 | QSA | 293,640,992 | 293,832,476 | -191,484 | 34,570,012 | 259,262,464 | 51/130/75 | 280 | 10.6904 | 19.6071 | 29.0500 | 4,492 | 370.6 | 184.0 |
| 36 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 10.3044 | 19.4693 | 28.9500 | 70,924 | 377.4 | 183.1 |
| 37 | GDN | 296,847,640 | 296,781,208 | 66,432 | 36,732,312 | 260,048,896 | 51/126/79 | 284 | 10.3618 | 19.5231 | 28.8200 | 137,356 | 375.2 | 181.6 |
| 38 | GDN | 296,847,640 | 296,977,816 | -130,176 | 36,732,312 | 260,245,504 | 51/125/80 | 285 | 10.2878 | 19.5188 | 28.9400 | 7,180 | 377.2 | 180.9 |
| 39 | QSA | 293,640,992 | 293,635,868 | 5,124 | 34,570,012 | 259,065,856 | 51/131/74 | 279 | 8.8678 | 19.5929 | 28.9300 | 12,304 | 375.3 | 184.2 |

### Step 1 — per-layer timing and diagnostics

| L | spine | H_t s | H_q s | spine s | expert s | save s | reload load s | reload fwd s | hidden RMS % | gdiag | H_q/H_t rel RMS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | P2B16 | 55.5 | 33.7 | 37.0 | 233.6 | 0.1 | 0.04 | 22.8 | 3.5461 | 4.919324e+02 | 0.000207 |
| 1 | P2B16 | 89.7 | 43.5 | 36.8 | 247.3 | 0.1 | 0.04 | 30.1 | 3.9190 | 3.134186e+02 | 0.042438 |
| 2 | P2B16 | 59.0 | 37.3 | 36.8 | 238.0 | 0.1 | 0.03 | 23.1 | 4.5765 | 4.510302e+02 | 0.039466 |
| 3 | P2B16 | 58.1 | 36.6 | 30.8 | 240.4 | 0.1 | 0.03 | 21.9 | 5.2969 | 5.712637e+02 | 0.055712 |
| 4 | P2B16 | 56.8 | 36.5 | 36.7 | 238.6 | 0.1 | 0.03 | 22.8 | 6.1215 | 7.331191e+02 | 0.033598 |
| 5 | P2B16 | 56.6 | 36.5 | 36.8 | 235.0 | 0.1 | 0.03 | 22.8 | 6.5456 | 7.816464e+02 | 0.034075 |
| 6 | P2B16 | 57.7 | 36.7 | 36.8 | 238.8 | 0.1 | 0.03 | 22.7 | 6.7307 | 1.637848e+03 | 0.028450 |
| 7 | P2B16 | 60.0 | 39.0 | 30.8 | 234.6 | 0.1 | 0.03 | 22.1 | 6.9569 | 1.558448e+03 | 0.028375 |
| 8 | P2B16 | 59.4 | 37.1 | 36.8 | 242.0 | 0.1 | 0.03 | 23.7 | 7.3308 | 6.755263e+02 | 0.036075 |
| 9 | P2B16 | 60.5 | 37.0 | 36.8 | 236.4 | 0.1 | 0.03 | 22.9 | 8.0131 | 6.648766e+02 | 0.040863 |
| 10 | P2B16 | 58.3 | 37.1 | 36.8 | 236.4 | 0.1 | 0.03 | 22.5 | 8.4180 | 6.767313e+02 | 0.050488 |
| 11 | P2B16 | 58.2 | 36.8 | 30.9 | 241.5 | 0.1 | 0.03 | 22.6 | 9.9204 | 4.949284e+02 | 0.045939 |
| 12 | P2B16 | 59.8 | 38.0 | 36.7 | 232.2 | 0.1 | 0.03 | 22.4 | 11.9580 | 7.154430e+02 | 0.045304 |
| 13 | P2B16 | 60.7 | 38.5 | 36.7 | 238.4 | 0.1 | 0.03 | 22.7 | 14.8152 | 8.426569e+02 | 0.050317 |
| 14 | P2B16 | 58.8 | 37.9 | 36.8 | 244.0 | 0.1 | 0.03 | 23.1 | 11.5917 | 1.114307e+03 | 0.034661 |
| 15 | P2B16 | 59.8 | 37.6 | 30.8 | 244.9 | 0.1 | 0.03 | 21.9 | 12.8779 | 7.531000e+02 | 0.043996 |
| 16 | P2B16 | 60.3 | 37.9 | 36.7 | 245.4 | 0.1 | 0.03 | 23.2 | 14.9672 | 8.065295e+02 | 0.059711 |
| 17 | P2B16 | 58.9 | 37.5 | 36.8 | 242.2 | 0.1 | 0.04 | 22.6 | 20.6483 | 3.056360e+03 | 0.073813 |
| 18 | P2B16 | 59.2 | 38.0 | 36.7 | 237.4 | 0.1 | 0.03 | 22.8 | 21.3463 | 9.886923e+02 | 0.046213 |
| 19 | P2B16 | 58.6 | 37.4 | 30.8 | 246.6 | 0.1 | 0.03 | 22.7 | 22.7106 | 1.552638e+03 | 0.057656 |
| 20 | P2B16 | 61.1 | 37.2 | 36.7 | 242.3 | 0.1 | 0.03 | 22.9 | 24.3229 | 1.973720e+03 | 0.072717 |
| 21 | P2B16 | 58.8 | 36.9 | 36.8 | 241.8 | 0.1 | 0.03 | 22.6 | 28.6852 | 2.153761e+03 | 0.070455 |
| 22 | P2B16 | 58.5 | 36.8 | 36.7 | 237.5 | 0.1 | 0.03 | 22.4 | 32.7427 | 1.302184e+04 | 0.072109 |
| 23 | P2B16 | 60.0 | 36.9 | 30.9 | 242.6 | 0.1 | 0.03 | 22.6 | 37.1654 | 1.549297e+04 | 0.071051 |
| 24 | P2B16 | 59.8 | 37.1 | 36.8 | 236.4 | 0.1 | 0.03 | 22.2 | 37.1377 | 5.694512e+03 | 0.071002 |
| 25 | P2B16 | 58.3 | 37.0 | 36.8 | 240.3 | 0.1 | 0.03 | 22.4 | 33.5466 | 3.955965e+03 | 0.068686 |
| 26 | P2B16 | 58.9 | 37.6 | 36.8 | 235.3 | 0.1 | 0.03 | 22.1 | 35.8830 | 4.464442e+04 | 0.083760 |
| 27 | P2B16 | 58.8 | 38.1 | 30.9 | 243.8 | 0.1 | 0.03 | 21.9 | 36.0405 | 5.438638e+03 | 0.061254 |
| 28 | P2B16 | 58.9 | 37.7 | 36.8 | 235.1 | 0.1 | 0.03 | 22.5 | 35.6796 | 3.785516e+03 | 0.093379 |
| 29 | P2B16 | 57.2 | 36.2 | 36.8 | 241.0 | 0.1 | 0.03 | 22.8 | 32.8433 | 5.821936e+03 | 0.134603 |
| 30 | P2B16 | 61.1 | 37.0 | 36.8 | 236.4 | 0.1 | 0.03 | 22.4 | 32.9580 | 6.051941e+03 | 0.105307 |
| 31 | P2B16 | 61.2 | 37.7 | 30.9 | 239.3 | 0.1 | 0.03 | 22.0 | 33.7910 | 8.600619e+03 | 0.095375 |
| 32 | P2B16 | 58.1 | 37.1 | 36.8 | 239.6 | 0.1 | 0.03 | 22.4 | 34.0814 | 8.757653e+03 | 0.121361 |
| 33 | P2B16 | 59.4 | 36.7 | 36.7 | 238.6 | 0.1 | 0.03 | 22.4 | 28.2616 | 8.694943e+03 | 0.083289 |
| 34 | P2B16 | 60.0 | 37.0 | 37.0 | 240.4 | 0.1 | 0.03 | 22.9 | 28.7925 | 1.159487e+04 | 0.099732 |
| 35 | P2B16 | 60.0 | 37.4 | 30.8 | 238.0 | 0.1 | 0.03 | 21.7 | 29.2066 | 9.866451e+03 | 0.084285 |
| 36 | P2B16 | 59.4 | 37.2 | 36.8 | 239.0 | 0.1 | 0.03 | 22.3 | 30.5337 | 3.200388e+04 | 0.141839 |
| 37 | P2B16 | 57.7 | 36.9 | 36.8 | 239.9 | 0.1 | 0.03 | 22.1 | 30.3327 | 1.884711e+04 | 0.107667 |
| 38 | P2B16 | 60.4 | 37.6 | 36.8 | 236.5 | 0.1 | 0.03 | 22.6 | 30.5921 | 1.435307e+04 | 0.100724 |
| 39 | P2B16 | 61.0 | 38.2 | 30.9 | 241.8 | 0.1 | 0.03 | 21.9 | 36.0255 | 7.458582e+04 | 0.138161 |

### Step 1 — strict reload integrity, byte ceilings, zero leakage and protected assets

| metric | value |
| --- | --- |
| layers present / expected | 40/40 |
| bit_error max / all zero | 0.0 / True |
| repack equal all / checks | True / 490 |
| tensors checked | 1,129 |
| layer stored bytes | 11,883,819,008 |
| layer budget sum B | 11,883,831,312 |
| final layer slack B | 12,304 |
| GPU text excl. lm_head B | 12,909,342,720 |
| GPU text excl. lm_head GiB | 12.022762 |
| Mia-16GB excl. ceiling B | 12,909,355,024 |
| excl. <= ceiling | True |
| GPU text incl. lm_head B | 13,291,258,880 |
| GPU text incl. lm_head GiB | 12.378449 |
| Mia-16GB incl. ceiling B | 13,291,275,284 |
| incl. <= ceiling | True |
| lm_head bytes / ceiling | 381,916,160 / 381,920,260 |
| Engram file bytes + LUT | 10,560,236,544 + 32 |
| Engram ceiling B | 10,560,240,920 |
| sidecar bytes | 0 |
| n20 / n25 / n30 totals | 2040 / 5080 / 3120 |
| zero leakage | True |
| manifest prompt/row hash disjoint | True / True |
| normalized substring / word8 shingle disjoint | True / True |
| v113 md5 unchanged | 92dadb945c5f714ed405a3332179406d (True) |
| v95 md5 unchanged | d61571d4b6bd044944ffb57624b7d65d (True) |
| v118 snapshot unchanged (files) | True (48) |
| v121 snapshot unchanged (files) | True (48) |


## Step 1 — native `gemv_col256.hip` parity (reloaded v123 L0/L25/L39) and resource audits

### Step 1 — dense spine kernel parity (exact float-packed decode reference)

| kind | tensor / group | MxN | k | L | n_lut | cos | rel_L2 | maxdiff | parity | wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dense | linear_attn.in_proj_qkv.weight | 8192x2048 | 8 | 8 | 1024 | 1.000000119 | 4.70e-07 | 2.62e-06 | PASS | 24.07 |
| dense | linear_attn.in_proj_z.weight | 4096x2048 | 8 | 8 | 1024 | 1.000000000 | 4.71e-07 | 2.03e-06 | PASS | 0.02 |
| dense | linear_attn.out_proj.weight | 2048x4096 | 8 | 8 | 1024 | 0.999999881 | 6.06e-07 | 3.81e-06 | PASS | 0.02 |
| dense | mlp.shared_expert.down_proj.weight | 2048x512 | 8 | 8 | 1024 | 1.000000000 | 2.64e-07 | 4.77e-07 | PASS | 0.00 |
| dense | mlp.shared_expert.gate_proj.weight | 512x2048 | 8 | 8 | 1024 | 0.999999881 | 4.58e-07 | 1.13e-06 | PASS | 0.00 |
| dense | mlp.shared_expert.up_proj.weight | 512x2048 | 8 | 8 | 1024 | 1.000000000 | 4.34e-07 | 1.19e-06 | PASS | 0.00 |
| dense | linear_attn.in_proj_qkv.weight | 8192x2048 | 8 | 8 | 1024 | 1.000000000 | 4.51e-07 | 3.22e-06 | PASS | 0.05 |
| dense | linear_attn.in_proj_z.weight | 4096x2048 | 8 | 8 | 1024 | 0.999999940 | 4.50e-07 | 2.38e-06 | PASS | 0.02 |
| dense | linear_attn.out_proj.weight | 2048x4096 | 8 | 8 | 1024 | 1.000000119 | 6.08e-07 | 3.70e-06 | PASS | 0.02 |
| dense | mlp.shared_expert.down_proj.weight | 2048x512 | 8 | 8 | 1024 | 1.000000000 | 2.69e-07 | 5.96e-07 | PASS | 0.01 |
| dense | mlp.shared_expert.gate_proj.weight | 512x2048 | 8 | 8 | 1024 | 1.000000000 | 4.43e-07 | 1.07e-06 | PASS | 0.00 |
| dense | mlp.shared_expert.up_proj.weight | 512x2048 | 8 | 8 | 1024 | 1.000000000 | 4.55e-07 | 1.45e-06 | PASS | 0.00 |
| dense | mlp.shared_expert.down_proj.weight | 2048x512 | 8 | 8 | 1024 | 1.000000000 | 2.83e-07 | 5.96e-07 | PASS | 0.00 |
| dense | mlp.shared_expert.gate_proj.weight | 512x2048 | 8 | 8 | 1024 | 0.999999940 | 4.85e-07 | 1.61e-06 | PASS | 0.00 |
| dense | mlp.shared_expert.up_proj.weight | 512x2048 | 8 | 8 | 1024 | 1.000000119 | 4.90e-07 | 1.91e-06 | PASS | 0.00 |
| dense | self_attn.k_proj.weight | 512x2048 | 8 | 8 | 1024 | 1.000000000 | 4.53e-07 | 2.09e-06 | PASS | 0.00 |
| dense | self_attn.o_proj.weight | 2048x4096 | 8 | 8 | 1024 | 1.000000119 | 6.23e-07 | 5.36e-06 | PASS | 0.02 |
| dense | self_attn.q_proj.weight | 8192x2048 | 8 | 8 | 1024 | 1.000000000 | 4.74e-07 | 2.38e-06 | PASS | 0.05 |
| dense | self_attn.v_proj.weight | 512x2048 | 8 | 8 | 1024 | 1.000000000 | 4.83e-07 | 3.46e-06 | PASS | 0.01 |

### Step 1 — fused Top-8 MoE kernel parity per layer/rate group

| L | rate bpw | group experts | selected ids (first 4) | k | L | n_lut | cos | rel_L2 | maxdiff | parity | wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2.0 | 51 | 4,6,9,10… | 4 | 10 | 128 | 1.000000000 | 5.33e-07 | 7.00e-07 | PASS | 20.68 |
| 0 | 2.5 | 126 | 1,7,11,12… | 5 | 9 | 1024 | 0.999999940 | 4.31e-07 | 8.34e-07 | PASS | 0.07 |
| 0 | 3.0 | 79 | 0,2,3,5… | 6 | 8 | 1024 | 1.000000119 | 4.51e-07 | 8.34e-07 | PASS | 0.07 |
| 25 | 2.0 | 51 | 3,10,11,12… | 4 | 10 | 128 | 1.000000000 | 5.49e-07 | 3.95e-07 | PASS | 0.05 |
| 25 | 2.5 | 126 | 0,4,5,7… | 5 | 9 | 1024 | 1.000000000 | 5.18e-07 | 4.17e-07 | PASS | 0.06 |
| 25 | 3.0 | 79 | 1,2,6,9… | 6 | 8 | 1024 | 0.999999881 | 5.71e-07 | 5.14e-07 | PASS | 0.06 |
| 39 | 2.0 | 51 | 0,4,7,8… | 4 | 10 | 128 | 1.000000119 | 5.99e-07 | 3.73e-07 | PASS | 0.05 |
| 39 | 2.5 | 131 | 3,5,6,10… | 5 | 9 | 1024 | 1.000000000 | 5.82e-07 | 7.15e-07 | PASS | 0.06 |
| 39 | 3.0 | 74 | 1,2,11,13… | 6 | 8 | 1024 | 1.000000000 | 5.69e-07 | 7.15e-07 | PASS | 0.06 |

### Step 1/2 — `-Rpass-analysis=kernel-resource-usage` audits

| compiled kernel set | logn/arch | compile rc | functions parsed | 0 priv / 0 spills |
| --- | --- | --- | --- | --- |
| gemv_logn7 | 7 | 0 | 109 | YES |
| gemv_logn10 | 10 | 0 | 117 | YES |
| qwen4_decode (exp122 engine) | decode | 0 | 67 | YES |


## Step 2 — full 11-domain, 116,007-token Mia-11 showdown

### Step 2 — overall Mia-11 comparison (BF16 vs Mia-16GB vs v118/v121/v123)

| model | assistant tokens | Overall KL | Top-1 % | quant PPL | delta PPL vs BF16 | wall s | peak VRAM GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 teacher | 116,007 | 0.000000 | 100.000 | 2.1493 | +0.000% | 651.1 | 7.671 |
| Mia EXL3-v2-16GB | 116,007 | 0.058186 | 94.466 | 2.1519 | +0.122% | 206.4 | 12.515 |
| Mia EXL3-v3-16GB | 116,007 | 0.060386 | 94.278 | 2.1407 | -0.403% | 200.0 | 12.515 |
| WELQ-Qwen4-35B-12GB v118 | 116,007 | 0.086271 | 93.180 | 2.1402 | -0.424% | 447.7 | 7.671 |
| WELQ-Qwen4-35B-12GB v121 | 116,007 | 0.084708 | 93.119 | 2.1541 | +0.221% | 446.9 | 7.669 |
| WELQ-Qwen4-35B-16GB v123 | 116,007 | 0.060077 | 94.496 | 2.1549 | +0.260% | 430.1 | 7.669 |

### Step 2 — per-domain KL comparison (11 domains)

| domain | tokens | Mia v2-16GB KL | Mia v3-16GB KL | v118 KL | v121 KL | v123 KL | v123 - v2 KL | v123 - v3 KL | v123 Top-1 % | v123 PPL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tools (Parallel) | 6,891 | 0.095612 | 0.101580 | 0.099682 | 0.104081 | 0.093771 | -0.001841 | -0.007809 | 93.673 | 2.6140 |
| Tools (Single) | 9,266 | 0.078072 | 0.078953 | 0.092520 | 0.091662 | 0.074500 | -0.003572 | -0.004453 | 94.550 | 2.4056 |
| Code Generation | 12,754 | 0.024801 | 0.024373 | 0.042850 | 0.042314 | 0.027991 | +0.003190 | +0.003618 | 95.868 | 1.8301 |
| Mathematics | 11,109 | 0.063693 | 0.071353 | 0.088606 | 0.088298 | 0.073740 | +0.010047 | +0.002387 | 95.517 | 1.7852 |
| Code Editing | 12,349 | 0.025159 | 0.025859 | 0.041938 | 0.042174 | 0.028818 | +0.003659 | +0.002959 | 95.595 | 1.8120 |
| Tools (Multi-Step) | 9,367 | 0.042886 | 0.045876 | 0.050512 | 0.049436 | 0.038216 | -0.004670 | -0.007661 | 97.214 | 1.9596 |
| General Chat | 9,606 | 0.069448 | 0.070008 | 0.103025 | 0.101062 | 0.055504 | -0.013944 | -0.014504 | 93.327 | 2.6224 |
| Tools (No-Call) | 15,673 | 0.041630 | 0.040536 | 0.059213 | 0.059782 | 0.035609 | -0.006021 | -0.004927 | 94.723 | 1.9611 |
| Multi-Turn Chat | 15,927 | 0.049364 | 0.053267 | 0.085840 | 0.082210 | 0.040503 | -0.008861 | -0.012764 | 93.690 | 2.6272 |
| Agentic Coding | 10,422 | 0.129164 | 0.132655 | 0.228580 | 0.218399 | 0.180143 | +0.050979 | +0.047488 | 90.961 | 2.1836 |
| Short Chat | 2,643 | 0.067915 | 0.069008 | 0.103981 | 0.099303 | 0.048832 | -0.019083 | -0.020176 | 92.471 | 3.3319 |

### Step 2 — v123 win counts and deltas

| comparison | v123 KL wins / 11 | v123 overall KL delta | v123 overall Top-1 delta pp | v123 PPL |
| --- | --- | --- | --- | --- |
| v123 vs Mia v2-16GB | 7 | +0.001891 | +0.030 | 2.1549 vs 2.1519 |
| v123 vs Mia v3-16GB | 7 | -0.000309 | +0.218 | 2.1549 vs 2.1407 |
| v123 vs v121 | 11 | -0.024631 | +1.378 | 2.1549 vs 2.1541 |


## Step 2 — direct v123 plug-in into exp122 native engine (`qwen4_engine.py`)

### Step 2 — exact-FP32-decoded v123 reference parity (64+64 tokens)

| prompt | prompt text | greedy match | step0 logit cos | rel_L2 | max\|diff\| | worst-pos cos | worst-pos rel_L2 | gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Question: Who wrote the play Romeo and Juliet, and i… | 64/64 | 1.000001311 | 2.60e-06 | 4.80e-05 | 0.999999523 | 6.01e-06 | PASS |
| 1 | Write a Python function named add that takes two int… | 64/64 | 1.000007391 | 1.63e-06 | 2.30e-05 | 0.999999344 | 3.73e-06 | PASS |

**Samples:** prompt 0: ` Romeo and Juliet was written by William Shakespeare, who was born in Stratford-upon-Avon, England.  Question: What is the name of the play that begins with the line "Two households, both alike in dignity"? Answer: The play is Romeo and Juliet.  Question: What is the name of`  |  prompt 1: `def add(a, b):     return a + b ``` This function takes two integers as input and returns their sum. It uses the addition operator (+) to add the two integers together and returns the result. The function is named "add" and takes two parameters, "a" and "b",`

### Step 2 — heated single-capture HIP-Graph benchmark (128 generated tokens after warmup)

| ctx | graph wall tok/s | graph GPU tok/s | GPU ms/tok | eager wall tok/s | graph-eager max\|diff\| | rel | peak alloc GiB | peak reserved GiB | load s | prefill s | QSA ms | GDN ms | lm_head ms | MoE ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 101.75 | 102.49 | 9.757 | 97.31 | 0.0e+00 | 0.0e+00 | 12.899 | 12.924 | 12.73 | 1.26 | 0.298 | 0.457 | 0.634 | 1.866 |
| 2048 | 97.80 | 98.35 | 10.168 | 92.98 | 0.0e+00 | 0.0e+00 | 12.899 | 12.926 | 12.73 | 20.31 | 0.751 | 0.458 | 0.636 | 1.882 |
| 8192 | 97.37 | 97.90 | 10.214 | 92.69 | 0.0e+00 | 0.0e+00 | 12.899 | 12.926 | 12.73 | 83.10 | 0.782 | 0.457 | 0.635 | 1.874 |

### Step 2 — engine gates, VRAM, and static audit

| metric | value |
| --- | --- |
| graph vs eager max\|diff\| all ctx | 0.0e+00 |
| graph same object / capture calls | True / 1 |
| dynamic pos & kv_len OK | True |
| peak VRAM alloc (GiB) | 12.899 |
| peak VRAM reserved (GiB) | 12.926 |
| Mia-16GB live best tok/s ctx128 | 91.129 |
| v123 graph wall tok/s ctx128 | 101.75 |
| Mia-16GB live best tok/s ctx2048 | 88.410 |
| v123 graph wall tok/s ctx2048 | 97.80 |
| v123 graph wall tok/s ctx8192 | 97.37 |
| engine audit passed | True |
| ext bound methods / forward accessor calls | 42 / 43 |
| single launch / replay per token | True / True |


## Honest caveats and artifacts

- `v123` uses the exact FP32-decoded reference for engine parity; the literal BF16-decoded `qwen4_stream` reference caveat from exp122 remains (documented there, not re-measured here).
- `make_tables123.py` asserts all cross-file identities above; no post-hoc scalar/alpha sidecar exists (sidecar_bytes=0).
- 17 BF16 teacher logprob files in `/home/corba/exp118_work/tcache_qwen4_full` were repaired by exact recomputation from the cached BF16 teacher (verified against 53 existing files); the 16 large repaired files for this evaluation are stored outside the constrained root FS with symlinks at the canonical cache paths.

Artifacts: `exp_opt123/scripts/{step0_mia_meta123.py,eval_mia123.py,bench_mia_live123.py,repair_tcache123.py,stream123.py,step0_preflight123.py,step0_preflight_gate123.py,build_layers123.py,finalize_ckpt123.py,kernel_parity123.py,audit_kernels123.py,parity_engine_v123.py,bench_engine123.py,collect_refs123.py,make_tables123.py}`; checkpoint `exp_opt123/work/welq_qwen4_35b_16gb_v123/` (ignored by git); raw JSONL in `exp_opt123/results/`.
