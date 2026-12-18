# exp_opt121 — Phase 4H: L20–L29 cal_long V2-Col256 requantization (v121) — quality-only checkpoint

**Status (honest):** Step 0 J_proxy selection winner **R1** (n_prior=2048, alloc=v118_rates, J_proxy 0.096932 vs v118 0.097183, Agentic 0.221612 vs v118 0.225530). Step 1 v121 integrity/byte/kernel gates **PASS** (40/40 bit_error 0.0, zero sidecars, GPU text excl. lm_head 10,896,076,800 B <= 10,896,089,104 B). Step 2 full Mia-11: v121 KL **0.084708** / Top-1 **93.119%** / PPL **2.1541** vs v118 0.086271 and Mia 0.088267; quality gate **FAIL** (honest): v121 strictly beats both v118 and Mia on Overall KL (0.084708 < 0.086271 < 0.088267; 10/11 domain KL wins, reduction vs Mia +4.03%) and cuts Agentic Coding KL 0.218399 vs v118 0.228580, but misses the numeric targets: Overall KL <=0.0847 by +0.000008 and Overall Top-1 >=93.2% by -0.081 pp; PPL 2.1541 vs v118 2.1402 / Mia 2.1266.

All Markdown tables below are generated exclusively by `exp_opt121/scripts/make_tables121.py` from `exp_opt121/results/*.jsonl` with hard assertions: exact cell parity, Step 0 benchmark `bit_error == 0.0`, Step 1 40/40 `bit_error == 0.0`, repack exactness, exact byte ceilings `<= Mia 12GB`, zero sidecars, zero leakage vs `welq/eval/MANIFEST.json`, protected MD5/snapshot unchanged, kernel parity and zero spills, and exact 160-conversation/116,007-token 11-domain parity. `qwen4_engine.py` was not modified.

## Step 0 — L25 top-32 diagnostics and J_proxy refinement selection

### Step 0.1 — L25 top-32 Agentic-routed experts: v118 / R1 / R2 / Mia weight RMS% and H-weighted output norm ratio

| candidate | n_prior | mean RMS gateup % | mean RMS down % | mean RMS combined % | norm ratio gateup | norm ratio down | norm ratio combined | top-32 n2.0/2.5/3.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v118 | 1024 | 28.534 | 26.580 | 27.557 | 0.99261 | 0.98319 | 0.98790 | 30/2/0 |
| R1 | 2048 | 28.457 | 26.598 | 27.527 | 0.99515 | 0.98365 | 0.98940 | 30/2/0 |
| R2 | 4096 | 28.058 | 26.365 | 27.211 | 0.99471 | 0.98394 | 0.98932 | 29/3/0 |
| Mia | — | 30.463 | 28.358 | 29.410 | 0.98868 | 0.96807 | 0.97837 | — |

### Step 0.2 — L25 refinement J_proxy selection (R1 / R1b / R1c)

| candidate | n_prior | allocation | Agentic KL | ΔAgentic vs v118 | Smoke KL | ΔSmoke vs v118 | J_proxy (0.91S+0.09A) | ΔJ vs v118 | L25 n2.0/2.5/3.0 | bit_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v118 control | — | reference | 0.225530 | 0.000000 | 0.084489 | 0.000000 | 0.097183 | 0.000000 | — | — |
| R1 (winner) | 2048 | v118_rates | 0.221612 | -0.003919 | 0.084601 | +0.000111 | 0.096932 | -0.000251 | 229/26/1 | 0.0 |
| R1b | 1024 | score_alloc | 0.226613 | +0.001082 | 0.084045 | -0.000444 | 0.096876 | -0.000307 | 229/26/1 | 0.0 |
| R1c | 1024 | v118_rates | 0.226453 | +0.000923 | 0.085208 | +0.000719 | 0.097921 | +0.000738 | 229/26/1 | 0.0 |

Selection rule: lock `R* = argmin_{R1,R1b,R1c} J_proxy` subject to `J_proxy(R*) < J_proxy(v118)` `and Agentic_KL(R*) < Agentic_KL(v118)`, with `J_proxy = 0.91*smoke_KL + 0.09*Agentic_KL`. Eligible candidates: R1; winner **R1**. R1b has slightly lower J_proxy (0.096876) but is ineligible because its Agentic KL is 0.226613 (+0.001082 vs v118); R1c J_proxy 0.097921 exceeds v118 and its Agentic KL also regresses.

## Step 1 — sequential cal_long V2-Col256 L20–L29 rebuild and integrity

Build total wall 2837.4 s (quant core 1473.2 s). v118 carry slack 1,978,384 B allocated as +2 extra 2.5-bpw experts on the top-5 worst Agentic layers (22, 25, 27, 28, 29): 10 units = 1,966,080 B, final global slack 12,304 B. Checkpoint: `exp_opt121/work/welq_qwen4_35b_12gb_v121/` (40/40 layers; v118 untouched).

### Step 1 — L20–L29 sequential V2-Col256 requantization per-layer bytes, bit-mix, RMS and wall-clock

| layer | type | top-5 bonus | n2.0/2.5/3.0 | expert bytes | stored bytes | extra vs v118 B | mean RMS % | max RMS % | Hq/Ht rel gu/dn | bit_error | expert core s | layer wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | GDN | no | 230/24/2 | 209,717,248 | 246,449,560 | 0 | 27.11 | 29.21 | 0.13188/0.19276 | 0.0 | 147.5 | 289.2 |
| 21 | GDN | no | 232/20/4 | 209,717,248 | 246,449,560 | 0 | 27.11 | 29.36 | 0.12242/0.19217 | 0.0 | 146.0 | 288.7 |
| 22 | GDN | yes (+2) | 230/22/4 | 210,110,464 | 246,842,776 | 393,216 | 27.15 | 29.42 | 0.11783/0.18309 | 0.0 | 146.7 | 286.3 |
| 23 | QSA | no | 235/19/2 | 208,734,208 | 243,304,220 | 0 | 27.30 | 29.25 | 0.11728/0.17455 | 0.0 | 146.3 | 284.3 |
| 24 | GDN | no | 230/24/2 | 209,717,248 | 246,449,560 | 0 | 27.23 | 29.48 | 0.11040/0.15943 | 0.0 | 147.2 | 289.1 |
| 25 | GDN | yes (+2) | 227/28/1 | 210,110,464 | 246,842,776 | 393,216 | 27.04 | 29.31 | 0.10328/0.17673 | 0.0 | 148.9 | 291.6 |
| 26 | GDN | no | 230/24/2 | 209,717,248 | 246,449,560 | 0 | 27.14 | 29.33 | 0.12699/0.19336 | 0.0 | 147.4 | 287.8 |
| 27 | QSA | yes (+2) | 232/23/1 | 209,127,424 | 243,697,436 | 393,216 | 27.15 | 29.22 | 0.09677/0.17166 | 0.0 | 146.6 | 292.5 |
| 28 | GDN | yes (+2) | 228/26/2 | 210,110,464 | 246,842,776 | 393,216 | 26.98 | 29.27 | 0.13026/0.21771 | 0.0 | 146.9 | 299.6 |
| 29 | GDN | yes (+2) | 227/28/1 | 210,110,464 | 246,842,776 | 393,216 | 26.93 | 29.25 | 0.18324/0.26618 | 0.0 | 149.6 | 228.2 |
| SUM | — | 5 layers | — | 2,097,172,480 | 2,460,171,000 | 1,966,080 | — | — | — | 0.0 | 1,473.17 | 2,837.4 |

### Step 1 — strict 40/40 disk-reload integrity, exact bytes and protected assets

| integrity / budget check | measured (from results JSONL) | ceiling / expected | status |
| --- | --- | --- | --- |
| layers present | 40/40 | 40/40 | PASS |
| bit_error_max all tensors | 0.0 | 0.0 | PASS |
| word repack exact checks | 490 / 1129 tensors | all exact | PASS |
| forbidden sidecar bytes | 0 | 0 | PASS |
| GPU text excl. lm_head bytes | 10,896,076,800 (10.148 GiB) | <= 10,896,089,104 | PASS |
| GPU text incl. lm_head bytes | 11,277,992,960 (10.503 GiB) | <= 11,278,009,364 | PASS |
| Engram file + LUT bytes | 10,560,236,576 | <= 10,560,240,920 | PASS |
| lm_head INT6 bytes | 381,916,160 | <= 381,920,260 | PASS |
| L20–L29 v118 stored bytes | 2,458,204,920 | — | — |
| L20–L29 v121 stored bytes | 2,460,171,000 | <= 2,460,183,304 | PASS |
| L20–L29 extra bytes (10 units) | 1,966,080 | <= 1,978,384 | PASS |
| layer stored cumulative / Mia budgets | 9,870,553,088 / 9,870,565,392 | slack 12,304 B | PASS |
| total checkpoint file bytes | 21,839,374,533 (20.340 GiB) | — | — |
| cal_long zero leakage | manifest 8a43b3edbbad…; all 4 flags true | MANIFEST.json | PASS |
| protected v113 MD5 | 92dadb945c5f714ed405a3332179406d | 92dadb945c5f714ed405a3332179406d | PASS |
| protected v95 MD5 | d61571d4b6bd044944ffb57624b7d65d | d61571d4b6bd044944ffb57624b7d65d | PASS |
| protected v118 snapshot | 48 files unchanged | exp119 snapshot | PASS |

### Step 1 — native gemv_col256.hip parity spot-check on reloaded L25 & L29 and zero-spill audit

| layer / target | rate bpw | experts/functions | k/L/n_lut | cos | rel_L2 | maxdiff | parity/zero-spill |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | 2.0 | 227 | 4/10/128 | 0.999999940 | 5.37e-07 | 4.92e-07 | true |
| 25 | 2.5 | 28 | 5/9/1024 | 1.000000119 | 5.33e-07 | 4.17e-07 | true |
| 25 | 3.0 | 1 | 6/8/1024 | 0.999999881 | 5.67e-07 | 1.07e-06 | true |
| 29 | 2.0 | 227 | 4/10/128 | 1.000000119 | 6.12e-07 | 5.96e-07 | true |
| 29 | 2.5 | 28 | 5/9/1024 | 1.000000119 | 4.85e-07 | 5.66e-07 | true |
| 29 | 3.0 | 1 | 6/8/1024 | 1.000000119 | 4.88e-07 | 1.17e-06 | true |
| dense WELQ (L25+L29) | — | 12 | — | 0.999999881 | 6.42e-07 | — | true |
| HIP audit gemv_logn7 | — | 109 | logn7 | — | — | — | true |
| HIP audit gemv_logn10 | — | 117 | logn10 | — | — | — | true |

## Step 2 — full 11-domain Mia-11 head-to-head

v121 full eval wall 446.9 s, peak VRAM 7.669 GiB; cached BF16 teacher and Mia/v118 references reused from exp118 (160 conversations, 116,007 tokens).

### Step 2 — full 11-domain 160-conversation / 116,007-token Mia-11 head-to-head (BF16 vs Mia EXL3-v2-12GB vs v118 vs v121)

| domain | tokens | BF16 PPL | Mia PPL | v118 PPL | v121 PPL | Mia KL | v118 KL | v121 KL | v121−v118 ΔKL | v121 vs Mia ΔKL % (red.) | Mia Top-1 % | v118 Top-1 % | v121 Top-1 % | ΔTop-1 pp vs Mia | v121 KL win |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tools (Parallel) | 6891 | 2.5869 | 2.4192 | 2.3977 | 2.4914 | 0.105772 | 0.099682 | 0.104081 | +0.004399 | +1.60 | 93.063 | 93.121 | 93.281 | +0.218 | yes |
| Tools (Single) | 9266 | 2.3945 | 2.2941 | 2.2726 | 2.3659 | 0.099739 | 0.092520 | 0.091662 | -0.000858 | +8.10 | 93.525 | 93.827 | 93.913 | +0.389 | yes |
| Code Generation | 12754 | 1.8344 | 1.7929 | 1.8256 | 1.8180 | 0.042436 | 0.042850 | 0.042314 | -0.000536 | +0.29 | 94.825 | 95.029 | 94.817 | -0.008 | yes |
| Mathematics | 11109 | 1.7791 | 1.7688 | 1.7689 | 1.7734 | 0.096502 | 0.088606 | 0.088298 | -0.000308 | +8.50 | 94.554 | 95.112 | 94.914 | +0.360 | yes |
| Code Editing | 12349 | 1.8201 | 1.7864 | 1.8057 | 1.7915 | 0.043307 | 0.041938 | 0.042174 | +0.000236 | +2.62 | 94.996 | 94.923 | 94.809 | -0.186 | yes |
| Tools (Multi-Step) | 9367 | 1.9384 | 1.9002 | 1.8497 | 1.9307 | 0.052735 | 0.050512 | 0.049436 | -0.001076 | +6.25 | 96.765 | 97.043 | 96.883 | +0.117 | yes |
| General Chat | 9606 | 2.6141 | 2.5905 | 2.7034 | 2.7001 | 0.106208 | 0.103025 | 0.101062 | -0.001962 | +4.85 | 90.631 | 90.745 | 90.860 | +0.229 | yes |
| Tools (No-Call) | 15673 | 1.9820 | 1.9780 | 1.9842 | 1.9776 | 0.069961 | 0.059213 | 0.059782 | +0.000569 | +14.55 | 92.720 | 93.058 | 92.905 | +0.185 | yes |
| Multi-Turn Chat | 15927 | 2.6565 | 2.6871 | 2.6839 | 2.6759 | 0.092080 | 0.085840 | 0.082210 | -0.003630 | +10.72 | 90.413 | 90.902 | 91.034 | +0.622 | yes |
| Agentic Coding | 10422 | 2.0862 | 2.1479 | 2.2241 | 2.2103 | 0.197408 | 0.228580 | 0.218399 | -0.010181 | -10.63 | 90.750 | 89.733 | 89.551 | -1.199 | no |
| Short Chat | 2643 | 3.3723 | 3.4117 | 3.3812 | 3.3918 | 0.114934 | 0.103981 | 0.099303 | -0.004678 | +13.60 | 88.422 | 89.065 | 89.028 | +0.605 | yes |
| OVERALL | 116007 | 2.1493 | 2.1266 | 2.1402 | 2.1541 | 0.088267 | 0.086271 | 0.084708 | -0.001563 | +4.03 | 93.016 | 93.180 | 93.119 | +0.103 | 10/11 |

### Phase 4H — integrity/bytes and quality gate verdict (honest)

| Phase 4H gate / check | v121 measured | status |
| --- | --- | --- |
| v121 Overall KL < v118 Overall KL | 0.084708 < 0.086271 | PASS |
| v121 Overall KL < Mia EXL3-v2-12GB | 0.084708 < 0.088267 | PASS |
| v121 Overall KL <= 0.0847 target | 0.084708 | FAIL |
| Overall KL reduction vs Mia >= 4% | +4.03% | PASS |
| Overall Top-1 >= 93.2% | 93.119% | FAIL |
| domain KL wins vs Mia >= 9/11 | 10/11 | PASS |
| Agentic Coding KL below v118 | 0.218399 < 0.228580 | PASS |
| 40/40 bit_error 0, zero sidecar, bytes <= Mia 12GB | 40/40 / 0 / excl 10,896,076,800 B | PASS |

## Reproduce

Environment: `source exp_opt/exp_opt1/configs/baseline.env`, `PYTHONPATH="$PWD/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt118/scripts:$PWD/exp_opt119/scripts:$PWD/exp_opt120/scripts:$PWD/exp_opt121/scripts"`, `WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Scripts: `step0_refine121.py`, `proof_ckpt121.py`, `gate121.py`, `make_v121_dir121.py`, `build_layers121.py`, `finalize121.py`, `kernel_parity121.py`, `audit_kernels121.py`, `run_step0_121.sh`, `run_step0_eval121.sh`, `run_step1_121.sh`, `run_step2_121.sh`, `collect_refs121.py`, `make_tables121.py`.

