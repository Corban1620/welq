# exp151 — Phase 16C: Nemotron-Cascade-3-30B-A3B `2.0 / 2.25 / 2.5 bpw` ultra zero-pickle tiers

Add-only builds from one shared BF16 pull (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) with zero-leakage on-policy `cal_sc_cascade3` (516,096 tokens, 87.3% on-policy), true-MSE global Lagrangian allocation under exact Honkware SC-2.0/2.5-H4 tensor-storage ceilings, spine-smart INT8 LDLQ+BCD Mamba/attention + Col128 4.0 shared, smooth native Col128 expert rates `{1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.5}`, P4aB16, H-weighted Col128-3.0 + 1-bit residual INT4 head, propagated Stage3 block-scale tuning and extended-cal `final_norm` NLL polish.

## Verdict

- **Quality gates:** HONEST FAIL (2.5 beats SC-2.5-H4: False; 2.0 beats SC-2.0-H4: False; ladder: True).
- **Engine/speed gates:** HONEST FAIL.
- **Integrity/audit gates:** PASS; overall verdict: HONEST MISS(ES).

## Gate summary

| Gate | Verdict | Evidence |
|---|---|---|
| Header/calibration zero-leakage (`cal_sc_cascade3`, 516,096 tok, 87.3%) | **PASS** | on-policy 450,560; anchors 65,536; overlaps 0 vs eval + WT2 |
| Exact ceilings: WELQ2.0 <= SC2.0, WELQ2.25 <= midpoint, WELQ2.5 <= SC2.5 | **PASS** | 2.0: 8,923,007,800 <= 8,923,713,236 / 2.25: 9,919,879,480 <= 9,919,961,300 / 2.5: 10,916,150,300 <= 10,916,209,364 |
| Integrity 52/52, 5,888 experts bit_error 0, 100% repack, zero sidecars/pickle | **PASS** | 2.0: 52L 5888 exp, 5934 repacks / 2.25: 52L 5888 exp, 5934 repacks / 2.5: 52L 5888 exp, 5927 repacks |
| Stage3 propagated block scales + extended-cal final_norm NLL polish | **PASS** | 2.0: scale 20/52 layers, tail acc / 2.25: scale 13/52 layers, tail acc / 2.5: scale 10/52 layers, tail acc |
| Quality: WELQ 2.5 beats Honkware SC-2.5-H4 (all 5 metrics + >=8/11 domains) | **FAIL** | KL 0.068308 vs 0.044402; win 0/11; WT2 PPL 9.622 vs 9.258 |
| Quality: WELQ 2.0 beats Honkware SC-2.0-H4 (all 5 metrics + >=8/11 domains) | **FAIL** | KL 0.092257 vs 0.091834; win 4/11; WT2 PPL 10.272 vs 10.173 |
| Strict Mean-KL ladder exp141 3.0 < 2.5 < 2.25 < 2.0 | **PASS** | 0.022452 < 0.068308 < 0.079048 < 0.092257 |
| Engine 128/128 exact-FP32 greedy + graph-vs-eager 0 + 32/32 prefill (all tiers) | **PASS** | 2.0: 128/128 mincos 0.999999 / 2.25: 128/128 mincos 0.999999 / 2.5: 128/128 mincos 0.999999 |
| K=0 min >=122 tok/s (2.0/2.25), >=118 (2.5) | **PASS** | 2.0: 130.05/128.67/124.80 / 2.25: 127.82/126.37/122.80 / 2.5: 126.09/124.82/121.47 |
| BF16 prefill >=2,100 / >=3,000 tok/s @2K/8K | **PASS** | 2.0: 2466.78/3180.98 / 2.25: 2416.55/3180.25 / 2.5: 2335.51/3137.02 |
| 128K INT4 NIAH 3/3 <=13.5 GiB (all tiers) | **FAIL** | 2.0: 3/3 10.671 GiB / 2.25: 0/3 11.602 GiB / 2.5: 2/3 12.532 GiB |
| Live SSE 200 OK + warmed TTFT <=260 ms (all tiers) | **PASS** | 2.0: 236.6 ms / 2.25: 241.3 ms / 2.5: 235.6 ms |
| Frozen exp141 3.0 K=0 regression <=1% | **PASS** | worst -8.737% |
| HIP audit 0 private / 0 VGPR spills / 0 SGPR spills all compiled functions | **PASS** | 137 functions across 2 exp151 kernels |
| pytest 100% pass | **PASS** | 129 passed / 0 failed / 0 skipped |
| Source purity + cleanup final free disk >=375 GiB | **PASS** | forbidden=0; free=389.54 GiB |
| Protected assets unchanged | **PASS** | 19/19 tags unchanged |

## Locked ceilings, calibration and head

| Item | Value |
|---|---|
| 2.0 bpw exact tensor ceiling | text_layers 8,042,636,496; lm_head 176,428,292; embed 704,643,072; fnorm 5,376; total **8,923,713,236** B (index metadata 8,925,135,188) |
| 2.25 bpw exact tensor ceiling | text_layers 9,038,884,560; lm_head 176,428,292; embed 704,643,072; fnorm 5,376; total **9,919,961,300** B (index metadata 9,921,383,252) |
| 2.5 bpw exact tensor ceiling | text_layers 10,035,132,624; lm_head 176,428,292; embed 704,643,072; fnorm 5,376; total **10,916,209,364** B (index metadata 10,917,631,316) |
| `cal_sc_cascade3` | 516,096 tokens = 4 x 63 x 2048; on-policy 450,560 (87.3%), anchors 65,536; 64-char/alnum/SHA overlap **0** vs 55-conv eval + WT2 |
| WT2 slice | 10 x 2048 = 20,480 tokens; BF16 teacher cache 20,470 rows, sha `de1810cda17f54da...` |
| H-weighted residual INT4 head | Col128 3.0 base 132,388,100 B + 1-bit residual 44,040,192 B = **176,428,292 B** exact H4 lm_head bucket; top-2672 cols, H-weighted scales; base MSE reduction 43.77% |
| Sensitivity/Hessian sample | 32 windows x 2048 = 65,536 tokens; true-MSE energy per matrix/expert; H_head trace 1.6e+09 |

## Allocation, bytes and integrity

| Tier | Spine INT8 / Col128-4.0 | Expert rate counts | Expert avg bpw | Stored text layers (B) | Text ceiling (B) | Slack (B) | Total tensor (B) | Repack checks |
|---|---|---|---|---|---|---|---|---|
| 2.0 | 71 / 45 | 1.5:3993, 1.75:247, 2:509, 2.25:418, 2.5:131, 2.75:455, 3:93, 3.5:42 | 1.7638 | 8,041,931,060 | 8,042,636,496 | 705,436 | 8,923,007,800 <= 8,923,713,236 | 5934 |
| 2.25 | 71 / 45 | 1.5:3028, 1.75:308, 2:616, 2.25:360, 2.5:120, 2.75:569, 3:324, 3.5:563 | 2.0262 | 9,038,802,740 | 9,038,884,560 | 81,820 | 9,919,879,480 <= 9,919,961,300 | 5934 |
| 2.5 | 78 / 38 | 1.5:2300, 1.75:257, 2:549, 2.25:471, 2.5:129, 2.75:588, 3:311, 3.5:1283 | 2.2793 | 10,035,073,560 | 10,035,132,624 | 59,064 | 10,916,150,300 <= 10,916,209,364 | 5927 |

## Stage3 tuning

| Tier | Scale-accepted layers | Mean/Max layer MSE reduction % | Tail NLL base -> best val KL | Tail accepted |
|---|---|---|---|---|
| 2.0 | 20/52 (changed 80687 blocks) | 2.590 / 24.642 | 0.197852 -> 0.197459 (0.199%) | True |
| 2.25 | 13/52 (changed 80667 blocks) | 2.179 / 24.642 | 0.176779 -> 0.176142 (0.360%) | True |
| 2.5 | 10/52 (changed 71123 blocks) | 1.841 / 24.642 | 0.161900 -> 0.161588 (0.193%) | True |

## Frozen 11-domain assistant-token showdown (exp139 55 conv / 34,089 assistant tokens)

| Model | Mean KL | Median KL | Top-1 % | Quant PPL | ΔPPL vs BF16 % | Domain KL wins vs tier Honkware |
|---|---|---|---|---|---|---|
| Frozen exp141 3.0bpw | 0.022452 | 0.002026 | 95.421 | 2.1429 | -0.750 | — |
| Honkware SC-2.5bpw-H4 | 0.044402 | 0.004349 | 93.596 | 2.1721 | +0.605 | — |
| **WELQ 2.5bpw ultra** | 0.068308 | 0.007802 | 91.942 | 2.1884 | +1.359 | 0/11 |
| WELQ 2.25bpw ultra | 0.079048 | 0.009038 | 91.399 | 2.1967 | +1.742 | — |
| Honkware SC-2.0bpw-H4 | 0.091834 | 0.009541 | 90.947 | 2.2270 | +3.145 | — |
| **WELQ 2.0bpw ultra** | 0.092257 | 0.011006 | 90.733 | 2.1966 | +1.741 | 4/11 |

- Mean-KL ladder: 3.0 0.022452 < 2.5 0.068308 < 2.25 0.079048 < 2.0 0.092257 — **PASS**.
- WELQ2.25 domain wins vs frozen141: 0/11; vs SC-2.5: 0/11; vs SC-2.0: 8/11.

## Clean WikiText-2 BF16 teacher slice (10 x 2048)

| Model | Quant PPL | ΔPPL vs BF16 % | Mean KL | Top-1 % |
|---|---|---|---|---|
| BF16 teacher | 8.5676 | +0.000 | 0.000000 | 100.000 |
| Frozen exp141 3.0bpw | 9.0650 | +5.805 | 0.122255 | 84.690 |
| Honkware SC-2.5bpw-H4 | 9.2575 | +8.052 | 0.169941 | 81.578 |
| **WELQ 2.5bpw ultra** | 9.6216 | +12.301 | 0.261933 | 77.719 |
| WELQ 2.25bpw ultra | 9.9755 | +16.432 | 0.302474 | 76.302 |
| Honkware SC-2.0bpw-H4 | 10.1729 | +18.736 | 0.297326 | 76.390 |
| **WELQ 2.0bpw ultra** | 10.2717 | +19.889 | 0.338198 | 75.042 |

## Native engine parity, speed, 128K NIAH and server gates

| Tier | Parity greedy | Min logit cos | Graph-eager max|d| | Prefill 32/32 | K=0 tok/s @128/2K/8K | Prefill 2K/8K tok/s | 128K NIAH | Peak GiB | Warm SSE TTFT ms |
|---|---|---|---|---|---|---|---|---|---|
| 2.0 | 128/128 | 0.999999 | 0.0 | 32/32 | 130.05/128.67/124.80 | 2466.78/3180.98 | 3/3 | 10.671 | 236.6 |
| 2.25 | 128/128 | 0.999999 | 0.0 | 32/32 | 127.82/126.37/122.80 | 2416.55/3180.25 | 0/3 | 11.602 | 241.3 |
| 2.5 | 128/128 | 0.999999 | 0.0 | 32/32 | 126.09/124.82/121.47 | 2335.51/3137.02 | 2/3 | 12.532 | 235.6 |

## Audits, regression and cleanup

| Check | Result |
|---|---|
| Frozen exp141 3.0 regression | worst -8.737% (<=1%: True) |
| HIP audit | 137 compiled functions in exp151 kernels: 0 private, 0 VGPR/SGPR spills (True) |
| pytest | 129 passed, 0 failed, 0 skipped (34.2s) |
| Source purity | 104 files, forbidden imports/sys.path 0, expandable_segments 0 |
| Protected assets | 19/19 unchanged |
| Cleanup | deleted 204,232,731,079 B; free 276.70 -> **389.54 GiB** (>=375: True); exp139 teacher cache retained |

## Honest notes

- lm_head is Col128 3.0 + H-weighted 1-bit residual = exact 176,428,292 B (Honkware H4 bucket), effective 3.9940 bpw; residual reduced base MSE by 43.77%.
- Spine-smart rule keeps all 70 Mamba-2/attention spine matrices at INT8 LDLQ+BCD; lower-sensitivity shared matrices use Col128 4.0 (2.0 tier: 71 INT8 / 45 Col128).
- Native 1.5/1.75 support was added in the exp151 Col128 HIP encoder/engine (`viterbi_col256_151.hip`, `nemotron_decode151.hip`); old frozen kernel files are untouched.
- WT2 PPL uses the exported BF16 teacher QT slice (10 windows) and the same packed/BF16/exllamav3 evaluators; no WT2 data entered calibration, allocation, head or Stage3.

## Reproduce

```bash
source exp_opt/exp_opt1/configs/baseline.env
exp_opt/exp_opt1/.venv/bin/python exp_opt/exp_opt151/scripts/step0_prep_cal151.py
exp_opt/exp_opt1/.venv/bin/python exp_opt/exp_opt151/scripts/step1_sens151.py
exp_opt/exp_opt1/.venv/bin/python exp_opt/exp_opt151/scripts/step1_alloc151.py
exp_opt/exp_opt1/.venv/bin/python exp_opt/exp_opt151/scripts/step1_head151.py
bash exp_opt/exp_opt151/scripts/chain_tier151.sh 2.0 2.25 2.5
```

