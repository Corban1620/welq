# exp_opt124 — Phase 5B: quality codec leap pilot (True Circular Tail-Biting vs WAVA_free, multi-state L=10/11/12, fractional MoE rates, 66 B/row Engram VQ, isolated L25 12GB/16GB)

**Status (honest):** Codec upgrades were implemented in `welq/kernels/viterbi_col256.hip` and `welq/kernels/gemv_col256.hip` and benchmarked on full `G_test` (4096², seed 123). All G_test configs pass `bit_error == 0.0`, words-equal repack, and HIP-vs-torch decode `maxdiff == 0.0`; native GEMV dense/MoE parity passes (`cos >= 0.999999`, `rel_L2 <= 1e-5`) for every new TB/L/fractional config; **0 priv / 0 VGPR spills / 0 SGPR spills** across all 51 viterbi + 257 gemv-l10 + 249 gemv-l7 compiled functions. Raw-SQNR codec gate: 2.0 +0.4397 dB, 2.5 +0.4066 dB, 4.0 +0.3684 dB -> **PASS**; byte-accounted net RD gate (ΔSQNR - 6.0206 Δbpw): 2.0 +0.2447, 2.5 +0.2494, 4.0 +0.2341 dB -> **HONEST FAIL** (2.0 passes via TB_circ L12 +0.245; 2.5 misses by 0.0006 dB and 4.0 misses by 0.116 dB).
Engram: **WELQ-Engram-v2 = Had128+V2-Trellis-4bpw L=5 TB_circ fast-scale** at exact 66 B/row: cal SQNR **22.9507 dB** (baseline Had128+NF4 20.4346 dB), CPU `preadv` decode **5.50 µs/row** (<=30), full 160,003,584-row encode 340.0 s (<=600 s; GPU 296.5 s), file **10,560,236,544 B** (<=10,560,240,920), reload byte error 0.0. Direct plug-in onto read-only v123 lowers smoke KL 0.060535 -> 0.058630 (-0.001905) and Agentic KL 0.180635 -> 0.173740 (-0.006895); triggered full Mia-11: KL **0.059296** vs v123 base 0.060077 (delta -0.000781) vs Mia v2-16GB 0.058186.
L25 ablation: **dominance gate HONEST FAIL**. Paired same-harness J_proxy (0.91*smoke+0.09*Agentic KL): 12GB baseline 0.096830, CodecOnly 0.094902, FineMix 0.096348, Mia 0.098137 (both WELQ-v2 candidates beat baseline and Mia on J); 16GB baseline 0.071344, CodecOnly 0.070761, FineMix 0.070810, Mia 0.070673 (both beat baseline but trail Mia). Hidden SQNR beats baseline but **trails Mia at both budgets**: 12GB CodecOnly 8.2052 / FineMix 8.2088 vs baseline 8.2016 / Mia 8.2131 dB; 16GB CodecOnly 9.4898 / FineMix 9.4909 vs baseline 9.4870 / Mia 9.5048 dB. Projected <=270 s/layer (<=3.0 h) gate **FAIL**: FineMix 6.983 h (12GB) / 16.347 h (16GB); CodecOnly 7.865 / 14.327 h. Max RMS <=33.5% gate **HONEST FAIL** (FineMix max 39.7500/39.7600%; CodecOnly 28.4400/28.4400%). FineMix also trails CodecOnly on J_proxy at both budgets; because fixed v121 L25 itself exceeds the isolated 12GB Mia L25 ceiling by 326,784 B, CodecOnly demoted 2 lowest-score half-bpw units at 12GB (16GB needed 0 demotions). No 40-layer build was run; protected v113/v95 MD5s and v118/v121/v123 snapshots are unchanged (see Step3 checks).

All Markdown tables below are generated exclusively by `exp_opt124/scripts/make_tables124.py` from `exp_opt124/results/*.jsonl` with exact cell-parity assertions (see final section).

## Step 1 — G_test (4096² seed 123) codec upgrade: Z0 vs WAVA_free vs TB_circ, higher L, fractional rates, LUT128/1024

### Step 1 — tail-biting/WAVA sweep across 2.0/2.5/3.0/3.5/4.0 bpw (default L, LUT1024; 2.0 L11/12 Kc sweep)

| bpw | L | mode | Kc | LUT | eff bpw | SQNR dB | gap to 6.0206b | ΔSQNR vs Z0 | net RD Δ dB | first16 MSE | Viterbi ms | bit_error | repack equal | decode maxdiff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2.00 | 10 | Z0 | 1 | 1024 | 2.00000 | 11.4694 | 0.5718 | +0.0000 | +0.0000 | 1.16e-01 | 358.45 | 0.0e+00 | True | 0.0e+00 |
| 2.00 | 10 | WAVA_free | 1 | 1024 | 2.03906 | 11.7592 | 0.2820 | +0.2898 | +0.0546 | 5.39e-02 | 360.40 | 0.0e+00 | True | 0.0e+00 |
| 2.00 | 10 | TB_circ | 1 | 1024 | 2.00000 | 11.6049 | 0.4363 | +0.1355 | +0.1355 | 6.91e-02 | 545.74 | 0.0e+00 | True | 0.0e+00 |
| 2.00 | 10 | TB_circ | 8 | 1024 | 2.00000 | 11.6049 | 0.4363 | +0.1355 | +0.1355 | 6.91e-02 | 546.59 | 0.0e+00 | True | 0.0e+00 |
| 2.00 | 10 | TB_circ | 32 | 1024 | 2.00000 | 11.6049 | 0.4363 | +0.1355 | +0.1355 | 6.91e-02 | 547.30 | 0.0e+00 | True | 0.0e+00 |
| 2.50 | 9 | Z0 | 1 | 1024 | 2.50000 | 14.3620 | 0.6895 | +0.0000 | +0.0000 | 6.10e-02 | 644.99 | 0.0e+00 | True | 0.0e+00 |
| 2.50 | 9 | WAVA_free | 1 | 1024 | 2.53516 | 14.6406 | 0.4109 | +0.2786 | +0.0669 | 2.83e-02 | 650.41 | 0.0e+00 | True | 0.0e+00 |
| 2.50 | 9 | TB_circ | 1 | 1024 | 2.50000 | 14.5068 | 0.5447 | +0.1448 | +0.1448 | 3.54e-02 | 978.26 | 0.0e+00 | True | 0.0e+00 |
| 2.50 | 9 | TB_circ | 8 | 1024 | 2.50000 | 14.5068 | 0.5447 | +0.1448 | +0.1448 | 3.54e-02 | 986.15 | 0.0e+00 | True | 0.0e+00 |
| 2.50 | 9 | TB_circ | 32 | 1024 | 2.50000 | 14.5068 | 0.5447 | +0.1448 | +0.1448 | 3.54e-02 | 978.96 | 0.0e+00 | True | 0.0e+00 |
| 3.00 | 8 | Z0 | 1 | 1024 | 3.00000 | 17.2616 | 0.8002 | +0.0000 | +0.0000 | 3.05e-02 | 382.88 | 0.0e+00 | True | 0.0e+00 |
| 3.00 | 8 | WAVA_free | 1 | 1024 | 3.03125 | 17.5148 | 0.5470 | +0.2532 | +0.0651 | 1.47e-02 | 382.66 | 0.0e+00 | True | 0.0e+00 |
| 3.00 | 8 | TB_circ | 1 | 1024 | 3.00000 | 17.3956 | 0.6662 | +0.1340 | +0.1340 | 1.82e-02 | 570.13 | 0.0e+00 | True | 0.0e+00 |
| 3.00 | 8 | TB_circ | 8 | 1024 | 3.00000 | 17.3956 | 0.6662 | +0.1340 | +0.1340 | 1.82e-02 | 567.58 | 0.0e+00 | True | 0.0e+00 |
| 3.00 | 8 | TB_circ | 32 | 1024 | 3.00000 | 17.3956 | 0.6662 | +0.1340 | +0.1340 | 1.82e-02 | 569.27 | 0.0e+00 | True | 0.0e+00 |
| 3.50 | 8 | Z0 | 1 | 1024 | 3.50000 | 20.2527 | 0.8194 | +0.0000 | +0.0000 | 1.58e-02 | 1485.22 | 0.0e+00 | True | 0.0e+00 |
| 3.50 | 8 | WAVA_free | 1 | 1024 | 3.53125 | 20.5222 | 0.5499 | +0.2695 | +0.0814 | 7.38e-03 | 1488.17 | 0.0e+00 | True | 0.0e+00 |
| 3.50 | 8 | TB_circ | 1 | 1024 | 3.50000 | 20.4010 | 0.6711 | +0.1483 | +0.1483 | 9.13e-03 | 2236.87 | 0.0e+00 | True | 0.0e+00 |
| 3.50 | 8 | TB_circ | 8 | 1024 | 3.50000 | 20.4010 | 0.6711 | +0.1483 | +0.1483 | 9.13e-03 | 2243.11 | 0.0e+00 | True | 0.0e+00 |
| 3.50 | 8 | TB_circ | 32 | 1024 | 3.50000 | 20.4010 | 0.6711 | +0.1483 | +0.1483 | 9.13e-03 | 2238.03 | 0.0e+00 | True | 0.0e+00 |
| 4.00 | 8 | Z0 | 1 | 1024 | 4.00000 | 23.2548 | 0.8276 | +0.0000 | +0.0000 | 7.74e-03 | 3483.13 | 0.0e+00 | True | 0.0e+00 |
| 4.00 | 8 | WAVA_free | 1 | 1024 | 4.03125 | 23.5142 | 0.5682 | +0.2594 | +0.0713 | 3.70e-03 | 3437.44 | 0.0e+00 | True | 0.0e+00 |
| 4.00 | 8 | TB_circ | 1 | 1024 | 4.00000 | 23.3962 | 0.6862 | +0.1414 | +0.1414 | 4.56e-03 | 5327.07 | 0.0e+00 | True | 0.0e+00 |
| 4.00 | 8 | TB_circ | 8 | 1024 | 4.00000 | 23.3962 | 0.6862 | +0.1414 | +0.1414 | 4.56e-03 | 5234.77 | 0.0e+00 | True | 0.0e+00 |
| 4.00 | 8 | TB_circ | 32 | 1024 | 4.00000 | 23.3962 | 0.6862 | +0.1414 | +0.1414 | 4.56e-03 | 5301.54 | 0.0e+00 | True | 0.0e+00 |
| 2.00 | 11 | TB_circ | 1 | 1024 | 2.00000 | 11.6605 | 0.3807 | +0.1911 | +0.1911 | 6.81e-02 | 911.58 | 0.0e+00 | True | 0.0e+00 |
| 2.00 | 11 | TB_circ | 8 | 1024 | 2.00000 | 11.6605 | 0.3807 | +0.1911 | +0.1911 | 6.81e-02 | 913.39 | 0.0e+00 | True | 0.0e+00 |
| 2.00 | 11 | TB_circ | 32 | 1024 | 2.00000 | 11.6605 | 0.3807 | +0.1911 | +0.1911 | 6.81e-02 | 914.97 | 0.0e+00 | True | 0.0e+00 |
| 2.00 | 12 | TB_circ | 1 | 1024 | 2.00000 | 11.7141 | 0.3271 | +0.2447 | +0.2447 | 6.71e-02 | 1728.13 | 0.0e+00 | True | 0.0e+00 |
| 2.00 | 12 | TB_circ | 8 | 1024 | 2.00000 | 11.7141 | 0.3271 | +0.2447 | +0.2447 | 6.71e-02 | 1730.35 | 0.0e+00 | True | 0.0e+00 |
| 2.00 | 12 | TB_circ | 32 | 1024 | 2.00000 | 11.7141 | 0.3271 | +0.2447 | +0.2447 | 6.71e-02 | 1730.34 | 0.0e+00 | True | 0.0e+00 |

### Step 1 — multi-state L=10/11/12 + 2.5/3.0/4.0 higher-L ablations (LUT128 vs1024 at 2.0)

| bpw | L | mode | Kc | LUT | eff bpw | SQNR dB | ΔSQNR vs Z0 | net RD Δ dB | RMS % | first16 MSE | Viterbi ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2.00 | 10 | Z0 | 1 | 128 | 2.00000 | 11.4656 | -0.0038 | -0.0038 | 26.7129 | 1.17e-01 | 357.9 |
| 2.00 | 10 | WAVA_free | 1 | 128 | 2.03906 | 11.7556 | +0.2862 | +0.0510 | 25.8358 | 5.39e-02 | 357.8 |
| 2.00 | 10 | TB_circ | 8 | 128 | 2.00000 | 11.6016 | +0.1322 | +0.1322 | 26.2980 | 6.91e-02 | 546.8 |
| 2.00 | 10 | Z0 | 1 | 1024 | 2.00000 | 11.4694 | +0.0000 | +0.0000 | 26.7013 | 1.16e-01 | 358.5 |
| 2.00 | 10 | WAVA_free | 1 | 1024 | 2.03906 | 11.7592 | +0.2898 | +0.0546 | 25.8249 | 5.39e-02 | 360.4 |
| 2.00 | 10 | TB_circ | 8 | 1024 | 2.00000 | 11.6049 | +0.1355 | +0.1355 | 26.2877 | 6.91e-02 | 546.6 |
| 2.00 | 11 | Z0 | 1 | 128 | 2.00000 | 11.5071 | +0.0377 | +0.0377 | 26.5855 | 1.19e-01 | 625.5 |
| 2.00 | 11 | WAVA_free | 1 | 128 | 2.04297 | 11.8294 | +0.3600 | +0.1013 | 25.6171 | 5.23e-02 | 629.0 |
| 2.00 | 11 | TB_circ | 8 | 128 | 2.00000 | 11.6561 | +0.1867 | +0.1867 | 26.1334 | 6.81e-02 | 914.0 |
| 2.00 | 11 | Z0 | 1 | 1024 | 2.00000 | 11.5113 | +0.0419 | +0.0419 | 26.5727 | 1.19e-01 | 626.6 |
| 2.00 | 11 | WAVA_free | 1 | 1024 | 2.04297 | 11.8341 | +0.3647 | +0.1060 | 25.6033 | 5.22e-02 | 628.7 |
| 2.00 | 11 | TB_circ | 8 | 1024 | 2.00000 | 11.6605 | +0.1911 | +0.1911 | 26.1203 | 6.81e-02 | 913.4 |
| 2.00 | 12 | Z0 | 1 | 128 | 2.00000 | 11.5504 | +0.0810 | +0.0810 | 26.4533 | 1.20e-01 | 1193.6 |
| 2.00 | 12 | WAVA_free | 1 | 128 | 2.04688 | 11.9031 | +0.4337 | +0.1515 | 25.4006 | 5.09e-02 | 1195.6 |
| 2.00 | 12 | TB_circ | 8 | 128 | 2.00000 | 11.7087 | +0.2393 | +0.2393 | 25.9755 | 6.72e-02 | 1727.7 |
| 2.00 | 12 | Z0 | 1 | 1024 | 2.00000 | 11.5554 | +0.0860 | +0.0860 | 26.4380 | 1.20e-01 | 1194.7 |
| 2.00 | 12 | WAVA_free | 1 | 1024 | 2.04688 | 11.9091 | +0.4397 | +0.1575 | 25.3831 | 5.08e-02 | 1195.4 |
| 2.00 | 12 | TB_circ | 8 | 1024 | 2.00000 | 11.7141 | +0.2447 | +0.2447 | 25.9593 | 6.71e-02 | 1730.3 |
| 2.50 | 9 | Z0 | 1 | 1024 | 2.50000 | 14.3620 | +0.0000 | +0.0000 | 19.1382 | 6.10e-02 | 645.0 |
| 2.50 | 9 | WAVA_free | 1 | 1024 | 2.53516 | 14.6406 | +0.2786 | +0.0669 | 18.5341 | 2.83e-02 | 650.4 |
| 2.50 | 9 | TB_circ | 8 | 1024 | 2.50000 | 14.5068 | +0.1448 | +0.1448 | 18.8217 | 3.54e-02 | 986.2 |
| 2.50 | 10 | Z0 | 1 | 1024 | 2.50000 | 14.4701 | +0.1081 | +0.1081 | 18.9015 | 5.90e-02 | 1805.8 |
| 2.50 | 10 | WAVA_free | 1 | 1024 | 2.53906 | 14.7686 | +0.4066 | +0.1714 | 18.2629 | 2.68e-02 | 1807.1 |
| 2.50 | 10 | TB_circ | 8 | 1024 | 2.50000 | 14.6114 | +0.2494 | +0.2494 | 18.5964 | 3.45e-02 | 2138.2 |
| 3.00 | 8 | Z0 | 1 | 1024 | 3.00000 | 17.2616 | +0.0000 | +0.0000 | 13.7062 | 3.05e-02 | 382.9 |
| 3.00 | 8 | WAVA_free | 1 | 1024 | 3.03125 | 17.5148 | +0.2532 | +0.0651 | 13.3126 | 1.47e-02 | 382.7 |
| 3.00 | 8 | TB_circ | 8 | 1024 | 3.00000 | 17.3956 | +0.1340 | +0.1340 | 13.4965 | 1.82e-02 | 567.6 |
| 3.00 | 9 | Z0 | 1 | 1024 | 3.00000 | 17.3201 | +0.0585 | +0.0585 | 13.6142 | 3.17e-02 | 1469.3 |
| 3.00 | 9 | WAVA_free | 1 | 1024 | 3.03516 | 17.6106 | +0.3490 | +0.1373 | 13.1666 | 1.42e-02 | 1482.1 |
| 3.00 | 9 | TB_circ | 8 | 1024 | 3.00000 | 17.4776 | +0.2160 | +0.2160 | 13.3697 | 1.78e-02 | 2158.6 |
| 3.00 | 10 | Z0 | 1 | 1024 | 3.00000 | 17.4271 | +0.1655 | +0.1655 | 13.4476 | 3.05e-02 | 5127.0 |
| 3.00 | 10 | WAVA_free | 1 | 1024 | 3.03906 | 17.7306 | +0.4690 | +0.2338 | 12.9858 | 1.35e-02 | 5023.3 |
| 3.00 | 10 | TB_circ | 8 | 1024 | 3.00000 | 17.5779 | +0.3163 | +0.3163 | 13.2162 | 1.75e-02 | 7278.2 |
| 4.00 | 8 | Z0 | 1 | 1024 | 4.00000 | 23.2548 | +0.0000 | +0.0000 | 6.8748 | 7.74e-03 | 3483.1 |
| 4.00 | 8 | WAVA_free | 1 | 1024 | 4.03125 | 23.5142 | +0.2594 | +0.0713 | 6.6725 | 3.70e-03 | 3437.4 |
| 4.00 | 8 | TB_circ | 8 | 1024 | 4.00000 | 23.3962 | +0.1414 | +0.1414 | 6.7638 | 4.56e-03 | 5234.8 |
| 4.00 | 9 | Z0 | 1 | 1024 | 4.00000 | 23.2926 | +0.0378 | +0.0378 | 6.8450 | 8.64e-03 | 9147.8 |
| 4.00 | 9 | WAVA_free | 1 | 1024 | 4.03516 | 23.6232 | +0.3684 | +0.1567 | 6.5893 | 3.57e-03 | 9157.8 |
| 4.00 | 9 | TB_circ | 8 | 1024 | 4.00000 | 23.4889 | +0.2341 | +0.2341 | 6.6920 | 4.48e-03 | 14133.7 |

### Step 1 — finer MoE rates 1.5 (k=3 L11) / 2.25 (k=4,5 L10) / 2.75 (k=5,6 L10)

| bpw | k0/k1 | L | mode | Kc | words/tile | tile bits | eff bpw | SQNR dB | gap dB | RMS % | first16 MSE | Viterbi ms | bit_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.50 | 3/0 | 11 | Z0 | 1 | 6 | 384 | 1.50000 | 8.4959 | 0.5350 | 37.6013 | 2.39e-01 | 232.7 | 0.0e+00 |
| 1.50 | 3/0 | 11 | WAVA_free | 1 | 6 | 384 | 1.54297 | 8.8123 | 0.2186 | 36.2566 | 1.06e-01 | 233.1 | 0.0e+00 |
| 1.50 | 3/0 | 11 | TB_circ | 8 | 6 | 384 | 1.50000 | 8.6450 | 0.3859 | 36.9614 | 1.36e-01 | 339.6 | 0.0e+00 |
| 2.25 | 4/5 | 10 | Z0 | 1 | 9 | 576 | 2.25000 | 12.9391 | 0.6073 | 22.5448 | 8.75e-02 | 1102.5 | 0.0e+00 |
| 2.25 | 4/5 | 10 | WAVA_free | 1 | 9 | 576 | 2.28906 | 13.2544 | 0.2920 | 21.7411 | 3.86e-02 | 1065.1 | 0.0e+00 |
| 2.25 | 4/5 | 10 | TB_circ | 8 | 9 | 576 | 2.25000 | 13.0985 | 0.4479 | 22.1348 | 4.90e-02 | 1527.3 | 0.0e+00 |
| 2.75 | 5/6 | 10 | Z0 | 1 | 11 | 704 | 2.75000 | 15.9187 | 0.6380 | 15.9980 | 4.49e-02 | 2859.2 | 0.0e+00 |
| 2.75 | 5/6 | 10 | WAVA_free | 1 | 11 | 704 | 2.78906 | 16.2421 | 0.3145 | 15.4132 | 1.93e-02 | 2880.8 | 0.0e+00 |
| 2.75 | 5/6 | 10 | TB_circ | 8 | 11 | 704 | 2.75000 | 16.0888 | 0.4679 | 15.6878 | 2.46e-02 | 4079.6 | 0.0e+00 |

### Step 1 — native gemv_col256.hip cold-cache dense (GateUp/Down) speed + parity

| cfg | bpw | k/k2 | L | LUT | shape | MxN | W | SK | µs | GB/s | cos | rel_L2 | maxdiff | parity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5_L11_TB | 1.50 | 3/0 | 11 | 1024 | GateUp | 24576x4096 | 8 | 16 | 135.01 | 139.80 | 0.999999881 | 2.81e-07 | 1.22e-04 | True |
| 1.5_L11_TB | 1.50 | 3/0 | 11 | 1024 | Down | 4096x12288 | 16 | 16 | 67.94 | 138.90 | 1.000000000 | 3.03e-07 | 1.83e-04 | True |
| 2.0_L10_TB | 2.00 | 4/0 | 10 | 1024 | GateUp | 24576x4096 | 16 | 8 | 135.09 | 186.29 | 1.000000000 | 2.80e-07 | 1.53e-04 | True |
| 2.0_L10_TB | 2.00 | 4/0 | 10 | 1024 | Down | 4096x12288 | 16 | 16 | 76.80 | 163.84 | 1.000000000 | 3.05e-07 | 1.83e-04 | True |
| 2.0_L10_TB_lut128 | 2.00 | 4/0 | 10 | 128 | GateUp | 24576x4096 | 16 | 8 | 105.35 | 238.89 | 1.000000000 | 2.82e-07 | 1.53e-04 | True |
| 2.0_L10_TB_lut128 | 2.00 | 4/0 | 10 | 128 | Down | 4096x12288 | 16 | 16 | 57.24 | 219.83 | 1.000000000 | 3.03e-07 | 1.68e-04 | True |
| 2.0_L12_TB | 2.00 | 4/0 | 12 | 1024 | GateUp | 24576x4096 | 8 | 16 | 129.58 | 194.21 | 0.999999881 | 2.82e-07 | 1.22e-04 | True |
| 2.0_L12_TB | 2.00 | 4/0 | 12 | 1024 | Down | 4096x12288 | 16 | 16 | 66.10 | 190.36 | 0.999999762 | 3.13e-07 | 2.14e-04 | True |
| 2.25_L10_TB | 2.25 | 4/5 | 10 | 1024 | GateUp | 24576x4096 | 16 | 8 | 161.90 | 174.87 | 1.000000000 | 2.80e-07 | 1.53e-04 | True |
| 2.25_L10_TB | 2.25 | 4/5 | 10 | 1024 | Down | 4096x12288 | 16 | 16 | 92.46 | 153.10 | 0.999999881 | 3.14e-07 | 1.68e-04 | True |
| 2.5_L10_TB | 2.50 | 5/0 | 10 | 1024 | GateUp | 24576x4096 | 8 | 16 | 133.22 | 236.13 | 1.000000119 | 2.79e-07 | 1.68e-04 | True |
| 2.5_L10_TB | 2.50 | 5/0 | 10 | 1024 | Down | 4096x12288 | 16 | 16 | 66.74 | 235.67 | 0.999999881 | 3.10e-07 | 2.14e-04 | True |
| 2.75_L10_TB | 2.75 | 5/6 | 10 | 1024 | GateUp | 24576x4096 | 16 | 16 | 160.26 | 215.92 | 1.000000000 | 2.72e-07 | 1.37e-04 | True |
| 2.75_L10_TB | 2.75 | 5/6 | 10 | 1024 | Down | 4096x12288 | 16 | 16 | 86.18 | 200.76 | 1.000000119 | 3.08e-07 | 1.83e-04 | True |
| 3.0_L9_TB | 3.00 | 6/0 | 9 | 1024 | GateUp | 24576x4096 | 8 | 16 | 133.31 | 283.17 | 1.000000000 | 2.77e-07 | 1.22e-04 | True |
| 3.0_L9_TB | 3.00 | 6/0 | 9 | 1024 | Down | 4096x12288 | 8 | 16 | 75.90 | 248.67 | 1.000000000 | 3.25e-07 | 2.14e-04 | True |
| 4.0_L9_TB | 4.00 | 8/0 | 9 | 1024 | GateUp | 24576x4096 | 16 | 1 | 123.63 | 407.13 | 1.000000000 | 3.81e-07 | 1.68e-04 | True |
| 4.0_L9_TB | 4.00 | 8/0 | 9 | 1024 | Down | 4096x12288 | 8 | 16 | 71.90 | 350.02 | 0.999999881 | 3.22e-07 | 2.75e-04 | True |

### Step 1 — fused Top-8 MoE cold-cache speed + parity (≤60 µs/layer gate)

| cfg | bpw | k/k2 | L | LUT | W_gu/W_down | µs/layer | GB/s | active bytes | parity | projected tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5_L11_TB | 1.50 | 3/0 | 11 | 1024 | 16/16 | 53.31 | 88.51 | 4,718,592 | True | 18757.0 |
| 2.0_L10_TB | 2.00 | 4/0 | 10 | 1024 | 16/16 | 52.15 | 120.65 | 6,291,456 | True | 19176.7 |
| 2.0_L10_TB_lut128 | 2.00 | 4/0 | 10 | 128 | 16/16 | 48.17 | 130.61 | 6,291,456 | True | 20759.9 |
| 2.0_L12_TB | 2.00 | 4/0 | 12 | 1024 | 16/16 | 52.55 | 119.72 | 6,291,456 | True | 19028.9 |
| 2.25_L10_TB | 2.25 | 4/5 | 10 | 1024 | 16/16 | 56.94 | 124.31 | 7,077,888 | True | 17563.8 |
| 2.5_L10_TB | 2.50 | 5/0 | 10 | 1024 | 16/16 | 53.41 | 147.25 | 7,864,320 | True | 18723.6 |
| 2.75_L10_TB | 2.75 | 5/6 | 10 | 1024 | 16/16 | 55.91 | 154.72 | 8,650,752 | True | 17885.4 |
| 3.0_L9_TB | 3.00 | 6/0 | 9 | 1024 | 16/16 | 52.91 | 178.37 | 9,437,184 | True | 18900.3 |
| 4.0_L9_TB | 4.00 | 8/0 | 9 | 1024 | 16/16 | 53.25 | 236.31 | 12,582,912 | True | 18780.1 |

### Step 1 — fused Top-8 MoE cold-cache native parity detail

| cfg | bpw | k/k2 | L | LUT | cos | rel_L2 | maxdiff | parity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5_L11_TB | 1.50 | 3/0 | 11 | 1024 | 1.000000000 | 1.42e-06 | 9.77e-02 | True |
| 2.0_L10_TB | 2.00 | 4/0 | 10 | 1024 | 1.000000119 | 1.37e-06 | 9.67e-02 | True |
| 2.0_L10_TB_lut128 | 2.00 | 4/0 | 10 | 128 | 1.000000000 | 1.34e-06 | 8.20e-02 | True |
| 2.0_L12_TB | 2.00 | 4/0 | 12 | 1024 | 1.000000000 | 1.33e-06 | 1.50e-01 | True |
| 2.25_L10_TB | 2.25 | 4/5 | 10 | 1024 | 1.000000000 | 1.33e-06 | 1.29e-01 | True |
| 2.5_L10_TB | 2.50 | 5/0 | 10 | 1024 | 1.000000000 | 1.46e-06 | 8.59e-02 | True |
| 2.75_L10_TB | 2.75 | 5/6 | 10 | 1024 | 0.999999940 | 1.42e-06 | 1.09e-01 | True |
| 3.0_L9_TB | 3.00 | 6/0 | 9 | 1024 | 1.000000000 | 1.39e-06 | 1.16e-01 | True |
| 4.0_L9_TB | 4.00 | 8/0 | 9 | 1024 | 0.999999940 | 1.40e-06 | 1.05e-01 | True |

### Step 1 — -Rpass-analysis=kernel-resource-usage audits

| compiled kernel set | compile rc | functions parsed | 0 priv / 0 spills |
| --- | --- | --- | --- |
| viterbi | 0 | 51 | YES |
| gemv_l10 | 0 | 257 | YES |
| gemv_l7 | 0 | 249 | YES |


## Step 2 — 66 B/row (4.1250 bpw) Engram VQ bake-off (200k Layer-2 rows) + direct v123 plug-in

### Step 2 — 66 B/row Engram codec bake-off (baseline Had128+NF4, E8, D4, V2-Trellis L4/L6/L5-TB-fast)

| codec | cal SQNR dB | RMS % | encode 200k s | projected full min | CPU preadv+decode µs/row | B/row | bit_error | scale mult | <= ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Had128+NF4 | 20.4346 | 9.5120 | 0.157 | 2.09 | 5.12 | 66 | 0.0e+00 | 1.0 | True |
| Had128+E8-4bpw | 18.1206 | 12.4157 | 0.033 | 0.44 | 10.15 | 66 | 0.0e+00 | 0.35 | True |
| Had128+D4-4bpw | 17.5696 | 13.2288 | 0.034 | 0.46 | 10.04 | 66 | 0.0e+00 | 0.35 | True |
| Had128+V2-Trellis-4bpw-L4-TB | 22.4176 | 7.5704 | 0.612 | 8.16 | 5.46 | 66 | 0.0e+00 | 1.2 | True |
| Had128+V2-Trellis-4bpw-L6-TB | 23.1939 | 6.9231 | 2.838 | 37.85 | 5.45 | 66 | 0.0e+00 | 1.1 | True |
| Had128+V2-Trellis-4bpw-L5-TB-fast | 22.9507 | 7.1197 | 0.392 | 5.23 | 5.50 | 66 | 0.0e+00 | 1.15 | True |

### Step 2 — full 160,003,584-row WELQ-Engram-v2 encode

| metric | value |
| --- | --- |
| winning codec | Had128+V2-Trellis-4bpw-L5-TB-fast |
| rows_total | 160,003,584 |
| file_bytes | 10,560,236,544 |
| ceiling | 10,560,240,920 |
| <= ceiling | True |
| encode wall s | 340.0 |
| encode GPU s | 296.5 |
| reload byte error | 0.0 |
| quant integral bytes | 66 |
| bit_error | 0.0 |
| cal SQNR dB | 22.9507 |
| CPU preadv decode µs/row | 5.50 |

### Step 2 — v123 Engram plug-in (read-only v123 layers, swapped compact Engram table) on smoke + Agentic

| model | split | assistant tokens | KL nats/tok | Top-1 % | quant PPL | wall s |
| --- | --- | --- | --- | --- | --- | --- |
| v123_nf4_base | smoke | 15,766 | 0.060535 | 94.799 | 2.1398 | 151.5 |
| v123_engram_v2 | smoke | 15,766 | 0.058630 | 94.907 | 2.1461 | 151.9 |
| v123_nf4_base | agentic | 10,422 | 0.180635 | 90.961 | 2.1942 | 133.0 |
| v123_engram_v2 | agentic | 10,422 | 0.173740 | 91.364 | 2.1738 | 136.2 |

### Step 2 — full Mia-11 (116,007 tokens): v123 baseline vs v123 + WELQ-Engram-v2 vs Mia-16GB/v121

| model | assistant tokens | Overall KL | Top-1 % | quant PPL | ΔPPL % | wall s | peak VRAM GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen4_bf16 | 116,007 | 0.000000 | 100.000 | 2.1493 | +0.000% | 651.1 | 7.671 |
| mia_v2_16gb | 116,007 | 0.058186 | 94.466 | 2.1519 | +0.122% | 206.4 | 12.515 |
| mia_v3_16gb | 116,007 | 0.060386 | 94.278 | 2.1407 | -0.403% | 200.0 | 12.515 |
| welq_qwen4_35b_12gb_v118 | 116,007 | 0.086271 | 93.180 | 2.1402 | -0.424% | 447.7 | 7.671 |
| welq_v121 | 116,007 | 0.084708 | 93.119 | 2.1541 | +0.221% | 446.9 | 7.669 |
| welq_v123 | 116,007 | 0.060077 | 94.496 | 2.1549 | +0.260% | 430.1 | 7.669 |
| v123_engram_v2 | 116,007 | 0.059296 | 94.573 | 2.1558 | +0.299% | 435.0 | 7.669 |


## Step 3 — isolated L25 ablation (12GB & 16GB exact Mia L25 budgets, cal_long streams, v121/v123 prefixes)

### Step 3 — L25 head-to-head: paired same-harness baselines v121/v123 vs Mia v2 L25 swap vs WELQ-v2 CodecOnly vs FineMix+EB

| budget GiB | variant | stored B | budget B | slack B | spine B | RMS% mean/max | hidden SQNR dB | smoke KL | smoke Top-1 % | Agentic KL | Agentic Top-1 % | J_proxy | quant s/layer | proj 40L h | bit_error | rate counts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | baseline | 246,842,776 | 246,515,992 | -326,784 | 36,732,312 | 27.0434/29.3100 | 8.2016 | 0.084877 | 93.587 | 0.217689 | 89.704 | 0.096830 | n/a | n/a | 0.0 | n/a |
| 12 | Mia_v2_L25 | 246,515,992 | 246,515,992 | 0 | n/a | 10.1844/31.1906 | 8.2131 | 0.086164 | 93.442 | 0.219202 | 89.426 | 0.098137 | n/a | n/a | 0.0 | n/a |
| 12 | CodecOnly | 246,449,560 | 246,515,992 | 66,432 | 36,732,312 | 26.1027/28.4400 | 8.2052 | 0.082857 | 93.435 | 0.216685 | 89.551 | 0.094902 | 707.8 | 7.865 | 0.0 | {"1.5": 0, "2.0": 229, "2.25": 0, "2.5": 26, "2.75": 0, "3.0": 1} |
| 12 | FineMix | 246,449,560 | 246,515,992 | 66,432 | 36,732,312 | 26.7806/39.7500 | 8.2088 | 0.084219 | 93.511 | 0.218985 | 89.493 | 0.096348 | 628.5 | 6.983 | 0.0 | {"1.5": 51, "2.0": 94, "2.25": 70, "2.5": 35, "2.75": 6, "3.0": 0} |
| 16 | baseline | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 19.7065/29.3200 | 9.4870 | 0.060535 | 94.799 | 0.180635 | 90.961 | 0.071344 | n/a | n/a | 0.0 | n/a |
| 16 | Mia_v2_L25 | 296,847,640 | 296,847,640 | 0 | n/a | 8.0349/22.2432 | 9.5048 | 0.060150 | 94.919 | 0.177072 | 91.192 | 0.070673 | n/a | n/a | 0.0 | n/a |
| 16 | CodecOnly | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 19.0911/28.4400 | 9.4898 | 0.059898 | 94.850 | 0.180598 | 91.000 | 0.070761 | 1289.5 | 14.327 | 0.0 | {"1.5": 0, "2.0": 51, "2.25": 0, "2.5": 126, "2.75": 0, "3.0": 79} |
| 16 | FineMix | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 20.1581/39.7600 | 9.4909 | 0.059786 | 94.875 | 0.182270 | 90.904 | 0.070810 | 1471.2 | 16.347 | 0.0 | {"1.5": 51, "2.0": 0, "2.25": 0, "2.5": 47, "2.75": 56, "3.0": 102} |


## Phase 5B gate summary (computed from JSONL assertions)

### Phase 5B gate status

| gate item | measured | threshold | status |
| --- | --- | --- | --- |
| Codec G_test raw SQNR improvements | +0.4397 / +0.4066 / +0.3684 dB | >= +0.20 / +0.25 / +0.35 dB | PASS |
| Codec G_test byte-accounted net RD gains | +0.2447 / +0.2494 / +0.2341 dB | >= +0.20 / +0.25 / +0.35 dB | FAIL (honest) |
| bit_error == 0.0 + repack + decode parity | 65 configs all pass | all pass | PASS |
| viterbi + gemv resource audit | 557 functions 0 priv/spills | 0 priv/0 spills | PASS |
| GEMV dense+MoE parity | 18+9 configs pass | cos>=0.999999 rel<=1e-5 | PASS |
| MoE fused <=60 us/layer | max 56.94 us/layer | <=60 us/layer | PASS |
| dense 2.0 LUT1024 >=280/250 GB/s | GateUp 186.3 / Down 163.8 GB/s | >=280 / >=250 GB/s | HONEST FAIL (LUT128 faster: 238.9/219.8) |
| Engram >=22.5 dB + full encode<=10min + preadv<=30us | 22.9507 dB / 5.67 min / 5.50 us | >=22.5 / <=10 / <=30 | PASS |
| Engram plug-in lowers v123 smoke & Agentic KL | -0.001905 / -0.006895 | strictly lower both | PASS |
| L25 dominance J_proxy vs baseline & Mia | 12GB C/F Jwin True/True; 16GB False/False | strict < both | 12GB PASS / 16GB FAIL |
| L25 dominance hidden SQNR vs baseline & Mia | 12GB C/F SQNRwin False/False; 16GB False/False | strict > both | FAIL (trails Mia) |
| L25 dominance combined (J and SQNR, <=Mia bytes) | CodecOnly/FineMix pass both budgets: False/False | strict win both | HONEST FAIL |
| L25 max RMS <=33.5% | C 28.44/28.44; F 39.75/39.76 | <=33.5% | HONEST FAIL (FineMix) |
| L25 projected 40-layer <=3.0 h (<=270 s/layer) | {'12-CodecOnly': 7.865, '12-FineMix': 6.983, '16-CodecOnly': 14.327, '16-FineMix': 16.347} | <=3.0 h | FAIL |
| Protected MD5/snapshots + zero leakage | v113 92dadb94…, v95 d61571d4…, cal 1,047,890 tokens | unchanged/disjoint | PASS |


Honest caveats: (1) WAVA_free is the raw-SQNR leader at all rates but carries +L bits/tile (+0.039 bpw at L10); TB_circ is the zero-overhead mode and reaches +0.245 dB raw at 2.0 L12, +0.249 at 2.5 L10 (net 2.5 gate misses by 0.0006 dB) and +0.234 at 4.0 L9 (net 4.0 misses; WAVA_free L9 raw +0.368 has net +0.156 dB). (2) E8/D4 exact-lattice box quantization underperforms NF4 on nonuniform Gaussian rows; V2-Trellis L5-TB-fast is the Engram winner. (3) GEMV TB_circ uses the requested unconditional `ds_bpermute(((lane-1)&31)<<2, cur)` wrap; dense cold-cache bandwidth is below the 280/250 target at n_lut=1024 and LUT128 stays faster; MoE fused gate passes <=60 us/layer. (4) v123 + Engram-v2 full Mia-11 KL 0.059296 still trails Mia v2-16GB 0.058186 while beating v123 base and Mia v3-16GB. (5) L25 ablation is an honest FAIL: both CodecOnly and FineMix beat same-harness baseline hidden SQNR but trail Mia v2 L25; at 16GB both also trail Mia J_proxy (FineMix trails CodecOnly J at both budgets); projected 40L time is 6.98–16.35 h (>3 h); FineMix max RMS 39.75/39.76% exceeds 33.5%.

Artifacts: `exp_opt124/scripts/{step1_gtest124.py,step1_gemv124.py,audit_kernels124.py,step2_engram_bakeoff124.py,step2_engram_full124.py,eval_engram124.py,eval_packed_engram124.py,extract_mia_l25_124.py,step3_l25_124.py,verify_candidates124.py,decode_v2_124.py,eval_l25_124.py,checks124.py,collect_refs124.py,make_tables124.py}`; kernels upgraded: `welq/kernels/viterbi_col256.hip`, `welq/kernels/gemv_col256.hip`; codec updates `welq/codebooks/col256.py`, `welq/quant/{codec,moe_quant}.py`, `welq/quant/engram_codec_v2.py`; checkpoint work ignored under `exp_opt124/work/`.

### Programmatic assertion summary

### exp124 make_tables124 assertions

| assertion | result |
| --- | --- |
| exact cell parity of every Markdown table | PASS (md_table re-parses every emitted table) |
| G_test bit_error==0.0 / repack words equal / decode maxdiff==0.0 | PASS (65 configs) |
| GEMV dense+MoE parity cos>=0.999999 rel<=1e-5 | PASS (18 dense + 9 MoE configs) |
| resource audit 0 priv / 0 spills | PASS (557 functions) |
| exact byte budgets <= Mia L25 / Engram ceiling | PASS |
| L25 candidate bit_error==0.0 + repack + decode_torch maxdiff==0.0 | PASS (4 L25 candidates; 6 Engram codecs) |
| zero calibration leakage vs MANIFEST | PASS |
| protected v113/v95 MD5 + v118/v121/v123 snapshots | PASS |
