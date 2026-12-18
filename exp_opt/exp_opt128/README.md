# exp_opt128 — Phase 6C: 12GB backport of cal_bal_qwen4 fairness + 32-step TB_circ + WELQ-Engram-v2 (v128), full Mia-11 showdown and unchanged-engine validation

**Status (honest):** v128 full 116,007-token Mia-11 KL **0.072341**, Top-1 **93.612%**, PPL **2.1404**; vs Mia v2-12GB 0.088267/93.016%/2.1266 (KL lower by **18.043%**, ΔTop-1 +0.597 pp, domain KL wins **11/11**) and vs v121 0.084708/93.119%/2.1541 (KL lower by **14.600%**, ΔTop-1 +0.494 pp, domain KL wins **8/11**). Mia v3-12GB was **not evaluated**: per the explicit Step 0.1 rule, download requires >= 40 GiB free disk and only **14.864 GiB** was free; v3-12GB ceilings were verified byte-identical to v2-12GB. L25 12GB hard lock: **C3_25only_P4** (P4aB16, 2.0/2.5/3.0 = 228/28/0 at L25) at J_bal **0.088731** vs v121 L25 0.090145 and Mia v2-12GB L25 0.092013, max RMS 28.84%, work 204.81 s/layer, bit_error 0.0, exact 246,449,560 B. Integrity: 40/40 layers, `bit_error_max=0.0`, 410 repack checks, sidecar 0, GPU text excl lm_head 10,896,076,800 B <= 10,896,089,104, incl 11,277,992,960 B <= 11,278,009,364, Engram 10,560,236,544 B <= 10,560,240,920, zero leakage. Unchanged exp126 engine: **128/128** exact-FP32 greedy parity, step-0 cos 1.000002384, graph-vs-eager maxdiff 0.0, heated graph **123.32 / 118.45 / 117.45 tok/s** @ctx128/2048/8192 bf16 and **115.99 tok/s** @ctx32768 fp8 (peak 12.168 GiB; target <=12.6 GiB PASS), chunk=256 prefill **1589.8 tok/s min** at 2K/8K, 431 HIP functions 0 priv/spills. **Overall release verdict: ALL-GREEN PASS.**

## Step 0 — Mia v3-12GB disk check, L25 12GB fairness bake-off and hard lock

### Step 0.1 — Mia EXL3-v3-12GB baseline disk-space check and ceiling verification

| item | value | status |
| --- | --- | --- |
| repo | Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB | — |
| disk free on /run/media at check | 15,960,449,024 B (14.864 GiB) | — |
| download threshold | 42,949,672,960 B (40.0 GiB) | not met |
| local cached model paths | none | — |
| downloaded / full eval / live decode | no / no / no (disk_free_below_40GiB_rule) | honest skip |
| ceilings match Mia v2-12GB | excl 10,896,089,104 B (10.1478 GiB); incl 11,278,009,364 B (10.5035 GiB); Engram 10,560,240,920 B; lm_head 381,920,260 B | PASS |
| per-layer budget sum (40 layers) | 9,870,565,392 B | PASS |

### Step 0.1 — carried clean Mia v2-12GB full-eval reference

| baseline | KL nats/tok | Top-1 agree | quant PPL | tokens | source |
| --- | --- | --- | --- | --- | --- |
| Mia v2-12GB | 0.088267 | 93.0159% | 2.1266 | 116,007 | exp_opt/exp_opt125/results/refs125.jsonl |

### Step 0.2 — L25 Hessians, min-max fairness and 4.0-bpw spine

| item | value |
| --- | --- |
| cal_bal_qwen4 (reused, SHA re-asserted) | 800,000 valid tokens = 4 x 200,000; 448 windows; manifest sha 000ced480aa8ebb4… |
| compact cal_bal Engram tables | BF16 sha bb4819a1fa4a…; WELQ-v2 sha ea6e328c1e97… |
| base context for H_q | v121 prefix layers 0..24 with WELQ-Engram-v2 at layer 1 |
| cal_bal batches / valid / padded tokens | 89 / 800,000 / 811,371 |
| bucket valid tokens / weight | 200000 x4 / 0.25 each |
| H_seq blend / equal bucket weighting | 0.80 H_q + 0.20 H_t; 0.25*(H_B1+H_B2+H_B3+H_B4) |
| spine | 4.0 bpw TB_circ L=8 LUT=1024 P2B16 gamma [0.35,0.06], 36,732,312 B, wall 36.82 s, max RMS 7.43% |
| v121 prefix replay / H_t / H_q wall | 660.2 s / 28.2 s / 25.6 s |
| fairness score p_fair mean / min / max | 0.00626 / 0.00005 / 0.06497 |
| L25 hard budget | 246,449,560 B (all 3 candidates exact stored/slack 0) |
| codec | 2.0: L=10 LUT=128; 2.5: L=9 LUT=1024; 3.0: L=8 LUT=1024; spine 4.0: L=8 LUT=1024; 32-step TB_circ |
| recipe | upward allocation from 2.0 floor with min-max fairness S_e=(0.5*mean_d(p)+0.5*max_d(p))*trace(W H W^T); 4-bucket cal_bal Hessian |

### Step 0.2 — L25 12GB fairness candidates (all exact 246,449,560 B; bit_error 0.0)

| candidate | expert gamma | 2.0/2.5/3.0 | units | stored B | L25 budget B | mean RMS% | max RMS% | hidden SQNR dB | hidden RMS% | quant wall s | spine wall s | work s | bit_error | cand md5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C1_25only_P2 | P2B16 | 228/28/0 | 28 | 246,449,560 | 246,449,560 | 26.519% | 28.830% | 8.6565 | 36.913% | 117.58 | 37.34 | 154.92 | 0.0 | 3cfff756ce5f… |
| C2_25_30_P2 | P2B16 | 230/24/2 | 28 | 246,449,560 | 246,449,560 | 26.537% | 28.830% | 8.6568 | 36.911% | 116.12 | 37.34 | 153.46 | 0.0 | 64821185dbfb… |
| C3_25only_P4 | P4aB16 | 228/28/0 | 28 | 246,449,560 | 246,449,560 | 26.526% | 28.840% | 8.6567 | 36.912% | 167.47 | 37.34 | 204.81 | 0.0 | 744c657332c1… |

### Step 0.2 — L25 12GB bake-off on Mia-11 smoke (15,766 tokens) and 20-conv Code+Math Probe (15,678 tokens)

| model (L25 swapped) | mix | smoke KL | Code+Math KL | J_bal | smoke Top1% | Code+Math Top1% | smoke PPL | Code+Math PPL | stored B | max RMS% | hidden SQNR dB | work s | bit_error | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C1_25only_P2 | 228/28/0 (P2B16) | 0.085563 | 0.092444 | 0.089003 | 93.327% | 93.787% | 2.1450 | 1.9002 | 246,449,560 | 28.83% | 8.6565 | 154.92 | 0.0 | PASS |
| C2_25_30_P2 | 230/24/2 (P2B16) | 0.085359 | 0.092680 | 0.089020 | 93.334% | 93.877% | 2.1439 | 1.9001 | 246,449,560 | 28.83% | 8.6568 | 153.46 | 0.0 | PASS |
| C3_25only_P4 | 228/28/0 (P4aB16) | 0.085615 | 0.091847 | 0.088731 | 93.404% | 93.787% | 2.1522 | 1.8997 | 246,449,560 | 28.84% | 8.6567 | 204.81 | 0.0 | LOCKED |
| v121_L25 | 227/28/1 (v121) | 0.085281 | 0.095009 | 0.090145 | 93.442% | 93.781% | 2.1524 | 1.9026 | 246,842,776 | 29.31% | — | — | 0.0 | baseline/reference |
| Mia_v2_12GB_L25 | Mia v2 L25 | 0.087577 | 0.096449 | 0.092013 | 93.296% | 93.819% | 2.1430 | 1.9081 | — | — | — | — | — | baseline/reference |

### Step 0.2 — L25 hard lock

| lock item | value |
| --- | --- |
| hard rule | J_bal < v121 L25 AND max RMS <= 31.0% AND work <= 260 s/layer AND bit_error == 0 |
| P2 preference rule | prefer P2 if P4 J_bal gain < 0.00015 for > 40 s/layer extra wall |
| v121 L25 J_bal / Code+Math KL | 0.090145 / 0.095009 |
| Mia v2-12GB L25 J_bal / Code+Math KL | 0.092013 / 0.096449 |
| argmin candidate / P2 preference applied | C3_25only_P4 / no |
| locked winner | C3_25only_P4 (P4aB16) |
| winner J_bal / smoke KL / Code+Math KL | 0.088731 / 0.085615 / 0.091847 |
| winner max RMS% / work s / stored bytes | 28.84% / 204.81 / 246,449,560 |
| outcome | locked |

## Step 1 — 40-layer v128 build, byte ceilings, integrity and zero leakage

### Step 1 — exact byte ceilings and shared assets (Mia 12GB)

| item | actual bytes | ceiling / budget | headroom | status |
| --- | --- | --- | --- | --- |
| GPU text excl lm_head | 10,896,076,800 | 10,896,089,104 | 12,304 | PASS |
| GPU text incl lm_head | 11,277,992,960 | 11,278,009,364 | 16,404 | PASS |
| lm_head INT6 (hardlink v121) | 381,916,160 | 381,920,260 | 4,100 | PASS |
| Engram V2 full (hardlink exp124) | 10,560,236,544 | 10,560,240,920 | 4,376 | PASS |
| 40 layers stored vs Mia12 budgets | 9,870,553,088 | 9,870,565,392 | 12,304 | PASS |
| embed_tokens.bin (hardlink v121) | 1,017,118,720 | — | — | hardlinked |
| fixed_text tensor bytes | 8,404,992 | — | — | exact BF16 HC/router/norms |

### Step 1 — disk-reload integrity / bit-mix / leakage summary

| item | value |
| --- | --- |
| layers verified / bit_error | 40/40; max 0.0 (all zero) |
| repack checks / tensors checked | 410 / 1,049 |
| sidecar bytes | 0 |
| layer stored / budget / final slack | 9,870,553,088 / 9,870,565,392 / 12,304 B |
| expert bit-mix 2.0 / 2.5 / 2.75 / 3.0 | 9,160 / 1,080 / 0 / 0 |
| recipe / gamma | C3_25only_P4 / P4aB16 |
| build total wall sum / verify wall | 12483.9 s / 177.47 s |
| zero leakage vs MANIFEST | 448 windows, 160 manifest convs; all flags true |
| protected MD5s | v113 92dadb945c5f… / v95 d61571d4b6bd… unchanged |
| protected snapshots | v127/v125/v121/v118/v123 unchanged |
| engine unchanged | exp126 engine/kernels byte-identical to 4a5f6d0 |

### Step 1 — zero calibration leakage against MANIFEST.json (re-asserted)

| zero-leakage check | scope / value | status |
| --- | --- | --- |
| manifest conversations compared | 160 MANIFEST conversations | — |
| SHA256 prompt-hash disjointness | 448 window hashes; manifest sha256 8a43b3edbbad552f… | PASS |
| source-row SHA256 disjointness | 3,796 unique source rows | PASS |
| normalized 64-char substring/n-gram exclusion | 448 windows checked vs all manifest text | PASS |
| normalized containment exclusion | 448 windows checked | PASS |
| cal_bal manifest file SHA256 | 000ced480aa8ebb440a7dadfb204b8804c2f0de1713932f3af27c0050800ae0b | — |
| cal_bal reuse | exp_opt127 cal_bal_qwen4 (verified against MANIFEST.json) | PASS |

### Step 1 — 40-layer v128 byte / bit-mix / RMS / hidden-SQNR / wall table (cal_bal_qwen4 800,000 tokens)

| L | type | 2.0/2.5/3.0 | units | stored B | Mia12 budget B | cum stored B | cum Mia B | carry B | mean RMS% | max RMS% | hidden SQNR dB | hidden RMS% | wall s | expert core s | bit_err |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 246,449,560 | 246,515,992 | 66,432 | 26.604% | 29.010% | 23.992 | 6.315% | 310.1 | 166.4 | 0.0 |
| 1 | GDN | 228/28/0 | 28 | 288,507,568 | 288,508,184 | 534,957,128 | 535,024,176 | 67,048 | 26.643% | 29.250% | 23.787 | 6.466% | 329.8 | 165.3 | 0.0 |
| 2 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 781,406,688 | 781,540,168 | 133,480 | 26.632% | 29.290% | 22.954 | 7.117% | 313.4 | 165.3 | 0.0 |
| 3 | QSA | 233/23/0 | 23 | 243,304,220 | 243,309,344 | 1,024,710,908 | 1,024,849,512 | 138,604 | 26.620% | 29.420% | 22.011 | 7.934% | 302.4 | 163.4 | 0.0 |
| 4 | GDN | 227/29/0 | 29 | 246,646,168 | 246,515,992 | 1,271,357,076 | 1,271,365,504 | 8,428 | 26.558% | 29.050% | 21.291 | 8.619% | 314.8 | 167.0 | 0.0 |
| 5 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 1,517,806,636 | 1,517,881,496 | 74,860 | 26.557% | 29.100% | 20.839 | 9.079% | 314.5 | 166.3 | 0.0 |
| 6 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 1,764,256,196 | 1,764,397,488 | 141,292 | 26.502% | 29.110% | 20.585 | 9.348% | 313.8 | 167.3 | 0.0 |
| 7 | QSA | 233/23/0 | 23 | 243,304,220 | 243,309,344 | 2,007,560,416 | 2,007,706,832 | 146,416 | 26.556% | 28.900% | 20.281 | 9.681% | 304.7 | 164.8 | 0.0 |
| 8 | GDN | 227/29/0 | 29 | 246,646,168 | 246,515,992 | 2,254,206,584 | 2,254,222,824 | 16,240 | 26.516% | 28.920% | 19.904 | 10.111% | 316.2 | 167.0 | 0.0 |
| 9 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 2,500,656,144 | 2,500,738,816 | 82,672 | 26.528% | 29.000% | 19.267 | 10.881% | 316.7 | 166.2 | 0.0 |
| 10 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 2,747,105,704 | 2,747,254,808 | 149,104 | 26.524% | 28.930% | 18.939 | 11.299% | 311.0 | 166.7 | 0.0 |
| 11 | QSA | 233/23/0 | 23 | 243,304,220 | 243,309,344 | 2,990,409,924 | 2,990,564,152 | 154,228 | 26.564% | 28.900% | 17.783 | 12.908% | 305.4 | 164.1 | 0.0 |
| 12 | GDN | 227/29/0 | 29 | 246,646,168 | 246,515,992 | 3,237,056,092 | 3,237,080,144 | 24,052 | 26.467% | 28.990% | 16.375 | 15.179% | 312.6 | 166.9 | 0.0 |
| 13 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 3,483,505,652 | 3,483,596,136 | 90,484 | 26.480% | 28.910% | 14.720 | 18.364% | 313.6 | 166.2 | 0.0 |
| 14 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 3,729,955,212 | 3,730,112,128 | 156,916 | 26.624% | 29.060% | 16.681 | 14.653% | 312.6 | 165.1 | 0.0 |
| 15 | QSA | 233/23/0 | 23 | 243,304,220 | 243,309,344 | 3,973,259,432 | 3,973,421,472 | 162,040 | 26.580% | 28.790% | 16.116 | 15.638% | 303.7 | 164.4 | 0.0 |
| 16 | GDN | 227/29/0 | 29 | 246,646,168 | 246,515,992 | 4,219,905,600 | 4,219,937,464 | 31,864 | 26.398% | 28.790% | 15.088 | 17.603% | 315.5 | 166.2 | 0.0 |
| 17 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 4,466,355,160 | 4,466,453,456 | 98,296 | 26.485% | 28.910% | 12.778 | 22.967% | 313.1 | 166.3 | 0.0 |
| 18 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 4,712,804,720 | 4,712,969,448 | 164,728 | 26.503% | 28.900% | 12.657 | 23.290% | 316.8 | 166.3 | 0.0 |
| 19 | QSA | 233/23/0 | 23 | 243,304,220 | 243,309,344 | 4,956,108,940 | 4,956,278,792 | 169,852 | 26.578% | 28.790% | 12.271 | 24.348% | 307.0 | 164.5 | 0.0 |
| 20 | GDN | 227/29/0 | 29 | 246,646,168 | 246,515,992 | 5,202,755,108 | 5,202,794,784 | 39,676 | 26.482% | 28.860% | 11.770 | 25.794% | 311.2 | 166.2 | 0.0 |
| 21 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 5,449,204,668 | 5,449,310,776 | 106,108 | 26.505% | 28.870% | 10.525 | 29.770% | 315.1 | 166.2 | 0.0 |
| 22 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 5,695,654,228 | 5,695,826,768 | 172,540 | 26.566% | 28.940% | 9.420 | 33.806% | 314.4 | 164.9 | 0.0 |
| 23 | QSA | 233/23/0 | 23 | 243,304,220 | 243,309,344 | 5,938,958,448 | 5,939,136,112 | 177,664 | 26.560% | 28.780% | 8.377 | 38.118% | 306.1 | 162.8 | 0.0 |
| 24 | GDN | 227/29/0 | 29 | 246,646,168 | 246,515,992 | 6,185,604,616 | 6,185,652,104 | 47,488 | 26.534% | 29.020% | 8.341 | 38.279% | 313.6 | 166.3 | 0.0 |
| 25 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 6,432,054,176 | 6,432,168,096 | 113,920 | 26.530% | 28.870% | 9.376 | 33.977% | 313.8 | 165.9 | 0.0 |
| 26 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 6,678,503,736 | 6,678,684,088 | 180,352 | 26.511% | 28.910% | 8.853 | 36.086% | 312.8 | 166.5 | 0.0 |
| 27 | QSA | 233/23/0 | 23 | 243,304,220 | 243,309,344 | 6,921,807,956 | 6,921,993,432 | 185,476 | 26.547% | 28.740% | 8.803 | 36.294% | 306.7 | 163.9 | 0.0 |
| 28 | GDN | 227/29/0 | 29 | 246,646,168 | 246,515,992 | 7,168,454,124 | 7,168,509,424 | 55,300 | 26.401% | 28.800% | 8.826 | 36.200% | 312.4 | 166.7 | 0.0 |
| 29 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 7,414,903,684 | 7,415,025,416 | 121,732 | 26.376% | 28.730% | 9.435 | 33.748% | 310.8 | 166.3 | 0.0 |
| 30 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 7,661,353,244 | 7,661,541,408 | 188,164 | 26.383% | 28.740% | 9.373 | 33.990% | 315.0 | 166.3 | 0.0 |
| 31 | QSA | 233/23/0 | 23 | 243,304,220 | 243,309,344 | 7,904,657,464 | 7,904,850,752 | 193,288 | 26.443% | 28.690% | 9.011 | 35.436% | 304.0 | 163.9 | 0.0 |
| 32 | GDN | 227/29/0 | 29 | 246,646,168 | 246,515,992 | 8,151,303,632 | 8,151,366,744 | 63,112 | 26.300% | 28.590% | 8.748 | 36.525% | 317.3 | 165.8 | 0.0 |
| 33 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 8,397,753,192 | 8,397,882,736 | 129,544 | 26.302% | 28.780% | 10.196 | 30.918% | 311.1 | 166.0 | 0.0 |
| 34 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 8,644,202,752 | 8,644,398,728 | 195,976 | 26.332% | 28.590% | 10.035 | 31.494% | 313.7 | 166.4 | 0.0 |
| 35 | QSA | 232/24/0 | 24 | 243,500,828 | 243,309,344 | 8,887,703,580 | 8,887,708,072 | 4,492 | 26.343% | 28.560% | 9.941 | 31.839% | 306.5 | 164.8 | 0.0 |
| 36 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 9,134,153,140 | 9,134,224,064 | 70,924 | 26.176% | 28.360% | 9.463 | 33.638% | 313.7 | 166.8 | 0.0 |
| 37 | GDN | 228/28/0 | 28 | 246,449,560 | 246,515,992 | 9,380,602,700 | 9,380,740,056 | 137,356 | 26.224% | 28.580% | 9.486 | 33.552% | 312.9 | 166.6 | 0.0 |
| 38 | GDN | 227/29/0 | 29 | 246,646,168 | 246,515,992 | 9,627,248,868 | 9,627,256,048 | 7,180 | 26.254% | 28.620% | 9.199 | 34.676% | 315.1 | 166.7 | 0.0 |
| 39 | QSA | 233/23/0 | 23 | 243,304,220 | 243,309,344 | 9,870,553,088 | 9,870,565,392 | 12,304 | 26.348% | 28.580% | 3.830 | 64.341% | 309.8 | 164.5 | 0.0 |

## Step 2 — full Mia-11 showdown and unchanged-engine validation

### Step 2 — full Mia-11 116,007-token Overall showdown

| model | tokens | KL nats/tok | Top-1 agree | quant PPL | ΔPPL% vs teacher | note |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 teacher | 116,007 | 0.000000 | 100.000% | 2.1493 | — | reference |
| Mia v2-12GB | 116,007 | 0.088267 | 93.016% | 2.1266 | -1.058% | baseline |
| Mia v3-12GB | — | unmeasured | unmeasured | unmeasured | — | disk skip: 14.864 GiB free < 40 GiB; ceilings match v2-12GB |
| v121 | 116,007 | 0.084708 | 93.119% | 2.1541 | +0.221% | prior 12GB WELQ |
| v128 | 116,007 | 0.072341 | 93.612% | 2.1404 | -0.416% | Phase 6C |

Context only: v121 + WELQ-Engram-v2 full Mia-11 KL 0.084883 / Top-1 93.145% / PPL 2.1547 (source `exp_opt125/results/step0_v121_engram_full.jsonl`).

### Step 2 — v128 exact ΔKL% / ΔTop-1 pp / PPL / domain wins vs teacher, Mia v2-12GB, v121 (Mia v3-12GB unmeasured disk skip)

| baseline | base KL | v128 KL | ΔKL nats | ΔKL% | base Top1 | v128 Top1 | ΔTop1 pp | base PPL | v128 PPL | ΔPPL% | domain KL wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 teacher | 0.000000 | 0.072341 | +0.072341 | — | 100.000% | 93.612% | -6.388 | 2.1493 | 2.1404 | -0.416% | 0/11 |
| Mia v2-12GB | 0.088267 | 0.072341 | -0.015926 | -18.043% | 93.016% | 93.612% | +0.597 | 2.1266 | 2.1404 | +0.649% | 11/11 |
| v121 | 0.084708 | 0.072341 | -0.012367 | -14.600% | 93.119% | 93.612% | +0.494 | 2.1541 | 2.1404 | -0.636% | 8/11 |
| Mia v3-12GB | unmeasured | 0.072341 | — | — | unmeasured | 93.612% | — | unmeasured | 2.1404 | — | unmeasured |

### Step 2 — 11-domain Mia-11 KL / Top-1 showdown

| domain | tokens | teacher PPL | Mia v2 KL | v121 KL | v128 KL | v128 ΔKL% vs v2 | v128 ΔKL% vs v121 | vs v2 | vs v121 | v128 Top1 | ΔTop1 pp vs v2 | ΔTop1 pp vs v121 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tools (Parallel) | 6,891 | 2.5869 | 0.105772 | 0.104081 | 0.099014 | -6.39% | -4.87% | W | W | 93.905% | +0.842 | +0.624 |
| Tools (Single) | 9,266 | 2.3945 | 0.099739 | 0.091662 | 0.080706 | -19.08% | -11.95% | W | W | 93.697% | +0.173 | -0.216 |
| Code Generation | 12,754 | 1.8344 | 0.042436 | 0.042314 | 0.033948 | -20.00% | -19.77% | W | W | 95.499% | +0.674 | +0.682 |
| Mathematics | 11,109 | 1.7791 | 0.096502 | 0.088298 | 0.050473 | -47.70% | -42.84% | W | W | 96.084% | +1.530 | +1.170 |
| Code Editing | 12,349 | 1.8201 | 0.043307 | 0.042174 | 0.034938 | -19.32% | -17.16% | W | W | 95.441% | +0.445 | +0.632 |
| Tools (Multi-Step) | 9,367 | 1.9384 | 0.052735 | 0.049436 | 0.041507 | -21.29% | -16.04% | W | W | 97.182% | +0.416 | +0.299 |
| General Chat | 9,606 | 2.6141 | 0.106208 | 0.101062 | 0.091156 | -14.17% | -9.80% | W | W | 91.599% | +0.968 | +0.739 |
| Tools (No-Call) | 15,673 | 1.9820 | 0.069961 | 0.059782 | 0.062408 | -10.80% | 4.39% | W | L | 92.790% | +0.070 | -0.115 |
| Multi-Turn Chat | 15,927 | 2.6565 | 0.092080 | 0.082210 | 0.082680 | -10.21% | 0.57% | W | L | 90.902% | +0.490 | -0.132 |
| Agentic Coding | 10,422 | 2.0862 | 0.197408 | 0.218399 | 0.160755 | -18.57% | -26.39% | W | W | 91.652% | +0.902 | +2.101 |
| Short Chat | 2,643 | 3.3723 | 0.114934 | 0.099303 | 0.114269 | -0.58% | 15.07% | W | L | 88.120% | -0.303 | -0.908 |
| **Overall** | 116,007 | 2.1493 | 0.088267 | 0.084708 | 0.072341 | -18.04% | -14.60% | W | W | 93.612% | +0.597 | +0.494 |

### Step 2 — Mia-11 release quality gate (honest; Mia v3-12GB unmeasured per disk rule)

| quality criterion | v128 | baseline / target | status |
| --- | --- | --- | --- |
| Overall KL nats/tok | 0.072341 | <= 0.0760 | PASS |
| KL lower than Mia v2-12GB | 18.043% | >= 13.9% lower (v2 0.088267) | PASS |
| KL lower than v121 | 14.600% | < 0.084708 (v121; v128 0.072341) | PASS |
| Overall Top-1 agreement | 93.612% | >= 93.6% | PASS |
| domain KL wins vs Mia v2-12GB | 11/11 | >= 10/11 (target 11/11) | PASS (target 11/11 met) |
| domain KL wins vs Mia v3-12GB | unmeasured | >= 10/11 if evaluated | N/A: disk skip (<40 GiB) |
| domain KL wins vs v121 | 8/11 | reported | — |
| Phase 6C quality gate (measurable) | — | KL <=0.0760, beats v121+v2, Top1 >=93.6%, wins >=10/11 vs v2 | PASS |

### Step 2 — unchanged exp126 engine vs exact-FP32-decoded v128 reference parity (2 x 64 = 128/128 tokens)

| prompt | prompt tokens | greedy matches | step-0 cos | rel_L2 | max abs | worst-pos cos | worst-pos rel_L2 | all-pos pass | reference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 22 | 64/64 | 1.000002384 | 2.05e-06 | 3.20e-05 | 0.999999702 | 4.24e-06 | PASS | exact-FP32-decoded v128 |
| 1 | 19 | 64/64 | 1.000006557 | 1.84e-06 | 2.60e-05 | 0.999999523 | 2.29e-06 | PASS | exact-FP32-decoded v128 |

### Step 2 — unchanged exp126 engine live single-graph v128 decode (128 generated tokens, heated)

| kv dtype | max_ctx | ctx | load s | graph wall tok/s | graph GPU tok/s | GPU ms/tok | eager wall tok/s | graph-vs-eager maxdiff | pre_step us | peak alloc GiB | peak reserved GiB | dynamic pos/kv | single graph |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 8192 | 128 | 13.9 | 123.32 | 123.97 | 8.067 | 119.24 | 0.0 | 5.75 | 11.133 | 11.158 | yes | 1 |
| bf16 | 8192 | 2048 | 13.9 | 118.45 | 119.06 | 8.399 | 114.18 | 0.0 | 5.90 | 11.228 | 11.256 | yes | 1 |
| bf16 | 8192 | 8192 | 13.9 | 117.45 | 118.04 | 8.472 | 113.18 | 0.0 | 5.87 | 11.536 | 11.551 | yes | 1 |
| fp8 | 32768 | 32768 | 14.04 | 115.99 | 116.59 | 8.577 | 112.23 | 0.0 | 6.69 | 12.140 | 12.168 | yes | 1 |

### Step 2 — chunk=256 chunked-prefill vs decode parity

| chunk | prompt tokens | logits cos | rel_L2 | max abs | argmax | next-32 greedy | prefill s | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 128 | 1.000001192 | 0.000028 | 0.00029 | match | 32/32 | 1.0328 | PASS |

### Step 2 — chunk=256 prefill throughput at 2K/8K

| chunk | tokens | time s | prefill tok/s | peak alloc GiB | peak reserved GiB | >=1500 tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 2048 | 1.2882 | 1589.81 | 11.384 | 11.412 | PASS |
| 256 | 8192 | 5.0522 | 1621.46 | 11.692 | 11.707 | PASS |

### Step 2 — unchanged engine/kernel compile resource audit (0 priv / 0 spills)

| HIP source | compiled functions | compile rc | private / VGPR spills / SGPR spills | SHA256 |
| --- | --- | --- | --- | --- |
| qwen4_decode.hip | 133 | 0 | 0 / 0 / 0 | 4d70e199482b1945 |
| gemv_col256.hip | 298 | 0 | 0 / 0 / 0 | 1f8a99d1a23c2e43 |
| TOTAL | 431 | 0 | 0 / 0 / 0 | — |

### Step 2 — Phase 6C release gate summary (honest; Mia v3-12GB unmeasured per disk rule)

| release criterion | actual | requirement | status |
| --- | --- | --- | --- |
| byte ceilings <= Mia12 | excl 10,896,076,800 / incl 11,277,992,960 / Engram 10,560,236,544 B | <= 10,896,089,104 / <= 11,278,009,364 / <= 10,560,240,920 | PASS |
| integrity 40/40 / bit_error / repack / sidecar | 40/40; bit_error 0.0; repack 410 packed groups; sidecar 0 B | 40/40, 0.0, 410 groups (all packed tensors), 0 | PASS |
| zero leakage cal_bal | 448 windows vs 160 manifest convs; exp_opt127 cal_bal_qwen4 (verified against MANIFEST.json) | all flags true | PASS |
| 0 spills / 0 priv | 431 HIP functions | all 0 / 0 / 0 | PASS |
| exp126 engine unchanged | git diff vs 4a5f6d0 clean | zero edits | PASS |
| exact-FP32 parity | 128/128 greedy; min step-0 cos 1.000002384 | 128/128; cos >= 0.99999 | PASS |
| graph-vs-eager max\|diff\| | 0.0 | == 0.0 | PASS |
| heated graph ctx128 bf16 | 123.32 tok/s | >= 121 tok/s | PASS |
| heated graph ctx2048 bf16 | 118.45 tok/s | >= 117 tok/s | PASS |
| heated graph ctx8192 bf16 | 117.45 tok/s | reported | PASS |
| heated graph ctx32768 fp8 | 115.99 tok/s; peak 12.168 GiB | >= 115 tok/s; release <= 13.0 GiB (Step 2 target <= 12.6 GiB) | PASS |
| prefill chunk=256 2K/8K | 1589.8 tok/s min | >= 1,500 tok/s | PASS |
| prefill vs decode parity chunk=256 | cos 1.000001192; greedy 32/32 | pass | PASS |
| quality Overall KL | 0.072341 | <= 0.0760 | PASS |
| quality KL vs Mia v2-12GB | 18.043% lower | >= 13.9% lower | PASS |
| quality KL vs v121 | 14.600% lower | < 0.084708 | PASS |
| quality Top-1 agreement | 93.612% | >= 93.6% | PASS |
| quality domain KL wins vs v2 | 11/11 | >= 10/11 (target 11/11) | PASS |
| quality vs Mia v3-12GB | unmeasured (disk rule <40 GiB) | compare if evaluated | N/A |
| OVERALL PHASE 6C RELEASE GATE | — | all structural + engine + measurable quality gates | PASS |

## Honest limitations and provenance

- All Markdown tables above are generated programmatically by `exp_opt/exp_opt128/scripts/make_tables128.py` from `exp_opt/exp_opt128/results/*.jsonl` only, with exact Markdown cell-parity parsing and assertions on `bit_error == 0.0`, exact byte budgets `<= Mia 12GB`, zero calibration leakage, 0 spills/priv and protected MD5/snapshots/engine-unchanged.
- Honest baseline limitation: Mia v3-12GB was not downloaded or scored because free disk was 14.864 GiB (< 40 GiB threshold); no local copy existed. Its metadata ceilings match Mia v2-12GB, and the release comparison is cleanly against the measured Mia v2-12GB full-eval baseline (KL 0.088267 / Top-1 93.016%). v3-12GB live speed and KL remain unmeasured.
- Step 0.1 disk free at check: 15,960,449,024 B; threshold 42,949,672,960 B.
- `cal_bal_qwen4` was reused from exp127 with SHA256 re-assertion against `MANIFEST.json`; model weights were quantized on the 800,000-token equal 4-bucket calibration set with min-max fairness and `H_seq = 0.80 H_q + 0.20 H_t`.
- Repack count is structural: 410 packed-group checks = 250 spine WELQ tensors + 160 expert groups (40 layers x 2 directions x 2 rate classes: 2.0 and 2.5 bpw; no 3.0-bpw group exists in C3). exp127's 490 included 80 extra 3.0-bpw group checks; every packed tensor in v128 is repacked and equal.
- Honest gate outcome: quality release gate **PASS**; engine/structural gates **PASS**; Phase 6C overall release verdict **ALL-GREEN PASS**. See the release gate table for exact numeric margins.
- Protected assets unchanged: v113 MD5 `92dadb945c5f714ed405a3332179406d`, v95 MD5 `d61571d4b6bd044944ffb57624b7d65d`; v127/v125/v121/v118/v123 snapshots unchanged; `welq/engine/qwen4_engine.py` and engine kernels byte-identical to exp126 commit `4a5f6d0` (zero edits).
- Repro scripts: `step0_mia_v3_12gb128.py`, `step0_l25_prep128.py`, `step0_eval_l25_128.py`, `step0_lock128.py`, `build_layers128.py`, `finalize_ckpt128.py`, `eval_packed_v128.py`, `step2_engine_parity128.py`, `step2_engine_bench128.py`, `step2_prefill128.py`, `audit_kernels128.py`, `protected_md5_128.py`, `collect_refs128.py`, `make_tables128.py`, plus shared `common128.py`, `stream128.py`, `decode_v2_128.py`.
