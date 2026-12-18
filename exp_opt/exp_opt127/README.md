# exp_opt127 — Phase 6B: fairness-calibrated 4-bucket calibration, L25 fairness lock, 40-layer `welq_qwen4_35b_16gb_v127`, full Mia-11 showdown and unchanged-engine validation

**Status (honest):** v127 full 116,007-token Mia-11 KL **0.047503**, Top-1 **94.962%**, PPL **2.1311**; vs Mia v2-16GB KL lower by **18.361%** (ΔTop-1 +0.496 pp) and vs Mia v3-16GB lower by **21.336%** (ΔTop-1 +0.684 pp), with domain KL wins **11/11 vs v2** and **11/11 vs v3** (7/11 vs v125). L25 fairness lock: **B2_Fair_25dem** (`B2_Fair_25dem`: 25 demoted 2.0 / 178 2.5 / 53 3.0 at L25) at J_bal **0.064086** vs v125 L25 **0.064520** and Mia v2-16GB L25 **0.063889**, max RMS 28.75%, bit_error 0.0. Integrity: 40/40 layers, `bit_error_max=0.0`, 490 repack checks, sidecar 0, GPU text excl lm_head 12,909,342,720 B <= 12,909,355,024, incl 13,291,258,880 B <= 13,291,275,284, Engram 10,560,236,544 B <= 10,560,240,920, zero leakage. Unchanged exp126 engine: **128/128** exact-FP32 greedy parity, step-0 cos 1.000000596, graph-vs-eager maxdiff 0.0, heated graph **120.90 / 116.58 / 115.03 tok/s** at ctx128/2048/8192 bf16 and **114.61 tok/s** at ctx32768 fp8 (peak 14.043 GiB), chunk=256 prefill **1566.4 tok/s min** at 2K/8K, 431 HIP functions 0 priv/spills. **Overall release verdict: ALL-GREEN PASS.**

## Step 0 — v125 routing audit, zero-leakage 4-bucket cal_bal_qwen4, fairness L25 lock

### Step 0.1 — v125 routed expert weight-mass audit (160 MANIFEST conversations; Code+Math 82,844 tokens vs Chat+Tools 132,218 tokens)

| layer | type | experts 2.0/2.5/3.0 | Code+Math mass % 2.0 | Code+Math % 2.5 | Code+Math % 3.0 | Chat+Tools mass % 2.0 | Chat+Tools % 2.5 | Chat+Tools % 3.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | GDN | 51/126/79 | 8.250 | 45.312 | 46.438 | 2.949 | 32.378 | 64.673 |
| 10 | GDN | 51/126/79 | 20.463 | 50.053 | 29.483 | 4.505 | 35.504 | 59.991 |
| 20 | GDN | 51/125/80 | 18.402 | 55.779 | 25.818 | 3.977 | 37.225 | 58.798 |
| 25 | GDN | 51/126/79 | 14.751 | 49.841 | 35.407 | 2.883 | 32.090 | 65.027 |
| 30 | GDN | 51/126/79 | 6.232 | 56.393 | 37.376 | 1.388 | 31.329 | 67.283 |
| 35 | QSA | 51/130/75 | 5.036 | 49.381 | 45.583 | 1.607 | 37.930 | 60.463 |

Weight mass is the sum of top-8 router weights received by experts in each v125 rate class (51 demoted 2.0-bpw / 2.5-bpw / 3.0-bpw per layer), normalized within each domain group. The 2.0-bpw experts carry 6.2–20.5% of Code+Math routing mass but only 1.4–4.5% of Chat+Tools mass at these layers, motivating the fairness-weighted allocation audited in Step 0.3.

### Step 0.2 — cal_bal_qwen4 4 equal-token buckets (official Qwen4 chat template)

| bucket | windows | valid tokens | length range | public sources |
| --- | --- | --- | --- | --- |
| B1 / B1_code_diffs_agentic | 64 | 200,000 | 2048–4073 | swe_agentic_diffs, selfoss_python, codealpaca_python, codealpaca_cpp, codealpaca_js, codealpaca_other, codealpaca_rust |
| B2 / B2_math_formal | 128 | 200,000 | 1026–2048 | gsm8k_math |
| B3 / B3_tools_json | 128 | 200,000 | 1046–2047 | glaive_multistep, glaive_parallel_merged, glaive_nocall |
| B4 / B4_web_multiturn_chat | 128 | 200,000 | 1029–2039 | web_c4, web_fineweb, web_wt2, ultrachat_multiturn, alpaca_chat, dolly_chat |

### Step 0.2 — cal_bal_qwen4 source composition (all sequences from public datasets)

| bucket | source | source rows used | stream tokens | windows | window tokens | notes |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | swe_agentic_diffs | 68 | 79,096 | 20 | 62,631 | — |
| B1 | selfoss_python | 142 | 43,894 | 8 | 27,463 | — |
| B1 | codealpaca_python | 334 | 38,136 | 12 | 33,967 | — |
| B1 | codealpaca_cpp | 188 | 30,424 | 8 | 26,247 | — |
| B1 | codealpaca_js | 282 | 30,830 | 8 | 26,692 | — |
| B1 | codealpaca_other | 270 | 25,072 | 7 | 20,952 | — |
| B1 | codealpaca_rust | 5 | 6,696 | 1 | 2,048 | repeat x11 |
| B2 | gsm8k_math | 1,060 | 216,467 | 128 | 200,000 | — |
| B3 | glaive_multistep | 423 | 142,768 | 80 | 126,180 | cats multistep:423 |
| B3 | glaive_parallel_merged | 132 | 40,400 | 16 | 23,650 | merged 132 pairs (rejected 1531) |
| B3 | glaive_nocall | 92 | 66,788 | 32 | 50,170 | cats nocall:92 |
| B4 | web_c4 | 17 | 44,017 | 24 | 38,459 | — |
| B4 | web_fineweb | 9 | 24,317 | 12 | 19,840 | — |
| B4 | web_wt2 | 8 | 22,257 | 12 | 16,796 | — |
| B4 | ultrachat_multiturn | 76 | 85,475 | 44 | 68,600 | — |
| B4 | alpaca_chat | 507 | 47,003 | 20 | 30,508 | — |
| B4 | dolly_chat | 217 | 42,291 | 16 | 25,797 | — |

### Step 0.2 — cal_bal_qwen4 dataset manifest (IDs / splits / revisions / SHA256 hashes)

| source key | dataset_id | config | split | revision | local cache file SHA256 |
| --- | --- | --- | --- | --- | --- |
| alpaca_chat | tatsu-lab/alpaca | None | train | dce01c9b08f87459cf36a430d809084718273017 | 2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419 |
| codealpaca | sahil2801/CodeAlpaca-20k | None | train | 152bb5e9a29651266b018106053980070a0521a1 | — |
| dolly_chat | databricks/databricks-dolly-15k | None | train | bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a | 2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec |
| glaive_tools | glaiveai/glaive-function-calling-v2 | None | train | e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac | — |
| gsm8k_math | openai/gsm8k | main | train | 740312add88f781978c0658806c59bc2815b9866 | — |
| selfoss_python | bigcode/self-oss-instruct-sc2-exec-filter-50k | None | train | 356bb069eee815daa6e23e9a282eeefe1490ad44 | — |
| swe_agentic_diffs | princeton-nlp/SWE-bench_Lite | None | test | 6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2 | — |
| ultrachat_multiturn | HuggingFaceH4/ultrachat_200k | None | train_sft | 8049631c405ae6576f93f445c6b8166f76f5505a | — |
| web_c4 | allenai/c4 | en | train | 1588ec454efa1a09f29cd18ddd04fe05fc8653a2 | f93ec238c5f7a6a2d1bd67377568af121d988ae315f0e8c14dc53dad66a087b7 |
| web_fineweb | HuggingFaceFW/fineweb-edu | sample-10BT | train | 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 | e5fd26b32f7836853cb9362c058de928aa3ffb4c68b67acb32be4b6d42d846b0 |
| web_wt2 | Salesforce/wikitext | wikitext-2-raw-v1 | train | b08601e04326c79dfdd32d625aee71d232d685c3 | e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7 |

### Step 0.2 — cal_bal_qwen4 strict zero-leakage assertions

| zero-leakage check | scope / value | status |
| --- | --- | --- |
| manifest conversations compared | 160 MANIFEST conversations | — |
| SHA256 prompt-hash disjointness | 448 window hashes; manifest sha256 8a43b3edbbad552f… | PASS |
| source-row SHA256 disjointness | 3,791 unique used source rows | PASS |
| normalized 64-char substring/n-gram exclusion | every 64-char sliding window in all 448 windows checked against all 160 normalized manifest conversations | PASS |
| normalized containment exclusion | whole-text containment checked for all 448 windows | PASS |
| window prompt/text hash digest | 1333ca4d74a003bb… / 17773ffc9eec9b20… | — |
| cal_bal manifest file SHA256 | 000ced480aa8ebb440a7dadfb204b8804c2f0de1713932f3af27c0050800ae0b | — |
| Qwen4 official chat template tokenizer SHA256 | acfb8b5f1aefe5b6… | — |
| compact Engram tables for cal_bal | unique rows 4,249,185; BF16 1,087,791,488 B sha bb4819a1fa4a…; V2 1,087,791,488 B sha ea6e328c1e97… | PASS |

Compact cal_bal Engram tables: 4,249,185 unique layer-1 n-gram rows (BF16 table 1,087,791,488 B; WELQ-Engram-v2 decoded table 1,087,791,488 B; L=5 LUT=1024 T=64 full wrap; encode 7.90 s / decode 0.23 s).

### Step 0.3 — L25 Hessian capture, fairness score and 4.0-bpw spine

| item | value |
| --- | --- |
| cal_bal batches / valid / padded tokens | 89 / 800,000 / 811,371 |
| bucket valid tokens / weight | 200000 x4 / 0.25 each |
| H_seq blend / equal bucket weighting | 0.80 H_q + 0.20 H_t; 0.25*(H_B1+H_B2+H_B3+H_B4) |
| spine | 4.0 bpw TB_circ L=8 LUT=1024 P2B16 gamma [0.35,0.06], 36,732,312 B, wall 37.62 s, max RMS 7.43% |
| H_t / H_q capture wall | 29.6 s / 25.9 s |
| fairness score p_fair mean / min / max | 0.00626 / 0.00005 / 0.06497 |
| L25 hard budget | 296,781,208 B (all 3 candidates exact stored/slack 0) |
| codec | 2.0: L=10 LUT=128; 2.5: L=9 LUT=1024; 3.0: L=8 LUT=1024; spine 4.0: L=8 LUT=1024; 32-step TB_circ |

### Step 0.3 — L25 fairness candidates (all exact 296,781,208 B; bit_error 0.0)

| candidate | 2.0/2.5/3.0 | units | stored B | L25 budget B | mean RMS% | max RMS% | hidden SQNR dB | hidden RMS% | quant wall s | bit_error | cand md5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1_Fair_51dem | 51/126/79 | 284 | 296,781,208 | 296,781,208 | 19.428% | 28.800% | 9.6573 | 32.895% | 145.15 | 0.0 | 6ad7c8f45c83… |
| B2_Fair_25dem | 25/178/53 | 284 | 296,781,208 | 296,781,208 | 19.202% | 28.750% | 9.6566 | 32.898% | 157.66 | 0.0 | 1ff654d44303… |
| B3_Fair_12dem | 12/204/40 | 284 | 296,781,208 | 296,781,208 | 19.090% | 28.590% | 9.6560 | 32.900% | 164.70 | 0.0 | ad65811832a9… |

### Step 0.3 — L25 bake-off on Mia-11 smoke (15,766 tokens) and 20-conv Code+Math Probe

| model (L25 swapped) | mix | smoke KL | Code+Math KL | J_bal | smoke Top1% | Code+Math Top1% | smoke PPL | Code+Math PPL | stored B | max RMS% | hidden SQNR dB | bit_error | lock |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1_Fair_51dem | 51/126/79 | 0.059225 | 0.069101 | 0.064163 | 94.900 | 94.878 | 2.1621 | 1.8983 | 296,781,208 | 28.80% | 9.6573 | 0.0 | PASS |
| B2_Fair_25dem | 25/178/53 | 0.059275 | 0.068897 | 0.064086 | 94.742 | 94.731 | 2.1619 | 1.8982 | 296,781,208 | 28.75% | 9.6566 | 0.0 | PASS |
| B3_Fair_12dem | 12/204/40 | 0.059540 | 0.068877 | 0.064209 | 94.812 | 94.744 | 2.1604 | 1.8988 | 296,781,208 | 28.59% | 9.6560 | 0.0 | PASS |
| v125_L25 | 51/126/79 (v125) | 0.059515 | 0.069525 | 0.064520 | 94.869 | 94.782 | 2.1657 | 1.9004 | 296,781,208 | 28.88% | — | 0.0 | baseline |
| Mia_v2_16GB_L25 | Mia v2 L25 | 0.058765 | 0.069013 | 0.063889 | 94.767 | 94.827 | 2.1579 | 1.9006 | — | — | — | — | reference |

### Step 0.3 — L25 hard lock

| lock item | value |
| --- | --- |
| hard rule | J_bal < v125 L25 AND code_math_KL < v125 L25 AND max RMS <= 30.0% AND bit_error == 0.0 |
| v125 L25 J_bal / code_math_KL | 0.064520 / 0.069525 |
| Mia v2-16GB L25 J_bal / code_math_KL | 0.063889 / 0.069013 |
| locked winner | B2_Fair_25dem (B2_Fair_25dem) |
| winner J_bal / code_math_KL | 0.064086 / 0.068897 |
| ΔJ_bal vs v125 L25 / vs Mia v2 L25 | -0.000434 / +0.000197 |
| winner stored bytes / max RMS% / bit_error | 296,781,208 / 28.75% / 0.0 |
| outcome | locked |

## Step 1 — 40-layer v127 build, byte ceilings, integrity and zero leakage

### Step 1 — exact byte ceilings and shared assets

| item | actual bytes | ceiling / budget | headroom | status |
| --- | --- | --- | --- | --- |
| GPU text excl lm_head | 12,909,342,720 | 12,909,355,024 | 12,304 | PASS |
| GPU text incl lm_head | 13,291,258,880 | 13,291,275,284 | 16,404 | PASS |
| lm_head INT6 (hardlink v121) | 381,916,160 | 381,920,260 | 4,100 | PASS |
| Engram V2 full (hardlink exp124) | 10,560,236,544 | 10,560,240,920 | 4,376 | PASS |
| 40 layers stored vs Mia16 budgets | 11,883,819,008 | 11,883,831,312 | 12,304 | PASS |

### Step 1 — disk-reload integrity / bit-mix / leakage summary

| item | value |
| --- | --- |
| layers verified / bit_error | 40/40; bit_error_max 0.0; all zero True |
| repack checks / tensors / sidecars | 490 / 1,129 / 0 B |
| rate totals 2.0 / 2.5 / 2.75 / 3.0 | 1000 / 7160 / 0 / 2080 |
| layer final slack | 12,304 |
| Engram V2 sha256 | 6e2b13a51db6e9aa534b2d930d5c28b402c33470aa1d41f0192e2d837dec99b7 |
| source calibration / recipe | cal_bal_qwen4 800,000 tokens (4 x 200,000); B2_Fair_25dem |
| build total wall sum | 12182.6 s |
| verify wall s | 188.30 |

### Step 1 — zero-leakage and protected-asset verification

| integrity / leakage check | value | status |
| --- | --- | --- |
| layers reloaded from disk | 40/40 | PASS |
| bit_error == 0.0 | 100% of spine+expert tensors; bit_error_max 0.0 | PASS |
| pack/repack word equality checks | 490 checks | PASS |
| zero sidecars | 0 B; delta_scale_sidecar.json absent | PASS |
| cal_bal zero leakage recheck | 448 windows, 160 manifest convs, 3,796 source rows; prompt_hash=True, row_hash=True, 64-char=True, manifest_zero=True | PASS |
| cal_bal manifest SHA256 match | 8a43b3edbbad552f… | PASS |
| protected v113/v95 MD5 | 92dadb945c5f… / d61571d4b6bd… | PASS |
| protected v125/v121/v118/v123 snapshots | 47 / 48 / 48 / 48 files unchanged | PASS |

### Step 1 — 40-layer v127 build log (locked B* fairness recipe, cal_bal_qwen4 800,000 tokens)

| L | type | 2.0/2.5/3.0 | units | stored B | Mia16 budget B | cum stored B | cum Mia B | carry B | mean RMS% | max RMS% | hidden SQNR dB | hidden RMS% | wall s | expert core s | bit_err |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 296,781,208 | 296,847,640 | 66,432 | 19.256% | 28.690% | 27.084 | 4.424% | 302.4 | 155.2 | 0.0 |
| 1 | GDN | 25/178/53 | 284 | 338,839,216 | 338,839,832 | 635,620,424 | 635,687,472 | 67,048 | 19.282% | 28.990% | 26.730 | 4.608% | 320.7 | 155.2 | 0.0 |
| 2 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 932,401,632 | 932,535,112 | 133,480 | 19.268% | 29.220% | 25.763 | 5.150% | 304.9 | 155.1 | 0.0 |
| 3 | QSA | 25/183/48 | 279 | 293,635,868 | 293,640,992 | 1,226,037,500 | 1,226,176,104 | 138,604 | 19.251% | 29.160% | 24.677 | 5.837% | 302.2 | 156.5 | 0.0 |
| 4 | GDN | 25/177/54 | 285 | 296,977,816 | 296,847,640 | 1,523,015,316 | 1,523,023,744 | 8,428 | 19.226% | 28.740% | 23.636 | 6.580% | 302.6 | 154.9 | 0.0 |
| 5 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 1,819,796,524 | 1,819,871,384 | 74,860 | 19.218% | 28.980% | 23.152 | 6.957% | 305.0 | 155.2 | 0.0 |
| 6 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 2,116,577,732 | 2,116,719,024 | 141,292 | 19.184% | 28.630% | 22.902 | 7.160% | 302.8 | 155.2 | 0.0 |
| 7 | QSA | 25/183/48 | 279 | 293,635,868 | 293,640,992 | 2,410,213,600 | 2,410,360,016 | 146,416 | 19.222% | 28.830% | 22.594 | 7.419% | 301.1 | 156.5 | 0.0 |
| 8 | GDN | 25/177/54 | 285 | 296,977,816 | 296,847,640 | 2,707,191,416 | 2,707,207,656 | 16,240 | 19.176% | 28.810% | 22.213 | 7.751% | 305.6 | 155.0 | 0.0 |
| 9 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 3,003,972,624 | 3,004,055,296 | 82,672 | 19.187% | 28.860% | 21.556 | 8.360% | 306.2 | 155.2 | 0.0 |
| 10 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 3,300,753,832 | 3,300,902,936 | 149,104 | 19.189% | 28.820% | 21.204 | 8.706% | 304.2 | 155.2 | 0.0 |
| 11 | QSA | 25/183/48 | 279 | 293,635,868 | 293,640,992 | 3,594,389,700 | 3,594,543,928 | 154,228 | 19.223% | 28.810% | 19.952 | 10.056% | 301.2 | 156.4 | 0.0 |
| 12 | GDN | 25/177/54 | 285 | 296,977,816 | 296,847,640 | 3,891,367,516 | 3,891,391,568 | 24,052 | 19.141% | 28.810% | 18.432 | 11.978% | 306.8 | 154.9 | 0.0 |
| 13 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 4,188,148,724 | 4,188,239,208 | 90,484 | 19.146% | 28.710% | 16.625 | 14.748% | 306.0 | 155.4 | 0.0 |
| 14 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 4,484,929,932 | 4,485,086,848 | 156,916 | 19.262% | 28.780% | 18.788 | 11.498% | 306.0 | 155.7 | 0.0 |
| 15 | QSA | 25/183/48 | 279 | 293,635,868 | 293,640,992 | 4,778,565,800 | 4,778,727,840 | 162,040 | 19.234% | 28.720% | 18.079 | 12.476% | 299.1 | 156.4 | 0.0 |
| 16 | GDN | 25/177/54 | 285 | 296,977,816 | 296,847,640 | 5,075,543,616 | 5,075,575,480 | 31,864 | 19.111% | 28.640% | 16.883 | 14.318% | 307.3 | 154.8 | 0.0 |
| 17 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 5,372,324,824 | 5,372,423,120 | 98,296 | 19.165% | 28.780% | 14.282 | 19.315% | 305.1 | 155.1 | 0.0 |
| 18 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 5,669,106,032 | 5,669,270,760 | 164,728 | 19.182% | 28.780% | 14.091 | 19.746% | 305.7 | 155.1 | 0.0 |
| 19 | QSA | 25/183/48 | 279 | 293,635,868 | 293,640,992 | 5,962,741,900 | 5,962,911,752 | 169,852 | 19.236% | 28.740% | 13.665 | 20.738% | 297.7 | 156.3 | 0.0 |
| 20 | GDN | 25/177/54 | 285 | 296,977,816 | 296,847,640 | 6,259,719,716 | 6,259,759,392 | 39,676 | 19.167% | 28.730% | 13.123 | 22.074% | 305.7 | 154.8 | 0.0 |
| 21 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 6,556,500,924 | 6,556,607,032 | 106,108 | 19.188% | 28.730% | 11.766 | 25.806% | 307.6 | 155.1 | 0.0 |
| 22 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 6,853,282,132 | 6,853,454,672 | 172,540 | 19.226% | 28.820% | 10.564 | 29.636% | 306.6 | 155.1 | 0.0 |
| 23 | QSA | 25/183/48 | 279 | 293,635,868 | 293,640,992 | 7,146,918,000 | 7,147,095,664 | 177,664 | 19.235% | 28.720% | 9.421 | 33.804% | 302.0 | 156.3 | 0.0 |
| 24 | GDN | 25/177/54 | 285 | 296,977,816 | 296,847,640 | 7,443,895,816 | 7,443,943,304 | 47,488 | 19.210% | 28.900% | 9.384 | 33.947% | 306.4 | 154.7 | 0.0 |
| 25 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 7,740,677,024 | 7,740,790,944 | 113,920 | 19.206% | 28.750% | 10.381 | 30.265% | 306.4 | 155.1 | 0.0 |
| 26 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 8,037,458,232 | 8,037,638,584 | 180,352 | 19.187% | 28.780% | 9.777 | 32.447% | 308.4 | 155.2 | 0.0 |
| 27 | QSA | 25/183/48 | 279 | 293,635,868 | 293,640,992 | 8,331,094,100 | 8,331,279,576 | 185,476 | 19.222% | 28.650% | 9.727 | 32.631% | 301.4 | 156.2 | 0.0 |
| 28 | GDN | 25/177/54 | 285 | 296,977,816 | 296,847,640 | 8,628,071,916 | 8,628,127,216 | 55,300 | 19.108% | 28.490% | 9.749 | 32.550% | 303.7 | 154.8 | 0.0 |
| 29 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 8,924,853,124 | 8,924,974,856 | 121,732 | 19.082% | 28.430% | 10.355 | 30.357% | 305.4 | 155.1 | 0.0 |
| 30 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 9,221,634,332 | 9,221,822,496 | 188,164 | 19.089% | 28.470% | 10.294 | 30.571% | 305.1 | 155.1 | 0.0 |
| 31 | QSA | 25/183/48 | 279 | 293,635,868 | 293,640,992 | 9,515,270,200 | 9,515,463,488 | 193,288 | 19.138% | 28.480% | 9.883 | 32.053% | 299.7 | 156.2 | 0.0 |
| 32 | GDN | 25/177/54 | 285 | 296,977,816 | 296,847,640 | 9,812,248,016 | 9,812,311,128 | 63,112 | 19.036% | 28.390% | 8.483 | 37.656% | 303.8 | 154.7 | 0.0 |
| 33 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 10,109,029,224 | 10,109,158,768 | 129,544 | 19.031% | 28.310% | 10.213 | 30.855% | 305.6 | 154.9 | 0.0 |
| 34 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 10,405,810,432 | 10,406,006,408 | 195,976 | 19.057% | 28.200% | 10.100 | 31.259% | 304.9 | 154.8 | 0.0 |
| 35 | QSA | 25/182/49 | 280 | 293,832,476 | 293,640,992 | 10,699,642,908 | 10,699,647,400 | 4,492 | 19.063% | 28.330% | 10.045 | 31.461% | 299.9 | 155.8 | 0.0 |
| 36 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 10,996,424,116 | 10,996,495,040 | 70,924 | 18.950% | 28.100% | 9.800 | 32.360% | 308.4 | 154.8 | 0.0 |
| 37 | GDN | 25/178/53 | 284 | 296,781,208 | 296,847,640 | 11,293,205,324 | 11,293,342,680 | 137,356 | 18.994% | 28.220% | 9.859 | 32.139% | 303.0 | 155.0 | 0.0 |
| 38 | GDN | 25/177/54 | 285 | 296,977,816 | 296,847,640 | 11,590,183,140 | 11,590,190,320 | 7,180 | 19.004% | 28.020% | 9.679 | 32.815% | 303.9 | 154.7 | 0.0 |
| 39 | QSA | 25/183/48 | 279 | 293,635,868 | 293,640,992 | 11,883,819,008 | 11,883,831,312 | 12,304 | 19.073% | 28.460% | 4.332 | 60.731% | 302.2 | 156.2 | 0.0 |

### Protected checkpoints / unchanged engine

| protected asset | value / MD5 | state |
| --- | --- | --- |
| welq_col256_v113.pt | 92dadb945c5f714ed405a3332179406d | unchanged |
| welq_sphere_v95.pt | d61571d4b6bd044944ffb57624b7d65d | unchanged |
| v125 snapshot (exp126 ref) | 47 files, 23,852,612,786 B | unchanged |
| v121 snapshot | 48 files, 9,880,105,810 B | unchanged |
| v118 snapshot | 48 files, 9,878,130,047 B | unchanged |
| v123 snapshot | 48 files, 11,893,312,491 B | unchanged |
| exp126 engine + HIP sources vs commit 4a5f6d0 | git diff --quiet all 6 engine/kernel/CLI paths | unchanged |

## Step 2 — full Mia-11 showdown and unchanged-engine validation

### Step 2 — full 116,007-token Mia-11 overall table (BF16 teacher, Mia v2/v3-16GB, v125, v127)

| model | assistant tokens | KL nats/tok | Top-1 agree | quant PPL | ΔPPL% vs teacher |
| --- | --- | --- | --- | --- | --- |
| BF16 teacher (Qwen4-35B-A3B) | 116,007 | 0.000000 | 100.000% | 2.1493 | +0.000% |
| Mia EXL3 v2-16GB | 116,007 | 0.058186 | 94.466% | 2.1519 | +0.122% |
| Mia EXL3 v3-16GB | 116,007 | 0.060386 | 94.278% | 2.1407 | -0.403% |
| WELQ v125 | 116,007 | 0.057042 | 94.576% | 2.1468 | -0.118% |
| **WELQ v127** | 116,007 | 0.047503 | 94.962% | 2.1311 | -0.849% |

### Step 2 — v127 exact ΔKL% / ΔTop-1 pp / PPL / domain wins vs Mia v2-16GB, Mia v3-16GB and v125

| baseline | base KL | v127 KL | ΔKL nats | ΔKL% | base Top1 | v127 Top1 | ΔTop1 pp | base PPL | v127 PPL | ΔPPL% | domain KL wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mia v2-16GB | 0.058186 | 0.047503 | -0.010684 | -18.361% | 94.466% | 94.962% | +0.496 | 2.1519 | 2.1311 | -0.969% | 11/11 |
| Mia v3-16GB | 0.060386 | 0.047503 | -0.012884 | -21.336% | 94.278% | 94.962% | +0.684 | 2.1407 | 2.1311 | -0.447% | 11/11 |
| WELQ v125 | 0.057042 | 0.047503 | -0.009539 | -16.723% | 94.576% | 94.962% | +0.385 | 2.1468 | 2.1311 | -0.732% | 7/11 |
| BF16 teacher (KL=0) | 0.000000 | 0.047503 | +0.047503 | — | 100.000% | 94.962% | -5.038 | 2.1493 | 2.1311 | -0.849% | — |

### Step 2 — 11-domain Mia-11 KL / Top-1 showdown

| domain | tokens | teacher PPL | Mia v2 KL | Mia v3 KL | v125 KL | v127 KL | v127 ΔKL% vs v2 | v127 ΔKL% vs v3 | vs v2 | vs v3 | vs v125 | v127 Top1 | ΔTop1 pp vs v2 | ΔTop1 pp vs v3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tools (Parallel) | 6,891 | 2.5869 | 0.095612 | 0.101580 | 0.083210 | 0.074372 | -22.22% | -26.78% | W | W | W | 94.660% | +0.508 | +1.074 |
| Tools (Single) | 9,266 | 2.3945 | 0.078072 | 0.078953 | 0.076097 | 0.068483 | -12.28% | -13.26% | W | W | W | 94.626% | +0.442 | +0.367 |
| Code Generation | 12,754 | 1.8344 | 0.024801 | 0.024373 | 0.027535 | 0.022123 | -10.80% | -9.23% | W | W | W | 96.456% | +0.416 | +0.447 |
| Mathematics | 11,109 | 1.7791 | 0.063693 | 0.071353 | 0.070008 | 0.040954 | -35.70% | -42.60% | W | W | W | 96.480% | +0.918 | +0.963 |
| Code Editing | 12,349 | 1.8201 | 0.025159 | 0.025859 | 0.031016 | 0.022598 | -10.18% | -12.61% | W | W | W | 96.348% | +0.478 | +0.729 |
| Tools (Multi-Step) | 9,367 | 1.9384 | 0.042886 | 0.045876 | 0.042205 | 0.039250 | -8.48% | -14.44% | W | W | W | 96.989% | -0.235 | +0.160 |
| General Chat | 9,606 | 2.6141 | 0.069448 | 0.070008 | 0.052896 | 0.054252 | -21.88% | -22.51% | W | W | L | 93.504% | +1.051 | +0.989 |
| Tools (No-Call) | 15,673 | 1.9820 | 0.041630 | 0.040536 | 0.034015 | 0.034232 | -17.77% | -15.55% | W | W | L | 94.794% | +0.440 | +0.402 |
| Multi-Turn Chat | 15,927 | 2.6565 | 0.049364 | 0.053267 | 0.039113 | 0.043194 | -12.50% | -18.91% | W | W | L | 93.445% | +0.220 | +0.684 |
| Agentic Coding | 10,422 | 2.0862 | 0.129164 | 0.132655 | 0.156155 | 0.104956 | -18.74% | -20.88% | W | W | W | 93.341% | +0.873 | +1.247 |
| Short Chat | 2,643 | 3.3723 | 0.067915 | 0.069008 | 0.052912 | 0.053076 | -21.85% | -23.09% | W | W | L | 91.487% | +0.416 | +0.719 |
| **Overall** | 116,007 | 2.1493 | 0.058186 | 0.060386 | 0.057042 | 0.047503 | -18.36% | -21.34% | W | W | W | 94.962% | +0.496 | +0.684 |

### Step 2 — Mia-11 release quality gate (honest)

| quality criterion | v127 | baseline / target | status |
| --- | --- | --- | --- |
| Overall KL nats/tok | 0.047503 | <= 0.0545 | PASS |
| KL lower than Mia v2-16GB | 18.361% | >= 6.0% lower (v2 0.058186) | PASS |
| KL lower than Mia v3-16GB | 21.336% | >= 9.7% lower (v3 0.060386) | PASS |
| Overall Top-1 agreement | 94.962% | >= 94.7% | PASS |
| domain KL wins vs Mia v2 / v3 | 11/11 vs v2; 11/11 vs v3 | >= 9/11 vs both | PASS |
| Phase 6B target KL / domain wins | 0.047503 / 11/11 | <= 0.0540 / >= 10-11 of 11 | PASS |
| Quality release gate | — | all four above | PASS |

### Step 2 — unchanged exp126 engine vs exact-FP32-decoded v127 reference parity (2 x 64 = 128/128 tokens)

| prompt | prompt tokens | greedy matches | step-0 cos | rel_L2 | max abs | worst-pos cos | worst-pos rel_L2 | all-pos pass | reference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 22 | 64/64 | 1.000000596 | 2.21e-06 | 3.50e-05 | 1.000000000 | 4.70e-06 | PASS | exact-FP32-decoded v127 |
| 1 | 19 | 64/64 | 1.000001788 | 1.55e-06 | 2.20e-05 | 0.999999523 | 5.19e-06 | PASS | exact-FP32-decoded v127 |

### Step 2 — unchanged exp126 engine live single-graph v127 decode (128 generated tokens, heated)

| kv dtype | max_ctx | ctx | load s | graph wall tok/s | graph GPU tok/s | GPU ms/tok | eager wall tok/s | graph-vs-eager maxdiff | pre_step us | peak alloc GiB | peak reserved GiB | dynamic pos/kv | single graph |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 8192 | 128 | 13.5 | 120.90 | 121.52 | 8.229 | 117.66 | 0.0 | 5.61 | 13.008 | 13.033 | yes | 1 |
| bf16 | 8192 | 2048 | 13.5 | 116.58 | 117.18 | 8.534 | 112.87 | 0.0 | 6.27 | 13.103 | 13.131 | yes | 1 |
| bf16 | 8192 | 8192 | 13.5 | 115.03 | 115.59 | 8.651 | 111.56 | 0.0 | 5.21 | 13.411 | 13.426 | yes | 1 |
| fp8 | 32768 | 32768 | 14.7 | 114.61 | 115.17 | 8.683 | 111.09 | 0.0 | 5.46 | 14.015 | 14.043 | yes | 1 |

### Step 2 — chunk=256 chunked-prefill vs decode parity

| chunk | prompt tokens | logits cos | rel_L2 | max abs | argmax | next-32 greedy | prefill s | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 128 | 1.000002861 | 0.000044 | 0.00040 | match | 32/32 | 1.0250 | PASS |

### Step 2 — chunk=256 prefill throughput at 2K/8K

| chunk | tokens | time s | prefill tok/s | peak alloc GiB | peak reserved GiB | >=1500 tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 2048 | 1.3074 | 1566.44 | 13.259 | 13.287 | PASS |
| 256 | 8192 | 5.0828 | 1611.71 | 13.567 | 13.582 | PASS |

### Step 2 — unchanged engine/kernel compile resource audit (0 priv / 0 spills)

| HIP source | compiled functions | compile rc | private / VGPR spills / SGPR spills | SHA256 |
| --- | --- | --- | --- | --- |
| qwen4_decode.hip | 133 | 0 | 0 / 0 / 0 | 4d70e199482b1945 |
| gemv_col256.hip | 298 | 0 | 0 / 0 / 0 | 1f8a99d1a23c2e43 |
| TOTAL | 431 | 0 | 0 / 0 / 0 | — |

### Step 2 — Phase 6B release gate summary

| release criterion | actual | requirement | status |
| --- | --- | --- | --- |
| byte ceilings <= Mia16 | excl 12,909,342,720 / incl 13,291,258,880 / Engram 10,560,236,544 B | <= 12,909,355,024 / <= 13,291,275,284 / <= 10,560,240,920 | PASS |
| integrity 40/40 / bit_error / repack / sidecar | 40/40; bit_error 0.0; repack 490; sidecar 0 B | 40/40, 0.0, 490, 0 | PASS |
| zero leakage cal_bal | 448 windows vs 160 manifest convs; char64/row/prompt disjoint | all flags true | PASS |
| 0 spills / 0 priv | 431 HIP functions | all 0 / 0 / 0 | PASS |
| exp126 engine unchanged | git diff vs 4a5f6d0 clean | zero edits | PASS |
| exact-FP32 parity | 128/128 greedy; min step-0 cos 1.000000596 | 128/128; cos >= 0.99999 | PASS |
| graph-vs-eager max\|diff\| | 0.0 | == 0.0 | PASS |
| heated graph ctx128 bf16 | 120.90 tok/s | >= 120 tok/s | PASS |
| heated graph ctx2048 bf16 | 116.58 tok/s | >= 115 tok/s | PASS |
| heated graph ctx8192 bf16 | 115.03 tok/s | reported | PASS |
| heated graph ctx32768 fp8 | 114.61 tok/s; peak 14.043 GiB | >= 110 tok/s; <= 15.2 GiB | PASS |
| prefill chunk=256 2K/8K | 1566.4 tok/s min | >= 1,500 tok/s | PASS |
| prefill vs decode parity chunk=256 | cos 1.000002861; greedy 32/32 | pass | PASS |
| quality Overall KL | 0.047503 | <= 0.0545 | PASS |
| quality KL vs Mia v2 / v3 | 18.36% / 21.34% lower | >= 6.0% / >= 9.7% | PASS |
| quality Top-1 agreement | 94.962% | >= 94.7% | PASS |
| quality domain KL wins vs v2 / v3 | 11/11 / 11/11 | >= 9/11 vs both | PASS |
| OVERALL PHASE 6B RELEASE GATE | — | all structural + engine + quality gates | PASS |

## Honest limitations and provenance

- All Markdown tables above are generated programmatically by `exp_opt127/scripts/make_tables127.py` from `exp_opt127/results/*.jsonl` only, with exact Markdown cell-parity parsing and assertions on `bit_error == 0.0`, exact byte budgets `<= Mia 16GB`, zero calibration leakage, 0 spills/priv and protected MD5/snapshots/engine-unchanged.
- Code/Math fairness motivation is empirical: in v125, the 51 demoted 2.0-bpw experts carried 6.2–20.5% of Code+Math routing weight mass vs 1.4–4.5% of Chat+Tools mass at the audited layers. cal_bal_qwen4 is 800,000 tokens with four exactly equal 200,000-token buckets and strict row/prompt/64-char-ngram disjointness from all 160 MANIFEST conversations.
- Honest gate outcome: quality release gate **PASS**; engine/structural gates **PASS**. See the release gate table for exact numeric margins.
- Protected assets unchanged: v113 MD5 `92dadb945c5f714ed405a3332179406d`, v95 MD5 `d61571d4b6bd044944ffb57624b7d65d`; v125/v121/v118/v123 snapshots (47/48/48/48 files) unchanged; `exp_opt126` engine/kernels byte-identical to commit `4a5f6d0` (zero edits).
- Repro scripts: `step0_audit127.py`, `step0_build_cal_bal127.py`, `step0_build_ngram_bal127.py`, `step0_l25_prep127.py`, `step0_eval_l25_127.py`, `step0_lock127.py`, `build_layers127.py`, `finalize_ckpt127.py`, `eval_packed_v127.py`, `step2_engine_parity127.py`, `step2_engine_bench127.py`, `step2_prefill127.py`, `audit_kernels127.py`, `protected_md5_127.py`, `collect_refs127.py`, `make_tables127.py`, plus shared `common127.py`, `stream127.py`, `decode_v2_127.py`.
