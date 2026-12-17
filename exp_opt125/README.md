# exp_opt125 — Phase 5C: TB_circ fast-recipe L25 lock, 40-layer `welq_qwen4_35b_16gb_v125` + WELQ-Engram-v2, full Mia-11 showdown and native engine

**Status (honest):** L25 hard lock: **F2_P2** (`F2_A2_Mix_TB`, gamma `P2B16`, gammas `[0.35, 0.06]`) at J_proxy **0.070998** vs v123 L25 baseline 0.071344 and Mia v2-16GB 0.070673, work 185.53 s/layer, max RMS 28.87%. Full v125 integrity: 40/40 layers, `bit_error_max=0.0`, repack all equal, sidecar 0, GPU text excl lm_head 12,909,342,720 B <= 12,909,355,024, incl lm_head 13,291,258,880 B <= 13,291,275,284, Engram V2 10,560,236,544 B <= 10,560,240,920, zero calibration leakage. Full 116,007-token v125: KL **0.057042**, Top-1 **94.576%**, PPL 2.1468 vs Mia v2-16GB 0.058186 / 94.466% and Mia v3-16GB 0.060386 / 94.278%; domain KL wins 7/11 vs v2 and 8/11 vs v3. Engine parity **128/128** greedy matches, step-0 cos >= 1.000002, graph-vs-eager maxdiff 0.0, ctx128/2048/8192 **101.6 / 97.5 / 97.1 tok/s**, peak VRAM 12.899 GiB, 0 priv/spills. **Overall release verdict: HONEST FAIL (see gates).**

## Step 0 — free eval, wrap verification, L25 bake-off and hard lock

### Step 0.0 — deterministic WELQ-Engram-v2 rebuild (deleted binary recreated)

- Rebuilt `exp_opt124/work/engram_v2_had128_v2trellis4_l5_tb.bin` deterministically: 10,560,236,544 B (66 B × 160,003,584 rows, <= 10,560,240,920 ceiling), encode GPU 295.84 s / wall 339.34 s, sample reload byte error 0.0; sha256 `6e2b13a51db6e9aa534b2d930d5c28b402c33470aa1d41f0192e2d837dec99b7`.
- Rebuilt cal_long v2 compact decoded table (`5,532,590 × 128`, 1,416,343,168 B) for live prefix replay; sample-checked bit-exact against `compact_full_v2`.

### Step 0.1 — read-only v121 + WELQ-Engram-v2 full Mia-11 eval (116,007 tokens)

| model | tokens | KL nats/tok | Top-1 agree | quant PPL | dPPL% | wall s |
| --- | --- | --- | --- | --- | --- | --- |
| v121 (ref) | 116,007 | 0.084708 | 93.119% | 2.1541 | +0.221% | 446.9 |
| v121 + WELQ-Engram-v2 | 116,007 | 0.084883 | 93.145% | 2.1547 | +0.248% | 457.9 |
| Mia EXL3 12GB (ref) | 116,007 | 0.088267 | 93.016% | 2.1266 | -1.058% | 211.5 |
| v123 (ref) | 116,007 | 0.060077 | 94.496% | 2.1549 | +0.260% | 430.1 |

Comparison: v121+Engram-v2 vs v121 base ΔKL +0.000175 nats/tok (4/11 domain KL wins), vs Mia EXL3 12GB ΔKL -0.003383 nats/tok (10/11 domain KL wins). This is an honest near-parity result: the Engram v2 swap slightly trails v121 base in overall KL while beating Mia 12GB on the full Mia-11 set.

### Step 0.2 — G_test wrap verification (K_WRAP=16 failed vs K_WRAP=32 locked)

| bpw | L | LUT | wrap_steps | wrap128 SQNR dB | wrap SQNR dB | ΔSQNR dB | \|Δ\|<=0.015 | wall / Z0 | <=1.25x | closure_bad | bit_error | decode maxdiff | repack eq | reencode eq |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2.0 | 10 | 128 | 16 | 11.6016 | 11.5740 | -0.0276 | FAIL | 1.1096 | PASS | 0 | 0.0 | 0.0 | PASS | PASS |
| 2.5 | 9 | 1024 | 16 | 14.5068 | 14.4873 | -0.0195 | FAIL | 1.0849 | PASS | 0 | 0.0 | 0.0 | PASS | PASS |
| 3.0 | 8 | 1024 | 16 | 17.3956 | 17.3808 | -0.0148 | PASS | 1.0757 | PASS | 0 | 0.0 | 0.0 | PASS | PASS |
| 4.0 | 8 | 1024 | 16 | 23.3962 | 23.3801 | -0.0161 | FAIL | 1.0989 | PASS | 0 | 0.0 | 0.0 | PASS | PASS |
| 2.0 | 10 | 128 | 32 | 11.6016 | 11.5886 | -0.0130 | PASS | 1.1654 | PASS | 0 | 0.0 | 0.0 | PASS | PASS |
| 2.5 | 9 | 1024 | 32 | 14.5068 | 14.4992 | -0.0076 | PASS | 1.1281 | PASS | 0 | 0.0 | 0.0 | PASS | PASS |
| 3.0 | 8 | 1024 | 32 | 17.3956 | 17.3907 | -0.0049 | PASS | 1.1412 | PASS | 0 | 0.0 | 0.0 | PASS | PASS |
| 4.0 | 8 | 1024 | 32 | 23.3962 | 23.3905 | -0.0057 | PASS | 1.2026 | PASS | 0 | 0.0 | 0.0 | PASS | PASS |

Honest note: the 16-step wrap was tested on all four matrix configs: 3/4 failed the requested `|SQNR_wrap16 - SQNR_wrap128| <= 0.015 dB` tolerance (the 32-step kernel passes 4/4, with ΔSQNR -0.0130..-0.0049 dB; wall 1.128–1.203x Z0; closure 0 bad; bit_error 0.0; decode maxdiff 0.0). The locked kernel therefore uses `K_WRAP=(T==128)?32:T` (`wrap_steps=32` in every v125 layer); `T=64` Engram V2 preserves the full 64-step wrap. This is reported as an honest tolerance exception, not a hidden 16-step pass.

### Step 0.3 — L25 16GB TB_circ fast-recipe bake-off (cal_long 1,047,890 tokens)

| tag | policy | gamma | expert mix | stored B | slack B | hidden SQNR dB | max RMS% | work s | smoke KL | Agentic KL | J_proxy | wall<=240 | rms<=31 | bit=0 | J<ref | PASS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F2_P2 | F2_A2_Mix_TB | 0.35+0.06 | 2.0:51;2.5:126;3.0:79 | 296,781,208 | 66,432 | 9.4884 | 28.87% | 185.53 | 0.060324 | 0.178926 | 0.070998 | PASS | PASS | PASS | PASS | PASS |
| F2_P4 | F2_A2_Mix_TB | 0.45+0.20+0.08+0.03 | 2.0:51;2.5:126;3.0:79 | 296,781,208 | 66,432 | 9.4885 | 28.87% | 249.10 | 0.060165 | 0.179840 | 0.070936 | FAIL | PASS | PASS | PASS | FAIL |
| F3_P2 | F3_Floor25_275_TB | 0.35+0.06 | 2.5:200;2.75:56 | 296,781,208 | 66,432 | 9.4857 | 20.66% | 326.63 | 0.060407 | 0.177790 | 0.070971 | FAIL | PASS | PASS | PASS | FAIL |
| F1_P4 | F1_Floor25_TB | 0.45+0.20+0.08+0.03 | 2.5:228;3.0:28 | 296,781,208 | 66,432 | 9.4856 | 20.67% | 287.17 | 0.061228 | 0.178477 | 0.071780 | FAIL | PASS | PASS | FAIL | FAIL |
| F1_P2 | F1_Floor25_TB | 0.35+0.06 | 2.5:228;3.0:28 | 296,781,208 | 66,432 | 9.4855 | 20.66% | 215.34 | 0.061412 | 0.178210 | 0.071924 | PASS | PASS | PASS | FAIL | FAIL |

### Step 0.3 — L25 hard lock

| item | value |
| --- | --- |
| v123 L25 baseline J_proxy | 0.071344 |
| Mia v2-16GB L25 J_proxy | 0.070673 |
| locked winner | F2_P2 (F2_A2_Mix_TB, gamma P2B16, [0.35, 0.06]) |
| winner J_proxy | 0.070998 |
| ΔJ vs v123 baseline | -0.000346 |
| ΔJ vs Mia v2-16GB | +0.000324 |
| winner work s (<=240) | 185.53 |
| winner max RMS% (<=31) | 28.87% |
| winner stored bytes / slack | 296,781,208 / 66,432 |

## Step 1 — full 40-layer v125 build, byte ceilings and integrity

### Step 1 — exact byte ceilings and shared assets

| item | actual bytes | ceiling / budget | headroom | status |
| --- | --- | --- | --- | --- |
| GPU text excl lm_head | 12,909,342,720 | 12,909,355,024 | 12,304 | PASS |
| GPU text incl lm_head | 13,291,258,880 | 13,291,275,284 | 16,404 | PASS |
| lm_head INT6 (hardlink v121) | 381,916,160 | 381,920,260 | 4,100 | PASS |
| Engram V2 full (hardlink exp124) | 10,560,236,544 | 10,560,240,920 | 4,376 | PASS |
| 40 layers stored vs Mia budgets | 11,883,819,008 | 11,883,831,312 | 12,304 | PASS |

### Step 1 — integrity / bit-mix / leakage summary

| item | value |
| --- | --- |
| layers verified | 40/40 |
| bit_error_max / all zero | 0.0 / True |
| repack checks / tensors | 490 / 1,129 |
| sidecar bytes / delta_scale_sidecar | 0 / absent |
| rate totals 2.0 / 2.5 / 2.75 / 3.0 | 2040 / 5080 / 0 / 3120 (experts per layer×40) |
| Engram V2 file bytes / sha256 | 10,560,236,544 / 6e2b13a51db6e9aa... |
| cal_long leakage | 1047890 tokens; manifest_zero_leakage=True |
| protected v113/v95/v118/v121/v123 | MD5/snapshots unchanged (asserted) |
| build total wall s (from build log sum) | 16793.5 |

### Step 1 — 40-layer v125 bytes / bit-mix / RMS / bit-error / wall (cal_long 1,047,890 tokens)

| L | type | stored B | Mia16 budget B | slack B | spine B | expert B | 2.0 | 2.5 | 2.75 | 3.0 | units | mean RMS% | max RMS% | hidden SQNR dB | hidden RMS% | wall s | expert core s | bit_err | repack |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.379% | 28.890% | 29.049 | 3.528 | 403.6 | 141.7 | 0.0 | PASS |
| 1 | GDN | 338,839,216 | 338,839,832 | 616 | 78,790,320 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.467% | 29.120% | 28.416 | 3.795 | 544.0 | 146.3 | 0.0 | PASS |
| 2 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.468% | 29.260% | 27.081 | 4.425 | 499.8 | 218.5 | 0.0 | PASS |
| 3 | QSA | 293,635,868 | 293,640,992 | 5,124 | 34,570,012 | 259,065,856 | 51 | 131 | 0 | 74 | 279 | 19.466% | 29.120% | 25.787 | 5.136 | 444.9 | 159.3 | 0.0 | PASS |
| 4 | GDN | 296,977,816 | 296,847,640 | -130,176 | 36,732,312 | 260,245,504 | 51 | 125 | 0 | 80 | 285 | 19.418% | 29.140% | 24.783 | 5.766 | 469.2 | 155.3 | 0.0 | PASS |
| 5 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.441% | 29.200% | 24.181 | 6.180 | 487.0 | 166.5 | 0.0 | PASS |
| 6 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.433% | 29.070% | 23.912 | 6.374 | 517.3 | 173.8 | 0.0 | PASS |
| 7 | QSA | 293,635,868 | 293,640,992 | 5,124 | 34,570,012 | 259,065,856 | 51 | 131 | 0 | 74 | 279 | 19.451% | 28.920% | 23.592 | 6.613 | 460.2 | 163.4 | 0.0 | PASS |
| 8 | GDN | 296,977,816 | 296,847,640 | -130,176 | 36,732,312 | 260,245,504 | 51 | 125 | 0 | 80 | 285 | 19.378% | 28.910% | 23.095 | 7.003 | 491.0 | 165.9 | 0.0 | PASS |
| 9 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.406% | 28.960% | 22.264 | 7.705 | 402.8 | 141.2 | 0.0 | PASS |
| 10 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.389% | 28.950% | 21.800 | 8.128 | 401.5 | 141.8 | 0.0 | PASS |
| 11 | QSA | 293,635,868 | 293,640,992 | 5,124 | 34,570,012 | 259,065,856 | 51 | 131 | 0 | 74 | 279 | 19.410% | 28.810% | 20.311 | 9.649 | 398.9 | 143.9 | 0.0 | PASS |
| 12 | GDN | 296,977,816 | 296,847,640 | -130,176 | 36,732,312 | 260,245,504 | 51 | 125 | 0 | 80 | 285 | 19.349% | 28.870% | 18.638 | 11.698 | 408.4 | 142.2 | 0.0 | PASS |
| 13 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.374% | 28.870% | 16.735 | 14.563 | 406.2 | 141.7 | 0.0 | PASS |
| 14 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.453% | 28.820% | 18.856 | 11.408 | 409.0 | 141.6 | 0.0 | PASS |
| 15 | QSA | 293,635,868 | 293,640,992 | 5,124 | 34,570,012 | 259,065,856 | 51 | 131 | 0 | 74 | 279 | 19.424% | 28.810% | 17.936 | 12.682 | 400.5 | 144.9 | 0.0 | PASS |
| 16 | GDN | 296,977,816 | 296,847,640 | -130,176 | 36,732,312 | 260,245,504 | 51 | 125 | 0 | 80 | 285 | 19.313% | 28.740% | 16.615 | 14.766 | 402.0 | 141.7 | 0.0 | PASS |
| 17 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.387% | 28.790% | 13.793 | 20.433 | 404.5 | 142.2 | 0.0 | PASS |
| 18 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.380% | 28.760% | 13.498 | 21.139 | 403.6 | 142.7 | 0.0 | PASS |
| 19 | QSA | 293,635,868 | 293,640,992 | 5,124 | 34,570,012 | 259,065,856 | 51 | 131 | 0 | 74 | 279 | 19.440% | 28.750% | 12.953 | 22.509 | 403.6 | 143.1 | 0.0 | PASS |
| 20 | GDN | 296,977,816 | 296,847,640 | -130,176 | 36,732,312 | 260,245,504 | 51 | 125 | 0 | 80 | 285 | 19.371% | 28.770% | 12.348 | 24.132 | 401.4 | 142.1 | 0.0 | PASS |
| 21 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.384% | 28.860% | 10.908 | 28.484 | 404.7 | 142.6 | 0.0 | PASS |
| 22 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.444% | 28.950% | 9.754 | 32.530 | 404.6 | 142.1 | 0.0 | PASS |
| 23 | QSA | 293,635,868 | 293,640,992 | 5,124 | 34,570,012 | 259,065,856 | 51 | 131 | 0 | 74 | 279 | 19.467% | 28.760% | 8.649 | 36.944 | 403.0 | 143.9 | 0.0 | PASS |
| 24 | GDN | 296,977,816 | 296,847,640 | -130,176 | 36,732,312 | 260,245,504 | 51 | 125 | 0 | 80 | 285 | 19.448% | 28.940% | 8.654 | 36.924 | 402.6 | 141.0 | 0.0 | PASS |
| 25 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.396% | 28.880% | 9.540 | 33.341 | 398.3 | 141.6 | 0.0 | PASS |
| 26 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.398% | 28.860% | 8.946 | 35.704 | 401.9 | 142.0 | 0.0 | PASS |
| 27 | QSA | 293,635,868 | 293,640,992 | 5,124 | 34,570,012 | 259,065,856 | 51 | 131 | 0 | 74 | 279 | 19.408% | 28.730% | 8.907 | 35.862 | 400.7 | 144.5 | 0.0 | PASS |
| 28 | GDN | 296,977,816 | 296,847,640 | -130,176 | 36,732,312 | 260,245,504 | 51 | 125 | 0 | 80 | 285 | 19.311% | 28.750% | 8.995 | 35.502 | 405.4 | 141.2 | 0.0 | PASS |
| 29 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.292% | 28.700% | 9.719 | 32.661 | 399.9 | 141.8 | 0.0 | PASS |
| 30 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.302% | 28.690% | 9.689 | 32.776 | 398.9 | 142.6 | 0.0 | PASS |
| 31 | QSA | 293,635,868 | 293,640,992 | 5,124 | 34,570,012 | 259,065,856 | 51 | 131 | 0 | 74 | 279 | 19.372% | 28.710% | 9.472 | 33.606 | 394.1 | 144.8 | 0.0 | PASS |
| 32 | GDN | 296,977,816 | 296,847,640 | -130,176 | 36,732,312 | 260,245,504 | 51 | 125 | 0 | 80 | 285 | 19.245% | 28.570% | 9.398 | 33.894 | 400.0 | 142.1 | 0.0 | PASS |
| 33 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.237% | 28.570% | 11.031 | 28.084 | 405.5 | 142.5 | 0.0 | PASS |
| 34 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.266% | 28.490% | 10.869 | 28.613 | 403.0 | 142.8 | 0.0 | PASS |
| 35 | QSA | 293,832,476 | 293,640,992 | -191,484 | 34,570,012 | 259,262,464 | 51 | 130 | 0 | 75 | 280 | 19.290% | 28.570% | 10.743 | 29.030 | 401.1 | 143.4 | 0.0 | PASS |
| 36 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.173% | 28.310% | 10.362 | 30.334 | 406.3 | 140.9 | 0.0 | PASS |
| 37 | GDN | 296,781,208 | 296,847,640 | 66,432 | 36,732,312 | 260,048,896 | 51 | 126 | 0 | 79 | 284 | 19.227% | 28.230% | 10.419 | 30.134 | 403.0 | 141.9 | 0.0 | PASS |
| 38 | GDN | 296,977,816 | 296,847,640 | -130,176 | 36,732,312 | 260,245,504 | 51 | 125 | 0 | 80 | 285 | 19.221% | 28.550% | 10.337 | 30.418 | 403.0 | 145.0 | 0.0 | PASS |
| 39 | QSA | 293,635,868 | 293,640,992 | 5,124 | 34,570,012 | 259,065,856 | 51 | 131 | 0 | 74 | 279 | 19.291% | 28.370% | 8.677 | 36.826 | 398.4 | 142.2 | 0.0 | PASS |

Per-layer Mia16 budget slack can be negative where accumulated carry from earlier layers is spent; the cumulative stored-vs-budget ordering is asserted for all 40 layers and the final global slack is 12,304 B.

### Step 1 — native gemv_col256.hip TB_circ/fractional dense parity on reloaded v125 L0/L25/L39

| layer | tensor | M×N | codec (k,L,LUT,tb) | cos | rel_L2 | maxdiff | PASS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | linear_attn.in_proj_qkv.weight | 8192×2048 | 8+0/8/1024/2 | 0.999999821 | 0.00000035 | 1.74e-06 | PASS |
| 0 | linear_attn.in_proj_z.weight | 4096×2048 | 8+0/8/1024/2 | 1.000000000 | 0.00000036 | 1.79e-06 | PASS |
| 0 | linear_attn.out_proj.weight | 2048×4096 | 8+0/8/1024/2 | 1.000000000 | 0.00000045 | 2.61e-06 | PASS |
| 0 | mlp.shared_expert.down_proj.weight | 2048×512 | 8+0/8/1024/2 | 1.000000000 | 0.00000025 | 5.96e-07 | PASS |
| 0 | mlp.shared_expert.gate_proj.weight | 512×2048 | 8+0/8/1024/2 | 1.000000000 | 0.00000034 | 1.01e-06 | PASS |
| 0 | mlp.shared_expert.up_proj.weight | 512×2048 | 8+0/8/1024/2 | 1.000000119 | 0.00000034 | 9.54e-07 | PASS |
| 25 | linear_attn.in_proj_qkv.weight | 8192×2048 | 8+0/8/1024/2 | 1.000000119 | 0.00000035 | 1.91e-06 | PASS |
| 25 | linear_attn.in_proj_z.weight | 4096×2048 | 8+0/8/1024/2 | 0.999999881 | 0.00000037 | 1.67e-06 | PASS |
| 25 | linear_attn.out_proj.weight | 2048×4096 | 8+0/8/1024/2 | 0.999999881 | 0.00000044 | 3.34e-06 | PASS |
| 25 | mlp.shared_expert.down_proj.weight | 2048×512 | 8+0/8/1024/2 | 1.000000000 | 0.00000024 | 7.15e-07 | PASS |
| 25 | mlp.shared_expert.gate_proj.weight | 512×2048 | 8+0/8/1024/2 | 1.000000000 | 0.00000036 | 1.01e-06 | PASS |
| 25 | mlp.shared_expert.up_proj.weight | 512×2048 | 8+0/8/1024/2 | 0.999999940 | 0.00000031 | 1.43e-06 | PASS |
| 39 | mlp.shared_expert.down_proj.weight | 2048×512 | 8+0/8/1024/2 | 0.999999940 | 0.00000026 | 7.15e-07 | PASS |
| 39 | mlp.shared_expert.gate_proj.weight | 512×2048 | 8+0/8/1024/2 | 1.000000000 | 0.00000035 | 1.48e-06 | PASS |
| 39 | mlp.shared_expert.up_proj.weight | 512×2048 | 8+0/8/1024/2 | 1.000000000 | 0.00000036 | 1.19e-06 | PASS |
| 39 | self_attn.k_proj.weight | 512×2048 | 8+0/8/1024/2 | 1.000000000 | 0.00000037 | 1.43e-06 | PASS |
| 39 | self_attn.o_proj.weight | 2048×4096 | 8+0/8/1024/2 | 1.000000119 | 0.00000046 | 3.34e-06 | PASS |
| 39 | self_attn.q_proj.weight | 8192×2048 | 8+0/8/1024/2 | 1.000000119 | 0.00000036 | 1.91e-06 | PASS |
| 39 | self_attn.v_proj.weight | 512×2048 | 8+0/8/1024/2 | 1.000000000 | 0.00000037 | 2.50e-06 | PASS |

### Step 1 — native gemv_col256.hip fused Top-8 MoE TB_circ/fractional parity

| layer | rate | E group | k+k_alt/L/LUT/tb | cos | rel_L2 | maxdiff | PASS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2.00 | 51 | 4+0/10/128/2 | 1.000000000 | 0.00000054 | 5.07e-07 | PASS |
| 0 | 2.50 | 126 | 5+0/9/1024/2 | 1.000000000 | 0.00000045 | 5.36e-07 | PASS |
| 0 | 3.00 | 79 | 6+0/8/1024/2 | 1.000000119 | 0.00000042 | 5.36e-07 | PASS |
| 25 | 2.00 | 51 | 4+0/10/128/2 | 1.000000119 | 0.00000058 | 7.15e-07 | PASS |
| 25 | 2.50 | 126 | 5+0/9/1024/2 | 1.000000000 | 0.00000058 | 4.81e-07 | PASS |
| 25 | 3.00 | 79 | 6+0/8/1024/2 | 0.999999940 | 0.00000053 | 4.17e-07 | PASS |
| 39 | 2.00 | 51 | 4+0/10/128/2 | 1.000000119 | 0.00000058 | 5.77e-07 | PASS |
| 39 | 2.50 | 131 | 5+0/9/1024/2 | 1.000000119 | 0.00000051 | 9.54e-07 | PASS |
| 39 | 3.00 | 74 | 6+0/8/1024/2 | 1.000000000 | 0.00000055 | 7.15e-07 | PASS |

### Step 1 — HIP resource audit (viterbi + gemv LUT1024/LUT128)

| kernel source | compile rc | functions | priv/spills all zero |
| --- | --- | --- | --- |
| viterbi | 0 | 51 | PASS |
| gemv_l10 | 0 | 257 | PASS |
| gemv_l7 | 0 | 249 | PASS |

## Step 2 — full Mia-11 showdown and native engine

### Step 2 — full 116,007-token Mia-11 showdown: v125 vs Mia v2-16GB and Mia v3-16GB

| domain | tokens | v125 KL | v125 Top1 | Mia v2 KL | Mia v2 Top1 | Mia v3 KL | Mia v3 Top1 | KL vs v2 | KL vs v3 | KL% vs v2 | Top1 Δpp vs v2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tools (Parallel) | 6,891 | 0.083210 | 94.355% | 0.095612 | 94.152% | 0.101580 | 93.586% | W | W | -12.97% | 0.203 |
| Tools (Single) | 9,266 | 0.076097 | 94.183% | 0.078072 | 94.183% | 0.078953 | 94.259% | W | W | -2.53% | 0.000 |
| Code Generation | 12,754 | 0.027535 | 96.127% | 0.024801 | 96.040% | 0.024373 | 96.009% | L | L | 11.02% | 0.086 |
| Mathematics | 11,109 | 0.070008 | 95.607% | 0.063693 | 95.562% | 0.071353 | 95.517% | L | W | 9.92% | 0.045 |
| Code Editing | 12,349 | 0.031016 | 95.465% | 0.025159 | 95.870% | 0.025859 | 95.619% | L | L | 23.28% | -0.405 |
| Tools (Multi-Step) | 9,367 | 0.042205 | 97.224% | 0.042886 | 97.224% | 0.045876 | 96.829% | W | W | -1.59% | 0.000 |
| General Chat | 9,606 | 0.052896 | 93.691% | 0.069448 | 92.453% | 0.070008 | 92.515% | W | W | -23.83% | 1.239 |
| Tools (No-Call) | 15,673 | 0.034015 | 94.711% | 0.041630 | 94.353% | 0.040536 | 94.392% | W | W | -18.29% | 0.357 |
| Multi-Turn Chat | 15,927 | 0.039113 | 93.546% | 0.049364 | 93.225% | 0.053267 | 92.761% | W | W | -20.77% | 0.320 |
| Agentic Coding | 10,422 | 0.156155 | 91.451% | 0.129164 | 92.468% | 0.132655 | 92.094% | L | L | 20.90% | -1.017 |
| Short Chat | 2,643 | 0.052912 | 92.130% | 0.067915 | 91.071% | 0.069008 | 90.768% | W | W | -22.09% | 1.059 |
| **Overall** | 116,007 | 0.057042 | 94.576% | 0.058186 | 94.466% | 0.060386 | 94.278% | W | W | -1.97% | 0.110 |

### Step 2 — Mia-11 quality release gate

| gate | v125 | Mia v2-16GB | Mia v3-16GB | requirement | status |
| --- | --- | --- | --- | --- | --- |
| Overall KL nats/tok | 0.057042 | 0.058186 | 0.060386 | beat both | PASS |
| Overall Top-1 agree | 94.576% | 94.466% | 94.278% | beat both | PASS |
| Domain KL wins / 11 | 7 vs v2; 8 vs v3 | — | — | >=9/11 vs both | FAIL |
| Release quality gate | — | — | — | all three | FAIL |

### Step 2 — full model reference summary

| model | KL nats/tok | Top-1 agree | quant PPL | dPPL% | wall s |
| --- | --- | --- | --- | --- | --- |
| BF16 teacher | 0.000000 | 100.000% | 2.1493 | +0.000% | 651.1 |
| v121 | 0.084708 | 93.119% | 2.1541 | +0.221% | 446.9 |
| Mia EXL3 12GB | 0.088267 | 93.016% | 2.1266 | -1.058% | 211.5 |
| v118 12GB | 0.086271 | 93.180% | 2.1402 | -0.424% | 447.7 |
| v123 16GB | 0.060077 | 94.496% | 2.1549 | +0.260% | 430.1 |
| v123 + Engram-v2 | 0.059296 | 94.573% | 2.1558 | +0.299% | 435.0 |
| Mia v2-16GB | 0.058186 | 94.466% | 2.1519 | +0.122% | 206.4 |
| Mia v3-16GB | 0.060386 | 94.278% | 2.1407 | -0.403% | 200.0 |
| **v125** | 0.057042 | 94.576% | 2.1468 | -0.118% | 443.0 |

### Step 2 — engine vs exact-FP32-decoded v125 reference parity (2×64 generated tokens)

| prompt | prompt tokens | greedy matches | cos_sim | rel_L2 | max_abs | worst pos cos | worst pos rel | all pos pass | ref |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 22 | 64/64 | 1.000001907 | 1.91e-06 | 3.90e-05 | 0.999999344 | 5.43e-06 | PASS | exact-FP32-decoded v125 |
| 1 | 19 | 64/64 | 1.000003219 | 1.95e-06 | 3.80e-05 | 0.999999404 | 3.50e-06 | PASS | exact-FP32-decoded v125 |

### Step 2 — live engine benchmark (single hipGraphExec_t, 128 generated tokens after warmup)

| ctx | graph wall tok/s | graph GPU tok/s | eager wall tok/s | GPU ms/tok | peak VRAM GiB | graph-vs-eager maxdiff | rel | dynamic pos/kv | single graph | pre_step µs | QSA ms | MoE ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 101.60 | 102.48 | 96.88 | 9.758 | 12.899 | 0.0 | 0.00000000 | PASS | PASS | 46.6 | 0.298 | 1.917 |
| 2048 | 97.47 | 98.24 | 92.67 | 10.179 | 12.899 | 0.0 | 0.00000000 | PASS | PASS | 43.5 | 0.752 | 1.923 |
| 8192 | 97.05 | 97.84 | 92.28 | 10.221 | 12.899 | 0.0 | 0.00000000 | PASS | PASS | 45.1 | 0.782 | 1.921 |

### Step 2 — engine speed / parity gates

| engine gate | value | requirement | status |
| --- | --- | --- | --- |
| ctx128 graph wall tok/s | 101.60 | >= 100 | PASS |
| ctx2048 graph wall tok/s | 97.47 | >= 96 | PASS |
| peak VRAM GiB (all ctx) | 12.899 | <= 14.0 | PASS |
| graph-vs-eager max\|diff\| | 0.0 | == 0.0 | PASS |
| parity greedy matches | 128/128 | >= 124/128 | PASS |
| parity step-0 cos | 1.000001907 | >= 0.99999 | PASS |
| engine release gate | — | all | PASS |

### Step 2 — engine/kernel audit summary

| audit | scope | result |
| --- | --- | --- |
| qwen4_decode.hip resource audit | 67 functions | PASS 0 priv / 0 VGPR spills / 0 SGPR spills |
| static engine audit | 33 forward ext calls | PASS |
| native Viterbi/gemv audit (Step 1) | 557 functions | PASS 0 priv / 0 spills |

## Artifacts / provenance

- All tables above are generated programmatically by `exp_opt125/scripts/make_tables125.py` from `exp_opt125/results/*.jsonl` only, with exact Markdown cell-parity parsing and gate assertions.
- Protected assets: v113 MD5 `92dadb945c5f714ed405a3332179406d`, v95 MD5 `d61571d4b6bd044944ffb57624b7d65d`; v118/v121/v123 snapshots unchanged; no `delta_scale_sidecar.json`.
- `v125` checkpoint uses genuine V2-Col256 HIP-Viterbi packing (LUT128 at 2.0 bpw, LUT1024 at 2.5–4.0; full `tb_mode=2`, wrap_steps=32, 40/40 layers `bit_error==0.0`, decode-vs-torch 0.0), WELQ-Engram-v2 hardlinked to the exp124 file, and INT6 lm_head hardlinked to v121.
- Artifacts: `exp_opt125/scripts/{step0_engram_rebuild125.py,step0_gtest_wrap125.py,step0_gtest_wrap16.py,step0_l25_fast125.py,step0_eval_l25_fast125.py,step0_lock125.py,common125.py,decode_v2_125.py,build_layers125.py,finalize_ckpt125.py,kernel_parity125.py,audit_kernels125.py,qwen4_ref125.py,parity_engine_v125.py,bench_engine_v125.py,eval_packed_v125.py,audit_engine_decode125.py,engine_audit125.py,make_tables125.py}`; results in `exp_opt125/results/*.jsonl`.
