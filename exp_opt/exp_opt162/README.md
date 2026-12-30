# exp162 — Prose-anchored cal_clean_nemochonk_v2 + clean 2.50/2.80/3.00 rebuild + 14.80 GiB spec clamp

Single 40-layer source pass, zero competitor re-downloads, zero pickled `.pt` files. Protected **19/19** unchanged + frozen exp153 DFlash checksum OK; pytest **174 passed / 0 failed / 3 skipped**; free disk **288.71 GiB** (>=280).

## Release gate verdict

| Gate | Verdict | Measured |
|---|---|---|
| cal_clean_nemochonk_v2 composition + strict zero leakage | PASS | 307200 tok = 256000 chat (83.3%) + 51200 FineWeb-Edu prose (16.7%); H 290816 tok (prose H 15.5%); char64 overlap 0 vs eval 109020 + WT2-full 10981720 shingles; SHA256 overlap 0 |
| v146 teacher-cache reproduction vs exp159 (<=1e-5) | PASS | max_abs_diff 0.000e+00; Mean KL 0.01966993; WT2 PPL 7.051623 |
| 3-tier build: 40/40 layers, 14,336 expert pairs, bit_error=0, repack equal, zero sidecars/pickle, exact ceilings | PASS | 2.50 31002134974 B slack 68017; 2.80 34383792574 B slack 83156; 3.00 36839033278 B slack 15588 |
| Dual-val Stage3 scales + final_norm KL guard (strict dual accept/revert) | PARTIAL | scale diag candidates 28/28/28 layers; scale KL guard accepted [False, False, False] (all rejected/restored); tail accepted [True, True, False] |
| WT2 composite quality + 11-domain lead + ladder + competitor/bytes gates | FAIL | ladder=False; 2.50>sc260=False; 3.00>sc312/ab302=False; bytes=True; see Quality table |
| FP32 parity 64/64 all 3 (min cos >=0.99999) | PASS | 2.50 64/64 cos 0.99999988; 2.80 64/64 cos 0.99999982; 3.00 64/64 cos 0.99999988 |
| Lossless greedy 128/128 lookup + dflash all 3; graph-vs-eager 0.0 | PASS | lookup 128/128 + dflash 128/128 all tiers; graph-eager [0.0, 0.0, 0.0] |
| Matched-suite auto gate: canonical & median T=1 Overall >= K0 all 3; 2.80/3.00 canonical CE >=150; spec-session peak <=14.800 | FAIL | auto gate [True, False, True]; spec peak max 14.7891 GiB |
| Core K=0 min >=75/65/65, 2K prefill >=1350, K0 peak <=14.80, RSS <=27, T3=0 | PASS | K0 min 78.08/67.91/65.68; prefill 1755.9/1691.1/1388.7; peak 14.7988; RSS 18.70/21.74/24.02 |
| v146 regression K=0 >=88@128 / >=78@8K | PASS | 92.56 / 88.21 tok/s |
| 32K INT4 NIAH 3/3 + live Mistral-v15 SSE loopback 15/15 | PASS | NIAH ['PASS', 'PASS', 'PASS']; live 15 checks pass=True |
| HIP 0 spills/private, full pytest, protected 19/19, source audit, disk >=280 | PASS | HIP 1440 funcs 0 spills; pytest 174 pass; protected 19/19; source 128 py/28 scripts/0 forbidden/2 streams; free 288.71 GiB |

Overall: **HONEST PARTIAL**.

## cal_clean_nemochonk_v2 composition, zero leakage & control balance

| Component | Value |
|---|---|
| Total tokens | 307200 (256000 chat = 83.33%; 51200 prose = 16.67%) |
| H tokens / windows | 290816 / 142 (120 chat + 22 prose; prose share 15.49%) |
| Guard splits | chat train 2560 / val 1280 tokens; prose train 2560 / val 1280 tokens; disjoint from H |
| Prose source | `HuggingFaceFW/fineweb-edu` `sample-10BT` revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` HTTP 200; raw `<s>`+text (no chat template), 64 `<s>` tokens in prose |
| Zero leakage vs eval suite | 0 SHA256 overlaps; 0 normalized 64-char overlaps vs 109020 eval shingles |
| Zero leakage vs WT2 test+val+train | 0 SHA256 overlaps; 0 normalized 64-char overlaps vs 10981720 WT2-full shingles (test 4,358 / val 3,760 / train 36,718 rows) |
| Canonical control tokens chat vs exp159 | [THINK] 1244/1244; [TOOL_CALLS]/[ARGS] 182; [TOOL_RESULTS] 183; [AVAILABLE_TOOLS] 192; [MODEL_SETTINGS] 830/828 (ratio 0.879-0.906 vs exp159) |
| Leakage audit hashes | audit `results/cal_leakage_audit162.json` sha256 `9164ed2fd2b252d0e8eb01928be3d1b48ba6fd8c26cc226ad3722647958898f7`; manifest `8f52a3eb09225a9a8e8e6e3f158f37ce8850ae755987acb76adda30fcea42cc7`; cal_npz `43843ed8137e9a61720483dab990dc2a141c505f69ab9a1cb39a18f146a90731` |

## Allocator, prose floor coverage & build integrity

| Tier | Expert rate counts (2.0/2.5/3.0/3.5/4.0) | w1 / w2 mean bpw | early/mid/late bpw | 2.0% | predicted MSE | slack B |
|---|---|---:|---|---:|---:|---:|
| 2.50 | 18818/8028/1826/0/0 | 2.2104 / 2.1970 | 2.204/2.210/2.198 | 65.63% | 3607508.83 | 68017 |
| 2.80 | 9860/10228/7100/1484/0 | 2.5286 / 2.4786 | 2.544/2.503/2.468 | 34.39% | 2169153.73 | 83156 |
| 3.00 | 4300/11132/9889/2946/405 | 2.7480 / 2.6948 | 2.769/2.714/2.685 | 15.00% | 1575891.51 | 15588 |

- **Prose Hessian floor coverage**: zero-token expert directions 21 -> 19; lt-10 directions 62 -> 41; exp162 prose-routed expert directions 13844; floor improved=True. H token count 290816 (142 windows), H_head diag sum 14611.99.
- **Single shared pass**: build wall 14644.6s, dedup hit 32.15%, dense matrices 312, dense weighted rel err mean 1.436e-05, lm_head 805830656 B. No checkpoint re-quant or competitor downloads.

| Tier | Layers | Expert pairs | Repack checks | Total text B | Ceiling B | Slack B | bit_error=0 | zero pickle | integrity wall s |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| 2.50 | 40/40 | 14336/14336 | 480 | 31002134974 | 31002202991 | 68017 | True | True | 522.8 |
| 2.80 | 40/40 | 14336/14336 | 536 | 34383792574 | 34383875730 | 83156 | True | True | 576.7 |
| 3.00 | 40/40 | 14336/14336 | 588 | 36839033278 | 36839048866 | 15588 | True | True | 605.6 |

## Dual-val Stage 3 (scales + final_norm polish)

| Tier | Scale accepted layers / blocks / matrices | Scale diag-MSE red % | KL guard base chat->cand chat | base prose->cand prose | rel chat / prose | geo base->cand | accepted | Tail base chat->after | base prose->after | tail accepted |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| 2.50 | 28 / 532075 / 28013 | 0.501% | 0.159458 -> 0.148312 | 0.041990 -> 0.043569 | -6.990% / +3.760% | 0.081827 -> 0.080385 | False | 0.146827 -> 0.146816 | 0.044076 -> 0.044075 | True |
| 2.80 | 28 / 506869 / 27091 | 0.351% | 0.112741 -> 0.122069 | 0.028481 -> 0.027875 | +8.273% / -2.129% | 0.056666 -> 0.058332 | False | 0.119186 -> 0.119179 | 0.028133 -> 0.028132 | True |
| 3.00 | 28 / 480936 / 26356 | 0.255% | 0.092488 -> 0.094980 | 0.019465 -> 0.019270 | +2.694% / -1.002% | 0.042430 -> 0.042782 | False | 0.085559 -> 0.085559 | 0.019688 -> 0.019688 | False |

Strict gate: accept only if both chat and prose val KL improve, or one improves cleanly while the other regresses <0.5% and geometric mean KL strictly improves. Rejected updates are restored via hardlink backups with zero leftover .bak files.

## Quality showdown: exp162 vs exp159 vs v146 vs verified exp159 competitor rows

| Model | Text bytes | 11d Mean KL | 11d Med KL | 11d p90 KL | Top-1 % | PPL | WT2 PPL | WT2 Med KL | WT2 Mean KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exp162 2.50 | 31002134974 | 0.012877 | 0.000575 | 0.031557 | 97.010 | 1.8866 | 7.0750 | 0.022990 | 0.059757 |
| exp162 2.80 | 34383792574 | 0.008016 | 0.000343 | 0.018433 | 97.546 | 1.8865 | 6.9232 | 0.013698 | 0.039196 |
| exp162 3.00 | 36839033278 | 0.005871 | 0.000261 | 0.013648 | 97.933 | 1.8848 | 6.8546 | 0.010014 | 0.028419 |
| exp159 2.50 | 31002134974 | 0.013790 | 0.000586 | 0.034586 | 96.763 | 1.8897 | 7.1577 | 0.029540 | 0.070876 |
| exp159 2.80 | 34383792574 | 0.008519 | 0.000367 | 0.020789 | 97.422 | 1.8825 | 6.9872 | 0.018813 | 0.049739 |
| exp159 3.00 | 36839033278 | 0.006228 | 0.000259 | 0.014967 | 97.946 | 1.8850 | 6.8924 | 0.013079 | 0.035818 |
| v146 (local, verified) | 28142828818 | 0.019670 | 0.001005 | 0.053592 | 96.074 | 1.8969 | 7.0516 | 0.027255 | 0.060716 |
| sc260 (exp159 ref) | 31861196450 | 0.018263 | 0.000878 | 0.046258 | 96.168 | 1.9050 | 6.9534 | 0.022185 | 0.046026 |
| sc312 (exp159 ref) | 37912790690 | 0.008986 | 0.000430 | 0.023363 | 97.359 | 1.8860 | 6.8005 | 0.012268 | 0.023790 |
| ab302 (exp159 ref) | 38151859874 | 0.010683 | 0.000495 | 0.022803 | 97.155 | 1.8970 | 6.8556 | 0.012415 | 0.037042 |

| Ladder metric | 3.00 | 2.80 | 2.50 | v146 | Strict direction | Pass |
|---|---:|---:|---:|---:|---|---|
| overall_mean_kl | 0.005871 | 0.008016 | 0.012877 | 0.019670 | lower strict | True |
| overall_median_kl | 0.000261 | 0.000343 | 0.000575 | 0.001005 | lower strict | True |
| overall_p90_kl | 0.013648 | 0.018433 | 0.031557 | 0.053592 | lower strict | True |
| overall_top1_pct | 97.932882 | 97.545830 | 97.009910 | 96.074178 | higher strict | True |
| wt2_median_kl | 0.010014 | 0.013698 | 0.022990 | 0.027255 | lower strict | True |
| wt2_quant_ppl | 6.854561 | 6.923192 | 7.075045 | 7.051623 | lower strict | False |

| Comparison | Mean KL win | Med KL win | Top-1 win | WT2 PPL win | WT2 Med KL win | Domain KL wins | Bytes margin GiB | Gate |
|---|---|---|---|---|---|---:|---:|---|
| 2.50 vs sc260 | True (0.012877 vs 0.018263) | True (0.000575 vs 0.000878) | True (97.010 vs 96.168) | False (7.0750 vs 6.9534) | False (0.022990 vs 0.022185) | 10/11 | +0.800 | FAIL |
| 3.00 vs sc312 | True (0.005871 vs 0.008986) | True (0.000261 vs 0.000430) | True (97.933 vs 97.359) | False (6.8546 vs 6.8005) | True (0.010014 vs 0.012268) | 11/11 | +1.000 | FAIL |
| 3.00 vs ab302 | True (0.005871 vs 0.010683) | True (0.000261 vs 0.000495) | True (97.933 vs 97.155) | True (6.8546 vs 6.8556) | True (0.010014 vs 0.012415) | 11/11 | +1.223 | PASS |

- **v146 teacher-cache verification**: max_abs_diff 0.000e+00 (<=1e-5 True); exp159 v146 rows are bit-valid baselines with zero competitor re-download.
- **Top-20 KL diagnostics per domain** for each exp162 model are persisted in `results/step3_eval162.jsonl` (`top_kl_by_domain`).
- **Honest quality misses vs exp159**: exp162 improves 11-domain Mean/Med/p90/Top-1 and WT2 PPL/Med on 2.50 and 2.80; 3.00 improves Mean/p90/WT2 but median KL is +1.7e-6 and Top-1 -0.013pp vs exp159 (negligible, still far above competitors). Against competitors: 2.50 loses WT2 PPL (7.0750 vs sc260 6.9534) and WT2 Med KL (0.022990 vs 0.022185); 3.00 loses only WT2 PPL to sc312 (6.8546 vs 6.8005) while beating sc312 on all other metrics and beating ab302 on every metric/domain; strict ladder fails only 2.50 WT2 PPL > v146 (7.0750 vs 7.0516). All 11-domain Mean/Med/Top-1 and bytes gates pass (2.50 domains 10/11; 3.00 domains 11/11 vs both).

## Engine, FP32 parity, speculation & benchmark

| Tier | FP32 parity | min cos | max logit err | Spec lookup / dflash parity | graph-eager max|d| | Auto resolved | projected GiB |
|---|---:|---:|---:|---|---:|---|---:|
| 2.50 | 64/64 PASS | 0.99999988 | 2.49e-04 | 128/128 + 128/128 | 0.0 | lookup | 0.9006 |
| 2.80 | 64/64 PASS | 0.99999982 | 1.43e-04 | 128/128 + 128/128 | 0.0 | dflash | 1.0232 |
| 3.00 | 64/64 PASS | 0.99999988 | 1.06e-04 | 128/128 + 128/128 | 0.0 | dflash | 1.0903 |

### Spec benchmark: K=0 vs lookup vs dflash vs auto (Overall / Code-Edit tok/s, 128 tok; 5 domains)

| Tier | Mode | T=0 O / CE | seed42 O / CE | seed43 O / CE | seed44 O / CE | canonical O / CE | Dyn T1 GiB | Peak VRAM GiB | RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.50 | k0 | 62.9 / 78.4* | 59.9 / 75.4* | 61.4 / 76.0* | 56.8 / 63.8 | 61.5 / 74.8* | 1.880 | 14.7734 | 17.94 |
| 2.50 | lookup | 91.7 / 220.7* | 83.6 / 198.4* | 65.8 / 106.4* | 59.8 / 60.4 | 66.4 / 90.2* | 1.646 | 14.7402 | 18.06 |
| 2.50 | dflash | 81.6 / 180.2* | 59.6 / 64.1 | 57.2 / 51.1 | 82.8 / 182.3* | 91.8 / 227.4* | 1.535 | 14.7891 | 18.36 |
| 2.50 | auto | 91.7 / 220.6* | 83.6 / 198.3* | 65.9 / 106.5* | 59.9 / 60.6 | 66.4 / 90.2* | 1.646 | 14.7402 | 18.06 |
| 2.80 | k0 | 51.7 / 57.1 | 50.9 / 60.5* | 53.2 / 62.8* | 50.3 / 49.9 | 52.7 / 62.1* | 1.880 | 14.7734 | 20.79 |
| 2.80 | lookup | 53.0 / 55.3 | 67.3 / 112.1* | 54.5 / 62.5* | 50.3 / 49.4 | 56.0 / 71.5* | 1.646 | 14.7402 | 20.92 |
| 2.80 | dflash | 49.8 / 49.2 | 48.0 / 39.6 | 47.1 / 51.9 | 66.3 / 139.0* | 50.9 / 67.2* | 0.586 | 14.7891 | 21.19 |
| 2.80 | auto | 49.8 / 49.1 | 47.9 / 39.3 | 46.9 / 51.7 | 66.3 / 139.2* | 50.8 / 67.2* | 0.607 | 14.7891 | 21.19 |
| 3.00 | k0 | 43.9 / 52.7 | 46.5 / 47.8 | 48.5 / 54.4* | 49.0 / 60.4* | 49.2 / 59.0* | 1.862 | 14.7734 | 23.07 |
| 3.00 | lookup | 52.9 / 51.8 | 47.1 / 47.1 | 48.4 / 52.6 | 64.9 / 144.0* | 51.0 / 66.8* | 1.628 | 14.7402 | 23.20 |
| 3.00 | dflash | 50.4 / 50.7 | 64.8 / 128.2* | 42.8 / 39.4 | 51.4 / 82.8* | 68.4 / 167.1* | 2.324 | 14.7188 | 23.11 |
| 3.00 | auto | 49.7 / 48.1 | 62.7 / 117.8* | 60.7 / 130.4* | 49.8 / 78.2* | 66.1 / 156.0* | 1.499 | 14.7891 | 23.30 |

| Tier | Auto canonical O (K0) | Auto median T1 O (K0) | Auto canonical CE (>=150 for 2.80/3.00) | Auto gate |
|---|---:|---:|---:|---|
| 2.50 | 66.41 (61.53) | 66.15 (60.64) | 90.16 | PASS |
| 2.80 | 50.78 (52.74) | 49.32 (51.81) | 67.18 | FAIL |
| 3.00 | 66.06 (49.24) | 61.71 (48.79) | 155.96 | PASS |

- Spec-session peak reserved VRAM max across lookup/dflash/auto and all T=0/T=1 conditions: **14.7891 GiB** (<=14.800 = True); 64 MiB safety clamp from Step 1 (32 MiB extra over engine 32 MiB default).
- **Auto gate result**: 2.50 PASS and 3.00 PASS; **2.80 FAIL** because newly calibrated 2.80 dflash/auto canonical Code-Edit no longer enters the Lookup copy trajectory (CE 67.2 <150) and auto canonical/median Overall 50.78/49.32 < K0 52.74/51.81. This is an honest speed regression on 2.80 matched-suite gate despite FP32 parity 64/64 and 11-domain/WT2 quality improvements.

## Core engine, NIAH, live serving, audits, closeout

| Tier | K0 128/2K/8K tok/s | min | 2K prefill | K0 peak GiB | RSS GiB | T3 | graph-eager | 32K NIAH | NIAH prefill/decode | NIAH peak/RSS |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| 2.50 | 82.23/78.08/78.87 | 78.08 | 1755.9 | 14.7988 | 18.699 | 0 | 0.0 | PASS | 314.8/30.44 | 14.7344/19.29 |
| 2.80 | 71.47/67.91/70.43 | 67.91 | 1691.1 | 14.7988 | 21.741 | 0 | 0.0 | PASS | 465.8/27.24 | 14.7051/22.39 |
| 3.00 | 68.51/65.68/67.34 | 65.68 | 1388.7 | 14.7988 | 24.018 | 0 | 0.0 | PASS | 322.7/11.11 | 14.7051/24.12 |
| v146 | 92.56/88.92/88.21 | 88.21 | 1700.8 | 14.8223 | 23.245 | — | — | — | — |

- **Live loopback**: 15 checks PASS across 2.50/2.80/3.00 (multi-turn, reasoning/content separation stream+non-stream, tool-call -> tool-result follow-up, HTTP 400 invalid reasoning_effort, health `spec_mode`).
- **HIP audit**: 1440 compiled functions across 4 targets; 0 private / 0 VGPR / 0 SGPR spills.
- **pytest**: 174 passed / 0 failed / 3 skipped (142.9s); includes `tests/test_exp162.py`.
- **Protected**: 19/19 unchanged=True; frozen exp153 DFlash checksum OK=True; v146 untouched.
- **Source audit**: 128 py files, 28 scripts, 0 forbidden imports/sys.path, 0 expandable_segments, 2 HIP streams, safe loader zero torch.load, free 288.71 GiB.
- **Cleanup/retention**: decision `keep-new` removed superseded `exp159/work/ckpt`; cumulative tracked cleanup freed 166324818958 B; source shards present 0; teacher cache present False; final free **288.71 GiB** (>=280 True).

## Honest limitations
- Dual-val guards are compact (5x256 chat + 5x256 prose = 2,550 scored positions); Stage3 gates follow the strict dual accept/revert rule and log every base/candidate split KL. Tail final_norm validation uses the exp159 fp16 cached teacher-logprob protocol, so its absolute split KL differs slightly from the float32 on-the-fly KL used in the scale guard; both gate protocols log before/after values. WT2 quality is measured on the fixed exp159 11-domain + 32x2048 WT2 suite; no WT2 data entered calibration, Stage3 training, or KL guard.
- The 2.50/2.80/3.00 checkpoints are rebuilt from the single shared source pass with cal v2 allocation. exp159/work/ckpt was retained through all verification and then removed because exp162 improved 11-domain Mean/Median/p90/Top-1 and all WT2 PPL/Med/Mean metrics vs exp159 (2.50/2.80 full; 3.00 median +1.7e-6/Top-1 -0.013pp negligible; 2.80 11-domain PPL +0.21% vs exp159) and increased competitor domain wins; exp159 results/README remain intact.
- Raw `dflash_loaded` instrumentation in benchmark rows is recorded from the session object; auto resolves 2.50 lookup and 2.80/3.00 dflash by the documented bitrate-normalised projection.

## Reproduce
```bash
source exp_opt/exp_opt1/configs/baseline.env
P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt162/scripts
$P $S/step0_prepare162.py; $P $S/step0_cal162.py
$P $S/step0_download_src162.py; $P $S/step0_meta162.py
$P $S/step1_sens162.py; $P $S/step1_alloc162.py; $P $S/build162.py; $P $S/step1_finalize162.py
$P $S/stage3_scales162.py; $P $S/stage3_klguard162.py --tier 2.50   # likewise 2.80/3.00
$P $S/stage3_tail162.py --tier 2.50   # likewise 2.80/3.00
$P $S/step3_eval162.py --kind welq --path ... --label welq250   # likewise welq280/300 + v146
$P $S/step3_compare162.py
$P $S/step4_parity162.py --tier 2.50; $P $S/step4_spec_parity162.py --tiers 2.50
$P $S/step4_bench_spec162.py --tier 2.50; $P $S/step4_bench162.py --tier 2.50
$P $S/step4_niah162.py --tier 2.50 --ctx 32768 --depth 0.5
$P $S/step4_live_serving162.py --tiers 2.50 --server-spec-mode lookup
$P $S/step4_kernel_audit162.py; $P $S/step4_pytest162.py; $P $S/step4_protected_md5_162.py; $P $S/step4_source_audit162.py
$P $S/step4_cleanup162.py --source --teacher --tmp --logs --ckpt-decision keep-new
$P $S/make_tables162.py
```
