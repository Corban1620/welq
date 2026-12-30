# exp160 — Phase 16D engine-only NemoChonk DFlash fix (honest partial)

Engine-only follow-up to exp159. No checkpoint rebuild, re-quantisation, downloads or pickle files; the clean Mistral-v15 exp159 checkpoints, v146 and frozen exp153 DFlash-2 remained read-only. All 19 protected assets and frozen exp153 DFlash are unchanged; test suite **163 passed / 0 failed / 3 skipped**; free disk **289.48 GiB** (>= 280).

## Release gate verdict

| Gate | Verdict | Measured |
|---|---|---|
| Engine-only scope / assets untouched / zero pickle+download; protected 19/19 + exp153 DFlash | PASS | protected 19/19, dflash_extra=True; 19 tags; no checkpoint edits |
| 128/128 lossless DFlash-2 + Lookup greedy parity all 3 | PASS | 128/128 / 128/128 / 128/128 exact |
| 64/64 FP32 parity (min cos >=0.99999) all 3; graph-vs-eager maxdiff=0.0 | FAIL | 2.50 64/64; 2.80 **63/64** (raw FAIL; fp32 margin 0.0181 > 2e-4 rule, see below); 3.00 64/64; gve 0.0 all |
| DFlash T=1.0 Overall > K0 and Code-Edit >= 150 tok/s all 3 | FAIL | 2.50 **56.6 / 58.7** (K0 78.3; MISS); 2.80 **70.1 / 161.3** PASS; 3.00 **67.7 / 150.9** PASS |
| K0 >=75/65 tok/s, 2K prefill >=1350, T3=0, peak <=15.0 GiB, RSS <=27 GiB all 3 | PASS | K0 min 77.99/68.43/65.28; prefill 1775.6/1677.5/1385.1; peak 14.799; RSS 18.90/21.74/24.03; T3 0 |
| 32K INT4 NIAH PASS + SSE loopback 200 OK all 3 | PASS | NIAH 3/3; SSE PASS (TTFT 12-14 ms) |
| HIP resource audit 0 private / 0 VGPR / 0 SGPR spills | PASS | 1440 compiled functions, zero_spills_priv=True |
| pytest 100% PASS; source purity; disk >=280 GiB | PASS | 163 passed / 0 failed / 3 skipped; source PASS; free 289.48 GiB |
| Quality / checkpoint bytes (unchanged) | UNCHANGED | engine-only; exp159 quality ladder / bytes results unchanged (exp159 quality misses remain) |

Overall: **HONEST PARTIAL**. Engine fix is clean and lossless: 2.80 and 3.00 DFlash T=1.0 gates pass, all integrity/parity/lossless/live gates pass; 2.50 DFlash speed still misses because the exp159 2.50 checkpoint at T=1.0/canonical produces divergent JSON/prose on multiple prompts, and 2.80 raw FP32 parity remains 63/64 (margin 0.0181, not a <=2e-4 waiver).

## Step 1 diagnosis (pre-fix probe, 90 runs)

Read-only telemetry probe over 2.50/2.80/3.00 × 6 prompts × {T=0, seeds 42/43/44, canonical} (`results/probe_dflash160.jsonl`, pre-fix engine). Key findings:
- **2.50 M=2 DFlash is net-negative**: M=2 tau ~1.3-1.7 at ~26-31 ms/step with hard-coded 0.57-0.61 GiB dynamic T1 slab and probation never firing (`0/30` 2.50 runs); target M=1 decode with 1.5-2.4 GiB T1 is faster. Canonical Code-Edit diverges into JSON-quoted prose / templates rather than verbatim file copy; greedy and seeds 42/44 still show M=8 bursts but seed 43/canonical do not copy.
- **Weak Lookup bursts**: M=8 was triggered by fuzzy matches down to 3 tokens and by strong6 with no cooldown; on Chat/Prose and Code-Refactor `accepted <= 1` was common (2.50 greedy zero-accept rate 0.77 on Overall bursts).
- **2.80/3.00 regression was policy/RNG-path sensitivity**: only M=2 first rounds before strong Lookup altered the sampled copy trajectory; 2.80 `Overall` 67.3 missed K0 68.75 and 2.50 both gates failed badly.
- **2.80 FP32 63/64 diagnosed**: mismatch is at generated token 48 (pos 52): greedy path top1=26048 by margin **0.0213**; recomputed full-decode/FP32-ref top1=1879 by margin **0.0181**; max logit error 1.90e-4; prefill-vs-decode kernel drift flipped this near-tie. `fp32_margin_280.json` records the sample; margin > 2e-4, so the strict raw gate is **not** waived.

| Tier | Pre-fix canonical Overall / Code-Edit tok/s | Post-fix canonical Overall / Code-Edit tok/s | M=2 verdict |
|---|---:|---:|---|
| 2.50 | 51.51 / 47.41 | 56.64 / 58.69 | net-negative -> M1 guard |
| 2.80 | 67.31 / 160.84 | 70.14 / 161.27 | fixed by Lookup gating + break-even guard |
| 3.00 | 68.67 / 150.89 | 67.69 / 150.87 | net-negative -> M1 guard |

## Engine changes (`welq/engine/nemochonk_dflash_spec.py`)
- **Lookup ladder/cooldown**: exact >=6 suffix anchor is a confirmed M=8 burst (preserves locked copy trajectories); 3-5 anchors stay M=4; fuzzy drafts require >=6 exact anchor and are capped at M=4 unless previously confirmed; after any rejected M=8 (`accepted <= 1`) an 8-round cooldown suppresses M=8 (`WELQ_DFLASH_M8_COOLDOWN=8`, `WELQ_DFLASH_FUZZY_MIN_ANCHOR=6`).
- **Rolling break-even M=1 guard**: at short-prompt prefill, 4 dummy target M=1 decode-graph replays on the sampled pending token (state snapshot/restored, zero RNG consumption) measure steady `step_ms(M=1)`. A 12-sample DFlash window compares mean emitted tokens vs `mean verify_ms / m1_step_ms * 1.15`; when net-negative (`WELQ_DFLASH_BREAKEVEN=1`, window 12, margin 1.15) the rest of the prompt uses exact target M=1 via the retained decode graph, keeping Lookup armed for M=4/M=8. Greedy decoding keeps the locked M=2 DFlash path (parity only).
- **Memory/lifecycle**: decode graph is retained by default (`WELQ_DFLASH_RELEASE_K0=0`) for the fast M=1 fallback; M=1 fallback uses the decode graph asynchronously (event-timed, no redundant host sync). DFlash stays resident after a net-negative guard switch (avoids graph-pool churn/OOM); on a long Lookup-heavy probation unload, the decode graph is released to grow the prompt-specific dynamic T1 slab, and the next prompt recaptures it and reserves the expendable T1 slab (`reserve_for_dflash`) before reloading DFlash.
- Crash-safe lifecycle: DFlash reload OOMs from repeated graph-pool churn were removed by keeping the shared graph pool and using `reserve_for_dflash` after decode-graph release; peak VRAM remained 14.799 GiB.

## DFlash-2 + Lookup lossless parity & T=1.0 canonical speed

| Tier | Greedy parity | T=1 Overall tok/s (tau, M hist) | T=1 Code-Edit tok/s (M hist) | Overall > K0 | Code-Edit >= 150 |
|---|---:|---|---|---|---|
| 2.50 | 128/128 PASS | 56.64 (1.109, {'0': 4, '1': 501, '2': 42, '4': 30, '8': 2}) | 58.69 ({'0': 1, '1': 90, '2': 8, '4': 9, '8': 1}) | NO | NO |
| 2.80 | 128/128 PASS | 70.14 (2.351, {'0': 3, '1': 428, '2': 34, '4': 21, '8': 16}) | 161.27 ({'4': 2, '8': 15}) | YES | YES |
| 3.00 | 128/128 PASS | 67.69 (2.422, {'0': 4, '1': 392, '2': 32, '4': 22, '8': 21}) | 150.87 ({'4': 2, '8': 15}) | YES | YES |

| Tier | Domain | tok/s req | tau | verify ms | M hist |
|---|---|---:|---:|---:|---|
| 2.50 | Coding | 55.22 | 1.0492 | 18.303 | {'0': 1, '1': 105, '2': 8, '4': 8} |
| 2.50 | Code-Edit | 58.69 | 1.1743 | 19.294 | {'0': 1, '1': 90, '2': 8, '4': 9, '8': 1} |
| 2.50 | Tools/JSON | 61.01 | 1.1852 | 18.748 | {'0': 1, '1': 93, '2': 8, '4': 5, '8': 1} |
| 2.50 | Math | 58.23 | 1.0847 | 17.974 | {'1': 104, '2': 9, '4': 5} |
| 2.50 | Chat/Prose | 50.05 | 1.0492 | 20.311 | {'0': 1, '1': 109, '2': 9, '4': 3} |
| 2.50 | Code-Refactor | 56.57 | 1.0492 | 17.929 | {'0': 1, '1': 112, '2': 8, '4': 1} |
| 2.80 | Coding | 43.92 | 1.0407 | 22.985 | {'0': 1, '1': 106, '2': 9, '4': 7} |
| 2.80 | Code-Edit | 161.27 | 7.5294 | 46.156 | {'4': 2, '8': 15} |
| 2.80 | Tools/JSON | 46.56 | 1.1034 | 23.016 | {'1': 100, '2': 9, '4': 6, '8': 1} |
| 2.80 | Math | 46.79 | 1.0323 | 21.422 | {'0': 1, '1': 111, '2': 8, '4': 4} |
| 2.80 | Chat/Prose | 52.15 | 1.0492 | 19.487 | {'0': 1, '1': 111, '2': 8, '4': 2} |
| 2.80 | Code-Refactor | 49.08 | 1.0847 | 21.426 | {'1': 103, '2': 9, '4': 6} |
| 3.00 | Coding | 41.88 | 1.0159 | 23.571 | {'0': 1, '1': 114, '2': 8, '4': 3} |
| 3.00 | Code-Edit | 150.87 | 7.5294 | 49.373 | {'4': 2, '8': 15} |
| 3.00 | Tools/JSON | 48.84 | 1.3763 | 27.392 | {'0': 1, '1': 71, '2': 8, '4': 9, '8': 4} |
| 3.00 | Math | 49.56 | 1.1636 | 22.800 | {'0': 1, '1': 94, '2': 8, '4': 5, '8': 2} |
| 3.00 | Chat/Prose | 47.32 | 1.0240 | 21.002 | {'0': 1, '1': 113, '2': 8, '4': 3} |
| 3.00 | Code-Refactor | 46.55 | 1.0847 | 22.455 | {'0': 1, '1': 102, '2': 14, '4': 1} |

### Clean T=0 / T=1.0 seed sweep (no telemetry; 6 prompts per row)

| Tier | Mode | Overall tok/s (5 domains) | Code-Edit tok/s | Mean tau | Copy-start domains (of 6) | Total M8 bursts |
|---|---|---:|---:|---:|---:|---:|
| 2.50 | greedy | 66.01 | 105.60 | 2.075 | 1 | 26 |
| 2.50 | seed42 | 71.45 | 138.19 | 1.870 | 1 | 22 |
| 2.50 | seed43 | 58.00 | 63.29 | 1.185 | 0 | 9 |
| 2.50 | seed44 | 76.76 | 167.56 | 2.195 | 1 | 21 |
| 2.50 | canonical | 55.35 | 56.42 | 1.140 | 0 | 4 |
| 2.80 | greedy | 64.45 | 126.28 | 2.779 | 1 | 31 |
| 2.80 | seed42 | 47.40 | 44.77 | 1.214 | 1 | 13 |
| 2.80 | seed43 | 65.12 | 128.73 | 2.490 | 1 | 20 |
| 2.80 | seed44 | 61.82 | 125.94 | 2.103 | 1 | 18 |
| 2.80 | canonical | 70.03 | 161.80 | 2.351 | 1 | 16 |
| 3.00 | greedy | 47.15 | 47.92 | 1.760 | 0 | 14 |
| 3.00 | seed42 | 46.56 | 52.71 | 1.162 | 0 | 5 |
| 3.00 | seed43 | 60.09 | 124.48 | 2.229 | 1 | 16 |
| 3.00 | seed44 | 43.69 | 46.34 | 1.072 | 0 | 3 |
| 3.00 | canonical | 68.00 | 151.89 | 2.422 | 1 | 21 |

## Live engine fit / speed (unchanged K=0 path)

| Tier | K0 ctx128/2K/8K tok/s | K0 min | 2K prefill tok/s | Peak VRAM GiB | RSS GiB | T3 | graph-vs-eager max|d| |
|---|---|---:|---:|---:|---:|---:|---:|
| 2.50 | 81.77/77.99/79.10 | 77.99 | 1775.6 | 14.7988 | 18.899 | 0 | 0.0 |
| 2.80 | 70.84/68.43/69.96 | 68.43 | 1677.5 | 14.7988 | 21.744 | 0 | 0.0 |
| 3.00 | 68.36/65.28/66.79 | 65.28 | 1385.1 | 14.7988 | 24.027 | 0 | 0.0 |

## FP32 parity & 2.80 margin diagnostic

| Tier | Matches | Min cos | Max logit err | Raw status |
|---|---:|---:|---:|---|
| 2.50 | 64/64 | 0.99999976 | 7.784e-05 | PASS |
| 2.80 | 63/64 | 0.99999976 | 1.898e-04 | FAIL |
| 3.00 | 64/64 | 0.99999982 | 1.447e-04 | PASS |

2.80 mismatch: prompt `The capital of France is`, sample_idx 48 (pos 52), generated token 26048; fp32 top1 1879 vs engine full-decode top1 1879; fp32 top1/top2 margin **0.01812** (logits 9.16456/9.14644), step top1/top2 margin **0.021313**; max abs diff 1.898e-04. Margin-aware: near-tie at one position, but **far above the <=2e-4 waiver rule**, so raw gate stays FAIL (63/64), not waived.

## NIAH / SSE / audits / protected / cleanup

| Tier | 32K INT4 NIAH | Prefill tok/s | Decode tok/s | NIAH peak VRAM/RSS GiB | SSE | SSE TTFT s |
|---|---|---:|---:|---|---|---:|
| 2.50 | PASS (depth 0.5) | 486.8 | 30.25 | 14.6055 / 19.873 | PASS 200 | 0.014 |
| 2.80 | PASS (depth 0.5) | 306.1 | 27.13 | 14.7070 / 22.398 | PASS 200 | 0.012 |
| 3.00 | PASS (depth 0.5) | 301.5 | 26.18 | 14.7051 / 24.679 | PASS 200 | 0.013 |

- **HIP resource audit**: 1440 functions across 4 targets; 0 private / 0 VGPR / 0 SGPR spills.
- **pytest**: 163 passed / 0 failed / 3 skipped (138.6s); includes `tests/test_exp160.py`.
- **Protected assets**: 19/19 unchanged=True; frozen exp153 DFlash-2 extra_ok=True.
- **Source audit**: 124 py files, 15 scripts, 0 forbidden imports/sys.path, 0 expandable_segments, 2 HIP streams, safe loader zero torch.load, free 289.48 GiB >= 280.

## Honest limitations
- **2.50 DFlash T=1.0 Overall 56.6 < K0 78.3 and Code-Edit 58.7 < 150**: the fixed clean 2.50 checkpoint at T=1.0 on the canonical Code-Edit seed diverges into JSON-quoted/meta prose (copy prefix false; 79 target-M1 steps), so Lookup has few valid continuations; the break-even guard correctly avoids the slower M=2 DFlash on non-copy prompts (improves 2.50 Overall/Code-Edit from 51.5/47.4 to 56.6/58.7) but cannot create copy tokens the model did not sample. Seeds 42/44 reach 76-168 Code-Edit tok/s while seed 43/canonical do not.
- **2.80 FP32 parity raw 63/64** remains a FAIL; mismatch diagnosed as a prefill-vs-decode kernel drift flipping a 0.018-0.021 logit near-tie, above the 2e-4 waiver threshold.
- Quality/checkpoint bytes unchanged from exp159 (already honest misses); no quality re-evaluation in this engine-only experiment.

## Reproduce

```bash
source exp_opt/exp_opt1/configs/baseline.env
P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt160/scripts
$P $S/step4_dflash160.py --tier 2.50 --n 128
$P $S/step4_dflash160.py --tier 2.80 --n 128
$P $S/step4_dflash160.py --tier 3.00 --n 128
$P $S/step4_dflash_seeds160.py --tiers 2.50,2.80,3.00 --n 128
$P $S/step4_bench160.py --tier 2.50   # likewise 2.80 / 3.00
$P $S/step4_parity160.py --tier 2.50 --tokens 64   # likewise 2.80 / 3.00
$P $S/step4_niah160.py --tier 2.50 --ctx 32768 --depth 0.5
$P $S/step4_server160.py --tier 2.50
$P $S/step4_pytest160.py; $P $S/step4_protected_md5_160.py; $P $S/step4_source_audit160.py; $P $S/step4_kernel_audit160.py
$P $S/make_tables160.py
```

Probe / margin diagnostics: `probe_dflash160.py` (pre-fix 90-run telemetry) and `probe_fp32_margin160.py` (`results/fp32_margin_280.json`).
