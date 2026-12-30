# exp160 — Phase 16D engine-only NemoChonk DFlash fix (honest partial)

Engine-only follow-up to exp159. No checkpoint rebuild, re-quantisation, downloads or pickle files; the clean Mistral-v15 exp159 checkpoints, v146 and frozen exp153 DFlash-2 remained read-only. All 19 protected assets and frozen exp153 DFlash are unchanged; test suite **163 passed / 0 failed / 3 skipped**; free disk **289.50 GiB** (>= 280).

## Release gate verdict (exact exp160 prompt gates)

| Gate | Verdict | Measured |
|---|---|---|
| Engine-only scope / assets untouched / zero pickle+download; protected 19/19 + exp153 DFlash | PASS | protected 19/19, dflash_extra=True; no checkpoint edits |
| 128/128 greedy DFlash parity all 3; graph-vs-eager == 0.0 all 3 | PASS | 128/128 all; gve 0.0 all |
| 64/64 FP32 parity (min cos >= 0.99999) all 3 | FAIL | 2.50 64/64; 2.80 **63/64 raw FAIL** (fp32 margin 0.01812 > 2e-4; not waived); 3.00 64/64 |
| Multi-seed T=1.0 no-regression floor: median Overall >= K0 (78.3/68.8/65.0), worst seed <=2% below K0; Code-Edit >=150 across T=0 and median T=1.0 | FAIL | 2.50 med/worst O 64.73/55.35 CE T0/med 105.60/100.74; 2.80 63.47/47.40 CE 126.28/127.33; 3.00 53.32/43.69 CE 47.92/88.59 — ALL 3 tiers miss floors and CE gates |
| Canonical exp159 T=1.0 DFlash: Overall>K0 and Code-Edit>=150 all 3 | FAIL | 2.50 **56.64/58.69** MISS; 2.80 **70.14/161.27** PASS; 3.00 **67.69/150.87** PASS |
| Core K=0 >=75/65/65, 2K prefill, peak VRAM <=14.80 GiB, RSS <=27 GiB, T3=0 | PASS | K0 min 77.99/68.43/65.28; prefill 1775.6/1677.5/1385.1; K0 peak 14.7988; RSS 18.90/21.74/24.03; T3 0 (DFlash session peak 14.8477 >14.80 by 0.048 GiB, see note) |
| v146 regression K=0 >=88.0 @128 and >=78.0 @8K | PASS | 92.76 / 88.14 tok/s |
| 32K INT4 NIAH PASS + SSE loopback 200 OK all 3 | PASS | NIAH 3/3; SSE 3/3 (TTFT 12-14 ms) |
| HIP resource audit 0 private / 0 VGPR / 0 SGPR spills | PASS | 1440 compiled functions, zero_spills_priv=True |
| pytest 100% PASS; source purity; zero stray temp; disk >=280 GiB | PASS | 163 passed / 0 failed / 3 skipped; source PASS; free 289.50 GiB |
| Quality / checkpoint bytes (unchanged) | UNCHANGED | engine-only; exp159 quality/bytes results unchanged (exp159 quality misses remain) |

Overall: **HONEST PARTIAL**. All integrity, lossless parity, K=0/prefill/VRAM/RSS/T3, NIAH/SSE, audit, pytest, protected/source gates pass, and canonical T=1.0 DFlash now passes 2.80 and 3.00. Multi-seed Overall/Code-Edit recovery floors miss on all 3 tiers, 2.50 canonical DFlash still misses, 2.80 raw FP32 parity remains 63/64 (margin 0.01812, not waived), and DFlash session peak is 14.8477 GiB (K=0 bench peak 14.7988 GiB).

## Step 1 diagnosis (read-only pre-fix probe, 90 runs)

`results/probe_dflash160.jsonl` (pre-fix engine; 2.50/2.80/3.00 × 6 prompts × T=0/seeds 42/43/44/canonical).

| Tier | Mean M=2 tau (probe) | M=8 bursts / zero-accept<=1 | Rows probation fired | Dyn T1 max GiB | Canonical CE tok/tau / prefix |
|---|---:|---|---:|---:|---|
| 2.50 | 1.48 | 285 / 178 (62.5%) | 0/30 | 0.607 | 47.54 / 1.68 / ```` | [ "We should not change the retrie` |
| 2.80 | 1.53 | 285 / 167 (58.6%) | 1/30 | 1.507 | 161.91 / 7.53 / ````[/THINK]def load_config(path):
    cf` |
| 3.00 | 1.53 | 245 / 130 (53.1%) | 1/30 | 1.550 | 152.52 / 7.53 / ````[/THINK]def load_config(path):
    cf` |

- **2.50 M=2 DFlash net-negative**: M=2 tau ~1.3-1.7 at ~26-31 ms/step, dynamic T1 only 0.57-0.61 GiB, probation 0/30; canonical Code-Edit diverges into JSON-quoted/meta prose (no verbatim copy). Greedy/seeds 42/44 still burst; seed 43/canonical mostly do not.
- **Weak bursts**: fuzzy matches down to 3 tokens + no cooldown; 2.50 greedy Overall zero-accept rate 0.77 (77%).
- **2.80/3.00 trajectory sensitivity**: early M=2 RNG path before strong Lookup; canonical 2.80 Overall 67.3 < K0 68.75.
- **2.80 FP32 63/64 diagnostic**: mismatch token 48/pos 52; greedy step top1=26048 margin **0.021313**; full-decode/FP32-ref top1=1879 margin **0.01812**; max logit err 1.90e-4. Margin >2e-4 => strict raw gate stays **FAIL**, not waived.

## Engine changes (`welq/engine/nemochonk_dflash_spec.py`)
- **Lookup ladder/cooldown**: exact >=6 anchor is a confirmed M=8 hit; 3-5 stays M=4; fuzzy requires >=6 exact anchor, capped M=4 unless previously confirmed; rejected M=8 (`accepted<=1`) arms 8-round cooldown. Greedy keeps locked M=2 DFlash path.
- **Rolling break-even M=1 guard**: 4 dummy decode-graph replays on pending at prefill (snapshot/restored, zero RNG) measure steady `step_ms(M=1)`; 12-sample DFlash window compares mean emitted vs `mean verify_ms / m1_step_ms * 1.15`. Net-negative prompts switch to exact target M=1 via retained decode graph while zero-VRAM Lookup M=4/M=8 remains armed.
- **Memory/lifecycle**: decode graph retained (`WELQ_DFLASH_RELEASE_K0=0`); DFlash stays resident on guard fallback (no mid-prompt graph-pool churn/OOM); on long Lookup-heavy probation unload, decode graph is released to grow prompt-specific dynamic T1, next prefill recaptures it and reserves T1 before DFlash reload. Async event-timed verify removes redundant host syncs.

### Before -> after: T=0 and multi-seed T=1.0 (Overall / Code-Edit tok/s)

| Tier | Mode | Overall pre -> post | Code-Edit pre -> post |
|---|---|---:|---:|
| 2.50 | greedy (T=0) | 64.26 -> 66.01 | 108.38 -> 105.60 |
| 2.50 | seed42 (T=1.0) | 62.31 -> 71.45 | 132.06 -> 138.19 |
| 2.50 | seed43 (T=1.0) | 54.80 -> 58.00 | 58.28 -> 63.29 |
| 2.50 | seed44 (T=1.0) | 76.18 -> 76.76 | 168.64 -> 167.56 |
| 2.50 | canonical (T=1.0) | 51.69 -> 55.35 | 47.54 -> 56.42 |
| 2.80 | greedy (T=0) | 62.32 -> 64.45 | 127.02 -> 126.28 |
| 2.80 | seed42 (T=1.0) | 43.67 -> 47.40 | 42.73 -> 44.77 |
| 2.80 | seed43 (T=1.0) | 62.82 -> 65.12 | 129.40 -> 128.73 |
| 2.80 | seed44 (T=1.0) | 60.49 -> 61.82 | 126.45 -> 125.94 |
| 2.80 | canonical (T=1.0) | 67.62 -> 70.03 | 161.91 -> 161.80 |
| 3.00 | greedy (T=0) | 47.56 -> 47.15 | 48.19 -> 47.92 |
| 3.00 | seed42 (T=1.0) | 54.47 -> 46.56 | 79.74 -> 52.71 |
| 3.00 | seed43 (T=1.0) | 59.51 -> 60.09 | 125.94 -> 124.48 |
| 3.00 | seed44 (T=1.0) | 38.52 -> 43.69 | 39.21 -> 46.34 |
| 3.00 | canonical (T=1.0) | 69.19 -> 68.00 | 152.52 -> 151.89 |

### Multi-seed gate summary (T=0 + T=1.0 seeds 42/43/44/canonical)

| Tier | T=0 Overall / CE | T=1 median Overall (flush floor) | T=1 worst Overall (2% floor) | T=1 median CE | Gates |
|---|---:|---|---:|---:|---|
| 2.50 | 66.01 / 105.60 | 64.73 (>= 78.3) | 55.35 (>= 76.73) | 100.74 (>=150) | FAIL |
| 2.80 | 64.45 / 126.28 | 63.47 (>= 68.8) | 47.40 (>= 67.42) | 127.33 (>=150) | FAIL |
| 3.00 | 47.15 / 47.92 | 53.32 (>= 65.0) | 43.69 (>= 63.70) | 88.59 (>=150) | FAIL |

Per-mode 4-seed detail is in `results/step4_dflash_seeds160.jsonl`; e.g. 2.50 CE seeds 42/43/44/canonical = 138.2/63.3/167.6/56.4; 2.80 = 44.8/128.7/125.9/161.8; 3.00 = 52.7/124.5/46.3/151.9. Seed-dependent copy divergence is the dominant cause.

## Canonical exp159 T=1.0 DFlash speed and seed sweep

| Tier | Greedy parity | Canonical Overall tok/s (tau, M hist) | Canonical Code-Edit tok/s (M hist) | Overall > K0 | CE >= 150 |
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

## Live engine fit / speed and v146 regression

| Tier | K0 ctx128/2K/8K tok/s | K0 min | 2K prefill tok/s | Peak VRAM GiB | RSS GiB | T3 | graph-eager max|d| |
|---|---|---:|---:|---:|---:|---:|---:|
| 2.50 | 81.77/77.99/79.10 | 77.99 | 1775.6 | 14.7988 | 18.899 | 0 | 0.0 |
| 2.80 | 70.84/68.43/69.96 | 68.43 | 1677.5 | 14.7988 | 21.744 | 0 | 0.0 |
| 3.00 | 68.36/65.28/66.79 | 65.28 | 1385.1 | 14.7988 | 24.027 | 0 | 0.0 |
| v146 | 92.76/89.12/88.14 | 88.14 | 1473.5 | 14.8223 | 23.378 | — | — |

DFlash session peak reserved VRAM was 14.8477 GiB across all three tiers (DFlash weights + retained graphs + dynamic T1), 0.0477 GiB above the 14.80 gate if the gate is applied to the session rather than K=0 bench (14.7988 GiB); RSS 18.64/21.19/23.47 GiB <=27.

## FP32 parity & 2.80 margin diagnostic

| Tier | Matches | Min cos | Max logit err | Raw status |
|---|---:|---:|---:|---|
| 2.50 | 64/64 | 0.99999976 | 7.784e-05 | PASS |
| 2.80 | 63/64 | 0.99999976 | 1.898e-04 | FAIL |
| 3.00 | 64/64 | 0.99999982 | 1.447e-04 | PASS |

2.80 mismatch: `The capital of France is`, sample_idx 48 (pos 52), generated token 26048; fp32 top1 1879 vs engine full-decode top1 1879; fp32 top1/top2 margin **0.01812**, step top1/top2 margin **0.021313**, max abs diff 1.898e-04. Margin-aware: near-tie at one position but far above <=2e-4 waiver rule -> raw gate FAIL (63/64), not waived.

## NIAH / SSE / audits / protected / cleanup

| Tier | 32K INT4 NIAH | Prefill tok/s | Decode tok/s | NIAH peak VRAM/RSS GiB | SSE | SSE TTFT s |
|---|---|---:|---:|---|---|---:|
| 2.50 | PASS (depth 0.5) | 486.8 | 30.25 | 14.6055 / 19.873 | PASS 200 | 0.014 |
| 2.80 | PASS (depth 0.5) | 306.1 | 27.13 | 14.7070 / 22.398 | PASS 200 | 0.012 |
| 3.00 | PASS (depth 0.5) | 301.5 | 26.18 | 14.7051 / 24.679 | PASS 200 | 0.013 |

- **HIP resource audit**: 1440 functions across 4 targets; 0 private / 0 VGPR / 0 SGPR spills.
- **pytest**: 163 passed / 0 failed / 3 skipped (138.6s); includes `tests/test_exp160.py`.
- **Protected assets**: 19/19 unchanged=True; frozen exp153 DFlash-2 extra_ok=True; exp159/v146 read-only.
- **Source audit**: 124 py files, 15 scripts, 0 forbidden imports/sys.path, 0 expandable_segments, 2 HIP streams, safe loader zero torch.load, free 289.50 GiB >= 280; exp160/work logs removed.

## Honest limitations
- **Multi-seed gate FAIL all tiers**: median/worst Overall 64.73/55.35 (2.50), 63.47/47.40 (2.80), 53.32/43.69 (3.00) vs K0 floors 78.3/68.8/65.0; T=0 Code-Edit 105.6/126.28/47.92 and median T=1.0 CE 100.74/127.33/88.59 vs >=150. Copy-dependent Code-Edit trajectories swing by seed; non-copy prompts remain structurally capped by the tiny dynamic T1 slab while DFlash stays resident (0.57-0.61 GiB) plus the prefill replay probes and 12-round guard calibration.
- **2.50 canonical T=1.0** Overall 56.64 / Code-Edit 58.69 MISS: canonical seed samples JSON-quoted/meta prose (copy_prefix false), so lossless Lookup cannot reach >=150; improved from 51.51/47.41.
- **2.80 raw FP32 parity 63/64 FAIL**: documented prefill-vs-decode near-tie, margin 0.01812 > 2e-4 waiver rule.
- **DFlash session peak VRAM 14.8477 GiB** exceeds 14.80 by 0.048 GiB (K=0 bench peak 14.7988 passes); documented rather than hidden.
- Quality/checkpoint bytes unchanged from exp159 (already honest misses); no quality re-evaluation in this engine-only experiment.
- v146 regression K0 92.76@128/88.14@8K PASS; no v146 checkpoint changes.

## Reproduce

```bash
source exp_opt/exp_opt1/configs/baseline.env
P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt160/scripts
$P $S/step4_dflash160.py --tier 2.50 --n 128   # likewise 2.80 / 3.00
$P $S/step4_dflash_seeds160.py --tiers 2.50,2.80,3.00 --n 128
$P $S/step4_bench160.py --tier 2.50           # likewise 2.80 / 3.00 / v146
$P $S/step4_parity160.py --tier 2.50 --tokens 64   # likewise 2.80 / 3.00
$P $S/step4_niah160.py --tier 2.50 --ctx 32768 --depth 0.5   # likewise 2.80 / 3.00
$P $S/step4_server160.py --tier 2.50   # likewise 2.80 / 3.00
$P $S/step4_pytest160.py; $P $S/step4_protected_md5_160.py; $P $S/step4_source_audit160.py; $P $S/step4_kernel_audit160.py
$P $S/make_tables160.py
```

Diagnostics: `probe_dflash160.py` (pre-fix 90-run telemetry), `probe_fp32_margin160.py` (`results/fp32_margin_280.json`).
