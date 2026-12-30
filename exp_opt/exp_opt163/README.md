# exp163 — WELQ v1.0.0: raw-headroom auto, CLI/server polish, release packaging & full verification

**Overall: PASS.** Engine/CLI/server/packaging only; exp162 locked checkpoints (2.50/2.80/3.00) were **not** modified, rebuilt, or re-quantised. Zero downloads, zero pickled `.pt` files, protected assets unchanged, free disk >=280 GiB. NemoChonk is release-ready; **no `v1.0.0` git tag yet** — tagging is pending the Cascade 3 and Glimmer engine passes.

## Part C release gate verdict

| Gate | Verdict | Measured |
|---|---|---|
| Lossless parity 128/128 lookup+dflash+auto all 3; graph-eager 0.0 | PASS | 2.50 lookup/dflash/auto 128/128 each; 2.80 lookup/dflash/auto 128/128 each; 3.00 lookup/dflash/auto 128/128 each; graph-eager [0.0, 0.0, 0.0] |
| FP32 parity 64/64 all 3 (min cos >=0.99999) | PASS | 2.50 64/64 cos 0.99999988 maxerr 2.49e-04; 2.80 64/64 cos 0.99999982 maxerr 1.43e-04; 3.00 64/64 cos 0.99999988 maxerr 1.06e-04 |
| Matched-suite auto (lookup all 3 on 16GB; no-regression vs K0 strict canonical+median T1, >=99.5% tolerance) | PASS | 2.50 canon 66.40 vs K0 61.49, medT1 66.11 vs 60.60, min ratio 1.0552; 2.80 canon 56.08 vs K0 52.62, medT1 55.31 vs 51.75, min ratio 1.0006; 3.00 canon 51.02 vs K0 49.17, medT1 49.78 vs 48.75, min ratio 1.0004 |
| Spec peak <=14.800 GiB, T3=0; explicit 3.00 dflash <=14.800 & canonical Code-Edit >=150 | PASS | spec peak 14.7891 GiB, T3 zero=True; 3.00 dflash peak 14.7891 GiB, CE 155.76 |
| Core K0 min >=75/65/65 tok/s, 2K prefill >=1350, K0 peak <=14.80, RSS <=27, v146 >=88/78 | PASS | K0 min 78.00/67.89/65.08, prefill 1756.5/1687.1/1393.0, peak 14.7988, RSS max 23.98; v146 92.78/88.17 |
| 32K INT4 NIAH 3/3; live SSE all 3 auto + parallel tools + explicit 3.00 dflash | PASS | NIAH ['PASS', 'PASS', 'PASS']; live 24 checks pass=True (auto health all lookup, dflash smoke PASS, parallel tools PASS) |
| CLI audit (version, info all tiers, run auto, bench lookup) | PASS | 6 checks pass=True; `welq info` JSON + text + `welq run/bench` banners/spec telemetry |
| HIP 0 private/spills | PASS | 1440 compiled functions, zero_spills_priv=True |
| Full pytest 0 failed; protected 19/19 + exp153/exp162 read-only verifies | PASS | pytest 179 passed/0 failed/3 skipped; protected 19/19 unchanged=True, exp162 SHA256SUMS 3/3 OK=True, exp153 OK=True |
| Source audit 0 forbidden/0 torch.load/0 `.pt`; disk >=280 GiB | PASS | source 129 py/17 scripts/0 forbidden/0 `.pt`/streams 2; free 288.6879 GiB |

## Part A — raw post-DFlash VRAM headroom routing

`raw = max(0, WELQ_DYN_T1_BUDGET_GIB - reserved_GiB - safety_GiB - DFLASH_FOOTPRINT_GIB)`; `auto -> lookup` iff `raw < WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB` (default `1.0 GiB`), else `dflash`. No bitrate scaling and no tier-name policy. Explicit `--spec-mode dflash|lookup|off` bypasses auto. Canonical 16 GB speculative runtime defaults: T1 reserve `6.60 GiB`, dynamic-T1 budget `14.80 GiB`, safety `64 MiB`, frozen DFlash footprint `0.95 GiB`.

| Tier | Auto requested | Auto resolved | raw post-DFlash headroom (GiB) | lookup enabled | dflash loaded |
|---|---|---|---:|---|---|
| 2.50 | auto | lookup | 0.8991 | True | False |
| 2.80 | auto | lookup | 0.8991 | True | False |
| 3.00 | auto | lookup | 0.8814 | True | False |

Telemetry consistently reports `requested_spec_mode`, `resolved_spec_mode`, `raw_post_dflash_headroom_gib`, `lookup_enabled`, `dflash_loaded` in server `/health`, CLI `spec:` JSON, startup banner/`welq info`, and benchmark rows. Default server live health raw headroom was ~0.90 GiB on all three tiers (`auto -> lookup`).

## Locked release assets (exp162 checkpoints, read-only)

| Tier | Path | Text bytes | Ceiling B | Slack B | Files | SHA256SUMS verified |
|---|---|---:|---:|---:|---:|---|
| 2.50 | `exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw` | 31,002,134,974 | 31,002,202,991 | 68,017 | 53 | 51/51 |
| 2.80 | `exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.80bpw` | 34,383,792,574 | 34,383,875,730 | 83,156 | 53 | 51/51 |
| 3.00 | `exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_3.00bpw` | 36,839,033,278 | 36,839,048,866 | 15,588 | 53 | 51/51 |

- Frozen **v146** reference: `exp_opt/exp_opt146/work/welq_nemochonk_v146`, text bytes 28,142,828,818 <= ceiling 28,162,207,394 (metadata read-only match=True).
- Frozen **exp153 DFlash-2 INT8** drafter: `exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8`, model `972,815,744` B, MD5 `1c0a377f74a7ca493f8ddba21bfc9e73`, SHA256 `6e0eab3488a4ed57792514d94d1fcd42cc9cc2f38570e840f08512dacadef1a1` (read-only checksum verified).
- Release manifest: `exp_opt/exp_opt163/results/v1_0_manifest.json`; gates: `exp_opt/exp_opt163/results/gates163.json`.

## Quality (locked exp162; honest limitations recorded, unchanged by exp163)

| Model | Text bytes | 11d Mean KL | 11d Med KL | 11d p90 KL | Top-1 % | PPL | WT2 PPL | WT2 Med KL | WT2 Mean KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WELQ 2.50 | 31,002,134,974 | 0.012877 | 0.000575 | 0.031557 | 97.010 | 1.8866 | 7.0750 | 0.022990 | 0.059757 |
| WELQ 2.80 | 34,383,792,574 | 0.008016 | 0.000343 | 0.018433 | 97.546 | 1.8865 | 6.9232 | 0.013698 | 0.039196 |
| WELQ 3.00 | 36,839,033,278 | 0.005871 | 0.000261 | 0.013648 | 97.933 | 1.8848 | 6.8546 | 0.010014 | 0.028419 |
| v146 | 28,142,828,818 | 0.019670 | 0.001005 | 0.053592 | 96.074 | 1.8969 | 7.0516 | 0.027255 | 0.060716 |
| sc260 | 31,861,196,450 | 0.018263 | 0.000878 | 0.046258 | 96.168 | 1.9050 | 6.9534 | 0.022185 | 0.046026 |
| sc312 | 37,912,790,690 | 0.008986 | 0.000430 | 0.023363 | 97.359 | 1.8860 | 6.8005 | 0.012268 | 0.023790 |
| ab302 | 38,151,859,874 | 0.010683 | 0.000495 | 0.022803 | 97.155 | 1.8970 | 6.8556 | 0.012415 | 0.037042 |

- **Locked quality verdict remains HONEST PARTIAL**: 2.50 loses WT2 PPL/median KL to sc260 (`7.0750` vs `6.9534`; `0.022990` vs `0.022185`) and WT2 PPL to v146 (`7.0516`); 3.00 loses only WT2 PPL to sc312 (`6.8546` vs `6.8005`) while beating sc312 on every other metric and all 11 domains, and beats ab302 on every metric/domain. All 11-domain Mean/Median/Top-1 and byte ceilings pass; strict WT2 ladder fails only 2.50 WT2 PPL. v1.0 does not alter or hide these locked exp162 quality results.

## Parity, speculation & matched-suite speed

| Tier | FP32 parity | min cos | max logit err | lookup / dflash / auto parity | graph-eager max|d| | auto raw GiB | auto resolved |
|---|---:|---:|---:|---|---:|---:|---|
| 2.50 | 64/64 PASS | 0.99999988 | 2.49e-04 | 128/128 + 128/128 + 128/128 | 0.0 | 0.8991 | lookup |
| 2.80 | 64/64 PASS | 0.99999982 | 1.43e-04 | 128/128 + 128/128 + 128/128 | 0.0 | 0.8991 | lookup |
| 3.00 | 64/64 PASS | 0.99999988 | 1.06e-04 | 128/128 + 128/128 + 128/128 | 0.0 | 0.8814 | lookup |

### Matched suite: K=0 vs lookup vs dflash vs auto (Overall / Code-Edit tok/s, 128 tok; 5 domains; T=0/T=1)

| Tier | Mode | T=0 O / CE | seed42 O / CE | seed43 O / CE | seed44 O / CE | canonical O / CE | Dyn T1 GiB | Peak VRAM GiB | RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.50 | k0 | 62.9 / 78.3* | 59.9 / 75.3* | 61.3 / 75.9* | 56.7 / 63.7 | 61.5 / 74.7* | 1.880 | 14.7734 | 17.73 |
| 2.50 | lookup | 91.5 / 220.0* | 83.5 / 198.1* | 65.8 / 106.4* | 59.8 / 60.4 | 66.3 / 90.0* | 1.646 | 14.7402 | 17.86 |
| 2.50 | dflash | 81.4 / 179.4* | 59.5 / 64.0 | 57.3 / 51.5 | 82.8 / 182.7* | 91.8 / 227.2* | 1.535 | 14.7891 | 18.16 |
| 2.50 | auto | 91.6 / 220.4* | 83.6 / 198.2* | 65.8 / 106.3* | 59.9 / 60.6 | 66.4 / 90.0* | 1.646 | 14.7402 | 17.86 |
| 2.80 | k0 | 51.7 / 57.1 | 50.9 / 60.5* | 53.2 / 62.7* | 50.3 / 49.9 | 52.6 / 61.9* | 1.880 | 14.7734 | 20.79 |
| 2.80 | lookup | 53.0 / 55.3 | 67.3 / 112.1* | 54.5 / 62.5* | 50.3 / 49.4 | 56.0 / 71.5* | 1.646 | 14.7402 | 20.91 |
| 2.80 | dflash | 49.7 / 49.1 | 47.8 / 39.3 | 45.1 / 42.5 | 66.2 / 139.1* | 50.8 / 67.1* | 0.607 | 14.7891 | 21.19 |
| 2.80 | auto | 53.0 / 55.3 | 67.4 / 112.1* | 54.5 / 62.5* | 50.3 / 49.4 | 56.1 / 71.5* | 1.646 | 14.7402 | 20.92 |
| 3.00 | k0 | 49.5 / 52.7 | 46.5 / 47.8 | 48.5 / 54.4* | 49.0 / 60.3* | 49.2 / 58.9* | 1.862 | 14.7734 | 23.07 |
| 3.00 | lookup | 52.9 / 51.8 | 47.1 / 47.1 | 48.4 / 52.7 | 64.9 / 143.8* | 50.9 / 66.7* | 1.628 | 14.7402 | 23.19 |
| 3.00 | dflash | 49.7 / 48.1 | 62.7 / 117.8* | 60.7 / 130.3* | 49.8 / 78.2* | 66.0 / 155.8* | 1.499 | 14.7891 | 23.30 |
| 3.00 | auto | 53.0 / 51.8 | 47.2 / 47.2 | 48.5 / 52.9 | 65.1 / 143.9* | 51.0 / 66.8* | 1.628 | 14.7402 | 23.11 |

| Tier | Auto canonical O (K0) | Auto median T1 O (K0) | Min condition ratio | Auto gate |
|---|---:|---:|---:|---|
| 2.50 | 66.40 (61.49) | 66.11 (60.60) | 1.0552 | PASS |
| 2.80 | 56.08 (52.62) | 55.31 (51.75) | 1.0006 | PASS |
| 3.00 | 51.02 (49.17) | 49.78 (48.75) | 1.0004 | PASS |

- Spec-session peak reserved VRAM max (lookup/dflash/auto all conditions) **14.7891 GiB <=14.800**, T3 zero all rows; explicit **3.00 dflash** peak **14.7891 GiB**, canonical Code-Edit **155.76 tok/s >=150**.

## Core engine, NIAH & v146 regression

| Tier | K0 128/2K/8K tok/s | min | 2K prefill tok/s | Peak GiB | RSS GiB | T3 | graph-eager | 32K NIAH | NIAH prefill/decode | NIAH peak/RSS |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| 2.50 | 82.29/78.00/78.91 | 78.00 | 1756.5 | 14.7988 | 18.66 | 0 | 0.0 | PASS | 307.5/30.49 | 14.7344/19.35 |
| 2.80 | 71.36/67.89/70.35 | 67.89 | 1687.1 | 14.7988 | 21.73 | 0 | 0.0 | PASS | 304.2/27.22 | 14.7051/22.39 |
| 3.00 | 68.49/65.08/67.22 | 65.08 | 1393.0 | 14.7988 | 23.98 | 0 | 0.0 | PASS | 250.9/25.96 | 14.7051/24.01 |
| v146 | 92.78/89.09/88.17 | 88.17 | 1692.1 | 14.8223 | 23.25 | — | — | — | — |

## Live serving, CLI & release audits

- **Live loopback serving**: 24 checks all PASS. Auto (2.50/2.80/3.00) health reports `requested_spec_mode=auto`, `resolved_spec_mode=lookup`, raw headroom ~0.90 GiB <1.0, `lookup_enabled=true`, `dflash_loaded=false`; `/v1/models`; invalid `reasoning_effort` HTTP 400; multi-turn; reasoning/content separation stream+non-stream; single tool call + `role=tool` follow-up; **parallel tool calls** + `role=tool` follow-up; explicit 3.00 `--spec-mode dflash` smoke HTTP 200 with `resolved_spec_mode=dflash` and `dflash_loaded=true` after use.
- **CLI audit**: `welq --version` => `welq 1.0.0`; `welq info <ckpt> --json` all 3 tiers correct bytes/tier/rates/SHA256SUMS count; `welq run --spec-mode auto` on 2.50 prints startup banner + `spec:` telemetry (`auto->lookup`, raw<1.0) and valid output; `welq bench --spec-mode lookup` prints `bench:` lines.
- **HIP audit**: 1440 compiled functions across 4 targets (gemv_col256 l7/l10, nemochonk_decode, viterbi_col256_151), 0 private / 0 VGPR spills / 0 SGPR spills.
- **pytest**: 179 passed / 0 failed / 3 skipped (includes `tests/test_exp163.py`).
- **Protected assets**: 19/19 unchanged=True; exp153 DFlash extra OK=True; exp162 checkpoints SHA256SUMS verified=True; v146 metadata OK=True; DFlash metadata OK=True.
- **Source audit**: 129 Python files, 17 scripts, 0 forbidden imports/sys.path, 0 expandable_segments, 2 HIP streams, safe loader zero `torch.load`, zero `.pt` files in exp163/locked checkpoints/welq, runtime exp_opt imports 0.
- **Cleanup/disk**: free 288.6879 GiB >=280; locked exp162 checkpoints present; zero `.pt` verified.

## Honest limitations
- **Quality is intentionally the locked exp162 HONEST PARTIAL**, not a v1.0 quality gate pass: see table above (2.50 WT2 PPL/median misses; 3.00 WT2 PPL miss vs sc312; strict WT2 ladder fails only 2.50 WT2 PPL; all 11-domain Mean/Median/Top-1 and byte ceilings pass). exp163 is engine/CLI/server/packaging only and does not modify checkpoints.
- **Auto policy is raw VRAM headroom, not a quality/speed heuristic**: auto resolves `lookup` on all three 16 GB tiers because the canonical speculative runtime leaves ~0.88-0.90 GiB raw post-DFlash headroom (<1.0 threshold). Explicit `--spec-mode dflash` loads DFlash-2+Lookup regardless (3.00 dflash canonical CE 155.76 >=150). Threshold override is `WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB`.
- Auto canonical/median-T1 speed is >= K0 on all 3 tiers; individual T=0/seed-condition ratios are reported above (min condition ratio >=0.995 gate). This is a matched 5-domain 128-token synthetic suite, not a universal workload guarantee.
- On the 16 GB canonical spec runtime, dynamic-T1 budget 14.80 GiB + T1 reserve 6.60 GiB is intended for speculative sessions; long 2K prefill uses the regular K=0 runtime defaults (T1 reserve 7.30 GiB, dynamic-T1 budget 14.58 GiB).

## Reproduce
```bash
source exp_opt/exp_opt1/configs/baseline.env
P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt163/scripts
$P $S/step0_manifest163.py
$P $S/step1_parity163.py --tiers 2.50   # likewise 2.80, 3.00 (fresh process per tier)
$P $S/step1_fp32_parity163.py --tier 2.50   # likewise 2.80, 3.00
$P $S/step2_bench163.py --tier 2.50   # likewise 2.80, 3.00
$P $S/step3_bench163.py --tier 2.50   # likewise 2.80, 3.00, v146
$P $S/step4_niah163.py --tier 2.50 --ctx 32768 --depth 0.5   # likewise 2.80, 3.00
$P $S/step5_live_serving163.py --auto-tiers 2.50,2.80,3.00 --dflash-smoke 3.00
$P $S/step5b_cli163.py
$P $S/step6_kernel_audit163.py; $P $S/step7_protected163.py; $P $S/step8_pytest163.py
$P $S/step9_source_audit163.py; $P $S/step10_cleanup163.py
$P $S/step11_gates163.py; $P $S/step12_manifest163.py; $P $S/step13_docs163.py
```
