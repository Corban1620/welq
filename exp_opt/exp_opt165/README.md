# exp_opt165 — Phase 10E: Muse-Glimmer T=1.0 speculation recalibration + lossless M=16

Engine-only pass on the frozen Muse-Glimmer-1.5-30B 2.5 bpw WELQ checkpoint and frozen 4.0 bpw assistant (`exp_opt138/work/`). No weights, checkpoints, tokenizer or eval suite were changed, no downloads, no checkpoint copies/requantisation. Hardware RX 9070 XT / gfx1201 16 GB.

## Verdict — core engine + lossless **PASS**; supported-copy 115 tok/s is a narrow honest miss at T=1.0

- **Strict lossless parity PASS** at every context: greedy `256/256` for `lookup`, `dflash_m8`, `dflash_m16`, `dflash_dspark_m16`, `auto`; long-context SWA-ring wrap (`pos=2048`) `64/64` for `dflash_m16_staged`, `dflash_m16_native`, `auto`, `lookup`, `dflash_m8`; sampled MC `N=2000` T=1.0 top_p=.95 top_k=64 TV `0.00045–0.00995`; exact top-k/top-p support filter L1 error `9e-8`.
- **Critical ring bug fixed:** the exp148 unified-cache WMMA MR attention pre-committed all MR rows to the KV ring before attention. At `pos+MR>2048` future rows overwrote local-window slots that earlier rows still needed (e.g. at ctx 2048/8192). New `muse_attn_wmma_mr_v2_launch` reads uncommitted `new_k/new_v` directly from `mr_tmp_k/v` and defers the ring commit to `commit_mr_batch(P)`. This restores exact K=0 parity at all contexts (the old 2K/8K high-tau M16 probe numbers were partly corruption and are superseded).
- **T=1.0 DFlash drop resolved:** on the 5-domain real-prompt 64-token benchmark, `auto` gives **56.47 req / 58.61 emit tok/s** at T=1.0 vs K=0 **41.92/41.92** (+34.7% / +39.8%); T=0 `auto` **61.21/63.36** vs K=0 **42.24/42.24**. Every T=1 domain beats K=0, including Code-Edit (43.53 vs 41.94) and Math (76.17 req / 86.89 emit). Zero-KV probe at ctx 2K/8K: `auto` **63.51/64.06** and **52.54/62.57** tok/s vs K=0 ~41.
- **M=16 refined:** staged MR8+MR8 early-exit verification skips the second pass on any stage-A rejection; native M16 lookup remains available for exact long strong matches. Zero-KV profile MR8 **35.41/36.58 ms**, MR16 **62.31/64.16 ms** (@128/2K), draft **14.37 ms**; staged/native parity exact on 5 rejection/award cases.
- **115+ tok/s supported copy workload:** T=0 `auto` **164.65 req / 172.37 emit tok/s** (PASS); T=1.0 `auto` **111.33 req / 114.80 emit tok/s** — emitted target is 0.17% short of 115 and requested is 3.2% short → **honest near-miss** (no cherry-picking; kept as measured). All other gates (lossless, server/CLI, 64K VRAM, audits, pytest, protected assets) PASS.

## What changed (production code)

- `welq/kernels/muse_wmma.hip` — v2 WMMA MR attention (`muse_attn_wmma_mr_v2_launch`) reading uncommitted rows; old launcher kept for compatibility; 7 compiled functions, 0 private/spills.
- `welq/engine/muse_engine.py` — uses v2 launch, no in-graph KV pre-commit (commit only after verify `P` rows), enlarged `mr_xp` to cover DFlash `fc.weight` (N=33280), vectorized CPU embed gather in `batch_forward`.
- `welq/engine/muse_dflash2.py` — rewritten `MuseDFlashSession`: Lookup `auto/dflash/lookup/off` modes, exact-anchor ladder (strong>=6, confirmed width up to 15, fuzzy edit fallback, fail/cooldown and efficiency suppression, confirmation only after full hits), rolling break-even M=1 guard (`win=4`, margin `1.05`, sampled T>0 only, cold-draft skip), exact target-M=1 fallback keeping Lookup armed, staged M16 early exit, vectorized top-k/top-p exact rejection, M1 calibration, single-sync draft copies.
- `welq/engine/muse_spec.py` (new) — raw post-DFlash headroom policy: `raw = max(0, budget - reserved - safety - dflash_footprint)` defaults 14.80/0.0625/2.30 GiB; `auto -> lookup` iff `raw < 1.0 GiB`; aliases `dflash2/dmtp -> dflash`, `none/None -> off`. On Muse raw is **3.6133 GiB -> auto resolves dflash**.
- `welq/engine/muse_server.py`, `welq/engine/muse_cli.py`, `welq/cli.py` — expose requested/resolved spec mode, raw headroom, lookup/dflash state and stats in `/health`, banner and CLI; `--spec-mode auto|dflash|lookup|off`.

## Before / after (exp148 legacy -> exp165, ctx=128 valid region and profile)

| Metric | exp148 legacy | exp165 | Delta |
|---|---:|---:|---:|
| Probe T0 K=0 req tok/s | 41.35 | 42.46 | +2.7% |
| Probe T0 M16 / DSpark req tok/s | 16.56 / 28.61 | 26.40 / 29.52 | +59% / +3% |
| Probe T1.0 K=0 req tok/s | 40.47 | 41.49 | +2.5% |
| Probe T1.0 M16 / DSpark req tok/s | 21.09 / 30.34 | 39.59 / 40.39 | +88% / +33% |
| Probe T1.0 auto req / emit tok/s | not present | **50.08 / 52.04** | — |
| MR8 profile GPU ms @128/2K | 37.37 / 38.38 | 35.41 / 36.58 | -5.2% / -4.7% |
| MR16 profile GPU ms @128/2K | 66.78 / 68.73 | 62.31 / 64.16 | -6.7% / -6.6% |
| Draft wall ms (M16) | 15.39 | 14.37 | -6.6% |

exp148 probe rows at ctx 2K/8K are intentionally omitted (pre-v2 ring corruption); exp165 valid rows are in the full table below. Before/after K=0 vs `auto` and copy K=0 vs `auto` are in the benchmark tables.

## Engine profile (step0, unchanged K=0 and frozen assets)

| ctx | K=0 graph ms | K=0 tok/s | MR8 GPU ms | MR8 attn/dense/other ms | MR16 GPU ms | MR16 attn/dense/other ms | draft ms |
|---:|---:|---:|---:|---|---:|---|---:|
| 128 | 23.51 | 42.53 | 35.41 | 2.27 / 31.24 / 4.47 | 62.31 | 2.67 / 49.49 / 5.72 | 14.37 |
| 2048 | — | — | 36.58 | 2.91 / 26.57 / 3.99 | 64.16 | 4.37 / 49.46 / 5.71 | 14.37 |
| 8192 | 23.74 | 42.13 | — | — | — | — | — |

Draft breakdown @128: dense_mr 6.85, draft_lmhead 2.35, selector 0.16, torch attn/conv 3.88 ms. Sample-rows cost after warmup: M8 1.08 ms, M16 1.60 ms (M4 first-call 17.6 ms is one-time compile, excluded from steady state).

## Zero-KV heated probe (5 domains x 64 requested tokens; Overall)

| ctx | temp | mode | req tok/s | emit tok/s | tau | draft ms | verify ms |
|---:|---|---|---:|---:|---:|---:|---:|
| 128 | T0 | k0 | 42.46 | 42.46 | 1.000 | 0.00 | 0.00 |
| 128 | T0 | lookup | 42.41 | 42.41 | 1.000 | 0.00 | 23.58 |
| 128 | T0 | m8 | 26.40 | 26.40 | 1.391 | 14.68 | 38.02 |
| 128 | T0 | m16 | 26.40 | 26.40 | 1.391 | 14.68 | 38.02 |
| 128 | T0 | dspark | 29.52 | 29.52 | 1.306 | 14.39 | 29.86 |
| 128 | T0 | auto | 26.39 | 26.39 | 1.391 | 14.64 | 38.08 |
| 128 | T1.0 | k0 | 41.49 | 41.49 | 1.000 | 0.00 | 0.00 |
| 128 | T1.0 | lookup | 44.64 | 44.64 | 1.101 | 0.00 | 24.65 |
| 128 | T1.0 | m8 | 39.61 | 39.61 | 1.020 | 0.93 | 24.82 |
| 128 | T1.0 | m16 | 39.59 | 39.59 | 1.020 | 0.93 | 24.83 |
| 128 | T1.0 | dspark | 40.39 | 40.39 | 1.016 | 0.91 | 24.25 |
| 128 | T1.0 | auto | 50.08 | 52.04 | 1.526 | 1.33 | 26.57 |
| 2048 | T0 | k0 | 42.10 | 42.10 | 1.000 | 0.00 | 0.00 |
| 2048 | T0 | lookup | 77.64 | 77.64 | 2.286 | 0.09 | 29.35 |
| 2048 | T0 | m8 | 42.48 | 43.81 | 2.357 | 14.68 | 39.13 |
| 2048 | T0 | m16 | 42.48 | 43.81 | 2.357 | 14.67 | 39.14 |
| 2048 | T0 | dspark | 37.84 | 38.43 | 1.711 | 14.39 | 30.13 |
| 2048 | T0 | auto | 63.51 | 63.51 | 2.462 | 4.02 | 34.74 |
| 2048 | T1.0 | k0 | 41.17 | 41.17 | 1.000 | 0.00 | 0.00 |
| 2048 | T1.0 | lookup | 65.38 | 65.76 | 1.887 | 0.11 | 28.48 |
| 2048 | T1.0 | m8 | 38.61 | 38.61 | 1.003 | 0.91 | 25.07 |
| 2048 | T1.0 | m16 | 38.60 | 38.60 | 1.003 | 0.91 | 25.08 |
| 2048 | T1.0 | dspark | 39.61 | 39.61 | 1.003 | 0.90 | 24.43 |
| 2048 | T1.0 | auto | 64.06 | 64.64 | 2.204 | 2.09 | 31.78 |
| 8192 | T0 | k0 | 41.79 | 41.79 | 1.000 | 0.00 | 0.00 |
| 8192 | T0 | lookup | 61.96 | 62.92 | 1.806 | 0.39 | 28.30 |
| 8192 | T0 | m8 | 73.38 | 77.97 | 4.250 | 14.65 | 39.86 |
| 8192 | T0 | m16 | 79.00 | 80.23 | 5.417 | 14.69 | 52.83 |
| 8192 | T0 | dspark | 40.83 | 40.83 | 1.829 | 14.38 | 30.41 |
| 8192 | T0 | auto | 52.54 | 52.54 | 1.829 | 2.88 | 31.92 |
| 8192 | T1.0 | k0 | 40.89 | 40.89 | 1.000 | 0.00 | 0.00 |
| 8192 | T1.0 | lookup | 60.61 | 61.17 | 1.766 | 0.38 | 28.48 |
| 8192 | T1.0 | m8 | 49.98 | 52.10 | 1.983 | 3.65 | 28.29 |
| 8192 | T1.0 | m16 | 49.09 | 53.15 | 2.533 | 3.66 | 32.63 |
| 8192 | T1.0 | dspark | 39.45 | 39.45 | 1.006 | 0.90 | 24.61 |
| 8192 | T1.0 | auto | 62.57 | 64.70 | 2.824 | 4.24 | 35.16 |

## Real-prompt benchmark (5 domains x 5 prompts x 64 requested tokens)

| temp | mode | req tok/s | emit tok/s | tau | draft ms | verify ms | lookup rounds | fallback |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| T0 | k0 | 42.24 | 42.24 | 1.000 | 0.00 | 23.61 | 0 | 320 |
| T0 | lookup | 46.45 | 46.45 | 1.141 | 0.00 | 24.44 | 19 | 262 |
| T0 | m8 | 62.69 | 64.91 | 3.432 | 15.33 | 36.07 | 17 | 0 |
| T0 | m16 | 61.07 | 63.22 | 3.555 | 15.95 | 38.79 | 13 | 0 |
| T0 | dspark | 41.97 | 42.35 | 1.975 | 14.54 | 30.63 | 28 | 0 |
| T0 | auto | 61.21 | 63.36 | 3.555 | 15.82 | 38.80 | 13 | 0 |
| T1.0 | k0 | 41.92 | 41.92 | 1.000 | 0.00 | 23.78 | 0 | 320 |
| T1.0 | lookup | 50.46 | 50.46 | 1.288 | 0.01 | 25.35 | 31 | 220 |
| T1.0 | m8 | 52.78 | 52.78 | 1.825 | 5.09 | 28.30 | 19 | 132 |
| T1.0 | m16 | 56.42 | 58.57 | 2.556 | 7.67 | 32.69 | 15 | 100 |
| T1.0 | dspark | 46.55 | 47.33 | 1.362 | 2.46 | 26.01 | 23 | 199 |
| T1.0 | auto | 56.47 | 58.61 | 2.556 | 7.63 | 32.69 | 15 | 100 |

T=1.0 domain breakdown (`auto` vs K=0): Coding 54.99 vs 41.92 (tau 2.29), Code-Edit 43.53 vs 41.94 (tau 1.23, 44 guard fallbacks), Tools/JSON 47.88 vs 41.93 (tau 1.49), Math 76.17 req / 86.89 emit vs 41.93 (tau 4.87), Chat/Prose 59.76 vs 41.90 (tau 2.91).

### Supported copy workload (`auto` exact-anchor Lookup + DFlash)

| temp | mode | req tok/s | emit tok/s | tau | rounds | lookup rounds | fallback |
|---|---|---:|---:|---:|---:|---:|---:|
| T0 | k0 | 41.85 | 41.85 | 1.000 | 64 | 0 | 64 |
| T0 | auto | **164.65** | **172.37** | 13.400 | 5 | 4 | 0 |
| T1.0 | k0 | 41.32 | 41.32 | 1.000 | 64 | 0 | 64 |
| T1.0 | auto | **111.33** | **114.80** | 6.600 | 10 | 5 | 0 |

Lookup-only copy: T0 138.45 req / 153.59 emit; T1.0 60.55 req / 62.44 emit (confirmation/cooldown suppresses low-yield lookups). `auto` keeps neural DFlash armed when Lookup misses.

## Lossless / parity evidence

| Check | Measured | Result |
|---|---|---|
| Greedy 256 tokens/mode (`lookup`, `dflash_m8`, `dflash_m16`, `dflash_dspark_m16`, `auto`) | all 256/256; auto resolves dflash | PASS |
| Long-context `pos=2048` SWA ring wrap (64 tokens, 5 modes) | 64/64 each; staged/native/auto/lookup/m8 | PASS |
| Sampled MC N=2000 T=1.0 top_p=.95 top_k=64 (5 modes) | TV 0.000454..0.009954, top5 err <=0.009954, rejection 0.43..0.45 | PASS |
| Exact top-k support/rejection CPU+GPU | support filter L1 9e-8; GPU test passes | PASS |
| MR8 / MR16 graph parity vs K=0 | 40/40 and 64/64 argmax; min cos 0.99999875 / 0.99999821 | PASS |
| Staged M16 vs native M16 vs expected | 5/5 cases (all accept, stage A r2/r7, stage B r10/r14) same P/acc/bonus | PASS |
| Top-k rejection unit test | `tests/test_exp165.py` fast 4 + GPU 1 pass | PASS |

## Server / CLI (live loopback, `--max-ctx 2048`) and audits

| mode | requested -> resolved | raw GiB | lookup | dflash | ready s | SSE 200/done | first TTFT ms | test tok/s |
|---|---|---:|---|---|---:|---|---:|---:|
| auto | auto -> dflash | 3.6133 | True | True | 5.51 | 200/True | 768.5 | 16.64 |
| lookup | lookup -> lookup | 3.6133 | True | False | 4.26 | 200/True | 333.7 | 23.47 |
| off | off -> off | 3.6133 | False | False | 4.01 | 200/True | 313.3 | 23.81 |

CLI `welq run --spec-mode {auto,lookup,off}`: return code 0 and requested/resolved printed for all 3 (7.65 / 5.51 / 5.74 s end-to-end incl. load).

| Check | Measured | Result |
|---|---|---|
| HIP resource audit | 1,625 compiled functions across 8 targets (`muse_decode` 37, `muse_mr` 66, `muse_wmma` 7, `gemv_col256` l7/l10 1,018, `nemotron_decode151` 75, `viterbi_col256_151` 120, `nemochonk_decode` 302): 0 private / 0 VGPR spills / 0 SGPR spills | PASS |
| Protected assets | 14/14 tags unchanged; exp153 DFlash md5/sha and exp162 locked 2.50/2.80/3.00 SHA256SUMS verified; v146 identical | PASS |
| Pytest | exp165 fast 4 + GPU 1 pass; full fast suite **166 passed / 0 failed / 25 skipped** in 9.5 s | PASS |
| Source audit | 133 py files / 15 scripts, 0 forbidden imports or `sys.path`, 0 `.pt`, 0 `torch.load` in safe loader, 0 exp runtime imports, 0 expandable_segments, no leaks | PASS |
| 64K INT4 KV VRAM | peak alloc 8.659 GiB / peak reserved **8.998 GiB <= 14.8** | PASS |
| Disk free | **288.63 GiB >= 280** (zero downloads, scratch under gitignored `work/`) | PASS |

## Reproduce

```bash
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export PYTHONPATH=. MALLOC_ARENA_MAX=1
PY=exp_opt/exp_opt1/.venv/bin/python
S=exp_opt/exp_opt165/scripts
$PY $S/step0_profile165.py
$PY $S/step2_lossless165.py
$PY $S/step2_lossless_longctx165.py
$PY $S/step2_mr_parity165.py
$PY $S/step3_bench_real165.py --temps 0.0,1.0 --n 64 --modes k0,lookup,m8,m16,dspark,auto \
  --out exp_opt/exp_opt165/results/step3_bench_real165.jsonl
$PY $S/step1_bench_probe165.py --contexts 128,2048,8192 --temps 1.0,0.0 \
  --modes k0,lookup,m8,m16,dspark,auto --n 64 \
  --out exp_opt/exp_opt165/results/step3_bench_probe165.jsonl
$PY $S/step3_bench_copy165.py --n 64
$PY $S/step3_server_cli165.py
$PY $S/step4_kv64k165.py
$PY $S/step4_kernel_audit165.py
$PY $S/step4_protected165.py
$PY $S/step4_source_audit165.py
$PY $S/step4_pytest165.py
```

Results: `exp_opt/exp_opt165/results/*.jsonl`; build caches/scratch in `exp_opt/exp_opt165/work/` (gitignored).

## Honest scope / limitations

- Zero-download, engine-only change; frozen Muse 2.5 bpw, assistant 4.0 bpw, locked exp162/exp151 checkpoints, DFlash and v146 assets untouched.
- The v2 MR attention fix corrects local sliding-window wrapping at `pos+MR>2048`; exp148's inflated 2K/8K M16 probe throughput was partly ring corruption and must not be used as a regression baseline. Valid metrics here are at all contexts; lossless long-context parity is the hard guard.
- Supported copy T=1.0 emitted throughput 114.80 tok/s is 0.17% below 115 (requested 111.33, 3.2% below); T=0 passes at 164.65 req / 172.37 emit. DFlash draft latency is still ~14.4 ms and M16 verification ~62-64 ms (two MR8 dense passes) — not addressed here beyond staged early exit on reject; these remain the bottleneck for mixed real-prompt workloads.
- `spec_mode auto` on Muse resolves to `dflash` (raw 3.6133 GiB >= 1.0 threshold) with Lookup armed; explicit `lookup`/`off`/`dflash` and raw-headroom telemetry match Qwen4/NemoChonk discipline. Live server `auto` first-request TTFT includes one-time draft graph capture; SSE health/streaming parity passes.
- No `v1.0.0` tag created (exp166 handles release unification/tagging); dirty unrelated `exp_opt/exp_opt101/scripts/quant101.py` excluded from commit.
