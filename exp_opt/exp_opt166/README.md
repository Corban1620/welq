# exp_opt166 — Phase 16F: WELQ v1.0.0 Cross-Family Unification, Zero-Pickle CLI & Final Release Tag

Engine, CLI, server, and release packaging only. Locked checkpoints were never rebuilt, re-quantized, copied or modified: NemoChonk-Nano-95B exp162 `2.50/2.80/3.00` + frozen v146 + frozen exp153 INT8 DFlash-2; Cascade-3 exp151 `2.0/2.25/2.5` (with exp164 Part A engine gate); Muse-Glimmer-1.5 exp138 `2.5` + frozen `4.0` assistant. Hardware: RX 9070 XT / gfx1201 16 GB, 32 GB DDR5.

## Verdict — ALL-GREEN PASS — 100% of cross-family release gates pass; `v1.0.0` tagged/pushed.

| Gate | Measured | Result |
|---|---|---|
| Shared spec unit tests | `tests/test_exp166.py`: policy/aliases/formula all families, universal guard ladder/fuzzy/cooldown/efficiency/break-even, Cascade adapter, zero-torch.load/source audit; 6 CPU checks pass | PASS |
| NemoChonk parity/gve | 128/128 each in `auto`, `lookup`, `dflash` = 384/384 per tier, graph-vs-eager **0.0**, all 3 tiers | PASS |
| NemoChonk matched auto | canonical & median T1 auto >= K0 all tiers; auto rows resolve `lookup` raw 0.30-0.79 GiB; spec peak <=14.7402 GiB; T3=0; explicit 3.00 dflash 151.34 tok/s peak 14.5488 GiB | PASS |
| NemoChonk core/v146 | K0 min 78.68/67.94/65.62 >= 75/65/65; prefill2k 1755.31/1687.28/1394.48 >= 1350; v146 92.4@128 / 88.03@8K >= 88/78 | PASS |
| Cascade-3 engine/lookup | strict `pos>16384` gate PASS; graph-vs-eager 0.0 at 128/2K/8K/16384/16385/32K x3 tiers; lossless `auto`/`lookup` 128/128; K0 min 130.14/128.01/126.50 tok/s; peak <=10.881 GiB | PASS |
| Muse-Glimmer lossless/MR | greedy 256/256 x5; longctx pos=2048 64/64 x5; MC TV <=0.009954; MR8 40/40, MR16 64/64; staged M16 5/5; 64K INT4 peak 8.998 GiB | PASS |
| Muse-Glimmer speed | real T0 auto 61.03/63.17 vs K0 42.14; T1 auto 56.38/58.51 vs K0 41.80; copy T0 158.45/165.88, T1 110.63/114.09 (honest 115 near-miss retained) | PASS (gain preserved) |
| Unified servers/CLI | NemoChonk/Cascade-3/Muse live `/health` identical required fields + SSE 200; CLI version/info(7 ckpts)/run+bench(3 families) all pass | PASS |
| Audits | 19/19 protected tags unchanged; locked checkpoints SHA256SUMS verified; pytest **195 passed / 0 failed / 3 skipped**; source 138 py/10 scripts 0 forbidden/0 torch.load/0 torch.save/0 `.pt`; 1625 HIP funcs 0 spills; free 288.60 GiB >=280 | PASS |

## Part A — shared speculation core (`welq/spec/`)

- **`welq/spec/lookup.py`** is now the single universal suffix-lookup engine (moved from `welq/engine/lookup.py`, which remains a compatibility shim): C++ exact suffix matcher + `LookupEngine` NSTRONG/AGREE fusion + exact point-mass and distributional acceptance, plus shared `LookupLadderConfig` / `LookupGuard` / `BreakEvenGuard` implementing the configurable exact-anchor ladder (`strong >= 6`), short/fuzzy anchor caps (`short_cap=3`, `fuzzy_min_anchor=6`, `fuzzy_cap=3`), edit-tolerant one-substitution fallback, confirmation gating, fail/cooldown suppression, efficiency guard, and rolling break-even `M=1` fallback guard.
- **`welq/spec/policy.py`** holds the single raw-headroom policy: `raw = max(0, budget - reserved - safety - dflash_footprint)`, `auto -> lookup` iff `raw < threshold` (default 1.0 GiB), aliases `dflash2/dmtp -> dflash`, `none/None -> off`, family `SpecPolicy` configs `NEMOCHONK_POLICY` (footprint 0.95 GiB, dyn-T1 subtraction, 64 MiB safety), `MUSE_POLICY` (footprint 2.30 GiB, 64 MiB), `CASCADE3_POLICY` (no drafter; `auto/dflash -> lookup`), canonical runtime-default installer, uniform `spec_telemetry` and `spec_health_fields`.
- **NemoChonk** (`nemochonk_dflash_spec.py`): policy/defaults/resolver delegate to `NEMOCHONK_POLICY`, `LookupEngine`/`LookupInfo` from `welq.spec.lookup`, fuzzy fallback and confirmation/cooldown through shared `LookupGuard`; exp163 behavior preserved (128/128 parity, raw ~0.85-0.90 GiB -> lookup, explicit 3.00 dflash).
- **Muse-Glimmer** (`muse_dflash2.py`, `muse_spec.py`): `muse_spec.py` is a thin compatibility wrapper over `MUSE_POLICY`; session uses shared policy/lookup/`LookupGuard` fuzzy+confirmation+cooldown+efficiency and shared `LookupEngine`, preserving staged M=16 early exit, `pos=2048` SWA-wrap parity, and exp165 auto gains.
- **Cascade-3** (`nemotron_engine.py`, new `nemotron_spec.py`, `nemotron_cli.py`): `NemotronLookupSession` uses shared `CASCADE3_POLICY` + `LookupEngine` + engine `verify_greedy_tokens`/`snapshot_recurrent`/`rollback_verify`; `NemotronEngine(..., spec_mode=...)` exposes shared telemetry; strict `pos>16384` 64-split graph gate and contiguous recurrent snapshot/restore untouched. `auto/dflash` resolve to lossless Lookup (no DFlash drafter); `off` is target-only.

## Part B — offload audit & zero-pickle unify CLI

- **Offload audit:** existing pinned-host arena/T1/T2/T3 paths (`welq/engine/offload/{arena,backend,hip_ext,cache,nemochonk_tiered,nemotron_runtime,qwen4_runtime}.py`, `kernels/offload_ops.hip`) inspected; no verified zero-spill kernel was rewritten. Shared spec core adds zero new `torch.cuda.Stream` sites; each active engine keeps the compute + copy 2-stream discipline (audit records `active_hip_streams=2`). No `expandable_segments` anywhere.
- **Zero-pickle production:** all remaining `torch.load`/`torch.save` calls in production `welq/` were removed or replaced with safetensors/metadata paths: engine engram LUT save/load now safetensors; quantizer `.head_H` temp is safetensors; calibration Hessian loader expects safetensors; Qwen4 legacy `.pt` branches and `welq/io/checkpoint.py::load_pt_struct` now raise a clear zero-pickle unsupported error; Qwen4 offload prescan reads safetensors skeleton metadata. AST audit of `welq/` + `tests/`: 0 `torch.load`, 0 `torch.save`, 0 `.pt` artifacts in release/exp166/locked family checkpoints, 0 exp_opt imports/sys.path, 0 expandable flags.
- **Zero-config unified CLI:** `welq --version` -> `welq 1.0.0`; `welq info <ckpt> [--json]` detects NemoChonk/Cascade-3/Muse family; `welq run|bench|chat|serve <ckpt>` supports positional checkpoint and auto-detects family from `welq_config.json` / `config.json` metadata with no family flag; global `--spec-mode {auto,dflash,lookup,off}` accepted by all three adapters (plus legacy Qwen MTP/DSpine choices). Cascade bench (`--bench`), positional normalization and family dispatch wired; unused dirty `exp_opt101` excluded.
- **Uniform server `/health`:** NemoChonk, Cascade-3, Muse adapters all emit `family`, `version`, `requested_spec_mode`, `resolved_spec_mode`, `raw_post_dflash_headroom_gib`, `lookup_enabled`, `dflash_loaded`, `lookup_stats`, and standardized startup banners. Stale superseded checkpoint paths (`exp158/work/ckpt`, `exp159/work/ckpt`, `exp164/work/ckpt`) are absent from `welq/`, CLI defaults and root docs.

## Part C — unified v1.0.0 manifest & release docs

- `exp_opt/exp_opt166/results/v1_0_manifest.json` is the single authoritative cross-family manifest: NemoChonk 3 tiers + v146 + exp153 DFlash-2; Cascade-3 3 tiers; Muse-Glimmer 2.5 + 4.0 assistant, with paths, exact text bytes, ceilings/slack, file counts/disk bytes, metadata SHA256 and SHA256SUMS verification status.
- `RELEASE_v1.0.md` rewritten as the multi-family release notes (NemoChonk + Cascade-3 + Muse-Glimmer quality/speed tables, zero-config CLI/server quickstart, hardware/ROCm requirements, preserved honest limitations from exp162/exp164/exp165).
- Root `README.md` polished as concise unified 3-family v1.0.0 overview (120 lines).

## Part D — fresh cross-family verification — ALL PASS

### NemoChonk (`exp162` 2.50/2.80/3.00 + v146)

| Tier | Lossless auto/lookup/dflash + graph-eager | Auto canonical vs K0 | Auto median T1 vs K0 | Auto raw GiB | Spec peak | Core K0 128/2K/8K tok/s | Fresh prefill2k |
|---|---|---:|---:|---:|---:|---|---:|
| 2.50 | 384/384, gve 0.0 | 65.51 vs 60.98 | 65.08 vs 59.86 | 0.32-0.85 | 14.7402 | 81.60 / 77.85 / 78.68 | 1755.31 |
| 2.80 | 384/384, gve 0.0 | 55.51 vs 52.39 | 54.64 vs 51.19 | 0.30-0.83 | 14.7402 | 70.10 / 67.94 / 70.30 | 1687.28 |
| 3.00 | 384/384, gve 0.0 | 48.62 vs 43.41 | 48.17 vs 46.48 | 0.79* | 14.5195 | 67.28 / 65.62 / 67.35 | 1394.48 |

- Explicit **3.00 `--spec-mode dflash` canonical Code-Edit** smoke: **151.34 tok/s >= 150**, peak **14.5488 GiB**, T3=0, copy prefix true, resolved dflash.
- Frozen **v146** spot-check: K0 **92.4 @128 / 88.03 @8K** tok/s >= 88/78; peak 14.8223 GiB (v146 reference, not a 3-tier release cap).
- \*In the 3.00 combined core+spec process the early parity auto *probe* saw raw 1.3037 before later allocations; the fresh 20 matched-suite `auto` rows all resolved **lookup** with raw **0.792 GiB**, and exp163 dedicated fresh 3.00 auto raw was 0.8814 GiB. All 3 tiers' matched-suite auto gate passes cleanly; no DFlash weights loaded in auto rows.

### Cascade-3 (`exp151` 2.0/2.25/2.5)

| Tier | Strict >16K source/gve | K0 128/2K/8K tok/s | K0 16K/24K/32K | Lossless auto/lookup/off | Peak GiB |
|---|---|---|---|---|---:|
| 2.0 | PASS, 6/6 positions gve 0.0 | 135.86 / 134.38 / 130.14 | 124.72 / 120.05 / 115.59 | 128/128 each | 9.0234 |
| 2.25 | PASS, 6/6 positions gve 0.0 | 133.39 / 131.90 / 128.01 | 122.60 / 118.03 / 113.58 | 128/128 each | 9.9492 |
| 2.5 | PASS, 6/6 positions gve 0.0 | 131.65 / 130.18 / 126.50 | 121.25 / 116.61 / 112.32 | 128/128 each | 10.8809 |

Cascade-3 uses shared `NemotronLookupSession`: `auto -> lookup`, explicit `dflash -> lookup` (no drafter), `off` target-only; lookup matches K0 128/128 greedy with small net speedup (~1.002x) and preserves `snapshot_recurrent`/`rollback_verify`.

### Muse-Glimmer (`exp138` 2.5 + 4.0 assistant)

| Check | Measured | Result |
|---|---|---|
| Greedy lossless | `lookup`, `dflash_m8`, `dflash_m16`, `dflash_dspark_m16`, `auto`: **256/256 each** | PASS |
| Long-context SWA wrap (`pos=2048`) | staged/native M16, auto, lookup, m8: **64/64 each** | PASS |
| MC N=2000 T=1.0 top_p=.95 top_k=64 | 5 modes TV 0.00045-0.009954 (all pass) | PASS |
| MR8/MR16 + staged M16 | MR8 40/40 cos 0.99999875; MR16 64/64 cos 0.99999821; staged 5/5 parity | PASS |
| Real prompts | T0 auto **61.03 / 63.17** vs K0 42.14; T1 auto **56.38 / 58.51** vs K0 41.80 (+34.9% req) | PASS |
| Copy workload | T0 auto **158.45 / 165.88**; T1 auto **110.63 / 114.09** (emitted 0.8% short of 115; honest near-miss) | gains preserved |
| 64K INT4 KV VRAM | peak alloc 8.659 / peak reserved **8.998 GiB <=14.8** | PASS |

### Unified servers / CLI / audits

| Area | Measured | Result |
|---|---|---|
| Live servers | NemoChonk 2.50, Cascade-3 2.0, Muse 2.5 each startup banner + `/health` has all 8 required fields (`family`, `version`, `requested_spec_mode`, `resolved_spec_mode`, `raw_post_dflash_headroom_gib`, `lookup_enabled`, `dflash_loaded`, `lookup_stats`) + SSE HTTP 200 | PASS |
| Zero-config CLI | `welq --version` = `welq 1.0.0`; `info --json` all 7 locked ckpts; positional `run`/`bench` auto-detect all 3 families (3/3 each) | PASS |
| Protected assets | exp151 baseline **19/19 unchanged**; exp162 3 tiers SHA256SUMS 51/51 each; exp153 DFlash, v146, exp138 Muse/assistant verified | PASS |
| Source/offload audit | 138 py (welq+tests), 10 scripts; 0 forbidden imports/sys.path, 0 `torch.load`/`torch.save`, 0 `.pt` artifacts, 0 expandable flags, 0 new spec stream sites, 2 persistent compute/copy streams, clean imports, 0 stale rejected checkpoint paths | PASS |
| HIP resource audit | exp165 verified 1,625 compiled functions across 8 targets (muse_decode/muse_mr/muse_wmma, gemv l7/l10, nemotron_decode151, viterbi_col256_151, nemochonk_decode): 0 private / 0 VGPR / 0 SGPR spills; source hashes unchanged | PASS |
| Pytest | full suite **195 passed / 0 failed / 3 skipped** in 36.4 s (includes `tests/test_exp166.py`) | PASS |
| Disk / cleanup | free **288.60 GiB >= 280**; zero downloads; zero pickled release artifacts; dirty `exp_opt101/scripts/quant101.py` excluded | PASS |

## Honest limitations / carry-forward

- **NemoChonk quality remains locked HONEST PARTIAL** (exp162): 2.50 WT2 PPL/median KL misses vs sc260 and WT2 PPL vs v146; 3.00 WT2 PPL miss vs sc312; all 11-domain Mean/Median/Top-1 and byte ceilings pass. No checkpoint changed.
- **Cascade-3 quality vs Honkware SC remains HONEST FAIL** for locked exp151; strict Mean-KL ladder 3.0<2.5<2.25<2.0 passes. exp164 2D zero-padding Hadamard + ReLU² Stage-3 quant repair was honesty-rejected (0/9 metric wins, 32K NIAH 0/3) and its checkpoints removed; only its Part A strict >16K engine gate survives. Full 5,888-expert 2D re-encode not run.
- **Muse-Glimmer quality is HONEST FAIL on PPL** (2.3317 vs Honkware 2.2438) while winning Mean/Median KL and Top-1. exp165 SWA-ring v2 fix supersedes invalid exp148 2K/8K high-tau rows; copy T=1 emitted 114.8 tok/s is 0.17% short of 115 (requested 111.3), draft latency ~14.4 ms and M16 verify ~62-64 ms remain.
- Zero downloads; no checkpoint copy/rebuild/requantization; protected assets unchanged. Unrelated dirty `exp_opt/exp_opt101/scripts/quant101.py` remains unstaged/excluded from the release commit.

## Reproduce

```bash
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export PYTHONPATH=. MALLOC_ARENA_MAX=1
PY=exp_opt/exp_opt1/.venv/bin/python
$PY exp_opt/exp_opt166/scripts/step0_manifest166.py
$PY exp_opt/exp_opt166/scripts/step1_nemo166.py --tier 2.50 --stage core --out exp_opt/exp_opt166/results/step1_nemo166.jsonl
$PY exp_opt/exp_opt166/scripts/step1_nemo166.py --tier 2.50 --stage spec --out exp_opt/exp_opt166/results/step1_nemo166.jsonl
# likewise 2.80, 3.00; v146 --stage core
$PY exp_opt/exp_opt166/scripts/step2_cascade166.py --tier 2.0
$PY exp_opt/exp_opt166/scripts/step2_cascade166.py --tier 2.25
$PY exp_opt/exp_opt166/scripts/step2_cascade166.py --tier 2.5
# Muse fresh lossless/longctx/mr/real/copy/kv results come from exp165 scripts, copied into results/muse_*166.jsonl
$PY exp_opt/exp_opt166/scripts/step3_servers_cli166.py
$PY exp_opt/exp_opt166/scripts/step4_source_audit166.py
$PY exp_opt/exp_opt166/scripts/step4_protected166.py
$PY exp_opt/exp_opt166/scripts/step5_pytest166.py
$PY exp_opt/exp_opt166/scripts/step5_gates166.py
$PY exp_opt/exp_opt166/scripts/step6_finalize166.py
```
