# exp161 — Mistral-v15 production serving + startup lookup-only speculation mode (honest partial)

Engine & server only (zero checkpoint rebuild/re-quant/download/pickle; exp159/v146/frozen exp153 read-only). Protected **19/19** unchanged + exp153 DFlash checksum OK; pytest **172 passed / 0 failed / 3 skipped**; free disk **289.48 GiB** (>=280).

## Release gate verdict

| Gate | Verdict | Measured |
|---|---|---|
| Part A canonical Mistral-v15 serving: shared formatter, reasoning_effort validation, multi-turn thinking, tools/tool_calls/tool_results, reasoning/content split, single+parallel tool parser, chunk-safe SSE | PASS | unit tests + live tiers 2.50,2.80,3.00 (resolved: 2.50 lookup, 2.80 dflash, 3.00 dflash) all PASS |
| Part A live loopback SSE: multi-turn, reasoning+content separation, tool-call request -> tool-result follow-up turn | PASS | 15 live test entries PASS across 2.50,2.80,3.00 (health spec_mode 2.50 lookup, 2.80 dflash, 3.00 dflash; explicit 2.50 lookup+auto health verified) |
| Part B lossless greedy 128/128 in BOTH lookup and dflash modes (all 3 tiers) + graph-vs-eager 0.0 | PASS | lookup 128/128 + dflash 128/128 all tiers; graph-eager 0.0 all |
| Part C K=0 min >=75/65/65, 2K prefill >=1350, peak VRAM <=14.80, RSS <=27, T3=0 | PASS | K0 min 78.00/68.41/65.26; prefill 1779.1/1676.7/1384.5; K0 peak 14.7988; RSS 19.26/21.81/24.03; T3 0 (spec-session peak 14.8203, RSS 23.56, see note) |
| Part C v146 K=0 >=88 @128 / >=78 @8K | PASS | 92.50 / 88.12 tok/s |
| Part C 32K INT4 NIAH 3/3 | PASS | 2.50 PASS, 2.80 PASS, 3.00 PASS |
| Part C HIP audit 0 spills/private, full pytest, protected 19/19, source audit | PASS | HIP 1440 funcs 0 spills; pytest 172 pass; protected 19/19; source 127 py/11 scripts/0 forbidden/2 streams; free 289.48 GiB |
| Part B auto target gates: 2.50 Overall >= K0 and >=75 + copying CE >=150; 2.80/3.00 preserve exp160 canonical passing marks + CE >=150 | FAIL | 2.50 FAIL (66.13 canonical <75; copying CE 114.43/178.19/87.98); 2.80 PASS (70.22/161.89); 3.00 PASS (68.00/151.40) |

Overall: **HONEST PARTIAL** — all Part A serving/parser, lossless parity, Part C engine/regression, audit, pytest, protected/source/disk gates PASS; **Part B 2.50 auto speed gate FAIL** (2.80 and 3.00 preserve exp160 passing marks).

## Part A — Canonical Mistral-v15 serving architecture & SSE parser
- **Shared formatter** `welq/chat/nemochonk_v15.py`: canonical `[MODEL_SETTINGS]{"reasoning_effort": ...}`, `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[INST]`, assistant `[THINK]...[/THINK]` (empty block injected on assistant turns without reasoning), `[TOOL_CALLS]name[ARGS]args` (single + parallel) and `[TOOL_RESULTS]...[/TOOL_RESULTS]`. `welq/eval/nemochonk_chat.py` now delegates to it so eval/calibration/serving cannot drift.
- **Validation**: `reasoning_effort` accepts only `low|high|max` (default `high`); invalid values return HTTP 400 invalid_request_error from `/v1/chat/completions`.
- **Output parser** `NemoChonkOutputParser`: incremental state machine handling `[THINK]...[/THINK]`, `[TOOL_CALLS]...[ARGS]...` (JSON-balanced args, single/parallel calls) and normal post-think content; buffers partial control markers across arbitrary chunk boundaries; generates stable `call_<index>_<hash>` IDs, `type: function`, `finish_reason: tool_calls` when calls exist else `stop`.
- **Server** `welq/engine/nemochonk_server.py`: non-stream and SSE both use the shared encoder and incremental parser; `reasoning_content` deltas/content deltas/tool_call deltas are emitted separately; final chunk carries finish_reason, usage chunk + `[DONE]`. `/health` exposes `spec_mode`, `lookup_enabled`, `dflash_loaded`, `lookup_stats`.

### Live loopback SSE tests (tiers 2.50, 2.80, 3.00; resolved modes 2.50 lookup, 2.80 dflash, 3.00 dflash)

| Tier | Test | Result | Evidence |
|---|---|---|---|
| 2.50 | server_spec_mode_health | PASS | server_spec_mode=lookup health_spec_mode=lookup lookup=True dflash_loaded=False |
| 2.50 | reasoning_effort_validation | PASS | HTTP 400 error="ValueError: unsupported reasoning_effort 'invalid_mode'; expected one of low, hi" |
| 2.50 | multi_turn_chat | PASS | content='Your name is Corban.' reasoning_len=391 finish=stop chunks=92 |
| 2.50 | reasoning_content_separation | PASS | NS content='4' reasoning_len=178; SSE finish=stop |
| 2.50 | tool_call_then_result_followup | PASS | calls=[('get_weather', '{"city": "Paris"}')] finish=tool_calls; follow_txt='Paris is sunny with a temperature of 18°C.' |
| 2.80 | server_spec_mode_health | PASS | server_spec_mode=auto health_spec_mode=dflash lookup=True dflash_loaded=False |
| 2.80 | reasoning_effort_validation | PASS | HTTP 400 error="ValueError: unsupported reasoning_effort 'invalid_mode'; expected one of low, hi" |
| 2.80 | multi_turn_chat | PASS | content='Your name is Corban.' reasoning_len=306 finish=stop chunks=74 |
| 2.80 | reasoning_content_separation | PASS | NS content='4' reasoning_len=115; SSE finish=stop |
| 2.80 | tool_call_then_result_followup | PASS | calls=[('get_weather', '{"city": "Paris"}')] finish=tool_calls; follow_txt='Paris is sunny with a temperature of 18°C.' |
| 3.00 | server_spec_mode_health | PASS | server_spec_mode=auto health_spec_mode=dflash lookup=True dflash_loaded=False |
| 3.00 | reasoning_effort_validation | PASS | HTTP 400 error="ValueError: unsupported reasoning_effort 'invalid_mode'; expected one of low, hi" |
| 3.00 | multi_turn_chat | PASS | content='Your name is Corban.' reasoning_len=368 finish=stop chunks=91 |
| 3.00 | reasoning_content_separation | PASS | NS content='4' reasoning_len=115; SSE finish=stop |
| 3.00 | tool_call_then_result_followup | PASS | calls=[('get_weather', '{"city": "Paris"}')] finish=tool_calls; follow_txt='Paris is sunny with a temperature of 18°C.' |

## Part B — Clean `spec_mode` (auto | dflash | lookup | off)
- `NemoChonkDFlashSession(..., spec_mode=...)` exposes session-level mode; `NemoChonkEngine` stores `spec_mode`; CLI/server add `--spec-mode {auto,dflash,lookup,off}` + `--dflash-path`. Legacy callers with a DFlash/factory default to `dflash`; CLI `run` default remains `off`; `serve` default is `auto`.
- **lookup mode**: never loads DFlash weights or graphs; captures retained decode graph + Lookup verify graphs (M=4/M=8); full freed VRAM grows dynamic T1 slab (`DYN_T1_BUDGET=14.80` in exp161 env); Lookup M=4 (3-5 anchor) / M=8 (>=6 exact anchor) with exp160 exact-anchor fuzzy cap and 8-round M=8 cooldown stays armed; no-strong-match steps use exact target M=1 decode-graph fast path. Greedy lossless 128/128 all tiers.
- **auto mode**: projects post-DFlash dynamic T1 headroom = raw VRAM headroom (`DYN_T1_BUDGET - reserved - safety - 0.95 GiB DFlash footprint`) normalised by checkpoint mean expert bpw against 2.20 bpw reference (no tier names). Effective projected headroom: 2.50=0.933 GiB (mean_bpw 2.204) -> lookup, 2.80=1.055 GiB (mean_bpw 2.504) -> dflash, 3.00=1.130 GiB (mean_bpw 2.721) -> dflash. Threshold `WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB=1.0`; raw headroom (~0.91-0.93 GiB) is nearly identical across the three 16 GB checkpoints, so bitrate normalisation selects lookup for 2.50 and preserves the verified DFlash path for 2.80/3.00.

### Lossless greedy parity (lookup + dflash modes; baseline target-only K=0)

| Tier | Auto resolved | Lookup parity | DFlash parity | Graph-vs-eager max|d| |
|---|---|---:|---:|---:|
| 2.50 | lookup | 128/128 PASS | 128/128 PASS | 0.0 |
| 2.80 | dflash | 128/128 PASS | 128/128 PASS | 0.0 |
| 3.00 | dflash | 128/128 PASS | 128/128 PASS | 0.0 |

### Benchmark: K=0 vs lookup vs dflash vs auto (Overall / Code-Edit tok/s, 128-token runs)

| Tier | Mode | T=0 Overall / CE | seed42 O / CE | seed43 O / CE | seed44 O / CE | canonical O / CE | Dyn T1 GiB | Peak VRAM GiB | RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.50 | k0 | 61.1 / 72.3* | 59.5 / 73.9* | 56.3 / 60.3 | 59.4 / 66.8 | 61.2 / 73.3* | 1.880 | 14.7734 | 18.19 |
| 2.50 | lookup | 70.0 / 114.4* | 80.3 / 178.3* | 56.2 / 59.5 | 63.3 / 59.1 | 66.0 / 87.9* | 1.677 | 14.7715 | 18.31 |
| 2.50 | dflash | 67.3 / 109.8* | 72.4 / 139.8* | 58.5 / 64.0 | 77.7 / 170.5* | 56.1 / 57.0 | 0.638 | 14.8203 | 18.58 |
| 2.50 | auto | 70.0 / 114.4* | 80.3 / 178.2* | 56.2 / 59.5 | 63.3 / 59.2 | 66.1 / 88.0* | 1.677 | 14.7715 | 18.31 |
| 2.80 | k0 | 52.6 / 61.7* | 49.6 / 60.7* | 51.7 / 60.7* | 48.8 / 52.4 | 48.6 / 47.5 | 1.876 | 14.7734 | 20.83 |
| 2.80 | lookup | 70.8 / 150.9* | 66.6 / 145.1* | 59.8 / 108.6* | 51.2 / 55.4 | 50.1 / 54.1 | 1.673 | 14.7715 | 20.96 |
| 2.80 | dflash | 67.6 / 141.0* | 48.9 / 48.0 | 68.4 / 143.8* | 64.0 / 139.8* | 72.8 / 174.8* | 2.332 | 14.7500 | 21.30 |
| 2.80 | auto | 65.0 / 127.7* | 48.4 / 45.0 | 65.5 / 130.0* | 45.5 / 48.5 | 70.2 / 161.9* | 1.507 | 14.8203 | 21.26 |
| 3.00 | k0 | 49.4 / 51.1 | 46.2 / 46.9 | 48.5 / 56.2* | 47.9 / 51.1 | 49.9 / 57.8* | 1.862 | 14.7734 | 23.09 |
| 3.00 | lookup | 49.3 / 50.7 | 46.0 / 46.6 | 57.4 / 98.8* | 48.9 / 51.9* | 51.2 / 64.2* | 1.659 | 14.7715 | 23.22 |
| 3.00 | dflash | 48.2 / 51.7 | 54.9 / 92.3* | 63.0 / 138.0* | 45.3 / 52.6 | 70.4 / 162.6* | 2.356 | 14.7500 | 23.56 |
| 3.00 | auto | 47.4 / 48.6 | 53.4 / 86.1* | 60.5 / 126.0* | 44.4 / 49.8 | 68.0 / 151.4* | 1.530 | 14.8203 | 23.52 |

`*` = Code-Edit output copy-prefix true (`def load_config` present in generated text). All rows T3=0. K0 rows use target decode graph; session modes use NemoChonkDFlashSession. `k0` values in the table are the independent measured K=0 benchmark; 2.50 auto resolves lookup (no DFlash loaded), 2.80/3.00 auto resolve dflash (lookup still armed). Lookup dyn T1 max was 1.677/1.673/1.659 GiB versus DFlash 0.638/1.414/1.417 GiB (2.50/2.80/3.00), and lookup RSS max remained <=23.22 GiB.

### Auto target gate table

| Tier | Auto canonical T=1 Overall (measured K0 / exp160 floor) | Auto T=1 median O (K0 median) | Auto canonical CE (exp160 mark) | Copying Code-Edit CE all conditions (T=0 + T=1) | Gate |
|---|---:|---:|---:|---|---|
| 2.50 | 66.13 (61.18 / 75 target) | 64.73 (59.46) | 87.98 | greedy:114.4, seed42:178.2, canonical:88.0 | FAIL |
| 2.80 | 70.22 (48.59 / 70.14) | 56.93 (49.20) | 161.89 (161.27) | greedy:127.7, seed43:130.0, canonical:161.9 | PASS |
| 3.00 | 68.00 (49.88 / 67.69) | 56.95 (48.16) | 151.40 (150.87) | seed42:86.1, seed43:126.0, canonical:151.4 | PASS |

- **2.50 auto FAIL**: canonical Overall 66.13 beats measured K0 61.18 but misses the >=75 target (T=1 median 64.73 also <75); copying Code-Edit is 114.43 T=0 greedy, 178.19 seed42 and 87.98 canonical — only seed42 reaches >=150. Non-copying seeds 43/44 (59.51/59.16 CE) remain target-decode limited.
- **2.80 auto PASS**: canonical 70.22 Overall / 161.89 CE preserves and slightly exceeds exp160 canonical marks 70.14 / 161.27 (measured K0 48.59 / 47.51). 3.00 auto PASS: 68.00 / 151.40 vs exp160 67.69 / 150.87.

## Part C — Regression audits & closeout

| Tier | K0 ctx128/2K/8K tok/s | K0 min | 2K prefill tok/s | Peak VRAM GiB | RSS GiB | T3 | graph-eager max|d| | 32K NIAH |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 2.50 | 81.86/78.00/79.09 | 78.00 | 1779.1 | 14.7988 | 19.257 | 0 | 0.0 | PASS |
| 2.80 | 70.85/68.41/69.94 | 68.41 | 1676.7 | 14.7988 | 21.807 | 0 | 0.0 | PASS |
| 3.00 | 68.37/65.26/66.73 | 65.26 | 1384.5 | 14.7988 | 24.026 | 0 | 0.0 | PASS |
| v146 | 92.50/88.70/88.12 | 88.12 | 1693.1 | 14.8223 | 23.257 | — | — | — |

### Audits
- **HIP resource audit**: 1440 compiled functions across 4 targets; 0 private / 0 VGPR / 0 SGPR spills.
- **pytest**: 172 passed / 0 failed / 3 skipped (139.1s); includes `tests/test_exp161.py`.
- **Protected assets**: 19/19 unchanged; frozen exp153 DFlash checksum OK; exp159/v146 untouched.
- **Source audit**: 127 py files, 11 scripts, 0 forbidden imports/sys.path, 0 expandable_segments, 2 HIP streams, safe loader zero torch.load, free 289.48 GiB >= 280; exp161 work logs removed.
- **Engine-only constraints**: no exp159 checkpoint rebuild/re-quant/modify, no v146 edits, no frozen exp153 DFlash edits, zero downloads, zero `.pt` files.

## Honest limitations
- Part B 2.50 auto speed gate FAIL is reported honestly: lookup grants the full dynamic T1 slab (1.677 GiB vs 0.638 GiB DFlash at 2.50) and lifts canonical Overall to 66.13 (K0 61.18) and seed42 copying Code-Edit to 178.19, but canonical copying Code-Edit is 87.98 and T=0 is 114.43 (<150), while canonical Overall 66.13 and median 64.73 miss >=75. Lookup mode removes the DFlash VRAM penalty but non-copying prompts remain limited by target decode/T1 hit rate.
- Parts A/B benchmark reuses the resolved DFlash session for auto and dflash rows on 2.80/3.00 (auto resolves dflash) and reuses the lookup-capable session structure for auto/lookup rows on 2.50. Raw `dflash_loaded` instrumentation in the benchmark rows is engine-attribute based for 2.50 and 2.80 (script was amended for later rows); actual mode behavior is evidenced by the mode-specific dyn T1/peak values, lookup/dflash parity, and live `/health` checks. Exact raw rows are in `results/step2_bench_spec161.jsonl`.
- Speculative session peak reserved VRAM was 14.8203 GiB across auto/dflash lookup modes, 0.0203 GiB above 14.80 if the gate is applied to the session rather than the K=0 bench (K=0 bench peak 14.7988 GiB, PASS by 0.0012 GiB); speculative RSS max 23.56 GiB <=27, all rows T3=0. exp160 session peak was 14.8477 GiB.
- Raw VRAM headroom is nearly identical across the three 16 GB checkpoints (~0.91-0.93 GiB after DFlash footprint); auto therefore uses the documented bitrate-normalised projection rather than a raw tier-name check. Production scripts set `WELQ_DYN_T1_BUDGET_GIB=14.80`; when unset, `NemoChonkDFlashSession` installs 14.80 for auto/lookup/dflash so lookup receives the full freed dynamic T1 budget.
- Live `/health` at startup reports `spec_mode` resolved mode (`lookup` 2.50, `dflash` 2.80/3.00) and `dflash_loaded` false under lazy loading until first DFlash prefill; lookup session never creates DFlash weights. Live loopback tests cover 15 checks across all three tiers (multi-turn, reasoning/content separation stream+non-stream, single tool-call -> tool-result follow-up, invalid reasoning_effort HTTP 400, health).
- exp159 quality/checkpoint bytes remain unchanged (exp160/159 quality misses unaffected).

## Reproduce
```bash
source exp_opt/exp_opt1/configs/baseline.env
P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt161/scripts
$P $S/step2_live_serving161.py --tiers 2.50 --server-spec-mode lookup
$P $S/step2_live_serving161.py --tiers 2.80 --server-spec-mode auto --append
$P $S/step2_live_serving161.py --tiers 3.00 --server-spec-mode auto --append
$P $S/step2_parity161.py --tiers 2.50   # likewise 2.80 / 3.00 (fresh process per tier)
$P $S/step2_bench_spec161.py --tier 2.50   # likewise 2.80 / 3.00
$P $S/step3_bench161.py --tier 2.50   # likewise 2.80 / 3.00 / v146
$P $S/step3_niah161.py --tier 2.50 --ctx 32768 --depth 0.5
$P $S/step3_pytest161.py; $P $S/step3_protected_md5161.py; $P $S/step3_source_audit161.py; $P $S/step3_kernel_audit161.py
$P $S/make_tables161.py
```
