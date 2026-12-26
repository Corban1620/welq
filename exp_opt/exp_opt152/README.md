# exp152 — Phase 17A: Cascade-3 64-split gate, C++/HIP NemoChonk offload, universal zero-VRAM lookup

Add-only Phase 17A. Step 0 gates Cascade-3 ns64 attention to `ctx>=16384` (restoring the frozen exp141 baseline); Step 1 adds C++/HIP offload helpers (`cpp_session.cpp`, `fetch_blobs.hip`) and benchmarks exp146 NemoChonk; Step 2 packs a public mxfp4 MTP surrogate under 1 GiB because the required BF16 MTP repo is gated 401; Step 3 implements the shared C++ suffix matcher + `NSTRONG`/`AGREE` fusion + cost governor wired into all four model families; Step 4 records full lossless/server/audit evidence.

## Verdict

- **Step 0 Cascade-3 gate:** PASS (source gate present; ctx 128/2K/8K are faster than frozen exp141; `regression_pct <= 1%`).
- **Step 1 C++/HIP offload:** helpers/kernel audit/parity pass; **speed gates HONEST FAIL** (26.18/26.54 tok/s < 75; prefill 248.8/299.1 < 900).
- **Step 2 DMTP5:** surrogate pack <=1 GiB with reload bit_error=0 PASS; **BF16 parity and DMTP5 speed HONEST FAIL/blocked** (required BF16 repo HTTP 401; no BF16 drafter).
- **Step 3 universal lookup:** matcher/MC/NSTRONG/AGREE/cost-governor pass; Code-Edit >=1.25x passes Qwen4 and Muse, **fails Cascade3 and NemoChonk (hook-only, no batched verify 0.992/0.998-1.696)**.
- **Step 4:** lossless parity 128/128 x3 + NemoChonk 256/256, MC TV<=0.03, SSE both, kernel audit 37 funcs zero spills, pytest 136 pass, protected 19/19, source/disk audit PASS.

## Gate table (Step 0–2)

| Step | Gate | Verdict | Evidence |
|---|---|---|---|
| 0 | ns64 iff ctx>=16384 source gate | **PASS** | present=True; ns32 below 16K |
| 0 | frozen exp141 regression <=1% | **PASS** | worst -9.525% (negative=faster), abs max 9.918% |
| 1 | C++ core plan/pinning/session_loop + mapped fetch_blobs parity | **PASS** | plan [15, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0]; favored cpu 15; fetch 598304B maxdiff 0 |
| 1 | NemoChonk exact-FP32 parity 64/64 | **PASS** | 64/64 mincos 0.9999998 |
| 1 | plain K0 >=75 tok/s @128/2K, >=60 @64K | **FAIL** | 128 26.18 / 2K 26.54 tok/s; 64K not run (gate already failed) |
| 1 | prefill >=900 tok/s @2K/8K | **FAIL** | 2K 248.8 / 8K 299.1 tok/s |
| 1 | VRAM <=15.2 GiB, RSS <=28 GiB | **PASS** | decode peak reserved 14.435; prefill peak 14.682 GiB; RSS max 23.87 GiB |
| 2 | pack <=1.00 GiB zero-pickle safetensors + bit_error=0 | **PASS** | 954,983,280 B file / 955,159,498 B dir <= 1,073,741,824; reload 24 tensors bit_error 0 |
| 2 | BF16 16-step parity min cos>=0.995, >=14/16 top-1 | **FAIL (blocked)** | required repo HTTP 401; mxfp4 surrogate packed instead |
| 2 | DMTP5+Lookup T=1.0 >=115 Overall / >=150 Code-Edit / >=95 @60K | **FAIL (unmeasured)** | no BF16 DMTP5 drafter available; lookup-only measured below |

## Step 0 Cascade-3 regression (frozen exp141 3.0bpw, K=0 graph)

| ctx | exp141 baseline tok/s | gated tok/s | regression_pct | abs delta % | pass |
|---|---|---|---|---|---|
| 128 | 120.65 | 132.62 | -9.918 | 9.918 | True |
| 2048 | 118.89 | 130.63 | -9.874 | 9.874 | True |
| 8192 | 114.75 | 125.68 | -9.525 | 9.525 | True |

## Step 1 NemoChonk offload benchmark (exp146 frozen anchor, hybrid, budget 14 GiB)

| Metric | exp152 | Gate | Verdict |
|---|---|---|---|
| K=0 ctx128 decode | 26.18 tok/s (38.198 ms/tok), hit 85.215% | >=75 | FAIL |
| K=0 ctx2048 decode | 26.54 tok/s (37.678 ms/tok), hit 90.717% | >=75 | FAIL |
| Prefill 2048 / 8192 | 248.8 / 299.1 tok/s | >=900 | FAIL |
| Peak reserved VRAM / RSS | 14.682 GiB / 23.87 GiB | <=15.2 / <=28 | PASS |
| Exact-FP32 parity | 64/64 mincos 0.9999998 | 64/64 mincos>=0.99999 | PASS |
| C++ helper unit checks | session hits/misses 3/39, fetch maxdiff 0 | 0 diff | PASS |

Honest note: the Python layer loop remains; exp152 adds audited C++/HIP offload helpers (`cpp_session.cpp`, `fetch_blobs.hip`) and micro-adapted cache stats but does not replace the 16k-aten/token engine path, hence speed misses.

## Step 2 DMTP5 pack (public mxfp4 surrogate; required BF16 repo gated)

| Item | Value |
|---|---|
| BF16 repo access | HTTP 401 `nativ-community/NemoChonk-Nano-95B-A7B-Preview-MTP-bf16`; no token |
| Fallback source | `nativ-community/NemoChonk-Nano-95B-A7B-Preview-mxfp4 mtp-native.safetensors` |
| Packed file | `work/welq_nemochonk_dmtp5/dmtp5.safetensors` 954,983,280 B (dir 955,159,498 B) <= 1,073,741,824 B |
| Codec | experts group128 asym s2 BF16 scales (1024 tensors), dense row-sym int4 (24); zero-pickle |
| Reload check | 24 tensors, bit_error=0, sha256 `8e3fe3d41a053e57…` |
| BF16 16-step parity / DMTP5+Lookup speed | **FAIL/blocked** (no BF16 source; mxfp4 surrogate is lossy relative to gated BF16, no BF16 parity claim) |

## Step 3 universal zero-VRAM lookup (shared C++ matcher + NSTRONG/AGREE + governor)

Micro: matcher 0.00524 ms/query (<0.05 PASS), NSTRONG>=6 / AGREE 3–5 with 1–2 drafter tokens, MC N=2000 TV=0.02903 (<=0.03 PASS), 0 B VRAM delta; receiver cost governor width 3 -> burst after 2 full hits; offloaded-MoE miss-byte throttle.

| Model | Code-Edit hit % | T0 off -> on tok/s | T0 speedup vs K0 | T1.0 speedup vs K0 | T0 lossless | Chat overhead max % | Code-Edit gate >=1.25x |
|---|---|---|---|---|---|---|---|
| Qwen4 | 100.0 | 154.96 -> 170.66 | 1.459x | 1.55x | True | 0.38% | PASS |
| Muse-Glimmer | 100.0 | 87.11 -> 203.35 | 4.931x | 4.859x | True | 0.24% | PASS |
| Cascade 3 | 89.1 | 130.49 -> 129.45 | 0.992x | 1.006x | True | 0.47% | FAIL |
| NemoChonk | 100.0 | 16.29 -> 27.64 | 1.696x | 0.998x | True | -5.59% | FAIL |

- Universal speed gate >=1.25x Code-Edit all 4 models: **FAIL** — Qwen4/Muse pass; Cascade3 and NemoChonk expose lookup hooks/governor but have no batched `M=2..4` verify path, so their speedup is ~1.0 (NemoChonk T0 cache-warm run is not counted as drafting).
- Novel-chat overhead (on vs off same session): max 0.47% <=1% **PASS** (per-run 64-token noise; mean lookup <0.06 ms/call).
- K=0 no hijack: lookup-only hooks leave greedy outputs identical; lossless parity in Step 4. NSTRONG/AGREE fusion never overrides neural drafters; AGREE requires drafter agreement.

## Step 4 lossless, server, NemoChonk T0/T1 and audits

| Check | Result | Gate | Verdict |
|---|---|---|---|
| Greedy lossless Qwen4 128/128 | 128/128 | exact | PASS |
| Greedy lossless Muse 128/128 | 128/128 | exact | PASS |
| Greedy lossless Cascade3 128/128 | 128/128 | exact | PASS |
| Greedy lossless NemoChonk 256/256 | 256/256 (off 25.79 / on 27.93 tok/s) | exact | PASS |
| NemoChonk T0 / T1.0 (64 tok, lookup hooks) | 27.95 / 28.14 tok/s, peak 13.1152 GiB, RSS 23.85 GiB | report | measured |
| Point-mass MC N=2000 | TV 0.02903 | <=0.03 | PASS |
| NemoChonk+Lookup SSE | health True lookup True nonstream True SSE True (18 chunks, TTFT 0.0008s) | 200 + SSE | PASS |
| Cascade3+Lookup SSE | health True lookup True nonstream True SSE True (8 chunks, TTFT 0.2238s) | 200 + SSE | PASS |
| HIP kernel audit | 37 functions across fetch_blobs/nemochonk_decode: 0 priv / 0 VGPR / 0 SGPR spills | zero | PASS |
| pytest | 136 passed, 0 failed, 0 skipped (33.6s) | 100% | PASS |
| Protected 19 tags | 19 tags unchanged=True | all | PASS |
| Source/runtime/disk audit | files 108, forbidden 0, expandable False, active streams 2, safe loader zero torch.load True, free 388.63 GiB | >=380 GiB | PASS |

## Honest limitations

- Required BF16 MTP repo remains gated (HTTP 401); mxfp4 surrogate packed under 1 GiB is a compressed representation, not BF16-source parity. No DMTP5 draft/full-model eval exists.
- NemoChonk engine speed remains 26–28 tok/s (far below 75/60), prefill 249–299 tok/s (below 900), because the Python layer loop was not replaced; C++/HIP helpers and mapped fetch are audited and wired/tested only.
- Universal lookup actually accelerates only Qwen4 and Muse (both have batched verify). Cascade3/NemoChonk are hook-only; NemoChonk T0 1.696x in the 64-token run is cache warming noise, excluded from gate claims.
- 64K plain NemoChonk K0 was not run after the 128/2K gate failed; no DMTP5 60K measurement.

## Reproduce

```bash
source exp_opt/exp_opt1/configs/baseline.env
P=exp_opt/exp_opt1/.venv/bin/python; S=exp_opt/exp_opt152/scripts
$P $S/step0_cascade_gate152.py
$P $S/step1_offload152.py --parts helpers
$P $S/step1_offload152.py --parts bench --ctxs 128,2048 --prefill 2048,8192
$P $S/step1_parity152.py
$P $S/step2_pack_dmtp5.py
$P $S/step3_lookup_models152.py --models micro,qwen4,muse,cascade,nemochonk
$P $S/step4_lossless152.py
$P $S/step4_nemochonk_heavy152.py
$P $S/step4_server152.py
$P $S/step4_kernel_audit152.py
$P $S/step4_protected_md5_152.py
$P $S/step4_source_audit152.py
$P $S/step4_pytest152.py
$P $S/make_tables152.py
```

exp152 README generated from `results/*.jsonl` by `make_tables152.py`; all asserted cells match results.
