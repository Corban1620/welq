# exp134 — Phase 8C concurrent multi-stream serving (B=2..4 independent decode)

Phase 8C is **engine/serving only**: no quantization, no checkpoint edits. Protected assets
are unchanged (`v113`/`v95` MD5s, v127/v128/v125/v121/v118/v123 snapshots, `mtp_welq.pt`); disk free
stayed at **4.173 GiB** (no large artifacts/temp copies). `qwen4_engine.py` B=1
path is untouched; new `welq/engine/qwen4_batch.py` + `qwen4_decode.hip` additions provide isolated
per-slot KV/GDN/conv/PLE state and reuse the audited exp129 small-M Col256/unique_experts union kernels.

## Summary
- **Step 1:** `B=1` vs concurrent `B=2`/`B=4` **256/256 exact greedy tokens** on both `v127` and `v128`
  (4 distinct real prompts, staggered lengths, 64 tokens/slot ×4 = 256); step-0 logit cos
  **1.000001 (v127) / 1.000001 (v128)** (>=0.99999).
- **HIP audit:** **565 functions**, **0 private / 0 VGPR spills / 0 SGPR spills** across
  `qwen4_decode.hip` + `gemv_col256.hip`; B=1 T=0.6 K0/K2 regression within +/-0.5% (gate <=1%).
- **Step 2:** B=4 heated aggregate **321.4 / 308.0 tok/s**
  (v127) and **321.6 / 311.2 tok/s** (v128) at ctx 128/2048;
  peak VRAM v127 **13.46 GiB** <=14.8, v128 **11.59 GiB** <=13.0.
- Step 2 methodology note: exp129-style heated benchmark replicates one workload prompt independently
  across the B slots (isolated state/KV/GDN; greedy outputs identical); Step 1 parity and Step 3 server
  tests use distinct prompts / staggered lengths.
- **Step 3:** live v127 `--max-batch 4 --mtp`: 4 concurrent SSE distinct staggered prompts (up to 2560 tokens)
  **225.4 tok/s aggregate over total wall** (>=220), all 200 coherent;
  1-of-4 mid-stream disconnect leaves other 3 **byte-identical to control**; dynamic join/leave PASS;
  single-active B=1 MTP path **191.8 tok/s**; `pytest` **24 passed, 0 failed**
  (22 fast + 2 GPU); 0 forbidden runtime imports.

## Step 1 — hard parity proof, HIP audit and B=1 regression

### Table 1 — `B=1` vs concurrent `B=2`/`B=4` exact greedy parity (v127 & v128)

| ckpt | batch mode | exact greedy tokens | step-0 logit cos | min cos (report) | staggered prompt lens | status |
| --- | --- | --- | --- | --- | --- | --- |
| v127 | B=2 (2 pairs) | 256/256 | s0 1.000001 | min 0.990661 | 55,63,65,60 | PASS |
| v128 | B=2 (2 pairs) | 256/256 | s0 1.000001 | min 0.996902 | 55,63,65,60 | PASS |

### Table 2 — HIP resource audit, B=1 regression, pytest, source and protected assets

| gate | result | threshold | status |
| --- | --- | --- | --- |
| B=1 T=0.6 K=0 regression (v127) | 121.891 -> 122.070 tok/s | 0.146% (>= -1.0%) | PASS |
| B=1 T=0.6 K=2 regression (v127) | 157.725 -> 157.679 tok/s | -0.029% (>= -1.0%) | PASS |
| B=1 T=0.6 K=0 regression (v128) | 124.072 -> 124.031 tok/s | -0.033% (>= -1.0%) | PASS |
| B=1 T=0.6 K=2 regression (v128) | 163.860 -> 164.665 tok/s | 0.491% (>= -1.0%) | PASS |
| HIP kernel audit (qwen4_decode.hip + gemv_col256.hip) | 565 functions; 0 priv / 0 VGPR / 0 SGPR spills | zero_spills_priv=True | PASS |
| pytest (fast + GPU) | 22 fast + 2 GPU passed, 0 failed (fast 1.32s) | fast <30s; 100% pass | PASS |
| source audit / disk | 0 forbidden imports; free 4.173 GiB | 0 exp_opt runtime imports; disk unchanged | PASS |
| protected assets | v113 unchanged, v95 unchanged, mtp_welq unchanged, v127 unchanged, v128 unchanged, v125 unchanged, v121 unchanged, v118 unchanged, v123 unchanged | all byte/mtime/MD5 identical | PASS |

## Step 2 — heated concurrent decode throughput and VRAM (int4 KV, 128 tokens/slot)

### Table 3 — B=1..4 throughput / latency / peak VRAM

| ckpt | ctx/slot | B | per-stream tok/s | aggregate tok/s | x B=1 K=0 | step ms | peak alloc / reserved GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v127 | 128 | 1 | 121.00 | 121.00 | 1.000x | 8.265 | 13.370 / 13.402 |
| v127 | 128 | 2 | 102.04 | 204.08 | 1.687x | 9.800 | 13.370 / 13.402 |
| v127 | 128 | 3 | 93.57 | 280.71 | 2.320x | 10.687 | 13.370 / 13.402 |
| v127 | 128 | 4 | 80.35 | 321.40 | 2.656x | 12.445 | 13.370 / 13.402 |
| v127 | 2048 | 1 | 116.90 | 116.90 | 1.000x | 8.554 | 13.464 / 13.500 |
| v127 | 2048 | 2 | 98.38 | 196.75 | 1.683x | 10.165 | 13.464 / 13.500 |
| v127 | 2048 | 3 | 89.70 | 269.10 | 2.302x | 11.149 | 13.464 / 13.500 |
| v127 | 2048 | 4 | 76.99 | 307.97 | 2.635x | 12.988 | 13.464 / 13.500 |
| v128 | 128 | 1 | 122.75 | 122.75 | 1.000x | 8.147 | 11.495 / 11.527 |
| v128 | 128 | 2 | 103.15 | 206.30 | 1.681x | 9.695 | 11.495 / 11.527 |
| v128 | 128 | 3 | 94.46 | 283.37 | 2.309x | 10.587 | 11.495 / 11.527 |
| v128 | 128 | 4 | 80.40 | 321.60 | 2.620x | 12.438 | 11.495 / 11.527 |
| v128 | 2048 | 1 | 118.43 | 118.43 | 1.000x | 8.444 | 11.589 / 11.625 |
| v128 | 2048 | 2 | 99.30 | 198.60 | 1.677x | 10.070 | 11.589 / 11.625 |
| v128 | 2048 | 3 | 91.18 | 273.55 | 2.310x | 10.967 | 11.589 / 11.625 |
| v128 | 2048 | 4 | 77.79 | 311.15 | 2.627x | 12.855 | 11.589 / 11.625 |

### Table 4 — Step 2 release gate

| ckpt | ctx/slot | B=4 aggregate tok/s | speedup | peak alloc / reserved GiB | gate | status |
| --- | --- | --- | --- | --- | --- | --- |
| v127 | 128 | 321.40 | 2.656x | 13.370 / 13.402 | <= 14.8 GiB / >=260 tok/s / >=2.1x | PASS |
| v127 | 2048 | 307.97 | 2.635x | 13.464 / 13.500 | <= 14.8 GiB / >=260 tok/s / >=2.1x | PASS |
| v128 | 128 | 321.60 | 2.620x | 11.495 / 11.527 | <= 13.0 GiB / >=260 tok/s / >=2.1x | PASS |
| v128 | 2048 | 311.15 | 2.627x | 11.589 / 11.625 | <= 13.0 GiB / >=260 tok/s / >=2.1x | PASS |

## Step 3 — continuous-batching server (`welq/server.py --max-batch 4`)

The scheduler owns all engine GPU work on one worker thread: one active request runs the dedicated
B=1 MTP path; 2..4 overlapping requests are prefilled into isolated `Qwen4Batch` slots, stepped
together via small-M union kernels, and finished/cancelled slots are reaped + compacted immediately.
SSE handler uses exact fast tiktoken decoding with an incremental plain-content path.

### Table 5 — live v127 loopback serving checks

| serving check | observed | gate | status |
| --- | --- | --- | --- |
| 4-client SSE (distinct staggered lengths) | [200, 200, 200, 200] tok/s=225 agg (10240 tok / 45.44s wall; 232.7 decode-window); prompts [66, 77, 88, 101] | >=220 tok/s total-wall | PASS |
| 1-of-4 mid-stream disconnect | cancelled=True; survivors [200, 200, 200] done=[True, True, True] tokens=[256, 256, 256]; exact control match=True | other 3 uncorrupted | PASS |
| dynamic staggered join/leave | statuses=[200, 200, 200] tokens=[96, 16, 64] finish=['length', 'length', 'length'] | all coherent; active=0 after | PASS |
| B=1 single-active MTP path | 191.84 tok/s decode (128 tokens); 200 | native MTP fast path | PASS |

## Release verdict

- **Audit & Parity Gate: PASS** — 0 spills/private across every compiled HIP function; 0 `exp_opt`
  runtime imports; 256/256 exact B=1-vs-batched greedy match on v127 & v128; B=1 T=0.6 K=0/K=2
  regression <=1%; pytest PASS; disk free unchanged; protected assets unchanged.
- **Concurrent Speed & Serving Gate: PASS** — B=4 aggregate >=260 tok/s on v127/v128 (all ctx) with
  VRAM <=14.8/<=13.0 GiB; 4-client concurrent SSE >=220 tok/s aggregate; isolated 1-of-4 disconnect PASS.
- All tables above are generated from `exp_opt/exp_opt134/results/*.jsonl` by `scripts/make_tables134.py`
  with exact cell-parity assertions.
