# exp164 — Phase 16E: Cascade-3 quant repair + >16K engine gate

Scope: (A) strict `pos > 16384` 64-split attention gate, exact graph-vs-eager boundary parity, 16K faster branch, fast-verify lossless + net speedup; (B) KL-weighted spine allocation, exact zero-padding 2D Hadamard block-64 kernels/quantizer, ReLU² post-activation Stage-3 scaling with strict held-out KL accept/revert; (C) honest Cascade-3 2.0/2.25/2.5 showdown vs exp151 and full audits.

## Verdict — HONEST PARTIAL

- **Part A engine:** **PASS** (source strict gate, boundary graph-vs-eager 0.0 at 128/2K/8K/16384/16385/20K/32K, 16K branch faster, fast-verify 128/128 lossless + net speedup; K0 faster than exp151 at 128/2K/8K; >16K VRAM/RSS/T3 gates pass).
- **Part B quant repair:** **PARTIAL** — 2D zero-padding quantizer + block-64 HIP decode/prefill kernels pass parity and audits; KL-weighted spine allocator rebuilt the 3 tiers under exact ceilings with `bit_error=0` and repack equality; ReLU² Stage-3 fix + strict held-out KL guard ran (2.0 accepted 4 layers / val KL -0.81%; 2.25 & 2.5 whole-tier guard reverted, honest log).
- **Part C quality/showdown:** **FAIL** — strict ladder passes, but each tier loses exp151 on all 9 metrics (0/9) and on domains (0/11, 3/11, 3/11); WT2 PPL/KL/Top-1 also lose. 32K NIAH 0/3 on all three exp164 tiers. Per the cleanup rule the rejected exp164 checkpoints were removed and locked exp151 checkpoints retained.
- **Full expert 2D-Hadamard re-encode of the 5,888 routed experts was not run** (multi-hour full rebuild); the rebuilt checkpoints kept exp151 1D-block-128 expert bitstreams and re-quantized only KL-weighted spine entries (surgical rebuild), so the 2D-Hadamard repair is proved at kernel/quantizer parity level only, not applied to the rejected checkpoint. Config honestly declares 128/128 blocks for the surgical bitstreams.

## Part A — strict >16K gate and fast verify (pre-rebuild exp151 2.0 ckpt)

| Check | Result | Evidence |
|---|---|---|
| Source gate `if self.pos > 16384:` + two captured graphs (`_capture_one_graph(16385)`) | **PASS** | `engine_gate_source164` |
| Graph-vs-eager max abs diff at pos 128, 2048, 8192, 16384 (ns32) and 16385, 20480, 32768 (ns64) | **0.0 all 7** | `boundary_parity164` all pass |
| Cross-kernel diagnostic ns32 vs ns64 at boundary | 1.12e-5 max abs | `handoff_cross_kernel164` |
| 16K branch: new ns32 opt2g vs pre-fix ns64 at pos 16384 (median 3 reps) | **125.88 vs 125.73 tok/s (1.0012x)** | `ctx16k_gate164` |
| K0 128/2K/8K tok/s vs exp151 logged baseline (130.05/128.67/124.80) | **135.88 / 134.30 / 130.33** (all faster; >=124.8) | `k0_bench164` |
| K0 16K/24K/32K tok/s; peak reserved <=14.80; T3=0 | **124.84 / 120.10 / 115.78**; 9.04 GiB; T3=0 | `k0_bench164` |
| Fast verify 128 tokens: exact matches | **128/128 lossless** | `fast_verify164` |
| Fast verify net speedup vs K0 graph path | **135.83 vs 135.53 tok/s (1.0022x)** (112/112 accepted, 16 rounds, 0 rollbacks) | `fast_verify164` |
| Contiguous recurrent state snapshot/restore (2 bulk copies) made rollback cheap; verified by exact graph parity | PASS | `nemotron_engine.py` |

## Part B — quant repair evidence

### Zero-leakage calibration audit

`cal_sc_cascade3` reused (516,096 tokens; 87.3% on-policy): eval/WT2 char-64 overlap 0, alnum overlap 0, SHA text overlap 0 → `results/cal_leakage_audit164.json`.

### KL-weighted sensitivity (layer-swap end-to-end KL)

52 layers measured on BF16-vs-exp151, cal window 13, 4×128 tokens: mean layer KL 0.009475, median 0.004638, max 0.054793, min 0.000397 (`step1_klsens164.jsonl`/summary). Allocator uses exp151 true MSE × exp164 KL weight; spine options int8 LDLQ+BCD vs Col128 4.0, expert rates fixed exp151, tight slack local search.

| Tier | Spine int8 / col128 | Changed spine | Stored text layers (B) | Ceiling (B) | Slack vs ceiling (B) | vs exp151 (B) |
|---|---|---:|---:|---:|---:|---:|
| 2.0 | 88 / 28 | 59 | 8,041,498,608 | 8,042,636,496 | 1,137,888 | -432,452 |
| 2.25 | 88 / 28 | 59 | 9,038,370,288 | 9,038,884,560 | 514,272 | -432,452 |
| 2.5 | 88 / 28 | 48 | 10,033,832,432 | 10,035,132,624 | 1,300,192 | -1,241,128 |

### 2D zero-padding Hadamard + ReLU² Stage-3 + tail

- Quantizer: `choose_hadamard_blocks` → (64,128) for up 1920×2688 active 1856 and (128,64) for down 2688×1920 active 1856; `had2d_block` orthogonal/involution exact; padded blocks stay exactly zero (`tests/test_exp164.py`).
- HIP block-64 kernels (`col128_prep_x_v2_b64`, `col128_prep_x1_v2_b64`, `col128_row_transform_512_b64`, `dequant_col128_wprime_b64`, `prefill_had_in_b64`, `prefill_moe_down_had_b64`) parity: dequant max_abs 4.4e-4 / cos 0.9999987; prep/row 0.0 / cos 1.0; prefill max_abs 7.8e-3 / 1.4e-2 / cos >=0.9999986; `pass_all=True`.
- ReLU² post-activation weighted alpha grid + damping 0.5/clamp ±0.15 + dead-block guards (`welq/quant/relu2_stage3.py`).
- Stage-3 scale results (held-out window 9, 4×512 tokens strict guard):

| Tier | Changed layers | Accepted layers | Mean/Max layer MSE reduction % | Base val KL → Candidate val KL | Guard |
|---|---:|---:|---|---|---|
| 2.0 | 23 | 4 | 0.031 / 1.174 | 0.182030 → 0.180559 (-0.808%) | **accepted** |
| 2.25 | 23 | 7 | 0.066 / 1.697 | 0.152075 → 0.156100 (+2.65%) | **reverted** (zero `.bak`, original layers restored) |
| 2.5 | 23 | 5 | 0.047 / 1.595 | 0.143874 → 0.146943 (+2.13%) | **reverted** |

- Tail `final_norm` optimizer (clean windows 11/12, 16 steps) accepted all tiers: val KL 0.201715→0.201546 (-0.084%), 0.171465→0.171003 (-0.270%), 0.161894→0.161481 (-0.255%).

### Integrity / ceilings (before cleanup)

| Tier | bit_error | Repack checks | Zero sidecars/.pt | text layers <= ceiling | total tensor <= ceiling | file bytes | pass |
|---|---:|---:|---|---:|---:|---:|---|
| 2.0 | 0.0 | 5917 | yes | 8,041,498,608 <= 8,042,636,496 | 8,922,575,348 <= 8,923,713,236 | 8,926,110,796 | PASS |
| 2.25 | 0.0 | 5917 | yes | 9,038,370,288 <= 9,038,884,560 | 9,919,447,028 <= 9,919,961,300 | 9,922,981,084 | PASS |
| 2.5 | 0.0 | 5917 | yes | 10,033,832,432 <= 10,035,132,624 | 10,914,909,172 <= 10,916,209,364 | 10,918,443,732 | PASS |

52/52 layers, 5,888 experts per tier, lm_head 176,428,292 B; finalize `pass_all=True` all tiers.

## Part C — showdown vs exp151 (same BF16 teacher/eval harness, 55 conv / 34,089 tokens + WT2 10×2048)

| Tier | Mean KL new vs exp151 | Median KL | Top-1 % | PPL | WT2 PPL | WT2 mean KL | WT2 Top-1 % | Metric wins | Domain KL wins |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2.0 | **0.096558** vs 0.092257 | 0.011725 vs 0.011006 | 90.466 vs 90.733 | 2.20197 vs 2.19663 | 10.4413 vs 10.2717 | 0.35091 vs 0.33820 | 74.42 vs 75.04 | 0/9 | 0/11 |
| 2.25 | **0.083866** vs 0.079048 | 0.009477 vs 0.009038 | 91.235 vs 91.399 | 2.19816 vs 2.19666 | 10.0346 vs 9.9755 | 0.30843 vs 0.30247 | 75.84 vs 76.30 | 0/9 | 3/11 |
| 2.5 | **0.071236** vs 0.068308 | 0.008199 vs 0.007802 | 91.757 vs 91.942 | 2.19705 vs 2.18840 | 9.6677 vs 9.6216 | 0.26743 vs 0.26193 | 77.66 vs 77.72 | 0/9 | 3/11 |

Strict monotonic ladder (2.5 < 2.25 < 2.0 on all 8 metrics, Top-1 decreasing) **PASS**; each-tier-all-metrics-strictly-better-exp151 **FAIL**; bytes <= exp151 **PASS** for all 3; **quality gate FAIL**. Top-20 per-domain KL diagnostics are in `results/step3_eval164.jsonl` (`top_kl_by_domain`).

### Engine verification on exp164 tiers

- Exact-FP32 parity 128/128 per tier, min cos 0.99999899 / 0.99999958 / 0.99999893, graph-vs-eager 0.0, prefill 32/32: **PASS all tiers**.
- K0 128/2K/8K/16K/24K/32K tok/s (peak reserved): 2.0 **140.12/138.59/134.71/128.94/123.84/118.95** (9.02 GiB); 2.25 **137.23/135.62/131.84/126.27/121.10/116.42** (9.96); 2.5 **133.54/132.24/128.59/123.29/118.32/113.92** (10.85). All >>14.80 headroom, T3=0.
- Prefill @2K/8K: 2376/3351, 2315/3360, 2489/3416 tok/s (targets 2100/3000 PASS).
- 32K INT4 NIAH: exp164 **0/3 each tier** (peak VRAM 10.58/11.51/12.43 GiB <=14.80, RSS 3.8-4.1 GiB <=27, T3=0); control exp151 2.0 on the same harness 1/3 (trial 0 emitted correct digits `739184` without `passkey-` prefix, trial 1 exact, trial 2 `passkey` incomplete) → engine/VRAM path fine, retrieval quality/format degraded by rejected spine reallocation.

## Audits and closeout

| Check | Result |
|---|---|
| HIP resource audit | **PASS** 1,515 compiled functions across gemv l7/l10, nemochonk l10, viterbi l10, nemotron_decode l10 — 0 private / 0 VGPR spills / 0 SGPR spills |
| Protected assets | **PASS** 19/19 unchanged + exp153 DFlash read-only md5/sha unchanged + exp162 locked 2.50/2.80/3.00 SHA256SUMS 51/51 verified + v146 metadata identical |
| Source audit | **PASS** 131 py / 26 scripts, 0 forbidden imports/sys.path, 0 `torch.load` in safe loader, 0 `.pt`, 0 exp runtime loaded, streams 2, disk 288.65 GiB >=280 |
| Pytest | **PASS** 183 passed / 0 failed / 3 skipped (includes `tests/test_exp164.py`) |
| Cleanup | **remove164** per rule (quality failed): deleted BF16 source shards, teacher caches, streams/scratch, rejected exp164 ckpt; exp151 ckpt retained; free disk 288.29 GiB >=280; protected teacher cache intact |

## Reproduce

```bash
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export PYTHONPATH=. MALLOC_ARENA_MAX=1
PY=exp_opt/exp_opt1/.venv/bin/python
$PY exp_opt/exp_opt164/scripts/step1_engine_gate164.py --tier 2.0        # Part A gate (needs exp151 ckpt)
$PY exp_opt/exp_opt164/scripts/step1_2d_kernel_parity164.py              # 2D Hadamard kernel parity
# Part B rebuild (requires BF16 snapshot; deleted at closeout):
#   step0_cal_audit164.py -> step1_klsens164.py -> step0_teacher_wt2_164.py -> stage3_teacher164.py
#   step1_alloc_spine164.py -> step1_surgical164.py --tier {2.0,2.25,2.5}
#   step1_finalize164.py --tier T -> stage3_tail164.py {teacher,tier --tier T,optimize --tier T}
#   stage3_scales164.py --tier T -> step1_finalize164.py --tier T
$PY exp_opt/exp_opt164/scripts/step3_engine_parity164.py --tier 2.0
$PY exp_opt/exp_opt164/scripts/step3_engine_bench164.py --tier 2.0
$PY exp_opt/exp_opt164/scripts/step3_niah164.py --tier 2.0
$PY exp_opt/exp_opt164/scripts/step5_kernel_audit164.py
$PY exp_opt/exp_opt164/scripts/step6_protected164.py
$PY exp_opt/exp_opt164/scripts/step7_source_audit164.py
$PY exp_opt/exp_opt164/scripts/step7_pytest164.py
```

Results: `exp_opt/exp_opt164/results/*.jsonl` (`step1_engine_gate164`, `step1_2d_parity164`, `step1_klsens164`, `step1_alloc164_spine`, `step1_finalize164_*`, `step3_scales_*`, `step3_tail_nll164_*`, `step3_eval164`, `step3_wt2_164`, `step2_compare164`, `step3_engine_parity164_*`, `step3_engine_bench164_*`, `step3_niah164_*`, `step5_kernel_audit164`, `step6_protected164`, `step7_source_audit164`, `step7_pytest164`, `step8_cleanup164`). The rejected exp164 checkpoints are intentionally absent; exp151 remains the active Cascade-3 family.
