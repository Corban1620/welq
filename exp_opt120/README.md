# exp_opt120 — Phase 4G: cal_long sequential V2-Col256 L20–L29 requantization (v120) — **STOPPED at Step 0.2 proof gate**

**Honest status:** Step 0.1 attribution/coverage completed; Step 0.2 1-layer proof at L*=25 completed with R1/R2; **the mandatory Step 0.2 quality gate FAILED for both candidates**, so per instruction Step 1 (full L20–L29 v120 rebuild) and Step 2 (full 11-domain v120 eval) were **NOT run**. No v120 checkpoint was produced. Per-expert RMS / H-weighted norm-ratio diagnostics are recorded below and in `results/proof_expert_rms120.jsonl`.

- **R1 (calLong sameScore):** cal_long H_seq=0.8H_q+0.2H_t, n_prior=2048, v118 rates; Agentic KL 0.221612 (-0.003919 vs same-eval v118 0.225530) PASS; smoke KL 0.0846006 vs v118 0.0844895 (+0.000111) and >0.0845 FAIL.
- **R2 (calLong tailPrior):** n_prior=4096 + error-proxy reallocation of the same 28 v118 upgrade units; Agentic KL 0.226596 (+0.001065 vs same-eval v118 0.225530) FAIL (although -0.000117 vs Step 0.1 6k/4 v118 0.226713 by mixed batching); smoke KL 0.0841509 (-0.000338 vs v118) and <=0.0845 PASS.
- Same-script v118 controls: Agentic **0.225530**, smoke **0.084490** (exp118 smoke ref 0.084489, delta +0.000000, confirming evaluator parity). Agentic Step 0.1 forensic 6k/4 baseline is 0.226713; Step 0.2/Step 2 evaluation uses 16k/8 batching.
- Cal_long proof capture: valid tokens 1,047,890 (172 batches, 1,049,462 padded), counts_t/q sums 8,383,120 = 8×tokens, nonzero 256/256; gdiag 3920.4970; teacher prefix+H_t 734.5s, total proof build 2151.6s.
- Prototype path validated: exact split-byte compressed hidden streams (low byte raw + zstd high byte), chunk-major teacher H_t capture without full X_t storage, layer-major X_q compressed RAM MemStream, zero-leakage cal_long Engram compact caches, and real V2-Col256 quantization (`quantize_welq_batch`, bit_error=0.0) in 146–147s core per candidate.

All Markdown tables below are generated exclusively by `exp_opt120/scripts/make_tables120.py` from `exp_opt120/results/*.jsonl` with hard assertions: table cell round-trip parity, proof `bit_error_max == 0.0`, proof bytes equal v118 L25 stored bytes and <= Mia layer budget, zero leakage vs `welq/eval/MANIFEST.json`, protected MD5s and v118 snapshot unchanged. Full checkpoint Mia-12GB global ceilings are not applicable because no Step 1 checkpoint was built; the mandatory STOP rule forbids proceeding past the failed proof gate.

## Step 0.1 — Agentic Coding attribution, allocation, coverage

### Step 0.1 — Agentic Coding per-layer (L20–L29) and band routed-expert swap attribution (10,422 tokens; exp119 forensic batching 6k/4)

| model / swap | KL nats/tok | ΔKL vs v118 | share of v118-Mia gap % | Top-1 % | ΔTop-1 pp | ΔPPL % |
| --- | --- | --- | --- | --- | --- | --- |
| welq118_base | 0.226713 | +0.000000 | - | 89.992 | +0.000 | 6.465 |
| swap_L20 | 0.225236 | -0.001477 | 5.0 | 89.733 | -0.259 | 6.381 |
| swap_L21 | 0.228635 | +0.001922 | -6.6 | 89.772 | -0.221 | 6.571 |
| swap_L22 | 0.224079 | -0.002634 | 9.0 | 89.983 | -0.010 | 5.688 |
| swap_L23 | 0.227488 | +0.000775 | -2.6 | 90.002 | +0.010 | 6.230 |
| swap_L24 | 0.225780 | -0.000933 | 3.2 | 89.762 | -0.230 | 6.553 |
| swap_L25 | 0.221103 | -0.005610 | 19.1 | 89.887 | -0.106 | 6.624 |
| swap_L26 | 0.227516 | +0.000803 | -2.7 | 89.733 | -0.259 | 6.546 |
| swap_L27 | 0.224567 | -0.002146 | 7.3 | 89.800 | -0.192 | 6.238 |
| swap_L28 | 0.222643 | -0.004070 | 13.9 | 90.059 | +0.067 | 6.627 |
| swap_L29 | 0.221117 | -0.005596 | 19.1 | 90.117 | +0.125 | 6.185 |
| swap_L20_29_gu | 0.230490 | +0.003777 | - | 89.762 | -0.230 | 5.618 |
| swap_L20_29_dn | 0.228800 | +0.002087 | - | 89.666 | -0.326 | 6.471 |

### Step 0.1 — v118 L20–L29 expert allocation, Agentic top-routed 2.0-bpw share, and cal512 vs cal_long >=4096-hit coverage

| layer | type | v118 n2.0/2.5/3.0 | Agentic route-weighted 2.0bpw % | top-32 routed 2.0bpw % | cal512 >=4096 route hit % | cal_long >=4096 route hit % | cal_long >=4096 weight hit % | nonzero experts cal512/cal_long |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | GDN | 230/24/2 | 94.3 | 90.6 | 76.5 | 85.4 | 85.7 | 256/256 |
| 21 | GDN | 232/20/4 | 92.5 | 93.8 | 76.7 | 81.5 | 80.0 | 256/256 |
| 22 | GDN | 232/20/4 | 80.2 | 81.2 | 75.9 | 84.7 | 83.7 | 256/256 |
| 23 | QSA | 235/19/2 | 90.0 | 90.6 | 78.4 | 85.7 | 85.9 | 256/256 |
| 24 | GDN | 230/24/2 | 94.6 | 96.9 | 73.5 | 84.4 | 85.3 | 256/256 |
| 25 | GDN | 229/26/1 | 93.2 | 93.8 | 81.8 | 85.1 | 85.6 | 256/256 |
| 26 | GDN | 230/24/2 | 83.2 | 81.2 | 77.6 | 89.3 | 88.5 | 256/256 |
| 27 | QSA | 234/21/1 | 96.8 | 100.0 | 89.7 | 89.3 | 88.9 | 256/256 |
| 28 | GDN | 230/24/2 | 93.9 | 96.9 | 86.9 | 88.4 | 90.5 | 256/256 |
| 29 | GDN | 229/26/1 | 92.0 | 90.6 | 90.6 | 94.1 | 94.9 | 252/255 |
| pooled L20–29 | — | — | 91.1 | 91.6 | 80.7 | 86.8 | 86.9 | 2556/2559 |

## Step 0.2 — 1-layer proof at L*=25 (R1/R2), gate FAIL, diagnostics

### Step 0.2 — 1-layer real V2-Col256 cal_long requant proof at L*=25 (R1/R2)

| candidate | n_prior | n2.0/2.5/3.0 | expert/stored bytes | mean RMS % | max RMS % | H-norm ratio range | Hq/Ht rel (gu/dn) | quant wall s | core s | bit_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1_calLong_sameScore | 2048 | 229/26/1 | 209,717,248/246,449,560 | 27.11 | 29.30 | 0.9819–0.9989 | 0.11540/0.19322 | 148.8 | 146.6 | 0.0 |
| R2_calLong_tailPrior | 4096 | 229/26/1 | 209,717,248/246,449,560 | 27.05 | 29.20 | 0.9819–0.9989 | 0.11540/0.19322 | 148.5 | 146.3 | 0.0 |

### Step 0.2 — proof gate on Agentic Coding (10,422 tokens) and smoke (24 conv / 15,766 tokens; strict both-clauses gate)

| candidate | Agentic KL | Δ vs v118 (same eval batching) | Δ vs v118 (Step0.1 6k/4) | Agentic Top-1 % | Smoke KL | Δ vs v118 smoke | Smoke Top-1 % | Agentic pass | Smoke pass | gate pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | 0.221612 | -0.003919 | -0.005102 | 89.944 | 0.084601 | +0.000111 | 93.410 | true | false | false |
| R2 | 0.226596 | +0.001065 | -0.000117 | 89.800 | 0.084151 | -0.000339 | 93.283 | false | true | false |
| v118 control | 0.225530 | 0.000000 | -0.001183 | 89.800 | 0.084490 | 0.000000 | 93.410 | - | - | - |

### Step 0.2 STOP diagnostics — per-expert RMS and H-weighted output norm-ratio (all 512 matrix experts per candidate in proof_expert_rms120.jsonl)

| candidate | direction | RMS mean % | RMS p50 % | RMS p90 % | RMS max % | H-norm ratio min/mean/max | top-3 worst RMS experts | top-3 lowest norm-ratio experts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | gateup | 28.018 | 28.910 | 29.160 | 29.300 | 0.99069/0.99432/0.99890 | e81:29.30%,e41:29.27%,e50:29.27% | e199:0.9907,e61:0.9911,e218:0.9914 |
| R1 | down | 26.193 | 26.860 | 27.375 | 27.850 | 0.98190/0.98370/0.99755 | e91:27.85%,e249:27.77%,e37:27.75% | e228:0.9819,e184:0.9819,e12:0.9819 |
| R2 | gateup | 27.903 | 28.800 | 28.980 | 29.200 | 0.99047/0.99400/0.99888 | e253:29.20%,e67:29.11%,e4:29.07% | e199:0.9905,e61:0.9908,e218:0.9913 |
| R2 | down | 26.194 | 26.860 | 27.385 | 27.870 | 0.98190/0.98371/0.99755 | e179:27.87%,e91:27.85%,e249:27.77% | e228:0.9819,e184:0.9819,e12:0.9819 |

### Step 0.2 STOP — audit assertions (proof bit_error=0, byte budget, zero leakage, protected MD5/snapshot)

| audit / stop check | measured | ceiling / expected | status |
| --- | --- | --- | --- |
| protected v113 MD5 | 92dadb945c5f714ed405a3332179406d | 92dadb945c5f714ed405a3332179406d | PASS |
| protected v95 MD5 | d61571d4b6bd044944ffb57624b7d65d | d61571d4b6bd044944ffb57624b7d65d | PASS |
| protected v118 snapshot | 48 files unchanged | exp119 snapshot | PASS |
| cal_long zero leakage | manifest 8a43b3edbbad…; all 4 flags true | MANIFEST.json | PASS |
| proof R1/R2 bit_error | 0.0 / 0.0 | 0.0 | PASS |
| proof candidate L25 stored bytes | 246,449,560 (both R1/R2) | <= 246,515,992 layer budget; == v118 246,449,560 | PASS |
| full v120 rebuild / Step2 | NOT RUN | stopped per mandatory Step 0.2 gate | STOP (honest) |

## Reproduce

Environment: `source exp_opt/exp_opt1/configs/baseline.env`, `PYTHONPATH="$PWD/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt118/scripts:$PWD/exp_opt119/scripts:$PWD/exp_opt120/scripts"`, `WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Scripts: `step0_swaps120.py`, `analyze_step0_120.py`, `build_ngram120.py`, `step0_2_proof120.py`, `proof_ckpt120.py` + `eval_variant120.py`, `cal_long_counts120.py` + `analyze_coverage120.py`, `stop_checks120.py`, `make_tables120.py`. v118 protected directory untouched.

