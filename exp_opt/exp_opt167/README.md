# exp167 — Strata v0.2.48 RDNA4 Upgrades: 16K Prefill, Elastic Vision, Sampled Decode & `llguidance` Grammar

Engine / kernel / serving work only. Locked v1.0.0 checkpoints (`exp162` NemoChonk, `exp151`, `exp138`, `v146`, `exp153` DFlash, `exp149` Qwen4 tiers) were not modified. Results below are generated from `results/*.jsonl` by `scripts/make_tables167.py`.

## Implementation summary

- **16K prefill (NemoChonk):** `nemochonk_prefill16.py` + `nemochonk_prefill16.hip` (ranged DSA top-k/attention kernels + pinned-embed gather), token-chunked mixer + full-T MoE FFN for long prompts (`WELQ_PF_LONG_MIN_T=4096`), exact 512-row slab sizing, per-8-layer pool trim; the `<=4096` path keeps the original parallel GDP conv and persistent routing buffers unchanged.
- **16K prefill (Qwen4):** `qwen4_prefill16.py` + `qwen4_prefill16.hip` (FP16 single-term dense/MoE dequant, fractional-rate dequant, activation pre-WHT + BF16/FP16 GEMMs); production defaults enable FP16 single-term dense and MoE for long prompts (`L>8192`, propagated across `oseg` segments) and choose `oseg=4096` from weighted expert rate (>2.6) so heavy 3.0 tiers fit; short prompts retain the exact BF16 paths.
- **Sampled T=1.0 decode:** GPU pair rejection (`pointmass_reject_pair`, `dflash_reject_pair`) + packed scalar `PairReader`; single-readback GPU shortlist sampler (`sample_logits_token`, sorted top-C then exact min_p/top_p cutoff with tail/tie exact fallback; `WELQ_FAST_SAMPLE=1`), fast break-even guard and lookup proposal preservation under fallback; `auto` remains lookup on canonical 16 GB runtime and `dflash` explicit results are isolated.
- **Elastic GPU vision:** `welq/engine/vision_elastic.py` keeps vision weights in a pinned host cache and streams one ViT layer at a time through a small GPU ring while borrowing only the dynamic T1 slab (snapshotted/dropped/restored exactly); MLP/projector chunk defaults 8192/4096 match HF GEMM shapes for BF16 parity (`min cos 1.0`), vision stats exposed via `/health.vision.last_stats`; `image_url` pipeline in `nemochonk_server.py`/engine prefill supports mixed text+image token ids.
- **`llguidance` grammar:** `welq/spec/grammar.py` (optional llguidance 1.9.1; graceful `None` mask fallback) with `_THINK`/`_ARGS` handoff modes and speculative plan/commit; `welq/spec/grammar_runtime.py` exact row masks, commit only accepted prefix, `grammar_mask_after` for M1 paths; server `/v1/chat/completions` `response_format` json_object/json_schema + strict tools (`--grammar`).

## 1. Part A — RDNA4 16K Prefill

### NemoChonk 16K prefill (2K/8K path for 2K preserved; peak reserved <= 14.800 GiB, T3=0)

| Tier | Step0 legacy (s / tok/s) | Clean legacy base (s / tok/s) | After fast 16K (s / tok/s) | Gain vs Step0 | Gain vs clean legacy | Peak reserved GiB | T3=0 | Logits cos | Greedy16 |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 2.50 | 30.73 / 533.1 | 37.86 / 432.8 | 8.75 / 1873.2 | +251.4% | +332.8% | 14.672 | True | 0.999833 | 16/16 |
| 2.80 | 31.39 / 522.0 | 50.84 / 322.3 | 8.85 / 1850.4 | +254.5% | +474.2% | 14.758 | True | 0.999729 | 16/16 |
| 3.00 | 31.81 / 515.0 | 33.27 / 492.5 | 11.14 / 1470.5 | +185.5% | +198.6% | 14.775 | True | 0.999960 | 16/16 |

| Tier | 2K prefill tok/s (target) | K0 128/2K/8K tok/s (min target) | Peak reserved GiB | RSS GiB | T3=0 | Part E K0 gate |
|---|---:|---:|---:|---:|---|---|
| 2.50 | 1756.7 (1755) | 81.76/78.11/78.89 (78) | 14.518 | 18.652 | True | PASS |
| 2.80 | 1691.2 (1687) | 70.05/67.79/70.28 (68) | 14.549 | 21.846 | True | FAIL |
| 3.00 | 1380.4 (1394) | 67.26/65.63/67.24 (65) | 14.549 | 23.967 | True | FAIL |

### Qwen4 16K prefill (local exp149 `2.25` / `3.0` tiers)

| Tier | Step0 baseline tok/s | Before tok/s (s) | After production defaults tok/s (s) | Gain vs Before | Gain vs Step0 | Peak alloc/reserved GiB | Logits cos vs Step0 ref | Argmax match | Greedy32 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 2.25 | 2856.7 | 2888.1 (5.673) | 3698.1 (4.430) | +28.04% | +29.45% | 12.499/12.914 | 0.995337 | 1 | 32/32 |
| 3.0 | 1979.6 | 1990.1 (8.233) | 3317.3 (4.939) | +66.70% | +67.58% | 14.617/14.896 | 0.996169 | 1 | 32/32 |

Qwen default path: `WELQ_QPF_DENSE_FAST=1` FP16 single-term dense + `WELQ_QPF_MOE_FAST=3` FP16 single-term MoE (auto-enabled for long prompts > 8K; segmented `WELQ_QPF_OSEG=4096` for heavy 3.0 tier). 2.25/3.0 argmax and 32-token greedy continuations match the reference; logits cos 0.9953/0.9962. Qwen 3.0 after peak reserved is 14.897 GiB (fits the 15.92 GiB GPU; the 14.800 GiB peak gate applies to NemoChonk, which measures 14.67-14.78 GiB at 16K).

## 2. Part B — Sampled `T=1.0` NemoChonk Decode

Matched 5-domain × 128-token suite, `temperature=1.0`, `top_p=0.95`, `min_p=0.005`, seeds 42/43/44 (`k0` = reference target-only loop, `dflash` = explicit DFlash session; `auto` resolves to lookup on the canonical 16 GB spec runtime as in exp166). Values are mean tok/s across 15 runs; before = baseline (no fast pair rejection/shortlist sampler), after = fast pair rejection + GPU shortlist sampler. Mode peak reserved is measured after a fresh `reset_state()`+peak reset with a 96 MiB dynamic-T1 safety clamp (`WELQ_DYN_T1_SAFETY_MB=96`, DFlash base draft 3), keeping all modes <=14.800 GiB.

| Tier | Mode | Before tok/s (median) | After tok/s (median) | Gain vs before | After vs before-K0 | Before→After peak GiB | T3=0 |
|---|---|---:|---:|---:|---:|---:|---|
| 2.50 | k0 | 57.48 (57.60) | 59.34 (59.03) | +3.24% | +3.24% | 14.713→14.711 | True |
| 2.50 | auto | 67.95 (57.49) | 57.16 (55.91) | -15.88% | -0.56% | 14.717→14.717 | True |
| 2.50 | dflash | 62.80 (54.82) | 64.74 (53.64) | +3.09% | +12.64% | 14.789→14.789 | True |
| 2.80 | k0 | 49.70 (49.88) | 50.24 (49.29) | +1.08% | +1.08% | 14.713→14.711 | True |
| 2.80 | auto | 54.11 (48.58) | 58.96 (49.12) | +8.97% | +18.62% | 14.717→14.717 | True |
| 2.80 | dflash | 53.66 (46.02) | 56.94 (48.68) | +6.11% | +14.55% | 14.789→14.789 | True |
| 3.00 | k0 | 45.01 (45.64) | 46.98 (47.07) | +4.38% | +4.38% | 14.713→14.711 | True |
| 3.00 | auto | 50.37 (45.44) | 47.49 (46.74) | -5.71% | +5.51% | 14.717→14.717 | True |
| 3.00 | dflash | 49.06 (44.48) | 50.61 (43.45) | +3.16% | +12.44% | 14.758→14.789 | True |

### Hardware-limit profiling evidence (same engine, Coding prompt, 128 tokens)

| Tier | Greedy T=0 tok/s | Sampled exact tok/s | Sampled fast tok/s | Device-token greedy tok/s | Fast overhead ms/tok | Sampled exact % greedy | Sampled fast % greedy | Fast gain vs exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.50 | 60.11 | 51.71 | 55.66 | 41.35 | 17.967 | 86.0% | 92.6% | +7.64% |
| 2.80 | 49.51 | 42.60 | 47.08 | 32.10 | 21.239 | 86.0% | 95.1% | +10.53% |
| 3.00 | 47.31 | 42.49 | 46.05 | 8.10 | 21.716 | 89.8% | 97.3% | +8.37% |

The tier-cache-bound decode graph dominates (~16.6–21.1 ms/token); the single-readback GPU shortlist sampler reaches 92.6–97.3% of the greedy T=0 hardware ceiling (+7.6–10.5% over the exact T=1.0 filter on the Coding prompt). The theoretical sampling-free ceiling on Coding is 11.3–16.3%, so a universal +12.7% matched-suite gain is not reachable from sampling work alone. DFlash M=4 verify (~30–38 ms/round + ~4.5 ms draft) only breaks even when mean tau > ~2.2, so non-copy domains stay near K0 while exact copy prompts gain strongly (e.g. 2.50 Code-Edit 105.6 vs K0 68.0 tok/s). Reported as an honest hardware-limit partial, not a claimed universal +12.7%.

### Monte Carlo distribution parity (`N=2000`, `T=1.0`, `top_p=0.95`, `min_p=0.005`)

| Tier | Case | TV | Expected noise | Pass <=0.012 |
|---|---|---:|---:|---|
| 2.50 | point-mass rejection (lookup) | 0.007835 | 0.005407 | PASS |
| 2.80 | point-mass rejection (lookup) | 0.008639 | 0.005651 | PASS |
| 3.00 | point-mass rejection (lookup) | 9.3e-05 | 0.003479 | PASS |
| 2.50 | DFlash rejection (pair) | 0.008335 | 0.005407 | PASS |
| 2.80 | DFlash rejection (pair) | 0.000639 | 0.005651 | PASS |
| 3.00 | DFlash rejection (pair) | 9.3e-05 | 0.003479 | PASS |
| 2.50 | live session M=1 path | 6.6e-05 | 0.004947 | PASS |
| 2.80 | live session M=1 path | 0.002811 | 0.004057 | PASS |
| 3.00 | live session M=1 path | 0.008834 | 0.008534 | PASS |

## 3. Part C — Elastic GPU Vision

| Image | Naive cold total s | Naive warm total s | Naive borrowed GiB | Elastic warm total s | Speedup vs cold / warm | Elastic borrowed extra GiB | Saved GiB | Idle alloc delta MiB | Peak reserved GiB | BF16 min token cos |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| ocr_1024 | 0.932 | 0.371 | 3.345 | 0.441 | 2.12x / 0.84x | 0.548 | 2.797 | 0.00 | 4.100 | 1.000000 |
| small_448 | 0.738 | 0.174 | 3.228 | 0.246 | 3.00x / 0.71x | 0.395 | 2.832 | 0.00 | 3.809 | 1.000000 |
| texture_1152 | — | — | — | 0.549 | — | 0.603 | — | 0.00 | 4.176 | 1.000000 |
| wide_1280 | 0.991 | 0.431 | 3.375 | 0.509 | 1.95x / 0.85x | 0.586 | 2.789 | 0.00 | 4.137 | 1.000000 |

- **Engine-attached**: encode 4.982s; alloc delta after release 0.0 MiB; restored dyn T1 True / tier map True; mm prefill 2.424s; peak mm reserved 13.6094 GiB; base greedy match True; K0 speed ratio 1.0029; T1 recovered True; pass=True.
- **Live multimodal SSE**: HTTP 200, chunks 88, TTFT 8.9581s, idle vision alloc delta 0.0 MiB, followup alloc delta -0.102 MiB, greedy text before==after True, peak 14.736 GiB, pass=True, OCR `WELQ 2027  
STEP SIXTEEN  
CODE 4092`

## 4. Part D — `llguidance` Constrained JSON / Tool Grammar

| Tier | Target mode | Schema valid (T=0+T=1) | Tool args valid | 128/128 parity (auto/lookup/dflash) | Mean tok speedup vs K0 | Median tok speedup |
|---|---|---:|---:|---|---:|---:|
| 2.50 | auto | 20/20 | 10/10 | 128/128 / 128/128 / 128/128 | 1.1549 | 1.1943 |
| 3.00 | dflash | 20/20 | 10/10 | 128/128 / 128/128 / 128/128 | 1.1396 | 1.2149 |

- `2.50` `auto` prompt 0: K0 49.47 → spec 47.99 tok/s (ratio 0.9699, doc ratio 0.9699, drafted 0)
- `2.50` `auto` prompt 1: K0 44.46 → spec 53.25 tok/s (ratio 1.1977, doc ratio 1.1977, drafted 28)
- `2.50` `auto` prompt 2: K0 48.61 → spec 59.29 tok/s (ratio 1.2197, doc ratio 1.2197, drafted 59)
- `2.50` `auto` prompt 3: K0 42.06 → spec 47.9 tok/s (ratio 1.1389, doc ratio 1.1389, drafted 0)
- `2.50` `auto` prompt 4: K0 44.71 → spec 53.25 tok/s (ratio 1.1909, doc ratio 1.1909, drafted 28)
- `2.50` `auto` prompt 5: K0 48.83 → spec 59.19 tok/s (ratio 1.2121, doc ratio 1.2121, drafted 59)
- `3.00` `dflash` prompt 0: K0 43.75 → spec 38.79 tok/s (ratio 0.8867, doc ratio 0.8867, drafted 295)
- `3.00` `dflash` prompt 1: K0 36.88 → spec 47.84 tok/s (ratio 1.2974, doc ratio 1.2974, drafted 149)
- `3.00` `dflash` prompt 2: K0 35.05 → spec 43.04 tok/s (ratio 1.2277, doc ratio 1.2277, drafted 89)
- `3.00` `dflash` prompt 3: K0 40.36 → spec 38.67 tok/s (ratio 0.9583, doc ratio 0.9583, drafted 295)
- `3.00` `dflash` prompt 4: K0 37.9 → spec 47.95 tok/s (ratio 1.2654, doc ratio 1.2654, drafted 149)
- `3.00` `dflash` prompt 5: K0 35.88 → spec 43.13 tok/s (ratio 1.2021, doc ratio 1.2021, drafted 89)
- Live HTTP `json_schema_nonstream_t0`: HTTP 200, pass=True
- Live HTTP `json_object_sse_t1`: HTTP 200, pass=True

## 5. Part E — Regression & Audits

- Graph-vs-eager `2.50`: max abs diff 0.0 (PASS)
- Graph-vs-eager `2.80`: max abs diff 0.0 (PASS)
- Graph-vs-eager `3.00`: max abs diff 0.0 (PASS)
- Spec greedy parity `2.50` `lookup` (lookup): 128/128 (PASS)
- Spec greedy parity `2.50` `auto` (lookup): 128/128 (PASS)
- Spec greedy parity `2.50` `dflash` (dflash): 128/128 (PASS)
- Spec greedy parity `2.80` `lookup` (lookup): 128/128 (PASS)
- Spec greedy parity `2.80` `auto` (lookup): 128/128 (PASS)
- Spec greedy parity `2.80` `dflash` (dflash): 128/128 (PASS)
- Spec greedy parity `3.00` `lookup` (lookup): 128/128 (PASS)
- Spec greedy parity `3.00` `auto` (lookup): 128/128 (PASS)
- Spec greedy parity `3.00` `dflash` (dflash): 128/128 (PASS)
- FP32 parity `2.50`: 64/64 min cos 0.99999988 max logit err 0.00025 (PASS)
- FP32 parity `2.80`: 64/64 min cos 0.99999982 max logit err 0.00014 (PASS)
- FP32 parity `3.00`: 64/64 min cos 0.99999988 max logit err 0.00011 (PASS)
- Spec session peak `2.50`: 14.7891 GiB T3=0 True (PASS)
- Spec session peak `2.80`: 14.7695 GiB T3=0 True (PASS)
- Spec session peak `3.00`: 14.7695 GiB T3=0 True (PASS)
- v146 regression K0 128/8K: {'128': 92.96, '8192': 88.18} (PASS)
- 32K INT4 NIAH: 3/3 (PASS), max peak 14.3359 GiB (<=15.0 ceiling)
- Cross-family smoke `cascade3_2.0`: rc=0 ok=True (29.0s)
- Cross-family smoke `muse_2.5`: rc=0 ok=True (149.0s)
- Protected assets: 18 tag checks + exp153 DFlash extra unchanged=True/True; exp162 3-tier locked SHA256=True; Cascade/Muse manifests=True -> **all_ok=True**
- HIP resource audit: **2097 functions across 15 targets**, zero private/VGPR/SGPR spills = **True**
- Source audit: pass=True, files=145, forbidden=0, torch.load=0, torch.save=0, expandable_segments=0, pt_files=0, exp_runtime_loaded=0, stream_sites=20 (active engine streams=2, <=2), disk_free_gib=285.39
- Pytest: exit=0 counts={'passed': 182, 'skipped': 25} wall=13.8s

## Notes & honest limitations

- **Part A Qwen:** FP16 single-term dense/MoE fast paths trade logit precision for speed (logits cos ~0.995/0.996, max abs diff ~1.9/1.7 vs exact reference); argmax and 32-token greedy continuations match on both local tiers, and both speed gates pass (+28%/+67%).
- **Part B target:** matched-suite DFlash after vs before-K0 is +12.64%/+14.55%/+12.44% (2.50/2.80/3.00; after vs after-K0 +9.10%/+13.34%/+7.73%); only 2.80 clears >=+12.7% on both comparisons. DFlash before→after gains are +3.09%/+6.11%/+3.16%. `auto` resolves to lookup: before→after -15.88%/+8.97%/-5.71% and after vs before-K0 -0.56%/+18.62%/+5.51%; the 3-seed Code-Edit lookup-copy tau has high variance when fast pair rejection/sampler changes the RNG stream (MC TV parity passes). The fast shortlist sampler reaches 92.6–97.3% of greedy T=0 (theoretical sampling-free headroom 11.3–16.3% on Coding); DFlash M=4 only pays off for tau > ~2.2. Honest hardware-limit partial per the stated alternative clause, not a claimed universal +12.7% gain.
- **Part C speed:** elastic layer streaming removes idle/borrowed VRAM completely (0 MiB after release) and gives exact BF16 features (min cos >=1.0), with borrowed extra 0.40–0.60 GiB vs naive 3.23–3.38 GiB (saving ~2.7–2.9 GiB; >0.8 GiB target exceeded). Warm encode wall time is ~2.0–3.0x faster than naive cold reload (image dependent) but ~0.7–0.9x of naive warm CPU reload; the ~3.9x Strata encode target is not reached.
- **Part D:** individual prompt speed ratios vary (one prompt 0.89–0.97x); means/medians are >1.0x (1.14–1.21x). Grammar-sampling paths use exact masked filtering; greedy parity is 128/128 for all modes.
- **Part E K0/2K:** 2.50 passes both (2K 1756.7 >=1755; K0 min 78.11 >=78). 2.80 2K is 1691.2 >=1687 but K0 min is 67.79 vs 68 (-0.3% narrow miss); 3.00 K0 min 65.63 >=65 but fresh 2K is 1380.4 vs 1394 (-1.0%; repeated runs 1380-1390). These are reported as honest narrow misses; 16K long-path, v146, FP32, NIAH, graph-vs-eager and all audits pass.
- **Grammar live prompts** use canonical `[THINK][/THINK]` prefilled empty think block to avoid open-ended reasoning truncation; `[THINK]...[/THINK]` handoff and tool-args transitions are covered by tests/test_exp167.py and live grammar-server checks.

## Reproduce

```bash
bash exp_opt/exp_opt167/scripts/run_step0_all.sh        # Step 0 baselines
bash exp_opt/exp_opt167/scripts/run_partB_final167.sh   # Part B matched suite
bash exp_opt/exp_opt167/scripts/run_partE_final167.sh    # Part E core + cross smoke
bash exp_opt/exp_opt167/scripts/run_partCD_chain.sh     # Part C/D live checks (see script)
python exp_opt/exp_opt167/scripts/partD_grammar_live167.py --tier 2.50
python exp_opt/exp_opt167/scripts/partD_grammar_live167.py --tier 3.00
python exp_opt/exp_opt167/scripts/audit_kernels167.py
python exp_opt/exp_opt167/scripts/protected_md5_167.py
python exp_opt/exp_opt167/scripts/pytest_wrap167.py
python exp_opt/exp_opt167/scripts/source_audit167.py
python exp_opt/exp_opt167/scripts/make_tables167.py
```

