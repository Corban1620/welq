# exp95 — welq_sphere_v95 locked-demonstration checkpoint (D_best release)

Gate override approved by user (exp94 literal WT2<=11.75 clause waived for D_best
after Step 0 verification). ALL tables generated programmatically from
exp95/results/*.jsonl ONLY (scripts/make_tables95.py).

## WELQ-Sphere v95 — Final Spec Card (Phase 1)

- **Format:** Sphere8 K32, 2x uint64 per 64 weights, shared 1,400 B E8 leader table
  (coder32 leaders: 5,840 B stored) + C8 DP table (C4/cum8 as 128-bit Python ints,
  ~1.3 KB), blk4096-in + blk128-out seed-42 WHT, fp16 (su_eff, sv), 0 per-block
  scales, 0 trellis state, Dc off. Exact payload **2.00630 bpw**
  (1,741,910,032 B; file 1,742,135,475 B) vs Stock EXL3 2.0063 bpw.
- **Recipe:** v92 TriMix base + exp93 P3 early-attn (72 mats) + D_best surgical
  layer (v L6-11 Hq@0.75, up L6-23 Hq@0.75; 24 mats, 6 overlapping v replaced).
  Zero Lambada in calibration/tuning (TriMix only).
- **Integrity:** 252/252 re-pack equality, shape match, RMS dev <1e-4,
  RMS mean ~31% / max 33.42%, 0/252 >35%. Reload+unpack+verify 553s.
- **Quantization timing (measured, exp92/94 components):** capture 817s (WMMA,
  3 streams) + iter0 451s + BCD 457s + GPU encode ~86s + fast pack ~113s
  (projected ~1924s full-252 from-scratch; v95 itself reused packed matrices).

## Results (exact D_best reproduction from disk, tol <=0.005 PPL / <=0.0005 KLD: PASS, bit-exact)

Tables:

### Step0 D_best recipe (from exp94 patch94_quant + patch94 rows)

- `v_proj L6–11` (6): A1_p075 — Hq grams from P3_base activations over TriMix windows (128 C4-train + 64 FineWeb-Edu + 64 WT2-train, 256×1024 tokens, zero Lambada), p=0.75, blk4096/128, step2-rlim.
- `up_proj L6–23` (18): D_best — Hq_up grams from P3_base activations over same TriMix windows, p=0.75, blk4096/128, step2-rlim.
- Layered on exp93 P3 (72 early-attn: q/k/o/v L0–11 @1.0/0.85 + v L12–35 @0.75, TriMix grams). Total vs v92: 90 matrices.
- Zero Lambada leakage: Lambada used only for eval (grams/windows); calibration/tuning grams are TriMix-only. Uniform Sphere8 K32, Dc off, bit_error 0.0 (patch94_quant), max RMS 32.0% (v) / 30.9% (up) ≤35%.

### Step1 packed checkpoint + assembly (fresh reload from welq_sphere_v95.pt)

- payload 1,741,910,032 B (matrix 1,741,897,728 + meta 12,304); file 1,742,135,475 B; **2.00630 bpw** (file 2.00656); 252/252 Sphere8 K32.
- re-pack equality 252/252; shape_ok 252/252; max RMS dev 4.99e-05 (<1e-4); RMS mean 31.16%, max 33.42%, >35%: 0/252.
- reload+unpack+verify+write wall: 553.0s (fast unpackers; cf exp89 CPU unpack assembly ~3700s).

### Step2 3-benchmark PPL/KLD (model_v95 from disk; exact D_best reproduction)

| bench | Teacher | welq_v95 | welq_v89 | welq_v92 | Stock EXL3 |
|---|---|---|---|---|---|
| WT2 | 10.213/0.0000 | 11.803/0.2987 | 11.448/0.2662 | 12.140/0.3121 | 12.100/0.3117 |
| C4 | 15.400/0.0000 | 17.248/0.2044 | 18.099/0.2518 | 17.362/0.2072 | 18.034/0.2254 |
| OOD3 | 27.457/0.0000 | 30.865/0.2448 | 31.593/0.2823 | 30.803/0.2485 | 31.361/0.2382 |
| 3-dom mean | welq_v95 | 19.972 / 0.2493 |
| 3-dom mean | welq_v89 | 20.380 / 0.2668 |
| 3-dom mean | welq_v92 | 20.102 / 0.2560 |
| 3-dom mean | stock_exl3 | 20.498 / 0.2584 |

### Step3 downstream zero-shot accuracy (N=500/task, greedy/length-normalized)

| task | Teacher | welq_v95 | Stock EXL3 | Δ v95−EXL3 (pp ±95% CI) | McNemar p |
|---|---:|---:|---:|---:|---:|
| arc | 56.0 | 48.8 | 50.4 | -1.6 ±3.8 | 0.4705 |
| hellaswag | 61.6 | 56.8 | 58.0 | -1.2 ±2.8 | 0.4799 |
| lambada_greedy | 65.6 | 61.4 | 68.4 | -7.0 ±3.5 | 0.0001266 |
| winogrande | 61.8 | 58.4 | 58.4 | +0.0 ±3.5 | 1 |
Lambada mean target-word LL/token: teacher -1.1359, v95 -1.3257, EXL3 -1.1064.


## Verdict
- Perplexity/KLD: v95 beats EXL3 on 5/6 (WT2 both, C4 both, Lambada PPL);
  Lambada KLD 0.2448 still trails EXL3 0.2382 (6/6 not achieved).
- Downstream zero-shot: v95 trails EXL3 on Lambada greedy (-7.0pp, p=1.3e-4,
  significant), HellaSwag (-1.2pp, ns), ARC (-1.6pp, ns); ties Winogrande.
  Perplexity improvements do not translate into downstream accuracy wins here.
- v95 remains the balanced-domain Phase 1 checkpoint; v89 remains WT2 champion.

Artifacts: scripts/{pack95,bench95,zeroshot95,make_tables95}.py;
results/{assembly95,bench95,bench95_refs,zeroshot95,zeroshot95_stats}.jsonl +
bpw95.json + tables95.md; work/welq_sphere_v95.pt, work/model_v95/.
