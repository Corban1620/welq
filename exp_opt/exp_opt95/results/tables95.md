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

