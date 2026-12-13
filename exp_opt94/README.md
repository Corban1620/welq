# exp94 \u2014 EXL3 bpw audit + L6-11 v/up Lambada autopsy + surgical fixes: gate FAILS literally, no v94

ALL tables generated programmatically from exp_opt94/results/*.jsonl ONLY.
No welq_sphere_v94.pt built: under the literal gate conditions no candidate
satisfies all of them simultaneously (see Gate verdict). Two near-misses are
documented for a possible user re-read (exp82 precedent): D_best (best Lambada
KLD improvement, misses WT2 PPL bound by 0.053) and P3_base fallback lock-in
under the eligibility-scoped reading.

## Headlines
- EXL3 bpw is strictly uniform per family (q/o 2.0078, k/v 2.0195, gate/up/down
  2.0052; overall 2.0063) \u2014 no hidden allocation to v/up/L6-11.
- L6-11 v forensic: dLAM -0.31..-0.58 dB/layer but propagated-error ratios
  0.989-1.028 (~1.00) \u2014 P3 error magnitude matches EXL3 on real activations;
  the KLD gap is directional/alignment, not energy. up damage: L6-23 bands
  (-0.0043/-0.0044 KLD each), L0-5 -0.0013, L24-35 +0.0021.
- Fix A2 (spec formula) catastrophic (WT2 31.8): uncentered ridge shrinks
  W_comp toward 0 on eff_rank~4 grams. Centered Tikhonov diagnostic also
  shows no headroom (propErr ratio >1 all alpha) \u2014 W already near-optimal
  since X_q ~ X_t. Fix A1/B/C/D all reach 5/6 vs EXL3 but none clears every
  bound: D_best (LAM KLD 0.2448, best improvement) misses WT2 PPL<=11.75
  (11.803); A1_p075 misses LAM PPL<=30.95 (30.972).
- Timing audit (exp92 pack/verify 1039s): dominated by CPU unpack8_79
  verification inside the quantize loop (~17.7s/down) + CPU encode (7.7s/down);
  GPU encode (0.62s) + fastpack unpack (1.6s) remove ~85% (fastcore/).

Tables:

### Step0 Stock EXL3 per-matrix bpw audit (trellis+mul1+suh+svh bytes x8 / params)

| family | min | mean | max |
|---|---:|---:|---:|
| q | 2.0078 | 2.0078 | 2.0078 |
| k | 2.0195 | 2.0195 | 2.0195 |
| v | 2.0195 | 2.0195 | 2.0195 |
| o | 2.0078 | 2.0078 | 2.0078 |
| gate | 2.0052 | 2.0052 | 2.0052 |
| up | 2.0052 | 2.0052 | 2.0052 |
| down | 2.0052 | 2.0052 | 2.0052 |
| band L0-5 (all kinds) | — | 2.0100 | — |
| band L6-11 (all kinds) | — | 2.0100 | — |
| band L12-23 (all kinds) | — | 2.0100 | — |
| band L24-35 (all kinds) | — | 2.0100 | — |
L6-11 v bpw per layer: [2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195, 2.0195]. Overall EXL3 bpw: 2.0063.

### Step0 L6-11 v_proj forensic (P3_base vs EXL3 on Lambada gram)

| L | D_LAM | D_LAM_bulk | worst-head D | RMS P3/EXL3 % | prop ratio (own / sameXq) |
|---:|---:|---:|---:|---:|---:|
| 6 | -0.307 | -0.261 | -0.531 | 32.1/30.3 | 1.0277 / 1.0025 |
| 7 | -0.545 | -0.525 | -0.679 | 32.0/29.7 | 0.9980 / 1.0045 |
| 8 | -0.474 | -0.449 | -0.569 | 31.5/29.2 | 0.9957 / 1.0047 |
| 9 | -0.546 | -0.543 | -0.680 | 31.4/29.2 | 1.0002 / 1.0009 |
| 10 | -0.568 | -0.539 | -0.735 | 31.1/28.8 | 0.9894 / 1.0021 |
| 11 | -0.577 | -0.513 | -0.717 | 31.4/29.4 | 0.9911 / 1.0004 |

### Step0 up_proj 4-band Lambada swaps (from P3_base 30.886/0.2505)

| band | LAM PPL | LAM KLD | dKLD vs P3 |
|---|---:|---:|---:|
| L0_5 | 30.875 | 0.2492 | -0.0013 |
| L6_11 | 30.912 | 0.2462 | -0.0043 |
| L12_23 | 30.956 | 0.2461 | -0.0045 |
| L24_35 | 30.974 | 0.2526 | +0.0021 |

### Step1 patches vs P3_base (11.669/0.2976 · 17.265/0.2081 · 30.886/0.2505) and EXL3 tally

| patch | WT2 PPL/KLD | C4 PPL/KLD | LAM PPL/KLD | wins/6 vs EXL3 | dLAM_KLD vs P3 |
|---|---|---|---|---:|---:|
| P3_base | 11.669/0.2976 | 17.265/0.2081 | 30.886/0.2505 | 5/6 | +0.0000 |
| A1_p075 | 11.715/0.2987 | 17.291/0.2061 | 30.972/0.2501 | 5/6 | -0.0004 |
| A1_p100 | 11.700/0.2992 | 17.303/0.2108 | 30.925/0.2530 | 5/6 | +0.0025 |
| B1_p075 | 11.731/0.3000 | 17.367/0.2109 | 31.197/0.2560 | 5/6 | +0.0054 |
| B1_p100 | 11.711/0.2991 | 17.243/0.2085 | 31.004/0.2534 | 5/6 | +0.0029 |
| B2_eps005 | 11.841/0.3031 | 17.313/0.2101 | 31.094/0.2530 | 5/6 | +0.0025 |
| B2_eps020 | 11.793/0.3021 | 17.326/0.2106 | 31.174/0.2585 | 5/6 | +0.0080 |
| B3_iter0 | 11.693/0.3004 | 17.272/0.2102 | 30.901/0.2513 | 5/6 | +0.0008 |
| A2_a002_p075 | 31.788/1.5904 | 46.296/1.4369 | 85.133/1.4984 | 0/6 | +1.2478 |
| A2_a002_p100 | 32.967/1.6273 | 47.017/1.4436 | 88.139/1.5246 | 0/6 | +1.2741 |
| A2_a010_p075 | 17.293/0.8552 | 27.591/0.8438 | 60.027/1.1049 | 0/6 | +0.8544 |
| A2_a010_p100 | 16.902/0.8276 | 27.015/0.8153 | 57.367/1.0475 | 0/6 | +0.7970 |
| C_quad | 11.705/0.2998 | 17.212/0.2051 | 30.942/0.2526 | 5/6 | +0.0021 |
| D_best | 11.803/0.2987 | 17.248/0.2044 | 30.865/0.2448 | 5/6 | -0.0057 |

### Gate verdict (literal spec conditions)

- eligible (all absolute bounds + averages + >=5/6): ['C_quad', 'P3_base']
- R1 strict-literal locks: [] (any-fix-improved Lambada KLD blocks P3 fallback; A1_p075 fails LAM PPL bound 30.972>30.95; D_best fails WT2 PPL bound 11.803>11.75)
- R2 eligibility-scoped locks: ['P3_base (fallback, eligibility-scoped)']
- BUILD_DECISION: none (R1 literal: no candidate satisfies all conditions simultaneously)


## Gate detail (literal conditions)
- Eligible on absolute bounds + averages + >=5/6: C_quad, P3_base.
- Lambada KLD improved vs P3_base by: A1_p075 (-0.0004), D_best (-0.0057).
  A1_p075 fails LAM PPL<=30.95 (30.972); D_best fails WT2 PPL<=11.75 (11.803).
- R1 (strict literal): no lock -> no checkpoint (this run).
- R2 (eligibility-scoped): P3_base locks as verified 5/6 champion
  (19.940/0.2521 3-dom averages beat v92 20.102/0.2559 and EXL3 20.497/0.2584).
  Path to build under R2: pack v92 ckpt + exp93 P3 packed caches (fastcore
  assemble) \\u2014 ~20 min; awaiting user gate re-read decision.

Artifacts: scripts/{step0_94,quant_core94,fixes94,eval94,fixes94_cd,gate94,
make_tables94}.py; results/{exl3_bpw94,forensic94,upswaps94,patch94,
patch94_quant,step1_gate94}.jsonl + tables94.md.
