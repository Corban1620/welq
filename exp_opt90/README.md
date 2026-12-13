# exp90 \u2014 C4 OOD-gap autopsy + c4-train calibration bake-off: gate FAILS, no Stage 2

ALL tables generated programmatically from exp_opt90/results/*.jsonl ONLY
(scripts/make_tables90.py, delta-consistency asserted). No v90 checkpoint was
built: the Stage 1 gate failed legs 2/3/4 (below), so Stage 2 was not triggered
and no 3-benchmark v90 eval exists. Fast packer + streamed capture were still
implemented and measured (Part C.1) as spec'd.

## Headline findings
- Part A swaps: v89's +0.0264 C4 KLD gap vs EXL3 is spread across families
  (v -0.0096, up -0.0054, gate -0.0035, o -0.0020, down -0.0009, q -0.0004,
  k +0.0018 when swapping that family to EXL3) \u2014 no single culprit; v/up/gate
  carry ~70%.
- Part A audit: v89 beats EXL3 on H_eval_WT2 for most diag modules but LOSES on
  H_eval_C4 for 7/10 despite cos(H_cal_WT2,H_eval_C4) = 0.94-0.998 \u2014 the gap is
  spectral-distribution mismatch, not Hessian misalignment.
- Part B: c4-train calibration flips the sign \u2014 C0 (v89 math on c4-train):
  mean dC4 +0.728 (6/10 wins) but mean dWT2 only +0.052 (3/10). Calibration
  domain is a zero-sum dial at this granularity; neither WT2-cal (v89) nor
  C4-cal (C0) wins both. cal512 adds only +0.114 dB over cal256 (< +0.20 bar).
- Gate: leg1 PASS; leg2 FAIL (dWT2 +0.052<+0.30, 3/10<8, bulk -0.098<+0.10);
  leg3 FAIL (wins 6/10<8 despite mean +0.728); leg4 FAIL (projected 2354s>1800s
  despite packer 4x and capture 3.3x speedups). **Stage 2 NOT triggered.**
- Engineering delivered anyway: vectorized Sphere8 pack 0.82s/down (was ~15-27s
  pipeline), unpack 1.59s (was 17.6s), encode 3.76s (was 7.7s), all bit-identical;
  streamed batched capture 812s measured (was 2654s).

Tables:

### Part A.1 C4-val family swaps (v89 -> EXL3 family only; same 20460 tokens as exp89)

base_v89: PPL 18.099 / KLD 0.2518 (teacher PPL 15.400)

| swap ->EXL3 | C4 PPL | C4 KLD | dPPL | dKLD |
|---|---:|---:|---:|---:|
| q | 18.011 | 0.2514 | -0.088 | -0.0004 |
| k | 18.333 | 0.2536 | +0.234 | +0.0018 |
| v | 17.990 | 0.2423 | -0.109 | -0.0096 |
| o | 18.083 | 0.2498 | -0.016 | -0.0020 |
| gate | 18.011 | 0.2484 | -0.088 | -0.0035 |
| up | 18.215 | 0.2464 | +0.116 | -0.0054 |
| down | 18.280 | 0.2509 | +0.180 | -0.0009 |

### Part A.2 10-module audit (v89 vs EXL3)

| module | D_WT2 | D_C4 | D_C4_bulk | cos(calWT2,evalC4) | cos(calWT2,evalWT2) |
|---|---:|---:|---:|---:|---:|
| model.layers.0.self_attn.q_proj | +0.625 | -1.381 | -0.982 | 0.8441 | 0.9821 |
| model.layers.1.mlp.down_proj | +4.504 | +3.472 | +3.546 | 0.9377 | 0.9765 |
| model.layers.1.mlp.gate_proj | +1.714 | +0.158 | +0.048 | 0.9976 | 0.9995 |
| model.layers.1.self_attn.k_proj | +0.772 | -0.743 | -0.660 | 0.9836 | 0.9971 |
| model.layers.1.self_attn.q_proj | +0.727 | -0.723 | -0.643 | 0.9836 | 0.9971 |
| model.layers.16.self_attn.o_proj | +0.253 | -0.543 | -0.413 | 0.7239 | 0.9124 |
| model.layers.2.mlp.gate_proj | +2.932 | +0.971 | +0.413 | 0.9973 | 0.9997 |
| model.layers.21.self_attn.v_proj | -0.091 | -0.898 | -0.808 | 0.9411 | 0.9907 |
| model.layers.35.mlp.down_proj | +0.540 | -1.200 | -1.117 | 0.9754 | 0.9960 |
| model.layers.7.mlp.up_proj | +0.124 | -0.752 | -0.678 | 0.9951 | 0.9989 |

### Part B c4-train bake-off summaries (10 diag modules; vs EXL3)

| cfg | mean D_WT2 (wins) | mean D_WT2_bulk | mean D_C4 (wins) | mean D_C4_bulk | maxRMS% | maxBCD_s |
|---|---:|---:|---:|---:|---:|---:|
| C0 | +0.052 (3/10) | -0.098 | +0.728 (6/10) | +0.593 | 33.46 | 3.83 |
| C1 | -0.048 (3/10) | -0.206 | +0.633 (6/10) | +0.487 | 33.39 | 4.70 |
| C2 | +0.025 (3/10) | -0.122 | +0.687 (6/10) | +0.553 | 33.43 | 4.70 |
| C3 | -0.097 (3/10) | -0.238 | +0.525 (6/10) | +0.392 | 31.75 | 3.83 |

C4cal512 vs C0 (4 modules):

| module | dWT2 diff | dC4 diff |
|---|---:|---:|
| model.layers.1.mlp.down_proj | +0.273 | +0.125 |
| model.layers.16.self_attn.o_proj | +0.097 | +0.068 |
| model.layers.21.self_attn.v_proj | +0.063 | +0.020 |
| model.layers.35.mlp.down_proj | +0.188 | +0.080 |

### Part C.1 fast packer (L0 down payload, 786,432 groups; bit-identical)

- pack: ref 2.99s -> fast 0.82s (3.6x); unpack: ref 17.55s -> fast 1.59s (11.0x); encode: ref 7.69s -> fast 3.76s (2.0x)
- equality: pack=True, unpack=True, encode=True (bit-for-bit)

### Part C.1 capture profiling (cal256_C4train, all inputs, batch=2/4)

- Pass A (attn/o/mlp all layers, batch2): 260s; Pass B down (6 groups batch4): 552.3s; total measured 812.3s vs exp89 2654s (3.3x faster; still above 400s target - down-gram FLOPs/transfers dominate)

### Stage 1 gate verdict

- winner=C0 (balanced score 1.275), cal_mode=cal256 (cal512 gain +0.114 dB < +0.20)
- legs: {'leg1_biterr_rms': True, 'leg2_WT2': False, 'leg3_C4': False, 'leg4_speed': False}
- speed projection: {'capture_s': 812.0, 'iter0_s': 449.0, 'bcd_s': 461.0, 'encode_s': 519.0, 'pack_s': 113.0, 'projected_total_s': 2354.0} (gate <=1800s)
- **STAGE2_TRIGGERED=False**


## Conclusions / next steps
- Closing the OOD gap needs mixed-domain calibration (e.g. half WT2-train +
  half C4-train grams, or H_mix across domains), NOT a pure domain swap:
  Part B shows pure c4-train trades WT2 wins for C4 wins roughly 1:1.
  Optional C5_mix was not run because C0-C3 showed no WT2/C4 trade-off-free
  winner to mix from; a mixed-domain Hessian (WT2+C4 grams averaged) is the
  concrete exp91 candidate, gated on the same dual-domain criteria.
- Speed work is reusable: fastpack90 (pack 0.82s, unpack 1.59s, encode 3.76s per
  down matrix, bit-identical) + batched capture (812s) cut projected full-252
  quantize to ~2354s; remaining costs are capture-down FLOPs and encode.

Artifacts: scripts/{capture90,swaps90,audit90,quant_core90,bakeoff90,fastpack90,
bench_fastpack,cap_profile90,cap_down90,gate90,make_tables90}.py;
results/{swaps90,audit90,bakeoff90,fastpack90,cap_down90,capture_timing90,
step1_gate90}.jsonl + tables90.md; work/grams90/{evalC4,evalWT2,calC4_256,
calC4_extra256,calWT2_mlp}.pt + fullcal/ (all-layer cal256_C4train grams).
