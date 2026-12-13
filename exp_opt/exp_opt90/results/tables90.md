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

