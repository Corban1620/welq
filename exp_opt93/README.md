# exp93 \u2014 v92 KLD residual forensics + surgical patches: NO patch clears Lambada KLD, no v93

ALL tables generated programmatically from exp_opt93/results/*.jsonl ONLY.
No welq_sphere_v93.pt built: no patch satisfies the Part B selection rule
(must beat v92 on BOTH WT2 KLD and Lambada KLD) -> Part C not triggered.

## Headlines
- Part A: Lambada gap (v92 30.803/0.2485 vs EXL3 31.361/0.2382) is dominated by
  v (swap_v dKLD -0.0144) then up (-0.0084); L0-5 v swap does ~nothing on
  Lambada (-0.0004) while L0-11 captures -0.0094 \u2014 the damage sits in L6-11 v,
  not L0-5. Early-attn (L0-5 q/k/v/o) swap helps WT2 (-0.0117) but hurts Lambada.
- Part B: P1-P4 all improve WT2 (+C4) over v92 (best P3: WT2 11.669/0.2976,
  C4 17.265/0.2081) and reach 5/6 wins vs EXL3 \u2014 but EVERY patch worsens
  Lambada KLD vs v92 (0.2501-0.2539 vs 0.2485; EXL3 0.2382). TriMix-quantized v
  at p in {0.65,0.75,0.85,1.0} cannot match EXL3 v on Lambada (swap_v_all
  reaches 0.2341): the residual is gram-domain mismatch, not the p exponent.
- Runtime audit (exp92 pack/verify 1039s): dominated by CPU unpack8_79
  verification inside quantize (~17.7s/down at ~45k groups/s) plus CPU encode
  (7.7s/down); GPU encode (0.62s) + fastpack unpack (1.6s) remove ~85%.

Tables:

### Part A LAMBADA 7-family swaps (v92 -> EXL3 family; base 30.803/0.2485, EXL3 31.361/0.2382)

| swap | LAM PPL | LAM KLD | dPPL | dKLD | WT2 PPL | WT2 KLD | dWT2_KLD |
|---|---:|---:|---:|---:|---:|---:|---:|
| swap_q_exl3 | 30.662 | 0.2482 | -0.140 | -0.0003 | 12.017 | 0.3102 | -0.0020 |
| swap_k_exl3 | 30.834 | 0.2491 | +0.031 | +0.0006 | 12.233 | 0.3187 | +0.0066 |
| swap_v_exl3 | 30.672 | 0.2341 | -0.131 | -0.0144 | 11.942 | 0.3011 | -0.0110 |
| swap_o_exl3 | 30.870 | 0.2512 | +0.067 | +0.0027 | 12.011 | 0.3046 | -0.0076 |
| swap_gate_exl3 | 30.819 | 0.2548 | +0.016 | +0.0064 | 12.063 | 0.3095 | -0.0027 |
| swap_up_exl3 | 30.993 | 0.2400 | +0.191 | -0.0084 | 12.254 | 0.3100 | -0.0022 |
| swap_down_exl3 | 30.973 | 0.2483 | +0.170 | -0.0002 | 12.368 | 0.3375 | +0.0253 |
| swap_v_L0_5 | 30.839 | 0.2481 | +0.037 | -0.0004 | 12.144 | 0.3060 | -0.0061 |
| swap_v_L0_11 | 30.667 | 0.2391 | -0.136 | -0.0094 | 12.131 | 0.3063 | -0.0058 |
| swap_v_all | 30.672 | 0.2341 | -0.131 | -0.0144 | 11.942 | 0.3011 | -0.0110 |
| swap_L0_5_attn | 30.887 | 0.2500 | +0.084 | +0.0016 | 12.010 | 0.3005 | -0.0117 |

### Part B surgical patches vs v92 & EXL3 (6-for-6 = win all PPL+KLD vs EXL3)

| patch | WT2 PPL/KLD | C4 PPL/KLD | LAM PPL/KLD | wins vs EXL3 | beats v92 WT2-KLD & LAM-KLD |
|---|---|---|---|---|---|
| P1 | 11.761/0.3063 | 17.225/0.2057 | 30.868/0.2508 | 5/6 | False |
| P2 | 12.062/0.3085 | 17.341/0.2065 | 30.866/0.2501 | 5/6 | False |
| P3 | 11.669/0.2976 | 17.265/0.2081 | 30.886/0.2505 | 5/6 | False |
| P4 | 11.750/0.3066 | 17.248/0.2064 | 30.958/0.2539 | 5/6 | False |

| v92 (ref) | 12.140/0.3121 | 17.362/0.2072 | 30.803/0.2485 | 4/6 (WT2 KLD/PPL tie-ish, LAM KLD loss) | - |


## Conclusions
- No surgical p-restoration on TriMix grams fixes Lambada KLD; v92 remains the
  balanced checkpoint, v89 the WT2 champion. The Lambada KLD gap to EXL3 is
  gram-domain (Lambada-like calibration would fix it but leaks the eval domain).
- If a single checkpoint must win WT2+C4+Lambada KLDs simultaneously, the
  remaining lever is per-family gram mixing (e.g. EXL3-style gram for v only)
  \\u2014 but that is effectively distilling EXL3's own Hessian, out of scope here.

Artifacts: scripts/{swaps93,patch93,eval93,make_tables93}.py (+ exp92 core92/
fastpack90/encode_gpu92); results/{swaps93,patch93,patch93_quant}.jsonl +
tables93.md; work/packed93/ per-module patch caches, patch_P3_dir/patch_P4_dir.
