# exp102 — Phase 2F: forensic autopsy of the Sym8 gap + heavy-tailed/multi-shell/group-scaled bake-off + WHT closure

ALL tables generated programmatically from exp102/results/*.jsonl ONLY (scripts/make_tables102.py).
welq_sphere_v95.pt UNCHANGED (md5 d61571d4b6bd044944ffb57624b7d65d before/after). No 252 sweep run.

## Verdict
- **Step 0 autopsy**: Sym8-1024 lost at BOTH stages. iter0 gap vs v95: q -1.1dB,
  v -0.6dB, down35 -0.6dB (gate tied); BCD gain: Sym8 +0.00..+0.15 dB vs v95
  +0.42..+4.19 dB (gate: Sym +2.13 vs v95 +4.19). Tail clipping is minor:
  0.8-2.8% of blocks exceed max||u||=3.91, carrying 2.5-8.1% of H_cal MSE.
  K=1024 full-evaluation control: delta_vs_exp101 = 0.000 dB on L1q AND L1down
  (BCD 17s/53s) -- screening and solver settings are innocent; the loss is
  codebook-at-iter0 plus a BCD that cannot find improving moves (diagonal target).
- **Step 1 bake-off**: ALL configs fail the quality gate. Best 6-module mean3:
  Sym8-1024-Emp -0.234 dB (1/6 modules beats EXL3), GScale2069 -0.346 dB;
  HT -1.78, 2048HT -1.57, E8Core -2.33, GScale2006 -2.78 dB. Empirical training
  helps (+1.5dB vs orig Sym8-1024 -1.76 avg) but nowhere near v95. Bonus diagnostic:
  per-16-weight 4-bit scale = +0.91 dB Euclidean (2.25 bpw) -- 16-weight dynamic
  range is a real factor but insufficient alone; remaining gap is 8-D codebook shape
  vs Sphere8 shells + BCD-gain deficit. bit_error==0.0 except Emp/2048HT/2069 on
  some modules (screened re-encode of exact points can miss the true template).
- **Step 2 closure**: GEMV alone (best config/shape) = 9.4 ms/tok (HT) -- already
  above the 7.5 ms gate before WHT (ticket's 6.63 ms premise does not reproduce
  from exp101 medians). Measured-naive total with shared pre-WHT (144 calls,
  13.7us) + torch svscale (11.7us x252) + batched post (9.3us x252) = 17.4 ms FAIL.
  In-kernel svec fold (fp32x GEMV path) + fused post (~2.5us) would land ~13-16 ms:
  still FAIL. Speed gate not met; kernel asset remains ~320 GB/s class.

Tables:

### Step 0 — forensic autopsy of exp101 Sym8-1024 gap

- Sym8-1024 LUT norms: max 3.91, p99 3.76, mean 2.83.

| module | v95 iter0 | v95 post | v95 BCDgain | Sym iter0 | Sym post | Sym BCDgain | clip% blocks | H-MSE from clipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L0.q | -0.613 | -0.190 | +0.423 | -1.729 | -1.713 | +0.016 | 0.00% | 0.0% |
| L1.q | -0.556 | -0.026 | +0.530 | -1.778 | -1.760 | +0.018 | 0.81% | 2.5% |
| L1.gate | -2.999 | +1.193 | +4.192 | -3.138 | -1.004 | +2.134 | 0.85% | 2.7% |
| L1.down | +3.480 | +4.442 | +0.962 | +2.792 | +2.939 | +0.147 | 2.82% | 8.1% |
| L21.v | -0.813 | -0.386 | +0.427 | -1.437 | -1.389 | +0.048 | 0.00% | 0.0% |
| L35.down | -0.445 | +0.049 | +0.494 | -1.063 | -1.060 | +0.003 | 0.00% | 0.0% |
- Solver control K=1024 (vs K=32 screened) on model.layers.1.self_attn.q_proj: mean3 delta +0.000 dB (BCD 17.01s vs ~2-7s) -- screening/settings innocent; loss is at iter0 + BCD-gain collapse.
- Solver control K=1024 (vs K=32 screened) on model.layers.1.mlp.down_proj: mean3 delta +0.000 dB (BCD 52.54s vs ~2-7s) -- screening/settings innocent; loss is at iter0 + BCD-gain collapse.

### Step 1a — G_test SQNR (seed123)

| config | SQNR dB | RMS % | LUT KB |
|---|---:|---:|---:|
| Sym8-1024-HT | 10.079 | 31.335 | 16.0 |
| Sym8-1024-Emp | 10.464 | 29.976 | 16.0 |
| Sym8-2048-HT | 10.108 | 31.231 | 32.0 |
| E8-Core1024 | 9.513 | 33.447 | 16.0 |
| Sym8-512-HT | 9.326 | 34.175 | 8.0 |
| Sym8-1024 orig (exp101) | 10.480 | 29.92 | 16.0 |
- Sym8-2048-HT exactness vs brute: 0 mismatches / 4096.

### Step 1b — 6-module quality (mean3 dB vs EXL3; + = beats EXL3)

| module | v95(exp101) | Sym1024(exp101) | Sym8-1024-HT | Sym8-1024-Emp | Sym8-2048-HT | E8-Core1024 | GScale2006 | GScale2069 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L0.q | -0.19 | -1.71 | -2.30 | -1.20 | -1.70 | -2.79 | -3.12 | -1.00 |
| L1.q | -0.03 | -1.76 | -2.38 | -1.80 | -2.35 | -2.83 | -3.22 | -1.28 |
| L1.gate | +1.19 | -1.00 | -4.19 | -0.33 | -4.23 | -4.37 | -5.61 | -0.09 |
| L1.down | +4.44 | +2.94 | +2.23 | +2.95 | +2.30 | +1.80 | +0.94 | +1.94 |
| L21.v | -0.39 | -1.39 | -2.10 | -0.69 | -1.48 | -2.94 | -2.93 | -1.04 |
| L35.down | +0.05 | -1.06 | -1.92 | -0.33 | -1.94 | -2.85 | -2.71 | -0.61 |

- Sym8-1024-HT: 6-mod mean3 avg -1.777 dB, beats EXL3 1/6, mean BCD_s 4.07, max RMS 0.3786, biterr0=True.
- Sym8-1024-Emp: 6-mod mean3 avg -0.234 dB, beats EXL3 1/6, mean BCD_s 5.86, max RMS 0.3472, biterr0=False.
- Sym8-2048-HT: 6-mod mean3 avg -1.567 dB, beats EXL3 1/6, mean BCD_s 4.98, max RMS 0.3772, biterr0=False.
- E8-Core1024: 6-mod mean3 avg -2.330 dB, beats EXL3 1/6, mean BCD_s 4.22, max RMS 0.4009, biterr0=True.
- GScale2006: 6-mod mean3 avg -2.775 dB, beats EXL3 1/6, mean BCD_s 3.91, max RMS 0.379, biterr0=True.
- GScale2069: 6-mod mean3 avg -0.346 dB, beats EXL3 1/6, mean BCD_s 6.39, max RMS 0.3494, biterr0=False.

| module | run | dWT2 | dC4 | dOOD3 | RMS | BCD_s |
|---|---|---:|---:|---:|---:|---:|
| L0.q | Sym8-1024-HT | -2.07 | -2.42 | -2.42 | 0.3466 | 2.01 |
| L0.q | Sym8-1024-Emp | -0.91 | -1.37 | -1.32 | 0.3291 | 2.0 |
| L0.q | Sym8-2048-HT | -1.41 | -1.87 | -1.82 | 0.3475 | 2.48 |
| L0.q | E8-Core1024 | -2.55 | -2.91 | -2.90 | 0.3708 | 2.11 |
| L0.q | GScale2006 | -2.93 | -3.21 | -3.21 | 0.3563 | 1.93 |
| L0.q | GScale2069 | -0.71 | -1.19 | -1.11 | 0.3344 | 3.0 |
| L1.q | Sym8-1024-HT | -2.29 | -2.47 | -2.38 | 0.35 | 2.0 |
| L1.q | Sym8-1024-Emp | -1.72 | -1.89 | -1.80 | 0.3299 | 1.99 |
| L1.q | Sym8-2048-HT | -2.26 | -2.44 | -2.34 | 0.3487 | 2.53 |
| L1.q | E8-Core1024 | -2.75 | -2.93 | -2.83 | 0.3738 | 2.12 |
| L1.q | GScale2006 | -3.18 | -3.29 | -3.20 | 0.3593 | 1.93 |
| L1.q | GScale2069 | -1.17 | -1.38 | -1.29 | 0.333 | 2.0 |
| L1.gate | Sym8-1024-HT | -4.17 | -4.33 | -4.07 | 0.3786 | 3.96 |
| L1.gate | Sym8-1024-Emp | -0.13 | -0.52 | -0.34 | 0.3472 | 5.94 |
| L1.gate | Sym8-2048-HT | -4.22 | -4.36 | -4.12 | 0.3772 | 5.23 |
| L1.gate | E8-Core1024 | -4.34 | -4.50 | -4.26 | 0.4009 | 3.95 |
| L1.gate | GScale2006 | -5.67 | -5.75 | -5.41 | 0.3555 | 3.69 |
| L1.gate | GScale2069 | +0.10 | -0.28 | -0.07 | 0.3343 | 7.96 |
| L1.down | Sym8-1024-HT | +2.04 | +2.34 | +2.31 | 0.3557 | 7.55 |
| L1.down | Sym8-1024-Emp | +2.75 | +3.07 | +3.02 | 0.3447 | 7.49 |
| L1.down | Sym8-2048-HT | +2.10 | +2.42 | +2.37 | 0.3597 | 8.99 |
| L1.down | E8-Core1024 | +1.60 | +1.92 | +1.88 | 0.3942 | 7.87 |
| L1.down | GScale2006 | +0.75 | +1.04 | +1.02 | 0.379 | 7.34 |
| L1.down | GScale2069 | +1.75 | +2.05 | +2.02 | 0.3494 | 7.57 |
| L21.v | Sym8-1024-HT | -2.27 | -2.07 | -1.96 | 0.3266 | 1.39 |
| L21.v | Sym8-1024-Emp | -0.76 | -0.63 | -0.68 | 0.3225 | 2.78 |
| L21.v | Sym8-2048-HT | -1.59 | -1.43 | -1.42 | 0.3275 | 1.73 |
| L21.v | E8-Core1024 | -3.09 | -2.90 | -2.84 | 0.364 | 1.39 |
| L21.v | GScale2006 | -3.12 | -2.91 | -2.75 | 0.3496 | 1.31 |
| L21.v | GScale2069 | -1.11 | -0.96 | -1.04 | 0.3304 | 2.78 |
| L35.down | Sym8-1024-HT | -1.65 | -2.07 | -2.04 | 0.3292 | 7.49 |
| L35.down | Sym8-1024-Emp | -0.21 | -0.49 | -0.28 | 0.3273 | 14.96 |
| L35.down | Sym8-2048-HT | -1.67 | -2.08 | -2.07 | 0.3298 | 8.94 |
| L35.down | E8-Core1024 | -2.58 | -3.00 | -2.98 | 0.3695 | 7.88 |
| L35.down | GScale2006 | -2.42 | -2.86 | -2.86 | 0.3548 | 7.28 |
| L35.down | GScale2069 | -0.47 | -0.78 | -0.57 | 0.3345 | 15.05 |

### Step 2 — cold-cache kernels + WHT closure

| shape | HT load | HT T32U8 | HT T32U4 | HT T16U8 | 2048 T32U8 | 2048 T32U4 | GS2006 T32 | BF16* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q | 15.4/273.1 | 21.2/198.2 | 35.0/119.7 | 21.6/194.2 | 25.1/167.0 | 34.2/122.6 | 21.7/193.1 | - |
| k | 11.7/89.5 | 10.7/97.8 | 11.0/95.3 | 10.6/98.6 | 15.6/67.2 | 12.4/84.3 | 15.3/68.4 | - |
| gate | 28.5/441.2 | 39.9/315.2 | 43.0/292.3 | 39.0/323.0 | 49.6/253.7 | 52.0/241.8 | 39.3/320.0 | - |
| down | 38.0/331.1 | 42.2/298.2 | 47.9/262.6 | 41.2/305.4 | 51.9/242.3 | 69.2/181.9 | 40.0/314.6 | - |
*BF16 from exp101 driver101.jsonl (labeled; re-measured in exp101).
- parity Sym1024HT_fp16x: worst cos 0.99999982, worst rel_L2 2.14e-04, worst maxdiff 2.50e-01
- parity Sym1024HT_fp32x: worst cos 0.99999970, worst rel_L2 4.48e-07, worst maxdiff 2.14e-04
- parity Sym2048HT_fp16x: worst cos 0.99999988, worst rel_L2 2.10e-04, worst maxdiff 2.39e-01
- parity GScale2006_fp16x: worst cos 0.99999982, worst rel_L2 2.10e-04, worst maxdiff 2.50e-01

- WHT measured: pre4096 14.7us, pre12288 13.6us, post1024/4096/12288 = 9.3/9.3/9.3us, svscale+half 4096 11.7us / 12288 11.8us.
- Sym8-1024-HT: GEMV 9.39ms + shared-pre(144) 2.08 + svscale(252) 2.95 + post(252) 3.01 = TOTAL 17.43 ms/tok (57 tok/s).
- Sym8-2048-HT: GEMV 11.29ms + shared-pre(144) 2.08 + svscale(252) 2.95 + post(252) 3.01 = TOTAL 19.33 ms/tok (52 tok/s).
- GScale2006: GEMV 9.47ms + shared-pre(144) 2.08 + svscale(252) 2.95 + post(252) 3.01 = TOTAL 17.51 ms/tok (57 tok/s).
- Bonus per-16w 4-bit scale on model.layers.1.self_attn.q_proj: plain 9.623 dB -> 10.53 dB (+0.907 dB at 2.25bpw) -- 16-weight dynamic range is worth ~0.9dB Euclidean.
- Bonus per-16w 4-bit scale on model.layers.1.mlp.down_proj: plain 9.631 dB -> 10.547 dB (+0.915 dB at 2.25bpw) -- 16-weight dynamic range is worth ~0.9dB Euclidean.
- resources Sym2048 T32U8g: VGPRs 109, SGPRs 14, priv 0, spill 0, occ~14.
- resources Sym2048 T32U4g: VGPRs 64, SGPRs 17, priv 0, spill 0, occ~16.
- resources GS2006 T32g: VGPRs 99, SGPRs 18, priv 0, spill 0, occ~15.
- resources HT T32U4g(1024): VGPRs 63, SGPRs 17, priv 0, spill 0, occ~16.
- resources HT T32U8g(1024): VGPRs 101, SGPRs 16, priv 0, spill 0, occ~15.

Artifacts: scripts/{autopsy102,train102,quant102,step1_102,gemv102.cu,kernel102,bonus102,make_tables102}.py;
results/{autopsy102,train102,step1_102,kernel102,audit102,bonus102}.jsonl + tables102.md.
Notes: Emp/2048HT/2069 bit_error>0 on some modules (screened re-encode misses) -- see jsonl.
WHT measured: pre 13.7us (launch-bound, N-independent), post 9.2-9.3us, svscale+half 11.7us.
Bonus per-16w-scale diagnostic in bonus102.jsonl. Dual gate NOT triggered; exp103 not unlocked.
