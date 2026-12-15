# exp105 — Phase 2H: locked 252 accounting + zero-serialization Col256-Par kernel + Col256 quality closure

ALL tables generated programmatically from exp105/results/*.jsonl ONLY (scripts/make_tables105.py);
Step-2 quality rows are exp104's step3_104.jsonl (same quantizer, source-labeled).
welq_sphere_v95.pt UNCHANGED (md5 d61571d4b6bd044944ffb57624b7d65d before/after). No 252 sweep.

## Verdict
- **Step 0**: 252 matrices locked (72 q/o + 72 k/v + 72 gate/up + 36 down;
  6,945,767,424 params = 1741.9MB @2.00630bpw, 13.89GB BF16). exp101's 6.63ms
  was CORRECT (gate=72); exp102/104's 9.4ms double-counted gate as 144.
  BF16 true projection = 24.26ms (ticket 24.29 class).
- **Step 1 kernel (Col256-Par)**: parity PASS all (cos~1.0, rel~5e-7). Zero-serial
  decode works (no shfl handoff; direct prev-lane load after __shfl_up anomaly).
  Speeds: down/gate ~141-176 GB/s (best 2DLUT fused GEMV 7.73ms) --
  **>=280GB/s gate FAILS** (hash+LUT emit throughput-bound, not bandwidth:
  load streams at 320GB/s in exp103 design). Fused totals: V2L14 12.43ms,
  2DLUT 9.29ms, V2L12 12.34ms vs <=7.5ms **FAIL**. VGPRs 67-122 (<=64 fails;
  0 spills, priv 0). Pre-WHT2: 13.9->10.9us. Epilogue fused (SK1) or ~2us kernel.
- **Step 2 quality (exp104 Col256 quantizer)**: V2-L14 avg mean3 +0.734dB (3/6 wins:
  gate +0.49, L1down +4.45 ~v95, L35down +0.08; q/v slightly negative) vs gate
  >=+0.75 & >=3/6 wins: **avg misses by 0.016dB (FAIL)**, wins clause met.
  V4 +0.674 (2/6), V2-L12 +0.583 (2/6). RMS max 0.331 pass. Solve 131-227s/module
  (per-column HIP encodes + rank-1 G updates) vs <=15s **FAIL** -- batched-BCD
  speedup (B_par multi-column encodes) was scoped but NOT implemented; exp104
  quantizer reused as-is for quality rows. 16x16 control iter0 -8.79/-6.90 dB.

Root causes: (1) kernel emit throughput (hash+LUT per 2 weights) caps GEMV at
~175GB/s -- V4 (1 emit/4 weights) only marginally better in Par form; (2) Col256
quality is within 0.02dB of the gate average but wins only where down/gate dominate.
exp106 gate NOT triggered.

Tables:

### Step 0 — locked 252-matrix accounting (gate count = 72, NOT 144)

- n_matrices=252 (72 q/o + 72 k/v + 72 gate/up + 36 down), params=6,945,767,424, packed=1741.9 MB @2.00630bpw, BF16=13.89 GB.
- BF16 252-matrix projection (correct counts, exp101 medians): 24.26 ms/tok. Sym8-1024 GEMV (correct): 6.69 ms/tok -- exp101's 6.63ms was RIGHT (gate=72); exp102/104 double-counted gate as 144.

### Step 1 — Col256-Par kernels (median us / eff GB/s; SK includes epilogue when >1)

| shape | V2L14 W8SK1 | V2L14 W8SK4 | V2L14 W8SK8 | V2L12 W8SK8 | V4(2DLUT) W8SK8 | BF16 |
|---|---:|---:|---:|---:|---:|---:|
| q | 222.8/18.8 | 95.7/43.8 | 89.7/46.8 | 42.7/98.3 | 32.6/128.8 | 76.8/- |
| k | 85.4/12.3 | 30.6/34.3 | 22.3/47.0 | 26.2/40.1 | 23.6/44.5 | 26.8/- |
| gate | 112.4/112.0 | 77.0/163.3 | 75.0/167.9 | 75.2/167.3 | 53.7/234.2 | 170.3/- |
| down | 242.2/52.0 | 89.4/140.7 | 80.7/155.9 | 82.2/153.2 | 55.0/228.6 | 168.4/- |
| QKV | 105.5/59.6 | 57.6/109.2 | 53.4/117.9 | 46.9/134.1 | 41.0/153.6 | 62.6/- |
| O | 222.4/18.9 | 40.4/103.8 | 36.7/114.2 | 37.6/111.4 | 32.4/129.3 | 45.2/- |
| GateUp | 148.6/169.4 | 132.0/190.7 | 131.3/191.6 | 133.0/189.2 | 91.8/274.3 | 326.4/- |
- parity (42 pairs): worst cos 0.99999982, worst rel_L2 7.88e-07, worst maxdiff 5.49e-04 (all PASS).
- pre-WHT N=4096: old 13.4us -> pre2 10.8us (parity maxdiff in jsonl).
- pre-WHT N=12288: old 13.5us -> pre2 10.8us (parity maxdiff in jsonl).
- V2-L14-ICDF: fused GEMV 10.88ms + shared-pre2 1.56ms = TOTAL 12.43 ms/tok (80 tok/s).
- V2-L14-2DLUT: fused GEMV 7.73ms + shared-pre2 1.56ms = TOTAL 9.29 ms/tok (108 tok/s).
- V2-L12-ICDF: fused GEMV 10.79ms + shared-pre2 1.56ms = TOTAL 12.34 ms/tok (81 tok/s).
- BF16 fused projection (measured): 21.7 ms/tok.
- resources ColPar V2L14 W8SK1: VGPRs 122, SGPRs 22, priv 0, spill 0, occ~12.
- resources ColPar V2L14 W8SK8: VGPRs 121, SGPRs 19, priv 0, spill 0, occ~12.
- resources ColPar 2DLUT W8SK1: VGPRs 94, SGPRs 22, priv 0, spill 0, occ~16.
- resources ColPar V2L12 W8SK1: VGPRs 122, SGPRs 22, priv 0, spill 0, occ~12.

### Step 2 — Col256 quality (exp104 quantizer, 1-col GS-LDLQ + 1-col BCD; mean3 dB vs EXL3)

| module | v95 | Emp102 | V2L14 iter0->post | V4 iter0->post | V2L12 iter0->post |
|---|---:|---:|---:|---:|---:|
| L0.q | -0.19 | -1.20 | -0.24->-0.10 | -0.26->-0.16 | -0.36->-0.23 |
| L1.q | -0.03 | -1.80 | -0.22->-0.07 | -0.21->-0.09 | -0.33->-0.19 |
| L1.gate | +1.19 | -0.33 | -1.35->+0.49 | -1.10->+0.58 | -1.36->+0.43 |
| L1.down | +4.44 | +2.95 | +4.18->+4.45 | +4.09->+4.29 | +3.89->+4.14 |
| L21.v | -0.39 | -0.69 | -0.47->-0.45 | -0.55->-0.54 | -0.60->-0.58 |
| L35.down | +0.05 | -0.33 | +0.06->+0.08 | -0.04->-0.04 | -0.10->-0.07 |
- V2-L14-ICDF-Col256: 6-mod avg mean3 +0.734 dB, beats EXL3 3/6, mean solve 131.2s, max RMS 0.3309, biterr max 0.0e+00.
- V4-L16-Sym4-Col256: 6-mod avg mean3 +0.674 dB, beats EXL3 2/6, mean solve 226.8s, max RMS 0.3242, biterr max 0.0e+00.
- V2-L12-ICDF-Col256: 6-mod avg mean3 +0.583 dB, beats EXL3 2/6, mean solve 134.6s, max RMS 0.3257, biterr max 0.0e+00.
- 16x16 control L1.q iter0 mean3 -8.789 (plain encode) -- Col256 iter0 above wins decisively.
- 16x16 control L21.v iter0 mean3 -6.896 (plain encode) -- Col256 iter0 above wins decisively.

| module | run | dWT2 | dC4 | dOOD3 | RMS | BCD_s | solve_s |
|---|---|---:|---:|---:|---:|---:|---:|
| L0.q | V2-L14-ICDF-Col256 | +0.15 | -0.24 | -0.20 | 0.307 | 20.4 | 58.2 |
| L0.q | V4-L16-Sym4-Col256 | +0.09 | -0.30 | -0.26 | 0.3109 | 32.1 | 97.4 |
| L0.q | V2-L12-ICDF-Col256 | +0.01 | -0.36 | -0.33 | 0.3118 | 19.5 | 55.8 |
| L1.q | V2-L14-ICDF-Col256 | +0.01 | -0.16 | -0.06 | 0.3145 | 20.2 | 57.9 |
| L1.q | V4-L16-Sym4-Col256 | -0.01 | -0.18 | -0.08 | 0.3187 | 32.1 | 97.4 |
| L1.q | V2-L12-ICDF-Col256 | -0.11 | -0.28 | -0.18 | 0.3196 | 19.7 | 56.0 |
| L1.gate | V2-L14-ICDF-Col256 | +0.59 | +0.33 | +0.56 | 0.3046 | 25.1 | 66.1 |
| L1.gate | V4-L16-Sym4-Col256 | +0.69 | +0.41 | +0.64 | 0.3085 | 37.3 | 115.3 |
| L1.gate | V2-L12-ICDF-Col256 | +0.53 | +0.26 | +0.49 | 0.3095 | 24.1 | 63.0 |
| L1.down | V2-L14-ICDF-Col256 | +4.22 | +4.59 | +4.53 | 0.3309 | 72.3 | 357.6 |
| L1.down | V4-L16-Sym4-Col256 | +4.07 | +4.43 | +4.37 | 0.3242 | 106.7 | 669.5 |
| L1.down | V2-L12-ICDF-Col256 | +3.93 | +4.29 | +4.22 | 0.3257 | 69.8 | 395.0 |
| L21.v | V2-L14-ICDF-Col256 | -0.56 | -0.40 | -0.39 | 0.2873 | 18.5 | 55.0 |
| L21.v | V4-L16-Sym4-Col256 | -0.65 | -0.51 | -0.47 | 0.2911 | 23.3 | 70.7 |
| L21.v | V2-L12-ICDF-Col256 | -0.72 | -0.54 | -0.50 | 0.292 | 17.8 | 52.9 |
| L35.down | V2-L14-ICDF-Col256 | +0.23 | -0.07 | +0.07 | 0.3078 | 71.5 | 192.2 |
| L35.down | V4-L16-Sym4-Col256 | +0.12 | -0.19 | -0.05 | 0.3122 | 106.8 | 310.7 |
| L35.down | V2-L12-ICDF-Col256 | +0.09 | -0.22 | -0.08 | 0.3128 | 69.4 | 185.1 |

Artifacts: scripts/{gemv105.cu,kernel105,make_tables105}.py; results/{step0_audit,kernel105,audit105}.jsonl + tables105.md.
Quality rows: exp104/results/step3_104.jsonl (quant104 Col256 GS-LDLQ + 1-col BCD).
Bugs fixed en route: HIP else-launch braces; butterfly sign (other-u) both epilogues;
extract_bits off>=64 (exp103); __shfl_up prev-segment anomaly -> direct prev-lane load;
missing DTK dispatch lines (silent no-op benches); launcher N from empty tensor (exp101).
