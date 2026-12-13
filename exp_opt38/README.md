# exp_opt38 — 8-D Gosset validation under the corrected harness

Same sanitisation constraints as exp37 (`fb=1.0`, `alpha=0.0`, uniform
2.00 bpw payload / 2.0063 bpw with fp16 scales, fresh per-module Hessians,
engine orientation), with the stored geometry replaced by the verified
1 MB Gosset E8 codebook from `exp_opt29` (65,536 fp16 x 8 floats =
1,048,576 bytes), Lloyd-refined for 24 steps on real regularised weights.
Search is a tiled fp16 score search (max `x.c - |c|^2/2`, 8k query chunks x
16k codebook tiles); on a 100k-group sample it agreed with exact fp32 on
99.0% of groups with identical reconstruction MSE.

Full sweep: **1125.8 s** (18.8 min) for 252 matrices — the exact 65,536-way
search, not graph capture, is the cost.

## Final comparison (1024-context, 20 WT2 windows, cached teacher)

| model | payload | raw RMS mean | H-SQNR mean | KL-proxy mean | student PPL | KLD nats/tok |
|---|---:|---:|---:|---:|---:|---:|
| stock EXL3 (exp_opt1) | 2.00 bpw | — | — | — | **12.096** | **0.3116** |
| exp37 clean 4-D | 2.00 bpw | 33.0% | 19.80 dB | 0.01798 | 809.86 | 4.9863 |
| **exp38 8-D Gosset** | 2.00 bpw | **31.6%** | **20.19 dB** | **0.01664** | **18.119** | **0.8955** |

Teacher PPL 10.213. By kind (8-D): attention RMS 31.9% / SQNR 20.25 dB,
gate 31.5% / 23.05 dB, up 31.1% / 18.15 dB, down 31.1% / 19.12 dB.
Worst-layer RMS falls from 70.1% (exp37 L1 gate) to 37.8%.

## Verdict

- Raw RMS does **not** drop below 15% (31.6% mean). At 2 bits/dim a local
  lattice codebook cannot reach 15% raw RMS; the <15% expectation was
  not physically plausible for this rate.
- Perplexity leaves the 800s and lands at 18.1 — coherent, low-double-digit,
  but still clearly worse than stock EXL3 (12.096, KLD 0.312 vs 0.896).
- The near-identical average offline metrics (RMS -1.4 pts, SQNR +0.39 dB,
  KL-proxy -7%) versus a 45x PPL improvement shows the calibration-Hessian metrics do
  not predict eval perplexity here. The 4-D run's worst-layer outliers
  (gate L1/L2 at 70%/60% RMS) are a likely contributor, but this is a
  correlation, not a proven cause.
- This is the measured ceiling for the uniform 2.00 bpw 8-D shape under
  unity feedback. It does not beat stock EXL3. No CUDA/ROCm kernel written;
  no conversion started. Artifacts: `scripts/sanitize8.py`,
  `results/summary.json`, `results/metrics.jsonl`,
  `results/hf_uniform8d.json`, `work/model_uniform8d/`.
