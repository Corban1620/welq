# exp43 — Scale-refit amplification isolation (uniform 2.00 bpw 8-D)

Question: does the post-quantisation least-squares scale refit create the
1.09-1.19 coordinate spikes seen in exp38/exp42 (EXL3: 0.079)?

## Isolation on identical pre-refit weights (L1-L3 gate_proj)

Each module was quantised once (fb=1.0, alpha=0.0, fresh calibration Hessian),
then refit variants were applied to the *same* decoded weights.

| module | variant | RMS | H-SQNR | max delta |
|---|---|---:|---:|---:|
| L1 gate | none | 0.3458 | 19.77 dB | 1.1145 |
| | original refit | 0.3643 | 29.07 dB | 0.9825 |
| | clamp +-15% (A) | 0.3446 | 28.87 dB | 0.9862 |
| | ridge 0.1 (B) | 0.3420 | 28.95 dB | 0.9771 |
| | ridge 1.0 (B) | 0.3345 | 28.62 dB | 0.9645 |
| L2 gate | none | 0.3289 | 18.98 dB | 1.1184 |
| | original refit | 0.3385 | 28.90 dB | 0.8729 |
| | clamp +-15% (A) | 0.3259 | 28.50 dB | 0.8893 |
| | ridge 0.1 (B) | 0.3201 | 28.74 dB | 0.9064 |
| | ridge 1.0 (B) | 0.3178 | 28.18 dB | 1.0107 |
| L3 gate | none | 0.3381 | 17.96 dB | 1.5041 |
| | original refit | 0.3303 | 25.48 dB | 1.1896 |
| | clamp +-15% (A) | 0.3190 | 24.99 dB | 1.2099 |
| | ridge 0.1 (B) | 0.3200 | 25.35 dB | 1.1978 |
| | ridge 1.0 (B) | 0.3183 | 24.99 dB | 1.2331 |

Follow-up toggle (pre-refit): with feedback off (fb=0) spikes fall only to
0.85/0.82/0.95 while SQNR collapses; with H=I spikes fall to 0.34-0.39.
The spike is already present before refit and is amplified by Hessian
feedback — it is **not** created by the refit solver. Neither Variant A
(cumulative +-15% clamp) nor Variant B (Tikhonov ridge 0.01/0.1/1.0) collapses
it toward <0.15 (changes <=0.25, mostly <0.03).

## Full sweep (Variant A clamp, uniform 2.00 bpw)

252 matrices, 1122.8 s. Variant B was evaluated in isolation only (above);
Variant A was carried to the full sweep.

| model | RMS mean/max | H-SQNR mean | student PPL | KLD |
|---|---:|---:|---:|---:|
| stock EXL3 | 29.8% / 33.5% | — | **12.096** | **0.3116** |
| exp38 (original refit) | 31.6% / 37.8% | 20.18 dB | **18.119** | **0.8955** |
| exp43 clamp refit | 31.6% / 37.8% | 20.18 dB | 18.602 | 0.9210 |

Worst coordinate deltas (full sweep): L1 gate 0.986, L2 gate 0.889,
L3 gate 1.210 — unchanged from exp38 within noise.

## Verdict

Refit amplification is **exonerated** as the spike source. Clamping or
ridge-regularising the scales is neutral-to-slightly-negative end-to-end
(PPL 18.60 vs 18.12). The spikes originate upstream in regularisation +
Hessian-LDLQ reconstruction for early gate layers. No gate passed; the
<0.15 delta target was not reached by either variant. No CUDA/ROCm kernel
written, no conversion started.

Artifacts: `scripts/isolate_refit.py`, `scripts/isolate_fb.py`,
`scripts/sanitize_clamp.py`, `results/isolation.json`,
`results/isolation_fb.log`, `results/summary.json`,
`results/metrics.jsonl`, `results/hf_clamp.json`, `work/model_clamp/`.
