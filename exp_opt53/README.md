# exp53 — Pre-Hadamard diagonal-Hessian input scaling (Stage 1)

Dc = (diag(H)+eps)^alpha per input channel; quantise (W*Dc, D^-1 H D^-1)
with the exp51 two-sided pipeline; unscale by Dc^-1. eps = 1e-3*mean(diag).
Extra stored scale: one fp16 vector per matrix (~0.0005 bpw).

## Stage 1 results (SQNR dB / RMS / maxDelta)

| module | control (exp51) | alpha=0.50 | alpha=0.35 | alpha=0.25 |
|---|---|---|---|---|
| L0 q | 30.849 / 34.2% / 0.108 | 29.446 / 42.7% / 0.285 | 30.846 / 35.2% / 0.150 | **30.898 / 34.4% / 0.130** |
| L10 q | 31.040 / 33.1% / 0.125 | 29.362 / 43.2% / 0.292 | 31.132 / 34.4% / 0.114 | **31.201 / 33.3% / 0.102** |
| L1 gate | 30.707 / 30.2% / 0.964 | 38.999 / 53.6% / **0.134** | 40.513 / 35.9% / 0.303 | **41.066 / 27.1% / 0.323** |
| L2 gate | 30.269 / 29.2% / 0.794 | 38.765 / 78.8% / 0.587 | 40.681 / 49.9% / 0.335 | **42.179 / 30.8% / 0.325** |
| L3 gate | 25.865 / 31.9% / 1.061 | 36.999 / 55.0% / 0.119 | 38.661 / 36.6% / **0.088** | **39.127 / 28.0% / 0.141** |

## Gate verdict: FAILED (Stage 2 not run)

Criteria were maxDelta < 0.15 on all of L1-L3 gates AND SQNR in 35-42+ dB.
- SQNR criterion: met by every alpha on gates (37.0-42.2 dB, +11..+16 dB
  over control) — diagonal normalisation is a large Hessian-metric win.
- maxDelta criterion: met only piecemeal — alpha=0.5 passes L1 (0.134) and
  L3 (0.119) but fails L2 (0.587) with catastrophic RMS (53-79%);
  alpha=0.35 passes only L3 (0.088); alpha=0.25 passes only L3 (0.141).
  No alpha clears all three gates.
- alpha=0.25 is the best overall trade (gate RMS 27-31%, better than
  control; q unchanged) but L1/L2 maxDelta remain ~0.32.
Per protocol, Stage 2 (full sweep + PPL) was not run. The c=26 mechanism is
confirmed (normalising its Hessian diagonal removes most of the blowup),
but residual spikes at L1/L2 need a further intervention.

Artifacts: `scripts/diag53.py`, `results/stage1.json`.

## Stage 2 (gate overridden by user): full sweep alpha=0.25

252 matrices, 1139.2 s. Effective **2.009341 bpw** incl. fp16 scales
(su/sv + per-input-channel D^-1 vector). PPL evaluation attached.

| model | RMS mean/max | student PPL | KLD |
|---|---:|---:|---:|
| stock EXL3 | 29.8% / 33.5% | **12.096** | **0.3116** |
| exp46 beam | 31.6% / 37.8% | **17.179** | **0.8279** |
| exp38 uniform 8-D | 31.6% / 37.8% | 18.119 | 0.8955 |
| **exp53 Stage2 alpha0.25** | 38.0% / **729.2%** | **21.333** | **1.0472** |

L1-L3 gate (as Stage 1): RMS 27.1%/30.8%/28.0%, SQNR 41.07/42.18/39.13 dB,
maxDelta 0.323/0.325/0.141.

Failure mode: early **down_proj** L1-L3 explode (RMS 466-729%, maxDelta
30-61). Down-proj input Hessians (12,288-dim post-activation) have near-zero
diagonal channels; Dc is tiny there, quantisation error in the scaled domain
is amplified by 1/Dc on unscaling. Gate/q inputs (4096-dim hidden) do not
have this pathology. Stage 2 is worse than exp38 and exp46 end-to-end.
Artifacts: `scripts/sanitize_scaled.py`, `results/summary.json`,
`results/metrics.jsonl`, `results/hf_scaled.json`, `work/model_scaled25/`.
