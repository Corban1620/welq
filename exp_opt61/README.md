# exp61 — 16-D two-stage RVQ (65,536x16 base + 65,536x16 residual, 4 MB)

Uniform 2.00 bpw payload (16+16 bits / 16 weights). Codebooks Lloyd-trained
(12 steps) on 300k regularised L0q 16-D groups; residual trained on Stage-1
residuals. Pipeline: exp55 Dc scaling (alpha=0.25, M=15) + guardrail,
two-sided random Hadamard, block-LDLQ fb=1.0, alpha=0.0, refit.

## Stage 1 results

| module | RVQ SQNR (H_cal) | H_eval SQNR | RMS | maxDelta | fallback |
|---|---:|---:|---:|---:|---|
| L0 q | 31.13 dB | — | 35.2% | 0.102 | yes |
| L1 q | 19.20 dB | **18.995 dB** | 34.4% | 0.111 | yes |
| L1 k | 19.47 dB | **19.214 dB** | 35.2% | 0.093 | yes |
| L1 gate | 40.30 dB | — | 29.4% | 0.150 | no |
| L2 gate | 41.33 dB | — | 33.5% | 0.384 | no |
| L3 gate | 38.34 dB | — | 30.4% | 0.153 | no |
| L1 down | 11.54 dB | — | 36.4% | 0.769 | yes |
| L2 down | 11.54 dB | — | 35.5% | 0.638 | yes |
| L3 down | 11.72 dB | — | 34.2% | 0.173 | yes |

References (H_eval / H_cal): exp55 L1 q 19.851 dB, L1 k 20.074 dB;
EXL3 L1 q 27.099 dB, L1 k 27.358 dB. exp55 RMS L1 q/k 32.1%/32.9%.

## Verdict: gate FAILED — Stage 2 not run

RVQ-16D trails exp55 on L1 q/k H_eval SQNR by -0.86 dB (both) and has
worse raw RMS (34-35% vs 32-33%). Gates are comparable (38.3-41.3 dB) but
the criterion required beating exp55 on L1 q/k without degrading gates/RMS.
Likely cause: 300k training groups for 65,536 centroids per stage is sparse
(~4.6 samples/centroid), so the 16-D Lloyd codebooks are undertrained
despite the larger table. No CUDA/ROCm kernels written.

Artifacts: `scripts/rvq16.py`, `scripts/stage1_61.py`, `results/stage1.json`.
