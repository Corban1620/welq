# exp44 — Bounded Error Diffusion (carry clipping)

Uniform 2.00 bpw 8-D Gosset (exp38 framework, fb=1.0, alpha=0.0) with the
block-LDLQ error carry clipped element-wise before being added to downstream
rows: `carry = clamp(fb * L^T err, -B, B)`.

## Diagnostic bound sweep (L1-L3 gate_proj, identical quantisation)

| clip bound | L1 gate RMS/maxd/SQNR | L2 gate | L3 gate |
|---|---|---|---|
| none | 0.364 / 0.98 / 29.1 dB | 0.339 / 0.87 / 28.9 dB | 0.330 / 1.19 / 25.5 dB |
| 0.30 | 2.602 / 3.29 / 13.0 dB | 1.922 / 2.57 / 17.9 dB | 0.803 / 2.25 / 15.8 dB |
| 0.20 | 2.325 / 1.92 / 14.7 dB | 1.669 / 3.61 / 20.0 dB | 1.465 / 3.88 / 10.1 dB |
| 0.15 | 2.237 / 2.37 / 15.4 dB | 1.580 / 3.12 / 20.6 dB | 1.921 / 2.32 / 9.3 dB |
| 0.10 | 2.165 / 2.98 / 15.0 dB | 1.543 / 3.25 / 20.9 dB | 2.004 / 2.97 / 10.1 dB |
| 2.00 | 0.389 / 1.21 / 28.2 dB | 0.355 / 0.93 / 28.3 dB | 0.330 / 1.19 / 25.5 dB |

Pre-refit at clip 0.15 the weights look sane (RMS 0.31-0.34, spikes
0.84-1.02) but SQNR collapses to -0.4..3.6 dB; the subsequent scale refit
then amplifies the clipped reconstruction to RMS 1.6-2.2. Clipping breaks
LDLQ compensation consistency for gate matrices whose true carry entries
routinely exceed even 2.0, while q/down carries are already <0.1 (unaffected).

## Full sweep (clip 0.15, 1115.7 s, 252 matrices)

| model | RMS mean/max | H-SQNR mean | student PPL | KLD |
|---|---:|---:|---:|---:|
| stock EXL3 | 29.8% / 33.5% | — | **12.096** | **0.3116** |
| exp38 unconstrained | 31.6% / 37.8% | 20.18 dB | **18.119** | **0.8955** |
| exp43 clamp-refit | 31.6% / 37.8% | 20.18 dB | 18.602 | 0.9210 |
| **exp44 BED clip0.15** | 33.0% / **223.7%** | 18.29 dB | **170,306** | **10.385** |

Exactly three modules exceed RMS 1.0 — L1/L2/L3 gate_proj (1.58-2.24,
max delta 2.32-3.12) — and they alone destroy the model. Every other module
stays near exp38 values.

## Verdict

Bounded Error Diffusion as specified **fails**: no bound in [0.10, 0.30]
(and not even 2.0) collapses the spikes below 0.20; all worsen them.
Truncating the carry destroys the LDLQ error-compensation invariant, and
the refit amplifies the result. The <0.20 target was not met. Abandon carry
clipping. No CUDA/ROCm kernel written, no conversion started.

Artifacts: `scripts/bed_diag.py`, `scripts/sanitize_bed.py`,
`results/bed_diag.json`, `results/summary.json`, `results/metrics.jsonl`,
`results/hf_bed.json`, `work/model_bed/`.
