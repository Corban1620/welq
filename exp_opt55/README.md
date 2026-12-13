# exp55 — Capped Dc (M=15) + RMS guardrail: breakthrough

Dc = clamp( clamp(diag(H)/median(diag(H)), min=1.0)^0.25, max=M ), alpha=0.25
in the exp51 two-sided pipeline. Guardrail: if scaled RMS > 1.02x exp38
baseline RMS or > 36%, re-quantise that module unscaled (Dc=1).

## Cap sweep (L1-L3 gate/down, RMS / SQNR dB / maxDelta)

| M | L1 gate | L2 gate | L3 gate | L1 down | L2 down | L3 down |
|---:|---|---|---|---|---|---|
| 2.0 | 25.7% / 34.95 / 0.463 | 24.7% / 34.61 / 0.429 | 27.4% / 30.44 / 0.632 | 35.9% / 12.21 / 1.223 | 33.2% / 12.20 / 0.357 | 32.1% / 12.44 / 0.295 |
| 4.0 | 24.2% / 39.00 / 0.294 | 23.6% / 39.30 / 0.302 | 25.8% / 35.41 / 0.361 | 140.0% / 11.68 / 27.06 | 143.0% / 11.89 / 16.29 | 39.8% / 12.42 / 1.591 |
| 8.0 | 25.4% / 40.73 / 0.285 | 26.2% / 42.09 / 0.334 | 26.4% / 38.52 / 0.211 | 324.3% / 7.53 / 34.29 | 383.3% / 9.13 / 33.06 | 45.2% / 12.41 / 2.027 |
| 15.0 | 26.9% / 41.07 / 0.154 | 30.7% / 42.15 / 0.278 | 27.9% / 39.12 / 0.136 | 449.2% / 4.34 / 51.88 | 655.7% / 6.94 / 56.86 | 47.4% / 12.41 / 2.439 |

M=15 chosen: best gate SQNR/maxDelta; guardrail catches down_proj.

## Full sweep (M=15 + guardrail, 1248.8 s)

Kept Dc scaling: **220 modules**; fell back to Dc=1: **32 modules**
(incl. L1-L3 down_proj, RMS back to 31.4-34.0%, maxDelta 0.17-0.61).
Effective **2.008926 bpw** incl. scales (D vector counted only when kept).
Overall RMS mean/max **31.6% / 37.7%**, H-SQNR mean 20.37 dB.
L1-L3 gate: RMS 26.9%/30.7%/27.9%, SQNR 41.07/42.15/39.12 dB,
maxDelta 0.154/0.278/0.136.

## Final comparison (1024-context, 20 WT2 windows)

| model | student PPL | KLD nats/tok |
|---|---:|---:|
| stock EXL3 2.00 bpw | **12.096** | **0.3116** |
| **exp55 capped Dc + guardrail** | **14.293** | **0.6012** |
| exp46 beam | 17.179 | 0.8279 |
| exp38 uniform 8-D | 18.119 | 0.8955 |

Teacher PPL 10.213. exp55 is the best full-model WELQ result to date:
-21% PPL vs exp38, -17% vs exp46, with the gate win preserved and the
down_proj explosion neutralised by the guardrail. Still behind stock EXL3
(KLD 2x). No CUDA/ROCm kernels written.

Artifacts: `scripts/capsweep.py`, `scripts/sanitize_cap.py`,
`results/capsweep.json`, `results/summary.json`, `results/metrics.jsonl`,
`results/hf_cap15.json`, `work/model_cap15/`.
