# exp58 — Higher alpha (0.35/0.45/0.50) under floor+cap+guardrail

Dc = clamp( clamp(diag(H)/median(diag(H)), min=1.0)^alpha, max=M ).
Pipeline otherwise exp55 (two-sided random Hadamard, fb=1.0, alpha_drop=0,
uniform 2.00 bpw 8-D Gosset, refit).

## Step 1 diagnostic (SQNR dB / RMS / maxDelta / top-1% col share %)

L1 q_proj (exp55 a0.25: 20.02 / 32.1% / 0.118 / 46.8; EXL3 27.14 / 35.1% share):
- a0.35: M8 19.98/32.6%/0.104/44.6 | M15 19.94/33.0%/0.122/43.8 | M25 19.93/33.0%/0.132/43.6
- a0.45: M8 19.92/33.2%/0.132/43.8 | M15 19.77/34.1%/0.146/41.3 | M25 19.64/34.8%/0.182/40.3
- a0.50: M8 19.89/33.3%/0.143/43.7 | M15 19.70/34.5%/0.159/41.0 | M25 19.46/35.8%/0.205/39.0

L1 k_proj (exp55: 20.26 / 32.9% / 0.117 / 52.0; EXL3 27.42 / 39.6% share):
- a0.35: M8 **20.24**/33.3%/0.083/50.2 | M15 20.17/33.6%/0.078/48.3 | M25 20.15/33.8%/0.084/47.9
- a0.45: M8 20.17/33.8%/0.075/49.4 | M15 20.01/34.8%/0.103/46.8 | M25 19.86/35.7%/0.143/45.6
- a0.50: M8 20.15/34.0%/0.086/49.9 | M15 19.97/35.1%/0.109/46.2 | M25 19.71/36.5%/0.133/44.1

Higher alpha/M cuts top-1% share (q: 46.8->39.0 at a0.5/M25; k: 52.0->44.1)
but does **not** raise SQNR (best is a0.35/M8, essentially exp55 level).
Gates stay 38.4-42.5 dB at all settings; downs explode at every (alpha,M)
(RMS 138-911%) and rely on the guardrail. Selected (alpha=0.35, M=8).

## Step 2 full sweep (progressive 8->4->2->1, 1451.0 s)

Tier counts: **8.0: 175, 4.0: 27, 2.0: 34, 1.0: 16**. Effective
**2.009133 bpw** incl. scales. RMS mean/max 31.6% / 37.7%, SQNR mean 20.38 dB.
L1-L3 gate (cap8): RMS 25.6/25.8/26.4%, SQNR 40.64/42.05/38.44 dB,
maxDelta 0.230/0.250/0.239. L1-L3 down landed at cap 1/2/1 (RMS ~31-34%).

## Final comparison (1024-context, 20 WT2 windows)

| model | student PPL | KLD |
|---|---:|---:|
| stock EXL3 | **12.096** | **0.3116** |
| exp56 prog-cap + beam | **14.258** | **0.6029** |
| exp55 capped Dc a0.25 | 14.293 | 0.6012 |
| **exp58 a0.35/M8 progressive** | **14.576** | **0.6218** |
| exp38 uniform 8-D | 18.119 | 0.8955 |

## Verdict

Higher alpha redistributes error away from high-Hdiag columns (top-1%
share down ~8 pts on L1 q/k) but does not raise L1 q/k SQNR and does not
improve end-to-end PPL (14.576 vs exp55 14.293). alpha=0.25 (exp55/56)
remains the best configuration. No CUDA/ROCm kernels written.

Artifacts: `scripts/diag58.py`, `scripts/sanitize_a35.py`,
`results/diag58.json`, `results/summary.json`, `results/metrics.jsonl`,
`results/hf_a35.json`, `work/model_a35c8/`.
