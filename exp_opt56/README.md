# exp56 — Progressive cap fallback + beam search

## Step 1 residual X-ray (exp55 vs stock EXL3, identical fresh Hessians)

Top-10 EXL3 SQNR gains over exp55 (all L0-L3):
L1 k +7.16 dB, L1 q +7.12, L1 v +5.97, L0 q +5.67 (fallback module),
L2 down +5.64 (fallback), L0 k +5.60, L3 k +5.53, L3 q +5.40,
L2 up +5.26 (fallback), L2 k +5.03. Fallback modules (32) average -2.72 dB
(exp55 wins overall); the residual gap concentrates in early attention
plus L1-L3 down. Full table: `results/xray.json`.

## Step 2 progressive caps + beam

Caps tried 15 -> 4 -> 2 -> 1 per module under the RMS guardrail
(<=1.02x exp38 baseline RMS and <=36%); exp46 beam (H=4,B=4) on L0-L3.
Sweep 1520.1 s. Tier counts: **15.0: 223, 4.0: 7, 2.0: 11, 1.0: 11**.
Effective **2.009218 bpw** incl. scales. RMS mean/max 31.6% / 37.7%.
Notable: with beam encode, L1-L3 down_proj pass at cap 15 (RMS
31.5-34.1%, maxDelta 0.15-0.76) where plain encode exploded — beam
search itself stabilises the scaled down-proj quantisation.

L1-L3 gate: RMS 26.8%/30.6%/27.9%, SQNR 41.05/42.11/39.10 dB,
maxDelta 0.168/0.418/0.159 (cap 15, beam).

## Final comparison (1024-context, 20 WT2 windows)

| model | student PPL | KLD |
|---|---:|---:|
| stock EXL3 | **12.096** | **0.3116** |
| **exp56 prog-cap + beam** | **14.258** | **0.6029** |
| exp55 capped Dc + guardrail | 14.293 | 0.6012 |
| exp46 beam | 17.179 | 0.8279 |
| exp38 uniform 8-D | 18.119 | 0.8955 |

Teacher PPL 10.213.

## Verdict

Progressive fallback + beam is **neutral** vs exp55 (PPL -0.035, KLD
+0.0017): the beam's down-proj stabilisation is real but its early-gate
maxDelta worsens (L2 0.278 -> 0.418) and end-to-end PPL does not move.
exp55/exp56 remain the best WELQ full-model results (~14.26-14.29 PPL),
still behind stock EXL3. No CUDA/ROCm kernels written.

Artifacts: `scripts/sanitize_prog.py`, `results/xray.json`,
`results/summary.json`, `results/metrics.jsonl`, `results/hf_prog.json`,
`work/model_prog56/`.
