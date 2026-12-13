# exp57 — Surgical L0-L3 q/k/v shielding on exp55

## Step 1 forensic (EXL3 bitrate + L1 q/k structure)

- Stock EXL3 payload is **exactly 2.00 bpw on every one of the 252 modules**
  (trellis last dim 32 everywhere; bands L0-3 / L4-26 / L27-35 and L0-3 q/k/v
  all exactly 2.0). No dynamic allocation under the hood.
- L1 q/k: RMS nearly identical (exp55 32.1/32.9% vs EXL3 32.4/32.6%) and
  maxDelta similar (0.118/0.117 vs 0.135/0.118), yet SQNR differs by +7.1 dB.
  Error concentration is higher for exp55 in high-Hdiag *input channels*
  (top-1% cols: 46.8%/52.0% of diagonal error vs EXL3 35.1%/39.6%) and
  slightly in output rows (4.13%/2.76% vs 2.51%/2.14%). The gap is
  Hessian-weighted placement, not bits, RMS, or spikes.

## Step 2 surgical shielding (on exp55 capped-Dc pipeline)

- Shield (2.50 bpw, 8-D + 4-bit residual): L0-L3 q/k/v (12 matrices,
  100.66M params). RMS 26.3-27.7%, SQNR 15.2-22.1 dB (fresh H), maxDelta
  0.04-0.12.
- Donors (1.50 bpw, 4-Dx64): L35 gate_proj + L35 up_proj (lowest exp55
  KL-proxy in L33-35 gate/up; exactly matching 100.66M params).
  RMS 46.3%/46.4% (<48% ceiling), SQNR 25.2/23.9 dB, maxDelta 0.158/0.303,
  both fell back to unscaled Dc=1.
- Payload exactly **2.000000 bpw**; effective **2.009067 bpw** incl. scales.
  Sweep 1182.2 s. Overall RMS 31.5% / 46.4% max, SQNR mean 20.41 dB.

## Final comparison (1024-context, 20 WT2 windows)

| model | student PPL | KLD |
|---|---:|---:|
| stock EXL3 | **12.096** | **0.3116** |
| exp56 prog-cap + beam | **14.258** | **0.6029** |
| exp55 capped Dc + guardrail | 14.293 | 0.6012 |
| **exp57 surgical shield** | **14.711** | **0.6221** |
| exp38 uniform 8-D | 18.119 | 0.8955 |

Teacher PPL 10.213.

## Verdict

Surgical shielding is neutral-to-negative end-to-end: shield-module SQNR
gains (+1-2 dB fresh-H) do not reach EXL3's L1 q/k level (27.1/27.4 dB)
and donor damage at L35 offsets them. exp55/exp56 (~14.26-14.29 PPL)
remain the best WELQ full-model results. No CUDA/ROCm kernels written.

Artifacts: `scripts/forensic57.py`, `scripts/sanitize_shield57.py`,
`results/forensic.json`, `results/summary.json`, `results/metrics.jsonl`,
`results/hf_shield57.json`, `work/model_shield57/`.
