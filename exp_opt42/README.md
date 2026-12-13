# exp42 — WELQ-Shield 1.0 (early-layer shielding + Hessian damping)

Interventions on the sanitised harness (`fb=1.0`, `alpha=0.0`):
- Layers 0-3: **2.50 bpw** (8-D Gosset + 4-bit residual), Hessian damping
  5% of mean diagonal before block-LDL factorisation.
- Layers 4-26: **2.00 bpw** (8-D Gosset), standard 2.5% damping.
- Layers 27-35: **1.50 bpw** (4 x 64 4-D sub-lattices), standard damping.

Payload **1.930556 bpw**, **1.936840 bpw** incl. fp16 scales (<=2.00).
Sweep **918.9 s**, 252 matrices. Eval: 1024-context, 20 WT2 windows.

## Final comparison

| model | raw RMS mean/max | H-SQNR mean | student PPL | KLD |
|---|---:|---:|---:|---:|
| stock EXL3 2.00 bpw | 29.8% / 33.5% | 18.52 dB* | **12.096** | **0.3116** |
| exp38 uniform 8-D | 31.6% / 37.8% | 20.18 dB* | **18.119** | **0.8955** |
| **exp42 Shield 1.0** | 34.7% / 54.4% | 19.30 dB | **20.048** | **0.9681** |

*H-SQNR on fresh calibration Hessians (exp41); not comparable across
calibrations. Teacher PPL 10.213.

## By tier

| tier | n | RMS mean/max | SQNR mean | max-delta mean/max |
|---|---:|---:|---:|---:|
| shield L0-3 (2.50) | 28 | 26.9% / 30.1% | 19.17 dB | 0.228 / 1.090 |
| middle L4-26 (2.00) | 161 | 30.9% / 32.9% | 18.56 dB | 0.091 / 0.299 |
| donor L27-35 (1.50) | 63 | 47.9% / 54.4% | 21.28 dB | 0.181 / 1.268 |

## Verdict

Shielding works locally but loses end-to-end:
- Early RMS improves (e.g. L1 gate 36.4% -> 30.1%, L3 gate 33.0% -> 27.8%)
  and stays under the 35% ceiling in L0-3 — but the 1.190 coordinate spike
  barely moves (L3 gate max delta 1.19 -> 1.09; EXL3 is 0.079).
  The spikes survive 5% LDL damping, pointing at the fp16 scale refit solve
  as the amplifier, not the LDL feedback.
- All 63 donor modules exceed 35% RMS (mean 47.9%) at 1.50 bpw — the ceiling
  is unattainable in the donor tier with a 4-Dx64 codebook.
- Net PPL/KLD (20.048 / 0.9681) are worse than uniform exp38 (18.119 / 0.8955):
  donor damage outweighs early-layer gains. No gate passed; WELQ-Shield 1.0
  is not an improvement. No CUDA/ROCm kernel written, no conversion started.

Artifacts: `scripts/sanitize_shield.py`, `results/allocation.json`,
`results/summary.json`, `results/metrics.jsonl`, `results/hf_shield.json`,
`work/model_shield/`.
