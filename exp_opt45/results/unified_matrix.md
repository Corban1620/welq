# Deep-horizon sweep exp45-exp48 — unified results

All runs: uniform 2.00 bpw payload (2.0063 incl. fp16 scales), fb=1.0,
alpha=0.0, 1 MB Gosset E8, fresh calibration Hessians, 252 matrices.
Lookahead/beam/stochastic interventions applied to Layers 0-3 only
(the exp41-diagnosed failure zone); exp47 damping scheduled per layer/kind
on all layers. Evaluation: 1024-context, 20 WT2 windows vs cached teacher.

| exp | strategy | RMS mean/max | worst delta (L1/L2/L3 gate) | student PPL | KLD |
|---|---|---:|---:|---:|---:|
| stock EXL3 | trellis (reference) | 29.8% / 33.5% | 0.071 / 0.080 / 0.079 | **12.096** | **0.3116** |
| exp38 | uniform 8-D (reference) | 31.6% / 37.8% | 0.981 / 0.871 / 1.190 | 18.119 | 0.8955 |
| exp45 | 1-block lookahead K=8 (L0-3) | 31.6% / 37.8% | 1.161 / 0.826 / 1.171 | 18.441 | 0.9079 |
| exp46 | beam H=4 B=4 K=4 (L0-3) | 31.6% / 37.8% | 1.037 / 0.938 / 1.229 | **17.179** | **0.8279** |
| exp47 | adaptive Tikhonov damping | 34.4% / 54.0% | 1.006 / 0.790 / 1.105 | 17.799 | 0.8646 |
| exp48 | stochastic Gumbel top-3 (L0-3) | 31.6% / 37.8% | 1.264 / 0.899 / 1.191 | 17.769 | 0.8738 |

Teacher PPL 10.213. Sweep times: exp45 1246.8s, exp46 1277.6s,
exp47 1111.9s, exp48 1231.8s. Chain completed 2026-12-10 02:38 AEST.

## Verdict

- Best track: **exp46 beam search** (17.179 / 0.8279) — a real but modest
  improvement over uniform exp38 (-0.94 PPL, -0.068 KLD). exp47 damping and
  exp48 stochastic relaxation also beat exp38 slightly; exp45 lookahead
  is neutral-to-slightly-worse.
- **No track collapses the L1-L3 gate coordinate spikes** (all remain
  0.79-1.26 vs EXL3 0.07-0.08). The spikes are not cured by lookahead,
  beam search, damping, stochastic selection, refit clamping (exp43),
  or carry clipping (exp44).
- Stock EXL3 (12.096 / 0.3116) remains far ahead of every track. The
  remaining gap is structural (trellis + early-layer shielding + flat RMS),
  not horizon depth.

Artifacts per experiment: `../exp_opt{45,46,47,48}/results/summary.json`,
`metrics.jsonl`, `hf_*.json`; chain log `../exp_opt45/results/chain_status.txt`.
