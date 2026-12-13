# exp_opt41 — Stock EXL3 dequantisation X-ray vs exp38

Method: turboderp EXL3 2.00 bpw weights (`exp_opt1/models/exl3/Qwen3-8B_2.0bpw`)
were reconstructed with the vendor-native `LinearEXL3.get_weight_tensor()`
(pinned commit `ba401909`) for all 252 linear modules — no new quantisation.
Both EXL3 and exp38 weights were scored against identical fresh Hessians
(BF16 forward hooks on calibration sequence `tensor.0`, 512 subsampled rows,
exactly the exp37/38 capture). Caveat: exp38 was *optimised* on essentially
this same Hessian, so H-SQNR here gives exp38 a home-field advantage; EXL3 was
converted against its own calibration (250 rows).

## Aggregates (252 modules)

| metric | stock EXL3 | exp38 8-D |
|---|---:|---:|
| raw RMS error mean / max | **29.8% / 33.5%** | 31.6% / 37.8% |
| modules with RMS > 35% | **0** | 13 |
| H-SQNR mean / min | 18.52 dB / 13.32 dB | **20.18 dB** / 12.20 dB |
| correlation to source (mean) | **0.9548** | 0.9489 |
| max coordinate delta (worst module) | **0.464** | 1.190 |

EXL3 SQNR gain (EXL3 - exp38): mean **-1.67 dB**, median -1.39 dB,
p25 -4.91 dB, p75 +0.67 dB; only 17.5% of modules gain >2 dB.

## Where the trellis actually wins: early layers only

Mean SQNR gain by layer band:

| layers | gain (dB) | EXL3 RMS | exp38 RMS |
|---|---:|---:|---:|
| 0-3 | **+5.88** (100% >3 dB) | 30.1% | 31.6% |
| 4-8 | +1.51 | 29.9% | 30.8% |
| 9-17 | -0.30 | 29.6% | 30.7% |
| 18-26 | -2.52 | 29.9% | 31.3% |
| 27-35 | **-7.30** | 29.8% | 33.4% |

By kind: attention -1.34 dB, gate -1.22 dB, up -1.95 dB, down -3.15 dB
(EXL3 SQNR minus exp38). EXL3 RMS is flat (~29-30%) across every band and
kind, with zero >35% outliers; exp38 RMS drifts up to 33.4% in late layers
with 13 outliers (late q/k/v and L1 gate).

## Top 15 modules by EXL3 SQNR gain

| gain | module | EXL3 SQNR/RMS | exp38 SQNR/RMS |
|---:|---|---:|---:|
| +14.25 dB | L2 gate_proj | 43.15 dB / 0.300 | 28.90 dB / 0.339 |
| +13.56 dB | L1 gate_proj | 42.63 dB / 0.298 | 29.07 dB / 0.364 |
| +13.23 dB | L3 gate_proj | 38.71 dB / 0.294 | 25.48 dB / 0.330 |
| +7.26 dB | L1 k_proj | 27.42 dB / 0.326 | 20.16 dB / 0.323 |
| +7.21 dB | L1 q_proj | 27.14 dB / 0.324 | 19.93 dB / 0.315 |
| +6.01 dB | L1 v_proj | 20.30 dB / 0.323 | 14.30 dB / 0.314 |
| +5.93 dB | L1 up_proj | 23.68 dB / 0.266 | 17.75 dB / 0.303 |
| +5.76 dB | L0 k_proj | 26.34 dB / 0.328 | 20.58 dB / 0.316 |
| +5.62 dB | L2 down_proj | 17.83 dB / 0.219 | 12.21 dB / 0.328 |
| +5.53 dB | L2 up_proj | 40.13 dB / 0.273 | 34.60 dB / 0.296 |
| +5.52 dB | L3 k_proj | 25.07 dB / 0.318 | 19.55 dB / 0.314 |
| +5.51 dB | L0 q_proj | 25.10 dB / 0.327 | 19.59 dB / 0.304 |
| +5.42 dB | L3 q_proj | 24.89 dB / 0.317 | 19.47 dB / 0.309 |
| +5.08 dB | L2 k_proj | 23.31 dB / 0.318 | 18.23 dB / 0.313 |
| +4.96 dB | L1 down_proj | 17.17 dB / 0.231 | 12.20 dB / 0.341 |

All 15 are layers 0-3. Worst exp38 coordinate spikes are also early gates:
L3 gate max delta 1.190 (EXL3 0.079), L1 gate 0.981 (EXL3 0.071),
L2 gate 0.871 (EXL3 0.080).

## Verdict: Scenario B, with calibration overfit on top

Not a uniform trellis gain. EXL3 (a) keeps raw RMS flat at ~29.8% with no
outliers and no coordinate spikes, and (b) shields early layers (0-8)
structurally, most extremely gate_proj L1-L3 (+13-14 dB). Meanwhile exp38's
late-layer SQNR "wins" (-7.3 dB band gap) are calibration-Hessian artefacts:
exp38 was LDLQ-optimised against this same 512-row Hessian and parks error in
its near-null directions, which is exactly why its H-SQNR reads higher while
its true PPL is worse (18.119 vs 12.096). The trellis advantage that matters
for PPL is early-layer/outlier shielding plus flat RMS — not average
calibration SQNR.

Artifacts: `scripts/profile_exl3.py`, `results/metrics_comparison.jsonl`
(252 modules, EXL3 + exp38 + deltas), `results/summary.json`.
