# exp68 — Root-cause forensics (exp66 vs EXL3) + 3 prototypes

## A.1 Layer-band gap map (EXL3 - exp66 SQNR dB; RMS delta pts)

| band | gate | up | o | down |
|---|---|---|---|---|
| L0-3 | -0.38 / -6.1 | +1.11 / -1.4 | +0.89 / +2.0 | **+2.51 / +6.2** |
| L4-11 | +0.34 / +0.7 | +0.56 / +1.6 | +1.54 / +3.4 | +1.04 / +1.7 |
| L12-23 | +1.21 / +3.6 | +1.18 / +3.5 | +1.54 / +1.4 | +1.82 / +2.3 |
| L24-35 | +0.75 / +2.8 | +0.72 / +2.8 | +0.79 / +1.3 | +1.72 / +3.0 |

Top-15 gaps are dominated by down_proj (L1 +2.98, L2 +2.97 fb, L23 +2.64,
L25 +2.39, L24 +2.34...). exp66 wins early gates (-0.38 dB, -6.1 RMS pts).

**L1 down discrepancy explained:** exp66 Stage 1 (exp63) reported 20.673 dB
on H_eval for the BCD-from-broad-iter0 variant, while exp67/68 measure the
final exp66 model at 16.37 dB on H_eval. Stage 2 used subsampled broad
H_cal (2048 rows) + Dc-scaled iter0 with guardrail, not the full-token
broad iter0 of Stage 1; L1 down also did not trigger gamma=0.50 fallback
in Stage 2 (fb05=False) — the difference is H_cal subsampling + iter0
path, not a fallback artifact.

## A.2 Norm structure (why EXL3 beats the floor on L1 down)

L1 down W: row-norm CV 0.174 (max/median 10.1), col CV 0.776 (max/med 5.3) —
strongly non-iid. exp66 error: top-1% cols 6.75% of ||E||^2, top-10% cols
30.4%; EXL3: 8.29% / 42.4% (more concentrated, yet lower total). EXL3 RMS
23.1% vs exp66 33.2%; after per-row norm matching both unchanged
(33.5% vs 23.2%) — EXL3's win is genuine per-coordinate accuracy on the
outlier columns, via scaled-Hessian trellis placement, not norm cosmetics.
L16 o / L7 up / L0 gate (worst gate by gap): near-iid norms (CV 0.04-0.15),
errors diffuse (top-1% rows ~1-2%).

## A.3 Gaussian floor audit

Pure N(0,1) 4096x4096, H=I, RTN with refined C: **SQNR 10.354 dB, RMS 30.36%**
(theoretical 8-D optimum ~10.7 dB / 29.2% — codebook is near-optimal for iid
input; scipy chi8 quantiles unavailable in venv). C norms: min0.31 p10 2.20
p50 3.04 p90 4.05 p99 4.99 max7.98. Regularised L1down groups: p99 norm6.06,
3.75% exceed C p99, 0.11% exceed C max (mild saturation); L16o: 1.05% / 0%.

## A.4 Cross-layer drift ||Xq-Xfp||/||Xfp|| (20 WT2 windows)

| layer | exp66 | EXL3 |
|---|---:|---:|
| L0 | 0.188 | 0.139 |
| L3 | 0.200 | 0.151 |
| L7 | 0.239 | 0.354 |
| L15 | 0.246 | 0.354 |
| L23 | 0.585 | 0.574 |
| L31 | 0.439 | 0.420 |
| L35 | 0.296 | 0.289 |

Drift is comparable overall (exp66 lower mid-network, higher early);
PPL gap is not explained by drift magnitude alone.

## B.1 Prototype 1 — annealed / smooth gamma (from exp55 iter0, BCD)

Annealed A [0.40,0.20,0.10,0.05] P4 best on q/k/gate/down/o/up tested:
L1 q 27.897 (vs fixed g0.2/P3 27.447), L1 k 27.848, L1 gate 44.386,
L1 down 21.379. Smooth guarded schedule degenerates to gamma=0.15 first
step on all modules (RMS<=34.5% at 0.15): q 27.441, down 20.836.
No gamma=0.50 cliff needed anywhere in prototypes.

## B.2 Prototype 2 — Dr pre-scaling wins on L1 down

| variant (L1 down) | SQNR | RMS | maxDelta |
|---|---:|---:|---:|
| control annealed | 21.379 | 35.0% | 0.371 |
| 2a right-only RHT | 20.008 | 35.6% | 2.390 |
| **2b Dr + two-sided** | **22.263** | **26.6%** | 0.388 |

Dr (pre-Hadamard per-row RMS scaling stored in place of post-Hadamard su)
is the only variant that beats control on L1 down SQNR and RMS jointly.

## B.3 Prototype 3 — sequential asymmetric compensation (L0-L3 only, rest FP16)

| model (only L0-L3 quantized) | PPL | KLD |
|---|---:|---:|
| FP16 teacher reference | 10.213 | 0 |
| EXL3 L0-L3 | **10.161** | **0.0128** |
| exp66 L0-L3 | 10.295 | 0.0195 |
| asym sequential L0-L3 | 10.332 | 0.0333 |

Asymmetric compensation (with exp66-drift X_quant proxy, layer-sequential)
does not beat plain exp66 on the 4-layer slice. Note: X_quant was captured
from the exp66 model rather than re-captured after each asym layer
(device-residency constraint), an approximation to true sequential capture.

## Verdict

Residual gap is broad-based: EXL3 ahead +0.3..+2.5 dB per band/family on
H_eval, largest on down_proj. Transferable wins: annealed gamma (B.1)
and Dr pre-scaling (B.2, L1 down +0.9 dB / -8.4 RMS pts vs control).
Asymmetric compensation (B.3) does not help. No full Stage 2 run performed
(diagnostic-only per protocol). No CUDA/ROCm kernels written.

Artifacts: `scripts/partA68b.py`, `scripts/fix_gate_up.py`, `scripts/fix2.py`,
`scripts/partA68c.py`, `scripts/partB68.py`, `scripts/proto3b_68.py`,
`scripts/fastbcd68.py`, `results/gapmap.jsonl`, `results/partA.json`,
`results/partA34.json`, `results/partB.json`, `results/proto3.json`.
