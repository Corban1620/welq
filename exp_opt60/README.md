# exp60 — Intra-block L_bb top-K re-ranking (Stage 1)

Exact Ht-weighted re-ranking of Top-K (32/128) E8 candidates inside the
exp55 block-LDLQ loop (cost = Hrr*e^2 + 2*e*S, S from other rows' errors).
K=32 and K=128 give identical results on every module (optimum already in
top-32).

## Stage 1 (H_eval for L1 q/k; H_cal elsewhere)

| module | control SQNR/RMS/maxd | K32 SQNR/RMS/maxd | H_eval SQNR control -> K32 |
|---|---|---|---:|
| L1 q | 20.016 / 32.1% / 0.118 | 20.807 / 35.7% / 0.084 | 19.852 -> **20.631 (+0.78)** |
| L1 k | 20.261 / 32.9% / 0.116 | 21.009 / 36.4% / 0.074 | 20.075 -> **20.794 (+0.72)** |
| L1 gate | 41.072 / 26.9% / 0.154 | 40.576 / 34.1% / 0.119 | — |
| L2 gate | 42.152 / 30.7% / 0.278 | 38.184 / 31.0% / 0.204 | — |
| L3 gate | 39.116 / 27.9% / 0.136 | 33.738 / 32.6% / 0.221 | — |
| L1 down | 12.167 / 34.0% / 0.606 | 16.094 / 40.1% / 0.656 | — |
| L2 down | 12.190 / 33.0% / 0.560 | 15.274 / 37.5% / 0.354 | — |
| L3 down | 12.429 / 31.4% / 0.166 | 15.106 / 37.3% / 0.186 | — |

Diagonal share on H_eval: L1 q 137.7% -> 112.8%, L1 k 159.1% -> 116.7%
(EXL3: 408%/438% diag, i.e. much stronger off-diagonal cancellation).

## Verdict: gate FAILED — Stage 2 not run

Re-ranking gains +0.72/+0.78 dB on L1 q/k H_eval (below the +1.5 dB gate),
worsens raw RMS (32-33% -> stage1 36-40% on q/k/down), and degrades gate
SQNR by 0.5-5.4 dB. Down SQNR improves (+2.7..+3.9 dB) at RMS cost.
No CUDA/ROCm kernels written.

Artifacts: `scripts/diag60.py`, `results/stage1.json`.
