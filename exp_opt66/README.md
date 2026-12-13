# exp66 — Exact S_sim=1 direct-q_all multi-probe packed IVF GH-BCD

128-window H_cal, gamma=0.20, exp55 iter0 init, super-block lazy G (S=32),
balanced IVF (Nc=1024 cap72 / Nc=2048 cap40), scalar q_all scoring with
exact fp32 monotonicity guard, S_sim=1 guaranteed Gauss-Seidel.

## Step 0 profiler (exp64, 1 pass ms): lookup 1665-1712ms dominates;
delta_J ~1550ms, G-tile ~100ms, flush 35-108ms, c_star ~130-160ms.

## Recall sanity (10k L1q vectors, exact-NN containment)
Nc1024: P2 63.2% / P3 74.0% / P4 80.4%. Nc2048: P3 71.2% / P4 77.8% / P5 82.4%.
(Top-1 containment is modest; delta_J re-ranking over probed clusters +
neighbor graph recovers most accuracy — see ablation.)

## Mini-ablation (selected Nc1024/P3/3G: fastest qualifying)

| module | exp63 brute | exp64 fast | exp66 Nc1024P3_3G |
|---|---:|---:|---:|
| L1 q eval SQNR | 27.535 | 27.411 | **27.453** |
| L1 gate eval | 43.669 | 43.598 | **43.614** |
| L1 down eval | 20.673 | 20.553 | **20.900** |

Stage 1 (9 modules, selected config): L1 q 27.453 dB RMS31.1% 1.5s;
L1 k 27.761 dB RMS31.2% 0.7s; gates 39.06-44.00 dB RMS20.8-22.9%;
downs 17.14-20.90 dB RMS30.0-33.2%; max BCD time 4.9s. All gate legs pass.

## Stage 2 full sweep (252 matrices)

Wall clock: capture 64.5s + iter0 1179.1s + BCD 806.9s = 2210.2s total.
Gamma=0.50 fallback triggered on 38 modules. Effective **2.009341 bpw**.
RMS mean/max **31.5% / 35.0%**, zero modules >35%. H-SQNR (broad H_cal)
mean 23.44 dB, KL-proxy mean 0.00677.
L1-L3 gate: RMS 21.6/21.3/23.3%, SQNR 44.29/45.16/40.85 dB, maxDelta
0.188/0.383/0.150. L1-L3 down: RMS 33.2/30.4/30.0%, SQNR 31.50/28.06/25.21 dB.
Worst modules by SQNR are mid-layer o_proj (17.1-17.8 dB).

## Final comparison (1024-context, 20 WT2 windows; teacher PPL 10.213)

| model | student PPL | KLD nats/tok |
|---|---:|---:|
| stock EXL3 | **12.096** | **0.3116** |
| **exp66 IVF GH-BCD** | **12.555** | **0.3972** |
| exp56 prog-cap + beam | 14.258 | 0.6029 |
| exp55 capped Dc | 14.293 | 0.6012 |
| exp38 uniform 8-D | 18.119 | 0.8955 |

exp66 closes most of the remaining gap: +0.46 PPL / +0.086 KLD vs stock,
-12% PPL vs exp55. Note Stage 2 broad H used 2048 subsampled rows/module
(128 windows x 16 rows) vs Stage 1 full-token grams.

Artifacts: `scripts/fastbcd66.py`, `scripts/diag66.py`,
`scripts/stage2_66.py`, `results/diag66.json`, `results/summary.json`,
`results/metrics.jsonl`, `results/hf_v66.json`, `work/model_v66/`.
