# exp64 — Runtime-optimized GH-BCD (super-block lazy-G + compact IVF-1024)

## Step 0: exp63 phase profiler (1 pass, ms)

| module | c_star | lookup | delta_J | G update | total |
|---|---:|---:|---:|---:|---:|
| L1 gate (12288x4096) | 149 | **9836** | 1614 | 776 | 12377 |
| L1 down (4096x12288) | 147 | **9723** | 1642 | 2175 | 13693 |

Candidate lookup dominates (~75%); delta_J ~12-13%; G update 6-16%.

Path A check: the codebook in use is the Lloyd-refined centroid set, not
exact lattice points, so the algebraic E8 decoder does not apply. Path B
(compact IVF-1024, Lmax<=96, Top-4 clusters) was implemented instead.

## Mini-ablation (L1 q / L1 down, gamma=0.20, broad H_cal)

| config | L1 q eval/RMS/sec | L1 down eval/RMS/sec |
|---|---|---|
| P3 K32 global | 27.101 / 32.4% / 4.7s | 20.317 / 32.6% / 15.9s |
| P2 K32 local | 26.380 / 34.1% / 2.3s | 19.445 / 34.1% / 11.4s |
| P3 K16 local | 26.333 / 34.0% / 2.2s | 19.282 / 33.9% / 10.8s |
| P3 K32 local | 26.629 / 33.4% / 2.9s | 19.825 / 33.5% / 12.6s |

exp63 references: L1 q 27.535 dB, L1 down 20.673 dB. No config is within
0.15 dB on both modules; P3K32-global is closest (-0.43/-0.36 dB in the
ablation harness, -0.12 dB in Stage 1 below) and was selected.

## Stage 1 (selected config, 9 modules)

| module | iter0 eval | fast BCD eval | RMS | maxDelta | sec |
|---|---:|---:|---:|---:|---:|
| L0 q | 20.973 | 25.457 | 32.5% | 0.205 | 4.3 |
| L1 q | 21.813 | **27.411** | 31.1% | 0.183 | 4.3 |
| L1 k | 22.218 | **27.717** | 31.2% | 0.097 | 1.5 |
| L1 gate | 40.916 | 43.598 | 21.3% | 0.151 | 13.2 |
| L2 gate | 40.575 | 43.974 | 20.8% | 0.575 | 12.8 |
| L3 gate | 36.938 | 39.041 | 22.9% | 0.173 | 12.4 |
| L1 down | 13.912 | 20.553 | 31.5% | 0.371 | 19.2 |
| L2 down | 12.921 | 19.818 | 32.4% | 0.297 | 18.7 |
| L3 down | 12.013 | 16.873 | 31.3% | 0.133 | 18.8 |

## Gate verdict: FAILED on runtime only — Stage 2 not run

- L1 q >= 27.30 dB: **pass** (27.411); L1 k >= 27.60 dB: **pass** (27.717).
- RMS <= 33.5% all modules: **pass** (max 32.5%).
- No regression >0.25 dB vs exp63: **pass** (worst -0.12 dB).
- Runtime <5.0 s/module: **fail** — gates 12.4-13.2 s, downs 18.7-19.2 s
  (q 4.3 s, k 1.5 s pass). Compact IVF + lazy-G gave only ~2.5-3x vs brute
  force, not the required ~10x. The remaining cost is the per-block Python
  loop (512-1536 blocks/pass) plus gather/GEMM launches.
Per protocol Stage 2 was not executed. No CUDA/ROCm kernels written.

Artifacts: `scripts/fastbcd.py`, `scripts/diag64.py`,
`scripts/stage1_64.py`, `results/ablation.json`, `results/stage1.json`.
