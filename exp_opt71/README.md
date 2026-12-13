# exp71 — exp70 schedule ported onto exp66 fast kernel (Stage 1 only)

## Step 0 root-cause audit (exp70 7-9x slowdown)

1-pass totals: L1 gate v66 1.82s vs v70 10.42s (5.7x);
L1 down v66 1.64s vs v70 20.95s (12.8x). Setup components are negligible
in both: permute 0.5ms (gate) / 4.9ms (down), batched inv 1.1/2.9ms,
G init 32/62ms. The slowdown is in-loop: exp70 materialises fp32
delta_c [M,K,8] and evaluates delta_J with a batched einsum per block,
plus fp32 candidate gathers — whereas exp66 scores candidates with the
scalar q_all lookup + one tiny dot product and never materialises delta.
Per-pass Hreg rebuild/permute in exp70 adds only ~40-70ms/pass and is
not the cause. Fix: keep exp66 kernel, change only diagonal of Hreg
per pass (no re-permute/rebuild).

## Stage 1 (selected schedule 3G1L_P322 on exp66 kernel, annealed gamma)

| module | iter0 eval | BCD eval | RMS | maxDelta | BCD sec | trig |
|---|---:|---:|---:|---:|---:|---|
| L0 q | 20.973 | 25.667 | 31.8% | 0.171 | 1.9 | — |
| L1 q | 21.813 | **27.774** | 30.9% | 0.111 | 1.9 | — |
| L1 k | 22.218 | **28.087** | 31.0% | 0.091 | 1.0 | — |
| L1 gate | 40.916 | 44.153 | 21.8% | 0.151 | 5.3 | — |
| L2 gate | 40.575 | 44.687 | 21.4% | 0.575 | 5.3 | — |
| L3 gate | 36.938 | 39.493 | 23.3% | 0.173 | 5.3 | — |
| L1 down | 13.912 | 21.157 | 32.4% | 0.371 | 6.0 | proactive×1 |
| L2 down | 12.921 | 20.457 | 33.1% | 0.211 | 6.0 | proactive×1 |
| L3 down | 12.013 | 17.234 | 33.0% | 0.176 | 6.0 | — |
| L16 o | 12.819 | 14.330 | 29.5% | 0.106 | 1.9 | — |
| L7 up | 12.673 | 14.286 | 27.4% | 0.119 | 5.3 | — |
| L16 gate | 17.790 | 19.274 | 29.3% | 0.123 | 5.3 | — |
| L23 down | 13.683 | 15.263 | 29.3% | 0.087 | 6.0 | — |

EXL3 H_eval references: L1 q 27.099, L1 k 27.358, L1 down 19.355,
L16 o 14.062, L23 down 14.405 dB — exp71 BCD beats EXL3 on all 13.

## Gate verdict: FAILED on runtime only — Stage 2 not run

- L1 q >=27.60: pass (27.774); L1 k >=27.90: pass (28.087).
- L1 down >=20.80: pass (21.157); no regression >0.40 vs exp69: pass
  (worst -0.27 dB L1 gate).
- RMS <=33.5% all modules: pass (max 33.1%).
- BCD <5.0s every module: **fail** — gates/up 5.3s, downs 6.0s
  (q 1.9s, k 1.0s, o 1.9s pass). The 5.0-5.3s Pass-4 safety clause does
  not cover downs at 6.0s. Per protocol Stage 2 was not executed.
No CUDA/ROCm kernels written.

Artifacts: `scripts/fastbcd71.py`, `scripts/stage1_71.py`,
`results/stage1.json`.
