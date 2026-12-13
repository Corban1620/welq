# exp_opt9 — Stochastic Thermodynamic Quantiser (STQ)

Continuous annealing replaces all discrete state machines. A 2.00 bpw code is
a learned **product of two 4-D sub-grids of 256 points** (8+8 bits per 8 weights
= 2^16 codewords). Each sub-grid is crystallised by 24–40 annealing steps with
Gaussian thermal perturbations; the energy uses the rotated Hessian 4×4 block
and the cached global-KL sensitivity. Decode is two small LUT lookups
(2×256×4 floats = 8 KiB). No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1))

Annealing schedules tested (exp/lin/log, T0 0.5/1.5/3.0): best held-out SQNR
**10.014 dB** (exp, T0=0.5, 24 steps). This is below the 10.50 dB floor, but
above 2-bit Lloyd-Max (9.30 dB) and roughly equal to E8P (10.00 dB). The
two-4D-product code is the limiting factor — its shaping gain saturates near
10 dB; a single learned 8-D code would need 65,536 stored vectors (2 MiB).

## Full-matrix harness (Hadamard + LDLQ + refit)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| 24 steps, fb=1.0 | 28.421 | 0.001441 | 32.515 | 0.000567 |
| 40 steps, fb=1.15 | 28.820 | 0.001314 | — | — |

Beats E8P marginally (28.190/32.393) but misses QTIP (30.564/34.817) and Gate 0.
Effective bpw 2.0078 including fp16 scales. No fabricated pass; no conversion.
