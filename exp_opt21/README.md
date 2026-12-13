# exp_opt21 — Clifford-Fourier Holographic Quantiser (CFHQ)

32x32 wave tiles are projected by a 2-D Clifford/Hadamard geometric transform
into a frequency-phase spectrum; two binary phase-interference planes store
exactly 2 bits per spectral coefficient. A parallel bitwise sweep minimizes the
Hessian/KL-weighted error, with an exact nearest-of-4 phase matching step.
Decode is inverse geometric transform of the 4-level mask. No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1), 2.00 bpw)

9.286 dB — the 2-bit Lloyd-Max ceiling with bit-exact round-trip; the geometric
transform is orthogonal, so it permutes distortion but does not add shaping.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| fb=1.0 | 26.548 dB | 0.002221 | 30.591 dB | 0.000884 |
| fb=1.2 | 26.921 dB | 0.002039 | — | — |

Below WELQ 1.0 (28.378 / 32.439) and QTIP (30.564 / 34.817). No target cleared.
A fixed orthogonal spectral transform with a 2-bit coefficient alphabet remains
a memoryless quantiser; "holographic" phase storage cannot exceed the scalar
shaping ceiling without entropy-coded sequence constraints.
