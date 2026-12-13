# exp_opt20 — Wavefront-Permuted Bit-Slicing (WPBS)

32x32 weight tiles map one row per RDNA4 wavefront lane. Two binary planes give
exactly 2 bits/weight. An alternating sweep optimises each plane along the rows,
then transposes the tile (simulated wave shuffle) and optimises along columns;
the energy uses Hessian row weights and the zero-backprop global-KL sensitivity.
Decode is a 4-level table lookup. No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1))

9.292 dB — exactly the 2-bit Lloyd-Max ceiling, with bit-exact packed decode.
The intersecting row/column bit-plane sweeps add no shaping on i.i.d. data.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| fb=1.0 | 26.586 dB | 0.002197 | 30.681 dB | 0.000864 |
| fb=1.2 | 26.944 dB | 0.002024 | — | — |

Below WELQ 1.0 (28.378 / 32.439) and QTIP (30.564 / 34.817). No target cleared.
A 2-bit binary-plane code is a memoryless scalar code; row/column transposition
reorders the optimisation but does not create the long-range sequence shaping
that trellis methods use to exceed the scalar ceiling.
