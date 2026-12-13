# exp_opt16 — Block-Sparse Residual Overlay (BSRO)

Per 16 weights: 24-bit base (8 x 2-bit Lloyd + 8 x 1-bit sign = 1.50 bpw) plus
an 8-bit combinatorial overlay (4-bit outlier position + 1-bit sign + 3-bit
magnitude) = 0.50 bpw. Total 16 bits / 16 weights = 2.00 bpw exactly.
Decode is scalar dequant + one sparse correction; packed bitstream round-trip
verified bit-exact inside the harness. No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1))

7.41 dB at best magnitude scale — well below the 10 dB floor. The 1-bit half of
the base contributes most of the distortion; trapping a single outlier cannot
repair 8 coarsely quantised coordinates.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| fb=1.0 | 25.233 dB | 0.003005 | 29.438 dB | 0.001150 |
| fb=1.2 | 25.687 dB | 0.002706 | — | — |

Below E8P (28.190 / 32.393) and QTIP (30.564 / 34.817). No gate cleared.
A 0.5 bpw overlay can only correct one coordinate per 16; the base must itself
be near 2 bpw quality before sparse outliers are worth trapping.
