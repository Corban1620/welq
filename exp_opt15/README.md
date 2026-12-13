# exp_opt15 — Fractal Space-Filling Curve Quantiser (FSFQ)

A 16-bit 1-D Peano/Morton curve coordinate is de-interleaved by pure bitwise
AND/XOR/shift into 8 coordinates of 2 bits (4 Lloyd-Max levels per weight).
Encoding is per-coordinate nearest-level assignment; decode is bit de-
interleaving + a 4-entry level table. No recurrent state, no codebook search.

## Gate 0 (i.i.d. N(0,1), 2.00 bpw)

9.27 dB — the 4-level product-grid ceiling, below the 10 dB floor. Bit-exact
Hilbert/Morton round-trip verified. Space-filling curves preserve locality but
do not change the Cartesian product of per-coordinate cells, so distortion is
identical to scalar Lloyd-Max.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| fb=1.0 | 26.908 dB | 0.002040 | 31.131 dB | 0.000779 |
| fb=1.2 | 27.291 dB | 0.001870 | — | — |

Below E8P (28.190 / 32.393) and QTIP (30.564 / 34.817). No gate cleared.
A fractal ordering alone cannot create spherical/trellis shaping; the grid must
itself be shaped (e.g. sphere shell enumeration), which a fixed 4-level product
curve does not provide.
