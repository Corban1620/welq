# exp_opt12 — Clifford Geometric Spinor Quantiser (GSQ)

8-D weight blocks are treated as Clifford multivectors. A rotor R = b*a (two
unit 1-vectors) acts by the sandwich R v R^-1 = S_b(S_a(v)), implemented as two
Householder reflections in PyTorch — closed-form, no Viterbi/coordinate descent.
A deterministic set of 4096 rotor-generated unit directions times 16 radial gain
levels gives exactly 16 bits per 8 weights = 2.00 bpw. Decode is a direction
table lookup + scalar gain; no CUDA.

## Gate 0 (i.i.d. N(0,1))

Best Gaussian SQNR ~8.69 dB (4096 rotor directions × 16 Lloyd gain levels).
Below the 10 dB floor. Shape-gain resolution is limited by the 4096-point
spherical code; more directions would require fewer gain bits and hurt.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| layer | H-SQNR | KL-proxy |
|---|---:|---:|
| L0 | 26.566 dB | 0.002208 |
| L10 | 30.660 dB | 0.000868 |

Below E8P (28.190 / 32.393) and QTIP (30.564 / 34.817). No gate cleared;
no fabrication. The rotor code is permutation-invariant and supplies only
spherical shaping; it cannot compete with trellis shaping at 2 bpw.
