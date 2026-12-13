# exp_opt26 — p-Adic Volumetric Tree Quantiser (pVTQ)

For p=2, each of 16 weights is a depth-2 branch node; its two binary valuation
digits select one of four Lloyd-trained leaf levels. 16*2 = 32 bits per 16
weights = 2.00 bpw. The whole leaf tree is 16*4 floats = 64 floats (256 bytes).
Decode is modular digit extraction + leaf readout, bit-exact. No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1))

9.296 dB held-out — the 2-bit Lloyd-Max ceiling. The p-adic tree is a
hierarchical indexing of a 4-level alphabet, not a shaped code.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| fb=1.0 | 27.542 dB | 0.001764 | 31.624 dB | 0.000696 |
| fb=1.2 | 27.974 dB | 0.001599 | — | — |

Below WELQ 1.0 (28.378 / 32.439) and QTIP (30.564 / 34.817). No target cleared.
The non-Archimedean valuation hierarchy changes how digits are indexed but not
the Euclidean distortion of the leaf alphabet; p-adic proximity is the wrong
metric for Gaussian weight error.
