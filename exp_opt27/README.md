# exp_opt27 — Wavelet Phase-Space Coding (WPSC)

Two-level orthonormal Haar DWT on 128-weight row blocks; Lloyd-Max quantizers
per sub-band with an exact 256-bit budget (32 coarse + 32 detail-1 + 64 detail-2
coefficients × 2 bits = 2.00 bpw). Alternative allocation (4,2,1) also uses 256
bits. Decode is inverse lifting + dequantisation. No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1))

Uniform (2,2,2): 9.292 dB — scalar ceiling (orthogonal wavelet preserves MSE).
Non-uniform (4,2,1): 6.704 dB — giving coarse coefficients more bits while
crushing details hurts on a flat spectrum. (3,2,2) = 288 bits is over budget and
was rejected by the bit accounting.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| alloc | layer | H-SQNR | KL-proxy |
|---|---|---:|---:|
| (2,2,2) | L0 | 25.158 dB | 0.003056 |
| (2,2,2) | L10 | 28.599 dB | 0.001395 |
| (4,2,1) | L0 | 21.439 dB | 0.007182 |
| (2,2,2), fb=1.2 | L0 | 25.388 dB | 0.002900 |

Below WELQ 1.0 (28.378 / 32.439) and QTIP. No target cleared. The
Hadamard-regularised coefficients are spectrally flat, so wavelet sub-bands
carry no exploitable energy concentration; non-uniform allocation only wastes
bits. Orthogonal wavelets cannot add shaping to a 2-bit alphabet.
