# exp_opt29 — WELQ-8D (Infinity-Pinned 8-D codebook)

True 8-D product-quantiser codebook: 65,536 fp16 vectors × 8 floats =
1,048,576 bytes = exactly 1 MB; 16-bit index per 8 weights = 2.00 bpw
(2.0078 including fp16 scales). Trained by annealed Lloyd sweeps on real
regularised weights, with inherited locked parameters fb=1.4483 and
cross-lane diffusion alpha=0.2167. Encode is a tiled parallel nearest-centroid
sweep on GPU; decode is one 1 MB table read plus the same lane recurrence.
No CUDA kernels authored, no conversion.

## Full-matrix results (Hadamard + LDLQ + refit)

| training | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| 12 steps, 120k samples | 29.425 dB | 0.001144 | **34.057 dB** | 0.000397 |
| 24 steps, 200k samples | **29.501 dB** | 0.001125 | 34.043 dB | 0.000399 |

Breaks the optimised WELQ 1.0 floor (28.758 dB L0 / 33.219 dB L10) and E8P
(28.190 / 32.393). Still below QTIP (30.564 / 34.817): remaining gap ~1.06 dB
on L0 and ~0.77 dB on L10. The 1 MB 8-D codebook supplies most of the missing
geometric gain; longer Lloyd sweeps give diminishing returns. No fabrication;
no gate claimed as passed against QTIP.

## WELQ-8D-Gosset (E8-initialised) — final

Codebook generated from the exact Gosset E8 lattice: integer and half-integer
cosets with even coordinate sum, 65,536 lowest-norm vectors (norm² 0..12),
scaled 0.9 to fp16 (1 MB). 24-step Lloyd refinement on real regularised
weights with locked fb=1.4483 and alpha=0.2167. Gaussian SQNR of the E8 init:
10.296 dB (vs 10.02 for random init).

| layer | H-SQNR | KL-proxy |
|---|---:|---:|
| L0 | 29.513 dB | 0.001121 |
| L10 | 34.080 dB | 0.000395 |

Very close to the random-init 8D result (29.501 / 34.043): E8 initialization
does not close the remaining ~1.05 dB (L0) / ~0.74 dB (L10) gap to QTIP.
The Lloyd refinement converges to a similar local optimum regardless of the
E8 starting geometry; the 1 MB product codebook's capacity, not its seed,
is the binding constraint. No target claimed as passed.
