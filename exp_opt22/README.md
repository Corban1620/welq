# exp_opt22 — Cellular Resonant Soliton Quantiser (CRSQ)

Each row is a discrete nonlinear Sine-Gordon-like wave medium with a 2-element
continuous register. A 2-bit payload injects a localised soliton impulse;
h += a*sin(b*h) + c*v accumulates phase context, w_hat = d*h + e*v. Parameters
and a 4-level impulse alphabet are trained by a temperature-annealed
differentiable PyTorch sweep with zero-backprop KL weighting; decode replays the
same nonlinear loop. No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1), 2.00 bpw)

9.137 dB (500 training steps) — below the 2-bit Lloyd-Max floor (9.30 dB).
The nonlinear soliton state adds no shaping on a memoryless Gaussian source.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| fb=1.0 | 27.530 dB | 0.001769 | 31.689 dB | 0.000686 |
| fb=1.2 | 27.908 dB | 0.001623 | — | — |

Below WELQ 1.0 (28.378 / 32.439) and QTIP (30.564 / 34.817). No target cleared.
The learned wave converges to the alphabet-only solution (as with GRFQ/SSMQ):
nonlinear recurrence alone cannot create sequence shaping without an
entropy-coded constraint on the impulse stream.
