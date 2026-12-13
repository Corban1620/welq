# exp_opt25 — Event-Driven Spiking Neural Quantiser (ESNQ)

A 2-element leaky integrate-and-fire membrane integrates 2-bit spike events
(32 bits per 16 weights = 2.00 bpw): v <- decay*v + win*onehot(spike),
w_hat = c*v + d*amp*spike. Leak, spike-response and amplitude parameters are
trained with a surrogate-gradient (soft-threshold) BPTT-style sweep aligned to
Hessian-weighted error and zero-backprop global KL. Decode replays the LIF loop.
No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1))

6.55 dB (200 steps) / 6.28 dB (500 steps) — below the 9.3 dB scalar floor.
The surrogate-trained membrane converges to a weak predictor on i.i.d. data.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| fb=1.0 | 24.823 dB | 0.003300 | 29.068 dB | 0.001254 |
| fb=1.2 | 25.273 dB | 0.002973 | — | — |

Below WELQ 1.0 (28.378 / 32.439) and QTIP (30.564 / 34.817). No target cleared.
As with GRFQ/CRSQ, a small continuous recurrent state alone gives no shaping
gain; the event timing profiles need an entropy-coded sequence constraint.
