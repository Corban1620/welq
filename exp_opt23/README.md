# exp_opt23 — Stochastic Vector-Quantised Diffusion Coding (SVQDC)

16-D blocks reconstructed by four inline reverse-diffusion steps
v <- alpha*v + beta*Score_k, with 8 bits per step (32 bits / 16 weights =
2.00 bpw), score tables 4*256*16 floats = 64 KB, and a deterministic
register-seeded initial state from the block index. Score tables trained by
alternating nearest-score assignment and least-squares centroid updates.
No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1))

7.12 dB held-out (alpha=0.8, beta=1.2) — well below the 10 dB floor. The
recurrence shrinks earlier stages, wasting most of the 32-bit payload; alpha=0
collapses to a single score step because the random seeded state dominates.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| fb=1.0 | 23.899 dB | 0.004087 | 27.895 dB | 0.001642 |
| fb=1.2 | 24.376 dB | 0.003659 | — | — |

Below WELQ 1.0 (28.378 / 32.439) and QTIP (30.564 / 34.817). No target cleared.
The micro-diffusion dynamics act as a lossy residual stack that discards earlier
guidance; without learned per-step step matrices and a zero initial state, the
generative framing adds no shaping.
