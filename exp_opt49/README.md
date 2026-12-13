# exp49 — Joint Tensor-Block Quantiser (JTBQ)

No LDLQ, no Cholesky, no carry, no lookahead. Regularised weights are sliced
into 16x16 tiles; inside each tile the E8 indices are optimised by parallel
coordinate descent against the block-diagonal rotated Hessian
(`Q[r,:] = X[r,:] + (sum_{s!=r} H_rs E[s,:]) / H_rr`, snapped to nearest E8
codeword, 4 sweeps). Standard inverse-Hadamard/scale + refit finish.

## Results (full q_proj matrices, engine-orientation H-SQNR with case.H)

| layer | plain nearest (no coupling) | JTBQ sweeps=4 | JTBQ sweeps=8 | LDLQ control (exp38 engine) |
|---|---:|---:|---:|---:|
| L0 q_proj | 14.375 dB | 18.202 dB | 18.207 dB | **30.913 dB** |
| L10 q_proj | 11.922 dB | 15.738 dB | 15.745 dB | **31.042 dB** |

Raw RMS: L0 plain 38.8% -> JTBQ 34.1% (LDLQ 33.8%);
L10 plain 38.6% -> JTBQ 35.7% (LDLQ 33.1%).
Max coordinate delta: L0 0.190 -> **0.111** (LDLQ 0.095);
L10 0.216 -> **0.087** (LDLQ 0.088). Sweeps=8 == sweeps=4 (converged).

Note: `B3.score` on HF-transposed weights compresses all methods to
~9 dB (orientation mismatch); the engine-orientation SQNR above is the
apples-to-apples comparison and puts the LDLQ control at the historical
~30.5-31 dB screening level.

## Verdict

JTBQ is genuinely spike-free (max delta <=0.111, better than plain nearest
and matching LDLQ on L10) and beats plain nearest by +3.8 dB (L0) / +3.8 dB
(L10) — but it trails the LDLQ control by **12.7 dB (L0) / 15.3 dB (L10)**.
The block-diagonal tile approximation (ignoring cross-tile Hessian coupling
and sequential LDL error feedback) forfeits most of LDLQ's gain. It does
not challenge the 30.564 dB trellis target. No full-model PPL was run
(protocol scoped this experiment to L0/L10 SQNR). No CUDA/ROCm written.

Artifacts: `scripts/jtbq.py`, `results/jtbq.json`,
`results/engine_scores.json`.
