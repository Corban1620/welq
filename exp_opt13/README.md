# exp_opt13 — Tensor Network Quantiser (TNQ)

Finite Matrix Product State with physical index = 2-bit symbol (dim 4) and
continuous virtual bond chi=4/8. Core tensors A[c] (chi×chi) carry high-order
memory: h_{t+1}=A[c_t] h_t, output C h_t. ALS/DMRG-style sweeps optimise the
cores with ridge least squares on contracted bond states, then re-quantise the
residual. Decode replays the tensor contraction. No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1))

9.247 dB for chi=4 and chi=8, 4 or 10 sweeps — identical to 2-bit Lloyd-Max
(9.30 dB). The MPS bond carries no predictive information on a memoryless source.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| fb=1.0 | 26.908 dB | 0.002040 | 31.131 dB | 0.000779 |
| fb=1.2 | 27.291 dB | 0.001870 | — | — |

Below E8P (28.190 / 32.393) and QTIP (30.564 / 34.817). No gate cleared.
Diagnosis: an ALS-trained low-bond MPS predicitve filter reduces to a scalar
quantiser on i.i.d. data and cannot add sequence shaping on real weights once
the Hadamard transform has decorrelated the columns; global-KL weighting and
over-unity feedback give +0.38 dB on L0, not the ~4 dB needed.
