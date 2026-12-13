# exp_opt11 — Topological Graph-Network Quantiser (TGNQ)

Graph affinity from off-diagonal activation covariance in H; vectorised Prim MST
and nearest-neighbour path routing; physical permutation of the input channels;
closed-form E8P + block-LDLQ + refit along the routed sequence. No CUDA, no conversion.

## Full-matrix results (2.0078 bpw)

| routing | L0 (fb=1.0) | L0 (fb=1.15) | L10 (fb=1.0) | L10 (fb=1.15) |
|---|---:|---:|---:|---:|
| global NN path | 21.313 | 21.190 | 22.129 | 22.296 |
| global MST path | 20.689 | 20.526 | 22.585 | 22.639 |
| **block-local NN (128)** | 28.227 | **28.579** | 32.385 | 32.859 |
| block-local MST (128) | 28.172 | 28.528 | 32.334 | 32.815 |
| identity (E8P baseline) | 28.190 | 28.536 | 32.393 | 32.867 |

## Verdict

Global topological routes destroy the 128-wide Hadamard incoherence structure:
~21–22 dB, a 6–7 dB collapse. Restricting routing to within each Hadamard block
restores the E8P baseline but yields at most +0.04 dB on L0 and −0.01 dB on L10
with fb=1.15 — within noise. QTIP (30.564 / 34.817) is not challenged.

Diagnosis: the Hessian's cross-channel affinity is already decorrelated by the
randomised Hadamard transform that EXL3/E8P rely on; a permutation can only help
if the codebook itself is permutation-sensitive (trellis/CA), which closed-form
E8P is not. Graph routing therefore cannot add shaping to a permutation-invariant
lattice code. Full data: `exp_opt3/results/tgnq.json`.
