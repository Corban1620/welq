# exp_opt17 — 2D Matrix-Product Fused Bit-Plane (MP-FBP)

Two binary matrices B0/B1 form a 2-bit index per weight; B1 is initialised by a
2D spatial XOR fusion of B0, then both planes are optimised by parallel 2D
coordinate sweeps against the Hessian-weighted error and global-KL sensitivity.
Decode is boolean unpacking + a 4-level table. No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1), exact 2.00 bpw)

- With fusion enforced (lam>0): 6.73 dB — the XOR-fusion constraint couples
  neighbouring coordinates and traps coordinate descent in poor local minima.
- Unconstrained (-selection after the sweeps): 9.29 dB — exactly scalar 4-level
  Lloyd-Max.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| fb=1.0 | 26.904 dB | 0.002041 | 31.134 dB | 0.000779 |
| fb=1.2 | 27.301 dB | 0.001864 | — | — |

Below E8P (28.190 / 32.393) and QTIP (30.564 / 34.817). No gate cleared.
A binary fusion mask is a *constraint* on the codebook, not extra shaping: it
reduces the 2-bit code space and costs 2.6 dB on Gaussians. Dropping it leaves a
plain 4-level scalar quantiser. 2D parallelism changes speed, not distortion.
