# exp_opt18 — Wavefront-Entangled Lattice Quantiser (WELQ)

12D was not tile-divisible, so the product lattice uses **4 x 4D sub-lattices of
256 points** = 16 bits per 16 weights = 2.00 bpw. Table = 4*256*4 floats =
16 KB (well under the 64 KB Infinity-Cache target). Wavefront state passing is
simulated by a Hillis–Steele prefix-XOR scan across 32-lane groups, XORed into
the sub-lattice indices; the differential inverse makes decode bit-exact with
zero extra stored bits. PyTorch only; no CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1))

Held-out **10.02 dB** (train 10.36) after 30 annealing steps. Marginally above
10 dB, but below the 10.5 dB target. The four 4-D product grids cap shaping near
10 dB, as with the earlier STQ experiment.

## Full-matrix harness (Hadamard + LDLQ + refit, 2.0078 bpw)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| fb=1.0 | 28.378 dB | 0.001454 | 32.439 dB | 0.000577 |
| fb=1.2 | 28.831 dB | 0.001312 | — | — |

Marginally above E8P (28.190 / 32.393) but below QTIP (30.564 / 34.817).
No target cleared at the 30.564 dB level. Bugs fixed during development:
non-invertible wave XOR, aliased in-place scan, and an uninitialised 4th
sub-grid; after fixes the packed round-trip is bit-exact.

## WELQ 2.0 (16D Barnes-Wall) — final result

True 16D Construction-A BW16 code: RM(1,4) parity (5x16 generator, 11x16
parity-check), 2048-entry min-weight syndrome table, 32 base-4 residues per
16 weights = exactly 2.00 bpw. No 4D sub-lattices. 30-generation real-weight
pass over fb 1.15–1.45 and 16x16 least-squares projection.

- Gaussian: 6.22 dB (scale 0.8) — below 10 dB.
- Best L0 proxy: 6.762 dB.
- Full L0: 21.315 dB (KL 0.007401); L10: 25.458 dB (KL 0.002874).
- Worse than WELQ 1.0's product lattice (28.378 / 32.439) and QTIP.

Diagnosis: enforcing the BW16 coset constraints on a 2-bit-per-coordinate
residue alphabet discards most of the 32-bit payload's shaping freedom; the
syndrome repair moves coordinates by 1–3 units and dominates the distortion.
A real shell-rank enumerator over 2^32 lattice points is required to exploit
the 16D geometry, which is beyond the bounded-distance residue construction.
No CUDA, no conversion.
