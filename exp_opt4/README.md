# exp_opt4 — rigorous Λ24 and polar lossy quantisers (work in progress)

No CUDA kernels written/compiled. No conversion started. All math is vectorised
PyTorch on CPU (a separate verification job held 89% of VRAM, so GPU work was
intentionally avoided).

## What is implemented and verified

- `leech/golay.py`: extended Golay G24 via the [23,12,7] cyclic generator;
  weight enumerator verified as `1 + 759 y^8 + 2576 y^12 + 759 y^16 + y^24`.
  Bounded-distance syndrome table (weight ≤6, no giant codebook).
- `leech/lattice.py`: integer-form Λ24 membership test (common parity, Golay
  congruence, sum ≡ 4m mod 8, norm² ≡ 0 mod 16). Nearest-point decoder returns
  **100% valid** Λ24 points on random Gaussian inputs (verified on 500 vectors).
- `leech/shape_gain.py`: generates and verifies all **196,560** minimal Λ24
  vectors from the Golay code; spherical shape-gain code with an 18-bit shape
  index and 30-bit radial gain = 48 bits/24 weights.
- `polar/polar_scl.py`: N=64 Arikan-Hadamard butterfly transform, Lloyd-Max
  2-bit coefficient quantisation, list-based shaping search over L=4/8/16
  candidates, purely butterfly decode.
- `scripts/bakeoff.py`: exact exp_opt3 harness (same W, H, metrics, refit) with
  Hadamard incoherence preprocessing and block-LDLQ feedback.

## Gaussian sanity check (i.i.d. N(0,1), 2.00 bpw)

| method | dim | MSE | SQNR (dB) | beats E8P? |
|---|---:|---:|---:|---|
| 2-bit Lloyd-Max scalar | 1 | 0.117 | 9.31 | no |
| E8P (exp_opt2, measured) | 8 | 0.100 | 10.00 | — |
| Λ24 shape-gain (implemented) | 24 | 0.537 (best scale) | 2.70 | **no** |
| Polar SC-List L=16 (implemented) | 64 | 0.117 | 9.30 | **no** |

**Gate 1 is not cleared on synthetic Gaussians.** The 18-bit shape code from a
single minimal shell is far too coarse: 18/24 = 0.75 shape bits per dimension.
LLVQ uses a cumulative union of shells up to m=13 (~2.8e14 points ≈ 2^48) for
shaping, with only ~2 bits for gain. The polar list search currently reduces to
a 2-bit scalar quantiser in the polar domain — the list flips are always
rejected because they increase distortion, i.e. no polar shaping gain yet.

## Matched L0 / L10 screening (Hadamard + LDLQ + refit)

| method | eff. bpw | L0 dB | L0 KL | L10 dB | L10 KL | encode |
|---|---:|---:|---:|---:|---:|---:|
| QTIP (stock EXL3) | 2.0078 | 30.564 | 0.000880 | 34.817 | 0.000333 | 2.5/1.8 s |
| Λ24 shape-gain | 2.0078 | 16.601 | 0.021925 | 20.033 | 0.010014 | 132/148 s |
| Polar SC-List L=16 | 2.0078 | 10.834 | 0.082308 | 12.625 | 0.055550 | 16.4/15.9 s |

Gates: beat E8P (28.190 L0 / 32.393 L10) then QTIP (30.564 / 34.817).
**Neither method clears Gate 1 or Gate 2.**

## Iteration log (bugs diagnosed and fixed, in order)

1. Golay generator sanity: initial weight enumerator looked wrong because codeword
   weights were counted without reducing mod 2; fixed test, correct enumerator.
2. Leech parity: wrong parity correction (`sign` Float/Long); fixed, then sum-mod-8
   correction used ±4 where ±2 was required; fixed, then discovered only ±4 preserves
   the Golay congruence; filtered infeasible deltas and padded syndrome slots, which
   raised nearest-point validity from 33% to **100%**.
3. Shell generation: naive enumeration of the 98,304 class-3 vectors took >11 min;
   regenerated from Golay codewords in 2.4 s and verified all 196,560 points.
4. Shape search: used `.max().values` instead of `.argmax()` for the shape index;
   fixed, index is a genuine 48-bit value.
5. Polar levels: midrise levels broke the ±1 mapping; switched to Lloyd-Max levels
   and boundaries, raising Gaussian SQNR from 6 dB to 9.3 dB.
6. Bitrate/index algebra: HNF quotient of the x-coordinates had index 2^36, not
   2^35; the coset decomposition therefore needs 49 bits, so the intended
   Λ24/4Λ24 48-bit Voronoi index is not yet consistent. This is the blocking
   mathematical issue for the true coset code (`leech/lattice.py` remains a
   verified nearest-point decoder, not a finished index).

## Honest assessment

The blockers are not tuning details: they are the two hard algorithmic pieces the
spec calls for. A real 2 bpw Λ24 code needs LLVQ's shell-rank enumeration over
the ~2^48 lowest-norm points (cumulative shells to m=13) with hierarchical
shell/class/symmetry unranking; a single shell gives only 0.75 shape bits/dim.
A real Honda–Yamamoto polar quantiser needs SC-List encoding that searches
codewords in the polar coset code, not a list of local bit flips; the current
list is degenerate.

Both need substantially more implementation before Gate 1 can be honestly
claimed. No results were adjusted or fabricated to clear a gate.
