# exp_opt5 — ML-PCQ (work in progress, gates NOT cleared)

No CUDA written/compiled. No conversion started. No Layer-0/Layer-10 matrix was
touched: Gate 0 was never cleared, so the gated workflow was respected.

## Implemented

- `mlpcq/polar.py` — Arikan GF2 generator, min-sum f/boxplus, BEC Bhattacharyya
  frozen-set ranking (derived from empirical LLRs, not guessed).
- `mlpcq/sc_list.py` — recursive LLR-domain SC-List decoder with f/g updates,
  frozen forcing, path metrics, per-bit top-L pruning and path-origin tracking.
- `mlpcq/mlpcq.py` — 8-level Lloyd-Max constellation, Ungerböck-style bit-plane
  set partitioning (`idx = c0 + 2*c1 + 4*c2`), multilevel conditional LLRs,
  three-stage SC-List encoding with final MSE selection, and a butterfly-only
  decoder (`c_m = u_m @ G`, `x_hat = A[idx]`). Rate: `K0+K1+K2 = 2N` bits.
- Scratch Gaussian tests of all components.

## Gate 0 status

**Not cleared.** The SC-List decoder is bit-exact for N=2 and N=4, but fails
for N>=8 even with L=256 and no frozen bits: the correct codeword is not in the
decoded list. Consequently the ML-PCQ encode→decode round-trip is not bit-exact
and no honest 2.00 bpw Gaussian SQNR can be reported for the full method.

Reference points (measured earlier): 2-bit Lloyd-Max 9.30 dB, E8P 10.00 dB.
A 3-bit (3.00 bpw) 8-level Lloyd-Max quantiser would exceed E8P, but that is
outside the 2.00 bpw budget and is not a valid ML-PCQ result.

## Iteration log

1. Constellation: initial uniform midrise mapping produced 6 dB; switched to
   Lloyd-Max levels/boundaries → 9.30 dB (scalar reference) and correct 8-level
   quantile ordering `[-1.63,-1.02,-0.58,-0.19,0.17,0.56,1.00,1.60]`.
2. SC decoder LLR combine: initial `g` update used the boxplus value instead of
   the raw left LLR; fixed to `right + (1-2u_left)*left`.
3. SC decoder recursion: left child LLRs were not combined with the right child
   via `f`; added `boxplus(left,right)` before the left recursion.
4. Generator orientation: lower-triangular Arikan `F` with row-vector encoding
   gave a transposed factor graph; switched to upper-triangular `F` and
   `c = u @ G.T`.
5. Path pruning: with `L >= 2^N`, paths were returned in generation order
   instead of sorted by path metric; fixed top-k sorting.
6. Path alignment: added explicit origin indices so left-bit decisions survive
   right-branch pruning. **Still incorrect for N>=8** — the current failure is
   in origin mapping between recursion levels; the correct codeword is absent
   from a full 256-path list, so this is not a list-size problem.

## Honest assessment

The blocking issue is the SC-List implementation, not tuning. A correct
multilevel LLR-domain SC-List encoder is required before Gate 0 can be tested;
no quality numbers were fabricated to advance to Layer-0/Layer-10.
