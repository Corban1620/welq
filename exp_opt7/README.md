# exp_opt7 — Stateful Cellular Automata Quantisation (CAQ)

Chosen architecture: **CAQ only** (no sketches, RNS or chaos). No CUDA, no conversion.

## Architecture

- `scripts/caq.py`: W-bit CA state (W=8 or 16), bijective bitwise update
  `s' = rotl(s) XOR masks(rule, b)` driven by the 2-bit payload b. Encode is a
  Viterbi sweep over the 2^W-state trellis (exact 2 bpw); decode is a pure
  stateful integer/bitwise CA trajectory plus a fixed projection `P` of shape
  (W+4,) over state bits and the 4-bit one-hot payload.
- `P` is refined on Gaussian data by alternating Viterbi assignment and
  ridge least-squares projection (alternating optimisation).
- `scripts/evolve.py`: up to 50 generations. Each generation logs SQNR, full
  config and a structural failure hypothesis; exceptions/NaN/decode mismatches
  are caught and rewritten. Gate 0 (>10.50 dB on N(0,1)) automatically promotes
  to the exact offline_eval_exl3 harness on Layer-0 and Layer-10.

## Status

Gate 0 cleared at generation 0: **10.900 dB** at exact 2.00 bpw (W=8, rule=1,
3 refinement rounds), above the 10.50 dB floor and the 10.056 dB stateless
ceiling. The loop therefore promoted immediately and stopped evolving (only 1
of 50 generations ran, by design). A first promotion run was unbearably slow
because the pure-PyTorch Viterbi/decode had a 65,536-step Python loop per block;
`caq_fast.py` batches 256 tiles and carries the CA state, cutting it to ~138 s
per layer. Two promotion bugs were found and fixed (regularize unpacking and
the tile-reconstruction permutation) before trusting the numbers.

### Promoted real-weight results (exact harness, effective 2.0078 bpw)

| layer | CAQ H-SQNR | CAQ KL-proxy | E8P | QTIP target |
|---|---:|---:|---:|---:|
| L0 | 29.396 dB | 0.001152 | 28.190 dB | 30.564 dB / 0.000880 |
| L10 | 33.583 dB | 0.000443 | 32.393 dB | 34.817 dB / 0.000333 |

CAQ **beats E8P** on both layers (+1.21 / +1.19 dB) but **does not beat stock
QTIP** (−1.17 / −1.23 dB). Gate 2 is not cleared. The batched promotion uses a
256-step memory chain per tile (state reset at tile boundaries); the full
65,536-step chain was not re-measured after the speed fix, so these numbers are
a lower bound on the full-chain design.

No conversion was started; no CUDA written. Logs: `results/promotion_run.log`,
results copied to `exp_opt3/results/promotion.json`.
