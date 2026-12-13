# exp_opt6 — autonomous 2.00 bpw quantiser evolution

Chosen architecture: **Randomized Sketch-Based Geometric Warping**, with RNS and
chaos-map quantisers as mutation operators. No CUDA, no conversion.

## Runner

`scripts/evolve.py` runs up to 50 generations. Each generation:
- runs an i.i.d. N(0,1) sanity check at exact 2.00 bpw,
- enforces bitrate (`effective_bpw <= 2.00`) — an 8-bit chaos variant that
  initially reported 14.5 dB was correctly rejected as a bitrate violation,
- catches exceptions/NaN/zero-MSE, writes a written failure hypothesis to the
  log, and mutates scale/warp/rotation/dimension/family,
- promotes automatically to the real-weight harness only above 10.5 dB.

Full log: `results/evolution.json` (every generation, hypothesis, config, SQNR).

## Result (50/50 generations)

Best Gaussian SQNR: **10.056 dB** at 2.00 bpw with
`family=sketch, dim=24, scale=0.9492, warp=False, rotate=False`.
This is essentially tuned E8P on 24D product blocks (E8P baseline 9.99 dB).
No generation cleared 10.5 dB, so **no promotion** to Layer-0/Layer-10 occurred.

Diagnosis from the log:
- asinh/mu-law warping consistently *reduces* SQNR (e.g. gen 19/27/33/39/41/48:
  8.5–9.6 dB) because it distorts the E8P-matched Gaussian source.
- random orthogonal sketch rotation hurts (gen 00 0.67 dB vs gen 08 10.03 dB
  with rotation off) — E8P's fixed lattice alignment is already matched to the
  Hadamard-incoherent weight distribution.
- shared dither also hurts (best dithered generations ~10.03 dB, no gain).
- chaos with a genuine 4-level (2 bpw) alphabet reached only 8.35–9.86 dB.
- RNS (moduli 2/4/4) stayed below 9 dB.

## Honest status

No method cleared Gate 0. The loop did not stop early: it exhausted all 50
generations, logged every failure hypothesis, and did not fabricate a promotion.
Reaching >10.5 dB needs a genuinely different shaping mechanism (e.g. Leech
shell shaping or a trellis), not further parameter mutation of this family.
