# exp54 — Floored diagonal scaling: sanity check FAILED

Formula tested: Dc = clamp(diag(H)/median(diag(H)), min=1.0)^0.25, exactly as
specified. Quantisation identical to exp53 Stage 2 otherwise
(exp51 two-sided pipeline, fb=1.0, alpha=0.0, refit).

## Sanity results (L1-L3 gate/down)

| module | floored RMS / SQNR / maxDelta | Dc range | exp53 unfloored RMS |
|---|---:|---:|---:|
| L1 gate | 26.9% / 41.07 dB / 0.154 | 1.0-13.7 | 27.1% |
| L2 gate | 30.7% / 42.15 dB / 0.278 | 1.0-14.8 | 30.8% |
| L3 gate | 27.9% / 39.12 dB / 0.136 | 1.0-14.5 | 28.0% |
| L1 down | **423.2% / 3.53 dB / 48.42** | 1.0-38.9 | 466.5% |
| L2 down | **703.7% / 5.75 dB / 73.37** | 1.0-56.9 | 471.8% |
| L3 down | **47.4% / 12.41 dB / 2.44** | 1.0-9.4 | 729.2% |

## Verdict

The floor does not fix down_proj: RMS remains 47-704% (only L3 improves
729% -> 47%, still above the ~35% sanity bound). Down-proj Dc ranges are
enormous (max 39-57x under the floored formula): the explosion is driven by
the *upper* tail (outlier channels scaled up 40-50x before rotation), not
only by 1/Dc amplification on dead channels. Gates retain their exp53
numbers (SQNR 39-42 dB, maxDelta 0.14-0.28) — the floor is neutral there.

Per protocol the sanity gate fails, so the full 252-matrix sweep was
**not** run. No CUDA/ROCm written.

Artifacts: `scripts/sanity54.py`, `results/sanity.json`.
