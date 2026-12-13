# exp_opt8 — Dual-Grid Product CAQ

Two independent 8-bit CA grids (Rule A / Rule B), each driven by one payload
bit, decoded by `x_hat = LUT_A[state_A] + LUT_B[state_B]`. Two 256-entry tables
(2 KiB total) replace any 65,536-entry LUT. Encoding alternates Viterbi over
the two 256-state trellises; decode is stateful bitwise evolution. State is
carried across tile boundaries. No CUDA, no conversion.

## Result (exact L0/L10 harness, 2.0078 bpw including scales)

| layer | H-SQNR | KL-proxy | single-grid CAQ | QTIP target |
|---|---:|---:|---:|---:|
| L0 | 22.590 dB | 0.005513 | 29.396 dB | 30.564 dB / 0.000880 |
| L10 | 26.359 dB | 0.002341 | 33.583 dB | 34.817 dB / 0.000333 |

Best tuning: rules A=[30,30], B=[90,90], feedback 1.5. Proxy best 2.872 dB.

**The product grid did not recover the full-matrix regression — it regressed
far below the single 8-bit grid.** No gate was cleared; nothing was fabricated.

## Diagnosis

- Two 1-bit streams with additive LUTs have far less effective rate than one
  2-bit stream: each grid contributes a scalar from its own 256-state history,
  and the alternating Viterbi coordinate descent converges to a poor local
  optimum (Gaussian SQNR ~5.3 dB even after 10 refinement rounds, versus 10.9
  dB for single-grid 2-bit CAQ).
- The symmetric 4-input drive variant was worse (negative Gaussian SQNR) because
  the effective transition index became coupled to the other grid's bits,
  breaking the clean 2-bit payload accounting.
- Over-unity feedback (1.1–1.5) helped the proxy slightly (+0.45 dB) but could
  not close the structural gap.

An exact joint Viterbi over the 65,536 joint states would recover the rate but
violates the register/L1 budget the blueprint explicitly bans. A practical
next step is a beam-limited joint search or a shared 2-bit payload into both
grids with a *joint* LUT factorisation, not further rule tuning.
