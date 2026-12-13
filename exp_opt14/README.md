# exp_opt14 — Recurrent Neural Word-Line (RNWL) / GRFQ

Two-element continuous register state, zero lookup tables. 2-bit payload selects
a non-uniform scalar v; h_next = tanh(A h + B v), w_hat = C h_next + D v.
Parameters (A,B,C,D,alphabet) trained with a temperature-annealed soft symbol
expectation (differentiable) and hard greedy encoding at inference. Decode replays
the same algebraic recurrence. No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1), exact 2.00 bpw)

| training | held-out SQNR |
|---|---:|
| 100 steps, lr 3e-3 | 8.13 dB |
| 200 steps, lr 3e-3 | 9.02 dB |
| 500 steps, lr 2e-3 | 9.18 dB |
| 1200 steps, lr 1e-3 | **9.19 dB** |

**Gate 0 FAILED** (<10.50 dB). Even the best trained recurrent filter is below
the 2-bit Lloyd-Max floor (9.30 dB). Hard STE diverged; soft annealed training
stabilised it but converged to the alphabet-only solution (learned levels
[-1.64, -0.49, 0.50, 1.65], D≈1), i.e. the state contributed no shaping gain.

Per the safety gate, the real-weight harness was NOT run. No KLD/SQNR numbers
for L0/L10 are claimed. A memoryless Gaussian source offers no temporal
structure for a 2-state recurrent filter to exploit; infinite-horizon memory
alone cannot create shaping gain without an entropy-coded sequence constraint.
