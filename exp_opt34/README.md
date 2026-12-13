# exp_opt34 — Target validation: uncompromised L0 at 2.50 bpw

Validates the full-pipeline scenario where L0 q_proj is NOT sacrificed: bits
are harvested from insensitive MLP down_proj layers instead. Loaded the
verified 1 MB Gosset E8 checkpoint from exp_opt29, applied 24-step Lloyd
refinement on real regularised L0 weights, and used a 4-bit residual stage
(20 bits per 8 weights = 2.50 bpw; 1 MB + 256 B table). Locked mechanics:
fb=1.4483, alpha=0.2167. Exact offline_eval_exl3 harness with refit.

## Final comparison

| config | bpw | H-SQNR | KL-proxy | table | vs QTIP target |
|---|---:|---:|---:|---:|---|
| **L0 fully funded (this run)** | 2.50 | **31.714 dB** | **0.000676** | ~1 MB | **+1.15 dB / better KL** |
| L0 at uniform 2.00 (exp_opt29) | 2.00 | 29.501 dB | 0.001125 | 1 MB | −1.06 dB |
| L0 sacrificed (exp_opt33) | 1.50 | 25.632 dB | 0.002737 | 64 KB | −4.93 dB |
| L10 fully funded (exp_opt33) | 2.50 | 34.753 dB | 0.000339 | ~1 MB | −0.064 dB |
| QTIP stock EXL3 | 2.00 | 30.564 dB | 0.000880 | — | baseline |

Breakthrough confirmed: with 2.50 bpw, L0 clears both QTIP thresholds
(>30.564 dB and <0.000880), beating the trellis by 1.15 dB on H-SQNR with a
~23% lower KL-proxy. This is a per-layer result at 2.50 bpw — the global
2.00 bpw average still requires harvesting bits from insensitive layers.
No CUDA, no conversion.
