# exp_opt36 — Dynamic Adaptive Dither (DAD)

Two variants were implemented and evaluated on Qwen3-8B with the paired
1024-context WikiText-2 harness from exp_opt1.

## Variant 1 — weight-space affine warp (rejected)

Live activations captured with forward hooks drove H and a per-output-channel
gain/bias fitted under X, applied to the decoded codeword. 30-generation sweep
on L0 q_proj chose dither=1.0242, fb=1.2366, alpha=0.2968. Full sweep 518 s.
Result: PPL 1.19e9 (KLD 19.7) — worse than the static baseline.

## Variant 2 — fused activation-scale tracking (this refactor)

Weights are frozen: all 252 matrices quantised once with the 4-D sub-lattice
engine (compile 295 s), pre-divided by stored per-input-channel scale s.
A forward **pre-hook** computes Gain(X)=rms(X)/s from the live activation and
applies it to X immediately before the GEMM — no element-wise runtime weight
manipulation. Evaluation completes at full speed.

## Final WikiText-2 PPL comparison (1024 context, 20 windows)

| model | PPL | KLD (nats/tok) | compile |
|---|---:|---:|---:|
| stock EXL3 2.00 bpw (exp_opt1) | 12.096 | 0.3116 | — |
| DAD weight-space warp | ~1.19e9 | 19.69 | 518 s |
| DAD fused activation tracking | 6.63e7 | 16.68 | 295 s |

## Honest diagnosis

Neither variant recovers perplexity. The fused gain is ~1.0 when the live
activation distribution matches its calibration reference, so it is effectively
an identity transform and cannot reconstruct information already lost by the
codebook. Scaling or dithering activations cannot repair per-weight quantisation
error; the earlier 800,000-PPL abyss was caused by the codebook/calibration
mismatch, not by a missing runtime affine correction. No gate passed.
