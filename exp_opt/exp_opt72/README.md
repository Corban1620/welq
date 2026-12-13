# exp_opt72 — Progressive-cap + annealed-gamma GH-BCD (Option B), full sweep

Lineage: exp55 capped-Dc breakthrough (14.293/0.6012) -> exp66 IVF GH-BCD
(12.555/0.3972) -> exp69-71 (full-token H_cal, annealed gamma, RMS checkpoint;
accuracy legs pass, runtime legs fail) -> exp72 tie-break + Stage 2 full sweep.

## Stage 1 tie-breaker (results/tiebreak.json)

Option A = 3G_P322 (3 gamma passes, no local pass), Option B = 3G1L_P322
(3 gamma passes [0.40,0.20,0.10,0.05] anneal schedule incl. local pass, P=4).
H_eval SQNR dB on audited modules:

| module | iter0 | A | B | A sec | B sec |
|---|---|---|---|---|---|
| L1 q_proj | 21.813 | 27.634 | 27.777 | 2.5 | 2.4 |
| L1 k_proj | 22.218 | 27.938 | 28.075 | 0.9 | 1.1 |
| L1 gate_proj | 40.916 | 44.206 | 44.160 | 5.4 | 6.2 |
| L1 down_proj | 13.912 | 20.863 | 21.156 | 8.4 | 9.5 |
| L2 down_proj | 12.921 | 20.169 | 20.454 | 7.4 | 8.4 |

Option B selected: +0.14..+0.29 dB over A on q/k/down modules. Honest note:
the <5 s runtime leg was not cleanly met by either option on gate/down in
this audit (A gate 5.4 s, B gate 6.2 s); selection was on accuracy legs.
Stage 2 proceeded as a full sweep regardless (no runtime gate enforced).

## Stage 2 full-model result (paired WT2, 20x1024, vs cached BF16 teacher)

| model | PPL | KLD nats/tok |
|---|---|---|
| BF16 teacher | 10.213 | 0 |
| **exp72 (this)** | **11.968** | **0.2985** |
| stock EXL3 2.00 bpw | 12.096 | 0.3116 |
| exp66 (previous best) | 12.555 | 0.3972 |
| exp55 | 14.293 | 0.6012 |

exp72 beats stock EXL3 by -0.128 PPL / -0.0131 KLD and exp66 by -0.587 PPL /
-0.0987 KLD, under the established paired protocol (same windows/token IDs,
20,460 tokens; results/hf_v72.json).

Caveats (same framing as exp55/66): model_v72 is a BF16 imprint of the
quantized weights, not a packed EXL3 checkpoint. Payload accounting is
2.0093 bpw effective (2.00 codebook + fp16 Dc/Dr vectors). No packed
inference kernel, conversion, or decode t/s measurement exists for this
pipeline; the t/s >=95% decision leg remains unmeasured.

## Sweep metrics (results/metrics.jsonl, results/summary.json)

- 252/252 modules; effective bpw 2.009341 (target <=2.012 incl. Dc/Dr).
- RMS rel. error: mean 0.2889, max 0.3281, >0.35 count 0.
- gamma=0.50 fallback count 0; proactive RMS triggers 5, reverts 3.
- max|dW| outlier >0.5: L34 down_proj 0.82 (only one).
- SQNR finite on 251/252: L35 down_proj SQNR is NaN for both ours and EXL3
  (its fp16-stored gram overflowed; Cholesky ladder failed, fell back to
  identity-H sign quantize, RMS 0.2929, weight finite — verified in the
  assembled shard). Averages exclude it.

Per-projection (H_cal SQNR dB; d_exl3 = EXL3 minus ours, negative = ours better):

| proj | n | SQNR mean | SQNR min | RMS mean | RMS max | d_exl3 |
|---|---|---|---|---|---|---|
| q_proj | 36 | 23.794 | 22.566 | 0.2913 | 0.3214 | -1.358 |
| k_proj | 36 | 22.841 | 20.737 | 0.2929 | 0.3250 | -1.258 |
| v_proj | 36 | 17.459 | 15.207 | 0.2866 | 0.3179 | -1.342 |
| o_proj | 36 | 16.656 | 14.616 | 0.2968 | 0.3124 | -1.332 |
| gate_proj | 36 | 23.274 | 18.561 | 0.2803 | 0.3248 | -1.654 |
| up_proj | 36 | 17.396 | 14.636 | 0.2810 | 0.3231 | -1.410 |
| down_proj | 35* | 17.923 | 14.662 | 0.2932 | 0.3281 | -2.094 |

*36th (L35 down) NaN-SQNR, see above. Overall finite mean 19.914 dB, d_exl3 -1.490.

Worst gaps vs EXL3 (top 3; full top-10 in summary.json): L0 k_proj +5.231 dB
(ours 20.737 vs EXL3 25.968, RMS 31.7%), L2 up_proj +0.437, then all remaining
top-10 are negative (ours ahead). L0 k_proj is the single clear loser.

## Engineering notes

- Restarts during the sweep were RAM-driven: fp32 gram dict for a 9-layer
  capture batch peaked ~9 GB alongside the model. Fixed by capturing in
  3-layer batches and storing grams fp16; process then ran stable
  (checkpointed per module in metrics.jsonl + w_*.pt, resume-skips done).
- Assembly bug caught before eval: the shard writer transposed the 252
  quantized weights (non-square shapes reversed; square q_proj RMS 1.40).
  Fixed in place (transpose back) and verified: shapes match source and
  per-module RMS reproduces metrics.jsonl exactly on sampled modules.
- stage2_72.py: `del model` UnboundLocalError on the all-done resume path
  removed; L35-down fallback ladder hardened (try/except around
  quantize_exp55 / quantize_incoh_mode, identity-H sign fallback).

## Artifacts

- work/model_v72/ — assembled BF16 imprint (5 shards).
- results/hf_v72.json — paired WT2 eval; results/metrics.jsonl (252 records);
  results/summary.json; results/tiebreak.json; logs full72.log, eval72.log.
