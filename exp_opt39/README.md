# exp_opt39 — WELQ-Adaptive 2.0 (sanitised)

Allocation (strict <=2.00 bpw average), `fb=1.0`, `alpha=0.0` throughout:

| group | tensors | rate | codebook |
|---|---:|---:|---|
| attention q/k/v/o | 144 | 2.50 bpw | 1 MB Gosset E8 (16-bit) + 16-entry residual (4-bit) |
| mlp gate/up | 72 | 2.00 bpw | 1 MB Gosset E8 (16-bit) |
| mlp down_proj | 36 | 1.50 bpw | 4 position-specific 4-D tables x64 (6-bit each) |

Payload **1.978261 bpw**, **1.984545 bpw** including fp16 scales.
Full sweep: **912.1 s**, 252 matrices. Evaluation: 1024-context, 20 WT2
windows against cached BF16 teacher logits (`exp_opt38` harness).

## Final comparison

| model | raw RMS mean | H-SQNR mean | KL-proxy mean | student PPL | KLD nats/tok |
|---|---:|---:|---:|---:|---:|
| stock EXL3 2.00 bpw | — | — | — | **12.096** | **0.3116** |
| exp37 uniform 4-D | 33.0% | 19.80 dB | 0.01798 | 809.86 | 4.9863 |
| exp38 uniform 8-D | 31.6% | 20.19 dB | 0.01664 | **18.119** | **0.8955** |
| **exp39 Adaptive 2.0** | **30.9%** | **20.51 dB** | 0.01832 | **22.810** | **1.1628** |

Teacher PPL 10.213.

## By-kind effect of the migration (exp39 vs exp38 uniform 8-D)

| group | RMS | H-SQNR | KL-proxy |
|---|---:|---:|---:|
| attention 2.50 bpw | 31.9% -> **27.2%** | 20.25 -> **21.69 dB** | 0.01581 -> **0.01143** |
| gate/up 2.00 bpw | unchanged | unchanged | unchanged |
| down_proj 1.50 bpw | 31.1% -> **44.6%** | 19.12 -> **15.65 dB** | 0.02587 -> **0.05514** |

## Verdict

The 4-bit residual stage works locally (attention RMS/SQNR/KL all improve),
but harvesting those bits from `down_proj` costs more than it gains: the
1.50 bpw 4-D down-proj error dominates end-to-end, and PPL/KLD are worse
than the uniform 8-D baseline despite better mean offline metrics.
Asymmetric migration in this direction is **not** a win under the sanitised
harness. No gate passed. No CUDA/ROCm kernel written, no conversion started.

Artifacts: `scripts/sanitize_adaptive2.py`, `results/summary.json`,
`results/metrics.jsonl`, `results/hf_adaptive2.json`,
`work/model_adaptive2/`.
