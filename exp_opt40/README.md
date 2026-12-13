# exp_opt40 — WELQ-Adaptive 3.0 (data-driven allocation)

Allocator: score = exp38 KL-proxy / numel for all 252 matrices.
Top modules get 2.50 bpw until 15% of network params; lowest-score modules
with exp38 raw RMS <= 35% get 1.50 bpw until their params >= the up-tier
total; middle stays 2.00 bpw. `fb=1.0`, `alpha=0.0` throughout.
Payload **1.996981 bpw** (2.003265 incl. fp16 scales). Sweep **993.4 s**.

## Tier breakdown

| tier | n | params | kinds | layers |
|---|---:|---:|---|---|
| 1.50 bpw | 24 | 1.107 B | gate 11, down 7, q 3, up 3 | 2-7, 16, 28-35 |
| 2.00 bpw | 133 | 4.773 B | up 33, q 29, gate 25, down 23, k 12, o 9, v 2 | all except noted |
| 2.50 bpw | 95 | 1.065 B | v 34, o 27, k 24, down 6, q 4 | 0-32, 35 |

Full key lists: `results/allocation.json`.

## Final comparison (1024-context, 20 WT2 windows)

| model | raw RMS mean | H-SQNR mean | student PPL | KLD nats/tok |
|---|---:|---:|---:|---:|
| stock EXL3 2.00 bpw | — | — | **12.096** | **0.3116** |
| exp38 uniform 8-D | 31.6% | 20.19 dB | **18.119** | **0.8955** |
| exp39 hardcoded adaptive | 30.9% | 20.51 dB | 22.810 | 1.1628 |
| **exp40 data-driven** | 31.9% | 20.29 dB | **54,687.86** | **9.2305** |

Teacher PPL 10.213.

## Root cause (post-hoc)

Tier-1.5 mean RMS is 53.5% (ceiling violated despite the exp38-RMS guardrail):
`layers.2.mlp.gate_proj` lands at **186% RMS with 0.02 correlation** to the
source weights, and `layers.3.mlp.gate_proj` at 82.5%. Their exp38 KL-proxies
were tiny (0.00039 / 0.00283) because the calibration Hessian puts their error
in near-null directions, so the allocator selected them as donors; at 1.50 bpw
with the 4-Dx64 codebook the reconstruction itself collapses. Offline metrics
again fail to predict eval PPL: tier-1.5 KL-proxy mean (0.0073) looks *better*
than tier-2.5 (0.0177) while the model is destroyed.

## Verdict

Data-driven allocation by exp38 KL-proxy/param **fails catastrophically** and
is worse than both hardcodings. The calibration-Hessian KL ranking is not a
trustworthy sensitivity measure for donor selection. No gate passed. Do not
use this allocation. No CUDA/ROCm kernel written, no conversion started.

Artifacts: `scripts/sanitize_adaptive3.py`, `results/allocation.json`,
`results/summary.json`, `results/metrics.jsonl`,
`results/hf_adaptive3.json`, `work/model_adaptive3/`.
