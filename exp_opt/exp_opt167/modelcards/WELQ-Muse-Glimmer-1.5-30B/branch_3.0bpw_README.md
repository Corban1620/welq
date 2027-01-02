---
license: other
language:
- en
tags:
- welq
- quantization
- ultra
- text-generation
library_name: welq
pipeline_tag: text-generation
base_model: meta-models/Muse-Glimmer-1.5-30B
welq_version: "1.0.0"
welq_tier: Ultra
---

# Muse-Glimmer-1.5-30B — WELQ v1.0.0 `3.0bpw`

**Muse-Glimmer-1.5-30B** is a dense 30B model with a 4.0 bpw DFlash-2 assistant draft. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra (32-step TB_circ, Col256)`)
- **Branch:** `3.0bpw` (3.0 bpw)
- **Checkpoint format:** `welq_muse_safetensors_v1`
- **Base model:** `meta-models/Muse-Glimmer-1.5-30B`

## Weight files

```bash
hf download Corban1620/WELQ-Muse-Glimmer-1.5-30B --revision 3.0bpw --local-dir ./welq-3.0bpw
```

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.060434 | 2.2469 | 94.43 |
| Code Editing | 0.009699 | 1.6883 | 97.29 |
| Code Generation | 0.009535 | 1.7065 | 97.59 |
| General Chat | 0.094461 | 3.1889 | 92.04 |
| Mathematics | 0.006841 | 1.8901 | 98.23 |
| Multi-Turn Chat | 0.116675 | 3.6588 | 89.91 |
| Short Chat | 0.191275 | 7.0976 | 85.80 |
| Tools (Multi-Step) | 0.018598 | 1.3051 | 98.81 |
| Tools (No-Call) | 0.065149 | 2.3803 | 94.00 |
| Tools (Parallel) | 0.051493 | 2.4451 | 94.94 |
| Tools (Single) | 0.027831 | 1.9596 | 96.74 |
| **Mean / Overall** | **0.052843** | **2.2715** | **94.89** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-Muse-Glimmer-1.5-30B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
