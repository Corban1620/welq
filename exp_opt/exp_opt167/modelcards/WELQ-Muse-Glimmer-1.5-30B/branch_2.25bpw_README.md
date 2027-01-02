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

# Muse-Glimmer-1.5-30B — WELQ v1.0.0 `2.25bpw`

**Muse-Glimmer-1.5-30B** is a dense 30B model with a 4.0 bpw DFlash-2 assistant draft. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra (32-step TB_circ, Col256)`)
- **Branch:** `2.25bpw` (2.25 bpw)
- **Checkpoint format:** `welq_muse_safetensors_v1`
- **Base model:** `meta-models/Muse-Glimmer-1.5-30B`

## Weight files

```bash
hf download Corban1620/WELQ-Muse-Glimmer-1.5-30B --revision 2.25bpw --local-dir ./welq-2.25bpw
```

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.149154 | 2.4105 | 90.44 |
| Code Editing | 0.028335 | 1.6805 | 95.74 |
| Code Generation | 0.030714 | 1.6931 | 95.43 |
| General Chat | 0.196226 | 3.0853 | 88.15 |
| Mathematics | 0.019711 | 1.8729 | 97.03 |
| Multi-Turn Chat | 0.291407 | 3.3791 | 84.33 |
| Short Chat | 0.394113 | 6.5314 | 78.31 |
| Tools (Multi-Step) | 0.051269 | 1.3288 | 98.22 |
| Tools (No-Call) | 0.144610 | 2.3179 | 89.33 |
| Tools (Parallel) | 0.112741 | 2.4575 | 92.16 |
| Tools (Single) | 0.066653 | 1.9941 | 94.68 |
| **Mean / Overall** | **0.123837** | **2.2479** | **91.74** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-Muse-Glimmer-1.5-30B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
