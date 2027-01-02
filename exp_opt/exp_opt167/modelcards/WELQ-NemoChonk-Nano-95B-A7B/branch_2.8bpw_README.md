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
base_model: mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF
welq_version: "1.0.0"
welq_tier: Ultra
---

# NemoChonk-Nano-95B-A7B — WELQ v1.0.0 `2.8bpw`

**NemoChonk-Nano-95B-A7B** is a 95B sparse MoE model. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra_col256_multibpw`)
- **Branch:** `2.8bpw` (2.80 bpw)
- **Checkpoint format:** `nemochonk_layer146`
- **Base model:** `mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF`

## Weight files

```bash
hf download Corban1620/WELQ-NemoChonk-Nano-95B-A7B --revision 2.8bpw --local-dir ./welq-2.8bpw
```

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.018956 | 2.0378 | 96.46 |
| Code Editing | 0.002675 | 1.7920 | 98.23 |
| Code Generation | 0.003931 | 1.6109 | 98.52 |
| General Chat | 0.009502 | 2.2456 | 96.76 |
| Mathematics | 0.007754 | 1.5847 | 98.45 |
| Multi-Turn Chat | 0.008916 | 2.3297 | 96.51 |
| Short Chat | 0.034178 | 4.8971 | 92.67 |
| Tools (Multi-Step) | 0.002078 | 1.3321 | 99.39 |
| Tools (No-Call) | 0.010091 | 1.8075 | 96.79 |
| Tools (Parallel) | 0.006433 | 2.2910 | 97.36 |
| Tools (Single) | 0.004262 | 1.9112 | 98.12 |
| **Mean / Overall** | **0.008016** | **1.8865** | **97.55** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-NemoChonk-Nano-95B-A7B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
