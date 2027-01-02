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

# NemoChonk-Nano-95B-A7B — WELQ v1.0.0 `3.0bpw`

**NemoChonk-Nano-95B-A7B** is a 95B sparse MoE model. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra_col256_multibpw`)
- **Branch:** `3.0bpw` (3.00 bpw)
- **Checkpoint format:** `nemochonk_layer146`
- **Base model:** `mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF`

## Weight files

```bash
hf download Corban1620/WELQ-NemoChonk-Nano-95B-A7B --revision 3.0bpw --local-dir ./welq-3.0bpw
```

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.014491 | 2.0413 | 96.94 |
| Code Editing | 0.002213 | 1.7934 | 98.46 |
| Code Generation | 0.002864 | 1.6115 | 98.88 |
| General Chat | 0.006869 | 2.2307 | 96.96 |
| Mathematics | 0.005550 | 1.5769 | 98.85 |
| Multi-Turn Chat | 0.006417 | 2.3253 | 97.29 |
| Short Chat | 0.026362 | 4.9611 | 95.31 |
| Tools (Multi-Step) | 0.001499 | 1.3329 | 99.39 |
| Tools (No-Call) | 0.006813 | 1.8076 | 97.11 |
| Tools (Parallel) | 0.005435 | 2.2914 | 97.52 |
| Tools (Single) | 0.003232 | 1.9255 | 98.29 |
| **Mean / Overall** | **0.005871** | **1.8848** | **97.93** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-NemoChonk-Nano-95B-A7B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
