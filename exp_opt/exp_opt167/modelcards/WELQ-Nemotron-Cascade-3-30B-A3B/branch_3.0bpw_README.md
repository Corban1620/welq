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
base_model: nvidia/Nemotron-Labs-Cascade-3-30B-A3B
welq_version: "1.0.0"
welq_tier: Ultra
---

# Nemotron-Cascade-3-30B-A3B — WELQ v1.0.0 `3.0bpw`

**Nemotron-Cascade-3-30B-A3B** is a hybrid Mamba-2 / MoE / attention 30B model. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra (Col128 T=64, 64K context)`)
- **Branch:** `3.0bpw` (3.0 bpw)
- **Checkpoint format:** `welq_nemotron_cascade3_ultra_exp141`
- **Base model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`

## Weight files

```bash
hf download Corban1620/WELQ-Nemotron-Cascade-3-30B-A3B --revision 3.0bpw --local-dir ./welq-3.0bpw
```

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.041212 | 2.3603 | 93.86 |
| Code Editing | 0.013701 | 1.9008 | 95.90 |
| Code Generation | 0.018133 | 1.9763 | 96.07 |
| General Chat | 0.032667 | 2.8037 | 93.99 |
| Mathematics | 0.010987 | 1.7454 | 97.51 |
| Multi-Turn Chat | 0.028638 | 2.9608 | 92.97 |
| Short Chat | 0.062626 | 5.5547 | 88.06 |
| Tools (Multi-Step) | 0.005757 | 1.2698 | 98.89 |
| Tools (No-Call) | 0.023604 | 2.1806 | 94.74 |
| Tools (Parallel) | 0.025035 | 2.1521 | 96.21 |
| Tools (Single) | 0.012665 | 1.9157 | 97.13 |
| **Mean / Overall** | **0.022452** | **2.1429** | **95.42** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-Nemotron-Cascade-3-30B-A3B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
