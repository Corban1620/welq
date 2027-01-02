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

# Nemotron-Cascade-3-30B-A3B — WELQ v1.0.0 `2.0bpw`

**Nemotron-Cascade-3-30B-A3B** is a hybrid Mamba-2 / MoE / attention 30B model. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra`)
- **Branch:** `2.0bpw` (2.0 bpw)
- **Checkpoint format:** `welq_nemotron_cascade3_ultra_v151`
- **Base model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`

## Weight files

```bash
hf download Corban1620/WELQ-Nemotron-Cascade-3-30B-A3B --revision 2.0bpw --local-dir ./welq-2.0bpw
```

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.143905 | 2.5142 | 88.78 |
| Code Editing | 0.068227 | 1.9346 | 91.85 |
| Code Generation | 0.079675 | 2.0078 | 91.70 |
| General Chat | 0.126057 | 2.9285 | 87.41 |
| Mathematics | 0.053276 | 1.7797 | 95.36 |
| Multi-Turn Chat | 0.125044 | 2.9858 | 85.75 |
| Short Chat | 0.232080 | 5.7729 | 78.02 |
| Tools (Multi-Step) | 0.028763 | 1.2741 | 97.68 |
| Tools (No-Call) | 0.104067 | 2.2634 | 88.60 |
| Tools (Parallel) | 0.083208 | 2.2114 | 92.05 |
| Tools (Single) | 0.057273 | 1.9274 | 93.69 |
| **Mean / Overall** | **0.092257** | **2.1966** | **90.73** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-Nemotron-Cascade-3-30B-A3B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
