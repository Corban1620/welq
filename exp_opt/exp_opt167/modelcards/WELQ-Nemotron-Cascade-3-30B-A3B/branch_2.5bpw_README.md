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

# Nemotron-Cascade-3-30B-A3B — WELQ v1.0.0 `2.5bpw`

**Nemotron-Cascade-3-30B-A3B** is a hybrid Mamba-2 / MoE / attention 30B model. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra`)
- **Branch:** `2.5bpw` (2.5 bpw)
- **Checkpoint format:** `welq_nemotron_cascade3_ultra_v151`
- **Base model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`

## Weight files

```bash
hf download Corban1620/WELQ-Nemotron-Cascade-3-30B-A3B --revision 2.5bpw --local-dir ./welq-2.5bpw
```

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.110346 | 2.5064 | 90.12 |
| Code Editing | 0.045218 | 1.9069 | 92.87 |
| Code Generation | 0.055733 | 1.9684 | 92.38 |
| General Chat | 0.093782 | 2.9480 | 89.38 |
| Mathematics | 0.039073 | 1.7819 | 96.29 |
| Multi-Turn Chat | 0.084338 | 2.9526 | 88.24 |
| Short Chat | 0.191207 | 5.6808 | 80.87 |
| Tools (Multi-Step) | 0.024503 | 1.2916 | 98.17 |
| Tools (No-Call) | 0.070877 | 2.2652 | 90.38 |
| Tools (Parallel) | 0.075043 | 2.2112 | 92.42 |
| Tools (Single) | 0.050394 | 1.9273 | 93.48 |
| **Mean / Overall** | **0.068308** | **2.1884** | **91.94** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-Nemotron-Cascade-3-30B-A3B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
