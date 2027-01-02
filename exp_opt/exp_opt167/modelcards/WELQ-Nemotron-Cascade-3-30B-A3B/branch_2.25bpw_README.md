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

# Nemotron-Cascade-3-30B-A3B — WELQ v1.0.0 `2.25bpw`

**Nemotron-Cascade-3-30B-A3B** is a hybrid Mamba-2 / MoE / attention 30B model. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra`)
- **Branch:** `2.25bpw` (2.25 bpw)
- **Checkpoint format:** `welq_nemotron_cascade3_ultra_v151`
- **Base model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`

## Weight files

```bash
hf download Corban1620/WELQ-Nemotron-Cascade-3-30B-A3B --revision 2.25bpw --local-dir ./welq-2.25bpw
```

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.125633 | 2.5243 | 89.12 |
| Code Editing | 0.051006 | 1.9146 | 92.99 |
| Code Generation | 0.063818 | 2.0057 | 92.64 |
| General Chat | 0.103603 | 2.9193 | 88.19 |
| Mathematics | 0.045685 | 1.7958 | 95.42 |
| Multi-Turn Chat | 0.103435 | 2.9604 | 86.81 |
| Short Chat | 0.202596 | 5.7263 | 81.00 |
| Tools (Multi-Step) | 0.032026 | 1.2952 | 97.68 |
| Tools (No-Call) | 0.083042 | 2.2501 | 89.64 |
| Tools (Parallel) | 0.085285 | 2.2300 | 92.76 |
| Tools (Single) | 0.061054 | 1.9298 | 93.40 |
| **Mean / Overall** | **0.079048** | **2.1967** | **91.40** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-Nemotron-Cascade-3-30B-A3B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
