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

# Muse-Glimmer-1.5-30B — WELQ v1.0.0 `2.0bpw`

**Muse-Glimmer-1.5-30B** is a dense 30B model with a 4.0 bpw DFlash-2 assistant draft. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra (32-step TB_circ, Col256)`)
- **Branch:** `2.0bpw` (2.0 bpw)
- **Checkpoint format:** `welq_muse_safetensors_v1`
- **Base model:** `meta-models/Muse-Glimmer-1.5-30B`

## Weight files

```bash
hf download Corban1620/WELQ-Muse-Glimmer-1.5-30B --revision 2.0bpw --local-dir ./welq-2.0bpw
```

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.173365 | 2.4075 | 90.02 |
| Code Editing | 0.040090 | 1.6966 | 94.44 |
| Code Generation | 0.044253 | 1.6972 | 94.73 |
| General Chat | 0.224505 | 3.0913 | 86.87 |
| Mathematics | 0.032380 | 1.9083 | 96.14 |
| Multi-Turn Chat | 0.332478 | 3.4129 | 83.54 |
| Short Chat | 0.443167 | 6.5760 | 76.99 |
| Tools (Multi-Step) | 0.057297 | 1.3121 | 97.94 |
| Tools (No-Call) | 0.198396 | 2.3126 | 87.12 |
| Tools (Parallel) | 0.143593 | 2.4474 | 91.12 |
| Tools (Single) | 0.081036 | 2.0226 | 93.28 |
| **Mean / Overall** | **0.149245** | **2.2572** | **90.68** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-Muse-Glimmer-1.5-30B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
