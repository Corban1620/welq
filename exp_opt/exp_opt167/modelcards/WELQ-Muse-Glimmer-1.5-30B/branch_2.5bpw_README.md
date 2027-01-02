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

# Muse-Glimmer-1.5-30B — WELQ v1.0.0 `2.5bpw`

**Muse-Glimmer-1.5-30B** is a dense 30B model with a 4.0 bpw DFlash-2 assistant draft. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra (32-step TB_circ)`)
- **Branch:** `2.5bpw` (2.5 bpw)
- **Checkpoint format:** `welq_muse_safetensors_v1`
- **Base model:** `meta-models/Muse-Glimmer-1.5-30B`

## Weight files

```bash
hf download Corban1620/WELQ-Muse-Glimmer-1.5-30B --revision 2.5bpw --local-dir ./welq-2.5bpw
```

The `assistant/muse_assistant_welq.safetensors` file in this branch is the locked 4.0 bpw DFlash-2 assistant draft for this 2.5 bpw model.

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.122763 | 2.4098 | 91.07 |
| Code Editing | 0.021666 | 1.7222 | 95.77 |
| Code Generation | 0.025429 | 1.7178 | 95.94 |
| General Chat | 0.140080 | 3.2860 | 89.70 |
| Mathematics | 0.011549 | 1.8870 | 97.34 |
| Multi-Turn Chat | 0.195970 | 3.6505 | 86.81 |
| Short Chat | 0.293564 | 7.3449 | 82.29 |
| Tools (Multi-Step) | 0.038535 | 1.3408 | 98.26 |
| Tools (No-Call) | 0.120209 | 2.4903 | 90.53 |
| Tools (Parallel) | 0.094628 | 2.6125 | 93.34 |
| Tools (Single) | 0.042844 | 1.9877 | 95.10 |
| **Mean / Overall** | **0.091895** | **2.3317** | **92.72** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-Muse-Glimmer-1.5-30B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
