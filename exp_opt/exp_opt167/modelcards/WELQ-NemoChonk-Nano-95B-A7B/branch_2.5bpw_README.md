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

# NemoChonk-Nano-95B-A7B — WELQ v1.0.0 `2.5bpw`

**NemoChonk-Nano-95B-A7B** is a 95B sparse MoE model. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra_col256_multibpw`)
- **Branch:** `2.5bpw` (2.50 bpw)
- **Checkpoint format:** `nemochonk_layer146`
- **Base model:** `mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF`

## Weight files

```bash
hf download Corban1620/WELQ-NemoChonk-Nano-95B-A7B --revision 2.5bpw --local-dir ./welq-2.5bpw
```

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.029631 | 2.0784 | 95.97 |
| Code Editing | 0.004513 | 1.7902 | 97.50 |
| Code Generation | 0.006907 | 1.6072 | 97.85 |
| General Chat | 0.015812 | 2.2491 | 95.84 |
| Mathematics | 0.011149 | 1.5839 | 98.48 |
| Multi-Turn Chat | 0.015300 | 2.3137 | 95.72 |
| Short Chat | 0.045759 | 4.8000 | 92.38 |
| Tools (Multi-Step) | 0.003004 | 1.3317 | 99.21 |
| Tools (No-Call) | 0.017174 | 1.8152 | 96.33 |
| Tools (Parallel) | 0.011407 | 2.2845 | 95.76 |
| Tools (Single) | 0.006927 | 1.9084 | 97.84 |
| **Mean / Overall** | **0.012877** | **1.8866** | **97.01** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-NemoChonk-Nano-95B-A7B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
