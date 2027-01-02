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
base_model: Qwen/Qwen4-35B-A3B
welq_version: "1.0.0"
welq_tier: Ultra
---

# Qwen4-35B-A3B — WELQ v1.0.0 `2.25bpw`

**Qwen4-35B-A3B** is a 35B sparse MoE model with GDN/QSA attention, WELQ-Engram and a vision tower. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra (multi-BPW Col256, Stage3, TB_circ)`)
- **Branch:** `2.25bpw` (2.25 bpw)
- **Checkpoint format:** `welq_qwen4_safetensors_v1`
- **Base model:** `Qwen/Qwen4-35B-A3B`

## Weight files

```bash
hf download Corban1620/WELQ-Qwen4-35B-A3B --revision 2.25bpw --local-dir ./welq-2.25bpw
```

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Tools (Parallel) | 0.086432 | 2.5520 | 94.15 |
| Tools (Single) | 0.073627 | 2.4459 | 94.13 |
| Code Generation | 0.026597 | 1.8138 | 95.93 |
| Mathematics | 0.045953 | 1.7487 | 96.40 |
| Code Editing | 0.026849 | 1.8037 | 95.75 |
| Tools (Multi-Step) | 0.044976 | 1.9106 | 96.98 |
| General Chat | 0.072047 | 2.6051 | 92.56 |
| Tools (No-Call) | 0.049187 | 1.9957 | 93.66 |
| Multi-Turn Chat | 0.062488 | 2.6372 | 91.98 |
| Agentic Coding | 0.137352 | 2.1443 | 92.22 |
| Short Chat | 0.077348 | 3.3594 | 90.62 |
| **Mean / Overall** | **0.060122** | **2.1448** | **94.21** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-Qwen4-35B-A3B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
