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

# Qwen4-35B-A3B — WELQ v1.0.0 `3.0bpw`

**Qwen4-35B-A3B** is a 35B sparse MoE model with GDN/QSA attention, WELQ-Engram and a vision tower. Quantized with **WELQ v1.0.0**, tier **Ultra**.

- **WELQ version:** 1.0.0
- **Tier:** Ultra (`ultra (multi-BPW Col256, Stage3, TB_circ)`)
- **Branch:** `3.0bpw` (3.0 bpw)
- **Checkpoint format:** `welq_qwen4_safetensors_v1`
- **Base model:** `Qwen/Qwen4-35B-A3B`

## Weight files

```bash
hf download Corban1620/WELQ-Qwen4-35B-A3B --revision 3.0bpw --local-dir ./welq-3.0bpw
```

## Evaluation — 11-domain suite

KLD is nats/token; PPL is quantized-model perplexity; Top-1 is teacher agreement. **Mean / Overall** is token-weighted across the 11-domain suite.

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Tools (Parallel) | 0.066466 | 2.4541 | 94.59 |
| Tools (Single) | 0.060706 | 2.2766 | 95.23 |
| Code Generation | 0.016903 | 1.8207 | 96.91 |
| Mathematics | 0.038478 | 1.7715 | 96.57 |
| Code Editing | 0.017704 | 1.7901 | 96.56 |
| Tools (Multi-Step) | 0.031947 | 1.8243 | 97.49 |
| General Chat | 0.044945 | 2.6510 | 93.91 |
| Tools (No-Call) | 0.025340 | 1.9783 | 95.35 |
| Multi-Turn Chat | 0.032843 | 2.6459 | 94.04 |
| Agentic Coding | 0.085882 | 2.1031 | 93.75 |
| Short Chat | 0.040253 | 3.3461 | 92.47 |
| **Mean / Overall** | **0.039091** | **2.1191** | **95.38** |

## Notes

- WELQ v1.0.0, tier **Ultra**. Locked checkpoint; weights are zero-pickle `.safetensors` with `SHA256SUMS`.
- Model card overview for all branches: `https://huggingface.co/Corban1620/WELQ-Qwen4-35B-A3B`
- Honest limitations and full cross-family evidence are in the WELQ release documentation.
- Base model weights remain subject to their upstream license; WELQ engine is AGPL-3.0.
