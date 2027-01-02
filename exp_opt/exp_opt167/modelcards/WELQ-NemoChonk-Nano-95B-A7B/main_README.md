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

# NemoChonk-Nano-95B-A7B — WELQ v1.0.0

**NemoChonk-Nano-95B-A7B** is a 95B sparse MoE model. Quantized with **WELQ v1.0.0**, tier **Ultra**.

## Branches / Checkpoints

This repository contains all locked weights for the family as zero-pickle `.safetensors` branches:

| Branch | BPW | WELQ version | Tier | Checkpoint format | Text bytes |
|---|---:|---|---|---|---:|
| `2.5bpw` | 2.50 | 1.0.0 | Ultra | `nemochonk_layer146` | 31,002,134,974 |
| `2.8bpw` | 2.80 | 1.0.0 | Ultra | `nemochonk_layer146` | 34,383,792,574 |
| `3.0bpw` | 3.00 | 1.0.0 | Ultra | `nemochonk_layer146` | 36,839,033,278 |

```bash
hf download Corban1620/WELQ-NemoChonk-Nano-95B-A7B --revision 2.5bpw --local-dir ./welq-model
```

## Evaluation — 11-domain suite

All values are from the frozen 11-domain evaluation suite (11 domains; KLD in nats/token, quantized-model PPL, Top-1 teacher agreement). The **Mean / Overall** row is the token-weighted overall metric across the suite.

### `2.5bpw` — 2.50 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `nemochonk_layer146`
- Quantization tier: **Ultra** (`ultra_col256_multibpw`)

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

### `2.8bpw` — 2.80 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `nemochonk_layer146`
- Quantization tier: **Ultra** (`ultra_col256_multibpw`)

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.018956 | 2.0378 | 96.46 |
| Code Editing | 0.002675 | 1.7920 | 98.23 |
| Code Generation | 0.003931 | 1.6109 | 98.52 |
| General Chat | 0.009502 | 2.2456 | 96.76 |
| Mathematics | 0.007754 | 1.5847 | 98.45 |
| Multi-Turn Chat | 0.008916 | 2.3297 | 96.51 |
| Short Chat | 0.034178 | 4.8971 | 92.67 |
| Tools (Multi-Step) | 0.002078 | 1.3321 | 99.39 |
| Tools (No-Call) | 0.010091 | 1.8075 | 96.79 |
| Tools (Parallel) | 0.006433 | 2.2910 | 97.36 |
| Tools (Single) | 0.004262 | 1.9112 | 98.12 |
| **Mean / Overall** | **0.008016** | **1.8865** | **97.55** |

### `3.0bpw` — 3.00 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `nemochonk_layer146`
- Quantization tier: **Ultra** (`ultra_col256_multibpw`)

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

## Evaluation protocol and honest notes

- Suite: 11 domains (Agentic Coding, Code Editing, Code Generation, General Chat, Mathematics, Multi-Turn Chat, Short Chat, Tools (Multi-Step), Tools (No-Call), Tools (Parallel), Tools (Single)); metrics are KLD, PPL and Top-1 agreement against the BF16 teacher.
- WELQ version: **1.0.0**; tier: **Ultra**. These are locked checkpoints and were not modified by the release.
- Honest quality notes: NemoChonk 2.50 has WT2 PPL/median-KL misses vs sc260 and WT2 PPL miss vs v146; Cascade-3 loses to Honkware SC on quality while its Mean-KL ladder passes; Muse-Glimmer loses PPL to Honkware while winning Mean/Median KL and Top-1. See the release evidence for full comparisons.

## Usage

```bash
hf download Corban1620/WELQ-NemoChonk-Nano-95B-A7B --revision 2.5bpw --local-dir ./welq-model
welq serve ./welq-model --spec-mode auto --host 127.0.0.1 --port 8080
```

WELQ v1.0.0 release evidence: `exp_opt/exp_opt166/README.md` / `RELEASE_v1.0.md` in the WELQ repository. Engine license: AGPL-3.0; base model weights remain subject to their upstream licenses.
