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

# Nemotron-Cascade-3-30B-A3B — WELQ v1.0.0

**Nemotron-Cascade-3-30B-A3B** is a hybrid Mamba-2 / MoE / attention 30B model. Quantized with **WELQ v1.0.0**, tier **Ultra**.

## Branches / Checkpoints

This repository contains all locked weights for the family as zero-pickle `.safetensors` branches:

| Branch | BPW | WELQ version | Tier | Checkpoint format | Text bytes |
|---|---:|---|---|---|---:|
| `2.0bpw` | 2.0 | 1.0.0 | Ultra | `welq_nemotron_cascade3_ultra_v151` | 8,923,007,800 |
| `2.25bpw` | 2.25 | 1.0.0 | Ultra | `welq_nemotron_cascade3_ultra_v151` | 9,919,879,480 |
| `2.5bpw` | 2.5 | 1.0.0 | Ultra | `welq_nemotron_cascade3_ultra_v151` | 10,916,150,300 |
| `3.0bpw` | 3.0 | 1.0.0 | Ultra | `welq_nemotron_cascade3_ultra_exp141` | 12,953,279,876 |

```bash
hf download Corban1620/WELQ-Nemotron-Cascade-3-30B-A3B --revision 2.0bpw --local-dir ./welq-model
```

## Evaluation — 11-domain suite

All values are from the frozen 11-domain evaluation suite (11 domains; KLD in nats/token, quantized-model PPL, Top-1 teacher agreement). The **Mean / Overall** row is the token-weighted overall metric across the suite.

### `2.0bpw` — 2.0 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `welq_nemotron_cascade3_ultra_v151`
- Quantization tier: **Ultra** (`ultra`)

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

### `2.25bpw` — 2.25 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `welq_nemotron_cascade3_ultra_v151`
- Quantization tier: **Ultra** (`ultra`)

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

### `2.5bpw` — 2.5 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `welq_nemotron_cascade3_ultra_v151`
- Quantization tier: **Ultra** (`ultra`)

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

### `3.0bpw` — 3.0 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `welq_nemotron_cascade3_ultra_exp141`
- Quantization tier: **Ultra** (`ultra (Col128 T=64, 64K context)`)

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

## Evaluation protocol and honest notes

- Suite: 11 domains (Agentic Coding, Code Editing, Code Generation, General Chat, Mathematics, Multi-Turn Chat, Short Chat, Tools (Multi-Step), Tools (No-Call), Tools (Parallel), Tools (Single)); metrics are KLD, PPL and Top-1 agreement against the BF16 teacher.
- WELQ version: **1.0.0**; tier: **Ultra**. These are locked checkpoints and were not modified by the release.
- Honest quality notes: NemoChonk 2.50 has WT2 PPL/median-KL misses vs sc260 and WT2 PPL miss vs v146; Cascade-3 loses to Honkware SC on quality while its Mean-KL ladder passes; Muse-Glimmer loses PPL to Honkware while winning Mean/Median KL and Top-1. See the release evidence for full comparisons.

## Usage

```bash
hf download Corban1620/WELQ-Nemotron-Cascade-3-30B-A3B --revision 2.0bpw --local-dir ./welq-model
welq serve ./welq-model --spec-mode auto --host 127.0.0.1 --port 8080
```

WELQ v1.0.0 release evidence: `exp_opt/exp_opt166/README.md` / `RELEASE_v1.0.md` in the WELQ repository. Engine license: AGPL-3.0; base model weights remain subject to their upstream licenses.
