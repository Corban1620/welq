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

# Muse-Glimmer-1.5-30B — WELQ v1.0.0

**Muse-Glimmer-1.5-30B** is a dense 30B model with a 4.0 bpw DFlash-2 assistant draft. Quantized with **WELQ v1.0.0**, tier **Ultra**.

## Branches / Checkpoints

This repository contains all locked weights for the family as zero-pickle `.safetensors` branches:

| Branch | BPW | WELQ version | Tier | Checkpoint format | Text bytes |
|---|---:|---|---|---|---:|
| `2.5bpw` | 2.5 | 1.0.0 | Ultra | `welq_muse_safetensors_v1` | 11,577,705,728 |
| `2.0bpw` | 2.0 | 1.0.0 | Ultra | `welq_muse_safetensors_v1` | 9,914,984,320 |
| `2.25bpw` | 2.25 | 1.0.0 | Ultra | `welq_muse_safetensors_v1` | 10,745,653,120 |
| `3.0bpw` | 3.0 | 1.0.0 | Ultra | `welq_muse_safetensors_v1` | 13,094,102,912 |

The Muse repository `2.5bpw` branch also includes the locked `assistant/muse_assistant_welq.safetensors` (4.0 bpw DFlash-2 draft).

```bash
hf download Corban1620/WELQ-Muse-Glimmer-1.5-30B --revision 2.5bpw --local-dir ./welq-model
```

## Evaluation — 11-domain suite

All values are from the frozen 11-domain evaluation suite (11 domains; KLD in nats/token, quantized-model PPL, Top-1 teacher agreement). The **Mean / Overall** row is the token-weighted overall metric across the suite.

### `2.5bpw` — 2.5 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `welq_muse_safetensors_v1`
- Quantization tier: **Ultra** (`ultra (32-step TB_circ)`)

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

### `2.0bpw` — 2.0 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `welq_muse_safetensors_v1`
- Quantization tier: **Ultra** (`ultra (32-step TB_circ, Col256)`)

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

### `2.25bpw` — 2.25 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `welq_muse_safetensors_v1`
- Quantization tier: **Ultra** (`ultra (32-step TB_circ, Col256)`)

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.149154 | 2.4105 | 90.44 |
| Code Editing | 0.028335 | 1.6805 | 95.74 |
| Code Generation | 0.030714 | 1.6931 | 95.43 |
| General Chat | 0.196226 | 3.0853 | 88.15 |
| Mathematics | 0.019711 | 1.8729 | 97.03 |
| Multi-Turn Chat | 0.291407 | 3.3791 | 84.33 |
| Short Chat | 0.394113 | 6.5314 | 78.31 |
| Tools (Multi-Step) | 0.051269 | 1.3288 | 98.22 |
| Tools (No-Call) | 0.144610 | 2.3179 | 89.33 |
| Tools (Parallel) | 0.112741 | 2.4575 | 92.16 |
| Tools (Single) | 0.066653 | 1.9941 | 94.68 |
| **Mean / Overall** | **0.123837** | **2.2479** | **91.74** |

### `3.0bpw` — 3.0 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `welq_muse_safetensors_v1`
- Quantization tier: **Ultra** (`ultra (32-step TB_circ, Col256)`)

| Domain | KLD (nats/token) | PPL | Top-1 (%) |
|---|---:|---:|---:|
| Agentic Coding | 0.060434 | 2.2469 | 94.43 |
| Code Editing | 0.009699 | 1.6883 | 97.29 |
| Code Generation | 0.009535 | 1.7065 | 97.59 |
| General Chat | 0.094461 | 3.1889 | 92.04 |
| Mathematics | 0.006841 | 1.8901 | 98.23 |
| Multi-Turn Chat | 0.116675 | 3.6588 | 89.91 |
| Short Chat | 0.191275 | 7.0976 | 85.80 |
| Tools (Multi-Step) | 0.018598 | 1.3051 | 98.81 |
| Tools (No-Call) | 0.065149 | 2.3803 | 94.00 |
| Tools (Parallel) | 0.051493 | 2.4451 | 94.94 |
| Tools (Single) | 0.027831 | 1.9596 | 96.74 |
| **Mean / Overall** | **0.052843** | **2.2715** | **94.89** |

## Evaluation protocol and honest notes

- Suite: 11 domains (Agentic Coding, Code Editing, Code Generation, General Chat, Mathematics, Multi-Turn Chat, Short Chat, Tools (Multi-Step), Tools (No-Call), Tools (Parallel), Tools (Single)); metrics are KLD, PPL and Top-1 agreement against the BF16 teacher.
- WELQ version: **1.0.0**; tier: **Ultra**. These are locked checkpoints and were not modified by the release.
- Honest quality notes: NemoChonk 2.50 has WT2 PPL/median-KL misses vs sc260 and WT2 PPL miss vs v146; Cascade-3 loses to Honkware SC on quality while its Mean-KL ladder passes; Muse-Glimmer loses PPL to Honkware while winning Mean/Median KL and Top-1. See the release evidence for full comparisons.

## Usage

```bash
hf download Corban1620/WELQ-Muse-Glimmer-1.5-30B --revision 2.5bpw --local-dir ./welq-model
welq serve ./welq-model --spec-mode auto --host 127.0.0.1 --port 8080
```

WELQ v1.0.0 release evidence: `exp_opt/exp_opt166/README.md` / `RELEASE_v1.0.md` in the WELQ repository. Engine license: AGPL-3.0; base model weights remain subject to their upstream licenses.
