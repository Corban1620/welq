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

# Qwen4-35B-A3B — WELQ v1.0.0

**Qwen4-35B-A3B** is a 35B sparse MoE model with GDN/QSA attention, WELQ-Engram and a vision tower. Quantized with **WELQ v1.0.0**, tier **Ultra**.

## Branches / Checkpoints

This repository contains all locked weights for the family as zero-pickle `.safetensors` branches:

| Branch | BPW | WELQ version | Tier | Checkpoint format | Text bytes |
|---|---:|---|---|---|---:|
| `2.25bpw` | 2.25 | 1.0.0 | Ultra | `welq_qwen4_safetensors_v1` | 11,907,723,264 |
| `3.0bpw` | 3.0 | 1.0.0 | Ultra | `welq_qwen4_safetensors_v1` | 14,924,574,720 |

```bash
hf download Corban1620/WELQ-Qwen4-35B-A3B --revision 2.25bpw --local-dir ./welq-model
```

## Evaluation — 11-domain suite

All values are from the frozen 11-domain evaluation suite (11 domains; KLD in nats/token, quantized-model PPL, Top-1 teacher agreement). The **Mean / Overall** row is the token-weighted overall metric across the suite.

### `2.25bpw` — 2.25 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `welq_qwen4_safetensors_v1`
- Quantization tier: **Ultra** (`ultra (multi-BPW Col256, Stage3, TB_circ)`)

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

### `3.0bpw` — 3.0 bpw, WELQ v1.0.0, Ultra

- Checkpoint format: `welq_qwen4_safetensors_v1`
- Quantization tier: **Ultra** (`ultra (multi-BPW Col256, Stage3, TB_circ)`)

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

## Evaluation protocol and honest notes

- Suite: 11 domains (Agentic Coding, Code Editing, Code Generation, General Chat, Mathematics, Multi-Turn Chat, Short Chat, Tools (Multi-Step), Tools (No-Call), Tools (Parallel), Tools (Single)); metrics are KLD, PPL and Top-1 agreement against the BF16 teacher.
- WELQ version: **1.0.0**; tier: **Ultra**. These are locked checkpoints and were not modified by the release.
- Honest quality notes: NemoChonk 2.50 has WT2 PPL/median-KL misses vs sc260 and WT2 PPL miss vs v146; Cascade-3 loses to Honkware SC on quality while its Mean-KL ladder passes; Muse-Glimmer loses PPL to Honkware while winning Mean/Median KL and Top-1. See the release evidence for full comparisons.

## Usage

```bash
hf download Corban1620/WELQ-Qwen4-35B-A3B --revision 2.25bpw --local-dir ./welq-model
welq serve ./welq-model --spec-mode auto --host 127.0.0.1 --port 8080
```

WELQ v1.0.0 release evidence: `exp_opt/exp_opt166/README.md` / `RELEASE_v1.0.md` in the WELQ repository. Engine license: AGPL-3.0; base model weights remain subject to their upstream licenses.
