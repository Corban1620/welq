# WELQ-Qwen4-35B-A3B-16GB

Zero-pickle `safetensors` + `welq_config.json` release for Qwen4-35B-A3B on a single
AMD RX 9070 XT (gfx1201, 16 GB VRAM). Checkpoint tag `welq_v127` (v127).

## Verified quality (Mia-11 full, 160 conversations / 116,007 official assistant tokens)

- Overall: KL **0.047503**, Top-1 **94.962%**, PPL **2.1311**, BF16 PPL 2.1493.
- Baseline Mia EXL3-v2-16GB / v3-16GB: 0.058186 / 94.466% / 2.1519; 0.060386 / 94.278% / 2.1407.

| domain | tokens | WELQ-Qwen4-35B-A3B-16GB KL | Top-1 | PPL | mia_v2_16gb KL | mia_v3_16gb KL |
| --- | --- | --- | --- | --- | --- | --- |
| Tools (Parallel) | 6891 | 0.074372 | 94.660 | 2.5382 | 0.095612 | 0.101580 |
| Tools (Single) | 9266 | 0.068483 | 94.626 | 2.3722 | 0.078072 | 0.078953 |
| Code Generation | 12754 | 0.022123 | 96.456 | 1.8127 | 0.024801 | 0.024373 |
| Mathematics | 11109 | 0.040954 | 96.480 | 1.7585 | 0.063693 | 0.071353 |
| Code Editing | 12349 | 0.022598 | 96.348 | 1.7988 | 0.025159 | 0.025859 |
| Tools (Multi-Step) | 9367 | 0.039250 | 96.989 | 1.8824 | 0.042886 | 0.045876 |
| General Chat | 9606 | 0.054252 | 93.504 | 2.5498 | 0.069448 | 0.070008 |
| Tools (No-Call) | 15673 | 0.034232 | 94.794 | 2.0008 | 0.041630 | 0.040536 |
| Multi-Turn Chat | 15927 | 0.043194 | 93.445 | 2.6419 | 0.049364 | 0.053267 |
| Agentic Coding | 10422 | 0.104956 | 93.341 | 2.1139 | 0.129164 | 0.132655 |
| Short Chat | 2643 | 0.053076 | 91.487 | 3.3360 | 0.067915 | 0.069008 |

## Checkpoint format & exact bytes

- Zero-pickle directory: `layer_XX.safetensors`, `non_layer.safetensors`, `lm_head_int6.safetensors`,
  `engram_v2.bin` + `engram_meta.json`, `welq_config.json`, `SHA256SUMS`; optional `mtp_welq.safetensors` / `vision_welq.safetensors`.
- GPU text excluding lm_head: **12,909,342,720 B** (12.023 GiB);
  including INT6 lm_head: **13,291,258,880 B** (12.378 GiB).
- Layers stored **11,883,819,008 B**; INT6 lm_head **381,916,160 B**;
  WELQ-Engram-v2 table **10,560,236,544 B** (SHA256 `6e2b13a51db6e9aa534b2d930d5c28b402c33470aa1d41f0192e2d837dec99b7`).
- 40/40 layers `bit_error_max=0.0`, 490 repack checks equal; recipe `B2_Fair_25dem`;
  expert rate counts 2.0/2.5/3.0 = 1000/7160/2080.

## Long context, speed and multimodal

- 128K INT4 KV NIAH: **3/3** exact passkeys; prefill min **750.2 tok/s**;
  heated K=0/K=2 MTP **106.53/161.36 tok/s**; peak VRAM **14.686/14.768 GiB** reserved (budget 15.3 GiB).
- 24-prompt Mia-11 smoke `T=0.6, top_p=0.95` MTP tok/s: K=0 **121.89** (exp132 121.92), K=2 **157.73** (exp132 157.98); honest measured wall throughput.
- Shared BF16 vision tower: `vision_welq.pt` **0.8319 GiB** (893,244,337 B, <=0.85 GiB);
  feature parity cos **1.000000** / rel **0.00e+00** on 2 images;
  3-image VQA **3/3**, K0==K2 exact **144/144** tokens.
- Warmed `image_url` SSE TTFT **710.5 ms max** (<=950 ms) across 3 images; `--vision-cpu-offload` frees **0.8318 GiB** VRAM
  and fits 128K at **14.365 GiB** reserved with 3/3 visual QA.

## Quickstart (zero-pickle `welq`)
```bash
welq pull <hf_repo_id> --dst ./welq_v127
welq serve --checkpoint ./welq_v127 --mtp --mtp-path ./welq_v127/mtp_welq.safetensors --vision --vision-cpu-offload --kv-dtype int4 --max-ctx 131072
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

## Honest limitations

- Quantized 2.0–3.0 bpw text backbone; verify task quality on your workload. `response_format` JSON mode runs constrained K=0 generation (MTP disabled for that request).
- `--vision-cpu-offload` trades ~0.3–2.2 s image-encode staging latency for ~0.83 GiB VRAM headroom; normal `--vision` keeps the tower resident after startup warmup.
- Measured on RX 9070 XT / gfx1201; different GPUs/ROCm versions may require kernel build tuning. Zero-pickle format stores original tensor payloads bit-exactly.
