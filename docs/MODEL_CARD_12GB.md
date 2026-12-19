# WELQ-Qwen4-35B-A3B-12GB

Zero-pickle `safetensors` + `welq_config.json` release for Qwen4-35B-A3B on a single
AMD RX 9070 XT (gfx1201, 16 GB VRAM). Checkpoint tag `welq_v128` (v128).

## Verified quality (Mia-11 full, 160 conversations / 116,007 official assistant tokens)

- Overall: KL **0.072341**, Top-1 **93.612%**, PPL **2.1404**, BF16 PPL 2.1493.
- Baseline Mia EXL3-v2-12GB: 0.088267 / 93.016% / 2.1266.

| domain | tokens | WELQ-Qwen4-35B-A3B-12GB KL | Top-1 | PPL | mia_exl3_12gb KL |
| --- | --- | --- | --- | --- | --- |
| Tools (Parallel) | 6891 | 0.099014 | 93.905 | 2.5192 | 0.105772 |
| Tools (Single) | 9266 | 0.080706 | 93.697 | 2.3366 | 0.099739 |
| Code Generation | 12754 | 0.033948 | 95.499 | 1.8247 | 0.042436 |
| Mathematics | 11109 | 0.050473 | 96.084 | 1.7654 | 0.096502 |
| Code Editing | 12349 | 0.034938 | 95.441 | 1.7981 | 0.043307 |
| Tools (Multi-Step) | 9367 | 0.041507 | 97.182 | 1.9002 | 0.052735 |
| General Chat | 9606 | 0.091156 | 91.599 | 2.6112 | 0.106208 |
| Tools (No-Call) | 15673 | 0.062408 | 92.790 | 1.9836 | 0.069961 |
| Multi-Turn Chat | 15927 | 0.082680 | 90.902 | 2.6689 | 0.092080 |
| Agentic Coding | 10422 | 0.160755 | 91.652 | 2.1593 | 0.197408 |
| Short Chat | 2643 | 0.114269 | 88.120 | 3.3482 | 0.114934 |

## Checkpoint format & exact bytes

- Zero-pickle directory: `layer_XX.safetensors`, `non_layer.safetensors`, `lm_head_int6.safetensors`,
  `engram_v2.bin` + `engram_meta.json`, `welq_config.json`, `SHA256SUMS`; optional `mtp_welq.safetensors` / `vision_welq.safetensors`.
- GPU text excluding lm_head: **10,896,076,800 B** (10.148 GiB);
  including INT6 lm_head: **11,277,992,960 B** (10.503 GiB).
- Layers stored **9,870,553,088 B**; INT6 lm_head **381,916,160 B**;
  WELQ-Engram-v2 table **10,560,236,544 B** (SHA256 `6e2b13a51db6e9aa534b2d930d5c28b402c33470aa1d41f0192e2d837dec99b7`).
- 40/40 layers `bit_error_max=0.0`, 410 repack checks equal; recipe `C3_25only_P4`;
  expert rate counts 2.0/2.5/3.0 = 9160/1080/0.

## Long context, speed and multimodal

- 256K INT4 KV NIAH: **3/3** exact passkeys; prefill min **629.0 tok/s**;
  heated K=0/K=2 MTP **101.62/161.54 tok/s**; peak VRAM **14.374/14.514 GiB** reserved (budget 15.3 GiB).
- 24-prompt Mia-11 smoke `T=0.6, top_p=0.95` MTP tok/s: K=0 **124.07** (exp132 123.84), K=2 **163.86** (exp132 165.07); honest measured wall throughput.
- Shared BF16 vision tower: `vision_welq.pt` **0.8319 GiB** (893,244,337 B, <=0.85 GiB);
  feature parity cos **1.000000** / rel **0.00e+00** on 2 images;
  3-image VQA **3/3**, K0==K2 exact **144/144** tokens.
- Warmed `image_url` SSE TTFT **710.5 ms max** (<=950 ms) across 3 images; `--vision-cpu-offload` frees **0.8318 GiB** VRAM
  and fits 128K at **14.365 GiB** reserved with 3/3 visual QA.

## Quickstart (zero-pickle `welq`)
```bash
welq pull <hf_repo_id> --dst ./welq_v128
welq serve --checkpoint ./welq_v128 --mtp --mtp-path ./welq_v128/mtp_welq.safetensors --vision --vision-cpu-offload --kv-dtype int4 --max-ctx 262144
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

## Honest limitations

- Quantized 2.0–3.0 bpw text backbone; verify task quality on your workload. `response_format` JSON mode runs constrained K=0 generation (MTP disabled for that request).
- `--vision-cpu-offload` trades ~0.3–2.2 s image-encode staging latency for ~0.83 GiB VRAM headroom; normal `--vision` keeps the tower resident after startup warmup.
- Measured on RX 9070 XT / gfx1201; different GPUs/ROCm versions may require kernel build tuning. Zero-pickle format stores original tensor payloads bit-exactly.
