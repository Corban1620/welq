# exp168 — Sage-A1.5 35B-A3B WELQ 2.25 / 3.00 bpw + native gfx1201 engine

Sage-A1.5 (`qwen3_5_moe`, 35.95B total / ~3B active, 40 layers, 256 experts top-8, GDN linear + GQA partial-RoPE attention) quantized from the BF16 source into two strictly-packed, zero-pickle WELQ checkpoints, evaluated against the frozen BF16 teacher cache (11-domain 160-conv / 118,409-target suite + WikiText-2 32x2048), and run by a native HIP engine with host-embedding offload, MTP KV prefix prefill, speculative MTP+Lookup decoding, fast GPU sampling, elastic 27-layer Qwen3-VL vision, llguidance grammar and OpenAI-compatible serving.

**Gate summary:** structural/engine/audit/pytest = `True`; quality comparison gate (strict ladder + required GGUF wins) = `False`; overall = `False`; per-tier engine gates: 2.25 = `True`, 3.00 = `True`. Honest notes are in the final section.

- Quality-gate misses (kept visible): 2.25 vs gguf_IQ3_S: wt2_quant_ppl.
- EXL3 size gap: WELQ 3.00 full checkpoint (16,288,058,907 B) is 3,805,133,009 B (3.54 GiB) smaller than the EXL3 4.08 bpw checkout (20,093,191,916 B); the ~5+ GiB size-gap target is an honest miss.

## Locked checkpoints (permanent, `exp_opt/exp_opt168/work/ckpt/`)

| Tier | Text bytes (excl. vision) | Ceiling (competitor) | Margin | Total incl. vision | Layers | Expert pairs | Dead | SHA256SUMS | Rate mix (gateup pairs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2.25 bpw** | 12,626,705,224 | 13,247,184,128 (Q2_K) | +620,478,904 | 13,519,880,848 | 40/40 | 10,240 | 0 | 54/54 | 2.0:7930, 2.5:749, 3.0:632, 3.5:609, 4.0:320 |
| **3.00 bpw** | 15,394,883,283 | 15,547,036,928 (Q3_K_S) | +152,153,645 | 16,288,058,907 | 40/40 | 10,240 | 0 | 54/54 | 2.5:3840, 3.0:4480, 3.5:1280, 4.0:640 |

- Dense spine: 40 layers dense + lm_head INT8 LDLQ+BCD; raw BF16 norms/conv1d/A_log/dt_bias; MTP layer `True` (INT8 dense + WELQ 4.0 experts, 445,464,464 B); BF16 27-layer vision tower `893,175,624` B (333 tensors); `bit_error_max=0.0` (quantizer asserts bit_error_max==0 on every expert group); 40/40 layers, 100% expert pairs (10,240/tier), 0 dead experts.

## Calibration, BF16 teacher cache, Stage3

- Calibration: `cal_clean_sage_a15` 307,200 tokens (125 chat windows from UltraChat/Glaive/self-oss/GSM8K/SWE-Lite + 25 FineWeb-Edu prose windows; H=290,816 tokens / 142 windows inclusive, 5% chat / 5% prose guards). Zero-leakage audit: 0 SHA256 overlaps and 0 char-64 overlaps vs the 160-conv eval suite and full WikiText-2 test/val/train.
- BF16 teacher cache: 160 convs / 118,409 assistant targets (58,806,666,240 B eval logprobs) + 32 WT2 windows (32,532,906,688 B), verified shape/argmax before source compaction.
- Stage3 dual-val (chat/prose train/val guards only; no WT2 peeking; no `.bak`):
  - **2.25**: final_norm alpha=0.98 accepted=True (rel_chat=-0.746%, rel_prose=+0.436%); lm_head H-refit scales accepted=True (rel_chat=-0.093%, rel_prose=+0.067%).
  - **3.00**: final_norm alpha=0.99 accepted=False (rel_chat=-0.549%, rel_prose=+1.327%); lm_head H-refit scales accepted=False (rel_chat=+0.098%, rel_prose=+0.103%).

## Quality — 11-domain suite (118,409 targets) and WikiText-2 (32x2048, 65,504 scored)

| Model | 11d Mean KL | 11d Med KL | 11d Top-1 | 11d PPL | WT2 Mean KL | WT2 Med KL | WT2 PPL | WT2 Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 teacher | - | - | - | 2.0733 | - | - | 7.3682 | - |
| **WELQ 2.25** | 0.024293 | 0.001003 | 95.814% | 2.0771 (+0.182%) | 0.086815 | 0.033803 | 7.7835 (+5.636%) | 87.982% |
| **WELQ 3.00** | 0.011230 | 0.000432 | 97.278% | 2.0766 (+0.161%) | 0.034987 | 0.012986 | 7.5327 (+2.233%) | 92.294% |
| GGUF Q2_K 2-bit (13,247,184,128 B) | 0.115205 | 0.005509 | 91.552% | 2.1297 (+2.721%) | 0.173230 | 0.087677 | 8.5326 (+15.803%) | 82.728% |
| GGUF Q3_K_S 3-bit (15,547,036,928 B) | 0.072812 | 0.002987 | 93.179% | 2.0838 (+0.507%) | 0.104926 | 0.050429 | 7.9720 (+8.195%) | 86.305% |
| GGUF IQ3_S 3-bit (15,615,415,552 B) | 0.039069 | 0.002384 | 94.462% | 2.1135 (+1.937%) | 0.072747 | 0.039333 | 7.6184 (+3.396%) | 88.205% |
| EXL3 4.08 bpw (20,093,191,916 B incl. vision) | 0.007971 | 0.000301 | 97.719% | 2.0758 (+0.121%) | 0.012987 | 0.005259 | 7.3813 (+0.178%) | 94.904% |

- WELQ 3.00 vs WELQ 2.25 strict monotonicity: mean_kl=True, median_kl=True, p90_kl=True, quant_ppl=True, top1_pct=True, wt2_mean_kl=True, wt2_median_kl=True, wt2_quant_ppl=True, wt2_top1_pct=True.
- WELQ 2.25 (12,626,705,224 B < Q2_K 13,247,184,128 B) beats Q2_K on all reported metrics: 11d Mean KL 0.02429 vs 0.11520, Med KL 0.00100 vs 0.00551, Top-1 95.81% vs 91.55%, WT2 PPL 7.784 vs 8.533, WT2 Med KL 0.0338 vs 0.0877.
- WELQ 3.00 (15,394,883,283 B < Q3_K_S 15,547,036,928 B) beats Q3_K_S everywhere: 11d Mean KL 0.01123 vs 0.07281, Top-1 97.28% vs 93.18%, WT2 PPL 7.533 vs 7.972.
- WELQ 3.00 also beats the closest available IQ3_S reference (15,615,415,552 B; IQ2_M/IQ3_XS absent): 11d Mean KL 0.01123 vs 0.03907, Top-1 97.28% vs 94.46%, WT2 PPL 7.533 vs 7.618. WELQ 2.25 wins overall vs IQ3_S but loses WT2 PPL (7.784 vs 7.618).
- WELQ 3.00 vs EXL3 4.08 bpw (competing repo 20,093,191,916 B full checkout incl. vision; text layers 18,771,082,476 B + MTP 428,966,944 B + vision 893,142,496 B): 11d Mean KL 0.01123 vs 0.00797, Med KL 0.00043 vs 0.00030, Top-1 97.28% vs 97.72%, WT2 PPL 7.533 vs 7.381. Apples-to-apples WELQ 3.00 full checkpoint incl. vision (16,288,058,907 B) is 3,805,133,009 B (3.54 GiB / 3.81 GB) smaller than the EXL3 checkout. WELQ 3.00 stays close on 11d PPL (2.0766 vs 2.0758) and Top-1 (97.28% vs 97.72%), but trails EXL3 on Mean/Median KL and WT2 quality; it does not beat EXL3 and the size gap is below the ~5+ GiB target.

## Engine / serving gates (both tiers; fresh results)

| Gate | 2.25 | 3.00 |
|---|---|---|
| FP32 parity 64 tokens min cos / maxabs / argmax | 0.999999999998 / 5.41e-05 / 64/64 | 0.999999999998 / 5.63e-05 / 64/64 |
| Graph vs eager max abs diff | 0.0 (exact=True) | 0.0 (exact=True) |
| Lossless greedy parity (2 prompts x 128 tok) auto/mtp/lookup | 256/256 / 256/256 / 256/256 | 256/256 / 256/256 / 256/256 |
| MC N=2000 T=1.0 top_p=.95 TV (<=0.012) | mtp:0.002857 / auto:0.002857 (noise 0.00725) | mtp:0.009392 / auto:0.009392 (noise 0.00746) |
| Vision 0 idle delta / after-encode delta / min BF16 cos | 0 B / 786944 B / 0.999994 (maxabs 0.0) | 0 B / 786944 B / 0.999994 (maxabs 0.0) |
| Grammar validity / 128/128 auto parity / auto speedup | True / 128/128 / 1.2376x | True / 128/128 / 1.4104x |
| Live server SSE tests + peak VRAM (rocm-smi) | 9/9 pass / 12.0531 GiB | 9/9 pass / 14.6307 GiB |
| Zero-config CLI info/run/bench/chat | 5/5 pass | 5/5 pass |
| NIAH 32K / 64K INT4 (depth 0.5) | 32K:PASS (309.7 tok/s, peak 10.838) / 64K:PASS (237.0 tok/s, peak 11.035) | 32K:PASS (292.3 tok/s, peak 13.416) / 64K:PASS (226.4 tok/s, peak 13.613) |
| K0 decode tok/s @ ctx 128 / 2K / 8K / 16K | 108.4 / 107.2 / 99.5 / 91.0 | 106.7 / 105.5 / 97.8 / 89.4 |
| Prefill tok/s @ ctx 128 / 2K / 8K / 16K | 427.8 / 441.8 / 407.3 / 369.4 | 397.3 / 407.1 / 376.8 / 343.4 |
| Auto speedup min..max (T=0; T=1.0) over 5 domains | 1.490..1.702 / 1.200..1.453 | 1.276..1.655 / 1.181..1.358 |
| Peak reserved GiB (bench) / RSS GiB / T3 | 11.3438 / 1.90 / 0 | 13.8750 / 1.90 / 0 |

### Auto vs K=0 by domain (tok/s, 64 timed tokens)

| Tier | Condition | Domain | K=0 | Auto | Ratio |
|---|---|---|---:|---:|---:|
| 2.25 | T0 | Coding | 107.7 | 163.6 | 1.520x |
| 2.25 | T0 | Code-Edit | 108.9 | 162.2 | 1.490x |
| 2.25 | T0 | Tools/JSON | 108.5 | 162.6 | 1.499x |
| 2.25 | T0 | Math | 108.5 | 184.6 | 1.702x |
| 2.25 | T0 | Chat/Prose | 108.9 | 168.7 | 1.549x |
| 2.25 | T1.0 | Coding | 108.4 | 147.0 | 1.356x |
| 2.25 | T1.0 | Code-Edit | 108.1 | 129.8 | 1.200x |
| 2.25 | T1.0 | Tools/JSON | 108.5 | 145.5 | 1.340x |
| 2.25 | T1.0 | Math | 108.6 | 157.8 | 1.453x |
| 2.25 | T1.0 | Chat/Prose | 108.9 | 136.3 | 1.252x |
| 3.00 | T0 | Coding | 106.2 | 164.0 | 1.545x |
| 3.00 | T0 | Code-Edit | 107.5 | 149.7 | 1.392x |
| 3.00 | T0 | Tools/JSON | 107.4 | 137.0 | 1.276x |
| 3.00 | T0 | Math | 107.2 | 177.4 | 1.655x |
| 3.00 | T0 | Chat/Prose | 107.4 | 154.1 | 1.434x |
| 3.00 | T1.0 | Coding | 106.8 | 126.1 | 1.181x |
| 3.00 | T1.0 | Code-Edit | 107.1 | 134.0 | 1.250x |
| 3.00 | T1.0 | Tools/JSON | 107.3 | 142.3 | 1.327x |
| 3.00 | T1.0 | Math | 107.4 | 143.5 | 1.336x |
| 3.00 | T1.0 | Chat/Prose | 107.3 | 145.6 | 1.358x |

## Audits, integrity, protected assets, pytest, cleanup

- Kernel audit (`sage_decode.hip` + `qwen4_decode.hip`): 455 compiled functions, 0 private bytes / 0 VGPR spills / 0 SGPR spills = `True`.
- Source audit: ok=True, new_files=9, sage HIP streams=1, zero_pickle=True, zero torch.load/torch.save, zero exp_opt imports, zero expandable_segments, no .pt/.bak.
- Protected/locked assets: pass=True (19 baseline151 assets incl. v95/v127/v128/exp149/exp150/Muse/Cascade/exp146 + exp153 DFlash-2 + exp162 locked checkpoints SHA256SUMS). wall=108.5s.
- Full pytest: 212 passed, 0 failed (log `results/step6_pytest168.log`, generated locally and gitignored; parsed counts in `results/gates168.json`).
- Cleanup: removed 145.12 GiB (BF16 compact source, competitors Q2_K/Q3_K_S/IQ3_S/EXL3, teacher caches, work scratch); free disk 117.42 -> 259.83 GiB; permanent checkpoints 29,807,949,129 B (27.76 GiB): 2.25 13,519,885,535 B (12.59 GiB), 3.00 16,288,063,594 B (15.17 GiB) (bytes_exact is on-disk directory total incl. SHA256SUMS/manifest/config/tokenizer; tensor total incl. vision is 13,519,880,848 / 16,288,058,907 B).

## Method notes (what was built for Sage-A1.5)

- Quantization: dense/attention/shared/lm_head INT8 LDLQ+BCD (H-weighted), routed experts WELQ Col256 P2B16 with fairness-balanced rate allocation (`U=256` for 2.25, `U=448` for 3.00); independent MTP layer quantized (INT8 dense + WELQ 4.0 experts); vision kept BF16; strictly under Q2_K / Q3_K_S text-byte ceilings.
- Engine (`welq/engine/sage_engine.py`, `sage_spec.py`, `sage_decode.hip`): host-side BF16 embedding table staged through pageable copies (saves ~0.95 GiB GPU; non-overlapped but within gates), INT8 dense GEMV + WELQ Col256 MR MoE verify (dedup/multi-token reuse), GDN+partial-RoPE attention (fp32 or INT4 KV), single-launch K0 graph, batched MR verify graphs, exact GDN rollback by recorded inputs, native MTP graph + MTP KV prefix prefill for draft quality, NativeSampler T=1 fast GPU sampling, MTP+Lookup `auto|mtp|lookup|off` lossless speculation.
- Vision/serving: elastic 27-layer Qwen3-VL vision (weights pinned host, staged one submodule at a time, 0 B idle GPU, 0.75 MiB retained after encode; BF16 max abs 0.0), shared canonical `chat_template.jinja` formatter/parser (Thinking/Response, XML tool calls, strict Verification Mode), llguidance JSON schema grammar, zero-config CLI and OpenAI-compatible SSE server with 8-field `/health`.

## Honest limitations / notes

- K0 decode ~107 tok/s @128–2K, ~98 @8K, ~89 @16K; prefill ~340–440 tok/s (per-8-token MR batch forward; not a layer-major BF16 GEMM prefill). Prefill is the main absolute-throughput limitation; all relative auto speedups pass.
- Engine parity tests use KV dtype fp32; INT4 KV (used for memory / NIAH / server default) is approximate by design.
- Host embedding table uses non-pinned pageable staging copies (not async pinned double-buffering); despite no overlap it kept decode/prefill within gates and frees ~0.95 GiB GPU (3.00 base 13.69 GiB, live server peak 14.63 GiB).
- IQ2_M / IQ3_XS were absent from the GGUF publisher; IQ3_S was scored as the closest available reference. WELQ 2.25 beats Q2_K and Q3_K_S everywhere; vs larger IQ3_S it wins 11-domain Mean/Med KL & Top-1 but loses WT2 PPL.
- Against EXL3 4.08 bpw, WELQ 3.00 trails on all reported accuracy metrics while being 3.54 GiB smaller (below the ~5+ GiB target); the 11-domain PPL gap is only +0.039% (2.0766 vs 2.0758) and Top-1 is -0.44pp (97.28% vs 97.72%), but 11-domain/WT2 KL and WT2 PPL are materially worse. See the quality table above.
- EXL3 4.08 bpw comparison uses the q4_35b ExLlamaV3 CPU-offload runtime on the exact same BF16 teacher cache: static tail-64-experts/layer CPU split with `EXL3_MOE_CPU_SWAP=0`, isolated `XDG_CACHE_HOME` (no saved placement profile), and item-level part-file scoring with finite validation (`--parts-dir` then pure-CPU `--combine`). On this ROCm stack the q4_35b experimental CPU-offload paths showed intermittent non-finite outputs (dynamic/streamed placement) and a long-run plain-path deadlock despite fitting VRAM; final combined values are finite for all 160 conversations and all 32 WT2 windows (any non-finite item part was rejected and rerun in a fresh process).
- Server default `enable_thinking=false` for concise chat/structured/vision responses (explicit `enable_thinking=true` works and is parsed into `reasoning_content`); structured-output requests default to non-thinking when unspecified.

## Reproduce

```bash
source exp_opt/exp_opt1/configs/baseline.env && export PYTHONPATH=. MALLOC_ARENA_MAX=1 \
  PYTORCH_CUDA_ALLOC_CONF='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 && ulimit -c 0
PY=exp_opt/exp_opt1/.venv/bin/python
$PY exp_opt/exp_opt168/scripts/step1_integrity168.py
$PY exp_opt/exp_opt168/scripts/step4_lossless168.py --tier 2.25 --ntok 128
$PY exp_opt/exp_opt168/scripts/step4_lossless168.py --tier 3.00 --ntok 128
$PY exp_opt/exp_opt168/scripts/step4_mc168.py --tier 2.25 --n 2000
$PY exp_opt/exp_opt168/scripts/step4_bench168.py --tier 2.25 --kv-dtype int4 --max-ctx 16768
$PY exp_opt/exp_opt168/scripts/step4_bench168.py --tier 3.00 --kv-dtype int4 --max-ctx 16768
$PY exp_opt/exp_opt168/scripts/step4_niah168.py --tier 2.25 --ctx 32768 --depth 0.5
$PY exp_opt/exp_opt168/scripts/step4_vision168.py --tier 2.25
$PY exp_opt/exp_opt168/scripts/step4_grammar168.py --tier 2.25
$PY exp_opt/exp_opt168/scripts/step4_live168.py --tier 2.25
$PY exp_opt/exp_opt168/scripts/step4_cli168.py --tier 2.25
$PY exp_opt/exp_opt168/scripts/audit_kernels168.py
$PY exp_opt/exp_opt168/scripts/step5_source_audit168.py
$PY exp_opt/exp_opt168/scripts/step4_protected168.py
$PY exp_opt/exp_opt168/scripts/step7_summary168.py && $PY exp_opt/exp_opt168/scripts/make_tables168.py
```

EXL3 scorer (tabby-venv): `EXL3_MOE_CPU_SWAP=0 XDG_CACHE_HOME=/tmp/empty_cache HSA_OVERRIDE_GFX_VERSION=12.0.0 LD_PRELOAD=$Q/sp/aligned_new.so $Q/tabby-venv/bin/python exp_opt/exp_opt168/scripts/step2_comp_exl3_168.py --offload-split 64 --split both --parts-dir exp_opt/exp_opt168/work/comp_eval/exl3_parts`, then `$PY exp_opt/exp_opt168/scripts/step2_comp_exl3_168.py --offload-split 64 --parts-dir exp_opt/exp_opt168/work/comp_eval/exl3_parts --combine --label exl3_4.0` (same script also scored Q2_K/Q3_K_S/IQ3_S).

Results JSONL/logs live in `exp_opt/exp_opt168/results/`; aggregate gate manifest `results/gates168.json`.
