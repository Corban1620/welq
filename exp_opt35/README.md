# exp_opt35 — Does the WELQ dB gain translate to real perplexity? (Qwen3-8B)

Controlled, paired test on the Qwen3-8B model already in `exp_opt1`. No CUDA/ROCm
kernel and no EXL3 conversion: every quantized weight is dequantised back to
BF16, so a plain HF forward measures reconstruction quality directly. All
students are scored against the **same cached BF16 teacher logits** used for the
stock EXL3 2.0 bpw baseline (`exp_opt1/work/eval/2.0`: 20 WikiText-2 test
windows x 1024 tokens, vocab crop 151669).

## Adaptive rate layout (hard 2.00 bpw cap)

| module group | tensors | bpw | params |
|---|---:|---:|---:|
| attention q/k/v/o | 144 | 2.50 | 1,509.9 M |
| mlp gate/up | 72 | 2.00 | 3,623.9 M |
| mlp down_proj | 36 | 1.50 | 1,811.9 M |

Payload average **1.97826 bpw**; including fp16 per-channel scales
**1.98454 bpw** — within the 2.00 cap. Embeddings/norms stay BF16 as in EXL3.

## Mechanics

- Attention: 1 MB fp16 Gosset E8 codebook, 24-step Lloyd refinement, 16-bit base
  + 4-bit residual (20 bits / 8 weights), fb=1.4483, alpha=0.2167.
- gate/up: same E8 base, 16 bits / 8 weights.
- down_proj: 4096-entry fp16 8-D Lloyd table (12 bits / 8 weights), Hessian
  captured with forward hooks (12,288-dim inputs; the EXL3 state only has
  4,096-dim hidden states).
- Block-LDL feedback and free fp16 scale refit on every matrix.

## Results

Pending — files `results/hf_adaptive.json`. Reference points from the same
harness: stock EXL3 2.0 bpw student PPL 12.0955, KLD 0.31158 nats/token,
teacher PPL 10.2134.

## Fused GPU pipeline — validation (2026-12-09)

`scripts/convert_welq_adaptive.py` now keeps the Hessian, LDL factor, quantisation
and fp16-scale refit resident on the GPU (`torch.linalg.cholesky`, `torch.linalg.solve`).
The 1 MB Gosset E8 codebook is restored.

Layer-0 q_proj, identical inputs, same 1 MB table:

| rate | fused GPU H-SQNR / KL | previous engine | time GPU vs previous |
|---|---|---|---|
| 2.00 bpw | 29.380 dB / 0.001155 | 29.383 dB / 0.001155 | 9.78 s vs 12.42 s |
| 2.50 bpw | 31.652 dB / 0.000686 | 31.654 dB / 0.000686 | 12.69 s vs 14.68 s |

Quality reproduces to <0.003 dB. The speedup is **~1.2x, not near-instant**:
with GPU factorisation removed, the residual cost is the 65,536-way nearest-centroid
matmul inside the 256-block LDLQ loop. fp16 tensor-core matmul was tried and was
slower (conversion overhead), so the fp32 `addmm` path was kept.

Full-model fused sweep is running in `results/convert_full_gpu.log`; final
4096-context PPL and throughput follow in `results/ppl4096_adaptive_gpu.json`
and `results/bench_exl3_4096.json`.

## GPU-graph / compile investigation (negative result)

Profiling L0 `q_proj` (4096x4096) on RX 9070 XT:

| stage | time |
|---|---:|
| fp32 Hadamard regularise | 0.183 s |
| Hessian rotate + damp | 0.031 s |
| GPU `torch.linalg.cholesky` (block LDL) | 0.209 s |
| one 65,536-way NN block | 0.024 s (x256 = 6.1 s) |
| Python loop overhead across 256 blocks | ~0.3-0.5 s |

`torch.compile(mode="max-autotune")` did not finish compiling in 7 minutes;
ROCm 10.2 also disables origami GEMM selection. CUDA/ROCm graph capture cannot
remove the 137 G distance computations that dominate. An IVF index (256 clusters,
8 probes) reached only 48% recall@1, cost -0.36/-0.42 dB and was just 1.2x faster
because the bucket gather replaced the GEMM. Conclusion: exact 8-D search is
compute-bound at ~10 s/layer; an exact full sweep is ~50-70 min, not 3-5 min.

The 3-5 minute full-model configuration is the verified 16 KB 4-D sub-lattice
table (exp_opt28), which is now running under `imprint_adaptive_fast.py`.

## Final paired result — negative

The accelerated 4D adaptive sweep completed in **301.6 s** for all 252 matrices
(meeting the 3-5 min compile target), but the resulting model is **not usable**:

| model (1024-ctx, 20 WT2 windows) | PPL | KLD |
|---|---:|---:|
| stock EXL3 2.00 bpw (`exp_opt1`) | 12.0955 | 0.31158 |
| WELQ-Adaptive 4D imprinted | ~806,000 | ~11.5 nats/tok |

Root cause: the offline H-weighted screening metric does not reflect raw
weight error. The 4D table leaves 12-45% raw RMS error in q_proj / gate / down
weights even when H-SQNR reads 23-29 dB, because the captured Hessian is from a
different calibration sequence than the evaluated windows. Error compounds over
36 layers, producing garbage logits. This directly answers the original
question: **the dB gain does not translate to model perplexity.**

Additional honest limitations:
- 4096-context evaluation OOMs on the 16 GB RX 9070 XT (lm_head logits alone
  are 1.16 GB beside 14 GB of weights); paired baseline is 1024-context.
- No WELQ inference kernel exists, so a true 2 bpw t/s figure cannot be measured;
  the imprinted model is BF16. Stock EXL3 2.0 bpw reference: 49.87 t/s at 2048
  context, fp16 KV (`exp_opt1/results/bench_2.0.json`).
- The 1 MB 8-D exact sweep remains ~50-70 min; graph capture and IVF were both
  measured and rejected (see above). No gate is claimed as passed.
