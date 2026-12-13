# exp_opt1 — Revised optimisation plan

**Goal:** beat stock EXL3 at 1.5–2.5 bpw on Qwen3-8B, without adding inference cost, and only ship a
custom kernel if the maths wins first.

**Rig:** RX 9070 XT 16 GB (gfx1201, RDNA4), i7-14700KF, 32 GB DDR5, 2 TB NVMe, Linux + ROCm.
**Baseline target model:** Qwen3-8B dense (BF16 reference), 36 layers, hidden 4096, intermediate 12288.
**Pinned engine:** exllamav3 commit `ba4019097d2b117145d1830500af6686980c48e5` (2026-12-04).
Commit is part of the experiment identity; never report a result without it.

---

## 0. Ground rules

1. Baseline first. No metric exists until Stage 0 is reproduced twice within noise.
2. Paired evaluation only: same token windows, same seed, same vocab crop, teacher logits cached once
   and reused for every candidate.
3. Two independent metrics at every gate: a cheap weight-space proxy for screening, and end-to-end
   KLD/PPL for the decision. A proxy win alone never opens the next stage.
4. No custom HIP/Triton kernel until Stages 1–3 gates pass.
5. Everything is streamed layer-by-layer. Do not try to hold all Hessians or all calibration
   activations in the 32 GB host RAM. The 16 GB VRAM budget is the hard constraint, not system RAM.

---

## Stage 0 — Freeze the baseline (current work)

- Convert Qwen3-8B with stock EXL3 at **2.0 and 2.5 bpw**, `-hb 6`, default `mul1` codebook,
  default one-sided LDLQ, `-cr 250 -cc 2048`, pinned commit and pinned RDNA4 env flags.
- Record, for each bitrate and each of 3 seeds:
  - **WikiText-2 token-level KLD** `KL(teacher || student)` on held-out windows, teacher = BF16;
  - **WikiText-2 PPL for teacher and student** on exactly the same windows;
  - decode t/s at a stated context length and KV precision.
- **Paired WikiText-2 KLD + PPL is the sole primary gate.** `sc_measure.py` is model-independent
  and is not a gate; its output may be kept as an optional diagnostic only. Do not re-run it for
  additional seeds.
- Seed convention: EXL3 conversion is deterministic (no seed argument), so seeds refer to disjoint
  held-out evaluation windows (offset `seed × EVAL_LENGTH`), all using the same contiguous-window
  protocol and one cached teacher pass per seed.
- RDNA4 note: upstream at the pinned commit defaults ROCm to `EXL3_QKV_SLICE=0`,
  `EXL3_INT8_GEMV=0`, `EXL3_INT8_PREFILL=0`, `EXL3_RDNA_OCC_MAX=1`. The extra tuning flags seen in
  community recipes (`EXL3_DEC_GROUP`, `EXL3_GEMV_WMMA`, `EXL3_BC_MLP_MAX_ROWS`, `EXL3_GEMV_MAX_M`)
  come from third-party RDNA4 patches. `verify_env.py` probes which flags exist in the checkout;
  the result table records the exact set. Never mix patched and unpatched numbers in one comparison.
- **Gate:** the baseline reproduces twice within measurement noise. If it does not, fix the harness
  before touching the algorithm.

---

## Stage 1 — Learned orthogonal rotations

### Rotation placement contract (zero online cost)

The plan's original "one learned rotation per block, folded into adjacent linears" is only valid for
carefully chosen insertion points. Use the SpinQuant-style placement below, with one change: **fold
every RMSNorm gain into the linear that follows it**, so the norm becomes gain-free and orthogonal
rotations commute through it.

Why this works: for gain-free RMSNorm, `R · (x / rms(x)) = (Rx) / rms(Rx)` because `rms(Rx) = rms(x)`
for orthogonal `R`. Therefore an orthogonal rotation of the residual stream can pass through every
pre-norm RMSNorm with **no online un-rotation kernel**. Concretely, with residual activation `x` in
rotated coordinates `x' = R x`:

- Fold the RMSNorm weight `w` into the downstream weight: `W' = W · diag(w) · Rᵀ`. The projection
  then computes the original pre-activation from `x'`, so attention and the MLP nonlinearity see
  exactly the original (unrotated) values.
- **Q/K/V:** keep Q and K in the original basis (dot products are unchanged; `rms/q_norm/k_norm`
  after the projection are unaffected). Fold `Rᵀ` into `W_q`, `W_k`, `W_v`.
- **O projection:** fold `R` into `W_o` so its output re-enters the residual stream in rotated basis.
- **Gate/Up:** fold `diag(w) · Rᵀ` into `W_gate` and `W_up` (same normalised input, both folded).
- **Down:** fold `R` into `W_down` so the MLP output re-enters the rotated residual stream.
- **Head-wise `R₂`:** rotate `V` by `R₂` and fold `R₂ᵀ` into the matching head slice of `W_o`;
  there is no operator between them, so the pair cancels exactly in the full-precision network.
- **Embedding / LM head:** apply `R` once to the embedding table at conversion time; fold `Rᵀ` into
  `lm_head` so logits stay in the original vocabulary basis.

Result: no online dense matmul, no un-rotation kernel, no extra parameters at inference. All that
changes is the stored weights. Any deviation from these placements (e.g. a rotation after SiLU)
must be treated as an explicit, measured inference cost and is out of scope here.

### Optimisation

- Parameters: `R₁` (residual, 4096×4096) and head-wise `R₂` per layer (128×128 for Qwen3-8B).
  Initialise both from random Hadamard; `R₁` is one matrix shared by the network, `R₂` is per layer.
- Optimiser: Cayley SGD on the Stiefel manifold, skew-symmetric parameterisation, LR 1.5 → 0,
  ~100 iterations. Objective: end-to-end task loss (KLD/CE on calibration windows) through fake
  quantisation with a straight-through estimator. Not a generic "weight MSE" objective.
- Calibration: start at 256 WikiText-2 windows, scale to 800 if the signal is noisy.
- Fit layer-wise with CPU offload / streaming states; 8B BF16 plus fake-quant gradients does not fit
  in 16 GB VRAM.
- Reuse the Stage 0 Hessian capture so the distortion objective is Hessian-weighted
  (`tr(R H Rᵀ · E)`), consistent with EXL3's LDLQ feedback.

### Gate

Proceed only if, at **2.0 bpw**, paired KLD improves by **≥0.03 nats/token** (the entire observed
2.0→2.5 bpw gap is 0.157 nats/tok, and Stage 0 KLD stderr is ~0.012) **or** PPL improves by **≥2%**,
across ≥3 seeds, and the decode t/s is unchanged within noise. Otherwise stop Stage 1 and do not
spend time on the lattice.

---

## Stage 2 — Denser lattice (E₈ first)

- Replace the trellis codebook with an **8-dimensional E₈** vector quantiser. At 2.0 bpw that is
  16 bits per 8-weight tile = 65,536 code points (a table is fine); at 1.5 bpw, 12 bits = 4,096
  points. At ≥3 bpw a table is no longer viable and an enumerative coder is required.
- Keep EXL3's LDLQ error feedback, but run it in the rotated coordinate system: rotate the Hessian
  (`H' = R H Rᵀ`), factor it, and apply the same block-16 compensation in 8-dim tiles.
  **This is not new versus base EXL3** — the baseline already does block-LDLQ with a fused Viterbi
  decoder. The only novel component is the codebook.
- Prototype with simulated dequantisation in PyTorch and run the model in HF; no GPU kernel yet.

### Two-tier gate

1. **Fast screening:** Hessian-weighted SQNR
   `10·log10( ‖W‖²_H / ‖W − Q(W)‖²_H )` with `‖E‖²_H = tr(Eᵀ H E)`, computed on the same
   capture windows as Stage 0. Require **≥0.2 dB** over the Stage 0 trellis at 1.5 and 2.0 bpw.
   This is only a screening metric — it is cheap and it is not a decision metric.
2. **Decision:** a **verified end-to-end KLD and PPL win over Stage 0** on the exact Stage 0
   WikiText-2 windows, ≥3 seeds, improvement larger than seed-to-seed noise. If Hessian-weighted
   SQNR improves but KLD/PPL does not, **do not proceed to Stage 3**. A shaping regression is the
   most likely cause (E₈/Leech optimality assumes a uniform source; EXL3's Hadamard incoherence
   produces near-i.i.d. Gaussian weights, and the trellis supplies shaping that a flat fixed-rate
   lattice does not).

- Leech lattice (Λ₂₄) is explicitly **not** a quick prototype: 2.0 bpw means 48 bits per 24-dim
  tile (~2.8×10¹⁴ points), which needs an enumerative index↔lattice-point coder (Conway–Sloane
  decoding plus rank enumeration). Start it only after E₈ clears both gates and an enumerative
  coder exists.

---

## Stage 3 — Joint re-tune

- Re-run Cayley SGD with the lattice fake-quantiser in the loop; rotations tuned against the trellis
  in Stage 1 are stale after the codebook swap.
- Ablation matrix: baseline, rotation only, lattice only, both. Require the combined gain to be at
  least the sum of the individual gains minus measurement noise, and no regression at 4+ bpw.
- Gate: same paired KLD/PPL protocol, ≥3 seeds.

---

## Stage 4 — HIP kernel

- Only now write a fixed-rate dequant kernel for gfx1201. Indices are fixed-width, so threads read
  contiguous memory and the dequant path is memory-bandwidth bound with minimal divergence.
- Hard requirement: **≥95% of baseline decode t/s** at the same context length, KV precision and
  RDNA4 flag set. A quality win that costs >5% inference speed is not a win for this target.
- Keep the unoptimised simulation path in-tree as a correctness oracle.

---

## Kill criteria summary

| Stage | Metric | Threshold |
|---|---|---|
| 0 | baseline reproducibility | two runs within noise; paired WT2 KLD/PPL only |
| 1 | KLD @ 2.0 bpw, ≥3 seeds | ≥0.03 nats/token (or PPL ≥2% better), speed unchanged |
| 2a | Hessian-weighted SQNR @ 1.5/2.0 bpw | ≥0.2 dB vs Stage 0 |
| 2b | paired KLD + PPL vs Stage 0 | verified win beyond noise; mandatory |
| 3 | ablation additivity | combined ≥ sum − noise, no 4+ bpw regression |
| 4 | decode t/s vs baseline | ≥95% |

## References

- [EXL3 docs](https://github.com/turboderp-org/exllamav3/blob/master/doc/exl3.md) and [quantize.py](https://github.com/turboderp-org/exllamav3/blob/master/exllamav3/modules/quant/exl3_lib/quantize.py)
- [QTIP](https://arxiv.org/abs/2406.11235), [QuIP#](https://arxiv.org/abs/2402.04396)
- [SpinQuant](https://arxiv.org/abs/2405.16406) — Cayley SGD, foldable rotation placements, RMSNorm footnote
- [ROCm RDNA4 support](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-6.4.2/reference/system-requirements.html)
