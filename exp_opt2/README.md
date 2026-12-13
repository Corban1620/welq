# exp_opt2 — CSLQ: shared, closed-form-lattice, globally-targeted EXL3

Goal: beat stock EXL3 at **2.0 bpw** on Qwen3-8B (RX 9070 XT / gfx1201) by combining
three changes in one conversion path, without adding inference work.

**This directory is the research prototype, not a finished benchmark result.**
A stock 2.5 bpw conversion is running in `../exp_opt1` (PID 4061839 at the time of writing).
Nothing here starts or touches it. No new conversion was started, so end-to-end KLD/PPL
for CSLQ is **not measured yet**. Everything below is either implemented and unit-tested,
or measured offline from the Hessians/activations that stock conversion already wrote.

Baseline to beat (pinned exllamav3 `ba4019097d2b117145d1830500af6686980c48e5`):
`results/baseline.csv` in `exp_opt1` — 2.0 bpw, head 6, 20 WikiText-2 windows of 1024,
KLD **0.31158 nats/token**, PPL **10.213 → 12.096**, decode **49.87 t/s** @2048/fp16.

---

## The three ideas, as implemented

### 1. Stop compressing matrices one by one — share structure

- **One global codebook.** E8P's entire shared state is a 256 x 8 table of
  half-integer patterns (4,256 bytes) plus 256 parity bytes. It is identical for
  every linear in the model and fits in L1 even duplicated 32x for bank conflicts.
  There is no per-matrix codebook to train or store.
- **Cross-layer scale priors.** The captured activation profiles of 36 layers
  have mean cross-channel correlation **0.9954**. Estimating a per-channel scale
  from 64 calibration rows and shrinking it toward a prior pooled over the other
  layers reduces relative RMSE of the estimate by **26.9%** (`results/shared_profiles.json`).
  The resulting scale is still one fp16 vector per tensor, so inference is unchanged.
- **One shared orthogonal basis.** `cslq/shared.py` provides a Hadamard-initialised
  Cayley-SGD rotation trained against lattice fake-quant distortion. It is folded
  into weights at conversion time using the gain-free RMSNorm placement contract
  in `exp_opt1/PLAN.md`; it adds no online kernel and no parameters. It is a
  *conversion-time pre-pass* (see `INTEGRATION.md`), not part of the auto patch.
- MoE extension: cluster experts by routing/scale profile and share the prior
  inside a cluster; per-expert Hessians remain (EXL3 already supports `-mae`).

### 2. Ditch the Viterbi search — closed-form E8P lattice

`cslq/e8p.py` reconstructs the E8P code (QuIP#, ICML 2024, §4.2 / App. C):

- A 16-bit index = 8 bits of absolute pattern + 7 sign bits + 1 shift bit. The
  eighth sign is implied by lattice parity, so only 256 table entries are needed
  for a 65,536-point code.
- **Encoding** is a nearest-point computation over 256 candidates with an
  optimal parity-flip rule and a closed-form global shift: `256 x 8` arithmetic
  per 8-vector, versus `256 x 65,536` trellis states in the EXL3 Viterbi path.
- **Decoding** is `S[idx>>8]`, a popcount, a parity xor, 8 sign selects, a shift
  and one fma per weight — no 65k table, no search. `cslq/kernel/e8p_decode.cuh`
  is the device implementation; `scripts/verify_decode.py` checked all 65,536
  indices bit-exactly against the Python oracle (0 mismatches).
- Storage stays EXL3's `trellis` tensor: 32 uint16 words per 256-weight tile,
  i.e. exactly 2 bpw. LDLQ error feedback, Hadamard incoherence, fp16 scales
  and the rest of EXL3 are untouched.

### 3. Fix the target — global KL sensitivity, no backprop

`cslq/global_target.py` computes a rank-16 sketch of the second moment of the
teacher CE/KL score from **already cached** teacher logits, then pushes it through
the lm_head (and through `down_proj` for gate/up) with plain matmuls. No autograd,
no activation replay, no per-layer calibration pass, and it is done **once** before
conversion, so it does not slow LDLQ down. The vectors are injected into EXL3's
existing `out_sensitivity` / `out_hessian_diag` hooks in `regularize()`.

### Why the collisions are avoided

| Collision | Mitigation |
|---|---|
| Global target makes quantisation slow | One-shot rank-16 matmul sketch before conversion; only a diagonal per-channel weight inside `regularize()`, zero extra LDLQ iterations. |
| Shared weights bottleneck the GPU | Only 4.25 KiB of shared codebook + 8 KiB scale prior + one rotation folded into weights. No per-token shared-matrix multiply. |
| Lattice quality misses trellis | E8P keeps QuIP#'s shaping, EXL3's block-LDLQ feedback is retained, and the global target steers the remaining error. Verified offline gains below. |

---

## Screening table — EXL3 (QTIP trellis) vs E8P, same matrices and metrics

`scripts/offline_eval_exl3.py` calls the pinned engine's **own** `quantize_exl3`
(mul1 trellis, LDLQ, g-scale search, scale refit) on the same W and H;
`scripts/offline_eval.py` runs our pipeline. `refit` means the same free
post-quant fp16-scale refit EXL3 always applies — without it the E8P rows are
not comparable to stock EXL3. KL proxy = `tr(EHEᵀ diag(s))/(W counterpart)`.

### layer-0 `q_proj`, 512 captured rows (`results/offline_q_proj.json`, `results/offline_exl3_L0.json`)

| method | H-SQNR | KL-proxy |
|---|---:|---:|
| **QTIP (stock EXL3 mul1 trellis) + LDLQ** | **30.564 dB** | **0.000880** |
| QTIP + global target | 30.399 dB | 0.000848 |
| 2-bit scalar + LDLQ | 18.475 dB | 0.014214 |
| E8P + LDLQ (no refit) | 18.583 dB | 0.013864 |
| E8P + global target (no refit) | 18.576 dB | 0.013755 |
| E8P + LDLQ **+ refit** | 28.190 dB | 0.001521 |
| **E8P + global target + refit** | 28.027 dB | 0.001480 |

### layer-10 `q_proj`, 256 captured rows (`results/offline_q_proj_L10.json`, `results/offline_exl3_L10.json`)

| method | H-SQNR | KL-proxy |
|---|---:|---:|
| **QTIP (stock EXL3 mul1 trellis) + LDLQ** | **34.817 dB** | **0.000333** |
| QTIP + global target | 34.649 dB | 0.000322 |
| 2-bit scalar + LDLQ | 18.766 dB | 0.013286 |
| E8P + LDLQ (no refit) | 18.798 dB | 0.013195 |
| E8P + global target (no refit) | 18.803 dB | 0.013120 |
| E8P + LDLQ **+ refit** | 32.393 dB | 0.000583 |
| **E8P + global target + refit** | 32.247 dB | 0.000563 |

### Verdict

**E8P loses to QTIP by 2.37 dB (L0) and 2.42 dB (L10) on H-SQNR, and its
KL-proxy is ~1.7x worse, even after giving E8P the same free scale refit.**
This is a consistent, noticeable margin on both layers; per the decision rule,
an E8P-based conversion is unlikely to beat EXL3 in quality. A new method is
needed. The global target is validated but orthogonal: it improves KL-proxy by
3.6%/3.3% on QTIP and 2.7%/3.4% on E8P, at a ~0.16–0.20 dB H-SQNR cost — it
transfers to whichever codebook is kept.

Caveat: these are per-tensor proxy screens, not end-to-end WikiText-2 KLD/PPL.
Still, the margin is large enough that "the full model will magically recover it"
is not a safe assumption.

### Recommended next method

Keep the stock QTIP/EXL3 trellis and combine only ideas 1 + 3: the measured
global target lowers the KL proxy on QTIP by 3.6%/3.3% without touching its
codebook or the inference kernel, and the cross-layer scale prior is free.
Run it with `scripts/convert_cslq.py --no-lattice` (which patches only
`make_quant_args`). The alternative, a 24D Λ24/LLVQ spherical lattice, would have
to recover >2.4 dB over E8P to be worth its indexing complexity.

---

## Running things

Syntax/tests (safe while a conversion runs):

```sh
../exp_opt1/.venv/bin/python tests/test_all.py
../exp_opt1/.venv/bin/python scripts/verify_decode.py
../exp_opt1/.venv/bin/python scripts/verify_integration.py
```

Regenerate the offline numbers:

```sh
../exp_opt1/.venv/bin/python scripts/make_sensitivity.py \
  --teacher-dir ../exp_opt1/work/eval/2.0 \
  --model-dir ../exp_opt1/models/Qwen3-8B-BF16 \
  --out work/sensitivity.pt --rank 16 --max-windows 8
../exp_opt1/.venv/bin/python scripts/shared_profiles.py \
  --ckpt ../exp_opt1/work/baseline/bpw_2.0/ckpt/state.safetensors \
  --out results/shared_profiles.json
../exp_opt1/.venv/bin/python scripts/offline_eval.py \
  --ckpt ../exp_opt1/work/baseline/bpw_2.0/ckpt/state.safetensors \
  --model-dir ../exp_opt1/models/Qwen3-8B-BF16 \
  --key model.layers.0.self_attn.q_proj.weight \
  --sensitivity work/sensitivity.pt --out results/offline_q_proj.json
```

**After the running conversion finishes**, build a CSLQ model and evaluate it with
the paired harness from `exp_opt1` (same windows, same cached teacher logits,
≥3 seeds). See `INTEGRATION.md` for the inference-kernel patch; a CSLQ model
cannot be generated until that patch is compiled.

```sh
ps aux | grep '[c]onvert.py'          # must be empty
set -a; . ../exp_opt1/configs/baseline.env; set +a
python scripts/convert_cslq.py --sensitivity work/sensitivity.pt \
  -i "$MODEL_HF_DIR" -o "$OUT_ROOT/Qwen3-8B_2.0bpw-cslq" \
  -w work/convert_cslq -b 2.0 -hb 6 -cr 250 -cc 2048
```

Pass/fail gate (same as `exp_opt1/PLAN.md`): paired KLD improvement ≥0.15 nats/token
or PPL ≥2% over 3 seeds, decode t/s ≥95% of 49.87. If it fails, do not claim a win.

---

## Status / not done

- **E8P is rejected as the primary codebook** by the screening table above. Do not
  convert this variant expecting a quality win. Next method must either keep the
  stock trellis and combine ideas 1+3, or move to a longer-block/spherical lattice
  (Λ24 Leech / LLVQ) that can plausibly recover the ~2.4 dB gap.
- End-to-end KLD, PPL and decode t/s for any CSLQ variant: **not measured**.
- Inference kernel: source and oracle provided, **not yet wired/compiled** into the
  pinned extension, deliberately, to avoid disturbing the running conversion.
- 24D Leech / LLVQ-style indexing: **not implemented**. E8P (8D) was chosen first
  because it is closed-form, cache-sized and rate-identical at 2 bpw; a 24D
  Golay-indexed Leech code is the documented upgrade path, not a prerequisite.
- Shared Cayley rotation: algorithm + fold utilities provided, not trained end-to-end
  (needs a fake-quant pass over the model, i.e. after conversion).

## Files

```
cslq/e8p.py              E8P code, encoder/decoder, EXL3 tile + packer adapters
cslq/quantize.py         EXL3-faithful regularise + block-LDLQ, offline reference
cslq/global_target.py    one-shot rank-r KL sensitivity from cached teacher logits
cslq/shared.py           scale shrinkage, shared LowRank diagnostic, Cayley rotation
cslq/integrate.py        in-process monkeypatch of pinned EXL3 (no vendor edits)
cslq/kernel/             E8P register-math decode kernel + generated tables
scripts/                 verification, offline metrics, conversion entrypoint
tests/test_all.py        24 self-contained checks
```
