# exp_opt1 — Stage 0 baseline harness

Reproducible EXL3 baseline and paired evaluation for the optimisation plan in [`PLAN.md`](PLAN.md).
Nothing here quantises with a custom codebook yet — this is the score to beat.

## Layout

```
configs/baseline.env     single source of truth: pinned commit, paths, RDNA4 flags, eval protocol
scripts/setup_env.sh    clone pinned exllamav3, verify commit, create venv
scripts/verify_env.py   dump versions/GPU, probe RDNA4 flags, preflight RAM/VRAM
scripts/run_baseline.sh convert.py at each pinned bitrate (+ optional sc_measure)
scripts/run_sc_measure.sh   wrapper for exllamav3 sc_measure.py (per-tensor KLD)
scripts/eval_paired.py  paired WikiText-2 KLD + PPL (two-phase, teacher logits cached)
scripts/bench_decode.py optional decode t/s probe at fixed context / KV precision
scripts/record_result.py append one row to results/baseline.csv
results/baseline.csv    one row per (bitrate, seed)
work/                   checkpoints, cached teacher logits, logs (ignored)
models/                 output EXL3 models (ignored)
vendor/                 pinned exllamav3 checkout (ignored)
```

## Setup

1. Edit `configs/baseline.env`: set `MODEL_HF_DIR` to the local BF16 Qwen3-8B HF checkpoint and,
   if needed, `TORCH_INDEX_URL` for your ROCm build.
2. Source the config and run setup:

```sh
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt1
set -a; . configs/baseline.env; set +a
bash scripts/setup_env.sh
python scripts/verify_env.py --out results/env.json
```

`setup_env.sh` refuses to guess a PyTorch build: install a ROCm torch that matches your driver first
(`python -c "import torch; print(torch.version.hip)"` must work), then it installs exllamav3 from the
pinned commit. `verify_env.py` reports which RDNA4 env flags actually exist in that checkout; record
that set alongside every result.

The paired evaluator also needs `datasets` (WikiText-2) and the HF teacher needs `accelerate` for
`device_map="auto"`: `python -m pip install datasets accelerate`.

**Important host quirk:** the shell profile exports `HSA_OVERRIDE_GFX_VERSION=12.0.0`, which makes
ROCm report `gfx1200` on this `gfx1201` card and breaks PyTorch device kernels with
`hipErrorInvalidKernelFile`. `configs/baseline.env` unsets it on source; always source the config
before any GPU command.

Pinned stack for gfx1201: ROCm 10.2.0 with PyTorch `2.15.0+rocm10.2.0`,
torchvision `0.29.2+rocm10.2.0`, torchaudio `2.11.1+rocm10.2.0` from
`https://stable.repo.amd.com/rocm/whl-next/`, using the `device-gfx1201` extras. `setup_env.sh`
installs these automatically when the venv has no ROCm torch.

Teacher-logit cache: fp16 logits, `(EVAL_LENGTH-1) × tokenizer.actual_vocab_size × 2` bytes per
window. Qwen3-8B's actual vocab is **151669** (not the padded 151936 in config.json). With the defaults
(20 windows × 1024 tokens) the cache is **6,206,295,480 bytes = 5.78 GiB (6.21 GB)**, below the
15–20 GB threshold; no top-k/tail compaction was needed. At 64 windows it would be ~18.5 GiB.

## Run one bitrate

```sh
set -a; . configs/baseline.env; set +a
bash scripts/run_baseline.sh 2.0
bash scripts/run_sc_measure.sh "$MODEL_HF_DIR" results/sc_2.0.json
python scripts/eval_paired.py --phase teacher \
    --config-dir "$OUT_ROOT/${OUTPUT_NAME}_2.0bpw" --out-dir work/eval/2.0
python scripts/eval_paired.py --phase student \
    --config-dir "$OUT_ROOT/${OUTPUT_NAME}_2.0bpw" \
    --student-model "$OUT_ROOT/${OUTPUT_NAME}_2.0bpw" \
    --out-dir work/eval/2.0 --out results/eval_2.0.json
python scripts/bench_decode.py --model "$OUT_ROOT/${OUTPUT_NAME}_2.0bpw" --out results/bench_2.0.json
python scripts/record_result.py --eval results/eval_2.0.json \
    --sc results/sc_2.0.json --bench results/bench_2.0.json \
    --bitrate 2.0 --seed 0
```

Repeat for 2.5 bpw and seeds 1 and 2 before changing any algorithm.

## Stage 1 scripts (implemented, not yet run at 8B scale)

Source both `configs/baseline.env` and `configs/rotation.env`. Shared fold maths lives in
`scripts/rot_lib.py`; it handles GQA (`num_key_value_heads` on `v_proj` vs.
`num_attention_heads` on `o_proj`) and unifies tied `lm_head`/`embed_tokens` before folding the
final RMSNorm gain. Hadamards are normalised by `1/sqrt(n)` so the rotations are truly orthogonal.

```sh
python scripts/make_rot_cal.py --model "$MODEL_HF_DIR" --out-dir "$ROT_CAL_DIR"
python scripts/optimize_rotations.py --model "$MODEL_HF_DIR" --cal-dir "$ROT_CAL_DIR" \
    --out "$ROT_CHECKPOINT"                    # full 100-iteration run
python scripts/apply_rotations.py --model "$MODEL_HF_DIR" --rotations "$ROT_CHECKPOINT" \
    --verify-only                              # must pass before the SGD run
python scripts/apply_rotations.py --model "$MODEL_HF_DIR" --rotations "$ROT_CHECKPOINT" \
    --out "$ROTATED_MODEL_DIR"                 # then feed this to run_baseline.sh
```

FP invariance gate results (bf16 tolerances: max abs ≤ 10, KL ≤ 0.01):

| check | max abs | mean abs | KL | result |
|---|---|---|---|---|
| Qwen3-1.7B proxy, identity R | 2.27 | 0.066 | 0.0019 | PASS |
| Qwen3-1.7B proxy, random orthogonal R (R₁+R₂) | 3.94 | 0.083 | 0.0033 | PASS |
| Qwen3-8B, identity R, first 9 folded linears | 0.00495 | — | — | PASS |

The proxy has `tie_word_embeddings=True`, so the tied-embedding guardrail is exercised by these
checks. The Cayley retraction uses an exact solve (the fixed-point form diverged to NaN); a unit
test over 5 successive updates keeps `R` finite and orthonormal to <5e-7. A one-iteration
CPU-only proxy optimizer smoke completed and saved a checkpoint in ~4.9 hours, confirming the
training path; CPU is impractical, so the full 8B run must wait for a free GPU (another
experiment currently occupies it). A full 8B Cayley SGD run was **not** started.

## Measurement contract

- **Teacher logits come from the pinned EXL3 tokenizer's token IDs**, not a second tokenisation.
  The HF model receives exactly those IDs and its logits are cropped to
  `tokenizer.actual_vocab_size`. This is the only way KLD and PPL are strictly paired.
- WikiText-2 `wikitext-2-raw-v1`, `test` split; non-overlapping 1024-token windows (configurable).
- KLD = mean over predicted positions of `KL(softmax(teacher) || softmax(student))`, using
  exllamav3's `compute_kl_div` (nats/token).
- PPL = `exp(total NLL / number of predicted tokens)`, computed with the same target IDs for both
  models. The final token of each window is not a target.
- Teacher logits are cached to `work/eval/<bpw>/` so every candidate is compared against one fixed
  teacher pass; the 16 GB card never has to hold both models at once.

See [`PLAN.md`](PLAN.md) for the stage gates. A Hessian-weighted SQNR win is only a screening
signal — the stage decisions require the paired KLD/PPL result.
