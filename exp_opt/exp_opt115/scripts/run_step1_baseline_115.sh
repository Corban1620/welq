#!/usr/bin/env bash
# exp115 Step1: BF16 streaming teacher cache + Mia EXL3-v2-12GB baseline on frozen Mia-11 --smoke.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
Q=/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b
MIA="$Q/models/Qwen4-35B-A3B-EXL3-v2-12GB"
BASE=$(find "$ROOT/hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots" -maxdepth 1 -mindepth 1 -type d | head -1)
OUT=exp_opt/exp_opt115/results/step1_baseline115.jsonl
TC=exp_opt/exp_opt115/work/tcache_qwen4_smoke
IN=exp_opt/exp_opt115/work/qwen4_smoke_inputs.json
PY=exp_opt/exp_opt1/.venv/bin/python
if [ ! -f "$IN" ]; then
  PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512 PYTHONPATH="$ROOT/exp_opt/exp_opt115/work/pydeps" "$PY" exp_opt/exp_opt115/scripts/prep_qwen4_inputs_115.py --smoke --out qwen4_smoke_inputs.json
fi
# 1) BF16 streaming teacher: cache logprobs + score BF16 own PPL (is_teacher)
source exp_opt/exp_opt1/configs/baseline.env
PYTHONPATH="$ROOT/exp_opt/exp_opt115/work/pydeps" PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512 "$PY" welq/eval/chat_kl_bench.py \
  --model "$BASE" --model-format qwen4_stream --model-label qwen4_bf16 --input-cache "$IN" \
  --smoke --cache-teacher --teacher-cache "$TC" --out "$OUT" \
  --max-padded-tokens "${MAX_PADDED:-16000}" --max-batch "${MAX_BATCH:-8}" > exp_opt/exp_opt115/work/step1_bf16_smoke.log 2>&1
# 2) Mia EXL3-v2-12GB via existing q4_35b patched ExLlamaV3 runtime
unset HIP_VISIBLE_DEVICES
export HSA_OVERRIDE_GFX_VERSION=12.0.0
export LD_PRELOAD="$Q/sp/aligned_new.so"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export PYTHONPATH="$Q/recipes/exllamav3:$ROOT/exp_opt/exp_opt115/work/pydeps"
"$Q/tabby-venv/bin/python" welq/eval/chat_kl_bench.py \
  --model "$MIA" --model-format exllamav3 --model-label mia_exl3_12gb --input-cache "$IN" \
  --smoke --teacher-cache "$TC" --out "$OUT" > exp_opt/exp_opt115/work/step1_mia_smoke.log 2>&1
echo STEP1_SMOKE_DONE
