#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
source exp_opt/exp_opt1/configs/baseline.env
BASE=$(find "$ROOT/hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots" -maxdepth 1 -mindepth 1 -type d | head -1)
PY=exp_opt/exp_opt1/.venv/bin/python
IN=exp_opt/exp_opt115/work/qwen4_smoke_inputs.json
TC=exp_opt/exp_opt115/work/tcache_qwen4_smoke
OUT=exp_opt/exp_opt116/results/step0_eval116.jsonl
export PYTHONPATH="$ROOT/exp_opt/exp_opt115/work/pydeps"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
run(){ local label="$1"; shift; "$PY" welq/eval/chat_kl_bench.py --model "$BASE" --model-format qwen4_stream --model-label "$label" --input-cache "$IN" --smoke --teacher-cache "$TC" --out "$OUT" --max-padded-tokens 16000 --max-batch 8 "$@" > "exp_opt/exp_opt116/work/eval_${label}.log" 2>&1; }
: > "$OUT"
run mia_engram_only --compact-engram exp_opt/exp_opt116/work/mia_engram_compact_smoke
run mia_l0_3_only --override-safetensors exp_opt/exp_opt116/work/mia_l0_3_overrides --compact-engram exp_opt/exp_opt115/work/engram_compact_smoke115
run mia_l0_3_plus_engram --override-safetensors exp_opt/exp_opt116/work/mia_l0_3_overrides --compact-engram exp_opt/exp_opt116/work/mia_engram_compact_smoke
echo STEP0_EVALS_DONE
