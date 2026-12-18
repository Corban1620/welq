#!/usr/bin/env bash
# exp115 Step2: score Match / OptMix L0-L3 pilots (+ WELQ Engram) on Mia-11 --smoke.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
source exp_opt/exp_opt1/configs/baseline.env
BASE=$(find "$ROOT/hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots" -maxdepth 1 -mindepth 1 -type d | head -1)
PY=exp_opt/exp_opt1/.venv/bin/python
IN=exp_opt/exp_opt115/work/qwen4_smoke_inputs.json
TC=exp_opt/exp_opt115/work/tcache_qwen4_smoke
OUT=exp_opt/exp_opt115/results/step2_eval115.jsonl
export PYTHONPATH="$ROOT/exp_opt/exp_opt115/work/pydeps"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
MODE="${1:-match}"
case "$MODE" in
  match|optmix)
    OV="exp_opt/exp_opt115/work/overrides115/$MODE"
    LABEL="welq_l0_3_${MODE}_engram_int4"
    EXTRA="--override-safetensors $OV --engram-int4"
    ;;
  engram)
    LABEL="qwen4_bf16_engram_int4"
    EXTRA="--engram-int4"
    ;;
  match_noengram)
    OV="exp_opt/exp_opt115/work/overrides115/match"
    LABEL="welq_l0_3_match_bf16engram"
    EXTRA="--override-safetensors $OV"
    ;;
  optmix_noengram)
    OV="exp_opt/exp_opt115/work/overrides115/optmix"
    LABEL="welq_l0_3_optmix_bf16engram"
    EXTRA="--override-safetensors $OV"
    ;;
  *) echo "bad mode $MODE"; exit 2;;
esac
$PY welq/eval/chat_kl_bench.py --model "$BASE" --model-format qwen4_stream --model-label "$LABEL" \
  --input-cache "$IN" --smoke --teacher-cache "$TC" --out "$OUT" \
  --max-padded-tokens 16000 --max-batch 8 --compact-engram exp_opt/exp_opt115/work/engram_compact_smoke115 $EXTRA > "exp_opt/exp_opt115/work/step2_eval_${MODE}.log" 2>&1
echo EVAL_${MODE}_DONE
