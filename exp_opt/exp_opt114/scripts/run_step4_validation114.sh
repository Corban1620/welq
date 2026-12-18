#!/usr/bin/env bash
# exp114 Step4 validation runner: teacher cache -> v113 -> stock EXL3 on frozen Mia-11 manifest.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source exp_opt/exp_opt1/configs/baseline.env
PY=exp_opt/exp_opt1/.venv/bin/python
MODE="${1:-smoke}"
if [ "$MODE" = "smoke" ]; then FLAG="--smoke"; TAG="smoke"; else FLAG=""; TAG="full"; fi
CACHE="exp_opt/exp_opt114/work/tcache_${TAG}"
OUT="exp_opt/exp_opt114/results/step4_114.jsonl"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
$PY welq/eval/chat_kl_bench.py --cache-teacher $FLAG --teacher-cache "$CACHE" > "exp_opt/exp_opt114/work/step4_tcache_${TAG}.log" 2>&1
$PY welq/eval/chat_kl_bench.py --model welq_v113 --teacher-cache "$CACHE" $FLAG --out "$OUT" > "exp_opt/exp_opt114/work/step4_v113_${TAG}.log" 2>&1
$PY welq/eval/chat_kl_bench.py --model stock_exl3 --teacher-cache "$CACHE" $FLAG --out "$OUT" > "exp_opt/exp_opt114/work/step4_exl3_${TAG}.log" 2>&1
$PY exp_opt/exp_opt114/scripts/record_eval_harness114.py > "exp_opt/exp_opt114/work/step4_record_${TAG}.log" 2>&1
echo "STEP4 $TAG DONE"
