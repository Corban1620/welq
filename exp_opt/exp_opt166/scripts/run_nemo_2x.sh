#!/bin/bash
set -u
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export PYTHONPATH=. MALLOC_ARENA_MAX=1
PY=exp_opt/exp_opt1/.venv/bin/python
LOG=/tmp/opencode/exp166_nemo.log
: > "$LOG"
OUT=exp_opt/exp_opt166/results/step1_nemo166.jsonl
for t in 2.50 2.80; do
  for st in core spec; do
    echo "=== START nemo $t $st $(date -u +%H:%M:%S)" >> "$LOG"
    $PY exp_opt/exp_opt166/scripts/step1_nemo166.py --tier $t --stage $st --out "$OUT" >> "$LOG" 2>&1
    rc=$?; echo "=== DONE nemo $t $st rc=$rc $(date -u +%H:%M:%S)" >> "$LOG"
    [ $rc -ne 0 ] && exit $rc
  done
done
echo "=== START nemo v146 core $(date -u +%H:%M:%S)" >> "$LOG"
$PY exp_opt/exp_opt166/scripts/step1_nemo166.py --tier v146 --stage core --out "$OUT" >> "$LOG" 2>&1
rc=$?; echo "=== DONE nemo v146 core rc=$rc $(date -u +%H:%M:%S)" >> "$LOG"
exit $rc
