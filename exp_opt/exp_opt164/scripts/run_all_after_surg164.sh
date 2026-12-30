#!/bin/bash
set -u
ROOT=/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
PY=$ROOT/exp_opt/exp_opt1/.venv/bin/python
LOGD=/tmp/opencode/exp164_logs
mkdir -p "$LOGD"
cd "$ROOT" || exit 1
source exp_opt/exp_opt1/configs/baseline.env
export PYTHONPATH=$ROOT
export MALLOC_ARENA_MAX=1
LOG=/tmp/opencode/run_all164.log
echo "=== ORCH START $(date -u +%H:%M:%S)" >> "$LOG"
run() {
  echo "=== START $* $(date -u +%H:%M:%S)" >> "$LOG"
  "$@"
  rc=$?
  echo "=== DONE rc=$rc $* $(date -u +%H:%M:%S)" >> "$LOG"
  return $rc
}
# wait for the 2.0 surgical process to produce its summary
while [ ! -f exp_opt/exp_opt164/results/step1_surgical164_2.0.jsonl ]; do sleep 15; done
for t in 2.25 2.5; do
  if [ ! -f exp_opt/exp_opt164/results/step1_surgical164_$t.jsonl ]; then
    run "$PY" exp_opt/exp_opt164/scripts/step1_surgical164.py --tier "$t" > "$LOGD/surg_$t.log" 2>&1 || { echo "FAIL surgical $t" >> "$LOG"; exit 1; }
  fi
done
for t in 2.0 2.25 2.5; do
  run "$PY" exp_opt/exp_opt164/scripts/step1_finalize164.py --tier "$t" > "$LOGD/finalize_init_$t.log" 2>&1 || { echo "FAIL finalize_init $t" >> "$LOG"; exit 1; }
done
if [ ! -f exp_opt/exp_opt164/work/tail_teacher_manifest.json ]; then
  run "$PY" exp_opt/exp_opt164/scripts/stage3_tail164.py teacher > "$LOGD/tail_teacher.log" 2>&1 || { echo "FAIL tail_teacher" >> "$LOG"; exit 1; }
fi
for t in 2.0 2.25 2.5; do
  run "$PY" exp_opt/exp_opt164/scripts/stage3_tail164.py tier --tier "$t" > "$LOGD/tail_tier_$t.log" 2>&1 || { echo "FAIL tail_tier $t" >> "$LOG"; exit 1; }
  run "$PY" exp_opt/exp_opt164/scripts/stage3_tail164.py optimize --tier "$t" > "$LOGD/tail_opt_$t.log" 2>&1 || { echo "FAIL tail_opt $t" >> "$LOG"; exit 1; }
  run "$PY" exp_opt/exp_opt164/scripts/stage3_scales164.py --tier "$t" > "$LOGD/scales_$t.log" 2>&1 || { echo "FAIL scales $t" >> "$LOG"; exit 1; }
  run "$PY" exp_opt/exp_opt164/scripts/step1_finalize164.py --tier "$t" > "$LOGD/finalize_final_$t.log" 2>&1 || { echo "FAIL finalize_final $t" >> "$LOG"; exit 1; }
done
echo "=== ORCH ALL_DONE $(date -u +%H:%M:%S)" >> "$LOG"
