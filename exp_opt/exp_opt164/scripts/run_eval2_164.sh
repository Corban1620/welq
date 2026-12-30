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
LOG=/tmp/opencode/run_eval2_164.log
echo "=== EVAL2 START $(date -u +%H:%M:%S)" >> "$LOG"
run() {
  echo "=== START $* $(date -u +%H:%M:%S)" >> "$LOG"
  "$@"
  rc=$?
  echo "=== DONE rc=$rc $* $(date -u +%H:%M:%S)" >> "$LOG"
  return $rc
}
for t in 2.0 2.25 2.5; do
  run "$PY" exp_opt/exp_opt164/scripts/step3_engine_parity164.py --tier "$t" > "$LOGD/engine_parity_$t.log" 2>&1 || echo "STEPFAIL parity $t" >> "$LOG"
done
for t in 2.0 2.25 2.5; do
  run "$PY" exp_opt/exp_opt164/scripts/step3_engine_bench164.py --tier "$t" > "$LOGD/engine_bench_$t.log" 2>&1 || echo "STEPFAIL bench $t" >> "$LOG"
done
for t in 2.0 2.25 2.5; do
  run "$PY" exp_opt/exp_opt164/scripts/step3_niah164.py --tier "$t" > "$LOGD/niah_$t.log" 2>&1 || echo "STEPFAIL niah $t" >> "$LOG"
done
run "$PY" exp_opt/exp_opt164/scripts/step5_kernel_audit164.py > "$LOGD/kernel_audit.log" 2>&1 || echo "STEPFAIL kernel_audit" >> "$LOG"
run "$PY" exp_opt/exp_opt164/scripts/step6_protected164.py > "$LOGD/protected.log" 2>&1 || echo "STEPFAIL protected" >> "$LOG"
run "$PY" exp_opt/exp_opt164/scripts/step7_pytest164.py > "$LOGD/pytest.log" 2>&1 || echo "STEPFAIL pytest" >> "$LOG"
echo "=== EVAL2 ALL_DONE $(date -u +%H:%M:%S)" >> "$LOG"
