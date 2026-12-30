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
LOG=/tmp/opencode/run_eval164.log
echo "=== EVAL ORCH START $(date -u +%H:%M:%S)" >> "$LOG"
# wait for quant/build orchestrator to complete all tiers/Stage3
while ! grep -q "=== TAIL ALL_DONE" /tmp/opencode/run_tail164.log 2>/dev/null; do
  if grep -qE "^FAIL |abort" /tmp/opencode/run_tail164.log 2>/dev/null; then
    echo "tail orchestrator failed; abort eval" >> "$LOG"; exit 1
  fi
  sleep 30
done
run() {
  echo "=== START $* $(date -u +%H:%M:%S)" >> "$LOG"
  "$@"
  rc=$?
  echo "=== DONE rc=$rc $* $(date -u +%H:%M:%S)" >> "$LOG"
  return $rc
}
rm -f exp_opt/exp_opt164/results/step3_eval164.jsonl exp_opt/exp_opt164/results/step3_wt2_164.jsonl
for t in 2.0 2.25 2.5; do
  ckpt=exp_opt/exp_opt164/work/ckpt/welq_nemotron_cascade3_30b_${t}bpw
  run "$PY" exp_opt/exp_opt164/scripts/step2_eval164.py --ckpt-dir "$ckpt" --label "welq_cascade3_30b_${t}bpw_exp164" --out-tag "welq${t}_exp164" > "$LOGD/eval_$t.log" 2>&1 || { echo "FAIL eval $t" >> "$LOG"; exit 1; }
done
for t in 2.0 2.25 2.5; do
  ckpt=exp_opt/exp_opt164/work/ckpt/welq_nemotron_cascade3_30b_${t}bpw
  run "$PY" exp_opt/exp_opt164/scripts/step3_wt2_164.py --ckpt-dir "$ckpt" --label "welq_cascade3_30b_${t}bpw_exp164" --out-tag "welq${t}_exp164" > "$LOGD/wt2_$t.log" 2>&1 || { echo "FAIL wt2 $t" >> "$LOG"; exit 1; }
done
run "$PY" exp_opt/exp_opt164/scripts/step2_compare164.py > "$LOGD/compare.log" 2>&1 || { echo "FAIL compare" >> "$LOG"; exit 1; }
for t in 2.0 2.25 2.5; do
  run "$PY" exp_opt/exp_opt164/scripts/step3_engine_parity164.py --tier "$t" > "$LOGD/engine_parity_$t.log" 2>&1 || { echo "FAIL parity $t" >> "$LOG"; exit 1; }
done
for t in 2.0 2.25 2.5; do
  run "$PY" exp_opt/exp_opt164/scripts/step3_engine_bench164.py --tier "$t" > "$LOGD/engine_bench_$t.log" 2>&1 || { echo "FAIL bench $t" >> "$LOG"; exit 1; }
done
for t in 2.0 2.25 2.5; do
  run "$PY" exp_opt/exp_opt164/scripts/step3_niah164.py --tier "$t" > "$LOGD/niah_$t.log" 2>&1
  echo "niah $t rc=$?" >> "$LOG"
done
run "$PY" exp_opt/exp_opt164/scripts/step5_kernel_audit164.py > "$LOGD/kernel_audit.log" 2>&1 || { echo "FAIL kernel audit" >> "$LOG"; exit 1; }
run "$PY" exp_opt/exp_opt164/scripts/step6_protected164.py > "$LOGD/protected.log" 2>&1 || { echo "FAIL protected" >> "$LOG"; exit 1; }
run "$PY" exp_opt/exp_opt164/scripts/step7_pytest164.py > "$LOGD/pytest.log" 2>&1 || { echo "FAIL pytest" >> "$LOG"; exit 1; }
echo "=== EVAL ORCH ALL_DONE $(date -u +%H:%M:%S)" >> "$LOG"
