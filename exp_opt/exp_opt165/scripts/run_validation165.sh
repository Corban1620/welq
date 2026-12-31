#!/bin/bash
set -u
ROOT=/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
PY=$ROOT/exp_opt/exp_opt1/.venv/bin/python
LOGD=/tmp/opencode/exp165_logs
mkdir -p "$LOGD"
cd "$ROOT" || exit 1
source exp_opt/exp_opt1/configs/baseline.env
export PYTHONPATH=$ROOT
export MALLOC_ARENA_MAX=1
LOG=/tmp/opencode/run_validation165.log
: > "$LOG"
run() {
  name="$1"; shift
  echo "=== START $name $(date -u +%H:%M:%S)" >> "$LOG"
  "$@" > "$LOGD/$name.log" 2>&1
  rc=$?
  echo "=== DONE rc=$rc $name $(date -u +%H:%M:%S)" >> "$LOG"
  if [ $rc -ne 0 ]; then echo "FAIL $name" >> "$LOG"; exit $rc; fi
}
S=exp_opt/exp_opt165/scripts
run lossless "$PY" $S/step2_lossless165.py
run longctx "$PY" $S/step2_lossless_longctx165.py
run mr_parity "$PY" $S/step2_mr_parity165.py
run real_bench "$PY" $S/step3_bench_real165.py --temps 0.0,1.0 --n 64 --modes k0,lookup,m8,m16,dspark,auto --out exp_opt/exp_opt165/results/step3_bench_real165.jsonl
run probe_bench "$PY" $S/step1_bench_probe165.py --contexts 128,2048,8192 --temps 1.0,0.0 --modes k0,lookup,m8,m16,dspark,auto --n 64 --out exp_opt/exp_opt165/results/step3_bench_probe165.jsonl
run bench_copy "$PY" $S/step3_bench_copy165.py --n 64
run server_cli "$PY" $S/step3_server_cli165.py
run kv64k "$PY" $S/step4_kv64k165.py
run kernel_audit "$PY" $S/step4_kernel_audit165.py
run protected "$PY" $S/step4_protected165.py
run source_audit "$PY" $S/step4_source_audit165.py
run pytest "$PY" $S/step4_pytest165.py
echo "=== VALIDATION165 ALL_DONE $(date -u +%H:%M:%S)" >> "$LOG"
