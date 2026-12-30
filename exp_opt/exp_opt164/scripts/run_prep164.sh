#!/usr/bin/env bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export PYTHONPATH=. MALLOC_ARENA_MAX=1
PYBIN=exp_opt/exp_opt1/.venv/bin/python
LOGD=/tmp/opencode/exp164_logs; mkdir -p "$LOGD"
run(){ name="$1"; shift; echo "=== START $name $(date -u +%H:%M:%S)"; "$@" >"$LOGD/$name.log" 2>&1; echo "=== DONE $name rc=$? $(date -u +%H:%M:%S)"; }
run klsens "$PYBIN" exp_opt/exp_opt164/scripts/step1_klsens164.py
run teacher_wt2 "$PYBIN" exp_opt/exp_opt164/scripts/step0_teacher_wt2_164.py
run teacher_stage3 "$PYBIN" exp_opt/exp_opt164/scripts/stage3_teacher164.py
echo "=== PREP164 DONE"
