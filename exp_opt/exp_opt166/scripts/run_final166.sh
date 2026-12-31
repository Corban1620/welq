#!/bin/bash
set -u
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export PYTHONPATH=. MALLOC_ARENA_MAX=1
PY=exp_opt/exp_opt1/.venv/bin/python
LOG=/tmp/opencode/exp166_final.log
: > "$LOG"
for name in protected servers_cli pytest source_audit gates; do
  echo "=== START $name $(date -u +%H:%M:%S)" >> "$LOG"
  case $name in
    protected) $PY exp_opt/exp_opt166/scripts/step4_protected166.py ;;
    servers_cli) $PY exp_opt/exp_opt166/scripts/step3_servers_cli166.py ;;
    pytest) $PY exp_opt/exp_opt166/scripts/step5_pytest166.py ;;
    source_audit) $PY exp_opt/exp_opt166/scripts/step4_source_audit166.py ;;
    gates) $PY exp_opt/exp_opt166/scripts/step5_gates166.py ;;
  esac >> "$LOG" 2>&1
  rc=$?
  echo "=== DONE $name rc=$rc $(date -u +%H:%M:%S)" >> "$LOG"
  [ $rc -ne 0 ] && exit $rc
done
