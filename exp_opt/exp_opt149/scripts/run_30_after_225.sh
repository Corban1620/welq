#!/bin/bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
unset HSA_OVERRIDE_GFX_VERSION
export MALLOC_ARENA_MAX=1
export PYTORCH_CUDA_ALLOC_CONF=
PY=exp_opt/exp_opt1/.venv/bin/python
while true; do
  if grep -q "=== DONE 225 ===" exp_opt/exp_opt149/work/run225d.log 2>/dev/null; then break; fi
  if grep -q "CAL_SC FAILED" exp_opt/exp_opt149/work/run225d.log 2>/dev/null; then exit 1; fi
  sleep 30
done
echo "=== BUILD 30 ===" >> exp_opt/exp_opt149/work/run30.log
$PY -u exp_opt/exp_opt149/scripts/build_layers149.py --tier 3.0 --quant-mode ultra >> exp_opt/exp_opt149/work/run30.log 2>&1
echo "=== STAGE3 SCALES 30 ===" >> exp_opt/exp_opt149/work/run30.log
$PY -u exp_opt/exp_opt149/scripts/stage3_scales149.py --tier 3.0 >> exp_opt/exp_opt149/work/run30.log 2>&1
echo "=== STAGE3 TAIL 30 ===" >> exp_opt/exp_opt149/work/run30.log
$PY -u exp_opt/exp_opt149/scripts/stage3_tail149.py --tier 3.0 >> exp_opt/exp_opt149/work/run30.log 2>&1
echo "=== FINALIZE 30 ===" >> exp_opt/exp_opt149/work/run30.log
$PY -u exp_opt/exp_opt149/scripts/finalize149.py --tier 3.0 >> exp_opt/exp_opt149/work/run30.log 2>&1
echo "=== DONE 30 ===" >> exp_opt/exp_opt149/work/run30.log
