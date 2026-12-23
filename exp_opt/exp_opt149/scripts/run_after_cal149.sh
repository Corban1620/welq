#!/bin/bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
unset HSA_OVERRIDE_GFX_VERSION
export MALLOC_ARENA_MAX=1
export PYTORCH_CUDA_ALLOC_CONF=
PY=exp_opt/exp_opt1/.venv/bin/python
while kill -0 520079 2>/dev/null; do sleep 20; done
if [ ! -f exp_opt/exp_opt149/results/step0_cal_sc149.jsonl ]; then
  echo "CAL_SC FAILED" > exp_opt/exp_opt149/work/run225b.log
  exit 1
fi
echo "=== NGRAM ===" >> exp_opt/exp_opt149/work/run225b.log
$PY -u exp_opt/exp_opt149/scripts/step0_ngram_sc149.py >> exp_opt/exp_opt149/work/run225b.log 2>&1
echo "=== BUILD 225 ===" >> exp_opt/exp_opt149/work/run225b.log
$PY -u exp_opt/exp_opt149/scripts/build_layers149.py --tier 2.25 --quant-mode ultra >> exp_opt/exp_opt149/work/run225b.log 2>&1
echo "=== STAGE3 SCALES 225 ===" >> exp_opt/exp_opt149/work/run225b.log
$PY -u exp_opt/exp_opt149/scripts/stage3_scales149.py --tier 2.25 >> exp_opt/exp_opt149/work/run225b.log 2>&1
echo "=== STAGE3 TAIL 225 ===" >> exp_opt/exp_opt149/work/run225b.log
$PY -u exp_opt/exp_opt149/scripts/stage3_tail149.py --tier 2.25 >> exp_opt/exp_opt149/work/run225b.log 2>&1
echo "=== FINALIZE 225 ===" >> exp_opt/exp_opt149/work/run225b.log
$PY -u exp_opt/exp_opt149/scripts/finalize149.py --tier 2.25 >> exp_opt/exp_opt149/work/run225b.log 2>&1
echo "=== DONE 225 ===" >> exp_opt/exp_opt149/work/run225b.log
