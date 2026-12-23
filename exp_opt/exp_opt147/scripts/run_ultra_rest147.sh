#!/bin/bash
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export MALLOC_ARENA_MAX=1
run() {
  ctx=$1; frac=$2; mode=$3
  echo "BEGIN ctx=$ctx frac=$frac mode=$mode $(date +%H:%M:%S)"
  exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt147/scripts/step2_ultralong147.py --ctx $ctx --frac $frac --idx-dtype fp8 --mode $mode --ntok 24 > exp_opt/exp_opt147/work/ultra_${ctx}_${mode}.log 2>&1
  rc=$?
  echo "END ctx=$ctx frac=$frac mode=$mode rc=$rc $(date +%H:%M:%S)"
  tail -2 exp_opt/exp_opt147/work/ultra_${ctx}_${mode}.log | cut -c1-260
}
run 524288 0.35 dflash2
run 524288 0.35 dspine2
run 1048576 0.25 k0
run 1048576 0.25 dflash2
run 1048576 0.25 dspine2
echo ALLDONE $(date +%H:%M:%S)
