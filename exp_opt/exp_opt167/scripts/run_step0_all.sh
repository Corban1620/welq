#!/usr/bin/env bash
set -u
ROOT=/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
cd "$ROOT"
source exp_opt/exp_opt1/configs/baseline.env
export PYTHONPATH="$ROOT"
export MALLOC_ARENA_MAX=1
export PYTORCH_CUDA_ALLOC_CONF=''
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
PY=exp_opt/exp_opt1/.venv/bin/python
S=exp_opt/exp_opt167/scripts

for t in 2.50 2.80 3.00; do
  STEP0_MODE=prefill "$PY" "$S/step0_profile167.py" --mode prefill --tier "$t" || echo "ERR prefill $t"
done
for t in 2.50 2.80 3.00; do
  "$PY" "$S/step0_profile167.py" --mode sampled --tier "$t" || echo "ERR sampled $t"
done
"$PY" "$S/step0_vision167.py" --part gpu || echo "ERR vision gpu"
"$PY" "$S/step0_qwen4_167.py" --tier 2.25 --phase step0 || echo "ERR qwen 2.25"
"$PY" "$S/step0_qwen4_167.py" --tier 3.0 --phase step0 || echo "ERR qwen 3.0"
"$PY" "$S/step0_vision167.py" --part cpu || echo "ERR vision cpu ref"

date > exp_opt/exp_opt167/results/step0_done.flag
echo ALL_STEP0_DONE
