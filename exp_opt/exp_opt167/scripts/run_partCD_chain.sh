#!/usr/bin/env bash
ulimit -c 0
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
"$PY" "$S/partC_vision_test167.py" --part standalone || echo "ERR C standalone"
"$PY" "$S/partC_vision_test167.py" --part engine || echo "ERR C engine"
"$PY" "$S/partCD_server_live167.py" --part vision || echo "ERR live vision"
"$PY" "$S/partD_grammar_live167.py" --tier 2.50 || echo "ERR D 2.50"
"$PY" "$S/partD_grammar_live167.py" --tier 3.00 || echo "ERR D 3.00"
"$PY" "$S/partCD_server_live167.py" --part grammar || echo "ERR live grammar"
date > "$ROOT/exp_opt/exp_opt167/results/partCD_done.flag"
echo ALL_PART_CD_DONE
