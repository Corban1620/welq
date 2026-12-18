#!/bin/bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/exp_opt/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts"
exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt120/scripts/cal_long_counts120.py > exp_opt/exp_opt120/work/cal_long_counts120.log 2>&1
echo "COUNTS_RC=$? $(date)" >> exp_opt/exp_opt120/work/cal_long_counts120.log
