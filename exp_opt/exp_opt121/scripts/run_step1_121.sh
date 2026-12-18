#!/bin/bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/exp_opt/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts:$PWD/exp_opt/exp_opt121/scripts"
python3 exp_opt/exp_opt121/scripts/make_v121_dir121.py > exp_opt/exp_opt121/work/make_v121.log 2>&1
exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt121/scripts/build_layers121.py > exp_opt/exp_opt121/work/build121.log 2>&1
echo BUILD_RC=$? >> exp_opt/exp_opt121/work/build121.log
exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt121/scripts/finalize121.py > exp_opt/exp_opt121/work/finalize121.log 2>&1
echo FINALIZE_RC=$? >> exp_opt/exp_opt121/work/finalize121.log
exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt121/scripts/kernel_parity121.py > exp_opt/exp_opt121/work/parity121.log 2>&1
echo PARITY_RC=$? >> exp_opt/exp_opt121/work/parity121.log
exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt121/scripts/audit_kernels121.py > exp_opt/exp_opt121/work/audit121.log 2>&1
echo AUDIT_RC=$? >> exp_opt/exp_opt121/work/audit121.log
echo STEP1_DONE
