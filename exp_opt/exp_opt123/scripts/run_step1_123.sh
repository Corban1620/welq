#!/bin/bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/exp_opt/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts:$PWD/exp_opt/exp_opt121/scripts:$PWD/exp_opt/exp_opt123/scripts"
PY=exp_opt/exp_opt1/.venv/bin/python
$PY -u exp_opt/exp_opt123/scripts/build_layers123.py > exp_opt/exp_opt123/work/build123.log 2>&1
echo BUILD_RC=$? >> exp_opt/exp_opt123/work/build123.log
$PY -u exp_opt/exp_opt123/scripts/finalize_ckpt123.py > exp_opt/exp_opt123/work/finalize123.log 2>&1
echo FINALIZE_RC=$? >> exp_opt/exp_opt123/work/finalize123.log
$PY -u exp_opt/exp_opt123/scripts/kernel_parity123.py > exp_opt/exp_opt123/work/parity123.log 2>&1
echo PARITY_RC=$? >> exp_opt/exp_opt123/work/parity123.log
$PY -u exp_opt/exp_opt123/scripts/audit_kernels123.py > exp_opt/exp_opt123/work/audit123.log 2>&1
echo AUDIT_RC=$? >> exp_opt/exp_opt123/work/audit123.log
$PY -u exp_opt/exp_opt123/scripts/audit_engine_decode123.py > exp_opt/exp_opt123/work/audit_decode123.log 2>&1
echo AUDIT_DECODE_RC=$? >> exp_opt/exp_opt123/work/audit_decode123.log
echo STEP1_RUN_DONE
