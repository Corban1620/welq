#!/bin/bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/exp_opt/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts"
# clean stale target outputs and proof checkpoints/candidate layer files (keep proof JSON diagnostics)
python3 - <<'PY'
import os,glob,shutil
base='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt120/results/'
for f in ['step1_build120.jsonl','build120_progress.jsonl','cal_long_counts120.jsonl','step1_integrity120.jsonl',
          'step1_leakage120.jsonl','protected_md5_120.jsonl','step1_kernel_parity120.jsonl','step2_welq_full120.jsonl']:
    p=base+f
    if os.path.exists(p): os.remove(p); print('removed',f)
for p in glob.glob('/home/corba/exp120_work/proof_ckpt_*'):
    shutil.rmtree(p); print('removed',p)
for p in glob.glob('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt120/work/proof_*_L25.pt'):
    os.remove(p); print('removed',p)
PY
echo "=== BUILD $(date) ==="
exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt120/scripts/build_layers120.py > exp_opt/exp_opt120/work/full120.log 2>&1
echo "BUILD RC=$? $(date)"
echo "=== FINALIZE $(date) ==="
exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt120/scripts/finalize120.py > exp_opt/exp_opt120/work/finalize120.log 2>&1
echo "FINALIZE RC=$? $(date)"
echo "=== PARITY $(date) ==="
exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt120/scripts/kernel_parity120.py > exp_opt/exp_opt120/work/parity120.log 2>&1
echo "PARITY RC=$? $(date)"
echo "=== COVERAGE $(date) ==="
python3 exp_opt/exp_opt120/scripts/analyze_coverage120.py > exp_opt/exp_opt120/work/coverage120.log 2>&1
echo "COVERAGE RC=$? $(date)"
echo "=== STEP2 FULL EVAL $(date) ==="
exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt119/scripts/eval_packed119.py --task welq --split full \
  --ckpt exp_opt/exp_opt120/work/welq_qwen4_35b_12gb_v120 --model-label welq_v120 \
  --out exp_opt/exp_opt120/results/step2_welq_full120.jsonl > exp_opt/exp_opt120/work/step2_eval120.log 2>&1
echo "STEP2 RC=$? $(date)"
echo ALL_DONE_120
