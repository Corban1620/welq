#!/bin/bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/exp_opt/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts:$PWD/exp_opt/exp_opt121/scripts"
python3 - <<'PY'
from pathlib import Path
p=Path('exp_opt/exp_opt121/results/step2_welq_full121.jsonl')
if p.exists(): p.unlink()
PY
exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt119/scripts/eval_packed119.py --task welq --split full \
  --ckpt exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121 --model-label welq_v121 \
  --out exp_opt/exp_opt121/results/step2_welq_full121.jsonl > exp_opt/exp_opt121/work/step2_eval121.log 2>&1
python3 exp_opt/exp_opt121/scripts/collect_refs121.py >> exp_opt/exp_opt121/work/collect_refs121.log 2>&1
echo STEP2_DONE
