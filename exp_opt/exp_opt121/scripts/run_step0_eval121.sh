#!/bin/bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/exp_opt/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts:$PWD/exp_opt/exp_opt121/scripts"
python3 - <<'PY'
from pathlib import Path
p=Path('exp_opt/exp_opt121/results/step0_eval121.jsonl')
if p.exists(): p.unlink()
PY
exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt121/scripts/proof_ckpt121.py --layer 25 > exp_opt/exp_opt121/work/proof_dirs121.log 2>&1
for tag in R1b R1c; do
  for split in agentic smoke; do
    echo "=== EVAL step0 $tag $split $(date) ==="
    exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt120/scripts/eval_variant120.py \
      --ckpt exp_opt/exp_opt121/work/proof_ckpt_${tag} --split ${split} --label ${tag} \
      --out exp_opt/exp_opt121/results/step0_eval121.jsonl >> exp_opt/exp_opt121/work/step0_eval121.log 2>&1
  done
done
python3 exp_opt/exp_opt121/scripts/gate121.py > exp_opt/exp_opt121/work/gate121.log 2>&1
python3 exp_opt/exp_opt121/scripts/collect_refs121.py > exp_opt/exp_opt121/work/collect_refs121.log 2>&1
echo STEP0_EVAL_DONE
