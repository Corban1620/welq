#!/bin/bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/exp_opt/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts"
python3 - <<'PY'
import os
p='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt120/results/proof_eval120.jsonl'
if os.path.exists(p): os.remove(p)
p2='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt120/results/proof_gate120.jsonl'
if os.path.exists(p2): os.remove(p2)
PY
python3 exp_opt/exp_opt120/scripts/proof_ckpt120.py --stage dirs --layer 25
for tag in R1 R2; do
  for split in agentic smoke; do
    echo "=== EVAL proof $tag $split $(date) ==="
    exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt120/scripts/eval_variant120.py \
      --ckpt exp_opt/exp_opt120/work/proof_ckpt_${tag} --split ${split} --label ${tag} \
      --out exp_opt/exp_opt120/results/proof_eval120.jsonl
  done
done
python3 exp_opt/exp_opt120/scripts/proof_ckpt120.py --stage gate --layer 25
echo PROOF_EVAL_DONE
