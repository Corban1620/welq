#!/bin/bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export WELQ_BUILD_DIR=/home/corba/exp119_work/extbuild_viterbi119
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/exp_opt/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts:$PWD/exp_opt/exp_opt121/scripts:$PWD/exp_opt/exp_opt123/scripts"
rm -f exp_opt/exp_opt123/results/step0_preflight_eval123.jsonl
for tag in A1_Unif25_plus_30 A2_OptMix_20_25_30; do
  for split in agentic smoke; do
    echo "=== PREFLIGHT EVAL $tag $split $(date) ==="
    exp_opt/exp_opt1/.venv/bin/python -u exp_opt/exp_opt120/scripts/eval_variant120.py \
      --ckpt exp_opt/exp_opt123/work/proof_ckpt_${tag} --split ${split} --label ${tag} \
      --out exp_opt/exp_opt123/results/step0_preflight_eval123.jsonl >> exp_opt/exp_opt123/work/step0_preflight_eval123.log 2>&1
  done
done
echo PREFLIGHT_EVAL_DONE
