#!/bin/bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export WELQ_BUILD_DIR=/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/extbuild_viterbi124
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/exp_opt/exp_opt115/work/pydeps:$PWD:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts:$PWD/exp_opt/exp_opt123/scripts:$PWD/exp_opt/exp_opt124/scripts"
PY=exp_opt/exp_opt1/.venv/bin/python
OUT=exp_opt/exp_opt124/results/step3_l25_eval124.jsonl
LOG=exp_opt/exp_opt124/work/step3_l25_eval124.log
V121=exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121
V123=exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123
W=exp_opt/exp_opt124/work
run(){ echo "=== $* $(date) ===" >> $LOG; "$@" >> $LOG 2>&1; }
for b in 12 16; do
  if [ "$b" = "12" ]; then FIXED=$V121; else FIXED=$V123; fi
  for sp in smoke agentic; do
    run $PY -u exp_opt/exp_opt124/scripts/eval_l25_124.py --ckpt $FIXED --split $sp --label ${b}_baseline --out $OUT
  done
  for tag in CodecOnly FineMix; do
    for sp in smoke agentic; do
      run $PY -u exp_opt/exp_opt124/scripts/eval_l25_124.py --ckpt $FIXED --split $sp --label ${b}_${tag} --layer25-ckpt $W/cand_${b}_${tag}.pt --out $OUT
    done
  done
  for sp in smoke agentic; do
    run $PY -u exp_opt/exp_opt124/scripts/eval_l25_124.py --ckpt $FIXED --split $sp --label ${b}_Mia_v2_L25 --mia-sd /dev/shm/mia_v2_${b}gb_L25_sd.pt --out $OUT
  done
done
echo L25_EVAL_DONE
