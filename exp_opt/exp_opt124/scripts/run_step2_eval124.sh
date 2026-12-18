#!/bin/bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export WELQ_BUILD_DIR=/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/extbuild_viterbi124
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:$PWD/exp_opt/exp_opt115/work/pydeps:$PWD/exp_opt/exp_opt118/scripts:$PWD/exp_opt/exp_opt119/scripts:$PWD/exp_opt/exp_opt120/scripts:$PWD/exp_opt/exp_opt123/scripts"
PY=exp_opt/exp_opt1/.venv/bin/python
OUT=exp_opt/exp_opt124/results/step2_engram_eval124.jsonl
CK=exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123
$PY -u exp_opt/exp_opt124/scripts/eval_engram124.py --ckpt $CK --split smoke --label v123_nf4_base --out $OUT >> exp_opt/exp_opt124/work/step2_eval124.log 2>&1
$PY -u exp_opt/exp_opt124/scripts/eval_engram124.py --ckpt $CK --split agentic --label v123_nf4_base --out $OUT >> exp_opt/exp_opt124/work/step2_eval124.log 2>&1
$PY -u exp_opt/exp_opt124/scripts/eval_engram124.py --ckpt $CK --split smoke --label v123_engram_v2 \
  --engram-smoke-dir exp_opt/exp_opt124/work/compact_smoke_v2 --out $OUT >> exp_opt/exp_opt124/work/step2_eval124.log 2>&1
$PY -u exp_opt/exp_opt124/scripts/eval_engram124.py --ckpt $CK --split agentic --label v123_engram_v2 \
  --engram-full-dir exp_opt/exp_opt124/work/compact_full_v2 --out $OUT >> exp_opt/exp_opt124/work/step2_eval124.log 2>&1
echo PLUG_EVAL_DONE
