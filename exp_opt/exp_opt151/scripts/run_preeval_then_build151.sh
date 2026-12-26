#!/bin/bash
# wait for WT2 teacher, run anchor evaluations, then build/Stage3 tier 2.0
set -euo pipefail
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
set -a
. exp_opt/exp_opt1/configs/baseline.env
set +a
export MALLOC_ARENA_MAX=1
PY=exp_opt/exp_opt1/.venv/bin/python
W=exp_opt/exp_opt151/work
R=exp_opt/exp_opt151/results
while [ ! -f "$R/step0_teacher_wt2_151.jsonl" ]; do sleep 2; done
echo "[preeval151] WT2 teacher ready $(date -Is)"
$PY -u exp_opt/exp_opt151/scripts/step2_eval_wt2_151.py --model bf16 > "$W/preeval_wt2_bf16.log" 2>&1
$PY -u exp_opt/exp_opt151/scripts/step2_eval_honk151.py --honk 20 > "$W/preeval_honk20_suite.log" 2>&1
$PY -u exp_opt/exp_opt151/scripts/step2_eval_honk151.py --honk 25 > "$W/preeval_honk25_suite.log" 2>&1
$PY -u exp_opt/exp_opt151/scripts/step2_eval_wt2_151.py --model honk20 > "$W/preeval_honk20_wt2.log" 2>&1
$PY -u exp_opt/exp_opt151/scripts/step2_eval_wt2_151.py --model honk25 > "$W/preeval_honk25_wt2.log" 2>&1
$PY -u exp_opt/exp_opt151/scripts/step2_eval_welq151.py --ckpt-dir exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw --label welq_cascade3_30b_3.0bpw_frozen141 --out-tag frozen141 > "$W/preeval_frozen141_suite.log" 2>&1
$PY -u exp_opt/exp_opt151/scripts/step2_eval_wt2_151.py --model frozen141 > "$W/preeval_frozen141_wt2.log" 2>&1
echo "[preeval151] anchors done $(date -Is)"
bash exp_opt/exp_opt151/scripts/chain_tier151.sh 2.0 > "$W/chain_master_2.0.log" 2>&1
echo "[preeval151] tier 2.0 pipeline done $(date -Is)"
