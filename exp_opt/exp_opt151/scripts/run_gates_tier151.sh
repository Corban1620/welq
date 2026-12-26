#!/bin/bash
set -euo pipefail
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
set -a
. exp_opt/exp_opt1/configs/baseline.env
set +a
export MALLOC_ARENA_MAX=1
export WELQ_NEMOTRON_BUILD_DIR="$PWD/exp_opt/exp_opt151/work/extbuild_nemotron151"
export WELQ_VITERBI_BUILD_DIR="$PWD/exp_opt/exp_opt151/work/extbuild_viterbi151"
PY=exp_opt/exp_opt1/.venv/bin/python
W=exp_opt/exp_opt151/work
tier=$1
echo "[gates151] suite eval $tier $(date -Is)"
$PY -u exp_opt/exp_opt151/scripts/step2_eval_welq151.py --ckpt-dir "exp_opt/exp_opt151/work/ckpt/welq_nemotron_cascade3_30b_${tier}bpw" --label "welq_cascade3_30b_${tier}bpw_ultra" --out-tag "welq${tier}" > "$W/gates_eval_suite_${tier}.log" 2>&1
echo "[gates151] WT2 eval $tier $(date -Is)"
$PY -u exp_opt/exp_opt151/scripts/step2_eval_wt2_151.py --model "$tier" > "$W/gates_eval_wt2_${tier}.log" 2>&1
echo "[gates151] parity $tier $(date -Is)"
$PY -u exp_opt/exp_opt151/scripts/step3_engine_parity151.py --tier "$tier" > "$W/gates_parity_${tier}.log" 2>&1
echo "[gates151] bench $tier $(date -Is)"
$PY -u exp_opt/exp_opt151/scripts/step3_engine_bench151.py --tier "$tier" > "$W/gates_bench_${tier}.log" 2>&1
echo "[gates151] server $tier $(date -Is)"
$PY -u exp_opt/exp_opt151/scripts/step3_server151.py --tier "$tier" > "$W/gates_server_${tier}.log" 2>&1
echo "[gates151] NIAH $tier $(date -Is)"
$PY -u exp_opt/exp_opt151/scripts/step3_niah151.py --tier "$tier" > "$W/gates_niah_${tier}.log" 2>&1
echo "[gates151] DONE $tier $(date -Is)"
