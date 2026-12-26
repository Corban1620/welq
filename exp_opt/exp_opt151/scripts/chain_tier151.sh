#!/bin/bash
# exp151 per-tier build + pre-finalize + Stage3 scales + tail NLL + final finalize
set -euo pipefail
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
set -a
. exp_opt/exp_opt1/configs/baseline.env
set +a
export MALLOC_ARENA_MAX=1
PY=exp_opt/exp_opt1/.venv/bin/python
W=exp_opt/exp_opt151/work
R=exp_opt/exp_opt151/results
for tier in "$@"; do
  echo "[chain151] === build $tier $(date -Is)"
  $PY -u exp_opt/exp_opt151/scripts/step1_build151.py --tier "$tier" >> "$W/chain_build_${tier}.log" 2>&1
  echo "[chain151] === pre-finalize $tier $(date -Is)"
  $PY -u exp_opt/exp_opt151/scripts/step1_finalize151.py --tier "$tier" >> "$W/chain_final_${tier}.log" 2>&1
  echo "[chain151] === stage3 scales $tier $(date -Is)"
  $PY -u exp_opt/exp_opt151/scripts/stage3_scales151.py --tier "$tier" > "$W/chain_scales_${tier}.log" 2>&1
  echo "[chain151] === tail hidden $tier $(date -Is)"
  $PY -u exp_opt/exp_opt151/scripts/stage3_tail_nll151.py tier --tier "$tier" > "$W/chain_tailhidden_${tier}.log" 2>&1
  echo "[chain151] === tail optimize $tier $(date -Is)"
  $PY -u exp_opt/exp_opt151/scripts/stage3_tail_nll151.py optimize --tier "$tier" > "$W/chain_tail_${tier}.log" 2>&1
  echo "[chain151] === final finalize $tier $(date -Is)"
  $PY -u exp_opt/exp_opt151/scripts/step1_finalize151.py --tier "$tier" >> "$W/chain_final_${tier}.log" 2>&1
  echo "[chain151] === DONE $tier $(date -Is)"
done
