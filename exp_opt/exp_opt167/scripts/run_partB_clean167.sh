#!/usr/bin/env bash
ulimit -c 0
set -u
ROOT=/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
cd "$ROOT"
source exp_opt/exp_opt1/configs/baseline.env
export PYTHONPATH="$ROOT"
export MALLOC_ARENA_MAX=1
export PYTORCH_CUDA_ALLOC_CONF=''
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
PY=exp_opt/exp_opt1/.venv/bin/python
S=exp_opt/exp_opt167/scripts
R=exp_opt/exp_opt167/results
python3 - <<'PY'
from pathlib import Path
import shutil
res=Path('exp_opt/exp_opt167/results'); work=Path('exp_opt/exp_opt167/work')
src=res/'partB_final167.jsonl'
if src.exists():
    shutil.copy2(src, work/'partB_final167_pre_safety96.jsonl'); src.unlink()
print('reset partB final for safety96 clean run', flush=True)
PY
for tag in before after; do
  EXTRA=""
  if [ "$tag" = "before" ]; then EXTRA="--baseline"; fi
  for t in 2.50 2.80 3.00; do
    "$PY" "$S/partB_final167.py" $EXTRA --tag "$tag" --tier "$t" \
      --modes k0,auto,dflash --seeds 42,43,44 --out "$R/partB_final167.jsonl" || echo "ERR partB $tag $t"
  done
done
echo PARTB_CLEAN_DONE
