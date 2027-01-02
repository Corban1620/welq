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
python3 - <<'PY'
from pathlib import Path
import json
p=Path('exp_opt/exp_opt167/results/partE_core167.jsonl')
rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
keep=[r for r in rows if r.get('kind') not in ('partE_k0_ctx167','partE_k0_summary167')]
p.write_text('\n'.join(json.dumps(r,sort_keys=True) for r in keep)+'\n')
print('kept',len(keep),flush=True)
PY
for t in 2.50 2.80 3.00; do
  "$PY" "$S/partE_core167.py" --task k0 --tier "$t" || echo "ERR k0 $t"
done
for t in 2.50 2.80 3.00; do
  "$PY" "$S/partE_core167.py" --task fp32 --tier "$t" || echo "ERR fp32 $t"
done
"$PY" "$S/partE_core167.py" --task v146 || echo "ERR v146"
"$PY" "$S/partE_core167.py" --task niah || echo "ERR niah"
"$PY" "$S/cross_smoke167.py" || echo "ERR cross"
echo PARTE_FINAL_DONE
