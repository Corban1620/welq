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

# 1) clear stale spec_parity/graph/spec_vram rows and stale 2.80/3.00 K0 rows
python3 - <<'PY'
from pathlib import Path
import json
p=Path('exp_opt/exp_opt167/results/partE_core167.jsonl')
rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
keep=[]
for r in rows:
    k=r.get('kind')
    if k in ('partE_spec_parity167','partE_spec_vram167','partE_graph_eager167'):
        continue
    if k in ('partE_k0_ctx167','partE_k0_summary167') and r.get('tier') in ('2.80','3.00'):
        continue
    if k in ('partE_niah167','partE_niah_summary167'):
        continue
    keep.append(r)
p.write_text('\n'.join(json.dumps(r,sort_keys=True) for r in keep)+'\n')
print('cleaned partE jsonl -> kept',len(keep),flush=True)
PY

# 2) fresh spec parity + fresh per-mode VRAM peaks (2.50 first as a gate)
"$PY" "$S/partE_core167.py" --task spec_parity --tier 2.50 || echo "ERR spec 2.50"
"$PY" - <<'PY'
import json,sys
p='exp_opt/exp_opt167/results/partE_core167.jsonl'
rows=[json.loads(l) for l in open(p)]
vs=[r for r in rows if r.get('kind')=='partE_spec_vram167' and r.get('tier')=='2.50']
assert vs, 'no spec_vram row'
print('spec 2.50 peak', vs[-1]['peak_reserved_gib'], 'pass', vs[-1]['pass_all'], flush=True)
if not vs[-1]['pass_all']:
    sys.exit(3)
PY
if [ $? -ne 0 ]; then echo SPEC_PEAK_GATE_FAILED; exit 3; fi
for t in 2.80 3.00; do
  "$PY" "$S/partE_core167.py" --task spec_parity --tier "$t" || echo "ERR spec $t"
done

# 3) rerun K0 2.80 / 3.00 with canonical env
for t in 2.80 3.00; do
  "$PY" "$S/partE_core167.py" --task k0 --tier "$t" || echo "ERR k0 $t"
done

"$PY" "$S/partE_core167.py" --task niah || echo "ERR niah"

# 4) fresh matched 5-domain Part B (before/after x k0,auto,dflash) with per-mode peak reset
python3 - <<'PY'
from pathlib import Path
import shutil
res=Path('exp_opt/exp_opt167/results')
work=Path('exp_opt/exp_opt167/work'); work.mkdir(parents=True, exist_ok=True)
src=res/'partB_final167.jsonl'
if src.exists():
    shutil.copy2(src, work/'partB_final167_pre_peaks_reset.jsonl')
    src.unlink()
print('backed up + reset partB_final167.jsonl', flush=True)
PY
for tag in before after; do
  EXTRA=""
  if [ "$tag" = "before" ]; then EXTRA="--baseline"; fi
  for t in 2.50 2.80 3.00; do
    "$PY" "$S/partB_final167.py" $EXTRA --tag "$tag" --tier "$t" \
      --modes k0,auto,dflash --seeds 42,43,44 --out "$R/partB_final167.jsonl" || echo "ERR partB $tag $t"
  done
done
echo AFTER_PARTE_DONE
