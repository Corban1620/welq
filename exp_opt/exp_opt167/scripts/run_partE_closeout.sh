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

echo "=== Part E stage A: MC + spec parity ==="
for t in 2.50 2.80 3.00; do
  "$PY" "$S/partB_mc167.py" --tier "$t" || echo "ERR mc $t"
  "$PY" "$S/partE_core167.py" --task spec_parity --tier "$t" || echo "ERR spec_parity $t"
done

echo "=== Part E stage B: K0 / prefill2K / v146 / FP32 ==="
for t in 2.50 2.80 3.00; do
  "$PY" "$S/partE_core167.py" --task k0 --tier "$t" || echo "ERR k0 $t"
  "$PY" "$S/partE_core167.py" --task fp32 --tier "$t" || echo "ERR fp32 $t"
done
"$PY" "$S/partE_core167.py" --task v146 || echo "ERR v146"

echo "=== Part E stage C: NIAH / cross smoke / live server grammar+vision ==="
"$PY" "$S/partE_core167.py" --task niah || echo "ERR niah"
"$PY" "$S/cross_smoke167.py" || echo "ERR cross"
"$PY" "$S/partCD_server_live167.py" --part grammar || echo "ERR live grammar"
"$PY" "$S/partCD_server_live167.py" --part vision || echo "ERR live vision"
"$PY" "$S/partC_vision_test167.py" --part engine || echo "ERR engine vision"

echo "=== Part D stage: llguidance live engine grammar ==="
"$PY" "$S/partD_grammar_live167.py" --tier 2.50 || echo "ERR grammar live 2.50"
"$PY" "$S/partD_grammar_live167.py" --tier 3.00 || echo "ERR grammar live 3.00"

echo "=== Audits: pytest / kernel spills / protected / source ==="
"$PY" "$S/pytest_wrap167.py" || echo "ERR pytest"
"$PY" "$S/audit_kernels167.py" || echo "ERR kernel audit"
"$PY" "$S/protected_md5_167.py" || echo "ERR protected"
"$PY" "$S/source_audit167.py" || echo "ERR source audit"

date > "$ROOT/exp_opt/exp_opt167/results/partE_done.flag"
echo ALL_PART_E_DONE
