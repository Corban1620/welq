#!/usr/bin/env bash
set -e
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
unset WELQ_NEMO_FREQ WELQ_NEMO_EXPERT_FREQ WELQ_TIER_PLAN WELQ_PREFILL_PAIR_MODE
export PYTHONPATH=.
export MALLOC_ARENA_MAX=1
PYBIN=exp_opt/exp_opt1/.venv/bin/python
LOGD=/tmp/opencode/exp163_logs
mkdir -p "$LOGD"
python3 - <<'PY'
from pathlib import Path
r=Path('exp_opt/exp_opt163/results')
for p in r.iterdir():
    if p.name != 'step0_manifest_base163.jsonl':
        p.unlink()
PY
run() {
  name="$1"; shift
  echo "=== START $name $(date -u +%H:%M:%S) ==="
  "$@" > "$LOGD/$name.log" 2>&1
  rc=$?
  echo "=== DONE $name rc=$rc $(date -u +%H:%M:%S) ==="
  return $rc
}
for t in 2.50 2.80 3.00; do
  run "parity_$t" "$PYBIN" exp_opt/exp_opt163/scripts/step1_parity163.py --tiers "$t"
done
run fp32 "$PYBIN" exp_opt/exp_opt163/scripts/step1_fp32_parity163.py --tier 2.50
run fp32_280 "$PYBIN" exp_opt/exp_opt163/scripts/step1_fp32_parity163.py --tier 2.80
run fp32_300 "$PYBIN" exp_opt/exp_opt163/scripts/step1_fp32_parity163.py --tier 3.00
for t in 2.50 2.80 3.00; do
  run "bench_spec_$t" "$PYBIN" exp_opt/exp_opt163/scripts/step2_bench163.py --tier "$t"
done
for t in 2.50 2.80 3.00 v146; do
  run "bench_core_$t" "$PYBIN" exp_opt/exp_opt163/scripts/step3_bench163.py --tier "$t"
done
for t in 2.50 2.80 3.00; do
  run "niah_$t" "$PYBIN" exp_opt/exp_opt163/scripts/step4_niah163.py --tier "$t" --ctx 32768 --depth 0.5
done
run live "$PYBIN" exp_opt/exp_opt163/scripts/step5_live_serving163.py --auto-tiers 2.50,2.80,3.00 --dflash-smoke 3.00
run cli_audit "$PYBIN" exp_opt/exp_opt163/scripts/step5b_cli163.py
run kernel "$PYBIN" exp_opt/exp_opt163/scripts/step6_kernel_audit163.py
run protected "$PYBIN" exp_opt/exp_opt163/scripts/step7_protected163.py
run pytest "$PYBIN" exp_opt/exp_opt163/scripts/step8_pytest163.py
run source_audit "$PYBIN" exp_opt/exp_opt163/scripts/step9_source_audit163.py
run cleanup "$PYBIN" exp_opt/exp_opt163/scripts/step10_cleanup163.py
echo "=== ALL PART1 VERIFICATION DONE $(date -u +%H:%M:%S) ==="
