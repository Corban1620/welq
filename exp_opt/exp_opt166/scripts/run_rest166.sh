#!/bin/bash
set -u
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
source exp_opt/exp_opt1/configs/baseline.env
export PYTHONPATH=. MALLOC_ARENA_MAX=1
PY=exp_opt/exp_opt1/.venv/bin/python
LOG=/tmp/opencode/exp166_rest.log
: > "$LOG"
# wait for 3.00 Nemo process
while kill -0 862366 2>/dev/null; do sleep 10; done
if ! grep -q '\[nemo166:3.00\] DONE' /tmp/opencode/exp166_nemo300all.log 2>/dev/null; then
  echo "NEMO300 FAILED; aborting rest" >> "$LOG"; exit 1
fi
echo "=== NEMO300 finished $(date -u +%H:%M:%S)" >> "$LOG"
# Cascade-3 fresh gates, separate process per tier
python3 -c "from pathlib import Path; Path('exp_opt/exp_opt166/results/step2_cascade166.jsonl').unlink(missing_ok=True)"
for t in 2.0 2.25 2.5; do
  echo "=== START cascade $t $(date -u +%H:%M:%S)" >> "$LOG"
  $PY exp_opt/exp_opt166/scripts/step2_cascade166.py --tier $t --out exp_opt/exp_opt166/results/step2_cascade166.jsonl >> "$LOG" 2>&1
  rc=$?; echo "=== DONE cascade $t rc=$rc $(date -u +%H:%M:%S)" >> "$LOG"
  [ $rc -ne 0 ] && exit $rc
done
# Muse fresh exp165 gate suite (shared spec refactor regression)
S=exp_opt/exp_opt165/scripts
for spec in "lossless:$S/step2_lossless165.py" "longctx:$S/step2_lossless_longctx165.py" "mr:$S/step2_mr_parity165.py" "copy:$S/step3_bench_copy165.py --n 64" "kv:$S/step4_kv64k165.py"; do
  name=${spec%%:*}; cmd=${spec#*:}
  echo "=== START muse $name $(date -u +%H:%M:%S)" >> "$LOG"
  $PY $cmd >> "$LOG" 2>&1
  rc=$?; echo "=== DONE muse $name rc=$rc $(date -u +%H:%M:%S)" >> "$LOG"
  [ $rc -ne 0 ] && exit $rc
done
echo "=== START muse real $(date -u +%H:%M:%S)" >> "$LOG"
$PY $S/step3_bench_real165.py --temps 0.0,1.0 --n 64 --modes k0,lookup,m8,m16,dspark,auto --out exp_opt/exp_opt166/work/muse_real165.jsonl >> "$LOG" 2>&1
rc=$?; echo "=== DONE muse real rc=$rc $(date -u +%H:%M:%S)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
cp exp_opt/exp_opt165/results/step2_lossless165.jsonl exp_opt/exp_opt166/results/muse_lossless166.jsonl
cp exp_opt/exp_opt165/results/step2_lossless_longctx165.jsonl exp_opt/exp_opt166/results/muse_longctx166.jsonl
cp exp_opt/exp_opt165/results/step2_mr_parity165.jsonl exp_opt/exp_opt166/results/muse_mr_parity166.jsonl
cp exp_opt/exp_opt165/results/step3_bench_copy165.jsonl exp_opt/exp_opt166/results/muse_copy166.jsonl
cp exp_opt/exp_opt165/results/step4_kv64k165.jsonl exp_opt/exp_opt166/results/muse_kv166.jsonl
cp exp_opt/exp_opt166/work/muse_real165.jsonl exp_opt/exp_opt166/results/muse_real166.jsonl
# protected audit
echo "=== START protected $(date -u +%H:%M:%S)" >> "$LOG"
$PY exp_opt/exp_opt166/scripts/step4_protected166.py >> "$LOG" 2>&1
rc=$?; echo "=== DONE protected rc=$rc $(date -u +%H:%M:%S)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
# servers + cli
echo "=== START servers_cli $(date -u +%H:%M:%S)" >> "$LOG"
$PY exp_opt/exp_opt166/scripts/step3_servers_cli166.py >> "$LOG" 2>&1
rc=$?; echo "=== DONE servers_cli rc=$rc $(date -u +%H:%M:%S)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
# pytest
echo "=== START pytest $(date -u +%H:%M:%S)" >> "$LOG"
$PY exp_opt/exp_opt166/scripts/step5_pytest166.py >> "$LOG" 2>&1
rc=$?; echo "=== DONE pytest rc=$rc $(date -u +%H:%M:%S)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
# source audit final
echo "=== START source_audit $(date -u +%H:%M:%S)" >> "$LOG"
$PY exp_opt/exp_opt166/scripts/step4_source_audit166.py >> "$LOG" 2>&1
rc=$?; echo "=== DONE source_audit rc=$rc $(date -u +%H:%M:%S)" >> "$LOG"
[ $rc -ne 0 ] && exit $rc
# gates
echo "=== START gates $(date -u +%H:%M:%S)" >> "$LOG"
$PY exp_opt/exp_opt166/scripts/step5_gates166.py >> "$LOG" 2>&1
rc=$?; echo "=== DONE gates rc=$rc $(date -u +%H:%M:%S)" >> "$LOG"
exit $rc
