#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source ../exp_opt1/configs/baseline.env
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
PY=../exp_opt1/.venv/bin/python
truncate -s 0 results/bench113.jsonl results/zeroshot113.jsonl results/parity113.jsonl results/engine113.jsonl
$PY -u scripts/assembly113.py > results/assembly113_run.log 2>&1
echo ASSEMBLY_DONE $(date +%T)
$PY -u scripts/verify_kernel113.py > results/verify_kernel113.log 2>&1
echo VERIFY_KERNEL_DONE $(date +%T)
$PY -u scripts/bench113.py --model welq_v113 --benches WT2,C4,OOD3 > results/bench113_run.log 2>&1
echo BENCH_DONE $(date +%T)
$PY -u scripts/lmhead_quality113.py > results/lmhead_quality113_run.log 2>&1
echo LMHEAD_DONE $(date +%T)
$PY -u scripts/zeroshot113.py --model welq_v113 --tasks lambada,hellaswag,arc,winogrande > results/zeroshot113_run.log 2>&1
echo ZEROSHOT_DONE $(date +%T)
$PY -u scripts/merge_eval113.py > results/merge_eval113.log 2>&1
echo MERGE_DONE $(date +%T)
$PY -u scripts/test_engine113.py --side engine > results/parity113_engine.log 2>&1
echo ENGINE_SIDE_DONE $(date +%T)
$PY -u scripts/test_engine113.py --side hf > results/parity113_hf.log 2>&1
echo HF_SIDE_DONE $(date +%T)
$PY -u scripts/bench_engine113.py --ctxs 128,2048,8192 --components > results/engine113_run.log 2>&1
echo ENGINE_BENCH_DONE $(date +%T)
