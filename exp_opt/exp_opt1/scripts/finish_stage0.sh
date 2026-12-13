#!/usr/bin/env bash
# Detached Stage 0 driver: waits for the running 2.0 sc_measure, then finishes both bitrates.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; . configs/baseline.env; set +a
LOG="$PWD/results/logs/stage0_finish.log"
mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
echo "=== finish_stage0 start $(date -u) ==="

count_results() {
    "$PYTHON" - "$1" <<'PY'
import json, sys
try:
    print(len(json.load(open(sys.argv[1])).get("results", [])))
except Exception:
    print(0)
PY
}

wait_sc() {
    local file="$1" target="$2" deadline=$((SECONDS + 10800))
    while [[ $SECONDS -lt $deadline ]]; do
        local n
        n="$(count_results "$file")"
        if [[ "$n" -ge "$target" ]]; then
            echo "sc_measure complete: $n results in $file"
            return 0
        fi
        sleep 30
    done
    echo "TIMEOUT waiting for $file ($(count_results "$file")/$target)"
    return 1
}

run_eval() {
    local bpw="$1" model="$OUT_ROOT/${OUTPUT_NAME}_${bpw}bpw" cache="$PWD/work/eval/$bpw"
    mkdir -p "$cache"
    echo "--- [$bpw] teacher logits ---"
    "$PYTHON" scripts/eval_paired.py --phase teacher \
        --config-dir "$model" --out-dir "$cache"
    echo "--- [$bpw] student eval ---"
    "$PYTHON" scripts/eval_paired.py --phase student \
        --config-dir "$model" --student-model "$model" \
        --out-dir "$cache" --out "$PWD/results/eval_${bpw}.json"
    echo "--- [$bpw] decode probe ---"
    "$PYTHON" scripts/bench_decode.py --model "$model" --out "$PWD/results/bench_${bpw}.json" \
        || echo "decode probe failed; recording without t/s"
    echo "--- [$bpw] record row ---"
    "$PYTHON" scripts/record_result.py \
        --eval "$PWD/results/eval_${bpw}.json" \
        --sc "$PWD/results/sc_${bpw}.json" \
        --bench "$PWD/results/bench_${bpw}.json" \
        --bitrate "$bpw" --seed "$EVAL_SEED"
}

# 2.0: sc_measure already running detached; wait for it, then evaluate.
wait_sc "$PWD/results/sc_2.0.json" 72 || echo "WARNING: 2.0 sc incomplete, continuing"
run_eval 2.0

# 2.5: convert, measure, evaluate.
echo "--- [2.5] conversion ---"
bash scripts/run_baseline.sh 2.5
echo "--- [2.5] sc_measure ---"
bash scripts/run_sc_measure.sh "$MODEL_HF_DIR" "$PWD/results/sc_2.5.json"
wait_sc "$PWD/results/sc_2.5.json" 72 || echo "WARNING: 2.5 sc incomplete, continuing"
run_eval 2.5

echo "=== finish_stage0 done $(date -u) ==="
