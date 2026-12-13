#!/usr/bin/env bash
# Convert the pinned BF16 model to stock EXL3 at one bitrate. Usage: ./run_baseline.sh 2.0
set -euo pipefail

BITRATE=${1:?usage: $0 <bitrate>}
: "${EXLLAMA_DIR:?source configs/baseline.env}"
: "${PYTHON:?source configs/baseline.env}"
: "${MODEL_HF_DIR:?source configs/baseline.env}"

OUT_DIR="$OUT_ROOT/${OUTPUT_NAME}_${BITRATE}bpw"
WORK_DIR="$WORK_ROOT/bpw_${BITRATE}"
LOG_DIR="$PWD/results/logs"
mkdir -p "$OUT_DIR" "$WORK_DIR" "$LOG_DIR"

if [[ -f "$WORK_DIR/args.json" ]]; then
    echo "-- Resuming checkpointed conversion in $WORK_DIR"
    cd "$EXLLAMA_DIR"
    "$PYTHON" convert.py -w "$WORK_DIR" -r 2>&1 | tee -a "$LOG_DIR/convert_${BITRATE}.log"
elif [[ -z "$(ls -A "$OUT_DIR")" ]]; then
    echo "-- Converting $MODEL_HF_DIR @ ${BITRATE} bpw -> $OUT_DIR"
    cd "$EXLLAMA_DIR"
    "$PYTHON" convert.py \
        -i "$MODEL_HF_DIR" \
        -o "$OUT_DIR" \
        -w "$WORK_DIR" \
        -b "$BITRATE" \
        -hb "$HEAD_BITS" \
        -d "$DEVICE" \
        -cr "$CAL_ROWS" \
        -cc "$CAL_COLS" 2>&1 | tee "$LOG_DIR/convert_${BITRATE}.log"
else
    echo "-- $OUT_DIR already exists; skipping conversion (delete it to redo)"
fi

echo "-- Result: $OUT_DIR"
