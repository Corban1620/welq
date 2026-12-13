#!/usr/bin/env bash
# Per-tensor KL sensitivity on the BF16 model (engine's own sc_measure.py).
# sc_measure injects noise into unquantized LinearFP16 weights: pass MODEL_HF_DIR,
# not an EXL3 output directory.
# Usage: bash scripts/run_sc_measure.sh "$MODEL_HF_DIR" results/sc_2.0.json
set -euo pipefail

MODEL_DIR=${1:?usage: $0 <bf16_model_dir> <out_json>}
OUT_JSON=${2:?usage: $0 <bf16_model_dir> <out_json>}
: "${EXLLAMA_DIR:?source configs/baseline.env}"
: "${PYTHON:?source configs/baseline.env}"

mkdir -p "$(dirname "$OUT_JSON")"
OUT_JSON="$(cd "$(dirname "$OUT_JSON")" && pwd)/$(basename "$OUT_JSON")"
cd "$EXLLAMA_DIR"
SC_ARGS=(
    -m "$MODEL_DIR"
    -r "$SC_ROWS"
    -l "$SC_LENGTH"
    -d "$DEVICE"
    -dr "$SC_DRAWS"
    -rfn "$SC_RFN"
    -ms "$SC_MAX_SYS_GB"
    -o "$OUT_JSON"
)
if [[ "${SC_SHAPED:-0}" != "0" ]]; then
    SC_ARGS+=(-sh -hr "$SC_H_ROWS")
fi
"$PYTHON" sc_measure.py "${SC_ARGS[@]}"

"$PYTHON" - "$OUT_JSON" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
total = sum(r["levels"][0]["kld"] for r in data["results"])
print(f"-- sc_measure sum of per-tensor KLD (level 0): {total:.8f}")
PY
