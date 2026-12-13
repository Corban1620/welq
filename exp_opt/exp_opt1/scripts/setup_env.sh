#!/usr/bin/env bash
# Clone and install the pinned exllamav3 checkout. Source configs/baseline.env first.
set -euo pipefail

: "${EXLLAMA_DIR:?source configs/baseline.env}"
: "${EXLLAMA_COMMIT:?source configs/baseline.env}"
: "${VENV_DIR:?source configs/baseline.env}"
: "${PYTHON:?source configs/baseline.env}"

if [[ ! -d "$EXLLAMA_DIR/.git" ]]; then
    echo "-- Cloning $EXLLAMA_REPO_URL -> $EXLLAMA_DIR"
    mkdir -p "$(dirname "$EXLLAMA_DIR")"
    git clone "$EXLLAMA_REPO_URL" "$EXLLAMA_DIR"
fi

git -C "$EXLLAMA_DIR" checkout -q "$EXLLAMA_COMMIT"
actual="$(git -C "$EXLLAMA_DIR" rev-parse HEAD)"
if [[ "$actual" != "$EXLLAMA_COMMIT" ]]; then
    echo "FATAL: pinned commit mismatch: expected $EXLLAMA_COMMIT, got $actual" >&2
    exit 1
fi
echo "-- exllamav3 at $actual"

if [[ ! -x "$PYTHON" ]]; then
    echo "-- Creating venv at $VENV_DIR"
    python3 -m venv "$VENV_DIR"
fi

if ! "$PYTHON" -c 'import torch; import torch.cuda; assert getattr(torch.version, "hip", None)' >/dev/null 2>&1; then
    : "${TORCH_INDEX_URL:?source configs/baseline.env}"
    : "${GPU_TARGET:?source configs/baseline.env}"
    echo "-- Installing ROCm $ROCM_VERSION / torch $TORCH_VERSION for $GPU_TARGET from $TORCH_INDEX_URL"
    "$PYTHON" -m pip install --index-url "$TORCH_INDEX_URL" \
        "torch[device-$GPU_TARGET]==$TORCH_VERSION" \
        "torchvision[device-$GPU_TARGET]==$TORCHVISION_VERSION" \
        "torchaudio==$TORCHAUDIO_VERSION" \
        "rocm[devel,device-$GPU_TARGET]==$ROCM_VERSION"
fi

"$PYTHON" -c 'import torch; print(f"-- torch {torch.__version__}, HIP {getattr(torch.version, "hip", None)}")'

"$PYTHON" -m pip install datasets accelerate
MAX_JOBS="$MAX_JOBS" "$PYTHON" -m pip install -e "$EXLLAMA_DIR"
echo "-- Done. Next: $PYTHON scripts/verify_env.py --out results/env.json"
