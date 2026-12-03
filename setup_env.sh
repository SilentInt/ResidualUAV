#!/usr/bin/env bash
# Create .venv and install GPU dependencies via pip.
# PyTorch wheels bundle the CUDA runtime; only an NVIDIA driver is required.
# Usage: ./setup_env.sh    (set PYTHON=python3.12 to choose an interpreter)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3.12}
command -v "$PYTHON" >/dev/null 2>&1 || PYTHON=python3

[ -d .venv ] || "$PYTHON" -m venv .venv
source .venv/bin/activate
python -m pip install -U pip

# Select the highest CUDA wheel supported by the host driver; use CPU without a GPU.
TORCH_INDEX=https://download.pytorch.org/whl/cpu
if command -v nvidia-smi >/dev/null 2>&1; then
  CUDA_MAJOR=$(nvidia-smi 2>/dev/null | grep -oP 'CUDA(?: UMD)? Version:\s*\K[0-9]+' | head -1 || true)
  if [ "${CUDA_MAJOR:-0}" -ge 13 ]; then
    TORCH_INDEX=https://download.pytorch.org/whl/cu130
  elif [ "${CUDA_MAJOR:-0}" -ge 12 ]; then
    TORCH_INDEX=https://download.pytorch.org/whl/cu126
  fi
fi

echo "==> PyTorch wheel source: $TORCH_INDEX"
pip install --index-url "$TORCH_INDEX" "torch>=2.11.0,<2.12"
pip install -r requirements.txt

python - <<'PY'
import torch
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU will be used)"
print(f"torch {torch.__version__} | CUDA available: {torch.cuda.is_available()} | {gpu}")
PY
