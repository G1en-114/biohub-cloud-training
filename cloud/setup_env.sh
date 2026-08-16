#!/usr/bin/env bash
# Create the training environment on the cloud GPU server.
#
#   bash cloud/setup_env.sh
#
# Requires: Ubuntu 22.04/24.04 with NVIDIA driver (nvidia-smi works).
# Installs: uv-managed CPython 3.12 venv, PyTorch (cu126 default), all deps.

set -euo pipefail

CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$CLOUD_DIR")"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv-cloud}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"

echo "==> [1/4] Checking GPU"
if ! nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. Install/enable the NVIDIA driver on this instance first." >&2
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1

echo "==> [2/4] Installing uv + Python 3.12"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv venv "$VENV_DIR" --python 3.12
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip setuptools wheel

echo "==> [3/4] Installing PyTorch ($TORCH_INDEX)"
pip install "torch>=2.9" --index-url "$TORCH_INDEX"

echo "==> [4/4] Installing remaining dependencies"
pip install -r "$CLOUD_DIR/requirements.txt"

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0))
assert torch.cuda.is_available(), "CUDA not available after install!"
PY

echo "OK. Environment ready at $VENV_DIR"
echo "Next: bash cloud/download_data.sh && SPLIT=0 bash cloud/train.sh smoke"
