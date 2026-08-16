#!/usr/bin/env bash
# Shared environment for cloud training. Source this from train.sh / setup_env.sh.

set -a
CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$CLOUD_DIR")"

DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data}"
DATA_DIR="${DATA_DIR:-$DATA_ROOT/train}"          # *.zarr + *.geff pairs
TEST_DIR="${TEST_DIR:-$DATA_ROOT/test}"
SPLITS_FILE="${SPLITS_FILE:-$DATA_DIR/loo_splits.json}"
PRETRAINED_DIR="${PRETRAINED_DIR:-$REPO_ROOT/pretrained}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$REPO_ROOT/weights}"
LOGS_DIR="${LOGS_DIR:-$REPO_ROOT/logs}"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv-cloud}"

# Training defaults (override via env before calling train.sh)
METHOD="${METHOD:-unet_transformer}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
LR="${LR:-1e-4}"
NUM_WORKERS="${NUM_WORKERS:-8}"
EMA_DECAY="${EMA_DECAY:-0.999}"
SEED="${SEED:-42}"

# Pretrained init weights: prefer the locally uploaded copy, else the
# support pack downloaded by download_data.sh.
if [[ -f "$REPO_ROOT/artifacts/weights/unet_transformer/split_0/edge_predictor_best.pth" ]]; then
    INIT_WEIGHTS="${INIT_WEIGHTS:-$REPO_ROOT/artifacts/weights/unet_transformer/split_0/edge_predictor_best.pth}"
else
    INIT_WEIGHTS="${INIT_WEIGHTS:-$PRETRAINED_DIR/weights/unet_transformer/split_0/edge_predictor_best.pth}"
fi
set +a

export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$VENV_DIR/bin:$PATH"
