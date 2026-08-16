#!/usr/bin/env bash
# ONE-CLICK server bootstrap: env -> data -> train.
# Called automatically by deploy.sh, or manually on the server:
#
#   bash cloud/bootstrap.sh smoke
#   bash cloud/bootstrap.sh finetune
#   bash cloud/bootstrap.sh full
#
set -euo pipefail

CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$CLOUD_DIR")"
source "$CLOUD_DIR/env.sh"

MODE="${1:-smoke}"
case "$MODE" in
    smoke|finetune|full) ;;
    *) echo "mode must be smoke|finetune|full (got: $MODE)" >&2; exit 1 ;;
esac

echo "=============================================================="
echo " BioHub cloud bootstrap | mode=$MODE | root=$REPO_ROOT"
echo "=============================================================="

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY-RUN: would run -> setup_env.sh -> download_data.sh -> train.sh $MODE"
    exit 0
fi

# 1) training environment
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "==> [1/3] Creating training environment"
    bash "$CLOUD_DIR/setup_env.sh"
else
    echo "==> [1/3] Environment already present: $VENV_DIR (skip)"
fi

# 2) competition data + pretrained weights
if [[ -d "$DATA_DIR" ]] && compgen -G "$DATA_DIR/*.zarr" >/dev/null 2>&1; then
    echo "==> [2/3] Data already present: $DATA_DIR (skip)"
else
    echo "==> [2/3] Downloading competition data (58G) + support pack"
    bash "$CLOUD_DIR/download_data.sh"
fi

# 3) training
echo "==> [3/3] Training (mode=$MODE)"
bash "$CLOUD_DIR/train.sh" "$MODE"

echo "=============================================================="
echo " Done. Best weights: $WEIGHTS_DIR/$METHOD/split_*/edge_predictor_best.pth"
echo " Next: upload weights to Kaggle Models, then run the submit notebook."
echo "=============================================================="
