#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

DATA_DIR="${BIOHUB_DATA_DIR:-$PROJECT_ROOT/data/train}"
SPLITS="${BIOHUB_LOO_SPLITS:-$DATA_DIR/loo_splits.json}"
VAL_EMBRYO="${BIOHUB_VAL_EMBRYO:-44b6}"
EPOCHS="${BIOHUB_EPOCHS:-50}"
BATCH_SIZE="${BIOHUB_BATCH_SIZE:-1}"
GRAD_ACCUM="${BIOHUB_GRAD_ACCUM:-8}"
NUM_WORKERS="${BIOHUB_NUM_WORKERS:-2}"
LR="${BIOHUB_LR:-1e-4}"
MAX_ITERS="${BIOHUB_MAX_ITERS:-}"
UNET_WEIGHTS="${BIOHUB_UNET_WEIGHTS:-}"
PYTHON_CMD="${BIOHUB_PYTHON:-uv run}"
AMP="${BIOHUB_AMP:-0}"
EMA_DECAY="${BIOHUB_EMA_DECAY:-0.999}"
RESUME="${BIOHUB_RESUME:-0}"
SEED="${BIOHUB_SEED:-}"
MAX_FRAMES="${BIOHUB_MAX_FRAMES:-}"

case "$VAL_EMBRYO" in
  44b6) FOLD=0 ;;
  6bba) FOLD=1 ;;
  *)
    echo "BIOHUB_VAL_EMBRYO must be 44b6 or 6bba, got: $VAL_EMBRYO" >&2
    exit 1
    ;;
esac

METHOD="loo_unet_transformer_val_${VAL_EMBRYO}"

if [[ ! -f "$SPLITS" ]]; then
  echo "Splits file not found: $SPLITS"
  echo "Generating leave-one-embryo-out splits..."
  $PYTHON_CMD scripts/make_loo_splits.py --data-dir "$DATA_DIR"
fi

mkdir -p logs
LOG="logs/train_${METHOD}_$(date +%Y%m%d_%H%M%S).log"
echo "== UNet+Transformer LOO training ==" | tee "$LOG"
echo "val_embryo=$VAL_EMBRYO fold=$FOLD method=$METHOD" | tee -a "$LOG"
echo "epochs=$EPOCHS batch_size=$BATCH_SIZE grad_accum=$GRAD_ACCUM lr=$LR" | tee -a "$LOG"
echo "data_dir=$DATA_DIR splits=$SPLITS" | tee -a "$LOG"
echo "log=$LOG" | tee -a "$LOG"

TRAIN_ARGS=(
  scripts/train_unet_transformer.py
  --data-dir "$DATA_DIR"
  --splits "$SPLITS"
  --split "$FOLD"
  --method "$METHOD"
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --grad-accum "$GRAD_ACCUM"
  --num-workers "$NUM_WORKERS"
  --single-gpu
  --lr "$LR"
)
if [[ -n "$MAX_ITERS" ]]; then
  TRAIN_ARGS+=(--max-iters "$MAX_ITERS")
fi
if [[ -n "$UNET_WEIGHTS" ]]; then
  TRAIN_ARGS+=(--unet-weights "$UNET_WEIGHTS")
fi
if [[ "$AMP" == "1" ]]; then
  TRAIN_ARGS+=(--amp)
fi
if [[ "$RESUME" == "1" ]]; then
  TRAIN_ARGS+=(--resume)
fi
if [[ -n "$SEED" ]]; then
  TRAIN_ARGS+=(--seed "$SEED")
fi
if [[ -n "$MAX_FRAMES" ]]; then
  TRAIN_ARGS+=(--max-frames "$MAX_FRAMES")
fi
TRAIN_ARGS+=(--ema-decay "$EMA_DECAY")

$PYTHON_CMD "${TRAIN_ARGS[@]}" 2>&1 | tee -a "$LOG"

echo "Done. Log: $LOG" | tee -a "$LOG"
