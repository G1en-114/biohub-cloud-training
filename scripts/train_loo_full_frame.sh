#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

DATA_DIR="${BIOHUB_DATA_DIR:-$PROJECT_ROOT/data/train}"
VAL_EMBRYO="${BIOHUB_VAL_EMBRYO:-44b6}"
EPOCHS="${BIOHUB_EPOCHS:-50}"
BATCH_SIZE="${BIOHUB_BATCH_SIZE:-4}"
NUM_WORKERS="${BIOHUB_NUM_WORKERS:-2}"
LR="${BIOHUB_LEARNING_RATE:-1e-3}"
BASE_CHANNELS="${BIOHUB_BASE_CHANNELS:-24}"
POOL_FACTOR="${BIOHUB_POOL_FACTOR:-4}"
GAUSS_SIGMA="${BIOHUB_GAUSS_SIGMA:-1.0}"
FRAMES_PER_MOVIE="${BIOHUB_FRAMES_PER_MOVIE:-0}"
MOVIE_LIMIT="${BIOHUB_MOVIE_LIMIT:-}"
PYTHON_CMD="${BIOHUB_PYTHON:-uv run}"
RESUME="${BIOHUB_FULL_FRAME_RESUME:-0}"
OVERWRITE="${BIOHUB_FULL_FRAME_OVERWRITE:-0}"
SNAPSHOT_INTERVAL="${BIOHUB_SNAPSHOT_INTERVAL:-0}"

OUTPUT_DIR="${BIOHUB_FULL_FRAME_OUTPUT_DIR:-$PROJECT_ROOT/weights/full_frame_loo_val_${VAL_EMBRYO}}"

case "$VAL_EMBRYO" in
  44b6|6bba) ;;
  *)
    echo "BIOHUB_VAL_EMBRYO must be 44b6 or 6bba, got: $VAL_EMBRYO" >&2
    exit 1
    ;;
esac

if [[ "$RESUME" == "1" && "$OVERWRITE" == "1" ]]; then
  echo "Set only one of BIOHUB_FULL_FRAME_RESUME / BIOHUB_FULL_FRAME_OVERWRITE" >&2
  exit 1
fi

mkdir -p logs
LOG="logs/train_full_frame_loo_${VAL_EMBRYO}_$(date +%Y%m%d_%H%M%S).log"
echo "== Full-frame center detector LOO training ==" | tee "$LOG"
echo "val_embryo=$VAL_EMBRYO output=$OUTPUT_DIR" | tee -a "$LOG"
echo "epochs=$EPOCHS batch_size=$BATCH_SIZE lr=$LR base_channels=$BASE_CHANNELS" | tee -a "$LOG"
echo "log=$LOG" | tee -a "$LOG"

TRAIN_ARGS=(
  "$PROJECT_ROOT/artifacts/source_scripts/train_full_frame_center_detector.py"
  --data-dir "$DATA_DIR"
  --output-dir "$OUTPUT_DIR"
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --num-workers "$NUM_WORKERS"
  --learning-rate "$LR"
  --base-channels "$BASE_CHANNELS"
  --pool-factor "$POOL_FACTOR"
  --gauss-sigma "$GAUSS_SIGMA"
  --frames-per-movie "$FRAMES_PER_MOVIE"
  --val-embryo "$VAL_EMBRYO"
  --snapshot-interval "$SNAPSHOT_INTERVAL"
)
if [[ -n "$MOVIE_LIMIT" ]]; then
  TRAIN_ARGS+=(--movie-limit "$MOVIE_LIMIT")
fi
if [[ "$RESUME" == "1" ]]; then
  TRAIN_ARGS+=(--resume)
fi
if [[ "$OVERWRITE" == "1" ]]; then
  TRAIN_ARGS+=(--overwrite)
fi

$PYTHON_CMD "${TRAIN_ARGS[@]}" 2>&1 | tee -a "$LOG"

echo "Done. Log: $LOG" | tee -a "$LOG"
