#!/usr/bin/env bash
# Train the UNet + node-transformer on the cloud GPU server.
#
#   SPLIT=0 bash cloud/train.sh smoke      # quick sanity run
#   SPLIT=all bash cloud/train.sh finetune # 10 epochs x 2 folds from pilkwang weights
#   EPOCHS=50 SPLIT=all bash cloud/train.sh full
#
# Outputs: weights/$METHOD/split_<fold>/edge_predictor_best.pth (+ checkpoint_last.pt)

set -euo pipefail

CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$CLOUD_DIR")"
source "$CLOUD_DIR/env.sh"

MODE="${1:-finetune}"           # smoke | finetune | full
SPLIT="${SPLIT:-0}"             # 0 | 1 | all
case "$SPLIT" in
    0|1) SPLIT_LIST="$SPLIT" ;;
    all) SPLIT_LIST="0 1" ;;
    *) echo "SPLIT must be 0, 1 or all (got: $SPLIT)" >&2; exit 1 ;;
esac

case "$MODE" in
    smoke)    : "${EPOCHS:=1}"  ;;
    finetune) : "${EPOCHS:=50}" ;;
    full)     : "${EPOCHS:=50}" ;;
    *) echo "mode must be smoke|finetune|full (got: $MODE)" >&2; exit 1 ;;
esac

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "ERROR: training venv not found at $VENV_DIR — run bash cloud/setup_env.sh first" >&2
    exit 1
fi

mkdir -p "$WEIGHTS_DIR" "$LOGS_DIR"

# ---- LOO splits (train one embryo, validate the other) ---------------------
if [[ ! -f "$SPLITS_FILE" ]]; then
    echo "==> Building LOO splits at $SPLITS_FILE"
    "$VENV_DIR/bin/python" "$REPO_ROOT/scripts/make_loo_splits.py" \
        --data-dir "$DATA_DIR" --out "$SPLITS_FILE"
fi

for S in $SPLIT_LIST; do
    OUT_DIR="$WEIGHTS_DIR/$METHOD/split_$S"
    CKPT="$OUT_DIR/checkpoint_last.pt"
    LOG="$LOGS_DIR/${MODE}_split${S}_$(date +%Y%m%d_%H%M%S).log"

    ARGS=(
        --data-dir "$DATA_DIR"
        --splits "$SPLITS_FILE"
        --split "$S"
        --method "$METHOD"
        --epochs "$EPOCHS"
        --lr "$LR"
        --num-workers "$NUM_WORKERS"
        --amp
        --ema-decay "$EMA_DECAY"
        --seed "$SEED"
    )
    if [[ "${SINGLE_GPU:-1}" == "1" ]]; then
        ARGS+=(--single-gpu)
    fi

    if [[ "$MODE" == "smoke" ]]; then
        ARGS+=(--max-iters 2 --max-frames 8 --batch-size 2 --grad-accum 1)
        B_DISP=2; G_DISP=1
    else
        ARGS+=(--batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM")
        B_DISP=$BATCH_SIZE; G_DISP=$GRAD_ACCUM
    fi

    if [[ -f "$CKPT" ]]; then
        ARGS+=(--resume)
    elif [[ "$MODE" == "finetune" && -f "$INIT_WEIGHTS" ]]; then
        ARGS+=(--init-weights "$INIT_WEIGHTS")
    fi

    echo "==> [$MODE] split $S | epochs=$EPOCHS batch=$B_DISP accum=$G_DISP lr=$LR"
    echo "    out: $OUT_DIR  log: $LOG"
    echo "    cmd: $VENV_DIR/bin/python $REPO_ROOT/scripts/train_unet_transformer.py ${ARGS[*]}"
    mkdir -p "$OUT_DIR"
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        echo "    (dry-run, not executing)"
    else
        "$VENV_DIR/bin/python" "$REPO_ROOT/scripts/train_unet_transformer.py" "${ARGS[@]}" 2>&1 | tee "$LOG"
    fi
done

echo "Done. Best checkpoints: $WEIGHTS_DIR/$METHOD/split_*/edge_predictor_best.pth"
