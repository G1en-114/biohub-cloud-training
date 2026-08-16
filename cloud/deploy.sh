#!/usr/bin/env bash
# ONE-CLICK local deploy: build bundle -> scp -> extract -> bootstrap on server.
#
#   bash cloud/deploy.sh martis@<server-ip> smoke     # env + data + smoke
#   bash cloud/deploy.sh martis@<server-ip> finetune  # env + data + 2-fold finetune
#   bash cloud/deploy.sh martis@<server-ip> full      # env + data + 50-epoch full
#
set -euo pipefail

SERVER="${1:?usage: deploy.sh user@host [smoke|finetune|full]}"
MODE="${2:-smoke}"
REMOTE_ROOT="${REMOTE_ROOT:-/mnt/e/cell}"
CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "$MODE" in
    smoke|finetune|full) ;;
    *) echo "mode must be smoke|finetune|full (got: $MODE)" >&2; exit 1 ;;
esac

echo "==> [1/3] Building bundle"
OUT="$("$CLOUD_DIR/make_bundle.sh" | tail -n1)"
[[ "$OUT" == bundle* || "$OUT" == /* ]] || { echo "cannot parse bundle path: $OUT" >&2; exit 1; }

echo "==> [2/3] Uploading to $SERVER:/tmp/"
scp "$OUT" "$SERVER:/tmp/"

echo "==> [3/3] Bootstrapping on server (mode=$MODE)"
ssh "$SERVER" "set -e; mkdir -p '$REMOTE_ROOT' && \
tar -xzf '/tmp/$(basename "$OUT")' -C '$REMOTE_ROOT' && \
rm -f '/tmp/$(basename "$OUT")' && \
exec bash '$REMOTE_ROOT/cloud/bootstrap.sh' '$MODE'"

echo "Deploy done."
