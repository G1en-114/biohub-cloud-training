#!/usr/bin/env bash
# Run on YOUR LOCAL machine to push code (and optionally data) to the cloud server.
#
#   cloud/upload_data.sh martis@<server-ip>            # code only
#   cloud/upload_data.sh martis@<server-ip> --data     # code + full data/ (huge)

set -euo pipefail

SERVER="${1:?usage: upload_data.sh user@host [--data]}"
INCLUDE_DATA="${2:-}"
REMOTE_ROOT="${REMOTE_ROOT:-/mnt/e/cell}"
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> Uploading code to $SERVER:$REMOTE_ROOT"
rsync -avP -R \
    "$LOCAL_ROOT/./cloud" \
    "$LOCAL_ROOT/./scripts" \
    "$LOCAL_ROOT/./src" \
    "$LOCAL_ROOT/./artifacts/weights" \
    "$LOCAL_ROOT/./artifacts/requirements-unet-ilp.txt" \
    "$LOCAL_ROOT/./pyproject.toml" \
    "$SERVER:$REMOTE_ROOT/"

if [[ "$INCLUDE_DATA" == "--data" ]]; then
    echo "==> Uploading data/ (large) — consider server-side download instead"
    rsync -avP --partial \
        "$LOCAL_ROOT/data/" "$SERVER:$REMOTE_ROOT/data/"
fi

echo "OK. Next on server: bash cloud/setup_env.sh && bash cloud/download_data.sh"
