#!/usr/bin/env bash
# Build the cloud training bundle (code + pretrained weights, no data).
# Run on the LOCAL machine:
#
#   bash cloud/make_bundle.sh          # -> dist/cloud_bundle_<ts>.tar.gz
#
set -euo pipefail

CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$CLOUD_DIR")"
DIST_DIR="${DIST_DIR:-$REPO_ROOT/dist}"

mkdir -p "$DIST_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
OUT="$DIST_DIR/cloud_bundle_$TS.tar.gz"

tar -czf "$OUT" -C "$REPO_ROOT" \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    cloud \
    scripts \
    src \
    artifacts/weights \
    artifacts/requirements-unet-ilp.txt

echo "bundle ready: $OUT"
echo "size: $(du -h "$OUT" | cut -f1)"
