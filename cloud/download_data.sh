#!/usr/bin/env bash
# Download + extract competition data and (optionally) pilkwang's pretrained
# support pack on the cloud server. Uses kagglehub (resumable) internally.
#
#   bash cloud/download_data.sh
#
# Credentials: either ~/.kaggle/access_token (KGAT_...), ~/.kaggle/kaggle.json,
# or the KAGGLE_API_TOKEN environment variable.

set -euo pipefail

CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$CLOUD_DIR")"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data}"
PRETRAINED_DIR="${PRETRAINED_DIR:-$REPO_ROOT/pretrained}"

mkdir -p "$DATA_ROOT" "$PRETRAINED_DIR" "$HOME/.kaggle"

# ---- credentials -----------------------------------------------------------
if [[ -z "${KAGGLE_API_TOKEN:-}" && -f "$HOME/.kaggle/access_token" ]]; then
    export KAGGLE_API_TOKEN="$(cat "$HOME/.kaggle/access_token")"
fi
if [[ -z "${KAGGLE_API_TOKEN:-}" && ! -f "$HOME/.kaggle/kaggle.json" ]]; then
    echo "ERROR: Kaggle credentials missing." >&2
    echo "  scp ~/.kaggle/access_token martis@<server>:~/.kaggle/access_token" >&2
    echo "  or: export KAGGLE_API_TOKEN=KGAT_..." >&2
    exit 1
fi

# ---- a small venv for kagglehub (reuse the training venv if it exists) -----
DATA_VENV="${VENV_DIR:-$REPO_ROOT/.venv-cloud}"
if [[ ! -x "$DATA_VENV/bin/python" ]]; then
    DATA_VENV="$REPO_ROOT/.venv-data"
    if [[ ! -x "$DATA_VENV/bin/python" ]]; then
        command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
        uv venv "$DATA_VENV" --python 3.12
    fi
fi
"$DATA_VENV/bin/python" -c "import kagglehub" 2>/dev/null || \
    "$DATA_VENV/bin/pip" install -q kagglehub

# ---- 1. competition data ---------------------------------------------------
echo "==> Downloading competition data (58G, resumable)..."
"$DATA_VENV/bin/python" - "$DATA_ROOT" <<'PY'
import pathlib
import shutil
import subprocess
import sys
import zipfile
import tarfile

out = pathlib.Path(sys.argv[1])
if (out / "train").exists() and any((out / "train").glob("*.zarr")):
    print("train/ already present — skipping competition download")
    sys.exit(0)

import kagglehub

arch = kagglehub.competition_download("biohub-cell-tracking-during-development")
print("archive:", arch)

if zipfile.is_zipfile(arch):
    if shutil.which("unzip") and subprocess.run(
        ["unzip", "-o", "-q", arch, "-d", str(out)], capture_output=True
    ).returncode == 0:
        pass
    else:
        with zipfile.ZipFile(arch) as z:
            z.extractall(out)
elif tarfile.is_tarfile(arch):
    with tarfile.open(arch) as t:
        t.extractall(out)
else:
    sys.exit(f"unknown archive format: {arch}")
print("competition data extracted to", out)
PY

# ---- 2. pretrained support pack (small, ~33M) -------------------------------
echo "==> Downloading pilkwang support pack weights..."
"$DATA_VENV/bin/python" - "$PRETRAINED_DIR" <<'PY'
import pathlib
import shutil
import sys

out = pathlib.Path(sys.argv[1])
if (out / "weights" / "unet_transformer" / "split_0" / "edge_predictor_best.pth").exists():
    print("support pack already present — skipping")
    sys.exit(0)

import kagglehub

src = pathlib.Path(kagglehub.dataset_download("pilkwang/biohub-tracking-support-pack-50ep-v1"))
shutil.copytree(src / "weights", out / "weights", dirs_exist_ok=True)
print("support pack copied to", out / "weights")
PY

echo "OK. data: $DATA_ROOT, pretrained: $PRETRAINED_DIR"
