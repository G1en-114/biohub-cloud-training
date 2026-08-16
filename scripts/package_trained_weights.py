#!/usr/bin/env python3
"""Package a trained edge_predictor_best.pth into a private Kaggle dataset.

Usage:
    python scripts/package_trained_weights.py \
        --weights weights/loo_val_44b6/split_0/edge_predictor_best.pth \
        --config weights/loo_val_44b6/split_0/config.json \
        --out /mnt/e/cell/kaggle_datasets/biohub-trained-weights

Then upload with:
    kaggle datasets create -p /mnt/e/cell/kaggle_datasets/biohub-trained-weights
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default="Biohub Trained Weights")
    parser.add_argument("--slug", default="biohub-trained-weights")
    args = parser.parse_args()

    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.weights, out / "edge_predictor_best.pth")
    if args.config and args.config.exists():
        shutil.copy(args.config, out / "config.json")

    metadata = {
        "id": f"g1en114/{args.slug}",
        "title": args.title,
        "licenses": [{"name": "other"}],
        "subtitle": "Trained edge predictor for Biohub Cell Tracking",
    }
    (out / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Packaged weights to {out}")
    print(f"Upload with: kaggle datasets create -p {out}")


if __name__ == "__main__":
    main()
