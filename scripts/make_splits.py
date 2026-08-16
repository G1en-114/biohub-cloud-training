#!/usr/bin/env python3
"""Build deterministic 5-fold dataset splits for the BioHub competition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _default_data_dir() -> Path:
    """Default to <repo>/data/train regardless of where the repo is unpacked."""
    return Path(__file__).resolve().parent.parent / "data" / "train"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=_default_data_dir())
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    names = sorted(
        p.name[:-5]
        for p in args.data_dir.iterdir()
        if p.is_dir() and p.name.endswith(".zarr")
    )
    assert len(names) == 199, f"expected 199 videos, got {len(names)}"

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(names)).tolist()

    folds: list[dict[str, list[str]]] = []
    for fold in range(args.n_folds):
        test_idx = order[fold:: args.n_folds]
        test_set = {names[i] for i in test_idx}
        folds.append({
            "train": [n for n in names if n not in test_set],
            "test": sorted(test_set),
        })

    out = args.out or args.data_dir / "dataset_splits.json"
    out.write_text(json.dumps(folds, indent=2))
    for fold, data in enumerate(folds):
        print(f"fold {fold}: train={len(data['train'])} test={len(data['test'])}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
