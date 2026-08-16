#!/usr/bin/env python3
"""Build leave-one-embryo-out splits for the BioHub competition.

The 199 training videos are all crops from two actual embryos (``44b6`` and
``6bba``). Sample-level k-fold splits are therefore not a real generalization
test. This script produces the two honest splits:

    fold 0: train=6bba, test=44b6
    fold 1: train=44b6, test=6bba

The output format matches ``train_unet_transformer.py`` (list of dicts with
``train`` / ``test`` name lists), so it can be passed via ``--splits``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _default_data_dir() -> Path:
    """Default to <repo>/data/train regardless of where the repo is unpacked."""
    return Path(__file__).resolve().parent.parent / "data" / "train"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_default_data_dir(),
        help="Directory containing paired *.zarr / *.geff samples.",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    names = sorted(
        p.name[:-5]
        for p in data_dir.iterdir()
        if p.is_dir() and p.name.endswith(".zarr")
        and (data_dir / f"{p.name[:-5]}.geff").exists()
    )
    if not names:
        raise SystemExit(f"No paired .zarr/.geff samples found in {data_dir}")

    by_embryo: dict[str, list[str]] = defaultdict(list)
    for name in names:
        embryo = name.split("_", 1)[0]
        by_embryo[embryo].append(name)

    embryos = sorted(by_embryo)
    if len(embryos) != 2:
        raise SystemExit(
            f"Expected exactly 2 embryos, found {len(embryos)}: {embryos} "
            "(this script is specifically for the BioHub 44b6/6bba split)"
        )

    val_a, val_b = embryos
    folds = [
        {
            "split": 0,
            "name": f"loo_val_{val_a}",
            "train": by_embryo[val_b],
            "test": by_embryo[val_a],
        },
        {
            "split": 1,
            "name": f"loo_val_{val_b}",
            "train": by_embryo[val_a],
            "test": by_embryo[val_b],
        },
    ]

    out = args.out or data_dir / "loo_splits.json"
    out.write_text(json.dumps(folds, indent=2) + "\n")

    for fold in folds:
        print(
            f"fold {fold['split']} ({fold['name']}): "
            f"train={len(fold['train'])} test={len(fold['test'])}"
        )
    print(f"written to {out}")


if __name__ == "__main__":
    main()
