"""Create deterministic train/validation/test splits for VOC 2012.

Why this module exists:
    The proposal fixes the subset size at 200/50/50. Persisting split files
    makes all model comparisons use the exact same images.

Advantages:
    The split is small enough for classroom demonstration but still includes
    diverse semantic categories.

Disadvantages:
    A 300-image subset is not a benchmark-scale evaluation, so report results
    as controlled experimental findings rather than state-of-the-art claims.
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

from project.config import CONFIG
from project.utils import ensure_dir, set_seed, setup_logging


def _voc_root() -> Path:
    return CONFIG.raw_dir / "VOCdevkit" / "VOC2012"


def _read_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def _write_ids(path: Path, ids: list[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        file.write("\n".join(ids) + "\n")


def create_splits(
    seed: int = CONFIG.seed,
    train_count: int = CONFIG.train_count,
    val_count: int = CONFIG.val_count,
    test_count: int = CONFIG.test_count,
) -> dict[str, list[str]]:
    """Create fixed split text files under data/processed/splits."""

    setup_logging()
    set_seed(seed)
    split_file = _voc_root() / "ImageSets" / "Segmentation" / "trainval.txt"
    if not split_file.exists():
        raise FileNotFoundError(
            f"VOC split file not found at {split_file}. Run project.data.download_voc first."
        )

    ids = _read_ids(split_file)
    random.shuffle(ids)
    required = train_count + val_count + test_count
    if len(ids) < required:
        raise ValueError(f"Need {required} VOC ids, but found only {len(ids)}.")

    selected = ids[:required]
    splits = {
        "train": selected[:train_count],
        "val": selected[train_count : train_count + val_count],
        "test": selected[train_count + val_count : required],
    }

    split_dir = CONFIG.processed_dir / "splits"
    for name, split_ids in splits.items():
        _write_ids(split_dir / f"{name}.txt", split_ids)
        logging.info("Wrote %s split with %d images.", name, len(split_ids))

    return splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    parser.add_argument("--train-count", type=int, default=CONFIG.train_count)
    parser.add_argument("--val-count", type=int, default=CONFIG.val_count)
    parser.add_argument("--test-count", type=int, default=CONFIG.test_count)
    args = parser.parse_args()
    create_splits(
        seed=args.seed,
        train_count=args.train_count,
        val_count=args.val_count,
        test_count=args.test_count,
    )

