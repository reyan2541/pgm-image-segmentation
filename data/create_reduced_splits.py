"""Create reduced training splits for data-efficiency experiments.

Why this module exists:
    The proposal asks which method is most data-efficient. Keeping validation
    and test fixed while varying only the number of training images gives a
    controlled way to answer that question.
"""

from __future__ import annotations

import argparse
import random

from project.config import CONFIG
from project.data.dataset import read_split
from project.utils import ensure_dir, set_seed


def create_reduced_train_splits(sizes: list[int] | None = None, seed: int = CONFIG.seed) -> None:
    """Write train_N.txt files sampled from the main train split."""

    if sizes is None:
        sizes = [25, 50, 100, 200]

    set_seed(seed)
    train_ids = read_split("train")
    random.shuffle(train_ids)
    split_dir = ensure_dir(CONFIG.processed_dir / "splits")

    for size in sizes:
        if size > len(train_ids):
            raise ValueError(f"Requested train_{size}, but train split has only {len(train_ids)} images.")
        with (split_dir / f"train_{size}.txt").open("w", encoding="utf-8") as file:
            file.write("\n".join(train_ids[:size]) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200])
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    args = parser.parse_args()
    create_reduced_train_splits(sizes=args.sizes, seed=args.seed)


if __name__ == "__main__":
    main()

