"""Resize VOC images and masks into a compact processed dataset.

Mathematical intuition:
    Semantic segmentation is a per-pixel classification problem. The image is
    resized with continuous interpolation, while the mask is resized with
    nearest-neighbor interpolation so labels remain in {0, ..., 20, 255}.

Computational complexity:
    O(NHW), where N is the number of selected images and H=W=256.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from project.config import CONFIG
from project.data.split_dataset import create_splits
from project.utils import ensure_dir, setup_logging


def _voc_root() -> Path:
    return CONFIG.raw_dir / "VOCdevkit" / "VOC2012"


def _save_resized(image_id: str, image_dir: Path, mask_dir: Path) -> None:
    voc = _voc_root()
    image_path = voc / "JPEGImages" / f"{image_id}.jpg"
    mask_path = voc / "SegmentationClass" / f"{image_id}.png"

    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path)

    image = image.resize((CONFIG.image_size, CONFIG.image_size), Image.Resampling.BILINEAR)
    mask = mask.resize((CONFIG.image_size, CONFIG.image_size), Image.Resampling.NEAREST)

    image.save(image_dir / f"{image_id}.png")
    mask.save(mask_dir / f"{image_id}.png")


def preprocess_voc(
    train_count: int = CONFIG.train_count,
    val_count: int = CONFIG.val_count,
    test_count: int = CONFIG.test_count,
) -> None:
    """Create resized PNG images and masks for all selected split ids."""

    setup_logging()
    splits = create_splits(train_count=train_count, val_count=val_count, test_count=test_count)
    image_dir = ensure_dir(CONFIG.processed_dir / "images")
    mask_dir = ensure_dir(CONFIG.processed_dir / "masks")

    all_ids = sorted({image_id for split_ids in splits.values() for image_id in split_ids})
    logging.info("Preprocessing %d selected VOC images.", len(all_ids))
    for image_id in tqdm(all_ids, desc="Preprocessing VOC"):
        _save_resized(image_id, image_dir, mask_dir)
    logging.info("Processed dataset written to %s", CONFIG.processed_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-count", type=int, default=CONFIG.train_count)
    parser.add_argument("--val-count", type=int, default=CONFIG.val_count)
    parser.add_argument("--test-count", type=int, default=CONFIG.test_count)
    args = parser.parse_args()
    preprocess_voc(
        train_count=args.train_count,
        val_count=args.val_count,
        test_count=args.test_count,
    )

