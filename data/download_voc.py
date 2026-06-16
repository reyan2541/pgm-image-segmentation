"""Download PASCAL VOC 2012 segmentation data.

Why this module exists:
    A reproducible research project should not rely on manually downloaded
    data. This script uses torchvision's official VOCSegmentation wrapper.

Computational complexity:
    Download cost is dominated by network and disk I/O. It is performed once.
"""

from __future__ import annotations

import logging

from torchvision.datasets import VOCSegmentation

from project.config import CONFIG
from project.utils import ensure_dir, setup_logging


def download_voc() -> None:
    """Download VOC 2012 into data/raw.

    If the dataset has already been extracted (for example via a faster mirror),
    skip the torchvision download entirely. The official VOC host is frequently
    slow or unreachable, so re-hitting it on every run is avoided.
    """

    setup_logging()
    ensure_dir(CONFIG.raw_dir)
    voc_root = CONFIG.raw_dir / "VOCdevkit" / "VOC2012"
    if (voc_root / "JPEGImages").is_dir() and (voc_root / "SegmentationClass").is_dir():
        logging.info("VOC 2012 already present at %s, skipping download.", voc_root)
        return
    logging.info("Downloading PASCAL VOC 2012 to %s", CONFIG.raw_dir)
    VOCSegmentation(root=str(CONFIG.raw_dir), year="2012", image_set="trainval", download=True)
    logging.info("Download complete.")


if __name__ == "__main__":
    download_voc()

