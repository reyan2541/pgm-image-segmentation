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
    """Download VOC 2012 into data/raw."""

    setup_logging()
    ensure_dir(CONFIG.raw_dir)
    logging.info("Downloading PASCAL VOC 2012 to %s", CONFIG.raw_dir)
    VOCSegmentation(root=str(CONFIG.raw_dir), year="2012", image_set="trainval", download=True)
    logging.info("Download complete.")


if __name__ == "__main__":
    download_voc()

