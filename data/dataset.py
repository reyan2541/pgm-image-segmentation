"""PyTorch data loading pipeline for processed VOC segmentation data.

Why this module exists:
    U-Net and CRF-RNN need identical dataloaders to make their comparison fair.
    The classical MRF also reuses the path helpers when fitting handcrafted
    class prototypes.

Complexity:
    Loading one sample is O(HW). Batching is delegated to PyTorch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from project.config import CONFIG


def read_split(split: str) -> list[str]:
    """Read image ids for train, val, or test."""

    split_path = CONFIG.processed_dir / "splits" / f"{split}.txt"
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}. Run preprocessing first.")
    with split_path.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def image_mask_paths(split: str) -> list[tuple[Path, Path]]:
    """Return processed image and mask paths for a split."""

    pairs: list[tuple[Path, Path]] = []
    for image_id in read_split(split):
        pairs.append(
            (
                CONFIG.processed_dir / "images" / f"{image_id}.png",
                CONFIG.processed_dir / "masks" / f"{image_id}.png",
            )
        )
    return pairs


class VOCSegmentationDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Processed VOC segmentation dataset.

    Masks are returned as Long tensors with values 0-20 and ignore label 255.
    """

    def __init__(
        self,
        split: str,
        image_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.split = split
        self.pairs = image_mask_paths(split)
        self.image_transform = image_transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.pairs[index]
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        image_tensor = TF.to_tensor(image)
        if self.image_transform is not None:
            image_tensor = self.image_transform(image_tensor)

        mask_array = np.array(mask, dtype=np.int64)
        mask_tensor = torch.from_numpy(mask_array).long()
        return image_tensor, mask_tensor


def build_dataloader(split: str, batch_size: int | None = None, shuffle: bool | None = None) -> DataLoader:
    """Build a PyTorch dataloader for a split."""

    if batch_size is None:
        batch_size = CONFIG.batch_size
    if shuffle is None:
        shuffle = split == "train"

    dataset = VOCSegmentationDataset(split=split)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=CONFIG.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

