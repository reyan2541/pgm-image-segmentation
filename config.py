"""Shared configuration for reproducible segmentation experiments.

Why this module exists:
    All methods must use the same dataset subset, image size, number of
    classes, and random seed. Keeping these choices centralized prevents
    accidental unfair comparisons between MRF, CRF-RNN, and U-Net.

Mathematical intuition:
    Reproducibility is part of the experimental design. If D_train, D_val,
    and D_test change between runs, estimates of expected risk and mIoU are
    not comparable.

Computational complexity:
    Configuration lookup is O(1). The values here control the complexity of
    downstream training and inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


VOC_CLASSES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


@dataclass(frozen=True)
class ExperimentConfig:
    """Default settings used across all experiments."""

    root: Path = Path(__file__).resolve().parent
    image_size: int = 256
    num_classes: int = 21
    ignore_index: int = 255
    seed: int = 42
    train_count: int = 200
    val_count: int = 50
    test_count: int = 50
    batch_size: int = 4
    num_workers: int = 2
    epochs: int = 10
    learning_rate: float = 1e-3

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def checkpoints_dir(self) -> Path:
        return self.results_dir / "checkpoints"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    @property
    def predictions_dir(self) -> Path:
        return self.results_dir / "predictions"


CONFIG = ExperimentConfig()

