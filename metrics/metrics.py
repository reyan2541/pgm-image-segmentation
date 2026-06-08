"""Segmentation metrics used for all compared methods.

Why this module exists:
    The project compares probabilistic graphical models and neural networks,
    so metrics must be method-agnostic and computed consistently.

Mathematical intuition:
    For class k, IoU_k = TP_k / (TP_k + FP_k + FN_k). Mean IoU averages IoU
    over valid semantic classes. Pixel accuracy measures global correctness,
    while precision/recall/F1 reveal class-wise false positives and negatives.

Computational complexity:
    Building a confusion matrix is O(HW) per image. Metric computation over C
    classes is O(C).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch

from project.config import CONFIG


EPS = 1e-8


@dataclass
class SegmentationScores:
    pixel_accuracy: float
    mean_iou: float
    mean_precision: float
    mean_recall: float
    mean_f1: float
    per_class_iou: list[float]

    def as_dict(self) -> Dict[str, float | list[float]]:
        return {
            "pixel_accuracy": self.pixel_accuracy,
            "mean_iou": self.mean_iou,
            "mean_precision": self.mean_precision,
            "mean_recall": self.mean_recall,
            "mean_f1": self.mean_f1,
            "per_class_iou": self.per_class_iou,
        }


def _to_numpy(array: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return array


def confusion_matrix(
    prediction: np.ndarray | torch.Tensor,
    target: np.ndarray | torch.Tensor,
    num_classes: int = CONFIG.num_classes,
    ignore_index: int = CONFIG.ignore_index,
) -> np.ndarray:
    """Compute a C x C confusion matrix.

    Rows are ground-truth classes and columns are predicted classes.
    """

    pred = _to_numpy(prediction).astype(np.int64).reshape(-1)
    true = _to_numpy(target).astype(np.int64).reshape(-1)

    valid = (true != ignore_index) & (true >= 0) & (true < num_classes)
    pred = pred[valid]
    true = true[valid]
    pred = np.clip(pred, 0, num_classes - 1)

    encoded = num_classes * true + pred
    return np.bincount(encoded, minlength=num_classes**2).reshape(num_classes, num_classes)


def scores_from_confusion(confusion: np.ndarray) -> SegmentationScores:
    """Convert a confusion matrix into standard segmentation scores."""

    tp = np.diag(confusion).astype(np.float64)
    fp = confusion.sum(axis=0) - tp
    fn = confusion.sum(axis=1) - tp
    support = confusion.sum(axis=1)

    iou = tp / (tp + fp + fn + EPS)
    precision = tp / (tp + fp + EPS)
    recall = tp / (tp + fn + EPS)
    f1 = 2.0 * precision * recall / (precision + recall + EPS)

    valid_classes = support > 0
    pixel_accuracy = tp.sum() / (confusion.sum() + EPS)
    mean_iou = float(np.mean(iou[valid_classes])) if np.any(valid_classes) else 0.0
    mean_precision = float(np.mean(precision[valid_classes])) if np.any(valid_classes) else 0.0
    mean_recall = float(np.mean(recall[valid_classes])) if np.any(valid_classes) else 0.0
    mean_f1 = float(np.mean(f1[valid_classes])) if np.any(valid_classes) else 0.0

    return SegmentationScores(
        pixel_accuracy=float(pixel_accuracy),
        mean_iou=mean_iou,
        mean_precision=mean_precision,
        mean_recall=mean_recall,
        mean_f1=mean_f1,
        per_class_iou=iou.tolist(),
    )


def evaluate_batch(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = CONFIG.num_classes,
    ignore_index: int = CONFIG.ignore_index,
) -> np.ndarray:
    """Accumulate confusion matrix for a prediction batch."""

    if predictions.ndim == 4:
        predictions = torch.argmax(predictions, dim=1)

    total = np.zeros((num_classes, num_classes), dtype=np.int64)
    for pred, target in zip(predictions, targets):
        total += confusion_matrix(pred, target, num_classes=num_classes, ignore_index=ignore_index)
    return total


def confidence_interval(values: list[float], confidence: float = 0.95) -> tuple[float, float]:
    """Normal-approximation confidence interval for a list of scalar scores."""

    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) == 1:
        return mean, mean
    sem = arr.std(ddof=1) / np.sqrt(len(arr))
    z = 1.96 if confidence == 0.95 else 1.96
    return float(mean - z * sem), float(mean + z * sem)

