"""Plotting utilities for research presentation figures.

Why this module exists:
    Experiments should save consistent, publication-quality visual evidence:
    curves, metric comparisons, confusion matrices, and side-by-side examples.

Complexity:
    Plotting is O(N) in the number of points or pixels being visualized.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from project.config import CONFIG, VOC_CLASSES
from project.utils import ensure_dir


def _save(path: Path) -> None:
    ensure_dir(path.parent)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_training_curves(history: dict[str, list[float]], title: str, output_path: Path) -> None:
    """Plot loss and validation metrics from a training history."""

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.get("train_loss", []), label="train loss")
    plt.plot(history.get("val_loss", []), label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{title}: Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.get("val_miou", []), label="val mIoU")
    plt.plot(history.get("val_pixel_accuracy", []), label="val pixel accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title(f"{title}: Validation")
    plt.legend()
    _save(output_path)


def plot_metric_bar(df: pd.DataFrame, metric: str, output_path: Path) -> None:
    """Plot method-level metric comparison."""

    plt.figure(figsize=(7, 4))
    sns.barplot(data=df, x="method", y=metric)
    plt.xlabel("Method")
    plt.ylabel(metric.replace("_", " ").title())
    plt.title(metric.replace("_", " ").title())
    _save(output_path)


def plot_confusion(confusion: np.ndarray, output_path: Path) -> None:
    """Plot a VOC confusion matrix."""

    plt.figure(figsize=(11, 9))
    sns.heatmap(
        confusion,
        cmap="viridis",
        xticklabels=VOC_CLASSES,
        yticklabels=VOC_CLASSES,
        cbar=True,
    )
    plt.xlabel("Prediction")
    plt.ylabel("Ground Truth")
    plt.title("Confusion Matrix")
    _save(output_path)


def voc_colormap(num_classes: int = 256) -> np.ndarray:
    """Return the standard PASCAL VOC color palette as an (N, 3) uint8 array.

    This is the canonical bit-shift palette used by the VOC devkit, so the
    colors match what graders expect (background black, aeroplane maroon,
    bicycle green, etc.). Index 255 (ignore) maps to white.
    """

    def bitget(value: int, idx: int) -> int:
        return (value >> idx) & 1

    colors = np.zeros((num_classes, 3), dtype=np.uint8)
    for i in range(num_classes):
        r = g = b = 0
        c = i
        for j in range(8):
            r |= bitget(c, 0) << (7 - j)
            g |= bitget(c, 1) << (7 - j)
            b |= bitget(c, 2) << (7 - j)
            c >>= 3
        colors[i] = (r, g, b)
    return colors


# Precomputed full 256-entry palette; index 255 (ignore) shown as white.
VOC_PALETTE = voc_colormap(256)
VOC_PALETTE[255] = np.array([255, 255, 255], dtype=np.uint8)


def make_label_overlay(mask: np.ndarray) -> np.ndarray:
    """Convert a label mask into the standard PASCAL VOC RGB color map."""

    safe = np.asarray(mask).astype(np.int64)
    safe[(safe < 0) | (safe > 255)] = 0
    return VOC_PALETTE[safe]


def legend_entries(class_ids: list[int]) -> list[tuple[str, str]]:
    """Return (class_name, hex_color) pairs for the given VOC class ids.

    Useful for rendering a compact legend of only the classes present in an
    image. Index 255 is treated as the ignore label.
    """

    entries: list[tuple[str, str]] = []
    for cid in class_ids:
        if cid == CONFIG.ignore_index:
            name = "ignore"
        elif 0 <= cid < len(VOC_CLASSES):
            name = VOC_CLASSES[cid]
        else:
            continue
        r, g, b = VOC_PALETTE[cid]
        entries.append((name, f"#{r:02x}{g:02x}{b:02x}"))
    return entries


def plot_segmentation_example(
    image_path: Path,
    mask_path: Path,
    predictions: dict[str, Path],
    output_path: Path,
) -> None:
    """Create Original | Ground Truth | Method predictions panel."""

    panels: list[tuple[str, np.ndarray]] = [
        ("Original", np.array(Image.open(image_path).convert("RGB"))),
        ("Ground Truth", make_label_overlay(np.array(Image.open(mask_path), dtype=np.int64))),
    ]
    for method, pred_path in predictions.items():
        if pred_path.exists():
            panels.append((method, make_label_overlay(np.array(Image.open(pred_path), dtype=np.int64))))

    plt.figure(figsize=(4 * len(panels), 4))
    for idx, (title, panel) in enumerate(panels, start=1):
        plt.subplot(1, len(panels), idx)
        plt.imshow(panel)
        plt.title(title)
        plt.axis("off")
    _save(output_path)


def plot_grid_graph(height: int, width: int, neighborhood: int, output_path: Path) -> None:
    """Visualize a small MRF grid neighborhood structure."""

    graph = nx.Graph()
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if neighborhood == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    for row in range(height):
        for col in range(width):
            graph.add_node((row, col))
            for dr, dc in offsets:
                nr, nc = row + dr, col + dc
                if 0 <= nr < height and 0 <= nc < width:
                    graph.add_edge((row, col), (nr, nc))

    positions = {(row, col): (col, -row) for row, col in graph.nodes}
    plt.figure(figsize=(6, 6))
    nx.draw(graph, positions, node_size=280, node_color="#87CEEB", edge_color="#555555", with_labels=True)
    plt.title(f"{neighborhood}-Neighbor MRF Grid")
    _save(output_path)


def plot_message_residuals(residuals: list[float], output_path: Path) -> None:
    """Plot BP message convergence residuals."""

    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(residuals) + 1), residuals, marker="o")
    plt.xlabel("Belief Propagation Iteration")
    plt.ylabel("Max Message Change")
    plt.title("MRF Message Passing Convergence")
    _save(output_path)


def plot_belief_maps(beliefs: np.ndarray, output_path: Path, max_classes: int = 6) -> None:
    """Plot low-energy belief maps for selected classes."""

    class_count = min(max_classes, beliefs.shape[-1])
    plt.figure(figsize=(4 * class_count, 4))
    for class_idx in range(class_count):
        plt.subplot(1, class_count, class_idx + 1)
        plt.imshow(-beliefs[..., class_idx], cmap="magma")
        plt.title(f"Belief: {VOC_CLASSES[class_idx]}")
        plt.axis("off")
    _save(output_path)


def plot_probability_updates(
    image: np.ndarray,
    unary_prediction: np.ndarray,
    update_predictions: list[np.ndarray],
    output_path: Path,
) -> None:
    """Visualize CRF-RNN unary prediction and mean-field update sequence."""

    panels: list[tuple[str, np.ndarray]] = [
        ("Original", image),
        ("Unary", make_label_overlay(unary_prediction)),
    ]
    for idx, prediction in enumerate(update_predictions, start=1):
        panels.append((f"MF Iter {idx}", make_label_overlay(prediction)))

    plt.figure(figsize=(4 * len(panels), 4))
    for panel_idx, (title, panel) in enumerate(panels, start=1):
        plt.subplot(1, len(panels), panel_idx)
        plt.imshow(panel)
        plt.title(title)
        plt.axis("off")
    _save(output_path)

