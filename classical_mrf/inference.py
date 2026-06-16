"""Fit and evaluate the classical MRF segmentation baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.transform import resize
from tqdm import tqdm

from project.classical_mrf.belief_propagation import BPResult, LoopyBeliefPropagation
from project.classical_mrf.mrf_model import MRFSegmenter
from project.config import CONFIG
from project.data.dataset import image_mask_paths
from project.metrics.metrics import confusion_matrix, scores_from_confusion
from project.utils import ensure_dir, save_json, setup_logging, timer
from project.visualizations.plots import plot_belief_maps, plot_confusion, plot_grid_graph, plot_message_residuals


def _read_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def _read_mask(path: Path) -> np.ndarray:
    return np.array(Image.open(path), dtype=np.int64)


def _resize_image(image: np.ndarray, size: int) -> np.ndarray:
    return (
        resize(image, (size, size), order=1, preserve_range=True, anti_aliasing=True)
        .clip(0, 255)
        .astype(np.uint8)
    )


def _resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    return resize(mask, (size, size), order=0, preserve_range=True, anti_aliasing=False).astype(np.uint8)


def run_mrf_on_image(
    segmenter: MRFSegmenter,
    image: np.ndarray,
    inference_size: int = 96,
    bp_iterations: int = 8,
) -> BPResult:
    """Run MRF inference on one image.

    The default inference size is smaller than 256 because loopy BP has
    O(T * E * C^2) complexity. The predicted labels are later resized back to
    the evaluation resolution using nearest-neighbor interpolation.
    """

    small_image = _resize_image(image, inference_size)
    unary = segmenter.unary_energies(small_image)
    bp = LoopyBeliefPropagation(
        unary=unary,
        pairwise=segmenter.pairwise_energy(),
        neighborhood=segmenter.neighborhood,
        max_iter=bp_iterations,
    )
    return bp.run()


def fit_mrf(
    smoothness_lambda: float = 0.8,
    neighborhood: int = 4,
    train_split: str = "train",
) -> MRFSegmenter:
    """Fit class prototypes from the processed training subset."""

    train_pairs = image_mask_paths(train_split)
    image_paths = [image for image, _ in train_pairs]
    mask_paths = [mask for _, mask in train_pairs]
    segmenter = MRFSegmenter(smoothness_lambda=smoothness_lambda, neighborhood=neighborhood)
    segmenter.fit(image_paths, mask_paths)
    return segmenter


def evaluate_mrf(
    split: str = "test",
    smoothness_lambda: float = 1.5,
    neighborhood: int = 4,
    inference_size: int = 96,
    bp_iterations: int = 8,
    train_split: str = "train",
) -> dict[str, float | list[float]]:
    """Evaluate the classical MRF baseline on a split."""

    setup_logging(CONFIG.results_dir / "logs" / "mrf_eval.log")
    segmenter = fit_mrf(
        smoothness_lambda=smoothness_lambda,
        neighborhood=neighborhood,
        train_split=train_split,
    )
    pairs = image_mask_paths(split)
    prediction_dir = ensure_dir(CONFIG.predictions_dir / "mrf" / split)
    total_confusion = np.zeros((CONFIG.num_classes, CONFIG.num_classes), dtype=np.int64)

    with timer() as elapsed:
        for index, (image_path, mask_path) in enumerate(tqdm(pairs, desc=f"MRF {split}")):
            image = _read_rgb(image_path)
            target = _read_mask(mask_path)
            result = run_mrf_on_image(segmenter, image, inference_size, bp_iterations)
            prediction = _resize_mask(result.prediction, CONFIG.image_size)
            total_confusion += confusion_matrix(prediction, target)
            Image.fromarray(prediction).save(prediction_dir / f"{index:04d}.png")
            if index == 0:
                plot_grid_graph(5, 5, neighborhood, CONFIG.figures_dir / "mrf_graph_structure.png")
                plot_message_residuals(result.residuals, CONFIG.figures_dir / "mrf_message_residuals.png")
                plot_belief_maps(result.beliefs, CONFIG.figures_dir / "mrf_final_beliefs.png")

    scores = scores_from_confusion(total_confusion).as_dict()
    scores.update(
        {
            "inference_time_seconds": elapsed["seconds"],
            "training_time_seconds": 0.0,
            "memory_mb": 0.0,
            "num_parameters": 0,
            "smoothness_lambda": smoothness_lambda,
            "neighborhood": neighborhood,
            "bp_iterations": bp_iterations,
        }
    )
    np.save(CONFIG.results_dir / f"mrf_{split}_confusion.npy", total_confusion)
    plot_confusion(total_confusion, CONFIG.figures_dir / f"mrf_{split}_confusion.png")
    save_json(scores, CONFIG.results_dir / f"mrf_{split}_metrics.json")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--lambda", dest="smoothness_lambda", type=float, default=1.5)
    parser.add_argument("--neighborhood", type=int, default=4, choices=[4, 8])
    parser.add_argument("--inference-size", type=int, default=96)
    parser.add_argument("--bp-iterations", type=int, default=8)
    parser.add_argument("--train-split", default="train")
    args = parser.parse_args()
    evaluate_mrf(
        split=args.split,
        smoothness_lambda=args.smoothness_lambda,
        neighborhood=args.neighborhood,
        inference_size=args.inference_size,
        bp_iterations=args.bp_iterations,
        train_split=args.train_split,
    )


if __name__ == "__main__":
    main()

