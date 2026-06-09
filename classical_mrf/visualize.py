"""Generate MRF-specific visualizations for presentation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from project.classical_mrf.inference import fit_mrf, run_mrf_on_image
from project.config import CONFIG
from project.data.dataset import image_mask_paths
from project.visualizations.plots import (
    make_label_overlay,
    plot_belief_maps,
    plot_grid_graph,
    plot_message_residuals,
)


def visualize_mrf(
    image_path: Path | None = None,
    smoothness_lambda: float = 0.8,
    neighborhood: int = 4,
    inference_size: int = 64,
    bp_iterations: int = 5,
) -> None:
    """Save graph, message, belief, and prediction visualizations."""

    if image_path is None:
        image_path = image_mask_paths("test")[0][0]

    image = np.array(Image.open(image_path).convert("RGB"))
    segmenter = fit_mrf(smoothness_lambda=smoothness_lambda, neighborhood=neighborhood)
    result = run_mrf_on_image(segmenter, image, inference_size=inference_size, bp_iterations=bp_iterations)

    plot_grid_graph(5, 5, neighborhood, CONFIG.figures_dir / "mrf_graph_structure.png")
    plot_message_residuals(result.residuals, CONFIG.figures_dir / "mrf_message_residuals.png")
    plot_belief_maps(result.beliefs, CONFIG.figures_dir / "mrf_final_beliefs.png")
    prediction = Image.fromarray(result.prediction).resize(
        (CONFIG.image_size, CONFIG.image_size),
        resample=Image.Resampling.NEAREST,
    )
    Image.fromarray(make_label_overlay(np.array(prediction))).save(CONFIG.figures_dir / "mrf_prediction_overlay.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-path", type=Path, default=None)
    parser.add_argument("--lambda", dest="smoothness_lambda", type=float, default=0.8)
    parser.add_argument("--neighborhood", type=int, default=4, choices=[4, 8])
    parser.add_argument("--inference-size", type=int, default=64)
    parser.add_argument("--bp-iterations", type=int, default=5)
    args = parser.parse_args()
    visualize_mrf(
        image_path=args.image_path,
        smoothness_lambda=args.smoothness_lambda,
        neighborhood=args.neighborhood,
        inference_size=args.inference_size,
        bp_iterations=args.bp_iterations,
    )


if __name__ == "__main__":
    main()

