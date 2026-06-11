"""Visualize CRF-RNN unary maps and mean-field update predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from project.config import CONFIG
from project.crf_rnn.model import CRFRNN
from project.data.dataset import image_mask_paths
from project.utils import get_device
from project.visualizations.plots import plot_probability_updates


def visualize_crf_rnn_updates(
    image_path: Path | None = None,
    checkpoint_path: Path | None = None,
    output_path: Path | None = None,
    mean_field_iterations: int = 5,
) -> None:
    """Save Unary | Mean-field iteration panels for one image."""

    if image_path is None:
        image_path = image_mask_paths("test")[0][0]
    if checkpoint_path is None:
        checkpoint_path = CONFIG.checkpoints_dir / "crf_rnn_best.pt"
    if output_path is None:
        output_path = CONFIG.figures_dir / "crf_rnn_mean_field_updates.png"

    device = get_device()
    model = CRFRNN(mean_field_iterations=mean_field_iterations).to(device)
    if checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location=device)["model_state"])
    model.eval()

    image = np.array(Image.open(image_path).convert("RGB"))
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        _, unary_logits, updates = model(tensor, return_updates=True)

    unary_prediction = torch.argmax(unary_logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    update_predictions = [
        torch.argmax(update, dim=1).squeeze(0).cpu().numpy().astype(np.uint8) for update in updates
    ]
    plot_probability_updates(image, unary_prediction, update_predictions, output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-path", type=Path, default=None)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--mean-field-iterations", type=int, default=5)
    args = parser.parse_args()
    visualize_crf_rnn_updates(
        image_path=args.image_path,
        checkpoint_path=args.checkpoint_path,
        output_path=args.output_path,
        mean_field_iterations=args.mean_field_iterations,
    )


if __name__ == "__main__":
    main()

