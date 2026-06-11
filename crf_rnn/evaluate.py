"""Evaluate a trained CRF-RNN checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from project.config import CONFIG
from project.crf_rnn.model import CRFRNN
from project.data.dataset import build_dataloader
from project.metrics.metrics import evaluate_batch, scores_from_confusion
from project.utils import count_parameters, ensure_dir, get_device, save_json, setup_logging, timer, torch_memory_mb
from project.visualizations.plots import plot_confusion


def _training_time_seconds() -> float:
    history_path = CONFIG.results_dir / "crf_rnn_history.json"
    if not history_path.exists():
        return 0.0
    with history_path.open("r", encoding="utf-8") as file:
        history = json.load(file)
    values = history.get("training_time_seconds", [0.0])
    return float(values[0]) if values else 0.0


def evaluate_crf_rnn(
    checkpoint_path: Path | None = None,
    split: str = "test",
    save_predictions: bool = True,
    mean_field_iterations: int = 5,
    allow_untrained: bool = False,
) -> dict[str, float | list[float]]:
    """Evaluate CRF-RNN and optionally save predicted masks."""

    setup_logging(CONFIG.results_dir / "logs" / "crf_rnn_eval.log")
    device = get_device()
    if checkpoint_path is None:
        checkpoint_path = CONFIG.checkpoints_dir / "crf_rnn_best.pt"

    model = CRFRNN(mean_field_iterations=mean_field_iterations).to(device)
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
    elif not allow_untrained:
        raise FileNotFoundError(
            f"CRF-RNN checkpoint not found at {checkpoint_path}. Train with project.crf_rnn.train first."
        )
    model.eval()

    loader = build_dataloader(split, shuffle=False)
    confusion = np.zeros((CONFIG.num_classes, CONFIG.num_classes), dtype=np.int64)
    prediction_dir = ensure_dir(CONFIG.predictions_dir / "crf_rnn" / split)

    with timer() as elapsed:
        with torch.no_grad():
            for batch_idx, (images, masks) in enumerate(tqdm(loader, desc=f"CRF-RNN {split}")):
                images = images.to(device)
                masks = masks.to(device)
                logits = model(images)
                predictions = torch.argmax(logits, dim=1)
                confusion += evaluate_batch(predictions, masks)

                if save_predictions:
                    for item_idx, pred in enumerate(predictions.cpu().numpy().astype(np.uint8)):
                        index = batch_idx * loader.batch_size + item_idx
                        Image.fromarray(pred).save(prediction_dir / f"{index:04d}.png")

    scores = scores_from_confusion(confusion).as_dict()
    scores.update(
        {
            "inference_time_seconds": elapsed["seconds"],
            "training_time_seconds": _training_time_seconds(),
            "memory_mb": torch_memory_mb(),
            "num_parameters": count_parameters(model),
            "mean_field_iterations": mean_field_iterations,
        }
    )
    np.save(CONFIG.results_dir / f"crf_rnn_{split}_confusion.npy", confusion)
    plot_confusion(confusion, CONFIG.figures_dir / f"crf_rnn_{split}_confusion.png")
    save_json(scores, CONFIG.results_dir / f"crf_rnn_{split}_metrics.json")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--mean-field-iterations", type=int, default=5)
    parser.add_argument("--allow-untrained", action="store_true")
    args = parser.parse_args()
    evaluate_crf_rnn(
        split=args.split,
        mean_field_iterations=args.mean_field_iterations,
        allow_untrained=args.allow_untrained,
    )


if __name__ == "__main__":
    main()

