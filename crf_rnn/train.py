"""Train the CRF-RNN hybrid model."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from tqdm import tqdm

from project.config import CONFIG
from project.crf_rnn.model import CRFRNN
from project.data.dataset import build_dataloader
from project.metrics.metrics import evaluate_batch, scores_from_confusion
from project.utils import count_parameters, ensure_dir, get_device, save_json, set_seed, setup_logging, timer
from project.visualizations.plots import plot_training_curves


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    confusion = np.zeros((CONFIG.num_classes, CONFIG.num_classes), dtype=np.int64)

    for images, masks in tqdm(loader, desc="train" if training else "val"):
        images = images.to(device)
        masks = masks.to(device)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, masks)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        total_loss += float(loss.item()) * images.size(0)
        confusion += evaluate_batch(logits.detach(), masks.detach())

    return total_loss / len(loader.dataset), confusion


def train_crf_rnn(
    epochs: int = CONFIG.epochs,
    checkpoint_path: Path | None = None,
    mean_field_iterations: int = 5,
    train_split: str = "train",
    pretrained_backbone: bool = True,
) -> dict[str, list[float]]:
    """Train CRF-RNN and save the best validation checkpoint."""

    set_seed(CONFIG.seed)
    setup_logging(CONFIG.results_dir / "logs" / "crf_rnn_train.log")
    device = get_device()
    model = CRFRNN(
        mean_field_iterations=mean_field_iterations,
        pretrained_backbone=pretrained_backbone,
    ).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=CONFIG.ignore_index)
    optimizer = Adam(model.parameters(), lr=CONFIG.learning_rate)
    train_loader = build_dataloader(train_split)
    val_loader = build_dataloader("val", shuffle=False)

    if checkpoint_path is None:
        checkpoint_path = CONFIG.checkpoints_dir / "crf_rnn_best.pt"
    ensure_dir(checkpoint_path.parent)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_miou": [],
        "val_pixel_accuracy": [],
    }
    best_miou = -1.0

    logging.info("Training CRF-RNN with %d trainable parameters.", count_parameters(model))
    with timer() as elapsed:
        for epoch in range(1, epochs + 1):
            logging.info("Epoch %d/%d", epoch, epochs)
            train_loss, _ = _run_epoch(model, train_loader, criterion, device, optimizer)
            val_loss, confusion = _run_epoch(model, val_loader, criterion, device)
            scores = scores_from_confusion(confusion)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_miou"].append(scores.mean_iou)
            history["val_pixel_accuracy"].append(scores.pixel_accuracy)

            if scores.mean_iou > best_miou:
                best_miou = scores.mean_iou
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "epoch": epoch,
                        "best_miou": best_miou,
                        "num_parameters": count_parameters(model),
                        "mean_field_iterations": mean_field_iterations,
                    },
                    checkpoint_path,
                )
                logging.info("Saved best checkpoint with mIoU %.4f", best_miou)

    history["training_time_seconds"] = [elapsed["seconds"]]
    save_json(history, CONFIG.results_dir / "crf_rnn_history.json")
    plot_training_curves(history, "CRF-RNN", CONFIG.figures_dir / "crf_rnn_training_curves.png")
    return history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=CONFIG.epochs)
    parser.add_argument("--mean-field-iterations", type=int, default=5)
    parser.add_argument("--train-split", default="train")
    backbone = parser.add_mutually_exclusive_group()
    backbone.add_argument(
        "--pretrained-backbone",
        dest="pretrained_backbone",
        action="store_true",
        help="Use an ImageNet-pretrained ResNet18 unary backbone (default).",
    )
    backbone.add_argument(
        "--no-pretrained-backbone",
        dest="pretrained_backbone",
        action="store_false",
        help="Train the ResNet18 unary backbone from scratch.",
    )
    parser.set_defaults(pretrained_backbone=True)
    args = parser.parse_args()
    train_crf_rnn(
        epochs=args.epochs,
        mean_field_iterations=args.mean_field_iterations,
        train_split=args.train_split,
        pretrained_backbone=args.pretrained_backbone,
    )


if __name__ == "__main__":
    main()

