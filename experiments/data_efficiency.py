"""Data-efficiency experiments for MRF, CRF-RNN, and U-Net.

This script evaluates how performance changes as the number of training
images varies. It is intentionally optional because training neural networks
for multiple subset sizes can be time-consuming.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from project.classical_mrf.inference import evaluate_mrf
from project.config import CONFIG
from project.crf_rnn.evaluate import evaluate_crf_rnn
from project.crf_rnn.train import train_crf_rnn
from project.data.create_reduced_splits import create_reduced_train_splits
from project.unet.evaluate import evaluate_unet
from project.unet.train import train_unet
from project.utils import ensure_dir
from project.visualizations.plots import plot_metric_bar


def run_data_efficiency(
    sizes: list[int] | None = None,
    epochs: int = 5,
    train_neural: bool = False,
) -> pd.DataFrame:
    """Run reduced-data comparison and save a CSV summary."""

    if sizes is None:
        sizes = [25, 50, 100, 200]
    create_reduced_train_splits(sizes=sizes)

    rows: list[dict] = []
    for size in sizes:
        train_split = f"train_{size}"

        mrf_metrics = evaluate_mrf(split="val", train_split=train_split)
        rows.append({"method": "Classical MRF", "train_images": size, **mrf_metrics})

        unet_checkpoint = CONFIG.checkpoints_dir / f"unet_train_{size}.pt"
        crf_checkpoint = CONFIG.checkpoints_dir / f"crf_rnn_train_{size}.pt"

        if train_neural:
            train_unet(epochs=epochs, checkpoint_path=unet_checkpoint, train_split=train_split)
            train_crf_rnn(epochs=epochs, checkpoint_path=crf_checkpoint, train_split=train_split)

        if unet_checkpoint.exists():
            unet_metrics = evaluate_unet(checkpoint_path=unet_checkpoint, split="val")
            rows.append({"method": "U-Net", "train_images": size, **unet_metrics})

        if crf_checkpoint.exists():
            crf_metrics = evaluate_crf_rnn(checkpoint_path=crf_checkpoint, split="val")
            rows.append({"method": "CRF-RNN", "train_images": size, **crf_metrics})

    df = pd.DataFrame(rows)
    ensure_dir(CONFIG.results_dir)
    df.to_csv(CONFIG.results_dir / "data_efficiency.csv", index=False)
    if not df.empty:
        plot_df = df.copy()
        plot_df["method"] = plot_df["method"] + " (" + plot_df["train_images"].astype(str) + ")"
        plot_metric_bar(plot_df, "mean_iou", CONFIG.figures_dir / "data_efficiency_miou.png")
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-neural", action="store_true")
    args = parser.parse_args()
    run_data_efficiency(sizes=args.sizes, epochs=args.epochs, train_neural=args.train_neural)


if __name__ == "__main__":
    main()

