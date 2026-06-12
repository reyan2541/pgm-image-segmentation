"""Ablation studies for spatial smoothness and CRF iterations."""

from __future__ import annotations

import pandas as pd

from project.classical_mrf.inference import evaluate_mrf
from project.config import CONFIG
from project.crf_rnn.evaluate import evaluate_crf_rnn
from project.utils import ensure_dir
from project.visualizations.plots import plot_metric_bar


def mrf_smoothness_ablation(lambdas: list[float] | None = None) -> pd.DataFrame:
    """Evaluate MRF under different Potts smoothness strengths."""

    if lambdas is None:
        lambdas = [0.0, 0.2, 0.5, 0.8, 1.2, 2.0]

    rows = []
    for value in lambdas:
        metrics = evaluate_mrf(split="val", smoothness_lambda=value)
        rows.append(
            {
                "method": f"MRF λ={value}",
                "lambda": value,
                "pixel_accuracy": metrics["pixel_accuracy"],
                "mean_iou": metrics["mean_iou"],
                "inference_time_seconds": metrics["inference_time_seconds"],
            }
        )

    df = pd.DataFrame(rows)
    ensure_dir(CONFIG.results_dir)
    df.to_csv(CONFIG.results_dir / "mrf_smoothness_ablation.csv", index=False)
    plot_metric_bar(df, "mean_iou", CONFIG.figures_dir / "mrf_smoothness_ablation.png")
    return df


def crf_iteration_ablation(iterations: list[int] | None = None) -> pd.DataFrame:
    """Evaluate CRF-RNN with different unrolled mean-field iteration counts."""

    if iterations is None:
        iterations = [1, 3, 5, 7]

    rows = []
    for count in iterations:
        metrics = evaluate_crf_rnn(split="val", mean_field_iterations=count)
        rows.append(
            {
                "method": f"CRF-RNN T={count}",
                "iterations": count,
                "pixel_accuracy": metrics["pixel_accuracy"],
                "mean_iou": metrics["mean_iou"],
                "inference_time_seconds": metrics["inference_time_seconds"],
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(CONFIG.results_dir / "crf_iteration_ablation.csv", index=False)
    plot_metric_bar(df, "mean_iou", CONFIG.figures_dir / "crf_iteration_ablation.png")
    return df


if __name__ == "__main__":
    mrf_smoothness_ablation()

