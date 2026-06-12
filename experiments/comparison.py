"""Run and summarize the main method comparison.

Research questions addressed:
    1. When does classical MRF remain competitive?
    2. How much accuracy is gained by deep learning?
    3. Does CRF-RNN preserve interpretability?
    4. What are the computation costs?
    5. Which method is most data-efficient?
    6. Which method produces smoother boundaries?
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon

from project.classical_mrf.inference import evaluate_mrf
from project.config import CONFIG
from project.crf_rnn.evaluate import evaluate_crf_rnn
from project.data.dataset import image_mask_paths
from project.metrics.metrics import confidence_interval, confusion_matrix, scores_from_confusion
from project.unet.evaluate import evaluate_unet
from project.utils import ensure_dir, save_json, setup_logging
from project.visualizations.plots import plot_metric_bar, plot_segmentation_example


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _method_rows(metrics: dict[str, dict]) -> list[dict]:
    rows = []
    for method, values in metrics.items():
        rows.append(
            {
                "method": method,
                "pixel_accuracy": values.get("pixel_accuracy", 0.0),
                "mean_iou": values.get("mean_iou", 0.0),
                "mean_f1": values.get("mean_f1", 0.0),
                "training_time_seconds": values.get("training_time_seconds", 0.0),
                "inference_time_seconds": values.get("inference_time_seconds", 0.0),
                "memory_mb": values.get("memory_mb", 0.0),
                "num_parameters": values.get("num_parameters", 0),
            }
        )
    return rows


def interpretability_table() -> pd.DataFrame:
    """Qualitative comparison requested by the proposal."""

    return pd.DataFrame(
        [
            {
                "method": "Classical MRF",
                "interpretability": "High",
                "reasoning_transparency": "Unary color/texture likelihoods and explicit Potts smoothness",
                "spatial_modeling": "Explicit local graph over neighboring pixels",
            },
            {
                "method": "CRF-RNN",
                "interpretability": "Medium",
                "reasoning_transparency": "CNN unaries are learned; mean-field refinement is inspectable",
                "spatial_modeling": "Differentiable recurrent CRF-style smoothing",
            },
            {
                "method": "U-Net",
                "interpretability": "Lower",
                "reasoning_transparency": "Features and spatial reasoning are implicit in convolutional filters",
                "spatial_modeling": "Implicit through receptive fields and skip connections",
            },
        ]
    )


def paired_wilcoxon(values_a: list[float], values_b: list[float]) -> dict[str, float]:
    """Wilcoxon signed-rank test for paired image-level metrics."""

    if len(values_a) != len(values_b) or len(values_a) < 2:
        return {"statistic": 0.0, "p_value": 1.0}
    statistic, p_value = wilcoxon(values_a, values_b, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(statistic), "p_value": float(p_value)}


def per_image_statistics(split: str = "test") -> dict[str, dict]:
    """Compute image-level means, standard deviations, CIs, and paired tests."""

    method_dirs = {
        "Classical MRF": CONFIG.predictions_dir / "mrf" / split,
        "CRF-RNN": CONFIG.predictions_dir / "crf_rnn" / split,
        "U-Net": CONFIG.predictions_dir / "unet" / split,
    }
    pairs = image_mask_paths(split)
    image_scores: dict[str, list[float]] = {method: [] for method in method_dirs}

    for index, (_, mask_path) in enumerate(pairs):
        target = np.array(Image.open(mask_path), dtype=np.int64)
        for method, directory in method_dirs.items():
            pred_path = directory / f"{index:04d}.png"
            if not pred_path.exists():
                continue
            prediction = np.array(Image.open(pred_path), dtype=np.int64)
            score = scores_from_confusion(confusion_matrix(prediction, target)).mean_iou
            image_scores[method].append(score)

    summaries: dict[str, dict] = {}
    for method, values in image_scores.items():
        if not values:
            continue
        ci_low, ci_high = confidence_interval(values)
        summaries[method] = {
            "mean_miou": float(np.mean(values)),
            "std_miou": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "num_images": len(values),
        }

    tests: dict[str, dict] = {}
    comparisons = [
        ("Classical MRF", "CRF-RNN"),
        ("Classical MRF", "U-Net"),
        ("CRF-RNN", "U-Net"),
    ]
    for first, second in comparisons:
        if image_scores[first] and image_scores[second]:
            tests[f"{first} vs {second}"] = paired_wilcoxon(image_scores[first], image_scores[second])

    payload = {"summaries": summaries, "paired_wilcoxon_tests": tests}
    save_json(payload, CONFIG.results_dir / f"{split}_statistical_analysis.json")
    return payload


def generate_segmentation_gallery(split: str = "test") -> None:
    """Generate side-by-side examples for every image in a split."""

    gallery_dir = ensure_dir(CONFIG.figures_dir / "segmentation_examples" / split)
    for index, (image_path, mask_path) in enumerate(image_mask_paths(split)):
        predictions = {
            "MRF": CONFIG.predictions_dir / "mrf" / split / f"{index:04d}.png",
            "CRF-RNN": CONFIG.predictions_dir / "crf_rnn" / split / f"{index:04d}.png",
            "U-Net": CONFIG.predictions_dir / "unet" / split / f"{index:04d}.png",
        }
        plot_segmentation_example(image_path, mask_path, predictions, gallery_dir / f"{index:04d}.png")


def run_comparison(run_models: bool = False) -> dict[str, dict]:
    """Evaluate all methods and save comparison tables/plots."""

    setup_logging(CONFIG.results_dir / "logs" / "comparison.log")
    ensure_dir(CONFIG.results_dir)

    if run_models:
        metrics = {
            "Classical MRF": evaluate_mrf(split="test"),
            "CRF-RNN": evaluate_crf_rnn(split="test"),
            "U-Net": evaluate_unet(split="test"),
        }
    else:
        metrics = {
            "Classical MRF": _load_json(CONFIG.results_dir / "mrf_test_metrics.json"),
            "CRF-RNN": _load_json(CONFIG.results_dir / "crf_rnn_test_metrics.json"),
            "U-Net": _load_json(CONFIG.results_dir / "unet_test_metrics.json"),
        }

    df = pd.DataFrame(_method_rows(metrics))
    df.to_csv(CONFIG.results_dir / "comparison_summary.csv", index=False)

    accuracy_table = df[["method", "pixel_accuracy", "mean_iou", "mean_f1"]]
    efficiency_table = df[["method", "training_time_seconds", "inference_time_seconds", "memory_mb"]]
    accuracy_table.to_csv(CONFIG.results_dir / "table1_accuracy.csv", index=False)
    efficiency_table.to_csv(CONFIG.results_dir / "table2_efficiency.csv", index=False)
    interpretability_table().to_csv(CONFIG.results_dir / "table3_interpretability.csv", index=False)

    plot_metric_bar(df, "mean_iou", CONFIG.figures_dir / "iou_comparison.png")
    plot_metric_bar(df, "pixel_accuracy", CONFIG.figures_dir / "accuracy_comparison.png")
    plot_metric_bar(df, "inference_time_seconds", CONFIG.figures_dir / "runtime_comparison.png")

    per_image_statistics(split="test")
    generate_segmentation_gallery(split="test")
    save_json(metrics, CONFIG.results_dir / "all_method_metrics.json")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-models",
        action="store_true",
        help="Re-run MRF, CRF-RNN, and U-Net evaluation before building tables.",
    )
    args = parser.parse_args()
    run_comparison(run_models=args.run_models)


if __name__ == "__main__":
    main()

