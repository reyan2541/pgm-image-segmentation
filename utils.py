"""General utilities for reproducible research experiments.

Why this module exists:
    The three segmentation approaches have very different implementations,
    but they need common seed control, logging, timing, and filesystem
    handling.

Advantages:
    One utility layer keeps experiment scripts concise and comparable.

Disadvantages:
    Central utilities should stay small; method-specific logic belongs inside
    the model folders.
"""

from __future__ import annotations

import json
import logging
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Make Python, NumPy, and PyTorch randomness reproducible."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return the best available compute device."""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: Path) -> Path:
    """Create a directory if needed and return it."""

    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(log_file: Path | None = None) -> None:
    """Configure console and optional file logging."""

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        ensure_dir(log_file.parent)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )


@contextmanager
def timer() -> Iterator[Dict[str, float]]:
    """Measure elapsed wall-clock time inside a with-block."""

    start = time.perf_counter()
    payload: Dict[str, float] = {}
    try:
        yield payload
    finally:
        payload["seconds"] = time.perf_counter() - start


def save_json(payload: Dict[str, Any], path: Path) -> None:
    """Save nested dictionaries as formatted JSON."""

    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)


def torch_memory_mb() -> float:
    """Return peak CUDA memory in MB, or 0 on CPU-only machines."""

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**2)


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable model parameters."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

