"""Classical grid MRF model for semantic segmentation.

Energy function:
    E(y | x) = sum_i phi_i(y_i) + sum_(i,j) lambda * [y_i != y_j]

Gibbs distribution:
    P(y | x) = (1 / Z(x)) exp(-E(y | x))

Why this module exists:
    It defines unary and pairwise energies for the interpretable probabilistic
    graphical model baseline. A small pgmpy graph builder is included for
    course-style factor visualization; full-resolution inference uses the
    efficient grid implementation in belief_propagation.py.

Computational complexity:
    Fitting class prototypes is O(NHWd), where d is feature dimension. Unary
    construction is O(HWCd). Dense exact inference is intractable on full
    images, motivating loopy belief propagation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from project.classical_mrf.feature_extraction import extract_features
from project.config import CONFIG


@dataclass
class GaussianClassPrototype:
    mean: np.ndarray
    var: np.ndarray
    prior: float


class MRFSegmenter:
    """Classical semantic segmentation MRF with Gaussian unary likelihoods."""

    def __init__(
        self,
        num_classes: int = CONFIG.num_classes,
        smoothness_lambda: float = 0.8,
        neighborhood: int = 4,
    ) -> None:
        if neighborhood not in (4, 8):
            raise ValueError("neighborhood must be 4 or 8")
        self.num_classes = num_classes
        self.smoothness_lambda = smoothness_lambda
        self.neighborhood = neighborhood
        self.prototypes: dict[int, GaussianClassPrototype] = {}
        self.global_mean: np.ndarray | None = None
        self.global_var: np.ndarray | None = None

    def fit(self, image_paths: list[Path], mask_paths: list[Path], max_pixels_per_class: int = 5000) -> None:
        """Estimate class-conditional Gaussian feature prototypes."""

        buckets: dict[int, list[np.ndarray]] = {label: [] for label in range(self.num_classes)}
        counts = np.zeros(self.num_classes, dtype=np.float64)

        for image_path, mask_path in zip(image_paths, mask_paths):
            image = np.array(Image.open(image_path).convert("RGB"))
            mask = np.array(Image.open(mask_path), dtype=np.int64)
            feature_map = extract_features(image)
            features = feature_map.reshape(-1, feature_map.shape[-1])
            labels = mask.reshape(-1)

            for label in range(self.num_classes):
                selected = features[labels == label]
                if selected.size == 0:
                    continue
                counts[label] += selected.shape[0]
                remaining = max_pixels_per_class - sum(chunk.shape[0] for chunk in buckets[label])
                if remaining > 0:
                    buckets[label].append(selected[:remaining])

        all_features = [chunk for chunks in buckets.values() for chunk in chunks]
        if not all_features:
            raise ValueError("No labeled pixels found for MRF prototype fitting.")

        stacked_all = np.concatenate(all_features, axis=0)
        self.global_mean = stacked_all.mean(axis=0)
        self.global_var = stacked_all.var(axis=0) + 1e-4
        total_count = counts.sum()

        for label in range(self.num_classes):
            if buckets[label]:
                stacked = np.concatenate(buckets[label], axis=0)
                mean = stacked.mean(axis=0)
                var = stacked.var(axis=0) + 1e-4
            else:
                mean = self.global_mean
                var = self.global_var
            prior = float((counts[label] + 1.0) / (total_count + self.num_classes))
            self.prototypes[label] = GaussianClassPrototype(mean=mean, var=var, prior=prior)

    def unary_energies(self, image: np.ndarray) -> np.ndarray:
        """Compute unary energy phi_i(y_i) for each pixel and class."""

        if not self.prototypes:
            raise RuntimeError("MRFSegmenter must be fitted before unary energy computation.")

        features = extract_features(image)
        h, w, d = features.shape
        flat = features.reshape(-1, d)
        energies = np.zeros((flat.shape[0], self.num_classes), dtype=np.float32)

        for label, prototype in self.prototypes.items():
            # Diagonal Gaussian negative log likelihood plus class prior.
            diff = flat - prototype.mean
            nll = 0.5 * np.sum((diff**2) / prototype.var + np.log(prototype.var), axis=1)
            energies[:, label] = nll - np.log(prototype.prior + 1e-8)

        energies -= energies.min(axis=1, keepdims=True)
        return energies.reshape(h, w, self.num_classes)

    def pairwise_energy(self) -> np.ndarray:
        """Return Potts pairwise matrix lambda * [y_i != y_j]."""

        matrix = np.full((self.num_classes, self.num_classes), self.smoothness_lambda, dtype=np.float32)
        np.fill_diagonal(matrix, 0.0)
        return matrix

    def neighbors(self, row: int, col: int, height: int, width: int) -> list[tuple[int, int]]:
        """Return 4- or 8-connected neighbors for a pixel."""

        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if self.neighborhood == 8:
            offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        result = []
        for dr, dc in offsets:
            nr, nc = row + dr, col + dc
            if 0 <= nr < height and 0 <= nc < width:
                result.append((nr, nc))
        return result

    def build_pgmpy_patch_graph(self, height: int = 4, width: int = 4):
        """Build a small pgmpy factor graph for visualization/demonstration.

        Full 256x256 factor graphs are too large for pgmpy message-passing in
        a classroom demo. This patch graph preserves the same node/factor
        semantics while remaining inspectable.
        """

        from pgmpy.factors.discrete import DiscreteFactor
        from pgmpy.models import FactorGraph

        graph = FactorGraph()
        variables = [f"Y_{r}_{c}" for r in range(height) for c in range(width)]
        graph.add_nodes_from(variables)

        pairwise = np.exp(-self.pairwise_energy())
        for r in range(height):
            for c in range(width):
                node = f"Y_{r}_{c}"
                for nr, nc in self.neighbors(r, c, height, width):
                    if (nr, nc) <= (r, c):
                        continue
                    neighbor = f"Y_{nr}_{nc}"
                    factor = DiscreteFactor(
                        variables=[node, neighbor],
                        cardinality=[self.num_classes, self.num_classes],
                        values=pairwise,
                    )
                    graph.add_factors(factor)
                    graph.add_edge(node, factor)
                    graph.add_edge(neighbor, factor)
        return graph

