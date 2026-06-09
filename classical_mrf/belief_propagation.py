"""Loopy belief propagation for grid MRF segmentation.

Belief propagation update in min-sum form:
    m_{i->j}(y_j) = min_{y_i} [phi_i(y_i) + psi_ij(y_i, y_j)
                     + sum_{k in N(i)\j} m_{k->i}(y_i)]

Belief at a node:
    b_i(y_i) = phi_i(y_i) + sum_{k in N(i)} m_{k->i}(y_i)

MAP prediction:
    y_i* = argmin_y b_i(y)

Why this module exists:
    Exact MAP inference is intractable on a loopy image grid. Loopy BP provides
    an interpretable approximate inference algorithm that directly corresponds
    to course MRF message-passing concepts.

Complexity:
    O(T * E * C^2), where T is iterations, E is number of grid edges, and C is
    number of classes. With a Potts potential we still keep the implementation
    explicit for clarity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


Coordinate = tuple[int, int]
DirectedEdge = tuple[Coordinate, Coordinate]


@dataclass
class BPResult:
    prediction: np.ndarray
    beliefs: np.ndarray
    messages: dict[DirectedEdge, np.ndarray]
    residuals: list[float]


class LoopyBeliefPropagation:
    """Min-sum loopy belief propagation on a 4/8-neighbor image grid."""

    def __init__(
        self,
        unary: np.ndarray,
        pairwise: np.ndarray,
        neighborhood: int = 4,
        max_iter: int = 5,
        damping: float = 0.5,
    ) -> None:
        if neighborhood not in (4, 8):
            raise ValueError("neighborhood must be 4 or 8")
        self.unary = unary.astype(np.float32)
        self.pairwise = pairwise.astype(np.float32)
        self.neighborhood = neighborhood
        self.max_iter = max_iter
        self.damping = damping
        self.height, self.width, self.num_classes = unary.shape
        self.messages = self._init_messages()

    def _neighbors(self, node: Coordinate) -> list[Coordinate]:
        row, col = node
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if self.neighborhood == 8:
            offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        result = []
        for dr, dc in offsets:
            nr, nc = row + dr, col + dc
            if 0 <= nr < self.height and 0 <= nc < self.width:
                result.append((nr, nc))
        return result

    def _init_messages(self) -> dict[DirectedEdge, np.ndarray]:
        messages: dict[DirectedEdge, np.ndarray] = {}
        for row in range(self.height):
            for col in range(self.width):
                source = (row, col)
                for target in self._neighbors(source):
                    messages[(source, target)] = np.zeros(self.num_classes, dtype=np.float32)
        return messages

    def _incoming_sum(self, source: Coordinate, excluded: Coordinate) -> np.ndarray:
        incoming = np.zeros(self.num_classes, dtype=np.float32)
        for neighbor in self._neighbors(source):
            if neighbor == excluded:
                continue
            incoming += self.messages[(neighbor, source)]
        return incoming

    def _update_message(self, source: Coordinate, target: Coordinate) -> np.ndarray:
        row, col = source
        source_energy = self.unary[row, col] + self._incoming_sum(source, target)
        # Explicit C x C minimization keeps the BP equation transparent.
        candidate = source_energy[:, None] + self.pairwise
        message = candidate.min(axis=0)
        message -= message.min()
        return message

    def run(self) -> BPResult:
        residuals: list[float] = []
        for _ in range(self.max_iter):
            new_messages: dict[DirectedEdge, np.ndarray] = {}
            max_residual = 0.0
            for edge, old_message in self.messages.items():
                raw_message = self._update_message(*edge)
                damped = self.damping * old_message + (1.0 - self.damping) * raw_message
                new_messages[edge] = damped
                max_residual = max(max_residual, float(np.max(np.abs(damped - old_message))))
            self.messages = new_messages
            residuals.append(max_residual)

        beliefs = self.compute_beliefs()
        prediction = np.argmin(beliefs, axis=-1).astype(np.uint8)
        return BPResult(prediction=prediction, beliefs=beliefs, messages=self.messages, residuals=residuals)

    def compute_beliefs(self) -> np.ndarray:
        beliefs = self.unary.copy()
        for row in range(self.height):
            for col in range(self.width):
                node = (row, col)
                for neighbor in self._neighbors(node):
                    beliefs[row, col] += self.messages[(neighbor, node)]
        return beliefs

