"""Handcrafted feature extraction for classical MRF unary potentials.

Why this module exists:
    Classical MRFs need observation likelihoods p(x_i | y_i). We approximate
    these likelihoods using RGB, HSV, LBP, and Gabor features.

Mathematical intuition:
    Each pixel feature vector x_i is compared with class-conditional Gaussian
    prototypes. The negative log likelihood becomes the unary energy
    phi_i(y_i) = -log p(x_i | y_i).

Complexity:
    RGB/HSV are O(HW). LBP is O(HW). Gabor filters are O(KHW) for K filters.

Advantages:
    Features are interpretable and require far less data than neural features.

Disadvantages:
    Handcrafted features are less expressive for object-level semantics.
"""

from __future__ import annotations

import numpy as np
from skimage import color
from skimage.feature import local_binary_pattern
from skimage.filters import gabor


def rgb_features(image: np.ndarray) -> np.ndarray:
    """Return normalized RGB features in [0, 1]."""

    image = image.astype(np.float32)
    if image.max() > 1.0:
        image = image / 255.0
    return image


def hsv_features(image: np.ndarray) -> np.ndarray:
    """Return HSV features from RGB image."""

    return color.rgb2hsv(rgb_features(image)).astype(np.float32)


def lbp_features(image: np.ndarray, radius: int = 2, points: int = 16) -> np.ndarray:
    """Return Local Binary Pattern texture feature.

    LBP encodes local texture by thresholding neighbors against the center
    pixel. It is robust for repeated local patterns but weak for object shape.
    """

    gray = (color.rgb2gray(rgb_features(image)) * 255.0).round().astype(np.uint8)
    lbp = local_binary_pattern(gray, P=points, R=radius, method="uniform")
    lbp = lbp / (points + 2)
    return lbp[..., None].astype(np.float32)


def gabor_features(image: np.ndarray, frequencies: tuple[float, ...] = (0.1, 0.2)) -> np.ndarray:
    """Return Gabor magnitude responses for local oriented texture."""

    gray = color.rgb2gray(rgb_features(image))
    responses: list[np.ndarray] = []
    for frequency in frequencies:
        real, imag = gabor(gray, frequency=frequency)
        responses.append(np.sqrt(real**2 + imag**2))
    return np.stack(responses, axis=-1).astype(np.float32)


def extract_features(image: np.ndarray) -> np.ndarray:
    """Concatenate RGB, HSV, LBP, and Gabor features per pixel."""

    features = [
        rgb_features(image),
        hsv_features(image),
        lbp_features(image),
        gabor_features(image),
    ]
    return np.concatenate(features, axis=-1).astype(np.float32)

