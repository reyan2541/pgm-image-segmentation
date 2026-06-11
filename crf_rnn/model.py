"""CRF-RNN hybrid semantic segmentation model.

Architecture:
    image -> ResNet18 backbone -> unary logits -> recurrent CRF mean-field
    updates -> refined segmentation logits

CRF energy:
    E(y | x) = sum_i phi_i(y_i) + sum_{i<j} mu(y_i, y_j) k(f_i, f_j)

Mean-field approximation:
    Q_i(y) approximates P(y_i = y | x). Iterative updates perform message
    passing, compatibility transformation, and unary addition. When these
    steps are unrolled for T iterations, CRF inference becomes a differentiable
    recurrent module.

Complexity:
    True dense CRF filtering can be O(NC) with permutohedral lattice filters.
    This educational implementation uses differentiable local Gaussian-like
    smoothing with average pooling, O(THWCk^2), which is simple and portable.

Advantages:
    Keeps a graphical-model refinement idea while remaining trainable end to
    end with CNN unaries.

Disadvantages:
    This is an approximation of fully connected dense CRF filtering, not a
    highly optimized production dense-CRF implementation.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from project.config import CONFIG


class ResNet18Unary(nn.Module):
    """ResNet18 encoder that outputs per-pixel unary logits."""

    def __init__(self, num_classes: int = CONFIG.num_classes, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.head = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        logits = self.head(x)
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)


class MeanFieldCRFLayer(nn.Module):
    """Differentiable mean-field CRF refinement layer."""

    def __init__(
        self,
        num_classes: int = CONFIG.num_classes,
        iterations: int = 5,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.iterations = iterations
        self.kernel_size = kernel_size
        self.compatibility = nn.Conv2d(num_classes, num_classes, kernel_size=1, bias=False)
        nn.init.eye_(self.compatibility.weight.squeeze(-1).squeeze(-1))

    def forward(self, unary_logits: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return refined logits and intermediate mean-field distributions."""

        updates: list[torch.Tensor] = []
        q = F.softmax(unary_logits, dim=1)
        padding = self.kernel_size // 2

        for _ in range(self.iterations):
            # Message passing: nearby pixels send class probabilities.
            pairwise_message = F.avg_pool2d(q, kernel_size=self.kernel_size, stride=1, padding=padding)
            # Compatibility transform learns which labels should suppress or reinforce each other.
            compatibility = self.compatibility(pairwise_message)
            refined_logits = unary_logits - compatibility
            q = F.softmax(refined_logits, dim=1)
            updates.append(q)

        return refined_logits, updates


class CRFRNN(nn.Module):
    """CNN unary network followed by unrolled CRF mean-field inference."""

    def __init__(
        self,
        num_classes: int = CONFIG.num_classes,
        mean_field_iterations: int = 5,
        pretrained_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.unary = ResNet18Unary(num_classes=num_classes, pretrained=pretrained_backbone)
        self.crf = MeanFieldCRFLayer(num_classes=num_classes, iterations=mean_field_iterations)

    def forward(self, x: torch.Tensor, return_updates: bool = False):
        unary_logits = self.unary(x)
        refined_logits, updates = self.crf(unary_logits)
        if return_updates:
            return refined_logits, unary_logits, updates
        return refined_logits

