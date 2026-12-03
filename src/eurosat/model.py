"""Models: ImageNet-pretrained ResNet-18 (transfer learning) and a small CNN trained from scratch."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models


class SmallCNN(nn.Module):
    """Baseline trained from scratch, to measure how much ImageNet pretraining actually buys."""

    def __init__(self, num_classes: int = 10):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name: str = "resnet18", num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    if name == "smallcnn":
        return SmallCNN(num_classes)
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=weights)
        # 64x64 tiles are tiny: the ImageNet stem (7x7 stride-2 conv + maxpool) shrinks them to 16x16
        # before the first residual block. Keep the stride-2 conv but drop the maxpool to retain detail.
        m.maxpool = nn.Identity()
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(f"Unknown model {name!r}")


def gradcam_target_layer(model: nn.Module) -> nn.Module:
    if isinstance(model, SmallCNN):
        return model.features[-1]
    return model.layer4[-1]
