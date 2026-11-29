from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models

ARCHS = {
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1, 2),
    "efficientnet_v2_s": (
        models.efficientnet_v2_s,
        models.EfficientNet_V2_S_Weights.IMAGENET1K_V1,
        1,
    ),
}


def build(n_classes: int, pretrained: bool = True, arch: str = "convnext_tiny") -> nn.Module:
    fn, weights, head = ARCHS[arch]
    m = fn(weights=weights if pretrained else None)
    m.classifier[head] = nn.Linear(m.classifier[head].in_features, n_classes)
    return m


def backbone(m: nn.Module) -> nn.Module:
    return m.features


def final_weights(run_dir: Path) -> Path:
    return Path(run_dir) / "final.pt"


def load(
    run_dir: Path, n_classes: int, checkpoint: str | None = None, arch: str = "convnext_tiny"
) -> nn.Module:
    model = build(n_classes, pretrained=False, arch=arch)
    model.load_state_dict(
        torch.load(checkpoint or final_weights(run_dir), map_location="cpu", weights_only=False)[
            "model"
        ]
    )
    return model
