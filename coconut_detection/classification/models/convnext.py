"""Classification baseline: ConvNeXt-Tiny (Liu et al., CVPR 2022), the best model of the Richter & Kim 2025
benchmark (Sci. Rep. 15:18973: mean fine-tuned accuracy 88.80 % over 18 datasets, rank 1; docs/baseline_decision.md).
torchvision ConvNeXt_Tiny_Weights.IMAGENET1K_V1 (82.52 % ImageNet top-1 in torchvision). The head is one new linear
layer after ConvNeXt's own LayerNorm + pooling (the paper's head is not specified in text: our assumption)."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models

WEIGHTS = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1


def build(n_classes: int, pretrained: bool = True) -> nn.Module:
    m = models.convnext_tiny(weights=WEIGHTS if pretrained else None)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_classes)
    return m


def backbone(m: nn.Module) -> nn.Module:
    return m.features


def final_weights(run_dir: Path) -> Path:
    return Path(run_dir) / "final.pt"


def load(run_dir: Path, n_classes: int, checkpoint: str | None = None) -> nn.Module:
    model = build(n_classes, pretrained=False)
    model.load_state_dict(torch.load(checkpoint or final_weights(run_dir), map_location="cpu", weights_only=False)["model"])
    return model
