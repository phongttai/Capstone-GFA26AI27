"""COCO box dataset for the Lightning-trained detectors: torchvision CocoDetection wrapped for transforms v2, so
boxes follow every geometric augmentation. Augmentation = list of torchvision.transforms.v2 classes from the config,
e.g. [{RandomHorizontalFlip: {p: 0.5}}, {RandomPhotometricDistort: {}}]; applied to the train split only."""
from __future__ import annotations

import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.datasets import CocoDetection, wrap_dataset_for_transforms_v2
from torchvision.transforms import v2


def build_transforms(aug: list[dict] | None) -> v2.Compose:
    ops = [getattr(v2, name)(**(kw or {})) for item in (aug or []) for name, kw in item.items()]
    return v2.Compose([v2.ToImage(), *ops, v2.SanitizeBoundingBoxes()])


class CocoBoxes(Dataset):
    """Returns (uint8 image tensor CHW, {"boxes": xyxy, "labels", "image_id"})."""

    def __init__(self, image_root: str, coco_json: str, aug: list[dict] | None = None):
        self.ds = wrap_dataset_for_transforms_v2(CocoDetection(image_root, coco_json),
                                                 target_keys=("boxes", "labels", "image_id"))
        self.tf = build_transforms(aug)

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i):
        img, tg = self.ds[i]
        if "boxes" not in tg:  # image without annotations
            h, w = img.height, img.width
            tg = {**tg, "boxes": tv_tensors.BoundingBoxes(torch.zeros(0, 4), format="XYXY", canvas_size=(h, w)),
                  "labels": torch.zeros(0, dtype=torch.int64)}
        return self.tf(img, tg)


def collate(batch):
    return tuple(zip(*batch))
