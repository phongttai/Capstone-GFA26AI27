"""Grad-CAM for an Ultralytics YOLO classification model, whole image or sliding-window scan."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch


class YoloClsGradCAM:
    """Grad-CAM on the last conv of the Classify head (input: RGB uint8, pixels / 255)."""

    def __init__(self, weights: str | Path):
        from ultralytics import YOLO

        self.model = YOLO(str(weights)).model.float().eval()
        self.names = [self.model.names[i] for i in sorted(self.model.names)]
        head, self.store = self.model.model[-1], {}
        head.conv.register_forward_hook(lambda m, i, o: self.store.update(act=o))
        head.linear.register_forward_hook(lambda m, i, o: self.store.update(logits=o))

    def __call__(self, rgb: np.ndarray, target: str) -> tuple[np.ndarray, dict[str, float]]:
        """Return the raw (not normalised) CAM at the input size and the class probabilities."""
        x = torch.from_numpy(np.array(rgb, dtype=np.uint8)).permute(2, 0, 1)[None].float().div(255)
        with torch.enable_grad():
            x.requires_grad_(True)
            self.model.zero_grad(set_to_none=True)
            self.model(x)
            act, logits = self.store["act"], self.store["logits"]
            (grad,) = torch.autograd.grad(logits[0, self.names.index(target)], act)
        cam = torch.relu((grad.mean((2, 3), keepdim=True) * act).sum(1))[0].detach().numpy()
        cam = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        probs = logits.softmax(1)[0].detach().numpy()
        return cam, {n: float(p) for n, p in zip(self.names, probs)}


def window_starts(length: int, win: int, stride: int) -> list[int]:
    last = max(length - win, 0)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def scan_grid(h: int, w: int, win: int, overlap: float) -> tuple[int, list[int], list[int]]:
    """Window size (clipped to the image) and the top-left x / y of every window."""
    win = min(win, h, w)
    stride = max(1, round(win * (1 - overlap)))
    return win, window_starts(w, win, stride), window_starts(h, win, stride)


def scan(
    cam: YoloClsGradCAM, rgb: np.ndarray, win: int, overlap: float, imgsz: int, target: str
) -> tuple[np.ndarray, list[dict]]:
    """Slide a win x win window over the full-resolution image; each window is resized to imgsz.

    Returns the CAM for `target` averaged over overlapping windows (one scale for the whole image,
    normalised to 0-1) and the per-window probabilities.
    """
    h, w = rgb.shape[:2]
    win, xs, ys = scan_grid(h, w, win, overlap)
    acc = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    windows = []
    for y in ys:
        for x in xs:
            tile = rgb[y : y + win, x : x + win]
            if win != imgsz:
                tile = cv2.resize(tile, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
            c, probs = cam(tile, target)
            acc[y : y + win, x : x + win] += cv2.resize(c, (win, win))
            cnt[y : y + win, x : x + win] += 1
            windows.append({"x": x, "y": y, "size": win, **{f"p_{k}": v for k, v in probs.items()}})
    heat = acc / np.maximum(cnt, 1)
    return (heat / heat.max() if heat.max() > 0 else heat), windows


def overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """Blend a 0-1 heat map (JET) onto an RGB image; opacity follows the heat so cold areas stay clear."""
    heat = np.clip(heat, 0, 1)
    colored = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)[:, :, ::-1]
    a = (alpha * heat)[..., None]
    return np.uint8((1 - a) * rgb + a * colored)
