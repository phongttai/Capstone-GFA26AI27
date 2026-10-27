"""Model export for deployment. YOLO26: Ultralytics' exporter (onnx, engine = TensorRT, openvino, tflite ...;
available formats depend on the installed toolchain). Faster R-CNN: torch.onnx (opset 17). Re-benchmark the exported
model on the target device and check its accuracy against the PyTorch model on val before use."""
from __future__ import annotations

from pathlib import Path

import torch

from detection import registry
from detection.context import RunContext
from shared.run import get_logger, open_run_dir


def export_run(run: str | Path, fmt: str = "onnx", imgsz: int | None = None, half: bool = False) -> Path:
    run_dir, cfg = open_run_dir(run)
    kind, ctx = cfg["experiment"]["model"], RunContext(cfg, run_dir, get_logger())
    if kind == "yolo26":
        from detection.models.yolo26 import best_weights, load_yolo
        return Path(load_yolo(ctx.given_checkpoint or str(best_weights(run_dir))).export(
            format=fmt, imgsz=imgsz or cfg["train"]["imgsz"], half=half))
    if kind == "faster_rcnn" and fmt == "onnx":
        model = registry.model(kind).load_predictor(ctx).model.cpu().eval()
        size, out = imgsz or cfg["model"]["max_size"], run_dir / "export" / "faster_rcnn.onnx"
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(model, ([torch.rand(3, size, size)],), str(out), opset_version=17, input_names=["image"],
                          output_names=["boxes", "labels", "scores"], dynamic_axes={"image": {1: "height", 2: "width"}})
        return out
    raise NotImplementedError(f"export of {kind} to {fmt} is not wired; use the PyTorch model")
