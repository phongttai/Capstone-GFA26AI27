from __future__ import annotations

from pathlib import Path

import torch

from detection import registry
from detection.context import RunContext
from shared.run import get_logger, open_run_dir


def openvino_fp16(pt: Path, imgsz: int) -> Path:
    import shutil
    from ultralytics import YOLO

    pt = Path(pt)
    out = pt.parent / f"{pt.stem}_fp16_openvino_model"
    if out.is_dir():
        return out
    tmp = pt.parent / "_fp16_export"
    tmp.mkdir(exist_ok=True)
    shutil.copy2(pt, tmp / pt.name)
    res = Path(YOLO(str(tmp / pt.name)).export(format="openvino", half=True, imgsz=imgsz))
    shutil.move(str(res), str(out))
    shutil.rmtree(tmp)
    return out


def openvino_int8(pt: Path, imgsz: int, data: str, split: str = "train") -> Path:
    from ultralytics import YOLO

    pt = Path(pt)
    out = pt.parent / f"{pt.stem}_int8_openvino_model"
    if out.is_dir():
        return out
    return Path(
        YOLO(str(pt)).export(format="openvino", int8=True, data=str(data), split=split, imgsz=imgsz)
    )


def export_run(
    run: str | Path, fmt: str = "onnx", imgsz: int | None = None, half: bool = False
) -> Path:
    run_dir, cfg = open_run_dir(run)
    kind, ctx = cfg["experiment"]["model"], RunContext(cfg, run_dir, get_logger())
    if kind == "yolo26":
        from detection.models.yolo26 import best_weights, load_yolo

        return Path(
            load_yolo(ctx.given_checkpoint or str(best_weights(run_dir))).export(
                format=fmt, imgsz=imgsz or cfg["train"]["imgsz"], half=half
            )
        )
    if kind == "faster_rcnn" and fmt == "onnx":
        model = registry.model(kind).load_predictor(ctx).model.cpu().eval()
        size, out = imgsz or cfg["model"]["max_size"], run_dir / "export" / "faster_rcnn.onnx"
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            model,
            ([torch.rand(3, size, size)],),
            str(out),
            opset_version=17,
            input_names=["image"],
            output_names=["boxes", "labels", "scores"],
            dynamic_axes={"image": {1: "height", 2: "width"}},
        )
        return out
    raise NotImplementedError(f"export of {kind} to {fmt} is not wired; use the PyTorch model")
