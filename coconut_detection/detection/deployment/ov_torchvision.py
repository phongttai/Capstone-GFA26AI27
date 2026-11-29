from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch


def _kind(net) -> str:
    return "faster_rcnn" if hasattr(net, "rpn") else "retinanet"


class _Dense(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net, self.kind = net, _kind(net)

    def forward(self, x):
        feats = list(self.net.backbone(x).values())
        if self.kind == "faster_rcnn":
            obj, dl = self.net.rpn.head(feats)
            return (*feats, *obj, *dl)
        h = self.net.head(feats)
        return (*feats, h["cls_logits"], h["bbox_regression"])


def dense_input(net, rgb: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255)
    with torch.no_grad():
        return net.transform([x])[0].tensors.numpy()


def export(
    net, out: Path, calib: list | None = None, to_input=None, box_calib: list | None = None
) -> Path:
    import openvino as ov

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    net = net.eval().cpu()
    ex = torch.from_numpy(to_input(calib[0])) if calib else torch.rand(1, 3, 800, 800)
    with torch.no_grad():
        dense = ov.convert_model(_Dense(net), example_input=ex, input=[(1, 3, -1, -1)])
    parts = {"dense": (dense, calib, to_input)}
    if _kind(net) == "faster_rcnn":
        with torch.no_grad():
            bh = ov.convert_model(
                net.roi_heads.box_head,
                example_input=torch.rand(8, 256, 7, 7),
                input=[(-1, 256, 7, 7)],
            )
        parts["box_head"] = (bh, box_calib, lambda it: box_head_inputs(net, to_input(it)))
    for name, (m, data, fn) in parts.items():
        if data:
            import nncf

            m = nncf.quantize(m, nncf.Dataset(data, fn), subset_size=len(data))
        ov.save_model(m, str(out / f"{name}.xml"))
    return out


def box_head_inputs(net, dense_x: np.ndarray, max_rows: int = 1000) -> np.ndarray:
    x = torch.from_numpy(dense_x)
    with torch.no_grad():
        feats = net.backbone(x)
        il = type("I", (), {"tensors": x, "image_sizes": [tuple(x.shape[-2:])]})()
        props, _ = net.rpn(il, feats)
        return net.roi_heads.box_roi_pool(feats, props, il.image_sizes)[:max_rows].numpy()


class _Compiled:

    def __init__(self, xml: Path, config: dict):
        import openvino as ov

        self.core, self.xml, self.config, self.cache = ov.Core(), str(xml), config, {}

    def __call__(self, x: np.ndarray) -> list[np.ndarray]:
        key = tuple(x.shape) if x.ndim == 4 and x.shape[0] == 1 else ("rows", x.shape[0] > 0)
        c = self.cache.get(key)
        if c is None:
            m = self.core.read_model(self.xml)
            if key[0] != "rows":
                m.reshape({m.inputs[0]: list(x.shape)})
            c = self.cache[key] = self.core.compile_model(m, "CPU", self.config)
        r = c(x)
        return [r[o] for o in c.outputs]


class _CachedHead(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.value = None

    def forward(self, feats):
        return self.value


class _OVBoxHead(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        if x.shape[0] == 0:
            return x.new_zeros((0, 1024))
        return torch.from_numpy(self.model(x.numpy().astype(np.float32))[0])


class _OVBackbone(torch.nn.Module):

    def __init__(self, dense, out_channels: int, kind: str, head: _CachedHead):
        super().__init__()
        self.dense, self.out_channels, self.kind, self.head = dense, out_channels, kind, head

    def forward(self, x):
        r = [torch.from_numpy(a) for a in self.dense(x.numpy())]
        feats = OrderedDict((str(i), r[i]) for i in range(5))
        if self.kind == "faster_rcnn":
            self.head.value = (r[5:10], r[10:15])
        else:
            self.head.value = {"cls_logits": r[5], "bbox_regression": r[6]}
        return feats


def attach(net, folder: str | Path, threads: int | None = None, hint: str = "LATENCY"):
    folder = Path(folder)
    cfg = {"PERFORMANCE_HINT": hint}
    if threads:
        cfg["INFERENCE_NUM_THREADS"] = int(threads)
    kind, head = _kind(net), _CachedHead()
    net.eval().cpu()
    net.backbone = _OVBackbone(
        _Compiled(folder / "dense.xml", cfg), net.backbone.out_channels, kind, head
    )
    if kind == "faster_rcnn":
        net.rpn.head = head
        net.roi_heads.box_head = _OVBoxHead(_Compiled(folder / "box_head.xml", cfg))
    else:
        net.head.forward = head.forward
    return net
