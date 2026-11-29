import argparse
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.entry import enter_project  # noqa: E402

enter_project()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from classification.evaluation.fair import metrics  # noqa: E402
from classification.models.convnext import build  # noqa: E402
from classification.preprocessing.images import input_transform  # noqa: E402
from shared.config import resolve_path  # noqa: E402


def files_of(data: Path, split: str) -> list[tuple[str, str]]:
    return [(c, str(f)) for c in ("diseased", "healthy") for f in sorted((data / split / c).iterdir())]


def load_tv(run: Path):
    cfg = yaml.safe_load(open(run / "config.yaml", encoding="utf-8"))
    ck = torch.load(run / "final.pt", map_location="cpu", weights_only=False)
    arch = cfg["model"].get("arch", "convnext_tiny")
    m = build(len(ck["classes"]), False, arch)
    m.load_state_dict(ck["model"])
    return m.eval(), arch, ck["classes"].index("healthy")


def int8(m, imgsz: int, data: Path, out: Path, n: int, tf):
    import nncf
    import openvino as ov

    xml = out / "model_int8.xml"
    if not xml.exists():
        train = [f for _, f in files_of(data, "train")]
        calib = random.Random(0).sample(train, min(n, len(train)))
        ovm = ov.convert_model(m, example_input=torch.zeros(1, 3, imgsz, imgsz))
        q = nncf.quantize(
            ovm,
            nncf.Dataset(calib, lambda f: tf(Image.open(f).convert("RGB"))[None].numpy()),
            subset_size=len(calib),
        )
        out.mkdir(parents=True, exist_ok=True)
        ov.save_model(q, str(xml))
    return xml


def compile_ov(xml, threads=None):
    import openvino as ov

    cfg = {"PERFORMANCE_HINT": "LATENCY"}
    if threads:
        cfg["INFERENCE_NUM_THREADS"] = threads
    return ov.Core().compile_model(str(xml), "CPU", cfg)


def probs(fn, files, tf, h) -> tuple[np.ndarray, float]:
    fn(tf(Image.open(files[0]).convert("RGB"))[None])
    out, t = [], time.perf_counter()
    for f in files:
        z = np.asarray(fn(tf(Image.open(f).convert("RGB"))[None]), np.float64)[0]
        e = np.exp(z - z.max())
        out.append(float(e[h] / e.sum()))
    return np.array(out), (time.perf_counter() - t) / len(files) * 1e3


def model_only(xml, imgsz, threads, n=50) -> float:
    c = compile_ov(xml, threads)
    x = np.random.default_rng(0).standard_normal((1, 3, imgsz, imgsz)).astype(np.float32)
    for _ in range(10):
        c(x)
    t = []
    for _ in range(n):
        s = time.perf_counter()
        c(x)
        t.append(time.perf_counter() - s)
    return float(np.median(t) * 1e3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--yolo_int8", required=True, help="YOLO26n-cls *_int8_openvino_model folder (quantize_cls.py)")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--data", default="data/leaf_v4/sq1024_from_orig")
    ap.add_argument("--calib", type=int, default=300)
    ap.add_argument("--out", default="outputs/deploy/cls_tv_int8")
    a = ap.parse_args()
    data, out = resolve_path(a.data), resolve_path(a.out)
    tf = input_transform({"image_size": a.imgsz})
    items = [(s, c, f) for s in ("val", "test") for c, f in files_of(data, s)]
    files = [f for *_, f in items]
    rows, xmls = [], {"yolo26n_cls": next(resolve_path(a.yolo_int8).glob("*.xml"))}
    for run in map(resolve_path, a.runs):
        m, arch, h = load_tv(run)
        xml = xmls[arch] = int8(m, a.imgsz, data, out / arch, a.calib, tf)
        with torch.no_grad():
            p32, ms32 = probs(lambda x: m(x).numpy(), files, tf, h)
        c = compile_ov(xml)
        p8, ms8 = probs(lambda x: c(x.numpy())[0], files, tf, h)
        d = pd.DataFrame(items, columns=["split", "label", "file"]).assign(p_pytorch=p32, p_int8=p8)
        d.to_csv(out / arch / "probs.csv", index=False)
        for s, g in d.groupby("split"):
            y = (g.label == "healthy").astype(int).to_numpy()
            for name, col, ms in (("pytorch_fp32", "p_pytorch", ms32), ("openvino_int8", "p_int8", ms8)):
                rows.append(dict(arch=arch, split=s, model=name, ms_per_image=round(ms, 1), **metrics(y, g[col].to_numpy(), 0.5)))
            rows[-1]["decisions_changed"] = int(((g.p_pytorch >= 0.5) != (g.p_int8 >= 0.5)).sum())
            rows[-1]["max_abs_dP"] = float((g.p_pytorch - g.p_int8).abs().max())
        print(arch, "done", flush=True)
    r = pd.DataFrame(rows).round(4)
    r.to_csv(out / "int8_check.csv", index=False)
    print(r[["arch", "split", "model", "ms_per_image", "macro_F1", "F1_h", "ROC_AUC", "PR_AUC_h", "decisions_changed", "max_abs_dP"]].to_string())
    lat = [
        dict(model=k, imgsz=a.imgsz, threads=t or "all", median_ms=round(model_only(x, a.imgsz, t), 1),
             size_mb=round(Path(x).with_suffix(".bin").stat().st_size / 2**20, 1))
        for k, x in xmls.items()
        for t in (None, 2)
    ]
    pd.DataFrame(lat).to_csv(out / "latency_model_only.csv", index=False)
    print(pd.DataFrame(lat).to_string(index=False))


if __name__ == "__main__":
    main()
