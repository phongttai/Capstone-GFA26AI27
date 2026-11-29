import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.entry import enter_project  # noqa: E402

enter_project()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from classification.evaluation.fair import metrics  # noqa: E402
from shared.config import resolve_path  # noqa: E402


def probs(model, files, imgsz, device):
    h = [i for i, n in model.names.items() if n == "healthy"][0]
    out, t = [], time.perf_counter()
    for f in files:
        out.append(
            float(model.predict(f, imgsz=imgsz, device=device, verbose=False)[0].probs.data[h])
        )
    return np.array(out), (time.perf_counter() - t) / len(files) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--weights", default="last.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument(
        "--data", required=True, help="<split>/<class>/<image>, square images as in training"
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ultralytics import YOLO

    from detection.deployment.export import openvino_int8

    pt = resolve_path(a.run) / "ultralytics" / "weights" / a.weights
    data, out = resolve_path(a.data), resolve_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ov = openvino_int8(pt, a.imgsz, str(data), split="train")
    items = [
        (s, c, str(f))
        for s in ("val", "test")
        for c in ("diseased", "healthy")
        for f in sorted((data / s / c).iterdir())
    ]
    files = [f for *_, f in items]
    p32, ms32 = probs(YOLO(str(pt), task="classify"), files, a.imgsz, "cpu")
    p8, ms8 = probs(YOLO(str(ov), task="classify"), files, a.imgsz, "intel:cpu")
    d = pd.DataFrame(items, columns=["split", "label", "file"]).assign(p_pytorch=p32, p_int8=p8)
    d.to_csv(out / "probs.csv", index=False)
    rows = []
    for s, g in d.groupby("split"):
        y = (g.label == "healthy").astype(int).to_numpy()
        for name, col, ms in (
            ("pytorch_fp32", "p_pytorch", ms32),
            ("openvino_int8", "p_int8", ms8),
        ):
            rows.append(
                dict(
                    split=s,
                    model=name,
                    ms_per_image=round(ms, 1),
                    **metrics(y, g[col].to_numpy(), 0.5),
                )
            )
        rows[-1]["decisions_changed"] = int(((g.p_pytorch >= 0.5) != (g.p_int8 >= 0.5)).sum())
        rows[-1]["max_abs_dP"] = float((g.p_pytorch - g.p_int8).abs().max())
    r = pd.DataFrame(rows).round(4)
    r.to_csv(out / "int8_check.csv", index=False)
    print(
        r[
            [
                "split",
                "model",
                "ms_per_image",
                "macro_F1",
                "F1_h",
                "ROC_AUC",
                "PR_AUC_h",
                "decisions_changed",
                "max_abs_dP",
            ]
        ].to_string()
    )
    print(f"INT8 -> {ov}")


if __name__ == "__main__":
    main()
