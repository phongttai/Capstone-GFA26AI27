import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from shared.config import load_config, resolve_path  # noqa: E402

CONFIG = "detection/configs/deployment/video_pipeline.yaml"


class GradCAM:
    def __init__(self, run: Path, imgsz: int):
        from ultralytics import YOLO
        from classification.models.yolo26_cls import best_weights

        self.model = YOLO(str(best_weights(run))).model.float().eval()
        self.names = [self.model.names[i] for i in sorted(self.model.names)]
        thr = json.loads((run / "metrics_threshold.json").read_text(encoding="utf-8"))["threshold"]
        self.pos, self.thr, self.imgsz = thr["positive_class_index"], thr["threshold"], imgsz
        head, self.store = self.model.model[-1], {}
        head.conv.register_forward_hook(lambda m, i, o: self.store.update(act=o))
        head.linear.register_forward_hook(lambda m, i, o: self.store.update(logits=o))

    def __call__(self, img: Image.Image) -> tuple[np.ndarray, float, np.ndarray]:
        rgb = np.array(img.convert("RGB"))
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).requires_grad_(True)
        self.model.zero_grad()
        self.model(x)
        act, logits = self.store["act"], self.store["logits"]
        p_pos = float(logits.softmax(1)[0, self.pos])
        cls = self.pos if p_pos >= self.thr else 1 - self.pos
        (grad,) = torch.autograd.grad(logits[0, cls], act)
        cam = torch.relu((grad.mean((2, 3), keepdim=True) * act).sum(1))[0].detach().numpy()
        cam = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        return cam / cam.max() if cam.max() > 0 else cam, p_pos, rgb

    def label(self, p_pos: float) -> str:
        return self.names[self.pos if p_pos >= self.thr else 1 - self.pos]


def overlay(rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    return np.uint8(0.55 * rgb + 0.45 * heat)


def leaf_items(data: Path, split: str, n: int, seed: int) -> list[dict]:
    files = sorted((data / split).glob("*/*"))
    random.Random(seed).shuffle(files)
    per = {}
    for f in files:
        per.setdefault(f.parent.name, [])
        if len(per[f.parent.name]) < n // 2:
            per[f.parent.name].append(f)
    return [
        {
            "img": Image.open(f).convert("RGB"),
            "title": f"{f.name}\nthật: {f.parent.name}",
            "true": f.parent.name,
            "src": str(f),
        }
        for fs in per.values()
        for f in fs
    ]


def video_items(video_run: Path, pad: float, imgsz: int, n: int) -> list[dict]:
    summ = json.loads((video_run / "summary.json").read_text(encoding="utf-8"))
    cls = pd.read_csv(video_run / "classifications.csv")
    tr = pd.read_csv(video_run / "tracks.csv")
    tr = tr[tr.keyframe == 1]
    df = cls.merge(tr, on=["frame", "track_id"])
    many = (
        df.groupby("track_id").frame.transform("count") >= 2
    )
    df = pd.concat([df[many].sort_values(["track_id", "frame"]), df[~many]]).head(
        n
    )
    cap, out = cv2.VideoCapture(summ["video"]), []
    for r in df.itertuples():
        cap.set(cv2.CAP_PROP_POS_FRAMES, r.frame - 1)
        ok, bgr = cap.read()
        if not ok:
            continue
        h, w = bgr.shape[:2]
        px, py = (r.x2 - r.x1) * pad, (r.y2 - r.y1) * pad
        a, b, c, d = (
            int(max(0, r.x1 - px)),
            int(max(0, r.y1 - py)),
            int(min(w, r.x2 + px)),
            int(min(h, r.y2 + py)),
        )
        crop = Image.fromarray(np.ascontiguousarray(bgr[b:d, a:c, ::-1])).resize((imgsz, imgsz))
        out.append(
            {
                "img": crop,
                "title": f"cây {r.track_id}, khung {r.frame}",
                "p_app": r.p_healthy,
                "src": f"{summ['video']}#frame={r.frame},track={r.track_id}",
            }
        )
    cap.release()
    return out


def grid(cam: GradCAM, items: list[dict], display: dict, path: Path, title: str) -> list[dict]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 4
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 2 * 2.1, rows * 2.5), squeeze=False)
    recs = []
    for ax in axes.flat:
        ax.axis("off")
    for i, it in enumerate(items):
        heat, p, rgb = cam(it["img"])
        lab = cam.label(p)
        ok = "" if "true" not in it else (" ✓" if lab == it["true"] else " ✗")
        a0, a1 = axes[i // cols, (i % cols) * 2], axes[i // cols, (i % cols) * 2 + 1]
        a0.imshow(rgb)
        a0.set_title(it["title"], fontsize=7)
        a1.imshow(overlay(rgb, heat))
        a1.set_title(f"{display.get(lab, lab)}{ok}\nP({cam.names[cam.pos]})={p:.2f}", fontsize=7)
        recs.append(
            {
                "set": path.stem,
                "src": it["src"],
                "true": it.get("true", ""),
                "pred": lab,
                f"p_{cam.names[cam.pos]}": round(p, 4),
                "p_app_int8": it.get("p_app", ""),
            }
        )
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("->", path)
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument(
        "--video_run",
        default=None,
        help="near-mode output folder (default: newest *_near in out_dir)",
    )
    ap.add_argument("--leaf_split", default="test")
    ap.add_argument("--n", type=int, default=16, help="images per set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/analysis/gradcam")
    a = ap.parse_args()
    cfg = load_config(a.config)
    c = cfg["classifier"]
    cam = GradCAM(resolve_path(c["run"]), c["imgsz"])
    out = resolve_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    disp = c.get("display") or {}
    recs = grid(
        cam,
        leaf_items(resolve_path(c["int8_calib_data"]), a.leaf_split, a.n, a.seed),
        disp,
        out / "gradcam_leaf.png",
        f"Grad-CAM YOLO26n-cls - ảnh lá tập {a.leaf_split} (loại ảnh lúc train)",
    )
    runs = sorted(resolve_path(cfg["out_dir"]).glob("*_near"), key=lambda p: p.stat().st_mtime)
    vr = Path(a.video_run) if a.video_run else (runs[-1] if runs else None)
    if vr and (vr / "classifications.csv").exists():
        recs += grid(
            cam,
            video_items(vr, c["pad"], c["imgsz"], a.n),
            disp,
            out / "gradcam_video.png",
            f"Grad-CAM YOLO26n-cls - crop tán cây từ video ({vr.name})",
        )
    pd.DataFrame(recs).to_csv(out / "gradcam.csv", index=False, encoding="utf-8-sig")
    print("->", out / "gradcam.csv")


if __name__ == "__main__":
    main()
