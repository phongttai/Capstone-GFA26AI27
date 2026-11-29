import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageOps, ImageFilter

SIZES = (512, 768, 1024)
K = ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128)


def lap_var(im):
    return float(np.asarray(im.convert("L").filter(K), dtype=np.float32).var())


def one(args):
    split, label, path = args
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    W, H = im.size
    s = min(W, H) // 3
    box = (W // 2 - s // 2, H // 2 - s // 2, W // 2 + s // 2, H // 2 + s // 2)
    ref = lap_var(im.crop(box))
    row = dict(
        split=split,
        label=label,
        file=path.name,
        source="roboflow" if path.name.startswith("rf_") else "old",
        orig=f"{W}x{H}",
        W=W,
        H=H,
    )
    for S in SIZES:
        sm = im.resize((S, S), Image.BILINEAR)
        b = (
            round(box[0] * S / W),
            round(box[1] * S / H),
            round(box[2] * S / W),
            round(box[3] * S / H),
        )
        back = sm.crop(b).resize((s, s), Image.BILINEAR)
        row[f"scale_w_{S}"] = round(W / S, 2)
        row[f"scale_h_{S}"] = round(H / S, 2)
        row[f"detail_kept_{S}"] = round(100 * lap_var(back) / ref, 1) if ref > 0 else np.nan
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (s, c, p)
        for s in ("train", "val", "test")
        for c in ("diseased", "healthy")
        for p in sorted((Path(a.data) / s / c).iterdir())
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(one, jobs))
    d = pd.DataFrame(rows)
    d.to_csv(out / "per_image.csv", index=False)
    cols = [f"detail_kept_{S}" for S in SIZES]
    by_res = (
        d.groupby("orig")
        .agg(
            n=("file", "size"),
            **{f"x{S}": (f"scale_w_{S}", "first") for S in SIZES},
            **{c: (c, "median") for c in cols},
        )
        .sort_values("n", ascending=False)
    )
    by_res.to_csv(out / "summary_by_original_size.csv")
    by_split = d.groupby(["split", "label", "source"]).agg(
        n=("file", "size"), **{c: (c, "median") for c in cols}
    )
    by_split.to_csv(out / "summary_by_split_label.csv")
    pd.set_option("display.width", 200)
    print(by_res.to_string())
    print()
    print(by_split.to_string())


if __name__ == "__main__":
    main()
