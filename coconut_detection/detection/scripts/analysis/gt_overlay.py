import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.entry import enter_project  # noqa: E402

enter_project()

from PIL import Image, ImageDraw

run, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
n = int(sys.argv[4]) if len(sys.argv) > 4 else 10
out.mkdir(parents=True, exist_ok=True)
figs = sorted(
    f.name for f in (run / "figures/val_largest_count_errors").iterdir() if "thai" not in f.name
)[:n]
for f in figs:
    stem = f.split("_", 1)[1].rsplit(".", 1)[0]
    group = "_".join(stem.split("_")[1:3])
    img = Image.open(next((root / "images/val" / group).glob(stem + ".*"))).convert("RGB")
    W, H = img.size
    d = ImageDraw.Draw(img)
    rows = [
        r.split()
        for r in (root / "labels/val" / group / f"{stem}.txt").read_text().splitlines()
        if r.strip()
    ]
    for _, x, y, w, h in ([float(v) for v in r] for r in rows):
        d.rectangle(
            [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H],
            outline=(255, 0, 255),
            width=max(2, W // 600),
        )
    d.rectangle([0, 0, 420, 40], fill=(0, 0, 0))
    d.text((8, 10), f"{stem}  GT={len(rows)}", fill=(255, 255, 255))
    img.save(out / f"{f[:3]}_{stem}_GT.jpg", quality=85)
    print(f[:3], stem, len(rows))
