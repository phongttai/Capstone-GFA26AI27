from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from shared.config import load_config  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
OUT = Path("outputs/report")
SPLITS = ("train", "val", "test")


def view(g: str) -> str:
    return "near" if g == "thai_lan" else "chinese" if g == "chinese" else "far"


def uav(root: Path) -> dict:
    rows = defaultdict(
        lambda: {"frames": 0, "crowns": [], "side": [], "bytes": 0, "size": Counter()}
    )
    for sp in SPLITS:
        for ln in (root / f"{sp}.txt").read_text(encoding="utf-8-sig").splitlines():
            rel = ln.strip().removeprefix("./")
            if not rel:
                continue
            g = Path(rel).parts[2]
            img = root / rel
            with Image.open(img) as im:
                w, h = im.size
            lab = (root / rel.replace("images/", "labels/", 1)).with_suffix(".txt")
            boxes = [
                list(map(float, x.split()[1:]))
                for x in lab.read_text(encoding="utf-8").splitlines()
                if x.strip()
            ]
            r = rows[(g, sp)]
            r["frames"] += 1
            r["crowns"].append(len(boxes))
            r["side"] += [max(b[2] * w, b[3] * h) for b in boxes]
            r["bytes"] += img.stat().st_size
            r["size"][f"{w}x{h}"] += 1
    return rows


def leaf(root: Path) -> dict:
    out = {}
    for sp in SPLITS:
        for c in sorted(p for p in (root / sp).iterdir() if p.is_dir()):
            files = [f for f in c.iterdir() if f.is_file()]
            sizes = Counter()
            for f in files:
                with Image.open(f) as im:
                    w, h = im.size
                sizes[f"{max(w, h)}x{min(w, h)}"] += 1
            out[(sp, c.name)] = {
                "n": len(files),
                "bytes": sum(f.stat().st_size for f in files),
                "size": sizes,
            }
    return out


def mb(b: int) -> str:
    return f"{b / 2**20:,.0f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dcfg = load_config("detection/configs/base.yaml", [])
    ccfg = load_config("classification/configs/base.yaml", [])
    U, L = uav(Path(dcfg["data"]["root"])), leaf(Path(ccfg["data"]["root"]))
    md = []

    md += [
        "### Bảng A. Dataset UAV theo nhóm ảnh (cả 3 tập)",
        "",
        "| Nhóm | Miền | Độ phân giải | Frame (train/val/test) | Tổng frame | Tổng tán | Tán/frame (TB / trung vị / max) | Cạnh tán trung vị (px) | Dung lượng (MB) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    groups = sorted({g for g, _ in U}, key=lambda g: (view(g), g))
    tot = {"f": 0, "c": 0, "b": 0}
    for g in groups:
        rs = [U[(g, sp)] for sp in SPLITS if (g, sp) in U]
        fr = [U[(g, sp)]["frames"] if (g, sp) in U else 0 for sp in SPLITS]
        cr = sum((r["crowns"] for r in rs), [])
        sd = sum((r["side"] for r in rs), [])
        sizes = Counter()
        for r in rs:
            sizes.update(r["size"])
        res = sizes.most_common(1)[0][0] + (" (khác nhau)" if len(sizes) > 3 else "")
        b = sum(r["bytes"] for r in rs)
        tot["f"] += sum(fr)
        tot["c"] += sum(cr)
        tot["b"] += b
        md.append(
            f"| {g} | {view(g)} | {res} | {fr[0]}/{fr[1]}/{fr[2]} | {sum(fr)} | {sum(cr):,} | "
            f"{np.mean(cr):.1f} / {np.median(cr):.0f} / {max(cr)} | {np.median(sd):.0f} | {mb(b)} |"
        )
    md += [
        f"| **Tổng** | | | | **{tot['f']:,}** | **{tot['c']:,}** | {tot['c'] / tot['f']:.1f} | | **{mb(tot['b'])}** |",
        "",
    ]

    md += [
        "### Bảng B. Dataset UAV theo tập và miền (frame / tán)",
        "",
        "| Tập | near (thai_lan) | far (youtube_1) | chinese | Tổng frame | Tổng tán | Tỉ lệ near:far (frame) | Tỉ lệ near:far (tán) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    per = {}
    for sp in SPLITS:
        f, c = Counter(), Counter()
        for (g, s), r in U.items():
            if s == sp:
                f[view(g)] += r["frames"]
                c[view(g)] += sum(r["crowns"])
        per[sp] = (f, c)
        ratio = lambda d: f"{d['near'] / d['far']:.2f} : 1" if d["far"] else "-"
        md.append(
            f"| {sp} | {f['near']} / {c['near']:,} | {f['far']} / {c['far']:,} | {f['chinese']} / {c['chinese']:,} | "
            f"{sum(f.values())} | {sum(c.values()):,} | {ratio(f)} | {ratio(c)} |"
        )
    md.append("")

    md += [
        "### Bảng C. Kích thước tán (cạnh lớn của box, pixel ảnh gốc)",
        "",
        "| Miền | Số tán | p10 | trung vị | p90 | max |",
        "|---|---|---|---|---|---|",
    ]
    sides = defaultdict(list)
    for (g, _), r in U.items():
        sides[view(g)] += r["side"]
    for v in ("near", "far", "chinese"):
        a = np.array(sides[v])
        md.append(
            f"| {v} | {len(a):,} | {np.percentile(a, 10):.0f} | {np.median(a):.0f} | {np.percentile(a, 90):.0f} | {a.max():.0f} |"
        )
    md.append("")

    md += [
        "### Bảng D. Dataset lá dừa (v2_2)",
        "",
        "| Tập | diseased | healthy | Tổng | % diseased | Tỉ lệ diseased:healthy | Dung lượng (MB) |",
        "|---|---|---|---|---|---|---|",
    ]
    for sp in SPLITS:
        d, h = L[(sp, "diseased")]["n"], L[(sp, "healthy")]["n"]
        b = L[(sp, "diseased")]["bytes"] + L[(sp, "healthy")]["bytes"]
        md.append(f"| {sp} | {d} | {h} | {d + h} | {d / (d + h):.1%} | {d / h:.2f} : 1 | {mb(b)} |")
    td = sum(L[(sp, "diseased")]["n"] for sp in SPLITS)
    th = sum(L[(sp, "healthy")]["n"] for sp in SPLITS)
    md += [
        f"| **Tổng** | {td} | {th} | {td + th} | {td / (td + th):.1%} | {td / th:.2f} : 1 | "
        f"{mb(sum(v['bytes'] for v in L.values()))} |",
        "",
    ]
    rs = Counter()
    for v in L.values():
        rs.update(v["size"])
    md += ["Độ phân giải ảnh lá: " + ", ".join(f"{k} ({n})" for k, n in rs.most_common(6)), ""]

    f_tr, c_tr = per["train"]
    near_tiles, far_tiles, ch = (
        882 * 6,
        2312,
        150,
    )
    md += [
        "### Bảng E. Xử lý mất cân bằng trên tập train (val/test không đổi)",
        "",
        "| Bước | near | far | chinese | near:far |",
        "|---|---|---|---|---|",
        f"| Ảnh gốc (frame) | {f_tr['near']} | {f_tr['far']} | {f_tr['chinese']} | {f_tr['near'] / f_tr['far']:.2f} : 1 |",
        f"| Sau cắt tile SAHI (YOLO26 V2) | {near_tiles:,} | {far_tiles:,} | {ch} | {near_tiles / far_tiles:.2f} : 1 |",
        f"| Sau oversample far + chinese ×2 | {near_tiles:,} | {far_tiles * 2:,} | {ch * 2} | {near_tiles / (far_tiles * 2):.2f} : 1 |",
        f"| Faster R-CNN / DeepForest (tile 512 chỉ far) | {f_tr['near']} | 4,861 − {f_tr['near']} − {ch} = {4861 - f_tr['near'] - ch:,} | {ch} | "
        f"{f_tr['near'] / (4861 - f_tr['near'] - ch):.2f} : 1 |",
        "",
    ]
    trd, trh = L[("train", "diseased")]["n"], L[("train", "healthy")]["n"]
    n, k = trd + trh, 2
    md += [
        "| Lá (train) | diseased | healthy | tỉ lệ |",
        "|---|---|---|---|",
        f"| Trước | {trd} | {trh} | {trd / trh:.2f} : 1 |",
        f"| Sau class weight (w = {n / (k * trd):.3f} / {n / (k * trh):.3f}) | {n / k:.1f} (hiệu dụng) | {n / k:.1f} (hiệu dụng) | 1,00 : 1 |",
        "",
    ]

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for a, sp in zip(ax, SPLITS):
        f, c = per[sp]
        x = np.arange(3)
        names = ["near", "far", "chinese"]
        a.bar(x - 0.2, [f[n] for n in names], 0.4, label="frame")
        a2 = a.twinx()
        a2.bar(x + 0.2, [c[n] for n in names], 0.4, color="#DD8452", label="tán")
        a.set_xticks(x, names)
        a.set_title(f"UAV {sp}: frame (xanh) và số tán (cam)")
        a.set_ylabel("frame")
        a2.set_ylabel("tán")
    fig.tight_layout()
    fig.savefig(OUT / "uav_split_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for v, col in (("near", "#4C72B0"), ("far", "#DD8452"), ("chinese", "#55A868")):
        cr = sum((r["crowns"] for (g, _), r in U.items() if view(g) == v), [])
        ax[0].hist(cr, bins=30, alpha=0.6, label=v, color=col)
        ax[1].hist(sides[v], bins=40, alpha=0.6, label=v, color=col)
    ax[0].set_title("Số tán trên mỗi frame")
    ax[0].set_xlabel("tán / frame")
    ax[0].set_ylabel("số frame")
    ax[0].legend()
    ax[1].set_title("Kích thước tán (cạnh lớn, px ảnh gốc)")
    ax[1].set_xlabel("px")
    ax[1].set_ylabel("số tán")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "uav_crowns_hist.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    st = ["Ảnh gốc", "Sau tile", "Sau oversample"]
    near_v, far_v = [f_tr["near"], near_tiles, near_tiles], [f_tr["far"], far_tiles, far_tiles * 2]
    x = np.arange(3)
    ax[0].bar(x - 0.2, near_v, 0.4, label="near")
    ax[0].bar(x + 0.2, far_v, 0.4, label="far")
    for i in range(3):
        ax[0].text(i, max(near_v[i], far_v[i]) * 1.02, f"{near_v[i] / far_v[i]:.2f}:1", ha="center")
    ax[0].set_xticks(x, st)
    ax[0].set_title("Detection train: trước / sau cân bằng (YOLO26 V2)")
    ax[0].set_ylabel("số ảnh train")
    ax[0].legend()
    ax[1].bar(["diseased", "healthy"], [trd, trh], label="trước")
    ax[1].bar(
        ["diseased", "healthy"], [n / k, n / k], alpha=0.5, label="sau class weight (hiệu dụng)"
    )
    ax[1].set_title("Lá train: trước / sau class weight")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "balancing_before_after.png", dpi=150)
    plt.close(fig)

    (OUT / "data_stats_detail.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
