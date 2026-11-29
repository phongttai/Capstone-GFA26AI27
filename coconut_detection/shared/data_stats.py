from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from shared.config import load_config  # noqa: E402

NEAR = {"thai_lan"}


def det_stats(root: Path) -> dict:
    out = {}
    for sp in ("train", "val", "test"):
        fr, cr = Counter(), Counter()
        for ln in (root / f"{sp}.txt").read_text(encoding="utf-8-sig").splitlines():
            rel = ln.strip().removeprefix("./")
            if not rel:
                continue
            g = Path(rel).parts[2]
            lab = (root / rel.replace("images/", "labels/", 1)).with_suffix(".txt")
            fr[g] += 1
            cr[g] += sum(1 for x in lab.read_text(encoding="utf-8").splitlines() if x.strip())
        out[sp] = {"frames": dict(fr), "crowns": dict(cr)}
    return out


def leaf_stats(root: Path) -> dict:
    return {
        sp: {
            c.name: sum(1 for _ in c.iterdir()) for c in sorted((root / sp).iterdir()) if c.is_dir()
        }
        for sp in ("train", "val", "test")
    }


def view(g: str) -> str:
    return (
        "near (thai_lan)"
        if g in NEAR
        else "chinese (train only)"
        if g == "chinese"
        else "far (youtube_1)"
    )


def bar(ax, data: dict, title: str, ylabel: str):
    keys = list(data)
    vals = [data[k] for k in keys]
    total = sum(vals)
    ax.bar(keys, vals, color="#4C72B0")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v}\n({v / total:.1%})", ha="center", va="bottom", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.margins(y=0.25)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/report")
    ap.add_argument(
        "--det_train_list",
        default=None,
        help="train list used by a YOLO26 run (after tiling + repeat)",
    )
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dcfg = load_config("detection/configs/base.yaml", [])
    ccfg = load_config("classification/configs/base.yaml", [])
    det, leaf = det_stats(Path(dcfg["data"]["root"])), leaf_stats(Path(ccfg["data"]["root"]))
    res = {"detection": det, "leaf": leaf}

    by_view = {k: Counter() for k in ("frames", "crowns")}
    for k in by_view:
        for g, n in det["train"][k].items():
            by_view[k][view(g)] += n
    panels = [
        (dict(by_view["frames"]), "Detection train: frames per view (before)", "frames"),
        (dict(by_view["crowns"]), "Detection train: crowns per view (before)", "crowns"),
    ]
    if a.det_train_list:
        after = Counter(
            view(Path(x).parts[-2])
            for x in Path(a.det_train_list).read_text(encoding="utf-8").splitlines()
            if x.strip()
        )
        res["detection_train_entries_after"] = dict(after)
        panels.append(
            (
                dict(after),
                "Detection train entries after SAHI tiles + oversampling (after)",
                "entries",
            )
        )
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4))
    for ax, (d, t, y) in zip(axes, panels):
        bar(ax, d, t, y)
    fig.tight_layout()
    fig.savefig(out / "imbalance_detection.png", dpi=160)
    plt.close(fig)

    tr = leaf["train"]
    n, k = sum(tr.values()), len(tr)
    eff = {c: round(v * n / (k * v), 1) for c, v in tr.items()}
    res["leaf_class_weights"] = {c: round(n / (k * v), 4) for c, v in tr.items()}
    res["leaf_imbalance_ratio_train"] = round(max(tr.values()) / min(tr.values()), 3)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, sp in zip(axes[:3], ("train", "val", "test")):
        bar(ax, leaf[sp], f"Leaf {sp} (original distribution)", "images")
    bar(axes[3], eff, "Leaf train after class weights (effective)", "weighted images")
    fig.tight_layout()
    fig.savefig(out / "imbalance_leaf.png", dpi=160)
    plt.close(fig)
    (out / "data_stats.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in res if k != "detection"}, indent=1))
    print(
        {
            sp: {
                "frames": sum(det[sp]["frames"].values()),
                "crowns": sum(det[sp]["crowns"].values()),
            }
            for sp in det
        }
    )
    print("train by view", {k: dict(v) for k, v in by_view.items()})


if __name__ == "__main__":
    main()
