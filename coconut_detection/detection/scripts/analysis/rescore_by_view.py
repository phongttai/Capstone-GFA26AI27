import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from detection.evaluation.metrics import counting, prf_at  # noqa: E402
from detection.inference.fusion import fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions  # noqa: E402

VIEWS = ("near", "far")
RULES = [("mae", "global"), ("f1", "global"), ("mae", "view"), ("f1", "view")]
COLORS = {
    "mae/global": "#9c9c9c",
    "f1/global": "#257de0",
    "mae/view": "#f47230",
    "f1/view": "#00b894",
}


def view_of(file_name: str) -> str:
    return "near" if "/thai_lan/" in file_name else "far"


def score(coco, fused, thr, files):
    c, p = counting(coco, fused, thr, files=files), prf_at(coco, fused, thr, files=files)
    return {
        "n": c["n_images"],
        "mae": c["mae"],
        "bias": c["bias"],
        "mape": c["mape"],
        "f1": p["f1"],
        "tp": p["tp"],
        "fp": p["fp"],
        "fn": p["fn"],
    }


def pool(parts):
    n = sum(p["n"] for p in parts)
    tp, fp, fn = (sum(p[k] for p in parts) for k in ("tp", "fp", "fn"))
    return {
        "n": n,
        "mae": sum(p["mae"] * p["n"] for p in parts) / n,
        "bias": sum(p["bias"] * p["n"] for p in parts) / n,
        "mape": None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def key(crit):
    return (
        (lambda r: (-r["f1"], r["mae"]))
        if crit == "f1"
        else (lambda r: (r["mae"], -r["f1"], -r["thr"]))
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--grid",
        default=None,
        help="metrics_rescored.json whose grid gives the settings (default: each run's own)",
    )
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    coco = {
        sp: json.loads((Path(a.gt) / f"{sp}.json").read_text(encoding="utf-8"))
        for sp in ("val", "test")
    }
    files = {
        (sp, v): {im["file_name"] for im in coco[sp]["images"] if view_of(im["file_name"]) == v}
        for sp in coco
        for v in VIEWS
    }
    rows = []
    for r in a.runs:
        run = Path(r)
        grid_file = Path(a.grid) if a.grid else run / "metrics_rescored.json"
        grid = json.loads(grid_file.read_text(encoding="utf-8"))["postprocess"]["grid"]
        settings = sorted(
            {(g["method"], g["iou"], g["edge_margin"], g["frame_rule"]) for g in grid}
        )
        thrs = sorted({g["score_thr"] for g in grid})
        raw = {sp: load_predictions(run / "predictions" / f"{sp}.json") for sp in coco}
        cand = []
        for st in settings:
            fused = fuse_predictions(raw["val"], *st)
            for t in thrs:
                sv = {v: score(coco["val"], fused, t, files["val", v]) for v in VIEWS}
                cand.append(
                    {
                        "setting": st,
                        "thr": t,
                        **{v: sv[v] for v in VIEWS},
                        "all": pool(list(sv.values())),
                    }
                )
        cache = {}
        for crit, mode in RULES:
            pick = (
                {
                    v: min(cand, key=lambda c: key(crit)({**c["all"], "thr": c["thr"]}))
                    for v in VIEWS
                }
                if mode == "global"
                else {
                    v: min(cand, key=lambda c, v=v: key(crit)({**c[v], "thr": c["thr"]}))
                    for v in VIEWS
                }
            )
            for sp in coco:
                parts = []
                for v in VIEWS:
                    st, t = pick[v]["setting"], pick[v]["thr"]
                    if (sp, st) not in cache:
                        cache[sp, st] = fuse_predictions(raw[sp], *st)
                    s = score(coco[sp], cache[sp, st], t, files[sp, v])
                    parts.append(s)
                    rows.append(
                        {
                            "run": run.name[-3:],
                            "rule": f"{crit}/{mode}",
                            "split": sp,
                            "view": v,
                            "method": st[0],
                            "iou": st[1],
                            "edge_margin": st[2],
                            "frame_rule": st[3],
                            "conf": t,
                            "conf_on_grid_edge": t in (thrs[0], thrs[-1]),
                            **s,
                        }
                    )
                rows.append(
                    {
                        "run": run.name[-3:],
                        "rule": f"{crit}/{mode}",
                        "split": sp,
                        "view": "all",
                        **pool(parts),
                    }
                )
        print(f"{run.name}: done")

    with open(out / "rescore_by_view.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    groups = [
        ("val", "far", "val CCC"),
        ("val", "near", "val thai_lan"),
        ("test", "far", "test AAA"),
        ("test", "near", "test thai_lan"),
        ("test", "all", "test all"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    x, wd = np.arange(len(groups)), 0.2
    for i, (rule, col) in enumerate(COLORS.items()):
        for ax, m in zip(axes, ("mae", "bias", "f1")):
            vals = [
                [r[m] for r in rows if r["rule"] == rule and r["split"] == sp and r["view"] == v]
                for sp, v, _ in groups
            ]
            ax.bar(
                x + (i - 1.5) * wd,
                [np.mean(q) for q in vals],
                wd * 0.9,
                yerr=[np.std(q) for q in vals],
                color=col,
                label=rule,
                error_kw={"lw": 1, "ecolor": "#666666"},
            )
    for ax, lab in zip(axes, ("count MAE (trees / image)", "bias = pred - GT", "F1 (IoU 0.5)")):
        ax.set_ylabel(lab, fontsize=9)
        ax.grid(axis="y", color="#e7e7e7", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].axhline(0, color="#191919", lw=0.8)
    axes[2].set_ylim(0, 1)
    axes[-1].set_xticks(x, [g[2] for g in groups], fontsize=9)
    axes[0].legend(
        fontsize=8,
        frameon=False,
        ncol=4,
        loc="upper left",
        title="criterion / one conf for all or per view",
        title_fontsize=8,
    )
    fig.suptitle(
        f"YOLO26n m30 split v5, mean ± std over {len(a.runs)} seeds; chosen on val, test = diagnosis",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out / "rescore_by_view.png", dpi=110)
    print(out)


if __name__ == "__main__":
    main()
