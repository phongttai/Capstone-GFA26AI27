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

GROUPS = [("val", "Images_CCC"), ("val", "thai_lan"), ("test", "Images_AAA"), ("test", "thai_lan")]
THRS = np.round(np.r_[0.01:0.05:0.01, 0.05:0.951:0.025], 3)
PRF = {"precision": "#257de0", "recall": "#f47230", "f1": "#00b894"}
OPT = ["#257de0", "#f47230", "#00b894"]
BEFORE, INK, INK2, GRID = "#9c9c9c", "#191919", "#666666", "#e7e7e7"


def curves(coco, fused, files):
    out = []
    for t in THRS:
        p, c = prf_at(coco, fused, t, files=files), counting(coco, fused, t, files=files)
        out.append(
            {
                "thr": float(t),
                "precision": p["precision"] if p["tp"] + p["fp"] else np.nan,
                "recall": p["recall"],
                "f1": p["f1"],
                "mae": c["mae"],
                "bias": c["bias"],
            }
        )
    return out


def name(b):
    em = b.get("edge_margin", 0.0)
    return (
        f"{b['method']} {'IoS' if 'ios' in b['method'] else 'IoU'} {b['iou']:g}"
        + (f" + edge {em:g}px" if em else "")
        + (" + frame rule" if b.get("frame_rule") else "")
    )


def style(ax):
    ax.grid(color=GRID, lw=0.5)
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument(
        "--options",
        nargs="+",
        default=["wbf:4", "nmm_ios:4", "cross_ios:4"],
        help="method:edge_margin[:frame_rule 0/1]",
    )
    a = ap.parse_args()
    run, fig_dir = Path(a.run), Path(a.run) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    grid = json.loads((run / "metrics_rescored.json").read_text(encoding="utf-8"))["postprocess"][
        "grid"
    ]
    states = [
        (
            "before",
            json.loads((run / "metrics.json").read_text(encoding="utf-8"))["postprocess"]["best"],
        )
    ]
    for o in a.options:
        m, em, *fr = o.split(":")
        fr = bool(int(fr[0])) if fr else False
        rows = [
            r
            for r in grid
            if r["method"] == m
            and r.get("edge_margin", 0.0) == float(em)
            and r.get("frame_rule", False) == fr
        ]
        states.append(
            (
                f"{m}_e{em}" + ("_fr" if fr else ""),
                min(rows, key=lambda r: (r["mae"], -r["f1"], -r["score_thr"])),
            )
        )
    raw = {sp: load_predictions(run / "predictions" / f"{sp}.json") for sp in ("val", "test")}
    coco = {
        sp: json.loads((Path(a.gt) / f"{sp}.json").read_text(encoding="utf-8"))
        for sp in ("val", "test")
    }
    files = {
        (sp, g): {im["file_name"] for im in coco[sp]["images"] if f"/{g}/" in im["file_name"]}
        for sp, g in GROUPS
    }

    res, rows_csv = {}, []
    for key, b in states:
        fused = {
            sp: fuse_predictions(
                raw[sp],
                b["method"],
                b["iou"],
                b.get("edge_margin", 0.0),
                b.get("frame_rule", False),
            )
            for sp in raw
        }
        for sp, g in GROUPS:
            res[key, sp, g] = curves(coco[sp], fused[sp], files[sp, g])
            rows_csv += [
                {
                    "option": key,
                    "setting": name(b),
                    "chosen_conf": b["score_thr"],
                    "split": sp,
                    "group": g,
                    **r,
                }
                for r in res[key, sp, g]
            ]

    for key, b in states:
        fig, axes = plt.subplots(len(GROUPS), 2, figsize=(10, 2.9 * len(GROUPS)), sharex=True)
        for i, (sp, g) in enumerate(GROUPS):
            cv, ax, ax2 = res[key, sp, g], axes[i, 0], axes[i, 1]
            for k, col in PRF.items():
                ax.plot(THRS, [r[k] for r in cv], color=col, lw=2, label=k)
            ax.set_ylim(0, 1)
            ax2.plot(THRS, [r["mae"] for r in cv], color=INK, lw=2, label="MAE")
            ax2.plot(
                THRS, [r["bias"] for r in cv], color=INK2, lw=2, ls="--", label="bias = pred - GT"
            )
            ax2.axhline(0, color=GRID, lw=1, zorder=0)
            lo = min(cv, key=lambda r: r["mae"])
            ax2.plot(lo["thr"], lo["mae"], "o", color=INK, ms=6)
            ax2.annotate(
                f"lowest {lo['mae']:.1f} at {lo['thr']:g}",
                (lo["thr"], lo["mae"]),
                fontsize=7,
                xytext=(5, 6),
                textcoords="offset points",
                color=INK,
            )
            for x in (ax, ax2):
                x.axvline(b["score_thr"], color=BEFORE, lw=1.2)
                style(x)
            tag = "" if sp == "val" else "  [diagnosis only]"
            ax.set_title(f"{sp} {g} ({len(files[sp, g])} images){tag}", fontsize=9)
            ax2.set_title(
                f"count error; grey line = conf {b['score_thr']:g} chosen on val", fontsize=9
            )
            if i == 0:
                ax.legend(fontsize=7, loc="lower left", frameon=False)
                ax2.legend(fontsize=7, frameon=False)
        for x in axes[-1]:
            x.set_xlabel("confidence threshold", fontsize=8)
        fig.suptitle(f"{run.name[-40:]} | {key}: {name(b)}", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / f"fusion_curves_{key}.png", dpi=110)
        plt.close(fig)

    fig, axes = plt.subplots(
        2, len(GROUPS), figsize=(4.2 * len(GROUPS), 7), sharex=True
    )
    for j, (sp, g) in enumerate(GROUPS):
        for n, (key, b) in enumerate(states):
            col, cv = (BEFORE if key == "before" else OPT[(n - 1) % len(OPT)]), res[key, sp, g]
            at = min(cv, key=lambda r: abs(r["thr"] - b["score_thr"]))
            for i, k in enumerate(("mae", "f1")):
                axes[i, j].plot(
                    THRS, [r[k] for r in cv], color=col, lw=2, label=f"{key}: {name(b)}"
                )
                axes[i, j].plot(at["thr"], at[k], "o", color=col, ms=8, mec="white", mew=2)
        axes[0, j].set_title(f"{sp} {g}" + ("" if sp == "val" else " [diagnosis only]"), fontsize=9)
        axes[1, j].set_ylim(0, 1)
        axes[1, j].set_xlabel("confidence threshold", fontsize=8)
        for i in range(2):
            style(axes[i, j])
    axes[0, 0].set_ylabel("count MAE", fontsize=9)
    axes[1, 0].set_ylabel("F1 (IoU 0.5)", fontsize=9)
    axes[0, 0].legend(fontsize=7, loc="upper right", frameon=False)
    fig.suptitle(f"{run.name[-40:]}: dot = conf chosen on val for that option", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "fusion_compare.png", dpi=110)
    plt.close(fig)

    with open(fig_dir / "fusion_curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)
    print(fig_dir)


if __name__ == "__main__":
    main()
