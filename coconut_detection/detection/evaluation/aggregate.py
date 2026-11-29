from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FIELDS = {
    "P": ("detection", "all", "at_selected", "precision"),
    "R": ("detection", "all", "at_selected", "recall"),
    "F1": ("detection", "all", "at_selected", "f1"),
    "mAP50": ("detection", "all", "map50"),
    "mAP50_95": ("detection", "all", "map50_95"),
    "MAE": ("counting", "all", "mae"),
    "RMSE": ("counting", "all", "rmse"),
    "MAPE": ("counting", "all", "mape"),
    "exact_rate": ("counting", "all", "exact_rate"),
    "MAE_near": ("counting", "near", "mae"),
    "MAE_far": ("counting", "far", "mae"),
    "bias": ("counting", "all", "bias"),
    "TP": ("detection", "all", "at_selected", "tp"),
    "FP": ("detection", "all", "at_selected", "fp"),
    "FN": ("detection", "all", "at_selected", "fn"),
    "F1_near": ("detection", "near", "at_selected", "f1"),
    "F1_far": ("detection", "far", "at_selected", "f1"),
    "mAP50_near": ("detection", "near", "map50"),
    "mAP50_far": ("detection", "far", "map50"),
}


def _get(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d if isinstance(d, (int, float)) else None


def _ms(vals: list[float]) -> dict:
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def aggregate(run_dirs: list[Path], split: str, prefer: str | None = None) -> dict:
    by_exp: dict[str, list[dict]] = defaultdict(list)
    for r in run_dirs:
        f = Path(r) / prefer if prefer and (Path(r) / prefer).exists() else Path(r) / "metrics.json"
        m = json.loads(f.read_text(encoding="utf-8"))
        by_exp[m["experiment"]].append(m)
    out = {}
    for exp, runs in by_exp.items():
        row = {"seeds": [m.get("seed") for m in runs]}
        for name, path in FIELDS.items():
            vals = [
                v for v in (_get(m["splits"].get(split, {}), path) for m in runs) if v is not None
            ]
            if vals:
                row[name] = _ms(vals)
        fps = [m["speed"]["fps"] for m in runs if m.get("speed")]
        if fps:
            row["FPS"] = _ms(fps)
            row["GPU"] = ", ".join(
                sorted({m["speed"].get("device", "?") for m in runs if m.get("speed")})
            )
        out[exp] = row
    return out


def save_table(table: dict, split: str, out_stem: Path) -> None:
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [c for c in [*FIELDS, "FPS", "GPU"] if any(c in row for row in table.values())]
    cell = lambda v: (
        ""
        if v is None
        else v
        if isinstance(v, str)
        else (f"{v['mean']:.3f}" if v["n"] == 1 else f"{v['mean']:.3f} ± {v['std']:.3f}")
    )
    rows = [
        [exp, str(len(row["seeds"])), *(cell(row.get(c)) for c in cols)]
        for exp, row in table.items()
    ]
    header = ["experiment", "seeds", *cols]
    with open(out_stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])
    fig, ax = plt.subplots(figsize=(1.3 * len(header) + 1.5, 0.45 * len(rows) + 1.2))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=header, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.auto_set_column_width(list(range(len(header))))
    ax.set_title(
        f"Detection / counting on {split} (P/R/F1/MAE at the val-selected threshold)", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(out_stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
