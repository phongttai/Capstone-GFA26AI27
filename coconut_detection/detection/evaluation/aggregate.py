"""Mean +- standard deviation over seeds from the metrics.json of finished detection runs."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FIELDS = {  # report name -> path inside metrics.json["splits"][split]
    "P": ("detection", "all", "at_selected", "precision"), "R": ("detection", "all", "at_selected", "recall"),
    "F1": ("detection", "all", "at_selected", "f1"), "mAP50": ("detection", "all", "map50"),
    "mAP50_95": ("detection", "all", "map50_95"), "MAE": ("counting", "all", "mae"),
    "RMSE": ("counting", "all", "rmse"), "exact_rate": ("counting", "all", "exact_rate"),
}


def _get(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d if isinstance(d, (int, float)) else None


def _ms(vals: list[float]) -> dict:
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "n": len(vals)}


def aggregate(run_dirs: list[Path], split: str) -> dict:
    by_exp: dict[str, list[dict]] = defaultdict(list)
    for r in run_dirs:
        m = json.loads((Path(r) / "metrics.json").read_text(encoding="utf-8"))
        by_exp[m["experiment"]].append(m)
    out = {}
    for exp, runs in by_exp.items():
        row = {"seeds": [m.get("seed") for m in runs]}
        for name, path in FIELDS.items():
            vals = [v for v in (_get(m["splits"].get(split, {}), path) for m in runs) if v is not None]
            if vals:
                row[name] = _ms(vals)
        fps = [m["speed"]["fps"] for m in runs if m.get("speed")]
        if fps:
            row["FPS"] = _ms(fps)
        out[exp] = row
    return out
