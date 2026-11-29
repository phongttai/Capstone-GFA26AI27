from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

REF = Path(__file__).resolve().parent / "configs" / "paper_reference.yaml"


def metrics(run: Path) -> dict:
    for name in (
        "metrics_rescored.json",
        "metrics.json",
    ):
        if (run / name).exists():
            return json.loads((run / name).read_text(encoding="utf-8"))
    raise FileNotFoundError(run / "metrics.json")


def det_values(m: dict) -> dict:
    t = m["splits"]["test.txt"]
    d, c = t["detection"]["all"], t["counting"]["all"]
    f = next(x for x in d["at_fixed"] if abs(x["score_thr"] - 0.5) < 1e-9)
    return {
        "mAP50": 100 * d["map50"],
        "mAP50_95": d["map50_95"],
        "P": f["precision"],
        "R": f["recall"],
        "F1": f["f1"],
        "count_dev": c["total_abs_diff"],
        "MAE": c["mae"],
    }


def cls_values(m: dict, run: Path) -> dict:
    v = {"accuracy": m["test"]["accuracy"], "macro_F1": m["test"]["macro_f1"]}
    thr = run / "metrics_threshold.json"
    t = (
        json.loads(thr.read_text(encoding="utf-8"))["test"]["at_val_threshold"]
        if thr.exists()
        else m["test"].get("at_val_threshold")
    )
    if t:
        v |= {
            "accuracy_valthr": t["accuracy"],
            "macro_F1_valthr": t["macro_f1"],
            "healthy_recall_valthr": t["per_class"]["healthy"]["recall"],
        }
    v["healthy_recall"] = m["test"]["per_class"]["healthy"]["recall"]
    return v


def fmt(vals: list[float]) -> str:
    a = np.asarray(vals, dtype=float)
    return (
        f"{a.mean():.3f} ± {a.std(ddof=1):.3f} (n={len(a)})" if len(a) > 1 else f"{a[0]:.3f} (n=1)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", nargs="*", default=[])
    ap.add_argument("--cls", nargs="*", default=[])
    ap.add_argument("--out", default="outputs/report/paper_vs_ours")
    a = ap.parse_args()
    ref = yaml.safe_load(REF.read_text(encoding="utf-8"))
    rows = []
    for kind, runs, get in (("detection", a.det, None), ("classification", a.cls, None)):
        by_exp: dict = defaultdict(list)
        for r in map(Path, runs):
            m = metrics(r)
            by_exp[m["experiment"]].append(
                det_values(m) if kind == "detection" else cls_values(m, r)
            )
        for exp, vs in by_exp.items():
            for k in vs[0]:
                row = {
                    "task": kind,
                    "model": exp,
                    "metric": k,
                    "ours (test, mean ± std)": fmt([v[k] for v in vs]),
                }
                p = ref[kind].get(exp)
                if kind == "detection" and p and k in p["sparse"]:
                    row |= {"paper sparse": p["sparse"][k], "paper dense": p["dense"][k]}
                elif kind == "classification" and p and k.startswith("accuracy"):
                    row |= {"paper (mean of 18 datasets)": p["accuracy"]}
                rows.append(row)
    df = pd.DataFrame(rows).fillna("-")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    fig, ax = plt.subplots(figsize=(15, 0.32 * len(df) + 1.2))
    ax.axis("off")
    tb = ax.table(
        cellText=df.astype(str).values, colLabels=list(df.columns), loc="center", cellLoc="center"
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(7.5)
    tb.scale(1, 1.2)
    ax.set_title(
        "Paper vs ours (paper values: other data and protocol - reference only; mAP50 in %, P/R/F1 at "
        "score 0.5, count_dev = |pred total - GT total| on test)",
        fontsize=9,
    )
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
