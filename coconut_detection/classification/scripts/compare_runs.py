import argparse
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.entry import enter_project  # noqa: E402

enter_project()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def row(run: Path, split: str, decision: str) -> tuple[dict, dict]:
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    if decision == "val_threshold":
        m = {**m, **json.loads((run / "metrics_threshold.json").read_text(encoding="utf-8"))}
    r, c = m[split], m.get("cost", {})
    thr = m.get("threshold", {})
    if decision == "val_threshold":
        r = r["at_val_threshold"]
    out = {
        "model": m["experiment"],
        "seed": m.get("seed"),
        "decision": decision,
        "threshold": thr.get("threshold") if decision == "val_threshold" else "argmax",
        "accuracy": r["accuracy"],
        "macro_P": r["macro_precision"],
        "macro_R": r["macro_recall"],
        "macro_F1": r["macro_f1"],
    }
    for cls, v in r["per_class"].items():
        out |= {
            f"{cls}_P": v["precision"],
            f"{cls}_R": v["recall"],
            f"{cls}_F1": v["f1"],
            f"{cls}_n": v["support"],
        }
    cm = np.asarray(r["confusion_matrix"])
    for i, a in enumerate(r["class_names"]):
        for j, b in enumerate(r["class_names"]):
            out[f"true_{a}->pred_{b}"] = int(cm[i, j])
    out |= {
        "params_M": c.get("params_m"),
        "GFLOPs": c.get("gflops"),
        "img_per_s": c.get("fps"),
        "device": c.get("device"),
    }
    return out, r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--decision", default="argmax", choices=["argmax", "val_threshold"])
    a = ap.parse_args()
    rows, res = zip(*(row(Path(p), a.split, a.decision) for p in a.runs))
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    t = df.T
    cells = [
        [f"{v:.4f}" if isinstance(v, float) else str(v) for v in r]
        for r in t.itertuples(index=False)
    ]
    fig = plt.figure(figsize=(3 + 3.2 * len(df), 0.3 * len(t) + 1 + 3.6))
    ax = fig.add_axes([0, 0.36, 1, 0.64])
    ax.axis("off")
    tb = ax.table(
        cellText=cells,
        rowLabels=list(t.index),
        colLabels=list(df["model"]),
        loc="center",
        cellLoc="center",
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.15)
    ax.set_title(
        f"Leaf classification, {a.split} split, decision: {a.decision} (same split / input 224 px)",
        fontsize=10,
    )
    for k, (r, name) in enumerate(zip(res, df["model"])):
        cax = fig.add_axes([0.06 + k / len(df) * 0.9, 0.02, 0.8 / len(df), 0.28])
        cm = np.asarray(r["confusion_matrix"])
        cax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            cax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                color="white" if v > cm.max() / 2 else "black",
            )
        cax.set_xticks(range(len(cm)), r["class_names"])
        cax.set_yticks(range(len(cm)), r["class_names"])
        cax.set_xlabel("predicted")
        cax.set_ylabel("true")
        cax.set_title(name, fontsize=8)
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    print(out.with_suffix(".csv"), out.with_suffix(".png"))

    num = df.drop(columns=["seed", "threshold"]).select_dtypes("number").columns
    g = df.groupby("model", sort=False)
    mean = pd.DataFrame(
        {c: [f"{m:.4f} ± {s:.4f}" for m, s in zip(g[c].mean(), g[c].std(ddof=0))] for c in num},
        index=g.size().index,
    )
    mean.insert(0, "seeds", [", ".join(str(s) for s in v) for v in g["seed"].apply(list)])
    mean_out = out.with_name(out.name + "_mean")
    mean.to_csv(mean_out.with_suffix(".csv"))
    t = mean.T
    fig, ax = plt.subplots(figsize=(3 + 3.2 * len(mean), 0.3 * len(t) + 1))
    ax.axis("off")
    tb = ax.table(
        cellText=t.values.tolist(),
        rowLabels=list(t.index),
        colLabels=list(mean.index),
        loc="center",
        cellLoc="center",
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.15)
    ax.set_title(
        f"Leaf classification, {a.split} split, decision: {a.decision}, mean ± std over seeds",
        fontsize=10,
    )
    fig.savefig(mean_out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    print(mean_out.with_suffix(".csv"), mean_out.with_suffix(".png"))


if __name__ == "__main__":
    main()
