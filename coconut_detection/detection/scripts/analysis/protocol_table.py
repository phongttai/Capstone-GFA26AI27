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

COLS = [
    ("Test MAE", "test", "all", "mae", 3),
    ("Test RMSE", "test", "all", "rmse", 2),
    ("Test bias", "test", "all", "bias", 2),
    ("P", "test", "all", "precision", 3),
    ("R", "test", "all", "recall", 3),
    ("F1", "test", "all", "f1", 3),
    ("mAP50", "test", "all", "map50", 3),
    ("mAP50:95", "test", "all", "map50_95", 3),
    ("thai MAE", "test", "thai_lan", "mae", 2),
    ("thai F1", "test", "thai_lan", "f1", 3),
    ("AAA MAE", "test", "youtube", "mae", 2),
    ("AAA F1", "test", "youtube", "f1", 3),
    ("Val MAE", "val", "all", "mae", 3),
    ("Val F1", "val", "all", "f1", 3),
]


def speed(run_name):
    m = next(Path("outputs/kaggle").glob(f"*/outputs/runs/{run_name}/metrics.json"), None)
    s = json.loads(m.read_text(encoding="utf-8")).get("speed") if m else None
    return (
        (s["fps"], 1e3 / s["fps"], s["peak_gpu_mem_mb"], s["device"]) if s else None
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="label=score_protocol out dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.model:
        label, d = spec.split("=", 1)
        summ = {
            (r["split"], r["group"]): r
            for r in csv.DictReader(open(Path(d) / "summary.csv", encoding="utf-8"))
        }
        runs = json.loads((Path(d) / "scores.json").read_text(encoding="utf-8"))["runs"]
        row = {"model": label, "seeds": len(runs)}
        for h, sp, g, k, nd in COLS:
            r = summ[(sp, g)]
            row[h] = float(r[k])
            row[h + " std"] = float(r[k + "_std"]) if r[k + "_std"] else 0.0
        sp = [s for s in (speed(r["run"]) for r in runs) if s]
        if sp:
            row["FPS"], row["latency ms"], row["peak GPU MB"] = (
                float(np.mean([s[i] for s in sp])) for i in range(3)
            )
            row["device"] = sp[0][3]
        row["conf thai"] = "/".join(f"{r['chosen']['thai_lan']['score_thr']:.2f}" for r in runs)
        row["conf YouTube"] = "/".join(f"{r['chosen']['youtube']['score_thr']:.2f}" for r in runs)
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    head = ["Model", "Seeds"] + [h for h, *_ in COLS] + ["FPS (T4)", "Conf thai / YT"]
    cells = []
    for r in rows:
        c = [r["model"], str(r["seeds"])]
        for h, *_, nd in COLS:
            c.append(f"{r[h]:.{nd}f}\n± {r[h + ' std']:.{nd}f}")
        c.append(f"{r['FPS']:.2f}" if "FPS" in r else "-")
        c.append(f"{r['conf thai']}\n{r['conf YouTube']}")
        cells.append(c)
    fig, ax = plt.subplots(figsize=(26, 1.2 + 0.9 * len(rows)))
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=head, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 3.0)
    t.auto_set_column_width([0])
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("#c8c8c8")
        if i == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#eeeeee")
    ax.set_title(
        "Split v6, protocol_v6 (core_nms 0.3, conf chosen on val per source; test scored once). "
        "mean ± std over seeds. AAA = YouTube test video.",
        fontsize=10,
    )
    fig.savefig(out / "comparison.png", dpi=150, bbox_inches="tight")
    print(out / "comparison.csv")
    print(out / "comparison.png")


if __name__ == "__main__":
    main()
