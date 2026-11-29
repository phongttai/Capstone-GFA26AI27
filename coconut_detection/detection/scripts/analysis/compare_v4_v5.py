import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.entry import enter_project  # noqa: E402

enter_project()

import matplotlib.pyplot as plt
import pandas as pd

O = Path(__file__).resolve().parents[3] / "outputs"
RUNS = {
    "v4 (SGD, mixup 0.05)": [
        "sagemaker/coconut-p-yolo26n-sahi-m30-v4-20261028-095753/model/runs/20261028-043837_p_yolo26n_sahi_m30_v4_optuna_s42/metrics_rescored.json",
        "sagemaker/coconut-p-yolo26n-sahi-m30-v4-optuna-20261028-123801/model/runs/20261028-053109_p_yolo26n_sahi_m30_v4_optuna_s43/metrics.json",
        "sagemaker/coconut-p-yolo26n-sahi-m30-v4-optuna-20261028-123803/model/runs/20261028-053113_p_yolo26n_sahi_m30_v4_optuna_s44/metrics.json",
    ],
    "v5 recipe (AdamW, mixup 0)": [
        str(p.relative_to(O))
        for p in sorted(
            O.glob("kaggle/p_yolo26n_sahi_m30_v5_recipe/s4*/outputs/runs/*/metrics.json")
        )
    ],
}

rows = []
for name, files in RUNS.items():
    for f in files:
        d = json.loads((O / f).read_text(encoding="utf-8"))
        v = d["splits"]["val.txt"]
        c, det = v["counting"], v["detection"]
        rows.append(
            {
                "config": name,
                "seed": d["seed"],
                "metrics_file": Path(f).name,
                **{f"MAE_{g}": c[g]["mae"] for g in ("all", "near", "far")},
                "RMSE_all": c["all"]["rmse"],
                "mAP50": det["all"]["map50"],
                "mAP50_95": det["all"]["map50_95"],
                "F1": det["all"]["at_selected"]["f1"],
            }
        )
df = pd.DataFrame(rows)
num = df.columns[3:]
agg = df.groupby("config")[num].agg(["mean", "std"])
summ = pd.DataFrame(
    {
        c: agg[c]["mean"].map("{:.3f}".format) + " ± " + agg[c]["std"].map("{:.3f}".format)
        for c in num
    }
)
out = O / "analysis/compare_v4_v5"
out.mkdir(parents=True, exist_ok=True)
df.round(4).to_csv(out / "val_per_seed.csv", index=False)
summ.to_csv(out / "val_mean_std.csv")
t = summ.T.reset_index().rename(columns={"index": "metric (val)"})
fig, ax = plt.subplots(figsize=(10, 0.42 * len(t) + 0.8))
ax.axis("off")
tb = ax.table(cellText=t.values, colLabels=t.columns, loc="center", cellLoc="center")
tb.auto_set_font_size(False)
tb.set_fontsize(10)
tb.scale(1, 1.4)
ax.set_title("YOLO26n SAHI m30: v4 vs v5, 3 seeds, same NMS/WBF post-processing (val)", fontsize=11)
fig.savefig(out / "val_mean_std.png", dpi=150, bbox_inches="tight")
print(df.round(3).to_string(index=False))
print(summ.T.to_string())
