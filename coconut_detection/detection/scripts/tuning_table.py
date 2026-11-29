import argparse
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.entry import enter_project  # noqa: E402

enter_project()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import optuna  # noqa: E402

SHOW = [
    "val_mae",
    "val_mae_near",
    "val_mae_far",
    "val_bias",
    "val_f1",
    "val_map50",
    "fusion",
    "fusion_iou",
    "score_thr",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    storage = f"sqlite:///{Path(a.db).resolve().as_posix()}"
    name = optuna.get_all_study_names(storage)[0]
    df = optuna.load_study(study_name=name, storage=storage).trials_dataframe()
    df.columns = [c.replace("user_attrs_", "").replace("params_", "") for c in df.columns]
    df["minutes"] = (df["duration"].dt.total_seconds() / 60).round(1)
    params = [
        c
        for c in df.columns
        if c not in SHOW
        and c
        not in (
            "number",
            "value",
            "datetime_start",
            "datetime_complete",
            "duration",
            "state",
            "minutes",
        )
    ]
    cols = ["number", "state", *[c for c in SHOW if c in df.columns], *params, "minutes"]
    df = df[cols].sort_values("number")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    cells = [
        [f"{v:.4g}" if isinstance(v, float) else str(v) for v in row]
        for row in df.itertuples(index=False)
    ]
    fig, ax = plt.subplots(figsize=(min(2 + 1.05 * len(cols), 40), 1 + 0.32 * len(df)))
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(7)
    t.scale(1, 1.3)
    done = df[df["state"] == "COMPLETE"]
    if len(done):
        best = done["val_mae"].idxmin() if "val_mae" in done else None
        if best is not None:
            for j in range(len(cols)):
                t[(list(df.index).index(best) + 1, j)].set_facecolor("#d9f2d9")
    ax.set_title(
        f"Optuna study {name}: {len(done)} complete / {len(df)} trials (best row green; val only)",
        fontsize=9,
    )
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    print(out.with_suffix(".csv"), out.with_suffix(".png"))


if __name__ == "__main__":
    main()
