from __future__ import annotations

from pathlib import Path

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def report(y_true, y_pred, classes: list[str]) -> dict:
    labels = list(range(len(classes)))
    r = classification_report(
        y_true, y_pred, labels=labels, target_names=classes, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": r["macro avg"]["precision"],
        "macro_recall": r["macro avg"]["recall"],
        "macro_f1": r["macro avg"]["f1-score"],
        "per_class": {
            c: {
                "precision": r[c]["precision"],
                "recall": r[c]["recall"],
                "f1": r[c]["f1-score"],
                "support": int(r[c]["support"]),
            }
            for c in classes
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_names": classes,
    }


def select_threshold(y_val, p_val, positive: int, grid=None) -> dict:
    import numpy as np
    from sklearn.metrics import f1_score

    p, y = np.asarray(p_val)[:, positive], np.asarray(y_val)
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2) if grid is None else grid
    scores = [
        (f1_score(y, apply_threshold(p, t, positive), average="macro"), -abs(t - 0.5), float(t))
        for t in grid
    ]
    f1, _, t = max(scores)
    return {
        "positive_class_index": positive,
        "threshold": t,
        "val_macro_f1": float(f1),
        "criterion": "val macro-F1",
    }


def apply_threshold(p_pos, t: float, positive: int):
    import numpy as np

    return np.where(np.asarray(p_pos) >= t, positive, 1 - positive).tolist()


def confusion_figure(res: dict, out: Path, title: str = "") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    disp = ConfusionMatrixDisplay(
        np.asarray(res["confusion_matrix"]), display_labels=res["class_names"]
    )
    disp.plot(cmap="Blues", colorbar=False)
    disp.ax_.set_title(title)
    out.parent.mkdir(parents=True, exist_ok=True)
    disp.figure_.tight_layout()
    disp.figure_.savefig(out, dpi=150)
    plt.close(disp.figure_)
    return out
