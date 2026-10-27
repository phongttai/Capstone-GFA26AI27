"""Classification metrics with scikit-learn: accuracy, per-class and macro precision / recall / F1, confusion matrix
(rows = true class), plus the confusion-matrix figure (ConfusionMatrixDisplay)."""
from __future__ import annotations

from pathlib import Path

from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix


def report(y_true, y_pred, classes: list[str]) -> dict:
    labels = list(range(len(classes)))
    r = classification_report(y_true, y_pred, labels=labels, target_names=classes, output_dict=True, zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_precision": r["macro avg"]["precision"], "macro_recall": r["macro avg"]["recall"],
            "macro_f1": r["macro avg"]["f1-score"],
            "per_class": {c: {"precision": r[c]["precision"], "recall": r[c]["recall"], "f1": r[c]["f1-score"],
                              "support": int(r[c]["support"])} for c in classes},
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(), "class_names": classes}


def confusion_figure(res: dict, out: Path, title: str = "") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    disp = ConfusionMatrixDisplay(np.asarray(res["confusion_matrix"]), display_labels=res["class_names"])
    disp.plot(cmap="Blues", colorbar=False)
    disp.ax_.set_title(title)
    out.parent.mkdir(parents=True, exist_ok=True)
    disp.figure_.tight_layout()
    disp.figure_.savefig(out, dpi=150)
    plt.close(disp.figure_)
    return out
