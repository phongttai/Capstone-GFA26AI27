from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from classification.evaluation.metrics import apply_threshold  # noqa: E402
from classification.preprocessing import images  # noqa: E402
from shared.config import load_config  # noqa: E402
from shared.run import get_logger  # noqa: E402

MODEL_CFG = {
    "cls_convnext_tiny_richter": (
        "ConvNeXt-Tiny",
        "classification/configs/models/convnext_tiny_richter.yaml",
    ),
    "cls_efficientnetv2s_richter": (
        "EfficientNetV2-S",
        "classification/configs/models/efficientnetv2s_richter.yaml",
    ),
    "cls_p_yolo26n_optuna": (
        "YOLO26n-cls",
        "classification/configs/models/p_yolo26n_cls_optuna.yaml",
    ),
}
QUALITY = ["brightness", "overexposed_frac", "dark_frac", "contrast", "sharpness"]


@torch.no_grad()
def test_probs(cfg: dict, run: Path, log, split: str = "test") -> dict[str, float]:
    man = images.prepare(cfg, log)
    out = {}
    if cfg["experiment"]["model"] == "convnext":
        from classification.models import convnext
        from classification.training.convnext import loader

        model = convnext.load(
            run, len(man["classes"]), None, cfg["model"].get("arch", "convnext_tiny")
        ).eval()
        dl = loader(man["image_root"], split, cfg["data"], {**cfg["train"], "workers": 0})
        k, names = man["classes"].index("healthy"), [Path(p).name for p, _ in dl.dataset.samples]
        ps = [p for x, _ in dl for p in model(x).softmax(1)[:, k].tolist()]
        out = dict(zip(names, ps))
    else:
        from classification.models import yolo26_cls

        model = yolo26_cls.load(run, None)
        k = yolo26_cls.classes_of(model).index("healthy")
        files = sorted(
            str(p)
            for c in ("diseased", "healthy")
            for p in (Path(man["image_root"]) / split / c).iterdir()
        )
        for i in range(0, len(files), 32):
            for f, r in zip(
                files[i : i + 32],
                model.predict(
                    files[i : i + 32], imgsz=cfg["train"]["imgsz"], verbose=False, device="cpu"
                ),
            ):
                out[Path(f).name] = float(r.probs.data[k])
    return out


def quality(path: Path) -> dict:
    with Image.open(path) as im:
        im.draft("RGB", (1024, 1024))
        im = im.convert("RGB")
        im.thumbnail((1024, 1024))
        rgb = np.asarray(im)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {
        "brightness": float(g.mean()),
        "overexposed_frac": float((rgb.max(2) >= 250).mean()),
        "dark_frac": float((g <= 10).mean()),
        "contrast": float(g.std()),
        "sharpness": float(cv2.Laplacian(g, cv2.CV_64F).var()),
    }


def review_sheets(df: pd.DataFrame, root: Path, out: Path, per_page: int = 24) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pages = []
    for p0 in range(0, len(df), per_page):
        chunk = df.iloc[p0 : p0 + per_page]
        fig, axes = plt.subplots(4, 6, figsize=(24, 18))
        for ax in axes.flat:
            ax.axis("off")
        for ax, (_, r) in zip(axes.flat, chunk.iterrows()):
            with Image.open(root / "test" / r.true / r.file) as im:
                im.draft("RGB", (400, 400))
                im = im.convert("RGB")
                im.thumbnail((400, 400))
                ax.imshow(im)
            ax.set_title(
                f"{r.file} | GT {r.true}\nsai {r.n_wrong}/9 | P(healthy) {r.p_healthy_mean:.2f}\n"
                f"chay sang {100 * r.overexposed_frac:.1f}% | net {r.sharpness:.0f}",
                fontsize=10,
                color="red" if r.group == "hard_all_models" else "darkorange",
            )
        fig.suptitle(
            "Anh test bi sai (do = ca 3 mo hinh sai, cam = seed khong thong nhat)", fontsize=16
        )
        fig.tight_layout()
        f = out / f"review_sheet_{p0 // per_page + 1:02d}.png"
        fig.savefig(f, dpi=70)
        plt.close(fig)
        pages.append(f)
    return pages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--eval_config", default="detection/configs/evaluation/final_eval_clahe_once.yaml"
    )
    ap.add_argument("--out", default="outputs/analysis/cls_error_analysis")
    a = ap.parse_args()
    log, out = get_logger(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    runs = yaml.safe_load(Path(a.eval_config).read_text(encoding="utf-8"))["classification"]["runs"]

    cols, leaf_root = {}, None
    for r in map(Path, runs):
        exp, seed = (
            json.loads((r / "metrics.json").read_text(encoding="utf-8"))[k]
            for k in ("experiment", "seed")
        )
        name, cfgf = MODEL_CFG[exp]
        cfg = load_config(cfgf, [])
        leaf_root = Path(cfg["data"]["root"])
        thr = json.loads((r / "metrics_threshold.json").read_text(encoding="utf-8"))["threshold"]
        assert thr["class"] == "healthy"
        probs = test_probs(cfg, r, log)
        key = f"{name} s{seed}"
        cols[key] = (probs, thr["threshold"])
        log.info(f"{key}: {len(probs)} test images, threshold P(healthy) >= {thr['threshold']}")

    files = [(p.name, c) for p, c in images.list_images(leaf_root, "test")]
    df = pd.DataFrame(files, columns=["file", "true"])
    y = (df.true == "healthy").astype(int).to_numpy()
    for key, (probs, t) in cols.items():
        p = df.file.map(probs).to_numpy()
        df[f"p_healthy[{key}]"] = p.round(4)
        df[f"wrong[{key}]"] = (np.asarray(apply_threshold(p, t, 1)) != y).astype(int)
        df[f"wrong_argmax[{key}]"] = ((p >= 0.5).astype(int) != y).astype(int)
    wcols = [c for c in df if c.startswith("wrong[")]
    df["n_wrong"] = df[wcols].sum(1)
    df["n_wrong_argmax"] = df[[c for c in df if c.startswith("wrong_argmax[")]].sum(1)
    df["p_healthy_mean"] = df[[c for c in df if c.startswith("p_healthy[")]].mean(1)
    per_model = {
        m: [c for c in wcols if c.startswith(f"wrong[{m} ")] for m, _ in MODEL_CFG.values()
    }
    maj_wrong = pd.DataFrame({m: df[c].sum(1) >= 2 for m, c in per_model.items()})
    unstable = pd.DataFrame({m: df[c].sum(1).isin([1, 2]) for m, c in per_model.items()}).any(
        axis=1
    )
    df["group"] = np.where(
        maj_wrong.all(1),
        "hard_all_models",
        np.where(
            unstable, "seeds_disagree", np.where(df.n_wrong == 0, "all_correct", "other_wrong")
        ),
    )

    log.info(f"image quality of {len(df)} test photos")
    q = pd.DataFrame([quality(leaf_root / "test" / r.true / r.file) for r in df.itertuples()])
    df = pd.concat([df, q], axis=1)
    df["err_rate"] = df.n_wrong / len(wcols)
    df.to_csv(out / "per_image.csv", index=False)

    rows = []
    hard, ok = df[df.group == "hard_all_models"], df[df.group == "all_correct"]
    for m in QUALITY:
        df["_q"] = pd.qcut(
            df[m].rank(method="first"), 4, labels=["Q1 (thap)", "Q2", "Q3", "Q4 (cao)"]
        )
        for qi, g in df.groupby("_q", observed=True):
            rows.append(
                {
                    "measure": m,
                    "quartile": qi,
                    "range": f"{g[m].min():.4g} - {g[m].max():.4g}",
                    "n": len(g),
                    "mean_error_rate_9_runs": round(g.err_rate.mean(), 3),
                    "share_hard_all_models": round((g.group == "hard_all_models").mean(), 3),
                }
            )
        rows.append(
            {
                "measure": m,
                "quartile": "hard vs all_correct",
                "range": f"median {hard[m].median():.4g} vs {ok[m].median():.4g}",
                "n": f"{len(hard)} vs {len(ok)}",
                "mean_error_rate_9_runs": None,
                "share_hard_all_models": f"Mann-Whitney p = {mannwhitneyu(hard[m], ok[m]).pvalue:.3g}",
            }
        )
    df.drop(columns="_q", inplace=True)
    pd.DataFrame(rows).to_csv(out / "quality_vs_error.csv", index=False)

    summary = {
        "test_images": len(df),
        "runs": list(cols),
        "decision": "val-chosen threshold on P(healthy) per run",
        "groups": df.group.value_counts().to_dict(),
        "groups_by_true_class": df.groupby(["true", "group"])
        .size()
        .unstack(fill_value=0)
        .to_dict("index"),
        "error_rate_by_true_class": df.groupby("true").err_rate.mean().round(3).to_dict(),
        "error_rate_by_true_class_argmax": (df.groupby("true").n_wrong_argmax.mean() / len(wcols))
        .round(3)
        .to_dict(),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    rev = df[df.group.isin(["hard_all_models", "seeds_disagree"])].sort_values(
        ["group", "n_wrong"], ascending=[True, False]
    )
    rev[["file", "true", "group", "n_wrong", "p_healthy_mean", *QUALITY]].assign(
        review_tag="", note=""
    ).to_csv(out / "review.csv", index=False, encoding="utf-8-sig")
    pages = review_sheets(rev, leaf_root, out)
    log.info(f"{summary['groups']} -> {out} ({len(pages)} review sheets)")


if __name__ == "__main__":
    main()
