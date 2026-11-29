from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

SPLITS = ("val.txt", "test.txt")


def read_csv(p: Path) -> pd.DataFrame:
    with open(p, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return pd.DataFrame(rows[1:], columns=rows[0])


def det_rows(eval_dir: Path, runs: list[str]) -> dict[str, list[dict]]:
    out = {k: [] for k in ("runs", "fixed", "search", "per_image", "speed")}
    for r in runs:
        name = Path(r).name
        m = json.loads((eval_dir / "detection" / name / "metrics.json").read_text(encoding="utf-8"))
        b = m["postprocess"]["best"]
        base = {"experiment": m["experiment"], "seed": m["seed"], "run": name}
        sel = {
            "fusion": b["method"],
            "fusion_iou": b["iou"],
            "conf": b["score_thr"],
            "val_MAE_at_choice": b["mae"],
        }
        for lf in SPLITS:
            s = m["splits"][lf]
            for g, det in s["detection"].items():
                a, c = det["at_selected"], s["counting"][g]
                out["runs"].append(
                    {
                        **base,
                        "split": Path(lf).stem,
                        "group": g,
                        **sel,
                        "precision": a["precision"],
                        "recall": a["recall"],
                        "F1": a["f1"],
                        "TP": a["tp"],
                        "FP": a["fp"],
                        "FN": a["fn"],
                        "mAP50": det["map50"],
                        "mAP50_95": det["map50_95"],
                        "mAP75": det.get("map75"),
                        "AP_small": det.get("ap_small"),
                        "AP_medium": det.get("ap_medium"),
                        "AP_large": det.get("ap_large"),
                        "n_images": c["n_images"],
                        "MAE": c["mae"],
                        "RMSE": c["rmse"],
                        "bias": c["bias"],
                        "MAPE_%": c["mape"],
                        "n_gt_zero": c.get("n_gt_zero"),
                        "exact_rate": c["exact_rate"],
                        "GT_total": c["gt_total"],
                        "pred_total": c["pred_total"],
                        "total_abs_diff": c["total_abs_diff"],
                    }
                )
                for f in det["at_fixed"]:
                    out["fixed"].append(
                        {
                            **base,
                            "split": Path(lf).stem,
                            "group": g,
                            "conf": f["score_thr"],
                            "precision": f["precision"],
                            "recall": f["recall"],
                            "F1": f["f1"],
                            "TP": f["tp"],
                            "FP": f["fp"],
                            "FN": f["fn"],
                        }
                    )
            pi = eval_dir / "detection" / name / f"{Path(lf).stem}_per_image.csv"
            for row in read_csv(pi).to_dict("records"):
                out["per_image"].append({**base, "split": Path(lf).stem, **row})
        for gr in m["postprocess"]["grid"]:
            out["search"].append(
                {
                    **base,
                    **gr,
                    "chosen": gr["method"] == b["method"]
                    and gr["iou"] == b["iou"]
                    and gr["score_thr"] == b["score_thr"],
                }
            )
        sp = json.loads((ROOT / r / "metrics.json").read_text(encoding="utf-8")).get("speed")
        if sp:
            lat = sp["latency"]
            out["speed"].append(
                {
                    **base,
                    "device": sp["device"],
                    "batch": sp["batch_size"],
                    "warmup": sp["warmup"],
                    "repeats": sp["repeats"],
                    "CLAHE": bool(sp.get("clahe")),
                    "FPS_all_frames": sp["fps"],
                    **{f"{k}_median_ms": v["median_ms"] for k, v in lat.items()},
                    "peak_GPU_mem_MB": sp.get("peak_gpu_mem_mb"),
                    "image_sizes": "; ".join(
                        "x".join(map(str, s[::-1])) for s in sp["image_sizes"]
                    ),
                }
            )
    return out


def cls_rows(runs: list[str]) -> tuple[list[dict], list[dict]]:
    rows, per_class = [], []
    for r in runs:
        run = ROOT / r
        m = json.loads((run / "metrics_threshold.json").read_text(encoding="utf-8"))
        t, cost = m["threshold"], m["cost"]
        for split in ("val", "test"):
            for mode, x in (
                ("argmax", m[split]),
                (
                    f"val threshold {t['threshold']:g} on P({t['class']})",
                    m[split]["at_val_threshold"],
                ),
            ):
                names, cm = x["class_names"], x["confusion_matrix"]
                rows.append(
                    {
                        "experiment": m["experiment"],
                        "seed": run.name.rsplit("_s", 1)[1],
                        "run": run.name,
                        "split": split,
                        "decision": mode,
                        "accuracy": x["accuracy"],
                        "macro_precision": x["macro_precision"],
                        "macro_recall": x["macro_recall"],
                        "macro_F1": x["macro_f1"],
                        "classes (rows true, cols pred)": " / ".join(names),
                        **{
                            f"cm[{names[i]}->{names[j]}]": cm[i][j]
                            for i in range(len(names))
                            for j in range(len(names))
                        },
                        "n_images": sum(map(sum, cm)),
                        "params_M": cost["params_m"],
                        "GFLOPs": cost["gflops"],
                        "latency_median_ms": cost["latency_ms"]["median"],
                        "latency_device": cost["device"],
                    }
                )
                for c, v in x["per_class"].items():
                    per_class.append(
                        {
                            "experiment": m["experiment"],
                            "run": run.name,
                            "split": split,
                            "decision": mode,
                            "class": c,
                            **v,
                        }
                    )
    return rows, per_class


PAPER = [
    (
        "Fu et al. 2026, Front. Plant Sci. 17, doi:10.3389/fpls.2026.1958828",
        "d1_frcnn_r50fpn_v4",
        {
            "mAP50 %": (98.4, 84.8),
            "mAP50_95": (0.669, 0.526),
            "P @0.5": (0.942, 0.878),
            "R @0.5": (0.956, 0.760),
            "F1 @0.5": (0.949, 0.815),
            "count deviation (trees)": (48, 156),
        },
    ),
    (
        "Fu et al. 2026, Front. Plant Sci. 17, doi:10.3389/fpls.2026.1958828",
        "d2_deepforest_finetune_v4",
        {
            "mAP50 %": (84.8, 57.0),
            "mAP50_95": (0.622, 0.375),
            "P @0.5": (0.908, 0.795),
            "R @0.5": (0.927, 0.642),
            "F1 @0.5": (0.917, 0.710),
            "count deviation (trees)": (131, 290),
        },
    ),
]
PAPER_CLS_FULL = {
    "cls_convnext_tiny_richter": {
        "acc_ft": 0.88800,
        "f1_ft": 0.84485,
        "acc_tl": 0.86131,
        "f1_tl": 0.81513,
        "rank_acc": 1,
        "rank_avg": 8,
        "params_M": 27.82,
    },
    "cls_efficientnetv2s_richter": {
        "acc_ft": 0.88738,
        "f1_ft": 0.84753,
        "acc_tl": 0.86772,
        "f1_tl": 0.81854,
        "rank_acc": 2,
        "rank_avg": 3,
        "params_M": 20.33,
    },
}
PAPER_CLS = {k: v["acc_ft"] for k, v in PAPER_CLS_FULL.items()}


def _ms(v: list[float]) -> str:
    import statistics as st

    return f"{st.mean(v):.3f} ± {st.stdev(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def paper_rows(eval_dir: Path, det_runs: list[str], cls_runs: list[str]) -> list[dict]:
    rows = []
    for src, exp, paper in PAPER:
        ms = [
            json.loads(
                (eval_dir / "detection" / Path(r).name / "metrics.json").read_text(encoding="utf-8")
            )
            for r in det_runs
            if Path(r).name.rsplit("_s", 1)[0].endswith(exp)
        ]
        alls = [m["splits"]["test.txt"]["detection"]["all"] for m in ms]
        cnt = [m["splits"]["test.txt"]["counting"]["all"] for m in ms]
        f5 = [[x for x in a["at_fixed"] if x["score_thr"] == 0.5][0] for a in alls]
        ours = {
            "mAP50 %": [a["map50"] * 100 for a in alls],
            "mAP50_95": [a["map50_95"] for a in alls],
            "P @0.5": [f["precision"] for f in f5],
            "R @0.5": [f["recall"] for f in f5],
            "F1 @0.5": [f["f1"] for f in f5],
            "count deviation (trees)": [abs(f["fp"] - f["fn"]) for f in f5],
        }
        extra = {
            "P @val conf": [a["at_selected"]["precision"] for a in alls],
            "R @val conf": [a["at_selected"]["recall"] for a in alls],
            "F1 @val conf": [a["at_selected"]["f1"] for a in alls],
            "count deviation @val conf (trees)": [c["total_abs_diff"] for c in cnt],
            "MAE @val conf": [c["mae"] for c in cnt],
        }
        for k, (sp, de) in paper.items():
            rows.append(
                {
                    "source": src,
                    "model": exp,
                    "metric": k,
                    "paper sparse": sp,
                    "paper dense": de,
                    "ours test (seeds)": _ms(ours[k]),
                    "n_seeds": len(ms),
                }
            )
        for k, v in extra.items():
            rows.append(
                {
                    "source": "ours only (no paper value)",
                    "model": exp,
                    "metric": k,
                    "ours test (seeds)": _ms(v),
                    "n_seeds": len(ms),
                }
            )
    for exp, acc in PAPER_CLS.items():
        ms = [
            json.loads((ROOT / r / "metrics_threshold.json").read_text(encoding="utf-8"))
            for r in cls_runs
            if Path(r).name.rsplit("_s", 1)[0].endswith(exp)
        ]
        rows.append(
            {
                "source": "Richter & Kim 2025, Sci. Rep. 15:18973, doi:10.1038/s41598-025-03235-w",
                "model": exp,
                "metric": "accuracy (paper: mean of 18 leaf datasets)",
                "paper mean 18 datasets": acc,
                "ours test (seeds)": _ms([m["test"]["accuracy"] for m in ms])
                + " (argmax); "
                + _ms([m["test"]["at_val_threshold"]["accuracy"] for m in ms])
                + " (val threshold)",
                "n_seeds": len(ms),
            }
        )
    return rows


NAMES = {
    "d1_frcnn_r50fpn_v4": ("Faster R-CNN R50-FPN", "baseline (reproduced, Fu 2026 recipe)"),
    "d2_deepforest_finetune_v4": (
        "DeepForest (RetinaNet), fine-tuned",
        "baseline (reproduced, Fu 2026 recipe)",
    ),
    "p_yolo26n_clahe_v4": ("YOLO26n v1 (CLAHE, tiles 640 far)", "proposed (ours)"),
    "p_yolo26n_sahi_v4_optuna": ("YOLO26n SAHI m20", "proposed (ours)"),
    "p_yolo26n_sahi_m30_v4_optuna": ("YOLO26n SAHI m30 v4", "proposed (ours)"),
    "p_yolo26n_sahi_m30_v5_recipe": ("YOLO26n SAHI m30 v5 (recipe)", "proposed (ours)"),
    "cls_convnext_tiny_richter": (
        "ConvNeXt-Tiny",
        "baseline (reproduced, Richter & Kim 2025 recipe)",
    ),
    "cls_efficientnetv2s_richter": (
        "EfficientNetV2-S",
        "baseline (reproduced, Richter & Kim 2025 recipe)",
    ),
    "cls_p_yolo26n_optuna": ("YOLO26n-cls", "proposed (ours)"),
}


def overview(
    eval_dir: Path, det_runs: list[str], cls_runs: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    import numpy as np

    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"  # noqa: E731
    det = []
    for src, exp, paper in PAPER:
        for i, forest in enumerate(("sparse plantation", "dense plantation")):
            det.append(
                {
                    "group": "1. paper (Fu et al. 2026, Table 7)",
                    "model": NAMES[exp][0],
                    "seeds": "-",
                    "data / test": f"pine, UAV 0.06 m, {forest}",
                    "confidence": "0.5",
                    **{k: v[i] for k, v in paper.items()},
                }
            )
    by_exp: dict[str, list[dict]] = {}
    for r in det_runs:
        m = json.loads(
            (eval_dir / "detection" / Path(r).name / "metrics.json").read_text(encoding="utf-8")
        )
        by_exp.setdefault(m["experiment"], []).append(m)
    for exp, runs in by_exp.items():
        role = NAMES[exp][1]
        grp = (
            "2. ours: baseline as in the paper"
            if role.startswith("baseline")
            else "3. ours: YOLO26 (proposed)"
        )
        t = [m["splits"]["test.txt"] for m in runs]
        a = [s["detection"]["all"] for s in t]
        f5 = [[x for x in d["at_fixed"] if x["score_thr"] == 0.5][0] for d in a]
        sel = [d["at_selected"] for d in a]
        c = {g: [s["counting"][g] for s in t] for g in ("all", "near", "far")}
        common = {
            "group": grp,
            "model": NAMES[exp][0],
            "seeds": len(runs),
            "data / test": "coconut UAV, test 149 frames",
            "mAP50 %": ms([d["map50"] * 100 for d in a]),
            "mAP50_95": ms([d["map50_95"] for d in a]),
            "mAP75": ms([d["map75"] for d in a]),
        }
        det.append(
            {
                **common,
                "confidence": "0.5 (paper setting)",
                "P @0.5": ms([x["precision"] for x in f5]),
                "R @0.5": ms([x["recall"] for x in f5]),
                "F1 @0.5": ms([x["f1"] for x in f5]),
                "count deviation (trees)": ms([abs(x["fp"] - x["fn"]) for x in f5]),
                "TP": ms([x["tp"] for x in f5]),
                "FP": ms([x["fp"] for x in f5]),
                "FN": ms([x["fn"] for x in f5]),
            }
        )
        det.append(
            {
                **common,
                "confidence": "chosen on val: "
                + ", ".join(
                    f"{m['postprocess']['best']['method'].upper()} {m['postprocess']['best']['iou']:g} / "
                    f"{m['postprocess']['best']['score_thr']:g}"
                    for m in runs
                ),
                "P @0.5": ms([x["precision"] for x in sel]),
                "R @0.5": ms([x["recall"] for x in sel]),
                "F1 @0.5": ms([x["f1"] for x in sel]),
                "count deviation (trees)": ms([x["total_abs_diff"] for x in c["all"]]),
                "TP": ms([x["tp"] for x in sel]),
                "FP": ms([x["fp"] for x in sel]),
                "FN": ms([x["fn"] for x in sel]),
                "MAE": ms([x["mae"] for x in c["all"]]),
                "RMSE": ms([x["rmse"] for x in c["all"]]),
                "bias": ms([x["bias"] for x in c["all"]]),
                "MAPE %": ms([x["mape"] for x in c["all"]]),
                "exact %": ms([100 * x["exact_rate"] for x in c["all"]]),
                "MAE near": ms([x["mae"] for x in c["near"]]),
                "MAE far": ms([x["mae"] for x in c["far"]]),
                "F1 near": ms([s["detection"]["near"]["at_selected"]["f1"] for s in t]),
                "F1 far": ms([s["detection"]["far"]["at_selected"]["f1"] for s in t]),
            }
        )
    det_df = (
        pd.DataFrame(det)
        .rename(columns={"P @0.5": "P", "R @0.5": "R", "F1 @0.5": "F1"})
        .fillna("-")
    )

    cls = []
    for e, v in PAPER_CLS_FULL.items():
        for stage, a, f in (
            ("after fine-tuning (FT)", v["acc_ft"], v["f1_ft"]),
            ("transfer learning only", v["acc_tl"], v["f1_tl"]),
        ):
            cls.append(
                {
                    "group": "1. paper (Richter & Kim 2025, Table 8)",
                    "model": NAMES[e][0],
                    "seeds": "5 iterations",
                    "data / test": f"mean of 18 public leaf datasets (3-38 classes), {stage}",
                    "decision": "argmax",
                    "accuracy": f"{a:.4f}",
                    "F1 (paper; averaging not stated)": f"{f:.4f}",
                    "rank (Table 9)": f"{v['rank_acc']} by mean acc, {v['rank_avg']} by mean rank"
                    if "FT" in stage
                    else "-",
                    "params_M": f"{v['params_M']:.2f}",
                }
            )
    by_c: dict[str, list[dict]] = {}
    for r in cls_runs:
        m = json.loads((ROOT / r / "metrics_threshold.json").read_text(encoding="utf-8"))
        by_c.setdefault(m["experiment"], []).append(m)
    for exp, runs in by_c.items():
        grp = (
            "2. ours: baseline as in the paper"
            if NAMES[exp][1].startswith("baseline")
            else "3. ours: YOLO26 (proposed)"
        )
        for label, get in (
            ("argmax", lambda m: m["test"]),
            ("threshold chosen on val", lambda m: m["test"]["at_val_threshold"]),
        ):
            xs = [get(m) for m in runs]
            cms = []
            for x in xs:
                n, cm = x["class_names"], x["confusion_matrix"]
                p, q = n.index("diseased"), 1 - n.index("diseased")
                cms.append((cm[p][p], cm[p][q], cm[q][p], cm[q][q]))
            tp, fn, fp, tn = (np.array(v, float) for v in zip(*cms))
            cls.append(
                {
                    "group": grp,
                    "model": NAMES[exp][0],
                    "seeds": len(runs),
                    "data / test": "coconut leaf v2_2, test 253 (158 diseased / 95 healthy)",
                    "decision": label,
                    "accuracy": ms([x["accuracy"] for x in xs]),
                    "macro_F1": ms([x["macro_f1"] for x in xs]),
                    "P (diseased)": ms(tp / np.maximum(tp + fp, 1)),
                    "R (diseased)": ms(tp / np.maximum(tp + fn, 1)),
                    "F1 (diseased)": ms(2 * tp / np.maximum(2 * tp + fp + fn, 1)),
                    "specificity": ms(tn / np.maximum(tn + fp, 1)),
                    "TP": ms(tp),
                    "FN": ms(fn),
                    "FP": ms(fp),
                    "TN": ms(tn),
                    "params_M": f"{runs[0]['cost']['params_m']:.2f}",
                    "GFLOPs": f"{runs[0]['cost']['gflops']:.2f}",
                }
            )
    return det_df, pd.DataFrame(cls).fillna("-")


def table_png(df: pd.DataFrame, title: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(min(2.0 + 1.25 * len(df.columns), 40), 0.5 * len(df) + 1.2))
    ax.axis("off")
    tb = ax.table(
        cellText=df.astype(str).values, colLabels=list(df.columns), loc="center", cellLoc="center"
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(7)
    tb.scale(1, 1.5)
    ax.set_title(title, fontsize=10)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def readme(cfg_path: Path, cfg: dict) -> pd.DataFrame:
    d = cfg["detection"]
    lines = [
        ("Evaluation config", cfg_path.as_posix()),
        (
            "Detection GT",
            f"{d['gt']} (frozen labels of 2026-10-28, NOT the 2026-11-03 filled labels)",
        ),
        (
            "Detection protocol",
            "fusion (NMS / WBF), fusion IoU and confidence chosen on VAL by count MAE "
            "(F1 at IoU 0.5 breaks ties), same grid for every model, applied unchanged to TEST",
        ),
        (
            "Grid",
            f"methods {d['postprocess']['methods']}, IoU {d['postprocess']['iou_grid']}, "
            f"conf {d['postprocess']['score_grid']}",
        ),
        (
            "Matching",
            "TP / FP / FN: one-to-one by score at IoU >= 0.5; a second box on a crown is FP (double count). "
            "Detection has no TN",
        ),
        ("mAP", "pycocotools COCOeval, maxDets 300"),
        (
            "Counting",
            "per frame: MAE, RMSE, bias (pred - GT), MAPE on frames with GT > 0, exact_rate = share of "
            "frames with the exact count",
        ),
        ("Groups", "near = thai_lan; far = youtube_1 groups (Images_*); chinese is train-only"),
        (
            "YOLO26 predictions",
            "re-made 2026-11-10 with CLAHE once per frame, tiles cut from the enhanced frame "
            "(as in training); Faster R-CNN / DeepForest: the runs' own predictions (raw frames)",
        ),
        (
            "det_speed_cloud",
            "each run's own benchmark on the cloud GPU it trained on (T4 / L40S differ): NOT comparable "
            "across runs; YOLO timings there are from the old per-tile CLAHE code",
        ),
        (
            "cpu_speed",
            "outputs/report/cpu_speed.csv (local i7-1260P, s42 runs, older code: per-tile CLAHE for YOLO, "
            "warm-up 1, 2 timed passes); the 2026-11-10 CPU re-run was stopped",
        ),
        (
            "Classification",
            "Leaf/dataset_split_v2_2; positive class for P / R / F1 = diseased (eval config); decision "
            "threshold chosen on VAL by macro-F1; test support 158 diseased / 95 healthy",
        ),
        (
            "paper_vs_ours",
            "Fu 2026: pine plantations (sparse / dense), 0.06 m GSD, P / R / F1 at score 0.5, count "
            "deviation = total trees vs reference. Richter & Kim 2025: mean of 18 public leaf datasets. "
            "Species, GSD, data and protocol differ: shows whether the pipeline is plausible, not which is better",
        ),
        (
            "Not final",
            "All numbers use the old UAV labels; final thesis numbers need the re-labelled data + retraining",
        ),
    ]
    return pd.DataFrame(lines, columns=["item", "value"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="outputs/final_evaluation_clahe_once")
    ap.add_argument("--config", default="detection/configs/evaluation/final_eval_clahe_once.yaml")
    a = ap.parse_args()
    ev, cfg_path = Path(a.eval), Path(a.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    det = det_rows(ev, cfg["detection"]["runs"])
    cls, cls_pc = cls_rows(cfg["classification"]["runs"])
    ov_det, ov_cls = overview(ev, cfg["detection"]["runs"], cfg["classification"]["runs"])
    for name, df, title in (
        (
            "overview_detection",
            ov_det,
            "Detection / counting (test): paper -> our baselines -> YOLO26",
        ),
        (
            "overview_classification",
            ov_cls,
            "Classification (test): paper -> our baselines -> YOLO26",
        ),
    ):
        df.to_csv(ev / f"{name}.csv", index=False, encoding="utf-8-sig")
        table_png(df, title, ev / f"{name}.png")
    sheets = {
        "README": readme(cfg_path, cfg),
        "overview_detection": ov_det,
        "overview_classification": ov_cls,
        "paper_vs_ours": pd.DataFrame(
            paper_rows(ev, cfg["detection"]["runs"], cfg["classification"]["runs"])
        ),
        "det_summary_test": read_csv(ev / "detection_summary_test.csv"),
        "det_summary_val": read_csv(ev / "detection_summary_val.csv"),
        "det_runs": pd.DataFrame(det["runs"]),
        "det_fixed_thr": pd.DataFrame(det["fixed"]),
        "det_val_search": pd.DataFrame(det["search"]),
        "det_per_image": pd.DataFrame(det["per_image"]),
        "det_speed_cloud": pd.DataFrame(det["speed"]),
    }
    cpu = Path("outputs/report/cpu_speed.csv")
    if cpu.exists():
        sheets["cpu_speed"] = pd.read_csv(cpu)
    sheets["cls_runs"], sheets["cls_per_class"] = pd.DataFrame(cls), pd.DataFrame(cls_pc)
    t11 = ROOT.parent / "docs" / "ref_richter2025_table11.csv"
    if t11.exists():
        sheets["paper_richter_per_dataset"] = pd.read_csv(t11, skiprows=1)
    if (ev / "classification_summary_test.csv").exists():
        sheets["cls_summary"] = read_csv(ev / "classification_summary_test.csv")
    out = ev / "full_results.xlsx"
    with pd.ExcelWriter(out, engine="xlsxwriter") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name, index=False)
            ws = w.sheets[name]
            ws.freeze_panes(1, 0)
            ws.autofilter(0, 0, max(len(df), 1), max(len(df.columns) - 1, 0))
            for i, col in enumerate(df.columns):
                width = max([len(str(col))] + [len(str(v)) for v in df[col].head(200)])
                ws.set_column(i, i, min(max(width + 2, 8), 60))
    for name, df in sheets.items():
        print(f"{name}: {len(df)} rows")
    print(out)


if __name__ == "__main__":
    main()
