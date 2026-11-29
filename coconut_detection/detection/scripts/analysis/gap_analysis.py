import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from detection.evaluation.metrics import counting, gt_boxes, prf_at  # noqa: E402
from detection.inference.fusion import fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions  # noqa: E402
from fp_breakdown import classify, match  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from score_protocol import group_files  # noqa: E402

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
BANDS = ("top", "middle", "bottom", "all")
FP_VERDICTS = "dua_chua_gan | cay_chuoi | cay_khac | tan_mo_mep | box_lech | trung | khong_phai_cay | khong_chac"
FN_VERDICTS = "bi_che | tan_mo_mep | cay_nho_non | tan_dinh_nhau | box_lech | nhan_sai | khong_ro"
COL = {"tp": (80, 190, 60), "fp": (48, 114, 244), "fn": (200, 60, 220), "gt": (200, 70, 160)}


def setting(ch: dict) -> tuple:
    return ch["method"], float(ch["iou"]), float(ch["edge_margin"]), bool(ch["frame_rule"])


def per_image(fused: dict, gts: dict, files: set, conf: float):
    for p in fused["images"]:
        if p["file_name"] not in files:
            continue
        s = np.asarray(p["scores"], dtype=np.float64)
        b = np.asarray(p["boxes"], dtype=np.float64).reshape(-1, 4)[s >= conf]
        s = s[s >= conf]
        gt = gts[p["file_name"]]
        pm, gm = match(b, s, gt)
        yield p["file_name"], b, s, gt, pm, gm


def band(cy, h):
    return np.minimum((np.asarray(cy) / (h / 3)).astype(int), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--runs_root", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--image_root", required=True)
    ap.add_argument(
        "--target", default="test:youtube", help="split:group to explain (test AAA = test:youtube)"
    )
    ap.add_argument(
        "--reference", default="val:youtube", help="split:group to compare with (val CCC)"
    )
    ap.add_argument("--sample_seed", default="s42")
    ap.add_argument("--n_fp", type=int, default=100)
    ap.add_argument("--n_fn", type=int, default=50)
    ap.add_argument("--n_frames", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    sc = json.loads(Path(a.scores).read_text(encoding="utf-8"))
    pr = yaml.safe_load(Path(sc["protocol"]).read_text(encoding="utf-8"))
    grid = pr["postprocess"]["score_grid"]
    coco = {
        sp: json.loads((Path(a.gt) / f"{sp}.json").read_text(encoding="utf-8"))
        for sp in ("val", "test")
    }
    files = {sp: group_files(coco[sp], pr["groups"]) for sp in coco}
    gts = {sp: gt_boxes(coco[sp]) for sp in coco}
    hw = {
        sp: {im["file_name"]: (im["height"], im["width"]) for im in coco[sp]["images"]}
        for sp in coco
    }
    tsp, tg = a.target.split(":")
    rsp, rg = a.reference.split(":")

    rows = []
    for r in sc["runs"]:
        for sp, g in (("val", "thai_lan"), ("test", "thai_lan"), (rsp, rg), (tsp, tg)):
            m = r[sp][g]
            rows.append(
                {
                    "run": r["run"][-3:],
                    "set": f"{sp}:{g}",
                    "conf": r["chosen"][g]["score_thr"],
                    **{
                        k: m[k]
                        for k in (
                            "n_images",
                            "mae",
                            "bias",
                            "f1",
                            "precision",
                            "recall",
                            "gt_total",
                            "pred_total",
                        )
                    },
                }
            )
    with open(out / "gap_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for s in dict.fromkeys(x["set"] for x in rows):
        q = [x for x in rows if x["set"] == s]
        print(
            s,
            {
                k: f"{np.mean([x[k] for x in q]):.3f}±{np.std([x[k] for x in q], ddof=1):.3f}"
                for k in ("mae", "bias", "f1", "precision", "recall")
            },
        )

    bstats, curves, split_rows, fused_cache = [], [], [], {}
    for r in sc["runs"]:
        seed = r["run"][-3:]
        run = next(Path(a.runs_root).glob(f"*{r['run']}"))
        for sp, g in ((tsp, tg), (rsp, rg)):
            ch = r["chosen"][g]
            fused = fuse_predictions(
                load_predictions(run / "predictions" / f"{sp}.json"), *setting(ch)
            )
            if (sp, g) == (tsp, tg):
                fused_cache[seed] = fused
            c = {bd: dict(tp_pred=0, fp=0, tp_gt=0, fn=0) for bd in BANDS}
            for fn_, b, s, gt, pm, gm in per_image(fused, gts[sp], files[sp][g], ch["score_thr"]):
                h = hw[sp][fn_][0]
                pb, gb = band((b[:, 1] + b[:, 3]) / 2, h), band((gt[:, 1] + gt[:, 3]) / 2, h)
                for i, bd in enumerate(BANDS[:3]):
                    for k, v in (
                        ("tp_pred", (pm >= 0) & (pb == i)),
                        ("fp", (pm < 0) & (pb == i)),
                        ("tp_gt", gm & (gb == i)),
                        ("fn", ~gm & (gb == i)),
                    ):
                        c[bd][k] += int(v.sum())
                        c["all"][k] += int(v.sum())
            n = len(files[sp][g])
            for bd in BANDS:
                d = c[bd]
                bstats.append(
                    {
                        "seed": seed,
                        "set": f"{sp}:{g}",
                        "band": bd,
                        **d,
                        "recall": d["tp_gt"] / max(1, d["tp_gt"] + d["fn"]),
                        "precision": d["tp_pred"] / max(1, d["tp_pred"] + d["fp"]),
                        "count_bias_per_img": (d["tp_pred"] + d["fp"] - d["tp_gt"] - d["fn"]) / n,
                    }
                )
            cur = []
            for t in grid:
                cm = counting(coco[sp], fused, t, files=files[sp][g])
                pf = prf_at(coco[sp], fused, t, files=files[sp][g])
                cur.append(
                    {
                        "seed": seed,
                        "set": f"{sp}:{g}",
                        "conf": t,
                        "mae": cm["mae"],
                        "bias": cm["bias"],
                        "f1": pf["f1"],
                        "precision": pf["precision"],
                        "recall": pf["recall"],
                        "chosen": t == ch["score_thr"],
                    }
                )
            curves += cur
            ch_row = next(x for x in cur if x["chosen"])
            best_mae = min(cur, key=lambda x: x["mae"])
            best_f1 = max(cur, key=lambda x: x["f1"])
            split_rows.append(
                {
                    "seed": seed,
                    "set": f"{sp}:{g}",
                    "conf_chosen_on_val": ch["score_thr"],
                    "mae_at_chosen": ch_row["mae"],
                    "f1_at_chosen": ch_row["f1"],
                    "best_conf_for_mae_here": best_mae["conf"],
                    "best_mae_here": best_mae["mae"],
                    "f1_at_that_conf": best_mae["f1"],
                    "best_conf_for_f1_here": best_f1["conf"],
                    "best_f1_here": best_f1["f1"],
                }
            )
    for name, data in (
        ("band_stats.csv", bstats),
        ("conf_curves.csv", curves),
        ("threshold_split.csv", split_rows),
    ):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    sets = [f"{tsp}:{tg}", f"{rsp}:{rg}"]
    names = {sets[0]: f"{tsp} {tg} (target)", sets[1]: f"{rsp} {rg} (reference)"}
    colors = {sets[0]: BLUE, sets[1]: ORANGE}

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    x, wd = np.arange(len(BANDS)), 0.38
    for ax, m in zip(axes, ("recall", "precision", "count_bias_per_img")):
        for i, st in enumerate(sets):
            v = [[q[m] for q in bstats if q["set"] == st and q["band"] == bd] for bd in BANDS]
            xs = x + (i - 0.5) * wd
            ax.bar(xs, [np.mean(q) for q in v], wd * 0.92, color=colors[st], label=names[st])
            for xi, q in zip(xs, v):
                ax.plot([xi] * len(q), q, "o", ms=3.5, color=INK, mfc="white", mew=0.8, zorder=3)
                ax.annotate(
                    f"{np.mean(q):.2f}" if m != "count_bias_per_img" else f"{np.mean(q):+.1f}",
                    (xi, np.mean(q)),
                    xytext=(0, 3 if np.mean(q) >= 0 else -10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color=INK,
                )
        ax.set_xticks(x, ["top (far)", "middle", "bottom (near)", "whole"], fontsize=8)
        ax.set_title(
            {
                "recall": "recall",
                "precision": "precision",
                "count_bias_per_img": "count error per image (pred - GT)",
            }[m],
            fontsize=9,
        )
        if m != "count_bias_per_img":
            ax.set_ylim(0, 1.08)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.grid(axis="y", color="#e7e7e7", lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(
        "Errors by band of the frame (conf / fusion chosen on val); bars = mean of 3 seeds, dots = seeds",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "band_stats.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, m in zip(axes, ("mae", "f1")):
        for st in sets:
            for k, seed in enumerate(dict.fromkeys(q["seed"] for q in curves)):
                q = [c for c in curves if c["set"] == st and c["seed"] == seed]
                ax.plot(
                    [c["conf"] for c in q],
                    [c[m] for c in q],
                    color=colors[st],
                    lw=1.6,
                    label=names[st] if k == 0 else None,
                )
                c0 = next(c for c in q if c["chosen"])
                ax.plot(
                    c0["conf"], c0[m], "o", ms=8, color=colors[st], mec="white", mew=2, zorder=3
                )
        ax.set_xscale("log")
        ax.set_xlabel("confidence threshold (log)", fontsize=8)
        ax.set_title("count MAE" if m == "mae" else "F1 at IoU 0.5", fontsize=9)
        ax.grid(color="#e7e7e7", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(
        "DIAGNOSIS ONLY: metrics vs conf with the fusion chosen on val; one line per seed, "
        "dot = conf chosen on val",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "conf_curves.png", dpi=130)
    plt.close(fig)

    r0 = next(r for r in sc["runs"] if r["run"].endswith(a.sample_seed))
    conf0 = r0["chosen"][tg]["score_thr"]
    fps, fns, per_frame = [], [], {}
    for fn_, b, s, gt, pm, gm in per_image(
        fused_cache[a.sample_seed], gts[tsp], files[tsp][tg], conf0
    ):
        h, w = hw[tsp][fn_]
        kinds = classify(b, pm, gm, gt, w, h)
        fps += [
            {"file": fn_, "box": x, "score": float(v), "kind": k}
            for x, v, k in zip(b, s, kinds)
            if k != "tp"
        ]
        fns += [{"file": fn_, "box": x, "score": "", "kind": "fn"} for x in gt[~gm]]
        per_frame[fn_] = (b, pm, gt, gm)
    rng = np.random.default_rng(0)
    pick = [("FP", fps[i]) for i in rng.choice(len(fps), min(a.n_fp, len(fps)), replace=False)]
    pick += [("FN", fns[i]) for i in rng.choice(len(fns), min(a.n_fn, len(fns)), replace=False)]
    pick = [pick[i] for i in rng.permutation(len(pick))]
    review, key, tiles, cache = [], [], [], {}
    for n, (typ, q) in enumerate(pick, 1):
        img = cache.setdefault(q["file"], cv2.imread(str(Path(a.image_root) / q["file"])))
        b, pm, gt, gm = per_frame[q["file"]]
        hh, ww = img.shape[:2]
        x1, y1, x2, y2 = q["box"]
        bw, bh = x2 - x1, y2 - y1
        vis = img.copy()
        for g in gt:
            cv2.rectangle(vis, tuple(map(int, g[:2])), tuple(map(int, g[2:])), COL["gt"], 1)
        for p in b:
            cv2.rectangle(vis, tuple(map(int, p[:2])), tuple(map(int, p[2:])), (255, 255, 0), 1)
        cv2.rectangle(
            vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 3
        )
        cv = vis[
            int(max(0, y1 - bh)) : int(min(hh, y2 + bh)),
            int(max(0, x1 - bw)) : int(min(ww, x2 + bw)),
        ]
        t = cv2.resize(cv, (300, 300))
        cv2.rectangle(t, (0, 0), (86, 26), (0, 0, 0), -1)
        cv2.putText(t, f"{n} {typ}", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(t)
        review.append(
            {
                "id": n,
                "type": typ,
                "file": Path(q["file"]).stem,
                "x1": round(x1),
                "y1": round(y1),
                "x2": round(x2),
                "y2": round(y2),
                "verdict": "",
                "note": "",
            }
        )
        key.append(
            {
                "id": n,
                "type": typ,
                "score": round(q["score"], 3) if q["score"] != "" else "",
                "kind": q["kind"],
            }
        )
    for i in range(0, len(tiles), 25):
        part = tiles[i : i + 25]
        part += [np.zeros_like(part[0])] * (-len(part) % 5)
        sheet = np.vstack([np.hstack(part[j : j + 5]) for j in range(0, len(part), 5)])
        cv2.imwrite(
            str(out / f"review_sheet_{i // 25 + 1}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
    with open(out / "review.csv", "w", newline="", encoding="utf-8-sig") as f:
        f.write(
            f"# FP verdict: {FP_VERDICTS}\n# FN verdict: {FN_VERDICTS}\n"
            "# yellow thick = box under review; purple thin = GT; cyan thin = predictions\n"
        )
        w = csv.DictWriter(f, fieldnames=list(review[0]))
        w.writeheader()
        w.writerows(review)
    with open(out / "review_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)

    frames = sorted(per_frame)
    for idx in np.unique(np.round(np.linspace(0, len(frames) - 1, a.n_frames)).astype(int)):
        fn_ = frames[idx]
        img = cv2.imread(str(Path(a.image_root) / fn_))
        b, pm, gt, gm = per_frame[fn_]
        vis = img.copy()
        for x in gt[~gm]:
            cv2.rectangle(vis, tuple(map(int, x[:2])), tuple(map(int, x[2:])), COL["fn"], 3)
        for x, j in zip(b, pm):
            cv2.rectangle(
                vis,
                tuple(map(int, x[:2])),
                tuple(map(int, x[2:])),
                COL["tp" if j >= 0 else "fp"],
                2 if j >= 0 else 3,
            )
        errs = [("FP", x) for x, j in zip(b, pm) if j < 0] + [("FN", x) for x in gt[~gm]]
        sel = (
            [errs[i] for i in rng.choice(len(errs), min(6, len(errs)), replace=False)]
            if errs
            else []
        )
        zooms = []
        for typ, (x1, y1, x2, y2) in sel:
            bw, bh = x2 - x1, y2 - y1
            z = vis[int(max(0, y1 - bh)) : int(y2 + bh), int(max(0, x1 - bw)) : int(x2 + bw)]
            z = cv2.resize(z, (240, 240))
            cv2.putText(z, typ, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            zooms.append(z)
        scale = 1440 / vis.shape[1]
        top = cv2.resize(vis, (1440, round(vis.shape[0] * scale)))
        if zooms:
            zooms += [np.zeros_like(zooms[0])] * (6 - len(zooms))
            top = np.vstack([top, np.hstack(zooms)])
        cv2.putText(
            top,
            f"{Path(fn_).stem}  TP green / FP orange / FN magenta  (seed {a.sample_seed}, conf {conf0})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.imwrite(
            str(out / "frames" / f"{Path(fn_).stem}.jpg"), top, [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
    print(out, f"review {len(pick)} (FP {len(fps)} / FN {len(fns)} in seed {a.sample_seed})")


if __name__ == "__main__":
    main()
