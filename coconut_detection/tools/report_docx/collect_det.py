import csv, json, glob, os, sys
O = "D:/KLTN_Code/coconut_detection/outputs"
OUT = os.path.join(os.path.dirname(__file__), "det_runs.json")


def epochs(run):
    res = {}
    for f in glob.glob(f"{O}/kaggle/**/{run}/**/results.csv", recursive=True) + glob.glob(f"{O}/sagemaker/**/{run}/**/results.csv", recursive=True):
        st = "stage1" if "stage1_frozen" in f else "final"
        rows = list(csv.DictReader(open(f)))
        if not rows:
            continue
        k = [c for c in rows[0] if "mAP50-95" in c][0]
        best = max(range(len(rows)), key=lambda i: float(rows[i][k]))
        res[st] = {"n": len(rows), "best": best + 1, "best_map": float(rows[best][k])}
    return res


def v4(path):
    d = json.load(open(path))
    out = {"run": os.path.basename(os.path.dirname(path)), "seed": d["seed"], "post": d["postprocess"]["best"], "splits": {}}
    for sp, s in d["splits"].items():
        sp = sp.replace(".txt", "")
        g = {}
        for grp in s["detection"]:
            det, cnt = s["detection"][grp], s["counting"][grp]
            sel = det["at_selected"]
            g[grp] = dict(precision=sel["precision"], recall=sel["recall"], f1=sel["f1"], tp=sel["tp"], fp=sel["fp"], fn=sel["fn"],
                          map50=det["map50"], map50_95=det["map50_95"], map75=det["map75"], ap_medium=det["ap_medium"], ap_large=det["ap_large"],
                          mae=cnt["mae"], rmse=cnt["rmse"], bias=cnt["bias"], mape=cnt["mape"], exact_rate=cnt["exact_rate"],
                          gt_total=cnt["gt_total"], pred_total=cnt["pred_total"], n_images=cnt["n_images"],
                          fixed05=det["at_fixed"][0] if det.get("at_fixed") else None)
        out["splits"][sp] = g
    out["epochs"] = epochs(out["run"])
    return out


def proto(path, label):
    d = json.load(open(path))
    rs = []
    for r in d["runs"]:
        rs.append({"run": r["run"], "label": label, "criterion": r["criterion"], "chosen": r["chosen"], "splits": {"val": r["val"], "test": r["test"]}, "epochs": epochs(r["run"])})
    return rs


runs = {}
for p in sorted(glob.glob(f"{O}/final_evaluation_clahe_once/detection/*/metrics.json")):
    r = v4(p); r["src"] = "final_evaluation_clahe_once"; runs[r["run"]] = r
p = f"{O}/kaggle/d1_frcnn_r50fpn_v4/outputs/runs/20261028-074259_d1_frcnn_r50fpn_v4_s43/metrics.json"
r = v4(p); r["src"] = "kaggle metrics.json (đánh giá trong kernel)"; runs[r["run"]] = r
for f, lab in [("final_protocol_v5/yolo_stage1", "v5 gđ1"), ("final_protocol_v5/yolo_stage2", "v5 gđ2"),
               ("final_protocol_v6/yoloA_3seeds", "v6 A"), ("final_protocol_v6/test_s42/B_last", "v6 B"),
               ("final_protocol_v6/frcnn_3seeds", "v6 FRCNN"), ("final_protocol_v6/df_3seeds", "v6 DF"),
               ("final_protocol_v6/frcnn_dupTK1", "v6 FRCNN trùng"), ("final_protocol_v6/df_s43_dupTK2", "v6 DF trùng"),
               ("final_protocol_v6/yoloA_s44_dupTK1", "v6 A trùng")]:
    for r in proto(f"{O}/{f}/scores.json", lab):
        r["src"] = f
        key = r["run"] + ("|" + lab if lab.startswith("v5") else "")
        runs[key] = r
json.dump(runs, open(OUT, "w"), ensure_ascii=False, indent=1)
for k, r in runs.items():
    t = r["splits"]["test"]["all"]
    print(f"{k:60s} {r.get('label',''):14s} MAE {t['mae']:.3f} F1 {t['f1']:.3f} ep {r['epochs']}")
