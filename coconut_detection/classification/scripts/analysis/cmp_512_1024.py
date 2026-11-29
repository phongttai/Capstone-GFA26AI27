import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score
D = "outputs/analysis/cls_v4_fixed_noes/"
old = pd.read_csv("outputs/analysis/cls_relabel_check/probs.csv").query("split=='val'").drop_duplicates("file").set_index("file")["old"]
runs = {"512_lr0.01": "s0_lr0.01_epochs_val", "1024_lr0.001": "s0_r1024_lr0.001_epochs_val"}
out = []
for name, f in runs.items():
    e = pd.read_csv(D + f + ".csv"); P = pd.read_csv(D + f + "_probs.csv", index_col=0)
    y = (P.label == "healthy").astype(int).values
    num = e[e.epoch != "last"].copy(); num["epoch"] = num.epoch.astype(int)
    late = num[num.epoch >= 30]
    print(f"\n=== {name}: epochs 30-50 macro-F1 {late.macro_f1.mean():.3f} ± {late.macro_f1.std():.3f}, "
          f"AUC {late.auc.mean():.3f} ± {late.auc.std():.3f}, R_h {late.R_h.mean():.2f}")
    peak = str(int(num.loc[num.macro_f1.idxmax(), "epoch"]))
    for ep in [peak, "last"]:
        p = P[ep].values; r = e[e.epoch.astype(str) == ep].iloc[0]
        o = old.reindex(P.index)
        was = (P.label.values == "diseased") & (o.values == "healthy")
        olddis = (P.label.values == "diseased") & (o.values == "diseased")
        h = y == 1
        auc_was = roc_auc_score(np.r_[np.ones(h.sum()), np.zeros(was.sum())], np.r_[p[h], p[was]])
        auc_old = roc_auc_score(np.r_[np.ones(h.sum()), np.zeros(olddis.sum())], np.r_[p[h], p[olddis]])
        for thr_name, t in [("0.5", 0.5), (f"val-best {r.best_thr}", r.best_thr)]:
            yh = (p >= t).astype(int); cm = confusion_matrix(y, yh, labels=[0, 1])
            out.append(dict(run=name, epoch=ep, thr=thr_name, macro_f1=round(f1_score(y, yh, average="macro"), 3),
                            TN_dis=cm[0, 0], FP_dis_as_h=cm[0, 1], FN_h_as_dis=cm[1, 0], TP_h=cm[1, 1],
                            auc=round(r.auc, 3), auc_h_vs_was_h=round(auc_was, 3), auc_h_vs_old_dis=round(auc_old, 3),
                            med_p_val_h=round(np.median(p[h]), 3), mean_p=round(p.mean(), 3)))
    print(f"n val healthy {h.sum()}, was-healthy {was.sum()}, old diseased {olddis.sum()}")
t = pd.DataFrame(out); pd.set_option("display.width", 250); print(t.to_string(index=False))
t.to_csv(D + "cmp_512_vs_1024_val.csv", index=False)
P5 = pd.read_csv(D + runs["512_lr0.01"] + "_probs.csv", index_col=0); P10 = pd.read_csv(D + runs["1024_lr0.001"] + "_probs.csv", index_col=0)
hh = P5.index[P5.label == "healthy"]
c = pd.DataFrame({"p512_last": P5.loc[hh, "last"], "p1024_last": P10.loc[hh, "last"]}).round(3).sort_index()
print("\nval healthy: 512 last >=0.5:", (c.p512_last >= .5).sum(), "| 1024 last >=0.5:", (c.p1024_last >= .5).sum(),
      "| both:", ((c.p512_last >= .5) & (c.p1024_last >= .5)).sum())
print(c.to_string())
c.to_csv(D + "val_healthy_512_vs_1024_last.csv")
