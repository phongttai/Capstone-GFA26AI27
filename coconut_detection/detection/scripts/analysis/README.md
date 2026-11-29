# Analysis scripts (2026-11-03)

The checks run while reviewing the labels and the detection results. None of them trains, and none writes into the
dataset or the label folders. Every script runs from any folder; paths
in the commands are relative to `coconut_detection/` (see `shared/entry.py`).

| # | Script | What it answers | Output |
|---|---|---|---|
| 1 | `box_stats.py` | Is the box convention (size, aspect, overlap, edge boxes) the same for near and far sources? | `outputs/analysis/label_convention/box_stats_by_source.{csv,png}` |
| 2 | `gt_overlay.py` | Do the worst-counted far val frames have crowns without a GT box? | `outputs/analysis/label_convention/gt_check/*.jpg` |
| 3 | `scan_missing_boxes.py` | Which far frames have crowns the model finds but the labels miss? | `outputs/analysis/label_convention/missing_check/` (`missing_candidates.csv` + overlays) |
| 4 | `compare_v4_v5.py` | v4 vs v5 on val, 3 seeds, same NMS/WBF post-processing | `outputs/analysis/compare_v4_v5/` |
| 5 | `rescore_nmswbf.py` | All 14 detection runs re-scored on their ORIGINAL GT (2026-10-28), post-processing NMS/WBF only, chosen on val by MAE | `<run>/metrics_nmswbf.json`, `outputs/detection_summary_{val,test}_nmswbf.{csv,png,json}` |
| 6 | `scan_missing_labels.py` | Whole `dataset_v4`: which frames have crowns without a GT box, or duplicate, thin or tiny GT boxes? | `<out>/label_review.csv` + overlays per group and split |

```
python detection/scripts/analysis/box_stats.py D:/KLTN/UAV/dataset_v4 outputs/analysis/label_convention

python detection/scripts/analysis/gt_overlay.py outputs/kaggle/p_yolo26n_sahi_m30_v5_recipe/s42/outputs/runs/20261102-144653_p_yolo26n_sahi_m30_v5_recipe_s42 D:/KLTN/UAV/dataset_v4 outputs/analysis/label_convention/gt_check 10

python detection/scripts/analysis/scan_missing_boxes.py outputs/sagemaker/coconut-p-yolo26n-sahi-m30-v4-20261028-095753/model/runs/20261028-043837_p_yolo26n_sahi_m30_v4_optuna_s42/ultralytics/weights/best.pt "D:/KLTN/New folder/New folder/youtube_1" outputs/analysis/label_convention/missing_check

python detection/scripts/analysis/compare_v4_v5.py

python detection/scripts/analysis/rescore_nmswbf.py

python detection/scripts/analysis/scan_missing_labels.py --weights outputs/kaggle/p_yolo26n_sahi_m30_v5_recipe/s44/outputs/runs/20261103-011101_p_yolo26n_sahi_m30_v5_recipe_s44/ultralytics/weights/best.pt --out outputs/analysis/label_convention/label_review
```

Notes
- 1-3 read the labels as they are NOW. The far labels were filled on 2026-11-03, so re-running them gives different
  numbers than the first run (fewer missing candidates, more boxes per image). The labels before the fill are in
  `D:/KLTN/label_backup_20261103/`.
- 3 needs the GPU (about 10-15 min for the 358 far frames).
- 6 needs the GPU and reads the labels as they are now; running it again overwrites its output folder's CSV. Candidates
  are not confirmed missing boxes: use weights that did not help to fill the labels, and check the overlays by eye.
- 5 never reads the current labels: the GT is the frozen copy `data/uav_v4/_eval_gt_20261028_original/`, the GT every
  run was evaluated on. It reads each run's saved raw predictions (`predictions/val.json`, `test.json`) and
  `config.yaml`; no inference. Running it again rewrites `metrics_nmswbf.json` and the `_nmswbf` tables with the same
  numbers.
- The official per-run tool is `detection/scripts/rescore.py` (one run, writes `metrics_rescored.json`, GT from the
  `data/uav_v4/_eval` cache); `detection/scripts/evaluate_runs.py aggregate` builds the summary tables.
