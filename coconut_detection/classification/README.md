# classification/: phân loại lá dừa healthy / diseased

Bản đồ thư mục này dành cho người mới đọc. Nhãn healthy/diseased là nhãn của dataset, không phải chẩn đoán nông học.

## Ba mô hình được so sánh

| Vai trò | Mô hình | Code mô hình | Code train | Config chính (data_v4, 1024 px) |
|---|---|---|---|---|
| Đề xuất | YOLO26n-cls (Ultralytics) | `models/yolo26_cls.py` | `training/yolo26_cls.py` | `configs/models/p_yolo26n_cls_v4_r1024_1st_noes.yaml` |
| Baseline | ConvNeXt-Tiny (torchvision) | `models/convnext.py` | `training/convnext.py` | `configs/models/b_convnext_tiny_v4_r1024.yaml` |
| Baseline | EfficientNetV2-S (torchvision) | `models/convnext.py` (hàm `build`, chọn theo `model.arch`) | `training/convnext.py` | `configs/models/b_efficientnetv2s_v4_r1024.yaml` |

YOLO dùng trình train của Ultralytics. Hai baseline dùng chung một file train viết bằng PyTorch Lightning.

## Luồng chạy một thí nghiệm

```
config (configs/*.yaml)
  -> scripts/train.py              # điểm bắt đầu: đọc config, tạo thư mục run, đặt seed
  -> pipeline.py                   # nối các bước bên dưới, giống nhau cho mọi mô hình
       -> preprocessing/images.py  # kiểm tra cấu trúc thư mục ảnh, resize một lần, augmentation
       -> training/<mô hình>.py    # train
       -> evaluation/metrics.py    # accuracy, P/R/F1 từng lớp, macro-F1, ma trận nhầm lẫn
  -> outputs/runs/<run>/           # checkpoint, metrics.json, log
```

Config kế thừa nhau qua `defaults:`. `configs/base.yaml` là gốc; `configs/data/*.yaml` chọn tập dữ liệu; `configs/models/*.yaml` chọn mô hình và cách train.

## Muốn làm gì thì mở file nào

| Việc | File |
|---|---|
| Đổi tham số train (epoch, lr, batch, độ phân giải) | `configs/models/<mô hình>.yaml` |
| Đổi tập dữ liệu | `configs/data/leaf_v4.yaml` |
| Đọc ảnh theo thư mục `<split>/<lớp>/<ảnh>` | `data/image_folder.py` |
| Resize, augmentation | `preprocessing/images.py` |
| Cách tính chỉ số, chọn ngưỡng trên val | `evaluation/metrics.py` (`select_threshold`) |
| Số tham số, FLOPs, tốc độ | `evaluation/cost.py` |
| Train trên Kaggle | `../cloud/scripts/kaggle_kernel.py push --user <tk> --config classification/configs/models/<file>.yaml --seeds 0` |

## Script trong `scripts/`

**Luồng chính**
- `prepare_data.py`: chỉ tiền xử lý, không train.
- `train.py`: train + chấm val/test một run.
- `eval_seeds_v4.py`: chấm val + test cho mọi seed của một mô hình, cùng bộ chỉ số công bằng; ra `per_seed.csv`, `summary.csv` (mean ± std).

**Phân tích (đọc kết quả, không train)**
- `early_stop_sim.py`: mô phỏng dừng sớm trên run đã lưu mọi epoch.
- `epoch_sweep.py`: chấm từng epoch trên val.
- `eval_test_v4.py`: chấm test với lựa chọn đã chốt trên val.
- `diagnose_cls_v4.py`, `error_analysis.py`, `gradcam.py`, `resolution_stats.py`, `relabel_check.py`: chẩn đoán lỗi.
- `compare_runs.py`, `reevaluate.py`: bảng so sánh, chấm lại run cũ.

**Không còn dùng cho kết quả cuối** (giữ để tái lập các bước trước)
- `tune_yolo_cls.py` (Optuna), `make_cv_folds.py`, `score_oof.py` (CV 3 fold, đã bỏ).
- `score_oof.py` và `epoch_sweep.py` chỉ chạy được khi đứng trong thư mục `coconut_detection/`.

## Ví dụ lệnh (chạy từ `coconut_detection/`)

```
python classification/scripts/train.py --config classification/configs/models/b_convnext_tiny_v4_r1024.yaml --seeds 0
python classification/scripts/eval_seeds_v4.py --name convnext_tiny_r1024 --runs "outputs/kaggle/cls_b_convnext_tiny_v4_r1024/outputs/runs/*_s?" --chunk 2
```

`--chunk` là số ảnh mỗi lượt dự đoán của baseline; giảm xuống nếu máy thiếu RAM.
