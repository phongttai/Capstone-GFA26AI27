# coconut_detection: phát hiện, đếm cây dừa từ ảnh UAV và phân loại lá

PyTorch. Bộ mô hình lấy theo `../docs/baseline_decision.md`.

| Nhiệm vụ | Baseline | Đề xuất |
|---|---|---|
| Phát hiện + đếm | Faster R-CNN R50-FPN · DeepForest (zero-shot / fine-tune), theo Fu et al. 2026 | YOLO26 |
| Phân loại lá | ConvNeXt-Tiny (mô hình tốt nhất của Richter & Kim 2025), giao thức của bài | YOLO26-cls |

Người mới đọc nên bắt đầu từ bản đồ của từng mô hình: [`detection/README.md`](detection/README.md) (phát hiện + đếm) và [`classification/README.md`](classification/README.md) (phân loại lá).

## Cấu trúc
```
coconut_detection/
├── detection/        # PHÁT HIỆN + ĐẾM
│   ├── configs/      #   base.yaml, data/ (uav_v4, split_v4), models/, tuning/
│   ├── data/         #   labels.py (đọc nhãn YOLO), split.py (chia v4)
│   ├── preprocessing/#   variants.py (raw | clahe), clahe.py, một file định dạng cho mỗi mô hình, eval_gt.py
│   ├── models/       #   faster_rcnn, deepforest, yolo26: kiến trúc + nạp checkpoint + Predictor
│   ├── training/     #   Lightning (faster_rcnn), trainer của DeepForest, Ultralytics (yolo26)
│   ├── evaluation/   #   metrics (pycocotools, sklearn), postprocess (chọn ngưỡng + NMS/WBF trên val), speed, visualize
│   ├── inference/    #   predictor, predict (box thô), fusion (ensemble-boxes)
│   ├── deployment/   #   dịch vụ đếm, ảnh/video/camera, API, export
│   └── scripts/      #   build_split, prepare_data, train, tune_yolo, evaluate_runs, deploy
├── classification/   # PHÂN LOẠI LÁ: configs/ data/ preprocessing/ models/ training/ evaluation/ scripts/
├── shared/           # config, run, W&B, Lightning, Ultralytics + Optuna, runner (dùng chung)
├── cloud/            # kaggle/, aws/, scripts/, configs/ (sagemaker, sync; mặc định TẮT)
├── data/             # đầu ra preprocessing (tự sinh)
├── outputs/          # runs/, tuning/
└── _legacy_v1/       # code cũ, chỉ để đối chiếu (có thể xóa)
```
Mỗi detector gồm ba phần riêng nối qua `detection/registry.py`: `preprocessing/<m>.py`, `models/<m>.py`, `training/<m>.py`.

## Dữ liệu detection
- Nhãn làm thủ công trước preprocessing; ảnh trùng/lỗi đã lọc thủ công, code không lọc lại.
- Chia v4 (`detection/configs/data/split_v4.yaml` → `../UAV/dataset_v4`, hardlink):
  - chinese: hết vào train.
  - Thái và youtube_1: mỗi chuỗi ảnh (Thái: dataset_1, dataset_2; youtube_1: từng folder video) sắp theo số frame,
    chia liên tục train | val | test theo 8/1/1, bỏ `gap` = 5 frame trước val và trước test.
  - Không dùng: Images_DDD, youtube_2.
- Phiên bản ảnh (`data.variant` + `preprocess.tiles`):
  - `raw`: baseline, đúng cách của họ.
  - `clahe` (YOLO26): CLAHE → chia train/val/test → tile youtube_1.
- Tiling (đã duyệt 2026-10-27, thư viện SAHI):
  - Chỉ tile ảnh **train** của youtube_1; chinese và Thái là ảnh gần nên không tile.
  - Box bị cắt được giữ nếu còn ≥ 50% diện tích trong tile.
  - YOLO26: tile 640 px, chồng 25%; không tile Images_4/5/7 (ảnh 2720 px, cây đã lớn).
  - Baseline: tile 512 px, chồng 25% như Fu 2026, chỉ trên youtube_1.
  - val/test giữ nguyên ảnh: lúc suy luận, ảnh youtube_1 được dự đoán cả khung + từng tile, rồi gộp bằng fusion đã chọn trên val, nên không đếm trùng; chấm điểm trên ảnh gốc.
  - Đối chứng: `p_yolo26n_notile.yaml` (cùng mọi thứ, không tile).
- YOLO26 tăng cường trong lúc train bằng Ultralytics (mosaic, mixup, hsv, flip, scale, multi-scale), không ghi ra đĩa.
- Mọi mô hình được chấm trên cùng ground truth ở độ phân giải gốc (`data/uav_v4/_eval`).

## Chạy
```
pip install -r requirements.txt                    # wandb login một lần
python detection/scripts/build_split.py            # tạo UAV/dataset_v4 (một lần)
python detection/scripts/prepare_data.py --all
python detection/scripts/train.py --config detection/configs/models/d1_faster_rcnn_r50fpn.yaml --seeds 0 1 2
python detection/scripts/train.py --config detection/configs/models/p_yolo26n.yaml
python detection/scripts/tune_yolo.py --config detection/configs/tuning/yolo26n_optuna.yaml
python detection/scripts/evaluate_runs.py aggregate --split test.txt
python detection/scripts/deploy.py count --run outputs/runs/<run> --source <ảnh> --out outputs/deploy/demo [--tiled]
python classification/scripts/train.py --config classification/configs/models/convnext_tiny_richter.yaml --seeds 0 1 2 3 4
python classification/scripts/tune_yolo_cls.py --config classification/configs/tuning/yolo26n_cls_optuna.yaml
# Kaggle: cloud/scripts/kaggle_push.py, cloud/scripts/kaggle_kernel.py  (--config detection/configs/models/...)
# AWS:    cloud/scripts/s3_push.py, cloud/scripts/sagemaker_job.py
```
Cho Kaggle/SageMaker, `--config` phải bắt đầu bằng `detection/` hoặc `classification/` để chọn đúng script.
