# detection/: phát hiện và đếm cây dừa trên ảnh UAV

Bản đồ thư mục này dành cho người mới đọc. Bản đánh giá cuối dùng split v6 và giao thức `configs/evaluation/protocol_v6.yaml`.

## Ba mô hình được so sánh

Mỗi mô hình có đúng ba phần riêng, nối với nhau qua `registry.py`:

| Vai trò | Mô hình | Chuẩn bị dữ liệu | Mô hình + nạp checkpoint | Train | Config chính (v6) |
|---|---|---|---|---|---|
| Đề xuất | YOLO26n (Ultralytics) | `preprocessing/yolo26.py` | `models/yolo26.py` | `training/yolo26.py` | `configs/models/p_yolo26n_v6_A.yaml` |
| Baseline | Faster R-CNN R50-FPN (torchvision) | `preprocessing/faster_rcnn.py` | `models/faster_rcnn.py` | `training/faster_rcnn.py` | `configs/models/d1_faster_rcnn_r50fpn_v6_yoloprep_e40.yaml` (bảng chính; bản gốc dừng sớm: `d1_faster_rcnn_r50fpn_v6.yaml`) |
| Baseline | DeepForest (RetinaNet) | `preprocessing/deepforest.py` | `models/deepforest.py` | `training/deepforest.py` | `configs/models/d2_deepforest_finetune_v6_yoloprep_e40.yaml` (bảng chính; bản gốc dừng sớm: `d2_deepforest_finetune_v6.yaml`) |

Muốn sửa một mô hình thì chỉ mở ba file trên hàng của nó; các mô hình khác không bị ảnh hưởng.

## Luồng chạy một thí nghiệm

```
config (configs/*.yaml)
  -> scripts/train.py                  # điểm bắt đầu: đọc config, tạo thư mục run, đặt seed
  -> pipeline.py                       # cùng một chuỗi cho mọi mô hình:
       -> preprocessing/variants.py    #   chọn bản ảnh: raw hoặc CLAHE (+ cắt tile)
       -> preprocessing/<mô hình>.py   #   đổi nhãn sang định dạng mô hình đọc được
       -> training/<mô hình>.py        #   train
       -> inference/predict.py         #   dự đoán box thô (chưa gộp) trên val/test
       -> inference/fusion.py          #   gộp box trùng (NMS / WBF / core_nms) để mỗi cây đếm một lần
       -> evaluation/postprocess.py    #   chọn ngưỡng confidence + cách gộp trên VAL
       -> evaluation/metrics.py        #   P / R / F1, mAP, MAE / RMSE đếm, trên ảnh gốc
  -> outputs/runs/<run>/               # checkpoint, predictions/, metrics.json, figures/
```

Config kế thừa nhau qua `defaults:`. `configs/base.yaml` là gốc; `configs/data/` chọn split; `configs/models/` chọn mô hình; `configs/evaluation/` là giao thức chấm điểm.

## Muốn làm gì thì mở file nào

| Việc | File |
|---|---|
| Đổi tham số train | `configs/models/<mô hình>.yaml` |
| Cách chia train / val / test | `configs/data/split_v6.yaml` (luật), `data/split.py` (code), `scripts/build_split.py` (chạy) |
| Đọc nhãn YOLO | `data/labels.py` |
| CLAHE | `preprocessing/clahe.py` |
| Cắt tile khi train, ghép tile khi dự đoán | `preprocessing/variants.py`, `inference/predict.py` |
| Gộp box trùng | `inference/fusion.py` |
| Chọn ngưỡng trên val | `evaluation/postprocess.py` |
| Chỉ số detection + đếm | `evaluation/metrics.py` |
| Đo tốc độ | `evaluation/speed.py` |
| Biểu đồ của một run | `evaluation/visualize.py` |
| Chấm điểm cuối theo giao thức đóng băng | `scripts/score_protocol.py` + `configs/evaluation/protocol_v6.yaml` |
| Bảng so sánh cuối | `scripts/analysis/protocol_table.py` |

## Triển khai và demo (`deployment/`)

| File | Làm gì |
|---|---|
| `service.py` | Dịch vụ đếm dùng chung (dòng lệnh, video, API) |
| `video_pipeline.py` | Video: YOLO26 detect -> BoT-SORT theo dõi -> (chế độ gần) phân loại crop bằng YOLO26-cls |
| `web_app.py` + `web/` | Web demo (FastAPI + một trang HTML); chạy bằng `scripts/web_demo.py` |
| `stream.py`, `api.py`, `export.py` | Ảnh / video / camera, API HTTP, xuất mô hình (OpenVINO, ONNX ...) |

## Script trong `scripts/`

**Luồng chính**
- `build_split.py` -> `prepare_data.py` -> `train.py` -> `score_protocol.py`.
- `repredict.py`, `rescore.py`: dự đoán lại / chọn ngưỡng lại cho run đã train, không train lại.

**Demo**: `web_demo.py`, `video_app.py`, `deploy.py`, `export_openvino.py`, `profile_video.py`, `realtime_sweep.py`.

**Phân tích** (`scripts/analysis/`, 20 file): đọc kết quả hoặc nhãn để chẩn đoán, không train, không sửa nhãn.

**Không còn dùng cho kết quả cuối** (giữ để tái lập các run v4/v5): `tune_yolo.py`, `tuning_table.py` (Optuna), `evaluate_all.py`, `evaluate_runs.py`.

## Ví dụ lệnh (chạy từ `coconut_detection/`)

```
python detection/scripts/train.py --config detection/configs/models/p_yolo26n_v6_A.yaml --seeds 42
python detection/scripts/score_protocol.py --protocol detection/configs/evaluation/protocol_v6.yaml --runs <thư mục run> --label yoloA --out outputs/final_protocol_v6/<tên>
python detection/scripts/web_demo.py --port 8000
```
