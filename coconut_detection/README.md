# coconut_detection: phát hiện, đếm cây dừa từ ảnh UAV và phân loại lá

PyTorch. Bộ mô hình lấy theo `../docs/baseline_decision.md`.

| Nhiệm vụ | Baseline | Đề xuất |
|---|---|---|
| Phát hiện + đếm | Faster R-CNN R50-FPN · DeepForest fine-tune, theo Fu et al. 2026. Bảng chính (chốt 11/12): cùng tiền xử lý với YOLO26n, 40 epoch, checkpoint cuối | YOLO26n |
| Phân loại lá | ConvNeXt-Tiny · EfficientNetV2-S, cùng giao thức với YOLO26n-cls (1024 px, 50 epoch, epoch 50, ngưỡng 0.5) | YOLO26n-cls |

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
├── shared/           # config, run, W&B (đã tắt: shared/configs/wandb.yaml), Lightning, Ultralytics + Optuna, runner (dùng chung)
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

> Mục "Dữ liệu detection" ở trên mô tả split v4 (lịch sử). Kết quả cuối của khóa luận dùng **split v6**
> (`detection/configs/data/split_v6.yaml`) và giao thức `detection/configs/evaluation/protocol_v6.yaml`.

## Quy trình cuối (split v6) – tóm tắt
Chi tiết, tham số và nguyên nhân sau đánh giá: Phần P của `docs/bao_cao_chi_tiet_detection.docx` / `..._classification.docx`.
1. **Dữ liệu:** thai_lan chia theo dải liền (train 1–1102 / val 1103–1276 / test 1277–1376); video YouTube chia theo nguyên video,
   Images_4 và EEE có vùng đệm đo bằng SIFT; AAA chỉ để test; bỏ Images_1/5/7, DDD, chinese, youtube_2.
2. **Tiền xử lý (chung cho YOLO26n và 2 baseline chính):** CLAHE (clip 2.0, lưới 8) trên cả ảnh; thai_lan cắt ô 2048 → 1024, chồng 0.4;
   AAA/BBB/CCC tile 640 chồng 0.3, EEE chồng 0.5; Images_4 không cắt, cạnh dài về 1024; lặp YouTube 2 lần.
3. **Huấn luyện:** 40 epoch, không dừng sớm, checkpoint cuối, 3 seed (42/43/44). YOLO26n: AdamW lr 0.002, đóng băng 11 lớp;
   baseline giữ optimizer và augmentation gốc.
4. **Hậu xử lý:** suy luận theo tile → `core_nms` (box thuộc tile có tâm gần nhất, rồi NMS IoU 0.3) → ngưỡng điểm riêng theo nguồn
   chọn trên val (thai_lan theo MAE, YouTube theo F1) → đếm = số box.
5. **Đánh giá:** test chấm một lần; P/R/F1 ghép 1–1 ở IoU 0.5, mAP50, mAP50:95, MAE/RMSE/bias; báo riêng thai_lan, AAA và tất cả.
   Bảng chính: `outputs/final_protocol_v6/comparison_yoloprep/`.

## Chạy (cập nhật 11/12/2026)
Hướng dẫn đầy đủ: `docs/huong_dan_cai_dat_su_dung.docx`; cấu hình, thư viện, dịch vụ bên thứ 3:
`docs/mo_ta_cau_hinh_thu_vien.docx` (thư mục `docs/` ở gốc dự án).

### Web demo (CPU, OpenVINO INT8)
```
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 torchvision==0.19.1
pip install -r requirements-docker.txt
python detection/scripts/web_demo.py                # mở http://127.0.0.1:8000  (--port, --videos, --config)
# Docker: docker build -t coconut-demo .
#         docker run --rm -p 8000:8000 -v "<repo>/coconut_detection/outputs:/app/outputs" -v "<video>:/data/videos" coconut-demo
# Image tự chứa (có sẵn 2 mô hình INT8 + 4 video Pexels, mang sang máy khác không cần mount):
#         docker build -f Dockerfile.demo --build-context demo=outputs/_staging/docker_demo_ctx -t coconut-demo-full .
#         docker save -o coconut-demo-full.tar coconut-demo-full
#   máy đích: docker load -i coconut-demo-full.tar && docker run --rm -p 8000:8000 coconut-demo-full
```
Cần trọng số (không nằm trong Git): `last.pt` + `last_int8_openvino_model/` của run detector
`outputs/kaggle/p_yolo26n_v6_A/.../20261127-105646_p_yolo26n_v6_A_s42` và classifier
`outputs/kaggle/cls_p_yolo26n_v4_r1024_1st_noes_lr001/.../20261128-145725_..._s0`. Thiếu bản INT8 thì tạo lại:
`python detection/scripts/export_openvino.py --config detection/configs/deployment/video_v6_yolo.yaml`.

### Huấn luyện và đánh giá (GPU)
```
pip install -r requirements.txt -r requirements-deploy.txt openvino==2026.4.1
python detection/scripts/build_split.py --config detection/configs/data/split_v6.yaml   # tạo dataset_v6 (một lần)
python detection/scripts/prepare_data.py --all
# Detection, 3 seed: YOLO26n (đề xuất) + baseline chính (tiền xử lý YOLO, 40 epoch, last; chốt 11/12)
python detection/scripts/train.py --config detection/configs/models/p_yolo26n_v6_A.yaml --seeds 42 43 44
python detection/scripts/train.py --config detection/configs/models/d1_faster_rcnn_r50fpn_v6_yoloprep_e40.yaml --seeds 42 43 44
python detection/scripts/train.py --config detection/configs/models/d2_deepforest_finetune_v6_yoloprep_e40.yaml --seeds 42 43 44
# (đối chiếu: baseline công thức gốc dừng sớm = d1_faster_rcnn_r50fpn_v6.yaml, d2_deepforest_finetune_v6.yaml)
python detection/scripts/score_protocol.py --protocol detection/configs/evaluation/protocol_v6.yaml --runs <run> ... --label <tên> --out outputs/final_protocol_v6/<tên>
python detection/scripts/analysis/protocol_table.py --model "YOLO26n A=outputs/final_protocol_v6/yoloA_3seeds" --model "Faster R-CNN=outputs/final_protocol_v6/frcnn_yp_3seeds" --model "DeepForest=outputs/final_protocol_v6/df_yp_3seeds" --out outputs/final_protocol_v6/comparison_yoloprep
# Classification (data_v4, 1024 px, 50 epoch, last.pt, ngưỡng 0.5), 3 seed
python classification/scripts/train.py --config classification/configs/models/p_yolo26n_cls_v4_r1024_1st_noes.yaml --seeds 0 1 2
python classification/scripts/train.py --config classification/configs/models/b_convnext_tiny_v4_r1024_e50.yaml --seeds 0 1 2
python classification/scripts/train.py --config classification/configs/models/b_efficientnetv2s_v4_r1024_e50.yaml --seeds 0 1 2
# Tracking video với GT CVAT (1 video: 19063469)
python detection/scripts/analysis/tracking_eval_video.py --gt <gt.txt> --runs botsort=<run> bytetrack=<run>
# CPU INT8 (OpenVINO), seed 42: chất lượng FP32 → INT8 + tốc độ; baseline chính
python detection/scripts/quantize_cpu.py --config detection/configs/deployment/cpu_int8_v6_yoloprep.yaml --only frcnn df
python detection/scripts/quantize_cpu.py --config detection/configs/deployment/cpu_int8_v6_yoloprep.yaml --bench
# Kaggle: cloud/scripts/kaggle_push.py, cloud/scripts/kaggle_kernel.py  (--config detection/configs/models/...)
# AWS:    cloud/scripts/s3_push.py, cloud/scripts/sagemaker_job.py
```
Cho Kaggle/SageMaker, `--config` phải bắt đầu bằng `detection/` hoặc `classification/` để chọn đúng script.
Optuna (`tune_yolo*.py`) chỉ dùng cho các thí nghiệm v4/v5 cũ, không dùng cho kết quả cuối.
