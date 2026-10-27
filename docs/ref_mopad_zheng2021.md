# MOPAD (Zheng et al., 2021): đánh giá để dùng làm tài liệu tham chiếu

Thông tin xác minh ngày 2026-10-26. Chưa đọc được toàn văn (Elsevier, không có bản mở). Phần dưới dựa trên metadata Crossref,
abstract trên Semantic Scholar, repo chính thức và dữ liệu tải về.

## Trích dẫn (đã xác minh qua Crossref)
Zheng, J.; Fu, H.; Li, W.; Wu, W.; Yu, L.; Yuan, S.; Tao, W.Y.W.; Pang, T.K.; Kanniah, K.D. Growing status observation for oil palm
trees using Unmanned Aerial Vehicle (UAV) images. *ISPRS Journal of Photogrammetry and Remote Sensing* 2021, 173, 95–121.
https://doi.org/10.1016/j.isprsjprs.2021.01.008. Đã qua bình duyệt. Semantic Scholar ghi 178 trích dẫn.

## Bài báo nói gì (theo abstract)
- MOPAD dựa trên Faster R-CNN, thêm module Refined Pyramid Feature (RPF) và hybrid class-balanced loss.
- Dữ liệu: 3 ảnh UAV lớn từ 2 site ở Indonesia, 363.877 cây cọ dầu, 5 lớp tình trạng
  (healthy, dead, mismanaged, smallish, yellowish).
- F1 phát hiện tổng thể: 87.91% (Site 1) và 99.04% (Site 2). Bài cũng nói MOPAD vượt các phương pháp khác 10.37–17.09% và 8.14–21.32% F1 trung bình đa lớp.

## Mã nguồn và dữ liệu (github.com/rs-dl/MOPAD, đã kiểm tra)
- Mã: bản fork mmdetection 1.0rc0 (2020, có .pyc của Python 3.6/3.7). Repo **không có license**.
- Cấu hình `configs/oilPalmUav/mopad.py`:
  - Faster R-CNN, ResNet-101 (pretrained torchvision), FPN + BFP (`refine_type='non_local'`), IoUBalancedNegSampler.
  - Loss tùy biến: `ImCrossEntropyLoss` và `ImBalancedL1Loss`.
  - Ảnh 1024, batch 2/GPU, SGD lr 0.02, 24 epoch, giảm lr ở epoch 16 và 22.
  - BFP và IoU-balanced sampling là các thành phần của Libra R-CNN, nên phần mới chủ yếu nằm ở loss cân bằng lớp. Đây là nhận xét từ file cấu hình, CẦN KIỂM CHỨNG với toàn văn.
  - Lỗi cấu hình: `val` và `test` dùng `instances_train2017.json` nhưng ảnh lấy từ `val2017/`.
- Dữ liệu Site 2 (Google Drive): định dạng COCO, ảnh cắt 1024×1024.
  - train 3999 ảnh / 262.811 box (Drive chỉ liệt kê 1803 ảnh), val 500 ảnh / 32.846 box.
  - Lớp trong file JSON: Dead, Healthy, Grass, Small, Yellow. Tên "Grass" khác chữ "mismanaged" trong abstract.
  - Mất cân bằng nặng: Healthy 201.303 box so với Dead 559 box (train).
- Dữ liệu Site 1 và mô hình đã huấn luyện chỉ có trên Baidu Wangpan.

## Rò rỉ train/val trong dữ liệu Site 2 đã phát hành (đã đo)
- Tên ảnh có dạng `<tileX>_<tileY>_<offX>_<offY>.jpg`. Cả 3 tile đều có ảnh ở cả train lẫn val.
- **500/500 ảnh val chồng lên ít nhất một ảnh train.** Mức chồng lớn nhất có trung vị 94%, và 85% ảnh val chồng ≥90%.
- Xác minh pixel trên 1 cặp (val `44000_16000_1013_87`, train `44000_16000_1064_390`, độ lệch dự đoán 51/303 px):
  sai khác tuyệt đối trung bình 1.6 khi dịch đúng độ lệch, so với 21.8 khi không dịch. Vùng chồng khoảng 67%.
- Ở mức cây: đổi box về tọa độ của tile, thì 32.833/32.846 box val (>99,9%) trùng **y hệt** một box trong train (IoU ≥ 0.999).
- Mỗi tile được phủ 90–99% bởi các mảnh train; trung bình mỗi pixel xuất hiện 56–63 lần trong train.
  262.811 box train chỉ tương ứng khoảng 5.148 cây khác nhau, tức mỗi cây được lặp lại khoảng 50 lần.
- Hình minh họa: `outputs/mopad_audit/tile_map.png` (vị trí mảnh val trên tile) và
  `outputs/mopad_audit/pair_overlap.png` (cặp val/train có chung vùng ảnh).
- Chưa biết bài báo có tính F1 trên `val2017` này hay trên một vùng test riêng, vì chưa đọc toàn văn.
  Nếu tính trên `val2017` thì con số 99.04% gần như chắc chắn bị thổi phồng do rò rỉ.

## Kết luận cho khóa luận
- Không dùng làm mốc tái lập chính:
  - Đối tượng là cọ dầu và nhiệm vụ là phân loại tình trạng cây (ngoài phạm vi theo CLAUDE.md).
  - Split đã phát hành bị rò rỉ.
  - Môi trường mmdet 1.0rc0 khó chạy lại.
  - Không có license, và Site 1 chỉ có trên Baidu.
- Nên dùng để:
  1. Trích dẫn trong tổng quan: Faster R-CNN cải tiến cho cây họ cau từ UAV, xử lý vật thể nhỏ và mất cân bằng lớp.
  2. Làm ví dụ minh họa vì sao phải chia theo vùng không gian khi cắt ảnh lớn (CLAUDE.md mục 5).
  3. Tham khảo ý tưởng: suy luận trên toàn ảnh lớn bằng cửa sổ trượt (`demo/demoFull.py`), liên quan thí nghiệm tiling.
- Mốc tái lập Faster R-CNN chính vẫn là Ammar et al. 2021 (`docs/ref_faster_rcnn_ammar2021.md`).
