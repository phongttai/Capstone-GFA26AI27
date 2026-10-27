# SGN-D (Pan et al., 2022): đánh giá để dùng làm tài liệu tham chiếu

Trạng thái: ĐANG CÂN NHẮC. Đã đọc toàn văn PDF (MDPI, CC BY 4.0) ngày 2026-10-26.

## Trích dẫn (đã xác minh qua Crossref)
Pan, Y.; Zhu, N.; Ding, L.; Li, X.; Goh, H.-H.; Han, C.; Zhang, M. Identification and Counting of Sugarcane Seedlings in the Field
Using Improved Faster R-CNN. *Remote Sensing* 2022, 14(22), 5846. https://doi.org/10.3390/rs14225846. Đã qua bình duyệt.

## Dữ liệu và quy trình (theo bài)
- DJI Phantom 4 Pro, bay cao 10 m, chồng ảnh dọc và ngang đều 80%, GSD 2,7 mm.
  238 ảnh 5472×3648 (ruộng 1: 120 ảnh, ruộng 2: 118 ảnh), chụp cùng ngày 2020-08-02.
- Tiền xử lý: tăng tương phản CLAHE. Cắt mảnh 600×600, chồng 194 px (32,3%) theo chiều ngang và 219 px (36,5%) theo chiều dọc.
  Được 2790 mảnh: 2392 train / 398 validation. **Bài không nói cách chia** (theo ảnh, theo ruộng hay ngẫu nhiên theo mảnh).
- Augmentation (lật, xoay) áp dụng cho **cả train lẫn validation**: 14.352 / 2388 mảnh, tức 6 lần mỗi tập.
- Mô hình SGN-D:
  - Faster R-CNN, backbone ResNet-50, khối attention theo kênh "SN-block" (giống SE-block), FPN.
  - Anchor: tỉ lệ 1:1, 2:1, 4:5, 1:2; kích thước 16, 32, 64, 128, 256.
  - TensorFlow, pretrained COCO, momentum 0.9, lr 0.001, weight decay 0.0005, 150 epoch, GPU 2080 Ti.
- Đếm trên ảnh gốc:
  - Dịch box từ mảnh về tọa độ ảnh gốc, rồi NMS với ngưỡng IoU λ để bỏ box trùng giữa các mảnh chồng nhau.
  - Thử λ = 0.05–0.30 trên 20 ảnh test.

## Kết quả báo cáo
- Phát hiện (Bảng 2–3, trên **validation**): AP 93.67%, AR 89.78% (SGN-D), so với 84.98% / 83.56% của Faster R-CNN gốc.
  Bài không nêu ngưỡng IoU của AP và không nêu evaluator.
- Đếm (Bảng 5, 20 ảnh test): ở λ = 0.15 có CA 96.83%, MAE 4.60, R² 0.9905.
  CA định nghĩa bằng 1 − sai số tương đối trung bình.

## Vấn đề cho mục đích "chạy lại và so sánh số"
1. **Không có dữ liệu và mã nguồn.** Data Availability ghi "Not applicable". Tìm trên GitHub không thấy repo của tác giả.
   Vì vậy không thể chạy lại trên dữ liệu của họ; chỉ có thể tái triển khai phương pháp trên dữ liệu khác.
2. **Nguy cơ rò rỉ cao.**
   - Ảnh gốc chồng nhau 80%, rồi lại được cắt thành mảnh chồng nhau, nhưng cách chia train/val không được nêu.
   - Nếu chia ngẫu nhiên theo mảnh, sẽ gặp đúng lỗi đã đo được ở MOPAD (`docs/ref_mopad_zheng2021.md`).
3. **Không có tập test riêng cho phát hiện.** AP 93.67% được báo cáo trên validation, mà validation cũng có augmentation.
4. **Chọn λ trên chính tập test.** Kết quả đếm tốt nhất (λ = 0.15) được chọn trên cùng 20 ảnh dùng để báo cáo.
   Bài cũng không nói 20 ảnh này có thuộc 238 ảnh dùng để cắt mảnh train hay không.
5. **Thiếu chi tiết:** kích thước đầu vào, batch size, cấu trúc chính xác của SN-block, seed. Không có độ lệch chuẩn qua nhiều lần chạy.
6. **Khác đối tượng:** mạ mía chụp ở 10 m, khác tán dừa về tỉ lệ và hình dạng.

## Tái triển khai trong dự án (2026-10-26; người dùng quyết định chỉ dùng lại kiến trúc)
- Code: `src/models/sgn_d.py` (`build_detector('sgn_d' | 'faster_rcnn')`), dữ liệu và augmentation ở `src/data/yolo_detection.py`,
  anchor ở `scripts/uav_anchor_stats.py`, test ở `tests/test_sgn_d.py` (11 test đạt).
- Không lấy từ bài: CLAHE, anchor của mía, augmentation trên validation, chọn λ trên test.
- Anchor tính lại từ `train_AB.txt` (11.272 box, không dùng val/test):
  tỉ lệ h/w (2:3, 4:5, 1:1, 5:4), kích thước (32, 64, 128, 256, 512) → `outputs/uav_anchor/train_AB.json`.
- Augmentation chỉ khi train: lật ngang/dọc, xoay 90°, chỉnh độ sáng/tương phản/độ bão hòa/màu nhẹ. Val/test giữ nguyên ảnh.
- Baseline so sánh: Faster R-CNN R50-FPN của torchvision với anchor mặc định. SGN-D chỉ khác ở SN-block và anchor,
  nên có thể ablation từng phần (`sn_block=False`, hoặc `faster_rcnn` kèm anchor mới).
- Chạy thử trên ảnh thật (trọng số ngẫu nhiên, chưa huấn luyện): một bước train và một bước eval chạy được.
  Trên MX570 (2 GB), đỉnh bộ nhớ 2696 MB, mất khoảng 50 s/bước, nên cần huấn luyện trên GPU lớn hơn.

## Kết luận cho khóa luận
- **Không dùng để so sánh số trực tiếp**: dataset khác, không có dữ liệu/mã, giao thức có rủi ro rò rỉ.
- **Có giá trị về phương pháp, sát với bài toán đếm của đề tài:**
  1. Pipeline cắt mảnh có chồng → phát hiện → ghép về ảnh gốc → NMS bỏ trùng.
     Đây đúng là thí nghiệm tiling và gộp detection mà CLAUDE.md yêu cầu. λ ảnh hưởng mạnh tới MAE (4.6 tới 28.05).
  2. Bộ metric đếm (MAE, R², sai số tương đối) và cách quét ngưỡng.
  3. Có thể tái triển khai SGN-D (Faster R-CNN R50-FPN + attention kênh + anchor theo thống kê dữ liệu) làm một biến thể "Faster R-CNN cải tiến".
     So với Faster R-CNN gốc **trên cùng split `UAV/dataset_v2`**. Chọn λ trên val, không chọn trên test.
