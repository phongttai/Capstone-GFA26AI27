# YOLOv8n cải tiến cho mạ lúa chụp UAV bay cao (Li et al., 2026): đánh giá làm tài liệu tham chiếu

Trạng thái: ĐANG CÂN NHẮC. Đã đọc toàn văn PDF (MDPI, CC BY) ngày 2026-10-27.

## Trích dẫn
Li, Z.; Yao, X.; Ban, S.; Hu, D.; Tian, M.; Yuan, T.; Li, L. High-Altitude UAV-Based Detection of Rice Seedlings in Large-Area
Paddy Fields. *Agriculture* 2026, 16(3), 307. https://doi.org/10.3390/agriculture16030307.
- Nhận bài 2025-12-04, xuất bản 2026-01-26. Đã qua bình duyệt (MDPI).
- Data Availability: "available on request". Bài không nhắc tới mã nguồn.

## Dữ liệu và quy trình (theo bài)
- Thiết bị: DJI M300 RTK + Zenmuse P1 (8192×5460). Bay cao 30 m, 15 m/s, chồng dọc 75%, chồng ngang 55%, GSD 3,75 mm/px.
- Phạm vi: 999 ảnh gốc, chụp 1 ruộng, 1 giống lúa, 1 ngày (2024-06-12).
- Tập nhãn: 100 mảnh 800×800 được **chọn tay**, gồm 32.782 box, 200–400 box/mảnh. Phần lớn box nhỏ hơn 1% diện tích ảnh.
- Chia **ngẫu nhiên** 7:1:2 theo mảnh, nên test khoảng 20 mảnh.
- Augmentation: HSV, mosaic (p=1.0), lật ngang, scale và translate ±10%.
- Mô hình: YOLOv8n với ba thay đổi:
  - (A) BiFPN có thêm nhánh P2;
  - (B) GLSA (lấy từ DuAT) thay các conv căn kênh;
  - (C) CGAFusion (lấy từ DEA-Net) trước head.
- Môi trường: PyTorch 2.2.1, RTX 4080. FPS đo với batch 1.

## Kết quả báo cáo
- Ablation (Bảng 3, mAP@0.5 / P / R / FPS):

  | Cấu hình | mAP@0.5 | P | R | FPS |
  |---|---|---|---|---|
  | YOLOv8n | 92.4 | 89.5 | 88.6 | 237 |
  | +A | 93.8 | – | – | – |
  | +B | 92.9 | – | – | – |
  | +C | 93.1 | – | 87.9 | – |
  | +A+B | 94.6 | – | – | – |
  | +A+B+C | 94.7 | 91.0 | 91.2 | 117 |

- So sánh (Bảng 4, mAP@0.5): Faster R-CNN 50.5 · YOLOv10n 83.1 · YOLOv12n 92.1 · RT-DETR-r18 83.0.
  Chỉ YOLOv8n và mô hình đề xuất được chạy 5 seed (94.7 ± 0.3 so với 92.4 ± 0.3, t-test p < 0.05).
  Các mô hình còn lại chỉ chạy 1 lần.
- Đếm (Bảng 5): đây là đếm **mạ khuyết**, không phải đếm mạ.
  Trên 20 ảnh "chọn cẩn thận": MAE 3.75, RMSE 4.57, Counting Accuracy 88.1%, R² 0.90.
  Bài không báo cáo sai số đếm số mạ.

## Vấn đề phương pháp
1. **Không tái lập được.**
   - Không có mã nguồn; dữ liệu chỉ cấp theo yêu cầu.
   - Không nêu epoch, kích thước đầu vào (imgsz), batch size, optimizer, lr; cũng không nêu phiên bản Ultralytics.
   - Cấu trúc GLSA và CGAFusion đã bị "sửa cho phù hợp" (chú thích Hình 7) nhưng không mô tả chi tiết.
2. **Nguy cơ rò rỉ.**
   - Chia ngẫu nhiên theo mảnh, mà các mảnh cắt từ ảnh gốc chồng nhau 75%/55%, cùng ruộng và cùng ngày.
   - Test chỉ khoảng 20 mảnh. Không có test ngoài miền (ruộng hay ngày khác); chính bài thừa nhận điểm này ở mục 4.3.
3. **Baseline yếu bất thường.**
   - Faster R-CNN chỉ đạt 50.5 mAP@0.5 (R 51.1%) nhưng bài không phân tích nguyên nhân.
   - Giả thuyết (CẦN KIỂM CHỨNG): cấu hình mặc định không hợp với vật thể nhỏ và dày (anchor, kích thước đầu vào, giới hạn số detection/ảnh trong khi mỗi ảnh có 200–400 đối tượng).
   - Vì vậy bảng so sánh không chứng minh được Faster R-CNN kém về bản chất.
4. **Diễn giải không khớp với bảng số.**
   - Mục 4.2 gán +2.3% mAP cho riêng BiFPN; Bảng 3 cho thấy +A chỉ được +1.4, còn +2.3 là của mô hình đầy đủ.
   - Mục 4.2 nói GLSA đưa P từ 89.5 lên 91.0; nhưng +B chỉ đạt 90.3, còn 91.0 là của mô hình đầy đủ.
   - Mục 4.2 nói CGAFusion tăng recall 2.6%; nhưng +C có R 87.9, **thấp hơn** baseline 88.6.
   - Mục 3.2 ghi YOLOv12n đạt 91.2 mAP, trong khi Bảng 4 ghi 92.1.
5. **Tuyên bố triển khai chưa đo.** Ngưỡng "real-time 30 FPS" và câu "triển khai được trên UAV" dựa trên FPS đo bằng RTX 4080,
   không đo trên thiết bị biên.
6. **Định nghĩa metric lệch.** mAP@0.5 được mô tả là "trung bình AP trên các mẫu test" thay vì trung bình theo lớp (bài chỉ có 1 lớp).
   20 ảnh dùng đánh giá đếm được chọn tay, và không nói có thuộc tập test hay không.

## Liên hệ với khóa luận cây dừa
- Dùng được làm **tổng quan tài liệu** cho các chủ đề: phát hiện vật thể nhỏ, dày đặc từ ảnh UAV bay cao; đánh đổi giữa độ cao bay, GSD và hiệu quả thu thập ảnh; họ YOLO.
- Bài **không** chứng minh được rằng BiFPN, GLSA hay CGAFusion giúp ích cho cây dừa. Hai miền rất khác nhau:
  - mạ lúa: vài pixel, 200–400 đối tượng/ảnh;
  - tán dừa trong `UAV/dataset_v2`: trung bình khoảng 7.6 box/ảnh, cạnh tán trung vị khoảng 0.29 cạnh ảnh ở nhóm near;
    nhóm far khoảng 31–88 px ở đầu vào 640.
  Ý tưởng nhánh P2 chỉ đáng cân nhắc nếu test_far cho thấy bỏ sót tán nhỏ. Cần thí nghiệm đối chứng trước khi thêm.
- Bài học cho giao thức của mình:
  - baseline Faster R-CNN phải được cấu hình công bằng (anchor từ dữ liệu, đầu vào, giới hạn số detection);
  - chia dữ liệu theo nhóm;
  - chạy nhiều seed cho **mọi** mô hình được so sánh;
  - đo tốc độ trên phần cứng mục tiêu;
  - chọn ngưỡng trên validation.
- Mô hình đề xuất của khóa luận là YOLO26 (claude.md), không phải YOLOv8n. Nếu muốn thêm YOLOv8n làm mốc tham chiếu, phải được người dùng chốt.
