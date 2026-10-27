# Quyết định baseline cho đồ án (phát hiện, đếm, phân loại dừa từ UAV)

Cập nhật: 2026-10-27. Mô hình đề xuất: YOLO26 (phát hiện), YOLO26-cls (phân loại), RT-DETRv2. Cách làm: chạy lại baseline trên dữ liệu của mình rồi đối chiếu số công bố (reference comparison). Số công bố khác dữ liệu nên chỉ để tham khảo.

## A. Phát hiện và đếm: 2 baseline
Đếm bằng số hộp sau ngưỡng tin cậy và NMS chỉnh trên validation.

| ID | Mô hình | Cài từ | Số công bố để đối chiếu |
|---|---|---|---|
| D1 | Faster R-CNN R50-FPN | MMDetection hoặc torchvision | Fu 2026 (thông, UAV 6 cm/px, thưa/dày): mAP50 98,4/84,8; mAP50:95 0,669/0,526; F1 0,949/0,815; lệch đếm 48/156. Jiang 2023: mAP50 88,7, 10,8 FPS (RTX 3070) |
| D2 | DeepForest (RetinaNet học sẵn) | pip deepforest, MIT | Fu 2026: mAP50 84,8/57,0; mAP50:95 0,622/0,375; F1 0,917/0,710; lệch đếm 131/290 |

Chưa xác minh: dữ liệu và mã của Fu 2026, định nghĩa "độ lệch đếm", cấu hình tile và ngưỡng. Cần đọc lại bản gốc hoặc hỏi tác giả trước khi sao chép cấu hình.

## B. Phân loại: bài tham chiếu quy trình + 2 baseline (CHỐT)
**Bài chốt:** Richter & Kim, "Assessing the performance of domain-specific models for plant leaf disease classification: a comprehensive benchmark of transfer-learning on open datasets", Scientific Reports 15:18973 (2025), DOI 10.1038/s41598-025-03235-w. Đã đọc toàn văn.

**Baseline phân loại:** ConvNeXt-Tiny và EfficientNetV2-S (tùy chọn thêm MobileNetV3-Large cho drone).
- Trong bài Richter: accuracy sau fine-tune trung bình 18 bộ dữ liệu là ConvNeXt-Tiny 88,80% (xếp 1), EfficientNetV2-S 88,74% (xếp 3), MobileNetV3-Large 88,54% (xếp 5). Chênh lệch dưới 0,3 điểm.
- Bài gốc có mã: ConvNeXt (CVPR 2022, github.com/facebookresearch/ConvNeXt, MIT; 4,5 GFLOPs, ImageNet-1K top-1 82,1%) và EfficientNetV2 (ICML 2021, github.com/google/automl/tree/master/efficientnetv2, TensorFlow, giấy phép chưa xác minh; 8,8 GFLOPs, top-1 83,9%).

**Giao thức của Richter & Kim:**
- Ảnh 224×224×3, `preprocess_input` riêng cho từng model, trọng số ImageNet.
- Chia 20% test; phần còn lại chia 80/20 thành train/val.
- Giai đoạn 1 (đóng băng backbone): Adam lr 1e-4, batch 64, categorical cross-entropy, dừng sớm theo val loss patience 50, tối đa 200 epoch, nạp lại trọng số epoch tốt nhất.
- Giai đoạn 2 (mở băng toàn bộ): RMSprop lr 1e-5, các thiết lập còn lại như giai đoạn 1.
- Lần chạy 2-5: số epoch = epoch hội tụ lần đầu + 50; mỗi lần khởi tạo lại từ ImageNet; 5 lần chạy.

**Bài không nói hoặc hạn chế (ghi vào báo cáo là giả định của mình):**
- Không công bố mã (dữ liệu "theo yêu cầu").
- Chia ngẫu nhiên theo ảnh, không nêu phân tầng hay kiểm soát rò rỉ. Mình thay bằng chia theo cây hoặc theo video.
- Không nêu seed, tăng cường dữ liệu, cấu trúc đầu phân loại chi tiết (xem Fig. 14 của bài).
- Chạy bằng TensorFlow/Keras; nếu dùng PyTorch, kết quả có thể lệch.
- Giấy phép bài CC BY-NC-ND.

**Cách báo cáo:** accuracy, macro-F1, ma trận nhầm lẫn, tham số, FLOPs, FPS; 5 seed (theo bài) trung bình ± SD; cùng ngân sách huấn luyện và cùng kích thước ảnh với YOLO26-cls.

## C. Bài đã loại (không dùng làm số tham chiếu)
- Phân loại dừa: DeepSeqCoco (arXiv 2505.10030), EVGG16 (Processes 13(3):689), Weligama (arXiv 2501.18835), PCSO-CNN (ETASR), Evergreen 2024. Lý do: chia ngẫu nhiên theo ảnh, không có tập test độc lập hoặc chọn model trên tập test, số liệu mâu thuẫn, không có mã.
- Mob-Res (Sci Rep 2025): không phải dừa, số liệu mâu thuẫn.
- Yao et al., ACM Computing Surveys 56(6):153 (2024): đã bình duyệt, có mã (github.com/funzi-son/plant_pathology_dl), nhưng không nêu optimizer, learning rate, batch, epoch; backbone cũ; bài toán đa nhãn. Chỉ dùng để trích dẫn khảo sát.

## D. Việc còn mở
- Hỏi tác giả Fu 2026 về dữ liệu, mã, định nghĩa độ lệch đếm.
- Xác nhận bằng văn bản với thầy cách tính so sánh.
- Thiết bị triển khai trên drone và định nghĩa "thời gian thực" chưa chốt.
- Giấy phép các kho mã (Ultralytics, google/automl, MMDetection) chưa xác minh đầy đủ.
- Singh et al. 2021 (CEA) và Kavithamani 2023 (ISWA): chưa đọc được, cần PDF nếu muốn đánh giá.