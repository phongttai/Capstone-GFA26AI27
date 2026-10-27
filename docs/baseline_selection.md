# Baseline phát hiện và đếm: Faster R-CNN R50-FPN + DeepForest

**Trạng thái: ĐÃ XÁC NHẬN** (người dùng chốt ngày 2026-10-27). Bản này thay đề xuất cũ (SGN-D + EfficientDet-D0/CBAM, xem mục cuối).
Lý do: thầy yêu cầu baseline bám theo một bài báo để tái hiện và so sánh. Fu et al. 2026 báo cáo cả hai mô hình trên ảnh UAV cây, cùng một giao thức.

## Bài neo (đã xác minh trên trang nhà xuất bản và Crossref ngày 2026-10-27)
Fu, H.; Zhao, H.; Huangfu, X.; Han, T. *Deep learning-based automatic tree-level crown detection from high-resolution UAV imagery
for aboveground carbon stock estimation.* Frontiers in Plant Science 17 (2026). https://doi.org/10.3389/fpls.2026.1958828
- Xuất bản 2026-09-23. Đã qua bình duyệt, không có thông báo đính chính hay rút bài.
- Dữ liệu chỉ cấp theo yêu cầu; không thấy phát hành code.

Thiết lập của bài:
- DJI Phantom 4 RTK, bay cao 100 m; ảnh lấy mẫu lại về 0,06 m.
- Hai rừng thông trồng: thưa (độ che phủ 29,1%) và dày (50,7%).
- Cắt mảnh 512×512, chồng 25%. Chia theo ô: ô A/C dùng train/val (ngẫu nhiên 7:3), ô B/D dùng test.
- P/R/F1 tính ở ngưỡng score 0,5. Đếm = sai lệch tổng số cây so với tham chiếu.
- Faster R-CNN: torchvision R50-FPN COCO-pretrained, SGD lr 0,005, batch 4, tối đa 1.500 epoch.
- DeepForest: khởi tạo từ "official NEON tree-crown release model" (`use_release`), SGD lr 0,001, batch 8, tối đa 1.500 epoch, tức là có fine-tune.
  Bài không nêu phiên bản DeepForest.
- Không báo cáo FPS.

| Rừng | Mô hình | mAP@0,5 | mAP@0,5:0,95 | P | R | F1 | Sai lệch đếm |
|---|---|---|---|---|---|---|---|
| thưa | Faster R-CNN | 98,4% | 0,669 | 0,942 | 0,956 | 0,949 | 48 |
| thưa | DeepForest | 84,8% | 0,622 | 0,908 | 0,927 | 0,917 | 131 |
| dày | Faster R-CNN | 84,8% | 0,526 | 0,878 | 0,760 | 0,815 | 156 |
| dày | DeepForest | 57,0% | 0,375 | 0,795 | 0,642 | 0,710 | 290 |

## Các số trích dẫn kèm theo: kết quả đối chiếu
| Trích dẫn đã nêu | Kết quả xác minh | Cách dùng đúng |
|---|---|---|
| "Jiang 2023: mAP50 88,7; 10,8 FPS; RTX 3070" | Jiang et al., *PLOS ONE* 18:e0281084 (2023), doi:10.1371/journal.pone.0281084. **Không khớp**: mô hình cải tiến đạt AP50 95,9%; Faster R-CNN gốc thấp hơn 7,2 điểm (≈ 88,7, chỉ suy ra được); tốc độ **10,4** ảnh/s, "bằng Faster R-CNN gốc"; GPU không thấy trong phần văn bản (bảng 3 chưa kiểm tra). | Chỉ trích: "Faster R-CNN gốc thấp hơn bản cải tiến 7,2 điểm AP50; khoảng 10,4 ảnh/s". **Không** ghi 10,8 FPS hay RTX 3070 khi chưa xem bảng 3. |
| "RC-DINO 2024: MAE đếm 2,36 / 8,49" | Sun et al., *Front. Plant Sci.* 15, doi:10.3389/fpls.2024.1496801, xuất bản **2025-02-03**. Hai số này là của **Faster R-CNN baseline** trong bài (MAE 2,3553 / 8,4912 trên tập A/B), không phải của RC-Dino. | Ghi rõ "Faster R-CNN (baseline trong Sun et al. 2025)". |
| "DeepForest: RetinaNet, MIT" | PyPI `deepforest` 2.1.0, MIT; cấu hình mặc định `architecture: retinanet`, `weecology/deepforest-tree`, patch 400, score_thresh 0,1. Bài gốc: Weinstein et al. 2020, *Methods Ecol. Evol.* 11:1743, doi:10.1111/2041-210X.13472. | Ghi rõ phiên bản và checkpoint khi báo cáo. |

## Hạn chế nên nêu trong khóa luận (đều có nguồn)
- **Faster R-CNN** tụt mạnh khi tán dày: mAP@0,5 từ 98,4 xuống 84,8, sai lệch đếm từ 48 lên 156 (Fu 2026).
  Về tốc độ, có thể dẫn khoảng 10,4 ảnh/s trong Jiang 2023, kèm điều kiện phần cứng.
  Không suy ra "không đạt thời gian thực trên drone" khi chưa đo trên phần cứng mục tiêu (CLAUDE.md mục 6).
- **DeepForest** được học trên rừng Mỹ (NEON), ảnh 10 cm, không có dừa hay cọ. README của gói lưu ý độ phân giải ảnh ảnh hưởng mạnh tới kết quả.
  Ở tán dày, F1 chỉ 0,710 (Fu 2026).

## Cách tái hiện trên dữ liệu dừa (ĐANG CÂN NHẮC: chi tiết thí nghiệm chưa chốt)
1. **Cùng giao thức cho cả hai và cho YOLO26:**
   - Dùng `UAV/dataset_v2` với val/test near/far tách riêng; chọn ngưỡng trên val.
   - Báo cáo mAP@0,5 và mAP@0,5:0,95 bằng cùng một evaluator COCO.
   - Báo cáo P/R/F1 ở score 0,5 như Fu 2026, cộng thêm ngưỡng tối ưu trên val.
   - Đếm: MAE, RMSE theo ảnh, và sai lệch tổng như Fu 2026.
2. **Faster R-CNN R50-FPN:** đã có sẵn `build_detector('faster_rcnn')` trong `src/models/sgn_d.py` (torchvision, COCO-pretrained). Siêu tham số theo Fu 2026: SGD lr 0,005, batch 4.
3. **DeepForest:** chạy hai chế độ và ghi rõ chế độ nào:
   - (a) zero-shot với checkpoint NEON;
   - (b) fine-tune như Fu 2026 (SGD lr 0,001, batch 8).
   Do nhạy với độ phân giải: thử `patch_size` hoặc resample ảnh, và ghi lại GSD ước lượng của từng nguồn ảnh. GSD hiện là CHƯA BIẾT với ảnh youtube.
4. **Phần cứng:** chưa cài `deepforest` vào môi trường. Gói yêu cầu Python 3.10–3.14, torch ≥ 2.2, torchvision ≥ 0.17, pytorch-lightning ≥ 2.6; môi trường hiện có torch 2.4.1 / torchvision 0.19.1.
   Huấn luyện trên MX570 2 GB rất chậm (R50-FPN tốn khoảng 2,7 GB khi chạy thử), nên cần GPU lớn hơn.
5. **Không** đặt số trên dữ liệu dừa cạnh số của Fu 2026 như thể so được trực tiếp: loài cây, GSD và giao thức đều khác.
   Số của Fu 2026 chỉ dùng để chứng minh pipeline cho ra kết quả hợp lý (cùng xu hướng: Faster R-CNN > DeepForest, tụt khi tán dày).

## Lịch sử (đề xuất cũ, không dùng nữa)
- SGN-D (Pan et al. 2022) và EfficientDet-D0 + CBAM (Wang et al. 2021) từng được đề xuất; COCODET (Zheng et al. 2023, *RSE* 287:113485) từng được đánh giá.
  Các bài này vẫn có thể trích dẫn trong phần tổng quan.
- Mã tái triển khai SGN-D vẫn còn trong `src/models/sgn_d.py` và dùng chung với baseline Faster R-CNN R50-FPN.
- Các bản chạy thử (EfficientDet-D0, COCODET, phân loại lá) nằm trong thư mục tạm của phiên, chưa đưa vào dự án.
