# UAV coconut detection: bản chia v2 theo tầng và nhóm

Dữ liệu thô `New folder/New folder` không bị sửa. Kết quả audit xem `docs/uav_clean_v1.md`.
Người dùng đã đồng ý chia 3 tầng (2026-10-26). Bản chia cụ thể dưới đây là ĐANG CÂN NHẮC, chờ người dùng duyệt.

## Tầng (`outputs/uav_audit/v2_groups.csv`)
- A (nhãn đầy đủ): `thai_lan`, `Images_4`, `Images_AAA`, `Images_EEE`. Dùng cho train/val/test.
- B (nhãn một phần, chỉ train): `Images_BBB`, `Images_CCC`, `Images_1`, `Images_5`, `Images_7`.
  Theo người dùng, các cây chồng lấp hoặc không rõ được cố ý không gán. Vì vậy nhóm này không bao giờ vào val/test.
- C (không dùng): `youtube_2`, `chinese`, `Images_DDD`.

## Vì sao không chia ngẫu nhiên theo ảnh
- Ảnh Thái chụp gần: cạnh tán trung vị bằng 0.29 cạnh ảnh, khoảng 140 px ở đầu vào 640.
  youtube_1 chỉ 0.06–0.18 cạnh ảnh, khoảng 31–88 px. Đây là hai miền tỷ lệ khác nhau, nên luôn báo cáo near/far riêng.
- Ảnh Thái là chuỗi chụp liên tục (cos DINOv2 trung vị giữa hai ảnh liền nhau là 0.955) và cùng một vườn đồng nhất.
  Mức nền: ảnh cách xa hơn 30 số thứ tự vẫn có cos gần nhất trung vị 0.958.
  - Chia ngẫu nhiên theo ảnh: test có cos gần nhất với train trung vị 0.971, cao hơn mức nền, tức là rò rỉ.
  - Chia theo khối liên tục: trung vị khoảng 0.95, bằng mức nền.
- Gom cụm theo độ tương đồng không tách được ảnh Thái thành các vườn độc lập (cụm lớn nhất 776/1128 ảnh ở ngưỡng 0.95).
  Do đó test_near đo khả năng tổng quát sang **vùng khác của cùng vườn**, không phải sang vườn mới.

## Cách chia (`scripts/uav_build_split_v2.py`, seed 42)
- Thai: 20 khối liên tục theo (dataset_x, số thứ tự).
  val = khối 9, 14, 15; test = khối 7, 10, 12. Mỗi tập val/test có khối từ cả dataset_1 và dataset_2.
- youtube_1 tầng A, mỗi video nguyên khối: val = `EEE`; test = `AAA` (tán dày, nhỏ nhất) và `Images_4`.
  Ba video này không có cặp nào cos ≥ 0.95 với nhau hoặc với Thai. `EEE` không bị cắt đôi vì cắt theo thời gian vẫn hơi rò rỉ.
- Val/test bỏ ảnh gần trùng (cos ≥ 0.98) với ảnh train (16 ảnh) hoặc với ảnh đã giữ trong cùng split (90 ảnh). Train giữ mọi frame.

## Kết quả (`UAV/dataset_v2`, hardlink, không sửa file tại chỗ)
| list | ảnh | box | nhóm |
|---|---|---|---|
| train_A | 788 | 6011 | thai_lan |
| train_AB | 981 | 11272 | thai_lan + tầng B |
| val_near / val_far | 146 / 55 | 1240 / 910 | thai_lan / EEE |
| test_near / test_far | 149 / 54 | 1121 / 1232 | thai_lan / Images_4 + AAA |

Ảnh Thái ở train/val/test có phân phối tương đương: box/ảnh trung bình 7.6 / 8.5 / 7.5, cạnh tán trung vị 0.29 / 0.27 / 0.31.
Mọi đường dẫn trong các file list đều tồn tại, kèm nhãn tương ứng (đã kiểm tra).
Chưa chạy thử với Ultralytics vì môi trường chưa cài.

## Cách báo cáo đề xuất
- Luôn báo cáo test_near và test_far riêng, không chỉ báo cáo số gộp.
- Thí nghiệm A so với A+B: train trên `train_A.txt` và trên `train_AB.txt`, đánh giá trên cùng val/test.
- Chọn ngưỡng confidence cho đếm trên `val.txt` (gồm cả near và far), không dùng test.

## Giới hạn
- train_A chỉ có ảnh chụp gần. Ảnh chụp cao ở train chỉ đến từ tầng B (nhãn một phần).
- test_far chỉ có 54 ảnh từ 2 video, val_far chỉ có 1 video, nên phương sai cao.
- Không có metadata chuyến bay hay GPS, nên việc "khác vùng" giữa các khối Thái chỉ được suy ra từ ảnh.

## Tái lập
```
python scripts/uav_build_split_v2.py --root "New folder/New folder" --audit outputs/uav_audit --groups outputs/uav_audit/v2_groups.csv --out UAV/dataset_v2
```
