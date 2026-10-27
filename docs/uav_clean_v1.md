# UAV coconut detection: audit và tập sạch v1 (ĐANG CÂN NHẮC, chưa chốt)

Dữ liệu thô: `New folder/New folder` (không bị sửa). 2235 ảnh, 2235 nhãn YOLO (1 lớp, id 0).

## Kết quả kiểm tra kỹ thuật (đã chạy)
- 2235/2235 ảnh mở được, mỗi ảnh có đúng 1 file nhãn, không có nhãn mồ côi.
- Nhãn: không dòng lỗi, không class khác 0, không tọa độ ngoài [0,1], không box suy biến hay box trùng.
- 1 ảnh không có box: `youtube_2/images/video19/coconut_00322.jpg`.
- Không có ảnh trùng tuyệt đối (SHA-256), nhưng có rất nhiều ảnh gần trùng (frame video liên tiếp).
- `chinese`: 150 ảnh chụp màn hình PNG RGBA, kích thước lẻ (985–1570 px).
- `Images_5` và `Images_7` cùng một chuyến bay (1232 cặp có cos > 0.9) nên phải nằm cùng một nhóm khi chia.

## Đánh giá trực quan (contact sheet trong `outputs/uav_audit/sheets/`)
Quyết định theo nhóm và lý do nằm trong `outputs/uav_audit/group_decisions.csv`:
- keep: `thai_lan`, `Images_4`, `Images_AAA`, `Images_EEE` (ảnh nadir, nhãn khá đầy đủ).
- relabel: `Images_BBB`, `Images_CCC` (nadir nhưng chỉ gán một phần số cây); `Images_1`, `Images_5`, `Images_7` (góc nghiêng, cây ở xa không được gán).
- drop: toàn bộ `youtube_2` (cảnh điện ảnh có đường chân trời, chữ/watermark, ảnh chỉ có 1–7 box dù có hàng trăm cây); `chinese` (ảnh chụp màn hình, góc nghiêng, nhãn thiếu); `Images_DDD` (nghi là cọ dầu, cần xác minh loài).

Nhãn thiếu làm hỏng cả huấn luyện (cây thật bị coi là nền) lẫn đánh giá đếm (GT sai), nên không dùng các nhóm này khi chưa gán bổ sung.

## Lọc ảnh gần trùng
Lọc tham lam theo thứ tự file trong từng nhóm: bỏ ảnh có cos(DINOv2-base CLS, 224 px) ≥ 0.98 với một ảnh đã giữ.
Ngưỡng chọn bằng cách xem cặp ảnh mẫu (`sheets/sim_calib.jpg`): từ 0.98 trở lên là cùng cảnh chỉ dịch nhẹ, khoảng 0.96–0.97 là cùng ruộng nhưng khung khác.

## Kết quả (`UAV/dataset_clean_v1`)
| subset | ảnh | box |
|---|---|---|
| clean (hardlink) | 1132 | 10024 |
| relabel (bản sao, sửa thoải mái) | 102 | 2163 |
| near_dup (không đưa ra) | 257 | 5589 |
| excluded | 744 | 4398 |

`clean`: thai_lan 1023, Images_4 37, Images_AAA 17, Images_EEE 55. `manifest.csv` ghi quyết định, lý do và đường dẫn mới cho từng ảnh gốc.
Không sửa file trong `clean/` tại chỗ: đó là hardlink tới dữ liệu gốc.

## Giới hạn / CHƯA BIẾT
- Đánh giá độ đầy đủ nhãn là định tính (xem mẫu), chưa đo.
- `thai_lan` chiếm 90% tập clean. dataset_1 và dataset_2 rất giống nhau (1541 cặp cos > 0.95) và chưa có thông tin chuyến bay, nên cần xác định nhóm trước khi chia train/val/test.
- Loài cây ở `Images_DDD` chưa được xác minh.

## Tái lập
```
python scripts/uav_audit.py --root "New folder/New folder" --out outputs/uav_audit
python scripts/uav_embed_dinov2.py --root "New folder/New folder" --csv outputs/uav_audit/images.csv --out outputs/uav_audit/emb_dinov2_base
python scripts/uav_build_clean.py --root "New folder/New folder" --audit outputs/uav_audit --decisions outputs/uav_audit/group_decisions.csv --out UAV/dataset_clean_v1
```
