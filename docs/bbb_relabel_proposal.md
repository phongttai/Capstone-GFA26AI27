# Images_BBB: lan truyền nhãn từ frame đầu do người dùng sửa

**Cập nhật 2026-10-27 08:35: ĐÃ ÁP DỤNG** theo yêu cầu của người dùng. Người dùng đã duyệt bằng `review.html`: frame 1–49 đánh dấu "cần sửa", ghi chú "ghi đè lên file gốc, tôi vào sửa tay".
- Lệnh đã chạy: `python scripts/bbb_apply_proposals.py`. Nhãn được ghi tại chỗ, nên hardlink tới `UAV/dataset_v2` cũng nhận bản mới.
- Bản gốc được sao lưu ở `outputs/bbb_relabel/backup_original_labels_2026-10-27/`. Hoàn tác bằng `--restore`.
- Trạng thái nhãn: bản nháp tự động, **chờ người dùng sửa tay trong LabelImg**. Chưa phải nhãn đã kiểm chứng.

Ngày 2026-10-27. Người dùng gán lại `youtube_1/label/label_images_BBB/coconut_00000.txt` (sửa lúc 08:16).
- Nhãn mới có 79 box. Bản gốc trong `UAV/dataset_clean_v1/relabel/...` có 41 box.
- So với bản gốc: 40 box được chỉnh lại (IoU 0.5–0.99, box hơi chặt hơn, cạnh trung vị 112 px so với 116 px), 1 box bị bỏ, 38 box được thêm.

## Lưu ý quan trọng: hardlink
`coconut_00000.txt` trong thư mục thô là **hardlink** với `UAV/dataset_v2/labels/train/Images_BBB/yt1_Images_BBB_coconut_00000.txt`.
Vì vậy việc sửa nhãn thô đã đổi luôn nhãn train của `train_AB`. Câu "dữ liệu thô không bị sửa" trong `docs/uav_clean_v1.md` không còn đúng cho file này.
Khi áp dụng các đề xuất dưới đây, phải chọn rõ ghi vào đâu.

## Cách làm (`scripts/bbb_propagate_labels.py`)
1. Ước lượng chuyển động camera giữa hai frame liền nhau: SIFT + RANSAC phép đồng dạng (tịnh tiến, xoay, đổi tỉ lệ).
   Mỗi cặp frame có trên 2.200 điểm khớp hợp lệ.
2. Dời từng box của frame 0 theo chuyển động đó, rồi tinh chỉnh tại chỗ bằng so khớp mẫu (NCC ≥ 0.6, tìm trong ±24 px).
3. Box bị cắt ở mép frame 0: khi tán đã lộ hết, nếu có box cũ do người vẽ phủ ≥ 50% thì thay bằng box đó. Nếu không, giữ nguyên và đánh dấu "cần xem".
4. Nhãn cũ của frame t không khớp box nào (IoU < 0.3):
   - tâm nằm **ngoài** vùng frame 0 nhìn thấy (cây mới lộ ra): giữ lại;
   - tâm nằm **trong** vùng đó: không giữ, vì người dùng đã quyết ở frame 0. Các box này được liệt kê để duyệt.

## Kết quả (`outputs/bbb_relabel/`)
- `proposed_labels/coconut_00001..00049.txt`: 79–83 box/frame. Nhãn cũ chỉ có 21–36 box/frame.
- `boxes.csv`: nguồn của từng box. Tổng trên 49 frame:
  - dò theo 3.596;
  - cắt mép cần xem 232;
  - mép thay bằng box cũ 43;
  - nhãn cũ ở vùng mới 47;
  - nhãn cũ không giữ 171.
- `review.html`: trang duyệt (mở tại thư mục này), có đánh dấu Đạt / Cần sửa và xuất CSV.

## Giới hạn
- Vùng mới lộ ra (ngoài vùng frame 0) vẫn **chỉ có nhãn một phần** như nhãn cũ. Camera bay lên nên vùng này lớn dần về cuối video.
  Frame cuối vẫn chưa phải nhãn đầy đủ.
- Box dò theo giữ kích thước theo tỉ lệ camera; không tự co giãn theo hình dạng tán ở từng frame.
- Đây là đề xuất tự động, chưa được kiểm chứng bằng mắt từng frame.

## Tái lập
```
python scripts/bbb_propagate_labels.py --images "New folder/New folder/youtube_1/images/Images_BBB" --labels "New folder/New folder/youtube_1/label/label_images_BBB" --out outputs/bbb_relabel
python scripts/bbb_review_html.py --review outputs/bbb_relabel/review.json --out outputs/bbb_relabel/review.html
```
Cần OpenCV (`opencv-python-headless`; lần chạy này dùng bản 5.0.0 cài trong thư mục tạm, chưa có trong môi trường dự án).

## Lần 2 (2026-10-27, khoảng 09:00): gán từ các frame mốc do người dùng sửa (ĐỀ XUẤT, chưa ghi đè)
- Mốc: frame 0 cùng 20 frame người dùng sửa tay sau lần 1 (8–16, 20–25, 31–35), 79–91 box/frame. Các frame mốc được giữ nguyên, không ghi.
- Những frame còn lại (1–7, 17–19, 26–30, 36–49) được dò từ mốc gần nhất ở cả hai phía. Gộp hai phía như sau:
  - cùng một tán thì lấy trung bình có trọng số theo khoảng cách tới mốc;
  - nếu một phía bị cắt mép ở mốc thì lấy box của phía không bị cắt;
  - tán chỉ thấy ở một phía vẫn giữ.
  Kết quả 83–87 box/frame. Script: `scripts/bbb_propagate_multi.py`; trang duyệt: `scripts/bbb_review_html_multi.py`.
- Frame 36–49 chỉ có mốc 35 phía trước. Dải mép mà mốc 35 chưa thấy tăng dần tới 9,8% khung hình ở frame 49.
  Cây trong dải này có thể còn thiếu nhãn. Theo yêu cầu dừng chạy mô hình, **không** dùng detector để lấp dải này.
- Kết quả nằm ở `outputs/bbb_relabel_v2/` (`proposed_labels/`, `boxes.csv`, `review.json`, `review.html`).
- **ĐÃ ÁP DỤNG lần 2** (2026-10-27): người dùng duyệt "đều đạt". Đã ghi 29 frame (1–7, 17–19, 26–30, 36–49) bằng lệnh
  `python scripts/bbb_apply_proposals.py --proposed outputs/bbb_relabel_v2/proposed_labels --backup outputs/bbb_relabel_v2/backup_before_apply --expect outputs/bbb_relabel/proposed_labels`.
  - Không có file nào bị bỏ qua. 21 frame mốc giữ nguyên. Hardlink tới `UAV/dataset_v2` khớp cả 50 file.
  - Sau khi ghi: 79–91 box/frame, tổng 4.243 box.
  - Hoàn tác: `--restore --backup outputs/bbb_relabel_v2/backup_before_apply`.
  - Lưu ý còn lại: dải mép frame 36–49 nằm ngoài vùng mốc 35 có thể còn thiếu cây.

## Lần 3 (2026-10-27): ĐÃ ÁP DỤNG
- Người dùng sửa tay frame 49 (87 → 102 box, gồm dải mép mới) và sửa lại mốc 33.
- Có 22 mốc: 0, 8–16, 20–25, 31–35, 49. Lệnh chạy:
  `python scripts/bbb_propagate_multi.py ... --anchors <22 mốc> --out outputs/bbb_relabel_v3`.
- Frame 36–48 nay được gán từ cả hai mốc 35 và 49, 103 box/frame. Kích thước box nội suy giữa hai mốc: cạnh trung vị 100 → 95,6 → 94,5 px ở frame 35 / 42 / 49.
  Không có box trùng (IoU lớn nhất giữa hai box trong cùng frame là 0,26).
- Đã ghi 28 file bằng
  `bbb_apply_proposals.py --proposed outputs/bbb_relabel_v3/proposed_labels --backup outputs/bbb_relabel_v3/backup_before_apply --expect outputs/bbb_relabel_v2/proposed_labels`.
  - Thực chất chỉ frame 36–48 đổi nội dung; frame 1–30 không đổi.
  - Hardlink tới `dataset_v2` khớp cả 50 file.
  - Tổng 4.468 box, 79–103 box/frame.
  - Hoàn tác: `--restore --backup outputs/bbb_relabel_v3/backup_before_apply`.

## Lần 4 (2026-10-27): hoàn thiện, ĐÃ ÁP DỤNG (người dùng: "Bạn tự hoàn thiện hết đi")
**Đo độ chính xác trước khi sửa** (`scripts/bbb_validate_propagation.py`):
- Cách đo: giấu 8 frame người dùng đã gán, dự đoán lại từ các mốc cách 2–14 frame, ghép một-một với box của người dùng.
- Box khớp: IoU trung bình 0,955, lệch tâm trung vị 0,8 px, sai số kích thước trung vị 0 px.
- Thử hai cải tiến, chỉ giữ cái nào làm số đo tốt lên:
  - Kéo dài box bị cắt mép theo tỉ lệ w/h = 1,036 (trung vị của box người dùng): với nhóm box này, IoU 0,819 → 0,844, sai số kích thước −2,2 → +0,4 px. **Giữ.**
  - Thu vùng tìm kiếm vào trong khung ảnh: số box được tinh chỉnh 581 → 641/650. **Giữ.**
  - Hạ ngưỡng NCC xuống 0,5: không thay đổi gì. **Bỏ.**
- Recall 0,966 / precision 0,950 là do chính các frame mốc không nhất quán với nhau, vì có tán được gán ở frame này nhưng sót ở frame khác.

**Hoàn thiện mốc** (`scripts/bbb_complete_anchors.py`):
- Thêm vào mỗi frame mốc những tán người dùng đã gán ở mốc lân cận nhưng sót ở frame này. Box của người dùng không bị sửa hay xóa.
- Điều kiện thêm:
  - box được tinh chỉnh, NCC ≥ 0,6;
  - nằm trọn trong ảnh;
  - IoU < 0,2 với mọi box đã có;
  - không trùng tán với box nào.
- Lặp xuôi/ngược đến khi không còn gì để thêm (3 vòng): +266 tán trên 22 mốc. Kiểm tra bằng mắt ở frame 0, 31, 32, 33: các tán thêm đều là tán dừa thật.
  Ở mép trái frame 0, các tán thêm chỉ thấy một phần.

**Gán lại các frame còn lại** (`scripts/bbb_propagate_multi.py`, có kéo dài box cắt mép) từ bộ mốc đã hoàn thiện, rồi ghi bằng `scripts/bbb_apply_completion.py`:
- Frame mốc giữ nguyên từng dòng của người dùng, chỉ nối thêm tán mới vào cuối.
- 28 frame còn lại được thay bằng đề xuất mới.
- Bản sao lưu toàn bộ 50 file trước khi ghi nằm ở `outputs/bbb_relabel_v5/backup_before_apply/`.

**Kết quả cuối:**
- 50 file, 92–109 box/frame, tổng 4.972 box.
- 0 dòng sai định dạng; IoU lớn nhất giữa hai box trong cùng frame là 0,255 (không trùng).
- Hardlink tới `UAV/dataset_v2` khớp cả 50 file.

**Hệ quả cần quyết định:** Images_BBB đang ở tầng B (nhãn một phần, chỉ dùng để train) trong `docs/uav_split_v2.md`.
Nay nhãn đã gần đầy đủ, nên người dùng cần quyết định có đổi tầng hay không. Chưa đổi gì trong bản chia.
