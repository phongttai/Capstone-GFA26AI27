"""11/12 (lượt 2): thêm "PHẦN P. QUY TRÌNH CUỐI" vào 2 báo cáo chi tiết.

Người dùng yêu cầu: nêu rõ cách xử lý dữ liệu theo các bước dữ liệu → tiền xử lý → huấn luyện →
hậu xử lý → đánh giá → nguyên nhân rút ra sau khi xem kết quả. Mọi tham số lấy từ config / args.yaml
thực chạy; mọi số lấy từ các mục đã có trong báo cáo (A2.6, A6, A7, A10, A11, A14, B9, B10) và CLAUDE.md §16.
Sao lưu trước khi ghi: *_20261211b.docx. Chạy từ D:/KLTN_Code:
  python coconut_detection/tools/report_docx/update_report_20261211b.py
"""
import importlib.util
import shutil
import zipfile
from pathlib import Path

_s = importlib.util.spec_from_file_location("u9", Path(__file__).with_name("update_report_20261209.py"))
u = importlib.util.module_from_spec(_s)
_s.loader.exec_module(u)
H, P, LI, T, SRC = u.H, u.P, u.LI, u.T, u.SRC

DET = u.ROOT / "docs/bao_cao_chi_tiet_detection.docx"
CLS = u.ROOT / "docs/bao_cao_chi_tiet_classification.docx"
TITLE = "PHẦN P. QUY TRÌNH CUỐI: DỮ LIỆU → TIỀN XỬ LÝ → HUẤN LUYỆN → HẬU XỬ LÝ → ĐÁNH GIÁ → NGUYÊN NHÂN"


def cause_table(rows):
    return T(["Hiện tượng thấy khi đánh giá", "Số liệu", "Nguyên nhân", "Trạng thái", "Chi tiết"], rows,
             [17, 20, 33, 18, 8])


# ======================= DETECTION =======================
def det_part():
    o = [H(1, TITLE, page_break=True),
         P("Phần này gom quy trình CUỐI (split v6, protocol_v6) thành 6 bước theo đúng thứ tự dữ liệu đi qua. "
           "Mỗi bước ghi: làm gì, tham số thực chạy (lấy từ config và args.yaml của run), và lý do. Lịch sử và các "
           "phương án đã bỏ nằm ở A2–A14. Trạng thái nguyên nhân: \"Đã kiểm\" = có số liệu đo trực tiếp; "
           "\"Giả thuyết\" = khớp số liệu nhưng chưa có thí nghiệm cô lập.")]

    # P1 ---------------------------------------------------------------
    o += [H(2, "P1. Dữ liệu: nguồn, nhãn, cách chia"),
          LI("ảnh UAV chụp gần thai_lan (2 lượt bay cùng tuyến) và khung video chụp xa YouTube (Images_4, AAA, BBB, "
             "CCC, EEE).", bold_lead="Nguồn: "),
          LI("YOLO txt, 1 lớp coconut_tree, mỗi cây 1 box ôm tán. Ở một số video, box được gán bù bằng mô hình rồi "
             "người dùng duyệt tay từng box (A3); nhãn AAA đã gán đầy đủ.", bold_lead="Nhãn: "),
          LI("Images_1, 5, 7 (cây quá dày, ảnh mờ, không gán được từng cây), DDD, chinese, youtube_2.",
             bold_lead="Bỏ: "),
          LI("thai_lan sắp thứ tự để ảnh giống nhau của 2 lượt bay nằm cạnh nhau rồi chia theo dải liền: train "
             "1–1102, val 1103–1276, test 1277–1376 (không cặp gần trùng SIFT ≥ 30 inlier nào vắt qua ranh giới). "
             "Video: chia theo nguyên video, riêng Images_4 và EEE chia train | vùng đệm bỏ | val, độ dài đệm đo "
             "bằng SIFT (≥ 16 / ≥ 22 khung). AAA chỉ dùng làm test.", bold_lead="Chia chống rò rỉ: "),
          T(["Nhóm", "train (ảnh / box)", "val (ảnh / box)", "test (ảnh / box)"], [
              ["thai_lan", "1.099 / 8.570", "174 / 1.907", "100 / 859"],
              ["Images_4", "18 / 272", "9 / 97", ""],
              ["Images_EEE", "45 / 908", "22 / 501", ""],
              ["Images_BBB", "50 / 6.461", "", ""],
              ["Images_CCC", "26 / 3.393", "", ""],
              ["Images_AAA", "", "", "38 / 2.520"],
              ["Tổng", "1.238 / 19.604", "205 / 2.505", "138 / 3.379"]], [22, 26, 26, 26]),
          SRC("detection/configs/data/split_v6.yaml → D:/KLTN/UAV/dataset_v6; GT chấm: data/uav_v6/_eval. Chi tiết A2.6.")]

    # P2 ---------------------------------------------------------------
    o += [H(2, "P2. Tiền xử lý (trước khi đưa vào mô hình; lúc suy luận làm y hệt)"),
          T(["Bước", "YOLO26n (đề xuất)", "Faster R-CNN / DeepForest (baseline)", "Lý do"], [
              ["Tăng tương phản", "CLAHE (clip 2,0, lưới 8 × 8) áp 1 lần cho cả ảnh rồi mới cắt tile",
               "Không (ảnh gốc, giữ công thức baseline)",
               "Ánh sáng khác nhau giữa nguồn; áp trên cả ảnh để train và suy luận giống nhau (lỗi áp theo tile đã sửa 10/11)"],
              ["thai_lan", "Cắt ô 2048 px, đưa về 1024 px, chồng 0,4", "Nguyên ảnh (mô hình tự resize bên trong)",
               "Ảnh lớn; mỗi ô 2048 thu về đúng cỡ đầu vào 1024"],
              ["YouTube AAA, BBB, CCC", "Tile 640, chồng 0,3", "Tile 512, chồng 0,25 (cả 5 video)",
               "Khung 1920 × 1080: đưa cả khung về 1024 thì tán AAA (~146 px) chỉ còn ~78 px; tile phóng lên đầu vào. Chồng lấn để mỗi cây nằm trọn ít nhất 1 tile"],
              ["YouTube EEE", "Tile 640, chồng 0,5", "Tile 512, chồng 0,25", "EEE tán lớn hơn, cần chồng nhiều hơn"],
              ["Images_4", "Không cắt, cạnh dài về 1024", "Tile 512, chồng 0,25", "Khung 2720 × 1530; cách xử lý do người dùng chốt trong kế hoạch v6 (27/11)"],
              ["Nhãn box bị tile cắt", "Giữ nếu còn ≥ 30 % (thai) / ≥ 50 % (YouTube) diện tích",
               "Giữ nếu còn ≥ 50 % diện tích", "Bỏ mảnh tán quá nhỏ, không nhận ra là cây"],
              ["Cân bằng nguồn", "Lặp các tile YouTube 2 lần (hardlink)", "Không lặp",
               "YouTube chỉ ~139 khung train; thai_lan vẫn chiếm ~72 % mục train"]], [14, 27, 25, 34]),
          SRC("detection/configs/models/p_yolo26n_v6_base.yaml, d1_faster_rcnn_r50fpn_v6.yaml, "
              "d2_deepforest_finetune_v6.yaml; CLAHE: detection/configs/base.yaml. Baseline giữ tiền xử lý gốc để "
              "tái hiện đúng công thức; bản baseline dùng tiền xử lý của YOLO là thí nghiệm phụ (A10).")]

    # P3 ---------------------------------------------------------------
    o += [H(2, "P3. Huấn luyện"),
          T(["Mục", "YOLO26n (A)", "Faster R-CNN R50-FPN", "DeepForest"], [
              ["Khởi tạo", "yolo26n.pt (COCO, Ultralytics 8.4.190)", "torchvision, COCO",
               "weecology/deepforest-tree (RetinaNet, NEON 10 cm)"],
              ["Phần được train", "Đóng băng 11 lớp đầu (backbone)", "3 tầng backbone cuối + đầu", "Toàn mạng (fine-tune)"],
              ["Số epoch / dừng", "40, không dừng sớm", "≤ 50, dừng sớm patience 10 theo val mAP50 (tile)",
               "≤ 50, dừng sớm patience 10 theo val loss"],
              ["Checkpoint dùng", "last.pt (epoch 40)", "best.ckpt (epoch 1–4)", "best.ckpt (epoch 6–13)"],
              ["Optimizer, lr", "AdamW lr0 0,002, cosine tới 0,01×, warmup 3 epoch, wd 5e-4",
               "SGD lr 0,005, momentum 0,9, wd 1e-4, warmup 1.000 bước, ×0,1 ở 67 % và 89 %", "SGD lr 0,001"],
              ["Batch, cỡ vào, độ chính xác", "32, 1024 px, AMP", "4, min 800 / max 1333 px, AMP", "8, AMP"],
              ["Augmentation", "mosaic 0,3 (tắt 10 epoch cuối), lật ngang 0,5, không lật dọc, xoay ±5°, dịch 0,1, "
                               "scale 0,5, HSV 0,01/0,3/0,25, erasing 0,4, sáng-tương phản p 0,2, blur p 0,05, motion blur p 0,05",
               "Lật ngang 0,5", "Mặc định DeepForest 2.1.0 (config không thêm)"],
              ["Tất định / seed", "Có / 42, 43, 44", "Không (GPU) / 42, 43, 44", "Không / 42, 43, 44"],
              ["Máy", "Kaggle T4", "Kaggle T4", "Kaggle T4"]], [16, 30, 27, 27]),
          LI("2 giai đoạn (B, mở toàn mạng ở gđ 2) không hơn 1 giai đoạn trên val (MAE 1,16 so với 1,19) → chọn A, "
             "đơn giản hơn (A5.6). Lấy last.pt thay vì best.pt vì mAP val dao động ±0,07 giữa các epoch, chọn đỉnh "
             "val sẽ lạc quan.", bold_lead="Vì sao YOLO 1 giai đoạn, 40 epoch, last.pt: "),
          LI("Giữ công thức gốc để so sánh với Fu et al. 2026. Bản train cố định 40 epoch, lấy last (giống YOLO) "
             "là thí nghiệm phụ ở A10; bảng chính không đổi.", bold_lead="Vì sao baseline dừng sớm: "),
          SRC("Tham số: <run>/ultralytics/args.yaml (YOLO), detection/configs/models/d1_*.yaml, d2_*.yaml. "
              "Không dùng Optuna ở v6.")]

    # P4 ---------------------------------------------------------------
    o += [H(2, "P4. Hậu xử lý (giống nhau cho cả 3 mô hình)"),
          LI("Suy luận theo đúng tile của bước P2, lưu mọi box có điểm ≥ 0,01 kèm tile sinh ra box, rồi đưa tọa độ về "
             "ảnh gốc.", bold_lead="1. Suy luận theo tile: "),
          LI("Mỗi box chỉ được giữ nếu tâm box nằm trong vùng lõi của chính tile sinh ra nó (tile có tâm gần tâm box "
             "nhất); sau đó NMS IoU 0,3 trên toàn ảnh. Cách này bỏ box bị cắt cụt ở mép tile và tránh 1 cây được "
             "đếm 2 lần ở vùng chồng lấn. Đã kiểm: NMS 0,3 không xóa cây thật nào (nms_iou_check).",
             bold_lead="2. Gộp vùng chồng tile – core_nms: "),
          LI("Lưới 0,01–0,60, bước 0,01, chọn trên VAL rồi áp nguyên lên test. thai_lan chọn theo MAE nhỏ nhất; "
             "YouTube chọn theo F1 lớn nhất vì ở cảnh xa, chọn theo MAE dễ lấy ngưỡng thấp để FP bù cho cây sót.",
             bold_lead="3. Ngưỡng điểm riêng theo nguồn: "),
          LI("Số cây của ảnh = số box còn lại sau bước 3. Không dùng quy tắc bỏ box chạm mép ảnh (đã bỏ 27/11: GT vẽ "
             "cách mép ~11 px nên quy tắc này tạo 88/90 FN YouTube).", bold_lead="4. Đếm: "),
          LI("Thêm BoT-SORT (bù chuyển động camera) và đếm theo ID track (A12, A14). Bước này không nằm trong bảng "
             "chính.", bold_lead="5. Riêng app video: "),
          SRC("detection/configs/evaluation/protocol_v6.yaml; code: detection/inference/fusion.py (core_nms), "
              "detection/scripts/score_protocol.py.")]

    # P5 ---------------------------------------------------------------
    o += [H(2, "P5. Đánh giá"),
          LI("Giao thức protocol_v6 viết và lưu (bản sao + sha256) trước khi đọc test; test chỉ chấm 1 lần; "
             "mọi lựa chọn (cấu hình, ngưỡng) làm trên val.", bold_lead="Quy tắc: "),
          LI("Ghép 1–1 box dự đoán với GT theo IoU ≥ 0,5 → Precision, Recall, F1; mAP50 và mAP50:95 (Phần 0).",
             bold_lead="Phát hiện: "),
          LI("MAE, RMSE, bias (dương = đếm thừa), MAPE theo từng ảnh.", bold_lead="Đếm: "),
          LI("Báo riêng thai_lan (chụp gần), AAA (chụp xa) và tất cả; 3 seed, mean ± std. Tốc độ: pipeline đầy đủ "
             "trên T4 (batch 1) và CPU i7-1260P INT8 (A9).", bold_lead="Cách báo: "),
          T(["Test (3 seed)", "YOLO26n (A)", "Faster R-CNN", "DeepForest"], [
              ["MAE tất cả ↓", "2,039 ± 0,086", "2,638 ± 1,345", "2,754 ± 0,550"],
              ["bias", "−1,08", "+1,27", "−1,65"],
              ["F1 / mAP50", "0,850 / 0,867", "0,863 / 0,892", "0,813 / 0,821"],
              ["thai_lan MAE / F1", "1,157 / 0,894", "0,990 / 0,901", "0,903 / 0,899"],
              ["AAA MAE / F1", "4,36 ± 0,61 / 0,835", "6,97 ± 4,74 / 0,850", "7,62 ± 2,20 / 0,783"],
              ["MAE từng seed", "1,99 / 2,14 / 1,99", "1,78 / 1,94 / 4,19", "2,58 / 3,37 / 2,31"],
              ["Tốc độ T4 / bộ nhớ GPU", "2,06 ảnh/s / 133 MB", "1,05 / 699 MB", "0,95 / 503 MB"]], [28, 24, 24, 24]),
          SRC("outputs/final_protocol_v6/comparison/comparison.csv (đầy đủ ở A7).")]

    # P6 ---------------------------------------------------------------
    o += [H(2, "P6. Nguyên nhân rút ra sau khi xem kết quả đánh giá"),
          cause_table([
              ["Sai số AAA lớn hơn thai_lan nhiều (YOLO 4,36 so với 1,16)",
               "Box AAA ~146 px (val YouTube 251 px); YouTube chỉ ~139 khung train",
               "Cảnh xa: cây nhỏ, tán dày chồng nhau ở 1/3 trên khung; ít dữ liệu YouTube để học",
               "Đã kiểm kích thước và tỉ lệ nguồn; chưa cô lập bằng thí nghiệm thêm dữ liệu", "A2.6, A11"],
              ["Seed tốt trên val YouTube chưa chắc tốt trên AAA",
               "DeepForest s43 val tốt hơn s44 nhưng AAA 10,16 so với 6,24; v6 B val tốt hơn A nhưng AAA 7,1 so với 4,4",
               "Val YouTube (31 khung Images_4, EEE) khác cảnh với AAA", "Đã kiểm", "A2.6, A7"],
              ["YOLO đếm thiếu nhẹ ở AAA (bias −2,3)",
               "Cây mất: phân loại 86, hậu xử lý 40 (s42); cây mất nhỏ hơn (~110–120 so với 145–153 px)",
               "Cây nhỏ/khó bị điểm thấp; NMS nội bộ (IoU 0,7) xóa tán chồng nhau",
               "Đã kiểm vị trí mất", "A11.5"],
              ["Ngưỡng ảnh hưởng một phần sai số AAA",
               "YOLO s42: AAA 4,39 → 3,11 nếu lấy ngưỡng tốt nhất trên test (chỉ chẩn đoán)",
               "Ngưỡng chọn trên val không tối ưu cho AAA; ~1/3 sai số do ngưỡng, phần còn lại do mô hình",
               "Đã kiểm (không dùng để chọn)", "A7, A8"],
              ["Faster R-CNN dao động mạnh giữa seed (1,78 → 4,19)",
               "best.ckpt ở epoch 1–4 (s44 epoch 1, còn warmup); bản chạy trùng s44 cho 2,59",
               "Dừng sớm theo val mAP tile nhiễu chọn checkpoint quá sớm + GPU không tất định",
               "Đã kiểm", "A5.5"],
              ["Faster R-CNN train đủ 40 epoch đếm thiếu AAA nặng (12,30 ± 2,00)",
               "Ở epoch 40, 78 % cây mất là do đầu phân loại RoI; logit nền −7,1 → −17,1",
               "Đầu RoI đẩy cây nhỏ/mơ hồ về nền khi train lâu. Gốc sâu hơn (CE so với focal, ngân sách lr, mẫu nền nhiễu) chưa tách",
               "Vị trí: đã kiểm; gốc: giả thuyết", "A10, A11.3"],
              ["DeepForest tốt nhất thai_lan, kém nhất AAA",
               "Không mất ứng viên, nhưng 22 % cây có box mà điểm < ngưỡng",
               "Điểm của cây khó thấp (hiệu chỉnh điểm), ngưỡng chung cắt mất",
               "Đã kiểm", "A11.4"],
              ["DeepForest + tiền xử lý YOLO tốt hơn ở AAA (4,28 so với 6,97)",
               "Val gần như bằng nhau (1,24 so với 1,24)",
               "Có thể do tile 640 giữ cây trọn tile nhiều hơn (0,97 so với 0,91); đổi 4 yếu tố cùng lúc",
               "Giả thuyết (chỉ thấy trên test)", "A10"],
              ["Ngưỡng thai_lan chạm biên 0,60",
               "YOLO 3 seed, Faster R-CNN s44", "Lưới chỉ tới 0,60; không nới sau khi đã đọc test",
               "Giới hạn đã ghi", "A7"],
              ["INT8 làm AAA của YOLO tăng 4,40 → 6,42",
               "F1, mAP50 lệch ≤ 0,005", "Ngưỡng YouTube chọn lại trên val thành 0,57; mô hình gần như không đổi",
               "Đã kiểm", "A9.2"],
              ["Tracking: recall theo khung 0,565, đếm 20/23",
               "58 % box GT chạm mép khung: recall 0,41 (trong khung 0,78); IDSW 0",
               "Cây ở mép và vào cuối clip chưa đủ keyframe; tracker giữ ID tốt, sai số chủ yếu do detector",
               "Đã kiểm (1 video)", "A14.7"]]),
          LI("thêm dữ liệu YouTube chụp xa có nhãn (ứng viên youtube_2, chưa kiểm nhãn); val YouTube cùng kiểu cảnh "
             "với test; mở lưới ngưỡng quá 0,60 ở lần đánh giá mới. Chưa làm.", bold_lead="Hướng xử lý (đề xuất): ")]
    return "".join(o)


def det_fn(x):
    x = u.insert_before_para(x, "PHẦN A. PHÁT HIỆN VÀ ĐẾM CÂY DỪA", det_part())
    x = u.insert_before_para(x, "Phần A. Detection và đếm cây", u.toc_line(
        "Phần P. Quy trình cuối 6 bước: dữ liệu → tiền xử lý → huấn luyện → hậu xử lý → đánh giá → nguyên nhân"))
    return x


# ======================= CLASSIFICATION =======================
def cls_part():
    o = [H(1, TITLE, page_break=True),
         P("Phần này gom quy trình CUỐI (data_v4, 1024 px, epoch 50, ngưỡng 0,5) theo thứ tự dữ liệu đi qua. Tham số "
           "lấy từ config và args.yaml thực chạy; lịch sử ở B2–B10. \"Đã kiểm\" = có số đo trực tiếp; "
           "\"Giả thuyết\" = khớp số liệu nhưng chưa có thí nghiệm cô lập.")]

    o += [H(2, "P1. Dữ liệu: nguồn, nhãn, cách chia"),
          LI("ảnh lá dừa chụp cận cảnh (không phải crop tán từ UAV), 2 lớp healthy / diseased.", bold_lead="Nguồn: "),
          LI("healthy = lá xanh, không có tổn thương nào; lá có vài đốm nhỏ vẫn là diseased (người dùng gán lại, "
             "29/11). Đây là nhãn của dataset, không phải chẩn đoán nông học.", bold_lead="Nhãn: "),
          LI("giữ cách chia theo nhóm của v2_2 (ảnh cùng phiên chụp và bản chụp lặp nằm cùng một tập); thêm 55 ảnh "
             "healthy duyệt tay từ Roboflow vào train (tiền tố rf_, không trùng ảnh cũ).", bold_lead="Chia: "),
          T(["Tập", "diseased", "healthy", "Tỉ lệ d : h"], [
              ["train", "1.613", "140", "11,5 : 1"], ["val", "207", "38", "5,4 : 1"],
              ["test", "202", "21", "9,6 : 1"]], [25, 25, 25, 25]),
          SRC("D:/KLTN/Leaf/data_v4/data_v4/data_v4 (đếm lại 11/12). Chi tiết B2.5.")]

    o += [H(2, "P2. Tiền xử lý"),
          LI("xoay theo EXIF, chuyển RGB, đưa về 1.024 × 1.024 (co giãn bilinear, không cắt) một lần từ ảnh gốc, "
             "lưu cache để mọi mô hình dùng chung.", bold_lead="Ảnh vào: "),
          LI("dấu hiệu diseased là đốm nhỏ; 1024 giữ chi tiết ≈ 2,2 lần 512 và đốm thưa mất ở 512. Val seed 0 "
             "(last): macro-F1 0,741 so với 0,617 ở 512 (đổi cùng lúc lr 0,01 → 0,001 nên chưa tách riêng đóng "
             "góp độ phân giải).", bold_lead="Vì sao 1024: "),
          LI("chuẩn hóa theo mô hình (ImageNet mean/std cho ConvNeXt, EfficientNet; /255 cho YOLO).",
             bold_lead="Chuẩn hóa: "),
          SRC("classification/preprocessing/images.py (_square); data/leaf_v4/sq1024_from_orig.")]

    o += [H(2, "P3. Huấn luyện (cùng giao thức cho 3 mô hình)"),
          T(["Mục", "YOLO26n-cls", "ConvNeXt-Tiny / EfficientNetV2-S"], [
              ["Khởi tạo", "yolo26n-cls.pt (ImageNet)", "torchvision, ImageNet"],
              ["Phần được train", "Toàn mạng, 1 giai đoạn", "Toàn mạng, 1 giai đoạn"],
              ["Epoch / checkpoint", "50, không dừng sớm, epoch 50 (last)", "50, không dừng sớm, epoch 50 (last)"],
              ["Optimizer, lr", "SGD lr0 0,001, momentum 0,937, warmup 3, giảm tuyến tính tới 0,01×",
               "SGD lr 0,001, momentum 0,937, Nesterov, wd 5e-4, warmup 3, tuyến tính tới 0,01×"],
              ["Batch, độ chính xác", "16, AMP", "4 × tích lũy 16, AMP"],
              ["Mất cân bằng lớp", "Class weight cân bằng", "Class weight cân bằng"],
              ["Augmentation", "RandomResizedCrop 0,5–1 (scale 0,5), lật ngang 0,5, RandAugment, RandomErasing 0,4 (HSV tự tắt khi bật RandAugment)",
               "RandomResizedCrop 0,5–1, lật ngang 0,5, RandAugment, RandomErasing 0,4"],
              ["Khác biệt còn lại", "Có EMA", "Không EMA; wd cho mọi tham số; thư viện augmentation khác"],
              ["Seed / máy", "0, 1, 2 / Kaggle T4", "0, 1, 2 / Kaggle T4"]], [20, 40, 40]),
          LI("dừng sớm (patience 5/10) không cải thiện test (0,632 / 0,628 so với 0,644 ở 50 epoch); chọn checkpoint "
             "theo val PR-AUC healthy cũng không hơn (B10) → cố định epoch 50 cho mọi mô hình (chốt 11/12).",
             bold_lead="Vì sao 50 epoch, last: "),
          SRC("classification/configs/models/p_yolo26n_cls_v4_r1024_1st_noes.yaml, b_convnext_tiny_v4_r1024_e50.yaml, "
              "b_efficientnetv2s_v4_r1024_e50.yaml; args.yaml của run.")]

    o += [H(2, "P4. Hậu xử lý"),
          LI("softmax → P(diseased); gán diseased nếu P ≥ 0,5 (chốt 11/12). Ngưỡng chọn trên val (0,05–0,19) làm "
             "test kém hơn ở cả 3 seed YOLO (0,622 so với 0,644) nên không dùng.", bold_lead="Ngưỡng: "),
          LI("OpenVINO INT8 (44 ms/ảnh 1024 px trên i7-1260P; val macro-F1 không đổi); trong app video, mỗi ID track "
             "chỉ phân loại 1 lần trên crop tán. Crop UAV lệch miền so với ảnh lá, chưa có nhãn để đánh giá → chỉ "
             "minh họa.", bold_lead="Triển khai: ")]

    o += [H(2, "P5. Đánh giá"),
          LI("lựa chọn được ghi và băm (frozen_before_test.json) trước khi đọc test; mọi lựa chọn làm trên val.",
             bold_lead="Quy tắc: "),
          LI("macro-F1 (chính), F1/precision/recall từng lớp, ROC-AUC, PR-AUC từng lớp, MCC, kappa; 3 seed, "
             "mean ± std; bootstrap ghép cặp 2.000 lần trên test để so 2 mô hình (Phần 0).", bold_lead="Chỉ số: "),
          T(["Test, @0,5 (3 seed)", "ConvNeXt-Tiny", "EfficientNetV2-S", "YOLO26n-cls"], [
              ["Macro-F1", "0,755 ± 0,025", "0,628 ± 0,007", "0,644 ± 0,010"],
              ["F1 healthy (P / R)", "0,561 (0,51 / 0,62)", "0,374 (0,27 / 0,64)", "0,364 (0,33 / 0,41)"],
              ["ROC-AUC", "0,903 ± 0,011", "0,788 ± 0,032", "0,793 ± 0,020"],
              ["PR-AUC healthy", "0,549", "0,313", "0,354"],
              ["Val macro-F1", "0,728", "0,761", "0,695"]], [28, 24, 24, 24]),
          SRC("outputs/analysis/cls_v4_seeds_e50/ (đầy đủ ở B9).")]

    o += [H(2, "P6. Nguyên nhân rút ra sau khi xem kết quả đánh giá"),
          cause_table([
              ["Lớp healthy yếu hơn nhiều so với diseased",
               "F1 healthy 0,36–0,56, F1 diseased ~0,92; train 140 healthy so với 1.613 diseased",
               "Ít và kém đa dạng ảnh healthy; class weight chỉ cân số lượng, không bù được độ đa dạng",
               "Số lượng: đã kiểm; mức cải thiện khi thêm dữ liệu: giả thuyết", "B6, B9"],
              ["Một số lá healthy val sai ở mọi cấu hình",
               "6/38 lá healthy val không có lá giống trong train (DINOv2 cos 0,66–0,81)",
               "Kiểu lá chưa xuất hiện trong train", "Đã kiểm", "Phân tích độ phủ val healthy"],
              ["Khó tách healthy với lá có đốm nhỏ",
               "Test: AUC healthy so với ảnh chuyển healthy → diseased chỉ 0,61–0,62",
               "Đốm nhỏ là dấu hiệu duy nhất và một phần mất khi resize", "Đã kiểm AUC; vai trò resize: giả thuyết",
               "B5, B9"],
              ["Học thuộc train",
               "YOLO 512 seed 0: train loss 0,13 → 0,04, val loss 0,59 → 0,72. Bản cuối: test ROC-AUC EfficientNet/YOLO đỉnh ~epoch 10 rồi giảm còn ~0,79",
               "Dữ liệu healthy ít; train lâu khớp phân bố train", "Đã kiểm (test chỉ ghi, không dùng để chọn)", "B9"],
              ["Val và test xếp hạng khác nhau",
               "EfficientNet val cao nhất (0,761) nhưng test thấp nhất (0,628)",
               "Val chỉ 38 healthy (1 lá = ±0,013 macro-F1), test 21 healthy → nhiễu lớn", "Đã kiểm", "B9"],
              ["ConvNeXt-Tiny tốt nhất",
               "Hơn YOLO +0,111 macro-F1 (KTC 0,04–0,19), +0,111 AUC",
               "Khác biệt gồm cả kiến trúc, EMA, weight decay, thư viện augmentation → chưa tách được phần do kiến trúc",
               "Kết quả: đã kiểm; nguyên nhân: chưa tách", "B9"],
              ["Ngưỡng chọn trên val không chuyển sang test",
               "Ngưỡng val 0,05–0,19 → test 0,622 so với 0,644 ở 0,5", "Val nhỏ, xác suất healthy lệch giữa val và test",
               "Đã kiểm", "B9, B10"]]),
          LI("YOLO26n-cls kém ConvNeXt-Tiny về chất lượng nhưng nhanh hơn nhiều trên CPU (B8) → đánh đổi tốc độ – "
             "chất lượng. Bổ sung healthy đa dạng vào cả train, val và test (chia theo nhóm) là hướng tiếp theo; mức "
             "cải thiện cần learning curve để kiểm.", bold_lead="Kết luận và hướng xử lý: ")]
    return "".join(o)


def cls_fn(x):
    x = u.insert_before_para(x, "PHẦN B. PHÂN LOẠI LÁ DỪA", cls_part())
    x = u.insert_before_para(x, "Phần B. Classification lá dừa", u.toc_line(
        "Phần P. Quy trình cuối 6 bước: dữ liệu → tiền xử lý → huấn luyện → hậu xử lý → đánh giá → nguyên nhân"))
    x = u.replace_text(x, "3 seed; ngưỡng 0,5 chưa chốt;", "3 seed; ngưỡng 0,5 (chốt 11/12);")
    return x


def rewrite(path, fn, hdr=None):
    bak = path.with_name(path.stem + "_20261211b.docx")
    assert not bak.exists(), f"{bak} đã có – không ghi đè bản sao lưu"
    shutil.copy2(path, bak)
    zin = zipfile.ZipFile(bak)
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            data = zin.read(it.filename)
            if it.filename == "word/document.xml":
                data = fn(data.decode("utf8")).encode("utf8")
            elif hdr and it.filename == "word/header1.xml":
                h = data.decode("utf8")
                assert h.count(hdr[0]) == 1, path
                data = h.replace(*hdr).encode("utf8")
            zout.writestr(it, data)
    zin.close()
    tmp.replace(path)
    print("updated", path, "backup", bak.name)


if __name__ == "__main__":
    rewrite(DET, det_fn)
    rewrite(CLS, cls_fn, ("cập nhật 10/12/2026", "cập nhật 11/12/2026"))
