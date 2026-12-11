"""11/12 (lượt 3): baseline CHÍNH = bản dùng tiền xử lý của YOLO (người dùng chốt 11/12).

Bảng chính: YOLO26n A + Faster R-CNN / DeepForest tiền xử lý YOLO, 40 epoch, last (3 seed mỗi mô hình).
Số liệu: outputs/final_protocol_v6/comparison_yoloprep/comparison.csv (protocol_table.py trên
frcnn_yp_3seeds, df_yp_3seeds = score_protocol.py chấm lại 11/12, trùng A10.3/A10.4).
Bảng cũ (baseline công thức gốc, dừng sớm) giữ ở A7.1 để đối chiếu.
Việc: (1) Tóm tắt, (2) A7.0 mới, (3) viết lại Phần P (P1 giữ nguyên từ update_report_20261211b.py).
Sao lưu: *_20261211c.docx. Chạy từ D:/KLTN_Code:
  python coconut_detection/tools/report_docx/update_report_20261211c.py
"""
import importlib.util
from pathlib import Path

_b = importlib.util.spec_from_file_location("ub", Path(__file__).with_name("update_report_20261211b.py"))
b = importlib.util.module_from_spec(_b)
_b.loader.exec_module(b)
u = b.u
H, P, LI, T, SRC = u.H, u.P, u.LI, u.T, u.SRC


def main_table():
    return T(["Test (3 seed, mean ± std)", "YOLO26n (A)", "Faster R-CNN (tiền xử lý YOLO)", "DeepForest (tiền xử lý YOLO)"], [
        ["MAE tất cả ↓", "2,039 ± 0,086", "3,700 ± 0,251", "1,971 ± 0,334"],
        ["RMSE ↓", "3,32 ± 0,31", "7,19 ± 0,42", "3,02 ± 0,43"],
        ["bias (dương = đếm thừa)", "−1,08 ± 0,50", "−3,09 ± 0,26", "+0,63 ± 0,97"],
        ["Precision / Recall", "0,870 / 0,831", "0,909 / 0,794", "0,833 / 0,854"],
        ["F1", "0,850 ± 0,002", "0,847 ± 0,003", "0,843 ± 0,004"],
        ["mAP50 / mAP50:95", "0,867 / 0,394", "0,809 / 0,396", "0,860 / 0,369"],
        ["thai_lan: MAE / F1", "1,157 ± 0,150 / 0,894", "0,987 ± 0,146 / 0,894", "1,093 ± 0,067 / 0,870"],
        ["AAA: MAE / F1", "4,36 ± 0,61 / 0,835", "10,84 ± 0,66 / 0,830", "4,28 ± 1,05 / 0,834"],
        ["Val: MAE / F1", "1,145 ± 0,038 / 0,915", "1,239 ± 0,070 / 0,909", "1,241 ± 0,033 / 0,910"],
        ["MAE test từng seed (42 / 43 / 44)", "1,99 / 2,14 / 1,99", "3,81 / 3,88 / 3,41", "2,35 / 1,86 / 1,71"],
        ["Tốc độ T4 (ảnh/s) / GPU đỉnh", "2,06 / 133 MB", "Chưa đo trên T4 (L40S 3,7–4,2; A10G 2,4)",
         "0,67 (s42) / 503 MB"],
        ["Ngưỡng conf chọn trên val (thai | YT)", "0,59–0,60 | 0,33–0,47", "0,10–0,57 | 0,01–0,02", "0,58–0,60 | 0,34–0,55"],
    ], [25, 21, 27, 27])


def a7_new():
    return "".join([
        H(3, "A7.0 Bảng chính (người dùng chốt 11/12): baseline dùng tiền xử lý của YOLO, 40 epoch, last"),
        P("Cả 3 mô hình dùng CHUNG tiền xử lý (CLAHE, tile thai 2048 → 1024 chồng 0,4, YouTube tile 640, Images_4 "
          "không cắt, lặp YouTube 2 lần), cùng ngân sách 40 epoch không dừng sớm, cùng lấy checkpoint epoch cuối và "
          "cùng hậu xử lý protocol_v6. Khác nhau chỉ còn ở mô hình và công thức tối ưu gốc của từng mô hình "
          "(optimizer, lr, augmentation). Baseline công thức gốc (dừng sớm, tile 512) chuyển xuống A7.1 để đối chiếu "
          "với Fu et al. 2026."),
        main_table(),
        SRC("outputs/final_protocol_v6/comparison_yoloprep/comparison.{csv,png}; baseline 3 seed: "
            "outputs/final_protocol_v6/{frcnn_yp_3seeds,df_yp_3seeds}/ (score_protocol.py, chấm lại 11/12, trùng A10.3). "
            "Tốc độ đo trên GPU của nơi train: Faster R-CNN tiền xử lý YOLO train trên AWS nên chưa có số T4."),
        LI("DeepForest và YOLO26n ngang nhau: test MAE 1,97 ± 0,33 so với 2,04 ± 0,09 (chênh nhỏ hơn độ lệch seed của "
           "DeepForest), AAA 4,28 so với 4,36, F1 0,843 so với 0,850. Trên val YOLO tốt hơn (1,145 so với 1,241). "
           "Không kết luận được mô hình nào đếm tốt hơn.", bold_lead="Đếm: "),
        LI("YOLO26n nhanh hơn DeepForest ~3 lần trên T4 (2,06 so với 0,67 ảnh/s) và dùng ít bộ nhớ GPU hơn ~4 lần; "
           "MAE ổn định hơn giữa seed (± 0,09 so với ± 0,33).", bold_lead="Tốc độ: "),
        LI("Faster R-CNN tốt nhất ở thai_lan (0,99) nhưng đếm thiếu nặng ở AAA (10,84, bias −10,5) ở cả 3 seed; "
           "precision cao (0,909) và recall thấp (0,794). Ngưỡng YouTube chọn trên val nằm ở sàn lưới 0,01–0,02.",
           bold_lead="Faster R-CNN: "),
        LI("Lý do chọn YOLO26n là tốc độ với độ chính xác tương đương baseline mạnh nhất, không phải vì thắng mọi "
           "chỉ số.", bold_lead="Kết luận: "),
        LI("bản tiền xử lý YOLO được chạy và đọc test (08–09/12) trước khi được chọn làm bảng chính (11/12). Lý do chọn "
           "là để so sánh cùng điều kiện, không dựa trên số test; nhưng phải ghi rõ thứ tự này trong khóa luận.",
           bold_lead="Giới hạn: "),
        H(3, "A7.1 Bảng cũ: baseline công thức gốc (dừng sớm, tile 512) – giữ để đối chiếu"),
    ])


def cause_rows():
    return [
        ["Sai số AAA lớn hơn thai_lan nhiều (YOLO 4,36 so với 1,16)",
         "Box AAA ~146 px (val YouTube 251 px); YouTube chỉ ~139 khung train",
         "Cảnh xa: cây nhỏ, tán dày chồng nhau ở 1/3 trên khung; ít dữ liệu YouTube để học",
         "Đã kiểm kích thước và tỉ lệ nguồn; chưa cô lập bằng thí nghiệm thêm dữ liệu", "A2.6, A11"],
        ["Seed tốt trên val YouTube chưa chắc tốt trên AAA",
         "Bảng cũ: DeepForest s43 val tốt hơn s44 nhưng AAA 10,16 so với 6,24; YOLO B val tốt hơn A nhưng AAA 7,1 so với 4,4",
         "Val YouTube (31 khung Images_4, EEE) khác cảnh với AAA", "Đã kiểm", "A2.6, A7.1"],
        ["DeepForest đếm ngang YOLO nhưng chậm hơn ~3 lần",
         "Test 1,97 ± 0,33 so với 2,04 ± 0,09; T4 0,67 so với 2,06 ảnh/s",
         "Cùng tiền xử lý nên chênh lệch đến từ mô hình; RetinaNet R50 nặng hơn YOLO26n nhiều lần",
         "Đã kiểm (3 seed); chênh MAE nằm trong nhiễu seed", "A7.0"],
        ["Faster R-CNN đếm thiếu nặng ở AAA (10,84 ± 0,66, bias −10,5)",
         "Ở epoch 40, 334–353 cây AAA mất ở đầu phân loại RoI (65–79 % số cây mất); có box chỉ cho 79–81 % cây",
         "Đầu RoI đẩy cây nhỏ/mơ hồ về nền khi train lâu, nên dù hạ ngưỡng xuống sàn 0,01 vẫn không lấy lại được. "
         "Gốc sâu hơn (CE so với focal, ngân sách lr, mẫu nền nhiễu) chưa tách",
         "Vị trí: đã kiểm; gốc: giả thuyết", "A10, A11.3"],
        ["Tiền xử lý YOLO giúp DeepForest nhưng không giúp Faster R-CNN",
         "DeepForest AAA 4,28 so với 6,97 (e40 gốc), AP50 AAA 0,844 so với 0,741; Faster R-CNN 10,84 so với 12,30, AP50 0,776 so với 0,815",
         "DeepForest: tile 640 giữ cây trọn tile nhiều hơn (0,97 so với 0,91). Faster R-CNN: bị chặn bởi đầu RoI nên tiền xử lý không đổi được",
         "Kết quả test: đã kiểm; val không phân biệt; cơ chế: giả thuyết", "A10, A11"],
        ["DeepForest AAA dao động giữa seed (5,45 / 3,97 / 3,42)",
         "s42 bias AAA +4,7 với ngưỡng YouTube 0,34; s43, s44 bias ≈ −1 với ngưỡng 0,55 / 0,50",
         "Ngưỡng chọn trên val khác nhau giữa seed; điểm của cây khó thấp (12 % cây có box nhưng điểm < ngưỡng)",
         "Đã kiểm", "A10, A11.4"],
        ["YOLO đếm thiếu nhẹ ở AAA (bias −2,3)",
         "Cây mất: phân loại 86, hậu xử lý 40 (s42); cây mất nhỏ hơn (~110–120 so với 145–153 px)",
         "Cây nhỏ/khó bị điểm thấp; NMS nội bộ (IoU 0,7) xóa tán chồng nhau", "Đã kiểm vị trí mất", "A11.5"],
        ["Ngưỡng ảnh hưởng một phần sai số AAA",
         "YOLO s42: AAA 4,39 → 3,11 nếu lấy ngưỡng tốt nhất trên test (chỉ chẩn đoán)",
         "Ngưỡng chọn trên val không tối ưu cho AAA; ~1/3 sai số do ngưỡng, phần còn lại do mô hình",
         "Đã kiểm (không dùng để chọn)", "A7.1, A8"],
        ["Ngưỡng chạm biên lưới",
         "thai 0,59–0,60: YOLO 3 seed, DeepForest 2 seed; YouTube 0,01–0,02 (sàn): Faster R-CNN 3 seed",
         "Lưới 0,01–0,60; không nới sau khi đã đọc test", "Giới hạn đã ghi", "A7.0"],
        ["INT8 làm AAA của YOLO tăng 4,40 → 6,42",
         "F1, mAP50 lệch ≤ 0,005", "Ngưỡng YouTube chọn lại trên val thành 0,57; mô hình gần như không đổi",
         "Đã kiểm", "A9.2"],
        ["Tracking: recall theo khung 0,565, đếm 20/23",
         "58 % box GT chạm mép khung: recall 0,41 (trong khung 0,78); IDSW 0",
         "Cây ở mép và vào cuối clip chưa đủ keyframe; tracker giữ ID tốt, sai số chủ yếu do detector",
         "Đã kiểm (1 video)", "A14.7"],
    ]


def det_part():
    old = b.det_part()
    k = old.find(u.H(2, "P2. Tiền xử lý (trước khi đưa vào mô hình; lúc suy luận làm y hệt)"))
    assert k > 0
    head = old[:k].replace(
        "Lịch sử và các phương án đã bỏ nằm ở A2–A14.",
        "Từ 11/12, bảng chính dùng cùng tiền xử lý, cùng 40 epoch, cùng checkpoint epoch cuối cho cả 3 mô hình "
        "(A7.0). Lịch sử và các phương án đã bỏ nằm ở A2–A14.")
    assert head != old[:k]
    o = [head]

    o += [H(2, "P2. Tiền xử lý (chung cho cả 3 mô hình; lúc suy luận làm y hệt)"),
          T(["Bước", "Cách làm (YOLO26n, Faster R-CNN, DeepForest)", "Lý do"], [
              ["Tăng tương phản", "CLAHE (clip 2,0, lưới 8 × 8) áp 1 lần cho cả ảnh rồi mới cắt tile",
               "Ánh sáng khác nhau giữa nguồn; áp trên cả ảnh để train và suy luận giống nhau (lỗi áp theo tile đã sửa 10/11)"],
              ["thai_lan", "Cắt ô 2048 px, đưa về 1024 px, chồng 0,4", "Ảnh lớn; mỗi ô 2048 thu về đúng cỡ đầu vào 1024"],
              ["YouTube AAA, BBB, CCC", "Tile 640, chồng 0,3",
               "Khung 1920 × 1080: đưa cả khung về 1024 thì tán AAA (~146 px) chỉ còn ~78 px; tile phóng lên đầu vào. "
               "Chồng lấn để mỗi cây nằm trọn ít nhất 1 tile"],
              ["YouTube EEE", "Tile 640, chồng 0,5", "EEE tán lớn hơn, cần chồng nhiều hơn"],
              ["Images_4", "Không cắt, cạnh dài về 1024", "Khung 2720 × 1530; cách xử lý do người dùng chốt trong kế hoạch v6 (27/11)"],
              ["Nhãn box bị tile cắt", "Giữ nếu còn ≥ 30 % (thai) / ≥ 50 % (YouTube) diện tích",
               "Bỏ mảnh tán quá nhỏ, không nhận ra là cây"],
              ["Cân bằng nguồn", "Lặp YouTube 2 lần (YOLO: lặp trong danh sách train; baseline: bản sao hardlink)",
               "YouTube chỉ ~139 khung train; thai_lan vẫn chiếm ~72 % mục train"],
              ["Sau đó, trong mô hình", "YOLO: letterbox 1024. Faster R-CNN: torchvision tự co cạnh ngắn về 800 "
               "(tối đa 1333). DeepForest: biến đổi mặc định của DeepForest 2.1.0",
               "Giữ cách đưa ảnh vào của từng mô hình"]], [16, 40, 44]),
          SRC("detection/configs/models/p_yolo26n_v6_base.yaml, d1_faster_rcnn_r50fpn_v6_yoloprep_e40.yaml, "
              "d2_deepforest_finetune_v6_yoloprep_e40.yaml; CLAHE: detection/configs/base.yaml. Công thức gốc của "
              "baseline (bảng cũ A7.1): ảnh gốc không CLAHE, thai_lan nguyên ảnh, mọi video YouTube kể cả Images_4 "
              "tile 512 chồng 0,25, không lặp.")]

    o += [H(2, "P3. Huấn luyện"),
          T(["Mục", "YOLO26n (A)", "Faster R-CNN R50-FPN", "DeepForest"], [
              ["Khởi tạo", "yolo26n.pt (COCO, Ultralytics 8.4.190)", "torchvision, COCO",
               "weecology/deepforest-tree (RetinaNet, NEON 10 cm)"],
              ["Phần được train", "Đóng băng 11 lớp đầu (backbone)", "3 tầng backbone cuối + đầu", "Toàn mạng (fine-tune)"],
              ["Số epoch / dừng", "40, không dừng sớm", "40, không dừng sớm", "40, không dừng sớm"],
              ["Checkpoint dùng", "last.pt (epoch 40)", "last.ckpt (epoch 40)", "last.ckpt (epoch 40)"],
              ["Optimizer, lr", "AdamW lr0 0,002, cosine tới 0,01×, warmup 3 epoch, wd 5e-4",
               "SGD lr 0,005, momentum 0,9, wd 1e-4, warmup 1.000 bước, ×0,1 ở 67 % và 89 % số bước",
               "SGD lr 0,001, giảm khi val loss chững (mặc định DeepForest: 1e-3 → 1e-4 → 1e-5)"],
              ["Batch, cỡ vào, độ chính xác", "32, 1024 px, AMP", "4, min 800 / max 1333 px, AMP", "8, AMP"],
              ["Augmentation", "mosaic 0,3 (tắt 10 epoch cuối), lật ngang 0,5, không lật dọc, xoay ±5°, dịch 0,1, "
                               "scale 0,5, HSV 0,01/0,3/0,25, erasing 0,4, sáng-tương phản p 0,2, blur p 0,05, motion blur p 0,05",
               "Lật ngang 0,5 (công thức gốc)", "Mặc định DeepForest 2.1.0 (công thức gốc)"],
              ["Tất định / seed", "Có / 42, 43, 44", "Không (GPU) / 42, 43, 44", "Không / 42, 43, 44"],
              ["Máy", "Kaggle T4", "AWS: s42 A10G, s43 và s44 L40S", "s42 Kaggle T4; s43 AWS L40S; s44 AWS A10G"]],
            [16, 30, 27, 27]),
          LI("2 giai đoạn (B, mở toàn mạng ở gđ 2) không hơn 1 giai đoạn trên val (MAE 1,16 so với 1,19) → chọn A, "
             "đơn giản hơn (A5.6). Lấy last.pt thay vì best.pt vì mAP val dao động ±0,07 giữa các epoch, chọn đỉnh "
             "val sẽ lạc quan.", bold_lead="Vì sao YOLO 1 giai đoạn, 40 epoch, last.pt: "),
          LI("Người dùng chốt 11/12: baseline dùng cùng tiền xử lý và cùng ngân sách (40 epoch, checkpoint cuối) với "
             "YOLO; optimizer, lr và augmentation giữ theo công thức gốc của từng baseline. Baseline công thức gốc "
             "(dừng sớm, tile 512) giữ ở A7.1 để đối chiếu với Fu et al. 2026.", bold_lead="Baseline chính: "),
          LI("Faster R-CNN chạy lại s42 trên Kaggle (34 epoch) lệch bản AWS: val mAP50 tile lệch trung bình 0,008, "
             "tối đa 0,029, cùng xu hướng.", bold_lead="Kiểm tái lập: "),
          SRC("Tham số: <run>/ultralytics/args.yaml (YOLO), detection/configs/models/d1_*_v6_yoloprep_e40.yaml, "
              "d2_*_v6_yoloprep_e40.yaml (kế thừa *_v6_e40.yaml và *_v6.yaml). Không dùng Optuna ở v6.")]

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

    o += [H(2, "P5. Đánh giá"),
          LI("Giao thức protocol_v6 viết và lưu (bản sao + sha256) trước khi đọc test; test chỉ chấm 1 lần; "
             "mọi lựa chọn (cấu hình, ngưỡng) làm trên val. Riêng việc chọn bản tiền xử lý YOLO làm baseline chính "
             "diễn ra sau khi đã đọc test của nó (xem giới hạn ở A7.0).", bold_lead="Quy tắc: "),
          LI("Ghép 1–1 box dự đoán với GT theo IoU ≥ 0,5 → Precision, Recall, F1; mAP50 và mAP50:95 (Phần 0).",
             bold_lead="Phát hiện: "),
          LI("MAE, RMSE, bias (dương = đếm thừa), MAPE theo từng ảnh.", bold_lead="Đếm: "),
          LI("Báo riêng thai_lan (chụp gần), AAA (chụp xa) và tất cả; 3 seed, mean ± std. Tốc độ: pipeline đầy đủ "
             "trên GPU (batch 1) và CPU i7-1260P INT8 (A9; CPU đo với tiền xử lý gốc của baseline).",
             bold_lead="Cách báo: "),
          main_table(),
          SRC("outputs/final_protocol_v6/comparison_yoloprep/comparison.csv (A7.0).")]

    o += [H(2, "P6. Nguyên nhân rút ra sau khi xem kết quả đánh giá"),
          b.cause_table(cause_rows()),
          LI("thêm dữ liệu YouTube chụp xa có nhãn (ứng viên youtube_2, chưa kiểm nhãn); val YouTube cùng kiểu cảnh "
             "với test; mở lưới ngưỡng ra ngoài 0,01–0,60 ở lần đánh giá mới; đo tốc độ T4 cho Faster R-CNN tiền xử lý "
             "YOLO. Chưa làm.", bold_lead="Hướng xử lý (đề xuất): ")]
    return "".join(o)


def det_fn(x):
    # (1) tóm tắt
    x = u.replace_text(x, ">Faster R-CNN: MAE 2,64 ± 1,35, F1 0,863, mAP50 0,892, 1,05 ảnh/s<",
                       ">Faster R-CNN (tiền xử lý YOLO): MAE 3,70 ± 0,25, F1 0,847, mAP50 0,809<")
    x = u.replace_text(x, ">DeepForest: MAE 2,75 ± 0,55, F1 0,813, mAP50 0,821, 0,95 ảnh/s<",
                       ">DeepForest (tiền xử lý YOLO): MAE 1,97 ± 0,33, F1 0,843, mAP50 0,860, 0,67 ảnh/s<")
    s, e = u.para_bounds(x, "YOLO26n có MAE trung bình thấp nhất")
    k = x.find("YOLO26n có MAE trung bình thấp nhất", s)
    x = x[:k] + ("Bảng chính đổi 11/12 (A7.0): cả 3 mô hình cùng tiền xử lý YOLO, 40 epoch, checkpoint cuối. "
                 "DeepForest đếm ngang YOLO26n (chênh trong nhiễu seed; val YOLO tốt hơn) nhưng chậm hơn ~3 lần; "
                 "Faster R-CNN đếm thiếu nặng ở AAA. Bảng cũ (baseline dừng sớm) ở A7.1") + x[x.find("</w:t>", k):]
    x = u.replace_text(x, ">Bảng chính A7 không đổi; đây là thí nghiệm phụ<",
                       ">Từ 11/12 bản tiền xử lý YOLO là baseline chính (A7.0)<")
    # (2) A7
    x = u.replace_text(x, "A7. Kết quả cuối (split v6) và cách đọc<",
                       "A7. Kết quả cuối (split v6): A7.0 bảng chính (baseline tiền xử lý YOLO), A7.1 bảng cũ<")
    s, e = u.para_bounds(x, "A7. Kết quả cuối – split v6, protocol_v6")
    x = x[:e] + a7_new() + x[e:]
    x = u.replace_text(x, ">A7. Kết quả cuối – split v6, protocol_v6<",
                       ">A7. Kết quả cuối – split v6, protocol_v6 (bảng chính đổi 11/12)<")
    # (3) Phần P
    s = u.para_bounds(x, b.TITLE)[0]
    e = u.para_bounds(x, "PHẦN A. PHÁT HIỆN VÀ ĐẾM CÂY DỪA")[0]
    x = x[:s] + det_part() + x[e:]
    return x


if __name__ == "__main__":
    import shutil, zipfile
    path = b.DET
    bak = path.with_name(path.stem + "_20261211c.docx")
    assert not bak.exists(), bak
    shutil.copy2(path, bak)
    zin = zipfile.ZipFile(bak)
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            data = zin.read(it.filename)
            if it.filename == "word/document.xml":
                data = det_fn(data.decode("utf8")).encode("utf8")
            zout.writestr(it, data)
    zin.close()
    tmp.replace(path)
    print("updated", path, "backup", bak.name)
