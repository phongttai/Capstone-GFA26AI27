"""Build a separate Word file with the lecturer-style review of docs/KLTN_GFA26AI27_Capstone_Report.pdf (10/12).

The thesis PDF and the detailed reports are NOT modified. The formatting (styles, header/footer, numbering) is
borrowed from docs/bao_cao_chi_tiet_detection.docx, whose body is replaced in a NEW file.
Output: docs/nhan_xet_KLTN_GFA26AI27_20261210.docx
Run from D:/KLTN_Code:  python coconut_detection/tools/report_docx/build_review_kltn_20261210.py
"""
import importlib.util
import re
import zipfile
from pathlib import Path

_s = importlib.util.spec_from_file_location("u9", Path(__file__).with_name("update_report_20261209.py"))
u = importlib.util.module_from_spec(_s)
_s.loader.exec_module(u)
H, P, LI, T = u.H, u.P, u.LI, u.T

ROOT = u.ROOT
TEMPLATE = ROOT / "docs/bao_cao_chi_tiet_detection.docx"
OUT = ROOT / "docs/nhan_xet_KLTN_GFA26AI27_20261210.docx"
HEADER = "Nhận xét khóa luận GFA26AI27 – bản góp ý 10/12/2026"


def body():
    o = []
    o.append(H(1, "NHẬN XÉT KHÓA LUẬN GFA26AI27 (bản góp ý để nhóm sửa)"))
    o.append(P("KLTN_GFA26AI27_Capstone_Report.pdf (100 trang), bản trong thư mục docs/ ngày 10/12/2026. "
               "File PDF gốc KHÔNG bị sửa; đây là bản góp ý riêng.", "Tài liệu được nhận xét: "))
    o.append(P("docs/bao_cao_chi_tiet_detection.docx (đến A14), docs/bao_cao_chi_tiet_classification.docx (đến B10), "
               "outputs/tong_hop_chi_so/tong_hop_chi_so_20261209.xlsx, docs/baseline_selection.md và nhật ký dự án.",
               "Đối chiếu với: "))
    o.append(P("Cột 'Người sửa' và 'Đã sửa' để nhóm tự điền khi chia việc. Số trang ghi theo file PDF.",
               "Cách dùng: "))

    # 1
    o.append(H(2, "1. Đánh giá tổng thể"))
    o.append(P("Đây là điểm mạnh hiếm có ở khóa luận đại học. Về mặt khoa học, bài ở mức tốt.", "Điểm mạnh. "))
    for t in [
        "Chốt giao thức đánh giá trước khi đọc test, có mã SHA-256 làm bằng chứng.",
        "Báo cáo 3 seed dưới dạng mean ± std, không chọn seed đẹp.",
        "Kiểm rò rỉ dữ liệu bằng SIFT và DINOv2; chia theo video/nhóm.",
        "Tái hiện baseline neo vào đúng một bài báo (Fu et al. 2026) và giải thích từng khoảng chênh.",
        "Nêu trung thực các kết quả bất lợi cho mô hình đề xuất (YOLO26n-cls thua ConvNeXt; Faster R-CNN có F1/mAP cao hơn YOLO).",
        "Ghi rõ các chỗ lệch giao thức; có bootstrap ghép cặp cho classification; báo cáo chỉ số theo từng nguồn dữ liệu.",
    ]:
        o.append(LI(t))
    o.append(P("Bài chưa nộp được vì 4 lý do:", "Hiện trạng. "))
    for t in [
        "Còn khoảng 15 chỗ để trống (mục 4).",
        "Nội dung dừng ở ngày 29/11, thiếu toàn bộ việc làm 08–10/12; một phần việc mới làm thay đổi kết luận (mục 3).",
        "Có vài khẳng định sai so với code và số liệu thật (mục 2).",
        "Chương VI kể theo thứ tự thời gian: hội đồng phải đọc khoảng 7 trang lịch sử v4/v5 mới tới kết quả cuối (mục 5).",
    ]:
        o.append(LI(t))

    # 2
    o.append(H(2, "2. Lỗi sai sự thật hoặc mâu thuẫn (bắt buộc sửa)"))
    rows = [
        ["1", "Bảng 1 (tr. 9) và §2 (tr. 13)",
         "Tên tiếng Việt ở Bảng 1 có 'phân loại bệnh lá dừa… mô hình học sâu', nhưng tr. 13 lại viết tên đăng ký chỉ nói phát hiện và đếm, giữ nguyên. Hai chỗ tự mâu thuẫn.",
         "Chép đúng tên trên biểu mẫu của trường cho cả hai chỗ.", "", ""],
        ["2", "Bảng từ viết tắt, §3.4, §V.1",
         "Viết BoT-SORT dùng appearance/ReID. Thực tế with_reid: false; chỉ dùng Kalman XYWH + CMC với ma trận chuyển động lấy từ GMC của pipeline.",
         "Bỏ 'appearance'; mô tả đúng như A14.4 của báo cáo chi tiết.", "", ""],
        ["3", "Bảng 12, Bảng 23, §4.1",
         "Gọi YOLO26 là 'NMS-free'. Dự án chạy head one-to-many + NMS (end2end=False), rồi hậu xử lý core_nms 0,3.",
         "Ghi: 'kiến trúc hỗ trợ end-to-end, nhưng dự án dùng nhánh có NMS'.", "", ""],
        ["4", "§V.1.3 (tr. 53), §VI.2.3, Kết luận (viii), Phụ lục C (dòng 29/11)",
         "Ghi 'chưa có GT tracking, luật đếm chưa được kiểm chứng'. Nay đã có GT ID do người kiểm cho 1 video.",
         "Thay bằng kết quả A14 (mục 3a).", "", ""],
        ["5", "Kết luận, ý 2",
         "'Most accurate and stable counter' mâu thuẫn với §VI.2.1, nơi chính bài thừa nhận Faster R-CNN có 2/3 seed đếm bằng hoặc tốt hơn.",
         "Đổi thành 'lowest mean MAE and most stable, at the lowest cost'.", "", ""],
        ["6", "§VI.1.10",
         "'ConvNeXt best on every test metric' sai: recall lớp healthy của EfficientNetV2-S (0,64) cao hơn ConvNeXt (0,62).",
         "Viết 'on every summary metric (macro-F1, ROC-AUC, MCC)'.", "", ""],
        ["7", "SRQ4 (tr. 74), Bảng 46 #5",
         "Kết quả 17/38 so với 8 được quy hết cho độ phân giải, nhưng run 1024 đổi đồng thời lr 0,01 → 0,001.",
         "Nêu rõ hai yếu tố chưa được tách riêng (cần đối chứng 512 + lr 0,001).", "", ""],
        ["8", "'ids follow capture order', 'consecutive ids same frond', G6, §4.5 'split by photo session', Phụ lục C 26/10, tr. 54",
         "Mâu thuẫn với việc nhóm đã rút lại ngày 29/11: id ảnh lá do người tự gán, không mang thông tin buổi chụp.",
         "Mô tả cách gom nhóm (cùng độ phân giải + id gần nhau + DINOv2) là một cách xấp xỉ; không gọi là 'session'.", "", ""],
        ["9", "Risk register, §V.1.3, §2.3",
         "'26/26 crowns diseased' bị khái quát cho mọi trường hợp. Demo 08/12 (video 16341599, Full HD) có 8 tán 'Bình thường'; ghép pipeline 11/11 cho 33 % diseased. Không tìm thấy nguồn của 26/26 trong nhật ký.",
         "Ghi rõ classifier, video. Kết luận đúng hơn: nhãn không ổn định, đổi theo độ phân giải đầu vào, chưa có GT UAV.", "", ""],
        ["10", "§3.5 và hàng Presentation (outputs/deploy/web/)",
         "Một chỗ nói chưa có giao diện web, chỗ khác dẫn tới thư mục web demo.",
         "Thống nhất: có demo web/video hay chưa.", "", ""],
        ["11", "'Each run took 40 min–2 h'",
         "Đã cũ: e40 khoảng 6,5 h, yoloprep khoảng 11 h trên T4.",
         "Sửa con số.", "", ""],
        ["12", "Bảng 47",
         "Ô macro-F1 theo seed của YOLO26n-cls để '–'. GFLOPs tính ở 224 px trong khi mô hình chạy ở 1024 px.",
         "Điền 3 seed; tính GFLOPs ở 1024 px hoặc ghi chú rõ.", "", ""],
        ["13", "§VI.1.10, Phụ lục C",
         "Ngưỡng chính vẫn ghi 'under discussion'.",
         "Nhóm chốt trước khi nộp. Số liệu B10 ủng hộ giữ epoch 50 @ 0,5.", "", ""],
    ]
    o.append(T(["#", "Vị trí", "Vấn đề", "Cách sửa", "Người sửa", "Đã sửa"], rows, [3, 14, 34, 27, 9, 7]))

    # 3
    o.append(H(2, "3. Nội dung mới chưa có trong khóa luận"))
    o.append(H(3, "3a. Tracking (A14) – đề xuất thành mục VI.1.12"))
    o.append(P("Video 19063469, 205 khung Full HD, 23 cây, 1993 box; ID do người kiểm và sửa toàn bộ trong CVAT. "
               "Detector và tracker chỉ chạy ở keyframe (tối đa 24 khung, hoặc khi tán dịch ≥ 0,5 cạnh tán trung vị); "
               "khung giữa chỉ bù chuyển động camera (GMC).", "Dữ liệu và cách đo. "))
    o.append(T(["Chỉ số", "BoT-SORT", "ByteTrack"], [
        ["HOTA", "0,496", "0,296"], ["MOTA", "0,545", "0,306"], ["IDF1", "0,713", "0,426"],
        ["IDSW", "0", "6"], ["Precision / Recall", "0,967 / 0,565", "—"], ["Đếm", "20/23", "20/23"],
        ["FPS (CPU, Full HD)", "59,8 ± 2,0", "61,1 ± 3,9"]], [30, 35, 35]))
    o.append(P("58 % box GT chạm mép khung (recall ở mép 0,41, trong khung 0,78) và độ trễ khi tạo track tính theo keyframe; "
               "không phải do detector hỏng.", "Recall thấp (0,565) chủ yếu do: "))
    o.append(P("ByteTrack (Zhang et al., ECCV 2022), HOTA (Luiten et al., IJCV 2021), CLEAR MOT (Bernardin & Stiefelhagen, 2008), "
               "IDF1 (Ristani et al., 2016). Cần kiểm lại thông tin xuất bản/DOI trước khi đưa vào.", "Cần thêm tài liệu tham khảo: "))
    o.append(P("Mới đo trên 1 video; ghi rõ trong Limitations.", "Giới hạn: "))

    o.append(H(3, "3b. Baseline 40 epoch và tiền xử lý kiểu YOLO (A10–A11)"))
    o.append(P("Phần quan trọng nhất, vì ảnh hưởng tới câu 'YOLO26n counts best'."))
    for lead, t in [
        ("DeepForest + tiền xử lý YOLO: ", "test MAE 1,97 ± 0,33, thấp hơn YOLO (2,039). Nhưng val MAE 1,24 cao hơn YOLO (1,145), "
         "nên lựa chọn theo val vẫn là YOLO."),
        ("Cách viết: ", "phân tích chạy sau khi đã đọc test, không thay bảng cuối, nhưng phải công bố trung thực. Nếu không, "
         "câu hỏi 'baseline dùng tiling khác thì có công bằng không?' sẽ không có câu trả lời."),
        ("Faster R-CNN e40: ", "AAA 12,30 ± 2,00 (đếm thiếu ở cả 3 seed). Soi từng tầng: 78 % số cây bị mất nằm ở đầu phân loại RoI. "
         "Kết quả này kiểm chứng giả thuyết (b) ở Bảng 31: train lâu hơn không giúp, thậm chí kém đi."),
        ("Limitations: ", "câu 'models differ in tiling' nay đã có thí nghiệm trả lời một phần."),
    ]:
        o.append(LI(t, lead))

    o.append(H(3, "3c. Classification (B10)"))
    o.append(P("Chọn checkpoint theo val AP_healthy không chuyển sang được test: ConvNeXt epoch 50 @ 0,5 đạt 0,755, cao hơn mọi cách "
               "chọn theo val AP_healthy (0,667–0,711). Dùng làm căn cứ chốt ngưỡng (mục 2, dòng 13)."))

    o.append(H(3, "3d. Cập nhật các con số"))
    o.append(LI("Số run detection '34' → 47 (thêm #35–#47). Sửa ở lời cảm ơn, Bảng 12, Bảng 30, phần ethics, Kết luận, Phụ lục B."))
    o.append(LI("Workbook tong_hop_chi_so_20261129.xlsx → bản _20261209."))

    # 4
    o.append(H(2, "4. Chỗ để trống chưa điền"))
    o.append(P("Chỉ cần còn một chỗ trống là hội đồng sẽ đánh giá bài chưa hoàn thiện."))
    blanks = [
        ["Bìa", "<RollNo>"], ["—", "[amount to be filled by team]"], ["6 chỗ", "[to be completed by team]"],
        ["—", "[test report to be added]"], ["—", "[links to be added in Appendix A]"],
        ["—", "[source URLs to be added in Appendix A]"], ["—", "[explain the step from 421 to 85 old healthy train images]"],
        ["—", "[state the core margin in pixels]"], ["§3.5", "[framework and screenshots to be added]"],
        ["§VI.4", "[optional: one paragraph per member]"], ["Phụ lục A", "[GitHub URL], [storage URL], [list of URLs]"],
    ]
    o.append(T(["Vị trí", "Nội dung cần điền", "Người sửa", "Đã sửa"], [b + ["", ""] for b in blanks], [16, 56, 16, 12]))

    # 5
    o.append(H(2, "5. Cách viết so với chuẩn khóa luận"))
    for lead, t in [
        ("Bố cục Chương VI. ", "Đặt kết quả cuối lên trước (v6, data_v4, tracking, CPU). Lịch sử v4/v5 rút còn 1–2 trang tóm tắt; "
         "Bảng 30 và chi tiết đưa vào phụ lục. Hiện kết quả chính tới tr. 64 mới xuất hiện."),
        ("Từ nội bộ. ", "thai_lan, Images_AAA, core_nms, TK, đường dẫn file trong thân bài (§3.2, §3.4), ngày không có năm ('27/11'): "
         "định nghĩa một lần, sau đó dùng 'near-view plantation' / 'far-view video AAA'; đường dẫn file chuyển sang Phụ lục A."),
        ("Kiểm định thống kê cho detection. ", "Chưa có. Faster R-CNN có std 1,345 nên 'YOLO đếm tốt nhất' chưa có khoảng tin cậy. "
         "Đề xuất bootstrap ghép cặp theo ảnh như đã làm cho classification; prediction đã lưu nên chạy rẻ."),
        ("Tài liệu tham khảo. ", "Bài ghi 'IEEE style… alphabetical order', nhưng IEEE đánh số theo thứ tự trích dẫn lần đầu. "
         "Đối chiếu mẫu của FPT rồi thống nhất."),
        ("Dàn trang. ", "Bảng 56 (Phụ lục D) bị float xuống dưới tiêu đề Phụ lục E – dùng [H] hoặc \\clearpage. "
         "Phụ lục C có dòng 'Superseded / 29/11' bị gãy."),
        ("Lập luận yếu. ", "Phụ lục C ghi 'Reason for dropping v3 not recorded' – tìm lý do hoặc bỏ dòng. "
         "Bảng 41 đánh nhãn nguyên nhân (c), (a), còn 'labels' không có nhãn. "
         "Bảng 43 'Review 33 suspected labels' dễ đọc nhầm – nên 'Re-check 33…'."),
        ("Giới hạn về nhãn AAA. ", "Nhãn đã được người duyệt từng box; rủi ro còn lại chỉ là độ phủ (cây không được gợi ý). "
         "Viết theo hướng này, không gọi là nhãn thiên lệch."),
    ]:
        o.append(LI(t, lead))

    # 6
    o.append(H(2, "6. Chính tả và ngữ pháp"))
    for t in [
        "Chính tả Anh–Anh khá nhất quán (labelled 65 lần, optimis- 19, quantis- 24). Dạng Anh–Mỹ chỉ trong tên file, tên bài báo: chấp nhận được.",
        "'unlabelable' (4 lần) sai → 'unlabellable' hoặc 'areas that cannot be labelled tree by tree'.",
        "Văn bản trích từ PDF bị mất khoảng trắng; đó là lỗi công cụ trích xuất, chưa kiểm được khoảng trắng thật – nhóm xem bằng mắt vài trang.",
        "Ngữ pháp nhìn chung chuẩn, câu học thuật rõ; lỗi chủ yếu nằm ở nội dung, không ở ngôn ngữ.",
    ]:
        o.append(LI(t))

    # 7
    o.append(H(2, "7. Cần kiểm chứng (chưa xác minh được)"))
    for t in [
        "YOLO26 'released September 2025' và nguồn [37] arXiv:2509.25164.",
        "Con số 0,2 % của Mazinani et al.",
        "Accuracy 0,888 / 0,887 của Richter & Kim.",
    ]:
        o.append(LI(t))
    o.append(P("Fu et al. ở Bảng 31 khớp docs/baseline_selection.md. Số cuối detection 2,039 / 2,638 / 2,754; classification "
               "0,755 / 0,644 / 0,628; split v6 1.581 ảnh / 25.488 box; INT8 44 ms; 0,37–0,46 s/keyframe đều khớp nhật ký.",
               "Đã khớp: "))

    # 8
    o.append(H(2, "8. Thứ tự ưu tiên"))
    o.append(T(["Ưu tiên", "Việc", "Người sửa", "Đã sửa"], [
        ["1", "Điền hết chỗ trống (mục 4)", "", ""],
        ["2", "Sửa 13 lỗi ở mục 2", "", ""],
        ["3", "Thêm tracking (A14) và phân tích baseline e40/yoloprep; công bố trung thực số DeepForest-yoloprep", "", ""],
        ["4", "Sắp lại Chương VI", "", ""],
        ["5", "Thêm tài liệu tham khảo tracking, chuẩn hóa định dạng IEEE", "", ""],
    ], [10, 60, 18, 12]))
    return "".join(o)


def main():
    assert not OUT.exists(), f"{OUT} đã tồn tại – không ghi đè"
    zin = zipfile.ZipFile(TEMPLATE)
    x = zin.read("word/document.xml").decode("utf8")
    s = x.index("<w:body>") + len("<w:body>")
    e = x.rindex("<w:sectPr")
    x = x[:s] + body() + x[e:]
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            data = zin.read(it.filename)
            if it.filename == "word/document.xml":
                data = x.encode("utf8")
            elif it.filename == "word/header1.xml":
                h = data.decode("utf8")
                h = re.sub(r"Báo cáo chi tiết[^<]*", HEADER, h)
                data = h.encode("utf8")
            zout.writestr(it, data)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
