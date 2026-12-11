"""11/12 (lượt 4): CPU INT8 cho baseline chính (tiền xử lý YOLO), đo khi máy rảnh.

Số liệu: outputs/cpu_int8_v6_yoloprep/ (score_frcnn, score_df, bench_idle_20261211.csv;
bench_busy_20261211.csv = lần đo khi container demo còn chạy, không dùng).
Việc: (1) thêm A9.5 trước A10, (2) thêm 1 dòng CPU vào bảng chính (Phần P và A7.0), (3) sửa câu tốc độ ở P5 và dòng mục lục A9.
Sao lưu: *_20261211d.docx. Chạy từ D:/KLTN_Code:
  python coconut_detection/tools/report_docx/update_report_20261211d.py
"""
import importlib.util
import re
import shutil
import zipfile
from pathlib import Path

_b = importlib.util.spec_from_file_location("ub", Path(__file__).with_name("update_report_20261211b.py"))
b = importlib.util.module_from_spec(_b)
_b.loader.exec_module(b)
u = b.u
H, P, LI, T, SRC = u.H, u.P, u.LI, u.T, u.SRC


def a95():
    return "".join([
        H(3, "A9.5 CPU INT8 cho baseline chính (tiền xử lý YOLO, 11/12)"),
        P("Cùng cách lượng tử hóa A9.1 (phần dày INT8 qua OpenVINO, hiệu chỉnh 300 ảnh train seed 0; torchvision giữ "
          "anchor/RPN/RoIAlign/NMS). YOLO26n dùng lại mô hình INT8 ở A9.2. Chỉ seed 42. Ngưỡng conf chọn lại trên val "
          "theo protocol_v6 cho bản INT8."),
        T(["Seed 42, FP32 → INT8", "Faster R-CNN (tiền xử lý YOLO)", "DeepForest (tiền xử lý YOLO)"], [
            ["Test MAE tất cả", "3,81 → 4,18", "2,35 → 2,06"],
            ["Test MAE thai_lan / AAA", "0,94 → 1,01 / 11,37 → 12,53", "1,17 → 1,18 / 5,45 → 4,37"],
            ["Test F1", "0,846 → 0,839", "0,841 → 0,843"],
            ["Test mAP50", "0,807 → 0,807", "0,862 → 0,865"],
            ["Val MAE / F1", "1,18 / 0,909 → 1,22 / 0,910", "1,28 / 0,910 → 1,23 / 0,911"],
            ["Conf chọn trên val (thai | YT)", "0,10 | 0,02 → 0,03 | 0,04", "0,58 | 0,34 → 0,60 | 0,43"],
        ], [30, 35, 35]),
        LI("F1 và mAP50 lệch ≤ 0,007 → INT8 gần như không đổi mô hình. MAE đổi chủ yếu do ngưỡng chọn lại trên val; "
           "MAE DeepForest INT8 thấp hơn FP32 không có nghĩa INT8 tốt hơn. Conf thai DeepForest INT8 = 0,60 nằm ở "
           "biên lưới.", bold_lead="Chất lượng: "),
        T(["Nguồn (số tile/khung)", "YOLO26n (4 luồng)", "Faster R-CNN (8 luồng)", "DeepForest (4 luồng)"], [
            ["thai_lan (6)", "0,59", "4,47", "3,03"],
            ["Images_4 (không cắt)", "0,12", "0,84", "0,58"],
            ["EEE (15)", "0,70", "8,97", "5,10"],
            ["AAA (8)", "0,40", "5,28", "2,93"],
        ], [28, 24, 24, 24]),
        SRC("Giây/khung, trung vị 6 khung mỗi nguồn (val + test), pipeline đầy đủ (CLAHE, tile, suy luận, core_nms), "
            "CPU i7-1260P, OpenVINO INT8, batch 1. Config detection/configs/deployment/cpu_int8_v6_yoloprep.yaml "
            "(quantize_cpu.py --bench) → outputs/cpu_int8_v6_yoloprep/bench_idle_20261211.csv."),
        LI("mỗi mô hình lấy số luồng nhanh nhất của nó. Faster R-CNN 4 luồng chậm hơn và dao động (6,77 / 1,21 / "
           "16,4 / 6,78 s); DeepForest 8 luồng chậm hơn 4 luồng ~10–15 %; YOLO26n 8 luồng ở EEE/AAA chậm gấp đôi "
           "4 luồng (1,44 / 0,78 s), nguyên nhân chưa kiểm (có thể do lõi P/E của i7-1260P).",
           bold_lead="Số luồng: "),
        LI("YOLO26n nhanh hơn DeepForest ~5–7 lần và Faster R-CNN ~7–13 lần trên CPU. YOLO thai_lan 0,59 s khớp lần "
           "đo 29/11 (0,61 s).", bold_lead="So sánh: "),
        LI("lần đo đầu (bench_busy_20261211.csv) chạy khi container demo còn chạy nên chậm hơn ~2 lần ở YOLO; không "
           "dùng. 6 khung mỗi nguồn, 1 seed; chưa đo bộ nhớ đỉnh trên CPU.", bold_lead="Giới hạn: "),
    ])


def det_fn(x):
    x = u.replace_text(x, "A9. Triển khai trên CPU: INT8 và đo tốc độ (29/11)<",
                       "A9. Triển khai trên CPU: INT8 và đo tốc độ (29/11; baseline chính A9.5, 11/12)<")
    # A7.0 và bảng chính trong Phần P (cùng main_table): thêm dòng CPU ngay sau dòng tốc độ T4
    key = "Tốc độ T4 (ảnh/s) / GPU đỉnh"
    pos = [m.start() for m in re.finditer(re.escape(key), x)]
    assert len(pos) == 2, pos
    for k in reversed(pos):
        s = x.rfind("<w:tr>", 0, k)
        e = x.find("</w:tr>", k) + 7
        widths = [int(w) for w in re.findall(r'<w:tcW w:type="dxa" w:w="(\d+)"/>', x[s:e])]
        assert len(widths) == 4, widths
        x = x[:e] + u.row(["CPU i7-1260P INT8, s42 (s/khung, thai | AAA)", "0,59 | 0,40 (4 luồng)",
                           "4,47 | 5,28 (8 luồng)", "3,03 | 2,93 (4 luồng)"], widths) + x[e:]
    x = u.replace_text(x, "CPU i7-1260P INT8 (A9; CPU đo với tiền xử lý gốc của baseline).",
                       "CPU i7-1260P INT8 (A9.5 cho baseline chính; A9.1–A9.4 đo với tiền xử lý gốc của baseline).")
    s, e = u.para_bounds(x, "A10. Train lại baseline 40 epoch và thử tiền xử lý của YOLO cho baseline (08–09/12)")
    return x[:s] + a95() + x[s:]


if __name__ == "__main__":
    path = b.DET
    bak = path.with_name(path.stem + "_20261211d.docx")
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
