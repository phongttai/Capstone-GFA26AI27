"""Second 10/12 pass on the detailed reports: bring the summary parts in line with A14 and the 10/12 workbook.

docs/bao_cao_chi_tiet_detection.docx:
  - Phần D: title → 10/12; D2 gets 2 tracking rows (pseudo-GT 09/12 = diagnostic; CVAT GT 10/12 = official);
    the 29/11 counting-rule row is no longer "chưa kiểm chứng".
  - Tóm tắt trạng thái: soften "YOLO26n đếm đúng nhất…" (DeepForest + YOLO preprocessing 1,97 in A10); tracking row → A14.
  - A13 + Phần C: workbook → tong_hop_chi_so_20261210.xlsx; add CVAT GT / score paths.
  - header date.
docs/bao_cao_chi_tiet_classification.docx: header date only (no new classification work after B10).
Backups before writing: *_20261210a.docx. Run from D:/KLTN_Code:
  python coconut_detection/tools/report_docx/update_report_20261210b.py
"""
import importlib.util
import re
import shutil
import zipfile
from pathlib import Path

_s = importlib.util.spec_from_file_location("u9", Path(__file__).with_name("update_report_20261209.py"))
u = importlib.util.module_from_spec(_s)
_s.loader.exec_module(u)
replace_text, append_rows, tables = u.replace_text, u.append_rows, u.tables

ROOT = u.ROOT
DET = ROOT / "docs/bao_cao_chi_tiet_detection.docx"
CLS = ROOT / "docs/bao_cao_chi_tiet_classification.docx"
OLD_HDR, NEW_HDR = "cập nhật 29/11/2026", "cập nhật 10/12/2026"


def table_no(x, needle):
    for i, (s, e) in enumerate(tables(x), 1):
        if needle in x[s:e]:
            return i
    raise AssertionError(needle)


def det_fn(x):
    assert x.count("(25/10 → 09/12)") == 2  # heading + TOC line
    x = x.replace("(25/10 → 09/12)", "(25/10 → 10/12)")

    # Tóm tắt trạng thái
    x = replace_text(x, "YOLO26n đếm đúng nhất, ổn định nhất, nhanh nhất",
                     "YOLO26n có MAE trung bình thấp nhất và ổn định nhất trong bảng chính (cấu hình chọn theo val), nhanh nhất; "
                     "DeepForest + tiền xử lý YOLO đạt test 1,97 ± 0,33 nhưng val kém hơn YOLO (1,24 so với 1,145) và là "
                     "thí nghiệm chạy sau (A10)")
    x = replace_text(x, "Chẩn đoán theo tầng + tracking (09/12)", "Chẩn đoán theo tầng + tracking (09–10/12)")
    x = replace_text(x, "Xong (A11, A12)", "Xong (A11, A12, A14)")

    # Phần D – D2
    x = replace_text(x, "Chưa kiểm chứng (không có GT theo dõi)",
                     "Đã kiểm 10/12 trên 1 video có GT ID do người xác nhận (A14): đếm 20/23 cây (−13 %)")
    n = table_no(x, "Demo video: quy tắc đếm cây")
    x = append_rows(x, n, [
        ["10", "09/12", "Tracking, GT ID giả (nối ID tự động trên khung nhãn AAA / EEE / Images_4), BoT-SORT so với ByteTrack",
         "HOTA BoT-SORT 0,587 / 0,729 / 0,676 so với ByteTrack 0,543 / 0,553 / 0,520; IDSW 0–0,3 so với 4–6",
         "CHẨN ĐOÁN (GT giả, không dùng trong khóa luận)"],
        ["11", "10/12", "Tracking, GT ID do người kiểm và sửa toàn bộ trong CVAT: video 19063469, 205 khung Full HD, 23 cây, "
         "1993 box; detector + tracker chỉ chạy ở keyframe (mục A14)",
         "BoT-SORT HOTA 0,496, MOTA 0,545, IDF1 0,713, IDSW 0, P 0,967 / R 0,565; ByteTrack 0,296 / 0,306 / 0,426, IDSW 6; "
         "cả hai đếm 20/23 (−13 %); CPU 59,8 ± 2,0 so với 61,1 ± 3,9 FPS. Recall thấp do box ở mép khung (58 % box GT) "
         "và trễ keyframe",
         "CHÍNH THỨC (1 video)"],
    ])
    x = replace_text(x, "outputs/deploy/cls_v4_int8/, outputs/deploy/web/.",
                     "outputs/deploy/cls_v4_int8/, outputs/deploy/web/, outputs/analysis/tracking_eval/link030_v2/, "
                     "outputs/analysis/tracking_video/.")

    # A13 + Phần C
    x = replace_text(x, "gom trong outputs/tong_hop_chi_so/tong_hop_chi_so_20261209.xlsx (17 sheet",
                     "gom trong outputs/tong_hop_chi_so/tong_hop_chi_so_20261210.xlsx (20 sheet: bản 09/12 + 3 sheet tracking "
                     "chấm với GT CVAT; bản 09/12 giữ nguyên")
    x = replace_text(x, "Dựng lại: python outputs/tong_hop_chi_so/build_tong_hop_20261209.py.",
                     "Dựng lại: python outputs/tong_hop_chi_so/build_tong_hop_20261209.py rồi build_tong_hop_20261210.py.")
    x = replace_text(x, "Tổng hợp mọi chỉ số (09/12)", "Tổng hợp mọi chỉ số (10/12)")
    x = replace_text(x, ">coconut_detection/outputs/tong_hop_chi_so/tong_hop_chi_so_20261209.xlsx<",
                     ">coconut_detection/outputs/tong_hop_chi_so/tong_hop_chi_so_20261210.xlsx (bản 09/12: _20261209.xlsx)<")
    n = table_no(x, "Run e40 / tiền xử lý YOLO")
    x = append_rows(x, n, [
        ["GT ID tracking (CVAT, video 19063469)",
         "coconut_detection/outputs/analysis/tracking_video/cvat_kit/19063469_cvat_export/gt/gt.txt"],
        ["Điểm tracking theo GT CVAT, FPS CPU",
         "coconut_detection/outputs/analysis/tracking_video/cvat_scores_19063469.csv, fps_cpu.csv; "
         "detection/scripts/analysis/tracking_eval_video.py"],
    ])
    return x


def rewrite(path, fn):
    bak = path.with_name(path.stem + "_20261210a.docx")
    assert not bak.exists(), f"{bak} đã có – không ghi đè bản sao lưu"
    shutil.copy2(path, bak)
    zin = zipfile.ZipFile(bak)
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            data = zin.read(it.filename)
            if it.filename == "word/document.xml" and fn:
                data = fn(data.decode("utf8")).encode("utf8")
            elif it.filename == "word/header1.xml":
                h = data.decode("utf8")
                assert h.count(OLD_HDR) == 1, path
                data = h.replace(OLD_HDR, NEW_HDR).encode("utf8")
            zout.writestr(it, data)
    zin.close()
    tmp.replace(path)
    print("updated", path, "backup", bak)


if __name__ == "__main__":
    rewrite(DET, det_fn)
    rewrite(CLS, None)
