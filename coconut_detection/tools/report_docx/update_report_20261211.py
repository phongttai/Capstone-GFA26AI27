"""11/12 pass on docs/bao_cao_chi_tiet_detection.docx: AAA labels are complete.

User (11/12): AAA was fully labelled and every box checked by hand, so the
"GT AAA thiếu ở vùng tán dày → sai số AAA là cận trên" wording (3 places) is
wrong: FP at AAA are model errors. Images 1, 5, 7 (unlabellable, dropped) stay.
Backup before writing: *_20261211a.docx. Run from D:/KLTN_Code:
  python coconut_detection/tools/report_docx/update_report_20261211.py
"""
import importlib.util
import shutil
import zipfile
from pathlib import Path

_s = importlib.util.spec_from_file_location("u9", Path(__file__).with_name("update_report_20261209.py"))
u = importlib.util.module_from_spec(_s)
_s.loader.exec_module(u)

DET = u.ROOT / "docs/bao_cao_chi_tiet_detection.docx"
OLD_HDR, NEW_HDR = "cập nhật 10/12/2026", "cập nhật 11/12/2026"


def det_fn(x):
    # 1) list paragraph in the label section (text split over several runs → replace the paragraph)
    s, e = u.para_bounds(x, "vùng tán chồng lấn quá dày của AAA vẫn không gán được từng cây")
    assert "cận dưới" in x[s:e]
    x = x[:s] + u.LI(
        " (người dùng xác nhận 11/12), kể cả vùng tán chồng lấn. Vì vậy FP ở AAA là lỗi của mô hình, "
        "không phải do GT thiếu; sai số đếm, precision và F1 ở AAA là số đo trực tiếp.",
        bold_lead="Ở v6, nhãn AAA đã được gán đầy đủ và duyệt tay từng box") + x[e:]

    # 2) limitations table row
    x = u.replace_text(x, ">Nhãn thiếu ở tán dày<", ">Ảnh không gán được<")
    x = u.replace_text(x, "AAA vùng chồng lấn; 1, 5, 7 không gán được nên bị bỏ",
                       "1, 5, 7 (cây quá dày, ảnh mờ) không gán được từng cây nên bị bỏ; AAA đã gán đầy đủ")
    x = u.replace_text(x, "Sai số AAA là cận trên; mất 3 video chụp nghiêng", "Mất 3 video chụp nghiêng")

    # 3) limitation bullet
    x = u.replace_text(x, "GT AAA được bổ sung từ gợi ý của YOLO v5 (người dùng duyệt từng box) → thiên lệch độ phủ; "
                          "vùng tán quá dày vẫn thiếu → sai số AAA là cận trên.",
                       "GT AAA do người dùng gán đầy đủ và duyệt tay từng box (gợi ý của YOLO v5 chỉ dùng làm điểm "
                       "bắt đầu, box sai đã bị loại).")
    assert "cận trên" not in x
    return x


def rewrite(path, fn):
    bak = path.with_name(path.stem + "_20261211a.docx")
    assert not bak.exists(), f"{bak} đã có – không ghi đè bản sao lưu"
    shutil.copy2(path, bak)
    zin = zipfile.ZipFile(bak)
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            data = zin.read(it.filename)
            if it.filename == "word/document.xml":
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
