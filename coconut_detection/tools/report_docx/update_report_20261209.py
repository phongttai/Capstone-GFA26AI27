"""Add the 08-09/12 work to the latest reports (docs/bao_cao_chi_tiet_detection.docx, ..._classification.docx).

Edits word/document.xml in place, reusing the formatting already in the files (Arial, header fill E8EEF4,
7.5 pt table text, ListParagraph numId 2). The 30/11 versions are kept as *_20261130.docx.
Numbers come from outputs/tong_hop_chi_so/tong_hop_chi_so_20261209.xlsx (built from the run files) and from the
analysis outputs named in each source line.
Run from D:/KLTN_Code:  python coconut_detection/tools/report_docx/update_report_20261209.py
"""
import re
import shutil
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

ROOT = Path("D:/KLTN_Code")
XL = ROOT / "coconut_detection/outputs/tong_hop_chi_so/tong_hop_chi_so_20261209.xlsx"
RPR = '<w:rFonts w:ascii="Arial" w:cs="Arial" w:eastAsia="Arial" w:hAnsi="Arial"/>'
BORD = ('<w:tcBorders><w:top w:val="single" w:color="BBBBBB" w:sz="4"/><w:left w:val="single" w:color="BBBBBB" w:sz="4"/>'
        '<w:bottom w:val="single" w:color="BBBBBB" w:sz="4"/><w:right w:val="single" w:color="BBBBBB" w:sz="4"/></w:tcBorders>')
MAR = '<w:tcMar><w:top w:type="dxa" w:w="50"/><w:left w:type="dxa" w:w="80"/><w:bottom w:type="dxa" w:w="50"/><w:right w:type="dxa" w:w="80"/></w:tcMar>'


def f(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{d}f}".replace(".", ",")


def pm(m, s, d=3):
    return f"{f(m, d)} ± {f(s, d)}"


def run(t, bold=False):
    b = "<w:b/><w:bCs/>" if bold else ""
    return f'<w:r><w:rPr>{RPR}{b}</w:rPr><w:t xml:space="preserve">{escape(t)}</w:t></w:r>'


def H(level, text, page_break=False):
    pb = "<w:pageBreakBefore/>" if page_break else ""
    return f'<w:p><w:pPr><w:pStyle w:val="Heading{level}"/>{pb}</w:pPr>{run(text)}</w:p>'


def P(text, bold_lead=None):
    lead = run(bold_lead, True) if bold_lead else ""
    return f'<w:p><w:pPr><w:spacing w:after="120"/></w:pPr>{lead}{run(text)}</w:p>'


def LI(text, bold_lead=None):
    lead = run(bold_lead, True) if bold_lead else ""
    return (f'<w:p><w:pPr><w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="2"/></w:numPr>'
            f'<w:spacing w:after="60"/></w:pPr>{lead}{run(text)}</w:p>')


def SRC(text):
    return (f'<w:p><w:pPr><w:spacing w:after="160"/></w:pPr><w:r><w:rPr>{RPR}<w:i/><w:iCs/><w:color w:val="555555"/>'
            f'<w:sz w:val="19"/><w:szCs w:val="19"/></w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>')


def cell(text, w, header=False):
    shd = '<w:shd w:fill="E8EEF4" w:color="auto" w:val="clear"/>' if header else ""
    b = "<w:b/><w:bCs/>" if header else '<w:b w:val="false"/><w:bCs w:val="false"/>'
    return (f'<w:tc><w:tcPr><w:tcW w:type="dxa" w:w="{w}"/>{BORD}{shd}{MAR}</w:tcPr><w:p><w:r><w:rPr>{RPR}{b}'
            f'<w:sz w:val="15"/><w:szCs w:val="15"/></w:rPr><w:t xml:space="preserve">{escape(str(text))}</w:t></w:r></w:p></w:tc>')


def row(vals, widths, header=False):
    trpr = "<w:trPr><w:tblHeader/></w:trPr>" if header else ""
    return "<w:tr>" + trpr + "".join(cell(v, w, header) for v, w in zip(vals, widths)) + "</w:tr>"


def T(headers, rows, rel):
    tot = 9026
    widths = [int(tot * r / sum(rel)) for r in rel]
    widths[-1] += tot - sum(widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    tb = ('<w:tbl><w:tblPr><w:tblW w:type="dxa" w:w="9026"/><w:tblBorders><w:top w:val="single" w:color="auto" w:sz="4"/>'
          '<w:left w:val="single" w:color="auto" w:sz="4"/><w:bottom w:val="single" w:color="auto" w:sz="4"/>'
          '<w:right w:val="single" w:color="auto" w:sz="4"/><w:insideH w:val="single" w:color="auto" w:sz="4"/>'
          f'<w:insideV w:val="single" w:color="auto" w:sz="4"/></w:tblBorders></w:tblPr><w:tblGrid>{grid}</w:tblGrid>')
    tb += row(headers, widths, True) + "".join(row(r, widths) for r in rows) + "</w:tbl>"
    return tb + '<w:p><w:pPr><w:spacing w:after="60"/></w:pPr></w:p>'


# ---------- helpers on the existing XML ----------
def para_bounds(x, needle):
    k = x.find(needle)
    assert k >= 0, needle
    s = max(x.rfind("<w:p>", 0, k), x.rfind("<w:p ", 0, k))
    e = x.find("</w:p>", k) + 6
    return s, e


def replace_text(x, old, new):
    assert x.count(old) == 1, (old, x.count(old))
    return x.replace(old, new)


def insert_after_para(x, needle, xml):
    s, e = para_bounds(x, needle)
    return x[:e] + xml + x[e:]


def insert_before_para(x, needle, xml):
    s, e = para_bounds(x, needle)
    return x[:s] + xml + x[s:]


def tables(x):
    return [(m.start(), x.find("</w:tbl>", m.start()) + 8) for m in re.finditer(r"<w:tbl>", x)]


def append_rows(x, n_table, rows):
    s, e = tables(x)[n_table - 1]
    tb = x[s:e]
    last = list(re.finditer(r"<w:tr>.*?</w:tr>", tb, flags=re.S))[-1].group(0)
    widths = [int(w) for w in re.findall(r'<w:tcW w:type="dxa" w:w="(\d+)"/>', last)]
    new = "".join(row(r, widths) for r in rows)
    k = tb.rfind("</w:tr>") + 7
    return x[:s] + tb[:k] + new + tb[k:] + x[e:]


def toc_line(text):
    return P(text)


def rewrite(path, fn):
    path = Path(path)
    bak = path.with_name(path.stem + "_20261130.docx")
    if not bak.exists():
        shutil.copy2(path, bak)
    zin = zipfile.ZipFile(bak)
    x = zin.read("word/document.xml").decode("utf8")
    x = fn(x)
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            data = x.encode("utf8") if it.filename == "word/document.xml" else zin.read(it.filename)
            zout.writestr(it, data)
    zin.close()
    tmp.replace(path)
    print("written", path, "(backup", bak.name + ")")


# ---------- numbers ----------
ps = pd.read_excel(XL, sheet_name="DET_per_seed").dropna(subset=["seed"])
tr = pd.read_excel(XL, sheet_name="DET_train").dropna(subset=["seed"])
pr = pd.read_excel(XL, sheet_name="DET_soi_tang").dropna(subset=["so cay"])
E40F, E40D = "FRCNN e40 (40 ep, last)", "DeepForest e40 (40 ep, last)"
YPF, YPD = "FRCNN tien xu ly YOLO e40", "DeepForest tien xu ly YOLO e40"
ESF, ESD, YO = "FRCNN v6 (dung som, best.ckpt)", "DeepForest v6 (dung som, best.ckpt)", "YOLO26n A (v6, 40 ep, last.pt)"
NAME = {E40F: "Faster R-CNN e40", E40D: "DeepForest e40", YPF: "Faster R-CNN tiền xử lý YOLO", YPD: "DeepForest tiền xử lý YOLO",
        ESF: "Faster R-CNN v6 (dừng sớm)", ESD: "DeepForest v6 (dừng sớm)", YO: "YOLO26n A (đề xuất)"}


def g(cfg, seed, sp, grp, m):
    r = ps[(ps["cau hinh"] == cfg) & (ps.seed == seed) & (ps.split == sp) & (ps.nhom == grp)]
    return float(r.iloc[0][m])


def ms(cfg, sp, grp, m):
    v = ps[(ps["cau hinh"] == cfg) & (ps.split == sp) & (ps.nhom == grp)][m].astype(float)
    return v.mean(), v.std(ddof=1)


RUNS = [  # (#, date, cfg, seed, where, note)
    (35, "08/12", E40F, 42, "Kaggle TK4, T4", ""),
    (36, "08/12", E40D, 42, "Kaggle TK5, T4", ""),
    (37, "08–09/12", YPD, 42, "Kaggle TK2, T4", "xong trong 1 phiên"),
    (39, "09/12", E40F, 43, "Kaggle TK4, T4", ""),
    (40, "09/12", E40F, 44, "Kaggle TK5, T4", ""),
    (41, "09/12", YPF, 43, "AWS g6e.2xlarge, L40S", ""),
    (42, "09/12", YPF, 44, "AWS g6e.4xlarge, L40S", ""),
    (43, "09/12", YPD, 43, "AWS g6e.xlarge, L40S", ""),
    (44, "09/12", E40D, 43, "Kaggle TK2, T4", ""),
    (45, "09/12", YPD, 44, "AWS g5.xlarge, A10G", ""),
    (46, "09/12", YPF, 42, "AWS g5.2xlarge, A10G", "chạy lại từ đầu"),
    (47, "09/12", E40D, 44, "Kaggle TK4, T4", ""),
]


def hours(cfg, seed):
    r = tr[(tr["cau hinh"] == cfg) & (tr.seed == seed)]
    return f(float(r.iloc[0]["gio train (log)"]), 1) if len(r) else "—"


def det_sections():
    out = []
    out.append(H(2, "A10. Train lại baseline 40 epoch và thử tiền xử lý của YOLO cho baseline (08–09/12)", True))
    out.append(P("Mục tiêu: (1) cho baseline cùng ngân sách và cách chọn checkpoint với YOLO26n A (40 epoch cố định, lấy epoch cuối, không dừng sớm); "
                  "(2) kiểm giả thuyết của người dùng rằng baseline kém ở AAA là do cách xử lý dữ liệu của baseline gốc không hợp với dữ liệu."))
    out.append(H(3, "A10.1 Thiết kế"))
    out.append(LI("Faster R-CNN và DeepForest giữ công thức v6 (mô hình, optimizer, augmentation, kích thước vào), nhưng train đúng 40 epoch, không dừng sớm, dự đoán bằng last.ckpt (= epoch 40), lưu trọng số mỗi epoch. 3 seed (42, 43, 44). Config: detection/configs/models/d1_faster_rcnn_r50fpn_v6_e40.yaml, d2_deepforest_finetune_v6_e40.yaml.", "e40: "))
    out.append(LI("Như e40 nhưng dùng tiền xử lý của YOLO v6: CLAHE (clip 2, lưới 8) cho cả ảnh, thai_lan cắt 2048 rồi đưa về 1024 (overlap 0,4), YouTube tile 640 (overlap 0,3; EEE 0,5), Images_4 resize 1024, YouTube lặp ×2. Mô hình, optimizer, augmentation, kích thước vào giữ của baseline. Config: *_v6_yoloprep_e40.yaml.", "Tiền xử lý YOLO (yoloprep): "))
    out.append(LI("e40 chỉ chạy trên Kaggle (T4). yoloprep chạy trên AWS SageMaker (Tokyo, bucket riêng tư) trừ DeepForest s42 (Kaggle). GPU khác nhau chỉ ảnh hưởng thời gian, không đổi giao thức.", "Nơi chạy (người dùng chốt): "))
    out.append(LI("Chấm giao thức protocol_v6 ngay sau khi train (core_nms 0,3; conf chọn trên val riêng theo nguồn), giống mọi run v6.", "Đánh giá: "))
    out.append(LI("Trước khi có kết quả: yoloprep được coi là ủng hộ nếu so với e40 cùng seed (a) val map50 không tụt sau đỉnh, (b) recall tối đa trên val và AAA cao hơn, (c) val AP50 cao hơn. Chỉ dùng val để kết luận; AAA (test) chỉ báo cáo.", "Tiêu chí ghi trước: "))
    out.append(H(3, "A10.2 Danh sách 13 lần train (#35 → #47)"))
    rows = []
    allr = RUNS[:3] + [(38, "08–09/12", YPF, 42, "Kaggle TK1, T4", "KIỂM TÁI LẬP: dừng ở epoch 34/40 do giới hạn phiên, không chạy tiếp, không có số test")] + RUNS[3:]
    for n, d, cfg, s, where, note in allr:
        rows.append([f"#{n}", d, NAME[cfg], s, where, "last.ckpt (epoch 40)" if n != 38 else "—", hours(cfg, s) if n != 38 else "~10,5", note])
    out.append(T(["#", "Ngày", "Mô hình", "Seed", "Chạy ở", "Checkpoint dự đoán", "Giờ train", "Ghi chú"], rows, [5, 8, 20, 5, 17, 14, 7, 24]))
    out.append(SRC("Nguồn: outputs/kaggle/d1_frcnn_r50fpn_v6_e40/, d2_deepforest_finetune_v6_e40/, d2_deepforest_finetune_v6_yoloprep_e40/ và outputs/aws/<job>/runs/ (mỗi run có DONE, protocol/scores.csv, lightning_csv/). Giờ train = từ lúc nạp train.txt tới lúc nạp checkpoint để dự đoán (train.log)."))
    out.append(H(3, "A10.3 Kết quả từng run (protocol_v6)"))
    rows = []
    for n, d, cfg, s, where, note in RUNS:
        rows.append([f"#{n}", NAME[cfg], s, f(g(cfg, s, "val", "all", "mae")), f(g(cfg, s, "val", "all", "f1")),
                     f(g(cfg, s, "test", "all", "mae")), f(g(cfg, s, "test", "all", "f1")), f(g(cfg, s, "test", "all", "map50")),
                     f(g(cfg, s, "test", "thai_lan", "mae")), f(g(cfg, s, "test", "youtube", "mae")), f(g(cfg, s, "test", "youtube", "bias"), 1),
                     f(g(cfg, s, "test", "youtube", "recall")), f(g(cfg, s, "test", "youtube", "map50"))])
    out.append(T(["#", "Mô hình", "Seed", "Val MAE", "Val F1", "Test MAE", "Test F1", "Test mAP50", "Thai MAE", "AAA MAE", "AAA bias", "AAA R", "AAA AP50"],
                 rows, [5, 20, 5, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7]))
    out.append(SRC("Test chỉ chấm 1 lần sau khi mọi lựa chọn đã cố định trên val. AAA = test YouTube (38 ảnh); bias âm = đếm thiếu."))
    out.append(H(3, "A10.4 Trung bình 3 seed, so với bản dừng sớm và YOLO26n"))
    rows = []
    for cfg in [YO, ESF, ESD, E40F, E40D, YPF, YPD]:
        rows.append([NAME[cfg], pm(*ms(cfg, "val", "all", "mae")), pm(*ms(cfg, "test", "all", "mae")), f(ms(cfg, "test", "all", "f1")[0]),
                     f(ms(cfg, "test", "all", "map50")[0]), pm(*ms(cfg, "test", "thai_lan", "mae")), pm(*ms(cfg, "test", "youtube", "mae")),
                     f(ms(cfg, "test", "youtube", "bias")[0], 1), f(ms(cfg, "test", "youtube", "map50")[0])])
    out.append(T(["Cấu hình (3 seed)", "Val MAE", "Test MAE", "Test F1", "Test mAP50", "Thai MAE", "AAA MAE", "AAA bias", "AAA AP50"], rows, [22, 11, 11, 7, 8, 11, 11, 7, 8]))
    out.append(LI("Faster R-CNN e40 có val tốt nhất mọi cấu hình (MAE 0,95) nhưng AAA đếm thiếu nặng ở cả 3 seed (bias −9,9 → −13,8). Train lâu không làm Faster R-CNN tốt hơn trên test.", "Faster R-CNN: "))
    out.append(LI("e40 cho test 2,64 ± 0,11 (bản dừng sớm 2,75 ± 0,55): ổn định hơn giữa seed. Tiền xử lý YOLO cho test 1,97 ± 0,33 và AAA 4,28 ± 1,05 (AP50 0,844 so với 0,741), ngang YOLO26n ở AAA.", "DeepForest: "))
    out.append(H(3, "A10.5 Trong quá trình train"))
    rows = []
    for n, d, cfg, s, where, note in RUNS:
        r = tr[(tr["cau hinh"] == cfg) & (tr.seed == s)].iloc[0]
        cls = f"{f(r.get('val cls loss min'))} (ep {int(r['epoch val cls min'])}) → {f(r.get('val cls loss cuoi'))}" if not pd.isna(r.get("val cls loss min")) else "—"
        rows.append([f"#{n}", NAME[cfg], s, int(r["so buoc"]), f(r["lr dau"], 4), f"{f(r['train loss epoch dau'])} → {f(r['train loss epoch cuoi'])}",
                     f"{f(r['val map50 (tile) dinh'])} (ep {int(r['epoch dinh map50'])})", f(r["val map50 (tile) cuoi"]), cls])
    out.append(T(["#", "Mô hình", "Seed", "Số bước", "lr đầu", "Train loss ep 1 → 40", "Val map50 tile đỉnh", "Val map50 tile ep 40", "Val cls loss min → cuối (DF)"],
                 rows, [5, 19, 5, 7, 7, 14, 13, 10, 20]))
    out.append(LI("val map50 trên tile đạt đỉnh ngay epoch 1–4 rồi tụt khoảng 0,04 (0,95 → 0,90–0,91) ở cả 6 run, ngay khi lr còn 0,005.", "Faster R-CNN: "))
    out.append(LI("map50 trên tile gần như không tụt (≤ 0,008), nhưng val classification loss thấp nhất ở epoch 4–7 rồi tăng (bản tiền xử lý YOLO tăng mạnh hơn): overfit nhẹ ở phân loại.", "DeepForest: "))
    out.append(SRC("Nguồn: <run>/lightning_csv/**/metrics.csv. map50 trong lúc train là trên tile val, khác mAP50 của giao thức."))
    out.append(H(3, "A10.6 Kết luận theo tiêu chí ghi trước (chỉ val)"))
    out.append(T(["Tiêu chí", "Faster R-CNN: tiền xử lý YOLO vs e40", "DeepForest: tiền xử lý YOLO vs e40"], [
        ["(a) val map50 không tụt sau đỉnh", "KHÔNG: vẫn tụt 0,036–0,052 (e40: 0,038–0,041)", "Không phân biệt: cả hai không tụt (≤ 0,008)"],
        ["(b) recall tối đa val cao hơn", "KHÔNG: val YouTube 0,928–0,931 vs 0,940–0,945; thai ngang", "Ngang: YouTube 0,975–0,985 vs 0,982–0,983; thai 0,956–0,965 vs 0,956–0,961"],
        ["(c) val AP50 cao hơn", "KHÔNG: YouTube 0,930–0,939 vs 0,934–0,944; thai ngang", "Nhỉnh: YouTube 0,960/0,973/0,972 vs 0,958/0,955/0,954; thai ngang"],
        ["Kết luận", "Không ủng hộ (3 seed)", "Val ủng hộ yếu; cải thiện lớn chỉ thấy ở AAA (test, chỉ báo cáo): MAE 6,97 → 4,28, AP50 0,741 → 0,844"],
    ], [20, 40, 40]))
    out.append(LI("Tiền xử lý YOLO đổi 4 thứ cùng lúc (CLAHE, tile 640, cắt thai, YouTube ×2), nên chưa tách được yếu tố nào giúp DeepForest.", "Giới hạn: "))
    out.append(LI("Bản Kaggle #38 (34 epoch) và bản AWS #46 cùng seed 42: val map50 theo epoch lệch trung bình 0,008, tối đa 0,029, cùng xu hướng tụt. Không trùng từng byte vì GPU không tất định (đã thấy ở Faster R-CNN v6, mục A5).", "Kiểm tái lập: "))
    out.append(SRC("Nguồn: scratchpad diag_yp_aws.py (R max và AP50 sau core_nms 0,3 với conf 0,01–0,99), outputs/tong_hop_chi_so/tong_hop_chi_so_20261209.xlsx."))

    # ---------- A11 ----------
    out.append(H(2, "A11. Soi từng tầng: mỗi mô hình mất cây ở đâu (09/12)", True))
    out.append(H(3, "A11.1 Cách đo"))
    out.append(LI("Lấy cây AAA (test) nằm trọn trong ít nhất 1 tile (2295 cây với tile 512, 2449 cây với tile 640), chạy từng tile qua mô hình bằng trọng số epoch 4/10/20/40 (YOLO: 6/11/21/40), với mỗi cây lấy giá trị tốt nhất qua các tile."))
    out.append(LI("Mỗi cây được tính ở tầng hỏng đầu tiên: (1) ứng viên – có box (đề xuất RPN / anchor sau hồi quy / điểm lưới YOLO) IoU ≥ 0,5 với cây; (2) phân loại – điểm cao nhất của các box đó ≥ 0,001; (3) hậu xử lý – còn box IoU ≥ 0,5, điểm ≥ 0,001 sau hồi quy + NMS + giới hạn số box."))
    out.append(LI("Thêm điểm làm việc thật: tỷ lệ cây có box vượt conf YouTube đã chọn trên val của run đó."))
    out.append(LI("Giới hạn: đo theo tile, trước gộp giữa các tile; Faster R-CNN tiền xử lý YOLO s42/s44 chỉ có epoch 40 (trên máy chỉ kéo epoch40.pt); YOLO 1 seed; chỉ CHẨN ĐOÁN, không dùng để chọn."))
    out.append(H(3, "A11.2 Số cây mất theo tầng"))
    rows = []
    for _, r in pr.iterrows():
        rows.append([r["mo hinh"], r["checkpoint"].split("_")[-1].replace("ep", "ep "), int(r["so cay"]), int(r["mat o ung vien (RPN/anchor)"]),
                     int(r["mat o phan loai (diem<0.001)"]), int(r["mat o hau xu ly (hoi quy/NMS/tran)"]), f(r["tong mat %"], 1),
                     int(r["box giu/tile"]), f(r["ty le cay co box >= conf"]) if not pd.isna(r["ty le cay co box >= conf"]) else "—"])
    out.append(T(["Mô hình", "Epoch", "Số cây", "Mất: ứng viên", "Mất: phân loại", "Mất: hậu xử lý", "Tổng mất %", "Box giữ/tile", "Cây có box ≥ conf"],
                 rows, [24, 7, 7, 9, 9, 9, 8, 8, 10]))
    out.append(SRC("Nguồn: scratchpad probe_frcnn_stages*.py, probe_stages_others.py → probe_*.json; sheet DET_soi_tang của tong_hop_chi_so_20261209.xlsx. Cây bị mất ở mọi mô hình nhỏ hơn cây được giữ (cạnh ~110–120 px so với 145–153 px)."))
    out.append(H(3, "A11.3 Faster R-CNN: đầu phân loại RoI xóa cây nhỏ khi train lâu"))
    out.append(P("Đường đi của dữ liệu: tile 512 phóng ×1,56 lên 800 px (tile 640 ×1,25) → ResNet-50 + FPN → RPN (3 anchor mỗi vị trí, cạnh 32–512; train: dương IoU ≥ 0,7, âm < 0,3; suy luận giữ 1000 đề xuất sau NMS 0,7) → RoIAlign 7×7 + 2 lớp FC → đầu phân loại softmax 2 lớp (train: 512 RoI/ảnh, 25 % dương, IoU ≥ 0,5 là cây, < 0,5 là nền, không có vùng bỏ qua) → NMS 0,7, tối đa 300 box. Huấn luyện SGD lr 0,005, 34 159 bước."))
    out.append(LI("Đầu phân loại RoI chiếm 65–79 % số cây mất ở cả 6 run (e40: 22 → 284 cây từ epoch 4 tới 40; tiền xử lý YOLO 334–353 ở epoch 40). Logit (cây − nền) phân cực: nền trung vị −7 → −17,5, cây khó (p10) −3 → −9. 63–71 % cây chết đã có P(cây) < 0,5 ngay epoch 4 rồi bị đẩy về 0. Box giữ/tile 126 → 11.", "Đã xác nhận: "))
    out.append(LI("Bản tiền xử lý YOLO chọn conf YouTube ở sàn lưới 0,01–0,02 mà chỉ 79–81 % cây có box → không cứu được bằng ngưỡng; AAA đếm thiếu 10–14 cây/ảnh.", "Hạ ngưỡng không cứu được: "))
    out.append(P("Tính toán cơ chế (gradient theo logit z của một mẫu NỀN; p = P(cây)): softmax CE |∂L/∂z| = p; focal loss (α 0,25, γ 2, như DeepForest) ≈ 2,25·p³."))
    out.append(T(["Logit z mẫu nền", "p", "Softmax CE (Faster R-CNN)", "Focal (DeepForest)", "CE / focal"], [
        ["0", "0,5", "0,50", "0,22", "2"], ["−3", "0,047", "4,7·10⁻²", "2,4·10⁻⁴", "200"],
        ["−7 (trung vị nền, epoch 4)", "9·10⁻⁴", "9,1·10⁻⁴", "1,7·10⁻⁹", "5·10⁵"], ["−17,5 (trung vị nền, epoch 40)", "2,5·10⁻⁸", "2,5·10⁻⁸", "3,6·10⁻²³", "7·10¹⁴"]],
        [26, 12, 22, 22, 18]))
    out.append(LI("Với focal loss, mẫu nền ở −3 gần như hết bị đẩy; với CE vẫn bị đẩy tỷ lệ với p nên logit tiếp tục trượt. Vì trọng số dùng chung, mỗi mẫu nền n làm logit của cây t đổi một lượng −η·p_n·⟨φ(x_n), φ(x_t)⟩: cây nhỏ, mơ hồ có đặc trưng giống mẫu nền nên bị kéo theo. Chưa tính chuẩn hóa loss (Faster R-CNN trung bình 512 RoI; DeepForest chia số anchor dương).", "Ý nghĩa: "))
    out.append(LI("Σ lr × bước (SGD): Faster R-CNN e40 118 (34 159 bước, 22 204 bước ở lr 0,005) so với DeepForest e40 8,2 (16 279 bước) → ~14 lần. Số cây mất tăng đều theo epoch: 2,5 % → 5,0 % → 6,9 % → 15,7 %.", "Ngân sách tối ưu: "))
    out.append(LI("Tile train YouTube 512: mỗi tile 11,1 nhãn giữ + 3,8 cây bị cắt và bị bỏ nhãn (còn trung vị 23 % trong tile, thành mẫu nền) = 0,34 mẫu nhiễu mỗi nhãn; tile 640: 0,24 (ít hơn ~30 %) mà số cây chết ở RoI không giảm → không phải nguyên nhân chính.", "Cắt tile: "))
    out.append(LI("Cây nằm trong 'khe anchor' (không anchor vuông nào đạt IoU 0,7: e40 cây 98–137 px, tiền xử lý YOLO 122–171 px): e40 mất ở RPN 2,7 % so với 1,1 % ngoài khe, nhưng tiền xử lý YOLO 3,7–4,2 % so với 4,6–5,5 % (ngoài khe còn mất nhiều hơn) → kích thước cây là yếu tố quyết định, không phải anchor.", "Anchor: "))
    out.append(P("Kết luận: lỗi nằm ở đầu phân loại RoI; nguyên nhân là công thức huấn luyện – softmax CE với nhãn cứng ở IoU 0,5 chạy 40 epoch ở lr 0,005 – làm đầu RoI tự tin quá mức và loại cây nhỏ, mơ hồ. Không do anchor, không do cắt tile, không do ngưỡng/hậu xử lý. Tỷ trọng giữa CE và ngân sách tối ưu chưa tách (cần thí nghiệm: focal loss ở đầu RoI; lr 0,001; bỏ qua RoI trên cây bị cắt – chưa chạy).", "Kết luận Faster R-CNN. "))
    out.append(H(3, "A11.4 DeepForest: thấy cây nhưng điểm cây khó thấp"))
    out.append(P("Đường đi: phóng lên 800 px → ResNet-50 + FPN (P3–P7, pretrain NEON) → 9 anchor mỗi vị trí (cạnh 32–812) → đầu phân loại 4 conv + sigmoid riêng mỗi anchor (focal loss; dương IoU ≥ 0,5, âm < 0,4, 0,4–0,5 bỏ qua; cây không có anchor nào đạt 0,5 vẫn được gán anchor khớp nhất) → 1000 box/tầng → NMS 0,7 → tối đa 300 box. SGD lr 0,001 → 1e-4 → 1e-5."))
    out.append(LI("99,5 % cây có anchor gốc IoU ≥ 0,5; ứng viên mất ≤ 6 cây; phân loại 0. Hậu xử lý mất 72–119 cây nhưng điểm trung vị 0,03 (bị trần 300 box/tile cắt, vô hại ở conf ~0,5). Logit không phân cực (nền trung vị −6,8 → −7,5; p10 điểm cây epoch 40 còn 0,12–0,25).", "Đo được: "))
    out.append(LI("Ở điểm làm việc, cây có box nhưng điểm < conf: 22 % (e40) và 12 % (tiền xử lý YOLO); precision AAA 0,72–0,82 (e40). Thiếu và thừa bù nhau → bias gần 0 nhưng F1 chỉ 0,73–0,78: MAE của DeepForest đẹp hơn chất lượng phát hiện thật.", "Lỗi thật: "))
    out.append(LI("Focal loss với α 0,25 kéo cây khó lên yếu (gradient mẫu cây ở logit −3: 0,28 so với 0,95 của CE), nên điểm cây nhỏ dừng ở mức trung bình thấp; ngưỡng chọn trên val (box val YouTube ~251 px) cắt cây nhỏ ở AAA (~146 px). Tiền xử lý YOLO nâng tỷ lệ cây vượt ngưỡng 0,75 → 0,83.", "Vì sao: "))
    out.append(H(3, "A11.5 YOLO26n: mất ít, chia đều cho phân loại, NMS và ngưỡng"))
    out.append(P("Đường đi: tile 640, CLAHE, đưa về 1024 → backbone + neck (đóng băng 11 lớp đầu) → đầu Detect không anchor ở stride 8/16/32, mỗi điểm lưới đoán thẳng 4 cạnh (reg_max 1) + 1 logit sigmoid → gán mẫu TAL (top-10 điểm theo điểm × IoU⁶, nhãn phân loại là số mềm theo IoU). Có 2 đầu: one2many (top-10) và one2one (top-1); checkpoint nạp với end2end = False nên dự án dùng one2many + NMS IoU 0,7. AdamW lr 0,002, cosine."))
    out.append(LI("Ứng viên mất ~0; phân loại 19 → 86 cây (3,5 %) và đứng yên từ epoch 21; NMS mất 40 cây (1,6 %) với điểm trung vị 0,59 (thấy cây nhưng box bị gộp với cây bên cạnh khi IoU > 0,7); 13 % cây có điểm dưới conf 0,46. Ở điểm làm việc giữ 81,5 % cây; AAA bias −2,3 ± 2,3.", "Đo được: "))
    out.append(LI("Logit −32 ở các điểm sát cây là thiết kế của TAL (điểm ngoài top-10 bị dạy về 0 để tránh box trùng), không phải lỗi. Đầu phân loại không sập nhờ BCE nhãn mềm và 10 điểm dương mỗi cây (khớp cơ chế, chưa cô lập).", "Ghi chú: "))
    out.append(H(3, "A11.6 So sánh ba mô hình"))
    out.append(T(["", "Faster R-CNN", "DeepForest", "YOLO26n"], [
        ["Hỏng ở", "đầu phân loại RoI xóa hẳn cây", "điểm cây khó dưới ngưỡng + box sai vượt ngưỡng", "điểm dưới ngưỡng (13 %), phân loại (3,5 %), NMS (1,6 %)"],
        ["Nguyên nhân", "softmax CE + train lâu ở lr cao", "focal kéo cây khó yếu; ngưỡng val lệch AAA", "ngưỡng val lệch AAA; NMS 0,7 ở tán dày"],
        ["Hạ ngưỡng cứu được?", "Không (đã ở sàn 0,01)", "Một phần", "Một phần"],
        ["Lỗi đếm AAA", "thiếu −10 đến −14", "thiếu/thừa bù nhau, F1 thấp", "thiếu nhẹ −2,3"]], [16, 28, 28, 28]))
    out.append(P("Điểm chung: cả ba yếu với cây nhỏ, và ngưỡng chọn trên val (cây to) áp sang AAA (cây nhỏ) – lệch phân phối kích thước val/test, không phải lỗi riêng của mô hình nào. Chưa đo trực tiếp phân phối điểm cây val so với cây AAA."))

    # ---------- A12 ----------
    out.append(H(2, "A12. Tracking trong app video: BoT-SORT"))
    out.append(T(["Thành phần", "Cách làm / tham số"], [
        ["Thuật toán", "BoT-SORT của Ultralytics 8.4.190 (ultralytics.trackers.bot_sort.BOTSORT), with_reid = false → không dùng đặc trưng ngoại hình; thực chất là ByteTrack + bù chuyển động camera"],
        ["Ghép box", "2 vòng: box điểm ≥ conf detector, rồi box điểm ≥ 0,1 (track_low_thresh); IoU + Hungarian, fuse_score, match_thresh 0,8"],
        ["Dự đoán vị trí", "Bộ lọc Kalman (vị trí, kích thước, vận tốc); giữ track bị mất 30 khung (track_buffer)"],
        ["Bù chuyển động camera", "GMC sparseOptFlow, thu nhỏ 8 lần; pipeline tính mỗi khung, cộng dồn giữa các keyframe rồi đưa vào tracker"],
        ["Keyframe", "Detector chỉ chạy khi camera dịch ≥ 0,5 cạnh khung hoặc sau tối đa 24 khung; khung khác chỉ dự đoán Kalman"],
        ["Đếm cây", "1 cây = track thấy ở ≥ 2 keyframe; track thấy 1 lần vẫn đếm nếu box ≥ 0,5 × cạnh trung vị và điểm ≥ 0,7 (edge_single, chọn khi chưa có GT video)"],
        ["Tốc độ (CPU i7-1260P)", "~13–16 ms/khung cho tracking (detect 227–4639 ms/khung)"],
        ["Độ đúng", "CHƯA ĐO: video chưa có ground truth → chưa có MOTA/IDF1/HOTA hay sai số đếm theo video; đã thấy track còn bị đứt"]], [22, 78]))
    out.append(SRC("Nguồn: detection/deployment/video_pipeline.py (_tracker, run), detection/configs/deployment/video_pipeline.yaml, outputs/deploy/bench_components_*_cvt/components.csv."))

    # ---------- A13 ----------
    out.append(H(2, "A13. Demo video mượt hơn (08/12) và file tổng hợp chỉ số (09/12)"))
    out.append(LI("Sửa luồng đọc realtime (bỏ khung trễ) và thêm bước chuẩn bị đầu vào: video có cạnh > 1920 được mã hóa lại 1 lần sang H.264 Full HD (cache outputs/deploy/video_input_cache/); cửa sổ tile, GMC và cạnh crop tối thiểu quy đổi theo tỉ lệ nguồn.", "Thay đổi: "))
    out.append(LI("Video 4K30 16341599, realtime: trước 2–6/297 khung được xử lý → sau 165 (gần) / 270 (xa). Riêng sửa luồng đọc gần như không giúp (giải mã H.264 4K chậm hơn tốc độ video).", "Kết quả: "))
    out.append(LI("Cùng khung, Full HD so với 4K: detect gần F1 khớp 0,98–0,99, số cây lệch 0–1; xa 4K F1 0,97–0,98, nhưng video 1440p 4618279 F1 0,87 (số cây 29 → 34); classify đổi nhãn 8–12 % tán. Chưa có GT video nên chưa biết bên nào đúng.", "Ảnh hưởng độ chính xác: "))
    out.append(LI("Mọi số đo mới nhất (detect + classify; trong lúc train, sau train, INT8, soi tầng, tracking) gom trong outputs/tong_hop_chi_so/tong_hop_chi_so_20261209.xlsx (17 sheet; mean ± std của detection tính bằng công thức từ sheet từng seed). Dựng lại: python outputs/tong_hop_chi_so/build_tong_hop_20261209.py.", "File tổng hợp: "))
    out.append(SRC("Nguồn: outputs/analysis/demo_speed_20261208/ (speed_realtime.csv, same_frames_4k_vs_fullhd.csv), 1 lần đo mỗi ô."))
    return "".join(out)


def det_fn(x):
    x = replace_text(x, "Cập nhật 28/11/2026.", "Cập nhật 09/12/2026 (thêm A10–A13).")
    s, e = para_bounds(x, "  A9. Triển khai trên CPU: INT8 và đo tốc độ (29/11)")
    x = x[:e] + "".join(toc_line(t) for t in [
        "  A10. Train lại baseline 40 epoch và thử tiền xử lý YOLO (08–09/12, #35 → #47)",
        "  A11. Soi từng tầng: mỗi mô hình mất cây ở đâu, vì sao (09/12)",
        "  A12. Tracking trong app video: BoT-SORT",
        "  A13. Demo video mượt hơn (08/12) và file tổng hợp chỉ số"]) + x[e:]
    x = x.replace("Phần D. Tổng hợp toàn bộ thử nghiệm và chỉ số (25/10 → 29/11)", "Phần D. Tổng hợp toàn bộ thử nghiệm và chỉ số (25/10 → 09/12)")
    x = x.replace("PHẦN D. TỔNG HỢP TOÀN BỘ THỬ NGHIỆM VÀ CHỈ SỐ (25/10 → 29/11)", "PHẦN D. TỔNG HỢP TOÀN BỘ THỬ NGHIỆM VÀ CHỈ SỐ (25/10 → 09/12)")
    # tables: 4 = status, 54 = decision log, 58 = D1, 62 = file locations (count before inserting new tables)
    x = append_rows(x, 62, [["Tổng hợp mọi chỉ số (09/12)", "coconut_detection/outputs/tong_hop_chi_so/tong_hop_chi_so_20261209.xlsx"],
                            ["Run e40 / tiền xử lý YOLO", "coconut_detection/outputs/kaggle/d{1,2}_*_v6_e40/, d2_deepforest_finetune_v6_yoloprep_e40/, outputs/aws/<job>/runs/"],
                            ["Cấu hình e40 / tiền xử lý YOLO", "coconut_detection/detection/configs/models/d1_faster_rcnn_r50fpn_v6_{e40,yoloprep_e40}.yaml, d2_deepforest_finetune_v6_{e40,yoloprep_e40}.yaml"]])
    x = append_rows(x, 58, [
        ["13", "08–09/12", "Faster R-CNN e40, 3 seed (mục A10)", "MAE 4,04 ± 0,59; AAA 12,30 ± 2,00 (bias −12,2); val 0,95", "THÍ NGHIỆM (baseline cùng ngân sách)"],
        ["14", "08–09/12", "DeepForest e40, 3 seed (mục A10)", "MAE 2,64 ± 0,11; AAA 6,97 ± 0,83; val 1,24", "THÍ NGHIỆM"],
        ["15", "08–09/12", "Baseline + tiền xử lý YOLO, 3 seed mỗi mô hình (A10)", "Faster R-CNN 3,70 ± 0,25 (AAA 10,84); DeepForest 1,97 ± 0,33 (AAA 4,28, AP50 0,844); tiêu chí val: Faster R-CNN không, DeepForest yếu", "THÍ NGHIỆM"],
        ["16", "09/12", "Soi từng tầng (mục A11)", "Faster R-CNN mất 15,7–21,3 % cây AAA, 65–79 % ở đầu RoI; DeepForest 3–5 %; YOLO 5,2 %", "CHẨN ĐOÁN"]])
    x = append_rows(x, 54, [
        ["08/12", "Train lại baseline 40 epoch, last.ckpt, 3 seed; thử tiền xử lý YOLO cho baseline", "Cùng ngân sách/cách chọn checkpoint với YOLO; kiểm giả thuyết 'xử lý dữ liệu của baseline không hợp'", "Đã làm (A10)"],
        ["09/12", "e40 chỉ trên Kaggle, tiền xử lý YOLO trên AWS", "Quyết định của người dùng (tốc độ GPU)", "Đã làm"],
        ["09/12", "Kết luận Faster R-CNN hỏng ở đầu phân loại RoI do công thức huấn luyện", "Soi từng tầng + tính gradient/ngân sách (A11)", "Đã xác nhận (tỷ trọng CE/ngân sách chưa tách)"]])
    x = append_rows(x, 4, [
        ["Baseline train lại 40 epoch + tiền xử lý YOLO (08–09/12)", "Xong 13 run (A10)", "Faster R-CNN e40 test 4,04 ± 0,59 (AAA 12,30); DeepForest tiền xử lý YOLO 1,97 ± 0,33 (AAA 4,28)", "Bảng chính A7 không đổi; đây là thí nghiệm phụ"],
        ["Chẩn đoán theo tầng + tracking (09/12)", "Xong (A11, A12)", "Faster R-CNN hỏng ở đầu RoI; DeepForest ở hiệu chỉnh điểm; YOLO mất ít", "Tracking BoT-SORT chưa có GT video"]])
    x = insert_before_para(x, "PHẦN D. TỔNG HỢP TOÀN BỘ THỬ NGHIỆM VÀ CHỈ SỐ (25/10 → 09/12)", det_sections())
    return x


# ---------- classification ----------
def cls_sections():
    S = ROOT / "coconut_detection/outputs/analysis/cls_v4_seeds_e50/prauc_selection/test_summary.csv"
    d = pd.read_csv(S)
    out = [H(2, "B10. Kiểm lại checkpoint epoch 50 và thử chọn checkpoint theo val PR-AUC healthy (08/12)")]
    out.append(LI("Cả 9 run (ConvNeXt-T, EfficientNetV2-S, YOLO26n-cls × 3 seed) dự đoán bằng đúng epoch 50: predictions.csv trùng dòng epoch 50 của epoch_metrics (lệch ≤ 0,006 do AMP).", "Kiểm checkpoint: "))
    out.append(LI("Quy tắc chốt trước khi chạy (protocol_frozen.json, sha256 1dd644f8…): chọn epoch có val AP_healthy trung bình 3 epoch cao nhất; ngưỡng T1 = max val macro-F1, T2 = max R_healthy với R_diseased ≥ 0,95. Chỉ đọc xác suất đã lưu, không train lại. Đây là PHÂN TÍCH PHỤ.", "Thiết kế: "))
    rows = []
    for m in ["ConvNeXt-T", "EfficientNetV2-S", "YOLO26n-cls"]:
        for st in ["epoch50@0.5", "AP-epoch@0.5", "AP-epoch@T1", "AP-epoch@T2"]:
            r = d[(d.model == m) & (d.setting == st)].set_index("split")
            rows.append([m, st, pm(r.loc["val", "macro_F1_mean"], r.loc["val", "macro_F1_std"]), pm(r.loc["test", "macro_F1_mean"], r.loc["test", "macro_F1_std"]),
                         f(r.loc["test", "R_h_mean"]), f(r.loc["test", "ROC_AUC_mean"]), f(r.loc["test", "AP_h_mean"])])
    out.append(T(["Mô hình", "Cách chọn", "Val macro-F1", "Test macro-F1", "Test R healthy", "Test ROC-AUC", "Test AP healthy"], rows, [18, 16, 15, 15, 12, 12, 12]))
    out.append(LI("Epoch được chọn rải rác (ConvNeXt 16/22/45, EfficientNet 25/40/25, YOLO 21/10/41), ngưỡng val không ổn định (ConvNeXt 0,005–0,10; EfficientNet 0,44–0,95). Val tăng (macro-F1 @T1 0,78–0,81) nhưng không chuyển sang test: ConvNeXt epoch 50 @0,5 (0,755) tốt hơn mọi cách chọn theo AP (0,667–0,711); test AP healthy không tăng.", "Kết quả: "))
    out.append(P("Giữ số chính: checkpoint epoch 50, ngưỡng 0,5 (mục B9).", "Quyết định: "))
    out.append(SRC("Nguồn: outputs/analysis/cls_v4_seeds_e50/prauc_selection/ (test_summary.csv, val_choices.csv, protocol_frozen.json); script classification/scripts/analysis/select_ckpt_prauc.py."))
    return "".join(out)


def cls_fn(x):
    x = x.replace("Cập nhật 28/11/2026.", "Cập nhật 09/12/2026 (thêm B10).").replace("Cập nhật 29/11/2026.", "Cập nhật 09/12/2026 (thêm B10).")
    s, e = para_bounds(x, "  B9. Kết quả cuối data_v4: 3 mô hình × 3 seed (29/11)")
    x = x[:e] + toc_line("  B10. Kiểm checkpoint epoch 50; thử chọn checkpoint theo val PR-AUC healthy (08/12)") + x[e:]
    x = x.replace("Phần D. Tổng hợp toàn bộ thử nghiệm và chỉ số (25/10 → 29/11)", "Phần D. Tổng hợp toàn bộ thử nghiệm và chỉ số (25/10 → 09/12)")
    x = x.replace("PHẦN D. TỔNG HỢP TOÀN BỘ THỬ NGHIỆM VÀ CHỈ SỐ (25/10 → 29/11)", "PHẦN D. TỔNG HỢP TOÀN BỘ THỬ NGHIỆM VÀ CHỈ SỐ (25/10 → 09/12)")
    x = append_rows(x, 19, [["15", "08/12", "Chọn checkpoint theo val AP healthy + ngưỡng val (mục B10)", "Test macro-F1 không tốt hơn epoch 50 @0,5 (ConvNeXt 0,667–0,711 vs 0,755)", "PHÂN TÍCH PHỤ"]])
    x = append_rows(x, 14, [["08/12", "Giữ epoch 50 @0,5 làm số chính", "Chọn theo val AP healthy không chuyển sang test (B10)", "Đã xác nhận"]])
    x = insert_before_para(x, "PHẦN D. TỔNG HỢP TOÀN BỘ THỬ NGHIỆM VÀ CHỈ SỐ (25/10 → 09/12)", cls_sections())
    return x


if __name__ == "__main__":
    rewrite(ROOT / "docs/bao_cao_chi_tiet_detection.docx", det_fn)
    rewrite(ROOT / "docs/bao_cao_chi_tiet_classification.docx", cls_fn)
